// Objective-C++20 Apple Silicon Metal 3/4 Runtime Implementation (-fobjc-arc)
// Strictly adheres to .agents/skills/glacier-apple-metal/SKILL.md:
//   - Apple11 (1011) / Metal4 (5002) probe with clean fallback to Apple7 (1007) / Metal3 (5001)
//   - @autoreleasepool hygiene around ObjC setup, library compile, and command dispatch
//   - NSError* err = nil pre-initialization before passing &err
//   - MTLResourceStorageModeShared zero-copy UMA + 16384 B Darwin page alignment + newBufferWithBytesNoCopy
//   - Cached 16-byte dummy MTLBuffer for optional/null shader slots
//   - Automatic staging buffer fallback when setBytes:length:atIndex: exceeds 4096 B
//   - Runtime MSL compilation ([MTLDevice newLibraryWithSource:options:error:]) as default path

#include "metal_runtime.h"

#if defined(__APPLE__) && STRIX_HAS_METAL

#import <CoreFoundation/CoreFoundation.h>
#import <Foundation/Foundation.h>
#import <IOKit/IOKitLib.h>
#import <Metal/Metal.h>

#include <sys/mount.h>
#include <sys/sysctl.h>

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <sstream>
#include <unordered_map>

namespace strix {

namespace {

// Numeric MTLGPUFamily constants so compilation succeeds even against older SDK headers
// while still probing M6 Metal 4 capabilities at runtime.
constexpr MTLGPUFamily kFamilyApple7  = static_cast<MTLGPUFamily>(1007);
constexpr MTLGPUFamily kFamilyApple9  = static_cast<MTLGPUFamily>(1009);
constexpr MTLGPUFamily kFamilyApple10 = static_cast<MTLGPUFamily>(1010);
constexpr MTLGPUFamily kFamilyApple11 = static_cast<MTLGPUFamily>(1011);
constexpr MTLGPUFamily kFamilyMetal3  = static_cast<MTLGPUFamily>(5001);
constexpr MTLGPUFamily kFamilyMetal4  = static_cast<MTLGPUFamily>(5002);

size_t align_up(size_t val, size_t align) noexcept {
    if (align <= 1) return val;
    return (val + align - 1) & ~(align - 1);
}

uint64_t query_physical_memory_bytes() noexcept {
    uint64_t memsize = 0;
    size_t len = sizeof(memsize);
    if (sysctlbyname("hw.memsize", &memsize, &len, nullptr, 0) == 0) {
        return memsize;
    }
    return 0;
}

std::string nsstring_to_std(NSString* s) {
    if (!s) return {};
    const char* utf8 = [s UTF8String];
    return utf8 ? std::string(utf8) : std::string();
}

bool query_iokit_bsd_is_external(const char* mntfromname) noexcept {
    if (!mntfromname) return false;
    const char* bsd = (std::strncmp(mntfromname, "/dev/", 5) == 0) ? (mntfromname + 5) : mntfromname;
    if (!bsd[0]) return false;

    CFMutableDictionaryRef match = IOBSDNameMatching(kIOMainPortDefault, 0, bsd);
    if (!match) return false;
    io_service_t cur = IOServiceGetMatchingService(kIOMainPortDefault, match); // consumes match
    if (cur == IO_OBJECT_NULL) return false;

    bool is_external = false;
    for (int depth = 0; depth < 16 && cur != IO_OBJECT_NULL; ++depth) {
        CFTypeRef prop = IORegistryEntryCreateCFProperty(
            cur, CFSTR("Protocol Characteristics"), kCFAllocatorDefault, 0);
        if (prop) {
            if (CFGetTypeID(prop) == CFDictionaryGetTypeID()) {
                CFTypeRef loc = CFDictionaryGetValue(
                    static_cast<CFDictionaryRef>(prop), CFSTR("Physical Interconnect Location"));
                if (loc && CFGetTypeID(loc) == CFStringGetTypeID() &&
                    CFStringCompare(static_cast<CFStringRef>(loc), CFSTR("External"),
                                    kCFCompareCaseInsensitive) == kCFCompareEqualTo) {
                    is_external = true;
                }
            }
            CFRelease(prop);
        }
        if (!is_external) {
            CFTypeRef direct_loc = IORegistryEntryCreateCFProperty(
                cur, CFSTR("Physical Interconnect Location"), kCFAllocatorDefault, 0);
            if (direct_loc) {
                if (CFGetTypeID(direct_loc) == CFStringGetTypeID() &&
                    CFStringCompare(static_cast<CFStringRef>(direct_loc), CFSTR("External"),
                                    kCFCompareCaseInsensitive) == kCFCompareEqualTo) {
                    is_external = true;
                }
                CFRelease(direct_loc);
            }
        }
        if (is_external) break;

        io_registry_entry_t parent = IO_OBJECT_NULL;
        const kern_return_t kr = IORegistryEntryGetParentEntry(cur, kIOServicePlane, &parent);
        IOObjectRelease(cur);
        if (kr != KERN_SUCCESS) {
            cur = IO_OBJECT_NULL;
            break;
        }
        cur = parent;
    }
    if (cur != IO_OBJECT_NULL) {
        IOObjectRelease(cur);
    }
    return is_external;
}

} // namespace

bool is_external_storage_fs_flags(bool is_local,
                                  bool is_removable,
                                  const char* mount_on_name,
                                  bool iokit_external) noexcept {
    if (!is_local) return true;
    if (is_removable) return true;
    if (mount_on_name && std::strncmp(mount_on_name, "/Volumes/", 9) == 0 && iokit_external) {
        return true;
    }
    return false;
}

bool is_external_storage_fd(int fd) noexcept {
    if (fd < 0) return false;
    struct statfs sfs{};
    if (fstatfs(fd, &sfs) != 0) return false;
    const bool is_local     = (sfs.f_flags & MNT_LOCAL) != 0u;
    const bool is_removable = (sfs.f_flags & MNT_REMOVABLE) != 0u;
    if (!is_local || is_removable) return true;
    if (std::strncmp(sfs.f_mntonname, "/Volumes/", 9) == 0) {
        const bool iokit_ext = query_iokit_bsd_is_external(sfs.f_mntfromname);
        return is_external_storage_fs_flags(is_local, is_removable, sfs.f_mntonname, iokit_ext);
    }
    return false;
}

struct MetalRuntime::Impl {
    id<MTLDevice>       device = nil;
    id<MTLCommandQueue> queue  = nil;
    bool                initialized = false;

    std::mutex                                     lib_mutex;
    std::unordered_map<std::string, id<MTLLibrary>> libraries;
    std::string                                    default_lib_name;

    std::mutex                             ticket_mutex;
    std::condition_variable                ticket_cv;
    uint64_t                               next_ticket = 1;
    std::unordered_map<uint64_t, bool>     ticket_done; // true when completed

    // Metal 3/4 persistent MTLResidencySet (macOS 15+) eliminating per-CB residency tracking.
    std::mutex residency_mutex;
    id         residency_set   = nil;
    bool       residency_dirty = false;

    // Staging pool for uniform blocks > kMetalMaxInlineBytes (4096 B).
    std::mutex                                          staging_mutex;
    std::unordered_map<void*, std::vector<MetalBufferRef>> cmd_staging_buffers;
    std::vector<MetalBufferRef>                         transient_staging_buffers;

    void track_allocation(id<MTLBuffer> buf) {
        if (!buf || !residency_set) return;
        if (@available(macOS 15.0, *)) {
            std::lock_guard<std::mutex> lk(residency_mutex);
            id<MTLResidencySet> rset = (id<MTLResidencySet>)residency_set;
            [rset addAllocation:buf];
            residency_dirty = true;
        }
    }

    void untrack_allocation(id<MTLBuffer> buf) {
        if (!buf || !residency_set) return;
        if (@available(macOS 15.0, *)) {
            std::lock_guard<std::mutex> lk(residency_mutex);
            id<MTLResidencySet> rset = (id<MTLResidencySet>)residency_set;
            [rset removeAllocation:buf];
            [rset commit];
            residency_dirty = false;
        }
    }

    void flush_residency() {
        if (!residency_set) return;
        if (@available(macOS 15.0, *)) {
            std::lock_guard<std::mutex> lk(residency_mutex);
            if (residency_dirty) {
                id<MTLResidencySet> rset = (id<MTLResidencySet>)residency_set;
                [rset commit];
                residency_dirty = false;
            }
        }
    }
};

MetalRuntime::~MetalRuntime() {
    destroy();
}

bool MetalRuntime::is_available() noexcept {
    @autoreleasepool {
        NSArray<id<MTLDevice>>* devs = MTLCopyAllDevices();
        if (devs && [devs count] > 0) {
            return true;
        }
        id<MTLDevice> def = MTLCreateSystemDefaultDevice();
        return def != nil;
    }
}

bool MetalRuntime::init(int device_ordinal, std::string* err) {
    destroy();
    @autoreleasepool {
        NSArray<id<MTLDevice>>* devs = MTLCopyAllDevices();
        id<MTLDevice> chosen = nil;

        if (devs && [devs count] > 0) {
            if (device_ordinal >= 0 && static_cast<NSUInteger>(device_ordinal) < [devs count]) {
                chosen = devs[static_cast<NSUInteger>(device_ordinal)];
            } else {
                // Prefer Apple Silicon unified memory device if ordinal out of range wasn't intended
                if (err) {
                    *err = "Metal device ordinal " + std::to_string(device_ordinal) +
                           " out of range (found " + std::to_string([devs count]) + " devices)";
                }
                return false;
            }
        } else {
            chosen = MTLCreateSystemDefaultDevice();
        }

        if (!chosen) {
            if (err) *err = "No Metal device available";
            return false;
        }

        id<MTLCommandQueue> q = [chosen newCommandQueue];
        if (!q) {
            if (err) *err = "Failed to create MTLCommandQueue";
            return false;
        }

        impl_ = new Impl();
        impl_->device      = chosen;
        impl_->queue       = q;
        impl_->initialized = true;

        if (@available(macOS 15.0, *)) {
            if ([chosen respondsToSelector:@selector(newResidencySetWithDescriptor:error:)] &&
                [q respondsToSelector:@selector(addResidencySet:)]) {
                MTLResidencySetDescriptor* rdesc = [[MTLResidencySetDescriptor alloc] init];
                rdesc.initialCapacity = 1024;
                NSError* rerr = nil;
                id<MTLResidencySet> rset = [chosen newResidencySetWithDescriptor:rdesc error:&rerr];
                if (rset) {
                    [q addResidencySet:rset];
                    impl_->residency_set = rset;
                }
            }
        }

        caps_ = MetalCapabilities{};
        caps_.device_name = nsstring_to_std([chosen name]);
        caps_.has_unified_memory = ([chosen hasUnifiedMemory] != NO);
        caps_.supports_apple11 = ([chosen supportsFamily:kFamilyApple11] != NO);
        caps_.supports_apple10 = ([chosen supportsFamily:kFamilyApple10] != NO);
        caps_.supports_apple9  = ([chosen supportsFamily:kFamilyApple9] != NO);
        caps_.supports_apple7  = ([chosen supportsFamily:kFamilyApple7] != NO);
        caps_.supports_metal4  = ([chosen supportsFamily:kFamilyMetal4] != NO);
        caps_.supports_metal3  = ([chosen supportsFamily:kFamilyMetal3] != NO);
        caps_.supports_tensor_ops = false;
        if (caps_.supports_metal4 && caps_.supports_apple10) {
            // Runtime-verify MSL 4.0 + MetalPerformancePrimitives tensor_ops availability
            static NSString* const kTensorProbeSrc =
                @"#include <metal_stdlib>\n"
                 "#include <metal_tensor>\n"
                 "#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\n"
                 "using namespace metal;\n"
                 "using namespace mpp::tensor_ops;\n"
                 "kernel void strix_tensor_probe(\n"
                 "    device float* X [[buffer(0)]],\n"
                 "    device float* Y [[buffer(1)]]) {\n"
                 "    threadgroup half sW[16 * 16];\n"
                 "    auto tW = tensor(sW, dextents<int32_t, 2>(16, 16));\n"
                 "    auto tX = tensor(X, dextents<int32_t, 2>(16, 16), array<int, 2>({1, 16}));\n"
                 "    matmul2d<matmul2d_descriptor(16, 16, static_cast<int>(dynamic_extent), false, true, true,\n"
                 "             matmul2d_descriptor::mode::multiply_accumulate),\n"
                 "             execution_simdgroups<4>> mm;\n"
                 "    auto cT = mm.get_destination_cooperative_tensor<decltype(tX), decltype(tW), float>();\n"
                 "    mm.run(tX, tW, cT);\n"
                 "    auto tY = tensor(Y, dextents<int32_t, 2>(16, 16), array<int, 2>({1, 16}));\n"
                 "    cT.store(tY);\n"
                 "}\n";
            MTLCompileOptions* probe_opts = [[MTLCompileOptions alloc] init];
            probe_opts.languageVersion = static_cast<MTLLanguageVersion>(4u << 16);
            NSError* probe_err = nil;
            id<MTLLibrary> probe_lib = [chosen newLibraryWithSource:kTensorProbeSrc options:probe_opts error:&probe_err];
            if (probe_lib) {
                id<MTLFunction> probe_fn = [probe_lib newFunctionWithName:@"strix_tensor_probe"];
                if (probe_fn) {
                    NSError* pso_err = nil;
                    id<MTLComputePipelineState> probe_pso = [chosen newComputePipelineStateWithFunction:probe_fn error:&pso_err];
                    caps_.supports_tensor_ops = (probe_pso != nil);
                }
            } else if (probe_err) {
                std::fprintf(stderr, "[strix-metal] Metal 4 tensor_ops probe skipped: %s\n",
                             nsstring_to_std([probe_err localizedDescription]).c_str());
            }
        }
        caps_.supports_metal41_packed_ops = false;
        if (caps_.supports_tensor_ops) {
            // Runtime-verify Metal 4.1 (MTLLanguageVersion4_1) sub-byte int4b_format + int2b_format matmul2d
            static NSString* const kPackedProbeSrc =
                @"#include <metal_stdlib>\n"
                 "#include <metal_tensor>\n"
                 "#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\n"
                 "using namespace metal;\n"
                 "using namespace mpp::tensor_ops;\n"
                 "kernel void strix_packed_probe(\n"
                 "    const device uchar* W4 [[buffer(0)]],\n"
                 "    const device uchar* W2 [[buffer(1)]],\n"
                 "    const device half*  X  [[buffer(2)]],\n"
                 "    device float*       Y  [[buffer(3)]]) {\n"
                 "    auto mX  = tensor((device half*)X, dextents<int32_t, 2>(32, 16), array<int, 2>({1, 32}));\n"
                 "    auto mW4 = tensor<device int4b_format, dextents<int32_t, 2>, tensor_inline>(\n"
                 "        (device uchar*)W4, dextents<int32_t, 2>(32, 64), array<int, 2>({1, 32}));\n"
                 "    auto mW2 = tensor<device int2b_format, dextents<int32_t, 2>, tensor_inline>(\n"
                 "        (device uchar*)W2, dextents<int32_t, 2>(32, 64), array<int, 2>({1, 32}));\n"
                 "    matmul2d<matmul2d_descriptor(16, 64, static_cast<int>(dynamic_extent), false, true, false,\n"
                 "             matmul2d_descriptor::mode::multiply), execution_simdgroups<4>> mm;\n"
                 "    auto c4 = mm.get_destination_cooperative_tensor<decltype(mX), decltype(mW4), float>();\n"
                 "    auto c2 = mm.get_destination_cooperative_tensor<decltype(mX), decltype(mW2), float>();\n"
                 "    mm.run(mX, mW4, c4);\n"
                 "    mm.run(mX, mW2, c2);\n"
                 "    auto mY = tensor(Y, dextents<int32_t, 2>(64, 16), array<int, 2>({1, 64}));\n"
                 "    c4.store(mY);\n"
                 "    c2.store(mY);\n"
                 "}\n";
            MTLCompileOptions* pk_opts = [[MTLCompileOptions alloc] init];
            pk_opts.languageVersion = static_cast<MTLLanguageVersion>((4u << 16) | 1u);
            NSError* pk_err = nil;
            id<MTLLibrary> pk_lib = [chosen newLibraryWithSource:kPackedProbeSrc options:pk_opts error:&pk_err];
            if (pk_lib) {
                id<MTLFunction> pk_fn = [pk_lib newFunctionWithName:@"strix_packed_probe"];
                if (pk_fn) {
                    NSError* pk_pso_err = nil;
                    id<MTLComputePipelineState> pk_pso = [chosen newComputePipelineStateWithFunction:pk_fn error:&pk_pso_err];
                    caps_.supports_metal41_packed_ops = (pk_pso != nil);
                }
            }
        }
        caps_.thread_execution_width = kMetalSimdWidth;
        caps_.max_threads_per_threadgroup = static_cast<uint32_t>([chosen maxThreadsPerThreadgroup].width);
        caps_.max_threadgroup_memory_length = static_cast<uint32_t>([chosen maxThreadgroupMemoryLength]);
        caps_.max_buffer_length = static_cast<uint64_t>([chosen maxBufferLength]);
        caps_.recommended_max_working_set_size = static_cast<uint64_t>([chosen recommendedMaxWorkingSetSize]);
        caps_.physical_memory_bytes = query_physical_memory_bytes();

        // Pre-allocate cached 16-byte dummy MTLResourceStorageModeShared buffer for optional shader slots.
        dummy_buf_ = alloc_buffer(kMetalDummyBufferBytes, 16);
        if (!dummy_buf_.valid()) {
            if (err) *err = "Failed to allocate 16-byte dummy shared MTLBuffer";
            destroy();
            return false;
        }
        std::memset(dummy_buf_.host_ptr, 0, dummy_buf_.size);
        return true;
    }
}

void MetalRuntime::destroy() {
    if (!impl_) return;
    wait_idle();
    @autoreleasepool {
        {
            std::lock_guard<std::mutex> lk(impl_->staging_mutex);
            for (auto& kv : impl_->cmd_staging_buffers) {
                for (auto& b : kv.second) free_buffer(b);
            }
            impl_->cmd_staging_buffers.clear();
            for (auto& b : impl_->transient_staging_buffers) free_buffer(b);
            impl_->transient_staging_buffers.clear();
        }
        free_buffer(dummy_buf_);
        {
            std::lock_guard<std::mutex> lk(impl_->lib_mutex);
            impl_->libraries.clear();
            impl_->default_lib_name.clear();
        }
        if (@available(macOS 15.0, *)) {
            if (impl_->residency_set) {
                if (impl_->queue && [impl_->queue respondsToSelector:@selector(removeResidencySet:)]) {
                    [impl_->queue removeResidencySet:(id<MTLResidencySet>)impl_->residency_set];
                }
                std::lock_guard<std::mutex> lk(impl_->residency_mutex);
                impl_->residency_set = nil;
                impl_->residency_dirty = false;
            }
        }
        impl_->queue       = nil;
        impl_->device      = nil;
        impl_->initialized = false;
    }
    delete impl_;
    impl_ = nullptr;
    caps_ = MetalCapabilities{};
}

bool MetalRuntime::is_initialized() const noexcept {
    return impl_ && impl_->initialized;
}

void* MetalRuntime::device_handle() const noexcept {
    return impl_ ? (__bridge void*)impl_->device : nullptr;
}

void* MetalRuntime::command_queue_handle() const noexcept {
    return impl_ ? (__bridge void*)impl_->queue : nullptr;
}

MetalBufferRef MetalRuntime::alloc_buffer(size_t bytes, size_t align) {
    MetalBufferRef ref{};
    if (!is_initialized() || bytes == 0) return ref;

    const size_t eff_align = std::max<size_t>(align, 16);
    const size_t aligned_bytes = align_up(bytes, eff_align);

    @autoreleasepool {
        id<MTLBuffer> buf = [impl_->device newBufferWithLength:static_cast<NSUInteger>(aligned_bytes)
                                                      options:MTLResourceStorageModeShared];
        if (!buf) return ref;

        void* ptr = [buf contents];
        if (!ptr) return ref;

        uint64_t gpu_addr = 0;
        if ([buf respondsToSelector:@selector(gpuAddress)]) {
            gpu_addr = static_cast<uint64_t>([buf gpuAddress]);
        }

        impl_->track_allocation(buf);

        ref.mtl_buffer  = (void*)CFBridgingRetain(buf);
        ref.gpu_address = gpu_addr;
        ref.host_ptr    = ptr;
        ref.size        = aligned_bytes;
        ref.offset      = 0;
        ref.is_suballoc = false;
        ref.is_no_copy  = false;
    }
    return ref;
}

MetalBufferRef MetalRuntime::wrap_no_copy(void* aligned_host_ptr,
                                          size_t bytes,
                                          void (*custom_dealloc)(void* ptr, size_t len)) {
    MetalBufferRef ref{};
    if (!is_initialized() || !aligned_host_ptr || bytes == 0) return ref;

    const uintptr_t addr = reinterpret_cast<uintptr_t>(aligned_host_ptr);
    if ((addr & (kDarwinPageSize - 1)) != 0 || (bytes & (kDarwinPageSize - 1)) != 0) {
        return ref;
    }

    @autoreleasepool {
        void (^dealloc_block)(void*, NSUInteger) = nil;
        if (custom_dealloc) {
            dealloc_block = ^(void* p, NSUInteger l) {
                custom_dealloc(p, static_cast<size_t>(l));
            };
        }
        id<MTLBuffer> buf = [impl_->device newBufferWithBytesNoCopy:aligned_host_ptr
                                                            length:static_cast<NSUInteger>(bytes)
                                                           options:MTLResourceStorageModeShared
                                                       deallocator:dealloc_block];
        if (!buf) return ref;

        uint64_t gpu_addr = 0;
        if ([buf respondsToSelector:@selector(gpuAddress)]) {
            gpu_addr = static_cast<uint64_t>([buf gpuAddress]);
        }

        impl_->track_allocation(buf);

        ref.mtl_buffer  = (void*)CFBridgingRetain(buf);
        ref.gpu_address = gpu_addr;
        ref.host_ptr    = aligned_host_ptr;
        ref.size        = bytes;
        ref.offset      = 0;
        ref.is_suballoc = false;
        ref.is_no_copy  = true;
    }
    return ref;
}

void MetalRuntime::free_buffer(MetalBufferRef& ref) {
    if (ref.mtl_buffer && !ref.is_suballoc) {
        @autoreleasepool {
            id<MTLBuffer> released = (__bridge_transfer id<MTLBuffer>)ref.mtl_buffer;
            if (impl_) {
                impl_->untrack_allocation(released);
            }
            (void)released;
        }
    }
    ref = MetalBufferRef{};
}

bool MetalRuntime::load_library_from_source(const std::string& msl_source,
                                            const std::string& lib_name,
                                            std::string* err) {
    if (!is_initialized()) {
        if (err) *err = "MetalRuntime not initialized";
        return false;
    }
    if (msl_source.empty()) {
        if (err) *err = "Empty MSL shader source";
        return false;
    }

    @autoreleasepool {
        NSString* src = [[NSString alloc] initWithBytes:msl_source.data()
                                                 length:static_cast<NSUInteger>(msl_source.size())
                                               encoding:NSUTF8StringEncoding];
        if (!src) {
            if (err) *err = "Invalid UTF-8 in MSL shader source";
            return false;
        }

        MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
        if (caps_.supports_metal41_packed_ops) {
            opts.languageVersion = static_cast<MTLLanguageVersion>((4u << 16) | 1u);
            opts.preprocessorMacros = @{
                @"STRIX_METAL_HAS_TENSOR": @"1",
                @"STRIX_METAL_HAS_PACKED_TENSOR": @"1"
            };
        } else if (caps_.supports_tensor_ops) {
            opts.languageVersion = static_cast<MTLLanguageVersion>(4u << 16);
            opts.preprocessorMacros = @{ @"STRIX_METAL_HAS_TENSOR": @"1" };
        }
        if ([opts respondsToSelector:@selector(setMathMode:)]) {
            // Preserve strict IEEE where needed or default fast math on Metal 3/4
        } else if ([opts respondsToSelector:@selector(setFastMathEnabled:)]) {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
            [opts setFastMathEnabled:YES];
#pragma clang diagnostic pop
        }

        // CRITICAL per SKILL.md: always initialize NSError* ns_err = nil before passing &ns_err!
        NSError* ns_err = nil;
        id<MTLLibrary> lib = [impl_->device newLibraryWithSource:src options:opts error:&ns_err];
        if (!lib) {
            if (err) {
                *err = "MSL compilation failed (" + lib_name + "): " +
                       (ns_err ? nsstring_to_std([ns_err localizedDescription]) : std::string("unknown error"));
            }
            return false;
        }

        std::string key = lib_name.empty() ? std::string("default") : lib_name;
        std::lock_guard<std::mutex> lk(impl_->lib_mutex);
        impl_->libraries[key] = lib;
        if (impl_->default_lib_name.empty()) impl_->default_lib_name = key;
        return true;
    }
}

bool MetalRuntime::load_library_from_source_file(const std::string& metal_path,
                                                 const std::string& lib_name,
                                                 std::string* err) {
    std::ifstream ifs(metal_path, std::ios::binary);
    if (!ifs) {
        if (err) *err = "Failed to open MSL file: " + metal_path;
        return false;
    }
    std::ostringstream oss;
    oss << ifs.rdbuf();
    std::string key = lib_name;
    if (key.empty()) {
        key = std::filesystem::path(metal_path).stem().string();
    }
    return load_library_from_source(oss.str(), key, err);
}

bool MetalRuntime::load_library_from_metallib(const std::string& metallib_path,
                                              const std::string& lib_name,
                                              std::string* err) {
    if (!is_initialized()) {
        if (err) *err = "MetalRuntime not initialized";
        return false;
    }
    @autoreleasepool {
        NSString* path_ns = [NSString stringWithUTF8String:metallib_path.c_str()];
        NSURL* url = path_ns ? [NSURL fileURLWithPath:path_ns] : nil;
        if (!url) {
            if (err) *err = "Invalid metallib path: " + metallib_path;
            return false;
        }
        NSError* ns_err = nil;
        id<MTLLibrary> lib = [impl_->device newLibraryWithURL:url error:&ns_err];
        if (!lib) {
            if (err) {
                *err = "Failed to load metallib '" + metallib_path + "': " +
                       (ns_err ? nsstring_to_std([ns_err localizedDescription]) : std::string("unknown error"));
            }
            return false;
        }
        std::string key = lib_name.empty() ? std::string("default") : lib_name;
        std::lock_guard<std::mutex> lk(impl_->lib_mutex);
        impl_->libraries[key] = lib;
        if (impl_->default_lib_name.empty()) impl_->default_lib_name = key;
        return true;
    }
}

bool MetalRuntime::load_shader_directory(const std::string& shader_dir,
                                         std::string* err,
                                         const std::string& metallib_path_if_present) {
    if (!is_initialized()) {
        if (err) *err = "MetalRuntime not initialized";
        return false;
    }
    namespace fs = std::filesystem;
    std::error_code ec;
    if (!metallib_path_if_present.empty() && fs::exists(metallib_path_if_present, ec)) {
        if (load_library_from_metallib(metallib_path_if_present, "metallib", err)) {
            return true;
        }
    }
    if (!fs::exists(shader_dir, ec) || !fs::is_directory(shader_dir, ec)) {
        if (err) *err = "Metal shader directory not found: " + shader_dir;
        return false;
    }

    size_t loaded = 0;
    for (const auto& entry : fs::directory_iterator(shader_dir, ec)) {
        if (!entry.is_regular_file()) continue;
        if (entry.path().extension() != ".metal") continue;
        std::string sub_err;
        if (!load_library_from_source_file(entry.path().string(), entry.path().stem().string(), &sub_err)) {
            if (err) *err = sub_err;
            return false;
        }
        ++loaded;
    }
    if (loaded == 0) {
        if (err) *err = "No .metal shaders found in " + shader_dir;
        return false;
    }
    return true;
}

MetalComputePipeline MetalRuntime::create_pipeline(const std::string& fn_name,
                                                   const std::string& lib_name,
                                                   const std::vector<MetalSpecEntry>& specs,
                                                   std::string* err) {
    MetalComputePipeline out{};
    if (!is_initialized()) {
        if (err) *err = "MetalRuntime not initialized";
        return out;
    }

    @autoreleasepool {
        id<MTLLibrary> target_lib = nil;
        std::vector<id<MTLLibrary>> candidate_libs;
        {
            std::lock_guard<std::mutex> lk(impl_->lib_mutex);
            if (!lib_name.empty()) {
                auto it = impl_->libraries.find(lib_name);
                if (it != impl_->libraries.end()) target_lib = it->second;
            } else {
                if (!impl_->default_lib_name.empty()) {
                    auto it = impl_->libraries.find(impl_->default_lib_name);
                    if (it != impl_->libraries.end()) candidate_libs.push_back(it->second);
                }
                for (const auto& kv : impl_->libraries) {
                    candidate_libs.push_back(kv.second);
                }
            }
        }

        NSString* ns_fn = [NSString stringWithUTF8String:fn_name.c_str()];
        if (!ns_fn) {
            if (err) *err = "Invalid kernel function name";
            return out;
        }

        MTLFunctionConstantValues* fcv = nil;
        if (!specs.empty()) {
            fcv = [[MTLFunctionConstantValues alloc] init];
            for (const auto& s : specs) {
                uint32_t v = s.value;
                [fcv setConstantValue:&v type:MTLDataTypeUInt atIndex:static_cast<NSUInteger>(s.index)];
            }
        }

        auto resolve_fn = [&](id<MTLLibrary> lib, NSError** out_err) -> id<MTLFunction> {
            if (!lib) return nil;
            if (fcv) {
                return [lib newFunctionWithName:ns_fn constantValues:fcv error:out_err];
            }
            return [lib newFunctionWithName:ns_fn];
        };

        id<MTLFunction> fn = nil;
        NSError* fn_err = nil;
        if (target_lib) {
            fn = resolve_fn(target_lib, &fn_err);
        } else {
            for (id<MTLLibrary> lib : candidate_libs) {
                fn_err = nil;
                fn = resolve_fn(lib, &fn_err);
                if (fn) break;
            }
        }

        if (!fn) {
            if (err) {
                *err = "Metal kernel function '" + fn_name + "' not found" +
                       (fn_err ? (": " + nsstring_to_std([fn_err localizedDescription])) : "");
            }
            return out;
        }

        MTLComputePipelineDescriptor* desc = [[MTLComputePipelineDescriptor alloc] init];
        [desc setComputeFunction:fn];
        [desc setLabel:ns_fn];

        NSError* pso_err = nil;
        id<MTLComputePipelineState> pso =
            [impl_->device newComputePipelineStateWithDescriptor:desc
                                                         options:MTLPipelineOptionNone
                                                      reflection:nil
                                                           error:&pso_err];
        if (!pso) {
            if (err) {
                *err = "Failed to create Metal compute pipeline '" + fn_name + "': " +
                       (pso_err ? nsstring_to_std([pso_err localizedDescription]) : std::string("unknown error"));
            }
            return out;
        }

        out.mtl_pipeline = (void*)CFBridgingRetain(pso);
        out.thread_execution_width = static_cast<uint32_t>([pso threadExecutionWidth]);
        out.max_total_threads_per_threadgroup = static_cast<uint32_t>([pso maxTotalThreadsPerThreadgroup]);
        out.static_threadgroup_memory_length = static_cast<uint32_t>([pso staticThreadgroupMemoryLength]);
        out.name = fn_name;
        return out;
    }
}

void MetalRuntime::destroy_pipeline(MetalComputePipeline& p) {
    if (p.mtl_pipeline) {
        @autoreleasepool {
            id<MTLComputePipelineState> released =
                (__bridge_transfer id<MTLComputePipelineState>)p.mtl_pipeline;
            (void)released;
        }
    }
    p = MetalComputePipeline{};
}

void* MetalRuntime::begin_step_command_buffer() {
    if (!is_initialized()) return nullptr;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [impl_->queue commandBuffer];
        if (!cb) return nullptr;
        return (void*)CFBridgingRetain(cb);
    }
}

void* MetalRuntime::begin_compute_encoder(void* cmd_buf) {
    if (!cmd_buf) return nullptr;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cmd_buf;
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (!enc) return nullptr;
        return (void*)CFBridgingRetain(enc);
    }
}

void MetalRuntime::encoder_set_pipeline(void* encoder, const MetalComputePipeline& pipe) {
    if (!encoder || !pipe.valid()) return;
    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)encoder;
    id<MTLComputePipelineState> pso = (__bridge id<MTLComputePipelineState>)pipe.mtl_pipeline;
    [enc setComputePipelineState:pso];
}

void MetalRuntime::encoder_set_buffer(void* encoder, const MetalBufferRef* buf, size_t offset, uint32_t index) {
    if (!encoder) return;
    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)encoder;
    const MetalBufferRef* target = (buf && buf->valid()) ? buf : &dummy_buf_;
    const size_t total_off = (buf && buf->valid()) ? (target->offset + offset) : 0;
    id<MTLBuffer> mtl_buf = (__bridge id<MTLBuffer>)target->mtl_buffer;
    [enc setBuffer:mtl_buf offset:static_cast<NSUInteger>(total_off) atIndex:static_cast<NSUInteger>(index)];
}

void MetalRuntime::encoder_set_bytes(void* encoder,
                                     const void* data,
                                     size_t bytes,
                                     uint32_t index,
                                     void* cmd_buf_for_staging) {
    if (!encoder || !data || bytes == 0) return;
    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)encoder;
    if (bytes <= kMetalMaxInlineBytes) {
        [enc setBytes:data length:static_cast<NSUInteger>(bytes) atIndex:static_cast<NSUInteger>(index)];
        return;
    }
    @autoreleasepool {
        // Exceeds Metal's 4096 B setBytes limit: automatically stage into shared MTLBuffer!
        MetalBufferRef staged = alloc_buffer(bytes, 256);
        if (!staged.valid()) return;
        std::memcpy(staged.host_ptr, data, bytes);
        id<MTLBuffer> mtl_buf = (__bridge id<MTLBuffer>)staged.mtl_buffer;
        [enc setBuffer:mtl_buf offset:0 atIndex:static_cast<NSUInteger>(index)];

        std::lock_guard<std::mutex> lk(impl_->staging_mutex);
        if (cmd_buf_for_staging) {
            impl_->cmd_staging_buffers[cmd_buf_for_staging].push_back(staged);
        } else {
            impl_->transient_staging_buffers.push_back(staged);
        }
    }
}

bool MetalRuntime::encoder_set_threadgroup_memory(void* encoder, size_t bytes, uint32_t index) {
    if (!encoder) return false;
    if (bytes > kMetalMaxThreadgroupMem) {
        return false; // Hard Apple Silicon 32 KiB cap
    }
    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)encoder;
    [enc setThreadgroupMemoryLength:static_cast<NSUInteger>(bytes) atIndex:static_cast<NSUInteger>(index)];
    return true;
}

void MetalRuntime::encoder_dispatch_threadgroups(void* encoder,
                                               uint32_t gx, uint32_t gy, uint32_t gz,
                                               uint32_t tx, uint32_t ty, uint32_t tz) {
    if (!encoder || gx == 0 || gy == 0 || gz == 0) return;
    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)encoder;
    MTLSize groups  = MTLSizeMake(gx, gy, gz);
    MTLSize threads = MTLSizeMake(tx, ty, tz);
    [enc dispatchThreadgroups:groups threadsPerThreadgroup:threads];
}

void MetalRuntime::encoder_dispatch_threads(void* encoder,
                                          uint32_t total_x, uint32_t total_y, uint32_t total_z,
                                          uint32_t tx, uint32_t ty, uint32_t tz) {
    if (!encoder || total_x == 0 || total_y == 0 || total_z == 0) return;
    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)encoder;
    MTLSize grid    = MTLSizeMake(total_x, total_y, total_z);
    MTLSize threads = MTLSizeMake(tx, ty, tz);
    [enc dispatchThreads:grid threadsPerThreadgroup:threads];
}

void MetalRuntime::encoder_memory_barrier(void* encoder) {
    if (!encoder) return;
    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)encoder;
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
}

void MetalRuntime::end_encoder(void* encoder) {
    if (!encoder) return;
    @autoreleasepool {
        id<MTLComputeCommandEncoder> enc = (__bridge_transfer id<MTLComputeCommandEncoder>)encoder;
        [enc endEncoding];
    }
}

double MetalRuntime::commit_and_wait(void* cmd_buf) {
    if (!cmd_buf) return 0.0;
    const auto t0 = std::chrono::steady_clock::now();
    if (impl_) impl_->flush_residency();
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge_transfer id<MTLCommandBuffer>)cmd_buf;
        [cb commit];
        [cb waitUntilCompleted];
    }
    if (impl_) {
        std::vector<MetalBufferRef> to_free;
        {
            std::lock_guard<std::mutex> lk(impl_->staging_mutex);
            auto it = impl_->cmd_staging_buffers.find(cmd_buf);
            if (it != impl_->cmd_staging_buffers.end()) {
                to_free = std::move(it->second);
                impl_->cmd_staging_buffers.erase(it);
            }
        }
        for (auto& b : to_free) free_buffer(b);
    }
    const auto t1 = std::chrono::steady_clock::now();
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

uint64_t MetalRuntime::commit_async(void* cmd_buf,
                                    void (*on_complete)(void* user_data),
                                    void* user_data) {
    if (!is_initialized() || !cmd_buf) return 0;

    uint64_t ticket = 0;
    {
        std::lock_guard<std::mutex> lk(impl_->ticket_mutex);
        ticket = impl_->next_ticket++;
        impl_->ticket_done[ticket] = false;
    }

    Impl* impl_ptr = impl_;
    impl_ptr->flush_residency();
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge_transfer id<MTLCommandBuffer>)cmd_buf;
        void* key_ptr = cmd_buf;
        [cb addCompletedHandler:^(id<MTLCommandBuffer> _Nonnull) {
            if (on_complete) on_complete(user_data);
            {
                std::lock_guard<std::mutex> slk(impl_ptr->staging_mutex);
                auto it = impl_ptr->cmd_staging_buffers.find(key_ptr);
                if (it != impl_ptr->cmd_staging_buffers.end()) {
                    for (auto& b : it->second) {
                        if (b.mtl_buffer && !b.is_suballoc) {
                            id<MTLBuffer> rel = (__bridge_transfer id<MTLBuffer>)b.mtl_buffer;
                            (void)rel;
                        }
                    }
                    impl_ptr->cmd_staging_buffers.erase(it);
                }
            }
            {
                std::lock_guard<std::mutex> tlk(impl_ptr->ticket_mutex);
                impl_ptr->ticket_done[ticket] = true;
            }
            impl_ptr->ticket_cv.notify_all();
        }];
        [cb commit];
    }
    return ticket;
}

bool MetalRuntime::poll_ticket(uint64_t ticket) const {
    if (!impl_ || ticket == 0) return true;
    std::lock_guard<std::mutex> lk(impl_->ticket_mutex);
    auto it = impl_->ticket_done.find(ticket);
    if (it == impl_->ticket_done.end()) return true;
    return it->second;
}

void MetalRuntime::wait_ticket(uint64_t ticket) {
    if (!impl_ || ticket == 0) return;
    std::unique_lock<std::mutex> lk(impl_->ticket_mutex);
    impl_->ticket_cv.wait(lk, [&]() {
        auto it = impl_->ticket_done.find(ticket);
        return it == impl_->ticket_done.end() || it->second;
    });
    impl_->ticket_done.erase(ticket);
}

void MetalRuntime::wait_idle() {
    if (!is_initialized()) return;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [impl_->queue commandBuffer];
        if (cb) {
            [cb commit];
            [cb waitUntilCompleted];
        }
    }
    std::unique_lock<std::mutex> lk(impl_->ticket_mutex);
    impl_->ticket_cv.wait(lk, [&]() {
        for (const auto& kv : impl_->ticket_done) {
            if (!kv.second) return false;
        }
        return true;
    });
    impl_->ticket_done.clear();
}

MetalTransferSlot MetalRuntime::create_transfer_slot(size_t bytes) {
    MetalTransferSlot slot{};
    slot.staging_buffer = alloc_buffer(bytes, kDarwinPageSize);
    slot.ticket = 0;
    slot.in_flight = false;
    return slot;
}

void MetalRuntime::destroy_transfer_slot(MetalTransferSlot& slot) {
    if (slot.in_flight && slot.ticket != 0) {
        wait_ticket(slot.ticket);
    }
    free_buffer(slot.staging_buffer);
    slot = MetalTransferSlot{};
}

uint64_t MetalRuntime::submit_async_blit_copy(const MetalBufferRef& src,
                                              size_t src_offset,
                                              const MetalBufferRef& dst,
                                              size_t dst_offset,
                                              size_t bytes,
                                              void (*on_complete)(void* user_data),
                                              void* user_data) {
    return submit_async_blit_copy_regions(src, dst, &src_offset, &dst_offset, &bytes, 1u, on_complete, user_data);
}

uint64_t MetalRuntime::submit_async_blit_copy_regions(const MetalBufferRef& src,
                                                      const MetalBufferRef& dst,
                                                      const size_t* src_offsets,
                                                      const size_t* dst_offsets,
                                                      const size_t* sizes,
                                                      uint32_t count,
                                                      void (*on_complete)(void* user_data),
                                                      void* user_data) {
    if (!is_initialized() || !src.valid() || !dst.valid() || count == 0 || !src_offsets || !dst_offsets || !sizes) {
        return 0;
    }

    @autoreleasepool {
        id<MTLCommandBuffer> cb = [impl_->queue commandBuffer];
        if (!cb) return 0;
        id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
        if (!blit) return 0;

        id<MTLBuffer> sbuf = (__bridge id<MTLBuffer>)src.mtl_buffer;
        id<MTLBuffer> dbuf = (__bridge id<MTLBuffer>)dst.mtl_buffer;
        for (uint32_t i = 0; i < count; ++i) {
            if (sizes[i] == 0) continue;
            [blit copyFromBuffer:sbuf
                    sourceOffset:static_cast<NSUInteger>(src.offset + src_offsets[i])
                        toBuffer:dbuf
               destinationOffset:static_cast<NSUInteger>(dst.offset + dst_offsets[i])
                            size:static_cast<NSUInteger>(sizes[i])];
        }
        [blit endEncoding];
        void* cb_retained = (void*)CFBridgingRetain(cb);
        return commit_async(cb_retained, on_complete, user_data);
    }
}

// ============================================================================
// MetalMegaArena (16 KiB-aligned MTLResourceStorageModeShared Sub-Allocator)
// ============================================================================
MetalMegaArena::~MetalMegaArena() {
    destroy();
}

MetalMegaArena::MetalMegaArena(MetalMegaArena&& other) noexcept
    : rt_(other.rt_)
    , default_slab_bytes_(other.default_slab_bytes_)
    , page_align_(other.page_align_)
    , slabs_(std::move(other.slabs_))
    , aliased_buffers_(std::move(other.aliased_buffers_))
    , total_allocated_(other.total_allocated_)
    , total_slab_bytes_(other.total_slab_bytes_) {
    other.rt_ = nullptr;
    other.total_allocated_ = 0;
    other.total_slab_bytes_ = 0;
}

MetalMegaArena& MetalMegaArena::operator=(MetalMegaArena&& other) noexcept {
    if (this != &other) {
        destroy();
        rt_ = other.rt_;
        default_slab_bytes_ = other.default_slab_bytes_;
        page_align_ = other.page_align_;
        slabs_ = std::move(other.slabs_);
        aliased_buffers_ = std::move(other.aliased_buffers_);
        total_allocated_ = other.total_allocated_;
        total_slab_bytes_ = other.total_slab_bytes_;
        other.rt_ = nullptr;
        other.total_allocated_ = 0;
        other.total_slab_bytes_ = 0;
    }
    return *this;
}

void MetalMegaArena::init(MetalRuntime* rt, size_t default_slab_bytes, size_t page_align) {
    destroy();
    rt_ = rt;
    default_slab_bytes_ = std::max<size_t>(default_slab_bytes, kDarwinPageSize);
    page_align_ = std::max<size_t>(page_align, kDarwinPageSize);
}

void MetalMegaArena::destroy() {
    if (rt_) {
        for (auto& s : slabs_) rt_->free_buffer(s.ref);
        for (auto& b : aliased_buffers_) rt_->free_buffer(b);
    }
    slabs_.clear();
    aliased_buffers_.clear();
    total_allocated_ = 0;
    total_slab_bytes_ = 0;
}

bool MetalMegaArena::add_slab(size_t min_bytes) {
    if (!rt_ || !rt_->is_initialized()) return false;
    const size_t slab_bytes = align_up(std::max(default_slab_bytes_, min_bytes), page_align_);
    MetalBufferRef buf = rt_->alloc_buffer(slab_bytes, page_align_);
    if (!buf.valid()) return false;
    total_slab_bytes_ += buf.size;
    slabs_.push_back(Slab{buf, 0});
    return true;
}

MetalBufferRef MetalMegaArena::alloc(size_t bytes, size_t align) {
    MetalBufferRef out{};
    if (!rt_ || bytes == 0) return out;
    const size_t eff_align = std::max<size_t>(align, 64);

    for (auto& s : slabs_) {
        const size_t aligned_off = align_up(s.cursor, eff_align);
        if (aligned_off + bytes <= s.ref.size) {
            out.mtl_buffer  = s.ref.mtl_buffer;
            out.gpu_address = s.ref.gpu_address ? (s.ref.gpu_address + aligned_off) : 0;
            out.host_ptr    = static_cast<uint8_t*>(s.ref.host_ptr) + aligned_off;
            out.size        = bytes;
            out.offset      = aligned_off;
            out.is_suballoc = true;
            out.is_no_copy  = false;
            s.cursor        = aligned_off + bytes;
            total_allocated_ += bytes;
            return out;
        }
    }

    if (!add_slab(bytes + eff_align)) return out;
    auto& s = slabs_.back();
    const size_t aligned_off = align_up(s.cursor, eff_align);
    out.mtl_buffer  = s.ref.mtl_buffer;
    out.gpu_address = s.ref.gpu_address ? (s.ref.gpu_address + aligned_off) : 0;
    out.host_ptr    = static_cast<uint8_t*>(s.ref.host_ptr) + aligned_off;
    out.size        = bytes;
    out.offset      = aligned_off;
    out.is_suballoc = true;
    out.is_no_copy  = false;
    s.cursor        = aligned_off + bytes;
    total_allocated_ += bytes;
    return out;
}

MetalBufferRef MetalMegaArena::alloc_copy(const void* src, size_t bytes, size_t align) {
    MetalBufferRef out = alloc(bytes, align);
    if (out.valid() && src && bytes > 0) {
        std::memcpy(out.host_ptr, src, bytes);
    }
    return out;
}

MetalBufferRef MetalMegaArena::alloc_zeroed(size_t bytes, size_t align) {
    MetalBufferRef out = alloc(bytes, align);
    if (out.valid() && bytes > 0) {
        std::memset(out.host_ptr, 0, bytes);
    }
    return out;
}

MetalBufferRef MetalMegaArena::alias_or_alloc(void* host_ptr, size_t bytes, bool* out_aliased) {
    if (out_aliased) *out_aliased = false;
    if (!rt_ || !host_ptr || bytes == 0) return {};

    const uintptr_t addr = reinterpret_cast<uintptr_t>(host_ptr);
    if ((addr & (kDarwinPageSize - 1)) == 0 && (bytes & (kDarwinPageSize - 1)) == 0) {
        MetalBufferRef no_copy = rt_->wrap_no_copy(host_ptr, bytes, nullptr);
        if (no_copy.valid()) {
            aliased_buffers_.push_back(no_copy);
            total_allocated_ += bytes;
            total_slab_bytes_ += bytes;
            if (out_aliased) *out_aliased = true;
            return no_copy;
        }
    }
    return alloc_copy(host_ptr, bytes, kDarwinPageSize);
}

} // namespace strix

#endif // defined(__APPLE__) && STRIX_HAS_METAL
