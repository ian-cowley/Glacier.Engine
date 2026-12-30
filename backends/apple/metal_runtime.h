#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#ifndef STRIX_HAS_METAL
#  if defined(__APPLE__)
#    define STRIX_HAS_METAL 1
#  else
#    define STRIX_HAS_METAL 0
#  endif
#endif

namespace strix {

// Apple Silicon hardware & Metal 3/4 invariants (see .agents/skills/glacier-apple-metal/SKILL.md).
inline constexpr size_t   kDarwinPageSize          = 16384ULL; // 16 KiB Apple Silicon page alignment
inline constexpr size_t   kMetalMaxInlineBytes     = 4096ULL;  // setBytes:length:atIndex: hardware cap
inline constexpr size_t   kMetalDummyBufferBytes   = 16ULL;    // Minimum non-null shared dummy buffer
inline constexpr uint32_t kMetalMaxThreadgroupMem  = 32768u;   // 32 KiB per-threadgroup shared memory cap
inline constexpr uint32_t kMetalSimdWidth          = 32u;      // Apple Silicon simdgroup execution width

// Handle to an Apple Metal buffer allocated with MTLResourceStorageModeShared (zero-copy UMA)
// or sub-allocated from a MetalMegaArena slab.
// Note: opaque `mtl_buffer` stores a retained `id<MTLBuffer>` (never exposed as ObjC in this header
// so pure C++20 translation units and Windows/Linux builds can include this header cleanly).
struct MetalBufferRef {
    void*    mtl_buffer  = nullptr; // Opaque retained id<MTLBuffer>
    uint64_t gpu_address = 0;       // 64-bit GPU address when supported (Metal 3/4)
    void*    host_ptr    = nullptr; // Zero-copy UMA pointer ([MTLBuffer contents] + offset)
    size_t   size        = 0;
    size_t   offset      = 0;       // Offset within parent slab when is_suballoc == true
    bool     is_suballoc = false;
    bool     is_no_copy  = false;

    bool valid() const noexcept { return mtl_buffer != nullptr && host_ptr != nullptr; }
};

// Function constant specialization entry ([[function_constant(index)]]).
struct MetalSpecEntry {
    uint32_t index = 0;
    uint32_t value = 0;
};

struct MetalComputePipeline {
    void*       mtl_pipeline                      = nullptr; // Opaque retained id<MTLComputePipelineState>
    uint32_t    thread_execution_width            = 32;
    uint32_t    max_total_threads_per_threadgroup = 1024;
    uint32_t    static_threadgroup_memory_length  = 0;
    std::string name;

    bool valid() const noexcept { return mtl_pipeline != nullptr; }
};

struct MetalCapabilities {
    std::string device_name;
    bool        has_unified_memory             = false;
    bool        supports_apple7                = false; // M1+ (MTLGPUFamilyApple7 = 1007)
    bool        supports_apple9                = false; // M3+ (MTLGPUFamilyApple9 = 1009)
    bool        supports_apple10               = false; // M4/M5 (MTLGPUFamilyApple10 = 1010)
    bool        supports_apple11               = false; // M6 (MTLGPUFamilyApple11 = 1011)
    bool        supports_metal3                = false; // MTLGPUFamilyMetal3 = 5001
    bool        supports_metal4                = false; // M6 Metal 4 (MTLGPUFamilyMetal4 = 5002)
    bool        supports_tensor_ops            = false; // Metal 4 Neural Accelerators (mpp::tensor_ops::matmul2d)
    bool        supports_metal41_packed_ops    = false; // Metal 4.1 sub-byte packed tensor ops (int4b/int2b)
    uint32_t    thread_execution_width         = 32;
    uint32_t    max_threads_per_threadgroup    = 1024;
    uint32_t    max_threadgroup_memory_length  = kMetalMaxThreadgroupMem;
    uint64_t    max_buffer_length              = 0;
    uint64_t    recommended_max_working_set_size = 0;
    uint64_t    physical_memory_bytes          = 0;
};

// Reusable host-visible staging slot for asynchronous Tier 1 / Tier 2 -> Tier 0 promotion
// (on UMA, Tier 0 and Tier 1 can also alias zero-copy via MetalMegaArena::alias_or_alloc).
struct MetalTransferSlot {
    MetalBufferRef staging_buffer{};
    uint64_t       ticket    = 0;
    bool           in_flight = false;

    bool   valid() const noexcept { return staging_buffer.valid(); }
    void*  mapped_ptr() const noexcept { return staging_buffer.host_ptr; }
    size_t capacity_bytes() const noexcept { return staging_buffer.size; }
};

// macOS external/USB storage guard (avoids wiring USB-backed mmap into Metal IOGPU).
// Always returns false on non-Apple platforms.
bool is_external_storage_fs_flags(bool is_local,
                                  bool is_removable,
                                  const char* mount_on_name,
                                  bool iokit_external) noexcept;
bool is_external_storage_fd(int fd) noexcept;

// Bare-metal Apple Silicon Metal 3/4 runtime using pure C++20 public ABI.
// Implemented in backends/apple/metal_runtime.mm (Objective-C++20 with -fobjc-arc).
class MetalRuntime {
public:
    MetalRuntime() = default;
    ~MetalRuntime();

    MetalRuntime(const MetalRuntime&) = delete;
    MetalRuntime& operator=(const MetalRuntime&) = delete;

    // Probe availability without crashing on non-Apple platforms.
    static bool is_available() noexcept;

    bool init(int device_ordinal = 0, std::string* err = nullptr);
    void destroy();

    bool is_initialized() const noexcept;
    const MetalCapabilities& caps() const noexcept { return caps_; }
    void* device_handle() const noexcept;
    void* command_queue_handle() const noexcept;

    // Pre-allocated 16-byte MTLResourceStorageModeShared dummy buffer bound for optional/null shader slots.
    const MetalBufferRef& dummy_buffer() const noexcept { return dummy_buf_; }
    void* dummy_buffer_handle() const noexcept { return dummy_buf_.mtl_buffer; }

    // --- Zero-Copy UMA Buffer Management (MTLResourceStorageModeShared) ---
    // Allocates `bytes` aligned up to `align` (default 16384 B Darwin page alignment).
    MetalBufferRef alloc_buffer(size_t bytes, size_t align = kDarwinPageSize);

    // Wraps an existing 16 KiB page-aligned host allocation or mmap region via newBufferWithBytesNoCopy.
    // Returns invalid MetalBufferRef if pointer or byte size is not 16384 B aligned or device rejects no-copy.
    MetalBufferRef wrap_no_copy(void* aligned_host_ptr,
                                size_t bytes,
                                void (*custom_dealloc)(void* ptr, size_t len) = nullptr);

    void free_buffer(MetalBufferRef& ref);

    // --- Shader Library & Compute Pipeline Creation ---
    // Default path: runtime MSL compilation via [MTLDevice newLibraryWithSource:options:error:]
    // (works with Xcode CLT only, without requiring full Xcode / offline metallib).
    bool load_library_from_source(const std::string& msl_source,
                                  const std::string& lib_name = "default",
                                  std::string* err = nullptr);

    bool load_library_from_source_file(const std::string& metal_path,
                                       const std::string& lib_name = "",
                                       std::string* err = nullptr);

    // Optional precompiled .metallib path via [MTLDevice newLibraryWithURL:error:].
    bool load_library_from_metallib(const std::string& metallib_path,
                                    const std::string& lib_name = "default",
                                    std::string* err = nullptr);

    // Loads all *.metal files in `shader_dir` using runtime MSL compilation (default).
    // If `metallib_path_if_present` is non-empty and exists on disk, loads it first as fallback/primary.
    bool load_shader_directory(const std::string& shader_dir,
                               std::string* err = nullptr,
                               const std::string& metallib_path_if_present = "");

    MetalComputePipeline create_pipeline(const std::string& fn_name,
                                         const std::string& lib_name = "",
                                         const std::vector<MetalSpecEntry>& specs = {},
                                         std::string* err = nullptr);

    void destroy_pipeline(MetalComputePipeline& p);

    // --- Unified Single-MTLCommandBuffer + MTLComputeCommandEncoder Step Batching ---
    // Callers bracket a token step with begin_step_command_buffer() -> begin_compute_encoder()
    // -> multiple dispatches + memory barriers -> end_encoder() -> commit_and_wait() / commit_async().
    void* begin_step_command_buffer();
    void* begin_compute_encoder(void* cmd_buf);

    void encoder_set_pipeline(void* encoder, const MetalComputePipeline& pipe);

    // Binds `buf` (or the 16-byte dummy shared buffer if buf == nullptr or !buf->valid()).
    void encoder_set_buffer(void* encoder, const MetalBufferRef* buf, size_t offset, uint32_t index);

    // Enforces Metal's 4096-byte setBytes:length:atIndex: limit:
    //   - bytes <= 4096: uses [encoder setBytes:data length:bytes atIndex:index]
    //   - bytes >  4096: automatically stages into a shared MTLBuffer ring and binds via setBuffer:offset:atIndex:.
    void encoder_set_bytes(void* encoder, const void* data, size_t bytes, uint32_t index, void* cmd_buf_for_staging = nullptr);

    // Sets threadgroup memory length (clamped/validated <= 32768 bytes).
    bool encoder_set_threadgroup_memory(void* encoder, size_t bytes, uint32_t index);

    void encoder_dispatch_threadgroups(void* encoder,
                                       uint32_t gx, uint32_t gy, uint32_t gz,
                                       uint32_t tx, uint32_t ty, uint32_t tz);

    void encoder_dispatch_threads(void* encoder,
                                  uint32_t total_x, uint32_t total_y, uint32_t total_z,
                                  uint32_t tx, uint32_t ty, uint32_t tz);

    void encoder_memory_barrier(void* encoder);
    void end_encoder(void* encoder);

    // Commits command buffer and waits synchronously; returns elapsed time in ms and releases cmd_buf.
    double   commit_and_wait(void* cmd_buf);

    // Commits command buffer asynchronously and returns completion ticket (>0 on success, 0 on failure).
    uint64_t commit_async(void* cmd_buf,
                          void (*on_complete)(void* user_data) = nullptr,
                          void* user_data = nullptr);

    bool poll_ticket(uint64_t ticket) const;
    void wait_ticket(uint64_t ticket);
    void wait_idle();

    // --- Async Blit Encoder for ExpertMemoryManager Tier 1 -> Tier 0 Promotion ---
    MetalTransferSlot create_transfer_slot(size_t bytes);
    void              destroy_transfer_slot(MetalTransferSlot& slot);

    uint64_t submit_async_blit_copy(const MetalBufferRef& src,
                                    size_t src_offset,
                                    const MetalBufferRef& dst,
                                    size_t dst_offset,
                                    size_t bytes,
                                    void (*on_complete)(void* user_data) = nullptr,
                                    void* user_data = nullptr);

    uint64_t submit_async_blit_copy_regions(const MetalBufferRef& src,
                                            const MetalBufferRef& dst,
                                            const size_t* src_offsets,
                                            const size_t* dst_offsets,
                                            const size_t* sizes,
                                            uint32_t count,
                                            void (*on_complete)(void* user_data) = nullptr,
                                            void* user_data = nullptr);

private:
    struct Impl;
    Impl*             impl_ = nullptr;
    MetalCapabilities caps_{};
    MetalBufferRef    dummy_buf_{};
};

// Sub-allocator over 16 KiB-aligned MTLResourceStorageModeShared mega-slabs.
// Supports zero-copy host/GPU page aliasing (Tier 0 == Tier 1 on Apple Silicon UMA).
class MetalMegaArena {
public:
    MetalMegaArena() = default;
    ~MetalMegaArena();

    MetalMegaArena(const MetalMegaArena&) = delete;
    MetalMegaArena& operator=(const MetalMegaArena&) = delete;
    MetalMegaArena(MetalMegaArena&& other) noexcept;
    MetalMegaArena& operator=(MetalMegaArena&& other) noexcept;

    void init(MetalRuntime* rt,
              size_t default_slab_bytes = 256ULL * 1024ULL * 1024ULL,
              size_t page_align = kDarwinPageSize);
    void destroy();

    MetalBufferRef alloc(size_t bytes, size_t align = 256);
    MetalBufferRef alloc_copy(const void* src, size_t bytes, size_t align = 256);
    MetalBufferRef alloc_zeroed(size_t bytes, size_t align = 256);

    // Zero-copy mmap / Tier 0 == Tier 1 aliasing helper:
    // If `host_ptr` and `bytes` are 16384 B aligned, wraps with newBufferWithBytesNoCopy
    // (sets *out_aliased = true). Otherwise falls back to alloc_copy() (*out_aliased = false).
    MetalBufferRef alias_or_alloc(void* host_ptr, size_t bytes, bool* out_aliased = nullptr);

    size_t total_allocated_bytes() const noexcept { return total_allocated_; }
    size_t total_slab_bytes() const noexcept { return total_slab_bytes_; }
    size_t slab_count() const noexcept { return slabs_.size() + aliased_buffers_.size(); }

private:
    struct Slab {
        MetalBufferRef ref;
        size_t         cursor = 0;
    };

    bool add_slab(size_t min_bytes);

    MetalRuntime*               rt_                 = nullptr;
    size_t                      default_slab_bytes_ = 256ULL * 1024ULL * 1024ULL;
    size_t                      page_align_         = kDarwinPageSize;
    std::vector<Slab>           slabs_;
    std::vector<MetalBufferRef> aliased_buffers_;
    size_t                      total_allocated_    = 0;
    size_t                      total_slab_bytes_   = 0;
};

#if !STRIX_HAS_METAL || !defined(__APPLE__)
inline bool is_external_storage_fs_flags(bool, bool, const char*, bool) noexcept { return false; }
inline bool is_external_storage_fd(int) noexcept { return false; }
// Portable no-op inline definitions for non-Apple / Metal-disabled builds so C++ targets
// (Windows/Linux CI, Gemma4Runner with Vulkan/CPU) compile and link cleanly without metal_runtime.mm.
inline MetalRuntime::~MetalRuntime() = default;
inline bool MetalRuntime::is_available() noexcept { return false; }
inline bool MetalRuntime::init(int, std::string* err) {
    if (err) *err = "Apple Metal backend is not available on this platform";
    return false;
}
inline void MetalRuntime::destroy() {}
inline bool MetalRuntime::is_initialized() const noexcept { return false; }
inline void* MetalRuntime::device_handle() const noexcept { return nullptr; }
inline void* MetalRuntime::command_queue_handle() const noexcept { return nullptr; }
inline MetalBufferRef MetalRuntime::alloc_buffer(size_t, size_t) { return {}; }
inline MetalBufferRef MetalRuntime::wrap_no_copy(void*, size_t, void (*)(void*, size_t)) { return {}; }
inline void MetalRuntime::free_buffer(MetalBufferRef& ref) { ref = {}; }
inline bool MetalRuntime::load_library_from_source(const std::string&, const std::string&, std::string*) { return false; }
inline bool MetalRuntime::load_library_from_source_file(const std::string&, const std::string&, std::string*) { return false; }
inline bool MetalRuntime::load_library_from_metallib(const std::string&, const std::string&, std::string*) { return false; }
inline bool MetalRuntime::load_shader_directory(const std::string&, std::string*, const std::string&) { return false; }
inline MetalComputePipeline MetalRuntime::create_pipeline(const std::string&, const std::string&, const std::vector<MetalSpecEntry>&, std::string*) { return {}; }
inline void MetalRuntime::destroy_pipeline(MetalComputePipeline& p) { p = {}; }
inline void* MetalRuntime::begin_step_command_buffer() { return nullptr; }
inline void* MetalRuntime::begin_compute_encoder(void*) { return nullptr; }
inline void MetalRuntime::encoder_set_pipeline(void*, const MetalComputePipeline&) {}
inline void MetalRuntime::encoder_set_buffer(void*, const MetalBufferRef*, size_t, uint32_t) {}
inline void MetalRuntime::encoder_set_bytes(void*, const void*, size_t, uint32_t, void*) {}
inline bool MetalRuntime::encoder_set_threadgroup_memory(void*, size_t, uint32_t) { return false; }
inline void MetalRuntime::encoder_dispatch_threadgroups(void*, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t) {}
inline void MetalRuntime::encoder_dispatch_threads(void*, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t) {}
inline void MetalRuntime::encoder_memory_barrier(void*) {}
inline void MetalRuntime::end_encoder(void*) {}
inline double MetalRuntime::commit_and_wait(void*) { return 0.0; }
inline uint64_t MetalRuntime::commit_async(void*, void (*)(void*), void*) { return 0; }
inline bool MetalRuntime::poll_ticket(uint64_t) const { return true; }
inline void MetalRuntime::wait_ticket(uint64_t) {}
inline void MetalRuntime::wait_idle() {}
inline MetalTransferSlot MetalRuntime::create_transfer_slot(size_t) { return {}; }
inline void MetalRuntime::destroy_transfer_slot(MetalTransferSlot& slot) { slot = {}; }
inline uint64_t MetalRuntime::submit_async_blit_copy(const MetalBufferRef&, size_t, const MetalBufferRef&, size_t, size_t, void (*)(void*), void*) { return 0; }
inline uint64_t MetalRuntime::submit_async_blit_copy_regions(const MetalBufferRef&, const MetalBufferRef&, const size_t*, const size_t*, const size_t*, uint32_t, void (*)(void*), void*) { return 0; }

inline MetalMegaArena::~MetalMegaArena() = default;
inline MetalMegaArena::MetalMegaArena(MetalMegaArena&& other) noexcept = default;
inline MetalMegaArena& MetalMegaArena::operator=(MetalMegaArena&& other) noexcept = default;
inline void MetalMegaArena::init(MetalRuntime* rt, size_t default_slab_bytes, size_t page_align) {
    rt_ = rt;
    default_slab_bytes_ = default_slab_bytes;
    page_align_ = page_align;
}
inline void MetalMegaArena::destroy() { slabs_.clear(); aliased_buffers_.clear(); total_allocated_ = 0; total_slab_bytes_ = 0; }
inline bool MetalMegaArena::add_slab(size_t) { return false; }
inline MetalBufferRef MetalMegaArena::alloc(size_t, size_t) { return {}; }
inline MetalBufferRef MetalMegaArena::alloc_copy(const void*, size_t, size_t) { return {}; }
inline MetalBufferRef MetalMegaArena::alloc_zeroed(size_t, size_t) { return {}; }
inline MetalBufferRef MetalMegaArena::alias_or_alloc(void*, size_t, bool* out_aliased) {
    if (out_aliased) *out_aliased = false;
    return {};
}
#endif // !STRIX_HAS_METAL || !defined(__APPLE__)

} // namespace strix
