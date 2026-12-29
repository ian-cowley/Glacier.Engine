#include "strix/vk_runtime.h"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

namespace strix {

namespace {

constexpr size_t   kHugePageAlign        = 2ULL * 1024ULL * 1024ULL; // 2 MiB alignment for UMA/GTT hugepages
constexpr uint64_t kDefaultFenceSpinUs   = 1500ULL;
constexpr uint64_t kMaxFenceSpinUs       = 60ULL * 1000ULL * 1000ULL; // 60 s upper bound (avoids ns overflow)

inline void cpu_relax() noexcept {
#if defined(__x86_64__) || defined(_M_X64)
    _mm_pause();
#elif defined(__aarch64__)
    asm volatile("yield" ::: "memory");
#endif
}

uint64_t parse_fence_spin_us_env() {
    const char* env = std::getenv("STRIX_FENCE_SPIN_US");
    if (!env || env[0] == '\0') {
        return kDefaultFenceSpinUs;
    }
    if (env[0] == '-') {
        return 0ULL;
    }
    char* end = nullptr;
    const unsigned long long val = std::strtoull(env, &end, 10);
    if (end == env) {
        return kDefaultFenceSpinUs;
    }
    return std::min<uint64_t>(static_cast<uint64_t>(val), kMaxFenceSpinUs);
}

size_t align_up(size_t v, size_t a) {
    return (v + a - 1) & ~(a - 1);
}

#ifdef VK_DRIVER_ID_MESA_DOZEN
constexpr uint32_t kVkDriverIdMesaDozen = static_cast<uint32_t>(VK_DRIVER_ID_MESA_DOZEN);
#else
constexpr uint32_t kVkDriverIdMesaDozen = 23u;
#endif

std::string bounded_vk_str(const char* s, size_t max_len) {
    if (!s || max_len == 0) return {};
    const void* nul = std::memchr(s, '\0', max_len);
    const size_t len = nul ? static_cast<size_t>(static_cast<const char*>(nul) - s) : max_len;
    return std::string(s, len);
}

std::string to_lower_ascii(const char* s) {
    if (!s) return {};
    std::string out(s);
    for (char& c : out) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return out;
}

std::string vk_err_str(const char* what, VkResult res) {
    std::ostringstream oss;
    oss << what << " failed (VkResult=" << static_cast<int>(res) << ")";
    return oss.str();
}

} // namespace

bool is_software_vulkan_device(uint32_t device_type, const char* device_name) noexcept {
#if STRIX_HAS_VULKAN
    if (device_type == static_cast<uint32_t>(VK_PHYSICAL_DEVICE_TYPE_CPU)) return true;
#else
    if (device_type == 4u) return true;
#endif
    try {
        const std::string name = to_lower_ascii(device_name);
        return name.find("llvmpipe") != std::string::npos ||
               name.find("lavapipe") != std::string::npos ||
               name.find("swiftshader") != std::string::npos ||
               name.find("microsoft basic render driver") != std::string::npos;
    } catch (...) {
        return false;
    }
}

bool is_layered_d3d12_device(uint32_t driver_id, const char* device_name, const char* driver_name) noexcept {
    if (driver_id == kVkDriverIdMesaDozen) return true;
    try {
        const std::string dev = to_lower_ascii(device_name);
        if (dev.find("microsoft direct3d12") != std::string::npos) return true;
        const std::string drv = to_lower_ascii(driver_name);
        if (drv.find("dozen") != std::string::npos) return true;
    } catch (...) {
        return false;
    }
    return false;
}

bool allow_dozen_vulkan_env() noexcept {
    const char* env = std::getenv("STRIX_ALLOW_DOZEN");
    if (!env || env[0] == '\0') return false;
    return env[0] == '1' || env[0] == 't' || env[0] == 'T' || env[0] == 'y' || env[0] == 'Y';
}

int select_vulkan_physical_device(const std::vector<bool>& is_software,
                                  const std::vector<bool>& is_dozen,
                                  int requested_ordinal,
                                  bool allow_dozen,
                                  std::string* err) {
    if (is_software.size() != is_dozen.size()) {
        if (err) *err = "Internal error: mismatched Vulkan device classification vectors";
        return -1;
    }

    std::vector<int> native_indices;
    std::vector<int> dozen_indices;
    for (size_t i = 0; i < is_software.size(); ++i) {
        if (is_software[i]) continue;
        if (is_dozen[i]) dozen_indices.push_back(static_cast<int>(i));
        else native_indices.push_back(static_cast<int>(i));
    }

    std::vector<int> selectable = native_indices;
    if (allow_dozen) {
        selectable.insert(selectable.end(), dozen_indices.begin(), dozen_indices.end());
    }

    if (selectable.empty()) {
        if (!dozen_indices.empty()) {
            if (err) {
                *err = "Only layered Vulkan-on-D3D12 (Mesa Dozen) device(s) found; rejected because Mesa Dozen corrupts 64-bit bufferDeviceAddress suballocations (install a native Vulkan ICD or set STRIX_ALLOW_DOZEN=1 to override)";
            }
        } else if (err) {
            *err = "No hardware Vulkan GPU found (software rasterizers skipped)";
        }
        return -1;
    }

    if (requested_ordinal < 0 || requested_ordinal >= static_cast<int>(selectable.size())) {
        if (err) {
            std::ostringstream oss;
            oss << "Requested Vulkan device ordinal " << requested_ordinal << " out of range ("
                << selectable.size() << " selectable GPU(s) [0.." << (selectable.size() - 1) << "]: "
                << native_indices.size() << " native";
            if (!dozen_indices.empty()) {
                oss << ", " << dozen_indices.size() << " layered D3D12/Dozen "
                    << (allow_dozen ? "enabled" : "filtered");
            }
            oss << ")";
            *err = oss.str();
        }
        return -1;
    }

    return selectable[static_cast<size_t>(requested_ordinal)];
}

// ============================================================================
// VkMegaArena
// ============================================================================
VkMegaArena::~VkMegaArena() {
    destroy();
}

VkMegaArena::VkMegaArena(VkMegaArena&& other) noexcept
    : rt_(other.rt_),
      default_slab_bytes_(other.default_slab_bytes_),
      host_cached_(other.host_cached_),
      device_only_(other.device_only_),
      slabs_(std::move(other.slabs_)),
      host_slabs_(std::move(other.host_slabs_)),
      total_allocated_(other.total_allocated_),
      total_slab_bytes_(other.total_slab_bytes_) {
    other.rt_ = nullptr;
    other.device_only_ = false;
    other.total_allocated_ = 0;
    other.total_slab_bytes_ = 0;
}

VkMegaArena& VkMegaArena::operator=(VkMegaArena&& other) noexcept {
    if (this != &other) {
        destroy();
        rt_ = other.rt_;
        default_slab_bytes_ = other.default_slab_bytes_;
        host_cached_ = other.host_cached_;
        device_only_ = other.device_only_;
        slabs_ = std::move(other.slabs_);
        host_slabs_ = std::move(other.host_slabs_);
        total_allocated_ = other.total_allocated_;
        total_slab_bytes_ = other.total_slab_bytes_;
        other.rt_ = nullptr;
        other.device_only_ = false;
        other.total_allocated_ = 0;
        other.total_slab_bytes_ = 0;
    }
    return *this;
}

void VkMegaArena::init(VkRuntime* rt, size_t default_slab_bytes, bool host_cached, bool device_only) {
    destroy();
    rt_ = rt;
    size_t slab_sz = align_up(std::max<size_t>(default_slab_bytes, 64ULL * 1024ULL * 1024ULL), kHugePageAlign);
    if (rt_) {
        const uint64_t max_lim = rt_->max_buffer_alloc_bytes();
        if (max_lim > 0 && slab_sz > max_lim) {
            slab_sz = static_cast<size_t>(max_lim);
        }
    }
    default_slab_bytes_ = slab_sz;
    host_cached_ = host_cached;
    device_only_ = device_only && rt_ && !rt_->caps().has_large_rebar_uma;
}

void VkMegaArena::destroy() {
    if (rt_) {
        for (auto& s : slabs_) {
            rt_->free_buffer(s.ref);
        }
        for (auto& s : host_slabs_) {
            rt_->free_buffer(s.ref);
        }
    }
    slabs_.clear();
    host_slabs_.clear();
    device_only_ = false;
    total_allocated_ = 0;
    total_slab_bytes_ = 0;
}

bool VkMegaArena::add_slab(size_t min_bytes) {
    if (!rt_) return false;
    const size_t aligned_min = align_up(min_bytes, kHugePageAlign);
    const uint64_t max_lim = rt_->max_buffer_alloc_bytes();
    if (max_lim > 0 && aligned_min > max_lim) {
        return false;
    }
    size_t slab_sz = align_up(std::max(default_slab_bytes_, aligned_min), kHugePageAlign);
    if (max_lim > 0 && slab_sz > max_lim) {
        slab_sz = static_cast<size_t>(max_lim);
    }
    VkBufferRef ref = rt_->alloc_buffer(slab_sz, host_cached_, device_only_);
    if (!ref.valid()) return false;
    total_slab_bytes_ += ref.size;
    slabs_.push_back(Slab{ref, 0});
    return true;
}

bool VkMegaArena::add_host_slab(size_t min_bytes) {
    if (!rt_) return false;
    constexpr size_t kDefaultHostSlab = 32ULL * 1024ULL * 1024ULL;
    const size_t aligned_min = align_up(min_bytes, kHugePageAlign);
    const uint64_t max_lim = rt_->max_buffer_alloc_bytes();
    if (max_lim > 0 && aligned_min > max_lim) {
        return false;
    }
    size_t slab_sz = align_up(std::max(kDefaultHostSlab, aligned_min), kHugePageAlign);
    if (max_lim > 0 && slab_sz > max_lim) {
        slab_sz = static_cast<size_t>(max_lim);
    }
    // Host readback slabs (logits, hidden states, topk) must always be HOST_CACHED
    // so CPU sampling (temperature > 0) does not read 248K floats from uncached WC BAR.
    VkBufferRef ref = rt_->alloc_buffer(slab_sz, /*host_cached=*/true, /*device_only=*/false);
    if (!ref.valid() || !ref.host_ptr) {
        if (ref.valid()) rt_->free_buffer(ref);
        return false;
    }
    total_slab_bytes_ += ref.size;
    host_slabs_.push_back(Slab{ref, 0});
    return true;
}

VkBufferRef VkMegaArena::alloc(size_t bytes, size_t align) {
    if (!rt_) return {};
    const size_t req_align = std::max<size_t>(align, 64);
    const size_t req_bytes = align_up(std::max<size_t>(bytes, 16), 4);

    for (auto& slab : slabs_) {
        size_t off = align_up(slab.cursor, req_align);
        if (off + req_bytes <= slab.ref.size) {
            slab.cursor = off + req_bytes;
            total_allocated_ += req_bytes;
            VkBufferRef out{};
            out.buffer       = slab.ref.buffer;
            out.memory       = slab.ref.memory;
            out.bda          = slab.ref.bda + off;
            out.host_ptr     = slab.ref.host_ptr ? static_cast<uint8_t*>(slab.ref.host_ptr) + off : nullptr;
            out.size         = req_bytes;
            out.offset       = off;
            out.mem_type_idx = slab.ref.mem_type_idx;
            out.is_suballoc  = true;
            return out;
        }
    }

    if (!add_slab(req_bytes + req_align)) {
        return {};
    }
    auto& slab = slabs_.back();
    size_t off = align_up(slab.cursor, req_align);
    slab.cursor = off + req_bytes;
    total_allocated_ += req_bytes;
    VkBufferRef out{};
    out.buffer       = slab.ref.buffer;
    out.memory       = slab.ref.memory;
    out.bda          = slab.ref.bda + off;
    out.host_ptr     = slab.ref.host_ptr ? static_cast<uint8_t*>(slab.ref.host_ptr) + off : nullptr;
    out.size         = req_bytes;
    out.offset       = off;
    out.mem_type_idx = slab.ref.mem_type_idx;
    out.is_suballoc  = true;
    return out;
}

VkBufferRef VkMegaArena::alloc_copy(const void* src, size_t bytes, size_t align) {
    VkBufferRef ref = alloc(bytes, align);
    if (!ref.valid() || !src || bytes == 0) {
        return ref;
    }
    if (ref.host_ptr) {
        std::memcpy(ref.host_ptr, src, bytes);
    } else {
        if (!rt_->upload_to_buffer(ref, src, bytes, 0)) {
            return {};
        }
    }
    return ref;
}

VkBufferRef VkMegaArena::alloc_zeroed(size_t bytes, size_t align) {
    VkBufferRef ref = alloc(bytes, align);
    if (!ref.valid() || bytes == 0) {
        return ref;
    }
    if (ref.host_ptr) {
        std::memset(ref.host_ptr, 0, bytes);
    } else {
        if (!rt_->zero_buffer(ref)) {
            return {};
        }
    }
    return ref;
}

VkBufferRef VkMegaArena::alloc_host(size_t bytes, size_t align) {
    if (host_cached_) {
        return alloc(bytes, align);
    }
    if (!rt_) return {};
    const size_t req_align = std::max<size_t>(align, 64);
    const size_t req_bytes = align_up(std::max<size_t>(bytes, 16), 4);

    for (auto& slab : host_slabs_) {
        size_t off = align_up(slab.cursor, req_align);
        if (off + req_bytes <= slab.ref.size) {
            slab.cursor = off + req_bytes;
            total_allocated_ += req_bytes;
            VkBufferRef out{};
            out.buffer       = slab.ref.buffer;
            out.memory       = slab.ref.memory;
            out.bda          = slab.ref.bda + off;
            out.host_ptr     = static_cast<uint8_t*>(slab.ref.host_ptr) + off;
            out.size         = req_bytes;
            out.offset       = off;
            out.mem_type_idx = slab.ref.mem_type_idx;
            out.is_suballoc  = true;
            return out;
        }
    }

    if (!add_host_slab(req_bytes + req_align)) {
        return {};
    }
    auto& slab = host_slabs_.back();
    size_t off = align_up(slab.cursor, req_align);
    slab.cursor = off + req_bytes;
    total_allocated_ += req_bytes;
    VkBufferRef out{};
    out.buffer       = slab.ref.buffer;
    out.memory       = slab.ref.memory;
    out.bda          = slab.ref.bda + off;
    out.host_ptr     = static_cast<uint8_t*>(slab.ref.host_ptr) + off;
    out.size         = req_bytes;
    out.offset       = off;
    out.mem_type_idx = slab.ref.mem_type_idx;
    out.is_suballoc  = true;
    return out;
}

VkBufferRef VkMegaArena::alloc_host_zeroed(size_t bytes, size_t align) {
    if (host_cached_) {
        return alloc_zeroed(bytes, align);
    }
    VkBufferRef ref = alloc_host(bytes, align);
    if (ref.valid() && ref.host_ptr && bytes > 0) {
        std::memset(ref.host_ptr, 0, bytes);
    }
    return ref;
}

// ============================================================================
// VkRuntime
// ============================================================================
VkRuntime::~VkRuntime() {
    destroy();
}

void VkRuntime::mark_device_lost(const char* op, VkResult res) noexcept {
    if (!device_lost_.exchange(true, std::memory_order_acq_rel)) {
        std::fprintf(stderr,
                     "[strix][FATAL] Vulkan device lost during %s (VkResult=%d). Refusing further GPU submits.\n",
                     op ? op : "unknown", static_cast<int>(res));
        std::fflush(stderr);
    }
}

#if !STRIX_HAS_VULKAN

bool VkRuntime::init(int /*device_ordinal*/, std::string* err, bool /*allow_dozen_override*/) {
    destroy();
    if (err) *err = "Vulkan backend is disabled at build time (STRIX_HAS_VULKAN=0)";
    return false;
}

void VkRuntime::destroy() {
    phys_dev_ = VK_NULL_HANDLE;
    device_ = VK_NULL_HANDLE;
    instance_ = VK_NULL_HANDLE;
    queue_ = VK_NULL_HANDLE;
    queue_family_ = 0;
    transfer_queue_ = VK_NULL_HANDLE;
    transfer_queue_family_ = 0;
    has_dedicated_transfer_queue_ = false;
    cmd_pool_ = VK_NULL_HANDLE;
    transfer_cmd_pool_ = VK_NULL_HANDLE;
    pipe_cache_ = VK_NULL_HANDLE;
    default_fence_ = VK_NULL_HANDLE;
    transfer_cb_ = VK_NULL_HANDLE;
    transfer_fence_ = VK_NULL_HANDLE;
    pfn_get_bda_ = nullptr;
    pfn_get_fence_status_ = nullptr;
    device_lost_.store(false, std::memory_order_release);
    device_local_allocated_bytes_.store(0ULL, std::memory_order_relaxed);
    caps_ = {};
}

uint32_t VkRuntime::find_memory_type(uint32_t, VkMemoryPropertyFlags, VkMemoryPropertyFlags, VkMemoryPropertyFlags) const {
    return UINT32_MAX;
}

uint64_t VkRuntime::max_buffer_alloc_bytes() const { return 0; }
VkMemoryBudgetInfo VkRuntime::query_device_local_memory_budget() const {
    VkMemoryBudgetInfo info{};
    info.heap_size_bytes     = caps_.device_local_bytes;
    info.budget_bytes        = caps_.device_local_bytes;
    info.tracked_alloc_bytes = device_local_allocated_bytes_.load(std::memory_order_relaxed);
    info.usage_bytes         = info.tracked_alloc_bytes;
    info.from_ext            = false;
    return info;
}
VkBufferRef VkRuntime::alloc_buffer(size_t, bool, bool) { return {}; }
void VkRuntime::free_buffer(VkBufferRef& ref) { ref = {}; }
VkBufferRef VkRuntime::create_pinned_host_buffer(size_t, bool) { return {}; }
VkBufferRef VkRuntime::create_device_buffer(size_t) { return {}; }
bool VkRuntime::ensure_transfer_resources(size_t) { return false; }
void VkRuntime::release_staging_buffer() {}

bool VkRuntime::upload_to_buffer(const VkBufferRef& dst, const void* src, size_t bytes, size_t dst_offset) {
    if (!dst.valid()) return false;
    if (bytes == 0) return true;
    if (!src || dst_offset + bytes > dst.size || dst.host_ptr == nullptr) return false;
    std::memcpy(static_cast<uint8_t*>(dst.host_ptr) + dst_offset, src, bytes);
    return true;
}

bool VkRuntime::zero_buffer(const VkBufferRef& dst) { return zero_buffers(&dst, 1); }

bool VkRuntime::zero_buffers(const VkBufferRef* refs, size_t count) {
    if (!refs || count == 0) return true;
    for (size_t i = 0; i < count; ++i) {
        const VkBufferRef& r = refs[i];
        if (!r.valid() || r.size == 0) continue;
        if (r.host_ptr == nullptr) return false;
        std::memset(r.host_ptr, 0, r.size);
    }
    return true;
}

TransferStagingBuffer VkRuntime::create_transfer_staging_buffer(size_t, bool, bool) { return {}; }
void VkRuntime::destroy_transfer_staging_buffer(TransferStagingBuffer& slot) { slot = {}; }
bool VkRuntime::submit_async_copy(TransferStagingBuffer&, const VkBufferRef&, size_t, size_t, size_t, uint64_t) { return false; }
bool VkRuntime::submit_async_copy_regions(TransferStagingBuffer&, const VkBufferRef&, const size_t*, const size_t*, const size_t*, uint32_t, uint64_t) { return false; }
bool VkRuntime::poll_transfer_fence(TransferStagingBuffer& slot) { return !slot.in_flight; }
bool VkRuntime::wait_transfer_fence(TransferStagingBuffer& slot, uint64_t) { return !slot.in_flight; }

VkComputePipeline VkRuntime::create_pipeline_from_file(const std::string&, uint32_t, uint32_t, const std::vector<VkSpecEntry>&, std::string* err) {
    if (err) *err = "Vulkan backend is disabled at build time (STRIX_HAS_VULKAN=0)";
    return {};
}
VkComputePipeline VkRuntime::create_pipeline_from_spv(const uint32_t*, size_t, const std::string&, uint32_t, uint32_t, const std::vector<VkSpecEntry>&, std::string* err) {
    if (err) *err = "Vulkan backend is disabled at build time (STRIX_HAS_VULKAN=0)";
    return {};
}
void VkRuntime::destroy_pipeline(VkComputePipeline& p) { p = {}; }
VkCommandBuffer VkRuntime::alloc_command_buffer() { return VK_NULL_HANDLE; }
void VkRuntime::free_command_buffer(VkCommandBuffer) {}
VkFence VkRuntime::create_fence(bool) { return VK_NULL_HANDLE; }
void VkRuntime::destroy_fence(VkFence) {}
VkSemaphore VkRuntime::create_timeline_semaphore(uint64_t) { return VK_NULL_HANDLE; }
void VkRuntime::destroy_semaphore(VkSemaphore) {}
VkQueryPool VkRuntime::create_timestamp_query_pool(uint32_t) { return VK_NULL_HANDLE; }
void VkRuntime::destroy_query_pool(VkQueryPool) {}
void VkRuntime::cmd_reset_query_pool(VkCommandBuffer, VkQueryPool, uint32_t, uint32_t) {}
void VkRuntime::cmd_write_timestamp(VkCommandBuffer, VkQueryPool, uint32_t) {}
bool VkRuntime::read_timestamp_queries_u64(VkQueryPool, uint32_t, std::vector<uint64_t>&) { return false; }
void VkRuntime::begin_cmd(VkCommandBuffer, bool) {}
void VkRuntime::end_cmd(VkCommandBuffer) {}
void VkRuntime::cmd_barrier_compute(VkCommandBuffer) {}
void VkRuntime::cmd_barrier_host_read(VkCommandBuffer) {}
void VkRuntime::cmd_barrier_transfer_to_compute(VkCommandBuffer) {}
void VkRuntime::cmd_dispatch(VkCommandBuffer, const VkComputePipeline&, const void*, uint32_t, uint32_t, uint32_t, uint32_t) {}
void VkRuntime::cmd_dispatch_indirect(VkCommandBuffer, const VkComputePipeline&, const void*, uint32_t, VkBuffer, VkDeviceSize) {}
void VkRuntime::set_fence_spin_us(uint64_t us) { fence_spin_ns_ = std::min<uint64_t>(us, kMaxFenceSpinUs) * 1000ULL; }
double VkRuntime::submit_and_wait(VkCommandBuffer, VkFence) { return 0.0; }
void VkRuntime::submit_async(VkCommandBuffer, VkFence) {}
void VkRuntime::wait_fence(VkFence, uint64_t) {}
void VkRuntime::wait_idle() {}

#else

bool VkRuntime::init(int device_ordinal, std::string* err, bool allow_dozen_override) {
    destroy();
    device_lost_.store(false, std::memory_order_release);

    uint32_t loader_api = VK_API_VERSION_1_1;
    if (vkEnumerateInstanceVersion(&loader_api) != VK_SUCCESS) {
        loader_api = VK_API_VERSION_1_1;
    }
    uint32_t target_api = std::min(loader_api, VK_MAKE_API_VERSION(0, 1, 4, 0));
    if (target_api < VK_API_VERSION_1_3) {
        target_api = VK_API_VERSION_1_3;
    }

    VkApplicationInfo app_info{};
    app_info.sType              = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    app_info.pApplicationName   = "Glacier.Strix";
    app_info.applicationVersion = VK_MAKE_VERSION(1, 0, 0);
    app_info.pEngineName        = "GlacierStrix";
    app_info.engineVersion      = VK_MAKE_VERSION(1, 0, 0);
    app_info.apiVersion         = target_api;

    VkInstanceCreateInfo inst_ci{};
    inst_ci.sType            = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    inst_ci.pApplicationInfo = &app_info;

    VkResult res = vkCreateInstance(&inst_ci, nullptr, &instance_);
    if (res != VK_SUCCESS) {
        if (err) *err = vk_err_str("vkCreateInstance", res);
        return false;
    }

    uint32_t dev_count = 0;
    res = vkEnumeratePhysicalDevices(instance_, &dev_count, nullptr);
    if (res != VK_SUCCESS) {
        if (err) *err = vk_err_str("vkEnumeratePhysicalDevices", res);
        destroy();
        return false;
    }
    if (dev_count == 0) {
        if (err) *err = "No Vulkan physical devices found";
        destroy();
        return false;
    }
    std::vector<VkPhysicalDevice> all_devs(dev_count, VK_NULL_HANDLE);
    res = vkEnumeratePhysicalDevices(instance_, &dev_count, all_devs.data());
    if (res != VK_SUCCESS && res != VK_INCOMPLETE) {
        if (err) *err = vk_err_str("vkEnumeratePhysicalDevices", res);
        destroy();
        return false;
    }
    all_devs.resize(dev_count);
    all_devs.erase(std::remove(all_devs.begin(), all_devs.end(), static_cast<VkPhysicalDevice>(VK_NULL_HANDLE)), all_devs.end());
    if (all_devs.empty()) {
        if (err) *err = "No Vulkan physical devices found";
        destroy();
        return false;
    }

    std::vector<bool> dev_is_sw(all_devs.size(), false);
    std::vector<bool> dev_is_dozen(all_devs.size(), false);
    for (size_t i = 0; i < all_devs.size(); ++i) {
        VkPhysicalDevice pd = all_devs[i];
        VkPhysicalDeviceProperties props{};
        vkGetPhysicalDeviceProperties(pd, &props);
        const std::string dev_name = bounded_vk_str(props.deviceName, VK_MAX_PHYSICAL_DEVICE_NAME_SIZE);
        if (is_software_vulkan_device(static_cast<uint32_t>(props.deviceType), dev_name.c_str())) {
            dev_is_sw[i] = true;
            continue;
        }
        uint32_t drv_id = 0;
        std::string drv_name;
        if (props.apiVersion >= VK_API_VERSION_1_2) {
            VkPhysicalDeviceDriverProperties drv_props{};
            drv_props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES;
            VkPhysicalDeviceProperties2 p2{};
            p2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
            p2.pNext = &drv_props;
            vkGetPhysicalDeviceProperties2(pd, &p2);
            drv_id = static_cast<uint32_t>(drv_props.driverID);
            drv_name = bounded_vk_str(drv_props.driverName, VK_MAX_DRIVER_NAME_SIZE);
        }
        dev_is_dozen[i] = is_layered_d3d12_device(drv_id, dev_name.c_str(), drv_name.c_str());
    }

    const bool allow_dozen = allow_dozen_override || allow_dozen_vulkan_env();
    const int selected_idx = select_vulkan_physical_device(dev_is_sw, dev_is_dozen, device_ordinal, allow_dozen, err);
    if (selected_idx < 0) {
        destroy();
        return false;
    }
    phys_dev_ = all_devs[static_cast<size_t>(selected_idx)];

    // Query device properties + driver properties + subgroup size control + maintenance3/4 properties
    VkPhysicalDeviceProperties base_props{};
    vkGetPhysicalDeviceProperties(phys_dev_, &base_props);
    const bool has_vk12 = (base_props.apiVersion >= VK_API_VERSION_1_2);
    const bool has_vk13 = (base_props.apiVersion >= VK_API_VERSION_1_3);

    VkPhysicalDeviceShaderIntegerDotProductProperties dot_props{};
    dot_props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_PROPERTIES;

    VkPhysicalDeviceMaintenance4Properties maint4_props{};
    maint4_props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_4_PROPERTIES;
    maint4_props.pNext = &dot_props;

    VkPhysicalDeviceMaintenance3Properties maint3_props{};
    maint3_props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_3_PROPERTIES;
    maint3_props.pNext = has_vk13 ? &maint4_props : nullptr;

    VkPhysicalDeviceSubgroupSizeControlProperties sg_ctrl_props{};
    sg_ctrl_props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_PROPERTIES;
    sg_ctrl_props.pNext = &maint3_props;

    VkPhysicalDeviceDriverProperties drv_props{};
    drv_props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES;
    drv_props.pNext = &sg_ctrl_props;

    VkPhysicalDeviceSubgroupProperties sg_props{};
    sg_props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES;
    sg_props.pNext = has_vk12 ? static_cast<void*>(&drv_props) : static_cast<void*>(&sg_ctrl_props);

    VkPhysicalDeviceProperties2 props2{};
    props2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
    props2.pNext = &sg_props;
    vkGetPhysicalDeviceProperties2(phys_dev_, &props2);

    caps_.device_name               = bounded_vk_str(props2.properties.deviceName, VK_MAX_PHYSICAL_DEVICE_NAME_SIZE);
    caps_.driver_id                 = has_vk12 ? static_cast<uint32_t>(drv_props.driverID) : 0u;
    caps_.driver_name               = has_vk12 ? bounded_vk_str(drv_props.driverName, VK_MAX_DRIVER_NAME_SIZE) : std::string();
    caps_.is_layered_dozen          = is_layered_d3d12_device(caps_.driver_id, caps_.device_name.c_str(), caps_.driver_name.c_str());
    caps_.api_version               = props2.properties.apiVersion;
    caps_.subgroup_size             = sg_props.subgroupSize;
    caps_.min_subgroup_size         = sg_ctrl_props.minSubgroupSize ? sg_ctrl_props.minSubgroupSize : sg_props.subgroupSize;
    caps_.max_subgroup_size         = sg_ctrl_props.maxSubgroupSize ? sg_ctrl_props.maxSubgroupSize : sg_props.subgroupSize;
    caps_.max_push_constant_size    = props2.properties.limits.maxPushConstantsSize;
    caps_.max_storage_buf_range     = props2.properties.limits.maxStorageBufferRange;
    caps_.max_memory_alloc_size     = maint3_props.maxMemoryAllocationSize;
    caps_.max_buffer_size           = has_vk13 ? maint4_props.maxBufferSize : 0;
    caps_.max_compute_shared_memory = props2.properties.limits.maxComputeSharedMemorySize;
    caps_.timestamp_period_ns       = props2.properties.limits.timestampPeriod;
    caps_.is_unified_memory         = (props2.properties.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU);

    vkGetPhysicalDeviceMemoryProperties(phys_dev_, &mem_props_);
    for (uint32_t h = 0; h < mem_props_.memoryHeapCount; ++h) {
        if (mem_props_.memoryHeaps[h].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) {
            caps_.device_local_bytes = std::max(caps_.device_local_bytes, mem_props_.memoryHeaps[h].size);
        }
    }

    // Detect large ReBAR / unified host-visible DEVICE_LOCAL heap (>= 4 GiB, e.g. Linux RADV .200).
    // Windows WDDM iGPUs expose a large DEVICE_LOCAL-only heap + 256 MiB BAR, so has_large_rebar_uma == false.
    constexpr uint64_t kLargeRebarThreshold = 4ULL * 1024ULL * 1024ULL * 1024ULL;
    const VkMemoryPropertyFlags rebar_flags =
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT |
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
        VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    caps_.has_large_rebar_uma = false;
    for (uint32_t i = 0; i < mem_props_.memoryTypeCount; ++i) {
        if ((mem_props_.memoryTypes[i].propertyFlags & rebar_flags) == rebar_flags) {
            const uint32_t hi = mem_props_.memoryTypes[i].heapIndex;
            if (hi < mem_props_.memoryHeapCount &&
                mem_props_.memoryHeaps[hi].size >= kLargeRebarThreshold) {
                caps_.has_large_rebar_uma = true;
                break;
            }
        }
    }

    // Check available device extensions
    uint32_t ext_count = 0;
    vkEnumerateDeviceExtensionProperties(phys_dev_, nullptr, &ext_count, nullptr);
    std::vector<VkExtensionProperties> avail_exts(ext_count);
    vkEnumerateDeviceExtensionProperties(phys_dev_, nullptr, &ext_count, avail_exts.data());
    auto has_ext = [&](const char* name) {
        for (const auto& e : avail_exts) {
            if (std::strcmp(e.extensionName, name) == 0) return true;
        }
        return false;
    };

    const bool ext_coop_mat   = has_ext(VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME);
    const bool ext_host_mem   = has_ext(VK_EXT_EXTERNAL_MEMORY_HOST_EXTENSION_NAME);
    const bool ext_mem_budget = has_ext(VK_EXT_MEMORY_BUDGET_EXTENSION_NAME);
    caps_.has_memory_budget   = ext_mem_budget;
    caps_.has_host_cached_mem_type = false;
    for (uint32_t i = 0; i < mem_props_.memoryTypeCount; ++i) {
        if ((mem_props_.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_HOST_CACHED_BIT) != 0u) {
            caps_.has_host_cached_mem_type = true;
            break;
        }
    }
    caps_.has_ext_external_memory_host = ext_host_mem;
    if (ext_host_mem) {
        VkPhysicalDeviceExternalMemoryHostPropertiesEXT hp{};
        hp.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_MEMORY_HOST_PROPERTIES_EXT;
        VkPhysicalDeviceProperties2 p2{};
        p2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
        p2.pNext = &hp;
        vkGetPhysicalDeviceProperties2(phys_dev_, &p2);
        if (hp.minImportedHostPointerAlignment > 0) {
            caps_.min_imported_host_ptr_align = hp.minImportedHostPointerAlignment;
        }
    }

    // Query Vulkan 1.2 + 1.3 + Cooperative Matrix features
    VkPhysicalDeviceCooperativeMatrixFeaturesKHR cm_feat{};
    cm_feat.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR;

    VkPhysicalDeviceVulkan13Features feat13{};
    feat13.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES;
    feat13.pNext = ext_coop_mat ? &cm_feat : nullptr;

    VkPhysicalDeviceVulkan12Features feat12{};
    feat12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
    feat12.pNext = &feat13;

    VkPhysicalDeviceVulkan11Features feat11{};
    feat11.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES;
    feat11.pNext = &feat12;

    VkPhysicalDeviceFeatures2 feat2{};
    feat2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    feat2.pNext = &feat11;
    vkGetPhysicalDeviceFeatures2(phys_dev_, &feat2);

    if (!feat12.bufferDeviceAddress) {
        if (err) *err = "Vulkan device does not support bufferDeviceAddress (required by Glacier.Strix)";
        destroy();
        return false;
    }

    // Find best compute queue family (prefer dedicated compute if available, else compute+graphics)
    uint32_t qf_count = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(phys_dev_, &qf_count, nullptr);
    std::vector<VkQueueFamilyProperties> qfs(qf_count);
    vkGetPhysicalDeviceQueueFamilyProperties(phys_dev_, &qf_count, qfs.data());

    uint32_t chosen_qf = UINT32_MAX;
    for (uint32_t i = 0; i < qf_count; ++i) {
        if ((qfs[i].queueFlags & VK_QUEUE_COMPUTE_BIT) && !(qfs[i].queueFlags & VK_QUEUE_GRAPHICS_BIT)) {
            chosen_qf = i;
            break;
        }
    }
    if (chosen_qf == UINT32_MAX) {
        for (uint32_t i = 0; i < qf_count; ++i) {
            if (qfs[i].queueFlags & VK_QUEUE_COMPUTE_BIT) {
                chosen_qf = i;
                break;
            }
        }
    }
    if (chosen_qf == UINT32_MAX) {
        if (err) *err = "No compute-capable Vulkan queue family found";
        destroy();
        return false;
    }
    queue_family_ = chosen_qf;

    // Discover optional dedicated transfer-only queue family (VK_QUEUE_TRANSFER_BIT without graphics/compute).
    // Falls back cleanly to compute queue family when no distinct DMA transfer family is exposed.
    uint32_t chosen_tf = UINT32_MAX;
    for (uint32_t i = 0; i < qf_count; ++i) {
        if ((qfs[i].queueFlags & VK_QUEUE_TRANSFER_BIT) &&
            !(qfs[i].queueFlags & (VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT))) {
            chosen_tf = i;
            break;
        }
    }
    if (chosen_tf != UINT32_MAX) {
        transfer_queue_family_        = chosen_tf;
        has_dedicated_transfer_queue_ = true;
    } else {
        transfer_queue_family_        = queue_family_;
        has_dedicated_transfer_queue_ = false;
    }
    caps_.has_dedicated_transfer_queue = has_dedicated_transfer_queue_;

    // Enable features cleanly.
    // AMD Windows Adrenalin advertises software-emulated VK_KHR_cooperative_matrix on RDNA 2 GPUs
    // (which have 32 KiB LDS and zero hardware WMMA cores), causing amdvlk64.dll compiler crashes and
    // slow emulated paths. Default-enable coopmat only when LDS >= 48 KiB (e.g. RDNA 3/3.5 64 KiB RADV),
    // with optional STRIX_COOPMAT=0|1 env override for testing.
    bool allow_coop_mat = (caps_.max_compute_shared_memory >= 49152u);
    if (const char* cm_env = std::getenv("STRIX_COOPMAT"); cm_env && cm_env[0] != '\0') {
        allow_coop_mat = !(cm_env[0] == '0' || cm_env[0] == 'f' || cm_env[0] == 'F' ||
                           cm_env[0] == 'n' || cm_env[0] == 'N');
    }

    VkPhysicalDeviceCooperativeMatrixFeaturesKHR en_cm{};
    en_cm.sType             = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR;
    en_cm.cooperativeMatrix = (allow_coop_mat && ext_coop_mat && cm_feat.cooperativeMatrix) ? VK_TRUE : VK_FALSE;

    VkPhysicalDeviceVulkan13Features en13{};
    en13.sType                    = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES;
    en13.pNext                    = en_cm.cooperativeMatrix ? &en_cm : nullptr;
    en13.shaderIntegerDotProduct  = feat13.shaderIntegerDotProduct;
    en13.subgroupSizeControl      = feat13.subgroupSizeControl;
    en13.computeFullSubgroups     = feat13.computeFullSubgroups;
    en13.synchronization2         = feat13.synchronization2;
    en13.maintenance4             = feat13.maintenance4;

    VkPhysicalDeviceVulkan12Features en12{};
    en12.sType                                  = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
    en12.pNext                                  = &en13;
    en12.bufferDeviceAddress                    = VK_TRUE;
    en12.shaderFloat16                          = feat12.shaderFloat16;
    en12.shaderInt8                             = feat12.shaderInt8;
    en12.storageBuffer8BitAccess                = feat12.storageBuffer8BitAccess;
    en12.uniformAndStorageBuffer8BitAccess      = feat12.uniformAndStorageBuffer8BitAccess;
    en12.shaderSubgroupExtendedTypes            = feat12.shaderSubgroupExtendedTypes;
    en12.timelineSemaphore                      = feat12.timelineSemaphore;
    en12.scalarBlockLayout                      = feat12.scalarBlockLayout;

    VkPhysicalDeviceVulkan11Features en11{};
    en11.sType                    = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES;
    en11.pNext                    = &en12;
    en11.storageBuffer16BitAccess = feat11.storageBuffer16BitAccess;

    VkPhysicalDeviceFeatures2 en_feat2{};
    en_feat2.sType                     = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    en_feat2.pNext                     = &en11;
    en_feat2.features.shaderInt64      = feat2.features.shaderInt64;
    en_feat2.features.shaderInt16      = feat2.features.shaderInt16;

    std::vector<const char*> enabled_exts;
    if (en_cm.cooperativeMatrix) {
        enabled_exts.push_back(VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME);
    }
    const bool enable_ext_host = ext_host_mem && !caps_.has_host_cached_mem_type;
    if (enable_ext_host) {
        enabled_exts.push_back(VK_EXT_EXTERNAL_MEMORY_HOST_EXTENSION_NAME);
    }
    if (ext_mem_budget) {
        enabled_exts.push_back(VK_EXT_MEMORY_BUDGET_EXTENSION_NAME);
    }

    float q_prio = 1.0f;
    std::vector<VkDeviceQueueCreateInfo> queue_cis;
    VkDeviceQueueCreateInfo q_ci{};
    q_ci.sType            = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    q_ci.queueFamilyIndex = queue_family_;
    q_ci.queueCount       = 1;
    q_ci.pQueuePriorities = &q_prio;
    queue_cis.push_back(q_ci);

    if (has_dedicated_transfer_queue_ && transfer_queue_family_ != queue_family_) {
        VkDeviceQueueCreateInfo xfer_qci{};
        xfer_qci.sType            = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
        xfer_qci.queueFamilyIndex = transfer_queue_family_;
        xfer_qci.queueCount       = 1;
        xfer_qci.pQueuePriorities = &q_prio;
        queue_cis.push_back(xfer_qci);
    }

    VkDeviceCreateInfo dev_ci{};
    dev_ci.sType                   = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    dev_ci.pNext                   = &en_feat2;
    dev_ci.queueCreateInfoCount    = static_cast<uint32_t>(queue_cis.size());
    dev_ci.pQueueCreateInfos       = queue_cis.data();
    dev_ci.enabledExtensionCount   = static_cast<uint32_t>(enabled_exts.size());
    dev_ci.ppEnabledExtensionNames = enabled_exts.empty() ? nullptr : enabled_exts.data();

    res = vkCreateDevice(phys_dev_, &dev_ci, nullptr, &device_);
    if (res != VK_SUCCESS) {
        if (err) *err = vk_err_str("vkCreateDevice", res);
        destroy();
        return false;
    }

    caps_.has_bda                = true;
    caps_.has_dp4a               = (en13.shaderIntegerDotProduct == VK_TRUE) &&
                                   (!has_vk13 || dot_props.integerDotProduct4x8BitPackedSignedAccelerated == VK_TRUE);
    caps_.has_f16                = (en12.shaderFloat16 == VK_TRUE && en11.storageBuffer16BitAccess == VK_TRUE);
    caps_.has_i8                 = (en12.shaderInt8 == VK_TRUE && en12.storageBuffer8BitAccess == VK_TRUE);
    caps_.has_subgroup_size_ctrl = (en13.subgroupSizeControl == VK_TRUE && en13.computeFullSubgroups == VK_TRUE);
    caps_.has_coop_matrix        = (en_cm.cooperativeMatrix == VK_TRUE);
    caps_.has_timeline_semaphore = (en12.timelineSemaphore == VK_TRUE);

    // Inspect cooperative matrix properties for FP16 / INT8 16x16x16 support on RDNA3.5
    if (caps_.has_coop_matrix) {
        auto pfn_cm_props = reinterpret_cast<PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR>(
            vkGetInstanceProcAddr(instance_, "vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR"));
        if (pfn_cm_props) {
            uint32_t cm_cnt = 0;
            if (pfn_cm_props(phys_dev_, &cm_cnt, nullptr) == VK_SUCCESS && cm_cnt > 0) {
                std::vector<VkCooperativeMatrixPropertiesKHR> cm_props(cm_cnt);
                for (auto& p : cm_props) p.sType = VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR;
                if (pfn_cm_props(phys_dev_, &cm_cnt, cm_props.data()) == VK_SUCCESS) {
                    for (const auto& p : cm_props) {
                        if (p.scope == VK_SCOPE_SUBGROUP_KHR && p.MSize == 16 && p.NSize == 16 && p.KSize == 16) {
                            if (p.AType == VK_COMPONENT_TYPE_FLOAT16_KHR && p.BType == VK_COMPONENT_TYPE_FLOAT16_KHR)
                                caps_.has_coop_matrix_f16 = true;
                            if (p.AType == VK_COMPONENT_TYPE_SINT8_KHR && p.BType == VK_COMPONENT_TYPE_SINT8_KHR)
                                caps_.has_coop_matrix_i8 = true;
                        }
                    }
                }
            }
        }
    }

    pfn_get_bda_ = reinterpret_cast<PFN_vkGetBufferDeviceAddress>(
        vkGetDeviceProcAddr(device_, "vkGetBufferDeviceAddress"));
    if (!pfn_get_bda_) {
        pfn_get_bda_ = vkGetBufferDeviceAddress;
    }

    pfn_get_fence_status_ = reinterpret_cast<PFN_vkGetFenceStatus>(
        vkGetDeviceProcAddr(device_, "vkGetFenceStatus"));
    if (!pfn_get_fence_status_) {
        pfn_get_fence_status_ = vkGetFenceStatus;
    }

    set_fence_spin_us(parse_fence_spin_us_env());

    vkGetDeviceQueue(device_, queue_family_, 0, &queue_);
    if (has_dedicated_transfer_queue_ && transfer_queue_family_ != queue_family_) {
        vkGetDeviceQueue(device_, transfer_queue_family_, 0, &transfer_queue_);
    } else {
        transfer_queue_ = queue_;
    }

    VkCommandPoolCreateInfo pool_ci{};
    pool_ci.sType            = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    pool_ci.queueFamilyIndex = queue_family_;
    pool_ci.flags            = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    res = vkCreateCommandPool(device_, &pool_ci, nullptr, &cmd_pool_);
    if (res != VK_SUCCESS) {
        if (err) *err = vk_err_str("vkCreateCommandPool", res);
        destroy();
        return false;
    }

    VkCommandPoolCreateInfo xfer_pool_ci{};
    xfer_pool_ci.sType            = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    xfer_pool_ci.queueFamilyIndex = transfer_queue_family_;
    xfer_pool_ci.flags            = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT | VK_COMMAND_POOL_CREATE_TRANSIENT_BIT;
    res = vkCreateCommandPool(device_, &xfer_pool_ci, nullptr, &transfer_cmd_pool_);
    if (res != VK_SUCCESS) {
        if (err) *err = vk_err_str("vkCreateCommandPool(transfer)", res);
        destroy();
        return false;
    }

    VkPipelineCacheCreateInfo cache_ci{};
    cache_ci.sType = VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO;
    vkCreatePipelineCache(device_, &cache_ci, nullptr, &pipe_cache_);

    default_fence_ = create_fence(false);

    // When the driver exposes zero VK_MEMORY_PROPERTY_HOST_CACHED_BIT memory types (e.g. Mesa RADV 26.2.8),
    // verify VK_EXT_external_memory_host bit-exact GPU<->CPU coherency once command pool & queue exist.
    caps_.ext_host_coherent_verified = false;
    caps_.ext_host_mem_type_idx = UINT32_MAX;
    if (enable_ext_host) {
        const char* dis_env = std::getenv("STRIX_DISABLE_EXT_HOST");
        const bool disabled = dis_env && (dis_env[0] == '1' || dis_env[0] == 't' || dis_env[0] == 'T' ||
                                          dis_env[0] == 'y' || dis_env[0] == 'Y');
        if (!disabled) {
            (void)verify_ext_host_coherency();
        }
    }
    return true;
}

void VkRuntime::destroy() {
    if (device_ != VK_NULL_HANDLE) {
        vkDeviceWaitIdle(device_);
        release_staging_buffer();
        if (transfer_fence_ != VK_NULL_HANDLE) {
            vkDestroyFence(device_, transfer_fence_, nullptr);
            transfer_fence_ = VK_NULL_HANDLE;
        }
        if (transfer_cb_ != VK_NULL_HANDLE && cmd_pool_ != VK_NULL_HANDLE) {
            vkFreeCommandBuffers(device_, cmd_pool_, 1, &transfer_cb_);
            transfer_cb_ = VK_NULL_HANDLE;
        }
        if (default_fence_ != VK_NULL_HANDLE) {
            vkDestroyFence(device_, default_fence_, nullptr);
            default_fence_ = VK_NULL_HANDLE;
        }
        if (pipe_cache_ != VK_NULL_HANDLE) {
            vkDestroyPipelineCache(device_, pipe_cache_, nullptr);
            pipe_cache_ = VK_NULL_HANDLE;
        }
        if (cmd_pool_ != VK_NULL_HANDLE) {
            vkDestroyCommandPool(device_, cmd_pool_, nullptr);
            cmd_pool_ = VK_NULL_HANDLE;
        }
        if (transfer_cmd_pool_ != VK_NULL_HANDLE) {
            vkDestroyCommandPool(device_, transfer_cmd_pool_, nullptr);
            transfer_cmd_pool_ = VK_NULL_HANDLE;
        }
        vkDestroyDevice(device_, nullptr);
        device_ = VK_NULL_HANDLE;
    }
    if (instance_ != VK_NULL_HANDLE) {
        vkDestroyInstance(instance_, nullptr);
        instance_ = VK_NULL_HANDLE;
    }
    phys_dev_ = VK_NULL_HANDLE;
    queue_ = VK_NULL_HANDLE;
    queue_family_ = 0;
    transfer_queue_ = VK_NULL_HANDLE;
    transfer_queue_family_ = 0;
    has_dedicated_transfer_queue_ = false;
    pfn_get_bda_ = nullptr;
    pfn_get_fence_status_ = nullptr;
    device_lost_.store(false, std::memory_order_release);
    device_local_allocated_bytes_.store(0ULL, std::memory_order_relaxed);
    caps_ = {};
}

uint32_t VkRuntime::find_memory_type(uint32_t type_filter,
                                     VkMemoryPropertyFlags required,
                                     VkMemoryPropertyFlags preferred,
                                     VkMemoryPropertyFlags avoid) const {
    // Pass 1: required + preferred, without avoid
    for (uint32_t i = 0; i < mem_props_.memoryTypeCount; ++i) {
        if ((type_filter & (1u << i)) == 0) continue;
        VkMemoryPropertyFlags f = mem_props_.memoryTypes[i].propertyFlags;
        if ((f & (required | preferred)) == (required | preferred) && (f & avoid) == 0) {
            return i;
        }
    }
    // Pass 2: required, without avoid
    for (uint32_t i = 0; i < mem_props_.memoryTypeCount; ++i) {
        if ((type_filter & (1u << i)) == 0) continue;
        VkMemoryPropertyFlags f = mem_props_.memoryTypes[i].propertyFlags;
        if ((f & required) == required && (f & avoid) == 0) {
            return i;
        }
    }
    // Pass 3: required only
    for (uint32_t i = 0; i < mem_props_.memoryTypeCount; ++i) {
        if ((type_filter & (1u << i)) == 0) continue;
        VkMemoryPropertyFlags f = mem_props_.memoryTypes[i].propertyFlags;
        if ((f & required) == required) {
            return i;
        }
    }
    return UINT32_MAX;
}

uint64_t VkRuntime::max_buffer_alloc_bytes() const {
    uint64_t lim = UINT64_MAX;
    if (caps_.max_storage_buf_range > 0) lim = std::min(lim, caps_.max_storage_buf_range);
    if (caps_.max_memory_alloc_size > 0) lim = std::min(lim, caps_.max_memory_alloc_size);
    if (caps_.max_buffer_size > 0)       lim = std::min(lim, caps_.max_buffer_size);
    if (lim == UINT64_MAX) return 0;
    lim &= ~(static_cast<uint64_t>(kHugePageAlign) - 1ULL);
    // Keep 2 MiB headroom below maxMemoryAllocationSize so driver memory requirement rounding stays valid.
    if (caps_.max_memory_alloc_size > 0 && lim >= caps_.max_memory_alloc_size && lim > kHugePageAlign) {
        lim -= kHugePageAlign;
    }
    return lim;
}

VkMemoryBudgetInfo VkRuntime::query_device_local_memory_budget() const {
    VkMemoryBudgetInfo info{};
    info.heap_size_bytes     = caps_.device_local_bytes;
    info.budget_bytes        = caps_.device_local_bytes;
    info.tracked_alloc_bytes = device_local_allocated_bytes_.load(std::memory_order_relaxed);
    info.usage_bytes         = info.tracked_alloc_bytes;
    info.from_ext            = false;

    if (phys_dev_ == VK_NULL_HANDLE || !caps_.has_memory_budget) {
        return info;
    }

    VkPhysicalDeviceMemoryBudgetPropertiesEXT budget_props{};
    budget_props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT;
    VkPhysicalDeviceMemoryProperties2 props2{};
    props2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2;
    props2.pNext = &budget_props;
    vkGetPhysicalDeviceMemoryProperties2(phys_dev_, &props2);

    uint64_t best_heap_size = 0;
    uint64_t best_budget    = 0;
    uint64_t best_usage     = 0;
    for (uint32_t h = 0; h < props2.memoryProperties.memoryHeapCount && h < VK_MAX_MEMORY_HEAPS; ++h) {
        if ((props2.memoryProperties.memoryHeaps[h].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) != 0u) {
            const uint64_t hsz = props2.memoryProperties.memoryHeaps[h].size;
            if (hsz >= best_heap_size) {
                best_heap_size = hsz;
                best_budget    = budget_props.heapBudget[h];
                best_usage     = budget_props.heapUsage[h];
            }
        }
    }
    if (best_heap_size > 0 && best_budget > 0) {
        info.heap_size_bytes = best_heap_size;
        info.budget_bytes    = best_budget;
        info.usage_bytes     = best_usage;
        info.from_ext        = true;
    }
    return info;
}

VkBufferRef VkRuntime::alloc_buffer(size_t bytes, bool host_cached, bool device_only) {
    VkBufferRef ref{};
    if (device_ == VK_NULL_HANDLE || bytes == 0) return ref;

    size_t alloc_sz = (bytes >= kHugePageAlign) ? align_up(bytes, kHugePageAlign) : align_up(bytes, 256);

    const bool use_dev_only = device_only && !caps_.has_large_rebar_uma;
    if (host_cached && !use_dev_only && !caps_.has_host_cached_mem_type && caps_.ext_host_coherent_verified) {
        VkBufferRef imp = alloc_imported_host_buffer(alloc_sz);
        if (imp.valid()) return imp;
    }

    VkBufferCreateInfo bci{};
    bci.sType       = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bci.size        = alloc_sz;
    bci.usage       = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                      VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                      VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                      VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT |
                      VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
    const uint32_t concurrent_qfs[2] = {queue_family_, transfer_queue_family_};
    if (has_dedicated_transfer_queue_ && transfer_queue_family_ != queue_family_) {
        bci.sharingMode           = VK_SHARING_MODE_CONCURRENT;
        bci.queueFamilyIndexCount = 2;
        bci.pQueueFamilyIndices   = concurrent_qfs;
    } else {
        bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    }

    if (vkCreateBuffer(device_, &bci, nullptr, &ref.buffer) != VK_SUCCESS) {
        return {};
    }

    VkMemoryRequirements req{};
    vkGetBufferMemoryRequirements(device_, ref.buffer, &req);

    uint32_t candidates[4] = {UINT32_MAX, UINT32_MAX, UINT32_MAX, UINT32_MAX};
    uint32_t n_cand = 0;
    auto push_cand = [&](uint32_t idx) {
        if (idx == UINT32_MAX) return;
        for (uint32_t k = 0; k < n_cand; ++k) {
            if (candidates[k] == idx) return;
        }
        if (n_cand < 4) candidates[n_cand++] = idx;
    };

    if (use_dev_only) {
        // Non-ReBAR Windows UMA: prefer DEVICE_LOCAL-only heap (memoryHeaps[0], avoiding 256 MiB BAR),
        // then gracefully spill to HOST_VISIBLE | HOST_COHERENT (memoryHeaps[1]) on 32 GiB boxes if full!
        push_cand(find_memory_type(req.memoryTypeBits,
                                   VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
                                   0u,
                                   VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT));
        push_cand(find_memory_type(req.memoryTypeBits,
                                   VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                                   0u,
                                   VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT));
        push_cand(find_memory_type(req.memoryTypeBits,
                                   VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
                                   0u,
                                   0u));
        push_cand(find_memory_type(req.memoryTypeBits,
                                   VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                                   0u,
                                   0u));
    } else if (caps_.has_large_rebar_uma) {
        // Large-ReBAR UMA (e.g. Linux RADV .200): exact zero-copy HOST_VISIBLE | HOST_COHERENT | DEVICE_LOCAL path.
        // Host-readback buffers (host_cached == true, e.g. sc_.logits) MUST require HOST_CACHED_BIT first
        // so CPU sampling (--temp > 0) avoids slow uncached USWC ReBAR reads (~14 MB/s -> >40 GB/s).
        const VkMemoryPropertyFlags base_req = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        if (host_cached) {
            push_cand(find_memory_type(req.memoryTypeBits,
                                       base_req | VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
                                       VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
                                       0u));
        }
        const VkMemoryPropertyFlags pref = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT |
                                           (host_cached ? static_cast<VkMemoryPropertyFlags>(VK_MEMORY_PROPERTY_HOST_CACHED_BIT) : 0u);
        const VkMemoryPropertyFlags avoid = host_cached ? 0u : static_cast<VkMemoryPropertyFlags>(VK_MEMORY_PROPERTY_DEVICE_UNCACHED_BIT_AMD);
        push_cand(find_memory_type(req.memoryTypeBits, base_req, pref, avoid));
        push_cand(find_memory_type(req.memoryTypeBits, base_req, 0u, 0u));
    } else {
        // Non-ReBAR host-visible buffer: try small uncached buffers in 256 MiB BAR first,
        // and always fall back (or go directly for >64 MiB / host_cached) to system HOST_VISIBLE heap.
        const VkMemoryPropertyFlags base_req = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        const VkMemoryPropertyFlags hc_bit = host_cached ? static_cast<VkMemoryPropertyFlags>(VK_MEMORY_PROPERTY_HOST_CACHED_BIT) : 0u;
        if (!host_cached && alloc_sz <= (64ULL * 1024ULL * 1024ULL)) {
            push_cand(find_memory_type(req.memoryTypeBits, base_req, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0u));
        }
        push_cand(find_memory_type(req.memoryTypeBits, base_req, hc_bit, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT));
        push_cand(find_memory_type(req.memoryTypeBits, base_req, hc_bit, 0u));
    }

    VkMemoryAllocateFlagsInfo flags_info{};
    flags_info.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO;
    flags_info.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;

    VkMemoryAllocateInfo mai{};
    mai.sType          = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    mai.pNext          = &flags_info;
    mai.allocationSize = req.size;

    uint32_t mem_idx = UINT32_MAX;
    for (uint32_t k = 0; k < n_cand; ++k) {
        mai.memoryTypeIndex = candidates[k];
        if (vkAllocateMemory(device_, &mai, nullptr, &ref.memory) == VK_SUCCESS) {
            mem_idx = candidates[k];
            break;
        }
    }
    if (mem_idx == UINT32_MAX) {
        vkDestroyBuffer(device_, ref.buffer, nullptr);
        return {};
    }

    if (vkBindBufferMemory(device_, ref.buffer, ref.memory, 0) != VK_SUCCESS) {
        vkFreeMemory(device_, ref.memory, nullptr);
        vkDestroyBuffer(device_, ref.buffer, nullptr);
        return {};
    }

    if (!use_dev_only) {
        if (vkMapMemory(device_, ref.memory, 0, VK_WHOLE_SIZE, 0, &ref.host_ptr) != VK_SUCCESS) {
            vkFreeMemory(device_, ref.memory, nullptr);
            vkDestroyBuffer(device_, ref.buffer, nullptr);
            return {};
        }
    } else {
        ref.host_ptr = nullptr;
    }

    VkBufferDeviceAddressInfo bda_info{};
    bda_info.sType  = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO;
    bda_info.buffer = ref.buffer;
    ref.bda          = pfn_get_bda_(device_, &bda_info);
    ref.size         = alloc_sz;
    ref.offset       = 0;
    ref.mem_type_idx = mem_idx;
    ref.is_suballoc  = false;
    if (mem_idx < mem_props_.memoryTypeCount &&
        (mem_props_.memoryTypes[mem_idx].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) != 0u) {
        device_local_allocated_bytes_.fetch_add(static_cast<uint64_t>(alloc_sz), std::memory_order_relaxed);
    }
    return ref;
}

void VkRuntime::free_buffer(VkBufferRef& ref) {
    if (device_ == VK_NULL_HANDLE || ref.is_suballoc) {
        ref = {};
        return;
    }
    if (ref.memory != VK_NULL_HANDLE) {
        if (ref.mem_type_idx < mem_props_.memoryTypeCount &&
            (mem_props_.memoryTypes[ref.mem_type_idx].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) != 0u) {
            const uint64_t sz = static_cast<uint64_t>(ref.size);
            uint64_t cur = device_local_allocated_bytes_.load(std::memory_order_relaxed);
            while (cur > 0) {
                const uint64_t next = (cur > sz) ? (cur - sz) : 0ULL;
                if (device_local_allocated_bytes_.compare_exchange_weak(cur, next, std::memory_order_relaxed)) break;
            }
        }
        if (ref.host_ptr && !ref.imported_host_ptr) {
            vkUnmapMemory(device_, ref.memory);
        }
        vkFreeMemory(device_, ref.memory, nullptr);
    }
    if (ref.buffer != VK_NULL_HANDLE) {
        vkDestroyBuffer(device_, ref.buffer, nullptr);
    }
    if (ref.imported_host_ptr) {
#if defined(_WIN32)
        _aligned_free(ref.imported_host_ptr);
#else
        std::free(ref.imported_host_ptr);
#endif
    }
    ref = {};
}

VkBufferRef VkRuntime::alloc_imported_host_buffer(size_t alloc_sz) {
    VkBufferRef ref{};
    if (device_ == VK_NULL_HANDLE || caps_.ext_host_mem_type_idx == UINT32_MAX || alloc_sz == 0) {
        return ref;
    }

    VkExternalMemoryBufferCreateInfo emb{};
    emb.sType       = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO;
    emb.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT;

    VkBufferCreateInfo bci{};
    bci.sType       = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bci.pNext       = &emb;
    bci.size        = alloc_sz;
    bci.usage       = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                      VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                      VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                      VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT |
                      VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
    const uint32_t concurrent_qfs[2] = {queue_family_, transfer_queue_family_};
    if (has_dedicated_transfer_queue_ && transfer_queue_family_ != queue_family_) {
        bci.sharingMode           = VK_SHARING_MODE_CONCURRENT;
        bci.queueFamilyIndexCount = 2;
        bci.pQueueFamilyIndices   = concurrent_qfs;
    } else {
        bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    }

    if (vkCreateBuffer(device_, &bci, nullptr, &ref.buffer) != VK_SUCCESS) {
        return {};
    }
    VkMemoryRequirements req{};
    vkGetBufferMemoryRequirements(device_, ref.buffer, &req);

    // Verify selected memory type is compatible with buffer requirements before host import.
    if ((req.memoryTypeBits & (1u << caps_.ext_host_mem_type_idx)) == 0u) {
        vkDestroyBuffer(device_, ref.buffer, nullptr);
        return {};
    }

    // Allocate host backing strictly respecting max(minImportedHostPointerAlignment, req.alignment)
    // and max(alloc_sz, req.size) rounded up to final_align (prevents OOB import / VUID-01751).
    const size_t min_align   = std::max<size_t>(4096ULL, static_cast<size_t>(caps_.min_imported_host_ptr_align));
    const size_t final_align = std::max<size_t>(min_align, static_cast<size_t>(req.alignment));
    const size_t final_sz    = align_up(std::max<size_t>(alloc_sz, static_cast<size_t>(req.size)), final_align);

    void* ptr = nullptr;
#if defined(_WIN32)
    ptr = _aligned_malloc(final_sz, final_align);
#else
    if (posix_memalign(&ptr, final_align, final_sz) != 0) ptr = nullptr;
#endif
    if (!ptr) {
        vkDestroyBuffer(device_, ref.buffer, nullptr);
        return {};
    }
    std::memset(ptr, 0, final_sz);

    auto free_raw = [&]() {
#if defined(_WIN32)
        _aligned_free(ptr);
#else
        std::free(ptr);
#endif
    };

    VkImportMemoryHostPointerInfoEXT imp{};
    imp.sType        = VK_STRUCTURE_TYPE_IMPORT_MEMORY_HOST_POINTER_INFO_EXT;
    imp.handleType   = VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT;
    imp.pHostPointer = ptr;

    VkMemoryAllocateFlagsInfo flags_info{};
    flags_info.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO;
    flags_info.pNext = &imp;
    flags_info.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;

    VkMemoryAllocateInfo mai{};
    mai.sType           = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    mai.pNext           = &flags_info;
    mai.allocationSize  = final_sz;
    mai.memoryTypeIndex = caps_.ext_host_mem_type_idx;

    if (vkAllocateMemory(device_, &mai, nullptr, &ref.memory) != VK_SUCCESS ||
        vkBindBufferMemory(device_, ref.buffer, ref.memory, 0) != VK_SUCCESS) {
        if (ref.memory != VK_NULL_HANDLE) vkFreeMemory(device_, ref.memory, nullptr);
        vkDestroyBuffer(device_, ref.buffer, nullptr);
        free_raw();
        return {};
    }

    VkBufferDeviceAddressInfo bda_info{};
    bda_info.sType  = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO;
    bda_info.buffer = ref.buffer;
    ref.bda               = pfn_get_bda_(device_, &bda_info);
    ref.host_ptr          = ptr;
    ref.imported_host_ptr = ptr;
    ref.size              = alloc_sz;
    ref.offset            = 0;
    ref.mem_type_idx      = caps_.ext_host_mem_type_idx;
    ref.is_suballoc       = false;
    return ref;
}

bool VkRuntime::verify_ext_host_coherency() {
    if (device_ == VK_NULL_HANDLE || cmd_pool_ == VK_NULL_HANDLE || !caps_.has_ext_external_memory_host) {
        return false;
    }
    const size_t align = std::max<size_t>(4096ULL, static_cast<size_t>(caps_.min_imported_host_ptr_align));
    const size_t test_sz = align_up(65536ULL, align);
    void* ptr = nullptr;
#if defined(_WIN32)
    ptr = _aligned_malloc(test_sz, align);
#else
    if (posix_memalign(&ptr, align, test_sz) != 0) ptr = nullptr;
#endif
    if (!ptr) return false;
    auto free_raw = [&]() {
#if defined(_WIN32)
        _aligned_free(ptr);
#else
        std::free(ptr);
#endif
    };

    auto pfn_props = reinterpret_cast<PFN_vkGetMemoryHostPointerPropertiesEXT>(
        vkGetDeviceProcAddr(device_, "vkGetMemoryHostPointerPropertiesEXT"));
    uint32_t prop_bits = 0u;
    if (pfn_props) {
        VkMemoryHostPointerPropertiesEXT mhp{};
        mhp.sType = VK_STRUCTURE_TYPE_MEMORY_HOST_POINTER_PROPERTIES_EXT;
        if (pfn_props(device_, VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT, ptr, &mhp) == VK_SUCCESS) {
            prop_bits = mhp.memoryTypeBits;
        }
    }

    VkExternalMemoryBufferCreateInfo emb{};
    emb.sType       = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO;
    emb.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT;

    VkBufferCreateInfo bci{};
    bci.sType       = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bci.pNext       = &emb;
    bci.size        = test_sz;
    bci.usage       = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                      VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                      VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                      VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

    VkBuffer buf = VK_NULL_HANDLE;
    if (vkCreateBuffer(device_, &bci, nullptr, &buf) != VK_SUCCESS) {
        free_raw();
        return false;
    }
    VkMemoryRequirements req{};
    vkGetBufferMemoryRequirements(device_, buf, &req);
    vkDestroyBuffer(device_, buf, nullptr);

    // Candidate memory types: prefer driver-reported intersection first; if Mesa RADV 26.2.8
    // returns memoryTypeBits==0x0 from vkGetMemoryHostPointerPropertiesEXT, probe DEVICE_LOCAL
    // / HOST_VISIBLE candidates with a real bit-exact GPU->CPU and CPU->GPU coherency check.
    std::vector<uint32_t> cands;
    const uint32_t inter = req.memoryTypeBits & prop_bits;
    if (inter != 0u) {
        for (uint32_t i = 0; i < mem_props_.memoryTypeCount; ++i) {
            if ((inter & (1u << i)) != 0u) cands.push_back(i);
        }
    } else {
        for (uint32_t i = 0; i < mem_props_.memoryTypeCount; ++i) {
            if ((req.memoryTypeBits & (1u << i)) != 0u) cands.push_back(i);
        }
    }
    free_raw();

    // Scratch standard buffer for CPU->GPU round-trip verification
    VkBufferRef scratch = alloc_buffer(test_sz, /*host_cached=*/false, /*device_only=*/false);
    if (!scratch.valid() || !scratch.host_ptr) {
        if (scratch.valid()) free_buffer(scratch);
        return false;
    }

    VkCommandBuffer cb = alloc_command_buffer();
    VkFence fence = create_fence(false);
    if (cb == VK_NULL_HANDLE || fence == VK_NULL_HANDLE) {
        if (cb != VK_NULL_HANDLE) free_command_buffer(cb);
        if (fence != VK_NULL_HANDLE) destroy_fence(fence);
        free_buffer(scratch);
        return false;
    }

    bool ok = false;
    for (uint32_t mt : cands) {
        caps_.ext_host_mem_type_idx = mt;
        VkBufferRef test = alloc_imported_host_buffer(test_sz);
        if (!test.valid()) continue;

        auto* p32 = static_cast<uint32_t*>(test.host_ptr);
        const size_t n32 = test_sz / sizeof(uint32_t);
        std::memset(p32, 0x11, test_sz);

        // 1. GPU->CPU coherency: GPU fills 0xDEADBEEF, CPU reads directly from imported host pointer
        begin_cmd(cb, true);
        vkCmdFillBuffer(cb, test.buffer, 0, test_sz, 0xDEADBEEFu);
        cmd_barrier_host_read(cb);
        end_cmd(cb);
        submit_and_wait(cb, fence);
        bool g2c = true;
        for (size_t i = 0; i < n32; ++i) {
            if (p32[i] != 0xDEADBEEFu) { g2c = false; break; }
        }

        // 2. CPU->GPU coherency: CPU writes 0xCAFEBABE, GPU copies into scratch, CPU checks scratch
        bool c2g = false;
        if (g2c) {
            for (size_t i = 0; i < n32; ++i) p32[i] = 0xCAFEBABEu;
            std::memset(scratch.host_ptr, 0, test_sz);
            begin_cmd(cb, true);
            VkBufferCopy cp{0, 0, test_sz};
            vkCmdCopyBuffer(cb, test.buffer, scratch.buffer, 1, &cp);
            cmd_barrier_host_read(cb);
            end_cmd(cb);
            submit_and_wait(cb, fence);
            auto* s32 = static_cast<const uint32_t*>(scratch.host_ptr);
            c2g = true;
            for (size_t i = 0; i < n32; ++i) {
                if (s32[i] != 0xCAFEBABEu) { c2g = false; break; }
            }
        }

        free_buffer(test);
        if (g2c && c2g) {
            caps_.ext_host_coherent_verified = true;
            ok = true;
            break;
        }
    }

    if (!ok) caps_.ext_host_mem_type_idx = UINT32_MAX;
    free_command_buffer(cb);
    destroy_fence(fence);
    free_buffer(scratch);
    return ok;
}

VkBufferRef VkRuntime::create_pinned_host_buffer(size_t bytes, bool host_cached) {
    return alloc_buffer(bytes, host_cached, /*device_only=*/false);
}

VkBufferRef VkRuntime::create_device_buffer(size_t bytes) {
    return alloc_buffer(bytes, /*host_cached=*/false, /*device_only=*/true);
}

TransferStagingBuffer VkRuntime::create_transfer_staging_buffer(size_t bytes,
                                                                bool host_cached,
                                                                bool with_semaphore) {
    TransferStagingBuffer slot{};
    if (device_ == VK_NULL_HANDLE || transfer_cmd_pool_ == VK_NULL_HANDLE || bytes == 0) {
        return slot;
    }
    slot.buffer = create_pinned_host_buffer(bytes, host_cached);
    if (!slot.buffer.valid() || slot.buffer.host_ptr == nullptr) {
        if (slot.buffer.valid()) free_buffer(slot.buffer);
        return {};
    }
    {
        std::lock_guard<std::mutex> lock(transfer_mutex_);
        VkCommandBufferAllocateInfo ai{};
        ai.sType              = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        ai.commandPool        = transfer_cmd_pool_;
        ai.level              = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        ai.commandBufferCount = 1;
        if (vkAllocateCommandBuffers(device_, &ai, &slot.cmd_buf) != VK_SUCCESS) {
            slot.cmd_buf = VK_NULL_HANDLE;
        }
    }
    slot.fence = create_fence(false);
    if (with_semaphore && caps_.has_timeline_semaphore) {
        slot.signal_sem = create_timeline_semaphore(0);
    }
    if (!slot.valid()) {
        destroy_transfer_staging_buffer(slot);
        return {};
    }
    return slot;
}

void VkRuntime::destroy_transfer_staging_buffer(TransferStagingBuffer& slot) {
    if (device_ != VK_NULL_HANDLE) {
        if (slot.in_flight && slot.fence != VK_NULL_HANDLE) {
            wait_fence(slot.fence, UINT64_MAX);
        }
        if (slot.fence != VK_NULL_HANDLE) {
            vkDestroyFence(device_, slot.fence, nullptr);
        }
        if (slot.signal_sem != VK_NULL_HANDLE) {
            vkDestroySemaphore(device_, slot.signal_sem, nullptr);
        }
        if (slot.cmd_buf != VK_NULL_HANDLE && transfer_cmd_pool_ != VK_NULL_HANDLE) {
            std::lock_guard<std::mutex> lock(transfer_mutex_);
            vkFreeCommandBuffers(device_, transfer_cmd_pool_, 1, &slot.cmd_buf);
        }
        free_buffer(slot.buffer);
    }
    slot = {};
}

bool VkRuntime::submit_async_copy(TransferStagingBuffer& slot,
                                  const VkBufferRef& dst,
                                  size_t bytes,
                                  size_t src_offset,
                                  size_t dst_offset,
                                  uint64_t timeline_signal_value) {
    if (bytes == 0) return true;
    return submit_async_copy_regions(slot, dst, &src_offset, &dst_offset, &bytes, 1, timeline_signal_value);
}

bool VkRuntime::submit_async_copy_regions(TransferStagingBuffer& slot,
                                          const VkBufferRef& dst,
                                          const size_t* src_offsets,
                                          const size_t* dst_offsets,
                                          const size_t* sizes,
                                          uint32_t count,
                                          uint64_t timeline_signal_value) {
    if (is_device_lost() || device_ == VK_NULL_HANDLE || transfer_queue_ == VK_NULL_HANDLE || !slot.valid() || !dst.valid()) {
        return false;
    }
    if (count == 0) return true;
    if (!src_offsets || !dst_offsets || !sizes) return false;

    std::vector<VkBufferCopy> copies;
    copies.reserve(count);
    for (uint32_t i = 0; i < count; ++i) {
        const size_t sz = sizes[i];
        if (sz == 0) continue;
        if (src_offsets[i] > slot.buffer.size || sz > slot.buffer.size - src_offsets[i]) return false;
        if (dst_offsets[i] > dst.size || sz > dst.size - dst_offsets[i]) return false;
        VkBufferCopy c{};
        c.srcOffset = static_cast<VkDeviceSize>(slot.buffer.offset + src_offsets[i]);
        c.dstOffset = static_cast<VkDeviceSize>(dst.offset + dst_offsets[i]);
        c.size      = static_cast<VkDeviceSize>(sz);
        copies.push_back(c);
    }
    if (copies.empty()) return true;

    if (slot.in_flight) {
        if (!wait_transfer_fence(slot, UINT64_MAX)) {
            return false;
        }
    }

    std::lock_guard<std::mutex> xfer_lock(transfer_mutex_);
    if (vkResetCommandBuffer(slot.cmd_buf, 0) != VK_SUCCESS) {
        return false;
    }
    VkCommandBufferBeginInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    if (vkBeginCommandBuffer(slot.cmd_buf, &bi) != VK_SUCCESS) {
        return false;
    }
    vkCmdCopyBuffer(slot.cmd_buf,
                    slot.buffer.buffer,
                    dst.buffer,
                    static_cast<uint32_t>(copies.size()),
                    copies.data());
    if (!has_dedicated_transfer_queue_) {
        cmd_barrier_transfer_to_compute(slot.cmd_buf);
    }
    if (vkEndCommandBuffer(slot.cmd_buf) != VK_SUCCESS) {
        return false;
    }

    const VkResult reset_res = vkResetFences(device_, 1, &slot.fence);
    if (reset_res != VK_SUCCESS) {
        if (reset_res == VK_ERROR_DEVICE_LOST) mark_device_lost("vkResetFences(transfer)", reset_res);
        return false;
    }

    VkTimelineSemaphoreSubmitInfo tl_info{};
    tl_info.sType = VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO;
    const bool use_tl = (slot.signal_sem != VK_NULL_HANDLE && timeline_signal_value > 0 && caps_.has_timeline_semaphore);
    if (use_tl) {
        tl_info.signalSemaphoreValueCount = 1;
        tl_info.pSignalSemaphoreValues    = &timeline_signal_value;
    }

    VkSubmitInfo si{};
    si.sType              = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.pNext              = use_tl ? &tl_info : nullptr;
    si.commandBufferCount = 1;
    si.pCommandBuffers    = &slot.cmd_buf;
    if (use_tl) {
        si.signalSemaphoreCount = 1;
        si.pSignalSemaphores    = &slot.signal_sem;
    }

    VkResult res = VK_SUCCESS;
    if (has_dedicated_transfer_queue_ && transfer_queue_ != queue_) {
        res = vkQueueSubmit(transfer_queue_, 1, &si, slot.fence);
    } else {
        std::lock_guard<std::mutex> compute_lock(compute_queue_mutex_);
        res = vkQueueSubmit(transfer_queue_, 1, &si, slot.fence);
    }
    if (res != VK_SUCCESS) {
        if (res == VK_ERROR_DEVICE_LOST) mark_device_lost("vkQueueSubmit(transfer)", res);
        return false;
    }
    slot.in_flight = true;
    return true;
}

bool VkRuntime::poll_transfer_fence(TransferStagingBuffer& slot) {
    if (is_device_lost()) {
        slot.in_flight = false;
        return false;
    }
    if (!slot.in_flight) return true;
    if (device_ == VK_NULL_HANDLE || slot.fence == VK_NULL_HANDLE) return false;
    PFN_vkGetFenceStatus get_status = pfn_get_fence_status_ ? pfn_get_fence_status_ : vkGetFenceStatus;
    const VkResult st = get_status(device_, slot.fence);
    if (st == VK_SUCCESS) {
        slot.in_flight = false;
        return true;
    }
    if (st == VK_ERROR_DEVICE_LOST) {
        slot.in_flight = false;
        mark_device_lost("vkGetFenceStatus(transfer)", st);
    }
    return false;
}

bool VkRuntime::wait_transfer_fence(TransferStagingBuffer& slot, uint64_t timeout_ns) {
    if (is_device_lost()) {
        slot.in_flight = false;
        return false;
    }
    if (!slot.in_flight) return true;
    if (device_ == VK_NULL_HANDLE || slot.fence == VK_NULL_HANDLE) return false;
    wait_fence(slot.fence, timeout_ns);
    if (is_device_lost()) {
        slot.in_flight = false;
        return false;
    }
    PFN_vkGetFenceStatus get_status = pfn_get_fence_status_ ? pfn_get_fence_status_ : vkGetFenceStatus;
    const VkResult st = get_status(device_, slot.fence);
    if (st == VK_SUCCESS) {
        slot.in_flight = false;
        return true;
    }
    if (st == VK_ERROR_DEVICE_LOST) {
        slot.in_flight = false;
        mark_device_lost("vkGetFenceStatus(wait_transfer)", st);
    }
    return false;
}

bool VkRuntime::ensure_transfer_resources(size_t min_staging_bytes) {
    if (device_ == VK_NULL_HANDLE) return false;
    if (transfer_cb_ == VK_NULL_HANDLE) {
        transfer_cb_ = alloc_command_buffer();
        if (transfer_cb_ == VK_NULL_HANDLE) return false;
    }
    if (transfer_fence_ == VK_NULL_HANDLE) {
        transfer_fence_ = create_fence(false);
        if (transfer_fence_ == VK_NULL_HANDLE) return false;
    }
    if (min_staging_bytes > 0 && !staging_buf_.valid()) {
        constexpr size_t kPreferredStaging = 64ULL * 1024ULL * 1024ULL;
        constexpr size_t kFallbackStaging  = 16ULL * 1024ULL * 1024ULL;
        staging_buf_ = alloc_buffer(kPreferredStaging, /*host_cached=*/true, /*device_only=*/false);
        if (!staging_buf_.valid() || !staging_buf_.host_ptr) {
            if (staging_buf_.valid()) free_buffer(staging_buf_);
            staging_buf_ = alloc_buffer(kFallbackStaging, /*host_cached=*/true, /*device_only=*/false);
        }
        if (!staging_buf_.valid() || !staging_buf_.host_ptr) {
            if (staging_buf_.valid()) free_buffer(staging_buf_);
            return false;
        }
    }
    return true;
}

void VkRuntime::release_staging_buffer() {
    if (staging_buf_.valid()) {
        free_buffer(staging_buf_);
    }
}

bool VkRuntime::upload_to_buffer(const VkBufferRef& dst, const void* src, size_t bytes, size_t dst_offset) {
    if (!dst.valid()) return false;
    if (bytes == 0) return true;
    if (!src || dst_offset + bytes > dst.size) return false;

    if (dst.host_ptr != nullptr) {
        std::memcpy(static_cast<uint8_t*>(dst.host_ptr) + dst_offset, src, bytes);
        return true;
    }

    if (!ensure_transfer_resources(1)) {
        return false;
    }

    const uint8_t* src_bytes = static_cast<const uint8_t*>(src);
    const size_t chunk_cap = staging_buf_.size;
    size_t copied = 0;
    while (copied < bytes) {
        const size_t chunk = std::min(bytes - copied, chunk_cap);
        std::memcpy(staging_buf_.host_ptr, src_bytes + copied, chunk);

        begin_cmd(transfer_cb_, true);
        VkBufferCopy region{};
        region.srcOffset = 0;
        region.dstOffset = dst.offset + dst_offset + copied;
        region.size      = chunk;
        vkCmdCopyBuffer(transfer_cb_, staging_buf_.buffer, dst.buffer, 1, &region);
        cmd_barrier_transfer_to_compute(transfer_cb_);
        end_cmd(transfer_cb_);
        submit_and_wait(transfer_cb_, transfer_fence_);

        copied += chunk;
    }
    return true;
}

bool VkRuntime::zero_buffer(const VkBufferRef& dst) {
    return zero_buffers(&dst, 1);
}

bool VkRuntime::zero_buffers(const VkBufferRef* refs, size_t count) {
    if (!refs || count == 0) return true;

    bool has_device_only = false;
    for (size_t i = 0; i < count; ++i) {
        const VkBufferRef& r = refs[i];
        if (!r.valid() || r.size == 0) continue;
        if (r.host_ptr != nullptr) {
            std::memset(r.host_ptr, 0, r.size);
        } else {
            has_device_only = true;
        }
    }

    if (!has_device_only) return true;
    if (!ensure_transfer_resources(0)) return false;

    begin_cmd(transfer_cb_, true);
    for (size_t i = 0; i < count; ++i) {
        const VkBufferRef& r = refs[i];
        if (!r.valid() || r.host_ptr != nullptr || r.size == 0) continue;
        const VkDeviceSize fill_sz = (static_cast<VkDeviceSize>(r.size) + 3ULL) & ~3ULL;
        vkCmdFillBuffer(transfer_cb_, r.buffer, r.offset, fill_sz, 0u);
    }
    cmd_barrier_transfer_to_compute(transfer_cb_);
    end_cmd(transfer_cb_);
    submit_and_wait(transfer_cb_, transfer_fence_);
    return true;
}

VkComputePipeline VkRuntime::create_pipeline_from_file(const std::string& spv_path,
                                                       uint32_t push_constant_bytes,
                                                       uint32_t required_subgroup_size,
                                                       const std::vector<VkSpecEntry>& specs,
                                                       std::string* err) {
    std::ifstream ifs(spv_path, std::ios::binary | std::ios::ate);
    if (!ifs) {
        if (err) *err = "Failed to open SPIR-V file: " + spv_path;
        return {};
    }
    const std::streamsize byte_len = ifs.tellg();
    if (byte_len <= 0 || (byte_len % 4) != 0) {
        if (err) *err = "Invalid SPIR-V file size: " + spv_path;
        return {};
    }
    ifs.seekg(0, std::ios::beg);
    std::vector<uint32_t> words(static_cast<size_t>(byte_len) / 4);
    if (!ifs.read(reinterpret_cast<char*>(words.data()), byte_len)) {
        if (err) *err = "Failed to read SPIR-V file: " + spv_path;
        return {};
    }
    return create_pipeline_from_spv(words.data(), words.size(), spv_path, push_constant_bytes, required_subgroup_size, specs, err);
}

VkComputePipeline VkRuntime::create_pipeline_from_spv(const uint32_t* spv_words,
                                                      size_t word_count,
                                                      const std::string& name,
                                                      uint32_t push_constant_bytes,
                                                      uint32_t required_subgroup_size,
                                                      const std::vector<VkSpecEntry>& specs,
                                                      std::string* err) {
    VkComputePipeline out{};
    out.name = name;
    out.push_constant_bytes = push_constant_bytes;

    VkShaderModuleCreateInfo sm_ci{};
    sm_ci.sType    = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    sm_ci.codeSize = word_count * sizeof(uint32_t);
    sm_ci.pCode    = spv_words;
    VkResult res = vkCreateShaderModule(device_, &sm_ci, nullptr, &out.module);
    if (res != VK_SUCCESS) {
        if (err) *err = vk_err_str("vkCreateShaderModule", res);
        return {};
    }

    VkPushConstantRange pc_range{};
    pc_range.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    pc_range.offset     = 0;
    pc_range.size       = push_constant_bytes;

    VkPipelineLayoutCreateInfo pl_ci{};
    pl_ci.sType                  = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    pl_ci.setLayoutCount         = 0;
    pl_ci.pSetLayouts            = nullptr;
    pl_ci.pushConstantRangeCount = push_constant_bytes > 0 ? 1u : 0u;
    pl_ci.pPushConstantRanges    = push_constant_bytes > 0 ? &pc_range : nullptr;
    res = vkCreatePipelineLayout(device_, &pl_ci, nullptr, &out.layout);
    if (res != VK_SUCCESS) {
        vkDestroyShaderModule(device_, out.module, nullptr);
        if (err) *err = vk_err_str("vkCreatePipelineLayout", res);
        return {};
    }

    std::vector<VkSpecializationMapEntry> map_entries;
    std::vector<uint32_t> spec_vals;
    VkSpecializationInfo spec_info{};
    if (!specs.empty()) {
        map_entries.reserve(specs.size());
        spec_vals.reserve(specs.size());
        for (size_t i = 0; i < specs.size(); ++i) {
            VkSpecializationMapEntry e{};
            e.constantID = specs[i].id;
            e.offset     = static_cast<uint32_t>(i * sizeof(uint32_t));
            e.size       = sizeof(uint32_t);
            map_entries.push_back(e);
            spec_vals.push_back(specs[i].value);
        }
        spec_info.mapEntryCount = static_cast<uint32_t>(map_entries.size());
        spec_info.pMapEntries   = map_entries.data();
        spec_info.dataSize      = spec_vals.size() * sizeof(uint32_t);
        spec_info.pData         = spec_vals.data();
    }

    VkPipelineShaderStageRequiredSubgroupSizeCreateInfo req_sg{};
    req_sg.sType                = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO;
    req_sg.requiredSubgroupSize = required_subgroup_size;

    const bool use_req_sg = (required_subgroup_size > 0 &&
                             caps_.has_subgroup_size_ctrl &&
                             required_subgroup_size >= caps_.min_subgroup_size &&
                             required_subgroup_size <= caps_.max_subgroup_size);

    VkPipelineShaderStageCreateInfo stage_ci{};
    stage_ci.sType               = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stage_ci.pNext               = use_req_sg ? &req_sg : nullptr;
    stage_ci.flags               = use_req_sg ? static_cast<VkPipelineShaderStageCreateFlags>(VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT) : 0u;
    stage_ci.stage               = VK_SHADER_STAGE_COMPUTE_BIT;
    stage_ci.module              = out.module;
    stage_ci.pName               = "main";
    stage_ci.pSpecializationInfo = specs.empty() ? nullptr : &spec_info;

    VkComputePipelineCreateInfo cp_ci{};
    cp_ci.sType  = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    cp_ci.stage  = stage_ci;
    cp_ci.layout = out.layout;

    res = vkCreateComputePipelines(device_, pipe_cache_, 1, &cp_ci, nullptr, &out.pipeline);
    if (res != VK_SUCCESS) {
        vkDestroyPipelineLayout(device_, out.layout, nullptr);
        vkDestroyShaderModule(device_, out.module, nullptr);
        if (err) *err = vk_err_str(("vkCreateComputePipelines(" + name + ")").c_str(), res);
        return {};
    }
    return out;
}

void VkRuntime::destroy_pipeline(VkComputePipeline& p) {
    if (device_ != VK_NULL_HANDLE) {
        if (p.pipeline != VK_NULL_HANDLE) vkDestroyPipeline(device_, p.pipeline, nullptr);
        if (p.layout != VK_NULL_HANDLE)   vkDestroyPipelineLayout(device_, p.layout, nullptr);
        if (p.module != VK_NULL_HANDLE)   vkDestroyShaderModule(device_, p.module, nullptr);
    }
    p = {};
}

VkCommandBuffer VkRuntime::alloc_command_buffer() {
    VkCommandBufferAllocateInfo ai{};
    ai.sType              = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    ai.commandPool        = cmd_pool_;
    ai.level              = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    ai.commandBufferCount = 1;
    VkCommandBuffer cb = VK_NULL_HANDLE;
    vkAllocateCommandBuffers(device_, &ai, &cb);
    return cb;
}

void VkRuntime::free_command_buffer(VkCommandBuffer cb) {
    if (device_ != VK_NULL_HANDLE && cmd_pool_ != VK_NULL_HANDLE && cb != VK_NULL_HANDLE) {
        vkFreeCommandBuffers(device_, cmd_pool_, 1, &cb);
    }
}

VkFence VkRuntime::create_fence(bool signaled) {
    VkFenceCreateInfo fi{};
    fi.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    fi.flags = signaled ? static_cast<VkFenceCreateFlags>(VK_FENCE_CREATE_SIGNALED_BIT) : 0u;
    VkFence f = VK_NULL_HANDLE;
    vkCreateFence(device_, &fi, nullptr, &f);
    return f;
}

void VkRuntime::destroy_fence(VkFence fence) {
    if (device_ != VK_NULL_HANDLE && fence != VK_NULL_HANDLE) {
        vkDestroyFence(device_, fence, nullptr);
    }
}

VkSemaphore VkRuntime::create_timeline_semaphore(uint64_t initial_value) {
    VkSemaphoreTypeCreateInfo type_ci{};
    type_ci.sType         = VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO;
    type_ci.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
    type_ci.initialValue  = initial_value;

    VkSemaphoreCreateInfo ci{};
    ci.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
    ci.pNext = &type_ci;

    VkSemaphore sem = VK_NULL_HANDLE;
    vkCreateSemaphore(device_, &ci, nullptr, &sem);
    return sem;
}

void VkRuntime::destroy_semaphore(VkSemaphore sem) {
    if (device_ != VK_NULL_HANDLE && sem != VK_NULL_HANDLE) {
        vkDestroySemaphore(device_, sem, nullptr);
    }
}

void VkRuntime::begin_cmd(VkCommandBuffer cb, bool one_time_submit) {
    vkResetCommandBuffer(cb, 0);
    VkCommandBufferBeginInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    bi.flags = one_time_submit ? static_cast<VkCommandBufferUsageFlags>(VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT) : 0u;
    vkBeginCommandBuffer(cb, &bi);
}

void VkRuntime::end_cmd(VkCommandBuffer cb) {
    vkEndCommandBuffer(cb);
}

void VkRuntime::cmd_barrier_compute(VkCommandBuffer cb) {
    VkMemoryBarrier mb{};
    mb.sType         = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_INDIRECT_COMMAND_READ_BIT;
    vkCmdPipelineBarrier(
        cb,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT,
        0, 1, &mb, 0, nullptr, 0, nullptr);
}

void VkRuntime::cmd_barrier_host_read(VkCommandBuffer cb) {
    VkMemoryBarrier mb{};
    mb.sType         = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_HOST_READ_BIT | VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    vkCmdPipelineBarrier(
        cb,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
        VK_PIPELINE_STAGE_HOST_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        0, 1, &mb, 0, nullptr, 0, nullptr);
}

void VkRuntime::cmd_barrier_transfer_to_compute(VkCommandBuffer cb) {
    VkMemoryBarrier mb{};
    mb.sType         = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    mb.srcAccessMask = VK_ACCESS_HOST_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_INDIRECT_COMMAND_READ_BIT;
    vkCmdPipelineBarrier(
        cb,
        VK_PIPELINE_STAGE_HOST_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT,
        0, 1, &mb, 0, nullptr, 0, nullptr);
}

void VkRuntime::cmd_dispatch(VkCommandBuffer cb,
                             const VkComputePipeline& p,
                             const void* push_data,
                             uint32_t push_bytes,
                             uint32_t gx, uint32_t gy, uint32_t gz) {
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p.pipeline);
    if (push_data && push_bytes > 0) {
        vkCmdPushConstants(cb, p.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, push_bytes, push_data);
    }
    vkCmdDispatch(cb, gx, gy, gz);
}

void VkRuntime::cmd_dispatch_indirect(VkCommandBuffer cb,
                                      const VkComputePipeline& p,
                                      const void* push_data,
                                      uint32_t push_bytes,
                                      VkBuffer indirect_buf,
                                      VkDeviceSize indirect_offset) {
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p.pipeline);
    if (push_data && push_bytes > 0) {
        vkCmdPushConstants(cb, p.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, push_bytes, push_data);
    }
    vkCmdDispatchIndirect(cb, indirect_buf, indirect_offset);
}

void VkRuntime::set_fence_spin_us(uint64_t us) {
    const uint64_t clamped = std::min<uint64_t>(us, kMaxFenceSpinUs);
    fence_spin_ns_ = clamped * 1000ULL;
}

double VkRuntime::submit_and_wait(VkCommandBuffer cb, VkFence fence) {
    if (is_device_lost() || device_ == VK_NULL_HANDLE || queue_ == VK_NULL_HANDLE) {
        return 0.0;
    }
    VkFence f = (fence != VK_NULL_HANDLE) ? fence : default_fence_;
    auto t0 = std::chrono::steady_clock::now();
    {
        std::lock_guard<std::mutex> lock(compute_queue_mutex_);
        const VkResult r_reset = vkResetFences(device_, 1, &f);
        if (r_reset != VK_SUCCESS) {
            if (r_reset == VK_ERROR_DEVICE_LOST) mark_device_lost("vkResetFences", r_reset);
            return 0.0;
        }

        VkSubmitInfo si{};
        si.sType              = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        si.commandBufferCount = 1;
        si.pCommandBuffers    = &cb;

        const VkResult r_sub = vkQueueSubmit(queue_, 1, &si, f);
        if (r_sub != VK_SUCCESS) {
            if (r_sub == VK_ERROR_DEVICE_LOST) mark_device_lost("vkQueueSubmit", r_sub);
            return 0.0;
        }
    }
    wait_fence(f, UINT64_MAX);
    auto t1 = std::chrono::steady_clock::now();
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

void VkRuntime::submit_async(VkCommandBuffer cb, VkFence fence) {
    if (is_device_lost() || device_ == VK_NULL_HANDLE || queue_ == VK_NULL_HANDLE) {
        return;
    }
    std::lock_guard<std::mutex> lock(compute_queue_mutex_);
    const VkResult r_reset = vkResetFences(device_, 1, &fence);
    if (r_reset != VK_SUCCESS) {
        if (r_reset == VK_ERROR_DEVICE_LOST) mark_device_lost("vkResetFences(async)", r_reset);
        return;
    }
    VkSubmitInfo si{};
    si.sType              = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1;
    si.pCommandBuffers    = &cb;
    const VkResult r_sub = vkQueueSubmit(queue_, 1, &si, fence);
    if (r_sub == VK_ERROR_DEVICE_LOST) {
        mark_device_lost("vkQueueSubmit(async)", r_sub);
    }
}

void VkRuntime::wait_fence(VkFence fence, uint64_t timeout_ns) {
    if (is_device_lost() || device_ == VK_NULL_HANDLE || fence == VK_NULL_HANDLE) {
        return;
    }

    // Legacy kernel-sleep path when STRIX_FENCE_SPIN_US=0 or zero timeout.
    if (fence_spin_ns_ == 0ULL || timeout_ns == 0ULL) {
        const VkResult wr = vkWaitForFences(device_, 1, &fence, VK_TRUE, timeout_ns);
        if (wr == VK_ERROR_DEVICE_LOST) mark_device_lost("vkWaitForFences", wr);
        return;
    }

    PFN_vkGetFenceStatus get_status = pfn_get_fence_status_ ? pfn_get_fence_status_ : vkGetFenceStatus;

    // Fast path: check once before reading the clock.
    VkResult st = get_status(device_, fence);
    if (st == VK_SUCCESS || st != VK_NOT_READY) {
        if (st == VK_ERROR_DEVICE_LOST) mark_device_lost("vkGetFenceStatus", st);
        return;
    }

    // Hybrid user-space spin-then-sleep (AMD Loom completion_spin_ns technique):
    // Poll vkGetFenceStatus with _mm_pause() up to fence_spin_ns_ to avoid Linux
    // drm_syncobj IRQ + scheduler wakeup latency on short decode submits, then
    // fall back to vkWaitForFences so long prefill CBs do not burn CPU/APU TDP.
    const uint64_t spin_ns = std::min<uint64_t>(fence_spin_ns_, timeout_ns);
    const auto spin_start = std::chrono::steady_clock::now();
    const auto spin_deadline = spin_start + std::chrono::nanoseconds(static_cast<int64_t>(spin_ns));

    while (true) {
        cpu_relax();
        cpu_relax();
        cpu_relax();
        cpu_relax();

        st = get_status(device_, fence);
        if (st == VK_SUCCESS || st != VK_NOT_READY) {
            if (st == VK_ERROR_DEVICE_LOST) mark_device_lost("vkGetFenceStatus(spin)", st);
            return;
        }

        const auto now = std::chrono::steady_clock::now();
        if (now >= spin_deadline) {
            VkResult wr = VK_SUCCESS;
            if (timeout_ns == UINT64_MAX) {
                wr = vkWaitForFences(device_, 1, &fence, VK_TRUE, UINT64_MAX);
            } else {
                const auto elapsed_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(now - spin_start).count();
                if (elapsed_ns < 0) {
                    wr = vkWaitForFences(device_, 1, &fence, VK_TRUE, timeout_ns);
                } else if (static_cast<uint64_t>(elapsed_ns) < timeout_ns) {
                    wr = vkWaitForFences(device_, 1, &fence, VK_TRUE, timeout_ns - static_cast<uint64_t>(elapsed_ns));
                }
            }
            if (wr == VK_ERROR_DEVICE_LOST) mark_device_lost("vkWaitForFences(fallback)", wr);
            return;
        }
    }
}

void VkRuntime::wait_idle() {
    if (device_ != VK_NULL_HANDLE && !is_device_lost()) {
        const VkResult r = vkDeviceWaitIdle(device_);
        if (r == VK_ERROR_DEVICE_LOST) mark_device_lost("vkDeviceWaitIdle", r);
    }
}

VkQueryPool VkRuntime::create_timestamp_query_pool(uint32_t query_count) {
    if (device_ == VK_NULL_HANDLE || query_count == 0u || caps_.timestamp_period_ns <= 0.0f) return VK_NULL_HANDLE;
    VkQueryPoolCreateInfo ci{};
    ci.sType      = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
    ci.queryType  = VK_QUERY_TYPE_TIMESTAMP;
    ci.queryCount = query_count;
    VkQueryPool pool = VK_NULL_HANDLE;
    if (vkCreateQueryPool(device_, &ci, nullptr, &pool) != VK_SUCCESS) return VK_NULL_HANDLE;
    return pool;
}

void VkRuntime::destroy_query_pool(VkQueryPool pool) {
    if (device_ != VK_NULL_HANDLE && pool != VK_NULL_HANDLE) {
        vkDestroyQueryPool(device_, pool, nullptr);
    }
}

void VkRuntime::cmd_reset_query_pool(VkCommandBuffer cb, VkQueryPool pool, uint32_t first, uint32_t count) {
    if (cb != VK_NULL_HANDLE && pool != VK_NULL_HANDLE && count > 0u) {
        vkCmdResetQueryPool(cb, pool, first, count);
    }
}

void VkRuntime::cmd_write_timestamp(VkCommandBuffer cb, VkQueryPool pool, uint32_t query) {
    if (cb != VK_NULL_HANDLE && pool != VK_NULL_HANDLE) {
        vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, pool, query);
    }
}

bool VkRuntime::read_timestamp_queries_u64(VkQueryPool pool, uint32_t count, std::vector<uint64_t>& out) {
    out.clear();
    if (device_ == VK_NULL_HANDLE || pool == VK_NULL_HANDLE || count == 0u || is_device_lost()) return false;
    // Use WITH_AVAILABILITY_BIT without WAIT_BIT (fence already completed via submit_and_wait) so unwritten
    // optional timestamps (e.g. non-final prefill chunks) never stall waiting for an unwritten query slot.
    std::vector<uint64_t> raw(static_cast<size_t>(count) * 2u, 0ULL);
    const VkResult r = vkGetQueryPoolResults(
        device_, pool, 0u, count,
        raw.size() * sizeof(uint64_t), raw.data(), 2u * sizeof(uint64_t),
        VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WITH_AVAILABILITY_BIT);
    if (r != VK_SUCCESS && r != VK_NOT_READY) return false;
    out.resize(count, 0ULL);
    for (uint32_t i = 0u; i < count; ++i) {
        out[i] = (raw[static_cast<size_t>(i) * 2u + 1u] != 0ULL) ? raw[static_cast<size_t>(i) * 2u] : 0ULL;
    }
    return true;
}

#endif // STRIX_HAS_VULKAN

} // namespace strix
