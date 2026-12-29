#pragma once

#ifndef STRIX_HAS_VULKAN
#define STRIX_HAS_VULKAN 1
#endif

#if STRIX_HAS_VULKAN
#include <vulkan/vulkan.h>
#else
#include <cstdint>
#ifndef VK_NULL_HANDLE
#define VK_NULL_HANDLE nullptr
#endif
using VkInstance                       = void*;
using VkPhysicalDevice                 = void*;
using VkDevice                         = void*;
using VkQueue                          = void*;
using VkCommandPool                    = void*;
using VkCommandBuffer                  = void*;
using VkPipelineCache                  = void*;
using VkPipeline                       = void*;
using VkPipelineLayout                 = void*;
using VkShaderModule                   = void*;
using VkBuffer                         = void*;
using VkDeviceMemory                   = void*;
using VkFence                          = void*;
using VkSemaphore                      = void*;
using VkQueryPool                      = void*;
using VkDeviceSize                     = uint64_t;
using VkMemoryPropertyFlags            = uint32_t;
using VkResult                         = int32_t;
using PFN_vkGetBufferDeviceAddress     = void*;
using PFN_vkGetFenceStatus             = void*;
struct VkPhysicalDeviceMemoryProperties {
    uint32_t memoryTypeCount = 0;
    uint32_t memoryHeapCount = 0;
};
#endif

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <string>
#include <vector>

namespace strix {

// Handle to a GPU buffer (standalone or sub-allocated from a 2 MiB-aligned mega-buffer).
// All shaders address buffers directly via 64-bit VK_KHR_buffer_device_address (bda),
// eliminating descriptor set updates and binding overhead on the hot path.
struct VkBufferRef {
    VkBuffer       buffer       = VK_NULL_HANDLE;
    VkDeviceMemory memory            = VK_NULL_HANDLE;
    uint64_t       bda               = 0;        // 64-bit GPU virtual address (base + offset)
    void*          host_ptr          = nullptr;  // Persistently mapped CPU pointer (UMA zero-copy)
    void*          imported_host_ptr = nullptr;  // Non-null when backed by VK_EXT_external_memory_host
    size_t         size              = 0;
    size_t         offset       = 0;        // Offset within slab when is_suballoc == true
    uint32_t       mem_type_idx = 0;
    bool           is_suballoc  = false;

    bool valid() const { return buffer != VK_NULL_HANDLE && bda != 0; }
};

// Pipeline specialization constant entry.
struct VkSpecEntry {
    uint32_t id    = 0;
    uint32_t value = 0;
};

struct VkComputePipeline {
    VkPipeline       pipeline = VK_NULL_HANDLE;
    VkPipelineLayout layout   = VK_NULL_HANDLE;
    VkShaderModule   module   = VK_NULL_HANDLE;
    uint32_t         push_constant_bytes = 0;
    std::string      name;

    bool valid() const { return pipeline != VK_NULL_HANDLE; }
};

// Host-visible per-step control block at fixed BDA for pre-recorded DFlash2 command buffers.
// Matches GLSL DFlashCtrlBuf std430 layout (32 bytes).
struct alignas(32) DFlashControlBlock {
    uint32_t start_pos = 0;
    uint32_t kv_len    = 0;
    uint32_t min_pos   = 0;
    uint32_t max_pos   = 0;
    uint32_t n_draft   = 0;
    uint32_t pad[3]    = {};
};
static_assert(sizeof(DFlashControlBlock) == 32, "DFlashControlBlock must match 32-byte GLSL layout");

// Push-constant layouts for dflash_ops.comp and dflash_gqa_attn.comp with optional ctrl_addr (BDA = 0 disables).
struct DFlashOpsPushConstants {
    uint64_t a_addr    = 0;
    uint64_t b_addr    = 0;
    uint64_t c_addr    = 0;
    uint64_t d_addr    = 0;
    uint64_t e_addr    = 0;
    uint64_t ctrl_addr = 0; // optional DFlashControlBlock* BDA (0 = use push-constant p1 / n_draft)
    uint32_t mode      = 0;
    uint32_t p0        = 0;
    uint32_t p1        = 0;
    uint32_t p2        = 0;
    float    f0        = 0.0f;
    uint32_t _pad      = 0;
};
static_assert(sizeof(DFlashOpsPushConstants) == 72, "DFlashOpsPushConstants must match GLSL std430 PC");

struct DFlashAttnPushConstants {
    uint64_t q_addr      = 0;
    uint64_t k_blk_addr  = 0;
    uint64_t v_blk_addr  = 0;
    uint64_t k_ring_addr = 0;
    uint64_t v_ring_addr = 0;
    uint64_t out_addr    = 0;
    uint64_t ctrl_addr   = 0; // optional DFlashControlBlock* BDA (0 = use push-constant start_pos)
    uint32_t n_heads     = 0;
    uint32_t n_kv_heads  = 0;
    uint32_t start_pos   = 0;
    uint32_t block_size  = 0;
    uint32_t ring_len    = 0;
    uint32_t causal      = 1;
    float    scale       = 0.0f;
    uint32_t _pad        = 0;
};
static_assert(sizeof(DFlashAttnPushConstants) == 88, "DFlashAttnPushConstants must match GLSL std430 PC");

class VkRuntime;

// Sub-allocator over 2 MiB-aligned Vulkan mega-buffers.
// Uses zero-copy HOST_VISIBLE | DEVICE_LOCAL on large-ReBAR UMA GPUs (e.g. RDNA 3.5 RADV),
// and supports DEVICE_LOCAL-only slabs with staged transfer uploads/fills on non-ReBAR Windows UMA.
class VkMegaArena {
public:
    VkMegaArena() = default;
    ~VkMegaArena();

    VkMegaArena(const VkMegaArena&) = delete;
    VkMegaArena& operator=(const VkMegaArena&) = delete;
    VkMegaArena(VkMegaArena&& other) noexcept;
    VkMegaArena& operator=(VkMegaArena&& other) noexcept;

    void init(VkRuntime* rt,
              size_t default_slab_bytes = 1024ULL * 1024ULL * 1024ULL,
              bool host_cached = false,
              bool device_only = false);
    void destroy();

    bool is_device_only() const { return device_only_; }

    // Sub-allocate bytes with alignment (default 256 B, guaranteed >= 64 B for BDA + uvec4 loads).
    VkBufferRef alloc(size_t bytes, size_t align = 256);

    // Sub-allocate and copy from host memory (direct memcpy on UMA, staged vkCmdCopyBuffer when device_only).
    VkBufferRef alloc_copy(const void* src, size_t bytes, size_t align = 256);

    // Sub-allocate and zero-initialize (memset on UMA, vkCmdFillBuffer when device_only).
    VkBufferRef alloc_zeroed(size_t bytes, size_t align = 256);

    // Sub-allocate from a guaranteed HOST_VISIBLE slab (aliases alloc()/alloc_zeroed() when !is_device_only()).
    VkBufferRef alloc_host(size_t bytes, size_t align = 256);
    VkBufferRef alloc_host_zeroed(size_t bytes, size_t align = 256);

    size_t total_allocated_bytes() const { return total_allocated_; }
    size_t total_slab_bytes() const { return total_slab_bytes_; }
    size_t slab_count() const { return slabs_.size() + host_slabs_.size(); }

private:
    struct Slab {
        VkBufferRef ref;
        size_t      cursor = 0;
    };

    bool add_slab(size_t min_bytes);
    bool add_host_slab(size_t min_bytes);

    VkRuntime*        rt_                 = nullptr;
    size_t            default_slab_bytes_ = 1024ULL * 1024ULL * 1024ULL;
    bool              host_cached_        = false;
    bool              device_only_        = false;
    std::vector<Slab> slabs_;
    std::vector<Slab> host_slabs_;
    size_t            total_allocated_    = 0;
    size_t            total_slab_bytes_   = 0;
};

struct VkCapabilities {
    std::string device_name;
    uint32_t    api_version               = 0;
    uint32_t    subgroup_size             = 64;
    uint32_t    min_subgroup_size         = 32;
    uint32_t    max_subgroup_size         = 64;
    uint32_t    max_push_constant_size    = 128;
    uint64_t    max_storage_buf_range     = 0;
    uint64_t    max_memory_alloc_size     = 0;
    uint64_t    max_buffer_size           = 0;
    uint32_t    max_compute_shared_memory = 32768;
    float       timestamp_period_ns       = 0.0f;
    uint64_t    device_local_bytes        = 0;
    bool        is_unified_memory         = false;
    bool        has_large_rebar_uma       = false;
    bool        has_bda                   = false;
    bool        has_dp4a                  = false;
    bool        has_f16                   = false;
    bool        has_i8                    = false;
    bool        has_subgroup_size_ctrl    = false;
    bool        has_coop_matrix           = false;
    bool        has_coop_matrix_f16       = false;
    bool        has_coop_matrix_i8        = false;
    bool        has_timeline_semaphore       = false;
    bool        has_dedicated_transfer_queue = false;
    bool        has_host_cached_mem_type     = false;
    bool        has_ext_external_memory_host = false;
    bool        ext_host_coherent_verified   = false;
    bool        has_memory_budget            = false;
    uint64_t    min_imported_host_ptr_align  = 4096;
    uint32_t    ext_host_mem_type_idx        = UINT32_MAX;
    uint32_t    driver_id                    = 0;
    std::string driver_name;
    bool        is_layered_dozen          = false;
};

struct VkMemoryBudgetInfo {
    uint64_t heap_size_bytes     = 0;
    uint64_t budget_bytes        = 0;
    uint64_t usage_bytes         = 0;
    uint64_t tracked_alloc_bytes = 0;
    bool     from_ext            = false;

    uint64_t available_bytes() const noexcept {
        if (from_ext) {
            return (budget_bytes > usage_bytes) ? (budget_bytes - usage_bytes) : 0ULL;
        }
        return (heap_size_bytes > tracked_alloc_bytes) ? (heap_size_bytes - tracked_alloc_bytes) : 0ULL;
    }
};

// Reusable host-visible staging slot for asynchronous Tier 1 -> Tier 0 DMA transfers.
struct TransferStagingBuffer {
    VkBufferRef     buffer{};
    VkCommandBuffer cmd_buf    = VK_NULL_HANDLE;
    VkFence         fence      = VK_NULL_HANDLE;
    VkSemaphore     signal_sem = VK_NULL_HANDLE;
    bool            in_flight  = false;

    bool valid() const {
        return buffer.valid() && buffer.host_ptr != nullptr &&
               cmd_buf != VK_NULL_HANDLE && fence != VK_NULL_HANDLE;
    }
    void*  mapped_ptr() const { return buffer.host_ptr; }
    size_t capacity_bytes() const { return buffer.size; }
};

// Pure helpers for device filtering/ranking (unit-testable without a Vulkan ICD).
bool is_software_vulkan_device(uint32_t device_type, const char* device_name) noexcept;
bool is_layered_d3d12_device(uint32_t driver_id, const char* device_name, const char* driver_name = nullptr) noexcept;
bool allow_dozen_vulkan_env() noexcept;
int  select_vulkan_physical_device(const std::vector<bool>& is_software,
                                   const std::vector<bool>& is_dozen,
                                   int requested_ordinal,
                                   bool allow_dozen,
                                   std::string* err = nullptr);

// Bare-metal Vulkan 1.4/1.3 compute runtime targeting AMD Radeon 890M (gfx1150, RADV STRIX1).
class VkRuntime {
public:
    VkRuntime() = default;
    ~VkRuntime();

    VkRuntime(const VkRuntime&) = delete;
    VkRuntime& operator=(const VkRuntime&) = delete;

    // Initialize Vulkan instance, physical device, compute queue, command pool, and fences.
    bool init(int device_ordinal = 0, std::string* err = nullptr, bool allow_dozen_override = false);
    void destroy();

    const VkCapabilities& caps() const { return caps_; }
    VkInstance       instance() const { return instance_; }
    VkPhysicalDevice physical_device() const { return phys_dev_; }
    VkDevice         device() const { return device_; }
    VkQueue          compute_queue() const { return queue_; }
    uint32_t         compute_queue_family() const { return queue_family_; }
    VkQueue          transfer_queue() const { return transfer_queue_; }
    uint32_t         transfer_queue_family() const { return transfer_queue_family_; }
    bool             has_dedicated_transfer_queue() const { return has_dedicated_transfer_queue_; }
    VkCommandPool    command_pool() const { return cmd_pool_; }
    VkCommandPool    transfer_command_pool() const { return transfer_cmd_pool_; }
    VkPipelineCache  pipeline_cache() const { return pipe_cache_; }

    // Allocate a standalone GPU buffer (2 MiB aligned when size >= 2 MiB).
    // When device_only == true and !caps().has_large_rebar_uma, allocates in DEVICE_LOCAL-only
    // memory (host_ptr == nullptr); otherwise persistently maps HOST_VISIBLE | HOST_COHERENT memory.
    VkBufferRef alloc_buffer(size_t bytes, bool host_cached = false, bool device_only = false);
    void        free_buffer(VkBufferRef& ref);

    // Explicit Tier 1 (pinned host) and Tier 0 (device-local) buffer allocation helpers.
    VkBufferRef create_pinned_host_buffer(size_t bytes, bool host_cached = true);
    VkBufferRef create_device_buffer(size_t bytes);

    // Thread-safe asynchronous DMA staging ring helpers (Tier 1 -> Tier 0 on dedicated transfer queue when available).
    TransferStagingBuffer create_transfer_staging_buffer(size_t bytes,
                                                         bool host_cached = false,
                                                         bool with_semaphore = false);
    void destroy_transfer_staging_buffer(TransferStagingBuffer& slot);
    bool submit_async_copy(TransferStagingBuffer& slot,
                           const VkBufferRef& dst,
                           size_t bytes,
                           size_t src_offset = 0,
                           size_t dst_offset = 0,
                           uint64_t timeline_signal_value = 0);
    bool submit_async_copy_regions(TransferStagingBuffer& slot,
                                   const VkBufferRef& dst,
                                   const size_t* src_offsets,
                                   const size_t* dst_offsets,
                                   const size_t* sizes,
                                   uint32_t count,
                                   uint64_t timeline_signal_value = 0);
    bool poll_transfer_fence(TransferStagingBuffer& slot);
    bool wait_transfer_fence(TransferStagingBuffer& slot, uint64_t timeout_ns = UINT64_MAX);

    // Safe upper bound for a single buffer/slab allocation aligned down to 2 MiB.
    uint64_t max_buffer_alloc_bytes() const;

    // Query real-time DEVICE_LOCAL VRAM budget/usage via VK_EXT_memory_budget (fallback: heap - tracked).
    VkMemoryBudgetInfo query_device_local_memory_budget() const;
    uint64_t           device_local_allocated_bytes() const noexcept {
        return device_local_allocated_bytes_.load(std::memory_order_relaxed);
    }

    // Upload host bytes into a buffer (direct memcpy if host-mapped, chunked staging copy if device_only).
    bool upload_to_buffer(const VkBufferRef& dst, const void* src, size_t bytes, size_t dst_offset = 0);

    // Zero one or more buffers (memset if host-mapped, batched vkCmdFillBuffer if device_only).
    bool zero_buffer(const VkBufferRef& dst);
    bool zero_buffers(const VkBufferRef* refs, size_t count);

    // Release internal reusable upload staging buffer (e.g. after model load completes).
    void release_staging_buffer();

    // Load SPIR-V compute shader with push-constant-only BDA layout (zero descriptor sets!).
    // Set required_subgroup_size = 32 for RDNA 3.5 Wave32 kernels (0 = driver default).
    VkComputePipeline create_pipeline_from_file(const std::string& spv_path,
                                                uint32_t push_constant_bytes,
                                                uint32_t required_subgroup_size = 32,
                                                const std::vector<VkSpecEntry>& specs = {},
                                                std::string* err = nullptr);

    VkComputePipeline create_pipeline_from_spv(const uint32_t* spv_words,
                                               size_t word_count,
                                               const std::string& name,
                                               uint32_t push_constant_bytes,
                                               uint32_t required_subgroup_size = 32,
                                               const std::vector<VkSpecEntry>& specs = {},
                                               std::string* err = nullptr);

    void destroy_pipeline(VkComputePipeline& p);

    // Command buffer & sync management.
    VkCommandBuffer alloc_command_buffer();
    void            free_command_buffer(VkCommandBuffer cb);
    VkFence         create_fence(bool signaled = false);
    void            destroy_fence(VkFence fence);
    VkSemaphore     create_timeline_semaphore(uint64_t initial_value = 0);
    void            destroy_semaphore(VkSemaphore sem);
    VkQueryPool     create_timestamp_query_pool(uint32_t query_count);
    void            destroy_query_pool(VkQueryPool pool);
    void            cmd_reset_query_pool(VkCommandBuffer cb, VkQueryPool pool, uint32_t first, uint32_t count);
    void            cmd_write_timestamp(VkCommandBuffer cb, VkQueryPool pool, uint32_t query);
    bool            read_timestamp_queries_u64(VkQueryPool pool, uint32_t count, std::vector<uint64_t>& out);

    void begin_cmd(VkCommandBuffer cb, bool one_time_submit = true);
    void end_cmd(VkCommandBuffer cb);

    // Lightweight compute -> compute global memory barrier.
    void cmd_barrier_compute(VkCommandBuffer cb);
    // Compute + Transfer -> Compute + Transfer + Host read visibility barrier.
    void cmd_barrier_host_read(VkCommandBuffer cb);
    // Transfer write -> Compute read barrier (for host->GPU / indirect buffer updates).
    void cmd_barrier_transfer_to_compute(VkCommandBuffer cb);

    // Push constants + dispatch (BDA pipelines have zero descriptor sets!).
    void cmd_dispatch(VkCommandBuffer cb,
                      const VkComputePipeline& p,
                      const void* push_data,
                      uint32_t push_bytes,
                      uint32_t gx, uint32_t gy = 1, uint32_t gz = 1);

    // Indirect dispatch (for MoE token-grouped experts reading groupMeta[0] on GPU!).
    void cmd_dispatch_indirect(VkCommandBuffer cb,
                               const VkComputePipeline& p,
                               const void* push_data,
                               uint32_t push_bytes,
                               VkBuffer indirect_buf,
                               VkDeviceSize indirect_offset = 0);

    // Submit a recorded CB and wait synchronously on fence. Returns GPU execution time in ms.
    double submit_and_wait(VkCommandBuffer cb, VkFence fence = VK_NULL_HANDLE);

    // Asynchronous submit / wait for pipelined CPU+GPU overlap.
    void submit_async(VkCommandBuffer cb, VkFence fence);
    void wait_fence(VkFence fence, uint64_t timeout_ns = UINT64_MAX);
    void wait_idle();

    // Latch set on VK_ERROR_DEVICE_LOST so callers fail fast instead of serving corrupted/empty output.
    bool is_device_lost() const noexcept { return device_lost_.load(std::memory_order_acquire); }
    void mark_device_lost(const char* op, VkResult res) noexcept;

    // Active user-space fence spin-wait window in microseconds (0 = legacy vkWaitForFences).
    // Initialized in init() from STRIX_FENCE_SPIN_US (default: 1500 us).
    uint64_t fence_spin_us() const { return fence_spin_ns_ / 1000ULL; }
    void     set_fence_spin_us(uint64_t us);

    // Helper for memory type lookup (exposed for VkMegaArena).
    uint32_t find_memory_type(uint32_t type_filter, VkMemoryPropertyFlags required, VkMemoryPropertyFlags preferred, VkMemoryPropertyFlags avoid = 0) const;

private:
    bool ensure_transfer_resources(size_t min_staging_bytes);
    bool verify_ext_host_coherency();
    VkBufferRef alloc_imported_host_buffer(size_t alloc_sz);

    VkInstance                       instance_   = VK_NULL_HANDLE;
    VkPhysicalDevice                 phys_dev_   = VK_NULL_HANDLE;
    VkDevice                         device_     = VK_NULL_HANDLE;
    VkQueue                          queue_      = VK_NULL_HANDLE;
    uint32_t                         queue_family_ = 0;
    VkQueue                          transfer_queue_ = VK_NULL_HANDLE;
    uint32_t                         transfer_queue_family_ = 0;
    bool                             has_dedicated_transfer_queue_ = false;
    VkCommandPool                    cmd_pool_   = VK_NULL_HANDLE;
    VkCommandPool                    transfer_cmd_pool_ = VK_NULL_HANDLE;
    VkPipelineCache                  pipe_cache_ = VK_NULL_HANDLE;
    VkFence                          default_fence_ = VK_NULL_HANDLE;
    VkBufferRef                      staging_buf_{};
    VkCommandBuffer                  transfer_cb_    = VK_NULL_HANDLE;
    VkFence                          transfer_fence_ = VK_NULL_HANDLE;
    VkPhysicalDeviceMemoryProperties mem_props_{};
    VkCapabilities                   caps_{};
    PFN_vkGetBufferDeviceAddress     pfn_get_bda_          = nullptr;
    PFN_vkGetFenceStatus             pfn_get_fence_status_ = nullptr;
    uint64_t                         fence_spin_ns_        = 1500ULL * 1000ULL;
    std::atomic<bool>                device_lost_{false};
    std::atomic<uint64_t>            device_local_allocated_bytes_{0};
    mutable std::mutex               compute_queue_mutex_{};
    mutable std::mutex               transfer_mutex_{};
};

} // namespace strix
