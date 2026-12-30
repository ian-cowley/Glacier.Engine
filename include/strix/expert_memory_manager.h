#pragma once

#include "strix/horizon_kv.h"
#include "strix/vk_runtime.h"

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace strix {

// ============================================================================
// Expert Key & Residency State
// ============================================================================

struct ExpertKey {
    uint64_t raw = 0;

    static constexpr ExpertKey make(uint32_t layer_idx, uint32_t expert_idx) noexcept {
        return ExpertKey{(static_cast<uint64_t>(layer_idx) << 32) | static_cast<uint64_t>(expert_idx)};
    }

    constexpr uint32_t layer() const noexcept {
        return static_cast<uint32_t>(raw >> 32);
    }

    constexpr uint32_t expert() const noexcept {
        return static_cast<uint32_t>(raw & 0xFFFFFFFFu);
    }

    constexpr bool operator==(const ExpertKey& other) const noexcept { return raw == other.raw; }
    constexpr bool operator!=(const ExpertKey& other) const noexcept { return raw != other.raw; }
    constexpr bool operator<(const ExpertKey& other) const noexcept { return raw < other.raw; }
};

struct ExpertKeyHash {
    size_t operator()(const ExpertKey& k) const noexcept {
        // SplitMix64 finalizer for low-collision (layer, expert) hashing.
        uint64_t z = k.raw + 0x9e3779b97f4a7c15ULL;
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return static_cast<size_t>(z ^ (z >> 31));
    }
};

enum class ExpertResidencyTier : uint8_t {
    Tier2Disk       = 0,
    Tier1PinnedHost = 1,
    Tier0Device     = 2,
    InFlightDma     = 3,
};

// Frozen v1 mixed-bit quant tag carried in ExpertSliceSource::aux_tag & Tier0Slot::aux_tag.
enum class ExpertSlabQuantTag : uint64_t {
    NativeGguf  = 0ULL, // Hot experts in native GGUF quantization (e.g. Q4_K_M / Q5_0 / Q8_0)
    Strixe2Htq2 = 1ULL, // Cold experts packed as STRIXE2 SoA HTQ2 (2.25 bpw BlockHtq2_64 + WHT-64)
    Strixe2Htq1 = 2ULL, // Ultra-cold experts packed as STRIXE2 SoA HTQ1 (1.25 bpw)
};

// ============================================================================
// .gmoe.profile Binary Contract (GPRF v1 — matches ExpertRoutingProfile.cs)
// ============================================================================

inline constexpr uint32_t kGmoeProfileMagic      = 0x46525047u; // "GPRF" little-endian
inline constexpr uint32_t kGmoeProfileVersion    = 1u;
inline constexpr size_t   kGmoeProfileHeaderSize = 32u;

// Strata Q4US v1 usage profile binary contract (24-byte header + N * float32 scores).
inline constexpr uint32_t kQ4usProfileMagic      = 0x53553451u; // "Q4US" little-endian
inline constexpr uint32_t kQ4usProfileVersion    = 1u;
inline constexpr size_t   kQ4usProfileHeaderSize = 24u;

// Windows discrete WDDM safety floor (matches Strata --vram-reserve 1536).
inline constexpr uint64_t kDefaultWindowsWddmReserveBytes = 1536ULL * 1024ULL * 1024ULL;
inline constexpr uint64_t kDefaultDiscreteReserveBytes    = 512ULL * 1024ULL * 1024ULL;
inline constexpr double   kProfileSeedCapFraction         = 0.85;

// Resolve effective async prefetch setting:
//   explicit_pref >= 0 honors explicit CLI/API choice (0 = off, 1 = on);
//   explicit_pref < 0 defaults to ON on large-ReBAR UMA GPUs and OFF on discrete non-UMA GPUs
//   (avoids Windows NVIDIA Vulkan async DMA fence stalls).
inline uint32_t resolve_async_prefetch_default(int32_t explicit_pref, bool has_large_rebar_uma) noexcept {
    if (explicit_pref >= 0) {
        return (explicit_pref != 0) ? 1u : 0u;
    }
    return has_large_rebar_uma ? 1u : 0u;
}

struct GmoeProfileEntry {
    uint32_t layer_idx         = 0;
    uint32_t expert_idx        = 0;
    double   score             = 0.0;
    int64_t  total_activations = 0;
};

struct GmoeProfile {
    int32_t              num_layers   = 0;
    int32_t              num_experts  = 0;
    double               decay_factor = 0.995;
    int64_t              step_count   = 0;
    std::vector<double>  scores;
    std::vector<int64_t> total_activations;

    bool valid() const noexcept {
        return num_layers > 0 && num_experts > 0 &&
               scores.size() == static_cast<size_t>(num_layers) * static_cast<size_t>(num_experts) &&
               total_activations.size() == scores.size();
    }

    // Returns top entries ordered by descending score, descending total_activations, ascending flat index.
    std::vector<GmoeProfileEntry> top_pairs(size_t max_count, bool include_zero_scores = false) const;
};

// Fail-safe GPRF v1 / Q4US v1 loader: rejects truncated files, bad magic/version, non-positive dims,
// overflow, or non-finite/negative scores without throwing/crashing.
bool load_gmoe_profile(const std::string& path, GmoeProfile& out_profile, std::string* err = nullptr);
// Returns true iff the file starts with Strata Q4US magic (so auto-save never overwrites a Q4US file).
bool is_q4us_profile_file(const std::string& path) noexcept;
// Atomic GPRF v1 writer (writes path + ".tmp" then renames into place).
bool save_gmoe_profile(const std::string& path, const GmoeProfile& profile, std::string* err = nullptr);

// ============================================================================
// Injected CPU Fallback Delegate (zero link dependency on strix_avx512)
// ============================================================================

struct MoeCpuFallbackRequest {
    uint32_t              layer_idx      = 0;
    uint32_t              batch          = 0;
    uint32_t              top_k          = 0;
    const uint32_t*       expert_ids     = nullptr;
    const uint32_t*       miss_indices   = nullptr;
    uint32_t              miss_count     = 0;
    const uint8_t* const* expert_slices  = nullptr; // Optional host slice pointers [miss_count]
    const size_t*         slice_bytes    = nullptr; // Optional byte sizes [miss_count]
    const float*          x_in           = nullptr;
    const float*          expert_weights = nullptr;
    float*                y_out          = nullptr;
    void*                 user_ctx       = nullptr;
};

using MoeCpuFallbackFn = std::function<void(const MoeCpuFallbackRequest&)>;

// ============================================================================
// Expert Source Descriptor & Memory Budget Configuration
// ============================================================================

struct ExpertSlicePart {
    const uint8_t* host_ptr   = nullptr; // Host pointer to this sub-tensor slice
    size_t         byte_size  = 0;       // Byte length of this sub-tensor slice
    size_t         dst_offset = 0;       // 256B-aligned destination offset within Tier 0 slab
};

struct ExpertSliceSource {
    const uint8_t*  host_ptr     = nullptr; // Non-null if single-slice host-resident/mmap'd
    int32_t         shard_id     = -1;      // Registered Tier 2 shard ID if disk-backed
    uint64_t        abs_offset   = 0;       // Byte offset inside shard file (need not be 4K-aligned)
    size_t          byte_size    = 0;       // Exact byte size (single-slice or total packed slab span)
    uint64_t        aux_tag      = 0;       // Optional caller metadata (e.g. HTQ1 vs HTQ2 flag)
    bool            is_file_mmap = false;   // True ONLY for read-only file-backed mmap (safe for MADV_DONTNEED)
    bool            is_horizon_cold = false;// True when backed by HorizonNvmePagePool(kColdDomainMoeExpert)
    uint32_t        part_count   = 0;       // 0 = single-slice; 1..3 = packed multi-part [gate|up|down] slab
    ExpertSlicePart parts[3]{};

    bool valid() const noexcept {
        if (part_count > 0u) {
            if (part_count > 3u || byte_size == 0) return false;
            for (uint32_t i = 0; i < part_count; ++i) {
                if (parts[i].host_ptr == nullptr || parts[i].byte_size == 0) return false;
                if (parts[i].dst_offset > byte_size || parts[i].byte_size > byte_size - parts[i].dst_offset) return false;
            }
            return true;
        }
        return byte_size > 0 && (host_ptr != nullptr || shard_id >= 0 || is_horizon_cold);
    }
};

struct ExpertSizeClassSpec {
    size_t   slot_size_bytes = 0;  // Aligned up to 256B; holds experts with byte_size <= slot_size_bytes
    uint32_t max_experts     = 0;  // Total experts belonging to this class (caps slots & weights proportional budget split)
    uint64_t budget_bytes    = 0;  // Optional explicit Tier 0 byte budget (0 = auto-share remaining tier0_budget_bytes)
};

struct ExpertSizeClassInfo {
    size_t   slot_size_bytes = 0;
    uint32_t slot_begin      = 0;
    uint32_t slot_end        = 0;
    uint32_t resident_count  = 0;

    uint32_t capacity() const noexcept {
        return (slot_end >= slot_begin) ? (slot_end - slot_begin) : 0u;
    }
};

struct ExpertMemoryConfig {
    uint32_t         arena_budget_mb              = 0;     // 0 = env STRIX_ARENA_BUDGET_MB or auto (avail_ram - 4096 MiB)
    uint32_t         vram_expert_budget_mb        = 0;     // 0 = auto; >0 = explicit Tier 0 budget in MiB
    uint32_t         enable_async_prefetch        = 1;     // 1 = async DMA staging ring; 0 = synchronous
    std::string      gmoe_profile_path;                    // Optional .gmoe.profile hot-expert seed file
    int32_t          moe_cpu_layers               = 0;     // Tail layers forced to CPU/Tier 1 (compatibility override)
    int32_t          total_layers                 = 0;     // Total trunk MoE layers
    int32_t          experts_per_layer            = 0;     // Routed experts per layer
    size_t           slot_size_bytes              = 0;     // Max expert bytes across routed experts (aligned up to 256B)
    std::vector<ExpertSizeClassSpec> size_classes;         // Optional multi-size-class Tier 0 pools (empty = legacy single uniform pool)
    std::function<size_t(uint32_t layer, uint32_t expert)> expert_size_lookup; // Optional per-(layer,expert) byte size for pre-seeding
    bool             is_unified_memory            = false; // True on APUs / Apple Silicon UMA
    bool             uma_shared_alias             = false; // Alias Tier 0 and Tier 1 on large-ReBAR UMA / Metal shared
    uint64_t         trunk_resident_bytes         = 0;     // Trunk non-expert resident DRAM footprint (for UMA cap)
    uint64_t         kv_cache_bytes               = 0;     // KV + state DRAM footprint (for UMA cap)
    uint64_t         discrete_vram_reserve_bytes  = 0;     // 0 = OS default (1536 MiB on Win32 WDDM, 512 MiB POSIX); >0 = explicit floor
    uint64_t         avail_ram_override_bytes     = 0;     // 0 = query OS; >0 = deterministic override for testing
    uint32_t         staging_ring_size            = 3;     // Double/multi-buffered DMA staging slots (clamped 2..4)
    uint32_t         max_experts_per_staging      = 16;    // Staging slot capacity in expert slots
    uint32_t         bounce_cache_slots           = 16;    // Bounded LRU of 4 KiB-aligned Tier 2 bounce buffers
    double           lfu_decay_tau                = 64.0;  // Half-life tau (in steps) for LFU+LRU eviction score
    double           shallow_retention_bias       = 0.0;   // Fate shallow-layer retention bonus (0.0 = uniform, e.g. 0.35 favors shallow layers)
    bool             allow_host_tier0_fallback    = true;  // Allow host-backed Tier 0 pool when vk == nullptr (tests/CPU)
    bool             release_host_pages_on_upload = true;  // Release strictly-interior file-mmap host pages (Linux MADV_DONTNEED)
    uint32_t         admission_min_hits           = 1;     // 1 = promote on first miss; 2+ = Strata N-hit filter once pool is full
    MoeCpuFallbackFn cpu_fallback;                         // Injected CPU fallback delegate

    // Pillar 2.20: Optional HorizonNvmePagePool (kColdDomainMoeExpert) cold-NVMe MoE slab backing
    bool                        enable_horizon_cold_moe = false; // True to create internal HorizonNvmePagePool for cold MoE slabs
    std::string                 horizon_cold_dir;                // Directory for spilled cold slabs & NVMe throughput probe
    uint64_t                    horizon_ram_cache_bytes = horizon::kDefaultRamCacheBytes; // Pinned/aligned Host RAM LRU cache budget
    bool                        horizon_use_direct_io   = true;  // 4K-aligned Direct/Async I/O (NO_BUFFERING / O_DIRECT / F_NOCACHE)
    bool                        horizon_pin_ram_cache   = false; // Best-effort VirtualLock / mlock on RAM LRU entries
    bool                        horizon_auto_gate       = true;  // Auto-disable cold NVMe streaming on slow SATA/HDD
    horizon::StorageProbeConfig horizon_probe_cfg{};             // Optional probe thresholds / deterministic test overrides
};

struct ColdMoePoolStats {
    uint64_t cold_moe_hits             = 0;
    uint64_t cold_moe_misses           = 0;
    double   cold_moe_nvme_mb_s        = 0.0;
    bool     auto_gate_enabled         = false;
    uint64_t cold_moe_bytes_read       = 0;
    uint64_t cold_moe_evictions        = 0;
    uint64_t cold_moe_prefetch_batches = 0;
};

struct ExpertMemoryBudgets {
    uint64_t avail_ram_bytes          = 0;
    uint64_t os_headroom_bytes        = 0;
    uint64_t ram_ceiling_bytes        = 0;
    uint64_t tier0_budget_bytes       = 0;
    uint64_t tier1_budget_bytes       = 0;
    uint64_t uma_combined_cap_bytes   = 0;
    uint32_t effective_arena_mb       = 0;
    uint32_t tier0_slots              = 0;
    uint32_t tier1_slots              = 0;
    bool     uma_alias_active         = false;
};

struct ExpertMemoryTelemetry {
    uint64_t tier0_hits             = 0;
    uint64_t tier0_misses           = 0;
    uint64_t tier1_hits             = 0;
    uint64_t tier2_reads            = 0;
    uint64_t cpu_split_events       = 0;
    uint64_t evictions              = 0;
    uint64_t dma_promotions         = 0;
    uint64_t profile_seeded         = 0;
    uint64_t host_bytes_released    = 0;
    uint64_t fate_prefetches_issued  = 0;
    uint64_t fate_prefetch_hits      = 0;
    uint64_t fate_router_evals       = 0;
    uint64_t fate_router_hits        = 0;
    uint64_t mixed_bit_htq2_slabs    = 0; // Live gauge of Tier 0 slabs holding STRIXE2 HTQ2/HTQ1 cold experts
    uint64_t strixe2_cold_registered = 0; // Total STRIXE2 cold-expert slices registered across all layers
    uint64_t cold_moe_hits           = 0; // HorizonNvmePagePool(kColdDomainMoeExpert) Host RAM LRU hits
    uint64_t cold_moe_misses         = 0; // HorizonNvmePagePool(kColdDomainMoeExpert) cold NVMe misses
    double   cold_moe_nvme_mb_s      = 0.0; // Measured cold MoE NVMe read throughput (MB/s)
    bool     auto_gate_enabled       = false; // True when HorizonNvmePagePool passed storage throughput auto-gate

    double hit_rate() const noexcept {
        const uint64_t total = tier0_hits + tier0_misses;
        return (total > 0ULL) ? (static_cast<double>(tier0_hits) / static_cast<double>(total)) : 0.0;
    }

    double fate_recall() const noexcept {
        return (fate_router_evals > 0ULL)
            ? (static_cast<double>(fate_router_hits) / static_cast<double>(fate_router_evals))
            : 0.0;
    }
};

// Queries OS physical available RAM (GlobalMemoryStatusEx on Windows, sysctl/sysconf on POSIX).
uint64_t query_os_available_ram_bytes() noexcept;

// Releases strictly interior whole OS pages of a read-only file-backed mmap region via
// madvise(MADV_DONTNEED) on Linux so RSS drops immediately after VRAM slab upload.
// Strictly refuses non-mmap pointers (never zeroes anonymous heap buffers) and never
// touches partial boundary pages shared with adjacent tensors. Returns advised bytes.
size_t release_mmap_interior_pages(const void* ptr, size_t byte_size, bool is_file_mmap) noexcept;

// Computes Tier 0 / Tier 1 budgets enforcing the 4096 MiB OS headroom floor and single UMA combined cap.
ExpertMemoryBudgets compute_expert_memory_budgets(const ExpertMemoryConfig& cfg,
                                                  bool has_large_rebar_uma = false,
                                                  uint64_t device_local_bytes = 0) noexcept;

// ============================================================================
// Unified 3-Tier ExpertMemoryManager
// ============================================================================

class ExpertMemoryManager {
public:
    static constexpr uint64_t kOsHeadroomFloorBytes = 4096ULL * 1024ULL * 1024ULL; // 4096 MiB
    static constexpr size_t   kSlotAlignmentBytes   = 256ULL;
    static constexpr size_t   kSectorAlignBytes     = 4096ULL;

    ExpertMemoryManager() = default;
    ~ExpertMemoryManager();

    ExpertMemoryManager(const ExpertMemoryManager&) = delete;
    ExpertMemoryManager& operator=(const ExpertMemoryManager&) = delete;

    // Initialize Tier 0/1/2 pools, optional Vulkan staging ring, and optional .gmoe.profile seeding.
    // vk may be nullptr for CPU-only / unit-test operation or STRIX_HAS_VULKAN == 0.
    bool init(const ExpertMemoryConfig& cfg, VkRuntime* vk = nullptr, std::string* err = nullptr);
    void shutdown();

    bool is_initialized() const noexcept { return initialized_; }
    const ExpertMemoryConfig& config() const noexcept { return cfg_; }
    const ExpertMemoryBudgets& budgets() const noexcept { return budgets_; }
    size_t slot_size_bytes() const noexcept { return slot_size_bytes_; }
    uint32_t tier0_capacity() const noexcept { return budgets_.tier0_slots; }
    uint32_t tier1_capacity() const noexcept { return budgets_.tier1_slots; }
    uint32_t tier0_resident_count() const;
    uint32_t tier1_resident_count() const;
    uint16_t size_class_count() const noexcept;
    ExpertSizeClassInfo size_class_info(uint16_t class_idx) const;

    // Register an isolated read-only Tier 2 shard file (FILE_FLAG_OVERLAPPED|NO_BUFFERING on Win32,
    // F_NOCACHE/pread on POSIX). Returns shard_id >= 0 on success, -1 on failure.
    int32_t register_shard_file(const std::string& path, std::string* err = nullptr);

    // Register an expert source (host pointer or Tier 2 shard slice).
    // Automatically uploads if this key was pre-seeded into Tier 0 from .gmoe.profile.
    bool register_expert_slice(ExpertKey key, const ExpertSliceSource& src, std::string* err = nullptr);

    // Register all cold experts from a STRIXE2 (v2 SoA HTQ2, 2.25 bpw) layer sidecar file as
    // Tier 2 slices tagged with ExpertSlabQuantTag::Strixe2Htq2. Supports optional inline
    // expert_id_map (kStrixeFlagHasExpertIdMap) and FlatQuant absorption flag.
    bool register_strixe2_cold_layer(const std::string& strixe2_path,
                                     uint32_t layer_override = UINT32_MAX,
                                     uint32_t* out_registered_count = nullptr,
                                     bool* out_flatquant_absorbed = nullptr,
                                     std::string* err = nullptr);

    // Register an expert slice and optionally pre-populate Tier 0 immediately (e.g. prewarm).
    bool prewarm_expert(ExpertKey key, const void* host_ptr, size_t byte_size, std::string* err = nullptr);

    // Issue asynchronous Tier 1/2 -> Tier 0 DMA prefetch for a layer's predicted expert IDs.
    // Non-blocking with respect to GPU compute; safe to call concurrently from router/prefetch stage.
    void prefetch_experts(uint32_t layer, const uint32_t* expert_ids, uint32_t k);

    // Thrash-proof Fate cross-layer speculative prefetch:
    // - Fills free Tier 0 slabs immediately via async DMA (or direct upload).
    // - Once Tier 0 is full, respects admission_min_hits and W-TinyLFU + shallow-favoring victim scores
    //   so mispredicted cross-layer guesses never evict hotter resident slabs.
    // - Returns number of newly scheduled speculative prefetches.
    uint32_t prefetch_experts_speculative(uint32_t layer,
                                          const uint32_t* expert_ids,
                                          uint32_t k,
                                          bool respect_admission = true);

    void record_fate_prediction_accuracy(uint32_t matched_count, uint32_t actual_count) noexcept;
    void record_fate_prefetch_hit(uint32_t count = 1u) noexcept;
    // Update live EMA expert activation profile (called on dynamic-slab layers where prefetch_experts is skipped).
    void record_profile_activations(uint32_t layer, const uint32_t* expert_ids, uint32_t k);
    int64_t profile_step_count() const noexcept;

    // Wait only for InFlightDma experts belonging to `layer`, pin all Tier 0 hits (`pin_count++`),
    // and report hit slot indices (`out_resolved_slots[i]`, or UINT32_MAX on miss) plus `out_miss_indices`.
    // Optional `out_slot_bdas` receives the 64-bit GPU BDA for each hit (0 on miss).
    void wait_and_resolve(uint32_t layer,
                          const uint32_t* expert_ids,
                          uint32_t k,
                          uint32_t* out_resolved_slots,
                          uint32_t* out_miss_indices,
                          uint32_t* out_miss_count,
                          uint64_t* out_slot_bdas = nullptr);

    // Synchronously promote an expert into Tier 0 if a slot can be allocated/evicted.
    // Returns assigned Tier 0 slot index, or UINT32_MAX if pool is exhausted/all pinned.
    uint32_t promote_to_tier0(ExpertKey key, uint64_t* out_bda = nullptr);

    // Strata N-hit admission filter + synchronous Tier 0 promotion:
    // - During cold fill (resident < capacity) or when admission_min_hits <= 1, promotes immediately.
    // - Once full, increments a recency-decayed miss counter for `key` and promotes only when
    //   decayed count >= admission_min_hits (preventing one-off rare tokens from thrashing hot slabs).
    // - When `pin_on_success` is true, increments pin_count on the returned Tier 0 slot.
    uint32_t admit_and_promote_to_tier0(ExpertKey key, uint64_t* out_bda = nullptr, bool pin_on_success = false);

    // Release active-layer pins acquired during `wait_and_resolve`.
    void release_pins(uint32_t layer, const uint32_t* expert_ids, uint32_t k);

    // Materialize an expert's raw bytes into `out_ptr` (at least `byte_size` bytes), reading from
    // Tier 0 (if host-mapped), Tier 1 pinned host arena, registered host pointer, or Tier 2 aligned bounce read.
    // Also promotes into Tier 1 pinned arena when Tier 1 capacity permits.
    bool read_expert_bytes(ExpertKey key, void* out_ptr, size_t max_bytes, size_t* out_bytes = nullptr);

    // Return a direct host pointer if cached in Tier 1 (or UMA Tier 0 / host source), else copy into `scratch`.
    const uint8_t* acquire_host_slice(ExpertKey key, std::vector<uint8_t>& scratch, size_t* out_bytes = nullptr);

    // Zero-copy Host-Pinned PCIe GPU BDA fallback for Tier 0 cold misses (e.g. STRIXE2 HTQ2):
    // Materializes `key` into the Vulkan pinned host Tier-1 arena (HOST_VISIBLE|COHERENT with GPU BDA)
    // and returns its 64-bit GPU BDA (0 if Tier 1 Vulkan BDA arena is unavailable).
    uint64_t acquire_tier1_gpu_bda(ExpertKey key);

    // Zero-CPU-sync GPU-Direct Dual-Precision BDA Table builder:
    // Fills all remaining Tier 0 VRAM slots, preloads every remaining non-Tier-0 expert into pinned
    // Tier 1 Vulkan BDA slabs, and writes (base_bda | is_htq2) for all n_layers * n_experts experts.
    // Returns true iff 100% of experts have valid non-zero GPU BDAs (strictly fail-closed).
    bool build_gpu_direct_bda_table(uint32_t n_layers, uint32_t n_experts,
                                    std::vector<uint64_t>& out_table,
                                    uint32_t* out_tier0_count = nullptr,
                                    uint32_t* out_tier1_count = nullptr);

    // Between-request zero-sync GPU-Direct Tier-0/Tier-1 hot-swap (strictly HTQ2 cold class-0 experts,
    // preserving top-10% native Q4/5/6K hot experts untouched and zero per-layer syncs!).
    // Reads & resets `hit_counts_host[n_layers * n_experts]`, updates EMA heat scores, swaps up to
    // `max_swaps` hottest Tier-1 cold experts into coldest Tier-0 cold slots, and updates `bda_table_host` in-place.
    uint32_t hotswap_gpu_direct_experts(uint32_t n_layers, uint32_t n_experts,
                                        uint32_t* hit_counts_host,
                                        uint64_t* bda_table_host,
                                        uint32_t max_swaps = 48u);

    // Low-level 4 KiB sector-aligned enclosing-span bounce read from a registered Tier 2 shard.
    bool read_shard_aligned(int32_t shard_id, uint64_t abs_offset, size_t byte_size, void* dst, std::string* err = nullptr);

    // Dynamic >60% miss CPU-split predicate (mirrors TieredMoEMissSplitter.cs).
    static constexpr bool should_cpu_split(uint32_t miss_count, uint32_t total_k) noexcept {
        return total_k > 0u && (static_cast<uint64_t>(miss_count) * 10ULL > static_cast<uint64_t>(total_k) * 6ULL);
    }

    // Compatibility override: tail `moe_cpu_layers` forced to CPU / Tier 1.
    bool is_layer_forced_cpu(uint32_t layer) const noexcept;

    // Invoke injected CPU fallback delegate (and record telemetry counter).
    bool invoke_cpu_fallback(const MoeCpuFallbackRequest& req);
    void record_cpu_split() noexcept;

    // Query residency tier / quant tag / BDA / telemetry snapshot.
    ExpertResidencyTier query_tier(ExpertKey key) const;
    uint64_t get_expert_aux_tag(ExpertKey key) const;
    uint64_t slot_aux_tag(uint32_t slot_idx) const noexcept;
    uint64_t slot_bda(uint32_t slot_idx) const noexcept;
    void*    slot_host_ptr(uint32_t slot_idx) const noexcept;
    ExpertMemoryTelemetry telemetry() const noexcept;
    void reset_telemetry() noexcept;
    bool save_profile(const std::string& path, std::string* err = nullptr) const;

    // Pillar 2.20: HorizonNvmePagePool(kColdDomainMoeExpert) cold-NVMe MoE slab backing & lookahead prefetch.
    void attach_horizon_pool(horizon::HorizonNvmePagePool* external_pool,
                             const horizon::StorageProbeResult* probe_result = nullptr);
    horizon::HorizonNvmePagePool* horizon_pool() const noexcept;
    bool horizon_cold_moe_active() const noexcept;
    horizon::StorageProbeResult probe_horizon_storage(const std::string& dir,
                                                      const horizon::StorageProbeConfig& probe_cfg = {});
    bool spill_cold_expert_slab(ExpertKey key,
                                const void* data,
                                size_t byte_size,
                                uint64_t aux_tag = 0ULL,
                                std::string* err = nullptr);
    bool prefetch_cold_experts_lookahead(uint32_t next_layer, const uint32_t* expert_ids, uint32_t k);
    size_t wait_cold_experts_lookahead(uint32_t layer);
    void clear_horizon_ram_cache();
    ColdMoePoolStats cold_moe_stats() const noexcept;

private:
    struct Tier0Slot {
        ExpertKey           key{};
        ExpertResidencyTier tier                = ExpertResidencyTier::Tier2Disk;
        uint32_t            pin_count           = 0;
        uint32_t            inflight_ring_idx   = UINT32_MAX;
        uint64_t            inflight_seq        = 0;
        uint32_t            slab_idx            = 0;
        size_t              offset_in_slab      = 0;
        size_t              slot_capacity_bytes = 0;
        uint16_t            size_class          = 0;
        uint64_t            bda                 = 0;
        void*               host_ptr            = nullptr;
        uint64_t            aux_tag             = 0;
        double              freq                = 0.0;
        uint64_t            last_step           = 0;
        bool                occupied            = false;
        bool                seeded_pending_load = false;
    };

    struct Tier0SizeClass {
        size_t   slot_size_bytes = 0;
        uint32_t slot_begin      = 0;
        uint32_t slot_end        = 0;
        uint32_t resident_count  = 0;

        uint32_t capacity() const noexcept {
            return (slot_end >= slot_begin) ? (slot_end - slot_begin) : 0u;
        }
    };

    struct Tier1Entry {
        ExpertKey key{};
        size_t    offset_bytes = 0;
        size_t    byte_size    = 0;
        uint8_t*  host_ptr     = nullptr;
        uint64_t  bda          = 0;
        uint64_t  last_step    = 0;
        double    freq         = 0.0;
        bool      occupied     = false;
    };

    enum class StagingState : uint8_t {
        Free      = 0,
        Preparing = 1,
        Submitted = 2,
    };

    struct StagingRingSlot {
        TransferStagingBuffer                      xfer{};
        StagingState                               state            = StagingState::Free;
        uint64_t                                   submission_seq   = 0;
        uint64_t                                   timeline_val     = 0;
        uint32_t                                   waiters          = 0;
        bool                                       wait_in_progress = false;
        std::vector<std::pair<uint32_t, uint32_t>> pending_slots; // (layer, tier0_slot)
    };

    struct ShardHandle {
        std::string path;
        uint64_t    file_size = 0;
#ifdef _WIN32
        void*       win_handle = nullptr; // HANDLE
        bool        no_buffering = false;
#else
        int         fd = -1;
#endif
        ~ShardHandle();
    };

    struct BounceBuffer {
        uint8_t* ptr         = nullptr;
        size_t   capacity    = 0;
        int32_t  shard_id    = -1;
        uint64_t aligned_off = 0;
        size_t   aligned_len = 0;
        size_t   valid_bytes = 0;
        uint64_t lru_stamp   = 0;
        bool     in_use      = false;
    };

    struct AlignedDeleter {
        void operator()(uint8_t* p) const noexcept;
    };

    uint16_t find_size_class_for_bytes_locked(size_t byte_size) const noexcept;
    uint16_t size_class_for_key_locked(ExpertKey key, size_t hint_bytes = 0) const noexcept;
    uint32_t class_resident_count_locked(uint16_t size_class) const noexcept;
    bool     is_class_full_locked(uint16_t size_class) const noexcept;
    void     release_tier0_slot_locked(uint32_t slot_idx) noexcept;
    uint32_t select_tier0_victim_locked(uint16_t size_class) const noexcept;
    uint32_t allocate_or_evict_tier0_locked(ExpertKey key, double init_freq, uint16_t size_class, bool* out_was_eviction = nullptr);
    double   compute_eviction_score(const Tier0Slot& slot) const noexcept;
    bool     load_source_bytes_unlocked(ExpertKey key, const ExpertSliceSource& src, void* dst, size_t max_bytes, size_t* out_bytes);
    bool     load_source_bytes_unlocked(const ExpertSliceSource& src, void* dst, size_t max_bytes, size_t* out_bytes);
    void     register_horizon_cold_slice_unlocked(ExpertKey key, const std::string& path, uint64_t abs_offset, size_t byte_size, uint64_t file_size);
    bool     read_horizon_cold_bytes_unlocked(ExpertKey key, void* dst, size_t max_bytes, size_t* out_bytes);
    bool     upload_tier0_slot_sync(Tier0Slot& slot, const void* src_bytes, size_t bytes);
    bool     upload_tier0_source_sync(Tier0Slot& slot, const ExpertSliceSource& src, const void* materialized_bytes, size_t bytes);
    void     maybe_release_source_host_pages(const ExpertSliceSource& src) noexcept;
    void     retire_completed_staging_locked();
    void     refresh_mixed_bit_slab_gauge_locked() noexcept;
    bool     wait_staging_slot_locked(uint32_t ring_idx, std::unique_lock<std::mutex>& lk);
    uint8_t* ensure_tier1_cached_locked(ExpertKey key, const ExpertSliceSource& src, size_t* out_bytes);

    ExpertMemoryConfig cfg_{};
    ExpertMemoryBudgets budgets_{};
    VkRuntime* vk_ = nullptr;
    size_t slot_size_bytes_ = 0;
    bool initialized_ = false;

    mutable std::mutex mu_;
    uint64_t current_step_ = 1;

    // Tier 0 storage & slot map
    std::vector<VkBufferRef> tier0_slabs_;
    std::vector<std::unique_ptr<uint8_t, AlignedDeleter>> tier0_host_slabs_;
    std::vector<Tier0SizeClass> tier0_classes_;
    std::vector<Tier0Slot> tier0_slots_;
    std::unordered_map<ExpertKey, uint32_t, ExpertKeyHash> key_to_tier0_;

    // Decaying miss frequency tracker for Strata N-hit admission filter once Tier 0 is full
    struct MissEntry {
        double   count     = 0.0;
        uint64_t last_step = 0;
    };
    std::unordered_map<ExpertKey, MissEntry, ExpertKeyHash> miss_tracker_;

    // Tier 1 pinned host arena (multi-slab Vulkan pinned BDA or aligned host fallback)
    std::vector<VkBufferRef> tier1_vk_slabs_;
    std::unique_ptr<uint8_t, AlignedDeleter> tier1_host_arena_;
    uint8_t* tier1_base_ptr_ = nullptr;
    size_t tier1_slot_size_bytes_ = 0;
    uint32_t tier1_free_cursor_ = 0;
    uint32_t tier1_evict_cursor_ = 0;
    std::vector<Tier1Entry> tier1_slots_;
    std::unordered_map<ExpertKey, uint32_t, ExpertKeyHash> key_to_tier1_;
    std::vector<float> direct_ema_hits_;

    // Async DMA staging ring
    std::vector<StagingRingSlot> staging_ring_;
    std::condition_variable staging_cv_;
    uint64_t next_submission_seq_ = 1;
    std::atomic<uint64_t> next_timeline_val_{1};
    mutable std::mutex vk_transfer_mu_;

    // Registered expert sources
    std::unordered_map<ExpertKey, ExpertSliceSource, ExpertKeyHash> sources_;

    // Tier 2 isolated shard file descriptors + bounded 4 KiB bounce buffer LRU
    mutable std::mutex shard_mu_;
    std::vector<std::shared_ptr<ShardHandle>> shards_;
    std::mutex bounce_mu_;
    std::vector<BounceBuffer> bounce_pool_;
    uint64_t bounce_lru_clock_ = 1;

    // Pillar 2.20: Optional HorizonNvmePagePool (kColdDomainMoeExpert) cold-NVMe MoE backing
    struct HorizonColdSliceMeta {
        uint64_t head_pad    = 0ULL;
        size_t   exact_bytes = 0u;
    };
    mutable std::mutex horizon_mu_;
    std::unique_ptr<horizon::HorizonNvmePagePool> owned_horizon_pool_;
    horizon::HorizonNvmePagePool* horizon_pool_ = nullptr;
    std::unordered_map<ExpertKey, HorizonColdSliceMeta, ExpertKeyHash> horizon_cold_meta_;
    horizon::StorageProbeResult horizon_probe_result_{};
    std::atomic<uint64_t> horizon_disk_bytes_{0ULL};
    std::atomic<uint64_t> horizon_disk_ns_{0ULL};

    // Running .gmoe.profile EMA tracking (seeded on load, updated on prefetch_experts)
    double               profile_decay_ = 0.995;
    int64_t              profile_step_count_ = 0;
    std::vector<double>  profile_scores_;
    std::vector<int64_t> profile_activations_;

    // Telemetry
    struct AtomicTelemetry {
        std::atomic<uint64_t> tier0_hits{0};
        std::atomic<uint64_t> tier0_misses{0};
        std::atomic<uint64_t> tier1_hits{0};
        std::atomic<uint64_t> tier2_reads{0};
        std::atomic<uint64_t> cpu_split_events{0};
        std::atomic<uint64_t> evictions{0};
        std::atomic<uint64_t> dma_promotions{0};
        std::atomic<uint64_t> profile_seeded{0};
        std::atomic<uint64_t> host_bytes_released{0};
        std::atomic<uint64_t> fate_prefetches_issued{0};
        std::atomic<uint64_t> fate_prefetch_hits{0};
        std::atomic<uint64_t> fate_router_evals{0};
        std::atomic<uint64_t> fate_router_hits{0};
        std::atomic<uint64_t> mixed_bit_htq2_slabs{0};
        std::atomic<uint64_t> strixe2_cold_registered{0};
    } telemetry_{};
};

} // namespace strix
