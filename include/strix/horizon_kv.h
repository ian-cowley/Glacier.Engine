#pragma once

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <list>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace strix::horizon {

// ============================================================================
// Pillar 24: HorizonKV Sparse NVMe Paging on 3-Bit TurboQuant (GLCKV2 / GLCKVS1)
// Shared binary contract with Glacier.Inference (byte-for-byte LE parity).
// ============================================================================

inline constexpr char     kGlckv2Magic[8]           = {'G', 'L', 'C', 'K', 'V', '2', '\0', '\0'};
inline constexpr uint32_t kGlckv2Version            = 2u;
inline constexpr uint32_t kGlckv2HeaderBytes        = 128u;
inline constexpr uint32_t kGlckv2TrailerBytes       = 8u;
inline constexpr uint64_t kGlckv2AlignBytes         = 4096ull;

inline constexpr char     kGlckvs1Magic[8]          = {'G', 'L', 'C', 'K', 'V', 'S', '1', '\0'};
inline constexpr uint32_t kGlckvs1Version           = 1u;
inline constexpr uint32_t kGlckvs1HeaderBytes       = 128u;

inline constexpr uint32_t kHorizonBlockTokens       = 64u;
inline constexpr uint32_t kHorizonSuperblockBlocks  = 16u;
inline constexpr uint32_t kHorizonSuperblockTokens  = kHorizonBlockTokens * kHorizonSuperblockBlocks; // 1024
inline constexpr uint64_t kDefaultDiskQuotaBytes    = 20ull * 1024ull * 1024ull * 1024ull; // 20 GB
inline constexpr uint64_t kDefaultRamCacheBytes     = 128ull * 1024ull * 1024ull;          // 128 MB

// GLCKV2 Header Flags
inline constexpr uint32_t kGlckv2FlagK3BitPlane       = 1u << 0u; // 1 = 3-bit K bit-plane, 0 = 2+1 QJL K
inline constexpr uint32_t kGlckv2FlagHasPreRopeBounds = 1u << 1u; // payload contains FP16 K_min + K_max
inline constexpr uint32_t kGlckv2FlagWriteOnce        = 1u << 2u; // write-once immutable page

// Cold page pool domain IDs (shared between KV paging and Pillar 2.14 MoE expert streaming)
inline constexpr uint32_t kColdDomainKvPage    = 0u;
inline constexpr uint32_t kColdDomainMoeExpert = 1u;

// ----------------------------------------------------------------------------
// Shared 128-byte GLCKV2 Binary Header (exact wire layout, little-endian)
// ----------------------------------------------------------------------------
#pragma pack(push, 1)
struct Glckv2Header {
    char     magic[8];               // [0..7]   "GLCKV2\0\0"
    uint32_t version;                // [8..11]  2
    uint32_t header_bytes;           // [12..15] 128
    uint32_t flags;                  // [16..19] bit0: 3-bit K plane / 0=2+1 QJL, bit1: FP16 bounds, bit2: write-once
    uint32_t layer_index;            // [20..23] global attention layer index
    uint8_t  compat_hash[32];        // [24..55] SHA-256 model/arch/quant/ctx compatibility hash
    uint32_t block_index;            // [56..59] start_pos / 64
    uint32_t token_count;            // [60..63] 1..64
    uint32_t n_kv_heads;             // [64..67]
    uint32_t head_dim;               // [68..71] 64, 128, 256, or 512
    uint32_t slot_bytes;             // [72..75] 28, 52, 100, or 196
    uint32_t reserved0;              // [76..79] must be 0
    uint64_t k_payload_bytes;        // [80..87]
    uint64_t v_payload_bytes;        // [88..95]
    uint64_t bounds_bytes;           // [96..103] 0 or 2 * n_kv_heads * head_dim * 2
    uint64_t unpadded_content_bytes; // [104..111] 128 + k + v + bounds
    uint64_t aligned_file_bytes;     // [112..119] AlignUp(unpadded_content_bytes + 8, 4096)
    uint64_t created_utc_ticks;      // [120..127] .NET 100-ns UTC ticks since 0001-01-01
};
#pragma pack(pop)

static_assert(sizeof(Glckv2Header) == 128, "Glckv2Header must be exactly 128 bytes");
static_assert(offsetof(Glckv2Header, magic) == 0);
static_assert(offsetof(Glckv2Header, version) == 8);
static_assert(offsetof(Glckv2Header, header_bytes) == 12);
static_assert(offsetof(Glckv2Header, flags) == 16);
static_assert(offsetof(Glckv2Header, layer_index) == 20);
static_assert(offsetof(Glckv2Header, compat_hash) == 24);
static_assert(offsetof(Glckv2Header, block_index) == 56);
static_assert(offsetof(Glckv2Header, token_count) == 60);
static_assert(offsetof(Glckv2Header, n_kv_heads) == 64);
static_assert(offsetof(Glckv2Header, head_dim) == 68);
static_assert(offsetof(Glckv2Header, slot_bytes) == 72);
static_assert(offsetof(Glckv2Header, reserved0) == 76);
static_assert(offsetof(Glckv2Header, k_payload_bytes) == 80);
static_assert(offsetof(Glckv2Header, v_payload_bytes) == 88);
static_assert(offsetof(Glckv2Header, bounds_bytes) == 96);
static_assert(offsetof(Glckv2Header, unpadded_content_bytes) == 104);
static_assert(offsetof(Glckv2Header, aligned_file_bytes) == 112);
static_assert(offsetof(Glckv2Header, created_utc_ticks) == 120);

// ----------------------------------------------------------------------------
// Metal 4 ABI-matched GPU Parameter Structs (turboquant_lean_attn.metal)
// ----------------------------------------------------------------------------
struct HorizonKvSparseParams {
    uint32_t n_heads;
    uint32_t n_kv_heads;
    uint32_t head_dim;         // 64, 128, 256, or 512
    uint32_t batch;            // active decode batch
    uint32_t sink_tokens;      // pinned sink prefix count (4..8)
    uint32_t recent_tokens;    // resident recent window token count (1024..4096)
    uint32_t recent_ring_cap;  // ring capacity for recent window (0 = linear)
    uint32_t recent_start_pos; // logical start position of recent window
    uint32_t n_cold_pages;     // number of retrieved 64-tok cold pages (K = 16..64)
    uint32_t cold_page_tokens; // tokens per cold page (64)
    uint32_t num_ctas;         // persistent Stream-K threadgroup count
    uint32_t kv_tile;          // Stream-K tile size (default 64)
    uint32_t max_splits;       // max partial slots per (tok, qh) task (matches gemma4_lean_attn_merge)
    uint32_t flags;            // bit0: has cold_page_lens, bit1: force_partial_output, bit6: turboquant_3bit (64u)
    float    attn_scale;       // attention scale
    float    softcap;          // >0 = logit softcap, 0 = disabled
};
static_assert(sizeof(HorizonKvSparseParams) == 64, "HorizonKvSparseParams must be 64 bytes");

struct HorizonBboxScoreParams {
    uint32_t n_heads;
    uint32_t n_kv_heads;
    uint32_t head_dim;        // 64, 128, 256, or 512
    uint32_t n_boxes;         // number of blocks or superblocks
    uint32_t box_span_tokens; // 64 for blocks, 1024 for superblocks
    uint32_t rope_dim;        // rotary dims (0 = pre-RoPE direct)
    uint32_t flags;           // bit0: interleaved RoPE pairs (0=half-split), bit1: use box_start_pos
    uint32_t _pad0;
    float    rope_theta;      // e.g. 1000000.0f (0 = disable RoPE)
    float    attn_scale;      // query scale
    uint32_t _pad1;
    uint32_t _pad2;
};
static_assert(sizeof(HorizonBboxScoreParams) == 48, "HorizonBboxScoreParams must be 48 bytes");

// ----------------------------------------------------------------------------
// Core Primitives: Slot sizing, Alignment, CRC-64-ECMA-182, SHA-256, FP16
// ----------------------------------------------------------------------------
inline constexpr uint32_t tq3_slot_words(uint32_t head_dim) noexcept {
    switch (head_dim) {
        case 64u:  return 7u;  // 28 B
        case 128u: return 13u; // 52 B
        case 256u: return 25u; // 100 B
        case 512u: return 49u; // 196 B
        default:   return 0u;
    }
}

inline constexpr uint32_t tq3_slot_bytes(uint32_t head_dim) noexcept {
    return tq3_slot_words(head_dim) * 4u;
}

inline constexpr bool is_valid_tq3_head_dim(uint32_t head_dim) noexcept {
    return tq3_slot_words(head_dim) != 0u;
}

inline constexpr uint64_t align_up_u64(uint64_t value, uint64_t alignment) noexcept {
    return (value + alignment - 1ull) & ~(alignment - 1ull);
}

/// CRC-64-ECMA-182 (reflected poly 0xC96C5795D7870F42ULL, init/final XOR ~0ULL).
/// Matches Glacier.Inference DiskPrefixCacheStore.ComputeCrc64Ecma bit-for-bit.
uint64_t compute_crc64_ecma(const uint8_t* data, size_t len, uint64_t seed = 0ull) noexcept;

/// FIPS 180-4 SHA-256 over arbitrary bytes.
std::array<uint8_t, 32> compute_sha256(const uint8_t* data, size_t len) noexcept;

/// Matches DiskPrefixCacheStore.ComputeCompatHashFromDescriptor byte-for-byte.
std::array<uint8_t, 32> compute_compat_hash_from_descriptor(
    const std::string& model_id,
    const std::string& architecture,
    const std::string& quant_profile,
    int32_t kv_precision_id,
    int32_t max_seq_len,
    const std::string& backend_tag = "");

/// Current UTC time as .NET 100-ns ticks since 0001-01-01T00:00:00Z.
uint64_t current_utc_ticks() noexcept;

/// IEEE-754 binary16 helpers (round-to-nearest-even + outward bounds rounding).
float    fp16_to_f32(uint16_t h) noexcept;
uint16_t f32_to_fp16(float f) noexcept;
uint16_t f32_to_fp16_floor(float f) noexcept; // guarantees fp16_to_f32(h) <= f (for K_min)
uint16_t f32_to_fp16_ceil(float f) noexcept;  // guarantees fp16_to_f32(h) >= f (for K_max)

// 4096-byte aligned buffer RAII helper for Direct I/O / Overlapped I/O / F_NOCACHE.
class AlignedBuffer {
public:
    AlignedBuffer() = default;
    explicit AlignedBuffer(size_t bytes, size_t alignment = 4096u);
    ~AlignedBuffer();

    AlignedBuffer(const AlignedBuffer&) = delete;
    AlignedBuffer& operator=(const AlignedBuffer&) = delete;
    AlignedBuffer(AlignedBuffer&& other) noexcept;
    AlignedBuffer& operator=(AlignedBuffer&& other) noexcept;

    bool     allocate(size_t bytes, size_t alignment = 4096u);
    void     reset() noexcept;
    uint8_t* data() noexcept { return ptr_; }
    const uint8_t* data() const noexcept { return ptr_; }
    size_t   size() const noexcept { return size_; }
    size_t   alignment() const noexcept { return alignment_; }
    bool     empty() const noexcept { return ptr_ == nullptr || size_ == 0u; }

private:
    uint8_t* ptr_       = nullptr;
    size_t   size_      = 0u;
    size_t   alignment_ = 4096u;
};

// ============================================================================
// Phase 0: Resident Tier Tracker, Layer Routing & GLCKV2 Immutable Page Store
// ============================================================================

/// Returns true iff the layer is a global full-attention layer eligible for GLCKV2 paging.
/// Sliding-window attention (SWA) layers (sliding_window > 0) already have tiny fixed KV rings and skip paging.
inline constexpr bool is_global_paged_layer(uint32_t sliding_window) noexcept {
    return sliding_window == 0u;
}

struct HorizonResidentConfig {
    uint32_t sink_tokens          = 8u;    // 4..8 pinned attention sink tokens
    uint32_t recent_window_tokens = 2048u; // 1024..4096 recent sliding window in VRAM
    uint32_t top_k_cold_blocks    = 32u;   // K = 16..64 retrieved 64-tok cold blocks
};

/// Tracks sink + recent resident VRAM windows and determines which 64-tok blocks are cold/evictable.
class HorizonResidentTracker {
public:
    explicit HorizonResidentTracker(HorizonResidentConfig cfg = {}) noexcept;

    const HorizonResidentConfig& config() const noexcept { return cfg_; }
    uint32_t total_tokens() const noexcept { return total_tokens_; }
    uint32_t sink_count() const noexcept;
    uint32_t recent_start_pos() const noexcept;
    uint32_t recent_count() const noexcept;

    /// First 64-token block index eligible for cold eviction (includes block sink_tokens/64 so [sink_tokens..63] is never orphaned).
    uint32_t first_cold_block_index() const noexcept;

    /// Exclusive upper bound on evictable complete cold block indices covering [sink_count()..recent_start_pos()).
    uint32_t evictable_cold_block_end() const noexcept;

    /// Clamps a cold block's [0..token_count) range to exclude overlap with resident sink [0..sink_count()) and recent [recent_start_pos()..total_tokens()).
    void cold_block_active_range(uint32_t block_index,
                                 uint32_t block_token_count,
                                 uint32_t* out_local_start,
                                 uint32_t* out_local_end) const noexcept;

    /// Advances sequence length by `delta_tokens` and appends newly evictable block indices to `out_new_cold_blocks`.
    void advance(uint32_t delta_tokens, std::vector<uint32_t>* out_new_cold_blocks = nullptr);

    /// Resets/restores sequence length (e.g. instant session resume) without re-emitted evictions.
    void restore_total_tokens(uint32_t total_tokens) noexcept;

    /// Active KV VRAM bytes across `n_global_layers` global layers (TQ3 K+V) + optional SWA layers.
    uint64_t estimate_active_vram_bytes(uint32_t n_global_layers,
                                        uint32_t n_kv_heads,
                                        uint32_t head_dim,
                                        uint32_t n_swa_layers = 0u,
                                        uint32_t swa_window = 0u,
                                        uint32_t swa_kv_heads = 0u,
                                        uint32_t swa_head_dim = 0u) const noexcept;

private:
    HorizonResidentConfig cfg_{};
    uint32_t total_tokens_     = 0u;
    uint32_t next_evict_block_ = 0u;
};

struct Glckv2PageData {
    Glckv2Header          header{};
    std::vector<uint8_t>  k_payload;       // [token_count * n_kv_heads * slot_bytes]
    std::vector<uint8_t>  v_payload;       // [token_count * n_kv_heads * slot_bytes]
    std::vector<uint16_t> k_min_fp16;      // optional [n_kv_heads * head_dim]
    std::vector<uint16_t> k_max_fp16;      // optional [n_kv_heads * head_dim]
    uint64_t              crc64 = 0ull;
};

enum class Glckv2Status : uint32_t {
    Ok = 0u,
    AlreadyExistsImmutable = 1u,
    SkippedSwaLayer = 2u,
    NotFound = 3u,
    InvalidArgument = 4u,
    FormatError = 5u,
    CompatHashMismatch = 6u,
    CrcMismatch = 7u,
    IoError = 8u,
};

const char* glckv2_status_string(Glckv2Status st) noexcept;

/// Build a 4K-aligned GLCKV2 page wire buffer (header + K + V + optional FP16 bounds + zero pad + CRC-64 trailer).
Glckv2Status serialize_glckv2_page(uint32_t layer_index,
                                   uint32_t block_index,
                                   uint32_t token_count,
                                   uint32_t n_kv_heads,
                                   uint32_t head_dim,
                                   uint32_t flags,
                                   const std::array<uint8_t, 32>& compat_hash,
                                   const uint8_t* k_payload,
                                   size_t k_bytes,
                                   const uint8_t* v_payload,
                                   size_t v_bytes,
                                   const uint16_t* k_min_fp16,
                                   const uint16_t* k_max_fp16,
                                   AlignedBuffer* out_aligned,
                                   Glckv2Header* out_header = nullptr,
                                   uint64_t* out_crc64 = nullptr);

/// Fail-closed validation and deserialization of a GLCKV2 wire buffer.
Glckv2Status parse_and_validate_glckv2_page(const uint8_t* data,
                                            size_t size,
                                            const std::array<uint8_t, 32>* expected_compat_hash,
                                            Glckv2PageData* out_page,
                                            std::string* err = nullptr);

struct Glckv2PageKey {
    uint32_t layer_index = 0u;
    uint32_t block_index = 0u;
    bool operator==(const Glckv2PageKey& o) const noexcept {
        return layer_index == o.layer_index && block_index == o.block_index;
    }
};

struct Glckv2PageKeyHash {
    size_t operator()(const Glckv2PageKey& k) const noexcept {
        const uint64_t v = (static_cast<uint64_t>(k.layer_index) << 32u) | k.block_index;
        return std::hash<uint64_t>{}(v);
    }
};

struct Glckv2PageDirectoryEntry {
    uint32_t layer_index        = 0u;
    uint32_t block_index        = 0u;
    uint32_t token_count        = 0u;
    uint32_t flags              = 0u;
    uint64_t aligned_file_bytes = 0ull;
    uint64_t crc64              = 0ull;
};

struct Glckv2StoreConfig {
    std::string             root_dir;
    std::array<uint8_t, 32> compat_hash{};
    uint64_t                max_disk_bytes = kDefaultDiskQuotaBytes;
    bool                    use_direct_io  = true;
    std::vector<uint32_t>   layer_sliding_windows; // optional: 0 = global paged, >0 = SWA (skipped)
};

/// Persistent write-once GLCKV2 page store with 4K-aligned direct I/O, SHA-256 compat checks,
/// CRC-64-ECMA-182 fail-closed verification, and bounded LRU disk quota eviction.
class Glckv2PageStore {
public:
    Glckv2PageStore() = default;
    explicit Glckv2PageStore(Glckv2StoreConfig cfg);

    bool open(Glckv2StoreConfig cfg, std::string* err = nullptr);
    bool is_open() const noexcept { return open_; }
    const std::string& root_dir() const noexcept { return cfg_.root_dir; }
    const std::array<uint8_t, 32>& compat_hash() const noexcept { return cfg_.compat_hash; }
    uint64_t max_disk_bytes() const noexcept { return cfg_.max_disk_bytes; }
    uint64_t used_disk_bytes() const noexcept;
    size_t   page_count() const noexcept;
    uint64_t eviction_count() const noexcept;

    bool is_layer_paged(uint32_t layer_index) const noexcept;

    /// Returns absolute path for a page file `(layer_index, block_index)`.
    std::string page_path(uint32_t layer_index, uint32_t block_index) const;

    /// Write-once immutable page write. Returns AlreadyExistsImmutable if already on disk,
    /// SkippedSwaLayer if layer has sliding_window > 0.
    Glckv2Status write_page(uint32_t layer_index,
                            uint32_t block_index,
                            uint32_t token_count,
                            uint32_t n_kv_heads,
                            uint32_t head_dim,
                            uint32_t flags,
                            const uint8_t* k_payload,
                            size_t k_bytes,
                            const uint8_t* v_payload,
                            size_t v_bytes,
                            const uint16_t* k_min_fp16 = nullptr,
                            const uint16_t* k_max_fp16 = nullptr,
                            Glckv2PageDirectoryEntry* out_dir_entry = nullptr,
                            std::string* err = nullptr);

    /// Read + fail-closed verify (size, alignment, magic, version, SHA-256 compat, CRC-64-ECMA-182).
    Glckv2Status read_page(uint32_t layer_index,
                           uint32_t block_index,
                           Glckv2PageData* out_page,
                           std::string* err = nullptr);

    /// Read raw 4K-aligned page bytes from disk (used by HorizonNvmePagePool).
    Glckv2Status read_page_raw_aligned(uint32_t layer_index,
                                       uint32_t block_index,
                                       AlignedBuffer* out_buf,
                                       std::string* err = nullptr);

    bool has_page(uint32_t layer_index, uint32_t block_index) const;

    /// Snapshot of all resident directory entries on disk.
    std::vector<Glckv2PageDirectoryEntry> list_pages() const;

    /// Direct-IO helper exposed for reuse by HorizonNvmePagePool and storage probe.
    static bool write_file_aligned(const std::string& path,
                                   const uint8_t* aligned_data,
                                   size_t bytes,
                                   bool use_direct_io,
                                   std::string* err = nullptr);

    static bool read_file_aligned(const std::string& path,
                                  uint64_t offset,
                                  size_t bytes,
                                  bool use_direct_io,
                                  AlignedBuffer* out_buf,
                                  std::string* err = nullptr);

private:
    struct LruEntry {
        Glckv2PageDirectoryEntry meta{};
        std::string              path;
    };

    void reload_index_locked();
    void evict_if_needed_locked(uint64_t incoming_bytes);
    void touch_lru_locked(const Glckv2PageKey& key);

    Glckv2StoreConfig cfg_{};
    std::string       pages_dir_;
    std::string       tmp_dir_;
    std::string       compat_prefix16_;
    bool              open_ = false;

    mutable std::mutex mutex_;
    std::list<LruEntry> lru_list_;
    std::unordered_map<Glckv2PageKey, std::list<LruEntry>::iterator, Glckv2PageKeyHash> index_;
    uint64_t used_bytes_ = 0ull;
    uint64_t evictions_  = 0ull;
    std::atomic<uint64_t> tmp_seq_{0ull};
};

// ============================================================================
// Phase 1: Two-Level Pre-RoPE Bounding-Box Index & SIMD Top-K Selector
// ============================================================================

enum class RopeLayout : uint32_t {
    HalfSplit   = 0u, // pairs (i, i + rope_dim/2) — LLaMA/Qwen/Gemma/NeoX
    Interleaved = 1u, // pairs (2*i, 2*i + 1)
};

enum class RopeScoringMode : uint32_t {
    ExactSoundEnvelope = 0u, // midpoint inverse rotation + exact frequency-interval envelope (zero false negatives)
    MidpointApprox     = 1u, // midpoint inverse rotation only (fast approximation)
    PreRopeDirect      = 2u, // no RoPE rotation: sum_d max(q[d]*K_min[d], q[d]*K_max[d])
};

struct HorizonIndexConfig {
    uint32_t        n_kv_heads       = 8u;
    uint32_t        head_dim         = 128u;
    uint32_t        block_tokens     = kHorizonBlockTokens;      // 64
    uint32_t        superblock_ratio = kHorizonSuperblockBlocks; // 16 blocks = 1024 tokens
    uint32_t        rope_dim         = 128u;                     // 0 disables RoPE
    float           rope_theta       = 1000000.0f;               // 0 disables RoPE
    RopeLayout      rope_layout      = RopeLayout::HalfSplit;
    RopeScoringMode scoring_mode     = RopeScoringMode::ExactSoundEnvelope;
};

struct ScoredBlock {
    uint32_t block_index = 0u;
    float    upper_score = -1e30f;
};

struct TopKQueryStats {
    uint32_t total_superblocks    = 0u;
    uint32_t expanded_superblocks = 0u;
    uint32_t scored_blocks        = 0u;
    double   superblock_scan_us   = 0.0;
    double   total_select_us      = 0.0;
};

/// Apply RoPE in-place (forward when sign = +1, inverse when sign = -1) to a single head vector.
void apply_rope_vec(float* vec,
                    uint32_t head_dim,
                    uint32_t rope_dim,
                    float rope_theta,
                    float position,
                    RopeLayout layout,
                    bool inverse = false) noexcept;

/// Compute outward-rounded FP16 pre-RoPE K_min / K_max bounds for a block of `token_count` keys
/// laid out as `[token_count, n_kv_heads, head_dim]` (FP32).
void compute_block_prerope_bounds_fp16(const float* k_prerope_f32,
                                       uint32_t token_count,
                                       uint32_t n_kv_heads,
                                       uint32_t head_dim,
                                       uint16_t* out_k_min_fp16,
                                       uint16_t* out_k_max_fp16) noexcept;

/// Scalar reference upper-bound score for a single box (used for SIMD parity verification).
float score_box_upper_bound_scalar(const float* q_f32,
                                   const uint16_t* k_min_fp16,
                                   const uint16_t* k_max_fp16,
                                   uint32_t head_dim) noexcept;

/// SIMD (AVX-512 / AVX2 / NEON / scalar) upper-bound score: sum_d max(q[d]*K_min[d], q[d]*K_max[d]).
float score_box_upper_bound_simd(const float* q_f32,
                                 const uint16_t* k_min_fp16,
                                 const uint16_t* k_max_fp16,
                                 uint32_t head_dim) noexcept;

/// Two-level bounding-box index (64-tok blocks + 1024-tok superblocks) for one global attention layer.
class HorizonBoundingBoxIndex {
public:
    HorizonBoundingBoxIndex() = default;
    explicit HorizonBoundingBoxIndex(HorizonIndexConfig cfg);

    void reset(HorizonIndexConfig cfg);
    const HorizonIndexConfig& config() const noexcept { return cfg_; }

    uint32_t num_blocks() const noexcept { return n_blocks_; }
    uint32_t num_superblocks() const noexcept { return n_superblocks_; }

    /// Insert or append a block's pre-RoPE FP16 bounds `[n_kv_heads, head_dim]` for `block_index`.
    /// Updates the parent superblock envelope automatically.
    bool upsert_block_bounds(uint32_t block_index,
                             uint32_t token_count,
                             const uint16_t* k_min_fp16,
                             const uint16_t* k_max_fp16);

    /// Convenience: compute FP16 bounds from FP32 pre-RoPE keys `[token_count, n_kv_heads, head_dim]` and insert.
    bool insert_block_from_f32(uint32_t block_index,
                               uint32_t token_count,
                               const float* k_prerope_f32);

    /// Score all superblocks for a single query `q_rope[head_dim]` at `kv_head`.
    /// `out_scores` receives `num_superblocks()` upper-bound scores.
    void score_all_superblocks(const float* q_rope,
                               uint32_t kv_head,
                               std::vector<float>* out_scores) const;

    /// Best-first branch-and-bound top-K block selector (K = 16..64).
    /// Guarantees zero false negatives under ExactSoundEnvelope scoring.
    /// `max_block_exclusive` restricts candidates to `block_index < max_block_exclusive` (0 = all).
    std::vector<ScoredBlock> select_top_k_blocks(const float* q_rope,
                                                 uint32_t kv_head,
                                                 uint32_t top_k,
                                                 uint32_t max_block_exclusive = 0u,
                                                 TopKQueryStats* out_stats = nullptr) const;

    /// Multi-head GQA union / score-aggregated top-K selector across all query heads sharing `kv_head`.
    /// `q_heads_rope` points to `n_group_heads * head_dim` floats.
    std::vector<ScoredBlock> select_top_k_blocks_gqa(const float* q_heads_rope,
                                                     uint32_t n_group_heads,
                                                     uint32_t kv_head,
                                                     uint32_t top_k,
                                                     uint32_t max_block_exclusive = 0u,
                                                     TopKQueryStats* out_stats = nullptr) const;

    /// Direct access to packed FP16 block bounds (for GLCKVS1 persistence and GPU UMA upload).
    /// Layout: [kv_head][block_index][head_dim] for fast contiguous per-head SIMD scanning.
    const uint16_t* block_k_min_fp16(uint32_t kv_head) const noexcept;
    const uint16_t* block_k_max_fp16(uint32_t kv_head) const noexcept;
    const uint16_t* superblock_k_min_fp16(uint32_t kv_head) const noexcept;
    const uint16_t* superblock_k_max_fp16(uint32_t kv_head) const noexcept;
    const std::vector<uint8_t>& block_valid_mask() const noexcept { return block_valid_; }
    const std::vector<uint8_t>& block_token_counts() const noexcept { return block_toks_; }

    /// Rebuild all superblock envelopes & rotational norms from current block bounds (e.g. after bulk load).
    void rebuild_superblocks();

    /// Fast O(N) bulk load of contiguous [kv_head][n_blocks * head_dim] FP16 bounds (used by GLCKVS1 instant resume).
    bool load_block_bounds_bulk(uint32_t n_blocks,
                                const uint8_t* valid_mask,
                                const uint8_t* token_counts,
                                const uint16_t* const* per_head_min_fp16,
                                const uint16_t* const* per_head_max_fp16);

private:
    struct PairTrig {
        float inv_freq   = 0.0f;
        float cos_blk    = 1.0f; // cos(delta_block)
        float sin_blk    = 0.0f; // sin(delta_block)
        float cos_sb     = 1.0f; // cos(delta_superblock)
        float sin_sb     = 0.0f; // sin(delta_superblock)
        float step_blk_c = 1.0f; // cos(-block_tokens * inv_freq)
        float step_blk_s = 0.0f; // sin(-block_tokens * inv_freq)
        float step_sb_c  = 1.0f; // cos(-superblock_tokens * inv_freq)
        float step_sb_s  = 0.0f; // sin(-superblock_tokens * inv_freq)
        bool  blk_full   = false; // delta_block >= pi
        bool  sb_full    = false; // delta_superblock >= pi
    };

    struct HeadIndexData {
        std::vector<uint16_t> blk_min; // [n_blocks * head_dim]
        std::vector<uint16_t> blk_max; // [n_blocks * head_dim]
        std::vector<uint16_t> blk_rho; // [n_blocks * (rope_dim/2)] FP16 max 2D radius per pair
        std::vector<uint16_t> sb_min;  // [n_superblocks * head_dim]
        std::vector<uint16_t> sb_max;  // [n_superblocks * head_dim]
        std::vector<uint16_t> sb_rho;  // [n_superblocks * (rope_dim/2)] FP16 max 2D radius per pair
    };

    void init_rope_tables();
    void ensure_block_capacity(uint32_t block_index);
    void update_superblock(uint32_t sb_idx);
    float score_single_box_rope(const float* q_mid_rot,
                                const float* q_pair_norm,
                                const uint16_t* k_min_fp16,
                                const uint16_t* k_max_fp16,
                                const uint16_t* k_rho_fp16,
                                bool is_superblock) const noexcept;

    HorizonIndexConfig cfg_{};
    uint32_t           n_blocks_      = 0u;
    uint32_t           n_superblocks_ = 0u;
    uint32_t           rope_pairs_    = 0u;
    std::vector<PairTrig>      trig_;
    // SoA precomputed trig/mask vectors for branchless AVX2/AVX-512/NEON superblock & block scoring
    std::vector<float>         cos_blk_;
    std::vector<float>         sin_blk_;
    std::vector<float>         full_mask_blk_;
    std::vector<float>         step_blk_c_;
    std::vector<float>         step_blk_s_;
    std::vector<float>         cos_sb_;
    std::vector<float>         sin_sb_;
    std::vector<float>         full_mask_sb_;
    std::vector<float>         step_sb_c_;
    std::vector<float>         step_sb_s_;
    std::vector<uint8_t>       block_valid_;
    std::vector<uint8_t>       block_toks_;
    std::vector<uint8_t>       sb_valid_;
    std::vector<HeadIndexData> heads_;
};

// ============================================================================
// Phase 2: Async NVMe Page Pool (KV + Pillar 2.14 MoE), Storage Auto-Gate &
//          CPU 3-Bit TurboQuant + LeanAttention Stream-K Reference Engine
// ============================================================================

struct ColdPageKey {
    uint32_t domain_id   = kColdDomainKvPage;
    uint32_t layer_index = 0u;
    uint32_t page_index  = 0u;
    bool operator==(const ColdPageKey& o) const noexcept {
        return domain_id == o.domain_id && layer_index == o.layer_index && page_index == o.page_index;
    }
};

struct ColdPageKeyHash {
    size_t operator()(const ColdPageKey& k) const noexcept {
        uint64_t h = static_cast<uint64_t>(k.domain_id) * 0x9E3779B97F4A7C15ull;
        h ^= (static_cast<uint64_t>(k.layer_index) << 32u) | k.page_index;
        h ^= (h >> 30u);
        h *= 0xBF58476D1CE4E5B9ull;
        return static_cast<size_t>(h ^ (h >> 27u));
    }
};

struct ColdPageRequest {
    ColdPageKey key{};
    std::string path;               // optional if registered or resolved via Glckv2PageStore
    uint64_t    file_offset = 0ull; // must be 4K-aligned for Direct I/O
    uint64_t    byte_length = 0ull; // 0 = auto-size from file / store
};

struct CachedColdPage {
    ColdPageKey                     key{};
    std::shared_ptr<AlignedBuffer>  buffer;
    bool                            from_ram_cache = false;
    Glckv2Status                    status         = Glckv2Status::Ok;
    std::string                     error;
};

struct StorageProbeConfig {
    size_t   probe_file_bytes           = 4u * 1024u * 1024u; // 4 MiB default probe
    size_t   random_page_bytes          = 28u * 1024u;        // ~26-28 KiB 4K-aligned GLCKV2 page
    uint32_t random_reads               = 64u;
    double   min_seq_read_mb_s          = 500.0;              // Gen4 NVMe floor (auto-disables SATA/HDD)
    double   min_rand_read_mb_s         = 150.0;
    bool     use_direct_io              = true;
    // Optional deterministic simulation overrides for unit tests (0 = measure real storage).
    double   simulated_seq_mb_s         = 0.0;
    double   simulated_rand_mb_s        = 0.0;
};

struct StorageProbeResult {
    bool   ok               = false;
    bool   passed_auto_gate = false;
    double seq_read_mb_s    = 0.0;
    double rand_read_mb_s   = 0.0;
    double avg_rand_us      = 0.0;
    std::string reason;
};

struct HorizonPoolConfig {
    uint64_t ram_cache_bytes = kDefaultRamCacheBytes; // 64-256 MB pinned/aligned host RAM LRU
    bool     use_direct_io   = true;
    bool     pin_ram_cache   = false; // best-effort VirtualLock/mlock when true
    uint32_t io_threads      = 2u;    // async double-buffered I/O workers
    bool     validate_glckv2 = true;  // validate CRC-64 & compat hash on KV domain pages
};

struct HorizonPoolStats {
    uint64_t ram_cache_bytes_used = 0ull;
    uint64_t ram_cache_capacity   = 0ull;
    uint64_t cache_hits           = 0ull;
    uint64_t cache_misses         = 0ull;
    uint64_t cache_evictions      = 0ull;
    uint64_t disk_reads           = 0ull;
    uint64_t disk_bytes_read      = 0ull;
    uint64_t ram_bytes_served     = 0ull;
    uint64_t prefetch_batches     = 0ull;
    bool     paging_enabled       = true;
};

/// Cross-platform async/direct-IO cold-page pool with pinned/aligned host RAM LRU cache,
/// double-buffered layer prefetch slots (0/1), throughput auto-gate, and reusable MoE 2.14 API.
class HorizonNvmePagePool {
public:
    explicit HorizonNvmePagePool(HorizonPoolConfig cfg = {});
    ~HorizonNvmePagePool();

    HorizonNvmePagePool(const HorizonNvmePagePool&) = delete;
    HorizonNvmePagePool& operator=(const HorizonNvmePagePool&) = delete;

    /// Attach a Glckv2PageStore for automatic KV page path resolution and compat-hash validation.
    void attach_kv_store(Glckv2PageStore* store) noexcept;

    /// Register a 4K-aligned cold blob range (e.g. Pillar 2.14 DeepSeek-V4.1-Flash MoE expert slab).
    void register_cold_blob(const ColdPageKey& key,
                            const std::string& path,
                            uint64_t file_offset,
                            uint64_t byte_length);

    /// Probe storage throughput and update `paging_enabled()` auto-gate.
    StorageProbeResult probe_and_gate(const std::string& dir, const StorageProbeConfig& cfg = {});

    bool paging_enabled() const noexcept { return paging_enabled_.load(std::memory_order_acquire); }
    void set_paging_enabled(bool enabled) noexcept { paging_enabled_.store(enabled, std::memory_order_release); }

    /// Synchronous read (hits aligned host RAM LRU first; falls back to async/direct NVMe read).
    CachedColdPage read_page(const ColdPageRequest& req);

    /// Submit an async prefetch batch into double-buffered slot `slot_id` (0 or 1).
    /// Non-blocking: returns immediately while I/O threads overlap reads with GPU/CPU compute.
    bool submit_prefetch(uint32_t slot_id, std::vector<ColdPageRequest> requests);

    /// Wait for the in-flight prefetch on `slot_id` (0 or 1) and collect the loaded pages.
    std::vector<CachedColdPage> wait_prefetch(uint32_t slot_id);

    /// Evict everything from the host RAM LRU cache (e.g. cold benchmark reset).
    void clear_ram_cache();

    HorizonPoolStats stats() const noexcept;

private:
    struct RamLruNode {
        ColdPageKey                    key{};
        std::shared_ptr<AlignedBuffer> buf;
        size_t                         bytes = 0u;
    };

    struct PrefetchSlot;

    CachedColdPage load_single_page(const ColdPageRequest& req);
    std::shared_ptr<AlignedBuffer> lookup_ram_cache(const ColdPageKey& key);
    void insert_ram_cache(const ColdPageKey& key, std::shared_ptr<AlignedBuffer> buf);
    bool read_file_async_direct(const std::string& path,
                                uint64_t offset,
                                size_t bytes,
                                AlignedBuffer* out_buf,
                                std::string* err) const;

    HorizonPoolConfig cfg_{};
    Glckv2PageStore*  kv_store_ = nullptr;
    std::atomic<bool> paging_enabled_{true};

    mutable std::mutex blob_mutex_;
    std::unordered_map<ColdPageKey, ColdPageRequest, ColdPageKeyHash> registered_blobs_;

    mutable std::mutex cache_mutex_;
    std::list<RamLruNode> ram_lru_;
    std::unordered_map<ColdPageKey, std::list<RamLruNode>::iterator, ColdPageKeyHash> ram_map_;
    uint64_t ram_used_bytes_ = 0ull;

    std::atomic<uint64_t> stat_hits_{0ull};
    std::atomic<uint64_t> stat_misses_{0ull};
    std::atomic<uint64_t> stat_evictions_{0ull};
    std::atomic<uint64_t> stat_disk_reads_{0ull};
    std::atomic<uint64_t> stat_disk_bytes_{0ull};
    std::atomic<uint64_t> stat_ram_bytes_{0ull};
    std::atomic<uint64_t> stat_prefetch_batches_{0ull};

    std::unique_ptr<PrefetchSlot> slots_[2];
};

// ----------------------------------------------------------------------------
// Exact CPU 3-Bit TurboQuant Codec + LeanAttention Stream-K Merge (Metal Parity)
// ----------------------------------------------------------------------------

/// Encode one `[token_count, n_kv_heads, head_dim]` FP32 K/V block into packed 3-bit TurboQuant
/// layout matching `turboquant_kv_encode` in `turboquant_lean_attn.metal` bit-for-bit.
bool tq3_encode_kv_cpu(const float* k_f32,
                       const float* v_f32,
                       uint32_t token_count,
                       uint32_t n_kv_heads,
                       uint32_t head_dim,
                       uint32_t* out_k_packed,
                       uint32_t* out_v_packed) noexcept;

struct StreamKPartial {
    float              m = -1e30f;
    float              l = 0.0f;
    std::vector<float> o_rot; // unnormalized rotated V accumulator [head_dim]
};

struct ColdTq3PageSpan {
    const uint32_t* k_packed    = nullptr; // [token_count, n_kv_heads, slot_words]
    const uint32_t* v_packed    = nullptr; // [token_count, n_kv_heads, slot_words]
    uint32_t        token_count = 0u;
};

/// Compute one Stream-K partial `(m, l, o_rot)` over a packed TQ3 KV span for query `q_f32[head_dim]`.
void tq3_streamk_partial_cpu(const float* q_f32,
                             const uint32_t* k_packed,
                             const uint32_t* v_packed,
                             uint32_t token_count,
                             uint32_t n_kv_heads,
                             uint32_t kv_head,
                             uint32_t head_dim,
                             float attn_scale,
                             float softcap,
                             StreamKPartial* out_partial);

/// Associative online-softmax merge of Stream-K partials + single inverse Pi^T FWHT
/// matching `gemma4_lean_attn_merge` with `flags |= 64u` (`doInvRot = true`).
void tq3_lean_attn_merge_cpu(const std::vector<StreamKPartial>& partials,
                             uint32_t head_dim,
                             float* out_f32);

/// Full sparse HorizonKV LeanAttention Stream-K decode over resident sink + resident recent +
/// retrieved cold TQ3 pages (mirrors `horizonkv_tq_sparse_streamk` + `gemma4_lean_attn_merge`).
void horizon_lean_attn_sparse_cpu(const float* q_f32,
                                  const uint32_t* k_sink,
                                  const uint32_t* v_sink,
                                  uint32_t sink_tokens,
                                  const uint32_t* k_recent,
                                  const uint32_t* v_recent,
                                  uint32_t recent_tokens,
                                  const std::vector<ColdTq3PageSpan>& cold_pages,
                                  uint32_t n_kv_heads,
                                  uint32_t kv_head,
                                  uint32_t head_dim,
                                  float attn_scale,
                                  float softcap,
                                  float* out_f32);

// ============================================================================
// Phase 3: Instant Session Resume (GLCKVS1) & Cold-Page / MoE 2.14 Benchmark
// ============================================================================

struct HorizonSessionSnapshot {
    std::string                             session_id;
    std::array<uint8_t, 32>                 compat_hash{};
    uint32_t                                n_layers             = 0u;
    uint32_t                                n_kv_heads           = 0u;
    uint32_t                                head_dim             = 0u;
    uint32_t                                slot_bytes           = 0u;
    uint32_t                                total_tokens         = 0u;
    uint32_t                                sink_tokens          = 8u;
    uint32_t                                recent_window_tokens = 2048u;
    uint32_t                                rope_dim             = 0u;
    float                                   rope_theta           = 1000000.0f;
    RopeLayout                              rope_layout          = RopeLayout::HalfSplit;
    std::vector<uint32_t>                   layer_sliding_windows;
    std::vector<Glckv2PageDirectoryEntry>   directory;
    // Per-global-layer bounding-box indices (keyed by layer_index)
    std::unordered_map<uint32_t, HorizonBoundingBoxIndex> layer_indices;
};

/// Persist session page directory + FP16 bounding-box index to `<root_dir>/sessions/<session_id>.glckvs1`
/// with SHA-256 compat hash and CRC-64-ECMA-182 integrity trailer for `< 2 s` instant resume without re-prefill.
Glckv2Status save_horizon_session(const std::string& root_dir,
                                  const HorizonSessionSnapshot& snapshot,
                                  std::string* err = nullptr);

/// Load & verify `<root_dir>/sessions/<session_id>.glckvs1` (fail-closed on compat mismatch or CRC error)
/// and rebuild superblock tiers in RAM ready for immediate decode.
Glckv2Status resume_horizon_session(const std::string& root_dir,
                                    const std::string& session_id,
                                    const std::array<uint8_t, 32>& expected_compat_hash,
                                    HorizonSessionSnapshot* out_snapshot,
                                    double* out_resume_ms = nullptr,
                                    std::string* err = nullptr);

struct HorizonBenchmarkConfig {
    std::string work_dir;
    uint32_t    kv_layers            = 32u;
    uint32_t    kv_top_k_pages       = 32u;
    uint32_t    kv_n_kv_heads        = 8u;
    uint32_t    kv_head_dim          = 128u;
    uint32_t    moe_experts_total    = 64u;
    uint32_t    moe_experts_per_step = 8u;
    uint64_t    moe_expert_bytes     = 256ull * 1024ull; // 256 KiB per cold expert slab (4K-aligned)
    uint32_t    iterations           = 8u;
    bool        use_direct_io        = true;
};

struct HorizonBenchmarkResult {
    bool   ok                     = false;
    double kv_cold_read_mb_s      = 0.0;
    double kv_token_pull_ms       = 0.0;
    double kv_ram_hit_mb_s        = 0.0;
    double moe_cold_stream_mb_s   = 0.0;
    double moe_step_pull_ms       = 0.0;
    double moe_ram_hit_mb_s       = 0.0;
    std::string error;
};

/// Microbenchmark exercising HorizonNvmePagePool on both GLCKV2 64-tok KV pages and
/// Pillar 2.14 DeepSeek-V4.1-Flash cold MoE expert slabs (double-buffered prefetch + RAM LRU).
HorizonBenchmarkResult run_horizon_cold_stream_benchmark(const HorizonBenchmarkConfig& cfg);

} // namespace strix::horizon
