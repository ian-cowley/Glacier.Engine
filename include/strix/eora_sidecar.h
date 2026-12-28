#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace strix::eora {

inline constexpr char     kEoraMagic[8]     = {'S', 'T', 'R', 'X', 'E', 'O', 'R', 'A'};
inline constexpr uint32_t kEoraVersion      = 1u;
inline constexpr uint32_t kEoraMaxEntries   = 4096u;
inline constexpr uint32_t kEoraMaxRank      = 128u;
inline constexpr uint32_t kEoraMaxLayerId   = 64u;
inline constexpr uint64_t kEoraAlignBytes   = 64ull;

enum class ProjKind : uint32_t {
    MoeUp   = 0u, // [d_latent -> h_expert] in equilibrated WHT64 domain (pre-activation)
    MoeDown = 1u, // [h_expert -> d_latent] in WHT64 domain (linear residual on partials)
};

enum class LayoutMode : uint32_t {
    SharedADenseB = 0u, // Shared A [rank, in_dim] F32 + dense B [n_experts, out_dim, rank] FP16
    SparseExperts = 1u, // expert_map[n_experts] int32 + (shared F32 A or per-slot FP16 A) + B [n_stored, out_dim, rank] FP16
};

inline constexpr uint32_t kEntryFlagSharedAF32 = 1u << 0u;

#pragma pack(push, 1)
struct StrixEoraHeader {
    char     magic[8];          // "STRXEORA"
    uint32_t version;           // 1
    uint32_t n_entries;         // 1..4096
    uint32_t d_latent;          // 768
    uint32_t h_expert;          // 4096
    uint32_t n_experts;         // 512
    uint32_t flags;             // 0 (reserved)
    uint64_t data_offset;       // >= 64 + n_entries * 64, 64-byte aligned
    uint64_t total_file_bytes;  // exact file size in bytes
    uint8_t  reserved[16];      // must be 0
};

struct StrixEoraEntry {
    uint32_t layer_id;          // GGUF block id (e.g. 8, 9, ..., 40)
    uint32_t proj_kind;         // 0 = MoeUp, 1 = MoeDown
    uint32_t layout_mode;       // 0 = SharedADenseB, 1 = SparseExperts
    uint32_t rank;              // 4..128, multiple of 4
    uint32_t in_dim;            // 768 (MoeUp) or 4096 (MoeDown)
    uint32_t out_dim;           // 4096 (MoeUp) or 768 (MoeDown)
    uint32_t n_stored_experts;  // n_experts (SharedADenseB) or 1..n_experts (SparseExperts)
    uint32_t entry_flags;       // bit 0: shared F32 A (required for SharedADenseB; optional for SparseExperts)
    uint64_t map_offset;        // 0 for SharedADenseB; byte offset of int32_t[n_experts] for SparseExperts
    uint64_t a_offset;          // 64-byte aligned byte offset of A tensor
    uint64_t b_offset;          // 64-byte aligned byte offset of B tensor
    uint64_t reserved_u64;      // must be 0
};
#pragma pack(pop)

static_assert(sizeof(StrixEoraHeader) == 64, "StrixEoraHeader must be 64 bytes");
static_assert(sizeof(StrixEoraEntry) == 64, "StrixEoraEntry must be 64 bytes");

/// IEEE-754 binary16 conversion helpers (round-to-nearest-even for encode).
float    fp16_to_f32(uint16_t h) noexcept;
uint16_t f32_to_fp16(float f) noexcept;

inline bool fp16_is_finite(uint16_t h) noexcept {
    return (h & 0x7C00u) != 0x7C00u;
}

/// Exact payload byte sizes for a validated entry (returns false on overflow).
bool compute_entry_byte_sizes(const StrixEoraEntry& e,
                              uint32_t n_experts,
                              uint64_t* out_map_bytes,
                              uint64_t* out_a_bytes,
                              uint64_t* out_b_bytes) noexcept;

/// Fail-closed validation of an in-memory STRXEORA buffer (header, bounds, alignment, maps, finite weights).
bool validate_eora_buffer(const uint8_t* data,
                          size_t size,
                          StrixEoraHeader* out_hdr,
                          std::vector<StrixEoraEntry>* out_entries,
                          std::string* err = nullptr);

/// Loaded in-memory STRXEORA sidecar file.
class EoraSidecarFile {
public:
    bool load_from_file(const std::string& path, std::string* err = nullptr);
    bool load_from_buffer(std::vector<uint8_t> bytes, std::string* err = nullptr);

    bool valid() const noexcept { return valid_; }
    const StrixEoraHeader& header() const noexcept { return hdr_; }
    const std::vector<StrixEoraEntry>& entries() const noexcept { return entries_; }

    const StrixEoraEntry* find_entry(uint32_t layer_id, ProjKind kind) const noexcept;
    const uint8_t* ptr_at(uint64_t byte_offset) const noexcept {
        return (valid_ && byte_offset <= bytes_.size()) ? (bytes_.data() + byte_offset) : nullptr;
    }

private:
    bool valid_ = false;
    StrixEoraHeader hdr_{};
    std::vector<StrixEoraEntry> entries_;
    std::vector<uint8_t> bytes_;
};

/// Exact FP64 CPU reference for one expert residual y += B[slot] @ (A[slot or shared] @ x).
/// Adds into y_out[0..out_dim-1] (does not zero y_out first).
bool apply_entry_reference_f64(const EoraSidecarFile& file,
                               const StrixEoraEntry& entry,
                               uint32_t expert_id,
                               const float* x_in,
                               double* y_accum_out,
                               std::string* err = nullptr);

} // namespace strix::eora
