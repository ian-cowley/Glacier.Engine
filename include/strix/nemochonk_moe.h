#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#if defined(_WIN32)
  #if defined(STRIX_BUILD_SHARED)
    #define STRIX_M5_API __declspec(dllexport)
  #elif defined(STRIX_USE_SHARED)
    #define STRIX_M5_API __declspec(dllimport)
  #else
    #define STRIX_M5_API
  #endif
#else
  #define STRIX_M5_API __attribute__((visibility("default")))
#endif

namespace strix::nemochonk {

inline constexpr uint32_t kMistral5LatentDim = 768u;
inline constexpr uint32_t kMistral5ExpertInterDim = 4096u;
inline constexpr uint32_t kMistral5NumExperts = 512u;
inline constexpr uint32_t kMistral5TopK = 10u;
inline constexpr float kMistral5RoutedScale = 3.1600000858306885f;
inline constexpr float kMistral5ReluClamp = 16.0f;
inline constexpr uint64_t kMistral5HeaderBytes = 4096ull;
inline constexpr uint32_t kMistral5ExpertStrideBytes = 2162688u;
inline constexpr uint32_t kMistral5ExpertStride2Bytes = 1769472u; // 2+2 bpw (HTQ2+HTQ2)
inline constexpr uint64_t kMistral5ExpectedFileBytes =
    kMistral5HeaderBytes + static_cast<uint64_t>(kMistral5NumExperts) * kMistral5ExpertStrideBytes;

struct NemochonkSlotPoolPlan {
    uint64_t hi_stride_bytes       = 0;
    uint64_t lo_stride_bytes       = 0;
    uint32_t hi_layers             = 0;
    uint32_t lo_layers             = 0;
    uint32_t experts_per_layer     = 0;
    uint64_t uniform_pool_bytes    = 0;
    uint64_t two_bucket_pool_bytes = 0;
    uint64_t reclaimed_bytes       = 0;
    uint64_t bda_table_meta_bytes  = 0;
    std::vector<uint8_t> layer_bucket; // 0 = hi stride, 1 = lo stride
    bool is_mixed() const noexcept { return lo_layers > 0u && hi_stride_bytes > lo_stride_bytes; }
};

inline NemochonkSlotPoolPlan compute_nemochonk_slot_pool_plan(
    const std::vector<uint32_t>& layer_strides,
    uint32_t experts_per_layer) {
    NemochonkSlotPoolPlan plan{};
    plan.experts_per_layer = experts_per_layer;
    if (layer_strides.empty() || experts_per_layer == 0u) return plan;

    uint64_t hi = 0ULL;
    uint64_t lo = UINT64_MAX;
    for (uint32_t raw : layer_strides) {
        if (raw == 0u) continue;
        const uint64_t aligned = (static_cast<uint64_t>(raw) + 255ULL) & ~255ULL;
        if (aligned > hi) hi = aligned;
        if (aligned < lo) lo = aligned;
    }
    if (hi == 0ULL) return plan;

    uint64_t lo_bucket_max = 0ULL;
    plan.layer_bucket.assign(layer_strides.size(), 0u);
    for (size_t i = 0; i < layer_strides.size(); ++i) {
        if (layer_strides[i] == 0u) continue;
        const uint64_t aligned = (static_cast<uint64_t>(layer_strides[i]) + 255ULL) & ~255ULL;
        if (hi > lo && aligned < hi) {
            plan.layer_bucket[i] = 1u;
            if (aligned > lo_bucket_max) lo_bucket_max = aligned;
            plan.lo_layers++;
        } else {
            plan.layer_bucket[i] = 0u;
            plan.hi_layers++;
        }
    }

    plan.hi_stride_bytes = hi;
    plan.lo_stride_bytes = (plan.lo_layers > 0u) ? lo_bucket_max : hi;
    const uint64_t n_exp = static_cast<uint64_t>(experts_per_layer);
    const uint64_t total_layers = static_cast<uint64_t>(plan.hi_layers) + static_cast<uint64_t>(plan.lo_layers);
    plan.uniform_pool_bytes = total_layers * n_exp * plan.hi_stride_bytes;
    plan.two_bucket_pool_bytes =
        static_cast<uint64_t>(plan.hi_layers) * n_exp * plan.hi_stride_bytes +
        static_cast<uint64_t>(plan.lo_layers) * n_exp * plan.lo_stride_bytes;
    plan.reclaimed_bytes = (plan.uniform_pool_bytes >= plan.two_bucket_pool_bytes)
        ? (plan.uniform_pool_bytes - plan.two_bucket_pool_bytes)
        : 0ULL;
    plan.bda_table_meta_bytes = total_layers * n_exp * sizeof(uint64_t);
    return plan;
}

inline constexpr uint32_t kMistral5FlagHasUpInvS = 1u;

#pragma pack(push, 1)
struct StrixMistral5LayerHeader {
    char     magic[8];            // "STRIXM5\0"
    uint32_t version;             // 1
    uint32_t layer_id;            // GGUF block id (e.g. 3..37, 40)
    uint32_t latent_dim;          // 768
    uint32_t expert_inter_dim;    // 4096
    uint32_t n_experts;           // 512
    uint32_t top_k;               // 10
    uint32_t up_bits;             // 3 (HTQ3)
    uint32_t down_bits;           // 2 (HTQ2)
    uint32_t expert_stride_bytes; // 2162688 (528 * 4096)
    float    routed_scale;        // 3.1600000858306885f
    float    relu_clamp;          // 16.0f
    uint64_t data_offset;         // 4096
    uint32_t flags;               // bit 0: up_inv_s[latent_dim] present at byte 64
};
#pragma pack(pop)
static_assert(sizeof(StrixMistral5LayerHeader) == 64, "StrixMistral5LayerHeader must be 64 bytes");

/// Validates a STRIXM5 header and payload bounds without touching the filesystem.
/// Returns 0 on success (populating out_hdr if non-null), or negative error code matching strix_m5_open_dir.
int validate_layer_buffer(const uint8_t* buf,
                          size_t buf_size,
                          StrixMistral5LayerHeader* out_hdr,
                          char* err_buf,
                          size_t err_cap);

} // namespace strix::nemochonk

extern "C" {

STRIX_M5_API int strix_m5_open_dir(const char* dir_path, char* err_buf, size_t err_cap);
STRIX_M5_API int strix_m5_has_layer(int layer_id);
STRIX_M5_API void strix_m5_close_all();

/// Evaluates routed ForwardHybrid HTQ3(up)+HTQ2(down) MoE for one NemoChonk block.
/// latent_in:      [n_tokens, 768] row-major floats (post ffn_latent_down)
/// router_logits:  [n_tokens, 512] row-major floats
/// exp_probs_bias: [512] optional floats (may be nullptr)
/// latent_out:     [n_tokens, 768] row-major output floats (before ffn_routed_norm)
STRIX_M5_API void strix_m5_forward_moe_task(
    int layer_id,
    const float* latent_in,
    const float* router_logits,
    const float* exp_probs_bias,
    int n_tokens,
    float* latent_out,
    int ith,
    int nth);

} // extern "C"
