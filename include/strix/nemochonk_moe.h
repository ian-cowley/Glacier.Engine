#pragma once

#include <cstddef>
#include <cstdint>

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
inline constexpr uint64_t kMistral5ExpectedFileBytes =
    kMistral5HeaderBytes + static_cast<uint64_t>(kMistral5NumExperts) * kMistral5ExpertStrideBytes;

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
