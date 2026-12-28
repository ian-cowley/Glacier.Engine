#pragma once

#include "strix/vk_runtime.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace strix {

// ============================================================================
// TQ3 Per-Head Key Mean Centering Helper (zero-cost softmax shift invariance)
// ============================================================================
// For non-QK-Norm models (where softcap == 0 and keys carry large DC bias mu_h),
// subtracting per-head mean mu_h before TQ3 FWHT+Lloyd-Max+QJL removes DC bias
// without changing exact softmax scores (q . (k - mu_h) = q . k - q . mu_h).
// Returns true if centering is recommended (mean norm ratio > min_bias_ratio).
bool compute_tq3_k_mean_per_head(const float* keys,
                                 size_t n_tokens,
                                 size_t n_kv_heads,
                                 size_t head_dim,
                                 std::vector<float>& out_k_mean,
                                 float softcap = 0.0f,
                                 float min_bias_ratio = 0.25f);

// ============================================================================
// ExactBitHead v2 — Certified-Exact Bit-Plane Branch-and-Bound LM Head
// ============================================================================
// Layout per row (M=32 fixed calibration outlier-sink channels + b_hi=4 MSB + FP16-ceil CS_1):
//   - w_hi[V, K/2]   : 4-bit unsigned MSB nibbles (midpoint q_hi = msb * 16 - 120.5)
//   - scales[V, K/32]: exact original Q8_0 IEEE-754 FP16 scales
//   - w_out[V, 32]   : exact original Q8_0 int8 weights for the 32 fixed sink channels
//   - r_i[V]         : FP16 ceiling-rounded ||D_tame||_2 (guaranteed certified upper bound!)
// Achieves ~0.16% survivors on Qwen3-8B Q8_0 (0/32 mismatches, 1.55x faster on Radeon 890M).
struct ExactBitHeadConfig {
    static constexpr uint32_t kNumOutliers = 32u;
    static constexpr uint32_t kBlockSize   = 32u;
};

struct ExactBitHeadResult {
    uint32_t argmax_id    = 0u;
    float    argmax_value = 0.0f;
    uint32_t survivors    = 0u;
    uint32_t seed_id      = 0u;
    bool     valid        = false;
};

// Strict upward-rounding IEEE-754 FP32 -> FP16 conversion (guarantees fp16_to_fp32(ret) >= v for v >= 0).
uint16_t fp32_to_fp16_ceil(float v) noexcept;
float    fp16_to_fp32_exact(uint16_t h) noexcept;

class ExactBitHeadIndex {
public:
    ExactBitHeadIndex() = default;

    // Select top-32 fixed calibration sink channels ranked by mean squared magnitude across hidden states.
    // hidden_states: [n_calib, dim] row-major FP32.
    static std::vector<uint32_t> calibrate_sink_channels(const float* hidden_states,
                                                         size_t n_calib,
                                                         size_t dim,
                                                         uint32_t n_outliers = ExactBitHeadConfig::kNumOutliers);

    // Pack raw GGML Q8_0 weight matrix [vocab, dim] (dim must be a multiple of 32) into ExactBitHead v2 layout.
    // Each Q8_0 block is 34 bytes: uint16_t fp16_scale + int8_t qs[32].
    bool pack_q8_0(const uint8_t* q8_0_weights,
                   uint32_t vocab_size,
                   uint32_t dim,
                   const std::vector<uint32_t>& outlier_idx,
                   std::string* err = nullptr);

    bool valid() const noexcept { return vocab_size_ > 0u && dim_ > 0u && !w_hi_.empty(); }
    uint32_t vocab_size() const noexcept { return vocab_size_; }
    uint32_t dim() const noexcept { return dim_; }
    uint32_t n_blocks() const noexcept { return dim_ / ExactBitHeadConfig::kBlockSize; }

    // Reference exact Q8_0 dot product for a single row.
    float exact_dot_row_cpu(const uint8_t* q8_0_weights, uint32_t row, const float* h) const noexcept;

    // Certified-exact CPU branch-and-bound argmax over raw Q8_0 weights using packed Pass-1 planes.
    ExactBitHeadResult argmax_cpu(const uint8_t* q8_0_weights, const float* h) const;

    const std::vector<uint32_t>& w_hi() const noexcept { return w_hi_; }
    const std::vector<uint16_t>& scales() const noexcept { return scales_; }
    const std::vector<int8_t>&   w_out() const noexcept { return w_out_; }
    const std::vector<uint16_t>& r_i_fp16() const noexcept { return r_i_; }
    const std::vector<uint16_t>& r_whi_fp16() const noexcept { return r_whi_; }
    const std::vector<uint32_t>& outlier_idx() const noexcept { return outlier_idx_; }
    const std::vector<uint32_t>& outlier_blk() const noexcept { return outlier_blk_; }

    size_t pass1_bytes() const noexcept {
        return w_hi_.size() * sizeof(uint32_t) +
               scales_.size() * sizeof(uint16_t) +
               w_out_.size() * sizeof(int8_t) +
               r_i_.size() * sizeof(uint16_t) +
               r_whi_.size() * sizeof(uint16_t);
    }

private:
    uint32_t              vocab_size_ = 0u;
    uint32_t              dim_        = 0u;
    std::vector<uint32_t> outlier_idx_;
    std::vector<uint32_t> outlier_blk_;
    std::vector<uint32_t> w_hi_;   // [V, K/8] (4-bit MSB nibbles, 8 per uint32)
    std::vector<uint16_t> scales_; // [V, K/32] original FP16 scales
    std::vector<int8_t>   w_out_;  // [V, 32] verbatim int8 sink channel weights
    std::vector<uint16_t> r_i_;    // [V] FP16 ceiling-rounded ||D_tame||_2
    std::vector<uint16_t> r_whi_;  // [V] FP16 ceiling-rounded ||W_hi_tame||_2 (certifies Q8_1 x err)
};

// Vulkan 2-pass runtime for ExactBitHead v2 (matches exact_bithead_pass1.comp / exact_bithead_pass2.comp).
class ExactBitHeadVk {
public:
    ExactBitHeadVk() = default;
    ~ExactBitHeadVk();

    ExactBitHeadVk(const ExactBitHeadVk&) = delete;
    ExactBitHeadVk& operator=(const ExactBitHeadVk&) = delete;

    bool init(VkRuntime* rt,
              const ExactBitHeadIndex& index,
              const std::string& shader_dir,
              uint32_t max_survivors = 16384u,
              std::string* err = nullptr);
    void destroy();

    bool valid() const noexcept { return rt_ != nullptr && initialized_; }

    // Execute Pass 1 -> Mode 0 (seed tau) -> Mode 1 (ballot compact) -> Mode 2 (exact Q8_0 survivor eval).
    // Returns certified-exact argmax matching full Q8_0 scan.
    ExactBitHeadResult argmax_q8_0(uint64_t q8_0_weights_bda, const float* h_cpu);

private:
    VkRuntime*        rt_          = nullptr;
    bool              initialized_ = false;
    uint32_t          vocab_size_  = 0u;
    uint32_t          dim_         = 0u;
    uint32_t          n_wg_        = 0u;
    uint32_t          max_surv_    = 16384u;
    std::vector<uint32_t> outlier_idx_;

    VkComputePipeline pipe_p1_{};
    VkComputePipeline pipe_p2_m0_{};
    VkComputePipeline pipe_p2_m1_{};
    VkComputePipeline pipe_p2_m2_{};

    VkBufferRef buf_whi_{};
    VkBufferRef buf_sc_{};
    VkBufferRef buf_wout_{};
    VkBufferRef buf_ri_{};
    VkBufferRef buf_oblk_{};
    VkBufferRef buf_x_{};
    VkBufferRef buf_xtame_{};
    VkBufferRef buf_xout_{};
    VkBufferRef buf_zhi_{};
    VkBufferRef buf_u_{};
    VkBufferRef buf_wg_val_{};
    VkBufferRef buf_wg_id_{};
    VkBufferRef buf_surv_{};
    VkBufferRef buf_meta_{};

    VkCommandBuffer cb_    = VK_NULL_HANDLE;
    VkFence         fence_ = VK_NULL_HANDLE;
};

// Wave 2 ExactBitHead DP4A Vulkan runtime (exact_bithead_pass1_dp4a.comp + exact_bithead_pass2_dp4a.comp).
// Upgrades Pass-1 from FP32 to Q8_1 even/odd dotPacked4x8EXT (1.854x certified-exact on Radeon 890M RADV,
// 0 argmax violations using 2 B/row FP16-ceil r_whi certifying Q8_1 activation error).
class ExactBitHeadDp4aVk {
public:
    ExactBitHeadDp4aVk() = default;
    ~ExactBitHeadDp4aVk();

    ExactBitHeadDp4aVk(const ExactBitHeadDp4aVk&) = delete;
    ExactBitHeadDp4aVk& operator=(const ExactBitHeadDp4aVk&) = delete;

    bool init(VkRuntime* rt,
              const ExactBitHeadIndex& index,
              const std::string& shader_dir,
              uint32_t max_survivors = 16384u,
              std::string* err = nullptr);
    void destroy();

    bool valid() const noexcept { return rt_ != nullptr && initialized_; }

    ExactBitHeadResult argmax_q8_0(uint64_t q8_0_weights_bda, const float* h_cpu);

private:
    VkRuntime*            rt_          = nullptr;
    bool                  initialized_ = false;
    uint32_t              vocab_size_  = 0u;
    uint32_t              dim_         = 0u;
    uint32_t              n_wg_        = 0u;
    uint32_t              max_surv_    = 16384u;
    std::vector<uint32_t> outlier_idx_;

    VkComputePipeline pipe_p1_{};
    VkComputePipeline pipe_p2_m0_{};
    VkComputePipeline pipe_p2_m1_{};
    VkComputePipeline pipe_p2_m2_{};

    VkBufferRef buf_whi_{};
    VkBufferRef buf_sc_{};
    VkBufferRef buf_wout_{};
    VkBufferRef buf_ri_{};
    VkBufferRef buf_rwhi_{};
    VkBufferRef buf_oblk_{};
    VkBufferRef buf_x_{};
    VkBufferRef buf_xqe_{};
    VkBufferRef buf_xqo_{};
    VkBufferRef buf_xds_{};
    VkBufferRef buf_xout_{};
    VkBufferRef buf_u_{};
    VkBufferRef buf_wg_val_{};
    VkBufferRef buf_wg_id_{};
    VkBufferRef buf_surv_{};
    VkBufferRef buf_meta_{};

    VkCommandBuffer cb_    = VK_NULL_HANDLE;
    VkFence         fence_ = VK_NULL_HANDLE;
};

} // namespace strix
