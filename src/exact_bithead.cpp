#include "strix/exact_bithead.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <numeric>

namespace strix {

namespace {

#pragma pack(push, 1)
struct PcExactPass1 {
    uint64_t whi_addr;
    uint64_t sc_addr;
    uint64_t wout_addr;
    uint64_t ri_addr;
    uint64_t xtame_addr;
    uint64_t xout_addr;
    uint64_t oblk_addr;
    uint64_t zhi_addr;
    uint64_t u_addr;
    uint64_t wg_val_addr;
    uint64_t wg_id_addr;
    float    h_tame_norm;
    uint32_t K;
    uint32_t N;
};

struct PcExactPass1Dp4a {
    uint64_t whi_addr;
    uint64_t sc_addr;
    uint64_t wout_addr;
    uint64_t ri_addr;
    uint64_t rwhi_addr;
    uint64_t xqe_addr;
    uint64_t xqo_addr;
    uint64_t xds_addr;
    uint64_t xout_addr;
    uint64_t oblk_addr;
    uint64_t u_addr;
    uint64_t wg_val_addr;
    uint64_t wg_id_addr;
    float    h_tame_norm;
    float    h_err_norm;
    uint32_t K;
    uint32_t N;
};

struct PcExactPass2 {
    uint64_t w_addr;
    uint64_t x_addr;
    uint64_t u_addr;
    uint64_t wg_val_addr;
    uint64_t wg_id_addr;
    uint64_t surv_addr;
    uint64_t meta_addr;
    uint32_t K;
    uint32_t N;
    uint32_t n_wg;
    uint32_t max_surv;
};
#pragma pack(pop)

static_assert(sizeof(PcExactPass1) == 100, "PcExactPass1 must match exact_bithead_pass1.comp");
static_assert(sizeof(PcExactPass1Dp4a) == 120, "PcExactPass1Dp4a must match exact_bithead_pass1_dp4a.comp");
static_assert(sizeof(PcExactPass2) == 72, "PcExactPass2 must match exact_bithead_pass2.comp");

inline uint16_t float_to_half_rn(float f) noexcept {
    uint32_t x = 0;
    std::memcpy(&x, &f, 4);
    uint32_t sign = (x >> 16) & 0x8000u;
    int32_t exp = static_cast<int32_t>((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = x & 0x7FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return static_cast<uint16_t>(sign);
        mant |= 0x800000u;
        uint32_t shift = static_cast<uint32_t>(14 - exp);
        uint32_t round = (mant >> (shift - 1)) & 1u;
        return static_cast<uint16_t>(sign | ((mant >> shift) + round));
    }
    if (exp >= 31) {
        return static_cast<uint16_t>(sign | 0x7BFFu);
    }
    uint32_t h = sign | (static_cast<uint32_t>(exp) << 10) | (mant >> 13);
    if ((mant & 0x1FFFu) >= 0x1000u) h += 1u;
    return static_cast<uint16_t>(h);
}

inline uint32_t q8_to_msb4(int8_t q) noexcept {
    const int v = static_cast<int>(q) + 128; // [0..255]
    return static_cast<uint32_t>(std::clamp(v >> 4, 0, 15));
}

inline float msb4_midpoint(uint32_t msb) noexcept {
    return static_cast<float>(msb) * 16.0f - 120.5f;
}

} // namespace

float fp16_to_fp32_exact(uint16_t h) noexcept {
    const uint32_t sign = (static_cast<uint32_t>(h) & 0x8000u) << 16;
    const uint32_t exp  = (static_cast<uint32_t>(h) >> 10) & 0x1Fu;
    const uint32_t mant = static_cast<uint32_t>(h) & 0x3FFu;
    uint32_t out = 0u;
    if (exp == 0u) {
        if (mant == 0u) {
            out = sign;
        } else {
            uint32_t m = mant;
            int32_t e = -14;
            while ((m & 0x400u) == 0u) { m <<= 1; --e; }
            m &= 0x3FFu;
            out = sign | (static_cast<uint32_t>(e + 127) << 23) | (m << 13);
        }
    } else if (exp == 31u) {
        out = sign | 0x7F800000u | (mant << 13);
    } else {
        out = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &out, 4);
    return f;
}

uint16_t fp32_to_fp16_ceil(float v) noexcept {
    if (!std::isfinite(v) || v <= 0.0f) return 0u;
    if (v >= 65504.0f) return 0x7BFFu;
    uint16_t h = float_to_half_rn(v);
    if (fp16_to_fp32_exact(h) < v && h < 0x7BFFu) {
        ++h;
    }
    return h;
}

bool compute_tq3_k_mean_per_head(const float* keys,
                                 size_t n_tokens,
                                 size_t n_kv_heads,
                                 size_t head_dim,
                                 std::vector<float>& out_k_mean,
                                 float softcap,
                                 float min_bias_ratio) {
    out_k_mean.assign(n_kv_heads * head_dim, 0.0f);
    if (!keys || n_tokens == 0 || n_kv_heads == 0 || head_dim == 0) return false;
    // Softmax shift-invariance requires linear logits (softcap == 0);
    // QK-Norm models with softcap > 0 (e.g. Gemma 4) skip centering to keep exact parity.
    if (softcap > 0.0f) return false;

    double sum_mean_sq = 0.0;
    double sum_rms_sq  = 0.0;
    for (size_t h = 0; h < n_kv_heads; ++h) {
        for (size_t d = 0; d < head_dim; ++d) {
            double s = 0.0;
            double s2 = 0.0;
            for (size_t t = 0; t < n_tokens; ++t) {
                const double x = static_cast<double>(keys[(t * n_kv_heads + h) * head_dim + d]);
                s += x;
                s2 += x * x;
            }
            const double m = s / static_cast<double>(n_tokens);
            out_k_mean[h * head_dim + d] = static_cast<float>(m);
            sum_mean_sq += m * m;
            sum_rms_sq += s2 / static_cast<double>(n_tokens);
        }
    }
    const double mean_norm = std::sqrt(sum_mean_sq / static_cast<double>(n_kv_heads * head_dim));
    const double total_rms = std::sqrt(sum_rms_sq / static_cast<double>(n_kv_heads * head_dim));
    return total_rms > 1e-9 && (mean_norm / total_rms) >= static_cast<double>(min_bias_ratio);
}

std::vector<uint32_t> ExactBitHeadIndex::calibrate_sink_channels(const float* hidden_states,
                                                                 size_t n_calib,
                                                                 size_t dim,
                                                                 uint32_t n_outliers) {
    std::vector<uint32_t> idx;
    if (!hidden_states || n_calib == 0 || dim == 0 || n_outliers == 0) return idx;
    const uint32_t m = std::min<uint32_t>(n_outliers, static_cast<uint32_t>(dim));
    std::vector<double> energy(dim, 0.0);
    for (size_t t = 0; t < n_calib; ++t) {
        const float* row = hidden_states + t * dim;
        for (size_t d = 0; d < dim; ++d) {
            const double v = static_cast<double>(row[d]);
            energy[d] += v * v;
        }
    }
    std::vector<uint32_t> order(dim);
    std::iota(order.begin(), order.end(), 0u);
    std::partial_sort(order.begin(), order.begin() + m, order.end(),
                      [&](uint32_t a, uint32_t b) {
                          return energy[a] != energy[b] ? (energy[a] > energy[b]) : (a < b);
                      });
    idx.assign(order.begin(), order.begin() + m);
    return idx;
}

bool ExactBitHeadIndex::pack_q8_0(const uint8_t* q8_0_weights,
                                  uint32_t vocab_size,
                                  uint32_t dim,
                                  const std::vector<uint32_t>& outlier_idx,
                                  std::string* err) {
    if (!q8_0_weights || vocab_size == 0u || dim == 0u || (dim % ExactBitHeadConfig::kBlockSize) != 0u) {
        if (err) *err = "Invalid Q8_0 geometry for ExactBitHeadIndex";
        return false;
    }
    if (outlier_idx.size() != ExactBitHeadConfig::kNumOutliers) {
        if (err) *err = "ExactBitHeadIndex requires exactly 32 outlier channel indices";
        return false;
    }
    std::vector<uint8_t> is_outlier(dim, 0u);
    for (uint32_t c : outlier_idx) {
        if (c >= dim) {
            if (err) *err = "Outlier channel index out of bounds";
            return false;
        }
        if (is_outlier[c]) {
            if (err) *err = "Duplicate outlier channel index in ExactBitHeadIndex::pack_q8_0";
            return false;
        }
        is_outlier[c] = 1u;
    }

    vocab_size_  = vocab_size;
    dim_         = dim;
    outlier_idx_ = outlier_idx;
    outlier_blk_.resize(ExactBitHeadConfig::kNumOutliers);
    for (uint32_t m = 0; m < ExactBitHeadConfig::kNumOutliers; ++m) {
        outlier_blk_[m] = outlier_idx_[m] / ExactBitHeadConfig::kBlockSize;
    }

    const uint32_t nb32 = dim / ExactBitHeadConfig::kBlockSize;
    const uint32_t k8   = dim / 8u;
    const size_t row_bytes = static_cast<size_t>(nb32) * 34ULL;

    w_hi_.assign(static_cast<size_t>(vocab_size) * k8, 0u);
    scales_.assign(static_cast<size_t>(vocab_size) * nb32, 0u);
    w_out_.assign(static_cast<size_t>(vocab_size) * ExactBitHeadConfig::kNumOutliers, 0);
    r_i_.assign(vocab_size, 0u);
    r_whi_.assign(vocab_size, 0u);

    for (uint32_t row = 0; row < vocab_size; ++row) {
        const uint8_t* rp = q8_0_weights + static_cast<size_t>(row) * row_bytes;
        uint32_t* wh = w_hi_.data() + static_cast<size_t>(row) * k8;
        uint16_t* sc = scales_.data() + static_cast<size_t>(row) * nb32;
        int8_t*   wo = w_out_.data() + static_cast<size_t>(row) * ExactBitHeadConfig::kNumOutliers;

        double res_sq = 0.0;
        double whi_sq = 0.0;
        for (uint32_t blk = 0; blk < nb32; ++blk) {
            const uint8_t* bp = rp + static_cast<size_t>(blk) * 34ULL;
            uint16_t d16 = 0u;
            std::memcpy(&d16, bp, 2);
            sc[blk] = d16;
            const float d = fp16_to_fp32_exact(d16);
            const auto* qs = reinterpret_cast<const int8_t*>(bp + 2);

            for (uint32_t j = 0; j < 32u; ++j) {
                const uint32_t col = blk * 32u + j;
                const uint32_t msb = q8_to_msb4(qs[j]);
                const uint32_t word_idx = (blk * 4u) + (j >> 3);
                const uint32_t shift    = (j & 7u) * 4u;
                wh[word_idx] |= (msb << shift);
                if (!is_outlier[col]) {
                    const double qhi = static_cast<double>(msb4_midpoint(msb));
                    const double err_w = static_cast<double>(d) * (static_cast<double>(qs[j]) - qhi);
                    const double hi_w  = static_cast<double>(d) * qhi;
                    res_sq += err_w * err_w;
                    whi_sq += hi_w * hi_w;
                }
            }
        }
        for (uint32_t m = 0; m < ExactBitHeadConfig::kNumOutliers; ++m) {
            const uint32_t col = outlier_idx_[m];
            const uint32_t blk = col / 32u;
            const uint32_t j   = col & 31u;
            const uint8_t* bp  = rp + static_cast<size_t>(blk) * 34ULL;
            wo[m] = reinterpret_cast<const int8_t*>(bp + 2)[j];
        }
        // Strict upward FP16 ceiling guarantees certified upper bounds ||D_tame||_2 <= r_i and ||W_hi_tame||_2 <= r_whi.
        r_i_[row]   = fp32_to_fp16_ceil(static_cast<float>(std::sqrt(res_sq)) * 1.0001f);
        r_whi_[row] = fp32_to_fp16_ceil(static_cast<float>(std::sqrt(whi_sq)) * 1.0001f);
    }
    return true;
}

float ExactBitHeadIndex::exact_dot_row_cpu(const uint8_t* q8_0_weights, uint32_t row, const float* h) const noexcept {
    const uint32_t nb32 = dim_ / 32u;
    const uint8_t* rp = q8_0_weights + static_cast<size_t>(row) * static_cast<size_t>(nb32) * 34ULL;
    float acc = 0.0f;
    for (uint32_t blk = 0; blk < nb32; ++blk) {
        const uint8_t* bp = rp + static_cast<size_t>(blk) * 34ULL;
        uint16_t d16 = 0u;
        std::memcpy(&d16, bp, 2);
        const float d = fp16_to_fp32_exact(d16);
        const auto* qs = reinterpret_cast<const int8_t*>(bp + 2);
        const float* hb = h + static_cast<size_t>(blk) * 32ULL;
        float s = 0.0f;
        for (uint32_t j = 0; j < 32u; ++j) s += static_cast<float>(qs[j]) * hb[j];
        acc += d * s;
    }
    return acc;
}

ExactBitHeadResult ExactBitHeadIndex::argmax_cpu(const uint8_t* q8_0_weights, const float* h) const {
    ExactBitHeadResult res{};
    if (!valid() || !q8_0_weights || !h) return res;

    std::vector<float> x_tame(h, h + dim_);
    std::vector<float> x_out(ExactBitHeadConfig::kNumOutliers, 0.0f);
    for (uint32_t m = 0; m < ExactBitHeadConfig::kNumOutliers; ++m) {
        x_out[m] = h[outlier_idx_[m]];
        x_tame[outlier_idx_[m]] = 0.0f;
    }
    double norm_sq = 0.0;
    for (float v : x_tame) norm_sq += static_cast<double>(v) * static_cast<double>(v);
    const float h_tame_norm = static_cast<float>(std::sqrt(norm_sq));

    const uint32_t nb32 = dim_ / 32u;
    const uint32_t k8   = dim_ / 8u;
    std::vector<float> z_hi(vocab_size_, 0.0f);
    std::vector<float> ub(vocab_size_, 0.0f);

    uint32_t seed_id = 0u;
    float best_zhi = -std::numeric_limits<float>::infinity();

    for (uint32_t row = 0; row < vocab_size_; ++row) {
        const uint32_t* wh = w_hi_.data() + static_cast<size_t>(row) * k8;
        const uint16_t* sc = scales_.data() + static_cast<size_t>(row) * nb32;
        const int8_t*   wo = w_out_.data() + static_cast<size_t>(row) * ExactBitHeadConfig::kNumOutliers;
        float acc = 0.0f;
        for (uint32_t blk = 0; blk < nb32; ++blk) {
            const float d = fp16_to_fp32_exact(sc[blk]);
            const float* xb = x_tame.data() + static_cast<size_t>(blk) * 32ULL;
            float s = 0.0f;
            for (uint32_t w = 0; w < 4u; ++w) {
                const uint32_t pk = wh[blk * 4u + w];
                for (uint32_t j = 0; j < 8u; ++j) {
                    const uint32_t msb = (pk >> (j * 4u)) & 15u;
                    s += msb4_midpoint(msb) * xb[w * 8u + j];
                }
            }
            acc += d * s;
        }
        for (uint32_t m = 0; m < ExactBitHeadConfig::kNumOutliers; ++m) {
            const float od = fp16_to_fp32_exact(sc[outlier_blk_[m]]);
            acc += od * static_cast<float>(wo[m]) * x_out[m];
        }
        z_hi[row] = acc;
        const float ri = fp16_to_fp32_exact(r_i_[row]);
        ub[row] = acc + ri * h_tame_norm * 1.00001f + 0.0001f;
        if (acc > best_zhi) {
            best_zhi = acc;
            seed_id = row;
        }
    }

    float best_val = exact_dot_row_cpu(q8_0_weights, seed_id, h);
    uint32_t best_id = seed_id;
    uint32_t survivors = 0u;

    for (uint32_t row = 0; row < vocab_size_; ++row) {
        if (ub[row] >= best_val) {
            ++survivors;
            const float z = exact_dot_row_cpu(q8_0_weights, row, h);
            if (z > best_val || (z == best_val && row < best_id)) {
                best_val = z;
                best_id = row;
            }
        }
    }
    res.argmax_id    = best_id;
    res.argmax_value = best_val;
    res.survivors    = survivors;
    res.seed_id      = seed_id;
    res.valid        = true;
    return res;
}

// ============================================================================
// ExactBitHeadVk — 2-Pass Certified-Exact Vulkan Dispatch
// ============================================================================
ExactBitHeadVk::~ExactBitHeadVk() {
    destroy();
}

void ExactBitHeadVk::destroy() {
    if (!rt_) return;
    rt_->destroy_pipeline(pipe_p1_);
    rt_->destroy_pipeline(pipe_p2_m0_);
    rt_->destroy_pipeline(pipe_p2_m1_);
    rt_->destroy_pipeline(pipe_p2_m2_);
    rt_->free_buffer(buf_whi_);
    rt_->free_buffer(buf_sc_);
    rt_->free_buffer(buf_wout_);
    rt_->free_buffer(buf_ri_);
    rt_->free_buffer(buf_oblk_);
    rt_->free_buffer(buf_x_);
    rt_->free_buffer(buf_xtame_);
    rt_->free_buffer(buf_xout_);
    rt_->free_buffer(buf_zhi_);
    rt_->free_buffer(buf_u_);
    rt_->free_buffer(buf_wg_val_);
    rt_->free_buffer(buf_wg_id_);
    rt_->free_buffer(buf_surv_);
    rt_->free_buffer(buf_meta_);
    if (cb_ != VK_NULL_HANDLE) { rt_->free_command_buffer(cb_); cb_ = VK_NULL_HANDLE; }
    if (fence_ != VK_NULL_HANDLE) { rt_->destroy_fence(fence_); fence_ = VK_NULL_HANDLE; }
    initialized_ = false;
    rt_ = nullptr;
}

bool ExactBitHeadVk::init(VkRuntime* rt,
                          const ExactBitHeadIndex& index,
                          const std::string& shader_dir,
                          uint32_t max_survivors,
                          std::string* err) {
#if !STRIX_HAS_VULKAN
    (void)rt; (void)index; (void)shader_dir; (void)max_survivors;
    if (err) *err = "Vulkan disabled at compile time";
    return false;
#else
    if (!rt || !index.valid()) {
        if (err) *err = "ExactBitHeadVk::init requires valid VkRuntime and ExactBitHeadIndex";
        return false;
    }
    destroy();
    rt_          = rt;
    vocab_size_  = index.vocab_size();
    dim_         = index.dim();
    n_wg_        = (vocab_size_ + 3u) / 4u;
    max_surv_    = std::max<uint32_t>(1024u, max_survivors);
    outlier_idx_ = index.outlier_idx();

    pipe_p1_    = rt_->create_pipeline_from_file(shader_dir + "/exact_bithead_pass1.spv", sizeof(PcExactPass1), 32, {}, err);
    pipe_p2_m0_ = rt_->create_pipeline_from_file(shader_dir + "/exact_bithead_pass2.spv", sizeof(PcExactPass2), 32, {{0, 0u}}, err);
    pipe_p2_m1_ = rt_->create_pipeline_from_file(shader_dir + "/exact_bithead_pass2.spv", sizeof(PcExactPass2), 32, {{0, 1u}}, err);
    pipe_p2_m2_ = rt_->create_pipeline_from_file(shader_dir + "/exact_bithead_pass2.spv", sizeof(PcExactPass2), 32, {{0, 2u}}, err);
    if (!pipe_p1_.valid() || !pipe_p2_m0_.valid() || !pipe_p2_m1_.valid() || !pipe_p2_m2_.valid()) {
        destroy();
        return false;
    }

    auto alloc_up = [&](VkBufferRef& b, const void* src, size_t nbytes, bool host_cached) -> bool {
        b = rt_->alloc_buffer(nbytes, host_cached, false);
        if (!b.valid()) return false;
        return src ? rt_->upload_to_buffer(b, src, nbytes, 0) : rt_->zero_buffer(b);
    };

    const bool ok =
        alloc_up(buf_whi_,  index.w_hi().data(),       index.w_hi().size() * sizeof(uint32_t), false) &&
        alloc_up(buf_sc_,   index.scales().data(),     index.scales().size() * sizeof(uint16_t), false) &&
        alloc_up(buf_wout_, index.w_out().data(),      index.w_out().size() * sizeof(int8_t), false) &&
        alloc_up(buf_ri_,   index.r_i_fp16().data(),   index.r_i_fp16().size() * sizeof(uint16_t), false) &&
        alloc_up(buf_oblk_, index.outlier_blk().data(),index.outlier_blk().size() * sizeof(uint32_t), false) &&
        alloc_up(buf_x_,    nullptr, static_cast<size_t>(dim_) * sizeof(float), false) &&
        alloc_up(buf_xtame_,nullptr, static_cast<size_t>(dim_) * sizeof(float), false) &&
        alloc_up(buf_xout_, nullptr, ExactBitHeadConfig::kNumOutliers * sizeof(float), false) &&
        alloc_up(buf_zhi_,  nullptr, static_cast<size_t>(vocab_size_) * sizeof(float), false) &&
        alloc_up(buf_u_,    nullptr, static_cast<size_t>(vocab_size_) * sizeof(float), false) &&
        alloc_up(buf_wg_val_, nullptr, static_cast<size_t>(n_wg_) * sizeof(float), false) &&
        alloc_up(buf_wg_id_,  nullptr, static_cast<size_t>(n_wg_) * sizeof(uint32_t), false) &&
        alloc_up(buf_surv_,   nullptr, static_cast<size_t>(max_surv_) * 2ULL * sizeof(uint32_t), true) &&
        alloc_up(buf_meta_,   nullptr, 16ULL * sizeof(uint32_t), true);
    if (!ok) {
        if (err) *err = "ExactBitHeadVk buffer allocation failed";
        destroy();
        return false;
    }

    cb_    = rt_->alloc_command_buffer();
    fence_ = rt_->create_fence(false);
    if (cb_ == VK_NULL_HANDLE || fence_ == VK_NULL_HANDLE) {
        if (err) *err = "ExactBitHeadVk command buffer/fence allocation failed";
        destroy();
        return false;
    }
    initialized_ = true;
    return true;
#endif
}

ExactBitHeadResult ExactBitHeadVk::argmax_q8_0(uint64_t q8_0_weights_bda, const float* h_cpu) {
    ExactBitHeadResult res{};
#if STRIX_HAS_VULKAN
    if (!valid() || q8_0_weights_bda == 0ULL || !h_cpu) return res;

    std::vector<float> x_tame(h_cpu, h_cpu + dim_);
    float x_out[ExactBitHeadConfig::kNumOutliers]{};
    for (uint32_t m = 0; m < ExactBitHeadConfig::kNumOutliers; ++m) {
        x_out[m] = h_cpu[outlier_idx_[m]];
        x_tame[outlier_idx_[m]] = 0.0f;
    }
    double norm_sq = 0.0;
    for (float v : x_tame) norm_sq += static_cast<double>(v) * static_cast<double>(v);
    const float h_tame_norm = static_cast<float>(std::sqrt(norm_sq));

    rt_->upload_to_buffer(buf_x_, h_cpu, static_cast<size_t>(dim_) * sizeof(float), 0);
    rt_->upload_to_buffer(buf_xtame_, x_tame.data(), static_cast<size_t>(dim_) * sizeof(float), 0);
    rt_->upload_to_buffer(buf_xout_, x_out, sizeof(x_out), 0);

    const uint32_t gx_p1 = std::min<uint32_t>(n_wg_, 65535u);
    const uint32_t gy_p1 = (n_wg_ + gx_p1 - 1u) / gx_p1;
    const PcExactPass1 pc1{
        buf_whi_.bda, buf_sc_.bda, buf_wout_.bda, buf_ri_.bda,
        buf_xtame_.bda, buf_xout_.bda, buf_oblk_.bda,
        buf_zhi_.bda, buf_u_.bda, buf_wg_val_.bda, buf_wg_id_.bda,
        h_tame_norm, dim_, vocab_size_
    };
    const PcExactPass2 pc2{
        q8_0_weights_bda, buf_x_.bda, buf_u_.bda,
        buf_wg_val_.bda, buf_wg_id_.bda, buf_surv_.bda, buf_meta_.bda,
        dim_, vocab_size_, n_wg_, max_surv_
    };

    rt_->begin_cmd(cb_, true);
    rt_->cmd_dispatch(cb_, pipe_p1_, &pc1, sizeof(pc1), gx_p1, gy_p1, 1u);
    rt_->cmd_barrier_compute(cb_);
    rt_->cmd_dispatch(cb_, pipe_p2_m0_, &pc2, sizeof(pc2), 1u, 1u, 1u);
    rt_->cmd_barrier_compute(cb_);
    rt_->cmd_dispatch(cb_, pipe_p2_m1_, &pc2, sizeof(pc2), (vocab_size_ + 127u) / 128u, 1u, 1u);
    rt_->cmd_barrier_compute(cb_);
    rt_->cmd_dispatch(cb_, pipe_p2_m2_, &pc2, sizeof(pc2), 256u, 1u, 1u);
    rt_->cmd_barrier_host_read(cb_);
    rt_->end_cmd(cb_);
    rt_->submit_and_wait(cb_, fence_);

    if (!buf_meta_.host_ptr || !buf_surv_.host_ptr) {
        res.valid = false;
        return res;
    }
    const auto* meta = static_cast<const uint32_t*>(buf_meta_.host_ptr);
    const uint32_t seed_id = meta[3];
    float seed_val = 0.0f;
    std::memcpy(&seed_val, &meta[0], 4);
    res.survivors = meta[1];
    res.seed_id   = seed_id;
    // Fail closed if survivor buffer overflowed so we never break certified-exact argmax guarantee.
    if (meta[1] > max_surv_) {
        res.valid = false;
        return res;
    }
    const uint32_t n_surv = meta[1];

    if (!std::isfinite(seed_val)) {
        res.valid = false;
        return res;
    }
    uint32_t best_id  = seed_id;
    float    best_val = seed_val;
    const auto* surv_ids  = static_cast<const uint32_t*>(buf_surv_.host_ptr);
    const auto* surv_vals = reinterpret_cast<const float*>(surv_ids + max_surv_);
    for (uint32_t i = 0; i < n_surv; ++i) {
        const float z = surv_vals[i];
        if (!std::isfinite(z)) {
            res.valid = false;
            return res;
        }
        const uint32_t id = surv_ids[i];
        if (z > best_val || (z == best_val && id < best_id)) {
            best_val = z;
            best_id = id;
        }
    }
    if (!std::isfinite(best_val)) {
        res.valid = false;
        return res;
    }
    res.argmax_id    = best_id;
    res.argmax_value = best_val;
    res.valid        = true;
#else
    (void)q8_0_weights_bda; (void)h_cpu;
#endif
    return res;
}

// ============================================================================
// ExactBitHeadDp4aVk — Wave 2 Certified-Exact DP4A Vulkan Dispatch (1.854x)
// ============================================================================
ExactBitHeadDp4aVk::~ExactBitHeadDp4aVk() {
    destroy();
}

void ExactBitHeadDp4aVk::destroy() {
    if (!rt_) return;
    rt_->destroy_pipeline(pipe_p1_);
    rt_->destroy_pipeline(pipe_p2_m0_);
    rt_->destroy_pipeline(pipe_p2_m1_);
    rt_->destroy_pipeline(pipe_p2_m2_);
    rt_->free_buffer(buf_whi_);
    rt_->free_buffer(buf_sc_);
    rt_->free_buffer(buf_wout_);
    rt_->free_buffer(buf_ri_);
    rt_->free_buffer(buf_rwhi_);
    rt_->free_buffer(buf_oblk_);
    rt_->free_buffer(buf_x_);
    rt_->free_buffer(buf_xqe_);
    rt_->free_buffer(buf_xqo_);
    rt_->free_buffer(buf_xds_);
    rt_->free_buffer(buf_xout_);
    rt_->free_buffer(buf_u_);
    rt_->free_buffer(buf_wg_val_);
    rt_->free_buffer(buf_wg_id_);
    rt_->free_buffer(buf_surv_);
    rt_->free_buffer(buf_meta_);
    if (cb_ != VK_NULL_HANDLE) { rt_->free_command_buffer(cb_); cb_ = VK_NULL_HANDLE; }
    if (fence_ != VK_NULL_HANDLE) { rt_->destroy_fence(fence_); fence_ = VK_NULL_HANDLE; }
    initialized_ = false;
    rt_ = nullptr;
}

bool ExactBitHeadDp4aVk::init(VkRuntime* rt,
                              const ExactBitHeadIndex& index,
                              const std::string& shader_dir,
                              uint32_t max_survivors,
                              std::string* err) {
#if !STRIX_HAS_VULKAN
    (void)rt; (void)index; (void)shader_dir; (void)max_survivors;
    if (err) *err = "Vulkan disabled at compile time";
    return false;
#else
    if (!rt || !index.valid() || !rt->caps().has_dp4a) {
        if (err) *err = "ExactBitHeadDp4aVk requires valid VkRuntime (with DP4A) and ExactBitHeadIndex";
        return false;
    }
    destroy();
    rt_          = rt;
    vocab_size_  = index.vocab_size();
    dim_         = index.dim();
    n_wg_        = (vocab_size_ + 3u) / 4u;
    max_surv_    = std::max<uint32_t>(1024u, max_survivors);
    outlier_idx_ = index.outlier_idx();

    pipe_p1_    = rt_->create_pipeline_from_file(shader_dir + "/exact_bithead_pass1_dp4a.spv", sizeof(PcExactPass1Dp4a), 32, {}, err);
    pipe_p2_m0_ = rt_->create_pipeline_from_file(shader_dir + "/exact_bithead_pass2_dp4a.spv", sizeof(PcExactPass2),     32, {{0, 0u}}, err);
    pipe_p2_m1_ = rt_->create_pipeline_from_file(shader_dir + "/exact_bithead_pass2_dp4a.spv", sizeof(PcExactPass2),     32, {{0, 1u}}, err);
    pipe_p2_m2_ = rt_->create_pipeline_from_file(shader_dir + "/exact_bithead_pass2_dp4a.spv", sizeof(PcExactPass2),     32, {{0, 2u}}, err);
    if (!pipe_p1_.valid() || !pipe_p2_m0_.valid() || !pipe_p2_m1_.valid() || !pipe_p2_m2_.valid()) {
        destroy();
        return false;
    }

    const uint32_t nb32 = dim_ / ExactBitHeadConfig::kBlockSize;
    auto alloc_up = [&](VkBufferRef& b, const void* src, size_t nbytes, bool host_cached) -> bool {
        b = rt_->alloc_buffer(nbytes, host_cached, false);
        if (!b.valid()) return false;
        return src ? rt_->upload_to_buffer(b, src, nbytes, 0) : rt_->zero_buffer(b);
    };

    const bool ok =
        alloc_up(buf_whi_,  index.w_hi().data(),        index.w_hi().size() * sizeof(uint32_t), false) &&
        alloc_up(buf_sc_,   index.scales().data(),      index.scales().size() * sizeof(uint16_t), false) &&
        alloc_up(buf_wout_, index.w_out().data(),       index.w_out().size() * sizeof(int8_t), false) &&
        alloc_up(buf_ri_,   index.r_i_fp16().data(),    index.r_i_fp16().size() * sizeof(uint16_t), false) &&
        alloc_up(buf_rwhi_, index.r_whi_fp16().data(),  index.r_whi_fp16().size() * sizeof(uint16_t), false) &&
        alloc_up(buf_oblk_, index.outlier_blk().data(), index.outlier_blk().size() * sizeof(uint32_t), false) &&
        alloc_up(buf_x_,    nullptr, static_cast<size_t>(dim_) * sizeof(float), false) &&
        alloc_up(buf_xqe_,  nullptr, static_cast<size_t>(nb32) * 4ULL * sizeof(int32_t), false) &&
        alloc_up(buf_xqo_,  nullptr, static_cast<size_t>(nb32) * 4ULL * sizeof(int32_t), false) &&
        alloc_up(buf_xds_,  nullptr, static_cast<size_t>(nb32) * 2ULL * sizeof(float), false) &&
        alloc_up(buf_xout_, nullptr, ExactBitHeadConfig::kNumOutliers * sizeof(float), false) &&
        alloc_up(buf_u_,    nullptr, static_cast<size_t>(vocab_size_) * sizeof(float), false) &&
        alloc_up(buf_wg_val_, nullptr, static_cast<size_t>(n_wg_) * sizeof(float), false) &&
        alloc_up(buf_wg_id_,  nullptr, static_cast<size_t>(n_wg_) * sizeof(uint32_t), false) &&
        alloc_up(buf_surv_,   nullptr, static_cast<size_t>(max_surv_) * 2ULL * sizeof(uint32_t), true) &&
        alloc_up(buf_meta_,   nullptr, 16ULL * sizeof(uint32_t), true);
    if (!ok) {
        if (err) *err = "ExactBitHeadDp4aVk buffer allocation failed";
        destroy();
        return false;
    }

    cb_    = rt_->alloc_command_buffer();
    fence_ = rt_->create_fence(false);
    if (cb_ == VK_NULL_HANDLE || fence_ == VK_NULL_HANDLE) {
        if (err) *err = "ExactBitHeadDp4aVk command buffer/fence allocation failed";
        destroy();
        return false;
    }
    initialized_ = true;
    return true;
#endif
}

ExactBitHeadResult ExactBitHeadDp4aVk::argmax_q8_0(uint64_t q8_0_weights_bda, const float* h_cpu) {
    ExactBitHeadResult res{};
#if STRIX_HAS_VULKAN
    if (!valid() || q8_0_weights_bda == 0ULL || !h_cpu) return res;

    // Fail-closed: reject non-finite activations before Q8_1 quantization
    for (uint32_t i = 0; i < dim_; ++i) {
        if (!std::isfinite(h_cpu[i])) return res;
    }

    std::vector<float> x_tame(h_cpu, h_cpu + dim_);
    float x_out[ExactBitHeadConfig::kNumOutliers]{};
    for (uint32_t m = 0; m < ExactBitHeadConfig::kNumOutliers; ++m) {
        x_out[m] = h_cpu[outlier_idx_[m]];
        x_tame[outlier_idx_[m]] = 0.0f;
    }

    // Pre-quantize tame hidden state into even/odd Q8_1 packed int8x4 + certify ||x_tame - x_hat||_2
    const uint32_t nb32 = dim_ / ExactBitHeadConfig::kBlockSize;
    std::vector<uint32_t> xqe(static_cast<size_t>(nb32) * 4ULL, 0u);
    std::vector<uint32_t> xqo(static_cast<size_t>(nb32) * 4ULL, 0u);
    std::vector<float>    xds(static_cast<size_t>(nb32) * 2ULL, 0.0f);
    double tame_norm_sq = 0.0;
    double err_norm_sq  = 0.0;
    for (uint32_t blk = 0; blk < nb32; ++blk) {
        const float* xb = x_tame.data() + static_cast<size_t>(blk) * 32ULL;
        float mx = 0.0f;
        for (uint32_t j = 0; j < 32u; ++j) {
            const float a = std::fabs(xb[j]);
            if (a > mx) mx = a;
            tame_norm_sq += static_cast<double>(xb[j]) * static_cast<double>(xb[j]);
        }
        const float xd     = mx / 127.0f;
        const float inv_xd = (mx > 0.0f) ? (127.0f / mx) : 0.0f;
        int32_t sum_xq = 0;
        for (uint32_t w = 0; w < 4u; ++w) {
            uint32_t pe = 0u, po = 0u;
            for (uint32_t p = 0; p < 4u; ++p) {
                const float vf_e = xb[w * 8u + p * 2u];
                const float vf_o = xb[w * 8u + p * 2u + 1u];
                const int qe = std::clamp(static_cast<int>(std::rint(vf_e * inv_xd)), -127, 127);
                const int qo = std::clamp(static_cast<int>(std::rint(vf_o * inv_xd)), -127, 127);
                sum_xq += qe + qo;
                const double de = static_cast<double>(vf_e) - static_cast<double>(qe) * static_cast<double>(xd);
                const double do_ = static_cast<double>(vf_o) - static_cast<double>(qo) * static_cast<double>(xd);
                err_norm_sq += de * de + do_ * do_;
                pe |= (static_cast<uint32_t>(qe & 0xFF) << (p * 8u));
                po |= (static_cast<uint32_t>(qo & 0xFF) << (p * 8u));
            }
            xqe[static_cast<size_t>(blk) * 4ULL + w] = pe;
            xqo[static_cast<size_t>(blk) * 4ULL + w] = po;
        }
        xds[static_cast<size_t>(blk) * 2ULL + 0ULL] = xd * 16.0f;
        xds[static_cast<size_t>(blk) * 2ULL + 1ULL] = xd * (-120.5f) * static_cast<float>(sum_xq);
    }

    const float h_tame_norm = static_cast<float>(std::sqrt(tame_norm_sq));
    const float h_err_norm  = static_cast<float>(std::sqrt(err_norm_sq));

    rt_->upload_to_buffer(buf_x_,    h_cpu,      static_cast<size_t>(dim_) * sizeof(float), 0);
    rt_->upload_to_buffer(buf_xqe_,  xqe.data(), xqe.size() * sizeof(uint32_t), 0);
    rt_->upload_to_buffer(buf_xqo_,  xqo.data(), xqo.size() * sizeof(uint32_t), 0);
    rt_->upload_to_buffer(buf_xds_,  xds.data(), xds.size() * sizeof(float), 0);
    rt_->upload_to_buffer(buf_xout_, x_out,      sizeof(x_out), 0);

    const uint32_t gx_p1 = std::min<uint32_t>(n_wg_, 65535u);
    const uint32_t gy_p1 = (n_wg_ + gx_p1 - 1u) / gx_p1;
    const PcExactPass1Dp4a pc1{
        buf_whi_.bda, buf_sc_.bda, buf_wout_.bda, buf_ri_.bda, buf_rwhi_.bda,
        buf_xqe_.bda, buf_xqo_.bda, buf_xds_.bda, buf_xout_.bda, buf_oblk_.bda,
        buf_u_.bda, buf_wg_val_.bda, buf_wg_id_.bda,
        h_tame_norm, h_err_norm, dim_, vocab_size_
    };
    const PcExactPass2 pc2{
        q8_0_weights_bda, buf_x_.bda, buf_u_.bda,
        buf_wg_val_.bda, buf_wg_id_.bda, buf_surv_.bda, buf_meta_.bda,
        dim_, vocab_size_, n_wg_, max_surv_
    };

    rt_->begin_cmd(cb_, true);
    rt_->cmd_dispatch(cb_, pipe_p1_, &pc1, sizeof(pc1), gx_p1, gy_p1, 1u);
    rt_->cmd_barrier_compute(cb_);
    rt_->cmd_dispatch(cb_, pipe_p2_m0_, &pc2, sizeof(pc2), 1u, 1u, 1u);
    rt_->cmd_barrier_compute(cb_);
    rt_->cmd_dispatch(cb_, pipe_p2_m1_, &pc2, sizeof(pc2), (vocab_size_ + 127u) / 128u, 1u, 1u);
    rt_->cmd_barrier_compute(cb_);
    rt_->cmd_dispatch(cb_, pipe_p2_m2_, &pc2, sizeof(pc2), 256u, 1u, 1u);
    rt_->cmd_barrier_host_read(cb_);
    rt_->end_cmd(cb_);
    rt_->submit_and_wait(cb_, fence_);

    if (!buf_meta_.host_ptr || !buf_surv_.host_ptr) {
        res.valid = false;
        return res;
    }
    const auto* meta = static_cast<const uint32_t*>(buf_meta_.host_ptr);
    const uint32_t seed_id = meta[3];
    float seed_val = 0.0f;
    std::memcpy(&seed_val, &meta[0], 4);
    res.survivors = meta[1];
    res.seed_id   = seed_id;
    if (meta[1] > max_surv_) {
        res.valid = false;
        return res;
    }
    const uint32_t n_surv = meta[1];

    if (!std::isfinite(seed_val)) {
        res.valid = false;
        return res;
    }
    uint32_t best_id  = seed_id;
    float    best_val = seed_val;
    const auto* surv_ids  = static_cast<const uint32_t*>(buf_surv_.host_ptr);
    const auto* surv_vals = reinterpret_cast<const float*>(surv_ids + max_surv_);
    for (uint32_t i = 0; i < n_surv; ++i) {
        const float z = surv_vals[i];
        if (!std::isfinite(z)) {
            res.valid = false;
            return res;
        }
        const uint32_t id = surv_ids[i];
        if (z > best_val || (z == best_val && id < best_id)) {
            best_val = z;
            best_id = id;
        }
    }
    if (!std::isfinite(best_val)) {
        res.valid = false;
        return res;
    }
    res.argmax_id    = best_id;
    res.argmax_value = best_val;
    res.valid        = true;
#else
    (void)q8_0_weights_bda; (void)h_cpu;
#endif
    return res;
}

} // namespace strix
