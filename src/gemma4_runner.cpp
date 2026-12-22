#include "strix/gemma4_model.h"
#include "strix/avx512_kernels.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <numeric>
#include <sstream>
#include <thread>

#if defined(__AVX2__)
#include <immintrin.h>
#endif

#ifndef STRIX_DEFAULT_SHADER_DIR
#define STRIX_DEFAULT_SHADER_DIR "build/shaders"
#endif

namespace strix {

namespace {

inline double now_ms() {
    using clock = std::chrono::steady_clock;
    return std::chrono::duration<double, std::milli>(clock::now().time_since_epoch()).count();
}

inline float fp16_to_fp32(uint16_t h) noexcept {
#if defined(__F16C__) || (defined(_MSC_VER) && defined(__AVX2__))
    return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(static_cast<int>(h))));
#else
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp  = static_cast<uint32_t>((h >> 10) & 0x1Fu);
    const uint32_t mant = static_cast<uint32_t>(h & 0x03FFu);
    uint32_t bits = 0;
    if (exp == 0u) {
        if (mant == 0u) {
            bits = sign;
        } else {
            uint32_t m = mant;
            uint32_t e = 127u - 14u;
            while ((m & 0x0400u) == 0u) { m <<= 1; --e; }
            m &= 0x03FFu;
            bits = sign | (e << 23) | (m << 13);
        }
    } else if (exp == 31u) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
#endif
}

inline float bf16_to_fp32(uint16_t b) noexcept {
    const uint32_t bits = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

inline void get_scale_min_k4(int j, const uint8_t* q, uint8_t& d, uint8_t& m) noexcept {
    if (j < 4) {
        d = q[j] & 63u;
        m = q[j + 4] & 63u;
    } else {
        d = static_cast<uint8_t>((q[j + 4] & 0x0Fu) | ((q[j - 4] >> 6) << 4));
        m = static_cast<uint8_t>((q[j + 4] >> 4) | ((q[j] >> 6) << 4));
    }
}

static constexpr int8_t kValuesIQ4NL[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10,
       1,   13,  25,  38,  53,  69,  89, 113
};

void dequant_row(GgmlType t, const uint8_t* src, float* dst, int32_t dim) noexcept {
    switch (t) {
        case GgmlType::F32:
            std::memcpy(dst, src, static_cast<size_t>(dim) * sizeof(float));
            return;
        case GgmlType::BF16: {
            const uint16_t* s = reinterpret_cast<const uint16_t*>(src);
            for (int32_t i = 0; i < dim; ++i) dst[i] = bf16_to_fp32(s[i]);
            return;
        }
        case GgmlType::F16: {
            const uint16_t* s = reinterpret_cast<const uint16_t*>(src);
            for (int32_t i = 0; i < dim; ++i) dst[i] = fp16_to_fp32(s[i]);
            return;
        }
        case GgmlType::Q8_0: {
            const int32_t nb = dim / 32;
            for (int32_t b = 0; b < nb; ++b) {
                const uint8_t* blk = src + static_cast<size_t>(b) * 34;
                uint16_t dh = 0;
                std::memcpy(&dh, blk, 2);
                const float d = fp16_to_fp32(dh);
                const int8_t* qs = reinterpret_cast<const int8_t*>(blk + 2);
                float* out = dst + static_cast<size_t>(b) * 32;
                for (int l = 0; l < 32; ++l) out[l] = static_cast<float>(qs[l]) * d;
            }
            return;
        }
        case GgmlType::Q4_0: {
            const int32_t nb = dim / 32;
            for (int32_t b = 0; b < nb; ++b) {
                const uint8_t* blk = src + static_cast<size_t>(b) * 18;
                uint16_t dh = 0;
                std::memcpy(&dh, blk, 2);
                const float d = fp16_to_fp32(dh);
                const uint8_t* qs = blk + 2;
                float* out = dst + static_cast<size_t>(b) * 32;
                for (int l = 0; l < 16; ++l) {
                    out[l +  0] = static_cast<float>(static_cast<int>(qs[l] & 0x0Fu) - 8) * d;
                    out[l + 16] = static_cast<float>(static_cast<int>(qs[l] >> 4)    - 8) * d;
                }
            }
            return;
        }
        case GgmlType::IQ4_NL: {
            const int32_t nb = dim / 32;
            for (int32_t b = 0; b < nb; ++b) {
                const uint8_t* blk = src + static_cast<size_t>(b) * 18;
                uint16_t dh = 0;
                std::memcpy(&dh, blk, 2);
                const float d = fp16_to_fp32(dh);
                const uint8_t* qs = blk + 2;
                float* out = dst + static_cast<size_t>(b) * 32;
                for (int l = 0; l < 16; ++l) {
                    out[l +  0] = static_cast<float>(kValuesIQ4NL[qs[l] & 0x0Fu]) * d;
                    out[l + 16] = static_cast<float>(kValuesIQ4NL[qs[l] >> 4])    * d;
                }
            }
            return;
        }
        case GgmlType::Q4_K: {
            const int32_t nb = dim / 256;
            for (int32_t b = 0; b < nb; ++b) {
                const uint8_t* blk = src + static_cast<size_t>(b) * 144;
                uint16_t dh = 0, dmh = 0;
                std::memcpy(&dh, blk, 2);
                std::memcpy(&dmh, blk + 2, 2);
                const float d    = fp16_to_fp32(dh);
                const float dmin = fp16_to_fp32(dmh);
                const uint8_t* scales = blk + 4;
                const uint8_t* qs     = blk + 16;
                float* out = dst + static_cast<size_t>(b) * 256;
                int is = 0;
                for (int j = 0; j < 256; j += 64) {
                    uint8_t sc0 = 0, m0 = 0, sc1 = 0, m1 = 0;
                    get_scale_min_k4(is + 0, scales, sc0, m0);
                    get_scale_min_k4(is + 1, scales, sc1, m1);
                    const float d1 = d * static_cast<float>(sc0);
                    const float m_1 = dmin * static_cast<float>(m0);
                    const float d2 = d * static_cast<float>(sc1);
                    const float m_2 = dmin * static_cast<float>(m1);
                    const uint8_t* q = qs + (j / 2);
                    for (int l = 0; l < 32; ++l) {
                        out[j + l +  0] = d1 * static_cast<float>(q[l] & 0x0Fu) - m_1;
                        out[j + l + 32] = d2 * static_cast<float>(q[l] >> 4)    - m_2;
                    }
                    is += 2;
                }
            }
            return;
        }
        case GgmlType::Q5_K: {
            const int32_t nb = dim / 256;
            for (int32_t b = 0; b < nb; ++b) {
                const uint8_t* blk = src + static_cast<size_t>(b) * 176;
                uint16_t dh = 0, dmh = 0;
                std::memcpy(&dh, blk, 2);
                std::memcpy(&dmh, blk + 2, 2);
                const float d    = fp16_to_fp32(dh);
                const float dmin = fp16_to_fp32(dmh);
                const uint8_t* scales = blk + 4;
                const uint8_t* qh     = blk + 16;
                const uint8_t* qs     = blk + 48;
                float* out = dst + static_cast<size_t>(b) * 256;
                int is = 0;
                uint8_t u1 = 1u, u2 = 2u;
                for (int j = 0; j < 256; j += 64) {
                    uint8_t sc0 = 0, m0 = 0, sc1 = 0, m1 = 0;
                    get_scale_min_k4(is + 0, scales, sc0, m0);
                    get_scale_min_k4(is + 1, scales, sc1, m1);
                    const float d1 = d * static_cast<float>(sc0);
                    const float m_1 = dmin * static_cast<float>(m0);
                    const float d2 = d * static_cast<float>(sc1);
                    const float m_2 = dmin * static_cast<float>(m1);
                    const uint8_t* q = qs + (j / 2);
                    for (int l = 0; l < 32; ++l) {
                        const uint8_t h0 = (qh[l] & u1) ? 16u : 0u;
                        const uint8_t h1 = (qh[l] & u2) ? 16u : 0u;
                        out[j + l +  0] = d1 * static_cast<float>((q[l] & 0x0Fu) + h0) - m_1;
                        out[j + l + 32] = d2 * static_cast<float>((q[l] >> 4)    + h1) - m_2;
                    }
                    is += 2;
                    u1 <<= 2;
                    u2 <<= 2;
                }
            }
            return;
        }
        case GgmlType::Q6_K: {
            const int32_t nb = dim / 256;
            for (int32_t b = 0; b < nb; ++b) {
                const uint8_t* blk = src + static_cast<size_t>(b) * 210;
                const uint8_t* ql = blk;
                const uint8_t* qh = blk + 128;
                const int8_t*  sc = reinterpret_cast<const int8_t*>(blk + 192);
                uint16_t dh = 0;
                std::memcpy(&dh, blk + 208, 2);
                const float d = fp16_to_fp32(dh);
                float* out = dst + static_cast<size_t>(b) * 256;
                for (int n = 0; n < 2; ++n) {
                    const uint8_t* ql_n = ql + n * 64;
                    const uint8_t* qh_n = qh + n * 32;
                    const int8_t*  sc_n = sc + n * 8;
                    float* out_n = out + n * 128;
                    for (int l = 0; l < 32; ++l) {
                        const int is = l / 16;
                        const int q1 = static_cast<int>((ql_n[l +  0] & 0x0Fu) | (((qh_n[l] >> 0) & 3u) << 4)) - 32;
                        const int q2 = static_cast<int>((ql_n[l + 32] & 0x0Fu) | (((qh_n[l] >> 2) & 3u) << 4)) - 32;
                        const int q3 = static_cast<int>((ql_n[l +  0] >> 4)    | (((qh_n[l] >> 4) & 3u) << 4)) - 32;
                        const int q4 = static_cast<int>((ql_n[l + 32] >> 4)    | (((qh_n[l] >> 6) & 3u) << 4)) - 32;
                        out_n[l +  0] = d * static_cast<float>(sc_n[is + 0]) * static_cast<float>(q1);
                        out_n[l + 32] = d * static_cast<float>(sc_n[is + 2]) * static_cast<float>(q2);
                        out_n[l + 64] = d * static_cast<float>(sc_n[is + 4]) * static_cast<float>(q3);
                        out_n[l + 96] = d * static_cast<float>(sc_n[is + 6]) * static_cast<float>(q4);
                    }
                }
            }
            return;
        }
        default:
            std::memset(dst, 0, static_cast<size_t>(dim) * sizeof(float));
            return;
    }
}

inline float dot_f32(const float* a, const float* b, int32_t n) noexcept {
#if defined(__AVX2__)
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    int32_t i = 0;
    for (; i + 16 <= n; i += 16) {
        __m256 va0 = _mm256_loadu_ps(a + i);
        __m256 vb0 = _mm256_loadu_ps(b + i);
        __m256 va1 = _mm256_loadu_ps(a + i + 8);
        __m256 vb1 = _mm256_loadu_ps(b + i + 8);
#if defined(__FMA__) || defined(_MSC_VER)
        acc0 = _mm256_fmadd_ps(va0, vb0, acc0);
        acc1 = _mm256_fmadd_ps(va1, vb1, acc1);
#else
        acc0 = _mm256_add_ps(acc0, _mm256_mul_ps(va0, vb0));
        acc1 = _mm256_add_ps(acc1, _mm256_mul_ps(va1, vb1));
#endif
    }
    for (; i + 8 <= n; i += 8) {
        __m256 va = _mm256_loadu_ps(a + i);
        __m256 vb = _mm256_loadu_ps(b + i);
#if defined(__FMA__) || defined(_MSC_VER)
        acc0 = _mm256_fmadd_ps(va, vb, acc0);
#else
        acc0 = _mm256_add_ps(acc0, _mm256_mul_ps(va, vb));
#endif
    }
    __m256 sumv = _mm256_add_ps(acc0, acc1);
    alignas(32) float tmp[8];
    _mm256_store_ps(tmp, sumv);
    float sum = tmp[0] + tmp[1] + tmp[2] + tmp[3] + tmp[4] + tmp[5] + tmp[6] + tmp[7];
    for (; i < n; ++i) sum += a[i] * b[i];
    return sum;
#else
    float sum = 0.0f;
    for (int32_t i = 0; i < n; ++i) sum += a[i] * b[i];
    return sum;
#endif
}

inline float dot_row(GgmlType t, const uint8_t* w_row, const float* x, int32_t k, std::vector<float>& tmp) noexcept {
    if (t == GgmlType::F32) {
        return dot_f32(reinterpret_cast<const float*>(w_row), x, k);
    }
    if (t == GgmlType::BF16) {
        const uint16_t* w16 = reinterpret_cast<const uint16_t*>(w_row);
        float sum = 0.0f;
        for (int32_t i = 0; i < k; ++i) sum += bf16_to_fp32(w16[i]) * x[i];
        return sum;
    }
    if (t == GgmlType::F16) {
        const uint16_t* w16 = reinterpret_cast<const uint16_t*>(w_row);
        float sum = 0.0f;
        for (int32_t i = 0; i < k; ++i) sum += fp16_to_fp32(w16[i]) * x[i];
        return sum;
    }
    if (t == GgmlType::Q8_0) {
        const int32_t nb = k / 32;
        float sum = 0.0f;
        for (int32_t b = 0; b < nb; ++b) {
            const uint8_t* blk = w_row + static_cast<size_t>(b) * 34;
            uint16_t dh = 0;
            std::memcpy(&dh, blk, 2);
            const float d = fp16_to_fp32(dh);
            const int8_t* qs = reinterpret_cast<const int8_t*>(blk + 2);
            const float* xb = x + static_cast<size_t>(b) * 32;
            float bsum = 0.0f;
            for (int l = 0; l < 32; ++l) bsum += static_cast<float>(qs[l]) * xb[l];
            sum += d * bsum;
        }
        return sum;
    }
    if (static_cast<int32_t>(tmp.size()) < k) tmp.resize(static_cast<size_t>(k));
    dequant_row(t, w_row, tmp.data(), k);
    return dot_f32(tmp.data(), x, k);
}

void matvec_cpu(const Gemma4TensorView& w, const float* x, float* y, int32_t k, int32_t n, std::vector<float>& tmp) noexcept {
    if (!w.valid() || k <= 0 || n <= 0) {
        if (y && n > 0) std::memset(y, 0, static_cast<size_t>(n) * sizeof(float));
        return;
    }
    const size_t rb = ggml_row_bytes(w.type, static_cast<uint64_t>(k));
    for (int32_t r = 0; r < n; ++r) {
        y[r] = dot_row(w.type, w.host_ptr + static_cast<size_t>(r) * rb, x, k, tmp);
    }
}

inline void rms_norm(const float* x, const float* weight, float* dst, int32_t dim, float eps) noexcept {
    const float ss = dot_f32(x, x, dim);
    const float inv = 1.0f / std::sqrt(ss / static_cast<float>(dim) + eps);
    if (weight) {
        for (int32_t i = 0; i < dim; ++i) dst[i] = x[i] * inv * weight[i];
    } else {
        for (int32_t i = 0; i < dim; ++i) dst[i] = x[i] * inv;
    }
}

inline float gelu_tanh(float x) noexcept {
    constexpr float kSqrt2OverPi = 0.7978845608028654f;
    if (x > 10.0f) return x;
    if (x < -10.0f) return 0.0f;
    return 0.5f * x * (1.0f + std::tanh(kSqrt2OverPi * (x + 0.044715f * x * x * x)));
}

void apply_rope_neox(float* heads,
                     int32_t n_heads,
                     int32_t head_dim,
                     int32_t rope_dim,
                     int32_t pos,
                     float freq_base,
                     const float* rope_freqs,
                     size_t rope_freqs_len,
                     std::vector<float>& cos_tab,
                     std::vector<float>& sin_tab) noexcept {
    if (!heads || n_heads <= 0) return;
    if (rope_dim <= 0 || rope_dim > head_dim) rope_dim = head_dim;
    const int32_t half_dim = rope_dim / 2;
    if (half_dim <= 0) return;

    if (cos_tab.size() < static_cast<size_t>(half_dim)) cos_tab.resize(static_cast<size_t>(half_dim));
    if (sin_tab.size() < static_cast<size_t>(half_dim)) sin_tab.resize(static_cast<size_t>(half_dim));
    for (int32_t i = 0; i < half_dim; ++i) {
        const float base_freq = 1.0f / std::pow(freq_base, static_cast<float>(2 * i) / static_cast<float>(rope_dim));
        const float freq = (rope_freqs && static_cast<size_t>(i) < rope_freqs_len && rope_freqs[i] != 0.0f)
            ? (base_freq / rope_freqs[i])
            : base_freq;
        const float theta = static_cast<float>(pos) * freq;
        cos_tab[static_cast<size_t>(i)] = std::cos(theta);
        sin_tab[static_cast<size_t>(i)] = std::sin(theta);
    }

    for (int32_t h = 0; h < n_heads; ++h) {
        float* ptr = heads + static_cast<size_t>(h) * head_dim;
        for (int32_t i = 0; i < half_dim; ++i) {
            const float c  = cos_tab[static_cast<size_t>(i)];
            const float s  = sin_tab[static_cast<size_t>(i)];
            const float v0 = ptr[i];
            const float v1 = ptr[i + half_dim];
            ptr[i]            = v0 * c - v1 * s;
            ptr[i + half_dim] = v0 * s + v1 * c;
        }
    }
}

void softmax_inplace(float* x, int32_t n) noexcept {
    if (n <= 0) return;
    float mx = x[0];
    for (int32_t i = 1; i < n; ++i) {
        if (x[i] > mx) mx = x[i];
    }
    double sum = 0.0;
    for (int32_t i = 0; i < n; ++i) {
        const float e = std::exp(x[i] - mx);
        x[i] = e;
        sum += static_cast<double>(e);
    }
    const float inv = (sum > 0.0) ? static_cast<float>(1.0 / sum) : 0.0f;
    for (int32_t i = 0; i < n; ++i) x[i] *= inv;
}

void softmax_topk_renorm(const float* logits,
                         int32_t n_experts,
                         int32_t top_k,
                         uint32_t* out_ids,
                         float* out_weights,
                         std::vector<float>& probs,
                         std::vector<int32_t>& idx) noexcept {
    if (probs.size() < static_cast<size_t>(n_experts)) probs.resize(static_cast<size_t>(n_experts));
    std::memcpy(probs.data(), logits, static_cast<size_t>(n_experts) * sizeof(float));
    softmax_inplace(probs.data(), n_experts);

    const int32_t k = std::min(top_k, n_experts);
    if (idx.size() < static_cast<size_t>(n_experts)) idx.resize(static_cast<size_t>(n_experts));
    std::iota(idx.begin(), idx.begin() + n_experts, 0);
    std::partial_sort(idx.begin(), idx.begin() + k, idx.begin() + n_experts,
                      [&](int32_t a, int32_t b) {
                          if (probs[a] != probs[b]) return probs[a] > probs[b];
                          return a < b;
                      });

    float sum = 0.0f;
    for (int32_t i = 0; i < k; ++i) {
        out_ids[i]     = static_cast<uint32_t>(idx[i]);
        out_weights[i] = probs[idx[i]];
        sum += out_weights[i];
    }
    if (sum > 0.0f) {
        const float inv = 1.0f / sum;
        for (int32_t i = 0; i < k; ++i) out_weights[i] *= inv;
    }
}

void execute_single_gemma4_expert_cpu(const Gemma4LayerWeights& lw,
                                      int32_t d_model,
                                      int32_t moe_ffn,
                                      uint32_t expert_id,
                                      float router_weight,
                                      const float* h2,
                                      const uint8_t* gate_or_gu_ptr,
                                      const uint8_t* up_ptr_or_null,
                                      const uint8_t* down_ptr_or_null,
                                      float* y_accum,
                                      std::vector<float>& scratch_gate,
                                      std::vector<float>& scratch_up,
                                      std::vector<float>& tmp) noexcept {
    if (router_weight <= 0.0f) return;

    const bool fused = lw.ffn_gate_up_exps.valid();
    const float exp_scale = (!lw.ffn_down_exps_scale.empty() && expert_id < lw.ffn_down_exps_scale.size())
        ? lw.ffn_down_exps_scale[expert_id]
        : 1.0f;
    const float final_scale = router_weight * exp_scale;

    scratch_gate.resize(static_cast<size_t>(moe_ffn));
    scratch_up.resize(static_cast<size_t>(moe_ffn));

    const uint8_t* gate_ptr = nullptr;
    const uint8_t* up_ptr   = nullptr;
    const uint8_t* down_ptr = nullptr;
    GgmlType gate_type = GgmlType::F32;
    GgmlType up_type   = GgmlType::F32;
    GgmlType down_type = lw.ffn_down_exps.type;

    if (fused) {
        gate_type = lw.ffn_gate_up_exps.type;
        up_type   = gate_type;
        const size_t gu_rb = ggml_row_bytes(gate_type, static_cast<uint64_t>(d_model));
        gate_ptr = gate_or_gu_ptr
            ? gate_or_gu_ptr
            : (lw.ffn_gate_up_exps.host_ptr + static_cast<size_t>(expert_id) * static_cast<size_t>(lw.gate_up_exp_stride));
        up_ptr   = gate_ptr + static_cast<size_t>(moe_ffn) * gu_rb;
    } else {
        gate_type = lw.ffn_gate_exps.type;
        up_type   = lw.ffn_up_exps.type;
        gate_ptr = gate_or_gu_ptr
            ? gate_or_gu_ptr
            : (lw.ffn_gate_exps.host_ptr + static_cast<size_t>(expert_id) * static_cast<size_t>(lw.gate_exp_stride));
        up_ptr   = up_ptr_or_null
            ? up_ptr_or_null
            : (lw.ffn_up_exps.host_ptr + static_cast<size_t>(expert_id) * static_cast<size_t>(lw.up_exp_stride));
    }
    down_ptr = down_ptr_or_null
        ? down_ptr_or_null
        : (lw.ffn_down_exps.host_ptr + static_cast<size_t>(expert_id) * static_cast<size_t>(lw.down_exp_stride));

    const size_t g_rb = ggml_row_bytes(gate_type, static_cast<uint64_t>(d_model));
    const size_t u_rb = ggml_row_bytes(up_type,   static_cast<uint64_t>(d_model));
    const size_t d_rb = ggml_row_bytes(down_type, static_cast<uint64_t>(moe_ffn));

    for (int32_t r = 0; r < moe_ffn; ++r) {
        const float g = dot_row(gate_type, gate_ptr + static_cast<size_t>(r) * g_rb, h2, d_model, tmp);
        const float u = dot_row(up_type,   up_ptr   + static_cast<size_t>(r) * u_rb, h2, d_model, tmp);
        scratch_gate[static_cast<size_t>(r)] = gelu_tanh(g) * u;
    }

    for (int32_t d = 0; d < d_model; ++d) {
        const float out_v = dot_row(down_type, down_ptr + static_cast<size_t>(d) * d_rb, scratch_gate.data(), moe_ffn, tmp);
        y_accum[d] += out_v * final_scale;
    }
}

bool load_float_vec(const GgufTensorInfo* ti, std::vector<float>& out, std::string* err) {
    if (!ti) return false;
    if (!ti->host_ptr) {
        if (err) *err = "Tensor '" + ti->name + "' is not host-mapped";
        return false;
    }
    const size_t n = static_cast<size_t>(ti->ne[0]) * static_cast<size_t>(ti->ne[1]);
    out.resize(n);
    if (ti->type == GgmlType::F32) {
        std::memcpy(out.data(), ti->host_ptr, n * sizeof(float));
        return true;
    }
    if (ti->type == GgmlType::BF16) {
        const uint16_t* s = reinterpret_cast<const uint16_t*>(ti->host_ptr);
        for (size_t i = 0; i < n; ++i) out[i] = bf16_to_fp32(s[i]);
        return true;
    }
    if (ti->type == GgmlType::F16) {
        const uint16_t* s = reinterpret_cast<const uint16_t*>(ti->host_ptr);
        for (size_t i = 0; i < n; ++i) out[i] = fp16_to_fp32(s[i]);
        return true;
    }
    if (err) *err = "Unsupported float tensor type for '" + ti->name + "'";
    return false;
}

Gemma4TensorView make_view(const GgufTensorInfo* ti) {
    Gemma4TensorView v{};
    if (!ti) return v;
    v.host_ptr  = ti->host_ptr;
    v.type      = ti->type;
    v.ne[0]     = ti->ne[0];
    v.ne[1]     = ti->ne[1];
    v.ne[2]     = ti->ne[2];
    v.ne[3]     = ti->ne[3];
    v.byte_size = ti->byte_size;
    return v;
}

const GgufTensorInfo* find_first_tensor(const GgufArchive& ar, std::initializer_list<std::string> names) {
    for (const auto& name : names) {
        if (const GgufTensorInfo* ti = ar.find_tensor(name)) {
            return ti;
        }
    }
    return nullptr;
}

} // namespace

// ============================================================================
// Gemma4Config::from_archive
// ============================================================================
bool Gemma4Config::from_archive(const GgufArchive& archive,
                                int32_t max_seq_len_in,
                                int32_t max_batch_in,
                                Gemma4Config& out_cfg,
                                std::string* err) {
    out_cfg = Gemma4Config{};
    const std::string arch_raw = archive.get_str("general.architecture", "gemma4");
    const std::string arch     = arch_raw.empty() ? "gemma4" : arch_raw;

    auto has_key = [&](const std::string& suffix) -> bool {
        return archive.has_kv(arch + "." + suffix) ||
               archive.has_kv("gemma4." + suffix) ||
               archive.has_kv(suffix);
    };
    auto get_i32 = [&](const std::string& suffix, int32_t def) -> int32_t {
        if (archive.has_kv(arch + "." + suffix)) return archive.get_i32(arch + "." + suffix, def);
        if (archive.has_kv("gemma4." + suffix))  return archive.get_i32("gemma4." + suffix, def);
        if (archive.has_kv(suffix))              return archive.get_i32(suffix, def);
        return def;
    };
    auto get_f32 = [&](const std::string& suffix, float def) -> float {
        if (archive.has_kv(arch + "." + suffix)) return archive.get_f32(arch + "." + suffix, def);
        if (archive.has_kv("gemma4." + suffix))  return archive.get_f32("gemma4." + suffix, def);
        if (archive.has_kv(suffix))              return archive.get_f32(suffix, def);
        return def;
    };

    out_cfg.n_layers       = get_i32("block_count", 0);
    out_cfg.d_model        = get_i32("embedding_length", 0);
    out_cfg.ffn_dim        = get_i32("feed_forward_length", 0);
    out_cfg.context_length = get_i32("context_length", 131072);
    out_cfg.n_heads        = get_i32("attention.head_count", 0);
    out_cfg.n_kv_heads     = get_i32("attention.head_count_kv", 0);
    out_cfg.head_dim_global = get_i32("attention.key_length", 512);
    out_cfg.head_dim_swa    = get_i32("attention.key_length_swa", 256);
    out_cfg.value_dim       = get_i32("attention.value_length", 0);
    out_cfg.sliding_window  = get_i32("attention.sliding_window", 1024);
    out_cfg.shared_kv_layers = get_i32("attention.shared_kv_layers", 0);
    out_cfg.rms_eps          = get_f32("attention.layer_norm_rms_epsilon", 1e-6f);

    if (has_key("attention.logit_softcapping")) {
        out_cfg.attn_logit_softcapping = get_f32("attention.logit_softcapping", 0.0f);
    } else if (has_key("attn_logit_softcapping")) {
        out_cfg.attn_logit_softcapping = get_f32("attn_logit_softcapping", 0.0f);
    }
    out_cfg.final_logit_softcapping = get_f32("final_logit_softcapping", 0.0f);

    out_cfg.rope_freq_base     = get_f32("rope.freq_base", 1000000.0f);
    out_cfg.rope_freq_base_swa = get_f32("rope.freq_base_swa", 10000.0f);
    out_cfg.rope_dim           = get_i32("rope.dimension_count", 0);
    out_cfg.rope_dim_swa       = get_i32("rope.dimension_count_swa", 0);

    out_cfg.ple_dim   = get_i32("embedding_length_per_layer_input", 0);
    out_cfg.n_experts = get_i32("expert_count", 0);
    out_cfg.top_k     = get_i32("expert_used_count", out_cfg.n_experts > 0 ? 8 : 0);
    out_cfg.moe_ffn   = get_i32("expert_feed_forward_length", 0);

    if (const GgufTensorInfo* embd = archive.find_tensor("token_embd.weight")) {
        out_cfg.vocab_size = static_cast<int32_t>(embd->ne[1]);
        if (out_cfg.d_model <= 0) out_cfg.d_model = static_cast<int32_t>(embd->ne[0]);
    } else {
        out_cfg.vocab_size = static_cast<int32_t>(archive.get_str_arr("tokenizer.ggml.tokens").size());
    }

    if (out_cfg.n_layers <= 0 || out_cfg.d_model <= 0 || out_cfg.n_heads <= 0 || out_cfg.vocab_size <= 0) {
        if (err) {
            *err = "Invalid Gemma 4 GGUF dimensions (n_layers=" + std::to_string(out_cfg.n_layers) +
                   ", d_model=" + std::to_string(out_cfg.d_model) +
                   ", n_heads=" + std::to_string(out_cfg.n_heads) +
                   ", vocab=" + std::to_string(out_cfg.vocab_size) + ")";
        }
        return false;
    }

    // Parse sliding_window_pattern (bool[] or u32[]/i32[]); fallback: (l + 1) % 6 != 0
    std::vector<bool> swa_pattern = archive.get_bool_arr(arch + ".attention.sliding_window_pattern");
    if (swa_pattern.empty()) swa_pattern = archive.get_bool_arr("gemma4.attention.sliding_window_pattern");
    if (swa_pattern.empty()) {
        auto u32_pat = archive.get_u32_arr(arch + ".attention.sliding_window_pattern");
        if (u32_pat.empty()) u32_pat = archive.get_u32_arr("gemma4.attention.sliding_window_pattern");
        for (uint32_t v : u32_pat) swa_pattern.push_back(v != 0u);
    }

    // Parse optional per-layer head_count_kv array
    std::vector<int32_t> kv_heads_pattern = archive.get_i32_arr(arch + ".attention.head_count_kv");
    if (kv_heads_pattern.empty()) kv_heads_pattern = archive.get_i32_arr("gemma4.attention.head_count_kv");

    out_cfg.is_swa_layer.resize(static_cast<size_t>(out_cfg.n_layers));
    out_cfg.layer_head_dims.resize(static_cast<size_t>(out_cfg.n_layers));
    out_cfg.layer_kv_heads.resize(static_cast<size_t>(out_cfg.n_layers));

    for (int32_t l = 0; l < out_cfg.n_layers; ++l) {
        const bool is_swa = (static_cast<size_t>(l) < swa_pattern.size())
            ? swa_pattern[static_cast<size_t>(l)]
            : (((l + 1) % 6) != 0);
        out_cfg.is_swa_layer[static_cast<size_t>(l)] = is_swa;

        int32_t hd = is_swa ? out_cfg.head_dim_swa : out_cfg.head_dim_global;
        if (hd <= 0) hd = out_cfg.head_dim_global > 0 ? out_cfg.head_dim_global : 256;
        if (const GgufTensorInfo* qn = archive.find_tensor("blk." + std::to_string(l) + ".attn_q_norm.weight")) {
            if (qn->ne[0] > 0) hd = static_cast<int32_t>(qn->ne[0]);
        }
        out_cfg.layer_head_dims[static_cast<size_t>(l)] = hd;

        int32_t kvh = (static_cast<size_t>(l) < kv_heads_pattern.size())
            ? kv_heads_pattern[static_cast<size_t>(l)]
            : out_cfg.n_kv_heads;
        if (kvh <= 0) kvh = is_swa ? 8 : 2;
        if (kvh > out_cfg.n_heads || (out_cfg.n_heads % kvh) != 0) {
            kvh = std::min(kvh, out_cfg.n_heads);
            if (kvh <= 0 || (out_cfg.n_heads % kvh) != 0) kvh = 1;
        }
        out_cfg.layer_kv_heads[static_cast<size_t>(l)] = kvh;
    }

    out_cfg.max_seq_len  = max_seq_len_in > 0 ? max_seq_len_in : 8192;
    out_cfg.max_batch    = max_batch_in > 0 ? max_batch_in : 512;
    out_cfg.max_verify_k = DraftTree::kMaxNodes;
    return true;
}

// ============================================================================
// Gemma4Runner Lifecycle & Init
// ============================================================================
Gemma4Runner::~Gemma4Runner() {
    destroy();
}

void Gemma4Runner::destroy_vulkan_resources() {
#if STRIX_HAS_VULKAN
    if (vk_active_ || vk_shaders_ready_) {
        rt_.wait_idle();
        rt_.destroy_pipeline(p_geglu_);
        rt_.destroy_pipeline(p_ple_direct_);
        rt_.destroy_pipeline(p_gemma4_attn_);
        rt_.free_buffer(vk_ple_staging_);
        rt_.destroy();
    }
#endif
    vk_active_        = false;
    vk_shaders_ready_ = false;
}

bool Gemma4Runner::init_vulkan_resources(const Gemma4LoadOptions& opts) {
    vk_active_        = false;
    vk_shaders_ready_ = false;
#if STRIX_HAS_VULKAN
    if (opts.force_cpu) return false;
    if (const char* env = std::getenv("STRIX_GEMMA4_FORCE_CPU")) {
        if (env[0] == '1') return false;
    }

    const int32_t ord = opts.device_ordinal >= 0 ? opts.device_ordinal : 0;
    std::string vk_err;
    if (!rt_.init(ord, &vk_err, false)) {
        return false;
    }

    const std::string sdir = opts.shader_dir.empty() ? std::string(STRIX_DEFAULT_SHADER_DIR) : opts.shader_dir;
    std::string perr;
    if (!sdir.empty()) {
        p_geglu_       = rt_.create_pipeline_from_file(sdir + "/geglu.spv", 36, 0, {}, &perr);
        p_ple_direct_  = rt_.create_pipeline_from_file(sdir + "/ple_direct_inject.spv", 64, 0, {}, &perr);
        p_gemma4_attn_ = rt_.create_pipeline_from_file(sdir + "/gemma4_attn.spv", 104, 0, {{0, 0u}}, &perr);
    }

    if (ple_.is_direct_token_mode() && weights_.cfg.ple_dim > 0) {
        const size_t stg_bytes = static_cast<size_t>(weights_.cfg.n_layers) *
                                 static_cast<size_t>(weights_.cfg.ple_dim) *
                                 static_cast<size_t>(weights_.cfg.max_verify_k) * sizeof(float);
        vk_ple_staging_ = rt_.alloc_buffer(stg_bytes, /*host_cached=*/true, /*device_only=*/false);
    }

    // Forward pass currently executes on host CPU; keep vk_active_ == false so has_vulkan()
    // reports truthfully while verify shaders / device context remain ready.
    vk_shaders_ready_ = p_gemma4_attn_.valid() || p_geglu_.valid() || p_ple_direct_.valid();
    vk_active_        = false;
    if (!vk_shaders_ready_) {
        rt_.free_buffer(vk_ple_staging_);
        rt_.destroy_pipeline(p_geglu_);
        rt_.destroy_pipeline(p_ple_direct_);
        rt_.destroy_pipeline(p_gemma4_attn_);
        rt_.destroy();
    }
    return vk_shaders_ready_;
#else
    (void)opts;
    return false;
#endif
}

void Gemma4Runner::destroy() {
    expert_mem_.shutdown();
    destroy_vulkan_resources();
    ple_.destroy();
    weights_.archive.close();
    weights_ = Gemma4Weights{};
    tokenizer_ = Qwen4Tokenizer{};
    kv_states_.clear();
    drafter_ = nullptr;
    cur_pos_ = 0;
    has_last_verify_ = false;
    initialized_ = false;
}

void Gemma4Runner::reset() {
    cur_pos_ = 0;
    has_last_verify_ = false;
    for (auto& kv : kv_states_) {
        if (kv.owns_cache) {
            std::fill(kv.k_cache.begin(), kv.k_cache.end(), 0.0f);
            std::fill(kv.v_cache.begin(), kv.v_cache.end(), 0.0f);
            std::fill(kv.k_verify.begin(), kv.k_verify.end(), 0.0f);
            std::fill(kv.v_verify.begin(), kv.v_verify.end(), 0.0f);
        }
    }
    if (drafter_) drafter_->reset();
}

void Gemma4Runner::rollback_to(int32_t new_pos) {
    cur_pos_ = std::max(0, new_pos);
    has_last_verify_ = false;
    if (drafter_) {
        drafter_->rollback_state(static_cast<uint32_t>(cur_pos_));
    }
}

bool Gemma4Runner::init(const Gemma4LoadOptions& opts, const std::string& gguf_path, std::string* err) {
    destroy();
    opts_ = opts;
    if (!weights_.archive.open(gguf_path, err)) {
        return false;
    }
    return init_loaded_archive(opts, err);
}

bool Gemma4Runner::init(const RuntimeOptions& opts,
                        const std::string& gguf_path,
                        uint32_t arena_budget_mb,
                        uint32_t vram_expert_budget_mb,
                        uint32_t enable_async_prefetch,
                        const std::string& gmoe_profile_path,
                        std::string* err) {
    Gemma4LoadOptions gopts{};
    gopts.device_ordinal        = opts.device_ordinal;
    gopts.max_seq_len           = opts.max_seq_len;
    gopts.max_batch             = opts.max_batch;
    gopts.shader_dir            = opts.shader_dir;
    gopts.moe_cpu_layers        = opts.moe_cpu_layers;
    gopts.arena_budget_mb       = arena_budget_mb;
    gopts.vram_expert_budget_mb = vram_expert_budget_mb;
    gopts.enable_async_prefetch = enable_async_prefetch;
    gopts.gmoe_profile_path     = gmoe_profile_path;
    return init(gopts, gguf_path, err);
}

bool Gemma4Runner::init_from_buffer(const Gemma4LoadOptions& opts, const uint8_t* data, size_t size, std::string* err) {
    destroy();
    opts_ = opts;
    if (!weights_.archive.open_buffer(data, size, err)) {
        return false;
    }
    return init_loaded_archive(opts, err);
}

bool Gemma4Runner::init_loaded_archive(const Gemma4LoadOptions& opts, std::string* err) {
    const GgufArchive& ar = weights_.archive;

    if (!Gemma4Config::from_archive(ar, opts.max_seq_len, opts.max_batch, weights_.cfg, err)) {
        destroy();
        return false;
    }
    Gemma4Config& cfg = weights_.cfg;

    // Tokenizer (optional if synthetic test omits tokenizer.ggml.tokens)
    if (ar.has_kv("tokenizer.ggml.tokens")) {
        if (!tokenizer_.init(ar, err)) {
            destroy();
            return false;
        }
    }

    // Core trunk tensors
    const GgufTensorInfo* embd_ti = ar.find_tensor("token_embd.weight");
    if (!embd_ti || !embd_ti->host_ptr) {
        if (err) *err = "Missing or unmapped 'token_embd.weight'";
        destroy();
        return false;
    }
    weights_.tok_embd = make_view(embd_ti);

    const GgufTensorInfo* out_norm_ti = find_first_tensor(ar, {"output_norm.weight", "norm.weight"});
    if (!out_norm_ti || !load_float_vec(out_norm_ti, weights_.output_norm, err)) {
        if (err && err->empty()) *err = "Missing 'output_norm.weight'";
        destroy();
        return false;
    }

    if (const GgufTensorInfo* out_ti = ar.find_tensor("output.weight")) {
        if (!out_ti->host_ptr) {
            if (err) *err = "'output.weight' is not host-mapped";
            destroy();
            return false;
        }
        weights_.output = make_view(out_ti);
        weights_.tied_output = false;
    } else {
        weights_.output = weights_.tok_embd;
        weights_.tied_output = true;
    }

    if (const GgufTensorInfo* rf_ti = ar.find_tensor("rope_freqs.weight")) {
        if (!load_float_vec(rf_ti, weights_.rope_freqs, err)) {
            destroy();
            return false;
        }
    }

    // Direct Token-Indexed PLE (E2B / E4B)
    if (cfg.ple_dim > 0 || ar.find_tensor("per_layer_model_proj.weight") != nullptr) {
        DirectPleConfig dcfg{};
        dcfg.n_layers = cfg.n_layers;
        dcfg.d_model  = cfg.d_model;
        dcfg.ple_dim  = cfg.ple_dim;
        dcfg.rms_eps  = cfg.rms_eps;
        if (!ple_.init_direct(ar, dcfg, err)) {
            destroy();
            return false;
        }
        if (ple_.is_direct_token_mode() && cfg.ple_dim <= 0) {
            cfg.ple_dim = ple_.direct_config().ple_dim;
        }
    }

    // Load layers & resolve intra-layer K=V and cross-layer shared_kv_layers
    weights_.layers.resize(static_cast<size_t>(cfg.n_layers));
    kv_states_.resize(static_cast<size_t>(cfg.n_layers));

    int32_t max_head_dim  = 1;
    int32_t max_kv_heads  = 1;
    size_t  max_exp_bytes = 0;
    int32_t moe_layer_cnt = 0;

    for (int32_t l = 0; l < cfg.n_layers; ++l) {
        Gemma4LayerWeights& lw = weights_.layers[static_cast<size_t>(l)];
        const std::string p = "blk." + std::to_string(l) + ".";
        lw.layer_idx  = l;
        lw.is_swa     = cfg.is_swa_layer[static_cast<size_t>(l)];
        lw.head_dim   = cfg.layer_head_dims[static_cast<size_t>(l)];
        lw.n_kv_heads = cfg.layer_kv_heads[static_cast<size_t>(l)];

        max_head_dim = std::max(max_head_dim, lw.head_dim);
        max_kv_heads = std::max(max_kv_heads, lw.n_kv_heads);

        const GgufTensorInfo* an_ti = find_first_tensor(ar, {p + "attn_norm.weight", p + "input_layernorm.weight"});
        if (!an_ti || !load_float_vec(an_ti, lw.attn_norm, err)) {
            if (err && err->empty()) *err = "Missing " + p + "attn_norm.weight";
            destroy();
            return false;
        }

        const GgufTensorInfo* q_ti = ar.find_tensor(p + "attn_q.weight");
        const GgufTensorInfo* o_ti = find_first_tensor(ar, {p + "attn_output.weight", p + "attn_wo.weight"});
        if (!q_ti || !q_ti->host_ptr || !o_ti || !o_ti->host_ptr) {
            if (err) *err = "Missing " + p + "attn_q.weight or attn_output.weight";
            destroy();
            return false;
        }
        lw.attn_q      = make_view(q_ti);
        lw.attn_output = make_view(o_ti);

        const GgufTensorInfo* k_ti = ar.find_tensor(p + "attn_k.weight");
        const GgufTensorInfo* v_ti = ar.find_tensor(p + "attn_v.weight");
        if (k_ti && k_ti->host_ptr) {
            lw.attn_k = make_view(k_ti);
            if (v_ti && v_ti->host_ptr) {
                lw.attn_v = make_view(v_ti);
            } else {
                lw.is_intra_kv_shared = true; // V copies un-normalized K before K/V norm
            }
        } else {
            if (v_ti != nullptr) {
                if (err) *err = "Layer " + std::to_string(l) + " defines attn_v without attn_k";
                destroy();
                return false;
            }
            lw.is_cross_kv_shared = true;
            for (int32_t src = l - 1; src >= 0; --src) {
                if (!weights_.layers[static_cast<size_t>(src)].is_cross_kv_shared &&
                    weights_.layers[static_cast<size_t>(src)].is_swa == lw.is_swa) {
                    lw.shared_kv_source_layer = src;
                    lw.n_kv_heads = weights_.layers[static_cast<size_t>(src)].n_kv_heads;
                    break;
                }
            }
            if (lw.shared_kv_source_layer < 0) {
                if (err) *err = "Layer " + std::to_string(l) + " has cross-layer shared KV without prior matching source layer";
                destroy();
                return false;
            }
        }

        if (const GgufTensorInfo* qn_ti = ar.find_tensor(p + "attn_q_norm.weight")) {
            if (!load_float_vec(qn_ti, lw.attn_q_norm, err)) { destroy(); return false; }
        }
        if (const GgufTensorInfo* kn_ti = ar.find_tensor(p + "attn_k_norm.weight")) {
            if (!load_float_vec(kn_ti, lw.attn_k_norm, err)) { destroy(); return false; }
        }
        if (const GgufTensorInfo* apn_ti = find_first_tensor(ar, {p + "post_attention_norm.weight", p + "attn_post_norm.weight"})) {
            if (!load_float_vec(apn_ti, lw.attn_post_norm, err)) { destroy(); return false; }
        }

        // Dense FFN
        if (const GgufTensorInfo* fn_ti = find_first_tensor(ar, {p + "ffn_norm.weight", p + "post_attention_layernorm.weight"})) {
            if (!load_float_vec(fn_ti, lw.ffn_norm, err)) { destroy(); return false; }
        }
        if (const GgufTensorInfo* fg = ar.find_tensor(p + "ffn_gate.weight")) lw.ffn_gate = make_view(fg);
        if (const GgufTensorInfo* fu = ar.find_tensor(p + "ffn_up.weight"))   lw.ffn_up   = make_view(fu);
        if (const GgufTensorInfo* fd = ar.find_tensor(p + "ffn_down.weight")) lw.ffn_down = make_view(fd);
        if (const GgufTensorInfo* fpn1 = find_first_tensor(ar, {p + "post_ffw_norm_1.weight", p + "ffn_post_norm_1.weight"})) {
            if (!load_float_vec(fpn1, lw.ffn_post_norm_1, err)) { destroy(); return false; }
        }

        // Optional Sparse MoE FFN
        const GgufTensorInfo* router_ti = ar.find_tensor(p + "ffn_gate_inp.weight");
        const GgufTensorInfo* fgu_exps  = ar.find_tensor(p + "ffn_gate_up_exps.weight");
        const GgufTensorInfo* fg_exps   = ar.find_tensor(p + "ffn_gate_exps.weight");
        const GgufTensorInfo* fu_exps   = ar.find_tensor(p + "ffn_up_exps.weight");
        const GgufTensorInfo* fd_exps   = ar.find_tensor(p + "ffn_down_exps.weight");
        if (router_ti && fd_exps && (fgu_exps || (fg_exps && fu_exps))) {
            lw.has_moe = true;
            ++moe_layer_cnt;
            if (!load_float_vec(router_ti, lw.ffn_gate_inp, err)) { destroy(); return false; }
            if (cfg.n_experts <= 0 && router_ti->ne[1] > 0) {
                cfg.n_experts = static_cast<int32_t>(router_ti->ne[1]);
            }
            if (cfg.top_k <= 0) cfg.top_k = std::min(8, cfg.n_experts);
            if (const GgufTensorInfo* rbias = find_first_tensor(ar, {p + "ffn_gate_inp.bias", p + "exp_probs_b.bias"})) {
                if (!load_float_vec(rbias, lw.ffn_gate_inp_bias, err)) { destroy(); return false; }
            }
            if (const GgufTensorInfo* rscale = ar.find_tensor(p + "ffn_gate_inp.scale")) {
                if (!load_float_vec(rscale, lw.ffn_gate_inp_scale, err)) { destroy(); return false; }
            }
            if (const GgufTensorInfo* fn2 = find_first_tensor(ar, {p + "pre_ffw_norm_2.weight", p + "ffn_pre_norm_2.weight"})) {
                if (!load_float_vec(fn2, lw.ffn_pre_norm_2, err)) { destroy(); return false; }
            }
            if (const GgufTensorInfo* fpn2 = find_first_tensor(ar, {p + "post_ffw_norm_2.weight", p + "ffn_post_norm_2.weight"})) {
                if (!load_float_vec(fpn2, lw.ffn_post_norm_2, err)) { destroy(); return false; }
            }
            if (const GgufTensorInfo* dscale = ar.find_tensor(p + "ffn_down_exps.scale")) {
                if (!load_float_vec(dscale, lw.ffn_down_exps_scale, err)) { destroy(); return false; }
            }

            lw.ffn_down_exps = make_view(fd_exps);
            if (cfg.moe_ffn <= 0) {
                cfg.moe_ffn = static_cast<int32_t>(fd_exps->ne[0]);
            }
            const size_t down_rb = ggml_row_bytes(lw.ffn_down_exps.type, static_cast<uint64_t>(cfg.moe_ffn));
            lw.down_exp_stride   = static_cast<uint64_t>(cfg.d_model) * down_rb;

            size_t max_layer_slice = lw.down_exp_stride;
            if (fgu_exps) {
                lw.ffn_gate_up_exps = make_view(fgu_exps);
                const size_t gu_rb = ggml_row_bytes(lw.ffn_gate_up_exps.type, static_cast<uint64_t>(cfg.d_model));
                lw.gate_up_exp_stride = static_cast<uint64_t>(2 * cfg.moe_ffn) * gu_rb;
                max_layer_slice = std::max<size_t>(max_layer_slice, lw.gate_up_exp_stride);
            } else {
                lw.ffn_gate_exps = make_view(fg_exps);
                lw.ffn_up_exps   = make_view(fu_exps);
                const size_t g_rb = ggml_row_bytes(lw.ffn_gate_exps.type, static_cast<uint64_t>(cfg.d_model));
                const size_t u_rb = ggml_row_bytes(lw.ffn_up_exps.type,   static_cast<uint64_t>(cfg.d_model));
                lw.gate_exp_stride = static_cast<uint64_t>(cfg.moe_ffn) * g_rb;
                lw.up_exp_stride   = static_cast<uint64_t>(cfg.moe_ffn) * u_rb;
                max_layer_slice = std::max<size_t>({max_layer_slice, lw.gate_exp_stride, lw.up_exp_stride});
            }
            max_exp_bytes = std::max(max_exp_bytes, max_layer_slice);
        }

        if (const GgufTensorInfo* fpn = find_first_tensor(ar, {p + "post_ffw_norm.weight", p + "ffn_post_norm.weight"})) {
            if (!load_float_vec(fpn, lw.ffn_post_norm, err)) { destroy(); return false; }
        }
        if (const GgufTensorInfo* los = ar.find_tensor(p + "layer_output_scale.weight")) {
            std::vector<float> svec;
            if (!load_float_vec(los, svec, err)) { destroy(); return false; }
            if (!svec.empty()) {
                lw.has_output_scale = true;
                lw.output_scale     = svec[0];
            }
        }

        // Allocate KV cache for non-shared layers
        Gemma4LayerKvState& kv = kv_states_[static_cast<size_t>(l)];
        kv.n_kv_heads = lw.n_kv_heads;
        kv.head_dim   = lw.head_dim;
        if (lw.is_cross_kv_shared) {
            kv.owns_cache   = false;
            kv.source_layer = lw.shared_kv_source_layer;
            kv.kv_capacity  = kv_states_[static_cast<size_t>(lw.shared_kv_source_layer)].kv_capacity;
        } else {
            kv.owns_cache   = true;
            kv.source_layer = l;
            kv.kv_capacity  = (lw.is_swa && cfg.sliding_window > 0)
                ? std::min(cfg.sliding_window, cfg.max_seq_len)
                : cfg.max_seq_len;
            const size_t cache_elems = static_cast<size_t>(kv.kv_capacity) *
                                       static_cast<size_t>(lw.n_kv_heads) *
                                       static_cast<size_t>(lw.head_dim);
            const size_t ver_elems = static_cast<size_t>(DraftTree::kMaxNodes) *
                                     static_cast<size_t>(lw.n_kv_heads) *
                                     static_cast<size_t>(lw.head_dim);
            kv.k_cache.assign(cache_elems, 0.0f);
            kv.v_cache.assign(cache_elems, 0.0f);
            kv.k_verify.assign(ver_elems, 0.0f);
            kv.v_verify.assign(ver_elems, 0.0f);
        }
    }

    // Initialize optional Vulkan runtime & shaders
    (void)init_vulkan_resources(opts);

    // Initialize unified 3-Tier ExpertMemoryManager for MoE models (e.g. 26B-A4B)
    if (moe_layer_cnt > 0 && cfg.n_experts > 0 && max_exp_bytes > 0) {
        int32_t max_slices_per_exp = 2;
        for (int32_t l = 0; l < cfg.n_layers; ++l) {
            const Gemma4LayerWeights& lw = weights_.layers[static_cast<size_t>(l)];
            if (lw.has_moe && !lw.ffn_gate_up_exps.valid()) {
                max_slices_per_exp = 3;
                break;
            }
        }

        ExpertMemoryConfig mcfg{};
        mcfg.arena_budget_mb         = opts.arena_budget_mb;
        mcfg.vram_expert_budget_mb   = opts.vram_expert_budget_mb;
        mcfg.enable_async_prefetch   = opts.enable_async_prefetch;
        mcfg.gmoe_profile_path       = opts.gmoe_profile_path;
        mcfg.moe_cpu_layers          = opts.moe_cpu_layers;
        mcfg.total_layers            = cfg.n_layers;
        mcfg.experts_per_layer       = cfg.n_experts * max_slices_per_exp;
        mcfg.slot_size_bytes         = max_exp_bytes;
        mcfg.allow_host_tier0_fallback = true;
        if (vk_active_) {
            mcfg.is_unified_memory = rt_.caps().is_unified_memory;
            mcfg.uma_shared_alias  = rt_.caps().has_large_rebar_uma;
        }
        mcfg.cpu_fallback = [this](const MoeCpuFallbackRequest& req) {
            if (req.layer_idx >= static_cast<uint32_t>(weights_.layers.size())) return;
            const Gemma4LayerWeights& lw = weights_.layers[req.layer_idx];
            const int32_t d_model = weights_.cfg.d_model;
            const int32_t moe_ffn = weights_.cfg.moe_ffn;

            for (uint32_t b = 0; b < req.batch; ++b) {
                const float* x_tok = req.x_in + static_cast<size_t>(b) * d_model;
                float*       y_tok = req.y_out + static_cast<size_t>(b) * d_model;
                for (uint32_t mi = 0; mi < req.miss_count; ++mi) {
                    const uint32_t slot = req.miss_indices ? req.miss_indices[mi] : mi;
                    if (slot >= req.top_k) continue;
                    const size_t p = static_cast<size_t>(b) * req.top_k + slot;
                    const uint32_t eid = req.expert_ids[p];
                    const float    ewt = req.expert_weights[p];
                    const uint8_t* sptr = (req.expert_slices && req.expert_slices[mi]) ? req.expert_slices[mi] : nullptr;
                    execute_single_gemma4_expert_cpu(lw, d_model, moe_ffn, eid, ewt, x_tok,
                                                     sptr, nullptr, nullptr, y_tok,
                                                     moe_fb_sg_, moe_fb_su_, moe_fb_tmp_);
                }
            }
        };

        if (!expert_mem_.init(mcfg, vk_active_ ? &rt_ : nullptr, err)) {
            destroy();
            return false;
        }

        // Register separate slice keys per expert tensor (gate_up/down or gate/up/down)
        // so ExpertMemoryManager never reads out-of-bounds across separate GGUF tensors.
        const uint32_t u_n_exp = static_cast<uint32_t>(cfg.n_experts);
        for (int32_t l = 0; l < cfg.n_layers; ++l) {
            const Gemma4LayerWeights& lw = weights_.layers[static_cast<size_t>(l)];
            if (!lw.has_moe) continue;
            const uint32_t u_layer = static_cast<uint32_t>(l);
            for (uint32_t e = 0; e < u_n_exp; ++e) {
                if (lw.ffn_gate_up_exps.valid()) {
                    ExpertSliceSource gu_src{};
                    gu_src.host_ptr  = lw.ffn_gate_up_exps.host_ptr + static_cast<size_t>(e) * static_cast<size_t>(lw.gate_up_exp_stride);
                    gu_src.byte_size = static_cast<size_t>(lw.gate_up_exp_stride);
                    expert_mem_.register_expert_slice(ExpertKey::make(u_layer, e), gu_src);

                    ExpertSliceSource d_src{};
                    d_src.host_ptr   = lw.ffn_down_exps.host_ptr + static_cast<size_t>(e) * static_cast<size_t>(lw.down_exp_stride);
                    d_src.byte_size  = static_cast<size_t>(lw.down_exp_stride);
                    expert_mem_.register_expert_slice(ExpertKey::make(u_layer, u_n_exp + e), d_src);
                } else {
                    ExpertSliceSource g_src{};
                    g_src.host_ptr   = lw.ffn_gate_exps.host_ptr + static_cast<size_t>(e) * static_cast<size_t>(lw.gate_exp_stride);
                    g_src.byte_size  = static_cast<size_t>(lw.gate_exp_stride);
                    expert_mem_.register_expert_slice(ExpertKey::make(u_layer, e), g_src);

                    ExpertSliceSource u_src{};
                    u_src.host_ptr   = lw.ffn_up_exps.host_ptr + static_cast<size_t>(e) * static_cast<size_t>(lw.up_exp_stride);
                    u_src.byte_size  = static_cast<size_t>(lw.up_exp_stride);
                    expert_mem_.register_expert_slice(ExpertKey::make(u_layer, u_n_exp + e), u_src);

                    ExpertSliceSource d_src{};
                    d_src.host_ptr   = lw.ffn_down_exps.host_ptr + static_cast<size_t>(e) * static_cast<size_t>(lw.down_exp_stride);
                    d_src.byte_size  = static_cast<size_t>(lw.down_exp_stride);
                    expert_mem_.register_expert_slice(ExpertKey::make(u_layer, 2u * u_n_exp + e), d_src);
                }
            }
        }
    }

    // Allocate reusable host scratch buffers
    const int32_t max_q_dim  = cfg.n_heads * max_head_dim;
    const int32_t max_kv_dim = max_kv_heads * max_head_dim;
    x_.assign(static_cast<size_t>(cfg.d_model), 0.0f);
    x0_.assign(static_cast<size_t>(cfg.d_model), 0.0f);
    if (ple_.is_direct_token_mode() && cfg.ple_dim > 0) {
        const size_t total_ple = static_cast<size_t>(cfg.n_layers) * static_cast<size_t>(cfg.ple_dim);
        ple_all_.assign(total_ple, 0.0f);
        ple_tok_scratch_.assign(total_ple, 0.0f);
    }
    attn_in_.assign(static_cast<size_t>(cfg.d_model), 0.0f);
    q_buf_.assign(static_cast<size_t>(max_q_dim), 0.0f);
    k_buf_.assign(static_cast<size_t>(max_kv_dim), 0.0f);
    v_buf_.assign(static_cast<size_t>(max_kv_dim), 0.0f);
    attn_out_.assign(static_cast<size_t>(max_q_dim), 0.0f);
    attn_proj_.assign(static_cast<size_t>(cfg.d_model), 0.0f);
    attn_res_.assign(static_cast<size_t>(cfg.d_model), 0.0f);
    head_scores_.assign(static_cast<size_t>(cfg.max_seq_len + DraftTree::kMaxNodes), 0.0f);

    const int32_t ffn_buf_dim = std::max(1, cfg.ffn_dim);
    ffn_in_.assign(static_cast<size_t>(cfg.d_model), 0.0f);
    ffn_gate_.assign(static_cast<size_t>(ffn_buf_dim), 0.0f);
    ffn_up_.assign(static_cast<size_t>(ffn_buf_dim), 0.0f);
    ffn_act_.assign(static_cast<size_t>(ffn_buf_dim), 0.0f);
    ffn_out_.assign(static_cast<size_t>(cfg.d_model), 0.0f);

    if (moe_layer_cnt > 0) {
        const size_t n_exp = static_cast<size_t>(std::max(1, cfg.n_experts));
        const size_t k_cnt = static_cast<size_t>(std::max(1, cfg.top_k));
        const size_t sl_cnt = k_cnt * size_t(3);
        moe_in_.assign(static_cast<size_t>(cfg.d_model), 0.0f);
        router_in_.assign(static_cast<size_t>(cfg.d_model), 0.0f);
        router_logits_.assign(n_exp, 0.0f);
        router_probs_.assign(n_exp, 0.0f);
        router_idx_.assign(n_exp, 0);
        moe_out_.assign(static_cast<size_t>(cfg.d_model), 0.0f);
        moe_topk_ids_.assign(k_cnt, 0u);
        moe_topk_wts_.assign(k_cnt, 0.0f);
        moe_slice_ids_.assign(sl_cnt, 0u);
        moe_resolved_slots_.assign(sl_cnt, UINT32_MAX);
        moe_miss_indices_.assign(sl_cnt, 0u);
        moe_miss_expert_indices_.assign(k_cnt, 0u);
        moe_miss_ptrs_.assign(k_cnt, nullptr);
        moe_miss_bytes_.assign(k_cnt, 0);
        moe_sg_.assign(static_cast<size_t>(std::max(1, cfg.moe_ffn)), 0.0f);
        moe_su_.assign(static_cast<size_t>(std::max(1, cfg.moe_ffn)), 0.0f);
        moe_fb_sg_.assign(static_cast<size_t>(std::max(1, cfg.moe_ffn)), 0.0f);
        moe_fb_su_.assign(static_cast<size_t>(std::max(1, cfg.moe_ffn)), 0.0f);
        moe_fb_tmp_.assign(static_cast<size_t>(std::max({cfg.d_model, cfg.moe_ffn, 256})), 0.0f);
    }
    ffn_combined_.assign(static_cast<size_t>(cfg.d_model), 0.0f);
    out_norm_.assign(static_cast<size_t>(cfg.d_model), 0.0f);
    logits_buf_.assign(static_cast<size_t>(cfg.max_verify_k) * static_cast<size_t>(cfg.vocab_size), 0.0f);
    dequant_tmp_.assign(static_cast<size_t>(std::max({cfg.d_model, ffn_buf_dim, max_q_dim, cfg.moe_ffn, 256})), 0.0f);
    rope_cos_.assign(static_cast<size_t>(std::max(1, max_head_dim / 2)), 0.0f);
    rope_sin_.assign(static_cast<size_t>(std::max(1, max_head_dim / 2)), 0.0f);

    cur_pos_     = 0;
    initialized_ = true;
    return true;
}

// ============================================================================
// Forward Pass Internals (100% Parity with Gemma4Model.cs)
// ============================================================================
void Gemma4Runner::run_attention_cpu(int32_t layer_idx,
                                     int32_t q_pos,
                                     bool is_verify_node,
                                     int32_t verify_node_idx,
                                     int32_t verify_base_pos,
                                     uint32_t verify_anc_mask,
                                     const int32_t* verify_node_pos) {
    const Gemma4Config& cfg       = weights_.cfg;
    const Gemma4LayerWeights& lw  = weights_.layers[static_cast<size_t>(layer_idx)];
    const int32_t d_model         = cfg.d_model;
    const int32_t n_heads         = cfg.n_heads;
    const int32_t head_dim        = lw.head_dim;
    const int32_t total_q_dim     = n_heads * head_dim;

    // 1. Attention pre-norm
    rms_norm(x_.data(), lw.attn_norm.data(), attn_in_.data(), d_model, cfg.rms_eps);

    // 2. Q projection + per-head Q-norm + Q RoPE
    matvec_cpu(lw.attn_q, attn_in_.data(), q_buf_.data(), d_model, total_q_dim, dequant_tmp_);
    const float* qn_w = lw.attn_q_norm.empty() ? nullptr : lw.attn_q_norm.data();
    for (int32_t h = 0; h < n_heads; ++h) {
        float* qh = q_buf_.data() + static_cast<size_t>(h) * head_dim;
        rms_norm(qh, qn_w, qh, head_dim, cfg.rms_eps);
    }

    const float   freq_base    = lw.is_swa ? cfg.rope_freq_base_swa : cfg.rope_freq_base;
    const int32_t rope_dim     = lw.is_swa
        ? (cfg.rope_dim_swa > 0 ? cfg.rope_dim_swa : head_dim)
        : (cfg.rope_dim > 0 ? cfg.rope_dim : head_dim);
    const float*  rope_freqs   = (!lw.is_swa && !weights_.rope_freqs.empty()) ? weights_.rope_freqs.data() : nullptr;
    const size_t  rf_len       = weights_.rope_freqs.size();
    apply_rope_neox(q_buf_.data(), n_heads, head_dim, rope_dim, q_pos, freq_base, rope_freqs, rf_len,
                    rope_cos_, rope_sin_);

    // 3. K & V projections (unless cross-layer shared KV)
    int32_t kv_src_layer = layer_idx;
    if (!lw.is_cross_kv_shared) {
        const int32_t n_kv_heads  = lw.n_kv_heads;
        const int32_t total_kv_dim = n_kv_heads * head_dim;

        matvec_cpu(lw.attn_k, attn_in_.data(), k_buf_.data(), d_model, total_kv_dim, dequant_tmp_);
        if (lw.attn_v.valid()) {
            matvec_cpu(lw.attn_v, attn_in_.data(), v_buf_.data(), d_model, total_kv_dim, dequant_tmp_);
        } else {
            // Intra-layer K=V: copy un-normalized K projection BEFORE K-norm & V-norm!
            std::memcpy(v_buf_.data(), k_buf_.data(), static_cast<size_t>(total_kv_dim) * sizeof(float));
        }

        const float* kn_w = lw.attn_k_norm.empty() ? nullptr : lw.attn_k_norm.data();
        for (int32_t h = 0; h < n_kv_heads; ++h) {
            float* kh = k_buf_.data() + static_cast<size_t>(h) * head_dim;
            rms_norm(kh, kn_w, kh, head_dim, cfg.rms_eps);
            float* vh = v_buf_.data() + static_cast<size_t>(h) * head_dim;
            // Unweighted V-norm!
            rms_norm(vh, nullptr, vh, head_dim, cfg.rms_eps);
        }
        apply_rope_neox(k_buf_.data(), n_kv_heads, head_dim, rope_dim, q_pos, freq_base, rope_freqs, rf_len,
                        rope_cos_, rope_sin_);

        Gemma4LayerKvState& kv = kv_states_[static_cast<size_t>(layer_idx)];
        if (is_verify_node) {
            const size_t dst_off = static_cast<size_t>(verify_node_idx) * static_cast<size_t>(total_kv_dim);
            std::memcpy(kv.k_verify.data() + dst_off, k_buf_.data(), static_cast<size_t>(total_kv_dim) * sizeof(float));
            std::memcpy(kv.v_verify.data() + dst_off, v_buf_.data(), static_cast<size_t>(total_kv_dim) * sizeof(float));
        } else {
            const int32_t slot = (lw.is_swa && kv.kv_capacity > 0) ? (q_pos % kv.kv_capacity) : q_pos;
            if (slot >= 0 && slot < kv.kv_capacity) {
                const size_t dst_off = static_cast<size_t>(slot) * static_cast<size_t>(total_kv_dim);
                std::memcpy(kv.k_cache.data() + dst_off, k_buf_.data(), static_cast<size_t>(total_kv_dim) * sizeof(float));
                std::memcpy(kv.v_cache.data() + dst_off, v_buf_.data(), static_cast<size_t>(total_kv_dim) * sizeof(float));
            }
        }
    } else {
        kv_src_layer = lw.shared_kv_source_layer;
    }

    // 4. Attention context calculation (attn_scale = 1.0f + optional attn_logit_softcapping)
    const Gemma4LayerKvState& kv_src = kv_states_[static_cast<size_t>(kv_src_layer)];
    const int32_t n_kv_src           = kv_src.n_kv_heads;
    const int32_t src_head_dim       = kv_src.head_dim;
    const int32_t group_ratio        = std::max(1, n_heads / n_kv_src);

    const int32_t window_start = (lw.is_swa && cfg.sliding_window > 0)
        ? std::max(0, q_pos - cfg.sliding_window + 1)
        : 0;
    const int32_t committed_end = is_verify_node ? verify_base_pos : (q_pos + 1);
    const int32_t n_committed   = std::max(0, committed_end - window_start);

    std::fill_n(attn_out_.data(), total_q_dim, 0.0f);

    const float softcap = cfg.attn_logit_softcapping;
    const float inv_cap = (softcap > 0.0f) ? (1.0f / softcap) : 0.0f;

    for (int32_t h = 0; h < n_heads; ++h) {
        const int32_t kv_h    = h / group_ratio;
        const float*  q_head  = q_buf_.data() + static_cast<size_t>(h) * src_head_dim;
        float*        out_h   = attn_out_.data() + static_cast<size_t>(h) * src_head_dim;

        int32_t score_cnt = 0;
        for (int32_t p = window_start; p < committed_end; ++p) {
            const int32_t slot = (lw.is_swa && kv_src.kv_capacity > 0) ? (p % kv_src.kv_capacity) : p;
            const size_t  koff = (static_cast<size_t>(slot) * n_kv_src + kv_h) * src_head_dim;
            float score = dot_f32(q_head, kv_src.k_cache.data() + koff, src_head_dim); // attn_scale == 1.0f
            if (softcap > 0.0f) {
                score = softcap * std::tanh(score * inv_cap);
            }
            head_scores_[static_cast<size_t>(score_cnt++)] = score;
        }

        int32_t ver_nodes[DraftTree::kMaxNodes]{};
        int32_t n_ver = 0;
        if (is_verify_node) {
            for (int32_t rel = 0; rel <= verify_node_idx; ++rel) {
                if (((verify_anc_mask >> static_cast<uint32_t>(rel)) & 1u) == 0u) continue;
                const int32_t rpos = verify_node_pos ? verify_node_pos[rel] : (verify_base_pos + rel);
                if (rpos < window_start) continue;
                const size_t koff = (static_cast<size_t>(rel) * n_kv_src + kv_h) * src_head_dim;
                float score = dot_f32(q_head, kv_src.k_verify.data() + koff, src_head_dim);
                if (softcap > 0.0f) {
                    score = softcap * std::tanh(score * inv_cap);
                }
                head_scores_[static_cast<size_t>(score_cnt++)] = score;
                ver_nodes[n_ver++] = rel;
            }
        }

        softmax_inplace(head_scores_.data(), score_cnt);

        for (int32_t idx = 0; idx < n_committed; ++idx) {
            const float prob = head_scores_[static_cast<size_t>(idx)];
            if (prob == 0.0f) continue;
            const int32_t p    = window_start + idx;
            const int32_t slot = (lw.is_swa && kv_src.kv_capacity > 0) ? (p % kv_src.kv_capacity) : p;
            const size_t  voff = (static_cast<size_t>(slot) * n_kv_src + kv_h) * src_head_dim;
            const float*  vp   = kv_src.v_cache.data() + voff;
            for (int32_t d = 0; d < src_head_dim; ++d) {
                out_h[d] += prob * vp[d];
            }
        }
        for (int32_t vi = 0; vi < n_ver; ++vi) {
            const float prob = head_scores_[static_cast<size_t>(n_committed + vi)];
            if (prob == 0.0f) continue;
            const int32_t rel  = ver_nodes[vi];
            const size_t  voff = (static_cast<size_t>(rel) * n_kv_src + kv_h) * src_head_dim;
            const float*  vp   = kv_src.v_verify.data() + voff;
            for (int32_t d = 0; d < src_head_dim; ++d) {
                out_h[d] += prob * vp[d];
            }
        }
    }

    // 5. Output projection + optional post_attention_norm + residual add
    matvec_cpu(lw.attn_output, attn_out_.data(), attn_proj_.data(), total_q_dim, d_model, dequant_tmp_);
    if (!lw.attn_post_norm.empty()) {
        rms_norm(attn_proj_.data(), lw.attn_post_norm.data(), attn_proj_.data(), d_model, cfg.rms_eps);
    }
    for (int32_t i = 0; i < d_model; ++i) {
        attn_res_[static_cast<size_t>(i)] = x_[static_cast<size_t>(i)] + attn_proj_[static_cast<size_t>(i)];
    }
}

void Gemma4Runner::run_ffn_cpu(int32_t layer_idx) {
    const Gemma4Config& cfg      = weights_.cfg;
    const Gemma4LayerWeights& lw = weights_.layers[static_cast<size_t>(layer_idx)];
    const int32_t d_model        = cfg.d_model;
    const int32_t ffn_dim        = cfg.ffn_dim;

    if (lw.ffn_gate.valid() && lw.ffn_up.valid() && lw.ffn_down.valid() && ffn_dim > 0) {
        rms_norm(attn_res_.data(),
                 lw.ffn_norm.empty() ? nullptr : lw.ffn_norm.data(),
                 ffn_in_.data(),
                 d_model,
                 cfg.rms_eps);
        matvec_cpu(lw.ffn_gate, ffn_in_.data(), ffn_gate_.data(), d_model, ffn_dim, dequant_tmp_);
        matvec_cpu(lw.ffn_up,   ffn_in_.data(), ffn_up_.data(),   d_model, ffn_dim, dequant_tmp_);
        for (int32_t i = 0; i < ffn_dim; ++i) {
            ffn_act_[static_cast<size_t>(i)] =
                gelu_tanh(ffn_gate_[static_cast<size_t>(i)]) * ffn_up_[static_cast<size_t>(i)];
        }
        matvec_cpu(lw.ffn_down, ffn_act_.data(), ffn_out_.data(), ffn_dim, d_model, dequant_tmp_);
        if (!lw.ffn_post_norm_1.empty()) {
            rms_norm(ffn_out_.data(), lw.ffn_post_norm_1.data(), ffn_out_.data(), d_model, cfg.rms_eps);
        }
    } else {
        std::fill_n(ffn_out_.data(), d_model, 0.0f);
    }
}

void Gemma4Runner::run_moe_cpu(int32_t layer_idx) {
    const Gemma4Config& cfg      = weights_.cfg;
    const Gemma4LayerWeights& lw = weights_.layers[static_cast<size_t>(layer_idx)];
    const int32_t d_model        = cfg.d_model;

    if (!lw.has_moe || cfg.n_experts <= 0 || cfg.top_k <= 0) {
        std::memcpy(ffn_combined_.data(), ffn_out_.data(), static_cast<size_t>(d_model) * sizeof(float));
        return;
    }

    // 1. Expert FFN input: h2 = RMSNorm(x, pre_ffw_norm_2 / ffn_pre_norm_2)
    const float* pre2_w = !lw.ffn_pre_norm_2.empty()
        ? lw.ffn_pre_norm_2.data()
        : (lw.ffn_norm.empty() ? nullptr : lw.ffn_norm.data());
    rms_norm(attn_res_.data(), pre2_w, moe_in_.data(), d_model, cfg.rms_eps);

    // 2. Router input (distinct from h2!): RMSNorm(x, nullptr) / sqrt(d_model) * ffn_gate_inp.scale
    rms_norm(attn_res_.data(), nullptr, router_in_.data(), d_model, cfg.rms_eps);
    const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(d_model));
    if (!lw.ffn_gate_inp_scale.empty()) {
        for (int32_t i = 0; i < d_model; ++i) {
            router_in_[static_cast<size_t>(i)] *= inv_sqrt_d * lw.ffn_gate_inp_scale[static_cast<size_t>(i)];
        }
    } else {
        for (int32_t i = 0; i < d_model; ++i) {
            router_in_[static_cast<size_t>(i)] *= inv_sqrt_d;
        }
    }

    // 3. Router logits & softmax Top-K with renormalization
    for (int32_t e = 0; e < cfg.n_experts; ++e) {
        const float* row = lw.ffn_gate_inp.data() + static_cast<size_t>(e) * d_model;
        float v = dot_f32(row, router_in_.data(), d_model);
        if (!lw.ffn_gate_inp_bias.empty()) {
            v += lw.ffn_gate_inp_bias[static_cast<size_t>(e)];
        }
        router_logits_[static_cast<size_t>(e)] = v;
    }

    softmax_topk_renorm(router_logits_.data(), cfg.n_experts, cfg.top_k,
                        moe_topk_ids_.data(), moe_topk_wts_.data(),
                        router_probs_, router_idx_);

    // 4. Route through unified ExpertMemoryManager (Tier 0/1/2 + >60% miss CPU fallback)
    std::fill_n(moe_out_.data(), d_model, 0.0f);

    const uint32_t u_layer      = static_cast<uint32_t>(layer_idx);
    const uint32_t u_k          = static_cast<uint32_t>(cfg.top_k);
    const uint32_t u_n_exp      = static_cast<uint32_t>(cfg.n_experts);
    const bool     fused_gu     = lw.ffn_gate_up_exps.valid();
    const uint32_t n_parts      = fused_gu ? 2u : 3u;
    const uint32_t total_slices = u_k * n_parts;

    if (moe_slice_ids_.size() < total_slices) moe_slice_ids_.resize(total_slices);
    if (moe_resolved_slots_.size() < total_slices) moe_resolved_slots_.resize(total_slices);
    if (moe_miss_indices_.size() < total_slices) moe_miss_indices_.resize(total_slices);

    for (uint32_t k = 0; k < u_k; ++k) {
        const uint32_t eid = moe_topk_ids_[k];
        moe_slice_ids_[k * n_parts + 0u] = eid;
        if (fused_gu) {
            moe_slice_ids_[k * 2u + 1u] = u_n_exp + eid;
        } else {
            moe_slice_ids_[k * 3u + 1u] = u_n_exp + eid;
            moe_slice_ids_[k * 3u + 2u] = 2u * u_n_exp + eid;
        }
    }

    expert_mem_.prefetch_experts(u_layer, moe_slice_ids_.data(), total_slices);

    std::fill_n(moe_resolved_slots_.data(), total_slices, UINT32_MAX);
    std::fill_n(moe_miss_indices_.data(), total_slices, 0u);
    uint32_t miss_count = 0;
    expert_mem_.wait_and_resolve(u_layer, moe_slice_ids_.data(), total_slices,
                                 moe_resolved_slots_.data(), moe_miss_indices_.data(), &miss_count);

    // Execute Tier-0 hit slices (from Tier 0 host-mapped/UMA pool) and dispatch misses
    const bool forced_cpu = expert_mem_.is_layer_forced_cpu(u_layer);
    const bool cpu_split  = forced_cpu || ExpertMemoryManager::should_cpu_split(miss_count, total_slices);

    // Use avx512::moe_routed_forward fast path when moe_ffn is 256-aligned (or F32/BF16 down_type) and weights are contiguous
    const bool can_use_avx512_moe = !fused_gu &&
        ((cfg.moe_ffn % 256) == 0 ||
         (lw.ffn_down_exps.type == GgmlType::F32 || lw.ffn_down_exps.type == GgmlType::BF16)) &&
        ((cfg.d_model % 256) == 0 ||
         (lw.ffn_gate_exps.type == GgmlType::F32 || lw.ffn_gate_exps.type == GgmlType::BF16));

    if (cpu_split && miss_count == total_slices && can_use_avx512_moe) {
        avx512::MoeCpuLayerParams mp{};
        mp.gate_type       = lw.ffn_gate_exps.type;
        mp.up_type         = lw.ffn_up_exps.type;
        mp.down_type       = lw.ffn_down_exps.type;
        mp.gate_exps       = lw.ffn_gate_exps.host_ptr;
        mp.up_exps         = lw.ffn_up_exps.host_ptr;
        mp.down_exps       = lw.ffn_down_exps.host_ptr;
        mp.gate_exp_stride = lw.gate_exp_stride;
        mp.up_exp_stride   = lw.up_exp_stride;
        mp.down_exp_stride = lw.down_exp_stride;
        mp.d_model         = d_model;
        mp.moe_ffn         = cfg.moe_ffn;
        mp.shared_ffn      = 0;
        mp.n_experts       = cfg.n_experts;
        mp.top_k           = cfg.top_k;
        mp.activation      = avx512::MoeActivation::GeluGlu;
        mp.down_exps_scale = lw.ffn_down_exps_scale.empty() ? nullptr : lw.ffn_down_exps_scale.data();
        avx512::moe_routed_forward(mp, moe_in_.data(), moe_topk_ids_.data(), moe_topk_wts_.data(),
                                   nullptr, nullptr, nullptr, moe_out_.data(), 1);
        expert_mem_.record_cpu_split();
    } else {
        auto resolve_slice_ptr = [&](uint32_t idx, std::vector<uint8_t>& scr) -> const uint8_t* {
            const uint32_t slot = moe_resolved_slots_[idx];
            if (slot != UINT32_MAX) {
                return static_cast<const uint8_t*>(expert_mem_.slot_host_ptr(slot));
            }
            if (cpu_split) {
                return nullptr;
            }
            const ExpertKey skey = ExpertKey::make(u_layer, moe_slice_ids_[idx]);
            const uint32_t promoted = expert_mem_.promote_to_tier0(skey);
            if (promoted != UINT32_MAX) {
                return static_cast<const uint8_t*>(expert_mem_.slot_host_ptr(promoted));
            }
            return expert_mem_.acquire_host_slice(skey, scr);
        };

        uint32_t n_miss_exps = 0;
        for (uint32_t k = 0; k < u_k; ++k) {
            bool all_hit = true;
            for (uint32_t p = 0; p < n_parts; ++p) {
                if (moe_resolved_slots_[k * n_parts + p] == UINT32_MAX) {
                    all_hit = false;
                    break;
                }
            }
            if (cpu_split && !all_hit) {
                moe_miss_expert_indices_[n_miss_exps++] = k;
                continue;
            }
            const uint8_t* gu_ptr   = resolve_slice_ptr(k * n_parts + 0u, moe_scr_g_);
            const uint8_t* up_ptr   = fused_gu ? nullptr : resolve_slice_ptr(k * 3u + 1u, moe_scr_u_);
            const uint8_t* down_ptr = resolve_slice_ptr(k * n_parts + (fused_gu ? 1u : 2u), moe_scr_d_);
            execute_single_gemma4_expert_cpu(lw, d_model, cfg.moe_ffn,
                                             moe_topk_ids_[k], moe_topk_wts_[k], moe_in_.data(),
                                             gu_ptr, up_ptr, down_ptr,
                                             moe_out_.data(), moe_sg_, moe_su_, dequant_tmp_);
        }
        if (n_miss_exps > 0) {
            std::fill_n(moe_miss_ptrs_.data(), n_miss_exps, nullptr);
            std::fill_n(moe_miss_bytes_.data(), n_miss_exps, size_t(0));
            MoeCpuFallbackRequest req{};
            req.layer_idx      = u_layer;
            req.batch          = 1;
            req.top_k          = u_k;
            req.expert_ids     = moe_topk_ids_.data();
            req.miss_indices   = moe_miss_expert_indices_.data();
            req.miss_count     = n_miss_exps;
            req.expert_slices  = moe_miss_ptrs_.data();
            req.slice_bytes    = moe_miss_bytes_.data();
            req.x_in           = moe_in_.data();
            req.expert_weights = moe_topk_wts_.data();
            req.y_out          = moe_out_.data();
            expert_mem_.invoke_cpu_fallback(req);
        }
    }

    expert_mem_.release_pins(u_layer, moe_slice_ids_.data(), total_slices);

    if (!lw.ffn_post_norm_2.empty()) {
        rms_norm(moe_out_.data(), lw.ffn_post_norm_2.data(), moe_out_.data(), d_model, cfg.rms_eps);
    }
    for (int32_t i = 0; i < d_model; ++i) {
        ffn_combined_[static_cast<size_t>(i)] = ffn_out_[static_cast<size_t>(i)] + moe_out_[static_cast<size_t>(i)];
    }
}

bool Gemma4Runner::forward_token_internal(int32_t token_id,
                                          int32_t q_pos,
                                          bool is_verify_node,
                                          int32_t verify_node_idx,
                                          int32_t verify_base_pos,
                                          uint32_t verify_anc_mask,
                                          const int32_t* verify_node_pos,
                                          float* out_logits,
                                          bool compute_logits) {
    if (!initialized_) return false;
    const Gemma4Config& cfg = weights_.cfg;
    if (token_id < 0 || token_id >= cfg.vocab_size) return false;

    const int32_t d_model = cfg.d_model;

    // 1. Token embedding lookup scaled by sqrt(d_model)
    const size_t emb_rb = ggml_row_bytes(weights_.tok_embd.type, static_cast<uint64_t>(d_model));
    dequant_row(weights_.tok_embd.type,
                weights_.tok_embd.host_ptr + static_cast<size_t>(token_id) * emb_rb,
                x_.data(),
                d_model);
    const float emb_scale = std::sqrt(static_cast<float>(d_model));
    for (int32_t i = 0; i < d_model; ++i) {
        x_[static_cast<size_t>(i)] *= emb_scale;
    }

    // 2. Direct PLE precomputation from x0
    const bool has_direct_ple = ple_.is_direct_token_mode() && cfg.ple_dim > 0;
    if (has_direct_ple) {
        std::memcpy(x0_.data(), x_.data(), static_cast<size_t>(d_model) * sizeof(float));
        if (!ple_.compute_direct_token_inputs(token_id, x0_.data(), ple_all_.data(), ple_tok_scratch_.data())) {
            return false;
        }
    }

    // 3. Transformer layers
    for (int32_t l = 0; l < cfg.n_layers; ++l) {
        run_attention_cpu(l, q_pos, is_verify_node, verify_node_idx, verify_base_pos, verify_anc_mask, verify_node_pos);
        run_ffn_cpu(l);
        run_moe_cpu(l);

        const Gemma4LayerWeights& lw = weights_.layers[static_cast<size_t>(l)];
        if (!lw.ffn_post_norm.empty()) {
            rms_norm(ffn_combined_.data(), lw.ffn_post_norm.data(), ffn_combined_.data(), d_model, cfg.rms_eps);
        }
        for (int32_t i = 0; i < d_model; ++i) {
            x_[static_cast<size_t>(i)] = attn_res_[static_cast<size_t>(i)] + ffn_combined_[static_cast<size_t>(i)];
        }

        if (has_direct_ple && ple_.direct_layer(l) != nullptr) {
            ple_.apply_direct_ple_layer(l,
                                        ple_all_.data() + static_cast<size_t>(l) * cfg.ple_dim,
                                        x_.data(),
                                        /*apply_output_scale=*/false);
        }

        if (lw.has_output_scale) {
            const float s = lw.output_scale;
            for (int32_t i = 0; i < d_model; ++i) {
                x_[static_cast<size_t>(i)] *= s;
            }
        }
    }

    // 4. Final norm + LM head + optional final_logit_softcapping
    if (compute_logits) {
        rms_norm(x_.data(), weights_.output_norm.data(), out_norm_.data(), d_model, cfg.rms_eps);
        float* dst_logits = out_logits
            ? out_logits
            : (logits_buf_.data() + static_cast<size_t>(is_verify_node ? verify_node_idx : 0) * cfg.vocab_size);
        matvec_cpu(weights_.output, out_norm_.data(), dst_logits, d_model, cfg.vocab_size, dequant_tmp_);

        if (cfg.final_logit_softcapping > 0.0f) {
            const float cap     = cfg.final_logit_softcapping;
            const float inv_cap = 1.0f / cap;
            for (int32_t v = 0; v < cfg.vocab_size; ++v) {
                dst_logits[v] = cap * std::tanh(dst_logits[v] * inv_cap);
            }
        }
        if (!is_verify_node && out_logits && out_logits != logits_buf_.data() &&
            logits_buf_.size() >= static_cast<size_t>(cfg.vocab_size)) {
            std::memcpy(logits_buf_.data(), out_logits, static_cast<size_t>(cfg.vocab_size) * sizeof(float));
        }
    }

    if (!is_verify_node && q_pos >= cur_pos_) {
        cur_pos_ = q_pos + 1;
    }
    return true;
}

bool Gemma4Runner::prefill(const int32_t* tokens,
                           int32_t n_tokens,
                           int32_t start_pos,
                           float* out_logits,
                           bool compute_logits) {
    if (!initialized_ || (!tokens && n_tokens > 0) || n_tokens < 0) return false;
    if (n_tokens == 0) return true;
    if (start_pos + n_tokens > weights_.cfg.max_seq_len) return false;

    for (int32_t i = 0; i < n_tokens; ++i) {
        const bool is_last = (i + 1 == n_tokens);
        if (!forward_token_internal(tokens[i],
                                    start_pos + i,
                                    /*is_verify_node=*/false,
                                    /*verify_node_idx=*/0,
                                    /*verify_base_pos=*/0,
                                    /*verify_anc_mask=*/0u,
                                    /*verify_node_pos=*/nullptr,
                                    is_last ? out_logits : nullptr,
                                    is_last && compute_logits)) {
            return false;
        }
    }
    return true;
}

int32_t Gemma4Runner::forward_single(int32_t token_id,
                                     int32_t pos,
                                     float* out_logits,
                                     bool compute_logits) {
    if (!forward_token_internal(token_id,
                                pos,
                                /*is_verify_node=*/false,
                                /*verify_node_idx=*/0,
                                /*verify_base_pos=*/0,
                                /*verify_anc_mask=*/0u,
                                /*verify_node_pos=*/nullptr,
                                out_logits,
                                compute_logits)) {
        return -1;
    }
    if (!compute_logits) return 0;
    const float* lptr = out_logits ? out_logits : logits_buf_.data();
    return avx512::sample_greedy(lptr, weights_.cfg.vocab_size, nullptr);
}

bool Gemma4Runner::forward_verify_tree(const DraftTree& tree,
                                       int32_t start_pos,
                                       bool compute_logits) {
    if (!initialized_ || !tree.is_valid()) return false;
    if (start_pos + tree.num_nodes > weights_.cfg.max_seq_len) return false;

    int32_t node_pos[DraftTree::kMaxNodes]{};
    tree.fill_node_positions(start_pos, node_pos);

    for (int32_t i = 0; i < tree.num_nodes; ++i) {
        float* node_logits = logits_buf_.data() + static_cast<size_t>(i) * weights_.cfg.vocab_size;
        if (!forward_token_internal(tree.token_ids[i],
                                    node_pos[i],
                                    /*is_verify_node=*/true,
                                    /*verify_node_idx=*/i,
                                    /*verify_base_pos=*/start_pos,
                                    tree.ancestor_mask[i],
                                    node_pos,
                                    node_logits,
                                    compute_logits)) {
            return false;
        }
    }

    last_verify_tree_      = tree;
    last_verify_start_pos_ = start_pos;
    has_last_verify_       = true;
    return true;
}

bool Gemma4Runner::commit_verify_path(const int32_t* accept_nodes,
                                      int32_t n_accept,
                                      int32_t start_pos) {
    if (!initialized_ || !has_last_verify_ || !accept_nodes || n_accept <= 0) return false;
    if (n_accept > DraftTree::kMaxNodes || start_pos + n_accept > weights_.cfg.max_seq_len) return false;

    for (int32_t l = 0; l < weights_.cfg.n_layers; ++l) {
        Gemma4LayerKvState& kv = kv_states_[static_cast<size_t>(l)];
        if (!kv.owns_cache) continue;
        const Gemma4LayerWeights& lw = weights_.layers[static_cast<size_t>(l)];
        const size_t stride = static_cast<size_t>(kv.n_kv_heads) * static_cast<size_t>(kv.head_dim);

        for (int32_t d = 0; d < n_accept; ++d) {
            const int32_t node = accept_nodes[d];
            if (node < 0 || node >= last_verify_tree_.num_nodes) return false;
            const int32_t dst_pos  = start_pos + d;
            const int32_t dst_slot = (lw.is_swa && kv.kv_capacity > 0) ? (dst_pos % kv.kv_capacity) : dst_pos;
            std::memcpy(kv.k_cache.data() + static_cast<size_t>(dst_slot) * stride,
                        kv.k_verify.data() + static_cast<size_t>(node) * stride,
                        stride * sizeof(float));
            std::memcpy(kv.v_cache.data() + static_cast<size_t>(dst_slot) * stride,
                        kv.v_verify.data() + static_cast<size_t>(node) * stride,
                        stride * sizeof(float));
        }
    }

    cur_pos_ = start_pos + n_accept;
    if (drafter_) {
        drafter_->commit_accepted(nullptr, n_accept, accept_nodes);
    }
    return true;
}

SpeculativeTargetView Gemma4Runner::target_view() const noexcept {
    SpeculativeTargetView v{};
    v.embed_bda         = weights_.tok_embd.bda;
    v.lm_head_bda       = weights_.output.bda;
    v.tok_embd_host_ptr = weights_.tok_embd.host_ptr;
    v.tok_embd_type     = static_cast<int32_t>(weights_.tok_embd.type);
    v.lm_head_type      = static_cast<int32_t>(weights_.output.type);
    v.d_model           = weights_.cfg.d_model;
    v.vocab_size        = weights_.cfg.vocab_size;
    v.n_layers          = weights_.cfg.n_layers;
    return v;
}

int32_t Gemma4Runner::step(int32_t token_id,
                           int32_t pos,
                           const strix_gen_params_t& gen_params,
                           int32_t* out_tokens,
                           int32_t max_out,
                           float* out_logits) {
    last_step_committed_tree_ = false;
    if (!initialized_ || !out_tokens || max_out <= 0) return -1;
    if (gen_params.seed != 0) rng_state_ = gen_params.seed;

    const int32_t vocab_size = weights_.cfg.vocab_size;
    auto sample_node = [&](const float* logits) -> int32_t {
        if (gen_params.temperature <= 1e-6f || gen_params.top_k == 1) {
            return avx512::sample_greedy(logits, vocab_size, nullptr);
        }
        return avx512::sample_top_k_top_p(
            logits, vocab_size, gen_params.temperature,
            gen_params.top_k > 0 ? gen_params.top_k : 20,
            gen_params.top_p > 0.0f ? gen_params.top_p : 0.95f,
            &rng_state_);
    };

    if (drafter_ && max_out > 1 && pos + 1 < weights_.cfg.max_seq_len) {
        DraftTree tree{};
        const int32_t cap = std::min<int32_t>({DraftTree::kMaxNodes, max_out, weights_.cfg.max_seq_len - pos});
        if (drafter_->draft_tree(nullptr, target_view(), token_id, pos, cap, &tree) &&
            tree.num_nodes > 1 &&
            forward_verify_tree(tree, pos, /*compute_logits=*/true)) {
            int32_t target_toks[DraftTree::kMaxNodes]{};
            for (int32_t i = 0; i < tree.num_nodes; ++i) {
                const float* node_l = logits_buf_.data() + static_cast<size_t>(i) * vocab_size;
                target_toks[i] = sample_node(node_l);
            }
            if (out_logits) {
                std::memcpy(out_logits, logits_buf_.data(), static_cast<size_t>(vocab_size) * sizeof(float));
            }
            auto is_stop = [this](int32_t tok) { return tokenizer_.is_stop_token(tok); };
            const TreeVerifyPathResult res = find_longest_accepted_path(tree, target_toks, max_out, is_stop);
            if (res.emitted_len > 0 &&
                commit_verify_path(res.path_indices, res.path_len, pos)) {
                int32_t max_d = 0;
                for (int32_t i = 0; i < tree.num_nodes; ++i) max_d = std::max(max_d, tree.depth[i]);
                drafter_->on_verify_result(res.path_indices, res.path_len, max_d);
                for (int32_t i = 0; i < res.emitted_len; ++i) {
                    out_tokens[i] = res.emitted_tokens[i];
                }
                last_step_committed_tree_ = true;
                return res.emitted_len;
            }
        }
    }

    if (forward_single(token_id, pos, out_logits, /*compute_logits=*/true) < 0) {
        return -2;
    }
    const float* lptr = out_logits ? out_logits : logits_buf_.data();
    out_tokens[0] = sample_node(lptr);
    return 1;
}

int32_t Gemma4Runner::generate(const int32_t* prompt_tokens,
                               int32_t n_prompt,
                               const strix_gen_params_t& gen_params,
                               strix_token_cb_t callback,
                               void* user_data,
                               strix_metrics_t* out_metrics) {
    if (!initialized_ || !prompt_tokens || n_prompt <= 0) return -1;
    reset();

    if (gen_params.seed != 0) rng_state_ = gen_params.seed;
    const int32_t max_tokens = gen_params.max_tokens > 0 ? gen_params.max_tokens : 128;
    const int32_t vocab_size = weights_.cfg.vocab_size;

    // Optional thinking suppression prefix if enable_thinking == 0 and caller didn't already close `<|channel>thought\n<channel|>`
    std::vector<int32_t> effective_prompt(prompt_tokens, prompt_tokens + n_prompt);
    if (gen_params.enable_thinking == 0 && tokenizer_.vocab_size() > 0) {
        const std::string ptxt = tokenizer_.decode(effective_prompt, false);
        const bool has_gemma_ch = (tokenizer_.piece_to_id("<|channel>") >= 0 && tokenizer_.piece_to_id("<channel|>") >= 0);
        if (has_gemma_ch) {
            const size_t open_pos  = ptxt.rfind("<|channel>thought");
            const size_t close_pos = ptxt.rfind("<channel|>");
            if (open_pos != std::string::npos && (close_pos == std::string::npos || close_pos < open_pos)) {
                auto end_ch = tokenizer_.encode("<channel|>", true);
                effective_prompt.insert(effective_prompt.end(), end_ch.begin(), end_ch.end());
            } else if (ptxt.size() >= 13 && ptxt.compare(ptxt.size() - 13, 13, "<|turn>model\n") == 0) {
                auto skip_ch = tokenizer_.encode("<|channel>thought\n<channel|>", true);
                effective_prompt.insert(effective_prompt.end(), skip_ch.begin(), skip_ch.end());
            }
        }
    }

    const int32_t eff_n = static_cast<int32_t>(effective_prompt.size());
    if (eff_n >= weights_.cfg.max_seq_len) return -2;

    const double t_p0 = now_ms();
    if (!prefill(effective_prompt.data(), eff_n, 0, nullptr, /*compute_logits=*/true)) {
        return -2;
    }
    const double t_p1 = now_ms();

    if (auto* pld = dynamic_cast<PromptLookupDrafter*>(drafter_)) {
        pld->reset_context(effective_prompt.data(), eff_n);
    }

    auto resolve_think_budget = [](int32_t req_budget, int32_t max_tok) -> int32_t {
        if (req_budget == 0) return 0;
        if (req_budget < 0) {
            if (max_tok <= 1) return 0;
            const int32_t reserve = (max_tok > 256)
                ? std::min<int32_t>(256, max_tok / 4)
                : std::max<int32_t>(1, max_tok / 3);
            const int32_t share = std::max<int32_t>(1, static_cast<int32_t>(max_tok * 0.65));
            return std::max<int32_t>(1, std::min<int32_t>(share, max_tok - reserve));
        }
        return req_budget;
    };

    const int32_t resolved_think_budget = (gen_params.enable_thinking == 0)
        ? 0
        : resolve_think_budget(gen_params.max_think_tokens, max_tokens);

    const bool use_gemma_channel = (tokenizer_.piece_to_id("<|channel>") >= 0 && tokenizer_.piece_to_id("<channel|>") >= 0);
    const std::string open_tag   = use_gemma_channel ? "<|channel>thought" : "<think>";
    const std::string close_tag  = use_gemma_channel ? "<channel|>" : "</think>";
    const int32_t close_tok_id   = tokenizer_.piece_to_id(close_tag);

    bool in_think = false;
    if (resolved_think_budget > 0 && tokenizer_.vocab_size() > 0) {
        const std::string prompt_txt = tokenizer_.decode(effective_prompt, false);
        const size_t lo = prompt_txt.rfind(open_tag);
        const size_t lc = prompt_txt.rfind(close_tag);
        if (lo != std::string::npos && (lc == std::string::npos || lo > lc)) {
            in_think = true;
        }
    }

    int32_t think_toks         = 0;
    bool    forced_think_close = false;
    std::string stream_tail;

    auto sample_first = [&]() -> int32_t {
        if (gen_params.temperature <= 1e-6f || gen_params.top_k == 1) {
            return avx512::sample_greedy(logits_buf_.data(), vocab_size, nullptr);
        }
        return avx512::sample_top_k_top_p(
            logits_buf_.data(), vocab_size, gen_params.temperature,
            gen_params.top_k > 0 ? gen_params.top_k : 20,
            gen_params.top_p > 0.0f ? gen_params.top_p : 0.95f,
            &rng_state_);
    };

    int32_t cur_tok   = sample_first();
    int32_t generated = 0;

    auto emit_one = [&](int32_t tok) -> bool {
        if (tokenizer_.vocab_size() > 0 && tokenizer_.is_stop_token(tok)) {
            return false;
        }
        ++generated;
        std::string piece = (tokenizer_.vocab_size() > 0)
            ? tokenizer_.decode_token(tok, /*skip_special=*/false)
            : std::string();

        if (!forced_think_close && resolved_think_budget > 0) {
            stream_tail += piece;
            if (stream_tail.size() > 128) {
                stream_tail.erase(0, stream_tail.size() - 128);
            }
            if (!in_think && stream_tail.find(open_tag) != std::string::npos) {
                in_think   = true;
                think_toks = 0;
                stream_tail.clear();
            } else if (in_think && ((close_tok_id >= 0 && tok == close_tok_id) ||
                                    stream_tail.find(close_tag) != std::string::npos)) {
                in_think = false;
                stream_tail.clear();
            } else if (in_think) {
                ++think_toks;
            }
        }

        if (callback) {
            if (callback(tok, piece.c_str(), user_data) != 0) {
                return false;
            }
        }
        return generated < max_tokens;
    };

    const double t_d0 = now_ms();
    bool keep_going = emit_one(cur_tok);
    if (auto* pld = dynamic_cast<PromptLookupDrafter*>(drafter_)) {
        pld->push_token(cur_tok);
    }
    int32_t pos = eff_n;

    auto maybe_force_close_think = [&]() {
        if (!keep_going || forced_think_close || !in_think || resolved_think_budget <= 0 ||
            think_toks < resolved_think_budget || pos >= weights_.cfg.max_seq_len - 8) {
            return;
        }
        forced_think_close = true;
        in_think           = false;

        std::vector<int32_t> close_ids = (tokenizer_.vocab_size() > 0)
            ? tokenizer_.encode(use_gemma_channel ? "\n<channel|>" : "\n</think>\n\n", true)
            : std::vector<int32_t>{};

        if (close_ids.empty()) return;

        int32_t next_after = forward_single(cur_tok, pos, nullptr, /*compute_logits=*/false);
        ++pos;
        if (next_after < 0) { keep_going = false; return; }

        for (size_t c = 0; c < close_ids.size(); ++c) {
            if (!keep_going || pos >= weights_.cfg.max_seq_len - 8) break;
            const int32_t ctok = close_ids[c];
            keep_going = emit_one(ctok);
            if (auto* pld = dynamic_cast<PromptLookupDrafter*>(drafter_)) {
                pld->push_token(ctok);
            }
            if (!keep_going) break;
            const bool is_last_close = (c + 1 == close_ids.size());
            next_after = forward_single(ctok, pos, nullptr, is_last_close);
            ++pos;
            if (next_after < 0) { keep_going = false; break; }
            if (is_last_close) {
                cur_tok = sample_first();
                keep_going = emit_one(cur_tok);
                if (auto* pld = dynamic_cast<PromptLookupDrafter*>(drafter_)) {
                    pld->push_token(cur_tok);
                }
            }
        }
    };

    maybe_force_close_think();

    int32_t emitted_buf[DraftTree::kMaxNodes]{};
    while (keep_going && pos < weights_.cfg.max_seq_len - 8) {
        const int32_t rem = max_tokens - generated;
        int32_t step_max_out = std::min<int32_t>(DraftTree::kMaxNodes, rem);
        if (in_think && !forced_think_close && resolved_think_budget > 0) {
            step_max_out = std::min<int32_t>(step_max_out, std::max<int32_t>(1, resolved_think_budget - think_toks));
        }
        const int32_t n_got = step(cur_tok, pos, gen_params, emitted_buf, step_max_out, nullptr);
        if (n_got <= 0) break;

        for (int32_t i = 0; i < n_got; ++i) {
            cur_tok = emitted_buf[i];
            keep_going = emit_one(cur_tok);
            if (auto* pld = dynamic_cast<PromptLookupDrafter*>(drafter_)) {
                // commit_verify_path() already pushed accepted draft tokens [0 .. n_got-2] via
                // drafter_->commit_accepted(); only push the un-committed bonus token [n_got-1]
                // (or all tokens when the single-token non-speculative fallback path ran).
                if ((!last_step_committed_tree_ || i == n_got - 1) &&
                    !(tokenizer_.vocab_size() > 0 && tokenizer_.is_stop_token(cur_tok))) {
                    pld->push_token(cur_tok);
                }
            }
            if (!keep_going) break;
        }
        pos = cur_pos_;
        maybe_force_close_think();
    }
    const double t_d1 = now_ms();

    if (out_metrics) {
        out_metrics->prompt_tokens       = eff_n;
        out_metrics->generated_tokens    = generated;
        out_metrics->prefill_ms          = t_p1 - t_p0;
        out_metrics->decode_ms           = t_d1 - t_d0;
        out_metrics->prefill_tok_per_sec = (t_p1 > t_p0) ? (1000.0 * eff_n / (t_p1 - t_p0)) : 0.0;
        out_metrics->decode_tok_per_sec  = (t_d1 > t_d0 && generated > 1)
                                             ? (1000.0 * (generated - 1) / (t_d1 - t_d0))
                                             : 0.0;
    }
    return generated;
}

bool Gemma4Runner::encode_image_tokens(const float* /*image_embeds*/,
                                       int32_t /*n_tokens*/,
                                       int32_t /*start_pos*/,
                                       std::string* err) {
    if (err) {
        *err = "Gemma 4 vision/audio multimodal towers are deferred to Phase 4.";
    }
    return false;
}

} // namespace strix
