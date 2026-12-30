#include "strix/gemma4_model.h"
#include "strix/gemma4_frspec_top32k.h"
#include "strix/avx512_kernels.h"
#include "strix/suffix_decoder.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <numeric>
#include <sstream>
#include <thread>
#include <unordered_map>

#if defined(__AVX2__)
#include <immintrin.h>
#endif

#ifndef STRIX_DEFAULT_SHADER_DIR
#define STRIX_DEFAULT_SHADER_DIR "build/shaders"
#endif

namespace strix {

namespace {

#pragma pack(push, 1)
struct PcGemma4Ops {
    uint64_t a_addr;
    uint64_t b_addr;
    uint64_t c_addr;
    uint64_t d_addr;
    uint64_t e_addr;
    uint32_t mode;
    uint32_t sub_op;
    uint32_t p0;
    uint32_t p1;
    uint32_t p2;
    uint32_t p3;
    float    f0;
    float    f1;
};
struct PcGemma4Attn {
    uint64_t q_addr;
    uint64_t k_cache_addr;
    uint64_t v_cache_addr;
    uint64_t k_verify_addr;
    uint64_t v_verify_addr;
    uint64_t out_addr;
    uint64_t tree_mask_addr;
    uint64_t node_pos_addr;
    uint32_t n_heads;
    uint32_t n_kv_heads;
    uint32_t head_dim;
    uint32_t base_pos;
    uint32_t batch;
    uint32_t sliding_window;
    uint32_t flags;
    float    attn_scale;
    float    softcap;
    uint32_t _pad;
};
struct PcGeglu {
    uint64_t gate_addr;
    uint64_t up_addr;
    uint64_t out_addr;
    uint32_t mode;
    uint32_t dim;
    uint32_t batch;
    uint32_t _pad;
};
struct PcPleDirect {
    uint64_t a_addr;
    uint64_t b_addr;
    uint64_t c_addr;
    uint64_t d_addr;
    uint32_t mode;
    uint32_t p0;
    uint32_t p1;
    uint32_t p2;
    uint32_t p3;
    float    f0;
    float    f1;
    float    eps;
};
struct PcGemvNoXds {
    uint64_t w_addr;
    uint64_t x_addr;
    uint64_t y_addr;
    uint32_t K;
    uint32_t N;
    uint32_t B;
    uint32_t flags;
};
struct PcGemvXds {
    uint64_t w_addr;
    uint64_t x_addr;
    uint64_t xds_addr;
    uint64_t y_addr;
    uint32_t K;
    uint32_t N;
    uint32_t B;
    uint32_t flags;
};
struct PcGemma4MoeQ4_0 {
    uint64_t w_gate_addr;
    uint64_t w_up_addr;
    uint64_t x_addr;
    uint64_t y_addr;
    uint64_t ids_addr;
    uint64_t wts_addr;
    uint64_t down_scale_addr;
    uint64_t exp_stride;
    uint64_t up_off_bytes;
    uint32_t K;
    uint32_t N;
    uint32_t top_k;
    uint32_t n_experts;
    uint32_t mode;
    uint32_t _pad;
};
struct PcGemma4MoeQ4_0Grp {
    uint64_t w_gate_addr;
    uint64_t w_up_addr;
    uint64_t x_addr;
    uint64_t y_addr;
    uint64_t ids_addr;
    uint64_t wts_addr;
    uint64_t down_scale_addr;
    uint64_t exp_counts_addr;
    uint64_t exp_slots_addr;
    uint64_t exp_stride;
    uint64_t up_off_bytes;
    uint64_t active_meta_addr;
    uint32_t K;
    uint32_t N;
    uint32_t batch;
    uint32_t top_k;
    uint32_t n_experts;
    uint32_t max_per_exp;
    uint32_t mode;
    uint32_t spec_budget;
};
struct PcGemma4MoeHtq2Grp {
    uint64_t w_experts_addr;
    uint64_t x_addr;
    uint64_t y_addr;
    uint64_t ids_addr;
    uint64_t wts_addr;
    uint64_t down_scale_addr;
    uint64_t exp_counts_addr;
    uint64_t exp_slots_addr;
    uint64_t exp_stride;
    uint64_t active_meta_addr;
    uint32_t K;
    uint32_t N;
    uint32_t batch;
    uint32_t top_k;
    uint32_t n_experts;
    uint32_t max_per_exp;
    uint32_t mode;
    uint32_t spec_budget;
};
struct PcFlatQuantKron {
    uint64_t x_addr;
    uint64_t pl_addr;
    uint64_t pr_addr;
    uint64_t y_addr;
    uint32_t batch;
    uint32_t kron_m;
    uint32_t kron_n;
    uint32_t mode;
};
struct PcQuantQ8_1 {
    uint64_t x_addr;
    uint64_t xq_addr;
    uint64_t xds_addr;
    uint32_t K;
    uint32_t B;
};
struct PcArgmax {
    uint64_t logits_addr;
    uint64_t out_ids_addr;
    uint64_t out_vals_addr;
    uint32_t n_cols;
    uint32_t batch;
};
struct PcGemma4Tq3Pack {
    uint64_t k_src_addr;
    uint64_t v_src_addr;
    uint64_t k_dst_addr;
    uint64_t v_dst_addr;
    uint64_t aux_idx_addr;
    uint32_t n_kv_heads;
    uint32_t head_dim;
    uint32_t count;
    uint32_t swa_cap;
    uint32_t base_pos;
    uint32_t sub_op;
    uint64_t k_mean_addr; // optional [n_kv_heads, head_dim] F32 per-head Key mean for centering (0 = disabled)
};
struct PcGemma4AttnLean {
    uint64_t q_addr;
    uint64_t k_cache_addr;
    uint64_t v_cache_addr;
    uint64_t k_verify_addr;
    uint64_t v_verify_addr;
    uint64_t out_addr;
    uint64_t partial_ml_addr;
    uint64_t tree_mask_addr;
    uint64_t node_pos_addr;
    uint32_t n_heads;
    uint32_t n_kv_heads;
    uint32_t head_dim;
    uint32_t base_pos;
    uint32_t batch;
    uint32_t sliding_window;
    uint32_t flags;
    uint32_t n_splits;
    float    attn_scale;
    float    softcap;
    uint32_t verify_node_idx;
    uint32_t _pad;
    uint64_t k_mean_addr; // optional [n_kv_heads, head_dim] F32 per-head Key mean for TQ3 centering (0 = off)
};
struct PcGemma4AttnReduce {
    uint64_t partial_o_addr;
    uint64_t partial_ml_addr;
    uint64_t out_addr;
    uint32_t total_heads;
    uint32_t head_dim;
    uint32_t n_splits;
    uint32_t _pad;
};
#pragma pack(pop)

static_assert(sizeof(PcGemma4Ops)        == 72,  "PcGemma4Ops must match gemma4_ops.comp");
static_assert(sizeof(PcGemma4Attn)       == 104, "PcGemma4Attn must match gemma4_attn.comp");
static_assert(sizeof(PcGemma4Tq3Pack)    == 72,  "PcGemma4Tq3Pack must match gemma4_tq3_pack.comp");
static_assert(sizeof(PcGemma4AttnLean)   == 128, "PcGemma4AttnLean must match gemma4_attn_lean.comp");
static_assert(sizeof(PcGemma4AttnReduce) == 40,  "PcGemma4AttnReduce must match gemma4_attn_reduce.comp");
static_assert(sizeof(PcGeglu)         == 40,  "PcGeglu must match geglu.comp");
static_assert(sizeof(PcPleDirect)     == 64,  "PcPleDirect must match ple_direct_inject.comp");
static_assert(sizeof(PcGemvNoXds)     == 40,  "PcGemvNoXds must match gemv_f32/f16/bf16.comp");
static_assert(sizeof(PcGemvXds)       == 48,  "PcGemvXds must match gemv_q*.comp");
static_assert(sizeof(PcGemma4MoeQ4_0)    == 96,  "PcGemma4MoeQ4_0 must match gemma4_moe_q4_0.comp");
static_assert(sizeof(PcGemma4MoeQ4_0Grp) == 128, "PcGemma4MoeQ4_0Grp must match gemma4_moe_q4_0_grp.comp");
static_assert(sizeof(PcGemma4MoeHtq2Grp) == 112, "PcGemma4MoeHtq2Grp must match gemma4_moe_htq2_grp.comp");
static_assert(sizeof(PcFlatQuantKron)    == 48,  "PcFlatQuantKron must match flatquant_kronecker.comp");
static_assert(sizeof(PcQuantQ8_1)        == 32,  "PcQuantQ8_1 must match quantize_q8_1.comp");
static_assert(sizeof(PcArgmax)           == 32,  "PcArgmax must match argmax.comp");

bool gpu_gemv_supported(GgmlType t, int32_t k) noexcept {
    if (k <= 0) return false;
    switch (t) {
        case GgmlType::F32:
        case GgmlType::F16:
        case GgmlType::BF16:
            return (k % 4) == 0;
        case GgmlType::Q4_0:
        case GgmlType::Q8_0:
        case GgmlType::Q5_1:
            return (k % 32) == 0;
        case GgmlType::Q3_K:
        case GgmlType::Q4_K:
        case GgmlType::Q5_K:
        case GgmlType::Q6_K:
            return (k % 256) == 0;
        default:
            return false;
    }
}

bool metal_gemv_supported(GgmlType t, int32_t k) noexcept {
    if (t == GgmlType::F16) return k > 0 && (k % 4) == 0;
    return gpu_gemv_supported(t, k);
}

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

inline uint16_t fp32_to_fp16_rn(float f) noexcept {
#if defined(__F16C__) || (defined(_MSC_VER) && defined(__AVX2__))
    return static_cast<uint16_t>(_mm_cvtsi128_si32(_mm_cvtps_ph(_mm_set_ss(f), _MM_FROUND_TO_NEAREST_INT)));
#else
    uint32_t bits = 0;
    std::memcpy(&bits, &f, sizeof(bits));
    const uint32_t sign = (bits >> 16) & 0x8000u;
    const int32_t  exp  = static_cast<int32_t>((bits >> 23) & 0xFFu) - 127 + 15;
    uint32_t       mant = bits & 0x007FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return static_cast<uint16_t>(sign);
        mant |= 0x00800000u;
        const uint32_t shift = static_cast<uint32_t>(14 - exp);
        return static_cast<uint16_t>(sign | ((mant + (1u << (shift - 1u))) >> shift));
    }
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
    return static_cast<uint16_t>(sign | ((static_cast<uint32_t>(exp) << 10) + ((mant + 0x00001000u) >> 13)));
#endif
}

// On-the-fly F16 -> Q4_0 / Q8_0 quantization for Vulkan MTP assistant sidecar weights.
// Shrinks F16 gemma4-assistant VRAM footprint ~3.5x without mutating host GGUF views.
bool quantize_f16_to_q4_0(const uint8_t* src_f16, int32_t k, int32_t n, std::vector<uint8_t>& out) {
    if (!src_f16 || k <= 0 || n <= 0 || (k % 32) != 0) return false;
    const int32_t nb = k / 32;
    out.resize(static_cast<size_t>(n) * static_cast<size_t>(nb) * 18ULL);
    const uint16_t* s16 = reinterpret_cast<const uint16_t*>(src_f16);
    for (int32_t r = 0; r < n; ++r) {
        const uint16_t* row = s16 + static_cast<size_t>(r) * static_cast<size_t>(k);
        uint8_t* dst_row = out.data() + static_cast<size_t>(r) * static_cast<size_t>(nb) * 18ULL;
        for (int32_t b = 0; b < nb; ++b) {
            float vals[32];
            float amax = 0.0f;
            float vmax = 0.0f;
            for (int32_t i = 0; i < 32; ++i) {
                const float v = fp16_to_fp32(row[b * 32 + i]);
                vals[i] = v;
                const float av = std::fabs(v);
                if (av > amax) { amax = av; vmax = v; }
            }
            const float d  = vmax / -8.0f;
            const float id = (d != 0.0f) ? (1.0f / d) : 0.0f;
            const uint16_t dh = fp32_to_fp16_rn(d);
            uint8_t* blk = dst_row + static_cast<size_t>(b) * 18ULL;
            std::memcpy(blk, &dh, 2);
            for (int32_t j = 0; j < 16; ++j) {
                const int32_t q0 = std::clamp(static_cast<int32_t>(vals[j] * id + 8.5f), 0, 15);
                const int32_t q1 = std::clamp(static_cast<int32_t>(vals[j + 16] * id + 8.5f), 0, 15);
                blk[2 + j] = static_cast<uint8_t>((q0 & 0x0F) | ((q1 & 0x0F) << 4));
            }
        }
    }
    return true;
}

bool quantize_f16_to_q8_0(const uint8_t* src_f16, int32_t k, int32_t n, std::vector<uint8_t>& out) {
    if (!src_f16 || k <= 0 || n <= 0 || (k % 32) != 0) return false;
    const int32_t nb = k / 32;
    out.resize(static_cast<size_t>(n) * static_cast<size_t>(nb) * 34ULL);
    const uint16_t* s16 = reinterpret_cast<const uint16_t*>(src_f16);
    for (int32_t r = 0; r < n; ++r) {
        const uint16_t* row = s16 + static_cast<size_t>(r) * static_cast<size_t>(k);
        uint8_t* dst_row = out.data() + static_cast<size_t>(r) * static_cast<size_t>(nb) * 34ULL;
        for (int32_t b = 0; b < nb; ++b) {
            float vals[32];
            float amax = 0.0f;
            for (int32_t i = 0; i < 32; ++i) {
                const float v = fp16_to_fp32(row[b * 32 + i]);
                vals[i] = v;
                amax = std::max(amax, std::fabs(v));
            }
            const float d  = amax / 127.0f;
            const float id = (d != 0.0f) ? (1.0f / d) : 0.0f;
            const uint16_t dh = fp32_to_fp16_rn(d);
            uint8_t* blk = dst_row + static_cast<size_t>(b) * 34ULL;
            std::memcpy(blk, &dh, 2);
            for (int32_t i = 0; i < 32; ++i) {
                const int32_t q = std::clamp(static_cast<int32_t>(std::lround(vals[i] * id)), -127, 127);
                blk[2 + i] = static_cast<uint8_t>(static_cast<int8_t>(q));
            }
        }
    }
    return true;
}

inline float bf16_to_fp32(uint16_t b) noexcept {
    const uint32_t bits = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

inline uint16_t f32_to_bf16_rn(float f) noexcept {
    uint32_t bits = 0;
    std::memcpy(&bits, &f, sizeof(bits));
    if ((bits & 0x7F800000u) == 0x7F800000u) {
        return static_cast<uint16_t>((bits >> 16) | ((bits & 0x007FFFFFu) ? 0x0040u : 0u));
    }
    const uint32_t lsb = (bits >> 16) & 1u;
    bits += 0x7FFFu + lsb;
    return static_cast<uint16_t>(bits >> 16);
}

inline float silu_f32(float x) noexcept {
    return x / (1.0f + std::exp(-x));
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
        case GgmlType::Q5_1: {
            const int32_t nb = dim / 32;
            for (int32_t b = 0; b < nb; ++b) {
                const uint8_t* blk = src + static_cast<size_t>(b) * 24;
                uint16_t dh = 0, mh = 0;
                uint32_t qh = 0;
                std::memcpy(&dh, blk, 2);
                std::memcpy(&mh, blk + 2, 2);
                std::memcpy(&qh, blk + 4, 4);
                const float d = fp16_to_fp32(dh);
                const float m = fp16_to_fp32(mh);
                const uint8_t* qs = blk + 8;
                float* out = dst + static_cast<size_t>(b) * 32;
                for (int l = 0; l < 16; ++l) {
                    const uint32_t q0 = (qs[l] & 0x0Fu) | (((qh >> l) & 1u) << 4u);
                    const uint32_t q1 = (qs[l] >> 4u)   | (((qh >> (l + 16)) & 1u) << 4u);
                    out[l +  0] = d * static_cast<float>(q0) + m;
                    out[l + 16] = d * static_cast<float>(q1) + m;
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
    if (out_cfg.ffn_dim <= 0) {
        auto ff_arr = archive.get_i32_arr(arch + ".feed_forward_length");
        if (ff_arr.empty()) ff_arr = archive.get_i32_arr("gemma4.feed_forward_length");
        for (int32_t v : ff_arr) out_cfg.ffn_dim = std::max(out_cfg.ffn_dim, v);
        if (out_cfg.ffn_dim <= 0) {
            auto ffu_arr = archive.get_u32_arr(arch + ".feed_forward_length");
            if (ffu_arr.empty()) ffu_arr = archive.get_u32_arr("gemma4.feed_forward_length");
            for (uint32_t v : ffu_arr) out_cfg.ffn_dim = std::max(out_cfg.ffn_dim, static_cast<int32_t>(v));
        }
    }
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
    if (vk_active_ || vk_shaders_ready_ || rt_.device() != VK_NULL_HANDLE) {
        rt_.wait_idle();
        if (vk_cb_ != VK_NULL_HANDLE) {
            rt_.free_command_buffer(vk_cb_);
            vk_cb_ = VK_NULL_HANDLE;
        }
        if (vk_moe_fence_ != VK_NULL_HANDLE) {
            rt_.destroy_fence(vk_moe_fence_);
            vk_moe_fence_ = VK_NULL_HANDLE;
        }
        rt_.destroy_pipeline(p_geglu_);
        rt_.destroy_pipeline(p_ple_direct_);
        rt_.destroy_pipeline(p_gemma4_attn_);
        rt_.destroy_pipeline(p_gemma4_attn_f32_);
        rt_.destroy_pipeline(p_gemma4_attn_lean_);
        rt_.destroy_pipeline(p_gemma4_attn_lean_256_);
        rt_.destroy_pipeline(p_gemma4_attn_reduce_);
        rt_.destroy_pipeline(p_gemma4_attn_flash_256_);
        rt_.destroy_pipeline(p_gemma4_attn_flash_512_);
        rt_.destroy_pipeline(p_gemma4_attn_flash_wmma_256_);
        rt_.destroy_pipeline(p_gemma4_attn_flash_wmma_512_);
        rt_.destroy_pipeline(p_xattn_cast_);
        rt_.destroy_pipeline(p_xattn_score_);
        rt_.destroy_pipeline(p_xattn_topk_);
        rt_.destroy_pipeline(p_xattn_wmma_);
        rt_.destroy_pipeline(p_xattn_sparse_);
        rt_.destroy_pipeline(p_gemma4_tq3_pack_);
        rt_.destroy_pipeline(p_gemma4_ops_);
        rt_.destroy_pipeline(p_quantize_q8_1_);
        rt_.destroy_pipeline(p_argmax_);
        rt_.destroy_pipeline(p_gemma4_moe_q4_0_);
        rt_.destroy_pipeline(p_gemma4_moe_q4_0_grp_);
        rt_.destroy_pipeline(p_gemma4_moe_q4_0_grp_dp4a_);
        rt_.destroy_pipeline(p_gemma4_moe_q4_0_wmma_);
        rt_.destroy_pipeline(p_gemma4_moe_htq2_grp_);
        rt_.destroy_pipeline(p_gemma4_moe_htq2_grp_dp4a_);
        rt_.destroy_pipeline(p_flatquant_kronecker_);
        rt_.destroy_pipeline(p_gemm_wmma_f32_);
        rt_.destroy_pipeline(p_gemm_wmma_f16_);
        rt_.destroy_pipeline(p_gemm_wmma_bf16_);
        rt_.destroy_pipeline(p_gemm_wmma_q3_k_);
        rt_.destroy_pipeline(p_gemm_wmma_q4_0_);
        rt_.destroy_pipeline(p_gemm_wmma_q4_k_);
        rt_.destroy_pipeline(p_gemm_wmma_q5_k_);
        rt_.destroy_pipeline(p_gemm_wmma_q6_k_);
        rt_.destroy_pipeline(p_gemm_wmma_q8_0_);
        rt_.destroy_pipeline(p_gemv_f32_);
        rt_.destroy_pipeline(p_gemv_f16_);
        rt_.destroy_pipeline(p_gemv_bf16_);
        rt_.destroy_pipeline(p_gemv_q3_k_);
        rt_.destroy_pipeline(p_gemv_q4_0_);
        rt_.destroy_pipeline(p_gemv_q4_k_);
        rt_.destroy_pipeline(p_gemv_q5_1_);
        rt_.destroy_pipeline(p_gemv_q5_k_);
        rt_.destroy_pipeline(p_gemv_q6_k_);
        rt_.destroy_pipeline(p_gemv_q8_0_);
        rt_.destroy_pipeline(p_gemv_f32_b8_);
        rt_.destroy_pipeline(p_gemv_f16_b8_);
        rt_.destroy_pipeline(p_gemv_bf16_b8_);
        rt_.destroy_pipeline(p_gemv_q3_k_b8_);
        rt_.destroy_pipeline(p_gemv_q4_0_b4_);
        rt_.destroy_pipeline(p_gemv_q4_0_b8_);
        rt_.destroy_pipeline(p_gemv_q4_0_dp4a_b1_);
        rt_.destroy_pipeline(p_gemv_q4_0_dp4a_b4_);
        rt_.destroy_pipeline(p_gemv_q4_0_dp4a_b8_);
        rt_.destroy_pipeline(p_gemv_q6_k_b4_);
        rt_.destroy_pipeline(p_gemv_q4_k_b8_);
        rt_.destroy_pipeline(p_gemv_q5_1_b8_);
        rt_.destroy_pipeline(p_gemv_q5_k_b8_);
        rt_.destroy_pipeline(p_gemv_q6_k_b8_);
        rt_.destroy_pipeline(p_gemv_q8_0_b8_);
        rt_.free_buffer(vk_ple_staging_);
        vk_host_arena_.destroy();
        vk_scratch_arena_.destroy();
        vk_weight_arena_.destroy();
        rt_.destroy();
    }
#endif
    for (auto& lw : weights_.layers) {
        lw.ffn_gate_up_exps.bda = 0;
        lw.ffn_gate_exps.bda    = 0;
        lw.ffn_up_exps.bda      = 0;
        lw.ffn_down_exps.bda    = 0;
    }
    for (auto& kv : kv_states_) {
        kv.vk_k_cache  = {};
        kv.vk_v_cache  = {};
        kv.vk_k_verify = {};
        kv.vk_v_verify = {};
    }
    vk_layer_bdas_.clear();
    vk_output_norm_bda_    = 0;
    vk_rope_freqs_bda_     = 0;
    vk_ple_model_proj_bda_ = 0;
    vk_ple_proj_norm_bda_  = 0;
    vk_ple_tok_staging_host_ = vk_ple_tok_staging_ = {};
    vk_moe_exp_counts_ = vk_moe_exp_slots_ = vk_moe_active_meta_ = {};
    vk_q8_xq_ = vk_q8_xds_ = vk_moe_htq2_x_ = {};
    vk_q8_max_elems_ = 0;
    vk_x_host_ = vk_logits_host_ = vk_argmax_id_host_ = vk_argmax_val_host_ = {};
    vk_node_pos_host_ = vk_tree_mask_host_ = vk_causal_mask_host_ = {};
    vk_accept_nodes_host_ = vk_topk_ids_host_ = vk_topk_wts_host_ = {};
    vk_moe_in_host_ = vk_moe_out_host_ = {};
    vk_x_ = vk_attn_in_ = vk_q_ = vk_k_ = vk_v_ = vk_attn_out_ = vk_attn_proj_ = vk_attn_res_ = {};
    vk_ffn_in_ = vk_ffn_gate_ = vk_ffn_up_ = vk_ffn_act_ = vk_ffn_out_ = {};
    vk_moe_in_ = vk_router_in_ = vk_router_logits_ = vk_router_probs_ = {};
    vk_moe_sg_ = vk_moe_su_ = vk_moe_act_ = vk_moe_exp_out_ = vk_moe_out_ = vk_moe_batch_in_ = vk_ffn_combined_ = {};
    vk_ple_gate_ = vk_ple_proj_ = vk_out_norm_ = vk_logits_ = vk_lean_o_ = vk_lean_ml_ = {};
    vk_active_           = false;
    vk_all_moe_direct_   = false;
    vk_all_moe_htq2_     = false;
    vk_shaders_ready_    = false;
    vk_lean_attn_active_ = false;
    vk_ple_gpu_proj_     = false;
    vk_use_q4_dp4a_      = false;
}

bool Gemma4Runner::load_strixe2_and_flatquant_plans(const Gemma4LoadOptions& opts, std::string* err) {
    strixe2_plans_.clear();
    flatquant_factors_ = {};
    strixe2_all_layers_ready_ = false;
    if (opts.strixe2_cold_dir.empty()) return true;

    const Gemma4Config& cfg = weights_.cfg;
    if (cfg.n_experts <= 0 || cfg.moe_ffn <= 0) return true;
    if ((cfg.d_model % 64) != 0 || (cfg.moe_ffn % 64) != 0) {
        if (err) *err = "STRIXE2 HTQ2 requires d_model and moe_ffn to be multiples of 64";
        return false;
    }

    namespace fs = std::filesystem;
    const fs::path dir(opts.strixe2_cold_dir);
    if (!fs::exists(dir) || !fs::is_directory(dir)) {
        if (err) *err = "STRIXE2 directory not found: " + opts.strixe2_cold_dir;
        return false;
    }

    strixe2_plans_.resize(static_cast<size_t>(cfg.n_layers));
    bool any_moe = false;
    bool all_moe_covered = true;
    for (int32_t l = 0; l < cfg.n_layers; ++l) {
        if (!weights_.layers[static_cast<size_t>(l)].has_moe) continue;
        any_moe = true;
        char pad_name[64];
        std::snprintf(pad_name, sizeof(pad_name), "layer_%02d_cold.strixe", l);
        fs::path cand = dir / pad_name;
        if (!fs::exists(cand)) {
            cand = dir / ("layer_" + std::to_string(l) + "_cold.strixe");
        }
        if (!fs::exists(cand)) {
            all_moe_covered = false;
            if (err) *err = "Missing STRIXE2 cold file for layer " + std::to_string(l) + " in " + opts.strixe2_cold_dir;
            return false;
        }
        std::ifstream ifs(cand, std::ios::binary);
        if (!ifs) {
            if (err) *err = "Failed to open STRIXE2 file: " + cand.string();
            return false;
        }
        uint8_t page[kStrixeHeaderPageBytes]{};
        ifs.read(reinterpret_cast<char*>(page), static_cast<std::streamsize>(sizeof(page)));
        const size_t got = static_cast<size_t>(ifs.gcount());
        Strixe2HeaderInfo info{};
        std::string herr;
        if (!parse_strixe2_header(page, got, info, &herr)) {
            if (err) *err = "Invalid STRIXE2 header in " + cand.string() + ": " + herr;
            return false;
        }
        if (!info.is_v2_soa) {
            if (err) *err = "STRIXE2 sidecar must be v2 SoA format: " + cand.string();
            return false;
        }
        if (info.header.dim != static_cast<uint32_t>(cfg.d_model) ||
            info.header.inter_dim != static_cast<uint32_t>(cfg.moe_ffn) ||
            info.header.n_cold_experts != static_cast<uint32_t>(cfg.n_experts)) {
            if (err) {
                *err = "STRIXE2 dimension/expert mismatch in " + cand.string() +
                       " (got dim=" + std::to_string(info.header.dim) +
                       " inter=" + std::to_string(info.header.inter_dim) +
                       " n_cold=" + std::to_string(info.header.n_cold_experts) + ")";
            }
            return false;
        }
        const uint64_t fsize = static_cast<uint64_t>(fs::file_size(cand));
        const uint64_t need_bytes = info.cold_payload_offset +
            static_cast<uint64_t>(info.header.n_cold_experts) * static_cast<uint64_t>(info.header.expert_stride_bytes);
        if (fsize < need_bytes) {
            if (err) *err = "Truncated STRIXE2 file: " + cand.string();
            return false;
        }
        std::vector<uint8_t> seen(static_cast<size_t>(cfg.n_experts), 0u);
        for (uint32_t eid : info.cold_expert_ids) {
            if (eid >= static_cast<uint32_t>(cfg.n_experts) || seen[eid]) {
                if (err) *err = "STRIXE2 expert_id_map invalid/duplicate in " + cand.string();
                return false;
            }
            seen[eid] = 1u;
        }

        Strixe2LayerPlan& plan = strixe2_plans_[static_cast<size_t>(l)];
        plan.file_path          = cand.string();
        plan.payload_offset     = info.cold_payload_offset;
        plan.expert_stride      = info.header.expert_stride_bytes;
        plan.flatquant_absorbed = info.flatquant_absorbed;
        plan.cold_expert_ids    = std::move(info.cold_expert_ids);
        plan.valid              = true;
    }

    // Load FlatQuant Kronecker factors (explicit --flatquant-factors > <strixe2-dir>/flatquant_factors.safetensors > GGUF)
    std::string fq_path = opts.flatquant_factors_path;
    if (fq_path.empty()) {
        const fs::path auto_sf = dir / "flatquant_factors.safetensors";
        if (fs::exists(auto_sf)) fq_path = auto_sf.string();
    }
    if (!fq_path.empty()) {
        if (!load_flatquant_factors_safetensors(fq_path, static_cast<uint32_t>(cfg.d_model), flatquant_factors_, err)) {
            return false;
        }
    } else {
        (void)load_flatquant_factors_from_gguf(weights_.archive, static_cast<uint32_t>(cfg.n_layers),
                                               static_cast<uint32_t>(cfg.d_model), flatquant_factors_, nullptr);
    }

    for (int32_t l = 0; l < cfg.n_layers; ++l) {
        const Strixe2LayerPlan& plan = strixe2_plans_[static_cast<size_t>(l)];
        if (plan.valid && plan.flatquant_absorbed) {
            if (static_cast<uint32_t>(cfg.d_model) > kFlatQuantKroneckerMaxDim) {
                if (err) {
                    *err = "FlatQuant Kronecker Vulkan shader supports d_model <= " +
                           std::to_string(kFlatQuantKroneckerMaxDim) + " (got " + std::to_string(cfg.d_model) + ")";
                }
                return false;
            }
            if (flatquant_factors_.for_layer(static_cast<uint32_t>(l)) == nullptr) {
                if (err) {
                    *err = "STRIXE2 layer " + std::to_string(l) +
                           " has FLATQUANT_ABSORBED flag set but no valid FlatQuant P_L/P_R factors were found";
                }
                return false;
            }
        }
    }

    strixe2_all_layers_ready_ = any_moe && all_moe_covered;
    return true;
}

bool Gemma4Runner::init_vulkan_resources(const Gemma4LoadOptions& opts) {
    vk_active_           = false;
    vk_all_moe_direct_   = false;
    vk_all_moe_htq2_     = false;
    vk_shaders_ready_    = false;
    vk_lean_attn_active_ = false;
    vk_ple_gpu_proj_     = false;
    vk_use_q4_dp4a_      = false;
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
    if (!rt_.caps().has_bda) {
        rt_.destroy();
        return false;
    }

    Gemma4Config& cfg = weights_.cfg;
    // Validate power-of-two head_dim <= 512 for 3-bit TurboQuant KV
    bool tq3_head_dims_ok = opts.use_turboquant_kv;
    if (tq3_head_dims_ok) {
        for (int32_t l = 0; l < cfg.n_layers; ++l) {
            const int32_t hd = kv_states_[static_cast<size_t>(l)].head_dim;
            if (hd < 32 || hd > 512 || (hd & (hd - 1)) != 0) {
                tq3_head_dims_ok = false;
                break;
            }
        }
    }
    const std::string sdir = opts.shader_dir.empty() ? std::string(STRIX_DEFAULT_SHADER_DIR) : opts.shader_dir;
    std::string perr;
    if (!sdir.empty()) {
        p_geglu_              = rt_.create_pipeline_from_file(sdir + "/geglu.spv", sizeof(PcGeglu), 0, {}, &perr);
        p_ple_direct_         = rt_.create_pipeline_from_file(sdir + "/ple_direct_inject.spv", sizeof(PcPleDirect), 0, {}, &perr);
        p_gemma4_tq3_pack_    = rt_.create_pipeline_from_file(sdir + "/gemma4_tq3_pack.spv", sizeof(PcGemma4Tq3Pack), 0, {}, &perr);
        p_gemma4_attn_reduce_ = rt_.create_pipeline_from_file(sdir + "/gemma4_attn_reduce.spv", sizeof(PcGemma4AttnReduce), 0, {}, &perr);
        const bool use_tq3_vk = tq3_head_dims_ok && p_gemma4_tq3_pack_.valid();
        uint32_t kv_mode = use_tq3_vk ? 2u : (cfg.kv_fp16 ? 1u : 0u);
        p_gemma4_attn_lean_     = rt_.create_pipeline_from_file(sdir + "/gemma4_attn_lean.spv", sizeof(PcGemma4AttnLean), 32, {{0, kv_mode}, {1, 0u}}, &perr);
        p_gemma4_attn_lean_256_ = rt_.create_pipeline_from_file(sdir + "/gemma4_attn_lean.spv", sizeof(PcGemma4AttnLean), 32, {{0, kv_mode}, {1, 1u}}, &perr);
        if (use_tq3_vk && !p_gemma4_attn_lean_.valid()) {
            // Graceful fallback to FP16 if lean TQ3 shader unavailable
            kv_mode = cfg.kv_fp16 ? 1u : 0u;
            p_gemma4_attn_lean_     = rt_.create_pipeline_from_file(sdir + "/gemma4_attn_lean.spv", sizeof(PcGemma4AttnLean), 32, {{0, kv_mode}, {1, 0u}}, &perr);
            p_gemma4_attn_lean_256_ = rt_.create_pipeline_from_file(sdir + "/gemma4_attn_lean.spv", sizeof(PcGemma4AttnLean), 32, {{0, kv_mode}, {1, 1u}}, &perr);
        }
        p_gemma4_attn_flash_256_ = rt_.create_pipeline_from_file(sdir + "/gemma4_attn_flash.spv", sizeof(PcGemma4AttnLean), 32, {{0, kv_mode}, {1, 1u}}, &perr);
        p_gemma4_attn_flash_512_ = rt_.create_pipeline_from_file(sdir + "/gemma4_attn_flash.spv", sizeof(PcGemma4AttnLean), 32, {{0, kv_mode}, {1, 0u}}, &perr);
        if (rt_.caps().has_coop_matrix_f16) {
            p_gemma4_attn_flash_wmma_256_ = rt_.create_pipeline_from_file(sdir + "/gemma4_attn_flash_wmma.spv", sizeof(PcGemma4AttnLean), 32, {{0, kv_mode}, {1, 1u}}, &perr);
            p_gemma4_attn_flash_wmma_512_ = rt_.create_pipeline_from_file(sdir + "/gemma4_attn_flash_wmma.spv", sizeof(PcGemma4AttnLean), 32, {{0, kv_mode}, {1, 0u}}, &perr);
        }
        vk_xattn_keep_   = opts.xattention_keep;
        vk_xattn_stride_ = (opts.xattention_stride == 8u) ? 8u : 16u;
        vk_xattn_hd_     = 0u;
        vk_xattn_ready_  = false;
        if (vk_xattn_keep_ > 0.0f) {
            uint32_t global_hd = 0u;
            for (int32_t l = 0; l < cfg.n_layers; ++l) {
                const auto& lw = weights_.layers[static_cast<size_t>(l)];
                if (!lw.is_swa && (lw.head_dim == 128 || lw.head_dim == 512)) {
                    global_hd = static_cast<uint32_t>(lw.head_dim);
                    break;
                }
            }
            if (use_tq3_vk) {
                std::fprintf(stderr, "[strix] XAttention: requested (keep=%.2f), but TQ3 KV is active (requires FP16 KV) — using dense attention\n", vk_xattn_keep_);
            } else if (!cfg.kv_fp16) {
                std::fprintf(stderr, "[strix] XAttention: requested (keep=%.2f), but FP16 KV is disabled — using dense attention\n", vk_xattn_keep_);
            } else if (global_hd == 0u) {
                std::fprintf(stderr, "[strix] XAttention: requested (keep=%.2f), but global head_dim not in {128, 512} — using dense attention\n", vk_xattn_keep_);
            } else {
                p_xattn_cast_   = rt_.create_pipeline_from_file(sdir + "/xattn_prep.spv", sizeof(PcXAttnPrep), 32, {{0, 0u}}, &perr);
                p_xattn_topk_   = rt_.create_pipeline_from_file(sdir + "/xattn_prep.spv", sizeof(PcXAttnPrep), 32, {{0, 1u}}, &perr);
                p_xattn_score_  = rt_.create_pipeline_from_file(sdir + "/flash_xattn_tiled.spv", sizeof(PcXAttentionTiled), 32, {{0, 1u}, {1, global_hd}, {2, vk_xattn_stride_}}, &perr);
                if (rt_.caps().has_coop_matrix_f16 && (global_hd == 256u || global_hd == 512u)) {
                    p_xattn_wmma_ = rt_.create_pipeline_from_file(sdir + "/gemma4_attn_xattn_wmma.spv", sizeof(PcGemma4AttnXAttnWmma), 32, {{0, global_hd == 256u ? 1u : 0u}}, &perr);
                }
                p_xattn_sparse_ = rt_.create_pipeline_from_file(sdir + "/flash_xattn_tiled.spv", sizeof(PcXAttentionTiled), 32, {{0, 2u}, {1, global_hd}, {2, vk_xattn_stride_}}, &perr);
                if (p_xattn_cast_.valid() && p_xattn_topk_.valid() && p_xattn_score_.valid() &&
                    (p_xattn_wmma_.valid() || p_xattn_sparse_.valid())) {
                    vk_xattn_hd_ = global_hd;
                } else {
                    std::fprintf(stderr, "[strix] XAttention: shader load failed (%s) — using dense attention\n", perr.c_str());
                }
            }
        }
        cfg.kv_turboquant     = (kv_mode == 2u) && p_gemma4_attn_lean_.valid();
    vk_tq3_key_centering_ = cfg.kv_turboquant && opts.use_tq3_key_centering &&
                            (std::getenv("STRIX_NO_TQ3_KEY_CENTERING") == nullptr);
        if (cfg.kv_turboquant) {
            cfg.kv_fp16 = false;
        }
        p_gemma4_attn_        = rt_.create_pipeline_from_file(sdir + "/gemma4_attn.spv", sizeof(PcGemma4Attn), 0, {{0, cfg.kv_fp16 ? 1u : 0u}}, &perr);
        p_gemma4_attn_f32_    = rt_.create_pipeline_from_file(sdir + "/gemma4_attn.spv", sizeof(PcGemma4Attn), 0, {{0, 0u}}, &perr);
        p_gemma4_ops_         = rt_.create_pipeline_from_file(sdir + "/gemma4_ops.spv", sizeof(PcGemma4Ops), 32, {}, &perr);
        p_quantize_q8_1_      = rt_.create_pipeline_from_file(sdir + "/quantize_q8_1.spv", sizeof(PcQuantQ8_1), 32, {}, &perr);
        p_argmax_             = rt_.create_pipeline_from_file(sdir + "/argmax.spv", sizeof(PcArgmax), 32, {}, &perr);
        p_gemma4_moe_q4_0_     = rt_.create_pipeline_from_file(sdir + "/gemma4_moe_q4_0.spv", sizeof(PcGemma4MoeQ4_0), 32, {}, &perr);
        p_gemma4_moe_q4_0_grp_ = rt_.create_pipeline_from_file(sdir + "/gemma4_moe_q4_0_grp.spv", sizeof(PcGemma4MoeQ4_0Grp), 32, {{0, 0u}}, &perr);
        p_gemma4_moe_htq2_grp_ = rt_.create_pipeline_from_file(sdir + "/gemma4_moe_htq2_grp.spv", sizeof(PcGemma4MoeHtq2Grp), 32, {{0, 0u}}, &perr);
        if (rt_.caps().has_dp4a) {
            p_gemma4_moe_htq2_grp_dp4a_ = rt_.create_pipeline_from_file(sdir + "/gemma4_moe_htq2_grp.spv", sizeof(PcGemma4MoeHtq2Grp), 32, {{0, 1u}}, &perr);
        }
        p_flatquant_kronecker_ = rt_.create_pipeline_from_file(sdir + "/flatquant_kronecker.spv", sizeof(PcFlatQuantKron), 32, {}, &perr);
        if (rt_.caps().has_dp4a) {
            p_gemma4_moe_q4_0_grp_dp4a_ = rt_.create_pipeline_from_file(sdir + "/gemma4_moe_q4_0_grp.spv", sizeof(PcGemma4MoeQ4_0Grp), 32, {{0, 1u}}, &perr);
        }
        if (rt_.caps().has_coop_matrix_f16) {
            p_gemma4_moe_q4_0_wmma_ = rt_.create_pipeline_from_file(sdir + "/gemma4_moe_q4_0_wmma.spv", sizeof(PcGemma4MoeQ4_0Grp), 32, {}, &perr);
            p_gemm_wmma_f32_  = rt_.create_pipeline_from_file(sdir + "/gemm_wmma_bf16.spv", sizeof(PcGemvNoXds), 32, {{0, 1u}}, &perr);
            p_gemm_wmma_bf16_ = rt_.create_pipeline_from_file(sdir + "/gemm_wmma_bf16.spv", sizeof(PcGemvNoXds), 32, {{0, 0u}}, &perr);
            p_gemm_wmma_f16_  = rt_.create_pipeline_from_file(sdir + "/gemm_wmma_f16.spv",  sizeof(PcGemvNoXds), 32, {}, &perr);
            p_gemm_wmma_q4_0_ = rt_.create_pipeline_from_file(sdir + "/gemm_wmma_q4_0.spv", sizeof(PcGemvXds),   32, {}, &perr);
            p_gemm_wmma_q8_0_ = rt_.create_pipeline_from_file(sdir + "/gemm_wmma_q8_0.spv", sizeof(PcGemvXds),   32, {}, &perr);
            p_gemm_wmma_q4_k_ = rt_.create_pipeline_from_file(sdir + "/gemm_wmma_q4_k.spv", sizeof(PcGemvXds),   32, {{0, 0u}}, &perr);
            p_gemm_wmma_q3_k_ = rt_.create_pipeline_from_file(sdir + "/gemm_wmma_q4_k.spv", sizeof(PcGemvXds),   32, {{0, 1u}}, &perr);
            p_gemm_wmma_q5_k_ = rt_.create_pipeline_from_file(sdir + "/gemm_wmma_q5_k.spv", sizeof(PcGemvXds),   32, {}, &perr);
            p_gemm_wmma_q6_k_ = rt_.create_pipeline_from_file(sdir + "/gemm_wmma_q6_k.spv", sizeof(PcGemvXds),   32, {}, &perr);
        }
        p_gemv_f32_        = rt_.create_pipeline_from_file(sdir + "/gemv_f32.spv", sizeof(PcGemvNoXds), 32, {{0, 1u}}, &perr);
        p_gemv_f16_        = rt_.create_pipeline_from_file(sdir + "/gemv_f16.spv", sizeof(PcGemvNoXds), 32, {{0, 1u}}, &perr);
        p_gemv_bf16_       = rt_.create_pipeline_from_file(sdir + "/gemv_bf16.spv", sizeof(PcGemvNoXds), 32, {{0, 1u}}, &perr);
        p_gemv_q3_k_       = rt_.create_pipeline_from_file(sdir + "/gemv_q4_k.spv", sizeof(PcGemvXds), 32, {{0, 1u}, {1, 1u}, {2, 0u}}, &perr);
        p_gemv_q4_0_       = rt_.create_pipeline_from_file(sdir + "/gemv_q4_0.spv", sizeof(PcGemvXds), 32, {{0, 1u}}, &perr);
        p_gemv_q4_k_       = rt_.create_pipeline_from_file(sdir + "/gemv_q4_k.spv", sizeof(PcGemvXds), 32, {{0, 1u}, {1, 0u}, {2, 0u}}, &perr);
        p_gemv_q5_1_       = rt_.create_pipeline_from_file(sdir + "/gemv_q5_1.spv", sizeof(PcGemvXds), 32, {{0, 1u}}, &perr);
        p_gemv_q5_k_       = rt_.create_pipeline_from_file(sdir + "/gemv_q5_k.spv", sizeof(PcGemvXds), 32, {{0, 1u}, {1, 0u}}, &perr);
        p_gemv_q6_k_       = rt_.create_pipeline_from_file(sdir + "/gemv_q6_k.spv", sizeof(PcGemvXds), 32, {{0, 1u}, {1, 0u}}, &perr);
        p_gemv_q8_0_       = rt_.create_pipeline_from_file(sdir + "/gemv_q8_0.spv", sizeof(PcGemvXds), 32, {{0, 1u}, {1, 0u}}, &perr);
        p_gemv_f32_b8_     = rt_.create_pipeline_from_file(sdir + "/gemv_f32.spv", sizeof(PcGemvNoXds), 32, {{0, 8u}}, &perr);
        p_gemv_f16_b8_     = rt_.create_pipeline_from_file(sdir + "/gemv_f16.spv", sizeof(PcGemvNoXds), 32, {{0, 8u}}, &perr);
        p_gemv_bf16_b8_    = rt_.create_pipeline_from_file(sdir + "/gemv_bf16.spv", sizeof(PcGemvNoXds), 32, {{0, 8u}}, &perr);
        p_gemv_q3_k_b8_    = rt_.create_pipeline_from_file(sdir + "/gemv_q4_k.spv", sizeof(PcGemvXds), 32, {{0, 8u}, {1, 1u}, {2, 0u}}, &perr);
        p_gemv_q4_0_b4_    = rt_.create_pipeline_from_file(sdir + "/gemv_q4_0.spv", sizeof(PcGemvXds), 32, {{0, 4u}, {1, 0u}}, &perr);
        p_gemv_q4_0_b8_    = rt_.create_pipeline_from_file(sdir + "/gemv_q4_0.spv", sizeof(PcGemvXds), 32, {{0, 8u}, {1, 0u}}, &perr);
        if (rt_.caps().has_dp4a) {
            p_gemv_q4_0_dp4a_b1_ = rt_.create_pipeline_from_file(sdir + "/gemv_q4_0.spv", sizeof(PcGemvXds), 32, {{0, 1u}, {1, 1u}}, &perr);
            p_gemv_q4_0_dp4a_b4_ = rt_.create_pipeline_from_file(sdir + "/gemv_q4_0.spv", sizeof(PcGemvXds), 32, {{0, 4u}, {1, 1u}}, &perr);
            p_gemv_q4_0_dp4a_b8_ = rt_.create_pipeline_from_file(sdir + "/gemv_q4_0.spv", sizeof(PcGemvXds), 32, {{0, 8u}, {1, 1u}}, &perr);
        }
        p_gemv_q6_k_b4_    = rt_.create_pipeline_from_file(sdir + "/gemv_q6_k.spv", sizeof(PcGemvXds), 32, {{0, 4u}, {1, 0u}}, &perr);
        p_gemv_q4_k_b8_    = rt_.create_pipeline_from_file(sdir + "/gemv_q4_k.spv", sizeof(PcGemvXds), 32, {{0, 8u}, {1, 0u}, {2, 0u}}, &perr);
        p_gemv_q5_1_b8_    = rt_.create_pipeline_from_file(sdir + "/gemv_q5_1.spv", sizeof(PcGemvXds), 32, {{0, 8u}}, &perr);
        p_gemv_q5_k_b8_    = rt_.create_pipeline_from_file(sdir + "/gemv_q5_k.spv", sizeof(PcGemvXds), 32, {{0, 8u}, {1, 0u}}, &perr);
        p_gemv_q6_k_b8_    = rt_.create_pipeline_from_file(sdir + "/gemv_q6_k.spv", sizeof(PcGemvXds), 32, {{0, 8u}, {1, 0u}}, &perr);
        p_gemv_q8_0_b8_    = rt_.create_pipeline_from_file(sdir + "/gemv_q8_0.spv", sizeof(PcGemvXds), 32, {{0, 8u}, {1, 0u}}, &perr);
    }

    const bool core_ready = p_gemma4_attn_.valid() && p_geglu_.valid() && p_ple_direct_.valid() &&
                            p_gemma4_ops_.valid() && p_gemv_f32_.valid();
    vk_shaders_ready_ = p_gemma4_attn_.valid() || p_geglu_.valid() || p_ple_direct_.valid();
    if (!vk_shaders_ready_) {
        destroy_vulkan_resources();
        return false;
    }

    bool all_gpu_supported = core_ready && gpu_gemv_supported(weights_.output.type, cfg.d_model);
    auto check_pipe = [&](GgmlType t) -> bool {
        switch (t) {
            case GgmlType::F32:  return p_gemv_f32_.valid();
            case GgmlType::F16:  return p_gemv_f16_.valid();
            case GgmlType::BF16: return p_gemv_bf16_.valid();
            case GgmlType::Q3_K: return p_gemv_q3_k_.valid();
            case GgmlType::Q4_0: return p_gemv_q4_0_.valid();
            case GgmlType::Q4_K: return p_gemv_q4_k_.valid();
            case GgmlType::Q5_1: return p_gemv_q5_1_.valid();
            case GgmlType::Q5_K: return p_gemv_q5_k_.valid();
            case GgmlType::Q6_K: return p_gemv_q6_k_.valid();
            case GgmlType::Q8_0: return p_gemv_q8_0_.valid();
            default:             return false;
        }
    };
    all_gpu_supported = all_gpu_supported && check_pipe(weights_.output.type);

    for (int32_t l = 0; l < cfg.n_layers && all_gpu_supported; ++l) {
        const Gemma4LayerWeights& lw = weights_.layers[static_cast<size_t>(l)];
        const int32_t total_q_dim = cfg.n_heads * lw.head_dim;
        if (!gpu_gemv_supported(lw.attn_q.type, cfg.d_model) || !check_pipe(lw.attn_q.type) ||
            !gpu_gemv_supported(lw.attn_output.type, total_q_dim) || !check_pipe(lw.attn_output.type)) {
            all_gpu_supported = false;
            break;
        }
        if (!lw.is_cross_kv_shared) {
            if (!gpu_gemv_supported(lw.attn_k.type, cfg.d_model) || !check_pipe(lw.attn_k.type)) {
                all_gpu_supported = false;
                break;
            }
            if (lw.attn_v.valid() &&
                (!gpu_gemv_supported(lw.attn_v.type, cfg.d_model) || !check_pipe(lw.attn_v.type))) {
                all_gpu_supported = false;
                break;
            }
        }
        if (lw.ffn_gate.valid() && lw.ffn_up.valid() && lw.ffn_down.valid() && lw.ffn_dim > 0) {
            if (!gpu_gemv_supported(lw.ffn_gate.type, cfg.d_model) || !check_pipe(lw.ffn_gate.type) ||
                !gpu_gemv_supported(lw.ffn_up.type, cfg.d_model) || !check_pipe(lw.ffn_up.type) ||
                !gpu_gemv_supported(lw.ffn_down.type, lw.ffn_dim) || !check_pipe(lw.ffn_down.type)) {
                all_gpu_supported = false;
                break;
            }
        }
        if (lw.has_moe && cfg.n_experts > 0 && cfg.top_k > 0) {
            if (!gpu_gemv_supported(GgmlType::F32, cfg.d_model)) {
                all_gpu_supported = false;
                break;
            }
            if (lw.ffn_gate_up_exps.valid()) {
                if (!gpu_gemv_supported(lw.ffn_gate_up_exps.type, cfg.d_model) || !check_pipe(lw.ffn_gate_up_exps.type)) {
                    all_gpu_supported = false;
                    break;
                }
            } else {
                if (!gpu_gemv_supported(lw.ffn_gate_exps.type, cfg.d_model) || !check_pipe(lw.ffn_gate_exps.type) ||
                    !gpu_gemv_supported(lw.ffn_up_exps.type, cfg.d_model) || !check_pipe(lw.ffn_up_exps.type)) {
                    all_gpu_supported = false;
                    break;
                }
            }
            if (!gpu_gemv_supported(lw.ffn_down_exps.type, cfg.moe_ffn) || !check_pipe(lw.ffn_down_exps.type)) {
                all_gpu_supported = false;
                break;
            }
        }
        if (ple_.is_direct_token_mode()) {
            if (const DirectPleLayerWeights* dpl = ple_.direct_layer(l)) {
                if ((dpl->inp_gate.valid() && (!gpu_gemv_supported(dpl->inp_gate.type, cfg.d_model) || !check_pipe(dpl->inp_gate.type))) ||
                    (dpl->proj.valid() && (!gpu_gemv_supported(dpl->proj.type, cfg.ple_dim) || !check_pipe(dpl->proj.type)))) {
                    all_gpu_supported = false;
                    break;
                }
            }
        }
    }

    const bool ple_model_proj_gpu_ok = ple_.is_direct_token_mode() && cfg.ple_dim > 0 &&
        ple_.direct_model_proj().valid() &&
        gpu_gemv_supported(ple_.direct_model_proj().type, cfg.d_model) &&
        check_pipe(ple_.direct_model_proj().type);

    // Compact Vulkan batch limit (128 tokens/chunk saturates WMMA prefill while cutting SWA verify + scratch VRAM by ~265 MiB!)
    vk_max_batch_ = std::clamp<int32_t>(opts.max_batch > 0 ? opts.max_batch : 128,
                                        DraftTree::kMaxNodes,
                                        std::min<int32_t>(kVkMaxBatch, 128));

    if (ple_.is_direct_token_mode() && cfg.ple_dim > 0) {
        const size_t stg_bytes = static_cast<size_t>(vk_max_batch_) *
                                 static_cast<size_t>(cfg.n_layers) *
                                 static_cast<size_t>(cfg.ple_dim) * sizeof(float);
        const bool stg_dev_only = !rt_.caps().has_large_rebar_uma && ple_model_proj_gpu_ok && all_gpu_supported;
        vk_ple_staging_ = rt_.alloc_buffer(stg_bytes, /*host_cached=*/!stg_dev_only, /*device_only=*/stg_dev_only);
    }

    if (!all_gpu_supported) {
        vk_active_ = false;
        return vk_shaders_ready_;
    }

    // Decide whether all MoE Q4_0 experts can live directly in GPU weight arena (eliminates 30 CPU-GPU syncs/token!)
    uint64_t est_dense_bytes = weights_.output.byte_size;
    if (ple_.is_direct_token_mode()) {
        est_dense_bytes += ple_.direct_model_proj().byte_size;
        for (int32_t l = 0; l < cfg.n_layers; ++l) {
            if (const DirectPleLayerWeights* dpl = ple_.direct_layer(l)) {
                est_dense_bytes += dpl->inp_gate.byte_size + dpl->proj.byte_size;
            }
        }
    }
    uint64_t est_moe_bytes   = 0;
    uint64_t est_kv_bytes    = 0;
    bool any_moe_layer       = false;
    const bool want_htq2_moe = strixe2_all_layers_ready_ && p_gemma4_moe_htq2_grp_.valid() && p_flatquant_kronecker_.valid();
    bool all_moe_q4_0        = !want_htq2_moe && p_gemma4_moe_q4_0_.valid() && opts.vram_expert_budget_mb == 0 && opts.moe_cpu_layers == 0;
    const size_t kv_elem_bytes = cfg.kv_fp16 ? sizeof(uint16_t) : sizeof(float);
    for (int32_t l = 0; l < cfg.n_layers; ++l) {
        const Gemma4LayerWeights& lw = weights_.layers[static_cast<size_t>(l)];
        est_dense_bytes += lw.attn_q.byte_size + lw.attn_k.byte_size + lw.attn_v.byte_size +
                           lw.attn_output.byte_size + lw.ffn_gate.byte_size + lw.ffn_up.byte_size + lw.ffn_down.byte_size;
        if (lw.has_moe && cfg.n_experts > 0 && cfg.top_k > 0) {
            any_moe_layer = true;
            if (want_htq2_moe && static_cast<size_t>(l) < strixe2_plans_.size() && strixe2_plans_[static_cast<size_t>(l)].valid) {
                est_moe_bytes += static_cast<uint64_t>(cfg.n_experts) *
                                 static_cast<uint64_t>(strixe2_plans_[static_cast<size_t>(l)].expert_stride);
            } else {
                const bool gu_ok = lw.ffn_gate_up_exps.valid()
                    ? (lw.ffn_gate_up_exps.type == GgmlType::Q4_0)
                    : (lw.ffn_gate_exps.type == GgmlType::Q4_0 && lw.ffn_up_exps.type == GgmlType::Q4_0);
                const bool dn_ok = lw.ffn_down_exps.valid() && lw.ffn_down_exps.type == GgmlType::Q4_0;
                if (!gu_ok || !dn_ok) {
                    all_moe_q4_0 = false;
                }
                est_moe_bytes += lw.ffn_gate_up_exps.byte_size + lw.ffn_gate_exps.byte_size +
                                 lw.ffn_up_exps.byte_size + lw.ffn_down_exps.byte_size;
            }
        }
        const Gemma4LayerKvState& kv = kv_states_[static_cast<size_t>(l)];
        if (kv.owns_cache) {
            const uint64_t slot_b = cfg.kv_turboquant
                ? static_cast<uint64_t>(Gemma4Config::tq3_slot_bytes(kv.head_dim))
                : (static_cast<uint64_t>(kv.head_dim) * kv_elem_bytes);
            est_kv_bytes += 2ULL * static_cast<uint64_t>(kv.kv_capacity) *
                            static_cast<uint64_t>(kv.n_kv_heads) * slot_b;
        }
    }
    const uint64_t dev_vram = rt_.caps().device_local_bytes;
    const bool moe_fits_vram = (dev_vram == 0) ||
                               ((est_dense_bytes + est_moe_bytes + est_kv_bytes + (512ULL << 20)) < (dev_vram * 85ULL / 100ULL));
    const bool use_vk_htq2_moe   = any_moe_layer && want_htq2_moe && moe_fits_vram;
    const bool use_vk_direct_moe = use_vk_htq2_moe || (any_moe_layer && all_moe_q4_0 && moe_fits_vram);

    // Allocate weight, scratch, and host-visible arenas (128 MiB weight slabs avoid up to ~380 MiB tail fragmentation!)
    const bool dev_only = !rt_.caps().has_large_rebar_uma;
    const size_t batch_logit_bytes = static_cast<size_t>(DraftTree::kMaxNodes) * static_cast<size_t>(cfg.vocab_size) * sizeof(float);
    const size_t weight_slab_bytes = 128ULL << 20;
    vk_weight_arena_.init(&rt_, weight_slab_bytes, /*host_cached=*/false, /*device_only=*/dev_only);
    vk_scratch_arena_.init(&rt_, std::max<size_t>(32ULL << 20, batch_logit_bytes + (16ULL << 20)),
                           /*host_cached=*/false, /*device_only=*/dev_only);
    vk_host_arena_.init(&rt_, std::max<size_t>(32ULL << 20, batch_logit_bytes + (16ULL << 20)),
                        /*host_cached=*/true, /*device_only=*/false);

    auto upload_f32_vec = [&](const std::vector<float>& vec) -> uint64_t {
        if (vec.empty()) return 0;
        VkBufferRef ref = vk_weight_arena_.alloc_copy(vec.data(), vec.size() * sizeof(float), 256);
        return ref.valid() ? ref.bda : 0;
    };
    auto upload_tensor = [&](Gemma4TensorView& tv) -> bool {
        if (!tv.valid()) return true;
        VkBufferRef ref = vk_weight_arena_.alloc_copy(tv.host_ptr, tv.byte_size, 256);
        if (!ref.valid()) return false;
        tv.bda = ref.bda;
        return true;
    };

    bool upload_ok = true;
    vk_output_norm_bda_ = upload_f32_vec(weights_.output_norm);
    upload_ok = upload_ok && (weights_.output_norm.empty() || vk_output_norm_bda_ != 0);
    if (!weights_.rope_freqs.empty()) {
        vk_rope_freqs_bda_ = upload_f32_vec(weights_.rope_freqs);
        upload_ok = upload_ok && (vk_rope_freqs_bda_ != 0);
    }
    upload_ok = upload_ok && upload_tensor(weights_.output);
    if (weights_.tied_output) {
        weights_.tok_embd.bda = weights_.output.bda;
    }
    if (ple_model_proj_gpu_ok && upload_ok) {
        const DirectPleTensorDesc& mp = ple_.direct_model_proj();
        VkBufferRef rmp = vk_weight_arena_.alloc_copy(mp.host_ptr, mp.byte_size, 256);
        if (rmp.valid()) {
            vk_ple_model_proj_bda_ = rmp.bda;
            vk_ple_proj_norm_bda_  = upload_f32_vec(ple_.direct_proj_norm());
            if (ple_.direct_proj_norm().empty() || vk_ple_proj_norm_bda_ != 0) {
                vk_ple_gpu_proj_ = true;
            }
        }
    }

    int32_t max_head_dim = 1;
    int32_t max_kv_heads = 1;
    vk_layer_bdas_.assign(static_cast<size_t>(cfg.n_layers), LayerGpuBdAs{});
    for (int32_t l = 0; l < cfg.n_layers && upload_ok; ++l) {
        Gemma4LayerWeights& lw = weights_.layers[static_cast<size_t>(l)];
        LayerGpuBdAs& lb = vk_layer_bdas_[static_cast<size_t>(l)];
        max_head_dim = std::max(max_head_dim, lw.head_dim);
        max_kv_heads = std::max(max_kv_heads, lw.n_kv_heads);

        lb.attn_norm          = upload_f32_vec(lw.attn_norm);
        lb.attn_q_norm        = upload_f32_vec(lw.attn_q_norm);
        lb.attn_k_norm        = upload_f32_vec(lw.attn_k_norm);
        lb.attn_post_norm     = upload_f32_vec(lw.attn_post_norm);
        lb.ffn_norm           = upload_f32_vec(lw.ffn_norm);
        lb.ffn_post_norm_1    = upload_f32_vec(lw.ffn_post_norm_1);
        lb.ffn_pre_norm_2     = upload_f32_vec(lw.ffn_pre_norm_2);
        lb.ffn_gate_inp       = upload_f32_vec(lw.ffn_gate_inp);
        lb.ffn_gate_inp_bias  = upload_f32_vec(lw.ffn_gate_inp_bias);
        lb.ffn_gate_inp_scale = upload_f32_vec(lw.ffn_gate_inp_scale);
        lb.ffn_post_norm_2     = upload_f32_vec(lw.ffn_post_norm_2);
        lb.ffn_post_norm       = upload_f32_vec(lw.ffn_post_norm);
        lb.ffn_down_exps_scale = upload_f32_vec(lw.ffn_down_exps_scale);

        upload_ok = upload_ok &&
            upload_tensor(lw.attn_q) &&
            upload_tensor(lw.attn_k) &&
            upload_tensor(lw.attn_v) &&
            upload_tensor(lw.attn_output) &&
            upload_tensor(lw.ffn_gate) &&
            upload_tensor(lw.ffn_up) &&
            upload_tensor(lw.ffn_down);

        if (use_vk_htq2_moe && lw.has_moe && upload_ok) {
            const Strixe2LayerPlan& plan = strixe2_plans_[static_cast<size_t>(l)];
            const size_t total_layer_bytes = static_cast<size_t>(cfg.n_experts) * static_cast<size_t>(plan.expert_stride);
            std::vector<uint8_t> raw_buf(total_layer_bytes);
            std::ifstream ifs(plan.file_path, std::ios::binary);
            ifs.seekg(static_cast<std::streamoff>(plan.payload_offset), std::ios::beg);
            ifs.read(reinterpret_cast<char*>(raw_buf.data()), static_cast<std::streamsize>(total_layer_bytes));
            bool htq2_ok = static_cast<size_t>(ifs.gcount()) == total_layer_bytes;
            if (htq2_ok) {
                bool is_identity = true;
                for (uint32_t i = 0; i < static_cast<uint32_t>(cfg.n_experts); ++i) {
                    if (plan.cold_expert_ids[i] != i) { is_identity = false; break; }
                }
                const uint8_t* src_ptr = raw_buf.data();
                std::vector<uint8_t> reordered;
                if (!is_identity) {
                    reordered.resize(total_layer_bytes);
                    for (uint32_t i = 0; i < static_cast<uint32_t>(cfg.n_experts); ++i) {
                        const uint32_t eid = plan.cold_expert_ids[i];
                        std::memcpy(reordered.data() + static_cast<size_t>(eid) * plan.expert_stride,
                                    raw_buf.data() + static_cast<size_t>(i) * plan.expert_stride,
                                    plan.expert_stride);
                    }
                    src_ptr = reordered.data();
                }
                VkBufferRef ref = vk_weight_arena_.alloc_copy(src_ptr, total_layer_bytes, 256);
                htq2_ok = ref.valid();
                if (htq2_ok) {
                    lb.strixe2_experts_bda        = ref.bda;
                    lb.strixe2_exp_stride         = plan.expert_stride;
                    lb.strixe2_flatquant_absorbed = plan.flatquant_absorbed;
                    if (plan.flatquant_absorbed) {
                        const FlatQuantLayerFactors* lf = flatquant_factors_.for_layer(static_cast<uint32_t>(l));
                        if (lf && lf->valid()) {
                            lb.flatquant_pl_bda = upload_f32_vec(lf->p_l);
                            lb.flatquant_pr_bda = upload_f32_vec(lf->p_r);
                            lb.flatquant_kron_m = lf->kron_m;
                            lb.flatquant_kron_n = lf->kron_n;
                            htq2_ok = (lb.flatquant_pl_bda != 0 && lb.flatquant_pr_bda != 0);
                        } else {
                            htq2_ok = false;
                        }
                    }
                }
            }
            lb.vk_htq2_moe   = htq2_ok;
            lb.vk_direct_moe = htq2_ok;
            upload_ok = upload_ok && htq2_ok;
        } else if (use_vk_direct_moe && lw.has_moe && upload_ok) {
            bool moe_up_ok = true;
            if (lw.ffn_gate_up_exps.valid()) {
                moe_up_ok = upload_tensor(lw.ffn_gate_up_exps);
            } else {
                moe_up_ok = upload_tensor(lw.ffn_gate_exps) && upload_tensor(lw.ffn_up_exps);
            }
            moe_up_ok = moe_up_ok && upload_tensor(lw.ffn_down_exps);
            lb.vk_direct_moe = moe_up_ok;
            upload_ok = upload_ok && moe_up_ok;
        }

        if (ple_.is_direct_token_mode()) {
            if (const DirectPleLayerWeights* dpl = ple_.direct_layer(l)) {
                uint64_t ig_bda = 0, pr_bda = 0;
                if (dpl->inp_gate.valid()) {
                    VkBufferRef r = vk_weight_arena_.alloc_copy(dpl->inp_gate.host_ptr, dpl->inp_gate.byte_size, 256);
                    upload_ok = upload_ok && r.valid();
                    ig_bda = r.bda;
                }
                if (dpl->proj.valid()) {
                    VkBufferRef r = vk_weight_arena_.alloc_copy(dpl->proj.host_ptr, dpl->proj.byte_size, 256);
                    upload_ok = upload_ok && r.valid();
                    pr_bda = r.bda;
                }
                ple_.set_direct_layer_gpu_bdas(l, ig_bda, pr_bda);
                lb.ple_post_norm = upload_f32_vec(dpl->post_norm);
            }
        }

        // Device KV buffers for owning layers (compact SWA ring-buffer capacity + FP16 or 3-bit TurboQuant)
        // Owning SWA layers size verify/staging buffers to kVkMaxBatch so batched prefill never clobbers cross-shared SWA slots.
        Gemma4LayerKvState& kv = kv_states_[static_cast<size_t>(l)];
        if (kv.owns_cache && upload_ok) {
            const size_t cache_bytes = cfg.kv_turboquant
                ? (static_cast<size_t>(kv.kv_capacity) * static_cast<size_t>(kv.n_kv_heads) * Gemma4Config::tq3_slot_bytes(kv.head_dim))
                : (static_cast<size_t>(kv.kv_capacity) * static_cast<size_t>(kv.n_kv_heads) * static_cast<size_t>(kv.head_dim) * kv_elem_bytes);
            const size_t ver_cap     = (lw.is_swa && cfg.sliding_window > 0)
                ? static_cast<size_t>(std::max<int32_t>(DraftTree::kMaxNodes, vk_max_batch_))
                : static_cast<size_t>(DraftTree::kMaxNodes);
            const size_t ver_elems   = ver_cap *
                                       static_cast<size_t>(kv.n_kv_heads) *
                                       static_cast<size_t>(kv.head_dim);
            const size_t ver_bytes   = ver_elems * sizeof(float);
            kv.vk_k_cache  = vk_scratch_arena_.alloc_zeroed(cache_bytes, 256);
            kv.vk_v_cache  = vk_scratch_arena_.alloc_zeroed(cache_bytes, 256);
            kv.vk_k_verify = vk_scratch_arena_.alloc_zeroed(ver_bytes, 256);
            kv.vk_v_verify = vk_scratch_arena_.alloc_zeroed(ver_bytes, 256);
            if (vk_tq3_key_centering_) {
                const size_t kmean_bytes = static_cast<size_t>(kv.n_kv_heads) * static_cast<size_t>(kv.head_dim) * sizeof(float);
                kv.vk_k_mean = vk_scratch_arena_.alloc_zeroed(kmean_bytes, 256);
                upload_ok = upload_ok && kv.vk_k_mean.valid();
            }
            upload_ok = upload_ok && kv.vk_k_cache.valid() && kv.vk_v_cache.valid() &&
                        kv.vk_k_verify.valid() && kv.vk_v_verify.valid();
        }
    }

    if (upload_ok) {
        const size_t max_b       = static_cast<size_t>(vk_max_batch_);
        const size_t d_bytes     = max_b * static_cast<size_t>(cfg.d_model) * sizeof(float);
        const size_t q_bytes     = max_b * static_cast<size_t>(cfg.n_heads) * static_cast<size_t>(max_head_dim) * sizeof(float);
        const size_t kv_bytes    = max_b * static_cast<size_t>(max_kv_heads) * static_cast<size_t>(max_head_dim) * sizeof(float);
        const size_t ffn_bytes   = max_b * static_cast<size_t>(std::max(1, cfg.ffn_dim)) * sizeof(float);
        const size_t moe_bytes   = max_b * static_cast<size_t>(std::max(1, cfg.moe_ffn)) * sizeof(float);
        const size_t nexp_bytes  = max_b * static_cast<size_t>(std::max(1, cfg.n_experts)) * sizeof(float);
        const size_t topk_bytes  = max_b * static_cast<size_t>(std::max(1, cfg.top_k)) * sizeof(float);
        const size_t ple_bytes   = max_b * static_cast<size_t>(std::max(1, cfg.ple_dim)) * sizeof(float);
        const size_t logit_bytes = static_cast<size_t>(DraftTree::kMaxNodes) * static_cast<size_t>(cfg.vocab_size) * sizeof(float);

        vk_x_host_            = vk_host_arena_.alloc_zeroed(d_bytes, 256);
        vk_logits_host_       = vk_host_arena_.alloc_zeroed(logit_bytes, 256);
        vk_argmax_id_host_    = vk_host_arena_.alloc_zeroed(static_cast<size_t>(DraftTree::kMaxNodes) * sizeof(uint32_t), 256);
        vk_argmax_val_host_   = vk_host_arena_.alloc_zeroed(static_cast<size_t>(DraftTree::kMaxNodes) * sizeof(float), 256);
        if (vk_ple_gpu_proj_ && ple_.has_direct_token_embd() && cfg.ple_dim > 0) {
            const size_t ple_all_bytes = max_b * static_cast<size_t>(cfg.n_layers) * static_cast<size_t>(cfg.ple_dim) * sizeof(float);
            vk_ple_tok_staging_host_ = vk_host_arena_.alloc_zeroed(ple_all_bytes, 256);
            vk_ple_tok_staging_      = vk_scratch_arena_.alloc_zeroed(ple_all_bytes, 256);
            if (!vk_ple_tok_staging_host_.valid() || !vk_ple_tok_staging_.valid()) {
                vk_ple_gpu_proj_ = false;
            }
        }
        vk_node_pos_host_     = vk_host_arena_.alloc_zeroed(static_cast<size_t>(DraftTree::kMaxNodes) * sizeof(uint32_t), 256);
        vk_tree_mask_host_    = vk_host_arena_.alloc_zeroed(static_cast<size_t>(DraftTree::kMaxNodes) * sizeof(uint32_t), 256);
        vk_causal_mask_host_  = vk_host_arena_.alloc_zeroed(static_cast<size_t>(DraftTree::kMaxNodes) * sizeof(uint32_t), 256);
        if (vk_causal_mask_host_.valid()) {
            uint32_t* cm = static_cast<uint32_t*>(vk_causal_mask_host_.host_ptr);
            for (uint32_t i = 0; i < static_cast<uint32_t>(DraftTree::kMaxNodes); ++i) {
                cm[i] = (i == 31u) ? 0xFFFFFFFFu : ((1u << (i + 1u)) - 1u);
            }
        }
        vk_accept_nodes_host_ = vk_host_arena_.alloc_zeroed(static_cast<size_t>(DraftTree::kMaxNodes) * sizeof(uint32_t), 256);
        vk_topk_ids_host_     = vk_host_arena_.alloc_zeroed(topk_bytes, 256);
        vk_topk_wts_host_     = vk_host_arena_.alloc_zeroed(topk_bytes, 256);
        vk_moe_in_host_       = vk_host_arena_.alloc_zeroed(d_bytes, 256);
        vk_moe_out_host_      = vk_host_arena_.alloc_zeroed(d_bytes, 256);

        vk_x_             = vk_scratch_arena_.alloc_zeroed(d_bytes, 256);
        vk_attn_in_       = vk_scratch_arena_.alloc_zeroed(d_bytes, 256);
        vk_q_             = vk_scratch_arena_.alloc_zeroed(q_bytes, 256);
        vk_k_             = vk_scratch_arena_.alloc_zeroed(kv_bytes, 256);
        vk_v_             = vk_scratch_arena_.alloc_zeroed(kv_bytes, 256);
        vk_attn_out_      = vk_scratch_arena_.alloc_zeroed(q_bytes, 256);
        vk_attn_proj_     = vk_scratch_arena_.alloc_zeroed(d_bytes, 256);
        vk_attn_res_      = vk_scratch_arena_.alloc_zeroed(d_bytes, 256);
        vk_ffn_in_        = vk_scratch_arena_.alloc_zeroed(d_bytes, 256);
        vk_ffn_gate_      = vk_scratch_arena_.alloc_zeroed(ffn_bytes, 256);
        vk_ffn_up_        = vk_scratch_arena_.alloc_zeroed(ffn_bytes, 256);
        vk_ffn_act_       = vk_scratch_arena_.alloc_zeroed(ffn_bytes, 256);
        vk_ffn_out_       = vk_scratch_arena_.alloc_zeroed(d_bytes, 256);
        vk_moe_in_        = vk_scratch_arena_.alloc_zeroed(d_bytes, 256);
        vk_router_in_     = vk_scratch_arena_.alloc_zeroed(d_bytes, 256);
        vk_router_logits_ = vk_scratch_arena_.alloc_zeroed(nexp_bytes, 256);
        vk_router_probs_  = vk_scratch_arena_.alloc_zeroed(nexp_bytes, 256);
        const size_t moe_slot_mult    = use_vk_direct_moe ? static_cast<size_t>(std::max(1, cfg.top_k)) : 1ULL;
        if (use_vk_direct_moe && cfg.n_experts > 0) {
            vk_moe_exp_counts_  = vk_scratch_arena_.alloc_zeroed(static_cast<size_t>(cfg.n_experts) * sizeof(uint32_t), 256);
            vk_moe_exp_slots_   = vk_scratch_arena_.alloc_zeroed(static_cast<size_t>(cfg.n_experts) * max_b * sizeof(uint32_t), 256);
            vk_moe_active_meta_ = vk_scratch_arena_.alloc_zeroed((8ULL + static_cast<size_t>(cfg.n_experts)) * sizeof(uint32_t), 256);
        }
        if (use_vk_htq2_moe) {
            vk_moe_htq2_x_ = vk_scratch_arena_.alloc_zeroed(d_bytes, 256);
            upload_ok = upload_ok && vk_moe_htq2_x_.valid();
        }
        // Q8_1 SOA activation scratch for Wave32 INT8 DP4A Q4_0 GEMV + grouped MoE (~1 MiB max)
        {
            const size_t max_k_gemv = std::max<size_t>({
                static_cast<size_t>(cfg.d_model) * 2ULL,
                static_cast<size_t>(cfg.n_heads) * static_cast<size_t>(max_head_dim),
                static_cast<size_t>(std::max(1, cfg.ffn_dim)),
                static_cast<size_t>(std::max(1, cfg.moe_ffn)),
                16384ULL
            });
            const size_t moe_act_elems = max_b * moe_slot_mult * static_cast<size_t>(std::max(32, cfg.moe_ffn));
            const size_t q8_elems = std::max<size_t>({
                max_b * static_cast<size_t>(std::max(32, cfg.d_model)),
                moe_act_elems,
                8ULL * max_k_gemv
            });
            const size_t q8_aligned = ((q8_elems + 31ULL) / 32ULL) * 32ULL;
            vk_q8_xq_  = vk_scratch_arena_.alloc_zeroed(q8_aligned, 256);
            vk_q8_xds_ = vk_scratch_arena_.alloc_zeroed((q8_aligned / 32ULL) * 2ULL * sizeof(float), 256);
            vk_q8_max_elems_ = (vk_q8_xq_.valid() && vk_q8_xds_.valid()) ? q8_aligned : 0ULL;
        }
        vk_moe_sg_        = vk_scratch_arena_.alloc_zeroed(moe_bytes, 256);
        vk_moe_su_        = vk_scratch_arena_.alloc_zeroed(moe_bytes, 256);
        vk_moe_act_       = vk_scratch_arena_.alloc_zeroed(moe_bytes * moe_slot_mult, 256);
        vk_moe_exp_out_   = vk_scratch_arena_.alloc_zeroed(d_bytes * moe_slot_mult, 256);
        vk_moe_out_       = vk_scratch_arena_.alloc_zeroed(d_bytes, 256);
        vk_moe_batch_in_  = vk_scratch_arena_.alloc_zeroed(d_bytes, 256);
        vk_ffn_combined_  = vk_scratch_arena_.alloc_zeroed(d_bytes, 256);
        vk_ple_gate_      = vk_scratch_arena_.alloc_zeroed(ple_bytes, 256);
        vk_ple_proj_      = vk_scratch_arena_.alloc_zeroed(d_bytes, 256);
        vk_out_norm_      = vk_scratch_arena_.alloc_zeroed(d_bytes, 256);
        vk_logits_        = vk_scratch_arena_.alloc_zeroed(logit_bytes, 256);
        // LeanAttention Stream-K partial-softmax scratch (bounded to 1024 split-heads -> <= 2 MiB!)
        if (p_gemma4_attn_lean_.valid() && p_gemma4_attn_reduce_.valid()) {
            constexpr size_t kMaxLeanTasks = 1024ULL;
            vk_lean_o_  = vk_scratch_arena_.alloc_zeroed(kMaxLeanTasks * static_cast<size_t>(max_head_dim) * sizeof(float), 256);
            vk_lean_ml_ = vk_scratch_arena_.alloc_zeroed(kMaxLeanTasks * 2ULL * sizeof(float), 256);
            vk_lean_attn_active_ = vk_lean_o_.valid() && vk_lean_ml_.valid();
        }
        if (vk_xattn_hd_ > 0u && p_xattn_cast_.valid() && p_xattn_topk_.valid() && p_xattn_score_.valid() &&
            (p_xattn_wmma_.valid() || p_xattn_sparse_.valid()) && cfg.kv_fp16 && !cfg.kv_turboquant) {
            const uint32_t max_blk_chunk = static_cast<uint32_t>((max_b + 63ULL) / 64ULL);
            vk_xattn_max_n_blk_ = std::min<uint32_t>(2048u, static_cast<uint32_t>((std::max(cfg.max_seq_len, 4096) + 63) / 64));
            const size_t q16_bytes   = max_b * static_cast<size_t>(cfg.n_heads) * static_cast<size_t>(vk_xattn_hd_) * sizeof(uint16_t);
            const size_t score_bytes = static_cast<size_t>(cfg.n_heads) * max_blk_chunk * vk_xattn_max_n_blk_ * sizeof(float);
            const size_t keep_bytes  = static_cast<size_t>(cfg.n_heads) * max_blk_chunk * vk_xattn_max_n_blk_ * sizeof(uint32_t);
            vk_q_fp16_           = vk_scratch_arena_.alloc_zeroed(q16_bytes, 256);
            vk_xattn_scores_buf_ = vk_scratch_arena_.alloc_zeroed(score_bytes, 256);
            vk_xattn_keep_buf_   = vk_scratch_arena_.alloc_zeroed(keep_bytes, 256);
            vk_xattn_ready_      = vk_q_fp16_.valid() && vk_xattn_scores_buf_.valid() && vk_xattn_keep_buf_.valid();
            if (vk_xattn_ready_) {
                std::printf("[strix] XAttention active (100%% on-GPU, %s): keep=%.2f stride=%u HD=%u max_blk=%u (global FP16 KV prefill, T>=4096)\n",
                            p_xattn_wmma_.valid() ? "KHR_coopmat WMMA" : "scalar fallback",
                            vk_xattn_keep_, vk_xattn_stride_, vk_xattn_hd_, vk_xattn_max_n_blk_);
            } else {
                std::fprintf(stderr, "[strix] XAttention: scratch allocation failed — using dense attention\n");
            }
        }

        vk_cb_ = rt_.alloc_command_buffer();
        if (vk_moe_fence_ == VK_NULL_HANDLE) {
            vk_moe_fence_ = rt_.create_fence(false);
        }
        if (!vk_ple_gpu_proj_ && ple_.is_direct_token_mode() && cfg.ple_dim > 0 && vk_ple_staging_.host_ptr == nullptr) {
            upload_ok = false;
        }
        upload_ok = upload_ok && vk_x_host_.valid() && vk_logits_host_.valid() && vk_x_.valid() &&
                    vk_q_.valid() && vk_k_.valid() && vk_v_.valid() &&
                    vk_moe_batch_in_.valid() && vk_causal_mask_host_.valid() &&
                    vk_logits_.valid() && vk_cb_ != VK_NULL_HANDLE;
    }

    if (upload_ok) {
        vk_active_         = true;
        vk_all_moe_direct_ = use_vk_direct_moe;
        vk_all_moe_htq2_   = use_vk_htq2_moe;
        const char* env_dp4a = std::getenv("STRIX_Q4_DP4A");
        const bool allow_dp4a = rt_.caps().has_dp4a && !(env_dp4a && env_dp4a[0] == '0');
        vk_use_q4_dp4a_ = allow_dp4a && p_quantize_q8_1_.valid() && p_gemv_q4_0_dp4a_b1_.valid() &&
                          vk_q8_xq_.valid() && vk_q8_xds_.valid() && vk_q8_max_elems_ > 0;
    } else {
        // Keep CPU fallback functional if VRAM upload failed
        rt_.wait_idle();
        if (vk_cb_ != VK_NULL_HANDLE) {
            rt_.free_command_buffer(vk_cb_);
            vk_cb_ = VK_NULL_HANDLE;
        }
        if (vk_moe_fence_ != VK_NULL_HANDLE) {
            rt_.destroy_fence(vk_moe_fence_);
            vk_moe_fence_ = VK_NULL_HANDLE;
        }
        vk_host_arena_.destroy();
        vk_scratch_arena_.destroy();
        vk_weight_arena_.destroy();
        for (auto& kv : kv_states_) {
            kv.vk_k_cache = kv.vk_v_cache = kv.vk_k_verify = kv.vk_v_verify = {};
        }
        vk_active_ = false;
    }
    return vk_shaders_ready_;
#else
    (void)opts;
    return false;
#endif
}

void Gemma4Runner::destroy_metal_resources() {
#if STRIX_HAS_METAL && defined(__APPLE__)
    if (mtl_active_ || mtl_.is_initialized()) {
        mtl_.wait_idle();
        mtl_.destroy_pipeline(mp_geglu_);
        mtl_.destroy_pipeline(mp_ple_direct_);
        mtl_.destroy_pipeline(mp_gemma4_attn_);
        mtl_.destroy_pipeline(mp_gemma4_flash_attn_);
        mtl_.destroy_pipeline(mp_gemma4_flash_attn_d64_);
        mtl_.destroy_pipeline(mp_gemma4_flash_attn_d128_);
        mtl_.destroy_pipeline(mp_gemma4_flash_attn_d256_);
        mtl_.destroy_pipeline(mp_gemma4_flash_attn_d512_);
        mtl_.destroy_pipeline(mp_lean_attn_streamk_);
        mtl_.destroy_pipeline(mp_lean_attn_merge_);
        mtl_.destroy_pipeline(mp_tq_kv_encode_);
        mtl_.destroy_pipeline(mp_tq_kv_commit_);
        mtl_.destroy_pipeline(mp_tq_attn_streamk_);
        mtl_.destroy_pipeline(mp_tq_q_rotate_);
        mtl_.destroy_pipeline(mp_tq_kv_decode_half_);
        mtl_.destroy_pipeline(mp_tq_o_unrotate_);
        mtl_.destroy_pipeline(mp_tq_flash_attn_d64_);
        mtl_.destroy_pipeline(mp_tq_flash_attn_d128_);
        mtl_.destroy_pipeline(mp_tq_flash_attn_d256_);
        mtl_.destroy_pipeline(mp_tq_flash_attn_d512_);
        mtl_.destroy_pipeline(mp_k8v3_kv_encode_);
        mtl_.destroy_pipeline(mp_k8v3_kv_commit_);
        mtl_.destroy_pipeline(mp_k8v3_attn_streamk_);
        mtl_.destroy_pipeline(mp_k8v3_kv_decode_half_);
        mtl_.destroy_pipeline(mp_k8v3_flash_attn_d64_);
        mtl_.destroy_pipeline(mp_k8v3_flash_attn_d128_);
        mtl_.destroy_pipeline(mp_k8v3_flash_attn_d256_);
        mtl_.destroy_pipeline(mp_k8v3_flash_attn_d512_);
        mtl_.destroy_pipeline(mp_gemma4_ops_);
        mtl_.destroy_pipeline(mp_gemv_f32_);
        mtl_.destroy_pipeline(mp_gemv_f16_);
        mtl_.destroy_pipeline(mp_gemv_f16_persist_);
        mtl_.destroy_pipeline(mp_mtp_pack_next_xh_);
        mtl_.destroy_pipeline(mp_gemm_f16_64x64_);
        mtl_.destroy_pipeline(mp_gemv_bf16_);
        mtl_.destroy_pipeline(mp_gemv_q4_0_);
        mtl_.destroy_pipeline(mp_gemm_q4_0_);
        mtl_.destroy_pipeline(mp_gemm_q4_0_16x64_);
        mtl_.destroy_pipeline(mp_gemm_q4_0_32x64_);
        mtl_.destroy_pipeline(mp_gemm_q4_0_64x64_);
        mtl_.destroy_pipeline(mp_gemm_q4_0_128x64_);
        mtl_.destroy_pipeline(mp_cast_f32_to_f16_);
        mtl_.destroy_pipeline(mp_gemm_q4_0_16x64_h_);
        mtl_.destroy_pipeline(mp_gemm_q4_0_32x64_h_);
        mtl_.destroy_pipeline(mp_gemm_q4_0_64x64_h_);
        mtl_.destroy_pipeline(mp_gemm_q4_0_128x64_h_);
        if (mtl_gemm_xh_.valid()) mtl_.free_buffer(mtl_gemm_xh_);
        mtl_.destroy_pipeline(mp_gemv_q4_k_);
        mtl_.destroy_pipeline(mp_gemv_q5_1_);
        mtl_.destroy_pipeline(mp_gemv_q5_k_);
        mtl_.destroy_pipeline(mp_gemv_q6_k_);
        mtl_.destroy_pipeline(mp_gemv_q8_0_);
        mtl_.destroy_pipeline(mp_moe_combine_);
        mtl_.destroy_pipeline(mp_moe_group_);
        mtl_.destroy_pipeline(mp_moe_group_budgeted_);
        mtl_.destroy_pipeline(mp_moe_f32_);
        mtl_.destroy_pipeline(mp_moe_bf16_);
        mtl_.destroy_pipeline(mp_moe_q4_0_);
        mtl_.destroy_pipeline(mp_moe_q4_0_grouped_);
        mtl_.destroy_pipeline(mp_moe_q4_0_gemm_grouped_);
        mtl_.destroy_pipeline(mp_moe_q4_k_);
        mtl_.destroy_pipeline(mp_moe_q5_1_);
        mtl_.destroy_pipeline(mp_moe_q5_k_);
        mtl_.destroy_pipeline(mp_moe_q6_k_);
        mtl_.destroy_pipeline(mp_moe_q8_0_);
        mtl_.destroy_pipeline(mp_flatquant_kronecker_);
        mtl_.destroy_pipeline(mp_wht64_);
        mtl_.destroy_pipeline(mp_strixe2_htq2_gemv_);
        mtl_.destroy_pipeline(mp_strixe2_htq2_moe_swiglu_);
        mtl_.destroy_pipeline(mp_strixe2_htq2_moe_down_);
        mtl_.destroy_pipeline(mp_strixe2_htq2_gemma4_geglu_);
        mtl_.destroy_pipeline(mp_strixe2_htq2_gemma4_down_);
        destroy_metal_expert_pool();
        for (auto& mb : mtl_layer_bufs_) {
            if (mb.mtl_strixe2_experts.valid()) {
                mtl_.free_buffer(mb.mtl_strixe2_experts);
            }
        }
        for (auto& mf : mtl_mmap_files_) {
            mtl_.free_buffer(mf);
        }
        mtl_mmap_files_.clear();
        mtl_scratch_arena_.destroy();
        mtl_weight_arena_.destroy();
        mtl_.destroy();
    }
    for (auto& kv : kv_states_) {
        kv.mtl_k_cache = kv.mtl_v_cache = kv.mtl_k_verify = kv.mtl_v_verify = {};
    }
    mtl_layer_bufs_.clear();
    mtl_all_moe_direct_ = false;
    mtl_all_moe_htq2_ = false;
    mtl_kv_fp16_ = false;
    mtl_kv_tq3_ = false;
    mtl_kv_k8v3_ = false;
    mtl_output_norm_ = mtl_rope_freqs_ = mtl_output_weight_ = mtl_tok_embd_ = mtl_ple_model_proj_ = mtl_ple_proj_norm_ = mtl_ple_tok_staging_ = mtl_ple_staging_ = {};
    mtl_ple_model_proj_type_ = GgmlType::F16;
    mtl_ple_tok_embd_ = {};
    mtl_ple_tok_embd_scale_ = 1.0f;
    mtl_x_ = mtl_attn_in_ = mtl_q_ = mtl_k_ = mtl_v_ = mtl_attn_out_ = mtl_attn_proj_ = mtl_attn_res_ = {};
    mtl_ffn_in_ = mtl_ffn_gate_ = mtl_ffn_up_ = mtl_ffn_act_ = mtl_ffn_out_ = {};
    mtl_moe_in_ = mtl_router_in_ = mtl_router_logits_ = mtl_router_probs_ = {};
    mtl_topk_ids_ = mtl_topk_wts_ = mtl_moe_exp_counts_ = mtl_moe_exp_slots_ = mtl_moe_htq2_x_ = mtl_moe_sg_ = mtl_moe_su_ = mtl_moe_gu_ = mtl_moe_act_ = mtl_moe_exp_out_ = mtl_moe_out_ = mtl_moe_batch_in_ = {};
    mtl_ffn_combined_ = mtl_ple_gate_ = mtl_ple_proj_ = mtl_out_norm_ = mtl_logits_ = {};
    mtl_node_pos_ = mtl_tree_mask_ = mtl_causal_mask_ = mtl_accept_nodes_ = {};
    mtl_gemm_xh_ = {};
    mtl_lean_partial_m_ = mtl_lean_partial_l_ = mtl_lean_partial_o_ = mtl_lean_task_counts_ = {};
    mtl_tq_q_rot_ = mtl_tq_q_qjl_ = mtl_tq_k_mse_ = mtl_tq_k_qjl_ = mtl_tq_v_rot_ = mtl_tq_m_ = mtl_tq_l_ = mtl_tq_o_ = {};
    mtl_tq_dec_elems_ = 0;
#endif
    mtl_active_ = false;
}

bool Gemma4Runner::init_metal_resources(const Gemma4LoadOptions& opts) {
    mtl_active_ = false;
#if STRIX_HAS_METAL && defined(__APPLE__)
    if (opts.force_cpu) return false;
    if (const char* env = std::getenv("STRIX_GEMMA4_FORCE_CPU")) {
        if (env[0] == '1') return false;
    }
    if (!MetalRuntime::is_available()) return false;

    const int32_t ord = opts.device_ordinal >= 0 ? opts.device_ordinal : 0;
    std::string merr;
    if (!mtl_.init(ord, &merr)) {
        return false;
    }

#ifdef STRIX_DEFAULT_METAL_SHADER_DIR
    const std::string sdir = std::string(STRIX_DEFAULT_METAL_SHADER_DIR);
#else
    const std::string sdir = "metal_shaders";
#endif
    if (!mtl_.load_shader_directory(sdir, &merr)) {
        std::fprintf(stderr, "[gemma4-metal] shader load failed (%s): %s; falling back to CPU\n",
                     sdir.c_str(), merr.c_str());
        destroy_metal_resources();
        return false;
    }

    mp_geglu_       = mtl_.create_pipeline("geglu", "geglu", {}, &merr);
    mp_ple_direct_  = mtl_.create_pipeline("ple_direct_inject", "ple_direct_inject", {}, &merr);
    mp_gemma4_attn_       = mtl_.create_pipeline("gemma4_attn", "gemma4_attn", {}, &merr);
    mp_gemma4_flash_attn_ = mtl_.create_pipeline("gemma4_flash_attn_prefill", "gemma4_attn", {}, &merr);
    if (mtl_.caps().supports_tensor_ops) {
        mp_gemma4_flash_attn_d64_  = mtl_.create_pipeline("gemma4_flash_attn_tensor_d64",  "gemma4_attn", {}, &merr);
        mp_gemma4_flash_attn_d128_ = mtl_.create_pipeline("gemma4_flash_attn_tensor_d128", "gemma4_attn", {}, &merr);
        mp_gemma4_flash_attn_d256_ = mtl_.create_pipeline("gemma4_flash_attn_tensor_d256", "gemma4_attn", {}, &merr);
        mp_gemma4_flash_attn_d512_ = mtl_.create_pipeline("gemma4_flash_attn_tensor_d512", "gemma4_attn", {}, &merr);
    }
    mp_lean_attn_streamk_ = mtl_.create_pipeline("gemma4_lean_attn_streamk", "turboquant_lean_attn", {}, &merr);
    mp_lean_attn_merge_   = mtl_.create_pipeline("gemma4_lean_attn_merge",   "turboquant_lean_attn", {}, &merr);
    mp_tq_kv_encode_      = mtl_.create_pipeline("turboquant_kv_encode",     "turboquant_lean_attn", {}, &merr);
    mp_tq_kv_commit_      = mtl_.create_pipeline("turboquant_kv_commit",     "turboquant_lean_attn", {}, &merr);
    mp_tq_attn_streamk_   = mtl_.create_pipeline("turboquant_attn_streamk",  "turboquant_lean_attn", {}, &merr);
    mp_tq_q_rotate_       = mtl_.create_pipeline("turboquant_q_rotate",      "turboquant_lean_attn", {}, &merr);
    mp_tq_kv_decode_half_ = mtl_.create_pipeline("turboquant_kv_decode_half","turboquant_lean_attn", {}, &merr);
    mp_tq_o_unrotate_     = mtl_.create_pipeline("turboquant_o_unrotate",    "turboquant_lean_attn", {}, &merr);
    if (mtl_.caps().supports_tensor_ops) {
        mp_tq_flash_attn_d64_  = mtl_.create_pipeline("turboquant_flash_attn_tensor_d64",  "turboquant_lean_attn", {}, &merr);
        mp_tq_flash_attn_d128_ = mtl_.create_pipeline("turboquant_flash_attn_tensor_d128", "turboquant_lean_attn", {}, &merr);
        mp_tq_flash_attn_d256_ = mtl_.create_pipeline("turboquant_flash_attn_tensor_d256", "turboquant_lean_attn", {}, &merr);
        mp_tq_flash_attn_d512_ = mtl_.create_pipeline("turboquant_flash_attn_tensor_d512", "turboquant_lean_attn", {}, &merr);
    }
    mp_k8v3_kv_encode_      = mtl_.create_pipeline("k8v3_kv_encode",      "turboquant_lean_attn", {}, &merr);
    mp_k8v3_kv_commit_      = mtl_.create_pipeline("k8v3_kv_commit",      "turboquant_lean_attn", {}, &merr);
    mp_k8v3_attn_streamk_   = mtl_.create_pipeline("k8v3_attn_streamk",   "turboquant_lean_attn", {}, &merr);
    mp_k8v3_kv_decode_half_ = mtl_.create_pipeline("k8v3_kv_decode_half", "turboquant_lean_attn", {}, &merr);
    if (mtl_.caps().supports_tensor_ops) {
        mp_k8v3_flash_attn_d64_  = mtl_.create_pipeline("k8v3_flash_attn_tensor_d64",  "turboquant_lean_attn", {}, &merr);
        mp_k8v3_flash_attn_d128_ = mtl_.create_pipeline("k8v3_flash_attn_tensor_d128", "turboquant_lean_attn", {}, &merr);
        mp_k8v3_flash_attn_d256_ = mtl_.create_pipeline("k8v3_flash_attn_tensor_d256", "turboquant_lean_attn", {}, &merr);
        mp_k8v3_flash_attn_d512_ = mtl_.create_pipeline("k8v3_flash_attn_tensor_d512", "turboquant_lean_attn", {}, &merr);
    }
    mp_gemma4_ops_        = mtl_.create_pipeline("gemma4_ops", "gemma4_ops", {}, &merr);
    mp_gemv_f32_          = mtl_.create_pipeline("gemv_f32", "gemv_f32", {}, &merr);
    mp_gemv_f16_          = mtl_.create_pipeline("gemv_f16", "gemv_f16", {}, &merr);
    mp_gemv_f16_persist_  = mtl_.create_pipeline("gemv_f16_persist", "gemv_f16", {}, &merr);
    mp_mtp_pack_next_xh_  = mtl_.create_pipeline("mtp_pack_next_xh", "gemv_f16", {}, &merr);
    if (mtl_.caps().supports_tensor_ops) {
        mp_gemm_f16_64x64_ = mtl_.create_pipeline("gemm_f16_64x64", "gemv_f16", {}, &merr);
    }
    mp_gemv_bf16_         = mtl_.create_pipeline("gemv_bf16", "gemv_bf16", {}, &merr);
    mp_gemv_q4_0_         = mtl_.create_pipeline("gemv_q4_0", "gemv_q4_0", {}, &merr);
    mp_gemm_q4_0_         = mtl_.create_pipeline("gemm_q4_0", "gemm_q4_0", {}, &merr);
    mp_gemm_q4_0_64x64_   = mtl_.create_pipeline("gemm_q4_0_64x64", "gemm_q4_0", {}, &merr);
    if (mtl_.caps().supports_tensor_ops) {
        mp_gemm_q4_0_16x64_  = mtl_.create_pipeline("gemm_q4_0_16x64",  "gemm_q4_0", {}, &merr);
        mp_gemm_q4_0_32x64_  = mtl_.create_pipeline("gemm_q4_0_32x64",  "gemm_q4_0", {}, &merr);
        mp_gemm_q4_0_128x64_   = mtl_.create_pipeline("gemm_q4_0_128x64",   "gemm_q4_0", {}, &merr);
        mp_cast_f32_to_f16_    = mtl_.create_pipeline("cast_f32_to_f16",    "gemm_q4_0", {}, &merr);
        mp_gemm_q4_0_16x64_h_  = mtl_.create_pipeline("gemm_q4_0_16x64_h",  "gemm_q4_0", {}, &merr);
        mp_gemm_q4_0_32x64_h_  = mtl_.create_pipeline("gemm_q4_0_32x64_h",  "gemm_q4_0", {}, &merr);
        mp_gemm_q4_0_64x64_h_  = mtl_.create_pipeline("gemm_q4_0_64x64_h",  "gemm_q4_0", {}, &merr);
        mp_gemm_q4_0_128x64_h_ = mtl_.create_pipeline("gemm_q4_0_128x64_h", "gemm_q4_0", {}, &merr);
        if (mp_cast_f32_to_f16_.valid()) mtl_gemm_xh_ = mtl_.alloc_buffer(16ULL * 1024ULL * 1024ULL);
    }
    mp_gemv_q4_k_   = mtl_.create_pipeline("gemv_q4_k", "gemv_q4_k", {}, &merr);
    mp_gemv_q5_1_   = mtl_.create_pipeline("gemv_q5_1", "gemv_q5_1", {}, &merr);
    mp_gemv_q5_k_   = mtl_.create_pipeline("gemv_q5_k", "gemv_q5_k", {}, &merr);
    mp_gemv_q6_k_   = mtl_.create_pipeline("gemv_q6_k", "gemv_q6_k", {}, &merr);
    mp_gemv_q8_0_   = mtl_.create_pipeline("gemv_q8_0", "gemv_q8_0", {}, &merr);
    mp_moe_combine_ = mtl_.create_pipeline("gemma4_moe", "gemma4_moe", {}, &merr);
    mp_moe_group_   = mtl_.create_pipeline("gemma4_moe_group_experts", "gemma4_moe", {}, &merr);
    mp_moe_group_budgeted_ = mtl_.create_pipeline("gemma4_moe_group_experts_budgeted", "gemma4_moe", {}, &merr);
    mp_moe_f32_     = mtl_.create_pipeline("gemma4_moe_gemv_f32", "gemma4_moe", {}, &merr);
    mp_moe_bf16_    = mtl_.create_pipeline("gemma4_moe_gemv_bf16", "gemma4_moe", {}, &merr);
    mp_moe_q4_0_    = mtl_.create_pipeline("gemma4_moe_gemv_q4_0", "gemma4_moe", {}, &merr);
    mp_moe_q4_0_grouped_ = mtl_.create_pipeline("gemma4_moe_gemv_q4_0_grouped", "gemma4_moe", {}, &merr);
    if (mtl_.caps().supports_tensor_ops) {
        mp_moe_q4_0_gemm_grouped_ = mtl_.create_pipeline("gemma4_moe_gemm_q4_0_grouped_m32n64", "gemma4_moe", {}, &merr);
    }
    mp_moe_q4_k_    = mtl_.create_pipeline("gemma4_moe_gemv_q4_k", "gemma4_moe", {}, &merr);
    mp_moe_q5_1_    = mtl_.create_pipeline("gemma4_moe_gemv_q5_1", "gemma4_moe", {}, &merr);
    mp_moe_q5_k_    = mtl_.create_pipeline("gemma4_moe_gemv_q5_k", "gemma4_moe", {}, &merr);
    mp_moe_q6_k_    = mtl_.create_pipeline("gemma4_moe_gemv_q6_k", "gemma4_moe", {}, &merr);
    mp_moe_q8_0_    = mtl_.create_pipeline("gemma4_moe_gemv_q8_0", "gemma4_moe", {}, &merr);
    mp_flatquant_kronecker_    = mtl_.create_pipeline("flatquant_kronecker",     "flatquant_kronecker", {}, &merr);
    mp_wht64_                  = mtl_.create_pipeline("wht64_transform_f32",     "strixe2_htq2_gemv",   {}, &merr);
    mp_strixe2_htq2_gemv_         = mtl_.create_pipeline("strixe2_htq2_gemv",                 "strixe2_htq2_gemv", {}, &merr);
    mp_strixe2_htq2_moe_swiglu_   = mtl_.create_pipeline("strixe2_htq2_moe_swiglu",           "strixe2_htq2_gemv", {}, &merr);
    mp_strixe2_htq2_moe_down_     = mtl_.create_pipeline("strixe2_htq2_moe_down",             "strixe2_htq2_gemv", {}, &merr);
    mp_strixe2_htq2_gemma4_geglu_ = mtl_.create_pipeline("strixe2_htq2_gemma4_geglu_grouped", "strixe2_htq2_gemv", {}, &merr);
    mp_strixe2_htq2_gemma4_down_  = mtl_.create_pipeline("strixe2_htq2_gemma4_down_grouped",  "strixe2_htq2_gemv", {}, &merr);

    auto check_pipe = [&](GgmlType t) -> bool {
        switch (t) {
            case GgmlType::F32:  return mp_gemv_f32_.valid();
            case GgmlType::F16:  return mp_gemv_f16_.valid();
            case GgmlType::BF16: return mp_gemv_bf16_.valid();
            case GgmlType::Q4_0: return mp_gemv_q4_0_.valid();
            case GgmlType::Q4_K: return mp_gemv_q4_k_.valid();
            case GgmlType::Q5_1: return mp_gemv_q5_1_.valid();
            case GgmlType::Q5_K: return mp_gemv_q5_k_.valid();
            case GgmlType::Q6_K: return mp_gemv_q6_k_.valid();
            case GgmlType::Q8_0: return mp_gemv_q8_0_.valid();
            default:             return false;
        }
    };
    auto check_moe_pipe = [&](GgmlType t) -> bool {
        if (!mp_moe_combine_.valid()) return false;
        switch (t) {
            case GgmlType::F32:  return mp_moe_f32_.valid();
            case GgmlType::BF16: return mp_moe_bf16_.valid();
            case GgmlType::Q4_0: return mp_moe_q4_0_.valid();
            case GgmlType::Q4_K: return mp_moe_q4_k_.valid();
            case GgmlType::Q5_1: return mp_moe_q5_1_.valid();
            case GgmlType::Q5_K: return mp_moe_q5_k_.valid();
            case GgmlType::Q6_K: return mp_moe_q6_k_.valid();
            case GgmlType::Q8_0: return mp_moe_q8_0_.valid();
            default:             return false;
        }
    };

    const Gemma4Config& cfg = weights_.cfg;
    std::string fail_reason;
    bool ok = mp_geglu_.valid() && mp_ple_direct_.valid() && mp_gemma4_attn_.valid() &&
              mp_gemma4_ops_.valid() && mp_gemv_f32_.valid() &&
              metal_gemv_supported(weights_.output.type, cfg.d_model) && check_pipe(weights_.output.type);
    if (!ok) {
        fail_reason = std::string("core pipelines or output weight unsupported (type=") +
                      ggml_type_name(weights_.output.type) + ", d_model=" + std::to_string(cfg.d_model) + ")";
    }

    for (int32_t l = 0; l < cfg.n_layers && ok; ++l) {
        const Gemma4LayerWeights& lw = weights_.layers[static_cast<size_t>(l)];
        const int32_t total_q_dim = cfg.n_heads * lw.head_dim;
        if (!metal_gemv_supported(lw.attn_q.type, cfg.d_model) || !check_pipe(lw.attn_q.type) ||
            !metal_gemv_supported(lw.attn_output.type, total_q_dim) || !check_pipe(lw.attn_output.type)) {
            fail_reason = "layer " + std::to_string(l) + " attn_q/attn_output type unsupported (" +
                          ggml_type_name(lw.attn_q.type) + "/" + ggml_type_name(lw.attn_output.type) + ")";
            ok = false; break;
        }
        if (!lw.is_cross_kv_shared) {
            if (!metal_gemv_supported(lw.attn_k.type, cfg.d_model) || !check_pipe(lw.attn_k.type)) {
                fail_reason = "layer " + std::to_string(l) + " attn_k type unsupported (" + ggml_type_name(lw.attn_k.type) + ")";
                ok = false; break;
            }
            if (lw.attn_v.valid() && (!metal_gemv_supported(lw.attn_v.type, cfg.d_model) || !check_pipe(lw.attn_v.type))) {
                fail_reason = "layer " + std::to_string(l) + " attn_v type unsupported (" + ggml_type_name(lw.attn_v.type) + ")";
                ok = false; break;
            }
        }
        if (lw.ffn_gate.valid() && lw.ffn_up.valid() && lw.ffn_down.valid() && lw.ffn_dim > 0) {
            if (!metal_gemv_supported(lw.ffn_gate.type, cfg.d_model) || !check_pipe(lw.ffn_gate.type) ||
                !metal_gemv_supported(lw.ffn_up.type, cfg.d_model) || !check_pipe(lw.ffn_up.type) ||
                !metal_gemv_supported(lw.ffn_down.type, lw.ffn_dim) || !check_pipe(lw.ffn_down.type)) {
                fail_reason = "layer " + std::to_string(l) + " dense FFN type unsupported (" +
                              ggml_type_name(lw.ffn_gate.type) + "/" + ggml_type_name(lw.ffn_down.type) + ")";
                ok = false; break;
            }
        }
        if (ple_.is_direct_token_mode()) {
            if (const DirectPleLayerWeights* dpl = ple_.direct_layer(l)) {
                if ((dpl->inp_gate.valid() && (!metal_gemv_supported(dpl->inp_gate.type, cfg.d_model) || !check_pipe(dpl->inp_gate.type))) ||
                    (dpl->proj.valid() && (!metal_gemv_supported(dpl->proj.type, cfg.ple_dim) || !check_pipe(dpl->proj.type)))) {
                    fail_reason = "layer " + std::to_string(l) + " PLE type unsupported";
                    ok = false; break;
                }
            }
        }
    }
    if (!ok) {
        std::fprintf(stderr, "[gemma4-metal] Metal init gate rejected model: %s; falling back to CPU\n",
                     fail_reason.c_str());
        destroy_metal_resources();
        return false;
    }

    // Zero-copy UMA aliasing over mmap'd GGUF files (eliminates 13-16 GiB weight duplication on Apple Silicon)
    const uint64_t max_buf_len = mtl_.caps().max_buffer_length;
    for (const auto& mf : weights_.archive.files()) {
        if (mf.borrowed || mf.no_mmap || !mf.mmap_base || mf.file_size == 0) continue;
        const size_t aligned_sz = (mf.file_size + kDarwinPageSize - 1ULL) & ~(kDarwinPageSize - 1ULL);
        if (max_buf_len > 0 && aligned_sz > max_buf_len) continue;
        MetalBufferRef wrapped = mtl_.wrap_no_copy(mf.mmap_base, aligned_sz, nullptr);
        if (wrapped.valid()) {
            mtl_mmap_files_.push_back(wrapped);
        }
    }

    auto try_alias_mmap = [&](const uint8_t* ptr, size_t byte_size) -> MetalBufferRef {
        if (!ptr || byte_size == 0) return {};
        const uintptr_t p = reinterpret_cast<uintptr_t>(ptr);
        for (const auto& fb : mtl_mmap_files_) {
            const uintptr_t base = reinterpret_cast<uintptr_t>(fb.host_ptr);
            if (p >= base && (p - base) + byte_size <= fb.size) {
                const size_t off = static_cast<size_t>(p - base);
                if ((off & 3ULL) == 0ULL) {
                    MetalBufferRef sub{};
                    sub.mtl_buffer  = fb.mtl_buffer;
                    sub.gpu_address = fb.gpu_address ? (fb.gpu_address + off) : 0;
                    sub.host_ptr    = const_cast<uint8_t*>(ptr);
                    sub.size        = byte_size;
                    sub.offset      = fb.offset + off;
                    sub.is_suballoc = true;
                    sub.is_no_copy  = true;
                    return sub;
                }
            }
        }
        return {};
    };

    const size_t max_b = static_cast<size_t>(kMtlMaxBatch);
    const size_t batch_logit_bytes = static_cast<size_t>(DraftTree::kMaxNodes) * static_cast<size_t>(cfg.vocab_size) * sizeof(float);
    const size_t weight_slab_bytes = mtl_mmap_files_.empty() ? (64ULL << 20) : (16ULL << 20);
    mtl_weight_arena_.init(&mtl_, weight_slab_bytes);
    mtl_scratch_arena_.init(&mtl_, std::max<size_t>(32ULL << 20, batch_logit_bytes + (32ULL << 20)));

    auto up_vec = [&](const std::vector<float>& v) -> MetalBufferRef {
        if (v.empty()) return {};
        return mtl_weight_arena_.alloc_copy(v.data(), v.size() * sizeof(float), 256);
    };
    auto up_bytes = [&](const uint8_t* ptr, size_t byte_size) -> MetalBufferRef {
        if (!ptr || byte_size == 0) return {};
        MetalBufferRef aliased = try_alias_mmap(ptr, byte_size);
        if (aliased.valid()) return aliased;
        return mtl_weight_arena_.alloc_copy(ptr, byte_size, 256);
    };
    auto up_tv = [&](const Gemma4TensorView& tv) -> MetalBufferRef {
        if (!tv.valid()) return {};
        return up_bytes(tv.host_ptr, tv.byte_size);
    };

    // Total MoE tensor bytes (for small non-mmap synthetic models < 256 MiB we can also copy into weight arena)
    size_t total_moe_bytes = 0;
    for (int32_t l = 0; l < cfg.n_layers; ++l) {
        const Gemma4LayerWeights& lw = weights_.layers[static_cast<size_t>(l)];
        if (!lw.has_moe) continue;
        total_moe_bytes += lw.ffn_gate_up_exps.byte_size + lw.ffn_gate_exps.byte_size +
                           lw.ffn_up_exps.byte_size + lw.ffn_down_exps.byte_size;
    }
    const bool allow_moe_arena_copy = (total_moe_bytes > 0 && total_moe_bytes <= (256ULL << 20));

    mtl_output_norm_   = up_vec(weights_.output_norm);
    mtl_rope_freqs_    = up_vec(weights_.rope_freqs);
    mtl_output_weight_ = up_tv(weights_.output);
    mtl_tok_embd_      = (weights_.tok_embd.host_ptr == weights_.output.host_ptr && mtl_output_weight_.valid())
        ? mtl_output_weight_
        : up_tv(weights_.tok_embd);
    ok = mtl_output_weight_.valid() && (weights_.output_norm.empty() || mtl_output_norm_.valid());

    int32_t max_head_dim = 1, max_kv_heads = 1;
    bool any_moe_layer = false;
    bool all_moe_direct = true;
    bool all_moe_htq2 = true;
    const bool want_mtl_htq2_moe = strixe2_all_layers_ready_ &&
                                   mp_moe_combine_.valid() &&
                                   mp_moe_group_.valid() &&
                                   mp_wht64_.valid() &&
                                   mp_strixe2_htq2_gemma4_geglu_.valid() &&
                                   mp_strixe2_htq2_gemma4_down_.valid() &&
                                   (cfg.d_model % 64) == 0 && (cfg.moe_ffn % 64) == 0;
    bool all_hd_tq_ok = true;
    for (int32_t l = 0; l < cfg.n_layers; ++l) {
        const int32_t hd = weights_.layers[static_cast<size_t>(l)].head_dim;
        if (!(hd == 64 || hd == 128 || hd == 256 || hd == 512)) {
            all_hd_tq_ok = false;
            break;
        }
    }
    mtl_kv_k8v3_ = opts.use_k8v3_kv && all_hd_tq_ok &&
                   mp_k8v3_kv_encode_.valid() && mp_k8v3_kv_commit_.valid() &&
                   mp_k8v3_attn_streamk_.valid() && mp_lean_attn_merge_.valid();
    mtl_kv_tq3_ = !mtl_kv_k8v3_ && opts.use_turboquant_kv && all_hd_tq_ok &&
                  mp_tq_kv_encode_.valid() && mp_tq_kv_commit_.valid() &&
                  mp_tq_attn_streamk_.valid() && mp_lean_attn_merge_.valid();
    mtl_kv_fp16_ = !mtl_kv_k8v3_ && !mtl_kv_tq3_ && opts.use_fp16_kv;
    if (mtl_kv_tq3_ && mtl_.caps().recommended_max_working_set_size >= (16ULL << 30)) {
        std::fprintf(stderr,
                     "[gemma4-metal] note: --kv tq3 (3-bit Beta+QJL) trades coding logit precision on Q4 Gemma 4 "
                     "(meanKL16~1.3-2.6 vs FP16); pass --kv f16 (default, 840 MiB @ 32K) for lossless quality and higher speed.\n");
    }
    mtl_layer_bufs_.assign(static_cast<size_t>(cfg.n_layers), LayerMtlBufs{});
    for (int32_t l = 0; l < cfg.n_layers && ok; ++l) {
        const Gemma4LayerWeights& lw = weights_.layers[static_cast<size_t>(l)];
        LayerMtlBufs& mb = mtl_layer_bufs_[static_cast<size_t>(l)];
        max_head_dim = std::max(max_head_dim, lw.head_dim);
        max_kv_heads = std::max(max_kv_heads, lw.n_kv_heads);

        mb.attn_norm          = up_vec(lw.attn_norm);
        mb.attn_q_norm        = up_vec(lw.attn_q_norm);
        mb.attn_k_norm        = up_vec(lw.attn_k_norm);
        mb.attn_post_norm     = up_vec(lw.attn_post_norm);
        mb.ffn_norm           = up_vec(lw.ffn_norm);
        mb.ffn_post_norm_1    = up_vec(lw.ffn_post_norm_1);
        mb.ffn_pre_norm_2     = up_vec(lw.ffn_pre_norm_2);
        mb.ffn_gate_inp       = up_vec(lw.ffn_gate_inp);
        mb.ffn_gate_inp_bias  = up_vec(lw.ffn_gate_inp_bias);
        mb.ffn_gate_inp_scale = up_vec(lw.ffn_gate_inp_scale);
        mb.ffn_post_norm_2    = up_vec(lw.ffn_post_norm_2);
        mb.ffn_post_norm      = up_vec(lw.ffn_post_norm);
        mb.attn_q             = up_tv(lw.attn_q);
        mb.attn_k             = up_tv(lw.attn_k);
        mb.attn_v             = up_tv(lw.attn_v);
        mb.attn_output        = up_tv(lw.attn_output);
        mb.ffn_gate           = up_tv(lw.ffn_gate);
        mb.ffn_up             = up_tv(lw.ffn_up);
        mb.ffn_down           = up_tv(lw.ffn_down);
        ok = ok && mb.attn_q.valid() && mb.attn_output.valid();
        if (!lw.is_cross_kv_shared) ok = ok && mb.attn_k.valid();
        if (lw.has_moe && cfg.n_experts > 0 && cfg.top_k > 0) {
            any_moe_layer = true;
            mb.ffn_down_exps_scale = up_vec(lw.ffn_down_exps_scale);
            auto up_moe_tv = [&](const Gemma4TensorView& tv) -> MetalBufferRef {
                if (!tv.valid()) return {};
                MetalBufferRef aliased = try_alias_mmap(tv.host_ptr, tv.byte_size);
                if (aliased.valid()) return aliased;
                if (allow_moe_arena_copy) {
                    return mtl_weight_arena_.alloc_copy(tv.host_ptr, tv.byte_size, 256);
                }
                return {};
            };
            const bool fused_gu = lw.ffn_gate_up_exps.valid();
            const GgmlType g_type = fused_gu ? lw.ffn_gate_up_exps.type : lw.ffn_gate_exps.type;
            const GgmlType u_type = fused_gu ? lw.ffn_gate_up_exps.type : lw.ffn_up_exps.type;
            const bool pipes_ok = gpu_gemv_supported(g_type, cfg.d_model) && check_moe_pipe(g_type) &&
                                  gpu_gemv_supported(u_type, cfg.d_model) && check_moe_pipe(u_type) &&
                                  gpu_gemv_supported(lw.ffn_down_exps.type, cfg.moe_ffn) &&
                                  check_moe_pipe(lw.ffn_down_exps.type);
            const bool layer_forced_slab = (opts.moe_cpu_layers > 0 && l >= cfg.n_layers - opts.moe_cpu_layers);
            if (want_mtl_htq2_moe && !layer_forced_slab &&
                static_cast<size_t>(l) < strixe2_plans_.size() &&
                strixe2_plans_[static_cast<size_t>(l)].valid) {
                const Strixe2LayerPlan& plan = strixe2_plans_[static_cast<size_t>(l)];
                const size_t total_layer_bytes = static_cast<size_t>(cfg.n_experts) * static_cast<size_t>(plan.expert_stride);
                bool htq2_ok = (!plan.flatquant_absorbed || mp_flatquant_kronecker_.valid());
                MetalBufferRef exp_buf = htq2_ok ? mtl_.alloc_buffer(total_layer_bytes) : MetalBufferRef{};
                htq2_ok = htq2_ok && exp_buf.valid();
                if (htq2_ok) {
                    bool is_identity = true;
                    for (uint32_t i = 0; i < static_cast<uint32_t>(cfg.n_experts); ++i) {
                        if (plan.cold_expert_ids[i] != i) { is_identity = false; break; }
                    }
                    std::ifstream ifs(plan.file_path, std::ios::binary);
                    ifs.seekg(static_cast<std::streamoff>(plan.payload_offset), std::ios::beg);
                    if (is_identity) {
                        ifs.read(static_cast<char*>(exp_buf.host_ptr), static_cast<std::streamsize>(total_layer_bytes));
                        htq2_ok = static_cast<size_t>(ifs.gcount()) == total_layer_bytes;
                    } else {
                        std::vector<uint8_t> raw_buf(total_layer_bytes);
                        ifs.read(reinterpret_cast<char*>(raw_buf.data()), static_cast<std::streamsize>(total_layer_bytes));
                        htq2_ok = static_cast<size_t>(ifs.gcount()) == total_layer_bytes;
                        if (htq2_ok) {
                            uint8_t* dst = static_cast<uint8_t*>(exp_buf.host_ptr);
                            for (uint32_t i = 0; i < static_cast<uint32_t>(cfg.n_experts); ++i) {
                                const uint32_t eid = plan.cold_expert_ids[i];
                                std::memcpy(dst + static_cast<size_t>(eid) * plan.expert_stride,
                                            raw_buf.data() + static_cast<size_t>(i) * plan.expert_stride,
                                            plan.expert_stride);
                            }
                        }
                    }
                    if (htq2_ok && plan.flatquant_absorbed) {
                        const FlatQuantLayerFactors* lf = flatquant_factors_.for_layer(static_cast<uint32_t>(l));
                        if (lf && lf->valid() &&
                            static_cast<uint64_t>(lf->kron_m) * static_cast<uint64_t>(lf->kron_n) == static_cast<uint64_t>(cfg.d_model) &&
                            cfg.d_model <= 8192) {
                            mb.mtl_fq_pl        = up_vec(lf->p_l);
                            mb.mtl_fq_pr        = up_vec(lf->p_r);
                            mb.flatquant_kron_m = lf->kron_m;
                            mb.flatquant_kron_n = lf->kron_n;
                            htq2_ok = mb.mtl_fq_pl.valid() && mb.mtl_fq_pr.valid();
                        } else {
                            htq2_ok = false;
                        }
                    }
                }
                if (htq2_ok) {
                    mb.mtl_strixe2_experts        = exp_buf;
                    mb.strixe2_exp_stride         = plan.expert_stride;
                    mb.strixe2_flatquant_absorbed = plan.flatquant_absorbed;
                    mb.mtl_htq2_moe               = true;
                    mb.mtl_direct_moe             = true;
                } else {
                    if (exp_buf.valid()) mtl_.free_buffer(exp_buf);
                    ok = false;
                }
            } else {
                all_moe_htq2 = false;
                if (pipes_ok && !layer_forced_slab) {
                    if (fused_gu) {
                        mb.ffn_gate_up_exps = up_moe_tv(lw.ffn_gate_up_exps);
                    } else {
                        mb.ffn_gate_exps = up_moe_tv(lw.ffn_gate_exps);
                        mb.ffn_up_exps   = up_moe_tv(lw.ffn_up_exps);
                    }
                    mb.ffn_down_exps = up_moe_tv(lw.ffn_down_exps);
                    mb.mtl_direct_moe = mb.ffn_down_exps.valid() &&
                        (fused_gu ? mb.ffn_gate_up_exps.valid() : (mb.ffn_gate_exps.valid() && mb.ffn_up_exps.valid()));
                }
            }
            if (!mb.mtl_direct_moe) {
                all_moe_direct = false;
            }
            if (!mb.mtl_htq2_moe) {
                all_moe_htq2 = false;
            }
        }
        if (ple_.is_direct_token_mode()) {
            if (const DirectPleLayerWeights* dpl = ple_.direct_layer(l)) {
                mb.ple_inp_gate  = dpl->inp_gate.valid() ? up_bytes(dpl->inp_gate.host_ptr, dpl->inp_gate.byte_size) : MetalBufferRef{};
                mb.ple_proj      = dpl->proj.valid() ? up_bytes(dpl->proj.host_ptr, dpl->proj.byte_size) : MetalBufferRef{};
                mb.ple_post_norm = up_vec(dpl->post_norm);
            }
        }
        Gemma4LayerKvState& kv = kv_states_[static_cast<size_t>(l)];
        if (kv.owns_cache && ok) {
            const size_t ver_cap = static_cast<size_t>(std::max<int32_t>(DraftTree::kMaxNodes, kMtlMaxBatch));
            size_t k_cache_bytes = 0, v_cache_bytes = 0, k_ver_bytes = 0, v_ver_bytes = 0;
            if (mtl_kv_k8v3_) {
                const size_t blks = static_cast<size_t>(kv.head_dim) / 32u;
                const size_t k_row_bytes = static_cast<size_t>(kv.n_kv_heads) * (9u * blks) * sizeof(uint32_t);
                const size_t v_row_bytes = static_cast<size_t>(kv.n_kv_heads) * (1u + 3u * blks) * sizeof(uint32_t);
                k_cache_bytes = static_cast<size_t>(kv.kv_capacity) * k_row_bytes;
                v_cache_bytes = static_cast<size_t>(kv.kv_capacity) * v_row_bytes;
                k_ver_bytes   = ver_cap * k_row_bytes;
                v_ver_bytes   = ver_cap * v_row_bytes;
            } else if (mtl_kv_tq3_) {
                const size_t slot_bytes = (1u + 3u * (static_cast<size_t>(kv.head_dim) / 32u)) * sizeof(uint32_t);
                const size_t row_bytes  = static_cast<size_t>(kv.n_kv_heads) * slot_bytes;
                k_cache_bytes = v_cache_bytes = static_cast<size_t>(kv.kv_capacity) * row_bytes;
                k_ver_bytes   = v_ver_bytes   = ver_cap * row_bytes;
            } else {
                const size_t kv_elem_bytes = mtl_kv_fp16_ ? sizeof(uint16_t) : sizeof(float);
                const size_t cache_elems = static_cast<size_t>(kv.kv_capacity) *
                                           static_cast<size_t>(kv.n_kv_heads) *
                                           static_cast<size_t>(kv.head_dim);
                k_cache_bytes = v_cache_bytes = cache_elems * kv_elem_bytes;
                k_ver_bytes   = v_ver_bytes   = ver_cap * static_cast<size_t>(kv.n_kv_heads) * static_cast<size_t>(kv.head_dim) * kv_elem_bytes;
            }
            kv.mtl_k_cache  = mtl_scratch_arena_.alloc_zeroed(k_cache_bytes, 256);
            kv.mtl_v_cache  = mtl_scratch_arena_.alloc_zeroed(v_cache_bytes, 256);
            kv.mtl_k_verify = mtl_scratch_arena_.alloc_zeroed(k_ver_bytes, 256);
            kv.mtl_v_verify = mtl_scratch_arena_.alloc_zeroed(v_ver_bytes, 256);
            ok = ok && kv.mtl_k_cache.valid() && kv.mtl_v_cache.valid() &&
                 kv.mtl_k_verify.valid() && kv.mtl_v_verify.valid();
        }
    }
    mtl_all_moe_direct_ = any_moe_layer && all_moe_direct;
    mtl_all_moe_htq2_   = any_moe_layer && all_moe_htq2;

    if (ok) {
        const size_t d_bytes     = max_b * static_cast<size_t>(cfg.d_model) * sizeof(float);
        const size_t q_bytes     = max_b * static_cast<size_t>(cfg.n_heads) * static_cast<size_t>(max_head_dim) * sizeof(float);
        const size_t kv_bytes    = max_b * static_cast<size_t>(max_kv_heads) * static_cast<size_t>(max_head_dim) * sizeof(float);
        const size_t ffn_bytes   = max_b * static_cast<size_t>(std::max(1, cfg.ffn_dim)) * sizeof(float);
        const size_t tk_cnt      = static_cast<size_t>(std::max(1, cfg.top_k));
        const size_t moe_bytes   = max_b * tk_cnt * static_cast<size_t>(std::max(1, cfg.moe_ffn)) * sizeof(float);
        const size_t moe_d_bytes = max_b * tk_cnt * static_cast<size_t>(cfg.d_model) * sizeof(float);
        const size_t nexp_bytes  = max_b * static_cast<size_t>(std::max(1, cfg.n_experts)) * sizeof(float);
        const size_t topk_bytes  = max_b * tk_cnt * sizeof(float);
        const size_t ple_bytes   = max_b * static_cast<size_t>(std::max(1, cfg.ple_dim)) * sizeof(float);

        mtl_x_             = mtl_scratch_arena_.alloc_zeroed(d_bytes, 256);
        mtl_attn_in_       = mtl_scratch_arena_.alloc_zeroed(d_bytes, 256);
        mtl_q_             = mtl_scratch_arena_.alloc_zeroed(q_bytes, 256);
        mtl_k_             = mtl_scratch_arena_.alloc_zeroed(kv_bytes, 256);
        mtl_v_             = mtl_scratch_arena_.alloc_zeroed(kv_bytes, 256);
        mtl_attn_out_      = mtl_scratch_arena_.alloc_zeroed(q_bytes, 256);
        mtl_attn_proj_     = mtl_scratch_arena_.alloc_zeroed(d_bytes, 256);
        mtl_attn_res_      = mtl_scratch_arena_.alloc_zeroed(d_bytes, 256);
        mtl_ffn_in_        = mtl_scratch_arena_.alloc_zeroed(d_bytes, 256);
        mtl_ffn_gate_      = mtl_scratch_arena_.alloc_zeroed(ffn_bytes, 256);
        mtl_ffn_up_        = mtl_scratch_arena_.alloc_zeroed(ffn_bytes, 256);
        mtl_ffn_act_       = mtl_scratch_arena_.alloc_zeroed(ffn_bytes, 256);
        mtl_ffn_out_       = mtl_scratch_arena_.alloc_zeroed(d_bytes, 256);
        mtl_moe_in_        = mtl_scratch_arena_.alloc_zeroed(d_bytes, 256);
        mtl_router_in_     = mtl_scratch_arena_.alloc_zeroed(d_bytes, 256);
        mtl_router_logits_ = mtl_scratch_arena_.alloc_zeroed(nexp_bytes, 256);
        mtl_router_probs_  = mtl_scratch_arena_.alloc_zeroed(nexp_bytes, 256);
        mtl_topk_ids_      = mtl_scratch_arena_.alloc_zeroed(topk_bytes, 256);
        mtl_topk_wts_      = mtl_scratch_arena_.alloc_zeroed(topk_bytes, 256);
        mtl_moe_exp_counts_ = mtl_scratch_arena_.alloc_zeroed(static_cast<size_t>(std::max(1, cfg.n_experts)) * sizeof(uint32_t), 256);
        mtl_moe_exp_slots_  = mtl_scratch_arena_.alloc_zeroed(static_cast<size_t>(std::max(1, cfg.n_experts)) * max_b * sizeof(uint32_t), 256);
        mtl_moe_htq2_x_     = mtl_scratch_arena_.alloc_zeroed(d_bytes, 256);
        mtl_moe_sg_        = mtl_scratch_arena_.alloc_zeroed(moe_bytes, 256);
        mtl_moe_su_        = mtl_scratch_arena_.alloc_zeroed(moe_bytes, 256);
        mtl_moe_gu_        = mtl_scratch_arena_.alloc_zeroed(2 * moe_bytes, 256);
        mtl_moe_act_       = mtl_scratch_arena_.alloc_zeroed(moe_bytes, 256);
        mtl_moe_exp_out_   = mtl_scratch_arena_.alloc_zeroed(moe_d_bytes, 256);
        mtl_moe_out_       = mtl_scratch_arena_.alloc_zeroed(d_bytes, 256);
        mtl_moe_batch_in_  = mtl_scratch_arena_.alloc_zeroed(d_bytes, 256);
        mtl_ffn_combined_  = mtl_scratch_arena_.alloc_zeroed(d_bytes, 256);
        mtl_ple_gate_      = mtl_scratch_arena_.alloc_zeroed(ple_bytes, 256);
        mtl_ple_proj_      = mtl_scratch_arena_.alloc_zeroed(d_bytes, 256);
        mtl_out_norm_      = mtl_scratch_arena_.alloc_zeroed(d_bytes, 256);
        mtl_logits_        = mtl_scratch_arena_.alloc_zeroed(batch_logit_bytes, 256);
        mtl_node_pos_      = mtl_scratch_arena_.alloc_zeroed(static_cast<size_t>(DraftTree::kMaxNodes) * sizeof(uint32_t), 256);
        mtl_tree_mask_     = mtl_scratch_arena_.alloc_zeroed(static_cast<size_t>(DraftTree::kMaxNodes) * sizeof(uint32_t), 256);
        mtl_causal_mask_   = mtl_scratch_arena_.alloc_zeroed(static_cast<size_t>(DraftTree::kMaxNodes) * sizeof(uint32_t), 256);
        mtl_accept_nodes_  = mtl_scratch_arena_.alloc_zeroed(static_cast<size_t>(DraftTree::kMaxNodes) * sizeof(uint32_t), 256);
        const size_t lean_tasks  = static_cast<size_t>(DraftTree::kMaxNodes) * static_cast<size_t>(std::max(1, cfg.n_heads));
        const size_t lean_splits = 16u;
        mtl_lean_partial_m_   = mtl_scratch_arena_.alloc_zeroed(lean_tasks * lean_splits * sizeof(float), 256);
        mtl_lean_partial_l_   = mtl_scratch_arena_.alloc_zeroed(lean_tasks * lean_splits * sizeof(float), 256);
        mtl_lean_partial_o_   = mtl_scratch_arena_.alloc_zeroed(lean_tasks * lean_splits * static_cast<size_t>(max_head_dim) * sizeof(float), 256);
        mtl_lean_task_counts_ = mtl_scratch_arena_.alloc_zeroed(lean_tasks * sizeof(uint32_t), 256);
        if ((mtl_kv_tq3_ || mtl_kv_k8v3_) && mp_tq_q_rotate_.valid() &&
            (mtl_kv_k8v3_ ? mp_k8v3_kv_decode_half_.valid() : mp_tq_kv_decode_half_.valid()) &&
            mp_tq_o_unrotate_.valid() && mtl_.caps().supports_tensor_ops) {
            uint32_t max_kv_row = 2048u;
            for (const auto& kv : kv_states_) {
                if (kv.n_kv_heads > 0 && kv.head_dim > 0) {
                    max_kv_row = std::max(max_kv_row, static_cast<uint32_t>(kv.n_kv_heads * kv.head_dim));
                }
            }
            const size_t dec_elems = 2048ULL * static_cast<size_t>(max_kv_row);
            const size_t dec_bytes = dec_elems * sizeof(uint16_t);
            const size_t q_half_bytes = max_b * static_cast<size_t>(cfg.n_heads) * static_cast<size_t>(max_head_dim) * sizeof(uint16_t);
            const size_t ml_bytes = max_b * static_cast<size_t>(cfg.n_heads) * sizeof(float);
            mtl_tq_q_rot_ = mtl_scratch_arena_.alloc_zeroed(q_half_bytes, 256);
            mtl_tq_q_qjl_ = mtl_scratch_arena_.alloc_zeroed(q_half_bytes, 256);
            mtl_tq_k_mse_ = mtl_scratch_arena_.alloc_zeroed(dec_bytes, 256);
            mtl_tq_k_qjl_ = mtl_scratch_arena_.alloc_zeroed(dec_bytes, 256);
            mtl_tq_v_rot_ = mtl_scratch_arena_.alloc_zeroed(dec_bytes, 256);
            mtl_tq_m_     = mtl_scratch_arena_.alloc_zeroed(ml_bytes, 256);
            mtl_tq_l_     = mtl_scratch_arena_.alloc_zeroed(ml_bytes, 256);
            mtl_tq_o_     = mtl_scratch_arena_.alloc_zeroed(q_bytes, 256);
            if (mtl_tq_q_rot_.valid() && mtl_tq_q_qjl_.valid() && mtl_tq_k_mse_.valid() &&
                mtl_tq_k_qjl_.valid() && mtl_tq_v_rot_.valid() && mtl_tq_m_.valid() &&
                mtl_tq_l_.valid() && mtl_tq_o_.valid()) {
                mtl_tq_dec_elems_ = static_cast<uint32_t>(dec_elems);
            }
        }
        if (mtl_causal_mask_.valid()) {
            uint32_t* cm = static_cast<uint32_t*>(mtl_causal_mask_.host_ptr);
            for (uint32_t i = 0; i < static_cast<uint32_t>(DraftTree::kMaxNodes); ++i) {
                cm[i] = (i == 31u) ? 0xFFFFFFFFu : ((1u << (i + 1u)) - 1u);
            }
        }
        if (ple_.is_direct_token_mode() && cfg.ple_dim > 0) {
            const size_t ple_all_bytes = max_b * static_cast<size_t>(cfg.n_layers) * static_cast<size_t>(cfg.ple_dim) * sizeof(float);
            mtl_ple_staging_ = mtl_scratch_arena_.alloc_zeroed(ple_all_bytes, 256);

            // Bind per_layer_model_proj + per_layer_proj_norm + per_layer_token_embd for 100% GPU Direct PLE
            const GgufTensorInfo* proj_ti = weights_.archive.find_tensor("per_layer_model_proj.weight");
            if (proj_ti && proj_ti->host_ptr &&
                gpu_gemv_supported(proj_ti->type, cfg.d_model) && check_pipe(proj_ti->type)) {
                mtl_ple_model_proj_type_ = proj_ti->type;
                mtl_ple_model_proj_      = up_bytes(proj_ti->host_ptr, proj_ti->byte_size);
            }
            if (const GgufTensorInfo* pnorm_ti = weights_.archive.find_tensor("per_layer_proj_norm.weight")) {
                std::vector<float> pnorm_v;
                if (load_float_vec(pnorm_ti, pnorm_v, nullptr) && static_cast<int32_t>(pnorm_v.size()) == cfg.ple_dim) {
                    mtl_ple_proj_norm_ = up_vec(pnorm_v);
                }
                if (!mtl_ple_proj_norm_.valid()) {
                    // Never silently skip RMSNorm in Mode 3; fall back to CPU PLE prep
                    mtl_ple_model_proj_ = {};
                }
            }
            if (const GgufTensorInfo* tok_ti = weights_.archive.find_tensor("per_layer_token_embd.weight")) {
                auto dequant_row_supported = [](GgmlType t) noexcept -> bool {
                    switch (t) {
                        case GgmlType::F32:
                        case GgmlType::F16:
                        case GgmlType::BF16:
                        case GgmlType::Q8_0:
                        case GgmlType::Q4_0:
                        case GgmlType::Q5_1:
                        case GgmlType::Q2_K:
                        case GgmlType::Q3_K:
                        case GgmlType::Q4_K:
                        case GgmlType::Q5_K:
                        case GgmlType::Q6_K:
                            return true;
                        default:
                            return false;
                    }
                };
                if (tok_ti->host_ptr && dequant_row_supported(tok_ti->type)) {
                    mtl_ple_tok_embd_       = make_view(tok_ti);
                    mtl_ple_tok_embd_scale_ = 1.0f;
                    if (const GgufTensorInfo* sc_ti = weights_.archive.find_tensor("per_layer_token_embd.scale")) {
                        std::vector<float> sc;
                        if (load_float_vec(sc_ti, sc, nullptr) && !sc.empty()) {
                            mtl_ple_tok_embd_scale_ = sc[0];
                        }
                    }
                    mtl_ple_tok_staging_ = mtl_scratch_arena_.alloc_zeroed(ple_all_bytes, 256);
                    if (!mtl_ple_tok_staging_.valid()) {
                        mtl_ple_model_proj_ = {};
                    }
                } else {
                    // Unsupported token PLE type (e.g. GgmlType::I8 FP8 E4M3FN) -> fall back cleanly to CPU PLE
                    mtl_ple_model_proj_ = {};
                }
            }
        }
        ok = mtl_x_.valid() && mtl_q_.valid() && mtl_k_.valid() && mtl_v_.valid() && mtl_logits_.valid();
    }

    if (!ok) {
        destroy_metal_resources();
        return false;
    }
    mtl_active_ = true;
    return true;
#else
    (void)opts;
    return false;
#endif
}

#if STRIX_HAS_METAL
bool Gemma4Runner::dispatch_gemv_mtl(void* enc,
                                     void* cmd_buf,
                                     GgmlType type,
                                     const MetalBufferRef& w_buf,
                                     const MetalBufferRef& x_buf,
                                     size_t x_off,
                                     const MetalBufferRef& y_buf,
                                     size_t y_off,
                                     int32_t k,
                                     int32_t n,
                                     uint32_t flags,
                                     int32_t batch,
                                     size_t w_off) {
#if defined(__APPLE__)
    if (!mtl_active_ || !enc || !w_buf.valid() || !x_buf.valid() || !y_buf.valid() || k <= 0 || n <= 0 || batch <= 0) {
        return false;
    }
    struct MtlGemvPc { uint32_t K, N, B, flags; };
    const uint32_t uk = static_cast<uint32_t>(k);
    const uint32_t un = static_cast<uint32_t>(n);

    // Batched fast paths for Q4_0:
    //   - batch >= 96 (Metal 4 tensor ops): BM=128, BN=64, BK=32 Neural Accelerator matmul2d (4 KiB TG, 2x weight reuse)
    //   - batch >= 48 : BM=64, BN=64 Neural Accelerator / simdgroup_matrix GEMM
    //   - batch 16..47: BM=32, BN=32, BK=128 tiled simdgroup_matrix GEMM
    //   - batch 1..15 : shift-free 4-row/simdgroup GEMV with batch in tgid.z (zero register spill!)
    if (type == GgmlType::Q4_0 && (k % 32) == 0) {
        // Empirically tuned on Apple M6 Metal 4.1 (256 MiB cold DRAM sweep, cosSim=1.000000):
        //   - batch >= 384: 128x64 BK=32 (4 KiB sW, 13.58 TF/s @ B=512)
        //   - batch 48..383: 64x64 BK=64 (8 KiB sW, 14.83 TF/s @ B=192..256)
        //   - batch 20..47: 32x64 BK=64 (2.18x faster than 32x32 simdgroup_matrix)
        //   - batch 8..19 : 16x64 BK=64 (2.06x at B=8, 2.35x at B=12, 2.38x at B=16 DraftTree!)
        //   - batch 1..7  : gemv_q4_0 keeps FP32 activations (max_diff <= 1e-3 strict parity)
        // Empirically tuned on Apple M6 Metal 4.1 (650 ms DVFS-warmed 256 MiB cold DRAM sweep):
        //   - int4b_bk32 (per-32 scale restart) capped at 4.3-4.6 TF/s (3.3x slower than TG-dequant 128x64 BK=64).
        //   - batch >= 256 : 128x64 BK=64 FP32-X (15.17 TF/s @ B=256, 15.09 TF/s @ B=512, ma=0.0 vs 64x64)
        //   - batch 128..255: 128x64_h BK=64 FP16-X (un >= 2560) / 64x64_h BK=64 FP16-X
        //   - batch 48..127: 64x64_h BK=64 FP16-X (12.04 TF/s @ B=64, +23.5% vs FP32-X incl. cast)
        //   - batch 20..47 : 32x64_h BK=64 FP16-X (8.22 TF/s @ B=32, +40.7% vs FP32-X incl. cast)
        //   - batch 8..19  : 16x64_h BK=64 FP16-X (4.75 TF/s @ B=16, +50.1% vs FP32-X incl. cast)
        //   - batch 1..7   : gemv_q4_0 exact FP32 (strict <=1e-3 parity)
        const size_t need_xh_bytes = size_t(batch) * size_t(uk) * sizeof(uint16_t);
        const bool can_halfx = mp_cast_f32_to_f16_.valid() && mtl_gemm_xh_.valid() && need_xh_bytes <= mtl_gemm_xh_.size;
        auto emit_cast_xh = [&](MtlGemvPc pc) {
            mtl_.encoder_set_pipeline(enc, mp_cast_f32_to_f16_);
            mtl_.encoder_set_bytes(enc, &pc, sizeof(pc), 0, cmd_buf);
            mtl_.encoder_set_buffer(enc, &x_buf, x_off, 1);
            mtl_.encoder_set_buffer(enc, &mtl_gemm_xh_, 0, 2);
            const uint32_t total4 = (static_cast<uint32_t>(batch) * uk + 3u) / 4u;
            mtl_.encoder_dispatch_threadgroups(enc, (total4 + 255u) / 256u, 1u, 1u, 256u, 1u, 1u);
            mtl_.encoder_memory_barrier(enc);
        };
        if (can_halfx && batch >= 128 && mp_gemm_q4_0_128x64_h_.valid() && un >= 2560u) {
            MtlGemvPc pc{uk, un, static_cast<uint32_t>(batch), flags};
            emit_cast_xh(pc);
            mtl_.encoder_set_pipeline(enc, mp_gemm_q4_0_128x64_h_);
            mtl_.encoder_set_bytes(enc, &pc, sizeof(pc), 0, cmd_buf);
            mtl_.encoder_set_buffer(enc, &w_buf, w_off, 1);
            mtl_.encoder_set_buffer(enc, &mtl_gemm_xh_, 0, 2);
            mtl_.encoder_set_buffer(enc, &y_buf, y_off, 3);
            const uint32_t gx = (un + 63u) / 64u;
            const uint32_t gy = (static_cast<uint32_t>(batch) + 127u) / 128u;
            mtl_.encoder_dispatch_threadgroups(enc, gx, gy, 1u, 128u, 1u, 1u);
            return true;
        }
        if (batch >= 256 && mp_gemm_q4_0_128x64_.valid()) {
            MtlGemvPc pc{uk, un, static_cast<uint32_t>(batch), flags};
            mtl_.encoder_set_pipeline(enc, mp_gemm_q4_0_128x64_);
            mtl_.encoder_set_bytes(enc, &pc, sizeof(pc), 0, cmd_buf);
            mtl_.encoder_set_buffer(enc, &w_buf, w_off, 1);
            mtl_.encoder_set_buffer(enc, &x_buf, x_off, 2);
            mtl_.encoder_set_buffer(enc, &y_buf, y_off, 3);
            const uint32_t gx = (un + 63u) / 64u;
            const uint32_t gy = (static_cast<uint32_t>(batch) + 127u) / 128u;
            mtl_.encoder_dispatch_threadgroups(enc, gx, gy, 1u, 128u, 1u, 1u);
            return true;
        }
        if (can_halfx && batch >= 48 && mp_gemm_q4_0_64x64_h_.valid()) {
            MtlGemvPc pc{uk, un, static_cast<uint32_t>(batch), flags};
            emit_cast_xh(pc);
            mtl_.encoder_set_pipeline(enc, mp_gemm_q4_0_64x64_h_);
            mtl_.encoder_set_bytes(enc, &pc, sizeof(pc), 0, cmd_buf);
            mtl_.encoder_set_buffer(enc, &w_buf, w_off, 1);
            mtl_.encoder_set_buffer(enc, &mtl_gemm_xh_, 0, 2);
            mtl_.encoder_set_buffer(enc, &y_buf, y_off, 3);
            const uint32_t gx = (un + 63u) / 64u;
            const uint32_t gy = (static_cast<uint32_t>(batch) + 63u) / 64u;
            mtl_.encoder_dispatch_threadgroups(enc, gx, gy, 1u, 128u, 1u, 1u);
            return true;
        }
        if (can_halfx && batch >= 20 && mp_gemm_q4_0_32x64_h_.valid()) {
            MtlGemvPc pc{uk, un, static_cast<uint32_t>(batch), flags};
            emit_cast_xh(pc);
            mtl_.encoder_set_pipeline(enc, mp_gemm_q4_0_32x64_h_);
            mtl_.encoder_set_bytes(enc, &pc, sizeof(pc), 0, cmd_buf);
            mtl_.encoder_set_buffer(enc, &w_buf, w_off, 1);
            mtl_.encoder_set_buffer(enc, &mtl_gemm_xh_, 0, 2);
            mtl_.encoder_set_buffer(enc, &y_buf, y_off, 3);
            const uint32_t gx = (un + 63u) / 64u;
            const uint32_t gy = (static_cast<uint32_t>(batch) + 31u) / 32u;
            mtl_.encoder_dispatch_threadgroups(enc, gx, gy, 1u, 128u, 1u, 1u);
            return true;
        }
        if (can_halfx && batch >= 8 && mp_gemm_q4_0_16x64_h_.valid()) {
            MtlGemvPc pc{uk, un, static_cast<uint32_t>(batch), flags};
            emit_cast_xh(pc);
            mtl_.encoder_set_pipeline(enc, mp_gemm_q4_0_16x64_h_);
            mtl_.encoder_set_bytes(enc, &pc, sizeof(pc), 0, cmd_buf);
            mtl_.encoder_set_buffer(enc, &w_buf, w_off, 1);
            mtl_.encoder_set_buffer(enc, &mtl_gemm_xh_, 0, 2);
            mtl_.encoder_set_buffer(enc, &y_buf, y_off, 3);
            const uint32_t gx = (un + 63u) / 64u;
            const uint32_t gy = (static_cast<uint32_t>(batch) + 15u) / 16u;
            mtl_.encoder_dispatch_threadgroups(enc, gx, gy, 1u, 128u, 1u, 1u);
            return true;
        }
        if (batch >= 48 && mp_gemm_q4_0_64x64_.valid()) {
            MtlGemvPc pc{uk, un, static_cast<uint32_t>(batch), flags};
            mtl_.encoder_set_pipeline(enc, mp_gemm_q4_0_64x64_);
            mtl_.encoder_set_bytes(enc, &pc, sizeof(pc), 0, cmd_buf);
            mtl_.encoder_set_buffer(enc, &w_buf, w_off, 1);
            mtl_.encoder_set_buffer(enc, &x_buf, x_off, 2);
            mtl_.encoder_set_buffer(enc, &y_buf, y_off, 3);
            const uint32_t gx = (un + 63u) / 64u;
            const uint32_t gy = (static_cast<uint32_t>(batch) + 63u) / 64u;
            mtl_.encoder_dispatch_threadgroups(enc, gx, gy, 1u, 128u, 1u, 1u);
            return true;
        }
        if (batch >= 20 && mp_gemm_q4_0_32x64_.valid()) {
            MtlGemvPc pc{uk, un, static_cast<uint32_t>(batch), flags};
            mtl_.encoder_set_pipeline(enc, mp_gemm_q4_0_32x64_);
            mtl_.encoder_set_bytes(enc, &pc, sizeof(pc), 0, cmd_buf);
            mtl_.encoder_set_buffer(enc, &w_buf, w_off, 1);
            mtl_.encoder_set_buffer(enc, &x_buf, x_off, 2);
            mtl_.encoder_set_buffer(enc, &y_buf, y_off, 3);
            const uint32_t gx = (un + 63u) / 64u;
            const uint32_t gy = (static_cast<uint32_t>(batch) + 31u) / 32u;
            mtl_.encoder_dispatch_threadgroups(enc, gx, gy, 1u, 128u, 1u, 1u);
            return true;
        }
        if (batch >= 8 && mp_gemm_q4_0_16x64_.valid()) {
            MtlGemvPc pc{uk, un, static_cast<uint32_t>(batch), flags};
            mtl_.encoder_set_pipeline(enc, mp_gemm_q4_0_16x64_);
            mtl_.encoder_set_bytes(enc, &pc, sizeof(pc), 0, cmd_buf);
            mtl_.encoder_set_buffer(enc, &w_buf, w_off, 1);
            mtl_.encoder_set_buffer(enc, &x_buf, x_off, 2);
            mtl_.encoder_set_buffer(enc, &y_buf, y_off, 3);
            const uint32_t gx = (un + 63u) / 64u;
            const uint32_t gy = (static_cast<uint32_t>(batch) + 15u) / 16u;
            mtl_.encoder_dispatch_threadgroups(enc, gx, gy, 1u, 128u, 1u, 1u);
            return true;
        }
        if (batch >= 16 && mp_gemm_q4_0_.valid()) {
            MtlGemvPc pc{uk, un, static_cast<uint32_t>(batch), flags};
            mtl_.encoder_set_pipeline(enc, mp_gemm_q4_0_);
            mtl_.encoder_set_bytes(enc, &pc, sizeof(pc), 0, cmd_buf);
            mtl_.encoder_set_buffer(enc, &w_buf, w_off, 1);
            mtl_.encoder_set_buffer(enc, &x_buf, x_off, 2);
            mtl_.encoder_set_buffer(enc, &y_buf, y_off, 3);
            const uint32_t gx = (un + 31u) / 32u;
            const uint32_t gy = (static_cast<uint32_t>(batch) + 31u) / 32u;
            mtl_.encoder_dispatch_threadgroups(enc, gx, gy, 1u, 128u, 1u, 1u);
            return true;
        }
        if (mp_gemv_q4_0_.valid()) {
            MtlGemvPc pc{uk, un, static_cast<uint32_t>(batch), flags};
            mtl_.encoder_set_pipeline(enc, mp_gemv_q4_0_);
            mtl_.encoder_set_bytes(enc, &pc, sizeof(pc), 0, cmd_buf);
            mtl_.encoder_set_buffer(enc, &w_buf, w_off, 1);
            mtl_.encoder_set_buffer(enc, &x_buf, x_off, 2);
            mtl_.encoder_set_buffer(enc, &y_buf, y_off, 3);
            const uint32_t n_wg_16 = (un + 15u) / 16u;
            const uint32_t gx = std::min<uint32_t>(n_wg_16, 32768u);
            const uint32_t gy = (n_wg_16 + 32767u) / 32768u;
            mtl_.encoder_dispatch_threadgroups(enc, gx, gy, static_cast<uint32_t>(batch), 128u, 1u, 1u);
            return true;
        }
    }

    // Batched fast path for F16 on Metal 4 Hardware Neural Accelerators (0 B TG mem!)
    if (type == GgmlType::F16 && batch >= 16 && mp_gemm_f16_64x64_.valid()) {
        MtlGemvPc pc{uk, un, static_cast<uint32_t>(batch), flags};
        mtl_.encoder_set_pipeline(enc, mp_gemm_f16_64x64_);
        mtl_.encoder_set_bytes(enc, &pc, sizeof(pc), 0, cmd_buf);
        mtl_.encoder_set_buffer(enc, &w_buf, w_off, 1);
        mtl_.encoder_set_buffer(enc, &x_buf, x_off, 2);
        mtl_.encoder_set_buffer(enc, &y_buf, y_off, 3);
        const uint32_t gx = (un + 63u) / 64u;
        const uint32_t gy = (static_cast<uint32_t>(batch) + 63u) / 64u;
        mtl_.encoder_dispatch_threadgroups(enc, gx, gy, 1u, 128u, 1u, 1u);
        return true;
    }

    // Persistent last-wave-full FP16 GEMV (imparo: 96 = 8x12 cores on M6) for B=1 mid-N MTP Assistant layers
    // Empirically +7.0% on ffn_gate (1024->8192) and +7.5% on post_proj (1024->2816); larger N uses unrolled gemv_f16 (122.8 GB/s).
    if (type == GgmlType::F16 && batch == 1 && (uk % 4u) == 0u && uk <= 4096u && un >= 2048u && un <= 8192u &&
        mp_gemv_f16_persist_.valid()) {
        MtlGemvPc pc{uk, un, 1u, flags};
        mtl_.encoder_set_pipeline(enc, mp_gemv_f16_persist_);
        mtl_.encoder_set_bytes(enc, &pc, sizeof(pc), 0, cmd_buf);
        mtl_.encoder_set_buffer(enc, &w_buf, w_off, 1);
        mtl_.encoder_set_buffer(enc, &x_buf, x_off, 2);
        mtl_.encoder_set_buffer(enc, &y_buf, y_off, 3);
        const uint32_t max_tg = (un + 15u) / 16u;
        const uint32_t gx = std::min<uint32_t>(96u, max_tg);
        mtl_.encoder_dispatch_threadgroups(enc, gx, 1u, 1u, 128u, 1u, 1u);
        return true;
    }

    const uint32_t n_wg_4  = (un + 3u) / 4u;
    const uint32_t n_wg_8  = (un + 7u) / 8u;
    const uint32_t n_wg_16 = (un + 15u) / 16u;
    const bool has_xds     = (type == GgmlType::Q4_K || type == GgmlType::Q5_K ||
                              type == GgmlType::Q6_K || type == GgmlType::Q8_0);
    const bool use_2row    = (type == GgmlType::Q4_0);
    const bool use_4row    = (type == GgmlType::F16);
    const bool use_2d      = (type == GgmlType::Q5_1 || type == GgmlType::Q6_K);

    const MetalComputePipeline* pipe = nullptr;
    switch (type) {
        case GgmlType::F32:  pipe = &mp_gemv_f32_; break;
        case GgmlType::F16:  pipe = &mp_gemv_f16_; break;
        case GgmlType::BF16: pipe = &mp_gemv_bf16_; break;
        case GgmlType::Q4_0: pipe = &mp_gemv_q4_0_; break;
        case GgmlType::Q4_K: pipe = &mp_gemv_q4_k_; break;
        case GgmlType::Q5_1: pipe = &mp_gemv_q5_1_; break;
        case GgmlType::Q5_K: pipe = &mp_gemv_q5_k_; break;
        case GgmlType::Q6_K: pipe = &mp_gemv_q6_k_; break;
        case GgmlType::Q8_0: pipe = &mp_gemv_q8_0_; break;
        default: return false;
    }
    if (!pipe->valid()) return false;

    int32_t done = 0;
    while (done < batch) {
        const int32_t cur = std::min<int32_t>(8, batch - done);
        const size_t xo = x_off + static_cast<size_t>(done) * static_cast<size_t>(k) * sizeof(float);
        const size_t yo = y_off + static_cast<size_t>(done) * static_cast<size_t>(n) * sizeof(float);
        MtlGemvPc pc{uk, un, static_cast<uint32_t>(cur), flags};
        mtl_.encoder_set_pipeline(enc, *pipe);
        mtl_.encoder_set_bytes(enc, &pc, sizeof(pc), 0, cmd_buf);
        mtl_.encoder_set_buffer(enc, &w_buf, w_off, 1);
        mtl_.encoder_set_buffer(enc, &x_buf, xo, 2);
        if (has_xds) {
            mtl_.encoder_set_buffer(enc, nullptr, 0, 3);
            mtl_.encoder_set_buffer(enc, &y_buf, yo, 4);
        } else {
            mtl_.encoder_set_buffer(enc, &y_buf, yo, 3);
        }
        if (type == GgmlType::F32) {
            mtl_.encoder_dispatch_threadgroups(enc, (un + 1u) / 2u, 1u, 1u, 64u, 1u, 1u);
        } else if (use_4row) {
            const uint32_t gx = std::min<uint32_t>(n_wg_16, 32768u);
            const uint32_t gy = (n_wg_16 + 32767u) / 32768u;
            mtl_.encoder_dispatch_threadgroups(enc, gx, gy, 1u, 128u, 1u, 1u);
        } else if (use_2row) {
            const uint32_t gx = std::min<uint32_t>(n_wg_8, 32768u);
            const uint32_t gy = (n_wg_8 + 32767u) / 32768u;
            mtl_.encoder_dispatch_threadgroups(enc, gx, gy, 1u, 128u, 1u, 1u);
        } else if (use_2d) {
            const uint32_t gx = std::min<uint32_t>(n_wg_4, 32768u);
            const uint32_t gy = (n_wg_4 + 32767u) / 32768u;
            mtl_.encoder_dispatch_threadgroups(enc, gx, gy, 1u, 128u, 1u, 1u);
        } else {
            mtl_.encoder_dispatch_threadgroups(enc, n_wg_4, 1u, 1u, 128u, 1u, 1u);
        }
        done += cur;
    }
    return true;
#else
    (void)enc; (void)cmd_buf; (void)type; (void)w_buf; (void)x_buf; (void)x_off;
    (void)y_buf; (void)y_off; (void)k; (void)n; (void)flags; (void)batch; (void)w_off;
    return false;
#endif
}

void Gemma4Runner::destroy_metal_expert_pool() {
#if defined(__APPLE__)
    for (auto& slab : mtl_exp_slabs_) {
        mtl_.free_buffer(slab.buf);
    }
#endif
    mtl_exp_slabs_.clear();
    mtl_exp_slots_.clear();
    mtl_exp_free_.clear();
    mtl_exp_slot_map_.clear();
    mtl_exp_miss_tracker_.clear();
    mtl_exp_telemetry_  = {};
    mtl_exp_slot_bytes_ = 0;
    mtl_exp_clock_      = 0;
}

bool Gemma4Runner::dispatch_moe_gemv_mtl(void* enc,
                                         void* cmd_buf,
                                         GgmlType type,
                                         const MetalBufferRef& w_buf,
                                         const MetalBufferRef& x_buf,
                                         const MetalBufferRef& topk_ids_buf,
                                         const MetalBufferRef& y_buf,
                                         int32_t k,
                                         int32_t n,
                                         int32_t batch,
                                         int32_t top_k,
                                         int32_t n_experts,
                                         size_t exp_stride_bytes,
                                         bool x_per_slot) {
#if defined(__APPLE__)
    if (!mtl_active_ || !enc || !w_buf.valid() || !x_buf.valid() || !topk_ids_buf.valid() || !y_buf.valid() ||
        k <= 0 || n <= 0 || batch <= 0 || top_k <= 0 || n_experts <= 0) {
        return false;
    }
    const MetalComputePipeline* pipe = nullptr;
    size_t elem_bytes = 4;
    switch (type) {
        case GgmlType::F32:  pipe = &mp_moe_f32_;  elem_bytes = 4; break;
        case GgmlType::BF16: pipe = &mp_moe_bf16_; elem_bytes = 2; break;
        case GgmlType::Q4_0: pipe = &mp_moe_q4_0_; elem_bytes = 2; break;
        case GgmlType::Q4_K: pipe = &mp_moe_q4_k_; elem_bytes = 4; break;
        case GgmlType::Q5_1: pipe = &mp_moe_q5_1_; elem_bytes = 4; break;
        case GgmlType::Q5_K: pipe = &mp_moe_q5_k_; elem_bytes = 4; break;
        case GgmlType::Q6_K: pipe = &mp_moe_q6_k_; elem_bytes = 2; break;
        case GgmlType::Q8_0: pipe = &mp_moe_q8_0_; elem_bytes = 2; break;
        default: return false;
    }
    if (!pipe->valid()) return false;

    struct MtlMoeGemvPc {
        uint32_t K, N, batch, top_k, exp_stride_elems, x_per_slot, n_experts, max_per_exp;
    };
    MtlMoeGemvPc pc{
        static_cast<uint32_t>(k),
        static_cast<uint32_t>(n),
        static_cast<uint32_t>(batch),
        static_cast<uint32_t>(top_k),
        static_cast<uint32_t>(exp_stride_bytes / elem_bytes),
        x_per_slot ? 1u : 0u,
        static_cast<uint32_t>(n_experts),
        static_cast<uint32_t>(kMtlMaxBatch)
    };
    if (type == GgmlType::Q4_0 && batch >= 64 && (k % 32) == 0 && mp_moe_q4_0_gemm_grouped_.valid() &&
        mtl_moe_exp_counts_.valid() && mtl_moe_exp_slots_.valid()) {
        const uint32_t gx = (static_cast<uint32_t>(n) + 63u) / 64u;
        const uint32_t gy = static_cast<uint32_t>(n_experts);
        mtl_.encoder_set_pipeline(enc, mp_moe_q4_0_gemm_grouped_);
        mtl_.encoder_set_bytes(enc, &pc, sizeof(pc), 0, cmd_buf);
        mtl_.encoder_set_buffer(enc, &w_buf, 0, 1);
        mtl_.encoder_set_buffer(enc, &x_buf, 0, 2);
        mtl_.encoder_set_buffer(enc, &mtl_moe_exp_counts_, 0, 3);
        mtl_.encoder_set_buffer(enc, &mtl_moe_exp_slots_, 0, 4);
        mtl_.encoder_set_buffer(enc, &y_buf, 0, 5);
        mtl_.encoder_dispatch_threadgroups(enc, gx, gy, 1u, 128u, 1u, 1u);
        return true;
    }
    if (type == GgmlType::Q4_0 && batch >= 2 && mp_moe_q4_0_grouped_.valid() &&
        mtl_moe_exp_counts_.valid() && mtl_moe_exp_slots_.valid()) {
        const uint32_t gx = (static_cast<uint32_t>(n) + 15u) / 16u;
        const uint32_t gy = static_cast<uint32_t>(n_experts);
        mtl_.encoder_set_pipeline(enc, mp_moe_q4_0_grouped_);
        mtl_.encoder_set_bytes(enc, &pc, sizeof(pc), 0, cmd_buf);
        mtl_.encoder_set_buffer(enc, &w_buf, 0, 1);
        mtl_.encoder_set_buffer(enc, &x_buf, 0, 2);
        mtl_.encoder_set_buffer(enc, &mtl_moe_exp_counts_, 0, 3);
        mtl_.encoder_set_buffer(enc, &mtl_moe_exp_slots_, 0, 4);
        mtl_.encoder_set_buffer(enc, &y_buf, 0, 5);
        mtl_.encoder_dispatch_threadgroups(enc, gx, gy, 1u, 128u, 1u, 1u);
        return true;
    }
    const uint32_t gx = (type == GgmlType::Q4_0)
        ? ((static_cast<uint32_t>(n) + 15u) / 16u)
        : ((static_cast<uint32_t>(n) + 3u) / 4u);
    const uint32_t gy = static_cast<uint32_t>(batch) * static_cast<uint32_t>(top_k);
    mtl_.encoder_set_pipeline(enc, *pipe);
    mtl_.encoder_set_bytes(enc, &pc, sizeof(pc), 0, cmd_buf);
    mtl_.encoder_set_buffer(enc, &w_buf, 0, 1);
    mtl_.encoder_set_buffer(enc, &x_buf, 0, 2);
    mtl_.encoder_set_buffer(enc, &topk_ids_buf, 0, 3);
    mtl_.encoder_set_buffer(enc, &y_buf, 0, 4);
    mtl_.encoder_dispatch_threadgroups(enc, gx, gy, 1u, 128u, 1u, 1u);
    return true;
#else
    (void)enc; (void)cmd_buf; (void)type; (void)w_buf; (void)x_buf; (void)topk_ids_buf;
    (void)y_buf; (void)k; (void)n; (void)batch; (void)top_k; (void)n_experts;
    (void)exp_stride_bytes; (void)x_per_slot;
    return false;
#endif
}

bool Gemma4Runner::init_metal_expert_pool(const Gemma4LoadOptions& opts) {
#if defined(__APPLE__)
    destroy_metal_expert_pool();
    if (!mtl_active_) return false;
    const Gemma4Config& cfg = weights_.cfg;
    if (cfg.n_experts <= 0) return false;

    size_t max_slot_bytes = 0;
    size_t total_moe_bytes = 0;
    for (const auto& lw : weights_.layers) {
        if (!lw.has_moe) continue;
        if (lw.ffn_gate_up_exps.valid()) {
            max_slot_bytes = std::max<size_t>({max_slot_bytes, lw.gate_up_exp_stride, lw.down_exp_stride});
            total_moe_bytes += static_cast<size_t>(cfg.n_experts) * (lw.gate_up_exp_stride + lw.down_exp_stride);
        } else {
            max_slot_bytes = std::max<size_t>({max_slot_bytes, lw.gate_exp_stride, lw.up_exp_stride, lw.down_exp_stride});
            total_moe_bytes += static_cast<size_t>(cfg.n_experts) * (lw.gate_exp_stride + lw.up_exp_stride + lw.down_exp_stride);
        }
    }
    if (max_slot_bytes == 0) return false;
    const size_t aligned_slot = (max_slot_bytes + 255u) & ~size_t(255u);

    size_t budget_bytes = 0;
    if (opts.vram_expert_budget_mb > 0) {
        budget_bytes = static_cast<size_t>(opts.vram_expert_budget_mb) * (1ULL << 20);
    } else {
        const uint64_t rec = mtl_.caps().recommended_max_working_set_size;
        const uint64_t reserve = 4ULL << 30;
        const uint64_t used = mtl_weight_arena_.total_slab_bytes() + mtl_scratch_arena_.total_slab_bytes();
        if (rec > reserve + used) {
            budget_bytes = static_cast<size_t>(std::min<uint64_t>(total_moe_bytes, rec - reserve - used));
        } else {
            budget_bytes = std::min<size_t>(total_moe_bytes, 256ULL << 20);
        }
    }
    if (budget_bytes < aligned_slot) return false;

    const size_t max_slab_bytes = 512ULL << 20;
    const size_t target_slots = budget_bytes / aligned_slot;
    size_t created = 0;
    while (created < target_slots) {
        const size_t rem_slots = target_slots - created;
        const size_t slots_per_slab = std::max<size_t>(1, max_slab_bytes / aligned_slot);
        const size_t n_in_slab = std::min(rem_slots, slots_per_slab);
        const size_t slab_bytes = n_in_slab * aligned_slot;
        MetalBufferRef slab = mtl_.alloc_buffer(slab_bytes, kDarwinPageSize);
        if (!slab.valid()) break;
        MtlExpertSlab sl{};
        sl.buf  = slab;
        sl.used = slab_bytes;
        mtl_exp_slabs_.push_back(sl);
        for (size_t i = 0; i < n_in_slab; ++i) {
            MtlExpertSlot slot{};
            slot.key = UINT64_MAX;
            slot.last_used = 0;
            slot.buf.mtl_buffer  = slab.mtl_buffer;
            slot.buf.gpu_address = slab.gpu_address + i * aligned_slot;
            slot.buf.host_ptr    = static_cast<uint8_t*>(slab.host_ptr) + i * aligned_slot;
            slot.buf.size        = aligned_slot;
            slot.buf.offset      = slab.offset + i * aligned_slot;
            slot.buf.is_suballoc = true;
            const uint32_t idx = static_cast<uint32_t>(mtl_exp_slots_.size());
            mtl_exp_slots_.push_back(slot);
            mtl_exp_free_.push_back(idx);
        }
        created += n_in_slab;
    }
    mtl_exp_slot_bytes_ = aligned_slot;
    return !mtl_exp_slots_.empty();
#else
    (void)opts;
    return false;
#endif
}

double Gemma4Runner::compute_mtl_slot_eviction_score(const MtlExpertSlot& slot, uint64_t now) const noexcept {
    const double dt = (now > slot.last_used) ? static_cast<double>(now - slot.last_used) : 0.0;
    const double tau = std::max(1.0, mtl_exp_lfu_tau_);
    const double decayed = slot.freq * std::exp(-dt / tau);
    const int32_t max_l = std::max(1, weights_.cfg.n_layers - 1);
    const double depth_frac = std::clamp(static_cast<double>(slot.layer_idx) / static_cast<double>(max_l), 0.0, 1.0);
    // Fate shallow-layer retention bonus: earlier layers carry higher eviction cost.
    const double shallow_mult = 1.0 + mtl_exp_shallow_bias_ * (1.0 - depth_frac);
    return decayed * shallow_mult;
}

const MetalBufferRef* Gemma4Runner::acquire_metal_expert_slot(uint32_t layer_idx,
                                                              uint32_t slice_id,
                                                              const uint8_t* src_ptr,
                                                              size_t byte_size,
                                                              size_t* out_offset,
                                                              uint32_t* out_slot_idx,
                                                              uint64_t quant_tag) {
#if defined(__APPLE__)
    if (mtl_exp_slots_.empty() || !src_ptr || byte_size == 0 || byte_size > mtl_exp_slot_bytes_) {
        return nullptr;
    }
    const uint64_t key = (static_cast<uint64_t>(layer_idx) << 32) | slice_id;
    const uint64_t now = ++mtl_exp_clock_;
    auto it = mtl_exp_slot_map_.find(key);
    if (it != mtl_exp_slot_map_.end()) {
        MtlExpertSlot& slot = mtl_exp_slots_[it->second];
        const double dt = (now > slot.last_used) ? static_cast<double>(now - slot.last_used) : 0.0;
        slot.freq = slot.freq * std::exp(-dt / std::max(1.0, mtl_exp_lfu_tau_)) + 1.0;
        slot.last_used = now;
        ++slot.pin_count;
        ++mtl_exp_telemetry_.hits;
        if (slot.fate_prefetched) {
            slot.fate_prefetched = false;
            ++mtl_exp_telemetry_.fate_hits;
        }
        if (out_offset) *out_offset = slot.buf.offset;
        if (out_slot_idx) *out_slot_idx = it->second;
        return &slot.buf;
    }

    ++mtl_exp_telemetry_.misses;
    uint32_t idx = UINT32_MAX;
    if (!mtl_exp_free_.empty()) {
        idx = mtl_exp_free_.back();
        mtl_exp_free_.pop_back();
    } else {
        // Strata N-hit admission filter once Tier 0 pool is full (prevents one-off thrashing)
        if (mtl_exp_admission_min_hits_ > 1u) {
            auto& me = mtl_exp_miss_tracker_[key];
            const double mdt = (now > me.last_step) ? static_cast<double>(now - me.last_step) : 0.0;
            me.count = me.count * std::exp(-mdt / std::max(1.0, mtl_exp_lfu_tau_)) + 1.0;
            me.last_step = now;
            if (me.count < static_cast<double>(mtl_exp_admission_min_hits_)) {
                return nullptr;
            }
            mtl_exp_miss_tracker_.erase(key);
        }
        // Strata W-TinyLFU + LRU + Fate shallow-layer retention victim selection (skip pinned slabs!)
        double best_score = std::numeric_limits<double>::infinity();
        uint64_t best_ts  = UINT64_MAX;
        for (uint32_t i = 0; i < static_cast<uint32_t>(mtl_exp_slots_.size()); ++i) {
            const MtlExpertSlot& s = mtl_exp_slots_[i];
            if (s.pin_count > 0u) continue;
            const double sc = compute_mtl_slot_eviction_score(s, now);
            if (sc < best_score || (sc == best_score && s.last_used < best_ts)) {
                best_score = sc;
                best_ts = s.last_used;
                idx = i;
            }
        }
        if (idx == UINT32_MAX) {
            // All slabs actively pinned in the current layer; caller falls back to CPU for this expert
            return nullptr;
        }
        MtlExpertSlot& victim = mtl_exp_slots_[idx];
        if (victim.key != UINT64_MAX) {
            if (victim.quant_tag == static_cast<uint64_t>(ExpertSlabQuantTag::Strixe2Htq2) &&
                mtl_exp_telemetry_.htq2_slabs > 0ULL) {
                --mtl_exp_telemetry_.htq2_slabs;
            }
            mtl_exp_slot_map_.erase(victim.key);
            ++mtl_exp_telemetry_.evictions;
        }
    }
    MtlExpertSlot& target = mtl_exp_slots_[idx];
    target.key             = key;
    target.last_used       = now;
    target.freq            = 1.0;
    target.layer_idx       = layer_idx;
    target.pin_count       = 1u;
    target.quant_tag       = quant_tag;
    target.fate_prefetched = false;
    if (quant_tag == static_cast<uint64_t>(ExpertSlabQuantTag::Strixe2Htq2)) {
        ++mtl_exp_telemetry_.htq2_slabs;
    }
    mtl_exp_slot_map_[key] = idx;
    std::memcpy(target.buf.host_ptr, src_ptr, byte_size);
    if (out_offset) *out_offset = target.buf.offset;
    if (out_slot_idx) *out_slot_idx = idx;
    return &target.buf;
#else
    (void)layer_idx; (void)slice_id; (void)src_ptr; (void)byte_size; (void)out_offset; (void)out_slot_idx; (void)quant_tag;
    return nullptr;
#endif
}

bool Gemma4Runner::fate_prefetch_metal_expert_slot(uint32_t layer_idx,
                                                   uint32_t slice_id,
                                                   const uint8_t* src_ptr,
                                                   size_t byte_size,
                                                   uint64_t quant_tag) {
#if defined(__APPLE__)
    if (mtl_exp_slots_.empty() || !src_ptr || byte_size == 0 || byte_size > mtl_exp_slot_bytes_) {
        return false;
    }
    const uint64_t key = (static_cast<uint64_t>(layer_idx) << 32) | slice_id;
    if (mtl_exp_slot_map_.find(key) != mtl_exp_slot_map_.end()) {
        return false; // Already hot in Metal Tier 0 slab
    }
    const uint64_t now = ++mtl_exp_clock_;
    uint32_t idx = UINT32_MAX;
    if (!mtl_exp_free_.empty()) {
        idx = mtl_exp_free_.back();
        mtl_exp_free_.pop_back();
    } else {
        // Thrash-proof Fate eviction: only replace an unpinned cold victim whose decayed score < 0.75
        double best_score = 0.75;
        uint64_t best_ts  = UINT64_MAX;
        for (uint32_t i = 0; i < static_cast<uint32_t>(mtl_exp_slots_.size()); ++i) {
            const MtlExpertSlot& s = mtl_exp_slots_[i];
            if (s.pin_count > 0u) continue;
            const double sc = compute_mtl_slot_eviction_score(s, now);
            if (sc < best_score || (sc == best_score && s.last_used < best_ts)) {
                best_score = sc;
                best_ts = s.last_used;
                idx = i;
            }
        }
        if (idx == UINT32_MAX) return false;
        MtlExpertSlot& victim = mtl_exp_slots_[idx];
        if (victim.key != UINT64_MAX) {
            if (victim.quant_tag == static_cast<uint64_t>(ExpertSlabQuantTag::Strixe2Htq2) &&
                mtl_exp_telemetry_.htq2_slabs > 0ULL) {
                --mtl_exp_telemetry_.htq2_slabs;
            }
            mtl_exp_slot_map_.erase(victim.key);
            ++mtl_exp_telemetry_.evictions;
        }
    }
    MtlExpertSlot& target = mtl_exp_slots_[idx];
    target.key             = key;
    target.last_used       = now;
    target.freq            = 0.85;
    target.layer_idx       = layer_idx;
    target.pin_count       = 0u;
    target.quant_tag       = quant_tag;
    target.fate_prefetched = true;
    if (quant_tag == static_cast<uint64_t>(ExpertSlabQuantTag::Strixe2Htq2)) {
        ++mtl_exp_telemetry_.htq2_slabs;
    }
    mtl_exp_slot_map_[key] = idx;
    std::memcpy(target.buf.host_ptr, src_ptr, byte_size);
    ++mtl_exp_telemetry_.fate_prefetches;
    return true;
#else
    (void)layer_idx; (void)slice_id; (void)src_ptr; (void)byte_size; (void)quant_tag;
    return false;
#endif
}

void Gemma4Runner::release_metal_expert_pins(const std::vector<uint32_t>& slot_indices) noexcept {
#if defined(__APPLE__)
    for (uint32_t idx : slot_indices) {
        if (idx < mtl_exp_slots_.size() && mtl_exp_slots_[idx].pin_count > 0u) {
            --mtl_exp_slots_[idx].pin_count;
        }
    }
#else
    (void)slot_indices;
#endif
}
#endif

void Gemma4Runner::reset_metal_kv() {
#if STRIX_HAS_METAL && defined(__APPLE__)
    if (!mtl_active_) return;
    mtl_.wait_idle();
    for (auto& kv : kv_states_) {
        if (!kv.owns_cache) continue;
        if (kv.mtl_k_cache.valid())  std::memset(kv.mtl_k_cache.host_ptr, 0, kv.mtl_k_cache.size);
        if (kv.mtl_v_cache.valid())  std::memset(kv.mtl_v_cache.host_ptr, 0, kv.mtl_v_cache.size);
        if (kv.mtl_k_verify.valid()) std::memset(kv.mtl_k_verify.host_ptr, 0, kv.mtl_k_verify.size);
        if (kv.mtl_v_verify.valid()) std::memset(kv.mtl_v_verify.host_ptr, 0, kv.mtl_v_verify.size);
    }
    if (mtl_lean_task_counts_.valid()) {
        std::memset(mtl_lean_task_counts_.host_ptr, 0, mtl_lean_task_counts_.size);
    }
#endif
}

bool Gemma4Runner::commit_verify_path_metal(const int32_t* accept_nodes,
                                            int32_t n_accept,
                                            int32_t start_pos) {
#if STRIX_HAS_METAL && defined(__APPLE__)
    if (!mtl_active_ || !accept_nodes || n_accept <= 0) return false;
    mtl_.wait_idle();
    for (int32_t l = 0; l < weights_.cfg.n_layers; ++l) {
        Gemma4LayerKvState& kv = kv_states_[static_cast<size_t>(l)];
        if (!kv.owns_cache) continue;
        const Gemma4LayerWeights& lw = weights_.layers[static_cast<size_t>(l)];
        const size_t blks = static_cast<size_t>(kv.head_dim) / 32u;
        const size_t k_row_bytes = mtl_kv_k8v3_
            ? (static_cast<size_t>(kv.n_kv_heads) * (9u * blks) * sizeof(uint32_t))
            : (mtl_kv_tq3_
                ? (static_cast<size_t>(kv.n_kv_heads) * (1u + 3u * blks) * sizeof(uint32_t))
                : (static_cast<size_t>(kv.n_kv_heads) * static_cast<size_t>(kv.head_dim) * (mtl_kv_fp16_ ? sizeof(uint16_t) : sizeof(float))));
        const size_t v_row_bytes = mtl_kv_k8v3_
            ? (static_cast<size_t>(kv.n_kv_heads) * (1u + 3u * blks) * sizeof(uint32_t))
            : k_row_bytes;
        for (int32_t d = 0; d < n_accept; ++d) {
            const int32_t node = accept_nodes[d];
            const int32_t dst_pos  = start_pos + d;
            const int32_t dst_slot = (lw.is_swa && kv.kv_capacity > 0) ? (dst_pos % kv.kv_capacity) : dst_pos;
            std::memcpy(static_cast<uint8_t*>(kv.mtl_k_cache.host_ptr) + static_cast<size_t>(dst_slot) * k_row_bytes,
                        static_cast<const uint8_t*>(kv.mtl_k_verify.host_ptr) + static_cast<size_t>(node) * k_row_bytes,
                        k_row_bytes);
            std::memcpy(static_cast<uint8_t*>(kv.mtl_v_cache.host_ptr) + static_cast<size_t>(dst_slot) * v_row_bytes,
                        static_cast<const uint8_t*>(kv.mtl_v_verify.host_ptr) + static_cast<size_t>(node) * v_row_bytes,
                        v_row_bytes);
        }
    }
    return true;
#else
    (void)accept_nodes; (void)n_accept; (void)start_pos;
    return false;
#endif
}

bool Gemma4Runner::forward_batch_metal(const int32_t* token_ids,
                                       const float* input_embeds,
                                       int32_t batch,
                                       int32_t base_pos,
                                       bool is_tree_verify,
                                       const uint32_t* anc_masks,
                                       const int32_t* node_pos,
                                       float* out_logits,
                                       bool compute_logits,
                                       bool logits_all_tokens) {
#if STRIX_HAS_METAL && defined(__APPLE__)
    if (!mtl_active_ || !initialized_ || batch <= 0 || batch > kMtlMaxBatch) return false;
    if ((is_tree_verify || logits_all_tokens) && batch > DraftTree::kMaxNodes) return false;
    if (!token_ids && !input_embeds) return false;
    const Gemma4Config& cfg = weights_.cfg;
    const int32_t d_model   = cfg.d_model;
    const uint32_t u_d      = static_cast<uint32_t>(d_model);
    const uint32_t u_batch  = static_cast<uint32_t>(batch);
    const uint32_t u_bd     = u_batch * u_d;

    struct MtlOpsPc { uint32_t mode, sub_op, p0, p1, p2, p3, flags, _pad; float f0, f1; };
    struct MtlAttnPc { uint32_t n_heads, n_kv_heads, head_dim, base_pos, batch, sliding_window, flags; float attn_scale, softcap; uint32_t _pad; };
    struct MtlLeanAttnPc { uint32_t n_heads, n_kv_heads, head_dim, base_pos, batch, sliding_window, flags, num_ctas, kv_tile, max_splits; float attn_scale, softcap; uint32_t _pad, _pad1; };
    struct MtlTqEncodePc { uint32_t n_kv_heads, head_dim, batch, base_pos, sliding_window, flags, _pad0, _pad1; };
    struct MtlTqCommitPc { uint32_t n_kv_heads, head_dim, count, base_pos, sliding_window, flags, _pad0, _pad1; };
    struct MtlGegluPc { uint32_t dim, batch, mode, _pad; };
    struct MtlPlePc { uint32_t mode, dim, batch, flags; float eps, inv_sqrt_dmodel, layer_output_scale; uint32_t _pad; };

    float* x_host = static_cast<float*>(mtl_x_.host_ptr);
    if (input_embeds) {
        std::memcpy(x_host, input_embeds, static_cast<size_t>(u_bd) * sizeof(float));
    } else {
        const size_t emb_rb = ggml_row_bytes(weights_.tok_embd.type, static_cast<uint64_t>(d_model));
        const float emb_scale = std::sqrt(static_cast<float>(d_model));
        for (int32_t b = 0; b < batch; ++b) {
            const int32_t tid = token_ids[b];
            if (tid < 0 || tid >= cfg.vocab_size) return false;
            float* dst = x_host + static_cast<size_t>(b) * static_cast<size_t>(d_model);
            dequant_row(weights_.tok_embd.type,
                        weights_.tok_embd.host_ptr + static_cast<size_t>(tid) * emb_rb,
                        dst, d_model);
            for (int32_t i = 0; i < d_model; ++i) dst[i] *= emb_scale;
        }
    }

    const bool has_direct_ple = ple_.is_direct_token_mode() && cfg.ple_dim > 0 && mtl_ple_staging_.valid();
    const bool use_gpu_ple_prep = has_direct_ple && mtl_ple_model_proj_.valid() &&
                                  (!mtl_ple_tok_embd_.valid() || mtl_ple_tok_staging_.valid());
    if (has_direct_ple) {
        const size_t ple_stride = static_cast<size_t>(cfg.n_layers) * static_cast<size_t>(cfg.ple_dim);
        if (use_gpu_ple_prep) {
            if (mtl_ple_tok_embd_.valid()) {
                const int32_t total_ple = cfg.n_layers * cfg.ple_dim;
                const int64_t vocab     = static_cast<int64_t>(mtl_ple_tok_embd_.ne[1]);
                const size_t  row_bytes = ggml_row_bytes(mtl_ple_tok_embd_.type, static_cast<uint64_t>(total_ple));
                const float   sqrt_ple  = std::sqrt(static_cast<float>(cfg.ple_dim)) * mtl_ple_tok_embd_scale_;
                float* tok_dst = static_cast<float*>(mtl_ple_tok_staging_.host_ptr);
                for (int32_t b = 0; b < batch; ++b) {
                    const int32_t tid = token_ids ? token_ids[b] : -1;
                    float* dst_b = tok_dst + static_cast<size_t>(b) * ple_stride;
                    if (tid < 0 || static_cast<int64_t>(tid) >= vocab) {
                        std::memset(dst_b, 0, ple_stride * sizeof(float));
                    } else {
                        dequant_row(mtl_ple_tok_embd_.type,
                                    mtl_ple_tok_embd_.host_ptr + static_cast<size_t>(tid) * row_bytes,
                                    dst_b, total_ple);
                        for (int32_t i = 0; i < total_ple; ++i) dst_b[i] *= sqrt_ple;
                    }
                }
            }
        } else {
            for (int32_t b = 0; b < batch; ++b) {
                const int32_t tid = token_ids ? token_ids[b] : -1;
                const float* x0_b = x_host + static_cast<size_t>(b) * static_cast<size_t>(d_model);
                float* ple_b      = static_cast<float*>(mtl_ple_staging_.host_ptr) + static_cast<size_t>(b) * ple_stride;
                if (!ple_.compute_direct_token_inputs(tid, x0_b, ple_b, ple_tok_scratch_.data())) {
                    return false;
                }
            }
        }
    }

    if (is_tree_verify) {
        uint32_t* masks = static_cast<uint32_t*>(mtl_tree_mask_.host_ptr);
        uint32_t* npos  = static_cast<uint32_t*>(mtl_node_pos_.host_ptr);
        for (int32_t r = 0; r < batch; ++r) {
            masks[r] = anc_masks ? anc_masks[r] : 0xFFFFu;
            npos[r]  = static_cast<uint32_t>(node_pos ? node_pos[r] : (base_pos + r));
        }
    }

    void* cb  = mtl_.begin_step_command_buffer();
    void* enc = mtl_.begin_compute_encoder(cb);

    auto ops_dispatch = [&](const MtlOpsPc& pc,
                            const MetalBufferRef* a, size_t ao,
                            const MetalBufferRef* b, size_t bo,
                            const MetalBufferRef* c, size_t co,
                            const MetalBufferRef* d, size_t dof,
                            const MetalBufferRef* e, size_t eo,
                            uint32_t gx, uint32_t tx) {
        mtl_.encoder_set_pipeline(enc, mp_gemma4_ops_);
        mtl_.encoder_set_bytes(enc, &pc, sizeof(pc), 0, cb);
        mtl_.encoder_set_buffer(enc, a, ao, 1);
        mtl_.encoder_set_buffer(enc, b, bo, 2);
        mtl_.encoder_set_buffer(enc, c, co, 3);
        mtl_.encoder_set_buffer(enc, d, dof, 4);
        mtl_.encoder_set_buffer(enc, e, eo, 5);
        mtl_.encoder_dispatch_threadgroups(enc, gx, 1u, 1u, tx, 1u, 1u);
    };
    auto m_rmsnorm = [&](const MetalBufferRef& x, size_t x_off, const MetalBufferRef& w, const MetalBufferRef& y, const MetalBufferRef& s, uint32_t dim, uint32_t b_cnt, float mul = 1.0f) {
        const uint32_t fl = (w.valid() ? 1u : 0u) | (s.valid() ? 4u : 0u);
        MtlOpsPc pc{0u, 0u, dim, b_cnt, 0u, 0u, fl, 0u, cfg.rms_eps, mul};
        ops_dispatch(pc, &x, x_off, w.valid() ? &w : nullptr, 0, &y, 0, s.valid() ? &s : nullptr, 0, nullptr, 0, b_cnt, 256u);
    };
    auto m_add = [&](const MetalBufferRef& a, const MetalBufferRef& b, const MetalBufferRef& c, uint32_t n) {
        MtlOpsPc pc{3u, 0u, n, 0u, 0u, 0u, 1u, 0u, 0.0f, 0.0f};
        ops_dispatch(pc, &a, 0, &b, 0, &c, 0, nullptr, 0, nullptr, 0, (n + 255u) / 256u, 256u);
    };
    auto m_scale = [&](const MetalBufferRef& a, const MetalBufferRef& c, uint32_t n, float s) {
        MtlOpsPc pc{3u, 1u, n, 0u, 0u, 0u, 0u, 0u, s, 0.0f};
        ops_dispatch(pc, &a, 0, nullptr, 0, &c, 0, nullptr, 0, nullptr, 0, (n + 255u) / 256u, 256u);
    };
    auto m_zero = [&](const MetalBufferRef& c, uint32_t n) {
        MtlOpsPc pc{3u, 4u, n, 0u, 0u, 0u, 0u, 0u, 0.0f, 0.0f};
        ops_dispatch(pc, nullptr, 0, nullptr, 0, &c, 0, nullptr, 0, nullptr, 0, (n + 255u) / 256u, 256u);
    };

    // GPU-resident Direct PLE pre-projection + per-layer RMSNorm + token combine (zero CPU GEMM!)
    if (use_gpu_ple_prep) {
        const int32_t total_ple = cfg.n_layers * cfg.ple_dim;
        dispatch_gemv_mtl(enc, cb, mtl_ple_model_proj_type_, mtl_ple_model_proj_,
                          mtl_x_, 0, mtl_ple_staging_, 0, d_model, total_ple, 0u, batch);
        mtl_.encoder_memory_barrier(enc);
        const uint32_t prep_flags = (mtl_ple_tok_embd_.valid() ? 1u : 0u) |
                                    (mtl_ple_proj_norm_.valid() ? 2u : 0u);
        const uint32_t n_slices = u_batch * static_cast<uint32_t>(cfg.n_layers);
        MtlPlePc pcp3{3u, static_cast<uint32_t>(cfg.ple_dim), n_slices, prep_flags,
                      cfg.rms_eps, 1.0f / std::sqrt(static_cast<float>(d_model)), 1.0f, 0u};
        mtl_.encoder_set_pipeline(enc, mp_ple_direct_);
        mtl_.encoder_set_bytes(enc, &pcp3, sizeof(pcp3), 0, cb);
        mtl_.encoder_set_buffer(enc, &mtl_ple_staging_, 0, 1);
        mtl_.encoder_set_buffer(enc, mtl_ple_tok_embd_.valid() ? &mtl_ple_tok_staging_ : nullptr, 0, 2);
        mtl_.encoder_set_buffer(enc, mtl_ple_proj_norm_.valid() ? &mtl_ple_proj_norm_ : nullptr, 0, 3);
        mtl_.encoder_set_buffer(enc, nullptr, 0, 4);
        mtl_.encoder_set_buffer(enc, &mtl_ple_staging_, 0, 5);
        mtl_.encoder_dispatch_threadgroups(enc, n_slices, 1u, 1u, 256u, 1u, 1u);
        mtl_.encoder_memory_barrier(enc);
    }

    bool deferred_swa_commit = false;
    auto flush_deferred_swa = [&]() {
        if (!deferred_swa_commit) return;
        const uint32_t commit_fl = mtl_kv_fp16_ ? (16u | 32u) : 0u;
        for (int32_t sl = 0; sl < cfg.n_layers; ++sl) {
            const Gemma4LayerKvState& kv = kv_states_[static_cast<size_t>(sl)];
            const Gemma4LayerWeights& lw = weights_.layers[static_cast<size_t>(sl)];
            if (!kv.owns_cache || !lw.is_swa || cfg.sliding_window <= 0) continue;
            const uint32_t swa_cap = static_cast<uint32_t>(kv.kv_capacity);
            if (mtl_kv_k8v3_) {
                const uint32_t blks = static_cast<uint32_t>(kv.head_dim) >> 5u;
                const uint32_t total_w = u_batch * static_cast<uint32_t>(kv.n_kv_heads) * (9u * blks);
                MtlTqCommitPc pcc{static_cast<uint32_t>(kv.n_kv_heads), static_cast<uint32_t>(kv.head_dim),
                                  u_batch, static_cast<uint32_t>(base_pos), swa_cap, 0u, 0u, 0u};
                mtl_.encoder_set_pipeline(enc, mp_k8v3_kv_commit_);
                mtl_.encoder_set_bytes(enc, &pcc, sizeof(pcc), 0, cb);
                mtl_.encoder_set_buffer(enc, &kv.mtl_k_verify, 0, 1);
                mtl_.encoder_set_buffer(enc, &kv.mtl_v_verify, 0, 2);
                mtl_.encoder_set_buffer(enc, &kv.mtl_k_cache, 0, 3);
                mtl_.encoder_set_buffer(enc, &kv.mtl_v_cache, 0, 4);
                mtl_.encoder_set_buffer(enc, nullptr, 0, 5);
                mtl_.encoder_dispatch_threads(enc, total_w, 1u, 1u, 256u, 1u, 1u);
            } else if (mtl_kv_tq3_) {
                const uint32_t slot_words = 1u + 3u * (static_cast<uint32_t>(kv.head_dim) >> 5u);
                const uint32_t total_w = u_batch * static_cast<uint32_t>(kv.n_kv_heads) * slot_words;
                MtlTqCommitPc pcc{static_cast<uint32_t>(kv.n_kv_heads), static_cast<uint32_t>(kv.head_dim),
                                  u_batch, static_cast<uint32_t>(base_pos), swa_cap, 0u, 0u, 0u};
                mtl_.encoder_set_pipeline(enc, mp_tq_kv_commit_);
                mtl_.encoder_set_bytes(enc, &pcc, sizeof(pcc), 0, cb);
                mtl_.encoder_set_buffer(enc, &kv.mtl_k_verify, 0, 1);
                mtl_.encoder_set_buffer(enc, &kv.mtl_v_verify, 0, 2);
                mtl_.encoder_set_buffer(enc, &kv.mtl_k_cache, 0, 3);
                mtl_.encoder_set_buffer(enc, &kv.mtl_v_cache, 0, 4);
                mtl_.encoder_set_buffer(enc, nullptr, 0, 5);
                mtl_.encoder_dispatch_threads(enc, total_w, 1u, 1u, 256u, 1u, 1u);
            } else {
                const uint32_t total_kv_dim = static_cast<uint32_t>(kv.n_kv_heads * kv.head_dim);
                const uint32_t total = u_batch * total_kv_dim;
                MtlOpsPc pcs{2u, 0u, total_kv_dim, u_batch, swa_cap, static_cast<uint32_t>(base_pos), commit_fl, 0u, 0.0f, 0.0f};
                ops_dispatch(pcs, &kv.mtl_k_verify, 0, &kv.mtl_v_verify, 0, &kv.mtl_k_cache, 0, &kv.mtl_v_cache, 0,
                             nullptr, 0, (total + 255u) / 256u, 256u);
            }
        }
        mtl_.encoder_memory_barrier(enc);
        deferred_swa_commit = false;
    };

    // Exact KV-shared tail pruning (Gemma 4 E2B/E4B shared_kv_layers):
    // Layers l >= n_kv_own never write KV cache. During non-final prefill chunks (!compute_logits) they are
    // skipped completely; during the final prefill chunk they run on ONLY the last token row (batch = 1).
    const int32_t n_kv_own = cfg.n_layers - cfg.shared_kv_layers;
    bool can_prune_shared_tail =
        (cfg.shared_kv_layers > 0 && n_kv_own > 0 && n_kv_own < cfg.n_layers &&
         !is_tree_verify && !logits_all_tokens && batch > 1 &&
         (!mtp_.loaded || mtp_.is_assistant));
    if (can_prune_shared_tail) {
        for (int32_t sl = n_kv_own; sl < cfg.n_layers; ++sl) {
            if (!weights_.layers[static_cast<size_t>(sl)].is_cross_kv_shared) {
                can_prune_shared_tail = false;
                break;
            }
        }
    }

    int32_t  cur_batch          = batch;
    uint32_t cur_u_batch        = u_batch;
    uint32_t cur_u_bd           = u_bd;
    int32_t  cur_base_pos       = base_pos;
    bool     pruned_to_last_row = false;
    bool     skipped_shared_tail = false;

    for (int32_t l = 0; l < cfg.n_layers; ++l) {
        if (can_prune_shared_tail && l == n_kv_own) {
            flush_deferred_swa();
            if (!compute_logits) {
                skipped_shared_tail = true;
                break;
            }
            const size_t last_x_off = static_cast<size_t>(batch - 1) * static_cast<size_t>(d_model) * sizeof(float);
            {
                MtlOpsPc pc{3u, 1u, u_d, 0u, 0u, 0u, 0u, 0u, 1.0f, 0.0f};
                ops_dispatch(pc, &mtl_x_, last_x_off, nullptr, 0, &mtl_x_, 0, nullptr, 0, nullptr, 0, (u_d + 255u) / 256u, 256u);
            }
            if (has_direct_ple) {
                const uint32_t total_ple = static_cast<uint32_t>(cfg.n_layers * cfg.ple_dim);
                const size_t last_ple_off = static_cast<size_t>(batch - 1) * static_cast<size_t>(total_ple) * sizeof(float);
                MtlOpsPc pc{3u, 1u, total_ple, 0u, 0u, 0u, 0u, 0u, 1.0f, 0.0f};
                ops_dispatch(pc, &mtl_ple_staging_, last_ple_off, nullptr, 0, &mtl_ple_staging_, 0, nullptr, 0, nullptr, 0, (total_ple + 255u) / 256u, 256u);
            }
            mtl_.encoder_memory_barrier(enc);
            cur_batch          = 1;
            cur_u_batch        = 1u;
            cur_u_bd           = u_d;
            cur_base_pos       = base_pos + batch - 1;
            pruned_to_last_row = true;
        }

        const Gemma4LayerWeights& lw = weights_.layers[static_cast<size_t>(l)];
        const LayerMtlBufs& mb       = mtl_layer_bufs_[static_cast<size_t>(l)];
        const uint32_t n_heads       = static_cast<uint32_t>(cfg.n_heads);
        const uint32_t head_dim      = static_cast<uint32_t>(lw.head_dim);
        const uint32_t total_q_dim   = n_heads * head_dim;
        const float    freq_base     = lw.is_swa ? cfg.rope_freq_base_swa : cfg.rope_freq_base;
        const uint32_t rope_dim      = static_cast<uint32_t>(lw.is_swa
            ? (cfg.rope_dim_swa > 0 ? cfg.rope_dim_swa : lw.head_dim)
            : (cfg.rope_dim > 0 ? cfg.rope_dim : lw.head_dim));
        const MetalBufferRef* rf_ptr = (!lw.is_swa && mtl_rope_freqs_.valid()) ? &mtl_rope_freqs_ : nullptr;
        const bool use_swa_staging   = (!is_tree_verify && cur_batch > 1 && lw.is_swa && cfg.sliding_window > 0);
        const bool attn_use_tree     = is_tree_verify || use_swa_staging;

        m_rmsnorm(mtl_x_, 0, mb.attn_norm, mtl_attn_in_, MetalBufferRef{}, u_d, cur_u_batch);
        mtl_.encoder_memory_barrier(enc);
        dispatch_gemv_mtl(enc, cb, lw.attn_q.type, mb.attn_q, mtl_attn_in_, 0, mtl_q_, 0, d_model, static_cast<int32_t>(total_q_dim), 0u, cur_batch);
        mtl_.encoder_memory_barrier(enc);
        {
            const uint32_t fl = (mb.attn_q_norm.valid() ? 1u : 0u) | (rf_ptr ? 2u : 0u) | (is_tree_verify ? 8u : 0u);
            MtlOpsPc pc{1u, 3u, head_dim, n_heads, rope_dim, static_cast<uint32_t>(cur_base_pos), fl, 0u, cfg.rms_eps, freq_base};
            ops_dispatch(pc, &mtl_q_, 0, mb.attn_q_norm.valid() ? &mb.attn_q_norm : nullptr, 0, rf_ptr, 0,
                         nullptr, 0, is_tree_verify ? &mtl_node_pos_ : nullptr, 0, cur_u_batch * n_heads, 256u);
        }

        int32_t kv_src_layer = l;
        if (!lw.is_cross_kv_shared) {
            const uint32_t n_kv_heads   = static_cast<uint32_t>(lw.n_kv_heads);
            const uint32_t total_kv_dim = n_kv_heads * head_dim;
            const uint32_t b_kv_dim     = cur_u_batch * total_kv_dim;

            dispatch_gemv_mtl(enc, cb, lw.attn_k.type, mb.attn_k, mtl_attn_in_, 0, mtl_k_, 0, d_model, static_cast<int32_t>(total_kv_dim), 0u, cur_batch);
            if (lw.attn_v.valid()) {
                dispatch_gemv_mtl(enc, cb, lw.attn_v.type, mb.attn_v, mtl_attn_in_, 0, mtl_v_, 0, d_model, static_cast<int32_t>(total_kv_dim), 0u, cur_batch);
                mtl_.encoder_memory_barrier(enc);
            } else {
                // Intra-layer K=V: copy raw K into V on-GPU before K/V-norm (zero CPU-GPU sync)
                mtl_.encoder_memory_barrier(enc);
                m_scale(mtl_k_, mtl_v_, b_kv_dim, 1.0f);
                mtl_.encoder_memory_barrier(enc);
            }
            {
                const uint32_t flk = (mb.attn_k_norm.valid() ? 1u : 0u) | (rf_ptr ? 2u : 0u) | (is_tree_verify ? 8u : 0u);
                MtlOpsPc pck{1u, 3u, head_dim, n_kv_heads, rope_dim, static_cast<uint32_t>(cur_base_pos), flk, 0u, cfg.rms_eps, freq_base};
                ops_dispatch(pck, &mtl_k_, 0, mb.attn_k_norm.valid() ? &mb.attn_k_norm : nullptr, 0, rf_ptr, 0,
                             nullptr, 0, is_tree_verify ? &mtl_node_pos_ : nullptr, 0, cur_u_batch * n_kv_heads, 256u);
                MtlOpsPc pcv{1u, 1u, head_dim, n_kv_heads, 0u, 0u, 0u, 0u, cfg.rms_eps, 1.0f};
                ops_dispatch(pcv, &mtl_v_, 0, nullptr, 0, nullptr, 0, nullptr, 0, nullptr, 0, cur_u_batch * n_kv_heads, 256u);
            }
            mtl_.encoder_memory_barrier(enc);
            const Gemma4LayerKvState& kv = kv_states_[static_cast<size_t>(l)];
            if (mtl_kv_k8v3_ || mtl_kv_tq3_) {
                const MetalComputePipeline& enc_pipe = mtl_kv_k8v3_ ? mp_k8v3_kv_encode_ : mp_tq_kv_encode_;
                if (attn_use_tree) {
                    if (use_swa_staging) deferred_swa_commit = true;
                    MtlTqEncodePc pct{n_kv_heads, head_dim, cur_u_batch, static_cast<uint32_t>(cur_base_pos), 0u, 1u, 0u, 0u};
                    mtl_.encoder_set_pipeline(enc, enc_pipe);
                    mtl_.encoder_set_bytes(enc, &pct, sizeof(pct), 0, cb);
                    mtl_.encoder_set_buffer(enc, &mtl_k_, 0, 1);
                    mtl_.encoder_set_buffer(enc, &mtl_v_, 0, 2);
                    mtl_.encoder_set_buffer(enc, &kv.mtl_k_verify, 0, 3);
                    mtl_.encoder_set_buffer(enc, &kv.mtl_v_verify, 0, 4);
                    mtl_.encoder_dispatch_threadgroups(enc, cur_u_batch, n_kv_heads, 1u, 128u, 1u, 1u);
                } else {
                    const uint32_t swa_cap = (lw.is_swa && kv.kv_capacity > 0) ? static_cast<uint32_t>(kv.kv_capacity) : 0u;
                    MtlTqEncodePc pct{n_kv_heads, head_dim, cur_u_batch, static_cast<uint32_t>(cur_base_pos), swa_cap, 0u, 0u, 0u};
                    mtl_.encoder_set_pipeline(enc, enc_pipe);
                    mtl_.encoder_set_bytes(enc, &pct, sizeof(pct), 0, cb);
                    mtl_.encoder_set_buffer(enc, &mtl_k_, 0, 1);
                    mtl_.encoder_set_buffer(enc, &mtl_v_, 0, 2);
                    mtl_.encoder_set_buffer(enc, &kv.mtl_k_cache, 0, 3);
                    mtl_.encoder_set_buffer(enc, &kv.mtl_v_cache, 0, 4);
                    mtl_.encoder_dispatch_threadgroups(enc, cur_u_batch, n_kv_heads, 1u, 128u, 1u, 1u);
                }
            } else {
                const uint32_t kv_ops_fl = mtl_kv_fp16_ ? 16u : 0u;
                if (attn_use_tree) {
                    if (use_swa_staging) deferred_swa_commit = true;
                    MtlOpsPc pcs{2u, 0u, total_kv_dim, cur_u_batch, 0u, 0xFFFFFFFFu, kv_ops_fl, 0u, 0.0f, 0.0f};
                    ops_dispatch(pcs, &mtl_k_, 0, &mtl_v_, 0, &kv.mtl_k_verify, 0, &kv.mtl_v_verify, 0, nullptr, 0, (b_kv_dim + 255u) / 256u, 256u);
                } else {
                    const uint32_t swa_cap = (lw.is_swa && kv.kv_capacity > 0) ? static_cast<uint32_t>(kv.kv_capacity) : 0u;
                    MtlOpsPc pcs{2u, 0u, total_kv_dim, cur_u_batch, swa_cap, static_cast<uint32_t>(cur_base_pos), kv_ops_fl, 0u, 0.0f, 0.0f};
                    ops_dispatch(pcs, &mtl_k_, 0, &mtl_v_, 0, &kv.mtl_k_cache, 0, &kv.mtl_v_cache, 0, nullptr, 0, (b_kv_dim + 255u) / 256u, 256u);
                }
            }
            mtl_.encoder_memory_barrier(enc);
        } else {
            kv_src_layer = lw.shared_kv_source_layer;
            mtl_.encoder_memory_barrier(enc);
        }

        const Gemma4LayerKvState& kv_src = kv_states_[static_cast<size_t>(kv_src_layer)];
        {
            const uint32_t kv_hd = static_cast<uint32_t>(kv_src.head_dim);
            const uint32_t swa_w = (lw.is_swa && cfg.sliding_window > 0) ? static_cast<uint32_t>(cfg.sliding_window) : 0u;
            const uint32_t afl = (attn_use_tree ? 1u : 0u) |
                                 (is_tree_verify ? 4u : 0u) |
                                 (is_tree_verify ? 8u : 0u) |
                                 (mtl_kv_fp16_ ? 32u : 0u) |
                                 ((mtl_kv_tq3_ || mtl_kv_k8v3_) ? 64u : 0u);
            const uint32_t n_tasks       = cur_u_batch * n_heads;
            const uint32_t max_committed = attn_use_tree ? static_cast<uint32_t>(cur_base_pos) : (static_cast<uint32_t>(cur_base_pos) + cur_u_batch);
            const uint32_t max_span      = (swa_w > 0u) ? std::min<uint32_t>(max_committed, swa_w) : max_committed;
            constexpr uint32_t kKvTile   = 256u;
            const uint32_t tiles_per_t   = std::max<uint32_t>(1u, (max_span + kKvTile - 1u) / kKvTile);
            const bool can_streamk_split = (cur_batch <= DraftTree::kMaxNodes) && (max_span >= 512u) && (tiles_per_t >= 2u) &&
                                           mp_lean_attn_merge_.valid() && mtl_lean_partial_o_.valid();

            if (mtl_kv_k8v3_) {
                const MetalComputePipeline* k8_flash_pipe = nullptr;
                if (!is_tree_verify && cur_batch >= 8 && mtl_tq_dec_elems_ > 0u && mp_cast_f32_to_f16_.valid()) {
                    if (kv_hd == 64u && mp_k8v3_flash_attn_d64_.valid())        k8_flash_pipe = &mp_k8v3_flash_attn_d64_;
                    else if (kv_hd == 128u && mp_k8v3_flash_attn_d128_.valid()) k8_flash_pipe = &mp_k8v3_flash_attn_d128_;
                    else if (kv_hd == 256u && mp_k8v3_flash_attn_d256_.valid()) k8_flash_pipe = &mp_k8v3_flash_attn_d256_;
                    else if (kv_hd == 512u && mp_k8v3_flash_attn_d512_.valid()) k8_flash_pipe = &mp_k8v3_flash_attn_d512_;
                }
                if (k8_flash_pipe) {
                    struct MtlTqPrefillPc {
                        uint32_t n_heads, n_kv_heads, head_dim, base_pos, batch, sliding_window;
                        uint32_t chunk_start, chunk_len, flags;
                        float    attn_scale, softcap;
                        uint32_t _pad;
                    };
                    const uint32_t u_kvh = static_cast<uint32_t>(kv_src.n_kv_heads);
                    const uint32_t kv_min = (swa_w > 0u && (static_cast<uint32_t>(cur_base_pos) + 1u) > swa_w)
                        ? ((static_cast<uint32_t>(cur_base_pos) + 1u) - swa_w) : 0u;
                    const uint32_t kv_max = static_cast<uint32_t>(cur_base_pos) + cur_u_batch - 1u;
                    const uint32_t chunk_cap = std::max<uint32_t>(64u, (mtl_tq_dec_elems_ / (u_kvh * kv_hd)) & ~63u);

                    struct MtlCastPc { uint32_t K, N, M, flags; };
                    MtlCastPc pcast{kv_hd, 1u, cur_u_batch * n_heads, 0u};
                    mtl_.encoder_set_pipeline(enc, mp_cast_f32_to_f16_);
                    mtl_.encoder_set_bytes(enc, &pcast, sizeof(pcast), 0, cb);
                    mtl_.encoder_set_buffer(enc, &mtl_q_, 0, 1);
                    mtl_.encoder_set_buffer(enc, &mtl_tq_q_rot_, 0, 2);
                    const uint32_t total4 = (cur_u_batch * n_heads * kv_hd + 3u) / 4u;
                    mtl_.encoder_dispatch_threadgroups(enc, (total4 + 255u) / 256u, 1u, 1u, 256u, 1u, 1u);
                    mtl_.encoder_memory_barrier(enc);

                    for (uint32_t cs = kv_min; cs <= kv_max; cs += chunk_cap) {
                        const uint32_t clen = std::min<uint32_t>(chunk_cap, kv_max + 1u - cs);
                        const uint32_t cfl  = (attn_use_tree ? 1u : 0u) |
                                              (cs == kv_min ? 2u : 0u) |
                                              ((cs + clen) > kv_max ? 4u : 0u);
                        MtlTqPrefillPc pcc{n_heads, u_kvh, kv_hd, static_cast<uint32_t>(cur_base_pos),
                                           cur_u_batch, swa_w, cs, clen, cfl, 1.0f, cfg.attn_logit_softcapping, 0u};
                        mtl_.encoder_set_pipeline(enc, mp_k8v3_kv_decode_half_);
                        mtl_.encoder_set_bytes(enc, &pcc, sizeof(pcc), 0, cb);
                        mtl_.encoder_set_buffer(enc, &kv_src.mtl_k_cache, 0, 1);
                        mtl_.encoder_set_buffer(enc, &kv_src.mtl_v_cache, 0, 2);
                        mtl_.encoder_set_buffer(enc, attn_use_tree ? &kv_src.mtl_k_verify : nullptr, 0, 3);
                        mtl_.encoder_set_buffer(enc, attn_use_tree ? &kv_src.mtl_v_verify : nullptr, 0, 4);
                        mtl_.encoder_set_buffer(enc, &mtl_tq_k_mse_, 0, 5);
                        mtl_.encoder_set_buffer(enc, &mtl_tq_v_rot_, 0, 6);
                        mtl_.encoder_dispatch_threadgroups(enc, clen, u_kvh, 1u, 128u, 1u, 1u);
                        mtl_.encoder_memory_barrier(enc);

                        mtl_.encoder_set_pipeline(enc, *k8_flash_pipe);
                        mtl_.encoder_set_bytes(enc, &pcc, sizeof(pcc), 0, cb);
                        mtl_.encoder_set_buffer(enc, &mtl_tq_q_rot_, 0, 1);
                        mtl_.encoder_set_buffer(enc, &mtl_tq_k_mse_, 0, 2);
                        mtl_.encoder_set_buffer(enc, &mtl_tq_v_rot_, 0, 3);
                        mtl_.encoder_set_buffer(enc, &mtl_tq_m_, 0, 4);
                        mtl_.encoder_set_buffer(enc, &mtl_tq_l_, 0, 5);
                        mtl_.encoder_set_buffer(enc, &mtl_tq_o_, 0, 6);
                        mtl_.encoder_dispatch_threadgroups(enc, (cur_u_batch + 31u) / 32u, n_heads, 1u, 256u, 1u, 1u);
                        mtl_.encoder_memory_barrier(enc);
                    }

                    MtlTqPrefillPc pcu{n_heads, u_kvh, kv_hd, static_cast<uint32_t>(cur_base_pos),
                                       cur_u_batch, swa_w, 0u, 0u, 0u, 1.0f, cfg.attn_logit_softcapping, 0u};
                    mtl_.encoder_set_pipeline(enc, mp_tq_o_unrotate_);
                    mtl_.encoder_set_bytes(enc, &pcu, sizeof(pcu), 0, cb);
                    mtl_.encoder_set_buffer(enc, &mtl_tq_o_, 0, 1);
                    mtl_.encoder_set_buffer(enc, &mtl_attn_out_, 0, 2);
                    mtl_.encoder_dispatch_threadgroups(enc, cur_u_batch, n_heads, 1u, 128u, 1u, 1u);
                } else {
                    const uint32_t num_ctas = can_streamk_split
                        ? std::min<uint32_t>(n_tasks * tiles_per_t, std::min<uint32_t>(96u, n_tasks * 14u))
                        : n_tasks;
                    const bool need_merge = can_streamk_split && (num_ctas > n_tasks);
                    MtlLeanAttnPc pcl{
                        n_heads, static_cast<uint32_t>(kv_src.n_kv_heads), kv_hd,
                        static_cast<uint32_t>(cur_base_pos), cur_u_batch, swa_w, afl,
                        num_ctas, kKvTile, 16u, 1.0f, cfg.attn_logit_softcapping, 0u, 0u
                    };
                    mtl_.encoder_set_pipeline(enc, mp_k8v3_attn_streamk_);
                    mtl_.encoder_set_bytes(enc, &pcl, sizeof(pcl), 0, cb);
                    mtl_.encoder_set_buffer(enc, &mtl_q_, 0, 1);
                    mtl_.encoder_set_buffer(enc, &kv_src.mtl_k_cache, 0, 2);
                    mtl_.encoder_set_buffer(enc, &kv_src.mtl_v_cache, 0, 3);
                    mtl_.encoder_set_buffer(enc, attn_use_tree ? &kv_src.mtl_k_verify : nullptr, 0, 4);
                    mtl_.encoder_set_buffer(enc, attn_use_tree ? &kv_src.mtl_v_verify : nullptr, 0, 5);
                    mtl_.encoder_set_buffer(enc, is_tree_verify ? &mtl_tree_mask_ : nullptr, 0, 6);
                    mtl_.encoder_set_buffer(enc, is_tree_verify ? &mtl_node_pos_ : nullptr, 0, 7);
                    mtl_.encoder_set_buffer(enc, &mtl_attn_out_, 0, 8);
                    mtl_.encoder_set_buffer(enc, &mtl_lean_partial_m_, 0, 9);
                    mtl_.encoder_set_buffer(enc, &mtl_lean_partial_l_, 0, 10);
                    mtl_.encoder_set_buffer(enc, &mtl_lean_partial_o_, 0, 11);
                    mtl_.encoder_set_buffer(enc, &mtl_lean_task_counts_, 0, 12);
                    mtl_.encoder_dispatch_threadgroups(enc, num_ctas, 1u, 1u, 128u, 1u, 1u);
                    if (need_merge) {
                        mtl_.encoder_memory_barrier(enc);
                        mtl_.encoder_set_pipeline(enc, mp_lean_attn_merge_);
                        mtl_.encoder_set_bytes(enc, &pcl, sizeof(pcl), 0, cb);
                        mtl_.encoder_set_buffer(enc, &mtl_attn_out_, 0, 1);
                        mtl_.encoder_set_buffer(enc, &mtl_lean_partial_m_, 0, 2);
                        mtl_.encoder_set_buffer(enc, &mtl_lean_partial_l_, 0, 3);
                        mtl_.encoder_set_buffer(enc, &mtl_lean_partial_o_, 0, 4);
                        mtl_.encoder_set_buffer(enc, &mtl_lean_task_counts_, 0, 5);
                        mtl_.encoder_dispatch_threadgroups(enc, n_tasks, 1u, 1u, 128u, 1u, 1u);
                    }
                }
            } else if (mtl_kv_tq3_) {
                const MetalComputePipeline* tq_flash_pipe = nullptr;
                if (!is_tree_verify && cur_batch >= 8 && mtl_tq_dec_elems_ > 0u) {
                    if (kv_hd == 64u && mp_tq_flash_attn_d64_.valid())        tq_flash_pipe = &mp_tq_flash_attn_d64_;
                    else if (kv_hd == 128u && mp_tq_flash_attn_d128_.valid()) tq_flash_pipe = &mp_tq_flash_attn_d128_;
                    else if (kv_hd == 256u && mp_tq_flash_attn_d256_.valid()) tq_flash_pipe = &mp_tq_flash_attn_d256_;
                    else if (kv_hd == 512u && mp_tq_flash_attn_d512_.valid()) tq_flash_pipe = &mp_tq_flash_attn_d512_;
                }
                if (tq_flash_pipe) {
                    struct MtlTqPrefillPc {
                        uint32_t n_heads, n_kv_heads, head_dim, base_pos, batch, sliding_window;
                        uint32_t chunk_start, chunk_len, flags;
                        float    attn_scale, softcap;
                        uint32_t _pad;
                    };
                    const uint32_t u_kvh = static_cast<uint32_t>(kv_src.n_kv_heads);
                    const uint32_t kv_min = (swa_w > 0u && (static_cast<uint32_t>(cur_base_pos) + 1u) > swa_w)
                        ? ((static_cast<uint32_t>(cur_base_pos) + 1u) - swa_w) : 0u;
                    const uint32_t kv_max = static_cast<uint32_t>(cur_base_pos) + cur_u_batch - 1u;
                    const uint32_t chunk_cap = std::max<uint32_t>(64u, (mtl_tq_dec_elems_ / (u_kvh * kv_hd)) & ~63u);

                    MtlTqPrefillPc pcq{n_heads, u_kvh, kv_hd, static_cast<uint32_t>(cur_base_pos),
                                       cur_u_batch, swa_w, 0u, 0u, 0u, 1.0f, cfg.attn_logit_softcapping, 0u};
                    mtl_.encoder_set_pipeline(enc, mp_tq_q_rotate_);
                    mtl_.encoder_set_bytes(enc, &pcq, sizeof(pcq), 0, cb);
                    mtl_.encoder_set_buffer(enc, &mtl_q_, 0, 1);
                    mtl_.encoder_set_buffer(enc, &mtl_tq_q_rot_, 0, 2);
                    mtl_.encoder_set_buffer(enc, &mtl_tq_q_qjl_, 0, 3);
                    mtl_.encoder_dispatch_threadgroups(enc, cur_u_batch, n_heads, 1u, 128u, 1u, 1u);
                    mtl_.encoder_memory_barrier(enc);

                    for (uint32_t cs = kv_min; cs <= kv_max; cs += chunk_cap) {
                        const uint32_t clen = std::min<uint32_t>(chunk_cap, kv_max + 1u - cs);
                        const uint32_t cfl  = (attn_use_tree ? 1u : 0u) |
                                              (cs == kv_min ? 2u : 0u) |
                                              ((cs + clen) > kv_max ? 4u : 0u);
                        MtlTqPrefillPc pcc{n_heads, u_kvh, kv_hd, static_cast<uint32_t>(cur_base_pos),
                                           cur_u_batch, swa_w, cs, clen, cfl, 1.0f, cfg.attn_logit_softcapping, 0u};
                        mtl_.encoder_set_pipeline(enc, mp_tq_kv_decode_half_);
                        mtl_.encoder_set_bytes(enc, &pcc, sizeof(pcc), 0, cb);
                        mtl_.encoder_set_buffer(enc, &kv_src.mtl_k_cache, 0, 1);
                        mtl_.encoder_set_buffer(enc, &kv_src.mtl_v_cache, 0, 2);
                        mtl_.encoder_set_buffer(enc, attn_use_tree ? &kv_src.mtl_k_verify : nullptr, 0, 3);
                        mtl_.encoder_set_buffer(enc, attn_use_tree ? &kv_src.mtl_v_verify : nullptr, 0, 4);
                        mtl_.encoder_set_buffer(enc, &mtl_tq_k_mse_, 0, 5);
                        mtl_.encoder_set_buffer(enc, &mtl_tq_k_qjl_, 0, 6);
                        mtl_.encoder_set_buffer(enc, &mtl_tq_v_rot_, 0, 7);
                        mtl_.encoder_dispatch_threadgroups(enc, clen, u_kvh, 1u, 128u, 1u, 1u);
                        mtl_.encoder_memory_barrier(enc);

                        mtl_.encoder_set_pipeline(enc, *tq_flash_pipe);
                        mtl_.encoder_set_bytes(enc, &pcc, sizeof(pcc), 0, cb);
                        mtl_.encoder_set_buffer(enc, &mtl_tq_q_rot_, 0, 1);
                        mtl_.encoder_set_buffer(enc, &mtl_tq_q_qjl_, 0, 2);
                        mtl_.encoder_set_buffer(enc, &mtl_tq_k_mse_, 0, 3);
                        mtl_.encoder_set_buffer(enc, &mtl_tq_k_qjl_, 0, 4);
                        mtl_.encoder_set_buffer(enc, &mtl_tq_v_rot_, 0, 5);
                        mtl_.encoder_set_buffer(enc, &mtl_tq_m_, 0, 6);
                        mtl_.encoder_set_buffer(enc, &mtl_tq_l_, 0, 7);
                        mtl_.encoder_set_buffer(enc, &mtl_tq_o_, 0, 8);
                        mtl_.encoder_dispatch_threadgroups(enc, (cur_u_batch + 31u) / 32u, n_heads, 1u, 256u, 1u, 1u);
                        mtl_.encoder_memory_barrier(enc);
                    }

                    mtl_.encoder_set_pipeline(enc, mp_tq_o_unrotate_);
                    mtl_.encoder_set_bytes(enc, &pcq, sizeof(pcq), 0, cb);
                    mtl_.encoder_set_buffer(enc, &mtl_tq_o_, 0, 1);
                    mtl_.encoder_set_buffer(enc, &mtl_attn_out_, 0, 2);
                    mtl_.encoder_dispatch_threadgroups(enc, cur_u_batch, n_heads, 1u, 128u, 1u, 1u);
                } else {
                const uint32_t num_ctas = can_streamk_split
                    ? std::min<uint32_t>(n_tasks * tiles_per_t, std::min<uint32_t>(96u, n_tasks * 14u))
                    : n_tasks;
                const bool need_merge = can_streamk_split && (num_ctas > n_tasks);
                MtlLeanAttnPc pcl{
                    n_heads, static_cast<uint32_t>(kv_src.n_kv_heads), kv_hd,
                    static_cast<uint32_t>(cur_base_pos), cur_u_batch, swa_w, afl,
                    num_ctas, kKvTile, 16u, 1.0f, cfg.attn_logit_softcapping, 0u, 0u
                };
                mtl_.encoder_set_pipeline(enc, mp_tq_attn_streamk_);
                mtl_.encoder_set_bytes(enc, &pcl, sizeof(pcl), 0, cb);
                mtl_.encoder_set_buffer(enc, &mtl_q_, 0, 1);
                mtl_.encoder_set_buffer(enc, &kv_src.mtl_k_cache, 0, 2);
                mtl_.encoder_set_buffer(enc, &kv_src.mtl_v_cache, 0, 3);
                mtl_.encoder_set_buffer(enc, attn_use_tree ? &kv_src.mtl_k_verify : nullptr, 0, 4);
                mtl_.encoder_set_buffer(enc, attn_use_tree ? &kv_src.mtl_v_verify : nullptr, 0, 5);
                mtl_.encoder_set_buffer(enc, is_tree_verify ? &mtl_tree_mask_ : nullptr, 0, 6);
                mtl_.encoder_set_buffer(enc, is_tree_verify ? &mtl_node_pos_ : nullptr, 0, 7);
                mtl_.encoder_set_buffer(enc, &mtl_attn_out_, 0, 8);
                mtl_.encoder_set_buffer(enc, &mtl_lean_partial_m_, 0, 9);
                mtl_.encoder_set_buffer(enc, &mtl_lean_partial_l_, 0, 10);
                mtl_.encoder_set_buffer(enc, &mtl_lean_partial_o_, 0, 11);
                mtl_.encoder_set_buffer(enc, &mtl_lean_task_counts_, 0, 12);
                mtl_.encoder_dispatch_threadgroups(enc, num_ctas, 1u, 1u, 128u, 1u, 1u);
                if (need_merge) {
                    mtl_.encoder_memory_barrier(enc);
                    mtl_.encoder_set_pipeline(enc, mp_lean_attn_merge_);
                    mtl_.encoder_set_bytes(enc, &pcl, sizeof(pcl), 0, cb);
                    mtl_.encoder_set_buffer(enc, &mtl_attn_out_, 0, 1);
                    mtl_.encoder_set_buffer(enc, &mtl_lean_partial_m_, 0, 2);
                    mtl_.encoder_set_buffer(enc, &mtl_lean_partial_l_, 0, 3);
                    mtl_.encoder_set_buffer(enc, &mtl_lean_partial_o_, 0, 4);
                    mtl_.encoder_set_buffer(enc, &mtl_lean_task_counts_, 0, 5);
                    mtl_.encoder_dispatch_threadgroups(enc, n_tasks, 1u, 1u, 128u, 1u, 1u);
                }
                }
            } else {
                MtlAttnPc pca{
                    n_heads, static_cast<uint32_t>(kv_src.n_kv_heads), kv_hd,
                    static_cast<uint32_t>(cur_base_pos), cur_u_batch, swa_w,
                    afl, 1.0f, cfg.attn_logit_softcapping, 0u
                };
                const MetalComputePipeline* flash_tensor_pipe = nullptr;
                uint32_t flash_q_tile = 16u;
                if (!is_tree_verify && cur_batch >= 8 && mtl_kv_fp16_) {
                    if (kv_hd == 64u && mp_gemma4_flash_attn_d64_.valid()) {
                        flash_tensor_pipe = &mp_gemma4_flash_attn_d64_;
                        flash_q_tile = 32u;
                    } else if (kv_hd == 128u && mp_gemma4_flash_attn_d128_.valid()) {
                        flash_tensor_pipe = &mp_gemma4_flash_attn_d128_;
                        flash_q_tile = 32u;
                    } else if (kv_hd == 256u && mp_gemma4_flash_attn_d256_.valid()) {
                        flash_tensor_pipe = &mp_gemma4_flash_attn_d256_;
                        flash_q_tile = 32u;
                    } else if (kv_hd == 512u && mp_gemma4_flash_attn_d512_.valid()) {
                        flash_tensor_pipe = &mp_gemma4_flash_attn_d512_;
                        flash_q_tile = 16u;
                    }
                }
                const bool use_flash_prefill =
                    (flash_tensor_pipe != nullptr) ||
                    (!is_tree_verify && cur_batch >= 8 && mp_gemma4_flash_attn_.valid() &&
                     (kv_hd == 64u || kv_hd == 128u || kv_hd == 256u || kv_hd == 512u));
                const bool use_lean_streamk =
                    !use_flash_prefill && can_streamk_split && mp_lean_attn_streamk_.valid() &&
                    (n_tasks * tiles_per_t > n_tasks);
                if (use_lean_streamk) {
                    const uint32_t num_ctas = std::min<uint32_t>(n_tasks * tiles_per_t, std::min<uint32_t>(96u, n_tasks * 14u));
                    MtlLeanAttnPc pcl{
                        n_heads, static_cast<uint32_t>(kv_src.n_kv_heads), kv_hd,
                        static_cast<uint32_t>(cur_base_pos), cur_u_batch, swa_w, afl,
                        num_ctas, kKvTile, 16u, 1.0f, cfg.attn_logit_softcapping, 0u, 0u
                    };
                    mtl_.encoder_set_pipeline(enc, mp_lean_attn_streamk_);
                    mtl_.encoder_set_bytes(enc, &pcl, sizeof(pcl), 0, cb);
                    mtl_.encoder_set_buffer(enc, &mtl_q_, 0, 1);
                    mtl_.encoder_set_buffer(enc, &kv_src.mtl_k_cache, 0, 2);
                    mtl_.encoder_set_buffer(enc, &kv_src.mtl_v_cache, 0, 3);
                    mtl_.encoder_set_buffer(enc, attn_use_tree ? &kv_src.mtl_k_verify : nullptr, 0, 4);
                    mtl_.encoder_set_buffer(enc, attn_use_tree ? &kv_src.mtl_v_verify : nullptr, 0, 5);
                    mtl_.encoder_set_buffer(enc, is_tree_verify ? &mtl_tree_mask_ : nullptr, 0, 6);
                    mtl_.encoder_set_buffer(enc, is_tree_verify ? &mtl_node_pos_ : nullptr, 0, 7);
                    mtl_.encoder_set_buffer(enc, &mtl_attn_out_, 0, 8);
                    mtl_.encoder_set_buffer(enc, &mtl_lean_partial_m_, 0, 9);
                    mtl_.encoder_set_buffer(enc, &mtl_lean_partial_l_, 0, 10);
                    mtl_.encoder_set_buffer(enc, &mtl_lean_partial_o_, 0, 11);
                    mtl_.encoder_set_buffer(enc, &mtl_lean_task_counts_, 0, 12);
                    mtl_.encoder_dispatch_threadgroups(enc, num_ctas, 1u, 1u, 128u, 1u, 1u);
                    if (num_ctas > n_tasks) {
                        mtl_.encoder_memory_barrier(enc);
                        mtl_.encoder_set_pipeline(enc, mp_lean_attn_merge_);
                        mtl_.encoder_set_bytes(enc, &pcl, sizeof(pcl), 0, cb);
                        mtl_.encoder_set_buffer(enc, &mtl_attn_out_, 0, 1);
                        mtl_.encoder_set_buffer(enc, &mtl_lean_partial_m_, 0, 2);
                        mtl_.encoder_set_buffer(enc, &mtl_lean_partial_l_, 0, 3);
                        mtl_.encoder_set_buffer(enc, &mtl_lean_partial_o_, 0, 4);
                        mtl_.encoder_set_buffer(enc, &mtl_lean_task_counts_, 0, 5);
                        mtl_.encoder_dispatch_threadgroups(enc, n_tasks, 1u, 1u, 128u, 1u, 1u);
                    }
                } else {
                    const MetalComputePipeline& attn_pipe =
                        flash_tensor_pipe ? *flash_tensor_pipe
                                          : (use_flash_prefill ? mp_gemma4_flash_attn_ : mp_gemma4_attn_);
                    mtl_.encoder_set_pipeline(enc, attn_pipe);
                    mtl_.encoder_set_bytes(enc, &pca, sizeof(pca), 0, cb);
                    mtl_.encoder_set_buffer(enc, &mtl_q_, 0, 1);
                    mtl_.encoder_set_buffer(enc, &kv_src.mtl_k_cache, 0, 2);
                    mtl_.encoder_set_buffer(enc, &kv_src.mtl_v_cache, 0, 3);
                    mtl_.encoder_set_buffer(enc, attn_use_tree ? &kv_src.mtl_k_verify : nullptr, 0, 4);
                    mtl_.encoder_set_buffer(enc, attn_use_tree ? &kv_src.mtl_v_verify : nullptr, 0, 5);
                    mtl_.encoder_set_buffer(enc, is_tree_verify ? &mtl_tree_mask_ : nullptr, 0, 6);
                    mtl_.encoder_set_buffer(enc, is_tree_verify ? &mtl_node_pos_ : nullptr, 0, 7);
                    mtl_.encoder_set_buffer(enc, &mtl_attn_out_, 0, 8);
                    if (use_flash_prefill) {
                        mtl_.encoder_dispatch_threadgroups(enc, (cur_u_batch + flash_q_tile - 1u) / flash_q_tile, n_heads, 1u, 256u, 1u, 1u);
                    } else {
                        mtl_.encoder_dispatch_threadgroups(enc, cur_u_batch * n_heads, 1u, 1u, 128u, 1u, 1u);
                    }
                }
            }
        }
        mtl_.encoder_memory_barrier(enc);

        dispatch_gemv_mtl(enc, cb, lw.attn_output.type, mb.attn_output, mtl_attn_out_, 0, mtl_attn_proj_, 0,
                          static_cast<int32_t>(total_q_dim), d_model, 0u, cur_batch);
        mtl_.encoder_memory_barrier(enc);
        if (mb.attn_post_norm.valid()) {
            m_rmsnorm(mtl_attn_proj_, 0, mb.attn_post_norm, mtl_attn_proj_, MetalBufferRef{}, u_d, cur_u_batch);
            mtl_.encoder_memory_barrier(enc);
        }
        m_add(mtl_x_, mtl_attn_proj_, mtl_attn_res_, cur_u_bd);
        mtl_.encoder_memory_barrier(enc);

        if (lw.ffn_gate.valid() && lw.ffn_up.valid() && lw.ffn_down.valid() && lw.ffn_dim > 0) {
            const uint32_t u_ffn = static_cast<uint32_t>(lw.ffn_dim);
            m_rmsnorm(mtl_attn_res_, 0, mb.ffn_norm, mtl_ffn_in_, MetalBufferRef{}, u_d, cur_u_batch);
            mtl_.encoder_memory_barrier(enc);
            dispatch_gemv_mtl(enc, cb, lw.ffn_gate.type, mb.ffn_gate, mtl_ffn_in_, 0, mtl_ffn_gate_, 0, d_model, lw.ffn_dim, 0u, cur_batch);
            dispatch_gemv_mtl(enc, cb, lw.ffn_up.type,   mb.ffn_up,   mtl_ffn_in_, 0, mtl_ffn_up_,   0, d_model, lw.ffn_dim, 0u, cur_batch);
            mtl_.encoder_memory_barrier(enc);
            MtlGegluPc pcg{u_ffn, cur_u_batch, 0u, 0u};
            mtl_.encoder_set_pipeline(enc, mp_geglu_);
            mtl_.encoder_set_bytes(enc, &pcg, sizeof(pcg), 0, cb);
            mtl_.encoder_set_buffer(enc, &mtl_ffn_gate_, 0, 1);
            mtl_.encoder_set_buffer(enc, &mtl_ffn_up_, 0, 2);
            mtl_.encoder_set_buffer(enc, &mtl_ffn_act_, 0, 3);
            mtl_.encoder_dispatch_threads(enc, cur_u_batch * u_ffn, 1u, 1u, 256u, 1u, 1u);
            mtl_.encoder_memory_barrier(enc);
            dispatch_gemv_mtl(enc, cb, lw.ffn_down.type, mb.ffn_down, mtl_ffn_act_, 0, mtl_ffn_out_, 0, lw.ffn_dim, d_model, 0u, cur_batch);
            mtl_.encoder_memory_barrier(enc);
            if (mb.ffn_post_norm_1.valid()) {
                m_rmsnorm(mtl_ffn_out_, 0, mb.ffn_post_norm_1, mtl_ffn_out_, MetalBufferRef{}, u_d, cur_u_batch);
                mtl_.encoder_memory_barrier(enc);
            }
        } else {
            m_zero(mtl_ffn_out_, cur_u_bd);
            mtl_.encoder_memory_barrier(enc);
        }

        if (lw.has_moe && cfg.n_experts > 0 && cfg.top_k > 0) {
            const MetalBufferRef& pre2 = mb.ffn_pre_norm_2.valid() ? mb.ffn_pre_norm_2 : mb.ffn_norm;
            const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(d_model));
            m_rmsnorm(mtl_attn_res_, 0, pre2, mtl_moe_in_, MetalBufferRef{}, u_d, cur_u_batch, 1.0f);
            m_rmsnorm(mtl_attn_res_, 0, MetalBufferRef{}, mtl_router_in_, mb.ffn_gate_inp_scale, u_d, cur_u_batch, inv_sqrt_d);
            mtl_.encoder_memory_barrier(enc);
            dispatch_gemv_mtl(enc, cb, GgmlType::F32, mb.ffn_gate_inp, mtl_router_in_, 0, mtl_router_logits_, 0,
                              d_model, cfg.n_experts, 0u, cur_batch);
            mtl_.encoder_memory_barrier(enc);
            {
                uint32_t flr = mb.ffn_gate_inp_bias.valid() ? 1u : 0u;
                const bool use_modes = (opts_.modes_top_p > 0.0f && opts_.modes_top_p < 1.0f);
                if (use_modes) flr |= 16u;
                MtlOpsPc pcr{4u, 0u, static_cast<uint32_t>(cfg.n_experts), static_cast<uint32_t>(cfg.top_k),
                             cur_u_batch, 0u, flr, 0u, use_modes ? opts_.modes_top_p : 0.0f, 0.0f};
                ops_dispatch(pcr, &mtl_router_logits_, 0, mb.ffn_gate_inp_bias.valid() ? &mb.ffn_gate_inp_bias : nullptr, 0,
                             &mtl_topk_ids_, 0, &mtl_topk_wts_, 0, &mtl_router_probs_, 0, cur_u_batch, 256u);
            }
            if (mb.mtl_direct_moe) {
                // Fully GPU-resident indirect parallel MoE dispatch (zero CPU-GPU syncs across all layers!)
                mtl_.encoder_memory_barrier(enc);
                const uint32_t u_k      = static_cast<uint32_t>(cfg.top_k);
                const uint32_t u_n_exp  = static_cast<uint32_t>(cfg.n_experts);
                const uint32_t u_slots  = cur_u_batch * u_k;
                const uint32_t u_mffn   = static_cast<uint32_t>(cfg.moe_ffn);
                // Strictly gate MoE-Spec (arXiv:2602.16052) to speculative tree verify passes (never prune prompt prefill!)
                const uint32_t spec_bud = (is_tree_verify && cur_batch >= 2 && opts_.moe_spec_budget > 0)
                    ? static_cast<uint32_t>(opts_.moe_spec_budget) : 0u;

                struct MtlMoeGroupPc {
                    uint32_t K, N, batch, top_k, exp_stride_elems, x_per_slot, n_experts, max_per_exp;
                };
                auto dispatch_group_mtl = [&]() {
                    if (spec_bud > 0u && spec_bud < u_n_exp && mp_moe_group_budgeted_.valid()) {
                        MtlMoeGroupPc pcgrp{
                            0u, 0u, cur_u_batch, u_k, 0u, spec_bud, u_n_exp,
                            static_cast<uint32_t>(kMtlMaxBatch)
                        };
                        mtl_.encoder_set_pipeline(enc, mp_moe_group_budgeted_);
                        mtl_.encoder_set_bytes(enc, &pcgrp, sizeof(pcgrp), 0, cb);
                        mtl_.encoder_set_buffer(enc, &mtl_topk_ids_, 0, 1);
                        mtl_.encoder_set_buffer(enc, &mtl_topk_wts_, 0, 2);
                        mtl_.encoder_set_buffer(enc, &mtl_moe_exp_counts_, 0, 3);
                        mtl_.encoder_set_buffer(enc, &mtl_moe_exp_slots_, 0, 4);
                        mtl_.encoder_dispatch_threadgroups(enc, 1u, 1u, 1u, 256u, 1u, 1u);
                    } else {
                        MtlMoeGroupPc pcgrp{
                            0u, 0u, cur_u_batch, u_k, 0u, 0u, u_n_exp,
                            static_cast<uint32_t>(kMtlMaxBatch)
                        };
                        mtl_.encoder_set_pipeline(enc, mp_moe_group_);
                        mtl_.encoder_set_bytes(enc, &pcgrp, sizeof(pcgrp), 0, cb);
                        mtl_.encoder_set_buffer(enc, &mtl_topk_ids_, 0, 1);
                        mtl_.encoder_set_buffer(enc, &mtl_moe_exp_counts_, 0, 2);
                        mtl_.encoder_set_buffer(enc, &mtl_moe_exp_slots_, 0, 3);
                        mtl_.encoder_dispatch_threads(enc, u_n_exp, 1u, 1u, 128u, 1u, 1u);
                    }
                    mtl_.encoder_memory_barrier(enc);
                };

                if (mb.mtl_htq2_moe && mtl_moe_htq2_x_.valid() &&
                    mtl_moe_exp_counts_.valid() && mtl_moe_exp_slots_.valid() &&
                    mp_wht64_.valid() && mp_strixe2_htq2_gemma4_geglu_.valid() && mp_strixe2_htq2_gemma4_down_.valid()) {
                    // Direct-GPU FlatQuant Kronecker + Orthonormal WHT-64 + STRIXE2 SoA HTQ2 (2.25 bpw) Grouped MoE
                    // At B==1 use direct-slot dispatch (gy = top_k = 8 instead of 128, skipping group pass!).
                    const bool htq2_direct_slot = (cur_batch == 1);
                    if (!htq2_direct_slot) {
                        dispatch_group_mtl();
                    }
                    struct MtlFlatQuantPc { uint32_t batch, kron_m, kron_n, mode; };
                    struct MtlWht64Pc     { uint32_t dim, batch, _p0, _p1; };
                    struct MtlHtq2G4Pc    {
                        uint64_t expert_stride;
                        uint32_t K, N, batch, top_k, n_experts, max_per_exp, flags, _pad;
                    };
                    if (mb.strixe2_flatquant_absorbed && mb.mtl_fq_pl.valid() && mb.mtl_fq_pr.valid()) {
                        MtlFlatQuantPc pcfq{cur_u_batch, mb.flatquant_kron_m, mb.flatquant_kron_n, 0u};
                        mtl_.encoder_set_pipeline(enc, mp_flatquant_kronecker_);
                        mtl_.encoder_set_bytes(enc, &pcfq, sizeof(pcfq), 0, cb);
                        mtl_.encoder_set_buffer(enc, &mtl_moe_in_, 0, 1);
                        mtl_.encoder_set_buffer(enc, &mb.mtl_fq_pl, 0, 2);
                        mtl_.encoder_set_buffer(enc, &mb.mtl_fq_pr, 0, 3);
                        mtl_.encoder_set_buffer(enc, &mtl_moe_htq2_x_, 0, 4);
                        mtl_.encoder_dispatch_threadgroups(enc, cur_u_batch, 1u, 1u, 128u, 1u, 1u);
                        mtl_.encoder_memory_barrier(enc);

                        MtlWht64Pc pcw1{u_d, cur_u_batch, 0u, 0u};
                        mtl_.encoder_set_pipeline(enc, mp_wht64_);
                        mtl_.encoder_set_bytes(enc, &pcw1, sizeof(pcw1), 0, cb);
                        mtl_.encoder_set_buffer(enc, &mtl_moe_htq2_x_, 0, 1);
                        mtl_.encoder_set_buffer(enc, &mtl_moe_htq2_x_, 0, 2);
                        mtl_.encoder_dispatch_threadgroups(enc, u_d / 64u, cur_u_batch, 1u, 32u, 1u, 1u);
                    } else {
                        MtlWht64Pc pcw1{u_d, cur_u_batch, 0u, 0u};
                        mtl_.encoder_set_pipeline(enc, mp_wht64_);
                        mtl_.encoder_set_bytes(enc, &pcw1, sizeof(pcw1), 0, cb);
                        mtl_.encoder_set_buffer(enc, &mtl_moe_in_, 0, 1);
                        mtl_.encoder_set_buffer(enc, &mtl_moe_htq2_x_, 0, 2);
                        mtl_.encoder_dispatch_threadgroups(enc, u_d / 64u, cur_u_batch, 1u, 32u, 1u, 1u);
                    }
                    mtl_.encoder_memory_barrier(enc);

                    const uint32_t htq2_flags = htq2_direct_slot ? 2u : 0u;
                    const uint32_t htq2_gy    = htq2_direct_slot ? u_slots : u_n_exp;
                    const MetalBufferRef& htq2_b3 = htq2_direct_slot ? mtl_topk_ids_ : mtl_moe_exp_counts_;

                    MtlHtq2G4Pc pcgu{
                        mb.strixe2_exp_stride, u_d, u_mffn, cur_u_batch, u_k, u_n_exp,
                        static_cast<uint32_t>(kMtlMaxBatch), htq2_flags, 0u
                    };
                    mtl_.encoder_set_pipeline(enc, mp_strixe2_htq2_gemma4_geglu_);
                    mtl_.encoder_set_bytes(enc, &pcgu, sizeof(pcgu), 0, cb);
                    mtl_.encoder_set_buffer(enc, &mb.mtl_strixe2_experts, 0, 1);
                    mtl_.encoder_set_buffer(enc, &mtl_moe_htq2_x_, 0, 2);
                    mtl_.encoder_set_buffer(enc, &htq2_b3, 0, 3);
                    mtl_.encoder_set_buffer(enc, &mtl_moe_exp_slots_, 0, 4);
                    mtl_.encoder_set_buffer(enc, &mtl_moe_act_, 0, 5);
                    mtl_.encoder_dispatch_threadgroups(enc, (u_mffn + 7u) / 8u, htq2_gy, 1u, 128u, 1u, 1u);
                    mtl_.encoder_memory_barrier(enc);

                    MtlWht64Pc pcw2{u_mffn, u_slots, 0u, 0u};
                    mtl_.encoder_set_pipeline(enc, mp_wht64_);
                    mtl_.encoder_set_bytes(enc, &pcw2, sizeof(pcw2), 0, cb);
                    mtl_.encoder_set_buffer(enc, &mtl_moe_act_, 0, 1);
                    mtl_.encoder_set_buffer(enc, &mtl_moe_act_, 0, 2);
                    mtl_.encoder_dispatch_threadgroups(enc, u_mffn / 64u, u_slots, 1u, 32u, 1u, 1u);
                    mtl_.encoder_memory_barrier(enc);

                    MtlHtq2G4Pc pcdn{
                        mb.strixe2_exp_stride, u_mffn, u_d, cur_u_batch, u_k, u_n_exp,
                        static_cast<uint32_t>(kMtlMaxBatch), htq2_flags, 0u
                    };
                    mtl_.encoder_set_pipeline(enc, mp_strixe2_htq2_gemma4_down_);
                    mtl_.encoder_set_bytes(enc, &pcdn, sizeof(pcdn), 0, cb);
                    mtl_.encoder_set_buffer(enc, &mb.mtl_strixe2_experts, 0, 1);
                    mtl_.encoder_set_buffer(enc, &mtl_moe_act_, 0, 2);
                    mtl_.encoder_set_buffer(enc, &htq2_b3, 0, 3);
                    mtl_.encoder_set_buffer(enc, &mtl_moe_exp_slots_, 0, 4);
                    mtl_.encoder_set_buffer(enc, &mtl_moe_exp_out_, 0, 5);
                    mtl_.encoder_dispatch_threadgroups(enc, (u_d + 7u) / 8u, htq2_gy, 1u, 128u, 1u, 1u);
                    mtl_.encoder_memory_barrier(enc);
                } else {
                const bool fused_gu     = lw.ffn_gate_up_exps.valid();
                if (cur_batch >= 2 && mp_moe_group_.valid() && mtl_moe_exp_counts_.valid() && mtl_moe_exp_slots_.valid()) {
                    dispatch_group_mtl();
                }
                if (fused_gu) {
                    dispatch_moe_gemv_mtl(enc, cb, lw.ffn_gate_up_exps.type, mb.ffn_gate_up_exps,
                                          mtl_moe_in_, mtl_topk_ids_, mtl_moe_gu_,
                                          d_model, 2 * cfg.moe_ffn, cur_batch, cfg.top_k, cfg.n_experts,
                                          static_cast<size_t>(lw.gate_up_exp_stride), /*x_per_slot=*/false);
                    mtl_.encoder_memory_barrier(enc);
                    MtlGegluPc pcge{u_mffn, u_slots, 1u, 0u};
                    mtl_.encoder_set_pipeline(enc, mp_geglu_);
                    mtl_.encoder_set_bytes(enc, &pcge, sizeof(pcge), 0, cb);
                    mtl_.encoder_set_buffer(enc, &mtl_moe_gu_, 0, 1);
                    mtl_.encoder_set_buffer(enc, nullptr, 0, 2);
                    mtl_.encoder_set_buffer(enc, &mtl_moe_act_, 0, 3);
                    mtl_.encoder_dispatch_threads(enc, u_slots * u_mffn, 1u, 1u, 256u, 1u, 1u);
                } else {
                    dispatch_moe_gemv_mtl(enc, cb, lw.ffn_gate_exps.type, mb.ffn_gate_exps,
                                          mtl_moe_in_, mtl_topk_ids_, mtl_moe_sg_,
                                          d_model, cfg.moe_ffn, cur_batch, cfg.top_k, cfg.n_experts,
                                          static_cast<size_t>(lw.gate_exp_stride), /*x_per_slot=*/false);
                    dispatch_moe_gemv_mtl(enc, cb, lw.ffn_up_exps.type, mb.ffn_up_exps,
                                          mtl_moe_in_, mtl_topk_ids_, mtl_moe_su_,
                                          d_model, cfg.moe_ffn, cur_batch, cfg.top_k, cfg.n_experts,
                                          static_cast<size_t>(lw.up_exp_stride), /*x_per_slot=*/false);
                    mtl_.encoder_memory_barrier(enc);
                    MtlGegluPc pcge{u_mffn, u_slots, 0u, 0u};
                    mtl_.encoder_set_pipeline(enc, mp_geglu_);
                    mtl_.encoder_set_bytes(enc, &pcge, sizeof(pcge), 0, cb);
                    mtl_.encoder_set_buffer(enc, &mtl_moe_sg_, 0, 1);
                    mtl_.encoder_set_buffer(enc, &mtl_moe_su_, 0, 2);
                    mtl_.encoder_set_buffer(enc, &mtl_moe_act_, 0, 3);
                    mtl_.encoder_dispatch_threads(enc, u_slots * u_mffn, 1u, 1u, 256u, 1u, 1u);
                }
                mtl_.encoder_memory_barrier(enc);
                dispatch_moe_gemv_mtl(enc, cb, lw.ffn_down_exps.type, mb.ffn_down_exps,
                                      mtl_moe_act_, mtl_topk_ids_, mtl_moe_exp_out_,
                                      cfg.moe_ffn, d_model, cur_batch, cfg.top_k, cfg.n_experts,
                                      static_cast<size_t>(lw.down_exp_stride), /*x_per_slot=*/true);
                mtl_.encoder_memory_barrier(enc);
                }
                struct MtlMoeCombinePc {
                    uint32_t d_model, batch, top_k, n_experts, flags, _p0, _p1, _p2;
                };
                MtlMoeCombinePc pcc{
                    u_d, cur_u_batch, u_k, static_cast<uint32_t>(cfg.n_experts),
                    mb.ffn_down_exps_scale.valid() ? 1u : 0u, 0u, 0u, 0u
                };
                mtl_.encoder_set_pipeline(enc, mp_moe_combine_);
                mtl_.encoder_set_bytes(enc, &pcc, sizeof(pcc), 0, cb);
                mtl_.encoder_set_buffer(enc, &mtl_moe_exp_out_, 0, 1);
                mtl_.encoder_set_buffer(enc, &mtl_topk_ids_, 0, 2);
                mtl_.encoder_set_buffer(enc, &mtl_topk_wts_, 0, 3);
                mtl_.encoder_set_buffer(enc, mb.ffn_down_exps_scale.valid() ? &mb.ffn_down_exps_scale : nullptr, 0, 4);
                mtl_.encoder_set_buffer(enc, &mtl_moe_out_, 0, 5);
                mtl_.encoder_dispatch_threads(enc, cur_u_bd, 1u, 1u, 256u, 1u, 1u);
                mtl_.encoder_memory_barrier(enc);
            } else {
            mtl_.end_encoder(enc);
            mtl_.commit_and_wait(cb);

            // Deduplicated Metal 4 GPU MoE expert dispatch via bounded MTLResourceStorageModeShared pool
            const uint32_t* tk_ids = static_cast<const uint32_t*>(mtl_topk_ids_.host_ptr);
            const float*    tk_wts = static_cast<const float*>(mtl_topk_wts_.host_ptr);
            const float*    min_p  = static_cast<const float*>(mtl_moe_in_.host_ptr);
            float*          mout_p = static_cast<float*>(mtl_moe_out_.host_ptr);
            std::fill_n(mout_p, static_cast<size_t>(cur_u_bd), 0.0f);
            const uint32_t u_layer = static_cast<uint32_t>(l);
            const uint32_t u_k     = static_cast<uint32_t>(cfg.top_k);
            const uint32_t u_n_exp = static_cast<uint32_t>(cfg.n_experts);
            const bool fused_gu    = lw.ffn_gate_up_exps.valid();
            const uint32_t n_parts = fused_gu ? 2u : 3u;

            struct ExpAssign { int32_t tok; float wt; };
            struct UniqueExp { uint32_t eid; std::vector<ExpAssign> assigns; };
            std::vector<UniqueExp> unique_exps;
            unique_exps.reserve(static_cast<size_t>(cur_batch) * static_cast<size_t>(u_k));
            for (int32_t b = 0; b < cur_batch; ++b) {
                for (uint32_t k = 0; k < u_k; ++k) {
                    const size_t flat = static_cast<size_t>(b) * u_k + k;
                    const uint32_t eid = tk_ids[flat];
                    const float    ewt = tk_wts[flat];
                    if (ewt <= 0.0f) continue;
                    size_t idx = unique_exps.size();
                    for (size_t u = 0; u < unique_exps.size(); ++u) {
                        if (unique_exps[u].eid == eid) { idx = u; break; }
                    }
                    if (idx == unique_exps.size()) unique_exps.push_back(UniqueExp{eid, {}});
                    unique_exps[idx].assigns.push_back(ExpAssign{b, ewt});
                }
            }

            const uint32_t total_slices = static_cast<uint32_t>(unique_exps.size()) * n_parts;
            if (moe_slice_ids_.size() < total_slices) {
                moe_slice_ids_.resize(total_slices);
                moe_resolved_slots_.resize(total_slices);
                moe_miss_indices_.resize(total_slices);
            }
            for (size_t u = 0; u < unique_exps.size(); ++u) {
                const uint32_t eid = unique_exps[u].eid;
                moe_slice_ids_[u * n_parts + 0u] = eid;
                if (fused_gu) {
                    moe_slice_ids_[u * 2u + 1u] = u_n_exp + eid;
                } else {
                    moe_slice_ids_[u * 3u + 1u] = u_n_exp + eid;
                    moe_slice_ids_[u * 3u + 2u] = 2u * u_n_exp + eid;
                }
            }
            uint32_t miss_count = 0;
            if (total_slices > 0) {
                expert_mem_.prefetch_experts(u_layer, moe_slice_ids_.data(), total_slices);
                std::fill_n(moe_resolved_slots_.data(), total_slices, UINT32_MAX);
                expert_mem_.wait_and_resolve(u_layer, moe_slice_ids_.data(), total_slices,
                                             moe_resolved_slots_.data(), moe_miss_indices_.data(), &miss_count);
            }

            const size_t gu_half_bytes = fused_gu
                ? static_cast<size_t>(cfg.moe_ffn) * ggml_row_bytes(lw.ffn_gate_up_exps.type, static_cast<uint64_t>(d_model))
                : 0u;
            const uint32_t u_mffn = static_cast<uint32_t>(cfg.moe_ffn);
            const size_t d_row_bytes = static_cast<size_t>(d_model) * sizeof(float);
            const GgmlType g_type = fused_gu ? lw.ffn_gate_up_exps.type : lw.ffn_gate_exps.type;
            const GgmlType u_type = fused_gu ? lw.ffn_gate_up_exps.type : lw.ffn_up_exps.type;
            const bool mtl_types_ok = gpu_gemv_supported(g_type, d_model) &&
                                      gpu_gemv_supported(u_type, d_model) &&
                                      gpu_gemv_supported(lw.ffn_down_exps.type, cfg.moe_ffn) &&
                                      !mtl_exp_slots_.empty();

            struct MtlGpuExpPlan {
                uint32_t eid = 0;
                float    exp_scale = 1.0f;
                const MetalBufferRef* g_buf = nullptr;
                const MetalBufferRef* u_buf = nullptr;
                const MetalBufferRef* d_buf = nullptr;
                size_t   u_off = 0;
                std::vector<ExpAssign> assigns;
            };
            std::vector<MtlGpuExpPlan> gpu_plans;
            gpu_plans.reserve(unique_exps.size());
            std::vector<uint32_t> pinned_mtl_slots;
            pinned_mtl_slots.reserve(unique_exps.size() * 3u);

            for (size_t u = 0; u < unique_exps.size(); ++u) {
                const uint32_t eid = unique_exps[u].eid;
                const auto& assigns = unique_exps[u].assigns;
                const uint32_t s0 = moe_resolved_slots_[u * n_parts + 0u];
                const uint32_t s1 = moe_resolved_slots_[u * n_parts + 1u];
                const uint32_t s2 = fused_gu ? UINT32_MAX : moe_resolved_slots_[u * 3u + 2u];
                const uint8_t* gu_p = (s0 != UINT32_MAX && expert_mem_.slot_host_ptr(s0))
                    ? static_cast<const uint8_t*>(expert_mem_.slot_host_ptr(s0))
                    : expert_mem_.acquire_host_slice(ExpertKey::make(u_layer, moe_slice_ids_[u * n_parts + 0u]), moe_scr_g_);
                const uint8_t* up_p = fused_gu ? nullptr
                    : ((s1 != UINT32_MAX && expert_mem_.slot_host_ptr(s1))
                        ? static_cast<const uint8_t*>(expert_mem_.slot_host_ptr(s1))
                        : expert_mem_.acquire_host_slice(ExpertKey::make(u_layer, moe_slice_ids_[u * 3u + 1u]), moe_scr_u_));
                const uint32_t d_slot = fused_gu ? s1 : s2;
                const uint8_t* dn_p = (d_slot != UINT32_MAX && expert_mem_.slot_host_ptr(d_slot))
                    ? static_cast<const uint8_t*>(expert_mem_.slot_host_ptr(d_slot))
                    : expert_mem_.acquire_host_slice(ExpertKey::make(u_layer, moe_slice_ids_[u * n_parts + (fused_gu ? 1u : 2u)]), moe_scr_d_);

                const size_t gu_bytes = fused_gu ? static_cast<size_t>(lw.gate_up_exp_stride) : static_cast<size_t>(lw.gate_exp_stride);
                const size_t up_bytes = fused_gu ? 0u : static_cast<size_t>(lw.up_exp_stride);
                const size_t dn_bytes = static_cast<size_t>(lw.down_exp_stride);

                uint32_t mg_idx = UINT32_MAX, mu_idx = UINT32_MAX, md_idx = UINT32_MAX;
                const uint64_t g_tag = expert_mem_.get_expert_aux_tag(ExpertKey::make(u_layer, moe_slice_ids_[u * n_parts + 0u]));
                const MetalBufferRef* gb = mtl_types_ok ? acquire_metal_expert_slot(u_layer, moe_slice_ids_[u * n_parts + 0u], gu_p, gu_bytes, nullptr, &mg_idx, g_tag) : nullptr;
                if (mg_idx != UINT32_MAX) pinned_mtl_slots.push_back(mg_idx);
                const MetalBufferRef* ub = (!mtl_types_ok) ? nullptr : (fused_gu ? gb : acquire_metal_expert_slot(u_layer, moe_slice_ids_[u * 3u + 1u], up_p, up_bytes, nullptr, &mu_idx, g_tag));
                if (!fused_gu && mu_idx != UINT32_MAX) pinned_mtl_slots.push_back(mu_idx);
                const MetalBufferRef* db = mtl_types_ok ? acquire_metal_expert_slot(u_layer, moe_slice_ids_[u * n_parts + (fused_gu ? 1u : 2u)], dn_p, dn_bytes, nullptr, &md_idx, g_tag) : nullptr;
                if (md_idx != UINT32_MAX) pinned_mtl_slots.push_back(md_idx);

                if (gb && ub && db) {
                    MtlGpuExpPlan pl{};
                    pl.eid = eid;
                    pl.exp_scale = (!lw.ffn_down_exps_scale.empty() && eid < lw.ffn_down_exps_scale.size()) ? lw.ffn_down_exps_scale[eid] : 1.0f;
                    pl.g_buf = gb;
                    pl.u_buf = ub;
                    pl.d_buf = db;
                    pl.u_off = fused_gu ? gu_half_bytes : 0u;
                    pl.assigns = assigns;
                    gpu_plans.push_back(std::move(pl));
                } else {
                    for (const ExpAssign& a : assigns) {
                        execute_single_gemma4_expert_cpu(lw, d_model, cfg.moe_ffn, eid, a.wt,
                                                         min_p + static_cast<size_t>(a.tok) * static_cast<size_t>(d_model),
                                                         gu_p, up_p, dn_p,
                                                         mout_p + static_cast<size_t>(a.tok) * static_cast<size_t>(d_model),
                                                         moe_sg_, moe_su_, dequant_tmp_);
                    }
                }
            }
            if (total_slices > 0) {
                expert_mem_.release_pins(u_layer, moe_slice_ids_.data(), total_slices);
            }

            // Fate cross-layer speculative prefetch for next MoE layer (l + 1) using current router expert IDs
            if (mtl_types_ok && l + 1 < cfg.n_layers && weights_.layers[static_cast<size_t>(l + 1)].has_moe &&
                !mtl_layer_bufs_[static_cast<size_t>(l + 1)].mtl_direct_moe) {
                const uint32_t next_layer = static_cast<uint32_t>(l + 1);
                const Gemma4LayerWeights& nlw = weights_.layers[static_cast<size_t>(next_layer)];
                const bool nfused = nlw.ffn_gate_up_exps.valid();
                const uint32_t max_pf = std::min<uint32_t>(static_cast<uint32_t>(unique_exps.size()), static_cast<uint32_t>(cfg.top_k));
                for (uint32_t pi = 0; pi < max_pf; ++pi) {
                    const uint32_t peid = unique_exps[pi].eid;
                    if (peid >= static_cast<uint32_t>(cfg.n_experts)) continue;
                    if (nfused) {
                        if (nlw.ffn_gate_up_exps.host_ptr && nlw.ffn_down_exps.host_ptr) {
                            const uint32_t sid_gu = peid;
                            const uint32_t sid_dn = u_n_exp + peid;
                            const uint8_t* p_gu = nlw.ffn_gate_up_exps.host_ptr + static_cast<size_t>(peid) * nlw.gate_up_exp_stride;
                            const uint8_t* p_dn = nlw.ffn_down_exps.host_ptr + static_cast<size_t>(peid) * nlw.down_exp_stride;
                            (void)fate_prefetch_metal_expert_slot(next_layer, sid_gu, p_gu, nlw.gate_up_exp_stride);
                            (void)fate_prefetch_metal_expert_slot(next_layer, sid_dn, p_dn, nlw.down_exp_stride);
                        }
                    } else if (nlw.ffn_gate_exps.host_ptr && nlw.ffn_up_exps.host_ptr && nlw.ffn_down_exps.host_ptr) {
                        const uint32_t sid_g = peid;
                        const uint32_t sid_u = u_n_exp + peid;
                        const uint32_t sid_d = 2u * u_n_exp + peid;
                        const uint8_t* p_g = nlw.ffn_gate_exps.host_ptr + static_cast<size_t>(peid) * nlw.gate_exp_stride;
                        const uint8_t* p_u = nlw.ffn_up_exps.host_ptr + static_cast<size_t>(peid) * nlw.up_exp_stride;
                        const uint8_t* p_d = nlw.ffn_down_exps.host_ptr + static_cast<size_t>(peid) * nlw.down_exp_stride;
                        (void)fate_prefetch_metal_expert_slot(next_layer, sid_g, p_g, nlw.gate_exp_stride);
                        (void)fate_prefetch_metal_expert_slot(next_layer, sid_u, p_u, nlw.up_exp_stride);
                        (void)fate_prefetch_metal_expert_slot(next_layer, sid_d, p_d, nlw.down_exp_stride);
                    }
                }
            }

            cb  = mtl_.begin_step_command_buffer();
            enc = mtl_.begin_compute_encoder(cb);
            for (const auto& pl : gpu_plans) {
                const int32_t cnt = static_cast<int32_t>(pl.assigns.size());
                const MetalBufferRef* in_buf = &mtl_moe_in_;
                size_t in_off = static_cast<size_t>(pl.assigns[0].tok) * d_row_bytes;
                if (cnt > 1 && mtl_moe_batch_in_.valid()) {
                    // Flush prior GPU writes to mtl_moe_batch_in_ before CPU gather on UMA
                    mtl_.end_encoder(enc);
                    mtl_.commit_and_wait(cb);
                    for (int32_t j = 0; j < cnt; ++j) {
                        std::memcpy(static_cast<uint8_t*>(mtl_moe_batch_in_.host_ptr) + static_cast<size_t>(j) * d_row_bytes,
                                    static_cast<const uint8_t*>(mtl_moe_in_.host_ptr) + static_cast<size_t>(pl.assigns[j].tok) * d_row_bytes,
                                    d_row_bytes);
                    }
                    cb  = mtl_.begin_step_command_buffer();
                    enc = mtl_.begin_compute_encoder(cb);
                    in_buf = &mtl_moe_batch_in_;
                    in_off = 0;
                }
                dispatch_gemv_mtl(enc, cb, g_type, *pl.g_buf, *in_buf, in_off, mtl_moe_sg_, 0, d_model, cfg.moe_ffn, 0u, cnt, 0);
                dispatch_gemv_mtl(enc, cb, u_type, *pl.u_buf, *in_buf, in_off, mtl_moe_su_, 0, d_model, cfg.moe_ffn, 0u, cnt, pl.u_off);
                mtl_.encoder_memory_barrier(enc);
                MtlGegluPc pcge{u_mffn, static_cast<uint32_t>(cnt), 0u, 0u};
                mtl_.encoder_set_pipeline(enc, mp_geglu_);
                mtl_.encoder_set_bytes(enc, &pcge, sizeof(pcge), 0, cb);
                mtl_.encoder_set_buffer(enc, &mtl_moe_sg_, 0, 1);
                mtl_.encoder_set_buffer(enc, &mtl_moe_su_, 0, 2);
                mtl_.encoder_set_buffer(enc, &mtl_moe_act_, 0, 3);
                mtl_.encoder_dispatch_threads(enc, static_cast<uint32_t>(cnt) * u_mffn, 1u, 1u, 256u, 1u, 1u);
                mtl_.encoder_memory_barrier(enc);
                dispatch_gemv_mtl(enc, cb, lw.ffn_down_exps.type, *pl.d_buf, mtl_moe_act_, 0, mtl_moe_exp_out_, 0, cfg.moe_ffn, d_model, 0u, cnt, 0);
                mtl_.encoder_memory_barrier(enc);
                for (int32_t j = 0; j < cnt; ++j) {
                    MtlOpsPc pcacc{3u, 3u, u_d, 0u, 0u, 0u, 0u, 0u, pl.assigns[j].wt * pl.exp_scale, 0.0f};
                    ops_dispatch(pcacc, &mtl_moe_exp_out_, static_cast<size_t>(j) * d_row_bytes,
                                 nullptr, 0, &mtl_moe_out_, static_cast<size_t>(pl.assigns[j].tok) * d_row_bytes,
                                 nullptr, 0, nullptr, 0, (u_d + 255u) / 256u, 256u);
                }
                mtl_.encoder_memory_barrier(enc);
            }
            if (!pinned_mtl_slots.empty()) {
                if (!gpu_plans.empty()) {
                    // Ensure GPU finishes reading active slab buffers before releasing pins for subsequent layers
                    mtl_.end_encoder(enc);
                    mtl_.commit_and_wait(cb);
                    cb  = mtl_.begin_step_command_buffer();
                    enc = mtl_.begin_compute_encoder(cb);
                }
                release_metal_expert_pins(pinned_mtl_slots);
            }
            } // end if (mb.mtl_direct_moe) else
            if (mb.ffn_post_norm_2.valid()) {
                m_rmsnorm(mtl_moe_out_, 0, mb.ffn_post_norm_2, mtl_moe_out_, MetalBufferRef{}, u_d, cur_u_batch);
                mtl_.encoder_memory_barrier(enc);
            }
            m_add(mtl_ffn_out_, mtl_moe_out_, mtl_ffn_combined_, cur_u_bd);
            mtl_.encoder_memory_barrier(enc);
        } else {
            m_scale(mtl_ffn_out_, mtl_ffn_combined_, cur_u_bd, 1.0f);
            mtl_.encoder_memory_barrier(enc);
        }

        if (mb.ffn_post_norm.valid()) {
            m_rmsnorm(mtl_ffn_combined_, 0, mb.ffn_post_norm, mtl_ffn_combined_, MetalBufferRef{}, u_d, cur_u_batch);
            mtl_.encoder_memory_barrier(enc);
        }
        m_add(mtl_attn_res_, mtl_ffn_combined_, mtl_x_, cur_u_bd);
        mtl_.encoder_memory_barrier(enc);

        if (has_direct_ple) {
            if (const DirectPleLayerWeights* dpl = ple_.direct_layer(l)) {
                const uint32_t u_ple = static_cast<uint32_t>(cfg.ple_dim);
                dispatch_gemv_mtl(enc, cb, dpl->inp_gate.type, mb.ple_inp_gate, mtl_x_, 0, mtl_ple_gate_, 0, d_model, cfg.ple_dim, 0u, cur_batch);
                mtl_.encoder_memory_barrier(enc);
                {
                    MtlPlePc pcp1{2u, u_ple, cur_u_batch, static_cast<uint32_t>(l), cfg.rms_eps, 0.0f, 1.0f, static_cast<uint32_t>(cfg.n_layers)};
                    mtl_.encoder_set_pipeline(enc, mp_ple_direct_);
                    mtl_.encoder_set_bytes(enc, &pcp1, sizeof(pcp1), 0, cb);
                    mtl_.encoder_set_buffer(enc, nullptr, 0, 1);
                    mtl_.encoder_set_buffer(enc, &mtl_ple_staging_, 0, 2);
                    mtl_.encoder_set_buffer(enc, nullptr, 0, 3);
                    mtl_.encoder_set_buffer(enc, &mtl_ple_gate_, 0, 4);
                    mtl_.encoder_set_buffer(enc, &mtl_ple_gate_, 0, 5);
                    mtl_.encoder_dispatch_threadgroups(enc, cur_u_batch, 1u, 1u, 256u, 1u, 1u);
                }
                mtl_.encoder_memory_barrier(enc);
                dispatch_gemv_mtl(enc, cb, dpl->proj.type, mb.ple_proj, mtl_ple_gate_, 0, mtl_ple_proj_, 0, cfg.ple_dim, d_model, 0u, cur_batch);
                mtl_.encoder_memory_barrier(enc);
                {
                    const uint32_t pflags = mb.ple_post_norm.valid() ? 0u : 2u;
                    MtlPlePc pcp2{1u, u_d, cur_u_batch, pflags, cfg.rms_eps, 0.0f, 1.0f, 0u};
                    mtl_.encoder_set_pipeline(enc, mp_ple_direct_);
                    mtl_.encoder_set_bytes(enc, &pcp2, sizeof(pcp2), 0, cb);
                    mtl_.encoder_set_buffer(enc, &mtl_ple_proj_, 0, 1);
                    mtl_.encoder_set_buffer(enc, mb.ple_post_norm.valid() ? &mb.ple_post_norm : nullptr, 0, 2);
                    mtl_.encoder_set_buffer(enc, nullptr, 0, 3);
                    mtl_.encoder_set_buffer(enc, nullptr, 0, 4);
                    mtl_.encoder_set_buffer(enc, &mtl_x_, 0, 5);
                    mtl_.encoder_dispatch_threadgroups(enc, cur_u_batch, 1u, 1u, 256u, 1u, 1u);
                }
                mtl_.encoder_memory_barrier(enc);
            }
        }

        if (lw.has_output_scale) {
            m_scale(mtl_x_, mtl_x_, cur_u_bd, lw.output_scale);
            mtl_.encoder_memory_barrier(enc);
        }
    }

    flush_deferred_swa();

    const int32_t logit_rows = logits_all_tokens ? batch : 1;
    const bool capture_mtp = mtp_.loaded;
    const bool mtp_norm_all = capture_mtp && mtp_.use_post_norm_hidden && !skipped_shared_tail;
    if (mtp_norm_all) {
        m_rmsnorm(mtl_x_, 0, mtl_output_norm_, mtl_out_norm_, MetalBufferRef{}, u_d, cur_u_batch);
        mtl_.encoder_memory_barrier(enc);
    }
    if (compute_logits) {
        const size_t x_last_off = (logits_all_tokens || pruned_to_last_row)
            ? 0ULL
            : (static_cast<size_t>(batch - 1) * static_cast<size_t>(d_model) * sizeof(float));
        const uint32_t u_lr = static_cast<uint32_t>(logit_rows);
        const uint32_t u_lv = u_lr * static_cast<uint32_t>(cfg.vocab_size);
        if (!mtp_norm_all) {
            m_rmsnorm(mtl_x_, x_last_off, mtl_output_norm_, mtl_out_norm_, MetalBufferRef{}, u_d, u_lr);
            mtl_.encoder_memory_barrier(enc);
        }
        const size_t lm_x_off = mtp_norm_all ? x_last_off : 0ULL;
        dispatch_gemv_mtl(enc, cb, weights_.output.type, mtl_output_weight_, mtl_out_norm_, lm_x_off, mtl_logits_, 0,
                          d_model, cfg.vocab_size, 0u, logit_rows);
        mtl_.encoder_memory_barrier(enc);
        if (cfg.final_logit_softcapping > 0.0f) {
            MtlOpsPc pcs{3u, 2u, u_lv, 0u, 0u, 0u, 0u, 0u, cfg.final_logit_softcapping, 0.0f};
            ops_dispatch(pcs, &mtl_logits_, 0, nullptr, 0, &mtl_logits_, 0, nullptr, 0, nullptr, 0, (u_lv + 255u) / 256u, 256u);
        }
    }

    mtl_.end_encoder(enc);
    mtl_.commit_and_wait(cb);

    if (capture_mtp) {
        const float* h_src = static_cast<const float*>(mtp_.use_post_norm_hidden ? mtl_out_norm_.host_ptr : mtl_x_.host_ptr);
        if (is_tree_verify) {
            std::memcpy(mtp_.last_verify_hidden.data(), h_src, static_cast<size_t>(u_bd) * sizeof(float));
        } else if (token_ids) {
            for (int32_t b = 0; b < batch; ++b) {
                const int32_t p = base_pos + b;
                if (p >= 0 && p < cfg.max_seq_len) {
                    mtp_.committed_toks[static_cast<size_t>(p)] = token_ids[b];
                    if (!skipped_shared_tail && (!pruned_to_last_row || b == batch - 1)) {
                        const size_t src_row = pruned_to_last_row ? 0ULL : static_cast<size_t>(b);
                        std::memcpy(mtp_.trunk_h_hist.data() + static_cast<size_t>(p) * d_model,
                                    h_src + src_row * d_model,
                                    static_cast<size_t>(d_model) * sizeof(float));
                    }
                }
            }
        }
    }

    if (compute_logits) {
        const size_t copy_bytes = static_cast<size_t>(logit_rows) * static_cast<size_t>(cfg.vocab_size) * sizeof(float);
        float* dst_logits = out_logits ? out_logits : logits_buf_.data();
        std::memcpy(dst_logits, mtl_logits_.host_ptr, copy_bytes);
        if (!is_tree_verify && logit_rows == 1 && out_logits && out_logits != logits_buf_.data() &&
            logits_buf_.size() >= static_cast<size_t>(cfg.vocab_size)) {
            std::memcpy(logits_buf_.data(), out_logits, static_cast<size_t>(cfg.vocab_size) * sizeof(float));
        }
    }

    if (!is_tree_verify && (base_pos + batch) > cur_pos_) {
        cur_pos_ = base_pos + batch;
    }
    return true;
#else
    (void)token_ids; (void)input_embeds; (void)batch; (void)base_pos; (void)is_tree_verify;
    (void)anc_masks; (void)node_pos; (void)out_logits; (void)compute_logits; (void)logits_all_tokens;
    return false;
#endif
}

void Gemma4Runner::destroy() {
    if (!auto_profile_save_path_.empty() && expert_mem_.is_initialized() && expert_mem_.profile_step_count() >= 100) {
        std::string save_err;
        if (expert_mem_.save_profile(auto_profile_save_path_, &save_err)) {
            std::fprintf(stderr, "[strix-gemma4] Saved expert routing profile (%lld steps) -> %s\n",
                         static_cast<long long>(expert_mem_.profile_step_count()),
                         auto_profile_save_path_.c_str());
        }
    }
    auto_profile_save_path_.clear();
    model_path_.clear();
    destroy_mtp();
    expert_mem_.shutdown();
    destroy_vulkan_resources();
    destroy_metal_resources();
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
    if (vk_active_) {
        reset_vulkan_kv();
    }
    if (mtl_active_) {
        reset_metal_kv();
    }
    reset_mtp_state();
    if (drafter_) drafter_->reset();
}

void Gemma4Runner::rollback_to(int32_t new_pos) {
    cur_pos_ = std::max(0, new_pos);
    has_last_verify_ = false;
    if (mtp_.loaded && mtp_.kv_pos > std::max(0, cur_pos_ - 1)) {
        mtp_.kv_pos = std::max(0, cur_pos_ - 1);
    }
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
    model_path_ = gguf_path;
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
        const int32_t n_layer_kv_from_start = cfg.n_layers - cfg.shared_kv_layers;
        const bool force_cross_kv_shared = (cfg.shared_kv_layers > 0 && n_layer_kv_from_start >= 2 &&
                                            l >= n_layer_kv_from_start);
        if (!force_cross_kv_shared && k_ti && k_ti->host_ptr) {
            lw.attn_k = make_view(k_ti);
            if (v_ti && v_ti->host_ptr) {
                lw.attn_v = make_view(v_ti);
            } else {
                lw.is_intra_kv_shared = true; // V copies un-normalized K before K/V norm
            }
        } else {
            if (!force_cross_kv_shared && v_ti != nullptr) {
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
        if (lw.ffn_gate.valid() && lw.ffn_gate.ne[1] > 0) {
            lw.ffn_dim = static_cast<int32_t>(lw.ffn_gate.ne[1]);
        } else if (lw.ffn_up.valid() && lw.ffn_up.ne[1] > 0) {
            lw.ffn_dim = static_cast<int32_t>(lw.ffn_up.ne[1]);
        } else {
            lw.ffn_dim = cfg.ffn_dim;
        }
        if (lw.ffn_dim > cfg.ffn_dim) cfg.ffn_dim = lw.ffn_dim;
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

        // Size KV cache geometry for non-shared layers (compact SWA ring-buffer: sliding_window slots vs max_seq_len)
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
        }
    }

    weights_.cfg.kv_fp16       = opts.use_fp16_kv;
    weights_.cfg.kv_turboquant = false;

    if (!load_strixe2_and_flatquant_plans(opts, err)) {
        destroy();
        return false;
    }

    // Initialize optional Vulkan runtime & shaders (or Apple Metal 4 when Vulkan unavailable)
    (void)init_vulkan_resources(opts);
    if (!vk_active_) {
        (void)init_metal_resources(opts);
    }
    if (mtl_active_) {
        weights_.cfg.kv_fp16 = mtl_kv_fp16_;
        weights_.cfg.kv_turboquant = mtl_kv_tq3_;
    } else if (!vk_active_) {
        weights_.cfg.kv_fp16 = false;
        weights_.cfg.kv_turboquant = false;
        // Allocate host KV buffers only when CPU fallback will use them (avoids duplicate GBs on Vulkan/Metal!)
        for (int32_t l = 0; l < cfg.n_layers; ++l) {
            Gemma4LayerKvState& kv = kv_states_[static_cast<size_t>(l)];
            if (!kv.owns_cache) continue;
            const size_t cache_elems = static_cast<size_t>(kv.kv_capacity) *
                                       static_cast<size_t>(kv.n_kv_heads) *
                                       static_cast<size_t>(kv.head_dim);
            const size_t ver_elems = static_cast<size_t>(DraftTree::kMaxNodes) *
                                     static_cast<size_t>(kv.n_kv_heads) *
                                     static_cast<size_t>(kv.head_dim);
            kv.k_cache.assign(cache_elems, 0.0f);
            kv.v_cache.assign(cache_elems, 0.0f);
            kv.k_verify.assign(ver_elems, 0.0f);
            kv.v_verify.assign(ver_elems, 0.0f);
        }
    }

    // Initialize unified 3-Tier ExpertMemoryManager for MoE models when not fully GPU-resident
    if (moe_layer_cnt > 0 && cfg.n_experts > 0 && max_exp_bytes > 0 && !mtl_all_moe_direct_ && !vk_all_moe_direct_) {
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
        const int32_t pref_ov = (opts.async_prefetch_override >= 0)
            ? opts.async_prefetch_override
            : (opts.enable_async_prefetch ? -1 : 0);
        mcfg.enable_async_prefetch   = vk_active_
            ? resolve_async_prefetch_default(pref_ov, rt_.caps().has_large_rebar_uma)
            : opts.enable_async_prefetch;
        mcfg.moe_cpu_layers          = opts.moe_cpu_layers;
        mcfg.total_layers            = cfg.n_layers;
        mcfg.experts_per_layer       = cfg.n_experts * max_slices_per_exp;
        mcfg.slot_size_bytes         = max_exp_bytes;
        mcfg.allow_host_tier0_fallback = true;
        // Keep immediate cold-fill & fast LFU decay defaults for Gemma 4 so paired (gate_up + down)
        // expert slices adapt immediately across domain shifts without deep-layer thrashing.
        mcfg.admission_min_hits      = 1u;
        if (vk_active_) {
            mcfg.is_unified_memory = rt_.caps().is_unified_memory;
            mcfg.uma_shared_alias  = rt_.caps().has_large_rebar_uma;
            if (mcfg.vram_expert_budget_mb == 0u && !rt_.caps().is_unified_memory) {
                const VkMemoryBudgetInfo vbi = rt_.query_device_local_memory_budget();
#ifdef _WIN32
                const uint64_t os_reserve = kDefaultWindowsWddmReserveBytes;
                const uint64_t budget_guard = 1280ULL << 20;
#else
                const uint64_t os_reserve = kDefaultDiscreteReserveBytes;
                const uint64_t budget_guard = 512ULL << 20;
#endif
                const uint64_t heap_ceiling = (vbi.heap_size_bytes > os_reserve)
                    ? (vbi.heap_size_bytes - os_reserve) : 0ULL;
                const uint64_t ext_ceiling = (vbi.from_ext && vbi.budget_bytes > budget_guard)
                    ? (vbi.budget_bytes - budget_guard) : heap_ceiling;
                const uint64_t safe_ceiling = std::min(heap_ceiling, ext_ceiling);
                const uint64_t used_plus_pad = vbi.usage_bytes + (256ULL << 20);
                const uint64_t safe_bytes = (safe_ceiling > used_plus_pad) ? (safe_ceiling - used_plus_pad) : 0ULL;
                const uint64_t total_slots = static_cast<uint64_t>(cfg.n_layers) * static_cast<uint64_t>(mcfg.experts_per_layer);
                const uint64_t all_mb = (total_slots * ((max_exp_bytes + 255ULL) & ~255ULL) + (1ULL << 20) - 1ULL) >> 20;
                const uint64_t auto_mb_raw = (safe_bytes >> 20) & ~63ULL;
                mcfg.vram_expert_budget_mb = static_cast<uint32_t>(std::clamp<uint64_t>(auto_mb_raw, 256ULL, all_mb));
                std::fprintf(stderr,
                             "[strix-vram] Gemma4 discrete auto-budget (%s): heap=%llu MiB budget=%llu MiB "
                             "ceiling=%llu MiB used=%llu MiB tracked=%llu MiB reserve=%llu MiB -> expert_slab=%u MiB (async_prefetch=%u)\n",
                             vbi.from_ext ? "VK_EXT_memory_budget" : "tracked",
                             static_cast<unsigned long long>(vbi.heap_size_bytes >> 20),
                             static_cast<unsigned long long>(vbi.budget_bytes >> 20),
                             static_cast<unsigned long long>(safe_ceiling >> 20),
                             static_cast<unsigned long long>(vbi.usage_bytes >> 20),
                             static_cast<unsigned long long>(vbi.tracked_alloc_bytes >> 20),
                             static_cast<unsigned long long>(os_reserve >> 20),
                             mcfg.vram_expert_budget_mb,
                             mcfg.enable_async_prefetch);
            }
        }
        std::string effective_profile = opts.gmoe_profile_path;
        const std::string sidecar_profile = model_path_.empty() ? std::string() : (model_path_ + ".gmoe.profile");
        if (effective_profile.empty() && !sidecar_profile.empty()) {
            std::error_code pec;
            if (std::filesystem::is_regular_file(std::filesystem::path(sidecar_profile), pec) && !pec) {
                effective_profile = sidecar_profile;
                std::fprintf(stderr, "[strix-gemma4] Auto-loading expert routing profile: %s\n", effective_profile.c_str());
            }
        }
        if (!effective_profile.empty() && !is_q4us_profile_file(effective_profile)) {
            auto_profile_save_path_ = effective_profile;
        } else {
            auto_profile_save_path_ = sidecar_profile;
        }
        mcfg.gmoe_profile_path = effective_profile;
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
        ple_all_.assign(static_cast<size_t>(std::max(kVkMaxBatch, kMtlMaxBatch)) * total_ple, 0.0f);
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
        const size_t max_b  = static_cast<size_t>(std::max(kVkMaxBatch, kMtlMaxBatch));
        const size_t n_exp  = static_cast<size_t>(std::max(1, cfg.n_experts));
        const size_t k_cnt  = static_cast<size_t>(std::max(1, cfg.top_k));
        const size_t bk_cnt = max_b * k_cnt;
        const size_t sl_cnt = bk_cnt * size_t(3);
        moe_in_.assign(static_cast<size_t>(cfg.d_model), 0.0f);
        router_in_.assign(static_cast<size_t>(cfg.d_model), 0.0f);
        router_logits_.assign(n_exp, 0.0f);
        router_probs_.assign(n_exp, 0.0f);
        router_idx_.assign(n_exp, 0);
        moe_out_.assign(max_b * static_cast<size_t>(cfg.d_model), 0.0f);
        moe_topk_ids_.assign(bk_cnt, 0u);
        moe_topk_wts_.assign(bk_cnt, 0.0f);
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

#if STRIX_HAS_METAL && defined(__APPLE__)
    if (mtl_active_ && moe_layer_cnt > 0 && !mtl_all_moe_direct_) {
        (void)init_metal_expert_pool(opts);
    }
#endif
    cur_pos_     = 0;
    initialized_ = true;
    if (!opts.mtp_gguf_path.empty()) {
        std::string merr;
        if (!load_mtp_sidecar(opts.mtp_gguf_path, &merr)) {
            if (err) *err = merr;
            destroy();
            return false;
        }
        set_mtp_depth(opts.mtp_depth);
    }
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
    const int32_t ffn_dim        = lw.ffn_dim > 0 ? lw.ffn_dim : cfg.ffn_dim;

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
    if (opts_.modes_top_p > 0.0f && opts_.modes_top_p < 1.0f) {
        float cum = 0.0f, kept = 0.0f;
        for (int32_t k = 0; k < cfg.top_k; ++k) {
            const float wk = moe_topk_wts_[static_cast<size_t>(k)];
            if (k > 0 && cum >= opts_.modes_top_p) {
                moe_topk_wts_[static_cast<size_t>(k)] = 0.0f;
            } else {
                cum += wk;
                kept += wk;
            }
        }
        if (kept > 0.0f && kept < 1.0f) {
            const float inv_k = 1.0f / kept;
            for (int32_t k = 0; k < cfg.top_k; ++k) moe_topk_wts_[static_cast<size_t>(k)] *= inv_k;
        }
    }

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

Gemma4KvMemoryStats Gemma4Runner::kv_memory_stats() const noexcept {
    Gemma4KvMemoryStats st{};
    const Gemma4Config& cfg = weights_.cfg;
    st.sliding_window    = cfg.sliding_window;
    st.max_seq_len       = cfg.max_seq_len;
    st.kv_fp16           = cfg.kv_fp16;
    st.kv_turboquant     = (mtl_active_ && mtl_kv_tq3_) || cfg.kv_turboquant;
    st.kv_k8v3           = (mtl_active_ && mtl_kv_k8v3_);
    st.lean_attn_streamk = vk_lean_attn_active_;
#if STRIX_HAS_METAL && defined(__APPLE__)
    st.lean_attn_streamk = st.lean_attn_streamk || (mtl_active_ && ((mtl_kv_tq3_ && mp_tq_attn_streamk_.valid()) || (mtl_kv_k8v3_ && mp_k8v3_attn_streamk_.valid())));
#endif
    const uint64_t elem_bytes = cfg.kv_fp16 ? sizeof(uint16_t) : sizeof(float);
    bool any_host = false;
    for (int32_t l = 0; l < cfg.n_layers && l < static_cast<int32_t>(kv_states_.size()); ++l) {
        const Gemma4LayerWeights& lw = weights_.layers[static_cast<size_t>(l)];
        const Gemma4LayerKvState& kv = kv_states_[static_cast<size_t>(l)];
        const uint64_t naive_layer = 2ULL * static_cast<uint64_t>(cfg.max_seq_len) *
                                     static_cast<uint64_t>(kv.n_kv_heads) *
                                     static_cast<uint64_t>(kv.head_dim) * sizeof(float);
        st.naive_full_ctx_fp32_bytes += naive_layer;
        if (!kv.owns_cache) {
            ++st.shared_kv_layers;
            continue;
        }
        if (lw.is_swa) ++st.swa_layers;
        else ++st.global_layers;
        if (mtl_active_ && mtl_kv_k8v3_) {
            const uint64_t blks = static_cast<uint64_t>(kv.head_dim) / 32ULL;
            const uint64_t k_sb = (9ULL * blks) * sizeof(uint32_t);
            const uint64_t v_sb = (1ULL + 3ULL * blks) * sizeof(uint32_t);
            st.actual_kv_bytes += static_cast<uint64_t>(kv.kv_capacity) * static_cast<uint64_t>(kv.n_kv_heads) * (k_sb + v_sb);
        } else if (mtl_active_ && mtl_kv_tq3_) {
            const uint64_t slot_bytes = (1ULL + 3ULL * (static_cast<uint64_t>(kv.head_dim) / 32ULL)) * sizeof(uint32_t);
            st.actual_kv_bytes += 2ULL * static_cast<uint64_t>(kv.kv_capacity) * static_cast<uint64_t>(kv.n_kv_heads) * slot_bytes;
        } else if (cfg.kv_turboquant) {
            const uint64_t slot_bytes = static_cast<uint64_t>(Gemma4Config::tq3_slot_bytes(kv.head_dim));
            st.actual_kv_bytes += 2ULL * static_cast<uint64_t>(kv.kv_capacity) * static_cast<uint64_t>(kv.n_kv_heads) * slot_bytes;
        } else {
            const uint64_t cap_elems = static_cast<uint64_t>(kv.kv_capacity) *
                                       static_cast<uint64_t>(kv.n_kv_heads) *
                                       static_cast<uint64_t>(kv.head_dim);
            st.actual_kv_bytes += 2ULL * cap_elems * elem_bytes;
        }
        const uint64_t h_bytes = (kv.k_cache.size() + kv.v_cache.size() + kv.k_verify.size() + kv.v_verify.size()) * sizeof(float);
        st.host_kv_bytes += h_bytes;
        if (h_bytes > 0) any_host = true;
    }
    st.host_kv_released = (vk_active_ || mtl_active_) && !any_host;
    return st;
}

void Gemma4Runner::dispatch_gemma4_attn_vk(uint64_t q_bda,
                                           uint64_t k_cache_bda,
                                           uint64_t v_cache_bda,
                                           uint64_t k_verify_bda,
                                           uint64_t v_verify_bda,
                                           uint64_t out_bda,
                                           uint64_t tree_mask_bda,
                                           uint64_t node_pos_bda,
                                           uint32_t n_heads,
                                           uint32_t n_kv_heads,
                                           uint32_t head_dim,
                                           uint32_t base_pos,
                                           uint32_t batch,
                                           uint32_t sliding_window,
                                           uint32_t flags,
                                           float    attn_scale,
                                           float    softcap,
                                           uint32_t verify_node_idx,
                                           uint64_t k_mean_bda) {
#if STRIX_HAS_VULKAN
    const uint32_t total_heads = batch * n_heads;
    if (total_heads == 0u) return;

    // RDNA 3.5 Cooperative Matrix FP16 WMMA FlashAttention-2 for head_dim in {256, 512} & batch >= 16 (23.8 TFLOP/s!)
    const bool is_tree   = (flags & 1u) != 0u;
    const bool only_comm = (flags & 16u) != 0u;
    if (batch >= 16u && !is_tree && !only_comm && rt_.caps().has_coop_matrix_f16 &&
        (head_dim == 256u || head_dim == 512u)) {
        const VkComputePipeline& fw = (head_dim == 256u) ? p_gemma4_attn_flash_wmma_256_ : p_gemma4_attn_flash_wmma_512_;
        if (fw.valid()) {
            PcGemma4AttnLean pcf{};
            pcf.q_addr          = q_bda;
            pcf.k_cache_addr    = k_cache_bda;
            pcf.v_cache_addr    = v_cache_bda;
            pcf.k_verify_addr   = k_verify_bda;
            pcf.v_verify_addr   = v_verify_bda;
            pcf.out_addr        = out_bda;
            pcf.partial_ml_addr = 0ULL;
            pcf.tree_mask_addr  = 0ULL;
            pcf.node_pos_addr   = 0ULL;
            pcf.n_heads         = n_heads;
            pcf.n_kv_heads      = n_kv_heads;
            pcf.head_dim        = head_dim;
            pcf.base_pos        = base_pos;
            pcf.batch           = batch;
            pcf.sliding_window  = sliding_window;
            pcf.flags           = flags;
            pcf.n_splits        = 1u;
            pcf.attn_scale      = attn_scale;
            pcf.softcap         = softcap;
            pcf.verify_node_idx = 0u;
            pcf._pad            = 0u;
            pcf.k_mean_addr     = k_mean_bda;
            rt_.cmd_dispatch(vk_cb_, fw, &pcf, sizeof(pcf), (batch + 31u) / 32u, n_heads, 1u);
            return;
        }
    }

    // Tiled Flash-Prefill attention (Br=8, Bc=8, 8x KV reuse, 64x fewer barriers) for prefill batches >= 8
    if (batch >= 8u && !is_tree && !only_comm && head_dim <= 512u) {
        const VkComputePipeline& fp = (head_dim <= 256u) ? p_gemma4_attn_flash_256_ : p_gemma4_attn_flash_512_;
        if (fp.valid()) {
            PcGemma4AttnLean pcf{};
            pcf.q_addr          = q_bda;
            pcf.k_cache_addr    = k_cache_bda;
            pcf.v_cache_addr    = v_cache_bda;
            pcf.k_verify_addr   = k_verify_bda;
            pcf.v_verify_addr   = v_verify_bda;
            pcf.out_addr        = out_bda;
            pcf.partial_ml_addr = 0ULL;
            pcf.tree_mask_addr  = 0ULL;
            pcf.node_pos_addr   = 0ULL;
            pcf.n_heads         = n_heads;
            pcf.n_kv_heads      = n_kv_heads;
            pcf.head_dim        = head_dim;
            pcf.base_pos        = base_pos;
            pcf.batch           = batch;
            pcf.sliding_window  = sliding_window;
            pcf.flags           = flags;
            pcf.n_splits        = 1u;
            pcf.attn_scale      = attn_scale;
            pcf.softcap         = softcap;
            pcf.verify_node_idx = 0u;
            pcf._pad            = 0u;
            pcf.k_mean_addr     = k_mean_bda;
            rt_.cmd_dispatch(vk_cb_, fp, &pcf, sizeof(pcf), (batch + 7u) / 8u, n_heads, 1u);
            return;
        }
    }

    if (p_gemma4_attn_lean_.valid()) {
        const bool is_causal_stage = (flags & 8u) != 0u;
        const uint32_t eff_end = (is_tree || is_causal_stage || only_comm) ? base_pos : (base_pos + batch);
        const uint32_t eff_len = (sliding_window > 0u) ? std::min<uint32_t>(eff_end, sliding_window) : eff_end;

        constexpr uint32_t kMaxLeanTasks = 1024u;
        uint32_t n_splits = 1u;
        if (vk_lean_attn_active_ && total_heads <= kMaxLeanTasks && eff_len >= 256u) {
            const uint32_t max_sp = std::min<uint32_t>(16u, kMaxLeanTasks / total_heads);
            const uint32_t desired = std::max<uint32_t>(1u, (eff_len + 127u) / 128u);
            n_splits = std::min<uint32_t>(max_sp, desired);
            if (n_splits < 2u) n_splits = 1u;
        }

        const VkComputePipeline& lean_pipe =
            (head_dim <= 256u && p_gemma4_attn_lean_256_.valid()) ? p_gemma4_attn_lean_256_ : p_gemma4_attn_lean_;

        PcGemma4AttnLean pcl{};
        pcl.q_addr          = q_bda;
        pcl.k_cache_addr    = k_cache_bda;
        pcl.v_cache_addr    = v_cache_bda;
        pcl.k_verify_addr   = k_verify_bda;
        pcl.v_verify_addr   = v_verify_bda;
        pcl.out_addr        = (n_splits > 1u) ? vk_lean_o_.bda : out_bda;
        pcl.partial_ml_addr = (n_splits > 1u) ? vk_lean_ml_.bda : 0ULL;
        pcl.tree_mask_addr  = tree_mask_bda;
        pcl.node_pos_addr   = node_pos_bda;
        pcl.n_heads         = n_heads;
        pcl.n_kv_heads      = n_kv_heads;
        pcl.head_dim        = head_dim;
        pcl.base_pos        = base_pos;
        pcl.batch           = batch;
        pcl.sliding_window  = sliding_window;
        pcl.flags           = flags;
        pcl.n_splits        = n_splits;
        pcl.attn_scale      = attn_scale;
        pcl.softcap         = softcap;
        pcl.verify_node_idx = verify_node_idx;
        pcl._pad            = 0u;
        pcl.k_mean_addr     = k_mean_bda;
        rt_.cmd_dispatch(vk_cb_, lean_pipe, &pcl, sizeof(pcl), total_heads * n_splits, 1u, 1u);

        if (n_splits > 1u) {
            rt_.cmd_barrier_compute(vk_cb_);
            PcGemma4AttnReduce pcr{};
            pcr.partial_o_addr  = vk_lean_o_.bda;
            pcr.partial_ml_addr = vk_lean_ml_.bda;
            pcr.out_addr        = out_bda;
            pcr.total_heads     = total_heads;
            pcr.head_dim        = head_dim;
            pcr.n_splits        = n_splits;
            pcr._pad            = 0u;
            rt_.cmd_dispatch(vk_cb_, p_gemma4_attn_reduce_, &pcr, sizeof(pcr), total_heads, 1u, 1u);
        }
        return;
    }

    PcGemma4Attn pca{};
    pca.q_addr         = q_bda;
    pca.k_cache_addr   = k_cache_bda;
    pca.v_cache_addr   = v_cache_bda;
    pca.k_verify_addr  = k_verify_bda;
    pca.v_verify_addr  = v_verify_bda;
    pca.out_addr       = out_bda;
    pca.tree_mask_addr = tree_mask_bda;
    pca.node_pos_addr  = node_pos_bda;
    pca.n_heads        = n_heads;
    pca.n_kv_heads     = n_kv_heads;
    pca.head_dim       = head_dim;
    pca.base_pos       = base_pos;
    pca.batch          = batch;
    pca.sliding_window = sliding_window;
    pca.flags          = flags;
    pca.attn_scale     = attn_scale;
    pca.softcap        = softcap;
    pca._pad           = verify_node_idx;
    rt_.cmd_dispatch(vk_cb_, p_gemma4_attn_, &pca, sizeof(pca), total_heads, 1u, 1u);
#else
    (void)q_bda; (void)k_cache_bda; (void)v_cache_bda; (void)k_verify_bda; (void)v_verify_bda;
    (void)out_bda; (void)tree_mask_bda; (void)node_pos_bda; (void)n_heads; (void)n_kv_heads;
    (void)head_dim; (void)base_pos; (void)batch; (void)sliding_window; (void)flags;
    (void)attn_scale; (void)softcap; (void)verify_node_idx;
#endif
}

bool Gemma4Runner::use_q4_dp4a_for(int32_t batch, int32_t k) const noexcept {
#if STRIX_HAS_VULKAN
    // Use Wave32 INT8 DP4A for production hidden dims (k >= 512, e.g. moe_ffn=704, d_model=1536..5376);
    // keep small dims (e.g. ple_dim=256 and tiny synthetic tests) in exact FP32 where L1 already hides BW.
    if (!vk_use_q4_dp4a_ || batch <= 0 || k < 512 || (k % 32) != 0) return false;
    return static_cast<size_t>(batch) * static_cast<size_t>(k) <= vk_q8_max_elems_;
#else
    (void)batch; (void)k;
    return false;
#endif
}

bool Gemma4Runner::dispatch_quantize_q8_1_vk(VkCommandBuffer cb, uint64_t x_bda, int32_t k, int32_t batch) {
#if STRIX_HAS_VULKAN
    if (!use_q4_dp4a_for(batch, k) || x_bda == 0) return false;
    const uint32_t uk = static_cast<uint32_t>(k);
    const uint32_t ub = static_cast<uint32_t>(batch);
    const uint32_t total_blk = ub * (uk >> 5);
    const uint32_t gx = (total_blk + 31u) / 32u;
    PcQuantQ8_1 pc{x_bda, vk_q8_xq_.bda, vk_q8_xds_.bda, uk, ub};
    rt_.cmd_dispatch(cb, p_quantize_q8_1_, &pc, sizeof(pc), gx, 1u, 1u);
    return true;
#else
    (void)cb; (void)x_bda; (void)k; (void)batch;
    return false;
#endif
}

bool Gemma4Runner::dispatch_gemv_vk(VkCommandBuffer cb,
                                    GgmlType type,
                                    uint64_t w_bda,
                                    uint64_t x_bda,
                                    uint64_t y_bda,
                                    int32_t k,
                                    int32_t n,
                                    uint32_t flags,
                                    int32_t batch,
                                    bool prequant_q8,
                                    bool barrier_before_q8) {
#if STRIX_HAS_VULKAN
    if (!vk_active_ || w_bda == 0 || x_bda == 0 || y_bda == 0 || k <= 0 || n <= 0 || batch <= 0) return false;
    const uint32_t uk = static_cast<uint32_t>(k);
    const uint32_t un = static_cast<uint32_t>(n);
    const uint32_t ub_all = static_cast<uint32_t>(batch);

    // RDNA 3.5 Cooperative Matrix FP16 WMMA tiled prefill GEMM fast path (batch >= 16)
    if (batch >= 16 && rt_.caps().has_coop_matrix_f16) {
        if ((k % 32) == 0) {
            if (type == GgmlType::Q4_0 && p_gemm_wmma_q4_0_.valid()) {
                PcGemvXds pc{w_bda, x_bda, 0ULL, y_bda, uk, un, ub_all, flags};
                rt_.cmd_dispatch(cb, p_gemm_wmma_q4_0_, &pc, sizeof(pc), (ub_all + 63u) / 64u, (un + 127u) / 128u, 1u);
                return true;
            }
            if (type == GgmlType::F16 && p_gemm_wmma_f16_.valid()) {
                PcGemvNoXds pc{w_bda, x_bda, y_bda, uk, un, ub_all, flags};
                rt_.cmd_dispatch(cb, p_gemm_wmma_f16_, &pc, sizeof(pc), (ub_all + 63u) / 64u, (un + 127u) / 128u, 1u);
                return true;
            }
            if (type == GgmlType::Q8_0 && p_gemm_wmma_q8_0_.valid()) {
                PcGemvXds pc{w_bda, x_bda, 0ULL, y_bda, uk, un, ub_all, flags};
                rt_.cmd_dispatch(cb, p_gemm_wmma_q8_0_, &pc, sizeof(pc), (ub_all + 63u) / 64u, (un + 127u) / 128u, 1u);
                return true;
            }
            if (type == GgmlType::BF16 && p_gemm_wmma_bf16_.valid()) {
                PcGemvNoXds pc{w_bda, x_bda, y_bda, uk, un, ub_all, flags};
                rt_.cmd_dispatch(cb, p_gemm_wmma_bf16_, &pc, sizeof(pc), (ub_all + 63u) / 64u, (un + 63u) / 64u, 1u);
                return true;
            }
            if (type == GgmlType::F32 && p_gemm_wmma_f32_.valid()) {
                PcGemvNoXds pc{w_bda, x_bda, y_bda, uk, un, ub_all, flags};
                rt_.cmd_dispatch(cb, p_gemm_wmma_f32_, &pc, sizeof(pc), (ub_all + 63u) / 64u, (un + 63u) / 64u, 1u);
                return true;
            }
        }
        if ((k % 256) == 0) {
            const VkComputePipeline* wp = nullptr;
            switch (type) {
                case GgmlType::Q3_K: wp = &p_gemm_wmma_q3_k_; break;
                case GgmlType::Q4_K: wp = &p_gemm_wmma_q4_k_; break;
                case GgmlType::Q5_K: wp = &p_gemm_wmma_q5_k_; break;
                case GgmlType::Q6_K: wp = &p_gemm_wmma_q6_k_; break;
                default: break;
            }
            if (wp && wp->valid()) {
                PcGemvXds pc{w_bda, x_bda, 0ULL, y_bda, uk, un, ub_all, flags};
                rt_.cmd_dispatch(cb, *wp, &pc, sizeof(pc), (ub_all + 63u) / 64u, (un + 127u) / 128u, 1u);
                return true;
            }
        }
    }

    const uint32_t n_wg_4 = (un + 3u) / 4u;
    const bool use_2d = (type == GgmlType::Q4_0 || type == GgmlType::Q6_K || type == GgmlType::Q5_1);

    // PR-B Wave32 INT8 DP4A Q4_0 fast path (B=1 & B=2..15): 99+ GB/s at B=1, 76+ GB/s at B=4, exact B=1==B=4 parity!
    // Keep Q6_K LM head in exact FP32 (p_gemv_q6_k_b4_ / b8_) for 100% lossless greedy parity across all MTP depths.
    if (type == GgmlType::Q4_0 && p_gemv_q4_0_dp4a_b1_.valid() && use_q4_dp4a_for(batch, k)) {
        if (!prequant_q8) {
            if (barrier_before_q8) {
                // Barrier before overwriting shared Q8_1 scratch prevents WAR hazard if prior dispatch read it.
                rt_.cmd_barrier_compute(cb);
            }
            dispatch_quantize_q8_1_vk(cb, x_bda, k, batch);
            rt_.cmd_barrier_compute(cb);
        }
        const uint32_t gx = std::min<uint32_t>(n_wg_4, 32768u);
        const uint32_t gy = (n_wg_4 + 32767u) / 32768u;
        const size_t xq_stride  = static_cast<size_t>(k);             // 1 byte per element (uint32 = 4 elems)
        const size_t xds_stride = static_cast<size_t>(k / 32) * 8ULL; // vec2(d, sum) per 32 elems
        int32_t done = 0;
        while (done < batch) {
            const int32_t cur_b = std::min<int32_t>(8, batch - done);
            const VkComputePipeline* pipe = nullptr;
            if (cur_b == 1) {
                pipe = &p_gemv_q4_0_dp4a_b1_;
            } else if (cur_b <= 4 && p_gemv_q4_0_dp4a_b4_.valid()) {
                pipe = &p_gemv_q4_0_dp4a_b4_;
            } else if (p_gemv_q4_0_dp4a_b8_.valid()) {
                pipe = &p_gemv_q4_0_dp4a_b8_;
            }
            if (pipe && pipe->valid()) {
                const uint64_t xq_b  = vk_q8_xq_.bda  + static_cast<uint64_t>(done) * xq_stride;
                const uint64_t xds_b = vk_q8_xds_.bda + static_cast<uint64_t>(done) * xds_stride;
                const uint64_t yb    = y_bda          + static_cast<uint64_t>(done) * static_cast<uint64_t>(n) * sizeof(float);
                PcGemvXds pc{w_bda, xq_b, xds_b, yb, uk, un, static_cast<uint32_t>(cur_b), flags};
                rt_.cmd_dispatch(cb, *pipe, &pc, sizeof(pc), gx, gy, 1u);
                done += cur_b;
            } else {
                for (int32_t j = 0; j < cur_b; ++j) {
                    const uint64_t xq_j  = vk_q8_xq_.bda  + static_cast<uint64_t>(done + j) * xq_stride;
                    const uint64_t xds_j = vk_q8_xds_.bda + static_cast<uint64_t>(done + j) * xds_stride;
                    const uint64_t yj    = y_bda          + static_cast<uint64_t>(done + j) * static_cast<uint64_t>(n) * sizeof(float);
                    PcGemvXds pc{w_bda, xq_j, xds_j, yj, uk, un, 1u, flags};
                    rt_.cmd_dispatch(cb, p_gemv_q4_0_dp4a_b1_, &pc, sizeof(pc), gx, gy, 1u);
                }
                done += cur_b;
            }
        }
        return true;
    }

    auto dispatch_one = [&](int32_t b_cnt, uint64_t xb, uint64_t yb, bool use_b8) -> bool {
        const uint32_t ub = static_cast<uint32_t>(b_cnt);
        if (type == GgmlType::F32) {
            const VkComputePipeline& p = use_b8 ? p_gemv_f32_b8_ : p_gemv_f32_;
            if (!p.valid()) return false;
            PcGemvNoXds pc{w_bda, xb, yb, uk, un, ub, flags};
            rt_.cmd_dispatch(cb, p, &pc, sizeof(pc), (un + 1u) / 2u, 1u, 1u);
            return true;
        }
        if (type == GgmlType::F16) {
            const VkComputePipeline& p = use_b8 ? p_gemv_f16_b8_ : p_gemv_f16_;
            if (!p.valid()) return false;
            PcGemvNoXds pc{w_bda, xb, yb, uk, un, ub, flags};
            const uint32_t gx = std::min<uint32_t>(n_wg_4, 32768u);
            const uint32_t gy = (n_wg_4 + 32767u) / 32768u;
            rt_.cmd_dispatch(cb, p, &pc, sizeof(pc), gx, gy, 1u);
            return true;
        }
        if (type == GgmlType::BF16) {
            const VkComputePipeline& p = use_b8 ? p_gemv_bf16_b8_ : p_gemv_bf16_;
            if (!p.valid()) return false;
            PcGemvNoXds pc{w_bda, xb, yb, uk, un, ub, flags};
            rt_.cmd_dispatch(cb, p, &pc, sizeof(pc), n_wg_4, 1u, 1u);
            return true;
        }
        const VkComputePipeline* pipe = nullptr;
        switch (type) {
            case GgmlType::Q3_K: pipe = use_b8 ? &p_gemv_q3_k_b8_ : &p_gemv_q3_k_; break;
            case GgmlType::Q4_0:
                pipe = use_b8 ? ((b_cnt <= 4 && p_gemv_q4_0_b4_.valid()) ? &p_gemv_q4_0_b4_ : &p_gemv_q4_0_b8_) : &p_gemv_q4_0_;
                break;
            case GgmlType::Q4_K: pipe = use_b8 ? &p_gemv_q4_k_b8_ : &p_gemv_q4_k_; break;
            case GgmlType::Q5_1: pipe = use_b8 ? &p_gemv_q5_1_b8_ : &p_gemv_q5_1_; break;
            case GgmlType::Q5_K: pipe = use_b8 ? &p_gemv_q5_k_b8_ : &p_gemv_q5_k_; break;
            case GgmlType::Q6_K:
                pipe = use_b8 ? ((b_cnt <= 4 && p_gemv_q6_k_b4_.valid()) ? &p_gemv_q6_k_b4_ : &p_gemv_q6_k_b8_) : &p_gemv_q6_k_;
                break;
            case GgmlType::Q8_0: pipe = use_b8 ? &p_gemv_q8_0_b8_ : &p_gemv_q8_0_; break;
            default: return false;
        }
        if (!pipe->valid()) return false;
        PcGemvXds pc{w_bda, xb, 0ULL, yb, uk, un, ub, flags};
        if (use_2d) {
            const uint32_t gx = std::min<uint32_t>(n_wg_4, 32768u);
            const uint32_t gy = (n_wg_4 + 32767u) / 32768u;
            rt_.cmd_dispatch(cb, *pipe, &pc, sizeof(pc), gx, gy, 1u);
        } else {
            rt_.cmd_dispatch(cb, *pipe, &pc, sizeof(pc), n_wg_4, 1u, 1u);
        }
        return true;
    };

    if (batch == 1) {
        return dispatch_one(1, x_bda, y_bda, false);
    }

    int32_t done = 0;
    while (done < batch) {
        const int32_t cur_b = std::min<int32_t>(8, batch - done);
        const uint64_t xb = x_bda + static_cast<uint64_t>(done) * static_cast<uint64_t>(k) * sizeof(float);
        const uint64_t yb = y_bda + static_cast<uint64_t>(done) * static_cast<uint64_t>(n) * sizeof(float);
        if (cur_b == 1) {
            if (!dispatch_one(1, xb, yb, false)) return false;
            done += 1;
        } else if (dispatch_one(cur_b, xb, yb, true)) {
            done += cur_b;
        } else {
            // Safe fallback to MAX_B=1 per token if a b8 pipeline is unavailable
            for (int32_t j = 0; j < cur_b; ++j) {
                const uint64_t xj = x_bda + static_cast<uint64_t>(done + j) * static_cast<uint64_t>(k) * sizeof(float);
                const uint64_t yj = y_bda + static_cast<uint64_t>(done + j) * static_cast<uint64_t>(n) * sizeof(float);
                if (!dispatch_one(1, xj, yj, false)) return false;
            }
            done += cur_b;
        }
    }
    return true;
#else
    (void)cb; (void)type; (void)w_bda; (void)x_bda; (void)y_bda; (void)k; (void)n; (void)flags; (void)batch; (void)prequant_q8; (void)barrier_before_q8;
    return false;
#endif
}

void Gemma4Runner::reset_vulkan_kv() {
#if STRIX_HAS_VULKAN
    if (!vk_active_ || vk_cb_ == VK_NULL_HANDLE) return;
    rt_.begin_cmd(vk_cb_, true);
    auto zero_buf = [&](const VkBufferRef& ref) {
        if (!ref.valid() || ref.size == 0) return;
        const uint32_t cnt = static_cast<uint32_t>((ref.size + 3u) / sizeof(float));
        PcGemma4Ops pc{0, 0, ref.bda, 0, 0, 3u, 4u, cnt, 0, 0, 0, 0.0f, 0.0f};
        rt_.cmd_dispatch(vk_cb_, p_gemma4_ops_, &pc, sizeof(pc), (cnt + 255u) / 256u, 1u, 1u);
    };
    for (const auto& kv : kv_states_) {
        if (!kv.owns_cache) continue;
        zero_buf(kv.vk_k_cache);
        zero_buf(kv.vk_v_cache);
        zero_buf(kv.vk_k_verify);
        zero_buf(kv.vk_v_verify);
        zero_buf(kv.vk_k_mean);
    }
    rt_.cmd_barrier_compute(vk_cb_);
    rt_.end_cmd(vk_cb_);
    rt_.submit_and_wait(vk_cb_);
#endif
}

bool Gemma4Runner::commit_verify_path_vulkan(const int32_t* accept_nodes,
                                             int32_t n_accept,
                                             int32_t start_pos) {
#if STRIX_HAS_VULKAN
    if (!vk_active_ || !accept_nodes || n_accept <= 0) return false;
    uint32_t* node_dst = static_cast<uint32_t*>(vk_accept_nodes_host_.host_ptr);
    for (int32_t i = 0; i < n_accept; ++i) {
        node_dst[i] = static_cast<uint32_t>(accept_nodes[i]);
    }
    rt_.begin_cmd(vk_cb_, true);
    for (int32_t l = 0; l < weights_.cfg.n_layers; ++l) {
        const Gemma4LayerKvState& kv = kv_states_[static_cast<size_t>(l)];
        if (!kv.owns_cache) continue;
        const Gemma4LayerWeights& lw = weights_.layers[static_cast<size_t>(l)];
        const uint32_t kv_dim  = static_cast<uint32_t>(kv.n_kv_heads * kv.head_dim);
        const uint32_t swa_cap = (lw.is_swa && kv.kv_capacity > 0) ? static_cast<uint32_t>(kv.kv_capacity) : 0u;
        if (weights_.cfg.kv_turboquant && p_gemma4_tq3_pack_.valid()) {
            const uint64_t km_bda = (vk_tq3_key_centering_ && kv.vk_k_mean.valid()) ? kv.vk_k_mean.bda : 0ULL;
            PcGemma4Tq3Pack pcq{
                kv.vk_k_verify.bda, kv.vk_v_verify.bda,
                kv.vk_k_cache.bda,  kv.vk_v_cache.bda,
                vk_accept_nodes_host_.bda,
                static_cast<uint32_t>(kv.n_kv_heads),
                static_cast<uint32_t>(kv.head_dim),
                static_cast<uint32_t>(n_accept),
                swa_cap,
                static_cast<uint32_t>(start_pos),
                1u, km_bda
            };
            rt_.cmd_dispatch(vk_cb_, p_gemma4_tq3_pack_, &pcq, sizeof(pcq),
                             static_cast<uint32_t>(n_accept) * static_cast<uint32_t>(kv.n_kv_heads), 1u, 1u);
        } else {
            const uint32_t total   = static_cast<uint32_t>(n_accept) * kv_dim;
            const uint32_t commit_sub_op = weights_.cfg.kv_fp16 ? 3u : 1u;
            PcGemma4Ops pc{
                kv.vk_k_verify.bda, kv.vk_v_verify.bda,
                kv.vk_k_cache.bda,  kv.vk_v_cache.bda,
                vk_accept_nodes_host_.bda,
                2u, commit_sub_op, kv_dim, static_cast<uint32_t>(n_accept), swa_cap, static_cast<uint32_t>(start_pos),
                0.0f, 0.0f
            };
            rt_.cmd_dispatch(vk_cb_, p_gemma4_ops_, &pc, sizeof(pc), (total + 255u) / 256u, 1u, 1u);
        }
    }
    rt_.cmd_barrier_compute(vk_cb_);
    rt_.end_cmd(vk_cb_);
    rt_.submit_and_wait(vk_cb_);
    return true;
#else
    (void)accept_nodes; (void)n_accept; (void)start_pos;
    return false;
#endif
}

bool Gemma4Runner::forward_batch_vulkan(const int32_t* token_ids,
                                        const float* input_embeds,
                                        int32_t batch,
                                        int32_t base_pos,
                                        bool is_tree_verify,
                                        const uint32_t* anc_masks,
                                        const int32_t* node_pos,
                                        float* out_logits,
                                        bool compute_logits,
                                        bool logits_all_tokens) {
#if STRIX_HAS_VULKAN
    if (!vk_active_ || !initialized_ || batch <= 0 || batch > vk_max_batch_) return false;
    if ((is_tree_verify || logits_all_tokens) && batch > DraftTree::kMaxNodes) return false;
    if (!token_ids && !input_embeds) return false;
    const Gemma4Config& cfg = weights_.cfg;
    const int32_t d_model   = cfg.d_model;
    const uint32_t u_d      = static_cast<uint32_t>(d_model);
    const uint32_t u_batch  = static_cast<uint32_t>(batch);

    // 1. Populate vk_x_host_ [batch, d_model] from token IDs (scaled by sqrt(d_model)) or precomputed embeds
    float* x_host = static_cast<float*>(vk_x_host_.host_ptr);
    if (input_embeds) {
        std::memcpy(x_host, input_embeds, static_cast<size_t>(batch) * static_cast<size_t>(d_model) * sizeof(float));
    } else {
        const size_t emb_rb = ggml_row_bytes(weights_.tok_embd.type, static_cast<uint64_t>(d_model));
        const float emb_scale = std::sqrt(static_cast<float>(d_model));
        for (int32_t b = 0; b < batch; ++b) {
            const int32_t tid = token_ids[b];
            if (tid < 0 || tid >= cfg.vocab_size) return false;
            float* dst = x_host + static_cast<size_t>(b) * static_cast<size_t>(d_model);
            dequant_row(weights_.tok_embd.type,
                        weights_.tok_embd.host_ptr + static_cast<size_t>(tid) * emb_rb,
                        dst,
                        d_model);
            for (int32_t i = 0; i < d_model; ++i) dst[i] *= emb_scale;
        }
    }

    // 2. Direct PLE precomputation: GPU-accelerated Mode 0 when vk_ple_gpu_proj_ is active,
    //    only dequantizing per_layer_token_embd rows on host (~0.03 ms/tok vs ~40 ms CPU matvec!)
    const bool has_direct_ple = ple_.is_direct_token_mode() && cfg.ple_dim > 0 && vk_ple_staging_.valid();
    const size_t ple_stride   = static_cast<size_t>(cfg.n_layers) * static_cast<size_t>(cfg.ple_dim);
    const bool ple_use_gpu    = has_direct_ple && vk_ple_gpu_proj_;
    const bool ple_has_tok    = ple_use_gpu && ple_.has_direct_token_embd() &&
                                vk_ple_tok_staging_host_.valid() && vk_ple_tok_staging_.valid();
    if (has_direct_ple) {
        if (ple_use_gpu) {
            if (ple_has_tok) {
                float* tok_dst = static_cast<float*>(vk_ple_tok_staging_host_.host_ptr);
                for (int32_t b = 0; b < batch; ++b) {
                    const int32_t tid = token_ids ? token_ids[b] : -1;
                    if (!ple_.dequant_direct_token_embd_row(tid, tok_dst + static_cast<size_t>(b) * ple_stride, 1.0f)) {
                        return false;
                    }
                }
            }
        } else {
            if (ple_all_.size() < static_cast<size_t>(batch) * ple_stride) {
                ple_all_.resize(static_cast<size_t>(batch) * ple_stride);
            }
            for (int32_t b = 0; b < batch; ++b) {
                const int32_t tid = token_ids ? token_ids[b] : -1;
                const float* x0_b = x_host + static_cast<size_t>(b) * static_cast<size_t>(d_model);
                float* ple_b      = ple_all_.data() + static_cast<size_t>(b) * ple_stride;
                if (!ple_.compute_direct_token_inputs(tid, x0_b, ple_b, ple_tok_scratch_.data())) {
                    return false;
                }
            }
            std::memcpy(vk_ple_staging_.host_ptr, ple_all_.data(),
                        static_cast<size_t>(batch) * ple_stride * sizeof(float));
        }
    }

    if (is_tree_verify) {
        uint32_t* masks = static_cast<uint32_t*>(vk_tree_mask_host_.host_ptr);
        uint32_t* npos  = static_cast<uint32_t*>(vk_node_pos_host_.host_ptr);
        for (int32_t r = 0; r < batch; ++r) {
            masks[r] = anc_masks ? anc_masks[r] : 0xFFFFu;
            npos[r]  = static_cast<uint32_t>(node_pos ? node_pos[r] : (base_pos + r));
        }
    }

    auto cmd_copy = [&](const VkBufferRef& src, const VkBufferRef& dst, size_t bytes, size_t src_off = 0, size_t dst_off = 0) {
        VkBufferCopy cp{};
        cp.srcOffset = src.offset + src_off;
        cp.dstOffset = dst.offset + dst_off;
        cp.size      = bytes;
        vkCmdCopyBuffer(vk_cb_, src.buffer, dst.buffer, 1, &cp);
    };
    auto cmd_rmsnorm = [&](uint64_t x_a, uint64_t w_a, uint64_t y_a, uint64_t s_a, uint32_t dim, uint32_t b_cnt, float mul = 1.0f) {
        PcGemma4Ops pc{x_a, w_a, y_a, s_a, 0, 0u, 0u, dim, b_cnt, 0u, 0u, cfg.rms_eps, mul};
        rt_.cmd_dispatch(vk_cb_, p_gemma4_ops_, &pc, sizeof(pc), b_cnt, 1u, 1u);
    };
    auto cmd_add = [&](uint64_t a, uint64_t b, uint64_t c, uint32_t n) {
        PcGemma4Ops pc{a, b, c, 0, 0, 3u, 0u, n, 0u, 0u, 0u, 0.0f, 0.0f};
        rt_.cmd_dispatch(vk_cb_, p_gemma4_ops_, &pc, sizeof(pc), (n + 255u) / 256u, 1u, 1u);
    };
    auto cmd_scale = [&](uint64_t a, uint64_t c, uint32_t n, float s) {
        PcGemma4Ops pc{a, 0, c, 0, 0, 3u, 1u, n, 0u, 0u, 0u, s, 0.0f};
        rt_.cmd_dispatch(vk_cb_, p_gemma4_ops_, &pc, sizeof(pc), (n + 255u) / 256u, 1u, 1u);
    };
    auto cmd_zero = [&](uint64_t c, uint32_t n) {
        PcGemma4Ops pc{0, 0, c, 0, 0, 3u, 4u, n, 0u, 0u, 0u, 0.0f, 0.0f};
        rt_.cmd_dispatch(vk_cb_, p_gemma4_ops_, &pc, sizeof(pc), (n + 255u) / 256u, 1u, 1u);
    };

    const uint32_t u_bd = u_batch * u_d;
    bool deferred_swa_commit = false;

    auto flush_deferred_swa = [&]() {
        if (!deferred_swa_commit) return;
        const uint32_t scat_sub = cfg.kv_fp16 ? 2u : 0u;
        for (int32_t sl = 0; sl < cfg.n_layers; ++sl) {
            const Gemma4LayerKvState& kv = kv_states_[static_cast<size_t>(sl)];
            const Gemma4LayerWeights& lw = weights_.layers[static_cast<size_t>(sl)];
            if (!kv.owns_cache || !lw.is_swa || cfg.sliding_window <= 0) continue;
            const uint32_t total_kv_dim = static_cast<uint32_t>(kv.n_kv_heads * kv.head_dim);
            const uint32_t swa_cap = static_cast<uint32_t>(kv.kv_capacity);
            if (cfg.kv_turboquant && p_gemma4_tq3_pack_.valid()) {
                const uint64_t km_bda = (vk_tq3_key_centering_ && kv.vk_k_mean.valid()) ? kv.vk_k_mean.bda : 0ULL;
                if (km_bda != 0ULL && base_pos == 0) {
                    PcGemma4Tq3Pack pcm{
                        kv.vk_k_verify.bda, 0ULL, 0ULL, 0ULL, 0ULL,
                        static_cast<uint32_t>(kv.n_kv_heads), static_cast<uint32_t>(kv.head_dim),
                        u_batch, swa_cap, 0u, 2u, km_bda
                    };
                    rt_.cmd_dispatch(vk_cb_, p_gemma4_tq3_pack_, &pcm, sizeof(pcm),
                                     static_cast<uint32_t>(kv.n_kv_heads), 1u, 1u);
                    rt_.cmd_barrier_compute(vk_cb_);
                }
                PcGemma4Tq3Pack pcq{
                    kv.vk_k_verify.bda, kv.vk_v_verify.bda, kv.vk_k_cache.bda, kv.vk_v_cache.bda, 0ULL,
                    static_cast<uint32_t>(kv.n_kv_heads), static_cast<uint32_t>(kv.head_dim),
                    u_batch, swa_cap, static_cast<uint32_t>(base_pos), 0u, km_bda
                };
                rt_.cmd_dispatch(vk_cb_, p_gemma4_tq3_pack_, &pcq, sizeof(pcq),
                                 u_batch * static_cast<uint32_t>(kv.n_kv_heads), 1u, 1u);
            } else {
                const uint32_t total = u_batch * total_kv_dim;
                PcGemma4Ops pcs{kv.vk_k_verify.bda, kv.vk_v_verify.bda, kv.vk_k_cache.bda, kv.vk_v_cache.bda, 0,
                                2u, scat_sub, total_kv_dim, u_batch, swa_cap, static_cast<uint32_t>(base_pos), 0.0f, 0.0f};
                rt_.cmd_dispatch(vk_cb_, p_gemma4_ops_, &pcs, sizeof(pcs), (total + 255u) / 256u, 1u, 1u);
            }
        }
        rt_.cmd_barrier_compute(vk_cb_);
        deferred_swa_commit = false;
    };

    // Exact KV-shared tail pruning (e.g. Gemma 4 E4B shared_kv_layers=18):
    // Layers > last_kv_own_layer do not own any KV cache. On non-tree prefill:
    //   - If !compute_logits: flush SWA and skip all shared-KV tail layers (42.9% fewer layers!).
    //   - If compute_logits && !logits_all_tokens && batch > 1: flush SWA and collapse to last token (cur_batch=1)!
    int32_t last_kv_own_layer = -1;
    for (int32_t sl = cfg.n_layers - 1; sl >= 0; --sl) {
        if (kv_states_[static_cast<size_t>(sl)].owns_cache) {
            last_kv_own_layer = sl;
            break;
        }
    }
    const bool allow_kv_tail_prune = !is_tree_verify && (!mtp_.loaded || mtp_.is_assistant) &&
                                     last_kv_own_layer >= 0 && (last_kv_own_layer + 1 < cfg.n_layers);
    bool     collapsed_to_last = false;
    bool     pruned_tail_early = false;
    int32_t  cur_batch         = batch;
    uint32_t cur_u_batch       = u_batch;
    uint32_t cur_u_bd          = u_bd;
    int32_t  cur_base_pos      = base_pos;

    rt_.begin_cmd(vk_cb_, true);
    cmd_copy(vk_x_host_, vk_x_, static_cast<size_t>(u_bd) * sizeof(float));
    if (ple_has_tok) {
        cmd_copy(vk_ple_tok_staging_host_, vk_ple_tok_staging_,
                 static_cast<size_t>(batch) * ple_stride * sizeof(float));
    }
    rt_.cmd_barrier_transfer_to_compute(vk_cb_);

    if (ple_use_gpu) {
        const int32_t total_ple = cfg.n_layers * cfg.ple_dim;
        if (!dispatch_gemv_vk(vk_cb_, ple_.direct_model_proj().type, vk_ple_model_proj_bda_,
                              vk_x_.bda, vk_ple_staging_.bda, d_model, total_ple, 0u, batch)) {
            rt_.end_cmd(vk_cb_);
            return false;
        }
        rt_.cmd_barrier_compute(vk_cb_);
        const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(d_model));
        const float tok_scale  = std::sqrt(static_cast<float>(cfg.ple_dim)) * ple_.direct_tok_embd_scale();
        PcPleDirect pcp0{
            vk_ple_staging_.bda,
            vk_ple_proj_norm_bda_,
            ple_has_tok ? vk_ple_tok_staging_.bda : 0ULL,
            vk_ple_staging_.bda,
            0u,
            static_cast<uint32_t>(cfg.ple_dim),
            static_cast<uint32_t>(cfg.n_layers),
            0u, 0u,
            inv_sqrt_d, tok_scale, cfg.rms_eps
        };
        rt_.cmd_dispatch(vk_cb_, p_ple_direct_, &pcp0, sizeof(pcp0),
                         u_batch * static_cast<uint32_t>(cfg.n_layers), 1u, 1u);
        rt_.cmd_barrier_compute(vk_cb_);
    }

    for (int32_t l = 0; l < cfg.n_layers; ++l) {
        const Gemma4LayerWeights& lw = weights_.layers[static_cast<size_t>(l)];
        const LayerGpuBdAs& lb       = vk_layer_bdas_[static_cast<size_t>(l)];
        const uint32_t n_heads       = static_cast<uint32_t>(cfg.n_heads);
        const uint32_t head_dim      = static_cast<uint32_t>(lw.head_dim);
        const uint32_t total_q_dim   = n_heads * head_dim;
        const float    freq_base     = lw.is_swa ? cfg.rope_freq_base_swa : cfg.rope_freq_base;
        const uint32_t rope_dim      = static_cast<uint32_t>(lw.is_swa
            ? (cfg.rope_dim_swa > 0 ? cfg.rope_dim_swa : lw.head_dim)
            : (cfg.rope_dim > 0 ? cfg.rope_dim : lw.head_dim));
        const uint64_t rf_bda        = (!lw.is_swa) ? vk_rope_freqs_bda_ : 0ULL;
        const bool use_swa_staging   = (!is_tree_verify && cur_batch > 1 && lw.is_swa && cfg.sliding_window > 0);
        const bool attn_use_tree     = is_tree_verify || use_swa_staging;

        // 1. Attention pre-norm + batched Q + per-head Q-norm + RoPE
        cmd_rmsnorm(vk_x_.bda, lb.attn_norm, vk_attn_in_.bda, 0, u_d, cur_u_batch);
        rt_.cmd_barrier_compute(vk_cb_);

        const bool qkv_has_q4 = (lw.attn_q.type == GgmlType::Q4_0) ||
            (!lw.is_cross_kv_shared && (lw.attn_k.type == GgmlType::Q4_0 || (lw.attn_v.valid() && lw.attn_v.type == GgmlType::Q4_0)));
        const bool qkv_preq8 = qkv_has_q4 && (cur_batch < 16 || !rt_.caps().has_coop_matrix_f16) &&
                               dispatch_quantize_q8_1_vk(vk_cb_, vk_attn_in_.bda, d_model, cur_batch);
        if (qkv_preq8) {
            rt_.cmd_barrier_compute(vk_cb_);
        }

        dispatch_gemv_vk(vk_cb_, lw.attn_q.type, lw.attn_q.bda, vk_attn_in_.bda, vk_q_.bda,
                         d_model, static_cast<int32_t>(total_q_dim), 0u, cur_batch, qkv_preq8);
        rt_.cmd_barrier_compute(vk_cb_);

        {
            PcGemma4Ops pc{vk_q_.bda, lb.attn_q_norm, rf_bda, 0,
                           is_tree_verify ? vk_node_pos_host_.bda : 0ULL,
                           1u, 3u, head_dim, n_heads, rope_dim, static_cast<uint32_t>(cur_base_pos),
                           cfg.rms_eps, freq_base};
            rt_.cmd_dispatch(vk_cb_, p_gemma4_ops_, &pc, sizeof(pc), cur_u_batch * n_heads, 1u, 1u);
        }

        // 2. Batched K & V projections (unless cross-layer shared KV)
        int32_t kv_src_layer = l;
        if (!lw.is_cross_kv_shared) {
            const uint32_t n_kv_heads   = static_cast<uint32_t>(lw.n_kv_heads);
            const uint32_t total_kv_dim = n_kv_heads * head_dim;
            const uint32_t b_kv_dim     = cur_u_batch * total_kv_dim;

            dispatch_gemv_vk(vk_cb_, lw.attn_k.type, lw.attn_k.bda, vk_attn_in_.bda, vk_k_.bda,
                             d_model, static_cast<int32_t>(total_kv_dim), 0u, cur_batch, qkv_preq8);
            if (lw.attn_v.valid()) {
                dispatch_gemv_vk(vk_cb_, lw.attn_v.type, lw.attn_v.bda, vk_attn_in_.bda, vk_v_.bda,
                                 d_model, static_cast<int32_t>(total_kv_dim), 0u, cur_batch, qkv_preq8);
                rt_.cmd_barrier_compute(vk_cb_);
            } else {
                // Intra-layer K=V: copy raw K before K-norm & V-norm
                rt_.cmd_barrier_host_read(vk_cb_);
                cmd_copy(vk_k_, vk_v_, static_cast<size_t>(b_kv_dim) * sizeof(float));
                rt_.cmd_barrier_transfer_to_compute(vk_cb_);
            }

            {
                PcGemma4Ops pck{vk_k_.bda, lb.attn_k_norm, rf_bda, 0,
                                is_tree_verify ? vk_node_pos_host_.bda : 0ULL,
                                1u, 3u, head_dim, n_kv_heads, rope_dim, static_cast<uint32_t>(cur_base_pos),
                                cfg.rms_eps, freq_base};
                rt_.cmd_dispatch(vk_cb_, p_gemma4_ops_, &pck, sizeof(pck), cur_u_batch * n_kv_heads, 1u, 1u);
                PcGemma4Ops pcv{vk_v_.bda, 0, 0, 0, 0, 1u, 1u,
                                head_dim, n_kv_heads, 0u, 0u, cfg.rms_eps, 1.0f};
                rt_.cmd_dispatch(vk_cb_, p_gemma4_ops_, &pcv, sizeof(pcv), cur_u_batch * n_kv_heads, 1u, 1u);
            }
            rt_.cmd_barrier_compute(vk_cb_);

            const Gemma4LayerKvState& kv = kv_states_[static_cast<size_t>(l)];
            if (attn_use_tree) {
                if (use_swa_staging) deferred_swa_commit = true;
                const uint32_t ver_sub = cfg.kv_fp16 ? 4u : 0u; // round verify KV to FP16 when FP16 KV active -> exact B=1 == B=K+1 parity!
                PcGemma4Ops pcs{vk_k_.bda, vk_v_.bda, kv.vk_k_verify.bda, kv.vk_v_verify.bda, 0,
                                2u, ver_sub, total_kv_dim, cur_u_batch, 0u, 0xFFFFFFFFu, 0.0f, 0.0f};
                rt_.cmd_dispatch(vk_cb_, p_gemma4_ops_, &pcs, sizeof(pcs), (b_kv_dim + 255u) / 256u, 1u, 1u);
            } else {
                const uint32_t swa_cap = (lw.is_swa && kv.kv_capacity > 0) ? static_cast<uint32_t>(kv.kv_capacity) : 0u;
                if (cfg.kv_turboquant && p_gemma4_tq3_pack_.valid()) {
                    const uint64_t km_bda = (vk_tq3_key_centering_ && kv.vk_k_mean.valid()) ? kv.vk_k_mean.bda : 0ULL;
                    if (km_bda != 0ULL && cur_base_pos == 0) {
                        PcGemma4Tq3Pack pcm{
                            vk_k_.bda, 0ULL, 0ULL, 0ULL, 0ULL,
                            n_kv_heads, head_dim, cur_u_batch, swa_cap, 0u, 2u, km_bda
                        };
                        rt_.cmd_dispatch(vk_cb_, p_gemma4_tq3_pack_, &pcm, sizeof(pcm), n_kv_heads, 1u, 1u);
                        rt_.cmd_barrier_compute(vk_cb_);
                    }
                    PcGemma4Tq3Pack pcq{
                        vk_k_.bda, vk_v_.bda, kv.vk_k_cache.bda, kv.vk_v_cache.bda, 0ULL,
                        n_kv_heads, head_dim, cur_u_batch, swa_cap, static_cast<uint32_t>(cur_base_pos),
                        0u, km_bda
                    };
                    rt_.cmd_dispatch(vk_cb_, p_gemma4_tq3_pack_, &pcq, sizeof(pcq), cur_u_batch * n_kv_heads, 1u, 1u);
                } else {
                    const uint32_t scat_sub = cfg.kv_fp16 ? 2u : 0u;
                    PcGemma4Ops pcs{vk_k_.bda, vk_v_.bda, kv.vk_k_cache.bda, kv.vk_v_cache.bda, 0,
                                    2u, scat_sub, total_kv_dim, cur_u_batch, swa_cap, static_cast<uint32_t>(cur_base_pos), 0.0f, 0.0f};
                    rt_.cmd_dispatch(vk_cb_, p_gemma4_ops_, &pcs, sizeof(pcs), (b_kv_dim + 255u) / 256u, 1u, 1u);
                }
            }
            rt_.cmd_barrier_compute(vk_cb_);
        } else {
            kv_src_layer = lw.shared_kv_source_layer;
            rt_.cmd_barrier_compute(vk_cb_);
        }

        // 3. Parallel Batched Attention (opt-in XAttention for long global FP16 prefill, else WMMA FA-2 / LeanAttention / TQ3)
        const Gemma4LayerKvState& kv_src = kv_states_[static_cast<size_t>(kv_src_layer)];
        const uint32_t attn_flags = is_tree_verify ? 1u : (use_swa_staging ? 8u : 0u);
        const uint32_t total_t_xattn = static_cast<uint32_t>(cur_base_pos) + cur_u_batch;
        const uint32_t n_blk_xattn   = (total_t_xattn + 63u) / 64u;
        const bool use_xattn = vk_xattn_ready_ && !is_tree_verify && !lw.is_swa &&
                               cfg.kv_fp16 && !cfg.kv_turboquant &&
                               cfg.attn_logit_softcapping == 0.0f &&
                               kv_src.head_dim == static_cast<int32_t>(vk_xattn_hd_) &&
                               cur_u_batch >= 64u && (static_cast<uint32_t>(cur_base_pos) & 63u) == 0u &&
                               total_t_xattn >= 4096u && n_blk_xattn <= vk_xattn_max_n_blk_;
        if (use_xattn) {
            const uint32_t qb_off      = static_cast<uint32_t>(cur_base_pos) / 64u;
            const uint32_t n_blk_chunk = n_blk_xattn - qb_off;
            const uint32_t k_keep      = compute_xattention_k_keep(n_blk_xattn, vk_xattn_keep_);
            const uint32_t q_elems     = cur_u_batch * n_heads * vk_xattn_hd_;

            // 100% on-GPU zero-stall XAttention pipeline inside the current command buffer:
            //   1. F32 -> FP16 Q cast (eliminates 16.8 MB uncached WC CPU read!)
            //   2. Tiled antidiagonal block scorer (MODE=1)
            //   3. Deterministic on-GPU Top-K block selection (eliminates 2x submit_and_wait()!)
            //   4. KHR_coopmat WMMA sparse block-list FlashAttention-2 (scalar fallback if no coopmat)
            PcXAttnPrep pc_cast{vk_q_.bda, vk_q_fp16_.bda, q_elems, 0u, 0u, 0u, 0u, 0u};
            rt_.cmd_dispatch(vk_cb_, p_xattn_cast_, &pc_cast, sizeof(pc_cast), (q_elems + 511u) / 512u, 1u, 1u);
            rt_.cmd_barrier_compute(vk_cb_);

            PcXAttentionTiled pcx{
                vk_q_fp16_.bda, kv_src.vk_k_cache.bda, kv_src.vk_v_cache.bda,
                vk_attn_out_.bda, vk_xattn_scores_buf_.bda, vk_xattn_keep_buf_.bda,
                total_t_xattn, n_heads, static_cast<uint32_t>(kv_src.n_kv_heads),
                n_blk_xattn, k_keep, 1.0f, static_cast<uint32_t>(cur_base_pos), qb_off
            };
            rt_.cmd_dispatch(vk_cb_, p_xattn_score_, &pcx, sizeof(pcx), (n_blk_xattn + 15u) / 16u, n_blk_chunk, n_heads);
            rt_.cmd_barrier_compute(vk_cb_);

            PcXAttnPrep pc_topk{vk_xattn_scores_buf_.bda, vk_xattn_keep_buf_.bda, n_blk_xattn, n_blk_chunk, qb_off, k_keep, 0u, 0u};
            rt_.cmd_dispatch(vk_cb_, p_xattn_topk_, &pc_topk, sizeof(pc_topk), n_blk_chunk, n_heads, 1u);
            rt_.cmd_barrier_compute(vk_cb_);

            if (p_xattn_wmma_.valid()) {
                PcGemma4AttnXAttnWmma pcw{
                    vk_q_.bda, kv_src.vk_k_cache.bda, kv_src.vk_v_cache.bda,
                    vk_attn_out_.bda, vk_xattn_keep_buf_.bda,
                    n_heads, static_cast<uint32_t>(kv_src.n_kv_heads),
                    static_cast<uint32_t>(cur_base_pos), cur_u_batch,
                    n_blk_xattn, qb_off, k_keep, 1.0f, cfg.attn_logit_softcapping, 0u
                };
                rt_.cmd_dispatch(vk_cb_, p_xattn_wmma_, &pcw, sizeof(pcw), (cur_u_batch + 31u) / 32u, n_heads, 1u);
            } else {
                rt_.cmd_dispatch(vk_cb_, p_xattn_sparse_, &pcx, sizeof(pcx), (cur_u_batch + 3u) / 4u, 1u, n_heads);
            }
            ++vk_xattn_dispatches_;
        } else {
            dispatch_gemma4_attn_vk(
                vk_q_.bda,
                kv_src.vk_k_cache.bda,
                kv_src.vk_v_cache.bda,
                attn_use_tree ? kv_src.vk_k_verify.bda : 0ULL,
                attn_use_tree ? kv_src.vk_v_verify.bda : 0ULL,
                vk_attn_out_.bda,
                is_tree_verify ? vk_tree_mask_host_.bda : 0ULL,
                is_tree_verify ? vk_node_pos_host_.bda : 0ULL,
                n_heads,
                static_cast<uint32_t>(kv_src.n_kv_heads),
                static_cast<uint32_t>(kv_src.head_dim),
                static_cast<uint32_t>(cur_base_pos),
                cur_u_batch,
                (lw.is_swa && cfg.sliding_window > 0) ? static_cast<uint32_t>(cfg.sliding_window) : 0u,
                attn_flags,
                1.0f,
                cfg.attn_logit_softcapping,
                0u,
                (vk_tq3_key_centering_ && kv_src.vk_k_mean.valid()) ? kv_src.vk_k_mean.bda : 0ULL);
        }
        rt_.cmd_barrier_compute(vk_cb_);

        // 4. Batched output proj + optional post_attention_norm + residual add
        dispatch_gemv_vk(vk_cb_, lw.attn_output.type, lw.attn_output.bda, vk_attn_out_.bda, vk_attn_proj_.bda,
                         static_cast<int32_t>(total_q_dim), d_model, 0u, cur_batch, false, false);
        rt_.cmd_barrier_compute(vk_cb_);
        if (lb.attn_post_norm != 0) {
            cmd_rmsnorm(vk_attn_proj_.bda, lb.attn_post_norm, vk_attn_proj_.bda, 0, u_d, cur_u_batch);
            rt_.cmd_barrier_compute(vk_cb_);
        }
        cmd_add(vk_x_.bda, vk_attn_proj_.bda, vk_attn_res_.bda, cur_u_bd);
        rt_.cmd_barrier_compute(vk_cb_);

        // 5. Batched Dense FFN (GeLU-GLU)
        if (lw.ffn_gate.valid() && lw.ffn_up.valid() && lw.ffn_down.valid() && lw.ffn_dim > 0) {
            const uint32_t u_ffn = static_cast<uint32_t>(lw.ffn_dim);
            const uint32_t u_bf  = cur_u_batch * u_ffn;
            cmd_rmsnorm(vk_attn_res_.bda, lb.ffn_norm, vk_ffn_in_.bda, 0, u_d, cur_u_batch);
            rt_.cmd_barrier_compute(vk_cb_);
            const bool ffn_has_q4 = (lw.ffn_gate.type == GgmlType::Q4_0) || (lw.ffn_up.type == GgmlType::Q4_0);
            const bool ffn_preq8  = ffn_has_q4 && (cur_batch < 16 || !rt_.caps().has_coop_matrix_f16) &&
                                    dispatch_quantize_q8_1_vk(vk_cb_, vk_ffn_in_.bda, d_model, cur_batch);
            if (ffn_preq8) {
                rt_.cmd_barrier_compute(vk_cb_);
            }
            dispatch_gemv_vk(vk_cb_, lw.ffn_gate.type, lw.ffn_gate.bda, vk_ffn_in_.bda, vk_ffn_gate_.bda, d_model, lw.ffn_dim, 0u, cur_batch, ffn_preq8);
            dispatch_gemv_vk(vk_cb_, lw.ffn_up.type,   lw.ffn_up.bda,   vk_ffn_in_.bda, vk_ffn_up_.bda,   d_model, lw.ffn_dim, 0u, cur_batch, ffn_preq8);
            rt_.cmd_barrier_compute(vk_cb_);
            PcGeglu pcg{vk_ffn_gate_.bda, vk_ffn_up_.bda, vk_ffn_act_.bda, 0u, u_ffn, cur_u_batch, 0u};
            rt_.cmd_dispatch(vk_cb_, p_geglu_, &pcg, sizeof(pcg), (u_bf + 255u) / 256u, 1u, 1u);
            rt_.cmd_barrier_compute(vk_cb_);
            dispatch_gemv_vk(vk_cb_, lw.ffn_down.type, lw.ffn_down.bda, vk_ffn_act_.bda, vk_ffn_out_.bda, lw.ffn_dim, d_model, 0u, cur_batch, false, false);
            rt_.cmd_barrier_compute(vk_cb_);
            if (lb.ffn_post_norm_1 != 0) {
                cmd_rmsnorm(vk_ffn_out_.bda, lb.ffn_post_norm_1, vk_ffn_out_.bda, 0, u_d, cur_u_batch);
                rt_.cmd_barrier_compute(vk_cb_);
            }
        } else {
            cmd_zero(vk_ffn_out_.bda, cur_u_bd);
            rt_.cmd_barrier_compute(vk_cb_);
        }

        // 6. Optional Sparse MoE FFN (Direct GPU Q4_0 WMMA / Grouped fast path with zero CPU syncs, or Tier-0 slab cache fallback)
        if (lw.has_moe && cfg.n_experts > 0 && cfg.top_k > 0) {
            const uint64_t pre2_bda = (lb.ffn_pre_norm_2 != 0) ? lb.ffn_pre_norm_2 : lb.ffn_norm;
            const float inv_sqrt_d  = 1.0f / std::sqrt(static_cast<float>(d_model));
            cmd_rmsnorm(vk_attn_res_.bda, pre2_bda, vk_moe_in_.bda, 0, u_d, cur_u_batch, 1.0f);
            cmd_rmsnorm(vk_attn_res_.bda, 0, vk_router_in_.bda, lb.ffn_gate_inp_scale, u_d, cur_u_batch, inv_sqrt_d);
            rt_.cmd_barrier_compute(vk_cb_);
            dispatch_gemv_vk(vk_cb_, GgmlType::F32, lb.ffn_gate_inp, vk_router_in_.bda, vk_router_logits_.bda,
                             d_model, cfg.n_experts, 0u, cur_batch);
            rt_.cmd_barrier_compute(vk_cb_);
            {
                PcGemma4Ops pcr{vk_router_logits_.bda, lb.ffn_gate_inp_bias,
                                vk_topk_ids_host_.bda, vk_topk_wts_host_.bda, vk_router_probs_.bda,
                                4u, 0u, static_cast<uint32_t>(cfg.n_experts),
                                static_cast<uint32_t>(cfg.top_k), cur_u_batch, 0u, 0.0f, opts_.modes_top_p};
                rt_.cmd_dispatch(vk_cb_, p_gemma4_ops_, &pcr, sizeof(pcr), cur_u_batch, 1u, 1u);
            }

            if (lb.vk_direct_moe) {
                rt_.cmd_barrier_compute(vk_cb_);
                const uint32_t u_k     = static_cast<uint32_t>(cfg.top_k);
                const uint32_t u_n_exp = static_cast<uint32_t>(cfg.n_experts);
                const uint32_t u_mffn  = static_cast<uint32_t>(cfg.moe_ffn);
                const uint32_t u_slots = cur_u_batch * u_k;
                // Strictly gate MoE-Spec (arXiv:2602.16052) to speculative tree verify passes (never prune prompt prefill!)
                const uint32_t spec_bud = (is_tree_verify && cur_batch >= 2 && opts_.moe_spec_budget > 0)
                    ? static_cast<uint32_t>(opts_.moe_spec_budget) : 0u;

                if (lb.vk_htq2_moe && p_gemma4_moe_htq2_grp_.valid() && vk_moe_htq2_x_.valid() &&
                    vk_moe_exp_counts_.valid() && vk_moe_exp_slots_.valid() && vk_moe_active_meta_.valid()) {
                    // PR-C Direct-GPU FlatQuant Kronecker + Fused WHT-64(+Q8_1) + STRIXE2 SoA HTQ2 (2.25 bpw) Grouped MoE
                    const bool use_htq2_dp4a = p_gemma4_moe_htq2_grp_dp4a_.valid() &&
                                               use_q4_dp4a_for(cur_batch, d_model) &&
                                               use_q4_dp4a_for(cur_batch * cfg.top_k, cfg.moe_ffn);
                    const VkComputePipeline& htq2_pipe = use_htq2_dp4a ? p_gemma4_moe_htq2_grp_dp4a_ : p_gemma4_moe_htq2_grp_;
                    PcGemma4MoeHtq2Grp pch0{
                        lb.strixe2_experts_bda,
                        use_htq2_dp4a ? vk_q8_xq_.bda : vk_moe_htq2_x_.bda,
                        vk_moe_act_.bda,
                        vk_topk_ids_host_.bda,
                        vk_topk_wts_host_.bda,
                        0ULL,
                        vk_moe_exp_counts_.bda,
                        vk_moe_exp_slots_.bda,
                        lb.strixe2_exp_stride,
                        vk_moe_active_meta_.bda,
                        u_d, u_mffn, cur_u_batch, u_k, u_n_exp, static_cast<uint32_t>(vk_max_batch_), 0u, spec_bud
                    };
                    // Pass 0: Bucket-group + active compaction + opt-in MoE-Spec runs concurrently with FlatQuant/WHT-64!
                    rt_.cmd_dispatch(vk_cb_, p_gemma4_moe_htq2_grp_, &pch0, sizeof(pch0), 1u, 1u, 1u);
                    const uint32_t x_wht_blks = cur_u_batch * (u_d / 64u);
                    if (lb.strixe2_flatquant_absorbed && lb.flatquant_pl_bda != 0 && lb.flatquant_pr_bda != 0) {
                        PcFlatQuantKron pcfq{vk_moe_in_.bda, lb.flatquant_pl_bda, lb.flatquant_pr_bda,
                                             vk_moe_htq2_x_.bda, cur_u_batch, lb.flatquant_kron_m, lb.flatquant_kron_n, 0u};
                        rt_.cmd_dispatch(vk_cb_, p_flatquant_kronecker_, &pcfq, sizeof(pcfq), cur_u_batch, 1u, 1u);
                        rt_.cmd_barrier_compute(vk_cb_);
                        PcGemma4MoeHtq2Grp pcw1 = pch0;
                        pcw1.x_addr   = vk_moe_htq2_x_.bda;
                        pcw1.y_addr   = use_htq2_dp4a ? vk_q8_xq_.bda  : vk_moe_htq2_x_.bda;
                        pcw1.ids_addr = use_htq2_dp4a ? vk_q8_xds_.bda : 0ULL;
                        pcw1.K        = x_wht_blks;
                        pcw1.mode     = 3u;
                        rt_.cmd_dispatch(vk_cb_, htq2_pipe, &pcw1, sizeof(pcw1), (x_wht_blks + 3u) / 4u, 1u, 1u);
                    } else {
                        PcGemma4MoeHtq2Grp pcw1 = pch0;
                        pcw1.x_addr   = vk_moe_in_.bda;
                        pcw1.y_addr   = use_htq2_dp4a ? vk_q8_xq_.bda  : vk_moe_htq2_x_.bda;
                        pcw1.ids_addr = use_htq2_dp4a ? vk_q8_xds_.bda : 0ULL;
                        pcw1.K        = x_wht_blks;
                        pcw1.mode     = 3u;
                        rt_.cmd_dispatch(vk_cb_, htq2_pipe, &pcw1, sizeof(pcw1), (x_wht_blks + 3u) / 4u, 1u, 1u);
                    }
                    rt_.cmd_barrier_compute(vk_cb_);

                    // Pass 1: Indirect Grouped HTQ2 Gate + Up + GeLU-tanh (DP4A 1 KiB LDS LUT or FP32)
                    pch0.mode = 1u;
                    if (use_htq2_dp4a) {
                        pch0.x_addr   = vk_q8_xq_.bda;
                        pch0.ids_addr = vk_q8_xds_.bda;
                    }
                    rt_.cmd_dispatch_indirect(vk_cb_, htq2_pipe, &pch0, sizeof(pch0),
                                              vk_moe_active_meta_.buffer,
                                              static_cast<VkDeviceSize>(vk_moe_active_meta_.offset));
                    rt_.cmd_barrier_compute(vk_cb_);

                    // Pass 1b: Zero-barrier Wave32 WHT-64 (+ fused Q8_1!) on vk_moe_act_ [batch*top_k, moe_ffn]
                    const uint32_t act_wht_blks = u_slots * (u_mffn / 64u);
                    PcGemma4MoeHtq2Grp pcw2 = pch0;
                    pcw2.x_addr   = vk_moe_act_.bda;
                    pcw2.y_addr   = use_htq2_dp4a ? vk_q8_xq_.bda  : vk_moe_act_.bda;
                    pcw2.ids_addr = use_htq2_dp4a ? vk_q8_xds_.bda : 0ULL;
                    pcw2.K        = act_wht_blks;
                    pcw2.mode     = 3u;
                    rt_.cmd_dispatch(vk_cb_, htq2_pipe, &pcw2, sizeof(pcw2), (act_wht_blks + 3u) / 4u, 1u, 1u);
                    rt_.cmd_barrier_compute(vk_cb_);

                    // Pass 2: Indirect Grouped HTQ2 Down * router_wt * down_scale
                    PcGemma4MoeHtq2Grp pch2{
                        lb.strixe2_experts_bda,
                        use_htq2_dp4a ? vk_q8_xq_.bda  : vk_moe_act_.bda,
                        vk_moe_exp_out_.bda,
                        use_htq2_dp4a ? vk_q8_xds_.bda : vk_topk_ids_host_.bda,
                        vk_topk_wts_host_.bda,
                        lb.ffn_down_exps_scale,
                        vk_moe_exp_counts_.bda,
                        vk_moe_exp_slots_.bda,
                        lb.strixe2_exp_stride,
                        vk_moe_active_meta_.bda,
                        u_mffn, u_d, cur_u_batch, u_k, u_n_exp, static_cast<uint32_t>(vk_max_batch_), 2u, 0u
                    };
                    rt_.cmd_dispatch_indirect(vk_cb_, htq2_pipe, &pch2, sizeof(pch2),
                                              vk_moe_active_meta_.buffer,
                                              static_cast<VkDeviceSize>(vk_moe_active_meta_.offset + 16u));
                    rt_.cmd_barrier_compute(vk_cb_);
                } else {
                const bool fused_gu    = lw.ffn_gate_up_exps.valid();
                const uint64_t gu_half = fused_gu
                    ? static_cast<uint64_t>(cfg.moe_ffn) * ggml_row_bytes(lw.ffn_gate_up_exps.type, static_cast<uint64_t>(d_model))
                    : 0ULL;

                const bool use_moe_wmma = (cur_batch >= 16) && rt_.caps().has_coop_matrix_f16 &&
                                          p_gemma4_moe_q4_0_wmma_.valid() &&
                                          ((d_model % 32) == 0) && ((cfg.moe_ffn % 32) == 0);
                const bool use_moe_dp4a = !use_moe_wmma &&
                                          p_gemma4_moe_q4_0_grp_dp4a_.valid() &&
                                          use_q4_dp4a_for(cur_batch, d_model) &&
                                          use_q4_dp4a_for(cur_batch * cfg.top_k, cfg.moe_ffn);
                const bool use_moe_grp  = (cur_batch >= 2 || use_moe_dp4a || opts_.modes_top_p > 0.0f) &&
                                          p_gemma4_moe_q4_0_grp_.valid() &&
                                          vk_moe_exp_counts_.valid() && vk_moe_exp_slots_.valid();
                if (use_moe_grp) {
                    const bool use_indirect = !use_moe_wmma && vk_moe_active_meta_.valid();
                    const uint64_t meta_bda = use_indirect ? vk_moe_active_meta_.bda : 0ULL;
                    const VkComputePipeline& grp_pipe = use_moe_dp4a ? p_gemma4_moe_q4_0_grp_dp4a_ : p_gemma4_moe_q4_0_grp_;

                    PcGemma4MoeQ4_0Grp pcg0{
                        fused_gu ? lw.ffn_gate_up_exps.bda : lw.ffn_gate_exps.bda,
                        fused_gu ? 0ULL : lw.ffn_up_exps.bda,
                        vk_moe_in_.bda,
                        vk_moe_act_.bda,
                        vk_topk_ids_host_.bda,
                        vk_topk_wts_host_.bda,
                        0ULL,
                        vk_moe_exp_counts_.bda,
                        vk_moe_exp_slots_.bda,
                        fused_gu ? lw.gate_up_exp_stride : lw.gate_exp_stride,
                        gu_half,
                        meta_bda,
                        u_d, u_mffn, cur_u_batch, u_k, u_n_exp, static_cast<uint32_t>(vk_max_batch_), 0u, spec_bud
                    };
                    // Pass 0: GPU bucket-group topk_ids -> exp_counts / exp_slots + compact active_eids / indirect cmds
                    // Runs concurrently with quantize_q8_1(vk_moe_in_) (disjoint buffers)!
                    rt_.cmd_dispatch(vk_cb_, p_gemma4_moe_q4_0_grp_, &pcg0, sizeof(pcg0), 1u, 1u, 1u);
                    if (use_moe_dp4a) {
                        dispatch_quantize_q8_1_vk(vk_cb_, vk_moe_in_.bda, d_model, cur_batch);
                    }
                    rt_.cmd_barrier_compute(vk_cb_);

                    // Pass 1: Grouped Fused Gate + Up + GeGLU (WMMA for batch>=16, else zero-spill indirect DP4A/FP32)
                    pcg0.mode = 1u;
                    if (use_moe_dp4a) {
                        pcg0.x_addr   = vk_q8_xq_.bda;
                        pcg0.ids_addr = vk_q8_xds_.bda;
                    }
                    if (use_moe_wmma) {
                        rt_.cmd_dispatch(vk_cb_, p_gemma4_moe_q4_0_wmma_, &pcg0, sizeof(pcg0), (u_mffn + 63u) / 64u, u_n_exp, 1u);
                    } else if (use_indirect) {
                        rt_.cmd_dispatch_indirect(vk_cb_, grp_pipe, &pcg0, sizeof(pcg0),
                                                  vk_moe_active_meta_.buffer,
                                                  static_cast<VkDeviceSize>(vk_moe_active_meta_.offset));
                    } else {
                        rt_.cmd_dispatch(vk_cb_, grp_pipe, &pcg0, sizeof(pcg0), (u_mffn + 3u) / 4u, u_n_exp, 1u);
                    }
                    rt_.cmd_barrier_compute(vk_cb_);

                    if (use_moe_dp4a) {
                        dispatch_quantize_q8_1_vk(vk_cb_, vk_moe_act_.bda, cfg.moe_ffn, cur_batch * cfg.top_k);
                        rt_.cmd_barrier_compute(vk_cb_);
                    }

                    // Pass 2: Grouped Down * router_wt * down_scale (2-lanes/blk for nb32 < 32!)
                    PcGemma4MoeQ4_0Grp pcg2{
                        lw.ffn_down_exps.bda,
                        0ULL,
                        use_moe_dp4a ? vk_q8_xq_.bda : vk_moe_act_.bda,
                        vk_moe_exp_out_.bda,
                        use_moe_dp4a ? vk_q8_xds_.bda : vk_topk_ids_host_.bda,
                        vk_topk_wts_host_.bda,
                        lb.ffn_down_exps_scale,
                        vk_moe_exp_counts_.bda,
                        vk_moe_exp_slots_.bda,
                        lw.down_exp_stride,
                        0ULL,
                        meta_bda,
                        u_mffn, u_d, cur_u_batch, u_k, u_n_exp, static_cast<uint32_t>(vk_max_batch_), 2u, 0u
                    };
                    if (use_moe_wmma) {
                        rt_.cmd_dispatch(vk_cb_, p_gemma4_moe_q4_0_wmma_, &pcg2, sizeof(pcg2), (u_d + 63u) / 64u, u_n_exp, 1u);
                    } else if (use_indirect) {
                        rt_.cmd_dispatch_indirect(vk_cb_, grp_pipe, &pcg2, sizeof(pcg2),
                                                  vk_moe_active_meta_.buffer,
                                                  static_cast<VkDeviceSize>(vk_moe_active_meta_.offset + 16u));
                    } else {
                        rt_.cmd_dispatch(vk_cb_, grp_pipe, &pcg2, sizeof(pcg2), (u_d + 3u) / 4u, u_n_exp, 1u);
                    }
                    rt_.cmd_barrier_compute(vk_cb_);
                } else {
                    // Single-token decode fast path: 2x-unrolled per-slot Q4_0 MoE
                    PcGemma4MoeQ4_0 pc0{
                        fused_gu ? lw.ffn_gate_up_exps.bda : lw.ffn_gate_exps.bda,
                        fused_gu ? 0ULL : lw.ffn_up_exps.bda,
                        vk_moe_in_.bda,
                        vk_moe_act_.bda,
                        vk_topk_ids_host_.bda,
                        vk_topk_wts_host_.bda,
                        0ULL,
                        fused_gu ? lw.gate_up_exp_stride : lw.gate_exp_stride,
                        gu_half,
                        u_d, u_mffn, u_k, u_n_exp, 0u, 0u
                    };
                    rt_.cmd_dispatch(vk_cb_, p_gemma4_moe_q4_0_, &pc0, sizeof(pc0), (u_mffn + 3u) / 4u, u_slots, 1u);
                    rt_.cmd_barrier_compute(vk_cb_);

                    PcGemma4MoeQ4_0 pc1{
                        lw.ffn_down_exps.bda,
                        0ULL,
                        vk_moe_act_.bda,
                        vk_moe_exp_out_.bda,
                        vk_topk_ids_host_.bda,
                        vk_topk_wts_host_.bda,
                        lb.ffn_down_exps_scale,
                        lw.down_exp_stride,
                        0ULL,
                        u_mffn, u_d, u_k, u_n_exp, 1u, 0u
                    };
                    rt_.cmd_dispatch(vk_cb_, p_gemma4_moe_q4_0_, &pc1, sizeof(pc1), (u_d + 3u) / 4u, u_slots, 1u);
                    rt_.cmd_barrier_compute(vk_cb_);
                }

                } // end Q4_0 direct MoE branch

                // Pass 3: Reduce top_k slots -> moe_out [cur_batch, d_model] (b_addr = wts skips MoDES/MoE-Spec pruned slots!)
                PcGemma4Ops pc_comb{vk_moe_exp_out_.bda, vk_topk_wts_host_.bda, vk_moe_out_.bda, 0, 0,
                                    5u, 0u, u_d, cur_u_batch, u_k, 0u, 0.0f, 0.0f};
                rt_.cmd_dispatch(vk_cb_, p_gemma4_ops_, &pc_comb, sizeof(pc_comb), (cur_u_bd + 255u) / 256u, 1u, 1u);
                rt_.cmd_barrier_compute(vk_cb_);
            } else {
                rt_.cmd_barrier_host_read(vk_cb_);
                cmd_copy(vk_moe_in_, vk_moe_in_host_, static_cast<size_t>(cur_u_bd) * sizeof(float));
                rt_.cmd_barrier_host_read(vk_cb_);
                rt_.end_cmd(vk_cb_);
                rt_.submit_and_wait(vk_cb_);

                const uint32_t* tk_ids = static_cast<const uint32_t*>(vk_topk_ids_host_.host_ptr);
                const float*    tk_wts = static_cast<const float*>(vk_topk_wts_host_.host_ptr);
                const uint32_t  u_layer = static_cast<uint32_t>(l);
                const uint32_t  u_k     = static_cast<uint32_t>(cfg.top_k);
                const uint32_t  u_n_exp = static_cast<uint32_t>(cfg.n_experts);
                const bool      fused_gu = lw.ffn_gate_up_exps.valid();
                const uint32_t  n_parts  = fused_gu ? 2u : 3u;

                // Group active (tok, weight) pairs by unique expert ID for batched GPU GEMV
                struct ExpAssign { int32_t tok; float wt; };
                struct UniqueExp { uint32_t eid; std::vector<ExpAssign> assigns; };
                std::vector<UniqueExp> unique_exps;
                unique_exps.reserve(static_cast<size_t>(cur_batch) * static_cast<size_t>(u_k));

                for (int32_t b = 0; b < cur_batch; ++b) {
                    for (uint32_t k = 0; k < u_k; ++k) {
                        const size_t flat = static_cast<size_t>(b) * u_k + k;
                        const uint32_t eid = tk_ids[flat];
                        const float    ewt = tk_wts[flat];
                        if (ewt <= 0.0f) continue;
                        size_t idx = unique_exps.size();
                        for (size_t u = 0; u < unique_exps.size(); ++u) {
                            if (unique_exps[u].eid == eid) { idx = u; break; }
                        }
                        if (idx == unique_exps.size()) {
                            unique_exps.push_back(UniqueExp{eid, {}});
                        }
                        unique_exps[idx].assigns.push_back(ExpAssign{b, ewt});
                    }
                }

                const uint32_t total_slices = static_cast<uint32_t>(unique_exps.size()) * n_parts;
                if (moe_slice_ids_.size() < total_slices) {
                    moe_slice_ids_.resize(total_slices);
                    moe_resolved_slots_.resize(total_slices);
                    moe_miss_indices_.resize(total_slices);
                }
                for (size_t u = 0; u < unique_exps.size(); ++u) {
                    const uint32_t eid = unique_exps[u].eid;
                    moe_slice_ids_[u * n_parts + 0u] = eid;
                    if (fused_gu) {
                        moe_slice_ids_[u * 2u + 1u] = u_n_exp + eid;
                    } else {
                        moe_slice_ids_[u * 3u + 1u] = u_n_exp + eid;
                        moe_slice_ids_[u * 3u + 2u] = 2u * u_n_exp + eid;
                    }
                }
                if (total_slices > 0) {
                    if (expert_mem_.config().enable_async_prefetch != 0u) {
                        expert_mem_.prefetch_experts(u_layer, moe_slice_ids_.data(), total_slices);
                    } else {
                        expert_mem_.record_profile_activations(u_layer, moe_slice_ids_.data(), total_slices);
                    }
                    std::fill_n(moe_resolved_slots_.data(), total_slices, UINT32_MAX);
                    std::fill_n(moe_miss_indices_.data(), total_slices, 0u);
                    uint32_t miss_count = 0;
                    expert_mem_.wait_and_resolve(u_layer, moe_slice_ids_.data(), total_slices,
                                                 moe_resolved_slots_.data(), moe_miss_indices_.data(), &miss_count);
                    for (uint32_t i = 0; i < total_slices; ++i) {
                        if (moe_resolved_slots_[i] == UINT32_MAX) {
                            const uint32_t promoted = expert_mem_.admit_and_promote_to_tier0(
                                ExpertKey::make(u_layer, moe_slice_ids_[i]), nullptr, /*pin_on_success=*/true);
                            if (promoted != UINT32_MAX) {
                                moe_resolved_slots_[i] = promoted;
                            }
                        }
                    }
                }

                std::fill_n(moe_out_.data(), static_cast<size_t>(cur_u_bd), 0.0f);
                const float* moe_in_cpu = static_cast<const float*>(vk_moe_in_host_.host_ptr);

                const size_t gu_half_bytes = fused_gu
                    ? static_cast<size_t>(cfg.moe_ffn) * ggml_row_bytes(lw.ffn_gate_up_exps.type, static_cast<uint64_t>(d_model))
                    : 0u;
                const uint32_t u_mffn = static_cast<uint32_t>(cfg.moe_ffn);
                const size_t d_row_bytes = static_cast<size_t>(d_model) * sizeof(float);

                // Partition GPU-hit experts vs CPU-miss experts so we can overlap GPU dispatch
                // asynchronously with concurrent CPU miss execution (bit-exact IEEE-754 addition!).
                std::vector<size_t> cpu_miss_u;
                bool any_gpu_hit = false;

                rt_.begin_cmd(vk_cb_, true);
                cmd_zero(vk_moe_out_.bda, cur_u_bd);
                rt_.cmd_barrier_compute(vk_cb_);

                for (size_t u = 0; u < unique_exps.size(); ++u) {
                    const uint32_t eid = unique_exps[u].eid;
                    const auto& assigns = unique_exps[u].assigns;
                    const uint32_t s0 = moe_resolved_slots_[u * n_parts + 0u];
                    const uint32_t s1 = moe_resolved_slots_[u * n_parts + 1u];
                    const uint32_t s2 = fused_gu ? UINT32_MAX : moe_resolved_slots_[u * 3u + 2u];
                    const uint64_t bda0 = (s0 != UINT32_MAX) ? expert_mem_.slot_bda(s0) : 0ULL;
                    const uint64_t bda1 = (s1 != UINT32_MAX) ? expert_mem_.slot_bda(s1) : 0ULL;
                    const uint64_t bda2 = fused_gu ? bda1 : ((s2 != UINT32_MAX) ? expert_mem_.slot_bda(s2) : 0ULL);

                    const bool gpu_hit = (bda0 != 0ULL) && (bda2 != 0ULL) && (fused_gu || bda1 != 0ULL);
                    if (gpu_hit) {
                        any_gpu_hit = true;
                        const uint64_t g_bda = bda0;
                        const uint64_t u_bda = fused_gu ? (bda0 + gu_half_bytes) : bda1;
                        const uint64_t d_bda = bda2;
                        const GgmlType g_type = fused_gu ? lw.ffn_gate_up_exps.type : lw.ffn_gate_exps.type;
                        const GgmlType u_type = fused_gu ? lw.ffn_gate_up_exps.type : lw.ffn_up_exps.type;
                        const float exp_scale = (!lw.ffn_down_exps_scale.empty() && eid < lw.ffn_down_exps_scale.size())
                            ? lw.ffn_down_exps_scale[eid] : 1.0f;

                        const int32_t cnt = static_cast<int32_t>(assigns.size());
                        const uint64_t in_bda = (cnt == 1)
                            ? (vk_moe_in_.bda + static_cast<uint64_t>(assigns[0].tok) * d_row_bytes)
                            : vk_moe_batch_in_.bda;
                        if (cnt > 1) {
                            rt_.cmd_barrier_host_read(vk_cb_);
                            for (int32_t j = 0; j < cnt; ++j) {
                                cmd_copy(vk_moe_in_, vk_moe_batch_in_, d_row_bytes,
                                         static_cast<size_t>(assigns[j].tok) * d_row_bytes,
                                         static_cast<size_t>(j) * d_row_bytes);
                            }
                            rt_.cmd_barrier_transfer_to_compute(vk_cb_);
                        }
                        dispatch_gemv_vk(vk_cb_, g_type, g_bda, in_bda, vk_moe_sg_.bda, d_model, cfg.moe_ffn, 0u, cnt);
                        dispatch_gemv_vk(vk_cb_, u_type, u_bda, in_bda, vk_moe_su_.bda, d_model, cfg.moe_ffn, 0u, cnt);
                        rt_.cmd_barrier_compute(vk_cb_);
                        PcGeglu pcge{vk_moe_sg_.bda, vk_moe_su_.bda, vk_moe_act_.bda, 0u, u_mffn, static_cast<uint32_t>(cnt), 0u};
                        rt_.cmd_dispatch(vk_cb_, p_geglu_, &pcge, sizeof(pcge), (static_cast<uint32_t>(cnt) * u_mffn + 255u) / 256u, 1u, 1u);
                        rt_.cmd_barrier_compute(vk_cb_);
                        dispatch_gemv_vk(vk_cb_, lw.ffn_down_exps.type, d_bda, vk_moe_act_.bda, vk_moe_exp_out_.bda, cfg.moe_ffn, d_model, 0u, cnt);
                        rt_.cmd_barrier_compute(vk_cb_);
                        for (int32_t j = 0; j < cnt; ++j) {
                            const uint64_t src_j = vk_moe_exp_out_.bda + static_cast<uint64_t>(j) * d_row_bytes;
                            const uint64_t dst_j = vk_moe_out_.bda + static_cast<uint64_t>(assigns[j].tok) * d_row_bytes;
                            PcGemma4Ops pcacc{src_j, 0, dst_j, 0, 0, 3u, 3u, u_d, 0, 0, 0, assigns[j].wt * exp_scale, 0.0f};
                            rt_.cmd_dispatch(vk_cb_, p_gemma4_ops_, &pcacc, sizeof(pcacc), (u_d + 255u) / 256u, 1u, 1u);
                        }
                        rt_.cmd_barrier_compute(vk_cb_);
                    } else {
                        cpu_miss_u.push_back(u);
                    }
                }

                const bool any_cpu_expert = !cpu_miss_u.empty();
                const bool overlap_vk_cpu = any_cpu_expert && any_gpu_hit && (vk_moe_fence_ != VK_NULL_HANDLE);
                if (overlap_vk_cpu) {
                    rt_.end_cmd(vk_cb_);
                    rt_.submit_async(vk_cb_, vk_moe_fence_);
                }

                for (size_t u : cpu_miss_u) {
                    const uint32_t eid = unique_exps[u].eid;
                    const auto& assigns = unique_exps[u].assigns;
                    const uint32_t s0 = moe_resolved_slots_[u * n_parts + 0u];
                    const uint32_t s1 = moe_resolved_slots_[u * n_parts + 1u];
                    const uint32_t s2 = fused_gu ? UINT32_MAX : moe_resolved_slots_[u * 3u + 2u];
                    const uint8_t* gu_p = (s0 != UINT32_MAX && expert_mem_.slot_host_ptr(s0))
                        ? static_cast<const uint8_t*>(expert_mem_.slot_host_ptr(s0))
                        : expert_mem_.acquire_host_slice(ExpertKey::make(u_layer, moe_slice_ids_[u * n_parts + 0u]), moe_scr_g_);
                    const uint8_t* up_p = fused_gu ? nullptr
                        : ((s1 != UINT32_MAX && expert_mem_.slot_host_ptr(s1))
                            ? static_cast<const uint8_t*>(expert_mem_.slot_host_ptr(s1))
                            : expert_mem_.acquire_host_slice(ExpertKey::make(u_layer, moe_slice_ids_[u * 3u + 1u]), moe_scr_u_));
                    const uint32_t d_slot = fused_gu ? s1 : s2;
                    const uint8_t* dn_p = (d_slot != UINT32_MAX && expert_mem_.slot_host_ptr(d_slot))
                        ? static_cast<const uint8_t*>(expert_mem_.slot_host_ptr(d_slot))
                        : expert_mem_.acquire_host_slice(ExpertKey::make(u_layer, moe_slice_ids_[u * n_parts + (fused_gu ? 1u : 2u)]), moe_scr_d_);
                    for (const ExpAssign& a : assigns) {
                        execute_single_gemma4_expert_cpu(lw, d_model, cfg.moe_ffn, eid, a.wt,
                                                         moe_in_cpu + static_cast<size_t>(a.tok) * static_cast<size_t>(d_model),
                                                         gu_p, up_p, dn_p,
                                                         moe_out_.data() + static_cast<size_t>(a.tok) * static_cast<size_t>(d_model),
                                                         moe_sg_, moe_su_, dequant_tmp_);
                    }
                }

                if (overlap_vk_cpu) {
                    rt_.wait_fence(vk_moe_fence_);
                    rt_.begin_cmd(vk_cb_, true);
                    rt_.cmd_barrier_transfer_to_compute(vk_cb_);
                }
                if (total_slices > 0) {
                    expert_mem_.release_pins(u_layer, moe_slice_ids_.data(), total_slices);
                }

                if (any_cpu_expert) {
                    std::memcpy(vk_moe_out_host_.host_ptr, moe_out_.data(), static_cast<size_t>(cur_u_bd) * sizeof(float));
                    rt_.cmd_barrier_transfer_to_compute(vk_cb_);
                    cmd_add(vk_moe_out_.bda, vk_moe_out_host_.bda, vk_moe_out_.bda, cur_u_bd);
                    rt_.cmd_barrier_compute(vk_cb_);
                }
            }
            if (lb.ffn_post_norm_2 != 0) {
                cmd_rmsnorm(vk_moe_out_.bda, lb.ffn_post_norm_2, vk_moe_out_.bda, 0, u_d, cur_u_batch);
                rt_.cmd_barrier_compute(vk_cb_);
            }
            cmd_add(vk_ffn_out_.bda, vk_moe_out_.bda, vk_ffn_combined_.bda, cur_u_bd);
            rt_.cmd_barrier_compute(vk_cb_);
        } else {
            rt_.cmd_barrier_host_read(vk_cb_);
            cmd_copy(vk_ffn_out_, vk_ffn_combined_, static_cast<size_t>(cur_u_bd) * sizeof(float));
            rt_.cmd_barrier_transfer_to_compute(vk_cb_);
        }

        if (lb.ffn_post_norm != 0) {
            cmd_rmsnorm(vk_ffn_combined_.bda, lb.ffn_post_norm, vk_ffn_combined_.bda, 0, u_d, cur_u_batch);
            rt_.cmd_barrier_compute(vk_cb_);
        }
        cmd_add(vk_attn_res_.bda, vk_ffn_combined_.bda, vk_x_.bda, cur_u_bd);
        rt_.cmd_barrier_compute(vk_cb_);

        // 7. Optional Batched Direct-PLE residual injection
        if (has_direct_ple) {
            if (const DirectPleLayerWeights* dpl = ple_.direct_layer(l)) {
                const uint32_t u_ple = static_cast<uint32_t>(cfg.ple_dim);
                dispatch_gemv_vk(vk_cb_, dpl->inp_gate.type, dpl->inp_gate.bda, vk_x_.bda, vk_ple_gate_.bda, d_model, cfg.ple_dim, 0u, cur_batch);
                rt_.cmd_barrier_compute(vk_cb_);
                PcPleDirect pcp1{vk_ple_gate_.bda, vk_ple_staging_.bda, vk_ple_gate_.bda, 0,
                                 1u, u_ple, cur_u_batch, static_cast<uint32_t>(l), static_cast<uint32_t>(cfg.n_layers),
                                 0.0f, 0.0f, cfg.rms_eps};
                rt_.cmd_dispatch(vk_cb_, p_ple_direct_, &pcp1, sizeof(pcp1), (cur_u_batch * u_ple + 255u) / 256u, 1u, 1u);
                rt_.cmd_barrier_compute(vk_cb_);
                dispatch_gemv_vk(vk_cb_, dpl->proj.type, dpl->proj.bda, vk_ple_gate_.bda, vk_ple_proj_.bda, cfg.ple_dim, d_model, 0u, cur_batch);
                rt_.cmd_barrier_compute(vk_cb_);
                PcPleDirect pcp2{vk_ple_proj_.bda, lb.ple_post_norm, vk_x_.bda, 0,
                                 2u, u_d, cur_u_batch, 0u, 0u,
                                 1.0f, 0.0f, cfg.rms_eps};
                rt_.cmd_dispatch(vk_cb_, p_ple_direct_, &pcp2, sizeof(pcp2), cur_u_batch, 1u, 1u);
                rt_.cmd_barrier_compute(vk_cb_);
            }
        }

        if (lw.has_output_scale) {
            cmd_scale(vk_x_.bda, vk_x_.bda, cur_u_bd, lw.output_scale);
            rt_.cmd_barrier_compute(vk_cb_);
        }

        // Exact KV-shared tail pruning after the last KV-owning layer
        if (allow_kv_tail_prune && l == last_kv_own_layer) {
            flush_deferred_swa();
            if (!compute_logits) {
                pruned_tail_early = true;
                break;
            }
            if (!logits_all_tokens && cur_batch > 1) {
                const uint64_t x_row_bytes = static_cast<uint64_t>(d_model) * sizeof(float);
                cmd_scale(vk_x_.bda + static_cast<uint64_t>(cur_batch - 1) * x_row_bytes,
                          vk_x_.bda, u_d, 1.0f);
                if (has_direct_ple) {
                    const uint64_t ple_row_bytes = static_cast<uint64_t>(ple_stride) * sizeof(float);
                    cmd_scale(vk_ple_staging_.bda + static_cast<uint64_t>(cur_batch - 1) * ple_row_bytes,
                              vk_ple_staging_.bda, static_cast<uint32_t>(ple_stride), 1.0f);
                }
                rt_.cmd_barrier_compute(vk_cb_);
                cur_base_pos      = base_pos + cur_batch - 1;
                cur_batch         = 1;
                cur_u_batch       = 1u;
                cur_u_bd          = u_d;
                collapsed_to_last = true;
            }
        }

        // Flush large prefill passes periodically so deep models (31B / 26B) stay well below 2s GPU TDR.
        // Never flush small speculative verify batches (cur_batch < 16 take ~50 ms and would incur 3 extra CPU-GPU stalls).
        const int32_t tdr_cadence = (cur_batch >= 64) ? 4 : (lb.vk_direct_moe ? 8 : 4);
        if (cur_batch >= 16 && (!lw.has_moe || lb.vk_direct_moe) && ((l + 1) % tdr_cadence == 0) && (l + 1) < cfg.n_layers) {
            rt_.end_cmd(vk_cb_);
            rt_.submit_and_wait(vk_cb_);
            rt_.begin_cmd(vk_cb_, true);
        }
    }

    // Commit staged SWA prefill KV into ring buffers after all layers (including cross-layer shared SWA) complete
    flush_deferred_swa();

    // 8. Final norm + LM head + optional final_logit_softcapping
    const int32_t logit_rows = logits_all_tokens ? batch : 1;
    const bool capture_mtp   = mtp_.loaded && !pruned_tail_early;
    const bool mtp_norm_all  = capture_mtp && mtp_.use_post_norm_hidden;
    if (mtp_norm_all) {
        cmd_rmsnorm(vk_x_.bda, vk_output_norm_bda_, vk_out_norm_.bda, 0, u_d, cur_u_batch);
        rt_.cmd_barrier_compute(vk_cb_);
    }
    if (compute_logits) {
        const uint64_t x_last_off = (logits_all_tokens || collapsed_to_last)
            ? 0ULL
            : (static_cast<uint64_t>(batch - 1) * static_cast<uint64_t>(d_model) * sizeof(float));
        const uint32_t u_lr = static_cast<uint32_t>(logit_rows);
        const uint32_t u_lv = u_lr * static_cast<uint32_t>(cfg.vocab_size);
        if (!mtp_norm_all) {
            cmd_rmsnorm(vk_x_.bda + x_last_off, vk_output_norm_bda_, vk_out_norm_.bda, 0, u_d, u_lr);
            rt_.cmd_barrier_compute(vk_cb_);
        }
        const uint64_t lm_in_bda = mtp_norm_all ? (vk_out_norm_.bda + x_last_off) : vk_out_norm_.bda;
        dispatch_gemv_vk(vk_cb_, weights_.output.type, weights_.output.bda, lm_in_bda, vk_logits_.bda,
                         d_model, cfg.vocab_size, 0u, logit_rows, false, false);
        rt_.cmd_barrier_compute(vk_cb_);
        if (cfg.final_logit_softcapping > 0.0f) {
            PcGemma4Ops pcs{vk_logits_.bda, 0, vk_logits_.bda, 0, 0, 3u, 2u, u_lv, 0, 0, 0,
                            cfg.final_logit_softcapping, 0.0f};
            rt_.cmd_dispatch(vk_cb_, p_gemma4_ops_, &pcs, sizeof(pcs), (u_lv + 255u) / 256u, 1u, 1u);
            rt_.cmd_barrier_compute(vk_cb_);
        }
        rt_.cmd_barrier_host_read(vk_cb_);
        cmd_copy(vk_logits_, vk_logits_host_, static_cast<size_t>(u_lv) * sizeof(float));
        if (capture_mtp) {
            cmd_copy(mtp_.use_post_norm_hidden ? vk_out_norm_ : vk_x_, vk_x_host_,
                     static_cast<size_t>(cur_u_bd) * sizeof(float));
        }
        rt_.cmd_barrier_host_read(vk_cb_);
    } else if (capture_mtp) {
        rt_.cmd_barrier_host_read(vk_cb_);
        cmd_copy(mtp_.use_post_norm_hidden ? vk_out_norm_ : vk_x_, vk_x_host_,
                 static_cast<size_t>(cur_u_bd) * sizeof(float));
        rt_.cmd_barrier_host_read(vk_cb_);
    }

    rt_.end_cmd(vk_cb_);
    rt_.submit_and_wait(vk_cb_);

    if (capture_mtp) {
        const float* h_src = static_cast<const float*>(vk_x_host_.host_ptr);
        if (is_tree_verify) {
            std::memcpy(mtp_.last_verify_hidden.data(), h_src, static_cast<size_t>(u_bd) * sizeof(float));
        } else if (token_ids) {
            if (collapsed_to_last) {
                const int32_t p = base_pos + batch - 1;
                if (p >= 0 && p < cfg.max_seq_len) {
                    mtp_.committed_toks[static_cast<size_t>(p)] = token_ids[batch - 1];
                    std::memcpy(mtp_.trunk_h_hist.data() + static_cast<size_t>(p) * d_model,
                                h_src,
                                static_cast<size_t>(d_model) * sizeof(float));
                }
            } else {
                for (int32_t b = 0; b < batch; ++b) {
                    const int32_t p = base_pos + b;
                    if (p >= 0 && p < cfg.max_seq_len) {
                        mtp_.committed_toks[static_cast<size_t>(p)] = token_ids[b];
                        std::memcpy(mtp_.trunk_h_hist.data() + static_cast<size_t>(p) * d_model,
                                    h_src + static_cast<size_t>(b) * d_model,
                                    static_cast<size_t>(d_model) * sizeof(float));
                    }
                }
            }
        }
    }

    if (compute_logits) {
        const size_t copy_bytes = static_cast<size_t>(logit_rows) * static_cast<size_t>(cfg.vocab_size) * sizeof(float);
        float* dst_logits = out_logits ? out_logits : logits_buf_.data();
        std::memcpy(dst_logits, vk_logits_host_.host_ptr, copy_bytes);
        if (!is_tree_verify && logit_rows == 1 && out_logits && out_logits != logits_buf_.data() &&
            logits_buf_.size() >= static_cast<size_t>(cfg.vocab_size)) {
            std::memcpy(logits_buf_.data(), out_logits, static_cast<size_t>(cfg.vocab_size) * sizeof(float));
        }
    }

    if (!is_tree_verify && (base_pos + batch) > cur_pos_) {
        cur_pos_ = base_pos + batch;
    }
    return true;
#else
    (void)token_ids; (void)input_embeds; (void)batch; (void)base_pos; (void)is_tree_verify;
    (void)anc_masks; (void)node_pos; (void)out_logits; (void)compute_logits; (void)logits_all_tokens;
    return false;
#endif
}

bool Gemma4Runner::forward_token_vulkan(int32_t token_id,
                                        int32_t q_pos,
                                        bool is_verify_node,
                                        int32_t verify_node_idx,
                                        int32_t verify_base_pos,
                                        uint32_t verify_anc_mask,
                                        const int32_t* verify_node_pos,
                                        float* out_logits,
                                        bool compute_logits) {
#if STRIX_HAS_VULKAN
    if (!vk_active_ || !initialized_) return false;
    if (is_verify_node && verify_node_idx != 0) {
        return false; // Multi-node verify routes through forward_batch_vulkan()
    }
    return forward_batch_vulkan(&token_id, nullptr, 1,
                                is_verify_node ? verify_base_pos : q_pos,
                                is_verify_node,
                                is_verify_node ? &verify_anc_mask : nullptr,
                                is_verify_node ? verify_node_pos : nullptr,
                                out_logits, compute_logits, is_verify_node);
#else
    (void)token_id; (void)q_pos; (void)is_verify_node; (void)verify_node_idx;
    (void)verify_base_pos; (void)verify_anc_mask; (void)verify_node_pos;
    (void)out_logits; (void)compute_logits;
    return false;
#endif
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
    if (vk_active_) {
        return forward_token_vulkan(token_id, q_pos, is_verify_node, verify_node_idx,
                                    verify_base_pos, verify_anc_mask, verify_node_pos,
                                    out_logits, compute_logits);
    }
#if STRIX_HAS_METAL && defined(__APPLE__)
    if (mtl_active_ && (!is_verify_node || verify_node_idx == 0)) {
        return forward_batch_metal(&token_id, nullptr, 1,
                                   is_verify_node ? verify_base_pos : q_pos,
                                   is_verify_node,
                                   is_verify_node ? &verify_anc_mask : nullptr,
                                   is_verify_node ? verify_node_pos : nullptr,
                                   out_logits, compute_logits, is_verify_node);
    }
#endif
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
    if (compute_logits || (mtp_.loaded && mtp_.use_post_norm_hidden)) {
        rms_norm(x_.data(), weights_.output_norm.data(), out_norm_.data(), d_model, cfg.rms_eps);
    }
    if (mtp_.loaded) {
        const float* h_src = mtp_.use_post_norm_hidden ? out_norm_.data() : x_.data();
        if (is_verify_node) {
            if (verify_node_idx >= 0 && verify_node_idx < DraftTree::kMaxNodes) {
                std::memcpy(mtp_.last_verify_hidden.data() + static_cast<size_t>(verify_node_idx) * d_model,
                            h_src, static_cast<size_t>(d_model) * sizeof(float));
            }
        } else if (q_pos >= 0 && q_pos < cfg.max_seq_len) {
            mtp_.committed_toks[static_cast<size_t>(q_pos)] = token_id;
            std::memcpy(mtp_.trunk_h_hist.data() + static_cast<size_t>(q_pos) * d_model,
                        h_src, static_cast<size_t>(d_model) * sizeof(float));
        }
    }
    if (compute_logits) {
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

#if STRIX_HAS_VULKAN
    if (vk_active_ && n_tokens > 1) {
        int32_t max_chunk = vk_max_batch_;
        if (weights_.cfg.sliding_window > 0 && weights_.cfg.sliding_window < max_chunk) {
            max_chunk = weights_.cfg.sliding_window;
        }
        int32_t done = 0;
        while (done < n_tokens) {
            const int32_t cur = std::min<int32_t>(max_chunk, n_tokens - done);
            const bool is_last = (done + cur == n_tokens);
            if (!forward_batch_vulkan(tokens + done, nullptr, cur, start_pos + done,
                                      /*is_tree_verify=*/false, nullptr, nullptr,
                                      is_last ? out_logits : nullptr,
                                      is_last && compute_logits,
                                      /*logits_all_tokens=*/false)) {
                return false;
            }
            done += cur;
        }
        return true;
    }
#endif

#if STRIX_HAS_METAL && defined(__APPLE__)
    if (mtl_active_) {
        int32_t max_chunk = kMtlMaxBatch;
        if (weights_.cfg.sliding_window > 0 && weights_.cfg.sliding_window < max_chunk) {
            max_chunk = weights_.cfg.sliding_window;
        }
        int32_t done = 0;
        while (done < n_tokens) {
            const int32_t cur = std::min<int32_t>(max_chunk, n_tokens - done);
            const bool is_last = (done + cur == n_tokens);
            if (!forward_batch_metal(tokens + done, nullptr, cur, start_pos + done,
                                     /*is_tree_verify=*/false, nullptr, nullptr,
                                     is_last ? out_logits : nullptr,
                                     is_last && compute_logits,
                                     /*logits_all_tokens=*/false)) {
                return false;
            }
            done += cur;
        }
        return true;
    }
#endif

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

#if STRIX_HAS_VULKAN
    if (vk_active_) {
        if (!forward_batch_vulkan(tree.token_ids, nullptr, tree.num_nodes, start_pos,
                                  /*is_tree_verify=*/true, tree.ancestor_mask, node_pos,
                                  logits_buf_.data(), compute_logits, /*logits_all_tokens=*/true)) {
            return false;
        }
        last_verify_tree_      = tree;
        last_verify_start_pos_ = start_pos;
        has_last_verify_       = true;
        return true;
    }
#endif

#if STRIX_HAS_METAL && defined(__APPLE__)
    if (mtl_active_) {
        if (!forward_batch_metal(tree.token_ids, nullptr, tree.num_nodes, start_pos,
                                 /*is_tree_verify=*/true, tree.ancestor_mask, node_pos,
                                 logits_buf_.data(), compute_logits, /*logits_all_tokens=*/true)) {
            return false;
        }
        last_verify_tree_      = tree;
        last_verify_start_pos_ = start_pos;
        has_last_verify_       = true;
        return true;
    }
#endif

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

    for (int32_t d = 0; d < n_accept; ++d) {
        if (accept_nodes[d] < 0 || accept_nodes[d] >= last_verify_tree_.num_nodes) return false;
    }
    if (vk_active_) {
        if (!commit_verify_path_vulkan(accept_nodes, n_accept, start_pos)) {
            return false;
        }
    } else if (mtl_active_) {
        if (!commit_verify_path_metal(accept_nodes, n_accept, start_pos)) {
            return false;
        }
    } else {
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
    }

    if (mtp_.loaded) {
        const int32_t d_model = weights_.cfg.d_model;
        for (int32_t d = 0; d < n_accept; ++d) {
            const int32_t node = accept_nodes[d];
            const int32_t dst_pos = start_pos + d;
            if (dst_pos >= 0 && dst_pos < weights_.cfg.max_seq_len) {
                mtp_.committed_toks[static_cast<size_t>(dst_pos)] = last_verify_tree_.token_ids[node];
                std::memcpy(mtp_.trunk_h_hist.data() + static_cast<size_t>(dst_pos) * d_model,
                            mtp_.last_verify_hidden.data() + static_cast<size_t>(node) * d_model,
                            static_cast<size_t>(d_model) * sizeof(float));
            }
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
    const bool use_grammar = (grammar_ != nullptr && grammar_state_ != GrammarConstraint::kInvalidState);
    auto sample_node = [&](float* logits, uint64_t gstate) -> int32_t {
        if (use_grammar && gstate != GrammarConstraint::kInvalidState) {
            grammar_->apply_mask_f32(gstate, logits, vocab_size);
        }
        if (gen_params.temperature <= 1e-6f || gen_params.top_k == 1) {
            return avx512::sample_greedy(logits, vocab_size, nullptr);
        }
        return avx512::sample_top_k_top_p(
            logits, vocab_size, gen_params.temperature,
            gen_params.top_k > 0 ? gen_params.top_k : 20,
            gen_params.top_p > 0.0f ? gen_params.top_p : 0.95f,
            &rng_state_);
    };

    if ((drafter_ || mtp_drafter_) && max_out > 1 && pos + 1 < weights_.cfg.max_seq_len) {
        DraftTree tree{};
        ISpeculativeDrafter* active_drafter = nullptr;
        const int32_t cap = std::min<int32_t>({DraftTree::kMaxNodes, max_out, weights_.cfg.max_seq_len - pos});
        bool drafted = false;
        if (drafter_) {
            drafter_->set_grammar(grammar_, grammar_state_);
        }
        if (drafter_ && drafter_->draft_tree(nullptr, target_view(), token_id, pos, cap, &tree) && tree.num_nodes > 1) {
            drafted = true;
            active_drafter = drafter_;
        } else if (mtp_drafter_ && mtp_.loaded && drafter_ != mtp_drafter_.get()) {
            tree = DraftTree{};
            mtp_drafter_->set_grammar(grammar_, grammar_state_);
            if (mtp_drafter_->draft_tree(nullptr, target_view(), token_id, pos, cap, &tree) && tree.num_nodes > 1) {
                drafted = true;
                active_drafter = mtp_drafter_.get();
            }
        }
        if (drafted && use_grammar && !tree.has_grammar_states) {
            // Populate CoW grammar states along drafted tree topology if drafter did not fill them
            tree.has_grammar_states = true;
            tree.grammar_states[0]  = grammar_state_;
            for (int32_t i = 1; i < tree.num_nodes; ++i) {
                const uint64_t pgs = tree.grammar_states[tree.parent_idx[i]];
                tree.grammar_states[i] = (pgs != GrammarConstraint::kInvalidState)
                    ? grammar_->advance(pgs, tree.token_ids[i])
                    : GrammarConstraint::kInvalidState;
            }
        }
        if (drafted && forward_verify_tree(tree, pos, /*compute_logits=*/true)) {
            int32_t target_toks[DraftTree::kMaxNodes]{};
            for (int32_t i = 0; i < tree.num_nodes; ++i) {
                float* node_l = logits_buf_.data() + static_cast<size_t>(i) * vocab_size;
                const uint64_t ngs = tree.has_grammar_states ? tree.grammar_states[i] : GrammarConstraint::kInvalidState;
                target_toks[i] = sample_node(node_l, ngs);
            }
            if (out_logits) {
                std::memcpy(out_logits, logits_buf_.data(), static_cast<size_t>(vocab_size) * sizeof(float));
            }
            auto is_stop = [this](int32_t tok) { return tokenizer_.is_stop_token(tok); };
            const TreeVerifyPathResult res = find_longest_accepted_path(tree, target_toks, max_out, is_stop);
            ISpeculativeDrafter* saved_drafter = drafter_;
            if (active_drafter != saved_drafter) drafter_ = active_drafter;
            const bool committed = (res.emitted_len > 0) && commit_verify_path(res.path_indices, res.path_len, pos);
            drafter_ = saved_drafter;
            if (committed) {
                int32_t max_d = 0;
                for (int32_t i = 0; i < tree.num_nodes; ++i) max_d = std::max(max_d, tree.depth[i]);
                if (active_drafter) {
                    active_drafter->on_verify_result(res.path_indices, res.path_len, max_d);
                }
                if (active_drafter == mtp_drafter_.get()) {
                    mtp_.rounds += 1;
                    mtp_.accepted_tokens += std::max<int32_t>(0, res.path_len - 1);
                }
                for (int32_t i = 0; i < res.emitted_len; ++i) {
                    out_tokens[i]            = res.emitted_tokens[i];
                    last_step_logit_rows_[i] = res.path_indices[i];
                }
                // O(1) CoW grammar commit to accepted tree node + final emitted token!
                if (use_grammar && res.path_len > 0 && res.emitted_len > 0) {
                    const uint64_t base_gs = (res.accepted_grammar_state != GrammarConstraint::kInvalidState)
                        ? res.accepted_grammar_state
                        : tree.grammar_states[res.path_indices[res.path_len - 1]];
                    const uint64_t next_gs = grammar_->advance(base_gs, res.emitted_tokens[res.emitted_len - 1]);
                    if (next_gs != GrammarConstraint::kInvalidState) {
                        grammar_state_ = next_gs;
                    }
                    if (active_drafter) active_drafter->commit_grammar_state(grammar_state_);
                }
                last_step_committed_tree_ = (active_drafter == saved_drafter);
                return res.emitted_len;
            }
        }
    }

    if (forward_single(token_id, pos, out_logits, /*compute_logits=*/true) < 0) {
        return -2;
    }
    float* lptr = out_logits ? out_logits : logits_buf_.data();
    const int32_t tok = sample_node(lptr, grammar_state_);
    out_tokens[0]            = tok;
    last_step_logit_rows_[0] = 0;
    if (use_grammar) {
        const uint64_t next_gs = grammar_->advance(grammar_state_, tok);
        if (next_gs != GrammarConstraint::kInvalidState) {
            grammar_state_ = next_gs;
        }
    }
    return 1;
}

int32_t Gemma4Runner::generate(const int32_t* prompt_tokens,
                               int32_t n_prompt,
                               const strix_gen_params_t& gen_params,
                               strix_token_cb_t callback,
                               void* user_data,
                               strix_metrics_t* out_metrics,
                               const LogprobConfig* lp_cfg,
                               TokenLogprobCallback lp_cb,
                               void* lp_ud) {
    return generate_internal(prompt_tokens, n_prompt, gen_params, callback, user_data, out_metrics, /*do_reset=*/true, lp_cfg, lp_cb, lp_ud);
}

int32_t Gemma4Runner::generate_continuation(const int32_t* prompt_tokens,
                                            int32_t n_prompt,
                                            const strix_gen_params_t& gen_params,
                                            strix_token_cb_t callback,
                                            void* user_data,
                                            strix_metrics_t* out_metrics,
                                            const LogprobConfig* lp_cfg,
                                            TokenLogprobCallback lp_cb,
                                            void* lp_ud) {
    return generate_internal(prompt_tokens, n_prompt, gen_params, callback, user_data, out_metrics, /*do_reset=*/false, lp_cfg, lp_cb, lp_ud);
}

int32_t Gemma4Runner::generate_internal(const int32_t* prompt_tokens,
                                        int32_t n_prompt,
                                        const strix_gen_params_t& gen_params,
                                        strix_token_cb_t callback,
                                        void* user_data,
                                        strix_metrics_t* out_metrics,
                                        bool do_reset,
                                        const LogprobConfig* lp_cfg,
                                        TokenLogprobCallback lp_cb,
                                        void* lp_ud) {
    if (!initialized_ || !prompt_tokens || n_prompt <= 0) return -1;
    if (do_reset) {
        reset();
    }
    const int32_t start_pos = do_reset ? 0 : cur_pos_;
    const bool want_logprobs = (lp_cfg && lp_cfg->enabled && lp_cb != nullptr);
    const int32_t lp_top_k   = want_logprobs ? LogprobConfig::clamp_top_k(lp_cfg->top_logprobs) : 0;
    TokenLogprobRecord lp_rec{};

    if (gen_params.seed != 0) rng_state_ = gen_params.seed;
    const int32_t max_tokens = gen_params.max_tokens > 0 ? gen_params.max_tokens : 128;
    const int32_t vocab_size = weights_.cfg.vocab_size;

    // Optional thinking suppression when enable_thinking == 0: close an already-open `<|channel>thought`
    // block with `<channel|>`, but do NOT inject `<|channel>thought\n<channel|>` after `<|turn>model\n`.
    // Official Gemma 4 chat_template ends cleanly on `<|turn>model\n` when thinking is disabled;
    // injecting a synthetic `<|channel>thought\n<channel|>` causes E4B to leak chain-of-thought narration.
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
            }
        }
    }

    const int32_t eff_n = static_cast<int32_t>(effective_prompt.size());
    if (start_pos + eff_n >= weights_.cfg.max_seq_len) return -2;

    const double t_p0 = now_ms();
    if (!prefill(effective_prompt.data(), eff_n, start_pos, nullptr, /*compute_logits=*/true)) {
        return -2;
    }
    const double t_p1 = now_ms();

    if (auto* pld = dynamic_cast<PromptLookupDrafter*>(drafter_)) {
        pld->reset_context(effective_prompt.data(), eff_n);
    } else if (auto* sfd = dynamic_cast<SuffixDecoderDrafter*>(drafter_)) {
        sfd->reset_context(effective_prompt.data(), eff_n);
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

    if (grammar_) {
        grammar_->reset_session_states();
        grammar_state_ = grammar_->initial_state();
    } else {
        grammar_state_ = GrammarConstraint::kInvalidState;
    }

    auto sample_first = [&]() -> int32_t {
        if (grammar_ && grammar_state_ != GrammarConstraint::kInvalidState) {
            grammar_->apply_mask_f32(grammar_state_, logits_buf_.data(), vocab_size);
        }
        int32_t tok = 0;
        if (gen_params.temperature <= 1e-6f || gen_params.top_k == 1) {
            tok = avx512::sample_greedy(logits_buf_.data(), vocab_size, nullptr);
        } else {
            tok = avx512::sample_top_k_top_p(
                logits_buf_.data(), vocab_size, gen_params.temperature,
                gen_params.top_k > 0 ? gen_params.top_k : 20,
                gen_params.top_p > 0.0f ? gen_params.top_p : 0.95f,
                &rng_state_);
        }
        if (grammar_ && grammar_state_ != GrammarConstraint::kInvalidState) {
            const uint64_t next_gs = grammar_->advance(grammar_state_, tok);
            if (next_gs != GrammarConstraint::kInvalidState) {
                grammar_state_ = next_gs;
            }
        }
        return tok;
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
    if (want_logprobs && !(tokenizer_.vocab_size() > 0 && tokenizer_.is_stop_token(cur_tok))) {
        if (compute_token_logprobs(logits_buf_.data(), vocab_size, cur_tok, lp_top_k, &lp_rec)) {
            lp_cb(lp_rec, lp_ud);
        }
    }
    bool keep_going = emit_one(cur_tok);
    if (auto* pld = dynamic_cast<PromptLookupDrafter*>(drafter_)) {
        pld->push_token(cur_tok);
    } else if (auto* sfd = dynamic_cast<SuffixDecoderDrafter*>(drafter_)) {
        sfd->push_token(cur_tok);
    }
    int32_t pos = start_pos + eff_n;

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
            } else if (auto* sfd = dynamic_cast<SuffixDecoderDrafter*>(drafter_)) {
                sfd->push_token(ctok);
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
                } else if (auto* sfd = dynamic_cast<SuffixDecoderDrafter*>(drafter_)) {
                    sfd->push_token(cur_tok);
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
            if (want_logprobs && !(tokenizer_.vocab_size() > 0 && tokenizer_.is_stop_token(cur_tok))) {
                const int32_t lrow = std::clamp<int32_t>(last_step_logit_rows_[i], 0, DraftTree::kMaxNodes - 1);
                const size_t  off  = static_cast<size_t>(lrow) * static_cast<size_t>(vocab_size);
                if (off + static_cast<size_t>(vocab_size) <= logits_buf_.size()) {
                    if (compute_token_logprobs(logits_buf_.data() + off, vocab_size, cur_tok, lp_top_k, &lp_rec)) {
                        lp_cb(lp_rec, lp_ud);
                    }
                }
            }
            keep_going = emit_one(cur_tok);
            if (auto* pld = dynamic_cast<PromptLookupDrafter*>(drafter_)) {
                // commit_verify_path() already pushed accepted draft tokens [0 .. n_got-2] via
                // drafter_->commit_accepted(); only push the un-committed bonus token [n_got-1]
                // (or all tokens when the single-token non-speculative fallback path ran).
                if ((!last_step_committed_tree_ || i == n_got - 1) &&
                    !(tokenizer_.vocab_size() > 0 && tokenizer_.is_stop_token(cur_tok))) {
                    pld->push_token(cur_tok);
                }
            } else if (auto* sfd = dynamic_cast<SuffixDecoderDrafter*>(drafter_)) {
                if ((!last_step_committed_tree_ || i == n_got - 1) &&
                    !(tokenizer_.vocab_size() > 0 && tokenizer_.is_stop_token(cur_tok))) {
                    sfd->push_token(cur_tok);
                }
            }
            if (!keep_going) break;
        }
        pos = cur_pos_;
        maybe_force_close_think();
    }
    const double t_d1 = now_ms();

    if (out_metrics) {
        out_metrics->prompt_tokens       = start_pos + eff_n;
        out_metrics->generated_tokens    = generated;
        out_metrics->prefill_ms          = t_p1 - t_p0;
        out_metrics->decode_ms           = t_d1 - t_d0;
        out_metrics->prefill_tok_per_sec = (t_p1 > t_p0) ? (1000.0 * eff_n / (t_p1 - t_p0)) : 0.0;
        out_metrics->decode_tok_per_sec  = (t_d1 > t_d0 && generated > 1)
                                             ? (1000.0 * (generated - 1) / (t_d1 - t_d0))
                                             : 0.0;
        out_metrics->mtp_rounds          = mtp_.rounds;
        out_metrics->mtp_accepted_tokens = mtp_.accepted_tokens;
        out_metrics->mtp_mean_accept_len = (mtp_.rounds > 0)
                                             ? (static_cast<double>(mtp_.accepted_tokens) / static_cast<double>(mtp_.rounds))
                                             : 0.0;
        out_metrics->mtp_accept_rate     = (mtp_.rounds > 0 && mtp_.depth > 0)
                                             ? (out_metrics->mtp_mean_accept_len / static_cast<double>(mtp_.depth))
                                             : 0.0;
    }
    return generated;
}

bool Gemma4Runner::prefill_embeddings(const float* embeds,
                                      int32_t n_tokens,
                                      int32_t start_pos,
                                      float* out_logits,
                                      bool compute_logits) {
    if (!initialized_ || (!embeds && n_tokens > 0) || n_tokens < 0) return false;
    if (n_tokens == 0) return true;
    if (start_pos < 0 || start_pos + n_tokens > weights_.cfg.max_seq_len) return false;

    const Gemma4Config& cfg = weights_.cfg;
    const int32_t d_model = cfg.d_model;

#if STRIX_HAS_VULKAN
    if (vk_active_) {
        int32_t max_chunk = vk_max_batch_;
        if (cfg.sliding_window > 0 && cfg.sliding_window < max_chunk) max_chunk = cfg.sliding_window;
        int32_t done = 0;
        while (done < n_tokens) {
            const int32_t cur = std::min<int32_t>(max_chunk, n_tokens - done);
            const bool is_last = (done + cur == n_tokens);
            if (!forward_batch_vulkan(nullptr, embeds + static_cast<size_t>(done) * static_cast<size_t>(d_model),
                                      cur, start_pos + done, /*is_tree_verify=*/false, nullptr, nullptr,
                                      is_last ? out_logits : nullptr,
                                      is_last && compute_logits, /*logits_all_tokens=*/false)) {
                return false;
            }
            done += cur;
        }
        return true;
    }
#endif
#if STRIX_HAS_METAL && defined(__APPLE__)
    if (mtl_active_) {
        int32_t max_chunk = kMtlMaxBatch;
        if (cfg.sliding_window > 0 && cfg.sliding_window < max_chunk) max_chunk = cfg.sliding_window;
        int32_t done = 0;
        while (done < n_tokens) {
            const int32_t cur = std::min<int32_t>(max_chunk, n_tokens - done);
            const bool is_last = (done + cur == n_tokens);
            if (!forward_batch_metal(nullptr, embeds + static_cast<size_t>(done) * static_cast<size_t>(d_model),
                                     cur, start_pos + done, /*is_tree_verify=*/false, nullptr, nullptr,
                                     is_last ? out_logits : nullptr,
                                     is_last && compute_logits, /*logits_all_tokens=*/false)) {
                return false;
            }
            done += cur;
        }
        return true;
    }
#endif

    // CPU fallback for multimodal soft-token embedding prefill
    const bool has_direct_ple = ple_.is_direct_token_mode() && cfg.ple_dim > 0;
    for (int32_t i = 0; i < n_tokens; ++i) {
        const bool is_last = (i + 1 == n_tokens);
        const float* src = embeds + static_cast<size_t>(i) * static_cast<size_t>(d_model);
        std::memcpy(x_.data(), src, static_cast<size_t>(d_model) * sizeof(float));
        if (has_direct_ple) {
            std::memcpy(x0_.data(), x_.data(), static_cast<size_t>(d_model) * sizeof(float));
            if (!ple_.compute_direct_token_inputs(-1, x0_.data(), ple_all_.data(), ple_tok_scratch_.data())) {
                return false;
            }
        }
        const int32_t q_pos = start_pos + i;
        for (int32_t l = 0; l < cfg.n_layers; ++l) {
            run_attention_cpu(l, q_pos, false, 0, 0, 0u, nullptr);
            run_ffn_cpu(l);
            run_moe_cpu(l);
            const Gemma4LayerWeights& lw = weights_.layers[static_cast<size_t>(l)];
            if (!lw.ffn_post_norm.empty()) {
                rms_norm(ffn_combined_.data(), lw.ffn_post_norm.data(), ffn_combined_.data(), d_model, cfg.rms_eps);
            }
            for (int32_t d = 0; d < d_model; ++d) {
                x_[static_cast<size_t>(d)] = attn_res_[static_cast<size_t>(d)] + ffn_combined_[static_cast<size_t>(d)];
            }
            if (has_direct_ple && ple_.direct_layer(l) != nullptr) {
                ple_.apply_direct_ple_layer(l, ple_all_.data() + static_cast<size_t>(l) * cfg.ple_dim, x_.data(), false);
            }
            if (lw.has_output_scale) {
                for (int32_t d = 0; d < d_model; ++d) x_[static_cast<size_t>(d)] *= lw.output_scale;
            }
        }
        if (is_last && compute_logits) {
            rms_norm(x_.data(), weights_.output_norm.data(), out_norm_.data(), d_model, cfg.rms_eps);
            float* dst_logits = out_logits ? out_logits : logits_buf_.data();
            matvec_cpu(weights_.output, out_norm_.data(), dst_logits, d_model, cfg.vocab_size, dequant_tmp_);
            if (cfg.final_logit_softcapping > 0.0f) {
                const float cap = cfg.final_logit_softcapping;
                const float inv = 1.0f / cap;
                for (int32_t v = 0; v < cfg.vocab_size; ++v) dst_logits[v] = cap * std::tanh(dst_logits[v] * inv);
            }
            if (out_logits && out_logits != logits_buf_.data() &&
                logits_buf_.size() >= static_cast<size_t>(cfg.vocab_size)) {
                std::memcpy(logits_buf_.data(), out_logits, static_cast<size_t>(cfg.vocab_size) * sizeof(float));
            }
        }
        if (q_pos >= cur_pos_) cur_pos_ = q_pos + 1;
    }
    return true;
}

bool Gemma4Runner::encode_image_tokens(const float* image_embeds,
                                       int32_t n_tokens,
                                       int32_t start_pos,
                                       std::string* err) {
    if (!initialized_) {
        if (err) *err = "Gemma4Runner is not initialized.";
        return false;
    }
    if (!image_embeds || n_tokens <= 0) {
        if (err) *err = "image_embeds must be non-null and n_tokens must be > 0.";
        return false;
    }
    if (start_pos < 0 || start_pos + n_tokens > weights_.cfg.max_seq_len) {
        if (err) *err = "Image soft-token range exceeds max_seq_len.";
        return false;
    }
    if (!prefill_embeddings(image_embeds, n_tokens, start_pos, nullptr, false)) {
        if (err) *err = "Failed to prefill Gemma 4 image soft tokens.";
        return false;
    }
    return true;
}

bool Gemma4Runner::encode_audio_tokens(const float* audio_embeds,
                                       int32_t n_tokens,
                                       int32_t start_pos,
                                       std::string* err) {
    if (!initialized_) {
        if (err) *err = "Gemma4Runner is not initialized.";
        return false;
    }
    if (!audio_embeds || n_tokens <= 0) {
        if (err) *err = "audio_embeds must be non-null and n_tokens must be > 0.";
        return false;
    }
    if (start_pos < 0 || start_pos + n_tokens > weights_.cfg.max_seq_len) {
        if (err) *err = "Audio soft-token range exceeds max_seq_len.";
        return false;
    }
    if (!prefill_embeddings(audio_embeds, n_tokens, start_pos, nullptr, false)) {
        if (err) *err = "Failed to prefill Gemma 4 audio soft tokens.";
        return false;
    }
    return true;
}

// ============================================================================
// Gemma 4 Sidecar MTP (NextN) Drafter
// Matches Glacier.Inference GpuMtpParityTests.cs equations exactly.
// ============================================================================
bool Gemma4MtpDrafter::draft_tree(void* /*cmd_buf*/,
                                  const SpeculativeTargetView& /*view*/,
                                  int32_t anchor_tok,
                                  int32_t start_pos,
                                  int32_t max_nodes,
                                  DraftTree* out_tree) {
    if (!runner_ || !out_tree) return false;
    return runner_->mtp_draft_chain(anchor_tok, start_pos, std::min<int32_t>(max_nodes, max_depth_ + 1), out_tree);
}

void Gemma4Runner::destroy_mtp() {
#if STRIX_HAS_VULKAN
    if (mtp_.vk_ready && rt_.device() != VK_NULL_HANDLE) {
        rt_.wait_idle();
        mtp_.vk_weight_arena.destroy();
    }
#endif
    mtp_.vk_k_cache = mtp_.vk_v_cache = mtp_.vk_eh_in = mtp_.vk_emb_in = mtp_.vk_h_in = {};
    mtp_.vk_enorm_bda = mtp_.vk_hnorm_bda = mtp_.vk_shared_head_norm_bda = 0;
    mtp_.vk_attn_norm_bda = mtp_.vk_attn_q_norm_bda = mtp_.vk_attn_k_norm_bda = mtp_.vk_ffn_norm_bda = 0;
    mtp_.vk_assist_output_norm_bda = mtp_.vk_assist_rope_freqs_bda = 0;
    mtp_.vk_assist_xh_host = mtp_.vk_assist_h_next_host = {};
    mtp_.vk_assist_xh = mtp_.vk_assist_x = mtp_.vk_assist_attn_in = mtp_.vk_assist_q = {};
    mtp_.vk_assist_attn_out = mtp_.vk_assist_attn_proj = mtp_.vk_assist_attn_res = {};
    mtp_.vk_assist_ffn_in = mtp_.vk_assist_ffn_gate = mtp_.vk_assist_ffn_up = {};
    mtp_.vk_assist_ffn_act = mtp_.vk_assist_ffn_out = mtp_.vk_assist_out_norm = mtp_.vk_assist_h_next = {};
    mtp_.vk_ready = false;

#if STRIX_HAS_METAL && defined(__APPLE__)
    if (mtl_.is_initialized()) {
        if (mtp_.mtl_ready || !mtp_.mtl_mmap_files.empty()) {
            mtl_.wait_idle();
        }
        for (auto& mf : mtp_.mtl_mmap_files) {
            mtl_.free_buffer(mf);
        }
        mtp_.mtl_mmap_files.clear();
        if (mtp_.mtl_ready) {
            mtp_.mtl_weight_arena.destroy();
        }
    }
    mtp_.mtl_enorm = mtp_.mtl_hnorm = mtp_.mtl_shared_head_norm = {};
    mtp_.mtl_attn_norm = mtp_.mtl_attn_q_norm = mtp_.mtl_attn_k_norm = mtp_.mtl_ffn_norm = {};
    mtp_.mtl_eh_proj = mtp_.mtl_attn_q = mtp_.mtl_attn_k = mtp_.mtl_attn_v = mtp_.mtl_attn_output = {};
    mtp_.mtl_ffn_gate = mtp_.mtl_ffn_up = mtp_.mtl_ffn_down = {};
    mtp_.mtl_shortlist_lm_head = {};
    mtp_.mtl_k_cache = mtp_.mtl_v_cache = mtp_.mtl_eh_in = mtp_.mtl_emb_in = mtp_.mtl_h_in = {};
    mtp_.mtl_assist_output_norm = mtp_.mtl_assist_rope_freqs = {};
    mtp_.mtl_assist_pre_proj = mtp_.mtl_assist_post_proj = mtp_.mtl_assist_tok_embd = {};
    mtp_.mtl_assist_xh = mtp_.mtl_assist_x = mtp_.mtl_assist_attn_in = mtp_.mtl_assist_q = {};
    mtp_.mtl_assist_attn_out = mtp_.mtl_assist_attn_proj = mtp_.mtl_assist_attn_res = {};
    mtp_.mtl_assist_ffn_in = mtp_.mtl_assist_ffn_gate = mtp_.mtl_assist_ffn_up = {};
    mtp_.mtl_assist_ffn_act = mtp_.mtl_assist_ffn_out = mtp_.mtl_assist_out_norm = mtp_.mtl_assist_h_next = {};
    mtp_.mtl_assist_argmax_out = {};
    mtp_.mtl_shortlist_ids = {};
    mtp_.mtl_assist_pred_ids = {};
    mtp_.mtl_ready = false;
#endif
    mtp_.archive.close();
    mtp_.loaded = false;
    mtp_.is_assistant = false;
    mtp_.assist_d_model = 0;
    mtp_.assist_n_layers = 0;
    mtp_.assist_n_heads = 0;
    mtp_.assist_ffn_dim = 0;
    mtp_.assist_src_swa_layer = -1;
    mtp_.assist_src_global_layer = -1;
    mtp_.assist_output_norm.clear();
    mtp_.assist_rope_freqs.clear();
    mtp_.assist_pre_proj = {};
    mtp_.assist_post_proj = {};
    mtp_.assist_tok_embd = {};
    mtp_.assist_layers.clear();
    mtp_.kv_pos = 0;
    mtp_.rounds = 0;
    mtp_.accepted_tokens = 0;
    mtp_.shortlist_ids.clear();
    mtp_.shortlist_lm_head_bytes.clear();
    mtp_.shortlist_lm_head = {};
    mtp_.committed_toks.clear();
    mtp_.trunk_h_hist.clear();
    mtp_.last_verify_hidden.clear();
    mtp_.k_cache.clear();
    mtp_.v_cache.clear();
    if (drafter_ == mtp_drafter_.get()) {
        drafter_ = nullptr;
    }
    mtp_drafter_.reset();
}

void Gemma4Runner::reset_mtp_state() {
    mtp_.kv_pos = 0;
    mtp_.rounds = 0;
    mtp_.accepted_tokens = 0;
    if (!mtp_.loaded) return;
    std::fill(mtp_.committed_toks.begin(), mtp_.committed_toks.end(), -1);
    std::fill(mtp_.k_cache.begin(), mtp_.k_cache.end(), 0.0f);
    std::fill(mtp_.v_cache.begin(), mtp_.v_cache.end(), 0.0f);
#if STRIX_HAS_VULKAN
    if (mtp_.vk_ready && mtp_.vk_k_cache.valid() && mtp_.vk_v_cache.valid()) {
        const uint32_t cnt = static_cast<uint32_t>(mtp_.vk_k_cache.size / sizeof(float));
        rt_.begin_cmd(vk_cb_, true);
        PcGemma4Ops pck{0, 0, mtp_.vk_k_cache.bda, 0, 0, 3u, 4u, cnt, 0, 0, 0, 0.0f, 0.0f};
        PcGemma4Ops pcv{0, 0, mtp_.vk_v_cache.bda, 0, 0, 3u, 4u, cnt, 0, 0, 0, 0.0f, 0.0f};
        rt_.cmd_dispatch(vk_cb_, p_gemma4_ops_, &pck, sizeof(pck), (cnt + 255u) / 256u, 1u, 1u);
        rt_.cmd_dispatch(vk_cb_, p_gemma4_ops_, &pcv, sizeof(pcv), (cnt + 255u) / 256u, 1u, 1u);
        rt_.cmd_barrier_compute(vk_cb_);
        rt_.end_cmd(vk_cb_);
        rt_.submit_and_wait(vk_cb_);
    }
#endif
#if STRIX_HAS_METAL && defined(__APPLE__)
    if (mtp_.mtl_ready) {
        mtl_.wait_idle();
        if (mtp_.mtl_k_cache.valid()) std::memset(mtp_.mtl_k_cache.host_ptr, 0, mtp_.mtl_k_cache.size);
        if (mtp_.mtl_v_cache.valid()) std::memset(mtp_.mtl_v_cache.host_ptr, 0, mtp_.mtl_v_cache.size);
    }
#endif
}

bool Gemma4Runner::init_mtp_gpu_resources() {
    if (!mtp_.loaded) return false;
#if STRIX_HAS_VULKAN
    if (vk_active_ && mtp_.is_assistant) {
        const bool has_shortlist = !mtp_.shortlist_ids.empty() && mtp_.shortlist_lm_head.valid();
        // Auto-quantize large real F16 assistant sidecars (>= 64 MiB, e.g. 164-911 MiB Gemma 4 MTP)
        // to Q4_0 on Vulkan so they fit cleanly inside 16 GiB iGPU VRAM (eliminates 3.55x GTT spill!).
        // Small synthetic F16 test sidecars (< 64 MiB) stay exact F16 unless STRIX_MTP_QUANT overrides.
        size_t raw_f16_bytes = mtp_.assist_pre_proj.byte_size + mtp_.assist_post_proj.byte_size +
                               (has_shortlist ? mtp_.shortlist_lm_head.byte_size : mtp_.assist_tok_embd.byte_size);
        for (const auto& al : mtp_.assist_layers) {
            raw_f16_bytes += al.attn_q.byte_size + al.attn_output.byte_size +
                             al.ffn_gate.byte_size + al.ffn_up.byte_size + al.ffn_down.byte_size;
        }
        GgmlType assist_q_target = (raw_f16_bytes >= (64ULL << 20)) ? GgmlType::Q4_0 : GgmlType::F16;
        if (const char* mq = std::getenv("STRIX_MTP_QUANT"); mq && mq[0] != '\0') {
            if (std::strcmp(mq, "f16") == 0 || std::strcmp(mq, "F16") == 0 || std::strcmp(mq, "none") == 0) {
                assist_q_target = GgmlType::F16;
            } else if (std::strcmp(mq, "q8_0") == 0 || std::strcmp(mq, "Q8_0") == 0) {
                assist_q_target = GgmlType::Q8_0;
            } else if (std::strcmp(mq, "q4_0") == 0 || std::strcmp(mq, "Q4_0") == 0) {
                assist_q_target = GgmlType::Q4_0;
            }
        }
        if (assist_q_target == GgmlType::Q4_0 && !p_gemv_q4_0_.valid()) assist_q_target = GgmlType::F16;
        if (assist_q_target == GgmlType::Q8_0 && !p_gemv_q8_0_.valid()) assist_q_target = GgmlType::F16;

        auto est_tv_bytes = [&](const Gemma4TensorView& tv) -> size_t {
            if (!tv.valid()) return 0;
            if (tv.type == GgmlType::F16 && assist_q_target != GgmlType::F16 && (tv.ne[0] % 32ULL) == 0ULL) {
                return static_cast<size_t>(tv.ne[1]) * ggml_row_bytes(assist_q_target, tv.ne[0]);
            }
            return tv.byte_size;
        };

        size_t total_w = est_tv_bytes(mtp_.assist_pre_proj) + est_tv_bytes(mtp_.assist_post_proj) +
                         (has_shortlist ? est_tv_bytes(mtp_.shortlist_lm_head) : est_tv_bytes(mtp_.assist_tok_embd));
        int32_t max_q_dim = 1;
        int32_t max_ffn   = std::max(1, mtp_.assist_ffn_dim);
        for (const auto& al : mtp_.assist_layers) {
            total_w += est_tv_bytes(al.attn_q) + est_tv_bytes(al.attn_output) +
                       est_tv_bytes(al.ffn_gate) + est_tv_bytes(al.ffn_up) + est_tv_bytes(al.ffn_down);
            max_q_dim = std::max(max_q_dim, mtp_.assist_n_heads * al.head_dim);
            max_ffn   = std::max(max_ffn, al.ffn_dim);
        }
        const size_t arena_bytes = std::max<size_t>(16ULL << 20, total_w + (8ULL << 20));
        const bool dev_only = !rt_.caps().has_large_rebar_uma;
        mtp_.vk_weight_arena.init(&rt_, std::min<size_t>(arena_bytes, 64ULL << 20), /*host_cached=*/false, /*device_only=*/dev_only);

        auto up_f32 = [&](const std::vector<float>& v) -> uint64_t {
            if (v.empty()) return 0;
            VkBufferRef r = mtp_.vk_weight_arena.alloc_copy(v.data(), v.size() * sizeof(float), 256);
            return r.valid() ? r.bda : 0;
        };
        std::vector<uint8_t> quant_tmp;
        auto up_tv = [&](Gemma4TensorView& tv) -> bool {
            if (!tv.valid() || !gpu_gemv_supported(tv.type, static_cast<int32_t>(tv.ne[0]))) return false;
            tv.has_vk_type = false;
            tv.vk_type     = tv.type;

            const uint8_t* upload_ptr  = tv.host_ptr;
            size_t         upload_size = tv.byte_size;
            GgmlType       upload_type = tv.type;

            if (tv.type == GgmlType::F16 && assist_q_target != GgmlType::F16 &&
                (tv.ne[0] % 32ULL) == 0ULL && tv.ne[1] > 0ULL) {
                const int32_t k_dim = static_cast<int32_t>(tv.ne[0]);
                const int32_t n_dim = static_cast<int32_t>(tv.ne[1]);
                const bool q_ok = (assist_q_target == GgmlType::Q4_0)
                    ? quantize_f16_to_q4_0(tv.host_ptr, k_dim, n_dim, quant_tmp)
                    : quantize_f16_to_q8_0(tv.host_ptr, k_dim, n_dim, quant_tmp);
                if (q_ok) {
                    upload_ptr  = quant_tmp.data();
                    upload_size = quant_tmp.size();
                    upload_type = assist_q_target;
                }
            }

            // Ensure corresponding Vulkan GEMV pipeline is loaded for this tensor type
            switch (upload_type) {
                case GgmlType::F32:  if (!p_gemv_f32_.valid())  return false; break;
                case GgmlType::F16:  if (!p_gemv_f16_.valid())  return false; break;
                case GgmlType::BF16: if (!p_gemv_bf16_.valid()) return false; break;
                case GgmlType::Q3_K: if (!p_gemv_q3_k_.valid()) return false; break;
                case GgmlType::Q4_0: if (!p_gemv_q4_0_.valid()) return false; break;
                case GgmlType::Q4_K: if (!p_gemv_q4_k_.valid()) return false; break;
                case GgmlType::Q5_1: if (!p_gemv_q5_1_.valid()) return false; break;
                case GgmlType::Q5_K: if (!p_gemv_q5_k_.valid()) return false; break;
                case GgmlType::Q6_K: if (!p_gemv_q6_k_.valid()) return false; break;
                case GgmlType::Q8_0: if (!p_gemv_q8_0_.valid()) return false; break;
                default: return false;
            }
            VkBufferRef r = mtp_.vk_weight_arena.alloc_copy(upload_ptr, upload_size, 256);
            if (!r.valid()) return false;
            tv.bda         = r.bda;
            tv.vk_type     = upload_type;
            tv.has_vk_type = (upload_type != tv.type);
            return true;
        };

        mtp_.vk_assist_output_norm_bda = up_f32(mtp_.assist_output_norm);
        mtp_.vk_assist_rope_freqs_bda  = up_f32(mtp_.assist_rope_freqs);

        // Skip uploading the unused 512 MiB F16 full assist_tok_embd when shortlisted LM head is active!
        const bool lm_ok = has_shortlist ? up_tv(mtp_.shortlist_lm_head) : up_tv(mtp_.assist_tok_embd);
        bool ok = (mtp_.vk_assist_output_norm_bda != 0) &&
                  up_tv(mtp_.assist_pre_proj) &&
                  up_tv(mtp_.assist_post_proj) &&
                  lm_ok;

        for (auto& al : mtp_.assist_layers) {
            al.vk_attn_norm_bda      = up_f32(al.attn_norm);
            al.vk_attn_q_norm_bda    = up_f32(al.attn_q_norm);
            al.vk_attn_post_norm_bda = up_f32(al.attn_post_norm);
            al.vk_ffn_norm_bda       = up_f32(al.ffn_norm);
            al.vk_ffn_post_norm_bda  = up_f32(al.ffn_post_norm);
            const bool src_kv_ok = (al.src_kv_layer >= 0 &&
                                    al.src_kv_layer < static_cast<int32_t>(kv_states_.size()) &&
                                    kv_states_[static_cast<size_t>(al.src_kv_layer)].vk_k_cache.valid() &&
                                    kv_states_[static_cast<size_t>(al.src_kv_layer)].vk_v_cache.valid());
            ok = ok && src_kv_ok &&
                 (al.vk_attn_norm_bda != 0) && (al.vk_ffn_norm_bda != 0) &&
                 up_tv(al.attn_q) && up_tv(al.attn_output) &&
                 up_tv(al.ffn_gate) && up_tv(al.ffn_up) && up_tv(al.ffn_down);
        }

        const size_t d_t_bytes = static_cast<size_t>(weights_.cfg.d_model) * sizeof(float);
        const size_t d_a_bytes = static_cast<size_t>(mtp_.assist_d_model) * sizeof(float);
        const size_t q_bytes   = static_cast<size_t>(max_q_dim) * sizeof(float);
        const size_t ffn_bytes = static_cast<size_t>(max_ffn) * sizeof(float);

        mtp_.vk_assist_xh_host     = mtp_.vk_weight_arena.alloc_host_zeroed(2 * d_t_bytes, 256);
        mtp_.vk_assist_h_next_host = mtp_.vk_weight_arena.alloc_host_zeroed(d_t_bytes, 256);
        mtp_.vk_assist_xh          = mtp_.vk_weight_arena.alloc_zeroed(2 * d_t_bytes, 256);
        mtp_.vk_assist_x           = mtp_.vk_weight_arena.alloc_zeroed(d_a_bytes, 256);
        mtp_.vk_assist_attn_in     = mtp_.vk_weight_arena.alloc_zeroed(d_a_bytes, 256);
        mtp_.vk_assist_q           = mtp_.vk_weight_arena.alloc_zeroed(q_bytes, 256);
        mtp_.vk_assist_attn_out    = mtp_.vk_weight_arena.alloc_zeroed(q_bytes, 256);
        mtp_.vk_assist_attn_proj   = mtp_.vk_weight_arena.alloc_zeroed(d_a_bytes, 256);
        mtp_.vk_assist_attn_res    = mtp_.vk_weight_arena.alloc_zeroed(d_a_bytes, 256);
        mtp_.vk_assist_ffn_in      = mtp_.vk_weight_arena.alloc_zeroed(d_a_bytes, 256);
        mtp_.vk_assist_ffn_gate    = mtp_.vk_weight_arena.alloc_zeroed(ffn_bytes, 256);
        mtp_.vk_assist_ffn_up      = mtp_.vk_weight_arena.alloc_zeroed(ffn_bytes, 256);
        mtp_.vk_assist_ffn_act     = mtp_.vk_weight_arena.alloc_zeroed(ffn_bytes, 256);
        mtp_.vk_assist_ffn_out     = mtp_.vk_weight_arena.alloc_zeroed(d_a_bytes, 256);
        mtp_.vk_assist_out_norm    = mtp_.vk_weight_arena.alloc_zeroed(d_a_bytes, 256);
        mtp_.vk_assist_h_next      = mtp_.vk_weight_arena.alloc_zeroed(d_t_bytes, 256);

        ok = ok && mtp_.vk_assist_xh_host.valid() && mtp_.vk_assist_h_next_host.valid() &&
             mtp_.vk_assist_xh.valid() && mtp_.vk_assist_x.valid() &&
             mtp_.vk_assist_q.valid() && mtp_.vk_assist_attn_out.valid() &&
             mtp_.vk_assist_ffn_gate.valid() && mtp_.vk_assist_h_next.valid();
        mtp_.vk_ready = ok;
        if (!ok) {
            mtp_.vk_weight_arena.destroy();
        }
    } else if (vk_active_ && !mtp_.is_assistant) {
        const size_t total_w =
            mtp_.eh_proj.byte_size + mtp_.attn_q.byte_size + mtp_.attn_k.byte_size +
            mtp_.attn_v.byte_size + mtp_.attn_output.byte_size +
            mtp_.ffn_gate.byte_size + mtp_.ffn_up.byte_size + mtp_.ffn_down.byte_size +
            mtp_.shortlist_lm_head.byte_size;
        const size_t kv_bytes = static_cast<size_t>(weights_.cfg.max_seq_len) * static_cast<size_t>(mtp_.kv_dim) * sizeof(float);
        const size_t arena_bytes = std::max<size_t>(16ULL << 20, total_w + 2 * kv_bytes + (8ULL << 20));
        const bool dev_only = !rt_.caps().is_unified_memory;
        mtp_.vk_weight_arena.init(&rt_, arena_bytes, /*host_cached=*/false, /*device_only=*/dev_only);
        {
            auto up_f32 = [&](const std::vector<float>& v) -> uint64_t {
                if (v.empty()) return 0;
                VkBufferRef r = mtp_.vk_weight_arena.alloc_copy(v.data(), v.size() * sizeof(float), 256);
                return r.valid() ? r.bda : 0;
            };
            auto up_tv = [&](Gemma4TensorView& tv) -> bool {
                if (!tv.valid() || !gpu_gemv_supported(tv.type, static_cast<int32_t>(tv.ne[0]))) return false;
                VkBufferRef r = mtp_.vk_weight_arena.alloc_copy(tv.host_ptr, tv.byte_size, 256);
                if (!r.valid()) return false;
                tv.bda = r.bda;
                return true;
            };
            mtp_.vk_enorm_bda            = up_f32(mtp_.enorm);
            mtp_.vk_hnorm_bda            = up_f32(mtp_.hnorm);
            mtp_.vk_shared_head_norm_bda = up_f32(mtp_.shared_head_norm);
            mtp_.vk_attn_norm_bda        = up_f32(mtp_.attn_norm);
            mtp_.vk_attn_q_norm_bda      = up_f32(mtp_.attn_q_norm);
            mtp_.vk_attn_k_norm_bda      = up_f32(mtp_.attn_k_norm);
            mtp_.vk_ffn_norm_bda         = up_f32(mtp_.ffn_norm);
            bool ok = up_tv(mtp_.eh_proj) && up_tv(mtp_.attn_q) && up_tv(mtp_.attn_k) &&
                      up_tv(mtp_.attn_v) && up_tv(mtp_.attn_output) &&
                      up_tv(mtp_.ffn_gate) && up_tv(mtp_.ffn_up) && up_tv(mtp_.ffn_down) &&
                      !mtp_.use_swiglu;
            if (mtp_.shortlist_lm_head.valid()) {
                (void)up_tv(mtp_.shortlist_lm_head);
            }
            const size_t d_bytes = static_cast<size_t>(weights_.cfg.d_model) * sizeof(float);
            mtp_.vk_k_cache = mtp_.vk_weight_arena.alloc_zeroed(kv_bytes, 256);
            mtp_.vk_v_cache = mtp_.vk_weight_arena.alloc_zeroed(kv_bytes, 256);
            mtp_.vk_eh_in   = mtp_.vk_weight_arena.alloc_zeroed(2 * d_bytes, 256);
            mtp_.vk_emb_in  = mtp_.vk_weight_arena.alloc_zeroed(d_bytes, 256);
            mtp_.vk_h_in    = mtp_.vk_weight_arena.alloc_zeroed(d_bytes, 256);
            ok = ok && mtp_.vk_k_cache.valid() && mtp_.vk_v_cache.valid() &&
                 mtp_.vk_eh_in.valid() && mtp_.vk_emb_in.valid() && mtp_.vk_h_in.valid();
            mtp_.vk_ready = ok;
            if (!ok) {
                mtp_.vk_weight_arena.destroy();
            }
        }
    }
#endif
#if STRIX_HAS_METAL && defined(__APPLE__)
    if (mtl_active_ && mtp_.is_assistant) {
        const bool has_shortlist = !mtp_.shortlist_ids.empty() && mtp_.shortlist_lm_head.valid();
        // Auto-quantize large real F16 assistant sidecars (>= 64 MiB) to Q4_0 on Metal 4
        // (matching Vulkan PR-A/B: cuts 3-step draft reads ~89% while preserving lossless target verify!).
        // Small synthetic F16 test sidecars (< 64 MiB) stay exact F16 unless STRIX_MTP_QUANT overrides.
        size_t raw_f16_bytes = mtp_.assist_pre_proj.byte_size + mtp_.assist_post_proj.byte_size +
                               (has_shortlist ? mtp_.shortlist_lm_head.byte_size : mtp_.assist_tok_embd.byte_size);
        for (const auto& al : mtp_.assist_layers) {
            raw_f16_bytes += al.attn_q.byte_size + al.attn_output.byte_size +
                             al.ffn_gate.byte_size + al.ffn_up.byte_size + al.ffn_down.byte_size;
        }
        GgmlType assist_q_target = (raw_f16_bytes >= (64ULL << 20)) ? GgmlType::Q4_0 : GgmlType::F16;
        if (const char* mq = std::getenv("STRIX_MTP_QUANT"); mq && mq[0] != '\0') {
            if (std::strcmp(mq, "f16") == 0 || std::strcmp(mq, "F16") == 0 || std::strcmp(mq, "none") == 0) {
                assist_q_target = GgmlType::F16;
            } else if (std::strcmp(mq, "q8_0") == 0 || std::strcmp(mq, "Q8_0") == 0) {
                assist_q_target = GgmlType::Q8_0;
            } else if (std::strcmp(mq, "q4_0") == 0 || std::strcmp(mq, "Q4_0") == 0) {
                assist_q_target = GgmlType::Q4_0;
            }
        }
        if (assist_q_target == GgmlType::Q4_0 && !mp_gemv_q4_0_.valid()) assist_q_target = GgmlType::F16;
        if (assist_q_target == GgmlType::Q8_0 && !mp_gemv_q8_0_.valid()) assist_q_target = GgmlType::F16;

        // Zero-copy UMA aliasing over mmap'd `gemma4-assistant` GGUF when staying native F16/quant
        const uint64_t max_buf_len = mtl_.caps().max_buffer_length;
        if (assist_q_target == GgmlType::F16) {
            for (const auto& mf : mtp_.archive.files()) {
                if (mf.borrowed || mf.no_mmap || !mf.mmap_base || mf.file_size == 0) continue;
                const size_t aligned_sz = (mf.file_size + kDarwinPageSize - 1ULL) & ~(kDarwinPageSize - 1ULL);
                if (max_buf_len > 0 && aligned_sz > max_buf_len) continue;
                MetalBufferRef wrapped = mtl_.wrap_no_copy(mf.mmap_base, aligned_sz, nullptr);
                if (wrapped.valid()) {
                    mtp_.mtl_mmap_files.push_back(wrapped);
                }
            }
        }
        auto try_alias_mtp_mmap = [&](const uint8_t* ptr, size_t byte_size, GgmlType t) -> MetalBufferRef {
            if (!ptr || byte_size == 0) return {};
            const size_t align_mask = (t == GgmlType::F16) ? 7ULL : 3ULL;
            const uintptr_t p = reinterpret_cast<uintptr_t>(ptr);
            for (const auto& fb : mtp_.mtl_mmap_files) {
                const uintptr_t base = reinterpret_cast<uintptr_t>(fb.host_ptr);
                if (p >= base && (p - base) + byte_size <= fb.size) {
                    const size_t off = static_cast<size_t>(p - base);
                    if ((off & align_mask) == 0ULL) {
                        MetalBufferRef sub{};
                        sub.mtl_buffer  = fb.mtl_buffer;
                        sub.gpu_address = fb.gpu_address ? (fb.gpu_address + off) : 0;
                        sub.host_ptr    = const_cast<uint8_t*>(ptr);
                        sub.size        = byte_size;
                        sub.offset      = fb.offset + off;
                        sub.is_suballoc = true;
                        sub.is_no_copy  = true;
                        return sub;
                    }
                }
            }
            return {};
        };

        const size_t sl_bytes = mtp_.shortlist_lm_head.byte_size;
        const size_t slab_bytes = mtp_.mtl_mmap_files.empty()
            ? std::max<size_t>(32ULL << 20, sl_bytes + (16ULL << 20))
            : std::max<size_t>(16ULL << 20, sl_bytes + (8ULL << 20));
        mtp_.mtl_weight_arena.init(&mtl_, slab_bytes);

        auto up_vec = [&](const std::vector<float>& v) -> MetalBufferRef {
            if (v.empty()) return {};
            return mtp_.mtl_weight_arena.alloc_copy(v.data(), v.size() * sizeof(float), 256);
        };
        std::vector<uint8_t> quant_tmp;
        auto up_tv = [&](Gemma4TensorView& tv) -> MetalBufferRef {
            if (!tv.valid() || !metal_gemv_supported(tv.type, static_cast<int32_t>(tv.ne[0]))) return {};
            tv.has_mtl_type = false;
            tv.mtl_type     = tv.type;

            if (tv.type == GgmlType::F16 && assist_q_target != GgmlType::F16 &&
                (tv.ne[0] % 32ULL) == 0ULL && tv.ne[1] > 0ULL) {
                const int32_t k_dim = static_cast<int32_t>(tv.ne[0]);
                const int32_t n_dim = static_cast<int32_t>(tv.ne[1]);
                const bool q_ok = (assist_q_target == GgmlType::Q4_0)
                    ? quantize_f16_to_q4_0(tv.host_ptr, k_dim, n_dim, quant_tmp)
                    : quantize_f16_to_q8_0(tv.host_ptr, k_dim, n_dim, quant_tmp);
                if (q_ok) {
                    MetalBufferRef qr = mtp_.mtl_weight_arena.alloc_copy(quant_tmp.data(), quant_tmp.size(), 256);
                    if (qr.valid()) {
                        tv.mtl_type     = assist_q_target;
                        tv.has_mtl_type = true;
                        return qr;
                    }
                    return {};
                }
            }
            MetalBufferRef aliased = try_alias_mtp_mmap(tv.host_ptr, tv.byte_size, tv.type);
            if (aliased.valid()) return aliased;
            return mtp_.mtl_weight_arena.alloc_copy(tv.host_ptr, tv.byte_size, 256);
        };

        mtp_.mtl_assist_output_norm = up_vec(mtp_.assist_output_norm);
        mtp_.mtl_assist_rope_freqs  = up_vec(mtp_.assist_rope_freqs);
        mtp_.mtl_assist_pre_proj    = up_tv(mtp_.assist_pre_proj);
        mtp_.mtl_assist_post_proj   = up_tv(mtp_.assist_post_proj);
        if (has_shortlist) {
            mtp_.mtl_shortlist_lm_head = up_tv(mtp_.shortlist_lm_head);
        } else {
            mtp_.mtl_assist_tok_embd = up_tv(mtp_.assist_tok_embd);
        }

        const bool lm_ok = has_shortlist ? mtp_.mtl_shortlist_lm_head.valid() : mtp_.mtl_assist_tok_embd.valid();
        bool ok = mtp_.mtl_assist_output_norm.valid() &&
                  mtp_.mtl_assist_pre_proj.valid() &&
                  mtp_.mtl_assist_post_proj.valid() &&
                  lm_ok;

        int32_t max_q_dim = 1;
        int32_t max_ffn   = std::max(1, mtp_.assist_ffn_dim);
        for (auto& al : mtp_.assist_layers) {
            max_q_dim = std::max(max_q_dim, mtp_.assist_n_heads * al.head_dim);
            max_ffn   = std::max(max_ffn, al.ffn_dim);
            al.mtl_attn_norm      = up_vec(al.attn_norm);
            al.mtl_attn_q_norm    = up_vec(al.attn_q_norm);
            al.mtl_attn_post_norm = up_vec(al.attn_post_norm);
            al.mtl_ffn_norm       = up_vec(al.ffn_norm);
            al.mtl_ffn_post_norm  = up_vec(al.ffn_post_norm);
            al.mtl_attn_q         = up_tv(al.attn_q);
            al.mtl_attn_output    = up_tv(al.attn_output);
            al.mtl_ffn_gate       = up_tv(al.ffn_gate);
            al.mtl_ffn_up         = up_tv(al.ffn_up);
            al.mtl_ffn_down       = up_tv(al.ffn_down);
            const bool src_kv_ok = (al.src_kv_layer >= 0 &&
                                    al.src_kv_layer < static_cast<int32_t>(kv_states_.size()) &&
                                    kv_states_[static_cast<size_t>(al.src_kv_layer)].mtl_k_cache.valid() &&
                                    kv_states_[static_cast<size_t>(al.src_kv_layer)].mtl_v_cache.valid());
            ok = ok && src_kv_ok &&
                 al.mtl_attn_norm.valid() && al.mtl_attn_q.valid() && al.mtl_attn_output.valid() &&
                 al.mtl_ffn_norm.valid() && al.mtl_ffn_gate.valid() && al.mtl_ffn_up.valid() && al.mtl_ffn_down.valid();
        }

        const size_t d_t_bytes = static_cast<size_t>(weights_.cfg.d_model) * sizeof(float);
        const size_t d_a_bytes = static_cast<size_t>(mtp_.assist_d_model) * sizeof(float);
        const size_t q_bytes   = static_cast<size_t>(max_q_dim) * sizeof(float);
        const size_t ffn_bytes = static_cast<size_t>(max_ffn) * sizeof(float);
        mtp_.mtl_assist_xh        = mtp_.mtl_weight_arena.alloc_zeroed(2 * d_t_bytes, 256);
        mtp_.mtl_assist_x         = mtp_.mtl_weight_arena.alloc_zeroed(d_a_bytes, 256);
        mtp_.mtl_assist_attn_in   = mtp_.mtl_weight_arena.alloc_zeroed(d_a_bytes, 256);
        mtp_.mtl_assist_q         = mtp_.mtl_weight_arena.alloc_zeroed(q_bytes, 256);
        mtp_.mtl_assist_attn_out  = mtp_.mtl_weight_arena.alloc_zeroed(q_bytes, 256);
        mtp_.mtl_assist_attn_proj = mtp_.mtl_weight_arena.alloc_zeroed(d_a_bytes, 256);
        mtp_.mtl_assist_attn_res  = mtp_.mtl_weight_arena.alloc_zeroed(d_a_bytes, 256);
        mtp_.mtl_assist_ffn_in    = mtp_.mtl_weight_arena.alloc_zeroed(d_a_bytes, 256);
        mtp_.mtl_assist_ffn_gate  = mtp_.mtl_weight_arena.alloc_zeroed(ffn_bytes, 256);
        mtp_.mtl_assist_ffn_up    = mtp_.mtl_weight_arena.alloc_zeroed(ffn_bytes, 256);
        mtp_.mtl_assist_ffn_act   = mtp_.mtl_weight_arena.alloc_zeroed(ffn_bytes, 256);
        mtp_.mtl_assist_ffn_out   = mtp_.mtl_weight_arena.alloc_zeroed(d_a_bytes, 256);
        mtp_.mtl_assist_out_norm  = mtp_.mtl_weight_arena.alloc_zeroed(d_a_bytes, 256);
        mtp_.mtl_assist_h_next    = mtp_.mtl_weight_arena.alloc_zeroed(d_t_bytes, 256);
        mtp_.mtl_assist_argmax_out = mtp_.mtl_weight_arena.alloc_zeroed(64, 64);
        mtp_.mtl_assist_pred_ids   = mtp_.mtl_weight_arena.alloc_zeroed(16 * sizeof(int32_t), 64);
        if (has_shortlist && !mtp_.shortlist_ids.empty()) {
            mtp_.mtl_shortlist_ids = mtp_.mtl_weight_arena.alloc_copy(
                mtp_.shortlist_ids.data(), mtp_.shortlist_ids.size() * sizeof(int32_t), 64);
        }
        ok = ok && mtp_.mtl_assist_xh.valid() && mtp_.mtl_assist_x.valid() &&
             mtp_.mtl_assist_q.valid() && mtp_.mtl_assist_attn_out.valid() &&
             mtp_.mtl_assist_ffn_gate.valid() && mtp_.mtl_assist_h_next.valid() &&
             mtp_.mtl_assist_argmax_out.valid();
        mtp_.mtl_ready = ok;
        if (!ok) {
            for (auto& mf : mtp_.mtl_mmap_files) mtl_.free_buffer(mf);
            mtp_.mtl_mmap_files.clear();
            mtp_.mtl_weight_arena.destroy();
        }
    } else if (mtl_active_) {
        const size_t total_w =
            mtp_.eh_proj.byte_size + mtp_.attn_q.byte_size + mtp_.attn_k.byte_size +
            mtp_.attn_v.byte_size + mtp_.attn_output.byte_size +
            mtp_.ffn_gate.byte_size + mtp_.ffn_up.byte_size + mtp_.ffn_down.byte_size +
            mtp_.shortlist_lm_head.byte_size;
        const size_t kv_bytes = static_cast<size_t>(weights_.cfg.max_seq_len) * static_cast<size_t>(mtp_.kv_dim) * sizeof(float);
        mtp_.mtl_weight_arena.init(&mtl_, std::max<size_t>(16ULL << 20, total_w + 2 * kv_bytes + (8ULL << 20)));
        auto up_tv = [&](const Gemma4TensorView& tv) -> MetalBufferRef {
            if (!tv.valid() || !metal_gemv_supported(tv.type, static_cast<int32_t>(tv.ne[0]))) return {};
            return mtp_.mtl_weight_arena.alloc_copy(tv.host_ptr, tv.byte_size, 256);
        };
        mtp_.mtl_enorm            = mtp_.mtl_weight_arena.alloc_copy(mtp_.enorm.data(), mtp_.enorm.size() * sizeof(float), 256);
        mtp_.mtl_hnorm            = mtp_.mtl_weight_arena.alloc_copy(mtp_.hnorm.data(), mtp_.hnorm.size() * sizeof(float), 256);
        mtp_.mtl_shared_head_norm = mtp_.mtl_weight_arena.alloc_copy(mtp_.shared_head_norm.data(), mtp_.shared_head_norm.size() * sizeof(float), 256);
        mtp_.mtl_attn_norm        = mtp_.mtl_weight_arena.alloc_copy(mtp_.attn_norm.data(), mtp_.attn_norm.size() * sizeof(float), 256);
        mtp_.mtl_attn_q_norm      = mtp_.mtl_weight_arena.alloc_copy(mtp_.attn_q_norm.data(), mtp_.attn_q_norm.size() * sizeof(float), 256);
        mtp_.mtl_attn_k_norm      = mtp_.mtl_weight_arena.alloc_copy(mtp_.attn_k_norm.data(), mtp_.attn_k_norm.size() * sizeof(float), 256);
        mtp_.mtl_ffn_norm         = mtp_.mtl_weight_arena.alloc_copy(mtp_.ffn_norm.data(), mtp_.ffn_norm.size() * sizeof(float), 256);
        mtp_.mtl_eh_proj          = up_tv(mtp_.eh_proj);
        mtp_.mtl_attn_q           = up_tv(mtp_.attn_q);
        mtp_.mtl_attn_k           = up_tv(mtp_.attn_k);
        mtp_.mtl_attn_v           = up_tv(mtp_.attn_v);
        mtp_.mtl_attn_output      = up_tv(mtp_.attn_output);
        mtp_.mtl_ffn_gate         = up_tv(mtp_.ffn_gate);
        mtp_.mtl_ffn_up           = up_tv(mtp_.ffn_up);
        mtp_.mtl_ffn_down         = up_tv(mtp_.ffn_down);
        if (mtp_.shortlist_lm_head.valid()) {
            mtp_.mtl_shortlist_lm_head = up_tv(mtp_.shortlist_lm_head);
        }
        const size_t d_bytes = static_cast<size_t>(weights_.cfg.d_model) * sizeof(float);
        mtp_.mtl_k_cache = mtp_.mtl_weight_arena.alloc_zeroed(kv_bytes, 256);
        mtp_.mtl_v_cache = mtp_.mtl_weight_arena.alloc_zeroed(kv_bytes, 256);
        mtp_.mtl_eh_in   = mtp_.mtl_weight_arena.alloc_zeroed(2 * d_bytes, 256);
        mtp_.mtl_emb_in  = mtp_.mtl_weight_arena.alloc_zeroed(d_bytes, 256);
        mtp_.mtl_h_in    = mtp_.mtl_weight_arena.alloc_zeroed(d_bytes, 256);
        mtp_.mtl_ready = !mtp_.use_swiglu &&
                         mtp_.mtl_eh_proj.valid() && mtp_.mtl_attn_q.valid() && mtp_.mtl_attn_k.valid() &&
                         mtp_.mtl_attn_v.valid() && mtp_.mtl_attn_output.valid() &&
                         mtp_.mtl_ffn_gate.valid() && mtp_.mtl_ffn_up.valid() && mtp_.mtl_ffn_down.valid() &&
                         mtp_.mtl_k_cache.valid() && mtp_.mtl_v_cache.valid() &&
                         mtp_.mtl_eh_in.valid() && mtp_.mtl_emb_in.valid() && mtp_.mtl_h_in.valid();
        if (!mtp_.mtl_ready) {
            mtp_.mtl_weight_arena.destroy();
        }
    }
#endif
    return mtp_.vk_ready
#if STRIX_HAS_METAL && defined(__APPLE__)
        || mtp_.mtl_ready
#endif
        ;
}

bool Gemma4Runner::init_mtp_from_archive(std::string* err) {
    const Gemma4Config& cfg = weights_.cfg;
    const GgufArchive& ar = mtp_.archive;

    auto load_req_vec = [&](const std::string& name, std::vector<float>& out) -> bool {
        const GgufTensorInfo* ti = ar.find_tensor(name);
        if (!ti) { if (err) *err = "MTP sidecar missing tensor: " + name; return false; }
        return load_float_vec(ti, out, err);
    };

    auto build_shortlist = [&](const Gemma4TensorView& lm_src, int32_t lm_k) {
        if (!opts_.use_mtp_shortlist || opts_.mtp_shortlist_rows < 4 ||
            !lm_src.valid() || lm_src.host_ptr == nullptr) {
            return;
        }
        const int32_t target_rows = (opts_.mtp_shortlist_rows / 4) * 4;
        if (target_rows < 4 || cfg.vocab_size <= target_rows) return;
        const int32_t n_tok_vocab = std::min(cfg.vocab_size, tokenizer_.vocab_size());
        std::vector<uint8_t> seen(static_cast<size_t>(cfg.vocab_size), 0);
        mtp_.shortlist_ids.clear();
        mtp_.shortlist_ids.reserve(static_cast<size_t>(target_rows));

        auto try_add = [&](int32_t id) {
            if (id < 0 || id >= cfg.vocab_size) return;
            if (static_cast<int32_t>(mtp_.shortlist_ids.size()) >= target_rows) return;
            if (seen[static_cast<size_t>(id)]) return;
            seen[static_cast<size_t>(id)] = 1;
            mtp_.shortlist_ids.push_back(id);
        };
        auto is_short_pure_ascii = [](const std::string& p) -> bool {
            if (p.empty() || p.size() > 2) return false;
            for (unsigned char c : p) {
                const bool ok = (c >= 0x20 && c <= 0x7E) || c == '\n' || c == '\r' || c == '\t';
                if (!ok) return false;
            }
            return true;
        };

        // PR-B FR-Spec (arXiv:2502.14856): use frequency-ranked token IDs when available!
        // Priority: 1) STRIX_FRSPEC_BIN override (raw little-endian uint32_t[]),
        //           2) Embedded zero-leakage Gemma 4 top-32K table (99.95% coverage @ 16K for vocab==262144),
        //           3) Tokenizer special + short-ASCII + sequential fallback for synthetic/non-262K vocabs.
        bool loaded_frspec = false;
        if (const char* env_bin = std::getenv("STRIX_FRSPEC_BIN")) {
            if (env_bin[0] != '\0') {
                if (FILE* fp = std::fopen(env_bin, "rb")) {
                    uint32_t buf[1024];
                    while (static_cast<int32_t>(mtp_.shortlist_ids.size()) < target_rows) {
                        const size_t nread = std::fread(buf, sizeof(uint32_t), 1024, fp);
                        if (nread == 0) break;
                        for (size_t i = 0; i < nread; ++i) {
                            try_add(static_cast<int32_t>(buf[i]));
                        }
                    }
                    std::fclose(fp);
                    loaded_frspec = !mtp_.shortlist_ids.empty();
                }
            }
        }
        if (!loaded_frspec && cfg.vocab_size == 262144) {
            for (int32_t id = 0; id < n_tok_vocab && static_cast<int32_t>(mtp_.shortlist_ids.size()) < target_rows; ++id) {
                if (tokenizer_.is_stop_token(id)) {
                    try_add(id);
                }
            }
            for (uint32_t i = 0; i < kGemma4FrSpecTop32KCount && static_cast<int32_t>(mtp_.shortlist_ids.size()) < target_rows; ++i) {
                try_add(static_cast<int32_t>(kGemma4FrSpecTop32K[i]));
            }
            loaded_frspec = true;
        }
        if (!loaded_frspec) {
            for (int32_t id = 0; id < n_tok_vocab && static_cast<int32_t>(mtp_.shortlist_ids.size()) < target_rows; ++id) {
                if (tokenizer_.is_special_token(id) || tokenizer_.is_stop_token(id)) {
                    try_add(id);
                    continue;
                }
                if (is_short_pure_ascii(tokenizer_.decode_token(id, false))) {
                    try_add(id);
                }
            }
        }
        for (int32_t id = 0; id < cfg.vocab_size && static_cast<int32_t>(mtp_.shortlist_ids.size()) < target_rows; ++id) {
            try_add(id);
        }
        const size_t n_short = (mtp_.shortlist_ids.size() / 4u) * 4u;
        mtp_.shortlist_ids.resize(n_short);
        if (n_short >= 4u) {
            const size_t row_bytes = ggml_row_bytes(lm_src.type, static_cast<uint64_t>(lm_k));
            mtp_.shortlist_lm_head_bytes.resize(n_short * row_bytes);
            for (size_t i = 0; i < n_short; ++i) {
                const int32_t tid = mtp_.shortlist_ids[i];
                std::memcpy(mtp_.shortlist_lm_head_bytes.data() + i * row_bytes,
                            lm_src.host_ptr + static_cast<size_t>(tid) * row_bytes,
                            row_bytes);
            }
            mtp_.shortlist_lm_head.host_ptr  = mtp_.shortlist_lm_head_bytes.data();
            mtp_.shortlist_lm_head.type      = lm_src.type;
            mtp_.shortlist_lm_head.ne[0]     = static_cast<uint64_t>(lm_k);
            mtp_.shortlist_lm_head.ne[1]     = static_cast<uint64_t>(n_short);
            mtp_.shortlist_lm_head.ne[2]     = 1;
            mtp_.shortlist_lm_head.ne[3]     = 1;
            mtp_.shortlist_lm_head.byte_size = mtp_.shortlist_lm_head_bytes.size();
            mtp_.shortlist_lm_head.bda       = 0;
        } else {
            mtp_.shortlist_ids.clear();
        }
    };

    // Detect Google's 4-layer shared-KV `gemma4-assistant` MTP sidecar schema
    const std::string mtp_arch = ar.get_str("general.architecture");
    const bool is_assistant = (mtp_arch == "gemma4-assistant") ||
                              (ar.find_tensor("nextn.pre_projection.weight") != nullptr) ||
                              (ar.find_tensor("blk.0.nextn.pre_projection.weight") != nullptr);
    if (is_assistant) {
        const std::string ap = mtp_arch.empty() ? "gemma4-assistant" : mtp_arch;
        auto get_i32 = [&](const std::string& suf, int32_t def) -> int32_t {
            if (ar.has_kv(ap + "." + suf)) return ar.get_i32(ap + "." + suf, def);
            if (ar.has_kv("gemma4-assistant." + suf)) return ar.get_i32("gemma4-assistant." + suf, def);
            return def;
        };
        auto get_f32 = [&](const std::string& suf, float def) -> float {
            if (ar.has_kv(ap + "." + suf)) return ar.get_f32(ap + "." + suf, def);
            if (ar.has_kv("gemma4-assistant." + suf)) return ar.get_f32("gemma4-assistant." + suf, def);
            return def;
        };

        const int32_t n_layers = get_i32("block_count", 4);
        const int32_t d_assist = get_i32("embedding_length", 1024);
        const int32_t d_out    = get_i32("embedding_length_out", cfg.d_model);
        const int32_t ffn_dim  = get_i32("feed_forward_length", 8192);
        const int32_t n_heads  = get_i32("attention.head_count", 16);
        const int32_t hd_swa   = get_i32("attention.key_length_swa", 256);
        const int32_t hd_glob  = get_i32("attention.key_length", 512);
        if (n_layers <= 0 || d_assist <= 0 || n_heads <= 0) {
            if (err) *err = "Invalid gemma4-assistant dimensions";
            destroy_mtp();
            return false;
        }
        if (d_out != cfg.d_model) {
            if (err) {
                *err = "gemma4-assistant embedding_length_out (" + std::to_string(d_out) +
                       ") does not match target d_model (" + std::to_string(cfg.d_model) + ")";
            }
            destroy_mtp();
            return false;
        }

        // Resolve target's last owning SWA and Global KV cache layers for zero-copy KV sharing
        int32_t src_swa = -1;
        int32_t src_glob = -1;
        for (int32_t l = cfg.n_layers - 1; l >= 0; --l) {
            if (!kv_states_[static_cast<size_t>(l)].owns_cache) continue;
            if (weights_.layers[static_cast<size_t>(l)].is_swa) {
                if (src_swa < 0) src_swa = l;
            } else {
                if (src_glob < 0) src_glob = l;
            }
        }

        mtp_.is_assistant              = true;
        mtp_.use_post_norm_hidden      = true;
        mtp_.assist_d_model            = d_assist;
        mtp_.assist_n_layers           = n_layers;
        mtp_.assist_n_heads            = n_heads;
        mtp_.assist_ffn_dim            = ffn_dim;
        mtp_.assist_sliding_window     = get_i32("attention.sliding_window", cfg.sliding_window);
        mtp_.assist_rope_freq_base     = get_f32("rope.freq_base", 1000000.0f);
        mtp_.assist_rope_freq_base_swa = get_f32("rope.freq_base_swa", 10000.0f);
        mtp_.assist_rope_dim           = get_i32("rope.dimension_count", hd_glob);
        mtp_.assist_rope_dim_swa       = get_i32("rope.dimension_count_swa", hd_swa);
        mtp_.assist_src_swa_layer      = src_swa;
        mtp_.assist_src_global_layer   = src_glob;
        mtp_.rms_eps                   = get_f32("attention.layer_norm_rms_epsilon", cfg.rms_eps);
        mtp_.attn_scale                = get_f32("attention_scale", 1.0f);

        const GgufTensorInfo* pre_ti  = find_first_tensor(ar, {"nextn.pre_projection.weight", "blk.0.nextn.pre_projection.weight"});
        const GgufTensorInfo* post_ti = find_first_tensor(ar, {"nextn.post_projection.weight"});
        const GgufTensorInfo* emb_ti  = find_first_tensor(ar, {"output.weight", "token_embd.weight"});
        if (!pre_ti || !pre_ti->host_ptr || !post_ti || !post_ti->host_ptr || !emb_ti || !emb_ti->host_ptr) {
            if (err) *err = "gemma4-assistant missing pre_projection, post_projection, or token_embd.weight";
            destroy_mtp();
            return false;
        }
        if (static_cast<int32_t>(emb_ti->ne[1]) != cfg.vocab_size || static_cast<int32_t>(emb_ti->ne[0]) != d_assist) {
            if (err) *err = "gemma4-assistant token_embd.weight shape mismatch with target vocab_size / assist d_model";
            destroy_mtp();
            return false;
        }
        mtp_.assist_pre_proj  = make_view(pre_ti);
        mtp_.assist_post_proj = make_view(post_ti);
        mtp_.assist_tok_embd  = make_view(emb_ti);

        if (!load_req_vec("output_norm.weight", mtp_.assist_output_norm)) {
            destroy_mtp();
            return false;
        }
        if (const GgufTensorInfo* rf_ti = ar.find_tensor("rope_freqs.weight")) {
            if (!load_float_vec(rf_ti, mtp_.assist_rope_freqs, err)) {
                destroy_mtp();
                return false;
            }
        }

        std::vector<bool> swa_pat = ar.get_bool_arr(ap + ".attention.sliding_window_pattern");
        if (swa_pat.empty()) swa_pat = ar.get_bool_arr("gemma4-assistant.attention.sliding_window_pattern");
        if (swa_pat.empty()) {
            auto u32p = ar.get_u32_arr(ap + ".attention.sliding_window_pattern");
            if (u32p.empty()) u32p = ar.get_u32_arr("gemma4-assistant.attention.sliding_window_pattern");
            for (uint32_t v : u32p) swa_pat.push_back(v != 0u);
        }
        std::vector<int32_t> kvh_pat = ar.get_i32_arr(ap + ".attention.head_count_kv");
        if (kvh_pat.empty()) kvh_pat = ar.get_i32_arr("gemma4-assistant.attention.head_count_kv");
        if (kvh_pat.empty()) {
            auto u32k = ar.get_u32_arr(ap + ".attention.head_count_kv");
            if (u32k.empty()) u32k = ar.get_u32_arr("gemma4-assistant.attention.head_count_kv");
            for (uint32_t v : u32k) kvh_pat.push_back(static_cast<int32_t>(v));
        }
        const int32_t kvh_scalar = kvh_pat.empty() ? get_i32("attention.head_count_kv", 0) : 0;

        mtp_.assist_layers.resize(static_cast<size_t>(n_layers));
        for (int32_t i = 0; i < n_layers; ++i) {
            Gemma4MtpAssistantLayer& al = mtp_.assist_layers[static_cast<size_t>(i)];
            const std::string lp = "blk." + std::to_string(i) + ".";
            al.is_swa = (static_cast<size_t>(i) < swa_pat.size()) ? swa_pat[static_cast<size_t>(i)] : (i + 1 < n_layers);
            al.head_dim = al.is_swa ? hd_swa : hd_glob;
            al.n_kv_heads = (static_cast<size_t>(i) < kvh_pat.size())
                ? kvh_pat[static_cast<size_t>(i)]
                : (kvh_scalar > 0 ? kvh_scalar : (al.is_swa ? 8 : 2));
            al.src_kv_layer = al.is_swa ? src_swa : src_glob;

            if (al.src_kv_layer < 0 || al.src_kv_layer >= cfg.n_layers) {
                if (err) *err = "gemma4-assistant layer " + std::to_string(i) + " could not find matching target KV cache layer";
                destroy_mtp();
                return false;
            }
            const Gemma4LayerKvState& src_kv = kv_states_[static_cast<size_t>(al.src_kv_layer)];
            if (src_kv.n_kv_heads != al.n_kv_heads || src_kv.head_dim != al.head_dim) {
                if (err) {
                    *err = "gemma4-assistant layer " + std::to_string(i) + " KV shape mismatch (assist " +
                           std::to_string(al.n_kv_heads) + "x" + std::to_string(al.head_dim) + " vs target " +
                           std::to_string(src_kv.n_kv_heads) + "x" + std::to_string(src_kv.head_dim) + ")";
                }
                destroy_mtp();
                return false;
            }

            if (!load_req_vec(lp + "attn_norm.weight", al.attn_norm) ||
                !load_req_vec(lp + "attn_q_norm.weight", al.attn_q_norm) ||
                !load_req_vec(lp + "ffn_norm.weight", al.ffn_norm)) {
                destroy_mtp();
                return false;
            }
            if (const GgufTensorInfo* apn = find_first_tensor(ar, {lp + "post_attention_norm.weight", lp + "attn_post_norm.weight"})) {
                if (!load_float_vec(apn, al.attn_post_norm, err)) { destroy_mtp(); return false; }
            }
            if (const GgufTensorInfo* fpn = find_first_tensor(ar, {lp + "post_ffw_norm.weight", lp + "ffn_post_norm.weight"})) {
                if (!load_float_vec(fpn, al.ffn_post_norm, err)) { destroy_mtp(); return false; }
            }
            if (const GgufTensorInfo* los = ar.find_tensor(lp + "layer_output_scale.weight")) {
                std::vector<float> svec;
                if (!load_float_vec(los, svec, err)) { destroy_mtp(); return false; }
                if (!svec.empty()) {
                    al.has_output_scale = true;
                    al.output_scale     = svec[0];
                }
            }
            if (!al.is_swa && mtp_.assist_rope_freqs.empty()) {
                if (const GgufTensorInfo* lrf = ar.find_tensor(lp + "rope_freqs.weight")) {
                    if (!load_float_vec(lrf, mtp_.assist_rope_freqs, err)) { destroy_mtp(); return false; }
                }
            }

            const GgufTensorInfo* q_ti  = ar.find_tensor(lp + "attn_q.weight");
            const GgufTensorInfo* o_ti  = find_first_tensor(ar, {lp + "attn_output.weight", lp + "attn_wo.weight"});
            const GgufTensorInfo* fg_ti = ar.find_tensor(lp + "ffn_gate.weight");
            const GgufTensorInfo* fu_ti = ar.find_tensor(lp + "ffn_up.weight");
            const GgufTensorInfo* fd_ti = ar.find_tensor(lp + "ffn_down.weight");
            if (!q_ti || !q_ti->host_ptr || !o_ti || !o_ti->host_ptr ||
                !fg_ti || !fg_ti->host_ptr || !fu_ti || !fu_ti->host_ptr || !fd_ti || !fd_ti->host_ptr) {
                if (err) *err = "gemma4-assistant missing projection tensor(s) in " + lp;
                destroy_mtp();
                return false;
            }
            al.attn_q      = make_view(q_ti);
            al.attn_output = make_view(o_ti);
            al.ffn_gate    = make_view(fg_ti);
            al.ffn_up      = make_view(fu_ti);
            al.ffn_down    = make_view(fd_ti);
            al.ffn_dim     = static_cast<int32_t>(fg_ti->ne[1]);
        }

        const size_t max_s = static_cast<size_t>(cfg.max_seq_len);
        const size_t d_sz  = static_cast<size_t>(cfg.d_model);
        mtp_.committed_toks.assign(max_s, -1);
        mtp_.trunk_h_hist.assign(max_s * d_sz, 0.0f);
        mtp_.last_verify_hidden.assign(static_cast<size_t>(DraftTree::kMaxNodes) * d_sz, 0.0f);
        mtp_.kv_pos = 0;
        mtp_.rounds = 0;
        mtp_.accepted_tokens = 0;
        mtp_.loaded = true;

        build_shortlist(mtp_.assist_tok_embd, d_assist);
        (void)init_mtp_gpu_resources();
        mtp_drafter_ = std::make_unique<Gemma4MtpDrafter>(this, mtp_.depth);
        return true;
    }

    int32_t blk_idx = ar.get_i32("gemma4.mtp.block_index", -1);
    if (blk_idx < 0) {
        for (const auto& ti : ar.tensors()) {
            const size_t pos = ti.name.find(".nextn.eh_proj.weight");
            if (pos != std::string::npos && ti.name.compare(0, 4, "blk.") == 0) {
                blk_idx = std::atoi(ti.name.c_str() + 4);
                break;
            }
        }
    }
    if (blk_idx < 0) {
        if (err) *err = "Gemma 4 MTP sidecar missing gemma4.mtp.block_index and nextn.eh_proj.weight";
        return false;
    }
    const std::string p = "blk." + std::to_string(blk_idx) + ".";
    mtp_.block_idx            = blk_idx;
    mtp_.n_heads              = ar.get_i32("gemma4.attention.head_count", cfg.n_heads);
    mtp_.n_kv_heads           = ar.get_i32("gemma4.attention.head_count_kv", cfg.n_kv_heads);
    mtp_.head_dim             = ar.get_i32("gemma4.attention.key_length", 256);
    mtp_.ffn_dim              = ar.get_i32("gemma4.feed_forward_length", cfg.ffn_dim);
    mtp_.kv_dim               = mtp_.n_kv_heads * mtp_.head_dim;
    mtp_.rope_freq_base       = ar.get_f32("gemma4.rope.freq_base", 10000.0f);
    mtp_.rms_eps              = ar.get_f32("gemma4.attention.layer_norm_rms_epsilon", cfg.rms_eps);
    mtp_.attn_scale           = ar.get_f32("gemma4.mtp.attn_scale", 1.0f / std::sqrt(static_cast<float>(std::max(1, mtp_.head_dim))));
    mtp_.v_norm               = (ar.get_i32("gemma4.mtp.v_norm", 1) != 0);
    mtp_.use_post_norm_hidden = (ar.get_i32("gemma4.mtp.use_post_norm_hidden", 1) != 0);
    mtp_.use_swiglu           = (ar.get_str("gemma4.mtp.ffn_activation", "geglu") == "swiglu");

    auto load_mat_bf16_if_f16 = [&](const std::string& name, std::vector<uint16_t>& bf16_buf, Gemma4TensorView& out_view) -> bool {
        const GgufTensorInfo* ti = ar.find_tensor(name);
        if (!ti || !ti->host_ptr) { if (err) *err = "MTP sidecar missing tensor: " + name; return false; }
        if (ti->type == GgmlType::F16) {
            const size_t n = static_cast<size_t>(ti->ne[0]) * static_cast<size_t>(ti->ne[1]);
            bf16_buf.resize(n);
            const uint16_t* src = reinterpret_cast<const uint16_t*>(ti->host_ptr);
            for (size_t i = 0; i < n; ++i) bf16_buf[i] = f32_to_bf16_rn(fp16_to_fp32(src[i]));
            out_view.host_ptr  = reinterpret_cast<const uint8_t*>(bf16_buf.data());
            out_view.type      = GgmlType::BF16;
            out_view.ne[0]     = ti->ne[0];
            out_view.ne[1]     = ti->ne[1];
            out_view.ne[2]     = ti->ne[2];
            out_view.ne[3]     = ti->ne[3];
            out_view.byte_size = n * sizeof(uint16_t);
            return true;
        }
        out_view = make_view(ti);
        return true;
    };

    bool ok = load_req_vec(p + "nextn.enorm.weight", mtp_.enorm) &&
              load_req_vec(p + "nextn.hnorm.weight", mtp_.hnorm) &&
              load_req_vec(p + "nextn.shared_head_norm.weight", mtp_.shared_head_norm) &&
              load_req_vec(p + "attn_norm.weight", mtp_.attn_norm) &&
              load_req_vec(p + "attn_q_norm.weight", mtp_.attn_q_norm) &&
              load_req_vec(p + "attn_k_norm.weight", mtp_.attn_k_norm) &&
              load_req_vec(p + "ffn_norm.weight", mtp_.ffn_norm) &&
              load_mat_bf16_if_f16(p + "nextn.eh_proj.weight", mtp_.bf16_eh_proj, mtp_.eh_proj) &&
              load_mat_bf16_if_f16(p + "attn_q.weight", mtp_.bf16_attn_q, mtp_.attn_q) &&
              load_mat_bf16_if_f16(p + "attn_k.weight", mtp_.bf16_attn_k, mtp_.attn_k) &&
              load_mat_bf16_if_f16(p + "attn_v.weight", mtp_.bf16_attn_v, mtp_.attn_v) &&
              load_mat_bf16_if_f16(p + "attn_output.weight", mtp_.bf16_attn_output, mtp_.attn_output) &&
              load_mat_bf16_if_f16(p + "ffn_gate.weight", mtp_.bf16_ffn_gate, mtp_.ffn_gate) &&
              load_mat_bf16_if_f16(p + "ffn_up.weight", mtp_.bf16_ffn_up, mtp_.ffn_up) &&
              load_mat_bf16_if_f16(p + "ffn_down.weight", mtp_.bf16_ffn_down, mtp_.ffn_down);
    if (!ok) {
        destroy_mtp();
        return false;
    }

    const size_t max_s = static_cast<size_t>(cfg.max_seq_len);
    const size_t d_sz  = static_cast<size_t>(cfg.d_model);
    mtp_.committed_toks.assign(max_s, -1);
    mtp_.trunk_h_hist.assign(max_s * d_sz, 0.0f);
    mtp_.last_verify_hidden.assign(static_cast<size_t>(DraftTree::kMaxNodes) * d_sz, 0.0f);
    mtp_.k_cache.assign(max_s * static_cast<size_t>(mtp_.kv_dim), 0.0f);
    mtp_.v_cache.assign(max_s * static_cast<size_t>(mtp_.kv_dim), 0.0f);
    mtp_.kv_pos = 0;
    mtp_.rounds = 0;
    mtp_.accepted_tokens = 0;
    mtp_.loaded = true;

    build_shortlist(weights_.output, cfg.d_model);

    (void)init_mtp_gpu_resources();
    mtp_drafter_ = std::make_unique<Gemma4MtpDrafter>(this, mtp_.depth);
    return true;
}

bool Gemma4Runner::load_mtp_sidecar(const std::string& mtp_path, std::string* err) {
    if (!initialized_) {
        if (err) *err = "Gemma4Runner must be initialized before load_mtp_sidecar.";
        return false;
    }
    destroy_mtp();
    if (!mtp_.archive.open(mtp_path, err)) return false;
    return init_mtp_from_archive(err);
}

bool Gemma4Runner::load_mtp_sidecar_buffer(const uint8_t* data, size_t size, std::string* err) {
    if (!initialized_) {
        if (err) *err = "Gemma4Runner must be initialized before load_mtp_sidecar_buffer.";
        return false;
    }
    destroy_mtp();
    if (!mtp_.archive.open_buffer(data, size, err)) return false;
    return init_mtp_from_archive(err);
}

bool Gemma4Runner::mtp_step_cpu(int32_t pos, int32_t tok_id, const float* prev_h, float* out_h, bool emit_logits, int32_t* out_tok) {
    const Gemma4Config& cfg = weights_.cfg;
    if (!mtp_.loaded || pos < 0 || pos >= cfg.max_seq_len || tok_id < 0 || tok_id >= cfg.vocab_size || !prev_h) {
        return false;
    }
    const int32_t E = cfg.d_model;
    const int32_t hd = mtp_.head_dim;
    const int32_t q_dim = mtp_.n_heads * hd;
    const int32_t kv_dim = mtp_.kv_dim;
    const int32_t ffn = mtp_.ffn_dim;

    std::vector<float> emb(static_cast<size_t>(E));
    const size_t emb_rb = ggml_row_bytes(weights_.tok_embd.type, static_cast<uint64_t>(E));
    dequant_row(weights_.tok_embd.type, weights_.tok_embd.host_ptr + static_cast<size_t>(tok_id) * emb_rb, emb.data(), E);
    const float emb_scale = std::sqrt(static_cast<float>(E));
    for (int32_t i = 0; i < E; ++i) emb[static_cast<size_t>(i)] *= emb_scale;

    std::vector<float> eh(static_cast<size_t>(2 * E));
    rms_norm(emb.data(), mtp_.enorm.data(), eh.data(), E, mtp_.rms_eps);
    rms_norm(prev_h, mtp_.hnorm.data(), eh.data() + E, E, mtp_.rms_eps);

    std::vector<float> hidden(static_cast<size_t>(E));
    matvec_cpu(mtp_.eh_proj, eh.data(), hidden.data(), 2 * E, E, dequant_tmp_);

    std::vector<float> norm(static_cast<size_t>(std::max({E, ffn})));
    rms_norm(hidden.data(), mtp_.attn_norm.data(), norm.data(), E, mtp_.rms_eps);

    std::vector<float> q(static_cast<size_t>(q_dim));
    std::vector<float> k(static_cast<size_t>(kv_dim));
    std::vector<float> v(static_cast<size_t>(kv_dim));
    matvec_cpu(mtp_.attn_q, norm.data(), q.data(), E, q_dim, dequant_tmp_);
    matvec_cpu(mtp_.attn_k, norm.data(), k.data(), E, kv_dim, dequant_tmp_);
    matvec_cpu(mtp_.attn_v, norm.data(), v.data(), E, kv_dim, dequant_tmp_);

    for (int32_t h = 0; h < mtp_.n_heads; ++h) {
        float* qh = q.data() + static_cast<size_t>(h) * hd;
        rms_norm(qh, mtp_.attn_q_norm.data(), qh, hd, mtp_.rms_eps);
    }
    apply_rope_neox(q.data(), mtp_.n_heads, hd, hd, pos, mtp_.rope_freq_base, nullptr, 0, rope_cos_, rope_sin_);

    for (int32_t h = 0; h < mtp_.n_kv_heads; ++h) {
        float* kh = k.data() + static_cast<size_t>(h) * hd;
        rms_norm(kh, mtp_.attn_k_norm.data(), kh, hd, mtp_.rms_eps);
        if (mtp_.v_norm) {
            float* vh = v.data() + static_cast<size_t>(h) * hd;
            rms_norm(vh, nullptr, vh, hd, mtp_.rms_eps);
        }
    }
    apply_rope_neox(k.data(), mtp_.n_kv_heads, hd, hd, pos, mtp_.rope_freq_base, nullptr, 0, rope_cos_, rope_sin_);
    std::memcpy(mtp_.k_cache.data() + static_cast<size_t>(pos) * kv_dim, k.data(), static_cast<size_t>(kv_dim) * sizeof(float));
    std::memcpy(mtp_.v_cache.data() + static_cast<size_t>(pos) * kv_dim, v.data(), static_cast<size_t>(kv_dim) * sizeof(float));

    if (!emit_logits) return true;

    std::vector<float> attn_out(static_cast<size_t>(q_dim), 0.0f);
    const int32_t group = std::max(1, mtp_.n_heads / mtp_.n_kv_heads);
    std::vector<float> sc(static_cast<size_t>(pos + 1));
    for (int32_t h = 0; h < mtp_.n_heads; ++h) {
        const int32_t kvh = h / group;
        const float* qh = q.data() + static_cast<size_t>(h) * hd;
        float mx = -std::numeric_limits<float>::infinity();
        for (int32_t t = 0; t <= pos; ++t) {
            const float* kt = mtp_.k_cache.data() + (static_cast<size_t>(t) * kv_dim + static_cast<size_t>(kvh) * hd);
            float dp = 0.0f;
            for (int32_t d = 0; d < hd; ++d) dp += qh[d] * kt[d];
            dp *= mtp_.attn_scale;
            sc[static_cast<size_t>(t)] = dp;
            if (dp > mx) mx = dp;
        }
        float sum_e = 0.0f;
        for (int32_t t = 0; t <= pos; ++t) {
            const float e = std::exp(sc[static_cast<size_t>(t)] - mx);
            sc[static_cast<size_t>(t)] = e;
            sum_e += e;
        }
        const float inv = sum_e > 0.0f ? (1.0f / sum_e) : 0.0f;
        float* oh = attn_out.data() + static_cast<size_t>(h) * hd;
        for (int32_t t = 0; t <= pos; ++t) {
            const float w = sc[static_cast<size_t>(t)] * inv;
            const float* vt = mtp_.v_cache.data() + (static_cast<size_t>(t) * kv_dim + static_cast<size_t>(kvh) * hd);
            for (int32_t d = 0; d < hd; ++d) oh[d] += w * vt[d];
        }
    }

    std::vector<float> proj(static_cast<size_t>(E));
    matvec_cpu(mtp_.attn_output, attn_out.data(), proj.data(), q_dim, E, dequant_tmp_);
    for (int32_t i = 0; i < E; ++i) hidden[static_cast<size_t>(i)] += proj[static_cast<size_t>(i)];

    rms_norm(hidden.data(), mtp_.ffn_norm.data(), norm.data(), E, mtp_.rms_eps);
    std::vector<float> fg(static_cast<size_t>(ffn)), fu(static_cast<size_t>(ffn)), fa(static_cast<size_t>(ffn));
    matvec_cpu(mtp_.ffn_gate, norm.data(), fg.data(), E, ffn, dequant_tmp_);
    matvec_cpu(mtp_.ffn_up,   norm.data(), fu.data(), E, ffn, dequant_tmp_);
    for (int32_t i = 0; i < ffn; ++i) {
        const float g = fg[static_cast<size_t>(i)];
        fa[static_cast<size_t>(i)] = (mtp_.use_swiglu ? silu_f32(g) : gelu_tanh(g)) * fu[static_cast<size_t>(i)];
    }
    matvec_cpu(mtp_.ffn_down, fa.data(), proj.data(), ffn, E, dequant_tmp_);
    for (int32_t i = 0; i < E; ++i) out_h[i] = hidden[static_cast<size_t>(i)] + proj[static_cast<size_t>(i)];

    rms_norm(out_h, mtp_.shared_head_norm.data(), norm.data(), E, mtp_.rms_eps);
    const bool use_sl = !mtp_.shortlist_ids.empty() && mtp_.shortlist_lm_head.valid();
    const int32_t lm_rows = use_sl ? static_cast<int32_t>(mtp_.shortlist_ids.size()) : cfg.vocab_size;
    const Gemma4TensorView& lm_w = use_sl ? mtp_.shortlist_lm_head : weights_.output;
    matvec_cpu(lm_w, norm.data(), logits_buf_.data(), E, lm_rows, dequant_tmp_);
    // Skip final_logit_softcapping for greedy argmax (cap * tanh(x / cap) is strictly monotonic)
    if (out_tok) {
        const int32_t best = avx512::sample_greedy(logits_buf_.data(), lm_rows, nullptr);
        *out_tok = (use_sl && best >= 0 && best < lm_rows)
            ? mtp_.shortlist_ids[static_cast<size_t>(best)]
            : best;
    }
    return true;
}

bool Gemma4Runner::mtp_step_vulkan(int32_t pos, int32_t tok_id, const float* prev_h, float* out_h, bool emit_logits, int32_t* out_tok) {
#if STRIX_HAS_VULKAN
    if (!vk_active_ || !mtp_.vk_ready) return false;
    const Gemma4Config& cfg = weights_.cfg;
    const int32_t E = cfg.d_model;
    const uint32_t uE = static_cast<uint32_t>(E);
    const uint32_t uH = static_cast<uint32_t>(mtp_.n_heads);
    const uint32_t uKvH = static_cast<uint32_t>(mtp_.n_kv_heads);
    const uint32_t uHd = static_cast<uint32_t>(mtp_.head_dim);
    const uint32_t uQ = uH * uHd;
    const uint32_t uKv = uKvH * uHd;
    const uint32_t uFfn = static_cast<uint32_t>(mtp_.ffn_dim);
    const size_t d_bytes = static_cast<size_t>(E) * sizeof(float);

    float* x_host = static_cast<float*>(vk_x_host_.host_ptr);
    const size_t emb_rb = ggml_row_bytes(weights_.tok_embd.type, static_cast<uint64_t>(E));
    dequant_row(weights_.tok_embd.type, weights_.tok_embd.host_ptr + static_cast<size_t>(tok_id) * emb_rb, x_host, E);
    const float emb_scale = std::sqrt(static_cast<float>(E));
    for (int32_t i = 0; i < E; ++i) x_host[i] *= emb_scale;
    std::memcpy(x_host + E, prev_h, d_bytes);

    auto cmd_copy = [&](const VkBufferRef& src, const VkBufferRef& dst, size_t bytes, size_t src_off = 0, size_t dst_off = 0) {
        VkBufferCopy cp{src.offset + src_off, dst.offset + dst_off, bytes};
        vkCmdCopyBuffer(vk_cb_, src.buffer, dst.buffer, 1, &cp);
    };
    auto cmd_rmsnorm = [&](uint64_t xa, uint64_t wa, uint64_t ya, uint32_t dim) {
        PcGemma4Ops pc{xa, wa, ya, 0, 0, 0u, 0u, dim, 1u, 0u, 0u, mtp_.rms_eps, 1.0f};
        rt_.cmd_dispatch(vk_cb_, p_gemma4_ops_, &pc, sizeof(pc), 1u, 1u, 1u);
    };
    auto cmd_add = [&](uint64_t a, uint64_t b, uint64_t c, uint32_t n) {
        PcGemma4Ops pc{a, b, c, 0, 0, 3u, 0u, n, 0u, 0u, 0u, 0.0f, 0.0f};
        rt_.cmd_dispatch(vk_cb_, p_gemma4_ops_, &pc, sizeof(pc), (n + 255u) / 256u, 1u, 1u);
    };

    rt_.begin_cmd(vk_cb_, true);
    cmd_copy(vk_x_host_, mtp_.vk_emb_in, d_bytes, 0, 0);
    cmd_copy(vk_x_host_, mtp_.vk_h_in, d_bytes, d_bytes, 0);
    rt_.cmd_barrier_transfer_to_compute(vk_cb_);

    cmd_rmsnorm(mtp_.vk_emb_in.bda, mtp_.vk_enorm_bda, mtp_.vk_eh_in.bda, uE);
    cmd_rmsnorm(mtp_.vk_h_in.bda, mtp_.vk_hnorm_bda, mtp_.vk_eh_in.bda + d_bytes, uE);
    rt_.cmd_barrier_compute(vk_cb_);
    dispatch_gemv_vk(vk_cb_, mtp_.eh_proj.type, mtp_.eh_proj.bda, mtp_.vk_eh_in.bda, vk_x_.bda, 2 * E, E, 0u, 1);
    rt_.cmd_barrier_compute(vk_cb_);

    cmd_rmsnorm(vk_x_.bda, mtp_.vk_attn_norm_bda, vk_attn_in_.bda, uE);
    rt_.cmd_barrier_compute(vk_cb_);
    dispatch_gemv_vk(vk_cb_, mtp_.attn_q.type, mtp_.attn_q.bda, vk_attn_in_.bda, vk_q_.bda, E, static_cast<int32_t>(uQ), 0u, 1);
    dispatch_gemv_vk(vk_cb_, mtp_.attn_k.type, mtp_.attn_k.bda, vk_attn_in_.bda, vk_k_.bda, E, static_cast<int32_t>(uKv), 0u, 1);
    dispatch_gemv_vk(vk_cb_, mtp_.attn_v.type, mtp_.attn_v.bda, vk_attn_in_.bda, vk_v_.bda, E, static_cast<int32_t>(uKv), 0u, 1);
    rt_.cmd_barrier_compute(vk_cb_);

    PcGemma4Ops pcq{vk_q_.bda, mtp_.vk_attn_q_norm_bda, 0, 0, 0, 1u, 3u, uHd, uH, uHd, static_cast<uint32_t>(pos), mtp_.rms_eps, mtp_.rope_freq_base};
    PcGemma4Ops pck{vk_k_.bda, mtp_.vk_attn_k_norm_bda, 0, 0, 0, 1u, 3u, uHd, uKvH, uHd, static_cast<uint32_t>(pos), mtp_.rms_eps, mtp_.rope_freq_base};
    rt_.cmd_dispatch(vk_cb_, p_gemma4_ops_, &pcq, sizeof(pcq), uH, 1u, 1u);
    rt_.cmd_dispatch(vk_cb_, p_gemma4_ops_, &pck, sizeof(pck), uKvH, 1u, 1u);
    if (mtp_.v_norm) {
        PcGemma4Ops pcv{vk_v_.bda, 0, 0, 0, 0, 1u, 1u, uHd, uKvH, 0u, 0u, mtp_.rms_eps, 1.0f};
        rt_.cmd_dispatch(vk_cb_, p_gemma4_ops_, &pcv, sizeof(pcv), uKvH, 1u, 1u);
    }
    rt_.cmd_barrier_compute(vk_cb_);
    PcGemma4Ops pcs{vk_k_.bda, vk_v_.bda, mtp_.vk_k_cache.bda, mtp_.vk_v_cache.bda, 0, 2u, 0u, uKv, 1u, 0u, static_cast<uint32_t>(pos), 0.0f, 0.0f};
    rt_.cmd_dispatch(vk_cb_, p_gemma4_ops_, &pcs, sizeof(pcs), (uKv + 255u) / 256u, 1u, 1u);
    rt_.cmd_barrier_compute(vk_cb_);

    const bool use_sl = !mtp_.shortlist_ids.empty() && mtp_.shortlist_lm_head.valid() && mtp_.shortlist_lm_head.bda != 0;
    const int32_t lm_rows = use_sl ? static_cast<int32_t>(mtp_.shortlist_ids.size()) : cfg.vocab_size;
    if (emit_logits) {
        PcGemma4Attn pca{};
        pca.q_addr = vk_q_.bda;
        pca.k_cache_addr = mtp_.vk_k_cache.bda;
        pca.v_cache_addr = mtp_.vk_v_cache.bda;
        pca.out_addr = vk_attn_out_.bda;
        pca.n_heads = uH;
        pca.n_kv_heads = uKvH;
        pca.head_dim = uHd;
        pca.base_pos = static_cast<uint32_t>(pos);
        pca.batch = 1u;
        pca.sliding_window = 0u;
        pca.flags = 0u;
        pca.attn_scale = mtp_.attn_scale;
        pca.softcap = 0.0f;
        rt_.cmd_dispatch(vk_cb_, p_gemma4_attn_f32_.valid() ? p_gemma4_attn_f32_ : p_gemma4_attn_, &pca, sizeof(pca), uH, 1u, 1u);
        rt_.cmd_barrier_compute(vk_cb_);

        dispatch_gemv_vk(vk_cb_, mtp_.attn_output.type, mtp_.attn_output.bda, vk_attn_out_.bda, vk_attn_proj_.bda, static_cast<int32_t>(uQ), E, 0u, 1);
        rt_.cmd_barrier_compute(vk_cb_);
        cmd_add(vk_x_.bda, vk_attn_proj_.bda, vk_x_.bda, uE);
        rt_.cmd_barrier_compute(vk_cb_);

        cmd_rmsnorm(vk_x_.bda, mtp_.vk_ffn_norm_bda, vk_ffn_in_.bda, uE);
        rt_.cmd_barrier_compute(vk_cb_);
        dispatch_gemv_vk(vk_cb_, mtp_.ffn_gate.type, mtp_.ffn_gate.bda, vk_ffn_in_.bda, vk_ffn_gate_.bda, E, static_cast<int32_t>(uFfn), 0u, 1);
        dispatch_gemv_vk(vk_cb_, mtp_.ffn_up.type, mtp_.ffn_up.bda, vk_ffn_in_.bda, vk_ffn_up_.bda, E, static_cast<int32_t>(uFfn), 0u, 1);
        rt_.cmd_barrier_compute(vk_cb_);
        PcGeglu pcg{vk_ffn_gate_.bda, vk_ffn_up_.bda, vk_ffn_act_.bda, 0u, uFfn, 1u, 0u};
        rt_.cmd_dispatch(vk_cb_, p_geglu_, &pcg, sizeof(pcg), (uFfn + 255u) / 256u, 1u, 1u);
        rt_.cmd_barrier_compute(vk_cb_);
        dispatch_gemv_vk(vk_cb_, mtp_.ffn_down.type, mtp_.ffn_down.bda, vk_ffn_act_.bda, vk_ffn_out_.bda, static_cast<int32_t>(uFfn), E, 0u, 1);
        rt_.cmd_barrier_compute(vk_cb_);
        cmd_add(vk_x_.bda, vk_ffn_out_.bda, vk_x_.bda, uE);
        rt_.cmd_barrier_compute(vk_cb_);

        cmd_rmsnorm(vk_x_.bda, mtp_.vk_shared_head_norm_bda, vk_out_norm_.bda, uE);
        rt_.cmd_barrier_compute(vk_cb_);
        const bool use_gpu_argmax = (out_tok != nullptr) && p_argmax_.valid() &&
                                    vk_argmax_id_host_.valid() && vk_argmax_val_host_.valid();
        const Gemma4TensorView& lm_w = use_sl ? mtp_.shortlist_lm_head : weights_.output;
        dispatch_gemv_vk(vk_cb_, lm_w.type, lm_w.bda, vk_out_norm_.bda, vk_logits_.bda, E, lm_rows, 0u, 1);
        rt_.cmd_barrier_compute(vk_cb_);
        // Skip final_logit_softcapping for greedy argmax (strictly monotonic)
        if (use_gpu_argmax) {
            PcArgmax pca{vk_logits_.bda, vk_argmax_id_host_.bda, vk_argmax_val_host_.bda,
                         static_cast<uint32_t>(lm_rows), 1u};
            rt_.cmd_dispatch(vk_cb_, p_argmax_, &pca, sizeof(pca), 1u, 1u, 1u);
            rt_.cmd_barrier_host_read(vk_cb_);
            if (out_h) {
                cmd_copy(vk_x_, vk_x_host_, d_bytes, 0, 0);
                rt_.cmd_barrier_host_read(vk_cb_);
            }
        } else {
            rt_.cmd_barrier_host_read(vk_cb_);
            if (out_h) cmd_copy(vk_x_, vk_x_host_, d_bytes, 0, 0);
            cmd_copy(vk_logits_, vk_logits_host_, static_cast<size_t>(lm_rows) * sizeof(float), 0, 0);
            rt_.cmd_barrier_host_read(vk_cb_);
        }
    }

    rt_.end_cmd(vk_cb_);
    rt_.submit_and_wait(vk_cb_);
    if (emit_logits) {
        if (out_h) std::memcpy(out_h, vk_x_host_.host_ptr, d_bytes);
        const bool use_gpu_argmax = (out_tok != nullptr) && p_argmax_.valid() &&
                                    vk_argmax_id_host_.valid() && vk_argmax_val_host_.valid();
        if (use_gpu_argmax) {
            const int32_t best = static_cast<int32_t>(*static_cast<const uint32_t*>(vk_argmax_id_host_.host_ptr));
            *out_tok = (use_sl && best >= 0 && best < lm_rows)
                ? mtp_.shortlist_ids[static_cast<size_t>(best)]
                : best;
        } else {
            std::memcpy(logits_buf_.data(), vk_logits_host_.host_ptr, static_cast<size_t>(lm_rows) * sizeof(float));
            if (out_tok) {
                const int32_t best = avx512::sample_greedy(logits_buf_.data(), lm_rows, nullptr);
                *out_tok = (use_sl && best >= 0 && best < lm_rows)
                    ? mtp_.shortlist_ids[static_cast<size_t>(best)]
                    : best;
            }
        }
    }
    return true;
#else
    (void)pos; (void)tok_id; (void)prev_h; (void)out_h; (void)emit_logits; (void)out_tok;
    return false;
#endif
}

bool Gemma4Runner::mtp_step_metal(int32_t pos, int32_t tok_id, const float* prev_h, float* out_h, bool emit_logits, int32_t* out_tok) {
#if STRIX_HAS_METAL && defined(__APPLE__)
    if (!mtl_active_ || !mtp_.mtl_ready) return false;
    const Gemma4Config& cfg = weights_.cfg;
    const int32_t E = cfg.d_model;
    const uint32_t uE = static_cast<uint32_t>(E);
    const uint32_t uH = static_cast<uint32_t>(mtp_.n_heads);
    const uint32_t uKvH = static_cast<uint32_t>(mtp_.n_kv_heads);
    const uint32_t uHd = static_cast<uint32_t>(mtp_.head_dim);
    const uint32_t uQ = uH * uHd;
    const uint32_t uKv = uKvH * uHd;
    const uint32_t uFfn = static_cast<uint32_t>(mtp_.ffn_dim);
    const size_t d_bytes = static_cast<size_t>(E) * sizeof(float);

    struct MtlOpsPc { uint32_t mode, sub_op, p0, p1, p2, p3, flags, _pad; float f0, f1; };
    struct MtlAttnPc { uint32_t n_heads, n_kv_heads, head_dim, base_pos, batch, sliding_window, flags; float attn_scale, softcap; uint32_t _pad; };
    struct MtlLeanAttnPc { uint32_t n_heads, n_kv_heads, head_dim, base_pos, batch, sliding_window, flags, num_ctas, kv_tile, max_splits; float attn_scale, softcap; uint32_t _pad, _pad1; };
    struct MtlTqEncodePc { uint32_t n_kv_heads, head_dim, batch, base_pos, sliding_window, flags, _pad0, _pad1; };
    struct MtlTqCommitPc { uint32_t n_kv_heads, head_dim, count, base_pos, sliding_window, flags, _pad0, _pad1; };
    struct MtlGegluPc { uint32_t dim, batch, mode, _pad; };

    float* emb_dst = static_cast<float*>(mtp_.mtl_emb_in.host_ptr);
    const size_t emb_rb = ggml_row_bytes(weights_.tok_embd.type, static_cast<uint64_t>(E));
    dequant_row(weights_.tok_embd.type, weights_.tok_embd.host_ptr + static_cast<size_t>(tok_id) * emb_rb, emb_dst, E);
    const float emb_scale = std::sqrt(static_cast<float>(E));
    for (int32_t i = 0; i < E; ++i) emb_dst[i] *= emb_scale;
    std::memcpy(mtp_.mtl_h_in.host_ptr, prev_h, d_bytes);

    void* cb  = mtl_.begin_step_command_buffer();
    void* enc = mtl_.begin_compute_encoder(cb);
    auto ops_dispatch = [&](const MtlOpsPc& pc, const MetalBufferRef* a, size_t ao, const MetalBufferRef* b, size_t bo,
                            const MetalBufferRef* c, size_t co, const MetalBufferRef* d, size_t dof, uint32_t gx) {
        mtl_.encoder_set_pipeline(enc, mp_gemma4_ops_);
        mtl_.encoder_set_bytes(enc, &pc, sizeof(pc), 0, cb);
        mtl_.encoder_set_buffer(enc, a, ao, 1);
        mtl_.encoder_set_buffer(enc, b, bo, 2);
        mtl_.encoder_set_buffer(enc, c, co, 3);
        mtl_.encoder_set_buffer(enc, d, dof, 4);
        mtl_.encoder_set_buffer(enc, nullptr, 0, 5);
        mtl_.encoder_dispatch_threadgroups(enc, gx, 1u, 1u, 256u, 1u, 1u);
    };
    auto m_rmsnorm = [&](const MetalBufferRef& x, const MetalBufferRef& w, const MetalBufferRef& y, size_t y_off, uint32_t dim) {
        MtlOpsPc pc{0u, 0u, dim, 1u, 0u, 0u, 1u, 0u, mtp_.rms_eps, 1.0f};
        ops_dispatch(pc, &x, 0, &w, 0, &y, y_off, nullptr, 0, 1u);
    };
    auto m_add = [&](const MetalBufferRef& a, const MetalBufferRef& b, const MetalBufferRef& c, uint32_t n) {
        MtlOpsPc pc{3u, 0u, n, 0u, 0u, 0u, 1u, 0u, 0.0f, 0.0f};
        ops_dispatch(pc, &a, 0, &b, 0, &c, 0, nullptr, 0, (n + 255u) / 256u);
    };

    m_rmsnorm(mtp_.mtl_emb_in, mtp_.mtl_enorm, mtp_.mtl_eh_in, 0, uE);
    m_rmsnorm(mtp_.mtl_h_in, mtp_.mtl_hnorm, mtp_.mtl_eh_in, d_bytes, uE);
    mtl_.encoder_memory_barrier(enc);
    dispatch_gemv_mtl(enc, cb, mtp_.eh_proj.type, mtp_.mtl_eh_proj, mtp_.mtl_eh_in, 0, mtl_x_, 0, 2 * E, E, 0u, 1);
    mtl_.encoder_memory_barrier(enc);

    m_rmsnorm(mtl_x_, mtp_.mtl_attn_norm, mtl_attn_in_, 0, uE);
    mtl_.encoder_memory_barrier(enc);
    dispatch_gemv_mtl(enc, cb, mtp_.attn_q.type, mtp_.mtl_attn_q, mtl_attn_in_, 0, mtl_q_, 0, E, static_cast<int32_t>(uQ), 0u, 1);
    dispatch_gemv_mtl(enc, cb, mtp_.attn_k.type, mtp_.mtl_attn_k, mtl_attn_in_, 0, mtl_k_, 0, E, static_cast<int32_t>(uKv), 0u, 1);
    dispatch_gemv_mtl(enc, cb, mtp_.attn_v.type, mtp_.mtl_attn_v, mtl_attn_in_, 0, mtl_v_, 0, E, static_cast<int32_t>(uKv), 0u, 1);
    mtl_.encoder_memory_barrier(enc);

    MtlOpsPc pcq{1u, 3u, uHd, uH, uHd, static_cast<uint32_t>(pos), 1u, 0u, mtp_.rms_eps, mtp_.rope_freq_base};
    MtlOpsPc pck{1u, 3u, uHd, uKvH, uHd, static_cast<uint32_t>(pos), 1u, 0u, mtp_.rms_eps, mtp_.rope_freq_base};
    ops_dispatch(pcq, &mtl_q_, 0, &mtp_.mtl_attn_q_norm, 0, nullptr, 0, nullptr, 0, uH);
    ops_dispatch(pck, &mtl_k_, 0, &mtp_.mtl_attn_k_norm, 0, nullptr, 0, nullptr, 0, uKvH);
    if (mtp_.v_norm) {
        MtlOpsPc pcv{1u, 1u, uHd, uKvH, 0u, 0u, 0u, 0u, mtp_.rms_eps, 1.0f};
        ops_dispatch(pcv, &mtl_v_, 0, nullptr, 0, nullptr, 0, nullptr, 0, uKvH);
    }
    mtl_.encoder_memory_barrier(enc);
    MtlOpsPc pcs{2u, 0u, uKv, 1u, 0u, static_cast<uint32_t>(pos), 0u, 0u, 0.0f, 0.0f};
    ops_dispatch(pcs, &mtl_k_, 0, &mtl_v_, 0, &mtp_.mtl_k_cache, 0, &mtp_.mtl_v_cache, 0, (uKv + 255u) / 256u);
    mtl_.encoder_memory_barrier(enc);

    const bool use_sl = !mtp_.shortlist_ids.empty() && mtp_.shortlist_lm_head.valid() && mtp_.mtl_shortlist_lm_head.valid();
    const int32_t lm_rows = use_sl ? static_cast<int32_t>(mtp_.shortlist_ids.size()) : cfg.vocab_size;
    if (emit_logits) {
        MtlAttnPc pca{uH, uKvH, uHd, static_cast<uint32_t>(pos), 1u, 0u, 0u, mtp_.attn_scale, 0.0f, 0u};
        mtl_.encoder_set_pipeline(enc, mp_gemma4_attn_);
        mtl_.encoder_set_bytes(enc, &pca, sizeof(pca), 0, cb);
        mtl_.encoder_set_buffer(enc, &mtl_q_, 0, 1);
        mtl_.encoder_set_buffer(enc, &mtp_.mtl_k_cache, 0, 2);
        mtl_.encoder_set_buffer(enc, &mtp_.mtl_v_cache, 0, 3);
        mtl_.encoder_set_buffer(enc, nullptr, 0, 4);
        mtl_.encoder_set_buffer(enc, nullptr, 0, 5);
        mtl_.encoder_set_buffer(enc, nullptr, 0, 6);
        mtl_.encoder_set_buffer(enc, nullptr, 0, 7);
        mtl_.encoder_set_buffer(enc, &mtl_attn_out_, 0, 8);
        mtl_.encoder_dispatch_threadgroups(enc, uH, 1u, 1u, 128u, 1u, 1u);
        mtl_.encoder_memory_barrier(enc);

        dispatch_gemv_mtl(enc, cb, mtp_.attn_output.type, mtp_.mtl_attn_output, mtl_attn_out_, 0, mtl_attn_proj_, 0, static_cast<int32_t>(uQ), E, 0u, 1);
        mtl_.encoder_memory_barrier(enc);
        m_add(mtl_x_, mtl_attn_proj_, mtl_x_, uE);
        mtl_.encoder_memory_barrier(enc);

        m_rmsnorm(mtl_x_, mtp_.mtl_ffn_norm, mtl_ffn_in_, 0, uE);
        mtl_.encoder_memory_barrier(enc);
        dispatch_gemv_mtl(enc, cb, mtp_.ffn_gate.type, mtp_.mtl_ffn_gate, mtl_ffn_in_, 0, mtl_ffn_gate_, 0, E, static_cast<int32_t>(uFfn), 0u, 1);
        dispatch_gemv_mtl(enc, cb, mtp_.ffn_up.type, mtp_.mtl_ffn_up, mtl_ffn_in_, 0, mtl_ffn_up_, 0, E, static_cast<int32_t>(uFfn), 0u, 1);
        mtl_.encoder_memory_barrier(enc);
        MtlGegluPc pcg{uFfn, 1u, 0u, 0u};
        mtl_.encoder_set_pipeline(enc, mp_geglu_);
        mtl_.encoder_set_bytes(enc, &pcg, sizeof(pcg), 0, cb);
        mtl_.encoder_set_buffer(enc, &mtl_ffn_gate_, 0, 1);
        mtl_.encoder_set_buffer(enc, &mtl_ffn_up_, 0, 2);
        mtl_.encoder_set_buffer(enc, &mtl_ffn_act_, 0, 3);
        mtl_.encoder_dispatch_threads(enc, uFfn, 1u, 1u, 256u, 1u, 1u);
        mtl_.encoder_memory_barrier(enc);
        dispatch_gemv_mtl(enc, cb, mtp_.ffn_down.type, mtp_.mtl_ffn_down, mtl_ffn_act_, 0, mtl_ffn_out_, 0, static_cast<int32_t>(uFfn), E, 0u, 1);
        mtl_.encoder_memory_barrier(enc);
        m_add(mtl_x_, mtl_ffn_out_, mtl_x_, uE);
        mtl_.encoder_memory_barrier(enc);

        m_rmsnorm(mtl_x_, mtp_.mtl_shared_head_norm, mtl_out_norm_, 0, uE);
        mtl_.encoder_memory_barrier(enc);
        const MetalBufferRef& lm_buf = use_sl ? mtp_.mtl_shortlist_lm_head : mtl_output_weight_;
        const GgmlType lm_type = use_sl ? mtp_.shortlist_lm_head.type : weights_.output.type;
        dispatch_gemv_mtl(enc, cb, lm_type, lm_buf, mtl_out_norm_, 0, mtl_logits_, 0, E, lm_rows, 0u, 1);
        // Skip final_logit_softcapping for greedy argmax (strictly monotonic)
    }

    mtl_.end_encoder(enc);
    mtl_.commit_and_wait(cb);
    if (emit_logits) {
        if (out_h) std::memcpy(out_h, mtl_x_.host_ptr, d_bytes);
        std::memcpy(logits_buf_.data(), mtl_logits_.host_ptr, static_cast<size_t>(lm_rows) * sizeof(float));
        if (out_tok) {
            const int32_t best = avx512::sample_greedy(logits_buf_.data(), lm_rows, nullptr);
            *out_tok = (use_sl && best >= 0 && best < lm_rows)
                ? mtp_.shortlist_ids[static_cast<size_t>(best)]
                : best;
        }
    }
    return true;
#else
    (void)pos; (void)tok_id; (void)prev_h; (void)out_h; (void)emit_logits; (void)out_tok;
    return false;
#endif
}

bool Gemma4Runner::mtp_assistant_step_cpu(int32_t q_pos, int32_t tok_id, const float* prev_h, float* out_h, int32_t* out_tok) {
    const Gemma4Config& cfg = weights_.cfg;
    if (!mtp_.loaded || !mtp_.is_assistant || q_pos < 1 || q_pos > cfg.max_seq_len ||
        tok_id < 0 || tok_id >= cfg.vocab_size || !prev_h) {
        return false;
    }
    const int32_t E  = cfg.d_model;
    const int32_t Da = mtp_.assist_d_model;

    // 1. x = tok_embd_target[tok_id] * sqrt(E), xh = concat(x, prev_h), cur = pre_proj * xh
    std::vector<float> xh(static_cast<size_t>(2 * E));
    const size_t emb_rb = ggml_row_bytes(weights_.tok_embd.type, static_cast<uint64_t>(E));
    dequant_row(weights_.tok_embd.type, weights_.tok_embd.host_ptr + static_cast<size_t>(tok_id) * emb_rb, xh.data(), E);
    const float emb_scale = std::sqrt(static_cast<float>(E));
    for (int32_t i = 0; i < E; ++i) xh[static_cast<size_t>(i)] *= emb_scale;
    std::memcpy(xh.data() + E, prev_h, static_cast<size_t>(E) * sizeof(float));

    std::vector<float> x(static_cast<size_t>(Da));
    matvec_cpu(mtp_.assist_pre_proj, xh.data(), x.data(), 2 * E, Da, dequant_tmp_);

    std::vector<float> norm(static_cast<size_t>(Da));
    std::vector<float> attn_proj(static_cast<size_t>(Da));
    std::vector<float> attn_res(static_cast<size_t>(Da));
    std::vector<float> ffn_out(static_cast<size_t>(Da));
    std::vector<float> q, attn_out, fg, fu, fa, sc;

    for (int32_t il = 0; il < mtp_.assist_n_layers; ++il) {
        const Gemma4MtpAssistantLayer& al = mtp_.assist_layers[static_cast<size_t>(il)];
        const int32_t nh     = mtp_.assist_n_heads;
        const int32_t hd     = al.head_dim;
        const int32_t q_dim  = nh * hd;
        const int32_t kvh_n  = al.n_kv_heads;
        const int32_t kv_dim = kvh_n * hd;
        const int32_t ffn_d  = al.ffn_dim;

        rms_norm(x.data(), al.attn_norm.data(), norm.data(), Da, mtp_.rms_eps);
        q.resize(static_cast<size_t>(q_dim));
        matvec_cpu(al.attn_q, norm.data(), q.data(), Da, q_dim, dequant_tmp_);
        for (int32_t h = 0; h < nh; ++h) {
            float* qh = q.data() + static_cast<size_t>(h) * hd;
            rms_norm(qh, al.attn_q_norm.data(), qh, hd, mtp_.rms_eps);
        }
        const float   freq_base = al.is_swa ? mtp_.assist_rope_freq_base_swa : mtp_.assist_rope_freq_base;
        const int32_t rope_dim  = al.is_swa ? mtp_.assist_rope_dim_swa : mtp_.assist_rope_dim;
        const float*  rf_ptr    = (!al.is_swa && !mtp_.assist_rope_freqs.empty()) ? mtp_.assist_rope_freqs.data() : nullptr;
        apply_rope_neox(q.data(), nh, hd, rope_dim, q_pos, freq_base, rf_ptr, mtp_.assist_rope_freqs.size(), rope_cos_, rope_sin_);

        // Shared-KV attention strictly over committed target KV [win_start .. q_pos - 1]
        const Gemma4LayerKvState& src_kv = kv_states_[static_cast<size_t>(al.src_kv_layer)];
        const float* k_base = src_kv.k_cache.data();
        const float* v_base = src_kv.v_cache.data();
        const uint16_t* k_base_f16 = nullptr;
        const uint16_t* v_base_f16 = nullptr;
#if STRIX_HAS_METAL && defined(__APPLE__)
        if (mtl_active_ && src_kv.mtl_k_cache.valid() && src_kv.mtl_v_cache.valid()) {
            if (mtl_kv_tq3_ || mtl_kv_k8v3_) {
                return false; // TQ3/K8V3 KV runs strictly on Metal GPU via mtp_assistant_step_metal
            }
            if (mtl_kv_fp16_) {
                k_base_f16 = static_cast<const uint16_t*>(src_kv.mtl_k_cache.host_ptr);
                v_base_f16 = static_cast<const uint16_t*>(src_kv.mtl_v_cache.host_ptr);
            } else {
                k_base = static_cast<const float*>(src_kv.mtl_k_cache.host_ptr);
                v_base = static_cast<const float*>(src_kv.mtl_v_cache.host_ptr);
            }
        }
#endif
        if ((!k_base && !k_base_f16) || (!v_base && !v_base_f16)) return false;
        const int32_t swa = al.is_swa ? mtp_.assist_sliding_window : 0;
        const int32_t win_start = (swa > 0 && (q_pos + 1) > swa) ? ((q_pos + 1) - swa) : 0;
        const int32_t n_ctx = std::max(0, q_pos - win_start);
        attn_out.assign(static_cast<size_t>(q_dim), 0.0f);
        sc.resize(static_cast<size_t>(std::max(1, n_ctx)));
        const int32_t group = std::max(1, nh / kvh_n);

        auto g4_fp16_to_f32 = [](uint16_t h) -> float {
            const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
            uint32_t exp = (h >> 10) & 0x1Fu;
            uint32_t man = h & 0x03FFu;
            uint32_t bits = 0;
            if (exp == 0u) {
                if (man == 0u) bits = sign;
                else {
                    exp = 127u - 14u;
                    while ((man & 0x0400u) == 0u) { man <<= 1; --exp; }
                    man &= 0x03FFu;
                    bits = sign | (exp << 23) | (man << 13);
                }
            } else if (exp == 31u) {
                bits = sign | 0x7F800000u | (man << 13);
            } else {
                bits = sign | ((exp + (127u - 15u)) << 23) | (man << 13);
            }
            float out = 0.0f;
            std::memcpy(&out, &bits, sizeof(out));
            return out;
        };

        for (int32_t h = 0; h < nh; ++h) {
            const int32_t kvh = h / group;
            const float* qh = q.data() + static_cast<size_t>(h) * hd;
            float* oh = attn_out.data() + static_cast<size_t>(h) * hd;
            if (n_ctx == 0) continue;
            float mx = -std::numeric_limits<float>::infinity();
            for (int32_t idx = 0; idx < n_ctx; ++idx) {
                const int32_t p = win_start + idx;
                const int32_t slot = (swa > 0 && src_kv.kv_capacity > 0) ? (p % src_kv.kv_capacity) : p;
                const size_t kv_off = static_cast<size_t>(slot) * kv_dim + static_cast<size_t>(kvh) * hd;
                float dp = 0.0f;
                if (k_base_f16) {
                    const uint16_t* kt = k_base_f16 + kv_off;
                    for (int32_t d = 0; d < hd; ++d) dp += qh[d] * g4_fp16_to_f32(kt[d]);
                    dp *= mtp_.attn_scale;
                } else {
                    dp = dot_f32(qh, k_base + kv_off, hd) * mtp_.attn_scale;
                }
                sc[static_cast<size_t>(idx)] = dp;
                if (dp > mx) mx = dp;
            }
            float sum_e = 0.0f;
            for (int32_t idx = 0; idx < n_ctx; ++idx) {
                const float e = std::exp(sc[static_cast<size_t>(idx)] - mx);
                sc[static_cast<size_t>(idx)] = e;
                sum_e += e;
            }
            const float inv = (sum_e > 0.0f) ? (1.0f / sum_e) : 0.0f;
            for (int32_t idx = 0; idx < n_ctx; ++idx) {
                const float w = sc[static_cast<size_t>(idx)] * inv;
                const int32_t p = win_start + idx;
                const int32_t slot = (swa > 0 && src_kv.kv_capacity > 0) ? (p % src_kv.kv_capacity) : p;
                const size_t kv_off = static_cast<size_t>(slot) * kv_dim + static_cast<size_t>(kvh) * hd;
                if (v_base_f16) {
                    const uint16_t* vt = v_base_f16 + kv_off;
                    for (int32_t d = 0; d < hd; ++d) oh[d] += w * g4_fp16_to_f32(vt[d]);
                } else {
                    const float* vt = v_base + kv_off;
                    for (int32_t d = 0; d < hd; ++d) oh[d] += w * vt[d];
                }
            }
        }

        matvec_cpu(al.attn_output, attn_out.data(), attn_proj.data(), q_dim, Da, dequant_tmp_);
        if (!al.attn_post_norm.empty()) {
            rms_norm(attn_proj.data(), al.attn_post_norm.data(), attn_proj.data(), Da, mtp_.rms_eps);
        }
        for (int32_t i = 0; i < Da; ++i) attn_res[static_cast<size_t>(i)] = x[static_cast<size_t>(i)] + attn_proj[static_cast<size_t>(i)];

        rms_norm(attn_res.data(), al.ffn_norm.data(), norm.data(), Da, mtp_.rms_eps);
        fg.resize(static_cast<size_t>(ffn_d));
        fu.resize(static_cast<size_t>(ffn_d));
        fa.resize(static_cast<size_t>(ffn_d));
        matvec_cpu(al.ffn_gate, norm.data(), fg.data(), Da, ffn_d, dequant_tmp_);
        matvec_cpu(al.ffn_up,   norm.data(), fu.data(), Da, ffn_d, dequant_tmp_);
        for (int32_t i = 0; i < ffn_d; ++i) {
            fa[static_cast<size_t>(i)] = gelu_tanh(fg[static_cast<size_t>(i)]) * fu[static_cast<size_t>(i)];
        }
        matvec_cpu(al.ffn_down, fa.data(), ffn_out.data(), ffn_d, Da, dequant_tmp_);
        if (!al.ffn_post_norm.empty()) {
            rms_norm(ffn_out.data(), al.ffn_post_norm.data(), ffn_out.data(), Da, mtp_.rms_eps);
        }
        const float out_s = al.has_output_scale ? al.output_scale : 1.0f;
        for (int32_t i = 0; i < Da; ++i) {
            x[static_cast<size_t>(i)] = (attn_res[static_cast<size_t>(i)] + ffn_out[static_cast<size_t>(i)]) * out_s;
        }
    }

    // Final output_norm -> tied assistant LM head + post_projection -> h_next
    rms_norm(x.data(), mtp_.assist_output_norm.data(), norm.data(), Da, mtp_.rms_eps);
    const bool use_sl = !mtp_.shortlist_ids.empty() && mtp_.shortlist_lm_head.valid();
    const int32_t lm_rows = use_sl ? static_cast<int32_t>(mtp_.shortlist_ids.size()) : cfg.vocab_size;
    const Gemma4TensorView& lm_w = use_sl ? mtp_.shortlist_lm_head : mtp_.assist_tok_embd;
    matvec_cpu(lm_w, norm.data(), logits_buf_.data(), Da, lm_rows, dequant_tmp_);
    if (out_h) {
        matvec_cpu(mtp_.assist_post_proj, norm.data(), out_h, Da, E, dequant_tmp_);
    }
    if (out_tok) {
        const int32_t best = avx512::sample_greedy(logits_buf_.data(), lm_rows, nullptr);
        *out_tok = (use_sl && best >= 0 && best < lm_rows)
            ? mtp_.shortlist_ids[static_cast<size_t>(best)]
            : best;
    }
    return true;
}

bool Gemma4Runner::mtp_assistant_step_vulkan(int32_t q_pos, int32_t tok_id, const float* prev_h, float* out_h, int32_t* out_tok) {
#if STRIX_HAS_VULKAN
    if (!vk_active_ || !mtp_.vk_ready || !mtp_.is_assistant) return false;
    const Gemma4Config& cfg = weights_.cfg;
    if (q_pos < 1 || q_pos > cfg.max_seq_len || tok_id < 0 || tok_id >= cfg.vocab_size || !prev_h) return false;

    const int32_t  E         = cfg.d_model;
    const int32_t  Da        = mtp_.assist_d_model;
    const uint32_t uDa       = static_cast<uint32_t>(Da);
    const uint32_t uH        = static_cast<uint32_t>(mtp_.assist_n_heads);
    const size_t   d_t_bytes = static_cast<size_t>(E) * sizeof(float);

    // Populate host-visible staging [tok_embd_target[tok_id] * sqrt(E), prev_h]
    float* xh_dst = static_cast<float*>(mtp_.vk_assist_xh_host.host_ptr);
    const size_t emb_rb = ggml_row_bytes(weights_.tok_embd.type, static_cast<uint64_t>(E));
    dequant_row(weights_.tok_embd.type, weights_.tok_embd.host_ptr + static_cast<size_t>(tok_id) * emb_rb, xh_dst, E);
    const float emb_scale = std::sqrt(static_cast<float>(E));
    for (int32_t i = 0; i < E; ++i) xh_dst[i] *= emb_scale;
    std::memcpy(xh_dst + E, prev_h, d_t_bytes);

    auto cmd_copy = [&](const VkBufferRef& src, const VkBufferRef& dst, size_t bytes) {
        VkBufferCopy cp{};
        cp.srcOffset = src.offset;
        cp.dstOffset = dst.offset;
        cp.size      = bytes;
        vkCmdCopyBuffer(vk_cb_, src.buffer, dst.buffer, 1, &cp);
    };
    auto cmd_rmsnorm = [&](uint64_t x_a, uint64_t w_a, uint64_t y_a, uint32_t dim) {
        PcGemma4Ops pc{x_a, w_a, y_a, 0, 0, 0u, 0u, dim, 1u, 0u, 0u, mtp_.rms_eps, 1.0f};
        rt_.cmd_dispatch(vk_cb_, p_gemma4_ops_, &pc, sizeof(pc), 1u, 1u, 1u);
    };
    auto cmd_add = [&](uint64_t a, uint64_t b, uint64_t c, uint32_t n) {
        PcGemma4Ops pc{a, b, c, 0, 0, 3u, 0u, n, 0u, 0u, 0u, 0.0f, 0.0f};
        rt_.cmd_dispatch(vk_cb_, p_gemma4_ops_, &pc, sizeof(pc), (n + 255u) / 256u, 1u, 1u);
    };
    auto cmd_scale = [&](uint64_t a, uint64_t c, uint32_t n, float s) {
        PcGemma4Ops pc{a, 0, c, 0, 0, 3u, 1u, n, 0u, 0u, 0u, s, 0.0f};
        rt_.cmd_dispatch(vk_cb_, p_gemma4_ops_, &pc, sizeof(pc), (n + 255u) / 256u, 1u, 1u);
    };

    rt_.begin_cmd(vk_cb_, true);
    cmd_copy(mtp_.vk_assist_xh_host, mtp_.vk_assist_xh, 2 * d_t_bytes);
    rt_.cmd_barrier_transfer_to_compute(vk_cb_);

    // 1. Pre-projection: [2 * d_target] -> [assist_d_model]
    if (!dispatch_gemv_vk(vk_cb_, mtp_.assist_pre_proj.vk_dispatch_type(), mtp_.assist_pre_proj.bda,
                          mtp_.vk_assist_xh.bda, mtp_.vk_assist_x.bda, 2 * E, Da, 0u, 1)) {
        rt_.end_cmd(vk_cb_);
        return false;
    }
    rt_.cmd_barrier_compute(vk_cb_);

    // 2. Shared-KV Transformer layers (attend strictly over committed target KV via flags = 16u: onlyCommitted)
    for (int32_t il = 0; il < mtp_.assist_n_layers; ++il) {
        const Gemma4MtpAssistantLayer& al = mtp_.assist_layers[static_cast<size_t>(il)];
        const uint32_t uHd       = static_cast<uint32_t>(al.head_dim);
        const uint32_t uKvH      = static_cast<uint32_t>(al.n_kv_heads);
        const uint32_t uQ        = uH * uHd;
        const uint32_t uFfn      = static_cast<uint32_t>(al.ffn_dim);
        const float    freq_base = al.is_swa ? mtp_.assist_rope_freq_base_swa : mtp_.assist_rope_freq_base;
        const uint32_t rope_dim  = static_cast<uint32_t>(al.is_swa ? mtp_.assist_rope_dim_swa : mtp_.assist_rope_dim);
        const uint64_t rf_bda    = (!al.is_swa) ? mtp_.vk_assist_rope_freqs_bda : 0ULL;

        cmd_rmsnorm(mtp_.vk_assist_x.bda, al.vk_attn_norm_bda, mtp_.vk_assist_attn_in.bda, uDa);
        rt_.cmd_barrier_compute(vk_cb_);

        dispatch_gemv_vk(vk_cb_, al.attn_q.vk_dispatch_type(), al.attn_q.bda,
                         mtp_.vk_assist_attn_in.bda, mtp_.vk_assist_q.bda, Da, static_cast<int32_t>(uQ), 0u, 1);
        rt_.cmd_barrier_compute(vk_cb_);

        {
            PcGemma4Ops pcq{mtp_.vk_assist_q.bda, al.vk_attn_q_norm_bda, rf_bda, 0, 0,
                            1u, 3u, uHd, uH, rope_dim, static_cast<uint32_t>(q_pos), mtp_.rms_eps, freq_base};
            rt_.cmd_dispatch(vk_cb_, p_gemma4_ops_, &pcq, sizeof(pcq), uH, 1u, 1u);
        }
        rt_.cmd_barrier_compute(vk_cb_);

        const Gemma4LayerKvState& src_kv = kv_states_[static_cast<size_t>(al.src_kv_layer)];
        dispatch_gemma4_attn_vk(
            mtp_.vk_assist_q.bda,
            src_kv.vk_k_cache.bda,
            src_kv.vk_v_cache.bda,
            0ULL,
            0ULL,
            mtp_.vk_assist_attn_out.bda,
            0ULL,
            0ULL,
            uH,
            uKvH,
            uHd,
            static_cast<uint32_t>(q_pos),
            1u,
            (al.is_swa && mtp_.assist_sliding_window > 0) ? static_cast<uint32_t>(mtp_.assist_sliding_window) : 0u,
            16u, // onlyCommitted: [winStart .. q_pos - 1]
            mtp_.attn_scale,
            0.0f,
            0u,
            (vk_tq3_key_centering_ && src_kv.vk_k_mean.valid()) ? src_kv.vk_k_mean.bda : 0ULL);
        rt_.cmd_barrier_compute(vk_cb_);

        dispatch_gemv_vk(vk_cb_, al.attn_output.vk_dispatch_type(), al.attn_output.bda,
                         mtp_.vk_assist_attn_out.bda, mtp_.vk_assist_attn_proj.bda, static_cast<int32_t>(uQ), Da, 0u, 1);
        rt_.cmd_barrier_compute(vk_cb_);
        if (al.vk_attn_post_norm_bda != 0) {
            cmd_rmsnorm(mtp_.vk_assist_attn_proj.bda, al.vk_attn_post_norm_bda, mtp_.vk_assist_attn_proj.bda, uDa);
            rt_.cmd_barrier_compute(vk_cb_);
        }
        cmd_add(mtp_.vk_assist_x.bda, mtp_.vk_assist_attn_proj.bda, mtp_.vk_assist_attn_res.bda, uDa);
        rt_.cmd_barrier_compute(vk_cb_);

        cmd_rmsnorm(mtp_.vk_assist_attn_res.bda, al.vk_ffn_norm_bda, mtp_.vk_assist_ffn_in.bda, uDa);
        rt_.cmd_barrier_compute(vk_cb_);
        const bool af_q4    = (al.ffn_gate.vk_dispatch_type() == GgmlType::Q4_0) || (al.ffn_up.vk_dispatch_type() == GgmlType::Q4_0);
        const bool af_preq8 = af_q4 && dispatch_quantize_q8_1_vk(vk_cb_, mtp_.vk_assist_ffn_in.bda, Da, 1);
        if (af_preq8) {
            rt_.cmd_barrier_compute(vk_cb_);
        }
        dispatch_gemv_vk(vk_cb_, al.ffn_gate.vk_dispatch_type(), al.ffn_gate.bda,
                         mtp_.vk_assist_ffn_in.bda, mtp_.vk_assist_ffn_gate.bda, Da, static_cast<int32_t>(uFfn), 0u, 1, af_preq8);
        dispatch_gemv_vk(vk_cb_, al.ffn_up.vk_dispatch_type(), al.ffn_up.bda,
                         mtp_.vk_assist_ffn_in.bda, mtp_.vk_assist_ffn_up.bda, Da, static_cast<int32_t>(uFfn), 0u, 1, af_preq8);
        rt_.cmd_barrier_compute(vk_cb_);

        PcGeglu pcg{mtp_.vk_assist_ffn_gate.bda, mtp_.vk_assist_ffn_up.bda, mtp_.vk_assist_ffn_act.bda, 0u, uFfn, 1u, 0u};
        rt_.cmd_dispatch(vk_cb_, p_geglu_, &pcg, sizeof(pcg), (uFfn + 255u) / 256u, 1u, 1u);
        rt_.cmd_barrier_compute(vk_cb_);

        dispatch_gemv_vk(vk_cb_, al.ffn_down.vk_dispatch_type(), al.ffn_down.bda,
                         mtp_.vk_assist_ffn_act.bda, mtp_.vk_assist_ffn_out.bda, static_cast<int32_t>(uFfn), Da, 0u, 1);
        rt_.cmd_barrier_compute(vk_cb_);
        if (al.vk_ffn_post_norm_bda != 0) {
            cmd_rmsnorm(mtp_.vk_assist_ffn_out.bda, al.vk_ffn_post_norm_bda, mtp_.vk_assist_ffn_out.bda, uDa);
            rt_.cmd_barrier_compute(vk_cb_);
        }
        cmd_add(mtp_.vk_assist_attn_res.bda, mtp_.vk_assist_ffn_out.bda, mtp_.vk_assist_x.bda, uDa);
        rt_.cmd_barrier_compute(vk_cb_);
        if (al.has_output_scale) {
            cmd_scale(mtp_.vk_assist_x.bda, mtp_.vk_assist_x.bda, uDa, al.output_scale);
            rt_.cmd_barrier_compute(vk_cb_);
        }
    }

    // 3. Final output_norm -> tied assistant LM head (or shortlist) + optional post_projection -> h_next
    cmd_rmsnorm(mtp_.vk_assist_x.bda, mtp_.vk_assist_output_norm_bda, mtp_.vk_assist_out_norm.bda, uDa);
    rt_.cmd_barrier_compute(vk_cb_);

    const bool use_sl = !mtp_.shortlist_ids.empty() && mtp_.shortlist_lm_head.valid() && mtp_.shortlist_lm_head.bda != 0;
    const int32_t lm_rows = use_sl ? static_cast<int32_t>(mtp_.shortlist_ids.size()) : cfg.vocab_size;
    const Gemma4TensorView& lm_w = use_sl ? mtp_.shortlist_lm_head : mtp_.assist_tok_embd;
    const bool lm_q4    = (lm_w.vk_dispatch_type() == GgmlType::Q4_0) ||
                          (out_h && mtp_.assist_post_proj.vk_dispatch_type() == GgmlType::Q4_0);
    const bool lm_preq8 = lm_q4 && dispatch_quantize_q8_1_vk(vk_cb_, mtp_.vk_assist_out_norm.bda, Da, 1);
    if (lm_preq8) {
        rt_.cmd_barrier_compute(vk_cb_);
    }
    dispatch_gemv_vk(vk_cb_, lm_w.vk_dispatch_type(), lm_w.bda, mtp_.vk_assist_out_norm.bda, vk_logits_.bda, Da, lm_rows, 0u, 1, lm_preq8);
    if (out_h) {
        dispatch_gemv_vk(vk_cb_, mtp_.assist_post_proj.vk_dispatch_type(), mtp_.assist_post_proj.bda,
                         mtp_.vk_assist_out_norm.bda, mtp_.vk_assist_h_next.bda, Da, E, 0u, 1, lm_preq8);
    }
    const bool use_gpu_argmax = (out_tok != nullptr) && p_argmax_.valid() &&
                                vk_argmax_id_host_.valid() && vk_argmax_val_host_.valid();
    if (use_gpu_argmax) {
        rt_.cmd_barrier_compute(vk_cb_);
        PcArgmax pca{vk_logits_.bda, vk_argmax_id_host_.bda, vk_argmax_val_host_.bda,
                     static_cast<uint32_t>(lm_rows), 1u};
        rt_.cmd_dispatch(vk_cb_, p_argmax_, &pca, sizeof(pca), 1u, 1u, 1u);
        rt_.cmd_barrier_host_read(vk_cb_);
        if (out_h) {
            cmd_copy(mtp_.vk_assist_h_next, mtp_.vk_assist_h_next_host, d_t_bytes);
            rt_.cmd_barrier_host_read(vk_cb_);
        }
    } else {
        rt_.cmd_barrier_host_read(vk_cb_);
        cmd_copy(vk_logits_, vk_logits_host_, static_cast<size_t>(lm_rows) * sizeof(float));
        if (out_h) {
            cmd_copy(mtp_.vk_assist_h_next, mtp_.vk_assist_h_next_host, d_t_bytes);
        }
        rt_.cmd_barrier_host_read(vk_cb_);
    }
    rt_.end_cmd(vk_cb_);
    rt_.submit_and_wait(vk_cb_);

    if (out_h) {
        std::memcpy(out_h, mtp_.vk_assist_h_next_host.host_ptr, d_t_bytes);
    }
    if (out_tok) {
        int32_t best = 0;
        if (use_gpu_argmax) {
            best = static_cast<int32_t>(*static_cast<const uint32_t*>(vk_argmax_id_host_.host_ptr));
        } else {
            const float* lptr = static_cast<const float*>(vk_logits_host_.host_ptr);
            best = avx512::sample_greedy(lptr, lm_rows, nullptr);
        }
        *out_tok = (use_sl && best >= 0 && best < lm_rows)
            ? mtp_.shortlist_ids[static_cast<size_t>(best)]
            : best;
    }
    return true;
#else
    (void)q_pos; (void)tok_id; (void)prev_h; (void)out_h; (void)out_tok;
    return false;
#endif
}

bool Gemma4Runner::mtp_assistant_step_metal(int32_t q_pos, int32_t tok_id, const float* prev_h, float* out_h, int32_t* out_tok) {
#if STRIX_HAS_METAL && defined(__APPLE__)
    if (!mtl_active_ || !mtp_.mtl_ready || !mtp_.is_assistant) return false;
    const Gemma4Config& cfg = weights_.cfg;
    if (q_pos < 1 || q_pos > cfg.max_seq_len || tok_id < 0 || tok_id >= cfg.vocab_size || !prev_h) return false;

    const int32_t E   = cfg.d_model;
    const int32_t Da  = mtp_.assist_d_model;
    const uint32_t uDa = static_cast<uint32_t>(Da);
    const uint32_t uH  = static_cast<uint32_t>(mtp_.assist_n_heads);
    const size_t d_t_bytes = static_cast<size_t>(E) * sizeof(float);

    struct MtlOpsPc { uint32_t mode, sub_op, p0, p1, p2, p3, flags, _pad; float f0, f1; };
    struct MtlAttnPc { uint32_t n_heads, n_kv_heads, head_dim, base_pos, batch, sliding_window, flags; float attn_scale, softcap; uint32_t _pad; };
    struct MtlLeanAttnPc { uint32_t n_heads, n_kv_heads, head_dim, base_pos, batch, sliding_window, flags, num_ctas, kv_tile, max_splits; float attn_scale, softcap; uint32_t _pad, _pad1; };
    struct MtlTqEncodePc { uint32_t n_kv_heads, head_dim, batch, base_pos, sliding_window, flags, _pad0, _pad1; };
    struct MtlTqCommitPc { uint32_t n_kv_heads, head_dim, count, base_pos, sliding_window, flags, _pad0, _pad1; };
    struct MtlGegluPc { uint32_t dim, batch, mode, _pad; };

    // Populate UMA mtl_assist_xh = [tok_embd_target[tok_id] * sqrt(E), prev_h]
    float* xh_dst = static_cast<float*>(mtp_.mtl_assist_xh.host_ptr);
    const size_t emb_rb = ggml_row_bytes(weights_.tok_embd.type, static_cast<uint64_t>(E));
    dequant_row(weights_.tok_embd.type, weights_.tok_embd.host_ptr + static_cast<size_t>(tok_id) * emb_rb, xh_dst, E);
    const float emb_scale = std::sqrt(static_cast<float>(E));
    for (int32_t i = 0; i < E; ++i) xh_dst[i] *= emb_scale;
    std::memcpy(xh_dst + E, prev_h, d_t_bytes);

    void* cb  = mtl_.begin_step_command_buffer();
    void* enc = mtl_.begin_compute_encoder(cb);

    auto ops_dispatch = [&](const MtlOpsPc& pc, const MetalBufferRef* a, const MetalBufferRef* b,
                            const MetalBufferRef* c, const MetalBufferRef* d, uint32_t gx) {
        mtl_.encoder_set_pipeline(enc, mp_gemma4_ops_);
        mtl_.encoder_set_bytes(enc, &pc, sizeof(pc), 0, cb);
        mtl_.encoder_set_buffer(enc, a, 0, 1);
        mtl_.encoder_set_buffer(enc, b, 0, 2);
        mtl_.encoder_set_buffer(enc, c, 0, 3);
        mtl_.encoder_set_buffer(enc, d, 0, 4);
        mtl_.encoder_set_buffer(enc, nullptr, 0, 5);
        mtl_.encoder_dispatch_threadgroups(enc, gx, 1u, 1u, 256u, 1u, 1u);
    };
    auto m_rmsnorm = [&](const MetalBufferRef& x, const MetalBufferRef& w, const MetalBufferRef& y, uint32_t dim) {
        MtlOpsPc pc{0u, 0u, dim, 1u, 0u, 0u, 1u, 0u, mtp_.rms_eps, 1.0f};
        ops_dispatch(pc, &x, &w, &y, nullptr, 1u);
    };
    auto m_add = [&](const MetalBufferRef& a, const MetalBufferRef& b, const MetalBufferRef& c, uint32_t n) {
        MtlOpsPc pc{3u, 0u, n, 0u, 0u, 0u, 1u, 0u, 0.0f, 0.0f};
        ops_dispatch(pc, &a, &b, &c, nullptr, (n + 255u) / 256u);
    };
    auto m_scale = [&](const MetalBufferRef& a, const MetalBufferRef& c, uint32_t n, float s) {
        MtlOpsPc pc{3u, 1u, n, 0u, 0u, 0u, 0u, 0u, s, 0.0f};
        ops_dispatch(pc, &a, nullptr, &c, nullptr, (n + 255u) / 256u);
    };

    // 1. Pre-projection: [2 * d_target] -> [assist_d_model]
    dispatch_gemv_mtl(enc, cb, mtp_.assist_pre_proj.mtl_dispatch_type(), mtp_.mtl_assist_pre_proj,
                      mtp_.mtl_assist_xh, 0, mtp_.mtl_assist_x, 0, 2 * E, Da, 0u, 1);
    mtl_.encoder_memory_barrier(enc);

    // 2. 4 Shared-KV Transformer layers
    for (int32_t il = 0; il < mtp_.assist_n_layers; ++il) {
        const Gemma4MtpAssistantLayer& al = mtp_.assist_layers[static_cast<size_t>(il)];
        const uint32_t uHd  = static_cast<uint32_t>(al.head_dim);
        const uint32_t uKvH = static_cast<uint32_t>(al.n_kv_heads);
        const uint32_t uQ   = uH * uHd;
        const uint32_t uFfn = static_cast<uint32_t>(al.ffn_dim);
        const float    freq_base = al.is_swa ? mtp_.assist_rope_freq_base_swa : mtp_.assist_rope_freq_base;
        const uint32_t rope_dim  = static_cast<uint32_t>(al.is_swa ? mtp_.assist_rope_dim_swa : mtp_.assist_rope_dim);
        const MetalBufferRef* rf_ptr = (!al.is_swa && mtp_.mtl_assist_rope_freqs.valid())
            ? &mtp_.mtl_assist_rope_freqs : nullptr;

        m_rmsnorm(mtp_.mtl_assist_x, al.mtl_attn_norm, mtp_.mtl_assist_attn_in, uDa);
        mtl_.encoder_memory_barrier(enc);

        dispatch_gemv_mtl(enc, cb, al.attn_q.mtl_dispatch_type(), al.mtl_attn_q,
                          mtp_.mtl_assist_attn_in, 0, mtp_.mtl_assist_q, 0, Da, static_cast<int32_t>(uQ), 0u, 1);
        mtl_.encoder_memory_barrier(enc);

        {
            const uint32_t fl = (al.mtl_attn_q_norm.valid() ? 1u : 0u) | (rf_ptr ? 2u : 0u);
            MtlOpsPc pcq{1u, 3u, uHd, uH, rope_dim, static_cast<uint32_t>(q_pos), fl, 0u, mtp_.rms_eps, freq_base};
            ops_dispatch(pcq, &mtp_.mtl_assist_q, al.mtl_attn_q_norm.valid() ? &al.mtl_attn_q_norm : nullptr,
                         rf_ptr, nullptr, uH);
        }
        mtl_.encoder_memory_barrier(enc);

        // Shared-KV attention strictly over committed target KV [winStart .. q_pos - 1]
        // Supports FP32, FP16 (with LeanAttention Stream-K), and 3-bit TurboQuant KV!
        const Gemma4LayerKvState& src_kv = kv_states_[static_cast<size_t>(al.src_kv_layer)];
        {
            const uint32_t swa_w = (al.is_swa && mtp_.assist_sliding_window > 0)
                ? static_cast<uint32_t>(mtp_.assist_sliding_window) : 0u;
            const uint32_t assist_afl = 16u | (mtl_kv_fp16_ ? 32u : 0u) | ((mtl_kv_tq3_ || mtl_kv_k8v3_) ? 64u : 0u);
            const uint32_t max_span = (swa_w > 0u) ? std::min<uint32_t>(static_cast<uint32_t>(q_pos), swa_w) : static_cast<uint32_t>(q_pos);
            constexpr uint32_t kKvTile = 256u;
            const uint32_t tiles_per_t = std::max<uint32_t>(1u, (max_span + kKvTile - 1u) / kKvTile);
            const bool can_split = (uH <= static_cast<uint32_t>(DraftTree::kMaxNodes * cfg.n_heads)) &&
                                   (max_span >= 512u) && (tiles_per_t >= 2u) &&
                                   mp_lean_attn_merge_.valid() && mtl_lean_partial_o_.valid();
            struct MtlAssistLeanPc { uint32_t n_heads, n_kv_heads, head_dim, base_pos, batch, sliding_window, flags, num_ctas, kv_tile, max_splits; float attn_scale, softcap; uint32_t _pad, _pad1; };

            if (mtl_kv_k8v3_ || mtl_kv_tq3_ || (can_split && mp_lean_attn_streamk_.valid())) {
                const uint32_t num_ctas = can_split
                    ? std::min<uint32_t>(uH * tiles_per_t, std::min<uint32_t>(96u, uH * 14u))
                    : uH;
                const bool need_merge = can_split && (num_ctas > uH);
                MtlAssistLeanPc pcl{
                    uH, uKvH, uHd, static_cast<uint32_t>(q_pos), 1u, swa_w, assist_afl,
                    num_ctas, kKvTile, 16u, mtp_.attn_scale, 0.0f, 0u, 0u
                };
                mtl_.encoder_set_pipeline(enc, mtl_kv_k8v3_ ? mp_k8v3_attn_streamk_ : (mtl_kv_tq3_ ? mp_tq_attn_streamk_ : mp_lean_attn_streamk_));
                mtl_.encoder_set_bytes(enc, &pcl, sizeof(pcl), 0, cb);
                mtl_.encoder_set_buffer(enc, &mtp_.mtl_assist_q, 0, 1);
                mtl_.encoder_set_buffer(enc, &src_kv.mtl_k_cache, 0, 2);
                mtl_.encoder_set_buffer(enc, &src_kv.mtl_v_cache, 0, 3);
                mtl_.encoder_set_buffer(enc, nullptr, 0, 4);
                mtl_.encoder_set_buffer(enc, nullptr, 0, 5);
                mtl_.encoder_set_buffer(enc, nullptr, 0, 6);
                mtl_.encoder_set_buffer(enc, nullptr, 0, 7);
                mtl_.encoder_set_buffer(enc, &mtp_.mtl_assist_attn_out, 0, 8);
                mtl_.encoder_set_buffer(enc, &mtl_lean_partial_m_, 0, 9);
                mtl_.encoder_set_buffer(enc, &mtl_lean_partial_l_, 0, 10);
                mtl_.encoder_set_buffer(enc, &mtl_lean_partial_o_, 0, 11);
                mtl_.encoder_set_buffer(enc, &mtl_lean_task_counts_, 0, 12);
                mtl_.encoder_dispatch_threadgroups(enc, num_ctas, 1u, 1u, 128u, 1u, 1u);
                if (need_merge) {
                    mtl_.encoder_memory_barrier(enc);
                    mtl_.encoder_set_pipeline(enc, mp_lean_attn_merge_);
                    mtl_.encoder_set_bytes(enc, &pcl, sizeof(pcl), 0, cb);
                    mtl_.encoder_set_buffer(enc, &mtp_.mtl_assist_attn_out, 0, 1);
                    mtl_.encoder_set_buffer(enc, &mtl_lean_partial_m_, 0, 2);
                    mtl_.encoder_set_buffer(enc, &mtl_lean_partial_l_, 0, 3);
                    mtl_.encoder_set_buffer(enc, &mtl_lean_partial_o_, 0, 4);
                    mtl_.encoder_set_buffer(enc, &mtl_lean_task_counts_, 0, 5);
                    mtl_.encoder_dispatch_threadgroups(enc, uH, 1u, 1u, 128u, 1u, 1u);
                }
            } else {
                MtlAttnPc pca{
                    uH, uKvH, uHd, static_cast<uint32_t>(q_pos), 1u, swa_w,
                    assist_afl, mtp_.attn_scale, 0.0f, 0u
                };
                mtl_.encoder_set_pipeline(enc, mp_gemma4_attn_);
                mtl_.encoder_set_bytes(enc, &pca, sizeof(pca), 0, cb);
                mtl_.encoder_set_buffer(enc, &mtp_.mtl_assist_q, 0, 1);
                mtl_.encoder_set_buffer(enc, &src_kv.mtl_k_cache, 0, 2);
                mtl_.encoder_set_buffer(enc, &src_kv.mtl_v_cache, 0, 3);
                mtl_.encoder_set_buffer(enc, nullptr, 0, 4);
                mtl_.encoder_set_buffer(enc, nullptr, 0, 5);
                mtl_.encoder_set_buffer(enc, nullptr, 0, 6);
                mtl_.encoder_set_buffer(enc, nullptr, 0, 7);
                mtl_.encoder_set_buffer(enc, &mtp_.mtl_assist_attn_out, 0, 8);
                mtl_.encoder_dispatch_threadgroups(enc, uH, 1u, 1u, 128u, 1u, 1u);
            }
        }
        mtl_.encoder_memory_barrier(enc);

        dispatch_gemv_mtl(enc, cb, al.attn_output.mtl_dispatch_type(), al.mtl_attn_output,
                          mtp_.mtl_assist_attn_out, 0, mtp_.mtl_assist_attn_proj, 0, static_cast<int32_t>(uQ), Da, 0u, 1);
        mtl_.encoder_memory_barrier(enc);
        if (al.mtl_attn_post_norm.valid()) {
            m_rmsnorm(mtp_.mtl_assist_attn_proj, al.mtl_attn_post_norm, mtp_.mtl_assist_attn_proj, uDa);
            mtl_.encoder_memory_barrier(enc);
        }
        m_add(mtp_.mtl_assist_x, mtp_.mtl_assist_attn_proj, mtp_.mtl_assist_attn_res, uDa);
        mtl_.encoder_memory_barrier(enc);

        m_rmsnorm(mtp_.mtl_assist_attn_res, al.mtl_ffn_norm, mtp_.mtl_assist_ffn_in, uDa);
        mtl_.encoder_memory_barrier(enc);
        dispatch_gemv_mtl(enc, cb, al.ffn_gate.mtl_dispatch_type(), al.mtl_ffn_gate,
                          mtp_.mtl_assist_ffn_in, 0, mtp_.mtl_assist_ffn_gate, 0, Da, static_cast<int32_t>(uFfn), 0u, 1);
        dispatch_gemv_mtl(enc, cb, al.ffn_up.mtl_dispatch_type(), al.mtl_ffn_up,
                          mtp_.mtl_assist_ffn_in, 0, mtp_.mtl_assist_ffn_up, 0, Da, static_cast<int32_t>(uFfn), 0u, 1);
        mtl_.encoder_memory_barrier(enc);

        MtlGegluPc pcg{uFfn, 1u, 0u, 0u};
        mtl_.encoder_set_pipeline(enc, mp_geglu_);
        mtl_.encoder_set_bytes(enc, &pcg, sizeof(pcg), 0, cb);
        mtl_.encoder_set_buffer(enc, &mtp_.mtl_assist_ffn_gate, 0, 1);
        mtl_.encoder_set_buffer(enc, &mtp_.mtl_assist_ffn_up, 0, 2);
        mtl_.encoder_set_buffer(enc, &mtp_.mtl_assist_ffn_act, 0, 3);
        mtl_.encoder_dispatch_threads(enc, uFfn, 1u, 1u, 256u, 1u, 1u);
        mtl_.encoder_memory_barrier(enc);

        dispatch_gemv_mtl(enc, cb, al.ffn_down.mtl_dispatch_type(), al.mtl_ffn_down,
                          mtp_.mtl_assist_ffn_act, 0, mtp_.mtl_assist_ffn_out, 0, static_cast<int32_t>(uFfn), Da, 0u, 1);
        mtl_.encoder_memory_barrier(enc);
        if (al.mtl_ffn_post_norm.valid()) {
            m_rmsnorm(mtp_.mtl_assist_ffn_out, al.mtl_ffn_post_norm, mtp_.mtl_assist_ffn_out, uDa);
            mtl_.encoder_memory_barrier(enc);
        }
        m_add(mtp_.mtl_assist_attn_res, mtp_.mtl_assist_ffn_out, mtp_.mtl_assist_x, uDa);
        mtl_.encoder_memory_barrier(enc);
        if (al.has_output_scale) {
            m_scale(mtp_.mtl_assist_x, mtp_.mtl_assist_x, uDa, al.output_scale);
            mtl_.encoder_memory_barrier(enc);
        }
    }

    // 3. Final output_norm -> assistant LM head (or shortlist) + post_projection -> h_next
    m_rmsnorm(mtp_.mtl_assist_x, mtp_.mtl_assist_output_norm, mtp_.mtl_assist_out_norm, uDa);
    mtl_.encoder_memory_barrier(enc);

    const bool use_sl = !mtp_.shortlist_ids.empty() && mtp_.shortlist_lm_head.valid() && mtp_.mtl_shortlist_lm_head.valid();
    const int32_t lm_rows = use_sl ? static_cast<int32_t>(mtp_.shortlist_ids.size()) : cfg.vocab_size;
    const MetalBufferRef& lm_buf = use_sl ? mtp_.mtl_shortlist_lm_head : mtp_.mtl_assist_tok_embd;
    const GgmlType lm_type = use_sl ? mtp_.shortlist_lm_head.mtl_dispatch_type() : mtp_.assist_tok_embd.mtl_dispatch_type();
    dispatch_gemv_mtl(enc, cb, lm_type, lm_buf, mtp_.mtl_assist_out_norm, 0, mtl_logits_, 0, Da, lm_rows, 0u, 1);
    if (out_h) {
        dispatch_gemv_mtl(enc, cb, mtp_.assist_post_proj.mtl_dispatch_type(), mtp_.mtl_assist_post_proj,
                          mtp_.mtl_assist_out_norm, 0, mtp_.mtl_assist_h_next, 0, Da, E, 0u, 1);
    }
    const bool use_gpu_argmax = (out_tok != nullptr) && mtp_.mtl_assist_argmax_out.valid() && mp_gemma4_ops_.valid();
    if (use_gpu_argmax) {
        mtl_.encoder_memory_barrier(enc);
        MtlOpsPc pca{5u, 0u, static_cast<uint32_t>(lm_rows), 0u, 0u, 0u, 0u, 0u, 0.0f, 0.0f};
        ops_dispatch(pca, &mtl_logits_, nullptr, &mtp_.mtl_assist_argmax_out, nullptr, 1u);
    }

    mtl_.end_encoder(enc);
    mtl_.commit_and_wait(cb);

    if (out_h) {
        std::memcpy(out_h, mtp_.mtl_assist_h_next.host_ptr, d_t_bytes);
    }
    if (out_tok) {
        const int32_t best = use_gpu_argmax
            ? static_cast<int32_t>(static_cast<const uint32_t*>(mtp_.mtl_assist_argmax_out.host_ptr)[0])
            : avx512::sample_greedy(static_cast<const float*>(mtl_logits_.host_ptr), lm_rows, nullptr);
        *out_tok = (use_sl && best >= 0 && best < lm_rows)
            ? mtp_.shortlist_ids[static_cast<size_t>(best)]
            : best;
    }
    return true;
#else
    (void)q_pos; (void)tok_id; (void)prev_h; (void)out_h; (void)out_tok;
    return false;
#endif
}

bool Gemma4Runner::mtp_assistant_draft_chain_metal(int32_t q_pos, int32_t anchor_tok, const float* prev_h, int32_t n_draft, int32_t* out_preds) {
#if STRIX_HAS_METAL && defined(__APPLE__)
    if (!mtl_active_ || !mtp_.mtl_ready || !mtp_.is_assistant || n_draft <= 0 || !prev_h || !out_preds) return false;
    const Gemma4Config& cfg = weights_.cfg;
    if (q_pos < 1 || q_pos > cfg.max_seq_len || anchor_tok < 0 || anchor_tok >= cfg.vocab_size) return false;
    if (!mp_mtp_pack_next_xh_.valid() || !mtl_tok_embd_.valid() ||
        !mtp_.mtl_assist_argmax_out.valid() || !mtp_.mtl_assist_pred_ids.valid() || !mp_gemma4_ops_.valid()) {
        return false;
    }
    const bool use_sl = !mtp_.shortlist_ids.empty() && mtp_.shortlist_lm_head.valid() && mtp_.mtl_shortlist_lm_head.valid();
    if (use_sl && !mtp_.mtl_shortlist_ids.valid()) return false;

    uint32_t emb_type_code = 0u;
    switch (weights_.tok_embd.type) {
        case GgmlType::F32:  emb_type_code = 0u; break;
        case GgmlType::F16:  emb_type_code = 1u; break;
        case GgmlType::Q4_0:
            if ((cfg.d_model % 32) != 0) return false;
            emb_type_code = 2u;
            break;
        case GgmlType::BF16: emb_type_code = 3u; break;
        default: return false;
    }
    if (n_draft > 16) return false;

    const int32_t E    = cfg.d_model;
    const int32_t Da   = mtp_.assist_d_model;
    const uint32_t uDa = static_cast<uint32_t>(Da);
    const uint32_t uH  = static_cast<uint32_t>(mtp_.assist_n_heads);
    const size_t d_t_bytes = static_cast<size_t>(E) * sizeof(float);
    const float emb_scale  = std::sqrt(static_cast<float>(E));

    struct MtlOpsPc { uint32_t mode, sub_op, p0, p1, p2, p3, flags, _pad; float f0, f1; };
    struct MtlAttnPc { uint32_t n_heads, n_kv_heads, head_dim, base_pos, batch, sliding_window, flags; float attn_scale, softcap; uint32_t _pad; };
    struct MtlAssistLeanPc { uint32_t n_heads, n_kv_heads, head_dim, base_pos, batch, sliding_window, flags, num_ctas, kv_tile, max_splits; float attn_scale, softcap; uint32_t _pad, _pad1; };
    struct MtlGegluPc { uint32_t dim, batch, mode, _pad; };
    struct MtlPackXhPc { uint32_t E, use_sl, emb_type, step_idx, n_sl, pack_next; float emb_scale; uint32_t _pad; };

    // Populate initial UMA mtl_assist_xh for d == 0
    float* xh_dst = static_cast<float*>(mtp_.mtl_assist_xh.host_ptr);
    const size_t emb_rb = ggml_row_bytes(weights_.tok_embd.type, static_cast<uint64_t>(E));
    dequant_row(weights_.tok_embd.type, weights_.tok_embd.host_ptr + static_cast<size_t>(anchor_tok) * emb_rb, xh_dst, E);
    for (int32_t i = 0; i < E; ++i) xh_dst[i] *= emb_scale;
    std::memcpy(xh_dst + E, prev_h, d_t_bytes);

    void* cb  = mtl_.begin_step_command_buffer();
    void* enc = mtl_.begin_compute_encoder(cb);

    auto ops_dispatch = [&](const MtlOpsPc& pc, const MetalBufferRef* a, const MetalBufferRef* b,
                            const MetalBufferRef* c, const MetalBufferRef* d, uint32_t gx) {
        mtl_.encoder_set_pipeline(enc, mp_gemma4_ops_);
        mtl_.encoder_set_bytes(enc, &pc, sizeof(pc), 0, cb);
        mtl_.encoder_set_buffer(enc, a, 0, 1);
        mtl_.encoder_set_buffer(enc, b, 0, 2);
        mtl_.encoder_set_buffer(enc, c, 0, 3);
        mtl_.encoder_set_buffer(enc, d, 0, 4);
        mtl_.encoder_set_buffer(enc, nullptr, 0, 5);
        mtl_.encoder_dispatch_threadgroups(enc, gx, 1u, 1u, 256u, 1u, 1u);
    };
    auto m_rmsnorm = [&](const MetalBufferRef& x, const MetalBufferRef& w, const MetalBufferRef& y, uint32_t dim) {
        MtlOpsPc pc{0u, 0u, dim, 1u, 0u, 0u, 1u, 0u, mtp_.rms_eps, 1.0f};
        ops_dispatch(pc, &x, &w, &y, nullptr, 1u);
    };
    auto m_add = [&](const MetalBufferRef& a, const MetalBufferRef& b, const MetalBufferRef& c, uint32_t n) {
        MtlOpsPc pc{3u, 0u, n, 0u, 0u, 0u, 1u, 0u, 0.0f, 0.0f};
        ops_dispatch(pc, &a, &b, &c, nullptr, (n + 255u) / 256u);
    };
    auto m_scale = [&](const MetalBufferRef& a, const MetalBufferRef& c, uint32_t n, float s) {
        MtlOpsPc pc{3u, 1u, n, 0u, 0u, 0u, 0u, 0u, s, 0.0f};
        ops_dispatch(pc, &a, nullptr, &c, nullptr, (n + 255u) / 256u);
    };

    const int32_t lm_rows = use_sl ? static_cast<int32_t>(mtp_.shortlist_ids.size()) : cfg.vocab_size;
    const MetalBufferRef& lm_buf = use_sl ? mtp_.mtl_shortlist_lm_head : mtp_.mtl_assist_tok_embd;
    const GgmlType lm_type = use_sl ? mtp_.shortlist_lm_head.mtl_dispatch_type() : mtp_.assist_tok_embd.mtl_dispatch_type();
    const uint32_t assist_afl = 16u | (mtl_kv_fp16_ ? 32u : 0u) | ((mtl_kv_tq3_ || mtl_kv_k8v3_) ? 64u : 0u);
    constexpr uint32_t kKvTile = 256u;

    for (int32_t d = 0; d < n_draft; ++d) {
        const bool need_h_next = (d + 1 < n_draft);

        dispatch_gemv_mtl(enc, cb, mtp_.assist_pre_proj.mtl_dispatch_type(), mtp_.mtl_assist_pre_proj,
                          mtp_.mtl_assist_xh, 0, mtp_.mtl_assist_x, 0, 2 * E, Da, 0u, 1);
        mtl_.encoder_memory_barrier(enc);

        for (int32_t il = 0; il < mtp_.assist_n_layers; ++il) {
            const Gemma4MtpAssistantLayer& al = mtp_.assist_layers[static_cast<size_t>(il)];
            const uint32_t uHd  = static_cast<uint32_t>(al.head_dim);
            const uint32_t uKvH = static_cast<uint32_t>(al.n_kv_heads);
            const uint32_t uQ   = uH * uHd;
            const uint32_t uFfn = static_cast<uint32_t>(al.ffn_dim);
            const float    freq_base = al.is_swa ? mtp_.assist_rope_freq_base_swa : mtp_.assist_rope_freq_base;
            const uint32_t rope_dim  = static_cast<uint32_t>(al.is_swa ? mtp_.assist_rope_dim_swa : mtp_.assist_rope_dim);
            const MetalBufferRef* rf_ptr = (!al.is_swa && mtp_.mtl_assist_rope_freqs.valid())
                ? &mtp_.mtl_assist_rope_freqs : nullptr;

            m_rmsnorm(mtp_.mtl_assist_x, al.mtl_attn_norm, mtp_.mtl_assist_attn_in, uDa);
            mtl_.encoder_memory_barrier(enc);
            dispatch_gemv_mtl(enc, cb, al.attn_q.mtl_dispatch_type(), al.mtl_attn_q,
                              mtp_.mtl_assist_attn_in, 0, mtp_.mtl_assist_q, 0, Da, static_cast<int32_t>(uQ), 0u, 1);
            mtl_.encoder_memory_barrier(enc);

            {
                const uint32_t fl = (al.mtl_attn_q_norm.valid() ? 1u : 0u) | (rf_ptr ? 2u : 0u);
                MtlOpsPc pcq{1u, 3u, uHd, uH, rope_dim, static_cast<uint32_t>(q_pos), fl, 0u, mtp_.rms_eps, freq_base};
                ops_dispatch(pcq, &mtp_.mtl_assist_q, al.mtl_attn_q_norm.valid() ? &al.mtl_attn_q_norm : nullptr,
                             rf_ptr, nullptr, uH);
            }
            mtl_.encoder_memory_barrier(enc);

            const Gemma4LayerKvState& src_kv = kv_states_[static_cast<size_t>(al.src_kv_layer)];
            const uint32_t swa_w = (al.is_swa && mtp_.assist_sliding_window > 0)
                ? static_cast<uint32_t>(mtp_.assist_sliding_window) : 0u;
            const uint32_t max_span = (swa_w > 0u) ? std::min<uint32_t>(static_cast<uint32_t>(q_pos), swa_w) : static_cast<uint32_t>(q_pos);
            const uint32_t tiles_per_t = std::max<uint32_t>(1u, (max_span + kKvTile - 1u) / kKvTile);
            const bool can_split = (uH <= static_cast<uint32_t>(DraftTree::kMaxNodes * cfg.n_heads)) &&
                                   (max_span >= 512u) && (tiles_per_t >= 2u) &&
                                   mp_lean_attn_merge_.valid() && mtl_lean_partial_o_.valid();

            if (mtl_kv_k8v3_ || mtl_kv_tq3_ || (can_split && mp_lean_attn_streamk_.valid())) {
                const uint32_t num_ctas = can_split
                    ? std::min<uint32_t>(uH * tiles_per_t, std::min<uint32_t>(96u, uH * 14u))
                    : uH;
                const bool need_merge = can_split && (num_ctas > uH);
                MtlAssistLeanPc pcl{
                    uH, uKvH, uHd, static_cast<uint32_t>(q_pos), 1u, swa_w, assist_afl,
                    num_ctas, kKvTile, 16u, mtp_.attn_scale, 0.0f, 0u, 0u
                };
                mtl_.encoder_set_pipeline(enc, mtl_kv_k8v3_ ? mp_k8v3_attn_streamk_ : (mtl_kv_tq3_ ? mp_tq_attn_streamk_ : mp_lean_attn_streamk_));
                mtl_.encoder_set_bytes(enc, &pcl, sizeof(pcl), 0, cb);
                mtl_.encoder_set_buffer(enc, &mtp_.mtl_assist_q, 0, 1);
                mtl_.encoder_set_buffer(enc, &src_kv.mtl_k_cache, 0, 2);
                mtl_.encoder_set_buffer(enc, &src_kv.mtl_v_cache, 0, 3);
                mtl_.encoder_set_buffer(enc, nullptr, 0, 4);
                mtl_.encoder_set_buffer(enc, nullptr, 0, 5);
                mtl_.encoder_set_buffer(enc, nullptr, 0, 6);
                mtl_.encoder_set_buffer(enc, nullptr, 0, 7);
                mtl_.encoder_set_buffer(enc, &mtp_.mtl_assist_attn_out, 0, 8);
                mtl_.encoder_set_buffer(enc, &mtl_lean_partial_m_, 0, 9);
                mtl_.encoder_set_buffer(enc, &mtl_lean_partial_l_, 0, 10);
                mtl_.encoder_set_buffer(enc, &mtl_lean_partial_o_, 0, 11);
                mtl_.encoder_set_buffer(enc, &mtl_lean_task_counts_, 0, 12);
                mtl_.encoder_dispatch_threadgroups(enc, num_ctas, 1u, 1u, 128u, 1u, 1u);
                if (need_merge) {
                    mtl_.encoder_memory_barrier(enc);
                    mtl_.encoder_set_pipeline(enc, mp_lean_attn_merge_);
                    mtl_.encoder_set_bytes(enc, &pcl, sizeof(pcl), 0, cb);
                    mtl_.encoder_set_buffer(enc, &mtp_.mtl_assist_attn_out, 0, 1);
                    mtl_.encoder_set_buffer(enc, &mtl_lean_partial_m_, 0, 2);
                    mtl_.encoder_set_buffer(enc, &mtl_lean_partial_l_, 0, 3);
                    mtl_.encoder_set_buffer(enc, &mtl_lean_partial_o_, 0, 4);
                    mtl_.encoder_set_buffer(enc, &mtl_lean_task_counts_, 0, 5);
                    mtl_.encoder_dispatch_threadgroups(enc, uH, 1u, 1u, 128u, 1u, 1u);
                }
            } else {
                MtlAttnPc pca{
                    uH, uKvH, uHd, static_cast<uint32_t>(q_pos), 1u, swa_w,
                    assist_afl, mtp_.attn_scale, 0.0f, 0u
                };
                mtl_.encoder_set_pipeline(enc, mp_gemma4_attn_);
                mtl_.encoder_set_bytes(enc, &pca, sizeof(pca), 0, cb);
                mtl_.encoder_set_buffer(enc, &mtp_.mtl_assist_q, 0, 1);
                mtl_.encoder_set_buffer(enc, &src_kv.mtl_k_cache, 0, 2);
                mtl_.encoder_set_buffer(enc, &src_kv.mtl_v_cache, 0, 3);
                mtl_.encoder_set_buffer(enc, nullptr, 0, 4);
                mtl_.encoder_set_buffer(enc, nullptr, 0, 5);
                mtl_.encoder_set_buffer(enc, nullptr, 0, 6);
                mtl_.encoder_set_buffer(enc, nullptr, 0, 7);
                mtl_.encoder_set_buffer(enc, &mtp_.mtl_assist_attn_out, 0, 8);
                mtl_.encoder_dispatch_threadgroups(enc, uH, 1u, 1u, 128u, 1u, 1u);
            }
            mtl_.encoder_memory_barrier(enc);

            dispatch_gemv_mtl(enc, cb, al.attn_output.mtl_dispatch_type(), al.mtl_attn_output,
                              mtp_.mtl_assist_attn_out, 0, mtp_.mtl_assist_attn_proj, 0, static_cast<int32_t>(uQ), Da, 0u, 1);
            mtl_.encoder_memory_barrier(enc);
            if (al.mtl_attn_post_norm.valid()) {
                m_rmsnorm(mtp_.mtl_assist_attn_proj, al.mtl_attn_post_norm, mtp_.mtl_assist_attn_proj, uDa);
                mtl_.encoder_memory_barrier(enc);
            }
            m_add(mtp_.mtl_assist_x, mtp_.mtl_assist_attn_proj, mtp_.mtl_assist_attn_res, uDa);
            mtl_.encoder_memory_barrier(enc);

            m_rmsnorm(mtp_.mtl_assist_attn_res, al.mtl_ffn_norm, mtp_.mtl_assist_ffn_in, uDa);
            mtl_.encoder_memory_barrier(enc);
            dispatch_gemv_mtl(enc, cb, al.ffn_gate.mtl_dispatch_type(), al.mtl_ffn_gate,
                              mtp_.mtl_assist_ffn_in, 0, mtp_.mtl_assist_ffn_gate, 0, Da, static_cast<int32_t>(uFfn), 0u, 1);
            dispatch_gemv_mtl(enc, cb, al.ffn_up.mtl_dispatch_type(), al.mtl_ffn_up,
                              mtp_.mtl_assist_ffn_in, 0, mtp_.mtl_assist_ffn_up, 0, Da, static_cast<int32_t>(uFfn), 0u, 1);
            mtl_.encoder_memory_barrier(enc);

            MtlGegluPc pcg{uFfn, 1u, 0u, 0u};
            mtl_.encoder_set_pipeline(enc, mp_geglu_);
            mtl_.encoder_set_bytes(enc, &pcg, sizeof(pcg), 0, cb);
            mtl_.encoder_set_buffer(enc, &mtp_.mtl_assist_ffn_gate, 0, 1);
            mtl_.encoder_set_buffer(enc, &mtp_.mtl_assist_ffn_up, 0, 2);
            mtl_.encoder_set_buffer(enc, &mtp_.mtl_assist_ffn_act, 0, 3);
            mtl_.encoder_dispatch_threads(enc, uFfn, 1u, 1u, 256u, 1u, 1u);
            mtl_.encoder_memory_barrier(enc);

            dispatch_gemv_mtl(enc, cb, al.ffn_down.mtl_dispatch_type(), al.mtl_ffn_down,
                              mtp_.mtl_assist_ffn_act, 0, mtp_.mtl_assist_ffn_out, 0, static_cast<int32_t>(uFfn), Da, 0u, 1);
            mtl_.encoder_memory_barrier(enc);
            if (al.mtl_ffn_post_norm.valid()) {
                m_rmsnorm(mtp_.mtl_assist_ffn_out, al.mtl_ffn_post_norm, mtp_.mtl_assist_ffn_out, uDa);
                mtl_.encoder_memory_barrier(enc);
            }
            m_add(mtp_.mtl_assist_attn_res, mtp_.mtl_assist_ffn_out, mtp_.mtl_assist_x, uDa);
            mtl_.encoder_memory_barrier(enc);
            if (al.has_output_scale) {
                m_scale(mtp_.mtl_assist_x, mtp_.mtl_assist_x, uDa, al.output_scale);
                mtl_.encoder_memory_barrier(enc);
            }
        }

        m_rmsnorm(mtp_.mtl_assist_x, mtp_.mtl_assist_output_norm, mtp_.mtl_assist_out_norm, uDa);
        mtl_.encoder_memory_barrier(enc);

        dispatch_gemv_mtl(enc, cb, lm_type, lm_buf, mtp_.mtl_assist_out_norm, 0, mtl_logits_, 0, Da, lm_rows, 0u, 1);
        if (need_h_next) {
            dispatch_gemv_mtl(enc, cb, mtp_.assist_post_proj.mtl_dispatch_type(), mtp_.mtl_assist_post_proj,
                              mtp_.mtl_assist_out_norm, 0, mtp_.mtl_assist_h_next, 0, Da, E, 0u, 1);
        }
        mtl_.encoder_memory_barrier(enc);
        MtlOpsPc pca{5u, 0u, static_cast<uint32_t>(lm_rows), 0u, 0u, 0u, 0u, 0u, 0.0f, 0.0f};
        ops_dispatch(pca, &mtl_logits_, nullptr, &mtp_.mtl_assist_argmax_out, nullptr, 1u);
        mtl_.encoder_memory_barrier(enc);

        MtlPackXhPc pcp{
            static_cast<uint32_t>(E),
            use_sl ? 1u : 0u,
            emb_type_code,
            static_cast<uint32_t>(d),
            use_sl ? static_cast<uint32_t>(mtp_.shortlist_ids.size()) : 0u,
            need_h_next ? 1u : 0u,
            emb_scale,
            0u
        };
        mtl_.encoder_set_pipeline(enc, mp_mtp_pack_next_xh_);
        mtl_.encoder_set_bytes(enc, &pcp, sizeof(pcp), 0, cb);
        mtl_.encoder_set_buffer(enc, &mtp_.mtl_assist_argmax_out, 0, 1);
        mtl_.encoder_set_buffer(enc, use_sl ? &mtp_.mtl_shortlist_ids : nullptr, 0, 2);
        mtl_.encoder_set_buffer(enc, &mtp_.mtl_assist_pred_ids, 0, 3);
        mtl_.encoder_set_buffer(enc, &mtl_tok_embd_, 0, 4);
        mtl_.encoder_set_buffer(enc, &mtp_.mtl_assist_h_next, 0, 5);
        mtl_.encoder_set_buffer(enc, &mtp_.mtl_assist_xh, 0, 6);
        mtl_.encoder_dispatch_threadgroups(enc, 1u, 1u, 1u, 256u, 1u, 1u);
        if (need_h_next) {
            mtl_.encoder_memory_barrier(enc);
        }
    }

    mtl_.end_encoder(enc);
    mtl_.commit_and_wait(cb);

    std::memcpy(out_preds, mtp_.mtl_assist_pred_ids.host_ptr, static_cast<size_t>(n_draft) * sizeof(int32_t));
    return true;
#else
    (void)q_pos; (void)anchor_tok; (void)prev_h; (void)n_draft; (void)out_preds;
    return false;
#endif
}

bool Gemma4Runner::mtp_step_dispatch(int32_t pos, int32_t tok_id, const float* prev_h, float* out_h, bool emit_logits, int32_t* out_tok) {
    if (vk_active_ && mtp_.vk_ready) {
        return mtp_step_vulkan(pos, tok_id, prev_h, out_h, emit_logits, out_tok);
    }
#if STRIX_HAS_METAL && defined(__APPLE__)
    if (mtl_active_ && mtp_.mtl_ready) {
        return mtp_step_metal(pos, tok_id, prev_h, out_h, emit_logits, out_tok);
    }
#endif
    return mtp_step_cpu(pos, tok_id, prev_h, out_h, emit_logits, out_tok);
}

bool Gemma4Runner::mtp_draft_chain(int32_t anchor_tok, int32_t start_pos, int32_t max_nodes, DraftTree* out_tree) {
    if (!initialized_ || !mtp_.loaded || !out_tree || start_pos < 1 || max_nodes < 2) return false;
    const Gemma4Config& cfg = weights_.cfg;
    const int32_t E = cfg.d_model;
    const int32_t pair_pos = start_pos - 1;
    if (pair_pos >= cfg.max_seq_len) return false;

    if (mtp_.is_assistant) {
        // Gemma 4 Assistant shares target's committed KV directly (ZERO catch-up!).
        // All draft steps d = 0..n_draft-1 use the same position q_pos = start_pos.
        const int32_t n_draft = std::min<int32_t>({mtp_.depth, max_nodes - 1, DraftTree::kMaxNodes - 1, cfg.max_seq_len - start_pos});
        if (n_draft <= 0) return false;

        DraftTree tree{};
        tree.num_nodes = 1;
        tree.token_ids[0] = anchor_tok;
        tree.parent_idx[0] = -1;
        tree.depth[0] = 0;

        std::vector<float> h_cur(static_cast<size_t>(E));
        std::vector<float> h_next(static_cast<size_t>(E));
        const float* h_prev = mtp_.trunk_h_hist.data() + static_cast<size_t>(pair_pos) * E;
        int32_t tok = anchor_tok;

#if STRIX_HAS_METAL && defined(__APPLE__)
        if (mtl_active_ && mtp_.mtl_ready) {
            int32_t preds[16] = {};
            if (mtp_assistant_draft_chain_metal(start_pos, anchor_tok, h_prev, n_draft, preds)) {
                for (int32_t d = 0; d < n_draft; ++d) {
                    if (preds[d] < 0) break;
                    const int32_t ni = tree.num_nodes++;
                    tree.token_ids[ni] = preds[d];
                    tree.parent_idx[ni] = ni - 1;
                    tree.depth[ni] = ni;
                }
                if (tree.num_nodes <= 1 || !tree.rebuild_masks()) return false;
                *out_tree = tree;
                return true;
            }
        }
#endif

        for (int32_t d = 0; d < n_draft; ++d) {
            int32_t pred = -1;
            const bool need_h_next = (d + 1 < n_draft);
            bool ok = false;
            if (vk_active_ && mtp_.vk_ready) {
                ok = mtp_assistant_step_vulkan(start_pos, tok, h_prev, need_h_next ? h_next.data() : nullptr, &pred);
            } else
#if STRIX_HAS_METAL && defined(__APPLE__)
            if (mtl_active_ && mtp_.mtl_ready) {
                ok = mtp_assistant_step_metal(start_pos, tok, h_prev, need_h_next ? h_next.data() : nullptr, &pred);
            } else
#endif
            {
                ok = mtp_assistant_step_cpu(start_pos, tok, h_prev, need_h_next ? h_next.data() : nullptr, &pred);
            }
            if (!ok || pred < 0) break;

            const int32_t ni = tree.num_nodes++;
            tree.token_ids[ni] = pred;
            tree.parent_idx[ni] = ni - 1;
            tree.depth[ni] = ni;
            tok = pred;
            if (need_h_next) {
                h_cur.swap(h_next);
                h_prev = h_cur.data();
            }
        }
        if (tree.num_nodes <= 1 || !tree.rebuild_masks()) return false;
        *out_tree = tree;
        return true;
    }

    // 1. Catch up any un-ingested committed pairs [mtp_.kv_pos .. pair_pos - 1]
    while (mtp_.kv_pos < pair_pos) {
        const int32_t p = mtp_.kv_pos;
        const int32_t next_tok = mtp_.committed_toks[static_cast<size_t>(p + 1)];
        if (next_tok < 0 || next_tok >= cfg.vocab_size) return false;
        const float* h_p = mtp_.trunk_h_hist.data() + static_cast<size_t>(p) * E;
        if (!mtp_step_dispatch(p, next_tok, h_p, nullptr, /*emit_logits=*/false, nullptr)) {
            return false;
        }
        mtp_.kv_pos = p + 1;
    }

    // 2. Autoregressive draft chain starting at pair_pos with (anchor_tok, trunk_h[pair_pos])
    const int32_t n_draft = std::min<int32_t>({mtp_.depth, max_nodes - 1, DraftTree::kMaxNodes - 1, cfg.max_seq_len - pair_pos - 1});
    if (n_draft <= 0) return false;

    DraftTree tree{};
    tree.num_nodes = 1;
    tree.token_ids[0] = anchor_tok;
    tree.parent_idx[0] = -1;
    tree.depth[0] = 0;

    std::vector<float> h_cur(static_cast<size_t>(E));
    std::vector<float> h_next(static_cast<size_t>(E));
    const float* h_prev = mtp_.trunk_h_hist.data() + static_cast<size_t>(pair_pos) * E;
    int32_t tok = anchor_tok;

    for (int32_t d = 0; d < n_draft; ++d) {
        int32_t pred = -1;
        if (!mtp_step_dispatch(pair_pos + d, tok, h_prev, h_next.data(), /*emit_logits=*/true, &pred) || pred < 0) {
            break;
        }
        if (d == 0) {
            // d==0 used true committed (anchor_tok, trunk_h[pair_pos]); advance kv_pos to skip re-ingest.
            mtp_.kv_pos = pair_pos + 1;
        }
        const int32_t ni = tree.num_nodes++;
        tree.token_ids[ni] = pred;
        tree.parent_idx[ni] = ni - 1;
        tree.depth[ni] = ni;
        tok = pred;
        h_cur.swap(h_next);
        h_prev = h_cur.data();
    }
    if (tree.num_nodes <= 1 || !tree.rebuild_masks()) return false;
    *out_tree = tree;
    return true;
}

} // namespace strix
