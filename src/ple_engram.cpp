#include "strix/ple_engram.h"

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <cerrno>
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
#endif

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <thread>
#include <vector>

#if defined(__AVX512F__) || defined(__AVX2__) || defined(__F16C__)
#include <immintrin.h>
#endif

namespace strix {

namespace {

inline float fp16_to_fp32(uint16_t h) {
#if defined(__F16C__) || (defined(_MSC_VER) && defined(__AVX2__))
    return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(static_cast<int>(h))));
#else
    uint32_t sign = (h & 0x8000u) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t bits = 0;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            exp = 1;
            while ((mant & 0x0400u) == 0) { mant <<= 1; exp--; }
            mant &= 0x03FFu;
            bits = sign | ((exp + 112) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112) << 23) | (mant << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(float));
    return f;
#endif
}

inline float bf16_to_fp32(uint16_t b) {
    uint32_t bits = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(float));
    return f;
}

// Exact OCP FP8 E4M3FN -> FP32 scalar decode (bias=7, max=448.0, 0x7F/0xFF NaN -> 0.0f).
inline float fp8_e4m3fn_to_fp32(uint8_t b) {
    const uint32_t sign = static_cast<uint32_t>(b & 0x80u) << 24;
    const uint32_t u    = static_cast<uint32_t>(b & 0x7Fu);
    if (u == 0x7Fu) return 0.0f; // NaN -> safe 0.0f for embedding lookup
    if (u < 8u) {
        // Zero (u==0) or subnormal: (-1)^s * u * 2^-9
        const float mag = static_cast<float>(u) * (1.0f / 512.0f);
        return sign ? -mag : mag;
    }
    // Normal: exp = (u >> 3) in 1..15, mant = (u & 7) -> exact IEEE FP32 bits
    const uint32_t bits = sign | ((u << 20) + (120u << 23));
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(float));
    return f;
}

// Pure-register Zen 5 AVX-512 FP8 E4M3FN -> FP32 row dequantizer (128 B/row, zero L1D gather conflicts).
// Falls back to 1 KiB pre-scaled L1D LUT on non-AVX512 hosts.
inline void dequant_fp8_e4m3_row(const uint8_t* src,
                                 float* dst,
                                 int32_t head_dim,
                                 float scale,
                                 const float* pre_scaled_lut256) {
#if defined(__AVX512F__)
    (void)pre_scaled_lut256;
    const __m512i v_mask7f   = _mm512_set1_epi32(0x7F);
    const __m512i v_mask80   = _mm512_set1_epi32(0x80);
    const __m512i v_8        = _mm512_set1_epi32(8);
    const __m512i v_nan      = _mm512_set1_epi32(0x7F);
    const __m512i v_exp_bias = _mm512_set1_epi32(120 << 23);
    const __m512  v_scale    = _mm512_set1_ps(scale);
    const __m512  v_subscale = _mm512_set1_ps(scale * (1.0f / 512.0f));

    int32_t i = 0;
    for (; i + 16 <= head_dim; i += 16) {
        const __m128i raw8  = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i));
        const __m512i b     = _mm512_cvtepu8_epi32(raw8);
        const __m512i u     = _mm512_and_si512(b, v_mask7f);
        const __m512i sign  = _mm512_slli_epi32(_mm512_and_si512(b, v_mask80), 24);

        const __mmask16 k_sub = _mm512_cmplt_epu32_mask(u, v_8);
        const __mmask16 k_ok  = _mm512_cmpneq_epi32_mask(u, v_nan);

        // Normal magnitude: bit-cast ((u << 20) + (120 << 23)) * scale
        const __m512i norm_bits = _mm512_add_epi32(_mm512_slli_epi32(u, 20), v_exp_bias);
        const __m512  norm_mag  = _mm512_mul_ps(_mm512_castsi512_ps(norm_bits), v_scale);

        // Subnormal / zero magnitude: float(u) * (scale / 512)
        const __m512  sub_mag   = _mm512_mul_ps(_mm512_cvtepi32_ps(u), v_subscale);

        // Blend subnormals, apply sign bit (XOR handles any sign of scale), and zero NaN lanes
        const __m512  mag      = _mm512_mask_blend_ps(k_sub, norm_mag, sub_mag);
        const __m512i signed_i = _mm512_xor_si512(_mm512_castps_si512(mag), sign);
        const __m512  out_v    = _mm512_maskz_mov_ps(k_ok, _mm512_castsi512_ps(signed_i));
        _mm512_storeu_ps(dst + i, out_v);
    }
    for (; i < head_dim; ++i) {
        dst[i] = fp8_e4m3fn_to_fp32(src[i]) * scale;
    }
#else
    (void)scale;
    for (int32_t i = 0; i < head_dim; ++i) {
        dst[i] = pre_scaled_lut256[src[i]];
    }
#endif
}

inline void dequant_q8_0_row(const uint8_t* src, float* dst, int32_t head_dim, float extra_scale) {
    const int32_t nb = head_dim / 32;
    for (int32_t b = 0; b < nb; ++b) {
        const uint8_t* blk = src + static_cast<size_t>(b) * 34;
        uint16_t dh = 0;
        std::memcpy(&dh, blk, 2);
        const float d = fp16_to_fp32(dh) * extra_scale;
        const int8_t* qs = reinterpret_cast<const int8_t*>(blk + 2);
        float* out = dst + static_cast<size_t>(b) * 32;
#if defined(__AVX512F__)
        __m512 vd = _mm512_set1_ps(d);
        __m128i q0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qs));
        __m128i q1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qs + 16));
        __m512 f0 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(q0));
        __m512 f1 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(q1));
        _mm512_storeu_ps(out,      _mm512_mul_ps(f0, vd));
        _mm512_storeu_ps(out + 16, _mm512_mul_ps(f1, vd));
#else
    for (int i = 0; i < 32; ++i) {
        out[i] = static_cast<float>(qs[i]) * d;
    }
#endif
    }
}

static constexpr int8_t kValuesIQ4NL[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10,
       1,   13,  25,  38,  53,  69,  89, 113
};

// Exact GGML block_iq4_nl row dequantizer (18 B / 32 weights, split-half nibble order 0..15 / 16..31).
inline void dequant_iq4_nl_row(const uint8_t* src, float* dst, int32_t head_dim, float extra_scale) {
    const int32_t nb = head_dim / 32;
#if defined(__AVX512F__) && (defined(__SSSE3__) || defined(__AVX2__) || defined(_MSC_VER))
    const __m128i lut = _mm_loadu_si128(reinterpret_cast<const __m128i*>(kValuesIQ4NL));
    const __m128i m0f = _mm_set1_epi8(0x0F);
    for (int32_t b = 0; b < nb; ++b) {
        const uint8_t* blk = src + static_cast<size_t>(b) * 18;
        uint16_t dh = 0;
        std::memcpy(&dh, blk, 2);
        const __m512  vd = _mm512_set1_ps(fp16_to_fp32(dh) * extra_scale);
        const __m128i q  = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk + 2));
        const __m128i lo = _mm_shuffle_epi8(lut, _mm_and_si128(q, m0f));
        const __m128i hi = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(q, 4), m0f));
        const __m512  f0 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(lo)), vd);
        const __m512  f1 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(hi)), vd);
        float* out = dst + static_cast<size_t>(b) * 32;
        _mm512_storeu_ps(out,      f0);
        _mm512_storeu_ps(out + 16, f1);
    }
#elif defined(__AVX2__)
    const __m128i lut = _mm_loadu_si128(reinterpret_cast<const __m128i*>(kValuesIQ4NL));
    const __m128i m0f = _mm_set1_epi8(0x0F);
    for (int32_t b = 0; b < nb; ++b) {
        const uint8_t* blk = src + static_cast<size_t>(b) * 18;
        uint16_t dh = 0;
        std::memcpy(&dh, blk, 2);
        const __m256  vd = _mm256_set1_ps(fp16_to_fp32(dh) * extra_scale);
        const __m128i q  = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk + 2));
        const __m128i lo = _mm_shuffle_epi8(lut, _mm_and_si128(q, m0f));
        const __m128i hi = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(q, 4), m0f));
        const __m256  f0 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo)), vd);
        const __m256  f1 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo, 8))), vd);
        const __m256  f2 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi)), vd);
        const __m256  f3 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi, 8))), vd);
        float* out = dst + static_cast<size_t>(b) * 32;
        _mm256_storeu_ps(out +  0, f0);
        _mm256_storeu_ps(out +  8, f1);
        _mm256_storeu_ps(out + 16, f2);
        _mm256_storeu_ps(out + 24, f3);
    }
#else
    for (int32_t b = 0; b < nb; ++b) {
        const uint8_t* blk = src + static_cast<size_t>(b) * 18;
        uint16_t dh = 0;
        std::memcpy(&dh, blk, 2);
        const float d = fp16_to_fp32(dh) * extra_scale;
        const uint8_t* qs = blk + 2;
        float* out = dst + static_cast<size_t>(b) * 32;
        for (int l = 0; l < 16; ++l) {
            out[l +  0] = static_cast<float>(kValuesIQ4NL[qs[l] & 0x0F]) * d;
            out[l + 16] = static_cast<float>(kValuesIQ4NL[qs[l] >> 4])   * d;
        }
    }
#endif
}

inline void get_scale_min_k4_ple(int j, const uint8_t* q, uint8_t& d, uint8_t& m) {
    if (j < 4) {
        d = q[j] & 63u;
        m = q[j + 4] & 63u;
    } else {
        d = static_cast<uint8_t>((q[j + 4] & 0x0Fu) | ((q[j - 4] >> 6) << 4));
        m = static_cast<uint8_t>((q[j + 4] >> 4) | ((q[j] >> 6) << 4));
    }
}

inline void dequant_q4_0_row(const uint8_t* src, float* dst, int32_t dim, float extra_scale) {
    const int32_t nb = dim / 32;
    for (int32_t b = 0; b < nb; ++b) {
        const uint8_t* blk = src + static_cast<size_t>(b) * 18;
        uint16_t dh = 0;
        std::memcpy(&dh, blk, 2);
        const float d = fp16_to_fp32(dh) * extra_scale;
        const uint8_t* qs = blk + 2;
        float* out = dst + static_cast<size_t>(b) * 32;
        for (int l = 0; l < 16; ++l) {
            out[l +  0] = static_cast<float>(static_cast<int>(qs[l] & 0x0F) - 8) * d;
            out[l + 16] = static_cast<float>(static_cast<int>(qs[l] >> 4)   - 8) * d;
        }
    }
}

inline void dequant_q4_k_row(const uint8_t* src, float* dst, int32_t dim, float extra_scale) {
    const int32_t nb = dim / 256;
    for (int32_t b = 0; b < nb; ++b) {
        const uint8_t* blk = src + static_cast<size_t>(b) * 144;
        uint16_t dh = 0, dmh = 0;
        std::memcpy(&dh, blk, 2);
        std::memcpy(&dmh, blk + 2, 2);
        const float d    = fp16_to_fp32(dh)  * extra_scale;
        const float dmin = fp16_to_fp32(dmh) * extra_scale;
        const uint8_t* scales = blk + 4;
        const uint8_t* qs     = blk + 16;
        float* out = dst + static_cast<size_t>(b) * 256;
        int is = 0;
        for (int j = 0; j < 256; j += 64) {
            uint8_t sc0 = 0, m0 = 0, sc1 = 0, m1 = 0;
            get_scale_min_k4_ple(is + 0, scales, sc0, m0);
            get_scale_min_k4_ple(is + 1, scales, sc1, m1);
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
}

inline void dequant_q5_k_row(const uint8_t* src, float* dst, int32_t dim, float extra_scale) {
    const int32_t nb = dim / 256;
    for (int32_t b = 0; b < nb; ++b) {
        const uint8_t* blk = src + static_cast<size_t>(b) * 176;
        uint16_t dh = 0, dmh = 0;
        std::memcpy(&dh, blk, 2);
        std::memcpy(&dmh, blk + 2, 2);
        const float d    = fp16_to_fp32(dh)  * extra_scale;
        const float dmin = fp16_to_fp32(dmh) * extra_scale;
        const uint8_t* scales = blk + 4;
        const uint8_t* qh     = blk + 16;
        const uint8_t* qs     = blk + 48;
        float* out = dst + static_cast<size_t>(b) * 256;
        int is = 0;
        uint8_t u1 = 1u, u2 = 2u;
        for (int j = 0; j < 256; j += 64) {
            uint8_t sc0 = 0, m0 = 0, sc1 = 0, m1 = 0;
            get_scale_min_k4_ple(is + 0, scales, sc0, m0);
            get_scale_min_k4_ple(is + 1, scales, sc1, m1);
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
}

inline void dequant_q6_k_row(const uint8_t* src, float* dst, int32_t dim, float extra_scale) {
    const int32_t nb = dim / 256;
    for (int32_t b = 0; b < nb; ++b) {
        const uint8_t* blk = src + static_cast<size_t>(b) * 210;
        const uint8_t* ql = blk;
        const uint8_t* qh = blk + 128;
        const int8_t*  sc = reinterpret_cast<const int8_t*>(blk + 192);
        uint16_t dh = 0;
        std::memcpy(&dh, blk + 208, 2);
        const float d = fp16_to_fp32(dh) * extra_scale;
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
}

inline void dequant_row_any(GgmlType table_type,
                            const uint8_t* src,
                            float* out,
                            int32_t hdim,
                            float table_scale,
                            const float* fp8_lut) {
    if (table_type == GgmlType::Q8_0) {
        dequant_q8_0_row(src, out, hdim, table_scale);
    } else if (table_type == GgmlType::Q4_0) {
        dequant_q4_0_row(src, out, hdim, table_scale);
    } else if (table_type == GgmlType::Q4_K) {
        dequant_q4_k_row(src, out, hdim, table_scale);
    } else if (table_type == GgmlType::Q5_K) {
        dequant_q5_k_row(src, out, hdim, table_scale);
    } else if (table_type == GgmlType::Q6_K) {
        dequant_q6_k_row(src, out, hdim, table_scale);
    } else if (table_type == GgmlType::I8) {
        if (fp8_lut) {
            dequant_fp8_e4m3_row(src, out, hdim, table_scale, fp8_lut);
        } else {
            for (int32_t d = 0; d < hdim; ++d) out[d] = fp8_e4m3fn_to_fp32(src[d]) * table_scale;
        }
    } else if (table_type == GgmlType::IQ4_NL) {
        dequant_iq4_nl_row(src, out, hdim, table_scale);
    } else if (table_type == GgmlType::BF16) {
        const uint16_t* s16 = reinterpret_cast<const uint16_t*>(src);
        for (int32_t d = 0; d < hdim; ++d) out[d] = bf16_to_fp32(s16[d]) * table_scale;
    } else if (table_type == GgmlType::F16) {
        const uint16_t* s16 = reinterpret_cast<const uint16_t*>(src);
        for (int32_t d = 0; d < hdim; ++d) out[d] = fp16_to_fp32(s16[d]) * table_scale;
    } else if (table_type == GgmlType::F32) {
        const float* sf = reinterpret_cast<const float*>(src);
        for (int32_t d = 0; d < hdim; ++d) out[d] = sf[d] * table_scale;
    } else {
        std::memset(out, 0, static_cast<size_t>(hdim) * sizeof(float));
    }
}

inline float dot_f32_row(const float* a, const float* b, int32_t n) {
    float sum = 0.0f;
#if defined(__AVX2__)
    __m256 acc = _mm256_setzero_ps();
    int32_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 va = _mm256_loadu_ps(a + i);
        __m256 vb = _mm256_loadu_ps(b + i);
#if defined(__FMA__) || defined(_MSC_VER)
        acc = _mm256_fmadd_ps(va, vb, acc);
#else
        acc = _mm256_add_ps(acc, _mm256_mul_ps(va, vb));
#endif
    }
    alignas(32) float tmp[8];
    _mm256_store_ps(tmp, acc);
    sum = tmp[0] + tmp[1] + tmp[2] + tmp[3] + tmp[4] + tmp[5] + tmp[6] + tmp[7];
    for (; i < n; ++i) sum += a[i] * b[i];
#else
    for (int32_t i = 0; i < n; ++i) sum += a[i] * b[i];
#endif
    return sum;
}

inline float dot_quant_row(GgmlType t, const uint8_t* w_row, const float* x, int32_t k, std::vector<float>& tmp) {
    if (t == GgmlType::F32) {
        return dot_f32_row(reinterpret_cast<const float*>(w_row), x, k);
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
    dequant_row_any(t, w_row, tmp.data(), k, 1.0f, nullptr);
    return dot_f32_row(tmp.data(), x, k);
}

inline void matvec_direct_ple(const DirectPleTensorDesc& w,
                              const float* x,
                              float* y,
                              int32_t k,
                              int32_t n) {
    const size_t rb = ggml_row_bytes(w.type, static_cast<uint64_t>(k));
    std::vector<float> tmp;
    for (int32_t r = 0; r < n; ++r) {
        const uint8_t* row = w.host_ptr + static_cast<size_t>(r) * rb;
        y[r] = dot_quant_row(w.type, row, x, k, tmp);
    }
}

inline void rms_norm_ple(const float* x, const float* weight, float* dst, int32_t dim, float eps) {
    float ss = dot_f32_row(x, x, dim);
    const float inv = 1.0f / std::sqrt(ss / static_cast<float>(dim) + eps);
    if (weight) {
        for (int32_t i = 0; i < dim; ++i) dst[i] = x[i] * inv * weight[i];
    } else {
        for (int32_t i = 0; i < dim; ++i) dst[i] = x[i] * inv;
    }
}

inline float gelu_tanh_ple(float x) {
    constexpr float kSqrt2OverPi = 0.7978845608028654f;
    return 0.5f * x * (1.0f + std::tanh(kSqrt2OverPi * (x + 0.044715f * x * x * x)));
}

inline bool load_f32_vector_from_tensor(const GgufTensorInfo* ti, std::vector<float>& out, std::string* err) {
    if (!ti) return false;
    if (!ti->host_ptr) {
        if (err) *err = "DirectToken PLE norm/scale tensor '" + ti->name + "' has no host mmap pointer";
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
    if (err) *err = "Unsupported norm/scale tensor type for '" + ti->name + "'";
    return false;
}

inline DirectPleTensorDesc make_direct_desc(const GgufTensorInfo* ti) {
    DirectPleTensorDesc d{};
    if (!ti) return d;
    d.host_ptr  = ti->host_ptr;
    d.type      = ti->type;
    d.ne[0]     = ti->ne[0];
    d.ne[1]     = ti->ne[1];
    d.ne[2]     = ti->ne[2];
    d.ne[3]     = ti->ne[3];
    d.byte_size = ti->byte_size;
    return d;
}

inline uint64_t hash_row_idx(int64_t row) {
    uint64_t x = static_cast<uint64_t>(row);
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27;
    x *= 0x94d049bb133111ebULL;
    x ^= x >> 31;
    return x;
}

inline int64_t steady_now_ns() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
}

#ifdef _WIN32
struct WinTlsEvent {
    HANDLE ev = nullptr;
    WinTlsEvent() : ev(::CreateEventA(nullptr, TRUE, FALSE, nullptr)) {}
    ~WinTlsEvent() {
        if (ev) ::CloseHandle(ev);
    }
};

inline HANDLE get_tls_overlapped_event() {
    thread_local WinTlsEvent tls_ev;
    return tls_ev.ev;
}

bool read_at_win32_overlapped(HANDLE hFile, uint64_t offset, size_t want_bytes, void* dst, size_t* out_read) {
    if (out_read) *out_read = 0;
    if (!hFile || hFile == INVALID_HANDLE_VALUE) return false;
    HANDLE ev = get_tls_overlapped_event();
    if (!ev) return false;

    size_t done = 0;
    uint8_t* p = static_cast<uint8_t*>(dst);
    while (done < want_bytes) {
        const uint64_t cur = offset + done;
        const DWORD chunk = static_cast<DWORD>(std::min<size_t>(want_bytes - done, 16ULL << 20));
        OVERLAPPED ov{};
        ov.Offset     = static_cast<DWORD>(cur & 0xFFFFFFFFULL);
        ov.OffsetHigh = static_cast<DWORD>(cur >> 32);
        ov.hEvent     = ev;
        ::ResetEvent(ev);
        DWORD got = 0;
        BOOL ok = ::ReadFile(hFile, p + done, chunk, &got, &ov);
        if (!ok) {
            const DWORD err = ::GetLastError();
            if (err == ERROR_IO_PENDING) {
                if (!::GetOverlappedResult(hFile, &ov, &got, TRUE)) {
                    if (::GetLastError() == ERROR_HANDLE_EOF) {
                        done += static_cast<size_t>(got);
                        break;
                    }
                    return false;
                }
            } else if (err == ERROR_HANDLE_EOF) {
                break;
            } else {
                return false;
            }
        }
        if (got == 0) break;
        done += static_cast<size_t>(got);
    }
    if (out_read) *out_read = done;
    return done > 0;
}
#else
bool read_at_posix_exact(int fd, uint64_t offset, size_t want_bytes, void* dst, size_t* out_read) {
    if (out_read) *out_read = 0;
    if (fd < 0) return false;
    size_t done = 0;
    uint8_t* p = static_cast<uint8_t*>(dst);
    while (done < want_bytes) {
        const ssize_t r = ::pread(fd, p + done, want_bytes - done, static_cast<off_t>(offset + done));
        if (r < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (r == 0) break;
        done += static_cast<size_t>(r);
    }
    if (out_read) *out_read = done;
    return done > 0;
}
#endif

} // namespace

struct PleEngramEngine::Impl {
    static constexpr size_t kDefaultCacheBytes = 128ULL * 1024ULL * 1024ULL;
    static constexpr size_t kNumStripes        = 1024;
    static constexpr size_t kMaxInlineRowBytes = 1024;
    static constexpr size_t kDirectPageAlign   = 4096ULL;

    struct CacheSet {
        int64_t tags[2] = {-1, -1};
        uint8_t lru     = 0;
    };

    const uint8_t* table_ptr        = nullptr;
    bool           direct_mode      = false;
    bool           use_odirect      = true;
    uint64_t       table_abs_offset = 0;
    size_t         file_size        = 0;
    int            borrowed_fd      = -1;
    int            direct_fd        = -1;
    void*          win_borrowed     = nullptr;
    void*          win_unbuf        = nullptr;
    std::atomic<bool> direct_io_fallback{false};

    GgmlType       table_type  = GgmlType::Q8_0;
    int64_t        total_rows  = 0;
    int32_t        head_dim    = 128;
    size_t         row_bytes   = 128;
    size_t         slot_stride = 128;
    float          table_scale = 1.0f;
    const float*   fp8_lut     = nullptr;

    // 128 MiB 2-way set-associative raw quantized block cache
    size_t                  n_sets = 0;
    std::vector<CacheSet>   sets;
    std::vector<uint8_t>    cache_data;
    std::array<std::atomic_flag, kNumStripes> locks{};

    // Persistent worker pool for parallel offset-sorted NVMe reads
    struct TaskBatch {
        const int64_t*            unique_rows  = nullptr;
        const uint32_t*           miss_ranges  = nullptr; // size n_unique + 1
        const int32_t*            dst_slots    = nullptr; // flat [head_slot] indices (token*16 + head)
        float*                    dst_base     = nullptr;
        size_t                    n_unique     = 0;
        std::atomic<size_t>       next_idx{0};
        std::atomic<size_t>       done_workers{0};
    };

    std::vector<std::thread> workers;
    std::mutex               work_mu;
    std::condition_variable  work_cv;
    std::condition_variable  done_cv;
    bool                     stop_workers = false;
    uint64_t                 work_gen     = 0;
    TaskBatch*               active_task  = nullptr;

    // Async prefill next-chunk prefetch worker (overlaps CPU PLE gather with GPU execution)
    const PleEngramEngine*   prefetch_owner    = nullptr;
    std::thread              prefetch_thread;
    std::mutex               prefetch_mu;
    std::condition_variable  prefetch_cv;
    std::condition_variable  prefetch_done_cv;
    bool                     prefetch_stop     = false;
    bool                     prefetch_busy     = false;
    bool                     prefetch_has_job  = false;
    bool                     prefetch_valid    = false;
    std::vector<int32_t>     prefetch_tokens;
    std::array<int32_t, 2>   prefetch_prev_in  = {-1, -1};
    std::array<int32_t, 2>   prefetch_prev_out = {-1, -1};
    std::vector<float>       prefetch_buf;

    // NVMe KeepWarm background thread (touches 1 page / 10ms for 250ms after PLE activity; mmap mode only)
    std::thread              keepwarm_thread;
    std::mutex               kw_mu;
    std::condition_variable  kw_cv;
    std::atomic<int64_t>     last_access_ns{0};
    std::atomic<bool>        kw_stop{false};
    bool                     kw_enabled = false;
    size_t                   total_bytes = 0;

    Impl() {
        for (auto& f : locks) f.clear(std::memory_order_relaxed);
    }

    ~Impl() {
        shutdown();
    }

    void init_resources(const PleEngramEngine* owner,
                        const uint8_t* ptr,
                        bool is_direct,
                        const std::string& file_path,
                        int fd,
                        void* win_handle,
                        uint64_t abs_off,
                        size_t fsize,
                        GgmlType type,
                        int64_t rows,
                        int32_t hdim,
                        float scale,
                        const float* lut) {
        shutdown();
        prefetch_owner   = owner;
        table_ptr        = ptr;
        direct_mode      = is_direct;
        table_abs_offset = abs_off;
        file_size        = fsize;
        borrowed_fd      = fd;
        win_borrowed     = win_handle;
        direct_io_fallback.store(false, std::memory_order_relaxed);

        table_type  = type;
        total_rows  = rows;
        head_dim    = hdim;
        row_bytes   = ggml_row_bytes(type, hdim);
        slot_stride = (row_bytes + 15u) & ~size_t(15u);
        table_scale = scale;
        fp8_lut     = lut;
        total_bytes = static_cast<size_t>(std::max<int64_t>(0, rows)) * row_bytes;

        if (direct_mode) {
            use_odirect = true;
            if (const char* env = std::getenv("STRIX_ENGRAM_DIRECT_MODE")) {
                if (std::strcmp(env, "pread") == 0 || std::strcmp(env, "buffered") == 0 || std::strcmp(env, "0") == 0) {
                    use_odirect = false;
                }
            }
            if (!file_path.empty()) {
#ifdef _WIN32
                if (use_odirect) {
                    HANDLE h = ::CreateFileA(
                        file_path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr,
                        OPEN_EXISTING,
                        FILE_ATTRIBUTE_NORMAL | FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED | FILE_FLAG_RANDOM_ACCESS,
                        nullptr);
                    if (h != INVALID_HANDLE_VALUE) {
                        win_unbuf = static_cast<void*>(h);
                    } else {
                        direct_io_fallback.store(true, std::memory_order_relaxed);
                    }
                } else {
                    direct_io_fallback.store(true, std::memory_order_relaxed);
                }
#else
                if (use_odirect) {
#ifdef O_DIRECT
                    const int dfd = ::open(file_path.c_str(), O_RDONLY | O_DIRECT);
                    if (dfd >= 0) {
                        direct_fd = dfd;
                    } else {
                        direct_io_fallback.store(true, std::memory_order_relaxed);
                    }
#else
                    direct_io_fallback.store(true, std::memory_order_relaxed);
#endif
                } else {
                    direct_io_fallback.store(true, std::memory_order_relaxed);
                }
#endif
            } else {
                direct_io_fallback.store(true, std::memory_order_relaxed);
            }
        }

        size_t cache_bytes = kDefaultCacheBytes;
        if (const char* env = std::getenv("STRIX_PLE_CACHE_MB")) {
            const long mb = std::strtol(env, nullptr, 10);
            if (mb >= 0) cache_bytes = static_cast<size_t>(mb) * 1024ULL * 1024ULL;
        }
        if (cache_bytes > 0 && row_bytes > 0 && row_bytes <= kMaxInlineRowBytes) {
            const size_t bytes_per_set = sizeof(CacheSet) + 2u * slot_stride;
            n_sets = std::max<size_t>(1, cache_bytes / bytes_per_set);
            sets.assign(n_sets, CacheSet{});
            cache_data.resize(n_sets * 2u * slot_stride);
        } else {
            n_sets = 0;
            sets.clear();
            cache_data.clear();
        }

        const uint32_t hw = std::thread::hardware_concurrency();
        const uint32_t nw = std::clamp<uint32_t>(hw > 0 ? hw : 4u, 2u, 16u);
        stop_workers = false;
        work_gen = 0;
        active_task = nullptr;
        workers.reserve(nw);
        for (uint32_t w = 0; w < nw; ++w) {
            workers.emplace_back([this]() { worker_loop(); });
        }

        prefetch_stop    = false;
        prefetch_busy    = false;
        prefetch_has_job = false;
        prefetch_valid   = false;
        prefetch_thread  = std::thread([this]() { prefetch_loop(); });

        bool want_kw = !direct_mode && (total_bytes >= (256ULL << 20));
        if (const char* env = std::getenv("STRIX_PLE_KEEPWARM")) {
            want_kw = !direct_mode && (std::atoi(env) != 0);
        }
        kw_enabled = want_kw && !direct_mode && (table_ptr != nullptr) && (total_bytes >= 4096);
        if (kw_enabled) {
            kw_stop.store(false, std::memory_order_relaxed);
            last_access_ns.store(0, std::memory_order_relaxed);
            keepwarm_thread = std::thread([this]() { keepwarm_loop(); });
        }
    }

    void shutdown() {
        if (prefetch_thread.joinable()) {
            {
                std::lock_guard<std::mutex> lk(prefetch_mu);
                prefetch_stop    = true;
                prefetch_has_job = false;
                prefetch_cv.notify_all();
            }
            prefetch_thread.join();
        }
        prefetch_valid = false;
        prefetch_busy  = false;
        prefetch_tokens.clear();
        prefetch_buf.clear();

        if (keepwarm_thread.joinable()) {
            kw_stop.store(true, std::memory_order_release);
            {
                std::lock_guard<std::mutex> lk(kw_mu);
                kw_cv.notify_all();
            }
            keepwarm_thread.join();
        }
        if (!workers.empty()) {
            {
                std::lock_guard<std::mutex> lk(work_mu);
                stop_workers = true;
                ++work_gen;
                work_cv.notify_all();
            }
            for (auto& t : workers) {
                if (t.joinable()) t.join();
            }
            workers.clear();
        }
#ifdef _WIN32
        if (win_unbuf && win_unbuf != INVALID_HANDLE_VALUE) {
            ::CloseHandle(static_cast<HANDLE>(win_unbuf));
            win_unbuf = nullptr;
        }
        win_borrowed = nullptr;
#else
        if (direct_fd >= 0) {
            ::close(direct_fd);
            direct_fd = -1;
        }
        borrowed_fd = -1;
#endif
        sets.clear();
        cache_data.clear();
        n_sets = 0;
        direct_mode = false;
        table_ptr = nullptr;
    }

    inline bool read_row_direct(int64_t row,
                                uint8_t* dst_raw,
                                uint64_t* page_cache_off = nullptr,
                                uint8_t* page_cache_buf = nullptr,
                                size_t* page_cache_valid = nullptr) const {
        const uint64_t abs_off = table_abs_offset + static_cast<uint64_t>(row) * row_bytes;
        const uint64_t aligned_off = abs_off & ~(kDirectPageAlign - 1ULL);
        const size_t   in_page_off = static_cast<size_t>(abs_off - aligned_off);
        const size_t   aligned_len = (in_page_off + row_bytes + kDirectPageAlign - 1ULL) & ~(kDirectPageAlign - 1ULL);

        if (page_cache_off && page_cache_buf && page_cache_valid &&
            *page_cache_off == aligned_off && *page_cache_valid >= in_page_off + row_bytes) {
            std::memcpy(dst_raw, page_cache_buf + in_page_off, row_bytes);
            return true;
        }

#ifdef _WIN32
        if (win_unbuf && !direct_io_fallback.load(std::memory_order_acquire) && aligned_len <= 8192) {
            alignas(4096) uint8_t local_buf[8192];
            uint8_t* scratch = page_cache_buf ? page_cache_buf : local_buf;
            size_t got = 0;
            if (read_at_win32_overlapped(static_cast<HANDLE>(win_unbuf), aligned_off, aligned_len, scratch, &got) &&
                got >= in_page_off + row_bytes) {
                std::memcpy(dst_raw, scratch + in_page_off, row_bytes);
                if (page_cache_off && page_cache_buf && page_cache_valid) {
                    *page_cache_off   = aligned_off;
                    *page_cache_valid = got;
                }
                return true;
            }
            const_cast<Impl*>(this)->direct_io_fallback.store(true, std::memory_order_release);
        }
        if (win_borrowed) {
            size_t got = 0;
            if (read_at_win32_overlapped(static_cast<HANDLE>(win_borrowed), abs_off, row_bytes, dst_raw, &got) &&
                got == row_bytes) {
                return true;
            }
        }
#else
        if (direct_fd >= 0 && !direct_io_fallback.load(std::memory_order_acquire) && aligned_len <= 8192) {
            alignas(4096) uint8_t local_buf[8192];
            uint8_t* scratch = page_cache_buf ? page_cache_buf : local_buf;
            size_t got = 0;
            if (read_at_posix_exact(direct_fd, aligned_off, aligned_len, scratch, &got) &&
                got >= in_page_off + row_bytes) {
                std::memcpy(dst_raw, scratch + in_page_off, row_bytes);
                if (page_cache_off && page_cache_buf && page_cache_valid) {
                    *page_cache_off   = aligned_off;
                    *page_cache_valid = got;
                }
                return true;
            }
            const_cast<Impl*>(this)->direct_io_fallback.store(true, std::memory_order_release);
        }
        if (borrowed_fd >= 0) {
            size_t got = 0;
            if (read_at_posix_exact(borrowed_fd, abs_off, row_bytes, dst_raw, &got) && got == row_bytes) {
#if defined(POSIX_FADV_DONTNEED)
                (void)::posix_fadvise(borrowed_fd,
                                      static_cast<off_t>(aligned_off),
                                      static_cast<off_t>(aligned_len),
                                      POSIX_FADV_DONTNEED);
#else
                (void)aligned_off;
                (void)aligned_len;
#endif
                return true;
            }
        }
#endif
        std::memset(dst_raw, 0, row_bytes);
        return false;
    }

    inline void lock_stripe(size_t s) {
        auto& f = locks[s & (kNumStripes - 1u)];
        while (f.test_and_set(std::memory_order_acquire)) {
            std::this_thread::yield();
        }
    }

    inline void unlock_stripe(size_t s) {
        locks[s & (kNumStripes - 1u)].clear(std::memory_order_release);
    }

    bool lookup_cache(int64_t row, uint8_t* out_raw) {
        if (n_sets == 0) return false;
        const size_t set_idx = static_cast<size_t>(hash_row_idx(row) % n_sets);
        lock_stripe(set_idx);
        CacheSet& st = sets[set_idx];
        int way = -1;
        if (st.tags[0] == row) way = 0;
        else if (st.tags[1] == row) way = 1;
        if (way >= 0) {
            const uint8_t* src = cache_data.data() + (set_idx * 2u + static_cast<size_t>(way)) * slot_stride;
            std::memcpy(out_raw, src, row_bytes);
            st.lru = static_cast<uint8_t>(way ^ 1);
            unlock_stripe(set_idx);
            return true;
        }
        unlock_stripe(set_idx);
        return false;
    }

    void insert_cache(int64_t row, const uint8_t* src_raw) {
        if (n_sets == 0) return;
        const size_t set_idx = static_cast<size_t>(hash_row_idx(row) % n_sets);
        lock_stripe(set_idx);
        CacheSet& st = sets[set_idx];
        int way = -1;
        if (st.tags[0] == row) way = 0;
        else if (st.tags[1] == row) way = 1;
        if (way < 0) {
            way = st.lru & 1;
            st.tags[way] = row;
            uint8_t* dst = cache_data.data() + (set_idx * 2u + static_cast<size_t>(way)) * slot_stride;
            std::memcpy(dst, src_raw, row_bytes);
        }
        st.lru = static_cast<uint8_t>(way ^ 1);
        unlock_stripe(set_idx);
    }

    void touch_keepwarm() {
        if (!kw_enabled) return;
        const int64_t prev = last_access_ns.load(std::memory_order_relaxed);
        const int64_t now  = steady_now_ns();
        last_access_ns.store(now, std::memory_order_release);
        if (prev == 0 || (now - prev) > 200'000'000LL) {
            std::lock_guard<std::mutex> lk(kw_mu);
            kw_cv.notify_one();
        }
    }

    void process_batch_slice(TaskBatch& tb) {
        constexpr size_t kChunk = 8;
        alignas(4096) uint8_t page_buf[8192];
        uint64_t page_off   = ~0ULL;
        size_t   page_valid = 0;
        uint8_t  raw_row[kMaxInlineRowBytes];

        while (true) {
            const size_t start = tb.next_idx.fetch_add(kChunk, std::memory_order_relaxed);
            if (start >= tb.n_unique) break;
            const size_t end = std::min(start + kChunk, tb.n_unique);
            for (size_t u = start; u < end; ++u) {
                const int64_t row = tb.unique_rows[u];
                const uint8_t* src = nullptr;
                if (direct_mode) {
                    read_row_direct(row, raw_row, &page_off, page_buf, &page_valid);
                    src = raw_row;
                } else {
                    src = table_ptr + static_cast<size_t>(row) * row_bytes;
                }
                insert_cache(row, src);
                const uint32_t r0 = tb.miss_ranges[u];
                const uint32_t r1 = tb.miss_ranges[u + 1];
                for (uint32_t m = r0; m < r1; ++m) {
                    float* out = tb.dst_base + static_cast<size_t>(tb.dst_slots[m]) * head_dim;
                    dequant_row_any(table_type, src, out, head_dim, table_scale, fp8_lut);
                }
            }
        }
    }

    void run_parallel_misses(const int64_t* unique_rows,
                             const uint32_t* miss_ranges,
                             const int32_t* dst_slots,
                             float* dst_base,
                             size_t n_unique) {
        if (n_unique == 0) return;
        const size_t min_par = direct_mode ? 2u : 6u;
        if (n_unique < min_par || workers.empty()) {
            alignas(4096) uint8_t page_buf[8192];
            uint64_t page_off   = ~0ULL;
            size_t   page_valid = 0;
            uint8_t  raw_row[kMaxInlineRowBytes];
            for (size_t u = 0; u < n_unique; ++u) {
                const int64_t row = unique_rows[u];
                const uint8_t* src = nullptr;
                if (direct_mode) {
                    read_row_direct(row, raw_row, &page_off, page_buf, &page_valid);
                    src = raw_row;
                } else {
                    src = table_ptr + static_cast<size_t>(row) * row_bytes;
                }
                insert_cache(row, src);
                for (uint32_t m = miss_ranges[u]; m < miss_ranges[u + 1]; ++m) {
                    float* out = dst_base + static_cast<size_t>(dst_slots[m]) * head_dim;
                    dequant_row_any(table_type, src, out, head_dim, table_scale, fp8_lut);
                }
            }
            return;
        }

        TaskBatch tb;
        tb.unique_rows = unique_rows;
        tb.miss_ranges = miss_ranges;
        tb.dst_slots   = dst_slots;
        tb.dst_base    = dst_base;
        tb.n_unique    = n_unique;
        {
            std::lock_guard<std::mutex> lk(work_mu);
            active_task = &tb;
            ++work_gen;
            work_cv.notify_all();
        }
        process_batch_slice(tb);
        {
            std::unique_lock<std::mutex> lk(work_mu);
            done_cv.wait(lk, [&]() { return tb.done_workers.load(std::memory_order_acquire) >= workers.size(); });
            active_task = nullptr;
        }
    }

    void prefetch_loop() {
        while (true) {
            std::vector<int32_t>   toks;
            std::array<int32_t, 2> pin{};
            {
                std::unique_lock<std::mutex> lk(prefetch_mu);
                prefetch_cv.wait(lk, [&]() { return prefetch_stop || prefetch_has_job; });
                if (prefetch_stop) return;
                prefetch_has_job = false;
                toks             = prefetch_tokens;
                pin              = prefetch_prev_in;
            }
            std::array<int32_t, 2> pout = pin;
            if (prefetch_owner && !toks.empty()) {
                prefetch_owner->gather_batch_with_prev(
                    toks.data(), static_cast<int32_t>(toks.size()),
                    pin, prefetch_buf.data(), &pout);
            }
            {
                std::lock_guard<std::mutex> lk(prefetch_mu);
                prefetch_prev_out = pout;
                prefetch_valid    = !toks.empty();
                prefetch_busy     = false;
                prefetch_done_cv.notify_all();
            }
        }
    }

    void worker_loop() {
        uint64_t seen_gen = 0;
        while (true) {
            TaskBatch* tb = nullptr;
            {
                std::unique_lock<std::mutex> lk(work_mu);
                work_cv.wait(lk, [&]() { return work_gen != seen_gen; });
                seen_gen = work_gen;
                if (stop_workers) return;
                tb = active_task;
            }
            if (tb) {
                process_batch_slice(*tb);
                if (tb->done_workers.fetch_add(1, std::memory_order_acq_rel) + 1 >= workers.size()) {
                    std::lock_guard<std::mutex> lk(work_mu);
                    done_cv.notify_one();
                }
            }
        }
    }

    void keepwarm_loop() {
        if (direct_mode || !table_ptr) return;
        size_t cursor_page = 0;
        const size_t total_pages = total_bytes / 4096ULL;
        while (!kw_stop.load(std::memory_order_acquire)) {
            const int64_t last = last_access_ns.load(std::memory_order_acquire);
            const int64_t now  = steady_now_ns();
            if (last == 0 || (now - last) > 250'000'000LL) {
                std::unique_lock<std::mutex> lk(kw_mu);
                kw_cv.wait(lk, [&]() {
                    if (kw_stop.load(std::memory_order_acquire)) return true;
                    const int64_t l = last_access_ns.load(std::memory_order_acquire);
                    return l != 0 && (steady_now_ns() - l) <= 250'000'000LL;
                });
                continue;
            }
            if (total_pages > 0 && table_ptr && !direct_mode) {
                const size_t off = (cursor_page % total_pages) * 4096ULL;
                const volatile uint8_t b = table_ptr[off];
                (void)b;
                cursor_page += 1009ULL;
            }
            std::unique_lock<std::mutex> lk(kw_mu);
            kw_cv.wait_for(lk, std::chrono::milliseconds(10), [&]() {
                return kw_stop.load(std::memory_order_acquire);
            });
        }
    }
};

PleEngramEngine::~PleEngramEngine() {
    destroy();
}

void PleEngramEngine::destroy() {
    if (impl_) {
        delete impl_;
        impl_ = nullptr;
    }
    mode_                 = PleMode::NgramHash;
    table_ptr_            = nullptr;
    direct_enabled_       = false;
    total_rows_           = 0;
    direct_token_enabled_ = false;
    direct_cfg_           = {};
    direct_model_proj_    = {};
    direct_proj_norm_.clear();
    direct_tok_embd_      = {};
    direct_tok_embd_scale_ = 1.0f;
    direct_layers_.clear();
}

void ple_compute_ngram_rows(const PleConfig& cfg,
                            int32_t token,
                            const int32_t* prev_oldest_first,
                            int32_t n_prev,
                            int64_t* out_rows_16) {
    // Matches llama.cpp/src/models/qwen4exp.cpp:1344-1369 bit-for-bit:
    // - ctx[0] = current token (even if token == eos_token_id, it does NOT cut its own predecessors!)
    // - for s = 1..ngram_size-1: look back s positions; missing (<0) or == eos triggers cut,
    //   setting ctx[s..ngram_size-1] = eos_token_id.
    int64_t ctx[8]{};
    const int32_t n_gram = cfg.ngram_size;
    const int64_t eos    = static_cast<int64_t>(cfg.eos_token_id);

    ctx[0] = static_cast<int64_t>(token);
    bool cut = false;
    for (int32_t s = 1; s < n_gram; ++s) {
        const int32_t idx = n_prev - s;
        const int32_t t   = (!cut && prev_oldest_first && idx >= 0) ? prev_oldest_first[idx] : -1;
        if (t < 0 || t == cfg.eos_token_id) {
            cut = true;
        }
        ctx[s] = cut ? eos : static_cast<int64_t>(t);
    }

    for (int32_t n = 2; n <= n_gram; ++n) {
        uint64_t mixed = static_cast<uint64_t>(ctx[0]) * cfg.multipliers[0];
        for (int32_t j = 1; j < n; ++j) {
            mixed ^= static_cast<uint64_t>(ctx[j]) * cfg.multipliers[j];
        }
        const int32_t base = (n - 2) * cfg.heads_per_ngram;
        for (int32_t g = 0; g < cfg.heads_per_ngram; ++g) {
            const int32_t h = base + g;
            out_rows_16[h] = static_cast<int64_t>(
                (mixed % cfg.head_vocab_sizes[h]) + cfg.head_offsets[h]);
        }
    }
}

bool PleEngramEngine::init(const GgufArchive& archive, const PleConfig& cfg, std::string* err) {
    destroy();
    mode_ = PleMode::NgramHash;
    cfg_ = cfg;
    prev_ = {-1, -1};
    table_ptr_ = nullptr;
    direct_enabled_ = false;
    table_scale_ = 1.0f;

    const GgufTensorInfo* ti = archive.find_tensor("per_layer_token_embd.weight");
    if (!ti) {
        // Optional: engine still functions cleanly if engram shard wasn't supplied
        return true;
    }

    if (cfg_.head_dim <= 0 || static_cast<uint64_t>(cfg_.head_dim) != ti->ne[0]) {
        if (err) {
            *err = "PLE table head_dim mismatch: tensor ne[0]=" + std::to_string(ti->ne[0]) +
                   " vs config=" + std::to_string(cfg_.head_dim);
        }
        return false;
    }

    const bool supported_type =
        (ti->type == GgmlType::Q8_0) ||
        (ti->type == GgmlType::I8) ||
        (ti->type == GgmlType::IQ4_NL) ||
        (ti->type == GgmlType::BF16) ||
        (ti->type == GgmlType::F16) ||
        (ti->type == GgmlType::F32);
    if (!supported_type) {
        if (err) {
            *err = std::string("Unsupported PLE table type: ") + ggml_type_name(ti->type) +
                   " (id=" + std::to_string(static_cast<uint32_t>(ti->type)) +
                   "); supported: Q8_0, I8(FP8), IQ4_NL, BF16, F16, F32";
        }
        return false;
    }

    if ((ti->type == GgmlType::Q8_0 || ti->type == GgmlType::IQ4_NL) && (cfg_.head_dim % 32) != 0) {
        if (err) {
            *err = std::string("PLE table type ") + ggml_type_name(ti->type) +
                   " requires head_dim divisible by 32 (got " + std::to_string(cfg_.head_dim) + ")";
        }
        return false;
    }

    const auto& files = archive.files();
    if (ti->file_idx < 0 || static_cast<size_t>(ti->file_idx) >= files.size()) {
        if (err) *err = "PLE table file_idx out of range";
        return false;
    }
    const GgufMappedFile& mf = files[ti->file_idx];

    table_ptr_      = ti->host_ptr;
    direct_enabled_ = (table_ptr_ == nullptr);
    table_type_     = ti->type;
    total_rows_     = static_cast<int64_t>(ti->ne[1]);
    const uint64_t table_abs_offset = mf.data_offset + ti->offset;
    const size_t rb = ggml_row_bytes(table_type_, cfg_.head_dim);
    if (rb == 0 || (direct_enabled_ && rb > Impl::kMaxInlineRowBytes)) {
        if (err) {
            *err = "PLE unsupported row_bytes=" + std::to_string(rb) +
                   (direct_enabled_ ? " in direct mode" : "");
        }
        table_ptr_      = nullptr;
        direct_enabled_ = false;
        total_rows_     = 0;
        return false;
    }

    if (direct_enabled_) {
#ifdef _WIN32
        if (mf.path.empty() && !mf.win_handle) {
            if (err) *err = "PLE direct mode missing Win32 file handle/path";
            direct_enabled_ = false;
            return false;
        }
#else
        if (mf.path.empty() && mf.fd < 0) {
            if (err) *err = "PLE direct mode missing POSIX file descriptor/path";
            direct_enabled_ = false;
            return false;
        }
#endif
    }

    bool has_scale_tensor = false;
    if (const GgufTensorInfo* sc = archive.find_tensor("per_layer_token_embd.scale")) {
        uint8_t raw_scale[16]{};
        const uint8_t* scale_ptr = sc->host_ptr;
        if (!scale_ptr && sc->byte_size > 0 && sc->byte_size <= sizeof(raw_scale) &&
            sc->file_idx >= 0 && static_cast<size_t>(sc->file_idx) < files.size()) {
            const GgufMappedFile& smf = files[sc->file_idx];
            const uint64_t sc_off = smf.data_offset + sc->offset;
            size_t got = 0;
#ifdef _WIN32
            if (read_at_win32_overlapped(static_cast<HANDLE>(smf.win_handle), sc_off, sc->byte_size, raw_scale, &got) &&
                got == sc->byte_size) {
                scale_ptr = raw_scale;
            }
#else
            if (read_at_posix_exact(smf.fd, sc_off, sc->byte_size, raw_scale, &got) &&
                got == sc->byte_size) {
                scale_ptr = raw_scale;
                const uint64_t page_off = sc_off & ~4095ULL;
                const uint64_t page_len = ((sc_off + sc->byte_size + 4095ULL) & ~4095ULL) - page_off;
#if defined(POSIX_FADV_DONTNEED)
                (void)::posix_fadvise(smf.fd, static_cast<off_t>(page_off), static_cast<off_t>(page_len), POSIX_FADV_DONTNEED);
#else
                (void)page_off;
                (void)page_len;
#endif
            }
#endif
        }
        if (scale_ptr) {
            if (sc->type == GgmlType::F32) {
                std::memcpy(&table_scale_, scale_ptr, sizeof(float));
                has_scale_tensor = true;
            } else if (sc->type == GgmlType::BF16) {
                uint16_t raw = 0;
                std::memcpy(&raw, scale_ptr, sizeof(uint16_t));
                table_scale_ = bf16_to_fp32(raw);
                has_scale_tensor = true;
            } else if (sc->type == GgmlType::F16) {
                uint16_t raw = 0;
                std::memcpy(&raw, scale_ptr, sizeof(uint16_t));
                table_scale_ = fp16_to_fp32(raw);
                has_scale_tensor = true;
            }
        }
    }

    // FP8 E4M3FN PLE table (stored as 1-byte GgmlType::I8, 128 B/row):
    // Default to Qwen4's official fixed BF16 scalar (8.72802734375e-3) when no scale tensor overrides it.
    if (table_type_ == GgmlType::I8) {
        if (!has_scale_tensor) {
            table_scale_ = archive.has_kv("strix.ple_fp8_scale")
                               ? archive.get_f32("strix.ple_fp8_scale", kQwen4PleFp8Scale)
                               : kQwen4PleFp8Scale;
        }
        for (int b = 0; b < 256; ++b) {
            fp8_lut_[static_cast<size_t>(b)] = fp8_e4m3fn_to_fp32(static_cast<uint8_t>(b)) * table_scale_;
        }
    }

    impl_ = new Impl();
    impl_->init_resources(this,
                          table_ptr_,
                          direct_enabled_,
                          mf.path,
                          mf.fd,
                          mf.win_handle,
                          table_abs_offset,
                          mf.file_size,
                          table_type_,
                          total_rows_,
                          cfg_.head_dim,
                          table_scale_,
                          fp8_lut_.data());
    return true;
}

void PleEngramEngine::reset() {
    wait_prefetch_batch();
    if (impl_) {
        std::lock_guard<std::mutex> lk(impl_->prefetch_mu);
        impl_->prefetch_valid = false;
    }
    prev_ = {-1, -1};
}

void PleEngramEngine::hash_token(int32_t token, int64_t out_rows[16]) const {
    ple_compute_ngram_rows(cfg_, token, prev_.data(), 2, out_rows);
}

void PleEngramEngine::hash_token_with_prev(int32_t token, const int32_t prev[2], int64_t out_rows[16]) const {
    ple_compute_ngram_rows(cfg_, token, prev, 2, out_rows);
}

void PleEngramEngine::push_token(int32_t token) {
    prev_[0] = prev_[1];
    prev_[1] = token;
}

void PleEngramEngine::prefetch_rows(const int64_t rows[16]) const {
    if (!table_ptr_ || direct_enabled_) return;
    const size_t row_bytes = ggml_row_bytes(table_type_, cfg_.head_dim);
    const int32_t n_heads  = cfg_.total_heads();
    constexpr uintptr_t kPageMask = ~static_cast<uintptr_t>(4095);
    uint8_t scratch_raw[Impl::kMaxInlineRowBytes];
#ifdef _WIN32
    WIN32_MEMORY_RANGE_ENTRY entries[16];
    ULONG n_entries = 0;
    for (int32_t h = 0; h < n_heads && n_entries < 16; ++h) {
        if (rows[h] < 0 || rows[h] >= total_rows_) continue;
        if (impl_ && impl_->n_sets > 0 && impl_->lookup_cache(rows[h], scratch_raw)) continue;
        uintptr_t addr = reinterpret_cast<uintptr_t>(table_ptr_ + static_cast<size_t>(rows[h]) * row_bytes);
        uintptr_t page = addr & kPageMask;
        size_t len = (addr - page) + row_bytes;
        entries[n_entries].VirtualAddress = reinterpret_cast<PVOID>(page);
        entries[n_entries].NumberOfBytes  = len;
        ++n_entries;
    }
    if (n_entries > 0) {
        ::PrefetchVirtualMemory(::GetCurrentProcess(), n_entries, entries, 0);
    }
#else
    for (int32_t h = 0; h < n_heads; ++h) {
        if (rows[h] < 0 || rows[h] >= total_rows_) continue;
        if (impl_ && impl_->n_sets > 0 && impl_->lookup_cache(rows[h], scratch_raw)) continue;
        uintptr_t addr = reinterpret_cast<uintptr_t>(table_ptr_ + static_cast<size_t>(rows[h]) * row_bytes);
        uintptr_t page = addr & kPageMask;
        size_t len = (addr - page) + row_bytes;
        madvise(reinterpret_cast<void*>(page), len, MADV_WILLNEED);
    }
#endif
}

void PleEngramEngine::gather_to_host(const int64_t rows[16], float* dst_2048, bool parallel_cold) const {
    const int32_t emb_dim = cfg_.emb_dim();
    if (!is_enabled()) {
        std::memset(dst_2048, 0, static_cast<size_t>(emb_dim) * sizeof(float));
        return;
    }

    if (impl_) impl_->touch_keepwarm();

    const int32_t n_heads  = std::min<int32_t>(cfg_.total_heads(), 16);
    const int32_t hdim     = cfg_.head_dim;
    const size_t row_bytes = ggml_row_bytes(table_type_, hdim);
    uint8_t cached_raw[Impl::kMaxInlineRowBytes];

    struct Miss {
        int64_t row;
        int32_t slot;
    };
    std::array<Miss, 16> misses{};
    int32_t n_miss = 0;

    for (int32_t h = 0; h < n_heads; ++h) {
        float* out = dst_2048 + static_cast<size_t>(h) * hdim;
        if (rows[h] < 0 || rows[h] >= total_rows_) {
            std::memset(out, 0, static_cast<size_t>(hdim) * sizeof(float));
            continue;
        }
        if (impl_ && impl_->lookup_cache(rows[h], cached_raw)) {
            dequant_row_any(table_type_, cached_raw, out, hdim, table_scale_, fp8_lut_.data());
        } else {
            misses[n_miss++] = Miss{rows[h], h};
        }
    }
    if (n_miss == 0) return;

    std::sort(misses.begin(), misses.begin() + n_miss,
              [](const Miss& a, const Miss& b) { return a.row < b.row; });

    int64_t  u_rows[16];
    uint32_t u_ranges[17];
    int32_t  u_slots[16];
    size_t n_unique = 0;
    u_ranges[0] = 0;
    for (int32_t i = 0; i < n_miss; ++i) {
        u_slots[i] = misses[i].slot;
        if (i == 0 || misses[i].row != misses[i - 1].row) {
            u_rows[n_unique] = misses[i].row;
            u_ranges[n_unique] = static_cast<uint32_t>(i);
            ++n_unique;
        }
    }
    u_ranges[n_unique] = static_cast<uint32_t>(n_miss);

    if (impl_ && (parallel_cold || n_unique >= static_cast<size_t>(direct_enabled_ ? 2 : 8))) {
        impl_->run_parallel_misses(u_rows, u_ranges, u_slots, dst_2048, n_unique);
        return;
    }

    uint8_t raw_tmp[Impl::kMaxInlineRowBytes];
    for (size_t u = 0; u < n_unique; ++u) {
        const int64_t row = u_rows[u];
        const uint8_t* src = nullptr;
        if (direct_enabled_) {
            if (impl_) impl_->read_row_direct(row, raw_tmp);
            else std::memset(raw_tmp, 0, row_bytes);
            src = raw_tmp;
        } else {
            src = table_ptr_ + static_cast<size_t>(row) * row_bytes;
        }
        if (impl_) impl_->insert_cache(row, src);
        for (uint32_t m = u_ranges[u]; m < u_ranges[u + 1]; ++m) {
            float* out = dst_2048 + static_cast<size_t>(u_slots[m]) * hdim;
            dequant_row_any(table_type_, src, out, hdim, table_scale_, fp8_lut_.data());
        }
    }
}

void PleEngramEngine::gather_batch(const int32_t* tokens, int32_t n_tokens, float* dst_batch, bool advance_state) {
    gather_batch_with_prev(tokens, n_tokens, prev_, dst_batch, advance_state ? &prev_ : nullptr);
}

void PleEngramEngine::gather_batch_with_prev(const int32_t* tokens,
                                             int32_t n_tokens,
                                             const std::array<int32_t, 2>& prev_in,
                                             float* dst_batch,
                                             std::array<int32_t, 2>* out_prev) const {
    if (n_tokens <= 0) {
        if (out_prev) *out_prev = prev_in;
        return;
    }
    const int32_t emb_dim = cfg_.emb_dim();
    const int32_t n_heads = cfg_.total_heads();
    const int32_t hdim    = cfg_.head_dim;

    if (!is_enabled()) {
        std::memset(dst_batch, 0, static_cast<size_t>(n_tokens) * emb_dim * sizeof(float));
        if (out_prev) {
            std::array<int32_t, 2> cur = prev_in;
            for (int32_t t = 0; t < n_tokens; ++t) {
                cur[0] = cur[1];
                cur[1] = tokens[t];
            }
            *out_prev = cur;
        }
        return;
    }

    if (impl_) impl_->touch_keepwarm();

    std::array<int32_t, 2> cur_prev = prev_in;
    struct Miss {
        int64_t row;
        int32_t slot;
    };
    std::vector<Miss> misses;
    misses.reserve(static_cast<size_t>(n_tokens) * static_cast<size_t>(n_heads));
    uint8_t cached_raw[Impl::kMaxInlineRowBytes];

    for (int32_t t = 0; t < n_tokens; ++t) {
        int64_t r[16];
        ple_compute_ngram_rows(cfg_, tokens[t], cur_prev.data(), 2, r);
        for (int32_t h = 0; h < n_heads; ++h) {
            const int32_t slot = t * n_heads + h;
            float* out = dst_batch + static_cast<size_t>(slot) * hdim;
            if (r[h] < 0 || r[h] >= total_rows_) {
                std::memset(out, 0, static_cast<size_t>(hdim) * sizeof(float));
            } else if (impl_ && impl_->lookup_cache(r[h], cached_raw)) {
                dequant_row_any(table_type_, cached_raw, out, hdim, table_scale_, fp8_lut_.data());
            } else {
                misses.push_back(Miss{r[h], slot});
            }
        }
        cur_prev[0] = cur_prev[1];
        cur_prev[1] = tokens[t];
    }

    if (!misses.empty()) {
        // Cross-token dedup + file-offset sort
        std::sort(misses.begin(), misses.end(),
                  [](const Miss& a, const Miss& b) { return a.row < b.row; });

        std::vector<int64_t>  unique_rows;
        std::vector<uint32_t> miss_ranges;
        std::vector<int32_t>  dst_slots(misses.size());
        unique_rows.reserve(misses.size());
        miss_ranges.reserve(misses.size() + 1);

        for (size_t i = 0; i < misses.size(); ++i) {
            dst_slots[i] = misses[i].slot;
            if (i == 0 || misses[i].row != misses[i - 1].row) {
                unique_rows.push_back(misses[i].row);
                miss_ranges.push_back(static_cast<uint32_t>(i));
            }
        }
        miss_ranges.push_back(static_cast<uint32_t>(misses.size()));

        const size_t row_bytes = ggml_row_bytes(table_type_, hdim);
        if (!direct_enabled_ && table_ptr_) {
            // Batched page-ahead on sorted unique missing offsets (mmap mode only)
            constexpr uintptr_t kPageMask = ~static_cast<uintptr_t>(4095);
#ifdef _WIN32
            std::vector<WIN32_MEMORY_RANGE_ENTRY> win_entries;
            win_entries.reserve(std::min<size_t>(unique_rows.size(), 4096));
            uintptr_t prev_page = ~uintptr_t(0);
            for (int64_t row : unique_rows) {
                const uintptr_t addr = reinterpret_cast<uintptr_t>(table_ptr_ + static_cast<size_t>(row) * row_bytes);
                const uintptr_t page = addr & kPageMask;
                if (page != prev_page) {
                    win_entries.push_back(WIN32_MEMORY_RANGE_ENTRY{reinterpret_cast<PVOID>(page), (addr - page) + row_bytes});
                    prev_page = page;
                }
            }
            if (!win_entries.empty()) {
                ::PrefetchVirtualMemory(::GetCurrentProcess(),
                                        static_cast<ULONG>(win_entries.size()),
                                        win_entries.data(), 0);
            }
#else
            uintptr_t prev_page = ~uintptr_t(0);
            for (int64_t row : unique_rows) {
                const uintptr_t addr = reinterpret_cast<uintptr_t>(table_ptr_ + static_cast<size_t>(row) * row_bytes);
                const uintptr_t page = addr & kPageMask;
                if (page != prev_page) {
                    madvise(reinterpret_cast<void*>(page), (addr - page) + row_bytes, MADV_WILLNEED);
                    prev_page = page;
                }
            }
#endif
        }

        if (impl_) {
            impl_->run_parallel_misses(unique_rows.data(), miss_ranges.data(),
                                       dst_slots.data(), dst_batch, unique_rows.size());
        } else if (table_ptr_) {
            for (size_t u = 0; u < unique_rows.size(); ++u) {
                const uint8_t* src = table_ptr_ + static_cast<size_t>(unique_rows[u]) * row_bytes;
                for (uint32_t m = miss_ranges[u]; m < miss_ranges[u + 1]; ++m) {
                    dequant_row_any(table_type_, src,
                                    dst_batch + static_cast<size_t>(dst_slots[m]) * hdim,
                                    hdim, table_scale_, fp8_lut_.data());
                }
            }
        }
    }

    if (out_prev) {
        *out_prev = cur_prev;
    }
}

void PleEngramEngine::begin_prefetch_batch(const int32_t* tokens,
                                           int32_t n_tokens,
                                           const std::array<int32_t, 2>& prev_in) {
    if (!impl_ || !is_enabled() || !tokens || n_tokens <= 0) return;
    wait_prefetch_batch();

    std::lock_guard<std::mutex> lk(impl_->prefetch_mu);
    if (impl_->prefetch_stop) return;
    impl_->prefetch_tokens.assign(tokens, tokens + n_tokens);
    const size_t need_floats = static_cast<size_t>(n_tokens) * static_cast<size_t>(cfg_.emb_dim());
    if (impl_->prefetch_buf.size() < need_floats) {
        impl_->prefetch_buf.resize(need_floats);
    }
    impl_->prefetch_prev_in = prev_in;
    impl_->prefetch_valid   = false;
    impl_->prefetch_busy    = true;
    impl_->prefetch_has_job = true;
    impl_->prefetch_cv.notify_one();
}

void PleEngramEngine::wait_prefetch_batch() {
    if (!impl_) return;
    std::unique_lock<std::mutex> lk(impl_->prefetch_mu);
    impl_->prefetch_done_cv.wait(lk, [&]() {
        return !impl_->prefetch_busy && !impl_->prefetch_has_job;
    });
}

bool PleEngramEngine::try_consume_prefetch_batch(const int32_t* tokens,
                                                 int32_t chunk,
                                                 float* dst_batch,
                                                 bool advance_state) {
    if (!impl_ || !tokens || chunk <= 0 || !dst_batch) return false;
    wait_prefetch_batch();

    std::array<int32_t, 2> next_prev{};
    bool full_match = false;
    {
        std::lock_guard<std::mutex> lk(impl_->prefetch_mu);
        if (!impl_->prefetch_valid ||
            impl_->prefetch_prev_in != prev_ ||
            chunk > static_cast<int32_t>(impl_->prefetch_tokens.size()) ||
            std::memcmp(impl_->prefetch_tokens.data(), tokens, static_cast<size_t>(chunk) * sizeof(int32_t)) != 0) {
            impl_->prefetch_valid = false;
            return false;
        }
        const size_t copy_floats = static_cast<size_t>(chunk) * static_cast<size_t>(cfg_.emb_dim());
        std::memcpy(dst_batch, impl_->prefetch_buf.data(), copy_floats * sizeof(float));
        full_match = (chunk == static_cast<int32_t>(impl_->prefetch_tokens.size()));
        next_prev  = impl_->prefetch_prev_out;
        impl_->prefetch_valid = false;
    }

    if (advance_state) {
        if (full_match) {
            prev_ = next_prev;
        } else {
            for (int32_t b = 0; b < chunk; ++b) {
                push_token(tokens[b]);
            }
        }
    }
    return true;
}

void PleEngramEngine::gather_tree(const int32_t* tokens, const int32_t* parent_idx, int32_t n_nodes, float* dst_batch) const {
    if (n_nodes <= 0) return;
    const int32_t emb_dim = cfg_.emb_dim();
    const int32_t n_heads = cfg_.total_heads();
    const int32_t hdim    = cfg_.head_dim;

    if (!is_enabled()) {
        std::memset(dst_batch, 0, static_cast<size_t>(n_nodes) * emb_dim * sizeof(float));
        return;
    }
    if (impl_) impl_->touch_keepwarm();

    struct Miss {
        int64_t row;
        int32_t slot;
    };
    std::vector<Miss> misses;
    misses.reserve(static_cast<size_t>(n_nodes) * static_cast<size_t>(n_heads));
    uint8_t cached_raw[Impl::kMaxInlineRowBytes];

    for (int32_t i = 0; i < n_nodes; ++i) {
        int32_t p[2] = {prev_[0], prev_[1]};
        const int32_t par = parent_idx[i];
        if (par >= 0) {
            const int32_t gpar = parent_idx[par];
            if (gpar >= 0) {
                p[0] = tokens[gpar];
                p[1] = tokens[par];
            } else {
                p[0] = prev_[1];
                p[1] = tokens[par];
            }
        }
        int64_t r[16];
        ple_compute_ngram_rows(cfg_, tokens[i], p, 2, r);
        for (int32_t h = 0; h < n_heads; ++h) {
            const int32_t slot = i * n_heads + h;
            float* out = dst_batch + static_cast<size_t>(slot) * hdim;
            if (r[h] < 0 || r[h] >= total_rows_) {
                std::memset(out, 0, static_cast<size_t>(hdim) * sizeof(float));
            } else if (impl_ && impl_->lookup_cache(r[h], cached_raw)) {
                dequant_row_any(table_type_, cached_raw, out, hdim, table_scale_, fp8_lut_.data());
            } else {
                misses.push_back(Miss{r[h], slot});
            }
        }
    }

    if (misses.empty()) return;
    std::sort(misses.begin(), misses.end(),
              [](const Miss& a, const Miss& b) { return a.row < b.row; });

    std::vector<int64_t>  unique_rows;
    std::vector<uint32_t> miss_ranges;
    std::vector<int32_t>  dst_slots(misses.size());
    unique_rows.reserve(misses.size());
    miss_ranges.reserve(misses.size() + 1);
    for (size_t i = 0; i < misses.size(); ++i) {
        dst_slots[i] = misses[i].slot;
        if (i == 0 || misses[i].row != misses[i - 1].row) {
            unique_rows.push_back(misses[i].row);
            miss_ranges.push_back(static_cast<uint32_t>(i));
        }
    }
    miss_ranges.push_back(static_cast<uint32_t>(misses.size()));

    if (impl_) {
        impl_->run_parallel_misses(unique_rows.data(), miss_ranges.data(),
                                   dst_slots.data(), dst_batch, unique_rows.size());
    } else {
        const size_t row_bytes = ggml_row_bytes(table_type_, hdim);
        for (size_t u = 0; u < unique_rows.size(); ++u) {
            const uint8_t* src = table_ptr_ + static_cast<size_t>(unique_rows[u]) * row_bytes;
            for (uint32_t m = miss_ranges[u]; m < miss_ranges[u + 1]; ++m) {
                dequant_row_any(table_type_, src,
                                dst_batch + static_cast<size_t>(dst_slots[m]) * hdim,
                                hdim, table_scale_, fp8_lut_.data());
            }
        }
    }
}

bool PleEngramEngine::init_direct(const GgufArchive& archive, const DirectPleConfig& cfg, std::string* err) {
    destroy();
    mode_ = PleMode::DirectToken;
    direct_cfg_ = cfg;

    if (direct_cfg_.n_layers <= 0) {
        direct_cfg_.n_layers = archive.get_i32("gemma4.block_count", 0);
    }
    if (direct_cfg_.d_model <= 0) {
        direct_cfg_.d_model = archive.get_i32("gemma4.embedding_length", 0);
    }
    if (direct_cfg_.ple_dim <= 0) {
        direct_cfg_.ple_dim = archive.get_i32("gemma4.embedding_length_per_layer_input",
                                              archive.get_i32("embedding_length_per_layer_input", 0));
    }
    if (direct_cfg_.rms_eps <= 0.0f) {
        direct_cfg_.rms_eps = archive.get_f32("gemma4.attention.layer_norm_rms_epsilon", 1e-6f);
    }

    const GgufTensorInfo* proj_ti = archive.find_tensor("per_layer_model_proj.weight");
    if (!proj_ti) {
        // Not a DirectToken PLE model (e.g. Gemma 4 12B / 26B-A4B / 31B): cleanly disabled.
        if (direct_cfg_.ple_dim <= 0) {
            return true;
        }
        if (err) *err = "Gemma 4 Direct PLE missing required tensor 'per_layer_model_proj.weight'";
        return false;
    }

    if (direct_cfg_.n_layers <= 0 || direct_cfg_.d_model <= 0) {
        if (err) *err = "DirectToken PLE requires valid n_layers and d_model";
        return false;
    }
    if (direct_cfg_.ple_dim <= 0 && proj_ti->ne[1] > 0 &&
        (proj_ti->ne[1] % static_cast<uint64_t>(direct_cfg_.n_layers)) == 0) {
        direct_cfg_.ple_dim = static_cast<int32_t>(proj_ti->ne[1] / static_cast<uint64_t>(direct_cfg_.n_layers));
    }
    if (direct_cfg_.ple_dim <= 0) {
        if (err) *err = "DirectToken PLE could not determine ple_dim";
        return false;
    }

    auto is_supported_ple_type = [](GgmlType t) noexcept {
        return t == GgmlType::F32 || t == GgmlType::BF16 || t == GgmlType::F16 ||
               t == GgmlType::Q8_0 || t == GgmlType::Q4_0 ||
               t == GgmlType::Q4_K || t == GgmlType::Q5_K || t == GgmlType::Q6_K ||
               t == GgmlType::I8 || t == GgmlType::IQ4_NL;
    };

    if (!proj_ti->host_ptr || !is_supported_ple_type(proj_ti->type)) {
        if (err) *err = "Unsupported or non-mapped 'per_layer_model_proj.weight'";
        return false;
    }
    const uint64_t expected_total_ple = static_cast<uint64_t>(direct_cfg_.n_layers) * static_cast<uint64_t>(direct_cfg_.ple_dim);
    if (proj_ti->ne[0] != static_cast<uint64_t>(direct_cfg_.d_model) || proj_ti->ne[1] != expected_total_ple) {
        if (err) {
            *err = "per_layer_model_proj.weight shape mismatch: expected [" +
                   std::to_string(direct_cfg_.d_model) + ", " + std::to_string(expected_total_ple) +
                   "], got [" + std::to_string(proj_ti->ne[0]) + ", " + std::to_string(proj_ti->ne[1]) + "]";
        }
        return false;
    }
    direct_model_proj_ = make_direct_desc(proj_ti);

    if (const GgufTensorInfo* pnorm_ti = archive.find_tensor("per_layer_proj_norm.weight")) {
        if (!load_f32_vector_from_tensor(pnorm_ti, direct_proj_norm_, err)) return false;
        if (static_cast<int32_t>(direct_proj_norm_.size()) != direct_cfg_.ple_dim) {
            if (err) *err = "per_layer_proj_norm.weight length mismatch with ple_dim";
            return false;
        }
    }

    if (const GgufTensorInfo* tok_ti = archive.find_tensor("per_layer_token_embd.weight")) {
        if (!tok_ti->host_ptr || !is_supported_ple_type(tok_ti->type)) {
            if (err) *err = "Unsupported or non-mapped 'per_layer_token_embd.weight'";
            return false;
        }
        if (tok_ti->ne[0] != expected_total_ple) {
            if (err) *err = "per_layer_token_embd.weight ne[0] mismatch with n_layers * ple_dim";
            return false;
        }
        direct_tok_embd_ = make_direct_desc(tok_ti);
        direct_tok_embd_scale_ = 1.0f;
        if (const GgufTensorInfo* sc_ti = archive.find_tensor("per_layer_token_embd.scale")) {
            std::vector<float> sc;
            if (load_f32_vector_from_tensor(sc_ti, sc, err) && !sc.empty()) {
                direct_tok_embd_scale_ = sc[0];
            }
        }
    }

    direct_layers_.resize(static_cast<size_t>(direct_cfg_.n_layers));
    for (int32_t l = 0; l < direct_cfg_.n_layers; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        DirectPleLayerWeights& lw = direct_layers_[static_cast<size_t>(l)];

        const GgufTensorInfo* gate_ti = archive.find_tensor(p + "inp_gate.weight");
        const GgufTensorInfo* p_ti    = archive.find_tensor(p + "proj.weight");
        if (!gate_ti || !p_ti || !gate_ti->host_ptr || !p_ti->host_ptr) {
            if (err) *err = "Missing Direct PLE layer tensor at " + p + "inp_gate.weight / proj.weight";
            destroy();
            return false;
        }
        if (!is_supported_ple_type(gate_ti->type) || !is_supported_ple_type(p_ti->type)) {
            if (err) *err = "Unsupported Direct PLE layer weight type at layer " + std::to_string(l);
            destroy();
            return false;
        }
        lw.inp_gate = make_direct_desc(gate_ti);
        lw.proj     = make_direct_desc(p_ti);

        const GgufTensorInfo* pn_ti = archive.find_tensor(p + "post_norm.weight");
        if (!pn_ti) pn_ti = archive.find_tensor(p + "per_layer_post_norm.weight");
        if (pn_ti) {
            if (!load_f32_vector_from_tensor(pn_ti, lw.post_norm, err)) {
                destroy();
                return false;
            }
        }

        if (const GgufTensorInfo* os_ti = archive.find_tensor(p + "layer_output_scale.weight")) {
            std::vector<float> os;
            if (!load_f32_vector_from_tensor(os_ti, os, err) || os.empty()) {
                destroy();
                return false;
            }
            lw.has_output_scale = true;
            lw.output_scale     = os[0];
        }
    }

    direct_gate_scratch_.assign(static_cast<size_t>(cfg.ple_dim), 0.0f);
    direct_proj_scratch_.assign(static_cast<size_t>(cfg.d_model), 0.0f);
    direct_tok_scratch_.assign(static_cast<size_t>(cfg.n_layers) * static_cast<size_t>(cfg.ple_dim), 0.0f);
    direct_token_enabled_ = true;
    return true;
}

bool PleEngramEngine::dequant_direct_token_embd_row(int32_t token_id,
                                                    float* out_tok_ple,
                                                    float scale) const {
    if (!is_direct_token_mode() || !direct_tok_embd_.valid() || !out_tok_ple) {
        return false;
    }
    const int32_t total_ple = direct_cfg_.n_layers * direct_cfg_.ple_dim;
    const int64_t vocab     = static_cast<int64_t>(direct_tok_embd_.ne[1]);
    if (token_id < 0 || static_cast<int64_t>(token_id) >= vocab) {
        std::memset(out_tok_ple, 0, static_cast<size_t>(total_ple) * sizeof(float));
        return true;
    }
    const size_t row_bytes = ggml_row_bytes(direct_tok_embd_.type, static_cast<uint64_t>(total_ple));
    const uint8_t* src     = direct_tok_embd_.host_ptr + static_cast<size_t>(token_id) * row_bytes;
    dequant_row_any(direct_tok_embd_.type, src, out_tok_ple, total_ple, scale, nullptr);
    return true;
}

bool PleEngramEngine::compute_direct_token_inputs(int32_t token_id,
                                                  const float* x0,
                                                  float* out_ple_all,
                                                  float* scratch_tok_ple) const {
    if (!is_direct_token_mode() || !x0 || !out_ple_all || !direct_model_proj_.valid()) {
        return false;
    }

    const int32_t n_layers  = direct_cfg_.n_layers;
    const int32_t d_model   = direct_cfg_.d_model;
    const int32_t ple_dim   = direct_cfg_.ple_dim;
    const int32_t total_ple = n_layers * ple_dim;
    const float   inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(d_model));

    // 1. proj_ple = per_layer_model_proj(x0)
    matvec_direct_ple(direct_model_proj_, x0, out_ple_all, d_model, total_ple);

    // 2. Per-layer divide by sqrt(d_model) and RMSNorm with per_layer_proj_norm
    const float* norm_w = direct_proj_norm_.empty() ? nullptr : direct_proj_norm_.data();
    for (int32_t l = 0; l < n_layers; ++l) {
        float* slice = out_ple_all + static_cast<size_t>(l) * ple_dim;
        for (int32_t p = 0; p < ple_dim; ++p) {
            slice[p] *= inv_sqrt_d;
        }
        if (norm_w) {
            rms_norm_ple(slice, norm_w, slice, ple_dim, direct_cfg_.rms_eps);
        }
    }

    // 3. Optional token-indexed per_layer_token_embd combine:
    //    tok_ple = per_layer_token_embd[token_id] * sqrt(ple_dim)
    //    ple = (tok_ple + proj_ple) / sqrt(2.0f)
    if (direct_tok_embd_.valid()) {
        const int64_t vocab = static_cast<int64_t>(direct_tok_embd_.ne[1]);
        float* tok_buf = scratch_tok_ple;
        if (!tok_buf) {
            if (direct_tok_scratch_.size() < static_cast<size_t>(total_ple)) {
                direct_tok_scratch_.resize(static_cast<size_t>(total_ple));
            }
            tok_buf = direct_tok_scratch_.data();
        }
        if (token_id < 0 || static_cast<int64_t>(token_id) >= vocab) {
            std::memset(tok_buf, 0, static_cast<size_t>(total_ple) * sizeof(float));
        } else {
            const size_t row_bytes = ggml_row_bytes(direct_tok_embd_.type, static_cast<uint64_t>(total_ple));
            const uint8_t* src = direct_tok_embd_.host_ptr + static_cast<size_t>(token_id) * row_bytes;
            const float sqrt_ple = std::sqrt(static_cast<float>(ple_dim)) * direct_tok_embd_scale_;
            dequant_row_any(direct_tok_embd_.type, src, tok_buf, total_ple, sqrt_ple, nullptr);
        }
        constexpr float kInvSqrt2 = 0.70710678118654752440f;
        for (int32_t i = 0; i < total_ple; ++i) {
            out_ple_all[i] = (tok_buf[i] + out_ple_all[i]) * kInvSqrt2;
        }
    }
    return true;
}

bool PleEngramEngine::compute_direct_token_inputs_batch(const int32_t* tokens,
                                                        int32_t n_tokens,
                                                        const float* x0_batch,
                                                        float* out_ple_batch) const {
    if (!is_direct_token_mode() || n_tokens <= 0 || !tokens || !x0_batch || !out_ple_batch) {
        return false;
    }
    const int32_t d_model   = direct_cfg_.d_model;
    const int32_t total_ple = direct_cfg_.n_layers * direct_cfg_.ple_dim;
    if (direct_tok_scratch_.size() < static_cast<size_t>(total_ple)) {
        direct_tok_scratch_.resize(static_cast<size_t>(total_ple));
    }
    for (int32_t b = 0; b < n_tokens; ++b) {
        if (!compute_direct_token_inputs(tokens[b],
                                         x0_batch + static_cast<size_t>(b) * d_model,
                                         out_ple_batch + static_cast<size_t>(b) * total_ple,
                                         direct_tok_scratch_.data())) {
            return false;
        }
    }
    return true;
}

bool PleEngramEngine::apply_direct_ple_layer(int32_t layer_idx,
                                             const float* ple_layer,
                                             float* x_inout,
                                             bool apply_output_scale) const {
    if (!is_direct_token_mode() || !ple_layer || !x_inout) return false;
    if (layer_idx < 0 || static_cast<size_t>(layer_idx) >= direct_layers_.size()) return false;

    const DirectPleLayerWeights& lw = direct_layers_[static_cast<size_t>(layer_idx)];
    const int32_t d_model = direct_cfg_.d_model;
    const int32_t ple_dim = direct_cfg_.ple_dim;

    if (direct_gate_scratch_.size() < static_cast<size_t>(ple_dim)) {
        direct_gate_scratch_.resize(static_cast<size_t>(ple_dim));
    }
    if (direct_proj_scratch_.size() < static_cast<size_t>(d_model)) {
        direct_proj_scratch_.resize(static_cast<size_t>(d_model));
    }
    float* gate     = direct_gate_scratch_.data();
    float* proj_out = direct_proj_scratch_.data();

    // gate = gelu_tanh(inp_gate_l(x)) * ple[l]
    matvec_direct_ple(lw.inp_gate, x_inout, gate, d_model, ple_dim);
    for (int32_t p = 0; p < ple_dim; ++p) {
        gate[p] = gelu_tanh_ple(gate[p]) * ple_layer[p];
    }

    // proj_out = proj_l(gate)
    matvec_direct_ple(lw.proj, gate, proj_out, ple_dim, d_model);
    if (!lw.post_norm.empty()) {
        rms_norm_ple(proj_out, lw.post_norm.data(), proj_out, d_model, direct_cfg_.rms_eps);
    }

    for (int32_t i = 0; i < d_model; ++i) {
        x_inout[i] += proj_out[i];
    }
    if (apply_output_scale && lw.has_output_scale) {
        const float s = lw.output_scale;
        for (int32_t i = 0; i < d_model; ++i) {
            x_inout[i] *= s;
        }
    }
    return true;
}

bool PleEngramEngine::stage_direct_ple_host(const int32_t* tokens,
                                            int32_t n_tokens,
                                            const float* x0_batch,
                                            void* staging_host_ptr,
                                            size_t staging_bytes) const {
    if (!is_direct_token_mode() || !staging_host_ptr || n_tokens <= 0) return false;
    const size_t need_bytes = static_cast<size_t>(n_tokens) *
                              static_cast<size_t>(direct_cfg_.n_layers) *
                              static_cast<size_t>(direct_cfg_.ple_dim) * sizeof(float);
    if (staging_bytes < need_bytes) return false;
    return compute_direct_token_inputs_batch(tokens, n_tokens, x0_batch, static_cast<float*>(staging_host_ptr));
}

} // namespace strix
