#include "strix/ds41_ops.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstring>
#include <limits>
#if defined(__AVX2__) || defined(__AVX512F__)
#include <immintrin.h>
#endif
#ifdef _MSC_VER
#include <intrin.h>
#endif
#ifdef _OPENMP
#include <omp.h>
#endif

namespace strix::ds41 {

namespace {

std::array<float, 256> build_fp8_e4m3fn_lut() noexcept {
    std::array<float, 256> lut{};
    for (uint32_t bits = 0; bits < 256u; ++bits) {
        const float sign = (bits & 0x80u) ? -1.0f : 1.0f;
        const uint32_t exp = (bits >> 3) & 0x0Fu;
        const uint32_t mant = bits & 0x07u;
        if (exp == 15u && mant == 7u) {
            lut[bits] = 0.0f; // NaN mapped cleanly to 0 for safe matvec
        } else if (exp == 0u) {
            lut[bits] = sign * std::ldexp(static_cast<float>(mant) / 8.0f, -6);
        } else {
            lut[bits] = sign * std::ldexp(1.0f + static_cast<float>(mant) / 8.0f, static_cast<int>(exp) - 7);
        }
    }
    return lut;
}

inline float ue8m0_to_f32(uint8_t e) noexcept {
    if (e == 0u) return 0.0f;
    const uint32_t bits = static_cast<uint32_t>(e) << 23;
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

inline float fp16_to_f32_fast(uint16_t h) noexcept {
#if defined(__F16C__) || (defined(_MSC_VER) && defined(__AVX2__))
    return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(static_cast<int>(h))));
#else
    return fp16_to_f32(h);
#endif
}

inline void f32_to_bf16_hi_lo(float v, uint16_t& hi, uint16_t& lo) noexcept {
    uint32_t bits = 0u;
    std::memcpy(&bits, &v, sizeof(bits));
    const uint32_t lsb = (bits >> 16) & 1u;
    const uint32_t hi32 = (bits + 0x7FFFu + lsb) & 0xFFFF0000u;
    hi = static_cast<uint16_t>(hi32 >> 16);
    float hi_f = 0.0f;
    std::memcpy(&hi_f, &hi32, sizeof(hi_f));
    const float rem = v - hi_f;
    uint32_t rbits = 0u;
    std::memcpy(&rbits, &rem, sizeof(rbits));
    const uint32_t rlsb = (rbits >> 16) & 1u;
    lo = static_cast<uint16_t>((rbits + 0x7FFFu + rlsb) >> 16);
}

constexpr float kHtq2ScalePer18_60 = 0.025171834f;

void quantize_bitplane_q8_64(const float* src,
                             size_t nb,
                             int8_t* out_q_bp,
                             float* out_scale_eff,
                             float* out_corr,
                             bool allow_avx512) noexcept {
    if (allow_avx512) {
        detail::quantize_bitplane_q8_64_avx512(src, nb, out_q_bp, out_scale_eff, out_corr);
        return;
    }
#if defined(__AVX2__)
    const __m256 v_abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
    const __m256i v_lo = _mm256_set1_epi32(-127);
    const __m256i v_hi = _mm256_set1_epi32(127);
    for (size_t b = 0; b < nb; ++b) {
        const float* sb = src + b * 64u;
        const __m256 f0 = _mm256_loadu_ps(sb + 0u);
        const __m256 f1 = _mm256_loadu_ps(sb + 8u);
        const __m256 f2 = _mm256_loadu_ps(sb + 16u);
        const __m256 f3 = _mm256_loadu_ps(sb + 24u);
        const __m256 f4 = _mm256_loadu_ps(sb + 32u);
        const __m256 f5 = _mm256_loadu_ps(sb + 40u);
        const __m256 f6 = _mm256_loadu_ps(sb + 48u);
        const __m256 f7 = _mm256_loadu_ps(sb + 56u);
        __m256 m = _mm256_max_ps(
            _mm256_max_ps(_mm256_max_ps(_mm256_and_ps(f0, v_abs_mask), _mm256_and_ps(f1, v_abs_mask)),
                          _mm256_max_ps(_mm256_and_ps(f2, v_abs_mask), _mm256_and_ps(f3, v_abs_mask))),
            _mm256_max_ps(_mm256_max_ps(_mm256_and_ps(f4, v_abs_mask), _mm256_and_ps(f5, v_abs_mask)),
                          _mm256_max_ps(_mm256_and_ps(f6, v_abs_mask), _mm256_and_ps(f7, v_abs_mask))));
        __m128 m4 = _mm_max_ps(_mm256_castps256_ps128(m), _mm256_extractf128_ps(m, 1));
        m4 = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));
        m4 = _mm_max_ss(m4, _mm_shuffle_ps(m4, m4, 1));
        const float max_abs = _mm_cvtss_f32(m4);
        int8_t* dst = out_q_bp + b * 64u;
        if (max_abs <= 1e-30f) {
            std::memset(dst, 0, 64u);
            out_scale_eff[b] = 0.0f;
            if (out_corr) out_corr[b] = 0.0f;
            continue;
        }
        const float s_x = max_abs / 127.0f;
        const __m256 v_inv = _mm256_set1_ps(127.0f / max_abs);
        out_scale_eff[b] = s_x * kHtq2ScalePer18_60;
        alignas(32) int32_t q32[64];
        __m256i v_sum = _mm256_setzero_si256();
        auto qstep = [&](const __m256 fv, size_t off) noexcept {
            const __m256i q = _mm256_max_epi32(
                v_lo, _mm256_min_epi32(v_hi, _mm256_cvtps_epi32(_mm256_round_ps(
                    _mm256_mul_ps(fv, v_inv), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC))));
            v_sum = _mm256_add_epi32(v_sum, q);
            _mm256_store_si256(reinterpret_cast<__m256i*>(q32 + off), q);
        };
        qstep(f0, 0u); qstep(f1, 8u); qstep(f2, 16u); qstep(f3, 24u);
        qstep(f4, 32u); qstep(f5, 40u); qstep(f6, 48u); qstep(f7, 56u);
        __m128i s4 = _mm_add_epi32(_mm256_castsi256_si128(v_sum), _mm256_extracti128_si256(v_sum, 1));
        s4 = _mm_add_epi32(s4, _mm_srli_si128(s4, 8));
        s4 = _mm_add_epi32(s4, _mm_srli_si128(s4, 4));
        const int32_t sum_q = _mm_cvtsi128_si32(s4);
        for (size_t g = 0; g < 16u; ++g) {
            for (size_t p = 0; p < 4u; ++p) {
                dst[p * 16u + g] = static_cast<int8_t>(q32[g * 4u + p]);
            }
        }
        if (out_corr) {
            out_corr[b] = 60.0f * out_scale_eff[b] * static_cast<float>(sum_q);
        }
    }
    return;
#endif
    for (size_t b = 0; b < nb; ++b) {
        const float* sb = src + b * 64u;
        float max_abs = 0.0f;
        for (size_t i = 0; i < 64u; ++i) {
            const float a = std::fabs(sb[i]);
            if (a > max_abs) max_abs = a;
        }
        int8_t* dst = out_q_bp + b * 64u;
        if (max_abs <= 1e-30f) {
            std::memset(dst, 0, 64u);
            out_scale_eff[b] = 0.0f;
            if (out_corr) out_corr[b] = 0.0f;
            continue;
        }
        const float s_x = max_abs / 127.0f;
        const float inv = 127.0f / max_abs;
        out_scale_eff[b] = s_x * kHtq2ScalePer18_60;
        int32_t sum_q = 0;
        for (size_t g = 0; g < 16u; ++g) {
            for (size_t p = 0; p < 4u; ++p) {
                const int qi = static_cast<int>(std::nearbyint(sb[g * 4u + p] * inv));
                const int8_t qv = static_cast<int8_t>(std::max(-127, std::min(127, qi)));
                dst[p * 16u + g] = qv;
                sum_q += qv;
            }
        }
        if (out_corr) {
            out_corr[b] = 60.0f * out_scale_eff[b] * static_cast<float>(sum_q);
        }
    }
}

void quantize_q8_64_linear(const float* src,
                           size_t nb,
                           int8_t* out_q8,
                           float* out_scales,
                           float* out_corr,
                           bool allow_avx512) noexcept {
    if (allow_avx512) {
        detail::quantize_q8_64_avx512(src, nb, out_q8, out_scales, out_corr);
        return;
    }
#if defined(__AVX2__)
    const __m256 v_abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
    const __m256i v_lo = _mm256_set1_epi32(-127);
    const __m256i v_hi = _mm256_set1_epi32(127);
    for (size_t b = 0; b < nb; ++b) {
        const float* sb = src + b * 64u;
        const __m256 f0 = _mm256_loadu_ps(sb + 0u);
        const __m256 f1 = _mm256_loadu_ps(sb + 8u);
        const __m256 f2 = _mm256_loadu_ps(sb + 16u);
        const __m256 f3 = _mm256_loadu_ps(sb + 24u);
        const __m256 f4 = _mm256_loadu_ps(sb + 32u);
        const __m256 f5 = _mm256_loadu_ps(sb + 40u);
        const __m256 f6 = _mm256_loadu_ps(sb + 48u);
        const __m256 f7 = _mm256_loadu_ps(sb + 56u);
        __m256 m = _mm256_max_ps(
            _mm256_max_ps(_mm256_max_ps(_mm256_and_ps(f0, v_abs_mask), _mm256_and_ps(f1, v_abs_mask)),
                          _mm256_max_ps(_mm256_and_ps(f2, v_abs_mask), _mm256_and_ps(f3, v_abs_mask))),
            _mm256_max_ps(_mm256_max_ps(_mm256_and_ps(f4, v_abs_mask), _mm256_and_ps(f5, v_abs_mask)),
                          _mm256_max_ps(_mm256_and_ps(f6, v_abs_mask), _mm256_and_ps(f7, v_abs_mask))));
        __m128 m4 = _mm_max_ps(_mm256_castps256_ps128(m), _mm256_extractf128_ps(m, 1));
        m4 = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));
        m4 = _mm_max_ss(m4, _mm_shuffle_ps(m4, m4, 1));
        const float max_abs = _mm_cvtss_f32(m4);
        int8_t* dst = out_q8 + b * 64u;
        if (max_abs <= 1e-30f) {
            std::memset(dst, 0, 64u);
            out_scales[b] = 0.0f;
            if (out_corr) out_corr[b] = 0.0f;
            continue;
        }
        out_scales[b] = max_abs / 127.0f;
        const __m256 v_inv = _mm256_set1_ps(127.0f / max_abs);
        alignas(32) int32_t q32[64];
        __m256i v_sum = _mm256_setzero_si256();
        auto qstep = [&](const __m256 fv, size_t off) noexcept {
            const __m256i q = _mm256_max_epi32(
                v_lo, _mm256_min_epi32(v_hi, _mm256_cvtps_epi32(_mm256_round_ps(
                    _mm256_mul_ps(fv, v_inv), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC))));
            v_sum = _mm256_add_epi32(v_sum, q);
            _mm256_store_si256(reinterpret_cast<__m256i*>(q32 + off), q);
        };
        qstep(f0, 0u); qstep(f1, 8u); qstep(f2, 16u); qstep(f3, 24u);
        qstep(f4, 32u); qstep(f5, 40u); qstep(f6, 48u); qstep(f7, 56u);
        __m128i s4 = _mm_add_epi32(_mm256_castsi256_si128(v_sum), _mm256_extracti128_si256(v_sum, 1));
        s4 = _mm_add_epi32(s4, _mm_srli_si128(s4, 8));
        s4 = _mm_add_epi32(s4, _mm_srli_si128(s4, 4));
        const int32_t sum_q = _mm_cvtsi128_si32(s4);
        for (size_t i = 0; i < 64u; ++i) {
            dst[i] = static_cast<int8_t>(q32[i]);
        }
        if (out_corr) {
            out_corr[b] = 128.0f * out_scales[b] * static_cast<float>(sum_q);
        }
    }
    return;
#endif
    for (size_t b = 0; b < nb; ++b) {
        const float* sb = src + b * 64u;
        float max_abs = 0.0f;
        for (size_t i = 0; i < 64u; ++i) {
            const float a = std::fabs(sb[i]);
            if (a > max_abs) max_abs = a;
        }
        int8_t* dst = out_q8 + b * 64u;
        if (max_abs <= 1e-30f) {
            std::memset(dst, 0, 64u);
            out_scales[b] = 0.0f;
            if (out_corr) out_corr[b] = 0.0f;
            continue;
        }
        out_scales[b] = max_abs / 127.0f;
        const float inv = 127.0f / max_abs;
        int32_t sum_q = 0;
        for (size_t i = 0; i < 64u; ++i) {
            const int qi = static_cast<int>(std::nearbyint(sb[i] * inv));
            const int8_t qv = static_cast<int8_t>(std::max(-127, std::min(127, qi)));
            dst[i] = qv;
            sum_q += qv;
        }
        if (out_corr) {
            out_corr[b] = 128.0f * out_scales[b] * static_cast<float>(sum_q);
        }
    }
}

#if defined(__AVX2__)
template <uint32_t Cnt>
void htq2_soa_multi_dot_q8_avx2(const uint8_t* q2_row,
                                   const uint16_t* sc_row,
                                   const int8_t* const* q_ptrs,
                                   const float* const* sc_ptrs,
                                   const float* const* corr_ptrs,
                                   size_t nb,
                                   float* out_dots) noexcept {
    const __m256i ones16 = _mm256_set1_epi16(1);
    const __m256i v_mask03 = _mm256_set1_epi32(0x03030303);
    const __m256i v_sh0 = _mm256_set_epi32(2, 2, 2, 2, 0, 0, 0, 0);
    const __m256i v_sh1 = _mm256_set_epi32(6, 6, 6, 6, 4, 4, 4, 4);
    // Unsigned +60 offset: {-60, -18, +18, +60} + 60 = {0, 42, 78, 120}; max |2*120*127| = 30480 <= 32767.
    const __m256i lut_u8 = _mm256_broadcastsi128_si256(
        _mm_setr_epi8(0, 42, 78, 120, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0));

    __m256 acc_f[Cnt];
    double corr[Cnt]{};
    for (uint32_t t = 0; t < Cnt; ++t) acc_f[t] = _mm256_setzero_ps();

    for (size_t b = 0; b < nb; ++b) {
        if ((b & 3u) == 0u && b + 4u < nb) {
            _mm_prefetch(reinterpret_cast<const char*>(q2_row + (b + 4u) * 16u), _MM_HINT_T0);
        }
        const __m128i q128 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(q2_row + b * 16u));
        const __m256i v = _mm256_broadcastsi128_si256(q128);
        const __m256i idx0 = _mm256_and_si256(_mm256_srlv_epi32(v, v_sh0), v_mask03);
        const __m256i idx1 = _mm256_and_si256(_mm256_srlv_epi32(v, v_sh1), v_mask03);
        const __m256i wa0 = _mm256_shuffle_epi8(lut_u8, idx0);
        const __m256i wa1 = _mm256_shuffle_epi8(lut_u8, idx1);
        const float w_sc = fp16_to_f32_fast(sc_row[b]);
        const size_t x_off = b * 64u;

        for (uint32_t t = 0; t < Cnt; ++t) {
            const int8_t* xp = q_ptrs[t] + x_off;
            const __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xp + 0u));
            const __m256i x1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xp + 32u));
            const __m256i p0 = _mm256_madd_epi16(_mm256_maddubs_epi16(wa0, x0), ones16);
            const __m256i p1 = _mm256_madd_epi16(_mm256_maddubs_epi16(wa1, x1), ones16);
            const __m256i dp = _mm256_add_epi32(p0, p1);
            acc_f[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(dp), _mm256_set1_ps(w_sc * sc_ptrs[t][b]), acc_f[t]);
            corr[t] += static_cast<double>(w_sc) * static_cast<double>(corr_ptrs[t][b]);
        }
    }

    for (uint32_t t = 0; t < Cnt; ++t) {
        const __m128 lo = _mm256_castps256_ps128(acc_f[t]);
        const __m128 hi = _mm256_extractf128_ps(acc_f[t], 1);
        const __m128 s4 = _mm_add_ps(lo, hi);
        const __m128 s2 = _mm_hadd_ps(s4, s4);
        const __m128 s1 = _mm_hadd_ps(s2, s2);
        out_dots[t] = _mm_cvtss_f32(s1) - static_cast<float>(corr[t]);
    }
}

template <uint32_t Cnt>
void htq2_soa_dual_multi_dot_q8_avx2(const uint8_t* g_q2,
                                        const uint16_t* g_sc,
                                        const uint8_t* u_q2,
                                        const uint16_t* u_sc,
                                        const int8_t* const* q_ptrs,
                                        const float* const* sc_ptrs,
                                        const float* const* corr_ptrs,
                                        size_t nb,
                                        float* out_g,
                                        float* out_u) noexcept {
    const __m256i ones16 = _mm256_set1_epi16(1);
    const __m256i v_mask03 = _mm256_set1_epi32(0x03030303);
    const __m256i v_sh0 = _mm256_set_epi32(2, 2, 2, 2, 0, 0, 0, 0);
    const __m256i v_sh1 = _mm256_set_epi32(6, 6, 6, 6, 4, 4, 4, 4);
    const __m256i lut_u8 = _mm256_broadcastsi128_si256(
        _mm_setr_epi8(0, 42, 78, 120, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0));

    __m256 acc_g[Cnt];
    __m256 acc_u[Cnt];
    double corr_g[Cnt]{};
    double corr_u[Cnt]{};
    for (uint32_t t = 0; t < Cnt; ++t) {
        acc_g[t] = _mm256_setzero_ps();
        acc_u[t] = _mm256_setzero_ps();
    }

    for (size_t b = 0; b < nb; ++b) {
        if ((b & 3u) == 0u && b + 4u < nb) {
            _mm_prefetch(reinterpret_cast<const char*>(g_q2 + (b + 4u) * 16u), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(u_q2 + (b + 4u) * 16u), _MM_HINT_T0);
        }
        const float gs = fp16_to_f32_fast(g_sc[b]);
        const float us = fp16_to_f32_fast(u_sc[b]);
        const size_t x_off = b * 64u;
        if constexpr (Cnt >= 2u && Cnt <= 3u) {
            const __m256i gv = _mm256_broadcastsi128_si256(
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(g_q2 + b * 16u)));
            const __m256i ga0 = _mm256_shuffle_epi8(lut_u8, _mm256_and_si256(_mm256_srlv_epi32(gv, v_sh0), v_mask03));
            const __m256i ga1 = _mm256_shuffle_epi8(lut_u8, _mm256_and_si256(_mm256_srlv_epi32(gv, v_sh1), v_mask03));
            for (uint32_t t = 0; t < Cnt; ++t) {
                const int8_t* xp = q_ptrs[t] + x_off;
                const __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xp + 0u));
                const __m256i x1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xp + 32u));
                const __m256i dpg = _mm256_add_epi32(
                    _mm256_madd_epi16(_mm256_maddubs_epi16(ga0, x0), ones16),
                    _mm256_madd_epi16(_mm256_maddubs_epi16(ga1, x1), ones16));
                acc_g[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(dpg), _mm256_set1_ps(gs * sc_ptrs[t][b]), acc_g[t]);
                corr_g[t] += static_cast<double>(gs) * static_cast<double>(corr_ptrs[t][b]);
            }
            const __m256i uv = _mm256_broadcastsi128_si256(
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(u_q2 + b * 16u)));
            const __m256i ua0 = _mm256_shuffle_epi8(lut_u8, _mm256_and_si256(_mm256_srlv_epi32(uv, v_sh0), v_mask03));
            const __m256i ua1 = _mm256_shuffle_epi8(lut_u8, _mm256_and_si256(_mm256_srlv_epi32(uv, v_sh1), v_mask03));
            for (uint32_t t = 0; t < Cnt; ++t) {
                const int8_t* xp = q_ptrs[t] + x_off;
                const __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xp + 0u));
                const __m256i x1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xp + 32u));
                const __m256i dpu = _mm256_add_epi32(
                    _mm256_madd_epi16(_mm256_maddubs_epi16(ua0, x0), ones16),
                    _mm256_madd_epi16(_mm256_maddubs_epi16(ua1, x1), ones16));
                acc_u[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(dpu), _mm256_set1_ps(us * sc_ptrs[t][b]), acc_u[t]);
                corr_u[t] += static_cast<double>(us) * static_cast<double>(corr_ptrs[t][b]);
            }
        } else {
            const __m256i gv = _mm256_broadcastsi128_si256(
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(g_q2 + b * 16u)));
            const __m256i ga0 = _mm256_shuffle_epi8(lut_u8, _mm256_and_si256(_mm256_srlv_epi32(gv, v_sh0), v_mask03));
            const __m256i ga1 = _mm256_shuffle_epi8(lut_u8, _mm256_and_si256(_mm256_srlv_epi32(gv, v_sh1), v_mask03));

            const __m256i uv = _mm256_broadcastsi128_si256(
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(u_q2 + b * 16u)));
            const __m256i ua0 = _mm256_shuffle_epi8(lut_u8, _mm256_and_si256(_mm256_srlv_epi32(uv, v_sh0), v_mask03));
            const __m256i ua1 = _mm256_shuffle_epi8(lut_u8, _mm256_and_si256(_mm256_srlv_epi32(uv, v_sh1), v_mask03));

            for (uint32_t t = 0; t < Cnt; ++t) {
                const int8_t* xp = q_ptrs[t] + x_off;
                const __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xp + 0u));
                const __m256i x1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xp + 32u));
                const __m256i dpg = _mm256_add_epi32(
                    _mm256_madd_epi16(_mm256_maddubs_epi16(ga0, x0), ones16),
                    _mm256_madd_epi16(_mm256_maddubs_epi16(ga1, x1), ones16));
                const __m256i dpu = _mm256_add_epi32(
                    _mm256_madd_epi16(_mm256_maddubs_epi16(ua0, x0), ones16),
                    _mm256_madd_epi16(_mm256_maddubs_epi16(ua1, x1), ones16));
                const float xsc = sc_ptrs[t][b];
                const double xc = static_cast<double>(corr_ptrs[t][b]);
                acc_g[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(dpg), _mm256_set1_ps(gs * xsc), acc_g[t]);
                acc_u[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(dpu), _mm256_set1_ps(us * xsc), acc_u[t]);
                corr_g[t] += static_cast<double>(gs) * xc;
                corr_u[t] += static_cast<double>(us) * xc;
            }
        }
    }

    auto hsum = [](const __m256 v) noexcept -> float {
        const __m128 lo = _mm256_castps256_ps128(v);
        const __m128 hi = _mm256_extractf128_ps(v, 1);
        const __m128 s4 = _mm_add_ps(lo, hi);
        const __m128 s2 = _mm_hadd_ps(s4, s4);
        return _mm_cvtss_f32(_mm_hadd_ps(s2, s2));
    };
    for (uint32_t t = 0; t < Cnt; ++t) {
        out_g[t] = hsum(acc_g[t]) - static_cast<float>(corr_g[t]);
        out_u[t] = hsum(acc_u[t]) - static_cast<float>(corr_u[t]);
    }
}

template <uint32_t Cnt>
void htq1_soa_multi_dot_q8_avx2(const uint8_t* q1_row,
                                const uint16_t* sc_row,
                                const int8_t* const* q_ptrs,
                                const float* const* sc_ptrs,
                                const float* const* corr_ptrs,
                                size_t nb,
                                float* out_dots) noexcept {
    const __m256i ones16 = _mm256_set1_epi16(1);
    const __m256i shuf_mask = _mm256_setr_epi8(
        0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1,
        2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3);
    const __m256i bit_mask = _mm256_set1_epi64x(static_cast<long long>(0x8040201008040201ULL));
    const __m256i v_120 = _mm256_set1_epi8(120);

    __m256 acc_f[Cnt];
    double corr[Cnt]{};
    for (uint32_t t = 0; t < Cnt; ++t) acc_f[t] = _mm256_setzero_ps();

    for (size_t b = 0; b < nb; ++b) {
        if ((b & 7u) == 0u && b + 8u < nb) {
            _mm_prefetch(reinterpret_cast<const char*>(q1_row + (b + 8u) * 8u), _MM_HINT_T0);
        }
        uint32_t lo32 = 0u, hi32 = 0u;
        std::memcpy(&lo32, q1_row + b * 8u + 0u, sizeof(lo32));
        std::memcpy(&hi32, q1_row + b * 8u + 4u, sizeof(hi32));
        const __m256i s0 = _mm256_shuffle_epi8(_mm256_set1_epi32(static_cast<int>(lo32)), shuf_mask);
        const __m256i s1 = _mm256_shuffle_epi8(_mm256_set1_epi32(static_cast<int>(hi32)), shuf_mask);
        const __m256i wa0 = _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(s0, bit_mask), bit_mask), v_120);
        const __m256i wa1 = _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(s1, bit_mask), bit_mask), v_120);
        const float w_sc = fp16_to_f32_fast(sc_row[b]);
        const size_t x_off = b * 64u;

        for (uint32_t t = 0; t < Cnt; ++t) {
            const int8_t* xp = q_ptrs[t] + x_off;
            const __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xp + 0u));
            const __m256i x1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xp + 32u));
            const __m256i p0 = _mm256_madd_epi16(_mm256_maddubs_epi16(wa0, x0), ones16);
            const __m256i p1 = _mm256_madd_epi16(_mm256_maddubs_epi16(wa1, x1), ones16);
            const __m256i dp = _mm256_add_epi32(p0, p1);
            acc_f[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(dp), _mm256_set1_ps(w_sc * sc_ptrs[t][b]), acc_f[t]);
            corr[t] += static_cast<double>(w_sc) * static_cast<double>(corr_ptrs[t][b]);
        }
    }

    for (uint32_t t = 0; t < Cnt; ++t) {
        const __m128 lo = _mm256_castps256_ps128(acc_f[t]);
        const __m128 hi = _mm256_extractf128_ps(acc_f[t], 1);
        const __m128 s4 = _mm_add_ps(lo, hi);
        const __m128 s2 = _mm_hadd_ps(s4, s4);
        const __m128 s1 = _mm_hadd_ps(s2, s2);
        out_dots[t] = _mm_cvtss_f32(s1) - static_cast<float>(corr[t]);
    }
}

template <uint32_t Cnt>
void htq1_soa_dual_multi_dot_q8_avx2(const uint8_t* g_q1,
                                     const uint16_t* g_sc,
                                     const uint8_t* u_q1,
                                     const uint16_t* u_sc,
                                     const int8_t* const* q_ptrs,
                                     const float* const* sc_ptrs,
                                     const float* const* corr_ptrs,
                                     size_t nb,
                                     float* out_g,
                                     float* out_u) noexcept {
    const __m256i ones16 = _mm256_set1_epi16(1);
    const __m256i shuf_mask = _mm256_setr_epi8(
        0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1,
        2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3);
    const __m256i bit_mask = _mm256_set1_epi64x(static_cast<long long>(0x8040201008040201ULL));
    const __m256i v_120 = _mm256_set1_epi8(120);

    __m256 acc_g[Cnt];
    __m256 acc_u[Cnt];
    double corr_g[Cnt]{};
    double corr_u[Cnt]{};
    for (uint32_t t = 0; t < Cnt; ++t) {
        acc_g[t] = _mm256_setzero_ps();
        acc_u[t] = _mm256_setzero_ps();
    }

    for (size_t b = 0; b < nb; ++b) {
        if ((b & 7u) == 0u && b + 8u < nb) {
            _mm_prefetch(reinterpret_cast<const char*>(g_q1 + (b + 8u) * 8u), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(u_q1 + (b + 8u) * 8u), _MM_HINT_T0);
        }
        const float gs = fp16_to_f32_fast(g_sc[b]);
        const float us = fp16_to_f32_fast(u_sc[b]);
        const size_t x_off = b * 64u;
        if constexpr (Cnt >= 2u && Cnt <= 3u) {
            uint32_t glo = 0u, ghi = 0u;
            std::memcpy(&glo, g_q1 + b * 8u + 0u, sizeof(glo));
            std::memcpy(&ghi, g_q1 + b * 8u + 4u, sizeof(ghi));
            const __m256i gs0 = _mm256_shuffle_epi8(_mm256_set1_epi32(static_cast<int>(glo)), shuf_mask);
            const __m256i gs1 = _mm256_shuffle_epi8(_mm256_set1_epi32(static_cast<int>(ghi)), shuf_mask);
            const __m256i ga0 = _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(gs0, bit_mask), bit_mask), v_120);
            const __m256i ga1 = _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(gs1, bit_mask), bit_mask), v_120);
            for (uint32_t t = 0; t < Cnt; ++t) {
                const int8_t* xp = q_ptrs[t] + x_off;
                const __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xp + 0u));
                const __m256i x1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xp + 32u));
                const __m256i dpg = _mm256_add_epi32(
                    _mm256_madd_epi16(_mm256_maddubs_epi16(ga0, x0), ones16),
                    _mm256_madd_epi16(_mm256_maddubs_epi16(ga1, x1), ones16));
                acc_g[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(dpg), _mm256_set1_ps(gs * sc_ptrs[t][b]), acc_g[t]);
                corr_g[t] += static_cast<double>(gs) * static_cast<double>(corr_ptrs[t][b]);
            }
            uint32_t ulo = 0u, uhi = 0u;
            std::memcpy(&ulo, u_q1 + b * 8u + 0u, sizeof(ulo));
            std::memcpy(&uhi, u_q1 + b * 8u + 4u, sizeof(uhi));
            const __m256i us0 = _mm256_shuffle_epi8(_mm256_set1_epi32(static_cast<int>(ulo)), shuf_mask);
            const __m256i us1 = _mm256_shuffle_epi8(_mm256_set1_epi32(static_cast<int>(uhi)), shuf_mask);
            const __m256i ua0 = _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(us0, bit_mask), bit_mask), v_120);
            const __m256i ua1 = _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(us1, bit_mask), bit_mask), v_120);
            for (uint32_t t = 0; t < Cnt; ++t) {
                const int8_t* xp = q_ptrs[t] + x_off;
                const __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xp + 0u));
                const __m256i x1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xp + 32u));
                const __m256i dpu = _mm256_add_epi32(
                    _mm256_madd_epi16(_mm256_maddubs_epi16(ua0, x0), ones16),
                    _mm256_madd_epi16(_mm256_maddubs_epi16(ua1, x1), ones16));
                acc_u[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(dpu), _mm256_set1_ps(us * sc_ptrs[t][b]), acc_u[t]);
                corr_u[t] += static_cast<double>(us) * static_cast<double>(corr_ptrs[t][b]);
            }
        } else {
            uint32_t glo = 0u, ghi = 0u, ulo = 0u, uhi = 0u;
            std::memcpy(&glo, g_q1 + b * 8u + 0u, sizeof(glo));
            std::memcpy(&ghi, g_q1 + b * 8u + 4u, sizeof(ghi));
            std::memcpy(&ulo, u_q1 + b * 8u + 0u, sizeof(ulo));
            std::memcpy(&uhi, u_q1 + b * 8u + 4u, sizeof(uhi));
            const __m256i gs0 = _mm256_shuffle_epi8(_mm256_set1_epi32(static_cast<int>(glo)), shuf_mask);
            const __m256i gs1 = _mm256_shuffle_epi8(_mm256_set1_epi32(static_cast<int>(ghi)), shuf_mask);
            const __m256i us0 = _mm256_shuffle_epi8(_mm256_set1_epi32(static_cast<int>(ulo)), shuf_mask);
            const __m256i us1 = _mm256_shuffle_epi8(_mm256_set1_epi32(static_cast<int>(uhi)), shuf_mask);
            const __m256i ga0 = _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(gs0, bit_mask), bit_mask), v_120);
            const __m256i ga1 = _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(gs1, bit_mask), bit_mask), v_120);
            const __m256i ua0 = _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(us0, bit_mask), bit_mask), v_120);
            const __m256i ua1 = _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(us1, bit_mask), bit_mask), v_120);

            for (uint32_t t = 0; t < Cnt; ++t) {
                const int8_t* xp = q_ptrs[t] + x_off;
                const __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xp + 0u));
                const __m256i x1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xp + 32u));
                const __m256i dpg = _mm256_add_epi32(
                    _mm256_madd_epi16(_mm256_maddubs_epi16(ga0, x0), ones16),
                    _mm256_madd_epi16(_mm256_maddubs_epi16(ga1, x1), ones16));
                const __m256i dpu = _mm256_add_epi32(
                    _mm256_madd_epi16(_mm256_maddubs_epi16(ua0, x0), ones16),
                    _mm256_madd_epi16(_mm256_maddubs_epi16(ua1, x1), ones16));
                const float xsc = sc_ptrs[t][b];
                const double xc = static_cast<double>(corr_ptrs[t][b]);
                acc_g[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(dpg), _mm256_set1_ps(gs * xsc), acc_g[t]);
                acc_u[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(dpu), _mm256_set1_ps(us * xsc), acc_u[t]);
                corr_g[t] += static_cast<double>(gs) * xc;
                corr_u[t] += static_cast<double>(us) * xc;
            }
        }
    }

    auto hsum = [](const __m256 v) noexcept -> float {
        const __m128 lo = _mm256_castps256_ps128(v);
        const __m128 hi = _mm256_extractf128_ps(v, 1);
        const __m128 s4 = _mm_add_ps(lo, hi);
        const __m128 s2 = _mm_hadd_ps(s4, s4);
        return _mm_cvtss_f32(_mm_hadd_ps(s2, s2));
    };
    for (uint32_t t = 0; t < Cnt; ++t) {
        out_g[t] = hsum(acc_g[t]) - static_cast<float>(corr_g[t]);
        out_u[t] = hsum(acc_u[t]) - static_cast<float>(corr_u[t]);
    }
}

template <uint32_t Cnt>
void htq2_soa_quad_multi_dot_q8_avx2(const uint8_t* q2_0,
                                     const uint16_t* sc_0,
                                     const uint8_t* q2_1,
                                     const uint16_t* sc_1,
                                     const uint8_t* q2_2,
                                     const uint16_t* sc_2,
                                     const uint8_t* q2_3,
                                     const uint16_t* sc_3,
                                     const int8_t* const* q_ptrs,
                                     const float* const* sc_ptrs,
                                     const float* const* corr_ptrs,
                                     size_t nb,
                                     float* out0,
                                     float* out1,
                                     float* out2,
                                     float* out3) noexcept {
    const __m256i ones16 = _mm256_set1_epi16(1);
    const __m256i v_mask03 = _mm256_set1_epi32(0x03030303);
    const __m256i v_sh0 = _mm256_set_epi32(2, 2, 2, 2, 0, 0, 0, 0);
    const __m256i v_sh1 = _mm256_set_epi32(6, 6, 6, 6, 4, 4, 4, 4);
    const __m256i lut_u8 = _mm256_broadcastsi128_si256(
        _mm_setr_epi8(0, 42, 78, 120, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0));

    __m256 a0[Cnt], a1[Cnt], a2[Cnt], a3[Cnt];
    float c0[Cnt]{}, c1[Cnt]{}, c2[Cnt]{}, c3[Cnt]{};
    for (uint32_t t = 0; t < Cnt; ++t) {
        a0[t] = _mm256_setzero_ps();
        a1[t] = _mm256_setzero_ps();
        a2[t] = _mm256_setzero_ps();
        a3[t] = _mm256_setzero_ps();
    }

    auto dec_q2_pair = [&](const uint8_t* p, __m256i& w_lo, __m256i& w_hi) noexcept {
        const __m256i v = _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p)));
        w_lo = _mm256_shuffle_epi8(lut_u8, _mm256_and_si256(_mm256_srlv_epi32(v, v_sh0), v_mask03));
        w_hi = _mm256_shuffle_epi8(lut_u8, _mm256_and_si256(_mm256_srlv_epi32(v, v_sh1), v_mask03));
    };

    for (size_t b = 0; b < nb; ++b) {
        if ((b & 3u) == 0u && b + 4u < nb) {
            _mm_prefetch(reinterpret_cast<const char*>(q2_0 + (b + 4u) * 16u), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(q2_1 + (b + 4u) * 16u), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(q2_2 + (b + 4u) * 16u), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(q2_3 + (b + 4u) * 16u), _MM_HINT_T0);
        }
        const float s0 = fp16_to_f32_fast(sc_0[b]);
        const float s1 = fp16_to_f32_fast(sc_1[b]);
        const float s2 = fp16_to_f32_fast(sc_2[b]);
        const float s3 = fp16_to_f32_fast(sc_3[b]);
        const size_t x_off = b * 64u;
        if constexpr (Cnt == 1u) {
            const int8_t* xp = q_ptrs[0] + x_off;
            const __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xp + 0u));
            const __m256i x1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xp + 32u));
            const float xsc = sc_ptrs[0][b];
            const float xc = corr_ptrs[0][b];
            auto dot_one = [&](const uint8_t* q2_p, float sc_r, __m256& acc, float& c_acc) noexcept {
                __m256i w_lo, w_hi;
                dec_q2_pair(q2_p, w_lo, w_hi);
                const __m256i dp = _mm256_add_epi32(
                    _mm256_madd_epi16(_mm256_maddubs_epi16(w_lo, x0), ones16),
                    _mm256_madd_epi16(_mm256_maddubs_epi16(w_hi, x1), ones16));
                acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(dp), _mm256_set1_ps(sc_r * xsc), acc);
                c_acc += sc_r * xc;
            };
            dot_one(q2_0 + b * 16u, s0, a0[0], c0[0]);
            dot_one(q2_1 + b * 16u, s1, a1[0], c1[0]);
            dot_one(q2_2 + b * 16u, s2, a2[0], c2[0]);
            dot_one(q2_3 + b * 16u, s3, a3[0], c3[0]);
        } else {
            __m256i w00, w01, w10, w11, w20, w21, w30, w31;
            dec_q2_pair(q2_0 + b * 16u, w00, w01);
            dec_q2_pair(q2_1 + b * 16u, w10, w11);
            dec_q2_pair(q2_2 + b * 16u, w20, w21);
            dec_q2_pair(q2_3 + b * 16u, w30, w31);

            for (uint32_t t = 0; t < Cnt; ++t) {
                const int8_t* xp = q_ptrs[t] + x_off;
                const __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xp + 0u));
                const __m256i x1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xp + 32u));
                const float xsc = sc_ptrs[t][b];
                const float xc = corr_ptrs[t][b];
                const __m256i d0 = _mm256_add_epi32(_mm256_madd_epi16(_mm256_maddubs_epi16(w00, x0), ones16),
                                                    _mm256_madd_epi16(_mm256_maddubs_epi16(w01, x1), ones16));
                const __m256i d1 = _mm256_add_epi32(_mm256_madd_epi16(_mm256_maddubs_epi16(w10, x0), ones16),
                                                    _mm256_madd_epi16(_mm256_maddubs_epi16(w11, x1), ones16));
                const __m256i d2 = _mm256_add_epi32(_mm256_madd_epi16(_mm256_maddubs_epi16(w20, x0), ones16),
                                                    _mm256_madd_epi16(_mm256_maddubs_epi16(w21, x1), ones16));
                const __m256i d3 = _mm256_add_epi32(_mm256_madd_epi16(_mm256_maddubs_epi16(w30, x0), ones16),
                                                    _mm256_madd_epi16(_mm256_maddubs_epi16(w31, x1), ones16));
                a0[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d0), _mm256_set1_ps(s0 * xsc), a0[t]);
                a1[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d1), _mm256_set1_ps(s1 * xsc), a1[t]);
                a2[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d2), _mm256_set1_ps(s2 * xsc), a2[t]);
                a3[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d3), _mm256_set1_ps(s3 * xsc), a3[t]);
                c0[t] += s0 * xc; c1[t] += s1 * xc; c2[t] += s2 * xc; c3[t] += s3 * xc;
            }
        }
    }

    auto hsum = [](const __m256 v) noexcept -> float {
        const __m128 lo = _mm256_castps256_ps128(v);
        const __m128 hi = _mm256_extractf128_ps(v, 1);
        const __m128 s4 = _mm_add_ps(lo, hi);
        const __m128 s2 = _mm_hadd_ps(s4, s4);
        return _mm_cvtss_f32(_mm_hadd_ps(s2, s2));
    };
    for (uint32_t t = 0; t < Cnt; ++t) {
        out0[t] = hsum(a0[t]) - c0[t];
        out1[t] = hsum(a1[t]) - c1[t];
        out2[t] = hsum(a2[t]) - c2[t];
        out3[t] = hsum(a3[t]) - c3[t];
    }
}

template <uint32_t Cnt>
void htq1_soa_quad_multi_dot_q8_avx2(const uint8_t* q1_0,
                                     const uint16_t* sc_0,
                                     const uint8_t* q1_1,
                                     const uint16_t* sc_1,
                                     const uint8_t* q1_2,
                                     const uint16_t* sc_2,
                                     const uint8_t* q1_3,
                                     const uint16_t* sc_3,
                                     const int8_t* const* q_ptrs,
                                     const float* const* sc_ptrs,
                                     const float* const* corr_ptrs,
                                     size_t nb,
                                     float* out0,
                                     float* out1,
                                     float* out2,
                                     float* out3) noexcept {
    const __m256i ones16 = _mm256_set1_epi16(1);
    const __m256i shuf_mask = _mm256_setr_epi8(
        0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1,
        2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3);
    const __m256i bit_mask = _mm256_set1_epi64x(static_cast<long long>(0x8040201008040201ULL));
    const __m256i v_120 = _mm256_set1_epi8(120);

    __m256 a0[Cnt], a1[Cnt], a2[Cnt], a3[Cnt];
    float c0[Cnt]{}, c1[Cnt]{}, c2[Cnt]{}, c3[Cnt]{};
    for (uint32_t t = 0; t < Cnt; ++t) {
        a0[t] = _mm256_setzero_ps();
        a1[t] = _mm256_setzero_ps();
        a2[t] = _mm256_setzero_ps();
        a3[t] = _mm256_setzero_ps();
    }

    auto dec_q1_pair = [&](const uint8_t* p, __m256i& w_lo, __m256i& w_hi) noexcept {
        uint32_t lo32 = 0u, hi32 = 0u;
        std::memcpy(&lo32, p + 0u, sizeof(lo32));
        std::memcpy(&hi32, p + 4u, sizeof(hi32));
        const __m256i s0 = _mm256_shuffle_epi8(_mm256_set1_epi32(static_cast<int>(lo32)), shuf_mask);
        const __m256i s1 = _mm256_shuffle_epi8(_mm256_set1_epi32(static_cast<int>(hi32)), shuf_mask);
        w_lo = _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(s0, bit_mask), bit_mask), v_120);
        w_hi = _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(s1, bit_mask), bit_mask), v_120);
    };

    for (size_t b = 0; b < nb; ++b) {
        if ((b & 7u) == 0u && b + 8u < nb) {
            _mm_prefetch(reinterpret_cast<const char*>(q1_0 + (b + 8u) * 8u), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(q1_1 + (b + 8u) * 8u), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(q1_2 + (b + 8u) * 8u), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(q1_3 + (b + 8u) * 8u), _MM_HINT_T0);
        }
        const float s0 = fp16_to_f32_fast(sc_0[b]);
        const float s1 = fp16_to_f32_fast(sc_1[b]);
        const float s2 = fp16_to_f32_fast(sc_2[b]);
        const float s3 = fp16_to_f32_fast(sc_3[b]);
        const size_t x_off = b * 64u;
        if constexpr (Cnt == 1u) {
            const int8_t* xp = q_ptrs[0] + x_off;
            const __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xp + 0u));
            const __m256i x1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xp + 32u));
            const float xsc = sc_ptrs[0][b];
            const float xc = corr_ptrs[0][b];
            auto dot_one = [&](const uint8_t* q1_p, float sc_r, __m256& acc, float& c_acc) noexcept {
                __m256i w_lo, w_hi;
                dec_q1_pair(q1_p, w_lo, w_hi);
                const __m256i dp = _mm256_add_epi32(
                    _mm256_madd_epi16(_mm256_maddubs_epi16(w_lo, x0), ones16),
                    _mm256_madd_epi16(_mm256_maddubs_epi16(w_hi, x1), ones16));
                acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(dp), _mm256_set1_ps(sc_r * xsc), acc);
                c_acc += sc_r * xc;
            };
            dot_one(q1_0 + b * 8u, s0, a0[0], c0[0]);
            dot_one(q1_1 + b * 8u, s1, a1[0], c1[0]);
            dot_one(q1_2 + b * 8u, s2, a2[0], c2[0]);
            dot_one(q1_3 + b * 8u, s3, a3[0], c3[0]);
        } else {
            __m256i w00, w01, w10, w11, w20, w21, w30, w31;
            dec_q1_pair(q1_0 + b * 8u, w00, w01);
            dec_q1_pair(q1_1 + b * 8u, w10, w11);
            dec_q1_pair(q1_2 + b * 8u, w20, w21);
            dec_q1_pair(q1_3 + b * 8u, w30, w31);

            for (uint32_t t = 0; t < Cnt; ++t) {
                const int8_t* xp = q_ptrs[t] + x_off;
                const __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xp + 0u));
                const __m256i x1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xp + 32u));
                const float xsc = sc_ptrs[t][b];
                const float xc = corr_ptrs[t][b];
                const __m256i d0 = _mm256_add_epi32(_mm256_madd_epi16(_mm256_maddubs_epi16(w00, x0), ones16),
                                                    _mm256_madd_epi16(_mm256_maddubs_epi16(w01, x1), ones16));
                const __m256i d1 = _mm256_add_epi32(_mm256_madd_epi16(_mm256_maddubs_epi16(w10, x0), ones16),
                                                    _mm256_madd_epi16(_mm256_maddubs_epi16(w11, x1), ones16));
                const __m256i d2 = _mm256_add_epi32(_mm256_madd_epi16(_mm256_maddubs_epi16(w20, x0), ones16),
                                                    _mm256_madd_epi16(_mm256_maddubs_epi16(w21, x1), ones16));
                const __m256i d3 = _mm256_add_epi32(_mm256_madd_epi16(_mm256_maddubs_epi16(w30, x0), ones16),
                                                    _mm256_madd_epi16(_mm256_maddubs_epi16(w31, x1), ones16));
                a0[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d0), _mm256_set1_ps(s0 * xsc), a0[t]);
                a1[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d1), _mm256_set1_ps(s1 * xsc), a1[t]);
                a2[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d2), _mm256_set1_ps(s2 * xsc), a2[t]);
                a3[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d3), _mm256_set1_ps(s3 * xsc), a3[t]);
                c0[t] += s0 * xc; c1[t] += s1 * xc; c2[t] += s2 * xc; c3[t] += s3 * xc;
            }
        }
    }

    auto hsum = [](const __m256 v) noexcept -> float {
        const __m128 lo = _mm256_castps256_ps128(v);
        const __m128 hi = _mm256_extractf128_ps(v, 1);
        const __m128 s4 = _mm_add_ps(lo, hi);
        const __m128 s2 = _mm_hadd_ps(s4, s4);
        return _mm_cvtss_f32(_mm_hadd_ps(s2, s2));
    };
    for (uint32_t t = 0; t < Cnt; ++t) {
        out0[t] = hsum(a0[t]) - c0[t];
        out1[t] = hsum(a1[t]) - c1[t];
        out2[t] = hsum(a2[t]) - c2[t];
        out3[t] = hsum(a3[t]) - c3[t];
    }
}

template <uint32_t Cnt>
void q8_64_multi_dot_avx2(const int8_t* w_q8,
                          const float* w_sc,
                          const int8_t* const* x_q8,
                          const float* const* x_sc,
                          size_t nb,
                          float* out_dots) noexcept {
    const __m256i ones16 = _mm256_set1_epi16(1);
    __m256 acc_f[Cnt];
    for (uint32_t t = 0; t < Cnt; ++t) acc_f[t] = _mm256_setzero_ps();

    for (size_t b = 0; b < nb; ++b) {
        const __m256i w0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w_q8 + b * 64u + 0u));
        const __m256i w1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w_q8 + b * 64u + 32u));
        const __m256i wa0 = _mm256_abs_epi8(w0);
        const __m256i wa1 = _mm256_abs_epi8(w1);
        const float ws = w_sc[b];
        const size_t x_off = b * 64u;

        for (uint32_t t = 0; t < Cnt; ++t) {
            const int8_t* xp = x_q8[t] + x_off;
            const __m256i x0 = _mm256_sign_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(xp + 0u)), w0);
            const __m256i x1 = _mm256_sign_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(xp + 32u)), w1);
            const __m256i p0 = _mm256_madd_epi16(_mm256_maddubs_epi16(wa0, x0), ones16);
            const __m256i p1 = _mm256_madd_epi16(_mm256_maddubs_epi16(wa1, x1), ones16);
            acc_f[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_add_epi32(p0, p1)),
                                       _mm256_set1_ps(ws * x_sc[t][b]), acc_f[t]);
        }
    }

    for (uint32_t t = 0; t < Cnt; ++t) {
        const __m128 lo = _mm256_castps256_ps128(acc_f[t]);
        const __m128 hi = _mm256_extractf128_ps(acc_f[t], 1);
        const __m128 s4 = _mm_add_ps(lo, hi);
        const __m128 s2 = _mm_hadd_ps(s4, s4);
        const __m128 s1 = _mm_hadd_ps(s2, s2);
        out_dots[t] = _mm_cvtss_f32(s1);
    }
}

template <uint32_t Cnt>
void q8_64_multi_dot_2r_avx2(const int8_t* w0_q8,
                             const float* w0_sc,
                             const int8_t* w1_q8,
                             const float* w1_sc,
                             const int8_t* const* x_q8,
                             const float* const* x_sc,
                             size_t nb,
                             float* out0,
                             float* out1) noexcept {
    const __m256i ones16 = _mm256_set1_epi16(1);
    __m256 acc0[Cnt];
    __m256 acc1[Cnt];
    for (uint32_t t = 0; t < Cnt; ++t) {
        acc0[t] = _mm256_setzero_ps();
        acc1[t] = _mm256_setzero_ps();
    }

    for (size_t b = 0; b < nb; ++b) {
        const float ws0 = w0_sc[b];
        const float ws1 = w1_sc[b];
        const size_t off = b * 64u;
        const __m256i w0_lo = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w0_q8 + off + 0u));
        const __m256i w0_hi = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w0_q8 + off + 32u));
        const __m256i w1_lo = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w1_q8 + off + 0u));
        const __m256i w1_hi = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w1_q8 + off + 32u));
        const __m256i wa0_lo = _mm256_abs_epi8(w0_lo);
        const __m256i wa0_hi = _mm256_abs_epi8(w0_hi);
        const __m256i wa1_lo = _mm256_abs_epi8(w1_lo);
        const __m256i wa1_hi = _mm256_abs_epi8(w1_hi);

        for (uint32_t t = 0; t < Cnt; ++t) {
            const int8_t* xp = x_q8[t] + off;
            const __m256i xv0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xp + 0u));
            const __m256i xv1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xp + 32u));
            const __m256i p0_0 = _mm256_madd_epi16(_mm256_maddubs_epi16(wa0_lo, _mm256_sign_epi8(xv0, w0_lo)), ones16);
            const __m256i p0_1 = _mm256_madd_epi16(_mm256_maddubs_epi16(wa0_hi, _mm256_sign_epi8(xv1, w0_hi)), ones16);
            const __m256i p1_0 = _mm256_madd_epi16(_mm256_maddubs_epi16(wa1_lo, _mm256_sign_epi8(xv0, w1_lo)), ones16);
            const __m256i p1_1 = _mm256_madd_epi16(_mm256_maddubs_epi16(wa1_hi, _mm256_sign_epi8(xv1, w1_hi)), ones16);
            const float xsc = x_sc[t][b];
            acc0[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_add_epi32(p0_0, p0_1)),
                                      _mm256_set1_ps(ws0 * xsc), acc0[t]);
            acc1[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_add_epi32(p1_0, p1_1)),
                                      _mm256_set1_ps(ws1 * xsc), acc1[t]);
        }
    }

    for (uint32_t t = 0; t < Cnt; ++t) {
        auto hsum = [](const __m256 v) noexcept -> float {
            const __m128 lo = _mm256_castps256_ps128(v);
            const __m128 hi = _mm256_extractf128_ps(v, 1);
            const __m128 s4 = _mm_add_ps(lo, hi);
            const __m128 s2 = _mm_hadd_ps(s4, s4);
            return _mm_cvtss_f32(_mm_hadd_ps(s2, s2));
        };
        out0[t] = hsum(acc0[t]);
        out1[t] = hsum(acc1[t]);
    }
}

template <uint32_t Cnt>
void q4_64_multi_dot_avx2(const uint8_t* w_q4,
                          const float* w_sc,
                          const int8_t* const* x_q8,
                          const float* const* x_sc,
                          const float* const* x_corr,
                          size_t nb,
                          float* out_dots) noexcept {
    const __m256i ones16 = _mm256_set1_epi16(1);
    const __m256i v_0f = _mm256_set1_epi8(0x0F);
    __m256 acc_f[Cnt];
    double corr[Cnt]{};
    for (uint32_t t = 0; t < Cnt; ++t) acc_f[t] = _mm256_setzero_ps();

    for (size_t b = 0; b < nb; ++b) {
        if ((b & 1u) == 0u && b + 4u < nb) {
            _mm_prefetch(reinterpret_cast<const char*>(w_q4 + (b + 4u) * 32u), _MM_HINT_T0);
        }
        const __m256i p = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w_q4 + b * 32u));
        const __m256i w0 = _mm256_and_si256(p, v_0f);
        const __m256i w1 = _mm256_and_si256(_mm256_srli_epi16(p, 4), v_0f);
        const float ws = w_sc[b];
        const size_t x_off = b * 64u;

        for (uint32_t t = 0; t < Cnt; ++t) {
            const int8_t* xp = x_q8[t] + x_off;
            const __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xp + 0u));
            const __m256i x1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xp + 32u));
            const __m256i p0 = _mm256_madd_epi16(_mm256_maddubs_epi16(w0, x0), ones16);
            const __m256i p1 = _mm256_madd_epi16(_mm256_maddubs_epi16(w1, x1), ones16);
            acc_f[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_add_epi32(p0, p1)),
                                       _mm256_set1_ps(ws * x_sc[t][b]), acc_f[t]);
            corr[t] += static_cast<double>(ws) * (static_cast<double>(x_corr[t][b]) * 0.0625);
        }
    }

    for (uint32_t t = 0; t < Cnt; ++t) {
        const __m128 lo = _mm256_castps256_ps128(acc_f[t]);
        const __m128 hi = _mm256_extractf128_ps(acc_f[t], 1);
        const __m128 s4 = _mm_add_ps(lo, hi);
        const __m128 s2 = _mm_hadd_ps(s4, s4);
        const __m128 s1 = _mm_hadd_ps(s2, s2);
        out_dots[t] = _mm_cvtss_f32(s1) - static_cast<float>(corr[t]);
    }
}

template <uint32_t Cnt>
void q4_64_multi_dot_2r_avx2(const uint8_t* w0_q4,
                             const float* w0_sc,
                             const uint8_t* w1_q4,
                             const float* w1_sc,
                             const int8_t* const* x_q8,
                             const float* const* x_sc,
                             const float* const* x_corr,
                             size_t nb,
                             float* out0,
                             float* out1) noexcept {
    const __m256i ones16 = _mm256_set1_epi16(1);
    const __m256i v_0f = _mm256_set1_epi8(0x0F);
    __m256 acc0[Cnt];
    __m256 acc1[Cnt];
    double corr0[Cnt]{};
    double corr1[Cnt]{};
    for (uint32_t t = 0; t < Cnt; ++t) {
        acc0[t] = _mm256_setzero_ps();
        acc1[t] = _mm256_setzero_ps();
    }

    for (size_t b = 0; b < nb; ++b) {
        if ((b & 1u) == 0u && b + 4u < nb) {
            _mm_prefetch(reinterpret_cast<const char*>(w0_q4 + (b + 4u) * 32u), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(w1_q4 + (b + 4u) * 32u), _MM_HINT_T0);
        }
        const float ws0 = w0_sc[b];
        const float ws1 = w1_sc[b];
        const __m256i p0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w0_q4 + b * 32u));
        const __m256i w0_lo = _mm256_and_si256(p0, v_0f);
        const __m256i w0_hi = _mm256_and_si256(_mm256_srli_epi16(p0, 4), v_0f);
        const __m256i p1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w1_q4 + b * 32u));
        const __m256i w1_lo = _mm256_and_si256(p1, v_0f);
        const __m256i w1_hi = _mm256_and_si256(_mm256_srli_epi16(p1, 4), v_0f);

        const size_t x_off = b * 64u;
        for (uint32_t t = 0; t < Cnt; ++t) {
            const int8_t* xp = x_q8[t] + x_off;
            const __m256i xv0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xp + 0u));
            const __m256i xv1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xp + 32u));
            const __m256i dp0 = _mm256_add_epi32(
                _mm256_madd_epi16(_mm256_maddubs_epi16(w0_lo, xv0), ones16),
                _mm256_madd_epi16(_mm256_maddubs_epi16(w0_hi, xv1), ones16));
            const __m256i dp1 = _mm256_add_epi32(
                _mm256_madd_epi16(_mm256_maddubs_epi16(w1_lo, xv0), ones16),
                _mm256_madd_epi16(_mm256_maddubs_epi16(w1_hi, xv1), ones16));
            const float xsc = x_sc[t][b];
            const double xc = static_cast<double>(x_corr[t][b]) * 0.0625;
            acc0[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(dp0), _mm256_set1_ps(ws0 * xsc), acc0[t]);
            acc1[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(dp1), _mm256_set1_ps(ws1 * xsc), acc1[t]);
            corr0[t] += static_cast<double>(ws0) * xc;
            corr1[t] += static_cast<double>(ws1) * xc;
        }
    }

    auto hsum = [](const __m256 v) noexcept -> float {
        const __m128 lo = _mm256_castps256_ps128(v);
        const __m128 hi = _mm256_extractf128_ps(v, 1);
        const __m128 s4 = _mm_add_ps(lo, hi);
        const __m128 s2 = _mm_hadd_ps(s4, s4);
        return _mm_cvtss_f32(_mm_hadd_ps(s2, s2));
    };
    for (uint32_t t = 0; t < Cnt; ++t) {
        out0[t] = hsum(acc0[t]) - static_cast<float>(corr0[t]);
        out1[t] = hsum(acc1[t]) - static_cast<float>(corr1[t]);
    }
}
#endif

void htq2_soa_multi_dot_q8(const uint8_t* q2_row,
                           const uint16_t* sc_row,
                           const int8_t* const* q_ptrs,
                           const float* const* sc_ptrs,
                           const float* const* corr_ptrs,
                           uint32_t cnt,
                           size_t nb,
                           float* out_dots,
                           bool use_vnni) noexcept {
    if (use_vnni) {
        detail::htq2_soa_multi_dot_q8_avx512(q2_row, sc_row, q_ptrs, sc_ptrs, corr_ptrs, cnt, nb, out_dots);
        return;
    }
#if defined(__AVX2__)
    switch (cnt) {
        case 1u: htq2_soa_multi_dot_q8_avx2<1u>(q2_row, sc_row, q_ptrs, sc_ptrs, corr_ptrs, nb, out_dots); return;
        case 2u: htq2_soa_multi_dot_q8_avx2<2u>(q2_row, sc_row, q_ptrs, sc_ptrs, corr_ptrs, nb, out_dots); return;
        case 3u: htq2_soa_multi_dot_q8_avx2<3u>(q2_row, sc_row, q_ptrs, sc_ptrs, corr_ptrs, nb, out_dots); return;
        case 4u: htq2_soa_multi_dot_q8_avx2<4u>(q2_row, sc_row, q_ptrs, sc_ptrs, corr_ptrs, nb, out_dots); return;
        case 5u: htq2_soa_multi_dot_q8_avx2<5u>(q2_row, sc_row, q_ptrs, sc_ptrs, corr_ptrs, nb, out_dots); return;
        case 6u: htq2_soa_multi_dot_q8_avx2<6u>(q2_row, sc_row, q_ptrs, sc_ptrs, corr_ptrs, nb, out_dots); return;
        case 7u: htq2_soa_multi_dot_q8_avx2<7u>(q2_row, sc_row, q_ptrs, sc_ptrs, corr_ptrs, nb, out_dots); return;
        case 8u: htq2_soa_multi_dot_q8_avx2<8u>(q2_row, sc_row, q_ptrs, sc_ptrs, corr_ptrs, nb, out_dots); return;
        default: break;
    }
#endif
    (void)corr_ptrs;
    static constexpr int32_t kWs[4] = {-60, -18, 18, 60};
    for (uint32_t t = 0; t < cnt; ++t) out_dots[t] = 0.0f;
    for (size_t b = 0; b < nb; ++b) {
        const float wsc = fp16_to_f32_fast(sc_row[b]);
        const uint8_t* q2 = q2_row + b * 16u;
        const size_t x_off = b * 64u;
        int32_t bsum[8]{};
        for (size_t g = 0; g < 16u; ++g) {
            const uint8_t pk = q2[g];
            const int32_t w0 = kWs[(pk >> 0) & 3u];
            const int32_t w1 = kWs[(pk >> 2) & 3u];
            const int32_t w2 = kWs[(pk >> 4) & 3u];
            const int32_t w3 = kWs[(pk >> 6) & 3u];
            for (uint32_t t = 0; t < cnt; ++t) {
                const int8_t* xt = q_ptrs[t] + x_off;
                bsum[t] += w0 * xt[0 + g] + w1 * xt[16 + g] + w2 * xt[32 + g] + w3 * xt[48 + g];
            }
        }
        for (uint32_t t = 0; t < cnt; ++t) {
            out_dots[t] += (wsc * sc_ptrs[t][b]) * static_cast<float>(bsum[t]);
        }
    }
}

void htq2_soa_dual_multi_dot_q8(const uint8_t* g_q2,
                                const uint16_t* g_sc,
                                const uint8_t* u_q2,
                                const uint16_t* u_sc,
                                const int8_t* const* q_ptrs,
                                const float* const* sc_ptrs,
                                const float* const* corr_ptrs,
                                uint32_t cnt,
                                size_t nb,
                                float* out_g,
                                float* out_u,
                                bool use_vnni) noexcept {
    if (use_vnni) {
        detail::htq2_soa_dual_multi_dot_q8_avx512(
            g_q2, g_sc, u_q2, u_sc, q_ptrs, sc_ptrs, corr_ptrs, cnt, nb, out_g, out_u);
        return;
    }
#if defined(__AVX2__)
    switch (cnt) {
        case 1u: htq2_soa_dual_multi_dot_q8_avx2<1u>(g_q2, g_sc, u_q2, u_sc, q_ptrs, sc_ptrs, corr_ptrs, nb, out_g, out_u); return;
        case 2u: htq2_soa_dual_multi_dot_q8_avx2<2u>(g_q2, g_sc, u_q2, u_sc, q_ptrs, sc_ptrs, corr_ptrs, nb, out_g, out_u); return;
        case 3u: htq2_soa_dual_multi_dot_q8_avx2<3u>(g_q2, g_sc, u_q2, u_sc, q_ptrs, sc_ptrs, corr_ptrs, nb, out_g, out_u); return;
        case 4u: htq2_soa_dual_multi_dot_q8_avx2<4u>(g_q2, g_sc, u_q2, u_sc, q_ptrs, sc_ptrs, corr_ptrs, nb, out_g, out_u); return;
        case 5u: htq2_soa_dual_multi_dot_q8_avx2<5u>(g_q2, g_sc, u_q2, u_sc, q_ptrs, sc_ptrs, corr_ptrs, nb, out_g, out_u); return;
        case 6u: htq2_soa_dual_multi_dot_q8_avx2<6u>(g_q2, g_sc, u_q2, u_sc, q_ptrs, sc_ptrs, corr_ptrs, nb, out_g, out_u); return;
        case 7u: htq2_soa_dual_multi_dot_q8_avx2<7u>(g_q2, g_sc, u_q2, u_sc, q_ptrs, sc_ptrs, corr_ptrs, nb, out_g, out_u); return;
        case 8u: htq2_soa_dual_multi_dot_q8_avx2<8u>(g_q2, g_sc, u_q2, u_sc, q_ptrs, sc_ptrs, corr_ptrs, nb, out_g, out_u); return;
        default: break;
    }
#endif
    htq2_soa_multi_dot_q8(g_q2, g_sc, q_ptrs, sc_ptrs, corr_ptrs, cnt, nb, out_g, false);
    htq2_soa_multi_dot_q8(u_q2, u_sc, q_ptrs, sc_ptrs, corr_ptrs, cnt, nb, out_u, false);
}

void htq1_soa_multi_dot_q8(const uint8_t* q1_row,
                           const uint16_t* sc_row,
                           const int8_t* const* q_ptrs,
                           const float* const* sc_ptrs,
                           const float* const* corr_ptrs,
                           uint32_t cnt,
                           size_t nb,
                           float* out_dots,
                           bool use_vnni,
                           bool force_scalar = false) noexcept {
    if (!force_scalar) {
        if (use_vnni) {
            detail::htq1_soa_multi_dot_q8_avx512(q1_row, sc_row, q_ptrs, sc_ptrs, corr_ptrs, cnt, nb, out_dots);
            return;
        }
#if defined(__AVX2__)
        switch (cnt) {
            case 1u: htq1_soa_multi_dot_q8_avx2<1u>(q1_row, sc_row, q_ptrs, sc_ptrs, corr_ptrs, nb, out_dots); return;
            case 2u: htq1_soa_multi_dot_q8_avx2<2u>(q1_row, sc_row, q_ptrs, sc_ptrs, corr_ptrs, nb, out_dots); return;
            case 3u: htq1_soa_multi_dot_q8_avx2<3u>(q1_row, sc_row, q_ptrs, sc_ptrs, corr_ptrs, nb, out_dots); return;
            case 4u: htq1_soa_multi_dot_q8_avx2<4u>(q1_row, sc_row, q_ptrs, sc_ptrs, corr_ptrs, nb, out_dots); return;
            case 5u: htq1_soa_multi_dot_q8_avx2<5u>(q1_row, sc_row, q_ptrs, sc_ptrs, corr_ptrs, nb, out_dots); return;
            case 6u: htq1_soa_multi_dot_q8_avx2<6u>(q1_row, sc_row, q_ptrs, sc_ptrs, corr_ptrs, nb, out_dots); return;
            case 7u: htq1_soa_multi_dot_q8_avx2<7u>(q1_row, sc_row, q_ptrs, sc_ptrs, corr_ptrs, nb, out_dots); return;
            case 8u: htq1_soa_multi_dot_q8_avx2<8u>(q1_row, sc_row, q_ptrs, sc_ptrs, corr_ptrs, nb, out_dots); return;
            default: break;
        }
#endif
    }
    (void)corr_ptrs;
    for (uint32_t t = 0; t < cnt; ++t) out_dots[t] = 0.0f;
    for (size_t b = 0; b < nb; ++b) {
        const float wsc = fp16_to_f32_fast(sc_row[b]);
        uint64_t m64 = 0ull;
        std::memcpy(&m64, q1_row + b * 8u, sizeof(m64));
        const size_t x_off = b * 64u;
        int32_t bsum[8]{};
        for (size_t idx = 0u; idx < 64u; ++idx) {
            const int32_t w = ((m64 >> idx) & 1ull) ? 60 : -60;
            for (uint32_t t = 0; t < cnt; ++t) {
                bsum[t] += w * static_cast<int32_t>(q_ptrs[t][x_off + idx]);
            }
        }
        for (uint32_t t = 0; t < cnt; ++t) {
            out_dots[t] += (wsc * sc_ptrs[t][b]) * static_cast<float>(bsum[t]);
        }
    }
}

void htq1_soa_dual_multi_dot_q8(const uint8_t* g_q1,
                                const uint16_t* g_sc,
                                const uint8_t* u_q1,
                                const uint16_t* u_sc,
                                const int8_t* const* q_ptrs,
                                const float* const* sc_ptrs,
                                const float* const* corr_ptrs,
                                uint32_t cnt,
                                size_t nb,
                                float* out_g,
                                float* out_u,
                                bool use_vnni,
                                bool force_scalar = false) noexcept {
    if (!force_scalar) {
        if (use_vnni) {
            detail::htq1_soa_dual_multi_dot_q8_avx512(
                g_q1, g_sc, u_q1, u_sc, q_ptrs, sc_ptrs, corr_ptrs, cnt, nb, out_g, out_u);
            return;
        }
#if defined(__AVX2__)
        switch (cnt) {
            case 1u: htq1_soa_dual_multi_dot_q8_avx2<1u>(g_q1, g_sc, u_q1, u_sc, q_ptrs, sc_ptrs, corr_ptrs, nb, out_g, out_u); return;
            case 2u: htq1_soa_dual_multi_dot_q8_avx2<2u>(g_q1, g_sc, u_q1, u_sc, q_ptrs, sc_ptrs, corr_ptrs, nb, out_g, out_u); return;
            case 3u: htq1_soa_dual_multi_dot_q8_avx2<3u>(g_q1, g_sc, u_q1, u_sc, q_ptrs, sc_ptrs, corr_ptrs, nb, out_g, out_u); return;
            case 4u: htq1_soa_dual_multi_dot_q8_avx2<4u>(g_q1, g_sc, u_q1, u_sc, q_ptrs, sc_ptrs, corr_ptrs, nb, out_g, out_u); return;
            case 5u: htq1_soa_dual_multi_dot_q8_avx2<5u>(g_q1, g_sc, u_q1, u_sc, q_ptrs, sc_ptrs, corr_ptrs, nb, out_g, out_u); return;
            case 6u: htq1_soa_dual_multi_dot_q8_avx2<6u>(g_q1, g_sc, u_q1, u_sc, q_ptrs, sc_ptrs, corr_ptrs, nb, out_g, out_u); return;
            case 7u: htq1_soa_dual_multi_dot_q8_avx2<7u>(g_q1, g_sc, u_q1, u_sc, q_ptrs, sc_ptrs, corr_ptrs, nb, out_g, out_u); return;
            case 8u: htq1_soa_dual_multi_dot_q8_avx2<8u>(g_q1, g_sc, u_q1, u_sc, q_ptrs, sc_ptrs, corr_ptrs, nb, out_g, out_u); return;
            default: break;
        }
#endif
    }
    htq1_soa_multi_dot_q8(g_q1, g_sc, q_ptrs, sc_ptrs, corr_ptrs, cnt, nb, out_g, false, force_scalar);
    htq1_soa_multi_dot_q8(u_q1, u_sc, q_ptrs, sc_ptrs, corr_ptrs, cnt, nb, out_u, false, force_scalar);
}

void htq2_soa_quad_multi_dot_q8(const uint8_t* q2_0,
                                const uint16_t* sc_0,
                                const uint8_t* q2_1,
                                const uint16_t* sc_1,
                                const uint8_t* q2_2,
                                const uint16_t* sc_2,
                                const uint8_t* q2_3,
                                const uint16_t* sc_3,
                                const int8_t* const* q_ptrs,
                                const float* const* sc_ptrs,
                                const float* const* corr_ptrs,
                                uint32_t cnt,
                                size_t nb,
                                float* out0,
                                float* out1,
                                float* out2,
                                float* out3,
                                bool use_vnni) noexcept {
    if (use_vnni && cnt <= 4u) {
        detail::htq2_soa_quad_multi_dot_q8_avx512(
            q2_0, sc_0, q2_1, sc_1, q2_2, sc_2, q2_3, sc_3,
            q_ptrs, sc_ptrs, corr_ptrs, cnt, nb, out0, out1, out2, out3);
        return;
    }
#if defined(__AVX2__)
    switch (cnt) {
        case 1u: htq2_soa_quad_multi_dot_q8_avx2<1u>(q2_0, sc_0, q2_1, sc_1, q2_2, sc_2, q2_3, sc_3, q_ptrs, sc_ptrs, corr_ptrs, nb, out0, out1, out2, out3); return;
        case 2u: htq2_soa_quad_multi_dot_q8_avx2<2u>(q2_0, sc_0, q2_1, sc_1, q2_2, sc_2, q2_3, sc_3, q_ptrs, sc_ptrs, corr_ptrs, nb, out0, out1, out2, out3); return;
        case 3u: htq2_soa_quad_multi_dot_q8_avx2<3u>(q2_0, sc_0, q2_1, sc_1, q2_2, sc_2, q2_3, sc_3, q_ptrs, sc_ptrs, corr_ptrs, nb, out0, out1, out2, out3); return;
        case 4u: htq2_soa_quad_multi_dot_q8_avx2<4u>(q2_0, sc_0, q2_1, sc_1, q2_2, sc_2, q2_3, sc_3, q_ptrs, sc_ptrs, corr_ptrs, nb, out0, out1, out2, out3); return;
        default: break;
    }
#endif
    htq2_soa_dual_multi_dot_q8(q2_0, sc_0, q2_1, sc_1, q_ptrs, sc_ptrs, corr_ptrs, cnt, nb, out0, out1, use_vnni);
    htq2_soa_dual_multi_dot_q8(q2_2, sc_2, q2_3, sc_3, q_ptrs, sc_ptrs, corr_ptrs, cnt, nb, out2, out3, use_vnni);
}

void htq1_soa_quad_multi_dot_q8(const uint8_t* q1_0,
                                const uint16_t* sc_0,
                                const uint8_t* q1_1,
                                const uint16_t* sc_1,
                                const uint8_t* q1_2,
                                const uint16_t* sc_2,
                                const uint8_t* q1_3,
                                const uint16_t* sc_3,
                                const int8_t* const* q_ptrs,
                                const float* const* sc_ptrs,
                                const float* const* corr_ptrs,
                                uint32_t cnt,
                                size_t nb,
                                float* out0,
                                float* out1,
                                float* out2,
                                float* out3,
                                bool use_vnni) noexcept {
    if (use_vnni && cnt <= 4u) {
        detail::htq1_soa_quad_multi_dot_q8_avx512(
            q1_0, sc_0, q1_1, sc_1, q1_2, sc_2, q1_3, sc_3,
            q_ptrs, sc_ptrs, corr_ptrs, cnt, nb, out0, out1, out2, out3);
        return;
    }
#if defined(__AVX2__)
    switch (cnt) {
        case 1u: htq1_soa_quad_multi_dot_q8_avx2<1u>(q1_0, sc_0, q1_1, sc_1, q1_2, sc_2, q1_3, sc_3, q_ptrs, sc_ptrs, corr_ptrs, nb, out0, out1, out2, out3); return;
        case 2u: htq1_soa_quad_multi_dot_q8_avx2<2u>(q1_0, sc_0, q1_1, sc_1, q1_2, sc_2, q1_3, sc_3, q_ptrs, sc_ptrs, corr_ptrs, nb, out0, out1, out2, out3); return;
        case 3u: htq1_soa_quad_multi_dot_q8_avx2<3u>(q1_0, sc_0, q1_1, sc_1, q1_2, sc_2, q1_3, sc_3, q_ptrs, sc_ptrs, corr_ptrs, nb, out0, out1, out2, out3); return;
        case 4u: htq1_soa_quad_multi_dot_q8_avx2<4u>(q1_0, sc_0, q1_1, sc_1, q1_2, sc_2, q1_3, sc_3, q_ptrs, sc_ptrs, corr_ptrs, nb, out0, out1, out2, out3); return;
        default: break;
    }
#endif
    htq1_soa_dual_multi_dot_q8(q1_0, sc_0, q1_1, sc_1, q_ptrs, sc_ptrs, corr_ptrs, cnt, nb, out0, out1, use_vnni);
    htq1_soa_dual_multi_dot_q8(q1_2, sc_2, q1_3, sc_3, q_ptrs, sc_ptrs, corr_ptrs, cnt, nb, out2, out3, use_vnni);
}

void q8_64_multi_dot(const int8_t* w_q8,
                     const float* w_sc,
                     const int8_t* const* x_q8,
                     const float* const* x_sc,
                     const float* const* x_corr,
                     uint32_t cnt,
                     size_t nb,
                     float* out_dots,
                     bool use_vnni) noexcept {
    if (use_vnni) {
        detail::q8_64_multi_dot_avx512(w_q8, w_sc, x_q8, x_sc, x_corr, cnt, nb, out_dots);
        return;
    }
    (void)x_corr;
#if defined(__AVX2__)
    switch (cnt) {
        case 1u: q8_64_multi_dot_avx2<1u>(w_q8, w_sc, x_q8, x_sc, nb, out_dots); return;
        case 2u: q8_64_multi_dot_avx2<2u>(w_q8, w_sc, x_q8, x_sc, nb, out_dots); return;
        case 3u: q8_64_multi_dot_avx2<3u>(w_q8, w_sc, x_q8, x_sc, nb, out_dots); return;
        case 4u: q8_64_multi_dot_avx2<4u>(w_q8, w_sc, x_q8, x_sc, nb, out_dots); return;
        case 5u: q8_64_multi_dot_avx2<5u>(w_q8, w_sc, x_q8, x_sc, nb, out_dots); return;
        default: break;
    }
#endif
    for (uint32_t t = 0; t < cnt; ++t) out_dots[t] = 0.0f;
    for (size_t b = 0; b < nb; ++b) {
        const float ws = w_sc[b];
        const int8_t* wb = w_q8 + b * 64u;
        const size_t x_off = b * 64u;
        int32_t bsum[8]{};
        for (size_t j = 0; j < 64u; ++j) {
            const int32_t wv = wb[j];
            for (uint32_t t = 0; t < cnt; ++t) {
                bsum[t] += wv * static_cast<int32_t>(x_q8[t][x_off + j]);
            }
        }
        for (uint32_t t = 0; t < cnt; ++t) {
            out_dots[t] += (ws * x_sc[t][b]) * static_cast<float>(bsum[t]);
        }
    }
}

void q8_64_multi_dot_2r(const int8_t* w0_q8,
                        const float* w0_sc,
                        const int8_t* w1_q8,
                        const float* w1_sc,
                        const int8_t* const* x_q8,
                        const float* const* x_sc,
                        const float* const* x_corr,
                        uint32_t cnt,
                        size_t nb,
                        float* out0,
                        float* out1,
                        bool use_vnni) noexcept {
    if (use_vnni) {
        detail::q8_64_multi_dot_2r_avx512(w0_q8, w0_sc, w1_q8, w1_sc, x_q8, x_sc, x_corr, cnt, nb, out0, out1);
        return;
    }
#if defined(__AVX2__)
    switch (cnt) {
        case 1u: q8_64_multi_dot_2r_avx2<1u>(w0_q8, w0_sc, w1_q8, w1_sc, x_q8, x_sc, nb, out0, out1); return;
        case 2u: q8_64_multi_dot_2r_avx2<2u>(w0_q8, w0_sc, w1_q8, w1_sc, x_q8, x_sc, nb, out0, out1); return;
        case 3u: q8_64_multi_dot_2r_avx2<3u>(w0_q8, w0_sc, w1_q8, w1_sc, x_q8, x_sc, nb, out0, out1); return;
        case 4u: q8_64_multi_dot_2r_avx2<4u>(w0_q8, w0_sc, w1_q8, w1_sc, x_q8, x_sc, nb, out0, out1); return;
        case 5u: q8_64_multi_dot_2r_avx2<5u>(w0_q8, w0_sc, w1_q8, w1_sc, x_q8, x_sc, nb, out0, out1); return;
        default: break;
    }
#endif
    q8_64_multi_dot(w0_q8, w0_sc, x_q8, x_sc, x_corr, cnt, nb, out0, false);
    q8_64_multi_dot(w1_q8, w1_sc, x_q8, x_sc, x_corr, cnt, nb, out1, false);
}

void q4_64_multi_dot(const uint8_t* w_q4,
                     const float* w_sc,
                     const int8_t* const* x_q8,
                     const float* const* x_sc,
                     const float* const* x_corr,
                     uint32_t cnt,
                     size_t nb,
                     float* out_dots,
                     bool use_vnni) noexcept {
    if (use_vnni) {
        detail::q4_64_multi_dot_avx512(w_q4, w_sc, x_q8, x_sc, x_corr, cnt, nb, out_dots);
        return;
    }
#if defined(__AVX2__)
    switch (cnt) {
        case 1u: q4_64_multi_dot_avx2<1u>(w_q4, w_sc, x_q8, x_sc, x_corr, nb, out_dots); return;
        case 2u: q4_64_multi_dot_avx2<2u>(w_q4, w_sc, x_q8, x_sc, x_corr, nb, out_dots); return;
        case 3u: q4_64_multi_dot_avx2<3u>(w_q4, w_sc, x_q8, x_sc, x_corr, nb, out_dots); return;
        case 4u: q4_64_multi_dot_avx2<4u>(w_q4, w_sc, x_q8, x_sc, x_corr, nb, out_dots); return;
        case 5u: q4_64_multi_dot_avx2<5u>(w_q4, w_sc, x_q8, x_sc, x_corr, nb, out_dots); return;
        default: break;
    }
#endif
    for (uint32_t t = 0; t < cnt; ++t) out_dots[t] = 0.0f;
    for (size_t b = 0; b < nb; ++b) {
        const float ws = w_sc[b];
        const uint8_t* wb = w_q4 + b * 32u;
        const size_t x_off = b * 64u;
        int32_t bsum[16]{};
        for (size_t j = 0; j < 32u; ++j) {
            const uint8_t pk = wb[j];
            const int32_t w0 = static_cast<int32_t>(pk & 0x0Fu) - 8;
            const int32_t w1 = static_cast<int32_t>(pk >> 4) - 8;
            for (uint32_t t = 0; t < cnt; ++t) {
                bsum[t] += w0 * static_cast<int32_t>(x_q8[t][x_off + j]) +
                           w1 * static_cast<int32_t>(x_q8[t][x_off + 32u + j]);
            }
        }
        for (uint32_t t = 0; t < cnt; ++t) {
            out_dots[t] += (ws * x_sc[t][b]) * static_cast<float>(bsum[t]);
        }
    }
}

void q4_64_multi_dot_2r(const uint8_t* w0_q4,
                        const float* w0_sc,
                        const uint8_t* w1_q4,
                        const float* w1_sc,
                        const int8_t* const* x_q8,
                        const float* const* x_sc,
                        const float* const* x_corr,
                        uint32_t cnt,
                        size_t nb,
                        float* out0,
                        float* out1,
                        bool use_vnni) noexcept {
    if (use_vnni) {
        detail::q4_64_multi_dot_2r_avx512(w0_q4, w0_sc, w1_q4, w1_sc, x_q8, x_sc, x_corr, cnt, nb, out0, out1);
        return;
    }
#if defined(__AVX2__)
    switch (cnt) {
        case 1u: q4_64_multi_dot_2r_avx2<1u>(w0_q4, w0_sc, w1_q4, w1_sc, x_q8, x_sc, x_corr, nb, out0, out1); return;
        case 2u: q4_64_multi_dot_2r_avx2<2u>(w0_q4, w0_sc, w1_q4, w1_sc, x_q8, x_sc, x_corr, nb, out0, out1); return;
        case 3u: q4_64_multi_dot_2r_avx2<3u>(w0_q4, w0_sc, w1_q4, w1_sc, x_q8, x_sc, x_corr, nb, out0, out1); return;
        case 4u: q4_64_multi_dot_2r_avx2<4u>(w0_q4, w0_sc, w1_q4, w1_sc, x_q8, x_sc, x_corr, nb, out0, out1); return;
        case 5u: q4_64_multi_dot_2r_avx2<5u>(w0_q4, w0_sc, w1_q4, w1_sc, x_q8, x_sc, x_corr, nb, out0, out1); return;
        default: break;
    }
#endif
    q4_64_multi_dot(w0_q4, w0_sc, x_q8, x_sc, x_corr, cnt, nb, out0, false);
    q4_64_multi_dot(w1_q4, w1_sc, x_q8, x_sc, x_corr, cnt, nb, out1, false);
}

#if defined(__AVX512F__)
template <uint32_t Cnt>
void htq2_soa_multi_dot_avx512(const uint8_t* q2_row,
                               const uint16_t* sc_row,
                               const float* const* x_ptrs,
                               size_t nb,
                               float* out_dots) noexcept {
    const __m512 cb = _mm512_set_ps(
        0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f,
        0.0f, 0.0f, 0.0f, 0.0f,
        kHtq2Codebook[3], kHtq2Codebook[2], kHtq2Codebook[1], kHtq2Codebook[0]);
    const __m512i vshift = _mm512_set_epi32(
        30, 28, 26, 24, 22, 20, 18, 16, 14, 12, 10, 8, 6, 4, 2, 0);
    const __m512i vmask3 = _mm512_set1_epi32(3);

    __m512 row_acc[Cnt];
    for (uint32_t t = 0; t < Cnt; ++t) row_acc[t] = _mm512_setzero_ps();

    for (size_t b = 0; b < nb; ++b) {
        const float sc = fp16_to_f32(sc_row[b]);
        const uint8_t* q2 = q2_row + b * 16u;
        const size_t x_off = b * 64u;
        __m512 b_acc[Cnt];
        for (uint32_t t = 0; t < Cnt; ++t) b_acc[t] = _mm512_setzero_ps();

        for (size_t c = 0; c < 4u; ++c) {
            uint32_t pk32 = 0u;
            std::memcpy(&pk32, q2 + c * 4u, 4u);
            const __m512i idx = _mm512_and_epi32(
                _mm512_srlv_epi32(_mm512_set1_epi32(static_cast<int>(pk32)), vshift),
                vmask3);
            const __m512 w = _mm512_permutexvar_ps(idx, cb);
            const size_t el = x_off + c * 16u;
            for (uint32_t t = 0; t < Cnt; ++t) {
                b_acc[t] = _mm512_fmadd_ps(w, _mm512_loadu_ps(x_ptrs[t] + el), b_acc[t]);
            }
        }
        const __m512 vsc = _mm512_set1_ps(sc);
        for (uint32_t t = 0; t < Cnt; ++t) {
            row_acc[t] = _mm512_fmadd_ps(b_acc[t], vsc, row_acc[t]);
        }
    }
    for (uint32_t t = 0; t < Cnt; ++t) {
        out_dots[t] = _mm512_reduce_add_ps(row_acc[t]);
    }
}
#elif defined(__AVX2__)
template <uint32_t Cnt>
void htq2_soa_multi_dot_avx2(const uint8_t* q2_row,
                             const uint16_t* sc_row,
                             const float* const* x_ptrs,
                             size_t nb,
                             float* out_dots) noexcept {
    const __m256 cb = _mm256_setr_ps(
        kHtq2Codebook[0], kHtq2Codebook[1], kHtq2Codebook[2], kHtq2Codebook[3],
        kHtq2Codebook[0], kHtq2Codebook[1], kHtq2Codebook[2], kHtq2Codebook[3]);
    const __m256i vshift0 = _mm256_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14);
    const __m256i vshift1 = _mm256_setr_epi32(16, 18, 20, 22, 24, 26, 28, 30);
    const __m256i vmask3 = _mm256_set1_epi32(3);

    __m256 row_acc[Cnt];
    for (uint32_t t = 0; t < Cnt; ++t) row_acc[t] = _mm256_setzero_ps();

    for (size_t b = 0; b < nb; ++b) {
        const float sc = fp16_to_f32(sc_row[b]);
        const uint8_t* q2 = q2_row + b * 16u;
        const size_t x_off = b * 64u;
        __m256 b_acc[Cnt];
        for (uint32_t t = 0; t < Cnt; ++t) b_acc[t] = _mm256_setzero_ps();

        for (size_t c = 0; c < 4u; ++c) {
            uint32_t pk32 = 0u;
            std::memcpy(&pk32, q2 + c * 4u, 4u);
            const __m256i vpk = _mm256_set1_epi32(static_cast<int>(pk32));
            const __m256 w0 = _mm256_permutevar8x32_ps(cb, _mm256_and_si256(_mm256_srlv_epi32(vpk, vshift0), vmask3));
            const __m256 w1 = _mm256_permutevar8x32_ps(cb, _mm256_and_si256(_mm256_srlv_epi32(vpk, vshift1), vmask3));
            const size_t el = x_off + c * 16u;
            for (uint32_t t = 0; t < Cnt; ++t) {
                const float* xp = x_ptrs[t] + el;
                b_acc[t] = _mm256_fmadd_ps(w0, _mm256_loadu_ps(xp + 0u), b_acc[t]);
                b_acc[t] = _mm256_fmadd_ps(w1, _mm256_loadu_ps(xp + 8u), b_acc[t]);
            }
        }
        const __m256 vsc = _mm256_set1_ps(sc);
        for (uint32_t t = 0; t < Cnt; ++t) {
            row_acc[t] = _mm256_fmadd_ps(b_acc[t], vsc, row_acc[t]);
        }
    }
    for (uint32_t t = 0; t < Cnt; ++t) {
        const __m128 lo = _mm256_castps256_ps128(row_acc[t]);
        const __m128 hi = _mm256_extractf128_ps(row_acc[t], 1);
        const __m128 s4 = _mm_add_ps(lo, hi);
        const __m128 s2 = _mm_hadd_ps(s4, s4);
        const __m128 s1 = _mm_hadd_ps(s2, s2);
        out_dots[t] = _mm_cvtss_f32(s1);
    }
}
#endif

// Evaluates 1..5 tokens simultaneously sharing 1 HTQ2 SoA weight row (zero duplicate weight reads!).
void htq2_soa_multi_dot(const uint8_t* q2_row,
                        const uint16_t* sc_row,
                        const float* const* x_ptrs,
                        uint32_t cnt,
                        size_t K,
                        float* out_dots) noexcept {
    const size_t nb = K / 64u;
#if defined(__AVX512F__)
    switch (cnt) {
        case 1u: htq2_soa_multi_dot_avx512<1u>(q2_row, sc_row, x_ptrs, nb, out_dots); return;
        case 2u: htq2_soa_multi_dot_avx512<2u>(q2_row, sc_row, x_ptrs, nb, out_dots); return;
        case 3u: htq2_soa_multi_dot_avx512<3u>(q2_row, sc_row, x_ptrs, nb, out_dots); return;
        case 4u: htq2_soa_multi_dot_avx512<4u>(q2_row, sc_row, x_ptrs, nb, out_dots); return;
        case 5u: htq2_soa_multi_dot_avx512<5u>(q2_row, sc_row, x_ptrs, nb, out_dots); return;
        default: break;
    }
#elif defined(__AVX2__)
    switch (cnt) {
        case 1u: htq2_soa_multi_dot_avx2<1u>(q2_row, sc_row, x_ptrs, nb, out_dots); return;
        case 2u: htq2_soa_multi_dot_avx2<2u>(q2_row, sc_row, x_ptrs, nb, out_dots); return;
        case 3u: htq2_soa_multi_dot_avx2<3u>(q2_row, sc_row, x_ptrs, nb, out_dots); return;
        case 4u: htq2_soa_multi_dot_avx2<4u>(q2_row, sc_row, x_ptrs, nb, out_dots); return;
        case 5u: htq2_soa_multi_dot_avx2<5u>(q2_row, sc_row, x_ptrs, nb, out_dots); return;
        default: break;
    }
#endif
    for (uint32_t t = 0; t < cnt; ++t) out_dots[t] = 0.0f;
    for (size_t b = 0; b < nb; ++b) {
        const float sc = fp16_to_f32(sc_row[b]);
        const uint8_t* q2 = q2_row + b * 16u;
        const size_t x_off = b * 64u;
        float bsum[8]{};
        for (size_t j = 0; j < 16u; ++j) {
            const uint8_t pk = q2[j];
            const float w0 = kHtq2Codebook[(pk >> 0) & 3u];
            const float w1 = kHtq2Codebook[(pk >> 2) & 3u];
            const float w2 = kHtq2Codebook[(pk >> 4) & 3u];
            const float w3 = kHtq2Codebook[(pk >> 6) & 3u];
            const size_t el = x_off + j * 4u;
            for (uint32_t t = 0; t < cnt; ++t) {
                const float* xt = x_ptrs[t] + el;
                bsum[t] += w0 * xt[0] + w1 * xt[1] + w2 * xt[2] + w3 * xt[3];
            }
        }
        for (uint32_t t = 0; t < cnt; ++t) {
            out_dots[t] += sc * bsum[t];
        }
    }
}

} // namespace

void ds41_mhc_sinkhorn_20(float H[4][4], int iters, float eps) noexcept {
    for (int r = 0; r < 4; ++r) {
        for (int c = 0; c < 4; ++c) {
            H[r][c] = std::fmax(H[r][c], eps);
        }
    }
    for (int it = 0; it < iters; ++it) {
        for (int r = 0; r < 4; ++r) {
            const float s = H[r][0] + H[r][1] + H[r][2] + H[r][3] + eps;
            const float inv = 1.0f / s;
            for (int c = 0; c < 4; ++c) H[r][c] *= inv;
        }
        for (int c = 0; c < 4; ++c) {
            const float s = H[0][c] + H[1][c] + H[2][c] + H[3][c] + eps;
            const float inv = 1.0f / s;
            for (int r = 0; r < 4; ++r) H[r][c] *= inv;
        }
    }
}

void ds41_router_topk(const float* logits,
                      const float* bias,
                      uint32_t n_experts,
                      uint32_t topk,
                      float routed_scale,
                      uint32_t* out_ids,
                      float* out_wts) noexcept {
    constexpr uint32_t kMaxTopK = 16u;
    if (topk == 0u || topk > kMaxTopK || n_experts == 0u) return;
    std::array<float, kMaxTopK> best_biased{};
    std::array<float, kMaxTopK> best_raw{};
    best_biased.fill(-1e30f);
    for (uint32_t k = 0; k < topk; ++k) out_ids[k] = 0u;

    for (uint32_t e = 0; e < n_experts; ++e) {
        const float x = logits[e];
        const float sp = (x > 20.0f) ? x : std::log1pf(std::exp(x));
        const float raw = std::sqrt(sp);
        const float biased = raw + (bias ? bias[e] : 0.0f);

        if (biased > best_biased[topk - 1u]) {
            uint32_t pos = topk - 1u;
            while (pos > 0u && biased > best_biased[pos - 1u]) {
                best_biased[pos] = best_biased[pos - 1u];
                best_raw[pos] = best_raw[pos - 1u];
                out_ids[pos] = out_ids[pos - 1u];
                --pos;
            }
            best_biased[pos] = biased;
            best_raw[pos] = raw;
            out_ids[pos] = e;
        }
    }

    float sum = 0.0f;
    for (uint32_t k = 0; k < topk; ++k) sum += best_raw[k];
    const float inv = (topk > 1u)
        ? ((sum > 1e-12f) ? (routed_scale / sum) : 0.0f)
        : routed_scale;
    for (uint32_t k = 0; k < topk; ++k) {
        out_wts[k] = best_raw[k] * inv;
    }
}

void ds41_router_topk6(const float* logits,
                       const float* bias,
                       uint32_t n_experts,
                       float routed_scale,
                       uint32_t out_ids[6],
                       float out_wts[6]) noexcept {
    ds41_router_topk(logits, bias, n_experts, 6u, routed_scale, out_ids, out_wts);
}

void ds41_bf16_to_f32(const uint16_t* src, float* dst, size_t n) noexcept {
    for (size_t i = 0; i < n; ++i) {
        const uint32_t bits = static_cast<uint32_t>(src[i]) << 16;
        float f = 0.0f;
        std::memcpy(&f, &bits, sizeof(f));
        dst[i] = f;
    }
}

void ds41_f32_to_bf16(const float* src, uint16_t* dst, size_t n) noexcept {
    for (size_t i = 0; i < n; ++i) {
        uint32_t bits = 0u;
        std::memcpy(&bits, &src[i], sizeof(bits));
        const uint32_t lsb = (bits >> 16) & 1u;
        bits += 0x7FFFu + lsb;
        dst[i] = static_cast<uint16_t>(bits >> 16);
    }
}

void ds41_dequant_fp8_e4m3_ue8m0(const uint8_t* w_e4m3,
                                   const uint8_t* sc_e8m0,
                                   float* out,
                                   uint32_t n_cols,
                                   uint32_t block_size) noexcept {
    static const auto kFp8Lut = build_fp8_e4m3fn_lut();
    const uint32_t bs = (block_size == 0u) ? 32u : block_size;
    const uint32_t n_blk = (n_cols + bs - 1u) / bs;
    for (uint32_t b = 0; b < n_blk; ++b) {
        const float sc = ue8m0_to_f32(sc_e8m0[b]);
        const uint32_t start = b * bs;
        const uint32_t end = std::min<uint32_t>(n_cols, start + bs);
        if (sc == 0.0f) {
            for (uint32_t i = start; i < end; ++i) out[i] = 0.0f;
        } else {
            for (uint32_t i = start; i < end; ++i) {
                out[i] = kFp8Lut[w_e4m3[i]] * sc;
            }
        }
    }
}

#if defined(__AVX512F__)
inline __m512 fp8_u8x16_to_f32_avx512(const uint8_t* p) noexcept {
    const __m512i vb = _mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p)));
    const __m512i sign_bit = _mm512_slli_epi32(_mm512_and_si512(vb, _mm512_set1_epi32(0x80)), 24);
    const __m512i abs7 = _mm512_and_si512(vb, _mm512_set1_epi32(0x7F));
    const __m512i norm_i = _mm512_or_si512(
        sign_bit, _mm512_add_epi32(_mm512_slli_epi32(abs7, 20), _mm512_set1_epi32(120 << 23)));
    const __mmask16 m_sub = _mm512_cmpgt_epi32_mask(_mm512_set1_epi32(8), abs7);
    const __m512 sub_pos = _mm512_mul_ps(_mm512_cvtepi32_ps(abs7), _mm512_set1_ps(1.0f / 512.0f));
    const __m512i sub_i = _mm512_or_si512(_mm512_castps_si512(sub_pos), sign_bit);
    const __m512i val_i = _mm512_mask_mov_epi32(norm_i, m_sub, sub_i);
    const __mmask16 m_not_nan = _mm512_cmpneq_epi32_mask(abs7, _mm512_set1_epi32(0x7F));
    return _mm512_castsi512_ps(_mm512_maskz_mov_epi32(m_not_nan, val_i));
}

template <uint32_t Cnt>
void fp8_matvec_row_avx512(const uint8_t* wr,
                           const uint8_t* sr,
                           uint32_t nb,
                           const float* const* x_ptrs,
                           float* out_y) noexcept {
    __m512 row_acc[Cnt];
    for (uint32_t t = 0; t < Cnt; ++t) row_acc[t] = _mm512_setzero_ps();
    for (uint32_t b = 0; b < nb; ++b) {
        const float sc = ue8m0_to_f32(sr[b]);
        if (sc == 0.0f) continue;
        const uint8_t* wb = wr + static_cast<size_t>(b) * 32u;
        const __m512 w0 = fp8_u8x16_to_f32_avx512(wb + 0u);
        const __m512 w1 = fp8_u8x16_to_f32_avx512(wb + 16u);
        const __m512 vsc = _mm512_set1_ps(sc);
        const size_t c_off = static_cast<size_t>(b) * 32u;
        for (uint32_t t = 0; t < Cnt; ++t) {
            const float* xb = x_ptrs[t] + c_off;
            __m512 bsum = _mm512_mul_ps(w0, _mm512_loadu_ps(xb + 0u));
            bsum = _mm512_fmadd_ps(w1, _mm512_loadu_ps(xb + 16u), bsum);
            row_acc[t] = _mm512_fmadd_ps(bsum, vsc, row_acc[t]);
        }
    }
    for (uint32_t t = 0; t < Cnt; ++t) {
        out_y[t] = _mm512_reduce_add_ps(row_acc[t]);
    }
}

template <uint32_t Cnt>
void bf16_matvec_row_avx512(const uint16_t* wr,
                            uint32_t cols,
                            const float* const* x_ptrs,
                            float* out_y) noexcept {
    __m512 row_acc[Cnt];
    for (uint32_t t = 0; t < Cnt; ++t) row_acc[t] = _mm512_setzero_ps();
    for (uint32_t c = 0; c < cols; c += 16u) {
        const __m512i w16 = _mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(wr + c)));
        const __m512 w = _mm512_castsi512_ps(_mm512_slli_epi32(w16, 16));
        for (uint32_t t = 0; t < Cnt; ++t) {
            row_acc[t] = _mm512_fmadd_ps(w, _mm512_loadu_ps(x_ptrs[t] + c), row_acc[t]);
        }
    }
    for (uint32_t t = 0; t < Cnt; ++t) {
        out_y[t] = _mm512_reduce_add_ps(row_acc[t]);
    }
}

template <uint32_t Cnt>
void f32_matvec_row_avx512(const float* wr,
                           uint32_t cols,
                           const float* const* x_ptrs,
                           float* out_y) noexcept {
    __m512 row_acc[Cnt];
    for (uint32_t t = 0; t < Cnt; ++t) row_acc[t] = _mm512_setzero_ps();
    for (uint32_t c = 0; c < cols; c += 16u) {
        const __m512 w = _mm512_loadu_ps(wr + c);
        for (uint32_t t = 0; t < Cnt; ++t) {
            row_acc[t] = _mm512_fmadd_ps(w, _mm512_loadu_ps(x_ptrs[t] + c), row_acc[t]);
        }
    }
    for (uint32_t t = 0; t < Cnt; ++t) {
        out_y[t] = _mm512_reduce_add_ps(row_acc[t]);
    }
}
#elif defined(__AVX2__)
inline __m256 fp8_u8x8_to_f32_avx2(const uint8_t* p) noexcept {
    const __m256i vb = _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(p)));
    const __m256i sign_bit = _mm256_slli_epi32(_mm256_and_si256(vb, _mm256_set1_epi32(0x80)), 24);
    const __m256i abs7 = _mm256_and_si256(vb, _mm256_set1_epi32(0x7F));
    const __m256i norm_i = _mm256_or_si256(
        sign_bit, _mm256_add_epi32(_mm256_slli_epi32(abs7, 20), _mm256_set1_epi32(120 << 23)));
    const __m256i m_sub = _mm256_cmpgt_epi32(_mm256_set1_epi32(8), abs7);
    const __m256 sub_pos = _mm256_mul_ps(_mm256_cvtepi32_ps(abs7), _mm256_set1_ps(1.0f / 512.0f));
    const __m256i sub_i = _mm256_or_si256(_mm256_castps_si256(sub_pos), sign_bit);
    const __m256i m_nan = _mm256_cmpeq_epi32(abs7, _mm256_set1_epi32(0x7F));
    const __m256i blended = _mm256_blendv_epi8(norm_i, sub_i, m_sub);
    return _mm256_castsi256_ps(_mm256_andnot_si256(m_nan, blended));
}

template <uint32_t Cnt>
void fp8_matvec_row_avx2(const uint8_t* wr,
                         const uint8_t* sr,
                         uint32_t nb,
                         const float* const* x_ptrs,
                         float* out_y) noexcept {
    __m256 row_acc[Cnt];
    for (uint32_t t = 0; t < Cnt; ++t) row_acc[t] = _mm256_setzero_ps();
    for (uint32_t b = 0; b < nb; ++b) {
        const float sc = ue8m0_to_f32(sr[b]);
        if (sc == 0.0f) continue;
        const uint8_t* wb = wr + static_cast<size_t>(b) * 32u;
        const __m256 w0 = fp8_u8x8_to_f32_avx2(wb + 0u);
        const __m256 w1 = fp8_u8x8_to_f32_avx2(wb + 8u);
        const __m256 w2 = fp8_u8x8_to_f32_avx2(wb + 16u);
        const __m256 w3 = fp8_u8x8_to_f32_avx2(wb + 24u);
        const __m256 vsc = _mm256_set1_ps(sc);
        const size_t c_off = static_cast<size_t>(b) * 32u;
        for (uint32_t t = 0; t < Cnt; ++t) {
            const float* xb = x_ptrs[t] + c_off;
            __m256 bsum = _mm256_mul_ps(w0, _mm256_loadu_ps(xb + 0u));
            bsum = _mm256_fmadd_ps(w1, _mm256_loadu_ps(xb + 8u), bsum);
            bsum = _mm256_fmadd_ps(w2, _mm256_loadu_ps(xb + 16u), bsum);
            bsum = _mm256_fmadd_ps(w3, _mm256_loadu_ps(xb + 24u), bsum);
            row_acc[t] = _mm256_fmadd_ps(bsum, vsc, row_acc[t]);
        }
    }
    for (uint32_t t = 0; t < Cnt; ++t) {
        const __m128 lo = _mm256_castps256_ps128(row_acc[t]);
        const __m128 hi = _mm256_extractf128_ps(row_acc[t], 1);
        const __m128 s4 = _mm_add_ps(lo, hi);
        const __m128 s2 = _mm_hadd_ps(s4, s4);
        const __m128 s1 = _mm_hadd_ps(s2, s2);
        out_y[t] = _mm_cvtss_f32(s1);
    }
}

template <uint32_t Cnt>
void bf16_matvec_row_avx2(const uint16_t* wr,
                          uint32_t cols,
                          const float* const* x_ptrs,
                          float* out_y) noexcept {
    __m256 row_acc[Cnt];
    for (uint32_t t = 0; t < Cnt; ++t) row_acc[t] = _mm256_setzero_ps();
    for (uint32_t c = 0; c < cols; c += 8u) {
        const __m256i w8 = _mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(wr + c)));
        const __m256 w = _mm256_castsi256_ps(_mm256_slli_epi32(w8, 16));
        for (uint32_t t = 0; t < Cnt; ++t) {
            row_acc[t] = _mm256_fmadd_ps(w, _mm256_loadu_ps(x_ptrs[t] + c), row_acc[t]);
        }
    }
    for (uint32_t t = 0; t < Cnt; ++t) {
        const __m128 lo = _mm256_castps256_ps128(row_acc[t]);
        const __m128 hi = _mm256_extractf128_ps(row_acc[t], 1);
        const __m128 s4 = _mm_add_ps(lo, hi);
        const __m128 s2 = _mm_hadd_ps(s4, s4);
        const __m128 s1 = _mm_hadd_ps(s2, s2);
        out_y[t] = _mm_cvtss_f32(s1);
    }
}

template <uint32_t Cnt>
void f32_matvec_row_avx2(const float* wr,
                         uint32_t cols,
                         const float* const* x_ptrs,
                         float* out_y) noexcept {
    __m256 row_acc[Cnt];
    for (uint32_t t = 0; t < Cnt; ++t) row_acc[t] = _mm256_setzero_ps();
    for (uint32_t c = 0; c < cols; c += 8u) {
        const __m256 w = _mm256_loadu_ps(wr + c);
        for (uint32_t t = 0; t < Cnt; ++t) {
            row_acc[t] = _mm256_fmadd_ps(w, _mm256_loadu_ps(x_ptrs[t] + c), row_acc[t]);
        }
    }
    for (uint32_t t = 0; t < Cnt; ++t) {
        const __m128 lo = _mm256_castps256_ps128(row_acc[t]);
        const __m128 hi = _mm256_extractf128_ps(row_acc[t], 1);
        const __m128 s4 = _mm_add_ps(lo, hi);
        const __m128 s2 = _mm_hadd_ps(s4, s4);
        const __m128 s1 = _mm_hadd_ps(s2, s2);
        out_y[t] = _mm_cvtss_f32(s1);
    }
}
#endif

void build_x_bf16_hi(const float* x,
                     uint32_t x_stride,
                     uint32_t x_col_offset,
                     uint32_t cols,
                     uint32_t B,
                     std::vector<uint16_t>& x_hi) {
    x_hi.resize(static_cast<size_t>(B) * cols);
    for (uint32_t b = 0; b < B; ++b) {
        ds41_f32_to_bf16(x + static_cast<size_t>(b) * x_stride + x_col_offset,
                         x_hi.data() + static_cast<size_t>(b) * cols,
                         cols);
    }
}

void build_x_bf16_hi_lo(const float* x,
                        uint32_t x_stride,
                        uint32_t x_col_offset,
                        uint32_t cols,
                        uint32_t B,
                        std::vector<uint16_t>& x_hi,
                        std::vector<uint16_t>& x_lo) {
    x_hi.resize(static_cast<size_t>(B) * cols);
    x_lo.resize(static_cast<size_t>(B) * cols);
    for (uint32_t b = 0; b < B; ++b) {
        const float* xr = x + static_cast<size_t>(b) * x_stride + x_col_offset;
        uint16_t* hi = x_hi.data() + static_cast<size_t>(b) * cols;
        uint16_t* lo = x_lo.data() + static_cast<size_t>(b) * cols;
        for (uint32_t c = 0; c < cols; ++c) {
            f32_to_bf16_hi_lo(xr[c], hi[c], lo[c]);
        }
    }
}

void ds41_fp8_e4m3_ue8m0_matvec_batch(const uint8_t* w_e4m3,
                                       const uint8_t* sc_e8m0,
                                       uint32_t scale_cols,
                                       const float* x,
                                       uint32_t x_stride,
                                       uint32_t x_col_offset,
                                       float* y,
                                       uint32_t y_stride,
                                       uint32_t y_col_offset,
                                       uint32_t rows,
                                       uint32_t cols,
                                       uint32_t w_row_offset,
                                       uint32_t B) {
    if (B == 0u || rows == 0u || cols == 0u) return;
    static const auto kFp8Lut = build_fp8_e4m3fn_lut();
    const uint32_t nb = (cols + 31u) / 32u;
    const bool aligned32 = (cols % 32u == 0u);
    const bool use_bf16_512 = aligned32 && (rows >= 16u) && ds41_cpu_has_avx512_bf16();

    thread_local std::vector<uint16_t> tl_xhi;
    if (use_bf16_512) {
        build_x_bf16_hi(x, x_stride, x_col_offset, cols, B, tl_xhi);
    }
    const uint16_t* xhi_ptr = tl_xhi.data();

#pragma omp parallel for schedule(dynamic, 16) if(rows >= 16)
    for (int64_t r = 0; r < static_cast<int64_t>(rows); ++r) {
        const uint32_t abs_r = w_row_offset + static_cast<uint32_t>(r);
        const uint8_t* wr = w_e4m3 + static_cast<size_t>(abs_r) * cols;
        const uint8_t* sr = sc_e8m0 + (static_cast<size_t>(abs_r) / 32u) * scale_cols;

        if (use_bf16_512) {
            for (uint32_t t0 = 0u; t0 < B; t0 += 5u) {
                const uint32_t cnt = std::min<uint32_t>(5u, B - t0);
                const uint16_t* xh[5]{};
                for (uint32_t t = 0; t < cnt; ++t) {
                    xh[t] = xhi_ptr + static_cast<size_t>(t0 + t) * cols;
                }
                float out_y[5]{};
                detail::fp8_matvec_row_avx512_bf16(wr, sr, nb, xh, nullptr, cnt, out_y);
                for (uint32_t t = 0; t < cnt; ++t) {
                    y[static_cast<size_t>(t0 + t) * y_stride + y_col_offset + static_cast<size_t>(r)] = out_y[t];
                }
            }
            continue;
        }

#if defined(__AVX512F__) || defined(__AVX2__)
        if (aligned32) {
            for (uint32_t t0 = 0u; t0 < B; t0 += 5u) {
                const uint32_t cnt = std::min<uint32_t>(5u, B - t0);
                const float* xp[5]{};
                for (uint32_t t = 0; t < cnt; ++t) {
                    xp[t] = x + static_cast<size_t>(t0 + t) * x_stride + x_col_offset;
                }
                float out_y[5]{};
#if defined(__AVX512F__)
                switch (cnt) {
                    case 1u: fp8_matvec_row_avx512<1u>(wr, sr, nb, xp, out_y); break;
                    case 2u: fp8_matvec_row_avx512<2u>(wr, sr, nb, xp, out_y); break;
                    case 3u: fp8_matvec_row_avx512<3u>(wr, sr, nb, xp, out_y); break;
                    case 4u: fp8_matvec_row_avx512<4u>(wr, sr, nb, xp, out_y); break;
                    case 5u: fp8_matvec_row_avx512<5u>(wr, sr, nb, xp, out_y); break;
                    default: break;
                }
#elif defined(__AVX2__)
                switch (cnt) {
                    case 1u: fp8_matvec_row_avx2<1u>(wr, sr, nb, xp, out_y); break;
                    case 2u: fp8_matvec_row_avx2<2u>(wr, sr, nb, xp, out_y); break;
                    case 3u: fp8_matvec_row_avx2<3u>(wr, sr, nb, xp, out_y); break;
                    case 4u: fp8_matvec_row_avx2<4u>(wr, sr, nb, xp, out_y); break;
                    case 5u: fp8_matvec_row_avx2<5u>(wr, sr, nb, xp, out_y); break;
                    default: break;
                }
#endif
                for (uint32_t t = 0; t < cnt; ++t) {
                    y[static_cast<size_t>(t0 + t) * y_stride + y_col_offset + static_cast<size_t>(r)] = out_y[t];
                }
            }
            continue;
        }
#endif

        float acc[16]{};
        for (uint32_t start_t = 0; start_t < B; start_t += 16u) {
            const uint32_t cnt = std::min<uint32_t>(16u, B - start_t);
            std::fill_n(acc, cnt, 0.0f);
            for (uint32_t b = 0; b < nb; ++b) {
                const float sc = ue8m0_to_f32(sr[b]);
                if (sc == 0.0f) continue;
                const uint32_t c_start = b * 32u;
                const uint32_t len = std::min<uint32_t>(32u, cols - c_start);
                const uint8_t* wb = wr + c_start;
                float bsum[16]{};
                for (uint32_t j = 0; j < len; ++j) {
                    const float wf = kFp8Lut[wb[j]];
                    for (uint32_t t = 0; t < cnt; ++t) {
                        const float* xb = x + static_cast<size_t>(start_t + t) * x_stride + x_col_offset + c_start;
                        bsum[t] += wf * xb[j];
                    }
                }
                for (uint32_t t = 0; t < cnt; ++t) {
                    acc[t] += sc * bsum[t];
                }
            }
            for (uint32_t t = 0; t < cnt; ++t) {
                y[static_cast<size_t>(start_t + t) * y_stride + y_col_offset + static_cast<size_t>(r)] = acc[t];
            }
        }
    }
}

void ds41_fp8_grouped_matvec_batch(const uint8_t* w_e4m3,
                                   const uint8_t* sc_e8m0,
                                   uint32_t scale_cols,
                                   const float* x,
                                   uint32_t x_stride,
                                   uint32_t x_col_offset,
                                   uint32_t group_in_dim,
                                   float* y,
                                   uint32_t y_stride,
                                   uint32_t y_col_offset,
                                   uint32_t group_out_rows,
                                   uint32_t o_groups,
                                   uint32_t B) {
    if (B == 0u || group_in_dim == 0u || group_out_rows == 0u || o_groups == 0u) return;
    const uint32_t total_rows = o_groups * group_out_rows;
    const uint32_t total_in = o_groups * group_in_dim;
    const uint32_t nb = (group_in_dim + 31u) / 32u;
    const bool aligned32 = (group_in_dim % 32u == 0u);
    const bool use_bf16_512 = aligned32 && ds41_cpu_has_avx512_bf16();

    if ((group_out_rows % 32u) != 0u || !aligned32) {
        for (uint32_t g = 0u; g < o_groups; ++g) {
            ds41_fp8_e4m3_ue8m0_matvec_batch(
                w_e4m3, sc_e8m0, scale_cols, x, x_stride, x_col_offset + g * group_in_dim,
                y, y_stride, y_col_offset + g * group_out_rows, group_out_rows, group_in_dim,
                g * group_out_rows, B);
        }
        return;
    }

    thread_local std::vector<uint16_t> tl_xhi;
    if (use_bf16_512) {
        build_x_bf16_hi(x, x_stride, x_col_offset, total_in, B, tl_xhi);
    }
    const uint16_t* xhi_ptr = tl_xhi.data();

#pragma omp parallel for schedule(dynamic, 16) if(total_rows >= 16)
    for (int64_t abs_r = 0; abs_r < static_cast<int64_t>(total_rows); ++abs_r) {
        const uint32_t g = static_cast<uint32_t>(abs_r) / group_out_rows;
        const uint8_t* wr = w_e4m3 + static_cast<size_t>(abs_r) * group_in_dim;
        const uint8_t* sr = sc_e8m0 + (static_cast<size_t>(abs_r) / 32u) * scale_cols;

        if (use_bf16_512) {
            for (uint32_t t0 = 0u; t0 < B; t0 += 5u) {
                const uint32_t cnt = std::min<uint32_t>(5u, B - t0);
                const uint16_t* xh[5]{};
                for (uint32_t t = 0; t < cnt; ++t) {
                    const size_t base = static_cast<size_t>(t0 + t) * total_in + static_cast<size_t>(g) * group_in_dim;
                    xh[t] = xhi_ptr + base;
                }
                float out_y[5]{};
                detail::fp8_matvec_row_avx512_bf16(wr, sr, nb, xh, nullptr, cnt, out_y);
                for (uint32_t t = 0; t < cnt; ++t) {
                    y[static_cast<size_t>(t0 + t) * y_stride + y_col_offset + static_cast<size_t>(abs_r)] = out_y[t];
                }
            }
            continue;
        }

#if defined(__AVX512F__) || defined(__AVX2__)
        for (uint32_t t0 = 0u; t0 < B; t0 += 5u) {
            const uint32_t cnt = std::min<uint32_t>(5u, B - t0);
            const float* xp[5]{};
            for (uint32_t t = 0; t < cnt; ++t) {
                xp[t] = x + static_cast<size_t>(t0 + t) * x_stride + x_col_offset + static_cast<size_t>(g) * group_in_dim;
            }
            float out_y[5]{};
#if defined(__AVX512F__)
            switch (cnt) {
                case 1u: fp8_matvec_row_avx512<1u>(wr, sr, nb, xp, out_y); break;
                case 2u: fp8_matvec_row_avx512<2u>(wr, sr, nb, xp, out_y); break;
                case 3u: fp8_matvec_row_avx512<3u>(wr, sr, nb, xp, out_y); break;
                case 4u: fp8_matvec_row_avx512<4u>(wr, sr, nb, xp, out_y); break;
                case 5u: fp8_matvec_row_avx512<5u>(wr, sr, nb, xp, out_y); break;
                default: break;
            }
#elif defined(__AVX2__)
            switch (cnt) {
                case 1u: fp8_matvec_row_avx2<1u>(wr, sr, nb, xp, out_y); break;
                case 2u: fp8_matvec_row_avx2<2u>(wr, sr, nb, xp, out_y); break;
                case 3u: fp8_matvec_row_avx2<3u>(wr, sr, nb, xp, out_y); break;
                case 4u: fp8_matvec_row_avx2<4u>(wr, sr, nb, xp, out_y); break;
                case 5u: fp8_matvec_row_avx2<5u>(wr, sr, nb, xp, out_y); break;
                default: break;
            }
#endif
            for (uint32_t t = 0; t < cnt; ++t) {
                y[static_cast<size_t>(t0 + t) * y_stride + y_col_offset + static_cast<size_t>(abs_r)] = out_y[t];
            }
        }
#else
        for (uint32_t g2 = 0u; g2 < 1u; ++g2) {
            (void)g2;
            const uint32_t r_in_g = static_cast<uint32_t>(abs_r) - g * group_out_rows;
            ds41_fp8_e4m3_ue8m0_matvec_batch(
                w_e4m3, sc_e8m0, scale_cols, x, x_stride, x_col_offset + g * group_in_dim,
                y, y_stride, y_col_offset + g * group_out_rows, 1u, group_in_dim,
                static_cast<uint32_t>(abs_r), B);
            (void)r_in_g;
        }
#endif
    }
}

void ds41_fp8_e4m3_ue8m0_matvec(const uint8_t* w_e4m3,
                                 const uint8_t* sc_e8m0,
                                 const float* x,
                                 float* y,
                                 uint32_t rows,
                                 uint32_t cols) {
    const uint32_t nb = (cols + 31u) / 32u;
    ds41_fp8_e4m3_ue8m0_matvec_batch(
        w_e4m3, sc_e8m0, nb, x, cols, 0u, y, rows, 0u, rows, cols, 0u, 1u);
}

void ds41_bf16_matvec_batch(const uint16_t* w_bf16,
                            const float* x,
                            uint32_t x_stride,
                            uint32_t x_col_offset,
                            float* y,
                            uint32_t y_stride,
                            uint32_t y_col_offset,
                            uint32_t rows,
                            uint32_t cols,
                            uint32_t w_row_offset,
                            uint32_t B) {
    if (B == 0u || rows == 0u || cols == 0u) return;
    const bool use_bf16_512 = (cols % 32u == 0u) && (rows >= 16u) && ds41_cpu_has_avx512_bf16();
    thread_local std::vector<uint16_t> tl_xhi, tl_xlo;
    if (use_bf16_512) {
        build_x_bf16_hi_lo(x, x_stride, x_col_offset, cols, B, tl_xhi, tl_xlo);
    }
    const uint16_t* xhi_ptr = tl_xhi.data();
    const uint16_t* xlo_ptr = tl_xlo.data();
#if defined(__AVX512F__)
    const bool simd_aligned = (cols % 16u == 0u);
#elif defined(__AVX2__)
    const bool simd_aligned = (cols % 8u == 0u);
#else
    const bool simd_aligned = false;
#endif
#pragma omp parallel for schedule(dynamic, 16) if(rows >= 16)
    for (int64_t r = 0; r < static_cast<int64_t>(rows); ++r) {
        const uint16_t* wr = w_bf16 + static_cast<size_t>(w_row_offset + static_cast<uint32_t>(r)) * cols;
        if (use_bf16_512) {
            for (uint32_t t0 = 0u; t0 < B; t0 += 5u) {
                const uint32_t cnt = std::min<uint32_t>(5u, B - t0);
                const uint16_t* xh[5]{};
                const uint16_t* xl[5]{};
                for (uint32_t t = 0; t < cnt; ++t) {
                    xh[t] = xhi_ptr + static_cast<size_t>(t0 + t) * cols;
                    xl[t] = xlo_ptr + static_cast<size_t>(t0 + t) * cols;
                }
                float out_y[5]{};
                detail::bf16_matvec_row_avx512_bf16(wr, cols, xh, xl, cnt, out_y);
                for (uint32_t t = 0; t < cnt; ++t) {
                    y[static_cast<size_t>(t0 + t) * y_stride + y_col_offset + static_cast<size_t>(r)] = out_y[t];
                }
            }
            continue;
        }
#if defined(__AVX512F__) || defined(__AVX2__)
        if (simd_aligned) {
            for (uint32_t t0 = 0u; t0 < B; t0 += 5u) {
                const uint32_t cnt = std::min<uint32_t>(5u, B - t0);
                const float* xp[5]{};
                for (uint32_t t = 0; t < cnt; ++t) {
                    xp[t] = x + static_cast<size_t>(t0 + t) * x_stride + x_col_offset;
                }
                float out_y[5]{};
#if defined(__AVX512F__)
                switch (cnt) {
                    case 1u: bf16_matvec_row_avx512<1u>(wr, cols, xp, out_y); break;
                    case 2u: bf16_matvec_row_avx512<2u>(wr, cols, xp, out_y); break;
                    case 3u: bf16_matvec_row_avx512<3u>(wr, cols, xp, out_y); break;
                    case 4u: bf16_matvec_row_avx512<4u>(wr, cols, xp, out_y); break;
                    case 5u: bf16_matvec_row_avx512<5u>(wr, cols, xp, out_y); break;
                    default: break;
                }
#elif defined(__AVX2__)
                switch (cnt) {
                    case 1u: bf16_matvec_row_avx2<1u>(wr, cols, xp, out_y); break;
                    case 2u: bf16_matvec_row_avx2<2u>(wr, cols, xp, out_y); break;
                    case 3u: bf16_matvec_row_avx2<3u>(wr, cols, xp, out_y); break;
                    case 4u: bf16_matvec_row_avx2<4u>(wr, cols, xp, out_y); break;
                    case 5u: bf16_matvec_row_avx2<5u>(wr, cols, xp, out_y); break;
                    default: break;
                }
#endif
                for (uint32_t t = 0; t < cnt; ++t) {
                    y[static_cast<size_t>(t0 + t) * y_stride + y_col_offset + static_cast<size_t>(r)] = out_y[t];
                }
            }
            continue;
        }
#endif
        for (uint32_t start_t = 0; start_t < B; start_t += 16u) {
            const uint32_t cnt = std::min<uint32_t>(16u, B - start_t);
            float acc[16]{};
            for (uint32_t c = 0; c < cols; ++c) {
                const uint32_t bits = static_cast<uint32_t>(wr[c]) << 16;
                float wf = 0.0f;
                std::memcpy(&wf, &bits, sizeof(wf));
                for (uint32_t t = 0; t < cnt; ++t) {
                    acc[t] += wf * x[static_cast<size_t>(start_t + t) * x_stride + x_col_offset + c];
                }
            }
            for (uint32_t t = 0; t < cnt; ++t) {
                y[static_cast<size_t>(start_t + t) * y_stride + y_col_offset + static_cast<size_t>(r)] = acc[t];
            }
        }
    }
}

void ds41_f32_matvec_batch(const float* w_f32,
                           const float* x,
                           uint32_t x_stride,
                           uint32_t x_col_offset,
                           float* y,
                           uint32_t y_stride,
                           uint32_t y_col_offset,
                           uint32_t rows,
                           uint32_t cols,
                           uint32_t w_row_offset,
                           uint32_t B) {
    if (B == 0u || rows == 0u || cols == 0u) return;
#if defined(__AVX512F__)
    const bool simd_aligned = (cols % 16u == 0u);
#elif defined(__AVX2__)
    const bool simd_aligned = (cols % 8u == 0u);
#else
    const bool simd_aligned = false;
#endif
#pragma omp parallel for schedule(dynamic, 16) if(rows >= 16)
    for (int64_t r = 0; r < static_cast<int64_t>(rows); ++r) {
        const float* wr = w_f32 + static_cast<size_t>(w_row_offset + static_cast<uint32_t>(r)) * cols;
#if defined(__AVX512F__) || defined(__AVX2__)
        if (simd_aligned) {
            for (uint32_t t0 = 0u; t0 < B; t0 += 5u) {
                const uint32_t cnt = std::min<uint32_t>(5u, B - t0);
                const float* xp[5]{};
                for (uint32_t t = 0; t < cnt; ++t) {
                    xp[t] = x + static_cast<size_t>(t0 + t) * x_stride + x_col_offset;
                }
                float out_y[5]{};
#if defined(__AVX512F__)
                switch (cnt) {
                    case 1u: f32_matvec_row_avx512<1u>(wr, cols, xp, out_y); break;
                    case 2u: f32_matvec_row_avx512<2u>(wr, cols, xp, out_y); break;
                    case 3u: f32_matvec_row_avx512<3u>(wr, cols, xp, out_y); break;
                    case 4u: f32_matvec_row_avx512<4u>(wr, cols, xp, out_y); break;
                    case 5u: f32_matvec_row_avx512<5u>(wr, cols, xp, out_y); break;
                    default: break;
                }
#elif defined(__AVX2__)
                switch (cnt) {
                    case 1u: f32_matvec_row_avx2<1u>(wr, cols, xp, out_y); break;
                    case 2u: f32_matvec_row_avx2<2u>(wr, cols, xp, out_y); break;
                    case 3u: f32_matvec_row_avx2<3u>(wr, cols, xp, out_y); break;
                    case 4u: f32_matvec_row_avx2<4u>(wr, cols, xp, out_y); break;
                    case 5u: f32_matvec_row_avx2<5u>(wr, cols, xp, out_y); break;
                    default: break;
                }
#endif
                for (uint32_t t = 0; t < cnt; ++t) {
                    y[static_cast<size_t>(t0 + t) * y_stride + y_col_offset + static_cast<size_t>(r)] = out_y[t];
                }
            }
            continue;
        }
#endif
        for (uint32_t start_t = 0; start_t < B; start_t += 16u) {
            const uint32_t cnt = std::min<uint32_t>(16u, B - start_t);
            float acc[16]{};
            for (uint32_t c = 0; c < cols; ++c) {
                const float wf = wr[c];
                for (uint32_t t = 0; t < cnt; ++t) {
                    acc[t] += wf * x[static_cast<size_t>(start_t + t) * x_stride + x_col_offset + c];
                }
            }
            for (uint32_t t = 0; t < cnt; ++t) {
                y[static_cast<size_t>(start_t + t) * y_stride + y_col_offset + static_cast<size_t>(r)] = acc[t];
            }
        }
    }
}

bool ds41_tensor_matvec_batch(const Ds41TensorView* weight,
                              const Ds41TensorView* scale,
                              const float* x,
                              uint32_t x_stride,
                              uint32_t x_col_offset,
                              float* y,
                              uint32_t y_stride,
                              uint32_t y_col_offset,
                              uint32_t rows,
                              uint32_t cols,
                              uint32_t w_row_offset,
                              uint32_t B) {
    if (!weight || !weight->ptr) return false;
    const uint32_t ys = (y_stride == 0u) ? rows : y_stride;
    if (weight->dtype == "F8_E4M3") {
        if (!scale || !scale->ptr || scale->shape.size() < 2u) return false;
        const uint32_t sc_cols = static_cast<uint32_t>(scale->shape[1]);
        ds41_fp8_e4m3_ue8m0_matvec_batch(
            weight->ptr, scale->ptr, sc_cols, x, x_stride, x_col_offset,
            y, ys, y_col_offset, rows, cols, w_row_offset, B);
        return true;
    }
    if (weight->dtype == "BF16") {
        ds41_bf16_matvec_batch(
            reinterpret_cast<const uint16_t*>(weight->ptr), x, x_stride, x_col_offset,
            y, ys, y_col_offset, rows, cols, w_row_offset, B);
        return true;
    }
    if (weight->dtype == "F32") {
        ds41_f32_matvec_batch(
            reinterpret_cast<const float*>(weight->ptr), x, x_stride, x_col_offset,
            y, ys, y_col_offset, rows, cols, w_row_offset, B);
        return true;
    }
    if (weight->dtype == "Q4_64") {
        if (!scale || !scale->ptr || (cols % 64u) != 0u) return false;
        ds41_q4_64_matvec_batch(
            weight->ptr, reinterpret_cast<const float*>(scale->ptr),
            x, x_stride, x_col_offset,
            y, ys, y_col_offset, rows, cols, w_row_offset, B);
        return true;
    }
    return false;
}

namespace {

inline double sum_sq_f64_simd(const float* x, uint32_t n) noexcept {
    double ss = 0.0;
    uint32_t i = 0u;
#if defined(__AVX512F__)
    __m512d acc0 = _mm512_setzero_pd();
    __m512d acc1 = _mm512_setzero_pd();
    for (; i + 16u <= n; i += 16u) {
        const __m512 vx = _mm512_loadu_ps(x + i);
        const __m512d d0 = _mm512_cvtps_pd(_mm512_castps512_ps256(vx));
        const __m512d d1 = _mm512_cvtps_pd(_mm512_extractf32x8_ps(vx, 1));
        acc0 = _mm512_fmadd_pd(d0, d0, acc0);
        acc1 = _mm512_fmadd_pd(d1, d1, acc1);
    }
    ss = _mm512_reduce_add_pd(_mm512_add_pd(acc0, acc1));
#elif defined(__AVX2__)
    __m256d acc0 = _mm256_setzero_pd();
    __m256d acc1 = _mm256_setzero_pd();
    for (; i + 8u <= n; i += 8u) {
        const __m256 vx = _mm256_loadu_ps(x + i);
        const __m256d d0 = _mm256_cvtps_pd(_mm256_castps256_ps128(vx));
        const __m256d d1 = _mm256_cvtps_pd(_mm256_extractf128_ps(vx, 1));
        acc0 = _mm256_fmadd_pd(d0, d0, acc0);
        acc1 = _mm256_fmadd_pd(d1, d1, acc1);
    }
    const __m256d sum4 = _mm256_add_pd(acc0, acc1);
    const __m128d lo = _mm256_castpd256_pd128(sum4);
    const __m128d hi = _mm256_extractf128_pd(sum4, 1);
    const __m128d s2 = _mm_add_pd(lo, hi);
    ss = _mm_cvtsd_f64(_mm_add_sd(s2, _mm_unpackhi_pd(s2, s2)));
#endif
    for (; i < n; ++i) {
        const double v = static_cast<double>(x[i]);
        ss += v * v;
    }
    return ss;
}

} // namespace

void ds41_rmsnorm_bf16(const float* x, const uint16_t* weight_bf16, float* y, uint32_t dim, float eps) noexcept {
    if (dim == 0u) return;
    const double ss = sum_sq_f64_simd(x, dim);
    const float inv = 1.0f / std::sqrt(static_cast<float>(ss / static_cast<double>(dim)) + eps);
    uint32_t i = 0u;
#if defined(__AVX512F__)
    const __m512 vinv = _mm512_set1_ps(inv);
    for (; i + 16u <= dim; i += 16u) {
        const __m512 vx = _mm512_loadu_ps(x + i);
        const __m256i w16 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(weight_bf16 + i));
        const __m512 vw = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(w16), 16));
        _mm512_storeu_ps(y + i, _mm512_mul_ps(_mm512_mul_ps(vx, vinv), vw));
    }
#elif defined(__AVX2__)
    const __m256 vinv = _mm256_set1_ps(inv);
    for (; i + 8u <= dim; i += 8u) {
        const __m256 vx = _mm256_loadu_ps(x + i);
        const __m128i w16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(weight_bf16 + i));
        const __m256 vw = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(w16), 16));
        _mm256_storeu_ps(y + i, _mm256_mul_ps(_mm256_mul_ps(vx, vinv), vw));
    }
#endif
    for (; i < dim; ++i) {
        const uint32_t bits = static_cast<uint32_t>(weight_bf16[i]) << 16;
        float wf = 0.0f;
        std::memcpy(&wf, &bits, sizeof(wf));
        y[i] = x[i] * inv * wf;
    }
}

void ds41_rmsnorm_f32(const float* x, const float* weight_f32, float* y, uint32_t dim, float eps) noexcept {
    if (dim == 0u) return;
    const double ss = sum_sq_f64_simd(x, dim);
    const float inv = 1.0f / std::sqrt(static_cast<float>(ss / static_cast<double>(dim)) + eps);
    uint32_t i = 0u;
#if defined(__AVX512F__)
    const __m512 vinv = _mm512_set1_ps(inv);
    for (; i + 16u <= dim; i += 16u) {
        const __m512 vx = _mm512_loadu_ps(x + i);
        const __m512 vw = _mm512_loadu_ps(weight_f32 + i);
        _mm512_storeu_ps(y + i, _mm512_mul_ps(_mm512_mul_ps(vx, vinv), vw));
    }
#elif defined(__AVX2__)
    const __m256 vinv = _mm256_set1_ps(inv);
    for (; i + 8u <= dim; i += 8u) {
        const __m256 vx = _mm256_loadu_ps(x + i);
        const __m256 vw = _mm256_loadu_ps(weight_f32 + i);
        _mm256_storeu_ps(y + i, _mm256_mul_ps(_mm256_mul_ps(vx, vinv), vw));
    }
#endif
    for (; i < dim; ++i) {
        y[i] = x[i] * inv * weight_f32[i];
    }
}

void ds41_precompute_rope_freqs(uint32_t rope_dim,
                                float rope_theta,
                                uint32_t original_seq_len,
                                float rope_factor,
                                float beta_fast,
                                float beta_slow,
                                float* out_freqs) noexcept {
    const uint32_t pairs = rope_dim / 2u;
    constexpr float kTwoPi = 6.28318530717958647692f;
    float low = 0.0f;
    float high = 0.0f;
    if (original_seq_len > 0u) {
        const float log_denom = 2.0f * std::log(rope_theta);
        auto corrected_dim = [&](float rot) noexcept -> float {
            return static_cast<float>(rope_dim) *
                   std::log(static_cast<float>(original_seq_len) / (rot * kTwoPi)) / log_denom;
        };
        low = std::fmax(std::floor(corrected_dim(beta_fast)), 0.0f);
        high = std::fmin(std::ceil(corrected_dim(beta_slow)), static_cast<float>(rope_dim - 1u));
    }
    const float span = std::fmax(high - low, 1e-3f);
    for (uint32_t i = 0; i < pairs; ++i) {
        float freq = 1.0f / std::pow(rope_theta, static_cast<float>(2u * i) / static_cast<float>(rope_dim));
        if (original_seq_len > 0u) {
            float ramp = (static_cast<float>(i) - low) / span;
            ramp = std::fmin(std::fmax(ramp, 0.0f), 1.0f);
            const float smooth = 1.0f - ramp;
            freq = (freq / rope_factor) * (1.0f - smooth) + freq * smooth;
        }
        out_freqs[i] = freq;
    }
}

void ds41_compute_rope_cs(const float* freqs,
                          uint32_t rope_dim,
                          uint32_t pos,
                          float* cos_out,
                          float* sin_out) noexcept {
    const uint32_t pairs = rope_dim / 2u;
    const float fpos = static_cast<float>(pos);
    for (uint32_t i = 0; i < pairs; ++i) {
        const float angle = fpos * freqs[i];
        cos_out[i] = std::cos(angle);
        sin_out[i] = std::sin(angle);
    }
}

void ds41_apply_rope_cs(float* vec,
                        const float* cos_tbl,
                        const float* sin_tbl,
                        uint32_t rope_dim,
                        bool inverse) noexcept {
    const uint32_t pairs = rope_dim / 2u;
    const float sign = inverse ? -1.0f : 1.0f;
    for (uint32_t i = 0; i < pairs; ++i) {
        const float c = cos_tbl[i];
        const float s = sign * sin_tbl[i];
        const float re = vec[2u * i + 0u];
        const float im = vec[2u * i + 1u];
        vec[2u * i + 0u] = re * c - im * s;
        vec[2u * i + 1u] = re * s + im * c;
    }
}

void ds41_apply_rope_yarn(float* vec,
                          uint32_t rope_dim,
                          uint32_t pos,
                          float rope_theta,
                          uint32_t original_seq_len,
                          float rope_factor,
                          float beta_fast,
                          float beta_slow,
                          bool inverse) noexcept {
    if (rope_dim > 256u) return;
    float freqs[128]{};
    float ct[128]{}, st[128]{};
    ds41_precompute_rope_freqs(rope_dim, rope_theta, original_seq_len, rope_factor, beta_fast, beta_slow, freqs);
    ds41_compute_rope_cs(freqs, rope_dim, pos, ct, st);
    ds41_apply_rope_cs(vec, ct, st, rope_dim, inverse);
}

void ds41_apply_rope(float* vec, uint32_t rope_dim, uint32_t pos, float rope_theta, bool inverse) noexcept {
    ds41_apply_rope_yarn(vec, rope_dim, pos, rope_theta, 0u, 1.0f, 32.0f, 1.0f, inverse);
}

float ds41_dot_f32(const float* a, const float* b, uint32_t n) noexcept {
    uint32_t d = 0u;
    float sum = 0.0f;
#if defined(__AVX512F__)
    __m512 acc = _mm512_setzero_ps();
    for (; d + 16u <= n; d += 16u) {
        acc = _mm512_fmadd_ps(_mm512_loadu_ps(a + d), _mm512_loadu_ps(b + d), acc);
    }
    sum = _mm512_reduce_add_ps(acc);
#elif defined(__AVX2__)
    __m256 acc = _mm256_setzero_ps();
    for (; d + 8u <= n; d += 8u) {
        acc = _mm256_fmadd_ps(_mm256_loadu_ps(a + d), _mm256_loadu_ps(b + d), acc);
    }
    const __m128 lo = _mm256_castps256_ps128(acc);
    const __m128 hi = _mm256_extractf128_ps(acc, 1);
    const __m128 s4 = _mm_add_ps(lo, hi);
    const __m128 s2 = _mm_hadd_ps(s4, s4);
    sum = _mm_cvtss_f32(_mm_hadd_ps(s2, s2));
#endif
    for (; d < n; ++d) sum += a[d] * b[d];
    return sum;
}

void ds41_axpy_f32(float* y, const float* x, float alpha, uint32_t n) noexcept {
    uint32_t d = 0u;
#if defined(__AVX512F__)
    const __m512 va = _mm512_set1_ps(alpha);
    for (; d + 16u <= n; d += 16u) {
        const __m512 vy = _mm512_fmadd_ps(va, _mm512_loadu_ps(x + d), _mm512_loadu_ps(y + d));
        _mm512_storeu_ps(y + d, vy);
    }
#elif defined(__AVX2__)
    const __m256 va = _mm256_set1_ps(alpha);
    for (; d + 8u <= n; d += 8u) {
        const __m256 vy = _mm256_fmadd_ps(va, _mm256_loadu_ps(x + d), _mm256_loadu_ps(y + d));
        _mm256_storeu_ps(y + d, vy);
    }
#endif
    for (; d < n; ++d) y[d] += alpha * x[d];
}

void ds41_dot8_f32(const float* q8, uint32_t q_stride, const float* k, uint32_t n, float out_dots[8]) noexcept {
#if !defined(__AVX512F__)
    static const bool has_avx512 = ds41_cpu_has_avx512_vnni();
    if (has_avx512) {
        detail::dot8_f32_avx512(q8, q_stride, k, n, out_dots);
        return;
    }
#endif
    const float* qp0 = q8 + 0u * q_stride;
    const float* qp1 = q8 + 1u * q_stride;
    const float* qp2 = q8 + 2u * q_stride;
    const float* qp3 = q8 + 3u * q_stride;
    const float* qp4 = q8 + 4u * q_stride;
    const float* qp5 = q8 + 5u * q_stride;
    const float* qp6 = q8 + 6u * q_stride;
    const float* qp7 = q8 + 7u * q_stride;
    uint32_t d = 0u;
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f, s4 = 0.0f, s5 = 0.0f, s6 = 0.0f, s7 = 0.0f;
#if defined(__AVX512F__)
    __m512 acc0 = _mm512_setzero_ps();
    __m512 acc1 = _mm512_setzero_ps();
    __m512 acc2 = _mm512_setzero_ps();
    __m512 acc3 = _mm512_setzero_ps();
    __m512 acc4 = _mm512_setzero_ps();
    __m512 acc5 = _mm512_setzero_ps();
    __m512 acc6 = _mm512_setzero_ps();
    __m512 acc7 = _mm512_setzero_ps();
    for (; d + 16u <= n; d += 16u) {
        const __m512 vk = _mm512_loadu_ps(k + d);
        acc0 = _mm512_fmadd_ps(_mm512_loadu_ps(qp0 + d), vk, acc0);
        acc1 = _mm512_fmadd_ps(_mm512_loadu_ps(qp1 + d), vk, acc1);
        acc2 = _mm512_fmadd_ps(_mm512_loadu_ps(qp2 + d), vk, acc2);
        acc3 = _mm512_fmadd_ps(_mm512_loadu_ps(qp3 + d), vk, acc3);
        acc4 = _mm512_fmadd_ps(_mm512_loadu_ps(qp4 + d), vk, acc4);
        acc5 = _mm512_fmadd_ps(_mm512_loadu_ps(qp5 + d), vk, acc5);
        acc6 = _mm512_fmadd_ps(_mm512_loadu_ps(qp6 + d), vk, acc6);
        acc7 = _mm512_fmadd_ps(_mm512_loadu_ps(qp7 + d), vk, acc7);
    }
    s0 = _mm512_reduce_add_ps(acc0);
    s1 = _mm512_reduce_add_ps(acc1);
    s2 = _mm512_reduce_add_ps(acc2);
    s3 = _mm512_reduce_add_ps(acc3);
    s4 = _mm512_reduce_add_ps(acc4);
    s5 = _mm512_reduce_add_ps(acc5);
    s6 = _mm512_reduce_add_ps(acc6);
    s7 = _mm512_reduce_add_ps(acc7);
#elif defined(__AVX2__)
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    __m256 acc2 = _mm256_setzero_ps();
    __m256 acc3 = _mm256_setzero_ps();
    __m256 acc4 = _mm256_setzero_ps();
    __m256 acc5 = _mm256_setzero_ps();
    __m256 acc6 = _mm256_setzero_ps();
    __m256 acc7 = _mm256_setzero_ps();
    for (; d + 8u <= n; d += 8u) {
        const __m256 vk = _mm256_loadu_ps(k + d);
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(qp0 + d), vk, acc0);
        acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(qp1 + d), vk, acc1);
        acc2 = _mm256_fmadd_ps(_mm256_loadu_ps(qp2 + d), vk, acc2);
        acc3 = _mm256_fmadd_ps(_mm256_loadu_ps(qp3 + d), vk, acc3);
        acc4 = _mm256_fmadd_ps(_mm256_loadu_ps(qp4 + d), vk, acc4);
        acc5 = _mm256_fmadd_ps(_mm256_loadu_ps(qp5 + d), vk, acc5);
        acc6 = _mm256_fmadd_ps(_mm256_loadu_ps(qp6 + d), vk, acc6);
        acc7 = _mm256_fmadd_ps(_mm256_loadu_ps(qp7 + d), vk, acc7);
    }
    auto hsum256 = [](const __m256 v) noexcept -> float {
        const __m128 lo = _mm256_castps256_ps128(v);
        const __m128 hi = _mm256_extractf128_ps(v, 1);
        const __m128 s4 = _mm_add_ps(lo, hi);
        const __m128 s2 = _mm_hadd_ps(s4, s4);
        return _mm_cvtss_f32(_mm_hadd_ps(s2, s2));
    };
    s0 = hsum256(acc0); s1 = hsum256(acc1); s2 = hsum256(acc2); s3 = hsum256(acc3);
    s4 = hsum256(acc4); s5 = hsum256(acc5); s6 = hsum256(acc6); s7 = hsum256(acc7);
#endif
    for (; d < n; ++d) {
        const float kv = k[d];
        s0 += qp0[d] * kv; s1 += qp1[d] * kv; s2 += qp2[d] * kv; s3 += qp3[d] * kv;
        s4 += qp4[d] * kv; s5 += qp5[d] * kv; s6 += qp6[d] * kv; s7 += qp7[d] * kv;
    }
    out_dots[0] = s0; out_dots[1] = s1; out_dots[2] = s2; out_dots[3] = s3;
    out_dots[4] = s4; out_dots[5] = s5; out_dots[6] = s6; out_dots[7] = s7;
}

void ds41_axpy8_mask_f32(float* o8, uint32_t o_stride, const float* v, const float alphas[8], uint8_t mask, uint32_t n) noexcept {
    if (mask == 0u) return;
#if !defined(__AVX512F__)
    static const bool has_avx512 = ds41_cpu_has_avx512_vnni();
    if (has_avx512) {
        detail::axpy8_mask_f32_avx512(o8, o_stride, v, alphas, mask, n);
        return;
    }
#endif
    float* op0 = o8 + 0u * o_stride;
    float* op1 = o8 + 1u * o_stride;
    float* op2 = o8 + 2u * o_stride;
    float* op3 = o8 + 3u * o_stride;
    float* op4 = o8 + 4u * o_stride;
    float* op5 = o8 + 5u * o_stride;
    float* op6 = o8 + 6u * o_stride;
    float* op7 = o8 + 7u * o_stride;
    uint32_t d = 0u;
#if defined(__AVX512F__)
    const __m512 va0 = _mm512_set1_ps(alphas[0]);
    const __m512 va1 = _mm512_set1_ps(alphas[1]);
    const __m512 va2 = _mm512_set1_ps(alphas[2]);
    const __m512 va3 = _mm512_set1_ps(alphas[3]);
    const __m512 va4 = _mm512_set1_ps(alphas[4]);
    const __m512 va5 = _mm512_set1_ps(alphas[5]);
    const __m512 va6 = _mm512_set1_ps(alphas[6]);
    const __m512 va7 = _mm512_set1_ps(alphas[7]);
    if (mask == 0xFFu) {
        for (; d + 16u <= n; d += 16u) {
            const __m512 vv = _mm512_loadu_ps(v + d);
            _mm512_storeu_ps(op0 + d, _mm512_fmadd_ps(va0, vv, _mm512_loadu_ps(op0 + d)));
            _mm512_storeu_ps(op1 + d, _mm512_fmadd_ps(va1, vv, _mm512_loadu_ps(op1 + d)));
            _mm512_storeu_ps(op2 + d, _mm512_fmadd_ps(va2, vv, _mm512_loadu_ps(op2 + d)));
            _mm512_storeu_ps(op3 + d, _mm512_fmadd_ps(va3, vv, _mm512_loadu_ps(op3 + d)));
            _mm512_storeu_ps(op4 + d, _mm512_fmadd_ps(va4, vv, _mm512_loadu_ps(op4 + d)));
            _mm512_storeu_ps(op5 + d, _mm512_fmadd_ps(va5, vv, _mm512_loadu_ps(op5 + d)));
            _mm512_storeu_ps(op6 + d, _mm512_fmadd_ps(va6, vv, _mm512_loadu_ps(op6 + d)));
            _mm512_storeu_ps(op7 + d, _mm512_fmadd_ps(va7, vv, _mm512_loadu_ps(op7 + d)));
        }
    } else {
        for (; d + 16u <= n; d += 16u) {
            const __m512 vv = _mm512_loadu_ps(v + d);
            if (mask & 0x01u) _mm512_storeu_ps(op0 + d, _mm512_fmadd_ps(va0, vv, _mm512_loadu_ps(op0 + d)));
            if (mask & 0x02u) _mm512_storeu_ps(op1 + d, _mm512_fmadd_ps(va1, vv, _mm512_loadu_ps(op1 + d)));
            if (mask & 0x04u) _mm512_storeu_ps(op2 + d, _mm512_fmadd_ps(va2, vv, _mm512_loadu_ps(op2 + d)));
            if (mask & 0x08u) _mm512_storeu_ps(op3 + d, _mm512_fmadd_ps(va3, vv, _mm512_loadu_ps(op3 + d)));
            if (mask & 0x10u) _mm512_storeu_ps(op4 + d, _mm512_fmadd_ps(va4, vv, _mm512_loadu_ps(op4 + d)));
            if (mask & 0x20u) _mm512_storeu_ps(op5 + d, _mm512_fmadd_ps(va5, vv, _mm512_loadu_ps(op5 + d)));
            if (mask & 0x40u) _mm512_storeu_ps(op6 + d, _mm512_fmadd_ps(va6, vv, _mm512_loadu_ps(op6 + d)));
            if (mask & 0x80u) _mm512_storeu_ps(op7 + d, _mm512_fmadd_ps(va7, vv, _mm512_loadu_ps(op7 + d)));
        }
    }
#elif defined(__AVX2__)
    const __m256 va0 = _mm256_set1_ps(alphas[0]);
    const __m256 va1 = _mm256_set1_ps(alphas[1]);
    const __m256 va2 = _mm256_set1_ps(alphas[2]);
    const __m256 va3 = _mm256_set1_ps(alphas[3]);
    const __m256 va4 = _mm256_set1_ps(alphas[4]);
    const __m256 va5 = _mm256_set1_ps(alphas[5]);
    const __m256 va6 = _mm256_set1_ps(alphas[6]);
    const __m256 va7 = _mm256_set1_ps(alphas[7]);
    if (mask == 0xFFu) {
        for (; d + 8u <= n; d += 8u) {
            const __m256 vv = _mm256_loadu_ps(v + d);
            _mm256_storeu_ps(op0 + d, _mm256_fmadd_ps(va0, vv, _mm256_loadu_ps(op0 + d)));
            _mm256_storeu_ps(op1 + d, _mm256_fmadd_ps(va1, vv, _mm256_loadu_ps(op1 + d)));
            _mm256_storeu_ps(op2 + d, _mm256_fmadd_ps(va2, vv, _mm256_loadu_ps(op2 + d)));
            _mm256_storeu_ps(op3 + d, _mm256_fmadd_ps(va3, vv, _mm256_loadu_ps(op3 + d)));
            _mm256_storeu_ps(op4 + d, _mm256_fmadd_ps(va4, vv, _mm256_loadu_ps(op4 + d)));
            _mm256_storeu_ps(op5 + d, _mm256_fmadd_ps(va5, vv, _mm256_loadu_ps(op5 + d)));
            _mm256_storeu_ps(op6 + d, _mm256_fmadd_ps(va6, vv, _mm256_loadu_ps(op6 + d)));
            _mm256_storeu_ps(op7 + d, _mm256_fmadd_ps(va7, vv, _mm256_loadu_ps(op7 + d)));
        }
    } else {
        for (; d + 8u <= n; d += 8u) {
            const __m256 vv = _mm256_loadu_ps(v + d);
            if (mask & 0x01u) _mm256_storeu_ps(op0 + d, _mm256_fmadd_ps(va0, vv, _mm256_loadu_ps(op0 + d)));
            if (mask & 0x02u) _mm256_storeu_ps(op1 + d, _mm256_fmadd_ps(va1, vv, _mm256_loadu_ps(op1 + d)));
            if (mask & 0x04u) _mm256_storeu_ps(op2 + d, _mm256_fmadd_ps(va2, vv, _mm256_loadu_ps(op2 + d)));
            if (mask & 0x08u) _mm256_storeu_ps(op3 + d, _mm256_fmadd_ps(va3, vv, _mm256_loadu_ps(op3 + d)));
            if (mask & 0x10u) _mm256_storeu_ps(op4 + d, _mm256_fmadd_ps(va4, vv, _mm256_loadu_ps(op4 + d)));
            if (mask & 0x20u) _mm256_storeu_ps(op5 + d, _mm256_fmadd_ps(va5, vv, _mm256_loadu_ps(op5 + d)));
            if (mask & 0x40u) _mm256_storeu_ps(op6 + d, _mm256_fmadd_ps(va6, vv, _mm256_loadu_ps(op6 + d)));
            if (mask & 0x80u) _mm256_storeu_ps(op7 + d, _mm256_fmadd_ps(va7, vv, _mm256_loadu_ps(op7 + d)));
        }
    }
#endif
    for (; d < n; ++d) {
        const float vv = v[d];
        if (mask & 0x01u) op0[d] += alphas[0] * vv;
        if (mask & 0x02u) op1[d] += alphas[1] * vv;
        if (mask & 0x04u) op2[d] += alphas[2] * vv;
        if (mask & 0x08u) op3[d] += alphas[3] * vv;
        if (mask & 0x10u) op4[d] += alphas[4] * vv;
        if (mask & 0x20u) op5[d] += alphas[5] * vv;
        if (mask & 0x40u) op6[d] += alphas[6] * vv;
        if (mask & 0x80u) op7[d] += alphas[7] * vv;
    }
}

void ds41_argmax_f32(const float* x, uint32_t n, uint32_t& out_best_idx, float& out_best_val) noexcept {
    out_best_idx = 0u;
    out_best_val = -std::numeric_limits<float>::infinity();
    if (!x || n == 0u) return;

    float max_val = -std::numeric_limits<float>::infinity();
    uint32_t i = 0u;
#if defined(__AVX512F__)
    __m512 m0 = _mm512_set1_ps(max_val);
    __m512 m1 = _mm512_set1_ps(max_val);
    __m512 m2 = _mm512_set1_ps(max_val);
    __m512 m3 = _mm512_set1_ps(max_val);
    for (; i + 64u <= n; i += 64u) {
        m0 = _mm512_max_ps(_mm512_loadu_ps(x + i + 0u), m0);
        m1 = _mm512_max_ps(_mm512_loadu_ps(x + i + 16u), m1);
        m2 = _mm512_max_ps(_mm512_loadu_ps(x + i + 32u), m2);
        m3 = _mm512_max_ps(_mm512_loadu_ps(x + i + 48u), m3);
    }
    __m512 mall = _mm512_max_ps(_mm512_max_ps(m0, m1), _mm512_max_ps(m2, m3));
    for (; i + 16u <= n; i += 16u) {
        mall = _mm512_max_ps(_mm512_loadu_ps(x + i), mall);
    }
    max_val = _mm512_reduce_max_ps(mall);
#elif defined(__AVX2__)
    __m256 m0 = _mm256_set1_ps(max_val);
    __m256 m1 = _mm256_set1_ps(max_val);
    __m256 m2 = _mm256_set1_ps(max_val);
    __m256 m3 = _mm256_set1_ps(max_val);
    for (; i + 32u <= n; i += 32u) {
        m0 = _mm256_max_ps(_mm256_loadu_ps(x + i + 0u), m0);
        m1 = _mm256_max_ps(_mm256_loadu_ps(x + i + 8u), m1);
        m2 = _mm256_max_ps(_mm256_loadu_ps(x + i + 16u), m2);
        m3 = _mm256_max_ps(_mm256_loadu_ps(x + i + 24u), m3);
    }
    __m256 mall = _mm256_max_ps(_mm256_max_ps(m0, m1), _mm256_max_ps(m2, m3));
    for (; i + 8u <= n; i += 8u) {
        mall = _mm256_max_ps(_mm256_loadu_ps(x + i), mall);
    }
    const __m128 lo = _mm256_castps256_ps128(mall);
    const __m128 hi = _mm256_extractf128_ps(mall, 1);
    const __m128 mx4 = _mm_max_ps(lo, hi);
    const __m128 mx2 = _mm_max_ps(mx4, _mm_movehl_ps(mx4, mx4));
    max_val = _mm_cvtss_f32(_mm_max_ss(mx2, _mm_shuffle_ps(mx2, mx2, 1)));
#endif
    for (; i < n; ++i) {
        if (x[i] > max_val) max_val = x[i];
    }

    if (std::isnan(max_val) || max_val == -std::numeric_limits<float>::infinity()) {
        return;
    }

    uint32_t j = 0u;
#if defined(__AVX512F__)
    const __m512 vtarget = _mm512_set1_ps(max_val);
    for (; j + 16u <= n; j += 16u) {
        const __mmask16 eq = _mm512_cmp_ps_mask(_mm512_loadu_ps(x + j), vtarget, _CMP_EQ_OQ);
        if (eq != 0u) {
            out_best_idx = j + static_cast<uint32_t>(std::countr_zero(static_cast<uint32_t>(eq)));
            out_best_val = max_val;
            return;
        }
    }
#elif defined(__AVX2__)
    const __m256 vtarget = _mm256_set1_ps(max_val);
    for (; j + 8u <= n; j += 8u) {
        const int eq = _mm256_movemask_ps(_mm256_cmp_ps(_mm256_loadu_ps(x + j), vtarget, _CMP_EQ_OQ));
        if (eq != 0) {
            out_best_idx = j + static_cast<uint32_t>(std::countr_zero(static_cast<uint32_t>(eq)));
            out_best_val = max_val;
            return;
        }
    }
#endif
    for (; j < n; ++j) {
        if (x[j] == max_val) {
            out_best_idx = j;
            out_best_val = max_val;
            return;
        }
    }
}

float ds41_softmax_prob_cutoff_f32(const float* logits, uint32_t n, uint32_t target_idx, float max_l, float cutoff_delta) noexcept {
    if (!logits || n == 0u || target_idx >= n || !std::isfinite(max_l)) return 0.0f;
    const float cutoff = max_l - cutoff_delta;
    const float tgt_val = logits[target_idx];
    if (std::isnan(tgt_val) || tgt_val < cutoff) return 0.0f;

    double se = 0.0;
    uint32_t v = 0u;
#if defined(__AVX512F__)
    const __m512 vcut = _mm512_set1_ps(cutoff);
    for (; v + 16u <= n; v += 16u) {
        uint32_t mask = static_cast<uint32_t>(_mm512_cmp_ps_mask(_mm512_loadu_ps(logits + v), vcut, _CMP_GE_OQ));
        while (mask != 0u) {
            const uint32_t bit = static_cast<uint32_t>(std::countr_zero(mask));
            se += std::exp(static_cast<double>(logits[v + bit] - max_l));
            mask &= (mask - 1u);
        }
    }
#elif defined(__AVX2__)
    const __m256 vcut = _mm256_set1_ps(cutoff);
    for (; v + 8u <= n; v += 8u) {
        uint32_t mask = static_cast<uint32_t>(_mm256_movemask_ps(_mm256_cmp_ps(_mm256_loadu_ps(logits + v), vcut, _CMP_GE_OQ)));
        while (mask != 0u) {
            const uint32_t bit = static_cast<uint32_t>(std::countr_zero(mask));
            se += std::exp(static_cast<double>(logits[v + bit] - max_l));
            mask &= (mask - 1u);
        }
    }
#endif
    for (; v < n; ++v) {
        const float lv = logits[v];
        if (lv >= cutoff) se += std::exp(static_cast<double>(lv - max_l));
    }
    return (se > 0.0) ? static_cast<float>(std::exp(static_cast<double>(tgt_val - max_l)) / se) : 0.0f;
}

bool ds41_hc_mixes(const float* x_stream,
                   const Ds41TensorView* hc_fn,
                   const float* hc_scale_3,
                   const float* hc_base_24,
                   uint32_t dim,
                   uint32_t B,
                   float* out_pre_4,
                   float* out_post_4,
                   float* out_comb_16) {
    if (!hc_fn || !hc_fn->ptr || !hc_scale_3 || !hc_base_24 || B == 0u) return false;
    const uint32_t flat_dim = 4u * dim;
    thread_local std::vector<float> x_norm;
    x_norm.resize(static_cast<size_t>(B) * flat_dim);
    for (uint32_t b = 0; b < B; ++b) {
        const float* xs = x_stream + static_cast<size_t>(b) * flat_dim;
        float* xn = x_norm.data() + static_cast<size_t>(b) * flat_dim;
        const double ss = sum_sq_f64_simd(xs, flat_dim);
        const float inv = 1.0f / std::sqrt(static_cast<float>(ss / static_cast<double>(flat_dim)) + 1e-20f);
        uint32_t i = 0u;
#if defined(__AVX512F__)
        const __m512 vinv = _mm512_set1_ps(inv);
        for (; i + 16u <= flat_dim; i += 16u) {
            _mm512_storeu_ps(xn + i, _mm512_mul_ps(_mm512_loadu_ps(xs + i), vinv));
        }
#elif defined(__AVX2__)
        const __m256 vinv = _mm256_set1_ps(inv);
        for (; i + 8u <= flat_dim; i += 8u) {
            _mm256_storeu_ps(xn + i, _mm256_mul_ps(_mm256_loadu_ps(xs + i), vinv));
        }
#endif
        for (; i < flat_dim; ++i) {
            xn[i] = xs[i] * inv;
        }
    }

    thread_local std::vector<float> raw;
    raw.assign(static_cast<size_t>(B) * 24u, 0.0f);
    if (!ds41_tensor_matvec_batch(hc_fn, nullptr, x_norm.data(), flat_dim, 0u,
                                  raw.data(), 24u, 0u, 24u, flat_dim, 0u, B)) {
        return false;
    }

    constexpr float kHcEps = 1e-6f;
    for (uint32_t b = 0; b < B; ++b) {
        const float* r = raw.data() + static_cast<size_t>(b) * 24u;
        float* pre = out_pre_4 + static_cast<size_t>(b) * 4u;
        float* post = out_post_4 + static_cast<size_t>(b) * 4u;
        float* comb = out_comb_16 + static_cast<size_t>(b) * 16u;

        for (uint32_t i = 0; i < 4u; ++i) {
            const float z_pre = r[i] * hc_scale_3[0] + hc_base_24[i];
            pre[i] = 1.0f / (1.0f + std::exp(-z_pre)) + kHcEps;
            const float z_post = r[4u + i] * hc_scale_3[1] + hc_base_24[4u + i];
            post[i] = 2.0f / (1.0f + std::exp(-z_post));
        }

        float H[4][4]{};
        for (uint32_t row = 0; row < 4u; ++row) {
            float zrow[4];
            float m = -1e30f;
            for (uint32_t col = 0; col < 4u; ++col) {
                zrow[col] = r[8u + row * 4u + col] * hc_scale_3[2] + hc_base_24[8u + row * 4u + col];
                if (zrow[col] > m) m = zrow[col];
            }
            float sum = 0.0f;
            for (uint32_t col = 0; col < 4u; ++col) {
                zrow[col] = std::exp(zrow[col] - m);
                sum += zrow[col];
            }
            const float inv = 1.0f / sum;
            for (uint32_t col = 0; col < 4u; ++col) {
                H[row][col] = zrow[col] * inv + kHcEps;
            }
        }
        // Kernel kernel_1214.py: initial col_norm then (sinkhorn_iters - 1) passes of (row_norm, col_norm).
        for (int col = 0; col < 4; ++col) {
            const float s = H[0][col] + H[1][col] + H[2][col] + H[3][col] + kHcEps;
            const float inv = 1.0f / s;
            for (int row = 0; row < 4; ++row) H[row][col] *= inv;
        }
        for (int it = 0; it < 19; ++it) {
            for (int row = 0; row < 4; ++row) {
                const float s = H[row][0] + H[row][1] + H[row][2] + H[row][3] + kHcEps;
                const float inv = 1.0f / s;
                for (int col = 0; col < 4; ++col) H[row][col] *= inv;
            }
            for (int col = 0; col < 4; ++col) {
                const float s = H[0][col] + H[1][col] + H[2][col] + H[3][col] + kHcEps;
                const float inv = 1.0f / s;
                for (int row = 0; row < 4; ++row) H[row][col] *= inv;
            }
        }
        std::memcpy(comb, &H[0][0], 16u * sizeof(float));
    }
    return true;
}

void ds41_hc_pre(const float* x_stream, const float* pre_4, uint32_t dim, uint32_t B, float* h_out) noexcept {
    for (uint32_t b = 0; b < B; ++b) {
        const float* xs = x_stream + static_cast<size_t>(b) * 4u * dim;
        const float* pre = pre_4 + static_cast<size_t>(b) * 4u;
        float* ho = h_out + static_cast<size_t>(b) * dim;
        const float p0 = pre[0], p1 = pre[1], p2 = pre[2], p3 = pre[3];
        const float* s0 = xs + 0u * dim;
        const float* s1 = xs + 1u * dim;
        const float* s2 = xs + 2u * dim;
        const float* s3 = xs + 3u * dim;
        uint32_t d = 0u;
#if defined(__AVX512F__)
        const __m512 vp0 = _mm512_set1_ps(p0);
        const __m512 vp1 = _mm512_set1_ps(p1);
        const __m512 vp2 = _mm512_set1_ps(p2);
        const __m512 vp3 = _mm512_set1_ps(p3);
        for (; d + 16u <= dim; d += 16u) {
            __m512 acc = _mm512_mul_ps(vp0, _mm512_loadu_ps(s0 + d));
            acc = _mm512_fmadd_ps(vp1, _mm512_loadu_ps(s1 + d), acc);
            acc = _mm512_fmadd_ps(vp2, _mm512_loadu_ps(s2 + d), acc);
            acc = _mm512_fmadd_ps(vp3, _mm512_loadu_ps(s3 + d), acc);
            _mm512_storeu_ps(ho + d, acc);
        }
#elif defined(__AVX2__)
        const __m256 vp0 = _mm256_set1_ps(p0);
        const __m256 vp1 = _mm256_set1_ps(p1);
        const __m256 vp2 = _mm256_set1_ps(p2);
        const __m256 vp3 = _mm256_set1_ps(p3);
        for (; d + 8u <= dim; d += 8u) {
            __m256 acc = _mm256_mul_ps(vp0, _mm256_loadu_ps(s0 + d));
            acc = _mm256_fmadd_ps(vp1, _mm256_loadu_ps(s1 + d), acc);
            acc = _mm256_fmadd_ps(vp2, _mm256_loadu_ps(s2 + d), acc);
            acc = _mm256_fmadd_ps(vp3, _mm256_loadu_ps(s3 + d), acc);
            _mm256_storeu_ps(ho + d, acc);
        }
#endif
        for (; d < dim; ++d) {
            ho[d] = p0 * s0[d] + p1 * s1[d] + p2 * s2[d] + p3 * s3[d];
        }
    }
}

void ds41_hc_post(float* x_stream, const float* branch_out, const float* comb_16, const float* post_4, uint32_t dim, uint32_t B) noexcept {
    for (uint32_t b = 0; b < B; ++b) {
        float* xs = x_stream + static_cast<size_t>(b) * 4u * dim;
        const float* bo = branch_out + static_cast<size_t>(b) * dim;
        const float* comb = comb_16 + static_cast<size_t>(b) * 16u;
        const float* post = post_4 + static_cast<size_t>(b) * 4u;
        float* s0 = xs + 0u * dim;
        float* s1 = xs + 1u * dim;
        float* s2 = xs + 2u * dim;
        float* s3 = xs + 3u * dim;
        uint32_t d = 0u;
#if defined(__AVX512F__)
        const __m512 vc00 = _mm512_set1_ps(comb[0]),  vc10 = _mm512_set1_ps(comb[4]),  vc20 = _mm512_set1_ps(comb[8]),  vc30 = _mm512_set1_ps(comb[12]), vp0 = _mm512_set1_ps(post[0]);
        const __m512 vc01 = _mm512_set1_ps(comb[1]),  vc11 = _mm512_set1_ps(comb[5]),  vc21 = _mm512_set1_ps(comb[9]),  vc31 = _mm512_set1_ps(comb[13]), vp1 = _mm512_set1_ps(post[1]);
        const __m512 vc02 = _mm512_set1_ps(comb[2]),  vc12 = _mm512_set1_ps(comb[6]),  vc22 = _mm512_set1_ps(comb[10]), vc32 = _mm512_set1_ps(comb[14]), vp2 = _mm512_set1_ps(post[2]);
        const __m512 vc03 = _mm512_set1_ps(comb[3]),  vc13 = _mm512_set1_ps(comb[7]),  vc23 = _mm512_set1_ps(comb[11]), vc33 = _mm512_set1_ps(comb[15]), vp3 = _mm512_set1_ps(post[3]);
        for (; d + 16u <= dim; d += 16u) {
            const __m512 x0 = _mm512_loadu_ps(s0 + d);
            const __m512 x1 = _mm512_loadu_ps(s1 + d);
            const __m512 x2 = _mm512_loadu_ps(s2 + d);
            const __m512 x3 = _mm512_loadu_ps(s3 + d);
            const __m512 bv = _mm512_loadu_ps(bo + d);
            _mm512_storeu_ps(s0 + d, _mm512_fmadd_ps(vp0, bv, _mm512_fmadd_ps(vc30, x3, _mm512_fmadd_ps(vc20, x2, _mm512_fmadd_ps(vc10, x1, _mm512_mul_ps(vc00, x0))))));
            _mm512_storeu_ps(s1 + d, _mm512_fmadd_ps(vp1, bv, _mm512_fmadd_ps(vc31, x3, _mm512_fmadd_ps(vc21, x2, _mm512_fmadd_ps(vc11, x1, _mm512_mul_ps(vc01, x0))))));
            _mm512_storeu_ps(s2 + d, _mm512_fmadd_ps(vp2, bv, _mm512_fmadd_ps(vc32, x3, _mm512_fmadd_ps(vc22, x2, _mm512_fmadd_ps(vc12, x1, _mm512_mul_ps(vc02, x0))))));
            _mm512_storeu_ps(s3 + d, _mm512_fmadd_ps(vp3, bv, _mm512_fmadd_ps(vc33, x3, _mm512_fmadd_ps(vc23, x2, _mm512_fmadd_ps(vc13, x1, _mm512_mul_ps(vc03, x0))))));
        }
#elif defined(__AVX2__)
        const __m256 vc00 = _mm256_set1_ps(comb[0]),  vc10 = _mm256_set1_ps(comb[4]),  vc20 = _mm256_set1_ps(comb[8]),  vc30 = _mm256_set1_ps(comb[12]), vp0 = _mm256_set1_ps(post[0]);
        const __m256 vc01 = _mm256_set1_ps(comb[1]),  vc11 = _mm256_set1_ps(comb[5]),  vc21 = _mm256_set1_ps(comb[9]),  vc31 = _mm256_set1_ps(comb[13]), vp1 = _mm256_set1_ps(post[1]);
        const __m256 vc02 = _mm256_set1_ps(comb[2]),  vc12 = _mm256_set1_ps(comb[6]),  vc22 = _mm256_set1_ps(comb[10]), vc32 = _mm256_set1_ps(comb[14]), vp2 = _mm256_set1_ps(post[2]);
        const __m256 vc03 = _mm256_set1_ps(comb[3]),  vc13 = _mm256_set1_ps(comb[7]),  vc23 = _mm256_set1_ps(comb[11]), vc33 = _mm256_set1_ps(comb[15]), vp3 = _mm256_set1_ps(post[3]);
        for (; d + 8u <= dim; d += 8u) {
            const __m256 x0 = _mm256_loadu_ps(s0 + d);
            const __m256 x1 = _mm256_loadu_ps(s1 + d);
            const __m256 x2 = _mm256_loadu_ps(s2 + d);
            const __m256 x3 = _mm256_loadu_ps(s3 + d);
            const __m256 bv = _mm256_loadu_ps(bo + d);
            _mm256_storeu_ps(s0 + d, _mm256_fmadd_ps(vp0, bv, _mm256_fmadd_ps(vc30, x3, _mm256_fmadd_ps(vc20, x2, _mm256_fmadd_ps(vc10, x1, _mm256_mul_ps(vc00, x0))))));
            _mm256_storeu_ps(s1 + d, _mm256_fmadd_ps(vp1, bv, _mm256_fmadd_ps(vc31, x3, _mm256_fmadd_ps(vc21, x2, _mm256_fmadd_ps(vc11, x1, _mm256_mul_ps(vc01, x0))))));
            _mm256_storeu_ps(s2 + d, _mm256_fmadd_ps(vp2, bv, _mm256_fmadd_ps(vc32, x3, _mm256_fmadd_ps(vc22, x2, _mm256_fmadd_ps(vc12, x1, _mm256_mul_ps(vc02, x0))))));
            _mm256_storeu_ps(s3 + d, _mm256_fmadd_ps(vp3, bv, _mm256_fmadd_ps(vc33, x3, _mm256_fmadd_ps(vc23, x2, _mm256_fmadd_ps(vc13, x1, _mm256_mul_ps(vc03, x0))))));
        }
#endif
        for (; d < dim; ++d) {
            const float x0 = s0[d], x1 = s1[d], x2 = s2[d], x3 = s3[d];
            const float bv = bo[d];
            s0[d] = comb[0] * x0 + comb[4] * x1 + comb[8]  * x2 + comb[12] * x3 + post[0] * bv;
            s1[d] = comb[1] * x0 + comb[5] * x1 + comb[9]  * x2 + comb[13] * x3 + post[1] * bv;
            s2[d] = comb[2] * x0 + comb[6] * x1 + comb[10] * x2 + comb[14] * x3 + post[2] * bv;
            s3[d] = comb[3] * x0 + comb[7] * x1 + comb[11] * x2 + comb[15] * x3 + post[3] * bv;
        }
    }
}

bool ds41_cpu_has_avx512_vnni() noexcept {
    static const bool supported = []() noexcept -> bool {
#ifdef _MSC_VER
        int info[4]{};
        __cpuid(info, 0);
        if (info[0] < 7) return false;
        __cpuid(info, 1);
        constexpr int kOsxsaveAvxF16c = (1 << 27) | (1 << 28) | (1 << 29);
        if ((info[2] & kOsxsaveAvxF16c) != kOsxsaveAvxF16c) return false;
        if ((_xgetbv(0) & 0xE6ULL) != 0xE6ULL) return false;
        __cpuidex(info, 7, 0);
        constexpr int kAvx512Core = (1 << 16) | (1 << 17) | (1 << 30) | (1 << 31);
        if ((info[1] & kAvx512Core) != kAvx512Core) return false;
        return (info[2] & (1 << 11)) != 0;
#elif defined(__x86_64__) || defined(__i386__)
        return __builtin_cpu_supports("avx512f") &&
               __builtin_cpu_supports("avx512bw") &&
               __builtin_cpu_supports("avx512vl") &&
               __builtin_cpu_supports("avx512dq") &&
               __builtin_cpu_supports("avx512vnni") &&
               __builtin_cpu_supports("f16c");
#else
        return false;
#endif
    }();
    return supported;
}

bool ds41_cpu_has_avx512_bf16() noexcept {
    static const bool supported = []() noexcept -> bool {
        if (!ds41_cpu_has_avx512_vnni()) return false;
#ifdef _MSC_VER
        int info[4]{};
        __cpuidex(info, 7, 0);
        if (info[0] < 1) return false;
        __cpuidex(info, 7, 1);
        return (info[0] & (1 << 5)) != 0;
#elif defined(__x86_64__) || defined(__i386__)
        return __builtin_cpu_supports("avx512bf16");
#else
        return false;
#endif
    }();
    return supported;
}

bool ds41_q8_64_quantize_matrix(const Ds41TensorView* src,
                                std::vector<int8_t>& out_q8,
                                std::vector<float>& out_scales,
                                const Ds41TensorView* scale) {
    if (!src || !src->ptr || src->shape.size() != 2u) return false;
    const uint32_t rows = static_cast<uint32_t>(src->shape[0]);
    const uint32_t cols = static_cast<uint32_t>(src->shape[1]);
    if (rows == 0u || cols == 0u || (cols % 64u) != 0u) return false;
    const uint32_t nb = cols / 64u;
    const bool is_bf16 = (src->dtype == "BF16");
    const bool is_f32 = (src->dtype == "F32");
    const bool is_fp8 = (src->dtype == "F8_E4M3");
    if (!is_bf16 && !is_f32 && !is_fp8) return false;

    uint32_t scale_cols = 0u;
    if (is_fp8) {
        if (!scale || !scale->ptr || scale->shape.size() < 2u) return false;
        scale_cols = static_cast<uint32_t>(scale->shape[1]);
        const uint32_t need_sc_cols = (cols + 31u) / 32u;
        const size_t need_sc_rows = static_cast<size_t>((rows - 1u) / 32u) + 1u;
        if (scale_cols < need_sc_cols || src->nbytes < static_cast<size_t>(rows) * cols ||
            scale->nbytes < (need_sc_rows - 1u) * scale_cols + need_sc_cols) {
            return false;
        }
    }

    out_q8.resize(static_cast<size_t>(rows) * cols);
    out_scales.resize(static_cast<size_t>(rows) * nb);
    const bool use_vnni = ds41_cpu_has_avx512_vnni();

#pragma omp parallel for schedule(static) if(rows >= 64)
    for (int64_t r = 0; r < static_cast<int64_t>(rows); ++r) {
        std::vector<float> tmp;
        const float* row_f = nullptr;
        if (is_f32) {
            row_f = reinterpret_cast<const float*>(src->ptr) + static_cast<size_t>(r) * cols;
        } else if (is_fp8) {
            tmp.resize(cols);
            const uint8_t* wr = src->ptr + static_cast<size_t>(r) * cols;
            const uint8_t* sr = scale->ptr + (static_cast<size_t>(r) / 32u) * scale_cols;
            ds41_dequant_fp8_e4m3_ue8m0(wr, sr, tmp.data(), cols, 32u);
            row_f = tmp.data();
        } else {
            tmp.resize(cols);
            const uint16_t* src_bf = reinterpret_cast<const uint16_t*>(src->ptr) + static_cast<size_t>(r) * cols;
            ds41_bf16_to_f32(src_bf, tmp.data(), cols);
            row_f = tmp.data();
        }
        quantize_q8_64_linear(row_f, nb,
                              out_q8.data() + static_cast<size_t>(r) * cols,
                              out_scales.data() + static_cast<size_t>(r) * nb,
                              nullptr,
                              use_vnni);
    }
    return true;
}

void ds41_q8_64_matvec_batch(const int8_t* w_q8,
                             const float* w_sc,
                             const float* x,
                             uint32_t x_stride,
                             uint32_t x_col_offset,
                             float* y,
                             uint32_t y_stride,
                             uint32_t y_col_offset,
                             uint32_t rows,
                             uint32_t cols,
                             uint32_t B) {
    if (!w_q8 || !w_sc || B == 0u || rows == 0u || cols == 0u || (cols % 64u) != 0u) return;
    const uint32_t nb = cols / 64u;
    const uint32_t ys = (y_stride == 0u) ? rows : y_stride;
    const bool use_vnni = ds41_cpu_has_avx512_vnni();
    const uint32_t b_chunk = use_vnni ? 9u : 5u;

    thread_local std::vector<int8_t> tl_xq;
    thread_local std::vector<float> tl_xsc;
    thread_local std::vector<float> tl_xcorr;
    tl_xq.resize(static_cast<size_t>(B) * cols);
    tl_xsc.resize(static_cast<size_t>(B) * nb);
    if (use_vnni) tl_xcorr.resize(static_cast<size_t>(B) * nb);
    for (uint32_t b = 0; b < B; ++b) {
        quantize_q8_64_linear(x + static_cast<size_t>(b) * x_stride + x_col_offset,
                              nb,
                              tl_xq.data() + static_cast<size_t>(b) * cols,
                              tl_xsc.data() + static_cast<size_t>(b) * nb,
                              use_vnni ? (tl_xcorr.data() + static_cast<size_t>(b) * nb) : nullptr,
                              use_vnni);
    }
    const int8_t* xq_ptr = tl_xq.data();
    const float* xsc_ptr = tl_xsc.data();
    const float* xcorr_ptr = use_vnni ? tl_xcorr.data() : nullptr;
    if (use_vnni) {
        const uint32_t b_chunk_4r = 4u;
        const uint32_t row_quads = rows / 4u;
        const bool has_qtail = (rows & 3u) != 0u;
        const uint32_t q_tasks = row_quads + (has_qtail ? 1u : 0u);
#pragma omp parallel for schedule(dynamic, 8) if(rows >= 16)
        for (int64_t ti = 0; ti < static_cast<int64_t>(q_tasks); ++ti) {
            const uint32_t r0 = static_cast<uint32_t>(ti) * 4u;
            if (static_cast<uint32_t>(ti) < row_quads) {
                const int8_t* wr0 = w_q8 + static_cast<size_t>(r0) * cols;
                const float* ws0 = w_sc + static_cast<size_t>(r0) * nb;
                for (uint32_t t0 = 0u; t0 < B; t0 += b_chunk_4r) {
                    const uint32_t cnt = std::min<uint32_t>(b_chunk_4r, B - t0);
                    const int8_t* xq_ptrs[4]{};
                    const float* xsc_ptrs[4]{};
                    const float* xcorr_ptrs[4]{};
                    for (uint32_t t = 0; t < cnt; ++t) {
                        xq_ptrs[t] = xq_ptr + static_cast<size_t>(t0 + t) * cols;
                        xsc_ptrs[t] = xsc_ptr + static_cast<size_t>(t0 + t) * nb;
                        xcorr_ptrs[t] = xcorr_ptr + static_cast<size_t>(t0 + t) * nb;
                    }
                    float out0[4]{}, out1[4]{}, out2[4]{}, out3[4]{};
                    detail::q8_64_multi_dot_4r_avx512(
                        wr0 + 0u * cols, ws0 + 0u * nb,
                        wr0 + 1u * cols, ws0 + 1u * nb,
                        wr0 + 2u * cols, ws0 + 2u * nb,
                        wr0 + 3u * cols, ws0 + 3u * nb,
                        xq_ptrs, xsc_ptrs, xcorr_ptrs, cnt, nb, out0, out1, out2, out3);
                    for (uint32_t t = 0; t < cnt; ++t) {
                        const size_t y_base = static_cast<size_t>(t0 + t) * ys + y_col_offset + static_cast<size_t>(r0);
                        y[y_base + 0u] = out0[t];
                        y[y_base + 1u] = out1[t];
                        y[y_base + 2u] = out2[t];
                        y[y_base + 3u] = out3[t];
                    }
                }
            } else {
                const uint32_t rem_rows = rows - r0;
                for (uint32_t tr = 0u; tr < rem_rows; ++tr) {
                    const uint32_t rr = r0 + tr;
                    const int8_t* wr = w_q8 + static_cast<size_t>(rr) * cols;
                    const float* ws = w_sc + static_cast<size_t>(rr) * nb;
                    for (uint32_t t0 = 0u; t0 < B; t0 += b_chunk) {
                        const uint32_t cnt = std::min<uint32_t>(b_chunk, B - t0);
                        const int8_t* xq_ptrs[9]{};
                        const float* xsc_ptrs[9]{};
                        const float* xcorr_ptrs[9]{};
                        for (uint32_t t = 0; t < cnt; ++t) {
                            xq_ptrs[t] = xq_ptr + static_cast<size_t>(t0 + t) * cols;
                            xsc_ptrs[t] = xsc_ptr + static_cast<size_t>(t0 + t) * nb;
                            xcorr_ptrs[t] = xcorr_ptr + static_cast<size_t>(t0 + t) * nb;
                        }
                        float out_y[9]{};
                        q8_64_multi_dot(wr, ws, xq_ptrs, xsc_ptrs, xcorr_ptrs, cnt, nb, out_y, true);
                        for (uint32_t t = 0; t < cnt; ++t) {
                            y[static_cast<size_t>(t0 + t) * ys + y_col_offset + static_cast<size_t>(rr)] = out_y[t];
                        }
                    }
                }
            }
        }
        return;
    }
    const uint32_t row_pairs = rows / 2u;
    const bool has_tail = (rows & 1u) != 0u;
    const uint32_t total_tasks = row_pairs + (has_tail ? 1u : 0u);

#pragma omp parallel for schedule(dynamic, 16) if(rows >= 16)
    for (int64_t ti = 0; ti < static_cast<int64_t>(total_tasks); ++ti) {
        const uint32_t r0 = static_cast<uint32_t>(ti) * 2u;
        if (static_cast<uint32_t>(ti) < row_pairs) {
            const int8_t* wr0 = w_q8 + static_cast<size_t>(r0) * cols;
            const float* ws0 = w_sc + static_cast<size_t>(r0) * nb;
            const int8_t* wr1 = wr0 + cols;
            const float* ws1 = ws0 + nb;
            for (uint32_t t0 = 0u; t0 < B; t0 += b_chunk) {
                const uint32_t cnt = std::min<uint32_t>(b_chunk, B - t0);
                const int8_t* xq_ptrs[9]{};
                const float* xsc_ptrs[9]{};
                const float* xcorr_ptrs[9]{};
                for (uint32_t t = 0; t < cnt; ++t) {
                    xq_ptrs[t] = xq_ptr + static_cast<size_t>(t0 + t) * cols;
                    xsc_ptrs[t] = xsc_ptr + static_cast<size_t>(t0 + t) * nb;
                    if (xcorr_ptr) xcorr_ptrs[t] = xcorr_ptr + static_cast<size_t>(t0 + t) * nb;
                }
                float out0[9]{}, out1[9]{};
                q8_64_multi_dot_2r(wr0, ws0, wr1, ws1, xq_ptrs, xsc_ptrs, xcorr_ptr ? xcorr_ptrs : nullptr,
                                   cnt, nb, out0, out1, use_vnni);
                for (uint32_t t = 0; t < cnt; ++t) {
                    const size_t y_base = static_cast<size_t>(t0 + t) * ys + y_col_offset + static_cast<size_t>(r0);
                    y[y_base + 0u] = out0[t];
                    y[y_base + 1u] = out1[t];
                }
            }
        } else {
            const int8_t* wr = w_q8 + static_cast<size_t>(r0) * cols;
            const float* ws = w_sc + static_cast<size_t>(r0) * nb;
            for (uint32_t t0 = 0u; t0 < B; t0 += b_chunk) {
                const uint32_t cnt = std::min<uint32_t>(b_chunk, B - t0);
                const int8_t* xq_ptrs[9]{};
                const float* xsc_ptrs[9]{};
                const float* xcorr_ptrs[9]{};
                for (uint32_t t = 0; t < cnt; ++t) {
                    xq_ptrs[t] = xq_ptr + static_cast<size_t>(t0 + t) * cols;
                    xsc_ptrs[t] = xsc_ptr + static_cast<size_t>(t0 + t) * nb;
                    if (xcorr_ptr) xcorr_ptrs[t] = xcorr_ptr + static_cast<size_t>(t0 + t) * nb;
                }
                float out_y[9]{};
                q8_64_multi_dot(wr, ws, xq_ptrs, xsc_ptrs, xcorr_ptr ? xcorr_ptrs : nullptr,
                                cnt, nb, out_y, use_vnni);
                for (uint32_t t = 0; t < cnt; ++t) {
                    y[static_cast<size_t>(t0 + t) * ys + y_col_offset + static_cast<size_t>(r0)] = out_y[t];
                }
            }
        }
    }
}

void ds41_q8_64_grouped_matvec_batch(const int8_t* w_q8,
                                     const float* w_sc,
                                     const float* x,
                                     uint32_t x_stride,
                                     uint32_t x_col_offset,
                                     uint32_t group_in_dim,
                                     float* y,
                                     uint32_t y_stride,
                                     uint32_t y_col_offset,
                                     uint32_t group_out_rows,
                                     uint32_t o_groups,
                                     uint32_t B) {
    if (!w_q8 || !w_sc || B == 0u || group_in_dim == 0u || (group_in_dim % 64u) != 0u ||
        group_out_rows == 0u || o_groups == 0u) {
        return;
    }
    const uint32_t nb = group_in_dim / 64u;
    const uint32_t total_rows = o_groups * group_out_rows;
    const uint32_t ys = (y_stride == 0u) ? total_rows : y_stride;
    const bool use_vnni = ds41_cpu_has_avx512_vnni();
    const uint32_t b_chunk = use_vnni ? 9u : 5u;

    thread_local std::vector<int8_t> tl_xq;
    thread_local std::vector<float> tl_xsc;
    thread_local std::vector<float> tl_xcorr;
    tl_xq.resize(static_cast<size_t>(o_groups) * B * group_in_dim);
    tl_xsc.resize(static_cast<size_t>(o_groups) * B * nb);
    if (use_vnni) tl_xcorr.resize(static_cast<size_t>(o_groups) * B * nb);
    for (uint32_t g = 0u; g < o_groups; ++g) {
        for (uint32_t b = 0u; b < B; ++b) {
            const size_t gb = static_cast<size_t>(g) * B + b;
            quantize_q8_64_linear(
                x + static_cast<size_t>(b) * x_stride + x_col_offset + static_cast<size_t>(g) * group_in_dim,
                nb,
                tl_xq.data() + gb * group_in_dim,
                tl_xsc.data() + gb * nb,
                use_vnni ? (tl_xcorr.data() + gb * nb) : nullptr,
                use_vnni);
        }
    }
    const int8_t* xq_ptr = tl_xq.data();
    const float* xsc_ptr = tl_xsc.data();
    const float* xcorr_ptr = use_vnni ? tl_xcorr.data() : nullptr;
    if (use_vnni) {
        const uint32_t b_chunk_4r = 4u;
        const uint32_t quads_per_g = group_out_rows / 4u;
        const bool has_qtail = (group_out_rows & 3u) != 0u;
        const uint32_t qtasks_per_g = quads_per_g + (has_qtail ? 1u : 0u);
        const uint32_t total_qtasks = o_groups * qtasks_per_g;
#pragma omp parallel for schedule(dynamic, 8) if(total_rows >= 16)
        for (int64_t ti = 0; ti < static_cast<int64_t>(total_qtasks); ++ti) {
            const uint32_t g = static_cast<uint32_t>(ti) / qtasks_per_g;
            const uint32_t lt = static_cast<uint32_t>(ti) - g * qtasks_per_g;
            const uint32_t abs_r0 = g * group_out_rows + lt * 4u;
            const size_t g_xbase = static_cast<size_t>(g) * B;
            if (lt < quads_per_g) {
                const int8_t* wr0 = w_q8 + static_cast<size_t>(abs_r0) * group_in_dim;
                const float* ws0 = w_sc + static_cast<size_t>(abs_r0) * nb;
                for (uint32_t t0 = 0u; t0 < B; t0 += b_chunk_4r) {
                    const uint32_t cnt = std::min<uint32_t>(b_chunk_4r, B - t0);
                    const int8_t* xq_ptrs[4]{};
                    const float* xsc_ptrs[4]{};
                    const float* xcorr_ptrs[4]{};
                    for (uint32_t t = 0; t < cnt; ++t) {
                        const size_t gb = g_xbase + t0 + t;
                        xq_ptrs[t] = xq_ptr + gb * group_in_dim;
                        xsc_ptrs[t] = xsc_ptr + gb * nb;
                        xcorr_ptrs[t] = xcorr_ptr + gb * nb;
                    }
                    float out0[4]{}, out1[4]{}, out2[4]{}, out3[4]{};
                    detail::q8_64_multi_dot_4r_avx512(
                        wr0 + 0u * group_in_dim, ws0 + 0u * nb,
                        wr0 + 1u * group_in_dim, ws0 + 1u * nb,
                        wr0 + 2u * group_in_dim, ws0 + 2u * nb,
                        wr0 + 3u * group_in_dim, ws0 + 3u * nb,
                        xq_ptrs, xsc_ptrs, xcorr_ptrs, cnt, nb, out0, out1, out2, out3);
                    for (uint32_t t = 0; t < cnt; ++t) {
                        const size_t y_base = static_cast<size_t>(t0 + t) * ys + y_col_offset + static_cast<size_t>(abs_r0);
                        y[y_base + 0u] = out0[t];
                        y[y_base + 1u] = out1[t];
                        y[y_base + 2u] = out2[t];
                        y[y_base + 3u] = out3[t];
                    }
                }
            } else {
                const uint32_t rem_rows = (g + 1u) * group_out_rows - abs_r0;
                for (uint32_t tr = 0u; tr < rem_rows; ++tr) {
                    const uint32_t abs_rr = abs_r0 + tr;
                    const int8_t* wr = w_q8 + static_cast<size_t>(abs_rr) * group_in_dim;
                    const float* ws = w_sc + static_cast<size_t>(abs_rr) * nb;
                    for (uint32_t t0 = 0u; t0 < B; t0 += b_chunk) {
                        const uint32_t cnt = std::min<uint32_t>(b_chunk, B - t0);
                        const int8_t* xq_ptrs[9]{};
                        const float* xsc_ptrs[9]{};
                        const float* xcorr_ptrs[9]{};
                        for (uint32_t t = 0; t < cnt; ++t) {
                            const size_t gb = g_xbase + t0 + t;
                            xq_ptrs[t] = xq_ptr + gb * group_in_dim;
                            xsc_ptrs[t] = xsc_ptr + gb * nb;
                            xcorr_ptrs[t] = xcorr_ptr + gb * nb;
                        }
                        float out_y[9]{};
                        q8_64_multi_dot(wr, ws, xq_ptrs, xsc_ptrs, xcorr_ptrs, cnt, nb, out_y, true);
                        for (uint32_t t = 0; t < cnt; ++t) {
                            y[static_cast<size_t>(t0 + t) * ys + y_col_offset + static_cast<size_t>(abs_rr)] = out_y[t];
                        }
                    }
                }
            }
        }
        return;
    }
    const uint32_t pairs_per_g = group_out_rows / 2u;
    const bool has_tail = (group_out_rows & 1u) != 0u;
    const uint32_t tasks_per_g = pairs_per_g + (has_tail ? 1u : 0u);
    const uint32_t total_tasks = o_groups * tasks_per_g;

#pragma omp parallel for schedule(dynamic, 16) if(total_rows >= 16)
    for (int64_t ti = 0; ti < static_cast<int64_t>(total_tasks); ++ti) {
        const uint32_t g = static_cast<uint32_t>(ti) / tasks_per_g;
        const uint32_t lt = static_cast<uint32_t>(ti) - g * tasks_per_g;
        const uint32_t abs_r0 = g * group_out_rows + lt * 2u;
        const size_t g_xbase = static_cast<size_t>(g) * B;

        if (lt < pairs_per_g) {
            const int8_t* wr0 = w_q8 + static_cast<size_t>(abs_r0) * group_in_dim;
            const float* ws0 = w_sc + static_cast<size_t>(abs_r0) * nb;
            const int8_t* wr1 = wr0 + group_in_dim;
            const float* ws1 = ws0 + nb;
            for (uint32_t t0 = 0u; t0 < B; t0 += b_chunk) {
                const uint32_t cnt = std::min<uint32_t>(b_chunk, B - t0);
                const int8_t* xq_ptrs[9]{};
                const float* xsc_ptrs[9]{};
                const float* xcorr_ptrs[9]{};
                for (uint32_t t = 0; t < cnt; ++t) {
                    const size_t gb = g_xbase + t0 + t;
                    xq_ptrs[t] = xq_ptr + gb * group_in_dim;
                    xsc_ptrs[t] = xsc_ptr + gb * nb;
                    if (xcorr_ptr) xcorr_ptrs[t] = xcorr_ptr + gb * nb;
                }
                float out0[9]{}, out1[9]{};
                q8_64_multi_dot_2r(wr0, ws0, wr1, ws1, xq_ptrs, xsc_ptrs, xcorr_ptr ? xcorr_ptrs : nullptr,
                                   cnt, nb, out0, out1, use_vnni);
                for (uint32_t t = 0; t < cnt; ++t) {
                    const size_t y_base = static_cast<size_t>(t0 + t) * ys + y_col_offset + static_cast<size_t>(abs_r0);
                    y[y_base + 0u] = out0[t];
                    y[y_base + 1u] = out1[t];
                }
            }
        } else {
            const int8_t* wr = w_q8 + static_cast<size_t>(abs_r0) * group_in_dim;
            const float* ws = w_sc + static_cast<size_t>(abs_r0) * nb;
            for (uint32_t t0 = 0u; t0 < B; t0 += b_chunk) {
                const uint32_t cnt = std::min<uint32_t>(b_chunk, B - t0);
                const int8_t* xq_ptrs[9]{};
                const float* xsc_ptrs[9]{};
                const float* xcorr_ptrs[9]{};
                for (uint32_t t = 0; t < cnt; ++t) {
                    const size_t gb = g_xbase + t0 + t;
                    xq_ptrs[t] = xq_ptr + gb * group_in_dim;
                    xsc_ptrs[t] = xsc_ptr + gb * nb;
                    if (xcorr_ptr) xcorr_ptrs[t] = xcorr_ptr + gb * nb;
                }
                float out_y[9]{};
                q8_64_multi_dot(wr, ws, xq_ptrs, xsc_ptrs, xcorr_ptr ? xcorr_ptrs : nullptr,
                                cnt, nb, out_y, use_vnni);
                for (uint32_t t = 0; t < cnt; ++t) {
                    y[static_cast<size_t>(t0 + t) * ys + y_col_offset + static_cast<size_t>(abs_r0)] = out_y[t];
                }
            }
        }
    }
}

void ds41_q8_64_dual_matvec_batch(const int8_t* w0_q8,
                                  const float* w0_sc,
                                  uint32_t rows0,
                                  float* y0,
                                  uint32_t y0_stride,
                                  const int8_t* w1_q8,
                                  const float* w1_sc,
                                  uint32_t rows1,
                                  float* y1,
                                  uint32_t y1_stride,
                                  const float* x,
                                  uint32_t x_stride,
                                  uint32_t cols,
                                  uint32_t B) {
    if (!w0_q8 || !w0_sc || !w1_q8 || !w1_sc || B == 0u || cols == 0u || (cols % 64u) != 0u) return;
    if (rows0 == 0u && rows1 == 0u) return;
    const uint32_t nb = cols / 64u;
    const uint32_t ys0 = (y0_stride == 0u) ? rows0 : y0_stride;
    const uint32_t ys1 = (y1_stride == 0u) ? rows1 : y1_stride;
    const bool use_vnni = ds41_cpu_has_avx512_vnni();
    const uint32_t b_chunk = use_vnni ? 9u : 5u;

    thread_local std::vector<int8_t> tl_xq;
    thread_local std::vector<float> tl_xsc;
    thread_local std::vector<float> tl_xcorr;
    tl_xq.resize(static_cast<size_t>(B) * cols);
    tl_xsc.resize(static_cast<size_t>(B) * nb);
    if (use_vnni) tl_xcorr.resize(static_cast<size_t>(B) * nb);
    for (uint32_t b = 0; b < B; ++b) {
        quantize_q8_64_linear(x + static_cast<size_t>(b) * x_stride,
                              nb,
                              tl_xq.data() + static_cast<size_t>(b) * cols,
                              tl_xsc.data() + static_cast<size_t>(b) * nb,
                              use_vnni ? (tl_xcorr.data() + static_cast<size_t>(b) * nb) : nullptr,
                              use_vnni);
    }
    const int8_t* xq_ptr = tl_xq.data();
    const float* xsc_ptr = tl_xsc.data();
    const float* xcorr_ptr = use_vnni ? tl_xcorr.data() : nullptr;

    if (use_vnni) {
        const uint32_t b_chunk_4r = 4u;
        const uint32_t q0 = rows0 / 4u;
        const uint32_t qt0 = (rows0 & 3u) ? 1u : 0u;
        const uint32_t q1 = rows1 / 4u;
        const uint32_t qt1 = (rows1 & 3u) ? 1u : 0u;
        const uint32_t qtasks0 = q0 + qt0;
        const uint32_t total_qtasks = qtasks0 + q1 + qt1;
#pragma omp parallel for schedule(dynamic, 8) if(rows0 + rows1 >= 16)
        for (int64_t ti = 0; ti < static_cast<int64_t>(total_qtasks); ++ti) {
            const uint32_t ut = static_cast<uint32_t>(ti);
            const bool is_mat1 = (ut >= qtasks0);
            const uint32_t lt = is_mat1 ? (ut - qtasks0) : ut;
            const uint32_t nq = is_mat1 ? q1 : q0;
            const uint32_t mrows = is_mat1 ? rows1 : rows0;
            const int8_t* wq = is_mat1 ? w1_q8 : w0_q8;
            const float* ws = is_mat1 ? w1_sc : w0_sc;
            float* yp = is_mat1 ? y1 : y0;
            const uint32_t ys = is_mat1 ? ys1 : ys0;
            const uint32_t r0 = lt * 4u;
            if (lt < nq) {
                const int8_t* wr0 = wq + static_cast<size_t>(r0) * cols;
                const float* ws0 = ws + static_cast<size_t>(r0) * nb;
                for (uint32_t b0 = 0u; b0 < B; b0 += b_chunk_4r) {
                    const uint32_t cnt = std::min<uint32_t>(b_chunk_4r, B - b0);
                    const int8_t* xq_ptrs[4]{};
                    const float* xsc_ptrs[4]{};
                    const float* xcorr_ptrs[4]{};
                    for (uint32_t t = 0; t < cnt; ++t) {
                        xq_ptrs[t] = xq_ptr + static_cast<size_t>(b0 + t) * cols;
                        xsc_ptrs[t] = xsc_ptr + static_cast<size_t>(b0 + t) * nb;
                        xcorr_ptrs[t] = xcorr_ptr + static_cast<size_t>(b0 + t) * nb;
                    }
                    float out0[4]{}, out1[4]{}, out2[4]{}, out3[4]{};
                    detail::q8_64_multi_dot_4r_avx512(
                        wr0 + 0u * cols, ws0 + 0u * nb,
                        wr0 + 1u * cols, ws0 + 1u * nb,
                        wr0 + 2u * cols, ws0 + 2u * nb,
                        wr0 + 3u * cols, ws0 + 3u * nb,
                        xq_ptrs, xsc_ptrs, xcorr_ptrs, cnt, nb, out0, out1, out2, out3);
                    for (uint32_t t = 0; t < cnt; ++t) {
                        const size_t y_base = static_cast<size_t>(b0 + t) * ys + static_cast<size_t>(r0);
                        yp[y_base + 0u] = out0[t];
                        yp[y_base + 1u] = out1[t];
                        yp[y_base + 2u] = out2[t];
                        yp[y_base + 3u] = out3[t];
                    }
                }
            } else {
                const uint32_t rem_rows = mrows - r0;
                for (uint32_t tr = 0u; tr < rem_rows; ++tr) {
                    const uint32_t rr = r0 + tr;
                    const int8_t* wr = wq + static_cast<size_t>(rr) * cols;
                    const float* wsr = ws + static_cast<size_t>(rr) * nb;
                    for (uint32_t b0 = 0u; b0 < B; b0 += b_chunk) {
                        const uint32_t cnt = std::min<uint32_t>(b_chunk, B - b0);
                        const int8_t* xq_ptrs[9]{};
                        const float* xsc_ptrs[9]{};
                        const float* xcorr_ptrs[9]{};
                        for (uint32_t t = 0; t < cnt; ++t) {
                            xq_ptrs[t] = xq_ptr + static_cast<size_t>(b0 + t) * cols;
                            xsc_ptrs[t] = xsc_ptr + static_cast<size_t>(b0 + t) * nb;
                            xcorr_ptrs[t] = xcorr_ptr + static_cast<size_t>(b0 + t) * nb;
                        }
                        float out_y[9]{};
                        q8_64_multi_dot(wr, wsr, xq_ptrs, xsc_ptrs, xcorr_ptrs, cnt, nb, out_y, true);
                        for (uint32_t t = 0; t < cnt; ++t) {
                            yp[static_cast<size_t>(b0 + t) * ys + static_cast<size_t>(rr)] = out_y[t];
                        }
                    }
                }
            }
        }
        return;
    }

    const uint32_t p0 = rows0 / 2u;
    const uint32_t t0_cnt = rows0 & 1u;
    const uint32_t p1 = rows1 / 2u;
    const uint32_t t1_cnt = rows1 & 1u;
    const uint32_t tasks0 = p0 + t0_cnt;
    const uint32_t total_tasks = tasks0 + p1 + t1_cnt;

#pragma omp parallel for schedule(dynamic, 16) if(rows0 + rows1 >= 16)
    for (int64_t ti = 0; ti < static_cast<int64_t>(total_tasks); ++ti) {
        const uint32_t ut = static_cast<uint32_t>(ti);
        const bool is_mat1 = (ut >= tasks0);
        const uint32_t lt = is_mat1 ? (ut - tasks0) : ut;
        const uint32_t np = is_mat1 ? p1 : p0;
        const int8_t* wq = is_mat1 ? w1_q8 : w0_q8;
        const float* ws = is_mat1 ? w1_sc : w0_sc;
        float* yp = is_mat1 ? y1 : y0;
        const uint32_t ys = is_mat1 ? ys1 : ys0;
        const uint32_t r0 = lt * 2u;

        if (lt < np) {
            const int8_t* wr0 = wq + static_cast<size_t>(r0) * cols;
            const float* ws0 = ws + static_cast<size_t>(r0) * nb;
            const int8_t* wr1 = wr0 + cols;
            const float* ws1 = ws0 + nb;
            for (uint32_t b0 = 0u; b0 < B; b0 += b_chunk) {
                const uint32_t cnt = std::min<uint32_t>(b_chunk, B - b0);
                const int8_t* xq_ptrs[9]{};
                const float* xsc_ptrs[9]{};
                const float* xcorr_ptrs[9]{};
                for (uint32_t t = 0; t < cnt; ++t) {
                    xq_ptrs[t] = xq_ptr + static_cast<size_t>(b0 + t) * cols;
                    xsc_ptrs[t] = xsc_ptr + static_cast<size_t>(b0 + t) * nb;
                    if (xcorr_ptr) xcorr_ptrs[t] = xcorr_ptr + static_cast<size_t>(b0 + t) * nb;
                }
                float out0[9]{}, out1[9]{};
                q8_64_multi_dot_2r(wr0, ws0, wr1, ws1, xq_ptrs, xsc_ptrs, xcorr_ptr ? xcorr_ptrs : nullptr,
                                   cnt, nb, out0, out1, use_vnni);
                for (uint32_t t = 0; t < cnt; ++t) {
                    const size_t y_base = static_cast<size_t>(b0 + t) * ys + static_cast<size_t>(r0);
                    yp[y_base + 0u] = out0[t];
                    yp[y_base + 1u] = out1[t];
                }
            }
        } else {
            const int8_t* wr = wq + static_cast<size_t>(r0) * cols;
            const float* wsr = ws + static_cast<size_t>(r0) * nb;
            for (uint32_t b0 = 0u; b0 < B; b0 += b_chunk) {
                const uint32_t cnt = std::min<uint32_t>(b_chunk, B - b0);
                const int8_t* xq_ptrs[9]{};
                const float* xsc_ptrs[9]{};
                const float* xcorr_ptrs[9]{};
                for (uint32_t t = 0; t < cnt; ++t) {
                    xq_ptrs[t] = xq_ptr + static_cast<size_t>(b0 + t) * cols;
                    xsc_ptrs[t] = xsc_ptr + static_cast<size_t>(b0 + t) * nb;
                    if (xcorr_ptr) xcorr_ptrs[t] = xcorr_ptr + static_cast<size_t>(b0 + t) * nb;
                }
                float out_y[9]{};
                q8_64_multi_dot(wr, wsr, xq_ptrs, xsc_ptrs, xcorr_ptr ? xcorr_ptrs : nullptr,
                                cnt, nb, out_y, use_vnni);
                for (uint32_t t = 0; t < cnt; ++t) {
                    yp[static_cast<size_t>(b0 + t) * ys + static_cast<size_t>(r0)] = out_y[t];
                }
            }
        }
    }
}

bool ds41_q4_64_quantize_matrix(const Ds41TensorView* src,
                                std::vector<uint8_t>& out_q4,
                                std::vector<float>& out_scales,
                                const Ds41TensorView* scale) {
    if (!src || !src->ptr || src->shape.size() != 2u) return false;
    const uint32_t rows = static_cast<uint32_t>(src->shape[0]);
    const uint32_t cols = static_cast<uint32_t>(src->shape[1]);
    if (rows == 0u || cols == 0u || (cols % 64u) != 0u) return false;
    const uint32_t nb = cols / 64u;
    const bool is_bf16 = (src->dtype == "BF16");
    const bool is_f32 = (src->dtype == "F32");
    const bool is_fp8 = (src->dtype == "F8_E4M3");
    if (!is_bf16 && !is_f32 && !is_fp8) return false;

    uint32_t scale_cols = 0u;
    if (is_fp8) {
        if (!scale || !scale->ptr || scale->shape.size() < 2u) return false;
        scale_cols = static_cast<uint32_t>(scale->shape[1]);
        const uint32_t need_sc_cols = (cols + 31u) / 32u;
        const size_t need_sc_rows = static_cast<size_t>((rows - 1u) / 32u) + 1u;
        if (scale_cols < need_sc_cols || src->nbytes < static_cast<size_t>(rows) * cols ||
            scale->nbytes < (need_sc_rows - 1u) * scale_cols + need_sc_cols) {
            return false;
        }
    }

    const size_t packed_row = cols / 2u;
    out_q4.resize(static_cast<size_t>(rows) * packed_row);
    out_scales.resize(static_cast<size_t>(rows) * nb);

#pragma omp parallel for schedule(static) if(rows >= 64)
    for (int64_t r = 0; r < static_cast<int64_t>(rows); ++r) {
        std::vector<float> tmp;
        const float* row_f = nullptr;
        if (is_f32) {
            row_f = reinterpret_cast<const float*>(src->ptr) + static_cast<size_t>(r) * cols;
        } else if (is_fp8) {
            tmp.resize(cols);
            const uint8_t* wr = src->ptr + static_cast<size_t>(r) * cols;
            const uint8_t* sr = scale->ptr + (static_cast<size_t>(r) / 32u) * scale_cols;
            ds41_dequant_fp8_e4m3_ue8m0(wr, sr, tmp.data(), cols, 32u);
            row_f = tmp.data();
        } else {
            tmp.resize(cols);
            const uint16_t* src_bf = reinterpret_cast<const uint16_t*>(src->ptr) + static_cast<size_t>(r) * cols;
            ds41_bf16_to_f32(src_bf, tmp.data(), cols);
            row_f = tmp.data();
        }

        uint8_t* row_out = out_q4.data() + static_cast<size_t>(r) * packed_row;
        float* row_sc = out_scales.data() + static_cast<size_t>(r) * nb;
        for (uint32_t b = 0u; b < nb; ++b) {
            const float* sb = row_f + static_cast<size_t>(b) * 64u;
            float max_abs = 0.0f;
            for (uint32_t i = 0u; i < 64u; ++i) {
                const float a = std::fabs(sb[i]);
                if (a > max_abs) max_abs = a;
            }
            uint8_t* dst = row_out + static_cast<size_t>(b) * 32u;
            if (max_abs <= 1e-30f) {
                std::memset(dst, 0x88, 32u);
                row_sc[b] = 0.0f;
                continue;
            }
            row_sc[b] = max_abs / 7.0f;
            const float inv = 7.0f / max_abs;
            for (uint32_t i = 0u; i < 32u; ++i) {
                const int qi0 = static_cast<int>(std::nearbyint(sb[i] * inv));
                const int qi1 = static_cast<int>(std::nearbyint(sb[i + 32u] * inv));
                const uint32_t u0 = static_cast<uint32_t>(std::max(-7, std::min(7, qi0)) + 8);
                const uint32_t u1 = static_cast<uint32_t>(std::max(-7, std::min(7, qi1)) + 8);
                dst[i] = static_cast<uint8_t>((u1 << 4) | u0);
            }
        }
    }
    return true;
}

void ds41_q4_64_matvec_batch(const uint8_t* w_q4,
                             const float* w_sc,
                             const float* x,
                             uint32_t x_stride,
                             uint32_t x_col_offset,
                             float* y,
                             uint32_t y_stride,
                             uint32_t y_col_offset,
                             uint32_t rows,
                             uint32_t cols,
                             uint32_t w_row_offset,
                             uint32_t B) {
    if (!w_q4 || !w_sc || B == 0u || rows == 0u || cols == 0u || (cols % 64u) != 0u) return;
    const uint32_t nb = cols / 64u;
    const size_t packed_row = cols / 2u;
    const uint32_t ys = (y_stride == 0u) ? rows : y_stride;
    const bool use_vnni = ds41_cpu_has_avx512_vnni();
    const uint32_t b_chunk = use_vnni ? 9u : 5u;

    thread_local std::vector<int8_t> tl_xq;
    thread_local std::vector<float> tl_xsc;
    thread_local std::vector<float> tl_xcorr;
    tl_xq.resize(static_cast<size_t>(B) * cols);
    tl_xsc.resize(static_cast<size_t>(B) * nb);
    tl_xcorr.resize(static_cast<size_t>(B) * nb);
    for (uint32_t b = 0u; b < B; ++b) {
        quantize_q8_64_linear(x + static_cast<size_t>(b) * x_stride + x_col_offset,
                              nb,
                              tl_xq.data() + static_cast<size_t>(b) * cols,
                              tl_xsc.data() + static_cast<size_t>(b) * nb,
                              tl_xcorr.data() + static_cast<size_t>(b) * nb,
                              use_vnni);
    }
    const int8_t* xq_ptr = tl_xq.data();
    const float* xsc_ptr = tl_xsc.data();
    const float* xcorr_ptr = tl_xcorr.data();
    if (use_vnni) {
        const uint32_t b_chunk_4r = 4u;
        const uint32_t row_quads = rows / 4u;
        const bool has_qtail = (rows & 3u) != 0u;
        const uint32_t q_tasks = row_quads + (has_qtail ? 1u : 0u);
#pragma omp parallel for schedule(dynamic, 8) if(rows >= 16)
        for (int64_t ti = 0; ti < static_cast<int64_t>(q_tasks); ++ti) {
            const uint32_t r0 = static_cast<uint32_t>(ti) * 4u;
            const uint32_t abs_r0 = w_row_offset + r0;
            if (static_cast<uint32_t>(ti) < row_quads) {
                const uint8_t* wr0 = w_q4 + static_cast<size_t>(abs_r0) * packed_row;
                const float* ws0 = w_sc + static_cast<size_t>(abs_r0) * nb;
                for (uint32_t t0 = 0u; t0 < B; t0 += b_chunk_4r) {
                    const uint32_t cnt = std::min<uint32_t>(b_chunk_4r, B - t0);
                    const int8_t* xq_ptrs[4]{};
                    const float* xsc_ptrs[4]{};
                    const float* xcorr_ptrs[4]{};
                    for (uint32_t t = 0; t < cnt; ++t) {
                        xq_ptrs[t] = xq_ptr + static_cast<size_t>(t0 + t) * cols;
                        xsc_ptrs[t] = xsc_ptr + static_cast<size_t>(t0 + t) * nb;
                        xcorr_ptrs[t] = xcorr_ptr + static_cast<size_t>(t0 + t) * nb;
                    }
                    float out0[4]{}, out1[4]{}, out2[4]{}, out3[4]{};
                    detail::q4_64_multi_dot_4r_avx512(
                        wr0 + 0u * packed_row, ws0 + 0u * nb,
                        wr0 + 1u * packed_row, ws0 + 1u * nb,
                        wr0 + 2u * packed_row, ws0 + 2u * nb,
                        wr0 + 3u * packed_row, ws0 + 3u * nb,
                        xq_ptrs, xsc_ptrs, xcorr_ptrs, cnt, nb, out0, out1, out2, out3);
                    for (uint32_t t = 0; t < cnt; ++t) {
                        const size_t y_base = static_cast<size_t>(t0 + t) * ys + y_col_offset + static_cast<size_t>(r0);
                        y[y_base + 0u] = out0[t];
                        y[y_base + 1u] = out1[t];
                        y[y_base + 2u] = out2[t];
                        y[y_base + 3u] = out3[t];
                    }
                }
            } else {
                const uint32_t rem_rows = rows - r0;
                for (uint32_t tr = 0u; tr < rem_rows; ++tr) {
                    const uint32_t rr = r0 + tr;
                    const uint32_t abs_rr = w_row_offset + rr;
                    const uint8_t* wr = w_q4 + static_cast<size_t>(abs_rr) * packed_row;
                    const float* ws = w_sc + static_cast<size_t>(abs_rr) * nb;
                    for (uint32_t t0 = 0u; t0 < B; t0 += b_chunk) {
                        const uint32_t cnt = std::min<uint32_t>(b_chunk, B - t0);
                        const int8_t* xq_ptrs[9]{};
                        const float* xsc_ptrs[9]{};
                        const float* xcorr_ptrs[9]{};
                        for (uint32_t t = 0; t < cnt; ++t) {
                            xq_ptrs[t] = xq_ptr + static_cast<size_t>(t0 + t) * cols;
                            xsc_ptrs[t] = xsc_ptr + static_cast<size_t>(t0 + t) * nb;
                            xcorr_ptrs[t] = xcorr_ptr + static_cast<size_t>(t0 + t) * nb;
                        }
                        float out_y[9]{};
                        q4_64_multi_dot(wr, ws, xq_ptrs, xsc_ptrs, xcorr_ptrs, cnt, nb, out_y, true);
                        for (uint32_t t = 0; t < cnt; ++t) {
                            y[static_cast<size_t>(t0 + t) * ys + y_col_offset + static_cast<size_t>(rr)] = out_y[t];
                        }
                    }
                }
            }
        }
        return;
    }
    const uint32_t row_pairs = rows / 2u;
    const bool has_tail = (rows & 1u) != 0u;
    const uint32_t total_tasks = row_pairs + (has_tail ? 1u : 0u);

#pragma omp parallel for schedule(dynamic, 16) if(rows >= 16)
    for (int64_t ti = 0; ti < static_cast<int64_t>(total_tasks); ++ti) {
        const uint32_t r0 = static_cast<uint32_t>(ti) * 2u;
        const uint32_t abs_r0 = w_row_offset + r0;
        if (static_cast<uint32_t>(ti) < row_pairs) {
            const uint8_t* wr0 = w_q4 + static_cast<size_t>(abs_r0) * packed_row;
            const float* ws0 = w_sc + static_cast<size_t>(abs_r0) * nb;
            const uint8_t* wr1 = wr0 + packed_row;
            const float* ws1 = ws0 + nb;
            for (uint32_t t0 = 0u; t0 < B; t0 += b_chunk) {
                const uint32_t cnt = std::min<uint32_t>(b_chunk, B - t0);
                const int8_t* xq_ptrs[9]{};
                const float* xsc_ptrs[9]{};
                const float* xcorr_ptrs[9]{};
                for (uint32_t t = 0u; t < cnt; ++t) {
                    xq_ptrs[t] = xq_ptr + static_cast<size_t>(t0 + t) * cols;
                    xsc_ptrs[t] = xsc_ptr + static_cast<size_t>(t0 + t) * nb;
                    xcorr_ptrs[t] = xcorr_ptr + static_cast<size_t>(t0 + t) * nb;
                }
                float out0[9]{}, out1[9]{};
                q4_64_multi_dot_2r(wr0, ws0, wr1, ws1, xq_ptrs, xsc_ptrs, xcorr_ptrs,
                                   cnt, nb, out0, out1, use_vnni);
                for (uint32_t t = 0u; t < cnt; ++t) {
                    const size_t y_base = static_cast<size_t>(t0 + t) * ys + y_col_offset + static_cast<size_t>(r0);
                    y[y_base + 0u] = out0[t];
                    y[y_base + 1u] = out1[t];
                }
            }
        } else {
            const uint8_t* wr = w_q4 + static_cast<size_t>(abs_r0) * packed_row;
            const float* ws = w_sc + static_cast<size_t>(abs_r0) * nb;
            for (uint32_t t0 = 0u; t0 < B; t0 += b_chunk) {
                const uint32_t cnt = std::min<uint32_t>(b_chunk, B - t0);
                const int8_t* xq_ptrs[9]{};
                const float* xsc_ptrs[9]{};
                const float* xcorr_ptrs[9]{};
                for (uint32_t t = 0u; t < cnt; ++t) {
                    xq_ptrs[t] = xq_ptr + static_cast<size_t>(t0 + t) * cols;
                    xsc_ptrs[t] = xsc_ptr + static_cast<size_t>(t0 + t) * nb;
                    xcorr_ptrs[t] = xcorr_ptr + static_cast<size_t>(t0 + t) * nb;
                }
                float out_y[9]{};
                q4_64_multi_dot(wr, ws, xq_ptrs, xsc_ptrs, xcorr_ptrs, cnt, nb, out_y, use_vnni);
                for (uint32_t t = 0u; t < cnt; ++t) {
                    y[static_cast<size_t>(t0 + t) * ys + y_col_offset + static_cast<size_t>(r0)] = out_y[t];
                }
            }
        }
    }
}

void ds41_q4_64_grouped_matvec_batch(const uint8_t* w_q4,
                                     const float* w_sc,
                                     const float* x,
                                     uint32_t x_stride,
                                     uint32_t x_col_offset,
                                     uint32_t group_in_dim,
                                     float* y,
                                     uint32_t y_stride,
                                     uint32_t y_col_offset,
                                     uint32_t group_out_rows,
                                     uint32_t o_groups,
                                     uint32_t B) {
    if (!w_q4 || !w_sc || B == 0u || group_in_dim == 0u || (group_in_dim % 64u) != 0u ||
        group_out_rows == 0u || o_groups == 0u) {
        return;
    }
    const uint32_t nb = group_in_dim / 64u;
    const size_t packed_row = group_in_dim / 2u;
    const uint32_t total_rows = o_groups * group_out_rows;
    const uint32_t ys = (y_stride == 0u) ? total_rows : y_stride;
    const bool use_vnni = ds41_cpu_has_avx512_vnni();
    const uint32_t b_chunk = use_vnni ? 9u : 5u;

    thread_local std::vector<int8_t> tl_xq;
    thread_local std::vector<float> tl_xsc;
    thread_local std::vector<float> tl_xcorr;
    tl_xq.resize(static_cast<size_t>(o_groups) * B * group_in_dim);
    tl_xsc.resize(static_cast<size_t>(o_groups) * B * nb);
    tl_xcorr.resize(static_cast<size_t>(o_groups) * B * nb);
    for (uint32_t g = 0u; g < o_groups; ++g) {
        for (uint32_t b = 0u; b < B; ++b) {
            const size_t gb = static_cast<size_t>(g) * B + b;
            quantize_q8_64_linear(
                x + static_cast<size_t>(b) * x_stride + x_col_offset + static_cast<size_t>(g) * group_in_dim,
                nb,
                tl_xq.data() + gb * group_in_dim,
                tl_xsc.data() + gb * nb,
                tl_xcorr.data() + gb * nb,
                use_vnni);
        }
    }
    const int8_t* xq_ptr = tl_xq.data();
    const float* xsc_ptr = tl_xsc.data();
    const float* xcorr_ptr = tl_xcorr.data();
    if (use_vnni) {
        const uint32_t b_chunk_4r = 4u;
        const uint32_t quads_per_g = group_out_rows / 4u;
        const bool has_qtail = (group_out_rows & 3u) != 0u;
        const uint32_t qtasks_per_g = quads_per_g + (has_qtail ? 1u : 0u);
        const uint32_t total_qtasks = o_groups * qtasks_per_g;
#pragma omp parallel for schedule(dynamic, 8) if(total_rows >= 16)
        for (int64_t ti = 0; ti < static_cast<int64_t>(total_qtasks); ++ti) {
            const uint32_t g = static_cast<uint32_t>(ti) / qtasks_per_g;
            const uint32_t lt = static_cast<uint32_t>(ti) - g * qtasks_per_g;
            const uint32_t abs_r0 = g * group_out_rows + lt * 4u;
            const size_t g_xbase = static_cast<size_t>(g) * B;
            if (lt < quads_per_g) {
                const uint8_t* wr0 = w_q4 + static_cast<size_t>(abs_r0) * packed_row;
                const float* ws0 = w_sc + static_cast<size_t>(abs_r0) * nb;
                for (uint32_t t0 = 0u; t0 < B; t0 += b_chunk_4r) {
                    const uint32_t cnt = std::min<uint32_t>(b_chunk_4r, B - t0);
                    const int8_t* xq_ptrs[4]{};
                    const float* xsc_ptrs[4]{};
                    const float* xcorr_ptrs[4]{};
                    for (uint32_t t = 0; t < cnt; ++t) {
                        const size_t gb = g_xbase + t0 + t;
                        xq_ptrs[t] = xq_ptr + gb * group_in_dim;
                        xsc_ptrs[t] = xsc_ptr + gb * nb;
                        xcorr_ptrs[t] = xcorr_ptr + gb * nb;
                    }
                    float out0[4]{}, out1[4]{}, out2[4]{}, out3[4]{};
                    detail::q4_64_multi_dot_4r_avx512(
                        wr0 + 0u * packed_row, ws0 + 0u * nb,
                        wr0 + 1u * packed_row, ws0 + 1u * nb,
                        wr0 + 2u * packed_row, ws0 + 2u * nb,
                        wr0 + 3u * packed_row, ws0 + 3u * nb,
                        xq_ptrs, xsc_ptrs, xcorr_ptrs, cnt, nb, out0, out1, out2, out3);
                    for (uint32_t t = 0; t < cnt; ++t) {
                        const size_t y_base = static_cast<size_t>(t0 + t) * ys + y_col_offset + static_cast<size_t>(abs_r0);
                        y[y_base + 0u] = out0[t];
                        y[y_base + 1u] = out1[t];
                        y[y_base + 2u] = out2[t];
                        y[y_base + 3u] = out3[t];
                    }
                }
            } else {
                const uint32_t rem_rows = (g + 1u) * group_out_rows - abs_r0;
                for (uint32_t tr = 0u; tr < rem_rows; ++tr) {
                    const uint32_t abs_rr = abs_r0 + tr;
                    const uint8_t* wr = w_q4 + static_cast<size_t>(abs_rr) * packed_row;
                    const float* ws = w_sc + static_cast<size_t>(abs_rr) * nb;
                    for (uint32_t t0 = 0u; t0 < B; t0 += b_chunk) {
                        const uint32_t cnt = std::min<uint32_t>(b_chunk, B - t0);
                        const int8_t* xq_ptrs[9]{};
                        const float* xsc_ptrs[9]{};
                        const float* xcorr_ptrs[9]{};
                        for (uint32_t t = 0; t < cnt; ++t) {
                            const size_t gb = g_xbase + t0 + t;
                            xq_ptrs[t] = xq_ptr + gb * group_in_dim;
                            xsc_ptrs[t] = xsc_ptr + gb * nb;
                            xcorr_ptrs[t] = xcorr_ptr + gb * nb;
                        }
                        float out_y[9]{};
                        q4_64_multi_dot(wr, ws, xq_ptrs, xsc_ptrs, xcorr_ptrs, cnt, nb, out_y, true);
                        for (uint32_t t = 0; t < cnt; ++t) {
                            y[static_cast<size_t>(t0 + t) * ys + y_col_offset + static_cast<size_t>(abs_rr)] = out_y[t];
                        }
                    }
                }
            }
        }
        return;
    }
    const uint32_t pairs_per_g = group_out_rows / 2u;
    const bool has_tail = (group_out_rows & 1u) != 0u;
    const uint32_t tasks_per_g = pairs_per_g + (has_tail ? 1u : 0u);
    const uint32_t total_tasks = o_groups * tasks_per_g;

#pragma omp parallel for schedule(dynamic, 16) if(total_rows >= 16)
    for (int64_t ti = 0; ti < static_cast<int64_t>(total_tasks); ++ti) {
        const uint32_t g = static_cast<uint32_t>(ti) / tasks_per_g;
        const uint32_t lt = static_cast<uint32_t>(ti) - g * tasks_per_g;
        const uint32_t abs_r0 = g * group_out_rows + lt * 2u;
        const size_t g_xbase = static_cast<size_t>(g) * B;

        if (lt < pairs_per_g) {
            const uint8_t* wr0 = w_q4 + static_cast<size_t>(abs_r0) * packed_row;
            const float* ws0 = w_sc + static_cast<size_t>(abs_r0) * nb;
            const uint8_t* wr1 = wr0 + packed_row;
            const float* ws1 = ws0 + nb;
            for (uint32_t t0 = 0u; t0 < B; t0 += b_chunk) {
                const uint32_t cnt = std::min<uint32_t>(b_chunk, B - t0);
                const int8_t* xq_ptrs[9]{};
                const float* xsc_ptrs[9]{};
                const float* xcorr_ptrs[9]{};
                for (uint32_t t = 0u; t < cnt; ++t) {
                    const size_t gb = g_xbase + t0 + t;
                    xq_ptrs[t] = xq_ptr + gb * group_in_dim;
                    xsc_ptrs[t] = xsc_ptr + gb * nb;
                    xcorr_ptrs[t] = xcorr_ptr + gb * nb;
                }
                float out0[9]{}, out1[9]{};
                q4_64_multi_dot_2r(wr0, ws0, wr1, ws1, xq_ptrs, xsc_ptrs, xcorr_ptrs,
                                   cnt, nb, out0, out1, use_vnni);
                for (uint32_t t = 0u; t < cnt; ++t) {
                    const size_t y_base = static_cast<size_t>(t0 + t) * ys + y_col_offset + static_cast<size_t>(abs_r0);
                    y[y_base + 0u] = out0[t];
                    y[y_base + 1u] = out1[t];
                }
            }
        } else {
            const uint8_t* wr = w_q4 + static_cast<size_t>(abs_r0) * packed_row;
            const float* ws = w_sc + static_cast<size_t>(abs_r0) * nb;
            for (uint32_t t0 = 0u; t0 < B; t0 += b_chunk) {
                const uint32_t cnt = std::min<uint32_t>(b_chunk, B - t0);
                const int8_t* xq_ptrs[9]{};
                const float* xsc_ptrs[9]{};
                const float* xcorr_ptrs[9]{};
                for (uint32_t t = 0u; t < cnt; ++t) {
                    const size_t gb = g_xbase + t0 + t;
                    xq_ptrs[t] = xq_ptr + gb * group_in_dim;
                    xsc_ptrs[t] = xsc_ptr + gb * nb;
                    xcorr_ptrs[t] = xcorr_ptr + gb * nb;
                }
                float out_y[9]{};
                q4_64_multi_dot(wr, ws, xq_ptrs, xsc_ptrs, xcorr_ptrs, cnt, nb, out_y, use_vnni);
                for (uint32_t t = 0u; t < cnt; ++t) {
                    y[static_cast<size_t>(t0 + t) * ys + y_col_offset + static_cast<size_t>(abs_r0)] = out_y[t];
                }
            }
        }
    }
}

void ds41_q4_64_dual_matvec_batch(const uint8_t* w0_q4,
                                  const float* w0_sc,
                                  uint32_t rows0,
                                  float* y0,
                                  uint32_t y0_stride,
                                  const uint8_t* w1_q4,
                                  const float* w1_sc,
                                  uint32_t rows1,
                                  float* y1,
                                  uint32_t y1_stride,
                                  const float* x,
                                  uint32_t x_stride,
                                  uint32_t cols,
                                  uint32_t B) {
    if (!w0_q4 || !w0_sc || !w1_q4 || !w1_sc || B == 0u || cols == 0u || (cols % 64u) != 0u) return;
    if (rows0 == 0u && rows1 == 0u) return;
    const uint32_t nb = cols / 64u;
    const size_t packed_row = cols / 2u;
    const uint32_t ys0 = (y0_stride == 0u) ? rows0 : y0_stride;
    const uint32_t ys1 = (y1_stride == 0u) ? rows1 : y1_stride;
    const bool use_vnni = ds41_cpu_has_avx512_vnni();
    const uint32_t b_chunk = use_vnni ? 9u : 5u;

    thread_local std::vector<int8_t> tl_xq;
    thread_local std::vector<float> tl_xsc;
    thread_local std::vector<float> tl_xcorr;
    tl_xq.resize(static_cast<size_t>(B) * cols);
    tl_xsc.resize(static_cast<size_t>(B) * nb);
    tl_xcorr.resize(static_cast<size_t>(B) * nb);
    for (uint32_t b = 0u; b < B; ++b) {
        quantize_q8_64_linear(x + static_cast<size_t>(b) * x_stride,
                              nb,
                              tl_xq.data() + static_cast<size_t>(b) * cols,
                              tl_xsc.data() + static_cast<size_t>(b) * nb,
                              tl_xcorr.data() + static_cast<size_t>(b) * nb,
                              use_vnni);
    }
    const int8_t* xq_ptr = tl_xq.data();
    const float* xsc_ptr = tl_xsc.data();
    const float* xcorr_ptr = tl_xcorr.data();

    if (use_vnni) {
        const uint32_t b_chunk_4r = 4u;
        const uint32_t q0 = rows0 / 4u;
        const uint32_t qt0 = (rows0 & 3u) ? 1u : 0u;
        const uint32_t q1 = rows1 / 4u;
        const uint32_t qt1 = (rows1 & 3u) ? 1u : 0u;
        const uint32_t qtasks0 = q0 + qt0;
        const uint32_t total_qtasks = qtasks0 + q1 + qt1;
#pragma omp parallel for schedule(dynamic, 8) if(rows0 + rows1 >= 16)
        for (int64_t ti = 0; ti < static_cast<int64_t>(total_qtasks); ++ti) {
            const uint32_t ut = static_cast<uint32_t>(ti);
            const bool is_mat1 = (ut >= qtasks0);
            const uint32_t lt = is_mat1 ? (ut - qtasks0) : ut;
            const uint32_t nq = is_mat1 ? q1 : q0;
            const uint32_t mrows = is_mat1 ? rows1 : rows0;
            const uint8_t* wq = is_mat1 ? w1_q4 : w0_q4;
            const float* ws = is_mat1 ? w1_sc : w0_sc;
            float* yp = is_mat1 ? y1 : y0;
            const uint32_t ys = is_mat1 ? ys1 : ys0;
            const uint32_t r0 = lt * 4u;
            if (lt < nq) {
                const uint8_t* wr0 = wq + static_cast<size_t>(r0) * packed_row;
                const float* ws0 = ws + static_cast<size_t>(r0) * nb;
                for (uint32_t b0 = 0u; b0 < B; b0 += b_chunk_4r) {
                    const uint32_t cnt = std::min<uint32_t>(b_chunk_4r, B - b0);
                    const int8_t* xq_ptrs[4]{};
                    const float* xsc_ptrs[4]{};
                    const float* xcorr_ptrs[4]{};
                    for (uint32_t t = 0; t < cnt; ++t) {
                        xq_ptrs[t] = xq_ptr + static_cast<size_t>(b0 + t) * cols;
                        xsc_ptrs[t] = xsc_ptr + static_cast<size_t>(b0 + t) * nb;
                        xcorr_ptrs[t] = xcorr_ptr + static_cast<size_t>(b0 + t) * nb;
                    }
                    float out0[4]{}, out1[4]{}, out2[4]{}, out3[4]{};
                    detail::q4_64_multi_dot_4r_avx512(
                        wr0 + 0u * packed_row, ws0 + 0u * nb,
                        wr0 + 1u * packed_row, ws0 + 1u * nb,
                        wr0 + 2u * packed_row, ws0 + 2u * nb,
                        wr0 + 3u * packed_row, ws0 + 3u * nb,
                        xq_ptrs, xsc_ptrs, xcorr_ptrs, cnt, nb, out0, out1, out2, out3);
                    for (uint32_t t = 0; t < cnt; ++t) {
                        const size_t y_base = static_cast<size_t>(b0 + t) * ys + static_cast<size_t>(r0);
                        yp[y_base + 0u] = out0[t];
                        yp[y_base + 1u] = out1[t];
                        yp[y_base + 2u] = out2[t];
                        yp[y_base + 3u] = out3[t];
                    }
                }
            } else {
                const uint32_t rem_rows = mrows - r0;
                for (uint32_t tr = 0u; tr < rem_rows; ++tr) {
                    const uint32_t rr = r0 + tr;
                    const uint8_t* wr = wq + static_cast<size_t>(rr) * packed_row;
                    const float* wsr = ws + static_cast<size_t>(rr) * nb;
                    for (uint32_t b0 = 0u; b0 < B; b0 += b_chunk) {
                        const uint32_t cnt = std::min<uint32_t>(b_chunk, B - b0);
                        const int8_t* xq_ptrs[9]{};
                        const float* xsc_ptrs[9]{};
                        const float* xcorr_ptrs[9]{};
                        for (uint32_t t = 0; t < cnt; ++t) {
                            xq_ptrs[t] = xq_ptr + static_cast<size_t>(b0 + t) * cols;
                            xsc_ptrs[t] = xsc_ptr + static_cast<size_t>(b0 + t) * nb;
                            xcorr_ptrs[t] = xcorr_ptr + static_cast<size_t>(b0 + t) * nb;
                        }
                        float out_y[9]{};
                        q4_64_multi_dot(wr, wsr, xq_ptrs, xsc_ptrs, xcorr_ptrs, cnt, nb, out_y, true);
                        for (uint32_t t = 0; t < cnt; ++t) {
                            yp[static_cast<size_t>(b0 + t) * ys + static_cast<size_t>(rr)] = out_y[t];
                        }
                    }
                }
            }
        }
        return;
    }

    const uint32_t p0 = rows0 / 2u;
    const uint32_t t0_cnt = rows0 & 1u;
    const uint32_t p1 = rows1 / 2u;
    const uint32_t t1_cnt = rows1 & 1u;
    const uint32_t tasks0 = p0 + t0_cnt;
    const uint32_t total_tasks = tasks0 + p1 + t1_cnt;

#pragma omp parallel for schedule(dynamic, 16) if(rows0 + rows1 >= 16)
    for (int64_t ti = 0; ti < static_cast<int64_t>(total_tasks); ++ti) {
        const uint32_t ut = static_cast<uint32_t>(ti);
        const bool is_mat1 = (ut >= tasks0);
        const uint32_t lt = is_mat1 ? (ut - tasks0) : ut;
        const uint32_t np = is_mat1 ? p1 : p0;
        const uint8_t* wq = is_mat1 ? w1_q4 : w0_q4;
        const float* ws = is_mat1 ? w1_sc : w0_sc;
        float* yp = is_mat1 ? y1 : y0;
        const uint32_t ys = is_mat1 ? ys1 : ys0;
        const uint32_t r0 = lt * 2u;

        if (lt < np) {
            const uint8_t* wr0 = wq + static_cast<size_t>(r0) * packed_row;
            const float* ws0 = ws + static_cast<size_t>(r0) * nb;
            const uint8_t* wr1 = wr0 + packed_row;
            const float* ws1 = ws0 + nb;
            for (uint32_t b0 = 0u; b0 < B; b0 += b_chunk) {
                const uint32_t cnt = std::min<uint32_t>(b_chunk, B - b0);
                const int8_t* xq_ptrs[9]{};
                const float* xsc_ptrs[9]{};
                const float* xcorr_ptrs[9]{};
                for (uint32_t t = 0u; t < cnt; ++t) {
                    xq_ptrs[t] = xq_ptr + static_cast<size_t>(b0 + t) * cols;
                    xsc_ptrs[t] = xsc_ptr + static_cast<size_t>(b0 + t) * nb;
                    xcorr_ptrs[t] = xcorr_ptr + static_cast<size_t>(b0 + t) * nb;
                }
                float out0[9]{}, out1[9]{};
                q4_64_multi_dot_2r(wr0, ws0, wr1, ws1, xq_ptrs, xsc_ptrs, xcorr_ptrs,
                                   cnt, nb, out0, out1, use_vnni);
                for (uint32_t t = 0u; t < cnt; ++t) {
                    const size_t y_base = static_cast<size_t>(b0 + t) * ys + static_cast<size_t>(r0);
                    yp[y_base + 0u] = out0[t];
                    yp[y_base + 1u] = out1[t];
                }
            }
        } else {
            const uint8_t* wr = wq + static_cast<size_t>(r0) * packed_row;
            const float* wsr = ws + static_cast<size_t>(r0) * nb;
            for (uint32_t b0 = 0u; b0 < B; b0 += b_chunk) {
                const uint32_t cnt = std::min<uint32_t>(b_chunk, B - b0);
                const int8_t* xq_ptrs[9]{};
                const float* xsc_ptrs[9]{};
                const float* xcorr_ptrs[9]{};
                for (uint32_t t = 0u; t < cnt; ++t) {
                    xq_ptrs[t] = xq_ptr + static_cast<size_t>(b0 + t) * cols;
                    xsc_ptrs[t] = xsc_ptr + static_cast<size_t>(b0 + t) * nb;
                    xcorr_ptrs[t] = xcorr_ptr + static_cast<size_t>(b0 + t) * nb;
                }
                float out_y[9]{};
                q4_64_multi_dot(wr, wsr, xq_ptrs, xsc_ptrs, xcorr_ptrs,
                                cnt, nb, out_y, use_vnni);
                for (uint32_t t = 0u; t < cnt; ++t) {
                    yp[static_cast<size_t>(b0 + t) * ys + static_cast<size_t>(r0)] = out_y[t];
                }
            }
        }
    }
}

void ds41_htq2_soa_moe_groups_cpu(const Ds41ExpertLayer& layer,
                                  const float* x_rot,
                                  const StrixExpertGroup* groups,
                                  uint32_t ng,
                                  uint32_t B,
                                  uint32_t topk,
                                  float swiglu_limit,
                                  float* y_out,
                                  bool zero_y_first) {
    const uint32_t dim = layer.dim();
    const uint32_t inter_dim = layer.inter_dim();
    if (zero_y_first) {
        std::memset(y_out, 0, static_cast<size_t>(B) * dim * sizeof(float));
    }
    if (ng == 0u || !groups || !x_rot) return;

    const uint32_t pairs = B * topk;
    const size_t gate_q2_row = dim / 4u;
    const size_t gate_sc_row = dim / 64u;
    const size_t gate_q2_bytes = htq2_soa_q2_bytes(inter_dim, dim);
    const size_t gate_mat_bytes = htq2_soa_mat_bytes(inter_dim, dim);

    const size_t down_q2_row = inter_dim / 4u;
    const size_t down_sc_row = inter_dim / 64u;
    const size_t down_q2_bytes = htq2_soa_q2_bytes(dim, inter_dim);
    const size_t down_off = 2u * gate_mat_bytes;

    const size_t gate_q1_row = dim / 8u;
    const size_t gate_q1_bytes = htq1_soa_q1_bytes(inter_dim, dim);
    const size_t gate_mat_q1_bytes = htq1_soa_mat_bytes(inter_dim, dim);
    const size_t down_q1_row = inter_dim / 8u;
    const size_t down_q1_bytes = htq1_soa_q1_bytes(dim, inter_dim);
    const size_t down_off_q1 = 2u * gate_mat_q1_bytes;

    if ((dim % 64u) != 0u || (inter_dim % 64u) != 0u) {
        std::vector<float> mid(static_cast<size_t>(pairs) * inter_dim, 0.0f);
        std::vector<float> mid_rot(static_cast<size_t>(pairs) * inter_dim, 0.0f);
        for (uint32_t gi = 0; gi < ng; ++gi) {
            const StrixExpertGroup& grp = groups[gi];
            if (layer.is_htq1_expert(grp.expert_id)) continue;
            const uint8_t* ep = layer.get_expert_ptr(grp.expert_id);
            if (!ep) continue;
            const uint32_t cnt = grp.count;
            const float* x_ptrs[kMaxGroupTokens]{};
            for (uint32_t t = 0; t < cnt; ++t) x_ptrs[t] = x_rot + static_cast<size_t>(grp.tok_idx[t]) * dim;
            for (uint32_t n = 0; n < inter_dim; ++n) {
                float gd[kMaxGroupTokens], ud[kMaxGroupTokens];
                htq2_soa_multi_dot(ep + n * gate_q2_row, reinterpret_cast<const uint16_t*>(ep + gate_q2_bytes) + n * gate_sc_row, x_ptrs, cnt, dim, gd);
                htq2_soa_multi_dot(ep + gate_mat_bytes + n * gate_q2_row, reinterpret_cast<const uint16_t*>(ep + gate_mat_bytes + gate_q2_bytes) + n * gate_sc_row, x_ptrs, cnt, dim, ud);
                for (uint32_t t = 0; t < cnt; ++t) mid[static_cast<size_t>(grp.pair_idx[t]) * inter_dim + n] = ds41_clamped_swiglu(gd[t], ud[t], swiglu_limit);
            }
            for (uint32_t t = 0; t < cnt; ++t) {
                wht64_vector(mid.data() + static_cast<size_t>(grp.pair_idx[t]) * inter_dim,
                             mid_rot.data() + static_cast<size_t>(grp.pair_idx[t]) * inter_dim, inter_dim);
            }
        }
        return;
    }

    const uint32_t nb_x = dim / 64u;
    const uint32_t nb_m = inter_dim / 64u;
    const uint32_t n_tiles = nb_m;
    const bool use_vnni = ds41_cpu_has_avx512_vnni();
    const uint32_t max_quad_cnt = use_vnni ? 4u : 1u;

    thread_local std::vector<const uint8_t*> tl_ep;
    thread_local std::vector<uint8_t> tl_is_q1;
    thread_local std::vector<int8_t> tl_xq;
    thread_local std::vector<float> tl_xsc;
    thread_local std::vector<float> tl_xcorr;
    thread_local std::vector<int8_t> tl_mq;
    thread_local std::vector<float> tl_msc;
    thread_local std::vector<float> tl_mcorr;
    tl_ep.resize(ng);
    tl_is_q1.resize(ng);
    for (uint32_t gi = 0u; gi < ng; ++gi) {
        tl_ep[gi] = layer.get_expert_ptr(groups[gi].expert_id);
        tl_is_q1[gi] = layer.is_htq1_expert(groups[gi].expert_id) ? 1u : 0u;
    }
    tl_xq.resize(static_cast<size_t>(B) * dim);
    tl_xsc.resize(static_cast<size_t>(B) * nb_x);
    tl_xcorr.resize(static_cast<size_t>(B) * nb_x);
    tl_mq.resize(static_cast<size_t>(pairs) * inter_dim);
    tl_msc.resize(static_cast<size_t>(pairs) * nb_m);
    tl_mcorr.resize(static_cast<size_t>(pairs) * nb_m);

    const uint8_t* const* ep_ptrs = tl_ep.data();
    const uint8_t* is_q1_arr = tl_is_q1.data();
    int8_t* xq_buf = tl_xq.data();
    float* xsc_buf = tl_xsc.data();
    float* xcorr_buf = tl_xcorr.data();
    int8_t* mq_buf = tl_mq.data();
    float* msc_buf = tl_msc.data();
    float* mcorr_buf = tl_mcorr.data();
    const uint32_t total_tiles = ng * n_tiles;

#pragma omp parallel
    {
        // Step 0: Quantize rotated inputs [B, dim] once per batch across team
#pragma omp for schedule(static) nowait
        for (int64_t b = 0; b < static_cast<int64_t>(B); ++b) {
            quantize_bitplane_q8_64(x_rot + static_cast<size_t>(b) * dim,
                                    nb_x,
                                    xq_buf + static_cast<size_t>(b) * dim,
                                    xsc_buf + static_cast<size_t>(b) * nb_x,
                                    xcorr_buf + static_cast<size_t>(b) * nb_x,
                                    use_vnni);
        }
#pragma omp barrier

        // Step 1: Fused gate+up+SwiGLU + L1 WHT-64 + Q8_64 per 64-row tile
#pragma omp for schedule(dynamic, 2)
        for (int64_t tk = 0; tk < static_cast<int64_t>(total_tiles); ++tk) {
            const uint32_t gi = static_cast<uint32_t>(tk) / n_tiles;
            const uint32_t tile = static_cast<uint32_t>(tk) - gi * n_tiles;
            const uint8_t* ep = ep_ptrs[gi];
            if (!ep) continue;
            const StrixExpertGroup& grp = groups[gi];
            const uint32_t cnt = grp.count;
            if (cnt == 0u) continue;
            const bool is_q1 = (is_q1_arr[gi] != 0u);

            const int8_t* xq_ptrs[kMaxGroupTokens]{};
            const float* xsc_ptrs[kMaxGroupTokens]{};
            const float* xcorr_ptrs[kMaxGroupTokens]{};
            for (uint32_t t = 0; t < cnt; ++t) {
                xq_ptrs[t] = xq_buf + static_cast<size_t>(grp.tok_idx[t]) * dim;
                xsc_ptrs[t] = xsc_buf + static_cast<size_t>(grp.tok_idx[t]) * nb_x;
                xcorr_ptrs[t] = xcorr_buf + static_cast<size_t>(grp.tok_idx[t]) * nb_x;
            }

            float tile_mid[kMaxGroupTokens][64];
            const uint32_t n0 = tile * 64u;
            if (is_q1) {
                const uint8_t* g_q1 = ep;
                const auto* g_sc = reinterpret_cast<const uint16_t*>(ep + gate_q1_bytes);
                const uint8_t* u_q1 = ep + gate_mat_q1_bytes;
                const auto* u_sc = reinterpret_cast<const uint16_t*>(ep + gate_mat_q1_bytes + gate_q1_bytes);
                if (cnt <= max_quad_cnt) {
                    for (uint32_t j = 0; j < 64u; j += 2u) {
                        const size_t n = n0 + j;
                        float g0[kMaxGroupTokens], u0[kMaxGroupTokens], g1[kMaxGroupTokens], u1[kMaxGroupTokens];
                        htq1_soa_quad_multi_dot_q8(
                            g_q1 + n * gate_q1_row, g_sc + n * gate_sc_row,
                            u_q1 + n * gate_q1_row, u_sc + n * gate_sc_row,
                            g_q1 + (n + 1u) * gate_q1_row, g_sc + (n + 1u) * gate_sc_row,
                            u_q1 + (n + 1u) * gate_q1_row, u_sc + (n + 1u) * gate_sc_row,
                            xq_ptrs, xsc_ptrs, xcorr_ptrs, cnt, nb_x, g0, u0, g1, u1, use_vnni);
                        for (uint32_t t = 0; t < cnt; ++t) {
                            tile_mid[t][j + 0u] = ds41_clamped_swiglu(g0[t], u0[t], swiglu_limit);
                            tile_mid[t][j + 1u] = ds41_clamped_swiglu(g1[t], u1[t], swiglu_limit);
                        }
                    }
                } else {
                    for (uint32_t j = 0; j < 64u; ++j) {
                        const size_t n = n0 + j;
                        float g_dots[kMaxGroupTokens];
                        float u_dots[kMaxGroupTokens];
                        htq1_soa_dual_multi_dot_q8(
                            g_q1 + n * gate_q1_row, g_sc + n * gate_sc_row,
                            u_q1 + n * gate_q1_row, u_sc + n * gate_sc_row,
                            xq_ptrs, xsc_ptrs, xcorr_ptrs, cnt, nb_x, g_dots, u_dots, use_vnni);
                        for (uint32_t t = 0; t < cnt; ++t) {
                            tile_mid[t][j] = ds41_clamped_swiglu(g_dots[t], u_dots[t], swiglu_limit);
                        }
                    }
                }
            } else {
                const uint8_t* g_q2 = ep;
                const auto* g_sc = reinterpret_cast<const uint16_t*>(ep + gate_q2_bytes);
                const uint8_t* u_q2 = ep + gate_mat_bytes;
                const auto* u_sc = reinterpret_cast<const uint16_t*>(ep + gate_mat_bytes + gate_q2_bytes);
                if (cnt <= max_quad_cnt) {
                    for (uint32_t j = 0; j < 64u; j += 2u) {
                        const size_t n = n0 + j;
                        float g0[kMaxGroupTokens], u0[kMaxGroupTokens], g1[kMaxGroupTokens], u1[kMaxGroupTokens];
                        htq2_soa_quad_multi_dot_q8(
                            g_q2 + n * gate_q2_row, g_sc + n * gate_sc_row,
                            u_q2 + n * gate_q2_row, u_sc + n * gate_sc_row,
                            g_q2 + (n + 1u) * gate_q2_row, g_sc + (n + 1u) * gate_sc_row,
                            u_q2 + (n + 1u) * gate_q2_row, u_sc + (n + 1u) * gate_sc_row,
                            xq_ptrs, xsc_ptrs, xcorr_ptrs, cnt, nb_x, g0, u0, g1, u1, use_vnni);
                        for (uint32_t t = 0; t < cnt; ++t) {
                            tile_mid[t][j + 0u] = ds41_clamped_swiglu(g0[t], u0[t], swiglu_limit);
                            tile_mid[t][j + 1u] = ds41_clamped_swiglu(g1[t], u1[t], swiglu_limit);
                        }
                    }
                } else {
                    for (uint32_t j = 0; j < 64u; ++j) {
                        const size_t n = n0 + j;
                        float g_dots[kMaxGroupTokens];
                        float u_dots[kMaxGroupTokens];
                        htq2_soa_dual_multi_dot_q8(
                            g_q2 + n * gate_q2_row, g_sc + n * gate_sc_row,
                            u_q2 + n * gate_q2_row, u_sc + n * gate_sc_row,
                            xq_ptrs, xsc_ptrs, xcorr_ptrs, cnt, nb_x, g_dots, u_dots, use_vnni);
                        for (uint32_t t = 0; t < cnt; ++t) {
                            tile_mid[t][j] = ds41_clamped_swiglu(g_dots[t], u_dots[t], swiglu_limit);
                        }
                    }
                }
            }

            for (uint32_t t = 0; t < cnt; ++t) {
                wht64_inplace(tile_mid[t]);
                const uint32_t p = grp.pair_idx[t];
                quantize_bitplane_q8_64(tile_mid[t],
                                        1u,
                                        mq_buf + static_cast<size_t>(p) * inter_dim + static_cast<size_t>(tile) * 64u,
                                        msc_buf + static_cast<size_t>(p) * nb_m + tile,
                                        mcorr_buf + static_cast<size_t>(p) * nb_m + tile,
                                        use_vnni);
            }
        }

        // Step 2: 64-row tiled down-projection keeping 1 expert slice (36.8 KB) hot per tile and disjoint y_out writes
        const uint32_t n_k_tiles = dim / 64u;
#pragma omp for schedule(dynamic, 1)
        for (int64_t kt = 0; kt < static_cast<int64_t>(n_k_tiles); ++kt) {
            const uint32_t k0 = static_cast<uint32_t>(kt) * 64u;
            for (uint32_t gi = 0; gi < ng; ++gi) {
                const uint8_t* ep = ep_ptrs[gi];
                if (!ep) continue;
                const StrixExpertGroup& grp = groups[gi];
                const uint32_t cnt = grp.count;
                if (cnt == 0u) continue;
                const bool is_q1 = (is_q1_arr[gi] != 0u);

                const int8_t* mq_ptrs[kMaxGroupTokens]{};
                const float* msc_ptrs[kMaxGroupTokens]{};
                const float* mcorr_ptrs[kMaxGroupTokens]{};
                for (uint32_t t = 0; t < cnt; ++t) {
                    const uint32_t p = grp.pair_idx[t];
                    mq_ptrs[t] = mq_buf + static_cast<size_t>(p) * inter_dim;
                    msc_ptrs[t] = msc_buf + static_cast<size_t>(p) * nb_m;
                    mcorr_ptrs[t] = mcorr_buf + static_cast<size_t>(p) * nb_m;
                }

                if (is_q1) {
                    if (cnt <= max_quad_cnt) {
                        for (uint32_t j = 0; j < 64u; j += 4u) {
                            const size_t k = static_cast<size_t>(k0) + j;
                            const uint8_t* d_q1_0 = ep + down_off_q1 + k * down_q1_row;
                            const auto* d_sc_0 = reinterpret_cast<const uint16_t*>(ep + down_off_q1 + down_q1_bytes) + k * down_sc_row;
                            float d0_dots[kMaxGroupTokens], d1_dots[kMaxGroupTokens], d2_dots[kMaxGroupTokens], d3_dots[kMaxGroupTokens];
                            htq1_soa_quad_multi_dot_q8(
                                d_q1_0, d_sc_0,
                                d_q1_0 + down_q1_row, d_sc_0 + down_sc_row,
                                d_q1_0 + 2u * down_q1_row, d_sc_0 + 2u * down_sc_row,
                                d_q1_0 + 3u * down_q1_row, d_sc_0 + 3u * down_sc_row,
                                mq_ptrs, msc_ptrs, mcorr_ptrs, cnt, nb_m,
                                d0_dots, d1_dots, d2_dots, d3_dots, use_vnni);
                            for (uint32_t t = 0; t < cnt; ++t) {
                                const size_t base = static_cast<size_t>(grp.tok_idx[t]) * dim + k;
                                const float wt = grp.weight[t];
                                y_out[base + 0u] += wt * d0_dots[t];
                                y_out[base + 1u] += wt * d1_dots[t];
                                y_out[base + 2u] += wt * d2_dots[t];
                                y_out[base + 3u] += wt * d3_dots[t];
                            }
                        }
                    } else {
                        for (uint32_t j = 0; j < 64u; j += 2u) {
                            const size_t k = static_cast<size_t>(k0) + j;
                            const uint8_t* d_q1_0 = ep + down_off_q1 + k * down_q1_row;
                            const auto* d_sc_0 = reinterpret_cast<const uint16_t*>(ep + down_off_q1 + down_q1_bytes) + k * down_sc_row;
                            const uint8_t* d_q1_1 = d_q1_0 + down_q1_row;
                            const auto* d_sc_1 = d_sc_0 + down_sc_row;
                            float d0_dots[kMaxGroupTokens];
                            float d1_dots[kMaxGroupTokens];
                            htq1_soa_dual_multi_dot_q8(d_q1_0, d_sc_0, d_q1_1, d_sc_1,
                                                       mq_ptrs, msc_ptrs, mcorr_ptrs, cnt, nb_m,
                                                       d0_dots, d1_dots, use_vnni);
                            for (uint32_t t = 0; t < cnt; ++t) {
                                const size_t base = static_cast<size_t>(grp.tok_idx[t]) * dim + k;
                                y_out[base + 0u] += grp.weight[t] * d0_dots[t];
                                y_out[base + 1u] += grp.weight[t] * d1_dots[t];
                            }
                        }
                    }
                } else {
                    if (cnt <= max_quad_cnt) {
                        for (uint32_t j = 0; j < 64u; j += 4u) {
                            const size_t k = static_cast<size_t>(k0) + j;
                            const uint8_t* d_q2_0 = ep + down_off + k * down_q2_row;
                            const auto* d_sc_0 = reinterpret_cast<const uint16_t*>(ep + down_off + down_q2_bytes) + k * down_sc_row;
                            float d0_dots[kMaxGroupTokens], d1_dots[kMaxGroupTokens], d2_dots[kMaxGroupTokens], d3_dots[kMaxGroupTokens];
                            htq2_soa_quad_multi_dot_q8(
                                d_q2_0, d_sc_0,
                                d_q2_0 + down_q2_row, d_sc_0 + down_sc_row,
                                d_q2_0 + 2u * down_q2_row, d_sc_0 + 2u * down_sc_row,
                                d_q2_0 + 3u * down_q2_row, d_sc_0 + 3u * down_sc_row,
                                mq_ptrs, msc_ptrs, mcorr_ptrs, cnt, nb_m,
                                d0_dots, d1_dots, d2_dots, d3_dots, use_vnni);
                            for (uint32_t t = 0; t < cnt; ++t) {
                                const size_t base = static_cast<size_t>(grp.tok_idx[t]) * dim + k;
                                const float wt = grp.weight[t];
                                y_out[base + 0u] += wt * d0_dots[t];
                                y_out[base + 1u] += wt * d1_dots[t];
                                y_out[base + 2u] += wt * d2_dots[t];
                                y_out[base + 3u] += wt * d3_dots[t];
                            }
                        }
                    } else {
                        for (uint32_t j = 0; j < 64u; j += 2u) {
                            const size_t k = static_cast<size_t>(k0) + j;
                            const uint8_t* d_q2_0 = ep + down_off + k * down_q2_row;
                            const auto* d_sc_0 = reinterpret_cast<const uint16_t*>(ep + down_off + down_q2_bytes) + k * down_sc_row;
                            const uint8_t* d_q2_1 = d_q2_0 + down_q2_row;
                            const auto* d_sc_1 = d_sc_0 + down_sc_row;
                            float d0_dots[kMaxGroupTokens];
                            float d1_dots[kMaxGroupTokens];
                            htq2_soa_dual_multi_dot_q8(d_q2_0, d_sc_0, d_q2_1, d_sc_1,
                                                       mq_ptrs, msc_ptrs, mcorr_ptrs, cnt, nb_m,
                                                       d0_dots, d1_dots, use_vnni);
                            for (uint32_t t = 0; t < cnt; ++t) {
                                const size_t base = static_cast<size_t>(grp.tok_idx[t]) * dim + k;
                                y_out[base + 0u] += grp.weight[t] * d0_dots[t];
                                y_out[base + 1u] += grp.weight[t] * d1_dots[t];
                            }
                        }
                    }
                }
            }
        }
    }
}

void ds41_htq1_soa_dual_multi_dot_q8_dispatch(const uint8_t* g_q1,
                                              const uint16_t* g_sc,
                                              const uint8_t* u_q1,
                                              const uint16_t* u_sc,
                                              const int8_t* const* q_ptrs,
                                              const float* const* sc_ptrs,
                                              const float* const* corr_ptrs,
                                              uint32_t cnt,
                                              size_t nb,
                                              float* out_g,
                                              float* out_u,
                                              bool use_vnni,
                                              bool force_scalar) noexcept {
    htq1_soa_dual_multi_dot_q8(g_q1, g_sc, u_q1, u_sc, q_ptrs, sc_ptrs, corr_ptrs, cnt, nb, out_g, out_u, use_vnni, force_scalar);
}

void ds41_htq2_soa_dual_multi_dot_q8_dispatch(const uint8_t* g_q2,
                                              const uint16_t* g_sc,
                                              const uint8_t* u_q2,
                                              const uint16_t* u_sc,
                                              const int8_t* const* q_ptrs,
                                              const float* const* sc_ptrs,
                                              const float* const* corr_ptrs,
                                              uint32_t cnt,
                                              size_t nb,
                                              float* out_g,
                                              float* out_u,
                                              bool use_vnni) noexcept {
    htq2_soa_dual_multi_dot_q8(g_q2, g_sc, u_q2, u_sc, q_ptrs, sc_ptrs, corr_ptrs, cnt, nb, out_g, out_u, use_vnni);
}

void ds41_htq2_soa_moe_cpu(const Ds41ExpertLayer& layer,
                           const float* x_in,
                           const uint32_t* exp_ids,
                           const float* exp_wts,
                           uint32_t B,
                           uint32_t topk,
                           float swiglu_limit,
                           float routed_scale,
                           float* y_out) {
    const uint32_t dim = layer.dim();
    const uint32_t pairs = B * topk;
    std::vector<float> x_rot(static_cast<size_t>(B) * dim);
    for (uint32_t b = 0; b < B; ++b) {
        wht64_vector(x_in + static_cast<size_t>(b) * dim, x_rot.data() + static_cast<size_t>(b) * dim, dim);
    }
    std::vector<StrixExpertGroup> groups(pairs);
    const uint32_t ng = build_expert_groups(exp_ids, exp_wts, B, topk, routed_scale, groups.data(), 8u);
    ds41_htq2_soa_moe_groups_cpu(layer, x_rot.data(), groups.data(), ng, B, topk, swiglu_limit, y_out, true);
}

// ============================================================================
// Ds41KvPool
// ============================================================================
void Ds41KvPool::allocate(uint32_t ctx_len) {
    max_ctx = ctx_len;
    for (size_t i = 0; i < source_layers.size(); ++i) {
        const uint32_t slots = slots_for_owner(i);
        compress_kv[i].assign(static_cast<size_t>(slots) * kCompressKvBytesPerSlot, 0u);
        index_k[i].assign(static_cast<size_t>(slots) * kIndexKBytesPerSlot, 0u);
    }
    window_kv.assign(43ull * 128ull * kWindowBytesPerSlot, 0u);
}

size_t Ds41KvPool::total_allocated_bytes() const noexcept {
    size_t tot = window_kv.size();
    for (size_t i = 0; i < 4; ++i) {
        tot += compress_kv[i].size() + index_k[i].size();
    }
    return tot;
}

uint32_t Ds41KvPool::slots_for_owner(size_t owner_idx) const noexcept {
    if (owner_idx >= 4u) return 0u;
    return (owner_idx < 3u) ? (max_ctx / 2u) : max_ctx; // L2, L8, L14 are 2:1 compressed; L20 is 1:1
}

void Ds41KvPool::write_owner_slot(size_t owner_idx,
                                  uint32_t slot,
                                  const uint8_t* ckv_288,
                                  const uint8_t* ik_68) {
    const uint32_t cap = slots_for_owner(owner_idx);
    if (cap == 0u) return;
    const uint32_t idx = slot % cap;
    std::memcpy(compress_kv[owner_idx].data() + static_cast<size_t>(idx) * kCompressKvBytesPerSlot,
                ckv_288, kCompressKvBytesPerSlot);
    std::memcpy(index_k[owner_idx].data() + static_cast<size_t>(idx) * kIndexKBytesPerSlot,
                ik_68, kIndexKBytesPerSlot);
}

void Ds41KvPool::pack_l20_delta(uint32_t slot_start, uint16_t slot_count, std::vector<uint8_t>& out_delta) const {
    out_delta.resize(static_cast<size_t>(slot_count) * kDeltaBytesPerSlot);
    const uint32_t cap = slots_for_owner(3u);
    if (cap == 0u) return;
    for (uint16_t i = 0; i < slot_count; ++i) {
        const uint32_t idx = (slot_start + i) % cap;
        uint8_t* dst = out_delta.data() + static_cast<size_t>(i) * kDeltaBytesPerSlot;
        std::memcpy(dst, compress_kv[3].data() + static_cast<size_t>(idx) * kCompressKvBytesPerSlot,
                    kCompressKvBytesPerSlot);
        std::memcpy(dst + kCompressKvBytesPerSlot,
                    index_k[3].data() + static_cast<size_t>(idx) * kIndexKBytesPerSlot,
                    kIndexKBytesPerSlot);
    }
}

bool Ds41KvPool::apply_l20_delta(uint32_t slot_start, uint16_t slot_count, const uint8_t* delta_bytes) {
    const uint32_t cap = slots_for_owner(3u);
    if (cap == 0u || (!delta_bytes && slot_count > 0u)) return false;
    for (uint16_t i = 0; i < slot_count; ++i) {
        const uint8_t* src = delta_bytes + static_cast<size_t>(i) * kDeltaBytesPerSlot;
        write_owner_slot(3u, slot_start + i, src, src + kCompressKvBytesPerSlot);
    }
    return true;
}

} // namespace strix::ds41
