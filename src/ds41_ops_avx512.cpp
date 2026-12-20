#include "strix/ds41_ops.h"
#include "strix/htq2_format.h"

#include <algorithm>
#include <cmath>
#include <cstring>

#if defined(__AVX512F__) || defined(_MSC_VER)
#include <immintrin.h>
#endif

namespace strix::ds41::detail {

#if defined(__AVX512F__) || defined(_MSC_VER)

namespace {

inline __m512bh to_bh(__m512i v) noexcept {
#ifdef _MSC_VER
    return v;
#else
    return (__m512bh)(v);
#endif
}

template <uint32_t Cnt>
void htq2_soa_multi_dot_q8_avx512_t(const uint8_t* q2_row,
                                    const uint16_t* sc_row,
                                    const int8_t* const* q_ptrs,
                                    const float* const* sc_ptrs,
                                    const float* const* corr_ptrs,
                                    size_t nb,
                                    float* out_dots) noexcept {
    const __m512i zero = _mm512_setzero_si512();
    const __m512i v_mask03 = _mm512_set1_epi32(0x03030303);
    const __m512i v_shifts = _mm512_set_epi32(
        6, 6, 6, 6,
        4, 4, 4, 4,
        2, 2, 2, 2,
        0, 0, 0, 0);
    // Unsigned +60 offset: {-60, -18, +18, +60} + 60 = {0, 42, 78, 120}.
    const __m128i lut128 = _mm_setr_epi8(
        0, 42, 78, 120, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0);
    const __m512i lut_u8 = _mm512_broadcast_i32x4(lut128);

    __m512 acc_f[Cnt];
    double corr[Cnt]{};
    for (uint32_t t = 0; t < Cnt; ++t) acc_f[t] = _mm512_setzero_ps();

    for (size_t b = 0; b < nb; ++b) {
        if ((b & 3u) == 0u && b + 4u < nb) {
            _mm_prefetch(reinterpret_cast<const char*>(q2_row + (b + 4u) * 16u), _MM_HINT_T0);
        }
        const __m128i q128 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(q2_row + b * 16u));
        const __m512i v = _mm512_broadcast_i32x4(q128);
        const __m512i idx = _mm512_and_epi32(_mm512_srlv_epi32(v, v_shifts), v_mask03);
        const __m512i w_u8 = _mm512_shuffle_epi8(lut_u8, idx);
        const float w_sc = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(static_cast<int>(sc_row[b]))));
        const size_t x_off = b * 64u;

        for (uint32_t t = 0; t < Cnt; ++t) {
            const __m512i xq = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(q_ptrs[t] + x_off));
            const __m512i dp = _mm512_dpbusd_epi32(zero, w_u8, xq);
            const __m512 vsc = _mm512_set1_ps(w_sc * sc_ptrs[t][b]);
            acc_f[t] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(dp), vsc, acc_f[t]);
            corr[t] += static_cast<double>(w_sc) * static_cast<double>(corr_ptrs[t][b]);
        }
    }

    for (uint32_t t = 0; t < Cnt; ++t) {
        out_dots[t] = _mm512_reduce_add_ps(acc_f[t]) - static_cast<float>(corr[t]);
    }
}

template <uint32_t Cnt>
void htq2_soa_dual_multi_dot_q8_avx512_t(const uint8_t* g_q2,
                                         const uint16_t* g_sc,
                                         const uint8_t* u_q2,
                                         const uint16_t* u_sc,
                                         const int8_t* const* q_ptrs,
                                         const float* const* sc_ptrs,
                                         const float* const* corr_ptrs,
                                         size_t nb,
                                         float* out_g,
                                         float* out_u) noexcept {
    const __m512i zero = _mm512_setzero_si512();
    const __m512i v_mask03 = _mm512_set1_epi32(0x03030303);
    const __m512i v_shifts = _mm512_set_epi32(
        6, 6, 6, 6,
        4, 4, 4, 4,
        2, 2, 2, 2,
        0, 0, 0, 0);
    const __m128i lut128 = _mm_setr_epi8(
        0, 42, 78, 120, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0);
    const __m512i lut_u8 = _mm512_broadcast_i32x4(lut128);

    __m512 acc_g[Cnt];
    __m512 acc_u[Cnt];
    double corr_g[Cnt]{};
    double corr_u[Cnt]{};
    for (uint32_t t = 0; t < Cnt; ++t) {
        acc_g[t] = _mm512_setzero_ps();
        acc_u[t] = _mm512_setzero_ps();
    }

    for (size_t b = 0; b < nb; ++b) {
        if ((b & 3u) == 0u && b + 4u < nb) {
            _mm_prefetch(reinterpret_cast<const char*>(g_q2 + (b + 4u) * 16u), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(u_q2 + (b + 4u) * 16u), _MM_HINT_T0);
        }
        const __m128i g128 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(g_q2 + b * 16u));
        const __m512i gv = _mm512_broadcast_i32x4(g128);
        const __m512i g_idx = _mm512_and_epi32(_mm512_srlv_epi32(gv, v_shifts), v_mask03);
        const __m512i g_u8 = _mm512_shuffle_epi8(lut_u8, g_idx);
        const float gs = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(static_cast<int>(g_sc[b]))));

        const __m128i u128 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(u_q2 + b * 16u));
        const __m512i uv = _mm512_broadcast_i32x4(u128);
        const __m512i u_idx = _mm512_and_epi32(_mm512_srlv_epi32(uv, v_shifts), v_mask03);
        const __m512i u_u8 = _mm512_shuffle_epi8(lut_u8, u_idx);
        const float us = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(static_cast<int>(u_sc[b]))));

        const size_t x_off = b * 64u;
        for (uint32_t t = 0; t < Cnt; ++t) {
            const __m512i xq = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(q_ptrs[t] + x_off));
            const __m512i dp_g = _mm512_dpbusd_epi32(zero, g_u8, xq);
            const __m512i dp_u = _mm512_dpbusd_epi32(zero, u_u8, xq);
            const float xsc = sc_ptrs[t][b];
            const double xc = static_cast<double>(corr_ptrs[t][b]);
            acc_g[t] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(dp_g), _mm512_set1_ps(gs * xsc), acc_g[t]);
            acc_u[t] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(dp_u), _mm512_set1_ps(us * xsc), acc_u[t]);
            corr_g[t] += static_cast<double>(gs) * xc;
            corr_u[t] += static_cast<double>(us) * xc;
        }
    }

    for (uint32_t t = 0; t < Cnt; ++t) {
        out_g[t] = _mm512_reduce_add_ps(acc_g[t]) - static_cast<float>(corr_g[t]);
        out_u[t] = _mm512_reduce_add_ps(acc_u[t]) - static_cast<float>(corr_u[t]);
    }
}

template <uint32_t Cnt>
void htq2_soa_quad_multi_dot_q8_avx512_t(const uint8_t* g_q2_0,
                                         const uint16_t* g_sc_0,
                                         const uint8_t* u_q2_0,
                                         const uint16_t* u_sc_0,
                                         const uint8_t* g_q2_1,
                                         const uint16_t* g_sc_1,
                                         const uint8_t* u_q2_1,
                                         const uint16_t* u_sc_1,
                                         const int8_t* const* q_ptrs,
                                         const float* const* sc_ptrs,
                                         const float* const* corr_ptrs,
                                         size_t nb,
                                         float* out_g0,
                                         float* out_u0,
                                         float* out_g1,
                                         float* out_u1) noexcept {
    const __m512i zero = _mm512_setzero_si512();
    const __m512i v_mask03 = _mm512_set1_epi32(0x03030303);
    const __m512i v_shifts = _mm512_set_epi32(
        6, 6, 6, 6,
        4, 4, 4, 4,
        2, 2, 2, 2,
        0, 0, 0, 0);
    const __m128i lut128 = _mm_setr_epi8(
        0, 42, 78, 120, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0);
    const __m512i lut_u8 = _mm512_broadcast_i32x4(lut128);

    __m512 ag0[Cnt], au0[Cnt], ag1[Cnt], au1[Cnt];
    float cg0[Cnt]{}, cu0[Cnt]{}, cg1[Cnt]{}, cu1[Cnt]{};
    for (uint32_t t = 0; t < Cnt; ++t) {
        ag0[t] = _mm512_setzero_ps();
        au0[t] = _mm512_setzero_ps();
        ag1[t] = _mm512_setzero_ps();
        au1[t] = _mm512_setzero_ps();
    }

    auto dec_u8 = [&](const uint8_t* q2_ptr) noexcept -> __m512i {
        const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(q2_ptr));
        const __m512i bv = _mm512_broadcast_i32x4(raw);
        const __m512i idx = _mm512_and_epi32(_mm512_srlv_epi32(bv, v_shifts), v_mask03);
        return _mm512_shuffle_epi8(lut_u8, idx);
    };

    for (size_t b = 0; b < nb; ++b) {
        if ((b & 3u) == 0u && b + 4u < nb) {
            _mm_prefetch(reinterpret_cast<const char*>(g_q2_0 + (b + 4u) * 16u), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(u_q2_0 + (b + 4u) * 16u), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(g_q2_1 + (b + 4u) * 16u), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(u_q2_1 + (b + 4u) * 16u), _MM_HINT_T0);
        }
        const __m512i g0_u8 = dec_u8(g_q2_0 + b * 16u);
        const __m512i u0_u8 = dec_u8(u_q2_0 + b * 16u);
        const __m512i g1_u8 = dec_u8(g_q2_1 + b * 16u);
        const __m512i u1_u8 = dec_u8(u_q2_1 + b * 16u);
        const float gs0 = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(static_cast<int>(g_sc_0[b]))));
        const float us0 = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(static_cast<int>(u_sc_0[b]))));
        const float gs1 = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(static_cast<int>(g_sc_1[b]))));
        const float us1 = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(static_cast<int>(u_sc_1[b]))));

        const size_t x_off = b * 64u;
        for (uint32_t t = 0; t < Cnt; ++t) {
            const __m512i xq = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(q_ptrs[t] + x_off));
            const float xsc = sc_ptrs[t][b];
            const float xc = corr_ptrs[t][b];
            const __m512i dpg0 = _mm512_dpbusd_epi32(zero, g0_u8, xq);
            const __m512i dpu0 = _mm512_dpbusd_epi32(zero, u0_u8, xq);
            const __m512i dpg1 = _mm512_dpbusd_epi32(zero, g1_u8, xq);
            const __m512i dpu1 = _mm512_dpbusd_epi32(zero, u1_u8, xq);
            ag0[t] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(dpg0), _mm512_set1_ps(gs0 * xsc), ag0[t]);
            au0[t] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(dpu0), _mm512_set1_ps(us0 * xsc), au0[t]);
            ag1[t] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(dpg1), _mm512_set1_ps(gs1 * xsc), ag1[t]);
            au1[t] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(dpu1), _mm512_set1_ps(us1 * xsc), au1[t]);
            cg0[t] += gs0 * xc;
            cu0[t] += us0 * xc;
            cg1[t] += gs1 * xc;
            cu1[t] += us1 * xc;
        }
    }

    for (uint32_t t = 0; t < Cnt; ++t) {
        out_g0[t] = _mm512_reduce_add_ps(ag0[t]) - cg0[t];
        out_u0[t] = _mm512_reduce_add_ps(au0[t]) - cu0[t];
        out_g1[t] = _mm512_reduce_add_ps(ag1[t]) - cg1[t];
        out_u1[t] = _mm512_reduce_add_ps(au1[t]) - cu1[t];
    }
}

template <uint32_t Cnt>
void htq1_soa_multi_dot_q8_avx512_t(const uint8_t* q1_row,
                                    const uint16_t* sc_row,
                                    const int8_t* const* q_ptrs,
                                    const float* const* sc_ptrs,
                                    const float* const* corr_ptrs,
                                    size_t nb,
                                    float* out_dots) noexcept {
    const __m512i zero = _mm512_setzero_si512();
    __m512 acc_f[Cnt];
    double corr[Cnt]{};
    for (uint32_t t = 0; t < Cnt; ++t) acc_f[t] = _mm512_setzero_ps();

    for (size_t b = 0; b < nb; ++b) {
        if ((b & 7u) == 0u && b + 8u < nb) {
            _mm_prefetch(reinterpret_cast<const char*>(q1_row + (b + 8u) * 8u), _MM_HINT_T0);
        }
        uint64_t m64 = 0ull;
        std::memcpy(&m64, q1_row + b * 8u, sizeof(m64));
        const __m512i w_u8 = _mm512_maskz_set1_epi8(_cvtu64_mask64(m64), 120);
        const float w_sc = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(static_cast<int>(sc_row[b]))));
        const size_t x_off = b * 64u;

        for (uint32_t t = 0; t < Cnt; ++t) {
            const __m512i xq = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(q_ptrs[t] + x_off));
            const __m512i dp = _mm512_dpbusd_epi32(zero, w_u8, xq);
            acc_f[t] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(dp), _mm512_set1_ps(w_sc * sc_ptrs[t][b]), acc_f[t]);
            corr[t] += static_cast<double>(w_sc) * static_cast<double>(corr_ptrs[t][b]);
        }
    }

    for (uint32_t t = 0; t < Cnt; ++t) {
        out_dots[t] = _mm512_reduce_add_ps(acc_f[t]) - static_cast<float>(corr[t]);
    }
}

template <uint32_t Cnt>
void htq1_soa_dual_multi_dot_q8_avx512_t(const uint8_t* g_q1,
                                         const uint16_t* g_sc,
                                         const uint8_t* u_q1,
                                         const uint16_t* u_sc,
                                         const int8_t* const* q_ptrs,
                                         const float* const* sc_ptrs,
                                         const float* const* corr_ptrs,
                                         size_t nb,
                                         float* out_g,
                                         float* out_u) noexcept {
    const __m512i zero = _mm512_setzero_si512();
    __m512 acc_g[Cnt], acc_u[Cnt];
    double corr_g[Cnt]{}, corr_u[Cnt]{};
    for (uint32_t t = 0; t < Cnt; ++t) {
        acc_g[t] = _mm512_setzero_ps();
        acc_u[t] = _mm512_setzero_ps();
    }

    for (size_t b = 0; b < nb; ++b) {
        if ((b & 7u) == 0u && b + 8u < nb) {
            _mm_prefetch(reinterpret_cast<const char*>(g_q1 + (b + 8u) * 8u), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(u_q1 + (b + 8u) * 8u), _MM_HINT_T0);
        }
        uint64_t mg = 0ull, mu = 0ull;
        std::memcpy(&mg, g_q1 + b * 8u, sizeof(mg));
        std::memcpy(&mu, u_q1 + b * 8u, sizeof(mu));
        const __m512i g_u8 = _mm512_maskz_set1_epi8(_cvtu64_mask64(mg), 120);
        const __m512i u_u8 = _mm512_maskz_set1_epi8(_cvtu64_mask64(mu), 120);
        const float gs = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(static_cast<int>(g_sc[b]))));
        const float us = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(static_cast<int>(u_sc[b]))));

        const size_t x_off = b * 64u;
        for (uint32_t t = 0; t < Cnt; ++t) {
            const __m512i xq = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(q_ptrs[t] + x_off));
            const __m512i dp_g = _mm512_dpbusd_epi32(zero, g_u8, xq);
            const __m512i dp_u = _mm512_dpbusd_epi32(zero, u_u8, xq);
            const float xsc = sc_ptrs[t][b];
            const double xc = static_cast<double>(corr_ptrs[t][b]);
            acc_g[t] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(dp_g), _mm512_set1_ps(gs * xsc), acc_g[t]);
            acc_u[t] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(dp_u), _mm512_set1_ps(us * xsc), acc_u[t]);
            corr_g[t] += static_cast<double>(gs) * xc;
            corr_u[t] += static_cast<double>(us) * xc;
        }
    }

    for (uint32_t t = 0; t < Cnt; ++t) {
        out_g[t] = _mm512_reduce_add_ps(acc_g[t]) - static_cast<float>(corr_g[t]);
        out_u[t] = _mm512_reduce_add_ps(acc_u[t]) - static_cast<float>(corr_u[t]);
    }
}

template <uint32_t Cnt>
void htq1_soa_quad_multi_dot_q8_avx512_t(const uint8_t* q1_0,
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
    const __m512i zero = _mm512_setzero_si512();
    __m512 a0[Cnt], a1[Cnt], a2[Cnt], a3[Cnt];
    float c0[Cnt]{}, c1[Cnt]{}, c2[Cnt]{}, c3[Cnt]{};
    for (uint32_t t = 0; t < Cnt; ++t) {
        a0[t] = _mm512_setzero_ps();
        a1[t] = _mm512_setzero_ps();
        a2[t] = _mm512_setzero_ps();
        a3[t] = _mm512_setzero_ps();
    }

    auto dec_q1 = [](const uint8_t* p) noexcept -> __m512i {
        uint64_t m = 0ull;
        std::memcpy(&m, p, sizeof(m));
        return _mm512_maskz_set1_epi8(_cvtu64_mask64(m), 120);
    };

    for (size_t b = 0; b < nb; ++b) {
        if ((b & 7u) == 0u && b + 8u < nb) {
            _mm_prefetch(reinterpret_cast<const char*>(q1_0 + (b + 8u) * 8u), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(q1_1 + (b + 8u) * 8u), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(q1_2 + (b + 8u) * 8u), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(q1_3 + (b + 8u) * 8u), _MM_HINT_T0);
        }
        const __m512i w0 = dec_q1(q1_0 + b * 8u);
        const __m512i w1 = dec_q1(q1_1 + b * 8u);
        const __m512i w2 = dec_q1(q1_2 + b * 8u);
        const __m512i w3 = dec_q1(q1_3 + b * 8u);
        const float s0 = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(static_cast<int>(sc_0[b]))));
        const float s1 = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(static_cast<int>(sc_1[b]))));
        const float s2 = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(static_cast<int>(sc_2[b]))));
        const float s3 = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(static_cast<int>(sc_3[b]))));

        const size_t x_off = b * 64u;
        for (uint32_t t = 0; t < Cnt; ++t) {
            const __m512i xq = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(q_ptrs[t] + x_off));
            const float xsc = sc_ptrs[t][b];
            const float xc = corr_ptrs[t][b];
            a0[t] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(zero, w0, xq)), _mm512_set1_ps(s0 * xsc), a0[t]);
            a1[t] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(zero, w1, xq)), _mm512_set1_ps(s1 * xsc), a1[t]);
            a2[t] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(zero, w2, xq)), _mm512_set1_ps(s2 * xsc), a2[t]);
            a3[t] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(zero, w3, xq)), _mm512_set1_ps(s3 * xsc), a3[t]);
            c0[t] += s0 * xc;
            c1[t] += s1 * xc;
            c2[t] += s2 * xc;
            c3[t] += s3 * xc;
        }
    }

    for (uint32_t t = 0; t < Cnt; ++t) {
        out0[t] = _mm512_reduce_add_ps(a0[t]) - c0[t];
        out1[t] = _mm512_reduce_add_ps(a1[t]) - c1[t];
        out2[t] = _mm512_reduce_add_ps(a2[t]) - c2[t];
        out3[t] = _mm512_reduce_add_ps(a3[t]) - c3[t];
    }
}

template <uint32_t Cnt>
void q8_64_multi_dot_avx512_t(const int8_t* w_q8,
                              const float* w_sc,
                              const int8_t* const* x_q8,
                              const float* const* x_sc,
                              const float* const* x_corr,
                              size_t nb,
                              float* out_dots) noexcept {
    const __m512i zero = _mm512_setzero_si512();
    const __m512i v_80 = _mm512_set1_epi8(static_cast<char>(0x80));
    __m512 acc_f[Cnt];
    double corr[Cnt]{};
    for (uint32_t t = 0; t < Cnt; ++t) acc_f[t] = _mm512_setzero_ps();

    for (size_t b = 0; b < nb; ++b) {
        if (b + 2u < nb) {
            _mm_prefetch(reinterpret_cast<const char*>(w_q8 + (b + 2u) * 64u), _MM_HINT_T0);
        }
        const __m512i w = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(w_q8 + b * 64u));
        const __m512i w_u8 = _mm512_xor_si512(w, v_80);
        const float ws = w_sc[b];
        const size_t x_off = b * 64u;

        for (uint32_t t = 0; t < Cnt; ++t) {
            const __m512i xq = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(x_q8[t] + x_off));
            const __m512i dp = _mm512_dpbusd_epi32(zero, w_u8, xq);
            const __m512 vsc = _mm512_set1_ps(ws * x_sc[t][b]);
            acc_f[t] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(dp), vsc, acc_f[t]);
            corr[t] += static_cast<double>(ws) * static_cast<double>(x_corr[t][b]);
        }
    }

    for (uint32_t t = 0; t < Cnt; ++t) {
        out_dots[t] = _mm512_reduce_add_ps(acc_f[t]) - static_cast<float>(corr[t]);
    }
}

template <uint32_t Cnt>
void q8_64_multi_dot_2r_avx512_t(const int8_t* w0_q8,
                                 const float* w0_sc,
                                 const int8_t* w1_q8,
                                 const float* w1_sc,
                                 const int8_t* const* x_q8,
                                 const float* const* x_sc,
                                 const float* const* x_corr,
                                 size_t nb,
                                 float* out0,
                                 float* out1) noexcept {
    const __m512i zero = _mm512_setzero_si512();
    const __m512i v_80 = _mm512_set1_epi8(static_cast<char>(0x80));
    __m512 acc0[Cnt];
    __m512 acc1[Cnt];
    double corr0[Cnt]{};
    double corr1[Cnt]{};
    for (uint32_t t = 0; t < Cnt; ++t) {
        acc0[t] = _mm512_setzero_ps();
        acc1[t] = _mm512_setzero_ps();
    }

    for (size_t b = 0; b < nb; ++b) {
        if (b + 2u < nb) {
            _mm_prefetch(reinterpret_cast<const char*>(w0_q8 + (b + 2u) * 64u), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(w1_q8 + (b + 2u) * 64u), _MM_HINT_T0);
        }
        const __m512i w0_u8 = _mm512_xor_si512(
            _mm512_loadu_si512(reinterpret_cast<const __m512i*>(w0_q8 + b * 64u)), v_80);
        const float ws0 = w0_sc[b];

        const __m512i w1_u8 = _mm512_xor_si512(
            _mm512_loadu_si512(reinterpret_cast<const __m512i*>(w1_q8 + b * 64u)), v_80);
        const float ws1 = w1_sc[b];

        const size_t x_off = b * 64u;
        for (uint32_t t = 0; t < Cnt; ++t) {
            const __m512i xq = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(x_q8[t] + x_off));
            const __m512i dp0 = _mm512_dpbusd_epi32(zero, w0_u8, xq);
            const __m512i dp1 = _mm512_dpbusd_epi32(zero, w1_u8, xq);
            const float xsc = x_sc[t][b];
            const double xc = static_cast<double>(x_corr[t][b]);
            acc0[t] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(dp0), _mm512_set1_ps(ws0 * xsc), acc0[t]);
            acc1[t] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(dp1), _mm512_set1_ps(ws1 * xsc), acc1[t]);
            corr0[t] += static_cast<double>(ws0) * xc;
            corr1[t] += static_cast<double>(ws1) * xc;
        }
    }

    for (uint32_t t = 0; t < Cnt; ++t) {
        out0[t] = _mm512_reduce_add_ps(acc0[t]) - static_cast<float>(corr0[t]);
        out1[t] = _mm512_reduce_add_ps(acc1[t]) - static_cast<float>(corr1[t]);
    }
}

template <uint32_t Cnt>
void q8_64_multi_dot_4r_avx512_t(const int8_t* w0_q8,
                                 const float* w0_sc,
                                 const int8_t* w1_q8,
                                 const float* w1_sc,
                                 const int8_t* w2_q8,
                                 const float* w2_sc,
                                 const int8_t* w3_q8,
                                 const float* w3_sc,
                                 const int8_t* const* x_q8,
                                 const float* const* x_sc,
                                 const float* const* x_corr,
                                 size_t nb,
                                 float* out0,
                                 float* out1,
                                 float* out2,
                                 float* out3) noexcept {
    const __m512i zero = _mm512_setzero_si512();
    const __m512i v_80 = _mm512_set1_epi8(static_cast<char>(0x80));
    __m512 acc0[Cnt], acc1[Cnt], acc2[Cnt], acc3[Cnt];
    float corr0[Cnt]{}, corr1[Cnt]{}, corr2[Cnt]{}, corr3[Cnt]{};
    for (uint32_t t = 0; t < Cnt; ++t) {
        acc0[t] = _mm512_setzero_ps();
        acc1[t] = _mm512_setzero_ps();
        acc2[t] = _mm512_setzero_ps();
        acc3[t] = _mm512_setzero_ps();
    }

    for (size_t b = 0; b < nb; ++b) {
        if (b + 2u < nb) {
            _mm_prefetch(reinterpret_cast<const char*>(w0_q8 + (b + 2u) * 64u), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(w1_q8 + (b + 2u) * 64u), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(w2_q8 + (b + 2u) * 64u), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(w3_q8 + (b + 2u) * 64u), _MM_HINT_T0);
        }
        const __m512i w0_u8 = _mm512_xor_si512(
            _mm512_loadu_si512(reinterpret_cast<const __m512i*>(w0_q8 + b * 64u)), v_80);
        const __m512i w1_u8 = _mm512_xor_si512(
            _mm512_loadu_si512(reinterpret_cast<const __m512i*>(w1_q8 + b * 64u)), v_80);
        const __m512i w2_u8 = _mm512_xor_si512(
            _mm512_loadu_si512(reinterpret_cast<const __m512i*>(w2_q8 + b * 64u)), v_80);
        const __m512i w3_u8 = _mm512_xor_si512(
            _mm512_loadu_si512(reinterpret_cast<const __m512i*>(w3_q8 + b * 64u)), v_80);
        const float ws0 = w0_sc[b];
        const float ws1 = w1_sc[b];
        const float ws2 = w2_sc[b];
        const float ws3 = w3_sc[b];

        const size_t x_off = b * 64u;
        for (uint32_t t = 0; t < Cnt; ++t) {
            const __m512i xq = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(x_q8[t] + x_off));
            const float xsc = x_sc[t][b];
            const float xc = x_corr[t][b];
            const __m512i dp0 = _mm512_dpbusd_epi32(zero, w0_u8, xq);
            const __m512i dp1 = _mm512_dpbusd_epi32(zero, w1_u8, xq);
            const __m512i dp2 = _mm512_dpbusd_epi32(zero, w2_u8, xq);
            const __m512i dp3 = _mm512_dpbusd_epi32(zero, w3_u8, xq);
            acc0[t] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(dp0), _mm512_set1_ps(ws0 * xsc), acc0[t]);
            acc1[t] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(dp1), _mm512_set1_ps(ws1 * xsc), acc1[t]);
            acc2[t] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(dp2), _mm512_set1_ps(ws2 * xsc), acc2[t]);
            acc3[t] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(dp3), _mm512_set1_ps(ws3 * xsc), acc3[t]);
            corr0[t] += ws0 * xc;
            corr1[t] += ws1 * xc;
            corr2[t] += ws2 * xc;
            corr3[t] += ws3 * xc;
        }
    }

    for (uint32_t t = 0; t < Cnt; ++t) {
        out0[t] = _mm512_reduce_add_ps(acc0[t]) - corr0[t];
        out1[t] = _mm512_reduce_add_ps(acc1[t]) - corr1[t];
        out2[t] = _mm512_reduce_add_ps(acc2[t]) - corr2[t];
        out3[t] = _mm512_reduce_add_ps(acc3[t]) - corr3[t];
    }
}

template <uint32_t Cnt>
void q4_64_multi_dot_avx512_t(const uint8_t* w_q4,
                              const float* w_sc,
                              const int8_t* const* x_q8,
                              const float* const* x_sc,
                              const float* const* x_corr,
                              size_t nb,
                              float* out_dots) noexcept {
    const __m512i zero = _mm512_setzero_si512();
    const __m256i v_0f = _mm256_set1_epi8(0x0F);
    __m512 acc_f[Cnt];
    double corr[Cnt]{};
    for (uint32_t t = 0; t < Cnt; ++t) acc_f[t] = _mm512_setzero_ps();

    for (size_t b = 0; b < nb; ++b) {
        if ((b & 1u) == 0u && b + 4u < nb) {
            _mm_prefetch(reinterpret_cast<const char*>(w_q4 + (b + 4u) * 32u), _MM_HINT_T0);
        }
        const __m256i p = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w_q4 + b * 32u));
        const __m256i lo = _mm256_and_si256(p, v_0f);
        const __m256i hi = _mm256_and_si256(_mm256_srli_epi16(p, 4), v_0f);
        const __m512i w_u8 = _mm512_inserti64x4(_mm512_castsi256_si512(lo), hi, 1);
        const float ws = w_sc[b];
        const size_t x_off = b * 64u;

        for (uint32_t t = 0; t < Cnt; ++t) {
            const __m512i xq = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(x_q8[t] + x_off));
            const __m512i dp = _mm512_dpbusd_epi32(zero, w_u8, xq);
            const __m512 vsc = _mm512_set1_ps(ws * x_sc[t][b]);
            acc_f[t] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(dp), vsc, acc_f[t]);
            corr[t] += static_cast<double>(ws) * (static_cast<double>(x_corr[t][b]) * 0.0625);
        }
    }

    for (uint32_t t = 0; t < Cnt; ++t) {
        out_dots[t] = _mm512_reduce_add_ps(acc_f[t]) - static_cast<float>(corr[t]);
    }
}

template <uint32_t Cnt>
void q4_64_multi_dot_2r_avx512_t(const uint8_t* w0_q4,
                                 const float* w0_sc,
                                 const uint8_t* w1_q4,
                                 const float* w1_sc,
                                 const int8_t* const* x_q8,
                                 const float* const* x_sc,
                                 const float* const* x_corr,
                                 size_t nb,
                                 float* out0,
                                 float* out1) noexcept {
    const __m512i zero = _mm512_setzero_si512();
    const __m256i v_0f = _mm256_set1_epi8(0x0F);
    __m512 acc0[Cnt];
    __m512 acc1[Cnt];
    double corr0[Cnt]{};
    double corr1[Cnt]{};
    for (uint32_t t = 0; t < Cnt; ++t) {
        acc0[t] = _mm512_setzero_ps();
        acc1[t] = _mm512_setzero_ps();
    }

    for (size_t b = 0; b < nb; ++b) {
        if ((b & 1u) == 0u && b + 4u < nb) {
            _mm_prefetch(reinterpret_cast<const char*>(w0_q4 + (b + 4u) * 32u), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(w1_q4 + (b + 4u) * 32u), _MM_HINT_T0);
        }
        const __m256i p0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w0_q4 + b * 32u));
        const __m512i w0_u8 = _mm512_inserti64x4(
            _mm512_castsi256_si512(_mm256_and_si256(p0, v_0f)),
            _mm256_and_si256(_mm256_srli_epi16(p0, 4), v_0f),
            1);
        const float ws0 = w0_sc[b];

        const __m256i p1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w1_q4 + b * 32u));
        const __m512i w1_u8 = _mm512_inserti64x4(
            _mm512_castsi256_si512(_mm256_and_si256(p1, v_0f)),
            _mm256_and_si256(_mm256_srli_epi16(p1, 4), v_0f),
            1);
        const float ws1 = w1_sc[b];

        const size_t x_off = b * 64u;
        for (uint32_t t = 0; t < Cnt; ++t) {
            const __m512i xq = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(x_q8[t] + x_off));
            const __m512i dp0 = _mm512_dpbusd_epi32(zero, w0_u8, xq);
            const __m512i dp1 = _mm512_dpbusd_epi32(zero, w1_u8, xq);
            const float xsc = x_sc[t][b];
            const double xc = static_cast<double>(x_corr[t][b]) * 0.0625;
            acc0[t] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(dp0), _mm512_set1_ps(ws0 * xsc), acc0[t]);
            acc1[t] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(dp1), _mm512_set1_ps(ws1 * xsc), acc1[t]);
            corr0[t] += static_cast<double>(ws0) * xc;
            corr1[t] += static_cast<double>(ws1) * xc;
        }
    }

    for (uint32_t t = 0; t < Cnt; ++t) {
        out0[t] = _mm512_reduce_add_ps(acc0[t]) - static_cast<float>(corr0[t]);
        out1[t] = _mm512_reduce_add_ps(acc1[t]) - static_cast<float>(corr1[t]);
    }
}

template <uint32_t Cnt>
void q4_64_multi_dot_4r_avx512_t(const uint8_t* w0_q4,
                                 const float* w0_sc,
                                 const uint8_t* w1_q4,
                                 const float* w1_sc,
                                 const uint8_t* w2_q4,
                                 const float* w2_sc,
                                 const uint8_t* w3_q4,
                                 const float* w3_sc,
                                 const int8_t* const* x_q8,
                                 const float* const* x_sc,
                                 const float* const* x_corr,
                                 size_t nb,
                                 float* out0,
                                 float* out1,
                                 float* out2,
                                 float* out3) noexcept {
    const __m512i zero = _mm512_setzero_si512();
    const __m256i v_0f = _mm256_set1_epi8(0x0F);
    __m512 acc0[Cnt], acc1[Cnt], acc2[Cnt], acc3[Cnt];
    float corr0[Cnt]{}, corr1[Cnt]{}, corr2[Cnt]{}, corr3[Cnt]{};
    for (uint32_t t = 0; t < Cnt; ++t) {
        acc0[t] = _mm512_setzero_ps();
        acc1[t] = _mm512_setzero_ps();
        acc2[t] = _mm512_setzero_ps();
        acc3[t] = _mm512_setzero_ps();
    }

    auto dec_q4 = [&](const uint8_t* wp) noexcept -> __m512i {
        const __m256i p = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wp));
        return _mm512_inserti64x4(
            _mm512_castsi256_si512(_mm256_and_si256(p, v_0f)),
            _mm256_and_si256(_mm256_srli_epi16(p, 4), v_0f),
            1);
    };

    for (size_t b = 0; b < nb; ++b) {
        if ((b & 1u) == 0u && b + 4u < nb) {
            _mm_prefetch(reinterpret_cast<const char*>(w0_q4 + (b + 4u) * 32u), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(w1_q4 + (b + 4u) * 32u), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(w2_q4 + (b + 4u) * 32u), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(w3_q4 + (b + 4u) * 32u), _MM_HINT_T0);
        }
        const __m512i w0_u8 = dec_q4(w0_q4 + b * 32u);
        const __m512i w1_u8 = dec_q4(w1_q4 + b * 32u);
        const __m512i w2_u8 = dec_q4(w2_q4 + b * 32u);
        const __m512i w3_u8 = dec_q4(w3_q4 + b * 32u);
        const float ws0 = w0_sc[b];
        const float ws1 = w1_sc[b];
        const float ws2 = w2_sc[b];
        const float ws3 = w3_sc[b];

        const size_t x_off = b * 64u;
        for (uint32_t t = 0; t < Cnt; ++t) {
            const __m512i xq = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(x_q8[t] + x_off));
            const float xsc = x_sc[t][b];
            const float xc = x_corr[t][b] * 0.0625f;
            const __m512i dp0 = _mm512_dpbusd_epi32(zero, w0_u8, xq);
            const __m512i dp1 = _mm512_dpbusd_epi32(zero, w1_u8, xq);
            const __m512i dp2 = _mm512_dpbusd_epi32(zero, w2_u8, xq);
            const __m512i dp3 = _mm512_dpbusd_epi32(zero, w3_u8, xq);
            acc0[t] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(dp0), _mm512_set1_ps(ws0 * xsc), acc0[t]);
            acc1[t] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(dp1), _mm512_set1_ps(ws1 * xsc), acc1[t]);
            acc2[t] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(dp2), _mm512_set1_ps(ws2 * xsc), acc2[t]);
            acc3[t] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(dp3), _mm512_set1_ps(ws3 * xsc), acc3[t]);
            corr0[t] += ws0 * xc;
            corr1[t] += ws1 * xc;
            corr2[t] += ws2 * xc;
            corr3[t] += ws3 * xc;
        }
    }

    for (uint32_t t = 0; t < Cnt; ++t) {
        out0[t] = _mm512_reduce_add_ps(acc0[t]) - corr0[t];
        out1[t] = _mm512_reduce_add_ps(acc1[t]) - corr1[t];
        out2[t] = _mm512_reduce_add_ps(acc2[t]) - corr2[t];
        out3[t] = _mm512_reduce_add_ps(acc3[t]) - corr3[t];
    }
}

template <uint32_t Cnt>
void fp8_matvec_row_avx512_bf16_t(const uint8_t* wr,
                                  const uint8_t* sr,
                                  uint32_t nb,
                                  const uint16_t* const* x_hi_ptrs,
                                  float* out_y) noexcept {
    const __m512 v_zero_f = _mm512_setzero_ps();
    const __m512i v_80 = _mm512_set1_epi16(0x0080);
    const __m512i v_7F = _mm512_set1_epi16(0x007F);
    const __m512i v_8 = _mm512_set1_epi16(8);
    const __m512i v_3C00 = _mm512_set1_epi16(0x3C00);
    const __m512i kSubnormBf16 = _mm512_set_epi16(
        0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 0,
        0x3C60, 0x3C40, 0x3C20, 0x3C00, 0x3BC0, 0x3B80, 0x3B00, 0x0000);

    __m512 acc_hi[Cnt];
    for (uint32_t t = 0; t < Cnt; ++t) {
        acc_hi[t] = v_zero_f;
    }

    for (uint32_t b = 0; b < nb; ++b) {
        const uint8_t sb = sr[b];
        if (sb == 0u) continue;
        const uint32_t bits = static_cast<uint32_t>(sb) << 23;
        float sc = 0.0f;
        std::memcpy(&sc, &bits, 4);
        const __m512 vsc = _mm512_set1_ps(sc);

        const __m512i vb = _mm512_cvtepu8_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(wr + static_cast<size_t>(b) * 32u)));
        const __m512i sign_b = _mm512_slli_epi16(_mm512_and_si512(vb, v_80), 8);
        const __m512i abs7 = _mm512_and_si512(vb, v_7F);
        const __m512i norm16 = _mm512_add_epi16(_mm512_slli_epi16(abs7, 4), v_3C00);
        const __mmask32 m_sub = _mm512_cmpgt_epi16_mask(v_8, abs7);
        const __m512i mag16 = _mm512_mask_mov_epi16(norm16, m_sub, _mm512_permutexvar_epi16(abs7, kSubnormBf16));
        const __mmask32 m_not_nan = _mm512_cmpneq_epi16_mask(abs7, v_7F);
        const __m512i w_bf16 = _mm512_maskz_mov_epi16(m_not_nan, _mm512_or_si512(mag16, sign_b));
        const __m512bh w_bh = to_bh(w_bf16);
        const size_t c_off = static_cast<size_t>(b) * 32u;

        for (uint32_t t = 0; t < Cnt; ++t) {
            const __m512bh xh = to_bh(_mm512_loadu_si512(reinterpret_cast<const __m512i*>(x_hi_ptrs[t] + c_off)));
            const __m512 d_hi = _mm512_dpbf16_ps(v_zero_f, w_bh, xh);
            acc_hi[t] = _mm512_fmadd_ps(d_hi, vsc, acc_hi[t]);
        }
    }

    for (uint32_t t = 0; t < Cnt; ++t) {
        out_y[t] = _mm512_reduce_add_ps(acc_hi[t]);
    }
}

template <uint32_t Cnt>
void bf16_matvec_row_avx512_bf16_t(const uint16_t* wr,
                                   uint32_t cols,
                                   const uint16_t* const* x_hi_ptrs,
                                   const uint16_t* const* x_lo_ptrs,
                                   float* out_y) noexcept {
    __m512 acc_hi[Cnt];
    __m512 acc_lo[Cnt];
    for (uint32_t t = 0; t < Cnt; ++t) {
        acc_hi[t] = _mm512_setzero_ps();
        acc_lo[t] = _mm512_setzero_ps();
    }

    for (uint32_t c = 0; c < cols; c += 32u) {
        const __m512bh w_bh = to_bh(_mm512_loadu_si512(reinterpret_cast<const __m512i*>(wr + c)));
        for (uint32_t t = 0; t < Cnt; ++t) {
            const __m512bh xh = to_bh(_mm512_loadu_si512(reinterpret_cast<const __m512i*>(x_hi_ptrs[t] + c)));
            const __m512bh xl = to_bh(_mm512_loadu_si512(reinterpret_cast<const __m512i*>(x_lo_ptrs[t] + c)));
            acc_hi[t] = _mm512_dpbf16_ps(acc_hi[t], w_bh, xh);
            acc_lo[t] = _mm512_dpbf16_ps(acc_lo[t], w_bh, xl);
        }
    }

    for (uint32_t t = 0; t < Cnt; ++t) {
        out_y[t] = _mm512_reduce_add_ps(_mm512_add_ps(acc_hi[t], acc_lo[t]));
    }
}

} // namespace

void htq2_soa_multi_dot_q8_avx512(const uint8_t* q2_row,
                                  const uint16_t* sc_row,
                                  const int8_t* const* q_ptrs,
                                  const float* const* sc_ptrs,
                                  const float* const* corr_ptrs,
                                  uint32_t cnt,
                                  size_t nb,
                                  float* out_dots) noexcept {
    switch (cnt) {
        case 1u: htq2_soa_multi_dot_q8_avx512_t<1u>(q2_row, sc_row, q_ptrs, sc_ptrs, corr_ptrs, nb, out_dots); break;
        case 2u: htq2_soa_multi_dot_q8_avx512_t<2u>(q2_row, sc_row, q_ptrs, sc_ptrs, corr_ptrs, nb, out_dots); break;
        case 3u: htq2_soa_multi_dot_q8_avx512_t<3u>(q2_row, sc_row, q_ptrs, sc_ptrs, corr_ptrs, nb, out_dots); break;
        case 4u: htq2_soa_multi_dot_q8_avx512_t<4u>(q2_row, sc_row, q_ptrs, sc_ptrs, corr_ptrs, nb, out_dots); break;
        case 5u: htq2_soa_multi_dot_q8_avx512_t<5u>(q2_row, sc_row, q_ptrs, sc_ptrs, corr_ptrs, nb, out_dots); break;
        case 6u: htq2_soa_multi_dot_q8_avx512_t<6u>(q2_row, sc_row, q_ptrs, sc_ptrs, corr_ptrs, nb, out_dots); break;
        case 7u: htq2_soa_multi_dot_q8_avx512_t<7u>(q2_row, sc_row, q_ptrs, sc_ptrs, corr_ptrs, nb, out_dots); break;
        case 8u: htq2_soa_multi_dot_q8_avx512_t<8u>(q2_row, sc_row, q_ptrs, sc_ptrs, corr_ptrs, nb, out_dots); break;
        default: break;
    }
}

void htq2_soa_dual_multi_dot_q8_avx512(const uint8_t* g_q2,
                                       const uint16_t* g_sc,
                                       const uint8_t* u_q2,
                                       const uint16_t* u_sc,
                                       const int8_t* const* q_ptrs,
                                       const float* const* sc_ptrs,
                                       const float* const* corr_ptrs,
                                       uint32_t cnt,
                                       size_t nb,
                                       float* out_g,
                                       float* out_u) noexcept {
    switch (cnt) {
        case 1u: htq2_soa_dual_multi_dot_q8_avx512_t<1u>(g_q2, g_sc, u_q2, u_sc, q_ptrs, sc_ptrs, corr_ptrs, nb, out_g, out_u); break;
        case 2u: htq2_soa_dual_multi_dot_q8_avx512_t<2u>(g_q2, g_sc, u_q2, u_sc, q_ptrs, sc_ptrs, corr_ptrs, nb, out_g, out_u); break;
        case 3u: htq2_soa_dual_multi_dot_q8_avx512_t<3u>(g_q2, g_sc, u_q2, u_sc, q_ptrs, sc_ptrs, corr_ptrs, nb, out_g, out_u); break;
        case 4u: htq2_soa_dual_multi_dot_q8_avx512_t<4u>(g_q2, g_sc, u_q2, u_sc, q_ptrs, sc_ptrs, corr_ptrs, nb, out_g, out_u); break;
        case 5u: htq2_soa_dual_multi_dot_q8_avx512_t<5u>(g_q2, g_sc, u_q2, u_sc, q_ptrs, sc_ptrs, corr_ptrs, nb, out_g, out_u); break;
        case 6u: htq2_soa_dual_multi_dot_q8_avx512_t<6u>(g_q2, g_sc, u_q2, u_sc, q_ptrs, sc_ptrs, corr_ptrs, nb, out_g, out_u); break;
        case 7u: htq2_soa_dual_multi_dot_q8_avx512_t<7u>(g_q2, g_sc, u_q2, u_sc, q_ptrs, sc_ptrs, corr_ptrs, nb, out_g, out_u); break;
        case 8u: htq2_soa_dual_multi_dot_q8_avx512_t<8u>(g_q2, g_sc, u_q2, u_sc, q_ptrs, sc_ptrs, corr_ptrs, nb, out_g, out_u); break;
        default: break;
    }
}

void htq2_soa_quad_multi_dot_q8_avx512(const uint8_t* g_q2_0,
                                       const uint16_t* g_sc_0,
                                       const uint8_t* u_q2_0,
                                       const uint16_t* u_sc_0,
                                       const uint8_t* g_q2_1,
                                       const uint16_t* g_sc_1,
                                       const uint8_t* u_q2_1,
                                       const uint16_t* u_sc_1,
                                       const int8_t* const* q_ptrs,
                                       const float* const* sc_ptrs,
                                       const float* const* corr_ptrs,
                                       uint32_t cnt,
                                       size_t nb,
                                       float* out_g0,
                                       float* out_u0,
                                       float* out_g1,
                                       float* out_u1) noexcept {
    switch (cnt) {
        case 1u: htq2_soa_quad_multi_dot_q8_avx512_t<1u>(g_q2_0, g_sc_0, u_q2_0, u_sc_0, g_q2_1, g_sc_1, u_q2_1, u_sc_1, q_ptrs, sc_ptrs, corr_ptrs, nb, out_g0, out_u0, out_g1, out_u1); break;
        case 2u: htq2_soa_quad_multi_dot_q8_avx512_t<2u>(g_q2_0, g_sc_0, u_q2_0, u_sc_0, g_q2_1, g_sc_1, u_q2_1, u_sc_1, q_ptrs, sc_ptrs, corr_ptrs, nb, out_g0, out_u0, out_g1, out_u1); break;
        case 3u: htq2_soa_quad_multi_dot_q8_avx512_t<3u>(g_q2_0, g_sc_0, u_q2_0, u_sc_0, g_q2_1, g_sc_1, u_q2_1, u_sc_1, q_ptrs, sc_ptrs, corr_ptrs, nb, out_g0, out_u0, out_g1, out_u1); break;
        case 4u: htq2_soa_quad_multi_dot_q8_avx512_t<4u>(g_q2_0, g_sc_0, u_q2_0, u_sc_0, g_q2_1, g_sc_1, u_q2_1, u_sc_1, q_ptrs, sc_ptrs, corr_ptrs, nb, out_g0, out_u0, out_g1, out_u1); break;
        default:
            htq2_soa_dual_multi_dot_q8_avx512(g_q2_0, g_sc_0, u_q2_0, u_sc_0, q_ptrs, sc_ptrs, corr_ptrs, cnt, nb, out_g0, out_u0);
            htq2_soa_dual_multi_dot_q8_avx512(g_q2_1, g_sc_1, u_q2_1, u_sc_1, q_ptrs, sc_ptrs, corr_ptrs, cnt, nb, out_g1, out_u1);
            break;
    }
}

void htq1_soa_multi_dot_q8_avx512(const uint8_t* q1_row,
                                  const uint16_t* sc_row,
                                  const int8_t* const* q_ptrs,
                                  const float* const* sc_ptrs,
                                  const float* const* corr_ptrs,
                                  uint32_t cnt,
                                  size_t nb,
                                  float* out_dots) noexcept {
    switch (cnt) {
        case 1u: htq1_soa_multi_dot_q8_avx512_t<1u>(q1_row, sc_row, q_ptrs, sc_ptrs, corr_ptrs, nb, out_dots); break;
        case 2u: htq1_soa_multi_dot_q8_avx512_t<2u>(q1_row, sc_row, q_ptrs, sc_ptrs, corr_ptrs, nb, out_dots); break;
        case 3u: htq1_soa_multi_dot_q8_avx512_t<3u>(q1_row, sc_row, q_ptrs, sc_ptrs, corr_ptrs, nb, out_dots); break;
        case 4u: htq1_soa_multi_dot_q8_avx512_t<4u>(q1_row, sc_row, q_ptrs, sc_ptrs, corr_ptrs, nb, out_dots); break;
        case 5u: htq1_soa_multi_dot_q8_avx512_t<5u>(q1_row, sc_row, q_ptrs, sc_ptrs, corr_ptrs, nb, out_dots); break;
        case 6u: htq1_soa_multi_dot_q8_avx512_t<6u>(q1_row, sc_row, q_ptrs, sc_ptrs, corr_ptrs, nb, out_dots); break;
        case 7u: htq1_soa_multi_dot_q8_avx512_t<7u>(q1_row, sc_row, q_ptrs, sc_ptrs, corr_ptrs, nb, out_dots); break;
        case 8u: htq1_soa_multi_dot_q8_avx512_t<8u>(q1_row, sc_row, q_ptrs, sc_ptrs, corr_ptrs, nb, out_dots); break;
        default: break;
    }
}

void htq1_soa_dual_multi_dot_q8_avx512(const uint8_t* g_q1,
                                       const uint16_t* g_sc,
                                       const uint8_t* u_q1,
                                       const uint16_t* u_sc,
                                       const int8_t* const* q_ptrs,
                                       const float* const* sc_ptrs,
                                       const float* const* corr_ptrs,
                                       uint32_t cnt,
                                       size_t nb,
                                       float* out_g,
                                       float* out_u) noexcept {
    switch (cnt) {
        case 1u: htq1_soa_dual_multi_dot_q8_avx512_t<1u>(g_q1, g_sc, u_q1, u_sc, q_ptrs, sc_ptrs, corr_ptrs, nb, out_g, out_u); break;
        case 2u: htq1_soa_dual_multi_dot_q8_avx512_t<2u>(g_q1, g_sc, u_q1, u_sc, q_ptrs, sc_ptrs, corr_ptrs, nb, out_g, out_u); break;
        case 3u: htq1_soa_dual_multi_dot_q8_avx512_t<3u>(g_q1, g_sc, u_q1, u_sc, q_ptrs, sc_ptrs, corr_ptrs, nb, out_g, out_u); break;
        case 4u: htq1_soa_dual_multi_dot_q8_avx512_t<4u>(g_q1, g_sc, u_q1, u_sc, q_ptrs, sc_ptrs, corr_ptrs, nb, out_g, out_u); break;
        case 5u: htq1_soa_dual_multi_dot_q8_avx512_t<5u>(g_q1, g_sc, u_q1, u_sc, q_ptrs, sc_ptrs, corr_ptrs, nb, out_g, out_u); break;
        case 6u: htq1_soa_dual_multi_dot_q8_avx512_t<6u>(g_q1, g_sc, u_q1, u_sc, q_ptrs, sc_ptrs, corr_ptrs, nb, out_g, out_u); break;
        case 7u: htq1_soa_dual_multi_dot_q8_avx512_t<7u>(g_q1, g_sc, u_q1, u_sc, q_ptrs, sc_ptrs, corr_ptrs, nb, out_g, out_u); break;
        case 8u: htq1_soa_dual_multi_dot_q8_avx512_t<8u>(g_q1, g_sc, u_q1, u_sc, q_ptrs, sc_ptrs, corr_ptrs, nb, out_g, out_u); break;
        default: break;
    }
}

void htq1_soa_quad_multi_dot_q8_avx512(const uint8_t* q1_0,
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
                                       float* out3) noexcept {
    switch (cnt) {
        case 1u: htq1_soa_quad_multi_dot_q8_avx512_t<1u>(q1_0, sc_0, q1_1, sc_1, q1_2, sc_2, q1_3, sc_3, q_ptrs, sc_ptrs, corr_ptrs, nb, out0, out1, out2, out3); break;
        case 2u: htq1_soa_quad_multi_dot_q8_avx512_t<2u>(q1_0, sc_0, q1_1, sc_1, q1_2, sc_2, q1_3, sc_3, q_ptrs, sc_ptrs, corr_ptrs, nb, out0, out1, out2, out3); break;
        case 3u: htq1_soa_quad_multi_dot_q8_avx512_t<3u>(q1_0, sc_0, q1_1, sc_1, q1_2, sc_2, q1_3, sc_3, q_ptrs, sc_ptrs, corr_ptrs, nb, out0, out1, out2, out3); break;
        case 4u: htq1_soa_quad_multi_dot_q8_avx512_t<4u>(q1_0, sc_0, q1_1, sc_1, q1_2, sc_2, q1_3, sc_3, q_ptrs, sc_ptrs, corr_ptrs, nb, out0, out1, out2, out3); break;
        default:
            htq1_soa_dual_multi_dot_q8_avx512(q1_0, sc_0, q1_1, sc_1, q_ptrs, sc_ptrs, corr_ptrs, cnt, nb, out0, out1);
            htq1_soa_dual_multi_dot_q8_avx512(q1_2, sc_2, q1_3, sc_3, q_ptrs, sc_ptrs, corr_ptrs, cnt, nb, out2, out3);
            break;
    }
}

void q8_64_multi_dot_avx512(const int8_t* w_q8,
                            const float* w_sc,
                            const int8_t* const* x_q8,
                            const float* const* x_sc,
                            const float* const* x_corr,
                            uint32_t cnt,
                            size_t nb,
                            float* out_dots) noexcept {
    switch (cnt) {
        case 1u: q8_64_multi_dot_avx512_t<1u>(w_q8, w_sc, x_q8, x_sc, x_corr, nb, out_dots); break;
        case 2u: q8_64_multi_dot_avx512_t<2u>(w_q8, w_sc, x_q8, x_sc, x_corr, nb, out_dots); break;
        case 3u: q8_64_multi_dot_avx512_t<3u>(w_q8, w_sc, x_q8, x_sc, x_corr, nb, out_dots); break;
        case 4u: q8_64_multi_dot_avx512_t<4u>(w_q8, w_sc, x_q8, x_sc, x_corr, nb, out_dots); break;
        case 5u: q8_64_multi_dot_avx512_t<5u>(w_q8, w_sc, x_q8, x_sc, x_corr, nb, out_dots); break;
        case 6u: q8_64_multi_dot_avx512_t<6u>(w_q8, w_sc, x_q8, x_sc, x_corr, nb, out_dots); break;
        case 7u: q8_64_multi_dot_avx512_t<7u>(w_q8, w_sc, x_q8, x_sc, x_corr, nb, out_dots); break;
        case 8u: q8_64_multi_dot_avx512_t<8u>(w_q8, w_sc, x_q8, x_sc, x_corr, nb, out_dots); break;
        case 9u: q8_64_multi_dot_avx512_t<9u>(w_q8, w_sc, x_q8, x_sc, x_corr, nb, out_dots); break;
        default: break;
    }
}

void q8_64_multi_dot_2r_avx512(const int8_t* w0,
                               const float* ws0,
                               const int8_t* w1,
                               const float* ws1,
                               const int8_t* const* x_q8,
                               const float* const* x_sc,
                               const float* const* x_corr,
                               uint32_t cnt,
                               size_t nb,
                               float* out0,
                               float* out1) noexcept {
    switch (cnt) {
        case 1u: q8_64_multi_dot_2r_avx512_t<1u>(w0, ws0, w1, ws1, x_q8, x_sc, x_corr, nb, out0, out1); break;
        case 2u: q8_64_multi_dot_2r_avx512_t<2u>(w0, ws0, w1, ws1, x_q8, x_sc, x_corr, nb, out0, out1); break;
        case 3u: q8_64_multi_dot_2r_avx512_t<3u>(w0, ws0, w1, ws1, x_q8, x_sc, x_corr, nb, out0, out1); break;
        case 4u: q8_64_multi_dot_2r_avx512_t<4u>(w0, ws0, w1, ws1, x_q8, x_sc, x_corr, nb, out0, out1); break;
        case 5u: q8_64_multi_dot_2r_avx512_t<5u>(w0, ws0, w1, ws1, x_q8, x_sc, x_corr, nb, out0, out1); break;
        case 6u: q8_64_multi_dot_2r_avx512_t<6u>(w0, ws0, w1, ws1, x_q8, x_sc, x_corr, nb, out0, out1); break;
        case 7u: q8_64_multi_dot_2r_avx512_t<7u>(w0, ws0, w1, ws1, x_q8, x_sc, x_corr, nb, out0, out1); break;
        case 8u: q8_64_multi_dot_2r_avx512_t<8u>(w0, ws0, w1, ws1, x_q8, x_sc, x_corr, nb, out0, out1); break;
        case 9u: q8_64_multi_dot_2r_avx512_t<9u>(w0, ws0, w1, ws1, x_q8, x_sc, x_corr, nb, out0, out1); break;
        default: break;
    }
}

void q8_64_multi_dot_4r_avx512(const int8_t* w0,
                               const float* ws0,
                               const int8_t* w1,
                               const float* ws1,
                               const int8_t* w2,
                               const float* ws2,
                               const int8_t* w3,
                               const float* ws3,
                               const int8_t* const* x_q8,
                               const float* const* x_sc,
                               const float* const* x_corr,
                               uint32_t cnt,
                               size_t nb,
                               float* out0,
                               float* out1,
                               float* out2,
                               float* out3) noexcept {
    switch (cnt) {
        case 1u: q8_64_multi_dot_4r_avx512_t<1u>(w0, ws0, w1, ws1, w2, ws2, w3, ws3, x_q8, x_sc, x_corr, nb, out0, out1, out2, out3); break;
        case 2u: q8_64_multi_dot_4r_avx512_t<2u>(w0, ws0, w1, ws1, w2, ws2, w3, ws3, x_q8, x_sc, x_corr, nb, out0, out1, out2, out3); break;
        case 3u: q8_64_multi_dot_4r_avx512_t<3u>(w0, ws0, w1, ws1, w2, ws2, w3, ws3, x_q8, x_sc, x_corr, nb, out0, out1, out2, out3); break;
        case 4u: q8_64_multi_dot_4r_avx512_t<4u>(w0, ws0, w1, ws1, w2, ws2, w3, ws3, x_q8, x_sc, x_corr, nb, out0, out1, out2, out3); break;
        default:
            q8_64_multi_dot_2r_avx512(w0, ws0, w1, ws1, x_q8, x_sc, x_corr, cnt, nb, out0, out1);
            q8_64_multi_dot_2r_avx512(w2, ws2, w3, ws3, x_q8, x_sc, x_corr, cnt, nb, out2, out3);
            break;
    }
}

void q4_64_multi_dot_avx512(const uint8_t* w_q4,
                            const float* w_sc,
                            const int8_t* const* x_q8,
                            const float* const* x_sc,
                            const float* const* x_corr,
                            uint32_t cnt,
                            size_t nb,
                            float* out_dots) noexcept {
    switch (cnt) {
        case 1u: q4_64_multi_dot_avx512_t<1u>(w_q4, w_sc, x_q8, x_sc, x_corr, nb, out_dots); break;
        case 2u: q4_64_multi_dot_avx512_t<2u>(w_q4, w_sc, x_q8, x_sc, x_corr, nb, out_dots); break;
        case 3u: q4_64_multi_dot_avx512_t<3u>(w_q4, w_sc, x_q8, x_sc, x_corr, nb, out_dots); break;
        case 4u: q4_64_multi_dot_avx512_t<4u>(w_q4, w_sc, x_q8, x_sc, x_corr, nb, out_dots); break;
        case 5u: q4_64_multi_dot_avx512_t<5u>(w_q4, w_sc, x_q8, x_sc, x_corr, nb, out_dots); break;
        case 6u: q4_64_multi_dot_avx512_t<6u>(w_q4, w_sc, x_q8, x_sc, x_corr, nb, out_dots); break;
        case 7u: q4_64_multi_dot_avx512_t<7u>(w_q4, w_sc, x_q8, x_sc, x_corr, nb, out_dots); break;
        case 8u: q4_64_multi_dot_avx512_t<8u>(w_q4, w_sc, x_q8, x_sc, x_corr, nb, out_dots); break;
        case 9u: q4_64_multi_dot_avx512_t<9u>(w_q4, w_sc, x_q8, x_sc, x_corr, nb, out_dots); break;
        default: break;
    }
}

void q4_64_multi_dot_2r_avx512(const uint8_t* w0,
                               const float* ws0,
                               const uint8_t* w1,
                               const float* ws1,
                               const int8_t* const* x_q8,
                               const float* const* x_sc,
                               const float* const* x_corr,
                               uint32_t cnt,
                               size_t nb,
                               float* out0,
                               float* out1) noexcept {
    switch (cnt) {
        case 1u: q4_64_multi_dot_2r_avx512_t<1u>(w0, ws0, w1, ws1, x_q8, x_sc, x_corr, nb, out0, out1); break;
        case 2u: q4_64_multi_dot_2r_avx512_t<2u>(w0, ws0, w1, ws1, x_q8, x_sc, x_corr, nb, out0, out1); break;
        case 3u: q4_64_multi_dot_2r_avx512_t<3u>(w0, ws0, w1, ws1, x_q8, x_sc, x_corr, nb, out0, out1); break;
        case 4u: q4_64_multi_dot_2r_avx512_t<4u>(w0, ws0, w1, ws1, x_q8, x_sc, x_corr, nb, out0, out1); break;
        case 5u: q4_64_multi_dot_2r_avx512_t<5u>(w0, ws0, w1, ws1, x_q8, x_sc, x_corr, nb, out0, out1); break;
        case 6u: q4_64_multi_dot_2r_avx512_t<6u>(w0, ws0, w1, ws1, x_q8, x_sc, x_corr, nb, out0, out1); break;
        case 7u: q4_64_multi_dot_2r_avx512_t<7u>(w0, ws0, w1, ws1, x_q8, x_sc, x_corr, nb, out0, out1); break;
        case 8u: q4_64_multi_dot_2r_avx512_t<8u>(w0, ws0, w1, ws1, x_q8, x_sc, x_corr, nb, out0, out1); break;
        case 9u: q4_64_multi_dot_2r_avx512_t<9u>(w0, ws0, w1, ws1, x_q8, x_sc, x_corr, nb, out0, out1); break;
        default: break;
    }
}

void q4_64_multi_dot_4r_avx512(const uint8_t* w0,
                               const float* ws0,
                               const uint8_t* w1,
                               const float* ws1,
                               const uint8_t* w2,
                               const float* ws2,
                               const uint8_t* w3,
                               const float* ws3,
                               const int8_t* const* x_q8,
                               const float* const* x_sc,
                               const float* const* x_corr,
                               uint32_t cnt,
                               size_t nb,
                               float* out0,
                               float* out1,
                               float* out2,
                               float* out3) noexcept {
    switch (cnt) {
        case 1u: q4_64_multi_dot_4r_avx512_t<1u>(w0, ws0, w1, ws1, w2, ws2, w3, ws3, x_q8, x_sc, x_corr, nb, out0, out1, out2, out3); break;
        case 2u: q4_64_multi_dot_4r_avx512_t<2u>(w0, ws0, w1, ws1, w2, ws2, w3, ws3, x_q8, x_sc, x_corr, nb, out0, out1, out2, out3); break;
        case 3u: q4_64_multi_dot_4r_avx512_t<3u>(w0, ws0, w1, ws1, w2, ws2, w3, ws3, x_q8, x_sc, x_corr, nb, out0, out1, out2, out3); break;
        case 4u: q4_64_multi_dot_4r_avx512_t<4u>(w0, ws0, w1, ws1, w2, ws2, w3, ws3, x_q8, x_sc, x_corr, nb, out0, out1, out2, out3); break;
        default:
            q4_64_multi_dot_2r_avx512(w0, ws0, w1, ws1, x_q8, x_sc, x_corr, cnt, nb, out0, out1);
            q4_64_multi_dot_2r_avx512(w2, ws2, w3, ws3, x_q8, x_sc, x_corr, cnt, nb, out2, out3);
            break;
    }
}

void dot8_f32_avx512(const float* q8,
                     uint32_t q_stride,
                     const float* k,
                     uint32_t n,
                     float out_dots[8]) noexcept {
    const float* qp0 = q8 + 0u * q_stride;
    const float* qp1 = q8 + 1u * q_stride;
    const float* qp2 = q8 + 2u * q_stride;
    const float* qp3 = q8 + 3u * q_stride;
    const float* qp4 = q8 + 4u * q_stride;
    const float* qp5 = q8 + 5u * q_stride;
    const float* qp6 = q8 + 6u * q_stride;
    const float* qp7 = q8 + 7u * q_stride;
    __m512 acc0 = _mm512_setzero_ps();
    __m512 acc1 = _mm512_setzero_ps();
    __m512 acc2 = _mm512_setzero_ps();
    __m512 acc3 = _mm512_setzero_ps();
    __m512 acc4 = _mm512_setzero_ps();
    __m512 acc5 = _mm512_setzero_ps();
    __m512 acc6 = _mm512_setzero_ps();
    __m512 acc7 = _mm512_setzero_ps();
    uint32_t d = 0u;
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
    float s0 = _mm512_reduce_add_ps(acc0);
    float s1 = _mm512_reduce_add_ps(acc1);
    float s2 = _mm512_reduce_add_ps(acc2);
    float s3 = _mm512_reduce_add_ps(acc3);
    float s4 = _mm512_reduce_add_ps(acc4);
    float s5 = _mm512_reduce_add_ps(acc5);
    float s6 = _mm512_reduce_add_ps(acc6);
    float s7 = _mm512_reduce_add_ps(acc7);
    for (; d < n; ++d) {
        const float kv = k[d];
        s0 += qp0[d] * kv; s1 += qp1[d] * kv; s2 += qp2[d] * kv; s3 += qp3[d] * kv;
        s4 += qp4[d] * kv; s5 += qp5[d] * kv; s6 += qp6[d] * kv; s7 += qp7[d] * kv;
    }
    out_dots[0] = s0; out_dots[1] = s1; out_dots[2] = s2; out_dots[3] = s3;
    out_dots[4] = s4; out_dots[5] = s5; out_dots[6] = s6; out_dots[7] = s7;
}

void axpy8_mask_f32_avx512(float* o8,
                           uint32_t o_stride,
                           const float* v,
                           const float alphas[8],
                           uint8_t mask,
                           uint32_t n) noexcept {
    if (mask == 0u) return;
    float* op0 = o8 + 0u * o_stride;
    float* op1 = o8 + 1u * o_stride;
    float* op2 = o8 + 2u * o_stride;
    float* op3 = o8 + 3u * o_stride;
    float* op4 = o8 + 4u * o_stride;
    float* op5 = o8 + 5u * o_stride;
    float* op6 = o8 + 6u * o_stride;
    float* op7 = o8 + 7u * o_stride;
    const __m512 va0 = _mm512_set1_ps(alphas[0]);
    const __m512 va1 = _mm512_set1_ps(alphas[1]);
    const __m512 va2 = _mm512_set1_ps(alphas[2]);
    const __m512 va3 = _mm512_set1_ps(alphas[3]);
    const __m512 va4 = _mm512_set1_ps(alphas[4]);
    const __m512 va5 = _mm512_set1_ps(alphas[5]);
    const __m512 va6 = _mm512_set1_ps(alphas[6]);
    const __m512 va7 = _mm512_set1_ps(alphas[7]);
    uint32_t d = 0u;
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

void quantize_bitplane_q8_64_avx512(const float* src,
                                    size_t nb,
                                    int8_t* out_q_bp,
                                    float* out_scale_eff,
                                    float* out_corr) noexcept {
    constexpr float kHtq2ScalePer18_60 = 0.025171834f;
    const __m512 v_abs_mask = _mm512_castsi512_ps(_mm512_set1_epi32(0x7FFFFFFF));
    const __m512i v_lo = _mm512_set1_epi32(-127);
    const __m512i v_hi = _mm512_set1_epi32(127);

    for (size_t b = 0; b < nb; ++b) {
        const float* sb = src + b * 64u;
        const __m512 f0 = _mm512_loadu_ps(sb + 0u);
        const __m512 f1 = _mm512_loadu_ps(sb + 16u);
        const __m512 f2 = _mm512_loadu_ps(sb + 32u);
        const __m512 f3 = _mm512_loadu_ps(sb + 48u);

        const __m512 m01 = _mm512_max_ps(_mm512_and_ps(f0, v_abs_mask), _mm512_and_ps(f1, v_abs_mask));
        const __m512 m23 = _mm512_max_ps(_mm512_and_ps(f2, v_abs_mask), _mm512_and_ps(f3, v_abs_mask));
        const float max_abs = _mm512_reduce_max_ps(_mm512_max_ps(m01, m23));
        if (max_abs <= 1e-30f) {
            std::memset(out_q_bp + b * 64u, 0, 64u);
            out_scale_eff[b] = 0.0f;
            if (out_corr) out_corr[b] = 0.0f;
            continue;
        }
        const float s_x = max_abs / 127.0f;
        const float inv = 127.0f / max_abs;
        const __m512 v_inv = _mm512_set1_ps(inv);
        out_scale_eff[b] = s_x * kHtq2ScalePer18_60;

        alignas(64) int8_t tmp[64];
        __m512i sum32 = _mm512_setzero_si512();
        auto q16 = [&](__m512 fv, int dst_off) {
            __m512i q = _mm512_cvtps_epi32(_mm512_mul_ps(fv, v_inv));
            q = _mm512_min_epi32(_mm512_max_epi32(q, v_lo), v_hi);
            sum32 = _mm512_add_epi32(sum32, q);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(tmp + dst_off), _mm512_cvtepi32_epi8(q));
        };
        q16(f0, 0);
        q16(f1, 16);
        q16(f2, 32);
        q16(f3, 48);

        int8_t* dst = out_q_bp + b * 64u;
        for (int g = 0; g < 16; ++g) {
            dst[0 + g] = tmp[4 * g + 0];
            dst[16 + g] = tmp[4 * g + 1];
            dst[32 + g] = tmp[4 * g + 2];
            dst[48 + g] = tmp[4 * g + 3];
        }
        if (out_corr) {
            out_corr[b] = 60.0f * out_scale_eff[b] * static_cast<float>(_mm512_reduce_add_epi32(sum32));
        }
    }
}

void quantize_q8_64_avx512(const float* src,
                           size_t nb,
                           int8_t* out_q8,
                           float* out_scales,
                           float* out_corr) noexcept {
    const __m512 v_abs_mask = _mm512_castsi512_ps(_mm512_set1_epi32(0x7FFFFFFF));
    const __m512i v_lo = _mm512_set1_epi32(-127);
    const __m512i v_hi = _mm512_set1_epi32(127);

    for (size_t b = 0; b < nb; ++b) {
        const float* sb = src + b * 64u;
        const __m512 f0 = _mm512_loadu_ps(sb + 0u);
        const __m512 f1 = _mm512_loadu_ps(sb + 16u);
        const __m512 f2 = _mm512_loadu_ps(sb + 32u);
        const __m512 f3 = _mm512_loadu_ps(sb + 48u);

        const __m512 m01 = _mm512_max_ps(_mm512_and_ps(f0, v_abs_mask), _mm512_and_ps(f1, v_abs_mask));
        const __m512 m23 = _mm512_max_ps(_mm512_and_ps(f2, v_abs_mask), _mm512_and_ps(f3, v_abs_mask));
        const float max_abs = _mm512_reduce_max_ps(_mm512_max_ps(m01, m23));
        if (max_abs <= 1e-30f) {
            std::memset(out_q8 + b * 64u, 0, 64u);
            out_scales[b] = 0.0f;
            if (out_corr) out_corr[b] = 0.0f;
            continue;
        }
        out_scales[b] = max_abs / 127.0f;
        const __m512 v_inv = _mm512_set1_ps(127.0f / max_abs);
        int8_t* dst = out_q8 + b * 64u;
        __m512i sum32 = _mm512_setzero_si512();

        auto q16 = [&](__m512 fv, int dst_off) {
            __m512i q = _mm512_cvtps_epi32(_mm512_mul_ps(fv, v_inv));
            q = _mm512_min_epi32(_mm512_max_epi32(q, v_lo), v_hi);
            sum32 = _mm512_add_epi32(sum32, q);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + dst_off), _mm512_cvtepi32_epi8(q));
        };
        q16(f0, 0);
        q16(f1, 16);
        q16(f2, 32);
        q16(f3, 48);
        if (out_corr) {
            out_corr[b] = 128.0f * out_scales[b] * static_cast<float>(_mm512_reduce_add_epi32(sum32));
        }
    }
}

void fp8_matvec_row_avx512_bf16(const uint8_t* wr,
                                const uint8_t* sr,
                                uint32_t nb,
                                const uint16_t* const* x_hi_ptrs,
                                const uint16_t* const* x_lo_ptrs,
                                uint32_t cnt,
                                float* out_y) noexcept {
    (void)x_lo_ptrs;
    switch (cnt) {
        case 1u: fp8_matvec_row_avx512_bf16_t<1u>(wr, sr, nb, x_hi_ptrs, out_y); break;
        case 2u: fp8_matvec_row_avx512_bf16_t<2u>(wr, sr, nb, x_hi_ptrs, out_y); break;
        case 3u: fp8_matvec_row_avx512_bf16_t<3u>(wr, sr, nb, x_hi_ptrs, out_y); break;
        case 4u: fp8_matvec_row_avx512_bf16_t<4u>(wr, sr, nb, x_hi_ptrs, out_y); break;
        case 5u: fp8_matvec_row_avx512_bf16_t<5u>(wr, sr, nb, x_hi_ptrs, out_y); break;
        default: break;
    }
}

void bf16_matvec_row_avx512_bf16(const uint16_t* wr,
                                 uint32_t cols,
                                 const uint16_t* const* x_hi_ptrs,
                                 const uint16_t* const* x_lo_ptrs,
                                 uint32_t cnt,
                                 float* out_y) noexcept {
    switch (cnt) {
        case 1u: bf16_matvec_row_avx512_bf16_t<1u>(wr, cols, x_hi_ptrs, x_lo_ptrs, out_y); break;
        case 2u: bf16_matvec_row_avx512_bf16_t<2u>(wr, cols, x_hi_ptrs, x_lo_ptrs, out_y); break;
        case 3u: bf16_matvec_row_avx512_bf16_t<3u>(wr, cols, x_hi_ptrs, x_lo_ptrs, out_y); break;
        case 4u: bf16_matvec_row_avx512_bf16_t<4u>(wr, cols, x_hi_ptrs, x_lo_ptrs, out_y); break;
        case 5u: bf16_matvec_row_avx512_bf16_t<5u>(wr, cols, x_hi_ptrs, x_lo_ptrs, out_y); break;
        default: break;
    }
}

#else

void htq2_soa_multi_dot_q8_avx512(const uint8_t*, const uint16_t*, const int8_t* const*, const float* const*, const float* const*, uint32_t, size_t, float*) noexcept {}
void htq2_soa_dual_multi_dot_q8_avx512(const uint8_t*, const uint16_t*, const uint8_t*, const uint16_t*, const int8_t* const*, const float* const*, const float* const*, uint32_t, size_t, float*, float*) noexcept {}
void htq2_soa_quad_multi_dot_q8_avx512(const uint8_t*, const uint16_t*, const uint8_t*, const uint16_t*, const uint8_t*, const uint16_t*, const uint8_t*, const uint16_t*, const int8_t* const*, const float* const*, const float* const*, uint32_t, size_t, float*, float*, float*, float*) noexcept {}
void htq1_soa_multi_dot_q8_avx512(const uint8_t*, const uint16_t*, const int8_t* const*, const float* const*, const float* const*, uint32_t, size_t, float*) noexcept {}
void htq1_soa_dual_multi_dot_q8_avx512(const uint8_t*, const uint16_t*, const uint8_t*, const uint16_t*, const int8_t* const*, const float* const*, const float* const*, uint32_t, size_t, float*, float*) noexcept {}
void htq1_soa_quad_multi_dot_q8_avx512(const uint8_t*, const uint16_t*, const uint8_t*, const uint16_t*, const uint8_t*, const uint16_t*, const uint8_t*, const uint16_t*, const int8_t* const*, const float* const*, const float* const*, uint32_t, size_t, float*, float*, float*, float*) noexcept {}
void q8_64_multi_dot_avx512(const int8_t*, const float*, const int8_t* const*, const float* const*, const float* const*, uint32_t, size_t, float*) noexcept {}
void q8_64_multi_dot_2r_avx512(const int8_t*, const float*, const int8_t*, const float*, const int8_t* const*, const float* const*, const float* const*, uint32_t, size_t, float*, float*) noexcept {}
void q8_64_multi_dot_4r_avx512(const int8_t*, const float*, const int8_t*, const float*, const int8_t*, const float*, const int8_t*, const float*, const int8_t* const*, const float* const*, const float* const*, uint32_t, size_t, float*, float*, float*, float*) noexcept {}
void q4_64_multi_dot_avx512(const uint8_t*, const float*, const int8_t* const*, const float* const*, const float* const*, uint32_t, size_t, float*) noexcept {}
void q4_64_multi_dot_2r_avx512(const uint8_t*, const float*, const uint8_t*, const float*, const int8_t* const*, const float* const*, const float* const*, uint32_t, size_t, float*, float*) noexcept {}
void q4_64_multi_dot_4r_avx512(const uint8_t*, const float*, const uint8_t*, const float*, const uint8_t*, const float*, const uint8_t*, const float*, const int8_t* const*, const float* const*, const float* const*, uint32_t, size_t, float*, float*, float*, float*) noexcept {}
void dot8_f32_avx512(const float*, uint32_t, const float*, uint32_t, float[8]) noexcept {}
void axpy8_mask_f32_avx512(float*, uint32_t, const float*, const float[8], uint8_t, uint32_t) noexcept {}
void quantize_bitplane_q8_64_avx512(const float*, size_t, int8_t*, float*, float*) noexcept {}
void quantize_q8_64_avx512(const float*, size_t, int8_t*, float*, float*) noexcept {}
void fp8_matvec_row_avx512_bf16(const uint8_t*, const uint8_t*, uint32_t, const uint16_t* const*, const uint16_t* const*, uint32_t, float*) noexcept {}
void bf16_matvec_row_avx512_bf16(const uint16_t*, uint32_t, const uint16_t* const*, const uint16_t* const*, uint32_t, float*) noexcept {}

#endif

} // namespace strix::ds41::detail
