#include "strix/dense_gqa_model.h"
#include "strix/avx512_kernels.h"
#include "strix/suffix_decoder.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <limits>
#include <numeric>
#include <thread>

#ifndef STRIX_DEFAULT_SHADER_DIR
#define STRIX_DEFAULT_SHADER_DIR "build/shaders"
#endif

namespace strix {

namespace {

constexpr double kPi = 3.14159265358979323846;

inline float fp16_to_fp32(uint16_t h) noexcept {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp  = static_cast<uint32_t>((h >> 10) & 0x1Fu);
    const uint32_t mant = static_cast<uint32_t>(h & 0x03FFu);
    uint32_t bits = 0;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            const float f = static_cast<float>(mant) * (1.0f / 16777216.0f);
            return sign ? -f : f;
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

inline uint16_t fp32_to_fp16(float f) noexcept {
    uint32_t x = 0;
    std::memcpy(&x, &f, sizeof(x));
    const uint32_t sign = (x >> 16) & 0x8000u;
    const int32_t  exp  = static_cast<int32_t>((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t       mant = x & 0x007FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return static_cast<uint16_t>(sign);
        mant = (mant | 0x00800000u) >> (1 - exp);
        return static_cast<uint16_t>(sign | ((mant + 0x00001000u) >> 13));
    }
    if (exp >= 31) {
        if (exp == 128 + 15 && mant != 0) return static_cast<uint16_t>(sign | 0x7E00u);
        return static_cast<uint16_t>(sign | 0x7C00u);
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | ((mant + 0x00001000u) >> 13));
}

inline float bf16_to_fp32(uint16_t b) noexcept {
    const uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

inline uint16_t fp32_to_bf16(float f) noexcept {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    u += 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

static constexpr int8_t kValuesIQ4NL[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10,
       1,   13,  25,  38,  53,  69,  89, 113
};

inline void get_scale_min_k4(int j, const uint8_t* q, uint8_t& d, uint8_t& m) noexcept {
    if (j < 4) {
        d = q[j] & 63u;
        m = q[j + 4] & 63u;
    } else {
        d = static_cast<uint8_t>((q[j + 4] & 0x0Fu) | ((q[j - 4] >> 6) << 4));
        m = static_cast<uint8_t>((q[j + 4] >> 4)    | ((q[j] >> 6) << 4));
    }
}

void dequant_row_f32(GgmlType type, const uint8_t* src, int32_t dim, float* dst) noexcept {
    if (!src || !dst || dim <= 0) return;
    switch (type) {
        case GgmlType::F32:
            std::memcpy(dst, src, static_cast<size_t>(dim) * sizeof(float));
            return;
        case GgmlType::F16: {
            const auto* s = reinterpret_cast<const uint16_t*>(src);
            for (int32_t i = 0; i < dim; ++i) dst[i] = fp16_to_fp32(s[i]);
            return;
        }
        case GgmlType::BF16: {
            const auto* s = reinterpret_cast<const uint16_t*>(src);
            for (int32_t i = 0; i < dim; ++i) dst[i] = bf16_to_fp32(s[i]);
            return;
        }
        case GgmlType::Q8_0: {
            const int32_t nb = dim / 32;
            for (int32_t b = 0; b < nb; ++b) {
                const uint8_t* blk = src + static_cast<size_t>(b) * 34;
                uint16_t dh = 0;
                std::memcpy(&dh, blk, 2);
                const float d = fp16_to_fp32(dh);
                const auto* qs = reinterpret_cast<const int8_t*>(blk + 2);
                float* out = dst + static_cast<size_t>(b) * 32;
                for (int i = 0; i < 32; ++i) out[i] = static_cast<float>(qs[i]) * d;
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
        case GgmlType::Q5_0: {
            const int32_t nb = dim / 32;
            for (int32_t b = 0; b < nb; ++b) {
                const uint8_t* blk = src + static_cast<size_t>(b) * 22;
                uint16_t dh = 0;
                uint32_t qh = 0;
                std::memcpy(&dh, blk, 2);
                std::memcpy(&qh, blk + 2, 4);
                const float d = fp16_to_fp32(dh);
                const uint8_t* qs = blk + 6;
                float* out = dst + static_cast<size_t>(b) * 32;
                for (int l = 0; l < 16; ++l) {
                    const int q0 = static_cast<int>((qs[l] & 0x0Fu) | (((qh >> l) & 1u) << 4)) - 16;
                    const int q1 = static_cast<int>((qs[l] >> 4)    | (((qh >> (l + 16)) & 1u) << 4)) - 16;
                    out[l +  0] = static_cast<float>(q0) * d;
                    out[l + 16] = static_cast<float>(q1) * d;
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
        case GgmlType::IQ4_XS: {
            const int32_t nb = dim / 256;
            for (int32_t b = 0; b < nb; ++b) {
                const uint8_t* blk = src + static_cast<size_t>(b) * 136;
                uint16_t dh = 0, sh = 0;
                std::memcpy(&dh, blk, 2);
                std::memcpy(&sh, blk + 2, 2);
                const float d = fp16_to_fp32(dh);
                const uint8_t* sl = blk + 4;
                const uint8_t* qs = blk + 8;
                float* out = dst + static_cast<size_t>(b) * 256;
                for (int ib = 0; ib < 8; ++ib) {
                    const int ls = static_cast<int>(((sl[ib / 2] >> (4 * (ib % 2))) & 0x0Fu) |
                                                    (((sh >> (2 * ib)) & 3u) << 4)) - 32;
                    const float dl = d * static_cast<float>(ls);
                    const uint8_t* q = qs + ib * 16;
                    for (int l = 0; l < 16; ++l) {
                        out[ib * 32 + l +  0] = dl * static_cast<float>(kValuesIQ4NL[q[l] & 0x0Fu]);
                        out[ib * 32 + l + 16] = dl * static_cast<float>(kValuesIQ4NL[q[l] >> 4]);
                    }
                }
            }
            return;
        }
        case GgmlType::Q2_K: {
            const int32_t nb = dim / 256;
            for (int32_t b = 0; b < nb; ++b) {
                const uint8_t* blk = src + static_cast<size_t>(b) * 84;
                const uint8_t* scales = blk;
                const uint8_t* qs = blk + 16;
                uint16_t dh = 0, dmh = 0;
                std::memcpy(&dh, blk + 80, 2);
                std::memcpy(&dmh, blk + 82, 2);
                const float d    = fp16_to_fp32(dh);
                const float dmin = fp16_to_fp32(dmh);
                float* y = dst + static_cast<size_t>(b) * 256;
                int is = 0;
                for (int n = 0; n < 256; n += 128) {
                    const uint8_t* q = qs + (n / 4);
                    int shift = 0;
                    for (int j = 0; j < 4; ++j) {
                        uint8_t sc = scales[is++];
                        float dl = d * static_cast<float>(sc & 0x0Fu);
                        float ml = dmin * static_cast<float>(sc >> 4);
                        for (int l = 0; l < 16; ++l) *y++ = dl * static_cast<float>((q[l] >> shift) & 3u) - ml;
                        sc = scales[is++];
                        dl = d * static_cast<float>(sc & 0x0Fu);
                        ml = dmin * static_cast<float>(sc >> 4);
                        for (int l = 0; l < 16; ++l) *y++ = dl * static_cast<float>((q[l + 16] >> shift) & 3u) - ml;
                        shift += 2;
                    }
                }
            }
            return;
        }
        case GgmlType::Q3_K: {
            const int32_t nb = dim / 256;
            for (int32_t b = 0; b < nb; ++b) {
                const uint8_t* blk = src + static_cast<size_t>(b) * 110;
                const uint8_t* hm = blk;
                const uint8_t* qs = blk + 32;
                uint32_t aux[4] = {};
                std::memcpy(aux, blk + 96, 12);
                const uint32_t kmask1 = 0x03030303u;
                const uint32_t kmask2 = 0x0F0F0F0Fu;
                const uint32_t tmp = aux[2];
                aux[2] = ((aux[0] >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4);
                aux[3] = ((aux[1] >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4);
                aux[0] = (aux[0] & kmask2) | (((tmp >> 0) & kmask1) << 4);
                aux[1] = (aux[1] & kmask2) | (((tmp >> 2) & kmask1) << 4);
                const auto* scales = reinterpret_cast<const int8_t*>(aux);
                uint16_t dh = 0;
                std::memcpy(&dh, blk + 108, 2);
                const float d_all = fp16_to_fp32(dh);
                float* y = dst + static_cast<size_t>(b) * 256;
                int is = 0;
                uint8_t m = 1u;
                for (int n = 0; n < 256; n += 128) {
                    const uint8_t* q = qs + (n / 4);
                    int shift = 0;
                    for (int j = 0; j < 4; ++j) {
                        float dl = d_all * static_cast<float>(scales[is++] - 32);
                        for (int l = 0; l < 16; ++l) {
                            const int qv = static_cast<int>((q[l] >> shift) & 3u) - ((hm[l] & m) ? 0 : 4);
                            *y++ = dl * static_cast<float>(qv);
                        }
                        dl = d_all * static_cast<float>(scales[is++] - 32);
                        for (int l = 0; l < 16; ++l) {
                            const int qv = static_cast<int>((q[l + 16] >> shift) & 3u) - ((hm[l + 16] & m) ? 0 : 4);
                            *y++ = dl * static_cast<float>(qv);
                        }
                        shift += 2;
                        m <<= 1;
                    }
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
                const auto*    sc = reinterpret_cast<const int8_t*>(blk + 192);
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

void quantize_row_q8_0(const float* src, int32_t dim, uint8_t* dst) noexcept {
    const int32_t nb = dim / 32;
    for (int32_t b = 0; b < nb; ++b) {
        const float* x = src + static_cast<size_t>(b) * 32;
        float amax = 0.0f;
        for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(x[i]));
        const float d = amax / 127.0f;
        const float id = (d > 0.0f) ? (1.0f / d) : 0.0f;
        uint8_t* blk = dst + static_cast<size_t>(b) * 34;
        const uint16_t dh = fp32_to_fp16(d);
        std::memcpy(blk, &dh, 2);
        auto* qs = reinterpret_cast<int8_t*>(blk + 2);
        for (int i = 0; i < 32; ++i) {
            const int q = std::clamp<int>(static_cast<int>(std::lrintf(x[i] * id)), -127, 127);
            qs[i] = static_cast<int8_t>(q);
        }
    }
}

void cpu_rmsnorm(const float* x, const float* w, float* out, int32_t dim, float eps, bool accumulate = false) noexcept {
    double ss = 0.0;
    for (int32_t i = 0; i < dim; ++i) ss += static_cast<double>(x[i]) * static_cast<double>(x[i]);
    const float inv_rms = static_cast<float>(1.0 / std::sqrt(ss / static_cast<double>(dim) + static_cast<double>(eps)));
    if (w) {
        if (accumulate) {
            for (int32_t i = 0; i < dim; ++i) out[i] += x[i] * inv_rms * w[i];
        } else {
            for (int32_t i = 0; i < dim; ++i) out[i] = x[i] * inv_rms * w[i];
        }
    } else {
        if (accumulate) {
            for (int32_t i = 0; i < dim; ++i) out[i] += x[i] * inv_rms;
        } else {
            for (int32_t i = 0; i < dim; ++i) out[i] = x[i] * inv_rms;
        }
    }
}

void cpu_matvec(const DenseGqaTensorView& w,
                const float* x,
                float* y,
                int32_t batch,
                int32_t num_threads) {
    const int32_t K = static_cast<int32_t>(w.in_dim());
    const int32_t N = static_cast<int32_t>(w.out_dim());
    const size_t  row_bytes = ggml_row_bytes(w.type, static_cast<uint64_t>(K));
    const int32_t n_threads = (num_threads > 0)
        ? std::min<int32_t>(num_threads, N)
        : std::min<int32_t>(std::max<int32_t>(1, static_cast<int32_t>(std::thread::hardware_concurrency())), N);

    auto run_range = [&](int32_t r0, int32_t r1) {
        std::vector<float> row_f32;
        if (w.type != GgmlType::F32) row_f32.resize(static_cast<size_t>(K));
        for (int32_t r = r0; r < r1; ++r) {
            const float* wrow = nullptr;
            if (w.type == GgmlType::F32) {
                wrow = reinterpret_cast<const float*>(w.host_ptr + static_cast<size_t>(r) * row_bytes);
            } else {
                dequant_row_f32(w.type, w.host_ptr + static_cast<size_t>(r) * row_bytes, K, row_f32.data());
                wrow = row_f32.data();
            }
            for (int32_t b = 0; b < batch; ++b) {
                const float* xb = x + static_cast<size_t>(b) * static_cast<size_t>(K);
                double acc = 0.0;
                for (int32_t k = 0; k < K; ++k) {
                    acc += static_cast<double>(wrow[k]) * static_cast<double>(xb[k]);
                }
                y[static_cast<size_t>(b) * static_cast<size_t>(N) + static_cast<size_t>(r)] = static_cast<float>(acc);
            }
        }
    };

    if (n_threads <= 1 || static_cast<int64_t>(N) * K * batch < 131072LL) {
        run_range(0, N);
        return;
    }

    std::vector<std::thread> pool;
    pool.reserve(static_cast<size_t>(n_threads));
    const int32_t chunk = (N + n_threads - 1) / n_threads;
    for (int32_t t = 0; t < n_threads; ++t) {
        const int32_t r0 = t * chunk;
        const int32_t r1 = std::min<int32_t>(N, r0 + chunk);
        if (r0 >= r1) break;
        pool.emplace_back(run_range, r0, r1);
    }
    for (auto& th : pool) th.join();
}

void cpu_apply_rope_and_temp(float* qk,
                             int32_t batch,
                             int32_t n_heads,
                             int32_t head_dim,
                             int32_t rope_dim,
                             DenseGqaRopeType rope_type,
                             bool has_rope,
                             const float* inv_freq,
                             float mscale,
                             const int32_t* positions,
                             float attn_temp_scale,
                             int32_t attn_temp_floor_scale) noexcept {
    const int32_t half_rd = rope_dim / 2;
    const bool is_neox = (rope_type == DenseGqaRopeType::Neox);
    for (int32_t b = 0; b < batch; ++b) {
        const int32_t pos = positions[b];
        const float q_scale = dense_gqa_attn_temp_scale(pos, attn_temp_scale, attn_temp_floor_scale);
        for (int32_t h = 0; h < n_heads; ++h) {
            float* vec = qk + (static_cast<size_t>(b) * n_heads + h) * head_dim;
            if (has_rope && inv_freq && half_rd > 0) {
                const float ms = mscale * q_scale;
                for (int32_t i = 0; i < half_rd; ++i) {
                    const float theta = static_cast<float>(pos) * inv_freq[i];
                    const float ct = std::cos(theta) * ms;
                    const float st = std::sin(theta) * ms;
                    const int32_t i0 = is_neox ? i : (2 * i);
                    const int32_t i1 = is_neox ? (i + half_rd) : (2 * i + 1);
                    const float x0 = vec[i0];
                    const float x1 = vec[i1];
                    vec[i0] = x0 * ct - x1 * st;
                    vec[i1] = x0 * st + x1 * ct;
                }
                if (q_scale != 1.0f && rope_dim < head_dim) {
                    for (int32_t d = rope_dim; d < head_dim; ++d) vec[d] *= q_scale;
                }
            } else if (q_scale != 1.0f) {
                for (int32_t d = 0; d < head_dim; ++d) vec[d] *= q_scale;
            }
        }
    }
}

bool load_vector_f32(const GgufArchive& archive, const std::string& name, std::vector<float>& out, bool required, std::string* err) {
    const GgufTensorInfo* ti = archive.find_tensor(name);
    if (!ti || !ti->host_ptr) {
        if (required && err) *err = "Missing required tensor: " + name;
        return !required;
    }
    const int64_t n_elems = static_cast<int64_t>(ti->ne[0]) * static_cast<int64_t>(ti->ne[1]);
    if (n_elems <= 0) {
        if (required && err) *err = "Empty tensor: " + name;
        return !required;
    }
    out.resize(static_cast<size_t>(n_elems));
    dequant_row_f32(ti->type, ti->host_ptr, static_cast<int32_t>(n_elems), out.data());
    return true;
}

bool load_matrix_view(const GgufArchive& archive, const std::string& name, DenseGqaTensorView& out, bool required, std::string* err) {
    const GgufTensorInfo* ti = archive.find_tensor(name);
    if (!ti || !ti->host_ptr) {
        if (required && err) *err = "Missing required matrix tensor: " + name;
        return !required;
    }
    out.host_ptr  = ti->host_ptr;
    out.type      = ti->type;
    out.byte_size = ti->byte_size;
    for (int i = 0; i < 4; ++i) out.ne[i] = ti->ne[i];
    out.bda         = 0;
    out.vk_type     = ti->type;
    out.has_vk_type = false;
    return true;
}

bool vk_linear_supports_native(GgmlType t, uint32_t in_dim) noexcept {
    switch (t) {
        case GgmlType::Q4_K:
        case GgmlType::Q5_K:
        case GgmlType::Q6_K:
        case GgmlType::Q3_K:
        case GgmlType::Q2_K:
            return (in_dim % 256u) == 0u;
        case GgmlType::Q8_0:
            return (in_dim % 32u) == 0u;
        case GgmlType::BF16:
        case GgmlType::F32:
            return true;
        default:
            return false;
    }
}

std::string resolve_shader_dir(const std::string& requested) {
    if (!requested.empty() && std::filesystem::exists(requested)) {
        return requested;
    }
    if (const char* env_dir = std::getenv("STRIX_SHADER_DIR")) {
        if (env_dir[0] != '\0' && std::filesystem::exists(env_dir)) return std::string(env_dir);
    }
    const char* candidates[] = {
        STRIX_DEFAULT_SHADER_DIR,
        "build/shaders",
        "shaders",
        "../shaders",
        "../../shaders",
    };
    for (const char* c : candidates) {
        if (c && std::filesystem::exists(std::filesystem::path(c) / "dense_gqa_ops.spv")) {
            return std::string(c);
        }
    }
    return requested.empty() ? std::string(STRIX_DEFAULT_SHADER_DIR) : requested;
}

#pragma pack(push, 1)
struct PcDenseGqaOps {
    uint64_t a_addr;
    uint64_t b_addr;
    uint64_t c_addr;
    uint64_t d_addr;
    uint64_t e_addr;
    uint64_t f_addr;
    uint32_t mode;
    uint32_t p0;
    uint32_t p1;
    uint32_t p2;
    uint32_t p3;
    uint32_t flags;
    float    f0;
    float    f1;
    float    f2;
    uint32_t _pad;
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
    uint64_t k_mean_addr;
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
struct PcArgmax {
    uint64_t logits_addr;
    uint64_t out_ids_addr;
    uint64_t out_vals_addr;
    uint32_t n_cols;
    uint32_t batch;
};
#pragma pack(pop)

static_assert(sizeof(PcDenseGqaOps)      == 88,  "PcDenseGqaOps must match dense_gqa_ops.comp");
static_assert(sizeof(PcGemma4AttnLean)   == 128, "PcGemma4AttnLean must match gemma4_attn_flash/lean.comp");
static_assert(sizeof(PcGemma4AttnReduce) == 40,  "PcGemma4AttnReduce must match gemma4_attn_reduce.comp");
static_assert(sizeof(PcArgmax)           == 32,  "PcArgmax must match argmax.comp");

inline TensorRef make_tensor_ref(const DenseGqaTensorView& v) noexcept {
    TensorRef tr{};
    tr.bda      = v.bda;
    tr.host_ptr = const_cast<uint8_t*>(v.host_ptr);
    tr.type     = v.vk_dispatch_type();
    tr.bytes    = v.byte_size;
    for (int i = 0; i < 4; ++i) tr.ne[i] = static_cast<uint32_t>(v.ne[i]);
    return tr;
}

inline int32_t sample_token_from_logits(const float* logits,
                                        int32_t vocab_size,
                                        const strix_gen_params_t& gp,
                                        uint64_t* rng_state) noexcept {
    if (gp.temperature <= 0.0f) {
        return avx512::sample_greedy(logits, vocab_size, nullptr);
    }
    return avx512::sample_top_k_top_p(logits, vocab_size, gp.temperature, gp.top_k, gp.top_p, rng_state);
}

} // namespace

// ============================================================================
// Pure CPU Math Helpers (Exact upstream llama.cpp YaRN / RoPE / Temp Scale)
// ============================================================================

void dense_gqa_compute_yarn_inv_freq(int32_t rope_dim,
                                     float freq_base,
                                     float freq_scale,
                                     int32_t orig_ctx,
                                     float ext_factor,
                                     float beta_fast,
                                     float beta_slow,
                                     bool truncate,
                                     const float* freq_factors,
                                     float* out_inv_freq) noexcept {
    if (!out_inv_freq || rope_dim <= 0) return;
    const int32_t half_rd = rope_dim / 2;
    const double  theta_scale = std::pow(static_cast<double>(freq_base), -2.0 / static_cast<double>(rope_dim));

    double corr_low  = 0.0;
    double corr_high = 0.0;
    const bool use_yarn = (ext_factor != 0.0f && orig_ctx > 0);
    if (use_yarn) {
        auto corr_dim = [&](float n_rot) -> double {
            return (static_cast<double>(rope_dim) *
                    std::log(static_cast<double>(orig_ctx) / (static_cast<double>(n_rot) * 2.0 * kPi))) /
                   (2.0 * std::log(static_cast<double>(freq_base)));
        };
        corr_low  = corr_dim(beta_fast);
        corr_high = corr_dim(beta_slow);
        if (truncate) {
            corr_low  = std::floor(corr_low);
            corr_high = std::ceil(corr_high);
        }
        corr_low  = std::max(0.0, corr_low);
        corr_high = std::min(static_cast<double>(rope_dim - 1), corr_high);
    }

    double theta_extrap = 1.0;
    for (int32_t i = 0; i < half_rd; ++i) {
        const double ff = (freq_factors != nullptr && freq_factors[i] != 0.0f)
            ? static_cast<double>(freq_factors[i]) : 1.0;
        const double te = theta_extrap / ff;
        if (use_yarn) {
            const double denom = (std::fabs(corr_high - corr_low) < 1e-6) ? 0.001 : (corr_high - corr_low);
            const double y = (static_cast<double>(i) - corr_low) / denom;
            const double ramp = 1.0 - std::clamp(y, 0.0, 1.0);
            const double mix = ramp * static_cast<double>(ext_factor);
            out_inv_freq[i] = static_cast<float>(te * (static_cast<double>(freq_scale) * (1.0 - mix) + mix));
        } else {
            out_inv_freq[i] = static_cast<float>(te * static_cast<double>(freq_scale));
        }
        theta_extrap *= theta_scale;
    }
}

float dense_gqa_compute_yarn_mscale(DenseGqaArch arch,
                                    DenseGqaRopeScaling scaling,
                                    float freq_scale,
                                    float ext_factor,
                                    float rope_attn_factor,
                                    float yarn_log_mul) noexcept {
    if (scaling != DenseGqaRopeScaling::Yarn || ext_factor == 0.0f) {
        return 1.0f;
    }
    const float factor = (freq_scale > 0.0f) ? (1.0f / freq_scale) : 1.0f;
    // Matches llama_model_olmo2::get_yarn_attn_factor (llama.cpp issue #33191)
    if (arch == DenseGqaArch::Olmo2 && rope_attn_factor != 1.0f) {
        return rope_attn_factor;
    }
    auto get_mscale = [](float scale, float mscale) -> float {
        if (scale <= 1.0f) return 1.0f;
        return 0.1f * mscale * std::log(scale) + 1.0f;
    };
    float yarn_base = 1.0f;
    if (yarn_log_mul != 0.0f) {
        // Matches llama-context.cpp: get_mscale(f, 1.0) / get_mscale(f, yarn_log_mul)
        yarn_base = get_mscale(factor, 1.0f) / get_mscale(factor, yarn_log_mul);
    } else if (factor > 1.0f) {
        yarn_base = 0.1f * std::log(factor) + 1.0f;
    }
    return yarn_base * rope_attn_factor;
}

float dense_gqa_attn_temp_scale(int32_t pos, float attn_temp_scale, int32_t floor_scale) noexcept {
    if (attn_temp_scale == 0.0f || floor_scale <= 0 || pos < 0) return 1.0f;
    const float step = std::floor(static_cast<float>(pos) / static_cast<float>(floor_scale));
    return std::log(step + 1.0f) * attn_temp_scale + 1.0f;
}

// ============================================================================
// DenseGqaConfig
// ============================================================================

void DenseGqaConfig::rebuild_rope_tables(const std::vector<const float*>* layer_freq_factors) {
    layer_rope_mscale.assign(static_cast<size_t>(n_layers), 1.0f);
    layer_rope_inv_freq.assign(static_cast<size_t>(n_layers), std::vector<float>(static_cast<size_t>(rope_dim / 2), 0.0f));

    for (int32_t il = 0; il < n_layers; ++il) {
        const size_t idx = static_cast<size_t>(il);
        const bool is_swa = (idx < is_swa_layer.size()) ? is_swa_layer[idx] : false;
        const bool has_rope = (idx < has_rope_layer.size()) ? has_rope_layer[idx] : true;
        if (!has_rope) {
            layer_rope_mscale[idx] = 1.0f;
            continue;
        }

        const float* ff = (layer_freq_factors && idx < layer_freq_factors->size())
            ? (*layer_freq_factors)[idx] : nullptr;

        // OLMo2 SWA layers use plain RoPE (freq_scale=1.0, ext_factor=0.0, mscale=1.0)
        // while Global layers use YaRN (see upstream olmo2.cpp).
        const bool use_swa_plain = is_swa && (arch == DenseGqaArch::Olmo2 || arch == DenseGqaArch::MuseGlimmer);
        const float f_base = is_swa ? rope_freq_base_swa : rope_freq_base;
        const float f_scale = use_swa_plain ? 1.0f : rope_freq_scale;
        const float ext = use_swa_plain ? 0.0f : yarn_ext_factor;
        const DenseGqaRopeScaling sc = use_swa_plain ? DenseGqaRopeScaling::None : rope_scaling;

        dense_gqa_compute_yarn_inv_freq(
            rope_dim, f_base, f_scale, rope_orig_ctx, ext,
            yarn_beta_fast, yarn_beta_slow, yarn_truncate,
            ff, layer_rope_inv_freq[idx].data());

        layer_rope_mscale[idx] = dense_gqa_compute_yarn_mscale(
            arch, sc, f_scale, ext, yarn_attn_factor, yarn_log_mul);
    }
}

bool DenseGqaConfig::from_archive(const GgufArchive& archive,
                                  int32_t max_seq_len,
                                  int32_t max_batch,
                                  DenseGqaConfig& out_cfg,
                                  std::string* err) {
    const std::string arch_str = archive.get_str("general.architecture", "");
    if (!is_dense_gqa_architecture(arch_str)) {
        if (err) *err = "Unsupported DenseGqa architecture: '" + arch_str + "'";
        return false;
    }

    DenseGqaConfig cfg{};
    cfg.arch_name  = arch_str;
    cfg.model_name = archive.get_str("general.name", arch_str);
    if (arch_str == "llama")             cfg.arch = DenseGqaArch::Llama;
    else if (arch_str == "qwen2")        cfg.arch = DenseGqaArch::Qwen2;
    else if (arch_str == "qwen3")        cfg.arch = DenseGqaArch::Qwen3;
    else if (arch_str == "olmo2")        cfg.arch = DenseGqaArch::Olmo2;
    else if (arch_str == "mistral3")     cfg.arch = DenseGqaArch::Mistral3;
    else if (arch_str == "muse-glimmer") cfg.arch = DenseGqaArch::MuseGlimmer;

    auto key = [&](const char* suffix) { return arch_str + "." + suffix; };

    cfg.n_layers       = static_cast<int32_t>(archive.get_u32(key("block_count"), 0));
    cfg.d_model        = static_cast<int32_t>(archive.get_u32(key("embedding_length"), 0));
    cfg.ffn_dim        = static_cast<int32_t>(archive.get_u32(key("feed_forward_length"), 0));
    cfg.context_length = static_cast<int32_t>(archive.get_u32(key("context_length"), 32768));
    cfg.n_heads        = static_cast<int32_t>(archive.get_u32(key("attention.head_count"), 0));
    cfg.n_kv_heads     = static_cast<int32_t>(archive.get_u32(key("attention.head_count_kv"), static_cast<uint32_t>(cfg.n_heads)));

    if (cfg.n_layers <= 0 || cfg.d_model <= 0 || cfg.ffn_dim <= 0 || cfg.n_heads <= 0 || cfg.n_kv_heads <= 0) {
        if (err) *err = "Invalid DenseGqa core dimensions in GGUF metadata";
        return false;
    }

    // Head dimension: prefer explicit attention.key_length, else infer from blk.0.attn_q.weight, else d_model / n_heads.
    if (archive.has_kv(key("attention.key_length"))) {
        cfg.head_dim = static_cast<int32_t>(archive.get_u32(key("attention.key_length"), 0));
    } else if (const GgufTensorInfo* tq = archive.find_tensor("blk.0.attn_q.weight")) {
        cfg.head_dim = static_cast<int32_t>(tq->ne[1] / static_cast<uint64_t>(cfg.n_heads));
    } else {
        cfg.head_dim = cfg.d_model / cfg.n_heads;
    }
    cfg.value_dim = static_cast<int32_t>(archive.get_u32(key("attention.value_length"), static_cast<uint32_t>(cfg.head_dim)));
    if (cfg.head_dim <= 0 || cfg.value_dim != cfg.head_dim) {
        if (err) *err = "DenseGqa requires head_dim > 0 and value_dim == head_dim";
        return false;
    }

    // Vocab size
    cfg.vocab_size = static_cast<int32_t>(archive.get_u32(key("vocab_size"), 0));
    if (cfg.vocab_size <= 0) {
        if (const GgufTensorInfo* te = archive.find_tensor("token_embd.weight")) {
            cfg.vocab_size = static_cast<int32_t>(te->ne[1]);
        } else {
            cfg.vocab_size = static_cast<int32_t>(archive.get_str_arr("tokenizer.ggml.tokens").size());
        }
    }
    if (cfg.vocab_size <= 0) {
        if (err) *err = "Failed to determine vocab_size for DenseGqa model";
        return false;
    }

    // Norms & architecture defaults
    const float default_eps = (cfg.arch == DenseGqaArch::Qwen2 || cfg.arch == DenseGqaArch::Qwen3 ||
                               cfg.arch == DenseGqaArch::MuseGlimmer) ? 1e-6f : 1e-5f;
    cfg.rms_eps       = archive.get_f32(key("attention.layer_norm_rms_epsilon"), default_eps);
    cfg.post_norm_eps = (cfg.arch == DenseGqaArch::MuseGlimmer) ? 1e-8f : cfg.rms_eps;

    switch (cfg.arch) {
        case DenseGqaArch::Llama:
            cfg.norm_placement = DenseGqaNormPlacement::PreNorm;
            cfg.qk_norm_mode   = DenseGqaQkNormMode::None;
            cfg.rope_type      = DenseGqaRopeType::Norm;
            break;
        case DenseGqaArch::Qwen2:
            cfg.norm_placement = DenseGqaNormPlacement::PreNorm;
            cfg.qk_norm_mode   = DenseGqaQkNormMode::None;
            cfg.rope_type      = DenseGqaRopeType::Neox;
            break;
        case DenseGqaArch::Qwen3:
            cfg.norm_placement = DenseGqaNormPlacement::PreNorm;
            cfg.qk_norm_mode   = archive.find_tensor("blk.0.attn_q_norm.weight")
                ? DenseGqaQkNormMode::PerHead : DenseGqaQkNormMode::None;
            cfg.rope_type      = DenseGqaRopeType::Neox;
            break;
        case DenseGqaArch::Olmo2:
            cfg.norm_placement = DenseGqaNormPlacement::PostNorm;
            cfg.qk_norm_mode   = archive.find_tensor("blk.0.attn_q_norm.weight")
                ? DenseGqaQkNormMode::FullDim : DenseGqaQkNormMode::None;
            cfg.rope_type      = DenseGqaRopeType::Neox;
            break;
        case DenseGqaArch::Mistral3:
            cfg.norm_placement = DenseGqaNormPlacement::PreNorm;
            cfg.qk_norm_mode   = DenseGqaQkNormMode::None;
            cfg.rope_type      = DenseGqaRopeType::Norm;
            break;
        case DenseGqaArch::MuseGlimmer:
            cfg.norm_placement = DenseGqaNormPlacement::PreAndPostNorm;
            cfg.qk_norm_mode   = archive.find_tensor("blk.0.attn_q_norm.weight")
                ? DenseGqaQkNormMode::PerHead : DenseGqaQkNormMode::None;
            cfg.rope_type      = DenseGqaRopeType::Norm;
            cfg.embd_rms_norm  = true;
            cfg.has_attn_gate  = (archive.find_tensor("blk.0.attn_gate.weight") != nullptr);
            break;
    }

    // RoPE & YaRN configuration
    cfg.rope_dim           = static_cast<int32_t>(archive.get_u32(key("rope.dimension_count"), static_cast<uint32_t>(cfg.head_dim)));
    cfg.rope_freq_base     = archive.get_f32(key("rope.freq_base"), 10000.0f);
    cfg.rope_freq_base_swa = archive.get_f32(key("rope.freq_base_swa"), cfg.rope_freq_base);

    const std::string scaling_str = archive.get_str(key("rope.scaling.type"), "none");
    if (scaling_str == "linear") {
        cfg.rope_scaling = DenseGqaRopeScaling::Linear;
    } else if (scaling_str == "yarn") {
        cfg.rope_scaling = DenseGqaRopeScaling::Yarn;
    } else {
        cfg.rope_scaling = DenseGqaRopeScaling::None;
    }

    const float scaling_factor = archive.get_f32(key("rope.scaling.factor"), 1.0f);
    cfg.rope_freq_scale = (scaling_factor > 0.0f) ? (1.0f / scaling_factor) : 1.0f;
    cfg.rope_orig_ctx   = static_cast<int32_t>(archive.get_u32(key("rope.scaling.original_context_length"), 0));
    if (cfg.rope_scaling == DenseGqaRopeScaling::Yarn) {
        cfg.yarn_ext_factor  = archive.get_f32(key("rope.scaling.yarn_ext_factor"), 1.0f);
        if (cfg.yarn_ext_factor < 0.0f) cfg.yarn_ext_factor = 1.0f;
        cfg.yarn_attn_factor = archive.get_f32(key("rope.scaling.attn_factor"), 1.0f);
        if (archive.has_kv(key("rope.scaling.yarn_attn_factor"))) {
            cfg.yarn_attn_factor = archive.get_f32(key("rope.scaling.yarn_attn_factor"), cfg.yarn_attn_factor);
        }
        cfg.yarn_beta_fast   = archive.get_f32(key("rope.scaling.yarn_beta_fast"), 32.0f);
        cfg.yarn_beta_slow   = archive.get_f32(key("rope.scaling.yarn_beta_slow"), 1.0f);
        cfg.yarn_log_mul     = archive.get_f32(key("rope.scaling.yarn_log_multiplier"), 0.0f);
        cfg.yarn_truncate    = true;
    } else {
        cfg.yarn_ext_factor  = 0.0f;
        cfg.yarn_attn_factor = 1.0f;
        cfg.yarn_log_mul     = 0.0f;
    }

    // Sliding Window Attention (SWA) & per-layer RoPE mask
    cfg.sliding_window = static_cast<int32_t>(archive.get_u32(key("attention.sliding_window"), 0));
    cfg.is_swa_layer.assign(static_cast<size_t>(cfg.n_layers), false);
    if (cfg.sliding_window > 0) {
        const auto bool_pat = archive.get_bool_arr(key("attention.sliding_window_pattern"));
        if (!bool_pat.empty()) {
            for (int32_t i = 0; i < cfg.n_layers; ++i) {
                cfg.is_swa_layer[static_cast<size_t>(i)] = bool_pat[static_cast<size_t>(i) % bool_pat.size()];
            }
        } else {
            const uint32_t n_pat = archive.get_u32(key("attention.sliding_window_pattern"), 4u);
            if (n_pat <= 1u) {
                std::fill(cfg.is_swa_layer.begin(), cfg.is_swa_layer.end(), true);
            } else {
                for (int32_t i = 0; i < cfg.n_layers; ++i) {
                    cfg.is_swa_layer[static_cast<size_t>(i)] = ((static_cast<uint32_t>(i) % n_pat) != (n_pat - 1u));
                }
            }
        }
    }

    cfg.has_rope_layer.assign(static_cast<size_t>(cfg.n_layers), true);
    if (cfg.arch == DenseGqaArch::MuseGlimmer) {
        // Upstream muse-glimmer.cpp: hparams.rope_pattern = hparams.is_swa_impl (Global layers = NoPE!)
        cfg.has_rope_layer = cfg.is_swa_layer;
    }

    // Mistral3 per-position Q attention temperature scaling
    cfg.attn_temp_scale = archive.get_f32(key("attention.temperature_scale"), 0.0f);
    if (cfg.attn_temp_scale != 0.0f) {
        cfg.attn_temp_floor_scale = cfg.rope_orig_ctx;
    }

    // Logit scaling & final tanh softcapping (muse-glimmer)
    cfg.logit_scale         = archive.get_f32(key("logit_scale"), 1.0f);
    cfg.final_logit_softcap = archive.get_f32(key("final_logit_softcapping"), 0.0f);

    // Runtime sizing
    cfg.max_seq_len = (max_seq_len > 0) ? max_seq_len : std::min<int32_t>(cfg.context_length, 8192);
    cfg.max_batch   = std::max<int32_t>(DraftTree::kMaxNodes, max_batch > 0 ? max_batch : 512);

    cfg.rebuild_rope_tables(nullptr);
    out_cfg = std::move(cfg);
    return true;
}

// ============================================================================
// Vulkan Backend Opaque State (DenseGqaRunner::VkImpl)
// ============================================================================

struct DenseGqaRunner::VkImpl {
#if STRIX_HAS_VULKAN
    VkRuntime        rt;
    VkKernelDispatch kd;
    VkMegaArena      w_arena;   // Weight arena (DEVICE_LOCAL on discrete GPU, zero-copy UMA on iGPU)
    VkMegaArena      kv_arena;  // KV cache + scratch arena
    VkCommandBuffer  work_cb = VK_NULL_HANDLE;
    VkFence          fence   = VK_NULL_HANDLE;

    VkComputePipeline p_ops;
    VkComputePipeline p_attn_flash;
    VkComputePipeline p_attn_lean;
    VkComputePipeline p_attn_reduce;
    VkComputePipeline p_argmax;

    bool use_fp16_kv = true;
    bool use_int8_kv = false;
    int32_t lean_max_splits = 8;

    // Activations & scratch buffers (device-side; host-visible where CPU reads/writes)
    VkBufferRef x_host;          // [max_batch, d_model] F32 (host-visible upload staging)
    VkBufferRef x_dev;           // [max_batch, d_model] F32
    VkBufferRef norm_buf;        // [max_batch, d_model] F32
    VkBufferRef q_buf;           // [max_batch, q_dim] F32
    VkBufferRef k_cur;           // [max_batch, kv_dim] F32
    VkBufferRef v_cur;           // [max_batch, kv_dim] F32
    VkBufferRef gate_buf;        // [max_batch, q_dim] F32 (only allocated if has_attn_gate)
    VkBufferRef attn_out;        // [max_batch, q_dim] F32
    VkBufferRef proj_out;        // [max_batch, d_model] F32
    VkBufferRef ffn_gate;        // [max_batch, ffn_dim] F32 (also holds in-place SwiGLU output!)
    VkBufferRef ffn_up;          // [max_batch, ffn_dim] F32
    VkBufferRef q8_act_q;        // [max_batch, max(d_model, q_dim, ffn_dim)] int8
    VkBufferRef q8_act_ds;       // [max_batch, max_dim / 32] vec2 F32
    VkBufferRef lean_partial_o;  // [max_verify_k * n_heads * lean_max_splits, head_dim] F32
    VkBufferRef lean_partial_ml; // [max_verify_k * n_heads * lean_max_splits, 2] F32

    // Verify metadata (host-visible)
    VkBufferRef tree_mask_buf;   // [DraftTree::kMaxNodes] uint32
    VkBufferRef node_pos_buf;    // [DraftTree::kMaxNodes] uint32
    VkBufferRef accept_buf;      // [DraftTree::kMaxNodes] int32

    // Final logits & argmax (host-visible for zero-copy readback)
    VkBufferRef logits_dev;      // [DraftTree::kMaxNodes, vocab_size] F32 (device or UMA)
    VkBufferRef logits_host;     // [DraftTree::kMaxNodes, vocab_size] F32 (host-visible)
    VkBufferRef argmax_ids;      // [DraftTree::kMaxNodes] uint32 (host-visible)
    VkBufferRef argmax_vals;     // [DraftTree::kMaxNodes] F32 (host-visible)

    // Per-layer KV cache + verify staging
    struct LayerKvVk {
        int32_t     kv_capacity = 0;
        VkBufferRef k_cache;
        VkBufferRef v_cache;
        VkBufferRef k_verify; // [DraftTree::kMaxNodes, kv_dim] F32
        VkBufferRef v_verify; // [DraftTree::kMaxNodes, kv_dim] F32
    };
    std::vector<LayerKvVk> layers_kv;

    // Prefix cache slots (host-side byte snapshots for portable cross-GPU save/restore)
    struct PrefixSlotVk {
        std::vector<int32_t>            tokens;
        std::vector<VkBufferRef>        k_snap; // device-side GPU copy for zero-PCIe restore!
        std::vector<VkBufferRef>        v_snap;
        int32_t                         seq_len  = 0;
        uint64_t                        last_use = 0;
        bool                            valid    = false;
    };
    std::vector<PrefixSlotVk> prefix_slots;

    void destroy() {
        if (rt.device() != VK_NULL_HANDLE) {
            rt.wait_idle();
            for (auto& sl : prefix_slots) {
                for (auto& b : sl.k_snap) rt.free_buffer(b);
                for (auto& b : sl.v_snap) rt.free_buffer(b);
            }
            prefix_slots.clear();
            rt.destroy_pipeline(p_ops);
            rt.destroy_pipeline(p_attn_flash);
            rt.destroy_pipeline(p_attn_lean);
            rt.destroy_pipeline(p_attn_reduce);
            rt.destroy_pipeline(p_argmax);
            if (fence != VK_NULL_HANDLE) { rt.destroy_fence(fence); fence = VK_NULL_HANDLE; }
            if (work_cb != VK_NULL_HANDLE) { rt.free_command_buffer(work_cb); work_cb = VK_NULL_HANDLE; }
        }
        kv_arena.destroy();
        w_arena.destroy();
        kd.destroy();
        rt.destroy();
    }
#else
    bool use_fp16_kv = false;
    bool use_int8_kv = false;
    void destroy() {}
#endif
};

// ============================================================================
// DenseGqaRunner Lifecycle
// ============================================================================

DenseGqaRunner::DenseGqaRunner() = default;
DenseGqaRunner::~DenseGqaRunner() { destroy(); }

const char* DenseGqaRunner::execution_backend() const noexcept {
    if (mtl_active_) {
#if STRIX_HAS_METAL
        if (mtl_) return mtl_->backend_name();
#endif
        return "Metal";
    }
    if (vk_active_) return "Vulkan";
    return "CPU";
}

bool DenseGqaRunner::init(const DenseGqaLoadOptions& opts, const std::string& gguf_path, std::string* err) {
    destroy();
    opts_ = opts;
    if (!weights_.archive.open(gguf_path, err)) {
        return false;
    }
    const std::string shard2 = resolve_split_gguf_second_shard(gguf_path);
    if (!shard2.empty()) {
        if (!weights_.archive.attach_shard(shard2, false, false, err)) {
            return false;
        }
    }
    return init_loaded_weights(opts, err);
}

bool DenseGqaRunner::init_from_buffer(const DenseGqaLoadOptions& opts, const uint8_t* data, size_t size, std::string* err) {
    destroy();
    opts_ = opts;
    if (!weights_.archive.open_buffer(data, size, err)) {
        return false;
    }
    return init_loaded_weights(opts, err);
}

bool DenseGqaRunner::init_loaded_weights(const DenseGqaLoadOptions& opts, std::string* err) {
    if (!DenseGqaConfig::from_archive(weights_.archive, opts.max_seq_len, opts.max_batch, weights_.cfg, err)) {
        return false;
    }
    auto& cfg = weights_.cfg;
    cfg.kv_fp16 = opts.use_fp16_kv && !opts.use_int8_kv && !opts.use_k8v3_kv;
    cfg.kv_int8 = opts.use_int8_kv && !opts.use_k8v3_kv;
    cfg.kv_k8v3 = opts.use_k8v3_kv;

    // Initialize tokenizer (best-effort; synthetic test GGUFs may omit merges)
    std::string tok_err;
    (void)tokenizer_.init(weights_.archive, &tok_err);

    // Load global weights
    if (!load_matrix_view(weights_.archive, "token_embd.weight", weights_.tok_embd, true, err)) return false;
    if (!load_vector_f32(weights_.archive, "output_norm.weight", weights_.output_norm, true, err)) return false;
    if (load_matrix_view(weights_.archive, "output.weight", weights_.output, false, err)) {
        weights_.tied_output = false;
    } else {
        weights_.output = weights_.tok_embd;
        weights_.tied_output = true;
    }

    // Load per-layer weights
    weights_.layers.clear();
    weights_.layers.resize(static_cast<size_t>(cfg.n_layers));
    std::vector<const float*> layer_ff(static_cast<size_t>(cfg.n_layers), nullptr);
    bool any_rope_freqs = false;

    for (int32_t il = 0; il < cfg.n_layers; ++il) {
        auto& lw = weights_.layers[static_cast<size_t>(il)];
        lw.layer_idx = il;
        lw.is_swa    = cfg.is_swa_layer[static_cast<size_t>(il)];
        lw.has_rope  = cfg.has_rope_layer[static_cast<size_t>(il)];
        const std::string pfx = "blk." + std::to_string(il) + ".";

        const bool req_pre  = (cfg.norm_placement != DenseGqaNormPlacement::PostNorm);
        const bool req_post = (cfg.norm_placement != DenseGqaNormPlacement::PreNorm);

        if (!load_vector_f32(weights_.archive, pfx + "attn_norm.weight", lw.attn_norm, req_pre, err)) return false;
        if (!load_vector_f32(weights_.archive, pfx + "post_attention_norm.weight", lw.attn_post_norm, req_post, err)) return false;
        if (!load_vector_f32(weights_.archive, pfx + "ffn_norm.weight", lw.ffn_norm, req_pre, err)) return false;
        if (!load_vector_f32(weights_.archive, pfx + "post_ffw_norm.weight", lw.ffn_post_norm, req_post, err)) return false;

        if (cfg.qk_norm_mode != DenseGqaQkNormMode::None) {
            if (!load_vector_f32(weights_.archive, pfx + "attn_q_norm.weight", lw.attn_q_norm, true, err)) return false;
            if (!load_vector_f32(weights_.archive, pfx + "attn_k_norm.weight", lw.attn_k_norm, true, err)) return false;
        }

        // Optional biases (qwen2 Q/K/V, mistral3 optional O/FFN)
        load_vector_f32(weights_.archive, pfx + "attn_q.bias", lw.attn_q_bias, false, nullptr);
        load_vector_f32(weights_.archive, pfx + "attn_k.bias", lw.attn_k_bias, false, nullptr);
        load_vector_f32(weights_.archive, pfx + "attn_v.bias", lw.attn_v_bias, false, nullptr);
        load_vector_f32(weights_.archive, pfx + "attn_output.bias", lw.attn_output_bias, false, nullptr);
        load_vector_f32(weights_.archive, pfx + "ffn_gate.bias", lw.ffn_gate_bias, false, nullptr);
        load_vector_f32(weights_.archive, pfx + "ffn_up.bias", lw.ffn_up_bias, false, nullptr);
        load_vector_f32(weights_.archive, pfx + "ffn_down.bias", lw.ffn_down_bias, false, nullptr);

        // Optional per-layer or global rope_freqs.weight
        if (load_vector_f32(weights_.archive, pfx + "rope_freqs.weight", lw.rope_freqs, false, nullptr) ||
            load_vector_f32(weights_.archive, "rope_freqs.weight", lw.rope_freqs, false, nullptr)) {
            if (static_cast<int32_t>(lw.rope_freqs.size()) >= cfg.rope_dim / 2) {
                layer_ff[static_cast<size_t>(il)] = lw.rope_freqs.data();
                any_rope_freqs = true;
            }
        }

        if (!load_matrix_view(weights_.archive, pfx + "attn_q.weight", lw.attn_q, true, err)) return false;
        if (!load_matrix_view(weights_.archive, pfx + "attn_k.weight", lw.attn_k, true, err)) return false;
        if (!load_matrix_view(weights_.archive, pfx + "attn_v.weight", lw.attn_v, true, err)) return false;
        if (!load_matrix_view(weights_.archive, pfx + "attn_output.weight", lw.attn_output, true, err)) return false;
        if (cfg.has_attn_gate) {
            if (!load_matrix_view(weights_.archive, pfx + "attn_gate.weight", lw.attn_gate, true, err)) return false;
        }
        if (!load_matrix_view(weights_.archive, pfx + "ffn_gate.weight", lw.ffn_gate, true, err)) return false;
        if (!load_matrix_view(weights_.archive, pfx + "ffn_up.weight", lw.ffn_up, true, err)) return false;
        if (!load_matrix_view(weights_.archive, pfx + "ffn_down.weight", lw.ffn_down, true, err)) return false;
    }

    if (any_rope_freqs) {
        cfg.rebuild_rope_tables(&layer_ff);
    }

    verify_logits_.assign(static_cast<size_t>(DraftTree::kMaxNodes) * static_cast<size_t>(cfg.vocab_size), 0.0f);
    cpu_logits_.assign(static_cast<size_t>(cfg.vocab_size), 0.0f);

    // Backend selection: Metal 4 (Apple) -> Vulkan (Win/Linux) -> CPU FP32 reference
    if (!opts_.force_cpu) {
#if STRIX_HAS_METAL && defined(__APPLE__) && defined(STRIX_HAS_DENSE_GQA_METAL)
        std::string mtl_err;
        mtl_ = create_dense_gqa_metal_backend();
        if (mtl_ && mtl_->init(weights_, opts_, &mtl_err)) {
            mtl_active_ = true;
        } else {
            mtl_.reset();
            std::fprintf(stderr, "[dense_gqa] Metal backend unavailable (%s); trying fallback\n", mtl_err.c_str());
        }
#endif
#if STRIX_HAS_VULKAN
        if (!mtl_active_) {
            std::string vk_err;
            if (init_vulkan_backend(&vk_err)) {
                vk_active_ = true;
            } else {
                std::fprintf(stderr, "[dense_gqa] Vulkan backend unavailable (%s); falling back to CPU\n", vk_err.c_str());
            }
        }
#endif
    }

    if (!mtl_active_ && !vk_active_) {
        if (!init_cpu_state(err)) return false;
    }

    if (opts_.prefix_cache_slots > 0 && !vk_active_) {
        prefix_slots_.resize(static_cast<size_t>(opts_.prefix_cache_slots));
    }

    cur_pos_ = 0;
    active_tokens_.clear();
    initialized_ = true;
    return true;
}

void DenseGqaRunner::destroy() {
#if STRIX_HAS_METAL
    if (mtl_) {
        mtl_->destroy();
        mtl_.reset();
    }
#endif
    destroy_vulkan_backend();
    kv_cpu_.clear();
    prefix_slots_.clear();
    weights_.layers.clear();
    weights_.archive.close();
    initialized_ = false;
    vk_active_   = false;
    mtl_active_  = false;
    cur_pos_     = 0;
    active_tokens_.clear();
}

void DenseGqaRunner::reset() {
    cur_pos_ = 0;
    active_tokens_.clear();
    if (drafter_) drafter_->reset();
#if STRIX_HAS_METAL
    if (mtl_active_ && mtl_) {
        mtl_->reset_kv();
        return;
    }
#endif
    if (vk_active_) {
        reset_vulkan_kv();
        return;
    }
    for (auto& kv : kv_cpu_) {
        std::fill(kv.k_cache.begin(), kv.k_cache.end(), 0.0f);
        std::fill(kv.v_cache.begin(), kv.v_cache.end(), 0.0f);
    }
}

void DenseGqaRunner::rollback_to(int32_t new_pos) {
    new_pos = std::clamp<int32_t>(new_pos, 0, cur_pos_);
    cur_pos_ = new_pos;
    if (static_cast<int32_t>(active_tokens_.size()) > new_pos) {
        active_tokens_.resize(static_cast<size_t>(new_pos));
    }
    if (drafter_) drafter_->rollback_state(static_cast<uint32_t>(new_pos));
}

void DenseGqaRunner::clear_prefix_cache() {
    for (auto& sl : prefix_slots_) {
        sl.valid = false;
        sl.tokens.clear();
    }
#if STRIX_HAS_VULKAN
    if (vk_) {
        for (auto& sl : vk_->prefix_slots) {
            sl.valid = false;
            sl.tokens.clear();
            sl.seq_len = 0;
        }
    }
#endif
}

DenseGqaKvMemoryStats DenseGqaRunner::kv_memory_stats() const noexcept {
#if STRIX_HAS_METAL
    if (mtl_active_ && mtl_) return mtl_->kv_memory_stats();
#endif
    DenseGqaKvMemoryStats st{};
    const auto& cfg = weights_.cfg;
    st.sliding_window = cfg.sliding_window;
    st.max_seq_len    = cfg.max_seq_len;
    st.kv_fp16        = vk_active_ ? (vk_ && vk_->use_fp16_kv) : false;
    st.kv_int8        = vk_active_ ? (vk_ && vk_->use_int8_kv) : false;
    st.kv_k8v3        = cfg.kv_k8v3;

    const uint64_t kv_dim = static_cast<uint64_t>(cfg.kv_dim());
    for (int32_t il = 0; il < cfg.n_layers; ++il) {
        const bool is_swa = cfg.is_swa_layer[static_cast<size_t>(il)];
        if (is_swa) ++st.swa_layers;
        else        ++st.global_layers;
        const uint64_t cap = static_cast<uint64_t>(cfg.kv_capacity(il));
        uint64_t bytes_per_slot_kv = 0;
        if (st.kv_int8) {
            const uint64_t stride_u32 = static_cast<uint64_t>(cfg.head_dim / 4 + 1);
            bytes_per_slot_kv = 2ULL * static_cast<uint64_t>(cfg.n_kv_heads) * stride_u32 * 4ULL;
        } else if (st.kv_fp16) {
            bytes_per_slot_kv = 2ULL * kv_dim * 2ULL;
        } else {
            bytes_per_slot_kv = 2ULL * kv_dim * 4ULL;
        }
        st.actual_kv_bytes += cap * bytes_per_slot_kv;
        st.naive_full_ctx_fp32_bytes += static_cast<uint64_t>(cfg.max_seq_len) * 2ULL * kv_dim * 4ULL;
    }
    return st;
}

SpeculativeTargetView DenseGqaRunner::target_view() const noexcept {
    SpeculativeTargetView v{};
    v.tok_embd_host_ptr = weights_.tok_embd.host_ptr;
    v.tok_embd_type     = static_cast<int32_t>(weights_.tok_embd.type);
    v.lm_head_type      = static_cast<int32_t>(weights_.output.type);
    v.d_model           = weights_.cfg.d_model;
    v.vocab_size        = weights_.cfg.vocab_size;
    v.n_layers          = weights_.cfg.n_layers;
#if STRIX_HAS_VULKAN
    if (vk_active_ && vk_) {
        v.lm_head_bda  = weights_.output.bda;
        v.logits_bda   = vk_->logits_dev.bda;
        v.argmax_bda   = vk_->argmax_ids.bda;
        v.logits_bytes = vk_->logits_dev.size;
    }
#endif
    return v;
}

// ============================================================================
// CPU Reference Backend
// ============================================================================

bool DenseGqaRunner::init_cpu_state(std::string* err) {
    (void)err;
    const auto& cfg = weights_.cfg;
    kv_cpu_.clear();
    kv_cpu_.resize(static_cast<size_t>(cfg.n_layers));
    for (int32_t il = 0; il < cfg.n_layers; ++il) {
        auto& kv = kv_cpu_[static_cast<size_t>(il)];
        kv.kv_capacity = cfg.kv_capacity(il);
        kv.n_kv_heads  = cfg.n_kv_heads;
        kv.head_dim    = cfg.head_dim;
        const size_t total = static_cast<size_t>(kv.kv_capacity) * static_cast<size_t>(cfg.kv_dim());
        const size_t vtot  = static_cast<size_t>(DraftTree::kMaxNodes) * static_cast<size_t>(cfg.kv_dim());
        kv.k_cache.assign(total, 0.0f);
        kv.v_cache.assign(total, 0.0f);
        kv.k_verify.assign(vtot, 0.0f);
        kv.v_verify.assign(vtot, 0.0f);
    }
    return true;
}

bool DenseGqaRunner::forward_tokens_cpu(const int32_t* tokens,
                                        int32_t n_tokens,
                                        int32_t start_pos,
                                        const DraftTree* tree,
                                        float* out_logits,
                                        bool compute_logits,
                                        bool is_verify,
                                        const float* custom_embeds) {
    if ((!tokens && !custom_embeds) || n_tokens <= 0) return false;
    const auto& cfg = weights_.cfg;
    const int32_t B = n_tokens;
    const int32_t D = cfg.d_model;
    const int32_t Q = cfg.q_dim();
    const int32_t KV = cfg.kv_dim();
    const int32_t FF = cfg.ffn_dim;
    const int32_t hd = cfg.head_dim;
    const int32_t nh = cfg.n_heads;
    const int32_t nkv = cfg.n_kv_heads;
    const int32_t group_sz = std::max<int32_t>(1, nh / nkv);
    const float   attn_scale = 1.0f / std::sqrt(static_cast<float>(hd));

    cpu_x_.resize(static_cast<size_t>(B) * D);
    cpu_norm_.resize(static_cast<size_t>(B) * D);
    cpu_q_.resize(static_cast<size_t>(B) * Q);
    cpu_k_.resize(static_cast<size_t>(B) * KV);
    cpu_v_.resize(static_cast<size_t>(B) * KV);
    if (cfg.has_attn_gate) cpu_gate_.resize(static_cast<size_t>(B) * Q);
    cpu_attn_out_.resize(static_cast<size_t>(B) * Q);
    cpu_proj_.resize(static_cast<size_t>(B) * D);
    cpu_ffn_gate_.resize(static_cast<size_t>(B) * FF);
    cpu_ffn_up_.resize(static_cast<size_t>(B) * FF);
    cpu_ffn_down_.resize(static_cast<size_t>(B) * D);

    std::vector<int32_t> positions(static_cast<size_t>(B));
    if (is_verify && tree) {
        tree->fill_node_positions(start_pos, positions.data());
    } else {
        for (int32_t b = 0; b < B; ++b) positions[static_cast<size_t>(b)] = start_pos + b;
    }

    // 1. Token embeddings (or custom multimodal soft-token embeddings) + parameter-free RMSNorm for muse-glimmer
    if (custom_embeds) {
        std::memcpy(cpu_x_.data(), custom_embeds, static_cast<size_t>(B) * static_cast<size_t>(D) * sizeof(float));
        if (cfg.embd_rms_norm) {
            for (int32_t b = 0; b < B; ++b) {
                float* dst = cpu_x_.data() + static_cast<size_t>(b) * D;
                cpu_rmsnorm(dst, nullptr, dst, D, cfg.rms_eps, false);
            }
        }
    } else {
        const size_t emb_row_bytes = ggml_row_bytes(weights_.tok_embd.type, static_cast<uint64_t>(D));
        for (int32_t b = 0; b < B; ++b) {
            const int32_t tid = std::clamp<int32_t>(tokens[b], 0, cfg.vocab_size - 1);
            float* dst = cpu_x_.data() + static_cast<size_t>(b) * D;
            dequant_row_f32(weights_.tok_embd.type,
                            weights_.tok_embd.host_ptr + static_cast<size_t>(tid) * emb_row_bytes,
                            D, dst);
            if (cfg.embd_rms_norm) {
                cpu_rmsnorm(dst, nullptr, dst, D, cfg.rms_eps, false);
            }
        }
    }

    // 2. Transformer layers
    for (int32_t il = 0; il < cfg.n_layers; ++il) {
        const auto& lw = weights_.layers[static_cast<size_t>(il)];
        auto& kv = kv_cpu_[static_cast<size_t>(il)];

        const float* attn_in = cpu_x_.data();
        if (cfg.norm_placement != DenseGqaNormPlacement::PostNorm) {
            for (int32_t b = 0; b < B; ++b) {
                cpu_rmsnorm(cpu_x_.data() + static_cast<size_t>(b) * D,
                            lw.attn_norm.data(),
                            cpu_norm_.data() + static_cast<size_t>(b) * D,
                            D, cfg.rms_eps, false);
            }
            attn_in = cpu_norm_.data();
        }

        cpu_matvec(lw.attn_q, attn_in, cpu_q_.data(), B, opts_.num_threads);
        cpu_matvec(lw.attn_k, attn_in, cpu_k_.data(), B, opts_.num_threads);
        cpu_matvec(lw.attn_v, attn_in, cpu_v_.data(), B, opts_.num_threads);
        if (cfg.has_attn_gate) {
            cpu_matvec(lw.attn_gate, attn_in, cpu_gate_.data(), B, opts_.num_threads);
        }

        auto add_bias = [&](float* buf, const std::vector<float>& bias, int32_t dim) {
            if (bias.empty()) return;
            for (int32_t b = 0; b < B; ++b) {
                float* row = buf + static_cast<size_t>(b) * dim;
                for (int32_t i = 0; i < dim; ++i) row[i] += bias[static_cast<size_t>(i)];
            }
        };
        add_bias(cpu_q_.data(), lw.attn_q_bias, Q);
        add_bias(cpu_k_.data(), lw.attn_k_bias, KV);
        add_bias(cpu_v_.data(), lw.attn_v_bias, KV);

        // QK-Norm BEFORE RoPE
        if (cfg.qk_norm_mode == DenseGqaQkNormMode::PerHead) {
            for (int32_t row = 0; row < B * nh; ++row) {
                float* p = cpu_q_.data() + static_cast<size_t>(row) * hd;
                cpu_rmsnorm(p, lw.attn_q_norm.data(), p, hd, cfg.rms_eps, false);
            }
            for (int32_t row = 0; row < B * nkv; ++row) {
                float* p = cpu_k_.data() + static_cast<size_t>(row) * hd;
                cpu_rmsnorm(p, lw.attn_k_norm.data(), p, hd, cfg.rms_eps, false);
            }
        } else if (cfg.qk_norm_mode == DenseGqaQkNormMode::FullDim) {
            for (int32_t b = 0; b < B; ++b) {
                float* pq = cpu_q_.data() + static_cast<size_t>(b) * Q;
                float* pk = cpu_k_.data() + static_cast<size_t>(b) * KV;
                cpu_rmsnorm(pq, lw.attn_q_norm.data(), pq, Q, cfg.rms_eps, false);
                cpu_rmsnorm(pk, lw.attn_k_norm.data(), pk, KV, cfg.rms_eps, false);
            }
        }

        // RoPE (+ Mistral3 Q attention temperature scale)
        const float* inv_f = cfg.layer_rope_inv_freq[static_cast<size_t>(il)].data();
        const float  ms    = cfg.layer_rope_mscale[static_cast<size_t>(il)];
        cpu_apply_rope_and_temp(cpu_q_.data(), B, nh, hd, cfg.rope_dim, cfg.rope_type,
                                lw.has_rope, inv_f, ms, positions.data(),
                                cfg.attn_temp_scale, cfg.attn_temp_floor_scale);
        cpu_apply_rope_and_temp(cpu_k_.data(), B, nkv, hd, cfg.rope_dim, cfg.rope_type,
                                lw.has_rope, inv_f, ms, positions.data(), 0.0f, 0);

        // Stage verify KV (or write live KV after staged attention for SWA safety)
        if (is_verify) {
            std::memcpy(kv.k_verify.data(), cpu_k_.data(), static_cast<size_t>(B) * KV * sizeof(float));
            std::memcpy(kv.v_verify.data(), cpu_v_.data(), static_cast<size_t>(B) * KV * sizeof(float));
        }

        // GQA Scaled Dot-Product Attention
        const int32_t swa = lw.is_swa ? cfg.sliding_window : 0;
        for (int32_t b = 0; b < B; ++b) {
            const int32_t qpos = positions[static_cast<size_t>(b)];
            const int32_t win_start = (swa > 0 && (qpos + 1) > swa) ? (qpos + 1 - swa) : 0;
            const int32_t comm_end = start_pos;

            for (int32_t qh = 0; qh < nh; ++qh) {
                const int32_t kh = qh / group_sz;
                const float* qv = cpu_q_.data() + (static_cast<size_t>(b) * nh + qh) * hd;
                float*       ov = cpu_attn_out_.data() + (static_cast<size_t>(b) * nh + qh) * hd;
                std::fill(ov, ov + hd, 0.0f);

                double m_val = -1e30;
                double l_val = 0.0;
                std::vector<double> acc(static_cast<size_t>(hd), 0.0);

                auto attend_kv = [&](const float* kv_ptr, const float* vv_ptr) {
                    double dot = 0.0;
                    for (int32_t d = 0; d < hd; ++d) dot += static_cast<double>(qv[d]) * static_cast<double>(kv_ptr[d]);
                    const double score = dot * static_cast<double>(attn_scale);
                    const double m_new = std::max(m_val, score);
                    const double alpha = std::exp(m_val - m_new);
                    const double w = std::exp(score - m_new);
                    l_val = l_val * alpha + w;
                    for (int32_t d = 0; d < hd; ++d) acc[static_cast<size_t>(d)] = acc[static_cast<size_t>(d)] * alpha + w * static_cast<double>(vv_ptr[d]);
                    m_val = m_new;
                };

                // Committed KV [win_start .. start_pos)
                for (int32_t p = win_start; p < comm_end; ++p) {
                    const int32_t slot = (kv.kv_capacity > 0) ? (p % kv.kv_capacity) : p;
                    const size_t off = (static_cast<size_t>(slot) * nkv + kh) * hd;
                    attend_kv(kv.k_cache.data() + off, kv.v_cache.data() + off);
                }
                // Current batch / verify staged KV
                if (is_verify && tree) {
                    const uint32_t mask = tree->ancestor_mask[b];
                    for (int32_t ni = 0; ni < B; ++ni) {
                        if ((mask & (1u << static_cast<uint32_t>(ni))) == 0u) continue;
                        if (positions[static_cast<size_t>(ni)] < win_start) continue;
                        const size_t off = (static_cast<size_t>(ni) * nkv + kh) * hd;
                        attend_kv(kv.k_verify.data() + off, kv.v_verify.data() + off);
                    }
                } else {
                    for (int32_t ni = 0; ni <= b; ++ni) {
                        if ((start_pos + ni) < win_start) continue;
                        const size_t off = (static_cast<size_t>(ni) * nkv + kh) * hd;
                        attend_kv(cpu_k_.data() + off, cpu_v_.data() + off);
                    }
                }

                const double inv_l = (l_val > 0.0) ? (1.0 / l_val) : 0.0;
                for (int32_t d = 0; d < hd; ++d) ov[d] = static_cast<float>(acc[static_cast<size_t>(d)] * inv_l);
            }
        }

        // Write live KV into ring buffer after staged attention completes
        if (!is_verify) {
            for (int32_t b = 0; b < B; ++b) {
                const int32_t slot = (kv.kv_capacity > 0) ? ((start_pos + b) % kv.kv_capacity) : (start_pos + b);
                std::memcpy(kv.k_cache.data() + static_cast<size_t>(slot) * KV,
                            cpu_k_.data() + static_cast<size_t>(b) * KV,
                            static_cast<size_t>(KV) * sizeof(float));
                std::memcpy(kv.v_cache.data() + static_cast<size_t>(slot) * KV,
                            cpu_v_.data() + static_cast<size_t>(b) * KV,
                            static_cast<size_t>(KV) * sizeof(float));
            }
        }

        // Muse-Glimmer attention output sigmoid gate BEFORE o_proj
        if (cfg.has_attn_gate) {
            const size_t total_q = static_cast<size_t>(B) * Q;
            for (size_t i = 0; i < total_q; ++i) {
                const float sig = 1.0f / (1.0f + std::exp(-cpu_gate_[i]));
                cpu_attn_out_[i] *= sig;
            }
        }

        // Output projection + optional bias + residual (with optional post-attention norm)
        cpu_matvec(lw.attn_output, cpu_attn_out_.data(), cpu_proj_.data(), B, opts_.num_threads);
        add_bias(cpu_proj_.data(), lw.attn_output_bias, D);

        if (cfg.norm_placement == DenseGqaNormPlacement::PreNorm) {
            for (size_t i = 0; i < static_cast<size_t>(B) * D; ++i) cpu_x_[i] += cpu_proj_[i];
        } else {
            for (int32_t b = 0; b < B; ++b) {
                cpu_rmsnorm(cpu_proj_.data() + static_cast<size_t>(b) * D,
                            lw.attn_post_norm.data(),
                            cpu_x_.data() + static_cast<size_t>(b) * D,
                            D, cfg.post_norm_eps, true);
            }
        }

        // FFN block (SwiGLU)
        const float* ffn_in = cpu_x_.data();
        if (cfg.norm_placement != DenseGqaNormPlacement::PostNorm) {
            for (int32_t b = 0; b < B; ++b) {
                cpu_rmsnorm(cpu_x_.data() + static_cast<size_t>(b) * D,
                            lw.ffn_norm.data(),
                            cpu_norm_.data() + static_cast<size_t>(b) * D,
                            D, cfg.rms_eps, false);
            }
            ffn_in = cpu_norm_.data();
        }

        cpu_matvec(lw.ffn_gate, ffn_in, cpu_ffn_gate_.data(), B, opts_.num_threads);
        cpu_matvec(lw.ffn_up, ffn_in, cpu_ffn_up_.data(), B, opts_.num_threads);
        add_bias(cpu_ffn_gate_.data(), lw.ffn_gate_bias, FF);
        add_bias(cpu_ffn_up_.data(), lw.ffn_up_bias, FF);

        const size_t total_ff = static_cast<size_t>(B) * FF;
        for (size_t i = 0; i < total_ff; ++i) {
            const float g = cpu_ffn_gate_[i];
            cpu_ffn_gate_[i] = (g / (1.0f + std::exp(-g))) * cpu_ffn_up_[i];
        }

        cpu_matvec(lw.ffn_down, cpu_ffn_gate_.data(), cpu_ffn_down_.data(), B, opts_.num_threads);
        add_bias(cpu_ffn_down_.data(), lw.ffn_down_bias, D);

        if (cfg.norm_placement == DenseGqaNormPlacement::PreNorm) {
            for (size_t i = 0; i < static_cast<size_t>(B) * D; ++i) cpu_x_[i] += cpu_ffn_down_[i];
        } else {
            for (int32_t b = 0; b < B; ++b) {
                cpu_rmsnorm(cpu_ffn_down_.data() + static_cast<size_t>(b) * D,
                            lw.ffn_post_norm.data(),
                            cpu_x_.data() + static_cast<size_t>(b) * D,
                            D, cfg.post_norm_eps, true);
            }
        }
    }

    // 3. Final output_norm + LM head + logit_scale + softcap
    if (compute_logits) {
        const int32_t n_rows = is_verify ? B : 1;
        const int32_t row_off = is_verify ? 0 : (B - 1);
        for (int32_t r = 0; r < n_rows; ++r) {
            cpu_rmsnorm(cpu_x_.data() + static_cast<size_t>(row_off + r) * D,
                        weights_.output_norm.data(),
                        cpu_norm_.data() + static_cast<size_t>(r) * D,
                        D, cfg.rms_eps, false);
        }
        float* dst_logits = is_verify ? verify_logits_.data() : (out_logits ? out_logits : cpu_logits_.data());
        cpu_matvec(weights_.output, cpu_norm_.data(), dst_logits, n_rows, opts_.num_threads);

        if (cfg.logit_scale != 1.0f || cfg.final_logit_softcap > 0.0f) {
            const size_t total_l = static_cast<size_t>(n_rows) * static_cast<size_t>(cfg.vocab_size);
            for (size_t i = 0; i < total_l; ++i) {
                float v = dst_logits[i] * cfg.logit_scale;
                if (cfg.final_logit_softcap > 0.0f) {
                    const float r = v / cfg.final_logit_softcap;
                    if (r > 15.0f)       v =  cfg.final_logit_softcap;
                    else if (r < -15.0f) v = -cfg.final_logit_softcap;
                    else                 v = cfg.final_logit_softcap * std::tanh(r);
                }
                dst_logits[i] = v;
            }
        }

        if (is_verify) {
            for (int32_t r = 0; r < n_rows; ++r) {
                verify_argmax_[r] = avx512::sample_greedy(
                    verify_logits_.data() + static_cast<size_t>(r) * cfg.vocab_size, cfg.vocab_size);
            }
        } else if (out_logits && out_logits != cpu_logits_.data()) {
            std::memcpy(cpu_logits_.data(), out_logits, static_cast<size_t>(cfg.vocab_size) * sizeof(float));
        }
    }

    if (!is_verify && (start_pos + B) > cur_pos_) {
        cur_pos_ = start_pos + B;
    }
    return true;
}

// ============================================================================
// Vulkan GPU Backend
// ============================================================================

bool DenseGqaRunner::init_vulkan_backend(std::string* err) {
#if !STRIX_HAS_VULKAN
    if (err) *err = "Built without Vulkan support";
    return false;
#else
    auto impl = std::make_unique<VkImpl>();
    const int dev_ord = (opts_.device_ordinal >= 0) ? opts_.device_ordinal : 0;
    if (!impl->rt.init(dev_ord, err)) {
        return false;
    }

    const std::string sdir = resolve_shader_dir(opts_.shader_dir);
    if (!impl->kd.init(&impl->rt, sdir, err)) {
        impl->destroy();
        return false;
    }

    const auto& cfg = weights_.cfg;
    impl->use_int8_kv = opts_.use_int8_kv;
    impl->use_fp16_kv = !opts_.use_int8_kv && opts_.use_fp16_kv;

    // Load DenseGqa + reused Gemma4 Flash/Lean/Reduce + Argmax pipelines
    const uint32_t req_sg = impl->rt.caps().has_subgroup_size_ctrl ? 32u : 0u;
    impl->p_ops = impl->rt.create_pipeline_from_file(
        (std::filesystem::path(sdir) / "dense_gqa_ops.spv").string(),
        sizeof(PcDenseGqaOps), req_sg, {}, err);
    if (!impl->p_ops.valid()) { impl->destroy(); return false; }

    impl->p_argmax = impl->rt.create_pipeline_from_file(
        (std::filesystem::path(sdir) / "argmax.spv").string(),
        sizeof(PcArgmax), req_sg, {}, err);
    if (!impl->p_argmax.valid()) { impl->destroy(); return false; }

    if (!impl->use_int8_kv) {
        const uint32_t kv_mode = impl->use_fp16_kv ? 1u : 0u;
        const uint32_t hd_256  = (cfg.head_dim <= 256) ? 1u : 0u;
        const std::vector<VkSpecEntry> attn_specs = {{0u, kv_mode}, {1u, hd_256}};
        impl->p_attn_flash = impl->rt.create_pipeline_from_file(
            (std::filesystem::path(sdir) / "gemma4_attn_flash.spv").string(),
            sizeof(PcGemma4AttnLean), req_sg, attn_specs, err);
        impl->p_attn_lean = impl->rt.create_pipeline_from_file(
            (std::filesystem::path(sdir) / "gemma4_attn_lean.spv").string(),
            sizeof(PcGemma4AttnLean), req_sg, attn_specs, err);
        impl->p_attn_reduce = impl->rt.create_pipeline_from_file(
            (std::filesystem::path(sdir) / "gemma4_attn_reduce.spv").string(),
            sizeof(PcGemma4AttnReduce), req_sg, {}, err);
        if (!impl->p_attn_flash.valid() || !impl->p_attn_lean.valid() || !impl->p_attn_reduce.valid()) {
            impl->destroy();
            return false;
        }
    }

    const bool device_only = !impl->rt.caps().has_large_rebar_uma;
    const bool tight_vram  = device_only && impl->rt.caps().device_local_bytes > 0 &&
                             impl->rt.caps().device_local_bytes <= (16ULL << 30);
    const size_t max_slab = std::min<size_t>(tight_vram ? (256ULL * 1024ULL * 1024ULL) : (512ULL * 1024ULL * 1024ULL),
                                             static_cast<size_t>(impl->rt.max_buffer_alloc_bytes()));
    impl->w_arena.init(&impl->rt, std::max<size_t>(64ULL * 1024ULL * 1024ULL, max_slab), false, device_only);
    const size_t kv_slab = tight_vram ? (64ULL * 1024ULL * 1024ULL) : std::max<size_t>(32ULL * 1024ULL * 1024ULL, max_slab / 2);
    impl->kv_arena.init(&impl->rt, kv_slab, false, device_only);

    auto upload_vec = [&](const std::vector<float>& vec) -> uint64_t {
        if (vec.empty()) return 0ul;
        VkBufferRef ref = impl->w_arena.alloc_copy(vec.data(), vec.size() * sizeof(float), 256);
        return ref.valid() ? ref.bda : 0ul;
    };

    auto upload_mat = [&](DenseGqaTensorView& mat) -> bool {
        if (!mat.valid()) return false;
        const uint32_t K = mat.in_dim();
        const uint32_t N = mat.out_dim();
        if (vk_linear_supports_native(mat.type, K)) {
            VkBufferRef ref = impl->w_arena.alloc_copy(mat.host_ptr, mat.byte_size, 256);
            if (!ref.valid()) return false;
            mat.bda         = ref.bda;
            mat.vk_type     = mat.type;
            mat.has_vk_type = true;
            return true;
        }
        // Fallback repack for unsupported linear types (e.g., Q4_0/Q5_0/IQ4_NL/IQ4_XS/F16)
        const bool to_q8 = (mat.type != GgmlType::F16 && (K % 32u) == 0u);
        const GgmlType target_type = to_q8 ? GgmlType::Q8_0 : GgmlType::F32;
        const size_t src_rb = ggml_row_bytes(mat.type, K);
        const size_t dst_rb = ggml_row_bytes(target_type, K);
        std::vector<uint8_t> conv(static_cast<size_t>(N) * dst_rb);
        std::vector<float> tmp(K);
        for (uint32_t r = 0; r < N; ++r) {
            dequant_row_f32(mat.type, mat.host_ptr + static_cast<size_t>(r) * src_rb, static_cast<int32_t>(K), tmp.data());
            if (to_q8) {
                quantize_row_q8_0(tmp.data(), static_cast<int32_t>(K), conv.data() + static_cast<size_t>(r) * dst_rb);
            } else {
                std::memcpy(conv.data() + static_cast<size_t>(r) * dst_rb, tmp.data(), dst_rb);
            }
        }
        VkBufferRef ref = impl->w_arena.alloc_copy(conv.data(), conv.size(), 256);
        if (!ref.valid()) return false;
        mat.bda         = ref.bda;
        mat.vk_type     = target_type;
        mat.has_vk_type = true;
        return true;
    };

    // Upload output_norm & output LM head
    weights_.vk_output_norm_bda = upload_vec(weights_.output_norm);
    if (!upload_mat(weights_.output)) {
        if (err) *err = "Failed to upload DenseGqa output LM head to Vulkan";
        impl->destroy();
        return false;
    }

    // Upload per-layer weights & precomputed RoPE inv_freq tables
    for (int32_t il = 0; il < cfg.n_layers; ++il) {
        auto& lw = weights_.layers[static_cast<size_t>(il)];
        lw.vk_attn_norm_bda        = upload_vec(lw.attn_norm);
        lw.vk_attn_post_norm_bda   = upload_vec(lw.attn_post_norm);
        lw.vk_attn_q_norm_bda      = upload_vec(lw.attn_q_norm);
        lw.vk_attn_k_norm_bda      = upload_vec(lw.attn_k_norm);
        lw.vk_ffn_norm_bda         = upload_vec(lw.ffn_norm);
        lw.vk_ffn_post_norm_bda    = upload_vec(lw.ffn_post_norm);
        lw.vk_attn_q_bias_bda      = upload_vec(lw.attn_q_bias);
        lw.vk_attn_k_bias_bda      = upload_vec(lw.attn_k_bias);
        lw.vk_attn_v_bias_bda      = upload_vec(lw.attn_v_bias);
        lw.vk_attn_output_bias_bda = upload_vec(lw.attn_output_bias);
        lw.vk_ffn_gate_bias_bda    = upload_vec(lw.ffn_gate_bias);
        lw.vk_ffn_up_bias_bda      = upload_vec(lw.ffn_up_bias);
        lw.vk_ffn_down_bias_bda    = upload_vec(lw.ffn_down_bias);
        if (lw.has_rope) {
            lw.vk_rope_inv_freq_bda = upload_vec(cfg.layer_rope_inv_freq[static_cast<size_t>(il)]);
        }

        const bool ok =
            upload_mat(lw.attn_q) &&
            upload_mat(lw.attn_k) &&
            upload_mat(lw.attn_v) &&
            upload_mat(lw.attn_output) &&
            (!cfg.has_attn_gate || upload_mat(lw.attn_gate)) &&
            upload_mat(lw.ffn_gate) &&
            upload_mat(lw.ffn_up) &&
            upload_mat(lw.ffn_down);
        if (!ok) {
            if (err) *err = "Failed to upload DenseGqa layer " + std::to_string(il) + " weights to Vulkan (OOM)";
            impl->destroy();
            return false;
        }
    }

    // Allocate activation scratch
    const size_t Bmax  = static_cast<size_t>(cfg.max_batch);
    const size_t D     = static_cast<size_t>(cfg.d_model);
    const size_t Q     = static_cast<size_t>(cfg.q_dim());
    const size_t KV    = static_cast<size_t>(cfg.kv_dim());
    const size_t FF    = static_cast<size_t>(cfg.ffn_dim);
    const size_t maxK  = std::max({D, Q, FF});
    const size_t kVmax = static_cast<size_t>(DraftTree::kMaxNodes);

    impl->x_host   = impl->kv_arena.alloc_host_zeroed(Bmax * D * sizeof(float));
    impl->x_dev    = impl->kv_arena.is_device_only() ? impl->kv_arena.alloc_zeroed(Bmax * D * sizeof(float)) : impl->x_host;
    impl->norm_buf = impl->kv_arena.alloc_zeroed(Bmax * D * sizeof(float));
    impl->q_buf    = impl->kv_arena.alloc_zeroed(Bmax * Q * sizeof(float));
    impl->k_cur    = impl->kv_arena.alloc_zeroed(Bmax * KV * sizeof(float));
    impl->v_cur    = impl->kv_arena.alloc_zeroed(Bmax * KV * sizeof(float));
    if (cfg.has_attn_gate) {
        impl->gate_buf = impl->kv_arena.alloc_zeroed(Bmax * Q * sizeof(float));
    }
    impl->attn_out = impl->kv_arena.alloc_zeroed(Bmax * Q * sizeof(float));
    impl->proj_out = impl->kv_arena.alloc_zeroed(Bmax * D * sizeof(float));
    impl->ffn_gate = impl->kv_arena.alloc_zeroed(Bmax * FF * sizeof(float));
    impl->ffn_up   = impl->kv_arena.alloc_zeroed(Bmax * FF * sizeof(float));
    impl->q8_act_q  = impl->kv_arena.alloc_zeroed(Bmax * maxK);
    impl->q8_act_ds = impl->kv_arena.alloc_zeroed(Bmax * ((maxK + 31) / 32) * 8);

    const size_t lean_heads = kVmax * static_cast<size_t>(cfg.n_heads) * static_cast<size_t>(impl->lean_max_splits);
    impl->lean_partial_o  = impl->kv_arena.alloc_zeroed(lean_heads * static_cast<size_t>(cfg.head_dim) * sizeof(float));
    impl->lean_partial_ml = impl->kv_arena.alloc_zeroed(lean_heads * 2 * sizeof(float));

    impl->tree_mask_buf = impl->kv_arena.alloc_host_zeroed(kVmax * sizeof(uint32_t));
    impl->node_pos_buf  = impl->kv_arena.alloc_host_zeroed(kVmax * sizeof(uint32_t));
    impl->accept_buf    = impl->kv_arena.alloc_host_zeroed(kVmax * sizeof(int32_t));

    const size_t logits_bytes = kVmax * static_cast<size_t>(cfg.vocab_size) * sizeof(float);
    impl->logits_host = impl->kv_arena.alloc_host_zeroed(logits_bytes);
    impl->logits_dev  = impl->kv_arena.is_device_only() ? impl->kv_arena.alloc_zeroed(logits_bytes) : impl->logits_host;
    impl->argmax_ids  = impl->kv_arena.alloc_host_zeroed(kVmax * sizeof(uint32_t));
    impl->argmax_vals = impl->kv_arena.alloc_host_zeroed(kVmax * sizeof(float));

    // Allocate per-layer KV caches + verify staging
    impl->layers_kv.resize(static_cast<size_t>(cfg.n_layers));
    for (int32_t il = 0; il < cfg.n_layers; ++il) {
        auto& lkv = impl->layers_kv[static_cast<size_t>(il)];
        lkv.kv_capacity = cfg.kv_capacity(il);
        size_t kv_bytes = 0;
        if (impl->use_int8_kv) {
            const size_t stride_u32 = static_cast<size_t>(cfg.head_dim / 4 + 1);
            kv_bytes = static_cast<size_t>(lkv.kv_capacity) * static_cast<size_t>(cfg.n_kv_heads) * stride_u32 * 4ULL;
        } else if (impl->use_fp16_kv) {
            kv_bytes = static_cast<size_t>(lkv.kv_capacity) * KV * 2ULL;
        } else {
            kv_bytes = static_cast<size_t>(lkv.kv_capacity) * KV * 4ULL;
        }
        lkv.k_cache  = impl->kv_arena.alloc_zeroed(kv_bytes);
        lkv.v_cache  = impl->kv_arena.alloc_zeroed(kv_bytes);
        lkv.k_verify = impl->kv_arena.alloc_zeroed(kVmax * KV * sizeof(float));
        lkv.v_verify = impl->kv_arena.alloc_zeroed(kVmax * KV * sizeof(float));
        if (!lkv.k_cache.valid() || !lkv.v_cache.valid()) {
            if (err) *err = "Failed to allocate Vulkan KV cache (OOM)";
            impl->destroy();
            return false;
        }
    }

    if (opts_.prefix_cache_slots > 0) {
        impl->prefix_slots.resize(static_cast<size_t>(opts_.prefix_cache_slots));
    }

    impl->work_cb = impl->rt.alloc_command_buffer();
    impl->fence   = impl->rt.create_fence(false);
    impl->rt.release_staging_buffer();

    vk_ = std::move(impl);
    return true;
#endif
}

void DenseGqaRunner::destroy_vulkan_backend() {
    if (vk_) {
        vk_->destroy();
        vk_.reset();
    }
}

void DenseGqaRunner::reset_vulkan_kv() {
#if STRIX_HAS_VULKAN
    if (!vk_) return;
    std::vector<VkBufferRef> bufs;
    bufs.reserve(vk_->layers_kv.size() * 2);
    for (const auto& lkv : vk_->layers_kv) {
        bufs.push_back(lkv.k_cache);
        bufs.push_back(lkv.v_cache);
    }
    vk_->rt.zero_buffers(bufs.data(), bufs.size());
#endif
}

bool DenseGqaRunner::forward_tokens_vulkan(const int32_t* tokens,
                                           int32_t n_tokens,
                                           int32_t start_pos,
                                           const DraftTree* tree,
                                           float* out_logits,
                                           bool compute_logits,
                                           bool is_verify,
                                           const float* custom_embeds) {
#if !STRIX_HAS_VULKAN
    (void)tokens; (void)n_tokens; (void)start_pos; (void)tree; (void)out_logits; (void)compute_logits; (void)is_verify; (void)custom_embeds;
    return false;
#else
    if (!vk_ || (!tokens && !custom_embeds) || n_tokens <= 0 || vk_->rt.is_device_lost()) return false;
    const auto& cfg = weights_.cfg;
    const uint32_t B   = static_cast<uint32_t>(n_tokens);
    const uint32_t D   = static_cast<uint32_t>(cfg.d_model);
    const uint32_t Q   = static_cast<uint32_t>(cfg.q_dim());
    const uint32_t KV  = static_cast<uint32_t>(cfg.kv_dim());
    const uint32_t FF  = static_cast<uint32_t>(cfg.ffn_dim);
    const uint32_t nh  = static_cast<uint32_t>(cfg.n_heads);
    const uint32_t nkv = static_cast<uint32_t>(cfg.n_kv_heads);
    const uint32_t hd  = static_cast<uint32_t>(cfg.head_dim);
    const uint32_t rd  = static_cast<uint32_t>(cfg.rope_dim);
    const float attn_scale = 1.0f / std::sqrt(static_cast<float>(cfg.head_dim));

    // 1. Extract token embeddings (or copy custom multimodal embeddings) into host-visible staging buffer
    float* emb_dst = static_cast<float*>(vk_->x_host.host_ptr);
    if (custom_embeds) {
        std::memcpy(emb_dst, custom_embeds, static_cast<size_t>(B) * static_cast<size_t>(D) * sizeof(float));
    } else {
        const size_t emb_rb = ggml_row_bytes(weights_.tok_embd.type, D);
        for (uint32_t b = 0; b < B; ++b) {
            const int32_t tid = std::clamp<int32_t>(tokens[b], 0, cfg.vocab_size - 1);
            dequant_row_f32(weights_.tok_embd.type,
                            weights_.tok_embd.host_ptr + static_cast<size_t>(tid) * emb_rb,
                            static_cast<int32_t>(D),
                            emb_dst + static_cast<size_t>(b) * D);
        }
    }

    if (is_verify && tree) {
        auto* tm = static_cast<uint32_t*>(vk_->tree_mask_buf.host_ptr);
        auto* np = static_cast<uint32_t*>(vk_->node_pos_buf.host_ptr);
        int32_t pos_i32[DraftTree::kMaxNodes] = {};
        tree->fill_node_positions(start_pos, pos_i32);
        for (int32_t i = 0; i < n_tokens; ++i) {
            tm[i] = tree->ancestor_mask[i];
            np[i] = static_cast<uint32_t>(pos_i32[i]);
        }
    }

    auto& rt = vk_->rt;
    auto& kd = vk_->kd;
    VkCommandBuffer cb = vk_->work_cb;
    kd.invalidate_q8();
    rt.begin_cmd(cb, true);

    // Copy host embeddings -> device x_dev if discrete GPU
    if (vk_->x_dev.bda != vk_->x_host.bda) {
        VkBufferCopy cp{vk_->x_host.offset, vk_->x_dev.offset, static_cast<VkDeviceSize>(B) * D * sizeof(float)};
        vkCmdCopyBuffer(cb, vk_->x_host.buffer, vk_->x_dev.buffer, 1, &cp);
        rt.cmd_barrier_transfer_to_compute(cb);
    }

    auto dispatch_ops = [&](const PcDenseGqaOps& pc, uint32_t gx) {
        rt.cmd_dispatch(cb, vk_->p_ops, &pc, sizeof(pc), gx);
    };

    const bool has_dp4a = rt.caps().has_dp4a;
    const bool allow_fused_q8_d = has_dp4a && (B <= 5u) && ((D & 31u) == 0u);
    auto can_consume_fused_q8 = [&](const DenseGqaTensorView& w) -> bool {
        if (!has_dp4a || B > 5u) return false;
        const uint32_t K = w.in_dim();
        switch (w.vk_dispatch_type()) {
            case GgmlType::Q4_K:
            case GgmlType::Q5_K:
            case GgmlType::Q6_K:
            case GgmlType::Q3_K:
            case GgmlType::Q2_K:
                return (K & 255u) == 0u;
            case GgmlType::Q8_0:
                return (K & 31u) == 0u;
            default:
                return false;
        }
    };

    // Muse-Glimmer parameter-free embedding RMSNorm before Layer 0
    if (cfg.embd_rms_norm) {
        PcDenseGqaOps pc{};
        pc.a_addr = vk_->x_dev.bda;
        pc.b_addr = 0ul;
        pc.c_addr = vk_->x_dev.bda;
        pc.mode   = 0u;
        pc.p0     = D;
        pc.p1     = B;
        pc.flags  = 0u;
        pc.f0     = cfg.rms_eps;
        dispatch_ops(pc, B);
        rt.cmd_barrier_compute(cb);
    }

    // 2. Transformer layers (1 single command buffer, ZERO per-layer CPU syncs!)
    bool attn_norm_ready  = false;
    bool attn_q8_ready    = false;
    bool final_norm_ready = false;

    for (int32_t il = 0; il < cfg.n_layers; ++il) {
        const auto& lw  = weights_.layers[static_cast<size_t>(il)];
        const auto& lkv = vk_->layers_kv[static_cast<size_t>(il)];

        uint64_t attn_in_bda = vk_->x_dev.bda;
        if (cfg.norm_placement != DenseGqaNormPlacement::PostNorm) {
            if (!attn_norm_ready) {
                const bool want_q8 = allow_fused_q8_d &&
                    (can_consume_fused_q8(lw.attn_q) || can_consume_fused_q8(lw.attn_k) || can_consume_fused_q8(lw.attn_v));
                PcDenseGqaOps pc{};
                pc.a_addr = vk_->x_dev.bda;
                pc.b_addr = lw.vk_attn_norm_bda;
                pc.c_addr = vk_->norm_buf.bda;
                pc.d_addr = want_q8 ? vk_->q8_act_q.bda : 0ul;
                pc.e_addr = want_q8 ? vk_->q8_act_ds.bda : 0ul;
                pc.mode   = 0u;
                pc.p0     = D;
                pc.p1     = B;
                pc.f0     = cfg.rms_eps;
                dispatch_ops(pc, B);
                rt.cmd_barrier_compute(cb);
                attn_q8_ready = want_q8;
            }
            attn_in_bda = vk_->norm_buf.bda;
        } else {
            attn_q8_ready = false;
        }
        attn_norm_ready = false;

        // Q, K, V (+ optional muse-glimmer attn_gate) share identical input activations.
        // On PostNorm (olmo2), un-normalized residual stream has large outliers: use Direct FP32 for B==1!
        const bool direct_fp32_attn = (cfg.norm_placement == DenseGqaNormPlacement::PostNorm) && (B == 1u);
        const uint64_t aq_q  = direct_fp32_attn ? 0ul : vk_->q8_act_q.bda;
        const uint64_t aq_ds = direct_fp32_attn ? 0ul : vk_->q8_act_ds.bda;
        kd.invalidate_q8();
        auto disp_attn_lin = [&](const DenseGqaTensorView& w, uint64_t y_bda, bool reuse) {
            const uint64_t x_f32 = (attn_q8_ready && can_consume_fused_q8(w)) ? 0ul : attn_in_bda;
            kd.cmd_linear(cb, make_tensor_ref(w), x_f32, aq_q, aq_ds, y_bda, B, reuse || (x_f32 == 0ul));
        };
        disp_attn_lin(lw.attn_q, vk_->q_buf.bda, false);
        disp_attn_lin(lw.attn_k, vk_->k_cur.bda, true);
        disp_attn_lin(lw.attn_v, vk_->v_cur.bda, true);
        if (cfg.has_attn_gate) {
            disp_attn_lin(lw.attn_gate, vk_->gate_buf.bda, true);
        }
        rt.cmd_barrier_compute(cb);

        // Optional Q/K/V biases (Qwen2): when qk_norm_mode == None, fuse Q/K biases directly into Mode 2 RoPE!
        auto cmd_bias = [&](uint64_t y_bda, uint64_t b_bda, uint32_t dim) -> bool {
            if (b_bda == 0ul) return false;
            PcDenseGqaOps pc{};
            pc.a_addr = y_bda;
            pc.b_addr = b_bda;
            pc.mode   = 3u;
            pc.p0     = dim;
            pc.p1     = B;
            dispatch_ops(pc, (B * dim + 255u) / 256u);
            return true;
        };
        const bool fuse_qk_bias_into_rope = (cfg.qk_norm_mode == DenseGqaQkNormMode::None) &&
                                            (lw.vk_attn_q_bias_bda != 0ul || lw.vk_attn_k_bias_bda != 0ul);
        if (!fuse_qk_bias_into_rope) {
            bool any_bias = false;
            any_bias |= cmd_bias(vk_->q_buf.bda, lw.vk_attn_q_bias_bda, Q);
            any_bias |= cmd_bias(vk_->k_cur.bda, lw.vk_attn_k_bias_bda, KV);
            any_bias |= cmd_bias(vk_->v_cur.bda, lw.vk_attn_v_bias_bda, KV);
            if (any_bias) rt.cmd_barrier_compute(cb);
        }

        // QK-Norm BEFORE RoPE
        if (cfg.qk_norm_mode == DenseGqaQkNormMode::PerHead) {
            PcDenseGqaOps pcq{};
            pcq.a_addr = vk_->q_buf.bda;
            pcq.b_addr = lw.vk_attn_q_norm_bda;
            pcq.mode   = 1u;
            pcq.p0     = hd;
            pcq.p1     = B * nh;
            pcq.f0     = cfg.rms_eps;
            dispatch_ops(pcq, B * nh);

            PcDenseGqaOps pck = pcq;
            pck.a_addr = vk_->k_cur.bda;
            pck.b_addr = lw.vk_attn_k_norm_bda;
            pck.p1     = B * nkv;
            dispatch_ops(pck, B * nkv);
            rt.cmd_barrier_compute(cb);
        } else if (cfg.qk_norm_mode == DenseGqaQkNormMode::FullDim) {
            PcDenseGqaOps pcq{};
            pcq.a_addr = vk_->q_buf.bda;
            pcq.b_addr = lw.vk_attn_q_norm_bda;
            pcq.mode   = 1u;
            pcq.p0     = Q;
            pcq.p1     = B;
            pcq.f0     = cfg.rms_eps;
            dispatch_ops(pcq, B);

            PcDenseGqaOps pck = pcq;
            pck.a_addr = vk_->k_cur.bda;
            pck.b_addr = lw.vk_attn_k_norm_bda;
            pck.p0     = KV;
            dispatch_ops(pck, B);
            rt.cmd_barrier_compute(cb);
        }

        // RoPE (NORM or NEOX via precomputed inv_freq + mscale) + optional fused Q/K bias + Mistral3 Q temp scale
        const bool do_rope = lw.has_rope && (lw.vk_rope_inv_freq_bda != 0ul);
        const bool do_temp = (cfg.attn_temp_scale != 0.0f && cfg.attn_temp_floor_scale > 0);
        const uint64_t q_bias_fused = fuse_qk_bias_into_rope ? lw.vk_attn_q_bias_bda : 0ul;
        const uint64_t k_bias_fused = fuse_qk_bias_into_rope ? lw.vk_attn_k_bias_bda : 0ul;
        bool dispatched_rope_stage = false;
        if (do_rope || do_temp || q_bias_fused != 0ul || k_bias_fused != 0ul) {
            const uint32_t neox_bit = (cfg.rope_type == DenseGqaRopeType::Neox) ? 1u : 0u;
            const uint32_t rope_bit = do_rope ? 2u : 0u;
            const uint32_t temp_bit = do_temp ? 4u : 0u;

            if (do_rope || do_temp || q_bias_fused != 0ul) {
                PcDenseGqaOps pcq{};
                pcq.a_addr = vk_->q_buf.bda;
                pcq.b_addr = lw.vk_rope_inv_freq_bda;
                pcq.c_addr = is_verify ? vk_->node_pos_buf.bda : 0ul;
                pcq.d_addr = q_bias_fused;
                pcq.mode   = 2u;
                pcq.p0     = nh;
                pcq.p1     = hd;
                pcq.p2     = rd;
                pcq.p3     = static_cast<uint32_t>(start_pos);
                pcq.flags  = neox_bit | rope_bit | temp_bit;
                pcq.f0     = cfg.layer_rope_mscale[static_cast<size_t>(il)];
                pcq.f1     = cfg.attn_temp_scale;
                pcq.f2     = static_cast<float>(cfg.attn_temp_floor_scale);
                dispatch_ops(pcq, B * nh);
                dispatched_rope_stage = true;
            }

            if (do_rope || k_bias_fused != 0ul) {
                PcDenseGqaOps pck{};
                pck.a_addr = vk_->k_cur.bda;
                pck.b_addr = lw.vk_rope_inv_freq_bda;
                pck.c_addr = is_verify ? vk_->node_pos_buf.bda : 0ul;
                pck.d_addr = k_bias_fused;
                pck.mode   = 2u;
                pck.p0     = nkv;
                pck.p1     = hd;
                pck.p2     = rd;
                pck.p3     = static_cast<uint32_t>(start_pos);
                pck.flags  = neox_bit | rope_bit;
                pck.f0     = cfg.layer_rope_mscale[static_cast<size_t>(il)];
                dispatch_ops(pck, B * nkv);
                dispatched_rope_stage = true;
            }
        }
        // Run V bias concurrently with RoPE before the single barrier!
        if (fuse_qk_bias_into_rope && lw.vk_attn_v_bias_bda != 0ul) {
            dispatched_rope_stage |= cmd_bias(vk_->v_cur.bda, lw.vk_attn_v_bias_bda, KV);
        }
        if (dispatched_rope_stage) rt.cmd_barrier_compute(cb);

        // KV Write / Verify Staging + GQA Attention
        const uint32_t swa_win = lw.is_swa ? static_cast<uint32_t>(cfg.sliding_window) : 0u;
        const uint32_t kv_cap  = static_cast<uint32_t>(lkv.kv_capacity);
        const bool staged_swa  = (!is_verify && B > 1u && lw.is_swa);

        if (is_verify) {
            // Copy k_cur / v_cur into per-layer k_verify / v_verify F32 staging
            PcDenseGqaOps pc{};
            pc.a_addr = vk_->k_cur.bda;
            pc.b_addr = vk_->v_cur.bda;
            pc.c_addr = lkv.k_verify.bda;
            pc.d_addr = lkv.v_verify.bda;
            pc.mode   = 7u;
            pc.p0     = KV;
            pc.p1     = B;
            pc.p2     = 0u; // linear 0..B-1
            pc.p3     = 0u;
            pc.flags  = 0u; // F32
            dispatch_ops(pc, (B * KV + 255u) / 256u);
            rt.cmd_barrier_compute(cb);
        } else if (!staged_swa) {
            if (vk_->use_int8_kv) {
                PcDenseGqaOps pc{};
                pc.a_addr = vk_->k_cur.bda;
                pc.b_addr = vk_->v_cur.bda;
                pc.c_addr = lkv.k_cache.bda;
                pc.d_addr = lkv.v_cache.bda;
                pc.mode   = 10u;
                pc.p0     = nkv;
                pc.p1     = hd;
                pc.p2     = kv_cap;
                pc.p3     = static_cast<uint32_t>(start_pos);
                dispatch_ops(pc, B * nkv);
            } else {
                PcDenseGqaOps pc{};
                pc.a_addr = vk_->k_cur.bda;
                pc.b_addr = vk_->v_cur.bda;
                pc.c_addr = lkv.k_cache.bda;
                pc.d_addr = lkv.v_cache.bda;
                pc.mode   = 7u;
                pc.p0     = KV;
                pc.p1     = B;
                pc.p2     = kv_cap;
                pc.p3     = static_cast<uint32_t>(start_pos);
                pc.flags  = vk_->use_fp16_kv ? 1u : 0u;
                dispatch_ops(pc, (B * KV + 255u) / 256u);
            }
            rt.cmd_barrier_compute(cb);
        }

        // Dispatch GQA Attention
        if (vk_->use_int8_kv) {
            if (is_verify && tree) {
                // Check if linear chain vs branching tree
                bool is_chain = true;
                for (uint32_t i = 0; i < B; ++i) {
                    if (tree->ancestor_mask[i] != ((1u << (i + 1u)) - 1u) ||
                        tree->depth[i] != static_cast<int32_t>(i)) {
                        is_chain = false;
                        break;
                    }
                }
                if (is_chain) {
                    PcDenseGqaOps pc{};
                    pc.a_addr = vk_->q_buf.bda;
                    pc.b_addr = lkv.k_cache.bda;
                    pc.c_addr = lkv.v_cache.bda;
                    pc.d_addr = vk_->attn_out.bda;
                    pc.e_addr = lkv.k_verify.bda;
                    pc.f_addr = lkv.v_verify.bda;
                    pc.mode   = 11u;
                    pc.p0     = (nh << 16u) | nkv;
                    pc.p1     = (hd << 16u) | B;
                    pc.p2     = swa_win;
                    pc.p3     = static_cast<uint32_t>(start_pos);
                    pc.flags  = 1u;
                    pc.f0     = attn_scale;
                    pc.f1     = static_cast<float>(kv_cap);
                    dispatch_ops(pc, B * nh);
                } else {
                    for (uint32_t ni = 0; ni < B; ++ni) {
                        PcDenseGqaOps pc{};
                        pc.a_addr = vk_->q_buf.bda + static_cast<uint64_t>(ni) * Q * sizeof(float);
                        pc.b_addr = lkv.k_cache.bda;
                        pc.c_addr = lkv.v_cache.bda;
                        pc.d_addr = vk_->attn_out.bda + static_cast<uint64_t>(ni) * Q * sizeof(float);
                        pc.e_addr = lkv.k_verify.bda;
                        pc.f_addr = lkv.v_verify.bda;
                        pc.mode   = 11u;
                        pc.p0     = (nh << 16u) | nkv;
                        pc.p1     = (hd << 16u) | 1u;
                        pc.p2     = swa_win;
                        pc.p3     = static_cast<uint32_t>(start_pos);
                        pc.flags  = 3u | (tree->ancestor_mask[ni] << 16u);
                        pc.f0     = attn_scale;
                        pc.f1     = static_cast<float>(kv_cap);
                        pc.f2     = static_cast<float>(tree->depth[ni]);
                        dispatch_ops(pc, nh);
                    }
                }
            } else {
                PcDenseGqaOps pc{};
                pc.a_addr = vk_->q_buf.bda;
                pc.b_addr = lkv.k_cache.bda;
                pc.c_addr = lkv.v_cache.bda;
                pc.d_addr = vk_->attn_out.bda;
                pc.e_addr = staged_swa ? vk_->k_cur.bda : 0ul;
                pc.f_addr = staged_swa ? vk_->v_cur.bda : 0ul;
                pc.mode   = 11u;
                pc.p0     = (nh << 16u) | nkv;
                pc.p1     = (hd << 16u) | B;
                pc.p2     = swa_win;
                pc.p3     = static_cast<uint32_t>(start_pos);
                pc.flags  = staged_swa ? 1u : 0u;
                pc.f0     = attn_scale;
                pc.f1     = static_cast<float>(kv_cap);
                dispatch_ops(pc, B * nh);
            }
        } else if (!is_verify && B > 1u) {
            // Batched Tiled Flash-Prefill (`gemma4_attn_flash.comp`, 8x KV reuse in LDS)
            PcGemma4AttnLean pc{};
            pc.q_addr         = vk_->q_buf.bda;
            pc.k_cache_addr   = lkv.k_cache.bda;
            pc.v_cache_addr   = lkv.v_cache.bda;
            pc.k_verify_addr  = staged_swa ? vk_->k_cur.bda : 0ul;
            pc.v_verify_addr  = staged_swa ? vk_->v_cur.bda : 0ul;
            pc.out_addr       = vk_->attn_out.bda;
            pc.n_heads        = nh;
            pc.n_kv_heads     = nkv;
            pc.head_dim       = hd;
            pc.base_pos       = static_cast<uint32_t>(start_pos);
            pc.batch          = B;
            pc.sliding_window = swa_win;
            pc.flags          = staged_swa ? 8u : 0u;
            pc.n_splits       = 1u;
            pc.attn_scale     = attn_scale;
            pc.softcap        = 0.0f;
            rt.cmd_dispatch(cb, vk_->p_attn_flash, &pc, sizeof(pc), (B + 7u) / 8u, nh, 1u);
        } else {
            // Decode (B=1) or Speculative DraftTree Verify (B<=16): LeanAttention Stream-K
            const uint32_t eff_kv = lw.is_swa
                ? std::min<uint32_t>(swa_win, static_cast<uint32_t>(start_pos) + 1u)
                : (static_cast<uint32_t>(start_pos) + 1u);
            uint32_t n_splits = 1u;
            if (!is_verify && eff_kv >= 512u) {
                n_splits = std::min<uint32_t>(static_cast<uint32_t>(vk_->lean_max_splits), std::max<uint32_t>(2u, eff_kv / 256u));
            }
            PcGemma4AttnLean pc{};
            pc.q_addr          = vk_->q_buf.bda;
            pc.k_cache_addr    = lkv.k_cache.bda;
            pc.v_cache_addr    = lkv.v_cache.bda;
            pc.k_verify_addr   = is_verify ? lkv.k_verify.bda : 0ul;
            pc.v_verify_addr   = is_verify ? lkv.v_verify.bda : 0ul;
            pc.out_addr        = (n_splits > 1u) ? vk_->lean_partial_o.bda : vk_->attn_out.bda;
            pc.partial_ml_addr = (n_splits > 1u) ? vk_->lean_partial_ml.bda : 0ul;
            pc.tree_mask_addr  = is_verify ? vk_->tree_mask_buf.bda : 0ul;
            pc.node_pos_addr   = is_verify ? vk_->node_pos_buf.bda : 0ul;
            pc.n_heads         = nh;
            pc.n_kv_heads      = nkv;
            pc.head_dim        = hd;
            pc.base_pos        = static_cast<uint32_t>(start_pos);
            pc.batch           = B;
            pc.sliding_window  = swa_win;
            pc.flags           = is_verify ? 1u : 0u;
            pc.n_splits        = n_splits;
            pc.attn_scale      = attn_scale;
            pc.softcap         = 0.0f;
            rt.cmd_dispatch(cb, vk_->p_attn_lean, &pc, sizeof(pc), B * nh * n_splits, 1u, 1u);
            if (n_splits > 1u) {
                rt.cmd_barrier_compute(cb);
                PcGemma4AttnReduce pcr{};
                pcr.partial_o_addr  = vk_->lean_partial_o.bda;
                pcr.partial_ml_addr = vk_->lean_partial_ml.bda;
                pcr.out_addr        = vk_->attn_out.bda;
                pcr.total_heads     = B * nh;
                pcr.head_dim        = hd;
                pcr.n_splits        = n_splits;
                rt.cmd_dispatch(cb, vk_->p_attn_reduce, &pcr, sizeof(pcr), B * nh, 1u, 1u);
            }
        }
        rt.cmd_barrier_compute(cb);

        // Deferred race-free ring KV write for staged SWA prefill (write trailing min(B, kv_cap) tokens!)
        if (staged_swa) {
            const uint32_t write_n = std::min<uint32_t>(B, kv_cap);
            const uint32_t b_off   = B - write_n;
            const uint64_t byte_off = static_cast<uint64_t>(b_off) * KV * sizeof(float);
            if (vk_->use_int8_kv) {
                PcDenseGqaOps pc{};
                pc.a_addr = vk_->k_cur.bda + byte_off;
                pc.b_addr = vk_->v_cur.bda + byte_off;
                pc.c_addr = lkv.k_cache.bda;
                pc.d_addr = lkv.v_cache.bda;
                pc.mode   = 10u;
                pc.p0     = nkv;
                pc.p1     = hd;
                pc.p2     = kv_cap;
                pc.p3     = static_cast<uint32_t>(start_pos) + b_off;
                dispatch_ops(pc, write_n * nkv);
            } else {
                PcDenseGqaOps pc{};
                pc.a_addr = vk_->k_cur.bda + byte_off;
                pc.b_addr = vk_->v_cur.bda + byte_off;
                pc.c_addr = lkv.k_cache.bda;
                pc.d_addr = lkv.v_cache.bda;
                pc.mode   = 7u;
                pc.p0     = KV;
                pc.p1     = write_n;
                pc.p2     = kv_cap;
                pc.p3     = static_cast<uint32_t>(start_pos) + b_off;
                pc.flags  = vk_->use_fp16_kv ? 1u : 0u;
                dispatch_ops(pc, (write_n * KV + 255u) / 256u);
            }
            rt.cmd_barrier_compute(cb);
        }

        // Muse-Glimmer attention output sigmoid gate BEFORE o_proj
        if (cfg.has_attn_gate) {
            PcDenseGqaOps pc{};
            pc.a_addr = vk_->attn_out.bda;
            pc.b_addr = vk_->gate_buf.bda;
            pc.mode   = 6u;
            pc.p0     = B * Q;
            dispatch_ops(pc, (B * Q + 255u) / 256u);
            rt.cmd_barrier_compute(cb);
        }

        // O projection + optional bias + residual + fused FFN RMSNorm + Q8_1 (PreNorm fast path)
        kd.invalidate_q8();
        kd.cmd_linear(cb, make_tensor_ref(lw.attn_output), vk_->attn_out.bda, vk_->q8_act_q.bda, vk_->q8_act_ds.bda, vk_->proj_out.bda, B, false);
        rt.cmd_barrier_compute(cb);
        if (cmd_bias(vk_->proj_out.bda, lw.vk_attn_output_bias_bda, D)) rt.cmd_barrier_compute(cb);

        uint64_t ffn_in_bda = vk_->x_dev.bda;
        bool ffn_q8_ready = false;
        if (cfg.norm_placement == DenseGqaNormPlacement::PreNorm) {
            const bool want_q8 = allow_fused_q8_d &&
                (can_consume_fused_q8(lw.ffn_gate) || can_consume_fused_q8(lw.ffn_up));
            PcDenseGqaOps pc{};
            pc.a_addr = vk_->x_dev.bda;
            pc.b_addr = vk_->proj_out.bda;
            pc.c_addr = lw.vk_ffn_norm_bda;
            pc.d_addr = vk_->norm_buf.bda;
            pc.e_addr = want_q8 ? vk_->q8_act_q.bda : 0ul;
            pc.f_addr = want_q8 ? vk_->q8_act_ds.bda : 0ul;
            pc.mode   = 12u;
            pc.p0     = D;
            pc.p1     = B;
            pc.f0     = cfg.rms_eps;
            dispatch_ops(pc, B);
            rt.cmd_barrier_compute(cb);
            ffn_in_bda   = vk_->norm_buf.bda;
            ffn_q8_ready = want_q8;
        } else {
            PcDenseGqaOps pc{};
            pc.a_addr = vk_->proj_out.bda;
            pc.b_addr = lw.vk_attn_post_norm_bda;
            pc.c_addr = vk_->x_dev.bda;
            pc.mode   = 0u;
            pc.p0     = D;
            pc.p1     = B;
            pc.flags  = 1u; // += residual
            pc.f0     = cfg.post_norm_eps;
            dispatch_ops(pc, B);
            rt.cmd_barrier_compute(cb);

            if (cfg.norm_placement == DenseGqaNormPlacement::PreAndPostNorm) {
                const bool want_q8 = allow_fused_q8_d &&
                    (can_consume_fused_q8(lw.ffn_gate) || can_consume_fused_q8(lw.ffn_up));
                PcDenseGqaOps pcn{};
                pcn.a_addr = vk_->x_dev.bda;
                pcn.b_addr = lw.vk_ffn_norm_bda;
                pcn.c_addr = vk_->norm_buf.bda;
                pcn.d_addr = want_q8 ? vk_->q8_act_q.bda : 0ul;
                pcn.e_addr = want_q8 ? vk_->q8_act_ds.bda : 0ul;
                pcn.mode   = 0u;
                pcn.p0     = D;
                pcn.p1     = B;
                pcn.f0     = cfg.rms_eps;
                dispatch_ops(pcn, B);
                rt.cmd_barrier_compute(cb);
                ffn_in_bda   = vk_->norm_buf.bda;
                ffn_q8_ready = want_q8;
            }
        }

        // FFN Gate + Up (Direct FP32 on PostNorm B==1 for outlier safety; fused Q8_1 otherwise)
        const bool direct_fp32_ffn = (cfg.norm_placement == DenseGqaNormPlacement::PostNorm) && (B == 1u);
        const uint64_t fq_q  = direct_fp32_ffn ? 0ul : vk_->q8_act_q.bda;
        const uint64_t fq_ds = direct_fp32_ffn ? 0ul : vk_->q8_act_ds.bda;
        kd.invalidate_q8();
        {
            const uint64_t xg_f32 = (ffn_q8_ready && can_consume_fused_q8(lw.ffn_gate)) ? 0ul : ffn_in_bda;
            const uint64_t xu_f32 = (ffn_q8_ready && can_consume_fused_q8(lw.ffn_up))   ? 0ul : ffn_in_bda;
            kd.cmd_linear(cb, make_tensor_ref(lw.ffn_gate), xg_f32, fq_q, fq_ds, vk_->ffn_gate.bda, B, xg_f32 == 0ul);
            kd.cmd_linear(cb, make_tensor_ref(lw.ffn_up),   xu_f32, fq_q, fq_ds, vk_->ffn_up.bda,   B, true);
        }
        rt.cmd_barrier_compute(cb);

        bool any_ff_bias = false;
        any_ff_bias |= cmd_bias(vk_->ffn_gate.bda, lw.vk_ffn_gate_bias_bda, FF);
        any_ff_bias |= cmd_bias(vk_->ffn_up.bda,   lw.vk_ffn_up_bias_bda,   FF);
        if (any_ff_bias) rt.cmd_barrier_compute(cb);

        // In-place SwiGLU into ffn_gate (+ fused Q8_1 quantize for ffn_down when B <= 5!)
        const uint32_t total_ff = B * FF;
        const bool fuse_swiglu_q8 = has_dp4a && (B <= 5u) && ((total_ff & 31u) == 0u) && can_consume_fused_q8(lw.ffn_down);
        {
            PcDenseGqaOps pc{};
            pc.a_addr = vk_->ffn_gate.bda;
            pc.b_addr = vk_->ffn_up.bda;
            pc.c_addr = vk_->ffn_gate.bda; // in-place!
            pc.d_addr = fuse_swiglu_q8 ? vk_->q8_act_q.bda : 0ul;
            pc.e_addr = fuse_swiglu_q8 ? vk_->q8_act_ds.bda : 0ul;
            pc.mode   = 4u;
            pc.p0     = total_ff;
            const uint32_t gx = fuse_swiglu_q8 ? (((total_ff >> 5u) + 31u) >> 5u) : ((total_ff + 255u) / 256u);
            dispatch_ops(pc, gx);
            rt.cmd_barrier_compute(cb);
        }

        kd.invalidate_q8();
        kd.cmd_linear(cb, make_tensor_ref(lw.ffn_down),
                      fuse_swiglu_q8 ? 0ul : vk_->ffn_gate.bda,
                      vk_->q8_act_q.bda, vk_->q8_act_ds.bda, vk_->proj_out.bda, B, fuse_swiglu_q8);
        rt.cmd_barrier_compute(cb);
        if (cmd_bias(vk_->proj_out.bda, lw.vk_ffn_down_bias_bda, D)) rt.cmd_barrier_compute(cb);

        if (cfg.norm_placement == DenseGqaNormPlacement::PreNorm) {
            if (il + 1 < cfg.n_layers) {
                const auto& next_lw = weights_.layers[static_cast<size_t>(il + 1)];
                const bool want_q8 = allow_fused_q8_d &&
                    (can_consume_fused_q8(next_lw.attn_q) || can_consume_fused_q8(next_lw.attn_k) || can_consume_fused_q8(next_lw.attn_v));
                PcDenseGqaOps pc{};
                pc.a_addr = vk_->x_dev.bda;
                pc.b_addr = vk_->proj_out.bda;
                pc.c_addr = next_lw.vk_attn_norm_bda;
                pc.d_addr = vk_->norm_buf.bda;
                pc.e_addr = want_q8 ? vk_->q8_act_q.bda : 0ul;
                pc.f_addr = want_q8 ? vk_->q8_act_ds.bda : 0ul;
                pc.mode   = 12u;
                pc.p0     = D;
                pc.p1     = B;
                pc.f0     = cfg.rms_eps;
                dispatch_ops(pc, B);
                attn_norm_ready = true;
                attn_q8_ready   = want_q8;
            } else if (compute_logits && (is_verify || B == 1u)) {
                PcDenseGqaOps pc{};
                pc.a_addr = vk_->x_dev.bda;
                pc.b_addr = vk_->proj_out.bda;
                pc.c_addr = weights_.vk_output_norm_bda;
                pc.d_addr = vk_->norm_buf.bda;
                pc.mode   = 12u;
                pc.p0     = D;
                pc.p1     = B;
                pc.f0     = cfg.rms_eps;
                dispatch_ops(pc, B);
                final_norm_ready = true;
            } else {
                PcDenseGqaOps pc{};
                pc.a_addr = vk_->x_dev.bda;
                pc.b_addr = vk_->proj_out.bda;
                pc.mode   = 5u;
                pc.p0     = B * D;
                dispatch_ops(pc, (B * D + 255u) / 256u);
            }
        } else {
            PcDenseGqaOps pc{};
            pc.a_addr = vk_->proj_out.bda;
            pc.b_addr = lw.vk_ffn_post_norm_bda;
            pc.c_addr = vk_->x_dev.bda;
            pc.mode   = 0u;
            pc.p0     = D;
            pc.p1     = B;
            pc.flags  = 1u; // += residual
            pc.f0     = cfg.post_norm_eps;
            dispatch_ops(pc, B);
        }
        rt.cmd_barrier_compute(cb);

        // Flush command buffer periodically during large prefills (B >= 64) so 24B-32B models
        // never trigger Linux RADV (10s) or Windows WDDM (2s) GPU TDR timeouts.
        // Decode (B == 1) and speculative verify (B <= 16) stay strictly 1-CB with zero extra submits.
        if (B >= 64u && (il + 1 < cfg.n_layers)) {
            const int32_t chunk_layers = (B >= 256u) ? 4 : 8;
            if (((il + 1) % chunk_layers) == 0) {
                rt.end_cmd(cb);
                rt.submit_and_wait(cb, vk_->fence);
                if (rt.is_device_lost()) return false;
                rt.begin_cmd(cb, true);
            }
        }
    }

    // 3. Final output_norm + LM head + logit scale/softcap + GPU ArgMax
    const uint32_t n_logit_rows = is_verify ? B : 1u;
    if (compute_logits) {
        if (!final_norm_ready) {
            const uint64_t x_last_bda = vk_->x_dev.bda + (is_verify ? 0ULL : (static_cast<uint64_t>(B - 1u) * D * sizeof(float)));
            PcDenseGqaOps pc{};
            pc.a_addr = x_last_bda;
            pc.b_addr = weights_.vk_output_norm_bda;
            pc.c_addr = vk_->norm_buf.bda;
            pc.mode   = 0u;
            pc.p0     = D;
            pc.p1     = n_logit_rows;
            pc.f0     = cfg.rms_eps;
            dispatch_ops(pc, n_logit_rows);
            rt.cmd_barrier_compute(cb);
        }

        // Use Direct FP32 on PostNorm B==1 LM head (olmo2 large norm scales); PreNorm/PreAndPostNorm use fast DP4A
        const bool direct_fp32_lm = (cfg.norm_placement == DenseGqaNormPlacement::PostNorm) && (n_logit_rows == 1u);
        kd.invalidate_q8();
        kd.cmd_linear(cb, make_tensor_ref(weights_.output),
                      vk_->norm_buf.bda,
                      direct_fp32_lm ? 0ul : vk_->q8_act_q.bda,
                      direct_fp32_lm ? 0ul : vk_->q8_act_ds.bda,
                      vk_->logits_dev.bda, n_logit_rows, false);
        rt.cmd_barrier_compute(cb);

        if (cfg.logit_scale != 1.0f || cfg.final_logit_softcap > 0.0f) {
            const uint32_t total_l = n_logit_rows * static_cast<uint32_t>(cfg.vocab_size);
            PcDenseGqaOps pc{};
            pc.a_addr = vk_->logits_dev.bda;
            pc.mode   = 9u;
            pc.p0     = total_l;
            pc.f0     = cfg.logit_scale;
            pc.f1     = cfg.final_logit_softcap;
            dispatch_ops(pc, (total_l + 255u) / 256u);
            rt.cmd_barrier_compute(cb);
        }

        {
            PcArgmax pca{vk_->logits_dev.bda, vk_->argmax_ids.bda, vk_->argmax_vals.bda,
                         static_cast<uint32_t>(cfg.vocab_size), n_logit_rows};
            rt.cmd_dispatch(cb, vk_->p_argmax, &pca, sizeof(pca), n_logit_rows, 1u, 1u);
        }

        const bool need_host_logits = is_verify || (out_logits != nullptr);
        if (need_host_logits && vk_->logits_dev.bda != vk_->logits_host.bda) {
            rt.cmd_barrier_compute(cb);
            VkBufferCopy cp{vk_->logits_dev.offset, vk_->logits_host.offset,
                            static_cast<VkDeviceSize>(n_logit_rows) * static_cast<VkDeviceSize>(cfg.vocab_size) * sizeof(float)};
            vkCmdCopyBuffer(cb, vk_->logits_dev.buffer, vk_->logits_host.buffer, 1, &cp);
        }
        rt.cmd_barrier_host_read(cb);
    }

    rt.end_cmd(cb);
    rt.submit_and_wait(cb, vk_->fence);
    if (rt.is_device_lost()) return false;

    if (compute_logits) {
        const auto* arg_ids = static_cast<const uint32_t*>(vk_->argmax_ids.host_ptr);
        if (is_verify) {
            for (uint32_t r = 0; r < n_logit_rows; ++r) {
                verify_argmax_[r] = static_cast<int32_t>(arg_ids[r]);
            }
            const size_t bytes = static_cast<size_t>(n_logit_rows) * static_cast<size_t>(cfg.vocab_size) * sizeof(float);
            std::memcpy(verify_logits_.data(), vk_->logits_host.host_ptr, bytes);
        } else {
            verify_argmax_[0] = static_cast<int32_t>(arg_ids[0]);
            if (out_logits) {
                std::memcpy(out_logits, vk_->logits_host.host_ptr, static_cast<size_t>(cfg.vocab_size) * sizeof(float));
            }
        }
    }

    if (!is_verify && (start_pos + n_tokens) > cur_pos_) {
        cur_pos_ = start_pos + n_tokens;
    }
    return true;
#endif
}

bool DenseGqaRunner::commit_verify_path_vulkan(const int32_t* accept_nodes,
                                               int32_t n_accept,
                                               int32_t start_pos) {
#if !STRIX_HAS_VULKAN
    (void)accept_nodes; (void)n_accept; (void)start_pos;
    return false;
#else
    if (!vk_ || !accept_nodes || n_accept <= 0 || vk_->rt.is_device_lost()) return false;
    const auto& cfg = weights_.cfg;
    const uint32_t KV  = static_cast<uint32_t>(cfg.kv_dim());
    const uint32_t nkv = static_cast<uint32_t>(cfg.n_kv_heads);
    const uint32_t hd  = static_cast<uint32_t>(cfg.head_dim);
    const uint32_t na  = static_cast<uint32_t>(n_accept);

    std::memcpy(vk_->accept_buf.host_ptr, accept_nodes, static_cast<size_t>(n_accept) * sizeof(int32_t));

    auto& rt = vk_->rt;
    VkCommandBuffer cb = vk_->work_cb;
    rt.begin_cmd(cb, true);
    for (int32_t il = 0; il < cfg.n_layers; ++il) {
        const auto& lkv = vk_->layers_kv[static_cast<size_t>(il)];
        if (vk_->use_int8_kv) {
            PcDenseGqaOps pc{};
            pc.a_addr = lkv.k_verify.bda;
            pc.b_addr = lkv.v_verify.bda;
            pc.c_addr = lkv.k_cache.bda;
            pc.d_addr = lkv.v_cache.bda;
            pc.e_addr = vk_->accept_buf.bda;
            pc.mode   = 10u;
            pc.p0     = nkv;
            pc.p1     = hd;
            pc.p2     = static_cast<uint32_t>(lkv.kv_capacity);
            pc.p3     = static_cast<uint32_t>(start_pos);
            rt.cmd_dispatch(cb, vk_->p_ops, &pc, sizeof(pc), na * nkv);
        } else {
            PcDenseGqaOps pc{};
            pc.a_addr = lkv.k_verify.bda;
            pc.b_addr = lkv.v_verify.bda;
            pc.c_addr = lkv.k_cache.bda;
            pc.d_addr = lkv.v_cache.bda;
            pc.e_addr = vk_->accept_buf.bda;
            pc.mode   = 8u;
            pc.p0     = KV;
            pc.p1     = na;
            pc.p2     = static_cast<uint32_t>(lkv.kv_capacity);
            pc.p3     = static_cast<uint32_t>(start_pos);
            pc.flags  = vk_->use_fp16_kv ? 1u : 0u;
            rt.cmd_dispatch(cb, vk_->p_ops, &pc, sizeof(pc), (na * KV + 255u) / 256u);
        }
    }
    rt.cmd_barrier_compute(cb);
    rt.end_cmd(cb);
    rt.submit_and_wait(cb, vk_->fence);
    return !rt.is_device_lost();
#endif
}

// ============================================================================
// Public Forward / Verify / Commit API
// ============================================================================

bool DenseGqaRunner::prefill(const int32_t* tokens,
                             int32_t n_tokens,
                             int32_t start_pos,
                             float* out_logits,
                             bool compute_logits) {
    if (!initialized_ || !tokens || n_tokens <= 0) return false;
    const auto& cfg = weights_.cfg;
    if (start_pos < 0 || start_pos + n_tokens > cfg.max_seq_len) return false;

#if STRIX_HAS_METAL
    if (mtl_active_ && mtl_) {
        const bool ok = mtl_->prefill(tokens, n_tokens, start_pos, out_logits, compute_logits);
        if (ok && (start_pos + n_tokens) > cur_pos_) cur_pos_ = start_pos + n_tokens;
        return ok;
    }
#endif

    const int32_t chunk_max = std::max<int32_t>(1, cfg.max_batch);
    int32_t done = 0;
    while (done < n_tokens) {
        const int32_t nb = std::min<int32_t>(chunk_max, n_tokens - done);
        const bool is_last = (done + nb == n_tokens);
        const bool need_log = is_last && compute_logits;
        const bool ok = vk_active_
            ? forward_tokens_vulkan(tokens + done, nb, start_pos + done, nullptr, is_last ? out_logits : nullptr, need_log, false)
            : forward_tokens_cpu(tokens + done, nb, start_pos + done, nullptr, is_last ? out_logits : nullptr, need_log, false);
        if (!ok) return false;
        done += nb;
    }
    return true;
}

bool DenseGqaRunner::encode_image_tokens(const float* embeds,
                                         int32_t n_tokens,
                                         int32_t start_pos,
                                         std::string* err) {
    if (!initialized_ || !embeds || n_tokens <= 0) {
        if (err) *err = "DenseGqaRunner::encode_image_tokens invalid arguments or uninitialized runner";
        return false;
    }
    const auto& cfg = weights_.cfg;
    if (start_pos < 0 || start_pos + n_tokens > cfg.max_seq_len) {
        if (err) *err = "Multimodal soft tokens exceed DenseGqa max_seq_len";
        return false;
    }

#if STRIX_HAS_METAL
    if (mtl_active_ && mtl_) {
        const bool ok = mtl_->prefill_embeds(embeds, n_tokens, start_pos, nullptr, false);
        if (ok && (start_pos + n_tokens) > cur_pos_) cur_pos_ = start_pos + n_tokens;
        if (!ok && err) *err = "Metal DenseGqa prefill_embeds failed";
        return ok;
    }
#endif

    const int32_t chunk_max = std::max<int32_t>(1, cfg.max_batch);
    const size_t D = static_cast<size_t>(cfg.d_model);
    int32_t done = 0;
    while (done < n_tokens) {
        const int32_t nb = std::min<int32_t>(chunk_max, n_tokens - done);
        const float* chunk_ptr = embeds + static_cast<size_t>(done) * D;
        const bool ok = vk_active_
            ? forward_tokens_vulkan(nullptr, nb, start_pos + done, nullptr, nullptr, false, false, chunk_ptr)
            : forward_tokens_cpu(nullptr, nb, start_pos + done, nullptr, nullptr, false, false, chunk_ptr);
        if (!ok) {
            if (err) *err = "DenseGqa multimodal soft-token prefill failed";
            return false;
        }
        done += nb;
    }
    return true;
}

int32_t DenseGqaRunner::generate_continuation(const int32_t* prompt_tokens,
                                              int32_t n_prompt,
                                              const strix_gen_params_t& gen_params,
                                              strix_token_cb_t callback,
                                              void* user_data,
                                              strix_metrics_t* out_metrics,
                                              const LogprobConfig* lp_cfg,
                                              TokenLogprobCallback lp_cb,
                                              void* lp_ud) {
    if (!initialized_ || !prompt_tokens || n_prompt <= 0) return -1;
    const auto& cfg = weights_.cfg;
    const int32_t start_pos = cur_pos_;
    if (start_pos < 0 || start_pos + n_prompt >= cfg.max_seq_len) return -1;

    using Clock = std::chrono::steady_clock;
    const auto t_prefill_start = Clock::now();

    last_spec_rounds_   = 0;
    last_spec_drafted_  = 0;
    last_spec_accepted_ = 0;

    const bool has_grammar = (grammar_ != nullptr);
    grammar_state_ = has_grammar ? grammar_->initial_state() : GrammarConstraint::kInvalidState;
    if (drafter_) drafter_->set_grammar(grammar_, grammar_state_);

    const bool want_lp = (lp_cfg && lp_cfg->enabled && lp_cb != nullptr);
    const bool need_prefill_logits = want_lp || has_grammar || (gen_params.temperature > 0.0f);
    std::vector<float> step_logits;
    if (need_prefill_logits || !vk_active_) {
        step_logits.resize(static_cast<size_t>(cfg.vocab_size));
    }

    if (!prefill(prompt_tokens, n_prompt, start_pos,
                 step_logits.empty() ? nullptr : step_logits.data(), true)) {
        return -1;
    }

    const auto t_prefill_end = Clock::now();
    const double prefill_ms = std::chrono::duration<double, std::milli>(t_prefill_end - t_prefill_start).count();

    uint64_t rng = (gen_params.seed != 0ULL) ? gen_params.seed : 42ULL;
    const int32_t max_new = std::max<int32_t>(0, gen_params.max_tokens);
    int32_t generated = 0;

    auto emit_token = [&](int32_t tok, const float* logits_for_tok) -> bool {
        if (tokenizer_.is_stop_token(tok)) return false;
        if (want_lp && logits_for_tok) {
            TokenLogprobRecord rec{};
            if (compute_token_logprobs(logits_for_tok, cfg.vocab_size, tok, lp_cfg->top_logprobs, &rec)) {
                lp_cb(rec, lp_ud);
            }
        }
        ++generated;
        if (callback) {
            const std::string piece = tokenizer_.decode_token(tok, false);
            if (callback(tok, piece.c_str(), user_data) != 0) return false;
        }
        return true;
    };

    const auto t_decode_start = Clock::now();
    const bool need_decode_logits = want_lp || has_grammar || (gen_params.temperature > 0.0f);

    if (max_new > 0) {
        if (has_grammar && !step_logits.empty() && grammar_state_ != GrammarConstraint::kInvalidState) {
            (void)grammar_->apply_mask_f32(grammar_state_, step_logits.data(), cfg.vocab_size);
        }
        int32_t next_tok = (gen_params.temperature <= 0.0f && vk_active_ && step_logits.empty() && !has_grammar)
            ? verify_argmax_[0]
            : sample_token_from_logits(step_logits.data(), cfg.vocab_size, gen_params, &rng);
        if (has_grammar && grammar_state_ != GrammarConstraint::kInvalidState) {
            const uint64_t ns = grammar_->advance(grammar_state_, next_tok);
            if (ns != GrammarConstraint::kInvalidState) grammar_state_ = ns;
        }

        bool keep_going = emit_token(next_tok, step_logits.empty() ? nullptr : step_logits.data());
        int32_t pos = start_pos + n_prompt;
        int32_t cur_tok = next_tok;

        while (keep_going && generated < max_new && pos < cfg.max_seq_len) {
            float* lg_ptr = (need_decode_logits && !step_logits.empty()) ? step_logits.data() : nullptr;
            const int32_t greedy_t = forward_single(cur_tok, pos, lg_ptr, true);
            if (greedy_t < 0) return -1;
            ++pos;
            if (has_grammar && lg_ptr && grammar_state_ != GrammarConstraint::kInvalidState) {
                (void)grammar_->apply_mask_f32(grammar_state_, lg_ptr, cfg.vocab_size);
            }
            cur_tok = (gen_params.temperature <= 0.0f && !has_grammar)
                ? greedy_t
                : sample_token_from_logits(lg_ptr, cfg.vocab_size, gen_params, &rng);
            if (has_grammar && grammar_state_ != GrammarConstraint::kInvalidState) {
                const uint64_t ns = grammar_->advance(grammar_state_, cur_tok);
                if (ns != GrammarConstraint::kInvalidState) grammar_state_ = ns;
            }
            keep_going = emit_token(cur_tok, lg_ptr);
        }
    }

    const auto t_decode_end = Clock::now();
    const double decode_ms = std::chrono::duration<double, std::milli>(t_decode_end - t_decode_start).count();

    if (out_metrics) {
        out_metrics->prompt_tokens       = start_pos + n_prompt;
        out_metrics->generated_tokens    = generated;
        out_metrics->prefill_ms          = prefill_ms;
        out_metrics->decode_ms           = decode_ms;
        out_metrics->prefill_tok_per_sec = (prefill_ms > 0.0) ? (static_cast<double>(n_prompt) * 1000.0 / prefill_ms) : 0.0;
        out_metrics->decode_tok_per_sec  = (decode_ms > 0.0 && generated > 1)
            ? (static_cast<double>(generated - 1) * 1000.0 / decode_ms) : 0.0;
    }
    return generated;
}

int32_t DenseGqaRunner::forward_single(int32_t token_id,
                                       int32_t pos,
                                       float* out_logits,
                                       bool compute_logits) {
    if (!initialized_ || pos < 0 || pos >= weights_.cfg.max_seq_len) return -1;

#if STRIX_HAS_METAL
    if (mtl_active_ && mtl_) {
        const int32_t tok = mtl_->forward_single(token_id, pos, out_logits, compute_logits);
        if (tok >= 0 && (pos + 1) > cur_pos_) cur_pos_ = pos + 1;
        return tok;
    }
#endif

    if (vk_active_) {
        if (!forward_tokens_vulkan(&token_id, 1, pos, nullptr, out_logits, compute_logits, false)) {
            return -1;
        }
        return compute_logits ? verify_argmax_[0] : 0;
    }

    if (!forward_tokens_cpu(&token_id, 1, pos, nullptr, out_logits, compute_logits, false)) {
        return -1;
    }
    if (!compute_logits) return 0;
    const float* lg = out_logits ? out_logits : cpu_logits_.data();
    return avx512::sample_greedy(lg, weights_.cfg.vocab_size);
}

bool DenseGqaRunner::forward_verify_tree(const DraftTree& tree,
                                         int32_t start_pos,
                                         bool compute_logits) {
    if (!initialized_ || !tree.is_valid()) return false;
    int32_t max_depth = 0;
    for (int32_t i = 0; i < tree.num_nodes; ++i) max_depth = std::max(max_depth, tree.depth[i]);
    if (start_pos < 0 || start_pos + max_depth >= weights_.cfg.max_seq_len) return false;

    last_verify_tree_ = tree;

#if STRIX_HAS_METAL
    if (mtl_active_ && mtl_) {
        if (mtl_->forward_verify_tree(tree, start_pos, compute_logits, verify_logits_, verify_argmax_)) {
            return true;
        }
    }
#endif

    if (vk_active_) {
        return forward_tokens_vulkan(tree.token_ids, tree.num_nodes, start_pos, &tree, nullptr, compute_logits, true);
    }
    return forward_tokens_cpu(tree.token_ids, tree.num_nodes, start_pos, &tree, nullptr, compute_logits, true);
}

bool DenseGqaRunner::commit_verify_path(const int32_t* accept_nodes,
                                        int32_t n_accept,
                                        int32_t start_pos) {
    if (!initialized_ || !accept_nodes || n_accept <= 0) return false;

#if STRIX_HAS_METAL
    if (mtl_active_ && mtl_) {
        if (mtl_->commit_verify_path(accept_nodes, n_accept, start_pos)) {
            if (start_pos + n_accept > cur_pos_) cur_pos_ = start_pos + n_accept;
            return true;
        }
    }
#endif

    if (vk_active_) {
        if (!commit_verify_path_vulkan(accept_nodes, n_accept, start_pos)) return false;
        if (start_pos + n_accept > cur_pos_) cur_pos_ = start_pos + n_accept;
        return true;
    }

    const auto& cfg = weights_.cfg;
    const int32_t KV = cfg.kv_dim();
    for (int32_t il = 0; il < cfg.n_layers; ++il) {
        auto& kv = kv_cpu_[static_cast<size_t>(il)];
        for (int32_t i = 0; i < n_accept; ++i) {
            const int32_t node = accept_nodes[i];
            if (node < 0 || node >= DraftTree::kMaxNodes) continue;
            const int32_t slot = (kv.kv_capacity > 0) ? ((start_pos + i) % kv.kv_capacity) : (start_pos + i);
            std::memcpy(kv.k_cache.data() + static_cast<size_t>(slot) * KV,
                        kv.k_verify.data() + static_cast<size_t>(node) * KV,
                        static_cast<size_t>(KV) * sizeof(float));
            std::memcpy(kv.v_cache.data() + static_cast<size_t>(slot) * KV,
                        kv.v_verify.data() + static_cast<size_t>(node) * KV,
                        static_cast<size_t>(KV) * sizeof(float));
        }
    }
    if (start_pos + n_accept > cur_pos_) cur_pos_ = start_pos + n_accept;
    return true;
}

// ============================================================================
// Prefix Cache (Exact KV Snapshot / Restore; Safe for SWA + Global Layers)
// ============================================================================

int32_t DenseGqaRunner::try_restore_prefix_cache(const int32_t* prompt_tokens, int32_t n_prompt) {
    if (!prompt_tokens || n_prompt <= 1 || opts_.prefix_cache_slots <= 0) return 0;

    // Only restore exact prefix length <= n_prompt - 1 (always run at least 1 final token for logits!)
    const int32_t max_reuse = n_prompt - 1;
    const auto& cfg = weights_.cfg;

    // Fast path: if active_tokens_ already matches a prefix of prompt_tokens AND no SWA wrap occurred in the divergent tail
    if (!active_tokens_.empty()) {
        int32_t lcp = 0;
        const int32_t lim = std::min<int32_t>(max_reuse, static_cast<int32_t>(active_tokens_.size()));
        while (lcp < lim && active_tokens_[static_cast<size_t>(lcp)] == prompt_tokens[lcp]) ++lcp;
        const bool swa_safe = (cfg.sliding_window <= 0) ||
                              (static_cast<int32_t>(active_tokens_.size()) <= cfg.sliding_window) ||
                              (lcp == static_cast<int32_t>(active_tokens_.size()));
        if (lcp > 0 && swa_safe) {
            cur_pos_ = lcp;
            active_tokens_.resize(static_cast<size_t>(lcp));
            ++last_prefix_hits_;
            return lcp;
        }
    }

#if STRIX_HAS_METAL
    if (mtl_active_ && mtl_) {
        int32_t best_slot = -1;
        int32_t best_len  = 0;
        for (int32_t s = 0; s < static_cast<int32_t>(prefix_slots_.size()); ++s) {
            const auto& sl = prefix_slots_[static_cast<size_t>(s)];
            if (!sl.valid || sl.tokens.empty()) continue;
            const int32_t n = static_cast<int32_t>(sl.tokens.size());
            if (n > max_reuse || n <= best_len) continue;
            if (std::memcmp(sl.tokens.data(), prompt_tokens, static_cast<size_t>(n) * sizeof(int32_t)) == 0) {
                best_slot = s;
                best_len  = n;
            }
        }
        if (best_slot >= 0 && mtl_->restore_prefix_slot(best_slot, best_len)) {
            prefix_slots_[static_cast<size_t>(best_slot)].last_use = ++prefix_clock_;
            cur_pos_ = best_len;
            active_tokens_.assign(prompt_tokens, prompt_tokens + best_len);
            ++last_prefix_hits_;
            return best_len;
        }
        return 0;
    }
#endif

#if STRIX_HAS_VULKAN
    if (vk_active_ && vk_) {
        int32_t best_slot = -1;
        int32_t best_len  = 0;
        for (int32_t s = 0; s < static_cast<int32_t>(vk_->prefix_slots.size()); ++s) {
            const auto& sl = vk_->prefix_slots[static_cast<size_t>(s)];
            if (!sl.valid || sl.seq_len <= 0 || sl.seq_len > max_reuse || sl.seq_len <= best_len) continue;
            if (std::memcmp(sl.tokens.data(), prompt_tokens, static_cast<size_t>(sl.seq_len) * sizeof(int32_t)) == 0) {
                best_slot = s;
                best_len  = sl.seq_len;
            }
        }
        if (best_slot >= 0) {
            auto& sl = vk_->prefix_slots[static_cast<size_t>(best_slot)];
            auto& rt = vk_->rt;
            VkCommandBuffer cb = vk_->work_cb;
            rt.begin_cmd(cb, true);
            for (int32_t il = 0; il < cfg.n_layers; ++il) {
                const auto& lkv = vk_->layers_kv[static_cast<size_t>(il)];
                const size_t bytes = sl.k_snap[static_cast<size_t>(il)].size;
                VkBufferCopy ck{sl.k_snap[static_cast<size_t>(il)].offset, lkv.k_cache.offset, bytes};
                VkBufferCopy cv{sl.v_snap[static_cast<size_t>(il)].offset, lkv.v_cache.offset, bytes};
                vkCmdCopyBuffer(cb, sl.k_snap[static_cast<size_t>(il)].buffer, lkv.k_cache.buffer, 1, &ck);
                vkCmdCopyBuffer(cb, sl.v_snap[static_cast<size_t>(il)].buffer, lkv.v_cache.buffer, 1, &cv);
            }
            rt.cmd_barrier_transfer_to_compute(cb);
            rt.end_cmd(cb);
            rt.submit_and_wait(cb, vk_->fence);
            sl.last_use = ++prefix_clock_;
            cur_pos_ = best_len;
            active_tokens_.assign(prompt_tokens, prompt_tokens + best_len);
            ++last_prefix_hits_;
            return best_len;
        }
        return 0;
    }
#endif

    // CPU prefix cache restore
    int32_t best_slot = -1;
    int32_t best_len  = 0;
    for (int32_t s = 0; s < static_cast<int32_t>(prefix_slots_.size()); ++s) {
        const auto& sl = prefix_slots_[static_cast<size_t>(s)];
        if (!sl.valid || sl.tokens.empty()) continue;
        const int32_t n = static_cast<int32_t>(sl.tokens.size());
        if (n > max_reuse || n <= best_len) continue;
        if (std::memcmp(sl.tokens.data(), prompt_tokens, static_cast<size_t>(n) * sizeof(int32_t)) == 0) {
            best_slot = s;
            best_len  = n;
        }
    }
    if (best_slot >= 0) {
        auto& sl = prefix_slots_[static_cast<size_t>(best_slot)];
        for (int32_t il = 0; il < cfg.n_layers; ++il) {
            auto& kv = kv_cpu_[static_cast<size_t>(il)];
            std::memcpy(kv.k_cache.data(), sl.k_snap[static_cast<size_t>(il)].data(), sl.k_snap[static_cast<size_t>(il)].size() * sizeof(float));
            std::memcpy(kv.v_cache.data(), sl.v_snap[static_cast<size_t>(il)].data(), sl.v_snap[static_cast<size_t>(il)].size() * sizeof(float));
        }
        sl.last_use = ++prefix_clock_;
        cur_pos_ = best_len;
        active_tokens_.assign(prompt_tokens, prompt_tokens + best_len);
        ++last_prefix_hits_;
        return best_len;
    }
    return 0;
}

void DenseGqaRunner::save_prefix_cache(const int32_t* prompt_tokens, int32_t n_prompt) {
    if (!prompt_tokens || n_prompt <= 0 || opts_.prefix_cache_slots <= 0) return;
    const auto& cfg = weights_.cfg;

#if STRIX_HAS_METAL
    if (mtl_active_ && mtl_) {
        if (prefix_slots_.empty()) return;
        int32_t victim = 0;
        for (int32_t s = 0; s < static_cast<int32_t>(prefix_slots_.size()); ++s) {
            if (!prefix_slots_[static_cast<size_t>(s)].valid) { victim = s; break; }
            if (prefix_slots_[static_cast<size_t>(s)].last_use < prefix_slots_[static_cast<size_t>(victim)].last_use) victim = s;
        }
        if (mtl_->save_prefix_slot(victim, n_prompt)) {
            auto& sl = prefix_slots_[static_cast<size_t>(victim)];
            sl.tokens.assign(prompt_tokens, prompt_tokens + n_prompt);
            sl.last_use = ++prefix_clock_;
            sl.valid    = true;
        }
        return;
    }
#endif

#if STRIX_HAS_VULKAN
    if (vk_active_ && vk_) {
        if (vk_->prefix_slots.empty()) return;
        // Skip GPU-resident snapshot if sequence exceeds 2048 tokens on constrained VRAM (< 16 GiB)
        if (vk_->rt.caps().device_local_bytes > 0 &&
            vk_->rt.caps().device_local_bytes < (16ULL << 30) && n_prompt > 2048) {
            return;
        }
        int32_t victim = 0;
        for (int32_t s = 0; s < static_cast<int32_t>(vk_->prefix_slots.size()); ++s) {
            const auto& sl = vk_->prefix_slots[static_cast<size_t>(s)];
            if (sl.valid && sl.seq_len == n_prompt &&
                std::memcmp(sl.tokens.data(), prompt_tokens, static_cast<size_t>(n_prompt) * sizeof(int32_t)) == 0) {
                vk_->prefix_slots[static_cast<size_t>(s)].last_use = ++prefix_clock_;
                return;
            }
            if (!sl.valid) { victim = s; break; }
            if (sl.last_use < vk_->prefix_slots[static_cast<size_t>(victim)].last_use) victim = s;
        }
        auto& sl = vk_->prefix_slots[static_cast<size_t>(victim)];
        for (auto& b : sl.k_snap) vk_->rt.free_buffer(b);
        for (auto& b : sl.v_snap) vk_->rt.free_buffer(b);
        sl.k_snap.clear();
        sl.v_snap.clear();
        sl.k_snap.resize(static_cast<size_t>(cfg.n_layers));
        sl.v_snap.resize(static_cast<size_t>(cfg.n_layers));

        const bool dev_only = vk_->kv_arena.is_device_only();
        const size_t KV = static_cast<size_t>(cfg.kv_dim());
        bool alloc_ok = true;
        for (int32_t il = 0; il < cfg.n_layers; ++il) {
            const auto& lkv = vk_->layers_kv[static_cast<size_t>(il)];
            const size_t slots_used = static_cast<size_t>(std::min<int32_t>(lkv.kv_capacity, n_prompt));
            size_t bytes = 0;
            if (vk_->use_int8_kv) {
                bytes = slots_used * static_cast<size_t>(cfg.n_kv_heads) * static_cast<size_t>(cfg.head_dim / 4 + 1) * 4ULL;
            } else if (vk_->use_fp16_kv) {
                bytes = slots_used * KV * 2ULL;
            } else {
                bytes = slots_used * KV * 4ULL;
            }
            sl.k_snap[static_cast<size_t>(il)] = vk_->rt.alloc_buffer(bytes, false, dev_only);
            sl.v_snap[static_cast<size_t>(il)] = vk_->rt.alloc_buffer(bytes, false, dev_only);
            if (!sl.k_snap[static_cast<size_t>(il)].valid() || !sl.v_snap[static_cast<size_t>(il)].valid()) {
                alloc_ok = false;
                break;
            }
        }
        if (!alloc_ok) {
            for (auto& b : sl.k_snap) vk_->rt.free_buffer(b);
            for (auto& b : sl.v_snap) vk_->rt.free_buffer(b);
            sl.k_snap.clear();
            sl.v_snap.clear();
            sl.valid = false;
            return;
        }
        auto& rt = vk_->rt;
        VkCommandBuffer cb = vk_->work_cb;
        rt.begin_cmd(cb, true);
        for (int32_t il = 0; il < cfg.n_layers; ++il) {
            const auto& lkv = vk_->layers_kv[static_cast<size_t>(il)];
            const size_t bytes = sl.k_snap[static_cast<size_t>(il)].size;
            VkBufferCopy ck{lkv.k_cache.offset, sl.k_snap[static_cast<size_t>(il)].offset, bytes};
            VkBufferCopy cv{lkv.v_cache.offset, sl.v_snap[static_cast<size_t>(il)].offset, bytes};
            vkCmdCopyBuffer(cb, lkv.k_cache.buffer, sl.k_snap[static_cast<size_t>(il)].buffer, 1, &ck);
            vkCmdCopyBuffer(cb, lkv.v_cache.buffer, sl.v_snap[static_cast<size_t>(il)].buffer, 1, &cv);
        }
        rt.cmd_barrier_transfer_to_compute(cb);
        rt.end_cmd(cb);
        rt.submit_and_wait(cb, vk_->fence);
        sl.tokens.assign(prompt_tokens, prompt_tokens + n_prompt);
        sl.seq_len  = n_prompt;
        sl.last_use = ++prefix_clock_;
        sl.valid    = true;
        return;
    }
#endif

    // CPU prefix cache save
    if (prefix_slots_.empty()) return;
    int32_t victim = 0;
    for (int32_t s = 0; s < static_cast<int32_t>(prefix_slots_.size()); ++s) {
        if (!prefix_slots_[static_cast<size_t>(s)].valid) { victim = s; break; }
        if (prefix_slots_[static_cast<size_t>(s)].last_use < prefix_slots_[static_cast<size_t>(victim)].last_use) victim = s;
    }
    auto& sl = prefix_slots_[static_cast<size_t>(victim)];
    sl.tokens.assign(prompt_tokens, prompt_tokens + n_prompt);
    sl.k_snap.resize(static_cast<size_t>(cfg.n_layers));
    sl.v_snap.resize(static_cast<size_t>(cfg.n_layers));
    for (int32_t il = 0; il < cfg.n_layers; ++il) {
        const auto& kv = kv_cpu_[static_cast<size_t>(il)];
        const size_t n_floats = static_cast<size_t>(std::min<int32_t>(kv.kv_capacity, n_prompt)) * static_cast<size_t>(cfg.kv_dim());
        sl.k_snap[static_cast<size_t>(il)].assign(kv.k_cache.data(), kv.k_cache.data() + n_floats);
        sl.v_snap[static_cast<size_t>(il)].assign(kv.v_cache.data(), kv.v_cache.data() + n_floats);
    }
    sl.last_use = ++prefix_clock_;
    sl.valid    = true;
}

// ============================================================================
// High-Level Step & Streaming Generate Loop
// ============================================================================

int32_t DenseGqaRunner::step(int32_t token_id,
                             int32_t pos,
                             const strix_gen_params_t& gen_params,
                             int32_t* out_tokens,
                             int32_t max_out,
                             float* out_logits) {
    if (!initialized_ || !out_tokens || max_out <= 0 || pos < 0 || pos >= weights_.cfg.max_seq_len) {
        return -1;
    }
    uint64_t rng = (gen_params.seed != 0ULL) ? gen_params.seed : (0x9E3779B97F4A7C15ULL ^ static_cast<uint64_t>(pos));

    // Speculative draft-verify step when drafter attached and greedy + max_out > 1
    if (drafter_ && max_out > 1 && gen_params.temperature <= 0.0f && pos + 2 < weights_.cfg.max_seq_len) {
        const int32_t max_nodes = std::min<int32_t>({max_out, DraftTree::kMaxNodes, weights_.cfg.max_seq_len - pos});
        DraftTree tree{};
        if (drafter_->draft_tree(nullptr, target_view(), token_id, pos, max_nodes, &tree) &&
            tree.num_nodes > 1 && tree.is_valid()) {
            if (forward_verify_tree(tree, pos, true)) {
                ++last_spec_rounds_;
                last_spec_drafted_ += (tree.num_nodes - 1);
                const auto path = find_longest_accepted_path(
                    tree, verify_argmax_, max_out,
                    [this](int32_t tid) { return tokenizer_.is_stop_token(tid); });
                if (path.path_len > 0 && commit_verify_path(path.path_indices, path.path_len, pos)) {
                    last_spec_accepted_ += path.accepted_draft_count;
                    drafter_->commit_accepted(nullptr, path.path_len, path.path_indices);
                    for (int32_t i = 0; i < path.emitted_len; ++i) {
                        out_tokens[i] = path.emitted_tokens[i];
                    }
                    if (out_logits) {
                        const int32_t last_node = path.path_indices[path.path_len - 1];
                        std::memcpy(out_logits,
                                    verify_logits_.data() + static_cast<size_t>(last_node) * weights_.cfg.vocab_size,
                                    static_cast<size_t>(weights_.cfg.vocab_size) * sizeof(float));
                    }
                    return path.emitted_len;
                }
            }
        }
    }

    const bool need_logits = (gen_params.temperature > 0.0f) || (out_logits != nullptr);
    float* lg = out_logits ? out_logits : (need_logits ? cpu_logits_.data() : nullptr);
    const int32_t greedy_tok = forward_single(token_id, pos, lg, true);
    if (greedy_tok < 0) return -1;
    out_tokens[0] = (gen_params.temperature <= 0.0f)
        ? greedy_tok
        : sample_token_from_logits(lg, weights_.cfg.vocab_size, gen_params, &rng);
    return 1;
}

int32_t DenseGqaRunner::generate(const int32_t* prompt_tokens,
                                 int32_t n_prompt,
                                 const strix_gen_params_t& gen_params,
                                 strix_token_cb_t callback,
                                 void* user_data,
                                 strix_metrics_t* out_metrics,
                                 const LogprobConfig* lp_cfg,
                                 TokenLogprobCallback lp_cb,
                                 void* lp_ud) {
    if (!initialized_ || !prompt_tokens || n_prompt <= 0) return -1;
    const auto& cfg = weights_.cfg;
    if (n_prompt >= cfg.max_seq_len) return -1;

    using Clock = std::chrono::steady_clock;
    const auto t_prefill_start = Clock::now();

    last_spec_rounds_   = 0;
    last_spec_drafted_  = 0;
    last_spec_accepted_ = 0;

    // 1. Prefix cache lookup
    const int32_t cached_len = try_restore_prefix_cache(prompt_tokens, n_prompt);
    if (cached_len == 0) {
        reset();
    }

    const bool has_grammar = (grammar_ != nullptr);
    grammar_state_ = has_grammar ? grammar_->initial_state() : GrammarConstraint::kInvalidState;
    if (drafter_) drafter_->set_grammar(grammar_, grammar_state_);

    const bool want_lp = (lp_cfg && lp_cfg->enabled && lp_cb != nullptr);
    const bool need_prefill_logits = want_lp || has_grammar || (gen_params.temperature > 0.0f);
    std::vector<float> step_logits;
    if (need_prefill_logits || !vk_active_) {
        step_logits.resize(static_cast<size_t>(cfg.vocab_size));
    }

    const int32_t rem_prompt = n_prompt - cached_len;
    if (!prefill(prompt_tokens + cached_len, rem_prompt, cached_len,
                 step_logits.empty() ? nullptr : step_logits.data(), true)) {
        return -1;
    }

    active_tokens_.assign(prompt_tokens, prompt_tokens + n_prompt);
    save_prefix_cache(prompt_tokens, n_prompt);

    if (drafter_) {
        drafter_->reset();
        if (auto* pl = dynamic_cast<PromptLookupDrafter*>(drafter_)) {
            pl->reset_context(prompt_tokens, n_prompt);
        } else if (auto* sf = dynamic_cast<SuffixDecoderDrafter*>(drafter_)) {
            sf->reset_context(prompt_tokens, n_prompt);
        } else {
            drafter_->inject_context(nullptr, 0u, static_cast<uint32_t>(n_prompt));
        }
    }

    auto push_drafter_tok = [this](int32_t tok) {
        if (!drafter_) return;
        if (auto* pl = dynamic_cast<PromptLookupDrafter*>(drafter_)) {
            pl->push_token(tok);
        } else if (auto* sf = dynamic_cast<SuffixDecoderDrafter*>(drafter_)) {
            sf->push_token(tok);
        }
    };

    const auto t_prefill_end = Clock::now();
    const double prefill_ms = std::chrono::duration<double, std::milli>(t_prefill_end - t_prefill_start).count();

    uint64_t rng = (gen_params.seed != 0ULL) ? gen_params.seed : 42ULL;
    const int32_t max_new = std::max<int32_t>(0, gen_params.max_tokens);
    int32_t generated = 0;

    auto emit_token = [&](int32_t tok, const float* logits_for_tok) -> bool {
        if (tokenizer_.is_stop_token(tok)) return false;
        if (want_lp && logits_for_tok) {
            TokenLogprobRecord rec{};
            if (compute_token_logprobs(logits_for_tok, cfg.vocab_size, tok, lp_cfg->top_logprobs, &rec)) {
                lp_cb(rec, lp_ud);
            }
        }
        ++generated;
        if (callback) {
            const std::string piece = tokenizer_.decode_token(tok, false);
            if (callback(tok, piece.c_str(), user_data) != 0) return false;
        }
        return true;
    };

    const auto t_decode_start = Clock::now();
    const bool need_decode_logits = want_lp || has_grammar || (gen_params.temperature > 0.0f);

    if (max_new > 0) {
        if (has_grammar && !step_logits.empty() && grammar_state_ != GrammarConstraint::kInvalidState) {
            (void)grammar_->apply_mask_f32(grammar_state_, step_logits.data(), cfg.vocab_size);
        }
        int32_t next_tok = (gen_params.temperature <= 0.0f && vk_active_ && step_logits.empty() && !has_grammar)
            ? verify_argmax_[0]
            : sample_token_from_logits(step_logits.data(), cfg.vocab_size, gen_params, &rng);
        if (has_grammar && grammar_state_ != GrammarConstraint::kInvalidState) {
            const uint64_t ns = grammar_->advance(grammar_state_, next_tok);
            if (ns != GrammarConstraint::kInvalidState) grammar_state_ = ns;
            if (drafter_) drafter_->set_grammar(grammar_, grammar_state_);
        }

        bool keep_going = emit_token(next_tok, step_logits.empty() ? nullptr : step_logits.data());
        if (keep_going) push_drafter_tok(next_tok);
        int32_t pos = n_prompt;
        int32_t cur_tok = next_tok;

        while (keep_going && generated < max_new && pos < cfg.max_seq_len) {
            // Try speculative verification when drafter attached & greedy
            bool used_spec = false;
            if (drafter_ && gen_params.temperature <= 0.0f && (max_new - generated) > 1 && pos + 2 < cfg.max_seq_len) {
                const int32_t max_n = std::min<int32_t>({max_new - generated, DraftTree::kMaxNodes, cfg.max_seq_len - pos});
                DraftTree tree{};
                if (drafter_->draft_tree(nullptr, target_view(), cur_tok, pos, max_n, &tree) &&
                    tree.num_nodes > 1 && tree.is_valid()) {
                    if (forward_verify_tree(tree, pos, true)) {
                        ++last_spec_rounds_;
                        last_spec_drafted_ += (tree.num_nodes - 1);
                        // Apply CoW grammar bitmask to each tree node's logits before greedy acceptance!
                        uint64_t node_gstates[DraftTree::kMaxNodes]{};
                        if (has_grammar && grammar_state_ != GrammarConstraint::kInvalidState) {
                            node_gstates[0] = grammar_state_;
                            for (int32_t ni = 1; ni < tree.num_nodes; ++ni) {
                                const int32_t pni = tree.parent_idx[ni];
                                const uint64_t pgs = (pni >= 0 && pni < ni) ? node_gstates[pni] : GrammarConstraint::kInvalidState;
                                node_gstates[ni] = (pgs != GrammarConstraint::kInvalidState)
                                    ? grammar_->advance(pgs, tree.token_ids[ni])
                                    : GrammarConstraint::kInvalidState;
                            }
                            for (int32_t ni = 0; ni < tree.num_nodes; ++ni) {
                                if (node_gstates[ni] != GrammarConstraint::kInvalidState) {
                                    float* nlog = verify_logits_.data() + static_cast<size_t>(ni) * cfg.vocab_size;
                                    (void)grammar_->apply_mask_f32(node_gstates[ni], nlog, cfg.vocab_size);
                                    verify_argmax_[ni] = avx512::sample_greedy(nlog, cfg.vocab_size, nullptr);
                                }
                            }
                        }
                        const auto path = find_longest_accepted_path(
                            tree, verify_argmax_, max_new - generated,
                            [this](int32_t tid) { return tokenizer_.is_stop_token(tid); });
                        if (path.path_len > 0 && commit_verify_path(path.path_indices, path.path_len, pos)) {
                            used_spec = true;
                            last_spec_accepted_ += path.accepted_draft_count;
                            drafter_->commit_accepted(nullptr, path.path_len, path.path_indices);
                            // Keep active_tokens_ and pos strictly synchronized with committed KV even on early abort
                            for (int32_t ci = 0; ci < path.path_len; ++ci) {
                                active_tokens_.push_back(tree.token_ids[path.path_indices[ci]]);
                            }
                            pos += path.path_len;
                            for (int32_t i = 0; i < path.emitted_len; ++i) {
                                const int32_t node_idx = path.path_indices[i];
                                const float* nlog = verify_logits_.data() + static_cast<size_t>(node_idx) * cfg.vocab_size;
                                cur_tok = path.emitted_tokens[i];
                                if (has_grammar && grammar_state_ != GrammarConstraint::kInvalidState) {
                                    const uint64_t ns = grammar_->advance(grammar_state_, cur_tok);
                                    if (ns != GrammarConstraint::kInvalidState) grammar_state_ = ns;
                                }
                                keep_going = emit_token(cur_tok, nlog);
                                if (i == path.emitted_len - 1 && keep_going) {
                                    push_drafter_tok(cur_tok);
                                }
                                if (!keep_going || generated >= max_new) break;
                            }
                            if (has_grammar && drafter_) drafter_->set_grammar(grammar_, grammar_state_);
                        }
                    }
                }
            }

            if (!used_spec) {
                float* lg_ptr = (need_decode_logits && !step_logits.empty()) ? step_logits.data() : nullptr;
                const int32_t greedy_t = forward_single(cur_tok, pos, lg_ptr, true);
                if (greedy_t < 0) return -1;
                active_tokens_.push_back(cur_tok);
                ++pos;
                if (has_grammar && lg_ptr && grammar_state_ != GrammarConstraint::kInvalidState) {
                    (void)grammar_->apply_mask_f32(grammar_state_, lg_ptr, cfg.vocab_size);
                }
                cur_tok = (gen_params.temperature <= 0.0f && !has_grammar)
                    ? greedy_t
                    : sample_token_from_logits(lg_ptr, cfg.vocab_size, gen_params, &rng);
                if (has_grammar && grammar_state_ != GrammarConstraint::kInvalidState) {
                    const uint64_t ns = grammar_->advance(grammar_state_, cur_tok);
                    if (ns != GrammarConstraint::kInvalidState) grammar_state_ = ns;
                    if (drafter_) drafter_->set_grammar(grammar_, grammar_state_);
                }
                keep_going = emit_token(cur_tok, lg_ptr);
                if (keep_going) push_drafter_tok(cur_tok);
            }
        }
    }

    const auto t_decode_end = Clock::now();
    const double decode_ms = std::chrono::duration<double, std::milli>(t_decode_end - t_decode_start).count();

    if (out_metrics) {
        out_metrics->prompt_tokens       = n_prompt;
        out_metrics->generated_tokens    = generated;
        out_metrics->prefill_ms          = prefill_ms;
        out_metrics->decode_ms           = decode_ms;
        out_metrics->prefill_tok_per_sec = (prefill_ms > 0.0) ? (static_cast<double>(rem_prompt) * 1000.0 / prefill_ms) : 0.0;
        out_metrics->decode_tok_per_sec  = (decode_ms > 0.0 && generated > 1)
            ? (static_cast<double>(generated - 1) * 1000.0 / decode_ms) : 0.0;
        out_metrics->mtp_rounds          = last_spec_rounds_;
        out_metrics->mtp_accepted_tokens = last_spec_accepted_;
        out_metrics->mtp_accept_rate     = (last_spec_drafted_ > 0)
            ? (static_cast<double>(last_spec_accepted_) / static_cast<double>(last_spec_drafted_)) : 0.0;
        out_metrics->mtp_mean_accept_len = (last_spec_rounds_ > 0)
            ? (static_cast<double>(last_spec_rounds_ + last_spec_accepted_) / static_cast<double>(last_spec_rounds_)) : 0.0;
    }

    return generated;
}

} // namespace strix
