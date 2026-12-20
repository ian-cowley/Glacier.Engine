#include "strix/avx512_kernels.h"
#include "strix/gguf.h"
#include "strix/htq2_format.h"
#include "strix/qwen4_model.h"
#include "strix/vk_runtime.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#ifndef STRIX_DEFAULT_SHADER_DIR
#define STRIX_DEFAULT_SHADER_DIR "shaders"
#endif

namespace {

#pragma pack(push, 1)
struct BlockQ8_0 {
    uint16_t d;
    int8_t   qs[32];
};
static_assert(sizeof(BlockQ8_0) == 34);

struct BlockQ2_K {
    uint8_t  scales[16];
    uint8_t  qs[64];
    uint16_t d;
    uint16_t dmin;
};
static_assert(sizeof(BlockQ2_K) == 84);

struct BlockQ3_K {
    uint8_t  hmask[32];
    uint8_t  qs[64];
    uint8_t  scales[12];
    uint16_t d;
};
static_assert(sizeof(BlockQ3_K) == 110);

struct BlockQ4_K {
    uint16_t d;
    uint16_t dmin;
    uint8_t  scales[12];
    uint8_t  qs[128];
};
static_assert(sizeof(BlockQ4_K) == 144);

struct BlockQ5_K {
    uint16_t d;
    uint16_t dmin;
    uint8_t  scales[12];
    uint8_t  qh[32];
    uint8_t  qs[128];
};
static_assert(sizeof(BlockQ5_K) == 176);

struct BlockQ6_K {
    uint8_t  ql[128];
    uint8_t  qh[64];
    int8_t   scales[16];
    uint16_t d;
};
static_assert(sizeof(BlockQ6_K) == 210);
#pragma pack(pop)

// ============================================================================
// Exact K-Quant Encoders & Decoders matching GGML / Glacier gemv_q*_k.comp
// ============================================================================

void dequant_q8_0_row_f32(const uint8_t* src, uint32_t ne0, float* dst) {
    const uint32_t nb = ne0 / 32u;
    const auto* blks = reinterpret_cast<const BlockQ8_0*>(src);
    for (uint32_t b = 0; b < nb; ++b) {
        const float d = strix::fp16_to_f32(blks[b].d);
        for (uint32_t i = 0; i < 32u; ++i) {
            dst[b * 32u + i] = d * static_cast<float>(blks[b].qs[i]);
        }
    }
}

void quantize_row_q8_0(const float* src, uint8_t* dst, uint32_t ne0) {
    const uint32_t nb = ne0 / 32u;
    auto* blks = reinterpret_cast<BlockQ8_0*>(dst);
    for (uint32_t b = 0; b < nb; ++b) {
        const float* x = src + b * 32u;
        float amax = 0.0f;
        for (uint32_t i = 0; i < 32u; ++i) amax = std::max(amax, std::fabs(x[i]));
        const float d = amax / 127.0f;
        blks[b].d = strix::f32_to_fp16(d);
        const float id = (d > 0.0f) ? (1.0f / strix::fp16_to_f32(blks[b].d)) : 0.0f;
        for (uint32_t i = 0; i < 32u; ++i) {
            blks[b].qs[i] = static_cast<int8_t>(std::clamp(static_cast<int>(std::llround(x[i] * id)), -127, 127));
        }
    }
}

static float fit_qkx2_subblock(const float* x, int nmax, float& out_scale, float& out_min) {
    float xmin = x[0], xmax = x[0];
    float sum_w = 0.0f, sum_wx = 0.0f;
    for (int i = 0; i < 32; ++i) {
        if (x[i] < xmin) xmin = x[i];
        if (x[i] > xmax) xmax = x[i];
    }
    if (xmin > 0.0f) xmin = 0.0f;
    if (xmax == xmin) {
        out_scale = 0.0f;
        out_min   = -xmin;
        return 0.0f;
    }

    float best_err = 1e30f;
    float best_s = (xmax - xmin) / static_cast<float>(nmax);
    float best_m = -xmin;
    if (best_s <= 0.0f) {
        out_scale = 0.0f;
        out_min = 0.0f;
        return 0.0f;
    }

    float iscale = static_cast<float>(nmax) / (xmax - xmin);
    float scale = 1.0f / iscale;
    float min_v = -xmin;

    // 4-step iterative importance-weighted MSE refinement (cf. GGML make_qkx2_quants)
    float w[32];
    float avg_x2 = 0.0f;
    for (int i = 0; i < 32; ++i) avg_x2 += x[i] * x[i];
    avg_x2 = std::sqrt(avg_x2 / 32.0f);
    for (int i = 0; i < 32; ++i) {
        w[i] = std::fabs(x[i]) + 0.25f * avg_x2 + 1e-6f;
        sum_w  += w[i];
        sum_wx += w[i] * x[i];
    }

    for (int it = 0; it < 4; ++it) {
        float sum_wl = 0.0f, sum_wl2 = 0.0f, sum_wxl = 0.0f;
        float err = 0.0f;
        for (int i = 0; i < 32; ++i) {
            int l = std::clamp(static_cast<int>(std::llround((x[i] + min_v) * iscale)), 0, nmax);
            float qv = static_cast<float>(l);
            float diff = qv * scale - min_v - x[i];
            err += w[i] * diff * diff;
            sum_wl  += w[i] * qv;
            sum_wl2 += w[i] * qv * qv;
            sum_wxl += w[i] * x[i] * qv;
        }
        if (err < best_err) {
            best_err = err;
            best_s = scale;
            best_m = min_v;
        }
        const float D = sum_w * sum_wl2 - sum_wl * sum_wl;
        if (D > 1e-12f) {
            const float new_s = (sum_w * sum_wxl - sum_wx * sum_wl) / D;
            const float new_m = (sum_wl * sum_wxl - sum_wl2 * sum_wx) / D;
            if (new_s > 0.0f && new_m >= 0.0f) {
                scale = new_s;
                min_v = new_m;
                iscale = 1.0f / scale;
            } else {
                break;
            }
        } else {
            break;
        }
    }

    out_scale = best_s;
    out_min   = std::max(0.0f, best_m);
    return best_err;
}

static void pack_scales_min_k4(const uint8_t Ls[8], const uint8_t Lm[8], uint8_t scales[12]) {
    for (int j = 0; j < 4; ++j) {
        scales[j]     = Ls[j] & 63u;
        scales[j + 4] = Lm[j] & 63u;
    }
    for (int j = 4; j < 8; ++j) {
        scales[j + 4]  = static_cast<uint8_t>((Ls[j] & 0x0Fu) | ((Lm[j] & 0x0Fu) << 4));
        scales[j - 4] |= static_cast<uint8_t>(((Ls[j] >> 4) & 0x03u) << 6);
        scales[j]     |= static_cast<uint8_t>(((Lm[j] >> 4) & 0x03u) << 6);
    }
}

void quantize_row_q4_k(const float* src, uint8_t* dst, uint32_t ne0) {
    const uint32_t nb = ne0 / 256u;
    auto* blks = reinterpret_cast<BlockQ4_K*>(dst);
    for (uint32_t b = 0; b < nb; ++b) {
        const float* xb = src + b * 256u;
        float scales[8], mins[8];
        float max_scale = 0.0f, max_min = 0.0f;
        for (int j = 0; j < 8; ++j) {
            fit_qkx2_subblock(xb + j * 32, 15, scales[j], mins[j]);
            max_scale = std::max(max_scale, scales[j]);
            max_min   = std::max(max_min, mins[j]);
        }
        const float d_inv  = (max_scale > 0.0f) ? (63.0f / max_scale) : 0.0f;
        const float m_inv  = (max_min > 0.0f) ? (63.0f / max_min) : 0.0f;
        const float d      = max_scale / 63.0f;
        const float dmin   = max_min / 63.0f;
        blks[b].d    = strix::f32_to_fp16(d);
        blks[b].dmin = strix::f32_to_fp16(dmin);
        const float d_rt    = strix::fp16_to_f32(blks[b].d);
        const float dmin_rt = strix::fp16_to_f32(blks[b].dmin);

        uint8_t Ls[8], Lm[8];
        for (int j = 0; j < 8; ++j) {
            Ls[j] = static_cast<uint8_t>(std::clamp(static_cast<int>(std::llround(scales[j] * d_inv)), 0, 63));
            Lm[j] = static_cast<uint8_t>(std::clamp(static_cast<int>(std::llround(mins[j] * m_inv)), 0, 63));
        }
        pack_scales_min_k4(Ls, Lm, blks[b].scales);

        uint8_t q[256];
        for (int j = 0; j < 8; ++j) {
            const float sc = d_rt * static_cast<float>(Ls[j]);
            const float mn = dmin_rt * static_cast<float>(Lm[j]);
            const float isc = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
            for (int l = 0; l < 32; ++l) {
                q[j * 32 + l] = static_cast<uint8_t>(std::clamp(
                    static_cast<int>(std::llround((xb[j * 32 + l] + mn) * isc)), 0, 15));
            }
        }
        for (int j = 0; j < 4; ++j) {
            for (int l = 0; l < 32; ++l) {
                blks[b].qs[j * 32 + l] = static_cast<uint8_t>((q[j * 64 + l] & 0x0Fu) | ((q[j * 64 + 32 + l] & 0x0Fu) << 4));
            }
        }
    }
}

void quantize_row_q5_k(const float* src, uint8_t* dst, uint32_t ne0) {
    const uint32_t nb = ne0 / 256u;
    auto* blks = reinterpret_cast<BlockQ5_K*>(dst);
    for (uint32_t b = 0; b < nb; ++b) {
        const float* xb = src + b * 256u;
        float scales[8], mins[8];
        float max_scale = 0.0f, max_min = 0.0f;
        for (int j = 0; j < 8; ++j) {
            fit_qkx2_subblock(xb + j * 32, 31, scales[j], mins[j]);
            max_scale = std::max(max_scale, scales[j]);
            max_min   = std::max(max_min, mins[j]);
        }
        const float d_inv = (max_scale > 0.0f) ? (63.0f / max_scale) : 0.0f;
        const float m_inv = (max_min > 0.0f) ? (63.0f / max_min) : 0.0f;
        const float d     = max_scale / 63.0f;
        const float dmin  = max_min / 63.0f;
        blks[b].d    = strix::f32_to_fp16(d);
        blks[b].dmin = strix::f32_to_fp16(dmin);
        const float d_rt    = strix::fp16_to_f32(blks[b].d);
        const float dmin_rt = strix::fp16_to_f32(blks[b].dmin);

        uint8_t Ls[8], Lm[8];
        for (int j = 0; j < 8; ++j) {
            Ls[j] = static_cast<uint8_t>(std::clamp(static_cast<int>(std::llround(scales[j] * d_inv)), 0, 63));
            Lm[j] = static_cast<uint8_t>(std::clamp(static_cast<int>(std::llround(mins[j] * m_inv)), 0, 63));
        }
        pack_scales_min_k4(Ls, Lm, blks[b].scales);

        uint8_t q[256];
        for (int j = 0; j < 8; ++j) {
            const float sc = d_rt * static_cast<float>(Ls[j]);
            const float mn = dmin_rt * static_cast<float>(Lm[j]);
            const float isc = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
            for (int l = 0; l < 32; ++l) {
                q[j * 32 + l] = static_cast<uint8_t>(std::clamp(
                    static_cast<int>(std::llround((xb[j * 32 + l] + mn) * isc)), 0, 31));
            }
        }
        std::memset(blks[b].qh, 0, 32);
        uint8_t u1 = 1u, u2 = 2u;
        for (int j = 0; j < 4; ++j) {
            for (int l = 0; l < 32; ++l) {
                const uint8_t lo = q[j * 64 + l];
                const uint8_t hi = q[j * 64 + 32 + l];
                blks[b].qs[j * 32 + l] = static_cast<uint8_t>((lo & 0x0Fu) | ((hi & 0x0Fu) << 4));
                if (lo & 16u) blks[b].qh[l] |= u1;
                if (hi & 16u) blks[b].qh[l] |= u2;
            }
            u1 <<= 2;
            u2 <<= 2;
        }
    }
}

static float fit_sym_subblock(const float* x, int len, int nmin, int nmax) {
    float amax = 0.0f;
    float abs_max_val = 0.0f;
    for (int i = 0; i < len; ++i) {
        const float ax = std::fabs(x[i]);
        if (ax > amax) {
            amax = ax;
            abs_max_val = x[i];
        }
    }
    if (amax == 0.0f) return 0.0f;
    float iscale = static_cast<float>(nmin) / abs_max_val;
    float best_sc = 1.0f / iscale;
    float sum_lx = 0.0f, sum_l2 = 0.0f;
    for (int i = 0; i < len; ++i) {
        int l = std::clamp(static_cast<int>(std::llround(x[i] * iscale)), nmin, nmax);
        sum_lx += x[i] * static_cast<float>(l);
        sum_l2 += static_cast<float>(l * l);
    }
    if (sum_l2 > 0.0f) best_sc = sum_lx / sum_l2;
    // Second refinement pass
    if (std::fabs(best_sc) > 1e-12f) {
        const float isc2 = 1.0f / best_sc;
        float s1 = 0.0f, s2 = 0.0f;
        for (int i = 0; i < len; ++i) {
            int l = std::clamp(static_cast<int>(std::llround(x[i] * isc2)), nmin, nmax);
            s1 += x[i] * static_cast<float>(l);
            s2 += static_cast<float>(l * l);
        }
        if (s2 > 0.0f) best_sc = s1 / s2;
    }
    return best_sc;
}

void quantize_row_q6_k(const float* src, uint8_t* dst, uint32_t ne0) {
    const uint32_t nb = ne0 / 256u;
    auto* blks = reinterpret_cast<BlockQ6_K*>(dst);
    for (uint32_t b = 0; b < nb; ++b) {
        const float* xb = src + b * 256u;
        float fscales[16];
        float max_abs_sc = 0.0f;
        for (int s = 0; s < 16; ++s) {
            fscales[s] = fit_sym_subblock(xb + s * 16, 16, -32, 31);
            max_abs_sc = std::max(max_abs_sc, std::fabs(fscales[s]));
        }
        const float d = max_abs_sc / 127.0f;
        blks[b].d = strix::f32_to_fp16(d);
        const float d_rt = strix::fp16_to_f32(blks[b].d);
        const float d_inv = (d_rt > 0.0f) ? (1.0f / d_rt) : 0.0f;

        uint8_t uq[256];
        for (int s = 0; s < 16; ++s) {
            const int sc_i = std::clamp(static_cast<int>(std::llround(fscales[s] * d_inv)), -127, 127);
            blks[b].scales[s] = static_cast<int8_t>(sc_i);
            const float eff = d_rt * static_cast<float>(sc_i);
            const float inv = (std::fabs(eff) > 1e-12f) ? (1.0f / eff) : 0.0f;
            for (int l = 0; l < 16; ++l) {
                int q = std::clamp(static_cast<int>(std::llround(xb[s * 16 + l] * inv)), -32, 31);
                uq[s * 16 + l] = static_cast<uint8_t>(q + 32);
            }
        }
        for (int half = 0; half < 2; ++half) {
            const uint8_t* uh = uq + half * 128;
            uint8_t* ql = blks[b].ql + half * 64;
            uint8_t* qh = blks[b].qh + half * 32;
            for (int l = 0; l < 32; ++l) {
                const uint8_t q1 = uh[l +  0];
                const uint8_t q2 = uh[l + 32];
                const uint8_t q3 = uh[l + 64];
                const uint8_t q4 = uh[l + 96];
                ql[l +  0] = static_cast<uint8_t>((q1 & 0x0Fu) | ((q3 & 0x0Fu) << 4));
                ql[l + 32] = static_cast<uint8_t>((q2 & 0x0Fu) | ((q4 & 0x0Fu) << 4));
                qh[l]      = static_cast<uint8_t>(((q1 >> 4) & 3u) |
                                                  (((q2 >> 4) & 3u) << 2) |
                                                  (((q3 >> 4) & 3u) << 4) |
                                                  (((q4 >> 4) & 3u) << 6));
            }
        }
    }
}

static void dequant_q2_k_row_f32(const uint8_t* src, uint32_t ne0, float* dst) {
    const uint32_t nb = ne0 / 256u;
    const auto* blks = reinterpret_cast<const BlockQ2_K*>(src);
    for (uint32_t b = 0; b < nb; ++b) {
        const auto& blk = blks[b];
        const float d = strix::fp16_to_f32(blk.d);
        const float dmin = strix::fp16_to_f32(blk.dmin);
        float* y = dst + b * 256u;
        for (int n = 0; n < 2; ++n) {
            const uint8_t* q = blk.qs + n * 32;
            const uint8_t* sc = blk.scales + n * 8;
            for (int j = 0; j < 4; ++j) {
                const int shift = j * 2;
                for (int is = 0; is < 2; ++is) {
                    const uint8_t s = sc[j * 2 + is];
                    const float dl = d * static_cast<float>(s & 0x0Fu);
                    const float ml = dmin * static_cast<float>(s >> 4u);
                    const uint8_t* qp = q + is * 16;
                    for (int l = 0; l < 16; ++l) {
                        const int qv = (qp[l] >> shift) & 3;
                        y[n * 128 + j * 32 + is * 16 + l] = dl * static_cast<float>(qv) - ml;
                    }
                }
            }
        }
    }
}

static void fit_q2_subblock16(const float* x, float& out_scale, float& out_min) {
    float xmin = x[0], xmax = x[0];
    float w[16], sum_w = 0.0f, sum_wx = 0.0f, avg_x2 = 0.0f;
    for (int i = 0; i < 16; ++i) {
        xmin = std::min(xmin, x[i]);
        xmax = std::max(xmax, x[i]);
        avg_x2 += x[i] * x[i];
    }
    if (xmin > 0.0f) xmin = 0.0f;
    if (xmax <= xmin) {
        out_scale = 0.0f;
        out_min   = -xmin;
        return;
    }
    avg_x2 = std::sqrt(avg_x2 / 16.0f);
    for (int i = 0; i < 16; ++i) {
        w[i] = std::fabs(x[i]) + 0.25f * avg_x2 + 1e-6f;
        sum_w += w[i];
        sum_wx += w[i] * x[i];
    }
    float scale = (xmax - xmin) / 3.0f;
    float min_v = -xmin;
    float best_s = scale, best_m = min_v, best_err = 1e30f;
    for (int it = 0; it < 4; ++it) {
        const float iscale = (scale > 1e-12f) ? (1.0f / scale) : 0.0f;
        float sum_wl = 0.0f, sum_wl2 = 0.0f, sum_wxl = 0.0f, err = 0.0f;
        for (int i = 0; i < 16; ++i) {
            int l = std::clamp(static_cast<int>(std::llround((x[i] + min_v) * iscale)), 0, 3);
            float qv = static_cast<float>(l);
            float diff = qv * scale - min_v - x[i];
            err += w[i] * diff * diff;
            sum_wl += w[i] * qv;
            sum_wl2 += w[i] * qv * qv;
            sum_wxl += w[i] * x[i] * qv;
        }
        if (err < best_err) { best_err = err; best_s = scale; best_m = min_v; }
        const float D = sum_w * sum_wl2 - sum_wl * sum_wl;
        if (D > 1e-12f) {
            const float ns = (sum_w * sum_wxl - sum_wx * sum_wl) / D;
            const float nm = (sum_wl * sum_wxl - sum_wl2 * sum_wx) / D;
            if (ns > 0.0f && nm >= 0.0f) { scale = ns; min_v = nm; }
        }
    }
    out_scale = best_s;
    out_min   = best_m;
}

static void quantize_row_q2_k(const float* src, uint8_t* dst, uint32_t ne0) {
    const uint32_t nb = ne0 / 256u;
    auto* blks = reinterpret_cast<BlockQ2_K*>(dst);
    for (uint32_t b = 0; b < nb; ++b) {
        const float* xb = src + b * 256u;
        float fscales[16], fmins[16];
        float max_s = 0.0f, max_m = 0.0f;
        for (int s = 0; s < 16; ++s) {
            fit_q2_subblock16(xb + s * 16, fscales[s], fmins[s]);
            max_s = std::max(max_s, fscales[s]);
            max_m = std::max(max_m, fmins[s]);
        }
        const float d = max_s / 15.0f;
        const float dmin = max_m / 15.0f;
        blks[b].d = strix::f32_to_fp16(d);
        blks[b].dmin = strix::f32_to_fp16(dmin);
        const float dr = strix::fp16_to_f32(blks[b].d);
        const float dmr = strix::fp16_to_f32(blks[b].dmin);
        const float id = (dr > 0.0f) ? (1.0f / dr) : 0.0f;
        const float idm = (dmr > 0.0f) ? (1.0f / dmr) : 0.0f;

        std::memset(blks[b].qs, 0, 64);
        for (int s = 0; s < 16; ++s) {
            const int sc_q = std::clamp(static_cast<int>(std::llround(fscales[s] * id)), 0, 15);
            const int mn_q = std::clamp(static_cast<int>(std::llround(fmins[s] * idm)), 0, 15);
            blks[b].scales[s] = static_cast<uint8_t>((mn_q << 4) | sc_q);
            const float dl = dr * static_cast<float>(sc_q);
            const float ml = dmr * static_cast<float>(mn_q);
            const float inv = (dl > 0.0f) ? (1.0f / dl) : 0.0f;
            const int n = s >> 3;          // 0 or 1
            const int rem = s & 7;         // 0..7
            const int j = rem >> 1;        // 0..3 -> shift j*2
            const int is = rem & 1;        // 0 or 1 -> qs offset +16*is
            const int shift = j * 2;
            uint8_t* qp = blks[b].qs + n * 32 + is * 16;
            for (int l = 0; l < 16; ++l) {
                const int qv = (dl > 0.0f)
                    ? std::clamp(static_cast<int>(std::llround((xb[s * 16 + l] + ml) * inv)), 0, 3)
                    : 0;
                qp[l] |= static_cast<uint8_t>(qv << shift);
            }
        }
    }
}

static float fit_q3_subblock(const float* x, float& out_best_mse) {
    float amax = 0.0f;
    float signed_max = 0.0f;
    for (int i = 0; i < 16; ++i) {
        const float ax = std::fabs(x[i]);
        if (ax > amax) { amax = ax; signed_max = x[i]; }
    }
    if (amax == 0.0f) {
        out_best_mse = 0.0f;
        return 0.0f;
    }
    float best_sc = -signed_max / 4.0f;
    float best_err = 1e30f;
    // Grid search initial scale divisor around [-4..3] asymmetric range
    for (int dir = -1; dir <= 1; dir += 2) {
        for (float denom = 3.2f; denom <= 4.4f; denom += 0.25f) {
            float sc = (dir * amax) / denom;
            for (int it = 0; it < 3; ++it) {
                const float inv = (std::fabs(sc) > 1e-12f) ? (1.0f / sc) : 0.0f;
                float slx = 0.0f, sl2 = 0.0f;
                for (int i = 0; i < 16; ++i) {
                    int q = std::clamp(static_cast<int>(std::llround(x[i] * inv)), -4, 3);
                    slx += x[i] * static_cast<float>(q);
                    sl2 += static_cast<float>(q * q);
                }
                if (sl2 > 0.0f) sc = slx / sl2;
            }
            const float inv = (std::fabs(sc) > 1e-12f) ? (1.0f / sc) : 0.0f;
            float err = 0.0f;
            for (int i = 0; i < 16; ++i) {
                int q = std::clamp(static_cast<int>(std::llround(x[i] * inv)), -4, 3);
                float d = x[i] - sc * static_cast<float>(q);
                err += d * d;
            }
            if (err < best_err) {
                best_err = err;
                best_sc = sc;
            }
        }
    }
    out_best_mse = best_err;
    return best_sc;
}

void quantize_row_q3_k(const float* src, uint8_t* dst, uint32_t ne0) {
    const uint32_t nb = ne0 / 256u;
    auto* blks = reinterpret_cast<BlockQ3_K*>(dst);
    for (uint32_t b = 0; b < nb; ++b) {
        const float* xb = src + b * 256u;
        float fscales[16];
        float max_abs_sc = 0.0f;
        for (int s = 0; s < 16; ++s) {
            float mse_s = 0.0f;
            fscales[s] = fit_q3_subblock(xb + s * 16, mse_s);
            max_abs_sc = std::max(max_abs_sc, std::fabs(fscales[s]));
        }

        // Jointly refine global block scale d_all in [0.75..1.05] * (max_abs_sc / 31)
        float best_d = max_abs_sc / 31.0f;
        if (max_abs_sc > 0.0f) {
            float best_blk_err = 1e30f;
            for (float mult = 0.78f; mult <= 1.02f; mult += 0.04f) {
                const float d_try = (max_abs_sc / 31.0f) * mult;
                const uint16_t d16 = strix::f32_to_fp16(d_try);
                const float d_rt = strix::fp16_to_f32(d16);
                const float d_inv = (d_rt > 0.0f) ? (1.0f / d_rt) : 0.0f;
                float blk_err = 0.0f;
                for (int s = 0; s < 16; ++s) {
                    const int sc_s = std::clamp(static_cast<int>(std::llround(fscales[s] * d_inv)), -32, 31);
                    const float eff = d_rt * static_cast<float>(sc_s);
                    const float inv = (std::fabs(eff) > 1e-12f) ? (1.0f / eff) : 0.0f;
                    for (int l = 0; l < 16; ++l) {
                        int q = std::clamp(static_cast<int>(std::llround(xb[s * 16 + l] * inv)), -4, 3);
                        float diff = xb[s * 16 + l] - eff * static_cast<float>(q);
                        blk_err += diff * diff;
                    }
                }
                if (blk_err < best_blk_err) {
                    best_blk_err = blk_err;
                    best_d = d_try;
                }
            }
        }

        blks[b].d = strix::f32_to_fp16(best_d);
        const float d_rt = strix::fp16_to_f32(blks[b].d);
        const float d_inv = (d_rt > 0.0f) ? (1.0f / d_rt) : 0.0f;

        uint8_t sc_u[16];
        uint8_t q_u[256];
        for (int s = 0; s < 16; ++s) {
            const int sc_s = std::clamp(static_cast<int>(std::llround(fscales[s] * d_inv)), -32, 31);
            sc_u[s] = static_cast<uint8_t>(sc_s + 32);
            const float eff = d_rt * static_cast<float>(sc_s);
            const float inv = (std::fabs(eff) > 1e-12f) ? (1.0f / eff) : 0.0f;
            for (int l = 0; l < 16; ++l) {
                int q = std::clamp(static_cast<int>(std::llround(xb[s * 16 + l] * inv)), -4, 3);
                q_u[s * 16 + l] = static_cast<uint8_t>(q + 4);
            }
        }

        uint32_t raw[3] = {0u, 0u, 0u};
        auto* r0 = reinterpret_cast<uint8_t*>(&raw[0]);
        auto* r1 = reinterpret_cast<uint8_t*>(&raw[1]);
        auto* r2 = reinterpret_cast<uint8_t*>(&raw[2]);
        for (int i = 0; i < 4; ++i) {
            r0[i] = static_cast<uint8_t>((sc_u[i] & 0x0Fu) | ((sc_u[i + 8] & 0x0Fu) << 4));
            r1[i] = static_cast<uint8_t>((sc_u[i + 4] & 0x0Fu) | ((sc_u[i + 12] & 0x0Fu) << 4));
            r2[i] = static_cast<uint8_t>(((sc_u[i] >> 4) & 3u) |
                                         (((sc_u[i + 4] >> 4) & 3u) << 2) |
                                         (((sc_u[i + 8] >> 4) & 3u) << 4) |
                                         (((sc_u[i + 12] >> 4) & 3u) << 6));
        }
        std::memcpy(blks[b].scales, raw, 12);
        std::memset(blks[b].qs, 0, 64);
        std::memset(blks[b].hmask, 0, 32);

        uint8_t m = 1u;
        for (int half = 0; half < 2; ++half) {
            uint8_t* qp = blks[b].qs + half * 32;
            const uint8_t* uh = q_u + half * 128;
            int shift = 0;
            for (int j = 0; j < 4; ++j) {
                for (int l = 0; l < 16; ++l) {
                    const uint8_t v0 = uh[j * 32 + l];
                    const uint8_t v1 = uh[j * 32 + 16 + l];
                    qp[l +  0] |= static_cast<uint8_t>((v0 & 3u) << shift);
                    qp[l + 16] |= static_cast<uint8_t>((v1 & 3u) << shift);
                    if (v0 & 4u) blks[b].hmask[l +  0] |= m;
                    if (v1 & 4u) blks[b].hmask[l + 16] |= m;
                }
                shift += 2;
                m <<= 1;
            }
        }
    }
}

bool parse_ggml_type(const std::string& s, strix::GgmlType& out_t) {
    if (s == "Q8_0") { out_t = strix::GgmlType::Q8_0; return true; }
    if (s == "Q6_K") { out_t = strix::GgmlType::Q6_K; return true; }
    if (s == "Q5_K") { out_t = strix::GgmlType::Q5_K; return true; }
    if (s == "Q4_K") { out_t = strix::GgmlType::Q4_K; return true; }
    if (s == "Q3_K") { out_t = strix::GgmlType::Q3_K; return true; }
    if (s == "Q2_K") { out_t = strix::GgmlType::Q2_K; return true; }
    return false;
}

void quantize_row_dispatch(strix::GgmlType t, const float* src, uint8_t* dst, uint32_t ne0) {
    switch (t) {
    case strix::GgmlType::Q8_0: quantize_row_q8_0(src, dst, ne0); break;
    case strix::GgmlType::Q6_K: quantize_row_q6_k(src, dst, ne0); break;
    case strix::GgmlType::Q5_K: quantize_row_q5_k(src, dst, ne0); break;
    case strix::GgmlType::Q4_K: quantize_row_q4_k(src, dst, ne0); break;
    case strix::GgmlType::Q3_K: quantize_row_q3_k(src, dst, ne0); break;
    case strix::GgmlType::Q2_K: quantize_row_q2_k(src, dst, ne0); break;
    default: break;
    }
}

// ============================================================================
// 1. Self-Test: Vulkan cmd_linear cosine gate against FP32 CPU dot product
// ============================================================================
int run_self_test() {
    strix::VkRuntime rt;
    std::string err;
    if (!rt.init(0, &err)) {
        std::fprintf(stderr, "[varquant-selftest] VkRuntime init failed: %s\n", err.c_str());
        return 1;
    }
    strix::VkKernelDispatch vk;
    if (!vk.init(&rt, STRIX_DEFAULT_SHADER_DIR, &err)) {
        std::fprintf(stderr, "[varquant-selftest] VkKernelDispatch init failed: %s\n", err.c_str());
        return 1;
    }

    const uint32_t K = 3072u;
    const uint32_t N = 512u;
    const uint32_t B = 4u;
    std::mt19937 rng(20261218u);
    std::normal_distribution<float> nd(0.0f, 0.25f);
    std::vector<float> w_clean(static_cast<size_t>(N) * K);
    std::vector<float> x_f32(static_cast<size_t>(B) * K);
    for (float& v : w_clean) v = nd(rng);
    for (float& v : x_f32) v = nd(rng);
    std::vector<float> w_spiked = w_clean;
    for (size_t i = 0; i < w_spiked.size(); i += 193) w_spiked[i] *= 4.5f;

    strix::VkMegaArena arena;
    arena.init(&rt, 128ULL << 20, false, false);
    auto b_x    = arena.alloc_copy(x_f32.data(), x_f32.size() * sizeof(float), 256);
    auto b_q8q  = arena.alloc(B * K, 256);
    auto b_q8ds = arena.alloc(B * (K / 32u) * 2u * sizeof(float), 256);
    auto b_y    = arena.alloc_host(B * N * sizeof(float), 256);
    VkCommandBuffer cb = rt.alloc_command_buffer();

    struct Gate { strix::GgmlType type; const char* name; double min_clean; double min_spiked; };
    const Gate gates[] = {
        {strix::GgmlType::Q8_0, "Q8_0", 0.9999, 0.9999},
        {strix::GgmlType::Q6_K, "Q6_K", 0.9994, 0.9994},
        {strix::GgmlType::Q5_K, "Q5_K", 0.9985, 0.9985},
        {strix::GgmlType::Q4_K, "Q4_K", 0.9965, 0.9965},
        {strix::GgmlType::Q3_K, "Q3_K", 0.9895, 0.9880},
        {strix::GgmlType::Q2_K, "Q2_K", 0.9550, 0.9400},
    };

    auto cosine = [](const float* a, const float* b, uint32_t cnt) -> double {
        double dot = 0.0, na = 0.0, nb = 0.0;
        for (uint32_t i = 0; i < cnt; ++i) {
            dot += static_cast<double>(a[i]) * b[i];
            na  += static_cast<double>(a[i]) * a[i];
            nb  += static_cast<double>(b[i]) * b[i];
        }
        return (na > 0.0 && nb > 0.0) ? (dot / (std::sqrt(na) * std::sqrt(nb))) : 0.0;
    };

    bool all_ok = true;
    auto run_matrix = [&](const char* label, const std::vector<float>& w_f32, bool is_spiked) {
        std::vector<float> ref_y(B * N, 0.0f);
        for (uint32_t b = 0; b < B; ++b) {
            for (uint32_t n = 0; n < N; ++n) {
                double s = 0.0;
                const float* xp = x_f32.data() + b * K;
                const float* wp = w_f32.data() + static_cast<size_t>(n) * K;
                for (uint32_t k = 0; k < K; ++k) s += static_cast<double>(xp[k]) * wp[k];
                ref_y[b * N + n] = static_cast<float>(s);
            }
        }

        for (const auto& g : gates) {
            const size_t rb = strix::ggml_row_bytes(g.type, K);
            std::vector<uint8_t> packed(N * rb);
            std::vector<float> deq_w(static_cast<size_t>(N) * K);
            double mse_w = 0.0, var_w = 0.0;
            for (uint32_t r = 0; r < N; ++r) {
                const float* src = w_f32.data() + static_cast<size_t>(r) * K;
                uint8_t* dst = packed.data() + static_cast<size_t>(r) * rb;
                float* dr = deq_w.data() + static_cast<size_t>(r) * K;
                quantize_row_dispatch(g.type, src, dst, K);
                if (g.type == strix::GgmlType::Q2_K)
                    dequant_q2_k_row_f32(dst, K, dr);
                else
                    strix::avx512::extract_embedding_row(g.type, dst, 0, static_cast<int32_t>(K), dr);
                for (uint32_t k = 0; k < K; ++k) {
                    const double d = static_cast<double>(src[k]) - dr[k];
                    mse_w += d * d;
                    var_w += static_cast<double>(src[k]) * src[k];
                }
            }

            std::vector<float> deq_y(B * N, 0.0f);
            for (uint32_t b = 0; b < B; ++b) {
                for (uint32_t n = 0; n < N; ++n) {
                    double s = 0.0;
                    const float* xp = x_f32.data() + b * K;
                    const float* wp = deq_w.data() + static_cast<size_t>(n) * K;
                    for (uint32_t k = 0; k < K; ++k) s += static_cast<double>(xp[k]) * wp[k];
                    deq_y[b * N + n] = static_cast<float>(s);
                }
            }

            auto b_w = arena.alloc_copy(packed.data(), packed.size(), 256);
            strix::TensorRef w_ref{b_w.bda, b_w.host_ptr, g.type, {K, N, 1, 1}, packed.size()};

            auto eval_batch = [&](uint32_t ub, double& out_ref_cos, double& out_deq_cos) {
                rt.begin_cmd(cb, true);
                vk.invalidate_q8();
                vk.cmd_linear(cb, w_ref, b_x.bda, b_q8q.bda, b_q8ds.bda, b_y.bda, ub, false);
                rt.cmd_barrier_host_read(cb);
                rt.end_cmd(cb);
                rt.submit_and_wait(cb);
                const float* yp = static_cast<const float*>(b_y.host_ptr);
                out_ref_cos = cosine(yp, ref_y.data(), ub * N);
                out_deq_cos = cosine(yp, deq_y.data(), ub * N);
            };

            double ref_b1 = 0.0, deq_b1 = 0.0, ref_b4 = 0.0, deq_b4 = 0.0;
            eval_batch(1u, ref_b1, deq_b1);
            eval_batch(4u, ref_b4, deq_b4);
            const double min_fp32 = is_spiked ? g.min_spiked : g.min_clean;
            const bool pass = (ref_b1 >= min_fp32 && ref_b4 >= min_fp32 &&
                               deq_b1 >= 0.9997   && deq_b4 >= 0.9997);
            if (!pass) all_ok = false;
            std::printf("[%s][%-6s] %-4s | mse=%.6f | fp32_cos(1,4)=(%.6f,%.6f >= %.4f) | parity(1,4)=(%.6f,%.6f >= 0.9997)\n",
                        pass ? "PASS" : "FAIL", label, g.name, mse_w / std::max(var_w, 1e-12),
                        ref_b1, ref_b4, min_fp32, deq_b1, deq_b4);
        }
    };

    run_matrix("clean", w_clean, false);
    run_matrix("spiked", w_spiked, true);

    rt.free_command_buffer(cb);
    arena.destroy();
    vk.destroy();
    rt.destroy();
    return all_ok ? 0 : 1;
}

// ============================================================================
// 2. Profile Sensitivity -> JSON for 7-node Glacier.Eigenswarm solver
// ============================================================================
int run_profile_sensitivity(const std::string& gguf_path, const std::string& out_json) {
    strix::GgufArchive gguf;
    std::string err;
    if (!gguf.open(gguf_path, &err)) {
        std::fprintf(stderr, "[profile-sens] Failed to open %s: %s\n", gguf_path.c_str(), err.c_str());
        return 1;
    }

    struct SensRow {
        std::string name;
        int32_t     layer = -1;
        std::string role;
        uint32_t    ne0 = 0;
        uint32_t    ne1 = 0;
        uint64_t    elems = 0;
        uint64_t    q8_bytes = 0;
        bool        quantizable = false;
        double      kurtosis = 3.0;
        double      rms = 0.0;
        double      mse_q6 = 0.0, mse_q5 = 0.0, mse_q4 = 0.0, mse_q3 = 0.0;
        double      cos_q6 = 1.0, cos_q5 = 1.0, cos_q4 = 1.0, cos_q3 = 1.0;
    };

    const auto& tensors = gguf.tensors();
    std::vector<SensRow> results(tensors.size());
    std::atomic<size_t> next_idx{0};
    const int n_threads = std::max(1u, std::min(16u, std::thread::hardware_concurrency()));

    auto parse_layer_role = [](const std::string& name, int32_t& out_layer, std::string& out_role) {
        out_layer = -1;
        out_role = name;
        if (name.rfind("blk.", 0) == 0) {
            size_t dot = name.find('.', 4);
            if (dot != std::string::npos) {
                out_layer = std::atoi(name.substr(4, dot - 4).c_str());
                out_role = name.substr(dot + 1);
            }
        }
    };

    auto worker = [&]() {
        std::vector<float> orig, deq;
        std::vector<uint8_t> tmp;
        while (true) {
            size_t idx = next_idx.fetch_add(1);
            if (idx >= tensors.size()) break;
            const auto& ti = tensors[idx];
            SensRow sr{};
            sr.name = ti.name;
            parse_layer_role(ti.name, sr.layer, sr.role);
            sr.ne0 = static_cast<uint32_t>(ti.ne[0]);
            sr.ne1 = static_cast<uint32_t>(ti.ne[1]);
            sr.elems = static_cast<uint64_t>(ti.ne[0]) * ti.ne[1];
            sr.q8_bytes = ti.byte_size;

            const bool is_emb = (ti.name == "token_embd.weight");
            sr.quantizable = (!is_emb && ti.type == strix::GgmlType::Q8_0 && ti.n_dims == 2 &&
                              sr.ne0 >= 256u && (sr.ne0 % 256u) == 0u && ti.host_ptr != nullptr);
            if (!sr.quantizable) {
                results[idx] = std::move(sr);
                continue;
            }

            const uint32_t stride_rows = (sr.ne1 > 8192u) ? 16u : ((sr.ne1 >= 1024u) ? 4u : 1u);
            const size_t src_row_b = strix::ggml_row_bytes(strix::GgmlType::Q8_0, sr.ne0);
            orig.resize(sr.ne0);
            deq.resize(sr.ne0);

            auto eval_t = [&](strix::GgmlType qt, double& out_rel_mse, double& out_cos) {
                const size_t dst_rb = strix::ggml_row_bytes(qt, sr.ne0);
                tmp.resize(dst_rb);
                double sum_sq = 0.0, sum_err = 0.0, dot = 0.0, na = 0.0, nb = 0.0;
                double m2 = 0.0, m4 = 0.0;
                uint64_t cnt = 0;
                for (uint32_t r = 0; r < sr.ne1; r += stride_rows) {
                    const uint8_t* rp = static_cast<const uint8_t*>(ti.host_ptr) + static_cast<size_t>(r) * src_row_b;
                    dequant_q8_0_row_f32(rp, sr.ne0, orig.data());
                    quantize_row_dispatch(qt, orig.data(), tmp.data(), sr.ne0);
                    strix::avx512::extract_embedding_row(qt, tmp.data(), 0, static_cast<int32_t>(sr.ne0), deq.data());
                    for (uint32_t k = 0; k < sr.ne0; ++k) {
                        const double a = orig[k];
                        const double b = deq[k];
                        const double d = a - b;
                        sum_sq  += a * a;
                        sum_err += d * d;
                        dot += a * b;
                        na  += a * a;
                        nb  += b * b;
                        const double a2 = a * a;
                        m2 += a2;
                        m4 += a2 * a2;
                        ++cnt;
                    }
                }
                if (qt == strix::GgmlType::Q6_K && cnt > 0 && sum_sq > 0.0) {
                    const double ex2 = m2 / static_cast<double>(cnt);
                    const double ex4 = m4 / static_cast<double>(cnt);
                    sr.rms = std::sqrt(ex2);
                    sr.kurtosis = ex4 / std::max(ex2 * ex2, 1e-24);
                }
                out_rel_mse = sum_err / std::max(sum_sq, 1e-18);
                out_cos     = (na > 0.0 && nb > 0.0) ? (dot / (std::sqrt(na) * std::sqrt(nb))) : 1.0;
            };

            eval_t(strix::GgmlType::Q6_K, sr.mse_q6, sr.cos_q6);
            eval_t(strix::GgmlType::Q5_K, sr.mse_q5, sr.cos_q5);
            eval_t(strix::GgmlType::Q4_K, sr.mse_q4, sr.cos_q4);
            eval_t(strix::GgmlType::Q3_K, sr.mse_q3, sr.cos_q3);
            results[idx] = std::move(sr);
        }
    };

    std::vector<std::thread> threads;
    for (int t = 0; t < n_threads; ++t) threads.emplace_back(worker);
    for (auto& th : threads) th.join();

    FILE* jf = std::fopen(out_json.c_str(), "wb");
    if (!jf) {
        std::fprintf(stderr, "[profile-sens] Cannot write %s\n", out_json.c_str());
        return 1;
    }
    std::fprintf(jf, "{\n  \"source_gguf\": \"%s\",\n  \"tensors\": [\n", gguf_path.c_str());
    for (size_t i = 0; i < results.size(); ++i) {
        const auto& s = results[i];
        std::fprintf(jf,
                     "    {\"name\": \"%s\", \"layer\": %d, \"role\": \"%s\", \"ne0\": %u, \"ne1\": %u, "
                     "\"elems\": %llu, \"q8_bytes\": %llu, \"quantizable\": %s, \"rms\": %.8f, \"kurtosis\": %.4f, "
                     "\"rel_mse\": {\"Q6_K\": %.8e, \"Q5_K\": %.8e, \"Q4_K\": %.8e, \"Q3_K\": %.8e}, "
                     "\"cos\": {\"Q6_K\": %.7f, \"Q5_K\": %.7f, \"Q4_K\": %.7f, \"Q3_K\": %.7f}}%s\n",
                     s.name.c_str(), s.layer, s.role.c_str(), s.ne0, s.ne1,
                     static_cast<unsigned long long>(s.elems), static_cast<unsigned long long>(s.q8_bytes),
                     s.quantizable ? "true" : "false", s.rms, s.kurtosis,
                     s.mse_q6, s.mse_q5, s.mse_q4, s.mse_q3,
                     s.cos_q6, s.cos_q5, s.cos_q4, s.cos_q3,
                     (i + 1 < results.size()) ? "," : "");
    }
    std::fprintf(jf, "  ]\n}\n");
    std::fclose(jf);
    std::printf("[profile-sens] Profiled %zu tensors -> %s\n", results.size(), out_json.c_str());
    gguf.close();
    return 0;
}

// ============================================================================
// 3. Raw GGUF v3 KV Extractor + Variable-Quant Plan Repacker
// ============================================================================
static size_t gguf_scalar_size(uint32_t vtype) {
    switch (vtype) {
    case 0: case 1: case 7: return 1; // u8, i8, bool
    case 2: case 3:         return 2; // u16, i16
    case 4: case 5: case 6: return 4; // u32, i32, f32
    case 10: case 11: case 12: return 8; // u64, i64, f64
    default: return 0;
    }
}

static bool skip_gguf_value(const uint8_t* base, size_t fsize, size_t& pos, uint32_t vtype) {
    if (vtype == 8u) { // STRING
        if (pos + 8 > fsize) return false;
        uint64_t len = 0;
        std::memcpy(&len, base + pos, 8);
        pos += 8;
        if (pos + len > fsize) return false;
        pos += static_cast<size_t>(len);
        return true;
    }
    if (vtype == 9u) { // ARRAY
        if (pos + 12 > fsize) return false;
        uint32_t et = 0;
        uint64_t len = 0;
        std::memcpy(&et, base + pos, 4);
        std::memcpy(&len, base + pos + 4, 8);
        pos += 12;
        const size_t ss = gguf_scalar_size(et);
        if (ss > 0) {
            if (len > (fsize - pos) / ss) return false;
            pos += static_cast<size_t>(len) * ss;
            return true;
        }
        for (uint64_t i = 0; i < len; ++i) {
            if (!skip_gguf_value(base, fsize, pos, et)) return false;
        }
        return true;
    }
    const size_t ss = gguf_scalar_size(vtype);
    if (ss == 0 || pos + ss > fsize) return false;
    pos += ss;
    return true;
}

static std::unordered_map<std::string, strix::GgmlType> parse_plan_json(const std::string& path) {
    std::unordered_map<std::string, strix::GgmlType> mp;
    std::ifstream ifs(path);
    if (!ifs) return mp;
    std::string text((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());

    size_t search_start = 0;
    size_t ak = text.find("\"assignments\"");
    if (ak != std::string::npos) {
        size_t ob = text.find('{', ak);
        if (ob != std::string::npos) search_start = ob + 1;
    }

    size_t pos = search_start;
    while (pos < text.size()) {
        size_t q0 = text.find('"', pos);
        if (q0 == std::string::npos) break;
        size_t q1 = text.find('"', q0 + 1);
        if (q1 == std::string::npos) break;
        std::string key = text.substr(q0 + 1, q1 - q0 - 1);
        size_t colon = q1 + 1;
        while (colon < text.size() && std::isspace(static_cast<unsigned char>(text[colon]))) ++colon;
        if (colon >= text.size() || text[colon] != ':') {
            pos = q1 + 1;
            continue;
        }
        size_t v0 = text.find_first_not_of(" \t\r\n", colon + 1);
        if (v0 != std::string::npos && text[v0] == '"') {
            size_t v1 = text.find('"', v0 + 1);
            if (v1 == std::string::npos) break;
            std::string val = text.substr(v0 + 1, v1 - v0 - 1);
            strix::GgmlType gt{};
            if (parse_ggml_type(val, gt)) {
                mp[key] = gt;
            }
            pos = v1 + 1;
        } else {
            pos = colon + 1;
        }
    }
    return mp;
}

int run_repack_plan(const std::string& plan_path, const std::string& in_gguf, const std::string& out_gguf) {
    auto t0 = std::chrono::steady_clock::now();
    auto plan = parse_plan_json(plan_path);
    if (plan.empty()) {
        std::fprintf(stderr, "[repack] No valid tensor assignments parsed from %s\n", plan_path.c_str());
        return 1;
    }

    strix::GgufArchive gguf;
    std::string err;
    if (!gguf.open(in_gguf, &err) || gguf.files().empty()) {
        std::fprintf(stderr, "[repack] Failed to open %s: %s\n", in_gguf.c_str(), err.c_str());
        return 1;
    }
    const auto& mf = gguf.files()[0];
    const uint8_t* base = mf.mmap_base;
    const size_t fsize = mf.file_size;
    if (!base || fsize < 24 || std::memcmp(base, "GGUF", 4) != 0) {
        std::fprintf(stderr, "[repack] Invalid GGUF header in %s\n", in_gguf.c_str());
        return 1;
    }

    uint64_t kv_count = 0;
    std::memcpy(&kv_count, base + 16, 8);
    size_t pos = 24;
    for (uint64_t i = 0; i < kv_count; ++i) {
        if (!skip_gguf_value(base, fsize, pos, 8u)) {
            std::fprintf(stderr, "[repack] Failed parsing GGUF KV key #%llu\n", static_cast<unsigned long long>(i));
            return 1;
        }
        if (pos + 4 > fsize) return 1;
        uint32_t vtype = 0;
        std::memcpy(&vtype, base + pos, 4);
        pos += 4;
        if (!skip_gguf_value(base, fsize, pos, vtype)) {
            std::fprintf(stderr, "[repack] Failed parsing GGUF KV val #%llu\n", static_cast<unsigned long long>(i));
            return 1;
        }
    }
    const size_t kv_end_offset = pos;
    const uint64_t align = std::max<uint64_t>(32u, mf.alignment);
    const auto& tensors = gguf.tensors();

    struct OutTensorPlan {
        const strix::GgufTensorInfo* src;
        strix::GgmlType dst_type;
        uint64_t        dst_bytes;
        uint64_t        dst_rel_offset;
        bool            requantize;
    };
    std::vector<OutTensorPlan> out_plans;
    out_plans.reserve(tensors.size());

    uint64_t cur_rel = 0;
    uint64_t src_total_b = 0;
    uint64_t dst_total_b = 0;
    for (const auto& ti : tensors) {
        strix::GgmlType dst_t = ti.type;
        bool rq = false;
        auto it = plan.find(ti.name);
        if (it != plan.end() && it->second != ti.type && ti.type == strix::GgmlType::Q8_0 &&
            ti.n_dims == 2 && ti.ne[0] >= 256 && (ti.ne[0] % 256) == 0 && ti.name != "token_embd.weight") {
            dst_t = it->second;
            rq = true;
        }
        const uint64_t nb = static_cast<uint64_t>(
            strix::ggml_tensor_bytes(dst_t, ti.ne[0], ti.ne[1], ti.ne[2], ti.ne[3]));
        const uint64_t aligned_off = (cur_rel + align - 1u) & ~(align - 1u);
        out_plans.push_back(OutTensorPlan{&ti, dst_t, nb, aligned_off, rq});
        cur_rel = aligned_off + nb;
        src_total_b += ti.byte_size;
        dst_total_b += nb;
    }

    // Build tensor info header block
    std::vector<uint8_t> info_buf;
    info_buf.reserve(tensors.size() * 64);
    auto push_bytes = [&](const void* p, size_t n) {
        const auto* bp = static_cast<const uint8_t*>(p);
        info_buf.insert(info_buf.end(), bp, bp + n);
    };
    for (const auto& op : out_plans) {
        const uint64_t nlen = static_cast<uint64_t>(op.src->name.size());
        push_bytes(&nlen, 8);
        push_bytes(op.src->name.data(), op.src->name.size());
        push_bytes(&op.src->n_dims, 4);
        for (uint32_t d = 0; d < op.src->n_dims; ++d) {
            push_bytes(&op.src->ne[d], 8);
        }
        const uint32_t tt = static_cast<uint32_t>(op.dst_type);
        push_bytes(&tt, 4);
        push_bytes(&op.dst_rel_offset, 8);
    }

    const uint64_t hdr_total = static_cast<uint64_t>(kv_end_offset) + info_buf.size();
    const uint64_t data_start = (hdr_total + align - 1u) & ~(align - 1u);

    FILE* fout = std::fopen(out_gguf.c_str(), "wb");
    if (!fout) {
        std::fprintf(stderr, "[repack] Cannot open output %s\n", out_gguf.c_str());
        return 1;
    }
    if (std::fwrite(base, 1, kv_end_offset, fout) != kv_end_offset ||
        std::fwrite(info_buf.data(), 1, info_buf.size(), fout) != info_buf.size()) {
        std::fclose(fout);
        return 1;
    }
    if (data_start > hdr_total) {
        std::vector<uint8_t> pad(static_cast<size_t>(data_start - hdr_total), 0u);
        std::fwrite(pad.data(), 1, pad.size(), fout);
    }

    const int n_threads = std::max(1u, std::min(16u, std::thread::hardware_concurrency()));
    uint64_t cur_file_pos = data_start;
    std::vector<uint8_t> dst_buf;

    for (size_t ti_idx = 0; ti_idx < out_plans.size(); ++ti_idx) {
        const auto& op = out_plans[ti_idx];
        const uint64_t target_pos = data_start + op.dst_rel_offset;
        if (target_pos > cur_file_pos) {
            std::vector<uint8_t> pad(static_cast<size_t>(target_pos - cur_file_pos), 0u);
            std::fwrite(pad.data(), 1, pad.size(), fout);
            cur_file_pos = target_pos;
        }
        if (!op.requantize) {
            std::fwrite(op.src->host_ptr, 1, op.dst_bytes, fout);
        } else {
            const uint32_t ne0 = static_cast<uint32_t>(op.src->ne[0]);
            const uint32_t ne1 = static_cast<uint32_t>(op.src->ne[1]);
            const size_t src_rb = strix::ggml_row_bytes(strix::GgmlType::Q8_0, ne0);
            const size_t dst_rb = strix::ggml_row_bytes(op.dst_type, ne0);
            dst_buf.resize(op.dst_bytes);
            std::atomic<uint32_t> row_cursor{0};
            auto qworker = [&]() {
                std::vector<float> tmp_f32(ne0);
                while (true) {
                    const uint32_t r = row_cursor.fetch_add(16u);
                    if (r >= ne1) break;
                    const uint32_t r_end = std::min(ne1, r + 16u);
                    for (uint32_t row = r; row < r_end; ++row) {
                        const uint8_t* sp = static_cast<const uint8_t*>(op.src->host_ptr) + static_cast<size_t>(row) * src_rb;
                        uint8_t* dp = dst_buf.data() + static_cast<size_t>(row) * dst_rb;
                        dequant_q8_0_row_f32(sp, ne0, tmp_f32.data());
                        quantize_row_dispatch(op.dst_type, tmp_f32.data(), dp, ne0);
                    }
                }
            };
            if (ne1 >= 64u) {
                std::vector<std::thread> workers;
                for (int t = 0; t < n_threads; ++t) workers.emplace_back(qworker);
                for (auto& th : workers) th.join();
            } else {
                std::vector<float> tmp_f32(ne0);
                for (uint32_t row = 0; row < ne1; ++row) {
                    const uint8_t* sp = static_cast<const uint8_t*>(op.src->host_ptr) + static_cast<size_t>(row) * src_rb;
                    uint8_t* dp = dst_buf.data() + static_cast<size_t>(row) * dst_rb;
                    dequant_q8_0_row_f32(sp, ne0, tmp_f32.data());
                    quantize_row_dispatch(op.dst_type, tmp_f32.data(), dp, ne0);
                }
            }
            std::fwrite(dst_buf.data(), 1, op.dst_bytes, fout);
        }
        cur_file_pos += op.dst_bytes;
    }
    std::fclose(fout);
    gguf.close();

    // Verify output GGUF opens cleanly and metadata matches
    strix::GgufArchive verify;
    if (!verify.open(out_gguf, &err) || verify.tensors().size() != out_plans.size()) {
        std::fprintf(stderr, "[repack] Output verification FAILED on %s: %s\n", out_gguf.c_str(), err.c_str());
        return 1;
    }
    verify.close();

    const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("[repack] Wrote %s in %.2fs | src=%.3f GiB -> dst=%.3f GiB (-%.2f%%)\n",
                out_gguf.c_str(), sec,
                src_total_b / 1073741824.0,
                dst_total_b / 1073741824.0,
                100.0 * (1.0 - static_cast<double>(dst_total_b) / static_cast<double>(src_total_b)));
    return 0;
}

} // anonymous namespace

int main(int argc, char** argv) {
    bool self_test = false;
    std::string profile_in;
    std::string plan_path;
    std::string in_gguf;
    std::string out_path;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next_val = [&]() -> std::string {
            if (i + 1 >= argc) { std::fprintf(stderr, "Missing value for %s\n", a.c_str()); std::exit(2); }
            return argv[++i];
        };
        if (a == "--self-test") self_test = true;
        else if (a == "--profile-sensitivity") profile_in = next_val();
        else if (a == "--repack-plan") plan_path = next_val();
        else if (a == "-i" || a == "--input") in_gguf = next_val();
        else if (a == "-o" || a == "--output") out_path = next_val();
    }

    if (self_test) {
        return run_self_test();
    }
    if (!profile_in.empty() && !out_path.empty()) {
        return run_profile_sensitivity(profile_in, out_path);
    }
    if (!plan_path.empty() && !in_gguf.empty() && !out_path.empty()) {
        return run_repack_plan(plan_path, in_gguf, out_path);
    }

    std::fprintf(stderr,
        "Usage:\n"
        "  %s --self-test\n"
        "  %s --profile-sensitivity <Core-Q8_0.gguf> -o <sens.json>\n"
        "  %s --repack-plan <plan.json> -i <Core-Q8_0.gguf> -o <Core-VQ.gguf>\n",
        argv[0], argv[0], argv[0]);
    return 2;
}
