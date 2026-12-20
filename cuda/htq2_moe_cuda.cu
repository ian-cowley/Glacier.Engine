#include "strix/htq2_format.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <vector>

#define CUDA_CHECK(call)                                                                   \
    do {                                                                                   \
        cudaError_t err__ = (call);                                                        \
        if (err__ != cudaSuccess) {                                                        \
            std::fprintf(stderr, "[cuda-bench] CUDA error %s:%d: %s\n", __FILE__, __LINE__, \
                         cudaGetErrorString(err__));                                       \
            std::exit(1);                                                                  \
        }                                                                                  \
    } while (0)

namespace {

constexpr uint32_t kDim = 5120;
constexpr uint32_t kInter = 2304;
constexpr uint32_t kTopK = 6;
constexpr float kSwigluLimit = 10.0f;
constexpr float kRoutedScale = 1.5f;

__constant__ float d_htq2_lut[4] = {-1.5104176f, -0.4527800f, 0.4527800f, 1.5104176f};

__device__ __forceinline__ float warp_reduce_sum(float val) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xFFFFFFFFu, val, offset);
    }
    return val;
}

__device__ __forceinline__ float4 decode_byte_weights(uint32_t bval) {
    return make_float4(
        d_htq2_lut[bval & 3u],
        d_htq2_lut[(bval >> 2) & 3u],
        d_htq2_lut[(bval >> 4) & 3u],
        d_htq2_lut[(bval >> 6) & 3u]
    );
}

__device__ __forceinline__ float eval_swiglu(float g_tot, float u_tot, float limit) {
    const float gc = fminf(g_tot, limit);
    const float uc = fminf(fmaxf(u_tot, -limit), limit);
    return (gc / (1.0f + expf(-gc))) * uc;
}

__device__ __forceinline__ float dot_f4(const float4& a, const float4& b) {
    return fmaf(a.x, b.x, fmaf(a.y, b.y, fmaf(a.z, b.z, a.w * b.w)));
}

__global__ void wht64_kernel(const float* __restrict__ src, float* __restrict__ dst) {
    __shared__ float s[64];
    const uint32_t t = threadIdx.x;
    const uint32_t base = blockIdx.x * 64u;
    s[t] = src[base + t];
    __syncthreads();

    for (uint32_t stride = 1u; stride < 64u; stride <<= 1) {
        if (t < 32u) {
            const uint32_t blk = t / stride;
            const uint32_t off = t & (stride - 1u);
            const uint32_t i0 = (blk << 1) * stride + off;
            const uint32_t i1 = i0 + stride;
            const float a = s[i0];
            const float b = s[i1];
            s[i0] = a + b;
            s[i1] = a - b;
        }
        __syncthreads();
    }
    dst[base + t] = s[t] * 0.125f;
}

// Each warp computes 1 output row n across K/32 uint2 chunks for all tokens in StrixExpertGroup[grp_idx].
// Zero local arrays: pure register specialization for cnt == 1, cnt == 2, cnt == 3..5.
__global__ void htq2_moe_swiglu_kernel(const uint8_t* __restrict__ const* __restrict__ group_ptrs,
                                       const strix::StrixExpertGroup* __restrict__ groups,
                                       const float* __restrict__ x_rot,
                                       float* __restrict__ out_mid,
                                       uint32_t K,
                                       uint32_t N,
                                       float swiglu_limit) {
    const uint32_t warp_id = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t n = blockIdx.x * 4u + warp_id;
    const uint32_t grp_idx = blockIdx.y;
    if (n >= N) return;

    const strix::StrixExpertGroup& grp = groups[grp_idx];
    const uint32_t cnt = (grp.count <= 5u) ? grp.count : 5u;
    if (cnt == 0u) return;

    const uint32_t nb = K >> 6u;
    const uint32_t n_u2 = K >> 5u;
    const size_t q2_mat_bytes = static_cast<size_t>(N) * (K >> 2u);
    const size_t sc_mat_bytes = static_cast<size_t>(N) * nb * sizeof(uint16_t);
    const size_t gate_mat_bytes = q2_mat_bytes + sc_mat_bytes;

    const uint8_t* exp_ptr = group_ptrs[grp_idx];
    const uint2* wg_q2 = reinterpret_cast<const uint2*>(exp_ptr + static_cast<size_t>(n) * n_u2 * sizeof(uint2));
    const uint16_t* wg_sc = reinterpret_cast<const uint16_t*>(exp_ptr + q2_mat_bytes + static_cast<size_t>(n) * nb * sizeof(uint16_t));
    const uint8_t* up_ptr = exp_ptr + gate_mat_bytes;
    const uint2* wu_q2 = reinterpret_cast<const uint2*>(up_ptr + static_cast<size_t>(n) * n_u2 * sizeof(uint2));
    const uint16_t* wu_sc = reinterpret_cast<const uint16_t*>(up_ptr + q2_mat_bytes + static_cast<size_t>(n) * nb * sizeof(uint16_t));

    if (cnt == 1u) {
        const uint32_t p0 = grp.pair_idx[0];
        const float4* x0 = reinterpret_cast<const float4*>(x_rot + static_cast<size_t>(grp.tok_idx[0]) * K);
        float g0 = 0.0f, u0 = 0.0f;
        for (uint32_t u = lane; u < n_u2; u += 32u) {
            const uint2 gp = __ldg(wg_q2 + u);
            const uint2 up = __ldg(wu_q2 + u);
            const uint32_t b = u >> 1u;
            const float g_sc = __half2float(*reinterpret_cast<const __half*>(wg_sc + b));
            const float u_sc = __half2float(*reinterpret_cast<const __half*>(wu_sc + b));
            const uint32_t x_off = u * 8u;
            float gs = 0.0f, us = 0.0f;
#pragma unroll
            for (uint32_t j = 0; j < 4u; ++j) {
                const float4 xv = x0[x_off + j];
                gs += dot_f4(decode_byte_weights((gp.x >> (j * 8u)) & 0xFFu), xv);
                us += dot_f4(decode_byte_weights((up.x >> (j * 8u)) & 0xFFu), xv);
            }
#pragma unroll
            for (uint32_t j = 0; j < 4u; ++j) {
                const float4 xv = x0[x_off + 4u + j];
                gs += dot_f4(decode_byte_weights((gp.y >> (j * 8u)) & 0xFFu), xv);
                us += dot_f4(decode_byte_weights((up.y >> (j * 8u)) & 0xFFu), xv);
            }
            g0 += g_sc * gs;
            u0 += u_sc * us;
        }
        const float gt0 = warp_reduce_sum(g0);
        const float ut0 = warp_reduce_sum(u0);
        if (lane == 0u) out_mid[static_cast<size_t>(p0) * N + n] = eval_swiglu(gt0, ut0, swiglu_limit);
        return;
    }

    if (cnt == 2u) {
        const uint32_t p0 = grp.pair_idx[0], p1 = grp.pair_idx[1];
        const float4* x0 = reinterpret_cast<const float4*>(x_rot + static_cast<size_t>(grp.tok_idx[0]) * K);
        const float4* x1 = reinterpret_cast<const float4*>(x_rot + static_cast<size_t>(grp.tok_idx[1]) * K);
        float g0 = 0.0f, g1 = 0.0f, u0 = 0.0f, u1 = 0.0f;
        for (uint32_t u = lane; u < n_u2; u += 32u) {
            const uint2 gp = __ldg(wg_q2 + u);
            const uint2 up = __ldg(wu_q2 + u);
            const uint32_t b = u >> 1u;
            const float g_sc = __half2float(*reinterpret_cast<const __half*>(wg_sc + b));
            const float u_sc = __half2float(*reinterpret_cast<const __half*>(wu_sc + b));
            const uint32_t x_off = u * 8u;
            float gs0 = 0.0f, gs1 = 0.0f, us0 = 0.0f, us1 = 0.0f;
#pragma unroll
            for (uint32_t j = 0; j < 4u; ++j) {
                const float4 wg = decode_byte_weights((gp.x >> (j * 8u)) & 0xFFu);
                const float4 wu = decode_byte_weights((up.x >> (j * 8u)) & 0xFFu);
                const float4 xv0 = x0[x_off + j], xv1 = x1[x_off + j];
                gs0 += dot_f4(wg, xv0); us0 += dot_f4(wu, xv0);
                gs1 += dot_f4(wg, xv1); us1 += dot_f4(wu, xv1);
            }
#pragma unroll
            for (uint32_t j = 0; j < 4u; ++j) {
                const float4 wg = decode_byte_weights((gp.y >> (j * 8u)) & 0xFFu);
                const float4 wu = decode_byte_weights((up.y >> (j * 8u)) & 0xFFu);
                const float4 xv0 = x0[x_off + 4u + j], xv1 = x1[x_off + 4u + j];
                gs0 += dot_f4(wg, xv0); us0 += dot_f4(wu, xv0);
                gs1 += dot_f4(wg, xv1); us1 += dot_f4(wu, xv1);
            }
            g0 += g_sc * gs0; u0 += u_sc * us0;
            g1 += g_sc * gs1; u1 += u_sc * us1;
        }
        const float gt0 = warp_reduce_sum(g0), ut0 = warp_reduce_sum(u0);
        const float gt1 = warp_reduce_sum(g1), ut1 = warp_reduce_sum(u1);
        if (lane == 0u) {
            out_mid[static_cast<size_t>(p0) * N + n] = eval_swiglu(gt0, ut0, swiglu_limit);
            out_mid[static_cast<size_t>(p1) * N + n] = eval_swiglu(gt1, ut1, swiglu_limit);
        }
        return;
    }

    const uint32_t p0 = grp.pair_idx[0], p1 = grp.pair_idx[1], p2 = grp.pair_idx[2];
    const uint32_t p3 = (cnt >= 4u) ? grp.pair_idx[3] : 0u;
    const uint32_t p4 = (cnt >= 5u) ? grp.pair_idx[4] : 0u;
    const float4* x0 = reinterpret_cast<const float4*>(x_rot + static_cast<size_t>(grp.tok_idx[0]) * K);
    const float4* x1 = reinterpret_cast<const float4*>(x_rot + static_cast<size_t>(grp.tok_idx[1]) * K);
    const float4* x2 = reinterpret_cast<const float4*>(x_rot + static_cast<size_t>(grp.tok_idx[2]) * K);
    const float4* x3 = (cnt >= 4u) ? reinterpret_cast<const float4*>(x_rot + static_cast<size_t>(grp.tok_idx[3]) * K) : nullptr;
    const float4* x4 = (cnt >= 5u) ? reinterpret_cast<const float4*>(x_rot + static_cast<size_t>(grp.tok_idx[4]) * K) : nullptr;
    float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f, g4 = 0.0f;
    float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f, u4 = 0.0f;
    for (uint32_t u = lane; u < n_u2; u += 32u) {
        const uint2 gp = __ldg(wg_q2 + u);
        const uint2 up = __ldg(wu_q2 + u);
        const uint32_t b = u >> 1u;
        const float g_sc = __half2float(*reinterpret_cast<const __half*>(wg_sc + b));
        const float u_sc = __half2float(*reinterpret_cast<const __half*>(wu_sc + b));
        const uint32_t x_off = u * 8u;
        float gs0 = 0.0f, gs1 = 0.0f, gs2 = 0.0f, gs3 = 0.0f, gs4 = 0.0f;
        float us0 = 0.0f, us1 = 0.0f, us2 = 0.0f, us3 = 0.0f, us4 = 0.0f;
#pragma unroll
        for (uint32_t j = 0; j < 4u; ++j) {
            const float4 wg = decode_byte_weights((gp.x >> (j * 8u)) & 0xFFu);
            const float4 wu = decode_byte_weights((up.x >> (j * 8u)) & 0xFFu);
            const float4 xv0 = x0[x_off + j], xv1 = x1[x_off + j], xv2 = x2[x_off + j];
            gs0 += dot_f4(wg, xv0); us0 += dot_f4(wu, xv0);
            gs1 += dot_f4(wg, xv1); us1 += dot_f4(wu, xv1);
            gs2 += dot_f4(wg, xv2); us2 += dot_f4(wu, xv2);
            if (cnt >= 4u) { const float4 xv3 = x3[x_off + j]; gs3 += dot_f4(wg, xv3); us3 += dot_f4(wu, xv3); }
            if (cnt >= 5u) { const float4 xv4 = x4[x_off + j]; gs4 += dot_f4(wg, xv4); us4 += dot_f4(wu, xv4); }
        }
#pragma unroll
        for (uint32_t j = 0; j < 4u; ++j) {
            const float4 wg = decode_byte_weights((gp.y >> (j * 8u)) & 0xFFu);
            const float4 wu = decode_byte_weights((up.y >> (j * 8u)) & 0xFFu);
            const float4 xv0 = x0[x_off + 4u + j], xv1 = x1[x_off + 4u + j], xv2 = x2[x_off + 4u + j];
            gs0 += dot_f4(wg, xv0); us0 += dot_f4(wu, xv0);
            gs1 += dot_f4(wg, xv1); us1 += dot_f4(wu, xv1);
            gs2 += dot_f4(wg, xv2); us2 += dot_f4(wu, xv2);
            if (cnt >= 4u) { const float4 xv3 = x3[x_off + 4u + j]; gs3 += dot_f4(wg, xv3); us3 += dot_f4(wu, xv3); }
            if (cnt >= 5u) { const float4 xv4 = x4[x_off + 4u + j]; gs4 += dot_f4(wg, xv4); us4 += dot_f4(wu, xv4); }
        }
        g0 += g_sc * gs0; u0 += u_sc * us0;
        g1 += g_sc * gs1; u1 += u_sc * us1;
        g2 += g_sc * gs2; u2 += u_sc * us2;
        if (cnt >= 4u) { g3 += g_sc * gs3; u3 += u_sc * us3; }
        if (cnt >= 5u) { g4 += g_sc * gs4; u4 += u_sc * us4; }
    }
    const float gt0 = warp_reduce_sum(g0), ut0 = warp_reduce_sum(u0);
    const float gt1 = warp_reduce_sum(g1), ut1 = warp_reduce_sum(u1);
    const float gt2 = warp_reduce_sum(g2), ut2 = warp_reduce_sum(u2);
    const float gt3 = warp_reduce_sum(g3), ut3 = warp_reduce_sum(u3);
    const float gt4 = warp_reduce_sum(g4), ut4 = warp_reduce_sum(u4);
    if (lane == 0u) {
        out_mid[static_cast<size_t>(p0) * N + n] = eval_swiglu(gt0, ut0, swiglu_limit);
        out_mid[static_cast<size_t>(p1) * N + n] = eval_swiglu(gt1, ut1, swiglu_limit);
        out_mid[static_cast<size_t>(p2) * N + n] = eval_swiglu(gt2, ut2, swiglu_limit);
        if (cnt >= 4u) out_mid[static_cast<size_t>(p3) * N + n] = eval_swiglu(gt3, ut3, swiglu_limit);
        if (cnt >= 5u) out_mid[static_cast<size_t>(p4) * N + n] = eval_swiglu(gt4, ut4, swiglu_limit);
    }
}

__global__ void htq2_moe_down_kernel(const uint8_t* __restrict__ const* __restrict__ group_ptrs,
                                     const strix::StrixExpertGroup* __restrict__ groups,
                                     const float* __restrict__ mid_rot,
                                     float* __restrict__ out_partial,
                                     uint32_t K,
                                     uint32_t N) {
    const uint32_t warp_id = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t k = blockIdx.x * 4u + warp_id;
    const uint32_t grp_idx = blockIdx.y;
    if (k >= K) return;

    const strix::StrixExpertGroup& grp = groups[grp_idx];
    const uint32_t cnt = (grp.count <= 5u) ? grp.count : 5u;
    if (cnt == 0u) return;

    const size_t gate_mat_bytes = static_cast<size_t>(N) * (K >> 2u) +
                                  static_cast<size_t>(N) * (K >> 6u) * sizeof(uint16_t);
    const size_t down_off = 2ULL * gate_mat_bytes;
    const uint32_t nb = N >> 6u;
    const uint32_t n_u2 = N >> 5u;
    const size_t down_q2_bytes = static_cast<size_t>(K) * (N >> 2u);

    const uint8_t* down_ptr = group_ptrs[grp_idx] + down_off;
    const uint2* wd_q2 = reinterpret_cast<const uint2*>(down_ptr + static_cast<size_t>(k) * n_u2 * sizeof(uint2));
    const uint16_t* wd_sc = reinterpret_cast<const uint16_t*>(down_ptr + down_q2_bytes + static_cast<size_t>(k) * nb * sizeof(uint16_t));

    if (cnt == 1u) {
        const uint32_t p0 = grp.pair_idx[0];
        const float w0 = grp.weight[0];
        const float4* m0 = reinterpret_cast<const float4*>(mid_rot + static_cast<size_t>(p0) * N);
        float d0 = 0.0f;
        for (uint32_t u = lane; u < n_u2; u += 32u) {
            const uint2 dp = __ldg(wd_q2 + u);
            const float d_sc = __half2float(*reinterpret_cast<const __half*>(wd_sc + (u >> 1u)));
            const uint32_t x_off = u * 8u;
            float ds = 0.0f;
#pragma unroll
            for (uint32_t j = 0; j < 4u; ++j) ds += dot_f4(decode_byte_weights((dp.x >> (j * 8u)) & 0xFFu), m0[x_off + j]);
#pragma unroll
            for (uint32_t j = 0; j < 4u; ++j) ds += dot_f4(decode_byte_weights((dp.y >> (j * 8u)) & 0xFFu), m0[x_off + 4u + j]);
            d0 += d_sc * ds;
        }
        const float dt0 = warp_reduce_sum(d0);
        if (lane == 0u) out_partial[static_cast<size_t>(p0) * K + k] = w0 * dt0;
        return;
    }

    if (cnt == 2u) {
        const uint32_t p0 = grp.pair_idx[0], p1 = grp.pair_idx[1];
        const float w0 = grp.weight[0], w1 = grp.weight[1];
        const float4* m0 = reinterpret_cast<const float4*>(mid_rot + static_cast<size_t>(p0) * N);
        const float4* m1 = reinterpret_cast<const float4*>(mid_rot + static_cast<size_t>(p1) * N);
        float d0 = 0.0f, d1 = 0.0f;
        for (uint32_t u = lane; u < n_u2; u += 32u) {
            const uint2 dp = __ldg(wd_q2 + u);
            const float d_sc = __half2float(*reinterpret_cast<const __half*>(wd_sc + (u >> 1u)));
            const uint32_t x_off = u * 8u;
            float ds0 = 0.0f, ds1 = 0.0f;
#pragma unroll
            for (uint32_t j = 0; j < 4u; ++j) {
                const float4 wd = decode_byte_weights((dp.x >> (j * 8u)) & 0xFFu);
                ds0 += dot_f4(wd, m0[x_off + j]);
                ds1 += dot_f4(wd, m1[x_off + j]);
            }
#pragma unroll
            for (uint32_t j = 0; j < 4u; ++j) {
                const float4 wd = decode_byte_weights((dp.y >> (j * 8u)) & 0xFFu);
                ds0 += dot_f4(wd, m0[x_off + 4u + j]);
                ds1 += dot_f4(wd, m1[x_off + 4u + j]);
            }
            d0 += d_sc * ds0;
            d1 += d_sc * ds1;
        }
        const float dt0 = warp_reduce_sum(d0), dt1 = warp_reduce_sum(d1);
        if (lane == 0u) {
            out_partial[static_cast<size_t>(p0) * K + k] = w0 * dt0;
            out_partial[static_cast<size_t>(p1) * K + k] = w1 * dt1;
        }
        return;
    }

    const uint32_t p0 = grp.pair_idx[0], p1 = grp.pair_idx[1], p2 = grp.pair_idx[2];
    const uint32_t p3 = (cnt >= 4u) ? grp.pair_idx[3] : 0u;
    const uint32_t p4 = (cnt >= 5u) ? grp.pair_idx[4] : 0u;
    const float w0 = grp.weight[0], w1 = grp.weight[1], w2 = grp.weight[2];
    const float w3 = (cnt >= 4u) ? grp.weight[3] : 0.0f;
    const float w4 = (cnt >= 5u) ? grp.weight[4] : 0.0f;
    const float4* m0 = reinterpret_cast<const float4*>(mid_rot + static_cast<size_t>(p0) * N);
    const float4* m1 = reinterpret_cast<const float4*>(mid_rot + static_cast<size_t>(p1) * N);
    const float4* m2 = reinterpret_cast<const float4*>(mid_rot + static_cast<size_t>(p2) * N);
    const float4* m3 = (cnt >= 4u) ? reinterpret_cast<const float4*>(mid_rot + static_cast<size_t>(p3) * N) : nullptr;
    const float4* m4 = (cnt >= 5u) ? reinterpret_cast<const float4*>(mid_rot + static_cast<size_t>(p4) * N) : nullptr;
    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f, d4 = 0.0f;
    for (uint32_t u = lane; u < n_u2; u += 32u) {
        const uint2 dp = __ldg(wd_q2 + u);
        const float d_sc = __half2float(*reinterpret_cast<const __half*>(wd_sc + (u >> 1u)));
        const uint32_t x_off = u * 8u;
        float ds0 = 0.0f, ds1 = 0.0f, ds2 = 0.0f, ds3 = 0.0f, ds4 = 0.0f;
#pragma unroll
        for (uint32_t j = 0; j < 4u; ++j) {
            const float4 wd = decode_byte_weights((dp.x >> (j * 8u)) & 0xFFu);
            ds0 += dot_f4(wd, m0[x_off + j]);
            ds1 += dot_f4(wd, m1[x_off + j]);
            ds2 += dot_f4(wd, m2[x_off + j]);
            if (cnt >= 4u) ds3 += dot_f4(wd, m3[x_off + j]);
            if (cnt >= 5u) ds4 += dot_f4(wd, m4[x_off + j]);
        }
#pragma unroll
        for (uint32_t j = 0; j < 4u; ++j) {
            const float4 wd = decode_byte_weights((dp.y >> (j * 8u)) & 0xFFu);
            ds0 += dot_f4(wd, m0[x_off + 4u + j]);
            ds1 += dot_f4(wd, m1[x_off + 4u + j]);
            ds2 += dot_f4(wd, m2[x_off + 4u + j]);
            if (cnt >= 4u) ds3 += dot_f4(wd, m3[x_off + 4u + j]);
            if (cnt >= 5u) ds4 += dot_f4(wd, m4[x_off + 4u + j]);
        }
        d0 += d_sc * ds0; d1 += d_sc * ds1; d2 += d_sc * ds2;
        if (cnt >= 4u) d3 += d_sc * ds3;
        if (cnt >= 5u) d4 += d_sc * ds4;
    }
    const float dt0 = warp_reduce_sum(d0), dt1 = warp_reduce_sum(d1), dt2 = warp_reduce_sum(d2);
    const float dt3 = warp_reduce_sum(d3), dt4 = warp_reduce_sum(d4);
    if (lane == 0u) {
        out_partial[static_cast<size_t>(p0) * K + k] = w0 * dt0;
        out_partial[static_cast<size_t>(p1) * K + k] = w1 * dt1;
        out_partial[static_cast<size_t>(p2) * K + k] = w2 * dt2;
        if (cnt >= 4u) out_partial[static_cast<size_t>(p3) * K + k] = w3 * dt3;
        if (cnt >= 5u) out_partial[static_cast<size_t>(p4) * K + k] = w4 * dt4;
    }
}

__global__ void moe_combine_kernel(const float* __restrict__ partial,
                                   float* __restrict__ out_y,
                                   uint32_t K,
                                   uint32_t B,
                                   uint32_t topk) {
    const uint32_t k = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t b = blockIdx.y;
    if (k >= K || b >= B) return;

    float acc = 0.0f;
    const uint32_t base_pair = b * topk;
    for (uint32_t e = 0; e < topk; ++e) {
        acc += partial[static_cast<size_t>(base_pair + e) * K + k];
    }
    out_y[static_cast<size_t>(b) * K + k] = acc;
}

uint32_t xorshift32(uint32_t& s) {
    s ^= s << 13;
    s ^= s >> 17;
    s ^= s << 5;
    return s;
}

float rand_sym(uint32_t& s) {
    return (static_cast<float>(xorshift32(s) & 0xFFFFu) / 32767.5f) - 1.0f;
}

void generate_experts(uint32_t count, std::vector<uint8_t>& out) {
    const size_t stride = strix::htq2_soa_expert_stride_bytes(kDim, kInter);
    out.resize(static_cast<size_t>(count) * stride);
    std::vector<float> row(kDim);

    const size_t gate_q2_row = kDim / 4u;
    const size_t gate_sc_row = kDim / 64u;
    const size_t gate_q2_bytes = strix::htq2_soa_q2_bytes(kInter, kDim);
    const size_t gate_mat_bytes = strix::htq2_soa_mat_bytes(kInter, kDim);
    const size_t down_q2_row = kInter / 4u;
    const size_t down_sc_row = kInter / 64u;
    const size_t down_q2_bytes = strix::htq2_soa_q2_bytes(kDim, kInter);
    const size_t down_off = 2u * gate_mat_bytes;

    uint32_t rng = 0x5151CAFEu;
    for (uint32_t e = 0; e < count; ++e) {
        uint8_t* dst = out.data() + static_cast<size_t>(e) * stride;
        uint8_t* g_q2 = dst;
        auto* g_sc = reinterpret_cast<uint16_t*>(dst + gate_q2_bytes);
        uint8_t* u_q2 = dst + gate_mat_bytes;
        auto* u_sc = reinterpret_cast<uint16_t*>(dst + gate_mat_bytes + gate_q2_bytes);
        uint8_t* d_q2 = dst + down_off;
        auto* d_sc = reinterpret_cast<uint16_t*>(dst + down_off + down_q2_bytes);

        for (uint32_t n = 0; n < kInter; ++n) {
            for (uint32_t i = 0; i < kDim; ++i) row[i] = rand_sym(rng) * 0.08f;
            row[(n * 19u + e) % kDim] = 0.37f;
            strix::encode_htq2_soa_row(row.data(), kDim, g_q2 + n * gate_q2_row, g_sc + n * gate_sc_row);
            for (uint32_t i = 0; i < kDim; ++i) row[i] = rand_sym(rng) * 0.08f;
            strix::encode_htq2_soa_row(row.data(), kDim, u_q2 + n * gate_q2_row, u_sc + n * gate_sc_row);
        }
        for (uint32_t k = 0; k < kDim; ++k) {
            for (uint32_t i = 0; i < kInter; ++i) row[i] = rand_sym(rng) * 0.08f;
            row[(k * 11u + e) % kInter] = 0.35f;
            strix::encode_htq2_soa_row(row.data(), kInter, d_q2 + k * down_q2_row, d_sc + k * down_sc_row);
        }
    }
}

void cpu_moe_reference(const uint8_t* experts,
                       size_t stride,
                       const float* x_raw,
                       const uint32_t* ids,
                       const float* wts,
                       uint32_t B,
                       std::vector<float>& out_y) {
    out_y.assign(static_cast<size_t>(B) * kDim, 0.0f);
    std::vector<float> x_rot(kDim), mid(kInter), mid_rot(kInter);

    const size_t gate_q2_row = kDim / 4u;
    const size_t gate_sc_row = kDim / 64u;
    const size_t gate_q2_bytes = strix::htq2_soa_q2_bytes(kInter, kDim);
    const size_t gate_mat_bytes = strix::htq2_soa_mat_bytes(kInter, kDim);
    const size_t down_q2_row = kInter / 4u;
    const size_t down_sc_row = kInter / 64u;
    const size_t down_q2_bytes = strix::htq2_soa_q2_bytes(kDim, kInter);
    const size_t down_off = 2u * gate_mat_bytes;

    for (uint32_t b = 0; b < B; ++b) {
        strix::wht64_vector(x_raw + static_cast<size_t>(b) * kDim, x_rot.data(), kDim);
        float* y = out_y.data() + static_cast<size_t>(b) * kDim;
        for (uint32_t e = 0; e < kTopK; ++e) {
            const uint32_t pair = b * kTopK + e;
            const uint8_t* ep = experts + static_cast<size_t>(ids[pair]) * stride;
            const uint8_t* g_q2 = ep;
            const auto* g_sc = reinterpret_cast<const uint16_t*>(ep + gate_q2_bytes);
            const uint8_t* u_q2 = ep + gate_mat_bytes;
            const auto* u_sc = reinterpret_cast<const uint16_t*>(ep + gate_mat_bytes + gate_q2_bytes);
            const uint8_t* d_q2 = ep + down_off;
            const auto* d_sc = reinterpret_cast<const uint16_t*>(ep + down_off + down_q2_bytes);

            const float wt = wts[pair] * kRoutedScale;
            for (uint32_t n = 0; n < kInter; ++n) {
                mid[n] = strix::ds41_clamped_swiglu(
                    strix::decode_htq2_soa_dot_f32(g_q2 + n * gate_q2_row, g_sc + n * gate_sc_row, x_rot.data(), kDim),
                    strix::decode_htq2_soa_dot_f32(u_q2 + n * gate_q2_row, u_sc + n * gate_sc_row, x_rot.data(), kDim),
                    kSwigluLimit);
            }
            strix::wht64_vector(mid.data(), mid_rot.data(), kInter);
            for (uint32_t k = 0; k < kDim; ++k) {
                y[k] += wt * strix::decode_htq2_soa_dot_f32(d_q2 + k * down_q2_row, d_sc + k * down_sc_row, mid_rot.data(), kInter);
            }
        }
    }
}

} // namespace

int main() {
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    std::printf("[cuda-bench] GPU='%s' sm=%d.%d VRAM=%.2f GB (STRIXE2 SoA uint2 + grouped B=5)\n",
                prop.name, prop.major, prop.minor,
                static_cast<double>(prop.totalGlobalMem) / (1024.0 * 1024.0 * 1024.0));

    const size_t stride = strix::htq2_soa_expert_stride_bytes(kDim, kInter);
    const uint32_t n_vram_experts = 48;
    const uint32_t n_pinned_experts = 64; // ~637 MB in DDR4

    std::vector<uint8_t> h_seed;
    generate_experts(n_vram_experts, h_seed);

    uint8_t* d_vram_experts = nullptr;
    CUDA_CHECK(cudaMalloc(&d_vram_experts, static_cast<size_t>(n_vram_experts) * stride));
    CUDA_CHECK(cudaMemcpy(d_vram_experts, h_seed.data(), static_cast<size_t>(n_vram_experts) * stride, cudaMemcpyHostToDevice));

    uint8_t* h_pinned_experts = nullptr;
    CUDA_CHECK(cudaHostAlloc(&h_pinned_experts, static_cast<size_t>(n_pinned_experts) * stride, cudaHostAllocDefault));
    for (uint32_t i = 0; i < n_pinned_experts; ++i) {
        std::memcpy(h_pinned_experts + static_cast<size_t>(i) * stride,
                    h_seed.data() + static_cast<size_t>(i % n_vram_experts) * stride,
                    stride);
    }

    constexpr uint32_t kMaxB = 5;
    constexpr uint32_t kMaxPairs = kMaxB * kTopK;
    uint8_t* d_stage[2] = {nullptr, nullptr};
    CUDA_CHECK(cudaMalloc(&d_stage[0], static_cast<size_t>(kMaxPairs) * stride));
    CUDA_CHECK(cudaMalloc(&d_stage[1], static_cast<size_t>(kMaxPairs) * stride));

    float *d_x = nullptr, *d_x_rot = nullptr, *d_mid = nullptr, *d_mid_rot = nullptr, *d_partial = nullptr, *d_out = nullptr;
    const uint8_t** d_group_ptrs[2] = {nullptr, nullptr};
    strix::StrixExpertGroup* d_groups = nullptr;
    CUDA_CHECK(cudaMalloc(&d_x, kMaxB * kDim * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_x_rot, kMaxB * kDim * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_mid, kMaxPairs * kInter * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_mid_rot, kMaxPairs * kInter * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_partial, kMaxPairs * kDim * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_out, kMaxB * kDim * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_groups, kMaxPairs * sizeof(strix::StrixExpertGroup)));
    CUDA_CHECK(cudaMalloc(&d_group_ptrs[0], kMaxPairs * sizeof(uint8_t*)));
    CUDA_CHECK(cudaMalloc(&d_group_ptrs[1], kMaxPairs * sizeof(uint8_t*)));

    std::vector<float> h_x(kMaxB * kDim), h_wts(kMaxPairs);
    std::vector<uint32_t> h_ids(kMaxPairs);
    uint32_t rng = 0x1234ABCDu;
    for (float& v : h_x) v = rand_sym(rng) * 0.5f;
    // Realistic B=5 overlap: U=18 unique experts / 30 pairs
    for (uint32_t b = 0; b < kMaxB; ++b) {
        float sum = 0.0f;
        for (uint32_t e = 0; e < kTopK; ++e) {
            h_ids[b * kTopK + e] = (b * 3u + e) % n_vram_experts;
            h_wts[b * kTopK + e] = 1.0f / (1.0f + 0.2f * e);
            sum += h_wts[b * kTopK + e];
        }
        for (uint32_t e = 0; e < kTopK; ++e) h_wts[b * kTopK + e] /= sum;
    }
    CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice));

    // Parity test on B=1 (U=6/6) and B=5 (U=18/30)
    for (uint32_t B : {1u, 5u}) {
        std::vector<strix::StrixExpertGroup> h_groups(B * kTopK);
        const uint32_t ng = strix::build_expert_groups(h_ids.data(), h_wts.data(), B, kTopK, kRoutedScale, h_groups.data());
        std::vector<const uint8_t*> ptrs(ng);
        for (uint32_t g = 0; g < ng; ++g) ptrs[g] = d_vram_experts + static_cast<size_t>(h_groups[g].expert_id) * stride;
        CUDA_CHECK(cudaMemcpy(d_groups, h_groups.data(), ng * sizeof(strix::StrixExpertGroup), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_group_ptrs[0], ptrs.data(), ng * sizeof(uint8_t*), cudaMemcpyHostToDevice));

        wht64_kernel<<<(B * kDim) / 64u, 64u>>>(d_x, d_x_rot);
        htq2_moe_swiglu_kernel<<<dim3((kInter + 3u) / 4u, ng), 128u>>>(
            d_group_ptrs[0], d_groups, d_x_rot, d_mid, kDim, kInter, kSwigluLimit);
        wht64_kernel<<<(B * kTopK * kInter) / 64u, 64u>>>(d_mid, d_mid_rot);
        htq2_moe_down_kernel<<<dim3((kDim + 3u) / 4u, ng), 128u>>>(
            d_group_ptrs[0], d_groups, d_mid_rot, d_partial, kDim, kInter);
        moe_combine_kernel<<<dim3((kDim + 255u) / 256u, B), 256u>>>(d_partial, d_out, kDim, B, kTopK);
        CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<float> got(B * kDim), ref;
        CUDA_CHECK(cudaMemcpy(got.data(), d_out, got.size() * sizeof(float), cudaMemcpyDeviceToHost));
        cpu_moe_reference(h_seed.data(), stride, h_x.data(), h_ids.data(), h_wts.data(), B, ref);

        double max_abs = 0.0, dot = 0.0, nr = 0.0, ng_norm = 0.0;
        for (size_t i = 0; i < ref.size(); ++i) {
            max_abs = std::max(max_abs, std::fabs(static_cast<double>(ref[i]) - got[i]));
            dot += static_cast<double>(ref[i]) * got[i];
            nr += static_cast<double>(ref[i]) * ref[i];
            ng_norm += static_cast<double>(got[i]) * got[i];
        }
        const double cos = dot / (std::sqrt(nr) * std::sqrt(ng_norm));
        std::printf("[cuda-bench] Parity B=%u topk=%u unique=%u/%u | max_abs=%.3e cos=%.7f\n",
                    B, kTopK, ng, B * kTopK, max_abs, cos);
        if (cos < 0.99999 || max_abs > 1e-2) return 1;
    }

    // Measure pure PCIe H2D pinned DDR4 bandwidth (9 experts = ~89.6 MB deduped batch)
    {
        const size_t bytes = 9ULL * stride;
        cudaEvent_t e0, e1;
        CUDA_CHECK(cudaEventCreate(&e0));
        CUDA_CHECK(cudaEventCreate(&e1));
        CUDA_CHECK(cudaMemcpy(d_stage[0], h_pinned_experts, bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaEventRecord(e0));
        for (int r = 0; r < 10; ++r) {
            CUDA_CHECK(cudaMemcpyAsync(d_stage[r & 1], h_pinned_experts + static_cast<size_t>((r * 3) % 32) * stride, bytes, cudaMemcpyHostToDevice));
        }
        CUDA_CHECK(cudaEventRecord(e1));
        CUDA_CHECK(cudaEventSynchronize(e1));
        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
        const double gbps = (10.0 * static_cast<double>(bytes) / (1024.0 * 1024.0 * 1024.0)) / (ms / 1000.0);
        std::printf("[cuda-bench] Pinned DDR4 -> VRAM H2D DMA (9x9.95MB=%.1f MB): %.2f ms/batch (%.2f GB/s)\n",
                    static_cast<double>(bytes) / (1024.0 * 1024.0), ms / 10.0, gbps);
        CUDA_CHECK(cudaEventDestroy(e0));
        CUDA_CHECK(cudaEventDestroy(e1));
    }

    cudaStream_t stream_comp, stream_dma;
    CUDA_CHECK(cudaStreamCreate(&stream_comp));
    CUDA_CHECK(cudaStreamCreate(&stream_dma));
    cudaEvent_t dma_done[2], comp_done[2];
    for (int i = 0; i < 2; ++i) {
        CUDA_CHECK(cudaEventCreateWithFlags(&dma_done[i], cudaEventDisableTiming));
        CUDA_CHECK(cudaEventCreateWithFlags(&comp_done[i], cudaEventDisableTiming));
        CUDA_CHECK(cudaEventRecord(comp_done[i], stream_comp));
    }

    const uint32_t kLayers = 18;
    const uint32_t B = 5;

    auto run_scenario = [&](const char* label, bool dedup, uint32_t n_misses_per_layer) {
        std::vector<strix::StrixExpertGroup> h_groups(B * kTopK);
        uint32_t ng = 0;
        if (dedup) {
            ng = strix::build_expert_groups(h_ids.data(), h_wts.data(), B, kTopK, kRoutedScale, h_groups.data());
        } else {
            ng = B * kTopK;
            for (uint32_t p = 0; p < ng; ++p) {
                std::memset(&h_groups[p], 0, sizeof(strix::StrixExpertGroup));
                h_groups[p].expert_id = h_ids[p];
                h_groups[p].count = 1u;
                h_groups[p].pair_idx[0] = p;
                h_groups[p].tok_idx[0] = p / kTopK;
                h_groups[p].weight[0] = h_wts[p] * kRoutedScale;
            }
        }
        CUDA_CHECK(cudaMemcpy(d_groups, h_groups.data(), ng * sizeof(strix::StrixExpertGroup), cudaMemcpyHostToDevice));

        std::vector<const uint8_t*> ptrs_host[2];
        for (int s = 0; s < 2; ++s) {
            ptrs_host[s].resize(ng);
            for (uint32_t g = 0; g < ng; ++g) {
                if (g < ng - n_misses_per_layer) {
                    ptrs_host[s][g] = d_vram_experts + static_cast<size_t>(h_groups[g].expert_id) * stride;
                } else {
                    ptrs_host[s][g] = d_stage[s] + static_cast<size_t>(g) * stride;
                }
            }
            CUDA_CHECK(cudaMemcpy(d_group_ptrs[s], ptrs_host[s].data(), ng * sizeof(uint8_t*), cudaMemcpyHostToDevice));
        }

        auto exec_pass = [&]() -> double {
            const auto t0 = std::chrono::steady_clock::now();
            if (n_misses_per_layer > 0) {
                CUDA_CHECK(cudaMemcpyAsync(d_stage[0] + static_cast<size_t>(ng - n_misses_per_layer) * stride,
                                           h_pinned_experts,
                                           static_cast<size_t>(n_misses_per_layer) * stride,
                                           cudaMemcpyHostToDevice, stream_dma));
                CUDA_CHECK(cudaEventRecord(dma_done[0], stream_dma));
            }
            for (uint32_t l = 0; l < kLayers; ++l) {
                const uint32_t cur = l & 1u;
                const uint32_t nxt = cur ^ 1u;
                if (n_misses_per_layer > 0 && l + 1 < kLayers) {
                    CUDA_CHECK(cudaStreamWaitEvent(stream_dma, comp_done[nxt], 0));
                    const uint32_t src_idx = ((l + 1) * 7u) % (n_pinned_experts - n_misses_per_layer);
                    CUDA_CHECK(cudaMemcpyAsync(d_stage[nxt] + static_cast<size_t>(ng - n_misses_per_layer) * stride,
                                               h_pinned_experts + static_cast<size_t>(src_idx) * stride,
                                               static_cast<size_t>(n_misses_per_layer) * stride,
                                               cudaMemcpyHostToDevice, stream_dma));
                    CUDA_CHECK(cudaEventRecord(dma_done[nxt], stream_dma));
                }
                if (n_misses_per_layer > 0) {
                    CUDA_CHECK(cudaStreamWaitEvent(stream_comp, dma_done[cur], 0));
                }
                wht64_kernel<<<(B * kDim) / 64u, 64u, 0, stream_comp>>>(d_x, d_x_rot);
                htq2_moe_swiglu_kernel<<<dim3((kInter + 3u) / 4u, ng), 128u, 0, stream_comp>>>(
                    d_group_ptrs[cur], d_groups, d_x_rot, d_mid, kDim, kInter, kSwigluLimit);
                wht64_kernel<<<(B * kTopK * kInter) / 64u, 64u, 0, stream_comp>>>(d_mid, d_mid_rot);
                htq2_moe_down_kernel<<<dim3((kDim + 3u) / 4u, ng), 128u, 0, stream_comp>>>(
                    d_group_ptrs[cur], d_groups, d_mid_rot, d_partial, kDim, kInter);
                moe_combine_kernel<<<dim3((kDim + 255u) / 256u, B), 256u, 0, stream_comp>>>(
                    d_partial, d_out, kDim, B, kTopK);
                CUDA_CHECK(cudaEventRecord(comp_done[cur], stream_comp));
            }
            CUDA_CHECK(cudaStreamSynchronize(stream_comp));
            CUDA_CHECK(cudaStreamSynchronize(stream_dma));
            const auto t1 = std::chrono::steady_clock::now();
            return std::chrono::duration<double, std::milli>(t1 - t0).count();
        };

        exec_pass();
        std::vector<double> ms_list;
        for (int it = 0; it < 5; ++it) ms_list.push_back(exec_pass());
        std::sort(ms_list.begin(), ms_list.end());
        const double p50 = ms_list[ms_list.size() / 2];
        std::printf("[cuda-bench] %-48s | misses=%2u/%2u | 18L_stage=%.2f ms (%.3f ms/layer)\n",
                    label, n_misses_per_layer, ng, p50, p50 / kLayers);
    };

    run_scenario("Scenario 1: 100% VRAM Resident (Deduped U=18)", true, 0);
    run_scenario("Scenario 2A: Hybrid 50% VRAM + 50% DDR4 Deduped", true, 9);
    run_scenario("Scenario 2B: Hybrid 50% VRAM + 50% DDR4 Un-deduped", false, 15);
    run_scenario("Scenario 3: 0% VRAM (100% Pinned DDR4 Deduped)", true, 18);

    CUDA_CHECK(cudaStreamDestroy(stream_comp));
    CUDA_CHECK(cudaStreamDestroy(stream_dma));
    CUDA_CHECK(cudaFreeHost(h_pinned_experts));
    return 0;
}
