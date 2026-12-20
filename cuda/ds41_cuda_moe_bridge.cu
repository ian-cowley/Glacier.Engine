#include "strix/htq2_format.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <unordered_map>
#include <utility>
#include <vector>

#ifdef _WIN32
#define STRIX_CUDA_EXPORT __declspec(dllexport)
#else
#define STRIX_CUDA_EXPORT __attribute__((visibility("default")))
#endif

namespace {

constexpr uint32_t kMaxCudaB = 64u;
constexpr uint32_t kMaxCudaPairs = 64u * 8u;
constexpr uint32_t kMaxAsyncPromo = 16u;
constexpr uint32_t kMaxInlineSlots = 1u;
constexpr size_t kMaxDenseIOFloats = 64ULL * 32768ULL;
constexpr size_t kMaxDenseMidFloats = 64ULL * 8192ULL;
constexpr size_t kMaxDenseQNormFloats = 64ULL * 1280ULL;
constexpr size_t kMaxDenseKvFloats = 64ULL * 512ULL;
constexpr size_t kMaxSharedInterFloats = 64ULL * 2304ULL;
constexpr size_t kMaxSharedOutFloats = 64ULL * 5120ULL;
constexpr size_t kMaxQ8XCols = 32768ULL;
constexpr size_t kMaxQ8XBytes = 64ULL * kMaxQ8XCols;
constexpr size_t kMaxQ8XScFloats = 64ULL * (kMaxQ8XCols / 64ULL);

__constant__ float d_htq2_lut[4] = {-1.5104176f, -0.4527800f, 0.4527800f, 1.5104176f};
__constant__ float c_fp8_lut[256];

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

__device__ __forceinline__ float4 decode_htq1_signs(uint2 m, uint32_t g) {
    return make_float4(
        ((m.x >> g) & 1u) ? 1.0f : -1.0f,
        ((m.x >> (16u + g)) & 1u) ? 1.0f : -1.0f,
        ((m.y >> g) & 1u) ? 1.0f : -1.0f,
        ((m.y >> (16u + g)) & 1u) ? 1.0f : -1.0f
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
            const float a = s[i0], b = s[i1];
            s[i0] = a + b;
            s[i1] = a - b;
        }
        __syncthreads();
    }
    dst[base + t] = s[t] * 0.125f;
}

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

    if (grp._pad0 != 0u) {
        const uint32_t nb = K >> 6u;
        const uint32_t n_f4 = K >> 2u;
        const size_t q1_mat_bytes = static_cast<size_t>(N) * (K >> 3u);
        const size_t gate_mat_bytes = q1_mat_bytes + static_cast<size_t>(N) * nb * sizeof(uint16_t);
        const uint8_t* exp_ptr = group_ptrs[grp_idx];
        const uint2* wg_q1 = reinterpret_cast<const uint2*>(exp_ptr + static_cast<size_t>(n) * nb * sizeof(uint2));
        const uint16_t* wg_sc = reinterpret_cast<const uint16_t*>(exp_ptr + q1_mat_bytes + static_cast<size_t>(n) * nb * sizeof(uint16_t));
        const uint8_t* up_ptr = exp_ptr + gate_mat_bytes;
        const uint2* wu_q1 = reinterpret_cast<const uint2*>(up_ptr + static_cast<size_t>(n) * nb * sizeof(uint2));
        const uint16_t* wu_sc = reinterpret_cast<const uint16_t*>(up_ptr + q1_mat_bytes + static_cast<size_t>(n) * nb * sizeof(uint16_t));

        const uint32_t p0 = grp.pair_idx[0];
        const uint32_t p1 = (cnt >= 2u) ? grp.pair_idx[1] : 0u;
        const uint32_t p2 = (cnt >= 3u) ? grp.pair_idx[2] : 0u;
        const uint32_t p3 = (cnt >= 4u) ? grp.pair_idx[3] : 0u;
        const uint32_t p4 = (cnt >= 5u) ? grp.pair_idx[4] : 0u;
        const float4* x0 = reinterpret_cast<const float4*>(x_rot + static_cast<size_t>(grp.tok_idx[0]) * K);
        const float4* x1 = (cnt >= 2u) ? reinterpret_cast<const float4*>(x_rot + static_cast<size_t>(grp.tok_idx[1]) * K) : nullptr;
        const float4* x2 = (cnt >= 3u) ? reinterpret_cast<const float4*>(x_rot + static_cast<size_t>(grp.tok_idx[2]) * K) : nullptr;
        const float4* x3 = (cnt >= 4u) ? reinterpret_cast<const float4*>(x_rot + static_cast<size_t>(grp.tok_idx[3]) * K) : nullptr;
        const float4* x4 = (cnt >= 5u) ? reinterpret_cast<const float4*>(x_rot + static_cast<size_t>(grp.tok_idx[4]) * K) : nullptr;
        float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f, g4 = 0.0f;
        float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f, u4 = 0.0f;
        for (uint32_t idx = lane; idx < n_f4; idx += 32u) {
            const uint32_t b = idx >> 4u;
            const uint32_t g = idx & 15u;
            const uint2 gm = __ldg(wg_q1 + b);
            const uint2 um = __ldg(wu_q1 + b);
            const float g_sc = __half2float(*reinterpret_cast<const __half*>(wg_sc + b)) * 1.51031004f;
            const float u_sc = __half2float(*reinterpret_cast<const __half*>(wu_sc + b)) * 1.51031004f;
            const float4 wg = decode_htq1_signs(gm, g);
            const float4 wu = decode_htq1_signs(um, g);
            const float4 xv0 = x0[idx];
            g0 += g_sc * dot_f4(wg, xv0); u0 += u_sc * dot_f4(wu, xv0);
            if (cnt >= 2u) { const float4 xv1 = x1[idx]; g1 += g_sc * dot_f4(wg, xv1); u1 += u_sc * dot_f4(wu, xv1); }
            if (cnt >= 3u) { const float4 xv2 = x2[idx]; g2 += g_sc * dot_f4(wg, xv2); u2 += u_sc * dot_f4(wu, xv2); }
            if (cnt >= 4u) { const float4 xv3 = x3[idx]; g3 += g_sc * dot_f4(wg, xv3); u3 += u_sc * dot_f4(wu, xv3); }
            if (cnt >= 5u) { const float4 xv4 = x4[idx]; g4 += g_sc * dot_f4(wg, xv4); u4 += u_sc * dot_f4(wu, xv4); }
        }
        const float gt0 = warp_reduce_sum(g0), ut0 = warp_reduce_sum(u0);
        const float gt1 = (cnt >= 2u) ? warp_reduce_sum(g1) : 0.0f, ut1 = (cnt >= 2u) ? warp_reduce_sum(u1) : 0.0f;
        const float gt2 = (cnt >= 3u) ? warp_reduce_sum(g2) : 0.0f, ut2 = (cnt >= 3u) ? warp_reduce_sum(u2) : 0.0f;
        const float gt3 = (cnt >= 4u) ? warp_reduce_sum(g3) : 0.0f, ut3 = (cnt >= 4u) ? warp_reduce_sum(u3) : 0.0f;
        const float gt4 = (cnt >= 5u) ? warp_reduce_sum(g4) : 0.0f, ut4 = (cnt >= 5u) ? warp_reduce_sum(u4) : 0.0f;
        if (lane == 0u) {
            out_mid[static_cast<size_t>(p0) * N + n] = eval_swiglu(gt0, ut0, swiglu_limit);
            if (cnt >= 2u) out_mid[static_cast<size_t>(p1) * N + n] = eval_swiglu(gt1, ut1, swiglu_limit);
            if (cnt >= 3u) out_mid[static_cast<size_t>(p2) * N + n] = eval_swiglu(gt2, ut2, swiglu_limit);
            if (cnt >= 4u) out_mid[static_cast<size_t>(p3) * N + n] = eval_swiglu(gt3, ut3, swiglu_limit);
            if (cnt >= 5u) out_mid[static_cast<size_t>(p4) * N + n] = eval_swiglu(gt4, ut4, swiglu_limit);
        }
        return;
    }

    const uint32_t nb = K >> 6u;
    const uint32_t n_u2 = K >> 5u;
    const size_t q2_mat_bytes = static_cast<size_t>(N) * (K >> 2u);
    const size_t gate_mat_bytes = q2_mat_bytes + static_cast<size_t>(N) * nb * sizeof(uint16_t);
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
            const float g_sc = __half2float(*reinterpret_cast<const __half*>(wg_sc + (u >> 1u)));
            const float u_sc = __half2float(*reinterpret_cast<const __half*>(wu_sc + (u >> 1u)));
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
        const float gt = warp_reduce_sum(g0);
        const float ut = warp_reduce_sum(u0);
        if (lane == 0u) out_mid[static_cast<size_t>(p0) * N + n] = eval_swiglu(gt, ut, swiglu_limit);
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
            const float g_sc = __half2float(*reinterpret_cast<const __half*>(wg_sc + (u >> 1u)));
            const float u_sc = __half2float(*reinterpret_cast<const __half*>(wu_sc + (u >> 1u)));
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
        const float g_sc = __half2float(*reinterpret_cast<const __half*>(wg_sc + (u >> 1u)));
        const float u_sc = __half2float(*reinterpret_cast<const __half*>(wu_sc + (u >> 1u)));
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

    if (grp._pad0 != 0u) {
        const size_t gate_mat_bytes = static_cast<size_t>(N) * (K >> 3u) + static_cast<size_t>(N) * (K >> 6u) * sizeof(uint16_t);
        const uint8_t* down_ptr = group_ptrs[grp_idx] + 2ULL * gate_mat_bytes;
        const uint32_t nb = N >> 6u;
        const uint32_t n_f4 = N >> 2u;
        const size_t down_q1_bytes = static_cast<size_t>(K) * (N >> 3u);
        const uint2* wd_q1 = reinterpret_cast<const uint2*>(down_ptr + static_cast<size_t>(k) * nb * sizeof(uint2));
        const uint16_t* wd_sc = reinterpret_cast<const uint16_t*>(down_ptr + down_q1_bytes + static_cast<size_t>(k) * nb * sizeof(uint16_t));

        const uint32_t p0 = grp.pair_idx[0];
        const uint32_t p1 = (cnt >= 2u) ? grp.pair_idx[1] : 0u;
        const uint32_t p2 = (cnt >= 3u) ? grp.pair_idx[2] : 0u;
        const uint32_t p3 = (cnt >= 4u) ? grp.pair_idx[3] : 0u;
        const uint32_t p4 = (cnt >= 5u) ? grp.pair_idx[4] : 0u;
        const float4* m0 = reinterpret_cast<const float4*>(mid_rot + static_cast<size_t>(p0) * N);
        const float4* m1 = (cnt >= 2u) ? reinterpret_cast<const float4*>(mid_rot + static_cast<size_t>(p1) * N) : nullptr;
        const float4* m2 = (cnt >= 3u) ? reinterpret_cast<const float4*>(mid_rot + static_cast<size_t>(p2) * N) : nullptr;
        const float4* m3 = (cnt >= 4u) ? reinterpret_cast<const float4*>(mid_rot + static_cast<size_t>(p3) * N) : nullptr;
        const float4* m4 = (cnt >= 5u) ? reinterpret_cast<const float4*>(mid_rot + static_cast<size_t>(p4) * N) : nullptr;
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f, d4 = 0.0f;
        for (uint32_t idx = lane; idx < n_f4; idx += 32u) {
            const uint32_t b = idx >> 4u;
            const uint32_t g = idx & 15u;
            const uint2 dm = __ldg(wd_q1 + b);
            const float d_sc = __half2float(*reinterpret_cast<const __half*>(wd_sc + b)) * 1.51031004f;
            const float4 wd = decode_htq1_signs(dm, g);
            d0 += d_sc * dot_f4(wd, m0[idx]);
            if (cnt >= 2u) d1 += d_sc * dot_f4(wd, m1[idx]);
            if (cnt >= 3u) d2 += d_sc * dot_f4(wd, m2[idx]);
            if (cnt >= 4u) d3 += d_sc * dot_f4(wd, m3[idx]);
            if (cnt >= 5u) d4 += d_sc * dot_f4(wd, m4[idx]);
        }
        const float dt0 = warp_reduce_sum(d0);
        const float dt1 = (cnt >= 2u) ? warp_reduce_sum(d1) : 0.0f;
        const float dt2 = (cnt >= 3u) ? warp_reduce_sum(d2) : 0.0f;
        const float dt3 = (cnt >= 4u) ? warp_reduce_sum(d3) : 0.0f;
        const float dt4 = (cnt >= 5u) ? warp_reduce_sum(d4) : 0.0f;
        if (lane == 0u) {
            out_partial[static_cast<size_t>(p0) * K + k] = grp.weight[0] * dt0;
            if (cnt >= 2u) out_partial[static_cast<size_t>(p1) * K + k] = grp.weight[1] * dt1;
            if (cnt >= 3u) out_partial[static_cast<size_t>(p2) * K + k] = grp.weight[2] * dt2;
            if (cnt >= 4u) out_partial[static_cast<size_t>(p3) * K + k] = grp.weight[3] * dt3;
            if (cnt >= 5u) out_partial[static_cast<size_t>(p4) * K + k] = grp.weight[4] * dt4;
        }
        return;
    }

    const size_t gate_mat_bytes = static_cast<size_t>(N) * (K >> 2u) + static_cast<size_t>(N) * (K >> 6u) * sizeof(uint16_t);
    const uint8_t* down_ptr = group_ptrs[grp_idx] + 2ULL * gate_mat_bytes;
    const uint32_t nb = N >> 6u;
    const uint32_t n_u2 = N >> 5u;
    const size_t down_q2_bytes = static_cast<size_t>(K) * (N >> 2u);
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
    for (uint32_t e = 0; e < topk; ++e) acc += partial[static_cast<size_t>(b * topk + e) * K + k];
    out_y[static_cast<size_t>(b) * K + k] = acc;
}

__device__ __forceinline__ float decode_fp8_e4m3_fast(uint8_t b) {
    const uint32_t abs7 = b & 0x7Fu;
    if (abs7 == 0u || abs7 == 0x7Fu) return 0.0f;
    const uint32_t sign = (static_cast<uint32_t>(b) & 0x80u) << 24;
    if (abs7 < 8u) {
        const uint32_t mag = __float_as_uint(static_cast<float>(abs7) * (1.0f / 512.0f));
        return __uint_as_float(sign | mag);
    }
    return __uint_as_float(sign | ((abs7 + 0x3C0u) << 20));
}

template <uint32_t BCnt>
__global__ void fp8_ue8m0_matvec_vec4_kernel(const uint8_t* __restrict__ w_ptr,
                                             const uint8_t* __restrict__ s_ptr,
                                             uint32_t sc_cols,
                                             const float* __restrict__ x_packed,
                                             float* __restrict__ y_packed,
                                             uint32_t rows,
                                             uint32_t cols,
                                             uint32_t w_row_offset,
                                             uint32_t b_offset,
                                             uint32_t B_total) {
    const uint32_t warp_id = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row = blockIdx.x * 4u + warp_id;
    if (row >= rows) return;

    const uint32_t abs_r = w_row_offset + row;
    const uint8_t* wr = w_ptr + static_cast<size_t>(abs_r) * cols;
    const uint8_t* sr = s_ptr + (static_cast<size_t>(abs_r) >> 5) * sc_cols;
    const uint32_t nb4 = cols >> 7;
    const uint32_t sub = lane >> 3;

    float acc[BCnt];
#pragma unroll
    for (uint32_t t = 0u; t < BCnt; ++t) acc[t] = 0.0f;

    for (uint32_t blk4 = 0u; blk4 < nb4; ++blk4) {
        const uint8_t sb = __ldg(&sr[(blk4 << 2) + sub]);
        const uint32_t col = (blk4 << 7) + (lane << 2);
        const uchar4 u4 = *reinterpret_cast<const uchar4*>(wr + col);
        const float sc = (sb == 0u) ? 0.0f : __uint_as_float(static_cast<uint32_t>(sb) << 23);
        const float w0 = decode_fp8_e4m3_fast(u4.x) * sc;
        const float w1 = decode_fp8_e4m3_fast(u4.y) * sc;
        const float w2 = decode_fp8_e4m3_fast(u4.z) * sc;
        const float w3 = decode_fp8_e4m3_fast(u4.w) * sc;
#pragma unroll
        for (uint32_t t = 0u; t < BCnt; ++t) {
            const float4 xv = *reinterpret_cast<const float4*>(x_packed + static_cast<size_t>(b_offset + t) * cols + col);
            acc[t] = fmaf(w0, xv.x, fmaf(w1, xv.y, fmaf(w2, xv.z, fmaf(w3, xv.w, acc[t]))));
        }
    }
#pragma unroll
    for (uint32_t t = 0u; t < BCnt; ++t) {
        const float s = warp_reduce_sum(acc[t]);
        if (lane == 0u && (b_offset + t) < B_total) {
            y_packed[static_cast<size_t>(b_offset + t) * rows + row] = s;
        }
    }
}

__global__ void fp8_ue8m0_matvec_vec4_var_kernel(const uint8_t* __restrict__ w_ptr,
                                                 const uint8_t* __restrict__ s_ptr,
                                                 uint32_t sc_cols,
                                                 const float* __restrict__ x_packed,
                                                 float* __restrict__ y_packed,
                                                 uint32_t rows,
                                                 uint32_t cols,
                                                 uint32_t w_row_offset,
                                                 uint32_t b_offset,
                                                 uint32_t b_cnt,
                                                 uint32_t B_total) {
    const uint32_t warp_id = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row = blockIdx.x * 4u + warp_id;
    if (row >= rows) return;

    const uint32_t abs_r = w_row_offset + row;
    const uint8_t* wr = w_ptr + static_cast<size_t>(abs_r) * cols;
    const uint8_t* sr = s_ptr + (static_cast<size_t>(abs_r) >> 5) * sc_cols;
    const uint32_t nb4 = cols >> 7;
    const uint32_t sub = lane >> 3;

    float acc[9] = {};
    for (uint32_t blk4 = 0u; blk4 < nb4; ++blk4) {
        const uint8_t sb = __ldg(&sr[(blk4 << 2) + sub]);
        const uint32_t col = (blk4 << 7) + (lane << 2);
        const uchar4 u4 = *reinterpret_cast<const uchar4*>(wr + col);
        const float sc = (sb == 0u) ? 0.0f : __uint_as_float(static_cast<uint32_t>(sb) << 23);
        const float w0 = decode_fp8_e4m3_fast(u4.x) * sc;
        const float w1 = decode_fp8_e4m3_fast(u4.y) * sc;
        const float w2 = decode_fp8_e4m3_fast(u4.z) * sc;
        const float w3 = decode_fp8_e4m3_fast(u4.w) * sc;
        for (uint32_t t = 0u; t < b_cnt; ++t) {
            const float4 xv = *reinterpret_cast<const float4*>(x_packed + static_cast<size_t>(b_offset + t) * cols + col);
            acc[t] = fmaf(w0, xv.x, fmaf(w1, xv.y, fmaf(w2, xv.z, fmaf(w3, xv.w, acc[t]))));
        }
    }
    for (uint32_t t = 0u; t < b_cnt; ++t) {
        const float s = warp_reduce_sum(acc[t]);
        if (lane == 0u && (b_offset + t) < B_total) {
            y_packed[static_cast<size_t>(b_offset + t) * rows + row] = s;
        }
    }
}

template <uint32_t BCnt>
__global__ void fp8_ue8m0_grouped_matvec_vec4_kernel(const uint8_t* __restrict__ w_ptr,
                                                     const uint8_t* __restrict__ s_ptr,
                                                     uint32_t sc_cols,
                                                     const float* __restrict__ x_packed,
                                                     float* __restrict__ y_packed,
                                                     uint32_t group_out_rows,
                                                     uint32_t group_in_dim,
                                                     uint32_t o_groups,
                                                     uint32_t b_offset,
                                                     uint32_t B_total) {
    const uint32_t warp_id = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t g = blockIdx.y;
    const uint32_t r_in_g = blockIdx.x * 4u + warp_id;
    if (g >= o_groups || r_in_g >= group_out_rows) return;

    const uint32_t abs_r = g * group_out_rows + r_in_g;
    const uint32_t total_in = o_groups * group_in_dim;
    const uint32_t total_out = o_groups * group_out_rows;
    const uint8_t* wr = w_ptr + static_cast<size_t>(abs_r) * group_in_dim;
    const uint8_t* sr = s_ptr + (static_cast<size_t>(abs_r) >> 5) * sc_cols;
    const uint32_t nb4 = group_in_dim >> 7;
    const uint32_t sub = lane >> 3;

    float acc[BCnt];
#pragma unroll
    for (uint32_t t = 0u; t < BCnt; ++t) acc[t] = 0.0f;

    for (uint32_t blk4 = 0u; blk4 < nb4; ++blk4) {
        const uint8_t sb = __ldg(&sr[(blk4 << 2) + sub]);
        const uint32_t col = (blk4 << 7) + (lane << 2);
        const uchar4 u4 = *reinterpret_cast<const uchar4*>(wr + col);
        const float sc = (sb == 0u) ? 0.0f : __uint_as_float(static_cast<uint32_t>(sb) << 23);
        const float w0 = decode_fp8_e4m3_fast(u4.x) * sc;
        const float w1 = decode_fp8_e4m3_fast(u4.y) * sc;
        const float w2 = decode_fp8_e4m3_fast(u4.z) * sc;
        const float w3 = decode_fp8_e4m3_fast(u4.w) * sc;
#pragma unroll
        for (uint32_t t = 0u; t < BCnt; ++t) {
            const float* xp = x_packed + static_cast<size_t>(b_offset + t) * total_in + static_cast<size_t>(g) * group_in_dim + col;
            const float4 xv = *reinterpret_cast<const float4*>(xp);
            acc[t] = fmaf(w0, xv.x, fmaf(w1, xv.y, fmaf(w2, xv.z, fmaf(w3, xv.w, acc[t]))));
        }
    }
#pragma unroll
    for (uint32_t t = 0u; t < BCnt; ++t) {
        const float s = warp_reduce_sum(acc[t]);
        if (lane == 0u && (b_offset + t) < B_total) {
            y_packed[static_cast<size_t>(b_offset + t) * total_out + abs_r] = s;
        }
    }
}

__global__ void fp8_ue8m0_grouped_matvec_vec4_var_kernel(const uint8_t* __restrict__ w_ptr,
                                                         const uint8_t* __restrict__ s_ptr,
                                                         uint32_t sc_cols,
                                                         const float* __restrict__ x_packed,
                                                         float* __restrict__ y_packed,
                                                         uint32_t group_out_rows,
                                                         uint32_t group_in_dim,
                                                         uint32_t o_groups,
                                                         uint32_t b_offset,
                                                         uint32_t b_cnt,
                                                         uint32_t B_total) {
    const uint32_t warp_id = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t g = blockIdx.y;
    const uint32_t r_in_g = blockIdx.x * 4u + warp_id;
    if (g >= o_groups || r_in_g >= group_out_rows) return;

    const uint32_t abs_r = g * group_out_rows + r_in_g;
    const uint32_t total_in = o_groups * group_in_dim;
    const uint32_t total_out = o_groups * group_out_rows;
    const uint8_t* wr = w_ptr + static_cast<size_t>(abs_r) * group_in_dim;
    const uint8_t* sr = s_ptr + (static_cast<size_t>(abs_r) >> 5) * sc_cols;
    const uint32_t nb4 = group_in_dim >> 7;
    const uint32_t sub = lane >> 3;

    float acc[9] = {};
    for (uint32_t blk4 = 0u; blk4 < nb4; ++blk4) {
        const uint8_t sb = __ldg(&sr[(blk4 << 2) + sub]);
        const uint32_t col = (blk4 << 7) + (lane << 2);
        const uchar4 u4 = *reinterpret_cast<const uchar4*>(wr + col);
        const float sc = (sb == 0u) ? 0.0f : __uint_as_float(static_cast<uint32_t>(sb) << 23);
        const float w0 = decode_fp8_e4m3_fast(u4.x) * sc;
        const float w1 = decode_fp8_e4m3_fast(u4.y) * sc;
        const float w2 = decode_fp8_e4m3_fast(u4.z) * sc;
        const float w3 = decode_fp8_e4m3_fast(u4.w) * sc;
        for (uint32_t t = 0u; t < b_cnt; ++t) {
            const float* xp = x_packed + static_cast<size_t>(b_offset + t) * total_in + static_cast<size_t>(g) * group_in_dim + col;
            const float4 xv = *reinterpret_cast<const float4*>(xp);
            acc[t] = fmaf(w0, xv.x, fmaf(w1, xv.y, fmaf(w2, xv.z, fmaf(w3, xv.w, acc[t]))));
        }
    }
    for (uint32_t t = 0u; t < b_cnt; ++t) {
        const float s = warp_reduce_sum(acc[t]);
        if (lane == 0u && (b_offset + t) < B_total) {
            y_packed[static_cast<size_t>(b_offset + t) * total_out + abs_r] = s;
        }
    }
}

__global__ void fp8_ue8m0_matvec_chunk_kernel(const uint8_t* __restrict__ w_ptr,
                                              const uint8_t* __restrict__ s_ptr,
                                              uint32_t sc_cols,
                                              const float* __restrict__ x_packed,
                                              float* __restrict__ y_packed,
                                              uint32_t rows,
                                              uint32_t cols,
                                              uint32_t w_row_offset,
                                              uint32_t b_offset,
                                              uint32_t b_cnt,
                                              uint32_t B_total) {
    const uint32_t warp_id = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row = blockIdx.x * 4u + warp_id;
    if (row >= rows) return;

    const uint32_t abs_r = w_row_offset + row;
    const uint8_t* wr = w_ptr + static_cast<size_t>(abs_r) * cols;
    const uint8_t* sr = s_ptr + (static_cast<size_t>(abs_r) >> 5) * sc_cols;
    const uint32_t nb = cols >> 5;

    float acc[9] = {};
    for (uint32_t blk = 0u; blk < nb; ++blk) {
        const uint8_t sb = sr[blk];
        if (sb == 0u) continue;
        const float sc = __uint_as_float(static_cast<uint32_t>(sb) << 23);
        const float wf = decode_fp8_e4m3_fast(wr[blk * 32u + lane]) * sc;
        const uint32_t col = blk * 32u + lane;
#pragma unroll
        for (uint32_t t = 0u; t < 9u; ++t) {
            if (t < b_cnt) {
                const float xv = x_packed[static_cast<size_t>(b_offset + t) * cols + col];
                acc[t] = fmaf(wf, xv, acc[t]);
            }
        }
    }
    for (uint32_t t = 0u; t < b_cnt; ++t) {
        const float s = warp_reduce_sum(acc[t]);
        if (lane == 0u && (b_offset + t) < B_total) {
            y_packed[static_cast<size_t>(b_offset + t) * rows + row] = s;
        }
    }
}

__global__ void rmsnorm_device_kernel(const float* __restrict__ x,
                                      const void* __restrict__ weight,
                                      int w_dtype,
                                      float* __restrict__ y,
                                      uint32_t dim,
                                      float eps) {
    const uint32_t b = blockIdx.x;
    const float* xb = x + static_cast<size_t>(b) * dim;
    float* yb = y + static_cast<size_t>(b) * dim;
    double ss = 0.0;
    for (uint32_t i = threadIdx.x; i < dim; i += blockDim.x) {
        const double v = static_cast<double>(xb[i]);
        ss += v * v;
    }
    __shared__ double s_sum[256];
    s_sum[threadIdx.x] = ss;
    __syncthreads();
    for (uint32_t s = 128u; s > 0u; s >>= 1) {
        if (threadIdx.x < s) s_sum[threadIdx.x] += s_sum[threadIdx.x + s];
        __syncthreads();
    }
    const float inv = rsqrtf(static_cast<float>(s_sum[0] / static_cast<double>(dim)) + eps);
    if (w_dtype == 1) {
        const uint16_t* wb = static_cast<const uint16_t*>(weight);
        for (uint32_t i = threadIdx.x; i < dim; i += blockDim.x) {
            const float wf = __uint_as_float(static_cast<uint32_t>(wb[i]) << 16);
            yb[i] = xb[i] * inv * wf;
        }
    } else {
        const float* wf = static_cast<const float*>(weight);
        for (uint32_t i = threadIdx.x; i < dim; i += blockDim.x) {
            yb[i] = xb[i] * inv * wf[i];
        }
    }
}

__global__ void swiglu_vec_kernel(const float* __restrict__ g,
                                  const float* __restrict__ u,
                                  float* __restrict__ mid,
                                  size_t n,
                                  float limit) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) mid[i] = eval_swiglu(g[i], u[i], limit);
}

__global__ void add_vec_kernel(float* __restrict__ dst, const float* __restrict__ src, size_t n) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) dst[i] += src[i];
}

__global__ void bf16_matvec_chunk_kernel(const uint16_t* __restrict__ w_ptr,
                                         const float* __restrict__ x_packed,
                                         float* __restrict__ y_packed,
                                         uint32_t rows,
                                         uint32_t cols,
                                         uint32_t w_row_offset,
                                         uint32_t b_offset,
                                         uint32_t b_cnt,
                                         uint32_t B_total) {
    const uint32_t warp_id = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row = blockIdx.x * 4u + warp_id;
    if (row >= rows) return;

    const uint16_t* wr = w_ptr + static_cast<size_t>(w_row_offset + row) * cols;
    float acc[9] = {};
    for (uint32_t c = lane * 2u; c < cols; c += 64u) {
        const uint32_t pair = *reinterpret_cast<const uint32_t*>(wr + c);
        const float w0 = __uint_as_float((pair & 0xFFFFu) << 16);
        const float w1 = __uint_as_float(pair & 0xFFFF0000u);
#pragma unroll
        for (uint32_t t = 0u; t < 9u; ++t) {
            if (t < b_cnt) {
                const float2 xv = *reinterpret_cast<const float2*>(x_packed + static_cast<size_t>(b_offset + t) * cols + c);
                acc[t] = fmaf(w0, xv.x, fmaf(w1, xv.y, acc[t]));
            }
        }
    }
    for (uint32_t t = 0u; t < b_cnt; ++t) {
        const float s = warp_reduce_sum(acc[t]);
        if (lane == 0u && (b_offset + t) < B_total) {
            y_packed[static_cast<size_t>(b_offset + t) * rows + row] = s;
        }
    }
}

__global__ void quantize_x_q8_64_kernel(const float* __restrict__ x_packed,
                                        int8_t* __restrict__ x_q8,
                                        float* __restrict__ x_sc,
                                        uint32_t cols,
                                        uint32_t nb) {
    const uint32_t b = blockIdx.y;
    const uint32_t blk = blockIdx.x;
    const uint32_t t = threadIdx.x;
    const float v = x_packed[static_cast<size_t>(b) * cols + static_cast<size_t>(blk) * 64u + t];
    __shared__ float s_abs[64];
    s_abs[t] = fabsf(v);
    __syncthreads();
    for (uint32_t s = 32u; s > 0u; s >>= 1) {
        if (t < s) s_abs[t] = fmaxf(s_abs[t], s_abs[t + s]);
        __syncthreads();
    }
    const float max_abs = s_abs[0];
    int8_t qv = 0;
    if (max_abs > 1e-30f) {
        const int qi = __float2int_rn(v * (127.0f / max_abs));
        qv = static_cast<int8_t>(max(-127, min(127, qi)));
    }
    x_q8[static_cast<size_t>(b) * cols + static_cast<size_t>(blk) * 64u + t] = qv;
    if (t == 0u) {
        x_sc[static_cast<size_t>(b) * nb + blk] = (max_abs > 1e-30f) ? (max_abs / 127.0f) : 0.0f;
    }
}

template <uint32_t BCnt>
__global__ void q8_64_dp4a_matvec_kernel(const int8_t* __restrict__ w_q8,
                                         const float* __restrict__ w_sc,
                                         const int8_t* __restrict__ x_q8,
                                         const float* __restrict__ x_sc,
                                         float* __restrict__ y_packed,
                                         uint32_t rows,
                                         uint32_t cols,
                                         uint32_t nb,
                                         uint32_t b_offset,
                                         uint32_t B_total) {
    const uint32_t warp_id = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row = blockIdx.x * 4u + warp_id;
    if (row >= rows) return;

    const int8_t* wr = w_q8 + static_cast<size_t>(row) * cols;
    const float* ws = w_sc + static_cast<size_t>(row) * nb;

    float acc[BCnt];
#pragma unroll
    for (uint32_t t = 0u; t < BCnt; ++t) acc[t] = 0.0f;

    for (uint32_t c = lane * 4u; c < cols; c += 128u) {
        const uint32_t blk = c >> 6;
        const int w4 = *reinterpret_cast<const int*>(wr + c);
        const float wsc = __ldg(&ws[blk]);
#pragma unroll
        for (uint32_t t = 0u; t < BCnt; ++t) {
            const uint32_t bi = b_offset + t;
            const int x4 = *reinterpret_cast<const int*>(x_q8 + static_cast<size_t>(bi) * cols + c);
            const int dp = __dp4a(w4, x4, 0);
            const float xsc = __ldg(&x_sc[static_cast<size_t>(bi) * nb + blk]);
            acc[t] = fmaf(static_cast<float>(dp), wsc * xsc, acc[t]);
        }
    }
#pragma unroll
    for (uint32_t t = 0u; t < BCnt; ++t) {
        const float s = warp_reduce_sum(acc[t]);
        if (lane == 0u && (b_offset + t) < B_total) {
            y_packed[static_cast<size_t>(b_offset + t) * rows + row] = s;
        }
    }
}

__global__ void q8_64_dp4a_matvec_var_kernel(const int8_t* __restrict__ w_q8,
                                             const float* __restrict__ w_sc,
                                             const int8_t* __restrict__ x_q8,
                                             const float* __restrict__ x_sc,
                                             float* __restrict__ y_packed,
                                             uint32_t rows,
                                             uint32_t cols,
                                             uint32_t nb,
                                             uint32_t b_offset,
                                             uint32_t b_cnt,
                                             uint32_t B_total) {
    const uint32_t warp_id = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row = blockIdx.x * 4u + warp_id;
    if (row >= rows) return;

    const int8_t* wr = w_q8 + static_cast<size_t>(row) * cols;
    const float* ws = w_sc + static_cast<size_t>(row) * nb;

    float acc[9] = {};
    for (uint32_t c = lane * 4u; c < cols; c += 128u) {
        const uint32_t blk = c >> 6;
        const int w4 = *reinterpret_cast<const int*>(wr + c);
        const float wsc = __ldg(&ws[blk]);
        for (uint32_t t = 0u; t < b_cnt; ++t) {
            const uint32_t bi = b_offset + t;
            const int x4 = *reinterpret_cast<const int*>(x_q8 + static_cast<size_t>(bi) * cols + c);
            const int dp = __dp4a(w4, x4, 0);
            const float xsc = __ldg(&x_sc[static_cast<size_t>(bi) * nb + blk]);
            acc[t] = fmaf(static_cast<float>(dp), wsc * xsc, acc[t]);
        }
    }
    for (uint32_t t = 0u; t < b_cnt; ++t) {
        const float s = warp_reduce_sum(acc[t]);
        if (lane == 0u && (b_offset + t) < B_total) {
            y_packed[static_cast<size_t>(b_offset + t) * rows + row] = s;
        }
    }
}

template <uint32_t BCnt>
__global__ void q4_64_dp4a_matvec_kernel(const uint8_t* __restrict__ w_q4,
                                         const float* __restrict__ w_sc,
                                         const int8_t* __restrict__ x_q8,
                                         const float* __restrict__ x_sc,
                                         float* __restrict__ y_packed,
                                         uint32_t rows,
                                         uint32_t cols,
                                         uint32_t nb,
                                         uint32_t w_row_offset,
                                         uint32_t b_offset,
                                         uint32_t B_total) {
    const uint32_t warp_id = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row = blockIdx.x * 4u + warp_id;
    if (row >= rows) return;

    const uint32_t abs_r = w_row_offset + row;
    const uint8_t* wr = w_q4 + static_cast<size_t>(abs_r) * (cols >> 1);
    const float* ws = w_sc + static_cast<size_t>(abs_r) * nb;
    const uint32_t blk_lane = lane >> 3;
    const uint32_t sub = lane & 7u;

    float acc[BCnt];
#pragma unroll
    for (uint32_t t = 0u; t < BCnt; ++t) acc[t] = 0.0f;

    for (uint32_t blk_base = 0u; blk_base < nb; blk_base += 4u) {
        const uint32_t blk = blk_base + blk_lane;
        if (blk < nb) {
            const uint32_t p = reinterpret_cast<const uint32_t*>(wr + static_cast<size_t>(blk) * 32u)[sub];
            const int w_lo = static_cast<int>(p & 0x0F0F0F0Fu);
            const int w_hi = static_cast<int>((p >> 4) & 0x0F0F0F0Fu);
            const float wsc = __ldg(&ws[blk]);
#pragma unroll
            for (uint32_t t = 0u; t < BCnt; ++t) {
                const uint32_t bi = b_offset + t;
                const int* xp = reinterpret_cast<const int*>(
                    x_q8 + static_cast<size_t>(bi) * cols + static_cast<size_t>(blk) * 64u);
                const int x_lo = xp[sub];
                const int x_hi = xp[8u + sub];
                const int dp = __dp4a(w_lo, x_lo, __dp4a(w_hi, x_hi, 0));
                const int sx = __dp4a(0x01010101, x_lo, __dp4a(0x01010101, x_hi, 0));
                const float xsc = __ldg(&x_sc[static_cast<size_t>(bi) * nb + blk]);
                acc[t] = fmaf(static_cast<float>(dp - (sx << 3)), wsc * xsc, acc[t]);
            }
        }
    }
#pragma unroll
    for (uint32_t t = 0u; t < BCnt; ++t) {
        const float s = warp_reduce_sum(acc[t]);
        if (lane == 0u && (b_offset + t) < B_total) {
            y_packed[static_cast<size_t>(b_offset + t) * rows + row] = s;
        }
    }
}

__global__ void q4_64_dp4a_matvec_var_kernel(const uint8_t* __restrict__ w_q4,
                                             const float* __restrict__ w_sc,
                                             const int8_t* __restrict__ x_q8,
                                             const float* __restrict__ x_sc,
                                             float* __restrict__ y_packed,
                                             uint32_t rows,
                                             uint32_t cols,
                                             uint32_t nb,
                                             uint32_t w_row_offset,
                                             uint32_t b_offset,
                                             uint32_t b_cnt,
                                             uint32_t B_total) {
    const uint32_t warp_id = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row = blockIdx.x * 4u + warp_id;
    if (row >= rows) return;

    const uint32_t abs_r = w_row_offset + row;
    const uint8_t* wr = w_q4 + static_cast<size_t>(abs_r) * (cols >> 1);
    const float* ws = w_sc + static_cast<size_t>(abs_r) * nb;
    const uint32_t blk_lane = lane >> 3;
    const uint32_t sub = lane & 7u;

    float acc[9] = {};
    for (uint32_t blk_base = 0u; blk_base < nb; blk_base += 4u) {
        const uint32_t blk = blk_base + blk_lane;
        if (blk < nb) {
            const uint32_t p = reinterpret_cast<const uint32_t*>(wr + static_cast<size_t>(blk) * 32u)[sub];
            const int w_lo = static_cast<int>(p & 0x0F0F0F0Fu);
            const int w_hi = static_cast<int>((p >> 4) & 0x0F0F0F0Fu);
            const float wsc = __ldg(&ws[blk]);
            for (uint32_t t = 0u; t < b_cnt; ++t) {
                const uint32_t bi = b_offset + t;
                const int* xp = reinterpret_cast<const int*>(
                    x_q8 + static_cast<size_t>(bi) * cols + static_cast<size_t>(blk) * 64u);
                const int x_lo = xp[sub];
                const int x_hi = xp[8u + sub];
                const int dp = __dp4a(w_lo, x_lo, __dp4a(w_hi, x_hi, 0));
                const int sx = __dp4a(0x01010101, x_lo, __dp4a(0x01010101, x_hi, 0));
                const float xsc = __ldg(&x_sc[static_cast<size_t>(bi) * nb + blk]);
                acc[t] = fmaf(static_cast<float>(dp - (sx << 3)), wsc * xsc, acc[t]);
            }
        }
    }
    for (uint32_t t = 0u; t < b_cnt; ++t) {
        const float s = warp_reduce_sum(acc[t]);
        if (lane == 0u && (b_offset + t) < B_total) {
            y_packed[static_cast<size_t>(b_offset + t) * rows + row] = s;
        }
    }
}

template <uint32_t BCnt>
__global__ void q4_64_grouped_dp4a_matvec_kernel(const uint8_t* __restrict__ w_q4,
                                                 const float* __restrict__ w_sc,
                                                 const int8_t* __restrict__ x_q8,
                                                 const float* __restrict__ x_sc,
                                                 float* __restrict__ y_packed,
                                                 uint32_t group_out_rows,
                                                 uint32_t group_in_dim,
                                                 uint32_t o_groups,
                                                 uint32_t b_offset,
                                                 uint32_t B_total) {
    const uint32_t warp_id = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t g = blockIdx.y;
    const uint32_t r_in_g = blockIdx.x * 4u + warp_id;
    if (g >= o_groups || r_in_g >= group_out_rows) return;

    const uint32_t abs_r = g * group_out_rows + r_in_g;
    const uint32_t total_in = o_groups * group_in_dim;
    const uint32_t total_out = o_groups * group_out_rows;
    const uint32_t nb_g = group_in_dim >> 6;
    const uint32_t nb_total = o_groups * nb_g;
    const uint8_t* wr = w_q4 + static_cast<size_t>(abs_r) * (group_in_dim >> 1);
    const float* ws = w_sc + static_cast<size_t>(abs_r) * nb_g;
    const uint32_t blk_lane = lane >> 3;
    const uint32_t sub = lane & 7u;

    float acc[BCnt];
#pragma unroll
    for (uint32_t t = 0u; t < BCnt; ++t) acc[t] = 0.0f;

    for (uint32_t blk_base = 0u; blk_base < nb_g; blk_base += 4u) {
        const uint32_t blk = blk_base + blk_lane;
        if (blk < nb_g) {
            const uint32_t p = reinterpret_cast<const uint32_t*>(wr + static_cast<size_t>(blk) * 32u)[sub];
            const int w_lo = static_cast<int>(p & 0x0F0F0F0Fu);
            const int w_hi = static_cast<int>((p >> 4) & 0x0F0F0F0Fu);
            const float wsc = __ldg(&ws[blk]);
#pragma unroll
            for (uint32_t t = 0u; t < BCnt; ++t) {
                const uint32_t bi = b_offset + t;
                const int* xp = reinterpret_cast<const int*>(
                    x_q8 + static_cast<size_t>(bi) * total_in + static_cast<size_t>(g) * group_in_dim + static_cast<size_t>(blk) * 64u);
                const int x_lo = xp[sub];
                const int x_hi = xp[8u + sub];
                const int dp = __dp4a(w_lo, x_lo, __dp4a(w_hi, x_hi, 0));
                const int sx = __dp4a(0x01010101, x_lo, __dp4a(0x01010101, x_hi, 0));
                const float xsc = __ldg(&x_sc[static_cast<size_t>(bi) * nb_total + static_cast<size_t>(g) * nb_g + blk]);
                acc[t] = fmaf(static_cast<float>(dp - (sx << 3)), wsc * xsc, acc[t]);
            }
        }
    }
#pragma unroll
    for (uint32_t t = 0u; t < BCnt; ++t) {
        const float s = warp_reduce_sum(acc[t]);
        if (lane == 0u && (b_offset + t) < B_total) {
            y_packed[static_cast<size_t>(b_offset + t) * total_out + abs_r] = s;
        }
    }
}

__global__ void q4_64_grouped_dp4a_matvec_var_kernel(const uint8_t* __restrict__ w_q4,
                                                     const float* __restrict__ w_sc,
                                                     const int8_t* __restrict__ x_q8,
                                                     const float* __restrict__ x_sc,
                                                     float* __restrict__ y_packed,
                                                     uint32_t group_out_rows,
                                                     uint32_t group_in_dim,
                                                     uint32_t o_groups,
                                                     uint32_t b_offset,
                                                     uint32_t b_cnt,
                                                     uint32_t B_total) {
    const uint32_t warp_id = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t g = blockIdx.y;
    const uint32_t r_in_g = blockIdx.x * 4u + warp_id;
    if (g >= o_groups || r_in_g >= group_out_rows) return;

    const uint32_t abs_r = g * group_out_rows + r_in_g;
    const uint32_t total_in = o_groups * group_in_dim;
    const uint32_t total_out = o_groups * group_out_rows;
    const uint32_t nb_g = group_in_dim >> 6;
    const uint32_t nb_total = o_groups * nb_g;
    const uint8_t* wr = w_q4 + static_cast<size_t>(abs_r) * (group_in_dim >> 1);
    const float* ws = w_sc + static_cast<size_t>(abs_r) * nb_g;
    const uint32_t blk_lane = lane >> 3;
    const uint32_t sub = lane & 7u;

    float acc[9] = {};
    for (uint32_t blk_base = 0u; blk_base < nb_g; blk_base += 4u) {
        const uint32_t blk = blk_base + blk_lane;
        if (blk < nb_g) {
            const uint32_t p = reinterpret_cast<const uint32_t*>(wr + static_cast<size_t>(blk) * 32u)[sub];
            const int w_lo = static_cast<int>(p & 0x0F0F0F0Fu);
            const int w_hi = static_cast<int>((p >> 4) & 0x0F0F0F0Fu);
            const float wsc = __ldg(&ws[blk]);
            for (uint32_t t = 0u; t < b_cnt; ++t) {
                const uint32_t bi = b_offset + t;
                const int* xp = reinterpret_cast<const int*>(
                    x_q8 + static_cast<size_t>(bi) * total_in + static_cast<size_t>(g) * group_in_dim + static_cast<size_t>(blk) * 64u);
                const int x_lo = xp[sub];
                const int x_hi = xp[8u + sub];
                const int dp = __dp4a(w_lo, x_lo, __dp4a(w_hi, x_hi, 0));
                const int sx = __dp4a(0x01010101, x_lo, __dp4a(0x01010101, x_hi, 0));
                const float xsc = __ldg(&x_sc[static_cast<size_t>(bi) * nb_total + static_cast<size_t>(g) * nb_g + blk]);
                acc[t] = fmaf(static_cast<float>(dp - (sx << 3)), wsc * xsc, acc[t]);
            }
        }
    }
    for (uint32_t t = 0u; t < b_cnt; ++t) {
        const float s = warp_reduce_sum(acc[t]);
        if (lane == 0u && (b_offset + t) < B_total) {
            y_packed[static_cast<size_t>(b_offset + t) * total_out + abs_r] = s;
        }
    }
}

void build_host_fp8_lut(float lut[256]) {
    for (uint32_t b = 0; b < 256u; ++b) {
        const float sign = (b & 0x80u) ? -1.0f : 1.0f;
        const uint32_t exp = (b >> 3) & 0x0Fu;
        const uint32_t mant = b & 0x07u;
        if (exp == 15u && mant == 7u) {
            lut[b] = 0.0f;
        } else if (exp == 0u) {
            lut[b] = sign * (static_cast<float>(mant) / 8.0f) * (1.0f / 64.0f);
        } else {
            const float p = static_cast<float>(1u << exp) / 128.0f;
            lut[b] = sign * (1.0f + static_cast<float>(mant) / 8.0f) * p;
        }
    }
}

struct PendingPromo {
    uint32_t key;
    uint32_t slot;
};

struct CudaMoeCtx {
    uint8_t* d_pool = nullptr;
    uint8_t* d_pool_q1 = nullptr;
    uint8_t* d_inline_scratch = nullptr;
    uint32_t pool_slots = 0u;
    uint32_t pool_q1_slots = 0u;
    uint32_t clock_hand = 0u;
    uint32_t clock_hand_q1 = 0u;
    uint32_t used_q2_slots = 0u;
    uint32_t used_q1_slots = 0u;
    uint32_t batch_stamp = 0u;
    size_t stride = 0u;
    size_t q1_stride = 0u;
    std::vector<uint32_t> slot_keys;
    std::vector<uint8_t> slot_freq;
    std::vector<uint32_t> slot_stamp;
    std::unordered_map<uint32_t, uint32_t> key_to_slot;
    std::unordered_map<uint32_t, uint8_t> seen_hits;

    float *d_x = nullptr, *d_x_rot = nullptr, *d_mid = nullptr, *d_mid_rot = nullptr, *d_partial = nullptr, *d_out = nullptr;
    strix::StrixExpertGroup* d_groups = nullptr;
    const uint8_t** d_ptrs = nullptr;

    cudaStream_t compute_stream = nullptr;
    cudaStream_t copy_stream = nullptr;
    cudaEvent_t copy_done_ev = nullptr;
    uint8_t* h_stage = nullptr;
    uint8_t* h_inline_stage = nullptr;
    float* h_out_pinned = nullptr;
    float* h_x_pinned = nullptr;
    strix::StrixExpertGroup* h_groups_pinned = nullptr;
    const uint8_t** h_ptrs_pinned = nullptr;
    std::vector<PendingPromo> pending_promos;
    uint32_t n_hits_in_flight = 0u;

    // Resident dense arena + buffers
    uint8_t* d_dense_arena = nullptr;
    size_t dense_cap = 0u;
    size_t dense_used = 0u;
    std::unordered_map<const void*, uint8_t*> dense_cache;
    float* d_dense_x = nullptr;
    float* d_dense_y = nullptr;
    float* d_dense_mid = nullptr;
    float* d_dense_qnorm = nullptr;
    float* d_dense_kv = nullptr;
    float* h_dense_x = nullptr;
    float* h_dense_y = nullptr;
    float* h_dense_qnorm = nullptr;
    float* h_dense_kv = nullptr;
    float* d_shared_g = nullptr;
    float* d_shared_u = nullptr;
    float* d_shared_mid = nullptr;
    float* d_shared_out = nullptr;
    int8_t* d_q8_x = nullptr;
    float* d_q8_xsc = nullptr;
    uint64_t total_moe_groups = 0ull;
    uint64_t total_moe_hits = 0ull;
};

struct CudaQkvDesc {
    const void* wq_a_w; size_t wq_a_w_bytes; int wq_a_dtype; const void* wq_a_s; size_t wq_a_s_bytes; uint32_t wq_a_sc_cols;
    const void* q_norm; size_t q_norm_bytes; int q_norm_dtype;
    const void* wq_b_w; size_t wq_b_w_bytes; int wq_b_dtype; const void* wq_b_s; size_t wq_b_s_bytes; uint32_t wq_b_sc_cols;
    const void* wkv_w;  size_t wkv_w_bytes;  int wkv_dtype;  const void* wkv_s;  size_t wkv_s_bytes;  uint32_t wkv_sc_cols;
    uint32_t dim;
    uint32_t q_lora_rank;
    uint32_t q_out_dim;
    uint32_t kv_dim;
};

struct CudaOProjDesc {
    const void* wo_a_w; size_t wo_a_w_bytes; int wo_a_dtype; const void* wo_a_s; size_t wo_a_s_bytes; uint32_t wo_a_sc_cols;
    const void* wo_b_w; size_t wo_b_w_bytes; int wo_b_dtype; const void* wo_b_s; size_t wo_b_s_bytes; uint32_t wo_b_sc_cols;
    uint32_t o_groups;
    uint32_t group_in_dim;
    uint32_t o_lora_rank;
    uint32_t dim;
};

struct CudaSharedDesc {
    const void* w1_w; size_t w1_w_bytes; int w1_dtype; const void* w1_s; size_t w1_s_bytes; uint32_t w1_sc_cols;
    const void* w3_w; size_t w3_w_bytes; int w3_dtype; const void* w3_s; size_t w3_s_bytes; uint32_t w3_sc_cols;
    const void* w2_w; size_t w2_w_bytes; int w2_dtype; const void* w2_s; size_t w2_s_bytes; uint32_t w2_sc_cols;
    uint32_t inter_dim;
};

void launch_dense_matvec_dev(CudaMoeCtx* c,
                             const uint8_t* d_w,
                             int dtype_code,
                             const uint8_t* d_s,
                             uint32_t sc_cols,
                             const float* d_x,
                             float* d_y,
                             uint32_t rows,
                             uint32_t cols,
                             uint32_t w_row_offset,
                             uint32_t B) {
    cudaStream_t stream = c->compute_stream;
    const uint32_t grid_x = (rows + 3u) / 4u;
    if (dtype_code == 2) {
        const uint32_t nb = cols / 64u;
        const float* d_wsc = reinterpret_cast<const float*>(d_s);
        quantize_x_q8_64_kernel<<<dim3(nb, B), 64u, 0, stream>>>(d_x, c->d_q8_x, c->d_q8_xsc, cols, nb);
        for (uint32_t b0 = 0u; b0 < B; b0 += 9u) {
            const uint32_t b_cnt = std::min<uint32_t>(9u, B - b0);
            switch (b_cnt) {
                case 1u: q4_64_dp4a_matvec_kernel<1u><<<grid_x, 128u, 0, stream>>>(d_w, d_wsc, c->d_q8_x, c->d_q8_xsc, d_y, rows, cols, nb, w_row_offset, b0, B); break;
                case 2u: q4_64_dp4a_matvec_kernel<2u><<<grid_x, 128u, 0, stream>>>(d_w, d_wsc, c->d_q8_x, c->d_q8_xsc, d_y, rows, cols, nb, w_row_offset, b0, B); break;
                case 3u: q4_64_dp4a_matvec_kernel<3u><<<grid_x, 128u, 0, stream>>>(d_w, d_wsc, c->d_q8_x, c->d_q8_xsc, d_y, rows, cols, nb, w_row_offset, b0, B); break;
                case 4u: q4_64_dp4a_matvec_kernel<4u><<<grid_x, 128u, 0, stream>>>(d_w, d_wsc, c->d_q8_x, c->d_q8_xsc, d_y, rows, cols, nb, w_row_offset, b0, B); break;
                case 5u: q4_64_dp4a_matvec_kernel<5u><<<grid_x, 128u, 0, stream>>>(d_w, d_wsc, c->d_q8_x, c->d_q8_xsc, d_y, rows, cols, nb, w_row_offset, b0, B); break;
                case 9u: q4_64_dp4a_matvec_kernel<9u><<<grid_x, 128u, 0, stream>>>(d_w, d_wsc, c->d_q8_x, c->d_q8_xsc, d_y, rows, cols, nb, w_row_offset, b0, B); break;
                default: q4_64_dp4a_matvec_var_kernel<<<grid_x, 128u, 0, stream>>>(d_w, d_wsc, c->d_q8_x, c->d_q8_xsc, d_y, rows, cols, nb, w_row_offset, b0, b_cnt, B); break;
            }
        }
        return;
    }
    const bool vec4 = (dtype_code == 0 && (cols % 128u) == 0u);
    for (uint32_t b0 = 0u; b0 < B; b0 += 9u) {
        const uint32_t b_cnt = std::min<uint32_t>(9u, B - b0);
        if (dtype_code == 0) {
            if (vec4) {
                switch (b_cnt) {
                    case 1u: fp8_ue8m0_matvec_vec4_kernel<1u><<<grid_x, 128u, 0, stream>>>(d_w, d_s, sc_cols, d_x, d_y, rows, cols, w_row_offset, b0, B); break;
                    case 2u: fp8_ue8m0_matvec_vec4_kernel<2u><<<grid_x, 128u, 0, stream>>>(d_w, d_s, sc_cols, d_x, d_y, rows, cols, w_row_offset, b0, B); break;
                    case 3u: fp8_ue8m0_matvec_vec4_kernel<3u><<<grid_x, 128u, 0, stream>>>(d_w, d_s, sc_cols, d_x, d_y, rows, cols, w_row_offset, b0, B); break;
                    case 4u: fp8_ue8m0_matvec_vec4_kernel<4u><<<grid_x, 128u, 0, stream>>>(d_w, d_s, sc_cols, d_x, d_y, rows, cols, w_row_offset, b0, B); break;
                    case 5u: fp8_ue8m0_matvec_vec4_kernel<5u><<<grid_x, 128u, 0, stream>>>(d_w, d_s, sc_cols, d_x, d_y, rows, cols, w_row_offset, b0, B); break;
                    case 9u: fp8_ue8m0_matvec_vec4_kernel<9u><<<grid_x, 128u, 0, stream>>>(d_w, d_s, sc_cols, d_x, d_y, rows, cols, w_row_offset, b0, B); break;
                    default: fp8_ue8m0_matvec_vec4_var_kernel<<<grid_x, 128u, 0, stream>>>(d_w, d_s, sc_cols, d_x, d_y, rows, cols, w_row_offset, b0, b_cnt, B); break;
                }
            } else {
                fp8_ue8m0_matvec_chunk_kernel<<<grid_x, 128u, 0, stream>>>(
                    d_w, d_s, sc_cols, d_x, d_y, rows, cols, w_row_offset, b0, b_cnt, B);
            }
        } else {
            bf16_matvec_chunk_kernel<<<grid_x, 128u, 0, stream>>>(
                reinterpret_cast<const uint16_t*>(d_w), d_x, d_y, rows, cols, w_row_offset, b0, b_cnt, B);
        }
    }
}

void launch_grouped_dense_dev(CudaMoeCtx* c,
                              const uint8_t* d_w,
                              int dtype_code,
                              const uint8_t* d_s,
                              uint32_t sc_cols,
                              const float* d_x,
                              float* d_y,
                              uint32_t group_out_rows,
                              uint32_t group_in_dim,
                              uint32_t o_groups,
                              uint32_t B) {
    cudaStream_t stream = c->compute_stream;
    const dim3 grid((group_out_rows + 3u) / 4u, o_groups);
    if (dtype_code == 2) {
        const uint32_t total_in = o_groups * group_in_dim;
        const uint32_t nb_total = total_in / 64u;
        const float* d_wsc = reinterpret_cast<const float*>(d_s);
        quantize_x_q8_64_kernel<<<dim3(nb_total, B), 64u, 0, stream>>>(d_x, c->d_q8_x, c->d_q8_xsc, total_in, nb_total);
        for (uint32_t b0 = 0u; b0 < B; b0 += 9u) {
            const uint32_t b_cnt = std::min<uint32_t>(9u, B - b0);
            switch (b_cnt) {
                case 1u: q4_64_grouped_dp4a_matvec_kernel<1u><<<grid, 128u, 0, stream>>>(d_w, d_wsc, c->d_q8_x, c->d_q8_xsc, d_y, group_out_rows, group_in_dim, o_groups, b0, B); break;
                case 2u: q4_64_grouped_dp4a_matvec_kernel<2u><<<grid, 128u, 0, stream>>>(d_w, d_wsc, c->d_q8_x, c->d_q8_xsc, d_y, group_out_rows, group_in_dim, o_groups, b0, B); break;
                case 3u: q4_64_grouped_dp4a_matvec_kernel<3u><<<grid, 128u, 0, stream>>>(d_w, d_wsc, c->d_q8_x, c->d_q8_xsc, d_y, group_out_rows, group_in_dim, o_groups, b0, B); break;
                case 4u: q4_64_grouped_dp4a_matvec_kernel<4u><<<grid, 128u, 0, stream>>>(d_w, d_wsc, c->d_q8_x, c->d_q8_xsc, d_y, group_out_rows, group_in_dim, o_groups, b0, B); break;
                case 5u: q4_64_grouped_dp4a_matvec_kernel<5u><<<grid, 128u, 0, stream>>>(d_w, d_wsc, c->d_q8_x, c->d_q8_xsc, d_y, group_out_rows, group_in_dim, o_groups, b0, B); break;
                case 9u: q4_64_grouped_dp4a_matvec_kernel<9u><<<grid, 128u, 0, stream>>>(d_w, d_wsc, c->d_q8_x, c->d_q8_xsc, d_y, group_out_rows, group_in_dim, o_groups, b0, B); break;
                default: q4_64_grouped_dp4a_matvec_var_kernel<<<grid, 128u, 0, stream>>>(d_w, d_wsc, c->d_q8_x, c->d_q8_xsc, d_y, group_out_rows, group_in_dim, o_groups, b0, b_cnt, B); break;
            }
        }
        return;
    }
    for (uint32_t b0 = 0u; b0 < B; b0 += 9u) {
        const uint32_t b_cnt = std::min<uint32_t>(9u, B - b0);
        switch (b_cnt) {
            case 1u: fp8_ue8m0_grouped_matvec_vec4_kernel<1u><<<grid, 128u, 0, stream>>>(d_w, d_s, sc_cols, d_x, d_y, group_out_rows, group_in_dim, o_groups, b0, B); break;
            case 2u: fp8_ue8m0_grouped_matvec_vec4_kernel<2u><<<grid, 128u, 0, stream>>>(d_w, d_s, sc_cols, d_x, d_y, group_out_rows, group_in_dim, o_groups, b0, B); break;
            case 3u: fp8_ue8m0_grouped_matvec_vec4_kernel<3u><<<grid, 128u, 0, stream>>>(d_w, d_s, sc_cols, d_x, d_y, group_out_rows, group_in_dim, o_groups, b0, B); break;
            case 4u: fp8_ue8m0_grouped_matvec_vec4_kernel<4u><<<grid, 128u, 0, stream>>>(d_w, d_s, sc_cols, d_x, d_y, group_out_rows, group_in_dim, o_groups, b0, B); break;
            case 5u: fp8_ue8m0_grouped_matvec_vec4_kernel<5u><<<grid, 128u, 0, stream>>>(d_w, d_s, sc_cols, d_x, d_y, group_out_rows, group_in_dim, o_groups, b0, B); break;
            case 9u: fp8_ue8m0_grouped_matvec_vec4_kernel<9u><<<grid, 128u, 0, stream>>>(d_w, d_s, sc_cols, d_x, d_y, group_out_rows, group_in_dim, o_groups, b0, B); break;
            default: fp8_ue8m0_grouped_matvec_vec4_var_kernel<<<grid, 128u, 0, stream>>>(d_w, d_s, sc_cols, d_x, d_y, group_out_rows, group_in_dim, o_groups, b0, b_cnt, B); break;
        }
    }
}

void launch_q8_matvec_dev(cudaStream_t stream,
                          const int8_t* d_wq8,
                          const float* d_wsc,
                          const float* d_x,
                          int8_t* d_q8_x,
                          float* d_q8_xsc,
                          float* d_y,
                          uint32_t rows,
                          uint32_t cols,
                          uint32_t B) {
    const uint32_t nb = cols / 64u;
    quantize_x_q8_64_kernel<<<dim3(nb, B), 64u, 0, stream>>>(d_x, d_q8_x, d_q8_xsc, cols, nb);
    const uint32_t grid_x = (rows + 3u) / 4u;
    for (uint32_t b0 = 0u; b0 < B; b0 += 9u) {
        const uint32_t b_cnt = std::min<uint32_t>(9u, B - b0);
        switch (b_cnt) {
            case 1u: q8_64_dp4a_matvec_kernel<1u><<<grid_x, 128u, 0, stream>>>(d_wq8, d_wsc, d_q8_x, d_q8_xsc, d_y, rows, cols, nb, b0, B); break;
            case 2u: q8_64_dp4a_matvec_kernel<2u><<<grid_x, 128u, 0, stream>>>(d_wq8, d_wsc, d_q8_x, d_q8_xsc, d_y, rows, cols, nb, b0, B); break;
            case 3u: q8_64_dp4a_matvec_kernel<3u><<<grid_x, 128u, 0, stream>>>(d_wq8, d_wsc, d_q8_x, d_q8_xsc, d_y, rows, cols, nb, b0, B); break;
            case 4u: q8_64_dp4a_matvec_kernel<4u><<<grid_x, 128u, 0, stream>>>(d_wq8, d_wsc, d_q8_x, d_q8_xsc, d_y, rows, cols, nb, b0, B); break;
            case 5u: q8_64_dp4a_matvec_kernel<5u><<<grid_x, 128u, 0, stream>>>(d_wq8, d_wsc, d_q8_x, d_q8_xsc, d_y, rows, cols, nb, b0, B); break;
            case 9u: q8_64_dp4a_matvec_kernel<9u><<<grid_x, 128u, 0, stream>>>(d_wq8, d_wsc, d_q8_x, d_q8_xsc, d_y, rows, cols, nb, b0, B); break;
            default: q8_64_dp4a_matvec_var_kernel<<<grid_x, 128u, 0, stream>>>(d_wq8, d_wsc, d_q8_x, d_q8_xsc, d_y, rows, cols, nb, b0, b_cnt, B); break;
        }
    }
}

constexpr uint32_t kCudaKeyHtq1Bit = 0x80000000u;

inline bool is_dspark_expert_key(uint32_t key) noexcept {
    return (((key & ~kCudaKeyHtq1Bit) >> 16) >= 100u);
}

uint8_t* slot_dev_ptr(const CudaMoeCtx* c, uint32_t slot) {
    return (slot < c->pool_slots)
        ? (c->d_pool + static_cast<size_t>(slot) * c->stride)
        : (c->d_pool_q1 + static_cast<size_t>(slot - c->pool_slots) * c->q1_stride);
}

void poll_background_promos(CudaMoeCtx* c) {
    if (c->pending_promos.empty()) return;
    if (cudaEventQuery(c->copy_done_ev) != cudaSuccess) return;
    for (const auto& pp : c->pending_promos) {
        if (c->slot_keys[pp.slot] != 0xFFFFFFFFu) {
            c->key_to_slot.erase(c->slot_keys[pp.slot]);
        } else {
            if (pp.slot < c->pool_slots) ++c->used_q2_slots;
            else ++c->used_q1_slots;
        }
        c->slot_keys[pp.slot] = pp.key;
        c->slot_freq[pp.slot] = 1u;
        c->key_to_slot[pp.key] = pp.slot;
        c->seen_hits[pp.key] = 0u;
    }
    c->pending_promos.clear();
}

bool is_slot_pending(const CudaMoeCtx* c, uint32_t slot) {
    for (const auto& pp : c->pending_promos) {
        if (pp.slot == slot) return true;
    }
    return false;
}

bool is_key_pending(const CudaMoeCtx* c, uint32_t key) {
    for (const auto& pp : c->pending_promos) {
        if (pp.key == key) return true;
    }
    return false;
}

uint32_t pick_clock_victim_range(CudaMoeCtx* c, uint32_t& hand, uint32_t lo, uint32_t count) {
    if (count == 0u) return 0xFFFFFFFFu;
    for (uint32_t steps = 0; steps < count * 17u; ++steps) {
        const uint32_t rel = (hand >= lo && hand < lo + count) ? (hand - lo) : 0u;
        const uint32_t idx = lo + rel;
        hand = lo + ((rel + 1u) % count);
        if (c->slot_stamp[idx] == c->batch_stamp || is_slot_pending(c, idx)) continue;
        if (c->slot_freq[idx] == 255u) continue;
        if (c->slot_freq[idx] == 0u) return idx;
        --c->slot_freq[idx];
    }
    return 0xFFFFFFFFu;
}

uint32_t pick_clock_victim(CudaMoeCtx* c) {
    return pick_clock_victim_range(c, c->clock_hand, 0u, c->pool_slots);
}

void queue_async_promos(CudaMoeCtx* c,
                        uint32_t ng,
                        const std::vector<uint8_t>& is_hit,
                        const void* const* host_exp_ptrs,
                        const uint32_t* host_exp_keys) {
    const bool copy_idle = c->pending_promos.empty();
    uint32_t pending_q2 = 0u, pending_q1 = 0u;
    for (uint32_t g = 0; g < ng; ++g) {
        if (is_hit[g] || host_exp_ptrs[g] == nullptr) continue;
        const uint32_t key = host_exp_keys[g];
        if (key == 0xFFFFFFFFu || is_key_pending(c, key)) continue;
        const bool is_q1 = (key & kCudaKeyHtq1Bit) != 0u;
        if (is_q1 && c->pool_q1_slots == 0u) continue;
        uint8_t& seen = c->seen_hits[key];
        if (seen < 255u) ++seen;
        const bool reg_free = is_q1
            ? (c->used_q1_slots + pending_q1 < c->pool_q1_slots)
            : (c->used_q2_slots + pending_q2 < c->pool_slots);
        const uint32_t cap = reg_free ? kMaxAsyncPromo : 1u;
        if (copy_idle && c->pending_promos.size() < cap && (reg_free || seen >= (is_q1 ? 3u : 4u))) {
            const uint32_t victim = is_q1
                ? pick_clock_victim_range(c, c->clock_hand_q1, c->pool_slots, c->pool_q1_slots)
                : pick_clock_victim_range(c, c->clock_hand, 0u, c->pool_slots);
            if (victim != 0xFFFFFFFFu) {
                if (c->slot_keys[victim] != 0xFFFFFFFFu) {
                    c->key_to_slot.erase(c->slot_keys[victim]);
                    c->slot_keys[victim] = 0xFFFFFFFFu;
                    if (is_q1) { if (c->used_q1_slots > 0u) --c->used_q1_slots; }
                    else { if (c->used_q2_slots > 0u) --c->used_q2_slots; }
                }
                c->slot_freq[victim] = 0u;
                const size_t p_idx = c->pending_promos.size();
                uint8_t* stage = c->h_stage + p_idx * c->stride;
                const size_t copy_bytes = is_q1 ? c->q1_stride : c->stride;
                std::memcpy(stage, host_exp_ptrs[g], copy_bytes);
                if (cudaMemcpyAsync(slot_dev_ptr(c, victim),
                                    stage, copy_bytes, cudaMemcpyHostToDevice, c->copy_stream) == cudaSuccess) {
                    c->slot_stamp[victim] = c->batch_stamp;
                    c->pending_promos.push_back({key, victim});
                    if (is_q1) ++pending_q1;
                    else ++pending_q2;
                }
            }
        }
    }
    if (copy_idle && !c->pending_promos.empty()) {
        cudaEventRecord(c->copy_done_ev, c->copy_stream);
        (void)cudaStreamQuery(c->copy_stream);
    }
}

uint32_t try_inline_promote_misses(CudaMoeCtx* c,
                                   uint32_t ng,
                                   const strix::StrixExpertGroup* all_groups,
                                   const void* const* host_exp_ptrs,
                                   const uint32_t* host_exp_keys,
                                   std::vector<uint8_t>& is_hit,
                                   uint32_t& n_hits) {
    if (!c || !c->h_inline_stage) return 0u;

    uint32_t best_q1_g = 0xFFFFFFFFu;
    uint32_t best_q1_cnt = 0u;
    uint8_t best_q1_seen = 0u;
    for (uint32_t g = 0u; g < ng; ++g) {
        if (is_hit[g] || host_exp_ptrs[g] == nullptr) continue;
        const uint32_t key = host_exp_keys[g];
        if (key == 0xFFFFFFFFu) continue;
        auto it = c->key_to_slot.find(key);
        if (it != c->key_to_slot.end()) {
            const uint32_t slot = it->second;
            const bool is_q1 = (key & kCudaKeyHtq1Bit) != 0u;
            is_hit[g] = 1u;
            c->slot_stamp[slot] = c->batch_stamp;
            if (c->slot_freq[slot] < 15u) ++c->slot_freq[slot];
            c->h_groups_pinned[n_hits] = all_groups[g];
            c->h_groups_pinned[n_hits]._pad0 = is_q1 ? 1u : 0u;
            c->h_ptrs_pinned[n_hits] = slot_dev_ptr(c, slot);
            ++n_hits;
            continue;
        }
        if ((key & kCudaKeyHtq1Bit) != 0u) {
            const uint32_t cnt = all_groups[g].count;
            const auto it_s = c->seen_hits.find(key);
            const uint8_t sh = (it_s != c->seen_hits.end()) ? it_s->second : 0u;
            if (best_q1_g == 0xFFFFFFFFu || cnt > best_q1_cnt || (cnt == best_q1_cnt && sh > best_q1_seen)) {
                best_q1_g = g;
                best_q1_cnt = cnt;
                best_q1_seen = sh;
            }
        }
    }
    if (best_q1_g == 0xFFFFFFFFu) return 0u;

    const uint32_t g = best_q1_g;
    const uint32_t key = host_exp_keys[g];
    const bool is_q1 = true;
    const size_t copy_bytes = c->q1_stride;

    uint8_t& seen = c->seen_hits[key];
    if (seen < 255u) ++seen;
    const bool reg_free = (c->used_q1_slots < c->pool_q1_slots);
    const bool eligible_for_pool =
        !is_key_pending(c, key) && (c->pool_q1_slots > 0u) && (reg_free || seen >= 8u);

    uint32_t victim = 0xFFFFFFFFu;
    if (eligible_for_pool) {
        victim = pick_clock_victim_range(c, c->clock_hand_q1, c->pool_slots, c->pool_q1_slots);
    }

    uint8_t* dev_ptr = nullptr;
    uint8_t* stage = c->h_inline_stage;
    if (victim != 0xFFFFFFFFu) {
        std::memcpy(stage, host_exp_ptrs[g], copy_bytes);
        dev_ptr = slot_dev_ptr(c, victim);
        if (cudaMemcpyAsync(dev_ptr, stage, copy_bytes, cudaMemcpyHostToDevice, c->compute_stream) != cudaSuccess) {
            return 0u;
        }
        (void)cudaStreamQuery(c->compute_stream);
        if (c->slot_keys[victim] != 0xFFFFFFFFu) {
            c->key_to_slot.erase(c->slot_keys[victim]);
            if (c->used_q1_slots > 0u) --c->used_q1_slots;
        }
        ++c->used_q1_slots;
        c->slot_keys[victim] = key;
        c->slot_freq[victim] = is_dspark_expert_key(key) ? 255u : 1u;
        c->slot_stamp[victim] = c->batch_stamp;
        c->key_to_slot[key] = victim;
        c->seen_hits[key] = 0u;
    } else if (c->d_inline_scratch != nullptr) {
        std::memcpy(stage, host_exp_ptrs[g], copy_bytes);
        dev_ptr = c->d_inline_scratch;
        if (cudaMemcpyAsync(dev_ptr, stage, copy_bytes, cudaMemcpyHostToDevice, c->compute_stream) != cudaSuccess) {
            return 0u;
        }
        (void)cudaStreamQuery(c->compute_stream);
    } else {
        return 0u;
    }

    is_hit[g] = 1u;
    c->h_groups_pinned[n_hits] = all_groups[g];
    c->h_groups_pinned[n_hits]._pad0 = is_q1 ? 1u : 0u;
    c->h_ptrs_pinned[n_hits] = dev_ptr;
    ++n_hits;
    return 1u;
}

__global__ void argmax_rows_kernel(const float* __restrict__ logits,
                                  uint32_t rows,
                                  uint32_t* __restrict__ out_ids,
                                  float* __restrict__ out_vals) {
    const uint32_t b = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const float* row = logits + static_cast<size_t>(b) * rows;

    float best_v = -INFINITY;
    uint32_t best_i = 0xFFFFFFFFu;
    for (uint32_t v = tid; v < rows; v += 256u) {
        const float val = row[v];
        if (best_i == 0xFFFFFFFFu || val > best_v || (val == best_v && v < best_i)) {
            best_v = val;
            best_i = v;
        }
    }
    __shared__ float s_val[256];
    __shared__ uint32_t s_idx[256];
    s_val[tid] = best_v;
    s_idx[tid] = best_i;
    __syncthreads();
    for (uint32_t s = 128u; s > 0u; s >>= 1u) {
        if (tid < s) {
            const float ov = s_val[tid + s];
            const uint32_t oi = s_idx[tid + s];
            if (oi != 0xFFFFFFFFu &&
                (s_idx[tid] == 0xFFFFFFFFu || ov > s_val[tid] || (ov == s_val[tid] && oi < s_idx[tid]))) {
                s_val[tid] = ov;
                s_idx[tid] = oi;
            }
        }
        __syncthreads();
    }
    if (tid == 0u) {
        out_ids[b] = (s_idx[0] == 0xFFFFFFFFu) ? 0u : s_idx[0];
        if (out_vals != nullptr) out_vals[b] = s_val[0];
    }
}

__global__ void add_argmax_prob_cutoff_kernel(const float* __restrict__ draft_row,
                                              const float* __restrict__ markov_row,
                                              uint32_t rows,
                                              float cutoff_delta,
                                              uint32_t* __restrict__ out_id,
                                              float* __restrict__ out_prob) {
    const uint32_t tid = threadIdx.x;
    float best_v = -INFINITY;
    uint32_t best_i = 0xFFFFFFFFu;
    for (uint32_t v = tid; v < rows; v += 256u) {
        const float val = draft_row[v] + markov_row[v];
        if (best_i == 0xFFFFFFFFu || val > best_v || (val == best_v && v < best_i)) {
            best_v = val;
            best_i = v;
        }
    }
    __shared__ float s_val[256];
    __shared__ uint32_t s_idx[256];
    __shared__ float s_max;
    __shared__ uint32_t s_best_idx;
    s_val[tid] = best_v;
    s_idx[tid] = best_i;
    __syncthreads();
    for (uint32_t s = 128u; s > 0u; s >>= 1u) {
        if (tid < s) {
            const float ov = s_val[tid + s];
            const uint32_t oi = s_idx[tid + s];
            if (oi != 0xFFFFFFFFu &&
                (s_idx[tid] == 0xFFFFFFFFu || ov > s_val[tid] || (ov == s_val[tid] && oi < s_idx[tid]))) {
                s_val[tid] = ov;
                s_idx[tid] = oi;
            }
        }
        __syncthreads();
    }
    if (tid == 0u) {
        s_max = s_val[0];
        s_best_idx = (s_idx[0] == 0xFFFFFFFFu) ? 0u : s_idx[0];
    }
    __syncthreads();

    const uint32_t best_id = s_best_idx;
    if (best_id <= 2u) {
        if (tid == 0u) {
            *out_id = best_id;
            *out_prob = 0.0f;
        }
        return;
    }

    const float max_l = s_max;
    const float threshold = max_l - cutoff_delta;
    double local_sum = 0.0;
    for (uint32_t v = tid; v < rows; v += 256u) {
        const float z = draft_row[v] + markov_row[v];
        if (z >= threshold) {
            local_sum += exp(static_cast<double>(z - max_l));
        }
    }
    __shared__ double s_sum[256];
    s_sum[tid] = local_sum;
    __syncthreads();
    for (uint32_t s = 128u; s > 0u; s >>= 1u) {
        if (tid < s) {
            s_sum[tid] += s_sum[tid + s];
        }
        __syncthreads();
    }
    if (tid == 0u) {
        *out_id = best_id;
        *out_prob = (s_sum[0] > 0.0) ? static_cast<float>(1.0 / s_sum[0]) : 0.0f;
    }
}

uint8_t* cache_dense_blob(CudaMoeCtx* c, const void* host_ptr, size_t nbytes) {
    if (!host_ptr || nbytes == 0u || !c->d_dense_arena) return nullptr;
    auto it = c->dense_cache.find(host_ptr);
    if (it != c->dense_cache.end()) return it->second;
    const size_t aligned_off = (c->dense_used + 255ULL) & ~255ULL;
    if (aligned_off + nbytes > c->dense_cap) return nullptr;
    uint8_t* dev_ptr = c->d_dense_arena + aligned_off;
    if (cudaMemcpy(dev_ptr, host_ptr, nbytes, cudaMemcpyHostToDevice) != cudaSuccess) {
        return nullptr;
    }
    c->dense_used = aligned_off + nbytes;
    c->dense_cache[host_ptr] = dev_ptr;
    return dev_ptr;
}

} // namespace

extern "C" {

STRIX_CUDA_EXPORT void* strix_ds41_cuda_create_ex(int device_ord, uint32_t max_vram_mb, uint32_t dense_budget_mb) {
    if (cudaSetDevice(device_ord) != cudaSuccess) return nullptr;
    float lut[256];
    build_host_fp8_lut(lut);
    if (cudaMemcpyToSymbol(c_fp8_lut, lut, sizeof(lut)) != cudaSuccess) return nullptr;

    auto* c = new CudaMoeCtx();
    c->stride = strix::htq2_soa_expert_stride_bytes(5120u, 2304u);
    c->q1_stride = strix::htq1_soa_expert_stride_bytes(5120u, 2304u);
    const size_t max_bytes = static_cast<size_t>(max_vram_mb) * 1024ULL * 1024ULL;
    const size_t work_bytes = 184ULL * 1024ULL * 1024ULL;
    size_t dense_budget = 0ULL;
    if (dense_budget_mb > 0u) {
        const size_t min_pool_reserve = work_bytes + 32ULL * c->stride;
        const size_t max_dense = (max_bytes > min_pool_reserve) ? (max_bytes - min_pool_reserve) : 0ULL;
        dense_budget = std::min<size_t>(static_cast<size_t>(dense_budget_mb) * 1024ULL * 1024ULL, max_dense);
    } else {
        dense_budget = (max_vram_mb >= 6144u)
                           ? (2560ULL * 1024ULL * 1024ULL)
                           : ((max_vram_mb >= 2048u) ? (256ULL * 1024ULL * 1024ULL) : 0ULL);
    }
    const size_t pool_budget = (max_bytes > dense_budget + work_bytes + c->stride)
                                   ? (max_bytes - dense_budget - work_bytes)
                                   : (32u * c->stride);
    const size_t full_q2 = pool_budget / c->stride;
    if (full_q2 >= 96u) {
        c->pool_slots = std::max<uint32_t>(32u, static_cast<uint32_t>((pool_budget * 90ULL / 100ULL) / c->stride));
        const size_t rem = (pool_budget > static_cast<size_t>(c->pool_slots) * c->stride)
                               ? (pool_budget - static_cast<size_t>(c->pool_slots) * c->stride)
                               : 0ULL;
        c->pool_q1_slots = static_cast<uint32_t>(rem / c->q1_stride);
    } else {
        c->pool_slots = std::max<uint32_t>(32u, static_cast<uint32_t>(full_q2));
        c->pool_q1_slots = 0u;
    }
    const uint32_t total_slots = c->pool_slots + c->pool_q1_slots;
    c->clock_hand_q1 = c->pool_slots;
    c->batch_stamp = 1u;
    c->slot_keys.assign(total_slots, 0xFFFFFFFFu);
    c->slot_freq.assign(total_slots, 0u);
    c->slot_stamp.assign(total_slots, 0u);
    c->dense_cap = dense_budget;

    bool ok = (cudaMalloc(&c->d_pool, static_cast<size_t>(c->pool_slots) * c->stride) == cudaSuccess &&
               (c->pool_q1_slots == 0u || cudaMalloc(&c->d_pool_q1, static_cast<size_t>(c->pool_q1_slots) * c->q1_stride) == cudaSuccess) &&
               cudaMalloc(&c->d_inline_scratch, static_cast<size_t>(kMaxInlineSlots) * c->stride) == cudaSuccess &&
               cudaMalloc(&c->d_x, static_cast<size_t>(kMaxCudaB) * 5120ULL * sizeof(float)) == cudaSuccess &&
               cudaMalloc(&c->d_x_rot, static_cast<size_t>(kMaxCudaB) * 5120ULL * sizeof(float)) == cudaSuccess &&
               cudaMalloc(&c->d_mid, static_cast<size_t>(kMaxCudaPairs) * 2304ULL * sizeof(float)) == cudaSuccess &&
               cudaMalloc(&c->d_mid_rot, static_cast<size_t>(kMaxCudaPairs) * 2304ULL * sizeof(float)) == cudaSuccess &&
               cudaMalloc(&c->d_partial, static_cast<size_t>(kMaxCudaPairs) * 5120ULL * sizeof(float)) == cudaSuccess &&
               cudaMalloc(&c->d_out, static_cast<size_t>(kMaxCudaB) * 5120ULL * sizeof(float)) == cudaSuccess &&
               cudaMalloc(&c->d_groups, static_cast<size_t>(kMaxCudaPairs) * sizeof(strix::StrixExpertGroup)) == cudaSuccess &&
               cudaMalloc(&c->d_ptrs, static_cast<size_t>(kMaxCudaPairs) * sizeof(uint8_t*)) == cudaSuccess &&
               cudaStreamCreateWithFlags(&c->compute_stream, cudaStreamNonBlocking) == cudaSuccess &&
               cudaStreamCreateWithFlags(&c->copy_stream, cudaStreamNonBlocking) == cudaSuccess &&
               cudaEventCreateWithFlags(&c->copy_done_ev, cudaEventDisableTiming) == cudaSuccess &&
               cudaHostAlloc(&c->h_stage, static_cast<size_t>(kMaxAsyncPromo) * c->stride, cudaHostAllocDefault) == cudaSuccess &&
               cudaHostAlloc(&c->h_inline_stage, static_cast<size_t>(kMaxInlineSlots) * c->stride, cudaHostAllocDefault) == cudaSuccess &&
               cudaHostAlloc(&c->h_out_pinned, static_cast<size_t>(kMaxCudaB) * 5120ULL * sizeof(float), cudaHostAllocDefault) == cudaSuccess &&
               cudaHostAlloc(&c->h_x_pinned, static_cast<size_t>(kMaxCudaB) * 5120ULL * sizeof(float), cudaHostAllocDefault) == cudaSuccess &&
               cudaHostAlloc(&c->h_groups_pinned, static_cast<size_t>(kMaxCudaPairs) * sizeof(strix::StrixExpertGroup), cudaHostAllocDefault) == cudaSuccess &&
               cudaHostAlloc(&c->h_ptrs_pinned, static_cast<size_t>(kMaxCudaPairs) * sizeof(const uint8_t*), cudaHostAllocDefault) == cudaSuccess &&
               cudaMemset(c->d_mid, 0, static_cast<size_t>(kMaxCudaPairs) * 2304ULL * sizeof(float)) == cudaSuccess &&
               cudaMemset(c->d_partial, 0, static_cast<size_t>(kMaxCudaPairs) * 5120ULL * sizeof(float)) == cudaSuccess);

    if (ok && dense_budget > 0ULL) {
        ok = (cudaMalloc(&c->d_dense_arena, dense_budget) == cudaSuccess &&
              cudaMalloc(&c->d_dense_x, kMaxDenseIOFloats * sizeof(float)) == cudaSuccess &&
              cudaMalloc(&c->d_dense_y, kMaxDenseIOFloats * sizeof(float)) == cudaSuccess &&
              cudaMalloc(&c->d_dense_mid, kMaxDenseMidFloats * sizeof(float)) == cudaSuccess &&
              cudaMalloc(&c->d_dense_qnorm, kMaxDenseQNormFloats * sizeof(float)) == cudaSuccess &&
              cudaMalloc(&c->d_dense_kv, kMaxDenseKvFloats * sizeof(float)) == cudaSuccess &&
              cudaMalloc(&c->d_shared_g, kMaxSharedInterFloats * sizeof(float)) == cudaSuccess &&
              cudaMalloc(&c->d_shared_u, kMaxSharedInterFloats * sizeof(float)) == cudaSuccess &&
              cudaMalloc(&c->d_shared_mid, kMaxSharedInterFloats * sizeof(float)) == cudaSuccess &&
              cudaMalloc(&c->d_shared_out, kMaxSharedOutFloats * sizeof(float)) == cudaSuccess &&
              cudaMalloc(&c->d_q8_x, kMaxQ8XBytes) == cudaSuccess &&
              cudaMalloc(&c->d_q8_xsc, kMaxQ8XScFloats * sizeof(float)) == cudaSuccess &&
              cudaHostAlloc(&c->h_dense_x, kMaxDenseIOFloats * sizeof(float), cudaHostAllocDefault) == cudaSuccess &&
              cudaHostAlloc(&c->h_dense_y, kMaxDenseIOFloats * sizeof(float), cudaHostAllocDefault) == cudaSuccess &&
              cudaHostAlloc(&c->h_dense_qnorm, kMaxDenseQNormFloats * sizeof(float), cudaHostAllocDefault) == cudaSuccess &&
              cudaHostAlloc(&c->h_dense_kv, kMaxDenseKvFloats * sizeof(float), cudaHostAllocDefault) == cudaSuccess);
    }

    if (!ok) {
        if (c->h_dense_kv) cudaFreeHost(c->h_dense_kv);
        if (c->h_dense_qnorm) cudaFreeHost(c->h_dense_qnorm);
        if (c->h_dense_y) cudaFreeHost(c->h_dense_y);
        if (c->h_dense_x) cudaFreeHost(c->h_dense_x);
        if (c->d_q8_xsc) cudaFree(c->d_q8_xsc);
        if (c->d_q8_x) cudaFree(c->d_q8_x);
        if (c->d_shared_out) cudaFree(c->d_shared_out);
        if (c->d_shared_mid) cudaFree(c->d_shared_mid);
        if (c->d_shared_u) cudaFree(c->d_shared_u);
        if (c->d_shared_g) cudaFree(c->d_shared_g);
        if (c->d_dense_kv) cudaFree(c->d_dense_kv);
        if (c->d_dense_qnorm) cudaFree(c->d_dense_qnorm);
        if (c->d_dense_mid) cudaFree(c->d_dense_mid);
        if (c->d_dense_y) cudaFree(c->d_dense_y);
        if (c->d_dense_x) cudaFree(c->d_dense_x);
        if (c->d_dense_arena) cudaFree(c->d_dense_arena);
        if (c->h_ptrs_pinned) cudaFreeHost(c->h_ptrs_pinned);
        if (c->h_groups_pinned) cudaFreeHost(c->h_groups_pinned);
        if (c->h_x_pinned) cudaFreeHost(c->h_x_pinned);
        if (c->h_out_pinned) cudaFreeHost(c->h_out_pinned);
        if (c->h_inline_stage) cudaFreeHost(c->h_inline_stage);
        if (c->h_stage) cudaFreeHost(c->h_stage);
        if (c->copy_done_ev) cudaEventDestroy(c->copy_done_ev);
        if (c->copy_stream) cudaStreamDestroy(c->copy_stream);
        if (c->compute_stream) cudaStreamDestroy(c->compute_stream);
        if (c->d_ptrs) cudaFree(c->d_ptrs);
        if (c->d_groups) cudaFree(c->d_groups);
        if (c->d_out) cudaFree(c->d_out);
        if (c->d_partial) cudaFree(c->d_partial);
        if (c->d_mid_rot) cudaFree(c->d_mid_rot);
        if (c->d_mid) cudaFree(c->d_mid);
        if (c->d_x_rot) cudaFree(c->d_x_rot);
        if (c->d_x) cudaFree(c->d_x);
        if (c->d_inline_scratch) cudaFree(c->d_inline_scratch);
        if (c->d_pool_q1) cudaFree(c->d_pool_q1);
        if (c->d_pool) cudaFree(c->d_pool);
        delete c;
        return nullptr;
    }
    cudaEventRecord(c->copy_done_ev, c->copy_stream);
    return c;
}

STRIX_CUDA_EXPORT void* strix_ds41_cuda_create(int device_ord, uint32_t max_vram_mb) {
    return strix_ds41_cuda_create_ex(device_ord, max_vram_mb, 0u);
}

STRIX_CUDA_EXPORT uint32_t strix_ds41_cuda_pool_slots(void* ctx) {
    auto* c = static_cast<CudaMoeCtx*>(ctx);
    return c ? c->pool_slots : 0u;
}

STRIX_CUDA_EXPORT uint32_t strix_ds41_cuda_q1_pool_slots(void* ctx) {
    auto* c = static_cast<CudaMoeCtx*>(ctx);
    return c ? c->pool_q1_slots : 0u;
}

STRIX_CUDA_EXPORT int strix_ds41_cuda_prewarm_expert(void* ctx, uint32_t key, const void* host_ptr) {
    auto* c = static_cast<CudaMoeCtx*>(ctx);
    if (!c || !host_ptr || key == 0xFFFFFFFFu) return 1;
    poll_background_promos(c);
    if (c->key_to_slot.find(key) != c->key_to_slot.end()) return 0;
    const bool is_q1 = (key & kCudaKeyHtq1Bit) != 0u;
    const uint32_t lo = is_q1 ? c->pool_slots : 0u;
    const uint32_t count = is_q1 ? c->pool_q1_slots : c->pool_slots;
    if (count == 0u) return 2;
    uint32_t& hand = is_q1 ? c->clock_hand_q1 : c->clock_hand;
    uint32_t slot = 0xFFFFFFFFu;
    for (uint32_t i = 0u; i < count; ++i) {
        const uint32_t rel = (hand >= lo && hand < lo + count) ? ((hand - lo + i) % count) : (i % count);
        const uint32_t idx = lo + rel;
        if (c->slot_keys[idx] == 0xFFFFFFFFu && !is_slot_pending(c, idx)) {
            slot = idx;
            hand = lo + ((rel + 1u) % count);
            break;
        }
    }
    if (slot == 0xFFFFFFFFu) return 2;
    const size_t copy_bytes = is_q1 ? c->q1_stride : c->stride;
    if (cudaMemcpy(slot_dev_ptr(c, slot), host_ptr, copy_bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
        return 3;
    }
    c->slot_keys[slot] = key;
    c->slot_freq[slot] = is_dspark_expert_key(key) ? 255u : 1u;
    c->slot_stamp[slot] = c->batch_stamp;
    c->key_to_slot[key] = slot;
    if (is_q1) ++c->used_q1_slots;
    else ++c->used_q2_slots;
    return 0;
}

STRIX_CUDA_EXPORT void strix_ds41_cuda_get_stats(void* ctx,
                                                 uint64_t* out_hits,
                                                 uint64_t* out_total,
                                                 size_t* out_dense_used,
                                                 size_t* out_dense_cap) {
    auto* c = static_cast<CudaMoeCtx*>(ctx);
    if (!c) return;
    if (out_hits) *out_hits = c->total_moe_hits;
    if (out_total) *out_total = c->total_moe_groups;
    if (out_dense_used) *out_dense_used = c->dense_used;
    if (out_dense_cap) *out_dense_cap = c->dense_cap;
}

STRIX_CUDA_EXPORT void strix_ds41_cuda_destroy(void* ctx) {
    auto* c = static_cast<CudaMoeCtx*>(ctx);
    if (!c) return;
    if (c->compute_stream) cudaStreamSynchronize(c->compute_stream);
    if (c->copy_stream) cudaStreamSynchronize(c->copy_stream);
    if (c->h_dense_kv) cudaFreeHost(c->h_dense_kv);
    if (c->h_dense_qnorm) cudaFreeHost(c->h_dense_qnorm);
    if (c->h_dense_y) cudaFreeHost(c->h_dense_y);
    if (c->h_dense_x) cudaFreeHost(c->h_dense_x);
    if (c->d_q8_xsc) cudaFree(c->d_q8_xsc);
    if (c->d_q8_x) cudaFree(c->d_q8_x);
    if (c->d_shared_out) cudaFree(c->d_shared_out);
    if (c->d_shared_mid) cudaFree(c->d_shared_mid);
    if (c->d_shared_u) cudaFree(c->d_shared_u);
    if (c->d_shared_g) cudaFree(c->d_shared_g);
    if (c->d_dense_kv) cudaFree(c->d_dense_kv);
    if (c->d_dense_qnorm) cudaFree(c->d_dense_qnorm);
    if (c->d_dense_mid) cudaFree(c->d_dense_mid);
    if (c->d_dense_y) cudaFree(c->d_dense_y);
    if (c->d_dense_x) cudaFree(c->d_dense_x);
    if (c->d_dense_arena) cudaFree(c->d_dense_arena);
    if (c->h_ptrs_pinned) cudaFreeHost(c->h_ptrs_pinned);
    if (c->h_groups_pinned) cudaFreeHost(c->h_groups_pinned);
    if (c->h_x_pinned) cudaFreeHost(c->h_x_pinned);
    if (c->h_out_pinned) cudaFreeHost(c->h_out_pinned);
    if (c->h_inline_stage) cudaFreeHost(c->h_inline_stage);
    if (c->h_stage) cudaFreeHost(c->h_stage);
    if (c->copy_done_ev) cudaEventDestroy(c->copy_done_ev);
    if (c->copy_stream) cudaStreamDestroy(c->copy_stream);
    if (c->compute_stream) cudaStreamDestroy(c->compute_stream);
    cudaFree(c->d_ptrs);
    cudaFree(c->d_groups);
    cudaFree(c->d_out);
    cudaFree(c->d_partial);
    cudaFree(c->d_mid_rot);
    cudaFree(c->d_mid);
    cudaFree(c->d_x_rot);
    cudaFree(c->d_x);
    if (c->d_inline_scratch) cudaFree(c->d_inline_scratch);
    if (c->d_pool_q1) cudaFree(c->d_pool_q1);
    cudaFree(c->d_pool);
    delete c;
}

STRIX_CUDA_EXPORT int strix_ds41_cuda_begin_moe_split(void* ctx,
                                                     uint32_t dim,
                                                     uint32_t inter_dim,
                                                     uint32_t B,
                                                     uint32_t topk,
                                                     float swiglu_limit,
                                                     const void* all_groups_raw,
                                                     uint32_t ng,
                                                     const void* const* host_exp_ptrs,
                                                     const uint32_t* host_exp_keys,
                                                     const float* x_in,
                                                     uint32_t* out_miss_indices,
                                                     uint32_t* out_n_misses) {
    auto* c = static_cast<CudaMoeCtx*>(ctx);
    if (!c || dim != 5120u || inter_dim != 2304u || B == 0u || B > kMaxCudaB ||
        B * topk > kMaxCudaPairs || ng > kMaxCudaPairs || !out_miss_indices || !out_n_misses) {
        return 1;
    }

    poll_background_promos(c);
    ++c->batch_stamp;
    if (c->batch_stamp == 0u) {
        std::fill(c->slot_stamp.begin(), c->slot_stamp.end(), 0u);
        c->batch_stamp = 1u;
    }

    const auto* all_groups = static_cast<const strix::StrixExpertGroup*>(all_groups_raw);
    std::vector<uint8_t> is_hit(ng, 0u);
    uint32_t n_hits = 0u;

    for (uint32_t g = 0; g < ng; ++g) {
        const uint32_t key = host_exp_keys[g];
        if (key == 0xFFFFFFFFu || host_exp_ptrs[g] == nullptr) continue;
        auto it = c->key_to_slot.find(key);
        if (it != c->key_to_slot.end()) {
            const uint32_t slot = it->second;
            is_hit[g] = 1u;
            c->slot_stamp[slot] = c->batch_stamp;
            if (c->slot_freq[slot] < 15u) ++c->slot_freq[slot];
            c->h_groups_pinned[n_hits] = all_groups[g];
            c->h_groups_pinned[n_hits]._pad0 = ((key & kCudaKeyHtq1Bit) != 0u) ? 1u : 0u;
            c->h_ptrs_pinned[n_hits] = slot_dev_ptr(c, slot);
            ++n_hits;
        }
    }

    const uint32_t inline_cnt = try_inline_promote_misses(
        c, ng, all_groups, host_exp_ptrs, host_exp_keys, is_hit, n_hits);
    (void)inline_cnt;

    uint32_t n_miss = 0u;
    for (uint32_t g = 0; g < ng; ++g) {
        if (!is_hit[g]) out_miss_indices[n_miss++] = g;
    }

    *out_n_misses = n_miss;
    c->total_moe_groups += ng;
    c->total_moe_hits += n_hits;
    c->n_hits_in_flight = n_hits;
    if (n_hits > 0u) {
        if (n_miss > 0u) {
            if (cudaMemsetAsync(c->d_partial, 0, static_cast<size_t>(B) * topk * dim * sizeof(float), c->compute_stream) != cudaSuccess) {
                return 2;
            }
        }
        std::memcpy(c->h_x_pinned, x_in, static_cast<size_t>(B) * dim * sizeof(float));
        if (cudaMemcpyAsync(c->d_x, c->h_x_pinned, static_cast<size_t>(B) * dim * sizeof(float), cudaMemcpyHostToDevice, c->compute_stream) != cudaSuccess ||
            cudaMemcpyAsync(c->d_groups, c->h_groups_pinned, static_cast<size_t>(n_hits) * sizeof(strix::StrixExpertGroup), cudaMemcpyHostToDevice, c->compute_stream) != cudaSuccess ||
            cudaMemcpyAsync(c->d_ptrs, c->h_ptrs_pinned, static_cast<size_t>(n_hits) * sizeof(uint8_t*), cudaMemcpyHostToDevice, c->compute_stream) != cudaSuccess) {
            return 3;
        }

        wht64_kernel<<<(B * dim) / 64u, 64u, 0, c->compute_stream>>>(c->d_x, c->d_x_rot);
        htq2_moe_swiglu_kernel<<<dim3((inter_dim + 3u) / 4u, n_hits), 128u, 0, c->compute_stream>>>(
            c->d_ptrs, c->d_groups, c->d_x_rot, c->d_mid, dim, inter_dim, swiglu_limit);
        wht64_kernel<<<(B * topk * inter_dim) / 64u, 64u, 0, c->compute_stream>>>(c->d_mid, c->d_mid_rot);
        htq2_moe_down_kernel<<<dim3((dim + 3u) / 4u, n_hits), 128u, 0, c->compute_stream>>>(
            c->d_ptrs, c->d_groups, c->d_mid_rot, c->d_partial, dim, inter_dim);
        moe_combine_kernel<<<dim3((dim + 255u) / 256u, B), 256u, 0, c->compute_stream>>>(
            c->d_partial, c->d_out, dim, B, topk);
        if (cudaMemcpyAsync(c->h_out_pinned, c->d_out, static_cast<size_t>(B) * dim * sizeof(float),
                            cudaMemcpyDeviceToHost, c->compute_stream) != cudaSuccess) {
            return 4;
        }
        (void)cudaStreamQuery(c->compute_stream);
    }

    if (n_miss > 0u) {
        queue_async_promos(c, ng, is_hit, host_exp_ptrs, host_exp_keys);
    }
    return 0;
}

STRIX_CUDA_EXPORT int strix_ds41_cuda_begin_moe_split_shared(void* ctx,
                                                             uint32_t dim,
                                                             uint32_t inter_dim,
                                                             uint32_t B,
                                                             uint32_t topk,
                                                             float swiglu_limit,
                                                             const void* all_groups_raw,
                                                             uint32_t ng,
                                                             const void* const* host_exp_ptrs,
                                                             const uint32_t* host_exp_keys,
                                                             const float* x_in,
                                                             const CudaSharedDesc* shared_desc,
                                                             uint32_t* out_miss_indices,
                                                             uint32_t* out_n_misses,
                                                             int* out_shared_done) {
    auto* c = static_cast<CudaMoeCtx*>(ctx);
    if (!c || dim != 5120u || inter_dim != 2304u || B == 0u || B > kMaxCudaB ||
        B * topk > kMaxCudaPairs || ng > kMaxCudaPairs || !out_miss_indices || !out_n_misses || !out_shared_done) {
        return 1;
    }

    *out_shared_done = 0;
    poll_background_promos(c);
    ++c->batch_stamp;
    if (c->batch_stamp == 0u) {
        std::fill(c->slot_stamp.begin(), c->slot_stamp.end(), 0u);
        c->batch_stamp = 1u;
    }

    const uint8_t* d_w1 = nullptr; const uint8_t* d_w1s = nullptr;
    const uint8_t* d_w3 = nullptr; const uint8_t* d_w3s = nullptr;
    const uint8_t* d_w2 = nullptr; const uint8_t* d_w2s = nullptr;
    bool run_shared = false;
    if (shared_desc != nullptr && c->d_dense_arena != nullptr && shared_desc->inter_dim == inter_dim &&
        static_cast<size_t>(B) * inter_dim <= kMaxSharedInterFloats &&
        static_cast<size_t>(B) * dim <= kMaxSharedOutFloats &&
        (shared_desc->w1_dtype >= 0 && shared_desc->w1_dtype <= 2) &&
        (shared_desc->w3_dtype >= 0 && shared_desc->w3_dtype <= 2) &&
        (shared_desc->w2_dtype >= 0 && shared_desc->w2_dtype <= 2)) {
        d_w1 = cache_dense_blob(c, shared_desc->w1_w, shared_desc->w1_w_bytes);
        d_w3 = cache_dense_blob(c, shared_desc->w3_w, shared_desc->w3_w_bytes);
        d_w2 = cache_dense_blob(c, shared_desc->w2_w, shared_desc->w2_w_bytes);
        d_w1s = (shared_desc->w1_dtype == 0 || shared_desc->w1_dtype == 2) ? cache_dense_blob(c, shared_desc->w1_s, shared_desc->w1_s_bytes) : nullptr;
        d_w3s = (shared_desc->w3_dtype == 0 || shared_desc->w3_dtype == 2) ? cache_dense_blob(c, shared_desc->w3_s, shared_desc->w3_s_bytes) : nullptr;
        d_w2s = (shared_desc->w2_dtype == 0 || shared_desc->w2_dtype == 2) ? cache_dense_blob(c, shared_desc->w2_s, shared_desc->w2_s_bytes) : nullptr;
        const bool s1_ok = (shared_desc->w1_dtype == 1) || (d_w1s != nullptr);
        const bool s3_ok = (shared_desc->w3_dtype == 1) || (d_w3s != nullptr);
        const bool s2_ok = (shared_desc->w2_dtype == 1) || (d_w2s != nullptr);
        if (d_w1 && d_w3 && d_w2 && s1_ok && s3_ok && s2_ok) {
            run_shared = true;
            *out_shared_done = 1;
        }
    }

    const auto* all_groups = static_cast<const strix::StrixExpertGroup*>(all_groups_raw);
    std::vector<uint8_t> is_hit(ng, 0u);
    uint32_t n_hits = 0u;
    for (uint32_t g = 0; g < ng; ++g) {
        const uint32_t key = host_exp_keys[g];
        if (key == 0xFFFFFFFFu || host_exp_ptrs[g] == nullptr) {
            continue;
        }
        auto it = c->key_to_slot.find(key);
        if (it != c->key_to_slot.end()) {
            const uint32_t slot = it->second;
            is_hit[g] = 1u;
            c->slot_stamp[slot] = c->batch_stamp;
            if (c->slot_freq[slot] < 15u) ++c->slot_freq[slot];
            c->h_groups_pinned[n_hits] = all_groups[g];
            c->h_groups_pinned[n_hits]._pad0 = ((key & kCudaKeyHtq1Bit) != 0u) ? 1u : 0u;
            c->h_ptrs_pinned[n_hits] = slot_dev_ptr(c, slot);
            ++n_hits;
        }
    }

    const uint32_t inline_cnt = try_inline_promote_misses(
        c, ng, all_groups, host_exp_ptrs, host_exp_keys, is_hit, n_hits);
    (void)inline_cnt;

    uint32_t n_miss = 0u;
    for (uint32_t g = 0; g < ng; ++g) {
        if (!is_hit[g]) out_miss_indices[n_miss++] = g;
    }

    *out_n_misses = n_miss;
    c->total_moe_groups += ng;
    c->total_moe_hits += n_hits;
    const bool need_gpu_work = (n_hits > 0u || run_shared);
    c->n_hits_in_flight = need_gpu_work ? 1u : 0u;

    if (need_gpu_work) {
        std::memcpy(c->h_x_pinned, x_in, static_cast<size_t>(B) * dim * sizeof(float));
        if (cudaMemcpyAsync(c->d_x, c->h_x_pinned, static_cast<size_t>(B) * dim * sizeof(float),
                            cudaMemcpyHostToDevice, c->compute_stream) != cudaSuccess) {
            c->n_hits_in_flight = 0u;
            return 3;
        }
        if (n_hits > 0u) {
            if (n_miss > 0u &&
                cudaMemsetAsync(c->d_partial, 0, static_cast<size_t>(B) * topk * dim * sizeof(float), c->compute_stream) != cudaSuccess) {
                c->n_hits_in_flight = 0u;
                return 2;
            }
            if (cudaMemcpyAsync(c->d_groups, c->h_groups_pinned, static_cast<size_t>(n_hits) * sizeof(strix::StrixExpertGroup), cudaMemcpyHostToDevice, c->compute_stream) != cudaSuccess ||
                cudaMemcpyAsync(c->d_ptrs, c->h_ptrs_pinned, static_cast<size_t>(n_hits) * sizeof(uint8_t*), cudaMemcpyHostToDevice, c->compute_stream) != cudaSuccess) {
                c->n_hits_in_flight = 0u;
                return 3;
            }
            wht64_kernel<<<(B * dim) / 64u, 64u, 0, c->compute_stream>>>(c->d_x, c->d_x_rot);
            htq2_moe_swiglu_kernel<<<dim3((inter_dim + 3u) / 4u, n_hits), 128u, 0, c->compute_stream>>>(
                c->d_ptrs, c->d_groups, c->d_x_rot, c->d_mid, dim, inter_dim, swiglu_limit);
            wht64_kernel<<<(B * topk * inter_dim) / 64u, 64u, 0, c->compute_stream>>>(c->d_mid, c->d_mid_rot);
            htq2_moe_down_kernel<<<dim3((dim + 3u) / 4u, n_hits), 128u, 0, c->compute_stream>>>(
                c->d_ptrs, c->d_groups, c->d_mid_rot, c->d_partial, dim, inter_dim);
            moe_combine_kernel<<<dim3((dim + 255u) / 256u, B), 256u, 0, c->compute_stream>>>(
                c->d_partial, c->d_out, dim, B, topk);
        } else if (run_shared) {
            if (cudaMemsetAsync(c->d_out, 0, static_cast<size_t>(B) * dim * sizeof(float), c->compute_stream) != cudaSuccess) {
                c->n_hits_in_flight = 0u;
                return 2;
            }
        }

        if (run_shared) {
            launch_dense_matvec_dev(c, d_w1, shared_desc->w1_dtype, d_w1s, shared_desc->w1_sc_cols,
                                  c->d_x, c->d_shared_g, inter_dim, dim, 0u, B);
            launch_dense_matvec_dev(c, d_w3, shared_desc->w3_dtype, d_w3s, shared_desc->w3_sc_cols,
                                  c->d_x, c->d_shared_u, inter_dim, dim, 0u, B);
            const size_t n_inter = static_cast<size_t>(B) * inter_dim;
            swiglu_vec_kernel<<<static_cast<uint32_t>((n_inter + 255u) / 256u), 256u, 0, c->compute_stream>>>(
                c->d_shared_g, c->d_shared_u, c->d_shared_mid, n_inter, swiglu_limit);
            launch_dense_matvec_dev(c, d_w2, shared_desc->w2_dtype, d_w2s, shared_desc->w2_sc_cols,
                                  c->d_shared_mid, c->d_shared_out, dim, inter_dim, 0u, B);
            const size_t n_out = static_cast<size_t>(B) * dim;
            add_vec_kernel<<<static_cast<uint32_t>((n_out + 255u) / 256u), 256u, 0, c->compute_stream>>>(
                c->d_out, c->d_shared_out, n_out);
        }

        if (cudaMemcpyAsync(c->h_out_pinned, c->d_out, static_cast<size_t>(B) * dim * sizeof(float),
                            cudaMemcpyDeviceToHost, c->compute_stream) != cudaSuccess) {
            c->n_hits_in_flight = 0u;
            return 4;
        }
        (void)cudaStreamQuery(c->compute_stream);
    }

    if (n_miss > 0u) {
        queue_async_promos(c, ng, is_hit, host_exp_ptrs, host_exp_keys);
    }
    return 0;
}

STRIX_CUDA_EXPORT int strix_ds41_cuda_finish_moe(void* ctx,
                                                 uint32_t B,
                                                 uint32_t dim,
                                                 int accumulate,
                                                 float* y_out) {
    auto* c = static_cast<CudaMoeCtx*>(ctx);
    if (!c || !y_out) return 1;
    if (c->n_hits_in_flight == 0u) return 0;
    c->n_hits_in_flight = 0u;
    if (cudaStreamSynchronize(c->compute_stream) != cudaSuccess) return 2;
    const size_t n = static_cast<size_t>(B) * dim;
    if (accumulate) {
        float* __restrict__ dst = y_out;
        const float* __restrict__ src = c->h_out_pinned;
        for (size_t i = 0; i < n; ++i) dst[i] += src[i];
    } else {
        std::memcpy(y_out, c->h_out_pinned, n * sizeof(float));
    }
    return 0;
}

STRIX_CUDA_EXPORT int strix_ds41_cuda_run_moe(void* ctx,
                                             uint32_t /*layer_id*/,
                                             uint32_t dim,
                                             uint32_t inter_dim,
                                             uint32_t B,
                                             uint32_t topk,
                                             float swiglu_limit,
                                             const void* groups,
                                             uint32_t ng,
                                             const void* const* host_exp_ptrs,
                                             const uint32_t* host_exp_keys,
                                             const float* x_in,
                                             float* y_out) {
    auto* c = static_cast<CudaMoeCtx*>(ctx);
    if (!c || dim != 5120u || inter_dim != 2304u || B == 0u || B > kMaxCudaB || B * topk > kMaxCudaPairs || ng > kMaxCudaPairs) return 1;

    poll_background_promos(c);
    ++c->batch_stamp;
    if (c->batch_stamp == 0u) {
        std::fill(c->slot_stamp.begin(), c->slot_stamp.end(), 0u);
        c->batch_stamp = 1u;
    }

    std::memcpy(c->h_x_pinned, x_in, static_cast<size_t>(B) * dim * sizeof(float));
    std::memcpy(c->h_groups_pinned, groups, static_cast<size_t>(ng) * sizeof(strix::StrixExpertGroup));
    c->total_moe_groups += ng;
    for (uint32_t g = 0; g < ng; ++g) {
        auto it = c->key_to_slot.find(host_exp_keys[g]);
        if (it != c->key_to_slot.end()) {
            ++c->total_moe_hits;
            const uint32_t slot = it->second;
            c->slot_stamp[slot] = c->batch_stamp;
            if (c->slot_freq[slot] < 15u) ++c->slot_freq[slot];
            c->h_ptrs_pinned[g] = c->d_pool + static_cast<size_t>(slot) * c->stride;
        } else {
            const uint32_t slot = pick_clock_victim(c);
            if (slot == 0xFFFFFFFFu) return 2;
            if (c->slot_keys[slot] != 0xFFFFFFFFu) {
                c->key_to_slot.erase(c->slot_keys[slot]);
                c->slot_keys[slot] = 0xFFFFFFFFu;
            }
            if (cudaMemcpyAsync(c->d_pool + static_cast<size_t>(slot) * c->stride,
                                host_exp_ptrs[g], c->stride, cudaMemcpyHostToDevice, c->compute_stream) != cudaSuccess) {
                return 2;
            }
            c->slot_keys[slot] = host_exp_keys[g];
            c->slot_freq[slot] = 1u;
            c->slot_stamp[slot] = c->batch_stamp;
            c->key_to_slot[host_exp_keys[g]] = slot;
            c->h_ptrs_pinned[g] = c->d_pool + static_cast<size_t>(slot) * c->stride;
        }
    }

    if (cudaMemcpyAsync(c->d_x, c->h_x_pinned, static_cast<size_t>(B) * dim * sizeof(float), cudaMemcpyHostToDevice, c->compute_stream) != cudaSuccess ||
        cudaMemcpyAsync(c->d_groups, c->h_groups_pinned, static_cast<size_t>(ng) * sizeof(strix::StrixExpertGroup), cudaMemcpyHostToDevice, c->compute_stream) != cudaSuccess ||
        cudaMemcpyAsync(c->d_ptrs, c->h_ptrs_pinned, static_cast<size_t>(ng) * sizeof(uint8_t*), cudaMemcpyHostToDevice, c->compute_stream) != cudaSuccess) {
        return 3;
    }

    wht64_kernel<<<(B * dim) / 64u, 64u, 0, c->compute_stream>>>(c->d_x, c->d_x_rot);
    htq2_moe_swiglu_kernel<<<dim3((inter_dim + 3u) / 4u, ng), 128u, 0, c->compute_stream>>>(
        c->d_ptrs, c->d_groups, c->d_x_rot, c->d_mid, dim, inter_dim, swiglu_limit);
    wht64_kernel<<<(B * topk * inter_dim) / 64u, 64u, 0, c->compute_stream>>>(c->d_mid, c->d_mid_rot);
    htq2_moe_down_kernel<<<dim3((dim + 3u) / 4u, ng), 128u, 0, c->compute_stream>>>(
        c->d_ptrs, c->d_groups, c->d_mid_rot, c->d_partial, dim, inter_dim);
    moe_combine_kernel<<<dim3((dim + 255u) / 256u, B), 256u, 0, c->compute_stream>>>(
        c->d_partial, c->d_out, dim, B, topk);
    if (cudaMemcpyAsync(c->h_out_pinned, c->d_out, static_cast<size_t>(B) * dim * sizeof(float), cudaMemcpyDeviceToHost, c->compute_stream) != cudaSuccess ||
        cudaStreamSynchronize(c->compute_stream) != cudaSuccess) {
        return 4;
    }
    std::memcpy(y_out, c->h_out_pinned, static_cast<size_t>(B) * dim * sizeof(float));
    return 0;
}

STRIX_CUDA_EXPORT int strix_ds41_cuda_dense_matvec(void* ctx,
                                                  const void* host_w_ptr,
                                                  size_t w_total_bytes,
                                                  int dtype_code,
                                                  const void* host_s_ptr,
                                                  size_t s_total_bytes,
                                                  uint32_t sc_cols,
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
    auto* c = static_cast<CudaMoeCtx*>(ctx);
    if (!c || !c->d_dense_arena || B == 0u || rows == 0u || (cols % 32u) != 0u) return -1;
    if (dtype_code == 2 && (!c->d_q8_x || !c->d_q8_xsc || (cols % 64u) != 0u || static_cast<size_t>(cols) > kMaxQ8XCols)) return -1;
    if (static_cast<size_t>(cols) > kMaxDenseIOFloats || static_cast<size_t>(rows) > kMaxDenseIOFloats) return -1;
    if (dtype_code != 0 && dtype_code != 1 && dtype_code != 2) return -1;

    const uint8_t* d_w = cache_dense_blob(c, host_w_ptr, w_total_bytes);
    if (!d_w) return -1;
    const uint8_t* d_s = nullptr;
    if (dtype_code == 0 || dtype_code == 2) {
        if (!host_s_ptr || sc_cols == 0u) return -1;
        d_s = cache_dense_blob(c, host_s_ptr, s_total_bytes);
        if (!d_s) return -1;
    }

    const uint32_t max_b_io = std::max<uint32_t>(
        1u, static_cast<uint32_t>(std::min<size_t>(kMaxCudaB, kMaxDenseIOFloats / std::max<uint32_t>(rows, cols))));
    const uint32_t ys = (y_stride == 0u) ? rows : y_stride;

    for (uint32_t b_base = 0u; b_base < B; b_base += max_b_io) {
        const uint32_t b_sub = std::min<uint32_t>(max_b_io, B - b_base);
        for (uint32_t b = 0u; b < b_sub; ++b) {
            std::memcpy(c->h_dense_x + static_cast<size_t>(b) * cols,
                        x + static_cast<size_t>(b_base + b) * x_stride + x_col_offset,
                        static_cast<size_t>(cols) * sizeof(float));
        }
        if (cudaMemcpyAsync(c->d_dense_x, c->h_dense_x, static_cast<size_t>(b_sub) * cols * sizeof(float),
                            cudaMemcpyHostToDevice, c->compute_stream) != cudaSuccess) {
            return -2;
        }

        launch_dense_matvec_dev(c, d_w, dtype_code, d_s, sc_cols,
                              c->d_dense_x, c->d_dense_y, rows, cols, w_row_offset, b_sub);

        if (cudaMemcpyAsync(c->h_dense_y, c->d_dense_y, static_cast<size_t>(b_sub) * rows * sizeof(float),
                            cudaMemcpyDeviceToHost, c->compute_stream) != cudaSuccess ||
            cudaStreamSynchronize(c->compute_stream) != cudaSuccess) {
            return -3;
        }

        for (uint32_t b = 0u; b < b_sub; ++b) {
            std::memcpy(y + static_cast<size_t>(b_base + b) * ys + y_col_offset,
                        c->h_dense_y + static_cast<size_t>(b) * rows,
                        static_cast<size_t>(rows) * sizeof(float));
        }
    }
    return 0;
}

STRIX_CUDA_EXPORT int strix_ds41_cuda_q8_matvec(void* ctx,
                                                const int8_t* host_w_q8,
                                                size_t w_q8_bytes,
                                                const float* host_w_sc,
                                                size_t w_sc_bytes,
                                                const float* x,
                                                uint32_t x_stride,
                                                uint32_t x_col_offset,
                                                float* y,
                                                uint32_t y_stride,
                                                uint32_t y_col_offset,
                                                uint32_t rows,
                                                uint32_t cols,
                                                uint32_t B) {
    auto* c = static_cast<CudaMoeCtx*>(ctx);
    if (!c || !c->d_dense_arena || !c->d_q8_x || !c->d_q8_xsc || !host_w_q8 || !host_w_sc ||
        !x || !y || B == 0u || rows == 0u || cols == 0u || (cols % 64u) != 0u ||
        static_cast<size_t>(cols) > kMaxQ8XCols || static_cast<size_t>(rows) > kMaxDenseIOFloats) {
        return -1;
    }
    const size_t need_wq8 = static_cast<size_t>(rows) * cols;
    const size_t need_wsc = static_cast<size_t>(rows) * (cols / 64u) * sizeof(float);
    if (w_q8_bytes < need_wq8 || w_sc_bytes < need_wsc) return -1;

    const int8_t* d_wq8 = reinterpret_cast<const int8_t*>(cache_dense_blob(c, host_w_q8, w_q8_bytes));
    const float* d_wsc = reinterpret_cast<const float*>(cache_dense_blob(c, host_w_sc, w_sc_bytes));
    if (!d_wq8 || !d_wsc) return -1;

    const uint32_t max_b_io = std::max<uint32_t>(
        1u, static_cast<uint32_t>(std::min<size_t>(kMaxCudaB, kMaxDenseIOFloats / std::max<uint32_t>(rows, cols))));
    const uint32_t step_cap = std::min<uint32_t>(9u, max_b_io);
    const uint32_t ys = (y_stride == 0u) ? rows : y_stride;

    for (uint32_t b_base = 0u; b_base < B; b_base += step_cap) {
        const uint32_t b_sub = std::min<uint32_t>(step_cap, B - b_base);
        for (uint32_t b = 0u; b < b_sub; ++b) {
            std::memcpy(c->h_dense_x + static_cast<size_t>(b) * cols,
                        x + static_cast<size_t>(b_base + b) * x_stride + x_col_offset,
                        static_cast<size_t>(cols) * sizeof(float));
        }
        if (cudaMemcpyAsync(c->d_dense_x, c->h_dense_x, static_cast<size_t>(b_sub) * cols * sizeof(float),
                            cudaMemcpyHostToDevice, c->compute_stream) != cudaSuccess) {
            return -2;
        }

        launch_q8_matvec_dev(c->compute_stream, d_wq8, d_wsc, c->d_dense_x,
                             c->d_q8_x, c->d_q8_xsc, c->d_dense_y, rows, cols, b_sub);

        if (cudaMemcpyAsync(c->h_dense_y, c->d_dense_y, static_cast<size_t>(b_sub) * rows * sizeof(float),
                            cudaMemcpyDeviceToHost, c->compute_stream) != cudaSuccess ||
            cudaStreamSynchronize(c->compute_stream) != cudaSuccess) {
            return -3;
        }
        for (uint32_t b = 0u; b < b_sub; ++b) {
            std::memcpy(y + static_cast<size_t>(b_base + b) * ys + y_col_offset,
                        c->h_dense_y + static_cast<size_t>(b) * rows,
                        static_cast<size_t>(rows) * sizeof(float));
        }
    }
    return 0;
}

STRIX_CUDA_EXPORT int strix_ds41_cuda_qkv_proj(void* ctx,
                                               const CudaQkvDesc* desc,
                                               const float* h_norm,
                                               uint32_t B,
                                               float* out_q_all,
                                               float* out_kv_raw,
                                               float* out_q_comp_norm) {
    auto* c = static_cast<CudaMoeCtx*>(ctx);
    if (!c || !c->d_dense_arena || !desc || !h_norm || !out_q_all || !out_kv_raw || B == 0u || B > kMaxCudaB) return -1;
    const uint32_t dim = desc->dim;
    const uint32_t qlr = desc->q_lora_rank;
    const uint32_t qout = desc->q_out_dim;
    const uint32_t kvd = desc->kv_dim;
    if ((dim % 32u) != 0u || (qlr % 32u) != 0u ||
        static_cast<size_t>(B) * dim > kMaxDenseIOFloats ||
        static_cast<size_t>(B) * qout > kMaxDenseIOFloats ||
        static_cast<size_t>(B) * qlr > kMaxDenseMidFloats ||
        static_cast<size_t>(B) * qlr > kMaxDenseQNormFloats ||
        static_cast<size_t>(B) * kvd > kMaxDenseKvFloats ||
        (desc->q_norm_dtype != 1 && desc->q_norm_dtype != 2) ||
        (desc->wq_a_dtype < 0 || desc->wq_a_dtype > 2) ||
        (desc->wq_b_dtype < 0 || desc->wq_b_dtype > 2) ||
        (desc->wkv_dtype < 0 || desc->wkv_dtype > 2)) {
        return -1;
    }

    const uint8_t* d_wqa = cache_dense_blob(c, desc->wq_a_w, desc->wq_a_w_bytes);
    const uint8_t* d_wqas = (desc->wq_a_dtype == 0 || desc->wq_a_dtype == 2) ? cache_dense_blob(c, desc->wq_a_s, desc->wq_a_s_bytes) : nullptr;
    const uint8_t* d_qn = cache_dense_blob(c, desc->q_norm, desc->q_norm_bytes);
    const uint8_t* d_wqb = cache_dense_blob(c, desc->wq_b_w, desc->wq_b_w_bytes);
    const uint8_t* d_wqbs = (desc->wq_b_dtype == 0 || desc->wq_b_dtype == 2) ? cache_dense_blob(c, desc->wq_b_s, desc->wq_b_s_bytes) : nullptr;
    const uint8_t* d_wkv = cache_dense_blob(c, desc->wkv_w, desc->wkv_w_bytes);
    const uint8_t* d_wkvs = (desc->wkv_dtype == 0 || desc->wkv_dtype == 2) ? cache_dense_blob(c, desc->wkv_s, desc->wkv_s_bytes) : nullptr;
    if (!d_wqa || !d_qn || !d_wqb || !d_wkv ||
        ((desc->wq_a_dtype == 0 || desc->wq_a_dtype == 2) && !d_wqas) ||
        ((desc->wq_b_dtype == 0 || desc->wq_b_dtype == 2) && !d_wqbs) ||
        ((desc->wkv_dtype == 0 || desc->wkv_dtype == 2) && !d_wkvs)) {
        return -1;
    }

    std::memcpy(c->h_dense_x, h_norm, static_cast<size_t>(B) * dim * sizeof(float));
    if (cudaMemcpyAsync(c->d_dense_x, c->h_dense_x, static_cast<size_t>(B) * dim * sizeof(float),
                        cudaMemcpyHostToDevice, c->compute_stream) != cudaSuccess) {
        return -2;
    }

    launch_dense_matvec_dev(c, d_wqa, desc->wq_a_dtype, d_wqas, desc->wq_a_sc_cols,
                          c->d_dense_x, c->d_dense_mid, qlr, dim, 0u, B);
    rmsnorm_device_kernel<<<B, 256u, 0, c->compute_stream>>>(
        c->d_dense_mid, d_qn, desc->q_norm_dtype, c->d_dense_qnorm, qlr, 1e-20f);
    launch_dense_matvec_dev(c, d_wqb, desc->wq_b_dtype, d_wqbs, desc->wq_b_sc_cols,
                          c->d_dense_qnorm, c->d_dense_y, qout, qlr, 0u, B);
    launch_dense_matvec_dev(c, d_wkv, desc->wkv_dtype, d_wkvs, desc->wkv_sc_cols,
                          c->d_dense_x, c->d_dense_kv, kvd, dim, 0u, B);

    if (cudaMemcpyAsync(c->h_dense_y, c->d_dense_y, static_cast<size_t>(B) * qout * sizeof(float),
                        cudaMemcpyDeviceToHost, c->compute_stream) != cudaSuccess ||
        cudaMemcpyAsync(c->h_dense_kv, c->d_dense_kv, static_cast<size_t>(B) * kvd * sizeof(float),
                        cudaMemcpyDeviceToHost, c->compute_stream) != cudaSuccess ||
        (out_q_comp_norm != nullptr &&
         cudaMemcpyAsync(c->h_dense_qnorm, c->d_dense_qnorm, static_cast<size_t>(B) * qlr * sizeof(float),
                         cudaMemcpyDeviceToHost, c->compute_stream) != cudaSuccess) ||
        cudaStreamSynchronize(c->compute_stream) != cudaSuccess) {
        return -3;
    }

    std::memcpy(out_q_all, c->h_dense_y, static_cast<size_t>(B) * qout * sizeof(float));
    std::memcpy(out_kv_raw, c->h_dense_kv, static_cast<size_t>(B) * kvd * sizeof(float));
    if (out_q_comp_norm != nullptr) {
        std::memcpy(out_q_comp_norm, c->h_dense_qnorm, static_cast<size_t>(B) * qlr * sizeof(float));
    }
    return 0;
}

STRIX_CUDA_EXPORT int strix_ds41_cuda_o_proj(void* ctx,
                                             const CudaOProjDesc* desc,
                                             const float* attn_ctx,
                                             uint32_t B,
                                             float* out_attn) {
    auto* c = static_cast<CudaMoeCtx*>(ctx);
    if (!c || !c->d_dense_arena || !desc || !attn_ctx || !out_attn || B == 0u || B > kMaxCudaB) return -1;
    const uint32_t in_dim = desc->o_groups * desc->group_in_dim;
    const uint32_t mid_dim = desc->o_groups * desc->o_lora_rank;
    const uint32_t dim = desc->dim;
    if ((desc->wo_a_dtype != 0 && desc->wo_a_dtype != 2) ||
        (desc->wo_a_dtype == 0 && (desc->group_in_dim % 128u) != 0u) ||
        (desc->wo_a_dtype == 2 && ((desc->group_in_dim % 64u) != 0u || static_cast<size_t>(in_dim) > kMaxQ8XCols)) ||
        (desc->o_lora_rank % 32u) != 0u || (mid_dim % 32u) != 0u ||
        (desc->wo_b_dtype < 0 || desc->wo_b_dtype > 2) ||
        static_cast<size_t>(B) * in_dim > kMaxDenseIOFloats ||
        static_cast<size_t>(B) * mid_dim > kMaxDenseMidFloats ||
        static_cast<size_t>(B) * dim > kMaxDenseIOFloats) {
        return -1;
    }

    const uint8_t* d_woa = cache_dense_blob(c, desc->wo_a_w, desc->wo_a_w_bytes);
    const uint8_t* d_woas = cache_dense_blob(c, desc->wo_a_s, desc->wo_a_s_bytes);
    const uint8_t* d_wob = cache_dense_blob(c, desc->wo_b_w, desc->wo_b_w_bytes);
    const uint8_t* d_wobs = (desc->wo_b_dtype == 0 || desc->wo_b_dtype == 2) ? cache_dense_blob(c, desc->wo_b_s, desc->wo_b_s_bytes) : nullptr;
    if (!d_woa || !d_woas || !d_wob || ((desc->wo_b_dtype == 0 || desc->wo_b_dtype == 2) && !d_wobs)) {
        return -1;
    }

    std::memcpy(c->h_dense_x, attn_ctx, static_cast<size_t>(B) * in_dim * sizeof(float));
    if (cudaMemcpyAsync(c->d_dense_x, c->h_dense_x, static_cast<size_t>(B) * in_dim * sizeof(float),
                        cudaMemcpyHostToDevice, c->compute_stream) != cudaSuccess) {
        return -2;
    }

    launch_grouped_dense_dev(c, d_woa, desc->wo_a_dtype, d_woas, desc->wo_a_sc_cols,
                             c->d_dense_x, c->d_dense_mid, desc->o_lora_rank, desc->group_in_dim, desc->o_groups, B);
    launch_dense_matvec_dev(c, d_wob, desc->wo_b_dtype, d_wobs, desc->wo_b_sc_cols,
                          c->d_dense_mid, c->d_dense_y, dim, mid_dim, 0u, B);

    if (cudaMemcpyAsync(c->h_dense_y, c->d_dense_y, static_cast<size_t>(B) * dim * sizeof(float),
                        cudaMemcpyDeviceToHost, c->compute_stream) != cudaSuccess ||
        cudaStreamSynchronize(c->compute_stream) != cudaSuccess) {
        return -3;
    }
    std::memcpy(out_attn, c->h_dense_y, static_cast<size_t>(B) * dim * sizeof(float));
    return 0;
}

STRIX_CUDA_EXPORT int strix_ds41_cuda_q8_argmax_batch(void* ctx,
                                                      const int8_t* host_w_q8,
                                                      size_t w_q8_bytes,
                                                      const float* host_w_sc,
                                                      size_t w_sc_bytes,
                                                      const float* x,
                                                      uint32_t x_stride,
                                                      uint32_t rows,
                                                      uint32_t cols,
                                                      uint32_t B,
                                                      uint32_t* out_ids,
                                                      float* out_vals) {
    auto* c = static_cast<CudaMoeCtx*>(ctx);
    if (!c || !c->d_dense_arena || !c->d_q8_x || !c->d_q8_xsc || !host_w_q8 || !host_w_sc ||
        !x || !out_ids || B == 0u || B > 9u || rows == 0u || cols == 0u || (cols % 64u) != 0u ||
        static_cast<size_t>(cols) > kMaxQ8XCols ||
        static_cast<size_t>(B) * cols > kMaxDenseIOFloats ||
        static_cast<size_t>(B) * rows > kMaxDenseIOFloats ||
        static_cast<size_t>(B) * 2u > kMaxDenseQNormFloats) {
        return -1;
    }
    const size_t need_wq8 = static_cast<size_t>(rows) * cols;
    const size_t need_wsc = static_cast<size_t>(rows) * (cols / 64u) * sizeof(float);
    if (w_q8_bytes < need_wq8 || w_sc_bytes < need_wsc) return -1;

    const int8_t* d_wq8 = reinterpret_cast<const int8_t*>(cache_dense_blob(c, host_w_q8, w_q8_bytes));
    const float* d_wsc = reinterpret_cast<const float*>(cache_dense_blob(c, host_w_sc, w_sc_bytes));
    if (!d_wq8 || !d_wsc) return -1;

    for (uint32_t b = 0u; b < B; ++b) {
        std::memcpy(c->h_dense_x + static_cast<size_t>(b) * cols,
                    x + static_cast<size_t>(b) * x_stride,
                    static_cast<size_t>(cols) * sizeof(float));
    }
    if (cudaMemcpyAsync(c->d_dense_x, c->h_dense_x, static_cast<size_t>(B) * cols * sizeof(float),
                        cudaMemcpyHostToDevice, c->compute_stream) != cudaSuccess) {
        return -2;
    }

    launch_q8_matvec_dev(c->compute_stream, d_wq8, d_wsc, c->d_dense_x,
                         c->d_q8_x, c->d_q8_xsc, c->d_dense_y, rows, cols, B);
    uint32_t* d_ids = reinterpret_cast<uint32_t*>(c->d_dense_qnorm);
    float* d_vals = c->d_dense_qnorm + B;
    argmax_rows_kernel<<<B, 256u, 0, c->compute_stream>>>(c->d_dense_y, rows, d_ids, d_vals);

    if (cudaMemcpyAsync(c->h_dense_qnorm, c->d_dense_qnorm, static_cast<size_t>(B) * 2u * sizeof(float),
                        cudaMemcpyDeviceToHost, c->compute_stream) != cudaSuccess ||
        cudaStreamSynchronize(c->compute_stream) != cudaSuccess) {
        return -3;
    }
    std::memcpy(out_ids, c->h_dense_qnorm, static_cast<size_t>(B) * sizeof(uint32_t));
    if (out_vals != nullptr) {
        std::memcpy(out_vals, c->h_dense_qnorm + B, static_cast<size_t>(B) * sizeof(float));
    }
    return 0;
}

STRIX_CUDA_EXPORT int strix_ds41_cuda_dspark_greedy_init(void* ctx,
                                                           const void* host_w_ptr,
                                                           size_t w_total_bytes,
                                                           int dtype_code,
                                                           const void* host_s_ptr,
                                                           size_t s_total_bytes,
                                                           uint32_t sc_cols,
                                                           const float* x,
                                                           uint32_t x_stride,
                                                           uint32_t rows,
                                                           uint32_t cols,
                                                           uint32_t B) {
    auto* c = static_cast<CudaMoeCtx*>(ctx);
    if (!c || !c->d_dense_arena || !c->d_dense_mid || !x || B == 0u || B > 4u ||
        rows == 0u || (cols % 32u) != 0u ||
        static_cast<size_t>(B) * cols > kMaxDenseIOFloats ||
        static_cast<size_t>(B) * rows > kMaxDenseMidFloats) {
        return -1;
    }
    if (dtype_code == 2 && (!c->d_q8_x || !c->d_q8_xsc || (cols % 64u) != 0u || static_cast<size_t>(cols) > kMaxQ8XCols)) {
        return -1;
    }
    if (dtype_code != 0 && dtype_code != 1 && dtype_code != 2) return -1;

    const uint8_t* d_w = cache_dense_blob(c, host_w_ptr, w_total_bytes);
    if (!d_w) return -1;
    const uint8_t* d_s = nullptr;
    if (dtype_code == 0 || dtype_code == 2) {
        if (!host_s_ptr || sc_cols == 0u) return -1;
        d_s = cache_dense_blob(c, host_s_ptr, s_total_bytes);
        if (!d_s) return -1;
    }

    for (uint32_t b = 0u; b < B; ++b) {
        std::memcpy(c->h_dense_x + static_cast<size_t>(b) * cols,
                    x + static_cast<size_t>(b) * x_stride,
                    static_cast<size_t>(cols) * sizeof(float));
    }
    if (cudaMemcpyAsync(c->d_dense_x, c->h_dense_x, static_cast<size_t>(B) * cols * sizeof(float),
                        cudaMemcpyHostToDevice, c->compute_stream) != cudaSuccess) {
        return -2;
    }
    launch_dense_matvec_dev(c, d_w, dtype_code, d_s, sc_cols,
                          c->d_dense_x, c->d_dense_mid, rows, cols, 0u, B);
    (void)cudaStreamQuery(c->compute_stream);
    return 0;
}

STRIX_CUDA_EXPORT int strix_ds41_cuda_dspark_greedy_step(void* ctx,
                                                           const int8_t* host_w_q8,
                                                           size_t w_q8_bytes,
                                                           const float* host_w_sc,
                                                           size_t w_sc_bytes,
                                                           const float* markov_emb,
                                                           uint32_t rank,
                                                           uint32_t vocab_size,
                                                           uint32_t row_idx,
                                                           float cutoff_delta,
                                                           uint32_t* out_tok,
                                                           float* out_prob) {
    auto* c = static_cast<CudaMoeCtx*>(ctx);
    if (!c || !c->d_dense_arena || !c->d_dense_mid || !c->d_q8_x || !c->d_q8_xsc ||
        !host_w_q8 || !host_w_sc || !markov_emb || !out_tok || !out_prob ||
        rank == 0u || (rank % 64u) != 0u || vocab_size == 0u ||
        static_cast<size_t>(rank) > kMaxQ8XCols ||
        static_cast<size_t>(rank) > kMaxDenseIOFloats ||
        static_cast<size_t>(vocab_size) > kMaxDenseIOFloats ||
        (static_cast<size_t>(row_idx) + 1u) * vocab_size > kMaxDenseMidFloats) {
        return -1;
    }
    const size_t need_wq8 = static_cast<size_t>(vocab_size) * rank;
    const size_t need_wsc = static_cast<size_t>(vocab_size) * (rank / 64u) * sizeof(float);
    if (w_q8_bytes < need_wq8 || w_sc_bytes < need_wsc) return -1;

    const int8_t* d_wq8 = reinterpret_cast<const int8_t*>(cache_dense_blob(c, host_w_q8, w_q8_bytes));
    const float* d_wsc = reinterpret_cast<const float*>(cache_dense_blob(c, host_w_sc, w_sc_bytes));
    if (!d_wq8 || !d_wsc) return -1;

    std::memcpy(c->h_dense_x, markov_emb, static_cast<size_t>(rank) * sizeof(float));
    if (cudaMemcpyAsync(c->d_dense_x, c->h_dense_x, static_cast<size_t>(rank) * sizeof(float),
                        cudaMemcpyHostToDevice, c->compute_stream) != cudaSuccess) {
        return -2;
    }
    launch_q8_matvec_dev(c->compute_stream, d_wq8, d_wsc, c->d_dense_x,
                         c->d_q8_x, c->d_q8_xsc, c->d_dense_y, vocab_size, rank, 1u);
    uint32_t* d_id = reinterpret_cast<uint32_t*>(c->d_dense_qnorm);
    float* d_prob = c->d_dense_qnorm + 1;
    add_argmax_prob_cutoff_kernel<<<1u, 256u, 0, c->compute_stream>>>(
        c->d_dense_mid + static_cast<size_t>(row_idx) * vocab_size,
        c->d_dense_y, vocab_size, cutoff_delta, d_id, d_prob);

    if (cudaMemcpyAsync(c->h_dense_qnorm, c->d_dense_qnorm, 2u * sizeof(float),
                        cudaMemcpyDeviceToHost, c->compute_stream) != cudaSuccess ||
        cudaStreamSynchronize(c->compute_stream) != cudaSuccess) {
        return -3;
    }
    std::memcpy(out_tok, c->h_dense_qnorm, sizeof(uint32_t));
    std::memcpy(out_prob, c->h_dense_qnorm + 1, sizeof(float));
    return 0;
}

} // extern "C"
