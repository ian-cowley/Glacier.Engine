// Apple Silicon Metal Compute Kernel: Native FP16 4-Row/Simdgroup GEMV
// Computes Y[B, N] = X[B, K] * W^T[N, K] directly on zero-copy FP16 weights (e.g. Gemma 4 Assistant MTP).
// 4 rows/simdgroup maximizes X reuse on 512 MiB F16 LM heads with zero register spill.
// Threadgroup memory audit: 0 bytes (<= 32,768 bytes Apple Silicon cap).
// Dispatch: n_wg = (N + 15) / 16, threadgroups = (min(n_wg, 32768), (n_wg + 32767) / 32768, 1),
//           threadsPerThreadgroup = (128, 1, 1) (4 simdgroups x 32 lanes, 4 rows/simdgroup = 16 rows/TG).

#include <metal_stdlib>
#include <metal_simdgroup>
#ifdef STRIX_METAL_HAS_TENSOR
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#endif
using namespace metal;

struct GemvF16Params {
    uint K;
    uint N;
    uint B;      // 1..8
    uint flags;  // bit 0: accumulate (+=)
};

kernel void gemv_f16(
    constant GemvF16Params& pc [[buffer(0)]],
    const device half*      W  [[buffer(1)]],
    const device float*     X  [[buffer(2)]],
    device float*           Y  [[buffer(3)]],
    uint3 tgid                 [[threadgroup_position_in_grid]],
    uint  sg                   [[simdgroup_index_in_threadgroup]],
    uint  lane                 [[thread_index_in_simdgroup]])
{
    uint row0 = (tgid.x + tgid.y * 32768u) * 16u + sg * 4u;
    if (row0 >= pc.N || pc.B == 0u) return;
    bool has1 = (row0 + 1u) < pc.N;
    bool has2 = (row0 + 2u) < pc.N;
    bool has3 = (row0 + 3u) < pc.N;

    uint B  = min(pc.B, 8u);
    uint k4 = pc.K >> 2;
    const device half*  w_row0 = W + ulong(row0) * ulong(pc.K);
    const device half*  w_row1 = has1 ? (W + ulong(row0 + 1u) * ulong(pc.K)) : w_row0;
    const device half*  w_row2 = has2 ? (W + ulong(row0 + 2u) * ulong(pc.K)) : w_row0;
    const device half*  w_row3 = has3 ? (W + ulong(row0 + 3u) * ulong(pc.K)) : w_row0;
    const device half4* W4_0   = (const device half4*)w_row0;
    const device half4* W4_1   = (const device half4*)w_row1;
    const device half4* W4_2   = (const device half4*)w_row2;
    const device half4* W4_3   = (const device half4*)w_row3;
    const device float4* X4    = (const device float4*)X;

    if (B == 1u) {
        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
        for (uint i = lane; i < k4; i += 32u) {
            float4 xv = X4[i];
            acc0 += dot(float4(W4_0[i]), xv);
            if (has1) acc1 += dot(float4(W4_1[i]), xv);
            if (has2) acc2 += dot(float4(W4_2[i]), xv);
            if (has3) acc3 += dot(float4(W4_3[i]), xv);
        }
        uint tail = k4 << 2;
        for (uint k = tail + lane; k < pc.K; k += 32u) {
            float xv = X[k];
            acc0 += float(w_row0[k]) * xv;
            if (has1) acc1 += float(w_row1[k]) * xv;
            if (has2) acc2 += float(w_row2[k]) * xv;
            if (has3) acc3 += float(w_row3[k]) * xv;
        }
        float s0 = simd_sum(acc0);
        float s1 = has1 ? simd_sum(acc1) : 0.0f;
        float s2 = has2 ? simd_sum(acc2) : 0.0f;
        float s3 = has3 ? simd_sum(acc3) : 0.0f;
        if (lane == 0u) {
            if ((pc.flags & 1u) != 0u) {
                Y[row0] += s0;
                if (has1) Y[row0 + 1u] += s1;
                if (has2) Y[row0 + 2u] += s2;
                if (has3) Y[row0 + 3u] += s3;
            } else {
                Y[row0] = s0;
                if (has1) Y[row0 + 1u] = s1;
                if (has2) Y[row0 + 2u] = s2;
                if (has3) Y[row0 + 3u] = s3;
            }
        }
        return;
    }

    for (uint bi = 0u; bi < B; ++bi) {
        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
        uint x4_base = bi * k4;
        for (uint i = lane; i < k4; i += 32u) {
            float4 xv = X4[x4_base + i];
            acc0 += dot(float4(W4_0[i]), xv);
            if (has1) acc1 += dot(float4(W4_1[i]), xv);
            if (has2) acc2 += dot(float4(W4_2[i]), xv);
            if (has3) acc3 += dot(float4(W4_3[i]), xv);
        }
        uint tail = k4 << 2;
        uint x_base = bi * pc.K;
        for (uint k = tail + lane; k < pc.K; k += 32u) {
            float xv = X[x_base + k];
            acc0 += float(w_row0[k]) * xv;
            if (has1) acc1 += float(w_row1[k]) * xv;
            if (has2) acc2 += float(w_row2[k]) * xv;
            if (has3) acc3 += float(w_row3[k]) * xv;
        }
        float s0 = simd_sum(acc0);
        float s1 = has1 ? simd_sum(acc1) : 0.0f;
        float s2 = has2 ? simd_sum(acc2) : 0.0f;
        float s3 = has3 ? simd_sum(acc3) : 0.0f;
        if (lane == 0u) {
            uint y0 = bi * pc.N + row0;
            if ((pc.flags & 1u) != 0u) {
                Y[y0] += s0;
                if (has1) Y[y0 + 1u] += s1;
                if (has2) Y[y0 + 2u] += s2;
                if (has3) Y[y0 + 3u] += s3;
            } else {
                Y[y0] = s0;
                if (has1) Y[y0 + 1u] = s1;
                if (has2) Y[y0 + 2u] = s2;
                if (has3) Y[y0 + 3u] = s3;
            }
        }
    }
}

#ifdef STRIX_METAL_HAS_TENSOR
// Metal 4 Hardware Neural Accelerator FP16 GEMM (BM=64, BN=64, 0 B TG mem!)
// Directly multiplies device float X[B, K] * device half W^T[N, K] -> device float Y[B, N].
// Dispatch: threadgroups = ((N + 63) / 64, (B + 63) / 64, 1), threadsPerThreadgroup = (128, 1, 1).
kernel void gemm_f16_64x64(
    constant GemvF16Params& pc [[buffer(0)]],
    const device half*      W  [[buffer(1)]],
    const device float*     X  [[buffer(2)]],
    device float*           Y  [[buffer(3)]],
    uint3 tgid                 [[threadgroup_position_in_grid]])
{
    uint n0 = tgid.x * 64u;
    uint m0 = tgid.y * 64u;
    if (n0 >= pc.N || m0 >= pc.B || pc.K == 0u) return;

    int tileM = int(min(64u, pc.B - m0));
    int tileN = int(min(64u, pc.N - n0));

    device half*  Wnc = (device half*)W + ulong(n0) * ulong(pc.K);
    device float* Xnc = (device float*)X + ulong(m0) * ulong(pc.K);

    auto tW = tensor(Wnc, dextents<int32_t, 2>(int(pc.K), tileN), array<int, 2>({1, int(pc.K)}));
    auto tX = tensor(Xnc, dextents<int32_t, 2>(int(pc.K), tileM), array<int, 2>({1, int(pc.K)}));

    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(
            64, 64, static_cast<int>(dynamic_extent), false, true, false,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply),
        execution_simdgroups<4>> mm;

    auto cT = mm.get_destination_cooperative_tensor<decltype(tX), decltype(tW), float>();
    mm.run(tX, tW, cT);

    device float* yTile = Y + ulong(m0) * ulong(pc.N) + ulong(n0);
    if ((pc.flags & 1u) != 0u) {
        #pragma unroll
        for (short i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) {
                auto idx = cT.get_multidimensional_index(i);
                if (idx[0] < tileN && idx[1] < tileM) {
                    cT[i] += yTile[ulong(idx[1]) * ulong(pc.N) + ulong(idx[0])];
                }
            }
        }
    }
    auto tY = tensor(yTile, dextents<int32_t, 2>(tileN, tileM), array<int, 2>({1, int(pc.N)}));
    cT.store(tY);
}
#endif
