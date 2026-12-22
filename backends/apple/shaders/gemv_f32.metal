// Apple Silicon Metal Compute Kernel: F32 GEMV (Y[B, N] = X[B, K] * W^T[N, K])
// Threadgroup memory audit: 0 bytes (<= 32,768 bytes Apple Silicon cap).
// Dispatch: threadgroups = ((N + 1) / 2, 1, 1), threadsPerThreadgroup = (64, 1, 1) (2 simdgroups x 32 lanes).

#include <metal_stdlib>
#include <metal_simdgroup>
using namespace metal;

struct GemvF32Params {
    uint K;
    uint N;
    uint B;      // 1..8
    uint flags;  // bit 0: accumulate (+=)
};

kernel void gemv_f32(
    constant GemvF32Params& pc [[buffer(0)]],
    const device float*     W  [[buffer(1)]],
    const device float*     X  [[buffer(2)]],
    device float*           Y  [[buffer(3)]],
    uint3 tgid                 [[threadgroup_position_in_grid]],
    uint  sg                   [[simdgroup_index_in_threadgroup]],
    uint  lane                 [[thread_index_in_simdgroup]])
{
    uint row = tgid.x * 2u + sg;
    if (row >= pc.N || pc.B == 0u) return;

    uint B = min(pc.B, 8u);
    uint k4 = pc.K >> 2;
    const device float* w_row = W + ulong(row) * ulong(pc.K);
    const device float4* W4 = (const device float4*)w_row;
    const device float4* X4 = (const device float4*)X;

    float acc[8];
    for (uint bi = 0u; bi < 8u; ++bi) acc[bi] = 0.0f;

    for (uint i = lane; i < k4; i += 32u) {
        float4 wv = W4[i];
        for (uint bi = 0u; bi < B; ++bi) {
            acc[bi] += dot(wv, X4[bi * k4 + i]);
        }
    }

    // Scalar tail when K is not divisible by 4
    uint tail_start = k4 << 2;
    for (uint k = tail_start + lane; k < pc.K; k += 32u) {
        float wv = w_row[k];
        for (uint bi = 0u; bi < B; ++bi) {
            acc[bi] += wv * X[bi * pc.K + k];
        }
    }

    for (uint bi = 0u; bi < B; ++bi) {
        float s = simd_sum(acc[bi]);
        if (lane == 0u) {
            uint yidx = bi * pc.N + row;
            if ((pc.flags & 1u) != 0u) Y[yidx] += s;
            else                       Y[yidx]  = s;
        }
    }
}
