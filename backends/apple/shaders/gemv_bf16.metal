// Apple Silicon Metal Compute Kernel: BF16 GEMV (Y[B, N] = X[B, K] * W^T[N, K])
// Uses portable ushort bit-cast BF16->FP32 (M1-M6 compatible per SKILL.md).
// Threadgroup memory audit: 0 bytes (<= 32,768 bytes Apple Silicon cap).
// Dispatch: threadgroups = ((N + 3) / 4, 1, 1), threadsPerThreadgroup = (128, 1, 1) (4 simdgroups x 32 lanes).

#include <metal_stdlib>
#include <metal_simdgroup>
using namespace metal;

struct GemvBf16Params {
    uint K;
    uint N;
    uint B;      // 1..8
    uint flags;  // bit 0: accumulate (+=)
};

inline float4 bf16x4_to_f32x4(ushort4 v) {
    return float4(
        as_type<float>(uint(v.x) << 16),
        as_type<float>(uint(v.y) << 16),
        as_type<float>(uint(v.z) << 16),
        as_type<float>(uint(v.w) << 16)
    );
}

kernel void gemv_bf16(
    constant GemvBf16Params& pc [[buffer(0)]],
    const device ushort*     W  [[buffer(1)]],
    const device float*      X  [[buffer(2)]],
    device float*            Y  [[buffer(3)]],
    uint3 tgid                  [[threadgroup_position_in_grid]],
    uint  sg                    [[simdgroup_index_in_threadgroup]],
    uint  lane                  [[thread_index_in_simdgroup]])
{
    uint row = tgid.x * 4u + sg;
    if (row >= pc.N || pc.B == 0u) return;

    uint B = min(pc.B, 8u);
    uint k4 = pc.K >> 2;
    const device ushort* w_row = W + ulong(row) * ulong(pc.K);
    const device ushort4* W4 = (const device ushort4*)w_row;
    const device float4*  X4 = (const device float4*)X;

    float acc[8];
    for (uint bi = 0u; bi < 8u; ++bi) acc[bi] = 0.0f;

    for (uint i = lane; i < k4; i += 32u) {
        float4 wv = bf16x4_to_f32x4(W4[i]);
        for (uint bi = 0u; bi < B; ++bi) {
            acc[bi] += dot(wv, X4[bi * k4 + i]);
        }
    }

    uint tail_start = k4 << 2;
    for (uint k = tail_start + lane; k < pc.K; k += 32u) {
        float wv = as_type<float>(uint(w_row[k]) << 16);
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
