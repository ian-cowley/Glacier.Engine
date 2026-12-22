// Apple Silicon Metal Compute Kernel: Q5_1 Direct-FP32 GEMV (24 B / 32 weights, simdgroup width 32)
// Matches shaders/gemv_q5_1.comp (used by Gemma 4 26B-A4B UD-Q4_K_M ffn_down_exps).
// Threadgroup memory audit: 0 bytes (<= 32,768 bytes Apple Silicon cap).
// Dispatch: n_wg = (N + 3) / 4, threadgroups = (min(n_wg, 32768), (n_wg + 32767) / 32768, 1),
//           threadsPerThreadgroup = (128, 1, 1).

#include <metal_stdlib>
#include <metal_simdgroup>
using namespace metal;

struct GemvQ51Params {
    uint K;      // multiple of 32
    uint N;
    uint B;      // 1..8
    uint flags;  // bit 0: accumulate (+=)
};

kernel void gemv_q5_1(
    constant GemvQ51Params& pc [[buffer(0)]],
    const device uint*      W  [[buffer(1)]],
    const device float*     X  [[buffer(2)]],
    device float*           Y  [[buffer(3)]],
    uint3 tgid                 [[threadgroup_position_in_grid]],
    uint  sg                   [[simdgroup_index_in_threadgroup]],
    uint  lane                 [[thread_index_in_simdgroup]])
{
    uint row = (tgid.x + tgid.y * 32768u) * 4u + sg;
    if (row >= pc.N || pc.B == 0u) return;

    uint B    = min(pc.B, 8u);
    uint nb32 = pc.K >> 5;
    const device uint* w_row = W + ulong(row) * ulong(nb32) * 6ul;

    float acc[8];
    for (uint bi = 0u; bi < 8u; ++bi) acc[bi] = 0.0f;

    for (uint blk = lane; blk < nb32; blk += 32u) {
        uint bo = blk * 6u;
        uint dm_raw = w_row[bo];
        float d = float(as_type<half>(ushort(dm_raw & 0xFFFFu)));
        float m = float(as_type<half>(ushort(dm_raw >> 16)));
        uint qh = w_row[bo + 1u];
        uint xBase = blk * 32u;

        for (uint j = 0u; j < 4u; ++j) {
            uint qw = w_row[bo + 2u + j];
            for (uint l = 0u; l < 4u; ++l) {
                uint el = j * 4u + l;
                uint b  = (qw >> (l * 8u)) & 0xFFu;
                float q_lo = float((b & 0x0Fu) | (((qh >> el) & 1u) << 4u));
                float q_hi = float((b >> 4u)   | (((qh >> (el + 16u)) & 1u) << 4u));
                float w_lo = fma(d, q_lo, m);
                float w_hi = fma(d, q_hi, m);
                for (uint bi = 0u; bi < B; ++bi) {
                    uint xb = bi * pc.K + xBase + el;
                    acc[bi] += w_lo * X[xb] + w_hi * X[xb + 16u];
                }
            }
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
