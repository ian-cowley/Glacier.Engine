// Apple Silicon Metal Compute Kernel: Q8_0 GEMV (34 B / 32 weights, simdgroup width 32)
// Supports FP32 activations (default) and Q8_1 INT8 activations (flags bit 1).
// Threadgroup memory audit: 0 bytes (<= 32,768 bytes Apple Silicon cap).
// Dispatch: threadgroups = ((N + 3) / 4, 1, 1), threadsPerThreadgroup = (128, 1, 1).

#include <metal_stdlib>
#include <metal_simdgroup>
using namespace metal;

struct GemvQ80Params {
    uint K;      // multiple of 32
    uint N;
    uint B;      // 1..8
    uint flags;  // bit 0: accumulate (+=), bit 1: Q8_1 activation mode
};

inline float4 unpack_s8x4_u16(ushort lo16, ushort hi16) {
    int w4 = int(uint(lo16) | (uint(hi16) << 16));
    return float4(
        float(extract_bits(w4, 0, 8)),
        float(extract_bits(w4, 8, 8)),
        float(extract_bits(w4, 16, 8)),
        float(extract_bits(w4, 24, 8))
    );
}

inline int dot4_s8_u16(ushort lo16, ushort hi16, uint xs4) {
    int w = int(uint(lo16) | (uint(hi16) << 16));
    int x = int(xs4);
    int a0 = int(extract_bits(w, 0, 8))  * int(extract_bits(x, 0, 8));
    int a1 = int(extract_bits(w, 8, 8))  * int(extract_bits(x, 8, 8));
    int a2 = int(extract_bits(w, 16, 8)) * int(extract_bits(x, 16, 8));
    int a3 = int(extract_bits(w, 24, 8)) * int(extract_bits(x, 24, 8));
    return (a0 + a1) + (a2 + a3);
}

kernel void gemv_q8_0(
    constant GemvQ80Params& pc  [[buffer(0)]],
    const device ushort*    W   [[buffer(1)]],
    const device uint*      X   [[buffer(2)]],
    const device float2*    XDS [[buffer(3)]],
    device float*           Y   [[buffer(4)]],
    uint3 tgid                  [[threadgroup_position_in_grid]],
    uint  sg                    [[simdgroup_index_in_threadgroup]],
    uint  lane                  [[thread_index_in_simdgroup]])
{
    uint row = tgid.x * 4u + sg;
    if (row >= pc.N || pc.B == 0u) return;

    uint B    = min(pc.B, 8u);
    uint nb32 = pc.K >> 5;
    uint k4   = pc.K >> 2;

    const device ushort* w_row = W + ulong(row) * ulong(nb32) * 17ul;

    float acc[8];
    for (uint bi = 0u; bi < 8u; ++bi) acc[bi] = 0.0f;

    if ((pc.flags & 2u) != 0u) {
        if (nb32 >= 32u) {
            for (uint blk = lane; blk < nb32; blk += 32u) {
                uint bo = blk * 17u;
                float wd = float(as_type<half>(w_row[bo]));
                uint xqOff = blk * 8u;
                for (uint bi = 0u; bi < B; ++bi) {
                    uint xb = bi * k4 + xqOff;
                    int isum = 0;
                    for (uint j = 0u; j < 8u; ++j) {
                        isum += dot4_s8_u16(w_row[bo + 1u + j * 2u], w_row[bo + 2u + j * 2u], X[xb + j]);
                    }
                    acc[bi] += wd * XDS[bi * nb32 + blk].x * float(isum);
                }
            }
        } else {
            uint blk0  = lane >> 1;
            uint halfB = lane & 1u;
            uint qOff  = halfB * 4u;
            uint wOff  = 1u + halfB * 8u;
            for (uint blk = blk0; blk < nb32; blk += 16u) {
                uint bo = blk * 17u;
                float wd = float(as_type<half>(w_row[bo]));
                uint xqOff = blk * 8u + qOff;
                for (uint bi = 0u; bi < B; ++bi) {
                    uint xb = bi * k4 + xqOff;
                    int isum = 0;
                    for (uint j = 0u; j < 4u; ++j) {
                        isum += dot4_s8_u16(w_row[bo + wOff + j * 2u], w_row[bo + wOff + 1u + j * 2u], X[xb + j]);
                    }
                    acc[bi] += wd * XDS[bi * nb32 + blk].x * float(isum);
                }
            }
        }
    } else {
        const device float4* X4 = (const device float4*)X;
        if (nb32 >= 32u) {
            for (uint blk = lane; blk < nb32; blk += 32u) {
                uint bo = blk * 17u;
                float wd = float(as_type<half>(w_row[bo]));
                uint xoff = blk * 8u;
                for (uint bi = 0u; bi < B; ++bi) {
                    uint xb = bi * k4 + xoff;
                    float s = 0.0f;
                    for (uint j = 0u; j < 8u; ++j) {
                        s += dot(unpack_s8x4_u16(w_row[bo + 1u + j * 2u], w_row[bo + 2u + j * 2u]), X4[xb + j]);
                    }
                    acc[bi] += wd * s;
                }
            }
        } else {
            uint blk0  = lane >> 2;
            uint qOff  = (lane & 3u) * 2u;
            uint wOff  = 1u + (lane & 3u) * 4u;
            for (uint blk = blk0; blk < nb32; blk += 8u) {
                uint bo = blk * 17u;
                float wd = float(as_type<half>(w_row[bo]));
                float4 wf0 = unpack_s8x4_u16(w_row[bo + wOff + 0u], w_row[bo + wOff + 1u]) * wd;
                float4 wf1 = unpack_s8x4_u16(w_row[bo + wOff + 2u], w_row[bo + wOff + 3u]) * wd;
                uint xoff = blk * 8u + qOff;
                for (uint bi = 0u; bi < B; ++bi) {
                    uint xb = bi * k4 + xoff;
                    acc[bi] += dot(wf0, X4[xb]) + dot(wf1, X4[xb + 1u]);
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
