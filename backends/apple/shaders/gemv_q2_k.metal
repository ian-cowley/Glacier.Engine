// Apple Silicon Metal Compute Kernel: Q2_K GEMV (84 B / 256 weights, simdgroup width 32)
// Supports FP32 activations (default) and Q8_1 INT8 activations (flags bit 1).
// Threadgroup memory audit: 0 bytes (<= 32,768 bytes Apple Silicon cap).
// Dispatch: threadgroups = ((N + 3) / 4, 1, 1), threadsPerThreadgroup = (128, 1, 1).

#include <metal_stdlib>
#include <metal_simdgroup>
using namespace metal;

struct GemvQ2KParams {
    uint K;      // multiple of 256
    uint N;
    uint B;      // 1..8
    uint flags;  // bit 0: accumulate (+=), bit 1: Q8_1 activation mode
};

inline float4 unpack_u8x4(uint v) {
    return float4(float(v & 0xFFu), float((v >> 8) & 0xFFu),
                  float((v >> 16) & 0xFFu), float((v >> 24) & 0xFFu));
}

inline int dot4_u8_s8(uint wu4, uint xs4) {
    int x = int(xs4);
    int a0 = int(wu4 & 0xFFu) * int(extract_bits(x, 0, 8));
    int a1 = int((wu4 >> 8) & 0xFFu) * int(extract_bits(x, 8, 8));
    int a2 = int((wu4 >> 16) & 0xFFu) * int(extract_bits(x, 16, 8));
    int a3 = int((wu4 >> 24) & 0xFFu) * int(extract_bits(x, 24, 8));
    return (a0 + a1) + (a2 + a3);
}

inline int sum4_s8(uint xs4) {
    int x = int(xs4);
    return (int(extract_bits(x, 0, 8)) + int(extract_bits(x, 8, 8)))
         + (int(extract_bits(x, 16, 8)) + int(extract_bits(x, 24, 8)));
}

kernel void gemv_q2_k(
    constant GemvQ2KParams& pc  [[buffer(0)]],
    const device uint*      W   [[buffer(1)]],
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
    uint nb   = pc.K >> 8;
    uint nb32 = pc.K >> 5;
    uint k4   = pc.K >> 2;

    const device uint* w_row = W + ulong(row) * ulong(nb) * 21ul;

    float acc[8];
    for (uint bi = 0u; bi < 8u; ++bi) acc[bi] = 0.0f;

    uint blk0 = lane >> 2;
    uint sub4 = lane & 3u;
    uint n    = sub4 >> 1;
    uint is   = sub4 & 1u;

    if ((pc.flags & 2u) != 0u) {
        for (uint blk = blk0; blk < nb; blk += 8u) {
            uint wi = blk * 21u;
            uint dm_raw = w_row[wi + 20u];
            float d   = float(as_type<half>(ushort(dm_raw & 0xFFFFu)));
            float min = float(as_type<half>(ushort(dm_raw >> 16)));

            uint sc01 = w_row[wi + n * 2u + 0u];
            uint sc23 = w_row[wi + n * 2u + 1u];
            uint sb[4] = {
                (sc01 >> (is * 8u)) & 0xFFu,
                (sc01 >> ((2u + is) * 8u)) & 0xFFu,
                (sc23 >> (is * 8u)) & 0xFFu,
                (sc23 >> ((2u + is) * 8u)) & 0xFFu
            };

            uint qOff = wi + 4u + sub4 * 4u;
            uint q0 = w_row[qOff + 0u], q1 = w_row[qOff + 1u];
            uint q2 = w_row[qOff + 2u], q3 = w_row[qOff + 3u];

            uint xblkOff = blk * 8u + n * 4u;
            uint xqOff   = xblkOff * 8u + is * 4u;

            for (uint j = 0u; j < 4u; ++j) {
                uint sh  = j * 2u;
                float dsc = d   * float(sb[j] & 0x0Fu);
                float dmn = min * float(sb[j] >> 4u);
                uint w0 = (q0 >> sh) & 0x03030303u;
                uint w1 = (q1 >> sh) & 0x03030303u;
                uint w2 = (q2 >> sh) & 0x03030303u;
                uint w3 = (q3 >> sh) & 0x03030303u;

                for (uint bi = 0u; bi < B; ++bi) {
                    uint xb = bi * k4 + xqOff + j * 8u;
                    uint x0 = X[xb + 0u], x1 = X[xb + 1u], x2 = X[xb + 2u], x3 = X[xb + 3u];
                    int dot_qx = (dot4_u8_s8(w0, x0) + dot4_u8_s8(w1, x1))
                               + (dot4_u8_s8(w2, x2) + dot4_u8_s8(w3, x3));
                    int sum_x  = (sum4_s8(x0) + sum4_s8(x1)) + (sum4_s8(x2) + sum4_s8(x3));
                    float dx = XDS[bi * nb32 + xblkOff + j].x;
                    acc[bi] += dx * (dsc * float(dot_qx) - dmn * float(sum_x));
                }
            }
        }
    } else {
        const device float4* X4 = (const device float4*)X;
        for (uint blk = blk0; blk < nb; blk += 8u) {
            uint wi = blk * 21u;
            uint dm_raw = w_row[wi + 20u];
            float d   = float(as_type<half>(ushort(dm_raw & 0xFFFFu)));
            float min = float(as_type<half>(ushort(dm_raw >> 16)));

            uint sc01 = w_row[wi + n * 2u + 0u];
            uint sc23 = w_row[wi + n * 2u + 1u];
            uint sb[4] = {
                (sc01 >> (is * 8u)) & 0xFFu,
                (sc01 >> ((2u + is) * 8u)) & 0xFFu,
                (sc23 >> (is * 8u)) & 0xFFu,
                (sc23 >> ((2u + is) * 8u)) & 0xFFu
            };

            uint qOff = wi + 4u + sub4 * 4u;
            uint q0 = w_row[qOff + 0u], q1 = w_row[qOff + 1u];
            uint q2 = w_row[qOff + 2u], q3 = w_row[qOff + 3u];

            uint xqOff = (blk * 8u + n * 4u) * 8u + is * 4u;

            for (uint j = 0u; j < 4u; ++j) {
                uint sh  = j * 2u;
                float dsc = d   * float(sb[j] & 0x0Fu);
                float dmn = min * float(sb[j] >> 4u);
                float4 wf0 = unpack_u8x4((q0 >> sh) & 0x03030303u) * dsc - float4(dmn);
                float4 wf1 = unpack_u8x4((q1 >> sh) & 0x03030303u) * dsc - float4(dmn);
                float4 wf2 = unpack_u8x4((q2 >> sh) & 0x03030303u) * dsc - float4(dmn);
                float4 wf3 = unpack_u8x4((q3 >> sh) & 0x03030303u) * dsc - float4(dmn);

                for (uint bi = 0u; bi < B; ++bi) {
                    uint xb = bi * k4 + xqOff + j * 8u;
                    acc[bi] += dot(wf0, X4[xb + 0u]) + dot(wf1, X4[xb + 1u])
                             + dot(wf2, X4[xb + 2u]) + dot(wf3, X4[xb + 3u]);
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
