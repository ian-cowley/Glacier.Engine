// Apple Silicon Metal Compute Kernel: Q5_K GEMV (176 B / 256 weights, simdgroup width 32)
// Supports FP32 activations (default) and Q8_1 INT8 activations (flags bit 1).
// Threadgroup memory audit: 0 bytes (<= 32,768 bytes Apple Silicon cap).
// Dispatch: threadgroups = ((N + 3) / 4, 1, 1), threadsPerThreadgroup = (128, 1, 1).

#include <metal_stdlib>
#include <metal_simdgroup>
using namespace metal;

struct GemvQ5KParams {
    uint K;      // multiple of 256
    uint N;
    uint B;      // 1..8
    uint flags;  // bit 0: accumulate (+=), bit 1: Q8_1 activation mode
};

inline uint sbk(uint j, uint s0, uint s1, uint s2) {
    uint word = (j < 4u) ? s0 : ((j < 8u) ? s1 : s2);
    return (word >> ((j & 3u) * 8u)) & 0xFFu;
}

inline void scale_min_k4(uint j, uint s0, uint s1, uint s2, thread float& sc, thread float& mn) {
    if (j < 4u) {
        sc = float(sbk(j, s0, s1, s2) & 63u);
        mn = float(sbk(j + 4u, s0, s1, s2) & 63u);
    } else {
        sc = float((sbk(j + 4u, s0, s1, s2) & 0x0Fu) | ((sbk(j - 4u, s0, s1, s2) >> 6) << 4));
        mn = float((sbk(j + 4u, s0, s1, s2) >> 4)    | ((sbk(j,      s0, s1, s2) >> 6) << 4));
    }
}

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

kernel void gemv_q5_k(
    constant GemvQ5KParams& pc  [[buffer(0)]],
    const device uint*      W   [[buffer(1)]],
    const device uint*      X   [[buffer(2)]],
    const device float2*    XDS [[buffer(3)]],
    device float*           Y   [[buffer(4)]],
    uint3 tgid                  [[threadgroup_position_in_grid]],
    uint  sg                    [[simdgroup_index_in_threadgroup]],
    uint  lane                  [[thread_index_in_simdgroup]])
{
    uint row = (tgid.x + tgid.y * 32768u) * 4u + sg;
    if (row >= pc.N || pc.B == 0u) return;

    uint B    = min(pc.B, 8u);
    uint nb   = pc.K >> 8;
    uint nb32 = pc.K >> 5;
    uint k4   = pc.K >> 2;

    const device uint* w_row = W + ulong(row) * ulong(nb) * 44ul;

    float acc[8];
    for (uint bi = 0u; bi < 8u; ++bi) acc[bi] = 0.0f;

    if ((pc.flags & 2u) != 0u) {
        if (nb >= 8u) {
            uint blk0 = lane >> 2;
            uint g    = lane & 3u;
            uint sl   = 2u * g;
            uint sh   = 2u * g + 1u;
            for (uint blk = blk0; blk < nb; blk += 8u) {
                uint wi = blk * 44u;
                uint dm_raw = w_row[wi];
                float d    = float(as_type<half>(ushort(dm_raw & 0xFFFFu)));
                float dmin = float(as_type<half>(ushort(dm_raw >> 16)));
                uint s0 = w_row[wi + 1u], s1 = w_row[wi + 2u], s2 = w_row[wi + 3u];
                float sc0, m0, sc1, m1;
                scale_min_k4(sl, s0, s1, s2, sc0, m0);
                scale_min_k4(sh, s0, s1, s2, sc1, m1);
                float dsc0 = d * sc0, dsc1 = d * sc1;
                float dmn0 = dmin * m0, dmn1 = dmin * m1;

                uint hbOff   = wi + 4u;
                uint qOff    = wi + 12u + g * 8u;
                uint xblkOff = blk * 8u + g * 2u;
                uint xqOff   = xblkOff * 8u;

                for (uint bi = 0u; bi < B; ++bi) {
                    uint xblk = bi * nb32 + xblkOff;
                    uint xb   = bi * k4 + xqOff;
                    int il = 0, ih = 0;
                    for (uint j = 0u; j < 8u; ++j) {
                        uint hb = w_row[hbOff + j];
                        uint q  = w_row[qOff + j];
                        uint ql = (q & 0x0F0F0F0Fu) | (((hb >> sl) & 0x01010101u) << 4);
                        uint qh = ((q >> 4) & 0x0F0F0F0Fu) | (((hb >> sh) & 0x01010101u) << 4);
                        il += dot4_u8_s8(ql, X[xb + j]);
                        ih += dot4_u8_s8(qh, X[xb + 8u + j]);
                    }
                    float2 ds0 = XDS[xblk + 0u];
                    float2 ds1 = XDS[xblk + 1u];
                    acc[bi] += dsc0 * ds0.x * float(il) + dsc1 * ds1.x * float(ih) - (dmn0 * ds0.y + dmn1 * ds1.y);
                }
            }
        } else {
            uint g   = lane >> 3;
            uint lb4 = lane & 7u;
            uint sl  = 2u * g;
            uint sh  = 2u * g + 1u;
            for (uint blk = 0u; blk < nb; ++blk) {
                uint wi = blk * 44u;
                uint dm_raw = w_row[wi];
                float d    = float(as_type<half>(ushort(dm_raw & 0xFFFFu)));
                float dmin = float(as_type<half>(ushort(dm_raw >> 16)));
                uint s0 = w_row[wi + 1u], s1 = w_row[wi + 2u], s2 = w_row[wi + 3u];
                float sc0, m0, sc1, m1;
                scale_min_k4(sl, s0, s1, s2, sc0, m0);
                scale_min_k4(sh, s0, s1, s2, sc1, m1);
                uint hb = w_row[wi + 4u + lb4];
                uint q  = w_row[wi + 12u + lane];
                uint ql = (q & 0x0F0F0F0Fu) | (((hb >> sl) & 0x01010101u) << 4);
                uint qh = ((q >> 4) & 0x0F0F0F0Fu) | (((hb >> sh) & 0x01010101u) << 4);
                float dsc0 = d * sc0, dsc1 = d * sc1;
                float dmn0 = (lb4 == 0u) ? (dmin * m0) : 0.0f;
                float dmn1 = (lb4 == 0u) ? (dmin * m1) : 0.0f;
                uint xblkOff = blk * 8u + g * 2u;
                uint xqOff   = xblkOff * 8u + lb4;
                for (uint bi = 0u; bi < B; ++bi) {
                    float2 ds0 = XDS[bi * nb32 + xblkOff];
                    float2 ds1 = XDS[bi * nb32 + xblkOff + 1u];
                    uint xb = bi * k4 + xqOff;
                    acc[bi] += dsc0 * ds0.x * float(dot4_u8_s8(ql, X[xb]))
                             + dsc1 * ds1.x * float(dot4_u8_s8(qh, X[xb + 8u]))
                             - (dmn0 * ds0.y + dmn1 * ds1.y);
                }
            }
        }
    } else {
        const device float4* X4 = (const device float4*)X;
        if (nb >= 8u) {
            uint blk0 = lane >> 2;
            uint g    = lane & 3u;
            uint sl   = 2u * g;
            uint sh   = 2u * g + 1u;
            for (uint blk = blk0; blk < nb; blk += 8u) {
                uint wi = blk * 44u;
                uint dm_raw = w_row[wi];
                float d    = float(as_type<half>(ushort(dm_raw & 0xFFFFu)));
                float dmin = float(as_type<half>(ushort(dm_raw >> 16)));
                uint s0 = w_row[wi + 1u], s1 = w_row[wi + 2u], s2 = w_row[wi + 3u];
                float sc0, m0, sc1, m1;
                scale_min_k4(sl, s0, s1, s2, sc0, m0);
                scale_min_k4(sh, s0, s1, s2, sc1, m1);
                uint hbOff = wi + 4u;
                uint qOff  = wi + 12u + g * 8u;
                uint xb0   = (blk * 8u + g * 2u) * 8u;
                for (uint bi = 0u; bi < B; ++bi) {
                    uint xb = bi * k4 + xb0;
                    float sL = 0.0f, sH = 0.0f, sx0 = 0.0f, sx1 = 0.0f;
                    for (uint j = 0u; j < 8u; ++j) {
                        uint hb = w_row[hbOff + j];
                        uint q  = w_row[qOff + j];
                        uint ql = (q & 0x0F0F0F0Fu) | (((hb >> sl) & 0x01010101u) << 4);
                        uint qh = ((q >> 4) & 0x0F0F0F0Fu) | (((hb >> sh) & 0x01010101u) << 4);
                        float4 x0 = X4[xb + j];
                        float4 x1 = X4[xb + 8u + j];
                        sL  += dot(unpack_u8x4(ql), x0);
                        sH  += dot(unpack_u8x4(qh), x1);
                        sx0 += (x0.x + x0.y) + (x0.z + x0.w);
                        sx1 += (x1.x + x1.y) + (x1.z + x1.w);
                    }
                    acc[bi] += d * (sc0 * sL + sc1 * sH) - dmin * (m0 * sx0 + m1 * sx1);
                }
            }
        } else {
            uint g   = lane >> 3;
            uint lb4 = lane & 7u;
            uint sl  = 2u * g;
            uint sh  = 2u * g + 1u;
            for (uint blk = 0u; blk < nb; ++blk) {
                uint wi = blk * 44u;
                uint dm_raw = w_row[wi];
                float d    = float(as_type<half>(ushort(dm_raw & 0xFFFFu)));
                float dmin = float(as_type<half>(ushort(dm_raw >> 16)));
                uint s0 = w_row[wi + 1u], s1 = w_row[wi + 2u], s2 = w_row[wi + 3u];
                float sc0, m0, sc1, m1;
                scale_min_k4(sl, s0, s1, s2, sc0, m0);
                scale_min_k4(sh, s0, s1, s2, sc1, m1);
                uint hb = w_row[wi + 4u + lb4];
                uint q  = w_row[wi + 12u + lane];
                uint ql = (q & 0x0F0F0F0Fu) | (((hb >> sl) & 0x01010101u) << 4);
                uint qh = ((q >> 4) & 0x0F0F0F0Fu) | (((hb >> sh) & 0x01010101u) << 4);
                float4 wfl = unpack_u8x4(ql) * (d * sc0) - float4(dmin * m0);
                float4 wfh = unpack_u8x4(qh) * (d * sc1) - float4(dmin * m1);
                uint xoff = (blk * 8u + g * 2u) * 8u + lb4;
                for (uint bi = 0u; bi < B; ++bi) {
                    uint xb = bi * k4 + xoff;
                    acc[bi] += dot(wfl, X4[xb]) + dot(wfh, X4[xb + 8u]);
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
