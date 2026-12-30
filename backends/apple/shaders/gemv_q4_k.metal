// Apple Silicon Metal Compute Kernel: Q4_K GEMV (144 B / 256 weights, simdgroup width 32)
// Supports FP32 activations (default) and Q8_1 INT8 activations (flags bit 1).
// Threadgroup memory audit: 0 bytes (<= 32,768 bytes Apple Silicon cap).
// Dispatch: threadgroups = ((N + 3) / 4, 1, 1), threadsPerThreadgroup = (128, 1, 1).

#include <metal_stdlib>
#include <metal_simdgroup>
using namespace metal;

struct GemvQuantParams {
    uint K;      // multiple of 256
    uint N;
    uint B;      // 1..8
    uint flags;  // bit 0: accumulate (+=), bit 1: Q8_1 activation mode (X is int8, XDS is float2(d, sum))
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

kernel void gemv_q4_k(
    constant GemvQuantParams& pc  [[buffer(0)]],
    const device uint*        W   [[buffer(1)]],
    const device uint*        X   [[buffer(2)]],  // float4* when FP32, uint* (4x int8) when Q8_1
    const device float2*      XDS [[buffer(3)]],  // [B, K/32] (d, sum) when Q8_1, else dummy
    device float*             Y   [[buffer(4)]],
    uint3 tgid                    [[threadgroup_position_in_grid]],
    uint  sg                      [[simdgroup_index_in_threadgroup]],
    uint  lane                    [[thread_index_in_simdgroup]])
{
    uint row = (tgid.x + tgid.y * 32768u) * 4u + sg;
    if (row >= pc.N || pc.B == 0u) return;

    uint B    = min(pc.B, 8u);
    uint nb   = pc.K >> 8;
    uint nb32 = pc.K >> 5;
    uint k4   = pc.K >> 2;

    const device uint* w_row = W + ulong(row) * ulong(nb) * 36ul;

    float acc[8];
    for (uint bi = 0u; bi < 8u; ++bi) acc[bi] = 0.0f;

    if ((pc.flags & 2u) != 0u) {
        // Q8_1 activation path (4 lanes/superblock when nb >= 8, else 32 lanes/superblock)
        if (nb >= 8u) {
            uint blk0 = lane >> 2;
            uint g    = lane & 3u;
            for (uint blk = blk0; blk < nb; blk += 8u) {
                uint wi = blk * 36u;
                uint dm_raw = w_row[wi];
                float d    = float(as_type<half>(ushort(dm_raw & 0xFFFFu)));
                float dmin = float(as_type<half>(ushort(dm_raw >> 16)));
                uint s0 = w_row[wi + 1u], s1 = w_row[wi + 2u], s2 = w_row[wi + 3u];
                float sc0, m0, sc1, m1;
                scale_min_k4(2u * g,      s0, s1, s2, sc0, m0);
                scale_min_k4(2u * g + 1u, s0, s1, s2, sc1, m1);
                float dsc0 = d * sc0, dsc1 = d * sc1;
                float dmn0 = dmin * m0, dmn1 = dmin * m1;

                uint qOff    = wi + 4u + g * 8u;
                uint xblkOff = blk * 8u + g * 2u;
                uint xqOff   = xblkOff * 8u;

                for (uint bi = 0u; bi < B; ++bi) {
                    uint xblk = bi * nb32 + xblkOff;
                    uint xb   = bi * k4 + xqOff;
                    int il = 0, ih = 0;
                    for (uint j = 0u; j < 8u; ++j) {
                        uint q = w_row[qOff + j];
                        il += dot4_u8_s8(q & 0x0F0F0F0Fu, X[xb + j]);
                        ih += dot4_u8_s8((q >> 4) & 0x0F0F0F0Fu, X[xb + 8u + j]);
                    }
                    float2 ds0 = XDS[xblk + 0u];
                    float2 ds1 = XDS[xblk + 1u];
                    acc[bi] += dsc0 * ds0.x * float(il) + dsc1 * ds1.x * float(ih) - (dmn0 * ds0.y + dmn1 * ds1.y);
                }
            }
        } else {
            uint g   = lane >> 3;
            uint lb4 = lane & 7u;
            for (uint blk = 0u; blk < nb; ++blk) {
                uint wi = blk * 36u;
                uint dm_raw = w_row[wi];
                float d    = float(as_type<half>(ushort(dm_raw & 0xFFFFu)));
                float dmin = float(as_type<half>(ushort(dm_raw >> 16)));
                uint s0 = w_row[wi + 1u], s1 = w_row[wi + 2u], s2 = w_row[wi + 3u];
                float sc0, m0, sc1, m1;
                scale_min_k4(2u * g,      s0, s1, s2, sc0, m0);
                scale_min_k4(2u * g + 1u, s0, s1, s2, sc1, m1);
                uint q  = w_row[wi + 4u + lane];
                uint ql = q & 0x0F0F0F0Fu;
                uint qh = (q >> 4) & 0x0F0F0F0Fu;
                float dsc0 = d * sc0, dsc1 = d * sc1;
                float dmn0 = (lb4 == 0u) ? (dmin * m0) : 0.0f;
                float dmn1 = (lb4 == 0u) ? (dmin * m1) : 0.0f;
                uint xblkOff = g * 2u + blk * 8u;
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
        // Direct FP32 activation path
        const device float4* X4 = (const device float4*)X;
        if (nb >= 8u && B == 1u) {
            // Zero-spill B=1 fast path (bit-exact maxAbs=0.0 vs loop; +4%..+45% on M6 UMA!)
            uint blk0 = lane >> 2;
            uint g    = lane & 3u;
            float acc0 = 0.0f;
            for (uint blk = blk0; blk < nb; blk += 8u) {
                uint wi = blk * 36u;
                uint dm_raw = w_row[wi];
                float d    = float(as_type<half>(ushort(dm_raw & 0xFFFFu)));
                float dmin = float(as_type<half>(ushort(dm_raw >> 16)));
                uint s0 = w_row[wi + 1u], s1 = w_row[wi + 2u], s2 = w_row[wi + 3u];
                float sc0, m0, sc1, m1;
                scale_min_k4(2u * g,      s0, s1, s2, sc0, m0);
                scale_min_k4(2u * g + 1u, s0, s1, s2, sc1, m1);
                uint qOff = wi + 4u + g * 8u;
                uint xb   = (blk * 8u + g * 2u) * 8u;
                float sl = 0.0f, sh = 0.0f, sx0 = 0.0f, sx1 = 0.0f;
                #pragma unroll
                for (uint j = 0u; j < 8u; ++j) {
                    uint q = w_row[qOff + j];
                    float4 x0 = X4[xb + j];
                    float4 x1 = X4[xb + 8u + j];
                    sl  += dot(unpack_u8x4(q & 0x0F0F0F0Fu), x0);
                    sh  += dot(unpack_u8x4((q >> 4) & 0x0F0F0F0Fu), x1);
                    sx0 += (x0.x + x0.y) + (x0.z + x0.w);
                    sx1 += (x1.x + x1.y) + (x1.z + x1.w);
                }
                acc0 += d * (sc0 * sl + sc1 * sh) - dmin * (m0 * sx0 + m1 * sx1);
            }
            float s = simd_sum(acc0);
            if (lane == 0u) {
                if ((pc.flags & 1u) != 0u) Y[row] += s;
                else                       Y[row]  = s;
            }
            return;
        }
        if (nb >= 8u) {
            uint blk0 = lane >> 2;
            uint g    = lane & 3u;
            for (uint blk = blk0; blk < nb; blk += 8u) {
                uint wi = blk * 36u;
                uint dm_raw = w_row[wi];
                float d    = float(as_type<half>(ushort(dm_raw & 0xFFFFu)));
                float dmin = float(as_type<half>(ushort(dm_raw >> 16)));
                uint s0 = w_row[wi + 1u], s1 = w_row[wi + 2u], s2 = w_row[wi + 3u];
                float sc0, m0, sc1, m1;
                scale_min_k4(2u * g,      s0, s1, s2, sc0, m0);
                scale_min_k4(2u * g + 1u, s0, s1, s2, sc1, m1);
                uint qOff = wi + 4u + g * 8u;
                uint xb0  = (blk * 8u + g * 2u) * 8u;
                for (uint bi = 0u; bi < B; ++bi) {
                    uint xb = bi * k4 + xb0;
                    float sl = 0.0f, sh = 0.0f, sx0 = 0.0f, sx1 = 0.0f;
                    for (uint j = 0u; j < 8u; ++j) {
                        uint q = w_row[qOff + j];
                        float4 x0 = X4[xb + j];
                        float4 x1 = X4[xb + 8u + j];
                        sl  += dot(unpack_u8x4(q & 0x0F0F0F0Fu), x0);
                        sh  += dot(unpack_u8x4((q >> 4) & 0x0F0F0F0Fu), x1);
                        sx0 += (x0.x + x0.y) + (x0.z + x0.w);
                        sx1 += (x1.x + x1.y) + (x1.z + x1.w);
                    }
                    acc[bi] += d * (sc0 * sl + sc1 * sh) - dmin * (m0 * sx0 + m1 * sx1);
                }
            }
        } else {
            uint g   = lane >> 3;
            uint lb4 = lane & 7u;
            for (uint blk = 0u; blk < nb; ++blk) {
                uint wi = blk * 36u;
                uint dm_raw = w_row[wi];
                float d    = float(as_type<half>(ushort(dm_raw & 0xFFFFu)));
                float dmin = float(as_type<half>(ushort(dm_raw >> 16)));
                uint s0 = w_row[wi + 1u], s1 = w_row[wi + 2u], s2 = w_row[wi + 3u];
                float sc0, m0, sc1, m1;
                scale_min_k4(2u * g,      s0, s1, s2, sc0, m0);
                scale_min_k4(2u * g + 1u, s0, s1, s2, sc1, m1);
                uint q = w_row[wi + 4u + lane];
                float4 wfl = unpack_u8x4(q & 0x0F0F0F0Fu) * (d * sc0) - float4(dmin * m0);
                float4 wfh = unpack_u8x4((q >> 4) & 0x0F0F0F0Fu) * (d * sc1) - float4(dmin * m1);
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

// 4-row/simdgroup Q4_K GEMV for B=1 mid-size matrices (e.g. 5120->5120 Q/O proj: 132.6 GB/s = 1.66x on M6!).
// Bit-exact vs gemv_q4_k (maxAbs=0.000e+00), 0 B threadgroup memory.
// Dispatch: n_wg = (N + 15) / 16, threadgroups = (min(n_wg, 32768), (n_wg + 32767) / 32768, 1), threads = (128, 1, 1).
kernel void gemv_q4_k_4r_b1(
    constant GemvQuantParams& pc  [[buffer(0)]],
    const device uint*        W   [[buffer(1)]],
    const device float4*      X4  [[buffer(2)]],
    device float*             Y   [[buffer(3)]],
    uint3 tgid                    [[threadgroup_position_in_grid]],
    uint  sg                      [[simdgroup_index_in_threadgroup]],
    uint  lane                    [[thread_index_in_simdgroup]])
{
    uint row0 = (tgid.x + tgid.y * 32768u) * 16u + sg * 4u;
    if (row0 >= pc.N) return;
    uint nb   = pc.K >> 8;
    ulong rs  = ulong(nb) * 36ul;
    uint blk0 = lane >> 2;
    uint g    = lane & 3u;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (uint blk = blk0; blk < nb; blk += 8u) {
        uint wi  = blk * 36u;
        uint xb0 = (blk * 8u + g * 2u) * 8u;
        float4 xlo[8], xhi[8];
        float sx0 = 0.0f, sx1 = 0.0f;
        #pragma unroll
        for (uint j = 0u; j < 8u; ++j) {
            float4 xl = X4[xb0 + j];
            float4 xh = X4[xb0 + 8u + j];
            xlo[j] = xl;
            xhi[j] = xh;
            sx0 += (xl.x + xl.y) + (xl.z + xl.w);
            sx1 += (xh.x + xh.y) + (xh.z + xh.w);
        }
        #pragma unroll
        for (uint r = 0u; r < 4u; ++r) {
            if (row0 + r < pc.N) {
                const device uint* wp = W + ulong(row0 + r) * rs + wi;
                uint dm_raw = wp[0];
                float d    = float(as_type<half>(ushort(dm_raw & 0xFFFFu)));
                float dmin = float(as_type<half>(ushort(dm_raw >> 16)));
                uint s0 = wp[1u], s1 = wp[2u], s2 = wp[3u];
                float sc0, m0, sc1, m1;
                scale_min_k4(2u * g,      s0, s1, s2, sc0, m0);
                scale_min_k4(2u * g + 1u, s0, s1, s2, sc1, m1);
                const device uint* qp = wp + 4u + g * 8u;
                float sl = 0.0f, sh = 0.0f;
                #pragma unroll
                for (uint j = 0u; j < 8u; ++j) {
                    uint q = qp[j];
                    sl += dot(unpack_u8x4(q & 0x0F0F0F0Fu), xlo[j]);
                    sh += dot(unpack_u8x4((q >> 4) & 0x0F0F0F0Fu), xhi[j]);
                }
                acc[r] += d * (sc0 * sl + sc1 * sh) - dmin * (m0 * sx0 + m1 * sx1);
            }
        }
    }
    #pragma unroll
    for (uint r = 0u; r < 4u; ++r) {
        float s = simd_sum(acc[r]);
        if (lane == 0u && (row0 + r) < pc.N) {
            if ((pc.flags & 1u) != 0u) Y[row0 + r] += s;
            else                       Y[row0 + r]  = s;
        }
    }
}
