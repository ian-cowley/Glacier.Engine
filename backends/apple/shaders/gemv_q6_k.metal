// Apple Silicon Metal Compute Kernel: Q6_K Zero-Spill GEMV (210 B / 256 weights, simdgroup width 32)
// Compile-time templated B_FIXED (1..8) keeps all accumulators strictly in registers (zero stack spill on 605-826 MB LM head!).
// Supports FP32 activations (default) and Q8_1 INT8 activations (flags bit 1).
// Threadgroup memory audit: 0 bytes (<= 32,768 bytes Apple Silicon cap).
// Dispatch: n_wg = (N + 3) / 4, threadgroups = (min(n_wg, 32768), (n_wg + 32767) / 32768, 1), threadsPerThreadgroup = (128, 1, 1).

#include <metal_stdlib>
#include <metal_simdgroup>
using namespace metal;

struct GemvQ6KParams {
    uint K;      // multiple of 256
    uint N;
    uint B;      // 1..8
    uint flags;  // bit 0: accumulate (+=), bit 1: Q8_1 activation mode
};

inline uint read_u32_from_u16(const device ushort* W, uint u16off) {
    return uint(W[u16off]) | (uint(W[u16off + 1u]) << 16);
}

inline float4 unpack_s8x4(uint v) {
    int iv = int(v);
    return float4(
        float(extract_bits(iv, 0, 8)),
        float(extract_bits(iv, 8, 8)),
        float(extract_bits(iv, 16, 8)),
        float(extract_bits(iv, 24, 8))
    );
}

inline int dot4_s8_s8(uint ws4, uint xs4) {
    int w = int(ws4), x = int(xs4);
    int a0 = int(extract_bits(w, 0, 8))  * int(extract_bits(x, 0, 8));
    int a1 = int(extract_bits(w, 8, 8))  * int(extract_bits(x, 8, 8));
    int a2 = int(extract_bits(w, 16, 8)) * int(extract_bits(x, 16, 8));
    int a3 = int(extract_bits(w, 24, 8)) * int(extract_bits(x, 24, 8));
    return (a0 + a1) + (a2 + a3);
}

template <uint B_FIXED>
inline void gemv_q6_k_fp32_multi(
    constant GemvQ6KParams& pc,
    const device ushort*    w_row,
    const device float4*    X4,
    device float*           Y,
    uint                    row,
    uint                    nb,
    uint                    k4,
    uint                    lane,
    uint                    n,
    uint                    lb4,
    uint                    lb16,
    uint                    is)
{
    float acc[B_FIXED];
    #pragma unroll
    for (uint bi = 0u; bi < B_FIXED; ++bi) acc[bi] = 0.0f;

    for (uint blk = lane >> 4; blk < nb; blk += 2u) {
        uint bo16 = blk * 105u;
        float wd = float(as_type<half>(w_row[bo16 + 104u]));

        uint ql0 = read_u32_from_u16(w_row, bo16 + n * 32u + lb16);
        uint ql1 = read_u32_from_u16(w_row, bo16 + n * 32u + 16u + lb16);
        uint qhw = read_u32_from_u16(w_row, bo16 + 64u + n * 16u + lb16);

        uint scWord0 = read_u32_from_u16(w_row, bo16 + 96u + n * 4u);
        uint scWord1 = read_u32_from_u16(w_row, bo16 + 98u + n * 4u);
        float sc0 = wd * float(extract_bits(int(scWord0), is * 8u, 8u));
        float sc2 = wd * float(extract_bits(int(scWord0), (is + 2u) * 8u, 8u));
        float sc4 = wd * float(extract_bits(int(scWord1), is * 8u, 8u));
        float sc6 = wd * float(extract_bits(int(scWord1), (is + 2u) * 8u, 8u));

        uint v0 = (ql0 & 0x0F0F0F0Fu) | ((qhw & 0x03030303u) << 4);
        uint v1 = (ql1 & 0x0F0F0F0Fu) | (((qhw >> 2) & 0x03030303u) << 4);
        uint v2 = ((ql0 >> 4) & 0x0F0F0F0Fu) | (((qhw >> 4) & 0x03030303u) << 4);
        uint v3 = ((ql1 >> 4) & 0x0F0F0F0Fu) | (((qhw >> 6) & 0x03030303u) << 4);
        v0 = ((v0 | 0x80808080u) - 0x20202020u) ^ 0x80808080u;
        v1 = ((v1 | 0x80808080u) - 0x20202020u) ^ 0x80808080u;
        v2 = ((v2 | 0x80808080u) - 0x20202020u) ^ 0x80808080u;
        v3 = ((v3 | 0x80808080u) - 0x20202020u) ^ 0x80808080u;

        float4 wf0 = unpack_s8x4(v0) * sc0;
        float4 wf1 = unpack_s8x4(v1) * sc2;
        float4 wf2 = unpack_s8x4(v2) * sc4;
        float4 wf3 = unpack_s8x4(v3) * sc6;

        uint xoff = (blk * 8u + n * 4u) * 8u + lb4;
        #pragma unroll
        for (uint bi = 0u; bi < B_FIXED; ++bi) {
            uint xb = bi * k4 + xoff;
            acc[bi] += dot(wf0, X4[xb + 0u])
                     + dot(wf1, X4[xb + 8u])
                     + dot(wf2, X4[xb + 16u])
                     + dot(wf3, X4[xb + 24u]);
        }
    }

    #pragma unroll
    for (uint bi = 0u; bi < B_FIXED; ++bi) {
        float s = simd_sum(acc[bi]);
        if (lane == 0u) {
            uint yidx = bi * pc.N + row;
            if ((pc.flags & 1u) != 0u) Y[yidx] += s;
            else                       Y[yidx]  = s;
        }
    }
}

kernel void gemv_q6_k(
    constant GemvQ6KParams& pc  [[buffer(0)]],
    const device ushort*    W   [[buffer(1)]],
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

    const device ushort* w_row = W + ulong(row) * ulong(nb) * 105ul;

    uint q16  = lane & 15u;
    uint n    = q16 >> 3;
    uint lb4  = q16 & 7u;
    uint lb16 = lb4 * 2u;
    uint is   = lb4 >> 2;

    if ((pc.flags & 2u) == 0u) {
        const device float4* X4 = (const device float4*)X;
        switch (B) {
            case 1u: gemv_q6_k_fp32_multi<1u>(pc, w_row, X4, Y, row, nb, k4, lane, n, lb4, lb16, is); break;
            case 2u: gemv_q6_k_fp32_multi<2u>(pc, w_row, X4, Y, row, nb, k4, lane, n, lb4, lb16, is); break;
            case 3u: gemv_q6_k_fp32_multi<3u>(pc, w_row, X4, Y, row, nb, k4, lane, n, lb4, lb16, is); break;
            case 4u: gemv_q6_k_fp32_multi<4u>(pc, w_row, X4, Y, row, nb, k4, lane, n, lb4, lb16, is); break;
            case 5u: gemv_q6_k_fp32_multi<5u>(pc, w_row, X4, Y, row, nb, k4, lane, n, lb4, lb16, is); break;
            case 6u: gemv_q6_k_fp32_multi<6u>(pc, w_row, X4, Y, row, nb, k4, lane, n, lb4, lb16, is); break;
            case 7u: gemv_q6_k_fp32_multi<7u>(pc, w_row, X4, Y, row, nb, k4, lane, n, lb4, lb16, is); break;
            default: gemv_q6_k_fp32_multi<8u>(pc, w_row, X4, Y, row, nb, k4, lane, n, lb4, lb16, is); break;
        }
        return;
    }

    float acc[8];
    for (uint bi = 0u; bi < 8u; ++bi) acc[bi] = 0.0f;

    for (uint blk = lane >> 4; blk < nb; blk += 2u) {
        uint bo16 = blk * 105u;
        float wd = float(as_type<half>(w_row[bo16 + 104u]));

        uint ql0 = read_u32_from_u16(w_row, bo16 + n * 32u + lb16);
        uint ql1 = read_u32_from_u16(w_row, bo16 + n * 32u + 16u + lb16);
        uint qhw = read_u32_from_u16(w_row, bo16 + 64u + n * 16u + lb16);

        uint scWord0 = read_u32_from_u16(w_row, bo16 + 96u + n * 4u);
        uint scWord1 = read_u32_from_u16(w_row, bo16 + 98u + n * 4u);
        float sc0 = wd * float(extract_bits(int(scWord0), is * 8u, 8u));
        float sc2 = wd * float(extract_bits(int(scWord0), (is + 2u) * 8u, 8u));
        float sc4 = wd * float(extract_bits(int(scWord1), is * 8u, 8u));
        float sc6 = wd * float(extract_bits(int(scWord1), (is + 2u) * 8u, 8u));

        uint v0 = (ql0 & 0x0F0F0F0Fu) | ((qhw & 0x03030303u) << 4);
        uint v1 = (ql1 & 0x0F0F0F0Fu) | (((qhw >> 2) & 0x03030303u) << 4);
        uint v2 = ((ql0 >> 4) & 0x0F0F0F0Fu) | (((qhw >> 4) & 0x03030303u) << 4);
        uint v3 = ((ql1 >> 4) & 0x0F0F0F0Fu) | (((qhw >> 6) & 0x03030303u) << 4);
        v0 = ((v0 | 0x80808080u) - 0x20202020u) ^ 0x80808080u;
        v1 = ((v1 | 0x80808080u) - 0x20202020u) ^ 0x80808080u;
        v2 = ((v2 | 0x80808080u) - 0x20202020u) ^ 0x80808080u;
        v3 = ((v3 | 0x80808080u) - 0x20202020u) ^ 0x80808080u;

        uint xblkOff = blk * 8u + n * 4u;
        uint xqOff   = xblkOff * 8u + lb4;
        for (uint bi = 0u; bi < B; ++bi) {
            uint xblk = bi * nb32 + xblkOff;
            uint xb   = bi * k4 + xqOff;
            acc[bi] += sc0 * XDS[xblk + 0u].x * float(dot4_s8_s8(v0, X[xb + 0u]))
                     + sc2 * XDS[xblk + 1u].x * float(dot4_s8_s8(v1, X[xb + 8u]))
                     + sc4 * XDS[xblk + 2u].x * float(dot4_s8_s8(v2, X[xb + 16u]))
                     + sc6 * XDS[xblk + 3u].x * float(dot4_s8_s8(v3, X[xb + 24u]));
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
