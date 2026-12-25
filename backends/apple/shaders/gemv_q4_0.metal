// Apple Silicon Metal Compute Kernel: Q4_0 Direct-FP32 GEMV (18 B / 32 weights, simdgroup width 32)
// Exact GGML Q4_0 layout: fp16 scale d (2 B) + 16 packed uint8 nibble bytes (low=0..15, high=16..31),
// dequantized as (int(q) - 8) * d.
// Threadgroup memory audit: 0 bytes (<= 32,768 bytes Apple Silicon cap).
// Dispatch: n_wg = (N + 3) / 4, threadgroups = (min(n_wg, 32768), (n_wg + 32767) / 32768, 1),
//           threadsPerThreadgroup = (128, 1, 1) (4 simdgroups x 32 lanes).

#include <metal_stdlib>
#include <metal_simdgroup>
using namespace metal;

struct GemvQ40Params {
    uint K;      // multiple of 32
    uint N;
    uint B;      // 1..8
    uint flags;  // bit 0: accumulate (+=)
};

inline void unpack_q4_0_4bytes(uint qw, thread float4& wl, thread float4& wh) {
    wl = float4(
        float(int(qw & 0x0Fu)         - 8),
        float(int((qw >> 8)  & 0x0Fu) - 8),
        float(int((qw >> 16) & 0x0Fu) - 8),
        float(int((qw >> 24) & 0x0Fu) - 8)
    );
    wh = float4(
        float(int((qw >> 4)  & 0x0Fu) - 8),
        float(int((qw >> 12) & 0x0Fu) - 8),
        float(int((qw >> 20) & 0x0Fu) - 8),
        float(int((qw >> 28) & 0x0Fu) - 8)
    );
}

kernel void gemv_q4_0(
    constant GemvQ40Params& pc [[buffer(0)]],
    const device ushort*    W  [[buffer(1)]],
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
    uint k4   = pc.K >> 2;

    const device ushort* w_row = W + ulong(row) * ulong(nb32) * 9ul;
    const device float4* X4    = (const device float4*)X;

    float acc[8];
    for (uint bi = 0u; bi < 8u; ++bi) acc[bi] = 0.0f;

    if (nb32 > 16u) {
        for (uint blk = lane; blk < nb32; blk += 32u) {
            uint bo = blk * 9u;
            float d = float(as_type<half>(w_row[bo]));
            uint xoff = blk * 8u;

            float4 wl0, wh0, wl1, wh1, wl2, wh2, wl3, wh3;
            unpack_q4_0_4bytes(uint(w_row[bo + 1u]) | (uint(w_row[bo + 2u]) << 16), wl0, wh0);
            unpack_q4_0_4bytes(uint(w_row[bo + 3u]) | (uint(w_row[bo + 4u]) << 16), wl1, wh1);
            unpack_q4_0_4bytes(uint(w_row[bo + 5u]) | (uint(w_row[bo + 6u]) << 16), wl2, wh2);
            unpack_q4_0_4bytes(uint(w_row[bo + 7u]) | (uint(w_row[bo + 8u]) << 16), wl3, wh3);

            for (uint bi = 0u; bi < B; ++bi) {
                uint xb = bi * k4 + xoff;
                float s = dot(wl0, X4[xb + 0u]) + dot(wh0, X4[xb + 4u])
                        + dot(wl1, X4[xb + 1u]) + dot(wh1, X4[xb + 5u])
                        + dot(wl2, X4[xb + 2u]) + dot(wh2, X4[xb + 6u])
                        + dot(wl3, X4[xb + 3u]) + dot(wh3, X4[xb + 7u]);
                acc[bi] += d * s;
            }
        }
    } else {
        // Small K (<= 512): split each 32-weight block across 2 lanes (16 weights/lane)
        uint blk0  = lane >> 1;
        uint halfB = lane & 1u;
        uint wOff  = 1u + halfB * 4u;
        uint jOff  = halfB * 2u;
        for (uint blk = blk0; blk < nb32; blk += 16u) {
            uint bo = blk * 9u;
            float d = float(as_type<half>(w_row[bo]));
            uint xoff = blk * 8u + jOff;

            float4 wl0, wh0, wl1, wh1;
            unpack_q4_0_4bytes(uint(w_row[bo + wOff + 0u]) | (uint(w_row[bo + wOff + 1u]) << 16), wl0, wh0);
            unpack_q4_0_4bytes(uint(w_row[bo + wOff + 2u]) | (uint(w_row[bo + wOff + 3u]) << 16), wl1, wh1);

            for (uint bi = 0u; bi < B; ++bi) {
                uint xb = bi * k4 + xoff;
                float s = dot(wl0, X4[xb + 0u]) + dot(wh0, X4[xb + 4u])
                        + dot(wl1, X4[xb + 1u]) + dot(wh1, X4[xb + 5u]);
                acc[bi] += d * s;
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
