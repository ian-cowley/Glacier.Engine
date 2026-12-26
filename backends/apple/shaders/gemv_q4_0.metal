// Apple Silicon Metal Compute Kernel: Q4_0 Shift-Free 4-Row/Simdgroup GEMV (18 B / 32 weights)
// Uses 2 lanes/block (16 blocks/step) + shift-free masked nibble dot product (1, 1/16, 1/256, 1/4096 pre-scaled X)
// across 4 output rows per simdgroup (16 rows/TG) with batch mapped to tgid.z (zero register spill for any B!).
// Threadgroup memory audit: 0 bytes (<= 32,768 bytes Apple Silicon cap).
// Dispatch: n_wg = (N + 15) / 16, threadgroups = (min(n_wg, 32768), (n_wg + 32767) / 32768, B),
//           threadsPerThreadgroup = (128, 1, 1) (4 simdgroups x 32 lanes, 4 rows/simdgroup = 16 rows/TG).

#include <metal_stdlib>
#include <metal_simdgroup>
using namespace metal;

struct GemvQ40Params {
    uint K;      // multiple of 32
    uint N;
    uint B;      // batch size (mapped via tgid.z)
    uint flags;  // bit 0: accumulate (+=)
};

inline float q4_0_halfblk_dot_noshift(const device ushort* blk, float sumy, thread const float* yl, uint qs_off) {
    float d = float(as_type<half>(blk[0]));
    const device ushort* qs = blk + 1u + qs_off;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    #pragma unroll
    for (uint i = 0u; i < 4u; ++i) {
        ushort q = qs[i];
        a0 += yl[i * 2u + 0u] * float(q & 0x000Fu);
        a1 += yl[i * 2u + 1u] * float(q & 0x0F00u);
        a2 += yl[i * 2u + 8u] * float(q & 0x00F0u);
        a3 += yl[i * 2u + 9u] * float(q & 0xF000u);
    }
    return d * (fma(sumy, -8.0f, (a0 + a1) + (a2 + a3)));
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
    uint row0 = (tgid.x + tgid.y * 32768u) * 16u + sg * 4u;
    uint bi   = tgid.z;
    if (row0 >= pc.N || bi >= pc.B) return;

    uint nb32 = pc.K >> 5;
    ulong row_stride = ulong(nb32) * 9ul;

    bool has1 = (row0 + 1u) < pc.N;
    bool has2 = (row0 + 2u) < pc.N;
    bool has3 = (row0 + 3u) < pc.N;

    const device ushort* w0 = W + ulong(row0) * row_stride;
    const device ushort* w1 = has1 ? (w0 + row_stride) : w0;
    const device ushort* w2 = has2 ? (w1 + row_stride) : w0;
    const device ushort* w3 = has3 ? (w2 + row_stride) : w0;

    uint ix     = lane >> 1;          // 0..15 (block within 16-block stride)
    uint il     = (lane & 1u) * 8u;   // 0 or 8 (element offset within half-block)
    uint qs_off = (lane & 1u) * 4u;   // 0 or 4 (ushort offset within 8-ushort qs)

    const device float* yb = X + ulong(bi) * ulong(pc.K) + ulong(ix * 32u + il);

    float sumf0 = 0.0f, sumf1 = 0.0f, sumf2 = 0.0f, sumf3 = 0.0f;
    float yl[16];

    for (uint ib = ix; ib < nb32; ib += 16u) {
        float sumy0 = 0.0f, sumy1 = 0.0f;
        #pragma unroll
        for (uint i = 0u; i < 8u; i += 2u) {
            float y_l0 = yb[i +  0u];
            float y_l1 = yb[i +  1u];
            float y_h0 = yb[i + 16u];
            float y_h1 = yb[i + 17u];
            sumy0 += y_l0 + y_l1;
            sumy1 += y_h0 + y_h1;
            yl[i + 0u] = y_l0;
            yl[i + 1u] = y_l1 * (1.0f / 256.0f);
            yl[i + 8u] = y_h0 * (1.0f / 16.0f);
            yl[i + 9u] = y_h1 * (1.0f / 4096.0f);
        }
        float sumy = sumy0 + sumy1;
        ulong bo = ulong(ib) * 9ul;
        sumf0 += q4_0_halfblk_dot_noshift(w0 + bo, sumy, yl, qs_off);
        if (has1) sumf1 += q4_0_halfblk_dot_noshift(w1 + bo, sumy, yl, qs_off);
        if (has2) sumf2 += q4_0_halfblk_dot_noshift(w2 + bo, sumy, yl, qs_off);
        if (has3) sumf3 += q4_0_halfblk_dot_noshift(w3 + bo, sumy, yl, qs_off);
        yb += 32u * 16u;
    }

    float r0 = simd_sum(sumf0);
    float r1 = has1 ? simd_sum(sumf1) : 0.0f;
    float r2 = has2 ? simd_sum(sumf2) : 0.0f;
    float r3 = has3 ? simd_sum(sumf3) : 0.0f;

    if (lane == 0u) {
        ulong y0 = ulong(bi) * ulong(pc.N) + ulong(row0);
        if ((pc.flags & 1u) != 0u) {
            Y[y0 + 0ul] += r0;
            if (has1) Y[y0 + 1ul] += r1;
            if (has2) Y[y0 + 2ul] += r2;
            if (has3) Y[y0 + 3ul] += r3;
        } else {
            Y[y0 + 0ul] = r0;
            if (has1) Y[y0 + 1ul] = r1;
            if (has2) Y[y0 + 2ul] = r2;
            if (has3) Y[y0 + 3ul] = r3;
        }
    }
}
