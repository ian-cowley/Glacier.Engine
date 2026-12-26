// Apple Silicon Metal 4 Q5_0 GEMV & Tiled simdgroup_matrix GEMM Kernels
// Block layout (22 bytes = 11 uint16 per 32 elements):
//   u16[0]:     fp16 d
//   u16[1..2]:  uint32 qh (bit j = 5th bit of elem j in 0..15; bit j+16 = 5th bit of elem j+16)
//   u16[3..10]: uint8 qs[16] (low nibble = elem 0..15, high nibble = elem 16..31)
//
// 1. gemv_q5_0: 4 rows/simdgroup (16 rows/TG, 0 B TG mem), batch mapped to tgid.z (zero register spill!)
//    Dispatch: n_wg = (N + 15) / 16, gx = min(n_wg, 32768), gy = (n_wg + 32767) / 32768, gz = B,
//              threadsPerThreadgroup = (128, 1, 1).
// 2. gemm_q5_0: BM=32, BN=32, BK=128 tiled simdgroup_matrix<half, 8, 8> -> FP32 (for batch >= 16).
//    Threadgroup memory: sX[32*136](8,704 B) + sW[128*40](10,240 B) + sStage[4*64](1,024 B) = 19,968 B <= 32 KiB.
//    Dispatch: threadgroups = ((N + 31) / 32, (M + 31) / 32, 1), threadsPerThreadgroup = (128, 1, 1).

#include <metal_stdlib>
#include <metal_simdgroup>
#include <metal_simdgroup_matrix>
using namespace metal;

struct GemvQ50Params {
    uint K;      // multiple of 32
    uint N;      // output dim
    uint B;      // batch size (or M for gemm_q5_0)
    uint flags;  // bit 0: accumulate (+=)
};

constant uint kQ50StrideX = 136u;
constant uint kQ50StrideW =  40u;
constant uint kGemmQ50TgBytes =
    32u * kQ50StrideX * sizeof(half) +
    128u * kQ50StrideW * sizeof(half) +
    4u * 64u * sizeof(float);
static_assert(kGemmQ50TgBytes == 19968u && kGemmQ50TgBytes <= 32768u,
              "gemm_q5_0 exceeds 32 KiB threadgroup cap");

inline float dot_q5_0_block_f32(const device ushort* blk, const device float* xp) {
    float d = float(as_type<half>(blk[0]));
    uint qh = uint(blk[1]) | (uint(blk[2]) << 16u);
    float bs = 0.0f;
    #pragma unroll
    for (uint j = 0u; j < 8u; ++j) {
        uint hw  = uint(blk[3u + j]);
        uint b0  = hw & 0xFFu;
        uint b1  = hw >> 8u;
        uint el0 = j * 2u;
        uint el1 = el0 + 1u;
        float ql0 = float(int((b0 & 0x0Fu) | (((qh >> el0) & 1u) << 4u)) - 16);
        float qh0 = float(int((b0 >> 4u)   | (((qh >> (el0 + 16u)) & 1u) << 4u)) - 16);
        float ql1 = float(int((b1 & 0x0Fu) | (((qh >> el1) & 1u) << 4u)) - 16);
        float qh1 = float(int((b1 >> 4u)   | (((qh >> (el1 + 16u)) & 1u) << 4u)) - 16);
        bs = fma(ql0, xp[el0],       bs);
        bs = fma(qh0, xp[el0 + 16u], bs);
        bs = fma(ql1, xp[el1],       bs);
        bs = fma(qh1, xp[el1 + 16u], bs);
    }
    return d * bs;
}

kernel void gemv_q5_0(
    constant GemvQ50Params& pc [[buffer(0)]],
    const device ushort*    W  [[buffer(1)]],
    const device float*     X  [[buffer(2)]],
    device float*           Y  [[buffer(3)]],
    uint3 tgid                 [[threadgroup_position_in_grid]],
    uint  sg                   [[simdgroup_index_in_threadgroup]],
    uint  lane                 [[thread_index_in_simdgroup]])
{
    uint bi = tgid.z;
    if (bi >= pc.B) return;

    uint row0 = ((tgid.x + tgid.y * 32768u) * 4u + sg) * 4u;
    if (row0 >= pc.N) return;

    uint nb32 = pc.K >> 5u;
    ulong rowStride = ulong(nb32) * 11ul;
    const device float* Xb = X + ulong(bi) * ulong(pc.K);

    bool v1 = (row0 + 1u) < pc.N;
    bool v2 = (row0 + 2u) < pc.N;
    bool v3 = (row0 + 3u) < pc.N;

    const device ushort* w0 = W + ulong(row0) * rowStride;
    const device ushort* w1 = v1 ? (w0 + rowStride) : w0;
    const device ushort* w2 = v2 ? (w1 + rowStride) : w0;
    const device ushort* w3 = v3 ? (w2 + rowStride) : w0;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (uint blk = lane; blk < nb32; blk += 32u) {
        const device float* xp = Xb + ulong(blk * 32u);
        ulong bo = ulong(blk) * 11ul;
        a0 += dot_q5_0_block_f32(w0 + bo, xp);
        if (v1) a1 += dot_q5_0_block_f32(w1 + bo, xp);
        if (v2) a2 += dot_q5_0_block_f32(w2 + bo, xp);
        if (v3) a3 += dot_q5_0_block_f32(w3 + bo, xp);
    }

    float s0 = simd_sum(a0);
    float s1 = v1 ? simd_sum(a1) : 0.0f;
    float s2 = v2 ? simd_sum(a2) : 0.0f;
    float s3 = v3 ? simd_sum(a3) : 0.0f;

    if (lane == 0u) {
        ulong ybase = ulong(bi) * ulong(pc.N) + ulong(row0);
        if ((pc.flags & 1u) != 0u) {
            Y[ybase + 0u] += s0;
            if (v1) Y[ybase + 1u] += s1;
            if (v2) Y[ybase + 2u] += s2;
            if (v3) Y[ybase + 3u] += s3;
        } else {
            Y[ybase + 0u] = s0;
            if (v1) Y[ybase + 1u] = s1;
            if (v2) Y[ybase + 2u] = s2;
            if (v3) Y[ybase + 3u] = s3;
        }
    }
}

inline void store_q5_0_tile_edge(
    simdgroup_matrix<float, 8, 8> tile,
    threadgroup float*            sgStage,
    device float*                 Y,
    uint                          base_m,
    uint                          base_n,
    uint                          M,
    uint                          N,
    bool                          accum,
    uint                          lane)
{
    simdgroup_store(tile, sgStage, 8u);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = lane; i < 64u; i += 32u) {
        uint r = i >> 3u;
        uint c = i & 7u;
        uint gm = base_m + r;
        uint gn = base_n + c;
        if (gm < M && gn < N) {
            ulong yidx = ulong(gm) * ulong(N) + ulong(gn);
            if (accum) Y[yidx] += sgStage[i];
            else       Y[yidx]  = sgStage[i];
        }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
}

kernel void gemm_q5_0(
    constant GemvQ50Params& pc [[buffer(0)]],
    const device ushort*    W  [[buffer(1)]],
    const device float*     X  [[buffer(2)]],
    device float*           Y  [[buffer(3)]],
    uint3 tgid                 [[threadgroup_position_in_grid]],
    uint  t                    [[thread_index_in_threadgroup]],
    uint  sg                   [[simdgroup_index_in_threadgroup]],
    uint  lane                 [[thread_index_in_simdgroup]])
{
    threadgroup half  sX[32u  * kQ50StrideX];
    threadgroup half  sW[128u * kQ50StrideW];
    threadgroup float sStage[4u * 64u];

    uint n0   = tgid.x * 32u;
    uint m0   = tgid.y * 32u;
    uint nb32 = pc.K >> 5u;

    uint sg_m = (sg >> 1u) * 16u;
    uint sg_n = (sg & 1u)  * 16u;

    simdgroup_matrix<float, 8, 8> acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint r_idx = t >> 2u;
    uint b_sub = t & 3u;
    uint gm    = m0 + r_idx;
    uint gn    = n0 + r_idx;

    for (uint blk = 0u; blk < nb32; blk += 4u) {
        uint b_cur   = blk + b_sub;
        uint k_local = b_sub * 32u;

        uint s_xbase = r_idx * kQ50StrideX + k_local;
        if (gm < pc.B && b_cur < nb32) {
            const device float4* xp = (const device float4*)(X + ulong(gm) * ulong(pc.K) + ulong(b_cur * 32u));
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) {
                float4 v = xp[j];
                sX[s_xbase + j * 4u + 0u] = half(v.x);
                sX[s_xbase + j * 4u + 1u] = half(v.y);
                sX[s_xbase + j * 4u + 2u] = half(v.z);
                sX[s_xbase + j * 4u + 3u] = half(v.w);
            }
        } else {
            for (uint j = 0u; j < 32u; ++j) sX[s_xbase + j] = half(0.0h);
        }

        if (gn < pc.N && b_cur < nb32) {
            const device ushort* w_blk = W + (ulong(gn) * ulong(nb32) + ulong(b_cur)) * 11ul;
            half d  = as_type<half>(w_blk[0]);
            uint qh = uint(w_blk[1]) | (uint(w_blk[2]) << 16u);
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) {
                uint hw  = uint(w_blk[3u + j]);
                uint b0  = hw & 0xFFu;
                uint b1  = hw >> 8u;
                uint el0 = j * 2u;
                uint el1 = el0 + 1u;
                sW[(k_local + el0)       * kQ50StrideW + r_idx] = half(int((b0 & 0x0Fu) | (((qh >> el0) & 1u) << 4u)) - 16) * d;
                sW[(k_local + el0 + 16u) * kQ50StrideW + r_idx] = half(int((b0 >> 4u)   | (((qh >> (el0 + 16u)) & 1u) << 4u)) - 16) * d;
                sW[(k_local + el1)       * kQ50StrideW + r_idx] = half(int((b1 & 0x0Fu) | (((qh >> el1) & 1u) << 4u)) - 16) * d;
                sW[(k_local + el1 + 16u) * kQ50StrideW + r_idx] = half(int((b1 >> 4u)   | (((qh >> (el1 + 16u)) & 1u) << 4u)) - 16) * d;
            }
        } else {
            for (uint j = 0u; j < 32u; ++j) sW[(k_local + j) * kQ50StrideW + r_idx] = half(0.0h);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint ks = 0u; ks < 128u; ks += 8u) {
            simdgroup_matrix<half, 8, 8> a0, a1, b0, b1;
            simdgroup_load(a0, sX + (sg_m + 0u) * kQ50StrideX + ks, kQ50StrideX);
            simdgroup_load(a1, sX + (sg_m + 8u) * kQ50StrideX + ks, kQ50StrideX);
            simdgroup_load(b0, sW + ks * kQ50StrideW + (sg_n + 0u), kQ50StrideW);
            simdgroup_load(b1, sW + ks * kQ50StrideW + (sg_n + 8u), kQ50StrideW);

            simdgroup_multiply_accumulate(acc00, a0, b0, acc00);
            simdgroup_multiply_accumulate(acc01, a0, b1, acc01);
            simdgroup_multiply_accumulate(acc10, a1, b0, acc10);
            simdgroup_multiply_accumulate(acc11, a1, b1, acc11);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    bool accum = (pc.flags & 1u) != 0u;
    uint bm0 = m0 + sg_m;
    uint bm1 = bm0 + 8u;
    uint bn  = n0 + sg_n;
    if (!accum && (m0 + 32u) <= pc.B && (n0 + 32u) <= pc.N) {
        simdgroup_store(acc00, Y + ulong(bm0) * ulong(pc.N) + ulong(bn + 0u), pc.N);
        simdgroup_store(acc01, Y + ulong(bm0) * ulong(pc.N) + ulong(bn + 8u), pc.N);
        simdgroup_store(acc10, Y + ulong(bm1) * ulong(pc.N) + ulong(bn + 0u), pc.N);
        simdgroup_store(acc11, Y + ulong(bm1) * ulong(pc.N) + ulong(bn + 8u), pc.N);
    } else {
        threadgroup float* sgStage = sStage + sg * 64u;
        store_q5_0_tile_edge(acc00, sgStage, Y, bm0, bn + 0u, pc.B, pc.N, accum, lane);
        store_q5_0_tile_edge(acc01, sgStage, Y, bm0, bn + 8u, pc.B, pc.N, accum, lane);
        store_q5_0_tile_edge(acc10, sgStage, Y, bm1, bn + 0u, pc.B, pc.N, accum, lane);
        store_q5_0_tile_edge(acc11, sgStage, Y, bm1, bn + 8u, pc.B, pc.N, accum, lane);
    }
}
