// Apple Silicon Metal 4 Tiled Batched Prefill GEMM for Q4_0 weights using simdgroup_matrix<half, 8, 8> -> FP32
// Tile: BM=32, BN=32, BK=128 (4 contiguous Q4_0 blocks/row = 72 B/row loaded by 4 adjacent threads -> 4x fewer barriers & coalesced cache lines!).
// Uses padded strides (STRIDE_X=136, STRIDE_W=40 halfs) to eliminate 32-way threadgroup memory bank conflicts.
// Threadgroup memory audit:
//   - gemm_q4_0: sX[32*136](8,704 B) + sW[128*40](10,240 B) + sStage[4*64](1,024 B) = 19,968 B (19.5 KiB <= 32 KiB cap)
// Dispatch: threadgroups = ((N + 31) / 32, (M + 31) / 32, 1), threadsPerThreadgroup = (128, 1, 1).

#include <metal_stdlib>
#include <metal_simdgroup>
#include <metal_simdgroup_matrix>
using namespace metal;

struct GemmQ40Params {
    uint K;      // multiple of 32
    uint N;      // output dim
    uint M;      // batch size
    uint flags;  // bit 0: accumulate (+=)
};

constant uint kStrideX = 136u; // 128 + 8 halfs eliminates bank conflicts
constant uint kStrideW =  40u; //  32 + 8 halfs eliminates bank conflicts
constant uint kGemmQ40TgBytes = 32u * kStrideX * sizeof(half) + 128u * kStrideW * sizeof(half) + 4u * 64u * sizeof(float);
static_assert(kGemmQ40TgBytes == 19968u && kGemmQ40TgBytes <= 32768u, "gemm_q4_0 exceeds 32 KiB threadgroup cap");

inline void store_tile_8x8_edge(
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

kernel void gemm_q4_0(
    constant GemmQ40Params& pc [[buffer(0)]],
    const device ushort*    W  [[buffer(1)]],
    const device float*     X  [[buffer(2)]],
    device float*           Y  [[buffer(3)]],
    uint3 tgid                 [[threadgroup_position_in_grid]],
    uint  t                    [[thread_index_in_threadgroup]],
    uint  sg                   [[simdgroup_index_in_threadgroup]],
    uint  lane                 [[thread_index_in_simdgroup]])
{
    threadgroup half  sX[32  * kStrideX]; // [BM=32,  BK=128] padded stride 136
    threadgroup half  sW[128 * kStrideW]; // [BK=128, BN=32]  padded stride 40
    threadgroup float sStage[4 * 64];     // 4 simdgroups x 8x8 scratch for edge/accum tiles

    uint n0   = tgid.x * 32u;
    uint m0   = tgid.y * 32u;
    uint nb32 = pc.K >> 5;

    uint sg_m = (sg >> 1u) * 16u; // 0 or 16
    uint sg_n = (sg & 1u)  * 16u; // 0 or 16

    simdgroup_matrix<float, 8, 8> acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    // 128 threads = 32 rows x 4 contiguous Q4_0 blocks (72 B/row coalesced across 4 adjacent lanes!)
    uint r_idx = t >> 2u;  // 0..31
    uint b_sub = t & 3u;   // 0..3 (block offset within BK=128)
    uint gm    = m0 + r_idx;
    uint gn    = n0 + r_idx;

    for (uint blk = 0u; blk < nb32; blk += 4u) {
        uint b_cur   = blk + b_sub;
        uint k_local = b_sub * 32u;

        // 1. Load 32 floats of X [gm, b_cur*32 .. b_cur*32+31] into sX[r_idx, k_local .. +31]
        uint s_xbase = r_idx * kStrideX + k_local;
        if (gm < pc.M && b_cur < nb32) {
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

        // 2. Dequantize 1 full Q4_0 block (32 weights) of W [gn, b_cur] into sW[k_local..+31, r_idx]
        if (gn < pc.N && b_cur < nb32) {
            const device ushort* w_blk = W + (ulong(gn) * ulong(nb32) + ulong(b_cur)) * 9ul;
            half d = as_type<half>(w_blk[0]);
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                uint qw = uint(w_blk[1u + j * 2u]) | (uint(w_blk[2u + j * 2u]) << 16);
                uint kl = k_local + j * 4u;
                uint kh = kl + 16u;
                sW[(kl + 0u) * kStrideW + r_idx] = half(int(qw & 0x0Fu)         - 8) * d;
                sW[(kl + 1u) * kStrideW + r_idx] = half(int((qw >> 8)  & 0x0Fu) - 8) * d;
                sW[(kl + 2u) * kStrideW + r_idx] = half(int((qw >> 16) & 0x0Fu) - 8) * d;
                sW[(kl + 3u) * kStrideW + r_idx] = half(int((qw >> 24) & 0x0Fu) - 8) * d;
                sW[(kh + 0u) * kStrideW + r_idx] = half(int((qw >> 4)  & 0x0Fu) - 8) * d;
                sW[(kh + 1u) * kStrideW + r_idx] = half(int((qw >> 12) & 0x0Fu) - 8) * d;
                sW[(kh + 2u) * kStrideW + r_idx] = half(int((qw >> 20) & 0x0Fu) - 8) * d;
                sW[(kh + 3u) * kStrideW + r_idx] = half(int((qw >> 28) & 0x0Fu) - 8) * d;
            }
        } else {
            for (uint j = 0u; j < 32u; ++j) sW[(k_local + j) * kStrideW + r_idx] = half(0.0h);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 3. Hardware simdgroup_matrix multiply-accumulate across BK=128 in 16 steps of 8
        #pragma unroll
        for (uint ks = 0u; ks < 128u; ks += 8u) {
            simdgroup_matrix<half, 8, 8> a0, a1, b0, b1;
            simdgroup_load(a0, sX + (sg_m + 0u) * kStrideX + ks, kStrideX);
            simdgroup_load(a1, sX + (sg_m + 8u) * kStrideX + ks, kStrideX);
            simdgroup_load(b0, sW + ks * kStrideW + (sg_n + 0u), kStrideW);
            simdgroup_load(b1, sW + ks * kStrideW + (sg_n + 8u), kStrideW);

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
    if (!accum && (m0 + 32u) <= pc.M && (n0 + 32u) <= pc.N) {
        simdgroup_store(acc00, Y + ulong(bm0) * ulong(pc.N) + ulong(bn + 0u), pc.N);
        simdgroup_store(acc01, Y + ulong(bm0) * ulong(pc.N) + ulong(bn + 8u), pc.N);
        simdgroup_store(acc10, Y + ulong(bm1) * ulong(pc.N) + ulong(bn + 0u), pc.N);
        simdgroup_store(acc11, Y + ulong(bm1) * ulong(pc.N) + ulong(bn + 8u), pc.N);
    } else {
        threadgroup float* sgStage = sStage + sg * 64u;
        store_tile_8x8_edge(acc00, sgStage, Y, bm0, bn + 0u, pc.M, pc.N, accum, lane);
        store_tile_8x8_edge(acc01, sgStage, Y, bm0, bn + 8u, pc.M, pc.N, accum, lane);
        store_tile_8x8_edge(acc10, sgStage, Y, bm1, bn + 0u, pc.M, pc.N, accum, lane);
        store_tile_8x8_edge(acc11, sgStage, Y, bm1, bn + 8u, pc.M, pc.N, accum, lane);
    }
}
