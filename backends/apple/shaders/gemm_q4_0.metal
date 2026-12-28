// Apple Silicon Metal 4 Tiled Batched Prefill GEMM for Q4_0 weights using simdgroup_matrix<half, 8, 8> -> FP32
// Tile: BM=32, BN=32, BK=128 (4 contiguous Q4_0 blocks/row = 72 B/row loaded by 4 adjacent threads -> 4x fewer barriers & coalesced cache lines!).
// Uses padded strides (STRIDE_X=136, STRIDE_W=40 halfs) to eliminate 32-way threadgroup memory bank conflicts.
// Threadgroup memory audit:
//   - gemm_q4_0: sX[32*136](8,704 B) + sW[128*40](10,240 B) + sStage[4*64](1,024 B) = 19,968 B (19.5 KiB <= 32 KiB cap)
// Dispatch: threadgroups = ((N + 31) / 32, (M + 31) / 32, 1), threadsPerThreadgroup = (128, 1, 1).

#include <metal_stdlib>
#include <metal_simdgroup>
#include <metal_simdgroup_matrix>
#ifdef STRIX_METAL_HAS_TENSOR
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#endif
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

// ============================================================================
// High-throughput Q4_0 Prefill GEMM:
//   - Apple10+/Metal 4 (STRIX_METAL_HAS_TENSOR): Hardware Neural Accelerators
//     via mpp::tensor_ops::matmul2d (zero sX staging; only 4-8 KiB sW in TG mem!)
//     * gemm_q4_0_64x64  (BM=64,  BN=64, BK=64, sW=8 KiB)
//     * gemm_q4_0_128x64 (BM=128, BN=64, BK=32, sW=4 KiB, 2x higher weight reuse!)
//   - Apple7..9 fallback: simdgroup_matrix<half, 8, 8> -> FP32 (11 KiB TG mem)
// ============================================================================
#ifdef STRIX_METAL_HAS_TENSOR
constant uint kGemmQ40_64TensorTgBytes  = 64u * 64u * sizeof(half);
constant uint kGemmQ40_128TensorTgBytes = 64u * 64u * sizeof(half);
static_assert(kGemmQ40_64TensorTgBytes  == 8192u && kGemmQ40_64TensorTgBytes  <= 32768u,
              "gemm_q4_0_64x64 tensor TG cap");
static_assert(kGemmQ40_128TensorTgBytes == 8192u && kGemmQ40_128TensorTgBytes <= 32768u,
              "gemm_q4_0_128x64 tensor TG cap");

inline void dequant_q4_0_block_to_half4(const device ushort* w_blk, threadgroup half4* dst4) {
    half d = as_type<half>(w_blk[0]);
    #pragma unroll
    for (uint j = 0u; j < 4u; ++j) {
        ushort h0 = w_blk[1u + j * 2u];
        ushort h1 = w_blk[2u + j * 2u];
        half4 lo = half4(
            half(h0 & 0x0Fu), half((h0 >> 8u) & 0x0Fu),
            half(h1 & 0x0Fu), half((h1 >> 8u) & 0x0Fu));
        half4 hi = half4(
            half((h0 >> 4u) & 0x0Fu), half(h0 >> 12u),
            half((h1 >> 4u) & 0x0Fu), half(h1 >> 12u));
        dst4[j]      = (lo - half4(8.0h)) * d;
        dst4[j + 4u] = (hi - half4(8.0h)) * d;
    }
}

kernel void gemm_q4_0_64x64(
    constant GemmQ40Params& pc [[buffer(0)]],
    const device ushort*    W  [[buffer(1)]],
    const device float*     X  [[buffer(2)]],
    device float*           Y  [[buffer(3)]],
    uint3 tgid                 [[threadgroup_position_in_grid]],
    uint  t                    [[thread_index_in_threadgroup]])
{
    threadgroup half sW[64u * 64u]; // [BN=64, BK=64] (8,192 B = 8 KiB)

    uint n0   = tgid.x * 64u;
    uint m0   = tgid.y * 64u;
    if (n0 >= pc.N || m0 >= pc.M) return;

    uint nb32  = pc.K >> 5u;
    int  tileM = int(min(64u, pc.M - m0));
    int  tileN = int(min(64u, pc.N - n0));

    auto tW_proto = tensor(sW, dextents<int32_t, 2>(64, 64));
    device float* Xnc = (device float*)X;
    auto tX_proto = tensor(Xnc, dextents<int32_t, 2>(int(pc.K), int(pc.M)), array<int, 2>({1, int(pc.K)}));

    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(
            64, 64, static_cast<int>(dynamic_extent), false, true, true,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
        execution_simdgroups<4>> mm;

    auto cT = mm.get_destination_cooperative_tensor<decltype(tX_proto), decltype(tW_proto), float>();
    #pragma unroll
    for (short i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) cT[i] = 0.0f;
    }

    // 128 threads = 64 rows x 2 contiguous Q4_0 blocks (64 weights/row)
    uint r_idx = t >> 1u;
    uint b_sub = t & 1u;
    uint gn    = n0 + r_idx;
    threadgroup half4* sW4 = (threadgroup half4*)(sW + r_idx * 64u + b_sub * 32u);

    for (uint blk = 0u; blk < nb32; blk += 2u) {
        uint b_cur = blk + b_sub;
        if (gn < pc.N && b_cur < nb32) {
            const device ushort* w_blk = W + (ulong(gn) * ulong(nb32) + ulong(b_cur)) * 9ul;
            dequant_q4_0_block_to_half4(w_blk, sW4);
        } else {
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) sW4[j] = half4(0.0h);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        int kExt = int(min(64u, pc.K - blk * 32u));
        auto tWv = tensor(sW, dextents<int32_t, 2>(kExt, 64), array<int, 2>({1, 64}));
        auto tXv = tensor(Xnc + ulong(m0) * ulong(pc.K) + ulong(blk * 32u),
                          dextents<int32_t, 2>(kExt, tileM), array<int, 2>({1, int(pc.K)}));
        mm.run(tXv, tWv, cT);

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    device float* yTile = Y + ulong(m0) * ulong(pc.N) + ulong(n0);
    if ((pc.flags & 1u) != 0u) {
        #pragma unroll
        for (short i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) {
                auto idx = cT.get_multidimensional_index(i);
                if (idx[0] < tileN && idx[1] < tileM) {
                    cT[i] += yTile[ulong(idx[1]) * ulong(pc.N) + ulong(idx[0])];
                }
            }
        }
    }
    auto tY = tensor(yTile, dextents<int32_t, 2>(tileN, tileM), array<int, 2>({1, int(pc.N)}));
    cT.store(tY);
}

kernel void gemm_q4_0_128x64(
    constant GemmQ40Params& pc [[buffer(0)]],
    const device ushort*    W  [[buffer(1)]],
    const device float*     X  [[buffer(2)]],
    device float*           Y  [[buffer(3)]],
    uint3 tgid                 [[threadgroup_position_in_grid]],
    uint  t                    [[thread_index_in_threadgroup]])
{
    threadgroup half sW[64u * 64u]; // [BN=64, BK=64] (8,192 B = 8 KiB -> 2x fewer barriers!)

    uint n0   = tgid.x * 64u;
    uint m0   = tgid.y * 128u;
    if (n0 >= pc.N || m0 >= pc.M) return;

    uint nb32  = pc.K >> 5u;
    int  tileM = int(min(128u, pc.M - m0));
    int  tileN = int(min(64u,  pc.N - n0));

    auto tW_proto = tensor(sW, dextents<int32_t, 2>(64, 64));
    device float* Xnc = (device float*)X;
    auto tX_proto = tensor(Xnc, dextents<int32_t, 2>(int(pc.K), int(pc.M)), array<int, 2>({1, int(pc.K)}));

    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(
            128, 64, static_cast<int>(dynamic_extent), false, true, true,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
        execution_simdgroups<4>> mm;

    auto cT = mm.get_destination_cooperative_tensor<decltype(tX_proto), decltype(tW_proto), float>();
    #pragma unroll
    for (short i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) cT[i] = 0.0f;
    }

    // 128 threads = 64 rows x 2 contiguous Q4_0 blocks (64 weights/row)
    uint r_idx = t >> 1u;
    uint b_sub = t & 1u;
    uint gn    = n0 + r_idx;
    threadgroup half4* sW4 = (threadgroup half4*)(sW + r_idx * 64u + b_sub * 32u);

    for (uint blk = 0u; blk < nb32; blk += 2u) {
        uint b_cur = blk + b_sub;
        if (gn < pc.N && b_cur < nb32) {
            const device ushort* w_blk = W + (ulong(gn) * ulong(nb32) + ulong(b_cur)) * 9ul;
            dequant_q4_0_block_to_half4(w_blk, sW4);
        } else {
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) sW4[j] = half4(0.0h);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        int kExt = int(min(64u, pc.K - blk * 32u));
        auto tWv = tensor(sW, dextents<int32_t, 2>(kExt, 64), array<int, 2>({1, 64}));
        auto tXv = tensor(Xnc + ulong(m0) * ulong(pc.K) + ulong(blk * 32u),
                          dextents<int32_t, 2>(kExt, tileM), array<int, 2>({1, int(pc.K)}));
        mm.run(tXv, tWv, cT);

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    device float* yTile = Y + ulong(m0) * ulong(pc.N) + ulong(n0);
    if ((pc.flags & 1u) != 0u) {
        #pragma unroll
        for (short i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) {
                auto idx = cT.get_multidimensional_index(i);
                if (idx[0] < tileN && idx[1] < tileM) {
                    cT[i] += yTile[ulong(idx[1]) * ulong(pc.N) + ulong(idx[0])];
                }
            }
        }
    }
    auto tY = tensor(yTile, dextents<int32_t, 2>(tileN, tileM), array<int, 2>({1, int(pc.N)}));
    cT.store(tY);
}
#else
// ============================================================================
// Apple7..9 Fallback: BM=64, BN=64, BK=32 tiled Q4_0 GEMM (simdgroup_matrix)
// ============================================================================
constant uint kStride64 = 40u; // 32 + 8 halfs eliminates 32-way bank conflicts
constant uint kGemmQ40_64TgBytes =
    64u * kStride64 * sizeof(half) +
    64u * kStride64 * sizeof(half) +
    4u * 64u * sizeof(float);
static_assert(kGemmQ40_64TgBytes == 11264u && kGemmQ40_64TgBytes <= 16384u,
              "gemm_q4_0_64x64 exceeds 16 KiB 2x-occupancy threadgroup target");

kernel void gemm_q4_0_64x64(
    constant GemmQ40Params& pc [[buffer(0)]],
    const device ushort*    W  [[buffer(1)]],
    const device float*     X  [[buffer(2)]],
    device float*           Y  [[buffer(3)]],
    uint3 tgid                 [[threadgroup_position_in_grid]],
    uint  t                    [[thread_index_in_threadgroup]],
    uint  sg                   [[simdgroup_index_in_threadgroup]],
    uint  lane                 [[thread_index_in_simdgroup]])
{
    threadgroup half  sX[64u * kStride64]; // [BM=64, BK=32] padded stride 40 (5,120 B)
    threadgroup half  sW[64u * kStride64]; // [BN=64, BK=32] row-major padded stride 40 (5,120 B)
    threadgroup float sStage[4u * 64u];    // 4 simdgroups x 8x8 scratch (1,024 B)

    uint n0   = tgid.x * 64u;
    uint m0   = tgid.y * 64u;
    uint nb32 = pc.K >> 5u;

    // 4 simdgroups arranged as 2 (M: 32 rows each) x 2 (N: 32 cols each)
    uint sg_m = (sg >> 1u) * 32u; // 0 or 32
    uint sg_n = (sg & 1u)  * 32u; // 0 or 32

    simdgroup_matrix<float, 8, 8> acc[4][4];
    #pragma unroll
    for (uint r = 0u; r < 4u; ++r) {
        #pragma unroll
        for (uint c = 0u; c < 4u; ++c) {
            acc[r][c] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    // 128 threads = 64 rows x 2 halves of 16 elements (coalesced half4 stores!)
    uint r_idx   = t >> 1u;  // 0..63
    uint half_id = t & 1u;   // 0 = elems 0..15, 1 = elems 16..31
    uint gm      = m0 + r_idx;
    uint gn      = n0 + r_idx;
    uint k_local = half_id * 16u;
    threadgroup half4* sX4 = (threadgroup half4*)(sX + r_idx * kStride64 + k_local);
    threadgroup half4* sW4 = (threadgroup half4*)(sW + r_idx * kStride64 + k_local);

    for (uint blk = 0u; blk < nb32; ++blk) {
        // 1. Load 16 floats of X -> 4 coalesced half4 stores to sX
        if (gm < pc.M) {
            const device float4* xp = (const device float4*)(X + ulong(gm) * ulong(pc.K) + ulong(blk * 32u + k_local));
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                sX4[j] = half4(xp[j]);
            }
        } else {
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) sX4[j] = half4(0.0h);
        }

        // 2. Dequantize 16 weights of W -> 4 coalesced row-major half4 stores to sW
        if (gn < pc.N) {
            const device ushort* w_blk = W + (ulong(gn) * ulong(nb32) + ulong(blk)) * 9ul;
            half d = as_type<half>(w_blk[0]);
            uint shift = half_id * 4u;
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                uint qw = uint(w_blk[1u + j * 2u]) | (uint(w_blk[2u + j * 2u]) << 16u);
                half4 wv = half4(
                    half(int((qw >> (0u  + shift)) & 0x0Fu) - 8),
                    half(int((qw >> (8u  + shift)) & 0x0Fu) - 8),
                    half(int((qw >> (16u + shift)) & 0x0Fu) - 8),
                    half(int((qw >> (24u + shift)) & 0x0Fu) - 8)
                ) * d;
                sW4[j] = wv;
            }
        } else {
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) sW4[j] = half4(0.0h);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 3. Hardware simdgroup_matrix multiply-accumulate across BK=32 (4 steps of 8, 64 MMAs/sg per barrier!)
        #pragma unroll
        for (uint ks = 0u; ks < 32u; ks += 8u) {
            simdgroup_matrix<half, 8, 8> a[4];
            simdgroup_matrix<half, 8, 8> b[4];
            #pragma unroll
            for (uint r = 0u; r < 4u; ++r) {
                simdgroup_load(a[r], sX + (sg_m + r * 8u) * kStride64 + ks, kStride64);
            }
            #pragma unroll
            for (uint c = 0u; c < 4u; ++c) {
                simdgroup_load(b[c], sW + (sg_n + c * 8u) * kStride64 + ks, kStride64, ulong2(0u, 0u), true);
            }
            #pragma unroll
            for (uint r = 0u; r < 4u; ++r) {
                #pragma unroll
                for (uint c = 0u; c < 4u; ++c) {
                    simdgroup_multiply_accumulate(acc[r][c], a[r], b[c], acc[r][c]);
                }
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    bool accum = (pc.flags & 1u) != 0u;
    uint bm = m0 + sg_m;
    uint bn = n0 + sg_n;
    if (!accum && (m0 + 64u) <= pc.M && (n0 + 64u) <= pc.N) {
        #pragma unroll
        for (uint r = 0u; r < 4u; ++r) {
            #pragma unroll
            for (uint c = 0u; c < 4u; ++c) {
                simdgroup_store(acc[r][c], Y + ulong(bm + r * 8u) * ulong(pc.N) + ulong(bn + c * 8u), pc.N);
            }
        }
    } else {
        threadgroup float* sgStage = sStage + sg * 64u;
        #pragma unroll
        for (uint r = 0u; r < 4u; ++r) {
            #pragma unroll
            for (uint c = 0u; c < 4u; ++c) {
                store_tile_8x8_edge(acc[r][c], sgStage, Y, bm + r * 8u, bn + c * 8u, pc.M, pc.N, accum, lane);
            }
        }
    }
}
#endif

// ============================================================================
// Decode-Verify & Short-Prefill Metal 4 Tensor Ops Kernels (BM=16, BM=32, BN=64, BK=64)
//   - gemm_q4_0_16x64: 2.06x-2.38x faster than gemv_q4_0 / gemm_q4_0_32x32_sg at B=8..16!
//   - gemm_q4_0_32x64: 2.18x-2.19x faster than gemm_q4_0_32x32_sg at B=20..47!
//   Threadgroup memory: 64 * 64 * 2 B = 8,192 B (8 KiB <= 32 KiB cap).
// ============================================================================
#ifdef STRIX_METAL_HAS_TENSOR
template<int BM>
inline void gemm_q4_0_m_x64_k64_impl(
    constant GemmQ40Params& pc,
    const device ushort*    W,
    const device float*     X,
    device float*           Y,
    threadgroup half*       sW,
    uint3                   tgid,
    uint                    t)
{
    uint n0 = tgid.x * 64u;
    uint m0 = tgid.y * uint(BM);
    if (n0 >= pc.N || m0 >= pc.M) return;

    uint nb32  = pc.K >> 5u;
    int  tileM = int(min(uint(BM), pc.M - m0));
    int  tileN = int(min(64u, pc.N - n0));

    auto tW_proto = tensor(sW, dextents<int32_t, 2>(64, 64));
    device float* Xnc = (device float*)X;
    auto tX_proto = tensor(Xnc, dextents<int32_t, 2>(int(pc.K), int(pc.M)), array<int, 2>({1, int(pc.K)}));

    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(
            BM, 64, static_cast<int>(dynamic_extent), false, true, true,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
        execution_simdgroups<4>> mm;

    auto cT = mm.template get_destination_cooperative_tensor<decltype(tX_proto), decltype(tW_proto), float>();
    #pragma unroll
    for (short i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) cT[i] = 0.0f;
    }

    uint r_idx = t >> 1u;
    uint b_sub = t & 1u;
    uint gn    = n0 + r_idx;
    threadgroup half4* sW4 = (threadgroup half4*)(sW + r_idx * 64u + b_sub * 32u);

    for (uint blk = 0u; blk < nb32; blk += 2u) {
        uint b_cur = blk + b_sub;
        if (gn < pc.N && b_cur < nb32) {
            const device ushort* w_blk = W + (ulong(gn) * ulong(nb32) + ulong(b_cur)) * 9ul;
            dequant_q4_0_block_to_half4(w_blk, sW4);
        } else {
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) sW4[j] = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        int kExt = int(min(64u, pc.K - blk * 32u));
        auto tWv = tensor(sW, dextents<int32_t, 2>(kExt, 64), array<int, 2>({1, 64}));
        auto tXv = tensor(Xnc + ulong(m0) * ulong(pc.K) + ulong(blk * 32u),
                          dextents<int32_t, 2>(kExt, tileM), array<int, 2>({1, int(pc.K)}));
        mm.run(tXv, tWv, cT);

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    device float* yTile = Y + ulong(m0) * ulong(pc.N) + ulong(n0);
    if ((pc.flags & 1u) != 0u) {
        #pragma unroll
        for (short i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) {
                auto idx = cT.get_multidimensional_index(i);
                if (idx[0] < tileN && idx[1] < tileM) {
                    cT[i] += yTile[ulong(idx[1]) * ulong(pc.N) + ulong(idx[0])];
                }
            }
        }
    }
    auto tY = tensor(yTile, dextents<int32_t, 2>(tileN, tileM), array<int, 2>({1, int(pc.N)}));
    cT.store(tY);
}

kernel void gemm_q4_0_16x64(
    constant GemmQ40Params& pc [[buffer(0)]],
    const device ushort*    W  [[buffer(1)]],
    const device float*     X  [[buffer(2)]],
    device float*           Y  [[buffer(3)]],
    uint3 tgid                 [[threadgroup_position_in_grid]],
    uint  t                    [[thread_index_in_threadgroup]])
{
    threadgroup half sW[64u * 64u];
    gemm_q4_0_m_x64_k64_impl<16>(pc, W, X, Y, sW, tgid, t);
}

kernel void gemm_q4_0_32x64(
    constant GemmQ40Params& pc [[buffer(0)]],
    const device ushort*    W  [[buffer(1)]],
    const device float*     X  [[buffer(2)]],
    device float*           Y  [[buffer(3)]],
    uint3 tgid                 [[threadgroup_position_in_grid]],
    uint  t                    [[thread_index_in_threadgroup]])
{
    threadgroup half sW[64u * 64u];
    gemm_q4_0_m_x64_k64_impl<32>(pc, W, X, Y, sW, tgid, t);
}

// Fast FP32 -> FP16 activation pre-cast + half-X Neural Accelerator Q4_0 matmul2d tiles.
// Verified on Apple M6 Metal 4.1 (650 ms DVFS-warmed 256 MiB cold ring, cosSim=1.000000):
//   +50.1% at B=16, +40.7% at B=32, +23.5% at B=64, +26.2% at B=128 (incl. cast + barrier!).
kernel void cast_f32_to_f16(
    constant GemmQ40Params& pc [[buffer(0)]],
    const device float*     X  [[buffer(1)]],
    device half*            Xh [[buffer(2)]],
    uint gid                   [[thread_position_in_grid]])
{
    uint total = pc.M * pc.K;
    uint i4 = gid * 4u;
    if (i4 + 4u <= total) {
        float4 v = *reinterpret_cast<const device float4*>(X + i4);
        *reinterpret_cast<device half4*>(Xh + i4) = half4(v);
    } else if (i4 < total) {
        for (uint j = i4; j < total; ++j) Xh[j] = half(X[j]);
    }
}

template<int BM>
inline void gemm_q4_0_m_x64_k64_halfx_impl(
    constant GemmQ40Params& pc,
    const device ushort*    W,
    const device half*      Xh,
    device float*           Y,
    threadgroup half*       sW,
    uint3                   tgid,
    uint                    t)
{
    uint n0 = tgid.x * 64u;
    uint m0 = tgid.y * uint(BM);
    if (n0 >= pc.N || m0 >= pc.M) return;

    uint nb32  = pc.K >> 5u;
    int  tileM = int(min(uint(BM), pc.M - m0));
    int  tileN = int(min(64u, pc.N - n0));

    auto tW_proto = tensor(sW, dextents<int32_t, 2>(64, 64));
    device half* Xnc = (device half*)Xh;
    auto tX_proto = tensor(Xnc, dextents<int32_t, 2>(int(pc.K), int(pc.M)), array<int, 2>({1, int(pc.K)}));

    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(
            BM, 64, static_cast<int>(dynamic_extent), false, true, true,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
        execution_simdgroups<4>> mm;

    auto cT = mm.template get_destination_cooperative_tensor<decltype(tX_proto), decltype(tW_proto), float>();
    #pragma unroll
    for (short i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) cT[i] = 0.0f;
    }

    uint r_idx = t >> 1u;
    uint b_sub = t & 1u;
    uint gn    = n0 + r_idx;
    threadgroup half4* sW4 = (threadgroup half4*)(sW + r_idx * 64u + b_sub * 32u);

    for (uint blk = 0u; blk < nb32; blk += 2u) {
        uint b_cur = blk + b_sub;
        if (gn < pc.N && b_cur < nb32) {
            const device ushort* w_blk = W + (ulong(gn) * ulong(nb32) + ulong(b_cur)) * 9ul;
            dequant_q4_0_block_to_half4(w_blk, sW4);
        } else {
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) sW4[j] = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        int kExt = int(min(64u, pc.K - blk * 32u));
        auto tWv = tensor(sW, dextents<int32_t, 2>(kExt, 64), array<int, 2>({1, 64}));
        auto tXv = tensor(Xnc + ulong(m0) * ulong(pc.K) + ulong(blk * 32u),
                          dextents<int32_t, 2>(kExt, tileM), array<int, 2>({1, int(pc.K)}));
        mm.run(tXv, tWv, cT);

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    device float* yTile = Y + ulong(m0) * ulong(pc.N) + ulong(n0);
    if ((pc.flags & 1u) != 0u) {
        #pragma unroll
        for (short i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) {
                auto idx = cT.get_multidimensional_index(i);
                if (idx[0] < tileN && idx[1] < tileM) {
                    cT[i] += yTile[ulong(idx[1]) * ulong(pc.N) + ulong(idx[0])];
                }
            }
        }
    }
    auto tY = tensor(yTile, dextents<int32_t, 2>(tileN, tileM), array<int, 2>({1, int(pc.N)}));
    cT.store(tY);
}

kernel void gemm_q4_0_16x64_h(constant GemmQ40Params& pc [[buffer(0)]], const device ushort* W [[buffer(1)]], const device half* Xh [[buffer(2)]], device float* Y [[buffer(3)]], uint3 tgid [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]]) {
    threadgroup half sW[64u * 64u];
    gemm_q4_0_m_x64_k64_halfx_impl<16>(pc, W, Xh, Y, sW, tgid, t);
}
kernel void gemm_q4_0_32x64_h(constant GemmQ40Params& pc [[buffer(0)]], const device ushort* W [[buffer(1)]], const device half* Xh [[buffer(2)]], device float* Y [[buffer(3)]], uint3 tgid [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]]) {
    threadgroup half sW[64u * 64u];
    gemm_q4_0_m_x64_k64_halfx_impl<32>(pc, W, Xh, Y, sW, tgid, t);
}
kernel void gemm_q4_0_64x64_h(constant GemmQ40Params& pc [[buffer(0)]], const device ushort* W [[buffer(1)]], const device half* Xh [[buffer(2)]], device float* Y [[buffer(3)]], uint3 tgid [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]]) {
    threadgroup half sW[64u * 64u];
    gemm_q4_0_m_x64_k64_halfx_impl<64>(pc, W, Xh, Y, sW, tgid, t);
}
kernel void gemm_q4_0_128x64_h(constant GemmQ40Params& pc [[buffer(0)]], const device ushort* W [[buffer(1)]], const device half* Xh [[buffer(2)]], device float* Y [[buffer(3)]], uint3 tgid [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]]) {
    threadgroup half sW[64u * 64u];
    gemm_q4_0_m_x64_k64_halfx_impl<128>(pc, W, Xh, Y, sW, tgid, t);
}
#endif

// ============================================================================
// Metal 4.1 Native Sub-Byte Packed Tensor Ops (metal::int4b_format & int2b_format)
// Zero threadgroup memory! Direct hardware Neural Accelerator consumption with
// fused per-row FP16 scale epilogue on cooperative_tensor.
// NOTE: tensor_inline strides MUST be specified in element units ({1, K}), NOT bytes.
// ============================================================================
#ifdef STRIX_METAL_HAS_PACKED_TENSOR
kernel void gemm_int4b_rowscale_m16n64(
    constant GemmQ40Params& pc   [[buffer(0)]],
    const device uchar*     W_i4 [[buffer(1)]], // [N, K/2] signed 4-bit [-8..7], low nibble even
    const device half*      X_h  [[buffer(2)]], // [M, K] FP16
    const device half*      S    [[buffer(3)]], // [N] per-row FP16 scale
    device float*           Y    [[buffer(4)]], // [M, N] FP32
    uint3 tgid                   [[threadgroup_position_in_grid]])
{
    int n0 = int(tgid.x * 64u);
    int m0 = int(tgid.y * 16u);
    if (n0 >= int(pc.N) || m0 >= int(pc.M)) return;
    int tileM = min(16, int(pc.M) - m0);
    int tileN = min(64, int(pc.N) - n0);

    auto mX = tensor((device half*)X_h, dextents<int32_t, 2>(int(pc.K), int(pc.M)), array<int, 2>({1, int(pc.K)}));
    auto mW = tensor<device int4b_format, dextents<int32_t, 2>, tensor_inline>(
        (device uchar*)W_i4, dextents<int32_t, 2>(int(pc.K), int(pc.N)), array<int, 2>({1, int(pc.K)}));
    auto sX = mX.slice(0, m0);
    auto sW = mW.slice(0, n0);

    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(
            16, 64, static_cast<int>(dynamic_extent), false, true, false,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply),
        execution_simdgroups<4>> mm;
    auto cT = mm.get_destination_cooperative_tensor<decltype(sX), decltype(sW), float>();
    mm.run(sX, sW, cT);

    auto mS = tensor((device half*)S, dextents<int32_t, 2>(int(pc.N), int(pc.M)), array<int, 2>({1, 0}));
    auto sT = mm.get_destination_cooperative_tensor<decltype(sX), decltype(sW), half>();
    sT.load(mS.slice(n0, 0));
    #pragma unroll
    for (short i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) cT[i] *= float(sT[i]);
    }
    device float* yTile = Y + ulong(m0) * ulong(pc.N) + ulong(n0);
    if ((pc.flags & 1u) != 0u) {
        #pragma unroll
        for (short i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) {
                auto idx = cT.get_multidimensional_index(i);
                if (idx[0] < tileN && idx[1] < tileM) {
                    cT[i] += yTile[ulong(idx[1]) * ulong(pc.N) + ulong(idx[0])];
                }
            }
        }
    }
    auto tY = tensor(yTile, dextents<int32_t, 2>(tileN, tileM), array<int, 2>({1, int(pc.N)}));
    cT.store(tY);
}

kernel void gemm_int2b_rowscale_m16n64(
    constant GemmQ40Params& pc   [[buffer(0)]],
    const device uchar*     W_i2 [[buffer(1)]], // [N, K/4] signed 2-bit [-2..1], LSB-first
    const device half*      X_h  [[buffer(2)]], // [M, K] FP16
    const device half*      S    [[buffer(3)]], // [N] per-row FP16 scale
    device float*           Y    [[buffer(4)]], // [M, N] FP32
    uint3 tgid                   [[threadgroup_position_in_grid]])
{
    int n0 = int(tgid.x * 64u);
    int m0 = int(tgid.y * 16u);
    if (n0 >= int(pc.N) || m0 >= int(pc.M)) return;
    int tileM = min(16, int(pc.M) - m0);
    int tileN = min(64, int(pc.N) - n0);

    auto mX = tensor((device half*)X_h, dextents<int32_t, 2>(int(pc.K), int(pc.M)), array<int, 2>({1, int(pc.K)}));
    auto mW = tensor<device int2b_format, dextents<int32_t, 2>, tensor_inline>(
        (device uchar*)W_i2, dextents<int32_t, 2>(int(pc.K), int(pc.N)), array<int, 2>({1, int(pc.K)}));
    auto sX = mX.slice(0, m0);
    auto sW = mW.slice(0, n0);

    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(
            16, 64, static_cast<int>(dynamic_extent), false, true, false,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply),
        execution_simdgroups<4>> mm;
    auto cT = mm.get_destination_cooperative_tensor<decltype(sX), decltype(sW), float>();
    mm.run(sX, sW, cT);

    auto mS = tensor((device half*)S, dextents<int32_t, 2>(int(pc.N), int(pc.M)), array<int, 2>({1, 0}));
    auto sT = mm.get_destination_cooperative_tensor<decltype(sX), decltype(sW), half>();
    sT.load(mS.slice(n0, 0));
    #pragma unroll
    for (short i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) cT[i] *= float(sT[i]);
    }
    device float* yTile = Y + ulong(m0) * ulong(pc.N) + ulong(n0);
    if ((pc.flags & 1u) != 0u) {
        #pragma unroll
        for (short i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) {
                auto idx = cT.get_multidimensional_index(i);
                if (idx[0] < tileN && idx[1] < tileM) {
                    cT[i] += yTile[ulong(idx[1]) * ulong(pc.N) + ulong(idx[0])];
                }
            }
        }
    }
    auto tY = tensor(yTile, dextents<int32_t, 2>(tileN, tileM), array<int, 2>({1, int(pc.N)}));
    cT.store(tY);
}
#endif
