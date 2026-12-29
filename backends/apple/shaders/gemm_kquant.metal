// Apple Silicon Metal 4 Batched Prefill GEMM for K-Quant Weights (Q4_K, Q5_K, Q6_K)
// Target hardware: Apple M6 Metal 4 Neural Accelerators (mpp::tensor_ops::matmul2d)
//   - Also provides clean simdgroup_matrix fallback for older M1-M3 Macs.
//   - Powers fast batched prefill on OLMo 3.1 32B, Devstral Small 2 24B, Muse Glimmer 1.5 30B,
//     Qwen2/Qwen3/Llama Q4_K_M / Q6_K models!
//
// Tile geometry (matches empirically optimal M6 Metal 4 sweep in gemm_q4_0.metal):
//   - sW[64 * 64] halfs = 8,192 B (8 KiB <= 32 KiB Apple Silicon threadgroup cap!)
//   - BK = 64 (4 chunks per 256-weight K-quant superblock, 128 threads = 64 rows x 2 sub-blocks of 32)
//   - FP16-X (_h) variants stream pre-cast half X directly from L1/DRAM via Neural Accelerators!
//
// Struct layout (matches GemvQuantParams / GemmQ40Params):
//   struct GemmKQuantParams { uint K; uint N; uint M; uint flags; }; // flags bit 0: accumulate (+=)

#include <metal_stdlib>
#include <metal_simdgroup>
#include <metal_simdgroup_matrix>
#ifdef STRIX_METAL_HAS_TENSOR
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#endif
using namespace metal;

struct GemmKQuantParams {
    uint K;      // multiple of 256
    uint N;      // output rows
    uint M;      // batch size
    uint flags;  // bit 0: accumulate (+=)
};

constant uint kKqSwBytes = 64u * 64u * sizeof(half);
static_assert(kKqSwBytes == 8192u && kKqSwBytes <= 32768u, "gemm_kquant sW TG cap");

inline uint kq_sbk(uint j, uint s0, uint s1, uint s2) {
    uint word = (j < 4u) ? s0 : ((j < 8u) ? s1 : s2);
    return (word >> ((j & 3u) * 8u)) & 0xFFu;
}

inline void kq_scale_min_k4(uint j, uint s0, uint s1, uint s2, thread float& sc, thread float& mn) {
    if (j < 4u) {
        sc = float(kq_sbk(j, s0, s1, s2) & 63u);
        mn = float(kq_sbk(j + 4u, s0, s1, s2) & 63u);
    } else {
        sc = float((kq_sbk(j + 4u, s0, s1, s2) & 0x0Fu) | ((kq_sbk(j - 4u, s0, s1, s2) >> 6) << 4));
        mn = float((kq_sbk(j + 4u, s0, s1, s2) >> 4)    | ((kq_sbk(j,      s0, s1, s2) >> 6) << 4));
    }
}

inline uint kq_read_u32_u16(const device ushort* W, uint u16off) {
    return uint(W[u16off]) | (uint(W[u16off + 1u]) << 16u);
}

// Dequantize 1 sub-block (32 weights) of Q4_K into dst[0..31] (half)
// q_group = 0..3 (covers 64 elems), b_sub = 0 (low nibble, first 32) or 1 (high nibble, second 32).
inline void dequant_q4_k_sub32(const device uint* w_blk, uint q_group, uint b_sub, threadgroup half* dst) {
    uint dm_raw = w_blk[0];
    float d     = float(as_type<half>(ushort(dm_raw & 0xFFFFu)));
    float dmin  = float(as_type<half>(ushort(dm_raw >> 16u)));
    uint s0 = w_blk[1], s1 = w_blk[2], s2 = w_blk[3];
    float sc, mn;
    kq_scale_min_k4(2u * q_group + b_sub, s0, s1, s2, sc, mn);
    half dsc = half(d * sc);
    half dmn = half(dmin * mn);
    uint shift = b_sub * 4u;
    uint qOff  = 4u + q_group * 8u;
    threadgroup half4* dst4 = (threadgroup half4*)dst;
    #pragma unroll
    for (uint j = 0u; j < 8u; ++j) {
        uint qw = w_blk[qOff + j];
        half4 q4 = half4(
            half((qw >> (0u  + shift)) & 0xFu),
            half((qw >> (8u  + shift)) & 0xFu),
            half((qw >> (16u + shift)) & 0xFu),
            half((qw >> (24u + shift)) & 0xFu)
        );
        dst4[j] = q4 * dsc - dmn;
    }
}

// Dequantize 1 sub-block (32 weights) of Q5_K into dst[0..31] (half)
inline void dequant_q5_k_sub32(const device uint* w_blk, uint q_group, uint b_sub, threadgroup half* dst) {
    uint dm_raw = w_blk[0];
    float d     = float(as_type<half>(ushort(dm_raw & 0xFFFFu)));
    float dmin  = float(as_type<half>(ushort(dm_raw >> 16u)));
    uint s0 = w_blk[1], s1 = w_blk[2], s2 = w_blk[3];
    uint sidx   = 2u * q_group + b_sub;
    float sc, mn;
    kq_scale_min_k4(sidx, s0, s1, s2, sc, mn);
    half dsc = half(d * sc);
    half dmn = half(dmin * mn);
    uint shift = b_sub * 4u;
    uint qOff  = 12u + q_group * 8u;
    threadgroup half4* dst4 = (threadgroup half4*)dst;
    #pragma unroll
    for (uint j = 0u; j < 8u; ++j) {
        uint hb = w_blk[4u + j];
        uint qw = w_blk[qOff + j];
        uint h0 = ((hb >> (sidx + 0u))  & 1u) << 4u;
        uint h1 = ((hb >> (sidx + 8u))  & 1u) << 4u;
        uint h2 = ((hb >> (sidx + 16u)) & 1u) << 4u;
        uint h3 = ((hb >> (sidx + 24u)) & 1u) << 4u;
        half4 q4 = half4(
            half(((qw >> (0u  + shift)) & 0xFu) | h0),
            half(((qw >> (8u  + shift)) & 0xFu) | h1),
            half(((qw >> (16u + shift)) & 0xFu) | h2),
            half(((qw >> (24u + shift)) & 0xFu) | h3)
        );
        dst4[j] = q4 * dsc - dmn;
    }
}

// Dequantize 1 sub-block (32 weights) of Q6_K into dst[0..31] (half)
// q_group = 0..3 -> half n = q_group >> 1, hi_half = q_group & 1
// b_sub   = 0 (offset +0..31) or 1 (offset +32..63) within q_group's 64 weights.
inline void dequant_q6_k_sub32(const device ushort* w_blk16, uint q_group, uint b_sub, threadgroup half* dst) {
    uint n       = q_group >> 1u;  // 0 or 1
    uint hi_half = q_group & 1u;   // 0 (ql low nib), 1 (ql high nib)
    float wd     = float(as_type<half>(w_blk16[104u]));

    uint sc_idx_base = n * 8u + hi_half * 4u + b_sub * 2u; // two int8 scales (each covers 16 weights!)
    uint scWord = kq_read_u32_u16(w_blk16, 96u + (sc_idx_base >> 1u));
    int  sc_lo_b = int(sc_idx_base & 1u) * 8;
    half sc0 = half(wd * float(extract_bits(int(scWord), sc_lo_b,      8)));
    half sc1 = half(wd * float(extract_bits(int(scWord), sc_lo_b + 8,  8)));

    uint ql_shift = hi_half * 4u;
    uint qh_shift = (hi_half * 2u + b_sub) * 2u; // 0, 2, 4, 6
    uint ql_base  = n * 32u + b_sub * 16u;       // 16 uint16 = 32 bytes
    uint qh_base  = 64u + n * 16u;               // 16 uint16 = 32 bytes

    threadgroup half4* dst4 = (threadgroup half4*)dst;
    #pragma unroll
    for (uint j = 0u; j < 8u; ++j) {
        uint qlw = kq_read_u32_u16(w_blk16, ql_base + j * 2u);
        uint qhw = kq_read_u32_u16(w_blk16, qh_base + j * 2u);
        half sc  = (j < 4u) ? sc0 : sc1;
        int q0 = int(((qlw >> (0u  + ql_shift)) & 0xFu) | (((qhw >> (0u  + qh_shift)) & 3u) << 4u)) - 32;
        int q1 = int(((qlw >> (8u  + ql_shift)) & 0xFu) | (((qhw >> (8u  + qh_shift)) & 3u) << 4u)) - 32;
        int q2 = int(((qlw >> (16u + ql_shift)) & 0xFu) | (((qhw >> (16u + qh_shift)) & 3u) << 4u)) - 32;
        int q3 = int(((qlw >> (24u + ql_shift)) & 0xFu) | (((qhw >> (24u + qh_shift)) & 3u) << 4u)) - 32;
        dst4[j] = half4(half(q0), half(q1), half(q2), half(q3)) * sc;
    }
}

#ifdef STRIX_METAL_HAS_TENSOR
// Unified templated Metal 4 Neural Accelerator K-quant GEMM (sW = 8 KiB, zero sX!)
// KQ_TYPE: 0 = Q4_K (36 u32/blk), 1 = Q5_K (44 u32/blk), 2 = Q6_K (105 u16/blk)
template<int BM, int KQ_TYPE, typename XScalar>
inline void gemm_kquant_mx64_impl(
    constant GemmKQuantParams& pc,
    const device uchar*        W_raw,
    const device XScalar*      X,
    device float*              Y,
    threadgroup half*          sW,
    uint3                      tgid,
    uint                       t)
{
    uint n0 = tgid.x * 64u;
    uint m0 = tgid.y * uint(BM);
    if (n0 >= pc.N || m0 >= pc.M || pc.K == 0u) return;

    uint nb    = pc.K >> 8u; // 256-weight superblocks per row
    int  tileM = int(min(uint(BM), pc.M - m0));
    int  tileN = int(min(64u, pc.N - n0));

    auto tW_proto = tensor(sW, dextents<int32_t, 2>(64, 64));
    device XScalar* Xnc = (device XScalar*)X;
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

    uint r_idx = t >> 1u;  // 0..63 (row inside BN=64)
    uint b_sub = t & 1u;   // 0 or 1 (which 32-weight half of BK=64)
    uint gn    = n0 + r_idx;
    threadgroup half* dst = sW + r_idx * 64u + b_sub * 32u;

    const ulong row_bytes = ulong(nb) * ((KQ_TYPE == 0) ? 144UL : ((KQ_TYPE == 1) ? 176UL : 210UL));
    const device uchar* w_row = W_raw + ulong(gn) * row_bytes;

    for (uint blk = 0u; blk < nb; ++blk) {
        const device uchar* w_blk = w_row + ulong(blk) * ((KQ_TYPE == 0) ? 144UL : ((KQ_TYPE == 1) ? 176UL : 210UL));
        #pragma unroll
        for (uint g = 0u; g < 4u; ++g) {
            if (gn < pc.N) {
                if (KQ_TYPE == 0)      dequant_q4_k_sub32((const device uint*)w_blk,   g, b_sub, dst);
                else if (KQ_TYPE == 1) dequant_q5_k_sub32((const device uint*)w_blk,   g, b_sub, dst);
                else                   dequant_q6_k_sub32((const device ushort*)w_blk, g, b_sub, dst);
            } else {
                threadgroup half4* d4 = (threadgroup half4*)dst;
                #pragma unroll
                for (uint j = 0u; j < 8u; ++j) d4[j] = half4(0.0h);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            uint k_off = blk * 256u + g * 64u;
            auto tWv = tensor(sW, dextents<int32_t, 2>(64, 64), array<int, 2>({1, 64}));
            auto tXv = tensor(Xnc + ulong(m0) * ulong(pc.K) + ulong(k_off),
                              dextents<int32_t, 2>(64, tileM), array<int, 2>({1, int(pc.K)}));
            mm.run(tXv, tWv, cT);

            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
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

#define DEFINE_KQ_GEMM_H(NAME, BM_VAL, TYPE_ID) \
kernel void NAME(constant GemmKQuantParams& pc [[buffer(0)]], \
                 const device uchar* W [[buffer(1)]], \
                 const device half*  X [[buffer(2)]], \
                 device float*       Y [[buffer(3)]], \
                 uint3 tgid [[threadgroup_position_in_grid]], \
                 uint  t    [[thread_index_in_threadgroup]]) { \
    threadgroup half sW[64 * 64]; \
    gemm_kquant_mx64_impl<BM_VAL, TYPE_ID, half>(pc, W, X, Y, sW, tgid, t); \
}

#define DEFINE_KQ_GEMM_F(NAME, BM_VAL, TYPE_ID) \
kernel void NAME(constant GemmKQuantParams& pc [[buffer(0)]], \
                 const device uchar* W [[buffer(1)]], \
                 const device float* X [[buffer(2)]], \
                 device float*       Y [[buffer(3)]], \
                 uint3 tgid [[threadgroup_position_in_grid]], \
                 uint  t    [[thread_index_in_threadgroup]]) { \
    threadgroup half sW[64 * 64]; \
    gemm_kquant_mx64_impl<BM_VAL, TYPE_ID, float>(pc, W, X, Y, sW, tgid, t); \
}

DEFINE_KQ_GEMM_H(gemm_q4_k_16x64_h,   16, 0)
DEFINE_KQ_GEMM_H(gemm_q4_k_32x64_h,   32, 0)
DEFINE_KQ_GEMM_H(gemm_q4_k_64x64_h,   64, 0)
DEFINE_KQ_GEMM_H(gemm_q4_k_128x64_h, 128, 0)
DEFINE_KQ_GEMM_F(gemm_q4_k_64x64,     64, 0)

DEFINE_KQ_GEMM_H(gemm_q5_k_64x64_h,   64, 1)

DEFINE_KQ_GEMM_H(gemm_q6_k_16x64_h,   16, 2)
DEFINE_KQ_GEMM_H(gemm_q6_k_32x64_h,   32, 2)
DEFINE_KQ_GEMM_H(gemm_q6_k_64x64_h,   64, 2)
DEFINE_KQ_GEMM_H(gemm_q6_k_128x64_h, 128, 2)
DEFINE_KQ_GEMM_F(gemm_q6_k_64x64,     64, 2)

#undef DEFINE_KQ_GEMM_H
#undef DEFINE_KQ_GEMM_F
#endif // STRIX_METAL_HAS_TENSOR

// Portable simdgroup_matrix fallback for Apple Silicon M1-M3 (no tensor_ops needed!)
// Tile: BM=32, BN=32, BK=64 -> sX[32*72](4,608B) + sW[32*72](4,608B) + sStage[4*64](1,024B) = 10,240 B <= 32 KiB
constant uint kKqSgStride = 72u;
constant uint kKqSgTgBytes = (32u * kKqSgStride * 2u) * sizeof(half) + 4u * 64u * sizeof(float);
static_assert(kKqSgTgBytes == 10240u && kKqSgTgBytes <= 32768u, "gemm_kquant_sg TG cap");

template<int KQ_TYPE>
inline void gemm_kquant_sg_impl(
    constant GemmKQuantParams& pc,
    const device uchar*        W_raw,
    const device float*        X,
    device float*              Y,
    threadgroup half*          sX,
    threadgroup half*          sW,
    threadgroup float*         sStage,
    uint3                      tgid,
    uint                       t,
    uint                       sg,
    uint                       lane)
{
    uint n0 = tgid.x * 32u;
    uint m0 = tgid.y * 32u;
    if (n0 >= pc.N || m0 >= pc.M || pc.K == 0u) return;

    uint nb   = pc.K >> 8u;
    uint sg_m = (sg >> 1u) * 16u;
    uint sg_n = (sg & 1u)  * 16u;

    simdgroup_matrix<float, 8, 8> acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint w_row_idx = t >> 1u; // 0..63 (only <32 active for sW)
    uint b_sub = t & 1u;
    uint gn    = n0 + w_row_idx;
    const ulong row_bytes = ulong(nb) * ((KQ_TYPE == 0) ? 144UL : 210UL);

    for (uint blk = 0u; blk < nb; ++blk) {
        for (uint g = 0u; g < 4u; ++g) {
            uint k_off = blk * 256u + g * 64u;
            // Load sX[32, 64] using all 128 threads (4 threads/row, 16 floats each)
            uint xm = t >> 2u;
            uint xq = t & 3u;
            uint gm = m0 + xm;
            threadgroup half* sxp = sX + xm * kKqSgStride + xq * 16u;
            if (gm < pc.M) {
                const device float4* xp = (const device float4*)(X + ulong(gm) * ulong(pc.K) + ulong(k_off + xq * 16u));
                #pragma unroll
                for (uint j = 0u; j < 4u; ++j) {
                    float4 v = xp[j];
                    sxp[j*4+0] = half(v.x); sxp[j*4+1] = half(v.y);
                    sxp[j*4+2] = half(v.z); sxp[j*4+3] = half(v.w);
                }
            } else {
                for (uint j = 0u; j < 16u; ++j) sxp[j] = half(0.0h);
            }
            // Load sW[32, 64] using first 64 threads (32 rows x 2 sub32)
            if (w_row_idx < 32u) {
                threadgroup half* swp = sW + w_row_idx * kKqSgStride + b_sub * 32u;
                if (gn < pc.N) {
                    const device uchar* w_blk = W_raw + ulong(gn) * row_bytes + ulong(blk) * ((KQ_TYPE == 0) ? 144UL : 210UL);
                    if (KQ_TYPE == 0) dequant_q4_k_sub32((const device uint*)w_blk, g, b_sub, swp);
                    else              dequant_q6_k_sub32((const device ushort*)w_blk, g, b_sub, swp);
                } else {
                    for (uint j = 0u; j < 32u; ++j) swp[j] = half(0.0h);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (uint ks = 0u; ks < 64u; ks += 8u) {
                simdgroup_matrix<half, 8, 8> a0, a1, b0, b1;
                simdgroup_load(a0, sX + (sg_m + 0u) * kKqSgStride + ks, kKqSgStride);
                simdgroup_load(a1, sX + (sg_m + 8u) * kKqSgStride + ks, kKqSgStride);
                simdgroup_load(b0, sW + (sg_n + 0u) * kKqSgStride + ks, kKqSgStride, ulong2(0u, 0u), true);
                simdgroup_load(b1, sW + (sg_n + 8u) * kKqSgStride + ks, kKqSgStride, ulong2(0u, 0u), true);
                simdgroup_multiply_accumulate(acc00, a0, b0, acc00);
                simdgroup_multiply_accumulate(acc01, a0, b1, acc01);
                simdgroup_multiply_accumulate(acc10, a1, b0, acc10);
                simdgroup_multiply_accumulate(acc11, a1, b1, acc11);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    bool accum = (pc.flags & 1u) != 0u;
    uint bm0 = m0 + sg_m, bn0 = n0 + sg_n;
    auto store8 = [&](simdgroup_matrix<float, 8, 8> tile, uint bm, uint bn) {
        if (!accum && (bm + 8u) <= pc.M && (bn + 8u) <= pc.N) {
            simdgroup_store(tile, Y + ulong(bm) * ulong(pc.N) + ulong(bn), pc.N);
            return;
        }
        threadgroup float* st = sStage + sg * 64u;
        simdgroup_store(tile, st, 8u);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = lane; i < 64u; i += 32u) {
            uint r = i >> 3u, c = i & 7u;
            if (bm + r < pc.M && bn + c < pc.N) {
                ulong yi = ulong(bm + r) * ulong(pc.N) + ulong(bn + c);
                if (accum) Y[yi] += st[i];
                else       Y[yi]  = st[i];
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    };
    store8(acc00, bm0,      bn0);
    store8(acc01, bm0,      bn0 + 8u);
    store8(acc10, bm0 + 8u, bn0);
    store8(acc11, bm0 + 8u, bn0 + 8u);
}

kernel void gemm_q4_k_sg(constant GemmKQuantParams& pc [[buffer(0)]],
                         const device uchar* W [[buffer(1)]],
                         const device float* X [[buffer(2)]],
                         device float*       Y [[buffer(3)]],
                         uint3 tgid [[threadgroup_position_in_grid]],
                         uint t [[thread_index_in_threadgroup]],
                         uint sg [[simdgroup_index_in_threadgroup]],
                         uint lane [[thread_index_in_simdgroup]]) {
    threadgroup half  sX[32 * kKqSgStride];
    threadgroup half  sW[32 * kKqSgStride];
    threadgroup float sStage[4 * 64];
    gemm_kquant_sg_impl<0>(pc, W, X, Y, sX, sW, sStage, tgid, t, sg, lane);
}

kernel void gemm_q6_k_sg(constant GemmKQuantParams& pc [[buffer(0)]],
                         const device uchar* W [[buffer(1)]],
                         const device float* X [[buffer(2)]],
                         device float*       Y [[buffer(3)]],
                         uint3 tgid [[threadgroup_position_in_grid]],
                         uint t [[thread_index_in_threadgroup]],
                         uint sg [[simdgroup_index_in_threadgroup]],
                         uint lane [[thread_index_in_simdgroup]]) {
    threadgroup half  sX[32 * kKqSgStride];
    threadgroup half  sW[32 * kKqSgStride];
    threadgroup float sStage[4 * 64];
    gemm_kquant_sg_impl<2>(pc, W, X, Y, sX, sW, sStage, tgid, t, sg, lane);
}
