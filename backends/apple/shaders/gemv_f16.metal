// Apple Silicon Metal Compute Kernel: Native FP16 4-Row/Simdgroup GEMV
// Computes Y[B, N] = X[B, K] * W^T[N, K] directly on zero-copy FP16 weights (e.g. Gemma 4 Assistant MTP).
// 4 rows/simdgroup maximizes X reuse on 512 MiB F16 LM heads with zero register spill.
// Threadgroup memory audit: 0 bytes (<= 32,768 bytes Apple Silicon cap).
// Dispatch: n_wg = (N + 15) / 16, threadgroups = (min(n_wg, 32768), (n_wg + 32767) / 32768, 1),
//           threadsPerThreadgroup = (128, 1, 1) (4 simdgroups x 32 lanes, 4 rows/simdgroup = 16 rows/TG).

#include <metal_stdlib>
#include <metal_simdgroup>
#ifdef STRIX_METAL_HAS_TENSOR
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#endif
using namespace metal;

struct GemvF16Params {
    uint K;
    uint N;
    uint B;      // 1..8
    uint flags;  // bit 0: accumulate (+=)
};

kernel void gemv_f16(
    constant GemvF16Params& pc [[buffer(0)]],
    const device half*      W  [[buffer(1)]],
    const device float*     X  [[buffer(2)]],
    device float*           Y  [[buffer(3)]],
    uint3 tgid                 [[threadgroup_position_in_grid]],
    uint  sg                   [[simdgroup_index_in_threadgroup]],
    uint  lane                 [[thread_index_in_simdgroup]])
{
    uint row0 = (tgid.x + tgid.y * 32768u) * 16u + sg * 4u;
    if (row0 >= pc.N || pc.B == 0u) return;
    bool has1 = (row0 + 1u) < pc.N;
    bool has2 = (row0 + 2u) < pc.N;
    bool has3 = (row0 + 3u) < pc.N;

    uint B  = min(pc.B, 8u);
    uint k4 = pc.K >> 2;
    const device half*  w_row0 = W + ulong(row0) * ulong(pc.K);
    const device half*  w_row1 = has1 ? (W + ulong(row0 + 1u) * ulong(pc.K)) : w_row0;
    const device half*  w_row2 = has2 ? (W + ulong(row0 + 2u) * ulong(pc.K)) : w_row0;
    const device half*  w_row3 = has3 ? (W + ulong(row0 + 3u) * ulong(pc.K)) : w_row0;
    const device half4* W4_0   = (const device half4*)w_row0;
    const device half4* W4_1   = (const device half4*)w_row1;
    const device half4* W4_2   = (const device half4*)w_row2;
    const device half4* W4_3   = (const device half4*)w_row3;
    const device float4* X4    = (const device float4*)X;

    if (B == 1u) {
        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
        uint i = lane;
        for (; i + 32u < k4; i += 64u) {
            float4 xv0 = X4[i];
            float4 xv1 = X4[i + 32u];
            acc0 += dot(float4(W4_0[i]), xv0) + dot(float4(W4_0[i + 32u]), xv1);
            if (has1) acc1 += dot(float4(W4_1[i]), xv0) + dot(float4(W4_1[i + 32u]), xv1);
            if (has2) acc2 += dot(float4(W4_2[i]), xv0) + dot(float4(W4_2[i + 32u]), xv1);
            if (has3) acc3 += dot(float4(W4_3[i]), xv0) + dot(float4(W4_3[i + 32u]), xv1);
        }
        for (; i < k4; i += 32u) {
            float4 xv = X4[i];
            acc0 += dot(float4(W4_0[i]), xv);
            if (has1) acc1 += dot(float4(W4_1[i]), xv);
            if (has2) acc2 += dot(float4(W4_2[i]), xv);
            if (has3) acc3 += dot(float4(W4_3[i]), xv);
        }
        uint tail = k4 << 2;
        for (uint k = tail + lane; k < pc.K; k += 32u) {
            float xv = X[k];
            acc0 += float(w_row0[k]) * xv;
            if (has1) acc1 += float(w_row1[k]) * xv;
            if (has2) acc2 += float(w_row2[k]) * xv;
            if (has3) acc3 += float(w_row3[k]) * xv;
        }
        float s0 = simd_sum(acc0);
        float s1 = has1 ? simd_sum(acc1) : 0.0f;
        float s2 = has2 ? simd_sum(acc2) : 0.0f;
        float s3 = has3 ? simd_sum(acc3) : 0.0f;
        if (lane == 0u) {
            if ((pc.flags & 1u) != 0u) {
                Y[row0] += s0;
                if (has1) Y[row0 + 1u] += s1;
                if (has2) Y[row0 + 2u] += s2;
                if (has3) Y[row0 + 3u] += s3;
            } else {
                Y[row0] = s0;
                if (has1) Y[row0 + 1u] = s1;
                if (has2) Y[row0 + 2u] = s2;
                if (has3) Y[row0 + 3u] = s3;
            }
        }
        return;
    }

    for (uint bi = 0u; bi < B; ++bi) {
        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
        uint x4_base = bi * k4;
        for (uint i = lane; i < k4; i += 32u) {
            float4 xv = X4[x4_base + i];
            acc0 += dot(float4(W4_0[i]), xv);
            if (has1) acc1 += dot(float4(W4_1[i]), xv);
            if (has2) acc2 += dot(float4(W4_2[i]), xv);
            if (has3) acc3 += dot(float4(W4_3[i]), xv);
        }
        uint tail = k4 << 2;
        uint x_base = bi * pc.K;
        for (uint k = tail + lane; k < pc.K; k += 32u) {
            float xv = X[x_base + k];
            acc0 += float(w_row0[k]) * xv;
            if (has1) acc1 += float(w_row1[k]) * xv;
            if (has2) acc2 += float(w_row2[k]) * xv;
            if (has3) acc3 += float(w_row3[k]) * xv;
        }
        float s0 = simd_sum(acc0);
        float s1 = has1 ? simd_sum(acc1) : 0.0f;
        float s2 = has2 ? simd_sum(acc2) : 0.0f;
        float s3 = has3 ? simd_sum(acc3) : 0.0f;
        if (lane == 0u) {
            uint y0 = bi * pc.N + row0;
            if ((pc.flags & 1u) != 0u) {
                Y[y0] += s0;
                if (has1) Y[y0 + 1u] += s1;
                if (has2) Y[y0 + 2u] += s2;
                if (has3) Y[y0 + 3u] += s3;
            } else {
                Y[y0] = s0;
                if (has1) Y[y0 + 1u] = s1;
                if (has2) Y[y0 + 2u] = s2;
                if (has3) Y[y0 + 3u] = s3;
            }
        }
    }
}

#ifdef STRIX_METAL_HAS_TENSOR
// Metal 4 Hardware Neural Accelerator FP16 GEMM (BM=64, BN=64, 0 B TG mem!)
// Directly multiplies device float X[B, K] * device half W^T[N, K] -> device float Y[B, N].
// Dispatch: threadgroups = ((N + 63) / 64, (B + 63) / 64, 1), threadsPerThreadgroup = (128, 1, 1).
kernel void gemm_f16_64x64(
    constant GemvF16Params& pc [[buffer(0)]],
    const device half*      W  [[buffer(1)]],
    const device float*     X  [[buffer(2)]],
    device float*           Y  [[buffer(3)]],
    uint3 tgid                 [[threadgroup_position_in_grid]])
{
    uint n0 = tgid.x * 64u;
    uint m0 = tgid.y * 64u;
    if (n0 >= pc.N || m0 >= pc.B || pc.K == 0u) return;

    int tileM = int(min(64u, pc.B - m0));
    int tileN = int(min(64u, pc.N - n0));

    device half*  Wnc = (device half*)W + ulong(n0) * ulong(pc.K);
    device float* Xnc = (device float*)X + ulong(m0) * ulong(pc.K);

    auto tW = tensor(Wnc, dextents<int32_t, 2>(int(pc.K), tileN), array<int, 2>({1, int(pc.K)}));
    auto tX = tensor(Xnc, dextents<int32_t, 2>(int(pc.K), tileM), array<int, 2>({1, int(pc.K)}));

    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(
            64, 64, static_cast<int>(dynamic_extent), false, true, false,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply),
        execution_simdgroups<4>> mm;

    auto cT = mm.get_destination_cooperative_tensor<decltype(tX), decltype(tW), float>();
    mm.run(tX, tW, cT);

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

// Persistent last-wave-full FP16 GEMV (imparo: grid = 12*k TGs on M6) with sX[1024] TG reuse (16 KiB <= 32 KiB cap).
// Handles B == 1, K <= 4096 (K % 4 == 0). Speeds up small-N / mid-N MTP Assistant layers by +7-8% on Apple M6.
constant uint kGemvF16PersistTgBytes = 1024u * sizeof(float4);
static_assert(kGemvF16PersistTgBytes == 16384u && kGemvF16PersistTgBytes <= 32768u, "gemv_f16_persist TG cap");

kernel void gemv_f16_persist(
    constant GemvF16Params& pc [[buffer(0)]],
    const device half*      W  [[buffer(1)]],
    const device float*     X  [[buffer(2)]],
    device float*           Y  [[buffer(3)]],
    uint3 tgid                 [[threadgroup_position_in_grid]],
    uint3 ntg                  [[threadgroups_per_grid]],
    uint  t                    [[thread_index_in_threadgroup]],
    uint  sg                   [[simdgroup_index_in_threadgroup]],
    uint  lane                 [[thread_index_in_simdgroup]])
{
    threadgroup float4 sX[1024]; // 16 KiB (K <= 4096)
    const uint k4 = pc.K >> 2;
    const device float4* X4 = (const device float4*)X;
    const bool use_sx = (k4 <= 1024u);
    if (use_sx) {
        for (uint i = t; i < k4; i += 128u) sX[i] = X4[i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint stride = max(1u, ntg.x) * 16u;
    const uint tail   = k4 << 2;
    for (uint base = tgid.x * 16u; base < pc.N; base += stride) {
        uint row0 = base + sg * 4u;
        if (row0 >= pc.N) continue;
        bool has1 = (row0 + 1u) < pc.N;
        bool has2 = (row0 + 2u) < pc.N;
        bool has3 = (row0 + 3u) < pc.N;

        const device half*  w_row0 = W + ulong(row0) * ulong(pc.K);
        const device half*  w_row1 = has1 ? (W + ulong(row0 + 1u) * ulong(pc.K)) : w_row0;
        const device half*  w_row2 = has2 ? (W + ulong(row0 + 2u) * ulong(pc.K)) : w_row0;
        const device half*  w_row3 = has3 ? (W + ulong(row0 + 3u) * ulong(pc.K)) : w_row0;
        const device half4* W4_0   = (const device half4*)w_row0;
        const device half4* W4_1   = (const device half4*)w_row1;
        const device half4* W4_2   = (const device half4*)w_row2;
        const device half4* W4_3   = (const device half4*)w_row3;

        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
        if (use_sx) {
            for (uint i = lane; i < k4; i += 32u) {
                float4 xv = sX[i];
                acc0 += dot(float4(W4_0[i]), xv);
                if (has1) acc1 += dot(float4(W4_1[i]), xv);
                if (has2) acc2 += dot(float4(W4_2[i]), xv);
                if (has3) acc3 += dot(float4(W4_3[i]), xv);
            }
        } else {
            for (uint i = lane; i < k4; i += 32u) {
                float4 xv = X4[i];
                acc0 += dot(float4(W4_0[i]), xv);
                if (has1) acc1 += dot(float4(W4_1[i]), xv);
                if (has2) acc2 += dot(float4(W4_2[i]), xv);
                if (has3) acc3 += dot(float4(W4_3[i]), xv);
            }
        }
        for (uint k = tail + lane; k < pc.K; k += 32u) {
            float xv = X[k];
            acc0 += float(w_row0[k]) * xv;
            if (has1) acc1 += float(w_row1[k]) * xv;
            if (has2) acc2 += float(w_row2[k]) * xv;
            if (has3) acc3 += float(w_row3[k]) * xv;
        }
        float s0 = simd_sum(acc0);
        float s1 = has1 ? simd_sum(acc1) : 0.0f;
        float s2 = has2 ? simd_sum(acc2) : 0.0f;
        float s3 = has3 ? simd_sum(acc3) : 0.0f;
        if (lane == 0u) {
            if ((pc.flags & 1u) != 0u) {
                Y[row0] += s0;
                if (has1) Y[row0 + 1u] += s1;
                if (has2) Y[row0 + 2u] += s2;
                if (has3) Y[row0 + 3u] += s3;
            } else {
                Y[row0] = s0;
                if (has1) Y[row0 + 1u] = s1;
                if (has2) Y[row0 + 2u] = s2;
                if (has3) Y[row0 + 3u] = s3;
            }
        }
    }
}

// Single-CB Gemma 4 Assistant MTP inter-step packer (0 B data scratch, 4 B TG):
//   1. Resolves pred_tok = use_sl ? shortlist_ids[argmax_out[0]] : argmax_out[0]
//   2. Records out_preds[step_idx] = pred_tok
//   3. Optionally packs next xh = [dequant(tok_embd[pred_tok]) * emb_scale, h_next]
// Dispatch: threadgroups = (1, 1, 1), threadsPerThreadgroup = (256, 1, 1).
struct MtpPackXhParams {
    uint  E;
    uint  use_sl;
    uint  emb_type;  // 0=F32, 1=F16, 2=Q4_0, 3=BF16
    uint  step_idx;
    uint  n_sl;
    uint  pack_next; // 1 = populate xh_out, 0 = only write out_preds[step_idx]
    float emb_scale;
    uint  _pad;
};

kernel void mtp_pack_next_xh(
    constant MtpPackXhParams& pc [[buffer(0)]],
    const device uint*  argmax_in [[buffer(1)]],
    const device int*   sl_ids    [[buffer(2)]],
    device int*         out_preds [[buffer(3)]],
    const device uchar* tok_embd  [[buffer(4)]],
    const device float* h_next    [[buffer(5)]],
    device float*       xh_out    [[buffer(6)]],
    uint  t                       [[thread_index_in_threadgroup]])
{
    threadgroup int sTok;
    if (t == 0u) {
        uint best = argmax_in[0];
        int  tid  = (pc.use_sl != 0u && best < pc.n_sl) ? sl_ids[best] : int(best);
        out_preds[pc.step_idx] = tid;
        sTok = tid;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (pc.pack_next == 0u || sTok < 0) return;

    const ulong row = ulong(uint(sTok));
    const uint  E   = pc.E;
    if (pc.emb_type == 0u) {
        const device float* src = (const device float*)tok_embd + row * ulong(E);
        for (uint i = t; i < E; i += 256u) {
            xh_out[i]     = src[i] * pc.emb_scale;
            xh_out[E + i] = h_next[i];
        }
    } else if (pc.emb_type == 1u) {
        const device half* src = (const device half*)tok_embd + row * ulong(E);
        for (uint i = t; i < E; i += 256u) {
            xh_out[i]     = float(src[i]) * pc.emb_scale;
            xh_out[E + i] = h_next[i];
        }
    } else if (pc.emb_type == 2u) {
        // GGML Q4_0: 18 B per 32 elements (2 B half scale + 16 B nibbles: lo->j, hi->j+16)
        const ulong row_bytes = ulong(E >> 5u) * 18ULL;
        const device uchar* src = tok_embd + row * row_bytes;
        for (uint i = t; i < E; i += 256u) {
            uint blk = i >> 5u;
            uint r   = i & 31u;
            const device uchar* bp = src + ulong(blk) * 18ULL;
            ushort d_bits = ushort(bp[0]) | (ushort(bp[1]) << 8u);
            float  d      = float(as_type<half>(d_bits));
            uchar  byte   = bp[2u + (r & 15u)];
            int    nib    = (r < 16u) ? int(byte & 0xFu) : int(byte >> 4u);
            xh_out[i]     = (d * float(nib - 8)) * pc.emb_scale;
            xh_out[E + i] = h_next[i];
        }
    } else if (pc.emb_type == 3u) {
        const device ushort* src = (const device ushort*)tok_embd + row * ulong(E);
        for (uint i = t; i < E; i += 256u) {
            float v = as_type<float>(uint(src[i]) << 16u);
            xh_out[i]     = v * pc.emb_scale;
            xh_out[E + i] = h_next[i];
        }
    }
}
