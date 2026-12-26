// Apple Silicon Metal 4 Compute Kernels: Gemma 4 Alternating SWA / Global Attention
// 1. gemma4_attn (Decode & 16-Node DraftTree Verify):
//    Barrier-free 4-simdgroup split-K online softmax with vectorized float4/half4 KV loads.
//    Threadgroup memory: sM[4](16 B) + sL[4](16 B) + sAcc[4*512](8,192 B) = 8,224 B (<= 32 KiB).
//    Dispatch: threadgroups = (batch * n_heads, 1, 1), threadsPerThreadgroup = (128, 1, 1).
//
// 2. gemma4_flash_attn_prefill (Tiled FlashAttention-2 Prefill using simdgroup_matrix<half, 8, 8> -> FP32):
//    Tile: BQ=16, BKV=32, 256 threads (8 simdgroups = 2 Q-rows x 4 D-cols), supports head_dim = 64/128/256/512,
//    Global & SWA ring + staged verify KV, softcap, FP16 or FP32 KV cache.
//    Threadgroup memory: sKV[32*264](16,896 B) + sS_part[8*256](8,192 B) + sP[16*40](1,280 B)
//                      + sDiag[2*64](512 B) + sM[16]+sL[16]+sAlpha[16](192 B) + sNeedsRescale[2](8 B)
//                      = 27,080 B (26.45 KiB <= 32,768 B Apple Silicon cap).
//    Dispatch: threadgroups = ((batch + 15) / 16, n_heads, 1), threadsPerThreadgroup = (256, 1, 1).

#include <metal_stdlib>
#include <metal_simdgroup>
#include <metal_simdgroup_matrix>
#ifdef STRIX_METAL_HAS_TENSOR
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#endif
using namespace metal;

struct Gemma4AttnParams {
    uint  n_heads;
    uint  n_kv_heads;
    uint  head_dim;       // <= 512, multiple of 4 (flash prefill: 64, 128, 256, 512)
    uint  base_pos;
    uint  batch;
    uint  sliding_window; // 0 = global linear KV, >0 = SWA ring capacity
    uint  flags;          // bit0: is_tree_verify/staged_swa, bit1: single_verify_node (_pad=node_idx),
                          // bit2: has_tree_mask, bit3: has_node_pos, bit4: only_committed_kv, bit5: kv_fp16
    float attn_scale;     // 1.0f for Gemma 4
    float softcap;        // >0 = logit softcap, 0 = disabled
    uint  _pad;
};

constant uint kGemma4AttnTgBytes = 4u * sizeof(float) + 4u * sizeof(float) + 4u * 512u * sizeof(float);
static_assert(kGemma4AttnTgBytes == 8224u && kGemma4AttnTgBytes <= 32768u,
              "gemma4_attn exceeds 32 KiB threadgroup cap");

constant uint kFlashBkv      = 24u;  // 3 x 8x8 tiles -> fits <= 16 KiB TG mem for 2x GPU core occupancy!
constant uint kFlashKvStride = 264u; // 256 + 8 halfs eliminates 32-way bank conflicts (divisible by 4 for half4)
constant uint kFlashPStride  = 32u;  //  24 + 8 halfs eliminates bank conflicts
constant uint kGemma4FlashTgBytes =
    kFlashBkv * kFlashKvStride * sizeof(half) + // 12,672 B (aliases sS_part[8*8*24] = 6,144 B!)
    16u * kFlashPStride * sizeof(half) +        //  1,024 B
    2u * 64u * sizeof(float) +                  //    512 B
    2u * 16u * sizeof(float);                   //    128 B (sM + sL)
static_assert(kGemma4FlashTgBytes == 14336u && kGemma4FlashTgBytes <= 16384u,
              "gemma4_flash_attn_prefill exceeds 16 KiB 2x-occupancy threadgroup target");

inline float apply_softcap(float s, float softcap) {
    if (softcap <= 0.0f) return s;
    float r = s / softcap;
    if (r > 15.0f) return softcap;
    if (r < -15.0f) return -softcap;
    return softcap * tanh(r);
}

inline float4 load_kv4(const device float* buf, ulong idx4, bool kv_fp16) {
    if (kv_fp16) {
        return float4(((const device half4*)buf)[idx4]);
    }
    return ((const device float4*)buf)[idx4];
}

// ============================================================================
// 1. Decode & DraftTree Verify Attention (4-simdgroup split-K online softmax)
// ============================================================================
kernel void gemma4_attn(
    constant Gemma4AttnParams& pc   [[buffer(0)]],
    const device float* Q           [[buffer(1)]],
    const device float* K_cache     [[buffer(2)]],
    const device float* V_cache     [[buffer(3)]],
    const device float* K_verify    [[buffer(4)]],
    const device float* V_verify    [[buffer(5)]],
    const device uint*  tree_mask   [[buffer(6)]],
    const device uint*  node_pos    [[buffer(7)]],
    device float*       Out         [[buffer(8)]],
    uint3 tgid                      [[threadgroup_position_in_grid]],
    uint  t                         [[thread_index_in_threadgroup]],
    uint  sg                        [[simdgroup_index_in_threadgroup]],
    uint  lane                      [[thread_index_in_simdgroup]])
{
    threadgroup float  sM[4];
    threadgroup float  sL[4];
    threadgroup float4 sAcc[4 * 128]; // 4 simdgroups x 128 float4 (512 floats) = 8,192 B

    uint wg  = tgid.x;
    uint tok = wg / pc.n_heads;
    uint qh  = wg - tok * pc.n_heads;
    if (tok >= pc.batch) return;

    uint groupSize     = max(1u, pc.n_heads / pc.n_kv_heads);
    uint kvh           = qh / groupSize;
    uint hd            = pc.head_dim;
    uint hd4           = hd >> 2;
    uint nSteps        = (hd4 + 31u) >> 5; // 1 for hd<=128, 2 for hd=256, 4 for hd=512
    bool isTree        = (pc.flags & 1u) != 0u;
    bool isSingleNode  = (pc.flags & 2u) != 0u;
    bool hasMask       = (pc.flags & 4u) != 0u;
    bool hasPos        = (pc.flags & 8u) != 0u;
    bool onlyCommitted = (pc.flags & 16u) != 0u;
    bool kvFp16        = (pc.flags & 32u) != 0u;
    uint maskIdx       = isSingleNode ? pc._pad : tok;

    uint qPos = pc.base_pos + maskIdx;
    if (isTree && hasPos) {
        qPos = node_pos[maskIdx];
    }

    uint winStart = 0u;
    if (pc.sliding_window > 0u && (qPos + 1u) > pc.sliding_window) {
        winStart = (qPos + 1u) - pc.sliding_window;
    }

    const device float4* Q4  = (const device float4*)Q;
    const device float4* Kc4 = (const device float4*)K_cache;
    const device float4* Vc4 = (const device float4*)V_cache;
    const device half4*  Kc4h = (const device half4*)K_cache;
    const device half4*  Vc4h = (const device half4*)V_cache;
    device float4*       O4  = (device float4*)Out;

    ulong qOff4 = ulong(tok * pc.n_heads + qh) * ulong(hd4);
    float4 qv[4];
    float4 acc[4];
    for (uint s = 0u; s < 4u; ++s) {
        uint d4 = lane + s * 32u;
        qv[s]   = (d4 < hd4) ? (Q4[qOff4 + d4] * pc.attn_scale) : float4(0.0f);
        acc[s]  = float4(0.0f);
    }

    float mVal = -1e30f;
    float lVal = 0.0f;

    // 1. Committed KV cache positions [winStart .. committedEnd - 1]
    uint committedEnd = (isTree || onlyCommitted) ? pc.base_pos : (qPos + 1u);
    uint swa = pc.sliding_window;
    uint kvStride4 = pc.n_kv_heads * hd4;
    uint kvhOff4   = kvh * hd4;

    if (kvFp16 && nSteps == 2u) {
        uint d0 = lane, d1 = lane + 32u;
        float4 q0 = qv[0], q1 = qv[1];
        float4 a0 = float4(0.0f), a1 = float4(0.0f);
        for (uint p = winStart + sg; p < committedEnd; p += 4u) {
            uint slot = (swa > 0u) ? (p % swa) : p;
            ulong kvOff4 = ulong(slot) * ulong(kvStride4) + ulong(kvhOff4);
            float dp = dot(q0, float4(Kc4h[kvOff4 + d0])) + dot(q1, float4(Kc4h[kvOff4 + d1]));
            float score = apply_softcap(simd_sum(dp), pc.softcap);
            float mNew  = max(mVal, score);
            float alpha = exp(mVal - mNew);
            float w     = exp(score - mNew);
            lVal = lVal * alpha + w;
            a0 = fma(float4(Vc4h[kvOff4 + d0]), float4(w), a0 * alpha);
            a1 = fma(float4(Vc4h[kvOff4 + d1]), float4(w), a1 * alpha);
            mVal = mNew;
        }
        acc[0] = a0; acc[1] = a1;
    } else if (kvFp16 && nSteps == 4u) {
        uint d0 = lane, d1 = lane + 32u, d2 = lane + 64u, d3 = lane + 96u;
        float4 q0 = qv[0], q1 = qv[1], q2 = qv[2], q3 = qv[3];
        float4 a0 = float4(0.0f), a1 = float4(0.0f), a2 = float4(0.0f), a3 = float4(0.0f);
        for (uint p = winStart + sg; p < committedEnd; p += 4u) {
            uint slot = (swa > 0u) ? (p % swa) : p;
            ulong kvOff4 = ulong(slot) * ulong(kvStride4) + ulong(kvhOff4);
            float dp = dot(q0, float4(Kc4h[kvOff4 + d0])) + dot(q1, float4(Kc4h[kvOff4 + d1]))
                     + dot(q2, float4(Kc4h[kvOff4 + d2])) + dot(q3, float4(Kc4h[kvOff4 + d3]));
            float score = apply_softcap(simd_sum(dp), pc.softcap);
            float mNew  = max(mVal, score);
            float alpha = exp(mVal - mNew);
            float w     = exp(score - mNew);
            lVal = lVal * alpha + w;
            a0 = fma(float4(Vc4h[kvOff4 + d0]), float4(w), a0 * alpha);
            a1 = fma(float4(Vc4h[kvOff4 + d1]), float4(w), a1 * alpha);
            a2 = fma(float4(Vc4h[kvOff4 + d2]), float4(w), a2 * alpha);
            a3 = fma(float4(Vc4h[kvOff4 + d3]), float4(w), a3 * alpha);
            mVal = mNew;
        }
        acc[0] = a0; acc[1] = a1; acc[2] = a2; acc[3] = a3;
    } else if (!kvFp16 && nSteps == 2u) {
        uint d0 = lane, d1 = lane + 32u;
        float4 q0 = qv[0], q1 = qv[1];
        float4 a0 = float4(0.0f), a1 = float4(0.0f);
        for (uint p = winStart + sg; p < committedEnd; p += 4u) {
            uint slot = (swa > 0u) ? (p % swa) : p;
            ulong kvOff4 = ulong(slot) * ulong(kvStride4) + ulong(kvhOff4);
            float dp = dot(q0, Kc4[kvOff4 + d0]) + dot(q1, Kc4[kvOff4 + d1]);
            float score = apply_softcap(simd_sum(dp), pc.softcap);
            float mNew  = max(mVal, score);
            float alpha = exp(mVal - mNew);
            float w     = exp(score - mNew);
            lVal = lVal * alpha + w;
            a0 = fma(Vc4[kvOff4 + d0], float4(w), a0 * alpha);
            a1 = fma(Vc4[kvOff4 + d1], float4(w), a1 * alpha);
            mVal = mNew;
        }
        acc[0] = a0; acc[1] = a1;
    } else if (!kvFp16 && nSteps == 4u) {
        uint d0 = lane, d1 = lane + 32u, d2 = lane + 64u, d3 = lane + 96u;
        float4 q0 = qv[0], q1 = qv[1], q2 = qv[2], q3 = qv[3];
        float4 a0 = float4(0.0f), a1 = float4(0.0f), a2 = float4(0.0f), a3 = float4(0.0f);
        for (uint p = winStart + sg; p < committedEnd; p += 4u) {
            uint slot = (swa > 0u) ? (p % swa) : p;
            ulong kvOff4 = ulong(slot) * ulong(kvStride4) + ulong(kvhOff4);
            float dp = dot(q0, Kc4[kvOff4 + d0]) + dot(q1, Kc4[kvOff4 + d1])
                     + dot(q2, Kc4[kvOff4 + d2]) + dot(q3, Kc4[kvOff4 + d3]);
            float score = apply_softcap(simd_sum(dp), pc.softcap);
            float mNew  = max(mVal, score);
            float alpha = exp(mVal - mNew);
            float w     = exp(score - mNew);
            lVal = lVal * alpha + w;
            a0 = fma(Vc4[kvOff4 + d0], float4(w), a0 * alpha);
            a1 = fma(Vc4[kvOff4 + d1], float4(w), a1 * alpha);
            a2 = fma(Vc4[kvOff4 + d2], float4(w), a2 * alpha);
            a3 = fma(Vc4[kvOff4 + d3], float4(w), a3 * alpha);
            mVal = mNew;
        }
        acc[0] = a0; acc[1] = a1; acc[2] = a2; acc[3] = a3;
    } else {
        for (uint p = winStart + sg; p < committedEnd; p += 4u) {
            uint slot = (swa > 0u) ? (p % swa) : p;
            ulong kvOff4 = ulong(slot) * ulong(kvStride4) + ulong(kvhOff4);
            float dp = 0.0f;
            for (uint s = 0u; s < nSteps; ++s) {
                uint d4 = lane + s * 32u;
                if (d4 < hd4) dp += dot(qv[s], load_kv4(K_cache, kvOff4 + d4, kvFp16));
            }
            float score = apply_softcap(simd_sum(dp), pc.softcap);
            float mNew  = max(mVal, score);
            float alpha = exp(mVal - mNew);
            float w     = exp(score - mNew);
            lVal = lVal * alpha + w;
            for (uint s = 0u; s < nSteps; ++s) {
                uint d4 = lane + s * 32u;
                if (d4 < hd4) acc[s] = fma(load_kv4(V_cache, kvOff4 + d4, kvFp16), float4(w), acc[s] * alpha);
            }
            mVal = mNew;
        }
    }

    // 2. Active DraftTree / staged SWA verify nodes [0 .. nNodes - 1]
    if (isTree && !onlyCommitted) {
        if (hasMask) {
            uint mask = (maskIdx < 16u) ? tree_mask[maskIdx] : 0xFFFFu;
            uint nNodes = min(isSingleNode ? (maskIdx + 1u) : pc.batch, 16u);
            for (uint rel = sg; rel < nNodes; rel += 4u) {
                if (((mask >> rel) & 1u) == 0u) continue;
                uint rPos = hasPos ? node_pos[rel] : (pc.base_pos + rel);
                if (rPos < winStart) continue;

                ulong kvOff4 = ulong(rel) * ulong(kvStride4) + ulong(kvhOff4);
                float dp = 0.0f;
                for (uint s = 0u; s < nSteps; ++s) {
                    uint d4 = lane + s * 32u;
                    if (d4 < hd4) dp += dot(qv[s], load_kv4(K_verify, kvOff4 + d4, kvFp16));
                }
                float score = apply_softcap(simd_sum(dp), pc.softcap);
                float mNew  = max(mVal, score);
                float alpha = exp(mVal - mNew);
                float w     = exp(score - mNew);
                lVal = lVal * alpha + w;
                for (uint s = 0u; s < nSteps; ++s) {
                    uint d4 = lane + s * 32u;
                    if (d4 < hd4) acc[s] = fma(load_kv4(V_verify, kvOff4 + d4, kvFp16), float4(w), acc[s] * alpha);
                }
                mVal = mNew;
            }
        } else {
            uint nNodes = tok + 1u;
            for (uint rel = sg; rel < nNodes; rel += 4u) {
                uint rPos = pc.base_pos + rel;
                if (rPos < winStart) continue;

                ulong kvOff4 = ulong(rel) * ulong(kvStride4) + ulong(kvhOff4);
                float dp = 0.0f;
                for (uint s = 0u; s < nSteps; ++s) {
                    uint d4 = lane + s * 32u;
                    if (d4 < hd4) dp += dot(qv[s], load_kv4(K_verify, kvOff4 + d4, kvFp16));
                }
                float score = apply_softcap(simd_sum(dp), pc.softcap);
                float mNew  = max(mVal, score);
                float alpha = exp(mVal - mNew);
                float w     = exp(score - mNew);
                lVal = lVal * alpha + w;
                for (uint s = 0u; s < nSteps; ++s) {
                    uint d4 = lane + s * 32u;
                    if (d4 < hd4) acc[s] = fma(load_kv4(V_verify, kvOff4 + d4, kvFp16), float4(w), acc[s] * alpha);
                }
                mVal = mNew;
            }
        }
    }

    // 3. Single final cross-simdgroup online-softmax merge (ONLY 1 barrier in entire kernel!)
    if (lane == 0u) {
        sM[sg] = mVal;
        sL[sg] = lVal;
    }
    for (uint s = 0u; s < nSteps; ++s) {
        uint d4 = lane + s * 32u;
        if (d4 < hd4) sAcc[sg * 128u + d4] = acc[s];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (t < hd4) {
        float gMax = -1e30f;
        for (uint k = 0u; k < 4u; ++k) {
            if (sL[k] > 0.0f) gMax = max(gMax, sM[k]);
        }
        float w0 = (sL[0] > 0.0f) ? exp(sM[0] - gMax) : 0.0f;
        float w1 = (sL[1] > 0.0f) ? exp(sM[1] - gMax) : 0.0f;
        float w2 = (sL[2] > 0.0f) ? exp(sM[2] - gMax) : 0.0f;
        float w3 = (sL[3] > 0.0f) ? exp(sM[3] - gMax) : 0.0f;
        float gL = sL[0] * w0 + sL[1] * w1 + sL[2] * w2 + sL[3] * w3;
        float invL = (gL > 0.0f) ? (1.0f / gL) : 0.0f;
        float4 merged = sAcc[0u * 128u + t] * w0
                      + sAcc[1u * 128u + t] * w1
                      + sAcc[2u * 128u + t] * w2
                      + sAcc[3u * 128u + t] * w3;
        O4[qOff4 + t] = merged * invL;
    }
}

// ============================================================================
// 2. Tiled FlashAttention-2 Prefill (simdgroup_matrix<half, 8, 8> -> FP32, <=16 KiB 2x occupancy)
// ============================================================================
inline void flash_load_kv_tile(
    threadgroup half*   sKV,
    const device float* cache_buf,
    const device float* verify_buf,
    uint                kv0,
    uint                kv_max,
    uint                base_pos,
    uint                swa,
    bool                is_staged_swa,
    bool                kv_fp16,
    uint                n_kv_heads,
    uint                kvh,
    uint                hd,
    uint                d_base,
    uint                d_per_pass,
    uint                t)
{
    // 256 threads load BKV=24 rows x (d_per_pass / 4) vectorized half4 chunks!
    uint d4_pass   = d_per_pass >> 2u;
    uint total4    = kFlashBkv * d4_pass;
    uint hd4       = hd >> 2u;
    uint kvStride4 = n_kv_heads * hd4;
    uint kvhOff4   = kvh * hd4 + (d_base >> 2u);
    uint sStride4  = kFlashKvStride >> 2u;
    threadgroup half4* sKV4 = (threadgroup half4*)sKV;

    for (uint idx = t; idx < total4; idx += 256u) {
        uint j  = idx / d4_pass;
        uint c4 = idx - j * d4_pass;
        uint p  = kv0 + j;
        half4 hv = half4(0.0h);
        if (p <= kv_max) {
            bool from_ver = is_staged_swa && (p >= base_pos);
            uint slot = from_ver ? (p - base_pos) : ((swa > 0u) ? (p % swa) : p);
            ulong off4 = ulong(slot) * ulong(kvStride4) + ulong(kvhOff4) + ulong(c4);
            const device float* src = from_ver ? verify_buf : cache_buf;
            if (kv_fp16) {
                hv = ((const device half4*)src)[off4];
            } else {
                hv = half4(((const device float4*)src)[off4]);
            }
        }
        sKV4[j * sStride4 + c4] = hv;
    }
}

kernel void gemma4_flash_attn_prefill(
    constant Gemma4AttnParams& pc   [[buffer(0)]],
    const device float* Q           [[buffer(1)]],
    const device float* K_cache     [[buffer(2)]],
    const device float* V_cache     [[buffer(3)]],
    const device float* K_verify    [[buffer(4)]],
    const device float* V_verify    [[buffer(5)]],
    const device uint*  tree_mask   [[buffer(6)]],
    const device uint*  node_pos    [[buffer(7)]],
    device float*       Out         [[buffer(8)]],
    uint3 tgid                      [[threadgroup_position_in_grid]],
    uint  t                         [[thread_index_in_threadgroup]],
    uint  sg                        [[simdgroup_index_in_threadgroup]],
    uint  lane                      [[thread_index_in_simdgroup]])
{
    threadgroup half  sKV[kFlashBkv * kFlashKvStride]; // 12,672 B (aliases sS_part[8*192]=6,144 B during softmax!)
    threadgroup half  sP[16u * kFlashPStride];         //  1,024 B (16x24 padded to stride 32)
    threadgroup float sDiag[2u * 64u];                 //    512 B (2 Q-groups x 8x8 diag scale, zeroed once!)
    threadgroup float sM[16u];                         //     64 B
    threadgroup float sL[16u];                         //     64 B
    threadgroup float* sS_part = (threadgroup float*)sKV;

    uint q0 = tgid.x * 16u;
    uint qh = tgid.y;
    if (q0 >= pc.batch || qh >= pc.n_heads) return;

    uint groupSize    = max(1u, pc.n_heads / pc.n_kv_heads);
    uint kvh          = qh / groupSize;
    uint hd           = pc.head_dim;
    uint hd4          = hd >> 2u;
    uint swa          = pc.sliding_window;
    bool isStagedSwa  = (pc.flags & 1u) != 0u;
    bool kvFp16       = (pc.flags & 32u) != 0u;

    uint sg_q     = sg >> 2u;
    uint sg_d     = sg & 3u;
    uint nPasses  = (hd > 256u) ? 2u : 1u;
    uint dPerPass = (hd > 256u) ? 256u : hd;
    uint dSlice   = dPerPass >> 2u;
    uint dCols    = dSlice >> 3u;

    simdgroup_matrix<half,  8, 8> Q_frag[16];
    simdgroup_matrix<float, 8, 8> O_acc[16];
    for (uint i = 0u; i < 16u; ++i) {
        O_acc[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    // Zero sDiag off-diagonals ONCE before loop; initialize sM/sL
    if (t < 128u) sDiag[t] = 0.0f;
    if (t < 16u) {
        sM[t] = -1e30f;
        sL[t] = 0.0f;
    }

    // 0. Stage Q[q0..q0+15, 0..hd-1] * attn_scale into Q_frag registers ONCE
    const device float4* Q4 = (const device float4*)Q;
    threadgroup half4* sKV4 = (threadgroup half4*)sKV;
    uint sStride4 = kFlashKvStride >> 2u;
    for (uint pass = 0u; pass < nPasses; ++pass) {
        uint dBase   = pass * 256u;
        uint d4_pass = dPerPass >> 2u;
        uint total4  = 16u * d4_pass;
        for (uint idx = t; idx < total4; idx += 256u) {
            uint r  = idx / d4_pass;
            uint c4 = idx - r * d4_pass;
            uint qi = q0 + r;
            half4 hv = half4(0.0h);
            if (qi < pc.batch) {
                ulong qOff4 = ulong(qi * pc.n_heads + qh) * ulong(hd4) + ulong((dBase >> 2u) + c4);
                hv = half4(Q4[qOff4] * pc.attn_scale);
            }
            sKV4[r * sStride4 + c4] = hv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint k = 0u; k < dCols; ++k) {
            uint dOff = sg_d * dSlice + k * 8u;
            simdgroup_load(Q_frag[pass * 8u + k], sKV + (sg_q * 8u) * kFlashKvStride + dOff, kFlashKvStride);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // 1. Causal + SWA KV tile sweep [kv_min .. kv_max] in tiles of BKV=24
    uint qFirstPos = pc.base_pos + q0;
    uint qLastIdx  = min(q0 + 16u, pc.batch) - 1u;
    uint kv_max    = pc.base_pos + qLastIdx;
    uint kv_min    = (swa > 0u && (qFirstPos + 1u) > swa) ? ((qFirstPos + 1u) - swa) : 0u;

    for (uint kv0 = kv_min; kv0 <= kv_max; kv0 += kFlashBkv) {
        simdgroup_matrix<float, 8, 8> S_acc[3];
        #pragma unroll
        for (uint j = 0u; j < 3u; ++j) {
            S_acc[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }

        // 1a. Q * K^T across head_dim
        for (uint pass = 0u; pass < nPasses; ++pass) {
            flash_load_kv_tile(sKV, K_cache, K_verify, kv0, kv_max, pc.base_pos, swa,
                               isStagedSwa, kvFp16, pc.n_kv_heads, kvh, hd, pass * 256u, dPerPass, t);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint k = 0u; k < dCols; ++k) {
                uint dOff = sg_d * dSlice + k * 8u;
                simdgroup_matrix<half, 8, 8> qm = Q_frag[pass * 8u + k];
                #pragma unroll
                for (uint j = 0u; j < 3u; ++j) {
                    simdgroup_matrix<half, 8, 8> km;
                    simdgroup_load(km, sKV + (j * 8u) * kFlashKvStride + dOff, kFlashKvStride, ulong2(0u, 0u), true);
                    simdgroup_multiply_accumulate(S_acc[j], qm, km, S_acc[j]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        // 1b. Store 4 sg_d partial S_acc (8x24 = 192 floats/sg) into aliased sS_part -> 1-barrier online softmax!
        #pragma unroll
        for (uint j = 0u; j < 3u; ++j) {
            simdgroup_store(S_acc[j], sS_part + sg * 192u + j * 8u, 24u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint it = 0u; it < 2u; ++it) {
            uint r      = it * 8u + sg;
            uint qi     = q0 + r;
            uint qPos   = pc.base_pos + qi;
            uint winMin = (swa > 0u && (qPos + 1u) > swa) ? ((qPos + 1u) - swa) : 0u;
            uint p      = kv0 + lane;
            uint sgBase = it * 4u;

            bool valid = (lane < kFlashBkv) && (qi < pc.batch) && (p <= qPos) && (p >= winMin) && (p <= kv_max);
            float score = -1e30f;
            if (valid) {
                uint rowOff = sg * 24u + lane;
                float rawS = sS_part[(sgBase + 0u) * 192u + rowOff]
                           + sS_part[(sgBase + 1u) * 192u + rowOff]
                           + sS_part[(sgBase + 2u) * 192u + rowOff]
                           + sS_part[(sgBase + 3u) * 192u + rowOff];
                score = apply_softcap(rawS, pc.softcap);
            }

            float rowMax = simd_max(score);
            float mOld   = sM[r];
            float mNew   = max(mOld, rowMax);
            float alpha  = (mOld > -1e29f && mNew > mOld) ? exp(mOld - mNew) : 1.0f;
            float w      = (valid && mNew > -1e29f) ? exp(score - mNew) : 0.0f;
            float rowSum = simd_sum(w);

            if (lane < kFlashBkv) {
                sP[r * kFlashPStride + lane] = half(w);
            }
            if (lane == 0u) {
                sM[r] = mNew;
                sL[r] = sL[r] * alpha + rowSum;
                sDiag[it * 64u + sg * 9u] = alpha;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Rescale O_acc ONLY when any row in this sg_q updated its max (0 extra barriers!)
        uint db = sg_q * 64u;
        bool needRescale = (sDiag[db + 0u]  != 1.0f) || (sDiag[db + 9u]  != 1.0f) ||
                           (sDiag[db + 18u] != 1.0f) || (sDiag[db + 27u] != 1.0f) ||
                           (sDiag[db + 36u] != 1.0f) || (sDiag[db + 45u] != 1.0f) ||
                           (sDiag[db + 54u] != 1.0f) || (sDiag[db + 63u] != 1.0f);
        if (needRescale) {
            simdgroup_matrix<float, 8, 8> dm;
            simdgroup_load(dm, sDiag + db, 8u);
            for (uint pass = 0u; pass < nPasses; ++pass) {
                for (uint k = 0u; k < dCols; ++k) {
                    simdgroup_multiply(O_acc[pass * 8u + k], dm, O_acc[pass * 8u + k]);
                }
            }
        }

        // 1c. P[16, 24] * V[24, head_dim] -> O_acc
        simdgroup_matrix<half, 8, 8> P_frag[3];
        #pragma unroll
        for (uint j = 0u; j < 3u; ++j) {
            simdgroup_load(P_frag[j], sP + (sg_q * 8u) * kFlashPStride + j * 8u, kFlashPStride);
        }

        for (uint pass = 0u; pass < nPasses; ++pass) {
            flash_load_kv_tile(sKV, V_cache, V_verify, kv0, kv_max, pc.base_pos, swa,
                               isStagedSwa, kvFp16, pc.n_kv_heads, kvh, hd, pass * 256u, dPerPass, t);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (uint j = 0u; j < 3u; ++j) {
                simdgroup_matrix<half, 8, 8> pm = P_frag[j];
                for (uint k = 0u; k < dCols; ++k) {
                    uint dOff = sg_d * dSlice + k * 8u;
                    simdgroup_matrix<half, 8, 8> vm;
                    simdgroup_load(vm, sKV + (j * 8u) * kFlashKvStride + dOff, kFlashKvStride);
                    simdgroup_multiply_accumulate(O_acc[pass * 8u + k], pm, vm, O_acc[pass * 8u + k]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    // 2. Final normalize O /= sL[r] using sDiag (off-diagonals already 0!) and write coalesced output
    if (t < 16u) {
        uint qg = t >> 3u;
        uint rr = t & 7u;
        float lv = sL[t];
        sDiag[qg * 64u + rr * 9u] = (lv > 0.0f) ? (1.0f / lv) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_matrix<float, 8, 8> invDm;
    simdgroup_load(invDm, sDiag + sg_q * 64u, 8u);
    uint outStride = pc.n_heads * hd;

    for (uint pass = 0u; pass < nPasses; ++pass) {
        uint dBase = pass * 256u;
        for (uint k = 0u; k < dCols; ++k) {
            simdgroup_matrix<float, 8, 8> normTile;
            simdgroup_multiply(normTile, invDm, O_acc[pass * 8u + k]);
            uint dOff = dBase + sg_d * dSlice + k * 8u;
            uint bm   = q0 + sg_q * 8u;
            if ((bm + 8u) <= pc.batch) {
                simdgroup_store(normTile, Out + ulong(bm * pc.n_heads + qh) * ulong(hd) + ulong(dOff), outStride);
            } else {
                threadgroup float* stage = sS_part + sg * 64u;
                simdgroup_store(normTile, stage, 8u);
                simdgroup_barrier(mem_flags::mem_threadgroup);
                for (uint i = lane; i < 64u; i += 32u) {
                    uint r = i >> 3u;
                    uint c = i & 7u;
                    uint qi = bm + r;
                    if (qi < pc.batch) {
                        Out[ulong(qi * pc.n_heads + qh) * ulong(hd) + ulong(dOff + c)] = stage[i];
                    }
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }
}

#ifdef STRIX_METAL_HAS_TENSOR
// ============================================================================
// 3. Metal 4 Hardware Neural Accelerator FlashAttention-2 Prefill
//    Uses mpp::tensor_ops::matmul2d directly on FP16 device KV tensors (zero K/V TG copies!)
//    Threadgroup memory audit (all <= 32,768 B Apple Silicon cap):
//      - d512 (Q=16, C=64): 16*512*2 + 16*64*4 + 16*64*2 + 64 + 4 = 22,596 B (22.1 KiB)
//      - d256 (Q=32, C=64): 32*256*2 + 32*64*4 + 32*64*2 + 128 + 4 = 28,804 B (28.1 KiB)
//      - d128 (Q=32, C=64): 32*128*2 + 32*64*4 + 32*64*2 + 128 + 4 = 20,612 B (20.1 KiB)
//      - d64  (Q=32, C=64): 32*64*2  + 32*64*4 + 32*64*2 + 128 + 4 = 16,516 B (16.1 KiB)
// ============================================================================
template<short DK, short Q, short C = 64, short NSG = 8>
kernel void gemma4_flash_attn_tensor(
    constant Gemma4AttnParams& pc   [[buffer(0)]],
    const device float* Q_in        [[buffer(1)]],
    const device float* K_cache     [[buffer(2)]],
    const device float* V_cache     [[buffer(3)]],
    const device float* K_verify    [[buffer(4)]],
    const device float* V_verify    [[buffer(5)]],
    const device uint*  tree_mask   [[buffer(6)]],
    const device uint*  node_pos    [[buffer(7)]],
    device float*       Out         [[buffer(8)]],
    uint3  tgid                     [[threadgroup_position_in_grid]],
    ushort t                        [[thread_index_in_threadgroup]],
    ushort sg                       [[simdgroup_index_in_threadgroup]],
    ushort lane                     [[thread_index_in_simdgroup]])
{
    (void)tree_mask;
    (void)node_pos;

    constexpr short NW = 32;
    constexpr short NT = NW * NSG;
    constexpr short NQ = Q / NSG;
    constexpr short NC = C / NW;
    static_assert((uint(Q) * uint(DK) * sizeof(half) +
                   uint(Q) * uint(C) * sizeof(float) +
                   uint(Q) * uint(C) * sizeof(half) +
                   uint(Q) * sizeof(float) + sizeof(int)) <= 32768u,
                  "gemma4_flash_attn_tensor exceeds 32 KiB threadgroup cap");

    threadgroup half  sq[Q * DK];
    threadgroup float ss[Q * C];
    threadgroup half  sp[Q * C];
    threadgroup float sr[Q];
    threadgroup int   sf[1];

    const uint q0 = tgid.x * uint(Q);
    const uint qh = tgid.y;
    if (q0 >= pc.batch || qh >= pc.n_heads) return;

    const uint groupSize   = max(1u, pc.n_heads / pc.n_kv_heads);
    const uint kvh         = qh / groupSize;
    const uint kvStride    = pc.n_kv_heads * uint(DK);
    const uint kvhOff      = kvh * uint(DK);
    const uint swa         = pc.sliding_window;
    const bool isStagedSwa = (pc.flags & 1u) != 0u;

    // 0. Stage Q[q0..q0+Q-1, 0..DK-1] * attn_scale into threadgroup half sq
    const device float4* Q4 = (const device float4*)Q_in;
    threadgroup half4*   sq4 = (threadgroup half4*)sq;
    constexpr uint kDk4 = uint(DK) >> 2u;
    for (uint i = t; i < uint(Q) * kDk4; i += uint(NT)) {
        const uint r  = i / kDk4;
        const uint c4 = i - r * kDk4;
        const uint qi = q0 + r;
        half4 hv = half4(0.0h);
        if (qi < pc.batch) {
            const ulong qOff4 = ulong(qi * pc.n_heads + qh) * ulong(kDk4) + ulong(c4);
            hv = half4(Q4[qOff4] * pc.attn_scale);
        }
        sq4[i] = hv;
    }

    float M[NQ];
    float S[NQ];
    #pragma unroll
    for (short jj = 0; jj < NQ; ++jj) {
        M[jj] = -1e30f;
        S[jj] = 0.0f;
    }
    if (t == 0u) sf[0] = 0;

    auto tq = tensor(sq, dextents<int32_t, 2>(DK, Q));
    auto ts = tensor(ss, dextents<int32_t, 2>(C,  Q));

    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(
            Q, C, DK, false, true, false,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply),
        execution_simdgroups<NSG>> mm_qk;

    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(
            Q, DK, static_cast<int>(dynamic_extent), false, false, false,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
        execution_simdgroups<NSG>> mm_pv;

    device half* Kc = (device half*)K_cache;
    device half* Vc = (device half*)V_cache;
    device half* Kv = (device half*)K_verify;
    device half* Vv = (device half*)V_verify;

    auto tp_proto = tensor(sp, dextents<int32_t, 2>(C, Q), array<int, 2>({1, C}));
    auto tv_proto = tensor(Vc, dextents<int32_t, 2>(DK, C), array<int, 2>({1, int(kvStride)}));
    auto co = mm_pv.template get_destination_cooperative_tensor<decltype(tp_proto), decltype(tv_proto), float>();
    #pragma unroll
    for (short i = 0; i < co.get_capacity(); ++i) {
        if (co.is_valid_element(i)) co[i] = 0.0f;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 1. Build up to 3 contiguous zero-copy physical KV segments covering [kv_min .. kv_max]
    const uint qFirstPos = pc.base_pos + q0;
    const uint qLastIdx  = min(q0 + uint(Q), pc.batch) - 1u;
    const uint kv_max    = pc.base_pos + qLastIdx;
    const uint kv_min    = (swa > 0u && (qFirstPos + 1u) > swa) ? ((qFirstPos + 1u) - swa) : 0u;

    device half* kSeg[3];
    device half* vSeg[3];
    uint logStart[3];
    uint segLen[3];
    uint nSegs = 0u;

    if (!isStagedSwa && swa == 0u) {
        kSeg[0]     = Kc + ulong(kv_min) * ulong(kvStride) + ulong(kvhOff);
        vSeg[0]     = Vc + ulong(kv_min) * ulong(kvStride) + ulong(kvhOff);
        logStart[0] = kv_min;
        segLen[0]   = kv_max - kv_min + 1u;
        nSegs       = 1u;
    } else {
        const uint committedEnd = isStagedSwa ? pc.base_pos : (kv_max + 1u);
        if (kv_min < committedEnd) {
            const uint rem = committedEnd - kv_min;
            const uint s0  = (swa > 0u) ? (kv_min % swa) : kv_min;
            const uint l0  = (swa > 0u) ? min(rem, swa - s0) : rem;
            kSeg[nSegs]     = Kc + ulong(s0) * ulong(kvStride) + ulong(kvhOff);
            vSeg[nSegs]     = Vc + ulong(s0) * ulong(kvStride) + ulong(kvhOff);
            logStart[nSegs] = kv_min;
            segLen[nSegs]   = l0;
            nSegs++;
            if (rem > l0) {
                kSeg[nSegs]     = Kc + ulong(kvhOff);
                vSeg[nSegs]     = Vc + ulong(kvhOff);
                logStart[nSegs] = kv_min + l0;
                segLen[nSegs]   = rem - l0;
                nSegs++;
            }
        }
        if (isStagedSwa && kv_max >= pc.base_pos) {
            const uint vStart = max(kv_min, pc.base_pos);
            const uint vOff   = vStart - pc.base_pos;
            kSeg[nSegs]     = Kv + ulong(vOff) * ulong(kvStride) + ulong(kvhOff);
            vSeg[nSegs]     = Vv + ulong(vOff) * ulong(kvStride) + ulong(kvhOff);
            logStart[nSegs] = vStart;
            segLen[nSegs]   = kv_max - vStart + 1u;
            nSegs++;
        }
    }

    int iter_id = 0;
    for (uint seg = 0u; seg < nSegs; ++seg) {
        for (uint off = 0u; off < segLen[seg]; off += uint(C)) {
            const uint validC = min(uint(C), segLen[seg] - off);
            const uint kv0    = logStart[seg] + off;
            iter_id++;

            // 1a. Q[Q, DK] * K[validC, DK]^T -> ss[Q, C] on M6 Neural Accelerators
            {
                auto tk = tensor(kSeg[seg] + ulong(off) * ulong(kvStride),
                                 dextents<int32_t, 2>(DK, int(validC)),
                                 array<int, 2>({1, int(kvStride)}));
                mm_qk.run(tq, tk, ts);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // 1b. Causal + SWA masked online softmax with lazy rescaling (+8.0f fits half!)
            #pragma unroll
            for (short jj = 0; jj < NQ; ++jj) {
                const short j      = jj * NSG + short(sg);
                const uint  qi     = q0 + uint(j);
                const uint  qPos   = pc.base_pos + qi;
                const uint  winMin = (swa > 0u && (qPos + 1u) > swa) ? ((qPos + 1u) - swa) : 0u;

                float s[NC];
                bool  v[NC];
                float rowMax = -1e30f;
                #pragma unroll
                for (short ii = 0; ii < NC; ++ii) {
                    const uint col = uint(ii * NW) + uint(lane);
                    const uint p   = kv0 + col;
                    const bool valid = (col < validC) && (qi < pc.batch) && (p <= qPos) && (p >= winMin) && (p <= kv_max);
                    v[ii] = valid;
                    const float val = valid ? apply_softcap(ss[j * C + int(col)], pc.softcap) : -1e30f;
                    s[ii] = val;
                    rowMax = max(rowMax, val);
                }
                rowMax = simd_max(rowMax);

                float ms = 1.0f;
                if (rowMax > -1e29f && rowMax > M[jj] + 8.0f) {
                    ms    = (M[jj] > -1e29f) ? exp(M[jj] - rowMax) : 0.0f;
                    M[jj] = rowMax;
                    if (lane == 0u) sf[0] = iter_id;
                }

                float sum = 0.0f;
                #pragma unroll
                for (short ii = 0; ii < NC; ++ii) {
                    const uint col = uint(ii * NW) + uint(lane);
                    const half pval = (v[ii] && M[jj] > -1e29f) ? half(exp(s[ii] - M[jj])) : half(0.0h);
                    sp[j * C + int(col)] = pval;
                    sum += float(pval);
                }
                S[jj] = S[jj] * ms + simd_sum(sum);
                if (lane == 0u) sr[j] = ms;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // 1c. Lazy O_acc rescale + P[Q, validC] * V[validC, DK] -> co
            if (sf[0] == iter_id) {
                #pragma unroll
                for (short i = 0; i < co.get_capacity(); ++i) {
                    if (co.is_valid_element(i)) {
                        co[i] *= sr[co.get_multidimensional_index(i)[1]];
                    }
                }
            }
            {
                auto tp_v = tensor(sp, dextents<int32_t, 2>(int(validC), Q), array<int, 2>({1, C}));
                auto tv   = tensor(vSeg[seg] + ulong(off) * ulong(kvStride),
                                   dextents<int32_t, 2>(DK, int(validC)),
                                   array<int, 2>({1, int(kvStride)}));
                mm_pv.run(tp_v, tv, co);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    // 2. Final normalize & clipped cooperative tensor store
    #pragma unroll
    for (short jj = 0; jj < NQ; ++jj) {
        const short j = jj * NSG + short(sg);
        if (lane == 0u) sr[j] = (S[jj] > 0.0f) ? (1.0f / S[jj]) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    #pragma unroll
    for (short i = 0; i < co.get_capacity(); ++i) {
        if (co.is_valid_element(i)) {
            co[i] *= sr[co.get_multidimensional_index(i)[1]];
        }
    }

    const int tileQ = int(min(uint(Q), pc.batch - q0));
    device float* pdst = Out + ulong(q0 * pc.n_heads + qh) * ulong(DK);
    auto td = tensor(pdst, dextents<int32_t, 2>(DK, tileQ), array<int, 2>({1, int(pc.n_heads * uint(DK))}));
    co.store(td);
}

typedef decltype(gemma4_flash_attn_tensor<256, 32>) gemma4_flash_attn_tensor_t;
template [[host_name("gemma4_flash_attn_tensor_d64")]]  kernel gemma4_flash_attn_tensor_t gemma4_flash_attn_tensor<64,  32>;
template [[host_name("gemma4_flash_attn_tensor_d128")]] kernel gemma4_flash_attn_tensor_t gemma4_flash_attn_tensor<128, 32>;
template [[host_name("gemma4_flash_attn_tensor_d256")]] kernel gemma4_flash_attn_tensor_t gemma4_flash_attn_tensor<256, 32>;
template [[host_name("gemma4_flash_attn_tensor_d512")]] kernel gemma4_flash_attn_tensor_t gemma4_flash_attn_tensor<512, 16>;
#endif
