// Apple Silicon Metal Compute Kernel: MoE Router (Softmax + Top-K + Renorm + Optional Shared Gate + Token-Grouped Scatter)
// Supports both Qwen4/Nemochonk (n_experts=256, top_k=8) and Gemma 4 26B-A4B (n_experts=128, top_k=8, renorm).
//
// Threadgroup memory audit:
//   sVal[256]    float       : 1,024 B
//   sIdx[256]    uint        : 1,024 B
//   sRed[8]      float       :    32 B
//   sRedU[8]     uint        :    32 B
//   sCounts[256] atomic_uint : 1,024 B
//   sStarts[256] atomic_uint : 1,024 B
//   sImp[256]    float       : 1,024 B
//   sKeep[256]   uint        : 1,024 B
//   TOTAL                    = 6,208 bytes (<= 32,768 bytes Apple Silicon cap)
//
// Dispatch:
//   Mode 0: threadgroups = (batch, 1, 1), threadsPerThreadgroup = (256, 1, 1)
//   Mode 1: threadgroups = (1, 1, 1),     threadsPerThreadgroup = (256, 1, 1)

#include <metal_stdlib>
#include <metal_simdgroup>
#include <metal_atomic>
using namespace metal;

struct MoeRouterParams {
    uint  mode;          // 0 = softmax + topk, 1 = cooperative histogram + scatter
    uint  batch;
    uint  n_experts;     // <= 256 (e.g. 128 for Gemma 4, 256 for Qwen 4)
    uint  top_k;         // <= 16  (e.g. 8)
    uint  d_model;
    uint  moe_ffn;
    uint  adaptive_k_min;
    uint  moe_spec_budget;
    float adaptive_k_thr;
    uint  flags;         // bit 0: compute shared_gate, bit 1: renorm top-k weights (default 1)
};

constant uint kMoeRouterTgBytes =
      256u * sizeof(float)
    + 256u * sizeof(uint)
    + 8u   * sizeof(float)
    + 8u   * sizeof(uint)
    + 256u * sizeof(uint)
    + 256u * sizeof(uint)
    + 256u * sizeof(float)
    + 256u * sizeof(uint);
static_assert(kMoeRouterTgBytes == 6208u && kMoeRouterTgBytes <= 32768u,
              "moe_router threadgroup memory exceeds 32 KiB limit");

inline float wg_max(float v, uint t, uint sg, uint lane, threadgroup float sRed[8]) {
    float m = simd_max(v);
    if (lane == 0u) sRed[sg] = m;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = (t < 8u) ? sRed[t] : -1e30f;
    tot = simd_max(tot);
    if (t == 0u) sRed[0] = tot;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return sRed[0];
}

inline float wg_sum(float v, uint t, uint sg, uint lane, threadgroup float sRed[8]) {
    float s = simd_sum(v);
    if (lane == 0u) sRed[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = (t < 8u) ? sRed[t] : 0.0f;
    tot = simd_sum(tot);
    if (t == 0u) sRed[0] = tot;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return sRed[0];
}

kernel void moe_router(
    constant MoeRouterParams& pc             [[buffer(0)]],
    const device float*       router_logits  [[buffer(1)]], // mode0: [B, n_experts]
    const device float*       mixed_x        [[buffer(2)]], // mode0: [B, d_model]
    const device float*       sh_gate_w      [[buffer(3)]], // mode0: [d_model]
    device uint*              topk_ids       [[buffer(4)]], // [B, top_k]
    device float*             topk_weights   [[buffer(5)]], // [B, top_k]
    device uint*              topk_active_k  [[buffer(6)]], // [B]
    device float*             shared_gate    [[buffer(7)]], // [B]
    device uint*              group_expert   [[buffer(8)]], // mode1: [n_experts]
    device uint*              group_start    [[buffer(9)]], // mode1: [n_experts]
    device uint*              group_count    [[buffer(10)]],// mode1: [n_experts]
    device uint*              sorted_pairs   [[buffer(11)]],// mode1: [B * top_k]
    device uint*              sorted_toks    [[buffer(12)]],// mode1: [B * top_k]
    device uint*              group_meta     [[buffer(13)]],// mode1: [4] ([0]=nGroups, [1]=totalPairs)
    uint3 tgid                               [[threadgroup_position_in_grid]],
    uint  t                                  [[thread_index_in_threadgroup]],
    uint  sg                                 [[simdgroup_index_in_threadgroup]],
    uint  lane                               [[thread_index_in_simdgroup]])
{
    threadgroup float       sVal[256];
    threadgroup uint        sIdx[256];
    threadgroup float       sRed[8];
    threadgroup uint        sRedU[8];
    threadgroup atomic_uint sCounts[256];
    threadgroup atomic_uint sStarts[256];
    threadgroup float       sImp[256];
    threadgroup uint        sKeep[256];

    uint E = min(pc.n_experts, 256u);
    uint K = min(pc.top_k, 16u);

    if (pc.mode == 0u) {
        uint b = tgid.x;
        if (b >= pc.batch) return;

        bool valid_e = (t < E);
        float x = valid_e ? router_logits[b * E + t] : -1e30f;
        float m = wg_max(x, t, sg, lane, sRed);
        float ex = valid_e ? exp(x - m) : 0.0f;
        float invSum = 1.0f / max(wg_sum(ex, t, sg, lane, sRed), 1e-30f);
        float p = valid_e ? (ex * invSum) : -1.0f;

        sVal[t] = p;
        sIdx[t] = t;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint  topId[16];
        float topP[16];
        float curP = p;
        for (uint k = 0u; k < K; ++k) {
            float best = wg_max(curP, t, sg, lane, sRed);
            uint cand  = (valid_e && curP == best) ? t : 999u;
            uint win   = simd_min(cand);
            if (lane == 0u) sRedU[sg] = win;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint gwin = (t < 8u) ? sRedU[t] : 999u;
            gwin = simd_min(gwin);
            if (t == 0u) sRedU[0] = (gwin < E) ? gwin : 0u;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint chosen = sRedU[0];
            topId[k] = chosen;
            topP[k]  = isnan(best) ? 0.0f : max(best, 0.0f);
            if (t == chosen) curP = -1.0f;
        }

        float shLogit = 0.0f;
        if ((pc.flags & 1u) != 0u) {
            float sdot = 0.0f;
            uint xOff = b * pc.d_model;
            for (uint i = t; i < pc.d_model; i += 256u) {
                sdot = fma(mixed_x[xOff + i], sh_gate_w[i], sdot);
            }
            shLogit = wg_sum(sdot, t, sg, lane, sRed);
        }

        if (t == 0u) {
            float sumK = 0.0f;
            for (uint k = 0u; k < K; ++k) sumK += topP[k];

            uint actK = K;
            if (pc.adaptive_k_thr < 0.9999f && pc.adaptive_k_min < K && sumK > 0.0f) {
                float cum = 0.0f;
                uint minK = clamp(pc.adaptive_k_min, 1u, K);
                for (uint k = 0u; k < K; ++k) {
                    cum += topP[k];
                    if (k + 1u >= minK && (cum / sumK) >= pc.adaptive_k_thr) {
                        actK = k + 1u;
                        break;
                    }
                }
            }

            bool renorm = ((pc.flags & 2u) != 0u) || (pc.flags == 0u);
            float sumAct = 0.0f;
            for (uint k = 0u; k < actK; ++k) sumAct += topP[k];
            float invNorm = renorm ? (1.0f / max(sumAct, 6.103515625e-5f)) : 1.0f;

            for (uint k = 0u; k < K; ++k) {
                topk_ids[b * K + k]     = topId[k];
                topk_weights[b * K + k] = (k < actK) ? (topP[k] * invNorm) : 0.0f;
            }
            topk_active_k[b] = actK;
            if ((pc.flags & 1u) != 0u) {
                shared_gate[b] = 1.0f / (1.0f + exp(-shLogit));
            }
        }
    } else {
        // Mode 1: Cooperative LDS histogram + scatter
        atomic_store_explicit(&sCounts[t], 0u, memory_order_relaxed);
        atomic_store_explicit(&sStarts[t], 0u, memory_order_relaxed);
        sKeep[t] = 0u;
        sImp[t]  = -1.0f;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint totalPairs = pc.batch * K;
        if (pc.moe_spec_budget == 0u) {
            for (uint p = t; p < totalPairs; p += 256u) {
                uint b = p / K;
                uint k = p - b * K;
                if (k < topk_active_k[b]) {
                    uint e = topk_ids[p];
                    if (e < E) {
                        atomic_fetch_add_explicit(&sCounts[e], 1u, memory_order_relaxed);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        } else {
            uint myCount = 0u;
            float myImp = 0.0f;
            bool mandatory = false;
            if (t < E) {
                for (uint b = 0u; b < pc.batch; ++b) {
                    uint ak = topk_active_k[b];
                    for (uint k = 0u; k < ak; ++k) {
                        uint e = topk_ids[b * K + k];
                        if (e == t) {
                            myCount++;
                            myImp += topk_weights[b * K + k];
                            if (k < 2u) mandatory = true;
                        }
                    }
                }
            }
            atomic_store_explicit(&sCounts[t], myCount, memory_order_relaxed);
            sImp[t]  = (myCount > 0u) ? (mandatory ? (1e6f + myImp) : myImp) : -1.0f;
            sKeep[t] = (myCount > 0u) ? 1u : 0u;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (t == 0u) {
                uint totalActive = 0u;
                for (uint e = 0u; e < E; ++e) totalActive += sKeep[e];
                if (totalActive > pc.moe_spec_budget) {
                    uint toDrop = totalActive - pc.moe_spec_budget;
                    for (uint d = 0u; d < toDrop; ++d) {
                        float minV = 1e30f;
                        uint  minE = 0u;
                        for (uint e = 0u; e < E; ++e) {
                            if (sKeep[e] == 1u && sImp[e] < minV) {
                                minV = sImp[e];
                                minE = e;
                            }
                        }
                        sKeep[minE] = 0u;
                        atomic_store_explicit(&sCounts[minE], 0u, memory_order_relaxed);
                    }
                    for (uint b = 0u; b < pc.batch; ++b) {
                        uint ak = topk_active_k[b];
                        float s = 0.0f;
                        for (uint k = 0u; k < ak; ++k) {
                            uint e = topk_ids[b * K + k];
                            if (sKeep[e] == 0u) topk_weights[b * K + k] = 0.0f;
                            else                s += topk_weights[b * K + k];
                        }
                        if (s > 0.0f) {
                            float inv = 1.0f / s;
                            for (uint k = 0u; k < ak; ++k) topk_weights[b * K + k] *= inv;
                        }
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (t == 0u) {
            uint g = 0u;
            uint off = 0u;
            for (uint e = 0u; e < E; ++e) {
                uint c = atomic_load_explicit(&sCounts[e], memory_order_relaxed);
                if (c > 0u) {
                    group_expert[g] = e;
                    group_start[g]  = off;
                    group_count[g]  = c;
                    atomic_store_explicit(&sStarts[e], off, memory_order_relaxed);
                    off += c;
                    ++g;
                }
            }
            group_meta[0] = g;
            group_meta[1] = off;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint p = t; p < totalPairs; p += 256u) {
            uint b = p / K;
            uint k = p - b * K;
            if (k < topk_active_k[b] && topk_weights[p] > 0.0f) {
                uint e = topk_ids[p];
                if (e < E) {
                    uint pos = atomic_fetch_add_explicit(&sStarts[e], 1u, memory_order_relaxed);
                    sorted_pairs[pos] = p;
                    sorted_toks[pos]  = b;
                }
            }
        }
    }
}
