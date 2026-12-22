// Apple Silicon Metal Compute Kernel: Gemma 4 Alternating SWA / Global Causal & 16-Node DraftTree Attention
// Port of shaders/gemma4_attn.comp with separate verify KV slots and ring-buffer SWA.
// Threadgroup memory audit:
//   sRed[8] = 8 * 4 B = 32 bytes (<= 32,768 bytes Apple Silicon cap).
// Dispatch: threadgroups = (batch * n_heads, 1, 1), threadsPerThreadgroup = (128, 1, 1).

#include <metal_stdlib>
#include <metal_simdgroup>
using namespace metal;

struct Gemma4AttnParams {
    uint  n_heads;
    uint  n_kv_heads;
    uint  head_dim;       // <= 512
    uint  base_pos;
    uint  batch;
    uint  sliding_window; // 0 = global linear KV, >0 = SWA ring capacity
    uint  flags;          // bit0: is_tree_verify, bit1: single_verify_node (_pad=node_idx), bit2: has_tree_mask, bit3: has_node_pos
    float attn_scale;     // 1.0f for Gemma 4
    float softcap;        // >0 = logit softcap, 0 = disabled
    uint  _pad;
};

constant uint kGemma4AttnTgBytes = 8u * sizeof(float);
static_assert(kGemma4AttnTgBytes == 32u && kGemma4AttnTgBytes <= 32768u,
              "gemma4_attn exceeds 32 KiB threadgroup cap");

inline float wg_sum_128(float v, uint t, uint sg, uint lane, threadgroup float sRed[8]) {
    float s = simd_sum(v);
    if (lane == 0u) sRed[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = (t < 4u) ? sRed[t] : 0.0f;
    tot = simd_sum(tot);
    if (t == 0u) sRed[0] = tot;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return sRed[0];
}

inline float apply_softcap(float s, float softcap) {
    if (softcap <= 0.0f) return s;
    float r = s / softcap;
    if (r > 15.0f) return softcap;
    if (r < -15.0f) return -softcap;
    return softcap * tanh(r);
}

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
    threadgroup float sRed[8]; // 32 bytes

    uint wg  = tgid.x;
    uint tok = wg / pc.n_heads;
    uint qh  = wg - tok * pc.n_heads;
    if (tok >= pc.batch) return;

    uint groupSize    = max(1u, pc.n_heads / pc.n_kv_heads);
    uint kvh          = qh / groupSize;
    uint hd           = pc.head_dim;
    bool isTree       = (pc.flags & 1u) != 0u;
    bool isSingleNode = (pc.flags & 2u) != 0u;
    bool hasMask      = (pc.flags & 4u) != 0u;
    bool hasPos       = (pc.flags & 8u) != 0u;
    uint maskIdx      = isSingleNode ? pc._pad : tok;

    uint qPos = pc.base_pos + maskIdx;
    if (isTree && hasPos) {
        qPos = node_pos[maskIdx];
    }

    uint winStart = 0u;
    if (pc.sliding_window > 0u && (qPos + 1u) > pc.sliding_window) {
        winStart = (qPos + 1u) - pc.sliding_window;
    }

    uint qOff = (tok * pc.n_heads + qh) * hd;
    float qv[4];
    float acc[4];
    for (uint s = 0u; s < 4u; ++s) {
        uint d = t + s * 128u;
        qv[s]  = (d < hd) ? (Q[qOff + d] * pc.attn_scale) : 0.0f;
        acc[s] = 0.0f;
    }

    float mVal = -1e30f;
    float lVal = 0.0f;

    // 1. Committed KV cache positions [winStart .. committedEnd - 1]
    uint committedEnd = isTree ? pc.base_pos : (qPos + 1u);
    for (uint p = winStart; p < committedEnd; ++p) {
        uint slot = (pc.sliding_window > 0u) ? (p % pc.sliding_window) : p;
        uint kvOff = (slot * pc.n_kv_heads + kvh) * hd;

        float dotP = 0.0f;
        for (uint s = 0u; s < 4u; ++s) {
            uint d = t + s * 128u;
            if (d < hd) dotP += qv[s] * K_cache[kvOff + d];
        }
        float score = apply_softcap(wg_sum_128(dotP, t, sg, lane, sRed), pc.softcap);
        float mNew  = max(mVal, score);
        float alpha = exp(mVal - mNew);
        float w     = exp(score - mNew);
        lVal = lVal * alpha + w;
        for (uint s = 0u; s < 4u; ++s) {
            uint d = t + s * 128u;
            if (d < hd) acc[s] = acc[s] * alpha + w * V_cache[kvOff + d];
        }
        mVal = mNew;
    }

    // 2. Active DraftTree / staged SWA verify nodes [0 .. nNodes - 1]
    if (isTree) {
        uint mask = (hasMask && maskIdx < 16u) ? tree_mask[maskIdx] : 0xFFFFu;
        uint nNodes = min(isSingleNode ? (maskIdx + 1u) : pc.batch, 16u);
        for (uint rel = 0u; rel < nNodes; ++rel) {
            if (((mask >> rel) & 1u) == 0u) continue;
            uint rPos = hasPos ? node_pos[rel] : (pc.base_pos + rel);
            if (rPos < winStart) continue;

            uint kvOff = (rel * pc.n_kv_heads + kvh) * hd;
            float dotP = 0.0f;
            for (uint s = 0u; s < 4u; ++s) {
                uint d = t + s * 128u;
                if (d < hd) dotP += qv[s] * K_verify[kvOff + d];
            }
            float score = apply_softcap(wg_sum_128(dotP, t, sg, lane, sRed), pc.softcap);
            float mNew  = max(mVal, score);
            float alpha = exp(mVal - mNew);
            float w     = exp(score - mNew);
            lVal = lVal * alpha + w;
            for (uint s = 0u; s < 4u; ++s) {
                uint d = t + s * 128u;
                if (d < hd) acc[s] = acc[s] * alpha + w * V_verify[kvOff + d];
            }
            mVal = mNew;
        }
    }

    float invL = (lVal > 0.0f) ? (1.0f / lVal) : 0.0f;
    for (uint s = 0u; s < 4u; ++s) {
        uint d = t + s * 128u;
        if (d < hd) Out[qOff + d] = acc[s] * invL;
    }
}
