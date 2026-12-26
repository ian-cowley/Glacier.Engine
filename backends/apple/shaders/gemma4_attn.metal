// Apple Silicon Metal Compute Kernel: Gemma 4 Alternating SWA / Global Causal & 16-Node DraftTree Attention
// Barrier-free 4-simdgroup split-K online softmax with vectorized float4 KV loads:
//   - Each simdgroup (32 lanes) independently sweeps KV positions p += 4 using hardware simd_sum (0 barriers in loop).
//   - Single final threadgroup merge across the 4 simdgroups writes coalesced float4 output.
// Threadgroup memory audit:
//   sM[4] (16 B) + sL[4] (16 B) + sAcc[4 * 512] (8,192 B) = 8,224 bytes (<= 32,768 bytes Apple Silicon cap).
// Dispatch: threadgroups = (batch * n_heads, 1, 1), threadsPerThreadgroup = (128, 1, 1).

#include <metal_stdlib>
#include <metal_simdgroup>
using namespace metal;

struct Gemma4AttnParams {
    uint  n_heads;
    uint  n_kv_heads;
    uint  head_dim;       // <= 512, multiple of 4
    uint  base_pos;
    uint  batch;
    uint  sliding_window; // 0 = global linear KV, >0 = SWA ring capacity
    uint  flags;          // bit0: is_tree_verify, bit1: single_verify_node (_pad=node_idx), bit2: has_tree_mask, bit3: has_node_pos, bit4: only_committed_kv
    float attn_scale;     // 1.0f for Gemma 4
    float softcap;        // >0 = logit softcap, 0 = disabled
    uint  _pad;
};

constant uint kGemma4AttnTgBytes = 4u * sizeof(float) + 4u * sizeof(float) + 4u * 512u * sizeof(float);
static_assert(kGemma4AttnTgBytes == 8224u && kGemma4AttnTgBytes <= 32768u,
              "gemma4_attn exceeds 32 KiB threadgroup cap");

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
    const device float4* Kv4 = (const device float4*)K_verify;
    const device float4* Vv4 = (const device float4*)V_verify;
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
    // Each of the 4 simdgroups sweeps p = winStart + sg, +4, +8 ... with ZERO barriers!
    uint committedEnd = (isTree || onlyCommitted) ? pc.base_pos : (qPos + 1u);
    uint swa = pc.sliding_window;
    uint kvStride4 = pc.n_kv_heads * hd4;
    uint kvhOff4   = kvh * hd4;

    if (nSteps == 2u) {
        // Fast unrolled specialization for head_dim == 256 (Gemma 4 SWA layers)
        uint d0 = lane;
        uint d1 = lane + 32u;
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
    } else if (nSteps == 4u) {
        // Fast unrolled specialization for head_dim == 512 (Gemma 4 Global layers)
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
                if (d4 < hd4) dp += dot(qv[s], Kc4[kvOff4 + d4]);
            }
            float score = apply_softcap(simd_sum(dp), pc.softcap);
            float mNew  = max(mVal, score);
            float alpha = exp(mVal - mNew);
            float w     = exp(score - mNew);
            lVal = lVal * alpha + w;
            for (uint s = 0u; s < nSteps; ++s) {
                uint d4 = lane + s * 32u;
                if (d4 < hd4) acc[s] = fma(Vc4[kvOff4 + d4], float4(w), acc[s] * alpha);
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
                    if (d4 < hd4) dp += dot(qv[s], Kv4[kvOff4 + d4]);
                }
                float score = apply_softcap(simd_sum(dp), pc.softcap);
                float mNew  = max(mVal, score);
                float alpha = exp(mVal - mNew);
                float w     = exp(score - mNew);
                lVal = lVal * alpha + w;
                for (uint s = 0u; s < nSteps; ++s) {
                    uint d4 = lane + s * 32u;
                    if (d4 < hd4) acc[s] = fma(Vv4[kvOff4 + d4], float4(w), acc[s] * alpha);
                }
                mVal = mNew;
            }
        } else {
            // Causal staged SWA prefill (supports arbitrary batch size, e.g. 64)
            uint nNodes = tok + 1u;
            for (uint rel = sg; rel < nNodes; rel += 4u) {
                uint rPos = pc.base_pos + rel;
                if (rPos < winStart) continue;

                ulong kvOff4 = ulong(rel) * ulong(kvStride4) + ulong(kvhOff4);
                float dp = 0.0f;
                for (uint s = 0u; s < nSteps; ++s) {
                    uint d4 = lane + s * 32u;
                    if (d4 < hd4) dp += dot(qv[s], Kv4[kvOff4 + d4]);
                }
                float score = apply_softcap(simd_sum(dp), pc.softcap);
                float mNew  = max(mVal, score);
                float alpha = exp(mVal - mNew);
                float w     = exp(score - mNew);
                lVal = lVal * alpha + w;
                for (uint s = 0u; s < nSteps; ++s) {
                    uint d4 = lane + s * 32u;
                    if (d4 < hd4) acc[s] = fma(Vv4[kvOff4 + d4], float4(w), acc[s] * alpha);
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
