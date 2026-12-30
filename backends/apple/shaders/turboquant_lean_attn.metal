// Apple Silicon Metal 4 Kernels:
//   1. LeanAttention Stream-K Split-Sequence Decode (arXiv:2405.10480):
//      - gemma4_lean_attn_streamk (FP16 / FP32 KV, 8,224 B TG mem)
//      - gemma4_lean_attn_merge   (associative online-softmax merge + optional TurboQuant inverse Pi^T, 2,080 B TG mem)
//   2. True 3-Bit TurboQuant KV Cache (arXiv:2504.19874 + QJL arXiv:2406.03482):
//      - Exact Beta-distribution Lloyd-Max codebooks for head_dim in {64, 128, 256, 512}
//      - K: 2-bit Beta Lloyd-Max MSE + 1-bit QJL unbiased residual inner-product correction
//      - V: 3-bit Beta Lloyd-Max bit-plane packed in rotated domain (inverse-rotated once after merge!)
//      - Packed stride per (pos, kvh): (1 + 3 * (head_dim / 32)) uint32_t words = 52 B (d=128), 100 B (d=256), 196 B (d=512)
//        -> 4.92x - 5.22x compression vs FP16 KV!
//      - turboquant_kv_encode     (2,048 B TG mem)
//      - turboquant_kv_commit     (0 B TG mem)
//      - turboquant_attn_streamk  (12,320 B TG mem <= 16 KiB 2x-occupancy target!)
//
// All kernels strictly enforce <= 32,768 B Apple Silicon threadgroup memory cap via static_assert.

#include <metal_stdlib>
#include <metal_simdgroup>
#include <metal_atomic>
#ifdef STRIX_METAL_HAS_TENSOR
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#endif
using namespace metal;

struct LeanAttnParams {
    uint  n_heads;
    uint  n_kv_heads;
    uint  head_dim;       // 64, 128, 256, or 512
    uint  base_pos;
    uint  batch;
    uint  sliding_window; // 0 = global linear KV, >0 = SWA ring capacity
    uint  flags;          // bit0: is_tree_verify/staged_swa, bit1: single_verify_node (_pad=node_idx),
                          // bit2: has_tree_mask, bit3: has_node_pos, bit4: only_committed_kv,
                          // bit5: kv_fp16, bit6: turboquant_3bit (inverse Pi^T on merge)
    uint  num_ctas;       // persistent Stream-K threadgroup count (<= 128)
    uint  kv_tile;        // Stream-K tile size (default 256)
    uint  max_splits;     // max partial slots per (tok, qh) task (e.g. 16)
    float attn_scale;     // 1.0f for Gemma 4
    float softcap;        // >0 = logit softcap, 0 = disabled
    uint  _pad;           // single_verify_node index when bit1 set
    uint  _pad1;
};

struct TurboQuantEncodeParams {
    uint  n_kv_heads;
    uint  head_dim;       // 64, 128, 256, or 512
    uint  batch;
    uint  base_pos;
    uint  sliding_window; // 0 = linear, >0 = SWA ring capacity
    uint  flags;          // bit0: write to verify buffer [0..batch-1] instead of ring/linear cache
    uint  _pad0;
    uint  _pad1;
};

struct TurboQuantCommitParams {
    uint  n_kv_heads;
    uint  head_dim;
    uint  count;          // number of tokens (batch or n_accept)
    uint  base_pos;
    uint  sliding_window; // 0 = linear, >0 = SWA ring capacity
    uint  flags;          // bit0: use accept_nodes indirection buffer
    uint  _pad0;
    uint  _pad1;
};

constant uint kLeanStreamKTgBytes  = 4u * sizeof(float) + 4u * sizeof(float) + 4u * 512u * sizeof(float) + sizeof(uint);
constant uint kLeanMergeTgBytes    = 512u * sizeof(float) + sizeof(uint);
constant uint kTqEncodeTgBytes     = 512u * sizeof(float) + 4u * sizeof(float);
constant uint kTqStreamKTgBytes    = 512u * sizeof(float) + 512u * sizeof(float) + 4u * 512u * sizeof(float) + 32u + sizeof(uint);

static_assert(kLeanStreamKTgBytes == 8228u  && kLeanStreamKTgBytes <= 32768u, "gemma4_lean_attn_streamk TG cap");
static_assert(kLeanMergeTgBytes   == 2052u  && kLeanMergeTgBytes   <= 32768u, "gemma4_lean_attn_merge TG cap");
static_assert(kTqEncodeTgBytes    == 2064u  && kTqEncodeTgBytes    <= 32768u, "turboquant_kv_encode TG cap");
static_assert(kTqStreamKTgBytes   == 12324u && kTqStreamKTgBytes   <= 16384u, "turboquant_attn_streamk 16 KiB TG target");

// Exact Beta-distribution Lloyd-Max centroids (scaled by sqrt(d)) computed numerically for f(y) ~ (1-y^2)^((d-3)/2)
constant float kBeta2_64[4]  = { -1.500566f, -0.452414f,  0.452414f,  1.500566f };
constant float kBeta2_128[4] = { -1.505941f, -0.452821f,  0.452821f,  1.505941f };
constant float kBeta2_256[4] = { -1.508273f, -0.452846f,  0.452846f,  1.508273f };
constant float kBeta2_512[4] = { -1.510008f, -0.453135f,  0.453135f,  1.510008f };

constant float kBeta3_64[8]  = { -2.113078f, -1.331041f, -0.751995f, -0.244316f,  0.244316f,  0.751995f,  1.331041f,  2.113078f };
constant float kBeta3_128[8] = { -2.134700f, -1.340248f, -0.756223f, -0.245515f,  0.245515f,  0.756223f,  1.340248f,  2.134700f };
constant float kBeta3_256[8] = { -2.145686f, -1.344144f, -0.757731f, -0.246021f,  0.246021f,  0.757731f,  1.344144f,  2.145686f };
constant float kBeta3_512[8] = { -2.152806f, -1.347982f, -0.760219f, -0.247019f,  0.247019f,  0.760219f,  1.347982f,  2.152806f };

// Deterministic Rademacher sign masks for orthogonal Pi = H_d * D_sigma1 / sqrt(d) and S = H_d * D_sigma2 / sqrt(d)
inline float tq_rademacher(uint idx, uint seed) {
    uint x = (idx + 1u) * 0x9E3779B9u ^ seed;
    x ^= x >> 16u;
    x *= 0x85EBCA6Bu;
    x ^= x >> 13u;
    x *= 0xC2B2AE35u;
    x ^= x >> 16u;
    return (x & 1u) ? -1.0f : 1.0f;
}

constant uint kSeedPi  = 0x51A7F3C1u;
constant uint kSeedQjl = 0xD4B9E287u;

inline float tq_beta2_centroid(uint hd, uint idx, float invSqrtD) {
    float c = (hd <= 64u) ? kBeta2_64[idx]
            : (hd <= 128u) ? kBeta2_128[idx]
            : (hd <= 256u) ? kBeta2_256[idx]
                           : kBeta2_512[idx];
    return c * invSqrtD;
}

inline float tq_beta3_centroid(uint hd, uint idx, float invSqrtD) {
    float c = (hd <= 64u) ? kBeta3_64[idx]
            : (hd <= 128u) ? kBeta3_128[idx]
            : (hd <= 256u) ? kBeta3_256[idx]
                           : kBeta3_512[idx];
    return c * invSqrtD;
}

inline uint tq_quant2(float yScaled, uint hd) {
    // Thresholds are midpoints of symmetric Beta Lloyd-Max centroids
    float t_pos = (hd <= 64u)  ? 0.976490f
                : (hd <= 128u) ? 0.979381f
                : (hd <= 256u) ? 0.980560f
                               : 0.981572f;
    if (yScaled < 0.0f) return (yScaled < -t_pos) ? 0u : 1u;
    return (yScaled >= t_pos) ? 3u : 2u;
}

inline uint tq_quant3(float yScaled, uint hd) {
    float b0 = (hd <= 64u) ? 1.722060f : (hd <= 128u) ? 1.737474f : (hd <= 256u) ? 1.744915f : 1.750394f;
    float b1 = (hd <= 64u) ? 1.041518f : (hd <= 128u) ? 1.048236f : (hd <= 256u) ? 1.050938f : 1.054101f;
    float b2 = (hd <= 64u) ? 0.498156f : (hd <= 128u) ? 0.500869f : (hd <= 256u) ? 0.501876f : 0.503619f;
    float a  = fabs(yScaled);
    uint mag = (a < b2) ? 0u : ((a < b1) ? 1u : ((a < b0) ? 2u : 3u));
    return (yScaled < 0.0f) ? (3u - mag) : (4u + mag);
}

// Fast normalized Walsh-Hadamard Transform in threadgroup buffer sBuf[0..hd-1] (128 threads, hd in {64,128,256,512})
inline void tg_fwht_normalized(threadgroup float* sBuf, uint hd, uint t) {
    float invSqrtD = rsqrt(float(hd));
    for (uint step = 1u; step < hd; step <<= 1u) {
        uint halfCount = hd >> 1u;
        for (uint pair = t; pair < halfCount; pair += 128u) {
            uint block = pair / step;
            uint off   = pair - block * step;
            uint i0    = block * (step << 1u) + off;
            uint i1    = i0 + step;
            float a = sBuf[i0];
            float b = sBuf[i1];
            sBuf[i0] = a + b;
            sBuf[i1] = a - b;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint i = t; i < hd; i += 128u) {
        sBuf[i] *= invSqrtD;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

inline float lean_apply_softcap(float s, float softcap) {
    if (softcap <= 0.0f) return s;
    float r = s / softcap;
    if (r > 15.0f) return softcap;
    if (r < -15.0f) return -softcap;
    return softcap * tanh(r);
}

inline float4 lean_load_kv4(const device float* buf, ulong idx4, bool kv_fp16) {
    if (kv_fp16) {
        return float4(((const device half4*)buf)[idx4]);
    }
    return ((const device float4*)buf)[idx4];
}

// ============================================================================
// 1. LeanAttention Stream-K Split-Sequence Decode (FP16 / FP32 KV)
//    Dispatch: threadgroups = (num_ctas, 1, 1), threadsPerThreadgroup = (128, 1, 1).
// ============================================================================
kernel void gemma4_lean_attn_streamk(
    constant LeanAttnParams& pc     [[buffer(0)]],
    const device float* Q           [[buffer(1)]],
    const device float* K_cache     [[buffer(2)]],
    const device float* V_cache     [[buffer(3)]],
    const device float* K_verify    [[buffer(4)]],
    const device float* V_verify    [[buffer(5)]],
    const device uint*  tree_mask   [[buffer(6)]],
    const device uint*  node_pos    [[buffer(7)]],
    device float*       Out         [[buffer(8)]],
    device float*       PartialM    [[buffer(9)]],
    device float*       PartialL    [[buffer(10)]],
    device float*       PartialO    [[buffer(11)]],
    device atomic_uint* TaskCounts  [[buffer(12)]],
    uint3 tgid                      [[threadgroup_position_in_grid]],
    uint  t                         [[thread_index_in_threadgroup]],
    uint  sg                        [[simdgroup_index_in_threadgroup]],
    uint  lane                      [[thread_index_in_simdgroup]])
{
    threadgroup float  sM[4];
    threadgroup float  sL[4];
    threadgroup float4 sAcc[4 * 128]; // 8,192 B
    threadgroup uint   sSlot;

    const uint cid     = tgid.x;
    const uint numCtas = max(1u, pc.num_ctas);
    if (cid >= numCtas) return;

    const uint nTasks   = pc.batch * pc.n_heads;
    const uint hd       = pc.head_dim;
    const uint hd4      = hd >> 2u;
    const uint nSteps   = (hd4 + 31u) >> 5u;
    const uint swa      = pc.sliding_window;
    const uint tileSz   = max(64u, pc.kv_tile);
    const bool isTree        = (pc.flags & 1u) != 0u;
    const bool isSingleNode  = (pc.flags & 2u) != 0u;
    const bool hasMask       = (pc.flags & 4u) != 0u;
    const bool hasPos        = (pc.flags & 8u) != 0u;
    const bool onlyCommitted = (pc.flags & 16u) != 0u;
    const bool kvFp16        = (pc.flags & 32u) != 0u;

    // Uniform KV tile count per task (uses maximum context span across batch for O(1) Stream-K mapping)
    const uint maxCommitted = (isTree || onlyCommitted) ? pc.base_pos : (pc.base_pos + pc.batch);
    const uint maxSpan      = (swa > 0u) ? min(maxCommitted, swa) : maxCommitted;
    const uint tilesPerTask = max(1u, (maxSpan + tileSz - 1u) / tileSz);
    const ulong totalTiles  = ulong(nTasks) * ulong(tilesPerTask);

    const uint tStart = uint((ulong(cid) * totalTiles) / ulong(numCtas));
    const uint tEnd   = uint((ulong(cid + 1u) * totalTiles) / ulong(numCtas));
    if (tStart >= tEnd) return;

    const device float4* Q4   = (const device float4*)Q;
    const device float4* Kc4  = (const device float4*)K_cache;
    const device float4* Vc4  = (const device float4*)V_cache;
    const device half4*  Kc4h = (const device half4*)K_cache;
    const device half4*  Vc4h = (const device half4*)V_cache;
    device float4*       O4   = (device float4*)Out;
    device float4*       PO4  = (device float4*)PartialO;

    const uint groupSize = max(1u, pc.n_heads / pc.n_kv_heads);
    const uint kvStride4 = pc.n_kv_heads * hd4;

    uint curTile = tStart;
    while (curTile < tEnd) {
        const uint taskId   = curTile / tilesPerTask;
        const uint localLo  = curTile - taskId * tilesPerTask;
        const uint taskEnd  = (taskId + 1u) * tilesPerTask;
        const uint runEnd   = min(tEnd, taskEnd);
        const uint localHi  = runEnd - taskId * tilesPerTask;
        const bool fullTask = (localLo == 0u && localHi == tilesPerTask);

        const uint tok     = taskId / pc.n_heads;
        const uint qh      = taskId - tok * pc.n_heads;
        const uint kvh     = qh / groupSize;
        const uint kvhOff4 = kvh * hd4;
        const uint maskIdx = isSingleNode ? pc._pad : tok;

        uint qPos = pc.base_pos + maskIdx;
        if (isTree && hasPos) qPos = node_pos[maskIdx];
        const uint winStart     = (swa > 0u && (qPos + 1u) > swa) ? ((qPos + 1u) - swa) : 0u;
        const uint committedEnd = (isTree || onlyCommitted) ? pc.base_pos : (qPos + 1u);

        const uint pLo = min(winStart + localLo * tileSz, committedEnd);
        const uint pHi = (localHi == tilesPerTask) ? committedEnd : min(winStart + localHi * tileSz, committedEnd);

        const ulong qOff4 = ulong(tok * pc.n_heads + qh) * ulong(hd4);
        float4 qv[4];
        float4 acc[4];
        #pragma unroll
        for (uint s = 0u; s < 4u; ++s) {
            uint d4 = lane + s * 32u;
            qv[s]   = (d4 < hd4) ? (Q4[qOff4 + d4] * pc.attn_scale) : float4(0.0f);
            acc[s]  = float4(0.0f);
        }

        float mVal = -1e30f;
        float lVal = 0.0f;

        if (kvFp16 && nSteps == 2u) {
            uint d0 = lane, d1 = lane + 32u;
            float4 q0 = qv[0], q1 = qv[1];
            float4 a0 = float4(0.0f), a1 = float4(0.0f);
            for (uint p = pLo + sg; p < pHi; p += 4u) {
                uint slot = (swa > 0u) ? (p % swa) : p;
                ulong kvOff4 = ulong(slot) * ulong(kvStride4) + ulong(kvhOff4);
                float dp = dot(q0, float4(Kc4h[kvOff4 + d0])) + dot(q1, float4(Kc4h[kvOff4 + d1]));
                float score = lean_apply_softcap(simd_sum(dp), pc.softcap);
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
            for (uint p = pLo + sg; p < pHi; p += 4u) {
                uint slot = (swa > 0u) ? (p % swa) : p;
                ulong kvOff4 = ulong(slot) * ulong(kvStride4) + ulong(kvhOff4);
                float dp = dot(q0, float4(Kc4h[kvOff4 + d0])) + dot(q1, float4(Kc4h[kvOff4 + d1]))
                         + dot(q2, float4(Kc4h[kvOff4 + d2])) + dot(q3, float4(Kc4h[kvOff4 + d3]));
                float score = lean_apply_softcap(simd_sum(dp), pc.softcap);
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
        } else {
            for (uint p = pLo + sg; p < pHi; p += 4u) {
                uint slot = (swa > 0u) ? (p % swa) : p;
                ulong kvOff4 = ulong(slot) * ulong(kvStride4) + ulong(kvhOff4);
                float dp = 0.0f;
                for (uint s = 0u; s < nSteps; ++s) {
                    uint d4 = lane + s * 32u;
                    if (d4 < hd4) dp += dot(qv[s], lean_load_kv4(K_cache, kvOff4 + d4, kvFp16));
                }
                float score = lean_apply_softcap(simd_sum(dp), pc.softcap);
                float mNew  = max(mVal, score);
                float alpha = exp(mVal - mNew);
                float w     = exp(score - mNew);
                lVal = lVal * alpha + w;
                for (uint s = 0u; s < nSteps; ++s) {
                    uint d4 = lane + s * 32u;
                    if (d4 < hd4) acc[s] = fma(lean_load_kv4(V_cache, kvOff4 + d4, kvFp16), float4(w), acc[s] * alpha);
                }
                mVal = mNew;
            }
        }

        // Only the final tile run of a task handles active DraftTree / verify nodes
        if (localHi == tilesPerTask && isTree && !onlyCommitted) {
            if (hasMask) {
                uint mask   = (maskIdx < 16u) ? tree_mask[maskIdx] : 0xFFFFu;
                uint nNodes = min(isSingleNode ? (maskIdx + 1u) : pc.batch, 16u);
                for (uint rel = sg; rel < nNodes; rel += 4u) {
                    if (((mask >> rel) & 1u) == 0u) continue;
                    uint rPos = hasPos ? node_pos[rel] : (pc.base_pos + rel);
                    if (rPos < winStart) continue;
                    ulong kvOff4 = ulong(rel) * ulong(kvStride4) + ulong(kvhOff4);
                    float dp = 0.0f;
                    for (uint s = 0u; s < nSteps; ++s) {
                        uint d4 = lane + s * 32u;
                        if (d4 < hd4) dp += dot(qv[s], lean_load_kv4(K_verify, kvOff4 + d4, kvFp16));
                    }
                    float score = lean_apply_softcap(simd_sum(dp), pc.softcap);
                    float mNew  = max(mVal, score);
                    float alpha = exp(mVal - mNew);
                    float w     = exp(score - mNew);
                    lVal = lVal * alpha + w;
                    for (uint s = 0u; s < nSteps; ++s) {
                        uint d4 = lane + s * 32u;
                        if (d4 < hd4) acc[s] = fma(lean_load_kv4(V_verify, kvOff4 + d4, kvFp16), float4(w), acc[s] * alpha);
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
                        if (d4 < hd4) dp += dot(qv[s], lean_load_kv4(K_verify, kvOff4 + d4, kvFp16));
                    }
                    float score = lean_apply_softcap(simd_sum(dp), pc.softcap);
                    float mNew  = max(mVal, score);
                    float alpha = exp(mVal - mNew);
                    float w     = exp(score - mNew);
                    lVal = lVal * alpha + w;
                    for (uint s = 0u; s < nSteps; ++s) {
                        uint d4 = lane + s * 32u;
                        if (d4 < hd4) acc[s] = fma(lean_load_kv4(V_verify, kvOff4 + d4, kvFp16), float4(w), acc[s] * alpha);
                    }
                    mVal = mNew;
                }
            }
        }

        // Cross-simdgroup online-softmax merge inside this CTA
        if (lane == 0u) {
            sM[sg] = mVal;
            sL[sg] = lVal;
        }
        for (uint s = 0u; s < nSteps; ++s) {
            uint d4 = lane + s * 32u;
            if (d4 < hd4) sAcc[sg * 128u + d4] = acc[s];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float gMax = -1e30f;
        for (uint k = 0u; k < 4u; ++k) {
            if (sL[k] > 0.0f) gMax = max(gMax, sM[k]);
        }
        float w0 = (sL[0] > 0.0f) ? exp(sM[0] - gMax) : 0.0f;
        float w1 = (sL[1] > 0.0f) ? exp(sM[1] - gMax) : 0.0f;
        float w2 = (sL[2] > 0.0f) ? exp(sM[2] - gMax) : 0.0f;
        float w3 = (sL[3] > 0.0f) ? exp(sM[3] - gMax) : 0.0f;
        float gL = sL[0] * w0 + sL[1] * w1 + sL[2] * w2 + sL[3] * w3;

        if (fullTask) {
            float invL = (gL > 0.0f) ? (1.0f / gL) : 0.0f;
            if (t < hd4) {
                float4 merged = sAcc[0u * 128u + t] * w0 + sAcc[1u * 128u + t] * w1
                              + sAcc[2u * 128u + t] * w2 + sAcc[3u * 128u + t] * w3;
                O4[qOff4 + t] = merged * invL;
            }
        } else {
            if (t == 0u) {
                sSlot = atomic_fetch_add_explicit(&TaskCounts[taskId], 1u, memory_order_relaxed);
                if (sSlot < pc.max_splits) {
                    uint pIdx = taskId * pc.max_splits + sSlot;
                    PartialM[pIdx] = gMax;
                    PartialL[pIdx] = gL;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sSlot < pc.max_splits && t < hd4) {
                ulong pOff4 = ulong(taskId * pc.max_splits + sSlot) * ulong(hd4);
                float4 merged = sAcc[0u * 128u + t] * w0 + sAcc[1u * 128u + t] * w1
                              + sAcc[2u * 128u + t] * w2 + sAcc[3u * 128u + t] * w3;
                PO4[pOff4 + t] = merged;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        curTile = runEnd;
    }
}

// ============================================================================
// 2. LeanAttention Associative Stream-K Merge (+ Optional TurboQuant Inverse Pi^T)
//    Self-cleans TaskCounts[taskId] = 0 so zero extra memset dispatches are needed.
//    Dispatch: threadgroups = (batch * n_heads, 1, 1), threadsPerThreadgroup = (128, 1, 1).
// ============================================================================
kernel void gemma4_lean_attn_merge(
    constant LeanAttnParams& pc     [[buffer(0)]],
    device float*       Out         [[buffer(1)]],
    const device float* PartialM    [[buffer(2)]],
    const device float* PartialL    [[buffer(3)]],
    const device float* PartialO    [[buffer(4)]],
    device atomic_uint* TaskCounts  [[buffer(5)]],
    uint3 tgid                      [[threadgroup_position_in_grid]],
    uint  t                         [[thread_index_in_threadgroup]])
{
    threadgroup float sRot[512];
    threadgroup uint  sCnt;

    const uint taskId = tgid.x;
    const uint nTasks = pc.batch * pc.n_heads;
    if (taskId >= nTasks) return;

    if (t == 0u) {
        sCnt = atomic_exchange_explicit(&TaskCounts[taskId], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint cnt = min(sCnt, pc.max_splits);
    if (cnt == 0u) return;

    const uint hd  = pc.head_dim;
    const uint hd4 = hd >> 2u;
    const uint baseIdx = taskId * pc.max_splits;
    const bool doInvRot = (pc.flags & 64u) != 0u;

    float gMax = -1e30f;
    for (uint s = 0u; s < cnt; ++s) {
        if (PartialL[baseIdx + s] > 0.0f) {
            gMax = max(gMax, PartialM[baseIdx + s]);
        }
    }
    float gL = 0.0f;
    float sw[16];
    for (uint s = 0u; s < cnt; ++s) {
        float lv = PartialL[baseIdx + s];
        float w  = (lv > 0.0f) ? exp(PartialM[baseIdx + s] - gMax) : 0.0f;
        sw[s] = w;
        gL += lv * w;
    }
    const float invL = (gL > 0.0f) ? (1.0f / gL) : 0.0f;

    const device float4* PO4 = (const device float4*)PartialO;
    device float4*       O4  = (device float4*)Out;
    const ulong outOff4 = ulong(taskId) * ulong(hd4);

    if (!doInvRot) {
        if (t < hd4) {
            float4 acc = float4(0.0f);
            for (uint s = 0u; s < cnt; ++s) {
                if (sw[s] > 0.0f) {
                    acc = fma(PO4[ulong(baseIdx + s) * ulong(hd4) + t], float4(sw[s]), acc);
                }
            }
            O4[outOff4 + t] = acc * invL;
        }
        return;
    }

    // TurboQuant: merge rotated partial vectors into sRot, apply inverse Pi^T = D_sigma1 * (1/sqrt(d)) * H_d ONCE!
    if (t < hd4) {
        float4 acc = float4(0.0f);
        for (uint s = 0u; s < cnt; ++s) {
            if (sw[s] > 0.0f) {
                acc = fma(PO4[ulong(baseIdx + s) * ulong(hd4) + t], float4(sw[s]), acc);
            }
        }
        float4 v = acc * invL;
        uint d = t * 4u;
        sRot[d + 0u] = v.x;
        sRot[d + 1u] = v.y;
        sRot[d + 2u] = v.z;
        sRot[d + 3u] = v.w;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    tg_fwht_normalized(sRot, hd, t);

    device float* OutF = Out + ulong(taskId) * ulong(hd);
    for (uint d = t; d < hd; d += 128u) {
        OutF[d] = sRot[d] * tq_rademacher(d, kSeedPi);
    }
}

// ============================================================================
// 3. True 3-Bit TurboQuant KV Encoder (2-bit Beta Lloyd-Max + 1-bit QJL for K; 3-bit Beta Lloyd-Max for V)
//    Packed layout per head vector (slotWords = 1 + 3*(hd/32) uint32_t words):
//      K: word 0 = pack(half(k_norm), half(r_norm))
//         words [1 .. hd/16]                = 2-bit Beta Lloyd-Max codes (16 codes/word)
//         words [1+hd/16 .. 1+3*hd/32 - 1]  = 1-bit QJL sign bits (32 signs/word)
//      V: word 0 = pack(half(v_norm), 0.0h)
//         words [1 .. 3*hd/32]              = 3-bit Beta Lloyd-Max bit-planes (3 words per 32 dims: b0, b1, b2)
//    Dispatch: threadgroups = (batch, n_kv_heads, 1), threadsPerThreadgroup = (128, 1, 1).
// ============================================================================
kernel void turboquant_kv_encode(
    constant TurboQuantEncodeParams& pc [[buffer(0)]],
    const device float* K_in            [[buffer(1)]],
    const device float* V_in            [[buffer(2)]],
    device uint*        K_dst           [[buffer(3)]],
    device uint*        V_dst           [[buffer(4)]],
    uint3 tgid                          [[threadgroup_position_in_grid]],
    uint  t                             [[thread_index_in_threadgroup]],
    uint  sg                            [[simdgroup_index_in_threadgroup]],
    uint  lane                          [[thread_index_in_simdgroup]])
{
    threadgroup float sBuf[512]; // 2,048 B
    threadgroup float sRed[4];   //    16 B

    const uint tok = tgid.x;
    const uint kvh = tgid.y;
    if (tok >= pc.batch || kvh >= pc.n_kv_heads) return;

    const uint hd        = pc.head_dim;
    const uint blocks32  = hd >> 5u;
    const uint slotWords = 1u + 3u * blocks32;
    const bool toVerify  = (pc.flags & 1u) != 0u;
    const uint pos       = pc.base_pos + tok;
    const uint dstSlot   = toVerify ? tok : ((pc.sliding_window > 0u) ? (pos % pc.sliding_window) : pos);
    const ulong inOff    = ulong(tok * pc.n_kv_heads + kvh) * ulong(hd);
    const ulong dstOff   = ulong(dstSlot * pc.n_kv_heads + kvh) * ulong(slotWords);

    const float sqrtD    = sqrt(float(hd));
    const float invSqrtD = 1.0f / sqrtD;

    // --- A. Encode K (2-bit Beta Lloyd-Max + 1-bit QJL residual) ---
    {
        // 1. Load K and compute ||k||_2
        float sumSq = 0.0f;
        for (uint d = t; d < hd; d += 128u) {
            float v = K_in[inOff + d];
            sBuf[d] = v;
            sumSq += v * v;
        }
        sumSq = simd_sum(sumSq);
        if (lane == 0u) sRed[sg] = sumSq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float kNorm = sqrt(sRed[0] + sRed[1] + sRed[2] + sRed[3]);
        float invKNorm = (kNorm > 1e-12f) ? (1.0f / kNorm) : 0.0f;

        // 2. Apply Pi = (1/sqrt(d)) * H_d * D_sigma1 to normalized k_hat
        for (uint d = t; d < hd; d += 128u) {
            sBuf[d] = (sBuf[d] * invKNorm) * tq_rademacher(d, kSeedPi);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        tg_fwht_normalized(sBuf, hd, t);

        // 3. Quantize to 2-bit Beta Lloyd-Max, pack 16 codes per uint32, and compute residual r in sBuf
        uint nMseWords = hd >> 4u;
        float resSq = 0.0f;
        for (uint w = t; w < nMseWords; w += 128u) {
            uint packed = 0u;
            uint base = w * 16u;
            #pragma unroll
            for (uint i = 0u; i < 16u; ++i) {
                float y = sBuf[base + i];
                uint q  = tq_quant2(y * sqrtD, hd);
                packed |= (q << (i * 2u));
                float r = y - tq_beta2_centroid(hd, q, invSqrtD);
                sBuf[base + i] = r;
                resSq += r * r;
            }
            K_dst[dstOff + 1u + w] = packed;
        }
        resSq = simd_sum(resSq);
        if (lane == 0u) sRed[sg] = resSq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float rNorm = sqrt(sRed[0] + sRed[1] + sRed[2] + sRed[3]);

        // 4. Write header word: half2(kNorm, rNorm)
        if (t == 0u) {
            K_dst[dstOff] = as_type<uint>(half2(half(kNorm), half(rNorm)));
        }

        // 5. Apply QJL transform S = (1/sqrt(d)) * H_d * D_sigma2 to residual r and pack 1-bit signs
        for (uint d = t; d < hd; d += 128u) {
            sBuf[d] *= tq_rademacher(d, kSeedQjl);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        tg_fwht_normalized(sBuf, hd, t);

        for (uint b = t; b < blocks32; b += 128u) {
            uint bits = 0u;
            uint base = b * 32u;
            #pragma unroll
            for (uint i = 0u; i < 32u; ++i) {
                if (sBuf[base + i] >= 0.0f) bits |= (1u << i);
            }
            K_dst[dstOff + 1u + nMseWords + b] = bits;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // --- B. Encode V (3-bit Beta Lloyd-Max MSE-only in rotated domain, bit-plane packed) ---
    {
        float sumSq = 0.0f;
        for (uint d = t; d < hd; d += 128u) {
            float v = V_in[inOff + d];
            sBuf[d] = v;
            sumSq += v * v;
        }
        sumSq = simd_sum(sumSq);
        if (lane == 0u) sRed[sg] = sumSq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float vNorm = sqrt(sRed[0] + sRed[1] + sRed[2] + sRed[3]);
        float invVNorm = (vNorm > 1e-12f) ? (1.0f / vNorm) : 0.0f;

        if (t == 0u) {
            V_dst[dstOff] = as_type<uint>(half2(half(vNorm), half(0.0h)));
        }

        for (uint d = t; d < hd; d += 128u) {
            sBuf[d] = (sBuf[d] * invVNorm) * tq_rademacher(d, kSeedPi);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        tg_fwht_normalized(sBuf, hd, t);

        // Bit-plane pack 32 x 3-bit codes into 3 uint32 words (b0, b1, b2) per 32 dims
        for (uint b = t; b < blocks32; b += 128u) {
            uint b0 = 0u, b1 = 0u, b2 = 0u;
            uint base = b * 32u;
            #pragma unroll
            for (uint i = 0u; i < 32u; ++i) {
                uint q = tq_quant3(sBuf[base + i] * sqrtD, hd);
                b0 |= ((q & 1u) << i);
                b1 |= (((q >> 1u) & 1u) << i);
                b2 |= (((q >> 2u) & 1u) << i);
            }
            V_dst[dstOff + 1u + b * 3u + 0u] = b0;
            V_dst[dstOff + 1u + b * 3u + 1u] = b1;
            V_dst[dstOff + 1u + b * 3u + 2u] = b2;
        }
    }
}

// ============================================================================
// 4. TurboQuant Packed KV Commit (Verify -> Cache, supports linear, SWA ring, and DraftTree accept_nodes)
//    Dispatch: threads = (count * n_kv_heads * slotWords, 1, 1), threadsPerThreadgroup = (256, 1, 1).
// ============================================================================
kernel void turboquant_kv_commit(
    constant TurboQuantCommitParams& pc [[buffer(0)]],
    const device uint* K_src            [[buffer(1)]],
    const device uint* V_src            [[buffer(2)]],
    device uint*       K_dst            [[buffer(3)]],
    device uint*       V_dst            [[buffer(4)]],
    const device uint* accept_nodes     [[buffer(5)]],
    uint gid                            [[thread_position_in_grid]])
{
    const uint slotWords = 1u + 3u * (pc.head_dim >> 5u);
    const uint rowWords  = pc.n_kv_heads * slotWords;
    const uint total     = pc.count * rowWords;
    if (gid >= total) return;

    const uint tok    = gid / rowWords;
    const uint wOff   = gid - tok * rowWords;
    const uint srcTok = ((pc.flags & 1u) != 0u) ? accept_nodes[tok] : tok;
    const uint dstPos = pc.base_pos + tok;
    const uint dstRow = (pc.sliding_window > 0u) ? (dstPos % pc.sliding_window) : dstPos;

    const ulong srcIdx = ulong(srcTok) * ulong(rowWords) + ulong(wOff);
    const ulong dstIdx = ulong(dstRow) * ulong(rowWords) + ulong(wOff);
    K_dst[dstIdx] = K_src[srcIdx];
    V_dst[dstIdx] = V_src[srcIdx];
}

// Branchless, zero-stack-spill 2-bit & 3-bit symmetric Beta Lloyd-Max decoders
inline float tq_decode2_branchless(uint q2, float c2_lo, float c2_hi) {
    float mag = select(c2_hi, c2_lo, (q2 == 1u) || (q2 == 2u));
    return select(-mag, mag, q2 >= 2u);
}

inline float tq_decode3_branchless(uint b0, uint b1, uint b2, uint lane,
                                   float v0, float v1, float v2, float v3) {
    uint pos = (b2 >> lane) & 1u;
    uint q01 = ((b0 >> lane) & 1u) | (((b1 >> lane) & 1u) << 1u);
    uint mag = pos ? q01 : (3u - q01);
    float m01 = select(v0, v1, (mag & 1u) != 0u);
    float m23 = select(v2, v3, (mag & 1u) != 0u);
    float val = select(m01, m23, (mag & 2u) != 0u);
    return pos ? val : -val;
}

template<uint BLOCKS32>
inline void tq_scan_range(
    const device uint* K_buf,
    const device uint* V_buf,
    const threadgroup float* sQrot,
    const threadgroup float* sQqjl,
    uint pLo,
    uint pHi,
    uint swa,
    uint rowWords,
    uint kvhOff,
    uint sg,
    uint lane,
    float c2_lo,
    float c2_hi,
    float v0, float v1, float v2, float v3,
    float qjlScale,
    float softcap,
    thread float& mVal,
    thread float& lVal,
    thread float (&acc)[BLOCKS32])
{
    constexpr uint kMseWords = BLOCKS32 * 2u;
    const uint laneMseWord   = lane >> 4u;
    const uint laneMseShift  = (lane & 15u) << 1u;

    for (uint p = pLo + sg; p < pHi; p += 4u) {
        const uint  slot = (swa > 0u) ? (p % swa) : p;
        const ulong kOff = ulong(slot) * ulong(rowWords) + ulong(kvhOff);
        const device uint* kp = K_buf + kOff;
        const device uint* vp = V_buf + kOff;

        const half2 kn    = as_type<half2>(kp[0]);
        const float kNorm = float(kn.x);
        const float rNorm = float(kn.y);

        float dpMse = 0.0f;
        float dpQjl = 0.0f;
        #pragma unroll
        for (uint b = 0u; b < BLOCKS32; ++b) {
            uint d    = (b << 5u) + lane;
            uint wMse = kp[1u + (b << 1u) + laneMseWord];
            uint q2   = (wMse >> laneMseShift) & 3u;
            dpMse = fma(sQrot[d], tq_decode2_branchless(q2, c2_lo, c2_hi), dpMse);

            uint wQjl = kp[1u + kMseWords + b];
            float sgn = ((wQjl >> lane) & 1u) ? 1.0f : -1.0f;
            dpQjl = fma(sQqjl[d], sgn, dpQjl);
        }
        const float totMse = simd_sum(dpMse);
        const float totQjl = simd_sum(dpQjl);
        const float score  = lean_apply_softcap(kNorm * (totMse + qjlScale * rNorm * totQjl), softcap);

        // TurboQuant+ Sparse-V: skip V DRAM load, 3-bit unpack & FMA when exp(score - mVal) < 1e-5f
        // (strictly simdgroup-uniform because score & mVal are identical across all 32 lanes!).
        if (mVal > -1e29f && score < mVal - 11.5f) {
            continue;
        }

        const float mNew  = max(mVal, score);
        const float alpha = exp(mVal - mNew);
        const float w     = exp(score - mNew);
        lVal = lVal * alpha + w;
        mVal = mNew;

        const float vNorm = float(as_type<half2>(vp[0]).x);
        const float wv    = w * vNorm;
        #pragma unroll
        for (uint b = 0u; b < BLOCKS32; ++b) {
            uint b0 = vp[1u + b * 3u + 0u];
            uint b1 = vp[1u + b * 3u + 1u];
            uint b2 = vp[1u + b * 3u + 2u];
            float vVal = tq_decode3_branchless(b0, b1, b2, lane, v0, v1, v2, v3);
            acc[b] = fma(vVal, wv, acc[b] * alpha);
        }
    }
}

// ============================================================================
// 5. True 3-Bit TurboQuant + LeanAttention Stream-K Decode & Prefill Attention
//    - Pre-rotates Q ONCE per (tok, qh): q_rot = Pi(q * attn_scale), q_qjl = S(q_rot)
//    - Zero-stack-spill compile-time unrolled inner loop (branchless Beta Lloyd-Max decode!)
//    - Scans packed 3-bit K/V across Stream-K CTAs (4.92x - 5.22x less DRAM than FP16!)
//    - Exact unbiased QJL inner product: ||k||_2 * (<q_rot, c2(k_mse)> + sqrt(pi/(2*d)) * ||r||_2 * <q_qjl, sgn(S r)>)
//    - Accumulates rotated V, inverse-rotates Pi^T ONCE (directly on fullTask or in gemma4_lean_attn_merge!)
//    Threadgroup memory: sQrot[512](2,048B) + sQqjl[512](2,048B) + sAcc[4*512](8,192B) + sM[4]+sL[4]+sSlot(36B) = 12,324 B <= 16 KiB!
//    Dispatch: threadgroups = (num_ctas, 1, 1), threadsPerThreadgroup = (128, 1, 1).
// ============================================================================
kernel void turboquant_attn_streamk(
    constant LeanAttnParams& pc     [[buffer(0)]],
    const device float* Q           [[buffer(1)]],
    const device uint*  K_cache     [[buffer(2)]],
    const device uint*  V_cache     [[buffer(3)]],
    const device uint*  K_verify    [[buffer(4)]],
    const device uint*  V_verify    [[buffer(5)]],
    const device uint*  tree_mask   [[buffer(6)]],
    const device uint*  node_pos    [[buffer(7)]],
    device float*       Out         [[buffer(8)]],
    device float*       PartialM    [[buffer(9)]],
    device float*       PartialL    [[buffer(10)]],
    device float*       PartialO    [[buffer(11)]],
    device atomic_uint* TaskCounts  [[buffer(12)]],
    uint3 tgid                      [[threadgroup_position_in_grid]],
    uint  t                         [[thread_index_in_threadgroup]],
    uint  sg                        [[simdgroup_index_in_threadgroup]],
    uint  lane                      [[thread_index_in_simdgroup]])
{
    threadgroup float sQrot[512];     // 2,048 B
    threadgroup float sQqjl[512];     // 2,048 B
    threadgroup float sAcc[4 * 512];  // 8,192 B
    threadgroup float sM[4];          //    16 B
    threadgroup float sL[4];          //    16 B
    threadgroup uint  sSlot;          //     4 B

    const uint cid     = tgid.x;
    const uint numCtas = max(1u, pc.num_ctas);
    if (cid >= numCtas) return;

    const uint nTasks    = pc.batch * pc.n_heads;
    const uint hd        = pc.head_dim;
    const uint blocks32  = hd >> 5u; // 2 (d=64), 4 (d=128), 8 (d=256), 16 (d=512)
    const uint nMseWords = hd >> 4u;
    const uint slotWords = 1u + 3u * blocks32;
    const uint rowWords  = pc.n_kv_heads * slotWords;
    const uint swa       = pc.sliding_window;
    const uint tileSz    = max(64u, pc.kv_tile);

    const bool isTree        = (pc.flags & 1u) != 0u;
    const bool isSingleNode  = (pc.flags & 2u) != 0u;
    const bool hasMask       = (pc.flags & 4u) != 0u;
    const bool hasPos        = (pc.flags & 8u) != 0u;
    const bool onlyCommitted = (pc.flags & 16u) != 0u;

    const uint maxCommitted = (isTree || onlyCommitted) ? pc.base_pos : (pc.base_pos + pc.batch);
    const uint maxSpan      = (swa > 0u) ? min(maxCommitted, swa) : maxCommitted;
    const uint tilesPerTask = max(1u, (maxSpan + tileSz - 1u) / tileSz);
    const ulong totalTiles  = ulong(nTasks) * ulong(tilesPerTask);

    const uint tStart = uint((ulong(cid) * totalTiles) / ulong(numCtas));
    const uint tEnd   = uint((ulong(cid + 1u) * totalTiles) / ulong(numCtas));
    if (tStart >= tEnd) return;

    const uint  groupSize = max(1u, pc.n_heads / pc.n_kv_heads);
    const float invSqrtD  = rsqrt(float(hd));
    const float qjlScale  = sqrt(1.5707963268f / float(hd));

    // Scalar register constants for zero-spill symmetric Beta Lloyd-Max lookup
    const float c2_lo = tq_beta2_centroid(hd, 2u, invSqrtD);
    const float c2_hi = tq_beta2_centroid(hd, 3u, invSqrtD);
    const float v0    = tq_beta3_centroid(hd, 4u, invSqrtD);
    const float v1    = tq_beta3_centroid(hd, 5u, invSqrtD);
    const float v2    = tq_beta3_centroid(hd, 6u, invSqrtD);
    const float v3    = tq_beta3_centroid(hd, 7u, invSqrtD);

    uint curTile = tStart;
    while (curTile < tEnd) {
        const uint taskId   = curTile / tilesPerTask;
        const uint localLo  = curTile - taskId * tilesPerTask;
        const uint taskEnd  = (taskId + 1u) * tilesPerTask;
        const uint runEnd   = min(tEnd, taskEnd);
        const uint localHi  = runEnd - taskId * tilesPerTask;
        const bool fullTask = (localLo == 0u && localHi == tilesPerTask);

        const uint tok     = taskId / pc.n_heads;
        const uint qh      = taskId - tok * pc.n_heads;
        const uint kvh     = qh / groupSize;
        const uint kvhOff  = kvh * slotWords;
        const uint maskIdx = isSingleNode ? pc._pad : tok;

        uint qPos = pc.base_pos + maskIdx;
        if (isTree && hasPos) qPos = node_pos[maskIdx];
        const uint winStart     = (swa > 0u && (qPos + 1u) > swa) ? ((qPos + 1u) - swa) : 0u;
        const uint committedEnd = (isTree || onlyCommitted) ? pc.base_pos : (qPos + 1u);

        const uint pLo = min(winStart + localLo * tileSz, committedEnd);
        const uint pHi = (localHi == tilesPerTask) ? committedEnd : min(winStart + localHi * tileSz, committedEnd);

        // 0. Pre-rotate Q ONCE into sQrot = Pi(q * attn_scale) and sQqjl = S(q_rot)
        const ulong qBase = ulong(tok * pc.n_heads + qh) * ulong(hd);
        for (uint d = t; d < hd; d += 128u) {
            sQrot[d] = (Q[qBase + d] * pc.attn_scale) * tq_rademacher(d, kSeedPi);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        tg_fwht_normalized(sQrot, hd, t);

        for (uint d = t; d < hd; d += 128u) {
            sQqjl[d] = sQrot[d] * tq_rademacher(d, kSeedQjl);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        tg_fwht_normalized(sQqjl, hd, t);

        float mVal = -1e30f;
        float lVal = 0.0f;

        // 1. Committed TurboQuant 3-bit KV scan (compile-time unrolled per head_dim -> ZERO stack spill!)
        if (blocks32 == 16u) {
            float acc16[16];
            #pragma unroll
            for (uint b = 0u; b < 16u; ++b) acc16[b] = 0.0f;
            tq_scan_range<16u>(K_cache, V_cache, sQrot, sQqjl, pLo, pHi, swa, rowWords, kvhOff, sg, lane,
                               c2_lo, c2_hi, v0, v1, v2, v3, qjlScale, pc.softcap, mVal, lVal, acc16);
            #pragma unroll
            for (uint b = 0u; b < 16u; ++b) sAcc[sg * 512u + (b << 5u) + lane] = acc16[b];
        } else if (blocks32 == 8u) {
            float acc8[8];
            #pragma unroll
            for (uint b = 0u; b < 8u; ++b) acc8[b] = 0.0f;
            tq_scan_range<8u>(K_cache, V_cache, sQrot, sQqjl, pLo, pHi, swa, rowWords, kvhOff, sg, lane,
                              c2_lo, c2_hi, v0, v1, v2, v3, qjlScale, pc.softcap, mVal, lVal, acc8);
            #pragma unroll
            for (uint b = 0u; b < 8u; ++b) sAcc[sg * 512u + (b << 5u) + lane] = acc8[b];
        } else if (blocks32 == 4u) {
            float acc4[4];
            #pragma unroll
            for (uint b = 0u; b < 4u; ++b) acc4[b] = 0.0f;
            tq_scan_range<4u>(K_cache, V_cache, sQrot, sQqjl, pLo, pHi, swa, rowWords, kvhOff, sg, lane,
                              c2_lo, c2_hi, v0, v1, v2, v3, qjlScale, pc.softcap, mVal, lVal, acc4);
            #pragma unroll
            for (uint b = 0u; b < 4u; ++b) sAcc[sg * 512u + (b << 5u) + lane] = acc4[b];
        } else {
            float acc2[2];
            acc2[0] = 0.0f; acc2[1] = 0.0f;
            tq_scan_range<2u>(K_cache, V_cache, sQrot, sQqjl, pLo, pHi, swa, rowWords, kvhOff, sg, lane,
                              c2_lo, c2_hi, v0, v1, v2, v3, qjlScale, pc.softcap, mVal, lVal, acc2);
            sAcc[sg * 512u + lane]       = acc2[0];
            sAcc[sg * 512u + 32u + lane] = acc2[1];
        }

        // 2. Active DraftTree / staged SWA verify nodes (on final tile run only; tiny <= 16 or batch)
        if (localHi == tilesPerTask && isTree && !onlyCommitted) {
            const uint mask   = (hasMask && maskIdx < 16u) ? tree_mask[maskIdx] : 0xFFFFu;
            const uint nNodes = hasMask ? min(isSingleNode ? (maskIdx + 1u) : pc.batch, 16u) : (tok + 1u);
            for (uint rel = sg; rel < nNodes; rel += 4u) {
                if (hasMask && ((mask >> rel) & 1u) == 0u) continue;
                uint rPos = hasPos ? node_pos[rel] : (pc.base_pos + rel);
                if (rPos < winStart) continue;

                const ulong kOff = ulong(rel) * ulong(rowWords) + ulong(kvhOff);
                const device uint* kp = K_verify + kOff;
                const device uint* vp = V_verify + kOff;

                const half2 kn = as_type<half2>(kp[0]);
                const float kNorm = float(kn.x);
                const float rNorm = float(kn.y);

                float dpMse = 0.0f;
                float dpQjl = 0.0f;
                for (uint b = 0u; b < blocks32; ++b) {
                    uint d    = (b << 5u) + lane;
                    uint wMse = kp[1u + (b << 1u) + (lane >> 4u)];
                    uint q2   = (wMse >> ((lane & 15u) << 1u)) & 3u;
                    dpMse = fma(sQrot[d], tq_decode2_branchless(q2, c2_lo, c2_hi), dpMse);

                    uint wQjl = kp[1u + nMseWords + b];
                    float sgn = ((wQjl >> lane) & 1u) ? 1.0f : -1.0f;
                    dpQjl = fma(sQqjl[d], sgn, dpQjl);
                }
                const float totMse = simd_sum(dpMse);
                const float totQjl = simd_sum(dpQjl);
                const float score  = lean_apply_softcap(kNorm * (totMse + qjlScale * rNorm * totQjl), pc.softcap);

                const float mNew  = max(mVal, score);
                const float alpha = exp(mVal - mNew);
                const float w     = exp(score - mNew);
                lVal = lVal * alpha + w;
                mVal = mNew;

                const float vNorm = float(as_type<half2>(vp[0]).x);
                const float wv    = w * vNorm;
                for (uint b = 0u; b < blocks32; ++b) {
                    uint b0 = vp[1u + b * 3u + 0u];
                    uint b1 = vp[1u + b * 3u + 1u];
                    uint b2 = vp[1u + b * 3u + 2u];
                    float vVal = tq_decode3_branchless(b0, b1, b2, lane, v0, v1, v2, v3);
                    uint sIdx = sg * 512u + (b << 5u) + lane;
                    sAcc[sIdx] = fma(vVal, wv, sAcc[sIdx] * alpha);
                }
            }
        }

        // 3. Cross-simdgroup online-softmax merge inside this CTA
        if (lane == 0u) {
            sM[sg] = mVal;
            sL[sg] = lVal;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float gMax = -1e30f;
        for (uint k = 0u; k < 4u; ++k) {
            if (sL[k] > 0.0f) gMax = max(gMax, sM[k]);
        }
        float w0 = (sL[0] > 0.0f) ? exp(sM[0] - gMax) : 0.0f;
        float w1 = (sL[1] > 0.0f) ? exp(sM[1] - gMax) : 0.0f;
        float w2 = (sL[2] > 0.0f) ? exp(sM[2] - gMax) : 0.0f;
        float w3 = (sL[3] > 0.0f) ? exp(sM[3] - gMax) : 0.0f;
        float gL = sL[0] * w0 + sL[1] * w1 + sL[2] * w2 + sL[3] * w3;

        if (fullTask) {
            // Normalize in rotated domain -> sQrot, apply inverse Pi^T ONCE, store directly to Out!
            const float invL = (gL > 0.0f) ? (1.0f / gL) : 0.0f;
            for (uint d = t; d < hd; d += 128u) {
                float merged = sAcc[0u * 512u + d] * w0 + sAcc[1u * 512u + d] * w1
                             + sAcc[2u * 512u + d] * w2 + sAcc[3u * 512u + d] * w3;
                sQrot[d] = merged * invL;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            tg_fwht_normalized(sQrot, hd, t);
            device float* OutF = Out + qBase;
            for (uint d = t; d < hd; d += 128u) {
                OutF[d] = sQrot[d] * tq_rademacher(d, kSeedPi);
            }
        } else {
            if (t == 0u) {
                sSlot = atomic_fetch_add_explicit(&TaskCounts[taskId], 1u, memory_order_relaxed);
                if (sSlot < pc.max_splits) {
                    uint pIdx = taskId * pc.max_splits + sSlot;
                    PartialM[pIdx] = gMax;
                    PartialL[pIdx] = gL;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sSlot < pc.max_splits) {
                device float* dstP = PartialO + ulong(taskId * pc.max_splits + sSlot) * ulong(hd);
                for (uint d = t; d < hd; d += 128u) {
                    dstP[d] = sAcc[0u * 512u + d] * w0 + sAcc[1u * 512u + d] * w1
                            + sAcc[2u * 512u + d] * w2 + sAcc[3u * 512u + d] * w3;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        curTile = runEnd;
    }
}

// ============================================================================
// 6. Opt-In Per-Head Key Mean Centering for TurboQuant 3-Bit KV (Non-QK-Norm Fix)
//    Matches PR #1 key-centering math: k_c = k - mu[kvh]; q.k = q.mu[kvh] + q.k_c.
//    Leaves existing turboquant_kv_encode & turboquant_attn_streamk 100% ABI-unchanged.
//    Zero extra threadgroup memory!
// ============================================================================
kernel void turboquant_kv_encode_centered(
    constant TurboQuantEncodeParams& pc [[buffer(0)]],
    const device float* K_in            [[buffer(1)]],
    const device float* V_in            [[buffer(2)]],
    device uint*        K_dst           [[buffer(3)]],
    device uint*        V_dst           [[buffer(4)]],
    const device uint*  node_pos        [[buffer(5)]],
    const device float* K_mean          [[buffer(6)]], // [n_kv_heads, head_dim] per-head Key mean
    uint3 tgid                          [[threadgroup_position_in_grid]],
    uint  t                             [[thread_index_in_threadgroup]],
    uint  sg                            [[simdgroup_index_in_threadgroup]],
    uint  lane                          [[thread_index_in_simdgroup]])
{
    threadgroup float sBuf[512];
    threadgroup float sRed[4];

    const uint tok = tgid.y;
    const uint kvh = tgid.x;
    if (tok >= pc.batch || kvh >= pc.n_kv_heads) return;

    const uint hd        = pc.head_dim;
    const uint blocks32  = hd >> 5u;
    const uint slotWords = 1u + 3u * blocks32;
    const uint rowWords  = pc.n_kv_heads * slotWords;
    const bool toVerify  = (pc.flags & 1u) != 0u;
    const bool hasPos    = (pc.flags & 2u) != 0u;
    const uint dstPos    = toVerify ? tok : (hasPos ? node_pos[tok] : (pc.base_pos + tok));
    const uint dstRow    = (!toVerify && pc.sliding_window > 0u) ? (dstPos % pc.sliding_window) : dstPos;
    const ulong inOff    = ulong(tok * pc.n_kv_heads + kvh) * ulong(hd);
    const ulong meanOff  = ulong(kvh) * ulong(hd);
    const ulong dstOff   = ulong(dstRow) * ulong(rowWords) + ulong(kvh * slotWords);
    const float sqrtD    = sqrt(float(hd));
    const float invSqrtD = 1.0f / sqrtD;

    // A. Centered Key K_c = K - K_mean[kvh]
    {
        float sumSq = 0.0f;
        for (uint d = t; d < hd; d += 128u) {
            float v = K_in[inOff + d] - K_mean[meanOff + d];
            sBuf[d] = v;
            sumSq += v * v;
        }
        sumSq = simd_sum(sumSq);
        if (lane == 0u) sRed[sg] = sumSq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float kNorm    = sqrt(sRed[0] + sRed[1] + sRed[2] + sRed[3]);
        float invKNorm = (kNorm > 1e-12f) ? (1.0f / kNorm) : 0.0f;

        for (uint d = t; d < hd; d += 128u) {
            sBuf[d] = (sBuf[d] * invKNorm) * tq_rademacher(d, kSeedPi);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        tg_fwht_normalized(sBuf, hd, t);

        uint nMseWords = hd >> 4u;
        float resSq = 0.0f;
        for (uint w = t; w < nMseWords; w += 128u) {
            uint packed = 0u;
            uint base = w * 16u;
            #pragma unroll
            for (uint i = 0u; i < 16u; ++i) {
                float y = sBuf[base + i];
                uint q  = tq_quant2(y * sqrtD, hd);
                packed |= (q << (i * 2u));
                float r = y - tq_beta2_centroid(hd, q, invSqrtD);
                sBuf[base + i] = r;
                resSq += r * r;
            }
            K_dst[dstOff + 1u + w] = packed;
        }
        resSq = simd_sum(resSq);
        if (lane == 0u) sRed[sg] = resSq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float rNorm = sqrt(sRed[0] + sRed[1] + sRed[2] + sRed[3]);

        if (t == 0u) {
            K_dst[dstOff] = as_type<uint>(half2(half(kNorm), half(rNorm)));
        }
        for (uint d = t; d < hd; d += 128u) {
            sBuf[d] *= tq_rademacher(d, kSeedQjl);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        tg_fwht_normalized(sBuf, hd, t);

        for (uint b = t; b < blocks32; b += 128u) {
            uint bits = 0u;
            uint base = b * 32u;
            #pragma unroll
            for (uint i = 0u; i < 32u; ++i) {
                if (sBuf[base + i] >= 0.0f) bits |= (1u << i);
            }
            K_dst[dstOff + 1u + nMseWords + b] = bits;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // B. Value V (uncentered, identical to turboquant_kv_encode)
    {
        float sumSq = 0.0f;
        for (uint d = t; d < hd; d += 128u) {
            float v = V_in[inOff + d];
            sBuf[d] = v;
            sumSq += v * v;
        }
        sumSq = simd_sum(sumSq);
        if (lane == 0u) sRed[sg] = sumSq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float vNorm    = sqrt(sRed[0] + sRed[1] + sRed[2] + sRed[3]);
        float invVNorm = (vNorm > 1e-12f) ? (1.0f / vNorm) : 0.0f;

        if (t == 0u) {
            V_dst[dstOff] = as_type<uint>(half2(half(vNorm), half(0.0h)));
        }
        for (uint d = t; d < hd; d += 128u) {
            sBuf[d] = (sBuf[d] * invVNorm) * tq_rademacher(d, kSeedPi);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        tg_fwht_normalized(sBuf, hd, t);

        for (uint b = t; b < blocks32; b += 128u) {
            uint b0 = 0u, b1 = 0u, b2 = 0u;
            uint base = b * 32u;
            #pragma unroll
            for (uint i = 0u; i < 32u; ++i) {
                uint q = tq_quant3(sBuf[base + i] * sqrtD, hd);
                b0 |= ((q & 1u) << i);
                b1 |= (((q >> 1u) & 1u) << i);
                b2 |= (((q >> 2u) & 1u) << i);
            }
            V_dst[dstOff + 1u + b * 3u + 0u] = b0;
            V_dst[dstOff + 1u + b * 3u + 1u] = b1;
            V_dst[dstOff + 1u + b * 3u + 2u] = b2;
        }
    }
}

kernel void turboquant_attn_score_bias_probe(
    constant LeanAttnParams& pc     [[buffer(0)]],
    const device float* Q           [[buffer(1)]],
    const device uint*  K_cache     [[buffer(2)]],
    const device float* K_mean      [[buffer(3)]], // [n_kv_heads, head_dim]
    device float*       OutScores   [[buffer(4)]], // [batch, n_heads, n_keys]
    uint3 tgid                      [[threadgroup_position_in_grid]],
    uint  t                         [[thread_index_in_threadgroup]],
    uint  sg                        [[simdgroup_index_in_threadgroup]],
    uint  lane                      [[thread_index_in_simdgroup]])
{
    threadgroup float sQrot[512];
    threadgroup float sQqjl[512];
    threadgroup float sRed[4];

    const uint qh  = tgid.x;
    const uint tok = tgid.y;
    if (qh >= pc.n_heads || tok >= pc.batch) return;
    const uint hd        = pc.head_dim;
    const uint blocks32  = hd >> 5u;
    const uint nMseWords = hd >> 4u;
    const uint slotWords = 1u + 3u * blocks32;
    const uint rowWords  = pc.n_kv_heads * slotWords;
    const uint kvh       = qh / max(1u, pc.n_heads / pc.n_kv_heads);
    const uint kvhOff    = kvh * slotWords;
    const float invSqrtD = rsqrt(float(hd));
    const float qjlScale = sqrt(1.5707963268f / float(hd));
    const float c2_lo    = tq_beta2_centroid(hd, 2u, invSqrtD);
    const float c2_hi    = tq_beta2_centroid(hd, 3u, invSqrtD);

    const ulong qBase = ulong(tok * pc.n_heads + qh) * ulong(hd);
    const ulong mBase = ulong(kvh) * ulong(hd);
    float muAcc = 0.0f;
    for (uint d = t; d < hd; d += 128u) {
        float qs = Q[qBase + d] * pc.attn_scale;
        muAcc += qs * K_mean[mBase + d];
        sQrot[d] = qs * tq_rademacher(d, kSeedPi);
    }
    muAcc = simd_sum(muAcc);
    if (lane == 0u) sRed[sg] = muAcc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float muDot = sRed[0] + sRed[1] + sRed[2] + sRed[3];
    tg_fwht_normalized(sQrot, hd, t);
    for (uint d = t; d < hd; d += 128u) {
        sQqjl[d] = sQrot[d] * tq_rademacher(d, kSeedQjl);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    tg_fwht_normalized(sQqjl, hd, t);

    const uint nKeys = pc.base_pos;
    for (uint p = sg; p < nKeys; p += 4u) {
        const device uint* kp = K_cache + ulong(p) * ulong(rowWords) + ulong(kvhOff);
        const half2 kn = as_type<half2>(kp[0]);
        const float kNorm = float(kn.x);
        const float rNorm = float(kn.y);
        float dpMse = 0.0f, dpQjl = 0.0f;
        for (uint b = 0u; b < blocks32; ++b) {
            uint d = (b << 5u) + lane;
            uint wMse = kp[1u + (b << 1u) + (lane >> 4u)];
            uint q2   = (wMse >> ((lane & 15u) << 1u)) & 3u;
            dpMse = fma(sQrot[d], tq_decode2_branchless(q2, c2_lo, c2_hi), dpMse);
            uint wQjl = kp[1u + nMseWords + b];
            dpQjl = fma(sQqjl[d], ((wQjl >> lane) & 1u) ? 1.0f : -1.0f, dpQjl);
        }
        float score = muDot + kNorm * (simd_sum(dpMse) + qjlScale * rNorm * simd_sum(dpQjl));
        if (lane == 0u) {
            OutScores[(ulong(tok * pc.n_heads + qh) * ulong(nKeys)) + ulong(p)] = lean_apply_softcap(score, pc.softcap);
        }
    }
}

// ============================================================================
// 7. Batched Metal 4 Tensor-Ops 3-Bit TurboQuant Prefill Pipeline
//    Reuses decoded K_mse, K_qjl, V_rot across ALL (Q tokens x GQA heads) via
//    mpp::tensor_ops::matmul2d while preserving EXACT 2-bit Beta Lloyd-Max +
//    1-bit QJL residual correction + 3-bit rotated V math (single Pi^T FWHT).
//    Threadgroup memory audit:
//      - turboquant_q_rotate:          4,096 B ( 4.0 KiB <= 16 KiB)
//      - turboquant_kv_decode_half:        0 B
//      - turboquant_flash_attn_tensor: 12,420 B (12.1 KiB <= 16 KiB, 2x occupancy!)
//      - turboquant_o_unrotate:        2,048 B ( 2.0 KiB <= 16 KiB)
// ============================================================================
struct TurboQuantPrefillParams {
    uint  n_heads;
    uint  n_kv_heads;
    uint  head_dim;       // 64, 128, 256, or 512
    uint  base_pos;
    uint  batch;
    uint  sliding_window; // 0 = global linear KV, >0 = SWA ring capacity
    uint  chunk_start;    // logical start position of decoded K/V chunk
    uint  chunk_len;      // valid decoded positions in chunk
    uint  flags;          // bit0: is_staged_swa, bit1: is_first_chunk, bit2: is_last_chunk
    float attn_scale;     // 1.0f for Gemma 4
    float softcap;        // >0 = logit softcap, 0 = disabled
    uint  _pad;
};

constant uint kTqQRotTgBytes  = 2u * 512u * sizeof(float);
constant uint kTqOUnrotTgBytes = 512u * sizeof(float);
static_assert(kTqQRotTgBytes   == 4096u && kTqQRotTgBytes   <= 16384u, "turboquant_q_rotate TG cap");
static_assert(kTqOUnrotTgBytes == 2048u && kTqOUnrotTgBytes <= 16384u, "turboquant_o_unrotate TG cap");

kernel void turboquant_q_rotate(
    constant TurboQuantPrefillParams& pc [[buffer(0)]],
    const device float* Q_in             [[buffer(1)]], // [batch, n_heads, head_dim]
    device half*        Q_rot_out        [[buffer(2)]], // [batch, n_heads, head_dim]
    device half*        Q_qjl_out        [[buffer(3)]], // [batch, n_heads, head_dim]
    uint3 tgid                           [[threadgroup_position_in_grid]],
    uint  t                              [[thread_index_in_threadgroup]])
{
    threadgroup float sQrot[512];
    threadgroup float sQqjl[512];

    const uint tok = tgid.x;
    const uint qh  = tgid.y;
    if (tok >= pc.batch || qh >= pc.n_heads) return;

    const uint  hd    = pc.head_dim;
    const ulong qBase = ulong(tok * pc.n_heads + qh) * ulong(hd);

    for (uint d = t; d < hd; d += 128u) {
        sQrot[d] = (Q_in[qBase + d] * pc.attn_scale) * tq_rademacher(d, kSeedPi);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    tg_fwht_normalized(sQrot, hd, t);

    for (uint d = t; d < hd; d += 128u) {
        float qr = sQrot[d];
        Q_rot_out[qBase + d] = half(qr);
        sQqjl[d] = qr * tq_rademacher(d, kSeedQjl);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    tg_fwht_normalized(sQqjl, hd, t);

    for (uint d = t; d < hd; d += 128u) {
        Q_qjl_out[qBase + d] = half(sQqjl[d]);
    }
}

kernel void turboquant_kv_decode_half(
    constant TurboQuantPrefillParams& pc [[buffer(0)]],
    const device uint* K_cache           [[buffer(1)]],
    const device uint* V_cache           [[buffer(2)]],
    const device uint* K_verify          [[buffer(3)]],
    const device uint* V_verify          [[buffer(4)]],
    device half*       K_mse_out         [[buffer(5)]], // [chunk_len, n_kv_heads, head_dim]
    device half*       K_qjl_out         [[buffer(6)]], // [chunk_len, n_kv_heads, head_dim]
    device half*       V_rot_out         [[buffer(7)]], // [chunk_len, n_kv_heads, head_dim]
    uint3 tgid                           [[threadgroup_position_in_grid]],
    uint  t                              [[thread_index_in_threadgroup]])
{
    const uint i   = tgid.x;
    const uint kvh = tgid.y;
    if (i >= pc.chunk_len || kvh >= pc.n_kv_heads) return;

    const uint  hd          = pc.head_dim;
    const uint  blocks32    = hd >> 5u;
    const uint  nMseWords   = hd >> 4u;
    const uint  slotWords   = 1u + 3u * blocks32;
    const uint  rowWords    = pc.n_kv_heads * slotWords;
    const bool  isStagedSwa = (pc.flags & 1u) != 0u;
    const uint  p           = pc.chunk_start + i;
    const bool  fromVer     = isStagedSwa && (p >= pc.base_pos);
    const uint  slot        = fromVer ? (p - pc.base_pos) : ((pc.sliding_window > 0u) ? (p % pc.sliding_window) : p);
    const ulong srcOff      = ulong(slot) * ulong(rowWords) + ulong(kvh * slotWords);
    const device uint* kp   = (fromVer ? K_verify : K_cache) + srcOff;
    const device uint* vp   = (fromVer ? V_verify : V_cache) + srcOff;

    const half2 kn       = as_type<half2>(kp[0]);
    const float kNorm    = float(kn.x);
    const float rNorm    = float(kn.y);
    const float vNorm    = float(as_type<half2>(vp[0]).x);
    const float invSqrtD = rsqrt(float(hd));
    const float qjlScale = sqrt(1.5707963268f / float(hd));
    const float qjlCoeff = kNorm * qjlScale * rNorm;

    const float c2_lo = tq_beta2_centroid(hd, 2u, invSqrtD);
    const float c2_hi = tq_beta2_centroid(hd, 3u, invSqrtD);
    const float v0    = tq_beta3_centroid(hd, 4u, invSqrtD);
    const float v1    = tq_beta3_centroid(hd, 5u, invSqrtD);
    const float v2    = tq_beta3_centroid(hd, 6u, invSqrtD);
    const float v3    = tq_beta3_centroid(hd, 7u, invSqrtD);

    const ulong dstOff = ulong(i * pc.n_kv_heads + kvh) * ulong(hd);
    const uint  lane   = t & 31u;
    const uint  sg     = t >> 5u;

    for (uint b = sg; b < blocks32; b += 4u) {
        uint d    = (b << 5u) + lane;
        uint wMse = kp[1u + (b << 1u) + (lane >> 4u)];
        uint q2   = (wMse >> ((lane & 15u) << 1u)) & 3u;
        K_mse_out[dstOff + d] = half(kNorm * tq_decode2_branchless(q2, c2_lo, c2_hi));

        uint wQjl = kp[1u + nMseWords + b];
        float sgn = ((wQjl >> lane) & 1u) ? 1.0f : -1.0f;
        K_qjl_out[dstOff + d] = half(qjlCoeff * sgn);

        uint b0 = vp[1u + b * 3u + 0u];
        uint b1 = vp[1u + b * 3u + 1u];
        uint b2 = vp[1u + b * 3u + 2u];
        V_rot_out[dstOff + d] = half(vNorm * tq_decode3_branchless(b0, b1, b2, lane, v0, v1, v2, v3));
    }
}

kernel void turboquant_o_unrotate(
    constant TurboQuantPrefillParams& pc [[buffer(0)]],
    const device float* O_rot_in         [[buffer(1)]], // [batch, n_heads, head_dim] (normalized)
    device float*       Out              [[buffer(2)]], // [batch, n_heads, head_dim]
    uint3 tgid                           [[threadgroup_position_in_grid]],
    uint  t                              [[thread_index_in_threadgroup]])
{
    threadgroup float sRot[512];
    const uint tok = tgid.x;
    const uint qh  = tgid.y;
    if (tok >= pc.batch || qh >= pc.n_heads) return;

    const uint  hd    = pc.head_dim;
    const ulong qBase = ulong(tok * pc.n_heads + qh) * ulong(hd);
    for (uint d = t; d < hd; d += 128u) {
        sRot[d] = O_rot_in[qBase + d];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    tg_fwht_normalized(sRot, hd, t);
    for (uint d = t; d < hd; d += 128u) {
        Out[qBase + d] = sRot[d] * tq_rademacher(d, kSeedPi);
    }
}

#ifdef STRIX_METAL_HAS_TENSOR
template<short DK, short Q = 32, short C = 64, short NSG = 8>
kernel void turboquant_flash_attn_tensor(
    constant TurboQuantPrefillParams& pc [[buffer(0)]],
    const device half*  Q_rot            [[buffer(1)]], // [batch, n_heads, DK]
    const device half*  Q_qjl            [[buffer(2)]], // [batch, n_heads, DK]
    const device half*  K_mse            [[buffer(3)]], // [chunk_len, n_kv_heads, DK]
    const device half*  K_qjl            [[buffer(4)]], // [chunk_len, n_kv_heads, DK]
    const device half*  V_rot            [[buffer(5)]], // [chunk_len, n_kv_heads, DK]
    device float*       M_buf            [[buffer(6)]], // [batch, n_heads]
    device float*       L_buf            [[buffer(7)]], // [batch, n_heads]
    device float*       O_rot_buf        [[buffer(8)]], // [batch, n_heads, DK]
    uint3  tgid                          [[threadgroup_position_in_grid]],
    ushort t                             [[thread_index_in_threadgroup]],
    ushort sg                            [[simdgroup_index_in_threadgroup]],
    ushort lane                          [[thread_index_in_simdgroup]])
{
    constexpr short NW = 32;
    constexpr short NQ = Q / NSG;
    constexpr short NC = C / NW;
    static_assert((uint(Q) * uint(C) * sizeof(float) +
                   uint(Q) * uint(C) * sizeof(half) +
                   uint(Q) * sizeof(float) + sizeof(int)) <= 16384u,
                  "turboquant_flash_attn_tensor exceeds 16 KiB 2x-occupancy TG target");

    threadgroup float ss[Q * C]; // 8,192 B
    threadgroup half  sp[Q * C]; // 4,096 B
    threadgroup float sr[Q];     //   128 B
    threadgroup int   sf[1];     //     4 B

    const uint q0 = tgid.x * uint(Q);
    const uint qh = tgid.y;
    if (q0 >= pc.batch || qh >= pc.n_heads) return;

    const int  tileQ    = int(min(uint(Q), pc.batch - q0));
    const uint groupSz  = max(1u, pc.n_heads / pc.n_kv_heads);
    const uint kvh      = qh / groupSz;
    const uint qStride  = pc.n_heads * uint(DK);
    const uint kvStride = pc.n_kv_heads * uint(DK);
    const uint kvhOff   = kvh * uint(DK);
    const uint swa      = pc.sliding_window;
    const bool isFirst  = (pc.flags & 2u) != 0u;
    const bool isLast   = (pc.flags & 4u) != 0u;

    const ulong qOff = ulong(q0 * pc.n_heads + qh) * ulong(DK);
    device half* Qr = (device half*)Q_rot + qOff;
    device half* Qj = (device half*)Q_qjl + qOff;
    device half* Km = (device half*)K_mse + ulong(kvhOff);
    device half* Kj = (device half*)K_qjl + ulong(kvhOff);
    device half* Vr = (device half*)V_rot + ulong(kvhOff);

    auto tq_rot = tensor(Qr, dextents<int32_t, 2>(DK, tileQ), array<int, 2>({1, int(qStride)}));
    auto tq_qjl = tensor(Qj, dextents<int32_t, 2>(DK, tileQ), array<int, 2>({1, int(qStride)}));
    auto ts     = tensor(ss, dextents<int32_t, 2>(C, Q));

    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(
            Q, C, DK, false, true, false,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
        execution_simdgroups<NSG>> mm_qk;

    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(
            Q, DK, static_cast<int>(dynamic_extent), false, false, false,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
        execution_simdgroups<NSG>> mm_pv;

    auto tk_proto = tensor(Km, dextents<int32_t, 2>(DK, C), array<int, 2>({1, int(kvStride)}));
    auto cS = mm_qk.template get_destination_cooperative_tensor<decltype(tq_rot), decltype(tk_proto), float>();

    auto tp_proto = tensor(sp, dextents<int32_t, 2>(C, Q), array<int, 2>({1, C}));
    auto tv_proto = tensor(Vr, dextents<int32_t, 2>(DK, C), array<int, 2>({1, int(kvStride)}));
    auto co = mm_pv.template get_destination_cooperative_tensor<decltype(tp_proto), decltype(tv_proto), float>();

    float M[NQ];
    float S[NQ];
    if (isFirst) {
        #pragma unroll
        for (short jj = 0; jj < NQ; ++jj) {
            M[jj] = -1e30f;
            S[jj] = 0.0f;
        }
        #pragma unroll
        for (short i = 0; i < co.get_capacity(); ++i) {
            if (co.is_valid_element(i)) co[i] = 0.0f;
        }
    } else {
        #pragma unroll
        for (short jj = 0; jj < NQ; ++jj) {
            const uint qi = q0 + uint(jj * NSG + short(sg));
            if (qi < pc.batch) {
                const ulong mlIdx = ulong(qi) * ulong(pc.n_heads) + ulong(qh);
                M[jj] = M_buf[mlIdx];
                S[jj] = L_buf[mlIdx];
            } else {
                M[jj] = -1e30f;
                S[jj] = 0.0f;
            }
        }
        auto tO_in = tensor(O_rot_buf + qOff, dextents<int32_t, 2>(DK, tileQ), array<int, 2>({1, int(qStride)}));
        co.load(tO_in);
    }
    if (t == 0u) sf[0] = 0;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint qLastIdx = min(q0 + uint(Q), pc.batch) - 1u;
    const uint qLastPos = pc.base_pos + qLastIdx;
    int iter_id = 0;

    for (uint off = 0u; off < pc.chunk_len; off += uint(C)) {
        const uint kv0 = pc.chunk_start + off;
        if (kv0 > qLastPos) break;
        const uint validC = min(uint(C), pc.chunk_len - off);
        iter_id++;

        // 1a. Exact rotated Q_rot * K_mse^T + Q_qjl * K_qjl^T -> ss[Q, C]
        #pragma unroll
        for (short i = 0; i < cS.get_capacity(); ++i) {
            if (cS.is_valid_element(i)) cS[i] = 0.0f;
        }
        {
            auto tk_m = tensor(Km + ulong(off) * ulong(kvStride),
                               dextents<int32_t, 2>(DK, int(validC)),
                               array<int, 2>({1, int(kvStride)}));
            auto tk_j = tensor(Kj + ulong(off) * ulong(kvStride),
                               dextents<int32_t, 2>(DK, int(validC)),
                               array<int, 2>({1, int(kvStride)}));
            mm_qk.run(tq_rot, tk_m, cS);
            mm_qk.run(tq_qjl, tk_j, cS);
            cS.store(ts);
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
                const bool valid = (col < validC) && (qi < pc.batch) && (p <= qPos) && (p >= winMin);
                v[ii] = valid;
                const float val = valid ? lean_apply_softcap(ss[j * C + int(col)], pc.softcap) : -1e30f;
                s[ii] = val;
                rowMax = max(rowMax, val);
            }
            rowMax = simd_max(rowMax);

            float ms = 1.0f;
            if (rowMax > -1e29f && rowMax > M[jj]) {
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

        // 1c. Lazy O_acc rescale + P[Q, validC] * V_rot[validC, DK] -> co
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
            auto tv   = tensor(Vr + ulong(off) * ulong(kvStride),
                               dextents<int32_t, 2>(DK, int(validC)),
                               array<int, 2>({1, int(kvStride)}));
            mm_pv.run(tp_v, tv, co);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (isLast) {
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
    } else {
        #pragma unroll
        for (short jj = 0; jj < NQ; ++jj) {
            const uint qi = q0 + uint(jj * NSG + short(sg));
            if (lane == 0u && qi < pc.batch) {
                const ulong mlIdx = ulong(qi) * ulong(pc.n_heads) + ulong(qh);
                M_buf[mlIdx] = M[jj];
                L_buf[mlIdx] = S[jj];
            }
        }
    }

    auto tO_out = tensor(O_rot_buf + qOff, dextents<int32_t, 2>(DK, tileQ), array<int, 2>({1, int(qStride)}));
    co.store(tO_out);
}

typedef decltype(turboquant_flash_attn_tensor<256, 32>) turboquant_flash_attn_tensor_t;
template [[host_name("turboquant_flash_attn_tensor_d64")]]  kernel turboquant_flash_attn_tensor_t turboquant_flash_attn_tensor<64,  32>;
template [[host_name("turboquant_flash_attn_tensor_d128")]] kernel turboquant_flash_attn_tensor_t turboquant_flash_attn_tensor<128, 32>;
template [[host_name("turboquant_flash_attn_tensor_d256")]] kernel turboquant_flash_attn_tensor_t turboquant_flash_attn_tensor<256, 32>;
template [[host_name("turboquant_flash_attn_tensor_d512")]] kernel turboquant_flash_attn_tensor_t turboquant_flash_attn_tensor<512, 32>;
#endif

// ============================================================================
// 8. Asymmetric K8V3 KV Cache (TurboQuant+ inspired, arXiv:2504.19874):
//    - K: Q8_0-style per-32 half scale + 32 signed int8 (9 uint32 words/32 dims = 9.0 bpw!)
//         Eliminates Q4+TQ3 symmetric attention-score drift (~45 dB SQNR on K!).
//    - V: Exact 3-bit Beta Lloyd-Max rotated bit-planes (1 + 3*(hd/32) uint32 words = 3.0 bpw!)
//         with single inverse Pi^T FWHT after merge + Sparse-V unpack skipping!
//    - Gemma 4 26B @ 32K (swa=25 win=1024, global=5): 236.2 MiB K + 80.8 MiB V = 317.0 MiB
//      (-97.7% vs F32 14,080 MiB, 2.65x smaller than FP16 840 MiB!).
//    - Threadgroup memory audit:
//        * k8v3_kv_encode:           2,064 B (<= 16 KiB)
//        * k8v3_attn_streamk:        8,228 B (<= 16 KiB, 2x occupancy!)
//        * k8v3_kv_decode_half:          0 B
//        * k8v3_flash_attn_tensor:  12,420 B (<= 16 KiB, 2x occupancy!)
// ============================================================================
constant uint kK8V3StreamKTgBytes = 4u * 512u * sizeof(float) + 8u * sizeof(float) + sizeof(uint);
static_assert(kK8V3StreamKTgBytes == 8228u && kK8V3StreamKTgBytes <= 16384u, "k8v3_attn_streamk TG cap");

inline float k8_dot_block32(const device uint* kp, uint b, const thread float* qv, uint lane) {
    // kp[b * 9u + 0u] = half2(scale, 0), kp[b * 9u + 1..8] = 32 signed int8 packed 4/word
    const uint base = b * 9u;
    const float sc  = float(as_type<half2>(kp[base]).x);
    const uint w    = kp[base + 1u + (lane >> 2u)];
    const int  iv   = extract_bits(int(w), int((lane & 3u) << 3u), 8);
    return (sc * float(iv)) * qv[b];
}

inline void k8_decode_block32_half(const device uint* kp, uint b, device half* dst, uint lane) {
    const uint base = b * 9u;
    const float sc  = float(as_type<half2>(kp[base]).x);
    const uint w    = kp[base + 1u + (lane >> 2u)];
    const int  iv   = extract_bits(int(w), int((lane & 3u) << 3u), 8);
    dst[(b << 5u) + lane] = half(sc * float(iv));
}

kernel void k8v3_kv_encode(
    constant TurboQuantEncodeParams& pc [[buffer(0)]],
    const device float* K_in            [[buffer(1)]],
    const device float* V_in            [[buffer(2)]],
    device uint*        K_dst           [[buffer(3)]],
    device uint*        V_dst           [[buffer(4)]],
    uint3 tgid                          [[threadgroup_position_in_grid]],
    uint  t                             [[thread_index_in_threadgroup]],
    uint  sg                            [[simdgroup_index_in_threadgroup]],
    uint  lane                          [[thread_index_in_simdgroup]])
{
    threadgroup float sBuf[512]; // 2,048 B
    threadgroup float sRed[4];   //    16 B

    const uint tok = tgid.x;
    const uint kvh = tgid.y;
    if (tok >= pc.batch || kvh >= pc.n_kv_heads) return;

    const uint hd          = pc.head_dim;
    const uint blocks32    = hd >> 5u;
    const uint kSlotWords  = 9u * blocks32;
    const uint vSlotWords  = 1u + 3u * blocks32;
    const bool toVerify    = (pc.flags & 1u) != 0u;
    const uint pos         = pc.base_pos + tok;
    const uint dstSlot     = toVerify ? tok : ((pc.sliding_window > 0u) ? (pos % pc.sliding_window) : pos);
    const ulong inOff      = ulong(tok * pc.n_kv_heads + kvh) * ulong(hd);
    const ulong kDstOff    = ulong(dstSlot * pc.n_kv_heads + kvh) * ulong(kSlotWords);
    const ulong vDstOff    = ulong(dstSlot * pc.n_kv_heads + kvh) * ulong(vSlotWords);
    const float sqrtD      = sqrt(float(hd));

    // --- A. Encode K (per-32 FP16 scale + signed int8) ---
    for (uint b = sg; b < blocks32; b += 4u) {
        const float kv = K_in[inOff + (b << 5u) + lane];
        const float amax = simd_max(fabs(kv));
        const float sc   = (amax > 1e-12f) ? (amax / 127.0f) : 0.0f;
        const float inv  = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
        const int   qi   = clamp(int(rint(kv * inv)), -127, 127);
        const uint  qb   = uint(qi) & 0xFFu;
        const uint  l0   = (lane & ~3u);
        const uint  b0   = simd_shuffle(qb, l0 + 0u);
        const uint  b1   = simd_shuffle(qb, l0 + 1u);
        const uint  b2   = simd_shuffle(qb, l0 + 2u);
        const uint  b3   = simd_shuffle(qb, l0 + 3u);
        if (lane == 0u) {
            K_dst[kDstOff + b * 9u] = as_type<uint>(half2(half(sc), half(0.0h)));
        }
        if ((lane & 3u) == 0u) {
            K_dst[kDstOff + b * 9u + 1u + (lane >> 2u)] = b0 | (b1 << 8u) | (b2 << 16u) | (b3 << 24u);
        }
    }

    // --- B. Encode V (exact 3-bit Beta Lloyd-Max rotated bit-planes) ---
    float sumSq = 0.0f;
    for (uint d = t; d < hd; d += 128u) {
        float v = V_in[inOff + d];
        sBuf[d] = v;
        sumSq += v * v;
    }
    sumSq = simd_sum(sumSq);
    if (lane == 0u) sRed[sg] = sumSq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float vNorm    = sqrt(sRed[0] + sRed[1] + sRed[2] + sRed[3]);
    float invVNorm = (vNorm > 1e-12f) ? (1.0f / vNorm) : 0.0f;

    if (t == 0u) {
        V_dst[vDstOff] = as_type<uint>(half2(half(vNorm), half(0.0h)));
    }
    for (uint d = t; d < hd; d += 128u) {
        sBuf[d] = (sBuf[d] * invVNorm) * tq_rademacher(d, kSeedPi);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    tg_fwht_normalized(sBuf, hd, t);

    for (uint b = t; b < blocks32; b += 128u) {
        uint b0 = 0u, b1 = 0u, b2 = 0u;
        uint base = b * 32u;
        #pragma unroll
        for (uint i = 0u; i < 32u; ++i) {
            uint q = tq_quant3(sBuf[base + i] * sqrtD, hd);
            b0 |= ((q & 1u) << i);
            b1 |= (((q >> 1u) & 1u) << i);
            b2 |= (((q >> 2u) & 1u) << i);
        }
        V_dst[vDstOff + 1u + b * 3u + 0u] = b0;
        V_dst[vDstOff + 1u + b * 3u + 1u] = b1;
        V_dst[vDstOff + 1u + b * 3u + 2u] = b2;
    }
}

kernel void k8v3_kv_commit(
    constant TurboQuantCommitParams& pc [[buffer(0)]],
    const device uint* K_src            [[buffer(1)]],
    const device uint* V_src            [[buffer(2)]],
    device uint*       K_dst            [[buffer(3)]],
    device uint*       V_dst            [[buffer(4)]],
    const device uint* accept_nodes     [[buffer(5)]],
    uint gid                            [[thread_position_in_grid]])
{
    const uint blocks32   = pc.head_dim >> 5u;
    const uint kSlotWords = 9u * blocks32;
    const uint vSlotWords = 1u + 3u * blocks32;
    const uint kRowWords  = pc.n_kv_heads * kSlotWords;
    const uint vRowWords  = pc.n_kv_heads * vSlotWords;
    const uint totalK     = pc.count * kRowWords;
    const uint totalV     = pc.count * vRowWords;
    const uint maxTotal   = max(totalK, totalV);
    if (gid >= maxTotal) return;

    if (gid < totalK) {
        const uint tok    = gid / kRowWords;
        const uint wOff   = gid - tok * kRowWords;
        const uint srcTok = ((pc.flags & 1u) != 0u) ? accept_nodes[tok] : tok;
        const uint dstPos = pc.base_pos + tok;
        const uint dstRow = (pc.sliding_window > 0u) ? (dstPos % pc.sliding_window) : dstPos;
        K_dst[ulong(dstRow) * ulong(kRowWords) + ulong(wOff)] = K_src[ulong(srcTok) * ulong(kRowWords) + ulong(wOff)];
    }
    if (gid < totalV) {
        const uint tok    = gid / vRowWords;
        const uint wOff   = gid - tok * vRowWords;
        const uint srcTok = ((pc.flags & 1u) != 0u) ? accept_nodes[tok] : tok;
        const uint dstPos = pc.base_pos + tok;
        const uint dstRow = (pc.sliding_window > 0u) ? (dstPos % pc.sliding_window) : dstPos;
        V_dst[ulong(dstRow) * ulong(vRowWords) + ulong(wOff)] = V_src[ulong(srcTok) * ulong(vRowWords) + ulong(wOff)];
    }
}

template<uint BLOCKS32>
inline void k8v3_scan_range(
    const device uint* K_buf,
    const device uint* V_buf,
    const thread float (&qv)[BLOCKS32],
    uint pLo,
    uint pHi,
    uint swa,
    uint kRowWords,
    uint vRowWords,
    uint kvhKOff,
    uint kvhVOff,
    uint sg,
    uint lane,
    float v0, float v1, float v2, float v3,
    float softcap,
    thread float& mVal,
    thread float& lVal,
    thread float (&acc)[BLOCKS32])
{
    for (uint p = pLo + sg; p < pHi; p += 4u) {
        const uint slot = (swa > 0u) ? (p % swa) : p;
        const device uint* kp = K_buf + ulong(slot) * ulong(kRowWords) + ulong(kvhKOff);

        float dp = 0.0f;
        #pragma unroll
        for (uint b = 0u; b < BLOCKS32; ++b) {
            dp += k8_dot_block32(kp, b, qv, lane);
        }
        const float score = lean_apply_softcap(simd_sum(dp), softcap);

        // TurboQuant+ Sparse-V: skip V DRAM load, 3-bit unpack & FMA when exp(score - mVal) < 1e-5f
        if (mVal > -1e29f && score < mVal - 11.5f) {
            continue;
        }

        const float mNew  = max(mVal, score);
        const float alpha = exp(mVal - mNew);
        const float w     = exp(score - mNew);
        lVal = lVal * alpha + w;
        mVal = mNew;

        const device uint* vp = V_buf + ulong(slot) * ulong(vRowWords) + ulong(kvhVOff);
        const float vNorm = float(as_type<half2>(vp[0]).x);
        const float wv    = w * vNorm;
        #pragma unroll
        for (uint b = 0u; b < BLOCKS32; ++b) {
            uint b0 = vp[1u + b * 3u + 0u];
            uint b1 = vp[1u + b * 3u + 1u];
            uint b2 = vp[1u + b * 3u + 2u];
            float vVal = tq_decode3_branchless(b0, b1, b2, lane, v0, v1, v2, v3);
            acc[b] = fma(vVal, wv, acc[b] * alpha);
        }
    }
}

kernel void k8v3_attn_streamk(
    constant LeanAttnParams& pc     [[buffer(0)]],
    const device float* Q           [[buffer(1)]],
    const device uint*  K_cache     [[buffer(2)]],
    const device uint*  V_cache     [[buffer(3)]],
    const device uint*  K_verify    [[buffer(4)]],
    const device uint*  V_verify    [[buffer(5)]],
    const device uint*  tree_mask   [[buffer(6)]],
    const device uint*  node_pos    [[buffer(7)]],
    device float*       Out         [[buffer(8)]],
    device float*       PartialM    [[buffer(9)]],
    device float*       PartialL    [[buffer(10)]],
    device float*       PartialO    [[buffer(11)]],
    device atomic_uint* TaskCounts  [[buffer(12)]],
    uint3 tgid                      [[threadgroup_position_in_grid]],
    uint  t                         [[thread_index_in_threadgroup]],
    uint  sg                        [[simdgroup_index_in_threadgroup]],
    uint  lane                      [[thread_index_in_simdgroup]])
{
    threadgroup float sAcc[4 * 512]; // 8,192 B (aliases sRot[512] on fullTask!)
    threadgroup float sM[4];         //    16 B
    threadgroup float sL[4];         //    16 B
    threadgroup uint  sSlot;         //     4 B

    const uint cid     = tgid.x;
    const uint numCtas = max(1u, pc.num_ctas);
    if (cid >= numCtas) return;

    const uint nTasks     = pc.batch * pc.n_heads;
    const uint hd         = pc.head_dim;
    const uint blocks32   = hd >> 5u;
    const uint kSlotWords = 9u * blocks32;
    const uint vSlotWords = 1u + 3u * blocks32;
    const uint kRowWords  = pc.n_kv_heads * kSlotWords;
    const uint vRowWords  = pc.n_kv_heads * vSlotWords;
    const uint swa        = pc.sliding_window;
    const uint tileSz     = max(64u, pc.kv_tile);

    const bool isTree        = (pc.flags & 1u) != 0u;
    const bool isSingleNode  = (pc.flags & 2u) != 0u;
    const bool hasMask       = (pc.flags & 4u) != 0u;
    const bool hasPos        = (pc.flags & 8u) != 0u;
    const bool onlyCommitted = (pc.flags & 16u) != 0u;

    const uint maxCommitted = (isTree || onlyCommitted) ? pc.base_pos : (pc.base_pos + pc.batch);
    const uint maxSpan      = (swa > 0u) ? min(maxCommitted, swa) : maxCommitted;
    const uint tilesPerTask = max(1u, (maxSpan + tileSz - 1u) / tileSz);
    const ulong totalTiles  = ulong(nTasks) * ulong(tilesPerTask);

    const uint tStart = uint((ulong(cid) * totalTiles) / ulong(numCtas));
    const uint tEnd   = uint((ulong(cid + 1u) * totalTiles) / ulong(numCtas));
    if (tStart >= tEnd) return;

    const uint  groupSize = max(1u, pc.n_heads / pc.n_kv_heads);
    const float invSqrtD  = rsqrt(float(hd));
    const float v0        = tq_beta3_centroid(hd, 4u, invSqrtD);
    const float v1        = tq_beta3_centroid(hd, 5u, invSqrtD);
    const float v2        = tq_beta3_centroid(hd, 6u, invSqrtD);
    const float v3        = tq_beta3_centroid(hd, 7u, invSqrtD);

    uint curTile = tStart;
    while (curTile < tEnd) {
        const uint taskId   = curTile / tilesPerTask;
        const uint localLo  = curTile - taskId * tilesPerTask;
        const uint taskEnd  = (taskId + 1u) * tilesPerTask;
        const uint runEnd   = min(tEnd, taskEnd);
        const uint localHi  = runEnd - taskId * tilesPerTask;
        const bool fullTask = (localLo == 0u && localHi == tilesPerTask);

        const uint tok     = taskId / pc.n_heads;
        const uint qh      = taskId - tok * pc.n_heads;
        const uint kvh     = qh / groupSize;
        const uint kvhKOff = kvh * kSlotWords;
        const uint kvhVOff = kvh * vSlotWords;
        const uint maskIdx = isSingleNode ? pc._pad : tok;

        uint qPos = pc.base_pos + maskIdx;
        if (isTree && hasPos) qPos = node_pos[maskIdx];
        const uint winStart     = (swa > 0u && (qPos + 1u) > swa) ? ((qPos + 1u) - swa) : 0u;
        const uint committedEnd = (isTree || onlyCommitted) ? pc.base_pos : (qPos + 1u);
        const uint pLo = min(winStart + localLo * tileSz, committedEnd);
        const uint pHi = (localHi == tilesPerTask) ? committedEnd : min(winStart + localHi * tileSz, committedEnd);

        const ulong qBase = ulong(tok * pc.n_heads + qh) * ulong(hd);
        float mVal = -1e30f;
        float lVal = 0.0f;

        if (blocks32 == 16u) {
            float qv[16], acc[16];
            #pragma unroll
            for (uint b = 0u; b < 16u; ++b) { qv[b] = Q[qBase + (b << 5u) + lane] * pc.attn_scale; acc[b] = 0.0f; }
            k8v3_scan_range<16u>(K_cache, V_cache, qv, pLo, pHi, swa, kRowWords, vRowWords, kvhKOff, kvhVOff,
                                 sg, lane, v0, v1, v2, v3, pc.softcap, mVal, lVal, acc);
            #pragma unroll
            for (uint b = 0u; b < 16u; ++b) sAcc[sg * 512u + (b << 5u) + lane] = acc[b];
        } else if (blocks32 == 8u) {
            float qv[8], acc[8];
            #pragma unroll
            for (uint b = 0u; b < 8u; ++b) { qv[b] = Q[qBase + (b << 5u) + lane] * pc.attn_scale; acc[b] = 0.0f; }
            k8v3_scan_range<8u>(K_cache, V_cache, qv, pLo, pHi, swa, kRowWords, vRowWords, kvhKOff, kvhVOff,
                                sg, lane, v0, v1, v2, v3, pc.softcap, mVal, lVal, acc);
            #pragma unroll
            for (uint b = 0u; b < 8u; ++b) sAcc[sg * 512u + (b << 5u) + lane] = acc[b];
        } else if (blocks32 == 4u) {
            float qv[4], acc[4];
            #pragma unroll
            for (uint b = 0u; b < 4u; ++b) { qv[b] = Q[qBase + (b << 5u) + lane] * pc.attn_scale; acc[b] = 0.0f; }
            k8v3_scan_range<4u>(K_cache, V_cache, qv, pLo, pHi, swa, kRowWords, vRowWords, kvhKOff, kvhVOff,
                                sg, lane, v0, v1, v2, v3, pc.softcap, mVal, lVal, acc);
            #pragma unroll
            for (uint b = 0u; b < 4u; ++b) sAcc[sg * 512u + (b << 5u) + lane] = acc[b];
        } else {
            float qv[2], acc[2];
            qv[0] = Q[qBase + lane] * pc.attn_scale;       acc[0] = 0.0f;
            qv[1] = Q[qBase + 32u + lane] * pc.attn_scale; acc[1] = 0.0f;
            k8v3_scan_range<2u>(K_cache, V_cache, qv, pLo, pHi, swa, kRowWords, vRowWords, kvhKOff, kvhVOff,
                                sg, lane, v0, v1, v2, v3, pc.softcap, mVal, lVal, acc);
            sAcc[sg * 512u + lane]       = acc[0];
            sAcc[sg * 512u + 32u + lane] = acc[1];
        }

        // Active verify / DraftTree nodes
        if (localHi == tilesPerTask && isTree && !onlyCommitted) {
            const uint mask   = (hasMask && maskIdx < 16u) ? tree_mask[maskIdx] : 0xFFFFu;
            const uint nNodes = hasMask ? min(isSingleNode ? (maskIdx + 1u) : pc.batch, 16u) : (tok + 1u);
            for (uint rel = sg; rel < nNodes; rel += 4u) {
                if (hasMask && ((mask >> rel) & 1u) == 0u) continue;
                uint rPos = hasPos ? node_pos[rel] : (pc.base_pos + rel);
                if (rPos < winStart) continue;
                const device uint* kp = K_verify + ulong(rel) * ulong(kRowWords) + ulong(kvhKOff);
                const device uint* vp = V_verify + ulong(rel) * ulong(vRowWords) + ulong(kvhVOff);
                float dp = 0.0f;
                for (uint b = 0u; b < blocks32; ++b) {
                    const uint base = b * 9u;
                    const float sc  = float(as_type<half2>(kp[base]).x);
                    const uint  w   = kp[base + 1u + (lane >> 2u)];
                    const int   iv  = extract_bits(int(w), int((lane & 3u) << 3u), 8);
                    dp += (sc * float(iv)) * (Q[qBase + (b << 5u) + lane] * pc.attn_scale);
                }
                const float score = lean_apply_softcap(simd_sum(dp), pc.softcap);
                if (mVal > -1e29f && score < mVal - 11.5f) continue;
                const float mNew  = max(mVal, score);
                const float alpha = exp(mVal - mNew);
                const float w     = exp(score - mNew);
                lVal = lVal * alpha + w;
                mVal = mNew;
                const float vNorm = float(as_type<half2>(vp[0]).x);
                const float wv    = w * vNorm;
                for (uint b = 0u; b < blocks32; ++b) {
                    uint b0 = vp[1u + b * 3u + 0u];
                    uint b1 = vp[1u + b * 3u + 1u];
                    uint b2 = vp[1u + b * 3u + 2u];
                    float vVal = tq_decode3_branchless(b0, b1, b2, lane, v0, v1, v2, v3);
                    uint sIdx = sg * 512u + (b << 5u) + lane;
                    sAcc[sIdx] = fma(vVal, wv, sAcc[sIdx] * alpha);
                }
            }
        }

        if (lane == 0u) { sM[sg] = mVal; sL[sg] = lVal; }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float gMax = -1e30f;
        for (uint k = 0u; k < 4u; ++k) if (sL[k] > 0.0f) gMax = max(gMax, sM[k]);
        float w0 = (sL[0] > 0.0f) ? exp(sM[0] - gMax) : 0.0f;
        float w1 = (sL[1] > 0.0f) ? exp(sM[1] - gMax) : 0.0f;
        float w2 = (sL[2] > 0.0f) ? exp(sM[2] - gMax) : 0.0f;
        float w3 = (sL[3] > 0.0f) ? exp(sM[3] - gMax) : 0.0f;
        float gL = sL[0] * w0 + sL[1] * w1 + sL[2] * w2 + sL[3] * w3;

        if (fullTask) {
            const float invL = (gL > 0.0f) ? (1.0f / gL) : 0.0f;
            float merged_reg[4];
            uint nElem = (hd + 127u) >> 7u;
            for (uint e = 0u; e < nElem; ++e) {
                uint d = t + e * 128u;
                merged_reg[e] = (d < hd) ? ((sAcc[0u * 512u + d] * w0 + sAcc[1u * 512u + d] * w1
                                           + sAcc[2u * 512u + d] * w2 + sAcc[3u * 512u + d] * w3) * invL) : 0.0f;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            // Reuse sAcc[0..hd-1] for inverse Pi^T FWHT (0 extra TG bytes!)
            for (uint e = 0u; e < nElem; ++e) {
                uint d = t + e * 128u;
                if (d < hd) sAcc[d] = merged_reg[e];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            tg_fwht_normalized(sAcc, hd, t);
            device float* OutF = Out + qBase;
            for (uint d = t; d < hd; d += 128u) {
                OutF[d] = sAcc[d] * tq_rademacher(d, kSeedPi);
            }
        } else {
            if (t == 0u) {
                sSlot = atomic_fetch_add_explicit(&TaskCounts[taskId], 1u, memory_order_relaxed);
                if (sSlot < pc.max_splits) {
                    uint pIdx = taskId * pc.max_splits + sSlot;
                    PartialM[pIdx] = gMax;
                    PartialL[pIdx] = gL;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sSlot < pc.max_splits) {
                device float* dstP = PartialO + ulong(taskId * pc.max_splits + sSlot) * ulong(hd);
                for (uint d = t; d < hd; d += 128u) {
                    dstP[d] = sAcc[0u * 512u + d] * w0 + sAcc[1u * 512u + d] * w1
                            + sAcc[2u * 512u + d] * w2 + sAcc[3u * 512u + d] * w3;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        curTile = runEnd;
    }
}

kernel void k8v3_kv_decode_half(
    constant TurboQuantPrefillParams& pc [[buffer(0)]],
    const device uint* K_cache           [[buffer(1)]],
    const device uint* V_cache           [[buffer(2)]],
    const device uint* K_verify          [[buffer(3)]],
    const device uint* V_verify          [[buffer(4)]],
    device half*       K_half_out        [[buffer(5)]], // [chunk_len, n_kv_heads, head_dim]
    device half*       V_rot_out         [[buffer(6)]], // [chunk_len, n_kv_heads, head_dim]
    uint3 tgid                           [[threadgroup_position_in_grid]],
    uint  t                              [[thread_index_in_threadgroup]])
{
    const uint i   = tgid.x;
    const uint kvh = tgid.y;
    if (i >= pc.chunk_len || kvh >= pc.n_kv_heads) return;

    const uint  hd          = pc.head_dim;
    const uint  blocks32    = hd >> 5u;
    const uint  kSlotWords  = 9u * blocks32;
    const uint  vSlotWords  = 1u + 3u * blocks32;
    const uint  kRowWords   = pc.n_kv_heads * kSlotWords;
    const uint  vRowWords   = pc.n_kv_heads * vSlotWords;
    const bool  isStagedSwa = (pc.flags & 1u) != 0u;
    const uint  p           = pc.chunk_start + i;
    const bool  fromVer     = isStagedSwa && (p >= pc.base_pos);
    const uint  slot        = fromVer ? (p - pc.base_pos) : ((pc.sliding_window > 0u) ? (p % pc.sliding_window) : p);
    const device uint* kp   = (fromVer ? K_verify : K_cache) + ulong(slot) * ulong(kRowWords) + ulong(kvh * kSlotWords);
    const device uint* vp   = (fromVer ? V_verify : V_cache) + ulong(slot) * ulong(vRowWords) + ulong(kvh * vSlotWords);

    const float vNorm    = float(as_type<half2>(vp[0]).x);
    const float invSqrtD = rsqrt(float(hd));
    const float v0       = tq_beta3_centroid(hd, 4u, invSqrtD);
    const float v1       = tq_beta3_centroid(hd, 5u, invSqrtD);
    const float v2       = tq_beta3_centroid(hd, 6u, invSqrtD);
    const float v3       = tq_beta3_centroid(hd, 7u, invSqrtD);

    const ulong dstOff = ulong(i * pc.n_kv_heads + kvh) * ulong(hd);
    const uint  lane   = t & 31u;
    const uint  sg     = t >> 5u;
    for (uint b = sg; b < blocks32; b += 4u) {
        k8_decode_block32_half(kp, b, K_half_out + dstOff, lane);
        uint b0 = vp[1u + b * 3u + 0u];
        uint b1 = vp[1u + b * 3u + 1u];
        uint b2 = vp[1u + b * 3u + 2u];
        V_rot_out[dstOff + (b << 5u) + lane] = half(vNorm * tq_decode3_branchless(b0, b1, b2, lane, v0, v1, v2, v3));
    }
}

#ifdef STRIX_METAL_HAS_TENSOR
template<short DK, short Q = 32, short C = 64, short NSG = 8>
kernel void k8v3_flash_attn_tensor(
    constant TurboQuantPrefillParams& pc [[buffer(0)]],
    const device half*  Q_half           [[buffer(1)]], // [batch, n_heads, DK] (unrotated!)
    const device half*  K_half           [[buffer(2)]], // [chunk_len, n_kv_heads, DK]
    const device half*  V_rot            [[buffer(3)]], // [chunk_len, n_kv_heads, DK]
    device float*       M_buf            [[buffer(4)]],
    device float*       L_buf            [[buffer(5)]],
    device float*       O_rot_buf        [[buffer(6)]],
    uint3  tgid                          [[threadgroup_position_in_grid]],
    ushort t                             [[thread_index_in_threadgroup]],
    ushort sg                            [[simdgroup_index_in_threadgroup]],
    ushort lane                          [[thread_index_in_simdgroup]])
{
    constexpr short NW = 32;
    constexpr short NQ = Q / NSG;
    constexpr short NC = C / NW;
    threadgroup float ss[Q * C]; // 8,192 B
    threadgroup half  sp[Q * C]; // 4,096 B
    threadgroup float sr[Q];     //   128 B
    threadgroup int   sf[1];     //     4 B

    const uint q0 = tgid.x * uint(Q);
    const uint qh = tgid.y;
    if (q0 >= pc.batch || qh >= pc.n_heads) return;

    const int  tileQ    = int(min(uint(Q), pc.batch - q0));
    const uint groupSz  = max(1u, pc.n_heads / pc.n_kv_heads);
    const uint kvh      = qh / groupSz;
    const uint qStride  = pc.n_heads * uint(DK);
    const uint kvStride = pc.n_kv_heads * uint(DK);
    const uint kvhOff   = kvh * uint(DK);
    const uint swa      = pc.sliding_window;
    const bool isFirst  = (pc.flags & 2u) != 0u;
    const bool isLast   = (pc.flags & 4u) != 0u;

    const ulong qOff = ulong(q0 * pc.n_heads + qh) * ulong(DK);
    device half* Qp = (device half*)Q_half + qOff;
    device half* Kp = (device half*)K_half + ulong(kvhOff);
    device half* Vr = (device half*)V_rot + ulong(kvhOff);

    auto tq = tensor(Qp, dextents<int32_t, 2>(DK, tileQ), array<int, 2>({1, int(qStride)}));
    auto ts = tensor(ss, dextents<int32_t, 2>(C, Q));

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

    auto tp_proto = tensor(sp, dextents<int32_t, 2>(C, Q), array<int, 2>({1, C}));
    auto tv_proto = tensor(Vr, dextents<int32_t, 2>(DK, C), array<int, 2>({1, int(kvStride)}));
    auto co = mm_pv.template get_destination_cooperative_tensor<decltype(tp_proto), decltype(tv_proto), float>();

    float M[NQ];
    float S[NQ];
    if (isFirst) {
        #pragma unroll
        for (short jj = 0; jj < NQ; ++jj) { M[jj] = -1e30f; S[jj] = 0.0f; }
        #pragma unroll
        for (short i = 0; i < co.get_capacity(); ++i) if (co.is_valid_element(i)) co[i] = 0.0f;
    } else {
        #pragma unroll
        for (short jj = 0; jj < NQ; ++jj) {
            const uint qi = q0 + uint(jj * NSG + short(sg));
            if (qi < pc.batch) {
                const ulong mlIdx = ulong(qi) * ulong(pc.n_heads) + ulong(qh);
                M[jj] = M_buf[mlIdx]; S[jj] = L_buf[mlIdx];
            } else {
                M[jj] = -1e30f; S[jj] = 0.0f;
            }
        }
        auto tO_in = tensor(O_rot_buf + qOff, dextents<int32_t, 2>(DK, tileQ), array<int, 2>({1, int(qStride)}));
        co.load(tO_in);
    }
    if (t == 0u) sf[0] = 0;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint qLastPos = pc.base_pos + min(q0 + uint(Q), pc.batch) - 1u;
    int iter_id = 0;

    for (uint off = 0u; off < pc.chunk_len; off += uint(C)) {
        const uint kv0 = pc.chunk_start + off;
        if (kv0 > qLastPos) break;
        const uint validC = min(uint(C), pc.chunk_len - off);
        iter_id++;

        {
            auto tk = tensor(Kp + ulong(off) * ulong(kvStride),
                             dextents<int32_t, 2>(DK, int(validC)),
                             array<int, 2>({1, int(kvStride)}));
            mm_qk.run(tq, tk, ts);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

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
                const bool valid = (col < validC) && (qi < pc.batch) && (p <= qPos) && (p >= winMin);
                v[ii] = valid;
                const float val = valid ? lean_apply_softcap(ss[j * C + int(col)] * pc.attn_scale, pc.softcap) : -1e30f;
                s[ii] = val;
                rowMax = max(rowMax, val);
            }
            rowMax = simd_max(rowMax);
            float ms = 1.0f;
            if (rowMax > -1e29f && rowMax > M[jj]) {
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

        if (sf[0] == iter_id) {
            #pragma unroll
            for (short i = 0; i < co.get_capacity(); ++i) {
                if (co.is_valid_element(i)) co[i] *= sr[co.get_multidimensional_index(i)[1]];
            }
        }
        {
            auto tp_v = tensor(sp, dextents<int32_t, 2>(int(validC), Q), array<int, 2>({1, C}));
            auto tv   = tensor(Vr + ulong(off) * ulong(kvStride),
                               dextents<int32_t, 2>(DK, int(validC)),
                               array<int, 2>({1, int(kvStride)}));
            mm_pv.run(tp_v, tv, co);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (isLast) {
        #pragma unroll
        for (short jj = 0; jj < NQ; ++jj) {
            const short j = jj * NSG + short(sg);
            if (lane == 0u) sr[j] = (S[jj] > 0.0f) ? (1.0f / S[jj]) : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (short i = 0; i < co.get_capacity(); ++i) {
            if (co.is_valid_element(i)) co[i] *= sr[co.get_multidimensional_index(i)[1]];
        }
    } else {
        #pragma unroll
        for (short jj = 0; jj < NQ; ++jj) {
            const uint qi = q0 + uint(jj * NSG + short(sg));
            if (lane == 0u && qi < pc.batch) {
                const ulong mlIdx = ulong(qi) * ulong(pc.n_heads) + ulong(qh);
                M_buf[mlIdx] = M[jj]; L_buf[mlIdx] = S[jj];
            }
        }
    }
    auto tO_out = tensor(O_rot_buf + qOff, dextents<int32_t, 2>(DK, tileQ), array<int, 2>({1, int(qStride)}));
    co.store(tO_out);
}

typedef decltype(k8v3_flash_attn_tensor<256, 32>) k8v3_flash_attn_tensor_t;
template [[host_name("k8v3_flash_attn_tensor_d64")]]  kernel k8v3_flash_attn_tensor_t k8v3_flash_attn_tensor<64,  32>;
template [[host_name("k8v3_flash_attn_tensor_d128")]] kernel k8v3_flash_attn_tensor_t k8v3_flash_attn_tensor<128, 32>;
template [[host_name("k8v3_flash_attn_tensor_d256")]] kernel k8v3_flash_attn_tensor_t k8v3_flash_attn_tensor<256, 32>;
template [[host_name("k8v3_flash_attn_tensor_d512")]] kernel k8v3_flash_attn_tensor_t k8v3_flash_attn_tensor<512, 32>;
#endif

// ============================================================================
// 9. Pillar 24: HorizonKV Sparse NVMe Paging on 3-Bit TurboQuant (Metal 4 UMA)
//    - horizonkv_tq_sparse_streamk:
//        Scans resident sink (4-8 tok) + resident recent window (1K-4K tok) +
//        retrieved 64-tok cold GLCKV2 TurboQuant pages in Stream-K tiles.
//        Emits partials 100% ABI-compatible with existing gemma4_lean_attn_merge
//        when LeanAttnParams.flags |= 64u (turboquant_3bit inverse Pi^T).
//        TG mem: 12,324 B <= 16,384 B (2x occupancy!).
//    - horizonkv_bbox_score_blocks:
//        GPU pre-RoPE bounding-box upper-bound scorer for 64-tok blocks and
//        1,024-tok superblocks on Apple UMA (supports direct + sound RoPE envelope).
//        TG mem: 6,144 B <= 8,192 B.
//    Leaves ALL existing Metal kernels 100% ABI-unchanged.
// ============================================================================
struct HorizonKvSparseParams {
    uint  n_heads;
    uint  n_kv_heads;
    uint  head_dim;         // 64, 128, 256, or 512
    uint  batch;            // active decode batch
    uint  sink_tokens;      // pinned attention sink prefix count (4..8)
    uint  recent_tokens;    // resident recent window token count (1024..4096)
    uint  recent_ring_cap;  // ring capacity for recent window (0 = linear)
    uint  recent_start_pos; // logical start position of recent window
    uint  n_cold_pages;     // retrieved 64-tok cold pages (K = 16..64)
    uint  cold_page_tokens; // tokens per cold page (64)
    uint  num_ctas;         // persistent Stream-K threadgroup count
    uint  kv_tile;          // Stream-K tile size (default 64)
    uint  max_splits;       // max partial slots per (tok, qh) task (matches gemma4_lean_attn_merge)
    uint  flags;            // bit0: has cold_page_lens, bit1: force_partial_output, bit6: turboquant_3bit (64u)
    float attn_scale;       // attention scale
    float softcap;          // >0 = logit softcap, 0 = disabled
};

struct HorizonBboxScoreParams {
    uint  n_heads;
    uint  n_kv_heads;
    uint  head_dim;         // 64, 128, 256, or 512
    uint  n_boxes;          // number of blocks or superblocks to score
    uint  box_span_tokens;  // 64 for blocks, 1024 for superblocks
    uint  rope_dim;         // rotary dimensions (0 = pre-RoPE direct)
    uint  flags;            // bit0: interleaved RoPE pairs (0=half-split), bit1: use box_start_pos buffer
    uint  _pad0;
    float rope_theta;       // e.g. 1000000.0f (0 = disable RoPE)
    float attn_scale;       // query scale
    uint  _pad1;
    uint  _pad2;
};

constant uint kHorizonSparseStreamKTgBytes = 512u * sizeof(float) + 512u * sizeof(float)
                                           + 4u * 512u * sizeof(float)
                                           + 4u * sizeof(float) + 4u * sizeof(float) + sizeof(uint);
constant uint kHorizonBboxScoreTgBytes     = 512u * sizeof(float)
                                           + 256u * sizeof(float) * 4u;

static_assert(sizeof(HorizonKvSparseParams) == 64u, "HorizonKvSparseParams must be 64 bytes");
static_assert(sizeof(HorizonBboxScoreParams) == 48u, "HorizonBboxScoreParams must be 48 bytes");
static_assert(kHorizonSparseStreamKTgBytes == 12324u && kHorizonSparseStreamKTgBytes <= 16384u,
              "horizonkv_tq_sparse_streamk 16 KiB TG cap");
static_assert(kHorizonBboxScoreTgBytes == 6144u && kHorizonBboxScoreTgBytes <= 8192u,
              "horizonkv_bbox_score_blocks 8 KiB TG cap");

template<uint BLOCKS32>
inline void horizon_tq_eval_token(
    const device uint* kp,
    const device uint* vp,
    const threadgroup float* sQrot,
    const threadgroup float* sQqjl,
    uint lane,
    float c2_lo,
    float c2_hi,
    float v0, float v1, float v2, float v3,
    float qjlScale,
    float softcap,
    thread float& mVal,
    thread float& lVal,
    thread float (&acc)[BLOCKS32])
{
    constexpr uint kMseWords = BLOCKS32 * 2u;
    const uint laneMseWord   = lane >> 4u;
    const uint laneMseShift  = (lane & 15u) << 1u;

    const half2 kn    = as_type<half2>(kp[0]);
    const float kNorm = float(kn.x);
    const float rNorm = float(kn.y);

    float dpMse = 0.0f;
    float dpQjl = 0.0f;
    #pragma unroll
    for (uint b = 0u; b < BLOCKS32; ++b) {
        uint d    = (b << 5u) + lane;
        uint wMse = kp[1u + (b << 1u) + laneMseWord];
        uint q2   = (wMse >> laneMseShift) & 3u;
        dpMse = fma(sQrot[d], tq_decode2_branchless(q2, c2_lo, c2_hi), dpMse);

        uint wQjl = kp[1u + kMseWords + b];
        float sgn = ((wQjl >> lane) & 1u) ? 1.0f : -1.0f;
        dpQjl = fma(sQqjl[d], sgn, dpQjl);
    }
    const float totMse = simd_sum(dpMse);
    const float totQjl = simd_sum(dpQjl);
    const float score  = lean_apply_softcap(kNorm * (totMse + qjlScale * rNorm * totQjl), softcap);

    // Simdgroup-uniform Sparse-V skip when attention weight contribution < 1e-5
    if (mVal > -1e29f && score < mVal - 11.5f) {
        return;
    }

    const float mNew  = max(mVal, score);
    const float alpha = exp(mVal - mNew);
    const float w     = exp(score - mNew);
    lVal = lVal * alpha + w;
    mVal = mNew;

    const float vNorm = float(as_type<half2>(vp[0]).x);
    const float wv    = w * vNorm;
    #pragma unroll
    for (uint b = 0u; b < BLOCKS32; ++b) {
        uint b0 = vp[1u + b * 3u + 0u];
        uint b1 = vp[1u + b * 3u + 1u];
        uint b2 = vp[1u + b * 3u + 2u];
        float vVal = tq_decode3_branchless(b0, b1, b2, lane, v0, v1, v2, v3);
        acc[b] = fma(vVal, wv, acc[b] * alpha);
    }
}

template<uint BLOCKS32>
inline void horizon_tq_scan_virtual(
    constant HorizonKvSparseParams& pc,
    const device uint* K_sink,
    const device uint* V_sink,
    const device uint* K_recent,
    const device uint* V_recent,
    const device uint* K_cold,
    const device uint* V_cold,
    const device uint* cold_page_lens,
    const threadgroup float* sQrot,
    const threadgroup float* sQqjl,
    uint vLo,
    uint vHi,
    uint rowWords,
    uint kvhOff,
    uint sg,
    uint lane,
    float c2_lo,
    float c2_hi,
    float v0, float v1, float v2, float v3,
    float qjlScale,
    thread float& mVal,
    thread float& lVal,
    thread float (&acc)[BLOCKS32])
{
    const uint sinkEnd   = pc.sink_tokens;
    const uint recentEnd = sinkEnd + pc.recent_tokens;
    const uint pageToks  = max(1u, pc.cold_page_tokens);
    const bool hasLens   = (pc.flags & 1u) != 0u;

    // Tier 0: Resident sink [0, sinkEnd)
    const uint sLo = min(vLo, sinkEnd);
    const uint sHi = min(vHi, sinkEnd);
    for (uint p = sLo + sg; p < sHi; p += 4u) {
        const ulong off = ulong(p) * ulong(rowWords) + ulong(kvhOff);
        horizon_tq_eval_token<BLOCKS32>(K_sink + off, V_sink + off, sQrot, sQqjl, lane,
                                        c2_lo, c2_hi, v0, v1, v2, v3, qjlScale, pc.softcap,
                                        mVal, lVal, acc);
    }

    // Tier 1: Resident recent sliding window [sinkEnd, recentEnd)
    const uint rLo = max(vLo, sinkEnd);
    const uint rHi = min(vHi, recentEnd);
    if (rLo < rHi) {
        const uint ringCap = pc.recent_ring_cap;
        for (uint vp = rLo + sg; vp < rHi; vp += 4u) {
            const uint rel  = vp - sinkEnd;
            const uint slot = (ringCap > 0u) ? ((pc.recent_start_pos + rel) % ringCap) : rel;
            const ulong off = ulong(slot) * ulong(rowWords) + ulong(kvhOff);
            horizon_tq_eval_token<BLOCKS32>(K_recent + off, V_recent + off, sQrot, sQqjl, lane,
                                            c2_lo, c2_hi, v0, v1, v2, v3, qjlScale, pc.softcap,
                                            mVal, lVal, acc);
        }
    }

    // Tier 2: Retrieved 64-tok cold GLCKV2 TurboQuant pages [recentEnd, totalToks)
    const uint cLo = max(vLo, recentEnd);
    const uint cHi = vHi;
    if (cLo < cHi) {
        for (uint vp = cLo + sg; vp < cHi; vp += 4u) {
            const uint cRel    = vp - recentEnd;
            const uint pageIdx = cRel / pageToks;
            const uint tokInPg = cRel - pageIdx * pageToks;
            if (hasLens && tokInPg >= cold_page_lens[pageIdx]) continue;
            const ulong off = (ulong(pageIdx) * ulong(pageToks) + ulong(tokInPg)) * ulong(rowWords) + ulong(kvhOff);
            horizon_tq_eval_token<BLOCKS32>(K_cold + off, V_cold + off, sQrot, sQqjl, lane,
                                            c2_lo, c2_hi, v0, v1, v2, v3, qjlScale, pc.softcap,
                                            mVal, lVal, acc);
        }
    }
}

// ============================================================================
// HorizonKV Sparse 3-Bit TurboQuant Stream-K Attention Kernel
//   Dispatch: threadgroups = (num_ctas, 1, 1), threadsPerThreadgroup = (128, 1, 1).
//   Compatible with gemma4_lean_attn_merge (with LeanAttnParams.flags |= 64u).
// ============================================================================
kernel void horizonkv_tq_sparse_streamk(
    constant HorizonKvSparseParams& pc [[buffer(0)]],
    const device float* Q              [[buffer(1)]],
    const device uint*  K_sink         [[buffer(2)]],
    const device uint*  V_sink         [[buffer(3)]],
    const device uint*  K_recent       [[buffer(4)]],
    const device uint*  V_recent       [[buffer(5)]],
    const device uint*  K_cold         [[buffer(6)]],
    const device uint*  V_cold         [[buffer(7)]],
    const device uint*  cold_page_lens [[buffer(8)]],
    device float*       Out            [[buffer(9)]],
    device float*       PartialM       [[buffer(10)]],
    device float*       PartialL       [[buffer(11)]],
    device float*       PartialO       [[buffer(12)]],
    device atomic_uint* TaskCounts     [[buffer(13)]],
    uint3 tgid                         [[threadgroup_position_in_grid]],
    uint  t                            [[thread_index_in_threadgroup]],
    uint  sg                           [[simdgroup_index_in_threadgroup]],
    uint  lane                         [[thread_index_in_simdgroup]])
{
    threadgroup float sQrot[512];     // 2,048 B
    threadgroup float sQqjl[512];     // 2,048 B
    threadgroup float sAcc[4 * 512];  // 8,192 B
    threadgroup float sM[4];          //    16 B
    threadgroup float sL[4];          //    16 B
    threadgroup uint  sSlot;          //     4 B

    const uint cid     = tgid.x;
    const uint numCtas = max(1u, pc.num_ctas);
    if (cid >= numCtas) return;

    const uint nTasks    = pc.batch * pc.n_heads;
    const uint hd        = pc.head_dim;
    const uint blocks32  = hd >> 5u;
    const uint slotWords = 1u + 3u * blocks32;
    const uint rowWords  = pc.n_kv_heads * slotWords;
    const uint tileSz    = max(64u, pc.kv_tile);
    const uint totalToks = pc.sink_tokens + pc.recent_tokens + pc.n_cold_pages * pc.cold_page_tokens;
    if (totalToks == 0u || nTasks == 0u) return;

    const uint tilesPerTask = max(1u, (totalToks + tileSz - 1u) / tileSz);
    const ulong totalTiles  = ulong(nTasks) * ulong(tilesPerTask);

    const uint tStart = uint((ulong(cid) * totalTiles) / ulong(numCtas));
    const uint tEnd   = uint((ulong(cid + 1u) * totalTiles) / ulong(numCtas));
    if (tStart >= tEnd) return;

    const uint  groupSize    = max(1u, pc.n_heads / pc.n_kv_heads);
    const float invSqrtD     = rsqrt(float(hd));
    const float qjlScale     = sqrt(1.5707963268f / float(hd));
    const bool  forcePartial = (pc.flags & 2u) != 0u;

    const float c2_lo = tq_beta2_centroid(hd, 2u, invSqrtD);
    const float c2_hi = tq_beta2_centroid(hd, 3u, invSqrtD);
    const float v0    = tq_beta3_centroid(hd, 4u, invSqrtD);
    const float v1    = tq_beta3_centroid(hd, 5u, invSqrtD);
    const float v2    = tq_beta3_centroid(hd, 6u, invSqrtD);
    const float v3    = tq_beta3_centroid(hd, 7u, invSqrtD);

    uint curTile = tStart;
    while (curTile < tEnd) {
        const uint taskId   = curTile / tilesPerTask;
        const uint localLo  = curTile - taskId * tilesPerTask;
        const uint taskEnd  = (taskId + 1u) * tilesPerTask;
        const uint runEnd   = min(tEnd, taskEnd);
        const uint localHi  = runEnd - taskId * tilesPerTask;
        const bool fullTask = (localLo == 0u && localHi == tilesPerTask) && !forcePartial;

        const uint tok    = taskId / pc.n_heads;
        const uint qh     = taskId - tok * pc.n_heads;
        const uint kvh    = qh / groupSize;
        const uint kvhOff = kvh * slotWords;

        const uint vLo = min(localLo * tileSz, totalToks);
        const uint vHi = (localHi == tilesPerTask) ? totalToks : min(localHi * tileSz, totalToks);

        // Pre-rotate Q ONCE into sQrot = Pi(q * attn_scale) and sQqjl = S(q_rot)
        const ulong qBase = ulong(tok * pc.n_heads + qh) * ulong(hd);
        for (uint d = t; d < hd; d += 128u) {
            sQrot[d] = (Q[qBase + d] * pc.attn_scale) * tq_rademacher(d, kSeedPi);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        tg_fwht_normalized(sQrot, hd, t);

        for (uint d = t; d < hd; d += 128u) {
            sQqjl[d] = sQrot[d] * tq_rademacher(d, kSeedQjl);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        tg_fwht_normalized(sQqjl, hd, t);

        float mVal = -1e30f;
        float lVal = 0.0f;

        if (blocks32 == 16u) {
            float acc16[16];
            #pragma unroll
            for (uint b = 0u; b < 16u; ++b) acc16[b] = 0.0f;
            horizon_tq_scan_virtual<16u>(pc, K_sink, V_sink, K_recent, V_recent, K_cold, V_cold, cold_page_lens,
                                         sQrot, sQqjl, vLo, vHi, rowWords, kvhOff, sg, lane,
                                         c2_lo, c2_hi, v0, v1, v2, v3, qjlScale, mVal, lVal, acc16);
            #pragma unroll
            for (uint b = 0u; b < 16u; ++b) sAcc[sg * 512u + (b << 5u) + lane] = acc16[b];
        } else if (blocks32 == 8u) {
            float acc8[8];
            #pragma unroll
            for (uint b = 0u; b < 8u; ++b) acc8[b] = 0.0f;
            horizon_tq_scan_virtual<8u>(pc, K_sink, V_sink, K_recent, V_recent, K_cold, V_cold, cold_page_lens,
                                        sQrot, sQqjl, vLo, vHi, rowWords, kvhOff, sg, lane,
                                        c2_lo, c2_hi, v0, v1, v2, v3, qjlScale, mVal, lVal, acc8);
            #pragma unroll
            for (uint b = 0u; b < 8u; ++b) sAcc[sg * 512u + (b << 5u) + lane] = acc8[b];
        } else if (blocks32 == 4u) {
            float acc4[4];
            #pragma unroll
            for (uint b = 0u; b < 4u; ++b) acc4[b] = 0.0f;
            horizon_tq_scan_virtual<4u>(pc, K_sink, V_sink, K_recent, V_recent, K_cold, V_cold, cold_page_lens,
                                        sQrot, sQqjl, vLo, vHi, rowWords, kvhOff, sg, lane,
                                        c2_lo, c2_hi, v0, v1, v2, v3, qjlScale, mVal, lVal, acc4);
            #pragma unroll
            for (uint b = 0u; b < 4u; ++b) sAcc[sg * 512u + (b << 5u) + lane] = acc4[b];
        } else {
            float acc2[2];
            acc2[0] = 0.0f; acc2[1] = 0.0f;
            horizon_tq_scan_virtual<2u>(pc, K_sink, V_sink, K_recent, V_recent, K_cold, V_cold, cold_page_lens,
                                        sQrot, sQqjl, vLo, vHi, rowWords, kvhOff, sg, lane,
                                        c2_lo, c2_hi, v0, v1, v2, v3, qjlScale, mVal, lVal, acc2);
            sAcc[sg * 512u + lane]       = acc2[0];
            sAcc[sg * 512u + 32u + lane] = acc2[1];
        }

        if (lane == 0u) {
            sM[sg] = mVal;
            sL[sg] = lVal;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float gMax = -1e30f;
        for (uint k = 0u; k < 4u; ++k) {
            if (sL[k] > 0.0f) gMax = max(gMax, sM[k]);
        }
        float w0 = (sL[0] > 0.0f) ? exp(sM[0] - gMax) : 0.0f;
        float w1 = (sL[1] > 0.0f) ? exp(sM[1] - gMax) : 0.0f;
        float w2 = (sL[2] > 0.0f) ? exp(sM[2] - gMax) : 0.0f;
        float w3 = (sL[3] > 0.0f) ? exp(sM[3] - gMax) : 0.0f;
        float gL = sL[0] * w0 + sL[1] * w1 + sL[2] * w2 + sL[3] * w3;

        if (fullTask) {
            const float invL = (gL > 0.0f) ? (1.0f / gL) : 0.0f;
            for (uint d = t; d < hd; d += 128u) {
                float merged = sAcc[0u * 512u + d] * w0 + sAcc[1u * 512u + d] * w1
                             + sAcc[2u * 512u + d] * w2 + sAcc[3u * 512u + d] * w3;
                sQrot[d] = merged * invL;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            tg_fwht_normalized(sQrot, hd, t);
            device float* OutF = Out + qBase;
            for (uint d = t; d < hd; d += 128u) {
                OutF[d] = sQrot[d] * tq_rademacher(d, kSeedPi);
            }
        } else {
            // Emit Stream-K partial directly consumable by gemma4_lean_attn_merge (flags |= 64u)
            if (t == 0u) {
                sSlot = atomic_fetch_add_explicit(&TaskCounts[taskId], 1u, memory_order_relaxed);
                if (sSlot < pc.max_splits) {
                    uint pIdx = taskId * pc.max_splits + sSlot;
                    PartialM[pIdx] = gMax;
                    PartialL[pIdx] = gL;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sSlot < pc.max_splits) {
                device float* dstP = PartialO + ulong(taskId * pc.max_splits + sSlot) * ulong(hd);
                for (uint d = t; d < hd; d += 128u) {
                    dstP[d] = sAcc[0u * 512u + d] * w0 + sAcc[1u * 512u + d] * w1
                            + sAcc[2u * 512u + d] * w2 + sAcc[3u * 512u + d] * w3;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        curTile = runEnd;
    }
}

// ============================================================================
// HorizonKV GPU Pre-RoPE Bounding-Box Upper-Bound Scorer (Apple UMA)
//   Scores 64-tok blocks or 1,024-tok superblocks using exact bounded-RoPE
//   upper-bound scoring (or direct pre-RoPE when rope_dim == 0 || rope_theta <= 0).
//   Layout of K_min / K_max: [n_kv_heads, n_boxes, head_dim] FP16.
//   Dispatch: threadgroups = (n_heads, (n_boxes + 3) / 4, 1), threads = (128, 1, 1).
//   TG mem: 6,144 B <= 8,192 B.
// ============================================================================
kernel void horizonkv_bbox_score_blocks(
    constant HorizonBboxScoreParams& pc [[buffer(0)]],
    const device float* Q               [[buffer(1)]], // [n_heads, head_dim]
    const device half*  K_min           [[buffer(2)]], // [n_kv_heads, n_boxes, head_dim]
    const device half*  K_max           [[buffer(3)]], // [n_kv_heads, n_boxes, head_dim]
    const device uint*  box_start_pos   [[buffer(4)]], // optional [n_boxes] when flags & 2u
    device float*       OutScores       [[buffer(5)]], // [n_heads, n_boxes]
    uint3 tgid                          [[threadgroup_position_in_grid]],
    uint  t                             [[thread_index_in_threadgroup]],
    uint  sg                            [[simdgroup_index_in_threadgroup]],
    uint  lane                          [[thread_index_in_simdgroup]])
{
    threadgroup float sQ[512];        // 2,048 B
    threadgroup float sInvFreq[256];  // 1,024 B
    threadgroup float sCosDelta[256]; // 1,024 B
    threadgroup float sSinDelta[256]; // 1,024 B
    threadgroup float sQNorm[256];    // 1,024 B

    const uint qh = tgid.x;
    if (qh >= pc.n_heads) return;

    const uint hd          = pc.head_dim;
    const uint groupSize   = max(1u, pc.n_heads / pc.n_kv_heads);
    const uint kvh         = qh / groupSize;
    const bool interleaved = (pc.flags & 1u) != 0u;
    const bool hasStartPos = (pc.flags & 2u) != 0u;
    const uint rdim        = (pc.rope_theta > 0.0f) ? (min(pc.rope_dim, hd) & ~1u) : 0u;
    const uint rp          = rdim >> 1u;
    const float halfSpan   = 0.5f * float(max(1u, pc.box_span_tokens) - 1u);

    const ulong qBase = ulong(qh) * ulong(hd);
    for (uint d = t; d < hd; d += 128u) {
        sQ[d] = Q[qBase + d] * pc.attn_scale;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint p = t; p < rp; p += 128u) {
        const float invF  = pow(pc.rope_theta, -float(2u * p) / float(rdim));
        const float delta = halfSpan * invF;
        sInvFreq[p]  = invF;
        sCosDelta[p] = (delta >= 3.141592f) ? -2.0f : cos(delta); // sentinel < -1.5 marks full circle
        sSinDelta[p] = (delta >= 3.141592f) ?  0.0f : sin(delta);
        const uint i0 = interleaved ? (2u * p) : p;
        const uint i1 = interleaved ? (2u * p + 1u) : (p + rp);
        sQNorm[p] = sqrt(sQ[i0] * sQ[i0] + sQ[i1] * sQ[i1]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint boxIdx = tgid.y * 4u + sg;
    if (boxIdx >= pc.n_boxes) return;

    const ulong boxOff = (ulong(kvh) * ulong(pc.n_boxes) + ulong(boxIdx)) * ulong(hd);
    const device half* bMin = K_min + boxOff;
    const device half* bMax = K_max + boxOff;

    float partial = 0.0f;
    if (rp == 0u) {
        for (uint d = lane; d < hd; d += 32u) {
            const float qv = sQ[d];
            partial += max(qv * float(bMin[d]), qv * float(bMax[d]));
        }
    } else {
        const float startPos = hasStartPos ? float(box_start_pos[boxIdx])
                                           : float(boxIdx * max(1u, pc.box_span_tokens));
        const float midPos   = startPos + halfSpan;

        for (uint p = lane; p < rp; p += 32u) {
            const uint i0 = interleaved ? (2u * p) : p;
            const uint i1 = interleaved ? (2u * p + 1u) : (p + rp);
            const float a0 = float(bMin[i0]);
            const float a1 = float(bMax[i0]);
            const float b0 = float(bMin[i1]);
            const float b1 = float(bMax[i1]);
            const float r  = sQNorm[p];
            const float cd = sCosDelta[p];

            if (cd < -1.5f) {
                const float ax = max(fabs(a0), fabs(a1));
                const float ay = max(fabs(b0), fabs(b1));
                partial += r * sqrt(ax * ax + ay * ay);
            } else {
                const float sd  = sSinDelta[p];
                const float ang = -midPos * sInvFreq[p];
                const float cm  = cos(ang);
                const float sm  = sin(ang);
                const float q0  = sQ[i0];
                const float q1  = sQ[i1];
                const float u   = q0 * cm - q1 * sm;
                const float v   = q0 * sm + q1 * cm;

                const float uP = u * cd - v * sd;
                const float uM = u * cd + v * sd;
                const float vP = u * sd + v * cd;
                const float vM = v * cd - u * sd;
                const float rc = r * cd;

                const float uMax = (u >= rc)  ?  r : max(uP, uM);
                const float uMin = (-u >= rc) ? -r : min(uP, uM);
                const float vMax = (v >= rc)  ?  r : max(vP, vM);
                const float vMin = (-v >= rc) ? -r : min(vP, vM);

                partial += max(max(uMin * a0, uMin * a1), max(uMax * a0, uMax * a1));
                partial += max(max(vMin * b0, vMin * b1), max(vMax * b0, vMax * b1));
            }
        }
        // Non-rotary tail dimensions (if rope_dim < head_dim)
        for (uint d = rdim + lane; d < hd; d += 32u) {
            const float qv = sQ[d];
            partial += max(qv * float(bMin[d]), qv * float(bMax[d]));
        }
    }

    const float totalScore = simd_sum(partial);
    if (lane == 0u) {
        OutScores[ulong(qh) * ulong(pc.n_boxes) + ulong(boxIdx)] = totalScore;
    }
}
