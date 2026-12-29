// Apple Silicon Metal 4 Kernels: Unified Generic Dense GQA Operations
// Covers all 6 dense families: llama, qwen2, qwen3, olmo2, mistral3, muse-glimmer.
//
// Kernels:
//   - dense_gqa_rmsnorm       : RMSNorm with optional weight + (1 + w) Gemma-style flag
//   - dense_gqa_qk_norm_rope  : Per-head optional RMSNorm + NeoX (split-half) OR GPT-J (interleaved) RoPE + optional rope_freqs
//   - dense_gqa_act_glu       : SwiGLU (mode 0), GeGLU-tanh (mode 1), ReLU^2-GLU (mode 2)
//   - dense_gqa_elem          : add (0), scale (1), softcap (2), scaled_acc (3), zero (4)
//   - dense_gqa_kv_scatter    : Linear or SWA ring-buffer K/V write (FP32 or FP16 storage!)
//   - dense_gqa_argmax        : Single-TG Wave32 exact lower-index tie-break argmax
//   - dense_gqa_embed_lookup  : Batched/single-token embedding gather (F32, F16, BF16, Q4_0, Q4_K, Q6_K, Q8_0)
//
// Threadgroup memory audit: max 64 B (<= 32,768 B Apple Silicon cap).

#include <metal_stdlib>
#include <metal_simdgroup>
using namespace metal;

struct DenseGqaOpsParams {
    uint  p0;
    uint  p1;
    uint  p2;
    uint  p3;
    uint  flags;
    uint  sub_op;
    float f0;
    float f1;
};

constant uint kDenseOpsTgBytes = 8u * sizeof(float) + 8u * sizeof(uint);
static_assert(kDenseOpsTgBytes == 64u && kDenseOpsTgBytes <= 32768u, "dense_gqa_ops TG cap");

inline float d_wg_sum(float v, uint t, uint sg, uint lane, threadgroup float sRed[8]) {
    float s = simd_sum(v);
    if (lane == 0u) sRed[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = (t < 8u) ? sRed[t] : 0.0f;
    tot = simd_sum(tot);
    if (t == 0u) sRed[0] = tot;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return sRed[0];
}

// RMSNorm: p0 = dim, p1 = batch, f0 = eps, f1 = post_mul (1.0f), flags bit0: has_w, bit1: add_one_w (1+w)
// Dispatch: threadgroups = (batch, 1, 1), threadsPerThreadgroup = (256, 1, 1).
kernel void dense_gqa_rmsnorm(
    constant DenseGqaOpsParams& pc [[buffer(0)]],
    const device float* X          [[buffer(1)]],
    const device float* W          [[buffer(2)]],
    device float*       Y          [[buffer(3)]],
    uint3 tgid                     [[threadgroup_position_in_grid]],
    uint  t                        [[thread_index_in_threadgroup]],
    uint  sg                       [[simdgroup_index_in_threadgroup]],
    uint  lane                     [[thread_index_in_simdgroup]])
{
    threadgroup float sRed[8];
    uint b = tgid.x;
    if (b >= pc.p1) return;
    uint dim  = pc.p0;
    ulong base = ulong(b) * ulong(dim);
    bool has_w   = (pc.flags & 1u) != 0u;
    bool add_one = (pc.flags & 2u) != 0u;

    float ss = 0.0f;
    for (uint i = t; i < dim; i += 256u) {
        float v = X[base + i];
        ss += v * v;
    }
    float invRms = rsqrt(d_wg_sum(ss, t, sg, lane, sRed) / float(dim) + pc.f0);
    float mul = pc.f1;
    for (uint i = t; i < dim; i += 256u) {
        float y = X[base + i] * invRms * mul;
        if (has_w) y *= (add_one ? (1.0f + W[i]) : W[i]);
        Y[base + i] = y;
    }
}

// Per-head / full-row RMSNorm + RoPE:
//   p0 = head_dim, p1 = n_heads, p2 = rope_dim (0 => head_dim), p3 = base_pos
//   sub_op bit0: do_norm, bit1: do_rope, bit2: interleaved GPT-J pairs (else NeoX split-half)
//   flags  bit0: has_norm_w, bit1: has_rope_freqs, bit2: add_one_w, bit3: has_node_pos, bit4: row_wide_norm (OLMo2 QK-norm over all heads!)
//   f0 = eps, f1 = freq_base
// Dispatch: threadgroups = (batch * n_heads, 1, 1) [or (batch, 1, 1) if row_wide_norm], threadsPerThreadgroup = (256, 1, 1).
kernel void dense_gqa_qk_norm_rope(
    constant DenseGqaOpsParams& pc [[buffer(0)]],
    device float*       X          [[buffer(1)]],
    const device float* norm_w     [[buffer(2)]],
    const device float* rope_freqs [[buffer(3)]],
    const device uint*  node_pos   [[buffer(4)]],
    uint3 tgid                     [[threadgroup_position_in_grid]],
    uint  t                        [[thread_index_in_threadgroup]],
    uint  sg                       [[simdgroup_index_in_threadgroup]],
    uint  lane                     [[thread_index_in_simdgroup]])
{
    threadgroup float sRed[8];
    uint headDim = pc.p0;
    uint nHeads  = pc.p1;
    bool doNorm  = (pc.sub_op & 1u) != 0u;
    bool doRope  = (pc.sub_op & 2u) != 0u;
    bool neox    = (pc.sub_op & 4u) == 0u;
    bool hasW    = (pc.flags & 1u) != 0u;
    bool hasRf   = (pc.flags & 2u) != 0u;
    bool addOne  = (pc.flags & 4u) != 0u;
    bool hasPos  = (pc.flags & 8u) != 0u;
    bool rowWide = (pc.flags & 16u) != 0u;

    if (rowWide) {
        // OLMo-2 / OLMo-3 full-projection QK-norm (norm across n_heads * head_dim) + per-head RoPE
        uint tok = tgid.x;
        uint totalDim = nHeads * headDim;
        ulong rowBase = ulong(tok) * ulong(totalDim);
        if (doNorm) {
            float ss = 0.0f;
            for (uint i = t; i < totalDim; i += 256u) {
                float v = X[rowBase + i];
                ss += v * v;
            }
            float invRms = rsqrt(d_wg_sum(ss, t, sg, lane, sRed) / float(totalDim) + pc.f0);
            for (uint i = t; i < totalDim; i += 256u) {
                float y = X[rowBase + i] * invRms;
                if (hasW) y *= (addOne ? (1.0f + norm_w[i]) : norm_w[i]);
                X[rowBase + i] = y;
            }
            threadgroup_barrier(mem_flags::mem_device);
        }
        if (doRope) {
            uint ropeDim = (pc.p2 > 0u && pc.p2 <= headDim) ? pc.p2 : headDim;
            uint halfDim = ropeDim >> 1u;
            uint pos = hasPos ? node_pos[tok] : (pc.p3 + tok);
            float freqBase = pc.f1;
            for (uint h = 0u; h < nHeads; ++h) {
                ulong base = rowBase + ulong(h) * ulong(headDim);
                for (uint i = t; i < halfDim; i += 256u) {
                    float freq = 1.0f / pow(freqBase, float(2u * i) / float(ropeDim));
                    if (hasRf) { float rf = rope_freqs[i]; if (rf != 0.0f) freq /= rf; }
                    float theta = float(pos) * freq;
                    float c = cos(theta), s = sin(theta);
                    uint i0 = neox ? i : (2u * i);
                    uint i1 = neox ? (i + halfDim) : (2u * i + 1u);
                    float v0 = X[base + i0], v1 = X[base + i1];
                    X[base + i0] = v0 * c - v1 * s;
                    X[base + i1] = v0 * s + v1 * c;
                }
            }
        }
        return;
    }

    uint wg   = tgid.x;
    uint tok  = wg / nHeads;
    uint h    = wg - tok * nHeads;
    ulong base = ulong(tok * nHeads + h) * ulong(headDim);

    if (doNorm) {
        float ss = 0.0f;
        for (uint i = t; i < headDim; i += 256u) {
            float v = X[base + i];
            ss += v * v;
        }
        float invRms = rsqrt(d_wg_sum(ss, t, sg, lane, sRed) / float(headDim) + pc.f0);
        for (uint i = t; i < headDim; i += 256u) {
            float y = X[base + i] * invRms;
            if (hasW) y *= (addOne ? (1.0f + norm_w[i]) : norm_w[i]);
            X[base + i] = y;
        }
        threadgroup_barrier(mem_flags::mem_device);
    }

    if (doRope) {
        uint ropeDim = (pc.p2 > 0u && pc.p2 <= headDim) ? pc.p2 : headDim;
        uint halfDim = ropeDim >> 1u;
        uint pos = hasPos ? node_pos[tok] : (pc.p3 + tok);
        float freqBase = pc.f1;
        for (uint i = t; i < halfDim; i += 256u) {
            float freq = 1.0f / pow(freqBase, float(2u * i) / float(ropeDim));
            if (hasRf) { float rf = rope_freqs[i]; if (rf != 0.0f) freq /= rf; }
            float theta = float(pos) * freq;
            float c = cos(theta), s = sin(theta);
            uint i0 = neox ? i : (2u * i);
            uint i1 = neox ? (i + halfDim) : (2u * i + 1u);
            float v0 = X[base + i0], v1 = X[base + i1];
            X[base + i0] = v0 * c - v1 * s;
            X[base + i1] = v0 * s + v1 * c;
        }
    }
}

// GLU Activation: p0 = dim * batch, sub_op: 0=SwiGLU, 1=GeGLU-tanh, 2=ReLU^2-GLU
// Dispatch: threads = (dim * batch, 1, 1), threadsPerThreadgroup = (256, 1, 1).
kernel void dense_gqa_act_glu(
    constant DenseGqaOpsParams& pc [[buffer(0)]],
    const device float* gate       [[buffer(1)]],
    const device float* up         [[buffer(2)]],
    device float*       dst        [[buffer(3)]],
    uint gid                       [[thread_position_in_grid]])
{
    if (gid >= pc.p0) return;
    float g = gate[gid];
    float u = up[gid];
    float a = 0.0f;
    if (pc.sub_op == 0u) {
        a = g / (1.0f + exp(-g));
    } else if (pc.sub_op == 1u) {
        float z = -1.5957691216f * g * (1.0f + 0.044715f * g * g);
        a = (z > 15.0f) ? 0.0f : ((z < -15.0f) ? g : (g / (1.0f + exp(z))));
    } else {
        float r = max(0.0f, g);
        a = r * r;
    }
    dst[gid] = a * u;
}

// Elementwise: p0 = n, sub_op: 0=add(a+b), 1=scale(a*f0), 2=softcap(f0*tanh(a/f0)), 3=scaled_acc(c+=a*f0), 4=zero
kernel void dense_gqa_elem(
    constant DenseGqaOpsParams& pc [[buffer(0)]],
    const device float* A          [[buffer(1)]],
    const device float* B          [[buffer(2)]],
    device float*       C          [[buffer(3)]],
    uint gid                       [[thread_position_in_grid]])
{
    if (gid >= pc.p0) return;
    if (pc.sub_op == 0u)      C[gid] = A[gid] + B[gid];
    else if (pc.sub_op == 1u) C[gid] = A[gid] * pc.f0;
    else if (pc.sub_op == 2u) {
        float cap = pc.f0;
        if (cap > 0.0f) {
            float r = A[gid] / cap;
            C[gid] = (r > 15.0f) ? cap : ((r < -15.0f) ? -cap : (cap * tanh(r)));
        } else {
            C[gid] = A[gid];
        }
    } else if (pc.sub_op == 3u) C[gid] += A[gid] * pc.f0;
    else                        C[gid]  = 0.0f;
}

// Linear / SWA Ring-Buffer KV Scatter:
//   p0 = kv_dim, p1 = batch, p2 = sliding_window (0=linear), p3 = base_pos
//   flags bit0: kv_fp16 storage, bit1: has_node_pos
kernel void dense_gqa_kv_scatter(
    constant DenseGqaOpsParams& pc [[buffer(0)]],
    const device float* K_in       [[buffer(1)]],
    const device float* V_in       [[buffer(2)]],
    device uchar*       K_cache    [[buffer(3)]],
    device uchar*       V_cache    [[buffer(4)]],
    const device uint*  node_pos   [[buffer(5)]],
    uint gid                       [[thread_position_in_grid]])
{
    uint kvDim = pc.p0;
    uint total = pc.p1 * kvDim;
    if (gid >= total) return;
    uint tok = gid / kvDim;
    uint d   = gid - tok * kvDim;
    bool kvFp16 = (pc.flags & 1u) != 0u;
    bool hasPos = (pc.flags & 2u) != 0u;
    uint pos    = hasPos ? node_pos[tok] : (pc.p3 + tok);
    uint slot   = (pc.p2 > 0u) ? (pos % pc.p2) : pos;
    ulong dst   = ulong(slot) * ulong(kvDim) + ulong(d);
    if (kvFp16) {
        ((device half*)K_cache)[dst] = half(K_in[gid]);
        ((device half*)V_cache)[dst] = half(V_in[gid]);
    } else {
        ((device float*)K_cache)[dst] = K_in[gid];
        ((device float*)V_cache)[dst] = V_in[gid];
    }
}

// Single-TG Wave32 Argmax: p0 = vocab_size, p1 = batch (1 row per TG!)
// Dispatch: threadgroups = (batch, 1, 1), threadsPerThreadgroup = (256, 1, 1).
kernel void dense_gqa_argmax(
    constant DenseGqaOpsParams& pc [[buffer(0)]],
    const device float* logits     [[buffer(1)]],
    device uint*        out_ids    [[buffer(2)]],
    uint3 tgid                     [[threadgroup_position_in_grid]],
    uint  t                        [[thread_index_in_threadgroup]],
    uint  sg                       [[simdgroup_index_in_threadgroup]],
    uint  lane                     [[thread_index_in_simdgroup]])
{
    threadgroup float sVal[8];
    threadgroup uint  sIdx[8];
    uint b = tgid.x;
    if (b >= pc.p1) return;
    uint n = pc.p0;
    const device float* row = logits + ulong(b) * ulong(n);
    float bestV = -INFINITY;
    uint  bestI = 0u;
    for (uint i = t; i < n; i += 256u) {
        float v = row[i];
        if (v > bestV || (v == bestV && i < bestI)) { bestV = v; bestI = i; }
    }
    #pragma unroll
    for (ushort d = 16u; d > 0u; d >>= 1u) {
        float ov = simd_shuffle_down(bestV, d);
        uint  oi = simd_shuffle_down(bestI, d);
        if (ov > bestV || (ov == bestV && oi < bestI)) { bestV = ov; bestI = oi; }
    }
    if (lane == 0u) { sVal[sg] = bestV; sIdx[sg] = bestI; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float v = (lane < 8u) ? sVal[lane] : -INFINITY;
        uint  i = (lane < 8u) ? sIdx[lane] : 0xFFFFFFFFu;
        #pragma unroll
        for (ushort d = 4u; d > 0u; d >>= 1u) {
            float ov = simd_shuffle_down(v, d);
            uint  oi = simd_shuffle_down(i, d);
            if (ov > v || (ov == v && oi < i)) { v = ov; i = oi; }
        }
        if (lane == 0u) out_ids[b] = i;
    }
}

inline uint de_sbk(uint j, uint s0, uint s1, uint s2) {
    uint word = (j < 4u) ? s0 : ((j < 8u) ? s1 : s2);
    return (word >> ((j & 3u) * 8u)) & 0xFFu;
}

// Batched/single-token embedding lookup directly on zero-copy UMA weights:
//   p0 = d_model, p1 = batch, p2 = type_code (0=F32, 1=F16, 2=BF16, 3=Q4_0, 4=Q8_0, 5=Q4_K, 6=Q6_K)
//   f0 = emb_scale (1.0f usually)
// Dispatch: threadgroups = (batch, 1, 1), threadsPerThreadgroup = (256, 1, 1).
kernel void dense_gqa_embed_lookup(
    constant DenseGqaOpsParams& pc [[buffer(0)]],
    const device uchar* embd       [[buffer(1)]],
    const device int*   tok_ids    [[buffer(2)]],
    device float*       out        [[buffer(3)]],
    uint3 tgid                     [[threadgroup_position_in_grid]],
    uint  t                        [[thread_index_in_threadgroup]])
{
    uint b = tgid.x;
    if (b >= pc.p1) return;
    int tid = tok_ids[b];
    if (tid < 0) return;
    uint E = pc.p0;
    ulong row = ulong(uint(tid));
    device float* dst = out + ulong(b) * ulong(E);
    float sc = pc.f0;

    if (pc.p2 == 0u) {
        const device float* src = (const device float*)embd + row * ulong(E);
        for (uint i = t; i < E; i += 256u) dst[i] = src[i] * sc;
    } else if (pc.p2 == 1u) {
        const device half* src = (const device half*)embd + row * ulong(E);
        for (uint i = t; i < E; i += 256u) dst[i] = float(src[i]) * sc;
    } else if (pc.p2 == 2u) {
        const device ushort* src = (const device ushort*)embd + row * ulong(E);
        for (uint i = t; i < E; i += 256u) dst[i] = as_type<float>(uint(src[i]) << 16u) * sc;
    } else if (pc.p2 == 3u) {
        const ulong rb = ulong(E >> 5u) * 18UL;
        const device uchar* src = embd + row * rb;
        for (uint i = t; i < E; i += 256u) {
            uint blk = i >> 5u, r = i & 31u;
            const device uchar* bp = src + ulong(blk) * 18UL;
            float d = float(as_type<half>(ushort(ushort(bp[0]) | (ushort(bp[1]) << 8u))));
            uchar by = bp[2u + (r & 15u)];
            int nib = (r < 16u) ? int(by & 0xFu) : int(by >> 4u);
            dst[i] = (d * float(nib - 8)) * sc;
        }
    } else if (pc.p2 == 4u) {
        const ulong rb = ulong(E >> 5u) * 34UL;
        const device uchar* src = embd + row * rb;
        for (uint i = t; i < E; i += 256u) {
            uint blk = i >> 5u, r = i & 31u;
            const device uchar* bp = src + ulong(blk) * 34UL;
            float d = float(as_type<half>(ushort(ushort(bp[0]) | (ushort(bp[1]) << 8u))));
            dst[i] = (d * float(char(bp[2u + r]))) * sc;
        }
    } else if (pc.p2 == 5u) {
        // Q4_K (144 B / 256 elems)
        const ulong rb = ulong(E >> 8u) * 144UL;
        const device uchar* src = embd + row * rb;
        for (uint i = t; i < E; i += 256u) {
            uint blk = i >> 8u, r = i & 255u;
            const device uint* wp = (const device uint*)(src + ulong(blk) * 144UL);
            uint dm = wp[0];
            float d = float(as_type<half>(ushort(dm & 0xFFFFu)));
            float dmin = float(as_type<half>(ushort(dm >> 16u)));
            uint s0 = wp[1], s1 = wp[2], s2 = wp[3];
            uint j = r >> 5u; // 0..7
            float ksc, kmn;
            if (j < 4u) { ksc = float(de_sbk(j, s0, s1, s2) & 63u); kmn = float(de_sbk(j + 4u, s0, s1, s2) & 63u); }
            else {
                ksc = float((de_sbk(j + 4u, s0, s1, s2) & 0xFu) | ((de_sbk(j - 4u, s0, s1, s2) >> 6u) << 4u));
                kmn = float((de_sbk(j + 4u, s0, s1, s2) >> 4u)  | ((de_sbk(j,      s0, s1, s2) >> 6u) << 4u));
            }
            uint grp = r >> 6u;
            uint hi  = (r >> 5u) & 1u;
            uint idx = r & 31u;
            uchar by = ((const device uchar*)(wp + 4u))[grp * 32u + idx];
            uint q   = hi ? uint(by >> 4u) : uint(by & 0xFu);
            dst[i] = (d * ksc * float(q) - dmin * kmn) * sc;
        }
    } else if (pc.p2 == 6u) {
        // Q6_K (210 B / 256 elems)
        const ulong rb = ulong(E >> 8u) * 210UL;
        const device uchar* src = embd + row * rb;
        for (uint i = t; i < E; i += 256u) {
            uint blk = i >> 8u, r = i & 255u;
            const device uchar* bp = src + ulong(blk) * 210UL;
            uint n = r >> 7u;        // 0..1
            uint rm = r & 127u;      // 0..127
            uint q_half = rm >> 6u;  // 0 (ql lo), 1 (ql hi)
            uint q_seg  = (rm >> 5u) & 1u; // 0 (+0..31), 1 (+32..63)
            uint l = rm & 31u;
            uchar ql = bp[n * 64u + q_seg * 32u + l];
            uchar qh = bp[128u + n * 32u + l];
            uint q4 = q_half ? uint(ql >> 4u) : uint(ql & 0xFu);
            uint q2 = uint((qh >> ((q_half * 2u + q_seg) * 2u)) & 3u);
            int  qv = int(q4 | (q2 << 4u)) - 32;
            uint sidx = n * 8u + (rm >> 4u);
            float d = float(as_type<half>(ushort(ushort(bp[208u]) | (ushort(bp[209u]) << 8u))));
            dst[i] = (d * float(char(bp[192u + sidx])) * float(qv)) * sc;
        }
    }
}

// Muse Glimmer 1.5 attention output gate: dst[i] = attn_out[i] * sigmoid(gate[i])
// p0 = total_elems
kernel void dense_gqa_sigmoid_mul(
    constant DenseGqaOpsParams& pc [[buffer(0)]],
    device float*       attn_out   [[buffer(1)]],
    const device float* gate       [[buffer(2)]],
    uint gid                       [[thread_position_in_grid]])
{
    if (gid >= pc.p0) return;
    float g = gate[gid];
    float s = 1.0f / (1.0f + exp(-g));
    attn_out[gid] *= s;
}

// Batched row bias add (Qwen2 Q/K/V biases): X[b, d] += bias[d]
// p0 = dim, p1 = batch
kernel void dense_gqa_bias_add(
    constant DenseGqaOpsParams& pc [[buffer(0)]],
    device float*       X          [[buffer(1)]],
    const device float* bias       [[buffer(2)]],
    uint gid                       [[thread_position_in_grid]])
{
    uint total = pc.p0 * pc.p1;
    if (gid >= total) return;
    X[gid] += bias[gid % pc.p0];
}

// Exact llama.cpp YaRN RoPE + optional Mistral3 attention temperature scaling (Q *= temp_scale(pos))
// Supports BOTH NORM (consecutive pairs, mistral3/muse-glimmer/llama) and NEOX (split-half, olmo2/qwen2/qwen3).
// Dispatch: threadgroups = (batch * n_heads, 1, 1), threadsPerThreadgroup = (256, 1, 1).
struct DenseGqaYarnParams {
    uint  head_dim;
    uint  n_heads;
    uint  rope_dim;        // 0 => head_dim
    uint  base_pos;
    uint  flags;           // bit0: neox (split-half), bit1: has_node_pos, bit2: apply_attn_temp (Q only!)
    uint  orig_ctx;        // e.g. 8192
    float freq_base;
    float freq_scale;      // 1.0 / factor
    float ext_factor;      // 0.0 => standard RoPE, 1.0 => YaRN
    float mscale;          // precomputed final YaRN cos/sin magnitude (incl. attn_factor)
    float corr_low;        // precomputed corr_dim low
    float corr_high;       // precomputed corr_dim high
    float attn_temp_scale; // Mistral3: 0.1f (0.0f disables)
    float _pad;
};

kernel void dense_gqa_rope_yarn(
    constant DenseGqaYarnParams& pc [[buffer(0)]],
    device float*       X           [[buffer(1)]],
    const device uint*  node_pos    [[buffer(2)]],
    uint3 tgid                      [[threadgroup_position_in_grid]],
    uint  t                         [[thread_index_in_threadgroup]])
{
    uint wg      = tgid.x;
    uint tok     = wg / pc.n_heads;
    uint h       = wg - tok * pc.n_heads;
    uint hd      = pc.head_dim;
    uint ropeDim = (pc.rope_dim > 0u && pc.rope_dim <= hd) ? pc.rope_dim : hd;
    uint halfDim = ropeDim >> 1u;
    bool neox    = (pc.flags & 1u) != 0u;
    bool hasPos  = (pc.flags & 2u) != 0u;
    bool doTemp  = (pc.flags & 4u) != 0u && (pc.attn_temp_scale > 0.0f) && (pc.orig_ctx > 0u);
    uint pos     = hasPos ? node_pos[tok] : (pc.base_pos + tok);

    float q_temp = 1.0f;
    if (doTemp) {
        q_temp = log(floor(float(pos) / float(pc.orig_ctx)) + 1.0f) * pc.attn_temp_scale + 1.0f;
    }

    ulong base = ulong(tok * pc.n_heads + h) * ulong(hd);
    float inv_span = 1.0f / max(0.001f, pc.corr_high - pc.corr_low);

    for (uint i = t; i < halfDim; i += 256u) {
        float theta_extrap = float(pos) * pow(pc.freq_base, -float(2u * i) / float(ropeDim));
        float theta_interp = pc.freq_scale * theta_extrap;
        float theta = theta_interp;
        if (pc.ext_factor != 0.0f) {
            float y = (float(i) - pc.corr_low) * inv_span;
            float ramp_mix = (1.0f - clamp(y, 0.0f, 1.0f)) * pc.ext_factor;
            theta = theta_extrap * ramp_mix + theta_interp * (1.0f - ramp_mix);
        }
        float c = cos(theta) * pc.mscale;
        float s = sin(theta) * pc.mscale;
        uint i0 = neox ? i : (2u * i);
        uint i1 = neox ? (i + halfDim) : (2u * i + 1u);
        float v0 = X[base + i0], v1 = X[base + i1];
        X[base + i0] = (v0 * c - v1 * s) * q_temp;
        X[base + i1] = (v0 * s + v1 * c) * q_temp;
    }
    if (doTemp && ropeDim < hd) {
        for (uint i = ropeDim + t; i < hd; i += 256u) {
            X[base + i] *= q_temp;
        }
    }
}

// Precomputed table RoPE (exact parity with DenseGqaConfig::rebuild_rope_tables!)
//   theta = float(pos) * inv_freq[i]
//   c = cos(theta) * mscale, s = sin(theta) * mscale
//   Optional Mistral3 attention temperature scaling on Q: q_temp = log(floor(pos/floor_scale)+1)*temp_scale + 1
//   p0 = head_dim, p1 = n_heads, p2 = rope_dim, p3 = base_pos
//   sub_op = floor_scale (orig_ctx for attn_temp), flags: bit0=neox, bit1=has_node_pos, bit2=apply_attn_temp, bit3=do_rope
//   f0 = mscale, f1 = attn_temp_scale
// Dispatch: threadgroups = (batch * n_heads, 1, 1), threadsPerThreadgroup = (256, 1, 1).
kernel void dense_gqa_rope_table(
    constant DenseGqaOpsParams& pc [[buffer(0)]],
    device float*       X          [[buffer(1)]],
    const device float* inv_freq   [[buffer(2)]],
    const device uint*  node_pos   [[buffer(3)]],
    uint3 tgid                     [[threadgroup_position_in_grid]],
    uint  t                        [[thread_index_in_threadgroup]])
{
    uint wg      = tgid.x;
    uint tok     = wg / pc.p1;
    uint h       = wg - tok * pc.p1;
    uint hd      = pc.p0;
    uint ropeDim = (pc.p2 > 0u && pc.p2 <= hd) ? pc.p2 : hd;
    uint halfDim = ropeDim >> 1u;
    bool neox    = (pc.flags & 1u) != 0u;
    bool hasPos  = (pc.flags & 2u) != 0u;
    bool doTemp  = (pc.flags & 4u) != 0u && (pc.f1 > 0.0f) && (pc.sub_op > 0u);
    bool doRope  = (pc.flags & 8u) != 0u;
    uint pos     = hasPos ? node_pos[tok] : (pc.p3 + tok);

    float q_temp = 1.0f;
    if (doTemp) {
        q_temp = log(floor(float(pos) / float(pc.sub_op)) + 1.0f) * pc.f1 + 1.0f;
    }

    ulong base = ulong(tok * pc.p1 + h) * ulong(hd);
    if (doRope) {
        float mscale = pc.f0;
        for (uint i = t; i < halfDim; i += 256u) {
            float theta = float(pos) * inv_freq[i];
            float c = cos(theta) * mscale;
            float s = sin(theta) * mscale;
            uint i0 = neox ? i : (2u * i);
            uint i1 = neox ? (i + halfDim) : (2u * i + 1u);
            float v0 = X[base + i0], v1 = X[base + i1];
            X[base + i0] = (v0 * c - v1 * s) * q_temp;
            X[base + i1] = (v0 * s + v1 * c) * q_temp;
        }
        if (doTemp && ropeDim < hd) {
            for (uint i = ropeDim + t; i < hd; i += 256u) {
                X[base + i] *= q_temp;
            }
        }
    } else if (doTemp) {
        for (uint i = t; i < hd; i += 256u) {
            X[base + i] *= q_temp;
        }
    }
}
