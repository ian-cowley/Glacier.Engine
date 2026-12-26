// Apple Silicon Metal Compute Kernel: GQA + 16-Node DraftTree Attention
// Supports:
//   - Arbitrary DraftTree topology up to kMaxNodes = 16 via uint32 ancestor_mask
//   - Configurable attn_scale (1.0f for Gemma 4 with QK-norm, 1/sqrt(head_dim) otherwise)
//   - Optional attn_logit_softcapping (softcap * tanh(score / softcap))
//   - Sliding-window attention (sliding_window > 0)
//   - head_dim <= 512 (256 for Gemma 4 SWA / Qwen4 QSA, 512 for Gemma 4 Global)
//   - F32 or F16 KV cache (flags bit 0) and [seq, kv_h, hd] or [kv_h, seq, hd] layout (flags bit 1)
//
// Threadgroup memory audit:
//   s_red[8] = 8 * 4 B = 32 bytes (<< 32,768 bytes Apple Silicon cap).
// Dispatch: threadgroups = (n_heads, n_nodes, 1), threadsPerThreadgroup = (256, 1, 1).

#include <metal_stdlib>
#include <metal_simdgroup>
using namespace metal;

struct GqaTreeAttnParams {
    uint  n_heads;
    uint  n_kv_heads;
    uint  head_dim;       // <= 512
    uint  max_seq_len;
    uint  start_pos;      // committed KV length before draft/verify batch
    uint  n_nodes;        // 1..16
    uint  sliding_window; // 0 = full causal attention
    uint  flags;          // bit 0: F16 KV cache, bit 1: [kv_h, max_seq, hd] layout, bit 2: use ancestor_mask_buf
    float attn_scale;     // 1.0f (Gemma 4) or rsqrt(head_dim)
    float softcap;        // > 0.0f enables logit softcapping (e.g. 50.0f)
    uint  ancestor_mask[16];
};

constant uint kGqaTreeTgBytes = 8u * sizeof(float);
static_assert(kGqaTreeTgBytes == 32u && kGqaTreeTgBytes <= 32768u,
              "gqa_tree_attn exceeds 32 KiB threadgroup cap");

inline float read_kv_elem(const device float* buf_f32,
                          const device half*  buf_f16,
                          uint idx,
                          bool is_f16) {
    return is_f16 ? float(buf_f16[idx]) : buf_f32[idx];
}

kernel void gqa_tree_attn(
    constant GqaTreeAttnParams& pc          [[buffer(0)]],
    const device float*         Q           [[buffer(1)]], // [n_nodes, n_heads, head_dim]
    const device float*         K_cache     [[buffer(2)]], // F32 or F16
    const device float*         V_cache     [[buffer(3)]], // F32 or F16
    const device uint*          anc_buf     [[buffer(4)]], // optional [n_nodes] ancestor_mask
    device float*               Out         [[buffer(5)]], // [n_nodes, n_heads, head_dim]
    uint3 tgid                              [[threadgroup_position_in_grid]],
    uint  tid                               [[thread_index_in_threadgroup]],
    uint  sg                                [[simdgroup_index_in_threadgroup]],
    uint  lane                              [[thread_index_in_simdgroup]])
{
    uint h   = tgid.x;
    uint tok = tgid.y;
    if (h >= pc.n_heads || tok >= pc.n_nodes) return;

    threadgroup float s_red[8]; // 32 bytes

    uint kv_h = h / (pc.n_heads / pc.n_kv_heads);
    uint hd   = pc.head_dim;
    uint d0   = tid;
    uint d1   = tid + 256u;

    uint q_base = (tok * pc.n_heads + h) * hd;
    float q0 = (d0 < hd) ? Q[q_base + d0] : 0.0f;
    float q1 = (d1 < hd) ? Q[q_base + d1] : 0.0f;

    bool is_f16      = (pc.flags & 1u) != 0u;
    bool kv_head_maj = (pc.flags & 2u) != 0u;
    const device half* K_f16 = (const device half*)K_cache;
    const device half* V_f16 = (const device half*)V_cache;

    uint anc_mask = ((pc.flags & 4u) != 0u) ? anc_buf[tok] : pc.ancestor_mask[tok];
    uint total_kv = pc.start_pos + pc.n_nodes;
    uint win_start = (pc.sliding_window > 0u && (pc.start_pos + tok) >= pc.sliding_window)
                   ? ((pc.start_pos + tok) - pc.sliding_window + 1u)
                   : 0u;

    float m_max = -1e30f;
    float l_sum = 0.0f;
    float acc0  = 0.0f;
    float acc1  = 0.0f;

    for (uint t = win_start; t < total_kv; ++t) {
        if (t >= pc.start_pos) {
            uint rel = t - pc.start_pos;
            if (rel >= 16u || ((anc_mask >> rel) & 1u) == 0u) {
                continue; // Uniform across all threads in threadgroup
            }
        }

        uint kv_base = kv_head_maj
                     ? ((kv_h * pc.max_seq_len + t) * hd)
                     : ((t * pc.n_kv_heads + kv_h) * hd);

        float k0 = (d0 < hd) ? read_kv_elem(K_cache, K_f16, kv_base + d0, is_f16) : 0.0f;
        float k1 = (d1 < hd) ? read_kv_elem(K_cache, K_f16, kv_base + d1, is_f16) : 0.0f;

        float dp = q0 * k0 + q1 * k1;
        float sg_dot = simd_sum(dp);
        if (lane == 0u) s_red[sg] = sg_dot;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg == 0u) {
            float v = (lane < 8u) ? s_red[lane] : 0.0f;
            v = simd_sum(v);
            if (lane == 0u) s_red[0] = v;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float score = s_red[0] * pc.attn_scale;
        threadgroup_barrier(mem_flags::mem_threadgroup); // Prevent WAR race on s_red[0] at t + 1
        if (pc.softcap > 0.0f) {
            score = pc.softcap * tanh(clamp(score / pc.softcap, -20.0f, 20.0f));
        }

        float m_new = max(m_max, score);
        float alpha = exp(m_max - m_new);
        float w     = exp(score - m_new);
        l_sum = l_sum * alpha + w;

        float v0 = (d0 < hd) ? read_kv_elem(V_cache, V_f16, kv_base + d0, is_f16) : 0.0f;
        float v1 = (d1 < hd) ? read_kv_elem(V_cache, V_f16, kv_base + d1, is_f16) : 0.0f;
        acc0 = fma(w, v0, acc0 * alpha);
        acc1 = fma(w, v1, acc1 * alpha);
        m_max = m_new;
    }

    float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    if (d0 < hd) Out[q_base + d0] = acc0 * inv_l;
    if (d1 < hd) Out[q_base + d1] = acc1 * inv_l;
}
