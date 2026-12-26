// Apple Silicon Metal 4 Nemotron-H MoE Kernels (Sigmoid + Bias Top-K + ReLU^2 Experts).
// Threadgroup memory audit:
//   nemotron_h_router_topk: s_prob[256](1,024 B) + s_sel[256](1,024 B) = 2,048 B (<= 32 KiB).
//   All expert GEMV/grouped/combine kernels: 0 B TG mem.

#include <metal_stdlib>
#include <metal_simdgroup>
using namespace metal;

struct NemotronMoeParams {
    uint  K;
    uint  N;
    uint  batch;
    uint  n_experts;
    uint  top_k;
    uint  exp_stride_elems; // element stride (ushort for Q5_0/Q8_0, float for F32)
    uint  max_per_exp;
    uint  flags;            // bit 0: norm_weights (router) / has_bias (bit 1)
    float w_scale;
    uint  _pad;
};

constant uint kNemotronMoeRouterTgBytes = 2u * 256u * sizeof(float);
static_assert(kNemotronMoeRouterTgBytes == 2048u && kNemotronMoeRouterTgBytes <= 32768u,
              "nemotron_h_router_topk exceeds 32 KiB threadgroup cap");

inline float nh_dot_q5_0(const device ushort* row_w, const device float* x, uint K, uint lane) {
    uint nb32 = K >> 5u;
    float acc = 0.0f;
    for (uint blk = lane; blk < nb32; blk += 32u) {
        const device ushort* wb = row_w + ulong(blk) * 11ul;
        const device float*  xp = x + ulong(blk * 32u);
        float d = float(as_type<half>(wb[0]));
        uint qh = uint(wb[1]) | (uint(wb[2]) << 16u);
        float bs = 0.0f;
        #pragma unroll
        for (uint j = 0u; j < 8u; ++j) {
            uint hw  = uint(wb[3u + j]);
            uint b0  = hw & 0xFFu;
            uint b1  = hw >> 8u;
            uint el0 = j * 2u;
            uint el1 = el0 + 1u;
            float ql0 = float(int((b0 & 0x0Fu) | (((qh >> el0) & 1u) << 4u)) - 16);
            float qh0 = float(int((b0 >> 4u)   | (((qh >> (el0 + 16u)) & 1u) << 4u)) - 16);
            float ql1 = float(int((b1 & 0x0Fu) | (((qh >> el1) & 1u) << 4u)) - 16);
            float qh1 = float(int((b1 >> 4u)   | (((qh >> (el1 + 16u)) & 1u) << 4u)) - 16);
            bs = fma(ql0, xp[el0],       bs);
            bs = fma(qh0, xp[el0 + 16u], bs);
            bs = fma(ql1, xp[el1],       bs);
            bs = fma(qh1, xp[el1 + 16u], bs);
        }
        acc = fma(d, bs, acc);
    }
    return simd_sum(acc);
}

inline float nh_dot_q8_0(const device ushort* row_w, const device float* x, uint K, uint lane) {
    uint nb32 = K >> 5u;
    float acc = 0.0f;
    for (uint blk = lane; blk < nb32; blk += 32u) {
        const device ushort* wb = row_w + ulong(blk) * 17ul;
        const device float*  xp = x + ulong(blk * 32u);
        float d = float(as_type<half>(wb[0]));
        const device char* qs = (const device char*)(wb + 1);
        float bs = 0.0f;
        #pragma unroll
        for (uint j = 0u; j < 32u; j += 4u) {
            bs = fma(float(qs[j + 0u]), xp[j + 0u], bs);
            bs = fma(float(qs[j + 1u]), xp[j + 1u], bs);
            bs = fma(float(qs[j + 2u]), xp[j + 2u], bs);
            bs = fma(float(qs[j + 3u]), xp[j + 3u], bs);
        }
        acc = fma(d, bs, acc);
    }
    return simd_sum(acc);
}

inline float nh_dot_f32(const device float* row_w, const device float* x, uint K, uint lane) {
    float acc = 0.0f;
    for (uint i = lane; i < K; i += 32u) {
        acc = fma(row_w[i], x[i], acc);
    }
    return simd_sum(acc);
}

// 1. Sigmoid + exp_probs_b bias Top-K router + unbiased renorm * w_scale
kernel void nemotron_h_router_topk(
    constant NemotronMoeParams& pc [[buffer(0)]],
    const device float* LOGITS     [[buffer(1)]],
    const device float* BIAS       [[buffer(2)]],
    device uint*        IDS        [[buffer(3)]],
    device float*       WTS        [[buffer(4)]],
    uint3 tgid                     [[threadgroup_position_in_grid]],
    uint  lid                      [[thread_index_in_threadgroup]])
{
    threadgroup float s_prob[256];
    threadgroup float s_sel[256];

    uint b = tgid.x;
    if (b >= pc.batch) return;

    bool has_bias = (pc.flags & 2u) != 0u;
    for (uint e = lid; e < pc.n_experts; e += 128u) {
        float lg = LOGITS[ulong(b) * ulong(pc.n_experts) + ulong(e)];
        float p  = 1.0f / (1.0f + exp(-lg));
        float bi = has_bias ? BIAS[e] : 0.0f;
        s_prob[e] = p;
        s_sel[e]  = p + bi;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (lid == 0u) {
        uint chosen[16];
        float wsum = 0.0f;
        uint tk = min(pc.top_k, 16u);
        for (uint k = 0u; k < tk; ++k) {
            uint best_e = 0u;
            float best_v = -3.4e38f;
            for (uint e = 0u; e < pc.n_experts; ++e) {
                float v = s_sel[e];
                if (v > best_v) {
                    best_v = v;
                    best_e = e;
                }
            }
            chosen[k] = best_e;
            s_sel[best_e] = -3.4e38f;
            wsum += s_prob[best_e];
        }
        float inv_sum = ((pc.flags & 1u) != 0u) ? (1.0f / max(wsum, 6.103515625e-5f)) : 1.0f;
        float scale   = inv_sum * pc.w_scale;
        for (uint k = 0u; k < tk; ++k) {
            uint idx = b * pc.top_k + k;
            IDS[idx] = chosen[k];
            WTS[idx] = s_prob[chosen[k]] * scale;
        }
    }
}

// 2. GPU-only expert grouping for batch >= 2 (zero CPU-GPU sync!)
// Dispatch: threadgroups = (n_experts, 1, 1), threadsPerThreadgroup = (1, 1, 1)
kernel void nemotron_h_moe_group_experts(
    constant NemotronMoeParams& pc [[buffer(0)]],
    const device uint* topk_ids    [[buffer(1)]],
    device uint*       exp_counts  [[buffer(2)]],
    device uint*       exp_slots   [[buffer(3)]],
    uint3 tgid                     [[threadgroup_position_in_grid]])
{
    uint e = tgid.x;
    if (e >= pc.n_experts) return;
    uint total_slots = pc.batch * pc.top_k;
    uint base = e * pc.max_per_exp;
    uint cnt  = 0u;
    for (uint s = 0u; s < total_slots; ++s) {
        if (topk_ids[s] == e && cnt < pc.max_per_exp) {
            exp_slots[base + cnt] = s;
            cnt++;
        }
    }
    exp_counts[e] = cnt;
}

// 3. Up + fused ReLU^2 (single-token / ungrouped): gx=(F+3)/4, gy=top_k, gz=batch
kernel void nemotron_h_moe_up_relu2_q5_0(
    constant NemotronMoeParams& pc [[buffer(0)]],
    const device ushort* W_exps    [[buffer(1)]],
    const device float*  X         [[buffer(2)]],
    const device uint*   IDS       [[buffer(3)]],
    device float*        OUT       [[buffer(4)]],
    uint3 tgid                     [[threadgroup_position_in_grid]],
    uint  sg                       [[simdgroup_index_in_threadgroup]],
    uint  lane                     [[thread_index_in_simdgroup]])
{
    uint row = tgid.x * 4u + sg;
    uint k   = tgid.y;
    uint b   = tgid.z;
    if (row >= pc.N || k >= pc.top_k || b >= pc.batch) return;

    uint slot = b * pc.top_k + k;
    uint e    = IDS[slot];
    if (e >= pc.n_experts) return;

    ulong rowStride = ulong(pc.K >> 5u) * 11ul;
    const device ushort* row_w = W_exps + ulong(e) * ulong(pc.exp_stride_elems) + ulong(row) * rowStride;
    float s = nh_dot_q5_0(row_w, X + ulong(b) * ulong(pc.K), pc.K, lane);
    if (lane == 0u) {
        float v = max(s, 0.0f);
        OUT[ulong(slot) * ulong(pc.N) + ulong(row)] = v * v;
    }
}

kernel void nemotron_h_moe_up_relu2_f32(
    constant NemotronMoeParams& pc [[buffer(0)]],
    const device float* W_exps     [[buffer(1)]],
    const device float* X          [[buffer(2)]],
    const device uint*  IDS        [[buffer(3)]],
    device float*       OUT        [[buffer(4)]],
    uint3 tgid                     [[threadgroup_position_in_grid]],
    uint  sg                       [[simdgroup_index_in_threadgroup]],
    uint  lane                     [[thread_index_in_simdgroup]])
{
    uint row = tgid.x * 4u + sg;
    uint k   = tgid.y;
    uint b   = tgid.z;
    if (row >= pc.N || k >= pc.top_k || b >= pc.batch) return;

    uint slot = b * pc.top_k + k;
    uint e    = IDS[slot];
    if (e >= pc.n_experts) return;

    const device float* row_w = W_exps + ulong(e) * ulong(pc.exp_stride_elems) + ulong(row) * ulong(pc.K);
    float s = nh_dot_f32(row_w, X + ulong(b) * ulong(pc.K), pc.K, lane);
    if (lane == 0u) {
        float v = max(s, 0.0f);
        OUT[ulong(slot) * ulong(pc.N) + ulong(row)] = v * v;
    }
}

// 4. Down + weighted combine over top_k (batch==1 or ungrouped): gx=(D+3)/4, gy=batch
kernel void nemotron_h_moe_down_combine_q5_0(
    constant NemotronMoeParams& pc [[buffer(0)]],
    const device ushort* W_exps    [[buffer(1)]],
    const device float*  X_act     [[buffer(2)]],
    const device uint*   IDS       [[buffer(3)]],
    const device float*  WTS       [[buffer(4)]],
    device float*        OUT       [[buffer(5)]],
    uint3 tgid                     [[threadgroup_position_in_grid]],
    uint  sg                       [[simdgroup_index_in_threadgroup]],
    uint  lane                     [[thread_index_in_simdgroup]])
{
    uint row = tgid.x * 4u + sg;
    uint b   = tgid.y;
    if (row >= pc.N || b >= pc.batch) return;

    ulong rowStride = ulong(pc.K >> 5u) * 11ul;
    float total = 0.0f;
    for (uint k = 0u; k < pc.top_k; ++k) {
        uint slot = b * pc.top_k + k;
        uint e    = IDS[slot];
        if (e >= pc.n_experts) continue;
        const device ushort* row_w = W_exps + ulong(e) * ulong(pc.exp_stride_elems) + ulong(row) * rowStride;
        float s = nh_dot_q5_0(row_w, X_act + ulong(slot) * ulong(pc.K), pc.K, lane);
        total = fma(WTS[slot], s, total);
    }
    if (lane == 0u) {
        OUT[ulong(b) * ulong(pc.N) + ulong(row)] = total;
    }
}

kernel void nemotron_h_moe_down_combine_q8_0(
    constant NemotronMoeParams& pc [[buffer(0)]],
    const device ushort* W_exps    [[buffer(1)]],
    const device float*  X_act     [[buffer(2)]],
    const device uint*   IDS       [[buffer(3)]],
    const device float*  WTS       [[buffer(4)]],
    device float*        OUT       [[buffer(5)]],
    uint3 tgid                     [[threadgroup_position_in_grid]],
    uint  sg                       [[simdgroup_index_in_threadgroup]],
    uint  lane                     [[thread_index_in_simdgroup]])
{
    uint row = tgid.x * 4u + sg;
    uint b   = tgid.y;
    if (row >= pc.N || b >= pc.batch) return;

    ulong rowStride = ulong(pc.K >> 5u) * 17ul;
    float total = 0.0f;
    for (uint k = 0u; k < pc.top_k; ++k) {
        uint slot = b * pc.top_k + k;
        uint e    = IDS[slot];
        if (e >= pc.n_experts) continue;
        const device ushort* row_w = W_exps + ulong(e) * ulong(pc.exp_stride_elems) + ulong(row) * rowStride;
        float s = nh_dot_q8_0(row_w, X_act + ulong(slot) * ulong(pc.K), pc.K, lane);
        total = fma(WTS[slot], s, total);
    }
    if (lane == 0u) {
        OUT[ulong(b) * ulong(pc.N) + ulong(row)] = total;
    }
}

kernel void nemotron_h_moe_down_combine_f32(
    constant NemotronMoeParams& pc [[buffer(0)]],
    const device float* W_exps     [[buffer(1)]],
    const device float* X_act      [[buffer(2)]],
    const device uint*  IDS        [[buffer(3)]],
    const device float* WTS        [[buffer(4)]],
    device float*       OUT        [[buffer(5)]],
    uint3 tgid                     [[threadgroup_position_in_grid]],
    uint  sg                       [[simdgroup_index_in_threadgroup]],
    uint  lane                     [[thread_index_in_simdgroup]])
{
    uint row = tgid.x * 4u + sg;
    uint b   = tgid.y;
    if (row >= pc.N || b >= pc.batch) return;

    float total = 0.0f;
    for (uint k = 0u; k < pc.top_k; ++k) {
        uint slot = b * pc.top_k + k;
        uint e    = IDS[slot];
        if (e >= pc.n_experts) continue;
        const device float* row_w = W_exps + ulong(e) * ulong(pc.exp_stride_elems) + ulong(row) * ulong(pc.K);
        float s = nh_dot_f32(row_w, X_act + ulong(slot) * ulong(pc.K), pc.K, lane);
        total = fma(WTS[slot], s, total);
    }
    if (lane == 0u) {
        OUT[ulong(b) * ulong(pc.N) + ulong(row)] = total;
    }
}

// 5. Grouped batched prefill kernels (batch >= 2): each active expert's weights loaded ONCE across all its slots!
// Dispatch: gx = (N + 3) / 4, gy = n_experts
kernel void nemotron_h_moe_up_relu2_q5_0_grouped(
    constant NemotronMoeParams& pc [[buffer(0)]],
    const device ushort* W_exps    [[buffer(1)]],
    const device float*  X         [[buffer(2)]],
    const device uint*   exp_cnt   [[buffer(3)]],
    const device uint*   exp_slots [[buffer(4)]],
    device float*        OUT       [[buffer(5)]],
    uint3 tgid                     [[threadgroup_position_in_grid]],
    uint  sg                       [[simdgroup_index_in_threadgroup]],
    uint  lane                     [[thread_index_in_simdgroup]])
{
    uint e = tgid.y;
    if (e >= pc.n_experts) return;
    uint cnt = exp_cnt[e];
    if (cnt == 0u) return;

    uint row = tgid.x * 4u + sg;
    if (row >= pc.N) return;

    uint nb32 = pc.K >> 5u;
    ulong rowStride = ulong(nb32) * 11ul;
    const device ushort* row_w = W_exps + ulong(e) * ulong(pc.exp_stride_elems) + ulong(row) * rowStride;
    uint base = e * pc.max_per_exp;

    for (uint ci = 0u; ci < cnt; ci += 4u) {
        uint n_cur = min(4u, cnt - ci);
        uint s0 = exp_slots[base + ci + 0u];
        uint s1 = (n_cur > 1u) ? exp_slots[base + ci + 1u] : s0;
        uint s2 = (n_cur > 2u) ? exp_slots[base + ci + 2u] : s0;
        uint s3 = (n_cur > 3u) ? exp_slots[base + ci + 3u] : s0;

        const device float* x0 = X + ulong(s0 / pc.top_k) * ulong(pc.K);
        const device float* x1 = X + ulong(s1 / pc.top_k) * ulong(pc.K);
        const device float* x2 = X + ulong(s2 / pc.top_k) * ulong(pc.K);
        const device float* x3 = X + ulong(s3 / pc.top_k) * ulong(pc.K);

        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        for (uint blk = lane; blk < nb32; blk += 32u) {
            const device ushort* wb = row_w + ulong(blk) * 11ul;
            float d = float(as_type<half>(wb[0]));
            uint qh = uint(wb[1]) | (uint(wb[2]) << 16u);
            uint xb = blk * 32u;
            float b0s = 0.0f, b1s = 0.0f, b2s = 0.0f, b3s = 0.0f;
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) {
                uint hw = uint(wb[3u + j]);
                uint lo = hw & 0xFFu;
                uint hi = hw >> 8u;
                uint e0 = j * 2u;
                uint e1 = e0 + 1u;
                float ql0 = float(int((lo & 0x0Fu) | (((qh >> e0) & 1u) << 4u)) - 16);
                float qh0 = float(int((lo >> 4u)   | (((qh >> (e0 + 16u)) & 1u) << 4u)) - 16);
                float ql1 = float(int((hi & 0x0Fu) | (((qh >> e1) & 1u) << 4u)) - 16);
                float qh1 = float(int((hi >> 4u)   | (((qh >> (e1 + 16u)) & 1u) << 4u)) - 16);
                b0s += ql0 * x0[xb + e0] + qh0 * x0[xb + e0 + 16u] + ql1 * x0[xb + e1] + qh1 * x0[xb + e1 + 16u];
                if (n_cur > 1u) b1s += ql0 * x1[xb + e0] + qh0 * x1[xb + e0 + 16u] + ql1 * x1[xb + e1] + qh1 * x1[xb + e1 + 16u];
                if (n_cur > 2u) b2s += ql0 * x2[xb + e0] + qh0 * x2[xb + e0 + 16u] + ql1 * x2[xb + e1] + qh1 * x2[xb + e1 + 16u];
                if (n_cur > 3u) b3s += ql0 * x3[xb + e0] + qh0 * x3[xb + e0 + 16u] + ql1 * x3[xb + e1] + qh1 * x3[xb + e1 + 16u];
            }
            a0 = fma(d, b0s, a0);
            if (n_cur > 1u) a1 = fma(d, b1s, a1);
            if (n_cur > 2u) a2 = fma(d, b2s, a2);
            if (n_cur > 3u) a3 = fma(d, b3s, a3);
        }

        float r0 = simd_sum(a0);
        float r1 = (n_cur > 1u) ? simd_sum(a1) : 0.0f;
        float r2 = (n_cur > 2u) ? simd_sum(a2) : 0.0f;
        float r3 = (n_cur > 3u) ? simd_sum(a3) : 0.0f;
        if (lane == 0u) {
            float v0 = max(r0, 0.0f); OUT[ulong(s0) * ulong(pc.N) + ulong(row)] = v0 * v0;
            if (n_cur > 1u) { float v1 = max(r1, 0.0f); OUT[ulong(s1) * ulong(pc.N) + ulong(row)] = v1 * v1; }
            if (n_cur > 2u) { float v2 = max(r2, 0.0f); OUT[ulong(s2) * ulong(pc.N) + ulong(row)] = v2 * v2; }
            if (n_cur > 3u) { float v3 = max(r3, 0.0f); OUT[ulong(s3) * ulong(pc.N) + ulong(row)] = v3 * v3; }
        }
    }
}

kernel void nemotron_h_moe_down_q5_0_grouped(
    constant NemotronMoeParams& pc [[buffer(0)]],
    const device ushort* W_exps    [[buffer(1)]],
    const device float*  X_act     [[buffer(2)]],
    const device uint*   exp_cnt   [[buffer(3)]],
    const device uint*   exp_slots [[buffer(4)]],
    device float*        OUT       [[buffer(5)]],
    uint3 tgid                     [[threadgroup_position_in_grid]],
    uint  sg                       [[simdgroup_index_in_threadgroup]],
    uint  lane                     [[thread_index_in_simdgroup]])
{
    uint e = tgid.y;
    if (e >= pc.n_experts) return;
    uint cnt = exp_cnt[e];
    if (cnt == 0u) return;

    uint row = tgid.x * 4u + sg;
    if (row >= pc.N) return;

    uint nb32 = pc.K >> 5u;
    ulong rowStride = ulong(nb32) * 11ul;
    const device ushort* row_w = W_exps + ulong(e) * ulong(pc.exp_stride_elems) + ulong(row) * rowStride;
    uint base = e * pc.max_per_exp;

    for (uint ci = 0u; ci < cnt; ci += 4u) {
        uint n_cur = min(4u, cnt - ci);
        uint s0 = exp_slots[base + ci + 0u];
        uint s1 = (n_cur > 1u) ? exp_slots[base + ci + 1u] : s0;
        uint s2 = (n_cur > 2u) ? exp_slots[base + ci + 2u] : s0;
        uint s3 = (n_cur > 3u) ? exp_slots[base + ci + 3u] : s0;

        const device float* x0 = X_act + ulong(s0) * ulong(pc.K);
        const device float* x1 = X_act + ulong(s1) * ulong(pc.K);
        const device float* x2 = X_act + ulong(s2) * ulong(pc.K);
        const device float* x3 = X_act + ulong(s3) * ulong(pc.K);

        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        for (uint blk = lane; blk < nb32; blk += 32u) {
            const device ushort* wb = row_w + ulong(blk) * 11ul;
            float d = float(as_type<half>(wb[0]));
            uint qh = uint(wb[1]) | (uint(wb[2]) << 16u);
            uint xb = blk * 32u;
            float b0s = 0.0f, b1s = 0.0f, b2s = 0.0f, b3s = 0.0f;
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) {
                uint hw = uint(wb[3u + j]);
                uint lo = hw & 0xFFu;
                uint hi = hw >> 8u;
                uint e0 = j * 2u;
                uint e1 = e0 + 1u;
                float ql0 = float(int((lo & 0x0Fu) | (((qh >> e0) & 1u) << 4u)) - 16);
                float qh0 = float(int((lo >> 4u)   | (((qh >> (e0 + 16u)) & 1u) << 4u)) - 16);
                float ql1 = float(int((hi & 0x0Fu) | (((qh >> e1) & 1u) << 4u)) - 16);
                float qh1 = float(int((hi >> 4u)   | (((qh >> (e1 + 16u)) & 1u) << 4u)) - 16);
                b0s += ql0 * x0[xb + e0] + qh0 * x0[xb + e0 + 16u] + ql1 * x0[xb + e1] + qh1 * x0[xb + e1 + 16u];
                if (n_cur > 1u) b1s += ql0 * x1[xb + e0] + qh0 * x1[xb + e0 + 16u] + ql1 * x1[xb + e1] + qh1 * x1[xb + e1 + 16u];
                if (n_cur > 2u) b2s += ql0 * x2[xb + e0] + qh0 * x2[xb + e0 + 16u] + ql1 * x2[xb + e1] + qh1 * x2[xb + e1 + 16u];
                if (n_cur > 3u) b3s += ql0 * x3[xb + e0] + qh0 * x3[xb + e0 + 16u] + ql1 * x3[xb + e1] + qh1 * x3[xb + e1 + 16u];
            }
            a0 = fma(d, b0s, a0);
            if (n_cur > 1u) a1 = fma(d, b1s, a1);
            if (n_cur > 2u) a2 = fma(d, b2s, a2);
            if (n_cur > 3u) a3 = fma(d, b3s, a3);
        }

        float r0 = simd_sum(a0);
        float r1 = (n_cur > 1u) ? simd_sum(a1) : 0.0f;
        float r2 = (n_cur > 2u) ? simd_sum(a2) : 0.0f;
        float r3 = (n_cur > 3u) ? simd_sum(a3) : 0.0f;
        if (lane == 0u) {
            OUT[ulong(s0) * ulong(pc.N) + ulong(row)] = r0;
            if (n_cur > 1u) OUT[ulong(s1) * ulong(pc.N) + ulong(row)] = r1;
            if (n_cur > 2u) OUT[ulong(s2) * ulong(pc.N) + ulong(row)] = r2;
            if (n_cur > 3u) OUT[ulong(s3) * ulong(pc.N) + ulong(row)] = r3;
        }
    }
}

kernel void nemotron_h_moe_down_q8_0_grouped(
    constant NemotronMoeParams& pc [[buffer(0)]],
    const device ushort* W_exps    [[buffer(1)]],
    const device float*  X_act     [[buffer(2)]],
    const device uint*   exp_cnt   [[buffer(3)]],
    const device uint*   exp_slots [[buffer(4)]],
    device float*        OUT       [[buffer(5)]],
    uint3 tgid                     [[threadgroup_position_in_grid]],
    uint  sg                       [[simdgroup_index_in_threadgroup]],
    uint  lane                     [[thread_index_in_simdgroup]])
{
    uint e = tgid.y;
    if (e >= pc.n_experts) return;
    uint cnt = exp_cnt[e];
    if (cnt == 0u) return;

    uint row = tgid.x * 4u + sg;
    if (row >= pc.N) return;

    uint nb32 = pc.K >> 5u;
    ulong rowStride = ulong(nb32) * 17ul;
    const device ushort* row_w = W_exps + ulong(e) * ulong(pc.exp_stride_elems) + ulong(row) * rowStride;
    uint base = e * pc.max_per_exp;

    for (uint ci = 0u; ci < cnt; ci += 4u) {
        uint n_cur = min(4u, cnt - ci);
        uint s0 = exp_slots[base + ci + 0u];
        uint s1 = (n_cur > 1u) ? exp_slots[base + ci + 1u] : s0;
        uint s2 = (n_cur > 2u) ? exp_slots[base + ci + 2u] : s0;
        uint s3 = (n_cur > 3u) ? exp_slots[base + ci + 3u] : s0;

        const device float* x0 = X_act + ulong(s0) * ulong(pc.K);
        const device float* x1 = X_act + ulong(s1) * ulong(pc.K);
        const device float* x2 = X_act + ulong(s2) * ulong(pc.K);
        const device float* x3 = X_act + ulong(s3) * ulong(pc.K);

        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        for (uint blk = lane; blk < nb32; blk += 32u) {
            const device ushort* wb = row_w + ulong(blk) * 17ul;
            float d = float(as_type<half>(wb[0]));
            const device char* qs = (const device char*)(wb + 1);
            uint xb = blk * 32u;
            float b0s = 0.0f, b1s = 0.0f, b2s = 0.0f, b3s = 0.0f;
            #pragma unroll
            for (uint j = 0u; j < 32u; j += 4u) {
                float q0 = float(qs[j + 0u]);
                float q1 = float(qs[j + 1u]);
                float q2 = float(qs[j + 2u]);
                float q3 = float(qs[j + 3u]);
                b0s += q0 * x0[xb + j] + q1 * x0[xb + j + 1u] + q2 * x0[xb + j + 2u] + q3 * x0[xb + j + 3u];
                if (n_cur > 1u) b1s += q0 * x1[xb + j] + q1 * x1[xb + j + 1u] + q2 * x1[xb + j + 2u] + q3 * x1[xb + j + 3u];
                if (n_cur > 2u) b2s += q0 * x2[xb + j] + q1 * x2[xb + j + 1u] + q2 * x2[xb + j + 2u] + q3 * x2[xb + j + 3u];
                if (n_cur > 3u) b3s += q0 * x3[xb + j] + q1 * x3[xb + j + 1u] + q2 * x3[xb + j + 2u] + q3 * x3[xb + j + 3u];
            }
            a0 = fma(d, b0s, a0);
            if (n_cur > 1u) a1 = fma(d, b1s, a1);
            if (n_cur > 2u) a2 = fma(d, b2s, a2);
            if (n_cur > 3u) a3 = fma(d, b3s, a3);
        }

        float r0 = simd_sum(a0);
        float r1 = (n_cur > 1u) ? simd_sum(a1) : 0.0f;
        float r2 = (n_cur > 2u) ? simd_sum(a2) : 0.0f;
        float r3 = (n_cur > 3u) ? simd_sum(a3) : 0.0f;
        if (lane == 0u) {
            OUT[ulong(s0) * ulong(pc.N) + ulong(row)] = r0;
            if (n_cur > 1u) OUT[ulong(s1) * ulong(pc.N) + ulong(row)] = r1;
            if (n_cur > 2u) OUT[ulong(s2) * ulong(pc.N) + ulong(row)] = r2;
            if (n_cur > 3u) OUT[ulong(s3) * ulong(pc.N) + ulong(row)] = r3;
        }
    }
}

// 6. Weighted combine over top_k into moe_out: gx = (batch * D + 127) / 128
kernel void nemotron_h_moe_combine(
    constant NemotronMoeParams& pc [[buffer(0)]],
    const device float* DOWN_BUF   [[buffer(1)]],
    const device float* WTS        [[buffer(2)]],
    device float*       OUT        [[buffer(3)]],
    uint3 tid                      [[thread_position_in_grid]])
{
    uint idx = tid.x;
    uint D = pc.K;
    uint total = pc.batch * D;
    if (idx >= total) return;

    uint b = idx / D;
    uint d = idx - b * D;
    float sum = 0.0f;
    for (uint k = 0u; k < pc.top_k; ++k) {
        uint slot = b * pc.top_k + k;
        sum = fma(WTS[slot], DOWN_BUF[ulong(slot) * ulong(D) + ulong(d)], sum);
    }
    OUT[idx] = sum;
}
