// Apple Silicon Metal 4 Nemotron-H Utility, Pure NoPE GQA Attention & Argmax Kernels.
// Threadgroup memory audit:
//   nemotron_h_nope_attn: s_m[4](16 B) + s_l[4](16 B) + s_acc[4*128](2,048 B) = 2,080 B (<= 32 KiB).
//   nemotron_h_argmax:    s_val[4](16 B) + s_idx[4](16 B) = 32 B (<= 32 KiB).

#include <metal_stdlib>
#include <metal_simdgroup>
using namespace metal;

struct NemotronOpsParams {
    uint  p0;
    uint  p1;
    uint  p2;
    uint  p3;
    uint  flags; // bit 0: kv_int8
    float f0;
};

constant uint kNemotronAttnTgBytes = 2u * 4u * sizeof(float) + 4u * 128u * sizeof(float);
static_assert(kNemotronAttnTgBytes == 2080u && kNemotronAttnTgBytes <= 32768u,
              "nemotron_h_nope_attn exceeds 32 KiB threadgroup cap");

kernel void nemotron_h_rmsnorm(
    constant NemotronOpsParams& pc [[buffer(0)]],
    const device float* X          [[buffer(1)]],
    const device float* W          [[buffer(2)]],
    device float*       Y          [[buffer(3)]],
    uint3 tgid                     [[threadgroup_position_in_grid]],
    uint  lid                      [[thread_index_in_threadgroup]],
    uint  sg                       [[simdgroup_index_in_threadgroup]],
    uint  lane                     [[thread_index_in_simdgroup]])
{
    threadgroup float s_wave[4];
    uint b = tgid.x;
    uint dim = pc.p0;
    if (b >= pc.p1) return;

    ulong base = ulong(b) * ulong(dim);
    float ss = 0.0f;
    for (uint i = lid; i < dim; i += 128u) {
        float v = X[base + i];
        ss = fma(v, v, ss);
    }
    float wsum = simd_sum(ss);
    if (lane == 0u) s_wave[sg] = wsum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_rms = rsqrt((s_wave[0] + s_wave[1] + s_wave[2] + s_wave[3]) / float(dim) + pc.f0);

    for (uint i = lid; i < dim; i += 128u) {
        Y[base + i] = X[base + i] * inv_rms * W[i];
    }
}

kernel void nemotron_h_relu2(
    constant NemotronOpsParams& pc [[buffer(0)]],
    device float* X                [[buffer(1)]],
    uint3 tid                      [[thread_position_in_grid]])
{
    uint idx = tid.x;
    if (idx >= pc.p0) return;
    float v = max(X[idx], 0.0f);
    X[idx] = v * v;
}

kernel void nemotron_h_add(
    constant NemotronOpsParams& pc [[buffer(0)]],
    device float*       A          [[buffer(1)]],
    const device float* B          [[buffer(2)]],
    uint3 tid                      [[thread_position_in_grid]])
{
    uint idx = tid.x;
    if (idx >= pc.p0) return;
    A[idx] += B[idx];
}

kernel void nemotron_h_add2(
    constant NemotronOpsParams& pc [[buffer(0)]],
    device float*       A          [[buffer(1)]],
    const device float* B          [[buffer(2)]],
    const device float* C          [[buffer(3)]],
    uint3 tid                      [[thread_position_in_grid]])
{
    uint idx = tid.x;
    if (idx >= pc.p0) return;
    A[idx] += B[idx] + C[idx];
}

// kv_write: gx = batch * n_kv_heads, local_size_x = 128 (>= head_dim, head_dim <= 128)
kernel void nemotron_h_kv_write(
    constant NemotronOpsParams& pc [[buffer(0)]],
    const device float* KCUR       [[buffer(1)]],
    const device float* VCUR       [[buffer(2)]],
    device uchar*       KC         [[buffer(3)]],
    device uchar*       VC         [[buffer(4)]],
    device float*       KS         [[buffer(5)]],
    device float*       VS         [[buffer(6)]],
    uint3 tgid                     [[threadgroup_position_in_grid]],
    uint  lid                      [[thread_index_in_threadgroup]],
    uint  sg                       [[simdgroup_index_in_threadgroup]],
    uint  lane                     [[thread_index_in_simdgroup]])
{
    threadgroup float s_km[4];
    threadgroup float s_vm[4];

    uint n_kv_heads = pc.p0;
    uint batch      = pc.p1;
    uint head_dim   = pc.p2;
    uint start_pos  = pc.p3;
    uint wg_idx     = tgid.x;
    uint b          = wg_idx / n_kv_heads;
    uint kvh        = wg_idx - b * n_kv_heads;
    if (b >= batch) return;

    bool active = lid < head_dim;
    uint pos    = start_pos + b;
    ulong src_idx = ulong(b * n_kv_heads + kvh) * ulong(head_dim) + ulong(lid);
    ulong dst_idx = ulong(pos * n_kv_heads + kvh) * ulong(head_dim) + ulong(lid);
    float kv = active ? KCUR[src_idx] : 0.0f;
    float vv = active ? VCUR[src_idx] : 0.0f;

    if ((pc.flags & 1u) == 0u) {
        if (active) {
            ((device half*)KC)[dst_idx] = half(kv);
            ((device half*)VC)[dst_idx] = half(vv);
        }
    } else {
        float kmax = simd_max(abs(kv));
        float vmax = simd_max(abs(vv));
        if (lane == 0u) {
            s_km[sg] = kmax;
            s_vm[sg] = vmax;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float k_sc = max(max(max(s_km[0], s_km[1]), max(s_km[2], s_km[3])) / 127.0f, 1e-8f);
        float v_sc = max(max(max(s_vm[0], s_vm[1]), max(s_vm[2], s_vm[3])) / 127.0f, 1e-8f);
        if (active) {
            ((device char*)KC)[dst_idx] = char(clamp(int(rint(kv / k_sc)), -127, 127));
            ((device char*)VC)[dst_idx] = char(clamp(int(rint(vv / v_sc)), -127, 127));
        }
        if (lid == 0u) {
            ulong sc_idx = ulong(pos) * ulong(n_kv_heads) + ulong(kvh);
            KS[sc_idx] = k_sc;
            VS[sc_idx] = v_sc;
        }
    }
}

// Pure NoPE Causal GQA Attention (barrier-free 4-simdgroup split-K online softmax, head_dim <= 128)
// Dispatch: gx = n_heads, gy = batch, local_size_x = 128
kernel void nemotron_h_nope_attn(
    constant NemotronOpsParams& pc [[buffer(0)]],
    const device float* Q          [[buffer(1)]],
    const device uchar* KC         [[buffer(2)]],
    const device uchar* VC         [[buffer(3)]],
    const device float* KS         [[buffer(4)]],
    const device float* VS         [[buffer(5)]],
    device float*       OUT        [[buffer(6)]],
    uint3 tgid                     [[threadgroup_position_in_grid]],
    uint  lid                      [[thread_index_in_threadgroup]],
    uint  sg                       [[simdgroup_index_in_threadgroup]],
    uint  lane                     [[thread_index_in_simdgroup]])
{
    threadgroup float s_m[4];
    threadgroup float s_l[4];
    threadgroup float s_acc[4 * 128];

    uint n_kv_heads = pc.p0;
    uint n_heads    = pc.p1;
    uint head_dim   = pc.p2; // <= 128 (Cascade-3: 128)
    uint start_pos  = pc.p3;
    uint h          = tgid.x;
    uint b          = tgid.y;
    if (h >= n_heads) return;

    uint kv_len = start_pos + b + 1u;
    uint kvh    = h / max(1u, n_heads / n_kv_heads);
    ulong q_base = ulong(b * n_heads + h) * ulong(head_dim);

    uint d0 = lane + 0u;
    uint d1 = lane + 32u;
    uint d2 = lane + 64u;
    uint d3 = lane + 96u;
    float4 qv = float4(
        (d0 < head_dim) ? Q[q_base + d0] : 0.0f,
        (d1 < head_dim) ? Q[q_base + d1] : 0.0f,
        (d2 < head_dim) ? Q[q_base + d2] : 0.0f,
        (d3 < head_dim) ? Q[q_base + d3] : 0.0f
    );
    float4 acc = float4(0.0f);
    float m_cur = -3.4e38f;
    float l_cur = 0.0f;

    if ((pc.flags & 1u) == 0u) {
        const device half* KCh = (const device half*)KC;
        const device half* VCh = (const device half*)VC;
        for (uint t = sg; t < kv_len; t += 4u) {
            ulong kv_base = ulong(t * n_kv_heads + kvh) * ulong(head_dim);
            float4 kv = float4(
                (d0 < head_dim) ? float(KCh[kv_base + d0]) : 0.0f,
                (d1 < head_dim) ? float(KCh[kv_base + d1]) : 0.0f,
                (d2 < head_dim) ? float(KCh[kv_base + d2]) : 0.0f,
                (d3 < head_dim) ? float(KCh[kv_base + d3]) : 0.0f
            );
            float score = simd_sum(dot(qv, kv)) * pc.f0;
            float m_new = max(m_cur, score);
            float alpha = exp(m_cur - m_new);
            float p     = exp(score - m_new);
            float4 vv = float4(
                (d0 < head_dim) ? float(VCh[kv_base + d0]) : 0.0f,
                (d1 < head_dim) ? float(VCh[kv_base + d1]) : 0.0f,
                (d2 < head_dim) ? float(VCh[kv_base + d2]) : 0.0f,
                (d3 < head_dim) ? float(VCh[kv_base + d3]) : 0.0f
            );
            acc   = fma(vv, float4(p), acc * alpha);
            l_cur = l_cur * alpha + p;
            m_cur = m_new;
        }
    } else {
        const device char* KCi = (const device char*)KC;
        const device char* VCi = (const device char*)VC;
        for (uint t = sg; t < kv_len; t += 4u) {
            ulong sc_idx  = ulong(t) * ulong(n_kv_heads) + ulong(kvh);
            ulong kv_base = sc_idx * ulong(head_dim);
            float k_sc    = KS[sc_idx];
            float4 kv = float4(
                (d0 < head_dim) ? float(KCi[kv_base + d0]) : 0.0f,
                (d1 < head_dim) ? float(KCi[kv_base + d1]) : 0.0f,
                (d2 < head_dim) ? float(KCi[kv_base + d2]) : 0.0f,
                (d3 < head_dim) ? float(KCi[kv_base + d3]) : 0.0f
            ) * k_sc;
            float score = simd_sum(dot(qv, kv)) * pc.f0;
            float m_new = max(m_cur, score);
            float alpha = exp(m_cur - m_new);
            float p     = exp(score - m_new);
            float v_sc  = VS[sc_idx];
            float4 vv = float4(
                (d0 < head_dim) ? float(VCi[kv_base + d0]) : 0.0f,
                (d1 < head_dim) ? float(VCi[kv_base + d1]) : 0.0f,
                (d2 < head_dim) ? float(VCi[kv_base + d2]) : 0.0f,
                (d3 < head_dim) ? float(VCi[kv_base + d3]) : 0.0f
            ) * v_sc;
            acc   = fma(vv, float4(p), acc * alpha);
            l_cur = l_cur * alpha + p;
            m_cur = m_new;
        }
    }

    if (lane == 0u) {
        s_m[sg] = m_cur;
        s_l[sg] = l_cur;
    }
    if (d0 < head_dim) s_acc[sg * 128u + d0] = acc.x;
    if (d1 < head_dim) s_acc[sg * 128u + d1] = acc.y;
    if (d2 < head_dim) s_acc[sg * 128u + d2] = acc.z;
    if (d3 < head_dim) s_acc[sg * 128u + d3] = acc.w;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (lid < head_dim) {
        float g_max = -3.4e38f;
        for (uint w = 0u; w < 4u; ++w) {
            if (s_l[w] > 0.0f) g_max = max(g_max, s_m[w]);
        }
        float w0 = (s_l[0] > 0.0f) ? exp(s_m[0] - g_max) : 0.0f;
        float w1 = (s_l[1] > 0.0f) ? exp(s_m[1] - g_max) : 0.0f;
        float w2 = (s_l[2] > 0.0f) ? exp(s_m[2] - g_max) : 0.0f;
        float w3 = (s_l[3] > 0.0f) ? exp(s_m[3] - g_max) : 0.0f;
        float g_l = s_l[0] * w0 + s_l[1] * w1 + s_l[2] * w2 + s_l[3] * w3;
        float inv_l = (g_l > 0.0f) ? (1.0f / g_l) : 0.0f;
        float val = s_acc[0u * 128u + lid] * w0
                  + s_acc[1u * 128u + lid] * w1
                  + s_acc[2u * 128u + lid] * w2
                  + s_acc[3u * 128u + lid] * w3;
        OUT[q_base + lid] = val * inv_l;
    }
}

// Device argmax over [batch, n_cols] (gx = batch, local_size_x = 128)
kernel void nemotron_h_argmax(
    constant NemotronOpsParams& pc [[buffer(0)]],
    const device float* LOGITS     [[buffer(1)]],
    device uint*        OUT_ID     [[buffer(2)]],
    device float*       OUT_VAL    [[buffer(3)]],
    uint3 tgid                     [[threadgroup_position_in_grid]],
    uint  lid                      [[thread_index_in_threadgroup]],
    uint  sg                       [[simdgroup_index_in_threadgroup]],
    uint  lane                     [[thread_index_in_simdgroup]])
{
    threadgroup float s_val[4];
    threadgroup uint  s_idx[4];

    uint n_cols = pc.p0;
    uint batch  = max(1u, pc.p1);
    uint b      = tgid.x;
    if (b >= batch || n_cols == 0u) return;
    ulong base  = ulong(b) * ulong(n_cols);

    float best_v = -3.4e38f;
    uint  best_i = 0u;
    for (uint i = lid; i < n_cols; i += 128u) {
        float v = LOGITS[base + i];
        if (v > best_v) {
            best_v = v;
            best_i = i;
        }
    }

    float sg_max = simd_max(best_v);
    uint cand_i = (best_v == sg_max) ? best_i : 0xFFFFFFFFu;
    uint sg_idx = simd_min(cand_i);
    if (lane == 0u) {
        s_val[sg] = sg_max;
        s_idx[sg] = sg_idx;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (lid == 0u) {
        float fv = s_val[0];
        uint  fi = s_idx[0];
        for (uint w = 1u; w < 4u; ++w) {
            if (s_val[w] > fv || (s_val[w] == fv && s_idx[w] < fi)) {
                fv = s_val[w];
                fi = s_idx[w];
            }
        }
        OUT_ID[b]  = fi;
        OUT_VAL[b] = fv;
    }
}
