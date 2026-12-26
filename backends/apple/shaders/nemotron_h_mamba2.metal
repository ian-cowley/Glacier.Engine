// Apple Silicon Metal 4 Nemotron-H Mamba-2 SSM Kernels (Wave32 / 128 threads/TG).
// Port of shaders/nemotron_h_mamba2.comp + Chunk-Parallel Speculative State-Rollback Verification:
//   - nemotron_h_conv1d_silu:        causal k=4 depthwise conv1d + bias + SiLU + rolling conv_state update (0 B TG mem)
//   - nemotron_h_ssm_scan_gate:      scalar-dA recurrent scan + D*x skip + * silu(z), 1 TG per d_inner (16 B TG mem)
//   - nemotron_h_group_rmsnorm:      grouped RMSNorm over n_group groups of group_size (16 B TG mem)
//   - nemotron_h_conv1d_silu_verify: read-only conv1d over K verify tokens + compact xbc capture (0 B TG mem)
//   - nemotron_h_ssm_scan_gate_verify: read-only K-step SSM scan + compact (dA, x*dt, B) capture (16 B TG mem)
//   - nemotron_h_mamba2_commit_conv: O(1) conv_state commit for accepted path length n_accept (0 B TG mem)
//   - nemotron_h_mamba2_commit_ssm:  chunk-parallel single-pass ssm_state commit for n_accept <= 16 (128 B TG mem)

#include <metal_stdlib>
#include <metal_simdgroup>
using namespace metal;

struct NemotronMamba2Params {
    uint  batch;
    uint  p0;
    uint  p1;
    uint  p2;
    uint  p3;
    uint  p4;
    float eps;
    uint  _pad;
};

constant uint kMamba2TgBytes = 4u * sizeof(float);
static_assert(kMamba2TgBytes == 16u && kMamba2TgBytes <= 32768u,
              "nemotron_h_mamba2 exceeds 32 KiB threadgroup cap");

constant uint kMamba2VerifyMaxTokens = 16u;
constant uint kMamba2CommitSsmTgBytes = 2u * kMamba2VerifyMaxTokens * sizeof(float);
static_assert(kMamba2CommitSsmTgBytes == 128u && kMamba2CommitSsmTgBytes <= 32768u,
              "nemotron_h_mamba2_commit_ssm exceeds 32 KiB threadgroup cap");

struct NemotronMamba2CommitParams {
    uint n_accept;      // 0..kMamba2VerifyMaxTokens
    uint p0;            // conv_dim (commit_conv) or d_inner (commit_ssm)
    uint p1;            // n_head (commit_ssm)
    uint p2;            // d_state (commit_ssm)
    uint p3;            // n_group (commit_ssm)
    uint _pad0;
    uint _pad1;
    uint _pad2;
    uint path_idx[16];  // accepted step indices into verify capture buffers
};

inline float m2_silu(float x) {
    return x / (1.0f + exp(-x));
}

inline float m2_softplus(float x) {
    return (x > 20.0f) ? x : log(1.0f + exp(x));
}

kernel void nemotron_h_conv1d_silu(
    constant NemotronMamba2Params& pc [[buffer(0)]],
    const device float* ZX            [[buffer(1)]],
    device float*       CS            [[buffer(2)]],
    const device float* CW            [[buffer(3)]],
    const device float* CB            [[buffer(4)]],
    device float*       COUT          [[buffer(5)]],
    uint3 tgid                        [[threadgroup_position_in_grid]],
    uint  lid                         [[thread_index_in_threadgroup]])
{
    uint conv_dim    = pc.p0;
    uint in_proj_dim = pc.p1;
    uint xbc_off     = pc.p2;
    uint ch = tgid.x * 128u + lid;
    if (ch >= conv_dim) return;

    float h0 = CS[0u * conv_dim + ch];
    float h1 = CS[1u * conv_dim + ch];
    float h2 = CS[2u * conv_dim + ch];

    uint woff = ch * 4u;
    float w0   = CW[woff + 0u];
    float w1   = CW[woff + 1u];
    float w2   = CW[woff + 2u];
    float w3   = CW[woff + 3u];
    float bias = CB[ch];

    for (uint b = 0u; b < pc.batch; ++b) {
        float cur = ZX[ulong(b) * ulong(in_proj_dim) + ulong(xbc_off + ch)];
        float acc = fma(h0, w0, fma(h1, w1, fma(h2, w2, fma(cur, w3, bias))));
        COUT[ulong(b) * ulong(conv_dim) + ulong(ch)] = m2_silu(acc);
        h0 = h1;
        h1 = h2;
        h2 = cur;
    }

    CS[0u * conv_dim + ch] = h0;
    CS[1u * conv_dim + ch] = h1;
    CS[2u * conv_dim + ch] = h2;
}

kernel void nemotron_h_ssm_scan_gate(
    constant NemotronMamba2Params& pc [[buffer(0)]],
    const device float* COUT          [[buffer(1)]],
    const device float* ZX            [[buffer(2)]],
    device float*       ST            [[buffer(3)]],
    const device float* A             [[buffer(4)]],
    const device float* D             [[buffer(5)]],
    const device float* DTB           [[buffer(6)]],
    device float*       YBUF          [[buffer(7)]],
    uint3 tgid                        [[threadgroup_position_in_grid]],
    uint  lid                         [[thread_index_in_threadgroup]],
    uint  sg                          [[simdgroup_index_in_threadgroup]],
    uint  lane                        [[thread_index_in_simdgroup]])
{
    threadgroup float s_wave[4];

    uint d_inner     = pc.p0;
    uint n_head      = pc.p1;
    uint d_state     = pc.p2;
    uint n_group     = pc.p3;
    uint in_proj_dim = pc.p4;
    uint ii = tgid.x;
    if (ii >= d_inner) return;

    uint head_dim = d_inner / n_head;
    uint h        = ii / head_dim;
    uint g        = h / (n_head / n_group);
    uint conv_dim = d_inner + 2u * n_group * d_state;
    uint dt_off   = 2u * d_inner + 2u * n_group * d_state;

    float a_h   = A[h];
    float d_h   = D[h];
    float dtb_h = DTB[h];
    ulong st_idx = ulong(ii) * ulong(d_state) + ulong(lid);
    float s = (lid < d_state) ? ST[st_idx] : 0.0f;

    for (uint b = 0u; b < pc.batch; ++b) {
        ulong zx_b = ulong(b) * ulong(in_proj_dim);
        float dt_in = ZX[zx_b + ulong(dt_off + h)] + dtb_h;
        float dt_v  = m2_softplus(dt_in);
        float dA    = exp(dt_v * a_h);
        ulong cb    = ulong(b) * ulong(conv_dim);
        float x_v   = COUT[cb + ulong(ii)];

        float y_part = 0.0f;
        if (lid < d_state) {
            float B_v = COUT[cb + ulong(d_inner + g * d_state + lid)];
            float C_v = COUT[cb + ulong(d_inner + n_group * d_state + g * d_state + lid)];
            s = fma(x_v * dt_v, B_v, dA * s);
            y_part = s * C_v;
        }

        float wsum = simd_sum(y_part);
        if (lane == 0u) s_wave[sg] = wsum;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (lid == 0u) {
            float y_val = s_wave[0] + s_wave[1] + s_wave[2] + s_wave[3] + x_v * d_h;
            float z_v   = ZX[zx_b + ulong(ii)];
            YBUF[ulong(b) * ulong(d_inner) + ulong(ii)] = y_val * m2_silu(z_v);
        }
        if (pc.batch > 1u) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (lid < d_state) {
        ST[st_idx] = s;
    }
}

kernel void nemotron_h_group_rmsnorm(
    constant NemotronMamba2Params& pc [[buffer(0)]],
    const device float* X             [[buffer(1)]],
    const device float* W             [[buffer(2)]],
    device float*       Y             [[buffer(3)]],
    uint3 tgid                        [[threadgroup_position_in_grid]],
    uint  lid                         [[thread_index_in_threadgroup]],
    uint  sg                          [[simdgroup_index_in_threadgroup]],
    uint  lane                        [[thread_index_in_simdgroup]])
{
    threadgroup float s_wave[4];

    uint n_group    = pc.p0;
    uint group_size = pc.p1;
    uint wg_idx     = tgid.x;
    uint b          = wg_idx / n_group;
    uint g          = wg_idx - b * n_group;
    if (b >= pc.batch) return;

    uint  g_off = g * group_size;
    ulong x_off = ulong(b) * ulong(n_group * group_size) + ulong(g_off);

    float ss = 0.0f;
    for (uint i = lid; i < group_size; i += 128u) {
        float v = X[x_off + i];
        ss = fma(v, v, ss);
    }
    float wsum = simd_sum(ss);
    if (lane == 0u) s_wave[sg] = wsum;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float total_ss = s_wave[0] + s_wave[1] + s_wave[2] + s_wave[3];
    float inv_rms  = rsqrt(total_ss / float(group_size) + pc.eps);

    for (uint i = lid; i < group_size; i += 128u) {
        Y[x_off + i] = X[x_off + i] * inv_rms * W[g_off + i];
    }
}

// ============================================================================
// Speculative Mamba-2 State-Rollback Verification & Chunk-Parallel Commit
// ============================================================================
// Persistent CS [3, conv_dim] and ST [d_inner, d_state] remain 100% READ-ONLY
// during speculative verification. Only compact per-step transition tuples
// (VER_CONV, VER_DA, VER_XDT, VER_B) are recorded (~45x smaller than K full SSM
// state snapshots), so rollback (n_accept == 0) is zero-copy and commit(n_accept)
// updates persistent state in a single bit-exact FMA pass.

kernel void nemotron_h_conv1d_silu_verify(
    constant NemotronMamba2Params& pc [[buffer(0)]],
    const device float* ZX            [[buffer(1)]],
    const device float* CS            [[buffer(2)]],
    const device float* CW            [[buffer(3)]],
    const device float* CB            [[buffer(4)]],
    device float*       COUT          [[buffer(5)]],
    device float*       VER_CONV      [[buffer(6)]],
    uint3 tgid                        [[threadgroup_position_in_grid]],
    uint  lid                         [[thread_index_in_threadgroup]])
{
    uint conv_dim    = pc.p0;
    uint in_proj_dim = pc.p1;
    uint xbc_off     = pc.p2;
    uint ch = tgid.x * 128u + lid;
    if (ch >= conv_dim) return;

    float h0 = CS[0u * conv_dim + ch];
    float h1 = CS[1u * conv_dim + ch];
    float h2 = CS[2u * conv_dim + ch];

    uint woff = ch * 4u;
    float w0   = CW[woff + 0u];
    float w1   = CW[woff + 1u];
    float w2   = CW[woff + 2u];
    float w3   = CW[woff + 3u];
    float bias = CB[ch];

    uint n_steps = min(pc.batch, kMamba2VerifyMaxTokens);
    for (uint b = 0u; b < n_steps; ++b) {
        float cur = ZX[ulong(b) * ulong(in_proj_dim) + ulong(xbc_off + ch)];
        VER_CONV[ulong(b) * ulong(conv_dim) + ulong(ch)] = cur;
        float acc = fma(h0, w0, fma(h1, w1, fma(h2, w2, fma(cur, w3, bias))));
        COUT[ulong(b) * ulong(conv_dim) + ulong(ch)] = m2_silu(acc);
        h0 = h1;
        h1 = h2;
        h2 = cur;
    }
}

kernel void nemotron_h_ssm_scan_gate_verify(
    constant NemotronMamba2Params& pc [[buffer(0)]],
    const device float* COUT          [[buffer(1)]],
    const device float* ZX            [[buffer(2)]],
    const device float* ST            [[buffer(3)]],
    const device float* A             [[buffer(4)]],
    const device float* D             [[buffer(5)]],
    const device float* DTB           [[buffer(6)]],
    device float*       YBUF          [[buffer(7)]],
    device float*       VER_DA        [[buffer(8)]],
    device float*       VER_XDT       [[buffer(9)]],
    device float*       VER_B         [[buffer(10)]],
    uint3 tgid                        [[threadgroup_position_in_grid]],
    uint  lid                         [[thread_index_in_threadgroup]],
    uint  sg                          [[simdgroup_index_in_threadgroup]],
    uint  lane                        [[thread_index_in_simdgroup]])
{
    threadgroup float s_wave[4];

    uint d_inner     = pc.p0;
    uint n_head      = pc.p1;
    uint d_state     = pc.p2;
    uint n_group     = pc.p3;
    uint in_proj_dim = pc.p4;
    uint ii = tgid.x;
    if (ii >= d_inner) return;

    uint head_dim           = d_inner / n_head;
    uint heads_per_group    = n_head / n_group;
    uint channels_per_group = head_dim * heads_per_group;
    uint h        = ii / head_dim;
    uint g        = h / heads_per_group;
    uint conv_dim = d_inner + 2u * n_group * d_state;
    uint dt_off   = 2u * d_inner + 2u * n_group * d_state;

    bool is_head_leader  = (ii == h * head_dim);
    bool is_group_leader = (ii == g * channels_per_group);

    float a_h   = A[h];
    float d_h   = D[h];
    float dtb_h = DTB[h];
    ulong st_idx = ulong(ii) * ulong(d_state) + ulong(lid);
    float s = (lid < d_state) ? ST[st_idx] : 0.0f;

    uint n_steps = min(pc.batch, kMamba2VerifyMaxTokens);
    for (uint b = 0u; b < n_steps; ++b) {
        ulong zx_b  = ulong(b) * ulong(in_proj_dim);
        float dt_in = ZX[zx_b + ulong(dt_off + h)] + dtb_h;
        float dt_v  = m2_softplus(dt_in);
        float dA    = exp(dt_v * a_h);
        ulong cb    = ulong(b) * ulong(conv_dim);
        float x_v   = COUT[cb + ulong(ii)];
        float x_dt  = x_v * dt_v;

        if (lid == 0u) {
            if (is_head_leader) {
                VER_DA[ulong(b) * ulong(n_head) + ulong(h)] = dA;
            }
            VER_XDT[ulong(b) * ulong(d_inner) + ulong(ii)] = x_dt;
        }

        float y_part = 0.0f;
        if (lid < d_state) {
            float B_v = COUT[cb + ulong(d_inner + g * d_state + lid)];
            float C_v = COUT[cb + ulong(d_inner + n_group * d_state + g * d_state + lid)];
            if (is_group_leader) {
                VER_B[(ulong(b) * ulong(n_group) + ulong(g)) * ulong(d_state) + ulong(lid)] = B_v;
            }
            s = fma(x_dt, B_v, dA * s);
            y_part = s * C_v;
        }

        float wsum = simd_sum(y_part);
        if (lane == 0u) s_wave[sg] = wsum;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (lid == 0u) {
            float y_val = s_wave[0] + s_wave[1] + s_wave[2] + s_wave[3] + x_v * d_h;
            float z_v   = ZX[zx_b + ulong(ii)];
            YBUF[ulong(b) * ulong(d_inner) + ulong(ii)] = y_val * m2_silu(z_v);
        }
        if (n_steps > 1u) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    // Persistent ST is intentionally NOT written until commit_ssm!
}

kernel void nemotron_h_mamba2_commit_conv(
    constant NemotronMamba2CommitParams& pc [[buffer(0)]],
    device float*                        CS [[buffer(1)]],
    const device float*                  VER_CONV [[buffer(2)]],
    uint3 tgid                              [[threadgroup_position_in_grid]],
    uint  lid                               [[thread_index_in_threadgroup]])
{
    uint n_accept = min(pc.n_accept, kMamba2VerifyMaxTokens);
    uint conv_dim = pc.p0;
    uint ch = tgid.x * 128u + lid;
    if (n_accept == 0u || ch >= conv_dim) return;

    float h1 = CS[1u * conv_dim + ch];
    float h2 = CS[2u * conv_dim + ch];

    float n0 = (n_accept >= 3u)
        ? VER_CONV[ulong(pc.path_idx[n_accept - 3u]) * ulong(conv_dim) + ulong(ch)]
        : ((n_accept == 2u) ? h2 : h1);
    float n1 = (n_accept >= 2u)
        ? VER_CONV[ulong(pc.path_idx[n_accept - 2u]) * ulong(conv_dim) + ulong(ch)]
        : h2;
    float n2 = VER_CONV[ulong(pc.path_idx[n_accept - 1u]) * ulong(conv_dim) + ulong(ch)];

    CS[0u * conv_dim + ch] = n0;
    CS[1u * conv_dim + ch] = n1;
    CS[2u * conv_dim + ch] = n2;
}

kernel void nemotron_h_mamba2_commit_ssm(
    constant NemotronMamba2CommitParams& pc [[buffer(0)]],
    device float*                        ST [[buffer(1)]],
    const device float*                  VER_DA  [[buffer(2)]],
    const device float*                  VER_XDT [[buffer(3)]],
    const device float*                  VER_B   [[buffer(4)]],
    uint3 tgid                              [[threadgroup_position_in_grid]],
    uint  lid                               [[thread_index_in_threadgroup]])
{
    threadgroup float s_da[kMamba2VerifyMaxTokens];
    threadgroup float s_xdt[kMamba2VerifyMaxTokens];

    uint n_accept = min(pc.n_accept, kMamba2VerifyMaxTokens);
    uint d_inner  = pc.p0;
    uint n_head   = pc.p1;
    uint d_state  = pc.p2;
    uint n_group  = pc.p3;
    uint ii = tgid.x;
    if (n_accept == 0u || ii >= d_inner) return;

    uint head_dim = d_inner / n_head;
    uint h = ii / head_dim;
    uint g = h / (n_head / n_group);

    if (lid < n_accept) {
        uint b = pc.path_idx[lid];
        s_da[lid]  = VER_DA[ulong(b) * ulong(n_head) + ulong(h)];
        s_xdt[lid] = VER_XDT[ulong(b) * ulong(d_inner) + ulong(ii)];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (lid < d_state) {
        ulong st_idx = ulong(ii) * ulong(d_state) + ulong(lid);
        float s = ST[st_idx];
        for (uint step = 0u; step < n_accept; ++step) {
            uint b = pc.path_idx[step];
            float B_v = VER_B[(ulong(b) * ulong(n_group) + ulong(g)) * ulong(d_state) + ulong(lid)];
            s = fma(s_xdt[step], B_v, s_da[step] * s);
        }
        ST[st_idx] = s;
    }
}
