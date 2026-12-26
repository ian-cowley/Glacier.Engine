// Apple Silicon Metal 4 Nemotron-H Mamba-2 SSM Kernels (Wave32 / 128 threads/TG).
// Port of shaders/nemotron_h_mamba2.comp:
//   - nemotron_h_conv1d_silu:   causal k=4 depthwise conv1d + bias + SiLU + rolling conv_state update (0 B TG mem)
//   - nemotron_h_ssm_scan_gate: scalar-dA recurrent scan + D*x skip + * silu(z), 1 TG per d_inner (16 B TG mem)
//   - nemotron_h_group_rmsnorm: grouped RMSNorm over n_group groups of group_size (16 B TG mem)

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
