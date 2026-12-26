// Apple Silicon Metal Compute Kernel: Gemma 4 Direct PLE (PleMode::DirectToken) Gate + RMSNorm + Residual Inject
// Matches SPEC.md §3.5 step 7 & Gemma2CpuBackend.cs:180-195:
//   Mode 0 (Combine PLE & GeLU Gate):
//     proj_norm = RMSNorm(proj_ple, per_layer_proj_norm)   [proj_ple already scaled by 1/sqrt(d_model) or flags bit 1 scales it]
//     ple = has_tok_ple ? ((tok_ple + proj_norm) * rsqrt(2)) : proj_norm
//     gated_out = gelu(inp_gate_out) * ple
//     Dispatch: threadgroups = (batch, 1, 1), threadsPerThreadgroup = (256, 1, 1)
//
//   Mode 1 (Post-Norm + Residual Inject + Optional layer_output_scale):
//     normed = RMSNorm(proj_out, post_norm)
//     x = (x + normed) * layer_output_scale
//     Dispatch: threadgroups = (batch, 1, 1), threadsPerThreadgroup = (256, 1, 1)
//
// Threadgroup memory audit:
//   sRed[8] float = 32 bytes (<= 32,768 bytes Apple Silicon cap).

#include <metal_stdlib>
#include <metal_simdgroup>
using namespace metal;

struct PleDirectInjectParams {
    uint  mode;               // 0 = combine+gate [ple_dim], 1 = post_norm+residual+scale [d_model]
    uint  dim;                // ple_dim (mode 0) or d_model (mode 1)
    uint  batch;
    uint  flags;              // mode0: bit0=has_tok_ple, bit1=scale proj_ple by inv_sqrt_dmodel; mode1: bit0=apply layer_output_scale
    float eps;                // 1e-6f
    float inv_sqrt_dmodel;    // 1.0f / sqrt(d_model)
    float layer_output_scale; // scalar multiplier when mode1 flags bit 0 is set (default 1.0f)
    uint  _pad;
};

constant uint kPleDirectTgBytes = 8u * sizeof(float);
static_assert(kPleDirectTgBytes == 32u && kPleDirectTgBytes <= 32768u,
              "ple_direct_inject exceeds 32 KiB threadgroup cap");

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

inline float gelu_tanh_clamped(float g) {
    float z = -1.5957691216f * g * (1.0f + 0.044715f * g * g);
    if (z > 15.0f) return 0.0f;
    if (z < -15.0f) return g;
    return g / (1.0f + exp(z));
}

kernel void ple_direct_inject(
    constant PleDirectInjectParams& pc       [[buffer(0)]],
    const device float*             buf_a    [[buffer(1)]], // mode0: proj_ple[B, dim]    | mode1: proj_out[B, dim]
    const device float*             buf_b    [[buffer(2)]], // mode0: tok_ple[B, dim]     | mode1: post_norm[dim]
    const device float*             buf_c    [[buffer(3)]], // mode0: proj_norm[dim]      | mode1: dummy
    const device float*             buf_d    [[buffer(4)]], // mode0: inp_gate_out[B,dim] | mode1: dummy
    device float*                   buf_out  [[buffer(5)]], // mode0: gated_out[B, dim]   | mode1: x_inout[B, dim]
    uint3 tgid                               [[threadgroup_position_in_grid]],
    uint  t                                  [[thread_index_in_threadgroup]],
    uint  sg                                 [[simdgroup_index_in_threadgroup]],
    uint  lane                               [[thread_index_in_simdgroup]])
{
    threadgroup float sRed[8]; // 32 bytes

    uint b = tgid.x;
    if (b >= pc.batch || pc.dim == 0u) return;

    uint  D    = pc.dim;
    ulong base = ulong(b) * ulong(D);

    if (pc.mode == 0u) {
        bool has_tok   = (pc.flags & 1u) != 0u;
        bool pre_scale = (pc.flags & 2u) != 0u;
        float ps = pre_scale ? pc.inv_sqrt_dmodel : 1.0f;

        float ss = 0.0f;
        for (uint i = t; i < D; i += 256u) {
            float v = buf_a[base + i] * ps;
            ss += v * v;
        }
        float inv = rsqrt(wg_sum(ss, t, sg, lane, sRed) / float(D) + pc.eps);
        const float inv_sqrt2 = 0.7071067811865475f;

        for (uint i = t; i < D; i += 256u) {
            float pn  = (buf_a[base + i] * ps) * inv * buf_c[i];
            float ple = has_tok ? ((buf_b[base + i] + pn) * inv_sqrt2) : pn;
            float g   = gelu_tanh_clamped(buf_d[base + i]);
            buf_out[base + i] = g * ple;
        }
    } else if (pc.mode == 1u) {
        bool skip_norm = (pc.flags & 2u) != 0u;
        float inv = 1.0f;
        if (!skip_norm) {
            float ss = 0.0f;
            for (uint i = t; i < D; i += 256u) {
                float v = buf_a[base + i];
                ss += v * v;
            }
            inv = rsqrt(wg_sum(ss, t, sg, lane, sRed) / float(D) + pc.eps);
        }
        float out_scale = ((pc.flags & 1u) != 0u) ? pc.layer_output_scale : 1.0f;

        for (uint i = t; i < D; i += 256u) {
            float normed = skip_norm ? buf_a[base + i] : (buf_a[base + i] * inv * buf_b[i]);
            buf_out[base + i] = (buf_out[base + i] + normed) * out_scale;
        }
    } else if (pc.mode == 2u) {
        // Mode 2: Precomputed ple_all[batch, n_layers, ple_dim] * gelu_tanh(inp_gate[batch, ple_dim])
        //   flags = layer_idx, _pad = n_layers, buf_b = ple_all, buf_d = inp_gate, buf_out = gate_out
        uint layer    = pc.flags;
        uint n_layers = pc._pad;
        ulong ple_base = (ulong(b) * ulong(n_layers) + ulong(layer)) * ulong(D);
        for (uint i = t; i < D; i += 256u) {
            buf_out[base + i] = gelu_tanh_clamped(buf_d[base + i]) * buf_b[ple_base + i];
        }
    } else {
        // Mode 3: Batched Direct PLE prep across [batch * n_layers, ple_dim]
        //   tgid.x = bl in [0 .. batch * n_layers - 1]
        //   flags bit 0 = has_tok_ple, flags bit 1 = has_proj_norm
        //   buf_a = proj_ple [batch * n_layers, ple_dim] (in-place allowed when buf_out == buf_a)
        //   buf_b = tok_ple  [batch * n_layers, ple_dim] (already scaled by sqrt(ple_dim) * scale)
        //   buf_c = per_layer_proj_norm [ple_dim]
        //   buf_out = ple_all [batch * n_layers, ple_dim]
        bool has_tok  = (pc.flags & 1u) != 0u;
        bool has_norm = (pc.flags & 2u) != 0u;
        float ps = pc.inv_sqrt_dmodel;

        float inv = 1.0f;
        if (has_norm) {
            float ss = 0.0f;
            for (uint i = t; i < D; i += 256u) {
                float v = buf_a[base + i] * ps;
                ss += v * v;
            }
            inv = rsqrt(wg_sum(ss, t, sg, lane, sRed) / float(D) + pc.eps);
        }
        const float inv_sqrt2 = 0.7071067811865475f;
        for (uint i = t; i < D; i += 256u) {
            float pn = buf_a[base + i] * ps;
            if (has_norm) pn = pn * inv * buf_c[i];
            buf_out[base + i] = has_tok ? ((buf_b[base + i] + pn) * inv_sqrt2) : pn;
        }
    }
}
