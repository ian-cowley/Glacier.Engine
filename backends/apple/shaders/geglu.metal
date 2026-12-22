// Apple Silicon Metal Compute Kernel: Gemma 4 GeLU-GLU Activation
// Exact clamped GeLU-tanh formula matching QuantKernels.Ops.cs & strix::avx512 / strix::neon:
//   z = -1.5957691216f * g * (1.0f + 0.044715f * g * g)
//   gelu(g) = (z > 15.0f) ? 0.0f : ((z < -15.0f) ? g : (g / (1.0f + exp(z))))
//   out = gelu(gate) * up
//
// Supports both split (mode=0: gate[n], up[n] -> dst[n]) and fused MoE (mode=1: fused[topK, 2*n] -> dst[topK, n]).
// Threadgroup memory audit: 0 bytes (<= 32,768 bytes Apple Silicon cap).
// Dispatch: threads = (total_elems, 1, 1), threadsPerThreadgroup = (256, 1, 1).

#include <metal_stdlib>
using namespace metal;

struct GegluParams {
    uint dim;    // per-slot FFN width (ffn_dim or moe_ffn)
    uint batch;  // 1 or top_k * B
    uint mode;   // 0 = split (gate, up -> dst), 1 = fused interleaved [batch, 2 * dim] -> [batch, dim]
    uint _pad;
};

inline float gelu_tanh_clamped(float g) {
    float z = -1.5957691216f * g * (1.0f + 0.044715f * g * g);
    if (z > 15.0f) return 0.0f;
    if (z < -15.0f) return g;
    return g / (1.0f + exp(z));
}

kernel void geglu(
    constant GegluParams& pc   [[buffer(0)]],
    const device float*   gate [[buffer(1)]], // mode0: gate[batch*dim], mode1: fused[batch, 2*dim]
    const device float*   up   [[buffer(2)]], // mode0: up[batch*dim],   mode1: dummy
    device float*         dst  [[buffer(3)]], // [batch*dim]
    uint gid                   [[thread_position_in_grid]])
{
    uint total = pc.dim * pc.batch;
    if (gid >= total) return;

    float g = 0.0f;
    float u = 0.0f;
    if (pc.mode == 0u) {
        g = gate[gid];
        u = up[gid];
    } else {
        uint slot = gid / pc.dim;
        uint j    = gid - slot * pc.dim;
        uint base = slot * 2u * pc.dim;
        g = gate[base + j];
        u = gate[base + pc.dim + j];
    }
    dst[gid] = gelu_tanh_clamped(g) * u;
}
