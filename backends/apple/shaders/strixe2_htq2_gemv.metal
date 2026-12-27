// Apple Silicon Metal 4 Compute Kernels: STRIXE2 SoA HTQ2 (2.25 bpw) + Orthonormal WHT-64
// Matches frozen v1 contract (htq2_format.h, shaders/htq2_moe_swiglu.comp, shaders/htq2_moe_down.comp):
//   - Lloyd-Max optimal 4-level N(0,1) codebook: {-1.5104176, -0.4527800, +0.4527800, +1.5104176}
//   - SoA layout per matrix [N, K] (K % 64 == 0):
//       W_q2: [N * (K / 4)] bytes (4 x 2-bit LSB-first codes/byte)
//       W_sc: [N * (K / 64)] FP16 scales
//   - Expert layout in STRIXE2:
//       [gate_q2, gate_sc] | [up_q2, up_sc] | [down_q2, down_sc]
//
// Threadgroup memory audit:
//   ALL 4 kernels use 0 bytes of threadgroup memory (pure Wave32 simdgroup registers <= 32 KiB cap).

#include <metal_stdlib>
#include <metal_simdgroup>
using namespace metal;

inline float htq2_val(uint c) {
    float mag = ((c == 1u) || (c == 2u)) ? 0.4527800f : 1.5104176f;
    return ((c & 2u) != 0u) ? mag : -mag;
}

inline float4 htq2_lut4(uint bval) {
    return float4(
        htq2_val(bval & 3u),
        htq2_val((bval >> 2u) & 3u),
        htq2_val((bval >> 4u) & 3u),
        htq2_val((bval >> 6u) & 3u)
    );
}

inline float htq2_swiglu(float g_tot, float u_tot, float limit) {
    float gc = min(g_tot, limit);
    float uc = clamp(u_tot, -limit, limit);
    return (gc / (1.0f + exp(-gc))) * uc;
}

// ----------------------------------------------------------------------------
// 1. Orthonormal 64-point Walsh-Hadamard Transform: Y = (1/8) * H_64 * X
//    In-place safe (Y may alias X). 0 B threadgroup memory (pure simd_shuffle_xor).
//    Dispatch: threadgroups = (dim / 64, batch, 1), threadsPerThreadgroup = (32, 1, 1).
// ----------------------------------------------------------------------------
struct Wht64Params {
    uint dim;   // multiple of 64
    uint batch;
    uint _pad0;
    uint _pad1;
};

kernel void wht64_transform_f32(
    constant Wht64Params& pc [[buffer(0)]],
    const device float*   X  [[buffer(1)]],
    device float*         Y  [[buffer(2)]],
    uint3 tgid               [[threadgroup_position_in_grid]],
    uint  lane               [[thread_index_in_simdgroup]])
{
    uint blk = tgid.x;
    uint b   = tgid.y;
    if (b >= pc.batch || blk * 64u >= pc.dim) return;

    ulong base = ulong(b) * ulong(pc.dim) + ulong(blk) * 64ul;
    float v0 = X[base + lane];
    float v1 = X[base + lane + 32u];

    // 5 intra-half butterfly stages (len = 1, 2, 4, 8, 16) via Wave32 hardware shuffle
    #pragma unroll
    for (uint stride = 1u; stride <= 16u; stride <<= 1u) {
        float p0 = simd_shuffle_xor(v0, ushort(stride));
        float p1 = simd_shuffle_xor(v1, ushort(stride));
        bool is_lo = (lane & stride) == 0u;
        v0 = is_lo ? (v0 + p0) : (p0 - v0);
        v1 = is_lo ? (v1 + p1) : (p1 - v1);
    }

    // Final stage (len = 32) + orthonormal 1/sqrt(64) = 0.125 scale
    Y[base + lane]       = (v0 + v1) * 0.125f;
    Y[base + lane + 32u] = (v0 - v1) * 0.125f;
}

// ----------------------------------------------------------------------------
// 2. Zero-Dequant STRIXE2 SoA HTQ2 (2.25 bpw) Matrix-Vector / Small-Batch GEMV
//    Computes Y[B, N] = X_rot[B, K] * W_htq2^T[N, K] (K % 64 == 0).
//    flags bit 0: accumulate (+=).
//    0 B threadgroup memory. 4 rows/TG (4 simdgroups x 32 lanes).
//    Dispatch: threadgroups = ((N + 3) / 4, 1, B), threadsPerThreadgroup = (128, 1, 1).
// ----------------------------------------------------------------------------
struct Strixe2GemvParams {
    uint K;     // multiple of 64
    uint N;
    uint B;
    uint flags; // bit 0: accumulate (+=)
};

kernel void strixe2_htq2_gemv(
    constant Strixe2GemvParams& pc   [[buffer(0)]],
    const device uint2*         W_q2 [[buffer(1)]], // [N, K/32] uint2 (64b = 32 codes)
    const device half*          W_sc [[buffer(2)]], // [N, K/64] FP16 scales
    const device float4*        X    [[buffer(3)]], // [B, K/4] WHT-64 rotated F32
    device float*               Y    [[buffer(4)]], // [B, N]
    uint3 tgid                       [[threadgroup_position_in_grid]],
    uint  sg                         [[simdgroup_index_in_threadgroup]],
    uint  lane                       [[thread_index_in_simdgroup]])
{
    uint n  = tgid.x * 4u + sg;
    uint bi = tgid.z;
    if (n >= pc.N || bi >= pc.B || (pc.K & 63u) != 0u) return;

    uint n_u2 = pc.K >> 5u; // K / 32
    uint nb   = pc.K >> 6u; // K / 64
    uint k4   = pc.K >> 2u; // K / 4

    const device uint2*  wq = W_q2 + ulong(n) * ulong(n_u2);
    const device half*   ws = W_sc + ulong(n) * ulong(nb);
    const device float4* xb = X    + ulong(bi) * ulong(k4);

    float acc = 0.0f;
    for (uint u = lane; u < n_u2; u += 32u) {
        uint2 pk = wq[u];
        float sc = float(ws[u >> 1u]);
        uint x_off = u * 8u;
        float s = 0.0f;
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
            s += dot(htq2_lut4((pk.x >> (j * 8u)) & 0xFFu), xb[x_off + j]);
        }
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
            s += dot(htq2_lut4((pk.y >> (j * 8u)) & 0xFFu), xb[x_off + 4u + j]);
        }
        acc += sc * s;
    }

    float tot = simd_sum(acc);
    if (lane == 0u) {
        ulong yi = ulong(bi) * ulong(pc.N) + ulong(n);
        if ((pc.flags & 1u) != 0u) Y[yi] += tot;
        else Y[yi] = tot;
    }
}

// ----------------------------------------------------------------------------
// 3. Fused STRIXE2 SoA HTQ2 MoE Gate + Up + Clamped SwiGLU (Wave32, 0 B TG)
//    Matches shaders/htq2_moe_swiglu.comp & StrixExpertGroup (28 uints / group).
//    Dispatch: threadgroups = ((N + 3) / 4, num_groups, 1), threadsPerThreadgroup = (128, 1, 1).
// ----------------------------------------------------------------------------
struct Strixe2MoeSwigluParams {
    ulong expert_stride;
    uint  K;            // d_model (multiple of 64)
    uint  N;            // inter_dim
    uint  num_groups;
    float swiglu_limit; // e.g. 10.0f
};

kernel void strixe2_htq2_moe_swiglu(
    constant Strixe2MoeSwigluParams& pc        [[buffer(0)]],
    const device uchar*              W_experts [[buffer(1)]],
    const device float4*             X_rot     [[buffer(2)]], // [B, K/4] WHT-64 rotated
    const device uint*               Groups    [[buffer(3)]], // StrixExpertGroup[num_groups]
    device float*                    Out       [[buffer(4)]], // [B * topk, N]
    uint3 tgid                                 [[threadgroup_position_in_grid]],
    uint  sg                                   [[simdgroup_index_in_threadgroup]],
    uint  lane                                 [[thread_index_in_simdgroup]])
{
    uint grp_idx = tgid.y;
    if (grp_idx >= pc.num_groups) return;

    uint n = tgid.x * 4u + sg;
    if (n >= pc.N) return;

    uint gbase  = grp_idx * 28u;
    uint exp_id = Groups[gbase + 0u];
    uint cnt    = min(Groups[gbase + 1u], 8u);
    if (cnt == 0u || (pc.K & 63u) != 0u) return;

    uint tok_v4_stride = pc.K >> 2u;
    uint nb            = pc.K >> 6u;
    uint n_u2          = pc.K >> 5u;
    ulong q2_mat_bytes = ulong(pc.N) * ulong(tok_v4_stride);
    ulong sc_mat_bytes = ulong(pc.N) * ulong(nb) * 2ul;

    ulong exp_base = ulong(exp_id) * pc.expert_stride;
    ulong up_base  = exp_base + q2_mat_bytes + sc_mat_bytes;

    ulong row_q2_off = ulong(n) * ulong(n_u2) * 8ul;
    ulong row_sc_off = ulong(n) * ulong(nb) * 2ul;

    const device ushort* WG_q2 = (const device ushort*)(W_experts + exp_base + row_q2_off);
    const device half*   WG_sc = (const device half*)  (W_experts + exp_base + q2_mat_bytes + row_sc_off);
    const device ushort* WU_q2 = (const device ushort*)(W_experts + up_base  + row_q2_off);
    const device half*   WU_sc = (const device half*)  (W_experts + up_base  + q2_mat_bytes + row_sc_off);

    for (uint slot = 0u; slot < cnt; ++slot) {
        uint pair_idx = Groups[gbase + 4u + slot];
        uint tv       = Groups[gbase + 12u + slot] * tok_v4_stride;
        float g_acc = 0.0f;
        float u_acc = 0.0f;
        for (uint u = lane; u < n_u2; u += 32u) {
            uint u4 = u * 4u;
            uint2 gp = uint2(uint(WG_q2[u4 + 0u]) | (uint(WG_q2[u4 + 1u]) << 16u),
                             uint(WG_q2[u4 + 2u]) | (uint(WG_q2[u4 + 3u]) << 16u));
            uint2 up = uint2(uint(WU_q2[u4 + 0u]) | (uint(WU_q2[u4 + 1u]) << 16u),
                             uint(WU_q2[u4 + 2u]) | (uint(WU_q2[u4 + 3u]) << 16u));
            uint  b  = u >> 1u;
            float g_sc = float(WG_sc[b]);
            float u_sc = float(WU_sc[b]);
            uint x_off = tv + u * 8u;
            float gs = 0.0f;
            float us = 0.0f;
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                float4 xv = X_rot[x_off + j];
                gs += dot(htq2_lut4((gp.x >> (j * 8u)) & 0xFFu), xv);
                us += dot(htq2_lut4((up.x >> (j * 8u)) & 0xFFu), xv);
            }
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                float4 xv = X_rot[x_off + 4u + j];
                gs += dot(htq2_lut4((gp.y >> (j * 8u)) & 0xFFu), xv);
                us += dot(htq2_lut4((up.y >> (j * 8u)) & 0xFFu), xv);
            }
            g_acc += g_sc * gs;
            u_acc += u_sc * us;
        }
        float gt = simd_sum(g_acc);
        float ut = simd_sum(u_acc);
        if (lane == 0u) {
            Out[ulong(pair_idx) * ulong(pc.N) + ulong(n)] = htq2_swiglu(gt, ut, pc.swiglu_limit);
        }
    }
}

// ----------------------------------------------------------------------------
// 4. Grouped STRIXE2 SoA HTQ2 MoE Weighted Down-Projection (Wave32, 0 B TG)
//    Matches shaders/htq2_moe_down.comp & StrixExpertGroup.
//    Dispatch: threadgroups = ((K + 3) / 4, num_groups, 1), threadsPerThreadgroup = (128, 1, 1).
// ----------------------------------------------------------------------------
struct Strixe2MoeDownParams {
    ulong expert_stride;
    uint  K;          // d_model (output dim)
    uint  N;          // inter_dim (input dim, multiple of 64)
    uint  num_groups;
    uint  _pad;
};

kernel void strixe2_htq2_moe_down(
    constant Strixe2MoeDownParams& pc        [[buffer(0)]],
    const device uchar*            W_experts [[buffer(1)]],
    const device float4*           Mid_rot   [[buffer(2)]], // [B * topk, N/4] WHT-64 rotated
    const device uint*             Groups    [[buffer(3)]], // StrixExpertGroup[num_groups]
    device float*                  OutPart   [[buffer(4)]], // [B * topk, K]
    uint3 tgid                               [[threadgroup_position_in_grid]],
    uint  sg                                 [[simdgroup_index_in_threadgroup]],
    uint  lane                               [[thread_index_in_simdgroup]])
{
    uint grp_idx = tgid.y;
    if (grp_idx >= pc.num_groups) return;

    uint k = tgid.x * 4u + sg;
    if (k >= pc.K) return;

    uint gbase  = grp_idx * 28u;
    uint exp_id = Groups[gbase + 0u];
    uint cnt    = min(Groups[gbase + 1u], 8u);
    if (cnt == 0u || (pc.N & 63u) != 0u || (pc.K & 63u) != 0u) return;

    uint mid_v4_stride  = pc.N >> 2u;
    uint gate_nb        = pc.K >> 6u;
    ulong gate_mat_bytes = ulong(pc.N) * (ulong(pc.K >> 2u) + ulong(gate_nb) * 2ul);
    ulong down_off      = 2ul * gate_mat_bytes;

    uint nb   = pc.N >> 6u;
    uint n_u2 = pc.N >> 5u;
    ulong down_q2_bytes = ulong(pc.K) * ulong(mid_v4_stride);
    ulong exp_down_base = ulong(exp_id) * pc.expert_stride + down_off;

    ulong row_q2_off = ulong(k) * ulong(n_u2) * 8ul;
    ulong row_sc_off = ulong(k) * ulong(nb) * 2ul;

    const device ushort* WD_q2 = (const device ushort*)(W_experts + exp_down_base + row_q2_off);
    const device half*   WD_sc = (const device half*)  (W_experts + exp_down_base + down_q2_bytes + row_sc_off);

    for (uint slot = 0u; slot < cnt; ++slot) {
        uint  pair_idx = Groups[gbase + 4u + slot];
        uint  mv       = pair_idx * mid_v4_stride;
        float wt       = as_type<float>(Groups[gbase + 20u + slot]);
        float d_acc    = 0.0f;
        for (uint u = lane; u < n_u2; u += 32u) {
            uint u4 = u * 4u;
            uint2 dp   = uint2(uint(WD_q2[u4 + 0u]) | (uint(WD_q2[u4 + 1u]) << 16u),
                               uint(WD_q2[u4 + 2u]) | (uint(WD_q2[u4 + 3u]) << 16u));
            float d_sc = float(WD_sc[u >> 1u]);
            uint x_off = mv + u * 8u;
            float ds   = 0.0f;
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                ds += dot(htq2_lut4((dp.x >> (j * 8u)) & 0xFFu), Mid_rot[x_off + j]);
            }
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                ds += dot(htq2_lut4((dp.y >> (j * 8u)) & 0xFFu), Mid_rot[x_off + 4u + j]);
            }
            d_acc += d_sc * ds;
        }
        float dt = simd_sum(d_acc);
        if (lane == 0u) {
            OutPart[ulong(pair_idx) * ulong(pc.K) + ulong(k)] = wt * dt;
        }
    }
}

// ----------------------------------------------------------------------------
// 5. Gemma 4 Grouped Direct-GPU STRIXE2 SoA HTQ2 (2.25 bpw) Fused Gate+Up+GeGLU
//    & Down-Projection (0 B TG mem, 2 rows/simdgroup = 8 rows/TG, full Wave32
//    utilization at K=704 via 16-weight uint32 chunks!).
//    Compatible with both normal `gemma4_moe_group_experts` and MoE-Spec
//    `gemma4_moe_group_experts_budgeted` exp_counts[] / exp_slots[].
// ----------------------------------------------------------------------------
inline float htq2_gelu_tanh(float x) {
    if (x > 10.0f) return x;
    if (x < -10.0f) return 0.0f;
    const float kSqrt2OverPi = 0.7978845608028654f;
    float arg = kSqrt2OverPi * (x + 0.044715f * x * x * x);
    return 0.5f * x * (1.0f + tanh(arg));
}

struct Strixe2Gemma4MoeParams {
    ulong expert_stride;
    uint  K;           // input dim (multiple of 64)
    uint  N;           // output dim (moe_ffn for geglu, d_model for down)
    uint  batch;
    uint  top_k;
    uint  n_experts;
    uint  max_per_exp;
    uint  flags;       // down: bit 0 = has_exp_scale
    uint  _pad;
};

// Dispatch:
//   Grouped mode (flags & 2u == 0): threadgroups = ((N + 7) / 8, n_experts, 1), threads = (128, 1, 1).
//   Direct B=1 mode (flags & 2u != 0): threadgroups = ((N + 7) / 8, batch * top_k, 1), exp_counts holds topk_ids[slot].
kernel void strixe2_htq2_gemma4_geglu_grouped(
    constant Strixe2Gemma4MoeParams& pc [[buffer(0)]],
    const device uchar*       W_experts [[buffer(1)]],
    const device float4*      X_rot     [[buffer(2)]], // [batch, K/4] WHT-64 (+ optional FlatQuant) rotated
    const device uint*       exp_counts [[buffer(3)]], // [n_experts] or topk_ids [batch * top_k] when flags & 2u
    const device uint*        exp_slots [[buffer(4)]], // [n_experts * max_per_exp] (unused when flags & 2u)
    device float*                   Out [[buffer(5)]], // [batch * top_k, N]
    uint3 tgid                          [[threadgroup_position_in_grid]],
    uint  sg                            [[simdgroup_index_in_threadgroup]],
    uint  lane                          [[thread_index_in_simdgroup]])
{
    bool direct_slot = (pc.flags & 2u) != 0u;
    uint eid = 0u;
    uint cnt = 0u;
    if (direct_slot) {
        if (tgid.y >= pc.batch * pc.top_k || (pc.K & 63u) != 0u) return;
        eid = exp_counts[tgid.y];
        if (eid >= pc.n_experts) return;
        cnt = 1u;
    } else {
        eid = tgid.y;
        if (eid >= pc.n_experts || (pc.K & 63u) != 0u) return;
        cnt = min(exp_counts[eid], pc.max_per_exp);
        if (cnt == 0u) return;
    }

    uint n0 = tgid.x * 8u + sg * 2u;
    if (n0 >= pc.N) return;
    bool has1 = (n0 + 1u) < pc.N;

    uint n_u4          = pc.K >> 4u; // 16-weight uint32 chunks (K / 16)
    uint nb            = pc.K >> 6u; // 64-weight scale blocks (K / 64)
    uint tok_v4_stride = pc.K >> 2u; // float4s per token
    ulong q2_mat_bytes = ulong(pc.N) * ulong(tok_v4_stride);
    ulong sc_mat_bytes = ulong(pc.N) * ulong(nb) * 2ul;
    ulong exp_base     = ulong(eid) * pc.expert_stride;
    ulong up_base      = exp_base + q2_mat_bytes + sc_mat_bytes;

    ulong row_q2_stride = ulong(n_u4) * 4ul;
    ulong row_sc_stride = ulong(nb) * 2ul;

    const device ushort* WG0_q2 = (const device ushort*)(W_experts + exp_base + ulong(n0) * row_q2_stride);
    const device half*   WG0_sc = (const device half*)  (W_experts + exp_base + q2_mat_bytes + ulong(n0) * row_sc_stride);
    const device ushort* WU0_q2 = (const device ushort*)(W_experts + up_base  + ulong(n0) * row_q2_stride);
    const device half*   WU0_sc = (const device half*)  (W_experts + up_base  + q2_mat_bytes + ulong(n0) * row_sc_stride);

    const device ushort* WG1_q2 = has1 ? (const device ushort*)(W_experts + exp_base + ulong(n0 + 1u) * row_q2_stride) : WG0_q2;
    const device half*   WG1_sc = has1 ? (const device half*)  (W_experts + exp_base + q2_mat_bytes + ulong(n0 + 1u) * row_sc_stride) : WG0_sc;
    const device ushort* WU1_q2 = has1 ? (const device ushort*)(W_experts + up_base  + ulong(n0 + 1u) * row_q2_stride) : WU0_q2;
    const device half*   WU1_sc = has1 ? (const device half*)  (W_experts + up_base  + q2_mat_bytes + ulong(n0 + 1u) * row_sc_stride) : WU0_sc;

    uint slot_base = eid * pc.max_per_exp;
    for (uint ci = 0u; ci < cnt; ++ci) {
        uint slot = direct_slot ? tgid.y : exp_slots[slot_base + ci];
        uint tok  = slot / pc.top_k;
        uint tv   = tok * tok_v4_stride;
        float g0 = 0.0f, u0 = 0.0f, g1 = 0.0f, u1 = 0.0f;
        for (uint u32 = lane; u32 < n_u4; u32 += 32u) {
            uint u2 = u32 * 2u;
            uint b  = u32 >> 2u;
            uint xo = tv + u32 * 4u;
            float4 x0 = X_rot[xo + 0u];
            float4 x1 = X_rot[xo + 1u];
            float4 x2 = X_rot[xo + 2u];
            float4 x3 = X_rot[xo + 3u];

            uint gp0 = uint(WG0_q2[u2]) | (uint(WG0_q2[u2 + 1u]) << 16u);
            uint up0 = uint(WU0_q2[u2]) | (uint(WU0_q2[u2 + 1u]) << 16u);
            g0 = fma(float(WG0_sc[b]),
                     dot(htq2_lut4(gp0 & 0xFFu), x0) + dot(htq2_lut4((gp0 >> 8u) & 0xFFu), x1) +
                     dot(htq2_lut4((gp0 >> 16u) & 0xFFu), x2) + dot(htq2_lut4((gp0 >> 24u) & 0xFFu), x3),
                     g0);
            u0 = fma(float(WU0_sc[b]),
                     dot(htq2_lut4(up0 & 0xFFu), x0) + dot(htq2_lut4((up0 >> 8u) & 0xFFu), x1) +
                     dot(htq2_lut4((up0 >> 16u) & 0xFFu), x2) + dot(htq2_lut4((up0 >> 24u) & 0xFFu), x3),
                     u0);

            if (has1) {
                uint gp1 = uint(WG1_q2[u2]) | (uint(WG1_q2[u2 + 1u]) << 16u);
                uint up1 = uint(WU1_q2[u2]) | (uint(WU1_q2[u2 + 1u]) << 16u);
                g1 = fma(float(WG1_sc[b]),
                         dot(htq2_lut4(gp1 & 0xFFu), x0) + dot(htq2_lut4((gp1 >> 8u) & 0xFFu), x1) +
                         dot(htq2_lut4((gp1 >> 16u) & 0xFFu), x2) + dot(htq2_lut4((gp1 >> 24u) & 0xFFu), x3),
                         g1);
                u1 = fma(float(WU1_sc[b]),
                         dot(htq2_lut4(up1 & 0xFFu), x0) + dot(htq2_lut4((up1 >> 8u) & 0xFFu), x1) +
                         dot(htq2_lut4((up1 >> 16u) & 0xFFu), x2) + dot(htq2_lut4((up1 >> 24u) & 0xFFu), x3),
                         u1);
            }
        }
        float gt0 = simd_sum(g0);
        float ut0 = simd_sum(u0);
        float gt1 = has1 ? simd_sum(g1) : 0.0f;
        float ut1 = has1 ? simd_sum(u1) : 0.0f;
        if (lane == 0u) {
            ulong ob = ulong(slot) * ulong(pc.N) + ulong(n0);
            Out[ob] = htq2_gelu_tanh(gt0) * ut0;
            if (has1) Out[ob + 1ul] = htq2_gelu_tanh(gt1) * ut1;
        }
    }
}

// Dispatch:
//   Grouped mode (flags & 2u == 0): threadgroups = ((N + 7) / 8, n_experts, 1), threads = (128, 1, 1).
//   Direct B=1 mode (flags & 2u != 0): threadgroups = ((N + 7) / 8, batch * top_k, 1), exp_counts holds topk_ids[slot].
// Here pc.K = moe_ffn (e.g. 704 -> n_u4 = 44 >= 32 -> 100% Wave32 utilization!), pc.N = d_model (2816).
kernel void strixe2_htq2_gemma4_down_grouped(
    constant Strixe2Gemma4MoeParams& pc [[buffer(0)]],
    const device uchar*       W_experts [[buffer(1)]],
    const device float4*        Mid_rot [[buffer(2)]], // [batch * top_k, K/4] WHT-64 rotated
    const device uint*       exp_counts [[buffer(3)]], // [n_experts] or topk_ids [batch * top_k] when flags & 2u
    const device uint*        exp_slots [[buffer(4)]], // [n_experts * max_per_exp] (unused when flags & 2u)
    device float*               OutPart [[buffer(5)]], // [batch * top_k, N] (unweighted; combined by gemma4_moe)
    uint3 tgid                          [[threadgroup_position_in_grid]],
    uint  sg                            [[simdgroup_index_in_threadgroup]],
    uint  lane                          [[thread_index_in_simdgroup]])
{
    bool direct_slot = (pc.flags & 2u) != 0u;
    uint eid = 0u;
    uint cnt = 0u;
    if (direct_slot) {
        if (tgid.y >= pc.batch * pc.top_k || (pc.K & 63u) != 0u || (pc.N & 63u) != 0u) return;
        eid = exp_counts[tgid.y];
        if (eid >= pc.n_experts) return;
        cnt = 1u;
    } else {
        eid = tgid.y;
        if (eid >= pc.n_experts || (pc.K & 63u) != 0u || (pc.N & 63u) != 0u) return;
        cnt = min(exp_counts[eid], pc.max_per_exp);
        if (cnt == 0u) return;
    }

    uint n0 = tgid.x * 8u + sg * 2u;
    if (n0 >= pc.N) return;
    bool has1 = (n0 + 1u) < pc.N;

    // Gate + Up matrices have shape [moe_ffn (= pc.K), d_model (= pc.N)]
    uint gate_nb         = pc.N >> 6u;
    ulong gate_mat_bytes = ulong(pc.K) * (ulong(pc.N >> 2u) + ulong(gate_nb) * 2ul);
    ulong down_off       = 2ul * gate_mat_bytes;

    uint n_u4           = pc.K >> 4u; // moe_ffn / 16 (44 for 704!)
    uint nb             = pc.K >> 6u; // moe_ffn / 64 (11 for 704)
    uint mid_v4_stride  = pc.K >> 2u;
    ulong down_q2_bytes = ulong(pc.N) * ulong(mid_v4_stride);
    ulong exp_down_base = ulong(eid) * pc.expert_stride + down_off;

    ulong row_q2_stride = ulong(n_u4) * 4ul;
    ulong row_sc_stride = ulong(nb) * 2ul;

    const device ushort* WD0_q2 = (const device ushort*)(W_experts + exp_down_base + ulong(n0) * row_q2_stride);
    const device half*   WD0_sc = (const device half*)  (W_experts + exp_down_base + down_q2_bytes + ulong(n0) * row_sc_stride);
    const device ushort* WD1_q2 = has1 ? (const device ushort*)(W_experts + exp_down_base + ulong(n0 + 1u) * row_q2_stride) : WD0_q2;
    const device half*   WD1_sc = has1 ? (const device half*)  (W_experts + exp_down_base + down_q2_bytes + ulong(n0 + 1u) * row_sc_stride) : WD0_sc;

    uint slot_base = eid * pc.max_per_exp;
    for (uint ci = 0u; ci < cnt; ++ci) {
        uint slot = direct_slot ? tgid.y : exp_slots[slot_base + ci];
        uint mv   = slot * mid_v4_stride;
        float d0 = 0.0f, d1 = 0.0f;
        for (uint u32 = lane; u32 < n_u4; u32 += 32u) {
            uint u2 = u32 * 2u;
            uint b  = u32 >> 2u;
            uint xo = mv + u32 * 4u;
            float4 x0 = Mid_rot[xo + 0u];
            float4 x1 = Mid_rot[xo + 1u];
            float4 x2 = Mid_rot[xo + 2u];
            float4 x3 = Mid_rot[xo + 3u];

            uint dp0 = uint(WD0_q2[u2]) | (uint(WD0_q2[u2 + 1u]) << 16u);
            d0 = fma(float(WD0_sc[b]),
                     dot(htq2_lut4(dp0 & 0xFFu), x0) + dot(htq2_lut4((dp0 >> 8u) & 0xFFu), x1) +
                     dot(htq2_lut4((dp0 >> 16u) & 0xFFu), x2) + dot(htq2_lut4((dp0 >> 24u) & 0xFFu), x3),
                     d0);
            if (has1) {
                uint dp1 = uint(WD1_q2[u2]) | (uint(WD1_q2[u2 + 1u]) << 16u);
                d1 = fma(float(WD1_sc[b]),
                         dot(htq2_lut4(dp1 & 0xFFu), x0) + dot(htq2_lut4((dp1 >> 8u) & 0xFFu), x1) +
                         dot(htq2_lut4((dp1 >> 16u) & 0xFFu), x2) + dot(htq2_lut4((dp1 >> 24u) & 0xFFu), x3),
                         d1);
            }
        }
        float dt0 = simd_sum(d0);
        float dt1 = has1 ? simd_sum(d1) : 0.0f;
        if (lane == 0u) {
            ulong ob = ulong(slot) * ulong(pc.N) + ulong(n0);
            OutPart[ob] = dt0;
            if (has1) OutPart[ob + 1ul] = dt1;
        }
    }
}
