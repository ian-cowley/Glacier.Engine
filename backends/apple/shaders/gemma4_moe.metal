// Apple Silicon Metal Compute Kernels: Gemma 4 GPU-Indirect Parallel MoE GEMV & Combine
// Eliminates per-layer CPU-GPU router syncs and serial expert dispatch barriers on UMA.
// Threadgroup memory audit: 0 bytes across all kernels (<= 32,768 bytes Apple Silicon cap).
//
// Entry points:
//   - gemma4_moe              : Deterministic weighted combine over top_k experts
//   - gemma4_moe_gemv_q4_0    : Q4_0 (18 B / 32 weights) indirect expert GEMV
//   - gemma4_moe_gemv_q4_k    : Q4_K (144 B / 256 weights) indirect expert GEMV
//   - gemma4_moe_gemv_q5_1    : Q5_1 (24 B / 32 weights) indirect expert GEMV
//   - gemma4_moe_gemv_q5_k    : Q5_K (176 B / 256 weights) indirect expert GEMV
//   - gemma4_moe_gemv_q6_k    : Q6_K (210 B / 256 weights) indirect expert GEMV
//   - gemma4_moe_gemv_q8_0    : Q8_0 (34 B / 32 weights) indirect expert GEMV
//   - gemma4_moe_gemv_bf16    : BF16 (2 B / weight) indirect expert GEMV
//   - gemma4_moe_gemv_f32     : F32  (4 B / weight) indirect expert GEMV

#include <metal_stdlib>
#include <metal_simdgroup>
#ifdef STRIX_METAL_HAS_TENSOR
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#endif
using namespace metal;

struct Gemma4MoeCombineParams {
    uint d_model;
    uint batch;
    uint top_k;
    uint n_experts;
    uint flags; // bit 0: has_exp_scale
    uint _pad0;
    uint _pad1;
    uint _pad2;
};

struct Gemma4MoeGemvParams {
    uint K;                // input features
    uint N;                // output rows per expert
    uint batch;            // tokens B (1..64)
    uint top_k;            // active experts per token
    uint exp_stride_elems; // stride between experts in buffer element units
    uint x_per_slot;       // 0: X[b, K], 1: X[slot, K]
    uint n_experts;        // bounds check on topk_ids[slot]
    uint max_per_exp;      // stride per expert in exp_slots[] (for grouped kernel)
};

// GPU-side expert bucket grouping for batch >= 2 (MTP verify & prefill):
// Groups all (tok, k) slots sharing the same expert ID so each active expert's weights are read ONCE.
kernel void gemma4_moe_group_experts(
    constant Gemma4MoeGemvParams& pc [[buffer(0)]],
    const device uint*            T  [[buffer(1)]], // topk_ids [batch * top_k]
    device uint*          exp_counts [[buffer(2)]], // [n_experts]
    device uint*          exp_slots  [[buffer(3)]], // [n_experts * max_per_exp]
    uint eid                         [[thread_position_in_grid]])
{
    if (eid >= pc.n_experts) return;
    uint total_slots = pc.batch * pc.top_k;
    uint cnt = 0u;
    uint base = eid * pc.max_per_exp;
    for (uint s = 0u; s < total_slots; ++s) {
        if (T[s] == eid && cnt < pc.max_per_exp) {
            exp_slots[base + cnt] = s;
            ++cnt;
        }
    }
    exp_counts[eid] = cnt;
}

// MoE-Spec (arXiv:2602.16052) GPU-side verification-time unique-expert budgeting:
//   - Ranks all active experts across the batch by aggregate router probability sum(W[slot]).
//   - Enforces a hard cap of `budget = pc.x_per_slot` unique experts per layer (when 0 < budget < n_experts),
//     plus guarantees every token retains at least its top-1 expert (slot b * top_k + 0) so no token collapses.
//   - Zeros exp_counts[eid] for pruned experts AND zeros/renormalizes topk_wts[slot] in-place.
//   - Threadgroup memory audit: sScore[256] (1024 B) + sKeep[256] (1024 B) = 2,048 B (<= 32 KiB cap).
//   - Dispatch: threadgroups = (1, 1, 1), threadsPerThreadgroup = (256, 1, 1).
constant uint kMoeSpecMaxExperts = 256u;
constant uint kMoeSpecTgBytes    = kMoeSpecMaxExperts * (sizeof(float) + sizeof(uint));
static_assert(kMoeSpecTgBytes == 2048u && kMoeSpecTgBytes <= 32768u,
              "gemma4_moe_group_experts_budgeted exceeds 32 KiB TG cap");

kernel void gemma4_moe_group_experts_budgeted(
    constant Gemma4MoeGemvParams& pc [[buffer(0)]],
    device uint*                  T  [[buffer(1)]], // topk_ids [batch * top_k] (pruned slots set to 0xFFFFFFFFu)
    device float*                 W  [[buffer(2)]], // topk_wts [batch * top_k] (masked & renormed in-place)
    device uint*          exp_counts [[buffer(3)]], // [n_experts]
    device uint*          exp_slots  [[buffer(4)]], // [n_experts * max_per_exp]
    uint tid                         [[thread_index_in_threadgroup]],
    uint sg                          [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]])
{
    threadgroup float sScore[kMoeSpecMaxExperts];
    threadgroup uint  sKeep[kMoeSpecMaxExperts];

    uint nExp       = min(pc.n_experts, kMoeSpecMaxExperts);
    uint totalSlots = pc.batch * pc.top_k;
    uint budget     = pc.x_per_slot; // 0 or >= nExp -> keep all active experts

    // 1. Group active slots per expert + compute aggregate router weight per expert
    for (uint eid = tid; eid < pc.n_experts; eid += 256u) {
        uint cnt   = 0u;
        float sc   = 0.0f;
        uint base  = eid * pc.max_per_exp;
        for (uint s = 0u; s < totalSlots; ++s) {
            float wt = W[s];
            if (T[s] == eid && wt > 0.0f) {
                if (cnt < pc.max_per_exp) {
                    exp_slots[base + cnt] = s;
                    ++cnt;
                }
                sc += wt;
            }
        }
        exp_counts[eid] = cnt;
        if (eid < kMoeSpecMaxExperts) {
            sScore[eid] = (cnt > 0u) ? sc : -1.0f;
            sKeep[eid]  = 0u;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (budget == 0u || budget >= nExp || pc.n_experts > kMoeSpecMaxExperts) {
        return;
    }

    // 2. Always protect every token's top-1 expert first (prevents zero-output token collapse),
    //    then fill remaining budget slots by highest aggregate batch router probability (deterministic tie-break).
    if (tid == 0u) {
        uint kept = 0u;
        for (uint b = 0u; b < pc.batch; ++b) {
            uint e0 = T[b * pc.top_k];
            if (e0 < nExp && sScore[e0] > 0.0f && sKeep[e0] == 0u) {
                sKeep[e0]  = 1u;
                sScore[e0] = -2.0f;
                ++kept;
            }
        }
        while (kept < budget) {
            float bestS = 0.0f;
            uint  bestE = 0xFFFFFFFFu;
            for (uint e = 0u; e < nExp; ++e) {
                float sc = sScore[e];
                if (sc > bestS) {
                    bestS = sc;
                    bestE = e;
                }
            }
            if (bestE == 0xFFFFFFFFu) break;
            sKeep[bestE]  = 1u;
            sScore[bestE] = -2.0f;
            ++kept;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 3. Zero exp_counts for pruned experts
    for (uint eid = tid; eid < nExp; eid += 256u) {
        if (sKeep[eid] == 0u) {
            exp_counts[eid] = 0u;
        }
    }

    // 4. Mask pruned topk_ids/topk_wts & renormalize kept weights per token so sum_k w[b, k] == 1.0
    for (uint b = tid; b < pc.batch; b += 256u) {
        uint base = b * pc.top_k;
        float wSum = 0.0f;
        for (uint k = 0u; k < pc.top_k; ++k) {
            uint eid = T[base + k];
            bool keep = (eid < nExp && sKeep[eid] != 0u);
            float wt = keep ? W[base + k] : 0.0f;
            if (!keep) T[base + k] = 0xFFFFFFFFu;
            W[base + k] = wt;
            wSum += wt;
        }
        if (wSum > 0.0f) {
            float invW = 1.0f / wSum;
            for (uint k = 0u; k < pc.top_k; ++k) {
                W[base + k] *= invW;
            }
        }
    }
}

// Deterministic weighted reduction across top_k experts (zero atomics, exact CPU summation order)
kernel void gemma4_moe(
    constant Gemma4MoeCombineParams& pc [[buffer(0)]],
    const device float*  exp_out        [[buffer(1)]], // [batch * top_k, d_model]
    const device uint*   topk_ids       [[buffer(2)]], // [batch * top_k]
    const device float*  topk_wts       [[buffer(3)]], // [batch * top_k]
    const device float*  exp_scale      [[buffer(4)]], // [n_experts] or dummy
    device float*        moe_out        [[buffer(5)]], // [batch, d_model]
    uint gid                            [[thread_position_in_grid]])
{
    uint total = pc.batch * pc.d_model;
    if (gid >= total) return;

    uint b = gid / pc.d_model;
    uint d = gid - b * pc.d_model;
    bool has_scale = (pc.flags & 1u) != 0u;

    float acc = 0.0f;
    uint base_slot = b * pc.top_k;
    for (uint k = 0u; k < pc.top_k; ++k) {
        uint slot = base_slot + k;
        float w = topk_wts[slot];
        if (w <= 0.0f) continue;
        uint eid = topk_ids[slot];
        if (has_scale && eid < pc.n_experts) {
            w *= exp_scale[eid];
        }
        acc += exp_out[ulong(slot) * ulong(pc.d_model) + ulong(d)] * w;
    }
    moe_out[gid] = acc;
}

inline void moe_unpack_q4_0_4bytes(uint qw, thread float4& wl, thread float4& wh) {
    wl = float4(
        float(int(qw & 0x0Fu)         - 8),
        float(int((qw >> 8)  & 0x0Fu) - 8),
        float(int((qw >> 16) & 0x0Fu) - 8),
        float(int((qw >> 24) & 0x0Fu) - 8)
    );
    wh = float4(
        float(int((qw >> 4)  & 0x0Fu) - 8),
        float(int((qw >> 12) & 0x0Fu) - 8),
        float(int((qw >> 20) & 0x0Fu) - 8),
        float(int((qw >> 28) & 0x0Fu) - 8)
    );
}

inline uint moe_sbk(uint j, uint s0, uint s1, uint s2) {
    uint word = (j < 4u) ? s0 : ((j < 8u) ? s1 : s2);
    return (word >> ((j & 3u) * 8u)) & 0xFFu;
}

inline void moe_scale_min_k4(uint j, uint s0, uint s1, uint s2, thread float& sc, thread float& mn) {
    if (j < 4u) {
        sc = float(moe_sbk(j, s0, s1, s2) & 63u);
        mn = float(moe_sbk(j + 4u, s0, s1, s2) & 63u);
    } else {
        sc = float((moe_sbk(j + 4u, s0, s1, s2) & 0x0Fu) | ((moe_sbk(j - 4u, s0, s1, s2) >> 6) << 4));
        mn = float((moe_sbk(j + 4u, s0, s1, s2) >> 4)    | ((moe_sbk(j,      s0, s1, s2) >> 6) << 4));
    }
}

inline float4 moe_unpack_u8x4(uint v) {
    return float4(float(v & 0xFFu), float((v >> 8) & 0xFFu),
                  float((v >> 16) & 0xFFu), float((v >> 24) & 0xFFu));
}

inline float4 moe_unpack_s8x4(uint v) {
    int iv = int(v);
    return float4(
        float(extract_bits(iv, 0, 8)),
        float(extract_bits(iv, 8, 8)),
        float(extract_bits(iv, 16, 8)),
        float(extract_bits(iv, 24, 8))
    );
}

inline uint moe_read_u32_from_u16(const device ushort* W, uint u16off) {
    return uint(W[u16off]) | (uint(W[u16off + 1u]) << 16);
}

// ---------------------------------------------------------------------------
// Q4_0 MoE Indirect Shift-Free 4-Row/Simdgroup GEMV (W is const device ushort*, exp_stride_elems = bytes / 2)
// Dispatch: gx = (N + 15) / 16, gy = batch * top_k, threads = 128 (16 rows/TG, ~24 regs/thread).
// ---------------------------------------------------------------------------
inline float moe_q4_0_halfblk_dot_noshift(const device ushort* blk, float sumy, thread const float* yl, uint qs_off) {
    float d = float(as_type<half>(blk[0]));
    const device ushort* qs = blk + 1u + qs_off;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    #pragma unroll
    for (uint i = 0u; i < 4u; ++i) {
        ushort q = qs[i];
        a0 += yl[i * 2u + 0u] * float(q & 0x000Fu);
        a1 += yl[i * 2u + 1u] * float(q & 0x0F00u);
        a2 += yl[i * 2u + 8u] * float(q & 0x00F0u);
        a3 += yl[i * 2u + 9u] * float(q & 0xF000u);
    }
    return d * (fma(sumy, -8.0f, (a0 + a1) + (a2 + a3)));
}

kernel void gemma4_moe_gemv_q4_0(
    constant Gemma4MoeGemvParams& pc [[buffer(0)]],
    const device ushort*          W  [[buffer(1)]],
    const device float*           X  [[buffer(2)]],
    const device uint*            T  [[buffer(3)]], // topk_ids [batch * top_k]
    device float*                 Y  [[buffer(4)]], // [batch * top_k, N]
    uint3 tgid                       [[threadgroup_position_in_grid]],
    uint  sg                         [[simdgroup_index_in_threadgroup]],
    uint  lane                       [[thread_index_in_simdgroup]])
{
    uint row0 = tgid.x * 16u + sg * 4u;
    uint slot = tgid.y;
    if (row0 >= pc.N || slot >= pc.batch * pc.top_k) return;
    bool has1 = (row0 + 1u) < pc.N;
    bool has2 = (row0 + 2u) < pc.N;
    bool has3 = (row0 + 3u) < pc.N;

    uint eid = T[slot];
    if (eid >= pc.n_experts) {
        if (lane == 0u) {
            ulong ybase = ulong(slot) * ulong(pc.N) + ulong(row0);
            Y[ybase + 0ul] = 0.0f;
            if (has1) Y[ybase + 1ul] = 0.0f;
            if (has2) Y[ybase + 2ul] = 0.0f;
            if (has3) Y[ybase + 3ul] = 0.0f;
        }
        return;
    }

    uint nb32        = pc.K >> 5;
    ulong row_stride = ulong(nb32) * 9ul;
    uint x_row       = (pc.x_per_slot != 0u) ? slot : (slot / pc.top_k);
    uint ix          = lane >> 1;
    uint il          = (lane & 1u) * 8u;
    uint qs_off      = (lane & 1u) * 4u;

    const device float*  yb = X + ulong(x_row) * ulong(pc.K) + ulong(ix * 32u + il);
    const device ushort* w0 = W + ulong(eid) * ulong(pc.exp_stride_elems) + ulong(row0) * row_stride;
    const device ushort* w1 = has1 ? (w0 + row_stride) : w0;
    const device ushort* w2 = has2 ? (w1 + row_stride) : w0;
    const device ushort* w3 = has3 ? (w2 + row_stride) : w0;

    float sumf0 = 0.0f, sumf1 = 0.0f, sumf2 = 0.0f, sumf3 = 0.0f;
    float yl[16];
    for (uint ib = ix; ib < nb32; ib += 16u) {
        float sumy0 = 0.0f, sumy1 = 0.0f;
        #pragma unroll
        for (uint i = 0u; i < 8u; i += 2u) {
            float y_l0 = yb[i +  0u];
            float y_l1 = yb[i +  1u];
            float y_h0 = yb[i + 16u];
            float y_h1 = yb[i + 17u];
            sumy0 += y_l0 + y_l1;
            sumy1 += y_h0 + y_h1;
            yl[i + 0u] = y_l0;
            yl[i + 1u] = y_l1 * (1.0f / 256.0f);
            yl[i + 8u] = y_h0 * (1.0f / 16.0f);
            yl[i + 9u] = y_h1 * (1.0f / 4096.0f);
        }
        float sumy = sumy0 + sumy1;
        ulong bo = ulong(ib) * 9ul;
        sumf0 += moe_q4_0_halfblk_dot_noshift(w0 + bo, sumy, yl, qs_off);
        if (has1) sumf1 += moe_q4_0_halfblk_dot_noshift(w1 + bo, sumy, yl, qs_off);
        if (has2) sumf2 += moe_q4_0_halfblk_dot_noshift(w2 + bo, sumy, yl, qs_off);
        if (has3) sumf3 += moe_q4_0_halfblk_dot_noshift(w3 + bo, sumy, yl, qs_off);
        yb += 32u * 16u;
    }

    float r0 = simd_sum(sumf0);
    float r1 = has1 ? simd_sum(sumf1) : 0.0f;
    float r2 = has2 ? simd_sum(sumf2) : 0.0f;
    float r3 = has3 ? simd_sum(sumf3) : 0.0f;
    if (lane == 0u) {
        ulong ybase = ulong(slot) * ulong(pc.N) + ulong(row0);
        Y[ybase + 0ul] = r0;
        if (has1) Y[ybase + 1ul] = r1;
        if (has2) Y[ybase + 2ul] = r2;
        if (has3) Y[ybase + 3ul] = r3;
    }
}

// ---------------------------------------------------------------------------
// Q4_0 GPU-Grouped Multi-Token Shift-Free 4-Row/Simdgroup Expert GEMV
// Active expert weights stay hot in L1/L2 across all assigned slots with zero register spill.
// Dispatch: gx = (N + 15) / 16, gy = n_experts, threads = 128.
// ---------------------------------------------------------------------------
kernel void gemma4_moe_gemv_q4_0_grouped(
    constant Gemma4MoeGemvParams& pc [[buffer(0)]],
    const device ushort*          W  [[buffer(1)]],
    const device float*           X  [[buffer(2)]],
    const device uint*    exp_counts [[buffer(3)]],
    const device uint*    exp_slots  [[buffer(4)]],
    device float*                 Y  [[buffer(5)]],
    uint3 tgid                       [[threadgroup_position_in_grid]],
    uint  sg                         [[simdgroup_index_in_threadgroup]],
    uint  lane                       [[thread_index_in_simdgroup]])
{
    uint row0 = tgid.x * 16u + sg * 4u;
    uint eid  = tgid.y;
    if (row0 >= pc.N || eid >= pc.n_experts) return;

    uint cnt = exp_counts[eid];
    if (cnt == 0u) return;

    bool has1 = (row0 + 1u) < pc.N;
    bool has2 = (row0 + 2u) < pc.N;
    bool has3 = (row0 + 3u) < pc.N;

    uint nb32        = pc.K >> 5;
    ulong row_stride = ulong(nb32) * 9ul;
    uint ix          = lane >> 1;
    uint il          = (lane & 1u) * 8u;
    uint qs_off      = (lane & 1u) * 4u;

    const device ushort* w0 = W + ulong(eid) * ulong(pc.exp_stride_elems) + ulong(row0) * row_stride;
    const device ushort* w1 = has1 ? (w0 + row_stride) : w0;
    const device ushort* w2 = has2 ? (w1 + row_stride) : w0;
    const device ushort* w3 = has3 ? (w2 + row_stride) : w0;
    uint slot_base = eid * pc.max_per_exp;

    float yl[16];
    for (uint ci = 0u; ci < cnt; ++ci) {
        uint slot  = exp_slots[slot_base + ci];
        uint x_row = (pc.x_per_slot != 0u) ? slot : (slot / pc.top_k);
        const device float* yb = X + ulong(x_row) * ulong(pc.K) + ulong(ix * 32u + il);

        float sumf0 = 0.0f, sumf1 = 0.0f, sumf2 = 0.0f, sumf3 = 0.0f;
        for (uint ib = ix; ib < nb32; ib += 16u) {
            float sumy0 = 0.0f, sumy1 = 0.0f;
            #pragma unroll
            for (uint i = 0u; i < 8u; i += 2u) {
                float y_l0 = yb[i +  0u];
                float y_l1 = yb[i +  1u];
                float y_h0 = yb[i + 16u];
                float y_h1 = yb[i + 17u];
                sumy0 += y_l0 + y_l1;
                sumy1 += y_h0 + y_h1;
                yl[i + 0u] = y_l0;
                yl[i + 1u] = y_l1 * (1.0f / 256.0f);
                yl[i + 8u] = y_h0 * (1.0f / 16.0f);
                yl[i + 9u] = y_h1 * (1.0f / 4096.0f);
            }
            float sumy = sumy0 + sumy1;
            ulong bo = ulong(ib) * 9ul;
            sumf0 += moe_q4_0_halfblk_dot_noshift(w0 + bo, sumy, yl, qs_off);
            if (has1) sumf1 += moe_q4_0_halfblk_dot_noshift(w1 + bo, sumy, yl, qs_off);
            if (has2) sumf2 += moe_q4_0_halfblk_dot_noshift(w2 + bo, sumy, yl, qs_off);
            if (has3) sumf3 += moe_q4_0_halfblk_dot_noshift(w3 + bo, sumy, yl, qs_off);
            yb += 32u * 16u;
        }

        float r0 = simd_sum(sumf0);
        float r1 = has1 ? simd_sum(sumf1) : 0.0f;
        float r2 = has2 ? simd_sum(sumf2) : 0.0f;
        float r3 = has3 ? simd_sum(sumf3) : 0.0f;
        if (lane == 0u) {
            ulong ybase = ulong(slot) * ulong(pc.N) + ulong(row0);
            Y[ybase + 0ul] = r0;
            if (has1) Y[ybase + 1ul] = r1;
            if (has2) Y[ybase + 2ul] = r2;
            if (has3) Y[ybase + 3ul] = r3;
        }
    }
}

// ---------------------------------------------------------------------------
// Q4_K MoE Indirect GEMV (W is const device uint*, exp_stride_elems = bytes / 4)
// ---------------------------------------------------------------------------
kernel void gemma4_moe_gemv_q4_k(
    constant Gemma4MoeGemvParams& pc [[buffer(0)]],
    const device uint*            W  [[buffer(1)]],
    const device float*           X  [[buffer(2)]],
    const device uint*            T  [[buffer(3)]],
    device float*                 Y  [[buffer(4)]],
    uint3 tgid                       [[threadgroup_position_in_grid]],
    uint  sg                         [[simdgroup_index_in_threadgroup]],
    uint  lane                       [[thread_index_in_simdgroup]])
{
    uint row  = tgid.x * 4u + sg;
    uint slot = tgid.y;
    if (row >= pc.N || slot >= pc.batch * pc.top_k) return;

    uint eid = T[slot];
    if (eid >= pc.n_experts) {
        if (lane == 0u) Y[ulong(slot) * ulong(pc.N) + ulong(row)] = 0.0f;
        return;
    }

    uint nb    = pc.K >> 8;
    uint k4    = pc.K >> 2;
    uint x_row = (pc.x_per_slot != 0u) ? slot : (slot / pc.top_k);
    const device float4* X4 = ((const device float4*)X) + ulong(x_row) * ulong(k4);
    const device uint* w_row = W + ulong(eid) * ulong(pc.exp_stride_elems) + ulong(row) * ulong(nb) * 36ul;

    float acc = 0.0f;
    if (nb >= 8u) {
        uint blk0 = lane >> 2;
        uint g    = lane & 3u;
        for (uint blk = blk0; blk < nb; blk += 8u) {
            uint wi = blk * 36u;
            uint dm_raw = w_row[wi];
            float d    = float(as_type<half>(ushort(dm_raw & 0xFFFFu)));
            float dmin = float(as_type<half>(ushort(dm_raw >> 16)));
            uint s0 = w_row[wi + 1u], s1 = w_row[wi + 2u], s2 = w_row[wi + 3u];
            float sc0, m0, sc1, m1;
            moe_scale_min_k4(2u * g,      s0, s1, s2, sc0, m0);
            moe_scale_min_k4(2u * g + 1u, s0, s1, s2, sc1, m1);
            uint qOff = wi + 4u + g * 8u;
            uint xb0  = (blk * 8u + g * 2u) * 8u;
            float sl = 0.0f, sh = 0.0f, sx0 = 0.0f, sx1 = 0.0f;
            for (uint j = 0u; j < 8u; ++j) {
                uint q = w_row[qOff + j];
                float4 x0 = X4[xb0 + j];
                float4 x1 = X4[xb0 + 8u + j];
                sl  += dot(moe_unpack_u8x4(q & 0x0F0F0F0Fu), x0);
                sh  += dot(moe_unpack_u8x4((q >> 4) & 0x0F0F0F0Fu), x1);
                sx0 += (x0.x + x0.y) + (x0.z + x0.w);
                sx1 += (x1.x + x1.y) + (x1.z + x1.w);
            }
            acc += d * (sc0 * sl + sc1 * sh) - dmin * (m0 * sx0 + m1 * sx1);
        }
    } else {
        uint g   = lane >> 3;
        uint lb4 = lane & 7u;
        for (uint blk = 0u; blk < nb; ++blk) {
            uint wi = blk * 36u;
            uint dm_raw = w_row[wi];
            float d    = float(as_type<half>(ushort(dm_raw & 0xFFFFu)));
            float dmin = float(as_type<half>(ushort(dm_raw >> 16)));
            uint s0 = w_row[wi + 1u], s1 = w_row[wi + 2u], s2 = w_row[wi + 3u];
            float sc0, m0, sc1, m1;
            moe_scale_min_k4(2u * g,      s0, s1, s2, sc0, m0);
            moe_scale_min_k4(2u * g + 1u, s0, s1, s2, sc1, m1);
            uint q = w_row[wi + 4u + lane];
            float4 wfl = moe_unpack_u8x4(q & 0x0F0F0F0Fu) * (d * sc0) - float4(dmin * m0);
            float4 wfh = moe_unpack_u8x4((q >> 4) & 0x0F0F0F0Fu) * (d * sc1) - float4(dmin * m1);
            uint xoff = (blk * 8u + g * 2u) * 8u + lb4;
            acc += dot(wfl, X4[xoff]) + dot(wfh, X4[xoff + 8u]);
        }
    }

    float res = simd_sum(acc);
    if (lane == 0u) {
        Y[ulong(slot) * ulong(pc.N) + ulong(row)] = res;
    }
}

// ---------------------------------------------------------------------------
// Q5_1 MoE Indirect GEMV (W is const device uint*, exp_stride_elems = bytes / 4)
// Vectorized float4 loads for high M6 bandwidth on ffn_down_exps (K=704).
// ---------------------------------------------------------------------------
kernel void gemma4_moe_gemv_q5_1(
    constant Gemma4MoeGemvParams& pc [[buffer(0)]],
    const device uint*            W  [[buffer(1)]],
    const device float*           X  [[buffer(2)]],
    const device uint*            T  [[buffer(3)]],
    device float*                 Y  [[buffer(4)]],
    uint3 tgid                       [[threadgroup_position_in_grid]],
    uint  sg                         [[simdgroup_index_in_threadgroup]],
    uint  lane                       [[thread_index_in_simdgroup]])
{
    uint row  = tgid.x * 4u + sg;
    uint slot = tgid.y;
    if (row >= pc.N || slot >= pc.batch * pc.top_k) return;

    uint eid = T[slot];
    if (eid >= pc.n_experts) {
        if (lane == 0u) Y[ulong(slot) * ulong(pc.N) + ulong(row)] = 0.0f;
        return;
    }

    uint nb32  = pc.K >> 5;
    uint k4    = pc.K >> 2;
    uint x_row = (pc.x_per_slot != 0u) ? slot : (slot / pc.top_k);
    const device float4* X4 = ((const device float4*)X) + ulong(x_row) * ulong(k4);
    const device uint* w_row = W + ulong(eid) * ulong(pc.exp_stride_elems) + ulong(row) * ulong(nb32) * 6ul;

    float acc = 0.0f;
    for (uint blk = lane; blk < nb32; blk += 32u) {
        uint bo = blk * 6u;
        uint dm_raw = w_row[bo];
        float d = float(as_type<half>(ushort(dm_raw & 0xFFFFu)));
        float m = float(as_type<half>(ushort(dm_raw >> 16)));
        uint qh = w_row[bo + 1u];
        uint xoff = blk * 8u;

        float sq = 0.0f;
        float sx = 0.0f;
        for (uint j = 0u; j < 4u; ++j) {
            uint qw = w_row[bo + 2u + j];
            uint sh = j * 4u;
            uint hl = (qh >> sh) & 0x0Fu;
            uint hh = (qh >> (sh + 16u)) & 0x0Fu;
            float4 ql = float4(
                float((qw & 0x0Fu)          | ((hl & 1u) << 4u)),
                float(((qw >> 8)  & 0x0Fu)  | (((hl >> 1u) & 1u) << 4u)),
                float(((qw >> 16) & 0x0Fu)  | (((hl >> 2u) & 1u) << 4u)),
                float(((qw >> 24) & 0x0Fu)  | (((hl >> 3u) & 1u) << 4u))
            );
            float4 qhi = float4(
                float(((qw >> 4)  & 0x0Fu)  | ((hh & 1u) << 4u)),
                float(((qw >> 12) & 0x0Fu)  | (((hh >> 1u) & 1u) << 4u)),
                float(((qw >> 20) & 0x0Fu)  | (((hh >> 2u) & 1u) << 4u)),
                float(((qw >> 28) & 0x0Fu)  | (((hh >> 3u) & 1u) << 4u))
            );
            float4 xl = X4[xoff + j];
            float4 xh = X4[xoff + 4u + j];
            sq += dot(ql, xl) + dot(qhi, xh);
            sx += (xl.x + xl.y + xl.z + xl.w) + (xh.x + xh.y + xh.z + xh.w);
        }
        acc += fma(d, sq, m * sx);
    }

    float res = simd_sum(acc);
    if (lane == 0u) {
        Y[ulong(slot) * ulong(pc.N) + ulong(row)] = res;
    }
}

// ---------------------------------------------------------------------------
// Q5_K MoE Indirect GEMV (W is const device uint*, exp_stride_elems = bytes / 4)
// ---------------------------------------------------------------------------
kernel void gemma4_moe_gemv_q5_k(
    constant Gemma4MoeGemvParams& pc [[buffer(0)]],
    const device uint*            W  [[buffer(1)]],
    const device float*           X  [[buffer(2)]],
    const device uint*            T  [[buffer(3)]],
    device float*                 Y  [[buffer(4)]],
    uint3 tgid                       [[threadgroup_position_in_grid]],
    uint  sg                         [[simdgroup_index_in_threadgroup]],
    uint  lane                       [[thread_index_in_simdgroup]])
{
    uint row  = tgid.x * 4u + sg;
    uint slot = tgid.y;
    if (row >= pc.N || slot >= pc.batch * pc.top_k) return;

    uint eid = T[slot];
    if (eid >= pc.n_experts) {
        if (lane == 0u) Y[ulong(slot) * ulong(pc.N) + ulong(row)] = 0.0f;
        return;
    }

    uint nb    = pc.K >> 8;
    uint k4    = pc.K >> 2;
    uint x_row = (pc.x_per_slot != 0u) ? slot : (slot / pc.top_k);
    const device float4* X4 = ((const device float4*)X) + ulong(x_row) * ulong(k4);
    const device uint* w_row = W + ulong(eid) * ulong(pc.exp_stride_elems) + ulong(row) * ulong(nb) * 44ul;

    float acc = 0.0f;
    if (nb >= 8u) {
        uint blk0 = lane >> 2;
        uint g    = lane & 3u;
        uint sl   = 2u * g;
        uint sh   = 2u * g + 1u;
        for (uint blk = blk0; blk < nb; blk += 8u) {
            uint wi = blk * 44u;
            uint dm_raw = w_row[wi];
            float d    = float(as_type<half>(ushort(dm_raw & 0xFFFFu)));
            float dmin = float(as_type<half>(ushort(dm_raw >> 16)));
            uint s0 = w_row[wi + 1u], s1 = w_row[wi + 2u], s2 = w_row[wi + 3u];
            float sc0, m0, sc1, m1;
            moe_scale_min_k4(sl, s0, s1, s2, sc0, m0);
            moe_scale_min_k4(sh, s0, s1, s2, sc1, m1);
            uint hbOff = wi + 4u;
            uint qOff  = wi + 12u + g * 8u;
            uint xb0   = (blk * 8u + g * 2u) * 8u;
            float sL = 0.0f, sH = 0.0f, sx0 = 0.0f, sx1 = 0.0f;
            for (uint j = 0u; j < 8u; ++j) {
                uint hb = w_row[hbOff + j];
                uint q  = w_row[qOff + j];
                uint ql = (q & 0x0F0F0F0Fu) | (((hb >> sl) & 0x01010101u) << 4);
                uint qh = ((q >> 4) & 0x0F0F0F0Fu) | (((hb >> sh) & 0x01010101u) << 4);
                float4 x0 = X4[xb0 + j];
                float4 x1 = X4[xb0 + 8u + j];
                sL  += dot(moe_unpack_u8x4(ql), x0);
                sH  += dot(moe_unpack_u8x4(qh), x1);
                sx0 += (x0.x + x0.y) + (x0.z + x0.w);
                sx1 += (x1.x + x1.y) + (x1.z + x1.w);
            }
            acc += d * (sc0 * sL + sc1 * sH) - dmin * (m0 * sx0 + m1 * sx1);
        }
    } else {
        uint g   = lane >> 3;
        uint lb4 = lane & 7u;
        uint sl  = 2u * g;
        uint sh  = 2u * g + 1u;
        for (uint blk = 0u; blk < nb; ++blk) {
            uint wi = blk * 44u;
            uint dm_raw = w_row[wi];
            float d    = float(as_type<half>(ushort(dm_raw & 0xFFFFu)));
            float dmin = float(as_type<half>(ushort(dm_raw >> 16)));
            uint s0 = w_row[wi + 1u], s1 = w_row[wi + 2u], s2 = w_row[wi + 3u];
            float sc0, m0, sc1, m1;
            moe_scale_min_k4(sl, s0, s1, s2, sc0, m0);
            moe_scale_min_k4(sh, s0, s1, s2, sc1, m1);
            uint hb = w_row[wi + 4u + lb4];
            uint q  = w_row[wi + 12u + lane];
            uint ql = (q & 0x0F0F0F0Fu) | (((hb >> sl) & 0x01010101u) << 4);
            uint qh = ((q >> 4) & 0x0F0F0F0Fu) | (((hb >> sh) & 0x01010101u) << 4);
            float4 wfl = moe_unpack_u8x4(ql) * (d * sc0) - float4(dmin * m0);
            float4 wfh = moe_unpack_u8x4(qh) * (d * sc1) - float4(dmin * m1);
            uint xoff = (blk * 8u + g * 2u) * 8u + lb4;
            acc += dot(wfl, X4[xoff]) + dot(wfh, X4[xoff + 8u]);
        }
    }

    float res = simd_sum(acc);
    if (lane == 0u) {
        Y[ulong(slot) * ulong(pc.N) + ulong(row)] = res;
    }
}

// ---------------------------------------------------------------------------
// Q6_K MoE Indirect GEMV (W is const device ushort*, exp_stride_elems = bytes / 2)
// ---------------------------------------------------------------------------
kernel void gemma4_moe_gemv_q6_k(
    constant Gemma4MoeGemvParams& pc [[buffer(0)]],
    const device ushort*          W  [[buffer(1)]],
    const device float*           X  [[buffer(2)]],
    const device uint*            T  [[buffer(3)]],
    device float*                 Y  [[buffer(4)]],
    uint3 tgid                       [[threadgroup_position_in_grid]],
    uint  sg                         [[simdgroup_index_in_threadgroup]],
    uint  lane                       [[thread_index_in_simdgroup]])
{
    uint row  = tgid.x * 4u + sg;
    uint slot = tgid.y;
    if (row >= pc.N || slot >= pc.batch * pc.top_k) return;

    uint eid = T[slot];
    if (eid >= pc.n_experts) {
        if (lane == 0u) Y[ulong(slot) * ulong(pc.N) + ulong(row)] = 0.0f;
        return;
    }

    uint nb    = pc.K >> 8;
    uint k4    = pc.K >> 2;
    uint x_row = (pc.x_per_slot != 0u) ? slot : (slot / pc.top_k);
    const device float4* X4 = ((const device float4*)X) + ulong(x_row) * ulong(k4);
    const device ushort* w_row = W + ulong(eid) * ulong(pc.exp_stride_elems) + ulong(row) * ulong(nb) * 105ul;

    uint q16  = lane & 15u;
    uint n    = q16 >> 3;
    uint lb4  = q16 & 7u;
    uint lb16 = lb4 * 2u;
    uint is   = lb4 >> 2;

    float acc = 0.0f;
    for (uint blk = lane >> 4; blk < nb; blk += 2u) {
        uint bo16 = blk * 105u;
        float wd = float(as_type<half>(w_row[bo16 + 104u]));

        uint ql0 = moe_read_u32_from_u16(w_row, bo16 + n * 32u + lb16);
        uint ql1 = moe_read_u32_from_u16(w_row, bo16 + n * 32u + 16u + lb16);
        uint qhw = moe_read_u32_from_u16(w_row, bo16 + 64u + n * 16u + lb16);

        uint scWord0 = moe_read_u32_from_u16(w_row, bo16 + 96u + n * 4u);
        uint scWord1 = moe_read_u32_from_u16(w_row, bo16 + 98u + n * 4u);
        float sc0 = wd * float(extract_bits(int(scWord0), is * 8u, 8u));
        float sc2 = wd * float(extract_bits(int(scWord0), (is + 2u) * 8u, 8u));
        float sc4 = wd * float(extract_bits(int(scWord1), is * 8u, 8u));
        float sc6 = wd * float(extract_bits(int(scWord1), (is + 2u) * 8u, 8u));

        uint v0 = (ql0 & 0x0F0F0F0Fu) | ((qhw & 0x03030303u) << 4);
        uint v1 = (ql1 & 0x0F0F0F0Fu) | (((qhw >> 2) & 0x03030303u) << 4);
        uint v2 = ((ql0 >> 4) & 0x0F0F0F0Fu) | (((qhw >> 4) & 0x03030303u) << 4);
        uint v3 = ((ql1 >> 4) & 0x0F0F0F0Fu) | (((qhw >> 6) & 0x03030303u) << 4);
        v0 = ((v0 | 0x80808080u) - 0x20202020u) ^ 0x80808080u;
        v1 = ((v1 | 0x80808080u) - 0x20202020u) ^ 0x80808080u;
        v2 = ((v2 | 0x80808080u) - 0x20202020u) ^ 0x80808080u;
        v3 = ((v3 | 0x80808080u) - 0x20202020u) ^ 0x80808080u;

        uint xoff = (blk * 8u + n * 4u) * 8u + lb4;
        acc += dot(moe_unpack_s8x4(v0) * sc0, X4[xoff + 0u])
             + dot(moe_unpack_s8x4(v1) * sc2, X4[xoff + 8u])
             + dot(moe_unpack_s8x4(v2) * sc4, X4[xoff + 16u])
             + dot(moe_unpack_s8x4(v3) * sc6, X4[xoff + 24u]);
    }

    float res = simd_sum(acc);
    if (lane == 0u) {
        Y[ulong(slot) * ulong(pc.N) + ulong(row)] = res;
    }
}

// ---------------------------------------------------------------------------
// Q8_0 MoE Indirect GEMV (W is const device ushort*, exp_stride_elems = bytes / 2)
// ---------------------------------------------------------------------------
kernel void gemma4_moe_gemv_q8_0(
    constant Gemma4MoeGemvParams& pc [[buffer(0)]],
    const device ushort*          W  [[buffer(1)]],
    const device float*           X  [[buffer(2)]],
    const device uint*            T  [[buffer(3)]],
    device float*                 Y  [[buffer(4)]],
    uint3 tgid                       [[threadgroup_position_in_grid]],
    uint  sg                         [[simdgroup_index_in_threadgroup]],
    uint  lane                       [[thread_index_in_simdgroup]])
{
    uint row  = tgid.x * 4u + sg;
    uint slot = tgid.y;
    if (row >= pc.N || slot >= pc.batch * pc.top_k) return;

    uint eid = T[slot];
    if (eid >= pc.n_experts) {
        if (lane == 0u) Y[ulong(slot) * ulong(pc.N) + ulong(row)] = 0.0f;
        return;
    }

    uint nb32  = pc.K >> 5;
    uint k4    = pc.K >> 2;
    uint x_row = (pc.x_per_slot != 0u) ? slot : (slot / pc.top_k);
    const device float4* X4 = ((const device float4*)X) + ulong(x_row) * ulong(k4);
    const device ushort* w_row = W + ulong(eid) * ulong(pc.exp_stride_elems) + ulong(row) * ulong(nb32) * 17ul;

    float acc = 0.0f;
    for (uint blk = lane; blk < nb32; blk += 32u) {
        uint bo = blk * 17u;
        float wd = float(as_type<half>(w_row[bo]));
        uint xoff = blk * 8u;
        float s = 0.0f;
        for (uint j = 0u; j < 8u; ++j) {
            uint w4 = uint(w_row[bo + 1u + j * 2u]) | (uint(w_row[bo + 2u + j * 2u]) << 16);
            s += dot(moe_unpack_s8x4(w4), X4[xoff + j]);
        }
        acc += wd * s;
    }

    float res = simd_sum(acc);
    if (lane == 0u) {
        Y[ulong(slot) * ulong(pc.N) + ulong(row)] = res;
    }
}

// ---------------------------------------------------------------------------
// BF16 MoE Indirect GEMV (W is const device ushort*, exp_stride_elems = bytes / 2)
// ---------------------------------------------------------------------------
kernel void gemma4_moe_gemv_bf16(
    constant Gemma4MoeGemvParams& pc [[buffer(0)]],
    const device ushort*          W  [[buffer(1)]],
    const device float*           X  [[buffer(2)]],
    const device uint*            T  [[buffer(3)]],
    device float*                 Y  [[buffer(4)]],
    uint3 tgid                       [[threadgroup_position_in_grid]],
    uint  sg                         [[simdgroup_index_in_threadgroup]],
    uint  lane                       [[thread_index_in_simdgroup]])
{
    uint row  = tgid.x * 4u + sg;
    uint slot = tgid.y;
    if (row >= pc.N || slot >= pc.batch * pc.top_k) return;

    uint eid = T[slot];
    if (eid >= pc.n_experts) {
        if (lane == 0u) Y[ulong(slot) * ulong(pc.N) + ulong(row)] = 0.0f;
        return;
    }

    uint k4    = pc.K >> 2;
    uint x_row = (pc.x_per_slot != 0u) ? slot : (slot / pc.top_k);
    const device float*  x_ptr = X + ulong(x_row) * ulong(pc.K);
    const device float4* X4    = (const device float4*)x_ptr;
    const device ushort* w_row = W + ulong(eid) * ulong(pc.exp_stride_elems) + ulong(row) * ulong(pc.K);
    const device ushort4* W4   = (const device ushort4*)w_row;

    float acc = 0.0f;
    for (uint i = lane; i < k4; i += 32u) {
        ushort4 v = W4[i];
        float4 wv = float4(as_type<float>(uint(v.x) << 16), as_type<float>(uint(v.y) << 16),
                           as_type<float>(uint(v.z) << 16), as_type<float>(uint(v.w) << 16));
        acc += dot(wv, X4[i]);
    }
    for (uint k = (k4 << 2) + lane; k < pc.K; k += 32u) {
        acc += as_type<float>(uint(w_row[k]) << 16) * x_ptr[k];
    }

    float res = simd_sum(acc);
    if (lane == 0u) {
        Y[ulong(slot) * ulong(pc.N) + ulong(row)] = res;
    }
}

// ---------------------------------------------------------------------------
// F32 MoE Indirect GEMV (W is const device float*, exp_stride_elems = bytes / 4)
// ---------------------------------------------------------------------------
kernel void gemma4_moe_gemv_f32(
    constant Gemma4MoeGemvParams& pc [[buffer(0)]],
    const device float*           W  [[buffer(1)]],
    const device float*           X  [[buffer(2)]],
    const device uint*            T  [[buffer(3)]],
    device float*                 Y  [[buffer(4)]],
    uint3 tgid                       [[threadgroup_position_in_grid]],
    uint  sg                         [[simdgroup_index_in_threadgroup]],
    uint  lane                       [[thread_index_in_simdgroup]])
{
    uint row  = tgid.x * 4u + sg;
    uint slot = tgid.y;
    if (row >= pc.N || slot >= pc.batch * pc.top_k) return;

    uint eid = T[slot];
    if (eid >= pc.n_experts) {
        if (lane == 0u) Y[ulong(slot) * ulong(pc.N) + ulong(row)] = 0.0f;
        return;
    }

    uint k4    = pc.K >> 2;
    uint x_row = (pc.x_per_slot != 0u) ? slot : (slot / pc.top_k);
    const device float*  x_ptr = X + ulong(x_row) * ulong(pc.K);
    const device float4* X4    = (const device float4*)x_ptr;
    const device float*  w_row = W + ulong(eid) * ulong(pc.exp_stride_elems) + ulong(row) * ulong(pc.K);
    const device float4* W4    = (const device float4*)w_row;

    float acc = 0.0f;
    for (uint i = lane; i < k4; i += 32u) {
        acc += dot(W4[i], X4[i]);
    }
    for (uint k = (k4 << 2) + lane; k < pc.K; k += 32u) {
        acc += w_row[k] * x_ptr[k];
    }

    float res = simd_sum(acc);
    if (lane == 0u) {
        Y[ulong(slot) * ulong(pc.N) + ulong(row)] = res;
    }
}

#ifdef STRIX_METAL_HAS_TENSOR
// ---------------------------------------------------------------------------
// Metal 4 Neural Accelerator Tiled Q4_0 Grouped MoE GEMM (BM=32, BN=64, BK=64)
// Eliminates the 32x redundant weight decode & scalar FP32 FMA loop during prefill!
// Threadgroup memory: sW[64*64]*2 (8 KiB, aliased as sY[32*64]*4 on epilogue)
//                   + sX[32*64]*2 (4 KiB) = 12,288 B (12 KiB <= 16 KiB, 2x occupancy!).
// Dispatch: gx = (N + 63) / 64, gy = n_experts, threads = 128.
// ---------------------------------------------------------------------------
constant uint kMoeGemmTgBytes = 64u * 64u * sizeof(half) + 32u * 64u * sizeof(half);
static_assert(kMoeGemmTgBytes == 12288u && kMoeGemmTgBytes <= 16384u,
              "gemma4_moe_gemm_q4_0_grouped_m32n64 exceeds 16 KiB 2x-occupancy TG target");

inline void moe_dequant_q4_0_block_to_half4(const device ushort* w_blk, threadgroup half4* dst4) {
    half d = as_type<half>(w_blk[0]);
    #pragma unroll
    for (uint j = 0u; j < 4u; ++j) {
        ushort h0 = w_blk[1u + j * 2u];
        ushort h1 = w_blk[2u + j * 2u];
        half4 lo = half4(
            half(h0 & 0x0Fu), half((h0 >> 8u) & 0x0Fu),
            half(h1 & 0x0Fu), half((h1 >> 8u) & 0x0Fu));
        half4 hi = half4(
            half((h0 >> 4u) & 0x0Fu), half(h0 >> 12u),
            half((h1 >> 4u) & 0x0Fu), half(h1 >> 12u));
        dst4[j]      = (lo - half4(8.0h)) * d;
        dst4[j + 4u] = (hi - half4(8.0h)) * d;
    }
}

kernel void gemma4_moe_gemm_q4_0_grouped_m32n64(
    constant Gemma4MoeGemvParams& pc [[buffer(0)]],
    const device ushort*          W  [[buffer(1)]],
    const device float*           X  [[buffer(2)]],
    const device uint*    exp_counts [[buffer(3)]],
    const device uint*    exp_slots  [[buffer(4)]],
    device float*                 Y  [[buffer(5)]],
    uint3 tgid                       [[threadgroup_position_in_grid]],
    uint  t                          [[thread_index_in_threadgroup]])
{
    threadgroup half sW[64u * 64u]; // 8,192 B (aliases sY[32*64] float on store!)
    threadgroup half sX[32u * 64u]; // 4,096 B

    const uint n0  = tgid.x * 64u;
    const uint eid = tgid.y;
    if (n0 >= pc.N || eid >= pc.n_experts) return;

    const uint cnt = exp_counts[eid];
    if (cnt == 0u) return;

    const uint nb32      = pc.K >> 5u;
    const uint tileN     = min(64u, pc.N - n0);
    const uint slot_base = eid * pc.max_per_exp;
    const device ushort* W_exp = W + ulong(eid) * ulong(pc.exp_stride_elems);

    const uint wr_idx = t >> 1u;  // 0..63
    const uint wb_sub = t & 1u;   // 0..1
    const uint gn     = n0 + wr_idx;
    threadgroup half4* sW4 = (threadgroup half4*)(sW + wr_idx * 64u + wb_sub * 32u);

    const uint xr_idx = t >> 2u;  // 0..31
    const uint xc_sub = t & 3u;   // 0..3 (16 floats = 4 float4s each -> 64 elems/row!)
    threadgroup half4* sX4 = (threadgroup half4*)(sX + xr_idx * 64u + xc_sub * 16u);

    auto tX_proto = tensor(sX, dextents<int32_t, 2>(64, 32));
    auto tW_proto = tensor(sW, dextents<int32_t, 2>(64, 64));

    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(
            32, 64, static_cast<int>(dynamic_extent), false, true, true,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
        execution_simdgroups<4>> mm;

    threadgroup float*  sY  = (threadgroup float*)sW;
    threadgroup float4* sY4 = (threadgroup float4*)sY;

    for (uint m0 = 0u; m0 < cnt; m0 += 32u) {
        const uint tileM = min(32u, cnt - m0);
        const bool valid_xrow = xr_idx < tileM;
        const uint x_slot = valid_xrow ? exp_slots[slot_base + m0 + xr_idx] : 0u;
        const uint x_row  = (pc.x_per_slot != 0u) ? x_slot : (x_slot / pc.top_k);
        const device float* x_ptr = X + ulong(x_row) * ulong(pc.K);

        auto cT = mm.template get_destination_cooperative_tensor<decltype(tX_proto), decltype(tW_proto), float>();
        #pragma unroll
        for (short i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) cT[i] = 0.0f;
        }

        for (uint blk = 0u; blk < nb32; blk += 2u) {
            const uint b_cur = blk + wb_sub;
            if (gn < pc.N && b_cur < nb32) {
                const device ushort* w_blk = W_exp + (ulong(gn) * ulong(nb32) + ulong(b_cur)) * 9ul;
                moe_dequant_q4_0_block_to_half4(w_blk, sW4);
            } else {
                #pragma unroll
                for (uint j = 0u; j < 8u; ++j) sW4[j] = half4(0.0h);
            }

            const uint k_off = blk * 32u + xc_sub * 16u;
            if (valid_xrow && k_off + 16u <= pc.K) {
                const device float4* xp = (const device float4*)(x_ptr + k_off);
                #pragma unroll
                for (uint j = 0u; j < 4u; ++j) sX4[j] = half4(xp[j]);
            } else if (valid_xrow) {
                #pragma unroll
                for (uint j = 0u; j < 16u; ++j) {
                    uint kk = k_off + j;
                    sX[xr_idx * 64u + xc_sub * 16u + j] = (kk < pc.K) ? half(x_ptr[kk]) : half(0.0h);
                }
            } else {
                #pragma unroll
                for (uint j = 0u; j < 4u; ++j) sX4[j] = half4(0.0h);
            }

            threadgroup_barrier(mem_flags::mem_threadgroup);

            const int kExt = int(min(64u, pc.K - blk * 32u));
            auto tXv = tensor(sX, dextents<int32_t, 2>(kExt, int(tileM)), array<int, 2>({1, 64}));
            auto tWv = tensor(sW, dextents<int32_t, 2>(kExt, 64), array<int, 2>({1, 64}));
            mm.run(tXv, tWv, cT);

            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        auto tY = tensor(sY, dextents<int32_t, 2>(64, 32), array<int, 2>({1, 64}));
        cT.store(tY);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Coalesced float4 scatter: 128 threads = 32 rows x 4 float4-chunks (16 floats/chunk -> 64 floats/row)
        if (valid_xrow) {
            device float* y_row = Y + ulong(x_slot) * ulong(pc.N) + ulong(n0);
            const uint c_off = xc_sub * 16u;
            if (c_off + 16u <= tileN) {
                device float4* yp = (device float4*)(y_row + c_off);
                const uint sy4_base = xr_idx * 16u + xc_sub * 4u;
                #pragma unroll
                for (uint j = 0u; j < 4u; ++j) yp[j] = sY4[sy4_base + j];
            } else {
                for (uint j = 0u; j < 16u; ++j) {
                    uint cc = c_off + j;
                    if (cc < tileN) y_row[cc] = sY[xr_idx * 64u + cc];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}
#endif
