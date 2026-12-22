// Apple Silicon Metal Compute Kernel: 16-Node Zero-Copy TreeWY Speculative DeltaNet Verify + Deferred Commit
// Matches shaders/gdn_tree_wy_verify.comp widened to DraftTree::kMaxNodes = 16.
//
// Threadgroup memory audit (EXACT compile-time enforced <= 32,768 bytes Apple Silicon cap):
//   sQ[16][32]   float4 : 16 * 32 * 16 =  8,192 bytes
//   sK[16][32]   float4 : 16 * 32 * 16 =  8,192 bytes
//   sKK[16][16]  float  : 16 * 16 *  4 =  1,024 bytes
//   sKQ[16][16]  float  : 16 * 16 *  4 =  1,024 bytes
//   sGamma[16]   float  :      16 *  4 =     64 bytes
//   sParent[16]  int    :      16 *  4 =     64 bytes
//   TOTAL                             = 18,560 bytes (18.125 KiB <= 32.00 KiB cap)
//
// Dispatch: threadgroups = (1024, 1, 1), threadsPerThreadgroup = (128, 1, 1) (4 simdgroups x 32 lanes).

#include <metal_stdlib>
#include <metal_simdgroup>
using namespace metal;

struct GdnTreeWyParams {
    uint mode;     // 0 = non-mutating verify, 1 = fused deferred commit
    uint n_nodes;  // K in mode 0 (1..16), n_accept in mode 1 (1..16)
    uint flags;    // bit 0: bf16_state
    uint _pad;
};

constant uint kGdnTreeMaxNodes = 16u;
constant uint kGdnTreeWyTgBytes =
      (16u * 32u * sizeof(float4)) // sQ
    + (16u * 32u * sizeof(float4)) // sK
    + (16u * 16u * sizeof(float))  // sKK
    + (16u * 16u * sizeof(float))  // sKQ
    + (16u * sizeof(float))        // sGamma
    + (16u * sizeof(int));         // sParent

static_assert(kGdnTreeWyTgBytes == 18560u && kGdnTreeWyTgBytes <= 32768u,
              "gdn_tree_wy_verify threadgroup memory exceeds 32 KiB Apple Silicon limit!");

inline float4 load_bf16x4(const device uint2* B, uint idx) {
    uint2 p = B[idx];
    return float4(
        as_type<float>((p.x & 0xFFFFu) << 16),
        as_type<float>(p.x & 0xFFFF0000u),
        as_type<float>((p.y & 0xFFFFu) << 16),
        as_type<float>(p.y & 0xFFFF0000u)
    );
}

inline void store_bf16x4(device uint2* B, uint idx, float4 v) {
    uint u0 = as_type<uint>(v.x), u1 = as_type<uint>(v.y);
    uint u2 = as_type<uint>(v.z), u3 = as_type<uint>(v.w);
    u0 = (u0 + 0x7FFFu + ((u0 >> 16) & 1u)) >> 16;
    u1 = (u1 + 0x7FFFu + ((u1 >> 16) & 1u)) >> 16;
    u2 = (u2 + 0x7FFFu + ((u2 >> 16) & 1u)) >> 16;
    u3 = (u3 + 0x7FFFu + ((u3 >> 16) & 1u)) >> 16;
    B[idx] = uint2((u0 & 0xFFFFu) | (u1 << 16), (u2 & 0xFFFFu) | (u3 << 16));
}

kernel void gdn_tree_wy_verify(
    constant GdnTreeWyParams& pc         [[buffer(0)]],
    const device float4*      conv_out4  [[buffer(1)]], // [K, 8192] F32 (aliased as float4 / float)
    const device float*       ba         [[buffer(2)]], // [K, 64] F32
    device float4*            state      [[buffer(3)]], // [32, 128, 128] F32 or BF16
    device float*             y_out      [[buffer(4)]], // [K, 4096] F32
    device float*             tree_u     [[buffer(5)]], // [max_k, 32, 128] F32
    device float4*            tree_k     [[buffer(6)]], // [max_k, 16, 128] F32
    device float*             tree_gamma [[buffer(7)]], // [max_k, 32] F32
    const device int*         path_buf   [[buffer(8)]], // mode0: tree_parents[K], mode1: accept_path[m]
    uint3 tgid                           [[threadgroup_position_in_grid]],
    uint  sg                             [[simdgroup_index_in_threadgroup]],
    uint  lane                           [[thread_index_in_simdgroup]])
{
    threadgroup float4 sQ[16][32];
    threadgroup float4 sK[16][32];
    threadgroup float  sKK[16][16];
    threadgroup float  sKQ[16][16];
    threadgroup float  sGamma[16];
    threadgroup int    sParent[16];

    uint sgGlobal = tgid.x * 4u + sg; // 0..4095
    uint h        = sgGlobal >> 7;    // 0..31 V-head
    uint i        = sgGlobal & 127u;  // 0..127 value row
    uint ih       = h & 15u;          // h % 16

    uint stateIdx = (h * 128u + i) * 32u + lane;
    bool useBf16  = (pc.flags & 1u) != 0u;
    const device uint2* state_bf16_ro = (const device uint2*)state;
    device uint2*       state_bf16_rw = (device uint2*)state;

    float4 s0 = useBf16 ? load_bf16x4(state_bf16_ro, stateIdx) : state[stateIdx];

    uint K = min(pc.n_nodes, kGdnTreeMaxNodes);
    if (K == 0u) return;

    if (pc.mode == 0u) {
        const device float* conv_f = (const device float*)conv_out4;
        const float INV_SQRT_128 = 0.08838834764831844f;

        for (uint t = sg; t < K; t += 4u) {
            float4 qt = conv_out4[t * 2048u + ih * 32u + lane];
            float4 kt = conv_out4[t * 2048u + 512u + ih * 32u + lane];
            sQ[t][lane] = qt;
            sK[t][lane] = kt;
            if (h < 16u && (tgid.x & 31u) == 0u) {
                tree_k[(t * 16u + ih) * 32u + lane] = kt;
            }
        }
        if (sg == 0u && lane == 0u) {
            for (uint t = 0u; t < K; ++t) {
                int p = path_buf[t];
                sParent[t] = p;
                float dec = ba[t * 64u + 32u + h];
                float g = (p >= 0 && uint(p) < t) ? (sGamma[uint(p)] * dec) : dec;
                sGamma[t] = g;
                if ((tgid.x & 31u) == 0u) tree_gamma[t * 32u + h] = g;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint t = sg; t < K; t += 4u) {
            float4 kt = sK[t][lane];
            float4 qt = sQ[t][lane];
            float kqt = simd_sum(dot(kt, qt));
            if (lane == 0u) sKQ[t][t] = kqt;
            int anc = sParent[t];
            for (uint step = 0u; step < 16u && anc >= 0; ++step) {
                uint j = uint(anc);
                if (j >= K) break;
                float4 kj = sK[j][lane];
                float kk = simd_sum(dot(kj, kt));
                float kq = simd_sum(dot(kj, qt));
                if (lane == 0u) {
                    sKK[j][t] = kk;
                    sKQ[j][t] = kq;
                }
                anc = sParent[j];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float u[16];
        for (uint t = 0u; t < K; ++t) {
            float At   = simd_sum(dot(s0, sK[t][lane]));
            float Bt   = simd_sum(dot(s0, sQ[t][lane]));
            float vh   = conv_f[t * 8192u + 4096u + h * 128u + i];
            float beta = ba[t * 64u + h];
            float gt   = sGamma[t];

            float acc_u = 0.0f;
            float acc_o = 0.0f;
            int anc = sParent[t];
            for (uint step = 0u; step < 16u && anc >= 0; ++step) {
                uint j = uint(anc);
                if (j >= t) break;
                float ratio = gt / max(sGamma[j], 1e-30f);
                float ru = ratio * u[j];
                acc_u = fma(ru, sKK[j][t], acc_u);
                acc_o = fma(ru, sKQ[j][t], acc_o);
                anc = sParent[j];
            }
            float ut = beta * (vh - gt * At - acc_u);
            u[t] = ut;
            float ot = (gt * Bt + acc_o + sKQ[t][t] * ut) * INV_SQRT_128;

            if (lane == 0u) {
                y_out[t * 4096u + h * 128u + i] = ot;
                tree_u[(t * 32u + h) * 128u + i] = ut;
            }
        }
    } else {
        // Mode 1: Fused Deferred Commit of accepted path[0..K-1]
        uint last = uint(path_buf[K - 1u]);
        float g_final = tree_gamma[last * 32u + h];
        float4 s = s0 * g_final;
        for (uint idx = 0u; idx < K; ++idx) {
            uint t = uint(path_buf[idx]);
            float gt = tree_gamma[t * 32u + h];
            float scale = g_final / max(gt, 1e-30f);
            float ut = tree_u[(t * 32u + h) * 128u + i];
            float4 kt = tree_k[(t * 16u + ih) * 32u + lane];
            s = fma(float4(ut * scale), kt, s);
        }
        if (useBf16) store_bf16x4(state_bf16_rw, stateIdx, s);
        else         state[stateIdx] = s;
    }
}
