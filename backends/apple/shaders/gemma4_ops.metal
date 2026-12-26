// Apple Silicon Metal Compute Kernel: Gemma 4 General GPU Ops
// Port of shaders/gemma4_ops.comp (modes 0..4):
//   mode 0: rms_norm (optional norm_w [flags & 1], post_scale_vec [flags & 4], scalar mul f1)
//     Dispatch: threadgroups = (batch, 1, 1), threadsPerThreadgroup = (256, 1, 1)
//   mode 1: per_head_norm_rope (sub_op bit0: do_norm, bit1: do_rope; optional norm_w [flags & 1], rope_freqs [flags & 2], node_pos [flags & 8])
//     Dispatch: threadgroups = (batch * n_heads, 1, 1), threadsPerThreadgroup = (256, 1, 1)
//   mode 2: kv_scatter (sub_op==0) / kv_commit (sub_op==1)
//     Dispatch: threadgroups = ((batch * kv_dim + 255) / 256, 1, 1), threadsPerThreadgroup = (256, 1, 1)
//   mode 3: elementwise (sub_op 0=add, 1=scale, 2=softcap, 3=scaled_acc, 4=zero)
//     Dispatch: threadgroups = ((p0 + 255) / 256, 1, 1), threadsPerThreadgroup = (256, 1, 1)
//   mode 4: router_softmax_topk (single-thread exact tie-break parity with CPU)
//     Dispatch: threadgroups = (batch, 1, 1), threadsPerThreadgroup = (256, 1, 1)
//
// Threadgroup memory audit:
//   sRed[8] = 8 * 4 B = 32 bytes (<= 32,768 bytes Apple Silicon cap).

#include <metal_stdlib>
#include <metal_simdgroup>
using namespace metal;

struct Gemma4OpsParams {
    uint  mode;
    uint  sub_op;
    uint  p0;
    uint  p1;
    uint  p2;
    uint  p3;
    uint  flags; // bit0: has_b, bit1: has_c, bit2: has_d, bit3: has_e
    uint  _pad;
    float f0;
    float f1;
};

constant uint kGemma4OpsTgBytes = 8u * sizeof(float);
static_assert(kGemma4OpsTgBytes == 32u && kGemma4OpsTgBytes <= 32768u,
              "gemma4_ops exceeds 32 KiB threadgroup cap");

inline float wg_sum_ops(float v, uint t, uint sg, uint lane, threadgroup float sRed[8]) {
    float s = simd_sum(v);
    if (lane == 0u) sRed[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = (t < 8u) ? sRed[t] : 0.0f;
    tot = simd_sum(tot);
    if (t == 0u) sRed[0] = tot;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return sRed[0];
}

kernel void gemma4_ops(
    constant Gemma4OpsParams& pc [[buffer(0)]],
    device float* buf_a          [[buffer(1)]],
    device float* buf_b          [[buffer(2)]],
    device float* buf_c          [[buffer(3)]],
    device float* buf_d          [[buffer(4)]],
    device float* buf_e          [[buffer(5)]],
    uint3 tgid                   [[threadgroup_position_in_grid]],
    uint3 tid_grid               [[thread_position_in_grid]],
    uint  t                      [[thread_index_in_threadgroup]],
    uint  sg                     [[simdgroup_index_in_threadgroup]],
    uint  lane                   [[thread_index_in_simdgroup]])
{
    threadgroup float sRed[8]; // 32 bytes
    bool hasB = (pc.flags & 1u) != 0u;
    bool hasC = (pc.flags & 2u) != 0u;
    bool hasD = (pc.flags & 4u) != 0u;
    bool hasE = (pc.flags & 8u) != 0u;

    // Mode 0: RMSNorm
    if (pc.mode == 0u) {
        uint b = tgid.x;
        if (b >= pc.p1) return;
        uint dim = pc.p0;
        uint base = b * dim;

        float ss = 0.0f;
        for (uint i = t; i < dim; i += 256u) {
            float v = buf_a[base + i];
            ss += v * v;
        }
        float invRms = rsqrt(wg_sum_ops(ss, t, sg, lane, sRed) / float(dim) + pc.f0);
        float mul = pc.f1;
        for (uint i = t; i < dim; i += 256u) {
            float y = buf_a[base + i] * invRms * mul;
            if (hasB) y *= buf_b[i];
            if (hasD) y *= buf_d[i];
            buf_c[base + i] = y;
        }
        return;
    }

    // Mode 1: Per-head RMSNorm + NeoX RoPE (optional p-RoPE frequencies)
    if (pc.mode == 1u) {
        uint wg      = tgid.x;
        uint headDim = pc.p0;
        uint nHeads  = pc.p1;
        uint tok     = wg / nHeads;
        uint h       = wg - tok * nHeads;
        uint base    = (tok * nHeads + h) * headDim;

        bool doNorm = (pc.sub_op & 1u) != 0u;
        bool doRope = (pc.sub_op & 2u) != 0u;

        if (doNorm) {
            float ss = 0.0f;
            for (uint i = t; i < headDim; i += 256u) {
                float v = buf_a[base + i];
                ss += v * v;
            }
            float invRms = rsqrt(wg_sum_ops(ss, t, sg, lane, sRed) / float(headDim) + pc.f0);
            for (uint i = t; i < headDim; i += 256u) {
                float y = buf_a[base + i] * invRms;
                if (hasB) y *= buf_b[i];
                buf_a[base + i] = y;
            }
            threadgroup_barrier(mem_flags::mem_device);
        }

        if (doRope) {
            uint ropeDim = (pc.p2 > 0u && pc.p2 <= headDim) ? pc.p2 : headDim;
            uint halfDim = ropeDim >> 1u;
            const device uint* npos = (const device uint*)buf_e;
            uint pos = hasE ? npos[tok] : (pc.p3 + tok);
            float freqBase = pc.f1;

            for (uint i = t; i < halfDim; i += 256u) {
                float exponent = float(2u * i) / float(ropeDim);
                float baseFreq = 1.0f / pow(freqBase, exponent);
                float freq = baseFreq;
                if (hasC) {
                    float rf = buf_c[i];
                    if (rf != 0.0f) freq = baseFreq / rf;
                }
                float theta = float(pos) * freq;
                float c = cos(theta);
                float s = sin(theta);
                float v0 = buf_a[base + i];
                float v1 = buf_a[base + i + halfDim];
                buf_a[base + i]           = v0 * c - v1 * s;
                buf_a[base + i + halfDim] = v0 * s + v1 * c;
            }
        }
        return;
    }

    // Mode 2: KV scatter & DraftTree KV commit (flags bit 4 = kv_fp16 storage in cache/verify buffers)
    if (pc.mode == 2u) {
        uint gid   = tid_grid.x;
        uint kvDim = pc.p0;
        uint count = pc.p1;
        uint total = count * kvDim;
        if (gid >= total) return;

        uint tok = gid / kvDim;
        uint d   = gid - tok * kvDim;
        const device uint* idx_buf = (const device uint*)buf_e;
        bool kvFp16  = (pc.flags & 16u) != 0u;
        bool srcFp16 = (pc.flags & 32u) != 0u;

        if (pc.sub_op == 0u) {
            uint dstSlot = tok;
            if (pc.p3 != 0xFFFFFFFFu) {
                uint pos = hasE ? idx_buf[tok] : (pc.p3 + tok);
                dstSlot = (pc.p2 > 0u) ? (pos % pc.p2) : pos;
            }
            ulong dstIdx = ulong(dstSlot) * ulong(kvDim) + ulong(d);
            if (kvFp16) {
                if (srcFp16) {
                    ((device half*)buf_c)[dstIdx] = ((const device half*)buf_a)[gid];
                    ((device half*)buf_d)[dstIdx] = ((const device half*)buf_b)[gid];
                } else {
                    ((device half*)buf_c)[dstIdx] = half(buf_a[gid]);
                    ((device half*)buf_d)[dstIdx] = half(buf_b[gid]);
                }
            } else {
                buf_c[dstIdx] = buf_a[gid];
                buf_d[dstIdx] = buf_b[gid];
            }
        } else {
            uint srcNode = idx_buf[tok];
            uint dstPos  = pc.p3 + tok;
            uint dstSlot = (pc.p2 > 0u) ? (dstPos % pc.p2) : dstPos;
            ulong srcIdx = ulong(srcNode) * ulong(kvDim) + ulong(d);
            ulong dstIdx = ulong(dstSlot) * ulong(kvDim) + ulong(d);
            if (kvFp16) {
                ((device half*)buf_c)[dstIdx] = ((const device half*)buf_a)[srcIdx];
                ((device half*)buf_d)[dstIdx] = ((const device half*)buf_b)[srcIdx];
            } else {
                buf_c[dstIdx] = buf_a[srcIdx];
                buf_d[dstIdx] = buf_b[srcIdx];
            }
        }
        return;
    }

    // Mode 3: Elementwise
    if (pc.mode == 3u) {
        uint gid = tid_grid.x;
        if (gid >= pc.p0) return;

        if (pc.sub_op == 0u) {
            buf_c[gid] = buf_a[gid] + buf_b[gid];
        } else if (pc.sub_op == 1u) {
            buf_c[gid] = buf_a[gid] * pc.f0;
        } else if (pc.sub_op == 2u) {
            float cap = pc.f0;
            if (cap > 0.0f) {
                float r = buf_a[gid] / cap;
                if (r > 15.0f) buf_c[gid] = cap;
                else if (r < -15.0f) buf_c[gid] = -cap;
                else buf_c[gid] = cap * tanh(r);
            } else {
                buf_c[gid] = buf_a[gid];
            }
        } else if (pc.sub_op == 3u) {
            float w = pc.f0;
            if (hasB) w *= buf_b[0];
            buf_c[gid] += buf_a[gid] * w;
        } else if (pc.sub_op == 4u) {
            buf_c[gid] = 0.0f;
        }
        return;
    }

    // Mode 4: Router Softmax + Top-K with renormalization
    if (pc.mode == 4u) {
        if (t != 0u) return;
        uint b = tgid.x;
        if (b >= pc.p2) return;

        uint nExp = pc.p0;
        uint topK = min(pc.p1, nExp);
        uint lOff = b * nExp;
        uint kOff = b * pc.p1;
        device uint* outIds = (device uint*)buf_c;

        float mx = buf_a[lOff] + (hasB ? buf_b[0] : 0.0f);
        for (uint e = 1u; e < nExp; ++e) {
            float v = buf_a[lOff + e] + (hasB ? buf_b[e] : 0.0f);
            if (v > mx) mx = v;
        }
        float sum = 0.0f;
        for (uint e = 0u; e < nExp; ++e) {
            float v = buf_a[lOff + e] + (hasB ? buf_b[e] : 0.0f);
            float p = exp(v - mx);
            buf_e[lOff + e] = p;
            sum += p;
        }
        float invSum = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
        for (uint e = 0u; e < nExp; ++e) {
            buf_e[lOff + e] *= invSum;
        }

        float wSum = 0.0f;
        for (uint k = 0u; k < topK; ++k) {
            float bestP = -1.0f;
            uint  bestE = 0u;
            for (uint e = 0u; e < nExp; ++e) {
                float p = buf_e[lOff + e];
                if (p > bestP) {
                    bestP = p;
                    bestE = e;
                }
            }
            outIds[kOff + k] = bestE;
            buf_d[kOff + k]  = (bestP > 0.0f) ? bestP : 0.0f;
            wSum += (bestP > 0.0f) ? bestP : 0.0f;
            buf_e[lOff + bestE] = -2.0f;
        }
        if (wSum > 0.0f) {
            float invW = 1.0f / wSum;
            for (uint k = 0u; k < topK; ++k) {
                buf_d[kOff + k] *= invW;
            }
        }
    }
}
