#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace strix {

// ============================================================================
// XAttention (64x64 Residue-Class-Tiled Antidiagonal Block-Sparse Prefill)
// Matches shaders/flash_xattn_tiled.comp (MODE=0 dense, MODE=1 tiled scorer,
// MODE=2 sparse block-list FlashAttention; HD in {128, 512}, STRIDE in {8, 16}).
// Recommended default on Gemma 4 26B global layers (5,11,17,23,29):
//   keep_ratio = 0.20..0.30, stride = 16, min_seq_len = 4096.
// ============================================================================
struct XAttentionConfig {
    bool     enabled     = false;
    float    keep_ratio  = 0.20f; // fraction of causal 64-tok blocks retained [0.05..1.0]
    uint32_t stride      = 16u;   // antidiagonal stride (8 or 16)
    uint32_t min_seq_len = 4096u; // below this threshold, dense causal attention runs
};

struct PcXAttentionTiled {
    uint64_t q_addr;     // [T, n_qh, HD] float16
    uint64_t k_addr;     // [T, n_kvh, HD] float16
    uint64_t v_addr;     // [T, n_kvh, HD] float16
    uint64_t out_addr;   // [T, n_qh, HD] float32 (MODE 0/2)
    uint64_t score_addr; // [n_qh, n_blk, n_blk] float32 (MODE 1)
    uint64_t keep_addr;  // [n_qh, n_blk, k_keep] uint32 (MODE 2)
    uint32_t T;
    uint32_t n_qh;
    uint32_t n_kvh;
    uint32_t n_blk;
    uint32_t k_keep;
    float    scale;
    uint32_t tq_off;
    uint32_t qb_off;
};
static_assert(sizeof(PcXAttentionTiled) == 80, "PcXAttentionTiled must match flash_xattn_tiled.comp");

struct PcXAttnPrep {
    uint64_t src_addr;    // MODE 0: F32 Q | MODE 1: F32 scores [n_qh, n_blk_chunk, n_blk]
    uint64_t dst_addr;    // MODE 0: FP16 Q | MODE 1: U32 keep [n_qh, n_blk_chunk, k_keep]
    uint32_t count;       // MODE 0: float element count | MODE 1: n_blk
    uint32_t n_blk_chunk;
    uint32_t qb_off;
    uint32_t k_keep;
    uint32_t _pad0;
    uint32_t _pad1;
};
static_assert(sizeof(PcXAttnPrep) == 40, "PcXAttnPrep must match xattn_prep.comp");

struct PcGemma4AttnXAttnWmma {
    uint64_t q_addr;       // [batch, n_heads, head_dim] F32
    uint64_t k_cache_addr; // [T, n_kv_heads, head_dim] FP16
    uint64_t v_cache_addr; // [T, n_kv_heads, head_dim] FP16
    uint64_t out_addr;     // [batch, n_heads, head_dim] F32
    uint64_t keep_addr;    // [n_heads, n_blk_chunk, k_keep] uint32
    uint32_t n_heads;
    uint32_t n_kv_heads;
    uint32_t base_pos;     // multiple of 64
    uint32_t batch;
    uint32_t n_blk;
    uint32_t qb_off;
    uint32_t k_keep;
    float    attn_scale;
    float    softcap;
    uint32_t _pad0;
};
static_assert(sizeof(PcGemma4AttnXAttnWmma) == 80, "PcGemma4AttnXAttnWmma must match gemma4_attn_xattn_wmma.comp");

inline uint32_t compute_xattention_k_keep(uint32_t n_blk, float keep_ratio) noexcept {
    if (n_blk == 0u) return 0u;
    const float r = std::clamp(keep_ratio, 0.05f, 1.0f);
    const uint32_t k = static_cast<uint32_t>(std::max(1.0f, std::ceil(static_cast<float>(n_blk) * r)));
    return std::min<uint32_t>(n_blk, std::max<uint32_t>(std::min<uint32_t>(n_blk, 2u), k));
}

// Builds sorted keep-block list for query block `qb` from antidiagonal scores `scores[0..qb]`.
// Always keeps sink block 0 and local causal diagonal block `qb`, then fills remaining budget
// with highest-scoring blocks (deterministic tie-break by smaller block index).
inline void select_xattention_keep_blocks(const float* scores,
                                          uint32_t qb,
                                          uint32_t k_keep,
                                          uint32_t* out_keep) {
    if (!scores || !out_keep || k_keep == 0u) return;
    const uint32_t n_avail = qb + 1u;
    if (n_avail <= k_keep) {
        for (uint32_t i = 0; i < n_avail; ++i) out_keep[i] = i;
        for (uint32_t i = n_avail; i < k_keep; ++i) out_keep[i] = qb + 1u; // skipped by (kb > qb)
        return;
    }

    uint32_t filled = 0u;
    out_keep[filled++] = 0u; // attention sink block
    if (qb != 0u && filled < k_keep) {
        out_keep[filled++] = qb; // local causal diagonal block
    }

    const uint32_t rem = k_keep - filled;
    if (rem > 0u) {
        std::vector<uint32_t> cands;
        cands.reserve(qb);
        for (uint32_t kb = 1u; kb < qb; ++kb) cands.push_back(kb);
        const uint32_t take = std::min<uint32_t>(rem, static_cast<uint32_t>(cands.size()));
        std::partial_sort(cands.begin(), cands.begin() + take, cands.end(),
                          [scores](uint32_t a, uint32_t b) {
                              return scores[a] != scores[b] ? (scores[a] > scores[b]) : (a < b);
                          });
        for (uint32_t i = 0; i < take; ++i) {
            out_keep[filled++] = cands[i];
        }
    }
    std::sort(out_keep, out_keep + filled);
    for (uint32_t i = filled; i < k_keep; ++i) out_keep[i] = qb + 1u;
}

} // namespace strix
