#include "strix/htq2_format.h"
#include "strix/qwen4_model.h"

#include <algorithm>
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <unordered_map>

namespace strix {

namespace {

inline uint32_t ggml_to_qtype(GgmlType t) {
    switch (t) {
        case GgmlType::Q4_K: return 0u;
        case GgmlType::Q5_K: return 1u;
        case GgmlType::Q6_K: return 2u;
        case GgmlType::Q8_0: return 3u;
        case GgmlType::Q3_K: return 4u;
        case GgmlType::Q2_K: return 5u;
        default: return 0xFFFFFFFFu;
    }
}

inline size_t tensor_row_bytes(GgmlType t, uint32_t k) {
    switch (t) {
        case GgmlType::Q2_K: return (size_t(k) >> 8) * 84u;
        case GgmlType::Q3_K: return (size_t(k) >> 8) * 110u;
        case GgmlType::Q4_K: return (size_t(k) >> 8) * 144u;
        case GgmlType::Q5_K: return (size_t(k) >> 8) * 176u;
        case GgmlType::Q6_K: return (size_t(k) >> 8) * 210u;
        case GgmlType::Q8_0: return (size_t(k) >> 5) * 34u;
        case GgmlType::BF16: return size_t(k) * 2u;
        case GgmlType::F16:  return size_t(k) * 2u;
        case GgmlType::F32:  return size_t(k) * 4u;
        default: return 0;
    }
}

// ============================================================================
// Exact std430 / GLSL push-constant structs (all uint64_t fields first -> zero padding)
// ============================================================================

struct PcQuantQ8 {
    uint64_t x_addr;
    uint64_t xq_addr;
    uint64_t xds_addr;
    uint32_t K;
    uint32_t B;
};
static_assert(sizeof(PcQuantQ8) == 32);

struct PcGemvQ {
    uint64_t w_addr;
    uint64_t xq_addr;
    uint64_t xds_addr;
    uint64_t y_addr;
    uint32_t K;
    uint32_t N;
    uint32_t B;
    uint32_t flags;
};
static_assert(sizeof(PcGemvQ) == 48);

struct PcGemvF {
    uint64_t w_addr;
    uint64_t x_addr;
    uint64_t y_addr;
    uint32_t K;
    uint32_t N;
    uint32_t B;
    uint32_t flags;
};
static_assert(sizeof(PcGemvF) == 40);

struct PcHcMix {
    uint64_t a_addr;
    uint64_t b_addr;
    uint64_t c_addr;
    uint64_t d_addr;
    uint64_t e_addr;
    uint32_t mode;
    uint32_t p0;
    uint32_t p1;
    uint32_t p2;
    float    eps;
    uint32_t _pad;
};
static_assert(sizeof(PcHcMix) == 64);

struct PcRank1Steer {
    uint64_t y_addr;
    uint64_t v_addr;
    uint32_t d_model;
    uint32_t _pad;
};

struct PcHcCombine {
    uint64_t res_hc_addr;
    uint64_t block_out_addr;
    uint64_t lo_inj_addr;
    uint64_t w_norm_addr;
    uint64_t xn_addr;
    uint32_t inj_offset;
    uint32_t lo_inj_stride;
    uint32_t d_model;
    uint32_t hc;
    uint32_t batch;
    float    eps;
    uint32_t _pad;
};
static_assert(sizeof(PcHcCombine) == 72);

struct PcPleInject {
    uint64_t a_addr;
    uint64_t b_addr;
    uint64_t c_addr;
    uint64_t d_addr;
    uint64_t e_addr;
    uint64_t f_addr;
    uint64_t g_addr;
    uint64_t h_addr;
    uint32_t mode;
    uint32_t d_model;
    uint32_t hc;
    uint32_t batch;
    uint32_t flags;
    float    eps;
};
static_assert(sizeof(PcPleInject) == 88);

struct PcGdnConv {
    uint64_t qkvz_addr;
    uint64_t conv_w_addr;
    uint64_t conv_st_addr;
    uint64_t conv_out_addr;
    uint64_t ba_addr;
    uint64_t ssm_a_addr;
    uint64_t ssm_dt_addr;
    uint64_t conv_snap_addr;
    uint64_t tree_parents_addr;
    uint32_t mode;
    uint32_t batch;
    uint32_t flags;
    float    eps;
};
static_assert(sizeof(PcGdnConv) == 88);

struct PcGdnRec {
    uint64_t conv_out_addr;
    uint64_t ba_addr;
    uint64_t state_addr;
    uint64_t y_addr;
    uint64_t qkvz_addr;
    uint64_t ssm_norm_addr;
    uint32_t mode;
    uint32_t batch;
    uint32_t flags;
    float    eps;
};
static_assert(sizeof(PcGdnRec) == 64);

struct PcGdnTreeWy {
    uint64_t conv_out_addr;
    uint64_t ba_addr;
    uint64_t state_addr;
    uint64_t y_addr;
    uint64_t tree_u_addr;
    uint64_t tree_k_addr;
    uint64_t tree_gamma_addr;
    uint64_t path_addr;
    uint32_t mode;
    uint32_t n_nodes;
    uint32_t flags;
    uint32_t _pad;
};
static_assert(sizeof(PcGdnTreeWy) == 80);

struct PcQsaQkvRope {
    uint64_t a_addr;
    uint64_t b_addr;
    uint64_t c_addr;
    uint64_t d_addr;
    uint64_t e_addr;
    uint64_t f_addr;
    uint64_t g_addr;
    uint64_t h_addr;
    uint64_t i_addr;
    uint64_t j_addr;
    uint64_t k_addr;
    uint32_t mode;
    uint32_t start_pos;
    uint32_t batch;
    uint32_t flags;
    float    rope_base;
    float    eps;
};
static_assert(sizeof(PcQsaQkvRope) == 112);

struct PcQsaIdxTopk {
    uint64_t idx_q_addr;
    uint64_t k_pool_addr;
    uint64_t scores_addr;
    uint64_t sel_cells_addr;
    uint64_t sel_count_addr;
    uint64_t ctrl_addr;
    uint64_t k_raw_cache_addr;
    uint64_t k_norm_addr;
    uint64_t tree_parents_addr;
    uint64_t node_pos_addr;
    uint32_t mode;
    uint32_t start_pos;
    uint32_t batch;
    uint32_t max_blocks;
    uint32_t flags;
    float    rope_base;
    float    eps;
    uint32_t _pad;
};
static_assert(sizeof(PcQsaIdxTopk) == 112);

struct PcQsaAttn {
    uint64_t q_addr;
    uint64_t q_gate_addr;
    uint64_t k_cache_addr;
    uint64_t v_cache_addr;
    uint64_t sel_cells_addr;
    uint64_t sel_count_addr;
    uint64_t attn_out_addr;
    uint64_t ctrl_addr;
    uint64_t tree_parents_addr;
    uint32_t start_pos;
    uint32_t batch;
    uint32_t flags;
    uint32_t _pad;
};
static_assert(sizeof(PcQsaAttn) == 88);

struct PcMoeRouter {
    uint64_t a_addr;
    uint64_t b_addr;
    uint64_t c_addr;
    uint64_t d_addr;
    uint64_t e_addr;
    uint64_t f_addr;
    uint64_t g_addr;
    uint64_t h_addr;
    uint64_t i_addr;
    uint64_t j_addr;
    uint32_t mode;
    uint32_t batch;
    uint32_t d_model;
    uint32_t moe_ffn;
    uint32_t adaptive_k_min;
    uint32_t moe_spec_budget;
    float    adaptive_k_thr;
    uint32_t _pad;
};
static_assert(sizeof(PcMoeRouter) == 112);

struct PcMoeGateUp {
    uint64_t wg_addr;
    uint64_t wu_addr;
    uint64_t xq_addr;
    uint64_t xds_addr;
    uint64_t out_addr;
    uint64_t idx_a_addr;
    uint64_t idx_b_addr;
    uint64_t idx_c_addr;
    uint64_t idx_d_addr;
    uint64_t idx_e_addr;
    uint64_t g_exp_stride;
    uint64_t u_exp_stride;
    uint32_t K;
    uint32_t N;
    uint32_t B;
    uint32_t pad;
    uint64_t out_ds_addr;
    uint64_t pad2;
};
static_assert(sizeof(PcMoeGateUp) == 128);

struct PcMoeDown {
    uint64_t wd_addr;
    uint64_t xq_addr;
    uint64_t xds_addr;
    uint64_t out_addr;
    uint64_t idx_a_addr;
    uint64_t idx_b_addr;
    uint64_t idx_c_addr;
    uint64_t idx_d_addr;
    uint64_t sh_gate_addr;
    uint64_t d_exp_stride;
    uint64_t moe_xds_addr;
    uint64_t sh_xds_addr;
    uint32_t K;
    uint32_t N;
    uint32_t B;
    uint32_t pad;
};
static_assert(sizeof(PcMoeDown) == 112);

struct PcMoeSlab {
    uint64_t descs_addr;
    uint64_t xq_addr;
    uint64_t xds_addr;
    uint64_t out_addr;
    uint64_t aux0_addr;
    uint64_t aux1_addr;
    uint64_t aux2_addr;
    uint64_t aux3_addr;
    uint64_t cpu_miss_addr;
    uint32_t K;
    uint32_t N;
    uint32_t B;
    uint32_t n_hits;
};
static_assert(sizeof(PcMoeSlab) == 88);

struct PcLmShortlist {
    uint64_t w_addr;
    uint64_t xq_addr;
    uint64_t xds_addr;
    uint64_t out_addr;
    uint32_t K;
    uint32_t N;
};
static_assert(sizeof(PcLmShortlist) == 40);

struct PcLmIndexed {
    uint64_t w_addr;
    uint64_t xq_addr;
    uint64_t xds_addr;
    uint64_t cand_ids_addr;
    uint64_t out_addr;
    uint32_t K;
    uint32_t n_cands;
    uint32_t batch;
    uint32_t pad;
};
static_assert(sizeof(PcLmIndexed) == 56);

struct PcArgmax {
    uint64_t logits_addr;
    uint64_t out_ids_addr;
    uint64_t out_vals_addr;
    uint32_t n_cols;
    uint32_t batch;
};
static_assert(sizeof(PcArgmax) == 32);

struct PcFwht {
    uint64_t data_addr;
    uint32_t block_size;
    uint32_t total_elems;
};
static_assert(sizeof(PcFwht) == 16);

struct PcLmExtrema {
    uint64_t w_addr;
    uint64_t x_addr;
    uint64_t logits_addr;
    uint64_t chunk_vals_addr;
    uint64_t chunk_ids_addr;
    uint64_t out_ids_addr;
    uint64_t out_vals_addr;
    uint32_t K;
    uint32_t N;
    uint32_t B;
    uint32_t n_chunks;
};
static_assert(sizeof(PcLmExtrema) == 72);

inline bool parse_env_flag(const char* name, bool def_val = false) {
    const char* env = std::getenv(name);
    if (!env || env[0] == '\0') return def_val;
    if (env[0] == '0' || env[0] == 'f' || env[0] == 'F' || env[0] == 'n' || env[0] == 'N') return false;
    return true;
}

inline bool can_use_dp4a_prefill_moe(const VkRuntime* rt, const Qwen4LayerWeights& lw,
                                     const Qwen4Config& cfg, uint32_t batch) {
    if (batch < 32u || rt->caps().has_coop_matrix_f16 || !rt->caps().has_dp4a) return false;
    const uint32_t D = uint32_t(cfg.d_model);
    const uint32_t F = uint32_t(cfg.moe_ffn);
    const uint32_t SF = uint32_t(cfg.shared_ffn);
    const uint32_t qg = ggml_to_qtype(lw.ffn_gate_exps.type);
    const uint32_t qu = ggml_to_qtype(lw.ffn_up_exps.type);
    const uint32_t qd = ggml_to_qtype(lw.ffn_down_exps.type);
    const uint32_t qsg = ggml_to_qtype(lw.ffn_gate_shexp.type);
    const uint32_t qsu = ggml_to_qtype(lw.ffn_up_shexp.type);
    if (qg >= 5u || qu >= 5u || qd >= 5u || qsg >= 5u || qsu >= 5u) return false;
    const bool d_ok = ((D & 255u) == 0u) || ((qg == 3u) && (qu == 3u) && (qsg == 3u) && (qsu == 3u) && ((D & 31u) == 0u));
    const bool f_ok = ((F & 255u) == 0u) || ((qd == 3u) && ((F & 31u) == 0u));
    return d_ok && f_ok && ((F & 31u) == 0u) && ((SF & 31u) == 0u);
}

} // namespace

struct VkKernelDispatch::Impl {
    VkRuntime*  rt = nullptr;
    std::string shader_dir;
    uint32_t    sg32 = 32;

    VkComputePipeline quantize_q8_1;

    // [0]=Q4_K, [1]=Q5_K, [2]=Q6_K, [3]=Q8_0, [4]=Q3_K
    VkComputePipeline gemv_q_b1[5];
    VkComputePipeline gemv_q_b3[5];
    VkComputePipeline gemv_q_b5[5];
    VkComputePipeline gemv_q_b8[5];
    VkComputePipeline gemv_q_dp4a_b1[5];
    VkComputePipeline gemv_q_dp4a_b3[5];
    VkComputePipeline gemv_q_dp4a_b5[5];
    VkComputePipeline gemv_q_dp4a_b8[5];
    VkComputePipeline gemm_dp4a_q[5];
    VkComputePipeline gemm_wmma_q[5];
    VkComputePipeline gemm_wmma_q8_0_n16;
    VkComputePipeline gemm_wmma_q8_0_b16;
    VkComputePipeline gemv_q2_k[4]; // MAX_B = 1, 3, 5, 8 (DP4A Q2_K x Q8_1)

    // Recording-time Q8_1 cache to avoid redundant quantize_q8_1 & barriers across concurrent projections
    VkCommandBuffer q8_cb    = VK_NULL_HANDLE;
    uint64_t        q8_src   = 0ul;
    uint64_t        q8_dst_q = 0ul;
    uint32_t        q8_k     = 0u;
    uint32_t        q8_b     = 0u;

    void invalidate_q8() { q8_src = 0ul; }

    void ensure_q8(VkCommandBuffer cb, uint64_t src_f32, uint64_t dst_q, uint64_t dst_ds, uint32_t k, uint32_t b) {
        if (q8_cb == cb && q8_src == src_f32 && q8_dst_q == dst_q && q8_k == k && q8_b == b) return;
        PcQuantQ8 pc{src_f32, dst_q, dst_ds, k, b};
        uint32_t total_blk = b * (k >> 5);
        rt->cmd_dispatch(cb, quantize_q8_1, &pc, sizeof(pc), (total_blk + 31u) >> 5);
        rt->cmd_barrier_compute(cb);
        q8_cb = cb; q8_src = src_f32; q8_dst_q = dst_q; q8_k = k; q8_b = b;
    }

    VkComputePipeline gemv_bf16_b1;
    VkComputePipeline gemv_bf16_b3;
    VkComputePipeline gemv_bf16_b5;
    VkComputePipeline gemv_bf16_b8;
    VkComputePipeline gemm_wmma_bf16;

    VkComputePipeline gemv_f32_b1;
    VkComputePipeline gemv_f32_b3;
    VkComputePipeline gemv_f32_b5;
    VkComputePipeline gemv_f32_b8;
    VkComputePipeline gemm_wmma_f32;

    VkComputePipeline hc_mix;
    VkComputePipeline hc_combine;
    VkComputePipeline rank1_steer;
    VkComputePipeline ple_inject;
    VkComputePipeline gdn_conv_silu_l2;
    VkComputePipeline gdn_recurrence;
    VkComputePipeline gdn_chunk_prefill;
    VkComputePipeline gdn_chunk_prefill_c16;
    VkComputePipeline gdn_tree_wy;
    bool              use_chunk_gdn = true;
    bool              use_chunk_gdn_c16 = true;
    bool              use_shared_overlap = true;
    bool              use_lmhead_extrema = true;
    bool              use_moe_b1_fused   = true; // B=1 Variant 2A (!had_down): MODE 5 routed Q8_1 + parallel sh_act quantize
    VkComputePipeline qsa_qkv_rope[2];
    VkComputePipeline qsa_indexer_topk[3]; // [0]: QSA_ROWS=1, [1]: QSA_ROWS=8, [2]: QSA_ROWS=16
    VkComputePipeline qsa_flash_attn[2];     // [0]: FP16 KV, [1]: INT8 KV
    VkComputePipeline qsa_flash_attn_gqa[2]; // [0]: FP16 KV, [1]: INT8 KV
    VkComputePipeline moe_router;

    // Keyed by (chunk << 12) | (mode << 8) | (qg << 4) | qu
    std::unordered_map<uint32_t, VkComputePipeline> moe_gate_up;
    // Keyed by (qsh << 4) | qd (MODE=0 fully fused B=1 routed+shared+combine)
    std::unordered_map<uint32_t, VkComputePipeline> moe_down_single;
    // Keyed by (mode << 8) | (qa << 4) | qb (Strata dynamic per-expert VRAM slab dispatch)
    std::unordered_map<uint32_t, VkComputePipeline> moe_slab_pipes;
    std::unordered_map<uint32_t, VkComputePipeline> moe_slab_grouped_pipes;
    std::unordered_map<uint32_t, VkComputePipeline> moe_dual_prec_pipes;
    std::unordered_map<uint32_t, VkComputePipeline> moe_dual_prec_grp_pipes;
    // [chunkIdx: 0=3, 1=5, 2=8][qtype 0..4] (MODE=1 grouped indirect)
    VkComputePipeline moe_down_grp[3][5];
    VkComputePipeline moe_down_wmma[5];         // MODE=3 FP16 WMMA prefill (B >= 32)
    VkComputePipeline moe_down_dp4a_prefill[5]; // MODE=4 RDNA2 DP4A tiled prefill (B >= 32, !coopmat)
    VkComputePipeline moe_combine;

    VkComputePipeline lm_head_shortlist;
    VkComputePipeline lm_head_indexed[5];
    VkComputePipeline lm_head_extrema_s1[2][4];      // [0=Q6_K, 1=Q8_0][MAX_B: 1,3,5,8] Direct FP32
    VkComputePipeline lm_head_extrema_s2;
    VkComputePipeline argmax;
    VkComputePipeline fwht;
    VkComputePipeline wht64_q8_64;
    VkComputePipeline flatquant_kronecker;
    VkComputePipeline htq2_moe_swiglu;
    VkComputePipeline htq2_moe_swiglu_dp4a;
    VkComputePipeline htq2_moe_down;
    VkComputePipeline htq2_moe_down_dp4a;
    VkComputePipeline htq2_moe_combine;
    VkComputePipeline htq2_eora_proj_a;
    VkComputePipeline htq2_eora_swiglu;
    VkComputePipeline htq2_eora_down;
    std::unordered_map<uint32_t, VkComputePipeline> htq2_eora_pipes; // keyed by (cold_fmt << 4) | mode
    uint32_t          htq2_rows_per_wg = 4u;

    bool load_pipe(VkComputePipeline& dst, const char* name, uint32_t pc_bytes,
                   uint32_t req_sg, const std::vector<VkSpecEntry>& specs, std::string* err) {
        std::string path = shader_dir + "/" + name + ".spv";
        dst = rt->create_pipeline_from_file(path, pc_bytes, req_sg, specs, err);
        return dst.valid();
    }

    const char* moe_gate_up_shader() const {
        return rt->caps().has_coop_matrix_f16 ? "moe_fused_gate_up_swiglu" : "moe_fused_gate_up_swiglu_nocoop";
    }

    const char* moe_down_shader() const {
        return rt->caps().has_coop_matrix_f16 ? "moe_fused_down_combine" : "moe_fused_down_combine_nocoop";
    }

    std::mutex pipe_cache_mu;

    const VkComputePipeline& get_moe_gate_up(uint32_t qg, uint32_t qu, uint32_t mode, uint32_t max_chunk, uint32_t use_dp4a = 0u) {
        std::lock_guard<std::mutex> lk(pipe_cache_mu);
        uint32_t key = (use_dp4a << 16) | (max_chunk << 12) | (mode << 8) | (qg << 4) | qu;
        auto it = moe_gate_up.find(key);
        if (it != moe_gate_up.end()) return it->second;
        VkComputePipeline p;
        std::string err;
        if (!load_pipe(p, moe_gate_up_shader(), sizeof(PcMoeGateUp), sg32,
                       {{0, qg}, {1, qu}, {2, mode}, {3, max_chunk}, {4, use_dp4a}}, &err) ||
            p.pipeline == VK_NULL_HANDLE) {
            static const VkComputePipeline kNull{};
            return kNull;
        }
        auto [ins, _] = moe_gate_up.emplace(key, std::move(p));
        return ins->second;
    }

    const VkComputePipeline& get_moe_down_single(uint32_t qd, uint32_t qsh, uint32_t use_dp4a = 1u) {
        std::lock_guard<std::mutex> lk(pipe_cache_mu);
        uint32_t key = (use_dp4a << 8) | (qsh << 4) | qd;
        auto it = moe_down_single.find(key);
        if (it != moe_down_single.end()) return it->second;
        VkComputePipeline p;
        std::string err;
        if (!load_pipe(p, moe_down_shader(), sizeof(PcMoeDown), sg32,
                       {{0, qd}, {1, 0u}, {2, 1u}, {3, qsh}, {4, use_dp4a}}, &err) ||
            p.pipeline == VK_NULL_HANDLE) {
            static const VkComputePipeline kNull{};
            return kNull;
        }
        auto [ins, _] = moe_down_single.emplace(key, std::move(p));
        return ins->second;
    }

    const VkComputePipeline& get_moe_slab(uint32_t qa, uint32_t qb, uint32_t mode) {
        std::lock_guard<std::mutex> lk(pipe_cache_mu);
        const uint32_t key = (mode << 8) | (qa << 4) | qb;
        auto it = moe_slab_pipes.find(key);
        if (it != moe_slab_pipes.end()) return it->second;
        VkComputePipeline p;
        std::string err;
        if (!load_pipe(p, "moe_slab_dispatch", sizeof(PcMoeSlab), sg32,
                       {{0, qa}, {1, qb}, {2, mode}}, &err) ||
            p.pipeline == VK_NULL_HANDLE) {
            static const VkComputePipeline kNull{};
            return kNull;
        }
        auto [ins, _] = moe_slab_pipes.emplace(key, std::move(p));
        return ins->second;
    }

    struct PcMoeSlabGrouped {
        uint64_t groups_addr;
        uint64_t xq_addr;
        uint64_t xds_addr;
        uint64_t out_addr;
        uint64_t aux0_addr;
        uint32_t gate_off;
        uint32_t up_off;
        uint32_t down_off;
        uint32_t K;
        uint32_t N;
        uint32_t num_groups;
        uint32_t _pad;
    };
    static_assert(sizeof(PcMoeSlabGrouped) == 72, "PcMoeSlabGrouped must match GLSL std430 layout (72 B)");

    struct PcMoeDualPrecDirect {
        uint64_t bda_table_addr;
        uint64_t topk_ids_addr;
        uint64_t topk_wts_addr;
        uint64_t topk_ak_addr;
        uint64_t xq_addr;
        uint64_t xds_addr;
        uint64_t out_addr;
        uint64_t aux0_addr;
        uint64_t aux1_addr;
        uint64_t aux2_addr;
        uint64_t sh_act_q_addr;
        uint64_t sh_act_ds_addr;
        uint64_t sh_gate_addr;
        uint32_t K;
        uint32_t N;
        uint32_t B;
        uint32_t topk;
        uint32_t q8_sc_off;
        uint32_t slab_off0;
    };
    static_assert(sizeof(PcMoeDualPrecDirect) == 128, "PcMoeDualPrecDirect must match GLSL std430 layout (128 B)");

    struct PcMoeDualPrecGrouped {
        uint64_t bda_table_addr;
        uint64_t grp_exp_addr;
        uint64_t grp_start_addr;
        uint64_t grp_cnt_addr;
        uint64_t sorted_pairs_addr;
        uint64_t sorted_toks_addr;
        uint64_t xq_addr;
        uint64_t xds_addr;
        uint64_t out_addr;
        uint64_t aux0_addr;
        uint64_t htq2_x_addr;
        uint64_t htq2_mid_addr;
        uint64_t eora_z_addr;
        uint32_t K;
        uint32_t N;
        uint32_t q8_sc_off;
        uint32_t slab_off0;
    };
    static_assert(sizeof(PcMoeDualPrecGrouped) == 120, "PcMoeDualPrecGrouped must match GLSL std430 layout (120 B)");

    const VkComputePipeline& get_htq2_eora_pipe(uint32_t mode, uint32_t cold_fmt = 0u) {
        if (cold_fmt == 0u) {
            if (mode == 0u) return htq2_eora_proj_a;
            if (mode == 1u) return htq2_eora_swiglu;
            if (mode == 2u) return htq2_eora_down;
        }
        std::lock_guard<std::mutex> lk(pipe_cache_mu);
        const uint32_t key = (cold_fmt << 4) | mode;
        auto it = htq2_eora_pipes.find(key);
        if (it != htq2_eora_pipes.end()) return it->second;
        VkComputePipeline p;
        std::string err;
        if (!load_pipe(p, "htq2_eora_moe", sizeof(PcHtq2EoraMoe), 32u,
                       {{0, mode}, {1, cold_fmt}}, &err) ||
            p.pipeline == VK_NULL_HANDLE) {
            static const VkComputePipeline kNull{};
            return kNull;
        }
        auto [ins, _] = htq2_eora_pipes.emplace(key, std::move(p));
        return ins->second;
    }

    const VkComputePipeline& get_moe_dual_prec_grp(uint32_t qg, uint32_t qu, uint32_t qd, uint32_t mode, uint32_t cold_fmt = 0u) {
        std::lock_guard<std::mutex> lk(pipe_cache_mu);
        const uint32_t key = (cold_fmt << 16) | (mode << 12) | (qd << 8) | (qu << 4) | qg;
        auto it = moe_dual_prec_grp_pipes.find(key);
        if (it != moe_dual_prec_grp_pipes.end()) return it->second;
        VkComputePipeline p;
        std::string err;
        if (!load_pipe(p, "moe_dual_prec_grouped", sizeof(PcMoeDualPrecGrouped), sg32,
                       {{0, qg}, {1, qu}, {2, qd}, {3, mode}, {4, cold_fmt}}, &err) ||
            p.pipeline == VK_NULL_HANDLE) {
            static const VkComputePipeline kNull{};
            return kNull;
        }
        auto [ins, _] = moe_dual_prec_grp_pipes.emplace(key, std::move(p));
        return ins->second;
    }

    const VkComputePipeline& get_moe_dual_prec(uint32_t qg, uint32_t qu, uint32_t qd, uint32_t qshd, uint32_t mode, uint32_t cold_fmt = 0u) {
        std::lock_guard<std::mutex> lk(pipe_cache_mu);
        const uint32_t key = (cold_fmt << 20) | (mode << 16) | (qshd << 12) | (qd << 8) | (qu << 4) | qg;
        auto it = moe_dual_prec_pipes.find(key);
        if (it != moe_dual_prec_pipes.end()) return it->second;
        VkComputePipeline p;
        std::string err;
        if (!load_pipe(p, "moe_dual_prec_direct", sizeof(PcMoeDualPrecDirect), sg32,
                       {{0, qg}, {1, qu}, {2, qd}, {3, qshd}, {4, mode}, {5, cold_fmt}}, &err) ||
            p.pipeline == VK_NULL_HANDLE) {
            static const VkComputePipeline kNull{};
            return kNull;
        }
        auto [ins, _] = moe_dual_prec_pipes.emplace(key, std::move(p));
        return ins->second;
    }

    const VkComputePipeline& get_moe_slab_grouped(uint32_t qa, uint32_t qb, uint32_t mode) {
        std::lock_guard<std::mutex> lk(pipe_cache_mu);
        const uint32_t key = (mode << 8) | (qa << 4) | qb;
        auto it = moe_slab_grouped_pipes.find(key);
        if (it != moe_slab_grouped_pipes.end()) return it->second;
        VkComputePipeline p;
        std::string err;
        if (!load_pipe(p, "moe_slab_grouped", sizeof(PcMoeSlabGrouped), sg32,
                       {{0, qa}, {1, qb}, {2, mode}}, &err) ||
            p.pipeline == VK_NULL_HANDLE) {
            static const VkComputePipeline kNull{};
            return kNull;
        }
        auto [ins, _] = moe_slab_grouped_pipes.emplace(key, std::move(p));
        return ins->second;
    }

    void destroy_all() {
        if (!rt) return;
        auto d = [&](VkComputePipeline& p) { rt->destroy_pipeline(p); };
        d(quantize_q8_1);
        for (int i = 0; i < 5; ++i) {
            d(gemv_q_b1[i]);
            d(gemv_q_b3[i]);
            d(gemv_q_b5[i]);
            d(gemv_q_b8[i]);
            d(gemv_q_dp4a_b1[i]);
            d(gemv_q_dp4a_b3[i]);
            d(gemv_q_dp4a_b5[i]);
            d(gemv_q_dp4a_b8[i]);
            d(gemm_dp4a_q[i]);
            d(gemm_wmma_q[i]);
            for (int c = 0; c < 3; ++c) d(moe_down_grp[c][i]);
            d(moe_down_wmma[i]);
            d(moe_down_dp4a_prefill[i]);
            d(lm_head_indexed[i]);
        }
        for (int b = 0; b < 4; ++b) {
            d(gemv_q2_k[b]);
            d(lm_head_extrema_s1[0][b]);
            d(lm_head_extrema_s1[1][b]);
        }
        d(gemm_wmma_q8_0_n16);
        d(gemm_wmma_q8_0_b16);
        d(lm_head_extrema_s2);
        d(gemv_bf16_b1); d(gemv_bf16_b3); d(gemv_bf16_b5); d(gemv_bf16_b8); d(gemm_wmma_bf16);
        d(gemv_f32_b1);  d(gemv_f32_b3);  d(gemv_f32_b5);  d(gemv_f32_b8);  d(gemm_wmma_f32);
        d(hc_mix); d(hc_combine); d(rank1_steer); d(ple_inject);
        d(gdn_conv_silu_l2); d(gdn_recurrence); d(gdn_chunk_prefill); d(gdn_chunk_prefill_c16); d(gdn_tree_wy);
        for (int i = 0; i < 2; ++i) {
            d(qsa_qkv_rope[i]); d(qsa_flash_attn[i]); d(qsa_flash_attn_gqa[i]);
        }
        for (int i = 0; i < 3; ++i) d(qsa_indexer_topk[i]);
        d(moe_router); d(moe_combine);
        for (auto& kv : moe_gate_up) d(kv.second);
        moe_gate_up.clear();
        for (auto& kv : moe_down_single) d(kv.second);
        moe_down_single.clear();
        for (auto& kv : moe_slab_pipes) d(kv.second);
        moe_slab_pipes.clear();
        for (auto& kv : moe_slab_grouped_pipes) d(kv.second);
        moe_slab_grouped_pipes.clear();
        for (auto& kv : moe_dual_prec_pipes) d(kv.second);
        moe_dual_prec_pipes.clear();
        for (auto& kv : moe_dual_prec_grp_pipes) d(kv.second);
        moe_dual_prec_grp_pipes.clear();
        d(lm_head_shortlist); d(argmax); d(fwht); d(wht64_q8_64);
        d(flatquant_kronecker); d(htq2_moe_swiglu); d(htq2_moe_swiglu_dp4a);
        d(htq2_moe_down); d(htq2_moe_down_dp4a); d(htq2_moe_combine);
        d(htq2_eora_proj_a); d(htq2_eora_swiglu); d(htq2_eora_down);
        for (auto& kv : htq2_eora_pipes) d(kv.second);
        htq2_eora_pipes.clear();
    }
};

VkKernelDispatch::~VkKernelDispatch() {
    destroy();
}

void VkKernelDispatch::destroy() {
    if (impl_) {
        impl_->destroy_all();
        delete impl_;
        impl_ = nullptr;
    }
}

bool VkKernelDispatch::init(VkRuntime* rt, const std::string& shader_dir, std::string* err) {
    destroy();
    impl_ = new Impl();
    impl_->rt = rt;
    impl_->shader_dir = shader_dir.empty() ? std::string(STRIX_DEFAULT_SHADER_DIR) : shader_dir;
    impl_->sg32 = rt->caps().has_subgroup_size_ctrl ? 32u : 0u;

    const uint32_t sg = impl_->sg32;
    auto& I = *impl_;

    if (!I.load_pipe(I.quantize_q8_1, "quantize_q8_1", sizeof(PcQuantQ8), sg, {}, err)) return false;

    const char* gemv_names[5] = {"gemv_q4_k", "gemv_q5_k", "gemv_q6_k", "gemv_q8_0", "gemv_q4_k"};
    const char* wmma_names[5] = {"gemm_wmma_q4_k", "gemm_wmma_q5_k", "gemm_wmma_q6_k", "gemm_wmma_q8_0", "gemm_wmma_q4_k"};
    const uint32_t chunks[4]  = {1u, 3u, 5u, 8u};
    auto make_gemv_specs = [](uint32_t q, uint32_t max_b, uint32_t use_dp4a) -> std::vector<VkSpecEntry> {
        if (q == 0u) return {{0, max_b}, {1, 0u}, {2, use_dp4a}};
        if (q == 4u) return {{0, max_b}, {1, 1u}, {2, use_dp4a}};
        return {{0, max_b}, {1, use_dp4a}};
    };
    for (uint32_t q = 0; q < 5; ++q) {
        if (!I.load_pipe(I.gemv_q_b1[q], gemv_names[q], sizeof(PcGemvQ), sg, make_gemv_specs(q, 1u, 0u), err)) return false;
        if (!I.load_pipe(I.gemv_q_b3[q], gemv_names[q], sizeof(PcGemvQ), sg, make_gemv_specs(q, 3u, 0u), err)) return false;
        if (!I.load_pipe(I.gemv_q_b5[q], gemv_names[q], sizeof(PcGemvQ), sg, make_gemv_specs(q, 5u, 0u), err)) return false;
        if (!I.load_pipe(I.gemv_q_b8[q], gemv_names[q], sizeof(PcGemvQ), sg, make_gemv_specs(q, 8u, 0u), err)) return false;
        if (!I.load_pipe(I.gemv_q_dp4a_b1[q], gemv_names[q], sizeof(PcGemvQ), sg, make_gemv_specs(q, 1u, 1u), err)) return false;
        if (!I.load_pipe(I.gemv_q_dp4a_b3[q], gemv_names[q], sizeof(PcGemvQ), sg, make_gemv_specs(q, 3u, 1u), err)) return false;
        if (!I.load_pipe(I.gemv_q_dp4a_b5[q], gemv_names[q], sizeof(PcGemvQ), sg, make_gemv_specs(q, 5u, 1u), err)) return false;
        if (!I.load_pipe(I.gemv_q_dp4a_b8[q], gemv_names[q], sizeof(PcGemvQ), sg, make_gemv_specs(q, 8u, 1u), err)) return false;
        if (!I.load_pipe(I.gemm_dp4a_q[q], "gemm_dp4a_q", sizeof(PcGemvQ), sg, {{0, q}}, err)) return false;
        if (rt->caps().has_coop_matrix_f16) {
            std::vector<VkSpecEntry> sw = (q == 4u) ? std::vector<VkSpecEntry>{{0, 1u}} : std::vector<VkSpecEntry>{};
            if (!I.load_pipe(I.gemm_wmma_q[q], wmma_names[q], sizeof(PcGemvQ), sg, sw, err)) return false;
            if (q == 3u) {
                std::string n16_err, b16_err;
                (void)I.load_pipe(I.gemm_wmma_q8_0_n16, "gemm_wmma_q8_0_n16", sizeof(PcGemvQ), sg, {}, &n16_err);
                (void)I.load_pipe(I.gemm_wmma_q8_0_b16, "gemm_wmma_q8_0_b16", sizeof(PcLmExtrema), sg, {}, &b16_err);
            }
        }
        if (!I.load_pipe(I.moe_down_grp[0][q], I.moe_down_shader(), sizeof(PcMoeDown), sg, {{0, q}, {1, 1u}, {2, 3u}, {3, 3u}, {4, 1u}}, err)) return false;
        if (!I.load_pipe(I.moe_down_grp[1][q], I.moe_down_shader(), sizeof(PcMoeDown), sg, {{0, q}, {1, 1u}, {2, 5u}, {3, 3u}, {4, 1u}}, err)) return false;
        if (!I.load_pipe(I.moe_down_grp[2][q], I.moe_down_shader(), sizeof(PcMoeDown), sg, {{0, q}, {1, 1u}, {2, 8u}, {3, 3u}, {4, 1u}}, err)) return false;
        if (rt->caps().has_coop_matrix_f16) {
            if (!I.load_pipe(I.moe_down_wmma[q], "moe_fused_down_combine", sizeof(PcMoeDown), sg, {{0, q}, {1, 3u}, {2, 1u}, {3, 3u}, {4, 0u}}, err)) return false;
        } else if (rt->caps().has_dp4a) {
            if (!I.load_pipe(I.moe_down_dp4a_prefill[q], I.moe_down_shader(), sizeof(PcMoeDown), sg, {{0, q}, {1, 4u}, {2, 1u}, {3, 3u}, {4, 1u}}, err)) return false;
        }
        if (!I.load_pipe(I.lm_head_indexed[q], "lm_head_indexed", sizeof(PcLmIndexed), sg, {{0, q}}, err)) return false;
    }

    for (uint32_t bi = 0; bi < 4u; ++bi) {
        if (rt->caps().has_dp4a) {
            if (!I.load_pipe(I.gemv_q2_k[bi], "gemv_q2_k", sizeof(PcGemvQ), sg, {{0, chunks[bi]}}, err)) return false;
        }
        if (!I.load_pipe(I.lm_head_extrema_s1[0][bi], "lm_head_extrema", sizeof(PcLmExtrema), sg, {{0, chunks[bi]}, {1, 2u}, {2, 0u}}, err)) return false;
        if (!I.load_pipe(I.lm_head_extrema_s1[1][bi], "lm_head_extrema", sizeof(PcLmExtrema), sg, {{0, chunks[bi]}, {1, 3u}, {2, 0u}}, err)) return false;
    }
    if (!I.load_pipe(I.lm_head_extrema_s2, "lm_head_extrema", sizeof(PcLmExtrema), sg, {{0, 1u}, {1, 2u}, {2, 1u}}, err)) return false;

    if (!I.load_pipe(I.gemv_bf16_b1, "gemv_bf16", sizeof(PcGemvF), sg, {{0, 1u}}, err)) return false;
    if (!I.load_pipe(I.gemv_bf16_b3, "gemv_bf16", sizeof(PcGemvF), sg, {{0, 3u}}, err)) return false;
    if (!I.load_pipe(I.gemv_bf16_b5, "gemv_bf16", sizeof(PcGemvF), sg, {{0, 5u}}, err)) return false;
    if (!I.load_pipe(I.gemv_bf16_b8, "gemv_bf16", sizeof(PcGemvF), sg, {{0, 8u}}, err)) return false;
    if (rt->caps().has_coop_matrix_f16) {
        if (!I.load_pipe(I.gemm_wmma_bf16, "gemm_wmma_bf16", sizeof(PcGemvF), sg, {{0, 0u}}, err)) return false;
        if (!I.load_pipe(I.gemm_wmma_f32,  "gemm_wmma_bf16", sizeof(PcGemvF), sg, {{0, 1u}}, err)) return false;
    }

    if (!I.load_pipe(I.gemv_f32_b1, "gemv_f32", sizeof(PcGemvF), sg, {{0, 1u}}, err)) return false;
    if (!I.load_pipe(I.gemv_f32_b3, "gemv_f32", sizeof(PcGemvF), sg, {{0, 3u}}, err)) return false;
    if (!I.load_pipe(I.gemv_f32_b5, "gemv_f32", sizeof(PcGemvF), sg, {{0, 5u}}, err)) return false;
    if (!I.load_pipe(I.gemv_f32_b8, "gemv_f32", sizeof(PcGemvF), sg, {{0, 8u}}, err)) return false;

    if (!I.load_pipe(I.hc_mix,             "hc_mix",                sizeof(PcHcMix),      sg, {}, err)) return false;
    if (!I.load_pipe(I.hc_combine,         "hc_combine",            sizeof(PcHcCombine),  sg, {}, err)) return false;
    if (!I.load_pipe(I.rank1_steer,        "rank1_steer",           sizeof(PcRank1Steer), sg, {}, err)) return false;
    if (!I.load_pipe(I.ple_inject,         "ple_inject",            sizeof(PcPleInject),  sg, {}, err)) return false;
    if (!I.load_pipe(I.gdn_conv_silu_l2,   "gdn_conv_silu_l2",      sizeof(PcGdnConv),    sg, {}, err)) return false;
    if (!I.load_pipe(I.gdn_recurrence,     "gdn_recurrence_single", sizeof(PcGdnRec),     sg, {}, err)) return false;
    if (rt->caps().has_coop_matrix_f16) {
        if (rt->caps().max_compute_shared_memory >= 49152u) {
            if (!I.load_pipe(I.gdn_chunk_prefill, "gdn_chunk_prefill", sizeof(PcGdnRec), sg, {{0, 0u}}, err)) return false;
        }
        if (!I.load_pipe(I.gdn_chunk_prefill_c16, "gdn_chunk_prefill", sizeof(PcGdnRec), sg, {{0, 1u}}, err)) return false;
    }
    {
        const char* env = std::getenv("STRIX_CHUNK_GDN");
        if (env && (env[0] == '0' || env[0] == 'f' || env[0] == 'F' || env[0] == 'n' || env[0] == 'N')) {
            I.use_chunk_gdn = false;
        } else {
            I.use_chunk_gdn = true;
        }
        const char* c16_env = std::getenv("STRIX_GDN_C16");
        if (c16_env && (c16_env[0] == '0' || c16_env[0] == 'f' || c16_env[0] == 'F' || c16_env[0] == 'n' || c16_env[0] == 'N')) {
            I.use_chunk_gdn_c16 = false;
        } else {
            I.use_chunk_gdn_c16 = true;
        }
    }
    if (!I.load_pipe(I.gdn_tree_wy,        "gdn_tree_wy_verify",    sizeof(PcGdnTreeWy),  sg, {}, err)) return false;
    if (!I.load_pipe(I.qsa_qkv_rope[0],       "qsa_qkv_rope",          sizeof(PcQsaQkvRope), sg, {{0, 0u}}, err)) return false;
    if (!I.load_pipe(I.qsa_qkv_rope[1],       "qsa_qkv_rope",          sizeof(PcQsaQkvRope), sg, {{0, 1u}}, err)) return false;
    if (!I.load_pipe(I.qsa_indexer_topk[0],   "qsa_indexer_topk",      sizeof(PcQsaIdxTopk), sg, {{0, 1u}}, err)) return false;
    if (!I.load_pipe(I.qsa_indexer_topk[1],   "qsa_indexer_topk",      sizeof(PcQsaIdxTopk), sg, {{0, 8u}}, err)) return false;
    if (!I.load_pipe(I.qsa_indexer_topk[2],   "qsa_indexer_topk",      sizeof(PcQsaIdxTopk), sg, {{0, 16u}}, err)) return false;
    if (!I.load_pipe(I.qsa_flash_attn[0],     "qsa_flash_attn",        sizeof(PcQsaAttn),    sg, {{0, 0u}, {1, 128u}, {2, 0u}}, err)) return false;
    if (!I.load_pipe(I.qsa_flash_attn[1],     "qsa_flash_attn",        sizeof(PcQsaAttn),    sg, {{0, 0u}, {1, 128u}, {2, 1u}}, err)) return false;
    if (!I.load_pipe(I.qsa_flash_attn_gqa[0], "qsa_flash_attn",        sizeof(PcQsaAttn),    sg, {{0, 1u}, {1, 256u}, {2, 0u}}, err)) return false;
    if (!I.load_pipe(I.qsa_flash_attn_gqa[1], "qsa_flash_attn",        sizeof(PcQsaAttn),    sg, {{0, 1u}, {1, 256u}, {2, 1u}}, err)) return false;
    if (!I.load_pipe(I.moe_router,         "moe_router",            sizeof(PcMoeRouter),  sg, {}, err)) return false;
    if (!I.load_pipe(I.moe_combine,        I.moe_down_shader(),     sizeof(PcMoeDown),    sg, {{0, 0u}, {1, 2u}, {2, 1u}, {3, 3u}}, err)) return false;

    // Pre-warm common MoE gate+up & single-token fused down combinations (DP4A for B<32, WMMA for B>=32)
    for (uint32_t q = 0; q < 5; ++q) {
        if (!I.get_moe_gate_up(q, q, 0u, 1u, 1u).valid()) { if (err) *err = "Failed moe_gate_up m0"; return false; }
        if (!I.get_moe_gate_up(q, q, 5u, 1u, 1u).valid()) { if (err) *err = "Failed moe_gate_up m5"; return false; }
        if (!I.get_moe_gate_up(q, q, 7u, 1u, 1u).valid()) { if (err) *err = "Failed moe_gate_up m7"; return false; }
        if (!I.get_moe_gate_up(q, q, 1u, 3u, 1u).valid()) { if (err) *err = "Failed moe_gate_up m1c3"; return false; }
        if (!I.get_moe_gate_up(q, q, 1u, 5u, 1u).valid()) { if (err) *err = "Failed moe_gate_up m1c5"; return false; }
        if (!I.get_moe_gate_up(q, q, 1u, 8u, 1u).valid()) { if (err) *err = "Failed moe_gate_up m1c8"; return false; }
        for (uint32_t c : chunks) {
            if (!I.get_moe_gate_up(q, q, 2u, c, 1u).valid()) { if (err) *err = "Failed moe_gate_up m2"; return false; }
        }
        if (rt->caps().has_coop_matrix_f16) {
            if (!I.get_moe_gate_up(q, q, 3u, 1u, 0u).valid()) { if (err) *err = "Failed moe_gate_up m3"; return false; }
            if (!I.get_moe_gate_up(q, q, 4u, 1u, 0u).valid()) { if (err) *err = "Failed moe_gate_up m4"; return false; }
        } else if (rt->caps().has_dp4a) {
            if (!I.get_moe_gate_up(q, q, 8u, 1u, 1u).valid()) { if (err) *err = "Failed moe_gate_up m8"; return false; }
            if (!I.get_moe_gate_up(q, q, 9u, 1u, 1u).valid()) { if (err) *err = "Failed moe_gate_up m9"; return false; }
        }
        if (!I.get_moe_down_single(q, 3u, 1u).valid()) { if (err) *err = "Failed moe_down_single q8"; return false; }
        if (!I.get_moe_down_single(q, 1u, 1u).valid()) { if (err) *err = "Failed moe_down_single q5k"; return false; }
    }

    I.use_shared_overlap = parse_env_flag("STRIX_SHARED_OVERLAP", true);
    I.use_lmhead_extrema = parse_env_flag("STRIX_LMHEAD_EXTREMA", true);
    I.use_moe_b1_fused   = parse_env_flag("STRIX_MOE_B1_FUSED", true);
    if (!I.use_shared_overlap || !I.use_lmhead_extrema || !I.use_moe_b1_fused) {
        std::fprintf(stderr,
                     "[strix] overrides: shared_overlap=%d lmhead_extrema=%d moe_b1_fused=%d\n",
                     I.use_shared_overlap ? 1 : 0, I.use_lmhead_extrema ? 1 : 0,
                     I.use_moe_b1_fused ? 1 : 0);
    }

    if (!I.load_pipe(I.lm_head_shortlist, "lm_head_shortlist", sizeof(PcLmShortlist), sg, {}, err)) return false;
    if (!I.load_pipe(I.argmax,            "argmax",            sizeof(PcArgmax),      sg, {}, err)) return false;
    if (!I.load_pipe(I.fwht,              "fwht",              sizeof(PcFwht),        sg, {}, err)) return false;

    const auto& caps = rt->caps();
    const uint32_t htq2_req_sg = (caps.has_subgroup_size_ctrl && caps.min_subgroup_size <= 32u && caps.max_subgroup_size >= 32u) ? 32u : 0u;
    const uint32_t htq2_eff_sg = (htq2_req_sg == 32u) ? 32u : std::max(1u, caps.subgroup_size);
    I.htq2_rows_per_wg = std::max(1u, 128u / htq2_eff_sg);
    if (!I.load_pipe(I.flatquant_kronecker, "flatquant_kronecker", sizeof(PcFlatQuantKronecker), sg, {}, err)) return false;
    if (!I.load_pipe(I.htq2_moe_swiglu,     "htq2_moe_swiglu",     sizeof(PcHtq2Swiglu),         htq2_req_sg, {{0, 0u}}, err)) return false;
    if (!I.load_pipe(I.htq2_moe_down,       "htq2_moe_down",       sizeof(PcHtq2Down),           htq2_req_sg, {{0, 0u}}, err)) return false;
    if (!I.load_pipe(I.htq2_moe_combine,    "htq2_moe_combine",    sizeof(PcHtq2Combine),        0u, {}, err)) return false;
    // Optional HTQ2-LUT256-DP4A fast path (1 KiB LDS {-127,-38,+38,+127} + uvec4 16B + dotPacked4x8EXT).
    if (caps.has_dp4a && htq2_req_sg == 32u) {
        std::string dp4a_err;
        struct PcWht64Q8 { uint64_t src_addr; uint64_t dst_addr; uint32_t total_blocks; uint32_t sc_offset_bytes; };
        (void)I.load_pipe(I.wht64_q8_64,          "wht64_q8_64",     sizeof(PcWht64Q8),     32u, {},        &dp4a_err);
        (void)I.load_pipe(I.htq2_moe_swiglu_dp4a, "htq2_moe_swiglu", sizeof(PcHtq2Swiglu),  32u, {{0, 1u}}, &dp4a_err);
        (void)I.load_pipe(I.htq2_moe_down_dp4a,   "htq2_moe_down",   sizeof(PcHtq2Down),    32u, {{0, 1u}}, &dp4a_err);
        (void)I.load_pipe(I.htq2_eora_proj_a,     "htq2_eora_moe",   sizeof(PcHtq2EoraMoe), 32u, {{0, 0u}}, &dp4a_err);
        (void)I.load_pipe(I.htq2_eora_swiglu,     "htq2_eora_moe",   sizeof(PcHtq2EoraMoe), 32u, {{0, 1u}}, &dp4a_err);
        (void)I.load_pipe(I.htq2_eora_down,       "htq2_eora_moe",   sizeof(PcHtq2EoraMoe), 32u, {{0, 2u}}, &dp4a_err);
        if (!dp4a_err.empty()) {
            std::fprintf(stderr, "[strix-vk] HTQ2-DP4A load note: %s\n", dp4a_err.c_str());
        }
    }
    std::fprintf(stderr, "[strix-vk] HTQ2-DP4A=%s HTQ2-EoRA16=%s (has_dp4a=%d, req_sg=%u)\n",
                 (I.wht64_q8_64.valid() && I.htq2_moe_swiglu_dp4a.valid() && I.htq2_moe_down_dp4a.valid()) ? "ON" : "OFF",
                 (I.htq2_eora_proj_a.valid() && I.htq2_eora_swiglu.valid() && I.htq2_eora_down.valid()) ? "ON" : "OFF",
                 caps.has_dp4a ? 1 : 0, htq2_req_sg);

    return true;
}

void VkKernelDispatch::invalidate_q8() {
    if (impl_) impl_->invalidate_q8();
}

void VkKernelDispatch::cmd_quantize_q8_1(VkCommandBuffer cb, uint64_t x_f32_bda, uint64_t q_bda,
                                         uint64_t ds_bda, uint32_t k, uint32_t batch) {
    impl_->invalidate_q8();
    PcQuantQ8 pc{x_f32_bda, q_bda, ds_bda, k, batch};
    uint32_t total_blk = batch * (k >> 5);
    uint32_t gx = (total_blk + 31u) >> 5;
    impl_->rt->cmd_dispatch(cb, impl_->quantize_q8_1, &pc, sizeof(pc), gx);
}

void VkKernelDispatch::cmd_linear(VkCommandBuffer cb, const TensorRef& w,
                                  uint64_t x_f32_bda, uint64_t x_q8_q_bda, uint64_t x_q8_ds_bda,
                                  uint64_t y_f32_bda, uint32_t batch, bool x_already_q8) {
    (void)x_already_q8;
    auto* rt = impl_->rt;
    const uint32_t K = w.in_dim();
    const uint32_t N = w.out_dim();
    const uint32_t qt = ggml_to_qtype(w.type);

    if (qt < 5u) {
        const bool k_ok_wmma = (qt == 3u) ? ((K & 31u) == 0u) : ((K & 255u) == 0u);
        const bool discrete_dp4a = (!rt->caps().is_unified_memory && rt->caps().has_dp4a);
        const bool q8_dp4a_ok = rt->caps().has_dp4a &&
                                (discrete_dp4a || batch >= 2u);
        // On discrete GPUs, narrow/tall Q8_0 prefill projections (e.g. hc_down_inject [8192->260]) only get 3-12 WGs
        // with 64x128 WMMA; use our 16x16x128 split-K WMMA (17-272 WGs, 0 K-loop barriers!) for B >= 16.
        // Strictly keep B < 16 decode/verify on exact Direct FP32 gemv_q8_0 to preserve max=14.0 res_hc outliers!
        if (!rt->caps().is_unified_memory && qt == 3u && (x_f32_bda != 0ul) &&
            batch >= 16u && N <= 512u && K >= 4096u && ((K & 127u) == 0u) &&
            impl_->gemm_wmma_q8_0_n16.valid()) {
            PcGemvQ pc{w.bda, x_f32_bda, 0ul, y_f32_bda, K, N, batch, 0u};
            rt->cmd_dispatch(cb, impl_->gemm_wmma_q8_0_n16, &pc, sizeof(pc), (batch + 15u) >> 4, (N + 15u) >> 4, 1u);
            return;
        }
        // On discrete NVIDIA GPUs with hardware IDP4A (and RADV Wave32 for B>=2 verify), gemv_q_dp4a[Q8_0] reads Q8_0
        // directly in registers without BM=64 zero-padding or LDS FP16 dequant!
        const bool use_wmma_small_b = (x_f32_bda != 0ul) && (batch >= 6u) && (N >= 1024u) && (qt != 2u) &&
                                      !(q8_dp4a_ok && qt == 3u && x_q8_q_bda != 0ul && x_q8_ds_bda != 0ul);
        if ((x_f32_bda != 0ul) && (batch >= 16u || use_wmma_small_b) &&
            impl_->gemm_wmma_q[qt].valid() && k_ok_wmma) {
            // Direct FP32 -> FP16 Cooperative Matrix GEMM: 64x128x32 (8 waves) for all Q4K/Q5K/Q6K/Q8_0/Q3K
            PcGemvQ pc{w.bda, x_f32_bda, 0ul, y_f32_bda, K, N, batch, 0u};
            uint32_t gx = (batch + 63u) >> 6;
            uint32_t gy = (N + 127u) >> 7;
            rt->cmd_dispatch(cb, impl_->gemm_wmma_q[qt], &pc, sizeof(pc), gx, gy, 1u);
            return;
        }

        // Phase 5A Hybrid Precision: Wave32 INT8 DP4A for Q3_K/Q4_K/Q5_K/Q6_K (and on discrete NVIDIA GPUs
        // B=1..8 or RADV UMA B=2..8 Q8_0 when Q8_1 scratch is provided -> faster GDN/QSA!).
        // Outlier-sensitive hc_down_inject, ffn_gate_inp (router), and B=1 output.weight pass x_q8_q_bda == 0ul -> strictly Direct FP32!
        const bool use_dp4a = should_use_dp4a_linear(rt->caps().has_dp4a, qt, K, batch,
                                                     x_f32_bda, x_q8_q_bda, x_q8_ds_bda) ||
                              (q8_dp4a_ok && qt == 3u && x_q8_q_bda != 0ul && x_q8_ds_bda != 0ul && ((K & 31u) == 0u));
        if (use_dp4a && x_f32_bda != 0ul) {
            impl_->ensure_q8(cb, x_f32_bda, x_q8_q_bda, x_q8_ds_bda, K, batch);
        }

        // Non-coopmat / pre-quantized Q8_1 large-batch DP4A tiled GEMM (BM=32, BN=64, BK=32, <=4.5 KiB LDS):
        // Replaces up to 64x B=8 GEMV dispatches on RDNA2 (.101) with a single tiled DP4A GEMM launch!
        if (use_dp4a && batch >= 16u && impl_->gemm_dp4a_q[qt].valid() && k_ok_wmma) {
            if (w.bda == 0ul || x_q8_q_bda == 0ul || x_q8_ds_bda == 0ul || y_f32_bda == 0ul) {
                std::fprintf(stderr,
                             "[strix][ERROR] cmd_linear(dp4a_gemm) null BDA guard triggered (type=%u qt=%u K=%u N=%u B=%u w=0x%llx xq=0x%llx xds=0x%llx y=0x%llx)\n",
                             static_cast<unsigned>(w.type), qt, K, N, batch,
                             static_cast<unsigned long long>(w.bda),
                             static_cast<unsigned long long>(x_q8_q_bda),
                             static_cast<unsigned long long>(x_q8_ds_bda),
                             static_cast<unsigned long long>(y_f32_bda));
                std::fflush(stderr);
                return;
            }
            PcGemvQ pc{w.bda, x_q8_q_bda, x_q8_ds_bda, y_f32_bda, K, N, batch, 0u};
            rt->cmd_dispatch(cb, impl_->gemm_dp4a_q[qt], &pc, sizeof(pc), (batch + 31u) >> 5, (N + 63u) >> 6, 1u);
            return;
        }

        const bool split_k = !use_dp4a && (N <= 512u) && (K >= 4096u)
                             && ((qt == 1u) || (qt == 3u));
        const bool fast_k256 = use_dp4a && (qt == 1u || qt == 3u) && (K == 256u);
        const uint32_t flags = split_k ? 2u : (fast_k256 ? 4u : 0u);
        const uint32_t wg_total = split_k ? N : (fast_k256 ? ((N + 15u) >> 4) : ((N + 3u) >> 2));
        const uint32_t gx = (qt == 2u) ? std::min(wg_total, 32768u) : wg_total;
        const uint32_t gy = (qt == 2u) ? ((wg_total + 32767u) / 32768u) : 1u;
        const uint64_t x_in   = use_dp4a ? x_q8_q_bda  : x_f32_bda;
        const uint64_t xds_in = use_dp4a ? x_q8_ds_bda : 0ul;
        if (w.bda == 0ul || x_in == 0ul || y_f32_bda == 0ul || (use_dp4a && xds_in == 0ul)) {
            std::fprintf(stderr,
                         "[strix][ERROR] cmd_linear null BDA guard triggered (type=%u qt=%u K=%u N=%u B=%u use_dp4a=%d w=0x%llx x=0x%llx xds=0x%llx y=0x%llx)\n",
                         static_cast<unsigned>(w.type), qt, K, N, batch, use_dp4a ? 1 : 0,
                         static_cast<unsigned long long>(w.bda),
                         static_cast<unsigned long long>(x_in),
                         static_cast<unsigned long long>(xds_in),
                         static_cast<unsigned long long>(y_f32_bda));
            std::fflush(stderr);
            return;
        }
        const auto& p1 = use_dp4a ? impl_->gemv_q_dp4a_b1[qt] : impl_->gemv_q_b1[qt];
        const auto& p3 = use_dp4a ? impl_->gemv_q_dp4a_b3[qt] : impl_->gemv_q_b3[qt];
        const auto& p5 = use_dp4a ? impl_->gemv_q_dp4a_b5[qt] : impl_->gemv_q_b5[qt];
        const auto& p8 = use_dp4a ? impl_->gemv_q_dp4a_b8[qt] : impl_->gemv_q_b8[qt];

        if (batch == 1u) {
            PcGemvQ pc{w.bda, x_in, xds_in, y_f32_bda, K, N, 1u, flags};
            rt->cmd_dispatch(cb, p1, &pc, sizeof(pc), gx, gy, 1u);
        } else if (batch <= 3u) {
            PcGemvQ pc{w.bda, x_in, xds_in, y_f32_bda, K, N, batch, flags};
            rt->cmd_dispatch(cb, p3, &pc, sizeof(pc), gx, gy, 1u);
        } else if (batch <= 5u) {
            PcGemvQ pc{w.bda, x_in, xds_in, y_f32_bda, K, N, batch, flags};
            rt->cmd_dispatch(cb, p5, &pc, sizeof(pc), gx, gy, 1u);
        } else {
            for (uint32_t b0 = 0; b0 < batch; b0 += 8u) {
                uint32_t nb = std::min(8u, batch - b0);
                PcGemvQ pc{
                    w.bda,
                    use_dp4a ? (x_q8_q_bda + uint64_t(b0) * uint64_t(K)) : (x_f32_bda + uint64_t(b0) * uint64_t(K) * 4ul),
                    use_dp4a ? (x_q8_ds_bda + uint64_t(b0) * uint64_t(K >> 5) * 8ul) : 0ul,
                    y_f32_bda + uint64_t(b0) * uint64_t(N) * 4ul,
                    K, N, nb, flags
                };
                const auto& pipe = (nb <= 3u) ? p3 : ((nb <= 5u) ? p5 : p8);
                rt->cmd_dispatch(cb, pipe, &pc, sizeof(pc), gx, gy, 1u);
            }
        }
        return;
    }

    if (qt == 5u && rt->caps().has_dp4a && impl_->gemv_q2_k[0].valid() &&
        (x_q8_q_bda != 0ul) && (x_q8_ds_bda != 0ul) && ((K & 255u) == 0u)) {
        if (w.bda == 0ul || y_f32_bda == 0ul) {
            std::fprintf(stderr,
                         "[strix][ERROR] cmd_linear(q2_k) null BDA guard triggered (K=%u N=%u B=%u w=0x%llx y=0x%llx)\n",
                         K, N, batch,
                         static_cast<unsigned long long>(w.bda),
                         static_cast<unsigned long long>(y_f32_bda));
            std::fflush(stderr);
            return;
        }
        if (x_f32_bda != 0ul) {
            impl_->ensure_q8(cb, x_f32_bda, x_q8_q_bda, x_q8_ds_bda, K, batch);
        }
        const uint32_t wg_total = (N + 3u) >> 2;
        const uint32_t gx = std::min(wg_total, 32768u);
        const uint32_t gy = (wg_total + 32767u) / 32768u;
        if (batch == 1u) {
            PcGemvQ pc{w.bda, x_q8_q_bda, x_q8_ds_bda, y_f32_bda, K, N, 1u, 0u};
            rt->cmd_dispatch(cb, impl_->gemv_q2_k[0], &pc, sizeof(pc), gx, gy, 1u);
        } else if (batch <= 3u) {
            PcGemvQ pc{w.bda, x_q8_q_bda, x_q8_ds_bda, y_f32_bda, K, N, batch, 0u};
            rt->cmd_dispatch(cb, impl_->gemv_q2_k[1], &pc, sizeof(pc), gx, gy, 1u);
        } else if (batch <= 5u) {
            PcGemvQ pc{w.bda, x_q8_q_bda, x_q8_ds_bda, y_f32_bda, K, N, batch, 0u};
            rt->cmd_dispatch(cb, impl_->gemv_q2_k[2], &pc, sizeof(pc), gx, gy, 1u);
        } else {
            for (uint32_t b0 = 0; b0 < batch; b0 += 8u) {
                uint32_t nb = std::min(8u, batch - b0);
                PcGemvQ pc{
                    w.bda,
                    x_q8_q_bda + uint64_t(b0) * uint64_t(K),
                    x_q8_ds_bda + uint64_t(b0) * uint64_t(K >> 5) * 8ul,
                    y_f32_bda + uint64_t(b0) * uint64_t(N) * 4ul,
                    K, N, nb, 0u
                };
                const uint32_t pi = (nb <= 3u) ? 1u : ((nb <= 5u) ? 2u : 3u);
                rt->cmd_dispatch(cb, impl_->gemv_q2_k[pi], &pc, sizeof(pc), gx, gy, 1u);
            }
        }
        return;
    }

    // BF16 or F32 dense linear
    if (w.bda == 0ul || x_f32_bda == 0ul || y_f32_bda == 0ul) {
        std::fprintf(stderr,
                     "[strix][ERROR] cmd_linear(dense) null BDA guard triggered (type=%u K=%u N=%u B=%u w=0x%llx x_f32=0x%llx y=0x%llx)\n",
                     static_cast<unsigned>(w.type), K, N, batch,
                     static_cast<unsigned long long>(w.bda),
                     static_cast<unsigned long long>(x_f32_bda),
                     static_cast<unsigned long long>(y_f32_bda));
        std::fflush(stderr);
        return;
    }
    if (w.type == GgmlType::BF16) {
        if (batch >= 16u && impl_->gemm_wmma_bf16.valid() && (K & 31u) == 0u) {
            PcGemvF pc{w.bda, x_f32_bda, y_f32_bda, K, N, batch, 0u};
            rt->cmd_dispatch(cb, impl_->gemm_wmma_bf16, &pc, sizeof(pc), (batch + 63u) >> 6, (N + 63u) >> 6, 1u);
            return;
        }
        uint32_t gx = (N + 3u) >> 2;
        if (batch == 1u) {
            PcGemvF pc{w.bda, x_f32_bda, y_f32_bda, K, N, 1u, 0u};
            rt->cmd_dispatch(cb, impl_->gemv_bf16_b1, &pc, sizeof(pc), gx);
        } else if (batch <= 3u) {
            PcGemvF pc{w.bda, x_f32_bda, y_f32_bda, K, N, batch, 0u};
            rt->cmd_dispatch(cb, impl_->gemv_bf16_b3, &pc, sizeof(pc), gx);
        } else if (batch <= 5u) {
            PcGemvF pc{w.bda, x_f32_bda, y_f32_bda, K, N, batch, 0u};
            rt->cmd_dispatch(cb, impl_->gemv_bf16_b5, &pc, sizeof(pc), gx);
        } else {
            for (uint32_t b0 = 0; b0 < batch; b0 += 8u) {
                uint32_t nb = std::min(8u, batch - b0);
                PcGemvF pc{
                    w.bda,
                    x_f32_bda + uint64_t(b0) * uint64_t(K) * 4ul,
                    y_f32_bda + uint64_t(b0) * uint64_t(N) * 4ul,
                    K, N, nb, 0u
                };
                const auto& pipe = (nb <= 3u) ? impl_->gemv_bf16_b3 : ((nb <= 5u) ? impl_->gemv_bf16_b5 : impl_->gemv_bf16_b8);
                rt->cmd_dispatch(cb, pipe, &pc, sizeof(pc), gx);
            }
        }
        return;
    }

    // F32 (WMMA for batch >= 16, else 2 rows/WG = 64 threads for 2x CU occupancy on N=256 MoE router!)
    if (batch >= 16u && impl_->gemm_wmma_f32.valid() && (K & 31u) == 0u) {
        PcGemvF pc{w.bda, x_f32_bda, y_f32_bda, K, N, batch, 0u};
        rt->cmd_dispatch(cb, impl_->gemm_wmma_f32, &pc, sizeof(pc), (batch + 63u) >> 6, (N + 63u) >> 6, 1u);
        return;
    }
    uint32_t gx = (N + 1u) >> 1;
    if (batch == 1u) {
        PcGemvF pc{w.bda, x_f32_bda, y_f32_bda, K, N, 1u, 0u};
        rt->cmd_dispatch(cb, impl_->gemv_f32_b1, &pc, sizeof(pc), gx);
    } else if (batch <= 3u) {
        PcGemvF pc{w.bda, x_f32_bda, y_f32_bda, K, N, batch, 0u};
        rt->cmd_dispatch(cb, impl_->gemv_f32_b3, &pc, sizeof(pc), gx);
    } else if (batch <= 5u) {
        PcGemvF pc{w.bda, x_f32_bda, y_f32_bda, K, N, batch, 0u};
        rt->cmd_dispatch(cb, impl_->gemv_f32_b5, &pc, sizeof(pc), gx);
    } else {
        for (uint32_t b0 = 0; b0 < batch; b0 += 8u) {
            uint32_t nb = std::min(8u, batch - b0);
            PcGemvF pc{
                w.bda,
                x_f32_bda + uint64_t(b0) * uint64_t(K) * 4ul,
                y_f32_bda + uint64_t(b0) * uint64_t(N) * 4ul,
                K, N, nb, 0u
            };
            const auto& pipe = (nb <= 3u) ? impl_->gemv_f32_b3 : ((nb <= 5u) ? impl_->gemv_f32_b5 : impl_->gemv_f32_b8);
            rt->cmd_dispatch(cb, pipe, &pc, sizeof(pc), gx);
        }
    }
}

void VkKernelDispatch::cmd_hc_broadcast(VkCommandBuffer cb, uint64_t emb_bda, uint64_t res_hc_bda,
                                        uint32_t d_model, uint32_t hc, uint32_t batch) {
    impl_->invalidate_q8();
    PcHcMix pc{};
    pc.a_addr = emb_bda;
    pc.b_addr = res_hc_bda;
    pc.mode = 3u;
    pc.p0 = d_model;
    pc.p1 = hc;
    pc.p2 = batch;
    uint32_t total = batch * hc * d_model;
    impl_->rt->cmd_dispatch(cb, impl_->hc_mix, &pc, sizeof(pc), (total + 255u) >> 8);
}

void VkKernelDispatch::cmd_hc_mix(VkCommandBuffer cb,
                                  const TensorRef& w_norm, const TensorRef& w_down_inj,
                                  const TensorRef& w_down_fallback, const TensorRef& w_inj_fallback,
                                  const TensorRef& w_up,
                                  uint64_t res_hc_bda, uint64_t xn_bda, uint64_t lo_inj_bda, uint64_t up_bda,
                                  uint64_t q8_q_bda, uint64_t q8_ds_bda, uint64_t mixed_out_bda,
                                  uint32_t d_model, uint32_t hc, uint32_t low_rank, float eps,
                                  uint32_t batch, bool has_inject, bool xn_already_ready) {
    impl_->invalidate_q8();
    auto* rt = impl_->rt;

    // 1. Per-stream RMSNorm: R[b, c, d] -> xn[b, c, d] (skipped when fused into preceding hc_combine!)
    if (!xn_already_ready) {
        PcHcMix pc{};
        pc.a_addr = res_hc_bda;
        pc.b_addr = w_norm.bda;
        pc.c_addr = xn_bda;
        pc.mode = 0u;
        pc.p0 = d_model;
        pc.p1 = hc;
        pc.p2 = batch;
        pc.eps = eps;
        rt->cmd_dispatch(cb, impl_->hc_mix, &pc, sizeof(pc), batch * hc);
        rt->cmd_barrier_compute(cb);
    }

    // 2. Down (+ inject) projection — STRICTLY Direct FP32 (0ul q8) to preserve max=14.0 res_hc outliers!
    const TensorRef& w_down = w_down_inj.valid() ? w_down_inj : w_down_fallback;
    cmd_linear(cb, w_down, xn_bda, 0ul, 0ul, lo_inj_bda, batch, false);

    uint32_t stride = w_down.out_dim();
    if (!w_down_inj.valid() && has_inject && w_inj_fallback.valid()) {
        cmd_linear(cb, w_inj_fallback, xn_bda, 0ul, 0ul,
                   lo_inj_bda + uint64_t(low_rank) * 4ul, batch, false);
        stride = low_rank + hc;
    }
    rt->cmd_barrier_compute(cb);

    // 3. Apply 1/hc scale to BOTH lo and inject + SiLU on lo; pack contiguous lo into mixed_out_bda if batch > 1 && stride != low_rank
    //    Fuse Q8_1(lo) quantization when low_rank == 256 and w_up will consume Q8_1 (eliminates 80 dispatches + 80 barriers!).
    const bool need_pack = (batch > 1u && stride != low_rank);
    const uint64_t lo_contig_bda = need_pack ? mixed_out_bda : lo_inj_bda;
    const bool fuse_lo_q8 = rt->caps().has_dp4a && (low_rank == 256u) && (stride >= 256u) &&
                            (q8_q_bda != 0ul) && (q8_ds_bda != 0ul) && (batch < 16u);
    {
        PcHcMix pc{};
        pc.a_addr = lo_inj_bda;
        pc.b_addr = need_pack ? mixed_out_bda : 0ul;
        pc.d_addr = fuse_lo_q8 ? q8_q_bda  : 0ul;
        pc.e_addr = fuse_lo_q8 ? q8_ds_bda : 0ul;
        pc.mode = 1u;
        pc.p0 = stride;
        pc.p1 = low_rank;
        pc.p2 = batch;
        pc.eps = 1.0f / float(hc);
        uint32_t gx = fuse_lo_q8 ? batch : ((batch * stride + 255u) >> 8);
        rt->cmd_dispatch(cb, impl_->hc_mix, &pc, sizeof(pc), gx);
        rt->cmd_barrier_compute(cb);
    }
    if (fuse_lo_q8) {
        impl_->q8_cb    = cb;
        impl_->q8_src   = lo_contig_bda;
        impl_->q8_dst_q = q8_q_bda;
        impl_->q8_k     = low_rank;
        impl_->q8_b     = batch;
    }

    // 4. Up projection: lo = SiLU(0.25 * down) [batch, 256] -> up [batch, 8192]
    //    lo is smooth & bounded (no res_hc outliers) -> 8-lanes/row DP4A (100 GB/s at B=1 & B=3)!
    cmd_linear(cb, w_up, lo_contig_bda, q8_q_bda, q8_ds_bda, up_bda, batch, false);
    rt->cmd_barrier_compute(cb);

    // 5. Sigmoid-gated stream mean: mixed[b, d] = (1/hc) * sum_c xn[b, c, d] * sigmoid(up[b, c, d])
    //    Fuses Q8_1 quantization directly into q8_q_bda / q8_ds_bda when DP4A is enabled!
    const bool emit_q8 = rt->caps().has_dp4a && (q8_q_bda != 0ul) && (q8_ds_bda != 0ul) && ((d_model & 31u) == 0u);
    {
        PcHcMix pc{};
        pc.a_addr = xn_bda;
        pc.b_addr = up_bda;
        pc.c_addr = mixed_out_bda;
        pc.d_addr = emit_q8 ? q8_q_bda  : 0ul;
        pc.e_addr = emit_q8 ? q8_ds_bda : 0ul;
        pc.mode = 2u;
        pc.p0 = d_model;
        pc.p1 = hc;
        pc.p2 = batch;
        uint32_t total = batch * d_model;
        rt->cmd_dispatch(cb, impl_->hc_mix, &pc, sizeof(pc), (total + 255u) >> 8);
    }
    if (emit_q8) {
        impl_->q8_cb    = cb;
        impl_->q8_src   = mixed_out_bda;
        impl_->q8_dst_q = q8_q_bda;
        impl_->q8_k     = d_model;
        impl_->q8_b     = batch;
    } else {
        impl_->invalidate_q8();
    }
}

void VkKernelDispatch::cmd_hc_combine(VkCommandBuffer cb, uint64_t res_hc_bda, uint64_t block_out_bda,
                                      uint64_t lo_inj_bda, uint32_t inj_offset_floats,
                                      uint32_t lo_inj_stride_floats, uint32_t d_model,
                                      uint32_t hc, uint32_t batch,
                                      uint64_t next_w_norm_bda, uint64_t xn_bda, float rms_eps) {
    impl_->invalidate_q8();
    const bool fused_norm = (next_w_norm_bda != 0ul && xn_bda != 0ul);
    PcHcCombine pc{res_hc_bda, block_out_bda, lo_inj_bda,
                   fused_norm ? next_w_norm_bda : 0ul,
                   fused_norm ? xn_bda : 0ul,
                   inj_offset_floats, lo_inj_stride_floats,
                   d_model, hc, batch, rms_eps, 0u};
    uint32_t gx = fused_norm ? (batch * hc) : ((batch * hc * d_model + 255u) >> 8);
    impl_->rt->cmd_dispatch(cb, impl_->hc_combine, &pc, sizeof(pc), gx);
}

void VkKernelDispatch::cmd_rank1_steer(VkCommandBuffer cb, uint64_t y_bda, uint64_t v_bda,
                                       uint32_t d_model, uint32_t batch) {
    PcRank1Steer pc{};
    pc.y_addr  = y_bda;
    pc.v_addr  = v_bda;
    pc.d_model = d_model;
    impl_->rt->cmd_dispatch(cb, impl_->rank1_steer, &pc, sizeof(pc), batch);
}

void VkKernelDispatch::cmd_ple_inject(VkCommandBuffer cb, const Qwen4LayerWeights& lw, Qwen4Scratch& sc,
                                      const Qwen4Config& cfg, uint32_t batch, bool update_history) {
    auto* rt = impl_->rt;
    // 1. Project ple_emb [B, 2048] -> ple_key [B, 8192] and ple_val [B, 2048] (BF16)
    cmd_linear(cb, lw.ple_key,   sc.ple_emb.bda, sc.q8_act_q.bda, sc.q8_act_ds.bda, sc.ple_key.bda, batch, false);
    cmd_linear(cb, lw.ple_value, sc.ple_emb.bda, sc.q8_act_q.bda, sc.q8_act_ds.bda, sc.ple_val.bda, batch, false);
    rt->cmd_barrier_compute(cb);

    // 2. Mode 0: grouped RMSNorms + signed-sqrt sigmoid gate + gated + normed
    {
        PcPleInject pc{};
        pc.a_addr = sc.ple_key.bda;
        pc.b_addr = sc.res_hc.bda;
        pc.c_addr = sc.ple_val.bda;
        pc.d_addr = lw.ple_norm_key.bda;
        pc.e_addr = lw.ple_norm_query.bda;
        pc.f_addr = lw.ple_norm_conv.bda;
        pc.g_addr = sc.ple_gated.bda;
        pc.h_addr = sc.ple_normed.bda;
        pc.mode = 0u;
        pc.d_model = uint32_t(cfg.d_model);
        pc.hc = uint32_t(cfg.hc_count);
        pc.batch = batch;
        pc.eps = cfg.rms_eps;
        rt->cmd_dispatch(cb, impl_->ple_inject, &pc, sizeof(pc), batch * uint32_t(cfg.hc_count));
        rt->cmd_barrier_compute(cb);
    }

    // 3. Mode 1: causal dilated-3 depthwise conv1d + SiLU + R += gated + SiLU(conv)
    {
        PcPleInject pc{};
        pc.a_addr = sc.ple_normed.bda;
        pc.b_addr = sc.ple_gated.bda;
        pc.c_addr = sc.res_hc.bda;
        pc.d_addr = lw.ple_conv1d.bda;
        pc.e_addr = sc.ple_conv_hist.bda;
        pc.f_addr = update_history ? 0ul : sc.ple_conv_snap.bda;
        pc.g_addr = update_history ? 0ul : sc.tree_parents.bda;
        pc.mode = 1u;
        pc.d_model = uint32_t(cfg.d_model);
        pc.hc = uint32_t(cfg.hc_count);
        pc.batch = batch;
        pc.flags = (update_history ? 1u : 0u) | ((lw.ple_conv1d.type == GgmlType::F32) ? 2u : 0u);
        pc.eps = cfg.rms_eps;
        uint32_t C = uint32_t(cfg.hc_dim());
        rt->cmd_dispatch(cb, impl_->ple_inject, &pc, sizeof(pc), (C + 255u) >> 8);
    }
}

void VkKernelDispatch::cmd_gdn_conv_silu_l2(VkCommandBuffer cb, const Qwen4LayerWeights& lw, Qwen4Scratch& sc,
                                            const Qwen4Config& cfg, uint32_t batch, bool update_conv_state) {
    auto* rt = impl_->rt;
    const uint64_t conv_st = sc.gdn_conv_state[lw.gdn_slot].bda;
    const uint64_t snap_bda = sc.gdn_conv_snap.valid()
        ? (sc.gdn_conv_snap.bda + uint64_t(lw.gdn_slot) * uint64_t(cfg.max_verify_k) * 3ul * 8192ul * 4ul)
        : 0ul;

    if (batch == 1u && update_conv_state) {
        // Mode 2 (B=1 Fused): Conv1d + SiLU + History Update + Q/K L2 Norm + Beta/Decay in 1 dispatch, 0 barriers!
        PcGdnConv pc{};
        pc.qkvz_addr     = sc.gdn_qkvz.bda;
        pc.conv_w_addr   = lw.ssm_conv1d.bda;
        pc.conv_st_addr  = conv_st;
        pc.conv_out_addr = sc.gdn_conv_out.bda;
        pc.ba_addr       = sc.gdn_ba.bda;
        pc.ssm_a_addr    = lw.ssm_a.bda;
        pc.ssm_dt_addr   = lw.ssm_dt_bias.bda;
        pc.mode          = 2u;
        pc.batch         = 1u;
        pc.flags         = 1u;
        pc.eps           = cfg.rms_eps;
        rt->cmd_dispatch(cb, impl_->gdn_conv_silu_l2, &pc, sizeof(pc), 9u);
        return;
    }

    // Mode 0: Conv1d (k=4) + SiLU + history update (or tree-aware snapshot when update_conv_state == false)
    {
        PcGdnConv pc{};
        pc.qkvz_addr         = sc.gdn_qkvz.bda;
        pc.conv_w_addr       = lw.ssm_conv1d.bda;
        pc.conv_st_addr      = conv_st;
        pc.conv_out_addr     = sc.gdn_conv_out.bda;
        pc.conv_snap_addr    = update_conv_state ? 0ul : snap_bda;
        pc.tree_parents_addr = update_conv_state ? 0ul : sc.tree_parents.bda;
        pc.mode              = 0u;
        pc.batch             = batch;
        pc.flags             = update_conv_state ? 1u : 0u;
        pc.eps               = cfg.rms_eps;
        rt->cmd_dispatch(cb, impl_->gdn_conv_silu_l2, &pc, sizeof(pc), (8192u + 255u) >> 8);
        rt->cmd_barrier_compute(cb);
    }

    // Mode 1: Per-head L2 norm on Q[16,128] & K[16,128] + beta/decay gate transform
    {
        PcGdnConv pc{};
        pc.conv_out_addr = sc.gdn_conv_out.bda;
        pc.ba_addr       = sc.gdn_ba.bda;
        pc.ssm_a_addr    = lw.ssm_a.bda;
        pc.ssm_dt_addr   = lw.ssm_dt_bias.bda;
        pc.mode          = 1u;
        pc.batch         = batch;
        pc.eps           = cfg.rms_eps;
        uint32_t total_sg = batch * 33u;
        rt->cmd_dispatch(cb, impl_->gdn_conv_silu_l2, &pc, sizeof(pc), (total_sg + 7u) >> 3);
    }
}

void VkKernelDispatch::cmd_gdn_recurrence(VkCommandBuffer cb, const Qwen4LayerWeights& lw, Qwen4Scratch& sc,
                                          const Qwen4Config& cfg, uint32_t batch, bool bf16_state) {
    impl_->invalidate_q8();
    auto* rt = impl_->rt;
    const uint64_t st_bda = sc.gdn_rec_state[lw.gdn_slot].bda;

    // Mode 0: State recurrence
    //   - Prefill (batch >= 16) with STRIX_CHUNK_GDN=1 (default) & FP16 WMMA:
    //     Chunkwise Parallel WY (C=16 default via STRIX_GDN_C16=1, or C=32 fallback via STRIX_GDN_C16=0)
    //   - Single-token (batch == 1), small batch (< 16), or STRIX_CHUNK_GDN=0:
    //     Legacy exact sequential recurrence (1024 WGs, 128 threads/WG)
    {
        PcGdnRec pc{};
        pc.conv_out_addr = sc.gdn_conv_out.bda;
        pc.ba_addr       = sc.gdn_ba.bda;
        pc.state_addr    = st_bda;
        pc.y_addr        = sc.gdn_y.bda;
        pc.mode          = 0u;
        pc.batch         = batch;
        pc.flags         = bf16_state ? 1u : 0u;
        pc.eps           = cfg.rms_eps;
        if (batch >= 16u && impl_->use_chunk_gdn) {
            if (impl_->use_chunk_gdn_c16 && impl_->gdn_chunk_prefill_c16.valid()) {
                rt->cmd_dispatch(cb, impl_->gdn_chunk_prefill_c16, &pc, sizeof(pc), 64u);
            } else if (impl_->gdn_chunk_prefill.valid()) {
                rt->cmd_dispatch(cb, impl_->gdn_chunk_prefill, &pc, sizeof(pc), 64u);
            } else {
                rt->cmd_dispatch(cb, impl_->gdn_recurrence, &pc, sizeof(pc), 1024u);
            }
        } else {
            rt->cmd_dispatch(cb, impl_->gdn_recurrence, &pc, sizeof(pc), 1024u);
        }
        rt->cmd_barrier_compute(cb);
    }

    // Mode 1: Fused per-head RMSNorm(y, ssm_norm, 1e-6) * sigmoid(z) -> gdn_y in-place (+ fused Q8_1 when DP4A!)
    const bool emit_q8 = rt->caps().has_dp4a && (sc.q8_act_q.bda != 0ul) && (sc.q8_act_ds.bda != 0ul);
    {
        PcGdnRec pc{};
        pc.conv_out_addr = emit_q8 ? sc.q8_act_q.bda  : 0ul;
        pc.ba_addr       = emit_q8 ? sc.q8_act_ds.bda : 0ul;
        pc.y_addr        = sc.gdn_y.bda;
        pc.qkvz_addr     = sc.gdn_qkvz.bda;
        pc.ssm_norm_addr = lw.ssm_norm.bda;
        pc.mode          = 1u;
        pc.batch         = batch;
        pc.eps           = cfg.rms_eps;
        uint32_t total_heads = batch * 32u;
        rt->cmd_dispatch(cb, impl_->gdn_recurrence, &pc, sizeof(pc), (total_heads + 3u) >> 2);
    }
    if (emit_q8) {
        impl_->q8_cb    = cb;
        impl_->q8_src   = sc.gdn_y.bda;
        impl_->q8_dst_q = sc.q8_act_q.bda;
        impl_->q8_k     = uint32_t(cfg.ssm_inner_size);
        impl_->q8_b     = batch;
    }
}

void VkKernelDispatch::cmd_gdn_tree_wy_verify(VkCommandBuffer cb, const Qwen4LayerWeights& lw, Qwen4Scratch& sc,
                                              const Qwen4Config& cfg, uint32_t n_nodes, bool bf16_state) {
    impl_->invalidate_q8();
    auto* rt = impl_->rt;
    const uint64_t slot = uint64_t(lw.gdn_slot);
    const uint64_t max_k = uint64_t(cfg.max_verify_k);

    {
        PcGdnTreeWy pc{};
        pc.conv_out_addr   = sc.gdn_conv_out.bda;
        pc.ba_addr         = sc.gdn_ba.bda;
        pc.state_addr      = sc.gdn_rec_state[lw.gdn_slot].bda;
        pc.y_addr          = sc.gdn_y.bda;
        pc.tree_u_addr     = sc.tree_u.bda     + slot * max_k * 32ul * 128ul * 4ul;
        pc.tree_k_addr     = sc.tree_k.bda     + slot * max_k * 16ul * 128ul * 4ul;
        pc.tree_gamma_addr = sc.tree_gamma.bda + slot * max_k * 32ul * 4ul;
        pc.path_addr       = sc.tree_parents.bda;
        pc.mode            = 0u;
        pc.n_nodes         = n_nodes;
        pc.flags           = bf16_state ? 1u : 0u;
        rt->cmd_dispatch(cb, impl_->gdn_tree_wy, &pc, sizeof(pc), 1024u);
        rt->cmd_barrier_compute(cb);
    }

    // Apply fused per-head RMSNorm * sigmoid(z) onto gdn_y[0..n_nodes-1] (+ fused Q8_1 when DP4A!)
    const bool emit_q8 = rt->caps().has_dp4a && (sc.q8_act_q.bda != 0ul) && (sc.q8_act_ds.bda != 0ul);
    {
        PcGdnRec pc{};
        pc.conv_out_addr = emit_q8 ? sc.q8_act_q.bda  : 0ul;
        pc.ba_addr       = emit_q8 ? sc.q8_act_ds.bda : 0ul;
        pc.y_addr        = sc.gdn_y.bda;
        pc.qkvz_addr     = sc.gdn_qkvz.bda;
        pc.ssm_norm_addr = lw.ssm_norm.bda;
        pc.mode          = 1u;
        pc.batch         = n_nodes;
        pc.eps           = cfg.rms_eps;
        rt->cmd_dispatch(cb, impl_->gdn_recurrence, &pc, sizeof(pc), (n_nodes * 32u + 3u) >> 2);
    }
    if (emit_q8) {
        impl_->q8_cb    = cb;
        impl_->q8_src   = sc.gdn_y.bda;
        impl_->q8_dst_q = sc.q8_act_q.bda;
        impl_->q8_k     = uint32_t(cfg.ssm_inner_size);
        impl_->q8_b     = n_nodes;
    }
}

void VkKernelDispatch::cmd_gdn_tree_wy_commit(VkCommandBuffer cb, const Qwen4LayerWeights& lw, Qwen4Scratch& sc,
                                              const Qwen4Config& cfg, uint32_t n_accept, bool bf16_state) {
    if (n_accept == 0u) return;
    const uint64_t slot = uint64_t(lw.gdn_slot);
    const uint64_t max_k = uint64_t(cfg.max_verify_k);

    PcGdnTreeWy pc{};
    pc.state_addr      = sc.gdn_rec_state[lw.gdn_slot].bda;
    pc.tree_u_addr     = sc.tree_u.bda     + slot * max_k * 32ul * 128ul * 4ul;
    pc.tree_k_addr     = sc.tree_k.bda     + slot * max_k * 16ul * 128ul * 4ul;
    pc.tree_gamma_addr = sc.tree_gamma.bda + slot * max_k * 32ul * 4ul;
    pc.path_addr       = sc.tree_accept_path.bda;
    pc.mode            = 1u;
    pc.n_nodes         = n_accept;
    pc.flags           = bf16_state ? 1u : 0u;
    impl_->rt->cmd_dispatch(cb, impl_->gdn_tree_wy, &pc, sizeof(pc), 1024u);
}

void VkKernelDispatch::cmd_qsa_qkv_rope_and_index(VkCommandBuffer cb, const Qwen4LayerWeights& lw,
                                                  Qwen4Scratch& sc, const Qwen4Config& cfg,
                                                  uint32_t start_pos, uint32_t batch,
                                                  bool use_ctrl_block, bool is_mtp_ctrl) {
    auto* rt = impl_->rt;
    const int32_t slot = lw.qsa_slot;
    const uint32_t flags = (use_ctrl_block ? 1u : 0u) | (is_mtp_ctrl ? 2u : 0u);
    const auto& pipe = impl_->qsa_qkv_rope[cfg.kv_int8 ? 1u : 0u];

    // Mode 0: Q/Gate de-interleave + Q/K RMSNorm + partial RoPE + FP16 or per-64 INT8 KV write
    {
        PcQsaQkvRope pc{};
        pc.a_addr    = sc.q_full.bda;
        pc.b_addr    = sc.q.bda;
        pc.c_addr    = sc.q_gate.bda;
        pc.d_addr    = sc.k_cur.bda;
        pc.e_addr    = sc.v_cur.bda;
        pc.f_addr    = lw.attn_q_norm.bda;
        pc.g_addr    = lw.attn_k_norm.bda;
        pc.h_addr    = sc.k_cache[slot].bda;
        pc.i_addr    = sc.v_cache[slot].bda;
        pc.j_addr    = sc.step_ctrl.bda;
        pc.k_addr    = sc.tok_ids.bda;
        pc.mode      = 0u;
        pc.start_pos = start_pos;
        pc.batch     = batch;
        pc.flags     = flags;
        pc.rope_base = cfg.rope_freq_base;
        pc.eps       = cfg.rms_eps;
        rt->cmd_dispatch(cb, pipe, &pc, sizeof(pc), batch * uint32_t(cfg.n_heads + cfg.n_kv_heads));
    }

    // Mode 1: Indexer Q norm+RoPE + raw K cache write (runs concurrently with Mode 0!)
    if (lw.idx_q_proj.valid()) {
        PcQsaQkvRope pc{};
        pc.a_addr    = sc.idx_q.bda;
        pc.b_addr    = lw.idx_q_norm.bda;
        pc.c_addr    = sc.idx_k_raw.bda;
        pc.d_addr    = sc.idx_k_raw_cache[slot].bda;
        pc.e_addr    = sc.step_ctrl.bda;
        pc.k_addr    = sc.tok_ids.bda;
        pc.mode      = 1u;
        pc.start_pos = start_pos;
        pc.batch     = batch;
        pc.flags     = flags;
        pc.rope_base = cfg.rope_freq_base;
        pc.eps       = cfg.rms_eps;
        rt->cmd_dispatch(cb, pipe, &pc, sizeof(pc), batch * uint32_t(cfg.idx_n_heads + 1));

        rt->cmd_barrier_compute(cb);

        // Mode 2: 4-token block pooling for any completed blocks (rotated at 4*blk!; skipped during tree verify)
        PcQsaQkvRope pc2{};
        pc2.a_addr    = sc.idx_k_raw_cache[slot].bda;
        pc2.b_addr    = lw.idx_k_norm.bda;
        pc2.c_addr    = sc.idx_k_pool_cache[slot].bda;
        pc2.d_addr    = sc.step_ctrl.bda;
        pc2.mode      = 2u;
        pc2.start_pos = start_pos;
        pc2.batch     = batch;
        pc2.flags     = flags;
        pc2.rope_base = cfg.rope_freq_base;
        pc2.eps       = cfg.rms_eps;
        rt->cmd_dispatch(cb, pipe, &pc2, sizeof(pc2), batch);
    }
}

void VkKernelDispatch::cmd_qsa_indexer_topk(VkCommandBuffer cb, const Qwen4LayerWeights& lw, Qwen4Scratch& sc,
                                            const Qwen4Config& cfg, uint32_t start_pos, uint32_t batch,
                                            bool use_ctrl_block, bool is_mtp_ctrl) {
    auto* rt = impl_->rt;
    const int32_t slot = lw.qsa_slot;
    const uint32_t flags = (use_ctrl_block ? 1u : 0u) | (is_mtp_ctrl ? 2u : 0u);
    const uint32_t max_blocks = uint32_t(cfg.qsa_max_blocks());

    // When NOT using ctrl block and entire batch is within dense window (kv_len <= 2051),
    // skip scoring pass and just run Mode 1 to write sel_count[tok] = 0!
    const bool maybe_sparse = use_ctrl_block || ((start_pos + batch) > 2051u);

    PcQsaIdxTopk pc{};
    pc.idx_q_addr        = sc.idx_q.bda;
    pc.k_pool_addr       = sc.idx_k_pool_cache[slot].bda;
    pc.scores_addr       = sc.idx_scores.bda;
    pc.sel_cells_addr    = sc.idx_sel_cells.bda;
    pc.sel_count_addr    = sc.idx_sel_count.bda;
    pc.ctrl_addr         = sc.step_ctrl.bda;
    pc.k_raw_cache_addr  = sc.idx_k_raw_cache[slot].bda;
    pc.k_norm_addr       = lw.idx_k_norm.bda;
    pc.tree_parents_addr = sc.tree_parents.bda;
    pc.node_pos_addr     = sc.tok_ids.bda;
    pc.start_pos         = start_pos;
    pc.batch             = batch;
    pc.max_blocks        = max_blocks;
    pc.flags             = flags;
    pc.rope_base         = cfg.rope_freq_base;
    pc.eps               = cfg.rms_eps;

    if (maybe_sparse && lw.idx_q_proj.valid()) {
        pc.mode = 0u;
        uint32_t n_blks_dispatch = use_ctrl_block ? max_blocks : ((start_pos + batch) >> 2);
        if (n_blks_dispatch > 0u) {
            const bool use_16 = (batch > 8u) && impl_->qsa_indexer_topk[2].valid();
            const uint32_t pipe_idx = (batch == 1u) ? 0u : (use_16 ? 2u : 1u);
            const uint32_t qsa_rows = (batch == 1u) ? 1u : (use_16 ? 16u : 8u);
            const uint32_t gx = (n_blks_dispatch + 63u) >> 6;
            const uint32_t gy = (batch + qsa_rows - 1u) / qsa_rows;
            rt->cmd_dispatch(cb, impl_->qsa_indexer_topk[pipe_idx], &pc, sizeof(pc), gx, gy, 1u);
            rt->cmd_barrier_compute(cb);
        }
    }

    pc.mode = 1u;
    rt->cmd_dispatch(cb, impl_->qsa_indexer_topk[0], &pc, sizeof(pc), batch);
}

void VkKernelDispatch::cmd_qsa_attention(VkCommandBuffer cb, const Qwen4LayerWeights& lw, Qwen4Scratch& sc,
                                         const Qwen4Config& cfg, uint32_t start_pos, uint32_t batch,
                                         bool use_ctrl_block, bool is_mtp_ctrl, bool is_tree_verify) {
    impl_->invalidate_q8();
    const int32_t slot = lw.qsa_slot;
    const uint32_t kv_idx = cfg.kv_int8 ? 1u : 0u;
    PcQsaAttn pc{};
    pc.q_addr            = sc.q.bda;
    pc.q_gate_addr       = sc.q_gate.bda;
    pc.k_cache_addr      = sc.k_cache[slot].bda;
    pc.v_cache_addr      = sc.v_cache[slot].bda;
    pc.sel_cells_addr    = sc.idx_sel_cells.bda;
    pc.sel_count_addr    = sc.idx_sel_count.bda;
    pc.attn_out_addr     = sc.attn_out.bda;
    pc.ctrl_addr         = sc.step_ctrl.bda;
    pc.tree_parents_addr = sc.tree_parents.bda;
    pc.start_pos         = start_pos;
    pc.batch             = batch;
    pc.flags             = (use_ctrl_block ? 1u : 0u) | (is_mtp_ctrl ? 2u : 0u) | (is_tree_verify ? 4u : 0u);
    if (batch >= 8u && !is_tree_verify) {
        impl_->rt->cmd_dispatch(cb, impl_->qsa_flash_attn_gqa[kv_idx], &pc, sizeof(pc), batch * uint32_t(cfg.n_kv_heads));
    } else {
        impl_->rt->cmd_dispatch(cb, impl_->qsa_flash_attn[kv_idx], &pc, sizeof(pc), batch * uint32_t(cfg.n_heads));
    }
}

void VkKernelDispatch::cmd_moe_router(VkCommandBuffer cb, const Qwen4LayerWeights& lw, Qwen4Scratch& sc,
                                      const Qwen4Config& cfg, uint32_t batch,
                                      float adaptive_k_thresh, int32_t adaptive_k_min,
                                      int32_t moe_spec_budget) {
    auto* rt = impl_->rt;
    const uint32_t D = uint32_t(cfg.d_model);
    const uint32_t F = uint32_t(cfg.moe_ffn);
    const uint32_t SF = uint32_t(cfg.shared_ffn);
    const uint32_t qg = ggml_to_qtype(lw.ffn_gate_exps.type);
    const uint32_t qu = ggml_to_qtype(lw.ffn_up_exps.type);
    const uint32_t qd = ggml_to_qtype(lw.ffn_down_exps.type);
    const uint32_t qsg = ggml_to_qtype(lw.ffn_gate_shexp.type);
    const uint32_t qsu = ggml_to_qtype(lw.ffn_up_shexp.type);
    const uint32_t qsd = ggml_to_qtype(lw.ffn_down_shexp.type);
    const bool use_wmma_moe = (batch >= 32u) && rt->caps().has_coop_matrix_f16;
    const bool use_dp4a_prefill_moe = can_use_dp4a_prefill_moe(rt, lw, cfg, batch);
    const bool has_had_down = cfg.strix_hadamard_moe_down && (lw.layer_idx < cfg.n_layers);
    const bool use_fused_q8_gate_up = can_use_fused_q8_gate_up(
        rt->caps().has_dp4a, use_wmma_moe, has_had_down, impl_->use_moe_b1_fused,
        D, F, SF, batch, qg, qu, qd, qsg, qsu, qsd);
    const bool b1_parallel_sh_q8 = (batch == 1u) && impl_->use_shared_overlap && use_fused_q8_gate_up;
    const uint32_t chunk = (batch == 1u) ? 1u : ((batch <= 3u) ? 3u : ((batch <= 5u) ? 5u : 8u));

    auto dispatch_shared_gate_up = [&]() {
        const bool sh_q8 = use_fused_q8_gate_up && !b1_parallel_sh_q8;
        PcMoeGateUp pc{};
        pc.wg_addr     = lw.ffn_gate_shexp.bda;
        pc.wu_addr     = lw.ffn_up_shexp.bda;
        pc.xq_addr     = use_wmma_moe ? sc.mixed.bda : sc.q8_act_q.bda;
        pc.xds_addr    = use_wmma_moe ? 0ul : sc.q8_act_ds.bda;
        pc.out_addr    = sh_q8 ? sc.sh_act_q8_q.bda : sc.sh_act_f32.bda;
        pc.out_ds_addr = sh_q8 ? sc.sh_act_q8_ds.bda : 0ul;
        pc.K           = D;
        pc.N           = SF;
        pc.B           = batch;
        if (use_wmma_moe) {
            rt->cmd_dispatch(cb, impl_->get_moe_gate_up(qsg, qsu, 4u, 1u, 0u), &pc, sizeof(pc),
                             (SF + 63u) >> 6, (batch + 31u) >> 5, 1u);
        } else if (use_dp4a_prefill_moe) {
            rt->cmd_dispatch(cb, impl_->get_moe_gate_up(qsg, qsu, 9u, 1u, 1u), &pc, sizeof(pc),
                             (SF + 63u) >> 6, (batch + 31u) >> 5, 1u);
        } else {
            const uint32_t gx = sh_q8 ? (SF >> 5) : ((SF + 3u) >> 2);
            rt->cmd_dispatch(cb, impl_->get_moe_gate_up(qsg, qsu, sh_q8 ? 7u : 2u, chunk, 1u),
                             &pc, sizeof(pc), gx, (batch + chunk - 1u) / chunk, 1u);
        }
    };

    // 1. Router projection: STRICTLY Direct FP32 (0ul q8) for 100% bit-exact expert routing!
    //    If hc_mix Mode 2 already quantized sc.mixed -> sc.q8_act_q/ds, reuse it and overlap shared_gate_up right here!
    const bool q8_was_cached = !use_wmma_moe &&
        (impl_->q8_cb == cb && impl_->q8_src == sc.mixed.bda && impl_->q8_dst_q == sc.q8_act_q.bda &&
         impl_->q8_k == D && impl_->q8_b == batch);
    cmd_linear(cb, lw.ffn_gate_inp, sc.mixed.bda, 0ul, 0ul, sc.router_logits.bda, batch, false);
    if (!use_wmma_moe) {
        if (!q8_was_cached) {
            cmd_quantize_q8_1(cb, sc.mixed.bda, sc.q8_act_q.bda, sc.q8_act_ds.bda, D, batch);
        } else if (impl_->use_shared_overlap) {
            dispatch_shared_gate_up();
        }
    } else if (impl_->use_shared_overlap) {
        dispatch_shared_gate_up();
    }
    rt->cmd_barrier_compute(cb);
    if (!use_wmma_moe) {
        impl_->q8_cb = cb; impl_->q8_src = sc.mixed.bda; impl_->q8_dst_q = sc.q8_act_q.bda;
        impl_->q8_k = D; impl_->q8_b = batch;
    }

    // 2. Mode 0: Softmax-before-TopK + Top-8 renorm + Shared Gate sigmoid + optional Adaptive-k
    //    When STRIX_SHARED_OVERLAP=1 & !use_wmma_moe & !q8_was_cached: overlap shared_gate_up beside moe_router Mode 0!
    {
        PcMoeRouter pc{};
        pc.a_addr         = sc.router_logits.bda;
        pc.b_addr         = sc.topk_ids.bda;
        pc.c_addr         = sc.topk_weights.bda;
        pc.d_addr         = sc.topk_active_k.bda;
        pc.e_addr         = sc.mixed.bda;
        pc.f_addr         = lw.ffn_gate_inp_shexp.bda;
        pc.g_addr         = sc.shared_gate.bda;
        pc.h_addr         = lw.dual_prec_hits_bda;
        pc.mode           = 0u;
        pc.batch          = batch;
        pc.d_model        = D;
        pc.moe_ffn        = F;
        pc.adaptive_k_min = uint32_t(adaptive_k_min);
        pc.adaptive_k_thr = adaptive_k_thresh;
        rt->cmd_dispatch(cb, impl_->moe_router, &pc, sizeof(pc), batch);
    }
    if (impl_->use_shared_overlap) {
        if (!use_wmma_moe && !q8_was_cached) {
            dispatch_shared_gate_up();
        } else if (use_wmma_moe && has_had_down) {
            cmd_fwht(cb, sc.sh_act_f32.bda, SF, batch * SF);
        }
    }

    // 3. For batch > 1: build token-grouped expert metadata + VkDispatchIndirectCommand (+ optional MoE-Spec cap)
    //    When STRIX_SHARED_OVERLAP=1: also overlap shared_down beside 1-WG moe_router Mode 1 where sh_act is ready!
    if (batch > 1u) {
        rt->cmd_barrier_compute(cb);
        PcMoeRouter pc{};
        pc.a_addr          = sc.topk_ids.bda;
        pc.b_addr          = sc.topk_weights.bda;
        pc.c_addr          = sc.topk_active_k.bda;
        pc.d_addr          = sc.moe_group_expert.bda;
        pc.e_addr          = sc.moe_group_start.bda;
        pc.f_addr          = sc.moe_group_count.bda;
        pc.g_addr          = sc.moe_sorted_pairs.bda;
        pc.h_addr          = sc.moe_sorted_toks.bda;
        pc.i_addr          = sc.moe_group_meta.bda;
        pc.j_addr          = sc.moe_indirect_cmd.bda;
        pc.mode            = 1u;
        pc.batch           = batch;
        pc.d_model         = D;
        pc.moe_ffn         = F;
        pc.moe_spec_budget = uint32_t(moe_spec_budget);
        const bool force_dp_grouped = (lw.dual_prec_bda_table != 0ul);
        pc._pad            = force_dp_grouped
            ? 3u
            : ((use_fused_q8_gate_up ? 1u : 0u) | ((use_wmma_moe || use_dp4a_prefill_moe) ? 0u : 2u));
        rt->cmd_dispatch(cb, impl_->moe_router, &pc, sizeof(pc), 1u);

        if (impl_->use_shared_overlap && (use_wmma_moe || use_fused_q8_gate_up)) {
            cmd_linear(cb, lw.ffn_down_shexp, use_fused_q8_gate_up ? 0ul : sc.sh_act_f32.bda,
                       sc.sh_act_q8_q.bda, sc.sh_act_q8_ds.bda, sc.sh_down.bda, batch, false);
            if (!use_wmma_moe) {
                impl_->q8_cb = cb; impl_->q8_src = sc.mixed.bda; impl_->q8_dst_q = sc.q8_act_q.bda;
                impl_->q8_k = D; impl_->q8_b = batch;
            }
        }
    }
}

void VkKernelDispatch::cmd_moe_ffn(VkCommandBuffer cb, const Qwen4LayerWeights& lw, Qwen4Scratch& sc,
                                   const Qwen4Config& cfg, uint32_t batch) {
    auto* rt = impl_->rt;
    const uint32_t D = uint32_t(cfg.d_model);
    const uint32_t F = uint32_t(cfg.moe_ffn);
    const uint32_t SF = uint32_t(cfg.shared_ffn);
    const uint32_t qg = ggml_to_qtype(lw.ffn_gate_exps.type);
    const uint32_t qu = ggml_to_qtype(lw.ffn_up_exps.type);
    const uint32_t qd = ggml_to_qtype(lw.ffn_down_exps.type);
    const uint32_t qsg = ggml_to_qtype(lw.ffn_gate_shexp.type);
    const uint32_t qsu = ggml_to_qtype(lw.ffn_up_shexp.type);
    const uint32_t qsd = ggml_to_qtype(lw.ffn_down_shexp.type);

    const bool use_wmma_moe = (batch >= 32u) && rt->caps().has_coop_matrix_f16;
    const bool use_dp4a_prefill_moe = can_use_dp4a_prefill_moe(rt, lw, cfg, batch);
    const uint32_t chunk = (batch == 1u) ? 1u : ((batch <= 3u) ? 3u : ((batch <= 5u) ? 5u : 8u));
    const uint32_t chunk_idx = (batch <= 3u) ? 0u : ((batch <= 5u) ? 1u : 2u);
    const bool has_had_down = cfg.strix_hadamard_moe_down && (lw.layer_idx < cfg.n_layers);
    const bool use_fused_q8_gate_up = can_use_fused_q8_gate_up(
        rt->caps().has_dp4a, use_wmma_moe, has_had_down, impl_->use_moe_b1_fused,
        D, F, SF, batch, qg, qu, qd, qsg, qsu, qsd);
    const bool b1_parallel_sh_q8 = (batch == 1u) && impl_->use_shared_overlap && use_fused_q8_gate_up;

    // 1. Barrier: ensure moe_router outputs (and indirect_cmd when batch > 1, or shared_gate_up at B==1) are visible!
    if (batch > 1u) {
        VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                           VK_ACCESS_SHADER_WRITE_BIT,
                           VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_INDIRECT_COMMAND_READ_BIT};
        vkCmdPipelineBarrier(cb,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT,
                             0, 1, &mb, 0, nullptr, 0, nullptr);
    } else if (impl_->use_shared_overlap) {
        rt->cmd_barrier_compute(cb);
    }

    if (!use_wmma_moe) {
        impl_->ensure_q8(cb, sc.mixed.bda, sc.q8_act_q.bda, sc.q8_act_ds.bda, D, batch);
    }

    if (batch == 1u) {
        PcMoeGateUp pc{};
        pc.wg_addr      = lw.ffn_gate_exps.bda;
        pc.wu_addr      = lw.ffn_up_exps.bda;
        pc.xq_addr      = sc.q8_act_q.bda;
        pc.xds_addr     = sc.q8_act_ds.bda;
        pc.out_addr     = use_fused_q8_gate_up ? sc.moe_act_q8_q.bda : sc.moe_act_f32.bda;
        pc.out_ds_addr  = use_fused_q8_gate_up ? sc.moe_act_q8_ds.bda : 0ul;
        pc.idx_a_addr   = sc.topk_ids.bda;
        pc.idx_b_addr   = sc.topk_active_k.bda;
        pc.g_exp_stride = lw.gate_exp_stride;
        pc.u_exp_stride = lw.up_exp_stride;
        pc.K            = D;
        pc.N            = F;
        pc.B            = 1u;
        const uint32_t gx = use_fused_q8_gate_up ? (F >> 5) : ((F + 3u) >> 2);
        rt->cmd_dispatch(cb, impl_->get_moe_gate_up(qg, qu, use_fused_q8_gate_up ? 5u : 0u, 1u, 1u),
                         &pc, sizeof(pc), gx, uint32_t(cfg.top_k), 1u);
    } else {
        PcMoeGateUp pc{};
        pc.wg_addr      = lw.ffn_gate_exps.bda;
        pc.wu_addr      = lw.ffn_up_exps.bda;
        pc.xq_addr      = use_wmma_moe ? sc.mixed.bda : sc.q8_act_q.bda;
        pc.xds_addr     = use_wmma_moe ? 0ul : sc.q8_act_ds.bda;
        pc.out_addr     = use_fused_q8_gate_up ? sc.moe_act_q8_q.bda : sc.moe_act_f32.bda;
        pc.out_ds_addr  = use_fused_q8_gate_up ? sc.moe_act_q8_ds.bda : 0ul;
        pc.idx_a_addr   = sc.moe_group_expert.bda;
        pc.idx_b_addr   = sc.moe_group_start.bda;
        pc.idx_c_addr   = sc.moe_group_count.bda;
        pc.idx_d_addr   = sc.moe_sorted_pairs.bda;
        pc.idx_e_addr   = sc.moe_sorted_toks.bda;
        pc.g_exp_stride = lw.gate_exp_stride;
        pc.u_exp_stride = lw.up_exp_stride;
        pc.K            = D;
        pc.N            = F;
        pc.B            = batch;
        const auto& pipe = use_wmma_moe
            ? impl_->get_moe_gate_up(qg, qu, 3u, 1u, 0u)
            : (use_dp4a_prefill_moe
                ? impl_->get_moe_gate_up(qg, qu, 8u, 1u, 1u)
                : impl_->get_moe_gate_up(qg, qu, use_fused_q8_gate_up ? 6u : 1u, chunk, 1u));
        rt->cmd_dispatch_indirect(cb, pipe, &pc, sizeof(pc),
                                  sc.moe_indirect_cmd.buffer, sc.moe_indirect_cmd.offset + 0u);
    }

    // Shared expert fused gate + up + SwiGLU (skipped here when shared overlap already launched it!)
    if (!impl_->use_shared_overlap) {
        PcMoeGateUp pc{};
        pc.wg_addr     = lw.ffn_gate_shexp.bda;
        pc.wu_addr     = lw.ffn_up_shexp.bda;
        pc.xq_addr     = use_wmma_moe ? sc.mixed.bda : sc.q8_act_q.bda;
        pc.xds_addr    = use_wmma_moe ? 0ul : sc.q8_act_ds.bda;
        pc.out_addr    = use_fused_q8_gate_up ? sc.sh_act_q8_q.bda : sc.sh_act_f32.bda;
        pc.out_ds_addr = use_fused_q8_gate_up ? sc.sh_act_q8_ds.bda : 0ul;
        pc.K           = D;
        pc.N           = SF;
        pc.B           = batch;
        if (use_wmma_moe) {
            rt->cmd_dispatch(cb, impl_->get_moe_gate_up(qsg, qsu, 4u, 1u, 0u), &pc, sizeof(pc),
                             (SF + 63u) >> 6, (batch + 31u) >> 5, 1u);
        } else if (use_dp4a_prefill_moe) {
            rt->cmd_dispatch(cb, impl_->get_moe_gate_up(qsg, qsu, 9u, 1u, 1u), &pc, sizeof(pc),
                             (SF + 63u) >> 6, (batch + 31u) >> 5, 1u);
        } else {
            const uint32_t gx = use_fused_q8_gate_up ? (SF >> 5) : ((SF + 3u) >> 2);
            rt->cmd_dispatch(cb, impl_->get_moe_gate_up(qsg, qsu, use_fused_q8_gate_up ? 7u : 2u, chunk, 1u),
                             &pc, sizeof(pc), gx, (batch + chunk - 1u) / chunk, 1u);
        }
    }
    if (b1_parallel_sh_q8) {
        // Overlap 1-WG shared Q8_1 quantize alongside routed MODE 5 before the single barrier
        cmd_quantize_q8_1(cb, sc.sh_act_f32.bda, sc.sh_act_q8_q.bda, sc.sh_act_q8_ds.bda, SF, 1u);
    }
    rt->cmd_barrier_compute(cb);

    // Tier 2 Hadamard-Down (H_512 on SwiGLU outputs before ffn_down_exps & ffn_down_shexp on blk.0..39)
    if (has_had_down) {
        cmd_fwht(cb, sc.moe_act_f32.bda, F, batch * uint32_t(cfg.top_k) * F);
        if (!impl_->use_shared_overlap || !use_wmma_moe) {
            cmd_fwht(cb, sc.sh_act_f32.bda, SF, batch * SF);
        }
        rt->cmd_barrier_compute(cb);
    }

    // 3. Down projections (Wave32 DP4A for B < 32, FP16 WMMA for B >= 32)
    const bool sh_down_already_dispatched = impl_->use_shared_overlap && (batch > 1u) && (use_wmma_moe || use_fused_q8_gate_up);
    if (!use_wmma_moe) {
        if (!use_fused_q8_gate_up) {
            cmd_quantize_q8_1(cb, sc.moe_act_f32.bda, sc.moe_act_q8_q.bda, sc.moe_act_q8_ds.bda, F, batch * uint32_t(cfg.top_k));
            cmd_quantize_q8_1(cb, sc.sh_act_f32.bda,  sc.sh_act_q8_q.bda,  sc.sh_act_q8_ds.bda,  SF, batch);
            rt->cmd_barrier_compute(cb);
            impl_->q8_cb = cb; impl_->q8_src = sc.sh_act_f32.bda; impl_->q8_dst_q = sc.sh_act_q8_q.bda;
            impl_->q8_k = SF; impl_->q8_b = batch;
        }
    }

    if (batch == 1u) {
        PcMoeDown pc{};
        pc.wd_addr      = lw.ffn_down_exps.bda;
        pc.xq_addr      = sc.moe_act_q8_q.bda;
        pc.xds_addr     = sc.topk_weights.bda;
        pc.out_addr     = sc.proj_out.bda;
        pc.idx_a_addr   = sc.topk_ids.bda;
        pc.idx_b_addr   = sc.topk_active_k.bda;
        pc.idx_c_addr   = lw.ffn_down_shexp.bda;
        pc.idx_d_addr   = sc.sh_act_q8_q.bda;
        pc.sh_gate_addr = sc.shared_gate.bda;
        pc.d_exp_stride = lw.down_exp_stride;
        pc.moe_xds_addr = sc.moe_act_q8_ds.bda;
        pc.sh_xds_addr  = sc.sh_act_q8_ds.bda;
        pc.K            = F;
        pc.N            = D;
        pc.B            = 1u;
        rt->cmd_dispatch(cb, impl_->get_moe_down_single(qd, qsd, 1u), &pc, sizeof(pc), (D + 3u) >> 2, 1u, 1u);
        return;
    }

    {
        PcMoeDown pc{};
        pc.wd_addr      = lw.ffn_down_exps.bda;
        pc.xq_addr      = use_wmma_moe ? sc.moe_act_f32.bda : sc.moe_act_q8_q.bda;
        pc.out_addr     = sc.moe_down.bda;
        pc.idx_a_addr   = sc.moe_group_expert.bda;
        pc.idx_b_addr   = sc.moe_group_start.bda;
        pc.idx_c_addr   = sc.moe_group_count.bda;
        pc.idx_d_addr   = sc.moe_sorted_pairs.bda;
        pc.d_exp_stride = lw.down_exp_stride;
        pc.moe_xds_addr = use_wmma_moe ? 0ul : sc.moe_act_q8_ds.bda;
        pc.K            = F;
        pc.N            = D;
        pc.B            = batch;
        const auto& pipe = (use_wmma_moe && impl_->moe_down_wmma[qd].valid())
            ? impl_->moe_down_wmma[qd]
            : ((use_dp4a_prefill_moe && impl_->moe_down_dp4a_prefill[qd].valid())
                ? impl_->moe_down_dp4a_prefill[qd]
                : impl_->moe_down_grp[chunk_idx][qd]);
        rt->cmd_dispatch_indirect(cb, pipe, &pc, sizeof(pc),
                                  sc.moe_indirect_cmd.buffer, sc.moe_indirect_cmd.offset + 16u);
    }
    if (!sh_down_already_dispatched) {
        cmd_linear(cb, lw.ffn_down_shexp, use_fused_q8_gate_up ? 0ul : sc.sh_act_f32.bda,
                   sc.sh_act_q8_q.bda, sc.sh_act_q8_ds.bda, sc.sh_down.bda, batch, false);
    }
    rt->cmd_barrier_compute(cb);

    // 4. Weighted combine: proj_out[b, d] = sum w * moe_down + shared_gate * sh_down
    {
        PcMoeDown pc{};
        pc.wd_addr    = sc.moe_down.bda;
        pc.xq_addr    = sc.sh_down.bda;
        pc.xds_addr   = sc.topk_weights.bda;
        pc.out_addr   = sc.proj_out.bda;
        pc.idx_a_addr = sc.topk_active_k.bda;
        pc.idx_b_addr = sc.shared_gate.bda;
        pc.K          = F;
        pc.N          = D;
        pc.B          = batch;
        rt->cmd_dispatch(cb, impl_->moe_combine, &pc, sizeof(pc), (batch * D + 127u) >> 7);
    }
}

void VkKernelDispatch::cmd_moe_slab_dispatch(VkCommandBuffer cb, const Qwen4LayerWeights& lw, Qwen4Scratch& sc,
                                             const Qwen4Config& cfg, uint32_t batch, uint32_t n_hits,
                                             bool has_cpu_miss, bool router_already_q8,
                                             uint32_t n_native_groups,
                                             uint32_t slab_gate_off,
                                             uint32_t slab_up_off,
                                             uint32_t slab_down_off) {
    auto* rt = impl_->rt;
    const uint32_t D   = static_cast<uint32_t>(cfg.d_model);
    const uint32_t F   = static_cast<uint32_t>(cfg.moe_ffn);
    const uint32_t SF  = static_cast<uint32_t>(cfg.shared_ffn);
    const uint32_t qg  = ggml_to_qtype(lw.ffn_gate_exps.type);
    const uint32_t qu  = ggml_to_qtype(lw.ffn_up_exps.type);
    const uint32_t qd  = ggml_to_qtype(lw.ffn_down_exps.type);
    const uint32_t qsg = ggml_to_qtype(lw.ffn_gate_shexp.type);
    const uint32_t qsu = ggml_to_qtype(lw.ffn_up_shexp.type);
    const uint32_t qsd = ggml_to_qtype(lw.ffn_down_shexp.type);

    const bool has_had_down   = cfg.strix_hadamard_moe_down && (lw.layer_idx < cfg.n_layers);
    const bool use_fused_q8   = !has_had_down && ((F & 31u) == 0u);
    const bool use_wmma_moe   = (batch >= 32u) && rt->caps().has_coop_matrix_f16;
    const bool use_dp4a_pref  = can_use_dp4a_prefill_moe(rt, lw, cfg, batch);
    const bool router_fused_q8 = can_use_fused_q8_gate_up(
        rt->caps().has_dp4a, use_wmma_moe, has_had_down, impl_->use_moe_b1_fused,
        D, F, SF, batch, qg, qu, qd, qsg, qsu, qsd);
    const uint32_t chunk = (batch == 1u) ? 1u : ((batch <= 3u) ? 3u : ((batch <= 5u) ? 5u : 8u));
    const uint64_t cpu_miss_bda = (has_cpu_miss && sc.moe_slab_cpu_out.valid()) ? sc.moe_slab_cpu_out.bda : 0ul;

    // Ensure Q8_1 activations of sc.mixed are valid (already quantized by cmd_moe_router when !use_wmma_moe)
    if (!router_already_q8) {
        cmd_quantize_q8_1(cb, sc.mixed.bda, sc.q8_act_q.bda, sc.q8_act_ds.bda, D, batch);
        rt->cmd_barrier_compute(cb);
    }

    auto dispatch_shared_gate_up_f32 = [&]() {
        PcMoeGateUp pc{};
        pc.wg_addr     = lw.ffn_gate_shexp.bda;
        pc.wu_addr     = lw.ffn_up_shexp.bda;
        pc.xq_addr     = use_wmma_moe ? sc.mixed.bda : sc.q8_act_q.bda;
        pc.xds_addr    = use_wmma_moe ? 0ul : sc.q8_act_ds.bda;
        pc.out_addr    = sc.sh_act_f32.bda;
        pc.out_ds_addr = 0ul;
        pc.K           = D;
        pc.N           = SF;
        pc.B           = batch;
        if (use_wmma_moe) {
            rt->cmd_dispatch(cb, impl_->get_moe_gate_up(qsg, qsu, 4u, 1u, 0u), &pc, sizeof(pc),
                             (SF + 63u) >> 6, (batch + 31u) >> 5, 1u);
        } else if (use_dp4a_pref) {
            rt->cmd_dispatch(cb, impl_->get_moe_gate_up(qsg, qsu, 9u, 1u, 1u), &pc, sizeof(pc),
                             (SF + 63u) >> 6, (batch + 31u) >> 5, 1u);
        } else {
            rt->cmd_dispatch(cb, impl_->get_moe_gate_up(qsg, qsu, 2u, chunk, 1u),
                             &pc, sizeof(pc), (SF + 3u) >> 2, (batch + chunk - 1u) / chunk, 1u);
        }
    };

    const bool can_fuse_b1 = (batch == 1u) && (SF == F) && (qg < 5u) && (qu < 5u) && (qd < 5u) && (qsd < 5u);
    if (can_fuse_b1) {
        // Fast B=1 single-token decode path:
        //   Dispatch 1: Slab Gate+Up+SwiGLU(+Q8_1) for all GPU hits + parallel sh_act quantize
        //   Dispatch 2: Fused all-hits Slab Down + Shared Down + optional CPU-miss add -> proj_out!
        if (n_hits > 0u) {
            PcMoeSlab pc{};
            pc.descs_addr = sc.moe_slab_descs.bda;
            pc.xq_addr    = sc.q8_act_q.bda;
            pc.xds_addr   = sc.q8_act_ds.bda;
            pc.out_addr   = use_fused_q8 ? sc.moe_act_q8_q.bda : sc.moe_act_f32.bda;
            pc.aux0_addr  = use_fused_q8 ? sc.moe_act_q8_ds.bda : 0ul;
            pc.K          = D;
            pc.N          = F;
            pc.B          = 1u;
            pc.n_hits     = n_hits;
            if (use_fused_q8) {
                rt->cmd_dispatch(cb, impl_->get_moe_slab(qg, qu, 3u), &pc, sizeof(pc), F >> 5, n_hits, 1u);
            } else {
                rt->cmd_dispatch(cb, impl_->get_moe_slab(qg, qu, 0u), &pc, sizeof(pc), (F + 3u) >> 2, n_hits, 1u);
            }
        }
        if (!impl_->use_shared_overlap) {
            dispatch_shared_gate_up_f32();
            rt->cmd_barrier_compute(cb);
        }
        if (has_had_down) {
            if (impl_->use_shared_overlap) {
                rt->cmd_barrier_compute(cb);
            }
            if (n_hits > 0u) {
                cmd_fwht(cb, sc.moe_act_f32.bda, F, n_hits * F);
            }
            cmd_fwht(cb, sc.sh_act_f32.bda, SF, SF);
            rt->cmd_barrier_compute(cb);
            if (n_hits > 0u) {
                cmd_quantize_q8_1(cb, sc.moe_act_f32.bda, sc.moe_act_q8_q.bda, sc.moe_act_q8_ds.bda, F, n_hits);
            }
            cmd_quantize_q8_1(cb, sc.sh_act_f32.bda, sc.sh_act_q8_q.bda, sc.sh_act_q8_ds.bda, SF, 1u);
        } else {
            // If shared overlap already wrote sc.sh_act_f32 in cmd_moe_router, quantize in parallel with MODE 3!
            // (If router wrote sh_act_q8 instead because !b1_parallel_sh_q8, note that at B=1 router only writes
            //  sh_act_q8 when !use_shared_overlap, or when b1_parallel_sh_q8 is false i.e. !use_fused_q8_gate_up,
            //  in which case sh_act_f32 was written!)
            cmd_quantize_q8_1(cb, sc.sh_act_f32.bda, sc.sh_act_q8_q.bda, sc.sh_act_q8_ds.bda, SF, 1u);
            if (n_hits > 0u && !use_fused_q8) {
                rt->cmd_barrier_compute(cb);
                cmd_quantize_q8_1(cb, sc.moe_act_f32.bda, sc.moe_act_q8_q.bda, sc.moe_act_q8_ds.bda, F, n_hits);
            }
        }
        rt->cmd_barrier_compute(cb);

        PcMoeSlab pc{};
        pc.descs_addr    = sc.moe_slab_descs.bda;
        pc.xq_addr       = sc.moe_act_q8_q.bda;
        pc.xds_addr      = sc.moe_act_q8_ds.bda;
        pc.out_addr      = sc.proj_out.bda;
        pc.aux0_addr     = lw.ffn_down_shexp.bda;
        pc.aux1_addr     = sc.sh_act_q8_q.bda;
        pc.aux2_addr     = sc.sh_act_q8_ds.bda;
        pc.aux3_addr     = sc.shared_gate.bda;
        pc.cpu_miss_addr = cpu_miss_bda;
        pc.K             = F;
        pc.N             = D;
        pc.B             = 1u;
        pc.n_hits        = n_hits;
        rt->cmd_dispatch(cb, impl_->get_moe_slab(qd, qsd, 4u), &pc, sizeof(pc), (D + 3u) >> 2, 1u, 1u);
        return;
    }

    // General B >= 1 path (DFlash2 verify B=2..8, Prefill B=16..512, or non-DP4A shared expert)
    const bool sh_down_already = impl_->use_shared_overlap && (batch > 1u) && (use_wmma_moe || router_fused_q8);
    const bool use_grouped_native = (batch > 1u) && (n_hits > 0u) && (n_native_groups > 0u) &&
                                    (n_native_groups < n_hits) && sc.moe_slab_groups.valid() &&
                                    use_fused_q8 && (qg <= 2u) && (qu <= 2u) && (qd <= 2u);
    if (n_hits > 0u) {
        if (use_grouped_native) {
            const auto& pipe_g = impl_->get_moe_slab_grouped(qg, qu, 0u);
            if (pipe_g.valid()) {
                VkKernelDispatch::Impl::PcMoeSlabGrouped pg{};
                pg.groups_addr = sc.moe_slab_groups.bda;
                pg.xq_addr     = sc.q8_act_q.bda;
                pg.xds_addr    = sc.q8_act_ds.bda;
                pg.out_addr    = sc.moe_act_q8_q.bda;
                pg.aux0_addr   = sc.moe_act_q8_ds.bda;
                pg.gate_off    = slab_gate_off;
                pg.up_off      = slab_up_off;
                pg.down_off    = slab_down_off;
                pg.K           = D;
                pg.N           = F;
                pg.num_groups  = n_native_groups;
                rt->cmd_dispatch(cb, pipe_g, &pg, sizeof(pg), F >> 5, n_native_groups, 1u);
            } else {
                PcMoeSlab pc{};
                pc.descs_addr = sc.moe_slab_descs.bda;
                pc.xq_addr    = sc.q8_act_q.bda;
                pc.xds_addr   = sc.q8_act_ds.bda;
                pc.out_addr   = sc.moe_act_q8_q.bda;
                pc.aux0_addr  = sc.moe_act_q8_ds.bda;
                pc.K          = D;
                pc.N          = F;
                pc.B          = batch;
                pc.n_hits     = n_hits;
                rt->cmd_dispatch(cb, impl_->get_moe_slab(qg, qu, 3u), &pc, sizeof(pc), F >> 5, n_hits, 1u);
            }
        } else {
            PcMoeSlab pc{};
            pc.descs_addr = sc.moe_slab_descs.bda;
            pc.xq_addr    = sc.q8_act_q.bda;
            pc.xds_addr   = sc.q8_act_ds.bda;
            pc.out_addr   = use_fused_q8 ? sc.moe_act_q8_q.bda : sc.moe_act_f32.bda;
            pc.aux0_addr  = use_fused_q8 ? sc.moe_act_q8_ds.bda : 0ul;
            pc.K          = D;
            pc.N          = F;
            pc.B          = batch;
            pc.n_hits     = n_hits;
            if (use_fused_q8) {
                rt->cmd_dispatch(cb, impl_->get_moe_slab(qg, qu, 3u), &pc, sizeof(pc), F >> 5, n_hits, 1u);
            } else {
                rt->cmd_dispatch(cb, impl_->get_moe_slab(qg, qu, 0u), &pc, sizeof(pc), (F + 3u) >> 2, n_hits, 1u);
            }
        }
    }
    if (!sh_down_already && !impl_->use_shared_overlap) {
        dispatch_shared_gate_up_f32();
    }
    if (n_hits > 0u || (!sh_down_already && !impl_->use_shared_overlap)) {
        rt->cmd_barrier_compute(cb);
    }

    if (has_had_down) {
        if (n_hits > 0u) {
            cmd_fwht(cb, sc.moe_act_f32.bda, F, n_hits * F);
        }
        if (!sh_down_already && (!impl_->use_shared_overlap || !use_wmma_moe)) {
            cmd_fwht(cb, sc.sh_act_f32.bda, SF, batch * SF);
        }
        rt->cmd_barrier_compute(cb);
    }

    if (n_hits > 0u && !use_fused_q8) {
        cmd_quantize_q8_1(cb, sc.moe_act_f32.bda, sc.moe_act_q8_q.bda, sc.moe_act_q8_ds.bda, F, n_hits);
        rt->cmd_barrier_compute(cb);
    }

    if (n_hits > 0u) {
        if (use_grouped_native) {
            const auto& pipe_d = impl_->get_moe_slab_grouped(qd, 0u, 1u);
            if (pipe_d.valid()) {
                VkKernelDispatch::Impl::PcMoeSlabGrouped pg{};
                pg.groups_addr = sc.moe_slab_groups.bda;
                pg.xq_addr     = sc.moe_act_q8_q.bda;
                pg.xds_addr    = sc.moe_act_q8_ds.bda;
                pg.out_addr    = sc.moe_down.bda;
                pg.gate_off    = slab_gate_off;
                pg.up_off      = slab_up_off;
                pg.down_off    = slab_down_off;
                pg.K           = F;
                pg.N           = D;
                pg.num_groups  = n_native_groups;
                rt->cmd_dispatch(cb, pipe_d, &pg, sizeof(pg), (D + 3u) >> 2, n_native_groups, 1u);
            } else {
                PcMoeSlab pc{};
                pc.descs_addr = sc.moe_slab_descs.bda;
                pc.xq_addr    = sc.moe_act_q8_q.bda;
                pc.xds_addr   = sc.moe_act_q8_ds.bda;
                pc.out_addr   = sc.moe_down.bda;
                pc.K          = F;
                pc.N          = D;
                pc.B          = batch;
                pc.n_hits     = n_hits;
                rt->cmd_dispatch(cb, impl_->get_moe_slab(qd, 0u, 1u), &pc, sizeof(pc), (D + 3u) >> 2, n_hits, 1u);
            }
        } else {
            PcMoeSlab pc{};
            pc.descs_addr = sc.moe_slab_descs.bda;
            pc.xq_addr    = sc.moe_act_q8_q.bda;
            pc.xds_addr   = sc.moe_act_q8_ds.bda;
            pc.out_addr   = sc.moe_down.bda;
            pc.K          = F;
            pc.N          = D;
            pc.B          = batch;
            pc.n_hits     = n_hits;
            rt->cmd_dispatch(cb, impl_->get_moe_slab(qd, 0u, 1u), &pc, sizeof(pc), (D + 3u) >> 2, n_hits, 1u);
        }
    }
    if (!sh_down_already) {
        cmd_linear(cb, lw.ffn_down_shexp, sc.sh_act_f32.bda,
                   sc.sh_act_q8_q.bda, sc.sh_act_q8_ds.bda, sc.sh_down.bda, batch, false);
    }
    if (n_hits > 0u || !sh_down_already) {
        rt->cmd_barrier_compute(cb);
    }

    {
        PcMoeSlab pc{};
        pc.descs_addr    = sc.moe_slab_descs.bda;
        pc.out_addr      = sc.proj_out.bda;
        pc.aux0_addr     = sc.moe_down.bda;
        pc.aux1_addr     = sc.sh_down.bda;
        pc.aux2_addr     = sc.moe_slab_tok_ranges.bda;
        pc.aux3_addr     = sc.shared_gate.bda;
        pc.cpu_miss_addr = cpu_miss_bda;
        pc.K             = F;
        pc.N             = D;
        pc.B             = batch;
        pc.n_hits        = n_hits;
        rt->cmd_dispatch(cb, impl_->get_moe_slab(0u, 0u, 2u), &pc, sizeof(pc), (batch * D + 127u) >> 7, 1u, 1u);
    }
}

void VkKernelDispatch::cmd_moe_slab_add_cpu_miss(VkCommandBuffer cb, uint64_t proj_out_bda,
                                                 uint64_t cpu_miss_bda, uint32_t batch, uint32_t d_model) {
    if (proj_out_bda == 0ul || cpu_miss_bda == 0ul || batch == 0u || d_model == 0u) return;
    auto* rt = impl_->rt;
    PcMoeSlab pc{};
    pc.out_addr      = proj_out_bda;
    pc.cpu_miss_addr = cpu_miss_bda;
    pc.N             = d_model;
    pc.B             = batch;
    rt->cmd_dispatch(cb, impl_->get_moe_slab(0u, 0u, 5u), &pc, sizeof(pc), (batch * d_model + 127u) >> 7, 1u, 1u);
}

bool VkKernelDispatch::supports_dual_prec_direct(const Qwen4Config& cfg,
                                                 const std::vector<Qwen4LayerWeights>& layers,
                                                 bool require_eora16) const {
    if (!impl_ || !impl_->rt) return false;
    if (!impl_->rt->caps().has_dp4a) return false;
    if (!impl_->wht64_q8_64.valid()) return false;
    if (require_eora16 && !impl_->htq2_eora_proj_a.valid()) return false;
    const size_t nl = std::min<size_t>(static_cast<size_t>(std::max(0, cfg.n_layers)), layers.size());
    if (nl == 0u) return false;
    for (size_t il = 0u; il < nl; ++il) {
        const auto& lw = layers[il];
        const uint32_t qg  = ggml_to_qtype(lw.ffn_gate_exps.type);
        const uint32_t qu  = ggml_to_qtype(lw.ffn_up_exps.type);
        const uint32_t qd  = ggml_to_qtype(lw.ffn_down_exps.type);
        const uint32_t qsd = ggml_to_qtype(lw.ffn_down_shexp.type);
        const uint32_t cold_fmt = (lw.strixe2_htq3_down ? 1u : 0u) | (lw.strixe2_milo_q4_eora16_gu ? 2u : 0u);
        if (qg > 2u || qu > 2u || qd > 2u) return false;
        if (!impl_->get_moe_dual_prec(qg, qu, qd, qsd, 0u, cold_fmt).valid() ||
            !impl_->get_moe_dual_prec(qg, qu, qd, qsd, 1u, cold_fmt).valid()) {
            return false;
        }
    }
    return true;
}

void VkKernelDispatch::cmd_moe_dual_prec_direct(VkCommandBuffer cb, const Qwen4LayerWeights& lw, Qwen4Scratch& sc,
                                                const Qwen4Config& cfg, uint32_t batch, bool router_already_q8) {
    if (!impl_ || !impl_->rt || batch == 0u || lw.dual_prec_bda_table == 0ul) return;
    if (!impl_->wht64_q8_64.valid()) return;
    auto* rt = impl_->rt;
    const uint32_t D    = static_cast<uint32_t>(cfg.d_model);
    const uint32_t F    = static_cast<uint32_t>(cfg.moe_ffn);
    const uint32_t SF   = static_cast<uint32_t>(cfg.shared_ffn);
    const uint32_t topk = static_cast<uint32_t>(cfg.top_k);
    const uint32_t total_pairs = batch * topk;
    const uint32_t qg   = ggml_to_qtype(lw.ffn_gate_exps.type);
    const uint32_t qu   = ggml_to_qtype(lw.ffn_up_exps.type);
    const uint32_t qd   = ggml_to_qtype(lw.ffn_down_exps.type);
    const uint32_t qsg  = ggml_to_qtype(lw.ffn_gate_shexp.type);
    const uint32_t qsu  = ggml_to_qtype(lw.ffn_up_shexp.type);
    const uint32_t qsd  = ggml_to_qtype(lw.ffn_down_shexp.type);
    const uint32_t cold_fmt = (lw.strixe2_htq3_down ? 1u : 0u) | (lw.strixe2_milo_q4_eora16_gu ? 2u : 0u);
    const auto& dp_pipe0 = impl_->get_moe_dual_prec(qg, qu, qd, qsd, 0u, cold_fmt);
    const auto& dp_pipe1 = impl_->get_moe_dual_prec(qg, qu, qd, qsd, 1u, cold_fmt);
    if (!dp_pipe0.valid() || !dp_pipe1.valid()) return;

    const bool use_wmma_moe   = (batch >= 32u) && rt->caps().has_coop_matrix_f16;
    const bool use_dp4a_pref  = can_use_dp4a_prefill_moe(rt, lw, cfg, batch);
    const bool router_fused_q8 = can_use_fused_q8_gate_up(
        rt->caps().has_dp4a, use_wmma_moe, /*has_had_down=*/false, impl_->use_moe_b1_fused,
        D, F, SF, batch, qg, qu, qd, qsg, qsu, qsd);
    const bool sh_down_already = impl_->use_shared_overlap && (batch > 1u) && (use_wmma_moe || router_fused_q8);
    const bool inline_b1_sh = (batch == 1u) && (SF == F);
    const bool use_gu_eora16   = (lw.strixe2_inline_eora16 || lw.strixe2_milo_q4_eora16_gu) &&
                                 lw.eora_a_in_bda != 0ul && sc.htq2_eora_z.valid() &&
                                 impl_->htq2_eora_proj_a.valid();
    const bool use_down_eora16 = lw.strixe2_inline_eora16 && (cold_fmt == 0u) &&
                                 lw.eora_a_down_bda != 0ul && sc.htq2_eora_z.valid() &&
                                 impl_->htq2_eora_proj_a.valid();

    impl_->invalidate_q8();

    // 1. Prepare Q8_1 (if not already quantized by router), WHT64+Q8_64(mixed), and Z_in = A_in @ mixed in parallel!
    if (!router_already_q8) {
        cmd_quantize_q8_1(cb, sc.mixed.bda, sc.q8_act_q.bda, sc.q8_act_ds.bda, D, batch);
    }
    struct PcWht64Q8 { uint64_t src_addr; uint64_t dst_addr; uint32_t total_blocks; uint32_t sc_offset_bytes; };
    const uint32_t x_sc_off = (batch * D + 255u) & ~255u;
    {
        const uint32_t x_blks = (batch * D) / 64u;
        PcWht64Q8 pw{sc.mixed.bda, sc.htq2_x_q8.bda, x_blks, x_sc_off};
        rt->cmd_dispatch(cb, impl_->wht64_q8_64, &pw, sizeof(pw), (x_blks + 3u) / 4u, 1u, 1u);
    }
    if (use_gu_eora16) {
        PcHtq2EoraMoe pa{};
        pa.a_or_w_addr = lw.eora_a_in_bda;
        pa.x_addr      = sc.mixed.bda;
        pa.out_addr    = sc.htq2_eora_z.bda;
        pa.K           = D;
        pa.N           = batch;
        rt->cmd_dispatch(cb, impl_->htq2_eora_proj_a, &pa, sizeof(pa), batch, 1u, 1u);
    }
    if (!impl_->use_shared_overlap && !sh_down_already) {
        const uint32_t chunk = (batch == 1u) ? 1u : ((batch <= 3u) ? 3u : ((batch <= 5u) ? 5u : 8u));
        PcMoeGateUp pc{};
        pc.wg_addr  = lw.ffn_gate_shexp.bda;
        pc.wu_addr  = lw.ffn_up_shexp.bda;
        pc.xq_addr  = use_wmma_moe ? sc.mixed.bda : sc.q8_act_q.bda;
        pc.xds_addr = use_wmma_moe ? 0ul : sc.q8_act_ds.bda;
        pc.out_addr = sc.sh_act_f32.bda;
        pc.K = D; pc.N = SF; pc.B = batch;
        if (use_wmma_moe) {
            rt->cmd_dispatch(cb, impl_->get_moe_gate_up(qsg, qsu, 4u, 1u, 0u), &pc, sizeof(pc), (SF + 63u) >> 6, (batch + 31u) >> 5, 1u);
        } else if (use_dp4a_pref) {
            rt->cmd_dispatch(cb, impl_->get_moe_gate_up(qsg, qsu, 9u, 1u, 1u), &pc, sizeof(pc), (SF + 63u) >> 6, (batch + 31u) >> 5, 1u);
        } else {
            rt->cmd_dispatch(cb, impl_->get_moe_gate_up(qsg, qsu, 2u, chunk, 1u), &pc, sizeof(pc), (SF + 3u) >> 2, (batch + chunk - 1u) / chunk, 1u);
        }
    }
    const bool use_indirect_grp = (batch > 1u) && (topk == 8u) &&
                                  (qg <= 2u) && (qu <= 2u) && (qd <= 2u) &&
                                  impl_->get_moe_dual_prec_grp(qg, qu, qd, 0u, cold_fmt).valid() &&
                                  impl_->get_moe_dual_prec_grp(qg, qu, qd, 1u, cold_fmt).valid();
    if (use_indirect_grp) {
        VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                           VK_ACCESS_SHADER_WRITE_BIT,
                           VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_INDIRECT_COMMAND_READ_BIT};
        vkCmdPipelineBarrier(cb,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT,
                             0, 1, &mb, 0, nullptr, 0, nullptr);
    } else {
        rt->cmd_barrier_compute(cb);
    }

    // 2. Dual-Precision Gate + Up + SwiGLU (+ Native Q8_1 / Cold HTQ2+EoRA16/MiLo FP32)
    if (use_indirect_grp) {
        VkKernelDispatch::Impl::PcMoeDualPrecGrouped pg{};
        pg.bda_table_addr    = lw.dual_prec_bda_table;
        pg.grp_exp_addr      = sc.moe_group_expert.bda;
        pg.grp_start_addr    = sc.moe_group_start.bda;
        pg.grp_cnt_addr      = sc.moe_group_count.bda;
        pg.sorted_pairs_addr = sc.moe_sorted_pairs.bda;
        pg.sorted_toks_addr  = sc.moe_sorted_toks.bda;
        pg.xq_addr           = sc.q8_act_q.bda;
        pg.xds_addr          = sc.q8_act_ds.bda;
        pg.out_addr          = sc.moe_act_q8_q.bda;
        pg.aux0_addr         = sc.moe_act_q8_ds.bda;
        pg.htq2_x_addr       = sc.htq2_x_q8.bda;
        pg.htq2_mid_addr     = sc.htq2_mid.bda;
        pg.eora_z_addr       = use_gu_eora16 ? sc.htq2_eora_z.bda : 0ul;
        pg.K                 = D;
        pg.N                 = F;
        pg.q8_sc_off         = x_sc_off;
        pg.slab_off0         = lw.slab_up_off;
        rt->cmd_dispatch_indirect(cb, impl_->get_moe_dual_prec_grp(qg, qu, qd, 0u, cold_fmt), &pg, sizeof(pg),
                                  sc.moe_indirect_cmd.buffer, sc.moe_indirect_cmd.offset + 0u);
    } else {
        VkKernelDispatch::Impl::PcMoeDualPrecDirect p0{};
        p0.bda_table_addr = lw.dual_prec_bda_table;
        p0.topk_ids_addr  = sc.topk_ids.bda;
        p0.topk_wts_addr  = sc.htq2_x_q8.bda;
        p0.topk_ak_addr   = sc.topk_active_k.bda;
        p0.xq_addr        = sc.q8_act_q.bda;
        p0.xds_addr       = sc.q8_act_ds.bda;
        p0.out_addr       = sc.moe_act_q8_q.bda;
        p0.aux0_addr      = sc.moe_act_q8_ds.bda;
        p0.aux1_addr      = sc.htq2_mid.bda;
        p0.aux2_addr      = use_gu_eora16 ? sc.htq2_eora_z.bda : 0ul;
        p0.K              = D;
        p0.N              = F;
        p0.B              = batch;
        p0.topk           = topk;
        p0.q8_sc_off      = x_sc_off;
        p0.slab_off0      = lw.slab_up_off;
        rt->cmd_dispatch(cb, dp_pipe0, &p0, sizeof(p0), F >> 5, total_pairs, 1u);
    }
    if (inline_b1_sh) {
        cmd_quantize_q8_1(cb, sc.sh_act_f32.bda, sc.sh_act_q8_q.bda, sc.sh_act_q8_ds.bda, SF, 1u);
    }
    rt->cmd_barrier_compute(cb);

    // 3. WHT64+Q8_64(htq2_mid) + optional Z_mid = A_down @ htq2_mid (SKIPPED for HTQ3-down / MiLo!)
    const uint32_t m_sc_off = (total_pairs * F + 255u) & ~255u;
    {
        const uint32_t m_blks = (total_pairs * F) / 64u;
        PcWht64Q8 pw{sc.htq2_mid.bda, sc.htq2_x_q8.bda, m_blks, m_sc_off};
        rt->cmd_dispatch(cb, impl_->wht64_q8_64, &pw, sizeof(pw), (m_blks + 3u) / 4u, 1u, 1u);
    }
    if (use_down_eora16) {
        PcHtq2EoraMoe pa{};
        pa.a_or_w_addr = lw.eora_a_down_bda;
        pa.x_addr      = sc.htq2_mid.bda;
        pa.out_addr    = sc.htq2_eora_z.bda;
        pa.K           = F;
        pa.N           = total_pairs;
        rt->cmd_dispatch(cb, impl_->htq2_eora_proj_a, &pa, sizeof(pa), total_pairs, 1u, 1u);
    }
    if (!inline_b1_sh && !sh_down_already) {
        cmd_linear(cb, lw.ffn_down_shexp, sc.sh_act_f32.bda,
                   sc.sh_act_q8_q.bda, sc.sh_act_q8_ds.bda, sc.sh_down.bda, batch, false);
    }
    rt->cmd_barrier_compute(cb);

    // 4. Dual-Precision Down + Shared Down -> sc.proj_out [B, D]
    if (use_indirect_grp) {
        VkKernelDispatch::Impl::PcMoeDualPrecGrouped pg{};
        pg.bda_table_addr    = lw.dual_prec_bda_table;
        pg.grp_exp_addr      = sc.moe_group_expert.bda;
        pg.grp_start_addr    = sc.moe_group_start.bda;
        pg.grp_cnt_addr      = sc.moe_group_count.bda;
        pg.sorted_pairs_addr = sc.moe_sorted_pairs.bda;
        pg.xq_addr           = sc.moe_act_q8_q.bda;
        pg.xds_addr          = sc.moe_act_q8_ds.bda;
        pg.out_addr          = sc.moe_down.bda;
        pg.htq2_x_addr       = sc.htq2_x_q8.bda;
        pg.eora_z_addr       = use_down_eora16 ? sc.htq2_eora_z.bda : 0ul;
        pg.K                 = F;
        pg.N                 = D;
        pg.q8_sc_off         = m_sc_off;
        pg.slab_off0         = lw.slab_down_off;
        rt->cmd_dispatch_indirect(cb, impl_->get_moe_dual_prec_grp(qg, qu, qd, 1u, cold_fmt), &pg, sizeof(pg),
                                  sc.moe_indirect_cmd.buffer, sc.moe_indirect_cmd.offset + 16u);
        rt->cmd_barrier_compute(cb);
        PcMoeDown pc{};
        pc.wd_addr    = sc.moe_down.bda;
        pc.xq_addr    = sc.sh_down.bda;
        pc.xds_addr   = sc.topk_weights.bda;
        pc.out_addr   = sc.proj_out.bda;
        pc.idx_a_addr = sc.topk_active_k.bda;
        pc.idx_b_addr = sc.shared_gate.bda;
        pc.K          = F;
        pc.N          = D;
        pc.B          = batch;
        rt->cmd_dispatch(cb, impl_->moe_combine, &pc, sizeof(pc), (batch * D + 127u) >> 7);
    } else {
        VkKernelDispatch::Impl::PcMoeDualPrecDirect p1{};
        p1.bda_table_addr = lw.dual_prec_bda_table;
        p1.topk_ids_addr  = sc.topk_ids.bda;
        p1.topk_wts_addr  = sc.topk_weights.bda;
        p1.topk_ak_addr   = sc.topk_active_k.bda;
        p1.xq_addr        = sc.moe_act_q8_q.bda;
        p1.xds_addr       = sc.moe_act_q8_ds.bda;
        p1.out_addr       = sc.proj_out.bda;
        p1.aux0_addr      = lw.ffn_down_shexp.bda;
        p1.aux1_addr      = sc.htq2_x_q8.bda;
        p1.aux2_addr      = use_down_eora16 ? sc.htq2_eora_z.bda : 0ul;
        p1.sh_act_q_addr  = inline_b1_sh ? sc.sh_act_q8_q.bda : sc.sh_down.bda;
        p1.sh_act_ds_addr = inline_b1_sh ? sc.sh_act_q8_ds.bda : 0ul;
        p1.sh_gate_addr   = sc.shared_gate.bda;
        p1.K              = F;
        p1.N              = D;
        p1.B              = batch;
        p1.topk           = topk;
        p1.q8_sc_off      = m_sc_off;
        p1.slab_off0      = lw.slab_down_off;
        rt->cmd_dispatch(cb, dp_pipe1, &p1, sizeof(p1), (D + 15u) >> 4, batch, 1u);
    }
}

void VkKernelDispatch::cmd_mtp_eh_prep(VkCommandBuffer cb, const Qwen4LayerWeights& mtp_lw,
                                       Qwen4Scratch& sc, const Qwen4Config& cfg, uint32_t batch) {
    impl_->invalidate_q8();
    auto* rt = impl_->rt;
    const uint32_t D = uint32_t(cfg.d_model);
    const uint32_t HC = uint32_t(cfg.hc_count);

    // 1. RMSNorm(emb_in, enorm) & RMSNorm(mtp_h_in[c], hnorm[c]) -> mtp_eh_concat[b, c, 4096]
    {
        PcHcMix pc{};
        pc.a_addr = sc.mtp_h_in.bda;
        pc.b_addr = sc.emb_in.bda;
        pc.c_addr = mtp_lw.nextn_enorm.bda;
        pc.d_addr = mtp_lw.nextn_hnorm.bda;
        pc.e_addr = sc.mtp_eh_concat.bda;
        pc.mode   = 4u;
        pc.p0     = D;
        pc.p1     = HC;
        pc.p2     = batch;
        pc.eps    = cfg.rms_eps;
        rt->cmd_dispatch(cb, impl_->hc_mix, &pc, sizeof(pc), batch * HC);
        rt->cmd_barrier_compute(cb);
    }

    // 2. Linear: mtp_eh_concat [batch*4, 4096] @ nextn_eh_proj^T [2048, 4096] -> mtp_res_hc [batch*4, 2048]
    cmd_linear(cb, mtp_lw.nextn_eh_proj, sc.mtp_eh_concat.bda, sc.q8_act_q.bda, sc.q8_act_ds.bda,
               sc.mtp_res_hc.bda, batch * HC, false);
}

void VkKernelDispatch::cmd_lm_head_full(VkCommandBuffer cb, const TensorRef& output_w, Qwen4Scratch& sc,
                                        const Qwen4Config& cfg, uint32_t batch) {
    // Direct FP32 for Q4_K/Q5_K/Q6_K/Q8_0/Q3_K; Q2_K uses DP4A Q8_1 (gemv_q2_k.comp)
    const bool use_q8 = (output_w.type == GgmlType::Q2_K);
    cmd_linear(cb, output_w, sc.final_hidden.bda,
               use_q8 ? sc.q8_act_q.bda : 0ul,
               use_q8 ? sc.q8_act_ds.bda : 0ul,
               sc.logits.bda, batch, false);
}

void VkKernelDispatch::cmd_lm_head_shortlist(VkCommandBuffer cb, uint64_t shortlist_w_bda, uint32_t n_shortlist,
                                             uint64_t h_bda, uint64_t q8_q_bda, uint64_t q8_ds_bda,
                                             uint64_t out_logits_bda, uint32_t d_model) {
    auto* rt = impl_->rt;
    impl_->ensure_q8(cb, h_bda, q8_q_bda, q8_ds_bda, d_model, 1u);

    PcLmShortlist pc{shortlist_w_bda, q8_q_bda, q8_ds_bda, out_logits_bda, d_model, n_shortlist};
    rt->cmd_dispatch(cb, impl_->lm_head_shortlist, &pc, sizeof(pc), (n_shortlist + 3u) >> 2);
}

void VkKernelDispatch::cmd_lm_head_indexed(VkCommandBuffer cb, const TensorRef& output_w,
                                           uint64_t h_bda, uint64_t q8_q_bda, uint64_t q8_ds_bda,
                                           uint64_t cand_ids_bda, uint32_t n_cands,
                                           uint64_t out_logits_bda, uint32_t d_model, uint32_t batch) {
    auto* rt = impl_->rt;
    const uint32_t qt = ggml_to_qtype(output_w.type);
    PcLmIndexed pc{output_w.bda, h_bda, 0ul, cand_ids_bda, out_logits_bda, d_model, n_cands, batch, 0u};
    rt->cmd_dispatch(cb, impl_->lm_head_indexed[qt < 5u ? qt : 2u], &pc, sizeof(pc), (n_cands + 3u) >> 2, batch, 1u);
}

void VkKernelDispatch::cmd_argmax(VkCommandBuffer cb, uint64_t logits_bda, uint32_t n_cols, uint32_t batch,
                                  uint64_t out_ids_bda, uint64_t out_vals_bda) {
    PcArgmax pc{logits_bda, out_ids_bda, out_vals_bda, n_cols, batch};
    impl_->rt->cmd_dispatch(cb, impl_->argmax, &pc, sizeof(pc), batch);
}

void VkKernelDispatch::cmd_lm_head_and_argmax(VkCommandBuffer cb, const TensorRef& output_w, Qwen4Scratch& sc,
                                              const Qwen4Config& cfg, uint32_t batch) {
    auto* rt = impl_->rt;
    const uint32_t qt = ggml_to_qtype(output_w.type);
    const uint32_t D = static_cast<uint32_t>(cfg.d_model);
    const uint32_t n_chunks = (uint32_t(cfg.vocab_size) + 63u) >> 6;
    // On discrete NVIDIA GPUs for multi-token verify (B=2..16) on Q8_0 LM head, use coalesced 16x64x128
    // FP16 Tensor Core WMMA with fused 256-byte PCIe bursts + chunk extrema (exact FP16 precision, 0 PCIe readback!).
    // Keep B=1 strictly Direct FP32 (1.64 ms) and keep UMA untouched on Direct FP32 lm_head_extrema.
    const bool k_ok_wmma = (qt == 3u) ? ((D & 31u) == 0u) : ((D & 255u) == 0u);
    if (!rt->caps().is_unified_memory && batch >= 2u && qt == 3u && batch <= 16u &&
        (D & 127u) == 0u && impl_->gemm_wmma_q8_0_b16.valid() &&
        n_chunks <= 4096u && sc.lm_extrema_ids.valid() && sc.lm_extrema_vals.valid()) {
        PcLmExtrema pc{
            output_w.bda, sc.final_hidden.bda, sc.logits.bda,
            sc.lm_extrema_vals.bda, sc.lm_extrema_ids.bda,
            sc.argmax_out.bda, sc.argmax_val.bda,
            D, uint32_t(cfg.vocab_size), batch, n_chunks
        };
        rt->cmd_dispatch(cb, impl_->gemm_wmma_q8_0_b16, &pc, sizeof(pc), n_chunks);
        rt->cmd_barrier_compute(cb);
        rt->cmd_dispatch(cb, impl_->lm_head_extrema_s2, &pc, sizeof(pc), batch);
        return;
    }
    // Prefer software-pipelined bit-exact FP32 lm_head_extrema (with coalesced sLog[8][64] PCIe bursts!)
    // for B=1 (1.64 ms) and UMA multi-token verify.
    if (impl_->use_lmhead_extrema && (qt == 2u || qt == 3u) &&
        batch >= 1u && batch <= std::min<uint32_t>(8u, uint32_t(cfg.max_verify_k)) &&
        (D & 255u) == 0u &&
        n_chunks <= 4096u && sc.lm_extrema_ids.valid() && sc.lm_extrema_vals.valid()) {
        const uint32_t qidx = (qt == 2u) ? 0u : 1u;
        const uint32_t bidx = (batch == 1u) ? 0u : ((batch <= 3u) ? 1u : ((batch <= 5u) ? 2u : 3u));
        PcLmExtrema pc{
            output_w.bda, sc.final_hidden.bda, sc.logits.bda,
            sc.lm_extrema_vals.bda, sc.lm_extrema_ids.bda,
            sc.argmax_out.bda, sc.argmax_val.bda,
            D, uint32_t(cfg.vocab_size), batch, n_chunks
        };
        rt->cmd_dispatch(cb, impl_->lm_head_extrema_s1[qidx][bidx], &pc, sizeof(pc), n_chunks);
        rt->cmd_barrier_compute(cb);
        rt->cmd_dispatch(cb, impl_->lm_head_extrema_s2, &pc, sizeof(pc), batch);
        return;
    }
    if (!rt->caps().is_unified_memory && batch >= 2u && qt < 5u && impl_->gemm_wmma_q[qt].valid() && k_ok_wmma) {
        PcGemvQ pc{output_w.bda, sc.final_hidden.bda, 0ul, sc.logits.bda, D, static_cast<uint32_t>(cfg.vocab_size), batch, 0u};
        rt->cmd_dispatch(cb, impl_->gemm_wmma_q[qt], &pc, sizeof(pc),
                         (batch + 63u) >> 6, (static_cast<uint32_t>(cfg.vocab_size) + 127u) >> 7, 1u);
        rt->cmd_barrier_compute(cb);
        cmd_argmax(cb, sc.logits.bda, static_cast<uint32_t>(cfg.vocab_size), batch,
                   sc.argmax_out.bda, sc.argmax_val.bda);
        return;
    }
    cmd_lm_head_full(cb, output_w, sc, cfg, batch);
    rt->cmd_barrier_compute(cb);
    cmd_argmax(cb, sc.logits.bda, static_cast<uint32_t>(cfg.vocab_size), batch,
               sc.argmax_out.bda, sc.argmax_val.bda);
}

bool VkKernelDispatch::shared_overlap_enabled() const {
    return impl_ && impl_->use_shared_overlap;
}

void VkKernelDispatch::cmd_fwht(VkCommandBuffer cb, uint64_t data_bda, uint32_t block_size, uint32_t total_elems) {
    impl_->invalidate_q8();
    PcFwht pc{data_bda, block_size, total_elems};
    impl_->rt->cmd_dispatch(cb, impl_->fwht, &pc, sizeof(pc), total_elems / block_size);
}

void VkKernelDispatch::cmd_flatquant_kronecker(VkCommandBuffer cb, uint64_t x_bda, uint64_t pl_bda,
                                               uint64_t pr_bda, uint64_t y_bda, uint32_t batch,
                                               uint32_t kron_m, uint32_t kron_n, uint32_t mode) {
    if (!impl_ || !impl_->flatquant_kronecker.valid() || batch == 0u || kron_m == 0u || kron_n == 0u) return;
    impl_->invalidate_q8();
    PcFlatQuantKronecker pc{x_bda, pl_bda, pr_bda, y_bda, batch, kron_m, kron_n, mode};
    impl_->rt->cmd_dispatch(cb, impl_->flatquant_kronecker, &pc, sizeof(pc), batch);
}

void VkKernelDispatch::cmd_htq2_slab_dispatch(VkCommandBuffer cb, const Qwen4LayerWeights& lw,
                                              Qwen4Scratch& sc, const Qwen4Config& cfg,
                                              uint32_t batch, uint32_t num_groups, uint32_t n_htq2_hits,
                                              bool accumulate_into_proj_out, float swiglu_limit) {
    if (!impl_ || batch == 0u || num_groups == 0u || n_htq2_hits == 0u) return;
    auto* rt = impl_->rt;
    const uint32_t D    = static_cast<uint32_t>(cfg.d_model);
    const uint32_t F    = static_cast<uint32_t>(cfg.moe_ffn);
    const uint32_t topk = static_cast<uint32_t>(cfg.top_k);
    if ((D % 64u) != 0u || (F % 64u) != 0u || topk == 0u) return;
    if (!sc.htq2_x_rot.valid() || !sc.htq2_mid.valid() || !sc.htq2_partial.valid() || !sc.htq2_groups.valid()) return;

    impl_->invalidate_q8();

    const bool use_htq2_dp4a = impl_->wht64_q8_64.valid() &&
                               impl_->htq2_moe_swiglu_dp4a.valid() &&
                               impl_->htq2_moe_down_dp4a.valid() &&
                               sc.htq2_x_q8.valid() &&
                               ((D & 63u) == 0u) && ((F & 63u) == 0u);
    const uint32_t cold_fmt = (lw.strixe2_htq3_down ? 1u : 0u) | (lw.strixe2_milo_q4_eora16_gu ? 2u : 0u);
    const auto& eora_swiglu_pipe = impl_->get_htq2_eora_pipe(1u, cold_fmt);
    const auto& eora_down_pipe   = impl_->get_htq2_eora_pipe(2u, cold_fmt);
    const bool use_eora_fast_pipe = use_htq2_dp4a &&
                                    impl_->htq2_eora_proj_a.valid() &&
                                    eora_swiglu_pipe.valid() &&
                                    eora_down_pipe.valid();
    // Fail closed: never fall back to plain 2-bit htq2_moe_down on 3-bit HTQ3-down or MiLo Q4_0 slabs.
    if (cold_fmt != 0u && !use_eora_fast_pipe) return;
    struct PcWht64Q8 { uint64_t src_addr; uint64_t dst_addr; uint32_t total_blocks; uint32_t sc_offset_bytes; };

    // 1. Prepare rotated activation buffer without mutating sc.mixed:
    //    Apply FlatQuant Kronecker (P_L (x) P_R) ONLY when this layer's STRIXE2 cold weights
    //    have kStrixeFlagFlatQuantAbsorbed set; when !apply_fq && use_htq2_dp4a, wht64_q8_64 reads
    //    sc.mixed directly (eliminating a full F32 copy dispatch + compute barrier every layer!).
    const bool apply_fq = lw.strixe2_flatquant_absorbed &&
                          lw.flatquant_pl_bda != 0ul && lw.flatquant_pr_bda != 0ul &&
                          (static_cast<uint64_t>(lw.flatquant_kron_m) * static_cast<uint64_t>(lw.flatquant_kron_n) == D);
    uint64_t wht_src_bda = sc.htq2_x_rot.bda;
    if (apply_fq) {
        cmd_flatquant_kronecker(cb, sc.mixed.bda, lw.flatquant_pl_bda, lw.flatquant_pr_bda,
                                sc.htq2_x_rot.bda, batch, lw.flatquant_kron_m, lw.flatquant_kron_n, 0u);
    } else if (use_htq2_dp4a) {
        wht_src_bda = sc.mixed.bda;
    } else {
        cmd_copy_f32(cb, sc.mixed.bda, sc.htq2_x_rot.bda, batch * D);
    }

    // Zero htq2_partial when any (b, k) pair belongs to native GGUF or CPU miss so htq2_moe_combine
    // never accumulates stale partials from non-HTQ2 slots. Guard transfer write against prior compute.
    const uint32_t total_pairs = batch * topk;
    const bool need_zero_partial = (n_htq2_hits < total_pairs);
    if (need_zero_partial) {
        VkMemoryBarrier c2t{};
        c2t.sType         = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        c2t.srcAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
        c2t.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        vkCmdPipelineBarrier(cb,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             VK_PIPELINE_STAGE_TRANSFER_BIT,
                             0, 1, &c2t, 0, nullptr, 0, nullptr);
        vkCmdFillBuffer(cb, sc.htq2_partial.buffer, sc.htq2_partial.offset,
                        static_cast<VkDeviceSize>(total_pairs) * static_cast<VkDeviceSize>(D) * sizeof(float), 0u);
    }
    if (apply_fq || !use_htq2_dp4a) {
        rt->cmd_barrier_compute(cb);
    }

    const bool use_gu_eora16 = use_eora_fast_pipe &&
                               (lw.strixe2_inline_eora16 || lw.strixe2_milo_q4_eora16_gu) &&
                               lw.eora_a_in_bda != 0ul &&
                               sc.htq2_eora_z.valid();
    const bool use_down_eora16 = use_eora_fast_pipe &&
                                 lw.strixe2_inline_eora16 && (cold_fmt == 0u) &&
                                 lw.eora_a_down_bda != 0ul &&
                                 sc.htq2_eora_z.valid();
    const uint32_t eora_b_off = static_cast<uint32_t>(strixe2_soa_base_stride_bytes(D, F, lw.strixe2_htq3_down));

    // 2. WHT-64 (+ fused Q8_64 when HTQ2-DP4A is active) on [batch, D],
    //    overlapped with Shared-A projection Z_in = A_in @ x_orig when inline EoRA-16/MiLo is active!
    const uint32_t x_sc_off = (batch * D + 255u) & ~255u;
    if (use_htq2_dp4a) {
        const uint32_t x_blks = (batch * D) / 64u;
        PcWht64Q8 pw{wht_src_bda, sc.htq2_x_q8.bda, x_blks, x_sc_off};
        rt->cmd_dispatch(cb, impl_->wht64_q8_64, &pw, sizeof(pw), (x_blks + 3u) / 4u, 1u, 1u);
    } else {
        cmd_fwht(cb, sc.htq2_x_rot.bda, 64u, batch * D);
    }
    if (use_gu_eora16) {
        PcHtq2EoraMoe pa{};
        pa.a_or_w_addr = lw.eora_a_in_bda;
        pa.x_addr      = sc.mixed.bda;
        pa.out_addr    = sc.htq2_eora_z.bda;
        pa.K           = D;
        pa.N           = batch;
        rt->cmd_dispatch(cb, impl_->htq2_eora_proj_a, &pa, sizeof(pa), batch, 1u, 1u);
    }
    rt->cmd_barrier_compute(cb);

    // 3. Fused STRIXE2 SoA HTQ2 Gate + Up (+ optional Inline EoRA-16 / MiLo Q4_0) + SwiGLU -> sc.htq2_mid [total_pairs, F]
    const uint32_t rpw = std::max(1u, impl_->htq2_rows_per_wg);
    if (use_eora_fast_pipe) {
        PcHtq2EoraMoe pe{};
        pe.x_addr             = sc.htq2_x_q8.bda;
        pe.groups_addr        = sc.htq2_groups.bda;
        pe.out_addr           = sc.htq2_mid.bda;
        pe.eora_z_addr        = use_gu_eora16 ? sc.htq2_eora_z.bda : 0ul;
        pe.expert_stride      = static_cast<uint64_t>(lw.strixe2_expert_stride);
        pe.K                  = D;
        pe.N                  = F;
        pe.num_groups         = num_groups;
        pe.q8_sc_offset_bytes = x_sc_off;
        pe.swiglu_limit       = swiglu_limit;
        pe.eora_b_offset      = eora_b_off;
        rt->cmd_dispatch(cb, eora_swiglu_pipe, &pe, sizeof(pe), (F + 3u) / 4u, num_groups, 1u);
    } else {
        PcHtq2Swiglu ps{};
        ps.w_experts_addr     = 0ul;
        ps.x_rot_addr         = use_htq2_dp4a ? sc.htq2_x_q8.bda : sc.htq2_x_rot.bda;
        ps.groups_addr        = sc.htq2_groups.bda;
        ps.out_addr           = sc.htq2_mid.bda;
        ps.expert_stride      = static_cast<uint64_t>(lw.strixe2_expert_stride);
        ps.K                  = D;
        ps.N                  = F;
        ps.num_groups         = num_groups;
        ps.q8_sc_offset_bytes = use_htq2_dp4a ? x_sc_off : 0u;
        ps.swiglu_limit       = swiglu_limit;
        rt->cmd_dispatch(cb, use_htq2_dp4a ? impl_->htq2_moe_swiglu_dp4a : impl_->htq2_moe_swiglu,
                         &ps, sizeof(ps), (F + rpw - 1u) / rpw, num_groups, 1u);
    }
    rt->cmd_barrier_compute(cb);

    // 4. WHT-64 (+ fused Q8_64 when HTQ2-DP4A is active) on sc.htq2_mid [total_pairs, F],
    //    overlapped with Shared-A projection Z_mid = A_down @ mid ONLY when legacy FP16 down EoRA is active!
    const uint32_t m_sc_off = (total_pairs * F + 255u) & ~255u;
    if (use_htq2_dp4a) {
        const uint32_t m_blks = (total_pairs * F) / 64u;
        PcWht64Q8 pw{sc.htq2_mid.bda, sc.htq2_x_q8.bda, m_blks, m_sc_off};
        rt->cmd_dispatch(cb, impl_->wht64_q8_64, &pw, sizeof(pw), (m_blks + 3u) / 4u, 1u, 1u);
    } else {
        cmd_fwht(cb, sc.htq2_mid.bda, 64u, total_pairs * F);
    }
    if (use_down_eora16) {
        PcHtq2EoraMoe pa{};
        pa.a_or_w_addr = lw.eora_a_down_bda;
        pa.x_addr      = sc.htq2_mid.bda;
        pa.out_addr    = sc.htq2_eora_z.bda;
        pa.K           = F;
        pa.N           = total_pairs;
        rt->cmd_dispatch(cb, impl_->htq2_eora_proj_a, &pa, sizeof(pa), total_pairs, 1u, 1u);
    }
    if (need_zero_partial) {
        rt->cmd_barrier_transfer_to_compute(cb);
    }
    rt->cmd_barrier_compute(cb);

    // 5. Grouped STRIXE2 SoA HTQ2/HTQ3 Down Projection (+ optional legacy FP16 EoRA-16, 4-row/warp fast path for N==512)
    if (use_eora_fast_pipe) {
        PcHtq2EoraMoe pe{};
        pe.x_addr             = sc.htq2_x_q8.bda;
        pe.groups_addr        = sc.htq2_groups.bda;
        pe.out_addr           = sc.htq2_partial.bda;
        pe.eora_z_addr        = use_down_eora16 ? sc.htq2_eora_z.bda : 0ul;
        pe.expert_stride      = static_cast<uint64_t>(lw.strixe2_expert_stride);
        pe.K                  = D;
        pe.N                  = F;
        pe.num_groups         = num_groups;
        pe.q8_sc_offset_bytes = m_sc_off;
        pe.eora_b_offset      = eora_b_off;
        const uint32_t down_rows_per_wg = (F == 512u) ? 16u : 4u;
        rt->cmd_dispatch(cb, eora_down_pipe, &pe, sizeof(pe),
                         (D + down_rows_per_wg - 1u) / down_rows_per_wg, num_groups, 1u);
    } else {
        PcHtq2Down pd{};
        pd.w_experts_addr     = 0ul;
        pd.mid_rot_addr       = use_htq2_dp4a ? sc.htq2_x_q8.bda : sc.htq2_mid.bda;
        pd.groups_addr        = sc.htq2_groups.bda;
        pd.out_partial_addr   = sc.htq2_partial.bda;
        pd.expert_stride      = static_cast<uint64_t>(lw.strixe2_expert_stride);
        pd.K                  = D;
        pd.N                  = F;
        pd.num_groups         = num_groups;
        pd.q8_sc_offset_bytes = use_htq2_dp4a ? m_sc_off : 0u;
        rt->cmd_dispatch(cb, use_htq2_dp4a ? impl_->htq2_moe_down_dp4a : impl_->htq2_moe_down,
                         &pd, sizeof(pd), (D + rpw - 1u) / rpw, num_groups, 1u);
    }
    rt->cmd_barrier_compute(cb);

    // 6. Deterministic non-atomic combine over top_k partials -> sc.proj_out [batch, D]
    {
        PcHtq2Combine pc{};
        pc.partial_addr = sc.htq2_partial.bda;
        pc.out_addr     = sc.proj_out.bda;
        pc.K            = D;
        pc.B            = batch;
        pc.topk         = topk;
        pc.flags        = accumulate_into_proj_out ? 1u : 0u;
        rt->cmd_dispatch(cb, impl_->htq2_moe_combine, &pc, sizeof(pc), (D + 255u) / 256u, batch, 1u);
    }
}

void VkKernelDispatch::cmd_copy_f32(VkCommandBuffer cb, uint64_t src_bda, uint64_t dst_bda, uint32_t n_floats) {
    impl_->invalidate_q8();
    PcHcMix pc{};
    pc.a_addr = src_bda;
    pc.b_addr = dst_bda;
    pc.mode = 5u;
    pc.p0 = n_floats;
    impl_->rt->cmd_dispatch(cb, impl_->hc_mix, &pc, sizeof(pc), (n_floats + 255u) >> 8);
}

} // namespace strix
