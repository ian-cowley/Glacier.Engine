#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "strix/avx512_kernels.h"
#include "strix/expert_memory_manager.h"
#include "strix/gguf.h"
#include "strix/nemochonk_moe.h"
#include "strix/qwen4_model.h"
#include "strix/speculative_drafter.h"
#include "strix/tokenizer.h"
#include "strix/vk_runtime.h"

namespace strix {

// ============================================================================
// NemoChonk-Nano-95B-A7B-Preview (Mistral 5 Nano) Configuration & Weights
// Hybrid 3-stream Hyper-Connection trunk:
//   - 32 Householder-3 GDP Mamba-2 layers (H=24, D=128, V=64, R=3)
//   - 8 Sparse NoPE DSA MQA layers ([3,7,12,17,22,27,32,36], 16Q:1KV, D=256, Top-2048 Indexer)
//   - 4 Dense FFN layers ([0,1,38,39]), 8 Attention-only layers ([2,6,11,16,21,26,31,35]),
//     28 Latent STRIXM5 HTQ3/HTQ2 MoE layers (512 experts, top-10, D_lat=768, H_exp=4096)
//   - blk.40 Multi-Token Prediction (MTP) drafter (eh_proj + MQA + STRIXM5 MoE)
// ============================================================================

struct NemochonkConfig {
    int32_t d_model              = 3072;
    int32_t vocab_size           = 262144;
    int32_t n_layers             = 40;
    int32_t n_hc_streams         = 3;

    // MQA + Sparse Lightning Indexer
    int32_t n_heads              = 16;
    int32_t n_kv_heads           = 1;
    int32_t n_head_dim           = 256;
    int32_t mqa_q_dim            = 4096;
    int32_t mqa_kv_dim           = 256;
    int32_t idx_heads            = 4;
    int32_t idx_dim              = 128;
    int32_t idx_topk             = 2048;
    float   mqa_scale            = 0.0625f; // 1 / sqrt(256)

    // Householder-3 GDP (Mamba-2 DeltaNet)
    int32_t gdp_heads            = 24;
    int32_t gdp_d                = 128;
    int32_t gdp_inner            = 1536;
    int32_t gdp_v                = 64;
    int32_t gdp_r                = 3;
    int32_t gdp_conv_kernel      = 4;
    int32_t gdp_conv_ch          = 16896;   // 3072(Q) + 9216(K) + 4608(V)
    int32_t gdp_qkvgba_dim       = 18528;   // 16896 + 1536(gate) + 72(beta) + 24(alpha)

    // FFN / STRIXM5 MoE
    int32_t n_ff_dense           = 12288;
    int32_t n_experts            = 512;
    int32_t n_experts_used       = 10;
    int32_t n_ff_exp             = 4096;
    int32_t n_ff_shexp           = 4096;
    int32_t d_latent             = 768;
    float   routed_scale         = 3.1600000858306885f;
    float   relu_clamp           = 16.0f;
    float   rms_eps              = 1e-5f;
    float   ln_eps               = 1e-6f;
    float   idx_proj_scale       = 0.04419417382415922f; // 1 / sqrt(512)
    bool    has_decay_min        = false;
    float   ssm_decay_min        = 0.0f;

    // Runtime & Tokenizer
    int32_t max_seq_len          = 8192;
    int32_t max_batch            = 256;
    int32_t max_verify_k         = 16;
    int32_t bos_token_id         = 1;
    int32_t eos_token_id         = 2;
    int32_t pad_token_id         = 11;
    int32_t nextn_predict_layers = 1;
};

struct NemochonkSubProj {
    uint32_t  col_offset = 0;
    uint32_t  out_dim    = 0;
    TensorRef weight{};
};

struct NemochonkLayerWeights {
    int32_t layer_idx   = 0;
    bool    is_mqa      = false;
    bool    has_ffn     = true;
    bool    is_moe      = false;
    bool    moe_on_gpu  = false;
    bool    is_mtp      = false;
    int32_t mqa_slot    = -1; // 0..7 for trunk MQA, 8 for blk.40 MTP
    int32_t gdp_slot    = -1; // 0..31 for trunk GDP
    int32_t cpu_moe_idx = -1; // 0..28 for strix_m5_forward_moe_task fallback

    // 3-stream Hyper-Connections (trunk layers 0..39)
    VkBufferRef hc_attn_read{};  // [3] F32
    VkBufferRef hc_attn_write{}; // [3] F32
    VkBufferRef hc_attn_mix{};   // [9] F32
    VkBufferRef hc_ffn_read{};   // [3] F32
    VkBufferRef hc_ffn_write{};  // [3] F32
    VkBufferRef hc_ffn_mix{};    // [9] F32
    VkBufferRef hc_moe_read{};   // [3] F32 (optional on MoE layers)

    // Attention / GDP
    VkBufferRef attn_norm{};     // [3072] F32
    TensorRef   gdp_qkvgba{};    // [3072 -> 18528] Q8_0 (merged q|k|v|gate|beta|alpha)
    std::vector<NemochonkSubProj> gdp_sub_projs;
    VkBufferRef ssm_conv1d{};    // [16896, 4] F32
    VkBufferRef ssm_a{};         // [24] F32
    VkBufferRef ssm_dt{};        // [24] F32
    VkBufferRef ssm_norm{};      // [1536] F32

    TensorRef   mqa_qkv_idxk{};  // [3072 -> 4736] Q8_0 (merged q|k|v|idx_k)
    std::vector<NemochonkSubProj> mqa_sub_projs;
    VkBufferRef idx_k_norm_w{};  // [128] F32
    VkBufferRef idx_k_norm_b{};  // [128] F32
    VkBufferRef idx_q_norm_w{};  // [3072] F32
    VkBufferRef idx_q_norm_b{};  // [3072] F32
    TensorRef   idx_attn_q_b{};  // [3072 -> 512] Q8_0
    TensorRef   idx_proj{};      // [3072 -> 4] Q8_0 or F32
    VkBufferRef idx_proj_f32{};  // F32 weight buffer if idx_proj is stored as F32

    TensorRef   attn_output{};   // [1536 -> 3072] (GDP) or [4096 -> 3072] (MQA) Q8_0

    // Dense FFN / MoE
    VkBufferRef ffn_norm{};         // [3072] F32
    TensorRef   ffn_up{};           // [3072 -> 12288] Q8_0
    TensorRef   ffn_down{};         // [12288 -> 3072] Q8_0

    VkBufferRef ffn_pre_exp_norm{}; // [3072] F32
    TensorRef   ffn_latent_down{};  // [3072 -> 768] Q8_0
    VkBufferRef ffn_routed_norm{};  // [768] F32
    TensorRef   ffn_latent_up{};    // [768 -> 3072] Q8_0
    TensorRef   ffn_gate_inp{};     // [3072 -> 512] F32 (router takes routed[3072])
    VkBufferRef exp_probs_b{};      // [512] F32
    TensorRef   ffn_up_shexp{};     // [3072 -> 4096] Q8_0
    TensorRef   ffn_down_shexp{};   // [4096 -> 3072] Q8_0

    VkBufferRef strixm5_up_inv_s{}; // [768] F32 (empty if flags & 1 == 0)
    VkBufferRef strixm5_experts{};  // [512 * 2162688 or 1769472] STRIXM5 device buffer
    uint32_t    up_bits               = 3u;
    uint32_t    down_bits             = 2u;
    bool        has_up_inv_s          = false;
    uint64_t    strixm5_data_offset   = 4096ULL;
    uint32_t    strixm5_expert_stride = 0u;
    std::vector<float> exp_probs_b_host; // host copy if moe_on_gpu == false or dynamic CPU split

    // Optional EoRA-Eig (STRXEORA) low-rank MoE residual adapters (rank == 0 -> disabled, zero overhead)
    VkBufferRef eora_up_a{};
    VkBufferRef eora_up_b{};
    VkBufferRef eora_up_map{};
    uint32_t    eora_up_rank     = 0u;
    bool        eora_up_shared_a = true;
    VkBufferRef eora_dn_a{};
    VkBufferRef eora_dn_b{};
    VkBufferRef eora_dn_map{};
    uint32_t    eora_dn_rank     = 0u;
    bool        eora_dn_shared_a = true;

    // blk.40 MTP extra projections
    VkBufferRef nextn_enorm{};             // [3072] F32
    VkBufferRef nextn_hnorm{};             // [3072] F32
    TensorRef   nextn_eh_proj{};           // [6144 -> 3072] Q8_0
    VkBufferRef nextn_shared_head_norm{};  // [3072] F32
};

struct NemochonkScratch {
    // Persistent recurrent & attention state across tokens
    std::vector<VkBufferRef> gdp_conv_state;  // 32 * [3, 16896] F32
    std::vector<VkBufferRef> gdp_state;       // 32 * [24, 64, 128] F32
    std::vector<VkBufferRef> gdp_conv_snap;   // 32 * [max_verify_k, 3, 16896] F32
    std::vector<VkBufferRef> gdp_state_snap;  // 32 * [max_verify_k, 24, 64, 128] F32

    // 8 trunk MQA layers + 1 MTP (blk.40) KV/indexer cache
    std::vector<VkBufferRef> mqa_k_cache;     // 9 * [max_seq_len, 256] F16
    std::vector<VkBufferRef> mqa_v_cache;     // 9 * [max_seq_len, 256] F16
    std::vector<VkBufferRef> mqa_idx_k_cache; // 9 * [max_seq_len, 128] F16

    // Trunk & scratch activations (all sized for max_batch = 256)
    VkBufferRef emb_in{};         // [max_batch, 3072] F32 (host_cached)
    VkBufferRef streams{};        // [max_batch, 3, 3072] F32
    VkBufferRef cur_norm{};       // [max_batch, 3072] F32
    VkBufferRef shortcut_norm{};  // [max_batch, 3072] F32
    VkBufferRef qkvgba{};         // [max_batch, 18528] F32
    VkBufferRef conv_out{};       // [max_batch, 16896] F32
    VkBufferRef ba_buf{};         // [max_batch, 96] F32
    VkBufferRef attn_y{};         // [max_batch, 4096] F32 (GDP uses [B, 1536], MQA uses [B, 4096])
    VkBufferRef proj_out{};       // [max_batch, 3072] F32

    // Indexer scratch
    VkBufferRef idx_q_norm{};     // [max_batch, 3072] F32
    VkBufferRef idx_q{};          // [max_batch, 512] F32
    VkBufferRef idx_w{};          // [max_batch, 4] F32
    VkBufferRef idx_scores{};     // [max_batch, max_seq_len] F32
    VkBufferRef idx_sel_cells{};  // [max_batch, 2048] U32
    VkBufferRef idx_sel_count{};  // [max_batch] U32

    // Dense FFN & MoE scratch
    VkBufferRef ffn_mid{};        // [max_batch, 12288] F32
    VkBufferRef shexp_mid{};      // [max_batch, 4096] F32
    VkBufferRef shexp_out{};      // [max_batch, 3072] F32
    VkBufferRef moe_lat{};        // [max_batch, 768] F32
    VkBufferRef moe_x_rot{};      // [max_batch, 768] F32
    VkBufferRef moe_logits{};     // [max_batch, 512] F32
    VkBufferRef moe_topk_ids{};   // [max_batch, 10] U32 (host_cached for optional CPU MoE)
    VkBufferRef moe_topk_wts{};   // [max_batch, 10] F32 (host_cached for optional CPU MoE)
    VkBufferRef moe_groups{};     // [4096 * 20] U32 (max_cnt=8 groups)
    VkBufferRef moe_group_meta{}; // [4] U32
    VkBufferRef moe_indirect{};   // [8] U32 (Up + Down DispatchIndirect)
    VkBufferRef moe_act_rot{};    // [max_batch * 10, 4096] F32
    VkBufferRef moe_partials{};   // [max_batch * 10, 768] F32
    VkBufferRef moe_eora_z{};     // [max_batch * 10, 128] F32 (allocated only when --eora is enabled)
    VkBufferRef moe_lat_out{};    // [max_batch, 768] F32 (host_cached for optional CPU MoE)
    VkBufferRef moe_post_out{};   // [max_batch, 3072] F32

    // Quantized Q8_1 scratch (pair A for latent_down/up, pair B for concurrent shexp branch)
    VkBufferRef act_q8_q{};       // [max_batch, 12288] I8
    VkBufferRef act_q8_ds{};      // [max_batch, 384] F32
    VkBufferRef act_q8_b_q{};     // [max_batch, 12288] I8
    VkBufferRef act_q8_b_ds{};    // [max_batch, 384] F32

    // 16-head shared-KV split-KV decode partials + speculative tree metadata
    VkBufferRef mqa_split_out{};    // [max_verify_k, 16, 16, 260] F32
    VkBufferRef verify_tree_meta{}; // [48] U32 (host_cached: parents[0..15], anc_mask[16..31], pos[32..47])

    // Final hidden, MTP state, LM head & argmax
    VkBufferRef final_hidden{};   // [max_batch, 3072] F32 (host_cached)
    VkBufferRef mtp_h_in{};       // [32, 3072] F32 (0..15 active/verify, 16..31 backup for tree commit)
    VkBufferRef mtp_emb_cat{};    // [max_batch, 6144] F32
    VkBufferRef mtp_res{};        // [max_batch, 3072] F32
    VkBufferRef mtp_out{};        // [max_batch, 3072] F32
    VkBufferRef mtp_last_h{};     // [1, 3072] F32 (previous token's trunk hidden for chunked prefill catchup)

    VkBufferRef logits{};         // [max_verify_k, 262144] F32 (host_cached)
    VkBufferRef lm_extrema_vals{};// [max_verify_k, 4096] F32
    VkBufferRef lm_extrema_ids{}; // [max_verify_k, 4096] U32
    VkBufferRef argmax_out{};     // [max_verify_k] U32 (host_cached)
    VkBufferRef argmax_val{};     // [max_verify_k] F32 (host_cached)

    // Pre-recorded single-token decode control block
    VkBufferRef step_ctrl{};      // StepControlBlock (16 x uint32)
};

// Dynamic GPU Q8_0 shortlist of output.weight rows for ultra-fast blk.40 MTP drafting
class NemochonkVocabShortlist {
public:
    bool init(VkRuntime& rt,
              const TensorRef& full_output_w,
              uint32_t dim,
              uint32_t vocab_size,
              uint32_t static_count = 32768,
              uint32_t total_slots = 36864,
              std::string* err = nullptr);

    void ensure_token(int32_t token_id, const TensorRef& full_output_w);
    void ensure_tokens(const int32_t* token_ids, int32_t count, const TensorRef& full_output_w);
    void destroy(VkRuntime& rt);

    bool     valid() const { return loaded_; }
    uint32_t active_count() const { return active_count_; }
    const TensorRef& tensor() const { return w_ref_; }
    int32_t  map_slot_to_token(uint32_t slot) const {
        return (slot < active_count_) ? token_ids_[slot] : 0;
    }

private:
    bool        loaded_       = false;
    uint32_t    static_count_ = 0;
    uint32_t    total_slots_  = 0;
    uint32_t    active_count_ = 0;
    uint32_t    dim_          = 3072;
    uint32_t    vocab_size_   = 262144;
    uint32_t    row_bytes_    = 0; // (3072 / 32) * 34 = 3264 B
    VkBufferRef gpu_weights_{};
    TensorRef   w_ref_{};
    std::vector<int32_t> token_ids_;
    std::vector<int32_t> tok_to_slot_;
};

// Hardware timing + MoE activation profile row for Eigenswarm Lab calibration
struct NemochonkLabBatchProfile {
    int32_t batch = 1;
    double  trunk_total_ms = 0.0;
    double  moe_only_ms = 0.0;
    double  non_moe_ms = 0.0;
    double  lm_head_ms = 0.0;
    double  max_submit_ms_10l = 0.0;
    double  avg_unique_experts = 0.0;
    double  avg_max_group_dup = 0.0;
};

// Standalone GPU/CPU Inference Runner for Nemochonk / Mistral 5 Nano
class NemochonkRunner {
public:
    NemochonkRunner() = default;
    ~NemochonkRunner();

    bool init(const RuntimeOptions& opts,
              const std::string& core_gguf_path,
              const Qwen4Tokenizer& preloaded_tokenizer,
              VkRuntime& shared_rt,
              VkKernelDispatch& shared_vk,
              Qwen4Scratch& mirror_scratch,
              Qwen4Config& mirror_cfg,
              std::string* err = nullptr);

    void destroy();
    void reset();

    bool prefill(const int32_t* tokens, int32_t n_tokens, int32_t start_pos,
                 float* out_logits = nullptr, bool compute_logits = true);

    int32_t forward_single(int32_t token_id, int32_t pos,
                           float* out_logits = nullptr, bool compute_full_lmhead = true);

    bool forward_verify_tree(const int32_t* tokens,
                             const int32_t* parents,
                             const int32_t* node_pos,
                             int32_t n_nodes,
                             int32_t start_pos,
                             bool compute_full_lmhead = true);

    bool commit_verify_path(const int32_t* tokens,
                            const int32_t* accept_nodes,
                            int32_t n_accept,
                            int32_t start_pos);

    bool mtp_draft_step(int32_t token_id,
                        int32_t mtp_pos,
                        int32_t h_in_slot,
                        int32_t h_out_slot,
                        int32_t* out_top1,
                        int32_t* out_top2 = nullptr,
                        float* out_top1_prob = nullptr,
                        float* out_top2_prob = nullptr);

    bool eval_lm_head_from_final_hidden(float* out_logits = nullptr);

    const NemochonkConfig&  config() const { return cfg_; }
    const NemochonkScratch& scratch() const { return sc_; }
    int32_t current_pos() const { return cur_pos_; }
    void    set_current_pos(int32_t p) { cur_pos_ = p; }
    int32_t mtp_kv_pos() const { return mtp_kv_pos_; }
    void    set_mtp_kv_pos(int32_t p) { mtp_kv_pos_ = p; }
    const std::vector<int32_t>& active_kv_tokens() const { return active_kv_tokens_; }

    // Shortlist helpers & memory introspection
    bool     shortlist_valid() const { return shortlist_.valid(); }
    int32_t  shortlist_map_token(uint32_t slot) const { return shortlist_.map_slot_to_token(slot); }
    size_t   weight_bytes() const { return weight_arena_.total_slab_bytes(); }
    size_t   state_bytes() const { return state_arena_.total_slab_bytes(); }
    bool     has_eora() const { return has_eora_; }
    size_t   eora_bytes() const { return eora_bytes_; }
    uint32_t eora_up_layers() const { return eora_up_layers_; }
    uint32_t eora_dn_layers() const { return eora_dn_layers_; }

    // Offline EoRA-Eig calibration helper: captures real equilibrated WHT64 x_rot covariance & expert counts per MoE layer.
    bool dump_eora_covariances(const int32_t* tokens,
                               int32_t n_tokens,
                               const std::string& out_path,
                               std::string* err = nullptr);

    bool    prefix_cache_ready() const { return initialized_ && prefix_stage_.valid(); }
    void    save_prefix_checkpoint(bool is_boundary = true, bool has_end_state = false, int32_t steer_tag = -1);
    int32_t try_restore_prefix(const int32_t* prompt_tokens, int32_t n_prompt, int32_t steer_tag = -1);
    int32_t estimate_cached_prefix_len(const int32_t* prompt_tokens, int32_t n_prompt, int32_t steer_tag = -1) const;
    bool    align_to_live_frontier(const Qwen4Tokenizer& tok, std::vector<int32_t>& prompt_tokens, int32_t steer_tag = -1) const;
    void    clear_prefix_cache();

    // Workstream A & B: Tiered ExpertMemoryManager & ISpeculativeDrafter / DraftTree hooks
    ExpertMemoryManager& expert_memory_manager() { return expert_mgr_; }
    const ExpertMemoryManager& expert_memory_manager() const { return expert_mgr_; }
    ExpertMemoryManager& expert_memory_manager_lo() { return expert_mgr_lo_; }
    const ExpertMemoryManager& expert_memory_manager_lo() const { return expert_mgr_lo_; }
    using SlotPoolPlan = strix::nemochonk::NemochonkSlotPoolPlan;
    static SlotPoolPlan compute_slot_pool_plan(const std::vector<uint32_t>& layer_strides,
                                               uint32_t experts_per_layer);
    const SlotPoolPlan& slot_pool_plan() const { return slot_pool_plan_; }
    SpeculativeTargetView target_view(bool use_shortlist = false) const;
    ISpeculativeDrafter* active_drafter() const { return active_drafter_; }
    void set_active_drafter(ISpeculativeDrafter* drafter) { active_drafter_ = drafter; }
    PromptLookupDrafter& prompt_lookup_drafter() { return lookup_drafter_; }

    bool verify_draft_tree(const DraftTree& tree, int32_t start_pos,
                           std::vector<int32_t>* out_node_argmax = nullptr,
                           bool compute_full_lmhead = true);
    bool commit_draft_tree_path(const DraftTree& tree, const TreeVerifyPathResult& path, int32_t start_pos);
    void rollback_to_pos(int32_t new_pos);

    // Hardware stage profiler for 7-node Eigenswarm lab calibration (resets KV/GDP state afterward)
    bool profile_lab_stages(const int32_t* sample_tokens,
                            int32_t n_sample,
                            std::vector<NemochonkLabBatchProfile>& out_batch_profiles,
                            std::vector<double>& out_router_top10_norm,
                            double& out_single_cb_ms,
                            double& out_mtp_draft_k10_ms,
                            double& out_mqa_ctx256_ms,
                            double& out_mqa_ctx1536_ms,
                            double& out_mqa_ctx3072_ms);

private:
    bool load_weights_and_strixm5(const std::string& core_gguf_path, std::string* err);
    bool init_pipelines(const std::string& shader_dir, std::string* err);
    bool init_expert_memory(std::string* err);
    bool allocate_scratch(std::string* err);
    void record_layer_forward(VkCommandBuffer cb,
                              int32_t layer_idx,
                              int32_t batch,
                              int32_t base_pos,
                              bool commit_state,
                              bool use_verify_snap,
                              bool use_ctrl_block,
                              bool is_tree_verify = false);
    void record_mtp_forward(VkCommandBuffer cb,
                            int32_t batch,
                            int32_t mtp_pos,
                            bool kv_only,
                            bool use_ctrl_block,
                            uint64_t h_in_bda = 0,
                            int32_t draft_topk = 0);
    bool record_single_cb(std::string* err);
    void run_cpu_moe_fallback(int32_t layer_idx, int32_t batch);
    bool resolve_or_cpu_split_moe(int32_t layer_idx, int32_t batch);
    ExpertMemoryManager& expert_mgr_for_layer(uint32_t layer_idx);
    void sync_mirror_scratch(Qwen4Scratch& mirror_scratch);

    // Inline Nemochonk shader dispatch helpers
    void cmd_ops_hc_broadcast(VkCommandBuffer cb, uint64_t emb_bda, uint64_t streams_bda, uint32_t batch);
    void cmd_ops_hc_read_norm(VkCommandBuffer cb,
                              uint64_t streams_bda,
                              uint64_t hc_read_a_bda, uint64_t norm_a_bda, uint64_t out_a_bda,
                              uint64_t hc_read_b_bda, uint64_t norm_b_bda, uint64_t out_b_bda,
                              uint32_t batch);
    void cmd_ops_hc_write(VkCommandBuffer cb, uint64_t streams_bda, uint64_t mix_bda,
                          uint64_t write_bda, uint64_t update_bda, uint32_t batch);
    void cmd_ops_clamped_relu2(VkCommandBuffer cb, uint64_t data_bda, uint32_t total_elems);
    void cmd_ops_add(VkCommandBuffer cb, uint64_t dst_or_a, uint64_t b, uint64_t c_or_zero,
                     uint32_t total_elems, bool in_place, float scale = 1.0f);
    void cmd_ops_add3_inplace(VkCommandBuffer cb, uint64_t dst_a, uint64_t b, uint64_t c, uint32_t total_elems);
    void cmd_ops_rmsnorm(VkCommandBuffer cb, uint64_t x_bda, uint64_t w_bda, uint64_t out_bda,
                         uint32_t dim, uint32_t batch);
    void cmd_ops_mtp_eh_norm(VkCommandBuffer cb, uint64_t emb_bda, uint64_t h_bda,
                             uint64_t enorm_bda, uint64_t hnorm_bda, uint64_t out_bda, uint32_t batch);
    void cmd_ops_layernorm(VkCommandBuffer cb, uint64_t x_bda, uint64_t w_bda, uint64_t b_bda,
                           uint64_t out_bda, uint32_t dim, uint32_t batch);
    void cmd_ops_strided_copy(VkCommandBuffer cb, uint64_t src_bda, uint64_t dst_bda,
                              uint32_t cols, uint32_t batch, uint32_t col_off, uint32_t dst_stride);
    void dispatch_grouped_linear(VkCommandBuffer cb,
                                 const TensorRef& single_ref,
                                 const std::vector<NemochonkSubProj>& sub_projs,
                                 uint32_t total_stride,
                                 uint64_t in_bda,
                                 uint32_t batch);
    void cmd_barrier(VkCommandBuffer cb, bool host_visible = false);

    RuntimeOptions  opts_{};
    NemochonkConfig cfg_{};
    VkRuntime*      rt_ = nullptr; // owned by parent Qwen4Runner
    VkKernelDispatch* vk_ = nullptr;

    VkMegaArena     weight_arena_{};
    VkMegaArena     state_arena_{};

    struct PrefixSlot {
        bool valid = false;
        bool is_boundary = true;
        bool has_end_state = false;
        int32_t steer_tag = -1;
        int32_t len = 0;
        int32_t mtp_len = 0;
        uint64_t lru_tick = 0;
        std::vector<int32_t> tokens;
        std::vector<uint8_t> gdp_bytes;
        std::vector<uint8_t> mqa_bytes;
        std::vector<uint8_t> mtp_state_bytes;
        std::vector<float>   final_hidden;
        uint32_t             argmax_tok = 0;
    };
    static constexpr size_t kMaxPrefixSlots = 8;
    std::vector<PrefixSlot> prefix_slots_;
    uint64_t    prefix_lru_clock_ = 0;
    VkBufferRef prefix_stage_{};
    int32_t     active_steer_tag_ = -1;
    std::vector<NemochonkLayerWeights> layers_; // 41 entries: 0..39 trunk + 40 MTP
    VkBufferRef     hc_head_read_{};           // [3] F32
    TensorRef       tok_embd_{};
    TensorRef       output_w_{};
    VkBufferRef     output_norm_w_{};
    std::vector<uint8_t> tok_embd_host_;
    VkBufferRef     host_cpu_moe_in_{};        // optional staging when moe_on_gpu == false
    VkBufferRef     host_cpu_moe_log_{};
    VkBufferRef     host_cpu_moe_out_{};
    NemochonkScratch sc_{};

    bool                cpu_m5_opened_ = false;
    std::vector<float> cpu_moe_in_tmp_;
    std::vector<float> cpu_moe_out_tmp_;

    NemochonkVocabShortlist shortlist_{};

    // Custom Nemochonk Compute Pipelines
    VkComputePipeline pipe_ops_{};
    VkComputePipeline pipe_gdp_{};
    VkComputePipeline pipe_mqa_{};
    VkComputePipeline pipe_mqa_shared_{};
    VkComputePipeline pipe_moe_m0_{};
    VkComputePipeline pipe_moe_m1_{};
    VkComputePipeline pipe_moe_m2_b1_{};
    VkComputePipeline pipe_moe_m2_v2_{};
    VkComputePipeline pipe_moe_m2_grp8_{};
    VkComputePipeline pipe_moe_m2_b1_eora_{};
    VkComputePipeline pipe_moe_m2_v2_eora_{};
    VkComputePipeline pipe_moe_m2_grp8_eora_{};
    VkComputePipeline pipe_moe_m3_b1_{};
    VkComputePipeline pipe_moe_m3_v2_{};
    VkComputePipeline pipe_moe_m3_grp8_{};
    VkComputePipeline pipe_moe_m4_{};
    VkComputePipeline pipe_eora_proj_shared_{};
    VkComputePipeline pipe_eora_proj_sparse_{};
    VkComputePipeline pipe_eora_add_down_{};

    bool     has_eora_       = false;
    size_t   eora_bytes_     = 0;
    uint32_t eora_up_layers_ = 0;
    uint32_t eora_dn_layers_ = 0;

    int32_t mtp_draft_topk_ = 4; // Eigenswarm-selected blk.40 active experts (100% lossless via trunk verify)

    VkCommandBuffer work_cb_   = VK_NULL_HANDLE;
    VkCommandBuffer single_cb_ = VK_NULL_HANDLE;
    bool            single_cb_ready_ = false;
    bool            has_cpu_moe_     = false;
    bool            initialized_     = false;

    int32_t cur_pos_    = 0;
    int32_t mtp_kv_pos_ = 0;
    int32_t snap_verify_k_ = 8;
    std::vector<int32_t> active_kv_tokens_;
    std::vector<float>   logits_host_tmp_;
    GgufArchive          gguf_;
    std::string          core_gguf_path_;

    ExpertMemoryManager  expert_mgr_{};    // Bucket 0 (hi stride, e.g. 2.75 bpw = 2,162,688 B)
    ExpertMemoryManager  expert_mgr_lo_{}; // Bucket 1 (lo stride, e.g. 2.25 bpw = 1,769,472 B)
    SlotPoolPlan         slot_pool_plan_{};
    ISpeculativeDrafter* active_drafter_ = nullptr;
    PromptLookupDrafter  lookup_drafter_{};
};

} // namespace strix
