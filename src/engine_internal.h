#pragma once

#include "strix/avx512_kernels.h"
#include "strix/dflash2.h"
#include "strix/exact_bithead.h"
#include "strix/expert_memory_manager.h"
#include "strix/gguf.h"
#include "strix/grammar.h"
#include "strix/htq2_format.h"
#include "strix/logprobs.h"
#include "strix/ple_engram.h"
#include "strix/qwen4_model.h"
#include "strix/speculative_drafter.h"
#include "strix/strix_api.h"
#include "strix/suffix_decoder.h"
#include "strix/tokenizer.h"
#include "strix/vk_runtime.h"

#include <array>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include "strix/nemochonk_runner.h"
#include <unordered_map>
#include <vector>

namespace strix {

// ============================================================================
// Shortlist 16K Q4_K Shadow LM Head + Exact CSV-SVD Branch-and-Bound Manager
// Implemented in src/csv_svd_lmhead.cpp
// ============================================================================
class ShortlistLmHead {
public:
    bool load(VkRuntime& rt, const std::string& bin_path, std::string* err = nullptr);
    void destroy(VkRuntime& rt);

    bool valid() const { return loaded_; }
    uint32_t active_count() const { return active_count_; }
    uint32_t total_slots() const { return total_slots_; }
    uint32_t dim() const { return dim_; }
    uint64_t weights_bda() const { return gpu_weights_.bda; }
    const uint8_t* weights_host() const { return cpu_weights_.empty() ? static_cast<const uint8_t*>(gpu_weights_.host_ptr) : cpu_weights_.data(); }
    int32_t slot_to_token(int32_t slot) const {
        return (slot >= 0 && slot < static_cast<int32_t>(token_ids_.size())) ? token_ids_[slot] : -1;
    }

    // Reset dynamic tail slots (static_count .. total_slots-1) for a new prompt/request.
    void reset_dynamic();

    // Ensure token_id is present in the 16K shortlist by dequantizing its row from trunk output.weight
    // (Q6_K/Q8_0) and packing into Q4_K in the next dynamic slot (zero-copy UMA write!).
    void ensure_token(int32_t token_id, const TensorRef& full_output_w);
    void ensure_tokens(const int32_t* token_ids, int32_t count, const TensorRef& full_output_w);

private:
    bool        loaded_       = false;
    uint32_t    static_count_ = 0;
    uint32_t    total_slots_  = 0;
    uint32_t    active_count_ = 0;
    uint32_t    dim_          = 2048;
    uint32_t    row_bytes_    = 1152;
    VkBufferRef gpu_weights_{};
    std::vector<uint8_t> cpu_weights_; // Cached L3-friendly system RAM mirror (avoids WC VRAM reads on Zen 5!)
    std::vector<int32_t> token_ids_;
    std::unordered_map<int32_t, int32_t> tok_to_slot_;
    std::vector<float>   dequant_tmp_;
};

struct CsvSvdEvalResult {
    int32_t  top1_id           = 0;
    float    top1_logit        = -1e30f;
    bool     used_pruned_path  = false;
    int32_t  rows_evaluated    = 0;
};

class CsvSvdLmHead {
public:
    bool load(const std::string& bin_path, std::string* err = nullptr);
    bool valid() const { return loaded_; }

    // Mathematically-exact greedy (temp <= 0) or certified stochastic verification on hidden state h_in[dim].
    // Uses Zen 5 AVX-512 upper-bound screening + fast bailout to full GPU Q6_K lm_head when bounds are loose,
    // or GPU indexed Q6_K evaluation on only the certified candidate rows!
    CsvSvdEvalResult eval_exact_greedy(VkRuntime& rt,
                                       VkKernelDispatch& vk,
                                       VkCommandBuffer cb,
                                       const TensorRef& full_output_w,
                                       Qwen4Scratch& sc,
                                       const Qwen4Config& cfg,
                                       const float* h_in,
                                       uint64_t h_bda,
                                       const int32_t* pinned_ids,
                                       int32_t n_pinned,
                                       float* out_sparse_logits_or_null = nullptr);

private:
    bool     loaded_     = false;
    int32_t  vocab_size_ = 0;
    int32_t  dim_        = 0;
    int32_t  rank_       = 64;
    int32_t  n_clusters_ = 2048;

    // Flat arrays compatible with strix::avx512::CsvSvdSidecarView
    std::vector<float>    v_r_;           // [rank, dim]
    std::vector<int8_t>   w_tilde_q8_;    // [vocab, rank]
    std::vector<float>    w_tilde_sc_;    // [vocab] per-row scale
    std::vector<float>    delta_;         // [vocab] exact Q8 error norm
    std::vector<uint16_t> centroids_f16_; // [n_clusters, dim]
    std::vector<uint16_t> cluster_id_;    // [vocab]
    std::vector<uint16_t> rho_f16_;       // [vocab]
    std::vector<float>    rho_f32_;       // [vocab] exact F32 (includes delta safety)
    std::vector<float>    r_c_;           // [n_clusters]

    // Reusable zero-alloc scratch buffers
    std::vector<float>    scratch_ubs_;
    std::vector<int32_t>  cand_ids_;
    std::vector<float>    cand_ubs_;
    avx512::CsvSvdSidecarView view_{};
};

// Coordinator hook for shared-prefix coalescing and chunk-boundary short-request yield inside prefill().
struct PrefillCoordHook {
    const std::vector<int32_t>* full_prompt_tokens = nullptr;
    uint8_t                     steer_tag          = 0;
    std::function<int32_t(int32_t cur_pos)>                    next_share_target;
    std::function<void(int32_t cur_pos, bool saved_ckpt)>      on_chunk_progress;
    std::function<bool(int32_t cur_pos, int32_t rem_tokens)>   should_yield;
    std::function<void()>                                      yield_and_wait_resume;
};

// Align `prompt_tokens` across BPE seam mismatches against `candidate` using exact UTF-8 token decoding.
// Returns true if `prompt_tokens` was spliced to extend the token-level common prefix.
bool align_tokens_to_candidate(const Qwen4Tokenizer& tok,
                               std::vector<int32_t>& prompt_tokens,
                               const std::vector<int32_t>& candidate,
                               int32_t max_ctx_limit = 0);

struct Qwen4CpuMoeView {
    GgmlType       gate_type       = GgmlType::F32;
    GgmlType       up_type         = GgmlType::F32;
    GgmlType       down_type       = GgmlType::F32;
    const uint8_t* gate_exps       = nullptr;
    const uint8_t* up_exps         = nullptr;
    const uint8_t* down_exps       = nullptr;
    uint64_t       gate_exp_stride = 0;
    uint64_t       up_exp_stride   = 0;
    uint64_t       down_exp_stride = 0;
    GgmlType       sh_gate_type    = GgmlType::F32;
    GgmlType       sh_up_type      = GgmlType::F32;
    GgmlType       sh_down_type    = GgmlType::F32;
    const uint8_t* gate_shexp       = nullptr;
    const uint8_t* up_shexp         = nullptr;
    const uint8_t* down_shexp       = nullptr;
    size_t         slab_gate_off    = 0;
    size_t         slab_up_off      = 0;
    size_t         slab_down_off    = 0;
    size_t         slab_total_bytes = 0;
    // Host router gate matrix [d_model, n_experts] for zero-weight Fate cross-layer prefetch
    GgmlType       router_gate_type = GgmlType::F32;
    const uint8_t* router_gate_host = nullptr;
};

// ============================================================================
// Core Qwen4-35B-A3B Forward-Pass Runner (Prefill, Single-Token Pre-Recorded CB,
// and K=1..8 Chain/Tree Speculative Verify)
// Implemented in src/qwen4_runner.cpp
// ============================================================================
class Qwen4Runner {
public:
    Qwen4Runner() = default;
    ~Qwen4Runner();

    bool init(const RuntimeOptions& opts,
              const std::string& trunk_gguf_path,
              std::string* err = nullptr);
    void destroy();

    void reset();

    // Batched prompt prefill (chunks by cfg.max_batch). Writes final token logits if out_logits != nullptr.
    // Also leaves sc.mtp_h_in[0] populated with the final prompt token's trunk res_hc for immediate MTP!
    bool prefill(const int32_t* tokens, int32_t n_tokens, int32_t start_pos, float* out_logits = nullptr,
                 bool compute_logits = true, PrefillCoordHook* coord_hook = nullptr);

    // Single-token decode step at `pos` (uses pre-recorded BDA CB when enabled!).
    // Writes logits into sc.logits (and copies to out_logits if non-null), returns greedy argmax token.
    int32_t forward_single(int32_t token_id, int32_t pos, float* out_logits = nullptr, bool compute_full_lmhead = true);

    // Execute a single continuous latent-thought step from an arbitrary FP32 [d_model]
    // soft embedding (bypassing discrete token lookup and PLE). If compute_full_lmhead==false,
    // uses single_nolm_cb_ (skipping the 248K LM head). Writes sc.final_hidden to out_hidden if non-null.
    int32_t forward_single_latent(const float* soft_embed,
                                  int32_t pos,
                                  float* out_logits = nullptr,
                                  bool compute_full_lmhead = false,
                                  float* out_hidden = nullptr);

    // K-node chain/tree speculative verify (K in 1..16) starting at `start_pos`.
    // `parents[i]` is -1 for root (node 0 at start_pos), else index in [0..i-1].
    // `node_pos[i]` is exact sequence position of node i.
    // Non-mutating on DeltaNet S_0 (uses TreeWY!) and snapshots conv/PLE states for zero-cost rollback.
    bool forward_verify_tree(const int32_t* tokens,
                             const int32_t* parents,
                             const int32_t* node_pos,
                             int32_t n_nodes,
                             int32_t start_pos,
                             bool compute_full_lmhead = true);

    // Commit accepted path `accept_nodes[0..n_accept-1]` (indices into the last forward_verify_tree batch)
    // into DeltaNet S_0 (TreeWY commit), DeltaNet conv1d, QSA KV/indexer, and PLE Engram rolling history.
    bool commit_verify_path(const int32_t* tokens,
                            const int32_t* accept_nodes,
                            int32_t n_accept,
                            int32_t start_pos);

    // Run one native MTP (blk.40) step at `mtp_pos` using `token_id` and `h_in_slot` (in sc.mtp_h_in),
    // saving next `res_hc` into `h_out_slot` (in sc.mtp_h_in) and writing final hidden state into `sc.final_hidden[0]`.
    // Returns top-1 and (optionally) top-2 token IDs + probabilities using shortlisted or full lm_head.
    bool mtp_draft_step(int32_t token_id,
                        int32_t mtp_pos,
                        int32_t h_in_slot,
                        int32_t h_out_slot,
                        int32_t* out_top1,
                        int32_t* out_top2 = nullptr,
                        float* out_top1_prob = nullptr,
                        float* out_top2_prob = nullptr);

    // Accessors
    bool is_nemochonk() const { return nemochonk_ != nullptr; }
    NemochonkRunner* nemochonk() { return nemochonk_.get(); }
    const NemochonkRunner* nemochonk() const { return nemochonk_.get(); }
    VkRuntime&        vk_rt() { return rt_; }
    bool              is_device_lost() const { return rt_.is_device_lost(); }
    VkKernelDispatch& vk_dispatch() { return vk_; }
    const Qwen4Weights& weights() const { return weights_; }
    const Qwen4Config&  config() const { return weights_.cfg; }
    Qwen4Scratch&       scratch() { return scratch_; }
    const RuntimeOptions& options() const { return opts_; }
    PleEngramEngine&    ple() { return ple_; }
    const Qwen4Tokenizer& tokenizer() const { return tokenizer_; }
    ShortlistLmHead&    shortlist() { return shortlist_; }
    CsvSvdLmHead&       csv_svd() { return csv_svd_; }
    DFlash2Drafter&     dflash2() { return dflash2_; }
    VkCommandBuffer     work_cb() const { return work_cb_; }

    // Workstream A & B: Tiered ExpertMemoryManager & ISpeculativeDrafter / DraftTree hooks
    ExpertMemoryManager& expert_memory_manager() {
        return nemochonk_ ? nemochonk_->expert_memory_manager() : expert_mgr_;
    }
    const ExpertMemoryManager& expert_memory_manager() const {
        return nemochonk_ ? nemochonk_->expert_memory_manager() : expert_mgr_;
    }
    bool is_gpu_direct_dual_prec() const { return gpu_direct_dual_prec_; }
    SpeculativeTargetView target_view(bool use_shortlist = false) const;
    ISpeculativeDrafter* active_drafter() const {
        return nemochonk_ ? nemochonk_->active_drafter() : active_drafter_;
    }
    void set_active_drafter(ISpeculativeDrafter* drafter) {
        if (nemochonk_) nemochonk_->set_active_drafter(drafter);
        else active_drafter_ = drafter;
    }
    MtpDrafterAdapter&   mtp_drafter() { return mtp_drafter_; }
    PromptLookupDrafter& prompt_lookup_drafter() {
        return nemochonk_ ? nemochonk_->prompt_lookup_drafter() : lookup_drafter_;
    }
    bool verify_draft_tree(const DraftTree& tree, int32_t start_pos,
                           std::vector<int32_t>* out_node_argmax = nullptr,
                           bool compute_full_lmhead = true);
    bool commit_draft_tree_path(const DraftTree& tree, const TreeVerifyPathResult& path, int32_t start_pos);
    void rollback_to_pos(int32_t new_pos);

    int32_t current_pos() const;
    void    set_current_pos(int32_t p);
    int32_t mtp_kv_pos() const;
    void    set_mtp_kv_pos(int32_t p);

    // Optional external GGUF override for blk.40.* MTP weights (e.g. external fine-tuned MTP rollout patch).
    // Call before init(). Replaces matching blk.40.* (or blk.0.*) tensors without touching trunk weights.
    void               set_mtp_override_path(const std::string& path) { mtp_override_path_ = path; }
    const std::string& mtp_override_path() const { return mtp_override_path_; }

    void    set_prefix_steer_tag(uint8_t tag) { prefix_steer_tag_ = tag; }
    uint8_t prefix_steer_tag() const { return prefix_steer_tag_; }

    // Multi-turn GPU-resident + Host-RAM Spillover Prefix State Cache (~1 ms GPU restore / ~2-5 ms RAM restore).
    // Saves 30x GDN states + 30x GDN conv1d + blk.1 PLE conv_hist + PLE prev window + active QSA/MTP KV & Indexer.
    void    save_prefix_checkpoint(bool is_boundary = true, bool has_end_state = false, int32_t steer_tag = -1);
    // Finds longest valid checkpoint (L <= n_prompt if has_end_state else L < n_prompt) matching prompt_tokens
    // and active steering tag, promoting from Host-RAM spillover to VRAM if needed, and returns restored length.
    int32_t try_restore_prefix(const int32_t* prompt_tokens, int32_t n_prompt, int32_t steer_tag = -1);
    void    clear_prefix_cache();
    size_t  prefix_cache_allocated_bytes() const;
    bool    prefix_cache_ready() const {
        return nemochonk_ ? nemochonk_->prefix_cache_ready()
                          : (initialized_ && prefix_state_pool_.valid() && prefix_max_slots_ > 0);
    }
    int32_t estimate_cached_prefix_len(const int32_t* prompt_tokens, int32_t n_prompt, int32_t steer_tag = -1) const;
    bool    align_to_live_frontier(std::vector<int32_t>& prompt_tokens, int32_t steer_tag = -1) const;
    size_t  disk_cache_budget_bytes() const { return disk_budget_bytes_; }
    size_t  disk_cache_used_bytes() const { return disk_used_bytes_; }
    size_t  disk_cache_count() const { return disk_index_.size(); }

    // Evaluate full LM head + argmax directly from sc.final_hidden[0] (for exact L == n_prompt cache hit sampling).
    bool    eval_lm_head_from_final_hidden(float* out_logits = nullptr);

    bool    hadamard_attn() const { return hadamard_attn_; }
    bool    hadamard_moe_in() const { return hadamard_moe_in_; }

    // Record a single trunk layer (shared by prefill, single-token pre-recorded CB, and verify).
    void record_layer(VkCommandBuffer cb,
                      const Qwen4LayerWeights& lw,
                      uint32_t start_pos,
                      uint32_t batch,
                      bool use_ctrl_block,
                      bool is_mtp,
                      bool is_tree_verify,
                      bool ffn_last_token_only = false,
                      bool skip_ffn = false,
                      uint32_t ffn_tail_tokens = 0);

    void record_prerecorded_single_cb();

    // Hidden-state probe & runtime rank-1 directional steering (0 overhead when disabled)
    void set_probe_active(bool active) { probe_active_ = active; }
    bool dump_probe_hidden(const std::string& out_path) const;
    int  load_steering_file(const std::string& path);
    void clear_steering();
    bool steering_enabled() const { return steer_enabled_; }
    void set_steering_paused(bool paused);
    void set_steering_clamp(float clamp_frac);
    void set_suppress_exact_bithead(bool suppress) noexcept { suppress_exact_bithead_ = suppress; }

private:
    std::unique_ptr<NemochonkRunner> nemochonk_;
    RuntimeOptions   opts_{};
    VkRuntime        rt_{};
    Qwen4Weights     weights_{};
    Qwen4Scratch     scratch_{};
    VkKernelDispatch vk_{};
    PleEngramEngine  ple_{};
    Qwen4Tokenizer   tokenizer_{};
    ShortlistLmHead  shortlist_{};
    CsvSvdLmHead     csv_svd_{};
    ExactBitHeadIndex   exact_bithead_idx_{};
    ExactBitHeadDp4aVk  exact_bithead_dp4a_{};
    ExactBitHeadVk      exact_bithead_fp32_{};
    bool                exact_bithead_ready_    = false;
    bool                exact_bithead_use_dp4a_ = false;
    bool                suppress_exact_bithead_ = false;
    DFlash2Drafter      dflash2_{};
    MtpDrafterAdapter   mtp_drafter_{this};
    PromptLookupDrafter lookup_drafter_{};
    ISpeculativeDrafter* active_drafter_ = nullptr;
    ExpertMemoryManager expert_mgr_{};

    static constexpr int32_t kMaxPreRecVerifyK = 16; // K=2..16 (15 pre-recorded verify CBs)
    VkCommandBuffer  work_cb_         = VK_NULL_HANDLE;
    VkCommandBuffer  single_cb_       = VK_NULL_HANDLE;
    VkCommandBuffer  single_nolm_cb_  = VK_NULL_HANDLE;
    VkCommandBuffer  verify_cb_[kMaxPreRecVerifyK - 1]{}; // K=2..16
    bool             single_cb_valid_ = false;
    bool             initialized_     = false;

    int32_t          cur_pos_         = 0;
    int32_t          mtp_kv_pos_      = 0;
    bool             hadamard_attn_   = false;
    bool             hadamard_moe_in_ = false;
    std::string      mtp_override_path_;

    // Hidden-state probe & runtime rank-1 steering buffers
    static constexpr int32_t kMaxSteerLayers = 64;
    static constexpr size_t  kSteerSlotFloats = 2052; // 2048 vec + alpha + beta + enabled + pad
    static constexpr size_t  kSteerSlotBytes  = kSteerSlotFloats * sizeof(float);
    VkBufferRef      probe_hidden_buf_{};
    VkBufferRef      steer_buf_{};
    bool             probe_active_    = false;
    bool             steer_enabled_   = false;
    bool             steer_slot_active_[kMaxSteerLayers * 2]{};

    struct MtpCbSlot {
        VkCommandBuffer cb       = VK_NULL_HANDLE;
        bool            valid    = false;
        int32_t         h_in     = -1;
        int32_t         h_out    = -1;
        int32_t         lm_mode  = -1;
        uint32_t        sl_count = 0;
    };
    MtpCbSlot        mtp_cb_cache_[4]{};

    // Tiered Multi-Turn Prefix State Cache: up to 8 hot VRAM slots + up to 32 logical checkpoints w/ Host-RAM spillover!
    static constexpr int32_t kMaxVramPrefixSlots   = 8;
    static constexpr int32_t kMaxPrefixCheckpoints = 32;
    struct VramPrefixSlot {
        int32_t     ckpt_idx       = -1;
        uint64_t    gpu_base_bda   = 0;
        VkBufferRef qsa_buf{};
        VkBufferRef dflash2_kv_buf{};
    };
    struct HostSpillData {
        bool                 valid      = false;
        size_t               qsa_kv_len = 0;
        std::vector<uint8_t> gdn_ple_blob;
        std::vector<uint8_t> qsa_blob;
        std::vector<uint8_t> dflash2_blob;
        size_t total_bytes() const {
            return gdn_ple_blob.size() + qsa_blob.size() + dflash2_blob.size();
        }
    };
    struct PrefixCheckpoint {
        bool                   valid           = false;
        bool                   is_boundary     = false;
        bool                   has_end_state   = false;
        bool                   disk_backed     = false;
        uint8_t                steer_tag       = 0;
        int32_t                vram_slot       = -1;
        uint64_t               lru_tick        = 0;
        uint32_t               hit_count       = 0;
        std::vector<int32_t>   tokens;
        std::array<int32_t, 2> ple_prev_window = {-1, -1};
        int32_t                mtp_kv_pos      = 0;
        int32_t                argmax_tok      = 0;
        std::vector<float>     final_hidden_0;
        std::vector<float>     mtp_h_in_0;
        std::string            disk_filename;
        HostSpillData          host_spill{};
    };
    struct DiskCkptIndex {
        bool                   valid           = false;
        bool                   is_boundary     = false;
        bool                   has_end_state   = false;
        uint8_t                steer_tag       = 0;
        int32_t                vram_slot       = -1; // always -1 (enables shared select_host_victim_ckpt)
        uint32_t               flags           = 0;
        uint64_t               lru_tick        = 0;
        uint32_t               hit_count       = 0;
        int32_t                mtp_kv_pos      = 0;
        int32_t                argmax_tok      = 0;
        std::array<int32_t, 2> ple_prev_window = {-1, -1};
        uint64_t               file_bytes      = 0;
        uint64_t               created_ns      = 0;
        std::string            filename;
        std::vector<int32_t>   tokens;
    };
    bool spill_vram_slot_to_host(int32_t vram_slot);
    void free_host_spill(PrefixCheckpoint& ckpt);
    bool disk_cache_enabled() const { return !cache_disk_dir_.empty() && disk_budget_bytes_ > 0; }
    void compute_compat_hash();
    void init_disk_cache();
    void reload_disk_index();
    bool spill_ckpt_to_disk(PrefixCheckpoint& ckpt);
    bool evict_disk_for_bytes(size_t need_bytes,
                              const std::vector<int32_t>& incoming_tokens,
                              bool incoming_is_boundary,
                              uint8_t incoming_steer_tag);
    void remove_disk_entry_at(size_t idx, bool unlink_file);

    uint8_t              prefix_steer_tag_      = 0;
    uint8_t              active_kv_steer_tag_   = 0;
    std::string          cache_disk_dir_;
    std::array<uint8_t, 32> compat_hash_{};
    size_t               disk_budget_bytes_     = 0;
    size_t               disk_used_bytes_       = 0;
    uint64_t             disk_write_seq_        = 0;
    std::vector<DiskCkptIndex> disk_index_;
    mutable std::mutex   prefix_meta_mu_;

    VkBufferRef          prefix_state_pool_{};
    VkBufferRef          spill_staging_buf_{};
    VkBufferRef          end_state_read_buf_{};
    size_t               prefix_slot_bytes_     = 0;
    size_t               prefix_qsa_bytes_      = 0;
    size_t               host_ram_budget_bytes_ = 0;
    size_t               host_ram_used_bytes_   = 0;
    int32_t              prefix_max_slots_      = 4;
    bool                 prefix_host_pinned_    = false;
    int32_t              high_water_pos_        = 0;
    uint32_t             ple_conv_floats_       = 0;
    uint32_t             gdn_conv_floats_       = 0;
    uint32_t             gdn_rec_floats_        = 0;
    uint64_t             prefix_lru_tick_       = 0;
    std::vector<size_t>  qsa_k_off_;
    std::vector<size_t>  qsa_v_off_;
    std::vector<size_t>  qsa_raw_off_;
    std::vector<size_t>  qsa_pool_off_;
    std::array<VramPrefixSlot, kMaxVramPrefixSlots>     vram_slots_{};
    std::array<PrefixCheckpoint, kMaxPrefixCheckpoints> prefix_ckpts_{};
    std::vector<int32_t> active_kv_tokens_; // exact tokens[0..cur_pos_-1] currently in live QSA KV cache

    // Host snapshots for zero-bug speculative rollback of tiny states (PLE prev/conv + GDN conv)
    std::array<int32_t, 2> ple_prev_snap_ = {-1, -1};
    std::vector<float>     ple_conv_backup_;              // [9 * 8192] = 288 KB
    std::vector<float>     gdn_conv_backup_;              // [30 * 3 * 8192] = 2.9 MB
    bool init_expert_memory(std::string* err);
    void release_pending_slab_pins();

    bool                   dynamic_slab_mode_    = false;
    bool                   has_strixe2_cold_     = false;
    uint32_t               strixe2_cold_layers_  = 0u;
    FlatQuantFactorSet     flatquant_factors_{};
    VkBufferRef            flatquant_factors_buf_{};
    EoraSharedAFactors     eora_shared_a_{};
    VkBufferRef            eora_shared_a_buf_{};
    VkBufferRef            expert_bda_table_buf_{};
    VkBufferRef            expert_hit_counts_buf_{};
    bool                   gpu_direct_dual_prec_ = false;
    VkQueryPool            vk_prof_pool_         = VK_NULL_HANDLE;
    uint32_t               vk_prof_samples_b1_   = 0u;
    uint32_t               vk_prof_samples_ver_  = 0u;
    uint32_t               vk_prof_samples_pre_  = 0u;
    void dump_vk_profile(const char* tag, uint32_t batch, double wall_ms, int32_t n_layers_ran);
    std::string            dump_moe_states_path_;
    std::vector<std::vector<uint16_t>> dump_moe_states_;
    std::vector<uint8_t>   htq2_cpu_slice_scratch_;
    std::vector<float>     htq2_cpu_x_rot_;
    std::vector<float>     htq2_cpu_mid_;
    uint32_t               pending_slab_layer_   = UINT32_MAX;
    std::vector<uint32_t>  pending_slab_pins_;
    std::vector<float>     slab_miss_wts_;
    std::vector<uint8_t>   qsa_k_tmp_;                    // scratch for compacting accepted tree KV cells
    std::vector<uint8_t>   qsa_v_tmp_;
    std::vector<uint16_t>  qsa_idx_tmp_;
    std::vector<float>     cpu_shortlist_logits_;
    std::vector<float>     cpu_moe_in_tmp_;
    std::vector<float>     cpu_moe_out_tmp_;
    std::vector<Qwen4CpuMoeView> cpu_moe_views_;
    // Fate cross-layer prefetch prediction tracking (layer L -> L+1, overlapped with GPU compute)
    VkFence                slab_fence_         = VK_NULL_HANDLE;
    std::string            model_path_;
    std::string            auto_profile_save_path_;
    uint32_t               fate_pred_layer_    = UINT32_MAX;
    std::vector<uint32_t>  fate_pred_exps_;
    uint32_t               fate_pending_layer_ = UINT32_MAX;
    uint32_t               fate_pending_toks_  = 0u;
    std::vector<float>     fate_pending_h_;
};

// ============================================================================
// O(1) Prompt-Lookup N-Gram Suffix Matcher (< 10 us on Zen 5 CPU, 0 GPU cost!)
// Maintains a flat LZ77-style hash-chain index over the full context + generated
// token stream (4-gram primary + 3-gram fallback, extended suffix tie-breaking).
// Implemented in src/mtp_speculator.cpp
// ============================================================================
class PromptLookupIndex {
public:
    static constexpr uint32_t kHashBits = 16;
    static constexpr uint32_t kHashSize = 1u << kHashBits; // 65536 slots (256 KiB per table -> L2-resident!)
    static constexpr uint32_t kHashMask = kHashSize - 1u;
    static constexpr int32_t  kMaxChain = 24;

    PromptLookupIndex();

    void reset(const int32_t* tokens, int32_t count);
    void push_token(int32_t tok);

    // Query the tail of `tokens_` for an exact 4-gram (or optional 3-gram fallback) match.
    // Writes up to `max_draft` following tokens into `out_draft` (stopping before stop/chat boundary tokens).
    // Returns number of proposed draft tokens (>= min_draft on hit, 0 on miss).
    int32_t lookup(const Qwen4Tokenizer& tok,
                   int32_t min_draft,
                   int32_t max_draft,
                   bool allow_3gram,
                   int32_t* out_draft,
                   int32_t* out_match_ngram = nullptr) const;

    size_t size() const { return tokens_.size(); }

private:
    static inline uint32_t hash3(int32_t a, int32_t b, int32_t c) {
        uint64_t h = static_cast<uint64_t>(static_cast<uint32_t>(a)) * 0x9E3779B97F4A7C15ULL;
        h ^= static_cast<uint64_t>(static_cast<uint32_t>(b)) * 0xBF58476D1CE4E5B9ULL;
        h ^= static_cast<uint64_t>(static_cast<uint32_t>(c)) * 0x94D049BB133111EBULL;
        h ^= h >> 30;
        return static_cast<uint32_t>(h ^ (h >> 16));
    }
    static inline uint32_t hash4(int32_t a, int32_t b, int32_t c, int32_t d) {
        uint64_t h = hash3(a, b, c);
        h = (h * 0x9E3779B97F4A7C15ULL) ^ (static_cast<uint64_t>(static_cast<uint32_t>(d)) * 0xD6E8FEB86659FD93ULL);
        h ^= h >> 27;
        return static_cast<uint32_t>(h ^ (h >> 16));
    }

    std::vector<int32_t> tokens_;
    std::vector<int32_t> head4_;
    std::vector<int32_t> prev4_;
    std::vector<int32_t> head3_;
    std::vector<int32_t> prev3_;
};

// ============================================================================
// Hybrid Speculator: Prompt-Lookup Suffix Matcher + Native Embedded MTP (blk.40)
// Supports K=2..8 pre-recorded chain verify & 5-Node Width-2 Depth-3 Tree.
// Implemented in src/mtp_speculator.cpp
// ============================================================================
struct MtpStats {
    int64_t rounds          = 0;
    int64_t drafted_tokens  = 0;
    int64_t accepted_tokens = 0; // draft tokens accepted (excl. bonus token)
    int64_t emitted_tokens  = 0; // total tokens emitted (accepted + 1 bonus per round)
    double  draft_ms        = 0.0;
    double  verify_ms       = 0.0;
    double  commit_ms       = 0.0;

    // Breakdown between O(1) Prompt-Lookup rounds and neural (DFlash2 + blk.40 MTP) rounds
    int64_t lookup_rounds   = 0;
    int64_t lookup_drafted  = 0;
    int64_t lookup_accepted = 0;
    int64_t mtp_rounds      = 0;
    int64_t mtp_drafted     = 0;
    int64_t mtp_accepted    = 0;
    int64_t dflash_rounds   = 0;
    int64_t dflash_drafted  = 0;
    int64_t dflash_accepted = 0;
    int64_t dflash_emitted  = 0;
    int64_t blk40_rounds    = 0;
    int64_t blk40_drafted   = 0;
    int64_t blk40_accepted  = 0;
    int64_t blk40_emitted   = 0;

    double accept_rate() const {
        return drafted_tokens > 0 ? static_cast<double>(accepted_tokens) / static_cast<double>(drafted_tokens) : 0.0;
    }
    double lookup_accept_rate() const {
        return lookup_drafted > 0 ? static_cast<double>(lookup_accepted) / static_cast<double>(lookup_drafted) : 0.0;
    }
    double mtp_accept_rate() const {
        return mtp_drafted > 0 ? static_cast<double>(mtp_accepted) / static_cast<double>(mtp_drafted) : 0.0;
    }
    double mean_accept_len() const {
        return rounds > 0 ? static_cast<double>(emitted_tokens) / static_cast<double>(rounds) : 0.0;
    }
};

struct HybridDrafterRouter {
    enum class State : int32_t {
        Probation    = 0, // pos < long_ctx, probing DFlash2 up to target_passes_ (8 initial, 4 re-probe)
        LockedDFlash = 1, // passed probation (>= 2.50 emitted_tokens/pass); continuous EMA monitored
        SwitchedMtp  = 2  // failed probation / EMA dropped below breakeven / pos >= long_ctx
    };

    static constexpr int32_t kProbationPasses   = 8;
    static constexpr int32_t kReprobePasses     = 4;
    static constexpr double  kLockThreshold     = 2.25;
    static constexpr double  kLockMinAcceptRate = 0.42;
    static constexpr double  kContinuousMinEmit = 2.00;
    static constexpr double  kContinuousMinAcc  = 0.25;
    static constexpr int32_t kLowStreakTrigger  = 6;
    static constexpr int32_t kReprobeCooldown   = 24;

    bool    enabled            = false;
    int32_t long_ctx           = 8192;
    State   state              = State::Probation;
    int32_t passes             = 0;
    int32_t target_passes      = kProbationPasses;
    int64_t emitted            = 0;
    int64_t probation_accepted = 0;
    int64_t probation_drafted  = 0;
    double  ema_emitted        = 3.0;
    double  ema_accept         = 0.55;
    int32_t low_streak         = 0;
    int32_t reprobe_cooldown   = 0;
    bool    switched_by_ctx    = false;

    void configure(bool on, int32_t max_pos = 8192) {
        enabled  = on;
        long_ctx = std::max<int32_t>(0, max_pos);
        reset_turn();
    }

    void reset_turn() {
        state              = State::Probation;
        passes             = 0;
        target_passes      = kProbationPasses;
        emitted            = 0;
        probation_accepted = 0;
        probation_drafted  = 0;
        ema_emitted        = 3.0;
        ema_accept         = 0.55;
        low_streak         = 0;
        reprobe_cooldown   = 0;
        switched_by_ctx    = false;
    }

    bool should_use_dflash2(int32_t pos, bool has_dflash2, bool can_mtp) {
        if (!has_dflash2) return false;
        if (!enabled) return true;
        if (pos >= long_ctx) {
            if (can_mtp) {
                state = State::SwitchedMtp;
                switched_by_ctx = true;
                return false;
            }
            return true;
        }
        if (state == State::SwitchedMtp && can_mtp) {
            return false;
        }
        return true;
    }

    void record_dflash2_pass(int32_t n_emitted, bool can_mtp, int32_t n_accepted = -1, int32_t n_drafted = -1) {
        ema_emitted = 0.75 * ema_emitted + 0.25 * static_cast<double>(n_emitted);
        if (n_drafted > 0 && n_accepted >= 0) {
            const double acc = static_cast<double>(n_accepted) / static_cast<double>(n_drafted);
            ema_accept = 0.75 * ema_accept + 0.25 * acc;
        }
        if (!enabled) return;

        if (state == State::Probation) {
            ++passes;
            emitted += n_emitted;
            if (n_drafted > 0 && n_accepted >= 0) {
                probation_accepted += n_accepted;
                probation_drafted  += n_drafted;
            }
            if (passes >= target_passes) {
                const double mean_emitted = static_cast<double>(emitted) / static_cast<double>(passes);
                const double mean_acc = (probation_drafted > 0)
                    ? (static_cast<double>(probation_accepted) / static_cast<double>(probation_drafted))
                    : 0.0;
                const bool pass_probation = (mean_emitted >= kLockThreshold)
                                         || (probation_drafted > 0 && mean_acc >= kLockMinAcceptRate);
                if (!pass_probation && can_mtp) {
                    state            = State::SwitchedMtp;
                    switched_by_ctx  = false;
                    reprobe_cooldown = kReprobeCooldown;
                    low_streak       = 0;
                } else {
                    state      = State::LockedDFlash;
                    low_streak = 0;
                }
            }
            return;
        }

        if (state == State::LockedDFlash) {
            const bool below_breakeven = (ema_emitted < kContinuousMinEmit)
                                      || (n_drafted > 0 && ema_accept < kContinuousMinAcc);
            if (below_breakeven) {
                ++low_streak;
                if (low_streak >= kLowStreakTrigger && can_mtp) {
                    state            = State::SwitchedMtp;
                    switched_by_ctx  = false;
                    reprobe_cooldown = kReprobeCooldown;
                    low_streak       = 0;
                }
            } else {
                low_streak = 0;
            }
        }
    }

    void record_mtp_pass(int32_t pos, int32_t /*n_emitted*/) {
        if (!enabled || state != State::SwitchedMtp || switched_by_ctx || pos >= long_ctx) return;
        if (reprobe_cooldown > 0) --reprobe_cooldown;
        if (reprobe_cooldown <= 0) {
            state              = State::Probation;
            passes             = 0;
            target_passes      = kReprobePasses;
            emitted            = 0;
            probation_accepted = 0;
            probation_drafted  = 0;
            ema_emitted        = 2.5;
            ema_accept         = 0.45;
            low_streak         = 0;
        }
    }

    const char* state_name() const {
        switch (state) {
            case State::Probation:    return "probation";
            case State::LockedDFlash: return "locked_dflash2";
            case State::SwitchedMtp:  return "switched_mtp";
        }
        return "unknown";
    }
};

class MtpSpeculator {
public:
    explicit MtpSpeculator(Qwen4Runner* runner) : runner_(runner) {}

    void reset_stats() {
        stats_              = {};
        ema_accept_         = 0.55f;
        cur_depth_          = 0;
        cur_dflash_depth_   = 0;
        lookup_miss_streak_ = 0;
        lookup_hit_streak_  = 0;
        ar_cooldown_rem_    = 0;
        ar_low_streak_      = 0;
        hybrid_router_.reset_turn();
    }
    const MtpStats& stats() const { return stats_; }

    void set_adaptive_depth(bool enabled, int32_t max_depth = 4) {
        adaptive_depth_ = enabled;
        max_depth_      = std::max<int32_t>(1, std::min<int32_t>(4, max_depth));
    }
    bool    adaptive_depth() const { return adaptive_depth_; }
    int32_t current_depth() const { return cur_depth_; }

    void set_hybrid_router(bool enabled, int32_t long_ctx = 8192) {
        hybrid_router_.configure(enabled, long_ctx);
    }
    bool    hybrid_router_enabled() const { return hybrid_router_.enabled; }
    int32_t drafter_long_ctx() const { return hybrid_router_.long_ctx; }
    const HybridDrafterRouter& hybrid_router() const { return hybrid_router_; }

    // Hybrid Prompt-Lookup controls (100% strictly lossless; verified through full trunk K=4..8 CB!)
    void set_prompt_lookup(bool enabled, int32_t max_draft = 6, int32_t min_draft = 3) {
        prompt_lookup_enabled_ = enabled;
        lookup_max_            = std::max<int32_t>(3, std::min<int32_t>(7, max_draft));
        lookup_min_            = std::max<int32_t>(2, std::min<int32_t>(lookup_max_, min_draft));
    }
    bool    prompt_lookup_enabled() const { return prompt_lookup_enabled_; }
    int32_t lookup_max() const { return lookup_max_; }

    void reset_context(const int32_t* prompt_tokens, int32_t n_prompt) {
        if (suffix_drafter_) {
            suffix_drafter_->reset_context(prompt_tokens, n_prompt);
        }
        if (!prompt_lookup_enabled_) return;
        lookup_idx_.reset(nullptr, 0);
        if (!cross_turn_pool_.empty()) {
            for (int32_t tok : cross_turn_pool_) {
                lookup_idx_.push_token(tok);
            }
            lookup_idx_.push_token(-1); // boundary sentinel so cross-turn n-grams never bridge turns
        }
        if (prompt_tokens && n_prompt > 0) {
            for (int32_t i = 0; i < n_prompt; ++i) {
                lookup_idx_.push_token(prompt_tokens[i]);
            }
        }
    }
    void push_context_token(int32_t tok) {
        if (suffix_drafter_) {
            suffix_drafter_->push_token(tok);
        }
        if (prompt_lookup_enabled_) {
            lookup_idx_.push_token(tok);
        }
    }
    void append_cross_turn_tokens(const int32_t* toks, int32_t count) {
        if (!toks || count <= 0) return;
        constexpr size_t kMaxPoolTokens = 8192;
        if (!cross_turn_pool_.empty()) {
            cross_turn_pool_.push_back(-1);
        }
        const int32_t start = (count > static_cast<int32_t>(kMaxPoolTokens))
            ? (count - static_cast<int32_t>(kMaxPoolTokens))
            : 0;
        cross_turn_pool_.insert(cross_turn_pool_.end(), toks + start, toks + count);
        if (cross_turn_pool_.size() > kMaxPoolTokens) {
            const size_t trim = cross_turn_pool_.size() - kMaxPoolTokens;
            cross_turn_pool_.erase(cross_turn_pool_.begin(), cross_turn_pool_.begin() + static_cast<ptrdiff_t>(trim));
            while (!cross_turn_pool_.empty() && cross_turn_pool_.front() < 0) {
                cross_turn_pool_.erase(cross_turn_pool_.begin());
            }
        }
    }
    void clear_cross_turn_pool() { cross_turn_pool_.clear(); }
    size_t cross_turn_pool_size() const { return cross_turn_pool_.size(); }
    const PromptLookupIndex& lookup_index() const { return lookup_idx_; }

    // Optional SuffixDecoding drafter (strictly MoE-guarded by caller via effective_suffix_max_nodes)
    void set_suffix_decoder(SuffixDecoderDrafter* drafter) noexcept { suffix_drafter_ = drafter; }
    SuffixDecoderDrafter* suffix_decoder() const noexcept { return suffix_drafter_; }

    // Pillar 25: Optional speculative-safe CoW grammar constraint binding
    void set_grammar(GrammarConstraint* grammar, uint64_t state) noexcept {
        grammar_       = grammar;
        grammar_state_ = state;
    }
    void commit_grammar_state(uint64_t new_state) noexcept { grammar_state_ = new_state; }
    GrammarConstraint* grammar() const noexcept { return grammar_; }
    uint64_t grammar_state() const noexcept { return grammar_state_; }

    // Logprob support: force full lm_head & expose exact logit row indices for the last step()
    void set_force_full_lmhead(bool force) noexcept { force_full_lmhead_ = force; }
    const int32_t* last_step_logit_rows() const noexcept { return last_step_logit_rows_; }

    // Execute one speculative round starting from `cur_token` at sequence position `pos`.
    // Emits 1..(depth+1) verified tokens into `out_tokens[0..max_out-1]` (strictly lossless under greedy or stochastic).
    // Returns number of emitted tokens (>=1), or <0 on error.
    int32_t step(int32_t cur_token,
                 int32_t pos,
                 const strix_gen_params_t& gen,
                 uint64_t* rng_state,
                 int32_t* out_tokens,
                 int32_t max_out,
                 float* out_first_logits = nullptr);

private:
    int32_t verify_chain(int32_t cur_token,
                         int32_t pos,
                         const int32_t* draft_tokens,
                         const float* draft_probs,
                         int32_t depth,
                         bool is_lookup,
                         bool is_dflash2,
                         double draft_ms,
                         const strix_gen_params_t& gen,
                         uint64_t* rng_state,
                         int32_t* out_tokens,
                         float* out_first_logits);

    int32_t step_chain(int32_t cur_token,
                       int32_t pos,
                       const strix_gen_params_t& gen,
                       uint64_t* rng_state,
                       int32_t* out_tokens,
                       int32_t max_out,
                       float* out_first_logits);

    int32_t step_nemochonk_gated(int32_t cur_token,
                                 int32_t pos,
                                 const strix_gen_params_t& gen,
                                 uint64_t* rng_state,
                                 int32_t* out_tokens,
                                 int32_t max_out,
                                 float* out_first_logits);

    int32_t step_tree5(int32_t cur_token,
                       int32_t pos,
                       const strix_gen_params_t& gen,
                       uint64_t* rng_state,
                       int32_t* out_tokens,
                       int32_t max_out,
                       float* out_first_logits);

    Qwen4Runner*        runner_                = nullptr;
    MtpStats            stats_{};
    bool                adaptive_depth_        = false;
    int32_t             max_depth_             = 4;
    int32_t             cur_depth_             = 0;
    int32_t             cur_dflash_depth_      = 0;
    float               ema_accept_            = 0.55f;
    bool                prompt_lookup_enabled_ = false;
    int32_t             lookup_max_            = 6;
    int32_t             lookup_min_            = 3;
    int32_t             lookup_miss_streak_    = 0;
    int32_t             lookup_hit_streak_     = 0;
    int32_t             ar_cooldown_rem_       = 0;
    int32_t             ar_low_streak_         = 0;
    PromptLookupIndex     lookup_idx_{};
    SuffixDecoderDrafter* suffix_drafter_ = nullptr;
    bool                  force_full_lmhead_ = false;
    int32_t               last_step_logit_rows_[DraftTree::kMaxNodes]{};
    std::vector<int32_t>  cross_turn_pool_{};
    HybridDrafterRouter   hybrid_router_{};
    GrammarConstraint*    grammar_       = nullptr;
    uint64_t              grammar_state_ = GrammarConstraint::kInvalidState;
};

// Standalone verification test for multi-turn prefix cache eviction, host-RAM spillover,
// L <= n_prompt exact match, and stripped-<think> Turn 2 >90% hit rate.
bool run_prefix_cache_selftest(std::string* report = nullptr);

// High-level facade wrapping Qwen4Runner + MtpSpeculator (backing strix_engine_t in strix_c_api.cpp)
struct StrixEngineImpl {
    using RoundFlushCb = void(*)(void*);

    Qwen4Runner   runner;
    MtpSpeculator speculator{&runner};
    uint64_t      rng_state           = 0x9E3779B97F4A7C15ULL;
    bool          enable_prefix_cache = false;
    int32_t       last_cache_n        = 0;
    RoundFlushCb      round_flush_cb      = nullptr;
    void*             round_flush_ud      = nullptr;
    PrefillCoordHook* prefill_coord_hook  = nullptr;
    GrammarConstraint* grammar            = nullptr;
    uint64_t          grammar_state       = GrammarConstraint::kInvalidState;

    int32_t generate(const int32_t* prompt_tokens,
                     int32_t n_prompt,
                     const strix_gen_params_t& gen,
                     strix_token_cb_t callback,
                     void* user_data,
                     strix_metrics_t* out_metrics,
                     const LogprobConfig* lp_cfg = nullptr,
                     TokenLogprobCallback lp_cb = nullptr,
                     void* lp_ud = nullptr);
};

} // namespace strix
