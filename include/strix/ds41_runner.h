#pragma once

#include "strix/ds41_model.h"
#include "strix/ds41_ops.h"

#include <deque>
#include <memory>
#include <string>
#include <vector>

namespace strix::ds41 {

struct Ds41StepStats {
    double hc_attn_ms = 0.0;
    double attn_ms = 0.0;
    double hc_ffn_ms = 0.0;
    double router_ms = 0.0;
    double moe_ms = 0.0;
    double shared_ms = 0.0;
    double total_ms = 0.0;
    uint32_t hot_hits = 0u;
    uint32_t cold_hits = 0u;
    std::vector<uint32_t> selected_experts;
    std::vector<float> selected_weights;
};

// Shared compressed-KV / indexer runtime handed down between consecutive layers.
struct Ds41SharedAttnState {
    const std::vector<float>* active_compress_kv = nullptr; // [max_comp_slots * 512]
    const std::vector<float>* active_index_k = nullptr;     // [max_comp_slots * 128]
    uint32_t active_compress_len = 0u;

    std::vector<int32_t> active_topk_idxs;   // [B * topk_stride] compressed slot indices (-1 = unused)
    uint32_t active_topk_stride = 0u;

    std::vector<uint8_t> active_candidates;  // [B * candidates_stride] bool mask from candidate_source_layer
    uint32_t active_candidates_stride = 0u;

    // Cross-stage mirrored L20 compressed-KV & index_k storage (used on Stage 3).
    std::vector<float> remote_compress_kv;
    std::vector<float> remote_index_k;

    void reset() {
        active_compress_kv = nullptr;
        active_index_k = nullptr;
        active_compress_len = 0u;
        active_topk_idxs.clear();
        active_topk_stride = 0u;
        active_candidates.clear();
        active_candidates_stride = 0u;
        remote_compress_kv.clear();
        remote_index_k.clear();
    }

    void rollback_remote_l20(uint32_t keep_pos, uint32_t kv_dim = 512u, uint32_t idx_dim = 128u);
    bool apply_l20_state(const uint8_t* blob, size_t len, uint32_t kv_dim = 512u, uint32_t idx_dim = 128u);
};

struct Ds41Q8Matrix {
    std::vector<int8_t> q8;
    std::vector<float> scales;
    uint32_t rows = 0u;
    uint32_t cols = 0u;
    bool valid() const noexcept { return !q8.empty() && !scales.empty(); }
};

struct Ds41EngramProj {
    uint32_t layer_id = 0u;
    std::unique_ptr<Ds41SafetensorsFile> proj_file;
    const Ds41TensorView* k_weight = nullptr;
    const Ds41TensorView* q_weight = nullptr;
    const Ds41TensorView* wkv_w = nullptr;
    const Ds41TensorView* wkv_s = nullptr;
    Ds41Q8Matrix wkv_q8;
    std::vector<float> qk_prod_f32;

    bool load(uint32_t layer_idx, const std::string& model_dir, std::string* err = nullptr);

    // Projects engram_embeds [B, in_dim] -> out_kv [B, (hc_mult + 1) * dim] (uses cached wkv_q8 if valid).
    bool project_kv(const float* engram_embeds,
                    uint32_t B,
                    std::vector<float>& out_kv,
                    std::string* err = nullptr) const;

    // Applies precomputed kv [B, (hc_mult + 1) * dim] to x_stream [B, hc_mult, dim].
    bool apply_projected(float* x_stream,
                         const float* kv,
                         uint32_t B,
                         uint32_t dim = 5120u,
                         uint32_t hc_mult = 4u,
                         std::string* err = nullptr) const;

    // engram_embeds: [B, 6144] float32 lookup vector (nullptr = no-op passthrough).
    bool apply(float* x_stream,
               const float* engram_embeds,
               uint32_t B,
               uint32_t dim = 5120u,
               uint32_t hc_mult = 4u,
               std::string* err = nullptr) const;
};

struct Ds41Q4Matrix {
    std::vector<uint8_t> q4;
    std::vector<float> scales;
    uint32_t rows = 0u;
    uint32_t cols = 0u;
    Ds41TensorView w_view{};
    Ds41TensorView s_view{};
    bool valid() const noexcept { return !q4.empty() && !scales.empty() && w_view.ptr != nullptr && s_view.ptr != nullptr; }
    void sync_views() {
        w_view.dtype = "Q4_64";
        w_view.shape = {static_cast<int64_t>(rows), static_cast<int64_t>(cols)};
        w_view.ptr = q4.data();
        w_view.nbytes = q4.size();
        s_view.dtype = "F32";
        s_view.shape = {static_cast<int64_t>(rows), static_cast<int64_t>(cols / 64u)};
        s_view.ptr = reinterpret_cast<const uint8_t*>(scales.data());
        s_view.nbytes = scales.size() * sizeof(float);
    }
};

struct Ds41LayerWeights {
    uint32_t layer_id = 0u;
    std::unique_ptr<Ds41SafetensorsFile> dense_file;
    std::unique_ptr<Ds41ExpertLayer> expert_layer;

    uint32_t n_heads_val = 64u;
    uint32_t q_lora_rank_val = 1280u;
    uint32_t group_in_dim_val = 4096u;
    uint32_t wo_a_out_rows_val = 8192u;
    bool cpu_q8_ready = false;

    const Ds41TensorView* attn_norm = nullptr;
    const Ds41TensorView* ffn_norm = nullptr;
    const Ds41TensorView* hc_attn_fn = nullptr;
    const Ds41TensorView* hc_attn_base = nullptr;
    const Ds41TensorView* hc_attn_scale = nullptr;
    const Ds41TensorView* hc_ffn_fn = nullptr;
    const Ds41TensorView* hc_ffn_base = nullptr;
    const Ds41TensorView* hc_ffn_scale = nullptr;

    const Ds41TensorView* attn_sink = nullptr;
    const Ds41TensorView* wq_a_w = nullptr;
    const Ds41TensorView* wq_a_s = nullptr;
    const Ds41TensorView* q_norm = nullptr;
    const Ds41TensorView* wq_b_w = nullptr;
    const Ds41TensorView* wq_b_s = nullptr;
    const Ds41TensorView* wkv_w = nullptr;
    const Ds41TensorView* wkv_s = nullptr;
    const Ds41TensorView* kv_norm = nullptr;
    const Ds41TensorView* wo_a_w = nullptr;
    const Ds41TensorView* wo_a_s = nullptr;
    const Ds41TensorView* wo_b_w = nullptr;
    const Ds41TensorView* wo_b_s = nullptr;

    // Optional sparse global attention compressor (on kv_source_layers: 2, 8, 14, 20)
    bool has_compressor = false;
    const Ds41TensorView* comp_norm = nullptr;
    const Ds41TensorView* comp_wkv_w = nullptr;
    const Ds41TensorView* comp_wkv_s = nullptr;
    const Ds41TensorView* comp_wgate_w = nullptr;
    const Ds41TensorView* comp_wgate_s = nullptr;

    // Optional sparse indexer (on index_source_layers: 2, 8, 14, 20, 24, 28, 32, 36)
    bool has_indexer = false;
    const Ds41TensorView* idx_wq_b_w = nullptr;
    const Ds41TensorView* idx_wq_b_s = nullptr;
    const Ds41TensorView* idx_weights_proj = nullptr;
    const Ds41TensorView* idx_wk = nullptr;
    const Ds41TensorView* idx_k_norm = nullptr;

    const Ds41TensorView* gate_w = nullptr;
    const Ds41TensorView* gate_bias = nullptr;

    bool has_shared_experts = false;
    const Ds41TensorView* shared_w1_w = nullptr;
    const Ds41TensorView* shared_w1_s = nullptr;
    const Ds41TensorView* shared_w2_w = nullptr;
    const Ds41TensorView* shared_w2_s = nullptr;
    const Ds41TensorView* shared_w3_w = nullptr;
    const Ds41TensorView* shared_w3_s = nullptr;

    std::vector<float> hc_attn_base_f32;
    std::vector<float> hc_attn_scale_f32;
    std::vector<float> hc_ffn_base_f32;
    std::vector<float> hc_ffn_scale_f32;
    std::vector<float> attn_sink_f32;
    std::vector<float> gate_bias_f32;

    // Pre-quantized Q8_64/Q4_64 CPU linear weights + owned F32 norms + HC tables (allows closing dense_file mmap)
    Ds41Q8Matrix wq_a_q8, wq_b_q8, wkv_q8, wo_a_q8, wo_b_q8, gate_q8;
    Ds41Q8Matrix shared_w1_q8, shared_w2_q8, shared_w3_q8;
    Ds41Q8Matrix comp_wkv_q8, comp_wgate_q8;
    Ds41Q8Matrix idx_wq_b_q8, idx_weights_proj_q8, idx_wk_q8;
    Ds41Q4Matrix wq_b_q4, wo_a_q4, wo_b_q4, shared_w1_q4, shared_w2_q4, shared_w3_q4;
    bool cpu_q4_ready = false;
    bool gpu_q4_ready = false;
    std::vector<float> attn_norm_f32, ffn_norm_f32, q_norm_f32, kv_norm_f32, comp_norm_f32, idx_k_norm_f32;
    std::vector<uint8_t> hc_attn_fn_buf, hc_ffn_fn_buf;
    Ds41TensorView hc_attn_fn_owned{}, hc_ffn_fn_owned{};

    struct OwnedTensor {
        std::vector<uint8_t> buf;
        Ds41TensorView view{};
    };
    std::deque<OwnedTensor> gpu_owned_tensors;

    bool load(uint32_t layer_idx, const std::string& model_dir, std::string* err = nullptr);
    bool prepare_cpu_q8_64(bool use_q4_big = false);
    bool prepare_gpu_q4_big_dense();
};

// Optional GPU / accelerator dense linear projection hook injected into Ds41LayerRunner.
struct Ds41DenseBackend {
    virtual ~Ds41DenseBackend() = default;
    virtual const char* name() const noexcept = 0;
    virtual bool matvec_batch(const Ds41TensorView* weight,
                              const Ds41TensorView* scale,
                              const float* x,
                              uint32_t x_stride,
                              uint32_t x_col_offset,
                              float* y,
                              uint32_t y_stride,
                              uint32_t y_col_offset,
                              uint32_t rows,
                              uint32_t cols,
                              uint32_t w_row_offset,
                              uint32_t B) = 0;

    virtual bool qkv_proj(const Ds41TensorView* wq_a_w, const Ds41TensorView* wq_a_s,
                          const Ds41TensorView* q_norm,
                          const Ds41TensorView* wq_b_w, const Ds41TensorView* wq_b_s,
                          const Ds41TensorView* wkv_w, const Ds41TensorView* wkv_s,
                          const float* h_norm,
                          uint32_t B,
                          uint32_t dim,
                          uint32_t q_lora_rank,
                          uint32_t q_out_dim,
                          uint32_t kv_dim,
                          float* out_q_all,
                          float* out_kv_raw,
                          float* out_q_comp_norm) {
        (void)wq_a_w; (void)wq_a_s; (void)q_norm; (void)wq_b_w; (void)wq_b_s; (void)wkv_w; (void)wkv_s;
        (void)h_norm; (void)B; (void)dim; (void)q_lora_rank; (void)q_out_dim; (void)kv_dim;
        (void)out_q_all; (void)out_kv_raw; (void)out_q_comp_norm;
        return false;
    }

    virtual bool o_proj(const Ds41TensorView* wo_a_w, const Ds41TensorView* wo_a_s,
                        const Ds41TensorView* wo_b_w, const Ds41TensorView* wo_b_s,
                        const float* attn_ctx,
                        uint32_t B,
                        uint32_t o_groups,
                        uint32_t group_in_dim,
                        uint32_t o_lora_rank,
                        uint32_t dim,
                        float* out_attn) {
        (void)wo_a_w; (void)wo_a_s; (void)wo_b_w; (void)wo_b_s;
        (void)attn_ctx; (void)B; (void)o_groups; (void)group_in_dim; (void)o_lora_rank; (void)dim;
        (void)out_attn;
        return false;
    }

    virtual bool q8_matvec_batch(const int8_t* w_q8,
                                 size_t w_q8_bytes,
                                 const float* w_sc,
                                 size_t w_sc_bytes,
                                 const float* x,
                                 uint32_t x_stride,
                                 uint32_t x_col_offset,
                                 float* y,
                                 uint32_t y_stride,
                                 uint32_t y_col_offset,
                                 uint32_t rows,
                                 uint32_t cols,
                                 uint32_t B) {
        (void)w_q8; (void)w_q8_bytes; (void)w_sc; (void)w_sc_bytes;
        (void)x; (void)x_stride; (void)x_col_offset;
        (void)y; (void)y_stride; (void)y_col_offset;
        (void)rows; (void)cols; (void)B;
        return false;
    }

    virtual bool q8_argmax_batch(const int8_t* w_q8,
                                 size_t w_q8_bytes,
                                 const float* w_sc,
                                 size_t w_sc_bytes,
                                 const float* x,
                                 uint32_t x_stride,
                                 uint32_t rows,
                                 uint32_t cols,
                                 uint32_t B,
                                 uint32_t* out_ids,
                                 float* out_vals = nullptr) {
        (void)w_q8; (void)w_q8_bytes; (void)w_sc; (void)w_sc_bytes;
        (void)x; (void)x_stride; (void)rows; (void)cols; (void)B; (void)out_ids; (void)out_vals;
        return false;
    }

    virtual bool dspark_greedy_init(const Ds41TensorView* weight,
                                    const Ds41TensorView* scale,
                                    const float* x,
                                    uint32_t x_stride,
                                    uint32_t rows,
                                    uint32_t cols,
                                    uint32_t B) {
        (void)weight; (void)scale; (void)x; (void)x_stride; (void)rows; (void)cols; (void)B;
        return false;
    }

    virtual bool dspark_greedy_step(const int8_t* w_q8,
                                    size_t w_q8_bytes,
                                    const float* w_sc,
                                    size_t w_sc_bytes,
                                    const float* markov_emb,
                                    uint32_t rank,
                                    uint32_t vocab_size,
                                    uint32_t row_idx,
                                    float cutoff_delta,
                                    uint32_t& out_tok,
                                    float& out_prob) {
        (void)w_q8; (void)w_q8_bytes; (void)w_sc; (void)w_sc_bytes;
        (void)markov_emb; (void)rank; (void)vocab_size; (void)row_idx; (void)cutoff_delta;
        (void)out_tok; (void)out_prob;
        return false;
    }
};

// Optional GPU / accelerator MoE execution hook injected into Ds41LayerRunner.
struct Ds41MoeBackend {
    virtual ~Ds41MoeBackend() = default;
    virtual const char* name() const noexcept = 0;
    virtual uint32_t pool_slots() const noexcept { return 0u; }
    virtual uint32_t q1_pool_slots() const noexcept { return 0u; }
    virtual bool prewarm_expert(uint32_t key, const void* host_ptr) {
        (void)key; (void)host_ptr;
        return false;
    }
    virtual bool get_cache_stats(uint64_t& out_hits, uint64_t& out_total,
                                 size_t& out_dense_used, size_t& out_dense_cap) const noexcept {
        (void)out_hits; (void)out_total; (void)out_dense_used; (void)out_dense_cap;
        return false;
    }
    virtual bool run_moe(const Ds41ExpertLayer& layer,
                         const float* x_in,
                         const uint32_t* exp_ids,
                         const float* exp_wts,
                         uint32_t B,
                         uint32_t topk,
                         float swiglu_limit,
                         float routed_scale,
                         float* y_out) = 0;

    virtual bool run_moe_with_shared(const Ds41ExpertLayer& layer,
                                     const float* x_in,
                                     const uint32_t* exp_ids,
                                     const float* exp_wts,
                                     uint32_t B,
                                     uint32_t topk,
                                     float swiglu_limit,
                                     float routed_scale,
                                     const Ds41TensorView* w1_w, const Ds41TensorView* w1_s,
                                     const Ds41TensorView* w3_w, const Ds41TensorView* w3_s,
                                     const Ds41TensorView* w2_w, const Ds41TensorView* w2_s,
                                     uint32_t inter_dim,
                                     float* y_out,
                                     bool* out_shared_done) {
        (void)layer; (void)x_in; (void)exp_ids; (void)exp_wts; (void)B; (void)topk;
        (void)swiglu_limit; (void)routed_scale;
        (void)w1_w; (void)w1_s; (void)w3_w; (void)w3_s; (void)w2_w; (void)w2_s; (void)inter_dim;
        (void)y_out;
        if (out_shared_done) *out_shared_done = false;
        return false;
    }
};

class Ds41LayerRunner {
public:
    static constexpr uint32_t kWinRingSlots = 1024u;

    explicit Ds41LayerRunner(const Ds41Config& cfg = {});

    bool init(uint32_t layer_idx, const std::string& model_dir, std::string* err = nullptr);
    void reset_cache();
    void rollback_cache(uint32_t keep_pos);
    void set_moe_backend(Ds41MoeBackend* backend) noexcept { moe_backend_ = backend; }
    void set_dense_backend(Ds41DenseBackend* backend) noexcept { dense_backend_ = backend; }
    bool prepare_cpu_q8_64(bool use_q4_big = false);
    bool prepare_gpu_q4_big_dense();
    void advise_prefault_hot() const {
        if (weights_.dense_file) weights_.dense_file->advise_prefault();
        if (weights_.expert_layer) weights_.expert_layer->advise_prefault_hot();
    }
    void advise_prefault_cold() const {
        if (weights_.expert_layer) weights_.expert_layer->advise_prefault_cold();
    }
    void advise_prefault() const {
        advise_prefault_hot();
        advise_prefault_cold();
    }

    // Runs B consecutive tokens starting at start_pos through this layer in-place on x_stream [B, 4, dim].
    // pre_mix_io [B, 4] carries the incoming attention pre_mix (or identity one-hot if nullptr) and is
    // updated with this layer's outgoing ffn_pre for the next layer.
    bool forward(float* x_stream,
                 uint32_t B,
                 uint32_t start_pos,
                 Ds41StepStats* stats = nullptr,
                 std::string* err = nullptr,
                 float* pre_mix_io = nullptr,
                 Ds41SharedAttnState* shared_attn = nullptr);

    // Packs new L20 compress_kv + index_k slots [start_pos .. start_pos+B) and B candidate masks for Hop 2.
    bool pack_l20_state(uint32_t start_pos,
                        uint32_t B,
                        const Ds41SharedAttnState& shared,
                        std::vector<uint8_t>& out_blob) const;

    // Packs generalized SKV2 shared compressed KV + optional index_k/candidates/topk state across stage boundaries.
    bool pack_shared_kv_state(uint32_t start_pos,
                              uint32_t B,
                              const Ds41SharedAttnState& shared,
                              bool include_index_and_cand,
                              bool include_topk,
                              std::vector<uint8_t>& out_blob) const;

    // Helper for unit tests: select topk blocks in Indexer level-1 candidate pre-filtering.
    static void select_candidate_blocks(const float* logits,
                                        uint32_t width,
                                        uint32_t compress_len,
                                        uint32_t topk_blocks,
                                        uint32_t block_size,
                                        uint8_t* out_keep);

    const Ds41LayerWeights& weights() const noexcept { return weights_; }
    Ds41LayerWeights& weights_mut() noexcept { return weights_; }

private:
    struct ScratchBufs {
        std::vector<float> incoming_pre, attn_pre, attn_post, attn_comb;
        std::vector<float> ffn_pre, ffn_post, ffn_comb;
        std::vector<float> h_in, h_norm, q_comp, q_comp_norm, q_all, kv_raw, kv_rot;
        std::vector<float> comp_kv_in, comp_sc_in, new_latents, k_raw, q_idx, w_proj;
        std::vector<float> idx_scores, comp_pooled;
        std::vector<uint32_t> idx_ord;
        std::vector<float> attn_ctx, o_lora, attn_out, gate_logits, ffn_out;
        std::vector<float> sg, su, smid, sout;
        std::vector<std::vector<const float*>> batch_kv_ptrs;
    };

    bool run_dense_matvec(const Ds41TensorView* weight,
                          const Ds41TensorView* scale,
                          const float* x,
                          uint32_t x_stride,
                          uint32_t x_col_offset,
                          float* y,
                          uint32_t y_stride,
                          uint32_t y_col_offset,
                          uint32_t rows,
                          uint32_t cols,
                          uint32_t w_row_offset,
                          uint32_t B) const;

    Ds41Config cfg_;
    Ds41LayerWeights weights_;
    Ds41MoeBackend* moe_backend_ = nullptr;
    Ds41DenseBackend* dense_backend_ = nullptr;
    uint32_t cache_pos_ = 0u;
    float rope_freqs_[64]{};
    std::vector<float> win_kv_;          // [sliding_window, kv_head_dim] (post-RoPE shared K/V cache)
    std::vector<float> compress_kv_;     // [slots, kv_head_dim] (on kv_source_layers)
    std::vector<float> index_k_;         // [slots, index_head_dim] (on kv_source_layers)
    std::vector<float> comp_kv_state_;   // [ratio, kv_head_dim]
    std::vector<float> comp_score_state_;// [ratio, kv_head_dim]
    std::vector<float> comp_kv_ring_;    // [kWinRingSlots, kv_head_dim] for odd-pos ratio=2 rollback
    std::vector<float> comp_score_ring_; // [kWinRingSlots, kv_head_dim] for odd-pos ratio=2 rollback
    ScratchBufs scratch_;
};

// Resident mmap wrapper for core embed.weight ([vocab, dim] -> [B, hc_mult, dim]).
class Ds41EmbedTable {
public:
    bool load(const std::string& model_dir, std::string* err = nullptr);
    bool embed_tokens(const uint32_t* token_ids,
                      uint32_t B,
                      uint32_t dim,
                      uint32_t hc_mult,
                      std::vector<float>& out_x_stream,
                      std::string* err = nullptr) const;
    uint32_t vocab_size() const noexcept { return vocab_size_; }

private:
    Ds41SafetensorsFile embed_file_;
    const Ds41TensorView* embed_tv_ = nullptr;
    uint32_t vocab_size_ = 0u;
};

// Resident mmap wrapper for core final norm.weight + head.weight ([vocab, dim] BF16/F32).
class Ds41LmHead {
public:
    bool load(const std::string& model_dir, std::string* err = nullptr);
    bool load_from_views(const Ds41TensorView* norm_tv,
                         const Ds41TensorView* head_tv,
                         uint32_t dim = 5120u,
                         uint32_t hc_mult = 4u,
                         std::string* err = nullptr);

    // Projects the last token (b = B - 1) of x_stream [B, hc_mult, dim] using pre_mix [B, hc_mult]:
    //   h_last = hc_pre -> rmsnorm(norm.weight, 1e-20) -> head.weight^T
    bool forward_last(const float* x_stream,
                      const float* pre_mix,
                      uint32_t B,
                      uint32_t& out_best_token,
                      float& out_best_logit,
                      float temperature = 0.0f,
                      uint64_t rng_seed = 0ull,
                      std::vector<float>* out_logits = nullptr,
                      std::string* err = nullptr) const;

    bool forward_last(const float* x_stream,
                      const float* pre_mix,
                      uint32_t B,
                      uint32_t& out_best_token,
                      float& out_best_logit,
                      const Ds41SampleParams& sp,
                      uint64_t rng_seed,
                      const std::vector<uint32_t>* recent_tokens = nullptr,
                      std::vector<float>* out_logits = nullptr,
                      std::string* err = nullptr) const;

    // Computes [B, vocab_size] logits in one batched matrix-vector sweep over head.weight.
    bool forward_batch(const float* x_stream,
                       const float* pre_mix,
                       uint32_t B,
                       std::vector<float>& out_logits_bv,
                       std::string* err = nullptr) const;

    // Fast greedy argmax across B rows (uses on-device GPU argmax when available).
    bool forward_greedy_batch(const float* x_stream,
                              const float* pre_mix,
                              uint32_t B,
                              uint32_t* out_best_tokens,
                              std::string* err = nullptr) const;

    // Exact penalty + temperature/top_k/min_p/top_p sampler over logits[0..vocab_size).
    // If out_filtered_probs is non-null, writes normalized probabilities p(v) over [0..vocab_size).
    static bool sample_from_logits(float* logits,
                                   uint32_t vocab_size,
                                   const Ds41SampleParams& sp,
                                   uint64_t rng_seed,
                                   const std::vector<uint32_t>* recent_tokens,
                                   uint32_t& out_best_token,
                                   float& out_best_logit,
                                   std::vector<float>* out_filtered_probs = nullptr);

    uint32_t vocab_size() const noexcept { return vocab_size_; }
    void set_dense_backend(Ds41DenseBackend* backend) noexcept { dense_backend_ = backend; }

private:
    Ds41DenseBackend* dense_backend_ = nullptr;
    Ds41SafetensorsFile head_file_;
    const Ds41TensorView* norm_tv_ = nullptr;
    const Ds41TensorView* head_tv_ = nullptr;
    Ds41TensorView ext_norm_{};
    Ds41TensorView ext_head_{};
    std::vector<float> norm_f32_;
    std::vector<int8_t> head_q8_;
    std::vector<float> head_q8_scales_;
    bool use_q8_head_ = false;
    uint32_t vocab_size_ = 0u;
    uint32_t dim_ = 5120u;
    uint32_t hc_mult_ = 4u;
};

// Loads embed.weight rows from model_dir/core/ for token_ids and repeats across all 4 HC streams [B, 4, dim].
bool load_ds41_embed_tokens(const std::string& model_dir,
                            const std::vector<uint32_t>& token_ids,
                            uint32_t dim,
                            uint32_t hc_mult,
                            std::vector<float>& out_x_stream,
                            std::string* err = nullptr);

} // namespace strix::ds41
