#pragma once

#include "strix/ds41_runner.h"

#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace strix::ds41 {

struct Ds41DSparkConfig {
    uint32_t n_mtp_layers = 3u;
    uint32_t dspark_block_size = 5u;
    uint32_t n_draft_tokens = 4u; // drafts d_1..d_4 -> verify batch [next_tok, d_1, d_2, d_3, d_4] (B=5)
    uint32_t topk = 3u;
    uint32_t sliding_window = 128u;
    uint32_t noise_token_id = 128799u;
    uint32_t markov_rank = 256u;
    float    rope_theta = 10000.0f;
    float    routed_scaling_factor = 1.5f;
    float    swiglu_limit = 10.0f;
    std::array<uint32_t, 3> target_layers = {37u, 38u, 39u};
};

// Stage-3-local DSpark (mtp.0..2) multi-token drafter for DeepSeek-V4.1-Flash-1214.
class Ds41DSpark {
public:
    static constexpr uint32_t kWinRingSlots = 1024u;

    Ds41DSpark() = default;

    bool init(const std::string& dspark_dir,
              const Ds41EmbedTable* shared_embed,
              const Ds41Config& backbone_cfg = {},
              const Ds41DSparkConfig& dspark_cfg = {},
              std::string* err = nullptr,
              bool prepare_cpu_q8 = true,
              bool use_q4_big = false);

    void set_backends(Ds41MoeBackend* moe, Ds41DenseBackend* dense) noexcept {
        moe_backend_ = moe;
        dense_backend_ = dense;
    }
    uint32_t prewarm_experts(Ds41MoeBackend* moe, uint32_t per_layer_cap) const;

    void reset_cache();
    void rollback(uint32_t keep_pos);

    // Seeds main_kv sliding-window slots [start_pos .. start_pos + B) across mtp.0..2.
    bool seed_kv(const float* main_hidden_3d,
                 uint32_t B,
                 uint32_t start_pos,
                 std::string* err = nullptr);

    // Seeds main_kv at last_pos and runs 3-layer DSpark drafting; chains a 2nd block (B=9) when
    // min draft token probability >= 0.55 and max_verify_batch >= 9.
    bool draft_block_adaptive(uint32_t last_pos,
                              const float* main_hidden_last_3d,
                              uint32_t next_tok,
                              const Ds41SampleParams& sp,
                              uint64_t rng_seed,
                              const std::vector<uint32_t>* recent_tokens,
                              uint32_t max_verify_batch,
                              uint32_t out_verify_batch[9],
                              uint32_t& out_batch_len,
                              std::vector<float>* out_q_probs = nullptr,
                              float* out_conf_4 = nullptr,
                              std::string* err = nullptr,
                              bool kv_already_seeded = false);

    // Compatibility B=5 helper delegating to draft_block_adaptive(..., 5u, ...).
    bool draft_block(uint32_t last_pos,
                     const float* main_hidden_last_3d,
                     uint32_t next_tok,
                     const Ds41SampleParams& sp,
                     uint64_t rng_seed,
                     const std::vector<uint32_t>* recent_tokens,
                     uint32_t out_verify_batch[5],
                     std::vector<float>* out_q_probs_4v = nullptr,
                     float* out_conf_4 = nullptr,
                     std::string* err = nullptr);

    const Ds41DSparkConfig& config() const noexcept { return cfg_; }
    uint32_t vocab_size() const noexcept { return vocab_size_; }

private:
    bool run_mtp_layer(uint32_t lid,
                       uint32_t kv_last_pos,
                       uint32_t seq_start_pos,
                       float* x_stream,
                       float* pre_mix_io,
                       const std::vector<float>* extra_kv,
                       std::vector<float>* save_chain_kv,
                       std::string* err);

    Ds41Config backbone_cfg_{};
    Ds41DSparkConfig cfg_{};
    const Ds41EmbedTable* embed_ = nullptr;
    Ds41MoeBackend* moe_backend_ = nullptr;
    Ds41DenseBackend* dense_backend_ = nullptr;
    uint32_t vocab_size_ = 0u;
    uint32_t dim_ = 5120u;
    uint32_t kv_dim_ = 512u;
    uint32_t rope_dim_ = 64u;
    float rope_freqs_[64]{};

    std::array<Ds41LayerWeights, 3> mtp_layers_;
    std::array<std::vector<float>, 3> win_kv_;

    Ds41SafetensorsFile heads_file_;
    const Ds41TensorView* main_proj_w_ = nullptr;
    const Ds41TensorView* main_proj_s_ = nullptr;
    const Ds41TensorView* main_norm_ = nullptr;
    const Ds41TensorView* final_norm_ = nullptr;
    const Ds41TensorView* markov_embed_ = nullptr;
    const Ds41TensorView* markov_head_ = nullptr;
    const Ds41TensorView* conf_proj_ = nullptr;
    const Ds41TensorView* draft_head_w_ = nullptr;
    const Ds41TensorView* draft_head_s_ = nullptr;
    std::vector<float> conf_proj_f32_;
    Ds41Q8Matrix main_proj_q8_;
    Ds41Q4Matrix main_proj_q4_;
    std::vector<float> main_norm_f32_;
    std::vector<float> final_norm_f32_;
    std::vector<uint16_t> markov_embed_bf16_;
    std::vector<float> markov_embed_f32_;
    std::vector<int8_t> markov_q8_;
    std::vector<float> markov_q8_scales_;
    std::vector<int8_t> draft_head_q8_;
    std::vector<float> draft_head_q8_scales_;
    Ds41Q4Matrix draft_head_q4_;
    std::array<std::vector<float>, 3> chain_kv_;

    struct MtpScratch {
        std::vector<float> seed_proj, seed_kv_raw, seed_kv_rot;
        std::vector<float> attn_pre, attn_post, attn_comb;
        std::vector<float> ffn_pre, ffn_post, ffn_comb;
        std::vector<float> h_in, h_norm, cos_tbl, sin_tbl;
        std::vector<float> q_comp, q_comp_norm, q_all, kv_raw;
        std::vector<const float*> key_ptrs;
        std::vector<float> attn_ctx, o_lora, attn_out;
        std::vector<float> gate_logits, exp_wts, ffn_out;
        std::vector<uint32_t> exp_ids;
        std::vector<float> sg, su, smid, sout;
    } mtp_scratch_;

    // Reusable scratch buffers
    std::vector<float> main_x_;
    std::vector<float> draft_kv_tmp_;
    std::vector<float> draft_x_stream_;
    std::vector<float> draft_pre_mix_;
    std::vector<float> draft_logits_;
    std::vector<float> markov_bias_;
    std::vector<float> markov_emb_;
    std::vector<float> draft_h_col_;
    std::vector<float> draft_h_norm_;
    std::vector<float> draft_q_row_;
};

} // namespace strix::ds41
