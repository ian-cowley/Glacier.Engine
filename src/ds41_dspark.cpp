#include "strix/ds41_dspark.h"
#include "strix/ds41_ops.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <limits>

namespace fs = std::filesystem;

namespace strix::ds41 {

namespace {

bool apply_norm_tv(const float* x, const Ds41TensorView* w, float* y, uint32_t dim, float eps = 1e-20f) {
    if (!w || !w->ptr) return false;
    if (w->dtype == "BF16") {
        ds41_rmsnorm_bf16(x, reinterpret_cast<const uint16_t*>(w->ptr), y, dim, eps);
        return true;
    }
    if (w->dtype == "F32") {
        ds41_rmsnorm_f32(x, reinterpret_cast<const float*>(w->ptr), y, dim, eps);
        return true;
    }
    return false;
}

bool tv_to_f32(const Ds41TensorView* tv, std::vector<float>& out) {
    if (!tv || !tv->ptr) return false;
    size_t count = 1u;
    for (int64_t d : tv->shape) count *= static_cast<size_t>(d);
    out.resize(count);
    if (tv->dtype == "F32") {
        std::memcpy(out.data(), tv->ptr, count * sizeof(float));
        return true;
    }
    if (tv->dtype == "BF16") {
        ds41_bf16_to_f32(reinterpret_cast<const uint16_t*>(tv->ptr), out.data(), count);
        return true;
    }
    return false;
}

} // namespace

bool Ds41DSpark::init(const std::string& dspark_dir,
                      const Ds41EmbedTable* shared_embed,
                      const Ds41Config& backbone_cfg,
                      const Ds41DSparkConfig& dspark_cfg,
                      std::string* err,
                      bool prepare_cpu_q8,
                      bool use_q4_big) {
    if (!shared_embed || shared_embed->vocab_size() == 0u) {
        if (err) *err = "Ds41DSpark requires a loaded Ds41EmbedTable";
        return false;
    }
    backbone_cfg_ = backbone_cfg;
    cfg_ = dspark_cfg;
    embed_ = shared_embed;
    moe_backend_ = nullptr;
    dense_backend_ = nullptr;
    dim_ = backbone_cfg_.dim;
    kv_dim_ = backbone_cfg_.kv_head_dim;
    vocab_size_ = shared_embed->vocab_size();
    rope_dim_ = std::min<uint32_t>(64u, kv_dim_ / 2u);
    ds41_precompute_rope_freqs(rope_dim_, cfg_.rope_theta, 0u, 1.0f, 32.0f, 1.0f, rope_freqs_);

    const fs::path base(dspark_dir);
    for (uint32_t l = 0u; l < cfg_.n_mtp_layers; ++l) {
        if (!mtp_layers_[l].load(l, dspark_dir, err)) {
            return false;
        }
        if (mtp_layers_[l].expert_layer) {
            mtp_layers_[l].expert_layer->set_key_namespace(100u);
        }
    }

    if (!heads_file_.open((base / "dspark_heads.safetensors").string(), err)) {
        return false;
    }
    auto req = [&](const char* name, const Ds41TensorView*& dst) -> bool {
        dst = heads_file_.find(name);
        if (!dst || !dst->ptr) {
            if (err) *err = std::string("Missing DSpark head tensor: ") + name;
            return false;
        }
        return true;
    };

    if (!req("main_proj.weight", main_proj_w_) ||
        !req("main_norm.weight", main_norm_) ||
        !req("final_norm.weight", final_norm_) ||
        !req("markov_embed.weight", markov_embed_) ||
        !req("markov_head.weight", markov_head_) ||
        !req("conf_proj.weight", conf_proj_) ||
        !req("draft_head.weight", draft_head_w_)) {
        return false;
    }
    main_proj_s_ = heads_file_.find("main_proj.scale");
    draft_head_s_ = heads_file_.find("draft_head.scale");

    if (markov_embed_->shape.size() == 2u) {
        cfg_.markov_rank = static_cast<uint32_t>(markov_embed_->shape[1]);
    }
    if (!tv_to_f32(conf_proj_, conf_proj_f32_)) {
        if (err) *err = "Unsupported conf_proj.weight dtype";
        return false;
    }
    bool q8_ready = true;
    if ((cfg_.markov_rank % 64u) == 0u) {
        if (!ds41_q8_64_quantize_matrix(markov_head_, markov_q8_, markov_q8_scales_)) q8_ready = false;
    } else {
        markov_q8_.clear();
        markov_q8_scales_.clear();
        q8_ready = false;
    }
    draft_head_q4_ = {};
    draft_head_q8_.clear();
    draft_head_q8_scales_.clear();
    if (use_q4_big && (dim_ % 64u) == 0u && draft_head_w_->shape.size() == 2u) {
        if (ds41_q4_64_quantize_matrix(draft_head_w_, draft_head_q4_.q4, draft_head_q4_.scales, draft_head_s_)) {
            draft_head_q4_.rows = static_cast<uint32_t>(draft_head_w_->shape[0]);
            draft_head_q4_.cols = static_cast<uint32_t>(draft_head_w_->shape[1]);
            draft_head_q4_.sync_views();
            draft_head_w_ = &draft_head_q4_.w_view;
            draft_head_s_ = &draft_head_q4_.s_view;
        } else {
            draft_head_q4_ = {};
            q8_ready = false;
        }
    } else if (prepare_cpu_q8 && (dim_ % 64u) == 0u && vocab_size_ >= 1024u) {
        if (!ds41_q8_64_quantize_matrix(draft_head_w_, draft_head_q8_, draft_head_q8_scales_, draft_head_s_)) {
            draft_head_q8_.clear();
            draft_head_q8_scales_.clear();
            q8_ready = false;
        }
    } else {
        q8_ready = false;
    }

    main_proj_q8_ = {};
    main_proj_q4_ = {};
    main_norm_f32_.clear();
    final_norm_f32_.clear();
    markov_embed_bf16_.clear();
    markov_embed_f32_.clear();
    if (dim_ >= 256u) {
        bool head_extras_ok = true;
        if (!tv_to_f32(main_norm_, main_norm_f32_) || !tv_to_f32(final_norm_, final_norm_f32_)) {
            head_extras_ok = false;
        }
        if (markov_embed_->dtype == "BF16") {
            const size_t cnt = markov_embed_->nbytes / sizeof(uint16_t);
            markov_embed_bf16_.resize(cnt);
            std::memcpy(markov_embed_bf16_.data(), markov_embed_->ptr, cnt * sizeof(uint16_t));
        } else if (markov_embed_->dtype == "F32") {
            const size_t cnt = markov_embed_->nbytes / sizeof(float);
            markov_embed_f32_.resize(cnt);
            std::memcpy(markov_embed_f32_.data(), markov_embed_->ptr, cnt * sizeof(float));
        } else {
            head_extras_ok = false;
        }
        if (use_q4_big && !main_proj_w_->shape.empty() && main_proj_w_->shape.size() == 2u &&
            (static_cast<uint32_t>(main_proj_w_->shape[1]) % 64u) == 0u &&
            ds41_q4_64_quantize_matrix(main_proj_w_, main_proj_q4_.q4, main_proj_q4_.scales, main_proj_s_)) {
            main_proj_q4_.rows = static_cast<uint32_t>(main_proj_w_->shape[0]);
            main_proj_q4_.cols = static_cast<uint32_t>(main_proj_w_->shape[1]);
            main_proj_q4_.sync_views();
            main_proj_w_ = &main_proj_q4_.w_view;
            main_proj_s_ = &main_proj_q4_.s_view;
        }
        if (prepare_cpu_q8) {
            for (uint32_t l = 0u; l < cfg_.n_mtp_layers; ++l) {
                mtp_layers_[l].prepare_cpu_q8_64(use_q4_big);
            }
            if (!use_q4_big) {
                if (!main_proj_w_->shape.empty() && main_proj_w_->shape.size() == 2u &&
                    (static_cast<uint32_t>(main_proj_w_->shape[1]) % 64u) == 0u &&
                    ds41_q8_64_quantize_matrix(main_proj_w_, main_proj_q8_.q8, main_proj_q8_.scales, main_proj_s_)) {
                    main_proj_q8_.rows = static_cast<uint32_t>(main_proj_w_->shape[0]);
                    main_proj_q8_.cols = static_cast<uint32_t>(main_proj_w_->shape[1]);
                } else {
                    head_extras_ok = false;
                }
            }
            const bool dh_ok = use_q4_big ? draft_head_q4_.valid() : !draft_head_q8_.empty();
            const bool mp_ok = use_q4_big ? main_proj_q4_.valid() : main_proj_q8_.valid();
            if (q8_ready && head_extras_ok && dh_ok && !markov_q8_.empty() && mp_ok) {
                if (!use_q4_big) {
                    main_proj_w_ = nullptr; main_proj_s_ = nullptr;
                    draft_head_w_ = nullptr; draft_head_s_ = nullptr;
                }
                main_norm_ = nullptr; final_norm_ = nullptr;
                markov_embed_ = nullptr; markov_head_ = nullptr;
                conf_proj_ = nullptr;
                heads_file_.close();
            }
        } else if (use_q4_big) {
            for (uint32_t l = 0u; l < cfg_.n_mtp_layers; ++l) {
                mtp_layers_[l].prepare_gpu_q4_big_dense();
            }
            if (q8_ready && head_extras_ok && draft_head_q4_.valid() && !markov_q8_.empty() && main_proj_q4_.valid()) {
                main_norm_ = nullptr; final_norm_ = nullptr;
                markov_embed_ = nullptr; markov_head_ = nullptr;
                conf_proj_ = nullptr;
                heads_file_.close();
            }
        }
    }

    reset_cache();
    return true;
}

uint32_t Ds41DSpark::prewarm_experts(Ds41MoeBackend* moe, uint32_t per_layer_cap) const {
    if (!moe || per_layer_cap == 0u) return 0u;
    uint32_t warmed = 0u;
    for (uint32_t s = 0u; s < per_layer_cap; ++s) {
        for (uint32_t l = 0u; l < cfg_.n_mtp_layers; ++l) {
            const auto* el = mtp_layers_[l].expert_layer.get();
            if (!el || s >= el->n_hot_experts()) continue;
            const int32_t eid = el->hot_expert_id(s);
            if (eid < 0) continue;
            const uint8_t* ep = el->get_expert_ptr(static_cast<uint32_t>(eid));
            if (!ep) continue;
            const uint32_t key = (el->cache_key_id() << 16) | (static_cast<uint32_t>(eid) & 0xFFFFu);
            if (moe->prewarm_expert(key, ep)) ++warmed;
        }
    }
    return warmed;
}

void Ds41DSpark::reset_cache() {
    for (uint32_t l = 0u; l < cfg_.n_mtp_layers; ++l) {
        win_kv_[l].assign(static_cast<size_t>(kWinRingSlots) * kv_dim_, 0.0f);
    }
}

void Ds41DSpark::rollback(uint32_t /*keep_pos*/) {
    // Draft positions never overwrite backbone win_kv_ slots, and subsequent seed_kv / draft_block calls
    // overwrite win_kv_ ring indices cleanly at each accepted position.
}

bool Ds41DSpark::seed_kv(const float* main_hidden_3d,
                         uint32_t B,
                         uint32_t start_pos,
                         std::string* err) {
    if (B == 0u) return true;
    if (!main_hidden_3d || (!main_proj_w_ && !main_proj_q4_.valid() && !main_proj_q8_.valid()) || (!main_norm_ && main_norm_f32_.empty())) {
        if (err) *err = "Ds41DSpark not initialized";
        return false;
    }

    const uint32_t in_dim = static_cast<uint32_t>(cfg_.target_layers.size()) * dim_;
    main_x_.resize(static_cast<size_t>(B) * dim_);
    auto& proj = mtp_scratch_.seed_proj;
    proj.assign(static_cast<size_t>(B) * dim_, 0.0f);
    if (dense_backend_ != nullptr && main_proj_w_ != nullptr &&
        dense_backend_->matvec_batch(main_proj_w_, main_proj_s_, main_hidden_3d, in_dim, 0u,
                                     proj.data(), dim_, 0u, dim_, in_dim, 0u, B)) {
        // GPU dense path
    } else if (main_proj_q4_.valid()) {
        ds41_q4_64_matvec_batch(main_proj_q4_.q4.data(), main_proj_q4_.scales.data(),
                               main_hidden_3d, in_dim, 0u,
                               proj.data(), dim_, 0u, dim_, in_dim, 0u, B);
    } else if (main_proj_q8_.valid()) {
        ds41_q8_64_matvec_batch(main_proj_q8_.q8.data(), main_proj_q8_.scales.data(),
                               main_hidden_3d, in_dim, 0u,
                               proj.data(), dim_, 0u, dim_, in_dim, B);
    } else if (!ds41_tensor_matvec_batch(main_proj_w_, main_proj_s_, main_hidden_3d, in_dim, 0u,
                                         proj.data(), dim_, 0u, dim_, in_dim, 0u, B)) {
        if (err) *err = "dspark main_proj matvec failed";
        return false;
    }
    for (uint32_t b = 0u; b < B; ++b) {
        if (main_norm_f32_.size() == dim_) {
            ds41_rmsnorm_f32(proj.data() + static_cast<size_t>(b) * dim_, main_norm_f32_.data(),
                             main_x_.data() + static_cast<size_t>(b) * dim_, dim_, 1e-20f);
        } else if (!apply_norm_tv(proj.data() + static_cast<size_t>(b) * dim_,
                                  main_norm_,
                                  main_x_.data() + static_cast<size_t>(b) * dim_,
                                  dim_)) {
            if (err) *err = "dspark main_norm failed";
            return false;
        }
    }

    auto& kv_raw = mtp_scratch_.seed_kv_raw;
    auto& kv_rot = mtp_scratch_.seed_kv_rot;
    kv_raw.assign(static_cast<size_t>(B) * kv_dim_, 0.0f);
    kv_rot.assign(kv_dim_, 0.0f);
    float cbuf[32]{}, sbuf[32]{};
    const uint32_t nope_dim = kv_dim_ - rope_dim_;

    for (uint32_t l = 0u; l < cfg_.n_mtp_layers; ++l) {
        const auto& lw = mtp_layers_[l];
        if (dense_backend_ != nullptr && lw.wkv_w != nullptr &&
            dense_backend_->matvec_batch(lw.wkv_w, lw.wkv_s, main_x_.data(), dim_, 0u,
                                         kv_raw.data(), kv_dim_, 0u, kv_dim_, dim_, 0u, B)) {
            // GPU dense path
        } else if (lw.cpu_q8_ready && lw.wkv_q8.valid()) {
            ds41_q8_64_matvec_batch(lw.wkv_q8.q8.data(), lw.wkv_q8.scales.data(),
                                   main_x_.data(), dim_, 0u,
                                   kv_raw.data(), kv_dim_, 0u, kv_dim_, dim_, B);
        } else if (!ds41_tensor_matvec_batch(lw.wkv_w, lw.wkv_s, main_x_.data(), dim_, 0u,
                                             kv_raw.data(), kv_dim_, 0u, kv_dim_, dim_, 0u, B)) {
            if (err) *err = "dspark seed_kv wkv matvec failed";
            return false;
        }
        for (uint32_t b = 0u; b < B; ++b) {
            if (lw.kv_norm_f32.size() == kv_dim_) {
                ds41_rmsnorm_f32(kv_raw.data() + static_cast<size_t>(b) * kv_dim_,
                                 lw.kv_norm_f32.data(), kv_rot.data(), kv_dim_, 1e-20f);
            } else if (!apply_norm_tv(kv_raw.data() + static_cast<size_t>(b) * kv_dim_,
                                      lw.kv_norm,
                                      kv_rot.data(),
                                      kv_dim_)) {
                if (err) *err = "dspark seed_kv kv_norm failed";
                return false;
            }
            const uint32_t pos = start_pos + b;
            ds41_compute_rope_cs(rope_freqs_, rope_dim_, pos, cbuf, sbuf);
            ds41_apply_rope_cs(kv_rot.data() + nope_dim, cbuf, sbuf, rope_dim_, false);
            std::memcpy(win_kv_[l].data() + static_cast<size_t>(pos % kWinRingSlots) * kv_dim_,
                        kv_rot.data(),
                        kv_dim_ * sizeof(float));
        }
    }
    return true;
}

bool Ds41DSpark::run_mtp_layer(uint32_t lid,
                               uint32_t kv_last_pos,
                               uint32_t seq_start_pos,
                               float* x_stream,
                               float* pre_mix_io,
                               const std::vector<float>* extra_kv,
                               std::vector<float>* save_chain_kv,
                               std::string* err) {
    const auto& lw = mtp_layers_[lid];
    const bool use_q8 = lw.cpu_q8_ready;
    auto apply_n = [](const float* x, const Ds41TensorView* w, const std::vector<float>& fw, float* y, uint32_t d) -> bool {
        if (fw.size() == d) { ds41_rmsnorm_f32(x, fw.data(), y, d, 1e-20f); return true; }
        return apply_norm_tv(x, w, y, d);
    };
    const uint32_t B = cfg_.dspark_block_size;
    const uint32_t hc_mult = backbone_cfg_.hc_mult;
    const uint32_t inter = backbone_cfg_.moe_inter_dim;
    const uint32_t n_heads = lw.n_heads_val;
    const uint32_t head_dim = kv_dim_;
    const uint32_t q_lora_rank = lw.q_lora_rank_val;
    const uint32_t nope_dim = head_dim - rope_dim_;
    const uint32_t rope_pairs = rope_dim_ / 2u;
    const uint32_t group_in_dim = (lw.group_in_dim_val > 0u)
                                      ? lw.group_in_dim_val
                                      : ((n_heads * head_dim) / 8u);
    const uint32_t o_groups = std::max<uint32_t>(1u, (n_heads * head_dim) / group_in_dim);
    const uint32_t o_lora_rank = (lw.wo_a_out_rows_val > 0u)
                                     ? (lw.wo_a_out_rows_val / o_groups)
                                     : 1024u;
    const float attn_scale = 1.0f / std::sqrt(static_cast<float>(head_dim));

    auto& sc = mtp_scratch_;
    sc.attn_pre.resize(static_cast<size_t>(B) * hc_mult);
    sc.attn_post.resize(static_cast<size_t>(B) * hc_mult);
    sc.attn_comb.resize(static_cast<size_t>(B) * hc_mult * hc_mult);
    if (!ds41_hc_mixes(x_stream, lw.hc_attn_fn, lw.hc_attn_scale_f32.data(), lw.hc_attn_base_f32.data(),
                       dim_, B, sc.attn_pre.data(), sc.attn_post.data(), sc.attn_comb.data())) {
        if (err) *err = "dspark hc_attn_fn failed";
        return false;
    }

    sc.h_in.resize(static_cast<size_t>(B) * dim_);
    sc.h_norm.resize(static_cast<size_t>(B) * dim_);
    ds41_hc_pre(x_stream, pre_mix_io, dim_, B, sc.h_in.data());
    for (uint32_t b = 0u; b < B; ++b) {
        if (!apply_n(sc.h_in.data() + static_cast<size_t>(b) * dim_,
                     lw.attn_norm, lw.attn_norm_f32,
                     sc.h_norm.data() + static_cast<size_t>(b) * dim_, dim_)) {
            if (err) *err = "dspark attn_norm failed";
            return false;
        }
    }

    sc.cos_tbl.resize(static_cast<size_t>(B) * rope_pairs);
    sc.sin_tbl.resize(static_cast<size_t>(B) * rope_pairs);
    for (uint32_t b = 0u; b < B; ++b) {
        ds41_compute_rope_cs(rope_freqs_, rope_dim_, seq_start_pos + b,
                             sc.cos_tbl.data() + static_cast<size_t>(b) * rope_pairs,
                             sc.sin_tbl.data() + static_cast<size_t>(b) * rope_pairs);
    }

    sc.q_comp.resize(static_cast<size_t>(B) * q_lora_rank);
    sc.q_comp_norm.resize(static_cast<size_t>(B) * q_lora_rank);
    sc.q_all.resize(static_cast<size_t>(B) * n_heads * head_dim);
    sc.kv_raw.resize(static_cast<size_t>(B) * kv_dim_);
    draft_kv_tmp_.resize(static_cast<size_t>(B) * kv_dim_);

    if (dense_backend_ != nullptr && lw.wq_a_w != nullptr &&
        dense_backend_->qkv_proj(lw.wq_a_w, lw.wq_a_s, lw.q_norm,
                                 lw.wq_b_w, lw.wq_b_s, lw.wkv_w, lw.wkv_s,
                                 sc.h_norm.data(), B, dim_, q_lora_rank,
                                 n_heads * head_dim, kv_dim_,
                                 sc.q_all.data(), sc.kv_raw.data(), nullptr)) {
        // Fused on GPU: wq_a -> q_norm -> wq_b + wkv
    } else if (use_q8 && lw.wq_a_q8.valid() && lw.wkv_q8.valid()) {
        ds41_q8_64_dual_matvec_batch(lw.wq_a_q8.q8.data(), lw.wq_a_q8.scales.data(), q_lora_rank,
                                     sc.q_comp.data(), q_lora_rank,
                                     lw.wkv_q8.q8.data(), lw.wkv_q8.scales.data(), kv_dim_,
                                     sc.kv_raw.data(), kv_dim_,
                                     sc.h_norm.data(), dim_, dim_, B);
        for (uint32_t b = 0u; b < B; ++b) {
            if (!apply_n(sc.q_comp.data() + static_cast<size_t>(b) * q_lora_rank,
                         lw.q_norm, lw.q_norm_f32,
                         sc.q_comp_norm.data() + static_cast<size_t>(b) * q_lora_rank, q_lora_rank)) {
                if (err) *err = "dspark q_norm failed";
                return false;
            }
        }
        if (lw.wq_b_q4.valid()) {
            ds41_q4_64_matvec_batch(lw.wq_b_q4.q4.data(), lw.wq_b_q4.scales.data(),
                                   sc.q_comp_norm.data(), q_lora_rank, 0u,
                                   sc.q_all.data(), n_heads * head_dim, 0u, n_heads * head_dim, q_lora_rank, 0u, B);
        } else {
            ds41_q8_64_matvec_batch(lw.wq_b_q8.q8.data(), lw.wq_b_q8.scales.data(),
                                   sc.q_comp_norm.data(), q_lora_rank, 0u,
                                   sc.q_all.data(), n_heads * head_dim, 0u, n_heads * head_dim, q_lora_rank, B);
        }
    } else {
        if (!ds41_tensor_matvec_batch(lw.wq_a_w, lw.wq_a_s, sc.h_norm.data(), dim_, 0u,
                                      sc.q_comp.data(), q_lora_rank, 0u, q_lora_rank, dim_, 0u, B)) {
            if (err) *err = "dspark wq_a failed";
            return false;
        }
        for (uint32_t b = 0u; b < B; ++b) {
            if (!apply_n(sc.q_comp.data() + static_cast<size_t>(b) * q_lora_rank,
                         lw.q_norm, lw.q_norm_f32,
                         sc.q_comp_norm.data() + static_cast<size_t>(b) * q_lora_rank, q_lora_rank)) {
                if (err) *err = "dspark q_norm failed";
                return false;
            }
        }
        if (!ds41_tensor_matvec_batch(lw.wq_b_w, lw.wq_b_s, sc.q_comp_norm.data(), q_lora_rank, 0u,
                                      sc.q_all.data(), n_heads * head_dim, 0u, n_heads * head_dim, q_lora_rank, 0u, B) ||
            !ds41_tensor_matvec_batch(lw.wkv_w, lw.wkv_s, sc.h_norm.data(), dim_, 0u,
                                      sc.kv_raw.data(), kv_dim_, 0u, kv_dim_, dim_, 0u, B)) {
            if (err) *err = "dspark wq_b/wkv failed";
            return false;
        }
    }
    for (uint32_t b = 0u; b < B; ++b) {
        float* kvd = draft_kv_tmp_.data() + static_cast<size_t>(b) * kv_dim_;
        if (!apply_n(sc.kv_raw.data() + static_cast<size_t>(b) * kv_dim_, lw.kv_norm, lw.kv_norm_f32, kvd, kv_dim_)) {
            if (err) *err = "dspark kv_norm failed";
            return false;
        }
        ds41_apply_rope_cs(kvd + nope_dim,
                           sc.cos_tbl.data() + static_cast<size_t>(b) * rope_pairs,
                           sc.sin_tbl.data() + static_cast<size_t>(b) * rope_pairs,
                           rope_dim_, false);
    }

    const uint32_t w_start = (kv_last_pos + 1u > cfg_.sliding_window) ? (kv_last_pos + 1u - cfg_.sliding_window) : 0u;
    const uint32_t w_len = kv_last_pos - w_start + 1u;
    const uint32_t extra_slots = (extra_kv != nullptr) ? static_cast<uint32_t>(extra_kv->size() / kv_dim_) : 0u;
    if (save_chain_kv != nullptr) {
        const uint32_t keep_chain = std::min<uint32_t>(4u, B);
        save_chain_kv->resize(static_cast<size_t>(keep_chain) * kv_dim_);
        std::memcpy(save_chain_kv->data(), draft_kv_tmp_.data(), static_cast<size_t>(keep_chain) * kv_dim_ * sizeof(float));
    }
    sc.key_ptrs.clear();
    sc.key_ptrs.reserve(w_len + extra_slots + B);
    for (uint32_t ti = 0u; ti < w_len; ++ti) {
        const uint32_t p = w_start + ti;
        sc.key_ptrs.push_back(win_kv_[lid].data() + static_cast<size_t>(p % kWinRingSlots) * kv_dim_);
    }
    for (uint32_t ei = 0u; ei < extra_slots; ++ei) {
        sc.key_ptrs.push_back(extra_kv->data() + static_cast<size_t>(ei) * kv_dim_);
    }
    for (uint32_t b = 0u; b < B; ++b) {
        sc.key_ptrs.push_back(draft_kv_tmp_.data() + static_cast<size_t>(b) * kv_dim_);
    }
    const float* const* kp_arr = sc.key_ptrs.data();
    const size_t n_keys = sc.key_ptrs.size();

    sc.attn_ctx.resize(static_cast<size_t>(B) * n_heads * head_dim);
    const float* sink_ptr = lw.attn_sink_f32.data();
    if ((n_heads % 8u) == 0u) {
        const uint32_t n_hgroups = n_heads / 8u;
        const uint64_t total_bg = static_cast<uint64_t>(B) * n_hgroups;
#pragma omp parallel for schedule(dynamic, 1) if(total_bg >= 2)
        for (int64_t bg = 0; bg < static_cast<int64_t>(total_bg); ++bg) {
            const uint32_t b = static_cast<uint32_t>(bg) / n_hgroups;
            const uint32_t h0 = (static_cast<uint32_t>(bg) - b * n_hgroups) * 8u;
            float* q_base = sc.q_all.data() + (static_cast<size_t>(b) * n_heads + h0) * head_dim;
            float* o_base = sc.attn_ctx.data() + (static_cast<size_t>(b) * n_heads + h0) * head_dim;
            const float* cb = sc.cos_tbl.data() + static_cast<size_t>(b) * rope_pairs;
            const float* sb = sc.sin_tbl.data() + static_cast<size_t>(b) * rope_pairs;
            for (uint32_t i = 0u; i < 8u; ++i) {
                ds41_apply_rope_cs(q_base + static_cast<size_t>(i) * head_dim + nope_dim, cb, sb, rope_dim_, false);
            }

            float scores_stack[8u * 1024u];
            std::vector<float> scores_heap;
            float* scores = scores_stack;
            if (n_keys > 1024u) {
                scores_heap.resize(n_keys * 8u);
                scores = scores_heap.data();
            }
            float max_s[8];
            for (uint32_t i = 0u; i < 8u; ++i) {
                max_s[i] = sink_ptr[h0 + i];
            }
            for (size_t ki = 0u; ki < n_keys; ++ki) {
                float dots8[8];
                ds41_dot8_f32(q_base, head_dim, kp_arr[ki], head_dim, dots8);
                float* sc_dst = scores + ki * 8u;
                for (uint32_t i = 0u; i < 8u; ++i) {
                    const float vsc = dots8[i] * attn_scale;
                    sc_dst[i] = vsc;
                    if (vsc > max_s[i]) max_s[i] = vsc;
                }
            }

            uint32_t active_idx_stack[1024];
            uint8_t active_mask_stack[1024];
            std::vector<uint32_t> active_idx_heap;
            std::vector<uint8_t> active_mask_heap;
            uint32_t* active_idx = active_idx_stack;
            uint8_t* active_mask = active_mask_stack;
            if (n_keys > 1024u) {
                active_idx_heap.resize(n_keys);
                active_mask_heap.resize(n_keys);
                active_idx = active_idx_heap.data();
                active_mask = active_mask_heap.data();
            }
            float cutoff[8], denom[8];
            for (uint32_t i = 0u; i < 8u; ++i) {
                cutoff[i] = max_s[i] - 16.0f;
                const float sv = sink_ptr[h0 + i];
                denom[i] = (sv >= cutoff[i]) ? std::exp(sv - max_s[i]) : 0.0f;
            }
            size_t n_active = 0u;
            for (size_t ki = 0u; ki < n_keys; ++ki) {
                float* sc_row = scores + ki * 8u;
                uint8_t mask = 0u;
                for (uint32_t i = 0u; i < 8u; ++i) {
                    if (sc_row[i] >= cutoff[i]) {
                        const float e = std::exp(sc_row[i] - max_s[i]);
                        sc_row[i] = e;
                        denom[i] += e;
                        mask |= static_cast<uint8_t>(1u << i);
                    }
                }
                if (mask != 0u) {
                    active_idx[n_active] = static_cast<uint32_t>(ki);
                    active_mask[n_active] = mask;
                    ++n_active;
                }
            }
            float inv_d[8];
            for (uint32_t i = 0u; i < 8u; ++i) {
                inv_d[i] = (denom[i] > 0.0f) ? (1.0f / denom[i]) : 0.0f;
                std::fill_n(o_base + static_cast<size_t>(i) * head_dim, head_dim, 0.0f);
            }
            for (size_t ai = 0u; ai < n_active; ++ai) {
                const uint32_t ki = active_idx[ai];
                const uint8_t mask = active_mask[ai];
                const float* sc_row = scores + static_cast<size_t>(ki) * 8u;
                float alphas[8];
                for (uint32_t i = 0u; i < 8u; ++i) {
                    alphas[i] = (mask & (1u << i)) ? (sc_row[i] * inv_d[i]) : 0.0f;
                }
                ds41_axpy8_mask_f32(o_base, head_dim, kp_arr[ki], alphas, mask, head_dim);
            }
            for (uint32_t i = 0u; i < 8u; ++i) {
                ds41_apply_rope_cs(o_base + static_cast<size_t>(i) * head_dim + nope_dim, cb, sb, rope_dim_, true);
            }
        }
    } else {
        const uint64_t total_bh = static_cast<uint64_t>(B) * n_heads;
#pragma omp parallel for schedule(static) if(total_bh >= 8)
        for (int64_t bh = 0; bh < static_cast<int64_t>(total_bh); ++bh) {
            const uint32_t b = static_cast<uint32_t>(bh) / n_heads;
            const uint32_t h = static_cast<uint32_t>(bh) - b * n_heads;
            float* q_h = sc.q_all.data() + static_cast<size_t>(bh) * head_dim;
            float* o_h = sc.attn_ctx.data() + static_cast<size_t>(bh) * head_dim;
            const float* cb = sc.cos_tbl.data() + static_cast<size_t>(b) * rope_pairs;
            const float* sb = sc.sin_tbl.data() + static_cast<size_t>(b) * rope_pairs;
            ds41_apply_rope_cs(q_h + nope_dim, cb, sb, rope_dim_, false);

            float scores_stack[1024];
            std::vector<float> scores_heap;
            float* scores = scores_stack;
            if (n_keys > 1024u) {
                scores_heap.resize(n_keys);
                scores = scores_heap.data();
            }
            const float sink_val = sink_ptr[h];
            float max_s = sink_val;
            for (size_t ki = 0u; ki < n_keys; ++ki) {
                const float vsc = ds41_dot_f32(q_h, kp_arr[ki], head_dim) * attn_scale;
                scores[ki] = vsc;
                if (vsc > max_s) max_s = vsc;
            }
            uint32_t active_stack[1024];
            std::vector<uint32_t> active_heap;
            uint32_t* active_idx = active_stack;
            if (n_keys > 1024u) {
                active_heap.resize(n_keys);
                active_idx = active_heap.data();
            }
            const float cutoff = max_s - 16.0f;
            float denom = (sink_val >= cutoff) ? std::exp(sink_val - max_s) : 0.0f;
            size_t n_active = 0u;
            for (size_t ki = 0u; ki < n_keys; ++ki) {
                if (scores[ki] >= cutoff) {
                    const float e = std::exp(scores[ki] - max_s);
                    scores[ki] = e;
                    denom += e;
                    active_idx[n_active++] = static_cast<uint32_t>(ki);
                }
            }
            const float inv_d = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
            std::fill_n(o_h, head_dim, 0.0f);
            for (size_t ai = 0u; ai < n_active; ++ai) {
                const uint32_t ki = active_idx[ai];
                ds41_axpy_f32(o_h, kp_arr[ki], scores[ki] * inv_d, head_dim);
            }
            ds41_apply_rope_cs(o_h + nope_dim, cb, sb, rope_dim_, true);
        }
    }

    sc.o_lora.resize(static_cast<size_t>(B) * o_groups * o_lora_rank);
    sc.attn_out.resize(static_cast<size_t>(B) * dim_);
    if (dense_backend_ != nullptr && lw.wo_a_w != nullptr &&
        dense_backend_->o_proj(lw.wo_a_w, lw.wo_a_s, lw.wo_b_w, lw.wo_b_s,
                               sc.attn_ctx.data(), B, o_groups, group_in_dim,
                               o_lora_rank, dim_, sc.attn_out.data())) {
        // Fused on GPU: grouped wo_a -> wo_b
    } else {
        if (use_q8 && lw.wo_a_q4.valid() && (group_in_dim % 64u) == 0u) {
            ds41_q4_64_grouped_matvec_batch(lw.wo_a_q4.q4.data(), lw.wo_a_q4.scales.data(),
                                            sc.attn_ctx.data(), n_heads * head_dim, 0u, group_in_dim,
                                            sc.o_lora.data(), o_groups * o_lora_rank, 0u,
                                            o_lora_rank, o_groups, B);
        } else if (use_q8 && lw.wo_a_q8.valid() && (group_in_dim % 64u) == 0u) {
            ds41_q8_64_grouped_matvec_batch(lw.wo_a_q8.q8.data(), lw.wo_a_q8.scales.data(),
                                            sc.attn_ctx.data(), n_heads * head_dim, 0u, group_in_dim,
                                            sc.o_lora.data(), o_groups * o_lora_rank, 0u,
                                            o_lora_rank, o_groups, B);
        } else if (lw.wo_a_w && lw.wo_a_w->dtype == "F8_E4M3" && lw.wo_a_s && lw.wo_a_s->ptr &&
                   lw.wo_a_s->shape.size() >= 2u && static_cast<uint32_t>(lw.wo_a_w->shape[1]) == group_in_dim) {
            ds41_fp8_grouped_matvec_batch(lw.wo_a_w->ptr,
                                          lw.wo_a_s->ptr,
                                          static_cast<uint32_t>(lw.wo_a_s->shape[1]),
                                          sc.attn_ctx.data(),
                                          n_heads * head_dim,
                                          0u,
                                          group_in_dim,
                                          sc.o_lora.data(),
                                          o_groups * o_lora_rank,
                                          0u,
                                          o_lora_rank,
                                          o_groups,
                                          B);
        } else {
            for (uint32_t g = 0u; g < o_groups; ++g) {
                if (!ds41_tensor_matvec_batch(lw.wo_a_w, lw.wo_a_s,
                                              sc.attn_ctx.data(), n_heads * head_dim, g * group_in_dim,
                                              sc.o_lora.data(), o_groups * o_lora_rank, g * o_lora_rank,
                                              o_lora_rank, group_in_dim, g * o_lora_rank, B)) {
                    if (err) *err = "dspark wo_a failed";
                    return false;
                }
            }
        }
        if (use_q8 && lw.wo_b_q4.valid()) {
            ds41_q4_64_matvec_batch(lw.wo_b_q4.q4.data(), lw.wo_b_q4.scales.data(),
                                   sc.o_lora.data(), o_groups * o_lora_rank, 0u,
                                   sc.attn_out.data(), dim_, 0u, dim_, o_groups * o_lora_rank, 0u, B);
        } else if (use_q8 && lw.wo_b_q8.valid()) {
            ds41_q8_64_matvec_batch(lw.wo_b_q8.q8.data(), lw.wo_b_q8.scales.data(),
                                   sc.o_lora.data(), o_groups * o_lora_rank, 0u,
                                   sc.attn_out.data(), dim_, 0u, dim_, o_groups * o_lora_rank, B);
        } else if (!ds41_tensor_matvec_batch(lw.wo_b_w, lw.wo_b_s,
                                             sc.o_lora.data(), o_groups * o_lora_rank, 0u,
                                             sc.attn_out.data(), dim_, 0u, dim_, o_groups * o_lora_rank, 0u, B)) {
            if (err) *err = "dspark wo_b failed";
            return false;
        }
    }
    ds41_hc_post(x_stream, sc.attn_out.data(), sc.attn_comb.data(), sc.attn_post.data(), dim_, B);

    // FFN
    sc.ffn_pre.resize(static_cast<size_t>(B) * hc_mult);
    sc.ffn_post.resize(static_cast<size_t>(B) * hc_mult);
    sc.ffn_comb.resize(static_cast<size_t>(B) * hc_mult * hc_mult);
    if (!ds41_hc_mixes(x_stream, lw.hc_ffn_fn, lw.hc_ffn_scale_f32.data(), lw.hc_ffn_base_f32.data(),
                       dim_, B, sc.ffn_pre.data(), sc.ffn_post.data(), sc.ffn_comb.data())) {
        if (err) *err = "dspark hc_ffn_fn failed";
        return false;
    }
    ds41_hc_pre(x_stream, sc.attn_pre.data(), dim_, B, sc.h_in.data());
    for (uint32_t b = 0u; b < B; ++b) {
        if (!apply_n(sc.h_in.data() + static_cast<size_t>(b) * dim_,
                     lw.ffn_norm, lw.ffn_norm_f32,
                     sc.h_norm.data() + static_cast<size_t>(b) * dim_, dim_)) {
            if (err) *err = "dspark ffn_norm failed";
            return false;
        }
    }

    const uint32_t n_exp = lw.expert_layer->n_total_experts();
    const uint32_t topk = std::min<uint32_t>(cfg_.topk, n_exp);
    sc.gate_logits.resize(static_cast<size_t>(B) * n_exp);
    if (lw.gate_q8.valid()) {
        ds41_q8_64_matvec_batch(lw.gate_q8.q8.data(), lw.gate_q8.scales.data(),
                               sc.h_norm.data(), dim_, 0u,
                               sc.gate_logits.data(), n_exp, 0u, n_exp, dim_, B);
    } else if (dense_backend_ != nullptr && lw.gate_w != nullptr &&
        dense_backend_->matvec_batch(lw.gate_w, nullptr, sc.h_norm.data(), dim_, 0u,
                                     sc.gate_logits.data(), n_exp, 0u, n_exp, dim_, 0u, B)) {
        // GPU dense path
    } else if (!ds41_tensor_matvec_batch(lw.gate_w, nullptr, sc.h_norm.data(), dim_, 0u,
                                         sc.gate_logits.data(), n_exp, 0u, n_exp, dim_, 0u, B)) {
        if (err) *err = "dspark gate failed";
        return false;
    }
    const float* bias_ptr = lw.gate_bias_f32.empty() ? nullptr : lw.gate_bias_f32.data();
    sc.exp_ids.resize(static_cast<size_t>(B) * topk);
    sc.exp_wts.resize(static_cast<size_t>(B) * topk);
    for (uint32_t b = 0u; b < B; ++b) {
        ds41_router_topk(sc.gate_logits.data() + static_cast<size_t>(b) * n_exp,
                         bias_ptr, n_exp, topk, cfg_.routed_scaling_factor,
                         sc.exp_ids.data() + static_cast<size_t>(b) * topk,
                         sc.exp_wts.data() + static_cast<size_t>(b) * topk);
    }

    sc.ffn_out.assign(static_cast<size_t>(B) * dim_, 0.0f);
    bool moe_done = false;
    bool shared_done = false;
    if (moe_backend_ != nullptr) {
        if (lw.has_shared_experts &&
            moe_backend_->run_moe_with_shared(*lw.expert_layer,
                                              sc.h_norm.data(),
                                              sc.exp_ids.data(),
                                              sc.exp_wts.data(),
                                              B,
                                              topk,
                                              cfg_.swiglu_limit,
                                              1.0f,
                                              lw.shared_w1_w, lw.shared_w1_s,
                                              lw.shared_w3_w, lw.shared_w3_s,
                                              lw.shared_w2_w, lw.shared_w2_s,
                                              inter,
                                              sc.ffn_out.data(),
                                              &shared_done)) {
            moe_done = true;
        } else {
            moe_done = moe_backend_->run_moe(*lw.expert_layer,
                                             sc.h_norm.data(),
                                             sc.exp_ids.data(),
                                             sc.exp_wts.data(),
                                             B,
                                             topk,
                                             cfg_.swiglu_limit,
                                             1.0f,
                                             sc.ffn_out.data());
        }
    }
    if (!moe_done) {
        ds41_htq2_soa_moe_cpu(*lw.expert_layer,
                              sc.h_norm.data(),
                              sc.exp_ids.data(),
                              sc.exp_wts.data(),
                              B,
                              topk,
                              cfg_.swiglu_limit,
                              1.0f,
                              sc.ffn_out.data());
    }

    if (lw.has_shared_experts && !shared_done) {
        sc.sg.resize(static_cast<size_t>(B) * inter);
        sc.su.resize(static_cast<size_t>(B) * inter);
        sc.smid.resize(static_cast<size_t>(B) * inter);
        sc.sout.resize(static_cast<size_t>(B) * dim_);
        if (use_q8 && lw.shared_w1_q4.valid() && lw.shared_w3_q4.valid()) {
            ds41_q4_64_dual_matvec_batch(lw.shared_w1_q4.q4.data(), lw.shared_w1_q4.scales.data(), inter,
                                         sc.sg.data(), inter,
                                         lw.shared_w3_q4.q4.data(), lw.shared_w3_q4.scales.data(), inter,
                                         sc.su.data(), inter,
                                         sc.h_norm.data(), dim_, dim_, B);
        } else if (use_q8 && lw.shared_w1_q8.valid() && lw.shared_w3_q8.valid()) {
            ds41_q8_64_dual_matvec_batch(lw.shared_w1_q8.q8.data(), lw.shared_w1_q8.scales.data(), inter,
                                         sc.sg.data(), inter,
                                         lw.shared_w3_q8.q8.data(), lw.shared_w3_q8.scales.data(), inter,
                                         sc.su.data(), inter,
                                         sc.h_norm.data(), dim_, dim_, B);
        } else if (!ds41_tensor_matvec_batch(lw.shared_w1_w, lw.shared_w1_s, sc.h_norm.data(), dim_, 0u,
                                             sc.sg.data(), inter, 0u, inter, dim_, 0u, B) ||
                   !ds41_tensor_matvec_batch(lw.shared_w3_w, lw.shared_w3_s, sc.h_norm.data(), dim_, 0u,
                                             sc.su.data(), inter, 0u, inter, dim_, 0u, B)) {
            if (err) *err = "dspark shared w1/w3 failed";
            return false;
        }
        for (size_t i = 0u; i < sc.smid.size(); ++i) {
            sc.smid[i] = ds41_clamped_swiglu(sc.sg[i], sc.su[i], cfg_.swiglu_limit);
        }
        if (use_q8 && lw.shared_w2_q4.valid()) {
            ds41_q4_64_matvec_batch(lw.shared_w2_q4.q4.data(), lw.shared_w2_q4.scales.data(),
                                   sc.smid.data(), inter, 0u,
                                   sc.sout.data(), dim_, 0u, dim_, inter, 0u, B);
        } else if (use_q8 && lw.shared_w2_q8.valid()) {
            ds41_q8_64_matvec_batch(lw.shared_w2_q8.q8.data(), lw.shared_w2_q8.scales.data(),
                                   sc.smid.data(), inter, 0u,
                                   sc.sout.data(), dim_, 0u, dim_, inter, B);
        } else if (!ds41_tensor_matvec_batch(lw.shared_w2_w, lw.shared_w2_s, sc.smid.data(), inter, 0u,
                                             sc.sout.data(), dim_, 0u, dim_, inter, 0u, B)) {
            if (err) *err = "dspark shared w2 failed";
            return false;
        }
        for (size_t i = 0u; i < sc.ffn_out.size(); ++i) {
            sc.ffn_out[i] += sc.sout[i];
        }
    }

    ds41_hc_post(x_stream, sc.ffn_out.data(), sc.ffn_comb.data(), sc.ffn_post.data(), dim_, B);
    std::memcpy(pre_mix_io, sc.ffn_pre.data(), sc.ffn_pre.size() * sizeof(float));
    return true;
}

bool Ds41DSpark::draft_block_adaptive(uint32_t last_pos,
                                      const float* main_hidden_last_3d,
                                      uint32_t next_tok,
                                      const Ds41SampleParams& sp,
                                      uint64_t rng_seed,
                                      const std::vector<uint32_t>* recent_tokens,
                                      uint32_t max_verify_batch,
                                      uint32_t out_verify_batch[9],
                                      uint32_t& out_batch_len,
                                      std::vector<float>* out_q_probs,
                                      float* out_conf_4,
                                      std::string* err,
                                      bool kv_already_seeded) {
    if (!embed_ || !main_hidden_last_3d ||
        (!draft_head_w_ && !draft_head_q4_.valid() && draft_head_q8_.empty()) ||
        (!final_norm_ && final_norm_f32_.empty()) ||
        (!markov_embed_ && markov_embed_bf16_.empty() && markov_embed_f32_.empty()) ||
        (!markov_head_ && markov_q8_.empty())) {
        if (err) *err = "Ds41DSpark not initialized";
        return false;
    }

    if (!kv_already_seeded && !seed_kv(main_hidden_last_3d, 1u, last_pos, err)) {
        return false;
    }

    const uint32_t B_d = cfg_.dspark_block_size;
    const uint32_t n_draft = std::min<uint32_t>(cfg_.n_draft_tokens, 4u);
    const uint32_t hc_mult = backbone_cfg_.hc_mult;
    const uint32_t rank = cfg_.markov_rank;
    const bool need_q = (out_q_probs != nullptr && sp.temperature > 1e-5f);
    if (out_q_probs && !need_q) out_q_probs->clear();

    std::vector<uint32_t> local_recent;
    if (recent_tokens) {
        local_recent = *recent_tokens;
    }
    out_verify_batch[0] = next_tok;
    for (uint32_t i = 1u; i < 9u; ++i) out_verify_batch[i] = 0u;
    markov_emb_.resize(rank);
    if (!markov_q8_.empty()) {
        markov_bias_.resize(vocab_size_);
    } else {
        markov_bias_.assign(vocab_size_, 0.0f);
    }
    const bool fast_greedy = (sp.temperature <= 0.0f || sp.top_k == 1u);
    auto& q_row = draft_q_row_;
    auto& h_col = draft_h_col_;
    auto& h_norm = draft_h_norm_;
    h_col.resize(static_cast<size_t>(n_draft) * dim_);
    h_norm.resize(static_cast<size_t>(n_draft) * dim_);

    auto run_one_block = [&](uint32_t block_idx,
                             uint32_t seq_start_pos,
                             uint32_t anchor_tok,
                             uint32_t out_offset,
                             float& out_min_prob,
                             float out_step_probs[4]) -> bool {
        uint32_t draft_ids[8]{};
        draft_ids[0] = anchor_tok;
        for (uint32_t k = 1u; k < B_d; ++k) {
            draft_ids[k] = cfg_.noise_token_id;
        }
        if (!embed_->embed_tokens(draft_ids, B_d, dim_, hc_mult, draft_x_stream_, err)) {
            return false;
        }
        draft_pre_mix_.assign(static_cast<size_t>(B_d) * hc_mult, 0.0f);
        for (uint32_t b = 0u; b < B_d; ++b) {
            draft_pre_mix_[static_cast<size_t>(b) * hc_mult] = 1.0f;
        }
        for (uint32_t l = 0u; l < cfg_.n_mtp_layers; ++l) {
            const std::vector<float>* extra = (block_idx > 0u) ? &chain_kv_[l] : nullptr;
            std::vector<float>* save = (block_idx == 0u && max_verify_batch >= 9u) ? &chain_kv_[l] : nullptr;
            if (!run_mtp_layer(l, last_pos, seq_start_pos, draft_x_stream_.data(), draft_pre_mix_.data(),
                               extra, save, err)) {
                return false;
            }
        }

        std::fill(h_col.begin(), h_col.end(), 0.0f);
        for (uint32_t k = 0u; k < n_draft; ++k) {
            const float* pm = draft_pre_mix_.data() + static_cast<size_t>(k) * hc_mult;
            float* hb = h_col.data() + static_cast<size_t>(k) * dim_;
            const size_t xoff = static_cast<size_t>(k) * hc_mult * dim_;
            for (uint32_t s = 0u; s < hc_mult; ++s) {
                ds41_axpy_f32(hb, draft_x_stream_.data() + xoff + static_cast<size_t>(s) * dim_, pm[s], dim_);
            }
            if (final_norm_f32_.size() == dim_) {
                ds41_rmsnorm_f32(hb, final_norm_f32_.data(), h_norm.data() + static_cast<size_t>(k) * dim_, dim_, 1e-20f);
            } else if (!apply_norm_tv(hb, final_norm_, h_norm.data() + static_cast<size_t>(k) * dim_, dim_)) {
                if (err) *err = "dspark final_norm failed";
                return false;
            }
        }

        out_min_prob = 1.0f;
        for (uint32_t i = 0u; i < 4u; ++i) out_step_probs[i] = 0.0f;

        auto load_markov_emb = [&](uint32_t prev_tok_val) -> bool {
            const uint32_t cur_id = prev_tok_val % vocab_size_;
            if (!markov_embed_bf16_.empty()) {
                const uint16_t* row = markov_embed_bf16_.data() + static_cast<size_t>(cur_id) * rank;
                ds41_bf16_to_f32(row, markov_emb_.data(), rank);
                return true;
            }
            if (!markov_embed_f32_.empty()) {
                const float* row = markov_embed_f32_.data() + static_cast<size_t>(cur_id) * rank;
                std::memcpy(markov_emb_.data(), row, rank * sizeof(float));
                return true;
            }
            if (markov_embed_ && markov_embed_->dtype == "BF16") {
                const auto* row = reinterpret_cast<const uint16_t*>(markov_embed_->ptr) + static_cast<size_t>(cur_id) * rank;
                ds41_bf16_to_f32(row, markov_emb_.data(), rank);
                return true;
            }
            if (markov_embed_ && markov_embed_->dtype == "F32") {
                const auto* row = reinterpret_cast<const float*>(markov_embed_->ptr) + static_cast<size_t>(cur_id) * rank;
                std::memcpy(markov_emb_.data(), row, rank * sizeof(float));
                return true;
            }
            if (err) *err = "Unsupported markov_embed dtype";
            return false;
        };

        if (fast_greedy && sp.repeat_penalty <= 1.0f && !need_q && out_conf_4 == nullptr &&
            dense_backend_ != nullptr && draft_head_w_ != nullptr && !markov_q8_.empty() &&
            static_cast<size_t>(n_draft) * vocab_size_ <= 524288u &&
            dense_backend_->dspark_greedy_init(draft_head_w_, draft_head_s_,
                                               h_norm.data(), dim_, vocab_size_, dim_, n_draft)) {
            uint32_t prev_tok = anchor_tok;
            bool gpu_chain_ok = true;
            for (uint32_t k = 0u; k < n_draft; ++k) {
                if (!load_markov_emb(prev_tok)) return false;
                uint32_t sampled = 0u;
                float p = 0.0f;
                if (!dense_backend_->dspark_greedy_step(markov_q8_.data(), markov_q8_.size() * sizeof(int8_t),
                                                        markov_q8_scales_.data(), markov_q8_scales_.size() * sizeof(float),
                                                        markov_emb_.data(), rank, vocab_size_, k, 12.0f, sampled, p)) {
                    gpu_chain_ok = false;
                    break;
                }
                const uint32_t step_idx = out_offset + k + 1u;
                if (block_idx <= 1u && max_verify_batch >= 9u) {
                    if (sampled <= 2u) p = 0.0f;
                    out_step_probs[k] = p;
                    if (p < out_min_prob) out_min_prob = p;
                    if (block_idx == 0u) {
                        if ((k == 0u && (sampled <= 2u || p < 0.08f)) ||
                            (k == 1u && (sampled <= 2u || p < 0.12f)) ||
                            (k == 2u && (sampled <= 2u || p < 0.15f))) {
                            out_verify_batch[step_idx] = sampled;
                            break;
                        }
                    } else if (block_idx == 1u) {
                        if ((k == 0u && (sampled <= 2u || p < 0.40f)) ||
                            (k == 1u && (sampled <= 2u || p < 0.42f)) ||
                            (k == 2u && (sampled <= 2u || p < 0.45f))) {
                            out_verify_batch[step_idx] = sampled;
                            break;
                        }
                    }
                }
                out_verify_batch[step_idx] = sampled;
                prev_tok = sampled;
                local_recent.push_back(sampled);
                if (local_recent.size() > 256u) {
                    local_recent.erase(local_recent.begin());
                }
            }
            if (gpu_chain_ok) {
                return true;
            }
            out_min_prob = 1.0f;
            for (uint32_t i = 0u; i < 4u; ++i) out_step_probs[i] = 0.0f;
            if (recent_tokens) local_recent = *recent_tokens;
        }

        if ((dense_backend_ != nullptr && draft_head_w_ != nullptr) ||
            draft_head_q4_.valid() || !draft_head_q8_.empty()) {
            draft_logits_.resize(static_cast<size_t>(n_draft) * vocab_size_);
        } else {
            draft_logits_.assign(static_cast<size_t>(n_draft) * vocab_size_, 0.0f);
        }
        if (dense_backend_ != nullptr && draft_head_w_ != nullptr &&
            dense_backend_->matvec_batch(draft_head_w_, draft_head_s_,
                                         h_norm.data(), dim_, 0u,
                                         draft_logits_.data(), vocab_size_, 0u,
                                         vocab_size_, dim_, 0u, n_draft)) {
            // GPU dense path
        } else if (draft_head_q4_.valid()) {
            ds41_q4_64_matvec_batch(draft_head_q4_.q4.data(), draft_head_q4_.scales.data(),
                                   h_norm.data(), dim_, 0u,
                                   draft_logits_.data(), vocab_size_, 0u,
                                   vocab_size_, dim_, 0u, n_draft);
        } else if (!draft_head_q8_.empty()) {
            ds41_q8_64_matvec_batch(draft_head_q8_.data(), draft_head_q8_scales_.data(),
                                   h_norm.data(), dim_, 0u,
                                   draft_logits_.data(), vocab_size_, 0u,
                                   vocab_size_, dim_, n_draft);
        } else if (!ds41_tensor_matvec_batch(draft_head_w_, draft_head_s_,
                                             h_norm.data(), dim_, 0u,
                                             draft_logits_.data(), vocab_size_, 0u,
                                             vocab_size_, dim_, 0u, n_draft)) {
            if (err) *err = "dspark draft_head matvec failed";
            return false;
        }

        uint32_t prev_tok = anchor_tok;
        for (uint32_t k = 0u; k < n_draft; ++k) {
            if (!load_markov_emb(prev_tok)) return false;

            if (dense_backend_ != nullptr && !markov_q8_.empty() &&
                dense_backend_->q8_matvec_batch(markov_q8_.data(), markov_q8_.size() * sizeof(int8_t),
                                                markov_q8_scales_.data(), markov_q8_scales_.size() * sizeof(float),
                                                markov_emb_.data(), rank, 0u,
                                                markov_bias_.data(), vocab_size_, 0u,
                                                vocab_size_, rank, 1u)) {
                // GPU __dp4a path
            } else if (!markov_q8_.empty()) {
                ds41_q8_64_matvec_batch(markov_q8_.data(), markov_q8_scales_.data(),
                                       markov_emb_.data(), rank, 0u,
                                       markov_bias_.data(), vocab_size_, 0u,
                                       vocab_size_, rank, 1u);
            } else if (!ds41_tensor_matvec_batch(markov_head_, nullptr,
                                                 markov_emb_.data(), rank, 0u,
                                                 markov_bias_.data(), vocab_size_, 0u,
                                                 vocab_size_, rank, 0u, 1u)) {
                if (err) *err = "dspark markov_head matvec failed";
                return false;
            }

            float* row_logits = draft_logits_.data() + static_cast<size_t>(k) * vocab_size_;
            ds41_axpy_f32(row_logits, markov_bias_.data(), 1.0f, vocab_size_);

            uint32_t sampled = 0u;
            float sampled_logit = 0.0f;
            const uint32_t step_idx = out_offset + k + 1u;
            const uint64_t step_seed = rng_seed + 0x9E3779B97F4A7C15ull * static_cast<uint64_t>(step_idx);
            if (!Ds41LmHead::sample_from_logits(row_logits, vocab_size_, sp, step_seed, &local_recent,
                                                sampled, sampled_logit, need_q ? &q_row : nullptr)) {
                if (err) *err = "dspark sample_from_logits failed";
                return false;
            }
            if (need_q) {
                const size_t row_off = static_cast<size_t>(out_offset + k) * vocab_size_;
                if (out_q_probs->size() < row_off + vocab_size_) {
                    out_q_probs->resize(row_off + vocab_size_);
                }
                std::memcpy(out_q_probs->data() + row_off, q_row.data(), vocab_size_ * sizeof(float));
            }
            if (block_idx == 0u && out_conf_4 && conf_proj_f32_.size() == static_cast<size_t>(dim_) + rank) {
                const float c0 = ds41_dot_f32(conf_proj_f32_.data(), h_col.data() + static_cast<size_t>(k) * dim_, dim_);
                const float c1 = ds41_dot_f32(conf_proj_f32_.data() + dim_, markov_emb_.data(), rank);
                out_conf_4[k] = c0 + c1;
            }
            if (block_idx <= 1u && max_verify_batch >= 9u) {
                float p = 0.0f;
                if (sampled <= 2u) {
                    p = 0.0f;
                } else if (need_q) {
                    p = q_row[sampled];
                } else {
                    float max_l = sampled_logit;
                    if (!fast_greedy) {
                        uint32_t dummy_idx = 0u;
                        ds41_argmax_f32(row_logits, vocab_size_, dummy_idx, max_l);
                    }
                    p = ds41_softmax_prob_cutoff_f32(row_logits, vocab_size_, sampled, max_l, 12.0f);
                }
                out_step_probs[k] = p;
                if (p < out_min_prob) out_min_prob = p;
                if (!need_q && out_conf_4 == nullptr) {
                    if (block_idx == 0u) {
                        if ((k == 0u && (sampled <= 2u || p < 0.08f)) ||
                            (k == 1u && (sampled <= 2u || p < 0.12f)) ||
                            (k == 2u && (sampled <= 2u || p < 0.15f))) {
                            out_verify_batch[step_idx] = sampled;
                            break;
                        }
                    } else if (block_idx == 1u) {
                        if ((k == 0u && (sampled <= 2u || p < 0.40f)) ||
                            (k == 1u && (sampled <= 2u || p < 0.42f)) ||
                            (k == 2u && (sampled <= 2u || p < 0.45f))) {
                            out_verify_batch[step_idx] = sampled;
                            break;
                        }
                    }
                }
            }
            out_verify_batch[step_idx] = sampled;
            prev_tok = sampled;
            local_recent.push_back(sampled);
            if (local_recent.size() > 256u) {
                local_recent.erase(local_recent.begin());
            }
        }
        return true;
    };

    float min_p1 = 0.0f;
    float sp0[4]{};
    if (!run_one_block(0u, last_pos + 1u, next_tok, 0u, min_p1, sp0)) {
        return false;
    }
    if (max_verify_batch < 9u) {
        out_batch_len = 5u;
        return true;
    }

    uint32_t eff_len = 2u;
    if (out_verify_batch[1] > 2u && sp0[0] >= 0.08f) {
        eff_len = 3u;
        if (out_verify_batch[2] > 2u && sp0[1] >= 0.12f) {
            eff_len = 4u;
            if (out_verify_batch[3] > 2u && sp0[2] >= 0.15f) {
                eff_len = 5u;
            }
        }
    }

    const float cum_p0 = sp0[0] * sp0[1] * sp0[2] * sp0[3];
    if (eff_len == 5u && cum_p0 >= 0.36f && min_p1 >= 0.44f &&
        out_verify_batch[1] > 2u && out_verify_batch[2] > 2u &&
        out_verify_batch[3] > 2u && out_verify_batch[4] > 2u) {
        float min_p2 = 0.0f;
        float sp1[4]{};
        if (!run_one_block(1u, last_pos + 5u, out_verify_batch[4], 4u, min_p2, sp1)) {
            return false;
        }
        if (out_verify_batch[5] > 2u && sp1[0] >= 0.40f) {
            eff_len = 6u;
            if (out_verify_batch[6] > 2u && sp1[1] >= 0.42f) {
                eff_len = 7u;
                if (out_verify_batch[7] > 2u && sp1[2] >= 0.45f) {
                    eff_len = 8u;
                    if (out_verify_batch[8] > 2u && sp1[3] >= 0.48f) {
                        eff_len = 9u;
                    }
                }
            }
        }
    }
    if (need_q && out_q_probs->size() > static_cast<size_t>(eff_len - 1u) * vocab_size_) {
        out_q_probs->resize(static_cast<size_t>(eff_len - 1u) * vocab_size_);
    }
    out_batch_len = eff_len;
    return true;
}

bool Ds41DSpark::draft_block(uint32_t last_pos,
                             const float* main_hidden_last_3d,
                             uint32_t next_tok,
                             const Ds41SampleParams& sp,
                             uint64_t rng_seed,
                             const std::vector<uint32_t>* recent_tokens,
                             uint32_t out_verify_batch[5],
                             std::vector<float>* out_q_probs_4v,
                             float* out_conf_4,
                             std::string* err) {
    uint32_t tmp9[9]{};
    uint32_t len = 0u;
    if (!draft_block_adaptive(last_pos, main_hidden_last_3d, next_tok, sp, rng_seed, recent_tokens,
                              5u, tmp9, len, out_q_probs_4v, out_conf_4, err)) {
        return false;
    }
    std::memcpy(out_verify_batch, tmp9, 5u * sizeof(uint32_t));
    return true;
}

} // namespace strix::ds41
