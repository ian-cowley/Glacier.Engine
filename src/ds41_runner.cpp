#include "strix/ds41_runner.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <limits>
#include <numeric>

namespace fs = std::filesystem;

namespace strix::ds41 {

namespace {

double elapsed_ms(std::chrono::steady_clock::time_point t0,
                  std::chrono::steady_clock::time_point t1) noexcept {
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

const Ds41TensorView* lookup_layer_tensor(const Ds41SafetensorsFile& f,
                                          uint32_t layer_idx,
                                          const char* short_name) {
    if (const auto* tv = f.find(short_name)) return tv;
    char buf[192];
    std::snprintf(buf, sizeof(buf), "model.layers.%u.%s", layer_idx, short_name);
    if (const auto* tv = f.find(buf)) return tv;
    std::snprintf(buf, sizeof(buf), "layers.%u.%s", layer_idx, short_name);
    return f.find(buf);
}

bool apply_norm_view(const float* x, const Ds41TensorView* w, float* y, uint32_t dim, float eps = 1e-20f) {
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

bool tensor_to_f32_vec(const Ds41TensorView* tv, std::vector<float>& out) {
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

bool Ds41EngramProj::load(uint32_t layer_idx, const std::string& model_dir, std::string* err) {
    layer_id = layer_idx;
    wkv_q8 = {};
    qk_prod_f32.clear();
    char fname[96];
    std::snprintf(fname, sizeof(fname), "engram_l%02u_proj.safetensors", layer_idx);
    const fs::path path = fs::path(model_dir) / "core" / fname;
    proj_file = std::make_unique<Ds41SafetensorsFile>();
    if (!proj_file->open(path.string(), err)) {
        return false;
    }
    k_weight = lookup_layer_tensor(*proj_file, layer_idx, "engram.k_weight");
    q_weight = lookup_layer_tensor(*proj_file, layer_idx, "engram.q_weight");
    wkv_w = lookup_layer_tensor(*proj_file, layer_idx, "engram.wkv.weight");
    wkv_s = lookup_layer_tensor(*proj_file, layer_idx, "engram.wkv.scale");
    if (!k_weight || !q_weight || !wkv_w) {
        if (err) *err = "Missing required engram tensors in " + path.string();
        return false;
    }

    std::vector<float> qw, kw;
    if (!tensor_to_f32_vec(q_weight, qw) || !tensor_to_f32_vec(k_weight, kw) ||
        qw.size() != kw.size() || qw.empty()) {
        if (err) *err = "Unsupported engram q_weight/k_weight tensor in " + path.string();
        return false;
    }
    qk_prod_f32.resize(qw.size());
    for (size_t i = 0u; i < qw.size(); ++i) {
        qk_prod_f32[i] = qw[i] * kw[i];
    }

    if (wkv_w->shape.size() == 2u && wkv_w->shape[0] > 0 && wkv_w->shape[1] > 0 &&
        (wkv_w->shape[1] % 64) == 0) {
        if (ds41_q8_64_quantize_matrix(wkv_w, wkv_q8.q8, wkv_q8.scales, wkv_s)) {
            wkv_q8.rows = static_cast<uint32_t>(wkv_w->shape[0]);
            wkv_q8.cols = static_cast<uint32_t>(wkv_w->shape[1]);
        }
    }
    return true;
}

bool Ds41EngramProj::project_kv(const float* engram_embeds,
                                uint32_t B,
                                std::vector<float>& out_kv,
                                std::string* err) const {
    if (!engram_embeds || B == 0u) {
        out_kv.clear();
        return true;
    }
    if (!wkv_w || wkv_w->shape.size() != 2u) {
        if (err) *err = "Ds41EngramProj wkv not loaded";
        return false;
    }
    const uint32_t in_dim = static_cast<uint32_t>(wkv_w->shape[1]);
    const uint32_t out_dim = static_cast<uint32_t>(wkv_w->shape[0]);
    out_kv.assign(static_cast<size_t>(B) * out_dim, 0.0f);
    if (wkv_q8.valid() && wkv_q8.rows == out_dim && wkv_q8.cols == in_dim) {
        ds41_q8_64_matvec_batch(wkv_q8.q8.data(), wkv_q8.scales.data(),
                               engram_embeds, in_dim, 0u,
                               out_kv.data(), out_dim, 0u,
                               out_dim, in_dim, B);
        return true;
    }
    if (!ds41_tensor_matvec_batch(wkv_w, wkv_s, engram_embeds, in_dim, 0u,
                                  out_kv.data(), out_dim, 0u, out_dim, in_dim, 0u, B)) {
        if (err) *err = "engram wkv matvec failed";
        return false;
    }
    return true;
}

bool Ds41EngramProj::apply_projected(float* x_stream,
                                     const float* kv,
                                     uint32_t B,
                                     uint32_t dim,
                                     uint32_t hc_mult,
                                     std::string* err) const {
    if (!kv || B == 0u) return true;
    if (!wkv_w || wkv_w->shape.size() != 2u) {
        if (err) *err = "Ds41EngramProj not loaded";
        return false;
    }
    const uint32_t out_dim = static_cast<uint32_t>(wkv_w->shape[0]);
    if (out_dim != (hc_mult + 1u) * dim) {
        if (err) *err = "Unexpected engram wkv output shape";
        return false;
    }

    const size_t qk_need = static_cast<size_t>(hc_mult) * dim;
    std::vector<float> qk_fallback;
    const float* qk_ptr = nullptr;
    if (qk_prod_f32.size() == qk_need) {
        qk_ptr = qk_prod_f32.data();
    } else {
        std::vector<float> qw, kw;
        if (!tensor_to_f32_vec(q_weight, qw) || !tensor_to_f32_vec(k_weight, kw) ||
            qw.size() != qk_need || kw.size() != qk_need) {
            if (err) *err = "Unsupported engram q_weight/k_weight tensor";
            return false;
        }
        qk_fallback.resize(qk_need);
        for (size_t i = 0u; i < qk_need; ++i) qk_fallback[i] = qw[i] * kw[i];
        qk_ptr = qk_fallback.data();
    }

    constexpr float kEps = 1e-20f;
    constexpr float kClampVal = 1e-6f;
    const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(dim));

    for (uint32_t b = 0; b < B; ++b) {
        const float* kv_tok = kv + static_cast<size_t>(b) * out_dim;
        const float* val = kv_tok + static_cast<size_t>(hc_mult) * dim;
        for (uint32_t s = 0; s < hc_mult; ++s) {
            float* hs = x_stream + (static_cast<size_t>(b) * hc_mult + s) * dim;
            const float* ks = kv_tok + static_cast<size_t>(s) * dim;
            const float* qk_s = qk_ptr + static_cast<size_t>(s) * dim;

            double hh = 0.0, kk = 0.0, dot = 0.0;
            for (uint32_t d = 0; d < dim; ++d) {
                const float hv = hs[d];
                const float kv_val = ks[d];
                hh += static_cast<double>(hv) * hv;
                kk += static_cast<double>(kv_val) * kv_val;
                dot += static_cast<double>(hv) * qk_s[d] * kv_val;
            }
            const float rstd_h = 1.0f / std::sqrt(static_cast<float>(hh / dim) + kEps);
            const float rstd_k = 1.0f / std::sqrt(static_cast<float>(kk / dim) + kEps);
            const float scaled = static_cast<float>(dot) * rstd_h * rstd_k * inv_sqrt_d;
            const float mag = std::sqrt(std::fmax(std::fabs(scaled), kClampVal));
            const float signed_sqrt = std::copysign(mag, scaled);
            const float gate = 1.0f / (1.0f + std::exp(-signed_sqrt));
            for (uint32_t d = 0; d < dim; ++d) {
                hs[d] += gate * val[d];
            }
        }
    }
    return true;
}

bool Ds41EngramProj::apply(float* x_stream,
                           const float* engram_embeds,
                           uint32_t B,
                           uint32_t dim,
                           uint32_t hc_mult,
                           std::string* err) const {
    if (!engram_embeds || B == 0u) return true;
    if (!k_weight || !q_weight || !wkv_w) {
        if (err) *err = "Ds41EngramProj not loaded";
        return false;
    }
    const uint32_t out_dim = static_cast<uint32_t>(wkv_w->shape[0]);
    if (out_dim != (hc_mult + 1u) * dim) {
        if (err) *err = "Unexpected engram wkv output shape";
        return false;
    }
    std::vector<float> kv;
    return project_kv(engram_embeds, B, kv, err) &&
           apply_projected(x_stream, kv.data(), B, dim, hc_mult, err);
}

bool Ds41LayerWeights::load(uint32_t layer_idx, const std::string& model_dir, std::string* err) {
    layer_id = layer_idx;
    char dense_name[96];
    char hot_name[96];
    char cold_name[96];
    std::snprintf(dense_name, sizeof(dense_name), "layer_%02u_dense_fp8.safetensors", layer_idx);
    std::snprintf(hot_name, sizeof(hot_name), "layer_%02u_hot.strixe", layer_idx);
    std::snprintf(cold_name, sizeof(cold_name), "layer_%02u_cold.strixe", layer_idx);

    const fs::path base(model_dir);
    dense_file = std::make_unique<Ds41SafetensorsFile>();
    if (!dense_file->open((base / dense_name).string(), err)) {
        return false;
    }
    expert_layer = std::make_unique<Ds41ExpertLayer>();
    const fs::path cold_p = base / cold_name;
    const std::string cold_str = fs::exists(cold_p) ? cold_p.string() : std::string();
    if (!expert_layer->open((base / hot_name).string(), cold_str, err)) {
        return false;
    }

    auto req = [&](const char* name, const Ds41TensorView*& dst) -> bool {
        dst = lookup_layer_tensor(*dense_file, layer_idx, name);
        if (!dst) {
            if (err) *err = std::string("Missing dense tensor: ") + name;
            return false;
        }
        return true;
    };

    if (!req("attn_norm.weight", attn_norm) ||
        !req("ffn_norm.weight", ffn_norm) ||
        !req("hc_attn_fn", hc_attn_fn) ||
        !req("hc_attn_base", hc_attn_base) ||
        !req("hc_attn_scale", hc_attn_scale) ||
        !req("hc_ffn_fn", hc_ffn_fn) ||
        !req("hc_ffn_base", hc_ffn_base) ||
        !req("hc_ffn_scale", hc_ffn_scale) ||
        !req("attn.attn_sink", attn_sink) ||
        !req("attn.wq_a.weight", wq_a_w) ||
        !req("attn.q_norm.weight", q_norm) ||
        !req("attn.wq_b.weight", wq_b_w) ||
        !req("attn.wkv.weight", wkv_w) ||
        !req("attn.kv_norm.weight", kv_norm) ||
        !req("attn.wo_a.weight", wo_a_w) ||
        !req("attn.wo_b.weight", wo_b_w) ||
        !req("ffn.gate.weight", gate_w)) {
        return false;
    }

    wq_a_s = lookup_layer_tensor(*dense_file, layer_idx, "attn.wq_a.scale");
    wq_b_s = lookup_layer_tensor(*dense_file, layer_idx, "attn.wq_b.scale");
    wkv_s  = lookup_layer_tensor(*dense_file, layer_idx, "attn.wkv.scale");
    wo_a_s = lookup_layer_tensor(*dense_file, layer_idx, "attn.wo_a.scale");
    wo_b_s = lookup_layer_tensor(*dense_file, layer_idx, "attn.wo_b.scale");
    gate_bias = lookup_layer_tensor(*dense_file, layer_idx, "ffn.gate.bias");

    // Optional sparse global Compressor & Indexer
    comp_norm = lookup_layer_tensor(*dense_file, layer_idx, "attn.compressor.norm.weight");
    comp_wkv_w = lookup_layer_tensor(*dense_file, layer_idx, "attn.compressor.wkv.weight");
    comp_wkv_s = lookup_layer_tensor(*dense_file, layer_idx, "attn.compressor.wkv.scale");
    comp_wgate_w = lookup_layer_tensor(*dense_file, layer_idx, "attn.compressor.wgate.weight");
    comp_wgate_s = lookup_layer_tensor(*dense_file, layer_idx, "attn.compressor.wgate.scale");
    has_compressor = (comp_norm != nullptr && comp_wkv_w != nullptr);

    idx_wq_b_w = lookup_layer_tensor(*dense_file, layer_idx, "attn.indexer.wq_b.weight");
    idx_wq_b_s = lookup_layer_tensor(*dense_file, layer_idx, "attn.indexer.wq_b.scale");
    idx_weights_proj = lookup_layer_tensor(*dense_file, layer_idx, "attn.indexer.weights_proj.weight");
    idx_wk = lookup_layer_tensor(*dense_file, layer_idx, "attn.indexer.wk.weight");
    idx_k_norm = lookup_layer_tensor(*dense_file, layer_idx, "attn.indexer.k_norm.weight");
    has_indexer = (idx_wq_b_w != nullptr && idx_weights_proj != nullptr);

    shared_w1_w = lookup_layer_tensor(*dense_file, layer_idx, "ffn.shared_experts.w1.weight");
    shared_w2_w = lookup_layer_tensor(*dense_file, layer_idx, "ffn.shared_experts.w2.weight");
    shared_w3_w = lookup_layer_tensor(*dense_file, layer_idx, "ffn.shared_experts.w3.weight");
    shared_w1_s = lookup_layer_tensor(*dense_file, layer_idx, "ffn.shared_experts.w1.scale");
    shared_w2_s = lookup_layer_tensor(*dense_file, layer_idx, "ffn.shared_experts.w2.scale");
    shared_w3_s = lookup_layer_tensor(*dense_file, layer_idx, "ffn.shared_experts.w3.scale");
    has_shared_experts = (shared_w1_w != nullptr && shared_w2_w != nullptr && shared_w3_w != nullptr);

    if (!tensor_to_f32_vec(hc_attn_scale, hc_attn_scale_f32) ||
        !tensor_to_f32_vec(hc_attn_base, hc_attn_base_f32) ||
        !tensor_to_f32_vec(hc_ffn_scale, hc_ffn_scale_f32) ||
        !tensor_to_f32_vec(hc_ffn_base, hc_ffn_base_f32) ||
        !tensor_to_f32_vec(attn_sink, attn_sink_f32)) {
        if (err) *err = "Unsupported HC or sink tensor dtype";
        return false;
    }
    if (gate_bias) {
        if (!tensor_to_f32_vec(gate_bias, gate_bias_f32)) {
            if (err) *err = "Unsupported gate.bias dtype";
            return false;
        }
    } else if (expert_layer && expert_layer->gate_bias()) {
        gate_bias_f32.assign(expert_layer->gate_bias(), expert_layer->gate_bias() + expert_layer->n_total_experts());
    } else {
        gate_bias_f32.clear();
    }

    n_heads_val = (attn_sink && !attn_sink->shape.empty())
        ? static_cast<uint32_t>(attn_sink->shape[0]) : 64u;
    q_lora_rank_val = (wq_a_w && !wq_a_w->shape.empty())
        ? static_cast<uint32_t>(wq_a_w->shape[0]) : 1280u;
    group_in_dim_val = (wo_a_w && wo_a_w->shape.size() >= 2u && wo_a_w->shape[1] > 0)
        ? static_cast<uint32_t>(wo_a_w->shape[1]) : 4096u;
    wo_a_out_rows_val = (wo_a_w && !wo_a_w->shape.empty())
        ? static_cast<uint32_t>(wo_a_w->shape[0]) : 8192u;
    cpu_q8_ready = false;
    cpu_q4_ready = false;
    gpu_q4_ready = false;

    return true;
}

namespace {

bool quant_q4_tv(const Ds41TensorView* w, const Ds41TensorView* s, Ds41Q4Matrix& dst) {
    if (!w || !w->ptr || w->shape.size() != 2u) return false;
    const uint32_t r = static_cast<uint32_t>(w->shape[0]);
    const uint32_t c = static_cast<uint32_t>(w->shape[1]);
    if (r == 0u || c == 0u || (c % 64u) != 0u) return false;
    if (!ds41_q4_64_quantize_matrix(w, dst.q4, dst.scales, s)) return false;
    dst.rows = r;
    dst.cols = c;
    dst.sync_views();
    return true;
}

bool prepare_big_q4_set(Ds41LayerWeights& lw, bool redirect_views) {
    if (!quant_q4_tv(lw.wq_b_w, lw.wq_b_s, lw.wq_b_q4) ||
        !quant_q4_tv(lw.wo_a_w, lw.wo_a_s, lw.wo_a_q4) ||
        !quant_q4_tv(lw.wo_b_w, lw.wo_b_s, lw.wo_b_q4)) {
        lw.wq_b_q4 = {}; lw.wo_a_q4 = {}; lw.wo_b_q4 = {};
        return false;
    }
    if (lw.has_shared_experts) {
        if (!quant_q4_tv(lw.shared_w1_w, lw.shared_w1_s, lw.shared_w1_q4) ||
            !quant_q4_tv(lw.shared_w2_w, lw.shared_w2_s, lw.shared_w2_q4) ||
            !quant_q4_tv(lw.shared_w3_w, lw.shared_w3_s, lw.shared_w3_q4)) {
            lw.wq_b_q4 = {}; lw.wo_a_q4 = {}; lw.wo_b_q4 = {};
            lw.shared_w1_q4 = {}; lw.shared_w2_q4 = {}; lw.shared_w3_q4 = {};
            return false;
        }
    }
    if (redirect_views) {
        lw.wq_b_w = &lw.wq_b_q4.w_view; lw.wq_b_s = &lw.wq_b_q4.s_view;
        lw.wo_a_w = &lw.wo_a_q4.w_view; lw.wo_a_s = &lw.wo_a_q4.s_view;
        lw.wo_b_w = &lw.wo_b_q4.w_view; lw.wo_b_s = &lw.wo_b_q4.s_view;
        if (lw.has_shared_experts) {
            lw.shared_w1_w = &lw.shared_w1_q4.w_view; lw.shared_w1_s = &lw.shared_w1_q4.s_view;
            lw.shared_w2_w = &lw.shared_w2_q4.w_view; lw.shared_w2_s = &lw.shared_w2_q4.s_view;
            lw.shared_w3_w = &lw.shared_w3_q4.w_view; lw.shared_w3_s = &lw.shared_w3_q4.s_view;
        }
    }
    return true;
}

} // namespace

bool Ds41LayerWeights::prepare_gpu_q4_big_dense() {
    if (!dense_file) return gpu_q4_ready;
    if (!prepare_big_q4_set(*this, true)) return false;
    auto clone_view = [&](const Ds41TensorView*& tv) {
        if (!tv || !tv->ptr || tv->nbytes == 0u) return;
        gpu_owned_tensors.emplace_back();
        OwnedTensor& ot = gpu_owned_tensors.back();
        ot.buf.resize(tv->nbytes);
        std::memcpy(ot.buf.data(), tv->ptr, tv->nbytes);
        ot.view = *tv;
        ot.view.ptr = ot.buf.data();
        tv = &ot.view;
    };
    auto clone_f32_norm = [&](const Ds41TensorView*& tv, std::vector<float>& dst) {
        if (tv && tensor_to_f32_vec(tv, dst)) {
            tv = nullptr;
        } else {
            dst.clear();
            clone_view(tv);
        }
    };
    auto quant_tiny_q8 = [&](const Ds41TensorView*& w, Ds41Q8Matrix& dst) {
        if (w && w->shape.size() == 2u && (static_cast<uint32_t>(w->shape[1]) % 64u) == 0u &&
            ds41_q8_64_quantize_matrix(w, dst.q8, dst.scales)) {
            dst.rows = static_cast<uint32_t>(w->shape[0]);
            dst.cols = static_cast<uint32_t>(w->shape[1]);
            w = nullptr;
        } else {
            dst = {};
            clone_view(w);
        }
    };
    clone_f32_norm(attn_norm, attn_norm_f32);
    clone_f32_norm(ffn_norm, ffn_norm_f32);
    clone_view(hc_attn_fn);
    clone_view(hc_ffn_fn);
    clone_view(q_norm);
    clone_view(wq_a_w);
    clone_view(wq_a_s);
    clone_f32_norm(kv_norm, kv_norm_f32);
    clone_view(wkv_w);
    clone_view(wkv_s);
    quant_tiny_q8(gate_w, gate_q8);
    if (has_compressor) {
        clone_f32_norm(comp_norm, comp_norm_f32);
        clone_view(comp_wkv_w);
        clone_view(comp_wkv_s);
        clone_view(comp_wgate_w);
        clone_view(comp_wgate_s);
    }
    if (has_indexer) {
        clone_view(idx_wq_b_w);
        clone_view(idx_wq_b_s);
        quant_tiny_q8(idx_weights_proj, idx_weights_proj_q8);
        clone_view(idx_wk);
        clone_f32_norm(idx_k_norm, idx_k_norm_f32);
    }
    hc_attn_base = nullptr; hc_attn_scale = nullptr;
    hc_ffn_base = nullptr; hc_ffn_scale = nullptr;
    attn_sink = nullptr;
    gate_bias = nullptr;
    dense_file->close();
    dense_file.reset();
    gpu_q4_ready = true;
    return true;
}

bool Ds41LayerWeights::prepare_cpu_q8_64(bool use_q4_big) {
    if (cpu_q8_ready && (!use_q4_big || cpu_q4_ready)) return true;
    if (!dense_file) return false;

    auto rollback_partial = [&]() {
        wq_a_q8 = {}; wq_b_q8 = {}; wkv_q8 = {}; wo_a_q8 = {}; wo_b_q8 = {}; gate_q8 = {};
        shared_w1_q8 = {}; shared_w2_q8 = {}; shared_w3_q8 = {};
        comp_wkv_q8 = {}; comp_wgate_q8 = {};
        idx_wq_b_q8 = {}; idx_weights_proj_q8 = {}; idx_wk_q8 = {};
        wq_b_q4 = {}; wo_a_q4 = {}; wo_b_q4 = {};
        shared_w1_q4 = {}; shared_w2_q4 = {}; shared_w3_q4 = {};
        cpu_q4_ready = false;
        attn_norm_f32.clear(); ffn_norm_f32.clear(); q_norm_f32.clear();
        kv_norm_f32.clear(); comp_norm_f32.clear(); idx_k_norm_f32.clear();
        hc_attn_fn_buf.clear(); hc_ffn_fn_buf.clear();
        hc_attn_fn_owned = {}; hc_ffn_fn_owned = {};
    };

    auto quant_mat = [](const Ds41TensorView* w, const Ds41TensorView* s, Ds41Q8Matrix& dst) -> bool {
        if (!w || !w->ptr || w->shape.size() != 2u) return false;
        const uint32_t r = static_cast<uint32_t>(w->shape[0]);
        const uint32_t c = static_cast<uint32_t>(w->shape[1]);
        if (r == 0u || c == 0u || (c % 64u) != 0u) return false;
        if (!ds41_q8_64_quantize_matrix(w, dst.q8, dst.scales, s)) return false;
        dst.rows = r;
        dst.cols = c;
        return true;
    };

    auto copy_tv_buf = [](const Ds41TensorView* tv, std::vector<uint8_t>& buf, Ds41TensorView& owned) -> bool {
        if (!tv || !tv->ptr || tv->nbytes == 0u) return false;
        buf.resize(tv->nbytes);
        std::memcpy(buf.data(), tv->ptr, tv->nbytes);
        owned = *tv;
        owned.ptr = buf.data();
        return true;
    };

    bool q_big_ok = false;
    if (use_q4_big) {
        q_big_ok = prepare_big_q4_set(*this, false);
    } else {
        q_big_ok = quant_mat(wq_b_w, wq_b_s, wq_b_q8) &&
                   quant_mat(wo_a_w, wo_a_s, wo_a_q8) &&
                   quant_mat(wo_b_w, wo_b_s, wo_b_q8);
        if (q_big_ok && has_shared_experts) {
            q_big_ok = quant_mat(shared_w1_w, shared_w1_s, shared_w1_q8) &&
                       quant_mat(shared_w2_w, shared_w2_s, shared_w2_q8) &&
                       quant_mat(shared_w3_w, shared_w3_s, shared_w3_q8);
        }
    }

    if (!q_big_ok ||
        !quant_mat(wq_a_w, wq_a_s, wq_a_q8) ||
        !quant_mat(wkv_w, wkv_s, wkv_q8) ||
        !quant_mat(gate_w, nullptr, gate_q8) ||
        !tensor_to_f32_vec(attn_norm, attn_norm_f32) ||
        !tensor_to_f32_vec(ffn_norm, ffn_norm_f32) ||
        !tensor_to_f32_vec(q_norm, q_norm_f32) ||
        !tensor_to_f32_vec(kv_norm, kv_norm_f32) ||
        !copy_tv_buf(hc_attn_fn, hc_attn_fn_buf, hc_attn_fn_owned) ||
        !copy_tv_buf(hc_ffn_fn, hc_ffn_fn_buf, hc_ffn_fn_owned)) {
        rollback_partial();
        return false;
    }

    if (has_compressor) {
        if (!tensor_to_f32_vec(comp_norm, comp_norm_f32) ||
            !quant_mat(comp_wkv_w, comp_wkv_s, comp_wkv_q8)) {
            rollback_partial();
            return false;
        }
        if (comp_wgate_w && !quant_mat(comp_wgate_w, comp_wgate_s, comp_wgate_q8)) {
            rollback_partial();
            return false;
        }
    }

    if (has_indexer) {
        if (!quant_mat(idx_wq_b_w, idx_wq_b_s, idx_wq_b_q8) ||
            !quant_mat(idx_weights_proj, nullptr, idx_weights_proj_q8)) {
            rollback_partial();
            return false;
        }
        if (idx_wk && !quant_mat(idx_wk, nullptr, idx_wk_q8)) {
            rollback_partial();
            return false;
        }
        if (idx_k_norm && !tensor_to_f32_vec(idx_k_norm, idx_k_norm_f32)) {
            rollback_partial();
            return false;
        }
    }

    hc_attn_fn = &hc_attn_fn_owned;
    hc_ffn_fn = &hc_ffn_fn_owned;

    attn_norm = nullptr; ffn_norm = nullptr;
    hc_attn_base = nullptr; hc_attn_scale = nullptr;
    hc_ffn_base = nullptr; hc_ffn_scale = nullptr;
    attn_sink = nullptr;
    q_norm = nullptr; wq_a_w = nullptr; wq_a_s = nullptr;
    wq_b_w = nullptr; wq_b_s = nullptr;
    kv_norm = nullptr; wkv_w = nullptr; wkv_s = nullptr;
    wo_a_w = nullptr; wo_a_s = nullptr; wo_b_w = nullptr; wo_b_s = nullptr;
    comp_norm = nullptr; comp_wkv_w = nullptr; comp_wkv_s = nullptr;
    comp_wgate_w = nullptr; comp_wgate_s = nullptr;
    idx_wq_b_w = nullptr; idx_wq_b_s = nullptr;
    idx_weights_proj = nullptr; idx_k_norm = nullptr; idx_wk = nullptr;
    gate_w = nullptr; gate_bias = nullptr;
    shared_w1_w = nullptr; shared_w1_s = nullptr;
    shared_w2_w = nullptr; shared_w2_s = nullptr;
    shared_w3_w = nullptr; shared_w3_s = nullptr;

    dense_file->close();
    dense_file.reset();
    cpu_q8_ready = true;
    cpu_q4_ready = use_q4_big;
    return true;
}

Ds41LayerRunner::Ds41LayerRunner(const Ds41Config& cfg) : cfg_(cfg) {
    reset_cache();
}

bool Ds41LayerRunner::init(uint32_t layer_idx, const std::string& model_dir, std::string* err) {
    if (!weights_.load(layer_idx, model_dir, err)) {
        return false;
    }
    const uint32_t ratio = cfg_.compress_ratio_for(layer_idx);
    const bool uses_compress = (ratio > 0u);
    const float rope_theta = uses_compress ? cfg_.compress_rope_theta : cfg_.rope_theta;
    const uint32_t yarn_orig = uses_compress ? cfg_.original_seq_len : 0u;
    const uint32_t rdim = std::min<uint32_t>(64u, cfg_.kv_head_dim / 2u);
    ds41_precompute_rope_freqs(rdim, rope_theta, yarn_orig, cfg_.rope_factor, cfg_.beta_fast, cfg_.beta_slow, rope_freqs_);
    reset_cache();
    return true;
}

bool Ds41LayerRunner::prepare_cpu_q8_64(bool use_q4_big) {
    if (dense_backend_ != nullptr) return false;
    return weights_.prepare_cpu_q8_64(use_q4_big);
}

bool Ds41LayerRunner::prepare_gpu_q4_big_dense() {
    return weights_.prepare_gpu_q4_big_dense();
}

bool Ds41LayerRunner::run_dense_matvec(const Ds41TensorView* weight,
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
                                       uint32_t B) const {
    if (dense_backend_ != nullptr &&
        dense_backend_->matvec_batch(weight, scale, x, x_stride, x_col_offset,
                                     y, y_stride, y_col_offset, rows, cols, w_row_offset, B)) {
        return true;
    }
    return ds41_tensor_matvec_batch(weight, scale, x, x_stride, x_col_offset,
                                    y, y_stride, y_col_offset, rows, cols, w_row_offset, B);
}

void Ds41SharedAttnState::rollback_remote_l20(uint32_t keep_pos, uint32_t kv_dim, uint32_t idx_dim) {
    const size_t keep_kv = static_cast<size_t>(keep_pos) * kv_dim;
    const size_t keep_ix = static_cast<size_t>(keep_pos) * idx_dim;
    if (remote_compress_kv.size() > keep_kv) remote_compress_kv.resize(keep_kv);
    if (remote_index_k.size() > keep_ix) remote_index_k.resize(keep_ix);
    active_compress_len = keep_pos;
    active_compress_kv = remote_compress_kv.empty() ? nullptr : &remote_compress_kv;
    active_index_k = remote_index_k.empty() ? nullptr : &remote_index_k;
    active_topk_idxs.clear();
    active_topk_stride = 0u;
    active_candidates.clear();
    active_candidates_stride = 0u;
}

namespace {

constexpr uint32_t kSkv2Magic = 0x534B5632u; // "SKV2"

} // namespace

bool Ds41SharedAttnState::apply_l20_state(const uint8_t* blob, size_t len, uint32_t kv_dim, uint32_t idx_dim) {
    if (!blob) return false;
    if (len >= 32u) {
        uint32_t magic = 0u;
        std::memcpy(&magic, blob, sizeof(uint32_t));
        if (magic == kSkv2Magic) {
            uint32_t hdr[8]{};
            std::memcpy(hdr, blob, 32u);
            const uint32_t slot_start = hdr[1];
            const uint32_t n_slots = hdr[2];
            const uint32_t has_index_k = hdr[3];
            const uint32_t cand_stride = hdr[4];
            const uint32_t cand_B = hdr[5];
            const uint32_t topk_stride = hdr[6];
            const uint32_t topk_B = hdr[7];

            const size_t ckv_f32_bytes = static_cast<size_t>(n_slots) * kv_dim * sizeof(float);
            const size_t ik_f32_bytes = (has_index_k != 0u) ? (static_cast<size_t>(n_slots) * idx_dim * sizeof(float)) : 0u;
            const size_t cand_row_bytes = (static_cast<size_t>(cand_stride) + 7u) / 8u;
            const size_t cand_bytes = static_cast<size_t>(cand_B) * cand_row_bytes;
            const size_t topk_bytes = static_cast<size_t>(topk_B) * topk_stride * sizeof(int32_t);
            if (len != 32u + ckv_f32_bytes + ik_f32_bytes + cand_bytes + topk_bytes) {
                return false;
            }

            const size_t needed_slots = static_cast<size_t>(slot_start) + n_slots;
            const uint8_t* p = blob + 32u;
            if (needed_slots == 0u) {
                remote_compress_kv.clear();
                remote_index_k.clear();
                active_compress_kv = nullptr;
                active_index_k = nullptr;
                active_compress_len = 0u;
                p += ckv_f32_bytes + ik_f32_bytes;
            } else {
                if (remote_compress_kv.size() < needed_slots * kv_dim) {
                    remote_compress_kv.resize(needed_slots * kv_dim, 0.0f);
                }
                if (n_slots > 0u) {
                    std::memcpy(remote_compress_kv.data() + static_cast<size_t>(slot_start) * kv_dim, p, ckv_f32_bytes);
                    p += ckv_f32_bytes;
                }
                active_compress_kv = &remote_compress_kv;
                active_compress_len = static_cast<uint32_t>(needed_slots);

                if (has_index_k != 0u) {
                    if (remote_index_k.size() < needed_slots * idx_dim) {
                        remote_index_k.resize(needed_slots * idx_dim, 0.0f);
                    }
                    if (n_slots > 0u) {
                        std::memcpy(remote_index_k.data() + static_cast<size_t>(slot_start) * idx_dim, p, ik_f32_bytes);
                        p += ik_f32_bytes;
                    }
                    active_index_k = &remote_index_k;
                } else {
                    active_index_k = nullptr;
                }
            }

            if (cand_stride > 0u && cand_B > 0u) {
                active_candidates_stride = cand_stride;
                active_candidates.assign(static_cast<size_t>(cand_B) * cand_stride, 0u);
                for (uint32_t b = 0; b < cand_B; ++b) {
                    const uint8_t* src_row = p + static_cast<size_t>(b) * cand_row_bytes;
                    uint8_t* dst_row = active_candidates.data() + static_cast<size_t>(b) * cand_stride;
                    for (uint32_t c = 0; c < cand_stride; ++c) {
                        if ((src_row[c >> 3] >> (c & 7u)) & 1u) {
                            dst_row[c] = 1u;
                        }
                    }
                }
                p += cand_bytes;
            } else {
                active_candidates.clear();
                active_candidates_stride = 0u;
            }

            if (topk_stride > 0u && topk_B > 0u) {
                active_topk_stride = topk_stride;
                active_topk_idxs.resize(static_cast<size_t>(topk_B) * topk_stride);
                std::memcpy(active_topk_idxs.data(), p, topk_bytes);
            } else {
                active_topk_idxs.clear();
                active_topk_stride = 0u;
            }
            return true;
        }
    }

    if (len < 16u) return false;
    uint32_t hdr[4]{};
    std::memcpy(hdr, blob, 16u);
    const uint32_t slot_start = hdr[0];
    const uint32_t n_slots = hdr[1];
    const uint32_t cand_stride = hdr[2];
    const uint32_t cand_B = hdr[3];

    const size_t ckv_bf16_bytes = static_cast<size_t>(n_slots) * kv_dim * sizeof(uint16_t);
    const size_t ik_bf16_bytes = static_cast<size_t>(n_slots) * idx_dim * sizeof(uint16_t);
    const size_t cand_row_bytes = (static_cast<size_t>(cand_stride) + 7u) / 8u;
    const size_t cand_bytes = static_cast<size_t>(cand_B) * cand_row_bytes;
    if (len != 16u + ckv_bf16_bytes + ik_bf16_bytes + cand_bytes) {
        return false;
    }

    const size_t needed_slots = static_cast<size_t>(slot_start) + n_slots;
    if (remote_compress_kv.size() < needed_slots * kv_dim) {
        remote_compress_kv.resize(needed_slots * kv_dim, 0.0f);
    }
    if (remote_index_k.size() < needed_slots * idx_dim) {
        remote_index_k.resize(needed_slots * idx_dim, 0.0f);
    }

    const uint8_t* p = blob + 16u;
    if (n_slots > 0u) {
        ds41_bf16_to_f32(reinterpret_cast<const uint16_t*>(p),
                         remote_compress_kv.data() + static_cast<size_t>(slot_start) * kv_dim,
                         static_cast<size_t>(n_slots) * kv_dim);
        p += ckv_bf16_bytes;
        ds41_bf16_to_f32(reinterpret_cast<const uint16_t*>(p),
                         remote_index_k.data() + static_cast<size_t>(slot_start) * idx_dim,
                         static_cast<size_t>(n_slots) * idx_dim);
        p += ik_bf16_bytes;
    }

    active_compress_kv = remote_compress_kv.empty() ? nullptr : &remote_compress_kv;
    active_index_k = remote_index_k.empty() ? nullptr : &remote_index_k;
    active_compress_len = static_cast<uint32_t>(needed_slots);

    active_candidates_stride = cand_stride;
    active_candidates.assign(static_cast<size_t>(cand_B) * cand_stride, 0u);
    for (uint32_t b = 0; b < cand_B; ++b) {
        const uint8_t* src_row = p + static_cast<size_t>(b) * cand_row_bytes;
        uint8_t* dst_row = active_candidates.data() + static_cast<size_t>(b) * cand_stride;
        for (uint32_t c = 0; c < cand_stride; ++c) {
            if ((src_row[c >> 3] >> (c & 7u)) & 1u) {
                dst_row[c] = 1u;
            }
        }
    }
    return true;
}

void Ds41LayerRunner::reset_cache() {
    cache_pos_ = 0u;
    win_kv_.assign(static_cast<size_t>(kWinRingSlots) * cfg_.kv_head_dim, 0.0f);
    compress_kv_.clear();
    index_k_.clear();
    const uint32_t ratio = std::max<uint32_t>(1u, cfg_.compress_ratio_for(weights_.layer_id));
    comp_kv_state_.assign(static_cast<size_t>(ratio) * cfg_.kv_head_dim, 0.0f);
    comp_score_state_.assign(static_cast<size_t>(ratio) * cfg_.kv_head_dim, -std::numeric_limits<float>::infinity());
    if (ratio > 1u && cfg_.is_kv_source(weights_.layer_id)) {
        comp_kv_ring_.assign(static_cast<size_t>(kWinRingSlots) * cfg_.kv_head_dim, 0.0f);
        comp_score_ring_.assign(static_cast<size_t>(kWinRingSlots) * cfg_.kv_head_dim, -std::numeric_limits<float>::infinity());
    } else {
        comp_kv_ring_.clear();
        comp_score_ring_.clear();
    }
}

void Ds41LayerRunner::rollback_cache(uint32_t keep_pos) {
    if (keep_pos == 0u) {
        reset_cache();
        return;
    }
    cache_pos_ = std::min(cache_pos_, keep_pos);
    const uint32_t ratio = cfg_.compress_ratio_for(weights_.layer_id);
    if (ratio > 0u) {
        const uint32_t keep_slots = keep_pos / ratio;
        const size_t kv_sz = static_cast<size_t>(keep_slots) * cfg_.kv_head_dim;
        const size_t ik_sz = static_cast<size_t>(keep_slots) * cfg_.index_head_dim;
        if (compress_kv_.size() > kv_sz) compress_kv_.resize(kv_sz);
        if (index_k_.size() > ik_sz) index_k_.resize(ik_sz);
        if (ratio > 1u) {
            std::fill(comp_kv_state_.begin(), comp_kv_state_.end(), 0.0f);
            std::fill(comp_score_state_.begin(), comp_score_state_.end(), -std::numeric_limits<float>::infinity());
            const uint32_t rem = keep_pos % ratio;
            if (rem > 0u && !comp_kv_ring_.empty() && !comp_score_ring_.empty()) {
                for (uint32_t r = 0u; r < rem; ++r) {
                    const uint32_t src_pos = (keep_pos - rem) + r;
                    const size_t ring_off = static_cast<size_t>(src_pos % kWinRingSlots) * cfg_.kv_head_dim;
                    const size_t st_off = static_cast<size_t>(r) * cfg_.kv_head_dim;
                    std::memcpy(comp_kv_state_.data() + st_off, comp_kv_ring_.data() + ring_off, cfg_.kv_head_dim * sizeof(float));
                    std::memcpy(comp_score_state_.data() + st_off, comp_score_ring_.data() + ring_off, cfg_.kv_head_dim * sizeof(float));
                }
            }
        }
    }
}

bool Ds41LayerRunner::pack_l20_state(uint32_t start_pos,
                                     uint32_t B,
                                     const Ds41SharedAttnState& shared,
                                     std::vector<uint8_t>& out_blob) const {
    if (weights_.layer_id != cfg_.candidate_source_layer) return false;
    const size_t end_slots = static_cast<size_t>(start_pos) + B;
    if (compress_kv_.size() < end_slots * cfg_.kv_head_dim ||
        index_k_.size() < end_slots * cfg_.index_head_dim) {
        return false;
    }

    const uint32_t cand_stride = shared.active_candidates_stride;
    const uint32_t cand_B = (cand_stride > 0u && shared.active_candidates.size() >= static_cast<size_t>(B) * cand_stride)
        ? B : 0u;
    const size_t ckv_bf16_bytes = static_cast<size_t>(B) * cfg_.kv_head_dim * sizeof(uint16_t);
    const size_t ik_bf16_bytes = static_cast<size_t>(B) * cfg_.index_head_dim * sizeof(uint16_t);
    const size_t cand_row_bytes = (static_cast<size_t>(cand_stride) + 7u) / 8u;
    const size_t cand_bytes = static_cast<size_t>(cand_B) * cand_row_bytes;

    out_blob.assign(16u + ckv_bf16_bytes + ik_bf16_bytes + cand_bytes, 0u);
    uint32_t hdr[4] = {start_pos, B, cand_stride, cand_B};
    std::memcpy(out_blob.data(), hdr, 16u);

    uint8_t* p = out_blob.data() + 16u;
    if (B > 0u) {
        ds41_f32_to_bf16(compress_kv_.data() + static_cast<size_t>(start_pos) * cfg_.kv_head_dim,
                         reinterpret_cast<uint16_t*>(p),
                         static_cast<size_t>(B) * cfg_.kv_head_dim);
        p += ckv_bf16_bytes;
        ds41_f32_to_bf16(index_k_.data() + static_cast<size_t>(start_pos) * cfg_.index_head_dim,
                         reinterpret_cast<uint16_t*>(p),
                         static_cast<size_t>(B) * cfg_.index_head_dim);
        p += ik_bf16_bytes;
    }

    for (uint32_t b = 0; b < cand_B; ++b) {
        const uint8_t* src_row = shared.active_candidates.data() + static_cast<size_t>(b) * cand_stride;
        uint8_t* dst_row = p + static_cast<size_t>(b) * cand_row_bytes;
        for (uint32_t c = 0; c < cand_stride; ++c) {
            if (src_row[c]) {
                dst_row[c >> 3] |= static_cast<uint8_t>(1u << (c & 7u));
            }
        }
    }
    return true;
}

bool Ds41LayerRunner::pack_shared_kv_state(uint32_t start_pos,
                                           uint32_t B,
                                           const Ds41SharedAttnState& shared,
                                           bool include_index_and_cand,
                                           bool include_topk,
                                           std::vector<uint8_t>& out_blob) const {
    const uint32_t ratio = cfg_.compress_ratio_for(weights_.layer_id);
    if (ratio == 0u || !cfg_.is_kv_source(weights_.layer_id)) return false;

    const uint32_t slot_start = start_pos / ratio;
    const uint32_t end_slots = (start_pos + B) / ratio;
    const uint32_t n_slots = (end_slots > slot_start) ? (end_slots - slot_start) : 0u;
    if (n_slots > 0u) {
        if (compress_kv_.size() < static_cast<size_t>(end_slots) * cfg_.kv_head_dim) return false;
        if (include_index_and_cand && index_k_.size() < static_cast<size_t>(end_slots) * cfg_.index_head_dim) {
            return false;
        }
    }

    const uint32_t cand_stride = include_index_and_cand ? shared.active_candidates_stride : 0u;
    const uint32_t cand_B = (cand_stride > 0u &&
                             shared.active_candidates.size() >= static_cast<size_t>(B) * cand_stride)
        ? B : 0u;
    const uint32_t topk_stride = include_topk ? shared.active_topk_stride : 0u;
    const uint32_t topk_B = (topk_stride > 0u &&
                             shared.active_topk_idxs.size() >= static_cast<size_t>(B) * topk_stride)
        ? B : 0u;

    const size_t ckv_f32_bytes = static_cast<size_t>(n_slots) * cfg_.kv_head_dim * sizeof(float);
    const size_t ik_f32_bytes = include_index_and_cand
        ? (static_cast<size_t>(n_slots) * cfg_.index_head_dim * sizeof(float)) : 0u;
    const size_t cand_row_bytes = (static_cast<size_t>(cand_stride) + 7u) / 8u;
    const size_t cand_bytes = static_cast<size_t>(cand_B) * cand_row_bytes;
    const size_t topk_bytes = static_cast<size_t>(topk_B) * topk_stride * sizeof(int32_t);

    out_blob.assign(32u + ckv_f32_bytes + ik_f32_bytes + cand_bytes + topk_bytes, 0u);
    const uint32_t hdr[8] = {
        kSkv2Magic,
        slot_start,
        n_slots,
        include_index_and_cand ? 1u : 0u,
        cand_stride,
        cand_B,
        topk_stride,
        topk_B
    };
    std::memcpy(out_blob.data(), hdr, 32u);

    uint8_t* p = out_blob.data() + 32u;
    if (n_slots > 0u) {
        std::memcpy(p, compress_kv_.data() + static_cast<size_t>(slot_start) * cfg_.kv_head_dim, ckv_f32_bytes);
        p += ckv_f32_bytes;
        if (include_index_and_cand) {
            std::memcpy(p, index_k_.data() + static_cast<size_t>(slot_start) * cfg_.index_head_dim, ik_f32_bytes);
            p += ik_f32_bytes;
        }
    }
    for (uint32_t b = 0u; b < cand_B; ++b) {
        const uint8_t* src_row = shared.active_candidates.data() + static_cast<size_t>(b) * cand_stride;
        uint8_t* dst_row = p + static_cast<size_t>(b) * cand_row_bytes;
        for (uint32_t c = 0u; c < cand_stride; ++c) {
            if (src_row[c]) dst_row[c >> 3] |= static_cast<uint8_t>(1u << (c & 7u));
        }
    }
    p += cand_bytes;
    if (topk_B > 0u) {
        std::memcpy(p, shared.active_topk_idxs.data(), topk_bytes);
    }
    return true;
}

void Ds41LayerRunner::select_candidate_blocks(const float* logits,
                                              uint32_t width,
                                              uint32_t compress_len,
                                              uint32_t topk_blocks,
                                              uint32_t block_size,
                                              uint8_t* out_keep) {
    std::fill_n(out_keep, width, static_cast<uint8_t>(0u));
    if (width == 0u || compress_len == 0u || topk_blocks == 0u || block_size == 0u) return;

    const uint32_t num_blocks = (width + block_size - 1u) / block_size;
    const uint32_t last_blk = (compress_len - 1u) / block_size;
    std::vector<float> blk_max(num_blocks, -std::numeric_limits<float>::infinity());
    for (uint32_t blk = 0; blk < num_blocks; ++blk) {
        if (blk == last_blk) {
            blk_max[blk] = std::numeric_limits<float>::infinity();
            continue;
        }
        const uint32_t beg = blk * block_size;
        const uint32_t end = std::min<uint32_t>(width, beg + block_size);
        float mx = -std::numeric_limits<float>::infinity();
        for (uint32_t p = beg; p < end; ++p) {
            if (logits[p] > mx) mx = logits[p];
        }
        blk_max[blk] = mx;
    }

    std::vector<uint32_t> order(num_blocks);
    std::iota(order.begin(), order.end(), 0u);
    const uint32_t k = std::min<uint32_t>(topk_blocks, num_blocks);
    std::partial_sort(order.begin(), order.begin() + k, order.end(),
                      [&](uint32_t a, uint32_t b) { return blk_max[a] > blk_max[b]; });
    for (uint32_t i = 0; i < k; ++i) {
        const uint32_t blk = order[i];
        if (!std::isfinite(blk_max[blk]) && blk_max[blk] < 0.0f) continue; // -inf
        const uint32_t beg = blk * block_size;
        const uint32_t end = std::min<uint32_t>(width, beg + block_size);
        for (uint32_t p = beg; p < end; ++p) out_keep[p] = 1u;
    }
}

bool Ds41LayerRunner::forward(float* x_stream,
                              uint32_t B,
                              uint32_t start_pos,
                              Ds41StepStats* stats,
                              std::string* err,
                              float* pre_mix_io,
                              Ds41SharedAttnState* shared_attn) {
    if ((!weights_.dense_file && !weights_.cpu_q8_ready && !weights_.gpu_q4_ready) || !weights_.expert_layer) {
        if (err) *err = "Ds41LayerRunner not initialized";
        return false;
    }
    if (B == 0u) return true;
    if (start_pos == 0u) {
        reset_cache();
    } else if (start_pos < cache_pos_) {
        rollback_cache(start_pos);
        if (shared_attn) {
            if (weights_.layer_id == cfg_.candidate_source_layer) {
                const uint32_t r20 = std::max<uint32_t>(1u, cfg_.compress_ratio_for(weights_.layer_id));
                shared_attn->active_compress_len = start_pos / r20;
            }
            if (weights_.layer_id > cfg_.candidate_source_layer &&
                (!shared_attn->remote_compress_kv.empty() || !shared_attn->remote_index_k.empty())) {
                shared_attn->rollback_remote_l20(start_pos, cfg_.kv_head_dim, cfg_.index_head_dim);
            }
        }
    }

    const auto t_total0 = std::chrono::steady_clock::now();
    Ds41StepStats local_stats{};

    const bool use_cpu_q8 = (dense_backend_ == nullptr && weights_.cpu_q8_ready);
    auto apply_norm_cached = [](const float* x, const Ds41TensorView* w, const std::vector<float>& f32_w,
                                float* y, uint32_t dim, float eps = 1e-20f) -> bool {
        if (f32_w.size() == dim) {
            ds41_rmsnorm_f32(x, f32_w.data(), y, dim, eps);
            return true;
        }
        return apply_norm_view(x, w, y, dim, eps);
    };
    auto run_lin = [&](const Ds41TensorView* weight,
                       const Ds41TensorView* scale,
                       const Ds41Q8Matrix& q8m,
                       const float* x,
                       uint32_t x_stride,
                       uint32_t x_col_offset,
                       float* y,
                       uint32_t y_stride,
                       uint32_t y_col_offset,
                       uint32_t rows,
                       uint32_t cols,
                       uint32_t w_row_offset,
                       uint32_t batch_b) -> bool {
        if (q8m.valid() && w_row_offset == 0u && (use_cpu_q8 || weight == nullptr || rows <= 384u)) {
            ds41_q8_64_matvec_batch(q8m.q8.data(), q8m.scales.data(),
                                   x, x_stride, x_col_offset,
                                   y, y_stride, y_col_offset, rows, cols, batch_b);
            return true;
        }
        return run_dense_matvec(weight, scale, x, x_stride, x_col_offset,
                                y, y_stride, y_col_offset, rows, cols, w_row_offset, batch_b);
    };
    auto run_lin4 = [&](const Ds41TensorView* weight,
                        const Ds41TensorView* scale,
                        const Ds41Q4Matrix& q4m,
                        const Ds41Q8Matrix& q8m,
                        const float* x,
                        uint32_t x_stride,
                        uint32_t x_col_offset,
                        float* y,
                        uint32_t y_stride,
                        uint32_t y_col_offset,
                        uint32_t rows,
                        uint32_t cols,
                        uint32_t w_row_offset,
                        uint32_t batch_b) -> bool {
        if (use_cpu_q8 && q4m.valid()) {
            ds41_q4_64_matvec_batch(q4m.q4.data(), q4m.scales.data(),
                                   x, x_stride, x_col_offset,
                                   y, y_stride, y_col_offset, rows, cols, w_row_offset, batch_b);
            return true;
        }
        return run_lin(weight, scale, q8m, x, x_stride, x_col_offset,
                       y, y_stride, y_col_offset, rows, cols, w_row_offset, batch_b);
    };

    const uint32_t layer_idx = weights_.layer_id;
    const uint32_t dim = cfg_.dim;
    const uint32_t n_heads = weights_.n_heads_val;
    const uint32_t head_dim = cfg_.kv_head_dim;
    const uint32_t q_lora_rank = weights_.q_lora_rank_val;
    const uint32_t kv_dim = cfg_.kv_head_dim;
    const uint32_t rope_dim = std::min<uint32_t>(64u, head_dim / 2u);
    const uint32_t rope_pairs = rope_dim / 2u;
    const uint32_t nope_dim = head_dim - rope_dim;
    const uint32_t group_in_dim = (weights_.group_in_dim_val > 0u)
                                      ? weights_.group_in_dim_val
                                      : ((n_heads * head_dim) / 8u);
    const uint32_t o_groups = std::max<uint32_t>(1u, (n_heads * head_dim) / group_in_dim);
    const uint32_t o_lora_rank = (weights_.wo_a_out_rows_val > 0u)
                                     ? (weights_.wo_a_out_rows_val / o_groups)
                                     : 1024u;
    const uint32_t ratio = cfg_.compress_ratio_for(layer_idx);
    const bool uses_compress = (ratio > 0u);
    const float attn_scale = 1.0f / std::sqrt(static_cast<float>(head_dim));

    const float* hc_attn_scale_ptr = weights_.hc_attn_scale_f32.data();
    const float* hc_attn_base_ptr = weights_.hc_attn_base_f32.data();
    const float* hc_ffn_scale_ptr = weights_.hc_ffn_scale_f32.data();
    const float* hc_ffn_base_ptr = weights_.hc_ffn_base_f32.data();
    const float* sink_f32_ptr = weights_.attn_sink_f32.data();

    auto& incoming_pre = scratch_.incoming_pre;
    incoming_pre.resize(static_cast<size_t>(B) * cfg_.hc_mult);
    if (pre_mix_io != nullptr) {
        std::memcpy(incoming_pre.data(), pre_mix_io, incoming_pre.size() * sizeof(float));
    } else {
        std::fill_n(incoming_pre.data(), incoming_pre.size(), 0.0f);
        for (uint32_t b = 0; b < B; ++b) {
            incoming_pre[static_cast<size_t>(b) * cfg_.hc_mult] = 1.0f;
        }
    }

    auto& attn_pre = scratch_.attn_pre;
    auto& attn_post = scratch_.attn_post;
    auto& attn_comb = scratch_.attn_comb;
    auto& ffn_pre = scratch_.ffn_pre;
    auto& ffn_post = scratch_.ffn_post;
    auto& ffn_comb = scratch_.ffn_comb;
    attn_pre.resize(static_cast<size_t>(B) * cfg_.hc_mult);
    attn_post.resize(static_cast<size_t>(B) * cfg_.hc_mult);
    attn_comb.resize(static_cast<size_t>(B) * cfg_.hc_mult * cfg_.hc_mult);
    ffn_pre.resize(static_cast<size_t>(B) * cfg_.hc_mult);
    ffn_post.resize(static_cast<size_t>(B) * cfg_.hc_mult);
    ffn_comb.resize(static_cast<size_t>(B) * cfg_.hc_mult * cfg_.hc_mult);

    auto& h_in = scratch_.h_in;
    auto& h_norm = scratch_.h_norm;
    h_in.resize(static_cast<size_t>(B) * dim);
    h_norm.resize(static_cast<size_t>(B) * dim);

    // Precompute trig tables once per token in batch (reused across kv_rot, 64 Q heads, indexer, and 64 O heads).
    std::vector<float>& step_cos = scratch_.comp_pooled;
    step_cos.resize(static_cast<size_t>(B) * 2u * rope_pairs);
    float* cos_tbl = step_cos.data();
    float* sin_tbl = step_cos.data() + static_cast<size_t>(B) * rope_pairs;
    for (uint32_t b = 0; b < B; ++b) {
        ds41_compute_rope_cs(rope_freqs_, rope_dim, start_pos + b,
                             cos_tbl + static_cast<size_t>(b) * rope_pairs,
                             sin_tbl + static_cast<size_t>(b) * rope_pairs);
    }

    // 1. Attention HC (computes attn_pre/post/comb for next sublayer, uses incoming_pre for attn input)
    auto t0 = std::chrono::steady_clock::now();
    if (!ds41_hc_mixes(x_stream, weights_.hc_attn_fn, hc_attn_scale_ptr, hc_attn_base_ptr,
                       dim, B, attn_pre.data(), attn_post.data(), attn_comb.data())) {
        if (err) *err = "hc_attn_fn matvec failed";
        return false;
    }
    ds41_hc_pre(x_stream, incoming_pre.data(), dim, B, h_in.data());
    for (uint32_t b = 0; b < B; ++b) {
        if (!apply_norm_cached(h_in.data() + static_cast<size_t>(b) * dim,
                               weights_.attn_norm,
                               weights_.attn_norm_f32,
                               h_norm.data() + static_cast<size_t>(b) * dim,
                               dim)) {
            if (err) *err = "attn_norm failed";
            return false;
        }
    }
    local_stats.hc_attn_ms = elapsed_ms(t0, std::chrono::steady_clock::now());

    // 2. Attention Q/KV projections + optional Compressor/Indexer + Sliding-Window/Sparse Sink Attention + 8-group O proj
    t0 = std::chrono::steady_clock::now();
    auto& q_comp = scratch_.q_comp;
    auto& q_comp_norm = scratch_.q_comp_norm;
    auto& q_all = scratch_.q_all;
    auto& kv_raw = scratch_.kv_raw;
    auto& kv_rot = scratch_.kv_rot;
    q_comp.resize(static_cast<size_t>(B) * q_lora_rank);
    q_comp_norm.resize(static_cast<size_t>(B) * q_lora_rank);
    q_all.resize(static_cast<size_t>(B) * n_heads * head_dim);
    kv_raw.resize(static_cast<size_t>(B) * kv_dim);
    kv_rot.resize(kv_dim);

    const bool need_q_comp_norm = uses_compress && shared_attn != nullptr &&
                                  cfg_.is_index_source(layer_idx) && weights_.has_indexer;
    if (dense_backend_ != nullptr &&
        dense_backend_->qkv_proj(weights_.wq_a_w, weights_.wq_a_s, weights_.q_norm,
                                 weights_.wq_b_w, weights_.wq_b_s, weights_.wkv_w, weights_.wkv_s,
                                 h_norm.data(), B, dim, q_lora_rank, n_heads * head_dim, kv_dim,
                                 q_all.data(), kv_raw.data(),
                                 need_q_comp_norm ? q_comp_norm.data() : nullptr)) {
        // Fused on GPU: wq_a -> q_norm -> wq_b + wkv in 1 round-trip
    } else if (use_cpu_q8 && weights_.wq_a_q8.valid() && weights_.wkv_q8.valid()) {
        ds41_q8_64_dual_matvec_batch(weights_.wq_a_q8.q8.data(), weights_.wq_a_q8.scales.data(), q_lora_rank,
                                     q_comp.data(), q_lora_rank,
                                     weights_.wkv_q8.q8.data(), weights_.wkv_q8.scales.data(), kv_dim,
                                     kv_raw.data(), kv_dim,
                                     h_norm.data(), dim, dim, B);
        for (uint32_t b = 0; b < B; ++b) {
            if (!apply_norm_cached(q_comp.data() + static_cast<size_t>(b) * q_lora_rank,
                                   weights_.q_norm,
                                   weights_.q_norm_f32,
                                   q_comp_norm.data() + static_cast<size_t>(b) * q_lora_rank,
                                   q_lora_rank)) {
                if (err) *err = "q_norm failed";
                return false;
            }
        }
        if (weights_.wq_b_q4.valid()) {
            ds41_q4_64_matvec_batch(weights_.wq_b_q4.q4.data(), weights_.wq_b_q4.scales.data(),
                                   q_comp_norm.data(), q_lora_rank, 0u,
                                   q_all.data(), n_heads * head_dim, 0u, n_heads * head_dim, q_lora_rank, 0u, B);
        } else {
            ds41_q8_64_matvec_batch(weights_.wq_b_q8.q8.data(), weights_.wq_b_q8.scales.data(),
                                   q_comp_norm.data(), q_lora_rank, 0u,
                                   q_all.data(), n_heads * head_dim, 0u, n_heads * head_dim, q_lora_rank, B);
        }
    } else {
        if (!run_lin(weights_.wq_a_w, weights_.wq_a_s, weights_.wq_a_q8, h_norm.data(), dim, 0u,
                     q_comp.data(), q_lora_rank, 0u, q_lora_rank, dim, 0u, B)) {
            if (err) *err = "wq_a failed";
            return false;
        }
        for (uint32_t b = 0; b < B; ++b) {
            if (!apply_norm_cached(q_comp.data() + static_cast<size_t>(b) * q_lora_rank,
                                   weights_.q_norm,
                                   weights_.q_norm_f32,
                                   q_comp_norm.data() + static_cast<size_t>(b) * q_lora_rank,
                                   q_lora_rank)) {
                if (err) *err = "q_norm failed";
                return false;
            }
        }
        if (!run_lin(weights_.wq_b_w, weights_.wq_b_s, weights_.wq_b_q8, q_comp_norm.data(), q_lora_rank, 0u,
                     q_all.data(), n_heads * head_dim, 0u, n_heads * head_dim, q_lora_rank, 0u, B)) {
            if (err) *err = "wq_b failed";
            return false;
        }
        if (!run_lin(weights_.wkv_w, weights_.wkv_s, weights_.wkv_q8, h_norm.data(), dim, 0u,
                     kv_raw.data(), kv_dim, 0u, kv_dim, dim, 0u, B)) {
            if (err) *err = "wkv failed";
            return false;
        }
    }

    // Seed single shared post-RoPE sliding window KV cache for all B tokens first (prefill-safe)
    for (uint32_t b = 0; b < B; ++b) {
        const uint32_t pos = start_pos + b;
        if (!apply_norm_cached(kv_raw.data() + static_cast<size_t>(b) * kv_dim,
                               weights_.kv_norm,
                               weights_.kv_norm_f32,
                               kv_rot.data(),
                               kv_dim)) {
            if (err) *err = "kv_norm failed";
            return false;
        }
        ds41_apply_rope_cs(kv_rot.data() + nope_dim,
                           cos_tbl + static_cast<size_t>(b) * rope_pairs,
                           sin_tbl + static_cast<size_t>(b) * rope_pairs,
                           rope_dim, false);
        const uint32_t slot = pos % kWinRingSlots;
        std::memcpy(win_kv_.data() + static_cast<size_t>(slot) * kv_dim, kv_rot.data(), kv_dim * sizeof(float));
    }

    // Optional Sparse Global Compression + Indexer (when shared_attn is supplied and layer has ratio > 0)
    const int32_t* active_topk_ptr = nullptr;
    uint32_t active_topk_stride = 0u;
    const std::vector<float>* active_comp_kv_ptr = nullptr;
    if (uses_compress && shared_attn != nullptr) {
        const uint32_t end_pos = start_pos + B;
        const uint32_t total_comp_slots = end_pos / ratio;

        auto& new_latents = scratch_.new_latents;
        new_latents.clear();
        uint32_t new_slot_start = start_pos / ratio;
        uint32_t new_n_slots = 0u;
        if (cfg_.is_kv_source(layer_idx) && weights_.has_compressor) {
            auto& comp_kv_in = scratch_.comp_kv_in;
            comp_kv_in.resize(static_cast<size_t>(B) * kv_dim);
            if (!run_lin(weights_.comp_wkv_w, weights_.comp_wkv_s, weights_.comp_wkv_q8,
                         h_norm.data(), dim, 0u, comp_kv_in.data(), kv_dim, 0u, kv_dim, dim, 0u, B)) {
                if (err) *err = "compressor wkv failed";
                return false;
            }
            if (ratio == 1u) {
                new_latents.resize(static_cast<size_t>(B) * kv_dim);
                for (uint32_t b = 0; b < B; ++b) {
                    if (!apply_norm_cached(comp_kv_in.data() + static_cast<size_t>(b) * kv_dim,
                                           weights_.comp_norm,
                                           weights_.comp_norm_f32,
                                           new_latents.data() + static_cast<size_t>(b) * kv_dim,
                                           kv_dim)) {
                        if (err) *err = "compressor norm failed";
                        return false;
                    }
                }
                new_slot_start = start_pos;
                new_n_slots = B;
            } else {
                if (!weights_.comp_wgate_w && !weights_.comp_wgate_q8.valid()) {
                    if (err) *err = "Missing compressor wgate for ratio > 1";
                    return false;
                }
                auto& comp_sc_in = scratch_.comp_sc_in;
                comp_sc_in.resize(static_cast<size_t>(B) * kv_dim);
                if (!run_lin(weights_.comp_wgate_w, weights_.comp_wgate_s, weights_.comp_wgate_q8,
                             h_norm.data(), dim, 0u, comp_sc_in.data(), kv_dim, 0u, kv_dim, dim, 0u, B)) {
                    if (err) *err = "compressor wgate failed";
                    return false;
                }
                auto& pooled = scratch_.attn_out; // safe reuse before attn_out is populated
                pooled.resize(kv_dim);
                for (uint32_t b = 0; b < B; ++b) {
                    const uint32_t pos = start_pos + b;
                    const uint32_t st_slot = pos % ratio;
                    const float* kv_b = comp_kv_in.data() + static_cast<size_t>(b) * kv_dim;
                    const float* sc_b = comp_sc_in.data() + static_cast<size_t>(b) * kv_dim;
                    std::memcpy(comp_kv_state_.data() + static_cast<size_t>(st_slot) * kv_dim, kv_b, kv_dim * sizeof(float));
                    std::memcpy(comp_score_state_.data() + static_cast<size_t>(st_slot) * kv_dim, sc_b, kv_dim * sizeof(float));
                    if (!comp_kv_ring_.empty()) {
                        const size_t ring_off = static_cast<size_t>(pos % kWinRingSlots) * kv_dim;
                        std::memcpy(comp_kv_ring_.data() + ring_off, kv_b, kv_dim * sizeof(float));
                        std::memcpy(comp_score_ring_.data() + ring_off, sc_b, kv_dim * sizeof(float));
                    }
                    if ((pos + 1u) % ratio == 0u) {
                        const uint32_t out_idx = new_n_slots++;
                        new_latents.resize(static_cast<size_t>(new_n_slots) * kv_dim);
                        for (uint32_t d = 0; d < kv_dim; ++d) {
                            float mx = -std::numeric_limits<float>::infinity();
                            for (uint32_t s = 0; s < ratio; ++s) {
                                mx = std::fmax(mx, comp_score_state_[static_cast<size_t>(s) * kv_dim + d]);
                            }
                            float sum = 0.0f;
                            float w_acc = 0.0f;
                            for (uint32_t s = 0; s < ratio; ++s) {
                                const float w = std::exp(comp_score_state_[static_cast<size_t>(s) * kv_dim + d] - mx);
                                sum += w;
                                w_acc += w * comp_kv_state_[static_cast<size_t>(s) * kv_dim + d];
                            }
                            pooled[d] = w_acc / sum;
                        }
                        if (!apply_norm_cached(pooled.data(),
                                               weights_.comp_norm,
                                               weights_.comp_norm_f32,
                                               new_latents.data() + static_cast<size_t>(out_idx) * kv_dim,
                                               kv_dim)) {
                            if (err) *err = "compressor norm failed";
                            return false;
                        }
                    }
                }
            }

            if (compress_kv_.size() < static_cast<size_t>(total_comp_slots) * kv_dim) {
                compress_kv_.resize(static_cast<size_t>(total_comp_slots) * kv_dim, 0.0f);
            }
            if (index_k_.size() < static_cast<size_t>(total_comp_slots) * cfg_.index_head_dim) {
                index_k_.resize(static_cast<size_t>(total_comp_slots) * cfg_.index_head_dim, 0.0f);
            }

            // Indexer k from pre-RoPE latent
            if (weights_.has_indexer &&
                (weights_.idx_wk || weights_.idx_wk_q8.valid()) &&
                (weights_.idx_k_norm || !weights_.idx_k_norm_f32.empty()) &&
                new_n_slots > 0u) {
                const uint32_t idim = cfg_.index_head_dim;
                auto& k_raw = scratch_.k_raw;
                k_raw.resize(static_cast<size_t>(new_n_slots) * idim);
                if (!run_lin(weights_.idx_wk, nullptr, weights_.idx_wk_q8,
                             new_latents.data(), kv_dim, 0u,
                             k_raw.data(), idim, 0u, idim, kv_dim, 0u, new_n_slots)) {
                    if (err) *err = "indexer wk failed";
                    return false;
                }
                float cbuf[32]{}, sbuf[32]{};
                for (uint32_t j = 0; j < new_n_slots; ++j) {
                    const uint32_t slot = new_slot_start + j;
                    float* k_dst = index_k_.data() + static_cast<size_t>(slot) * idim;
                    if (!apply_norm_cached(k_raw.data() + static_cast<size_t>(j) * idim,
                                           weights_.idx_k_norm, weights_.idx_k_norm_f32, k_dst, idim)) {
                        if (err) *err = "indexer k_norm failed";
                        return false;
                    }
                    ds41_compute_rope_cs(rope_freqs_, rope_dim, slot * ratio, cbuf, sbuf);
                    ds41_apply_rope_cs(k_dst + (idim - rope_dim), cbuf, sbuf, rope_dim, false);
                }
            }
            shared_attn->active_index_k = &index_k_;
            shared_attn->active_compress_kv = &compress_kv_;
            shared_attn->active_compress_len = total_comp_slots;
        }

        // Indexer top-k selection (must happen BEFORE writing RoPE-rotated latent into compress_kv_)
        if (cfg_.is_index_source(layer_idx) && weights_.has_indexer) {
            if (total_comp_slots == 0u || !shared_attn->active_index_k) {
                shared_attn->active_topk_stride = 0u;
                shared_attn->active_topk_idxs.clear();
            } else {
                const uint32_t inh = cfg_.index_n_heads;
                const uint32_t idim = cfg_.index_head_dim;
                const uint32_t k_lim = std::min<uint32_t>(cfg_.index_topk, total_comp_slots);
                auto& q_idx = scratch_.q_idx;
                auto& w_proj = scratch_.w_proj;
                q_idx.resize(static_cast<size_t>(B) * inh * idim);
                w_proj.resize(static_cast<size_t>(B) * inh);
                if (!run_lin(weights_.idx_wq_b_w, weights_.idx_wq_b_s, weights_.idx_wq_b_q8,
                             q_comp_norm.data(), q_lora_rank, 0u,
                             q_idx.data(), inh * idim, 0u, inh * idim, q_lora_rank, 0u, B) ||
                    !run_lin(weights_.idx_weights_proj, nullptr, weights_.idx_weights_proj_q8,
                             h_norm.data(), dim, 0u,
                             w_proj.data(), inh, 0u, inh, dim, 0u, B)) {
                    if (err) *err = "indexer wq_b/weights_proj failed";
                    return false;
                }

                const float w_scale = (1.0f / std::sqrt(static_cast<float>(idim))) / std::sqrt(static_cast<float>(inh));
                const bool is_cand_src = (layer_idx == cfg_.candidate_source_layer);
                const bool uses_cand = (layer_idx > cfg_.candidate_source_layer) &&
                                       (shared_attn->active_candidates_stride >= total_comp_slots);
                if (is_cand_src) {
                    shared_attn->active_candidates_stride = total_comp_slots;
                    shared_attn->active_candidates.assign(static_cast<size_t>(B) * total_comp_slots, 0u);
                }

                shared_attn->active_topk_stride = k_lim;
                shared_attn->active_topk_idxs.assign(static_cast<size_t>(B) * k_lim, -1);

                const std::vector<float>& ik_ref = *shared_attn->active_index_k;
                auto& scores = scratch_.idx_scores;
                auto& ord = scratch_.idx_ord;
                scores.resize(static_cast<size_t>(B) * total_comp_slots);
                ord.resize(static_cast<size_t>(B) * total_comp_slots);
#pragma omp parallel for schedule(static) if(B >= 2 && total_comp_slots >= 32)
                for (int64_t bi = 0; bi < static_cast<int64_t>(B); ++bi) {
                    const uint32_t b = static_cast<uint32_t>(bi);
                    const uint32_t pos = start_pos + b;
                    const uint32_t visible = (pos + 1u) / ratio;
                    float* qb = q_idx.data() + static_cast<size_t>(b) * inh * idim;
                    float* wb = w_proj.data() + static_cast<size_t>(b) * inh;
                    const float* cb = cos_tbl + static_cast<size_t>(b) * rope_pairs;
                    const float* sb = sin_tbl + static_cast<size_t>(b) * rope_pairs;
                    for (uint32_t h = 0; h < inh; ++h) {
                        ds41_apply_rope_cs(qb + static_cast<size_t>(h) * idim + (idim - rope_dim), cb, sb, rope_dim, false);
                        wb[h] *= w_scale;
                    }

                    float* scores_b = scores.data() + static_cast<size_t>(b) * total_comp_slots;
                    uint32_t* ord_b = ord.data() + static_cast<size_t>(b) * total_comp_slots;
                    const uint8_t* cmask = uses_cand
                        ? (shared_attn->active_candidates.data() + static_cast<size_t>(b) * shared_attn->active_candidates_stride)
                        : nullptr;
                    std::fill_n(scores_b, total_comp_slots, -std::numeric_limits<float>::infinity());
                    for (uint32_t t = 0; t < visible; ++t) {
                        if (cmask && !cmask[t]) continue;
                        const float* kt = ik_ref.data() + static_cast<size_t>(t) * idim;
                        float ssum = 0.0f;
                        for (uint32_t h = 0; h < inh; ++h) {
                            const float d = ds41_dot_f32(qb + static_cast<size_t>(h) * idim, kt, idim);
                            if (d > 0.0f) ssum += d * wb[h];
                        }
                        scores_b[t] = ssum;
                    }

                    if (is_cand_src) {
                        select_candidate_blocks(
                            scores_b, total_comp_slots, visible,
                            cfg_.candidate_topk_blocks, cfg_.candidate_block_size,
                            shared_attn->active_candidates.data() + static_cast<size_t>(b) * total_comp_slots);
                    }

                    std::iota(ord_b, ord_b + total_comp_slots, 0u);
                    std::partial_sort(ord_b, ord_b + k_lim, ord_b + total_comp_slots,
                                      [scores_b](uint32_t a, uint32_t bb) { return scores_b[a] > scores_b[bb]; });
                    int32_t* dst = shared_attn->active_topk_idxs.data() + static_cast<size_t>(b) * k_lim;
                    for (uint32_t i = 0; i < k_lim; ++i) {
                        dst[i] = (ord_b[i] < visible && std::isfinite(scores_b[ord_b[i]])) ? static_cast<int32_t>(ord_b[i]) : -1;
                    }
                    std::sort(dst, dst + k_lim);
                }
            }
        }

        // Write RoPE-rotated latents into compress_kv_cache_ on KV source layers AFTER Indexer
        if (cfg_.is_kv_source(layer_idx) && new_n_slots > 0u) {
            float cbuf[32]{}, sbuf[32]{};
            for (uint32_t j = 0; j < new_n_slots; ++j) {
                const uint32_t slot = new_slot_start + j;
                float* c_dst = compress_kv_.data() + static_cast<size_t>(slot) * kv_dim;
                std::memcpy(c_dst, new_latents.data() + static_cast<size_t>(j) * kv_dim, kv_dim * sizeof(float));
                ds41_compute_rope_cs(rope_freqs_, rope_dim, slot * ratio, cbuf, sbuf);
                ds41_apply_rope_cs(c_dst + nope_dim, cbuf, sbuf, rope_dim, false);
            }
        }

        active_comp_kv_ptr = shared_attn->active_compress_kv;
        active_topk_stride = shared_attn->active_topk_stride;
        active_topk_ptr = (active_topk_stride > 0u && !shared_attn->active_topk_idxs.empty())
                              ? shared_attn->active_topk_idxs.data()
                              : nullptr;
    }

    // Sparse Attention over sliding window + optional compressed KV (single collapsed OMP loop across B * n_heads)
    auto& attn_ctx = scratch_.attn_ctx;
    attn_ctx.resize(static_cast<size_t>(B) * n_heads * head_dim);
    auto& batch_kv_ptrs = scratch_.batch_kv_ptrs;
    batch_kv_ptrs.resize(B);
    for (uint32_t b = 0; b < B; ++b) {
        const uint32_t pos = start_pos + b;
        const uint32_t t_start = (pos + 1u > cfg_.sliding_window) ? (pos + 1u - cfg_.sliding_window) : 0u;
        const uint32_t t_len = pos - t_start + 1u;
        const int32_t* comp_idxs_b = active_topk_ptr
            ? (active_topk_ptr + static_cast<size_t>(b) * active_topk_stride)
            : nullptr;

        auto& shared_kv_ptrs = batch_kv_ptrs[b];
        shared_kv_ptrs.clear();
        for (uint32_t ti = 0; ti < t_len; ++ti) {
            const uint32_t tpos = t_start + ti;
            shared_kv_ptrs.push_back(win_kv_.data() + static_cast<size_t>(tpos % kWinRingSlots) * kv_dim);
        }
        if (comp_idxs_b && active_comp_kv_ptr) {
            for (uint32_t ci = 0; ci < active_topk_stride; ++ci) {
                if (comp_idxs_b[ci] >= 0) {
                    const size_t c_off = static_cast<size_t>(comp_idxs_b[ci]) * kv_dim;
                    if (c_off + kv_dim <= active_comp_kv_ptr->size()) {
                        shared_kv_ptrs.push_back(active_comp_kv_ptr->data() + c_off);
                    }
                }
            }
        }
    }
    const auto* kv_ptr_arr = batch_kv_ptrs.data();
    if ((n_heads % 8u) == 0u) {
        const uint32_t n_hgroups = n_heads / 8u;
        const uint64_t total_bg = static_cast<uint64_t>(B) * n_hgroups;
#pragma omp parallel for schedule(dynamic, 1) if(total_bg >= 2)
        for (int64_t bg = 0; bg < static_cast<int64_t>(total_bg); ++bg) {
            const uint32_t b = static_cast<uint32_t>(bg) / n_hgroups;
            const uint32_t h0 = (static_cast<uint32_t>(bg) - b * n_hgroups) * 8u;
            float* q_base = q_all.data() + (static_cast<size_t>(b) * n_heads + h0) * head_dim;
            float* o_base = attn_ctx.data() + (static_cast<size_t>(b) * n_heads + h0) * head_dim;
            const float* cb = cos_tbl + static_cast<size_t>(b) * rope_pairs;
            const float* sb = sin_tbl + static_cast<size_t>(b) * rope_pairs;
            for (uint32_t i = 0u; i < 8u; ++i) {
                ds41_apply_rope_cs(q_base + static_cast<size_t>(i) * head_dim + nope_dim, cb, sb, rope_dim, false);
            }

            const auto& kv_ptrs = kv_ptr_arr[b];
            const size_t n_keys = kv_ptrs.size();
            float scores_stack[8u * 1024u];
            std::vector<float> scores_heap;
            float* scores = scores_stack;
            if (n_keys > 1024u) {
                scores_heap.resize(n_keys * 8u);
                scores = scores_heap.data();
            }
            float max_s[8];
            for (uint32_t i = 0u; i < 8u; ++i) {
                max_s[i] = sink_f32_ptr[h0 + i];
            }
            for (size_t ki = 0u; ki < n_keys; ++ki) {
                float dots8[8];
                ds41_dot8_f32(q_base, head_dim, kv_ptrs[ki], head_dim, dots8);
                float* sc_dst = scores + ki * 8u;
                for (uint32_t i = 0u; i < 8u; ++i) {
                    const float sc = dots8[i] * attn_scale;
                    sc_dst[i] = sc;
                    if (sc > max_s[i]) max_s[i] = sc;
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
                const float sv = sink_f32_ptr[h0 + i];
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
            float inv_denom[8];
            for (uint32_t i = 0u; i < 8u; ++i) {
                inv_denom[i] = (denom[i] > 0.0f) ? (1.0f / denom[i]) : 0.0f;
                std::fill_n(o_base + static_cast<size_t>(i) * head_dim, head_dim, 0.0f);
            }
            for (size_t ai = 0u; ai < n_active; ++ai) {
                const uint32_t ki = active_idx[ai];
                const uint8_t mask = active_mask[ai];
                const float* sc_row = scores + static_cast<size_t>(ki) * 8u;
                float alphas[8];
                for (uint32_t i = 0u; i < 8u; ++i) {
                    alphas[i] = (mask & (1u << i)) ? (sc_row[i] * inv_denom[i]) : 0.0f;
                }
                ds41_axpy8_mask_f32(o_base, head_dim, kv_ptrs[ki], alphas, mask, head_dim);
            }
            for (uint32_t i = 0u; i < 8u; ++i) {
                ds41_apply_rope_cs(o_base + static_cast<size_t>(i) * head_dim + nope_dim, cb, sb, rope_dim, true);
            }
        }
    } else {
        const uint64_t total_bh = static_cast<uint64_t>(B) * n_heads;
#pragma omp parallel for schedule(dynamic, 1) if(total_bh >= 8)
        for (int64_t bh = 0; bh < static_cast<int64_t>(total_bh); ++bh) {
            const uint32_t b = static_cast<uint32_t>(bh) / n_heads;
            const uint32_t h = static_cast<uint32_t>(bh) - b * n_heads;
            float* q_h = q_all.data() + static_cast<size_t>(bh) * head_dim;
            float* o_h = attn_ctx.data() + static_cast<size_t>(bh) * head_dim;
            const float* cb = cos_tbl + static_cast<size_t>(b) * rope_pairs;
            const float* sb = sin_tbl + static_cast<size_t>(b) * rope_pairs;
            ds41_apply_rope_cs(q_h + nope_dim, cb, sb, rope_dim, false);

            const auto& kv_ptrs = kv_ptr_arr[b];
            const size_t n_keys = kv_ptrs.size();
            float scores_stack[1024];
            std::vector<float> scores_heap;
            float* scores = scores_stack;
            if (n_keys > 1024u) {
                scores_heap.resize(n_keys);
                scores = scores_heap.data();
            }
            const float sink_val = sink_f32_ptr[h];
            float max_s = sink_val;
            for (size_t ki = 0; ki < n_keys; ++ki) {
                const float sc = ds41_dot_f32(q_h, kv_ptrs[ki], head_dim) * attn_scale;
                scores[ki] = sc;
                if (sc > max_s) max_s = sc;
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
            const float inv_denom = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
            std::fill_n(o_h, head_dim, 0.0f);
            for (size_t ai = 0u; ai < n_active; ++ai) {
                const uint32_t ki = active_idx[ai];
                ds41_axpy_f32(o_h, kv_ptrs[ki], scores[ki] * inv_denom, head_dim);
            }
            ds41_apply_rope_cs(o_h + nope_dim, cb, sb, rope_dim, true);
        }
    }

    auto& o_lora = scratch_.o_lora;
    o_lora.resize(static_cast<size_t>(B) * o_groups * o_lora_rank);
    auto& attn_out = scratch_.attn_out;
    attn_out.resize(static_cast<size_t>(B) * dim);
    if (dense_backend_ != nullptr &&
        dense_backend_->o_proj(weights_.wo_a_w, weights_.wo_a_s, weights_.wo_b_w, weights_.wo_b_s,
                               attn_ctx.data(), B, o_groups, group_in_dim, o_lora_rank, dim, attn_out.data())) {
        // Fused on GPU: grouped wo_a -> wo_b in 1 round-trip
    } else {
        if (use_cpu_q8 && weights_.wo_a_q4.valid() && (group_in_dim % 64u) == 0u) {
            ds41_q4_64_grouped_matvec_batch(weights_.wo_a_q4.q4.data(),
                                            weights_.wo_a_q4.scales.data(),
                                            attn_ctx.data(),
                                            n_heads * head_dim,
                                            0u,
                                            group_in_dim,
                                            o_lora.data(),
                                            o_groups * o_lora_rank,
                                            0u,
                                            o_lora_rank,
                                            o_groups,
                                            B);
        } else if (use_cpu_q8 && weights_.wo_a_q8.valid() && (group_in_dim % 64u) == 0u) {
            ds41_q8_64_grouped_matvec_batch(weights_.wo_a_q8.q8.data(),
                                            weights_.wo_a_q8.scales.data(),
                                            attn_ctx.data(),
                                            n_heads * head_dim,
                                            0u,
                                            group_in_dim,
                                            o_lora.data(),
                                            o_groups * o_lora_rank,
                                            0u,
                                            o_lora_rank,
                                            o_groups,
                                            B);
        } else if (dense_backend_ == nullptr && weights_.wo_a_w && weights_.wo_a_w->dtype == "F8_E4M3" &&
                   weights_.wo_a_s && weights_.wo_a_s->ptr && weights_.wo_a_s->shape.size() >= 2u &&
                   static_cast<uint32_t>(weights_.wo_a_w->shape[1]) == group_in_dim) {
            ds41_fp8_grouped_matvec_batch(weights_.wo_a_w->ptr,
                                          weights_.wo_a_s->ptr,
                                          static_cast<uint32_t>(weights_.wo_a_s->shape[1]),
                                          attn_ctx.data(),
                                          n_heads * head_dim,
                                          0u,
                                          group_in_dim,
                                          o_lora.data(),
                                          o_groups * o_lora_rank,
                                          0u,
                                          o_lora_rank,
                                          o_groups,
                                          B);
        } else {
            for (uint32_t g = 0; g < o_groups; ++g) {
                if (!run_dense_matvec(weights_.wo_a_w, weights_.wo_a_s,
                                      attn_ctx.data(), n_heads * head_dim, g * group_in_dim,
                                      o_lora.data(), o_groups * o_lora_rank, g * o_lora_rank,
                                      o_lora_rank, group_in_dim, g * o_lora_rank, B)) {
                    if (err) *err = "wo_a group matvec failed";
                    return false;
                }
            }
        }
        if (!run_lin4(weights_.wo_b_w, weights_.wo_b_s, weights_.wo_b_q4, weights_.wo_b_q8,
                      o_lora.data(), o_groups * o_lora_rank, 0u,
                      attn_out.data(), dim, 0u, dim, o_groups * o_lora_rank, 0u, B)) {
            if (err) *err = "wo_b failed";
            return false;
        }
    }
    ds41_hc_post(x_stream, attn_out.data(), attn_comb.data(), attn_post.data(), dim, B);
    local_stats.attn_ms = elapsed_ms(t0, std::chrono::steady_clock::now());

    // 3. FFN HC (computes ffn_pre/post/comb for next layer, uses attn_pre from Attention HC)
    t0 = std::chrono::steady_clock::now();
    if (!ds41_hc_mixes(x_stream, weights_.hc_ffn_fn, hc_ffn_scale_ptr, hc_ffn_base_ptr,
                       dim, B, ffn_pre.data(), ffn_post.data(), ffn_comb.data())) {
        if (err) *err = "hc_ffn_fn matvec failed";
        return false;
    }
    ds41_hc_pre(x_stream, attn_pre.data(), dim, B, h_in.data());
    for (uint32_t b = 0; b < B; ++b) {
        if (!apply_norm_cached(h_in.data() + static_cast<size_t>(b) * dim,
                               weights_.ffn_norm,
                               weights_.ffn_norm_f32,
                               h_norm.data() + static_cast<size_t>(b) * dim,
                               dim)) {
            if (err) *err = "ffn_norm failed";
            return false;
        }
    }
    local_stats.hc_ffn_ms = elapsed_ms(t0, std::chrono::steady_clock::now());

    // 4. Router topk=6
    t0 = std::chrono::steady_clock::now();
    const uint32_t n_exp = weights_.expert_layer->n_total_experts();
    auto& gate_logits = scratch_.gate_logits;
    gate_logits.resize(static_cast<size_t>(B) * n_exp);
    if (!run_lin(weights_.gate_w, nullptr, weights_.gate_q8, h_norm.data(), dim, 0u,
                 gate_logits.data(), n_exp, 0u, n_exp, dim, 0u, B)) {
        if (err) *err = "ffn.gate matvec failed";
        return false;
    }
    const float* bias_ptr = weights_.gate_bias_f32.empty() ? nullptr : weights_.gate_bias_f32.data();

    local_stats.selected_experts.resize(static_cast<size_t>(B) * cfg_.topk);
    local_stats.selected_weights.resize(static_cast<size_t>(B) * cfg_.topk);
    for (uint32_t b = 0; b < B; ++b) {
        uint32_t ids[16]{};
        float wts[16]{};
        if (cfg_.topk == 6u) {
            ds41_router_topk6(gate_logits.data() + static_cast<size_t>(b) * n_exp,
                              bias_ptr, n_exp, cfg_.routed_scaling_factor, ids, wts);
        } else {
            ds41_router_topk(gate_logits.data() + static_cast<size_t>(b) * n_exp,
                             bias_ptr, n_exp, cfg_.topk, cfg_.routed_scaling_factor, ids, wts);
        }
        for (uint32_t k = 0; k < cfg_.topk; ++k) {
            const uint32_t eid = ids[k];
            local_stats.selected_experts[static_cast<size_t>(b) * cfg_.topk + k] = eid;
            local_stats.selected_weights[static_cast<size_t>(b) * cfg_.topk + k] = wts[k];
            if (weights_.expert_layer->hot_slot(eid) >= 0) {
                ++local_stats.hot_hits;
            } else {
                ++local_stats.cold_hits;
            }
        }
    }
    local_stats.router_ms = elapsed_ms(t0, std::chrono::steady_clock::now());

    // 5. Intra-layer async Horizon cold-MoE prefetch overlapped with Shared-Expert FFN (CPU path).
    // Bit-exact: preserves the exact addition order ffn_out[i] += sout[i] after routed MoE.
    const bool has_horizon_cold =
        (local_stats.cold_hits > 0u && weights_.expert_layer && weights_.expert_layer->has_horizon_cold_pool());
    bool cold_prefetch_submitted = false;
    if (has_horizon_cold) {
        std::vector<uint32_t> cold_eids;
        cold_eids.reserve(local_stats.selected_experts.size());
        for (uint32_t eid : local_stats.selected_experts) {
            if (weights_.expert_layer->hot_slot(eid) >= 0) continue;
            if (weights_.expert_layer->cold_slot(eid) < 0) continue;
            if (std::find(cold_eids.begin(), cold_eids.end(), eid) == cold_eids.end()) {
                cold_eids.push_back(eid);
            }
        }
        if (!cold_eids.empty()) {
            cold_prefetch_submitted = weights_.expert_layer->prefetch_cold_experts_async(
                weights_.layer_id & 1u, cold_eids.data(), static_cast<uint32_t>(cold_eids.size()));
        }
    }

    auto compute_shared_experts = [&]() -> bool {
        const uint32_t inter = cfg_.moe_inter_dim;
        auto& sg = scratch_.sg;
        auto& su = scratch_.su;
        auto& smid = scratch_.smid;
        auto& sout = scratch_.sout;
        sg.resize(static_cast<size_t>(B) * inter);
        su.resize(static_cast<size_t>(B) * inter);
        smid.resize(static_cast<size_t>(B) * inter);
        sout.resize(static_cast<size_t>(B) * dim);

        if (use_cpu_q8 && weights_.shared_w1_q4.valid() && weights_.shared_w3_q4.valid()) {
            ds41_q4_64_dual_matvec_batch(weights_.shared_w1_q4.q4.data(), weights_.shared_w1_q4.scales.data(), inter,
                                         sg.data(), inter,
                                         weights_.shared_w3_q4.q4.data(), weights_.shared_w3_q4.scales.data(), inter,
                                         su.data(), inter,
                                         h_norm.data(), dim, dim, B);
        } else if (use_cpu_q8 && weights_.shared_w1_q8.valid() && weights_.shared_w3_q8.valid()) {
            ds41_q8_64_dual_matvec_batch(weights_.shared_w1_q8.q8.data(), weights_.shared_w1_q8.scales.data(), inter,
                                         sg.data(), inter,
                                         weights_.shared_w3_q8.q8.data(), weights_.shared_w3_q8.scales.data(), inter,
                                         su.data(), inter,
                                         h_norm.data(), dim, dim, B);
        } else if (!run_lin4(weights_.shared_w1_w, weights_.shared_w1_s, weights_.shared_w1_q4, weights_.shared_w1_q8,
                             h_norm.data(), dim, 0u, sg.data(), inter, 0u, inter, dim, 0u, B) ||
                   !run_lin4(weights_.shared_w3_w, weights_.shared_w3_s, weights_.shared_w3_q4, weights_.shared_w3_q8,
                             h_norm.data(), dim, 0u, su.data(), inter, 0u, inter, dim, 0u, B)) {
            if (err) *err = "shared_experts w1/w3 failed";
            return false;
        }
        for (size_t i = 0; i < smid.size(); ++i) {
            smid[i] = ds41_clamped_swiglu(sg[i], su[i], cfg_.swiglu_limit);
        }
        if (!run_lin4(weights_.shared_w2_w, weights_.shared_w2_s, weights_.shared_w2_q4, weights_.shared_w2_q8,
                      smid.data(), inter, 0u, sout.data(), dim, 0u, dim, inter, 0u, B)) {
            if (err) *err = "shared_experts w2 failed";
            return false;
        }
        return true;
    };

    bool shared_precomputed = false;
    double shared_pre_ms = 0.0;
    if (cold_prefetch_submitted && weights_.has_shared_experts && moe_backend_ == nullptr) {
        const auto ts0 = std::chrono::steady_clock::now();
        if (!compute_shared_experts()) {
            (void)weights_.expert_layer->wait_cold_experts_async(weights_.layer_id & 1u);
            return false;
        }
        shared_pre_ms = elapsed_ms(ts0, std::chrono::steady_clock::now());
        shared_precomputed = true;
    }

    if (cold_prefetch_submitted) {
        (void)weights_.expert_layer->wait_cold_experts_async(weights_.layer_id & 1u);
    }

    // 5b. Routed HTQ2 MoE (GPU backend + overlapped Shared Experts when attached, else AVX-512 / AVX2 CPU fallback)
    t0 = std::chrono::steady_clock::now();
    auto& ffn_out = scratch_.ffn_out;
    ffn_out.resize(static_cast<size_t>(B) * dim);
    std::fill_n(ffn_out.data(), ffn_out.size(), 0.0f);
    bool moe_done = false;
    bool shared_done = false;
    if (moe_backend_ != nullptr) {
        if (weights_.has_shared_experts &&
            moe_backend_->run_moe_with_shared(*weights_.expert_layer,
                                              h_norm.data(),
                                              local_stats.selected_experts.data(),
                                              local_stats.selected_weights.data(),
                                              B,
                                              cfg_.topk,
                                              cfg_.swiglu_limit,
                                              1.0f,
                                              weights_.shared_w1_w, weights_.shared_w1_s,
                                              weights_.shared_w3_w, weights_.shared_w3_s,
                                              weights_.shared_w2_w, weights_.shared_w2_s,
                                              cfg_.moe_inter_dim,
                                              ffn_out.data(),
                                              &shared_done)) {
            moe_done = true;
        } else {
            moe_done = moe_backend_->run_moe(*weights_.expert_layer,
                                             h_norm.data(),
                                             local_stats.selected_experts.data(),
                                             local_stats.selected_weights.data(),
                                             B,
                                             cfg_.topk,
                                             cfg_.swiglu_limit,
                                             1.0f,
                                             ffn_out.data());
        }
    }
    if (!moe_done) {
        ds41_htq2_soa_moe_cpu(*weights_.expert_layer,
                              h_norm.data(),
                              local_stats.selected_experts.data(),
                              local_stats.selected_weights.data(),
                              B,
                              cfg_.topk,
                              cfg_.swiglu_limit,
                              1.0f,
                              ffn_out.data());
    }
    local_stats.moe_ms = elapsed_ms(t0, std::chrono::steady_clock::now());

    // 6. Optional Shared Experts + HC post
    t0 = std::chrono::steady_clock::now();
    if (weights_.has_shared_experts && !shared_done) {
        if (!shared_precomputed && !compute_shared_experts()) {
            return false;
        }
        auto& sout = scratch_.sout;
        for (size_t i = 0; i < ffn_out.size(); ++i) {
            ffn_out[i] += sout[i];
        }
    }
    ds41_hc_post(x_stream, ffn_out.data(), ffn_comb.data(), ffn_post.data(), dim, B);
    local_stats.shared_ms = shared_pre_ms + elapsed_ms(t0, std::chrono::steady_clock::now());
    if (pre_mix_io != nullptr) {
        std::memcpy(pre_mix_io, ffn_pre.data(), ffn_pre.size() * sizeof(float));
    }
    local_stats.shared_ms = elapsed_ms(t0, std::chrono::steady_clock::now());

    local_stats.total_ms = elapsed_ms(t_total0, std::chrono::steady_clock::now());
    cache_pos_ = start_pos + B;
    if (stats) *stats = std::move(local_stats);
    return true;
}

bool Ds41EmbedTable::load(const std::string& model_dir, std::string* err) {
    const fs::path core_dir = fs::path(model_dir) / "core";
    if (!fs::exists(core_dir)) {
        if (err) *err = "Missing core directory: " + core_dir.string();
        return false;
    }
    for (const auto& entry : fs::directory_iterator(core_dir)) {
        if (entry.path().extension() != ".safetensors") continue;
        Ds41SafetensorsFile cand;
        if (!cand.open(entry.path().string(), nullptr)) continue;
        if (cand.find("embed.weight") != nullptr) {
            embed_file_ = std::move(cand);
            embed_tv_ = embed_file_.find("embed.weight");
            break;
        }
        if (cand.find("model.embed_tokens.weight") != nullptr) {
            embed_file_ = std::move(cand);
            embed_tv_ = embed_file_.find("model.embed_tokens.weight");
            break;
        }
    }
    if (!embed_tv_ || !embed_tv_->ptr || embed_tv_->shape.size() != 2u) {
        if (err) *err = "Could not locate embed.weight in " + core_dir.string();
        return false;
    }
    vocab_size_ = static_cast<uint32_t>(embed_tv_->shape[0]);
    return true;
}

bool Ds41EmbedTable::embed_tokens(const uint32_t* token_ids,
                                  uint32_t B,
                                  uint32_t dim,
                                  uint32_t hc_mult,
                                  std::vector<float>& out_x_stream,
                                  std::string* err) const {
    if (!embed_tv_ || !embed_tv_->ptr || vocab_size_ == 0u) {
        if (err) *err = "Ds41EmbedTable not loaded";
        return false;
    }
    out_x_stream.resize(static_cast<size_t>(B) * hc_mult * dim);
    std::vector<float> row_f32(dim);
    for (uint32_t b = 0; b < B; ++b) {
        const uint32_t tid = token_ids[b] % vocab_size_;
        if (embed_tv_->dtype == "BF16") {
            const auto* row_bf16 = reinterpret_cast<const uint16_t*>(embed_tv_->ptr) + static_cast<size_t>(tid) * dim;
            ds41_bf16_to_f32(row_bf16, row_f32.data(), dim);
        } else if (embed_tv_->dtype == "F32") {
            const auto* row_fp = reinterpret_cast<const float*>(embed_tv_->ptr) + static_cast<size_t>(tid) * dim;
            std::memcpy(row_f32.data(), row_fp, dim * sizeof(float));
        } else {
            if (err) *err = "Unsupported embed.weight dtype: " + embed_tv_->dtype;
            return false;
        }
        for (uint32_t s = 0; s < hc_mult; ++s) {
            std::memcpy(out_x_stream.data() + (static_cast<size_t>(b) * hc_mult + s) * dim,
                        row_f32.data(),
                        dim * sizeof(float));
        }
    }
    return true;
}

bool Ds41LmHead::load(const std::string& model_dir, std::string* err) {
    norm_f32_.clear();
    head_q8_.clear();
    head_q8_scales_.clear();
    use_q8_head_ = false;
    norm_tv_ = nullptr;
    head_tv_ = nullptr;
    const fs::path core_dir = fs::path(model_dir) / "core";
    if (!fs::exists(core_dir)) {
        if (err) *err = "Missing core directory: " + core_dir.string();
        return false;
    }
    for (const auto& entry : fs::directory_iterator(core_dir)) {
        if (entry.path().extension() != ".safetensors") continue;
        Ds41SafetensorsFile cand;
        if (!cand.open(entry.path().string(), nullptr)) continue;
        const auto* hn = cand.find("norm.weight");
        const auto* hw = cand.find("head.weight");
        if (hn && hw) {
            head_file_ = std::move(cand);
            norm_tv_ = head_file_.find("norm.weight");
            head_tv_ = head_file_.find("head.weight");
            break;
        }
    }
    if (!norm_tv_ || !head_tv_ || head_tv_->shape.size() != 2u) {
        if (err) *err = "Could not locate norm.weight + head.weight in " + core_dir.string();
        return false;
    }
    vocab_size_ = static_cast<uint32_t>(head_tv_->shape[0]);
    dim_ = static_cast<uint32_t>(head_tv_->shape[1]);
    hc_mult_ = 4u;
    if ((dim_ % 64u) == 0u && vocab_size_ >= 1024u &&
        tensor_to_f32_vec(norm_tv_, norm_f32_) &&
        ds41_q8_64_quantize_matrix(head_tv_, head_q8_, head_q8_scales_)) {
        use_q8_head_ = true;
        norm_tv_ = nullptr;
        head_tv_ = nullptr;
        head_file_.close();
    }
    return true;
}

bool Ds41LmHead::load_from_views(const Ds41TensorView* norm_tv,
                                 const Ds41TensorView* head_tv,
                                 uint32_t dim,
                                 uint32_t hc_mult,
                                 std::string* err) {
    if (!norm_tv || !head_tv || !norm_tv->ptr || !head_tv->ptr || head_tv->shape.size() != 2u) {
        if (err) *err = "Invalid norm/head tensor views";
        return false;
    }
    norm_f32_.clear();
    head_q8_.clear();
    head_q8_scales_.clear();
    use_q8_head_ = false;
    ext_norm_ = *norm_tv;
    ext_head_ = *head_tv;
    norm_tv_ = &ext_norm_;
    head_tv_ = &ext_head_;
    vocab_size_ = static_cast<uint32_t>(head_tv_->shape[0]);
    dim_ = dim;
    hc_mult_ = hc_mult;
    return true;
}

bool Ds41LmHead::forward_last(const float* x_stream,
                              const float* pre_mix,
                              uint32_t B,
                              uint32_t& out_best_token,
                              float& out_best_logit,
                              float temperature,
                              uint64_t rng_seed,
                              std::vector<float>* out_logits,
                              std::string* err) const {
    Ds41SampleParams sp{};
    sp.temperature = temperature;
    return forward_last(x_stream, pre_mix, B, out_best_token, out_best_logit,
                        sp, rng_seed, nullptr, out_logits, err);
}

bool Ds41LmHead::forward_batch(const float* x_stream,
                               const float* pre_mix,
                               uint32_t B,
                               std::vector<float>& out_logits_bv,
                               std::string* err) const {
    if ((!norm_tv_ && norm_f32_.size() != dim_) || (!head_tv_ && !use_q8_head_) || B == 0u) {
        if (err) *err = "Ds41LmHead not initialized or empty batch";
        return false;
    }
    std::vector<float> h_col(static_cast<size_t>(B) * dim_, 0.0f);
    std::vector<float> h_norm(static_cast<size_t>(B) * dim_, 0.0f);
    float pre_default[8]{};
    pre_default[0] = 1.0f;
    for (uint32_t b = 0; b < B; ++b) {
        const float* pb = pre_mix ? (pre_mix + static_cast<size_t>(b) * hc_mult_) : pre_default;
        float* hb = h_col.data() + static_cast<size_t>(b) * dim_;
        const size_t xoff = static_cast<size_t>(b) * hc_mult_ * dim_;
        for (uint32_t s = 0; s < hc_mult_; ++s) {
            ds41_axpy_f32(hb, x_stream + xoff + static_cast<size_t>(s) * dim_, pb[s], dim_);
        }
        if (norm_f32_.size() == dim_) {
            ds41_rmsnorm_f32(hb, norm_f32_.data(), h_norm.data() + static_cast<size_t>(b) * dim_, dim_, 1e-20f);
        } else if (!apply_norm_view(hb, norm_tv_, h_norm.data() + static_cast<size_t>(b) * dim_, dim_, 1e-20f)) {
            if (err) *err = "Unsupported final norm.weight dtype";
            return false;
        }
    }
    if (use_q8_head_) {
        out_logits_bv.resize(static_cast<size_t>(B) * vocab_size_);
        if (dense_backend_ != nullptr &&
            dense_backend_->q8_matvec_batch(head_q8_.data(), head_q8_.size() * sizeof(int8_t),
                                            head_q8_scales_.data(), head_q8_scales_.size() * sizeof(float),
                                            h_norm.data(), dim_, 0u,
                                            out_logits_bv.data(), vocab_size_, 0u, vocab_size_, dim_, B)) {
            return true;
        }
        ds41_q8_64_matvec_batch(head_q8_.data(), head_q8_scales_.data(),
                               h_norm.data(), dim_, 0u,
                               out_logits_bv.data(), vocab_size_, 0u, vocab_size_, dim_, B);
    } else {
        out_logits_bv.assign(static_cast<size_t>(B) * vocab_size_, 0.0f);
        if (!ds41_tensor_matvec_batch(head_tv_, nullptr, h_norm.data(), dim_, 0u,
                                      out_logits_bv.data(), vocab_size_, 0u, vocab_size_, dim_, 0u, B)) {
            if (err) *err = "Unsupported head.weight dtype";
            return false;
        }
    }
    return true;
}

bool Ds41LmHead::forward_greedy_batch(const float* x_stream,
                                      const float* pre_mix,
                                      uint32_t B,
                                      uint32_t* out_best_tokens,
                                      std::string* err) const {
    if ((!norm_tv_ && norm_f32_.size() != dim_) || (!head_tv_ && !use_q8_head_) || B == 0u || !out_best_tokens) {
        if (err) *err = "Ds41LmHead not initialized or invalid greedy batch args";
        return false;
    }
    if (use_q8_head_ && dense_backend_ != nullptr && B <= 9u) {
        std::vector<float> h_col(static_cast<size_t>(B) * dim_, 0.0f);
        std::vector<float> h_norm(static_cast<size_t>(B) * dim_, 0.0f);
        float pre_default[8]{};
        pre_default[0] = 1.0f;
        for (uint32_t b = 0; b < B; ++b) {
            const float* pb = pre_mix ? (pre_mix + static_cast<size_t>(b) * hc_mult_) : pre_default;
            float* hb = h_col.data() + static_cast<size_t>(b) * dim_;
            const size_t xoff = static_cast<size_t>(b) * hc_mult_ * dim_;
            for (uint32_t s = 0; s < hc_mult_; ++s) {
                ds41_axpy_f32(hb, x_stream + xoff + static_cast<size_t>(s) * dim_, pb[s], dim_);
            }
            if (norm_f32_.size() == dim_) {
                ds41_rmsnorm_f32(hb, norm_f32_.data(), h_norm.data() + static_cast<size_t>(b) * dim_, dim_, 1e-20f);
            } else if (!apply_norm_view(hb, norm_tv_, h_norm.data() + static_cast<size_t>(b) * dim_, dim_, 1e-20f)) {
                if (err) *err = "Unsupported final norm.weight dtype";
                return false;
            }
        }
        if (dense_backend_->q8_argmax_batch(head_q8_.data(), head_q8_.size() * sizeof(int8_t),
                                            head_q8_scales_.data(), head_q8_scales_.size() * sizeof(float),
                                            h_norm.data(), dim_, vocab_size_, dim_, B, out_best_tokens, nullptr)) {
            return true;
        }
    }
    std::vector<float> logits;
    if (!forward_batch(x_stream, pre_mix, B, logits, err)) {
        return false;
    }
    for (uint32_t b = 0; b < B; ++b) {
        uint32_t best_id = 0u;
        float best_val = -std::numeric_limits<float>::infinity();
        ds41_argmax_f32(logits.data() + static_cast<size_t>(b) * vocab_size_, vocab_size_, best_id, best_val);
        out_best_tokens[b] = best_id;
    }
    return true;
}

bool Ds41LmHead::sample_from_logits(float* logits,
                                      uint32_t vocab_size,
                                      const Ds41SampleParams& sp,
                                      uint64_t rng_seed,
                                      const std::vector<uint32_t>* recent_tokens,
                                      uint32_t& out_best_token,
                                      float& out_best_logit,
                                      std::vector<float>* out_filtered_probs) {
    if (!logits || vocab_size == 0u) return false;

    if (sp.repeat_penalty > 1.0f && recent_tokens && !recent_tokens->empty()) {
        std::vector<uint32_t> uniq = *recent_tokens;
        std::sort(uniq.begin(), uniq.end());
        uniq.erase(std::unique(uniq.begin(), uniq.end()), uniq.end());
        for (uint32_t tid : uniq) {
            if (tid >= vocab_size) continue;
            float& l = logits[tid];
            l = (l > 0.0f) ? (l / sp.repeat_penalty) : (l * sp.repeat_penalty);
        }
    }

    if (sp.temperature <= 0.0f || sp.top_k == 1u) {
        uint32_t best_id = 0u;
        float best_val = -std::numeric_limits<float>::infinity();
        ds41_argmax_f32(logits, vocab_size, best_id, best_val);
        out_best_token = best_id;
        out_best_logit = best_val;
        if (out_filtered_probs) {
            out_filtered_probs->assign(vocab_size, 0.0f);
            (*out_filtered_probs)[best_id] = 1.0f;
        }
        return true;
    }

    const float inv_temp = 1.0f / std::fmax(sp.temperature, 1e-5f);
    float max_l = -std::numeric_limits<float>::infinity();
    for (uint32_t v = 0; v < vocab_size; ++v) {
        const float z = logits[v] * inv_temp;
        if (z > max_l) max_l = z;
    }

    std::vector<uint32_t> cand_ids;
    if (sp.top_k > 0u && sp.top_k < vocab_size) {
        cand_ids.resize(vocab_size);
        std::iota(cand_ids.begin(), cand_ids.end(), 0u);
        std::partial_sort(cand_ids.begin(), cand_ids.begin() + sp.top_k, cand_ids.end(),
                          [&](uint32_t a, uint32_t b) { return logits[a] > logits[b]; });
        cand_ids.resize(sp.top_k);
    } else if (sp.top_p > 0.0f && sp.top_p < 1.0f) {
        const float tail_floor = max_l - 22.0f;
        for (uint32_t v = 0; v < vocab_size; ++v) {
            if (logits[v] * inv_temp >= tail_floor) cand_ids.push_back(v);
        }
        if (cand_ids.empty()) cand_ids.push_back(0u);
        std::sort(cand_ids.begin(), cand_ids.end(),
                  [&](uint32_t a, uint32_t b) { return logits[a] > logits[b]; });
    } else {
        cand_ids.resize(vocab_size);
        std::iota(cand_ids.begin(), cand_ids.end(), 0u);
    }

    std::vector<float> probs(cand_ids.size());
    double sum_e = 0.0;
    float max_p = 0.0f;
    for (size_t i = 0; i < cand_ids.size(); ++i) {
        const float p = std::exp(logits[cand_ids[i]] * inv_temp - max_l);
        probs[i] = p;
        sum_e += p;
        if (p > max_p) max_p = p;
    }

    if (sp.min_p > 0.0f && max_p > 0.0f) {
        const float thresh = sp.min_p * max_p;
        size_t keep_n = 0u;
        double new_sum = 0.0;
        for (size_t i = 0; i < cand_ids.size(); ++i) {
            if (probs[i] >= thresh) {
                cand_ids[keep_n] = cand_ids[i];
                probs[keep_n] = probs[i];
                new_sum += probs[i];
                ++keep_n;
            }
        }
        if (keep_n > 0u) {
            cand_ids.resize(keep_n);
            probs.resize(keep_n);
            sum_e = new_sum;
        }
    }

    if (sp.top_p > 0.0f && sp.top_p < 1.0f && sum_e > 0.0) {
        if (sp.top_k > 0u && sp.top_k < vocab_size) {
            std::vector<size_t> ord(cand_ids.size());
            std::iota(ord.begin(), ord.end(), 0u);
            std::sort(ord.begin(), ord.end(), [&](size_t a, size_t b) { return probs[a] > probs[b]; });
            std::vector<uint32_t> s_ids(cand_ids.size());
            std::vector<float> s_pr(probs.size());
            for (size_t i = 0; i < ord.size(); ++i) {
                s_ids[i] = cand_ids[ord[i]];
                s_pr[i] = probs[ord[i]];
            }
            cand_ids.swap(s_ids);
            probs.swap(s_pr);
        }
        const double cutoff = static_cast<double>(sp.top_p) * sum_e;
        double cum = 0.0;
        size_t cut = 0u;
        for (; cut < cand_ids.size(); ++cut) {
            cum += probs[cut];
            if (cum >= cutoff) {
                ++cut;
                break;
            }
        }
        if (cut > 0u && cut < cand_ids.size()) {
            cand_ids.resize(cut);
            probs.resize(cut);
            sum_e = cum;
        }
    }

    if (out_filtered_probs) {
        out_filtered_probs->assign(vocab_size, 0.0f);
        const float inv_s = (sum_e > 0.0) ? static_cast<float>(1.0 / sum_e) : 0.0f;
        for (size_t i = 0; i < cand_ids.size(); ++i) {
            (*out_filtered_probs)[cand_ids[i]] = probs[i] * inv_s;
        }
    }

    uint64_t rng = (rng_seed ^ (static_cast<uint64_t>(sp.seed_lo) << 32));
    if (rng == 0ull) rng = 0x9E3779B97F4A7C15ull;
    rng ^= rng >> 12; rng ^= rng << 25; rng ^= rng >> 27;
    const double u = static_cast<double>((rng * 0x2545F4914F6CDD1Dull) >> 11) * (1.0 / 9007199254740992.0);
    double target = u * sum_e;
    uint32_t chosen = cand_ids.back();
    for (size_t i = 0; i < cand_ids.size(); ++i) {
        target -= static_cast<double>(probs[i]);
        if (target <= 0.0) {
            chosen = cand_ids[i];
            break;
        }
    }
    out_best_token = chosen;
    out_best_logit = logits[chosen];
    return true;
}

bool Ds41LmHead::forward_last(const float* x_stream,
                              const float* pre_mix,
                              uint32_t B,
                              uint32_t& out_best_token,
                              float& out_best_logit,
                              const Ds41SampleParams& sp,
                              uint64_t rng_seed,
                              const std::vector<uint32_t>* recent_tokens,
                              std::vector<float>* out_logits,
                              std::string* err) const {
    if ((!norm_tv_ && norm_f32_.size() != dim_) || (!head_tv_ && !use_q8_head_) || B == 0u) {
        if (err) *err = "Ds41LmHead not initialized or empty batch";
        return false;
    }
    const size_t last_off = static_cast<size_t>(B - 1u) * hc_mult_ * dim_;
    float pre_default[8]{};
    pre_default[0] = 1.0f;
    const float* pre_last = pre_mix ? (pre_mix + static_cast<size_t>(B - 1u) * hc_mult_) : pre_default;

    std::vector<float> h_last(dim_, 0.0f);
    for (uint32_t s = 0; s < hc_mult_; ++s) {
        ds41_axpy_f32(h_last.data(), x_stream + last_off + static_cast<size_t>(s) * dim_, pre_last[s], dim_);
    }
    std::vector<float> h_norm(dim_, 0.0f);
    if (norm_f32_.size() == dim_) {
        ds41_rmsnorm_f32(h_last.data(), norm_f32_.data(), h_norm.data(), dim_, 1e-20f);
    } else if (!apply_norm_view(h_last.data(), norm_tv_, h_norm.data(), dim_, 1e-20f)) {
        if (err) *err = "Unsupported final norm.weight dtype";
        return false;
    }

    std::vector<float> local_logits;
    std::vector<float>& logits = out_logits ? *out_logits : local_logits;
    if (use_q8_head_) {
        logits.resize(vocab_size_);
        if (dense_backend_ == nullptr ||
            !dense_backend_->q8_matvec_batch(head_q8_.data(), head_q8_.size() * sizeof(int8_t),
                                             head_q8_scales_.data(), head_q8_scales_.size() * sizeof(float),
                                             h_norm.data(), dim_, 0u,
                                             logits.data(), vocab_size_, 0u, vocab_size_, dim_, 1u)) {
            ds41_q8_64_matvec_batch(head_q8_.data(), head_q8_scales_.data(),
                                   h_norm.data(), dim_, 0u,
                                   logits.data(), vocab_size_, 0u, vocab_size_, dim_, 1u);
        }
    } else {
        logits.assign(vocab_size_, 0.0f);
        if (!ds41_tensor_matvec_batch(head_tv_, nullptr, h_norm.data(), dim_, 0u,
                                      logits.data(), vocab_size_, 0u, vocab_size_, dim_, 0u, 1u)) {
            if (err) *err = "Unsupported head.weight dtype";
            return false;
        }
    }

    return sample_from_logits(logits.data(), vocab_size_, sp, rng_seed, recent_tokens,
                              out_best_token, out_best_logit, nullptr);
}

bool load_ds41_embed_tokens(const std::string& model_dir,
                            const std::vector<uint32_t>& token_ids,
                            uint32_t dim,
                            uint32_t hc_mult,
                            std::vector<float>& out_x_stream,
                            std::string* err) {
    Ds41EmbedTable tbl;
    if (!tbl.load(model_dir, err)) return false;
    return tbl.embed_tokens(token_ids.data(), static_cast<uint32_t>(token_ids.size()), dim, hc_mult, out_x_stream, err);
}

} // namespace strix::ds41
