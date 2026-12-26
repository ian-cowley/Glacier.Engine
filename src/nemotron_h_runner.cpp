#include "nemotron_h_runner.h"
#include "strix/speculative_drafter.h"

#ifndef STRIX_DEFAULT_SHADER_DIR
#define STRIX_DEFAULT_SHADER_DIR "build/shaders"
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <vector>

namespace strix {

namespace {

inline double now_ms() {
    using clk = std::chrono::steady_clock;
    return std::chrono::duration<double, std::milli>(clk::now().time_since_epoch()).count();
}

inline float fp16_to_f32(uint16_t h) noexcept {
    const uint32_t sign = (static_cast<uint32_t>(h & 0x8000u)) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t man = h & 0x03FFu;
    uint32_t bits = 0;
    if (exp == 0u) {
        if (man == 0u) {
            bits = sign;
        } else {
            exp = 127u - 14u;
            while ((man & 0x0400u) == 0u) {
                man <<= 1;
                --exp;
            }
            man &= 0x03FFu;
            bits = sign | (exp << 23) | (man << 13);
        }
    } else if (exp == 31u) {
        bits = sign | 0x7F800000u | (man << 13);
    } else {
        bits = sign | ((exp + (127u - 15u)) << 23) | (man << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

inline float bf16_to_f32(uint16_t b) noexcept {
    uint32_t bits = static_cast<uint32_t>(b) << 16;
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

inline void dequant_q8_0_row(const uint8_t* src, int32_t dim, float* dst) noexcept {
    const int32_t nb = dim / 32;
    for (int32_t b = 0; b < nb; ++b) {
        const uint8_t* blk = src + static_cast<size_t>(b) * 34u;
        uint16_t d_bits = 0;
        std::memcpy(&d_bits, blk, 2);
        const float d = fp16_to_f32(d_bits);
        const auto* qs = reinterpret_cast<const int8_t*>(blk + 2);
        float* o = dst + b * 32;
        for (int i = 0; i < 32; ++i) {
            o[i] = d * static_cast<float>(qs[i]);
        }
    }
}

inline void extract_embd_row_generic(GgmlType type, const uint8_t* base, int32_t tok_id, int32_t dim, float* dst) noexcept {
    if (!base || !dst || tok_id < 0 || dim <= 0) return;
    if (type == GgmlType::Q5_0) {
        const size_t row_bytes = static_cast<size_t>(dim / 32) * 22u;
        dequant_q5_0_row(base + static_cast<size_t>(tok_id) * row_bytes, dim, dst);
        return;
    }
    if (type == GgmlType::Q8_0) {
        const size_t row_bytes = static_cast<size_t>(dim / 32) * 34u;
        dequant_q8_0_row(base + static_cast<size_t>(tok_id) * row_bytes, dim, dst);
        return;
    }
    if (type == GgmlType::F32) {
        const size_t row_bytes = static_cast<size_t>(dim) * sizeof(float);
        std::memcpy(dst, base + static_cast<size_t>(tok_id) * row_bytes, row_bytes);
        return;
    }
    if (type == GgmlType::F16) {
        const auto* row = reinterpret_cast<const uint16_t*>(base + static_cast<size_t>(tok_id) * static_cast<size_t>(dim) * 2u);
        for (int32_t i = 0; i < dim; ++i) dst[i] = fp16_to_f32(row[i]);
        return;
    }
    if (type == GgmlType::BF16) {
        const auto* row = reinterpret_cast<const uint16_t*>(base + static_cast<size_t>(tok_id) * static_cast<size_t>(dim) * 2u);
        for (int32_t i = 0; i < dim; ++i) dst[i] = bf16_to_f32(row[i]);
        return;
    }
    std::memset(dst, 0, static_cast<size_t>(dim) * sizeof(float));
}

inline int32_t sample_logits_cpu(const float* logits, int32_t vocab_size,
                                 float temperature, int32_t top_k, float top_p,
                                 uint64_t* rng_state) {
    if (!logits || vocab_size <= 0) return 0;
    if (temperature <= 0.0f) {
        int32_t best = 0;
        float best_v = logits[0];
        for (int32_t i = 1; i < vocab_size; ++i) {
            if (logits[i] > best_v) {
                best_v = logits[i];
                best = i;
            }
        }
        return best;
    }
    const int32_t k = (top_k > 0 && top_k < vocab_size) ? top_k : std::min<int32_t>(vocab_size, 40);
    std::vector<std::pair<float, int32_t>> cand;
    cand.reserve(static_cast<size_t>(vocab_size));
    for (int32_t i = 0; i < vocab_size; ++i) {
        cand.emplace_back(logits[i], i);
    }
    std::nth_element(cand.begin(), cand.begin() + k, cand.end(),
                     [](const auto& a, const auto& b) { return a.first > b.first; });
    cand.resize(static_cast<size_t>(k));
    std::sort(cand.begin(), cand.end(),
              [](const auto& a, const auto& b) { return a.first > b.first; });

    const float inv_t = 1.0f / temperature;
    const float max_l = cand[0].first;
    std::vector<float> probs(cand.size());
    float sum = 0.0f;
    for (size_t i = 0; i < cand.size(); ++i) {
        probs[i] = std::exp((cand[i].first - max_l) * inv_t);
        sum += probs[i];
    }
    const float inv_sum = 1.0f / std::max(sum, 1e-12f);
    for (float& p : probs) p *= inv_sum;

    size_t keep = probs.size();
    if (top_p > 0.0f && top_p < 1.0f) {
        float cum = 0.0f;
        for (size_t i = 0; i < probs.size(); ++i) {
            cum += probs[i];
            if (cum >= top_p) {
                keep = i + 1;
                break;
            }
        }
    }
    float keep_sum = 0.0f;
    for (size_t i = 0; i < keep; ++i) keep_sum += probs[i];

    uint64_t x = rng_state ? *rng_state : 0x9E3779B97F4A7C15ULL;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    if (rng_state) *rng_state = x;
    const double u = static_cast<double>((x * 2685821657736338717ULL) >> 11) * (1.0 / 9007199254740992.0);
    const float target = static_cast<float>(u) * keep_sum;
    float acc = 0.0f;
    for (size_t i = 0; i < keep; ++i) {
        acc += probs[i];
        if (acc >= target) return cand[i].second;
    }
    return cand[keep - 1].second;
}

// Push-constant structs matching GLSL std430 layouts exactly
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

struct PcArgmax {
    uint64_t logits_addr;
    uint64_t out_ids_addr;
    uint64_t out_vals_addr;
    uint32_t n_cols;
    uint32_t batch;
};
static_assert(sizeof(PcArgmax) == 32);

struct PcMamba2 {
    uint64_t a_addr;
    uint64_t b_addr;
    uint64_t c_addr;
    uint64_t d_addr;
    uint64_t e_addr;
    uint64_t f_addr;
    uint64_t g_addr;
    uint32_t batch;
    uint32_t p0;
    uint32_t p1;
    uint32_t p2;
    uint32_t p3;
    uint32_t p4;
    float    eps;
    uint32_t _pad;
};
static_assert(sizeof(PcMamba2) == 88);

struct PcMamba2Verify {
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
    uint32_t batch;
    uint32_t p0;
    uint32_t p1;
    uint32_t p2;
    uint32_t p3;
    uint32_t p4;
    uint32_t path_pack0;
    uint32_t path_pack1;
    uint32_t path_pack2;
    uint32_t path_pack3;
    uint32_t _pad0;
    uint32_t _pad1;
};
static_assert(sizeof(PcMamba2Verify) == 128);

struct PcNemotronMoe {
    uint64_t a_addr;
    uint64_t b_addr;
    uint64_t c_addr;
    uint64_t d_addr;
    uint64_t e_addr;
    uint64_t f_addr;
    uint64_t g_addr;
    uint64_t h_addr;
    uint64_t exp_stride;
    uint32_t K;
    uint32_t N;
    uint32_t batch;
    uint32_t n_experts;
    uint32_t top_k;
    float    w_scale;
    uint32_t flags;
    uint32_t _pad;
};
static_assert(sizeof(PcNemotronMoe) == 104);

struct PcNemotronOps {
    uint64_t a_addr;
    uint64_t b_addr;
    uint64_t c_addr;
    uint64_t d_addr;
    uint64_t e_addr;
    uint64_t f_addr;
    uint64_t ctrl_addr;
    uint32_t p0;
    uint32_t p1;
    uint32_t p2;
    uint32_t p3;
    float    f0;
    uint32_t _pad;
};
static_assert(sizeof(PcNemotronOps) == 80);

inline bool parse_env_bool(const char* name, bool def_val) {
    const char* v = std::getenv(name);
    if (!v || v[0] == '\0') return def_val;
    if (v[0] == '0' || v[0] == 'f' || v[0] == 'F' || v[0] == 'n' || v[0] == 'N') return false;
    return true;
}

} // namespace

// ============================================================================
// Pure CPU Helpers (unit-testable without Vulkan ICD)
// ============================================================================

void dequant_q5_0_row(const uint8_t* src, int32_t dim, float* dst) noexcept {
    if (!src || !dst || dim <= 0) return;
    const int32_t nb = dim / 32;
    for (int32_t b = 0; b < nb; ++b) {
        const uint8_t* blk = src + static_cast<size_t>(b) * 22u;
        uint16_t d_bits = 0;
        std::memcpy(&d_bits, blk, 2);
        const float d = fp16_to_f32(d_bits);
        uint32_t qh = 0;
        std::memcpy(&qh, blk + 2, 4);
        const uint8_t* qs = blk + 6;
        float* o = dst + b * 32;
        for (int j = 0; j < 16; ++j) {
            const uint8_t byte = qs[j];
            const int q0 = static_cast<int>((byte & 0x0Fu) | (((qh >> j) & 1u) << 4u)) - 16;
            const int q1 = static_cast<int>((byte >> 4u)   | (((qh >> (j + 16)) & 1u) << 4u)) - 16;
            o[j]      = d * static_cast<float>(q0);
            o[j + 16] = d * static_cast<float>(q1);
        }
    }
}

void nemotron_h_router_topk_cpu(const float* logits,
                                const float* bias,
                                int32_t n_experts,
                                int32_t top_k,
                                bool norm_weights,
                                float w_scale,
                                uint32_t* out_ids,
                                float* out_weights) noexcept {
    if (!logits || !out_ids || !out_weights || n_experts <= 0 || top_k <= 0) return;
    std::vector<float> prob(static_cast<size_t>(n_experts));
    std::vector<float> sel(static_cast<size_t>(n_experts));
    for (int32_t e = 0; e < n_experts; ++e) {
        const float p = 1.0f / (1.0f + std::exp(-logits[e]));
        prob[e] = p;
        sel[e]  = p + (bias ? bias[e] : 0.0f);
    }
    float wsum = 0.0f;
    for (int32_t k = 0; k < top_k; ++k) {
        int32_t best = 0;
        float best_v = -3.4e38f;
        for (int32_t e = 0; e < n_experts; ++e) {
            if (sel[e] > best_v) {
                best_v = sel[e];
                best   = e;
            }
        }
        out_ids[k] = static_cast<uint32_t>(best);
        sel[best]  = -3.4e38f;
        wsum += prob[best];
    }
    const float inv_sum = norm_weights ? (1.0f / std::max(wsum, 6.103515625e-5f)) : 1.0f;
    const float scale   = inv_sum * w_scale;
    for (int32_t k = 0; k < top_k; ++k) {
        out_weights[k] = prob[out_ids[k]] * scale;
    }
}

// ============================================================================
// NemotronHConfig::from_archive
// ============================================================================

bool NemotronHConfig::from_archive(const GgufArchive& archive,
                                   int32_t max_seq_len,
                                   int32_t max_batch,
                                   bool kv_int8,
                                   NemotronHConfig& out_cfg,
                                   std::string* err) {
    out_cfg = {};
    const std::string arch = archive.get_str("general.architecture");
    if (arch != "nemotron_h_moe" && arch != "nemotron_h") {
        if (err) *err = "Expected general.architecture == 'nemotron_h_moe' or 'nemotron_h', got '" + arch + "'";
        return false;
    }
    out_cfg.arch_name  = arch;
    out_cfg.model_name = archive.get_str("general.name", arch);
    const std::string p = arch + ".";

    out_cfg.n_layers       = static_cast<int32_t>(archive.get_u32(p + "block_count", 0));
    out_cfg.d_model        = static_cast<int32_t>(archive.get_u32(p + "embedding_length", 0));
    out_cfg.context_length = static_cast<int32_t>(archive.get_u32(p + "context_length", 1048576));
    out_cfg.rms_eps        = archive.get_f32(p + "attention.layer_norm_rms_epsilon", 1e-5f);
    out_cfg.n_heads        = static_cast<int32_t>(archive.get_u32(p + "attention.head_count", 0));
    out_cfg.head_dim       = static_cast<int32_t>(archive.get_u32(p + "attention.key_length", 128));

    if (out_cfg.n_layers <= 0 || out_cfg.d_model <= 0 || (out_cfg.d_model % 32) != 0) {
        if (err) *err = "Invalid nemotron_h dimensions (n_layers=" + std::to_string(out_cfg.n_layers) +
                        ", d_model=" + std::to_string(out_cfg.d_model) + ")";
        return false;
    }

    // Per-layer arrays (fall back to scalar if single-valued)
    auto read_per_layer_u32 = [&](const std::string& key, int32_t fallback) -> std::vector<int32_t> {
        std::vector<int32_t> res(static_cast<size_t>(out_cfg.n_layers), fallback);
        auto uarr = archive.get_u32_arr(key);
        if (!uarr.empty()) {
            for (int32_t i = 0; i < out_cfg.n_layers && i < static_cast<int32_t>(uarr.size()); ++i) {
                res[i] = static_cast<int32_t>(uarr[i]);
            }
            return res;
        }
        auto iarr = archive.get_i32_arr(key);
        if (!iarr.empty()) {
            for (int32_t i = 0; i < out_cfg.n_layers && i < static_cast<int32_t>(iarr.size()); ++i) {
                res[i] = iarr[i];
            }
            return res;
        }
        if (archive.has_kv(key)) {
            int32_t scalar = static_cast<int32_t>(archive.get_u32(key, static_cast<uint32_t>(fallback)));
            std::fill(res.begin(), res.end(), scalar);
        }
        return res;
    };

    out_cfg.n_kv_heads_per_layer = read_per_layer_u32(p + "attention.head_count_kv", 0);
    out_cfg.ffn_len_per_layer    = read_per_layer_u32(p + "feed_forward_length", 0);

    // Mamba-2 SSM parameters
    out_cfg.ssm_d_conv  = static_cast<int32_t>(archive.get_u32(p + "ssm.conv_kernel", 4));
    out_cfg.ssm_d_state = static_cast<int32_t>(archive.get_u32(p + "ssm.state_size", 128));
    out_cfg.ssm_n_group = static_cast<int32_t>(archive.get_u32(p + "ssm.group_count", 8));
    out_cfg.ssm_d_inner = static_cast<int32_t>(archive.get_u32(p + "ssm.inner_size", 4096));
    out_cfg.ssm_n_head  = static_cast<int32_t>(archive.get_u32(p + "ssm.time_step_rank", 64));

    // MoE parameters
    out_cfg.n_experts            = static_cast<int32_t>(archive.get_u32(p + "expert_count", 0));
    out_cfg.n_experts_used       = static_cast<int32_t>(archive.get_u32(p + "expert_used_count", 0));
    out_cfg.moe_ffn              = static_cast<int32_t>(archive.get_u32(p + "expert_feed_forward_length", 0));
    out_cfg.shared_ffn           = static_cast<int32_t>(archive.get_u32(p + "expert_shared_feed_forward_length", 0));
    out_cfg.expert_weights_norm  = archive.get_bool(p + "expert_weights_norm", true);
    out_cfg.expert_weights_scale = archive.get_f32(p + "expert_weights_scale", 1.0f);

    const auto* emb_t = archive.find_tensor("token_embd.weight");
    out_cfg.vocab_size = static_cast<int32_t>(archive.get_u32(p + "vocab_size", emb_t ? static_cast<uint32_t>(emb_t->ne[1]) : 0u));
    if (out_cfg.vocab_size <= 0 && emb_t) {
        out_cfg.vocab_size = static_cast<int32_t>(emb_t->ne[1]);
    }

    // Classify every block and assign compact state slots
    out_cfg.layer_kind.resize(static_cast<size_t>(out_cfg.n_layers));
    out_cfg.mamba_slot.assign(static_cast<size_t>(out_cfg.n_layers), -1);
    out_cfg.attn_slot.assign(static_cast<size_t>(out_cfg.n_layers), -1);

    for (int32_t il = 0; il < out_cfg.n_layers; ++il) {
        if (out_cfg.n_kv_heads_per_layer[il] > 0) {
            out_cfg.layer_kind[il] = NemotronHLayerKind::Attention;
            out_cfg.attn_slot[il]  = out_cfg.n_attn_layers++;
        } else if (out_cfg.ffn_len_per_layer[il] == 0) {
            out_cfg.layer_kind[il] = NemotronHLayerKind::Mamba2;
            out_cfg.mamba_slot[il] = out_cfg.n_mamba_layers++;
        } else {
            const std::string gate_name = "blk." + std::to_string(il) + ".ffn_gate_inp.weight";
            if (out_cfg.n_experts > 0 && archive.find_tensor(gate_name) != nullptr) {
                out_cfg.layer_kind[il] = NemotronHLayerKind::MoeFfn;
                ++out_cfg.n_moe_layers;
            } else {
                out_cfg.layer_kind[il] = NemotronHLayerKind::DenseFfn;
                ++out_cfg.n_dense_layers;
            }
        }
    }

    out_cfg.max_seq_len = std::max<int32_t>(64, max_seq_len);
    out_cfg.max_batch   = std::clamp<int32_t>(max_batch, 1, 128);
    out_cfg.kv_int8     = kv_int8;
    return true;
}

// ============================================================================
// NemotronHRunner Lifecycle
// ============================================================================

NemotronHRunner::~NemotronHRunner() {
    destroy();
}

void NemotronHRunner::destroy_pipelines() {
#if STRIX_HAS_VULKAN
    auto d = [&](VkComputePipeline& p) { rt_.destroy_pipeline(p); };
    d(pipes_.quantize_q8_1);
    d(pipes_.argmax);
    for (int i = 0; i < 3; ++i) {
        d(pipes_.gemv_q5_0_fp32[i]);
        d(pipes_.gemv_q5_0_dp4a[i]);
        d(pipes_.gemv_q8_0_fp32[i]);
        d(pipes_.gemv_q8_0_dp4a[i]);
        d(pipes_.gemv_q4_k_dp4a[i]);
        d(pipes_.gemv_q5_k_dp4a[i]);
        d(pipes_.gemv_q6_k_dp4a[i]);
        d(pipes_.gemv_bf16[i]);
        d(pipes_.gemv_f32[i]);
    }
    d(pipes_.gemm_wmma_q5_0);
    d(pipes_.gemm_wmma_q8_0);
    d(pipes_.gemm_wmma_q4_k);
    d(pipes_.gemm_wmma_q5_k);
    d(pipes_.gemm_wmma_q6_k);
    d(pipes_.mamba_conv1d);
    d(pipes_.mamba_ssm_scan);
    d(pipes_.mamba_group_norm);
    d(pipes_.mamba_conv1d_verify);
    d(pipes_.mamba_ssm_scan_verify);
    d(pipes_.mamba_commit_conv);
    d(pipes_.mamba_commit_ssm);
    d(pipes_.moe_router);
    d(pipes_.moe_up_q5_0_fp32);
    d(pipes_.moe_up_q5_0_dp4a);
    d(pipes_.moe_down_q5_0_fp32);
    d(pipes_.moe_down_q5_0_dp4a);
    d(pipes_.moe_down_q8_0_fp32);
    d(pipes_.moe_down_q8_0_dp4a);
    d(pipes_.moe_group_sort);
    d(pipes_.moe_up_q5_0_grp);
    d(pipes_.moe_down_q5_0_grp);
    d(pipes_.moe_down_q8_0_grp);
    d(pipes_.moe_combine);
    d(pipes_.op_rmsnorm);
    d(pipes_.op_relu2);
    d(pipes_.op_add);
    d(pipes_.op_add2);
    d(pipes_.op_kv_write);
    d(pipes_.op_nope_attn);
#endif
}

void NemotronHRunner::destroy() {
#if STRIX_HAS_METAL
    destroy_metal();
#endif
#if STRIX_HAS_VULKAN
    if (rt_.device() != VK_NULL_HANDLE) {
        rt_.wait_idle();
        if (work_cb_ != VK_NULL_HANDLE)   { rt_.free_command_buffer(work_cb_);   work_cb_ = VK_NULL_HANDLE; }
        if (single_cb_ != VK_NULL_HANDLE) { rt_.free_command_buffer(single_cb_); single_cb_ = VK_NULL_HANDLE; }
        destroy_pipelines();
    }
    sc_.conv_state.clear();
    sc_.ssm_state.clear();
    sc_.verify_conv_in.clear();
    sc_.verify_dA.clear();
    sc_.verify_x_dt.clear();
    sc_.verify_B.clear();
    sc_.k_cache.clear();
    sc_.v_cache.clear();
    sc_.k_scale.clear();
    sc_.v_scale.clear();
    sc_.state_arena.destroy();
    weight_arena_.destroy();
    rt_.destroy();
#endif
    layers_.clear();
    archive_.close();
    tok_embd_host_ptr_ = nullptr;
    single_cb_valid_   = false;
    initialized_       = false;
    cur_pos_           = 0;
    verify_pending_    = false;
    verify_start_pos_  = 0;
    verify_count_      = 0;
    verify_max_batch_  = 0;
    spec_stats_        = {};
}

bool NemotronHRunner::init_pipelines(const std::string& shader_dir, std::string* err) {
#if !STRIX_HAS_VULKAN
    (void)shader_dir;
    if (err) *err = "NemotronHRunner requires Vulkan backend (STRIX_HAS_VULKAN=1)";
    return false;
#else
    const std::string dir = shader_dir.empty() ? std::string(STRIX_DEFAULT_SHADER_DIR) : shader_dir;
    const uint32_t sg = rt_.caps().has_subgroup_size_ctrl ? 32u : 0u;

    auto load = [&](VkComputePipeline& dst, const char* name, uint32_t pc_bytes,
                    const std::vector<VkSpecEntry>& specs = {}) -> bool {
        const std::string path = dir + "/" + name + ".spv";
        dst = rt_.create_pipeline_from_file(path, pc_bytes, sg, specs, err);
        return dst.valid();
    };

    if (!load(pipes_.quantize_q8_1, "quantize_q8_1", sizeof(PcQuantQ8))) return false;
    if (!load(pipes_.argmax,        "argmax",        sizeof(PcArgmax)))  return false;

    const uint32_t bs[3] = {1u, 4u, 8u};
    for (int i = 0; i < 3; ++i) {
        const uint32_t b = bs[i];
        if (!load(pipes_.gemv_q5_0_fp32[i], "gemv_q5_0", sizeof(PcGemvQ), {{0, b}, {1, 0u}})) return false;
        if (!load(pipes_.gemv_q5_0_dp4a[i], "gemv_q5_0", sizeof(PcGemvQ), {{0, b}, {1, 1u}})) return false;
        if (!load(pipes_.gemv_q8_0_fp32[i], "gemv_q8_0", sizeof(PcGemvQ), {{0, b}, {1, 0u}})) return false;
        if (!load(pipes_.gemv_q8_0_dp4a[i], "gemv_q8_0", sizeof(PcGemvQ), {{0, b}, {1, 1u}})) return false;
        if (!load(pipes_.gemv_q4_k_dp4a[i], "gemv_q4_k", sizeof(PcGemvQ), {{0, b}, {1, 0u}, {2, 1u}})) return false;
        if (!load(pipes_.gemv_q5_k_dp4a[i], "gemv_q5_k", sizeof(PcGemvQ), {{0, b}, {1, 1u}})) return false;
        if (!load(pipes_.gemv_q6_k_dp4a[i], "gemv_q6_k", sizeof(PcGemvQ), {{0, b}, {1, 1u}})) return false;
        if (!load(pipes_.gemv_bf16[i],      "gemv_bf16", sizeof(PcGemvF), {{0, b}})) return false;
        if (!load(pipes_.gemv_f32[i],       "gemv_f32",  sizeof(PcGemvF), {{0, b}})) return false;
    }

    if (rt_.caps().has_coop_matrix_f16) {
        if (!load(pipes_.gemm_wmma_q5_0, "gemm_wmma_q5_0", sizeof(PcGemvQ))) return false;
        if (!load(pipes_.gemm_wmma_q8_0, "gemm_wmma_q8_0", sizeof(PcGemvQ))) return false;
        if (!load(pipes_.gemm_wmma_q4_k, "gemm_wmma_q4_k", sizeof(PcGemvQ))) return false;
        if (!load(pipes_.gemm_wmma_q5_k, "gemm_wmma_q5_k", sizeof(PcGemvQ))) return false;
        if (!load(pipes_.gemm_wmma_q6_k, "gemm_wmma_q6_k", sizeof(PcGemvQ))) return false;
    }

    if (!load(pipes_.mamba_conv1d,     "nemotron_h_mamba2", sizeof(PcMamba2), {{0, 0u}})) return false;
    if (!load(pipes_.mamba_ssm_scan,   "nemotron_h_mamba2", sizeof(PcMamba2), {{0, 1u}})) return false;
    if (!load(pipes_.mamba_group_norm, "nemotron_h_mamba2", sizeof(PcMamba2), {{0, 2u}})) return false;
    if (!load(pipes_.mamba_conv1d_verify,   "nemotron_h_mamba2_verify", sizeof(PcMamba2Verify), {{0, 0u}})) return false;
    if (!load(pipes_.mamba_ssm_scan_verify, "nemotron_h_mamba2_verify", sizeof(PcMamba2Verify), {{0, 1u}})) return false;
    if (!load(pipes_.mamba_commit_conv,     "nemotron_h_mamba2_verify", sizeof(PcMamba2Verify), {{0, 2u}})) return false;
    if (!load(pipes_.mamba_commit_ssm,      "nemotron_h_mamba2_verify", sizeof(PcMamba2Verify), {{0, 3u}})) return false;

    if (!load(pipes_.moe_router,         "nemotron_h_moe", sizeof(PcNemotronMoe), {{0, 0u}, {1, 0u}})) return false;
    if (!load(pipes_.moe_up_q5_0_fp32,   "nemotron_h_moe", sizeof(PcNemotronMoe), {{0, 1u}, {1, 0u}})) return false;
    if (!load(pipes_.moe_up_q5_0_dp4a,   "nemotron_h_moe", sizeof(PcNemotronMoe), {{0, 1u}, {1, 1u}})) return false;
    if (!load(pipes_.moe_down_q5_0_fp32, "nemotron_h_moe", sizeof(PcNemotronMoe), {{0, 2u}, {1, 0u}})) return false;
    if (!load(pipes_.moe_down_q5_0_dp4a, "nemotron_h_moe", sizeof(PcNemotronMoe), {{0, 2u}, {1, 1u}})) return false;
    if (!load(pipes_.moe_down_q8_0_fp32, "nemotron_h_moe", sizeof(PcNemotronMoe), {{0, 3u}, {1, 0u}})) return false;
    if (!load(pipes_.moe_down_q8_0_dp4a, "nemotron_h_moe", sizeof(PcNemotronMoe), {{0, 3u}, {1, 1u}})) return false;
    if (!load(pipes_.moe_group_sort,     "nemotron_h_moe", sizeof(PcNemotronMoe), {{0, 4u}, {1, 0u}})) return false;
    if (!load(pipes_.moe_up_q5_0_grp,    "nemotron_h_moe", sizeof(PcNemotronMoe), {{0, 5u}, {1, 1u}})) return false;
    if (!load(pipes_.moe_down_q5_0_grp,  "nemotron_h_moe", sizeof(PcNemotronMoe), {{0, 6u}, {1, 1u}})) return false;
    if (!load(pipes_.moe_down_q8_0_grp,  "nemotron_h_moe", sizeof(PcNemotronMoe), {{0, 7u}, {1, 1u}})) return false;
    if (!load(pipes_.moe_combine,        "nemotron_h_moe", sizeof(PcNemotronMoe), {{0, 8u}, {1, 0u}})) return false;

    const uint32_t kv_i8 = cfg_.kv_int8 ? 1u : 0u;
    if (!load(pipes_.op_rmsnorm,   "nemotron_h_ops", sizeof(PcNemotronOps), {{0, 0u}, {1, kv_i8}})) return false;
    if (!load(pipes_.op_relu2,     "nemotron_h_ops", sizeof(PcNemotronOps), {{0, 1u}, {1, kv_i8}})) return false;
    if (!load(pipes_.op_add,       "nemotron_h_ops", sizeof(PcNemotronOps), {{0, 2u}, {1, kv_i8}})) return false;
    if (!load(pipes_.op_add2,      "nemotron_h_ops", sizeof(PcNemotronOps), {{0, 3u}, {1, kv_i8}})) return false;
    if (!load(pipes_.op_kv_write,  "nemotron_h_ops", sizeof(PcNemotronOps), {{0, 4u}, {1, kv_i8}})) return false;
    if (!load(pipes_.op_nope_attn, "nemotron_h_ops", sizeof(PcNemotronOps), {{0, 5u}, {1, kv_i8}})) return false;

    return true;
#endif
}

bool NemotronHRunner::alloc_scratch(std::string* err) {
#if !STRIX_HAS_VULKAN
    if (err) *err = "Vulkan backend disabled";
    return false;
#else
    const size_t mb   = static_cast<size_t>(cfg_.max_batch);
    const size_t D    = static_cast<size_t>(cfg_.d_model);
    const size_t topk = static_cast<size_t>(std::max<int32_t>(1, cfg_.n_experts_used));
    const size_t F    = static_cast<size_t>(std::max<int32_t>(32, cfg_.moe_ffn));
    const size_t SF   = static_cast<size_t>(std::max<int32_t>(32, cfg_.shared_ffn));
    const size_t max_q8_k = std::max<size_t>({D, static_cast<size_t>(cfg_.ssm_d_inner), SF,
                                              static_cast<size_t>(cfg_.n_heads) * static_cast<size_t>(cfg_.head_dim),
                                              topk * F});

    sc_.state_arena.init(&rt_, 256ULL * 1024ULL * 1024ULL, /*host_cached=*/false, /*device_only=*/false);

    auto alloc_z = [&](size_t bytes) { return sc_.state_arena.alloc_zeroed(std::max<size_t>(bytes, 256u)); };
    auto alloc_h = [&](size_t bytes) { return sc_.state_arena.alloc_host_zeroed(std::max<size_t>(bytes, 256u)); };

    sc_.step_ctrl = alloc_h(sizeof(StepControlBlock));
    sc_.x_res     = alloc_h(mb * D * sizeof(float));
    sc_.norm_out  = alloc_z(mb * D * sizeof(float));
    sc_.q8_q      = alloc_z(mb * max_q8_k);
    sc_.q8_ds     = alloc_z(mb * (max_q8_k / 32u) * 8u);

    // Mamba-2
    const size_t conv_dim = static_cast<size_t>(cfg_.ssm_conv_dim());
    const size_t in_dim   = static_cast<size_t>(cfg_.ssm_in_proj_dim());
    const size_t d_inner  = static_cast<size_t>(cfg_.ssm_d_inner);
    const size_t d_state  = static_cast<size_t>(cfg_.ssm_d_state);
    sc_.zx_bc_dt = alloc_z(mb * in_dim * sizeof(float));
    sc_.conv_out = alloc_z(mb * conv_dim * sizeof(float));
    sc_.mamba_y  = alloc_z(mb * d_inner * sizeof(float));
    sc_.proj_out = alloc_z(mb * D * sizeof(float));

    verify_max_batch_ = std::min<int32_t>(cfg_.max_batch, kVerifyMaxTokens);
    const size_t vmb  = static_cast<size_t>(std::max<int32_t>(1, verify_max_batch_));

    sc_.conv_state.resize(static_cast<size_t>(cfg_.n_mamba_layers));
    sc_.ssm_state.resize(static_cast<size_t>(cfg_.n_mamba_layers));
    sc_.verify_conv_in.resize(static_cast<size_t>(cfg_.n_mamba_layers));
    sc_.verify_dA.resize(static_cast<size_t>(cfg_.n_mamba_layers));
    sc_.verify_x_dt.resize(static_cast<size_t>(cfg_.n_mamba_layers));
    sc_.verify_B.resize(static_cast<size_t>(cfg_.n_mamba_layers));
    for (int32_t i = 0; i < cfg_.n_mamba_layers; ++i) {
        sc_.conv_state[i]     = alloc_z(static_cast<size_t>(cfg_.ssm_d_conv - 1) * conv_dim * sizeof(float));
        sc_.ssm_state[i]      = alloc_z(d_inner * d_state * sizeof(float));
        sc_.verify_conv_in[i] = alloc_z(vmb * conv_dim * sizeof(float));
        sc_.verify_dA[i]      = alloc_z(vmb * static_cast<size_t>(std::max<int32_t>(1, cfg_.ssm_n_head)) * sizeof(float));
        sc_.verify_x_dt[i]    = alloc_z(vmb * d_inner * sizeof(float));
        sc_.verify_B[i]       = alloc_z(vmb * static_cast<size_t>(std::max<int32_t>(1, cfg_.ssm_n_group)) * d_state * sizeof(float));
    }

    // MoE
    const size_t n_exp = static_cast<size_t>(std::max<int32_t>(1, cfg_.n_experts));
    sc_.router_logits = alloc_z(mb * n_exp * sizeof(float));
    sc_.topk_ids      = alloc_z(mb * topk * sizeof(uint32_t));
    sc_.topk_weights  = alloc_z(mb * topk * sizeof(float));
    sc_.moe_act          = alloc_z(mb * topk * F * sizeof(float));
    sc_.moe_down_buf     = alloc_z(mb * topk * D * sizeof(float));
    sc_.moe_out          = alloc_z(mb * D * sizeof(float));
    sc_.moe_group_exp    = alloc_z(n_exp * sizeof(uint32_t));
    sc_.moe_group_start  = alloc_z(n_exp * sizeof(uint32_t));
    sc_.moe_group_count  = alloc_z(n_exp * sizeof(uint32_t));
    sc_.moe_sorted_pairs = alloc_z(mb * topk * sizeof(uint32_t));
    sc_.moe_sorted_toks  = alloc_z(mb * topk * sizeof(uint32_t));
    sc_.moe_indirect_cmd = alloc_z(8u * sizeof(uint32_t));
    sc_.sh_act           = alloc_z(mb * SF * sizeof(float));
    sc_.sh_q8_q          = alloc_z(mb * SF);
    sc_.sh_q8_ds         = alloc_z(mb * (SF / 32u) * 8u);
    sc_.sh_out           = alloc_z(mb * D * sizeof(float));

    // Attention & KV cache
    const size_t q_dim  = static_cast<size_t>(cfg_.n_heads) * static_cast<size_t>(cfg_.head_dim);
    const size_t kv_h   = static_cast<size_t>(std::max<int32_t>(1, cfg_.attn_kv_heads()));
    const size_t kv_dim = kv_h * static_cast<size_t>(cfg_.head_dim);
    sc_.attn_q   = alloc_z(mb * q_dim * sizeof(float));
    sc_.attn_k   = alloc_z(mb * kv_dim * sizeof(float));
    sc_.attn_v   = alloc_z(mb * kv_dim * sizeof(float));
    sc_.attn_out = alloc_z(mb * q_dim * sizeof(float));

    sc_.k_cache.resize(static_cast<size_t>(cfg_.n_attn_layers));
    sc_.v_cache.resize(static_cast<size_t>(cfg_.n_attn_layers));
    if (cfg_.kv_int8) {
        sc_.k_scale.resize(static_cast<size_t>(cfg_.n_attn_layers));
        sc_.v_scale.resize(static_cast<size_t>(cfg_.n_attn_layers));
    }
    const size_t kv_elem_sz = cfg_.kv_int8 ? 1u : 2u;
    const size_t kv_bytes   = static_cast<size_t>(cfg_.max_seq_len) * kv_dim * kv_elem_sz;
    const size_t sc_bytes   = static_cast<size_t>(cfg_.max_seq_len) * kv_h * sizeof(float);
    for (int32_t i = 0; i < cfg_.n_attn_layers; ++i) {
        sc_.k_cache[i] = alloc_z(kv_bytes);
        sc_.v_cache[i] = alloc_z(kv_bytes);
        if (cfg_.kv_int8) {
            sc_.k_scale[i] = alloc_z(sc_bytes);
            sc_.v_scale[i] = alloc_z(sc_bytes);
        }
    }

    // Output logits & argmax (host-visible for zero-copy CPU readback)
    sc_.logits        = alloc_h(static_cast<size_t>(cfg_.vocab_size) * sizeof(float));
    sc_.verify_logits = alloc_h(vmb * static_cast<size_t>(cfg_.vocab_size) * sizeof(float));
    sc_.argmax_out    = alloc_h(vmb * sizeof(uint32_t));
    sc_.argmax_val    = alloc_h(vmb * sizeof(float));

    if (!sc_.x_res.valid() || !sc_.logits.valid() || !sc_.verify_logits.valid() ||
        !sc_.argmax_out.valid() || !sc_.step_ctrl.valid()) {
        if (err) *err = "Failed to allocate NemotronH Vulkan scratch buffers";
        return false;
    }
    return true;
#endif
}

bool NemotronHRunner::init(const NemotronHLoadOptions& opts,
                           const std::string& gguf_path,
                           std::string* err) {
    destroy();
    opts_ = opts;
#if !STRIX_HAS_VULKAN
#if STRIX_HAS_METAL && defined(__APPLE__)
    return init_metal(opts, gguf_path, err);
#else
    (void)gguf_path;
    if (err) *err = "NemotronHRunner requires Vulkan or Apple Metal backend";
    return false;
#endif
#else
    const double t0 = now_ms();
    if (!archive_.open(gguf_path, err)) return false;
    if (!NemotronHConfig::from_archive(archive_, opts.max_seq_len, opts.max_batch, opts.use_int8_kv, cfg_, err)) {
        return false;
    }
    if (!tokenizer_.init(archive_, err)) return false;
    if (!rt_.init(opts.device_ordinal, err)) return false;
    if (!init_pipelines(opts.shader_dir, err)) return false;

    weight_arena_.init(&rt_, 1024ULL * 1024ULL * 1024ULL, /*host_cached=*/false, /*device_only=*/!rt_.caps().has_large_rebar_uma);

    auto upload_tensor = [&](const std::string& name, bool required, TensorRef& out) -> bool {
        const auto* ti = archive_.find_tensor(name);
        if (!ti) {
            if (required) {
                if (err) *err = "Missing required Nemotron-H GGUF tensor: " + name;
                return false;
            }
            out = {};
            return true;
        }
        VkBufferRef ref = weight_arena_.alloc_copy(ti->host_ptr, ti->byte_size, 256);
        if (!ref.valid()) {
            if (err) *err = "Failed to upload tensor to GPU: " + name;
            return false;
        }
        out.bda      = ref.bda;
        out.host_ptr = ref.host_ptr;
        out.type     = ti->type;
        out.bytes    = ti->byte_size;
        for (int d = 0; d < 4; ++d) out.ne[d] = static_cast<uint32_t>(ti->ne[d]);
        return true;
    };

    const auto* emb_ti = archive_.find_tensor("token_embd.weight");
    if (!emb_ti) {
        if (err) *err = "Missing required GGUF tensor: token_embd.weight";
        return false;
    }
    tok_embd_host_ptr_ = emb_ti->host_ptr;
    tok_embd_type_     = emb_ti->type;

    if (!upload_tensor("output_norm.weight", true, output_norm_)) return false;
    if (!upload_tensor("output.weight", true, output_)) return false;

    layers_.resize(static_cast<size_t>(cfg_.n_layers));
    for (int32_t il = 0; il < cfg_.n_layers; ++il) {
        auto& lw = layers_[il];
        lw.layer_idx  = il;
        lw.kind       = cfg_.layer_kind[il];
        lw.mamba_slot = cfg_.mamba_slot[il];
        lw.attn_slot  = cfg_.attn_slot[il];
        const std::string pfx = "blk." + std::to_string(il) + ".";

        if (!upload_tensor(pfx + "attn_norm.weight", true, lw.attn_norm)) return false;

        if (lw.kind == NemotronHLayerKind::Mamba2) {
            if (!upload_tensor(pfx + "ssm_in.weight",     true, lw.ssm_in)) return false;
            if (!upload_tensor(pfx + "ssm_out.weight",    true, lw.ssm_out)) return false;
            if (!upload_tensor(pfx + "ssm_conv1d.weight", true, lw.ssm_conv1d_w)) return false;
            if (!upload_tensor(pfx + "ssm_conv1d.bias",   true, lw.ssm_conv1d_b)) return false;
            if (!upload_tensor(pfx + "ssm_a",             true, lw.ssm_a)) return false;
            if (!upload_tensor(pfx + "ssm_d",             true, lw.ssm_d)) return false;
            if (!upload_tensor(pfx + "ssm_dt.bias",       true, lw.ssm_dt_b)) return false;
            if (!upload_tensor(pfx + "ssm_norm.weight",   true, lw.ssm_norm)) return false;
        } else if (lw.kind == NemotronHLayerKind::MoeFfn) {
            if (!upload_tensor(pfx + "ffn_gate_inp.weight",   true,  lw.ffn_gate_inp)) return false;
            if (!upload_tensor(pfx + "exp_probs_b.bias",      false, lw.exp_probs_b)) return false;
            if (!upload_tensor(pfx + "ffn_up_exps.weight",    true,  lw.ffn_up_exps)) return false;
            if (!upload_tensor(pfx + "ffn_down_exps.weight",  true,  lw.ffn_down_exps)) return false;
            if (!upload_tensor(pfx + "ffn_up_shexp.weight",   false, lw.ffn_up_shexp)) return false;
            if (!upload_tensor(pfx + "ffn_down_shexp.weight", false, lw.ffn_down_shexp)) return false;
            lw.up_exp_stride   = lw.ffn_up_exps.bytes / static_cast<uint64_t>(std::max<uint32_t>(1u, lw.ffn_up_exps.ne[2]));
            lw.down_exp_stride = lw.ffn_down_exps.bytes / static_cast<uint64_t>(std::max<uint32_t>(1u, lw.ffn_down_exps.ne[2]));
        } else if (lw.kind == NemotronHLayerKind::DenseFfn) {
            if (!upload_tensor(pfx + "ffn_up.weight",   true, lw.ffn_up_dense)) return false;
            if (!upload_tensor(pfx + "ffn_down.weight", true, lw.ffn_down_dense)) return false;
        } else if (lw.kind == NemotronHLayerKind::Attention) {
            if (!upload_tensor(pfx + "attn_q.weight",      true, lw.attn_q)) return false;
            if (!upload_tensor(pfx + "attn_k.weight",      true, lw.attn_k)) return false;
            if (!upload_tensor(pfx + "attn_v.weight",      true, lw.attn_v)) return false;
            if (!upload_tensor(pfx + "attn_output.weight", true, lw.attn_output)) return false;
        }
    }

    rt_.release_staging_buffer();

    if (!alloc_scratch(err)) return false;

    work_cb_   = rt_.alloc_command_buffer();
    single_cb_ = rt_.alloc_command_buffer();
    if (work_cb_ == VK_NULL_HANDLE || single_cb_ == VK_NULL_HANDLE) {
        if (err) *err = "Failed to allocate Vulkan command buffers for NemotronHRunner";
        return false;
    }

    if (!record_single_cb(err)) return false;

    initialized_         = true;
    cur_pos_             = 0;
    speculative_enabled_ = opts.enable_speculative;

    std::printf(
        "[nemotron-h] Loaded %s (%s) in %.2fs | layers=%d (Mamba2=%d, MoE=%d, Dense=%d, Attn=%d) "
        "d_model=%d vocab=%d experts=%d/%d kv=%s ctx=%d batch=%d | weights=%.2f GiB state=%.1f MiB | GPU=%s\n",
        cfg_.model_name.c_str(), cfg_.arch_name.c_str(), (now_ms() - t0) / 1000.0,
        cfg_.n_layers, cfg_.n_mamba_layers, cfg_.n_moe_layers, cfg_.n_dense_layers, cfg_.n_attn_layers,
        cfg_.d_model, cfg_.vocab_size, cfg_.n_experts_used, cfg_.n_experts,
        cfg_.kv_int8 ? "INT8" : "FP16", cfg_.max_seq_len, cfg_.max_batch,
        static_cast<double>(weight_arena_.total_allocated_bytes()) / (1024.0 * 1024.0 * 1024.0),
        static_cast<double>(sc_.state_arena.total_allocated_bytes()) / (1024.0 * 1024.0),
        rt_.caps().device_name.c_str());
    std::fflush(stdout);
    return true;
#endif
}

void NemotronHRunner::reset() {
#if STRIX_HAS_METAL && defined(__APPLE__)
    if (mtl_active_) {
        reset_metal();
        return;
    }
#endif
#if STRIX_HAS_VULKAN
    if (!initialized_ || rt_.is_device_lost()) return;
    std::vector<VkBufferRef> to_zero;
    to_zero.reserve(sc_.conv_state.size() + sc_.ssm_state.size());
    for (const auto& r : sc_.conv_state) to_zero.push_back(r);
    for (const auto& r : sc_.ssm_state)  to_zero.push_back(r);
    rt_.zero_buffers(to_zero.data(), to_zero.size());
#endif
    cur_pos_          = 0;
    verify_pending_   = false;
    verify_start_pos_ = 0;
    verify_count_     = 0;
}

// ============================================================================
// Vulkan Command Recording
// ============================================================================

void NemotronHRunner::cmd_quant_q8(VkCommandBuffer cb, uint64_t x_f32, uint64_t q_bda,
                                   uint64_t ds_bda, uint32_t k, uint32_t batch) {
#if STRIX_HAS_VULKAN
    PcQuantQ8 pc{x_f32, q_bda, ds_bda, k, batch};
    const uint32_t total_blk = batch * (k >> 5);
    rt_.cmd_dispatch(cb, pipes_.quantize_q8_1, &pc, sizeof(pc), (total_blk + 31u) >> 5);
    rt_.cmd_barrier_compute(cb);
#else
    (void)cb; (void)x_f32; (void)q_bda; (void)ds_bda; (void)k; (void)batch;
#endif
}

void NemotronHRunner::cmd_linear(VkCommandBuffer cb, const TensorRef& w,
                                 uint64_t x_f32, uint64_t x_q8_q, uint64_t x_q8_ds,
                                 uint64_t y_f32, uint32_t batch, bool prefer_dp4a, bool x_already_q8) {
#if !STRIX_HAS_VULKAN
    (void)cb; (void)w; (void)x_f32; (void)x_q8_q; (void)x_q8_ds; (void)y_f32;
    (void)batch; (void)prefer_dp4a; (void)x_already_q8;
#else
    const uint32_t K = w.in_dim();
    const uint32_t N = w.out_dim();
    if (w.bda == 0ul || y_f32 == 0ul || batch == 0u || K == 0u || N == 0u) return;

    const bool has_dp4a = rt_.caps().has_dp4a && (x_q8_q != 0ul) && (x_q8_ds != 0ul) && ((K & 31u) == 0u);
    const bool has_wmma = rt_.caps().has_coop_matrix_f16 && (x_f32 != 0ul);

    // Cooperative Matrix FP16 WMMA for prefill batches >= 16
    if (has_wmma && batch >= 16u) {
        const VkComputePipeline* wp = nullptr;
        if (w.type == GgmlType::Q5_0 && ((K & 31u) == 0u) && pipes_.gemm_wmma_q5_0.valid())  wp = &pipes_.gemm_wmma_q5_0;
        if (w.type == GgmlType::Q8_0 && ((K & 31u) == 0u) && pipes_.gemm_wmma_q8_0.valid())  wp = &pipes_.gemm_wmma_q8_0;
        if (w.type == GgmlType::Q4_K && ((K & 255u) == 0u) && pipes_.gemm_wmma_q4_k.valid()) wp = &pipes_.gemm_wmma_q4_k;
        if (w.type == GgmlType::Q5_K && ((K & 255u) == 0u) && pipes_.gemm_wmma_q5_k.valid()) wp = &pipes_.gemm_wmma_q5_k;
        if (w.type == GgmlType::Q6_K && ((K & 255u) == 0u) && pipes_.gemm_wmma_q6_k.valid()) wp = &pipes_.gemm_wmma_q6_k;
        if (wp) {
            PcGemvQ pc{w.bda, x_f32, 0ul, y_f32, K, N, batch, 0u};
            rt_.cmd_dispatch(cb, *wp, &pc, sizeof(pc), (batch + 63u) >> 6, (N + 127u) >> 7, 1u);
            return;
        }
    }

    // F32 / BF16 dense projections (e.g. ffn_gate_inp router)
    if (w.type == GgmlType::F32 || w.type == GgmlType::BF16) {
        if (x_f32 == 0ul) return;
        const auto* parr = (w.type == GgmlType::BF16) ? pipes_.gemv_bf16 : pipes_.gemv_f32;
        const uint32_t gx = (w.type == GgmlType::BF16) ? ((N + 3u) >> 2) : ((N + 1u) >> 1);
        for (uint32_t b0 = 0; b0 < batch; b0 += 8u) {
            const uint32_t nb = std::min(8u, batch - b0);
            const uint32_t pi = (nb == 1u) ? 0u : ((nb <= 4u) ? 1u : 2u);
            PcGemvF pc{w.bda, x_f32 + uint64_t(b0) * K * 4ul, y_f32 + uint64_t(b0) * N * 4ul, K, N, nb, 0u};
            rt_.cmd_dispatch(cb, parr[pi], &pc, sizeof(pc), gx);
        }
        return;
    }

    // Quantized GEMV (Q5_0, Q8_0, Q4_K, Q5_K, Q6_K)
    const bool use_dp4a = has_dp4a &&
        (w.type == GgmlType::Q4_K || w.type == GgmlType::Q5_K || w.type == GgmlType::Q6_K ||
         x_f32 == 0ul || prefer_dp4a);

    if (use_dp4a && !x_already_q8 && x_f32 != 0ul) {
        cmd_quant_q8(cb, x_f32, x_q8_q, x_q8_ds, K, batch);
    }

    const VkComputePipeline* parr = nullptr;
    bool use_2d_grid = false;
    if (w.type == GgmlType::Q5_0) {
        parr = use_dp4a ? pipes_.gemv_q5_0_dp4a : pipes_.gemv_q5_0_fp32;
        use_2d_grid = true;
    } else if (w.type == GgmlType::Q8_0) {
        parr = use_dp4a ? pipes_.gemv_q8_0_dp4a : pipes_.gemv_q8_0_fp32;
    } else if (w.type == GgmlType::Q4_K) {
        parr = pipes_.gemv_q4_k_dp4a;
    } else if (w.type == GgmlType::Q5_K) {
        parr = pipes_.gemv_q5_k_dp4a;
    } else if (w.type == GgmlType::Q6_K) {
        parr = pipes_.gemv_q6_k_dp4a;
        use_2d_grid = true;
    }
    if (!parr) return;

    const uint32_t wg_total = (N + 3u) >> 2;
    const uint32_t gx = use_2d_grid ? std::min(wg_total, 32768u) : wg_total;
    const uint32_t gy = use_2d_grid ? ((wg_total + 32767u) / 32768u) : 1u;

    for (uint32_t b0 = 0; b0 < batch; b0 += 8u) {
        const uint32_t nb = std::min(8u, batch - b0);
        const uint32_t pi = (nb == 1u) ? 0u : ((nb <= 4u) ? 1u : 2u);
        PcGemvQ pc{
            w.bda,
            use_dp4a ? (x_q8_q  + uint64_t(b0) * K)               : (x_f32 + uint64_t(b0) * K * 4ul),
            use_dp4a ? (x_q8_ds + uint64_t(b0) * (K >> 5) * 8ul)  : 0ul,
            y_f32 + uint64_t(b0) * N * 4ul,
            K, N, nb, 0u
        };
        rt_.cmd_dispatch(cb, parr[pi], &pc, sizeof(pc), gx, gy, 1u);
    }
#endif
}

void NemotronHRunner::cmd_record_layer(VkCommandBuffer cb, const LayerWeights& lw,
                                       uint32_t start_pos, uint32_t batch, bool use_ctrl, bool verify_mode) {
#if !STRIX_HAS_VULKAN
    (void)cb; (void)lw; (void)start_pos; (void)batch; (void)use_ctrl; (void)verify_mode;
#else
    const uint32_t D = static_cast<uint32_t>(cfg_.d_model);
    const bool allow_dp4a = rt_.caps().has_dp4a && parse_env_bool("STRIX_NEMOTRON_DP4A", true);
    const bool q8_dp4a_b1 = allow_dp4a && parse_env_bool("STRIX_NEMOTRON_Q8_DP4A_B1", true);

    // 1. Pre-layer RMSNorm: sc_.x_res -> sc_.norm_out
    {
        PcNemotronOps pc{};
        pc.a_addr = sc_.x_res.bda;
        pc.b_addr = lw.attn_norm.bda;
        pc.c_addr = sc_.norm_out.bda;
        pc.p0     = D;
        pc.p1     = batch;
        pc.f0     = cfg_.rms_eps;
        rt_.cmd_dispatch(cb, pipes_.op_rmsnorm, &pc, sizeof(pc), batch);
        rt_.cmd_barrier_compute(cb);
    }

    if (lw.kind == NemotronHLayerKind::Mamba2) {
        const uint32_t d_inner     = static_cast<uint32_t>(cfg_.ssm_d_inner);
        const uint32_t n_head      = static_cast<uint32_t>(cfg_.ssm_n_head);
        const uint32_t d_state     = static_cast<uint32_t>(cfg_.ssm_d_state);
        const uint32_t n_group     = static_cast<uint32_t>(cfg_.ssm_n_group);
        const uint32_t conv_dim    = static_cast<uint32_t>(cfg_.ssm_conv_dim());
        const uint32_t in_proj_dim = static_cast<uint32_t>(cfg_.ssm_in_proj_dim());

        // ssm_in: [batch, D] -> [batch, in_proj_dim]
        cmd_linear(cb, lw.ssm_in, sc_.norm_out.bda, sc_.q8_q.bda, sc_.q8_ds.bda,
                   sc_.zx_bc_dt.bda, batch, allow_dp4a, false);
        rt_.cmd_barrier_compute(cb);

        // Mode 0: causal conv1d + bias + SiLU (mutating conv_state normally, or read-only + capture in verify_mode)
        if (verify_mode) {
            PcMamba2Verify pc{};
            pc.a_addr = sc_.zx_bc_dt.bda;
            pc.b_addr = sc_.conv_state[lw.mamba_slot].bda;
            pc.c_addr = lw.ssm_conv1d_w.bda;
            pc.d_addr = lw.ssm_conv1d_b.bda;
            pc.e_addr = sc_.conv_out.bda;
            pc.f_addr = sc_.verify_conv_in[lw.mamba_slot].bda;
            pc.batch  = batch;
            pc.p0     = conv_dim;
            pc.p1     = in_proj_dim;
            pc.p2     = d_inner;
            pc.p3     = static_cast<uint32_t>(cfg_.ssm_d_conv);
            rt_.cmd_dispatch(cb, pipes_.mamba_conv1d_verify, &pc, sizeof(pc), (conv_dim + 127u) >> 7);
            rt_.cmd_barrier_compute(cb);
        } else {
            PcMamba2 pc{};
            pc.a_addr = sc_.zx_bc_dt.bda;
            pc.b_addr = sc_.conv_state[lw.mamba_slot].bda;
            pc.c_addr = lw.ssm_conv1d_w.bda;
            pc.d_addr = lw.ssm_conv1d_b.bda;
            pc.e_addr = sc_.conv_out.bda;
            pc.batch  = batch;
            pc.p0     = conv_dim;
            pc.p1     = in_proj_dim;
            pc.p2     = d_inner;
            pc.p3     = static_cast<uint32_t>(cfg_.ssm_d_conv);
            rt_.cmd_dispatch(cb, pipes_.mamba_conv1d, &pc, sizeof(pc), (conv_dim + 127u) >> 7);
            rt_.cmd_barrier_compute(cb);
        }

        // Mode 1: Mamba-2 SSM scan + D*x skip + * silu(z) (read-only + compact transition capture in verify_mode)
        if (verify_mode) {
            PcMamba2Verify pc{};
            pc.a_addr = sc_.conv_out.bda;
            pc.b_addr = sc_.zx_bc_dt.bda;
            pc.c_addr = sc_.ssm_state[lw.mamba_slot].bda;
            pc.d_addr = lw.ssm_a.bda;
            pc.e_addr = lw.ssm_d.bda;
            pc.f_addr = lw.ssm_dt_b.bda;
            pc.g_addr = sc_.mamba_y.bda;
            pc.h_addr = sc_.verify_dA[lw.mamba_slot].bda;
            pc.i_addr = sc_.verify_x_dt[lw.mamba_slot].bda;
            pc.j_addr = sc_.verify_B[lw.mamba_slot].bda;
            pc.batch  = batch;
            pc.p0     = d_inner;
            pc.p1     = n_head;
            pc.p2     = d_state;
            pc.p3     = n_group;
            pc.p4     = in_proj_dim;
            rt_.cmd_dispatch(cb, pipes_.mamba_ssm_scan_verify, &pc, sizeof(pc), d_inner);
            rt_.cmd_barrier_compute(cb);
        } else {
            PcMamba2 pc{};
            pc.a_addr = sc_.conv_out.bda;
            pc.b_addr = sc_.zx_bc_dt.bda;
            pc.c_addr = sc_.ssm_state[lw.mamba_slot].bda;
            pc.d_addr = lw.ssm_a.bda;
            pc.e_addr = lw.ssm_d.bda;
            pc.f_addr = lw.ssm_dt_b.bda;
            pc.g_addr = sc_.mamba_y.bda;
            pc.batch  = batch;
            pc.p0     = d_inner;
            pc.p1     = n_head;
            pc.p2     = d_state;
            pc.p3     = n_group;
            pc.p4     = in_proj_dim;
            rt_.cmd_dispatch(cb, pipes_.mamba_ssm_scan, &pc, sizeof(pc), d_inner);
            rt_.cmd_barrier_compute(cb);
        }

        // Mode 2: Grouped RMSNorm over [batch, n_group, d_inner/n_group]
        {
            PcMamba2 pc{};
            pc.a_addr = sc_.mamba_y.bda;
            pc.b_addr = lw.ssm_norm.bda;
            pc.c_addr = sc_.mamba_y.bda;
            pc.batch  = batch;
            pc.p0     = n_group;
            pc.p1     = d_inner / n_group;
            pc.eps    = cfg_.rms_eps;
            rt_.cmd_dispatch(cb, pipes_.mamba_group_norm, &pc, sizeof(pc), batch * n_group);
            rt_.cmd_barrier_compute(cb);
        }

        // ssm_out: [batch, d_inner] -> [batch, D]
        const bool out_dp4a = (batch > 1u) ? allow_dp4a : (lw.ssm_out.type != GgmlType::Q8_0 ? allow_dp4a : q8_dp4a_b1);
        cmd_linear(cb, lw.ssm_out, sc_.mamba_y.bda, sc_.q8_q.bda, sc_.q8_ds.bda,
                   sc_.proj_out.bda, batch, out_dp4a, false);
        rt_.cmd_barrier_compute(cb);

        // Residual add: x_res += proj_out
        {
            PcNemotronOps pc{};
            pc.a_addr = sc_.x_res.bda;
            pc.b_addr = sc_.proj_out.bda;
            pc.p0     = batch * D;
            rt_.cmd_dispatch(cb, pipes_.op_add, &pc, sizeof(pc), (batch * D + 127u) >> 7);
            rt_.cmd_barrier_compute(cb);
        }
        return;
    }

    if (lw.kind == NemotronHLayerKind::MoeFfn) {
        const uint32_t F    = static_cast<uint32_t>(cfg_.moe_ffn);
        const uint32_t SF   = static_cast<uint32_t>(cfg_.shared_ffn);
        const uint32_t nexp = static_cast<uint32_t>(cfg_.n_experts);
        const uint32_t topk = static_cast<uint32_t>(cfg_.n_experts_used);

        // 1. Router projection (strictly F32)
        cmd_linear(cb, lw.ffn_gate_inp, sc_.norm_out.bda, 0ul, 0ul,
                   sc_.router_logits.bda, batch, false, false);

        // Quantize norm_out -> Q8_1 ONCE for routed up_exps (Q5_0 DP4A) + shared up_shexp (if DP4A)
        if (allow_dp4a) {
            cmd_quant_q8(cb, sc_.norm_out.bda, sc_.q8_q.bda, sc_.q8_ds.bda, D, batch);
        } else {
            rt_.cmd_barrier_compute(cb);
        }

        // 2. Router Sigmoid + exp_probs_b top-K + renorm * scale
        {
            PcNemotronMoe pc{};
            pc.a_addr    = sc_.router_logits.bda;
            pc.b_addr    = lw.exp_probs_b.valid() ? lw.exp_probs_b.bda : 0ul;
            pc.c_addr    = sc_.topk_ids.bda;
            pc.d_addr    = sc_.topk_weights.bda;
            pc.batch     = batch;
            pc.n_experts = nexp;
            pc.top_k     = topk;
            pc.w_scale   = cfg_.expert_weights_scale;
            pc.flags     = cfg_.expert_weights_norm ? 1u : 0u;
            rt_.cmd_dispatch(cb, pipes_.moe_router, &pc, sizeof(pc), batch);
        }

        // Overlap shared expert up projection alongside router!
        const bool has_shared = lw.ffn_up_shexp.valid() && lw.ffn_down_shexp.valid();
        if (has_shared) {
            const bool sh_dp4a = (batch > 1u) ? allow_dp4a : q8_dp4a_b1;
            cmd_linear(cb, lw.ffn_up_shexp, sc_.norm_out.bda, sc_.q8_q.bda, sc_.q8_ds.bda,
                       sc_.sh_act.bda, batch, sh_dp4a, /*x_already_q8=*/allow_dp4a);
        }
        rt_.cmd_barrier_compute(cb);

        // 3. Routed experts: Token-Grouped 8-tok/tile DP4A for batch > 1, direct fused B=1 path for batch == 1!
        const bool use_grouped = (batch > 1u) && allow_dp4a;
        const bool down_is_q5  = (lw.ffn_down_exps.type == GgmlType::Q5_0);

        if (use_grouped) {
            // 3a. GPU expert histogram + sorted_pairs + VkDispatchIndirectCommand (overlapped with sh_act ReLU^2!)
            {
                PcNemotronMoe pc{};
                pc.a_addr    = sc_.topk_ids.bda;
                pc.b_addr    = sc_.moe_group_exp.bda;
                pc.c_addr    = sc_.moe_group_start.bda;
                pc.d_addr    = sc_.moe_group_count.bda;
                pc.e_addr    = sc_.moe_sorted_pairs.bda;
                pc.f_addr    = sc_.moe_sorted_toks.bda;
                pc.g_addr    = sc_.moe_indirect_cmd.bda;
                pc.K         = F;
                pc.N         = D;
                pc.batch     = batch;
                pc.n_experts = nexp;
                pc.top_k     = topk;
                rt_.cmd_dispatch(cb, pipes_.moe_group_sort, &pc, sizeof(pc), 1u);
            }
            if (has_shared) {
                PcNemotronOps pc{};
                pc.a_addr = sc_.sh_act.bda;
                pc.p0     = batch * SF;
                rt_.cmd_dispatch(cb, pipes_.op_relu2, &pc, sizeof(pc), (batch * SF + 127u) >> 7);
            }
            rt_.cmd_barrier_compute(cb);

            // 3b. Token-grouped up_exps (Q5_0 DP4A, 8 tokens sharing each expert weight row) + ReLU^2
            {
                PcNemotronMoe pc{};
                pc.a_addr     = lw.ffn_up_exps.bda;
                pc.b_addr     = sc_.q8_q.bda;
                pc.c_addr     = sc_.q8_ds.bda;
                pc.d_addr     = sc_.moe_group_exp.bda;
                pc.e_addr     = sc_.moe_group_start.bda;
                pc.f_addr     = sc_.moe_group_count.bda;
                pc.g_addr     = sc_.moe_sorted_pairs.bda;
                pc.h_addr     = sc_.moe_act.bda;
                pc.exp_stride = lw.up_exp_stride;
                pc.K          = D;
                pc.N          = F;
                pc.batch      = batch;
                pc.n_experts  = nexp;
                pc.top_k      = topk;
                rt_.cmd_dispatch_indirect(cb, pipes_.moe_up_q5_0_grp, &pc, sizeof(pc),
                                          sc_.moe_indirect_cmd.buffer, sc_.moe_indirect_cmd.offset + 0u);
            }
            // Overlap shared expert down WMMA alongside grouped routed up! (WMMA uses sh_act FP32, doesn't touch q8!)
            const bool sh_wmma = has_shared && rt_.caps().has_coop_matrix_f16 && (batch >= 16u);
            if (sh_wmma) {
                cmd_linear(cb, lw.ffn_down_shexp, sc_.sh_act.bda, 0ul, 0ul, sc_.sh_out.bda, batch, false, false);
            }
            rt_.cmd_barrier_compute(cb);

            // 3c. Quantize moe_act [batch * topk, F] -> Q8_1, then token-grouped down_exps
            cmd_quant_q8(cb, sc_.moe_act.bda, sc_.q8_q.bda, sc_.q8_ds.bda, F, batch * topk);
            {
                PcNemotronMoe pc{};
                pc.a_addr     = lw.ffn_down_exps.bda;
                pc.b_addr     = sc_.q8_q.bda;
                pc.c_addr     = sc_.q8_ds.bda;
                pc.d_addr     = sc_.moe_group_exp.bda;
                pc.e_addr     = sc_.moe_group_start.bda;
                pc.f_addr     = sc_.moe_group_count.bda;
                pc.g_addr     = sc_.moe_sorted_pairs.bda;
                pc.h_addr     = sc_.moe_down_buf.bda;
                pc.exp_stride = lw.down_exp_stride;
                pc.K          = F;
                pc.N          = D;
                pc.batch      = batch;
                pc.n_experts  = nexp;
                pc.top_k      = topk;
                const auto& pipe = down_is_q5 ? pipes_.moe_down_q5_0_grp : pipes_.moe_down_q8_0_grp;
                rt_.cmd_dispatch_indirect(cb, pipe, &pc, sizeof(pc),
                                          sc_.moe_indirect_cmd.buffer, sc_.moe_indirect_cmd.offset + 16u);
            }
            rt_.cmd_barrier_compute(cb);

            // 3d. Weighted combine over top_k + non-WMMA shared down if batch < 16
            {
                PcNemotronMoe pc{};
                pc.a_addr = sc_.moe_down_buf.bda;
                pc.b_addr = sc_.topk_weights.bda;
                pc.c_addr = sc_.moe_out.bda;
                pc.K      = D;
                pc.batch  = batch;
                pc.top_k  = topk;
                rt_.cmd_dispatch(cb, pipes_.moe_combine, &pc, sizeof(pc), (batch * D + 127u) >> 7);
            }
            if (has_shared && !sh_wmma) {
                cmd_linear(cb, lw.ffn_down_shexp, sc_.sh_act.bda, sc_.q8_q.bda, sc_.q8_ds.bda,
                           sc_.sh_out.bda, batch, allow_dp4a, false);
            }
            rt_.cmd_barrier_compute(cb);
        } else {
            // Fast B==1 fused path (no grouping overhead, zero moe_down_buf traffic!)
            {
                PcNemotronMoe pc{};
                pc.a_addr     = lw.ffn_up_exps.bda;
                pc.b_addr     = allow_dp4a ? sc_.q8_q.bda  : sc_.norm_out.bda;
                pc.c_addr     = allow_dp4a ? sc_.q8_ds.bda : 0ul;
                pc.d_addr     = sc_.topk_ids.bda;
                pc.e_addr     = sc_.moe_act.bda;
                pc.exp_stride = lw.up_exp_stride;
                pc.K          = D;
                pc.N          = F;
                pc.batch      = batch;
                pc.n_experts  = nexp;
                pc.top_k      = topk;
                const auto& pipe = allow_dp4a ? pipes_.moe_up_q5_0_dp4a : pipes_.moe_up_q5_0_fp32;
                rt_.cmd_dispatch(cb, pipe, &pc, sizeof(pc), (F + 3u) >> 2, topk, batch);
            }
            if (has_shared) {
                PcNemotronOps pc{};
                pc.a_addr = sc_.sh_act.bda;
                pc.p0     = batch * SF;
                rt_.cmd_dispatch(cb, pipes_.op_relu2, &pc, sizeof(pc), (batch * SF + 127u) >> 7);
            }
            rt_.cmd_barrier_compute(cb);

            const bool down_dp4a    = allow_dp4a && (down_is_q5 || batch > 1u || q8_dp4a_b1);
            const bool sh_down_dp4a = has_shared && ((batch > 1u) ? (allow_dp4a && batch < 16u) : q8_dp4a_b1);
            // Quantize moe_act and sh_act in parallel (disjoint q8 buffers -> single barrier!)
            if (down_dp4a) {
                PcQuantQ8 pc{sc_.moe_act.bda, sc_.q8_q.bda, sc_.q8_ds.bda, F, batch * topk};
                const uint32_t total_blk = batch * topk * (F >> 5);
                rt_.cmd_dispatch(cb, pipes_.quantize_q8_1, &pc, sizeof(pc), (total_blk + 31u) >> 5);
            }
            if (sh_down_dp4a) {
                PcQuantQ8 pc{sc_.sh_act.bda, sc_.sh_q8_q.bda, sc_.sh_q8_ds.bda, SF, batch};
                const uint32_t total_blk = batch * (SF >> 5);
                rt_.cmd_dispatch(cb, pipes_.quantize_q8_1, &pc, sizeof(pc), (total_blk + 31u) >> 5);
            }
            if (down_dp4a || sh_down_dp4a) {
                rt_.cmd_barrier_compute(cb);
            }
            {
                PcNemotronMoe pc{};
                pc.a_addr     = lw.ffn_down_exps.bda;
                pc.b_addr     = down_dp4a ? sc_.q8_q.bda  : sc_.moe_act.bda;
                pc.c_addr     = down_dp4a ? sc_.q8_ds.bda : 0ul;
                pc.d_addr     = sc_.topk_ids.bda;
                pc.e_addr     = sc_.topk_weights.bda;
                pc.f_addr     = sc_.moe_out.bda;
                pc.exp_stride = lw.down_exp_stride;
                pc.K          = F;
                pc.N          = D;
                pc.batch      = batch;
                pc.n_experts  = nexp;
                pc.top_k      = topk;
                const auto& pipe = down_is_q5
                    ? (down_dp4a ? pipes_.moe_down_q5_0_dp4a : pipes_.moe_down_q5_0_fp32)
                    : (down_dp4a ? pipes_.moe_down_q8_0_dp4a : pipes_.moe_down_q8_0_fp32);
                rt_.cmd_dispatch(cb, pipe, &pc, sizeof(pc), (D + 3u) >> 2, 1u, batch);
            }
            if (has_shared) {
                cmd_linear(cb, lw.ffn_down_shexp, sc_.sh_act.bda, sc_.sh_q8_q.bda, sc_.sh_q8_ds.bda,
                           sc_.sh_out.bda, batch, sh_down_dp4a, /*x_already_q8=*/sh_down_dp4a);
            }
            rt_.cmd_barrier_compute(cb);
        }

        // 5. Residual add: x_res += moe_out (+ sh_out)
        {
            PcNemotronOps pc{};
            pc.a_addr = sc_.x_res.bda;
            pc.b_addr = sc_.moe_out.bda;
            pc.c_addr = has_shared ? sc_.sh_out.bda : 0ul;
            pc.p0     = batch * D;
            rt_.cmd_dispatch(cb, has_shared ? pipes_.op_add2 : pipes_.op_add, &pc, sizeof(pc), (batch * D + 127u) >> 7);
            rt_.cmd_barrier_compute(cb);
        }
        return;
    }

    if (lw.kind == NemotronHLayerKind::DenseFfn) {
        const uint32_t F = lw.ffn_up_dense.out_dim();
        cmd_linear(cb, lw.ffn_up_dense, sc_.norm_out.bda, sc_.q8_q.bda, sc_.q8_ds.bda,
                   sc_.sh_act.bda, batch, allow_dp4a, false);
        rt_.cmd_barrier_compute(cb);
        {
            PcNemotronOps pc{};
            pc.a_addr = sc_.sh_act.bda;
            pc.p0     = batch * F;
            rt_.cmd_dispatch(cb, pipes_.op_relu2, &pc, sizeof(pc), (batch * F + 127u) >> 7);
            rt_.cmd_barrier_compute(cb);
        }
        cmd_linear(cb, lw.ffn_down_dense, sc_.sh_act.bda, sc_.q8_q.bda, sc_.q8_ds.bda,
                   sc_.proj_out.bda, batch, allow_dp4a, false);
        rt_.cmd_barrier_compute(cb);
        {
            PcNemotronOps pc{};
            pc.a_addr = sc_.x_res.bda;
            pc.b_addr = sc_.proj_out.bda;
            pc.p0     = batch * D;
            rt_.cmd_dispatch(cb, pipes_.op_add, &pc, sizeof(pc), (batch * D + 127u) >> 7);
            rt_.cmd_barrier_compute(cb);
        }
        return;
    }

    if (lw.kind == NemotronHLayerKind::Attention) {
        const uint32_t n_heads    = static_cast<uint32_t>(cfg_.n_heads);
        const uint32_t n_kv_heads = static_cast<uint32_t>(cfg_.n_kv_heads_per_layer[lw.layer_idx]);
        const uint32_t head_dim   = static_cast<uint32_t>(cfg_.head_dim);
        const int32_t  slot       = lw.attn_slot;

        // Quantize norm_out once for Q/K/V if DP4A
        if (allow_dp4a) {
            cmd_quant_q8(cb, sc_.norm_out.bda, sc_.q8_q.bda, sc_.q8_ds.bda, D, batch);
        }
        const bool q_dp4a  = (batch > 1u) ? allow_dp4a : (lw.attn_q.type != GgmlType::Q8_0 ? allow_dp4a : q8_dp4a_b1);
        const bool kv_dp4a = (batch > 1u) ? allow_dp4a : q8_dp4a_b1;
        cmd_linear(cb, lw.attn_q, sc_.norm_out.bda, sc_.q8_q.bda, sc_.q8_ds.bda, sc_.attn_q.bda, batch, q_dp4a, allow_dp4a);
        cmd_linear(cb, lw.attn_k, sc_.norm_out.bda, sc_.q8_q.bda, sc_.q8_ds.bda, sc_.attn_k.bda, batch, kv_dp4a, allow_dp4a);
        cmd_linear(cb, lw.attn_v, sc_.norm_out.bda, sc_.q8_q.bda, sc_.q8_ds.bda, sc_.attn_v.bda, batch, kv_dp4a, allow_dp4a);
        rt_.cmd_barrier_compute(cb);

        // Write K/V into cache (FP16 or INT8)
        {
            PcNemotronOps pc{};
            pc.a_addr    = sc_.attn_k.bda;
            pc.b_addr    = sc_.attn_v.bda;
            pc.c_addr    = sc_.k_cache[slot].bda;
            pc.d_addr    = sc_.v_cache[slot].bda;
            pc.e_addr    = cfg_.kv_int8 ? sc_.k_scale[slot].bda : 0ul;
            pc.f_addr    = cfg_.kv_int8 ? sc_.v_scale[slot].bda : 0ul;
            pc.ctrl_addr = use_ctrl ? sc_.step_ctrl.bda : 0ul;
            pc.p0        = n_kv_heads;
            pc.p1        = batch;
            pc.p2        = head_dim;
            pc.p3        = start_pos;
            rt_.cmd_dispatch(cb, pipes_.op_kv_write, &pc, sizeof(pc), batch * n_kv_heads);
            rt_.cmd_barrier_compute(cb);
        }

        // Pure NoPE Causal GQA Attention (4-wave split-K online softmax)
        {
            PcNemotronOps pc{};
            pc.a_addr    = sc_.attn_q.bda;
            pc.b_addr    = sc_.k_cache[slot].bda;
            pc.c_addr    = sc_.v_cache[slot].bda;
            pc.d_addr    = cfg_.kv_int8 ? sc_.k_scale[slot].bda : 0ul;
            pc.e_addr    = cfg_.kv_int8 ? sc_.v_scale[slot].bda : 0ul;
            pc.f_addr    = sc_.attn_out.bda;
            pc.ctrl_addr = use_ctrl ? sc_.step_ctrl.bda : 0ul;
            pc.p0        = n_kv_heads;
            pc.p1        = n_heads;
            pc.p2        = head_dim;
            pc.p3        = start_pos;
            pc.f0        = 1.0f / std::sqrt(static_cast<float>(head_dim));
            rt_.cmd_dispatch(cb, pipes_.op_nope_attn, &pc, sizeof(pc), n_heads, batch, 1u);
            rt_.cmd_barrier_compute(cb);
        }

        // Output projection + residual add
        cmd_linear(cb, lw.attn_output, sc_.attn_out.bda, sc_.q8_q.bda, sc_.q8_ds.bda,
                   sc_.proj_out.bda, batch, allow_dp4a, false);
        rt_.cmd_barrier_compute(cb);

        {
            PcNemotronOps pc{};
            pc.a_addr = sc_.x_res.bda;
            pc.b_addr = sc_.proj_out.bda;
            pc.p0     = batch * D;
            rt_.cmd_dispatch(cb, pipes_.op_add, &pc, sizeof(pc), (batch * D + 127u) >> 7);
            rt_.cmd_barrier_compute(cb);
        }
    }
#endif
}

bool NemotronHRunner::record_single_cb(std::string* err) {
#if !STRIX_HAS_VULKAN
    (void)err;
    return false;
#else
    (void)err;
    const uint32_t D = static_cast<uint32_t>(cfg_.d_model);
    const bool q8_dp4a_b1 = rt_.caps().has_dp4a && parse_env_bool("STRIX_NEMOTRON_Q8_DP4A_B1", true);

    rt_.begin_cmd(single_cb_, /*one_time_submit=*/false);
    rt_.cmd_barrier_transfer_to_compute(single_cb_);

    for (int32_t il = 0; il < cfg_.n_layers; ++il) {
        cmd_record_layer(single_cb_, layers_[il], 0u, 1u, /*use_ctrl=*/true);
    }

    // Final output_norm: x_res -> norm_out
    {
        PcNemotronOps pc{};
        pc.a_addr = sc_.x_res.bda;
        pc.b_addr = output_norm_.bda;
        pc.c_addr = sc_.norm_out.bda;
        pc.p0     = D;
        pc.p1     = 1u;
        pc.f0     = cfg_.rms_eps;
        rt_.cmd_dispatch(single_cb_, pipes_.op_rmsnorm, &pc, sizeof(pc), 1u);
        rt_.cmd_barrier_compute(single_cb_);
    }

    // LM head: norm_out -> logits
    cmd_linear(single_cb_, output_, sc_.norm_out.bda, sc_.q8_q.bda, sc_.q8_ds.bda,
               sc_.logits.bda, 1u, q8_dp4a_b1, false);
    rt_.cmd_barrier_compute(single_cb_);

    // Device argmax
    {
        PcArgmax pc{sc_.logits.bda, sc_.argmax_out.bda, sc_.argmax_val.bda, static_cast<uint32_t>(cfg_.vocab_size), 1u};
        rt_.cmd_dispatch(single_cb_, pipes_.argmax, &pc, sizeof(pc), 1u);
    }

    rt_.cmd_barrier_host_read(single_cb_);
    rt_.end_cmd(single_cb_);
    single_cb_valid_ = true;
    return true;
#endif
}

// ============================================================================
// Forward Pass: Prefill, Single-Token Decode, Generate
// ============================================================================

bool NemotronHRunner::supports_mamba_rollback() const noexcept {
    const bool mamba_shapes_ok =
        (cfg_.n_mamba_layers == 0) ||
        (cfg_.ssm_d_conv == 4 && cfg_.ssm_n_head > 0 && cfg_.ssm_n_group > 0 &&
         cfg_.ssm_d_state > 0 && cfg_.ssm_d_state <= 128 &&
         (cfg_.ssm_d_inner % cfg_.ssm_n_head) == 0 &&
         (cfg_.ssm_n_head % cfg_.ssm_n_group) == 0);
    if (!initialized_ || !mamba_shapes_ok || verify_max_batch_ < 2) {
        return false;
    }
#if STRIX_HAS_METAL && defined(__APPLE__)
    if (mtl_active_) {
        return mp_.mamba_conv1d_verify.valid() && mp_.mamba_ssm_scan_verify.valid() &&
               mp_.mamba_commit_conv.valid() && mp_.mamba_commit_ssm.valid() &&
               msc_.verify_logits.valid();
    }
#endif
#if STRIX_HAS_VULKAN
    if (!rt_.is_device_lost()) {
        return pipes_.mamba_conv1d_verify.valid() && pipes_.mamba_ssm_scan_verify.valid() &&
               pipes_.mamba_commit_conv.valid() && pipes_.mamba_commit_ssm.valid() &&
               sc_.verify_logits.valid();
    }
#endif
    return false;
}

bool NemotronHRunner::forward_verify_chain(const int32_t* draft_tokens,
                                           int32_t n_draft,
                                           int32_t start_pos,
                                           int32_t* out_argmax,
                                           float* out_logits_all) {
#if STRIX_HAS_METAL && defined(__APPLE__)
    if (mtl_active_) {
        return forward_verify_chain_metal(draft_tokens, n_draft, start_pos, out_argmax, out_logits_all);
    }
#endif
#if STRIX_HAS_VULKAN
    return forward_verify_chain_vulkan(draft_tokens, n_draft, start_pos, out_argmax, out_logits_all);
#else
    (void)draft_tokens; (void)n_draft; (void)start_pos; (void)out_argmax; (void)out_logits_all;
    return false;
#endif
}

bool NemotronHRunner::commit_verify_prefix(int32_t n_accept) {
#if STRIX_HAS_METAL && defined(__APPLE__)
    if (mtl_active_) {
        return commit_verify_prefix_metal(n_accept);
    }
#endif
#if STRIX_HAS_VULKAN
    return commit_verify_prefix_vulkan(n_accept);
#else
    (void)n_accept;
    return false;
#endif
}

bool NemotronHRunner::forward_verify_chain_vulkan(const int32_t* draft_tokens,
                                                  int32_t n_draft,
                                                  int32_t start_pos,
                                                  int32_t* out_argmax,
                                                  float* out_logits_all) {
#if !STRIX_HAS_VULKAN
    (void)draft_tokens; (void)n_draft; (void)start_pos; (void)out_argmax; (void)out_logits_all;
    return false;
#else
    if (!supports_mamba_rollback() || mtl_active_ || rt_.is_device_lost() ||
        !draft_tokens || !out_argmax ||
        n_draft <= 0 || n_draft > verify_max_batch_ ||
        start_pos < 0 || start_pos + n_draft > cfg_.max_seq_len) {
        return false;
    }

    const uint32_t D = static_cast<uint32_t>(cfg_.d_model);
    const uint32_t K = static_cast<uint32_t>(n_draft);
    const bool allow_dp4a = rt_.caps().has_dp4a && parse_env_bool("STRIX_NEMOTRON_DP4A", true);

    float* emb_dst = static_cast<float*>(sc_.x_res.host_ptr);
    for (int32_t i = 0; i < n_draft; ++i) {
        extract_embd_row_generic(tok_embd_type_, tok_embd_host_ptr_, draft_tokens[i],
                                 cfg_.d_model, emb_dst + static_cast<size_t>(i) * D);
    }

    rt_.begin_cmd(work_cb_, true);
    rt_.cmd_barrier_transfer_to_compute(work_cb_);

    for (int32_t il = 0; il < cfg_.n_layers; ++il) {
        cmd_record_layer(work_cb_, layers_[il], static_cast<uint32_t>(start_pos), K,
                         /*use_ctrl=*/false, /*verify_mode=*/true);
    }

    // Final output_norm across all K verify tokens: x_res[0..K-1] -> norm_out[0..K-1]
    {
        PcNemotronOps pc{};
        pc.a_addr = sc_.x_res.bda;
        pc.b_addr = output_norm_.bda;
        pc.c_addr = sc_.norm_out.bda;
        pc.p0     = D;
        pc.p1     = K;
        pc.f0     = cfg_.rms_eps;
        rt_.cmd_dispatch(work_cb_, pipes_.op_rmsnorm, &pc, sizeof(pc), K);
        rt_.cmd_barrier_compute(work_cb_);
    }

    // Batched LM head across all K tokens -> verify_logits[0..K-1, vocab_size]
    cmd_linear(work_cb_, output_, sc_.norm_out.bda, sc_.q8_q.bda, sc_.q8_ds.bda,
               sc_.verify_logits.bda, K, allow_dp4a, false);
    rt_.cmd_barrier_compute(work_cb_);

    // Batched deterministic GPU argmax across all K tokens -> argmax_out[0..K-1]
    {
        PcArgmax apc{sc_.verify_logits.bda, sc_.argmax_out.bda, sc_.argmax_val.bda,
                     static_cast<uint32_t>(cfg_.vocab_size), K};
        rt_.cmd_dispatch(work_cb_, pipes_.argmax, &apc, sizeof(apc), K);
    }

    rt_.cmd_barrier_host_read(work_cb_);
    rt_.end_cmd(work_cb_);
    rt_.submit_and_wait(work_cb_);
    if (rt_.is_device_lost()) return false;

    const auto* ids = static_cast<const uint32_t*>(sc_.argmax_out.host_ptr);
    for (int32_t i = 0; i < n_draft; ++i) {
        out_argmax[i] = static_cast<int32_t>(ids[i]);
    }
    if (out_logits_all) {
        std::memcpy(out_logits_all, sc_.verify_logits.host_ptr,
                    static_cast<size_t>(n_draft) * static_cast<size_t>(cfg_.vocab_size) * sizeof(float));
    }

    verify_pending_   = true;
    verify_start_pos_ = start_pos;
    verify_count_     = n_draft;
    return true;
#endif
}

bool NemotronHRunner::commit_verify_prefix_vulkan(int32_t n_accept) {
#if !STRIX_HAS_VULKAN
    (void)n_accept;
    return false;
#else
    if (!verify_pending_ || mtl_active_ || rt_.is_device_lost() ||
        n_accept < 0 || n_accept > verify_count_) {
        return false;
    }
    if (n_accept == 0) {
        rollback_verify();
        return true;
    }

    const uint32_t conv_dim = static_cast<uint32_t>(cfg_.ssm_conv_dim());
    const uint32_t d_inner  = static_cast<uint32_t>(cfg_.ssm_d_inner);
    const uint32_t n_head   = static_cast<uint32_t>(cfg_.ssm_n_head);
    const uint32_t d_state  = static_cast<uint32_t>(cfg_.ssm_d_state);
    const uint32_t n_group  = static_cast<uint32_t>(cfg_.ssm_n_group);

    PcMamba2Verify base_pc{};
    base_pc.batch = static_cast<uint32_t>(n_accept);
    uint32_t* packs[4] = {&base_pc.path_pack0, &base_pc.path_pack1, &base_pc.path_pack2, &base_pc.path_pack3};
    for (int32_t i = 0; i < n_accept; ++i) {
        const uint32_t ui = static_cast<uint32_t>(i);
        *(packs[ui >> 2]) |= ((ui & 0xFFu) << ((ui & 3u) * 8u));
    }

    if (cfg_.n_mamba_layers > 0) {
        rt_.begin_cmd(work_cb_, true);
        for (int32_t slot = 0; slot < cfg_.n_mamba_layers; ++slot) {
            // 1. O(1) conv_state commit for accepted prefix
            {
                PcMamba2Verify pc = base_pc;
                pc.a_addr = sc_.conv_state[slot].bda;
                pc.b_addr = sc_.verify_conv_in[slot].bda;
                pc.p0     = conv_dim;
                rt_.cmd_dispatch(work_cb_, pipes_.mamba_commit_conv, &pc, sizeof(pc), (conv_dim + 127u) >> 7);
            }
            // 2. Single-pass chunk-parallel ssm_state commit for accepted prefix
            {
                PcMamba2Verify pc = base_pc;
                pc.a_addr = sc_.ssm_state[slot].bda;
                pc.b_addr = sc_.verify_dA[slot].bda;
                pc.c_addr = sc_.verify_x_dt[slot].bda;
                pc.d_addr = sc_.verify_B[slot].bda;
                pc.p0     = d_inner;
                pc.p1     = n_head;
                pc.p2     = d_state;
                pc.p3     = n_group;
                rt_.cmd_dispatch(work_cb_, pipes_.mamba_commit_ssm, &pc, sizeof(pc), d_inner);
            }
        }
        rt_.cmd_barrier_compute(work_cb_);
        rt_.end_cmd(work_cb_);
        rt_.submit_and_wait(work_cb_);
        if (rt_.is_device_lost()) return false;
    }

    cur_pos_        = verify_start_pos_ + n_accept;
    verify_pending_ = false;
    verify_count_   = 0;
    return true;
#endif
}

void NemotronHRunner::rollback_verify() noexcept {
    if (verify_pending_) {
        cur_pos_        = verify_start_pos_;
        verify_pending_ = false;
        verify_count_   = 0;
    }
}

bool NemotronHRunner::prefill(const int32_t* tokens, int32_t n_tokens, int32_t start_pos,
                              float* out_logits, bool compute_logits) {
    if (!initialized_ || is_device_lost() || !tokens || n_tokens <= 0) return false;
    verify_pending_ = false;
    verify_count_   = 0;
#if STRIX_HAS_METAL && defined(__APPLE__)
    if (mtl_active_) {
        return prefill_metal(tokens, n_tokens, start_pos, out_logits, compute_logits);
    }
#endif
#if !STRIX_HAS_VULKAN
    (void)start_pos; (void)out_logits; (void)compute_logits;
    return false;
#else
    if (start_pos + n_tokens > cfg_.max_seq_len) return false;

    const uint32_t D = static_cast<uint32_t>(cfg_.d_model);
    const bool q8_dp4a_b1 = rt_.caps().has_dp4a && parse_env_bool("STRIX_NEMOTRON_Q8_DP4A_B1", true);
    int32_t offset = 0;

    while (offset < n_tokens) {
        const int32_t chunk = std::min<int32_t>(cfg_.max_batch, n_tokens - offset);
        const uint32_t chunk_pos = static_cast<uint32_t>(start_pos + offset);
        const bool is_last = (offset + chunk == n_tokens);

        float* emb_dst = static_cast<float*>(sc_.x_res.host_ptr);
        for (int32_t i = 0; i < chunk; ++i) {
            extract_embd_row_generic(tok_embd_type_, tok_embd_host_ptr_, tokens[offset + i],
                                     cfg_.d_model, emb_dst + static_cast<size_t>(i) * D);
        }

        // Split long chunks into smaller CBs only if needed; 52 layers at batch<=64 fits well under TDR
        rt_.begin_cmd(work_cb_, true);
        rt_.cmd_barrier_transfer_to_compute(work_cb_);

        for (int32_t il = 0; il < cfg_.n_layers; ++il) {
            cmd_record_layer(work_cb_, layers_[il], chunk_pos, static_cast<uint32_t>(chunk), /*use_ctrl=*/false);
        }

        if (is_last && compute_logits) {
            const uint64_t last_x_bda = sc_.x_res.bda + static_cast<uint64_t>(chunk - 1) * D * sizeof(float);
            PcNemotronOps pc{};
            pc.a_addr = last_x_bda;
            pc.b_addr = output_norm_.bda;
            pc.c_addr = sc_.norm_out.bda;
            pc.p0     = D;
            pc.p1     = 1u;
            pc.f0     = cfg_.rms_eps;
            rt_.cmd_dispatch(work_cb_, pipes_.op_rmsnorm, &pc, sizeof(pc), 1u);
            rt_.cmd_barrier_compute(work_cb_);

            cmd_linear(work_cb_, output_, sc_.norm_out.bda, sc_.q8_q.bda, sc_.q8_ds.bda,
                       sc_.logits.bda, 1u, q8_dp4a_b1, false);
            rt_.cmd_barrier_compute(work_cb_);

            PcArgmax apc{sc_.logits.bda, sc_.argmax_out.bda, sc_.argmax_val.bda, static_cast<uint32_t>(cfg_.vocab_size), 1u};
            rt_.cmd_dispatch(work_cb_, pipes_.argmax, &apc, sizeof(apc), 1u);
        }

        rt_.cmd_barrier_host_read(work_cb_);
        rt_.end_cmd(work_cb_);
        rt_.submit_and_wait(work_cb_);
        if (rt_.is_device_lost()) return false;

        offset += chunk;
        cur_pos_ = start_pos + offset;
    }

    if (out_logits && compute_logits) {
        std::memcpy(out_logits, sc_.logits.host_ptr, static_cast<size_t>(cfg_.vocab_size) * sizeof(float));
    }
    return true;
#endif
}

int32_t NemotronHRunner::forward_single(int32_t token_id, int32_t pos, float* out_logits) {
    if (!initialized_ || is_device_lost() || pos < 0 || pos >= cfg_.max_seq_len) return -1;
    verify_pending_ = false;
    verify_count_   = 0;
#if STRIX_HAS_METAL && defined(__APPLE__)
    if (mtl_active_) {
        return forward_single_metal(token_id, pos, out_logits);
    }
#endif
#if !STRIX_HAS_VULKAN
    (void)token_id; (void)out_logits;
    return -1;
#else
    extract_embd_row_generic(tok_embd_type_, tok_embd_host_ptr_, token_id,
                             cfg_.d_model, static_cast<float*>(sc_.x_res.host_ptr));

    auto* ctrl = static_cast<StepControlBlock*>(sc_.step_ctrl.host_ptr);
    ctrl->pos        = static_cast<uint32_t>(pos);
    ctrl->kv_len     = static_cast<uint32_t>(pos + 1);
    ctrl->batch_size = 1u;

    if (single_cb_valid_) {
        rt_.submit_and_wait(single_cb_);
    } else {
        if (!prefill(&token_id, 1, pos, out_logits, true)) return -1;
        return static_cast<int32_t>(*static_cast<const uint32_t*>(sc_.argmax_out.host_ptr));
    }
    if (rt_.is_device_lost()) return -1;

    cur_pos_ = pos + 1;
    if (out_logits) {
        std::memcpy(out_logits, sc_.logits.host_ptr, static_cast<size_t>(cfg_.vocab_size) * sizeof(float));
    }
    return static_cast<int32_t>(*static_cast<const uint32_t*>(sc_.argmax_out.host_ptr));
#endif
}

int32_t NemotronHRunner::generate(const int32_t* prompt_tokens,
                                  int32_t n_prompt,
                                  const strix_gen_params_t& gen,
                                  strix_token_cb_t callback,
                                  void* user_data,
                                  strix_metrics_t* out_metrics) {
    if (!initialized_ || !prompt_tokens || n_prompt <= 0) return -1;
    if (is_device_lost()) return -2;

    rng_state_ = (gen.seed != 0) ? gen.seed : 0x9E3779B97F4A7C15ULL;
    reset();

    const double t_p0 = now_ms();
    if (!prefill(prompt_tokens, n_prompt, 0, nullptr, /*compute_logits=*/true)) {
        return is_device_lost() ? -2 : -1;
    }
    const double t_p1 = now_ms();

#if STRIX_HAS_METAL && defined(__APPLE__)
    const float* logits_ptr = mtl_active_
        ? static_cast<const float*>(msc_.logits.host_ptr)
        : static_cast<const float*>(sc_.logits.host_ptr);
    const uint32_t* argmax_ptr = mtl_active_
        ? static_cast<const uint32_t*>(msc_.argmax_out.host_ptr)
        : static_cast<const uint32_t*>(sc_.argmax_out.host_ptr);
#else
    const auto* logits_ptr = static_cast<const float*>(sc_.logits.host_ptr);
    const auto* argmax_ptr = static_cast<const uint32_t*>(sc_.argmax_out.host_ptr);
#endif
    int32_t cur_tok = (gen.temperature <= 0.0f)
        ? static_cast<int32_t>(*argmax_ptr)
        : sample_logits_cpu(logits_ptr, cfg_.vocab_size, gen.temperature,
                            gen.top_k > 0 ? gen.top_k : 40,
                            gen.top_p > 0.0f ? gen.top_p : 0.95f,
                            &rng_state_);

    const int32_t max_tokens = gen.max_tokens > 0 ? gen.max_tokens : 256;
    int32_t generated = 0;

    auto emit_one = [&](int32_t tok) -> bool {
        if (tokenizer_.is_stop_token(tok)) return false;
        ++generated;
        if (callback) {
            std::string piece = tokenizer_.decode_token(tok, /*skip_special=*/false);
            if (callback(tok, piece.c_str(), user_data) != 0) return false;
        }
        return generated < max_tokens;
    };

    const double t_d0 = now_ms();
    bool keep_going = emit_one(cur_tok);
    int32_t pos = n_prompt;

    spec_stats_ = {};
    const bool use_spec = speculative_enabled_ && supports_mamba_rollback() && (gen.temperature <= 0.0f);
    PromptLookupDrafter drafter;
    SpeculativeTargetView dummy_view{};
    if (use_spec) {
        const int32_t max_d = std::min<int32_t>(6, verify_max_batch_ - 1);
        drafter.set_config(/*min_draft=*/2, std::max<int32_t>(2, max_d), /*allow_3gram=*/true, /*max_branches=*/1);
        drafter.reset_context(prompt_tokens, n_prompt);
        drafter.push_token(cur_tok);
    }

    while (keep_going && pos < cfg_.max_seq_len - 2) {
        if (use_spec) {
            const int32_t avail_ctx  = (cfg_.max_seq_len - 1) - pos;
            const int32_t max_nodes  = std::min<int32_t>({verify_max_batch_, avail_ctx, 7});
            DraftTree tree{};
            if (max_nodes >= 3 && drafter.draft_tree(nullptr, dummy_view, cur_tok, pos, max_nodes, &tree) &&
                tree.num_nodes >= 2) {
                int32_t argmax_ids[kVerifyMaxTokens]{};
                if (!forward_verify_chain(tree.token_ids, tree.num_nodes, pos, argmax_ids, nullptr)) {
                    rollback_verify();
                    return is_device_lost() ? -2 : generated;
                }
                int32_t accepted_drafts = 0;
                while (accepted_drafts < tree.num_nodes - 1 &&
                       argmax_ids[accepted_drafts] == tree.token_ids[accepted_drafts + 1]) {
                    ++accepted_drafts;
                }
                int32_t emit_n = 0;
                for (int32_t i = 0; i <= accepted_drafts; ++i) {
                    const int32_t next_t = argmax_ids[i];
                    keep_going = emit_one(next_t);
                    drafter.push_token(next_t);
                    cur_tok = next_t;
                    emit_n = i + 1;
                    if (!keep_going) break;
                }
                if (!commit_verify_prefix(emit_n)) {
                    rollback_verify();
                    return is_device_lost() ? -2 : generated;
                }
                ++spec_stats_.verify_batches;
                spec_stats_.drafted_tokens  += (tree.num_nodes - 1);
                spec_stats_.accepted_tokens += (emit_n - 1);
                if (emit_n < tree.num_nodes) ++spec_stats_.rollbacks;
                pos += emit_n;
                continue;
            }
        }

        const int32_t greedy_next = forward_single(cur_tok, pos, nullptr);
        if (greedy_next < 0) {
            return is_device_lost() ? -2 : generated;
        }
        ++pos;
        cur_tok = (gen.temperature <= 0.0f)
            ? greedy_next
            : sample_logits_cpu(logits_ptr, cfg_.vocab_size, gen.temperature,
                                gen.top_k > 0 ? gen.top_k : 40,
                                gen.top_p > 0.0f ? gen.top_p : 0.95f,
                                &rng_state_);
        keep_going = emit_one(cur_tok);
        if (use_spec) {
            drafter.push_token(cur_tok);
        }
    }
    const double t_d1 = now_ms();

    if (out_metrics) {
        out_metrics->prompt_tokens       = n_prompt;
        out_metrics->generated_tokens    = generated;
        out_metrics->prefill_ms          = t_p1 - t_p0;
        out_metrics->decode_ms           = t_d1 - t_d0;
        out_metrics->prefill_tok_per_sec = (t_p1 > t_p0) ? (1000.0 * n_prompt / (t_p1 - t_p0)) : 0.0;
        out_metrics->decode_tok_per_sec  = (t_d1 > t_d0 && generated > 1)
                                             ? (1000.0 * (generated - 1) / (t_d1 - t_d0))
                                             : 0.0;
    }
    return generated;
}

// ============================================================================
// Apple Silicon Metal 4 Backend (Zero-Copy UMA + Mamba-2 + ReLU^2 MoE + NoPE GQA)
// ============================================================================
#if STRIX_HAS_METAL

void NemotronHRunner::destroy_metal() {
#if defined(__APPLE__)
    if (mtl_.is_initialized()) {
        mtl_.wait_idle();
        auto d = [&](MetalComputePipeline& p) { mtl_.destroy_pipeline(p); };
        d(mp_.gemv_f32);
        d(mp_.gemv_f16);
        d(mp_.gemv_bf16);
        d(mp_.gemv_q4_0);
        d(mp_.gemm_q4_0);
        d(mp_.gemv_q5_0);
        d(mp_.gemm_q5_0);
        d(mp_.gemv_q8_0);
        d(mp_.gemv_q4_k);
        d(mp_.gemv_q5_k);
        d(mp_.gemv_q6_k);
        d(mp_.mamba_conv1d);
        d(mp_.mamba_ssm_scan);
        d(mp_.mamba_group_norm);
        d(mp_.mamba_conv1d_verify);
        d(mp_.mamba_ssm_scan_verify);
        d(mp_.mamba_commit_conv);
        d(mp_.mamba_commit_ssm);
        d(mp_.moe_router);
        d(mp_.moe_group_experts);
        d(mp_.moe_up_q5_0);
        d(mp_.moe_up_f32);
        d(mp_.moe_down_q5_0);
        d(mp_.moe_down_q8_0);
        d(mp_.moe_down_f32);
        d(mp_.moe_up_q5_0_grp);
        d(mp_.moe_down_q5_0_grp);
        d(mp_.moe_down_q8_0_grp);
        d(mp_.moe_combine);
        d(mp_.op_rmsnorm);
        d(mp_.op_relu2);
        d(mp_.op_add);
        d(mp_.op_add2);
        d(mp_.op_kv_write);
        d(mp_.op_nope_attn);
        d(mp_.op_argmax);
        for (auto& fb : mtl_mmap_files_) {
            mtl_.free_buffer(fb);
        }
        mtl_mmap_files_.clear();
        mtl_state_arena_.destroy();
        mtl_weight_arena_.destroy();
        mtl_.destroy();
    }
#endif
    msc_ = {};
    mtl_output_norm_ = {};
    mtl_output_ = {};
    mtl_layers_.clear();
    mtl_active_       = false;
    verify_pending_   = false;
    verify_start_pos_ = 0;
    verify_count_     = 0;
    verify_max_batch_ = 0;
}

bool NemotronHRunner::init_metal(const NemotronHLoadOptions& opts,
                                 const std::string& gguf_path,
                                 std::string* err) {
#if !defined(__APPLE__)
    (void)opts; (void)gguf_path;
    if (err) *err = "Metal backend is only available on Apple Silicon";
    return false;
#else
    const double t0 = now_ms();
    if (!archive_.open(gguf_path, err)) return false;
    if (!NemotronHConfig::from_archive(archive_, opts.max_seq_len, opts.max_batch, opts.use_int8_kv, cfg_, err)) {
        return false;
    }
    if (!tokenizer_.init(archive_, err)) return false;
    const int32_t ord = opts.device_ordinal >= 0 ? opts.device_ordinal : 0;
    if (!mtl_.init(ord, err)) return false;

#ifdef STRIX_DEFAULT_METAL_SHADER_DIR
    const std::string sdir = opts.shader_dir.empty() ? std::string(STRIX_DEFAULT_METAL_SHADER_DIR) : opts.shader_dir;
#else
    const std::string sdir = opts.shader_dir.empty() ? std::string("metal_shaders") : opts.shader_dir;
#endif
    if (!mtl_.load_shader_directory(sdir, err)) {
        destroy_metal();
        return false;
    }

    std::string merr;
    auto load_pipe = [&](MetalComputePipeline& dst, const char* fn, const char* file) -> bool {
        dst = mtl_.create_pipeline(fn, file, {}, &merr);
        if (!dst.valid()) {
            if (err) *err = std::string("Metal pipeline failed (") + fn + " @ " + file + "): " + merr;
            return false;
        }
        return true;
    };

    auto fail_mtl = [&]() -> bool {
        destroy_metal();
        return false;
    };

    if (!load_pipe(mp_.gemv_f32,          "gemv_f32",                       "gemv_f32"))          return fail_mtl();
    if (!load_pipe(mp_.gemv_f16,          "gemv_f16",                       "gemv_f16"))          return fail_mtl();
    if (!load_pipe(mp_.gemv_bf16,         "gemv_bf16",                      "gemv_bf16"))         return fail_mtl();
    if (!load_pipe(mp_.gemv_q4_0,         "gemv_q4_0",                      "gemv_q4_0"))         return fail_mtl();
    if (!load_pipe(mp_.gemm_q4_0,         "gemm_q4_0",                      "gemm_q4_0"))         return fail_mtl();
    if (!load_pipe(mp_.gemv_q5_0,         "gemv_q5_0",                      "gemv_q5_0"))         return fail_mtl();
    if (!load_pipe(mp_.gemm_q5_0,         "gemm_q5_0",                      "gemv_q5_0"))         return fail_mtl();
    if (!load_pipe(mp_.gemv_q8_0,         "gemv_q8_0",                      "gemv_q8_0"))         return fail_mtl();
    if (!load_pipe(mp_.gemv_q4_k,         "gemv_q4_k",                      "gemv_q4_k"))         return fail_mtl();
    if (!load_pipe(mp_.gemv_q5_k,         "gemv_q5_k",                      "gemv_q5_k"))         return fail_mtl();
    if (!load_pipe(mp_.gemv_q6_k,         "gemv_q6_k",                      "gemv_q6_k"))         return fail_mtl();
    if (!load_pipe(mp_.mamba_conv1d,          "nemotron_h_conv1d_silu",         "nemotron_h_mamba2")) return fail_mtl();
    if (!load_pipe(mp_.mamba_ssm_scan,        "nemotron_h_ssm_scan_gate",       "nemotron_h_mamba2")) return fail_mtl();
    if (!load_pipe(mp_.mamba_group_norm,      "nemotron_h_group_rmsnorm",       "nemotron_h_mamba2")) return fail_mtl();
    if (!load_pipe(mp_.mamba_conv1d_verify,   "nemotron_h_conv1d_silu_verify",  "nemotron_h_mamba2")) return fail_mtl();
    if (!load_pipe(mp_.mamba_ssm_scan_verify, "nemotron_h_ssm_scan_gate_verify","nemotron_h_mamba2")) return fail_mtl();
    if (!load_pipe(mp_.mamba_commit_conv,     "nemotron_h_mamba2_commit_conv",  "nemotron_h_mamba2")) return fail_mtl();
    if (!load_pipe(mp_.mamba_commit_ssm,      "nemotron_h_mamba2_commit_ssm",   "nemotron_h_mamba2")) return fail_mtl();
    if (!load_pipe(mp_.moe_router,        "nemotron_h_router_topk",         "nemotron_h_moe"))    return fail_mtl();
    if (!load_pipe(mp_.moe_group_experts, "nemotron_h_moe_group_experts",   "nemotron_h_moe"))    return fail_mtl();
    if (!load_pipe(mp_.moe_up_q5_0,       "nemotron_h_moe_up_relu2_q5_0",   "nemotron_h_moe"))    return fail_mtl();
    if (!load_pipe(mp_.moe_up_f32,        "nemotron_h_moe_up_relu2_f32",    "nemotron_h_moe"))    return fail_mtl();
    if (!load_pipe(mp_.moe_down_q5_0,     "nemotron_h_moe_down_combine_q5_0","nemotron_h_moe"))   return fail_mtl();
    if (!load_pipe(mp_.moe_down_q8_0,     "nemotron_h_moe_down_combine_q8_0","nemotron_h_moe"))   return fail_mtl();
    if (!load_pipe(mp_.moe_down_f32,      "nemotron_h_moe_down_combine_f32","nemotron_h_moe"))    return fail_mtl();
    if (!load_pipe(mp_.moe_up_q5_0_grp,   "nemotron_h_moe_up_relu2_q5_0_grouped", "nemotron_h_moe")) return fail_mtl();
    if (!load_pipe(mp_.moe_down_q5_0_grp, "nemotron_h_moe_down_q5_0_grouped","nemotron_h_moe"))   return fail_mtl();
    if (!load_pipe(mp_.moe_down_q8_0_grp, "nemotron_h_moe_down_q8_0_grouped","nemotron_h_moe"))   return fail_mtl();
    if (!load_pipe(mp_.moe_combine,       "nemotron_h_moe_combine",         "nemotron_h_moe"))    return fail_mtl();
    if (!load_pipe(mp_.op_rmsnorm,        "nemotron_h_rmsnorm",             "nemotron_h_ops"))    return fail_mtl();
    if (!load_pipe(mp_.op_relu2,          "nemotron_h_relu2",               "nemotron_h_ops"))    return fail_mtl();
    if (!load_pipe(mp_.op_add,            "nemotron_h_add",                 "nemotron_h_ops"))    return fail_mtl();
    if (!load_pipe(mp_.op_add2,           "nemotron_h_add2",                "nemotron_h_ops"))    return fail_mtl();
    if (!load_pipe(mp_.op_kv_write,       "nemotron_h_kv_write",            "nemotron_h_ops"))    return fail_mtl();
    if (!load_pipe(mp_.op_nope_attn,      "nemotron_h_nope_attn",           "nemotron_h_ops"))    return fail_mtl();
    if (!load_pipe(mp_.op_argmax,         "nemotron_h_argmax",              "nemotron_h_ops"))    return fail_mtl();

    // Zero-copy UMA aliasing over mmap'd GGUF files (zero RAM duplication for 23 GiB Cascade-3 on 32 GiB M6)
    const uint64_t max_buf_len = mtl_.caps().max_buffer_length;
    for (const auto& mf : archive_.files()) {
        if (mf.borrowed || mf.no_mmap || !mf.mmap_base || mf.file_size == 0) continue;
        const size_t aligned_sz = (mf.file_size + kDarwinPageSize - 1ULL) & ~(kDarwinPageSize - 1ULL);
        if (max_buf_len > 0 && aligned_sz > max_buf_len) continue;
        MetalBufferRef wrapped = mtl_.wrap_no_copy(mf.mmap_base, aligned_sz, nullptr);
        if (wrapped.valid()) {
            mtl_mmap_files_.push_back(wrapped);
        }
    }

    auto try_alias_mmap = [&](const uint8_t* ptr, size_t byte_size) -> MetalBufferRef {
        if (!ptr || byte_size == 0) return {};
        const uintptr_t p = reinterpret_cast<uintptr_t>(ptr);
        for (const auto& fb : mtl_mmap_files_) {
            const uintptr_t base = reinterpret_cast<uintptr_t>(fb.host_ptr);
            if (p >= base && (p - base) + byte_size <= fb.size) {
                const size_t off = static_cast<size_t>(p - base);
                if ((off & 3ULL) == 0ULL) {
                    MetalBufferRef sub{};
                    sub.mtl_buffer  = fb.mtl_buffer;
                    sub.gpu_address = fb.gpu_address ? (fb.gpu_address + off) : 0;
                    sub.host_ptr    = const_cast<uint8_t*>(ptr);
                    sub.size        = byte_size;
                    sub.offset      = fb.offset + off;
                    sub.is_suballoc = true;
                    sub.is_no_copy  = true;
                    return sub;
                }
            }
        }
        return {};
    };

    mtl_weight_arena_.init(&mtl_, mtl_mmap_files_.empty() ? (64ULL << 20) : (16ULL << 20));
    mtl_state_arena_.init(&mtl_, 64ULL << 20);

    auto up_tensor = [&](const std::string& name, bool required, MtlTensor& out) -> bool {
        const auto* ti = archive_.find_tensor(name);
        if (!ti) {
            if (required) {
                if (err) *err = "Missing required Nemotron-H GGUF tensor: " + name;
                return false;
            }
            out = {};
            return true;
        }
        MetalBufferRef buf = try_alias_mmap(ti->host_ptr, ti->byte_size);
        if (!buf.valid()) {
            buf = mtl_weight_arena_.alloc_copy(ti->host_ptr, ti->byte_size, 256);
        }
        if (!buf.valid()) {
            if (err) *err = "Failed to bind Metal tensor: " + name;
            return false;
        }
        out.buf   = buf;
        out.type  = ti->type;
        out.bytes = ti->byte_size;
        for (int d = 0; d < 4; ++d) out.ne[d] = static_cast<uint32_t>(ti->ne[d]);
        return true;
    };

    const auto* emb_ti = archive_.find_tensor("token_embd.weight");
    if (!emb_ti) {
        if (err) *err = "Missing required GGUF tensor: token_embd.weight";
        return fail_mtl();
    }
    tok_embd_host_ptr_ = emb_ti->host_ptr;
    tok_embd_type_     = emb_ti->type;

    if (!up_tensor("output_norm.weight", true, mtl_output_norm_)) return fail_mtl();
    if (!up_tensor("output.weight", true, mtl_output_)) return fail_mtl();

    mtl_layers_.resize(static_cast<size_t>(cfg_.n_layers));
    for (int32_t il = 0; il < cfg_.n_layers; ++il) {
        auto& lw = mtl_layers_[il];
        lw.layer_idx  = il;
        lw.kind       = cfg_.layer_kind[il];
        lw.mamba_slot = cfg_.mamba_slot[il];
        lw.attn_slot  = cfg_.attn_slot[il];
        const std::string pfx = "blk." + std::to_string(il) + ".";

        if (!up_tensor(pfx + "attn_norm.weight", true, lw.attn_norm)) return fail_mtl();

        if (lw.kind == NemotronHLayerKind::Mamba2) {
            if (!up_tensor(pfx + "ssm_in.weight",     true, lw.ssm_in))       return fail_mtl();
            if (!up_tensor(pfx + "ssm_out.weight",    true, lw.ssm_out))      return fail_mtl();
            if (!up_tensor(pfx + "ssm_conv1d.weight", true, lw.ssm_conv1d_w)) return fail_mtl();
            if (!up_tensor(pfx + "ssm_conv1d.bias",   true, lw.ssm_conv1d_b)) return fail_mtl();
            if (!up_tensor(pfx + "ssm_a",             true, lw.ssm_a))        return fail_mtl();
            if (!up_tensor(pfx + "ssm_d",             true, lw.ssm_d))        return fail_mtl();
            if (!up_tensor(pfx + "ssm_dt.bias",       true, lw.ssm_dt_b))     return fail_mtl();
            if (!up_tensor(pfx + "ssm_norm.weight",   true, lw.ssm_norm))     return fail_mtl();
        } else if (lw.kind == NemotronHLayerKind::MoeFfn) {
            if (!up_tensor(pfx + "ffn_gate_inp.weight",   true,  lw.ffn_gate_inp))   return fail_mtl();
            if (!up_tensor(pfx + "exp_probs_b.bias",      false, lw.exp_probs_b))    return fail_mtl();
            if (!up_tensor(pfx + "ffn_up_exps.weight",    true,  lw.ffn_up_exps))    return fail_mtl();
            if (!up_tensor(pfx + "ffn_down_exps.weight",  true,  lw.ffn_down_exps))  return fail_mtl();
            if (!up_tensor(pfx + "ffn_up_shexp.weight",   false, lw.ffn_up_shexp))   return fail_mtl();
            if (!up_tensor(pfx + "ffn_down_shexp.weight", false, lw.ffn_down_shexp)) return fail_mtl();
            lw.up_exp_stride   = lw.ffn_up_exps.bytes / static_cast<uint64_t>(std::max<uint32_t>(1u, lw.ffn_up_exps.ne[2]));
            lw.down_exp_stride = lw.ffn_down_exps.bytes / static_cast<uint64_t>(std::max<uint32_t>(1u, lw.ffn_down_exps.ne[2]));
        } else if (lw.kind == NemotronHLayerKind::DenseFfn) {
            if (!up_tensor(pfx + "ffn_up.weight",   true, lw.ffn_up_dense))   return fail_mtl();
            if (!up_tensor(pfx + "ffn_down.weight", true, lw.ffn_down_dense)) return fail_mtl();
        } else if (lw.kind == NemotronHLayerKind::Attention) {
            if (!up_tensor(pfx + "attn_q.weight",      true, lw.attn_q))      return fail_mtl();
            if (!up_tensor(pfx + "attn_k.weight",      true, lw.attn_k))      return fail_mtl();
            if (!up_tensor(pfx + "attn_v.weight",      true, lw.attn_v))      return fail_mtl();
            if (!up_tensor(pfx + "attn_output.weight", true, lw.attn_output)) return fail_mtl();
        }
    }

    // Allocate shared UMA state & scratch buffers
    auto alloc_z = [&](size_t bytes) -> MetalBufferRef {
        return mtl_state_arena_.alloc_zeroed(std::max<size_t>(bytes, 256u), 256);
    };
    const size_t mb   = static_cast<size_t>(cfg_.max_batch);
    const size_t D    = static_cast<size_t>(cfg_.d_model);
    const size_t topk = static_cast<size_t>(std::max<int32_t>(1, cfg_.n_experts_used));
    const size_t F    = static_cast<size_t>(std::max<int32_t>(32, cfg_.moe_ffn));
    size_t max_dense_f = static_cast<size_t>(std::max<int32_t>(32, cfg_.shared_ffn));
    for (int32_t fl : cfg_.ffn_len_per_layer) max_dense_f = std::max<size_t>(max_dense_f, static_cast<size_t>(std::max(0, fl)));
    const size_t n_exp = static_cast<size_t>(std::max<int32_t>(1, cfg_.n_experts));

    msc_.x_res    = alloc_z(mb * D * sizeof(float));
    msc_.norm_out = alloc_z(mb * D * sizeof(float));

    const size_t conv_dim = static_cast<size_t>(cfg_.ssm_conv_dim());
    const size_t in_dim   = static_cast<size_t>(cfg_.ssm_in_proj_dim());
    const size_t d_inner  = static_cast<size_t>(cfg_.ssm_d_inner);
    const size_t d_state  = static_cast<size_t>(cfg_.ssm_d_state);
    msc_.zx_bc_dt = alloc_z(mb * in_dim * sizeof(float));
    msc_.conv_out = alloc_z(mb * conv_dim * sizeof(float));
    msc_.mamba_y  = alloc_z(mb * d_inner * sizeof(float));
    msc_.proj_out = alloc_z(mb * D * sizeof(float));
    verify_max_batch_ = std::min<int32_t>(cfg_.max_batch, kVerifyMaxTokens);
    const size_t vmb  = static_cast<size_t>(std::max<int32_t>(1, verify_max_batch_));

    msc_.conv_state.resize(static_cast<size_t>(cfg_.n_mamba_layers));
    msc_.ssm_state.resize(static_cast<size_t>(cfg_.n_mamba_layers));
    msc_.verify_conv_in.resize(static_cast<size_t>(cfg_.n_mamba_layers));
    msc_.verify_dA.resize(static_cast<size_t>(cfg_.n_mamba_layers));
    msc_.verify_x_dt.resize(static_cast<size_t>(cfg_.n_mamba_layers));
    msc_.verify_B.resize(static_cast<size_t>(cfg_.n_mamba_layers));
    for (int32_t i = 0; i < cfg_.n_mamba_layers; ++i) {
        msc_.conv_state[i]     = alloc_z(static_cast<size_t>(std::max(1, cfg_.ssm_d_conv - 1)) * conv_dim * sizeof(float));
        msc_.ssm_state[i]      = alloc_z(d_inner * d_state * sizeof(float));
        msc_.verify_conv_in[i] = alloc_z(vmb * conv_dim * sizeof(float));
        msc_.verify_dA[i]      = alloc_z(vmb * static_cast<size_t>(std::max(1, cfg_.ssm_n_head)) * sizeof(float));
        msc_.verify_x_dt[i]    = alloc_z(vmb * d_inner * sizeof(float));
        msc_.verify_B[i]       = alloc_z(vmb * static_cast<size_t>(std::max(1, cfg_.ssm_n_group)) * d_state * sizeof(float));
        if (!msc_.conv_state[i].valid() || !msc_.ssm_state[i].valid() ||
            !msc_.verify_conv_in[i].valid() || !msc_.verify_dA[i].valid() ||
            !msc_.verify_x_dt[i].valid() || !msc_.verify_B[i].valid()) {
            if (err) *err = "Failed to allocate NemotronH Metal Mamba-2 state/verify buffers";
            return fail_mtl();
        }
    }

    msc_.router_logits  = alloc_z(mb * n_exp * sizeof(float));
    msc_.topk_ids       = alloc_z(mb * topk * sizeof(uint32_t));
    msc_.topk_weights   = alloc_z(mb * topk * sizeof(float));
    msc_.moe_act        = alloc_z(mb * topk * F * sizeof(float));
    msc_.moe_down_buf   = alloc_z(mb * topk * D * sizeof(float));
    msc_.moe_out        = alloc_z(mb * D * sizeof(float));
    msc_.moe_exp_counts = alloc_z(n_exp * sizeof(uint32_t));
    msc_.moe_exp_slots  = alloc_z(n_exp * mb * sizeof(uint32_t));
    msc_.sh_act         = alloc_z(mb * max_dense_f * sizeof(float));
    msc_.sh_out         = alloc_z(mb * D * sizeof(float));

    const size_t q_dim  = static_cast<size_t>(std::max(1, cfg_.n_heads)) * static_cast<size_t>(std::max(1, cfg_.head_dim));
    const size_t kv_h   = static_cast<size_t>(std::max<int32_t>(1, cfg_.attn_kv_heads()));
    const size_t kv_dim = kv_h * static_cast<size_t>(std::max(1, cfg_.head_dim));
    msc_.attn_q   = alloc_z(mb * q_dim * sizeof(float));
    msc_.attn_k   = alloc_z(mb * kv_dim * sizeof(float));
    msc_.attn_v   = alloc_z(mb * kv_dim * sizeof(float));
    msc_.attn_out = alloc_z(mb * q_dim * sizeof(float));

    msc_.k_cache.resize(static_cast<size_t>(cfg_.n_attn_layers));
    msc_.v_cache.resize(static_cast<size_t>(cfg_.n_attn_layers));
    if (cfg_.kv_int8) {
        msc_.k_scale.resize(static_cast<size_t>(cfg_.n_attn_layers));
        msc_.v_scale.resize(static_cast<size_t>(cfg_.n_attn_layers));
    }
    const size_t kv_elem_sz = cfg_.kv_int8 ? 1u : 2u;
    const size_t kv_bytes   = static_cast<size_t>(cfg_.max_seq_len) * kv_dim * kv_elem_sz;
    const size_t sc_bytes   = static_cast<size_t>(cfg_.max_seq_len) * kv_h * sizeof(float);
    for (int32_t i = 0; i < cfg_.n_attn_layers; ++i) {
        msc_.k_cache[i] = alloc_z(kv_bytes);
        msc_.v_cache[i] = alloc_z(kv_bytes);
        if (cfg_.kv_int8) {
            msc_.k_scale[i] = alloc_z(sc_bytes);
            msc_.v_scale[i] = alloc_z(sc_bytes);
        }
    }

    msc_.logits        = alloc_z(static_cast<size_t>(cfg_.vocab_size) * sizeof(float));
    msc_.verify_logits = alloc_z(vmb * static_cast<size_t>(cfg_.vocab_size) * sizeof(float));
    msc_.argmax_out    = alloc_z(vmb * sizeof(uint32_t));
    msc_.argmax_val    = alloc_z(vmb * sizeof(float));

    if (!msc_.x_res.valid() || !msc_.logits.valid() || !msc_.verify_logits.valid() ||
        !msc_.argmax_out.valid() || !msc_.argmax_val.valid()) {
        if (err) *err = "Failed to allocate NemotronH Metal state buffers";
        return fail_mtl();
    }

    mtl_active_          = true;
    initialized_         = true;
    cur_pos_             = 0;
    verify_pending_      = false;
    verify_start_pos_    = 0;
    verify_count_        = 0;
    speculative_enabled_ = opts.enable_speculative || parse_env_bool("STRIX_NEMOTRON_SPEC", false);

    std::printf(
        "[nemotron-h] Loaded %s (%s) in %.2fs | layers=%d (Mamba2=%d, MoE=%d, Dense=%d, Attn=%d) "
        "d_model=%d vocab=%d experts=%d/%d kv=%s ctx=%d batch=%d | mmap_no_copy=%zu state=%.1f MiB | GPU=%s\n",
        cfg_.model_name.c_str(), cfg_.arch_name.c_str(), (now_ms() - t0) / 1000.0,
        cfg_.n_layers, cfg_.n_mamba_layers, cfg_.n_moe_layers, cfg_.n_dense_layers, cfg_.n_attn_layers,
        cfg_.d_model, cfg_.vocab_size, cfg_.n_experts_used, cfg_.n_experts,
        cfg_.kv_int8 ? "INT8" : "FP16", cfg_.max_seq_len, cfg_.max_batch,
        mtl_mmap_files_.size(),
        static_cast<double>(mtl_state_arena_.total_slab_bytes()) / (1024.0 * 1024.0),
        mtl_.caps().device_name.c_str());
    std::fflush(stdout);
    return true;
#endif
}

void NemotronHRunner::reset_metal() {
#if defined(__APPLE__)
    if (!mtl_active_) return;
    mtl_.wait_idle();
    for (auto& b : msc_.conv_state) {
        if (b.valid()) std::memset(b.host_ptr, 0, b.size);
    }
    for (auto& b : msc_.ssm_state) {
        if (b.valid()) std::memset(b.host_ptr, 0, b.size);
    }
    cur_pos_          = 0;
    verify_pending_   = false;
    verify_start_pos_ = 0;
    verify_count_     = 0;
#endif
}

bool NemotronHRunner::mtl_dispatch_linear(void* enc, void* cb, const MtlTensor& w,
                                          const MetalBufferRef& x_buf, size_t x_off,
                                          const MetalBufferRef& y_buf, size_t y_off,
                                          uint32_t batch) {
#if !defined(__APPLE__)
    (void)enc; (void)cb; (void)w; (void)x_buf; (void)x_off; (void)y_buf; (void)y_off; (void)batch;
    return false;
#else
    const uint32_t K = w.in_dim();
    const uint32_t N = w.out_dim();
    if (!w.valid() || !x_buf.valid() || !y_buf.valid() || K == 0u || N == 0u || batch == 0u) return false;
    struct MtlGemvPc { uint32_t K, N, B, flags; };

    // Fast Metal Q5_0 paths (Cascade-3 primary quant)
    if (w.type == GgmlType::Q5_0 && (K & 31u) == 0u) {
        if (batch >= 16u && mp_.gemm_q5_0.valid()) {
            MtlGemvPc pc{K, N, batch, 0u};
            mtl_.encoder_set_pipeline(enc, mp_.gemm_q5_0);
            mtl_.encoder_set_bytes(enc, &pc, sizeof(pc), 0, cb);
            mtl_.encoder_set_buffer(enc, &w.buf, 0, 1);
            mtl_.encoder_set_buffer(enc, &x_buf, x_off, 2);
            mtl_.encoder_set_buffer(enc, &y_buf, y_off, 3);
            mtl_.encoder_dispatch_threadgroups(enc, (N + 31u) / 32u, (batch + 31u) / 32u, 1u, 128u, 1u, 1u);
            return true;
        }
        MtlGemvPc pc{K, N, batch, 0u};
        mtl_.encoder_set_pipeline(enc, mp_.gemv_q5_0);
        mtl_.encoder_set_bytes(enc, &pc, sizeof(pc), 0, cb);
        mtl_.encoder_set_buffer(enc, &w.buf, 0, 1);
        mtl_.encoder_set_buffer(enc, &x_buf, x_off, 2);
        mtl_.encoder_set_buffer(enc, &y_buf, y_off, 3);
        const uint32_t n_wg = (N + 15u) / 16u;
        mtl_.encoder_dispatch_threadgroups(enc, std::min<uint32_t>(n_wg, 32768u), (n_wg + 32767u) / 32768u, batch, 128u, 1u, 1u);
        return true;
    }

    if (w.type == GgmlType::Q4_0 && (K & 31u) == 0u) {
        if (batch >= 16u && mp_.gemm_q4_0.valid()) {
            MtlGemvPc pc{K, N, batch, 0u};
            mtl_.encoder_set_pipeline(enc, mp_.gemm_q4_0);
            mtl_.encoder_set_bytes(enc, &pc, sizeof(pc), 0, cb);
            mtl_.encoder_set_buffer(enc, &w.buf, 0, 1);
            mtl_.encoder_set_buffer(enc, &x_buf, x_off, 2);
            mtl_.encoder_set_buffer(enc, &y_buf, y_off, 3);
            mtl_.encoder_dispatch_threadgroups(enc, (N + 31u) / 32u, (batch + 31u) / 32u, 1u, 128u, 1u, 1u);
            return true;
        }
        MtlGemvPc pc{K, N, batch, 0u};
        mtl_.encoder_set_pipeline(enc, mp_.gemv_q4_0);
        mtl_.encoder_set_bytes(enc, &pc, sizeof(pc), 0, cb);
        mtl_.encoder_set_buffer(enc, &w.buf, 0, 1);
        mtl_.encoder_set_buffer(enc, &x_buf, x_off, 2);
        mtl_.encoder_set_buffer(enc, &y_buf, y_off, 3);
        const uint32_t n_wg = (N + 15u) / 16u;
        mtl_.encoder_dispatch_threadgroups(enc, std::min<uint32_t>(n_wg, 32768u), (n_wg + 32767u) / 32768u, batch, 128u, 1u, 1u);
        return true;
    }

    const MetalComputePipeline* pipe = nullptr;
    bool has_xds = false;
    bool use_4row = false;
    bool use_2d   = false;
    switch (w.type) {
        case GgmlType::F32:  pipe = &mp_.gemv_f32;  break;
        case GgmlType::F16:  pipe = &mp_.gemv_f16;  use_4row = true; break;
        case GgmlType::BF16: pipe = &mp_.gemv_bf16; break;
        case GgmlType::Q8_0: pipe = &mp_.gemv_q8_0; has_xds = true; break;
        case GgmlType::Q4_K: pipe = &mp_.gemv_q4_k; has_xds = true; break;
        case GgmlType::Q5_K: pipe = &mp_.gemv_q5_k; has_xds = true; break;
        case GgmlType::Q6_K: pipe = &mp_.gemv_q6_k; has_xds = true; use_2d = true; break;
        default: return false;
    }

    uint32_t done = 0u;
    while (done < batch) {
        const uint32_t cur = std::min<uint32_t>(8u, batch - done);
        const size_t xo = x_off + static_cast<size_t>(done) * K * sizeof(float);
        const size_t yo = y_off + static_cast<size_t>(done) * N * sizeof(float);
        MtlGemvPc pc{K, N, cur, 0u};
        mtl_.encoder_set_pipeline(enc, *pipe);
        mtl_.encoder_set_bytes(enc, &pc, sizeof(pc), 0, cb);
        mtl_.encoder_set_buffer(enc, &w.buf, 0, 1);
        mtl_.encoder_set_buffer(enc, &x_buf, xo, 2);
        if (has_xds) {
            mtl_.encoder_set_buffer(enc, nullptr, 0, 3);
            mtl_.encoder_set_buffer(enc, &y_buf, yo, 4);
        } else {
            mtl_.encoder_set_buffer(enc, &y_buf, yo, 3);
        }
        if (w.type == GgmlType::F32) {
            mtl_.encoder_dispatch_threadgroups(enc, (N + 1u) / 2u, 1u, 1u, 64u, 1u, 1u);
        } else if (use_4row) {
            const uint32_t n_wg = (N + 15u) / 16u;
            mtl_.encoder_dispatch_threadgroups(enc, std::min<uint32_t>(n_wg, 32768u), (n_wg + 32767u) / 32768u, 1u, 128u, 1u, 1u);
        } else if (use_2d) {
            const uint32_t n_wg = (N + 3u) / 4u;
            mtl_.encoder_dispatch_threadgroups(enc, std::min<uint32_t>(n_wg, 32768u), (n_wg + 32767u) / 32768u, 1u, 128u, 1u, 1u);
        } else {
            mtl_.encoder_dispatch_threadgroups(enc, (N + 3u) / 4u, 1u, 1u, 128u, 1u, 1u);
        }
        done += cur;
    }
    return true;
#endif
}

void NemotronHRunner::mtl_record_layer(void* enc, void* cb, const MtlLayerWeights& lw,
                                       uint32_t start_pos, uint32_t batch, bool verify_mode) {
#if !defined(__APPLE__)
    (void)enc; (void)cb; (void)lw; (void)start_pos; (void)batch; (void)verify_mode;
#else
    struct MtlOpsPc { uint32_t p0, p1, p2, p3, flags; float f0; };
    struct MtlM2Pc  { uint32_t batch, p0, p1, p2, p3, p4; float eps; uint32_t _pad; };
    struct MtlMoePc { uint32_t K, N, batch, n_experts, top_k, exp_stride_elems, max_per_exp, flags; float w_scale; uint32_t _pad; };

    const uint32_t D = static_cast<uint32_t>(cfg_.d_model);

    // 1. Pre-norm: x_res -> norm_out
    {
        MtlOpsPc pc{D, batch, 0u, 0u, 0u, cfg_.rms_eps};
        mtl_.encoder_set_pipeline(enc, mp_.op_rmsnorm);
        mtl_.encoder_set_bytes(enc, &pc, sizeof(pc), 0, cb);
        mtl_.encoder_set_buffer(enc, &msc_.x_res, 0, 1);
        mtl_.encoder_set_buffer(enc, &lw.attn_norm.buf, 0, 2);
        mtl_.encoder_set_buffer(enc, &msc_.norm_out, 0, 3);
        mtl_.encoder_dispatch_threadgroups(enc, batch, 1u, 1u, 128u, 1u, 1u);
        mtl_.encoder_memory_barrier(enc);
    }

    if (lw.kind == NemotronHLayerKind::Mamba2) {
        const uint32_t d_inner     = static_cast<uint32_t>(cfg_.ssm_d_inner);
        const uint32_t n_head      = static_cast<uint32_t>(cfg_.ssm_n_head);
        const uint32_t d_state     = static_cast<uint32_t>(cfg_.ssm_d_state);
        const uint32_t n_group     = static_cast<uint32_t>(cfg_.ssm_n_group);
        const uint32_t conv_dim    = static_cast<uint32_t>(cfg_.ssm_conv_dim());
        const uint32_t in_proj_dim = static_cast<uint32_t>(cfg_.ssm_in_proj_dim());
        const int32_t  slot        = lw.mamba_slot;

        mtl_dispatch_linear(enc, cb, lw.ssm_in, msc_.norm_out, 0, msc_.zx_bc_dt, 0, batch);
        mtl_.encoder_memory_barrier(enc);

        {
            MtlM2Pc pc{batch, conv_dim, in_proj_dim, d_inner, 0u, 0u, cfg_.rms_eps, 0u};
            mtl_.encoder_set_pipeline(enc, verify_mode ? mp_.mamba_conv1d_verify : mp_.mamba_conv1d);
            mtl_.encoder_set_bytes(enc, &pc, sizeof(pc), 0, cb);
            mtl_.encoder_set_buffer(enc, &msc_.zx_bc_dt, 0, 1);
            mtl_.encoder_set_buffer(enc, &msc_.conv_state[slot], 0, 2);
            mtl_.encoder_set_buffer(enc, &lw.ssm_conv1d_w.buf, 0, 3);
            mtl_.encoder_set_buffer(enc, &lw.ssm_conv1d_b.buf, 0, 4);
            mtl_.encoder_set_buffer(enc, &msc_.conv_out, 0, 5);
            if (verify_mode) {
                mtl_.encoder_set_buffer(enc, &msc_.verify_conv_in[slot], 0, 6);
            }
            mtl_.encoder_dispatch_threadgroups(enc, (conv_dim + 127u) / 128u, 1u, 1u, 128u, 1u, 1u);
            mtl_.encoder_memory_barrier(enc);
        }

        {
            MtlM2Pc pc{batch, d_inner, n_head, d_state, n_group, in_proj_dim, cfg_.rms_eps, 0u};
            mtl_.encoder_set_pipeline(enc, verify_mode ? mp_.mamba_ssm_scan_verify : mp_.mamba_ssm_scan);
            mtl_.encoder_set_bytes(enc, &pc, sizeof(pc), 0, cb);
            mtl_.encoder_set_buffer(enc, &msc_.conv_out, 0, 1);
            mtl_.encoder_set_buffer(enc, &msc_.zx_bc_dt, 0, 2);
            mtl_.encoder_set_buffer(enc, &msc_.ssm_state[slot], 0, 3);
            mtl_.encoder_set_buffer(enc, &lw.ssm_a.buf, 0, 4);
            mtl_.encoder_set_buffer(enc, &lw.ssm_d.buf, 0, 5);
            mtl_.encoder_set_buffer(enc, &lw.ssm_dt_b.buf, 0, 6);
            mtl_.encoder_set_buffer(enc, &msc_.mamba_y, 0, 7);
            if (verify_mode) {
                mtl_.encoder_set_buffer(enc, &msc_.verify_dA[slot], 0, 8);
                mtl_.encoder_set_buffer(enc, &msc_.verify_x_dt[slot], 0, 9);
                mtl_.encoder_set_buffer(enc, &msc_.verify_B[slot], 0, 10);
            }
            mtl_.encoder_dispatch_threadgroups(enc, d_inner, 1u, 1u, 128u, 1u, 1u);
            mtl_.encoder_memory_barrier(enc);
        }

        {
            MtlM2Pc pc{batch, n_group, d_inner / n_group, 0u, 0u, 0u, cfg_.rms_eps, 0u};
            mtl_.encoder_set_pipeline(enc, mp_.mamba_group_norm);
            mtl_.encoder_set_bytes(enc, &pc, sizeof(pc), 0, cb);
            mtl_.encoder_set_buffer(enc, &msc_.mamba_y, 0, 1);
            mtl_.encoder_set_buffer(enc, &lw.ssm_norm.buf, 0, 2);
            mtl_.encoder_set_buffer(enc, &msc_.mamba_y, 0, 3);
            mtl_.encoder_dispatch_threadgroups(enc, batch * n_group, 1u, 1u, 128u, 1u, 1u);
            mtl_.encoder_memory_barrier(enc);
        }

        mtl_dispatch_linear(enc, cb, lw.ssm_out, msc_.mamba_y, 0, msc_.proj_out, 0, batch);
        mtl_.encoder_memory_barrier(enc);

        {
            MtlOpsPc pc{batch * D, 0u, 0u, 0u, 0u, 0.0f};
            mtl_.encoder_set_pipeline(enc, mp_.op_add);
            mtl_.encoder_set_bytes(enc, &pc, sizeof(pc), 0, cb);
            mtl_.encoder_set_buffer(enc, &msc_.x_res, 0, 1);
            mtl_.encoder_set_buffer(enc, &msc_.proj_out, 0, 2);
            mtl_.encoder_dispatch_threads(enc, batch * D, 1u, 1u, 128u, 1u, 1u);
            mtl_.encoder_memory_barrier(enc);
        }
        return;
    }

    if (lw.kind == NemotronHLayerKind::MoeFfn) {
        const uint32_t nexp = static_cast<uint32_t>(cfg_.n_experts);
        const uint32_t topk = static_cast<uint32_t>(cfg_.n_experts_used);
        const uint32_t F    = static_cast<uint32_t>(cfg_.moe_ffn);
        const bool has_sh   = lw.ffn_up_shexp.valid() && lw.ffn_down_shexp.valid();
        const uint32_t SF   = has_sh ? lw.ffn_up_shexp.out_dim() : 0u;

        // Router logits
        mtl_dispatch_linear(enc, cb, lw.ffn_gate_inp, msc_.norm_out, 0, msc_.router_logits, 0, batch);
        if (has_sh) {
            mtl_dispatch_linear(enc, cb, lw.ffn_up_shexp, msc_.norm_out, 0, msc_.sh_act, 0, batch);
        }
        mtl_.encoder_memory_barrier(enc);

        // Router Top-K
        {
            const uint32_t rfl = (cfg_.expert_weights_norm ? 1u : 0u) | (lw.exp_probs_b.valid() ? 2u : 0u);
            MtlMoePc pc{0u, 0u, batch, nexp, topk, 0u, 0u, rfl, cfg_.expert_weights_scale, 0u};
            mtl_.encoder_set_pipeline(enc, mp_.moe_router);
            mtl_.encoder_set_bytes(enc, &pc, sizeof(pc), 0, cb);
            mtl_.encoder_set_buffer(enc, &msc_.router_logits, 0, 1);
            mtl_.encoder_set_buffer(enc, lw.exp_probs_b.valid() ? &lw.exp_probs_b.buf : nullptr, 0, 2);
            mtl_.encoder_set_buffer(enc, &msc_.topk_ids, 0, 3);
            mtl_.encoder_set_buffer(enc, &msc_.topk_weights, 0, 4);
            mtl_.encoder_dispatch_threadgroups(enc, batch, 1u, 1u, 128u, 1u, 1u);
        }
        if (has_sh) {
            MtlOpsPc pc{batch * SF, 0u, 0u, 0u, 0u, 0.0f};
            mtl_.encoder_set_pipeline(enc, mp_.op_relu2);
            mtl_.encoder_set_bytes(enc, &pc, sizeof(pc), 0, cb);
            mtl_.encoder_set_buffer(enc, &msc_.sh_act, 0, 1);
            mtl_.encoder_dispatch_threads(enc, batch * SF, 1u, 1u, 128u, 1u, 1u);
        }
        mtl_.encoder_memory_barrier(enc);

        const bool use_grouped = (batch >= 2u) && (lw.ffn_up_exps.type == GgmlType::Q5_0) &&
                                 (lw.ffn_down_exps.type == GgmlType::Q5_0 || lw.ffn_down_exps.type == GgmlType::Q8_0);
        if (use_grouped) {
            MtlMoePc gpc{0u, 0u, batch, nexp, topk, 0u, static_cast<uint32_t>(cfg_.max_batch), 0u, 0.0f, 0u};
            mtl_.encoder_set_pipeline(enc, mp_.moe_group_experts);
            mtl_.encoder_set_bytes(enc, &gpc, sizeof(gpc), 0, cb);
            mtl_.encoder_set_buffer(enc, &msc_.topk_ids, 0, 1);
            mtl_.encoder_set_buffer(enc, &msc_.moe_exp_counts, 0, 2);
            mtl_.encoder_set_buffer(enc, &msc_.moe_exp_slots, 0, 3);
            mtl_.encoder_dispatch_threadgroups(enc, nexp, 1u, 1u, 1u, 1u, 1u);
            mtl_.encoder_memory_barrier(enc);

            MtlMoePc upc{D, F, batch, nexp, topk, static_cast<uint32_t>(lw.up_exp_stride / 2u),
                         static_cast<uint32_t>(cfg_.max_batch), 0u, 0.0f, 0u};
            mtl_.encoder_set_pipeline(enc, mp_.moe_up_q5_0_grp);
            mtl_.encoder_set_bytes(enc, &upc, sizeof(upc), 0, cb);
            mtl_.encoder_set_buffer(enc, &lw.ffn_up_exps.buf, 0, 1);
            mtl_.encoder_set_buffer(enc, &msc_.norm_out, 0, 2);
            mtl_.encoder_set_buffer(enc, &msc_.moe_exp_counts, 0, 3);
            mtl_.encoder_set_buffer(enc, &msc_.moe_exp_slots, 0, 4);
            mtl_.encoder_set_buffer(enc, &msc_.moe_act, 0, 5);
            mtl_.encoder_dispatch_threadgroups(enc, (F + 3u) / 4u, nexp, 1u, 128u, 1u, 1u);
            mtl_.encoder_memory_barrier(enc);

            MtlMoePc dpc{F, D, batch, nexp, topk, static_cast<uint32_t>(lw.down_exp_stride / 2u),
                         static_cast<uint32_t>(cfg_.max_batch), 0u, 0.0f, 0u};
            const auto& dpipe = (lw.ffn_down_exps.type == GgmlType::Q5_0) ? mp_.moe_down_q5_0_grp : mp_.moe_down_q8_0_grp;
            mtl_.encoder_set_pipeline(enc, dpipe);
            mtl_.encoder_set_bytes(enc, &dpc, sizeof(dpc), 0, cb);
            mtl_.encoder_set_buffer(enc, &lw.ffn_down_exps.buf, 0, 1);
            mtl_.encoder_set_buffer(enc, &msc_.moe_act, 0, 2);
            mtl_.encoder_set_buffer(enc, &msc_.moe_exp_counts, 0, 3);
            mtl_.encoder_set_buffer(enc, &msc_.moe_exp_slots, 0, 4);
            mtl_.encoder_set_buffer(enc, &msc_.moe_down_buf, 0, 5);
            mtl_.encoder_dispatch_threadgroups(enc, (D + 3u) / 4u, nexp, 1u, 128u, 1u, 1u);
            if (has_sh) {
                mtl_dispatch_linear(enc, cb, lw.ffn_down_shexp, msc_.sh_act, 0, msc_.sh_out, 0, batch);
            }
            mtl_.encoder_memory_barrier(enc);

            MtlMoePc cpc{D, D, batch, nexp, topk, 0u, 0u, 0u, 0.0f, 0u};
            mtl_.encoder_set_pipeline(enc, mp_.moe_combine);
            mtl_.encoder_set_bytes(enc, &cpc, sizeof(cpc), 0, cb);
            mtl_.encoder_set_buffer(enc, &msc_.moe_down_buf, 0, 1);
            mtl_.encoder_set_buffer(enc, &msc_.topk_weights, 0, 2);
            mtl_.encoder_set_buffer(enc, &msc_.moe_out, 0, 3);
            mtl_.encoder_dispatch_threads(enc, batch * D, 1u, 1u, 128u, 1u, 1u);
            mtl_.encoder_memory_barrier(enc);
        } else {
            const uint32_t up_elem = (lw.ffn_up_exps.type == GgmlType::F32) ? 4u : 2u;
            MtlMoePc upc{D, F, batch, nexp, topk, static_cast<uint32_t>(lw.up_exp_stride / up_elem), 0u, 0u, 0.0f, 0u};
            const auto& upipe = (lw.ffn_up_exps.type == GgmlType::F32) ? mp_.moe_up_f32 : mp_.moe_up_q5_0;
            mtl_.encoder_set_pipeline(enc, upipe);
            mtl_.encoder_set_bytes(enc, &upc, sizeof(upc), 0, cb);
            mtl_.encoder_set_buffer(enc, &lw.ffn_up_exps.buf, 0, 1);
            mtl_.encoder_set_buffer(enc, &msc_.norm_out, 0, 2);
            mtl_.encoder_set_buffer(enc, &msc_.topk_ids, 0, 3);
            mtl_.encoder_set_buffer(enc, &msc_.moe_act, 0, 4);
            mtl_.encoder_dispatch_threadgroups(enc, (F + 3u) / 4u, topk, batch, 128u, 1u, 1u);
            mtl_.encoder_memory_barrier(enc);

            const uint32_t dn_elem = (lw.ffn_down_exps.type == GgmlType::F32) ? 4u : 2u;
            MtlMoePc dpc{F, D, batch, nexp, topk, static_cast<uint32_t>(lw.down_exp_stride / dn_elem), 0u, 0u, 0.0f, 0u};
            const auto& dpipe = (lw.ffn_down_exps.type == GgmlType::F32) ? mp_.moe_down_f32
                              : ((lw.ffn_down_exps.type == GgmlType::Q5_0) ? mp_.moe_down_q5_0 : mp_.moe_down_q8_0);
            mtl_.encoder_set_pipeline(enc, dpipe);
            mtl_.encoder_set_bytes(enc, &dpc, sizeof(dpc), 0, cb);
            mtl_.encoder_set_buffer(enc, &lw.ffn_down_exps.buf, 0, 1);
            mtl_.encoder_set_buffer(enc, &msc_.moe_act, 0, 2);
            mtl_.encoder_set_buffer(enc, &msc_.topk_ids, 0, 3);
            mtl_.encoder_set_buffer(enc, &msc_.topk_weights, 0, 4);
            mtl_.encoder_set_buffer(enc, &msc_.moe_out, 0, 5);
            mtl_.encoder_dispatch_threadgroups(enc, (D + 3u) / 4u, batch, 1u, 128u, 1u, 1u);
            if (has_sh) {
                mtl_dispatch_linear(enc, cb, lw.ffn_down_shexp, msc_.sh_act, 0, msc_.sh_out, 0, batch);
            }
            mtl_.encoder_memory_barrier(enc);
        }

        {
            MtlOpsPc pc{batch * D, 0u, 0u, 0u, 0u, 0.0f};
            mtl_.encoder_set_pipeline(enc, has_sh ? mp_.op_add2 : mp_.op_add);
            mtl_.encoder_set_bytes(enc, &pc, sizeof(pc), 0, cb);
            mtl_.encoder_set_buffer(enc, &msc_.x_res, 0, 1);
            mtl_.encoder_set_buffer(enc, &msc_.moe_out, 0, 2);
            if (has_sh) mtl_.encoder_set_buffer(enc, &msc_.sh_out, 0, 3);
            mtl_.encoder_dispatch_threads(enc, batch * D, 1u, 1u, 128u, 1u, 1u);
            mtl_.encoder_memory_barrier(enc);
        }
        return;
    }

    if (lw.kind == NemotronHLayerKind::DenseFfn) {
        const uint32_t F = lw.ffn_up_dense.out_dim();
        mtl_dispatch_linear(enc, cb, lw.ffn_up_dense, msc_.norm_out, 0, msc_.sh_act, 0, batch);
        mtl_.encoder_memory_barrier(enc);
        {
            MtlOpsPc pc{batch * F, 0u, 0u, 0u, 0u, 0.0f};
            mtl_.encoder_set_pipeline(enc, mp_.op_relu2);
            mtl_.encoder_set_bytes(enc, &pc, sizeof(pc), 0, cb);
            mtl_.encoder_set_buffer(enc, &msc_.sh_act, 0, 1);
            mtl_.encoder_dispatch_threads(enc, batch * F, 1u, 1u, 128u, 1u, 1u);
            mtl_.encoder_memory_barrier(enc);
        }
        mtl_dispatch_linear(enc, cb, lw.ffn_down_dense, msc_.sh_act, 0, msc_.proj_out, 0, batch);
        mtl_.encoder_memory_barrier(enc);
        {
            MtlOpsPc pc{batch * D, 0u, 0u, 0u, 0u, 0.0f};
            mtl_.encoder_set_pipeline(enc, mp_.op_add);
            mtl_.encoder_set_bytes(enc, &pc, sizeof(pc), 0, cb);
            mtl_.encoder_set_buffer(enc, &msc_.x_res, 0, 1);
            mtl_.encoder_set_buffer(enc, &msc_.proj_out, 0, 2);
            mtl_.encoder_dispatch_threads(enc, batch * D, 1u, 1u, 128u, 1u, 1u);
            mtl_.encoder_memory_barrier(enc);
        }
        return;
    }

    if (lw.kind == NemotronHLayerKind::Attention) {
        const uint32_t n_heads    = static_cast<uint32_t>(cfg_.n_heads);
        const uint32_t n_kv_heads = static_cast<uint32_t>(cfg_.n_kv_heads_per_layer[lw.layer_idx]);
        const uint32_t head_dim   = static_cast<uint32_t>(cfg_.head_dim);
        const int32_t  slot       = lw.attn_slot;
        const uint32_t kv_fl      = cfg_.kv_int8 ? 1u : 0u;

        mtl_dispatch_linear(enc, cb, lw.attn_q, msc_.norm_out, 0, msc_.attn_q, 0, batch);
        mtl_dispatch_linear(enc, cb, lw.attn_k, msc_.norm_out, 0, msc_.attn_k, 0, batch);
        mtl_dispatch_linear(enc, cb, lw.attn_v, msc_.norm_out, 0, msc_.attn_v, 0, batch);
        mtl_.encoder_memory_barrier(enc);

        {
            MtlOpsPc pc{n_kv_heads, batch, head_dim, start_pos, kv_fl, 0.0f};
            mtl_.encoder_set_pipeline(enc, mp_.op_kv_write);
            mtl_.encoder_set_bytes(enc, &pc, sizeof(pc), 0, cb);
            mtl_.encoder_set_buffer(enc, &msc_.attn_k, 0, 1);
            mtl_.encoder_set_buffer(enc, &msc_.attn_v, 0, 2);
            mtl_.encoder_set_buffer(enc, &msc_.k_cache[slot], 0, 3);
            mtl_.encoder_set_buffer(enc, &msc_.v_cache[slot], 0, 4);
            mtl_.encoder_set_buffer(enc, cfg_.kv_int8 ? &msc_.k_scale[slot] : nullptr, 0, 5);
            mtl_.encoder_set_buffer(enc, cfg_.kv_int8 ? &msc_.v_scale[slot] : nullptr, 0, 6);
            mtl_.encoder_dispatch_threadgroups(enc, batch * n_kv_heads, 1u, 1u, 128u, 1u, 1u);
            mtl_.encoder_memory_barrier(enc);
        }

        {
            MtlOpsPc pc{n_kv_heads, n_heads, head_dim, start_pos, kv_fl, 1.0f / std::sqrt(static_cast<float>(head_dim))};
            mtl_.encoder_set_pipeline(enc, mp_.op_nope_attn);
            mtl_.encoder_set_bytes(enc, &pc, sizeof(pc), 0, cb);
            mtl_.encoder_set_buffer(enc, &msc_.attn_q, 0, 1);
            mtl_.encoder_set_buffer(enc, &msc_.k_cache[slot], 0, 2);
            mtl_.encoder_set_buffer(enc, &msc_.v_cache[slot], 0, 3);
            mtl_.encoder_set_buffer(enc, cfg_.kv_int8 ? &msc_.k_scale[slot] : nullptr, 0, 4);
            mtl_.encoder_set_buffer(enc, cfg_.kv_int8 ? &msc_.v_scale[slot] : nullptr, 0, 5);
            mtl_.encoder_set_buffer(enc, &msc_.attn_out, 0, 6);
            mtl_.encoder_dispatch_threadgroups(enc, n_heads, batch, 1u, 128u, 1u, 1u);
            mtl_.encoder_memory_barrier(enc);
        }

        mtl_dispatch_linear(enc, cb, lw.attn_output, msc_.attn_out, 0, msc_.proj_out, 0, batch);
        mtl_.encoder_memory_barrier(enc);

        {
            MtlOpsPc pc{batch * D, 0u, 0u, 0u, 0u, 0.0f};
            mtl_.encoder_set_pipeline(enc, mp_.op_add);
            mtl_.encoder_set_bytes(enc, &pc, sizeof(pc), 0, cb);
            mtl_.encoder_set_buffer(enc, &msc_.x_res, 0, 1);
            mtl_.encoder_set_buffer(enc, &msc_.proj_out, 0, 2);
            mtl_.encoder_dispatch_threads(enc, batch * D, 1u, 1u, 128u, 1u, 1u);
            mtl_.encoder_memory_barrier(enc);
        }
    }
#endif
}

bool NemotronHRunner::prefill_metal(const int32_t* tokens, int32_t n_tokens, int32_t start_pos,
                                    float* out_logits, bool compute_logits) {
#if !defined(__APPLE__)
    (void)tokens; (void)n_tokens; (void)start_pos; (void)out_logits; (void)compute_logits;
    return false;
#else
    if (!mtl_active_ || start_pos + n_tokens > cfg_.max_seq_len) return false;
    struct MtlOpsPc { uint32_t p0, p1, p2, p3, flags; float f0; };
    const uint32_t D = static_cast<uint32_t>(cfg_.d_model);
    int32_t offset = 0;

    while (offset < n_tokens) {
        const int32_t chunk = std::min<int32_t>(cfg_.max_batch, n_tokens - offset);
        const uint32_t chunk_pos = static_cast<uint32_t>(start_pos + offset);
        const bool is_last = (offset + chunk == n_tokens);

        float* emb_dst = static_cast<float*>(msc_.x_res.host_ptr);
        for (int32_t i = 0; i < chunk; ++i) {
            extract_embd_row_generic(tok_embd_type_, tok_embd_host_ptr_, tokens[offset + i],
                                     cfg_.d_model, emb_dst + static_cast<size_t>(i) * D);
        }

        void* cb  = mtl_.begin_step_command_buffer();
        void* enc = mtl_.begin_compute_encoder(cb);

        for (int32_t il = 0; il < cfg_.n_layers; ++il) {
            mtl_record_layer(enc, cb, mtl_layers_[il], chunk_pos, static_cast<uint32_t>(chunk));
        }

        if (is_last && compute_logits) {
            const size_t last_x_off = static_cast<size_t>(chunk - 1) * D * sizeof(float);
            {
                MtlOpsPc pc{D, 1u, 0u, 0u, 0u, cfg_.rms_eps};
                mtl_.encoder_set_pipeline(enc, mp_.op_rmsnorm);
                mtl_.encoder_set_bytes(enc, &pc, sizeof(pc), 0, cb);
                mtl_.encoder_set_buffer(enc, &msc_.x_res, last_x_off, 1);
                mtl_.encoder_set_buffer(enc, &mtl_output_norm_.buf, 0, 2);
                mtl_.encoder_set_buffer(enc, &msc_.norm_out, 0, 3);
                mtl_.encoder_dispatch_threadgroups(enc, 1u, 1u, 1u, 128u, 1u, 1u);
                mtl_.encoder_memory_barrier(enc);
            }
            mtl_dispatch_linear(enc, cb, mtl_output_, msc_.norm_out, 0, msc_.logits, 0, 1u);
            mtl_.encoder_memory_barrier(enc);
            {
                MtlOpsPc pc{static_cast<uint32_t>(cfg_.vocab_size), 1u, 0u, 0u, 0u, 0.0f};
                mtl_.encoder_set_pipeline(enc, mp_.op_argmax);
                mtl_.encoder_set_bytes(enc, &pc, sizeof(pc), 0, cb);
                mtl_.encoder_set_buffer(enc, &msc_.logits, 0, 1);
                mtl_.encoder_set_buffer(enc, &msc_.argmax_out, 0, 2);
                mtl_.encoder_set_buffer(enc, &msc_.argmax_val, 0, 3);
                mtl_.encoder_dispatch_threadgroups(enc, 1u, 1u, 1u, 128u, 1u, 1u);
            }
        }

        mtl_.end_encoder(enc);
        mtl_.commit_and_wait(cb);

        offset += chunk;
        cur_pos_ = start_pos + offset;
    }

    if (out_logits && compute_logits) {
        std::memcpy(out_logits, msc_.logits.host_ptr, static_cast<size_t>(cfg_.vocab_size) * sizeof(float));
    }
    return true;
#endif
}

int32_t NemotronHRunner::forward_single_metal(int32_t token_id, int32_t pos, float* out_logits) {
#if !defined(__APPLE__)
    (void)token_id; (void)pos; (void)out_logits;
    return -1;
#else
    if (!prefill_metal(&token_id, 1, pos, out_logits, /*compute_logits=*/true)) return -1;
    return static_cast<int32_t>(*static_cast<const uint32_t*>(msc_.argmax_out.host_ptr));
#endif
}

bool NemotronHRunner::forward_verify_chain_metal(const int32_t* draft_tokens,
                                                 int32_t n_draft,
                                                 int32_t start_pos,
                                                 int32_t* out_argmax,
                                                 float* out_logits_all) {
#if !defined(__APPLE__)
    (void)draft_tokens; (void)n_draft; (void)start_pos; (void)out_argmax; (void)out_logits_all;
    return false;
#else
    if (!supports_mamba_rollback() || !draft_tokens || !out_argmax ||
        n_draft <= 0 || n_draft > verify_max_batch_ ||
        start_pos < 0 || start_pos + n_draft > cfg_.max_seq_len) {
        return false;
    }

    struct MtlOpsPc { uint32_t p0, p1, p2, p3, flags; float f0; };
    const uint32_t D = static_cast<uint32_t>(cfg_.d_model);
    const uint32_t K = static_cast<uint32_t>(n_draft);

    float* emb_dst = static_cast<float*>(msc_.x_res.host_ptr);
    for (int32_t i = 0; i < n_draft; ++i) {
        extract_embd_row_generic(tok_embd_type_, tok_embd_host_ptr_, draft_tokens[i],
                                 cfg_.d_model, emb_dst + static_cast<size_t>(i) * D);
    }

    void* cb  = mtl_.begin_step_command_buffer();
    void* enc = mtl_.begin_compute_encoder(cb);

    for (int32_t il = 0; il < cfg_.n_layers; ++il) {
        mtl_record_layer(enc, cb, mtl_layers_[il], static_cast<uint32_t>(start_pos), K, /*verify_mode=*/true);
    }

    // Final output_norm across all K verify tokens: x_res[0..K-1] -> norm_out[0..K-1]
    {
        MtlOpsPc pc{D, K, 0u, 0u, 0u, cfg_.rms_eps};
        mtl_.encoder_set_pipeline(enc, mp_.op_rmsnorm);
        mtl_.encoder_set_bytes(enc, &pc, sizeof(pc), 0, cb);
        mtl_.encoder_set_buffer(enc, &msc_.x_res, 0, 1);
        mtl_.encoder_set_buffer(enc, &mtl_output_norm_.buf, 0, 2);
        mtl_.encoder_set_buffer(enc, &msc_.norm_out, 0, 3);
        mtl_.encoder_dispatch_threadgroups(enc, K, 1u, 1u, 128u, 1u, 1u);
        mtl_.encoder_memory_barrier(enc);
    }

    // Batched LM head across all K tokens -> verify_logits[0..K-1, vocab_size]
    mtl_dispatch_linear(enc, cb, mtl_output_, msc_.norm_out, 0, msc_.verify_logits, 0, K);
    mtl_.encoder_memory_barrier(enc);

    // Batched device argmax across all K tokens -> argmax_out[0..K-1]
    {
        MtlOpsPc pc{static_cast<uint32_t>(cfg_.vocab_size), K, 0u, 0u, 0u, 0.0f};
        mtl_.encoder_set_pipeline(enc, mp_.op_argmax);
        mtl_.encoder_set_bytes(enc, &pc, sizeof(pc), 0, cb);
        mtl_.encoder_set_buffer(enc, &msc_.verify_logits, 0, 1);
        mtl_.encoder_set_buffer(enc, &msc_.argmax_out, 0, 2);
        mtl_.encoder_set_buffer(enc, &msc_.argmax_val, 0, 3);
        mtl_.encoder_dispatch_threadgroups(enc, K, 1u, 1u, 128u, 1u, 1u);
    }

    mtl_.end_encoder(enc);
    mtl_.commit_and_wait(cb);

    const auto* ids = static_cast<const uint32_t*>(msc_.argmax_out.host_ptr);
    for (int32_t i = 0; i < n_draft; ++i) {
        out_argmax[i] = static_cast<int32_t>(ids[i]);
    }
    if (out_logits_all) {
        std::memcpy(out_logits_all, msc_.verify_logits.host_ptr,
                    static_cast<size_t>(n_draft) * static_cast<size_t>(cfg_.vocab_size) * sizeof(float));
    }

    verify_pending_   = true;
    verify_start_pos_ = start_pos;
    verify_count_     = n_draft;
    return true;
#endif
}

bool NemotronHRunner::commit_verify_prefix_metal(int32_t n_accept) {
#if !defined(__APPLE__)
    (void)n_accept;
    return false;
#else
    if (!verify_pending_ || n_accept < 0 || n_accept > verify_count_) {
        return false;
    }
    if (n_accept == 0) {
        rollback_verify();
        return true;
    }

    struct MtlCommitPc {
        uint32_t n_accept;
        uint32_t p0;
        uint32_t p1;
        uint32_t p2;
        uint32_t p3;
        uint32_t _pad0;
        uint32_t _pad1;
        uint32_t _pad2;
        uint32_t path_idx[16];
    };

    const uint32_t conv_dim = static_cast<uint32_t>(cfg_.ssm_conv_dim());
    const uint32_t d_inner  = static_cast<uint32_t>(cfg_.ssm_d_inner);
    const uint32_t n_head   = static_cast<uint32_t>(cfg_.ssm_n_head);
    const uint32_t d_state  = static_cast<uint32_t>(cfg_.ssm_d_state);
    const uint32_t n_group  = static_cast<uint32_t>(cfg_.ssm_n_group);

    MtlCommitPc cpc{};
    cpc.n_accept = static_cast<uint32_t>(n_accept);
    for (int32_t i = 0; i < n_accept; ++i) {
        cpc.path_idx[i] = static_cast<uint32_t>(i);
    }

    if (cfg_.n_mamba_layers > 0) {
        void* cb  = mtl_.begin_step_command_buffer();
        void* enc = mtl_.begin_compute_encoder(cb);

        for (int32_t slot = 0; slot < cfg_.n_mamba_layers; ++slot) {
            // 1. O(1) conv_state commit for accepted prefix
            {
                MtlCommitPc pc = cpc;
                pc.p0 = conv_dim;
                mtl_.encoder_set_pipeline(enc, mp_.mamba_commit_conv);
                mtl_.encoder_set_bytes(enc, &pc, sizeof(pc), 0, cb);
                mtl_.encoder_set_buffer(enc, &msc_.conv_state[slot], 0, 1);
                mtl_.encoder_set_buffer(enc, &msc_.verify_conv_in[slot], 0, 2);
                mtl_.encoder_dispatch_threadgroups(enc, (conv_dim + 127u) / 128u, 1u, 1u, 128u, 1u, 1u);
            }
            // 2. Single-pass chunk-parallel ssm_state commit for accepted prefix
            {
                MtlCommitPc pc = cpc;
                pc.p0 = d_inner;
                pc.p1 = n_head;
                pc.p2 = d_state;
                pc.p3 = n_group;
                mtl_.encoder_set_pipeline(enc, mp_.mamba_commit_ssm);
                mtl_.encoder_set_bytes(enc, &pc, sizeof(pc), 0, cb);
                mtl_.encoder_set_buffer(enc, &msc_.ssm_state[slot], 0, 1);
                mtl_.encoder_set_buffer(enc, &msc_.verify_dA[slot], 0, 2);
                mtl_.encoder_set_buffer(enc, &msc_.verify_x_dt[slot], 0, 3);
                mtl_.encoder_set_buffer(enc, &msc_.verify_B[slot], 0, 4);
                mtl_.encoder_dispatch_threadgroups(enc, d_inner, 1u, 1u, 128u, 1u, 1u);
            }
        }

        mtl_.end_encoder(enc);
        mtl_.commit_and_wait(cb);
    }

    cur_pos_        = verify_start_pos_ + n_accept;
    verify_pending_ = false;
    verify_count_   = 0;
    return true;
#endif
}

#endif // STRIX_HAS_METAL

} // namespace strix
