#pragma once

#include "strix/gguf.h"
#include "strix/grammar.h"
#include "strix/logprobs.h"
#include "strix/qwen4_model.h"
#include "strix/speculative_drafter.h"
#include "strix/strix_api.h"
#include "strix/tokenizer.h"
#include "strix/vk_runtime.h"
#if STRIX_HAS_METAL
#include "metal_runtime.h"
#endif

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace strix {

// ============================================================================
// Unified Generic Dense GQA Transformer Architecture
// Supports:
//   - llama        : pre-norm RMSNorm, NORM RoPE, SwiGLU
//   - qwen2        : pre-norm RMSNorm, NEOX RoPE, Q/K/V biases, SwiGLU
//   - qwen3        : pre-norm RMSNorm, NEOX RoPE, per-head QK-norm, SwiGLU
//   - olmo2        : post-norm ONLY, full-dim QK-norm, NEOX RoPE, 3:1 SWA (plain)
//                    + Global (YaRN w/ legacy attn_factor), SwiGLU
//   - mistral3     : pre-norm RMSNorm, NORM RoPE + YaRN (yarn_log_mul),
//                    per-position Q attn temperature scaling, SwiGLU
//   - muse-glimmer : parameter-free embd RMSNorm, pre-norm (rms_eps) + post-norm (1e-8),
//                    per-head QK-norm, sigmoid attn_gate before o_proj, 3:1 SWA (NORM RoPE)
//                    + Global (NoPE), logit_scale + final tanh softcap, SwiGLU
// ============================================================================

enum class DenseGqaArch : uint8_t {
    Llama       = 0,
    Qwen2       = 1,
    Qwen3       = 2,
    Olmo2       = 3,
    Mistral3    = 4,
    MuseGlimmer = 5,
};

enum class DenseGqaRopeType : uint8_t {
    Norm = 0, // consecutive pairs (2i, 2i+1): llama, mistral3, muse-glimmer
    Neox = 1, // split-half (i, i + rope_dim/2): qwen2, qwen3, olmo2
};

enum class DenseGqaQkNormMode : uint8_t {
    None    = 0,
    PerHead = 1, // [head_dim] per head (qwen3, muse-glimmer)
    FullDim = 2, // [n_heads*head_dim] / [n_kv_heads*head_dim] across full Q / K (olmo2)
};

enum class DenseGqaNormPlacement : uint8_t {
    PreNorm        = 0, // x += sublayer(norm(x))
    PostNorm       = 1, // x += post_norm(sublayer(x))   (olmo2)
    PreAndPostNorm = 2, // x += post_norm(sublayer(pre_norm(x)), post_norm_eps) (muse-glimmer)
};

enum class DenseGqaRopeScaling : uint8_t {
    None   = 0,
    Linear = 1,
    Yarn   = 2,
};

inline const char* dense_gqa_arch_name(DenseGqaArch arch) noexcept {
    switch (arch) {
        case DenseGqaArch::Llama:       return "llama";
        case DenseGqaArch::Qwen2:       return "qwen2";
        case DenseGqaArch::Qwen3:       return "qwen3";
        case DenseGqaArch::Olmo2:       return "olmo2";
        case DenseGqaArch::Mistral3:    return "mistral3";
        case DenseGqaArch::MuseGlimmer: return "muse-glimmer";
    }
    return "llama";
}

inline bool is_dense_gqa_architecture(const std::string& arch) noexcept {
    return arch == "llama" ||
           arch == "qwen2" ||
           arch == "qwen3" ||
           arch == "olmo2" ||
           arch == "mistral3" ||
           arch == "muse-glimmer";
}

struct DenseGqaConfig {
    DenseGqaArch          arch              = DenseGqaArch::Llama;
    std::string           arch_name         = "llama";
    std::string           model_name;

    // Core model dimensions
    int32_t               n_layers          = 0;
    int32_t               d_model           = 0;
    int32_t               ffn_dim           = 0;
    int32_t               vocab_size        = 0;
    int32_t               context_length    = 32768;

    // Attention geometry
    int32_t               n_heads           = 0;
    int32_t               n_kv_heads        = 0;
    int32_t               head_dim          = 128;
    int32_t               value_dim         = 128; // equals head_dim for all 6 families
    float                 rms_eps           = 1e-5f;
    float                 post_norm_eps     = 1e-5f; // 1e-8f for muse-glimmer; equals rms_eps otherwise

    // Architecture behavior switches
    DenseGqaNormPlacement norm_placement    = DenseGqaNormPlacement::PreNorm;
    DenseGqaQkNormMode    qk_norm_mode      = DenseGqaQkNormMode::None;
    bool                  embd_rms_norm     = false; // true for muse-glimmer (parameter-free RMSNorm before L0)
    bool                  has_attn_gate     = false; // true for muse-glimmer (sigmoid(attn_gate @ attn_inp) * attn_out)

    // RoPE & YaRN parameters
    DenseGqaRopeType      rope_type         = DenseGqaRopeType::Norm;
    DenseGqaRopeScaling   rope_scaling      = DenseGqaRopeScaling::None;
    int32_t               rope_dim          = 128;
    float                 rope_freq_base    = 10000.0f;
    float                 rope_freq_base_swa = 10000.0f;
    float                 rope_freq_scale   = 1.0f;   // 1.0f / scaling.factor
    int32_t               rope_orig_ctx     = 0;      // rope.scaling.original_context_length
    float                 yarn_ext_factor   = 0.0f;   // 1.0f when YARN active, 0.0f otherwise
    float                 yarn_attn_factor  = 1.0f;   // rope.scaling.attn_factor
    float                 yarn_beta_fast    = 32.0f;
    float                 yarn_beta_slow    = 1.0f;
    float                 yarn_log_mul      = 0.0f;   // rope.scaling.yarn_log_multiplier (mistral3)
    bool                  yarn_truncate     = true;

    // Sliding Window Attention (SWA)
    int32_t               sliding_window    = 0;      // 0 = disabled; 2048 (muse-glimmer), 4096 (olmo2)
    std::vector<bool>     is_swa_layer;               // [n_layers]
    std::vector<bool>     has_rope_layer;             // [n_layers] (false for global layers of muse-glimmer = NoPE!)

    // Precomputed exact per-layer RoPE tables (shared identically by CPU, Vulkan, and Metal 4!):
    //   theta(pos, i) = float(pos) * layer_rope_inv_freq[il][i]
    //   cos_t = cos(theta) * layer_rope_mscale[il], sin_t = sin(theta) * layer_rope_mscale[il]
    std::vector<float>              layer_rope_mscale;   // [n_layers]
    std::vector<std::vector<float>> layer_rope_inv_freq; // [n_layers][rope_dim / 2]

    // Mistral3 per-position attention temperature scaling on Q after RoPE:
    //   q_scale(pos) = log(floor(pos / attn_temp_floor_scale) + 1.0) * attn_temp_scale + 1.0
    float                 attn_temp_scale       = 0.0f; // 0.0f = disabled; 0.1f for Devstral Small 2
    int32_t               attn_temp_floor_scale = 0;    // orig_ctx (e.g. 8192)

    // Output logit scaling & tanh softcapping (muse-glimmer: scale=0.1961161345, softcap=20.0)
    float                 logit_scale           = 1.0f;
    float                 final_logit_softcap   = 0.0f;

    // Runtime sizing & KV format
    int32_t               max_seq_len           = 8192;
    int32_t               max_batch             = 512;
    int32_t               max_verify_k          = DraftTree::kMaxNodes;
    bool                  kv_fp16               = true;
    bool                  kv_int8               = false;
    bool                  kv_k8v3               = false; // Metal 4 asymmetric K8V3 option

    int32_t q_dim() const noexcept { return n_heads * head_dim; }
    int32_t kv_dim() const noexcept { return n_kv_heads * head_dim; }
    int32_t kv_capacity(int32_t layer_idx) const noexcept {
        if (layer_idx >= 0 && layer_idx < static_cast<int32_t>(is_swa_layer.size()) &&
            is_swa_layer[static_cast<size_t>(layer_idx)] && sliding_window > 0) {
            return std::min<int32_t>(sliding_window, max_seq_len);
        }
        return max_seq_len;
    }

    // Recompute layer_rope_inv_freq & layer_rope_mscale for all layers (exact llama.cpp YaRN/RoPE parity).
    // Optional per-layer rope_freqs factor pointers may be provided (length >= rope_dim / 2).
    void rebuild_rope_tables(const std::vector<const float*>* layer_freq_factors = nullptr);

    static bool from_archive(const GgufArchive& archive,
                             int32_t max_seq_len,
                             int32_t max_batch,
                             DenseGqaConfig& out_cfg,
                             std::string* err = nullptr);
};

// Host/GPU tensor descriptor for DenseGqa weights (matches Gemma4TensorView contract)
struct DenseGqaTensorView {
    const uint8_t* host_ptr    = nullptr;
    GgmlType       type        = GgmlType::F32;
    uint64_t       ne[4]       = {1, 1, 1, 1};
    size_t         byte_size   = 0;
    uint64_t       bda         = 0; // Vulkan device address when resident
    GgmlType       vk_type     = GgmlType::F32;
    bool           has_vk_type = false;

    bool valid() const noexcept { return host_ptr != nullptr && byte_size > 0; }
    uint32_t in_dim() const noexcept { return static_cast<uint32_t>(ne[0]); }
    uint32_t out_dim() const noexcept { return static_cast<uint32_t>(ne[1]); }
    GgmlType vk_dispatch_type() const noexcept { return has_vk_type ? vk_type : type; }

#if STRIX_HAS_METAL
    MetalBufferRef mtl_buf{};
    GgmlType       mtl_type     = GgmlType::F32;
    bool           has_mtl_type = false;
    GgmlType mtl_dispatch_type() const noexcept { return has_mtl_type ? mtl_type : type; }
#endif
};

struct DenseGqaLayerWeights {
    int32_t            layer_idx = 0;
    bool               is_swa    = false;
    bool               has_rope  = true;

    // Norms (decoded F32 on host + optional GPU residency)
    std::vector<float> attn_norm;        // [d_model] (empty on olmo2 post-norm)
    std::vector<float> attn_post_norm;   // [d_model] (olmo2, muse-glimmer)
    std::vector<float> attn_q_norm;      // [head_dim] (qwen3/muse-glimmer) or [q_dim] (olmo2)
    std::vector<float> attn_k_norm;      // [head_dim] (qwen3/muse-glimmer) or [kv_dim] (olmo2)
    std::vector<float> ffn_norm;         // [d_model] (empty on olmo2 post-norm)
    std::vector<float> ffn_post_norm;    // [d_model] (olmo2, muse-glimmer)

    // Optional biases (decoded F32 on host: qwen2 Q/K/V, mistral3 optional wo/ffn)
    std::vector<float> attn_q_bias;      // [q_dim]
    std::vector<float> attn_k_bias;      // [kv_dim]
    std::vector<float> attn_v_bias;      // [kv_dim]
    std::vector<float> attn_output_bias; // [d_model]
    std::vector<float> ffn_gate_bias;    // [ffn_dim]
    std::vector<float> ffn_up_bias;      // [ffn_dim]
    std::vector<float> ffn_down_bias;    // [d_model]

    // Optional per-layer RoPE freq factors (llama/mistral3 rope_freqs.weight)
    std::vector<float> rope_freqs;       // [rope_dim / 2]

    // Matrix weights (quantized or F16/BF16/F32 views into GGUF mmap + optional GPU BDA)
    DenseGqaTensorView attn_q;           // [d_model, q_dim]
    DenseGqaTensorView attn_k;           // [d_model, kv_dim]
    DenseGqaTensorView attn_v;           // [d_model, kv_dim]
    DenseGqaTensorView attn_output;      // [q_dim, d_model]
    DenseGqaTensorView attn_gate;        // [d_model, q_dim] (muse-glimmer only)
    DenseGqaTensorView ffn_gate;         // [d_model, ffn_dim]
    DenseGqaTensorView ffn_up;           // [d_model, ffn_dim]
    DenseGqaTensorView ffn_down;         // [ffn_dim, d_model]

    // Vulkan device addresses for F32 vectors (0 when absent)
    uint64_t vk_attn_norm_bda        = 0;
    uint64_t vk_attn_post_norm_bda   = 0;
    uint64_t vk_attn_q_norm_bda      = 0;
    uint64_t vk_attn_k_norm_bda      = 0;
    uint64_t vk_ffn_norm_bda         = 0;
    uint64_t vk_ffn_post_norm_bda    = 0;
    uint64_t vk_attn_q_bias_bda      = 0;
    uint64_t vk_attn_k_bias_bda      = 0;
    uint64_t vk_attn_v_bias_bda      = 0;
    uint64_t vk_attn_output_bias_bda = 0;
    uint64_t vk_ffn_gate_bias_bda    = 0;
    uint64_t vk_ffn_up_bias_bda      = 0;
    uint64_t vk_ffn_down_bias_bda    = 0;
    uint64_t vk_rope_inv_freq_bda    = 0;

#if STRIX_HAS_METAL
    MetalBufferRef mtl_attn_norm{};
    MetalBufferRef mtl_attn_post_norm{};
    MetalBufferRef mtl_attn_q_norm{};
    MetalBufferRef mtl_attn_k_norm{};
    MetalBufferRef mtl_ffn_norm{};
    MetalBufferRef mtl_ffn_post_norm{};
    MetalBufferRef mtl_attn_q_bias{};
    MetalBufferRef mtl_attn_k_bias{};
    MetalBufferRef mtl_attn_v_bias{};
    MetalBufferRef mtl_attn_output_bias{};
    MetalBufferRef mtl_ffn_gate_bias{};
    MetalBufferRef mtl_ffn_up_bias{};
    MetalBufferRef mtl_ffn_down_bias{};
    MetalBufferRef mtl_rope_inv_freq{};
#endif
};

struct DenseGqaWeights {
    DenseGqaConfig                    cfg;
    GgufArchive                       archive;
    DenseGqaTensorView                tok_embd;      // [d_model, vocab_size]
    std::vector<float>                output_norm;   // [d_model]
    DenseGqaTensorView                output;        // [d_model, vocab_size] (tied to tok_embd if absent)
    bool                              tied_output = false;
    std::vector<DenseGqaLayerWeights> layers;

    uint64_t                          vk_output_norm_bda = 0;
#if STRIX_HAS_METAL
    MetalBufferRef                    mtl_output_norm{};
#endif
};

struct DenseGqaLoadOptions {
    int32_t     device_ordinal     = -1;   // -1 = auto (Metal on Apple, Vulkan on Win/Linux, else CPU)
    int32_t     max_seq_len        = 8192;
    int32_t     max_batch          = 512;
    std::string shader_dir;
    bool        use_fp16_kv        = true;  // Default FP16 KV on GPU
    bool        use_int8_kv        = false; // Optional per-head symmetric INT8 KV on Vulkan/Metal
    bool        use_k8v3_kv        = false; // Optional K8V3 KV on Apple Metal 4
    bool        force_cpu          = false;
    int32_t     num_threads        = 0;     // <= 0 -> auto
    int32_t     prefix_cache_slots = 4;     // 0 disables KV prefix cache
};

struct DenseGqaKvMemoryStats {
    uint64_t actual_kv_bytes           = 0;
    uint64_t naive_full_ctx_fp32_bytes = 0;
    int32_t  swa_layers                = 0;
    int32_t  global_layers             = 0;
    int32_t  sliding_window            = 0;
    int32_t  max_seq_len               = 0;
    bool     kv_fp16                   = false;
    bool     kv_int8                   = false;
    bool     kv_k8v3                   = false;

    double savings_pct() const noexcept {
        return naive_full_ctx_fp32_bytes > 0
            ? (100.0 * (1.0 - static_cast<double>(actual_kv_bytes) / static_cast<double>(naive_full_ctx_fp32_bytes)))
            : 0.0;
    }
};

// ============================================================================
// Apple Metal 4 Backend Hook (implemented in backends/apple/metal_dense_gqa.mm)
// Clean separation keeps Track 1A (CPU + Vulkan) and Track 1B (Metal 4)
// completely conflict-free.
// ============================================================================
#if STRIX_HAS_METAL
class IDenseGqaMetalBackend {
public:
    virtual ~IDenseGqaMetalBackend() = default;

    virtual bool init(DenseGqaWeights& weights,
                      const DenseGqaLoadOptions& opts,
                      std::string* err = nullptr) = 0;
    virtual void destroy() = 0;
    virtual void reset_kv() = 0;

    virtual bool prefill(const int32_t* tokens,
                         int32_t n_tokens,
                         int32_t start_pos,
                         float* out_logits,
                         bool compute_logits) = 0;

    virtual int32_t forward_single(int32_t token_id,
                                   int32_t pos,
                                   float* out_logits,
                                   bool compute_logits) = 0;

    // Optional multimodal soft-token prefill (custom F32 embeddings [n_tokens, d_model]).
    virtual bool prefill_embeds(const float* embeds,
                                int32_t n_tokens,
                                int32_t start_pos,
                                float* out_logits,
                                bool compute_logits) {
        (void)embeds; (void)n_tokens; (void)start_pos; (void)out_logits; (void)compute_logits;
        return false;
    }

    // Optional speculative DraftTree verify/commit (return false to let DenseGqaRunner fall back cleanly).
    virtual bool forward_verify_tree(const DraftTree& tree,
                                     int32_t start_pos,
                                     bool compute_logits,
                                     std::vector<float>& out_verify_logits,
                                     int32_t* out_verify_argmax) {
        (void)tree; (void)start_pos; (void)compute_logits;
        (void)out_verify_logits; (void)out_verify_argmax;
        return false;
    }

    virtual bool commit_verify_path(const int32_t* accept_nodes,
                                    int32_t n_accept,
                                    int32_t start_pos) {
        (void)accept_nodes; (void)n_accept; (void)start_pos;
        return false;
    }

    // Optional prefix cache save/restore (KV cache snapshot for [0..seq_len-1]).
    virtual bool save_prefix_slot(int32_t slot_idx, int32_t seq_len) {
        (void)slot_idx; (void)seq_len;
        return false;
    }
    virtual bool restore_prefix_slot(int32_t slot_idx, int32_t seq_len) {
        (void)slot_idx; (void)seq_len;
        return false;
    }

    virtual DenseGqaKvMemoryStats kv_memory_stats() const noexcept = 0;
    virtual const char* backend_name() const noexcept { return "Metal"; }
};

std::unique_ptr<IDenseGqaMetalBackend> create_dense_gqa_metal_backend();
#endif

// ============================================================================
// Pure CPU Math Helpers (exposed for unit tests & CPU/GPU parity verification)
// ============================================================================
void dense_gqa_compute_yarn_inv_freq(int32_t rope_dim,
                                     float freq_base,
                                     float freq_scale,
                                     int32_t orig_ctx,
                                     float ext_factor,
                                     float beta_fast,
                                     float beta_slow,
                                     bool truncate,
                                     const float* freq_factors,
                                     float* out_inv_freq) noexcept;

float dense_gqa_compute_yarn_mscale(DenseGqaArch arch,
                                    DenseGqaRopeScaling scaling,
                                    float freq_scale,
                                    float ext_factor,
                                    float rope_attn_factor,
                                    float yarn_log_mul) noexcept;

float dense_gqa_attn_temp_scale(int32_t pos, float attn_temp_scale, int32_t floor_scale) noexcept;

// ============================================================================
// DenseGqaRunner: Unified CPU + Vulkan + Apple Metal 4 Inference Engine
// ============================================================================
class DenseGqaRunner {
public:
    DenseGqaRunner();
    ~DenseGqaRunner();

    DenseGqaRunner(const DenseGqaRunner&) = delete;
    DenseGqaRunner& operator=(const DenseGqaRunner&) = delete;

    bool init(const DenseGqaLoadOptions& opts, const std::string& gguf_path, std::string* err = nullptr);
    bool init_from_buffer(const DenseGqaLoadOptions& opts, const uint8_t* data, size_t size, std::string* err = nullptr);
    void destroy();
    void reset();

    bool is_initialized() const noexcept { return initialized_; }
    bool has_vulkan() const noexcept { return vk_active_; }
    bool has_metal() const noexcept { return mtl_active_; }
    const char* execution_backend() const noexcept;

    const DenseGqaConfig& config() const noexcept { return weights_.cfg; }
    const DenseGqaWeights& weights() const noexcept { return weights_; }
    const Qwen4Tokenizer& tokenizer() const noexcept { return tokenizer_; }
    DenseGqaKvMemoryStats kv_memory_stats() const noexcept;

    int32_t current_pos() const noexcept { return cur_pos_; }
    void    set_current_pos(int32_t pos) noexcept { cur_pos_ = pos; }
    void    rollback_to(int32_t new_pos);

    // Batched prompt prefill; writes final token logits if out_logits != nullptr (length >= vocab_size).
    bool prefill(const int32_t* tokens,
                 int32_t n_tokens,
                 int32_t start_pos,
                 float* out_logits = nullptr,
                 bool compute_logits = true);

    // Multimodal soft-token embedding prefill (e.g., Muse-Glimmer-1.5 vision tokens [n_tokens, d_model]).
    bool encode_image_tokens(const float* embeds,
                             int32_t n_tokens,
                             int32_t start_pos,
                             std::string* err = nullptr);

    // Generate text continuation after pre-encoded multimodal soft tokens starting at cur_pos_.
    int32_t generate_continuation(const int32_t* prompt_tokens,
                                  int32_t n_prompt,
                                  const strix_gen_params_t& gen_params,
                                  strix_token_cb_t callback,
                                  void* user_data,
                                  strix_metrics_t* out_metrics = nullptr,
                                  const LogprobConfig* lp_cfg = nullptr,
                                  TokenLogprobCallback lp_cb = nullptr,
                                  void* lp_ud = nullptr);

    // Single-token decode step at `pos`. Writes logits if out_logits != nullptr; returns greedy argmax token (or -1 on error).
    int32_t forward_single(int32_t token_id,
                           int32_t pos,
                           float* out_logits = nullptr,
                           bool compute_logits = true);

    // Speculative DraftTree verification (`DraftTree::kMaxNodes = 16`, SWA + Global).
    bool forward_verify_tree(const DraftTree& tree,
                             int32_t start_pos,
                             bool compute_logits = true);

    // Commit accepted nodes `accept_nodes[0..n_accept-1]` from the last forward_verify_tree() into KV cache.
    bool commit_verify_path(const int32_t* accept_nodes,
                            int32_t n_accept,
                            int32_t start_pos);

    // Speculative Drafter Integration (`PromptLookupDrafter` / `SuffixDecoderDrafter`)
    void set_drafter(ISpeculativeDrafter* drafter) noexcept {
        drafter_ = drafter;
        if (drafter_) drafter_->set_grammar(grammar_, grammar_state_);
    }
    ISpeculativeDrafter* drafter() const noexcept { return drafter_; }
    SpeculativeTargetView target_view() const noexcept;

    // Pillar 25: Optional speculative-safe CoW grammar constraint binding
    void set_grammar(GrammarConstraint* grammar) noexcept {
        grammar_       = grammar;
        grammar_state_ = grammar ? grammar->initial_state() : GrammarConstraint::kInvalidState;
        if (drafter_) drafter_->set_grammar(grammar_, grammar_state_);
    }
    GrammarConstraint* grammar() const noexcept { return grammar_; }
    uint64_t grammar_state() const noexcept { return grammar_state_; }

    // Prefix cache management
    void clear_prefix_cache();

    // Single step (uses attached ISpeculativeDrafter when max_out > 1, else single-token decode).
    int32_t step(int32_t token_id,
                 int32_t pos,
                 const strix_gen_params_t& gen_params,
                 int32_t* out_tokens,
                 int32_t max_out,
                 float* out_logits = nullptr);

    // Full prompt -> streamed generation loop (with prefix cache, lookup/suffix speculation, logprobs).
    int32_t generate(const int32_t* prompt_tokens,
                     int32_t n_prompt,
                     const strix_gen_params_t& gen_params,
                     strix_token_cb_t callback,
                     void* user_data,
                     strix_metrics_t* out_metrics = nullptr,
                     const LogprobConfig* lp_cfg = nullptr,
                     TokenLogprobCallback lp_cb = nullptr,
                     void* lp_ud = nullptr);

    // Expose last verify logits / argmax for tests & speculative verification
    const std::vector<float>& last_verify_logits() const noexcept { return verify_logits_; }
    const int32_t* last_verify_argmax() const noexcept { return verify_argmax_; }

    // Last speculative stats for server telemetry
    int32_t last_spec_rounds() const noexcept { return last_spec_rounds_; }
    int32_t last_spec_drafted() const noexcept { return last_spec_drafted_; }
    int32_t last_spec_accepted() const noexcept { return last_spec_accepted_; }
    int32_t last_prefix_cache_hits() const noexcept { return last_prefix_hits_; }

private:
    struct LayerKvCpu {
        int32_t            kv_capacity = 0; // sliding_window for SWA, max_seq_len for global
        int32_t            n_kv_heads  = 0;
        int32_t            head_dim    = 0;
        std::vector<float> k_cache;         // [kv_capacity, n_kv_heads, head_dim]
        std::vector<float> v_cache;         // [kv_capacity, n_kv_heads, head_dim]
        std::vector<float> k_verify;        // [DraftTree::kMaxNodes, n_kv_heads, head_dim]
        std::vector<float> v_verify;        // [DraftTree::kMaxNodes, n_kv_heads, head_dim]
    };

    struct PrefixSlotCpu {
        std::vector<int32_t>            tokens;
        std::vector<std::vector<float>> k_snap; // [n_layers]
        std::vector<std::vector<float>> v_snap; // [n_layers]
        uint64_t                        last_use = 0;
        bool                            valid    = false;
    };

    struct VkImpl;

    bool init_loaded_weights(const DenseGqaLoadOptions& opts, std::string* err);
    bool init_cpu_state(std::string* err);
    bool init_vulkan_backend(std::string* err);
    void destroy_vulkan_backend();

    bool forward_tokens_cpu(const int32_t* tokens,
                            int32_t n_tokens,
                            int32_t start_pos,
                            const DraftTree* tree,
                            float* out_logits,
                            bool compute_logits,
                            bool is_verify,
                            const float* custom_embeds = nullptr);

    bool forward_tokens_vulkan(const int32_t* tokens,
                               int32_t n_tokens,
                               int32_t start_pos,
                               const DraftTree* tree,
                               float* out_logits,
                               bool compute_logits,
                               bool is_verify,
                               const float* custom_embeds = nullptr);

    bool commit_verify_path_vulkan(const int32_t* accept_nodes,
                                   int32_t n_accept,
                                   int32_t start_pos);

    void reset_vulkan_kv();
    int32_t try_restore_prefix_cache(const int32_t* prompt_tokens, int32_t n_prompt);
    void save_prefix_cache(const int32_t* prompt_tokens, int32_t n_prompt);

    DenseGqaLoadOptions    opts_{};
    DenseGqaWeights        weights_{};
    Qwen4Tokenizer         tokenizer_{};
    bool                   initialized_ = false;
    bool                   vk_active_   = false;
    bool                   mtl_active_  = false;
    int32_t                cur_pos_     = 0;
    std::vector<int32_t>   active_tokens_;

    // CPU KV & scratch buffers
    std::vector<LayerKvCpu> kv_cpu_;
    std::vector<float>      cpu_x_;
    std::vector<float>      cpu_norm_;
    std::vector<float>      cpu_q_;
    std::vector<float>      cpu_k_;
    std::vector<float>      cpu_v_;
    std::vector<float>      cpu_gate_;
    std::vector<float>      cpu_attn_out_;
    std::vector<float>      cpu_proj_;
    std::vector<float>      cpu_ffn_gate_;
    std::vector<float>      cpu_ffn_up_;
    std::vector<float>      cpu_ffn_down_;
    std::vector<float>      cpu_logits_;

    // Prefix cache (CPU / Vulkan / Metal metadata)
    std::vector<PrefixSlotCpu> prefix_slots_;
    uint64_t                   prefix_clock_ = 0;

    // Speculative verification & drafter state
    ISpeculativeDrafter*   drafter_ = nullptr;
    GrammarConstraint*     grammar_ = nullptr;
    uint64_t               grammar_state_ = GrammarConstraint::kInvalidState;
    DraftTree              last_verify_tree_{};
    std::vector<float>     verify_logits_;
    int32_t                verify_argmax_[DraftTree::kMaxNodes] = {};
    int32_t                last_spec_rounds_   = 0;
    int32_t                last_spec_drafted_  = 0;
    int32_t                last_spec_accepted_ = 0;
    int32_t                last_prefix_hits_   = 0;

    // Vulkan opaque state (avoids exposing VkKernelDispatch internals in header)
    std::unique_ptr<VkImpl> vk_;

#if STRIX_HAS_METAL
    std::unique_ptr<IDenseGqaMetalBackend> mtl_;
#endif
};

} // namespace strix
