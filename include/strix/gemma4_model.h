#pragma once

#include "strix/expert_memory_manager.h"
#include "strix/gguf.h"
#include "strix/grammar.h"
#include "strix/htq2_format.h"
#include "strix/logprobs.h"
#include "strix/ple_engram.h"
#include "strix/qwen4_model.h"
#include "strix/speculative_drafter.h"
#include "strix/strix_api.h"
#include "strix/tokenizer.h"
#include "strix/vk_runtime.h"
#include "strix/xattention.h"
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
// Gemma 4 Architecture Configuration (E2B, E4B, 12B, 26B-A4B, 31B)
// Parsed from `gemma4.*` GGUF metadata keys.
// ============================================================================
struct Gemma4Config {
    int32_t n_layers                   = 0;
    int32_t d_model                    = 0;
    int32_t ffn_dim                    = 0;
    int32_t vocab_size                 = 0;
    int32_t context_length             = 131072;

    // Attention & Alternating SWA / Global schedule
    int32_t n_heads                    = 0;
    int32_t n_kv_heads                 = 0;
    int32_t head_dim_global            = 512;
    int32_t head_dim_swa               = 256;
    int32_t value_dim                  = 0;     // 0 -> equals layer head_dim
    int32_t sliding_window             = 1024;
    int32_t shared_kv_layers           = 0;
    float   rms_eps                    = 1e-6f;
    float   attn_logit_softcapping     = 0.0f;  // e.g. 50.0f when present
    float   final_logit_softcapping    = 0.0f;  // e.g. 30.0f when present

    // RoPE (SWA vs Global + optional p-RoPE frequencies)
    float   rope_freq_base             = 1000000.0f;
    float   rope_freq_base_swa         = 10000.0f;
    int32_t rope_dim                   = 0;     // 0 -> head_dim_global
    int32_t rope_dim_swa               = 0;     // 0 -> head_dim_swa

    // Direct Token-Indexed PLE (E2B / E4B)
    int32_t ple_dim                    = 0;

    // Sparse MoE FFN (e.g. 26B-A4B: Dual Dense + 128-expert Top-8 MoE)
    int32_t n_experts                  = 0;
    int32_t top_k                      = 0;
    int32_t moe_ffn                    = 0;

    // Per-layer schedules (size = n_layers)
    std::vector<bool>    is_swa_layer;
    std::vector<int32_t> layer_head_dims;
    std::vector<int32_t> layer_kv_heads;

    // Runtime allocation sizing
    int32_t max_seq_len                = 8192;
    int32_t max_batch                  = 512;
    int32_t max_verify_k               = DraftTree::kMaxNodes;
    bool    kv_fp16                    = false;
    bool    kv_turboquant              = false;

    static constexpr size_t tq3_slot_bytes(int32_t head_dim) noexcept {
        // 2 uint32 header (8 B: fp16 sigma + fp16 r_norm + pad) + D/4 B (2-bit) + D/8 B (1-bit QJL/hi)
        return (head_dim > 0) ? (8ULL + (static_cast<size_t>(head_dim) * 3ULL) / 8ULL) : 8ULL;
    }

    static bool from_archive(const GgufArchive& archive,
                             int32_t max_seq_len,
                             int32_t max_batch,
                             Gemma4Config& out_cfg,
                             std::string* err = nullptr);
};

// Host/GPU tensor descriptor for Gemma 4 weights
struct Gemma4TensorView {
    const uint8_t* host_ptr     = nullptr;
    GgmlType       type         = GgmlType::F32;
    uint64_t       ne[4]        = {1, 1, 1, 1};
    size_t         byte_size    = 0;
    uint64_t       bda          = 0; // Optional GPU BDA when resident in Vulkan memory
    GgmlType       vk_type      = GgmlType::F32;
    bool           has_vk_type  = false;

    bool valid() const noexcept { return host_ptr != nullptr && byte_size > 0; }
    GgmlType vk_dispatch_type() const noexcept { return has_vk_type ? vk_type : type; }
#if STRIX_HAS_METAL
    GgmlType mtl_type     = GgmlType::F32;
    bool     has_mtl_type = false;
    GgmlType mtl_dispatch_type() const noexcept { return has_mtl_type ? mtl_type : type; }
#endif
};

struct Gemma4LayerWeights {
    int32_t layer_idx                  = 0;
    bool    is_swa                     = true;
    int32_t head_dim                   = 256;
    int32_t n_kv_heads                 = 8;
    bool    is_intra_kv_shared         = false; // KWeight != null && VWeight == null (K=V before K/V-norm)
    bool    is_cross_kv_shared         = false; // KWeight == null && VWeight == null
    int32_t shared_kv_source_layer     = -1;    // Source layer index when is_cross_kv_shared == true

    // Attention
    std::vector<float> attn_norm;             // [d_model]
    Gemma4TensorView   attn_q;                // [d_model, n_heads * head_dim]
    Gemma4TensorView   attn_k;                // [d_model, n_kv_heads * head_dim] (empty if cross-shared)
    Gemma4TensorView   attn_v;                // [d_model, n_kv_heads * head_dim] (empty if K=V or cross-shared)
    Gemma4TensorView   attn_output;           // [n_heads * head_dim, d_model]
    std::vector<float> attn_q_norm;           // [head_dim]
    std::vector<float> attn_k_norm;           // [head_dim]
    std::vector<float> attn_post_norm;        // [d_model] (optional post_attention_norm / attn_post_norm)

    // Dense FFN
    int32_t            ffn_dim = 0;           // per-layer dense FFN width (E2B/E4B vary across layers)
    std::vector<float> ffn_norm;              // [d_model]
    Gemma4TensorView   ffn_gate;              // [d_model, ffn_dim]
    Gemma4TensorView   ffn_up;                // [d_model, ffn_dim]
    Gemma4TensorView   ffn_down;              // [ffn_dim, d_model]
    std::vector<float> ffn_post_norm_1;       // [d_model] (optional post_ffw_norm_1 / ffn_post_norm_1)

    // Optional Sparse MoE FFN (Dual Dense + MoE)
    bool               has_moe = false;
    std::vector<float> ffn_pre_norm_2;        // [d_model] (optional pre_ffw_norm_2 / ffn_pre_norm_2)
    std::vector<float> ffn_gate_inp;          // [n_experts * d_model] F32 router
    std::vector<float> ffn_gate_inp_bias;     // [n_experts] (optional)
    std::vector<float> ffn_gate_inp_scale;    // [d_model] (optional ffn_gate_inp.scale)
    Gemma4TensorView   ffn_gate_up_exps;      // [d_model, 2*moe_ffn, n_experts] fused
    Gemma4TensorView   ffn_gate_exps;         // [d_model, moe_ffn, n_experts] split
    Gemma4TensorView   ffn_up_exps;           // [d_model, moe_ffn, n_experts] split
    Gemma4TensorView   ffn_down_exps;         // [moe_ffn, d_model, n_experts]
    uint64_t           gate_up_exp_stride = 0;
    uint64_t           gate_exp_stride    = 0;
    uint64_t           up_exp_stride      = 0;
    uint64_t           down_exp_stride    = 0;
    std::vector<float> ffn_down_exps_scale;   // [n_experts] (optional ffn_down_exps.scale)
    std::vector<float> ffn_post_norm_2;       // [d_model] (optional post_ffw_norm_2 / ffn_post_norm_2)

    std::vector<float> ffn_post_norm;         // [d_model] (optional post_ffw_norm / ffn_post_norm)

    // Optional per-layer output scalar
    bool               has_output_scale = false;
    float              output_scale     = 1.0f;
};

struct Gemma4Weights {
    Gemma4Config                    cfg;
    GgufArchive                     archive;
    Gemma4TensorView                tok_embd;      // [d_model, vocab_size]
    std::vector<float>              output_norm;   // [d_model]
    Gemma4TensorView                output;        // [d_model, vocab_size] (tied to tok_embd if absent)
    bool                            tied_output = false;
    std::vector<float>              rope_freqs;    // optional [rope_dim / 2] p-RoPE frequencies (global layers)
    std::vector<Gemma4LayerWeights> layers;
};

// ============================================================================
// Gemma 4 KV Cache (Alternating SWA Ring Buffer + Global Cache + Tree Verify)
// ============================================================================
struct Gemma4LayerKvState {
    bool               owns_cache     = true;
    int32_t            source_layer   = -1;
    int32_t            kv_capacity    = 0; // sliding_window for SWA, max_seq_len for global
    int32_t            n_kv_heads     = 0;
    int32_t            head_dim       = 0;
    std::vector<float> k_cache;          // [kv_capacity, n_kv_heads, head_dim]
    std::vector<float> v_cache;          // [kv_capacity, n_kv_heads, head_dim]
    std::vector<float> k_verify;         // [DraftTree::kMaxNodes, n_kv_heads, head_dim]
    std::vector<float> v_verify;         // [DraftTree::kMaxNodes, n_kv_heads, head_dim]
    // Optional Vulkan GPU KV buffers (valid when owns_cache && Gemma4Runner::has_vulkan())
    VkBufferRef        vk_k_cache{};
    VkBufferRef        vk_v_cache{};
    VkBufferRef        vk_k_verify{};
    VkBufferRef        vk_v_verify{};
    VkBufferRef        vk_k_mean{};      // optional [n_kv_heads, head_dim] F32 per-head Key mean for TQ3 centering
#if STRIX_HAS_METAL
    MetalBufferRef     mtl_k_cache{};
    MetalBufferRef     mtl_v_cache{};
    MetalBufferRef     mtl_k_verify{};
    MetalBufferRef     mtl_v_verify{};
#endif
};

// Extended runtime options for Gemma4Runner (compatible with RuntimeOptions + ABI v3 fields)
struct Gemma4LoadOptions {
    int32_t     device_ordinal        = -1; // -1 = auto (Vulkan if available & shaders found, else CPU)
    int32_t     max_seq_len           = 8192;
    int32_t     max_batch             = 512;
    std::string shader_dir;
    std::string mtp_gguf_path;              // Optional standalone Gemma 4 MTP sidecar GGUF
    int32_t     mtp_depth             = 3;  // Draft depth when MTP sidecar is loaded
    bool        use_mtp_shortlist     = true;
    int32_t     mtp_shortlist_rows    = 16384; // Rounded down to multiple of 4 when applied
    uint32_t    arena_budget_mb       = 0;
    uint32_t    vram_expert_budget_mb = 0;
    uint32_t    enable_async_prefetch = 1;
    int32_t     async_prefetch_override = -1; // -1 = auto (ON on large-ReBAR UMA, OFF on discrete non-UMA); 0=off, 1=on
    int32_t     moe_cpu_layers        = 0;
    std::string gmoe_profile_path;
    std::string strixe2_cold_dir;           // Optional directory of STRIXE2 v2 layer_XX_cold.strixe HTQ2 experts
    std::string flatquant_factors_path;     // Optional flatquant_factors.safetensors (auto-detected in strixe2_cold_dir)
    int32_t     moe_spec_budget       = 0;  // Opt-in MoE-Spec (arXiv:2602.16052) unique expert cap during B>=2 verify (0=off)
    float       modes_top_p           = 0.0f; // Opt-in MoDES (arXiv:2511.15690) router top-p expert skipping (0=off)
    bool        use_fp16_kv           = false; // Compact FP16 KV cache on Vulkan/Metal (2x smaller than F32 on top of SWA ring)
    bool        use_turboquant_kv     = false; // True 3-bit TurboQuant (2-bit Beta Lloyd-Max + 1-bit QJL) KV on Vulkan/Metal (~5.1-5.2x smaller than FP16)
    bool        use_k8v3_kv           = false; // Asymmetric K8V3 KV (per-32 int8 K + 3-bit TQ3 V + Sparse-V) on Apple Metal (~2.65x smaller than FP16, near-lossless K)
    bool        use_tq3_key_centering = true;  // Per-head Key mean centering for TQ3 (-20..-33% ScoreMSE, 0 extra KV bytes; exact w/ softcap via +dot(q,mu))
    float       xattention_keep       = 0.0f;  // Opt-in tiled XAttention prefill keep ratio (0.0=off, recommended 0.20..0.30)
    uint32_t    xattention_stride     = 16u;   // Antidiagonal stride for XAttention (8 or 16)
    bool        force_cpu             = false;
};

// Telemetry describing Gemma 4 compact SWA ring-buffer & FP16 / 3-bit TurboQuant KV memory footprint vs naive full-context F32.
struct Gemma4KvMemoryStats {
    uint64_t actual_kv_bytes           = 0;
    uint64_t naive_full_ctx_fp32_bytes = 0;
    uint64_t host_kv_bytes             = 0;
    int32_t  swa_layers                = 0;
    int32_t  global_layers             = 0;
    int32_t  shared_kv_layers          = 0;
    int32_t  sliding_window            = 0;
    int32_t  max_seq_len               = 0;
    bool     kv_fp16                   = false;
    bool     kv_turboquant             = false;
    bool     kv_k8v3                   = false;
    bool     lean_attn_streamk         = false;
    bool     host_kv_released          = false;

    double savings_pct() const noexcept {
        return naive_full_ctx_fp32_bytes > 0
            ? (100.0 * (1.0 - static_cast<double>(actual_kv_bytes) / static_cast<double>(naive_full_ctx_fp32_bytes)))
            : 0.0;
    }
};

// Lightweight standalone Gemma 4 NextN / Assistant MTP sidecar weights & runtime state.
struct Gemma4MtpAssistantLayer {
    bool               is_swa           = true;
    int32_t            n_kv_heads       = 8;
    int32_t            head_dim         = 256;
    int32_t            ffn_dim          = 8192;
    int32_t            src_kv_layer     = -1;
    bool               has_output_scale = false;
    float              output_scale     = 1.0f;

    std::vector<float> attn_norm;
    std::vector<float> attn_q_norm;
    std::vector<float> attn_post_norm;
    std::vector<float> ffn_norm;
    std::vector<float> ffn_post_norm;

    Gemma4TensorView   attn_q;
    Gemma4TensorView   attn_output;
    Gemma4TensorView   ffn_gate;
    Gemma4TensorView   ffn_up;
    Gemma4TensorView   ffn_down;

    uint64_t           vk_attn_norm_bda      = 0;
    uint64_t           vk_attn_q_norm_bda    = 0;
    uint64_t           vk_attn_post_norm_bda = 0;
    uint64_t           vk_ffn_norm_bda       = 0;
    uint64_t           vk_ffn_post_norm_bda  = 0;

#if STRIX_HAS_METAL
    MetalBufferRef     mtl_attn_norm{};
    MetalBufferRef     mtl_attn_q_norm{};
    MetalBufferRef     mtl_attn_post_norm{};
    MetalBufferRef     mtl_ffn_norm{};
    MetalBufferRef     mtl_ffn_post_norm{};
    MetalBufferRef     mtl_attn_q{};
    MetalBufferRef     mtl_attn_output{};
    MetalBufferRef     mtl_ffn_gate{};
    MetalBufferRef     mtl_ffn_up{};
    MetalBufferRef     mtl_ffn_down{};
#endif
};

struct Gemma4MtpState {
    bool        loaded               = false;
    bool        is_assistant         = false; // True for Google's 4-layer shared-KV `gemma4-assistant` GGUF
    int32_t     block_idx            = -1;
    int32_t     n_heads              = 0;
    int32_t     n_kv_heads           = 0;
    int32_t     head_dim             = 0;
    int32_t     ffn_dim              = 0;
    int32_t     kv_dim               = 0;
    int32_t     depth                = 3;
    float       rope_freq_base       = 10000.0f;
    float       rms_eps              = 1e-6f;
    float       attn_scale           = 1.0f;
    bool        v_norm               = true;
    bool        use_post_norm_hidden = true;
    bool        use_swiglu           = false;

    // Gemma 4 Assistant (shared-KV multi-layer F16 MTP) parameters & weights
    int32_t     assist_d_model            = 0;
    int32_t     assist_n_layers           = 0;
    int32_t     assist_n_heads            = 0;
    int32_t     assist_ffn_dim            = 0;
    int32_t     assist_sliding_window     = 1024;
    float       assist_rope_freq_base     = 1000000.0f;
    float       assist_rope_freq_base_swa = 10000.0f;
    int32_t     assist_rope_dim           = 512;
    int32_t     assist_rope_dim_swa       = 256;
    int32_t     assist_src_swa_layer      = -1;
    int32_t     assist_src_global_layer   = -1;

    std::vector<float>                   assist_output_norm;
    std::vector<float>                   assist_rope_freqs;
    Gemma4TensorView                     assist_pre_proj;
    Gemma4TensorView                     assist_post_proj;
    Gemma4TensorView                     assist_tok_embd; // Assistant's tied LM head [assist_d_model, vocab_size]
    std::vector<Gemma4MtpAssistantLayer> assist_layers;

    std::vector<float>    enorm;
    std::vector<float>    hnorm;
    std::vector<float>    shared_head_norm;
    std::vector<float>    attn_norm;
    std::vector<float>    attn_q_norm;
    std::vector<float>    attn_k_norm;
    std::vector<float>    ffn_norm;

    // Host BF16-converted copies for any F16 matmul tensors (zero new GPU shaders required)
    std::vector<uint16_t> bf16_eh_proj;
    std::vector<uint16_t> bf16_attn_q;
    std::vector<uint16_t> bf16_attn_k;
    std::vector<uint16_t> bf16_attn_v;
    std::vector<uint16_t> bf16_attn_output;
    std::vector<uint16_t> bf16_ffn_gate;
    std::vector<uint16_t> bf16_ffn_up;
    std::vector<uint16_t> bf16_ffn_down;

    Gemma4TensorView eh_proj;
    Gemma4TensorView attn_q;
    Gemma4TensorView attn_k;
    Gemma4TensorView attn_v;
    Gemma4TensorView attn_output;
    Gemma4TensorView ffn_gate;
    Gemma4TensorView ffn_up;
    Gemma4TensorView ffn_down;
    GgufArchive      archive;

    // Optional compact MTP LM head shortlist (preserves full-vocab target verification)
    std::vector<int32_t> shortlist_ids;
    std::vector<uint8_t> shortlist_lm_head_bytes;
    Gemma4TensorView     shortlist_lm_head;

    // Per-session state
    int32_t              kv_pos = 0; // number of (pos, tok[pos+1], trunk_h[pos]) pairs in MTP KV cache
    std::vector<int32_t> committed_toks;
    std::vector<float>   trunk_h_hist;       // [max_seq_len, d_model]
    std::vector<float>   last_verify_hidden; // [DraftTree::kMaxNodes, d_model]
    std::vector<float>   k_cache;            // [max_seq_len, kv_dim]
    std::vector<float>   v_cache;            // [max_seq_len, kv_dim]

    // Optional Vulkan GPU residency
    VkMegaArena vk_weight_arena{};
    VkBufferRef vk_k_cache{};
    VkBufferRef vk_v_cache{};
    VkBufferRef vk_eh_in{};
    VkBufferRef vk_emb_in{};
    VkBufferRef vk_h_in{};
    uint64_t    vk_enorm_bda            = 0;
    uint64_t    vk_hnorm_bda            = 0;
    uint64_t    vk_shared_head_norm_bda = 0;
    uint64_t    vk_attn_norm_bda        = 0;
    uint64_t    vk_attn_q_norm_bda      = 0;
    uint64_t    vk_attn_k_norm_bda      = 0;
    uint64_t    vk_ffn_norm_bda         = 0;
    // Gemma 4 Assistant Vulkan BDA / scratch buffers
    uint64_t    vk_assist_output_norm_bda = 0;
    uint64_t    vk_assist_rope_freqs_bda  = 0;
    VkBufferRef vk_assist_xh_host{};
    VkBufferRef vk_assist_h_next_host{};
    VkBufferRef vk_assist_xh{};
    VkBufferRef vk_assist_x{};
    VkBufferRef vk_assist_attn_in{};
    VkBufferRef vk_assist_q{};
    VkBufferRef vk_assist_attn_out{};
    VkBufferRef vk_assist_attn_proj{};
    VkBufferRef vk_assist_attn_res{};
    VkBufferRef vk_assist_ffn_in{};
    VkBufferRef vk_assist_ffn_gate{};
    VkBufferRef vk_assist_ffn_up{};
    VkBufferRef vk_assist_ffn_act{};
    VkBufferRef vk_assist_ffn_out{};
    VkBufferRef vk_assist_out_norm{};
    VkBufferRef vk_assist_h_next{};
    bool        vk_ready                = false;

#if STRIX_HAS_METAL
    MetalMegaArena mtl_weight_arena{};
    MetalBufferRef mtl_enorm{};
    MetalBufferRef mtl_hnorm{};
    MetalBufferRef mtl_shared_head_norm{};
    MetalBufferRef mtl_attn_norm{};
    MetalBufferRef mtl_attn_q_norm{};
    MetalBufferRef mtl_attn_k_norm{};
    MetalBufferRef mtl_ffn_norm{};
    MetalBufferRef mtl_eh_proj{};
    MetalBufferRef mtl_attn_q{};
    MetalBufferRef mtl_attn_k{};
    MetalBufferRef mtl_attn_v{};
    MetalBufferRef mtl_attn_output{};
    MetalBufferRef mtl_ffn_gate{};
    MetalBufferRef mtl_ffn_up{};
    MetalBufferRef mtl_ffn_down{};
    MetalBufferRef mtl_shortlist_lm_head{};
    MetalBufferRef mtl_k_cache{};
    MetalBufferRef mtl_v_cache{};
    MetalBufferRef mtl_eh_in{};
    MetalBufferRef mtl_emb_in{};
    MetalBufferRef mtl_h_in{};
    // Gemma 4 Assistant Metal UMA buffers (zero-copy mmap + compact scratch)
    std::vector<MetalBufferRef> mtl_mmap_files;
    MetalBufferRef mtl_assist_output_norm{};
    MetalBufferRef mtl_assist_rope_freqs{};
    MetalBufferRef mtl_assist_pre_proj{};
    MetalBufferRef mtl_assist_post_proj{};
    MetalBufferRef mtl_assist_tok_embd{};
    MetalBufferRef mtl_assist_xh{};
    MetalBufferRef mtl_assist_x{};
    MetalBufferRef mtl_assist_attn_in{};
    MetalBufferRef mtl_assist_q{};
    MetalBufferRef mtl_assist_attn_out{};
    MetalBufferRef mtl_assist_attn_proj{};
    MetalBufferRef mtl_assist_attn_res{};
    MetalBufferRef mtl_assist_ffn_in{};
    MetalBufferRef mtl_assist_ffn_gate{};
    MetalBufferRef mtl_assist_ffn_up{};
    MetalBufferRef mtl_assist_ffn_act{};
    MetalBufferRef mtl_assist_ffn_out{};
    MetalBufferRef mtl_assist_out_norm{};
    MetalBufferRef mtl_assist_h_next{};
    MetalBufferRef mtl_assist_argmax_out{};
    MetalBufferRef mtl_shortlist_ids{};
    MetalBufferRef mtl_assist_pred_ids{};
    bool           mtl_ready = false;
#endif

    // Rolling speculative telemetry (reset on runner reset())
    int64_t rounds          = 0;
    int64_t accepted_tokens = 0;
};

class Gemma4Runner;

// Sidecar MTP drafter implementing ISpeculativeDrafter (delegates to Gemma4Runner::mtp_draft_chain).
class Gemma4MtpDrafter : public ISpeculativeDrafter {
public:
    explicit Gemma4MtpDrafter(Gemma4Runner* runner, int32_t max_depth = 3) noexcept
        : runner_(runner), max_depth_(max_depth) {}

    const char* name() const noexcept override { return "gemma4-mtp"; }
    bool supports_tree() const noexcept override { return false; }
    void reset() override {}
    void set_max_depth(int32_t d) noexcept { max_depth_ = d > 0 ? d : 1; }
    int32_t max_depth() const noexcept { return max_depth_; }

    bool draft_tree(void* cmd_buf,
                    const SpeculativeTargetView& view,
                    int32_t anchor_tok,
                    int32_t start_pos,
                    int32_t max_nodes,
                    DraftTree* out_tree) override;

private:
    Gemma4Runner* runner_    = nullptr;
    int32_t       max_depth_ = 3;
};

// ============================================================================
// Gemma4Runner: Full Text / Reasoning / Speculative-Tree / Tiered-MoE Engine
// Supports all 5 Gemma 4 variants (E2B, E4B, 12B, 26B-A4B, 31B) on CPU and Vulkan.
// ============================================================================
class Gemma4Runner {
public:
    Gemma4Runner() = default;
    ~Gemma4Runner();

    Gemma4Runner(const Gemma4Runner&) = delete;
    Gemma4Runner& operator=(const Gemma4Runner&) = delete;

    bool init(const Gemma4LoadOptions& opts, const std::string& gguf_path, std::string* err = nullptr);
    bool init(const RuntimeOptions& opts,
              const std::string& gguf_path,
              uint32_t arena_budget_mb = 0,
              uint32_t vram_expert_budget_mb = 0,
              uint32_t enable_async_prefetch = 1,
              const std::string& gmoe_profile_path = "",
              std::string* err = nullptr);
    bool init_from_buffer(const Gemma4LoadOptions& opts, const uint8_t* data, size_t size, std::string* err = nullptr);
    void destroy();
    void reset();

    bool is_initialized() const noexcept { return initialized_; }
    bool has_vulkan() const noexcept { return vk_active_; }
    bool has_vulkan_direct_moe() const noexcept { return vk_all_moe_direct_; }
    bool has_metal() const noexcept { return mtl_active_; }
    bool has_metal_direct_moe() const noexcept { return mtl_all_moe_direct_; }
    bool has_metal_htq2_moe() const noexcept { return mtl_all_moe_htq2_; }
    bool has_vulkan_verify_shaders() const noexcept { return vk_shaders_ready_; }
    Gemma4KvMemoryStats kv_memory_stats() const noexcept;
    const char* execution_backend() const noexcept {
        if (mtl_active_) return "Metal";
        return vk_active_ ? "Vulkan" : (vk_shaders_ready_ ? "CPU (Vulkan verify shaders ready)" : "CPU");
    }
    bool save_gmoe_profile(const std::string& path, std::string* err = nullptr) const {
        return expert_mem_.save_profile(path, err);
    }
    const Gemma4Config& config() const noexcept { return weights_.cfg; }
    const Gemma4Weights& weights() const noexcept { return weights_; }
    const Qwen4Tokenizer& tokenizer() const noexcept { return tokenizer_; }
    PleEngramEngine& ple() noexcept { return ple_; }
    const PleEngramEngine& ple() const noexcept { return ple_; }
    ExpertMemoryManager& expert_memory() noexcept { return expert_mem_; }
    const ExpertMemoryManager& expert_memory() const noexcept { return expert_mem_; }

    int32_t current_pos() const noexcept { return cur_pos_; }
    void    set_current_pos(int32_t pos) noexcept { cur_pos_ = pos; }
    void    rollback_to(int32_t new_pos);

    // Batched prompt prefill; writes final token logits if out_logits != nullptr (length >= vocab_size).
    bool prefill(const int32_t* tokens,
                 int32_t n_tokens,
                 int32_t start_pos,
                 float* out_logits = nullptr,
                 bool compute_logits = true);

    // Single-token decode step at `pos`. Writes logits if out_logits != nullptr; returns greedy argmax token (or -1 on error).
    int32_t forward_single(int32_t token_id,
                           int32_t pos,
                           float* out_logits = nullptr,
                           bool compute_logits = true);

    // Speculative DraftTree verification (`DraftTree::kMaxNodes = 16`, SWA + Global + Direct PLE).
    bool forward_verify_tree(const DraftTree& tree,
                             int32_t start_pos,
                             bool compute_logits = true);

    // Commit accepted nodes `accept_nodes[0..n_accept-1]` from the last forward_verify_tree() into KV cache.
    bool commit_verify_path(const int32_t* accept_nodes,
                            int32_t n_accept,
                            int32_t start_pos);

    // Speculative Drafter Integration (`PromptLookupDrafter` / `Gemma4MtpDrafter` / `DFlash2Drafter`)
    void set_drafter(ISpeculativeDrafter* drafter) noexcept {
        drafter_ = drafter;
        if (drafter_) drafter_->set_grammar(grammar_, grammar_state_);
    }
    ISpeculativeDrafter* drafter() const noexcept { return drafter_; }
    SpeculativeTargetView target_view() const noexcept;

    // Pillar 25: Optional Speculative-Safe Grammar Constraint
    void set_grammar(GrammarConstraint* grammar) noexcept {
        grammar_ = grammar;
        grammar_state_ = grammar ? grammar->initial_state() : GrammarConstraint::kInvalidState;
        if (drafter_) drafter_->set_grammar(grammar_, grammar_state_);
    }
    GrammarConstraint* grammar() const noexcept { return grammar_; }
    uint64_t grammar_state() const noexcept { return grammar_state_; }
    void set_grammar_state(uint64_t state) noexcept { grammar_state_ = state; }

    // Gemma 4 Sidecar MTP (NextN) loader & draft helper
    bool load_mtp_sidecar(const std::string& mtp_path, std::string* err = nullptr);
    bool load_mtp_sidecar_buffer(const uint8_t* data, size_t size, std::string* err = nullptr);
    bool has_mtp() const noexcept { return mtp_.loaded; }
    bool has_mtp_gpu() const noexcept {
        return mtp_.vk_ready
#if STRIX_HAS_METAL && defined(__APPLE__)
            || mtp_.mtl_ready
#endif
            ;
    }
    void set_mtp_depth(int32_t depth) noexcept {
        mtp_.depth = depth > 0 ? depth : 1;
        if (mtp_drafter_) mtp_drafter_->set_max_depth(mtp_.depth);
    }
    int32_t mtp_depth() const noexcept { return mtp_.depth; }
    int32_t mtp_shortlist_size() const noexcept { return static_cast<int32_t>(mtp_.shortlist_ids.size()); }
    bool has_vulkan_q4_dp4a() const noexcept { return vk_use_q4_dp4a_; }
    bool has_vulkan_htq2_moe() const noexcept { return vk_all_moe_htq2_; }
    int32_t moe_spec_budget() const noexcept { return opts_.moe_spec_budget; }
    float modes_top_p() const noexcept { return opts_.modes_top_p; }
    bool mtp_draft_chain(int32_t anchor_tok, int32_t start_pos, int32_t max_nodes, DraftTree* out_tree);
    int64_t mtp_rounds() const noexcept { return mtp_.rounds; }
    int64_t mtp_accepted_tokens() const noexcept { return mtp_.accepted_tokens; }

    // Single step (uses attached ISpeculativeDrafter when max_out > 1, else single-token decode).
    // Returns number of emitted tokens (>=1) or <0 on error.
    int32_t step(int32_t token_id,
                 int32_t pos,
                 const strix_gen_params_t& gen_params,
                 int32_t* out_tokens,
                 int32_t max_out,
                 float* out_logits = nullptr);

    // Full prompt -> streamed generation loop with ReasoningBudget (`enable_thinking` & `max_think_tokens`).
    // Returns total generated tokens (>=0) or <0 on error.
    int32_t generate(const int32_t* prompt_tokens,
                     int32_t n_prompt,
                     const strix_gen_params_t& gen_params,
                     strix_token_cb_t callback,
                     void* user_data,
                     strix_metrics_t* out_metrics = nullptr,
                     const LogprobConfig* lp_cfg = nullptr,
                     TokenLogprobCallback lp_cb = nullptr,
                     void* lp_ud = nullptr);

    // Continue generation from the current KV cache position (e.g. after encode_image_tokens / encode_audio_tokens).
    int32_t generate_continuation(const int32_t* prompt_tokens,
                                  int32_t n_prompt,
                                  const strix_gen_params_t& gen_params,
                                  strix_token_cb_t callback,
                                  void* user_data,
                                  strix_metrics_t* out_metrics = nullptr,
                                  const LogprobConfig* lp_cfg = nullptr,
                                  TokenLogprobCallback lp_cb = nullptr,
                                  void* lp_ud = nullptr);

    // Phase 4 Multimodal Soft-Token Embedding Prefill (SigLIP Vision / Audio Conformer outputs)
    bool prefill_embeddings(const float* embeds,
                            int32_t n_tokens,
                            int32_t start_pos,
                            float* out_logits = nullptr,
                            bool compute_logits = false);
    bool encode_image_tokens(const float* image_embeds,
                             int32_t n_tokens,
                             int32_t start_pos,
                             std::string* err = nullptr);
    bool encode_audio_tokens(const float* audio_embeds,
                             int32_t n_tokens,
                             int32_t start_pos,
                             std::string* err = nullptr);

    // Access last computed logits [num_nodes, vocab_size]
    const std::vector<float>& logits_buffer() const noexcept { return logits_buf_; }

    // Strata W-TinyLFU/LRU + Fate + STRIXE2 Metal 4 expert slab pool telemetry
    struct MtlExpertPoolTelemetry {
        uint64_t hits            = 0;
        uint64_t misses          = 0;
        uint64_t evictions       = 0;
        uint64_t fate_prefetches = 0;
        uint64_t fate_hits       = 0;
        uint64_t htq2_slabs      = 0;
        uint32_t capacity        = 0;
        uint32_t resident        = 0;

        double hit_rate() const noexcept {
            const uint64_t tot = hits + misses;
            return tot > 0ULL ? (static_cast<double>(hits) / static_cast<double>(tot)) : 0.0;
        }
        double fate_hit_rate() const noexcept {
            return fate_prefetches > 0ULL
                ? (static_cast<double>(fate_hits) / static_cast<double>(fate_prefetches))
                : 0.0;
        }
    };
    MtlExpertPoolTelemetry metal_expert_pool_telemetry() const noexcept {
#if STRIX_HAS_METAL && defined(__APPLE__)
        MtlExpertPoolTelemetry t = mtl_exp_telemetry_;
        t.capacity = static_cast<uint32_t>(mtl_exp_slots_.size());
        t.resident = static_cast<uint32_t>(mtl_exp_slot_map_.size());
        return t;
#else
        return {};
#endif
    }
    bool has_metal_flatquant_strixe2() const noexcept {
#if STRIX_HAS_METAL && defined(__APPLE__)
        return mtl_active_ && mp_flatquant_kronecker_.valid() && mp_wht64_.valid() &&
               mp_strixe2_htq2_gemv_.valid() && mp_strixe2_htq2_moe_swiglu_.valid() &&
               mp_strixe2_htq2_moe_down_.valid();
#else
        return false;
#endif
    }

private:
    bool init_loaded_archive(const Gemma4LoadOptions& opts, std::string* err);
    int32_t generate_internal(const int32_t* prompt_tokens,
                              int32_t n_prompt,
                              const strix_gen_params_t& gen_params,
                              strix_token_cb_t callback,
                              void* user_data,
                              strix_metrics_t* out_metrics,
                              bool do_reset,
                              const LogprobConfig* lp_cfg = nullptr,
                              TokenLogprobCallback lp_cb = nullptr,
                              void* lp_ud = nullptr);
    bool forward_token_internal(int32_t token_id,
                                int32_t q_pos,
                                bool is_verify_node,
                                int32_t verify_node_idx,
                                int32_t verify_base_pos,
                                uint32_t verify_anc_mask,
                                const int32_t* verify_node_pos,
                                float* out_logits,
                                bool compute_logits);
    void run_attention_cpu(int32_t layer_idx,
                           int32_t q_pos,
                           bool is_verify_node,
                           int32_t verify_node_idx,
                           int32_t verify_base_pos,
                           uint32_t verify_anc_mask,
                           const int32_t* verify_node_pos);
    void run_ffn_cpu(int32_t layer_idx);
    void run_moe_cpu(int32_t layer_idx);
    bool init_vulkan_resources(const Gemma4LoadOptions& opts);
    void destroy_vulkan_resources();
    // Optional Vulkan compute pipelines & staging (when STRIX_HAS_VULKAN == 1)
    static constexpr int32_t kVkMaxBatch  = 512;
    // Apple Silicon Metal batched prefill limit (uses Metal 4 Neural Accelerators / simdgroup_matrix GEMM + FlashAttention-2)
    static constexpr int32_t kMtlMaxBatch = 512;

    bool use_q4_dp4a_for(int32_t batch, int32_t k) const noexcept;
    bool dispatch_quantize_q8_1_vk(VkCommandBuffer cb, uint64_t x_bda, int32_t k, int32_t batch);
    bool dispatch_gemv_vk(VkCommandBuffer cb,
                          GgmlType type,
                          uint64_t w_bda,
                          uint64_t x_bda,
                          uint64_t y_bda,
                          int32_t k,
                          int32_t n,
                          uint32_t flags = 0u,
                          int32_t batch = 1,
                          bool prequant_q8 = false,
                          bool barrier_before_q8 = true);
    bool forward_batch_vulkan(const int32_t* token_ids,
                              const float* input_embeds,
                              int32_t batch,
                              int32_t base_pos,
                              bool is_tree_verify,
                              const uint32_t* anc_masks,
                              const int32_t* node_pos,
                              float* out_logits,
                              bool compute_logits,
                              bool logits_all_tokens);
    bool forward_token_vulkan(int32_t token_id,
                              int32_t q_pos,
                              bool is_verify_node,
                              int32_t verify_node_idx,
                              int32_t verify_base_pos,
                              uint32_t verify_anc_mask,
                              const int32_t* verify_node_pos,
                              float* out_logits,
                              bool compute_logits);
    bool commit_verify_path_vulkan(const int32_t* accept_nodes,
                                   int32_t n_accept,
                                   int32_t start_pos);
    void reset_vulkan_kv();
    bool init_mtp_from_archive(std::string* err);
    void destroy_mtp();
    bool init_mtp_gpu_resources();
    void reset_mtp_state();
    bool mtp_step_cpu(int32_t pos, int32_t tok_id, const float* prev_h, float* out_h, bool emit_logits, int32_t* out_tok);
    bool mtp_step_vulkan(int32_t pos, int32_t tok_id, const float* prev_h, float* out_h, bool emit_logits, int32_t* out_tok);
    bool mtp_step_metal(int32_t pos, int32_t tok_id, const float* prev_h, float* out_h, bool emit_logits, int32_t* out_tok);
    bool mtp_assistant_step_cpu(int32_t q_pos, int32_t tok_id, const float* prev_h, float* out_h, int32_t* out_tok);
    bool mtp_assistant_step_vulkan(int32_t q_pos, int32_t tok_id, const float* prev_h, float* out_h, int32_t* out_tok);
    bool mtp_assistant_step_metal(int32_t q_pos, int32_t tok_id, const float* prev_h, float* out_h, int32_t* out_tok);
    bool mtp_assistant_draft_chain_metal(int32_t q_pos, int32_t anchor_tok, const float* prev_h, int32_t n_draft, int32_t* out_preds);
    bool mtp_step_dispatch(int32_t pos, int32_t tok_id, const float* prev_h, float* out_h, bool emit_logits, int32_t* out_tok);

    Gemma4LoadOptions            opts_{};
    Gemma4Weights                weights_{};
    Gemma4MtpState               mtp_{};
    std::unique_ptr<Gemma4MtpDrafter> mtp_drafter_;
    Qwen4Tokenizer               tokenizer_{};
    PleEngramEngine              ple_{};
    ExpertMemoryManager          expert_mem_{};
    ISpeculativeDrafter*         drafter_         = nullptr;
    GrammarConstraint*           grammar_         = nullptr;
    uint64_t                     grammar_state_   = GrammarConstraint::kInvalidState;
    std::vector<Gemma4LayerKvState> kv_states_;

    // Preallocated host scratch buffers (zero heap allocation on hot decode path)
    std::vector<float> x_;
    std::vector<float> x0_;
    std::vector<float> ple_all_;
    std::vector<float> ple_tok_scratch_;
    std::vector<float> attn_in_;
    std::vector<float> q_buf_;
    std::vector<float> k_buf_;
    std::vector<float> v_buf_;
    std::vector<float> attn_out_;
    std::vector<float> attn_proj_;
    std::vector<float> attn_res_;
    std::vector<float> head_scores_;
    std::vector<float> ffn_in_;
    std::vector<float> ffn_gate_;
    std::vector<float> ffn_up_;
    std::vector<float> ffn_act_;
    std::vector<float> ffn_out_;
    std::vector<float> moe_in_;
    std::vector<float> router_in_;
    std::vector<float> router_logits_;
    std::vector<float> moe_out_;
    std::vector<float> ffn_combined_;
    std::vector<float> out_norm_;
    std::vector<float> logits_buf_;
    std::vector<float>   dequant_tmp_;
    std::vector<float>   rope_cos_;
    std::vector<float>   rope_sin_;
    std::vector<float>   router_probs_;
    std::vector<int32_t> router_idx_;
    std::vector<uint32_t> moe_topk_ids_;
    std::vector<float>    moe_topk_wts_;
    std::vector<uint32_t> moe_slice_ids_;
    std::vector<uint32_t> moe_resolved_slots_;
    std::vector<uint32_t> moe_miss_indices_;
    std::vector<uint32_t> moe_miss_expert_indices_;
    std::vector<const uint8_t*> moe_miss_ptrs_;
    std::vector<size_t>   moe_miss_bytes_;
    std::vector<float>    moe_sg_;
    std::vector<float>    moe_su_;
    std::vector<float>    moe_fb_sg_;
    std::vector<float>    moe_fb_su_;
    std::vector<float>    moe_fb_tmp_;
    std::vector<uint8_t>  moe_scr_g_;
    std::vector<uint8_t>  moe_scr_u_;
    std::vector<uint8_t>  moe_scr_d_;
    std::vector<uint8_t>  expert_slice_scratch_;

    // Verify state
    DraftTree last_verify_tree_{};
    int32_t   last_verify_start_pos_ = 0;
    bool      has_last_verify_       = false;
    bool      last_step_committed_tree_ = false;
    int32_t   last_step_logit_rows_[DraftTree::kMaxNodes]{};

    // Optional Vulkan compute pipelines & staging (when STRIX_HAS_VULKAN == 1)
    struct LayerGpuBdAs {
        uint64_t attn_norm          = 0;
        uint64_t attn_q_norm        = 0;
        uint64_t attn_k_norm        = 0;
        uint64_t attn_post_norm     = 0;
        uint64_t ffn_norm           = 0;
        uint64_t ffn_post_norm_1    = 0;
        uint64_t ffn_pre_norm_2     = 0;
        uint64_t ffn_gate_inp       = 0;
        uint64_t ffn_gate_inp_bias  = 0;
        uint64_t ffn_gate_inp_scale = 0;
        uint64_t ffn_post_norm_2     = 0;
        uint64_t ffn_post_norm       = 0;
        uint64_t ple_post_norm       = 0;
        uint64_t ffn_down_exps_scale = 0;
        uint64_t strixe2_experts_bda = 0;
        uint64_t strixe2_exp_stride  = 0;
        uint64_t flatquant_pl_bda    = 0;
        uint64_t flatquant_pr_bda    = 0;
        uint32_t flatquant_kron_m    = 0;
        uint32_t flatquant_kron_n    = 0;
        bool     strixe2_flatquant_absorbed = false;
        bool     vk_htq2_moe         = false;
        bool     vk_direct_moe       = false;
    };

    struct Strixe2LayerPlan {
        std::string           file_path;
        uint64_t              payload_offset     = 0;
        uint32_t              expert_stride      = 0;
        bool                  flatquant_absorbed = false;
        std::vector<uint32_t> cold_expert_ids;
        bool                  valid              = false;
    };
    bool load_strixe2_and_flatquant_plans(const Gemma4LoadOptions& opts, std::string* err);
    std::vector<Strixe2LayerPlan> strixe2_plans_;
    FlatQuantFactorSet            flatquant_factors_{};
    bool                          strixe2_all_layers_ready_ = false;

    VkRuntime         rt_{};
    VkMegaArena       vk_weight_arena_{};
    VkMegaArena       vk_scratch_arena_{};
    VkMegaArena       vk_host_arena_{};
#if STRIX_HAS_VULKAN
    VkCommandBuffer   vk_cb_            = VK_NULL_HANDLE;
#endif
    VkComputePipeline p_geglu_{};
    VkComputePipeline p_ple_direct_{};
    VkComputePipeline p_gemma4_attn_{};
    VkComputePipeline p_gemma4_attn_f32_{};
    VkComputePipeline p_gemma4_attn_lean_{};
    VkComputePipeline p_gemma4_attn_lean_256_{};
    VkComputePipeline p_gemma4_attn_reduce_{};
    VkComputePipeline p_gemma4_attn_flash_256_{};
    VkComputePipeline p_gemma4_attn_flash_512_{};
    VkComputePipeline p_gemma4_attn_flash_wmma_256_{};
    VkComputePipeline p_gemma4_attn_flash_wmma_512_{};
    VkComputePipeline p_xattn_cast_{};
    VkComputePipeline p_xattn_score_{};
    VkComputePipeline p_xattn_topk_{};
    VkComputePipeline p_xattn_wmma_{};
    VkComputePipeline p_xattn_sparse_{};
    VkComputePipeline p_gemma4_tq3_pack_{};
    VkComputePipeline p_gemma4_ops_{};
    VkComputePipeline p_quantize_q8_1_{};
    VkComputePipeline p_argmax_{};
    VkComputePipeline p_gemma4_moe_q4_0_{};
    VkComputePipeline p_gemma4_moe_q4_0_grp_{};
    VkComputePipeline p_gemma4_moe_q4_0_grp_dp4a_{};
    VkComputePipeline p_gemma4_moe_q4_0_wmma_{};
    VkComputePipeline p_gemma4_moe_htq2_grp_{};
    VkComputePipeline p_gemma4_moe_htq2_grp_dp4a_{};
    VkComputePipeline p_flatquant_kronecker_{};
    VkComputePipeline p_gemm_wmma_f32_{};
    VkComputePipeline p_gemm_wmma_f16_{};
    VkComputePipeline p_gemm_wmma_bf16_{};
    VkComputePipeline p_gemm_wmma_q3_k_{};
    VkComputePipeline p_gemm_wmma_q4_0_{};
    VkComputePipeline p_gemm_wmma_q4_k_{};
    VkComputePipeline p_gemm_wmma_q5_k_{};
    VkComputePipeline p_gemm_wmma_q6_k_{};
    VkComputePipeline p_gemm_wmma_q8_0_{};
    VkComputePipeline p_gemv_f32_{};
    VkComputePipeline p_gemv_f16_{};
    VkComputePipeline p_gemv_bf16_{};
    VkComputePipeline p_gemv_q3_k_{};
    VkComputePipeline p_gemv_q4_0_{};
    VkComputePipeline p_gemv_q4_k_{};
    VkComputePipeline p_gemv_q5_1_{};
    VkComputePipeline p_gemv_q5_k_{};
    VkComputePipeline p_gemv_q6_k_{};
    VkComputePipeline p_gemv_q8_0_{};
    VkComputePipeline p_gemv_f32_b8_{};
    VkComputePipeline p_gemv_f16_b8_{};
    VkComputePipeline p_gemv_bf16_b8_{};
    VkComputePipeline p_gemv_q3_k_b8_{};
    VkComputePipeline p_gemv_q4_0_b4_{};
    VkComputePipeline p_gemv_q4_0_b8_{};
    VkComputePipeline p_gemv_q4_0_dp4a_b1_{};
    VkComputePipeline p_gemv_q4_0_dp4a_b4_{};
    VkComputePipeline p_gemv_q4_0_dp4a_b8_{};
    VkComputePipeline p_gemv_q6_k_b4_{};
    VkComputePipeline p_gemv_q4_k_b8_{};
    VkComputePipeline p_gemv_q5_1_b8_{};
    VkComputePipeline p_gemv_q5_k_b8_{};
    VkComputePipeline p_gemv_q6_k_b8_{};
    VkComputePipeline p_gemv_q8_0_b8_{};
    VkBufferRef       vk_ple_staging_{};
    VkBufferRef       vk_ple_tok_staging_host_{};
    VkBufferRef       vk_ple_tok_staging_{};
    VkBufferRef       vk_x_host_{};
    VkBufferRef       vk_logits_host_{};
    VkBufferRef       vk_argmax_id_host_{};
    VkBufferRef       vk_argmax_val_host_{};
    VkBufferRef       vk_node_pos_host_{};
    VkBufferRef       vk_tree_mask_host_{};
    VkBufferRef       vk_causal_mask_host_{};
    VkBufferRef       vk_accept_nodes_host_{};
    VkBufferRef       vk_topk_ids_host_{};
    VkBufferRef       vk_topk_wts_host_{};
    VkBufferRef       vk_moe_in_host_{};
    VkBufferRef       vk_moe_out_host_{};
    VkBufferRef       vk_x_{};
    VkBufferRef       vk_attn_in_{};
    VkBufferRef       vk_q_{};
    VkBufferRef       vk_k_{};
    VkBufferRef       vk_v_{};
    VkBufferRef       vk_attn_out_{};
    VkBufferRef       vk_attn_proj_{};
    VkBufferRef       vk_attn_res_{};
    VkBufferRef       vk_ffn_in_{};
    VkBufferRef       vk_ffn_gate_{};
    VkBufferRef       vk_ffn_up_{};
    VkBufferRef       vk_ffn_act_{};
    VkBufferRef       vk_ffn_out_{};
    VkBufferRef       vk_moe_in_{};
    VkBufferRef       vk_router_in_{};
    VkBufferRef       vk_router_logits_{};
    VkBufferRef       vk_router_probs_{};
    VkBufferRef       vk_moe_exp_counts_{};
    VkBufferRef       vk_moe_exp_slots_{};
    VkBufferRef       vk_moe_active_meta_{};
    VkBufferRef       vk_q8_xq_{};
    VkBufferRef       vk_q8_xds_{};
    VkBufferRef       vk_moe_htq2_x_{};
    size_t            vk_q8_max_elems_ = 0;
    VkBufferRef       vk_moe_sg_{};
    VkBufferRef       vk_moe_su_{};
    VkBufferRef       vk_moe_act_{};
    VkBufferRef       vk_moe_exp_out_{};
    VkBufferRef       vk_moe_out_{};
    VkBufferRef       vk_moe_batch_in_{};
    VkBufferRef       vk_ffn_combined_{};
    VkBufferRef       vk_ple_gate_{};
    VkBufferRef       vk_ple_proj_{};
    VkBufferRef       vk_out_norm_{};
    VkBufferRef       vk_logits_{};
    VkBufferRef       vk_lean_o_{};
    VkBufferRef       vk_lean_ml_{};
    VkBufferRef       vk_q_fp16_{};
    VkBufferRef       vk_xattn_scores_buf_{};
    VkBufferRef       vk_xattn_keep_buf_{};
    uint64_t          vk_output_norm_bda_ = 0;
    uint64_t          vk_rope_freqs_bda_  = 0;
    uint64_t          vk_ple_model_proj_bda_ = 0;
    uint64_t          vk_ple_proj_norm_bda_  = 0;
    std::vector<LayerGpuBdAs> vk_layer_bdas_;
    VkFence           vk_moe_fence_      = VK_NULL_HANDLE;
    std::string       model_path_;
    std::string       auto_profile_save_path_;
    bool              vk_active_         = false;
    bool              vk_all_moe_direct_ = false;
    bool              vk_all_moe_htq2_   = false;
    bool              vk_shaders_ready_  = false;
    bool              vk_lean_attn_active_ = false;
    bool              vk_ple_gpu_proj_   = false;
    bool              vk_use_q4_dp4a_    = false;
    int32_t           vk_max_batch_      = kVkMaxBatch;
    float             vk_xattn_keep_     = 0.0f;
    uint32_t          vk_xattn_stride_   = 16u;
    uint32_t          vk_xattn_hd_       = 0u;
    uint32_t          vk_xattn_max_n_blk_ = 0u;
    bool              vk_xattn_ready_    = false;
    uint64_t          vk_xattn_dispatches_ = 0u;
    bool              vk_tq3_key_centering_ = false;

    void dispatch_gemma4_attn_vk(uint64_t q_bda,
                                 uint64_t k_cache_bda,
                                 uint64_t v_cache_bda,
                                 uint64_t k_verify_bda,
                                 uint64_t v_verify_bda,
                                 uint64_t out_bda,
                                 uint64_t tree_mask_bda,
                                 uint64_t node_pos_bda,
                                 uint32_t n_heads,
                                 uint32_t n_kv_heads,
                                 uint32_t head_dim,
                                 uint32_t base_pos,
                                 uint32_t batch,
                                 uint32_t sliding_window,
                                 uint32_t flags,
                                 float    attn_scale,
                                 float    softcap,
                                 uint32_t verify_node_idx = 0u,
                                 uint64_t k_mean_bda = 0ULL);

    bool init_metal_resources(const Gemma4LoadOptions& opts);
    void destroy_metal_resources();
    bool forward_batch_metal(const int32_t* token_ids,
                             const float* input_embeds,
                             int32_t batch,
                             int32_t base_pos,
                             bool is_tree_verify,
                             const uint32_t* anc_masks,
                             const int32_t* node_pos,
                             float* out_logits,
                             bool compute_logits,
                             bool logits_all_tokens);
    bool commit_verify_path_metal(const int32_t* accept_nodes,
                                  int32_t n_accept,
                                  int32_t start_pos);
    void reset_metal_kv();

#if STRIX_HAS_METAL
    struct LayerMtlBufs {
        MetalBufferRef attn_norm{};
        MetalBufferRef attn_q_norm{};
        MetalBufferRef attn_k_norm{};
        MetalBufferRef attn_post_norm{};
        MetalBufferRef ffn_norm{};
        MetalBufferRef ffn_post_norm_1{};
        MetalBufferRef ffn_pre_norm_2{};
        MetalBufferRef ffn_gate_inp{};
        MetalBufferRef ffn_gate_inp_bias{};
        MetalBufferRef ffn_gate_inp_scale{};
        MetalBufferRef ffn_post_norm_2{};
        MetalBufferRef ffn_post_norm{};
        MetalBufferRef attn_q{};
        MetalBufferRef attn_k{};
        MetalBufferRef attn_v{};
        MetalBufferRef attn_output{};
        MetalBufferRef ffn_gate{};
        MetalBufferRef ffn_up{};
        MetalBufferRef ffn_down{};
        MetalBufferRef ple_inp_gate{};
        MetalBufferRef ple_proj{};
        MetalBufferRef ple_post_norm{};
        MetalBufferRef ffn_gate_up_exps{};
        MetalBufferRef ffn_gate_exps{};
        MetalBufferRef ffn_up_exps{};
        MetalBufferRef ffn_down_exps{};
        MetalBufferRef ffn_down_exps_scale{};
        MetalBufferRef mtl_strixe2_experts{};
        MetalBufferRef mtl_fq_pl{};
        MetalBufferRef mtl_fq_pr{};
        uint64_t       strixe2_exp_stride         = 0;
        uint32_t       flatquant_kron_m           = 0;
        uint32_t       flatquant_kron_n           = 0;
        bool           strixe2_flatquant_absorbed = false;
        bool           mtl_htq2_moe               = false;
        bool           mtl_direct_moe             = false;
    };
    bool dispatch_gemv_mtl(void* enc,
                           void* cmd_buf,
                           GgmlType type,
                           const MetalBufferRef& w_buf,
                           const MetalBufferRef& x_buf,
                           size_t x_off,
                           const MetalBufferRef& y_buf,
                           size_t y_off,
                           int32_t k,
                           int32_t n,
                           uint32_t flags = 0u,
                           int32_t batch = 1,
                           size_t w_off = 0);
    bool dispatch_moe_gemv_mtl(void* enc,
                               void* cmd_buf,
                               GgmlType type,
                               const MetalBufferRef& w_buf,
                               const MetalBufferRef& x_buf,
                               const MetalBufferRef& topk_ids_buf,
                               const MetalBufferRef& y_buf,
                               int32_t k,
                               int32_t n,
                               int32_t batch,
                               int32_t top_k,
                               int32_t n_experts,
                               size_t exp_stride_bytes,
                               bool x_per_slot);

    struct MtlExpertSlot {
        uint64_t       key             = UINT64_MAX;
        uint64_t       last_used       = 0;
        double         freq            = 0.0;
        uint32_t       layer_idx       = 0;
        uint32_t       pin_count       = 0;
        uint64_t       quant_tag       = 0; // ExpertSlabQuantTag (NativeGguf=0, Strixe2Htq2=1)
        bool           fate_prefetched = false;
        MetalBufferRef buf{};
    };
    struct MtlExpertSlab {
        MetalBufferRef buf{};
        size_t         used = 0;
    };
    struct MtlMissEntry {
        double   count     = 0.0;
        uint64_t last_step = 0;
    };
    bool init_metal_expert_pool(const Gemma4LoadOptions& opts);
    void destroy_metal_expert_pool();
    double compute_mtl_slot_eviction_score(const MtlExpertSlot& slot, uint64_t now) const noexcept;
    const MetalBufferRef* acquire_metal_expert_slot(uint32_t layer_idx, uint32_t slice_id,
                                                    const uint8_t* src_ptr, size_t byte_size,
                                                    size_t* out_offset,
                                                    uint32_t* out_slot_idx = nullptr,
                                                    uint64_t quant_tag = 0);
    bool fate_prefetch_metal_expert_slot(uint32_t layer_idx, uint32_t slice_id,
                                         const uint8_t* src_ptr, size_t byte_size,
                                         uint64_t quant_tag = 0);
    void release_metal_expert_pins(const std::vector<uint32_t>& slot_indices) noexcept;

    std::vector<MtlExpertSlab> mtl_exp_slabs_;
    std::vector<MtlExpertSlot> mtl_exp_slots_;
    std::vector<uint32_t>      mtl_exp_free_;
    std::unordered_map<uint64_t, uint32_t>     mtl_exp_slot_map_;
    std::unordered_map<uint64_t, MtlMissEntry> mtl_exp_miss_tracker_;
    MtlExpertPoolTelemetry     mtl_exp_telemetry_{};
    size_t                     mtl_exp_slot_bytes_         = 0;
    uint64_t                   mtl_exp_clock_              = 0;
    double                     mtl_exp_lfu_tau_            = 64.0;
    double                     mtl_exp_shallow_bias_       = 0.35;
    uint32_t                   mtl_exp_admission_min_hits_ = 1;
    MetalBufferRef             mtl_moe_batch_in_{};
    std::vector<MetalBufferRef> mtl_mmap_files_;

    MetalRuntime         mtl_{};
    MetalMegaArena       mtl_weight_arena_{};
    MetalMegaArena       mtl_scratch_arena_{};
    MetalComputePipeline mp_geglu_{};
    MetalComputePipeline mp_ple_direct_{};
    MetalComputePipeline mp_gemma4_attn_{};
    MetalComputePipeline mp_gemma4_flash_attn_{};
    MetalComputePipeline mp_gemma4_flash_attn_d64_{};
    MetalComputePipeline mp_gemma4_flash_attn_d128_{};
    MetalComputePipeline mp_gemma4_flash_attn_d256_{};
    MetalComputePipeline mp_gemma4_flash_attn_d512_{};
    MetalComputePipeline mp_lean_attn_streamk_{};
    MetalComputePipeline mp_lean_attn_merge_{};
    MetalComputePipeline mp_tq_kv_encode_{};
    MetalComputePipeline mp_tq_kv_commit_{};
    MetalComputePipeline mp_tq_attn_streamk_{};
    MetalComputePipeline mp_tq_q_rotate_{};
    MetalComputePipeline mp_tq_kv_decode_half_{};
    MetalComputePipeline mp_tq_o_unrotate_{};
    MetalComputePipeline mp_tq_flash_attn_d64_{};
    MetalComputePipeline mp_tq_flash_attn_d128_{};
    MetalComputePipeline mp_tq_flash_attn_d256_{};
    MetalComputePipeline mp_tq_flash_attn_d512_{};
    MetalComputePipeline mp_k8v3_kv_encode_{};
    MetalComputePipeline mp_k8v3_kv_commit_{};
    MetalComputePipeline mp_k8v3_attn_streamk_{};
    MetalComputePipeline mp_k8v3_kv_decode_half_{};
    MetalComputePipeline mp_k8v3_flash_attn_d64_{};
    MetalComputePipeline mp_k8v3_flash_attn_d128_{};
    MetalComputePipeline mp_k8v3_flash_attn_d256_{};
    MetalComputePipeline mp_k8v3_flash_attn_d512_{};
    MetalBufferRef       mtl_tq_q_rot_{};
    MetalBufferRef       mtl_tq_q_qjl_{};
    MetalBufferRef       mtl_tq_k_mse_{};
    MetalBufferRef       mtl_tq_k_qjl_{};
    MetalBufferRef       mtl_tq_v_rot_{};
    MetalBufferRef       mtl_tq_m_{};
    MetalBufferRef       mtl_tq_l_{};
    MetalBufferRef       mtl_tq_o_{};
    uint32_t             mtl_tq_dec_elems_ = 0;
    MetalComputePipeline mp_gemma4_ops_{};
    MetalComputePipeline mp_gemv_f32_{};
    MetalComputePipeline mp_gemv_f16_{};
    MetalComputePipeline mp_gemv_f16_persist_{};
    MetalComputePipeline mp_mtp_pack_next_xh_{};
    MetalComputePipeline mp_gemm_f16_64x64_{};
    MetalComputePipeline mp_gemv_bf16_{};
    MetalComputePipeline mp_gemv_q4_0_{};
    MetalComputePipeline mp_gemm_q4_0_{};
    MetalComputePipeline mp_gemm_q4_0_16x64_{};
    MetalComputePipeline mp_gemm_q4_0_32x64_{};
    MetalComputePipeline mp_gemm_q4_0_64x64_{};
    MetalComputePipeline mp_gemm_q4_0_128x64_{};
    MetalComputePipeline mp_cast_f32_to_f16_{};
    MetalComputePipeline mp_gemm_q4_0_16x64_h_{};
    MetalComputePipeline mp_gemm_q4_0_32x64_h_{};
    MetalComputePipeline mp_gemm_q4_0_64x64_h_{};
    MetalComputePipeline mp_gemm_q4_0_128x64_h_{};
    MetalBufferRef       mtl_gemm_xh_{};
    MetalComputePipeline mp_gemv_q4_k_{};
    MetalComputePipeline mp_gemv_q5_1_{};
    MetalComputePipeline mp_gemv_q5_k_{};
    MetalComputePipeline mp_gemv_q6_k_{};
    MetalComputePipeline mp_gemv_q8_0_{};
    MetalComputePipeline mp_moe_combine_{};
    MetalComputePipeline mp_moe_group_{};
    MetalComputePipeline mp_moe_group_budgeted_{};
    MetalComputePipeline mp_moe_f32_{};
    MetalComputePipeline mp_moe_bf16_{};
    MetalComputePipeline mp_moe_q4_0_{};
    MetalComputePipeline mp_moe_q4_0_grouped_{};
    MetalComputePipeline mp_moe_q4_0_gemm_grouped_{};
    MetalComputePipeline mp_moe_q4_k_{};
    MetalComputePipeline mp_moe_q5_1_{};
    MetalComputePipeline mp_moe_q5_k_{};
    MetalComputePipeline mp_moe_q6_k_{};
    MetalComputePipeline mp_moe_q8_0_{};
    MetalComputePipeline mp_flatquant_kronecker_{};
    MetalComputePipeline mp_wht64_{};
    MetalComputePipeline mp_strixe2_htq2_gemv_{};
    MetalComputePipeline mp_strixe2_htq2_moe_swiglu_{};
    MetalComputePipeline mp_strixe2_htq2_moe_down_{};
    MetalComputePipeline mp_strixe2_htq2_gemma4_geglu_{};
    MetalComputePipeline mp_strixe2_htq2_gemma4_down_{};
    MetalBufferRef       mtl_output_norm_{};
    MetalBufferRef       mtl_rope_freqs_{};
    MetalBufferRef       mtl_output_weight_{};
    MetalBufferRef       mtl_tok_embd_{};
    MetalBufferRef       mtl_ple_model_proj_{};
    MetalBufferRef       mtl_ple_proj_norm_{};
    MetalBufferRef       mtl_ple_tok_staging_{};
    MetalBufferRef       mtl_ple_staging_{};
    GgmlType             mtl_ple_model_proj_type_ = GgmlType::F16;
    Gemma4TensorView     mtl_ple_tok_embd_{};
    float                mtl_ple_tok_embd_scale_  = 1.0f;
    MetalBufferRef       mtl_x_{};
    MetalBufferRef       mtl_attn_in_{};
    MetalBufferRef       mtl_q_{};
    MetalBufferRef       mtl_k_{};
    MetalBufferRef       mtl_v_{};
    MetalBufferRef       mtl_attn_out_{};
    MetalBufferRef       mtl_attn_proj_{};
    MetalBufferRef       mtl_attn_res_{};
    MetalBufferRef       mtl_ffn_in_{};
    MetalBufferRef       mtl_ffn_gate_{};
    MetalBufferRef       mtl_ffn_up_{};
    MetalBufferRef       mtl_ffn_act_{};
    MetalBufferRef       mtl_ffn_out_{};
    MetalBufferRef       mtl_moe_in_{};
    MetalBufferRef       mtl_router_in_{};
    MetalBufferRef       mtl_router_logits_{};
    MetalBufferRef       mtl_router_probs_{};
    MetalBufferRef       mtl_topk_ids_{};
    MetalBufferRef       mtl_topk_wts_{};
    MetalBufferRef       mtl_moe_exp_counts_{};
    MetalBufferRef       mtl_moe_exp_slots_{};
    MetalBufferRef       mtl_moe_htq2_x_{};
    MetalBufferRef       mtl_moe_sg_{};
    MetalBufferRef       mtl_moe_su_{};
    MetalBufferRef       mtl_moe_gu_{};
    MetalBufferRef       mtl_moe_act_{};
    MetalBufferRef       mtl_moe_exp_out_{};
    MetalBufferRef       mtl_moe_out_{};
    MetalBufferRef       mtl_ffn_combined_{};
    MetalBufferRef       mtl_ple_gate_{};
    MetalBufferRef       mtl_ple_proj_{};
    MetalBufferRef       mtl_out_norm_{};
    MetalBufferRef       mtl_logits_{};
    MetalBufferRef       mtl_node_pos_{};
    MetalBufferRef       mtl_tree_mask_{};
    MetalBufferRef       mtl_causal_mask_{};
    MetalBufferRef       mtl_accept_nodes_{};
    MetalBufferRef       mtl_lean_partial_m_{};
    MetalBufferRef       mtl_lean_partial_l_{};
    MetalBufferRef       mtl_lean_partial_o_{};
    MetalBufferRef       mtl_lean_task_counts_{};
    std::vector<LayerMtlBufs> mtl_layer_bufs_;
#endif
    bool              mtl_active_         = false;
    bool              mtl_all_moe_direct_ = false;
    bool              mtl_all_moe_htq2_   = false;
    bool              mtl_kv_fp16_        = false;
    bool              mtl_kv_tq3_         = false;
    bool              mtl_kv_k8v3_        = false;

    int32_t  cur_pos_     = 0;
    uint64_t rng_state_   = 0x9E3779B97F4A7C15ULL;
    bool     initialized_ = false;
};

} // namespace strix
