#pragma once

#include "strix/gguf.h"
#include "strix/qwen4_model.h"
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
// Nemotron-H / Nemotron-H-MoE Hybrid Architecture
// (NVIDIA Nemotron-Labs Cascade-3-30B-A3B: 23 Mamba-2 + 23 ReLU^2 MoE + 6 NoPE Attention)
// ============================================================================

enum class NemotronHLayerKind : uint8_t {
    Mamba2    = 0,
    MoeFfn    = 1,
    DenseFfn  = 2,
    Attention = 3,
};

struct NemotronHConfig {
    std::string arch_name = "nemotron_h_moe";
    std::string model_name;

    int32_t n_layers       = 0;
    int32_t d_model        = 0;
    int32_t vocab_size     = 0;
    int32_t context_length = 1048576;
    float   rms_eps        = 1e-5f;

    // Attention (NoPE GQA)
    int32_t n_heads        = 0;
    int32_t head_dim       = 128;
    std::vector<int32_t> n_kv_heads_per_layer;
    std::vector<int32_t> ffn_len_per_layer;

    // Mamba-2 SSM
    int32_t ssm_d_conv     = 4;
    int32_t ssm_d_state    = 128;
    int32_t ssm_n_group    = 8;
    int32_t ssm_d_inner    = 4096;
    int32_t ssm_n_head     = 64; // ssm.time_step_rank

    // MoE FFN (Sigmoid + exp_probs_b bias + top-K renorm * scale, ReLU^2 activation, + shared expert)
    int32_t n_experts            = 0;
    int32_t n_experts_used       = 0;
    int32_t moe_ffn              = 0;
    int32_t shared_ffn           = 0;
    bool    expert_weights_norm  = true;
    float   expert_weights_scale = 1.0f;

    // Derived layer classification
    std::vector<NemotronHLayerKind> layer_kind;
    std::vector<int32_t>            mamba_slot; // -1 if not Mamba-2
    std::vector<int32_t>            attn_slot;  // -1 if not Attention
    int32_t n_mamba_layers = 0;
    int32_t n_moe_layers   = 0;
    int32_t n_dense_layers = 0;
    int32_t n_attn_layers  = 0;

    // Runtime sizing
    int32_t max_seq_len = 8192;
    int32_t max_batch   = 128;
    bool    kv_int8     = false;

    int32_t ssm_head_dim() const noexcept { return ssm_n_head > 0 ? (ssm_d_inner / ssm_n_head) : 0; }
    int32_t ssm_conv_dim() const noexcept { return ssm_d_inner + 2 * ssm_n_group * ssm_d_state; }
    int32_t ssm_in_proj_dim() const noexcept { return 2 * ssm_d_inner + 2 * ssm_n_group * ssm_d_state + ssm_n_head; }
    int32_t attn_kv_heads() const noexcept {
        for (int32_t h : n_kv_heads_per_layer) {
            if (h > 0) return h;
        }
        return 0;
    }

    static bool from_archive(const GgufArchive& archive,
                             int32_t max_seq_len,
                             int32_t max_batch,
                             bool kv_int8,
                             NemotronHConfig& out_cfg,
                             std::string* err = nullptr);
};

// Pure helpers (unit-testable without Vulkan ICD)
void dequant_q5_0_row(const uint8_t* src, int32_t dim, float* dst) noexcept;
void nemotron_h_router_topk_cpu(const float* logits,
                                const float* bias,
                                int32_t n_experts,
                                int32_t top_k,
                                bool norm_weights,
                                float w_scale,
                                uint32_t* out_ids,
                                float* out_weights) noexcept;

struct NemotronHLoadOptions {
    int         device_ordinal     = 0;
    int32_t     max_seq_len        = 16384;
    int32_t     max_batch          = 64;
    bool        use_int8_kv        = false;
    bool        enable_speculative = false; // lossless prompt-lookup speculative decode via Mamba-2 rollback
    std::string shader_dir;
};

class NemotronHRunner {
public:
    static constexpr int32_t kVerifyMaxTokens = 16;

    struct SpeculativeStats {
        int32_t verify_batches  = 0;
        int32_t drafted_tokens  = 0;
        int32_t accepted_tokens = 0;
        int32_t rollbacks       = 0;
    };

    NemotronHRunner() = default;
    ~NemotronHRunner();

    NemotronHRunner(const NemotronHRunner&) = delete;
    NemotronHRunner& operator=(const NemotronHRunner&) = delete;

    bool init(const NemotronHLoadOptions& opts,
              const std::string& gguf_path,
              std::string* err = nullptr);
    void destroy();
    void reset();

    bool prefill(const int32_t* tokens, int32_t n_tokens, int32_t start_pos,
                 float* out_logits = nullptr, bool compute_logits = true);

    int32_t forward_single(int32_t token_id, int32_t pos, float* out_logits = nullptr);

    // Mamba-2 chunk-parallel state-rollback speculative verification:
    // Evaluates draft_tokens[0..n_draft-1] at [start_pos .. start_pos+n_draft-1] WITHOUT mutating
    // persistent Mamba-2 conv_state/ssm_state. Writes per-step greedy argmax into out_argmax[0..n_draft-1]
    // (and optional [n_draft, vocab_size] logits into out_logits_all).
    // Follow with commit_verify_prefix(n_accept) for n_accept in [0..n_draft] or rollback_verify().
    bool supports_mamba_rollback() const noexcept;
    bool forward_verify_chain(const int32_t* draft_tokens,
                              int32_t n_draft,
                              int32_t start_pos,
                              int32_t* out_argmax,
                              float* out_logits_all = nullptr);
    bool commit_verify_prefix(int32_t n_accept);
    void rollback_verify() noexcept;

    void set_speculative_enabled(bool enable) noexcept { speculative_enabled_ = enable; }
    bool speculative_enabled() const noexcept { return speculative_enabled_; }
    const SpeculativeStats& last_speculative_stats() const noexcept { return spec_stats_; }

    int32_t generate(const int32_t* prompt_tokens,
                     int32_t n_prompt,
                     const strix_gen_params_t& gen,
                     strix_token_cb_t callback,
                     void* user_data,
                     strix_metrics_t* out_metrics = nullptr);

    const NemotronHConfig& config() const { return cfg_; }
    const Qwen4Tokenizer&  tokenizer() const { return tokenizer_; }
    int32_t                current_pos() const { return cur_pos_; }
    bool                   has_metal() const noexcept { return mtl_active_; }
    const char*            execution_backend() const noexcept { return mtl_active_ ? "Metal" : "Vulkan 1.4 RADV"; }
    bool                   is_device_lost() const { return mtl_active_ ? false : rt_.is_device_lost(); }

private:
    struct LayerWeights {
        int32_t            layer_idx  = 0;
        NemotronHLayerKind kind       = NemotronHLayerKind::Mamba2;
        int32_t            mamba_slot = -1;
        int32_t            attn_slot  = -1;

        TensorRef attn_norm;

        // Mamba-2
        TensorRef ssm_in;
        TensorRef ssm_out;
        TensorRef ssm_conv1d_w;
        TensorRef ssm_conv1d_b;
        TensorRef ssm_a;
        TensorRef ssm_d;
        TensorRef ssm_dt_b;
        TensorRef ssm_norm;

        // MoE / Dense FFN
        TensorRef ffn_gate_inp;
        TensorRef exp_probs_b;
        TensorRef ffn_up_exps;
        TensorRef ffn_down_exps;
        uint64_t  up_exp_stride   = 0;
        uint64_t  down_exp_stride = 0;
        TensorRef ffn_up_shexp;
        TensorRef ffn_down_shexp;
        TensorRef ffn_up_dense;
        TensorRef ffn_down_dense;

        // Attention (NoPE GQA)
        TensorRef attn_q;
        TensorRef attn_k;
        TensorRef attn_v;
        TensorRef attn_output;
    };

    struct Pipelines {
        VkComputePipeline quantize_q8_1;
        VkComputePipeline argmax;

        // [0]=B1, [1]=B3/B4, [2]=B8
        VkComputePipeline gemv_q5_0_fp32[3];
        VkComputePipeline gemv_q5_0_dp4a[3];
        VkComputePipeline gemv_q8_0_fp32[3];
        VkComputePipeline gemv_q8_0_dp4a[3];
        VkComputePipeline gemv_q4_k_dp4a[3];
        VkComputePipeline gemv_q5_k_dp4a[3];
        VkComputePipeline gemv_q6_k_dp4a[3];
        VkComputePipeline gemv_bf16[3];
        VkComputePipeline gemv_f32[3];

        VkComputePipeline gemm_wmma_q5_0;
        VkComputePipeline gemm_wmma_q8_0;
        VkComputePipeline gemm_wmma_q4_k;
        VkComputePipeline gemm_wmma_q5_k;
        VkComputePipeline gemm_wmma_q6_k;

        VkComputePipeline mamba_conv1d;
        VkComputePipeline mamba_ssm_scan;
        VkComputePipeline mamba_group_norm;
        VkComputePipeline mamba_conv1d_verify;
        VkComputePipeline mamba_ssm_scan_verify;
        VkComputePipeline mamba_commit_conv;
        VkComputePipeline mamba_commit_ssm;

        VkComputePipeline moe_router;
        VkComputePipeline moe_up_q5_0_fp32;
        VkComputePipeline moe_up_q5_0_dp4a;
        VkComputePipeline moe_down_q5_0_fp32;
        VkComputePipeline moe_down_q5_0_dp4a;
        VkComputePipeline moe_down_q8_0_fp32;
        VkComputePipeline moe_down_q8_0_dp4a;
        VkComputePipeline moe_group_sort;
        VkComputePipeline moe_up_q5_0_grp;
        VkComputePipeline moe_down_q5_0_grp;
        VkComputePipeline moe_down_q8_0_grp;
        VkComputePipeline moe_combine;

        VkComputePipeline op_rmsnorm;
        VkComputePipeline op_relu2;
        VkComputePipeline op_add;
        VkComputePipeline op_add2;
        VkComputePipeline op_kv_write;
        VkComputePipeline op_nope_attn;
    };

    struct Scratch {
        VkMegaArena state_arena;

        VkBufferRef step_ctrl;      // StepControlBlock (host-visible)
        VkBufferRef x_res;          // [max_batch, d_model] F32 (host-visible for emb write)
        VkBufferRef norm_out;       // [max_batch, d_model] F32
        VkBufferRef q8_q;           // [max_batch * max_q8_k] int8
        VkBufferRef q8_ds;          // [max_batch * max_q8_k / 32] vec2

        // Mamba-2 scratch & persistent states
        VkBufferRef zx_bc_dt;       // [max_batch, ssm_in_proj_dim] F32
        VkBufferRef conv_out;       // [max_batch, ssm_conv_dim] F32
        VkBufferRef mamba_y;        // [max_batch, ssm_d_inner] F32
        VkBufferRef proj_out;       // [max_batch, d_model] F32
        std::vector<VkBufferRef> conv_state; // [n_mamba] each [3, ssm_conv_dim] F32
        std::vector<VkBufferRef> ssm_state;  // [n_mamba] each [ssm_d_inner, ssm_d_state] F32
        // Compact per-step Mamba-2 verify transition capture (~45x smaller than K full SSM copies)
        std::vector<VkBufferRef> verify_conv_in; // [n_mamba] each [verify_max_batch, ssm_conv_dim] F32
        std::vector<VkBufferRef> verify_dA;      // [n_mamba] each [verify_max_batch, ssm_n_head] F32
        std::vector<VkBufferRef> verify_x_dt;    // [n_mamba] each [verify_max_batch, ssm_d_inner] F32
        std::vector<VkBufferRef> verify_B;       // [n_mamba] each [verify_max_batch, ssm_n_group * ssm_d_state] F32

        // MoE scratch
        VkBufferRef router_logits;  // [max_batch, n_experts] F32
        VkBufferRef topk_ids;       // [max_batch, top_k] uint32
        VkBufferRef topk_weights;   // [max_batch, top_k] F32
        VkBufferRef moe_act;        // [max_batch * top_k, moe_ffn] F32
        VkBufferRef moe_down_buf;   // [max_batch * top_k, d_model] F32 (for grouped prefill)
        VkBufferRef moe_out;        // [max_batch, d_model] F32
        VkBufferRef moe_group_exp;  // [n_experts] uint32
        VkBufferRef moe_group_start;// [n_experts] uint32
        VkBufferRef moe_group_count;// [n_experts] uint32
        VkBufferRef moe_sorted_pairs;// [max_batch * top_k] uint32
        VkBufferRef moe_sorted_toks; // [max_batch * top_k] uint32
        VkBufferRef moe_indirect_cmd;// [8] uint32 (2x VkDispatchIndirectCommand)
        VkBufferRef sh_act;         // [max_batch, shared_ffn] F32
        VkBufferRef sh_q8_q;        // [max_batch, shared_ffn] int8 (overlaps with moe_act q8)
        VkBufferRef sh_q8_ds;       // [max_batch, shared_ffn / 32] vec2
        VkBufferRef sh_out;         // [max_batch, d_model] F32

        // Attention scratch & KV cache
        VkBufferRef attn_q;         // [max_batch, n_heads * head_dim] F32
        VkBufferRef attn_k;         // [max_batch, n_kv_heads * head_dim] F32
        VkBufferRef attn_v;         // [max_batch, n_kv_heads * head_dim] F32
        VkBufferRef attn_out;       // [max_batch, n_heads * head_dim] F32
        std::vector<VkBufferRef> k_cache;  // [n_attn] FP16 or INT8
        std::vector<VkBufferRef> v_cache;  // [n_attn] FP16 or INT8
        std::vector<VkBufferRef> k_scale;  // [n_attn] F32 (only when kv_int8)
        std::vector<VkBufferRef> v_scale;  // [n_attn] F32 (only when kv_int8)

        // Output logits & argmax
        VkBufferRef logits;         // [vocab_size] F32 (host-visible)
        VkBufferRef verify_logits;  // [verify_max_batch, vocab_size] F32 (host-visible)
        VkBufferRef argmax_out;     // [verify_max_batch] uint32 (host-visible)
        VkBufferRef argmax_val;     // [verify_max_batch] F32 (host-visible)
    };

    bool init_pipelines(const std::string& shader_dir, std::string* err);
    void destroy_pipelines();
    bool alloc_scratch(std::string* err);
    bool record_single_cb(std::string* err);

    void cmd_quant_q8(VkCommandBuffer cb, uint64_t x_f32, uint64_t q_bda, uint64_t ds_bda, uint32_t k, uint32_t batch);
    void cmd_linear(VkCommandBuffer cb, const TensorRef& w,
                    uint64_t x_f32, uint64_t x_q8_q, uint64_t x_q8_ds,
                    uint64_t y_f32, uint32_t batch, bool prefer_dp4a = true, bool x_already_q8 = false);
    void cmd_record_layer(VkCommandBuffer cb, const LayerWeights& lw, uint32_t start_pos, uint32_t batch, bool use_ctrl, bool verify_mode = false);
    bool forward_verify_chain_vulkan(const int32_t* draft_tokens, int32_t n_draft, int32_t start_pos,
                                     int32_t* out_argmax, float* out_logits_all);
    bool commit_verify_prefix_vulkan(int32_t n_accept);

#if STRIX_HAS_METAL
    struct MtlTensor {
        MetalBufferRef buf{};
        GgmlType       type  = GgmlType::F32;
        uint32_t       ne[4] = {1, 1, 1, 1};
        size_t         bytes = 0;

        uint32_t in_dim() const noexcept { return ne[0]; }
        uint32_t out_dim() const noexcept { return ne[1]; }
        bool     valid() const noexcept { return buf.valid() && bytes > 0; }
    };

    struct MtlLayerWeights {
        int32_t            layer_idx  = 0;
        NemotronHLayerKind kind       = NemotronHLayerKind::Mamba2;
        int32_t            mamba_slot = -1;
        int32_t            attn_slot  = -1;

        MtlTensor attn_norm;
        // Mamba-2
        MtlTensor ssm_in;
        MtlTensor ssm_out;
        MtlTensor ssm_conv1d_w;
        MtlTensor ssm_conv1d_b;
        MtlTensor ssm_a;
        MtlTensor ssm_d;
        MtlTensor ssm_dt_b;
        MtlTensor ssm_norm;
        // MoE / Dense FFN
        MtlTensor ffn_gate_inp;
        MtlTensor exp_probs_b;
        MtlTensor ffn_up_exps;
        MtlTensor ffn_down_exps;
        uint64_t  up_exp_stride   = 0;
        uint64_t  down_exp_stride = 0;
        MtlTensor ffn_up_shexp;
        MtlTensor ffn_down_shexp;
        MtlTensor ffn_up_dense;
        MtlTensor ffn_down_dense;
        // Attention
        MtlTensor attn_q;
        MtlTensor attn_k;
        MtlTensor attn_v;
        MtlTensor attn_output;
    };

    struct MtlPipelines {
        MetalComputePipeline gemv_f32;
        MetalComputePipeline gemv_f16;
        MetalComputePipeline gemv_bf16;
        MetalComputePipeline gemv_q4_0;
        MetalComputePipeline gemm_q4_0;
        MetalComputePipeline gemv_q5_0;
        MetalComputePipeline gemm_q5_0;
        MetalComputePipeline gemv_q8_0;
        MetalComputePipeline gemv_q4_k;
        MetalComputePipeline gemv_q5_k;
        MetalComputePipeline gemv_q6_k;

        MetalComputePipeline mamba_conv1d;
        MetalComputePipeline mamba_ssm_scan;
        MetalComputePipeline mamba_group_norm;
        MetalComputePipeline mamba_conv1d_verify;
        MetalComputePipeline mamba_ssm_scan_verify;
        MetalComputePipeline mamba_commit_conv;
        MetalComputePipeline mamba_commit_ssm;

        MetalComputePipeline moe_router;
        MetalComputePipeline moe_group_experts;
        MetalComputePipeline moe_up_q5_0;
        MetalComputePipeline moe_up_f32;
        MetalComputePipeline moe_down_q5_0;
        MetalComputePipeline moe_down_q8_0;
        MetalComputePipeline moe_down_f32;
        MetalComputePipeline moe_up_q5_0_grp;
        MetalComputePipeline moe_down_q5_0_grp;
        MetalComputePipeline moe_down_q8_0_grp;
        MetalComputePipeline moe_combine;

        MetalComputePipeline op_rmsnorm;
        MetalComputePipeline op_relu2;
        MetalComputePipeline op_add;
        MetalComputePipeline op_add2;
        MetalComputePipeline op_kv_write;
        MetalComputePipeline op_nope_attn;
        MetalComputePipeline op_argmax;
    };

    struct MtlScratch {
        MetalBufferRef x_res;
        MetalBufferRef norm_out;
        MetalBufferRef zx_bc_dt;
        MetalBufferRef conv_out;
        MetalBufferRef mamba_y;
        MetalBufferRef proj_out;
        std::vector<MetalBufferRef> conv_state;
        std::vector<MetalBufferRef> ssm_state;
        // Compact per-step Mamba-2 verify transition capture (~45x smaller than K full SSM copies)
        std::vector<MetalBufferRef> verify_conv_in; // [n_mamba] each [verify_max_batch, conv_dim] F32
        std::vector<MetalBufferRef> verify_dA;      // [n_mamba] each [verify_max_batch, n_head] F32
        std::vector<MetalBufferRef> verify_x_dt;    // [n_mamba] each [verify_max_batch, d_inner] F32
        std::vector<MetalBufferRef> verify_B;       // [n_mamba] each [verify_max_batch, n_group * d_state] F32

        MetalBufferRef router_logits;
        MetalBufferRef topk_ids;
        MetalBufferRef topk_weights;
        MetalBufferRef moe_act;
        MetalBufferRef moe_down_buf;
        MetalBufferRef moe_out;
        MetalBufferRef moe_exp_counts;
        MetalBufferRef moe_exp_slots;
        MetalBufferRef sh_act;
        MetalBufferRef sh_out;

        MetalBufferRef attn_q;
        MetalBufferRef attn_k;
        MetalBufferRef attn_v;
        MetalBufferRef attn_out;
        std::vector<MetalBufferRef> k_cache;
        std::vector<MetalBufferRef> v_cache;
        std::vector<MetalBufferRef> k_scale;
        std::vector<MetalBufferRef> v_scale;

        MetalBufferRef logits;
        MetalBufferRef verify_logits;
        MetalBufferRef argmax_out;
        MetalBufferRef argmax_val;
    };

    bool init_metal(const NemotronHLoadOptions& opts, const std::string& gguf_path, std::string* err);
    void destroy_metal();
    void reset_metal();
    bool prefill_metal(const int32_t* tokens, int32_t n_tokens, int32_t start_pos,
                       float* out_logits, bool compute_logits);
    int32_t forward_single_metal(int32_t token_id, int32_t pos, float* out_logits);
    bool forward_verify_chain_metal(const int32_t* draft_tokens, int32_t n_draft, int32_t start_pos,
                                    int32_t* out_argmax, float* out_logits_all);
    bool commit_verify_prefix_metal(int32_t n_accept);
    bool mtl_dispatch_linear(void* enc, void* cb, const MtlTensor& w,
                             const MetalBufferRef& x_buf, size_t x_off,
                             const MetalBufferRef& y_buf, size_t y_off,
                             uint32_t batch);
    void mtl_record_layer(void* enc, void* cb, const MtlLayerWeights& lw,
                          uint32_t start_pos, uint32_t batch, bool verify_mode = false);

    MetalRuntime                 mtl_{};
    MetalMegaArena               mtl_weight_arena_{};
    MetalMegaArena               mtl_state_arena_{};
    std::vector<MetalBufferRef>  mtl_mmap_files_;
    MtlPipelines                 mp_{};
    MtlScratch                   msc_{};
    MtlTensor                    mtl_output_norm_{};
    MtlTensor                    mtl_output_{};
    std::vector<MtlLayerWeights> mtl_layers_;
#endif
    bool                         mtl_active_ = false;

    NemotronHConfig           cfg_{};
    NemotronHLoadOptions      opts_{};
    GgufArchive               archive_{};
    Qwen4Tokenizer            tokenizer_{};
    VkRuntime                 rt_{};
    VkMegaArena               weight_arena_{};
    Pipelines                 pipes_{};
    Scratch                   sc_{};

    const uint8_t*            tok_embd_host_ptr_ = nullptr;
    GgmlType                  tok_embd_type_     = GgmlType::Q5_0;
    TensorRef                 output_norm_{};
    TensorRef                 output_{};
    std::vector<LayerWeights> layers_;

    VkCommandBuffer           work_cb_         = VK_NULL_HANDLE;
    VkCommandBuffer           single_cb_       = VK_NULL_HANDLE;
    bool                      single_cb_valid_      = false;
    bool                      initialized_          = false;
    int32_t                   cur_pos_              = 0;
    uint64_t                  rng_state_            = 0x9E3779B97F4A7C15ULL;
    bool                      speculative_enabled_  = false;
    bool                      verify_pending_       = false;
    int32_t                   verify_start_pos_     = 0;
    int32_t                   verify_count_         = 0;
    int32_t                   verify_max_batch_     = 0;
    SpeculativeStats          spec_stats_{};
};

} // namespace strix
