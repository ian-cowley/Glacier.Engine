#pragma once

#include "strix/gguf.h"
#include "strix/strix_api.h"
#include "strix/tokenizer.h"

#if STRIX_HAS_METAL
#include "metal_runtime.h"
#endif

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace strix {

// ============================================================================
// Dory 2.0 Looped-Transformer Architecture (NVIDIA Nemotron-Labs Dory 2.0)
//
// Reference: shan18/llama.cpp branch `nemotron-academia` (`src/models/dory2.cpp`).
//
// Physical blocks are partitioned into three contiguous stages:
//   [0 .. n_input - 1]                         : Input prelude (run once, no loop conditioning)
//   [n_input .. n_input + n_recurrent - 1]     : Recurrent core (looped K = num_loops times)
//   [n_input + n_recurrent .. n_physical - 1]  : Output postlude (run once with loop K-1 cond)
//
// Each physical block has a single sublayer type specified by `dory2.layer_pattern`:
//   'M' : Gated DeltaProduct (GDP) linear attention with Householder count m (default m = 3)
//   '*' : Full NoPE Grouped-Query Attention (no RoPE, scale = 1 / sqrt(head_dim))
//   '-' : ReLU^2 dense MLP (ffn_down(relu(ffn_up(x))^2))
//
// KV / Recurrent State Semantics (`dory2.recurrent_kv_cache_mode`):
//   - Gated DeltaProduct ('M') conv1d and recurrent S matrices are ALWAYS per virtual layer
//     (i.e. independent across every loop iteration k = 0..K-1).
//   - Full Attention ('*') KV cache mode:
//       * PerLoop  ("per_loop", default in Dory2.0-4B GGUF):
//           Every virtual '*' layer owns an independent KV slot. Loop k reads/writes only
//           its own KV history for all positions 0..pos.
//       * LastLoop ("last_loop"):
//           Recurrent '*' layers share a single KV slot per physical layer p across all loops
//           k = 0..K-1. During each forward step, loop k writes its K/V at the current token
//           position(s) and attends causally over prior positions' final-loop (k = K-1) KV
//           plus the current step's loop-k KV. After loop k = K-1 finishes, the shared slot
//           retains loop K-1's KV for all future tokens (reducing recurrent attention KV RAM
//           by a factor of K).
// ============================================================================

enum class Dory2KvCacheMode : uint8_t {
    PerLoop  = 0,
    LastLoop = 1,
};

inline const char* dory2_kv_cache_mode_name(Dory2KvCacheMode mode) noexcept {
    return (mode == Dory2KvCacheMode::LastLoop) ? "last_loop" : "per_loop";
}

struct Dory2Config {
    // Physical & recurrence layout
    int32_t          n_physical        = 0;       // dory2.block_count == n_input + n_recurrent + n_output
    int32_t          n_input           = 0;       // dory2.input_layer_count
    int32_t          n_recurrent       = 0;       // dory2.recurrent_layer_count
    int32_t          n_output          = 0;       // dory2.output_layer_count
    int32_t          default_num_loops = 4;       // dory2.num_loops (GGUF default)
    int32_t          num_loops         = 4;       // active K (overridable via --num-loops)
    int32_t          max_loops         = 4;       // dory2.loop_conditioning.max_loops
    std::string      layer_pattern;               // dory2.layer_pattern, length n_physical, chars in "M*-"
    Dory2KvCacheMode kv_cache_mode     = Dory2KvCacheMode::PerLoop;

    // Model dimensions
    int32_t          d_model           = 0;       // dory2.embedding_length
    int32_t          ffn_dim           = 0;       // dory2.feed_forward_length
    int32_t          vocab_size        = 0;       // token_embd ne[1] / tokenizer vocab
    int32_t          context_length    = 262144;  // dory2.context_length
    int32_t          n_heads           = 0;       // dory2.attention.head_count
    int32_t          n_kv_heads        = 0;       // dory2.attention.head_count_kv
    int32_t          head_dim          = 0;       // dory2.attention.key_length == value_length
    float            rms_eps           = 1e-5f;   // dory2.attention.layer_norm_rms_epsilon

    // Loop conditioning & per-layer adapters
    int32_t          n_cond            = 0;       // dory2.loop_conditioning.hidden_size (even, <= d_model)
    int32_t          adapter_rank      = 0;       // dory2.loop_adapter_rank (0 disables adapter)
    bool             input_mixing      = false;   // dory2.loop_input_mixing

    // Gated DeltaProduct (GDP) SSM parameters
    int32_t          ssm_d_conv        = 4;       // dory2.ssm.conv_kernel (>= 2)
    int32_t          ssm_d_inner       = 0;       // dory2.ssm.inner_size (hv * sv)
    int32_t          ssm_d_state       = 0;       // dory2.ssm.state_size (sk)
    int32_t          ssm_dt_rank       = 0;       // dory2.ssm.time_step_rank (hv)
    int32_t          ssm_n_group       = 0;       // dory2.ssm.group_count (hk)
    int32_t          ssm_n_householder = 1;       // dory2.ssm.householder_count (m in 1..16)

    // Derived virtual schedule (rebuilt whenever num_loops or kv_cache_mode changes)
    int32_t              n_virtual       = 0;     // n_input + num_loops * n_recurrent + n_output
    int32_t              n_attn_kv_slots = 0;     // compact count of allocated '*' KV caches
    int32_t              n_gdp_slots     = 0;     // compact count of allocated 'M' conv+state caches
    std::vector<int32_t> physical_layer;          // [n_virtual] -> physical block index p
    std::vector<int32_t> loop_index;              // [n_virtual] -> -1 (input), 0..K-1 (recurrent), K-1 (output)
    std::vector<int32_t> attn_cache_slot;         // [n_virtual] -> KV slot index [0..n_attn_kv_slots-1], or -1
    std::vector<int32_t> gdp_state_slot;          // [n_virtual] -> GDP slot index [0..n_gdp_slots-1], or -1

    // Runtime sizing
    int32_t          max_seq_len          = 8192;
    int32_t          max_batch            = 512;
    // Ouro adaptive early-exit (arXiv:2510.25741): stop recurrent loop early when
    // ||h_k - h_{k-1}||_2 / (||h_k||_2 + 1e-8) < early_exit_tau after >= early_exit_min_loops.
    // Disabled when early_exit_tau <= 0.0f (100% bit-identical to fixed num_loops).
    float            early_exit_tau       = 0.0f;
    int32_t          early_exit_min_loops = 2;

    int32_t gdp_sv() const noexcept { return ssm_dt_rank > 0 ? (ssm_d_inner / ssm_dt_rank) : 0; }
    int32_t gdp_kd() const noexcept { return ssm_n_group * ssm_d_state; }
    int32_t gdp_vd() const noexcept { return ssm_d_inner; }
    int32_t gdp_conv_dim() const noexcept {
        return ssm_n_householder * gdp_vd() + (ssm_n_householder + 1) * gdp_kd();
    }

    // Recompute virtual schedule and KV/GDP slot mappings from (n_input, n_recurrent, n_output, num_loops, kv_cache_mode).
    bool rebuild_virtual_schedule(std::string* err = nullptr);

    // Parse & validate `dory2.*` GGUF metadata keys.
    // `num_loops_override <= 0` keeps GGUF `dory2.num_loops`; positive values are clamped to [1, max_loops].
    // `kv_mode_override < 0` keeps GGUF `dory2.recurrent_kv_cache_mode`; 0 = per_loop, 1 = last_loop.
    static int32_t clamp_num_loops(int32_t requested, int32_t max_loops) noexcept {
        const int32_t hi = (max_loops > 0) ? max_loops : 4;
        if (requested < 1) return 1;
        if (requested > hi) return hi;
        return requested;
    }

    static bool from_archive(const GgufArchive& archive,
                             int32_t max_seq_len,
                             int32_t max_batch,
                             int32_t num_loops_override,
                             int32_t kv_mode_override,
                             Dory2Config& out_cfg,
                             std::string* err = nullptr);
};

struct Dory2TensorView {
    const uint8_t* host_ptr  = nullptr;
    GgmlType       type      = GgmlType::F32;
    uint64_t       ne[4]     = {1, 1, 1, 1};
    size_t         byte_size = 0;

#if STRIX_HAS_METAL
    MetalBufferRef mtl_buf{};
#endif

    bool valid() const noexcept { return host_ptr != nullptr && byte_size > 0; }
};

struct Dory2Linear {
    Dory2TensorView    weight; // [in_dim, out_dim] (GGUF ne[0] = in, ne[1] = out)
    std::vector<float> bias;   // [out_dim] (F32 decoded)
#if STRIX_HAS_METAL
    MetalBufferRef     mtl_bias{};
#endif
};

struct Dory2PhysicalBlock {
    int32_t            physical_idx = 0;
    char               kind         = '-'; // 'M', '*', or '-'
    bool               has_cond     = false;

    std::vector<float> attn_norm;          // [d_model]
#if STRIX_HAS_METAL
    MetalBufferRef     mtl_attn_norm{};
#endif

    // Loop conditioning projections (present iff physical_idx >= n_input)
    Dory2Linear        loop_gamma;         // [n_cond -> d_model]
    Dory2Linear        loop_beta;          // [n_cond -> d_model]
    Dory2Linear        loop_gate;          // [n_cond -> d_model]
    Dory2Linear        loop_adapter_gate;  // [n_cond -> adapter_rank] (iff adapter_rank > 0)
    Dory2TensorView    loop_adapter_down;  // [d_model -> adapter_rank]
    Dory2TensorView    loop_adapter_up;    // [adapter_rank -> d_model]

    // '-' : ReLU^2 MLP
    Dory2TensorView    ffn_up;             // [d_model -> ffn_dim]
    Dory2TensorView    ffn_down;           // [ffn_dim -> d_model]

    // '*' : Full NoPE GQA Attention
    Dory2TensorView    attn_q;             // [d_model -> n_heads * head_dim]
    Dory2TensorView    attn_k;             // [d_model -> n_kv_heads * head_dim]
    Dory2TensorView    attn_v;             // [d_model -> n_kv_heads * head_dim]
    Dory2TensorView    attn_output;        // [n_heads * head_dim -> d_model]

    // 'M' : Gated DeltaProduct (GDP)
    Dory2TensorView    gdp_q;              // [d_model -> kd]
    Dory2TensorView    gdp_k;              // [d_model -> m * kd]
    Dory2TensorView    gdp_v;              // [d_model -> m * vd]
    Dory2TensorView    gdp_gate;           // [d_model -> vd] (attn_gate.weight)
    Dory2TensorView    ssm_alpha;          // [d_model -> hv]
    Dory2TensorView    ssm_beta;           // [d_model -> m * hv]
    std::vector<float> ssm_a;              // [hv] (-exp(A_log))
    std::vector<float> ssm_dt_bias;        // [hv]
    std::vector<float> ssm_conv1d;         // [conv_dim * d_conv] (ne[0]=d_conv, ne[1]=conv_dim)
    std::vector<float> ssm_norm;           // [vd]
    Dory2TensorView    ssm_out;            // [vd -> d_model]
#if STRIX_HAS_METAL
    MetalBufferRef     mtl_ssm_a{};
    MetalBufferRef     mtl_ssm_dt_bias{};
    MetalBufferRef     mtl_ssm_conv1d{};
    MetalBufferRef     mtl_ssm_norm{};
#endif
};

struct Dory2Weights {
    Dory2Config                     cfg;
    GgufArchive                     archive;
    Dory2TensorView                 tok_embd;       // [d_model, vocab_size]
    std::vector<float>              output_norm;    // [d_model]
    Dory2TensorView                 output;         // [d_model, vocab_size]
    bool                            tied_output = false;

    Dory2Linear                     cond_up;        // [2*n_cond -> n_cond]
    Dory2Linear                     cond_down;      // [n_cond -> n_cond]
    Dory2Linear                     entry_gamma;    // [n_cond -> d_model]
    Dory2Linear                     entry_beta;     // [n_cond -> d_model]
    Dory2Linear                     exit_gate;      // [n_cond -> d_model]
    Dory2Linear                     input_mix;      // [n_cond -> d_model] (optional)
    Dory2Linear                     state_update;   // [d_model -> d_model]
    std::vector<float>              entry_norm;     // [d_model]
    std::vector<float>              state_alpha;    // [d_model] (raw; softplus precomputed)

#if STRIX_HAS_METAL
    MetalBufferRef                  mtl_output_norm{};
    MetalBufferRef                  mtl_entry_norm{};
    MetalBufferRef                  mtl_state_alpha_softplus{};
#endif

    std::vector<Dory2PhysicalBlock> blocks;         // [n_physical]
};

struct Dory2LoadOptions {
    int32_t     device_ordinal       = 0;
    int32_t     max_seq_len          = 8192;
    int32_t     max_batch            = 512;
    int32_t     num_loops            = 0;    // <= 0 -> use GGUF dory2.num_loops
    int32_t     kv_cache_mode        = -1;   // < 0 -> GGUF default; 0 = per_loop; 1 = last_loop
    int32_t     num_threads          = 0;    // <= 0 -> auto hardware concurrency
    float       early_exit_tau       = 0.0f; // <= 0 -> disabled; > 0 -> Ouro adaptive early-exit threshold
    int32_t     early_exit_min_loops = 2;    // minimum recurrent loops before early-exit check (>= 1)
    std::string shader_dir;                  // optional Metal shader dir override
    bool        force_cpu            = false;
};

struct Dory2AdaptiveStats {
    uint64_t tokens_processed     = 0;
    uint64_t total_loops_executed = 0;
    uint64_t early_exits          = 0;
    int32_t  last_token_loops     = 0;
    float    last_rel_delta       = 0.0f;
    uint64_t depth_histogram[16]{}; // depth_histogram[k] = tokens that ran exactly (k+1) loops (clamped to 15)

    double avg_loops() const noexcept {
        return tokens_processed > 0ULL
            ? (static_cast<double>(total_loops_executed) / static_cast<double>(tokens_processed))
            : 0.0;
    }
    double early_exit_rate() const noexcept {
        return tokens_processed > 0ULL
            ? (static_cast<double>(early_exits) / static_cast<double>(tokens_processed))
            : 0.0;
    }
};

// ============================================================================
// Native Dory 2.0 Runner (CPU SIMD/Multi-Threaded + Apple Metal 4 GPU)
// ============================================================================
class Dory2Runner {
public:
    Dory2Runner() = default;
    ~Dory2Runner();

    Dory2Runner(const Dory2Runner&) = delete;
    Dory2Runner& operator=(const Dory2Runner&) = delete;

    // Load from GGUF file on disk.
    bool init(const Dory2LoadOptions& opts,
              const std::string& model_gguf_path,
              std::string* err = nullptr);

    // Load from an in-memory GGUF buffer (for deterministic unit/parity tests).
    // Caller must keep `gguf_data` alive for the lifetime of the runner.
    bool init_from_buffer(const Dory2LoadOptions& opts,
                          const uint8_t* gguf_data,
                          size_t gguf_size,
                          std::string* err = nullptr);

    void destroy();

    // Reset all attention KV caches and Gated DeltaProduct conv/recurrent states to zero.
    void reset();

    // Dynamically reconfigure active loop count K (>= 1) and/or KV cache mode without reloading weights.
    // Implicitly resets KV and recurrent states.
    bool set_num_loops(int32_t num_loops, int32_t kv_cache_mode = -1, std::string* err = nullptr);

    // Configure Ouro adaptive early-exit threshold tau (<= 0 disables) and minimum loop depth (>= 1).
    void set_early_exit(float tau, int32_t min_loops = 2) noexcept {
        weights_.cfg.early_exit_tau       = (tau > 0.0f && std::isfinite(tau)) ? tau : 0.0f;
        weights_.cfg.early_exit_min_loops = (min_loops >= 1) ? min_loops : 1;
    }
    const Dory2AdaptiveStats& adaptive_stats() const noexcept { return adaptive_stats_; }
    void reset_adaptive_stats() noexcept { adaptive_stats_ = {}; }

    // Prefill `n_tokens` starting at `start_pos`. Writes last token's logits if `out_logits != nullptr`.
    bool prefill(const int32_t* tokens,
                 int32_t n_tokens,
                 int32_t start_pos,
                 float* out_logits = nullptr,
                 bool compute_logits = true);

    // Single-token decode step at `pos`. Writes logits if `out_logits != nullptr` and returns greedy argmax.
    int32_t forward_single(int32_t token_id,
                           int32_t pos,
                           float* out_logits = nullptr,
                           bool compute_logits = true);

    // High-level prompt -> streamed generation matching Gemma4Runner / strix_generate semantics.
    int32_t generate(const int32_t* prompt_tokens,
                     int32_t n_prompt,
                     const strix_gen_params_t& gen_params,
                     strix_token_cb_t callback,
                     void* user_data,
                     strix_metrics_t* out_metrics = nullptr);

    // Accessors
    bool                  is_initialized() const noexcept { return initialized_; }
    bool                  has_metal() const noexcept { return metal_ready_; }
    const char*           execution_backend() const noexcept;
    const Dory2Config&    config() const noexcept { return weights_.cfg; }
    const Dory2Weights&   weights() const noexcept { return weights_; }
    const Qwen4Tokenizer& tokenizer() const noexcept { return tokenizer_; }
    int32_t               current_pos() const noexcept { return cur_pos_; }
    const std::vector<float>& last_logits() const noexcept { return logits_; }

private:
    bool init_loaded_archive(const Dory2LoadOptions& opts, std::string* err);
    bool load_weights(std::string* err);
    bool rebuild_runtime_state(std::string* err);
    void precompute_loop_conditioning();

    // CPU reference / multi-threaded execution
    void cpu_forward_batch(const int32_t* tokens, int32_t n_tokens, int32_t start_pos, bool compute_logits);
    void cpu_run_layer(int32_t il, int32_t n_tokens, int32_t start_pos, float* cur_buf);
    void cpu_run_gdp(int32_t il, int32_t n_tokens, const float* in_buf, float* out_buf);
    void cpu_run_attn(int32_t il, int32_t n_tokens, int32_t start_pos, const float* in_buf, float* out_buf);
    void cpu_matvec(const Dory2TensorView& w, const float* x, float* y, int32_t batch, bool accumulate = false) const;

#if STRIX_HAS_METAL
    bool init_metal_backend(std::string* err);
    bool upload_metal_weights(std::string* err);
    bool allocate_metal_runtime_state(std::string* err);
    void upload_metal_conditioning();
    void destroy_metal_runtime_state();
    void destroy_metal_backend();
    void metal_forward_chunk(const int32_t* tokens, int32_t batch, int32_t start_pos, bool compute_logits);
    void metal_encode_gemv(void* enc,
                           const Dory2TensorView& w,
                           const MetalBufferRef& x_buf,
                           size_t x_off,
                           const MetalBufferRef& y_buf,
                           size_t y_off,
                           uint32_t batch,
                           bool accumulate = false) const;
    void metal_encode_layer(void* enc, int32_t il, uint32_t batch, uint32_t start_pos);
#endif

    // Precomputed loop conditioning vectors (constant for a given K = num_loops)
    struct PrecomputedCond {
        std::vector<float>              state_alpha_sp;     // [d_model] softplus(state_alpha)
        std::vector<std::vector<float>> entry_scale;        // [K][d_model] = 1 + entry_gamma(c_k)
        std::vector<std::vector<float>> entry_beta;         // [K][d_model] = entry_beta(c_k)
        std::vector<std::vector<float>> input_mix;          // [K][d_model] = input_mix(c_k)
        std::vector<std::vector<float>> exit_gate;          // [K][d_model] = (k==0?1:0) + exit_gate(c_k)
        // Indexed by virtual layer il in [0..n_virtual-1] (empty for input layers il < n_input)
        std::vector<std::vector<float>> layer_scale;        // [n_virtual][d_model] = 1 + loop_gamma(c)
        std::vector<std::vector<float>> layer_beta;         // [n_virtual][d_model] = loop_beta(c)
        std::vector<std::vector<float>> layer_gate;         // [n_virtual][d_model] = 1 + loop_gate(c)
        std::vector<std::vector<float>> layer_adapter_gate; // [n_virtual][adapter_rank] = loop_adapter_gate(c)
    };

    // Per-slot CPU states
    struct AttnKvSlot {
        std::vector<float> k_cache; // [max_seq_len, n_kv_heads * head_dim]
        std::vector<float> v_cache; // [max_seq_len, n_kv_heads * head_dim]
    };
    struct GdpStateSlot {
        std::vector<float> conv_state; // [conv_dim, d_conv - 1] (tap 0 oldest .. tap d_conv-2 newest)
        std::vector<float> rec_state;  // [hv, sv, sk]
    };

    Dory2LoadOptions          opts_{};
    Dory2Weights              weights_{};
    Qwen4Tokenizer            tokenizer_{};
    PrecomputedCond           cond_{};
    std::vector<AttnKvSlot>   attn_kv_;
    std::vector<GdpStateSlot> gdp_states_;

    // Reusable CPU scratch buffers (sized for max_chunk = 8 or B=1)
    static constexpr int32_t kMaxMetalChunk = 8;
    std::vector<float>        cur_;
    std::vector<float>        input_h_;
    std::vector<float>        state_;
    std::vector<float>        prev_state_;
    std::vector<float>        loop_input_;
    std::vector<float>        residual_;
    std::vector<float>        normed_;
    std::vector<float>        adapter_tmp_;
    std::vector<float>        ffn_buf_;
    std::vector<float>        sub_out_;
    std::vector<float>        attn_q_buf_;
    std::vector<float>        attn_k_buf_;
    std::vector<float>        attn_v_buf_;
    std::vector<float>        attn_out_buf_;
    std::vector<float>        gdp_v_buf_;
    std::vector<float>        gdp_k_buf_;
    std::vector<float>        gdp_q_buf_;
    std::vector<float>        gdp_z_buf_;
    std::vector<float>        gdp_conv_buf_;
    std::vector<float>        gdp_alpha_buf_;
    std::vector<float>        gdp_beta_buf_;
    std::vector<float>        gdp_out_buf_;
    std::vector<float>        state_upd_buf_;
    std::vector<float>        logits_;

    Dory2AdaptiveStats        adaptive_stats_{};
    int32_t                   num_threads_ = 1;
    int32_t                   cur_pos_     = 0;
    bool                      initialized_ = false;
    bool                      metal_ready_ = false;

#if STRIX_HAS_METAL
    std::unique_ptr<MetalRuntime>   mtl_rt_;
    MetalMegaArena                  mtl_weight_arena_;
    MetalMegaArena                  mtl_state_arena_;
    MetalMegaArena                  mtl_cond_arena_;

    // Shared existing GEMV pipelines
    MetalComputePipeline            mtl_gemv_q4_k_{};
    MetalComputePipeline            mtl_gemv_q5_k_{};
    MetalComputePipeline            mtl_gemv_q6_k_{};
    MetalComputePipeline            mtl_gemv_q8_0_{};
    MetalComputePipeline            mtl_gemv_bf16_{};
    MetalComputePipeline            mtl_gemv_f32_{};

    // Dory 2.0 custom MSL pipelines (compiled via load_library_from_source)
    MetalComputePipeline            mtl_rmsnorm_affine_{};
    MetalComputePipeline            mtl_entry_mix_{};
    MetalComputePipeline            mtl_mul_vec_{};
    MetalComputePipeline            mtl_relu2_{};
    MetalComputePipeline            mtl_residual_gate_add_{};
    MetalComputePipeline            mtl_state_update_{};
    MetalComputePipeline            mtl_kv_store_{};
    MetalComputePipeline            mtl_nope_gqa_attn_{};
    MetalComputePipeline            mtl_gdp_conv_silu_{};
    MetalComputePipeline            mtl_gdp_l2_norm_{};
    MetalComputePipeline            mtl_gdp_recurrence_{};
    MetalComputePipeline            mtl_gdp_gate_group_rmsnorm_{};
    MetalComputePipeline            mtl_copy_vec_{};

    // Precomputed conditioning GPU buffers
    std::vector<MetalBufferRef>     mtl_entry_scale_;
    std::vector<MetalBufferRef>     mtl_entry_beta_;
    std::vector<MetalBufferRef>     mtl_input_mix_;
    std::vector<MetalBufferRef>     mtl_exit_gate_;
    std::vector<MetalBufferRef>     mtl_layer_scale_;
    std::vector<MetalBufferRef>     mtl_layer_beta_;
    std::vector<MetalBufferRef>     mtl_layer_gate_;
    std::vector<MetalBufferRef>     mtl_layer_adapter_gate_;

    // GPU KV caches & GDP states
    std::vector<MetalBufferRef>     mtl_k_cache_;
    std::vector<MetalBufferRef>     mtl_v_cache_;
    std::vector<MetalBufferRef>     mtl_gdp_conv_state_;
    std::vector<MetalBufferRef>     mtl_gdp_rec_state_;

    // GPU scratch buffers (sized for kMaxMetalChunk = 8 tokens)
    MetalBufferRef                  mtl_cur_{};
    MetalBufferRef                  mtl_input_h_{};
    MetalBufferRef                  mtl_state_{};
    MetalBufferRef                  mtl_prev_state_{};
    MetalBufferRef                  mtl_loop_input_{};
    MetalBufferRef                  mtl_residual_{};
    MetalBufferRef                  mtl_normed_{};
    MetalBufferRef                  mtl_adapter_tmp_{};
    MetalBufferRef                  mtl_ffn_buf_{};
    MetalBufferRef                  mtl_sub_out_{};
    MetalBufferRef                  mtl_attn_q_{};
    MetalBufferRef                  mtl_attn_k_{};
    MetalBufferRef                  mtl_attn_v_{};
    MetalBufferRef                  mtl_attn_out_{};
    MetalBufferRef                  mtl_gdp_v_{};
    MetalBufferRef                  mtl_gdp_k_{};
    MetalBufferRef                  mtl_gdp_q_{};
    MetalBufferRef                  mtl_gdp_z_{};
    MetalBufferRef                  mtl_gdp_conv_{};
    MetalBufferRef                  mtl_gdp_alpha_{};
    MetalBufferRef                  mtl_gdp_beta_{};
    MetalBufferRef                  mtl_gdp_out_{};
    MetalBufferRef                  mtl_state_upd_{};
    MetalBufferRef                  mtl_logits_{};
#endif
};

} // namespace strix
