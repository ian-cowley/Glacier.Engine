#pragma once

#include <stddef.h>
#include <stdint.h>

#define STRIX_VERSION_MAJOR 0
#define STRIX_VERSION_MINOR 1
#define STRIX_VERSION_PATCH 0
#define STRIX_VERSION_STRING "0.1.0"
#define STRIX_ABI_VERSION 3

#if defined(_WIN32)
#  if defined(STRIX_BUILD_SHARED)
#    define STRIX_API __declspec(dllexport)
#  elif defined(STRIX_USE_SHARED)
#    define STRIX_API __declspec(dllimport)
#  else
#    define STRIX_API
#  endif
#else
#  if defined(__GNUC__) || defined(__clang__)
#    define STRIX_API __attribute__((visibility("default")))
#  else
#    define STRIX_API
#  endif
#endif

#ifdef __cplusplus
extern "C" {
#endif

// Opaque handle to a loaded Glacier.Strix Qwen4-35B-A3B engine instance.
typedef struct strix_engine_t strix_engine_t;

typedef struct strix_load_params_t {
    uint32_t    struct_size;          // Must equal sizeof(strix_load_params_t) (set by strix_default_load_params)
    int32_t     device_ordinal;       // Vulkan GPU ordinal (0 = Radeon 890M)
    const char* model_gguf_path;      // Main trunk GGUF (UD-Q4_K_XL or Tier 2 repack)
    const char* engram_gguf_path;     // Optional PLE Engram GGUF (NULL to disable)
    const char* mtp_gguf_path;        // Optional standalone MTP GGUF (NULL = use embedded blk.40)
    const char* shortlist_path;       // Optional 16K Q4_K shortlist sidecar
    const char* csv_svd_path;         // Optional CSV-SVD exact verify sidecar
    const char* shader_dir;           // Optional SPIR-V directory (NULL = compiled default)
    const char* dflash2_gguf_path;    // Optional DFlash2 block-diffusion drafter GGUF (NULL to disable)
    const char* cache_disk_dir;       // Optional NVMe prefix cache directory (NULL/empty to disable)
    const char* steer_path;           // Optional rank-1 steering binary path (NULL to disable)
    int32_t     max_seq_len;          // KV cache capacity (e.g. 8192 or 32768)
    int32_t     max_batch;            // Prefill chunk size (e.g. 512)
    int32_t     use_mtp;              // 1 = enable native MTP drafting
    int32_t     mtp_depth;            // Draft depth (2..4)
    int32_t     use_tree_mtp;         // 1 = 5-node Width-2 Depth-3 tree + TreeWY
    int32_t     use_csv_svd;          // 1 = exact CSV-SVD verify lm_head
    int32_t     use_cpu_shortlist;    // 1 = Zen 5 L3 shortlist, 0 = GPU shortlist
    float       adaptive_k_threshold; // 1.0f = lossless off; e.g. 0.88f for Tier 2
    int32_t     adaptive_k_min;       // 8 = lossless off; e.g. 5 for Tier 2
    int32_t     moe_spec_budget;      // 0 = lossless off; e.g. 16 for Tier 2
    int32_t     use_int8_kv;          // 0 = FP16 KV (default), 1 = per-64 INT8 QSA+MTP KV
    int32_t     use_engram_direct;    // -1 = env STRIX_ENGRAM_DIRECT (default), 0 = mmap, 1 = direct SSD streaming
    int32_t     use_hadamard;         // 0 = auto/GGUF metadata (default), 1 = force online FWHT
    int32_t     use_prompt_lookup;    // -1 = auto (ON when use_mtp != 0), 0 = OFF, 1 = ON
    int32_t     lookup_max;           // Max verbatim draft tokens per Prompt-Lookup round (3..7, default 6)
    int32_t     dflash2_q8;           // DFlash2 quant mode: 0 = BF16, 1 = Q8_0, 2 = Q4_K(big)+Q8_0(small) (default 2)
    int32_t     dflash2_depth;        // Max DFlash2 draft tokens verified per round (1..7, default 5)
    int32_t     use_hybrid_router;    // -1 = auto (ON when DFlash2+MTP loaded), 0 = OFF, 1 = ON
    int32_t     drafter_long_ctx;     // pos >= drafter_long_ctx routes directly to blk.40 MTP (default 8192)
    int32_t     cache_disk_gb;        // NVMe disk cache budget in GiB (0 = auto min(free/2, 64 GiB), default 64)
    int32_t     steer_thinking_only;  // 0 = always active when steer_path loaded, 1 = active only when enable_thinking != 0
    int32_t     moe_cpu_layers;       // Tail trunk layers keeping routed MoE experts on CPU (0 = all GPU, default 0)
    // --- ABI v3 Workstream A (Tiered MoE Memory Hierarchy) additions (offsets 168..191) ---
    uint32_t    arena_budget_mb;      // Tier 1/2 host arena budget in MiB (0 = auto via OS headroom floor)
    uint32_t    vram_expert_budget_mb;// Tier 0 resident expert pool budget in MiB (0 = auto)
    uint32_t    enable_async_prefetch;// 1 = async DMA prefetch (default), 0 = synchronous/off
    uint32_t    reserved_tier_flags;  // Reserved for future tier flags (must be 0)
    const char* gmoe_profile_path;    // Optional .gmoe.profile hot-expert seed path (NULL = none)
} strix_load_params_t;

typedef struct strix_gen_params_t {
    int32_t  max_tokens;
    float    temperature;             // 0.0f = greedy
    int32_t  top_k;                   // default 20
    float    top_p;                   // default 0.95f
    uint64_t seed;
    int32_t  enable_thinking;         // 0 = --reasoning off
    int32_t  max_think_tokens;        // 0 = unlimited, <0 = auto (65% of max_tokens), >0 = cap inside <think>
} strix_gen_params_t;

typedef struct strix_metrics_t {
    int32_t prompt_tokens;
    int32_t generated_tokens;
    double  prefill_ms;
    double  decode_ms;
    double  prefill_tok_per_sec;
    double  decode_tok_per_sec;
    double  mtp_accept_rate;
    double  mtp_mean_accept_len;
    int64_t mtp_rounds;
    int64_t mtp_accepted_tokens;
} strix_metrics_t;

// Streaming token callback: return 0 to continue, non-zero to abort generation early.
typedef int (*strix_token_cb_t)(int32_t token_id, const char* utf8_piece, void* user_data);

// Populate defaults into params.
STRIX_API void strix_default_load_params(strix_load_params_t* params);
STRIX_API void strix_default_gen_params(strix_gen_params_t* params);

// 1. Load model, allocate Vulkan UMA mega-buffers, compile SPIR-V shaders. Returns NULL on error.
STRIX_API strix_engine_t* strix_load(const strix_load_params_t* params, char* err_buf, size_t err_buf_len);

// 2. Free engine and all GPU/mmap resources.
STRIX_API void strix_free(strix_engine_t* engine);

// 3. Reset KV cache, DeltaNet recurrent states, PLE rolling history, and MTP state.
STRIX_API void strix_reset(strix_engine_t* engine);

// 4. Batched prompt prefill; writes final token logits if out_logits != NULL (length >= vocab_size).
// Returns 0 on success, non-zero on error.
STRIX_API int32_t strix_prefill(strix_engine_t* engine,
                                const int32_t* tokens,
                                int32_t n_tokens,
                                int32_t start_pos,
                                float* out_logits);

// 5. Single decode step (or MTP speculative step returning >=1 tokens in out_tokens[0..max_out-1]).
// Returns number of emitted tokens (>0) on success, or <0 on error.
STRIX_API int32_t strix_step(strix_engine_t* engine,
                             int32_t token_id,
                             int32_t pos,
                             const strix_gen_params_t* gen_params,
                             int32_t* out_tokens,
                             int32_t max_out,
                             float* out_logits);

// 6. High-level prompt -> streamed generation (prefill + MTP decode loop).
// Returns total generated tokens (>=0) or <0 on error.
STRIX_API int32_t strix_generate(strix_engine_t* engine,
                                 const int32_t* prompt_tokens,
                                 int32_t n_prompt,
                                 const strix_gen_params_t* gen_params,
                                 strix_token_cb_t callback,
                                 void* user_data,
                                 strix_metrics_t* out_metrics);

// Multimodal soft-token prefill (Gemma 4 Vision / Audio tower outputs).
// Returns 0 on success, -1 on invalid args, -2 on unsupported engine/failure, -3 on exception.
STRIX_API int32_t strix_prefill_embeddings(strix_engine_t* engine,
                                           const float* embeddings,
                                           int32_t n_tokens,
                                           int32_t start_pos,
                                           float* out_logits);
STRIX_API int32_t strix_encode_image_tokens(strix_engine_t* engine,
                                            const float* soft_tokens,
                                            int32_t n_tokens,
                                            int32_t start_pos);
STRIX_API int32_t strix_encode_audio_tokens(strix_engine_t* engine,
                                            const float* soft_tokens,
                                            int32_t n_tokens,
                                            int32_t start_pos);

// Tokenizer & metadata helpers for thin C# / Python wrappers.
STRIX_API int32_t strix_vocab_size(const strix_engine_t* engine);
STRIX_API int32_t strix_eos_token(const strix_engine_t* engine);
STRIX_API int32_t strix_encode(const strix_engine_t* engine, const char* utf8_text, int32_t parse_special, int32_t* out_ids, int32_t max_ids);
STRIX_API int32_t strix_decode(const strix_engine_t* engine, const int32_t* ids, int32_t n_ids, char* out_utf8, int32_t max_bytes);

// Version & ABI compatibility checks for C# / Python P/Invoke clients.
STRIX_API const char* strix_version(void);
STRIX_API int32_t     strix_abi_version(void);

#ifdef __cplusplus
} // extern "C"
#endif
