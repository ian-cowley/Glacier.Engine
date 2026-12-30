#pragma once

#include <stddef.h>
#include <stdint.h>

#define STRIX_VERSION_MAJOR 0
#define STRIX_VERSION_MINOR 2
#define STRIX_VERSION_PATCH 0
#define STRIX_VERSION_STRING "0.2.0"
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

// ============================================================================
// Pillar 25: Speculative-Safe Zero-Overhead Grammar Decoding C-ABI
// ============================================================================
typedef struct strix_grammar_t strix_grammar_t;
typedef uint64_t strix_grammar_state_t;

#define STRIX_GRAMMAR_INVALID_STATE ((strix_grammar_state_t)UINT64_MAX)

typedef enum strix_grammar_kind_t {
    STRIX_GRAMMAR_JSON_SCHEMA  = 0,
    STRIX_GRAMMAR_TOOL_CALL    = 1,
    STRIX_GRAMMAR_REGEX        = 2,
    STRIX_GRAMMAR_CFG          = 3,
    STRIX_GRAMMAR_FLASHCUA_RIL = 4
} strix_grammar_kind_t;

typedef enum strix_grammar_backend_t {
    STRIX_GRAMMAR_BACKEND_AUTO       = 0,
    STRIX_GRAMMAR_BACKEND_CLEANROOM  = 1,
    STRIX_GRAMMAR_BACKEND_LLGUIDANCE = 2
} strix_grammar_backend_t;

typedef enum strix_grammar_err_t {
    STRIX_GRAMMAR_OK                      =  0,
    STRIX_GRAMMAR_ERR_INVALID_ARG         = -1,
    STRIX_GRAMMAR_ERR_SYNTAX              = -2,
    STRIX_GRAMMAR_ERR_UNSUPPORTED_KEYWORD = -3,
    STRIX_GRAMMAR_ERR_RECURSION_DEPTH     = -4,
    STRIX_GRAMMAR_ERR_COMPILE_TIMEOUT     = -5,
    STRIX_GRAMMAR_ERR_INVALID_STATE       = -6,
    STRIX_GRAMMAR_ERR_BACKEND             = -7,
    STRIX_GRAMMAR_ERR_OOM                 = -8
} strix_grammar_err_t;

typedef struct strix_grammar_options_t {
    uint32_t    struct_size;             // sizeof(strix_grammar_options_t)
    int32_t     kind;                    // strix_grammar_kind_t (default STRIX_GRAMMAR_JSON_SCHEMA)
    int32_t     backend;                 // strix_grammar_backend_t (default STRIX_GRAMMAR_BACKEND_AUTO)
    int32_t     compile_timeout_ms;      // default 250 ms
    int32_t     max_recursion_depth;     // default 16
    int32_t     enable_think_gate;       // 1 = dormant inside <think>...</think> or <|channel>thought...<channel|>
    int32_t     start_dormant;           // 1 = start inside think dormancy until closing tag
    int32_t     allow_whitespace_before; // 1 = allow optional leading whitespace after </think> before grammar root
    int32_t     strict_json;             // 1 = strict JSON schema mode (default 1)
    int32_t     eos_token_id;            // optional EOS/stop token ID (-1 = none)
    const char* tokenizer_id;            // cache key identifier (e.g. "qwen4-248k")
    const char* llguidance_lib_path;     // optional explicit path to libllguidance shared library
    const char* think_open_tag;          // optional custom open tag (NULL = auto)
    const char* think_close_tag;         // optional custom close tag (NULL = auto)
    const char* trigger_open_tag;        // optional trigger tag to arm grammar (e.g. "<tool_call>")
    const char* trigger_close_tag;       // optional closing tag after grammar accepts (e.g. "</tool_call>")
} strix_grammar_options_t;

typedef struct strix_grammar_cache_stats_t {
    uint64_t hits;
    uint64_t misses;
    uint64_t evictions;
    uint32_t entries;
    uint32_t capacity;
} strix_grammar_cache_stats_t;

STRIX_API void strix_grammar_default_options(strix_grammar_options_t* opts);

// Compile a grammar against an explicit byte-level token table.
// `token_lengths` may be NULL if all `token_pieces[i]` are NUL-terminated UTF-8 strings.
STRIX_API strix_grammar_t* strix_grammar_compile(const char* spec_utf8,
                                                 size_t spec_len,
                                                 const char* const* token_pieces,
                                                 const uint32_t* token_lengths,
                                                 int32_t vocab_size,
                                                 const strix_grammar_options_t* opts,
                                                 int32_t* out_err_code,
                                                 char* err_buf,
                                                 size_t err_buf_len);

// Compile a grammar against a loaded strix_engine_t's exact byte-level tokenizer vocabulary.
STRIX_API strix_grammar_t* strix_grammar_compile_for_engine(const strix_engine_t* engine,
                                                            const char* spec_utf8,
                                                            size_t spec_len,
                                                            const strix_grammar_options_t* opts,
                                                            int32_t* out_err_code,
                                                            char* err_buf,
                                                            size_t err_buf_len);

STRIX_API void                  strix_grammar_free(strix_grammar_t* grammar);
STRIX_API int32_t               strix_grammar_vocab_size(const strix_grammar_t* grammar);
STRIX_API int32_t               strix_grammar_mask_words(const strix_grammar_t* grammar);
STRIX_API const char*           strix_grammar_backend_name(const strix_grammar_t* grammar);
STRIX_API strix_grammar_state_t strix_grammar_initial_state(const strix_grammar_t* grammar);
STRIX_API int32_t               strix_grammar_is_dormant(const strix_grammar_t* grammar, strix_grammar_state_t state);
STRIX_API int32_t               strix_grammar_is_accepting(const strix_grammar_t* grammar, strix_grammar_state_t state);
STRIX_API int32_t               strix_grammar_next_mask(strix_grammar_t* grammar,
                                                        strix_grammar_state_t state,
                                                        uint32_t* out_mask_words,
                                                        int32_t mask_word_count);
STRIX_API strix_grammar_state_t strix_grammar_advance(strix_grammar_t* grammar,
                                                      strix_grammar_state_t state,
                                                      int32_t token_id);
STRIX_API int32_t               strix_grammar_apply_bitmask_f32(float* logits,
                                                                int32_t vocab_size,
                                                                const uint32_t* mask_words,
                                                                int32_t mask_word_count);
STRIX_API void                  strix_grammar_cache_stats(strix_grammar_cache_stats_t* out_stats);
STRIX_API void                  strix_grammar_cache_set_capacity(uint32_t capacity);
STRIX_API void                  strix_grammar_cache_clear(void);

// Attach or detach a compiled grammar constraint on an engine (preserves ABI v3 struct layouts).
STRIX_API int32_t          strix_set_grammar(strix_engine_t* engine, strix_grammar_t* grammar);
STRIX_API strix_grammar_t* strix_get_grammar(const strix_engine_t* engine);

#ifdef __cplusplus
} // extern "C"
#endif
