#include "strix/strix_api.h"
#include "strix/avx512_kernels.h"
#include "strix/gemma4_model.h"
#include "strix/grammar.h"
#include "strix/nemochonk_moe.h"
#include "engine_internal.h"

#include <algorithm>
#include <concepts>
#include <cstring>
#include <exception>
#include <memory>
#include <string>

static_assert(STRIX_ABI_VERSION == 3, "Expected STRIX_ABI_VERSION == 3");
static_assert(sizeof(strix_load_params_t) == 192, "strix_load_params_t ABI v3 must be 192 bytes");
static_assert(offsetof(strix_load_params_t, arena_budget_mb) == 168, "strix_load_params_t::arena_budget_mb must occupy offset 168");
static_assert(offsetof(strix_load_params_t, vram_expert_budget_mb) == 172, "strix_load_params_t::vram_expert_budget_mb must occupy offset 172");
static_assert(offsetof(strix_load_params_t, enable_async_prefetch) == 176, "strix_load_params_t::enable_async_prefetch must occupy offset 176");
static_assert(offsetof(strix_load_params_t, reserved_tier_flags) == 180, "strix_load_params_t::reserved_tier_flags must occupy offset 180");
static_assert(offsetof(strix_load_params_t, gmoe_profile_path) == 184, "strix_load_params_t::gmoe_profile_path must occupy offset 184");
static_assert(sizeof(strix_gen_params_t) == 32, "strix_gen_params_t ABI v3 must be 32 bytes");
static_assert(offsetof(strix_gen_params_t, max_think_tokens) == 28, "strix_gen_params_t::max_think_tokens must occupy offset 28");
static_assert(sizeof(strix_metrics_t) == 72, "strix_metrics_t ABI v3 must be 72 bytes");

struct strix_engine_t {
#if STRIX_HAS_VULKAN
    strix::StrixEngineImpl                       impl;
#endif
    std::unique_ptr<strix::Gemma4Runner>         gemma4;
    std::unique_ptr<strix::PromptLookupDrafter>  gemma4_lookup;
    strix_grammar_t*                             active_grammar = nullptr;
    bool is_gemma4           = false;
    bool steer_thinking_only = false;
};

namespace {

static void write_err(char* err_buf, size_t err_buf_len, const std::string& msg) {
    if (!err_buf || err_buf_len == 0) return;
    const size_t n = std::min(msg.size(), err_buf_len - 1);
    std::memcpy(err_buf, msg.data(), n);
    err_buf[n] = '\0';
}

template <typename Opts>
concept HasMoeCpuLayersOpt = requires(Opts& o, int32_t v) {
    o.moe_cpu_layers = v;
};

// Automatically wires RuntimeOptions::moe_cpu_layers once merged with @strix-tiered-moe,
// while compiling cleanly on base commits without that field.
template <typename Opts>
void try_set_opt_moe_cpu_layers(Opts& o, int32_t v) {
    if constexpr (HasMoeCpuLayersOpt<Opts>) {
        o.moe_cpu_layers = v > 0 ? v : 0;
    } else {
        (void)o;
        (void)v;
    }
}

void apply_thinking_steering(strix_engine_t* engine, int32_t enable_thinking) {
#if STRIX_HAS_VULKAN
    if (!engine || !engine->impl.runner.steering_enabled()) return;
    if (engine->steer_thinking_only) {
        const bool want_pause = (enable_thinking == 0);
        engine->impl.runner.set_steering_paused(want_pause);
        engine->impl.runner.set_prefix_steer_tag(want_pause ? 0u : 1u);
    } else {
        engine->impl.runner.set_steering_paused(false);
        engine->impl.runner.set_prefix_steer_tag(1u);
    }
#else
    (void)engine;
    (void)enable_thinking;
#endif
}

} // anonymous namespace

extern "C" {

STRIX_API void strix_default_load_params(strix_load_params_t* params) {
    if (!params) return;
    std::memset(params, 0, sizeof(*params));
    params->struct_size          = static_cast<uint32_t>(sizeof(strix_load_params_t));
    params->device_ordinal       = 0;
    params->max_seq_len          = 8192;
    params->max_batch            = 512;
    params->use_mtp              = 1;
    params->mtp_depth            = 2;
    params->use_tree_mtp         = 0;
    params->use_csv_svd          = 0;
    params->use_cpu_shortlist    = 0;
    params->adaptive_k_threshold = 1.0f;
    params->adaptive_k_min       = 8;
    params->moe_spec_budget      = 0;
    params->use_int8_kv          = 0;
    params->use_engram_direct    = -1;
    params->use_hadamard         = 0;
    params->use_prompt_lookup    = -1;
    params->lookup_max           = 6;
    params->dflash2_q8           = 2;
    params->dflash2_depth        = 5;
    params->use_hybrid_router    = -1;
    params->drafter_long_ctx     = 8192;
    params->cache_disk_gb        = 64;
    params->steer_thinking_only  = 0;
    params->moe_cpu_layers       = 0;
    params->arena_budget_mb      = 0;
    params->vram_expert_budget_mb = 0;
    params->enable_async_prefetch = 1;
    params->reserved_tier_flags  = 0;
    params->gmoe_profile_path    = nullptr;
}

STRIX_API void strix_default_gen_params(strix_gen_params_t* params) {
    if (!params) return;
    std::memset(params, 0, sizeof(*params));
    params->max_tokens      = 512;
    params->temperature     = 0.0f;
    params->top_k           = 20;
    params->top_p           = 0.95f;
    params->seed             = 0;
    params->enable_thinking  = 0;
    params->max_think_tokens = 0;
}

STRIX_API strix_engine_t* strix_load(const strix_load_params_t* params, char* err_buf, size_t err_buf_len) {
    if (!params) {
        write_err(err_buf, err_buf_len, "strix_load: params is required.");
        return nullptr;
    }
    if (params->struct_size != static_cast<uint32_t>(sizeof(strix_load_params_t))) {
        write_err(err_buf, err_buf_len,
                  "strix_load: ABI struct_size mismatch (expected " +
                  std::to_string(sizeof(strix_load_params_t)) + ", got " +
                  std::to_string(params->struct_size) + "; STRIX_ABI_VERSION=" +
                  std::to_string(STRIX_ABI_VERSION) + ").");
        return nullptr;
    }
    if (params->reserved_tier_flags != 0) {
        write_err(err_buf, err_buf_len, "strix_load: reserved_tier_flags must be 0 in ABI v3.");
        return nullptr;
    }
    if (!params->model_gguf_path || params->model_gguf_path[0] == '\0') {
        write_err(err_buf, err_buf_len, "strix_load: model_gguf_path is required.");
        return nullptr;
    }

    try {
        auto eng = std::make_unique<strix_engine_t>();

        strix::RuntimeOptions opts{};
        opts.device_ordinal       = params->device_ordinal;
        opts.max_seq_len          = params->max_seq_len > 0 ? params->max_seq_len : 8192;
        opts.max_batch            = params->max_batch > 0 ? params->max_batch : 512;
        opts.use_int8_kv          = params->use_int8_kv != 0;
        if (params->shader_dir && params->shader_dir[0] != '\0') opts.shader_dir = params->shader_dir;
        if (params->engram_gguf_path && params->engram_gguf_path[0] != '\0') opts.engram_gguf_path = params->engram_gguf_path;
        if (params->mtp_gguf_path && params->mtp_gguf_path[0] != '\0') opts.mtp_gguf_path = params->mtp_gguf_path;
        if (params->shortlist_path && params->shortlist_path[0] != '\0') opts.shortlist_path = params->shortlist_path;
        if (params->csv_svd_path && params->csv_svd_path[0] != '\0') opts.csv_svd_path = params->csv_svd_path;
        if (params->dflash2_gguf_path && params->dflash2_gguf_path[0] != '\0') opts.dflash2_gguf_path = params->dflash2_gguf_path;
        if (params->cache_disk_dir && params->cache_disk_dir[0] != '\0') opts.cache_disk_dir = params->cache_disk_dir;

        opts.use_mtp              = params->use_mtp != 0;
        opts.mtp_depth            = params->mtp_depth > 0 ? params->mtp_depth : 2;
        opts.use_tree_mtp         = params->use_tree_mtp != 0;
        opts.use_shortlist_lmhead = (!params->shortlist_path || std::strcmp(params->shortlist_path, "none") != 0);
        opts.use_cpu_shortlist    = params->use_cpu_shortlist != 0;
        opts.use_csv_svd          = params->use_csv_svd != 0;
        opts.adaptive_k_threshold = params->adaptive_k_threshold > 0.0f ? params->adaptive_k_threshold : 1.0f;
        opts.adaptive_k_min       = params->adaptive_k_min > 0 ? params->adaptive_k_min : 8;
        opts.moe_spec_budget      = params->moe_spec_budget > 0 ? params->moe_spec_budget : 0;

        opts.engram_direct        = (params->use_engram_direct >= 0) ? (params->use_engram_direct != 0 ? 1 : 0) : -1;
        opts.use_hadamard_tier2   = params->use_hadamard != 0;
        opts.dflash2_quant_mode   = (params->dflash2_q8 >= 0 && params->dflash2_q8 <= 2) ? params->dflash2_q8 : 2;
        opts.dflash2_depth        = params->dflash2_depth > 0 ? std::clamp<int32_t>(params->dflash2_depth, 1, 7) : 5;
        opts.drafter_long_ctx     = params->drafter_long_ctx >= 0 ? params->drafter_long_ctx : 8192;
        opts.cache_disk_max_gb    = params->cache_disk_gb >= 0 ? params->cache_disk_gb : 64;
        try_set_opt_moe_cpu_layers(opts, params->moe_cpu_layers);
        opts.arena_budget_mb       = params->arena_budget_mb;
        opts.vram_expert_budget_mb = params->vram_expert_budget_mb;
        opts.enable_async_prefetch = params->enable_async_prefetch != 0;
        if (params->gmoe_profile_path && params->gmoe_profile_path[0] != '\0') {
            opts.gmoe_profile_path = params->gmoe_profile_path;
        }

        const bool enable_prompt_lookup = (params->use_prompt_lookup >= 0) ? (params->use_prompt_lookup != 0) : opts.use_mtp;
        const int32_t lookup_max = params->lookup_max > 0 ? std::clamp<int32_t>(params->lookup_max, 3, 7) : 6;

        // Lightweight GGUF architecture probe to route Gemma 4 to Gemma4Runner cleanly.
        std::string arch;
        {
            strix::GgufArchive probe;
            std::string probe_err;
            if (!probe.open(params->model_gguf_path, &probe_err)) {
                write_err(err_buf, err_buf_len, probe_err.empty() ? "Failed to open GGUF model." : probe_err);
                return nullptr;
            }
            arch = probe.get_str("general.architecture");
            probe.close();
        }

        if (arch == "gemma4") {
            eng->is_gemma4 = true;
            eng->gemma4    = std::make_unique<strix::Gemma4Runner>();

            strix::Gemma4LoadOptions gopts{};
            gopts.device_ordinal        = params->device_ordinal;
            gopts.max_seq_len           = opts.max_seq_len;
            gopts.max_batch             = opts.max_batch;
            gopts.shader_dir            = opts.shader_dir;
            gopts.mtp_gguf_path         = opts.mtp_gguf_path;
            gopts.mtp_depth             = opts.mtp_depth > 0 ? opts.mtp_depth : 3;
            gopts.arena_budget_mb       = opts.arena_budget_mb;
            gopts.vram_expert_budget_mb = opts.vram_expert_budget_mb;
            gopts.enable_async_prefetch = params->enable_async_prefetch;
            gopts.moe_cpu_layers        = params->moe_cpu_layers > 0 ? params->moe_cpu_layers : 0;
            gopts.gmoe_profile_path     = opts.gmoe_profile_path;

            std::string err;
            if (!eng->gemma4->init(gopts, params->model_gguf_path, &err)) {
                write_err(err_buf, err_buf_len, err.empty() ? "Gemma4Runner::init failed." : err);
                return nullptr;
            }
            if (enable_prompt_lookup) {
                eng->gemma4_lookup = std::make_unique<strix::PromptLookupDrafter>();
                eng->gemma4_lookup->set_config(2, lookup_max, false, 3);
                const auto* g4 = eng->gemma4.get();
                eng->gemma4_lookup->set_boundary_predicate([g4](int32_t tok) {
                    return g4->tokenizer().is_stop_token(tok) || g4->tokenizer().is_special_token(tok);
                });
                eng->gemma4->set_drafter(eng->gemma4_lookup.get());
            }
            return eng.release();
        }

#if STRIX_HAS_VULKAN
        eng->impl.speculator.set_prompt_lookup(enable_prompt_lookup, lookup_max, 3);
        eng->impl.enable_prefix_cache = !opts.cache_disk_dir.empty();

        std::string err;
        if (!eng->impl.runner.init(opts, params->model_gguf_path, &err)) {
            write_err(err_buf, err_buf_len, err.empty() ? "Qwen4Runner::init failed." : err);
            return nullptr;
        }
        if (eng->impl.runner.is_nemochonk() && (params->lookup_max <= 0 || params->lookup_max == 6)) {
            eng->impl.speculator.set_prompt_lookup(enable_prompt_lookup, 4, 3);
        }

        const bool both_drafters = eng->impl.runner.dflash2().valid() && opts.use_mtp && eng->impl.runner.weights().has_mtp_layer;
        opts.hybrid_router = (params->use_hybrid_router >= 0) ? (params->use_hybrid_router != 0) : both_drafters;
        eng->impl.speculator.set_hybrid_router(opts.hybrid_router, opts.drafter_long_ctx);

        eng->steer_thinking_only = params->steer_thinking_only != 0;
        if (params->steer_path && params->steer_path[0] != '\0') {
            const int n_steer = eng->impl.runner.load_steering_file(params->steer_path);
            if (n_steer <= 0) {
                write_err(err_buf, err_buf_len, std::string("strix_load: failed to load steer_path: ") + params->steer_path);
                return nullptr;
            }
            eng->impl.runner.set_prefix_steer_tag(eng->steer_thinking_only ? 0u : 1u);
        }

        return eng.release();
#else
        write_err(err_buf, err_buf_len,
                  "strix_load: Vulkan backend disabled (STRIX_HAS_VULKAN=0) and architecture '" +
                  arch + "' requires Vulkan.");
        return nullptr;
#endif
    } catch (const std::exception& ex) {
        write_err(err_buf, err_buf_len, ex.what());
        return nullptr;
    } catch (...) {
        write_err(err_buf, err_buf_len, "Unknown C++ exception in strix_load.");
        return nullptr;
    }
}

STRIX_API void strix_free(strix_engine_t* engine) {
    if (!engine) return;
    try {
        if (engine->is_gemma4 && engine->gemma4) {
            engine->gemma4->destroy();
        }
#if STRIX_HAS_VULKAN
        else {
            engine->impl.runner.destroy();
        }
#endif
    } catch (...) {
    }
    delete engine;
}

STRIX_API void strix_reset(strix_engine_t* engine) {
    if (!engine) return;
    if (engine->is_gemma4 && engine->gemma4) {
        engine->gemma4->reset();
    }
#if STRIX_HAS_VULKAN
    else {
        engine->impl.runner.reset();
        engine->impl.speculator.reset_stats();
    }
#endif
}

STRIX_API int32_t strix_prefill(strix_engine_t* engine,
                      const int32_t* tokens,
                      int32_t n_tokens,
                      int32_t start_pos,
                      float* out_logits) {
    if (!engine || (!tokens && n_tokens > 0) || n_tokens < 0) return -1;
    if (n_tokens == 0) return 0;
    try {
        if (engine->is_gemma4 && engine->gemma4) {
            return engine->gemma4->prefill(tokens, n_tokens, start_pos, out_logits, /*compute_logits=*/(out_logits != nullptr)) ? 0 : -2;
        }
#if STRIX_HAS_VULKAN
        return engine->impl.runner.prefill(tokens, n_tokens, start_pos, out_logits) ? 0 : -2;
#else
        return -2;
#endif
    } catch (...) {
        return -3;
    }
}

STRIX_API int32_t strix_step(strix_engine_t* engine,
                   int32_t token_id,
                   int32_t pos,
                   const strix_gen_params_t* gen_params,
                   int32_t* out_tokens,
                   int32_t max_out,
                   float* out_logits) {
    if (!engine || !out_tokens || max_out <= 0) return -1;
    try {
        strix_gen_params_t gp{};
        if (gen_params) {
            gp = *gen_params;
        } else {
            strix_default_gen_params(&gp);
        }
        if (engine->is_gemma4 && engine->gemma4) {
            return engine->gemma4->step(token_id, pos, gp, out_tokens, max_out, out_logits);
        }
#if STRIX_HAS_VULKAN
        if (gp.seed != 0) {
            engine->impl.rng_state = gp.seed;
        }
        apply_thinking_steering(engine, gp.enable_thinking);

        if (engine->impl.runner.options().use_mtp && max_out > 1 && engine->impl.runner.weights().has_mtp_layer) {
            return engine->impl.speculator.step(
                token_id, pos, gp, &engine->impl.rng_state, out_tokens, max_out, out_logits);
        }

        const int32_t greedy_tok = engine->impl.runner.forward_single(token_id, pos, out_logits, true);
        if (greedy_tok < 0) return -2;

        if (gp.temperature <= 1e-6f || gp.top_k == 1) {
            out_tokens[0] = greedy_tok;
        } else {
            const float* logits = out_logits
                ? out_logits
                : static_cast<const float*>(engine->impl.runner.scratch().logits.host_ptr);
            out_tokens[0] = strix::avx512::sample_top_k_top_p(
                logits, engine->impl.runner.config().vocab_size,
                gp.temperature, gp.top_k, gp.top_p, &engine->impl.rng_state);
        }
        return 1;
#else
        (void)token_id; (void)pos; (void)out_logits;
        return -2;
#endif
    } catch (...) {
        return -3;
    }
}

STRIX_API int32_t strix_generate(strix_engine_t* engine,
                       const int32_t* prompt_tokens,
                       int32_t n_prompt,
                       const strix_gen_params_t* gen_params,
                       strix_token_cb_t callback,
                       void* user_data,
                       strix_metrics_t* out_metrics) {
    if (!engine || !prompt_tokens || n_prompt <= 0) return -1;
    try {
        strix_gen_params_t gp{};
        if (gen_params) {
            gp = *gen_params;
        } else {
            strix_default_gen_params(&gp);
        }
        if (engine->is_gemma4 && engine->gemma4) {
            return engine->gemma4->generate(prompt_tokens, n_prompt, gp, callback, user_data, out_metrics);
        }
#if STRIX_HAS_VULKAN
        apply_thinking_steering(engine, gp.enable_thinking);
        return engine->impl.generate(prompt_tokens, n_prompt, gp, callback, user_data, out_metrics);
#else
        (void)callback; (void)user_data; (void)out_metrics;
        return -2;
#endif
    } catch (...) {
        return -3;
    }
}

STRIX_API int32_t strix_prefill_embeddings(strix_engine_t* engine,
                                           const float* embeddings,
                                           int32_t n_tokens,
                                           int32_t start_pos,
                                           float* out_logits) {
    if (!engine || (!embeddings && n_tokens > 0) || n_tokens < 0 || start_pos < 0) return -1;
    if (n_tokens == 0) return 0;
    try {
        if (engine->is_gemma4 && engine->gemma4) {
            return engine->gemma4->prefill_embeddings(embeddings, n_tokens, start_pos, out_logits,
                                                      /*compute_logits=*/(out_logits != nullptr)) ? 0 : -2;
        }
        return -2;
    } catch (...) {
        return -3;
    }
}

STRIX_API int32_t strix_encode_image_tokens(strix_engine_t* engine,
                                            const float* soft_tokens,
                                            int32_t n_tokens,
                                            int32_t start_pos) {
    if (!engine || !soft_tokens || n_tokens <= 0 || start_pos < 0) return -1;
    try {
        if (engine->is_gemma4 && engine->gemma4) {
            return engine->gemma4->encode_image_tokens(soft_tokens, n_tokens, start_pos, nullptr) ? 0 : -2;
        }
        return -2;
    } catch (...) {
        return -3;
    }
}

STRIX_API int32_t strix_encode_audio_tokens(strix_engine_t* engine,
                                            const float* soft_tokens,
                                            int32_t n_tokens,
                                            int32_t start_pos) {
    if (!engine || !soft_tokens || n_tokens <= 0 || start_pos < 0) return -1;
    try {
        if (engine->is_gemma4 && engine->gemma4) {
            return engine->gemma4->encode_audio_tokens(soft_tokens, n_tokens, start_pos, nullptr) ? 0 : -2;
        }
        return -2;
    } catch (...) {
        return -3;
    }
}

STRIX_API int32_t strix_vocab_size(const strix_engine_t* engine) {
    if (!engine) return 0;
    if (engine->is_gemma4 && engine->gemma4) return engine->gemma4->config().vocab_size;
#if STRIX_HAS_VULKAN
    return engine->impl.runner.config().vocab_size;
#else
    return 0;
#endif
}

STRIX_API int32_t strix_eos_token(const strix_engine_t* engine) {
    if (!engine) return 248046;
    if (engine->is_gemma4 && engine->gemma4) return engine->gemma4->tokenizer().eos_id();
#if STRIX_HAS_VULKAN
    return engine->impl.runner.tokenizer().eos_id();
#else
    return 248046;
#endif
}

STRIX_API int32_t strix_encode(const strix_engine_t* engine,
                     const char* utf8_text,
                     int32_t parse_special,
                     int32_t* out_ids,
                     int32_t max_ids) {
    if (!engine || !utf8_text) return -1;
    try {
#if STRIX_HAS_VULKAN
        const auto& tok = (engine->is_gemma4 && engine->gemma4)
            ? engine->gemma4->tokenizer()
            : engine->impl.runner.tokenizer();
#else
        if (!engine->is_gemma4 || !engine->gemma4) return -2;
        const auto& tok = engine->gemma4->tokenizer();
#endif
        auto ids = tok.encode(utf8_text, parse_special != 0);
        const int32_t total = static_cast<int32_t>(ids.size());
        if (!out_ids || max_ids <= 0) return total;
        const int32_t n = std::min(total, max_ids);
        std::memcpy(out_ids, ids.data(), static_cast<size_t>(n) * sizeof(int32_t));
        return n;
    } catch (...) {
        return -2;
    }
}

STRIX_API int32_t strix_decode(const strix_engine_t* engine,
                     const int32_t* ids,
                     int32_t n_ids,
                     char* out_utf8,
                     int32_t max_bytes) {
    if (!engine || (!ids && n_ids > 0) || n_ids < 0) return -1;
    try {
#if STRIX_HAS_VULKAN
        const auto& tok = (engine->is_gemma4 && engine->gemma4)
            ? engine->gemma4->tokenizer()
            : engine->impl.runner.tokenizer();
#else
        if (!engine->is_gemma4 || !engine->gemma4) return -2;
        const auto& tok = engine->gemma4->tokenizer();
#endif
        std::string s = tok.decode(ids, static_cast<size_t>(n_ids), false);
        const int32_t total = static_cast<int32_t>(s.size());
        if (!out_utf8 || max_bytes <= 0) return total;
        const int32_t n = std::min(total, max_bytes - 1);
        std::memcpy(out_utf8, s.data(), static_cast<size_t>(n));
        out_utf8[n] = '\0';
        return n;
    } catch (...) {
        return -2;
    }
}

STRIX_API const char* strix_version(void) {
    return STRIX_VERSION_STRING;
}

STRIX_API int32_t strix_abi_version(void) {
    return STRIX_ABI_VERSION;
}

STRIX_API strix_grammar_t* strix_grammar_compile_for_engine(const strix_engine_t* engine,
                                                            const char* spec_utf8,
                                                            size_t spec_len,
                                                            const strix_grammar_options_t* opts,
                                                            int32_t* out_err_code,
                                                            char* err_buf,
                                                            size_t err_buf_len) {
    if (!engine) {
        if (out_err_code) *out_err_code = STRIX_GRAMMAR_ERR_INVALID_ARG;
        write_err(err_buf, err_buf_len, "strix_grammar_compile_for_engine: engine is required.");
        return nullptr;
    }
    try {
        strix_grammar_options_t eff{};
        if (opts) {
            if (opts->struct_size != 0 && opts->struct_size != static_cast<uint32_t>(sizeof(strix_grammar_options_t))) {
                if (out_err_code) *out_err_code = STRIX_GRAMMAR_ERR_INVALID_ARG;
                write_err(err_buf, err_buf_len, "strix_grammar_compile_for_engine: options struct_size mismatch.");
                return nullptr;
            }
            eff = *opts;
        } else {
            strix_grammar_default_options(&eff);
        }

#if STRIX_HAS_VULKAN
        const auto& tok = (engine->is_gemma4 && engine->gemma4)
            ? engine->gemma4->tokenizer()
            : engine->impl.runner.tokenizer();
#else
        if (!engine->is_gemma4 || !engine->gemma4) {
            if (out_err_code) *out_err_code = STRIX_GRAMMAR_ERR_BACKEND;
            write_err(err_buf, err_buf_len, "strix_grammar_compile_for_engine: engine backend unavailable.");
            return nullptr;
        }
        const auto& tok = engine->gemma4->tokenizer();
#endif
        strix::GrammarCompileResult res{};
        auto gc = strix::GrammarConstraint::compile_for_tokenizer(tok, spec_utf8, spec_len, eff, &res);
        if (out_err_code) *out_err_code = res.error_code;
        if (!gc) {
            write_err(err_buf, err_buf_len, res.error_message);
            return nullptr;
        }
        return strix::wrap_grammar(std::move(gc));
    } catch (const std::exception& ex) {
        if (out_err_code) *out_err_code = STRIX_GRAMMAR_ERR_BACKEND;
        write_err(err_buf, err_buf_len, ex.what());
        return nullptr;
    } catch (...) {
        if (out_err_code) *out_err_code = STRIX_GRAMMAR_ERR_BACKEND;
        write_err(err_buf, err_buf_len, "Unknown C++ exception in strix_grammar_compile_for_engine.");
        return nullptr;
    }
}

STRIX_API int32_t strix_set_grammar(strix_engine_t* engine, strix_grammar_t* grammar) {
    if (!engine) return -1;
    engine->active_grammar = grammar;
    strix::GrammarConstraint* gc = strix::unwrap_grammar(grammar);
    if (engine->is_gemma4 && engine->gemma4) {
        engine->gemma4->set_grammar(gc);
    }
#if STRIX_HAS_VULKAN
    else {
        engine->impl.grammar       = gc;
        engine->impl.grammar_state = gc ? gc->initial_state() : strix::GrammarConstraint::kInvalidState;
        engine->impl.speculator.set_grammar(gc, engine->impl.grammar_state);
    }
#endif
    return 0;
}

STRIX_API strix_grammar_t* strix_get_grammar(const strix_engine_t* engine) {
    return engine ? engine->active_grammar : nullptr;
}

// Force linker retention of exported NemoChonk MoE & Pillar 25 Grammar C ABI symbols from static archives.
#if defined(_MSC_VER)
static const void* const kStrixM5SymbolAnchors[] = {
#else
__attribute__((used)) static const void* const kStrixM5SymbolAnchors[] = {
#endif
    reinterpret_cast<const void*>(&strix_m5_open_dir),
    reinterpret_cast<const void*>(&strix_m5_has_layer),
    reinterpret_cast<const void*>(&strix_m5_close_all),
    reinterpret_cast<const void*>(&strix_m5_forward_moe_task),
    reinterpret_cast<const void*>(&strix_grammar_default_options),
    reinterpret_cast<const void*>(&strix_grammar_compile),
    reinterpret_cast<const void*>(&strix_grammar_compile_for_engine),
    reinterpret_cast<const void*>(&strix_grammar_free),
    reinterpret_cast<const void*>(&strix_grammar_vocab_size),
    reinterpret_cast<const void*>(&strix_grammar_mask_words),
    reinterpret_cast<const void*>(&strix_grammar_backend_name),
    reinterpret_cast<const void*>(&strix_grammar_initial_state),
    reinterpret_cast<const void*>(&strix_grammar_is_dormant),
    reinterpret_cast<const void*>(&strix_grammar_is_accepting),
    reinterpret_cast<const void*>(&strix_grammar_next_mask),
    reinterpret_cast<const void*>(&strix_grammar_advance),
    reinterpret_cast<const void*>(&strix_grammar_apply_bitmask_f32),
    reinterpret_cast<const void*>(&strix_grammar_cache_stats),
    reinterpret_cast<const void*>(&strix_grammar_cache_set_capacity),
    reinterpret_cast<const void*>(&strix_grammar_cache_clear),
    reinterpret_cast<const void*>(&strix_set_grammar),
    reinterpret_cast<const void*>(&strix_get_grammar),
};

} // extern "C"
