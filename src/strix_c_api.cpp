#include "strix/strix_api.h"
#include "strix/avx512_kernels.h"
#include "strix/nemochonk_moe.h"
#include "engine_internal.h"

#include <algorithm>
#include <concepts>
#include <cstring>
#include <exception>
#include <memory>
#include <string>

static_assert(sizeof(strix_load_params_t) == 168, "strix_load_params_t ABI v2 must be 168 bytes");
static_assert(sizeof(strix_gen_params_t) == 32, "strix_gen_params_t ABI v2 must be 32 bytes");
static_assert(offsetof(strix_gen_params_t, max_think_tokens) == 28, "strix_gen_params_t::max_think_tokens must occupy offset 28");

struct strix_engine_t {
    strix::StrixEngineImpl impl;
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
    if (!engine || !engine->impl.runner.steering_enabled()) return;
    if (engine->steer_thinking_only) {
        const bool want_pause = (enable_thinking == 0);
        engine->impl.runner.set_steering_paused(want_pause);
        engine->impl.runner.set_prefix_steer_tag(want_pause ? 0u : 1u);
    } else {
        engine->impl.runner.set_steering_paused(false);
        engine->impl.runner.set_prefix_steer_tag(1u);
    }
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

        const bool enable_prompt_lookup = (params->use_prompt_lookup >= 0) ? (params->use_prompt_lookup != 0) : opts.use_mtp;
        const int32_t lookup_max = params->lookup_max > 0 ? std::clamp<int32_t>(params->lookup_max, 3, 7) : 6;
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
        engine->impl.runner.destroy();
    } catch (...) {
    }
    delete engine;
}

STRIX_API void strix_reset(strix_engine_t* engine) {
    if (!engine) return;
    engine->impl.runner.reset();
    engine->impl.speculator.reset_stats();
}

STRIX_API int32_t strix_prefill(strix_engine_t* engine,
                      const int32_t* tokens,
                      int32_t n_tokens,
                      int32_t start_pos,
                      float* out_logits) {
    if (!engine || (!tokens && n_tokens > 0) || n_tokens < 0) return -1;
    if (n_tokens == 0) return 0;
    try {
        return engine->impl.runner.prefill(tokens, n_tokens, start_pos, out_logits) ? 0 : -2;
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
        apply_thinking_steering(engine, gp.enable_thinking);
        return engine->impl.generate(prompt_tokens, n_prompt, gp, callback, user_data, out_metrics);
    } catch (...) {
        return -3;
    }
}

STRIX_API int32_t strix_vocab_size(const strix_engine_t* engine) {
    if (!engine) return 0;
    return engine->impl.runner.config().vocab_size;
}

STRIX_API int32_t strix_eos_token(const strix_engine_t* engine) {
    if (!engine) return 248046;
    return engine->impl.runner.tokenizer().eos_id();
}

STRIX_API int32_t strix_encode(const strix_engine_t* engine,
                     const char* utf8_text,
                     int32_t parse_special,
                     int32_t* out_ids,
                     int32_t max_ids) {
    if (!engine || !utf8_text) return -1;
    try {
        auto ids = engine->impl.runner.tokenizer().encode(utf8_text, parse_special != 0);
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
        std::string s = engine->impl.runner.tokenizer().decode(ids, static_cast<size_t>(n_ids), false);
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

// Force linker retention of exported NemoChonk MoE C ABI symbols from static strix_engine archive.
#if defined(_MSC_VER)
static const void* const kStrixM5SymbolAnchors[] = {
#else
__attribute__((used)) static const void* const kStrixM5SymbolAnchors[] = {
#endif
    reinterpret_cast<const void*>(&strix_m5_open_dir),
    reinterpret_cast<const void*>(&strix_m5_has_layer),
    reinterpret_cast<const void*>(&strix_m5_close_all),
    reinterpret_cast<const void*>(&strix_m5_forward_moe_task),
};

} // extern "C"
