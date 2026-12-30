#include "strix/strix_api.h"
#include "strix/nemochonk_moe.h"

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>

namespace {

int g_failures = 0;

#define EXPECT_TRUE(cond, msg)                                                              \
    do {                                                                                    \
        if (!(cond)) {                                                                      \
            std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, (msg));          \
            ++g_failures;                                                                   \
        }                                                                                   \
    } while (0)

#define EXPECT_EQ_U64(actual, expected, label)                                              \
    do {                                                                                    \
        const unsigned long long a__ = static_cast<unsigned long long>(actual);             \
        const unsigned long long e__ = static_cast<unsigned long long>(expected);           \
        if (a__ != e__) {                                                                   \
            std::fprintf(stderr, "[FAIL] %s:%d: %s: got %llu, expected %llu\n",             \
                         __FILE__, __LINE__, (label), a__, e__);                            \
            ++g_failures;                                                                   \
        }                                                                                   \
    } while (0)

static_assert(STRIX_ABI_VERSION == 3, "Expected STRIX_ABI_VERSION == 3");
static_assert(sizeof(void*) == 8, "64-bit ABI expected");
static_assert(sizeof(strix_load_params_t) == 192, "strix_load_params_t must be 192 bytes");
static_assert(sizeof(strix_gen_params_t) == 32, "strix_gen_params_t must be 32 bytes");
static_assert(sizeof(strix_metrics_t) == 72, "strix_metrics_t must be 72 bytes");

void test_struct_layout_and_offsets() {
    std::printf("[test] 1. Verifying strix_load_params_t ABI v3 size and field offsets...\n");
    EXPECT_EQ_U64(sizeof(strix_load_params_t), 192u, "sizeof(strix_load_params_t)");
    EXPECT_EQ_U64(offsetof(strix_load_params_t, struct_size),          0u,   "offset(struct_size)");
    EXPECT_EQ_U64(offsetof(strix_load_params_t, device_ordinal),       4u,   "offset(device_ordinal)");
    EXPECT_EQ_U64(offsetof(strix_load_params_t, model_gguf_path),      8u,   "offset(model_gguf_path)");
    EXPECT_EQ_U64(offsetof(strix_load_params_t, engram_gguf_path),     16u,  "offset(engram_gguf_path)");
    EXPECT_EQ_U64(offsetof(strix_load_params_t, mtp_gguf_path),        24u,  "offset(mtp_gguf_path)");
    EXPECT_EQ_U64(offsetof(strix_load_params_t, shortlist_path),       32u,  "offset(shortlist_path)");
    EXPECT_EQ_U64(offsetof(strix_load_params_t, csv_svd_path),         40u,  "offset(csv_svd_path)");
    EXPECT_EQ_U64(offsetof(strix_load_params_t, shader_dir),           48u,  "offset(shader_dir)");
    EXPECT_EQ_U64(offsetof(strix_load_params_t, dflash2_gguf_path),    56u,  "offset(dflash2_gguf_path)");
    EXPECT_EQ_U64(offsetof(strix_load_params_t, cache_disk_dir),       64u,  "offset(cache_disk_dir)");
    EXPECT_EQ_U64(offsetof(strix_load_params_t, steer_path),           72u,  "offset(steer_path)");
    EXPECT_EQ_U64(offsetof(strix_load_params_t, max_seq_len),          80u,  "offset(max_seq_len)");
    EXPECT_EQ_U64(offsetof(strix_load_params_t, max_batch),            84u,  "offset(max_batch)");
    EXPECT_EQ_U64(offsetof(strix_load_params_t, use_mtp),              88u,  "offset(use_mtp)");
    EXPECT_EQ_U64(offsetof(strix_load_params_t, mtp_depth),            92u,  "offset(mtp_depth)");
    EXPECT_EQ_U64(offsetof(strix_load_params_t, use_tree_mtp),         96u,  "offset(use_tree_mtp)");
    EXPECT_EQ_U64(offsetof(strix_load_params_t, use_csv_svd),          100u, "offset(use_csv_svd)");
    EXPECT_EQ_U64(offsetof(strix_load_params_t, use_cpu_shortlist),    104u, "offset(use_cpu_shortlist)");
    EXPECT_EQ_U64(offsetof(strix_load_params_t, adaptive_k_threshold), 108u, "offset(adaptive_k_threshold)");
    EXPECT_EQ_U64(offsetof(strix_load_params_t, adaptive_k_min),       112u, "offset(adaptive_k_min)");
    EXPECT_EQ_U64(offsetof(strix_load_params_t, moe_spec_budget),      116u, "offset(moe_spec_budget)");
    EXPECT_EQ_U64(offsetof(strix_load_params_t, use_int8_kv),          120u, "offset(use_int8_kv)");
    EXPECT_EQ_U64(offsetof(strix_load_params_t, use_engram_direct),    124u, "offset(use_engram_direct)");
    EXPECT_EQ_U64(offsetof(strix_load_params_t, use_hadamard),         128u, "offset(use_hadamard)");
    EXPECT_EQ_U64(offsetof(strix_load_params_t, use_prompt_lookup),    132u, "offset(use_prompt_lookup)");
    EXPECT_EQ_U64(offsetof(strix_load_params_t, lookup_max),           136u, "offset(lookup_max)");
    EXPECT_EQ_U64(offsetof(strix_load_params_t, dflash2_q8),           140u, "offset(dflash2_q8)");
    EXPECT_EQ_U64(offsetof(strix_load_params_t, dflash2_depth),        144u, "offset(dflash2_depth)");
    EXPECT_EQ_U64(offsetof(strix_load_params_t, use_hybrid_router),    148u, "offset(use_hybrid_router)");
    EXPECT_EQ_U64(offsetof(strix_load_params_t, drafter_long_ctx),     152u, "offset(drafter_long_ctx)");
    EXPECT_EQ_U64(offsetof(strix_load_params_t, cache_disk_gb),        156u, "offset(cache_disk_gb)");
    EXPECT_EQ_U64(offsetof(strix_load_params_t, steer_thinking_only),  160u, "offset(steer_thinking_only)");
    EXPECT_EQ_U64(offsetof(strix_load_params_t, moe_cpu_layers),       164u, "offset(moe_cpu_layers)");
    EXPECT_EQ_U64(offsetof(strix_load_params_t, arena_budget_mb),      168u, "offset(arena_budget_mb)");
    EXPECT_EQ_U64(offsetof(strix_load_params_t, vram_expert_budget_mb),172u, "offset(vram_expert_budget_mb)");
    EXPECT_EQ_U64(offsetof(strix_load_params_t, enable_async_prefetch),176u, "offset(enable_async_prefetch)");
    EXPECT_EQ_U64(offsetof(strix_load_params_t, reserved_tier_flags),  180u, "offset(reserved_tier_flags)");
    EXPECT_EQ_U64(offsetof(strix_load_params_t, gmoe_profile_path),    184u, "offset(gmoe_profile_path)");

    EXPECT_EQ_U64(sizeof(strix_gen_params_t), 32u, "sizeof(strix_gen_params_t)");
    EXPECT_EQ_U64(offsetof(strix_gen_params_t, max_think_tokens), 28u, "offset(max_think_tokens)");
    EXPECT_EQ_U64(sizeof(strix_metrics_t), 72u, "sizeof(strix_metrics_t)");
}

#ifndef STRIX_C_API_LAYOUT_ONLY
void test_abi_version_and_defaults() {
    std::printf("[test] 2. Verifying strix_abi_version, strix_version, and default params...\n");
    EXPECT_TRUE(strix_abi_version() == STRIX_ABI_VERSION, "strix_abi_version() must equal STRIX_ABI_VERSION");
    EXPECT_TRUE(strix_m5_has_layer(-1) == 0, "strix_m5_has_layer(-1) must return 0");
    const char* ver = strix_version();
    EXPECT_TRUE(ver != nullptr && std::strcmp(ver, STRIX_VERSION_STRING) == 0, "strix_version() matches STRIX_VERSION_STRING");

    strix_load_params_t lp{};
    std::memset(&lp, 0xAA, sizeof(lp));
    strix_default_load_params(&lp);

    EXPECT_EQ_U64(lp.struct_size, sizeof(strix_load_params_t), "default struct_size");
    EXPECT_TRUE(lp.model_gguf_path == nullptr, "default model_gguf_path is null");
    EXPECT_TRUE(lp.dflash2_gguf_path == nullptr, "default dflash2_gguf_path is null");
    EXPECT_TRUE(lp.cache_disk_dir == nullptr, "default cache_disk_dir is null");
    EXPECT_TRUE(lp.steer_path == nullptr, "default steer_path is null");
    EXPECT_TRUE(lp.device_ordinal == 0, "default device_ordinal == 0");
    EXPECT_TRUE(lp.max_seq_len == 8192, "default max_seq_len == 8192");
    EXPECT_TRUE(lp.max_batch == 512, "default max_batch == 512");
    EXPECT_TRUE(lp.use_mtp == 1, "default use_mtp == 1");
    EXPECT_TRUE(lp.mtp_depth == 2, "default mtp_depth == 2");
    EXPECT_TRUE(lp.use_int8_kv == 0, "default use_int8_kv == 0");
    EXPECT_TRUE(lp.use_engram_direct == -1, "default use_engram_direct == -1");
    EXPECT_TRUE(lp.use_hadamard == 0, "default use_hadamard == 0");
    EXPECT_TRUE(lp.use_prompt_lookup == -1, "default use_prompt_lookup == -1");
    EXPECT_TRUE(lp.lookup_max == 6, "default lookup_max == 6");
    EXPECT_TRUE(lp.dflash2_q8 == 2, "default dflash2_q8 == 2");
    EXPECT_TRUE(lp.dflash2_depth == 5, "default dflash2_depth == 5");
    EXPECT_TRUE(lp.use_hybrid_router == -1, "default use_hybrid_router == -1");
    EXPECT_TRUE(lp.drafter_long_ctx == 8192, "default drafter_long_ctx == 8192");
    EXPECT_TRUE(lp.cache_disk_gb == 64, "default cache_disk_gb == 64");
    EXPECT_TRUE(lp.steer_thinking_only == 0, "default steer_thinking_only == 0");
    EXPECT_TRUE(lp.moe_cpu_layers == 0, "default moe_cpu_layers == 0");
    EXPECT_TRUE(lp.arena_budget_mb == 0u, "default arena_budget_mb == 0");
    EXPECT_TRUE(lp.vram_expert_budget_mb == 0u, "default vram_expert_budget_mb == 0");
    EXPECT_TRUE(lp.enable_async_prefetch == 1u, "default enable_async_prefetch == 1");
    EXPECT_TRUE(lp.reserved_tier_flags == 0u, "default reserved_tier_flags == 0");
    EXPECT_TRUE(lp.gmoe_profile_path == nullptr, "default gmoe_profile_path is null");

    strix_gen_params_t gp{};
    strix_default_gen_params(&gp);
    EXPECT_TRUE(gp.max_tokens == 512, "default gen max_tokens == 512");
    EXPECT_TRUE(gp.top_k == 20, "default gen top_k == 20");
    EXPECT_TRUE(gp.enable_thinking == 0, "default gen enable_thinking == 0");
    EXPECT_TRUE(gp.max_think_tokens == 0, "default gen max_think_tokens == 0");
}

void test_load_guards() {
    std::printf("[test] 3. Verifying strix_load struct_size and required-path guards...\n");
    char err[512] = {};

    // Null params guard
    EXPECT_TRUE(strix_load(nullptr, err, sizeof(err)) == nullptr, "strix_load(nullptr) fails");
    EXPECT_TRUE(std::strlen(err) > 0, "strix_load(nullptr) populates err_buf");

    // Zero / mismatched struct_size guard
    strix_load_params_t bad{};
    strix_default_load_params(&bad);
    bad.model_gguf_path = "dummy.gguf";
    bad.struct_size = 0;
    std::memset(err, 0, sizeof(err));
    EXPECT_TRUE(strix_load(&bad, err, sizeof(err)) == nullptr, "strix_load rejects struct_size == 0");
    EXPECT_TRUE(std::strstr(err, "struct_size") != nullptr, "error mentions struct_size");

    bad.struct_size = 120; // e.g. ABI v1 size
    std::memset(err, 0, sizeof(err));
    EXPECT_TRUE(strix_load(&bad, err, sizeof(err)) == nullptr, "strix_load rejects struct_size == 120");
    EXPECT_TRUE(std::strstr(err, "struct_size") != nullptr, "error mentions struct_size mismatch");

    bad.struct_size = 168; // ABI v2 size
    std::memset(err, 0, sizeof(err));
    EXPECT_TRUE(strix_load(&bad, err, sizeof(err)) == nullptr, "strix_load rejects struct_size == 168 (ABI v2)");
    EXPECT_TRUE(std::strstr(err, "struct_size") != nullptr, "error mentions struct_size mismatch for v2");

    // Non-zero reserved_tier_flags guard
    strix_load_params_t bad_flags{};
    strix_default_load_params(&bad_flags);
    bad_flags.model_gguf_path = "dummy.gguf";
    bad_flags.reserved_tier_flags = 1u;
    std::memset(err, 0, sizeof(err));
    EXPECT_TRUE(strix_load(&bad_flags, err, sizeof(err)) == nullptr, "strix_load rejects non-zero reserved_tier_flags");
    EXPECT_TRUE(std::strstr(err, "reserved_tier_flags") != nullptr, "error mentions reserved_tier_flags");

    // Missing model_gguf_path guard
    strix_load_params_t missing_path{};
    strix_default_load_params(&missing_path);
    std::memset(err, 0, sizeof(err));
    EXPECT_TRUE(strix_load(&missing_path, err, sizeof(err)) == nullptr, "strix_load rejects null model_gguf_path");
    EXPECT_TRUE(std::strstr(err, "model_gguf_path") != nullptr, "error mentions model_gguf_path");

    // STRIXM5 header overflow / truncated data_offset guard
    EXPECT_TRUE(strix_m5_open_dir(nullptr, err, sizeof(err)) < 0, "strix_m5_open_dir rejects nullptr");
    EXPECT_TRUE(strix_m5_open_dir("", err, sizeof(err)) < 0, "strix_m5_open_dir rejects empty path");
    strix_m5_forward_moe_task(0, nullptr, nullptr, nullptr, 1, nullptr, -1, 1); // must safely no-op on bad ith/ptrs

    // Multimodal C ABI v3 guards
    float dummy_emb[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    EXPECT_TRUE(strix_prefill_embeddings(nullptr, dummy_emb, 1, 0, nullptr) == -1, "strix_prefill_embeddings rejects nullptr engine");
    EXPECT_TRUE(strix_encode_image_tokens(nullptr, dummy_emb, 1, 0) == -1, "strix_encode_image_tokens rejects nullptr engine");
    EXPECT_TRUE(strix_encode_audio_tokens(nullptr, dummy_emb, 1, 0) == -1, "strix_encode_audio_tokens rejects nullptr engine");

    // Pillar 25 Grammar C-ABI export smoke test
    strix_grammar_options_t gopts{};
    strix_grammar_default_options(&gopts);
    EXPECT_EQ_U64(gopts.struct_size, sizeof(strix_grammar_options_t), "grammar default struct_size");
    EXPECT_TRUE(gopts.compile_timeout_ms == 250, "grammar default timeout 250ms");
    EXPECT_TRUE(gopts.max_recursion_depth == 16, "grammar default max_recursion_depth 16");
    EXPECT_TRUE(strix_set_grammar(nullptr, nullptr) == -1, "strix_set_grammar rejects nullptr engine");
    EXPECT_TRUE(strix_get_grammar(nullptr) == nullptr, "strix_get_grammar(nullptr) returns nullptr");
    int32_t gerr = 0;
    EXPECT_TRUE(strix_grammar_compile_for_engine(nullptr, "{}", 2, &gopts, &gerr, err, sizeof(err)) == nullptr,
                "strix_grammar_compile_for_engine rejects nullptr engine");
    EXPECT_TRUE(gerr == STRIX_GRAMMAR_ERR_INVALID_ARG, "compile_for_engine sets INVALID_ARG");

    const char* mini_vocab[] = {"{", "\"ok\"", ":", "true", "}"};
    const char* mini_schema = R"({"type":"object","properties":{"ok":{"type":"boolean"}},"required":["ok"],"additionalProperties":false})";
    gopts.tokenizer_id = "test-c-api-mini";
    strix_grammar_t* g = strix_grammar_compile(mini_schema, std::strlen(mini_schema), mini_vocab, nullptr, 5, &gopts, &gerr, err, sizeof(err));
    EXPECT_TRUE(g != nullptr && gerr == STRIX_GRAMMAR_OK, "strix_grammar_compile via DLL succeeds");
    if (g) {
        EXPECT_TRUE(strix_grammar_vocab_size(g) == 5, "grammar vocab_size == 5");
        EXPECT_TRUE(strix_grammar_mask_words(g) == 1, "grammar mask_words == 1");
        EXPECT_TRUE(std::strcmp(strix_grammar_backend_name(g), "cleanroom") == 0, "cleanroom fallback backend");
        strix_grammar_state_t st = strix_grammar_initial_state(g);
        EXPECT_TRUE(st != STRIX_GRAMMAR_INVALID_STATE, "valid initial state");
        EXPECT_TRUE(strix_grammar_is_dormant(g, st) == 0, "initially armed");
        uint32_t mask[1] = {0u};
        EXPECT_TRUE(strix_grammar_next_mask(g, st, mask, 1) == STRIX_GRAMMAR_OK, "next_mask ok");
        EXPECT_TRUE((mask[0] & 1u) != 0u && (mask[0] & 2u) == 0u, "only '{' legal at root");
        float logits[5] = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f};
        EXPECT_TRUE(strix_grammar_apply_bitmask_f32(logits, 5, mask, 1) == STRIX_GRAMMAR_OK, "apply_bitmask_f32 ok");
        EXPECT_TRUE(logits[0] == 1.0f && logits[1] < -1e30f, "masked logits set to -inf");
        for (int32_t tok = 0; tok < 5; ++tok) {
            st = strix_grammar_advance(g, st, tok);
            EXPECT_TRUE(st != STRIX_GRAMMAR_INVALID_STATE, "advance sequence ok");
        }
        EXPECT_TRUE(strix_grammar_is_accepting(g, st) == 1, "complete JSON object accepting");
        strix_grammar_free(g);
    }
    strix_grammar_cache_stats_t cstats{};
    strix_grammar_cache_stats(&cstats);
    EXPECT_TRUE(cstats.capacity == 64u, "default LRU capacity 64");
    strix_grammar_cache_set_capacity(64u);
    strix_grammar_cache_clear();
}
#endif

} // namespace

int main() {
    test_struct_layout_and_offsets();
#ifndef STRIX_C_API_LAYOUT_ONLY
    test_abi_version_and_defaults();
    test_load_guards();
#endif
    if (g_failures == 0) {
        std::printf("[PASS] test_c_api all checks passed!\n");
        return 0;
    }
    std::fprintf(stderr, "[FAIL] test_c_api had %d failure(s).\n", g_failures);
    return 1;
}
