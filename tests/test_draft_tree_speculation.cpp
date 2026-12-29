#include "strix/dflash2.h"
#include "strix/gemma4_model.h"
#include "strix/speculative_drafter.h"
#include "strix/vk_runtime.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <numeric>
#include <string>
#include <vector>

#ifndef STRIX_DEFAULT_SHADER_DIR
#define STRIX_DEFAULT_SHADER_DIR "shaders"
#endif

namespace fs = std::filesystem;

namespace {

int g_failures = 0;

#define EXPECT_TRUE(cond, msg)                                                              \
    do {                                                                                    \
        if (!(cond)) {                                                                      \
            std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, (msg));          \
            ++g_failures;                                                                   \
        }                                                                                   \
    } while (0)

#define EXPECT_NEAR(a, b, tol, label)                                                       \
    do {                                                                                    \
        const float _va = (a);                                                              \
        const float _vb = (b);                                                              \
        const float _diff = std::fabs(_va - _vb);                                           \
        if (!(_diff <= (tol)) || std::isnan(_va) != std::isnan(_vb)) {                      \
            std::fprintf(stderr, "[FAIL] %s:%d: %s got=%.7g ref=%.7g diff=%.7g tol=%.7g\n", \
                         __FILE__, __LINE__, (label), _va, _vb, _diff, (tol));              \
            ++g_failures;                                                                   \
        }                                                                                   \
    } while (0)

// Minimal IEEE-754 FP16 helpers for Vulkan F16 KV test
uint16_t f32_to_f16(float f) {
    uint32_t x = 0;
    std::memcpy(&x, &f, sizeof(x));
    const uint32_t sign = (x >> 16) & 0x8000u;
    int32_t exp = static_cast<int32_t>((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = x & 0x007FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return static_cast<uint16_t>(sign);
        mant |= 0x00800000u;
        return static_cast<uint16_t>(sign | (mant >> (14 - exp)));
    }
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | (mant >> 13));
}

float f16_to_f32(uint16_t h) {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp  = static_cast<uint32_t>((h >> 10) & 0x1Fu);
    const uint32_t mant = static_cast<uint32_t>(h & 0x03FFu);
    uint32_t bits = 0;
    if (exp == 0u) {
        if (mant == 0u) bits = sign;
        else {
            const float f = static_cast<float>(mant) * (1.0f / 16777216.0f);
            return sign ? -f : f;
        }
    } else if (exp == 31u) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

// ============================================================================
// 1. DraftTree Topology, ancestor_mask Invariance & Rejection of Invalid Trees
// ============================================================================
void test_draft_tree_topology_and_masks() {
    std::printf("[test] 1. DraftTree (kMaxNodes=16) degenerate/chain/branching masks & cycle rejection...\n");

    // 1a. Degenerate (depth=0, 1 node)
    {
        strix::DraftTree t{};
        t.num_nodes     = 1;
        t.token_ids[0]  = 42;
        t.parent_idx[0] = -1;
        EXPECT_TRUE(t.rebuild_masks(), "degenerate 1-node tree valid");
        EXPECT_TRUE(t.is_valid(), "degenerate is_valid");
        EXPECT_TRUE(t.depth[0] == 0 && t.ancestor_mask[0] == 1u, "degenerate mask == 1");
    }

    // 1b. Chain (num_nodes=16, depth=15)
    {
        strix::DraftTree t{};
        t.num_nodes = strix::DraftTree::kMaxNodes;
        for (int i = 0; i < t.num_nodes; ++i) {
            t.token_ids[i]  = 100 + i;
            t.parent_idx[i] = i - 1;
        }
        EXPECT_TRUE(t.rebuild_masks(), "16-node chain valid");
        EXPECT_TRUE(t.is_valid(), "16-node chain is_valid");
        for (int i = 0; i < t.num_nodes; ++i) {
            const uint32_t expected_mask = (i == 15) ? 0xFFFFu : ((1u << (i + 1)) - 1u);
            EXPECT_TRUE(t.depth[i] == i, "chain depth == i");
            EXPECT_TRUE(t.ancestor_mask[i] == expected_mask, "chain ancestor_mask exact");
        }
    }

    // 1c. 16-node branching tree + fill_node_positions + path extraction
    {
        strix::DraftTree t{};
        t.num_nodes = 16;
        // Root 0 -> {1, 2, 3}; 1 -> {4, 5}; 2 -> {6, 7}; 4 -> {8, 9}; 5 -> {10}; 6 -> {11}; 8 -> {12, 13}; 12 -> {14, 15}
        const int32_t parents[16] = {-1, 0, 0, 0, 1, 1, 2, 2, 4, 4, 5, 6, 8, 8, 12, 12};
        for (int i = 0; i < 16; ++i) {
            t.parent_idx[i] = parents[i];
            t.token_ids[i]  = 1000 + i;
        }
        EXPECT_TRUE(t.rebuild_masks(), "16-node branching tree valid");
        EXPECT_TRUE(t.is_valid(), "16-node branching tree is_valid");

        int32_t pos[16]{};
        t.fill_node_positions(50, pos);
        EXPECT_TRUE(pos[0] == 50 && pos[1] == 51 && pos[2] == 51 && pos[4] == 52 && pos[14] == 55,
                    "fill_node_positions matches tree depth");
        // Verify node 14 ancestors: {0, 1, 4, 8, 12, 14}
        const uint32_t expected_14 = (1u << 0) | (1u << 1) | (1u << 4) | (1u << 8) | (1u << 12) | (1u << 14);
        EXPECT_TRUE(t.ancestor_mask[14] == expected_14, "branching ancestor_mask exact for node 14");

        // Longest accepted path extraction along 0 -> 1 -> 4 -> 8 -> 12 -> 15 + bonus 777
        int32_t target_toks[16]{};
        for (int i = 0; i < 16; ++i) target_toks[i] = 9999;
        target_toks[0]  = 1001; // matches node 1
        target_toks[1]  = 1004; // matches node 4
        target_toks[4]  = 1008; // matches node 8
        target_toks[8]  = 1012; // matches node 12
        target_toks[12] = 1015; // matches node 15
        target_toks[15] = 777;  // bonus token on leaf

        const auto res = strix::find_longest_accepted_path(t, target_toks);
        EXPECT_TRUE(res.path_len == 6, "path_len == 6");
        EXPECT_TRUE(res.accepted_draft_count == 5, "accepted_draft_count == 5");
        EXPECT_TRUE(res.path_indices[0] == 0 && res.path_indices[1] == 1 && res.path_indices[2] == 4 &&
                    res.path_indices[3] == 8 && res.path_indices[4] == 12 && res.path_indices[5] == 15,
                    "accepted path indices match branch");
        EXPECT_TRUE(res.emitted_tokens[5] == 777, "bonus leaf token emitted");
    }

    // 1d. Reject invalid / cyclic / out-of-order parent_idx
    auto expect_invalid = [&](auto mutator, const char* label) {
        strix::DraftTree bad{};
        bad.num_nodes     = 4;
        bad.parent_idx[0] = -1;
        bad.parent_idx[1] = 0;
        bad.parent_idx[2] = 1;
        bad.parent_idx[3] = 2;
        mutator(bad);
        EXPECT_TRUE(!bad.rebuild_masks(), label);
        EXPECT_TRUE(!bad.is_valid(), label);
        EXPECT_TRUE(bad.ancestor_mask[0] == 0u && bad.ancestor_mask[1] == 0u, "invalid tree clears masks");
    };
    expect_invalid([](strix::DraftTree& t) { t.num_nodes = 0; }, "reject num_nodes == 0");
    expect_invalid([](strix::DraftTree& t) { t.num_nodes = 17; }, "reject num_nodes == 17");
    expect_invalid([](strix::DraftTree& t) { t.parent_idx[0] = 0; }, "reject root parent_idx[0] != -1");
    expect_invalid([](strix::DraftTree& t) { t.parent_idx[2] = 2; }, "reject self-cycle parent_idx[i] == i");
    expect_invalid([](strix::DraftTree& t) { t.parent_idx[1] = 2; }, "reject forward/out-of-order parent_idx");
    expect_invalid([](strix::DraftTree& t) { t.parent_idx[3] = -1; }, "reject negative non-root parent_idx");
}

// ============================================================================
// Synthetic Gemma 4 In-Memory GGUF v3 Builder (for Speculative Greedy Equivalence)
// ============================================================================
std::vector<uint8_t> build_tiny_gemma4_gguf(int32_t vocab_size = 64,
                                            int32_t d_model = 16,
                                            int32_t n_layers = 2,
                                            int32_t n_heads = 2,
                                            int32_t n_kv_heads = 1,
                                            int32_t head_dim = 8,
                                            int32_t ffn_dim = 32,
                                            bool force_repeat = false) {
    struct TensorSpec {
        std::string name;
        std::vector<uint64_t> ne;
        std::vector<float> data;
    };
    std::vector<TensorSpec> tensors;
    uint32_t rng_s = 0xCAFEBABEu;
    auto rand_vec = [&](size_t n, float scale) {
        std::vector<float> v(n);
        for (size_t i = 0; i < n; ++i) {
            rng_s = rng_s * 1664525u + 1013904223u;
            v[i] = (static_cast<float>(rng_s >> 8) * (1.0f / 16777216.0f) - 0.5f) * scale;
        }
        return v;
    };
    auto ones_vec = [&](size_t n) { return std::vector<float>(n, 1.0f); };

    // Biased tok_embd + output so repeating patterns yield high acceptance in PromptLookupDrafter
    auto emb = rand_vec(static_cast<size_t>(vocab_size) * d_model, 0.35f);
    auto out_w = rand_vec(static_cast<size_t>(vocab_size) * d_model, 0.4f);
    if (force_repeat && vocab_size > 42) {
        for (int32_t j = 0; j < d_model; ++j) {
            emb[42u * static_cast<size_t>(d_model) + static_cast<size_t>(j)]   = 1.0f;
            out_w[42u * static_cast<size_t>(d_model) + static_cast<size_t>(j)] = 10.0f;
        }
    }
    tensors.push_back({"token_embd.weight", {static_cast<uint64_t>(d_model), static_cast<uint64_t>(vocab_size)}, std::move(emb)});
    tensors.push_back({"output_norm.weight", {static_cast<uint64_t>(d_model)}, ones_vec(d_model)});
    tensors.push_back({"output.weight", {static_cast<uint64_t>(d_model), static_cast<uint64_t>(vocab_size)},
                       std::move(out_w)});

    for (int32_t l = 0; l < n_layers; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        tensors.push_back({p + "attn_norm.weight", {static_cast<uint64_t>(d_model)}, ones_vec(d_model)});
        tensors.push_back({p + "attn_q.weight", {static_cast<uint64_t>(d_model), static_cast<uint64_t>(n_heads * head_dim)},
                           rand_vec(static_cast<size_t>(n_heads) * head_dim * d_model, 0.25f)});
        tensors.push_back({p + "attn_k.weight", {static_cast<uint64_t>(d_model), static_cast<uint64_t>(n_kv_heads * head_dim)},
                           rand_vec(static_cast<size_t>(n_kv_heads) * head_dim * d_model, 0.25f)});
        tensors.push_back({p + "attn_v.weight", {static_cast<uint64_t>(d_model), static_cast<uint64_t>(n_kv_heads * head_dim)},
                           rand_vec(static_cast<size_t>(n_kv_heads) * head_dim * d_model, 0.25f)});
        tensors.push_back({p + "attn_output.weight", {static_cast<uint64_t>(n_heads * head_dim), static_cast<uint64_t>(d_model)},
                           rand_vec(static_cast<size_t>(d_model) * n_heads * head_dim, 0.25f)});
        tensors.push_back({p + "attn_q_norm.weight", {static_cast<uint64_t>(head_dim)}, ones_vec(head_dim)});
        tensors.push_back({p + "attn_k_norm.weight", {static_cast<uint64_t>(head_dim)}, ones_vec(head_dim)});
        tensors.push_back({p + "ffn_norm.weight", {static_cast<uint64_t>(d_model)}, ones_vec(d_model)});
        tensors.push_back({p + "ffn_gate.weight", {static_cast<uint64_t>(d_model), static_cast<uint64_t>(ffn_dim)},
                           rand_vec(static_cast<size_t>(ffn_dim) * d_model, 0.25f)});
        tensors.push_back({p + "ffn_up.weight", {static_cast<uint64_t>(d_model), static_cast<uint64_t>(ffn_dim)},
                           rand_vec(static_cast<size_t>(ffn_dim) * d_model, 0.25f)});
        tensors.push_back({p + "ffn_down.weight", {static_cast<uint64_t>(ffn_dim), static_cast<uint64_t>(d_model)},
                           rand_vec(static_cast<size_t>(d_model) * ffn_dim, 0.25f)});
    }

    std::vector<uint8_t> buf;
    auto put_u32 = [&](uint32_t v) {
        const auto* p = reinterpret_cast<const uint8_t*>(&v);
        buf.insert(buf.end(), p, p + 4);
    };
    auto put_i32 = [&](int32_t v) {
        const auto* p = reinterpret_cast<const uint8_t*>(&v);
        buf.insert(buf.end(), p, p + 4);
    };
    auto put_u64 = [&](uint64_t v) {
        const auto* p = reinterpret_cast<const uint8_t*>(&v);
        buf.insert(buf.end(), p, p + 8);
    };
    auto put_f32 = [&](float v) {
        const auto* p = reinterpret_cast<const uint8_t*>(&v);
        buf.insert(buf.end(), p, p + 4);
    };
    auto put_str = [&](const std::string& s) {
        put_u64(s.size());
        buf.insert(buf.end(), s.begin(), s.end());
    };
    auto kv_str = [&](const std::string& k, const std::string& v) {
        put_str(k); put_u32(8u); put_str(v);
    };
    auto kv_u32 = [&](const std::string& k, uint32_t v) {
        put_str(k); put_u32(4u); put_u32(v);
    };
    auto kv_f32 = [&](const std::string& k, float v) {
        put_str(k); put_u32(6u); put_f32(v);
    };

    buf.insert(buf.end(), {'G', 'G', 'U', 'F'});
    put_u32(3u);
    put_u64(tensors.size());
    put_u64(13ULL);

    kv_str("general.architecture", "gemma4");
    kv_u32("gemma4.block_count", static_cast<uint32_t>(n_layers));
    kv_u32("gemma4.embedding_length", static_cast<uint32_t>(d_model));
    kv_u32("gemma4.feed_forward_length", static_cast<uint32_t>(ffn_dim));
    kv_u32("gemma4.attention.head_count", static_cast<uint32_t>(n_heads));
    kv_u32("gemma4.attention.head_count_kv", static_cast<uint32_t>(n_kv_heads));
    kv_u32("gemma4.attention.key_length", static_cast<uint32_t>(head_dim));
    kv_u32("gemma4.attention.key_length_swa", static_cast<uint32_t>(head_dim));
    kv_u32("gemma4.attention.sliding_window", 16u);
    kv_f32("gemma4.attention.layer_norm_rms_epsilon", 1e-6f);
    kv_f32("gemma4.attention.logit_softcapping", 50.0f);
    kv_f32("gemma4.final_logit_softcapping", 30.0f);
    kv_f32("gemma4.rope.freq_base", 1000000.0f);

    uint64_t data_off = 0;
    for (const auto& t : tensors) {
        put_str(t.name);
        put_u32(static_cast<uint32_t>(t.ne.size()));
        for (uint64_t d : t.ne) put_u64(d);
        put_u32(0u); // F32
        put_u64(data_off);
        const size_t bytes = t.data.size() * sizeof(float);
        data_off += ((bytes + 31u) / 32u) * 32u;
    }
    while ((buf.size() % 32u) != 0u) buf.push_back(0u);
    for (const auto& t : tensors) {
        const auto* p = reinterpret_cast<const uint8_t*>(t.data.data());
        buf.insert(buf.end(), p, p + t.data.size() * sizeof(float));
        while ((buf.size() % 32u) != 0u) buf.push_back(0u);
    }
    return buf;
}

// ============================================================================
// 2. ISpeculativeDrafter (PromptLookupDrafter + DFlash2Drafter) & Greedy Equivalence
// ============================================================================
void test_drafters_and_greedy_equivalence() {
    std::printf("[test] 2. ISpeculativeDrafter (PromptLookupDrafter + DFlash2Drafter) & Gemma4Runner greedy equivalence...\n");

    // 2a. PromptLookupDrafter branching DraftTree + SpeculativeTargetView + commit/rollback
    std::vector<float> dummy_host_emb(64 * 16, 0.25f);
    strix::SpeculativeTargetView view{};
    view.embed_bda         = 0ULL;
    view.tok_embd_host_ptr = reinterpret_cast<const uint8_t*>(dummy_host_emb.data());
    view.d_model           = 16;
    view.vocab_size        = 64;
    view.n_layers          = 2;
    EXPECT_TRUE(view.has_host_embeddings(), "SpeculativeTargetView host embedding fallback active when embed_bda == 0");

    strix::PromptLookupDrafter pld;
    pld.set_config(2, 15, /*allow_3gram=*/true, /*max_branches=*/3);
    // Feed two matching 4-gram prefixes with distinct continuations so multi-branch DraftTree forms
    const int32_t ctx[] = {
        5, 6, 7, 8, 10, 11, 12, 13,
        5, 6, 7, 8, 20, 21, 22, 23,
        5, 6, 7
    };
    pld.reset_context(ctx, static_cast<int32_t>(std::size(ctx)));
    pld.record_tap(nullptr, 0ULL, 0, 1);
    pld.inject_context(nullptr, 0u, 4u);

    strix::DraftTree ptree{};
    EXPECT_TRUE(pld.draft_tree(nullptr, view, /*anchor_tok=*/8, /*start_pos=*/19, 16, &ptree),
                "PromptLookupDrafter produces DraftTree");
    EXPECT_TRUE(ptree.is_valid(), "PromptLookupDrafter DraftTree passes topology validation");
    EXPECT_TRUE(ptree.num_nodes >= 4 && ptree.num_nodes <= 16, "PromptLookupDrafter tree size in [4..16]");
    EXPECT_TRUE(ptree.token_ids[0] == 8, "PromptLookupDrafter root == anchor_tok");

    // Verify commit_accepted & rollback_state
    const int32_t accept_path[3] = {0, 1, 2};
    pld.commit_accepted(nullptr, 3, accept_path);
    const size_t size_after_commit = pld.context_size();
    pld.rollback_state(10u);
    EXPECT_TRUE(pld.context_size() == 10u && pld.context_size() < size_after_commit,
                "PromptLookupDrafter rollback_state truncates context to new_pos");

    // 2b. DFlash2Drafter via ISpeculativeDrafter interface (unloaded guard + view contract)
    {
        strix::DFlash2Drafter dflash;
        strix::ISpeculativeDrafter& iface = dflash;
        EXPECT_TRUE(std::string(iface.name()) == "dflash2", "DFlash2Drafter::name == dflash2");
        EXPECT_TRUE(iface.supports_tree(), "DFlash2Drafter::supports_tree == true");
        iface.record_tap(nullptr, 0ULL, 0, 1);
        iface.inject_context(nullptr, 0u, 1u);
        strix::DraftTree dt1{};
        EXPECT_TRUE(iface.draft_tree(nullptr, view, 42, 0, 1, &dt1),
                    "DFlash2Drafter::draft_tree(max_nodes=1) initializes 1-node root anchor");
        EXPECT_TRUE(dt1.num_nodes == 1 && dt1.token_ids[0] == 42 && dt1.parent_idx[0] == -1,
                    "DFlash2Drafter::draft_tree(max_nodes=1) sets root anchor");
        strix::DraftTree dt16{};
        EXPECT_TRUE(!iface.draft_tree(nullptr, view, 42, 0, 16, &dt16),
                    "DFlash2Drafter::draft_tree(max_nodes=16) safely returns false when model not loaded");
        iface.commit_accepted(nullptr, 1, accept_path);
        iface.rollback_state(0u);
        iface.reset();
    }

    // 2c. End-to-end greedy equivalence: Gemma4Runner autoregressive vs PromptLookupDrafter DraftTree
    const auto gguf_buf = build_tiny_gemma4_gguf();
    strix::Gemma4LoadOptions opts{};
    opts.force_cpu   = true;
    opts.max_seq_len = 128;
    opts.max_batch   = 32;

    strix::Gemma4Runner runner_base;
    strix::Gemma4Runner runner_spec;
    std::string err;
    EXPECT_TRUE(runner_base.init_from_buffer(opts, gguf_buf.data(), gguf_buf.size(), &err),
                "init baseline Gemma4Runner from buffer");
    EXPECT_TRUE(runner_spec.init_from_buffer(opts, gguf_buf.data(), gguf_buf.size(), &err),
                "init speculative Gemma4Runner from buffer");

    // Repeated 4-gram prompt ensures PromptLookupDrafter fires DraftTree verifications during decode
    const int32_t prompt[] = {3, 11, 27, 45, 7, 3, 11, 27, 45, 7, 3, 11, 27, 45};
    constexpr int32_t kPromptLen = static_cast<int32_t>(std::size(prompt));
    constexpr int32_t kGenTokens = 20;

    strix_gen_params_t gp{};
    gp.max_tokens  = kGenTokens;
    gp.temperature = 0.0f;
    gp.top_k       = 1;

    std::vector<int32_t> base_toks;
    std::vector<int32_t> spec_toks;
    auto cb_push = [](int32_t tok, const char*, void* ud) -> int {
        static_cast<std::vector<int32_t>*>(ud)->push_back(tok);
        return 0;
    };

    const int32_t n_base = runner_base.generate(prompt, kPromptLen, gp, cb_push, &base_toks, nullptr);

    strix::PromptLookupDrafter spec_pld;
    spec_pld.set_config(1, 7, /*allow_3gram=*/true, /*max_branches=*/2);
    runner_spec.set_drafter(&spec_pld);
    const int32_t n_spec = runner_spec.generate(prompt, kPromptLen, gp, cb_push, &spec_toks, nullptr);

    EXPECT_TRUE(n_base == kGenTokens && n_spec == kGenTokens, "both runs generated kGenTokens");
    EXPECT_TRUE(base_toks == spec_toks, "0 token divergence between DraftTree speculative decode and autoregressive baseline");
    EXPECT_TRUE(spec_pld.context_size() == static_cast<size_t>(kPromptLen + n_spec),
                "PromptLookupDrafter::context_size equals n_prompt + n_spec (no double-push)");

    // Ensure deterministic PromptLookupDrafter draft acceptance without double-pushing into context_size()
    const auto gguf_rep = build_tiny_gemma4_gguf(64, 16, 2, 2, 1, 8, 32, /*force_repeat=*/true);
    strix::Gemma4Runner runner_rep;
    EXPECT_TRUE(runner_rep.init_from_buffer(opts, gguf_rep.data(), gguf_rep.size(), &err),
                "init repeat-biased Gemma4Runner from buffer");
    spec_pld.reset();
    runner_rep.set_drafter(&spec_pld);
    const int32_t rep_prompt[] = {42, 42, 42, 42, 42, 42};
    constexpr int32_t kRepPromptLen = static_cast<int32_t>(std::size(rep_prompt));
    const int32_t n_rep = runner_rep.generate(rep_prompt, kRepPromptLen, gp, nullptr, nullptr, nullptr);
    EXPECT_TRUE(n_rep == kGenTokens, "repeated-greedy prompt generates kGenTokens");
    EXPECT_TRUE(spec_pld.context_size() == static_cast<size_t>(kRepPromptLen + n_rep),
                "PromptLookupDrafter::context_size does not double-push accepted draft tokens");
}

// ============================================================================
// 3. Vulkan 16-Node Tree Verify Shader Parity (gemma4_attn, qsa_flash_attn, gdn_tree_wy_verify)
// ============================================================================
void test_vulkan_16node_tree_verify_parity() {
#if !STRIX_HAS_VULKAN
    std::printf("[skip] 3. Vulkan 16-node tree shader parity skipped (STRIX_HAS_VULKAN == 0).\n");
#else
    std::printf("[test] 3. Vulkan 16-node tree verify shader parity (gemma4_attn, qsa_flash_attn, gdn_tree_wy_verify)...\n");

    strix::VkRuntime rt;
    std::string err;
    if (!rt.init(0, &err, false)) {
        std::printf("[skip] 3. Vulkan GPU unavailable (%s).\n", err.c_str());
        return;
    }

    const std::string sdir = STRIX_DEFAULT_SHADER_DIR;
    if (!fs::exists(sdir + "/gemma4_attn.spv") ||
        !fs::exists(sdir + "/qsa_flash_attn.spv") ||
        !fs::exists(sdir + "/gdn_tree_wy_verify.spv")) {
        std::printf("[skip] 3. Compiled SPIR-V shaders not found in '%s'.\n", sdir.c_str());
        rt.destroy();
        return;
    }

    strix::VkMegaArena arena;
    arena.init(&rt, 32ULL * 1024ULL * 1024ULL, /*host_cached=*/false, /*device_only=*/false);
    VkCommandBuffer cb = rt.alloc_command_buffer();
    EXPECT_TRUE(cb != VK_NULL_HANDLE, "allocate Vulkan command buffer");

    // Shared 16-node branching DraftTree
    strix::DraftTree tree{};
    tree.num_nodes = 16;
    const int32_t parents[16] = {-1, 0, 0, 1, 1, 2, 3, 3, 4, 5, 6, 7, 8, 9, 10, 14};
    for (int i = 0; i < 16; ++i) {
        tree.parent_idx[i] = parents[i];
        tree.token_ids[i]  = i + 1;
    }
    EXPECT_TRUE(tree.rebuild_masks(), "build 16-node test DraftTree");

    uint32_t rng = 0x9E3779B9u;
    auto next_f = [&](float scale) -> float {
        rng = rng * 1664525u + 1013904223u;
        return (static_cast<float>(rng >> 8) * (1.0f / 16777216.0f) - 0.5f) * scale;
    };

    // 3a. gemma4_attn.spv (16-node DraftTree vs exact per-branch sequential reference)
    {
        #pragma pack(push, 1)
        struct PcGemma4Attn {
            uint64_t q_addr, k_cache_addr, v_cache_addr, k_verify_addr, v_verify_addr;
            uint64_t out_addr, tree_mask_addr, node_pos_addr;
            uint32_t n_heads, n_kv_heads, head_dim, base_pos, batch, sliding_window, flags;
            float    attn_scale, softcap;
            uint32_t pad;
        };
        #pragma pack(pop)
        static_assert(sizeof(PcGemma4Attn) == 104);

        auto p_attn = rt.create_pipeline_from_file(sdir + "/gemma4_attn.spv", sizeof(PcGemma4Attn), 0, {{0u, 0u}}, &err);
        EXPECT_TRUE(p_attn.valid(), "load gemma4_attn.spv");

        constexpr uint32_t kHeads = 4, kKvHeads = 2, kHd = 64, kBasePos = 10, kBatch = 16, kSwa = 12;
        auto b_q    = arena.alloc(size_t(kBatch) * kHeads * kHd * 4u);
        auto b_kc   = arena.alloc(size_t(kSwa) * kKvHeads * kHd * 4u);
        auto b_vc   = arena.alloc(size_t(kSwa) * kKvHeads * kHd * 4u);
        auto b_kv   = arena.alloc(size_t(kBatch) * kKvHeads * kHd * 4u);
        auto b_vv   = arena.alloc(size_t(kBatch) * kKvHeads * kHd * 4u);
        auto b_out  = arena.alloc(size_t(kBatch) * kHeads * kHd * 4u);
        auto b_mask = arena.alloc(16u * 4u);
        auto b_pos  = arena.alloc(16u * 4u);

        float* q_p  = static_cast<float*>(b_q.host_ptr);
        float* kc_p = static_cast<float*>(b_kc.host_ptr);
        float* vc_p = static_cast<float*>(b_vc.host_ptr);
        float* kv_p = static_cast<float*>(b_kv.host_ptr);
        float* vv_p = static_cast<float*>(b_vv.host_ptr);
        for (size_t i = 0; i < b_q.size / 4u; ++i)  q_p[i]  = next_f(1.0f);
        for (size_t i = 0; i < b_kc.size / 4u; ++i) kc_p[i] = next_f(1.0f);
        for (size_t i = 0; i < b_vc.size / 4u; ++i) vc_p[i] = next_f(1.0f);
        for (size_t i = 0; i < b_kv.size / 4u; ++i) kv_p[i] = next_f(1.0f);
        for (size_t i = 0; i < b_vv.size / 4u; ++i) vv_p[i] = next_f(1.0f);
        std::memcpy(b_mask.host_ptr, tree.ancestor_mask, 16u * 4u);
        int32_t node_pos[16]{};
        tree.fill_node_positions(static_cast<int32_t>(kBasePos), node_pos);
        for (int i = 0; i < 16; ++i) static_cast<uint32_t*>(b_pos.host_ptr)[i] = static_cast<uint32_t>(node_pos[i]);

        PcGemma4Attn pc{
            b_q.bda, b_kc.bda, b_vc.bda, b_kv.bda, b_vv.bda, b_out.bda, b_mask.bda, b_pos.bda,
            kHeads, kKvHeads, kHd, kBasePos, kBatch, kSwa, 1u, 1.0f, 50.0f, 0u
        };
        rt.begin_cmd(cb, true);
        rt.cmd_dispatch(cb, p_attn, &pc, sizeof(pc), kBatch * kHeads);
        rt.cmd_barrier_host_read(cb);
        rt.end_cmd(cb);
        rt.submit_and_wait(cb);

        // Sequential per-branch reference over committed SWA window + ancestor verify nodes
        float max_diff = 0.0f;
        const float* got = static_cast<const float*>(b_out.host_ptr);
        for (uint32_t tok = 0; tok < kBatch; ++tok) {
            const uint32_t qPos = static_cast<uint32_t>(node_pos[tok]);
            const uint32_t winStart = (qPos + 1u > kSwa) ? (qPos + 1u - kSwa) : 0u;
            for (uint32_t h = 0; h < kHeads; ++h) {
                const uint32_t kvh = h / (kHeads / kKvHeads);
                const float* qh = q_p + (tok * kHeads + h) * kHd;

                std::vector<float> scores;
                std::vector<const float*> vptrs;
                for (uint32_t p = winStart; p < kBasePos; ++p) {
                    const uint32_t slot = p % kSwa;
                    const uint32_t koff = (slot * kKvHeads + kvh) * kHd;
                    float dot = 0.0f;
                    for (uint32_t d = 0; d < kHd; ++d) dot += qh[d] * kc_p[koff + d];
                    scores.push_back(50.0f * std::tanh(dot / 50.0f));
                    vptrs.push_back(vc_p + koff);
                }
                for (uint32_t rel = 0; rel < kBatch; ++rel) {
                    if (((tree.ancestor_mask[tok] >> rel) & 1u) == 0u) continue;
                    const uint32_t rPos = static_cast<uint32_t>(node_pos[rel]);
                    if (rPos < winStart) continue;
                    const uint32_t koff = (rel * kKvHeads + kvh) * kHd;
                    float dot = 0.0f;
                    for (uint32_t d = 0; d < kHd; ++d) dot += qh[d] * kv_p[koff + d];
                    scores.push_back(50.0f * std::tanh(dot / 50.0f));
                    vptrs.push_back(vv_p + koff);
                }
                float mx = *std::max_element(scores.begin(), scores.end());
                double sum = 0.0;
                for (float& s : scores) { s = std::exp(s - mx); sum += s; }
                for (uint32_t d = 0; d < kHd; ++d) {
                    double acc = 0.0;
                    for (size_t i = 0; i < scores.size(); ++i) acc += (scores[i] / sum) * vptrs[i][d];
                    max_diff = std::max(max_diff, std::fabs(got[(tok * kHeads + h) * kHd + d] - static_cast<float>(acc)));
                }
            }
        }
        std::printf("       gemma4_attn.spv 16-node DraftTree max_diff=%.2e\n", max_diff);
        EXPECT_TRUE(max_diff <= 1e-3f, "gemma4_attn.spv 16-node tree parity <= 1e-3");
        rt.destroy_pipeline(p_attn);
    }

    // 3b. qsa_flash_attn.spv (16-node DraftTree vs sequential reference)
    {
        #pragma pack(push, 1)
        struct PcQsaAttn {
            uint64_t q_addr, q_gate_addr, k_cache_addr, v_cache_addr;
            uint64_t sel_cells_addr, sel_count_addr, attn_out_addr, ctrl_addr, tree_parents_addr;
            uint32_t start_pos, batch, flags;
        };
        #pragma pack(pop)
        static_assert(sizeof(PcQsaAttn) == 84);

        auto p_qsa = rt.create_pipeline_from_file(
            sdir + "/qsa_flash_attn.spv", sizeof(PcQsaAttn), 32,
            {{0u, 0u}, {1u, 128u}, {2u, 0u}}, &err);
        EXPECT_TRUE(p_qsa.valid(), "load qsa_flash_attn.spv (GQA_SHARED=0, KV_INT8=0)");

        constexpr uint32_t kHeads = 16, kKvHeads = 2, kHd = 256, kBasePos = 8, kBatch = 16;
        constexpr uint32_t kTotKv = kBasePos + kBatch;
        auto b_q    = arena.alloc(size_t(kBatch) * kHeads * kHd * 4u);
        auto b_gate = arena.alloc(size_t(kBatch) * kHeads * kHd * 4u);
        auto b_kc   = arena.alloc(size_t(kTotKv) * kKvHeads * kHd * 2u);
        auto b_vc   = arena.alloc(size_t(kTotKv) * kKvHeads * kHd * 2u);
        auto b_out  = arena.alloc(size_t(kBatch) * kHeads * kHd * 4u);
        auto b_mask = arena.alloc(16u * 4u);

        float* q_p    = static_cast<float*>(b_q.host_ptr);
        float* gate_p = static_cast<float*>(b_gate.host_ptr);
        uint16_t* kc_p = static_cast<uint16_t*>(b_kc.host_ptr);
        uint16_t* vc_p = static_cast<uint16_t*>(b_vc.host_ptr);
        for (size_t i = 0; i < b_q.size / 4u; ++i)    q_p[i]    = next_f(1.0f);
        for (size_t i = 0; i < b_gate.size / 4u; ++i) gate_p[i] = next_f(2.0f);
        for (size_t i = 0; i < b_kc.size / 2u; ++i)   kc_p[i]   = f32_to_f16(next_f(1.0f));
        for (size_t i = 0; i < b_vc.size / 2u; ++i)   vc_p[i]   = f32_to_f16(next_f(1.0f));
        std::memcpy(b_mask.host_ptr, tree.ancestor_mask, 16u * 4u);

        PcQsaAttn pc{
            b_q.bda, b_gate.bda, b_kc.bda, b_vc.bda, 0ULL, 0ULL, b_out.bda, 0ULL, b_mask.bda,
            kBasePos, kBatch, 4u // flags bit 2 = is_tree_verify
        };
        rt.begin_cmd(cb, true);
        rt.cmd_dispatch(cb, p_qsa, &pc, sizeof(pc), kBatch * 16u);
        rt.cmd_barrier_host_read(cb);
        rt.end_cmd(cb);
        rt.submit_and_wait(cb);

        float max_diff = 0.0f;
        const float* got = static_cast<const float*>(b_out.host_ptr);
        constexpr float kScale = 0.0625f;
        for (uint32_t tok = 0; tok < kBatch; ++tok) {
            for (uint32_t qh = 0; qh < kHeads; ++qh) {
                const uint32_t kvh = qh >> 3;
                const float* qh_ptr = q_p + (tok * kHeads + qh) * kHd;
                std::vector<float> scores;
                std::vector<uint32_t> cells;
                for (uint32_t c = 0; c < kBasePos + tok + 1u; ++c) {
                    if (c >= kBasePos) {
                        const uint32_t rel = c - kBasePos;
                        if (rel >= 16u || ((tree.ancestor_mask[tok] >> rel) & 1u) == 0u) continue;
                    }
                    const uint32_t koff = (c * kKvHeads + kvh) * kHd;
                    float dot = 0.0f;
                    for (uint32_t d = 0; d < kHd; ++d) {
                        dot += (qh_ptr[d] * kScale) * f16_to_f32(kc_p[koff + d]);
                    }
                    scores.push_back(dot);
                    cells.push_back(c);
                }
                const float mx = *std::max_element(scores.begin(), scores.end());
                double sum = 0.0;
                for (float& s : scores) { s = std::exp(s - mx); sum += s; }
                for (uint32_t d = 0; d < kHd; ++d) {
                    double acc = 0.0;
                    for (size_t i = 0; i < scores.size(); ++i) {
                        const uint32_t voff = (cells[i] * kKvHeads + kvh) * kHd;
                        acc += (scores[i] / sum) * f16_to_f32(vc_p[voff + d]);
                    }
                    const float g = 1.0f / (1.0f + std::exp(-gate_p[(tok * kHeads + qh) * kHd + d]));
                    const float ref = static_cast<float>(acc) * g;
                    max_diff = std::max(max_diff, std::fabs(got[(tok * kHeads + qh) * kHd + d] - ref));
                }
            }
        }
        std::printf("       qsa_flash_attn.spv 16-node DraftTree max_diff=%.2e\n", max_diff);
        EXPECT_TRUE(max_diff <= 1e-3f, "qsa_flash_attn.spv 16-node tree parity <= 1e-3");
        rt.destroy_pipeline(p_qsa);
    }

    // 3c. gdn_tree_wy_verify.spv (16-node TreeWY vs sequential DeltaNet recurrence per branch)
    {
        #pragma pack(push, 1)
        struct PcGdnTree {
            uint64_t conv_out_addr, ba_addr, state_addr, y_addr;
            uint64_t tree_u_addr, tree_k_addr, tree_gamma_addr, path_addr;
            uint32_t mode, n_nodes, flags;
        };
        #pragma pack(pop)
        static_assert(sizeof(PcGdnTree) == 76);

        auto p_gdn = rt.create_pipeline_from_file(sdir + "/gdn_tree_wy_verify.spv", sizeof(PcGdnTree), 32, {}, &err);
        EXPECT_TRUE(p_gdn.valid(), "load gdn_tree_wy_verify.spv");

        constexpr uint32_t K = 16u;
        auto b_conv  = arena.alloc(size_t(K) * 8192u * 4u);
        auto b_ba    = arena.alloc(size_t(K) * 64u * 4u);
        auto b_state = arena.alloc(32u * 128u * 128u * 4u);
        auto b_y     = arena.alloc(size_t(K) * 4096u * 4u);
        auto b_tu    = arena.alloc(size_t(K) * 32u * 128u * 4u);
        auto b_tk    = arena.alloc(size_t(K) * 16u * 128u * 4u);
        auto b_tg    = arena.alloc(size_t(K) * 32u * 4u);
        auto b_path  = arena.alloc(size_t(K) * 4u);

        float* conv_p  = static_cast<float*>(b_conv.host_ptr);
        float* ba_p    = static_cast<float*>(b_ba.host_ptr);
        float* state_p = static_cast<float*>(b_state.host_ptr);
        for (size_t i = 0; i < b_conv.size / 4u; ++i)  conv_p[i]  = next_f(0.2f);
        for (size_t i = 0; i < b_state.size / 4u; ++i) state_p[i] = next_f(0.15f);
        for (uint32_t t = 0; t < K; ++t) {
            for (uint32_t h = 0; h < 32u; ++h) {
                ba_p[t * 64u + h]       = 0.1f + 0.05f * std::fabs(next_f(1.0f)); // beta
                ba_p[t * 64u + 32u + h] = 0.85f + 0.05f * next_f(1.0f);           // decay gamma
            }
        }
        std::memcpy(b_path.host_ptr, tree.parent_idx, K * 4u);
        std::vector<float> s0_orig(state_p, state_p + b_state.size / 4u);

        PcGdnTree pc{
            b_conv.bda, b_ba.bda, b_state.bda, b_y.bda,
            b_tu.bda, b_tk.bda, b_tg.bda, b_path.bda,
            0u, K, 0u
        };
        rt.begin_cmd(cb, true);
        rt.cmd_dispatch(cb, p_gdn, &pc, sizeof(pc), 1024u);
        rt.cmd_barrier_host_read(cb);
        rt.end_cmd(cb);
        rt.submit_and_wait(cb);

        // Non-mutating verify must leave S_0 completely untouched!
        EXPECT_TRUE(std::memcmp(state_p, s0_orig.data(), b_state.size) == 0,
                    "gdn_tree_wy_verify mode 0 leaves S_0 state unmodified");

        // Sequential DeltaNet recurrence along leaf branch 0 -> 1 -> 3 -> 6 -> 10 -> 14
        const int32_t branch[] = {0, 1, 3, 6, 10, 14};
        constexpr float kInvSqrt128 = 0.08838834764831844f;
        const float* got_y = static_cast<const float*>(b_y.host_ptr);
        float max_diff = 0.0f;
        for (uint32_t h = 0; h < 32u; ++h) {
            const uint32_t ih = h & 15u;
            std::vector<float> S(128u * 128u);
            std::memcpy(S.data(), s0_orig.data() + h * 128u * 128u, 128u * 128u * sizeof(float));
            for (int32_t node : branch) {
                const float* qt = conv_p + node * 8192u + ih * 128u;
                const float* kt = conv_p + node * 8192u + 2048u + ih * 128u;
                const float* vt = conv_p + node * 8192u + 4096u + h * 128u;
                const float beta  = ba_p[node * 64u + h];
                const float decay = ba_p[node * 64u + 32u + h];

                for (uint32_t i = 0; i < 128u; ++i) {
                    float a = 0.0f;
                    for (uint32_t j = 0; j < 128u; ++j) a += S[i * 128u + j] * kt[j];
                    const float u = beta * (vt[i] - decay * a);
                    float o = 0.0f;
                    for (uint32_t j = 0; j < 128u; ++j) {
                        const float snew = decay * S[i * 128u + j] + u * kt[j];
                        S[i * 128u + j] = snew;
                        o += snew * qt[j];
                    }
                    o *= kInvSqrt128;
                    max_diff = std::max(max_diff, std::fabs(got_y[node * 4096u + h * 128u + i] - o));
                }
            }
        }
        std::printf("       gdn_tree_wy_verify.spv 16-node DraftTree max_diff=%.2e\n", max_diff);
        EXPECT_TRUE(max_diff <= 1e-3f, "gdn_tree_wy_verify.spv 16-node tree parity <= 1e-3");
        rt.destroy_pipeline(p_gdn);
    }

    // 3d. gdn_conv_silu_l2.spv Mode 0 non-mutating 16-node branching tree verify (checks nodes 8..15!)
    {
        #pragma pack(push, 1)
        struct PcGdnConv {
            uint64_t qkvz_addr, conv_w_addr, conv_st_addr, conv_out_addr;
            uint64_t ba_addr, ssm_a_addr, ssm_dt_addr, conv_snap_addr, tree_parents_addr;
            uint32_t mode, batch, flags;
            float    eps;
        };
        #pragma pack(pop)
        static_assert(sizeof(PcGdnConv) == 88);

        auto p_conv = rt.create_pipeline_from_file(sdir + "/gdn_conv_silu_l2.spv", sizeof(PcGdnConv), 32, {}, &err);
        EXPECT_TRUE(p_conv.valid(), "load gdn_conv_silu_l2.spv");

        constexpr uint32_t K = 16u;
        constexpr uint32_t C = 8192u;
        constexpr uint32_t QKVZ_STRIDE = 12288u;
        auto b_qkvz = arena.alloc(size_t(K) * QKVZ_STRIDE * 4u);
        auto b_cw   = arena.alloc(size_t(C) * 4u * 4u);
        auto b_st   = arena.alloc(3u * C * 4u);
        auto b_out  = arena.alloc(size_t(K) * C * 4u);
        auto b_snap = arena.alloc(size_t(K) * 3u * C * 4u);
        auto b_par  = arena.alloc(size_t(K) * 4u);

        auto* p_qkvz = static_cast<float*>(b_qkvz.host_ptr);
        auto* p_cw   = static_cast<float*>(b_cw.host_ptr);
        auto* p_st   = static_cast<float*>(b_st.host_ptr);
        for (size_t i = 0; i < b_qkvz.size / 4u; ++i) p_qkvz[i] = next_f(0.5f);
        for (size_t i = 0; i < b_cw.size / 4u; ++i)   p_cw[i]   = next_f(0.4f);
        for (size_t i = 0; i < b_st.size / 4u; ++i)   p_st[i]   = next_f(0.5f);
        std::memcpy(b_par.host_ptr, tree.parent_idx, K * 4u);
        std::vector<float> st_orig(p_st, p_st + 3u * C);

        PcGdnConv pc{};
        pc.qkvz_addr         = b_qkvz.bda;
        pc.conv_w_addr       = b_cw.bda;
        pc.conv_st_addr      = b_st.bda;
        pc.conv_out_addr     = b_out.bda;
        pc.conv_snap_addr    = b_snap.bda;
        pc.tree_parents_addr = b_par.bda;
        pc.mode              = 0u;
        pc.batch             = K;
        pc.flags             = 0u; // non-mutating tree verify!
        pc.eps               = 1e-6f;

        rt.begin_cmd(cb, true);
        rt.cmd_dispatch(cb, p_conv, &pc, sizeof(pc), (C + 255u) / 256u);
        rt.cmd_barrier_host_read(cb);
        rt.end_cmd(cb);
        rt.submit_and_wait(cb);

        EXPECT_TRUE(std::memcmp(p_st, st_orig.data(), b_st.size) == 0,
                    "gdn_conv_silu_l2 tree verify leaves conv_state untouched");

        const int32_t branch[] = {0, 1, 3, 6, 10, 14};
        const auto* got_out  = static_cast<const float*>(b_out.host_ptr);
        const auto* got_snap = static_cast<const float*>(b_snap.host_ptr);
        float max_out_diff = 0.0f, max_snap_diff = 0.0f;
        double dot = 0.0, na = 0.0, nb = 0.0;
        for (uint32_t ch = 0; ch < C; ch += 17u) {
            float h0 = st_orig[0u * C + ch], h1 = st_orig[1u * C + ch], h2 = st_orig[2u * C + ch];
            const float w0 = p_cw[ch * 4u + 0u], w1 = p_cw[ch * 4u + 1u];
            const float w2 = p_cw[ch * 4u + 2u], w3 = p_cw[ch * 4u + 3u];
            for (int32_t node : branch) {
                const float cur = p_qkvz[static_cast<size_t>(node) * QKVZ_STRIDE + ch];
                const float cv  = w0 * h0 + w1 * h1 + w2 * h2 + w3 * cur;
                const float ref = cv / (1.0f + std::exp(-cv));
                const float g   = got_out[static_cast<size_t>(node) * C + ch];
                max_out_diff = std::max(max_out_diff, std::fabs(g - ref));
                dot += double(g) * double(ref); na += double(g) * double(g); nb += double(ref) * double(ref);
                h0 = h1; h1 = h2; h2 = cur;
                const size_t sb = static_cast<size_t>(node) * 3u * C;
                max_snap_diff = std::max(max_snap_diff, std::fabs(got_snap[sb + 0u * C + ch] - h0));
                max_snap_diff = std::max(max_snap_diff, std::fabs(got_snap[sb + 1u * C + ch] - h1));
                max_snap_diff = std::max(max_snap_diff, std::fabs(got_snap[sb + 2u * C + ch] - h2));
            }
        }
        const double cs = dot / (std::sqrt(na) * std::sqrt(nb) + 1e-18);
        std::printf("       gdn_conv_silu_l2.spv 16-node branch [0,1,3,6,10,14] max_out=%.2e max_snap=%.2e cos=%.6f\n",
                    max_out_diff, max_snap_diff, cs);
        EXPECT_TRUE(max_out_diff <= 1e-5f && max_snap_diff <= 1e-6f && cs >= 0.999999,
                    "gdn_conv_silu_l2.spv 16-node non-contiguous branch exact FP32 parity");
        rt.destroy_pipeline(p_conv);
    }

    // 3e. ple_inject.spv Mode 1 non-mutating 16-node branching tree verify (checks nodes 8..15!)
    {
        #pragma pack(push, 1)
        struct PcPle {
            uint64_t a_addr, b_addr, c_addr, d_addr, e_addr, f_addr, g_addr, h_addr;
            uint32_t mode, d_model, hc, batch, flags;
            float    eps;
        };
        #pragma pack(pop)
        static_assert(sizeof(PcPle) == 88);

        auto p_ple = rt.create_pipeline_from_file(sdir + "/ple_inject.spv", sizeof(PcPle), 32, {}, &err);
        EXPECT_TRUE(p_ple.valid(), "load ple_inject.spv");

        constexpr uint32_t K = 16u;
        constexpr uint32_t C = 8192u;
        auto b_nrm  = arena.alloc(size_t(K) * C * 4u);
        auto b_gat  = arena.alloc(size_t(K) * C * 4u);
        auto b_res  = arena.alloc(size_t(K) * C * 4u);
        auto b_cw   = arena.alloc(size_t(C) * 4u * 4u);
        auto b_hist = arena.alloc(9u * C * 4u);
        auto b_snap = arena.alloc(size_t(K) * 9u * C * 4u);
        auto b_par  = arena.alloc(size_t(K) * 4u);

        auto* p_nrm  = static_cast<float*>(b_nrm.host_ptr);
        auto* p_gat  = static_cast<float*>(b_gat.host_ptr);
        auto* p_res  = static_cast<float*>(b_res.host_ptr);
        auto* p_cw   = static_cast<float*>(b_cw.host_ptr);
        auto* p_hist = static_cast<float*>(b_hist.host_ptr);
        for (size_t i = 0; i < b_nrm.size / 4u; ++i)  p_nrm[i]  = next_f(0.4f);
        for (size_t i = 0; i < b_gat.size / 4u; ++i)  p_gat[i]  = next_f(0.4f);
        for (size_t i = 0; i < b_res.size / 4u; ++i)  p_res[i]  = next_f(0.5f);
        for (size_t i = 0; i < b_cw.size / 4u; ++i)   p_cw[i]   = next_f(0.3f);
        for (size_t i = 0; i < b_hist.size / 4u; ++i) p_hist[i] = next_f(0.4f);
        std::memcpy(b_par.host_ptr, tree.parent_idx, K * 4u);
        std::vector<float> res_orig(p_res, p_res + size_t(K) * C);
        std::vector<float> hist_orig(p_hist, p_hist + 9u * C);

        PcPle pc{};
        pc.a_addr  = b_nrm.bda;
        pc.b_addr  = b_gat.bda;
        pc.c_addr  = b_res.bda;
        pc.d_addr  = b_cw.bda;
        pc.e_addr  = b_hist.bda;
        pc.f_addr  = b_snap.bda;
        pc.g_addr  = b_par.bda;
        pc.mode    = 1u;
        pc.d_model = 2048u;
        pc.hc      = 4u;
        pc.batch   = K;
        pc.flags   = 2u; // bit 0 = 0 (non-mutating tree verify), bit 1 = 1 (F32 conv weights)
        pc.eps     = 1e-6f;

        rt.begin_cmd(cb, true);
        rt.cmd_dispatch(cb, p_ple, &pc, sizeof(pc), (C + 255u) / 256u);
        rt.cmd_barrier_host_read(cb);
        rt.end_cmd(cb);
        rt.submit_and_wait(cb);

        EXPECT_TRUE(std::memcmp(p_hist, hist_orig.data(), b_hist.size) == 0,
                    "ple_inject tree verify leaves ple_conv_hist untouched");

        const int32_t branch[] = {0, 1, 3, 6, 10, 14};
        float max_res_diff = 0.0f;
        double dot = 0.0, na = 0.0, nb = 0.0;
        for (uint32_t ch = 0; ch < C; ch += 19u) {
            float h[9];
            for (uint32_t j = 0; j < 9u; ++j) h[j] = hist_orig[j * C + ch];
            const float w0 = p_cw[ch * 4u + 0u], w1 = p_cw[ch * 4u + 1u];
            const float w2 = p_cw[ch * 4u + 2u], w3 = p_cw[ch * 4u + 3u];
            for (int32_t node : branch) {
                const size_t idx = static_cast<size_t>(node) * C + ch;
                const float cur  = p_nrm[idx];
                const float cv   = w0 * h[0] + w1 * h[3] + w2 * h[6] + w3 * cur;
                const float ref  = res_orig[idx] + p_gat[idx] + (cv / (1.0f + std::exp(-cv)));
                const float g    = p_res[idx];
                max_res_diff = std::max(max_res_diff, std::fabs(g - ref));
                dot += double(g) * double(ref); na += double(g) * double(g); nb += double(ref) * double(ref);
                for (uint32_t j = 0; j < 8u; ++j) h[j] = h[j + 1u];
                h[8] = cur;
            }
        }
        const double cs = dot / (std::sqrt(na) * std::sqrt(nb) + 1e-18);
        std::printf("       ple_inject.spv 16-node branch [0,1,3,6,10,14] max_res=%.2e cos=%.6f\n",
                    max_res_diff, cs);
        EXPECT_TRUE(max_res_diff <= 1e-5f && cs >= 0.999999,
                    "ple_inject.spv 16-node non-contiguous branch exact FP32 parity");
        rt.destroy_pipeline(p_ple);
    }

    arena.destroy();
    rt.free_command_buffer(cb);
    rt.destroy();
#endif
}

// ============================================================================
// 4. CaDDTree (arXiv:2606.01813) Dynamic Node Budget & Online EWMA Cost Model
// ============================================================================
void test_caddtree_budget_and_ewma() {
    std::printf("[test] 4. CaDDTree dynamic budget selection (N*=1 bailout, N*=4..5 knee, N*=8 expansion) & EWMA...\n");

    // Measured Beast-108 convex MoE round cost curve (T_draft=4.45 + T_verify(N) + T_commit=1.05)
    const double cost[17] = {
        0.0, 22.79, 34.44, 40.05, 39.94, 43.71, 50.02, 55.63, 58.79,
        66.11, 73.43, 80.70, 87.96, 92.82, 97.67, 102.53, 107.38
    };

    // 4a. High-entropy uncertain step -> CaDDTree must bail out to N* = 1!
    {
        const float hi_ent[8] = {1.0f, 0.25f, 0.18f, 0.12f, 0.08f, 0.05f, 0.03f, 0.02f};
        const int32_t n_star = strix::select_caddtree_budget(hi_ent, 8, cost, 1, 8, 1.40f);
        EXPECT_TRUE(n_star == 1, "high-entropy step selects N*=1 bailout");
    }

    // 4b. Medium-entropy step -> CaDDTree selects N* = 4 or 5 (knee of convex curve)
    {
        const float med_ent[8] = {1.0f, 0.90f, 0.78f, 0.65f, 0.22f, 0.10f, 0.06f, 0.03f};
        const int32_t n_star = strix::select_caddtree_budget(med_ent, 8, cost, 1, 8, 1.40f);
        EXPECT_TRUE(n_star == 4 || n_star == 5, "medium-entropy step selects N*=4..5 sweet spot");
    }

    // 4c. Low-entropy boilerplate run -> CaDDTree expands all the way to N* = 8!
    {
        const float lo_ent[8] = {1.0f, 0.98f, 0.96f, 0.94f, 0.92f, 0.90f, 0.88f, 0.86f};
        const int32_t n_star = strix::select_caddtree_budget(lo_ent, 8, cost, 1, 8, 1.40f);
        EXPECT_TRUE(n_star == 8, "low-entropy confident run expands to N*=8");
    }

    // 4d. Online EWMA convergence on DFlash2Drafter
    {
        strix::DFlash2Drafter df;
        df.configure_caddtree(true, 8, 1.40f);
        for (int i = 0; i < 20; ++i) {
            df.observe_single_ms(18.0);
            df.observe_verify_ms(4, 35.0);
            df.observe_verify_ms(8, 54.0);
        }
        const double c1 = df.estimate_round_cost_ms(1);
        const double c4 = df.estimate_round_cost_ms(4);
        const double c6 = df.estimate_round_cost_ms(6); // interpolated between 4 and 8!
        const double c8 = df.estimate_round_cost_ms(8);
        EXPECT_TRUE(c1 < c4 && c4 < c6 && c6 < c8, "online EWMA cost curve monotonic & interpolated");
        EXPECT_NEAR(static_cast<float>(c6 - (c4 + c8) * 0.5), 0.0f, 0.2f, "EWMA midpoint interpolation accurate");
    }
}

} // namespace

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    test_draft_tree_topology_and_masks();
    test_drafters_and_greedy_equivalence();
    test_vulkan_16node_tree_verify_parity();
    test_caddtree_budget_and_ewma();

    if (g_failures == 0) {
        std::printf("[PASS] test_draft_tree_speculation all checks passed!\n");
        return 0;
    }
    std::fprintf(stderr, "[FAIL] test_draft_tree_speculation had %d failure(s).\n", g_failures);
    return 1;
}
