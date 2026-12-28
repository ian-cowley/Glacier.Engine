#include "strix/logprobs.h"
#include "strix/suffix_decoder.h"

#include <cmath>
#include <cstdio>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

namespace {

int g_failures = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++g_failures;
    } else {
        std::printf("PASS: %s\n", msg);
    }
}

void test_logprobs_exact_softmax_and_edge_cases() {
    // 1. Exact log-softmax parity vs reference double precision
    const std::vector<float> logits = {1.0f, 3.0f, 2.0f, -1.0f, 3.0f, 0.5f};
    const int32_t vocab = static_cast<int32_t>(logits.size());
    double max_l = -1e300;
    for (float v : logits) max_l = std::max(max_l, static_cast<double>(v));
    double s = 0.0;
    for (float v : logits) s += std::exp(static_cast<double>(v) - max_l);
    const double log_z = max_l + std::log(s);

    strix::TokenLogprobRecord rec{};
    bool ok = strix::compute_token_logprobs(logits.data(), vocab, /*chosen=*/2, /*top_k=*/3, &rec);
    check(ok, "compute_token_logprobs succeeds on finite logits");
    check(rec.token_id == 2, "chosen token_id preserved");
    check(std::fabs(static_cast<double>(rec.logprob) - (2.0 - log_z)) < 1e-6,
          "chosen logprob matches double-precision log_softmax (<1e-6)");
    check(rec.top_logprobs.size() == 3, "top_logprobs returns exact requested k=3");
    // Deterministic tie-breaking: token 1 and token 4 both have logit 3.0 -> token 1 first!
    check(rec.top_logprobs[0].token_id == 1 && rec.top_logprobs[1].token_id == 4 && rec.top_logprobs[2].token_id == 2,
          "top_logprobs sorted descending with smaller-id tie-break");
    check(std::fabs(static_cast<double>(rec.top_logprobs[0].logprob) - (3.0 - log_z)) < 1e-6,
          "top-1 logprob matches double-precision log_softmax");

    // 2. Large-magnitude shift stability (+10000.0f would overflow naive exp!)
    const std::vector<float> big = {10000.0f, 10001.0f, 9999.0f};
    strix::TokenLogprobRecord big_rec{};
    ok = strix::compute_token_logprobs(big.data(), 3, 1, 3, &big_rec);
    double big_z = 10001.0 + std::log(std::exp(-1.0) + 1.0 + std::exp(-2.0));
    check(ok && std::isfinite(big_rec.logprob), "shift stability handles +10001 logits without Inf/NaN");
    check(std::fabs(static_cast<double>(big_rec.logprob) - (10001.0 - big_z)) < 1e-5,
          "shift-stable logprob accurate (<1e-5)");

    // 3. NaN / Inf skipping & all-NaN fail-closed
    const float inf = std::numeric_limits<float>::infinity();
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const std::vector<float> messy = {nan, inf, 0.0f, 0.0f, -inf};
    strix::TokenLogprobRecord messy_rec{};
    ok = strix::compute_token_logprobs(messy.data(), static_cast<int32_t>(messy.size()), 2, 5, &messy_rec);
    check(ok && messy_rec.top_logprobs.size() == 2, "NaN/Inf logits skipped cleanly");
    check(std::fabs(static_cast<double>(messy_rec.logprob) - std::log(0.5)) < 1e-6,
          "two finite equal logits yield exact log(0.5)");

    const std::vector<float> all_nan = {nan, nan};
    check(!strix::compute_token_logprobs(all_nan.data(), 2, 0, 2, &messy_rec),
          "all-NaN logits fail closed cleanly");

    // 4. top_k clamping to [0, 20]
    std::vector<float> v64(64, 0.0f);
    v64[17] = 5.0f;
    strix::TokenLogprobRecord clamp_rec{};
    ok = strix::compute_token_logprobs(v64.data(), 64, 17, 99, &clamp_rec);
    check(ok && clamp_rec.top_logprobs.size() == 20 && clamp_rec.top_logprobs[0].token_id == 17,
          "top_k clamped to OpenAI max 20");
    ok = strix::compute_token_logprobs(v64.data(), 64, 17, 0, &clamp_rec);
    check(ok && clamp_rec.top_logprobs.empty(), "top_k=0 returns empty top_logprobs array");

    // 5. OpenAI JSON schema + UTF-8 bytes encoding (including multi-byte UTF-8)
    std::ostringstream os;
    auto dec = [](int32_t id) -> std::string {
        if (id == 2) return std::string("\xC3\xA9"); // UTF-8 'é' (195, 169)
        if (id == 1) return "hi";
        return "x";
    };
    auto esc = [](const std::string& s) -> std::string { return s; };
    strix::append_token_logprob_entry_json(os, rec, dec, esc);
    const std::string js = os.str();
    check(js.find("\"bytes\":[195,169]") != std::string::npos,
          "JSON encodes multi-byte UTF-8 bytes array accurately");
    check(js.find("\"top_logprobs\":[{\"token\":\"hi\"") != std::string::npos,
          "JSON emits OpenAI top_logprobs array schema");
}

void test_suffix_moe_safety_guard() {
    // Dense models get full N=16
    auto dense = strix::effective_suffix_max_nodes(16, /*n_experts=*/0, /*top_k=*/1);
    check(dense.effective_max_nodes == 16 && !dense.capped && !dense.disabled,
          "Dense model (n_experts=0) allows full N=16 SuffixDecoding tree");
    auto dense1 = strix::effective_suffix_max_nodes(16, /*n_experts=*/1, /*top_k=*/1);
    check(dense1.effective_max_nodes == 16 && !dense1.capped,
          "Dense model (n_experts=1) allows full N=16 SuffixDecoding tree");

    // Medium MoE capped at 8
    auto med = strix::effective_suffix_max_nodes(16, /*n_experts=*/64, /*top_k=*/4);
    check(med.effective_max_nodes == 8 && med.capped && !med.disabled,
          "Medium MoE (E=64) caps SuffixDecoding tree to N<=8");

    // Wide sparse MoE strictly capped at N<=4
    auto g4 = strix::effective_suffix_max_nodes(16, /*n_experts=*/128, /*top_k=*/8);
    check(g4.effective_max_nodes == 4 && g4.capped && !g4.disabled,
          "Gemma4-26B-A4B (E=128, k=8) strictly capped to N<=4");
    auto q4 = strix::effective_suffix_max_nodes(16, /*n_experts=*/256, /*top_k=*/8);
    check(q4.effective_max_nodes == 4 && q4.capped && !q4.disabled,
          "Qwen4-35B-A3B (E=256, k=8) strictly capped to N<=4");
    auto nc = strix::effective_suffix_max_nodes(16, /*n_experts=*/512, /*top_k=*/10);
    check(nc.effective_max_nodes == 4 && nc.capped && !nc.disabled,
          "NemoChonk-95B (E=512, k=10) strictly capped to N<=4 (avoids 0.54x cliff)");

    // Explicit disable on wide sparse MoE
    auto nc_off = strix::effective_suffix_max_nodes(16, /*n_experts=*/512, /*top_k=*/10, /*disable_on_wide_moe=*/true);
    check(nc_off.effective_max_nodes == 0 && nc_off.disabled && nc_off.capped,
          "disable_on_wide_moe=true fully disables SuffixDecoding on NemoChonk-95B");

    // Small request stays small
    auto small = strix::effective_suffix_max_nodes(3, /*n_experts=*/512, /*top_k=*/10);
    check(small.effective_max_nodes == 3 && !small.capped,
          "Requested N=3 stays 3 even on wide MoE");
}

void test_suffix_tree_hit_rate_branching_and_lossless_verify() {
    strix::SuffixTreeIndex global(16, 100000);
    // Two repeating repository code patterns sharing prefix [10, 11, 12] then branching!
    const std::vector<int32_t> pattern_a = {
        10, 11, 12, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30
    };
    const std::vector<int32_t> pattern_b = {
        10, 11, 12, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50
    };
    for (int rep = 0; rep < 3; ++rep) {
        global.append_sequence(pattern_a.data(), static_cast<int32_t>(pattern_a.size()), rep * 2);
        global.append_boundary();
        global.append_sequence(pattern_b.data(), static_cast<int32_t>(pattern_b.size()), rep * 2 + 1);
        global.append_boundary();
    }
    // Weight pattern_a slightly higher to confirm deterministic probability ranking
    global.append_sequence(pattern_a.data(), static_cast<int32_t>(pattern_a.size()), 99);
    global.append_boundary();

    // 1. Dense drafter (N=16) proposes valid branching tree containing BOTH branches [20.. and 40..]
    strix::SuffixDecoderDrafter drafter(&global, 16, 65536);
    drafter.set_config(/*max_nodes=*/16, /*min_match_len=*/2, /*min_prob=*/0.03f, /*max_tree_depth=*/12);
    const std::vector<int32_t> prompt = {99, 10, 11, 12};
    drafter.reset_context(prompt.data(), static_cast<int32_t>(prompt.size()));

    strix::SpeculativeTargetView view{};
    strix::DraftTree tree{};
    bool drafted = drafter.draft_tree(nullptr, view, /*anchor_tok=*/12, /*start_pos=*/3, /*max_nodes=*/16, &tree);
    check(drafted && tree.is_valid(), "SuffixDecoderDrafter produces valid branching DraftTree");
    check(tree.num_nodes == 16, "Dense N=16 fills DraftTree budget");
    check(drafter.last_used_global() && drafter.last_match_len() == 3,
          "Cross-session global suffix tree matched length=3");

    bool saw_branch_a = false, saw_branch_b = false;
    for (int32_t i = 1; i < tree.num_nodes; ++i) {
        if (tree.parent_idx[i] == 0 && tree.token_ids[i] == 20) saw_branch_a = true;
        if (tree.parent_idx[i] == 0 && tree.token_ids[i] == 40) saw_branch_b = true;
    }
    check(saw_branch_a && saw_branch_b, "Multi-branch DraftTree covers BOTH alternative continuations (20 & 40)");

    // 2. Exact lossless verification simulation against BOTH pattern_a and pattern_b
    auto simulate_lossless_verify = [&](const std::vector<int32_t>& truth, int32_t start_idx, int32_t max_n) {
        strix::SuffixDecoderDrafter d(&global, 16, 65536);
        d.set_config(max_n, 2, 0.03f, 12);
        std::vector<int32_t> init(truth.begin(), truth.begin() + start_idx);
        d.reset_context(init.data(), static_cast<int32_t>(init.size()));

        std::vector<int32_t> emitted(init.begin(), init.end());
        int32_t pos = start_idx;
        int32_t rounds = 0;
        int32_t hits = 0;
        while (pos < static_cast<int32_t>(truth.size())) {
            strix::DraftTree t{};
            bool ok = d.draft_tree(nullptr, view, emitted.back(), pos - 1, max_n, &t);
            if (ok && t.num_nodes > 1) {
                ++hits;
                // Oracle target picks exact ground-truth token at each node along matched prefix
                int32_t target_per_node[strix::DraftTree::kMaxNodes]{};
                for (int32_t ni = 0; ni < t.num_nodes; ++ni) {
                    const int32_t tgt_idx = pos + t.depth[ni];
                    target_per_node[ni] = (tgt_idx < static_cast<int32_t>(truth.size()))
                        ? truth[static_cast<size_t>(tgt_idx)]
                        : -999;
                }
                const auto res = strix::find_longest_accepted_path(t, target_per_node, max_n);
                for (int32_t i = 0; i < res.emitted_len; ++i) {
                    if (res.emitted_tokens[i] == -999) break;
                    emitted.push_back(res.emitted_tokens[i]);
                    d.push_token(res.emitted_tokens[i]);
                    ++pos;
                }
            } else {
                const int32_t tok = truth[static_cast<size_t>(pos)];
                emitted.push_back(tok);
                d.push_token(tok);
                ++pos;
            }
            ++rounds;
        }
        return std::tuple<bool, int32_t, int32_t>{emitted == truth, rounds, hits};
    };

    auto [exact_a, rounds_a, hits_a] = simulate_lossless_verify(pattern_a, 3, 16);
    auto [exact_b, rounds_b, hits_b] = simulate_lossless_verify(pattern_b, 3, 16);
    check(exact_a && exact_b, "Lossless verification reproduces pattern_a & pattern_b bit-identically");
    check(hits_a >= 1 && rounds_a < static_cast<int32_t>(pattern_a.size() - 3),
          "SuffixDecoding reduces verify rounds dramatically on pattern_a");
    check(hits_b >= 1 && rounds_b < static_cast<int32_t>(pattern_b.size() - 3),
          "Multi-branch tree accelerates secondary branch pattern_b on round 1");

    // 3. Guarded MoE drafter physically enforces N<=4 even if caller asks for max_nodes=16
    strix::SuffixDecoderDrafter moe_drafter(&global, 16, 65536);
    auto guard = strix::effective_suffix_max_nodes(16, 512, 10);
    moe_drafter.set_config(guard.effective_max_nodes, 2, 0.03f, 12);
    moe_drafter.reset_context(prompt.data(), static_cast<int32_t>(prompt.size()));
    strix::DraftTree moe_tree{};
    bool moe_ok = moe_drafter.draft_tree(nullptr, view, 12, 3, /*caller asks for*/16, &moe_tree);
    check(moe_ok && moe_tree.is_valid() && moe_tree.num_nodes <= 4,
          "Guarded NemoChonk drafter clamps output DraftTree.num_nodes <= 4");

    // 4. Boundary safety: drafts never cross boundary token (-1 or custom stop token)
    strix::SuffixDecoderDrafter bd_drafter(&global, 16, 65536);
    bd_drafter.set_config(16, 2, 0.03f, 12);
    bd_drafter.set_boundary_predicate([](int32_t tok) { return tok == 22; });
    bd_drafter.reset_context(prompt.data(), static_cast<int32_t>(prompt.size()));
    strix::DraftTree bd_tree{};
    bd_drafter.draft_tree(nullptr, view, 12, 3, 16, &bd_tree);
    bool saw_boundary = false;
    for (int32_t i = 1; i < bd_tree.num_nodes; ++i) {
        if (bd_tree.token_ids[i] == 22) saw_boundary = true;
    }
    check(!saw_boundary, "SuffixDecoderDrafter never emits boundary/stop tokens inside DraftTree");

    // 5. Rollback safety
    bd_drafter.rollback_state(2);
    check(bd_drafter.context_size() == 2, "rollback_state truncates context cleanly");
}

} // namespace

int main() {
    test_logprobs_exact_softmax_and_edge_cases();
    test_suffix_moe_safety_guard();
    test_suffix_tree_hit_rate_branching_and_lossless_verify();
    if (g_failures > 0) {
        std::fprintf(stderr, "TOTAL FAILURES: %d\n", g_failures);
        return 1;
    }
    std::printf("ALL BETA-2 TESTS PASSED (0 failures)\n");
    return 0;
}
