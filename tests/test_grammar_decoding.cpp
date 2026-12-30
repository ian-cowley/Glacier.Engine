#include "strix/grammar.h"
#include "strix/gemma4_model.h"
#include "strix/speculative_drafter.h"
#include "strix/strix_api.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <numeric>
#include <string>
#include <vector>

namespace {

int g_failures = 0;

#define EXPECT_TRUE(cond, msg)                                                              \
    do {                                                                                    \
        if (!(cond)) {                                                                      \
            std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, (msg));          \
            ++g_failures;                                                                   \
        }                                                                                   \
    } while (0)

struct VocabBuilder {
    std::vector<std::string> pieces;
    std::vector<const char*> ptrs;
    std::vector<uint32_t>    lens;

    int32_t add(std::string s) {
        const int32_t id = static_cast<int32_t>(pieces.size());
        pieces.push_back(std::move(s));
        return id;
    }

    void finalize() {
        ptrs.resize(pieces.size());
        lens.resize(pieces.size());
        for (size_t i = 0; i < pieces.size(); ++i) {
            ptrs[i] = pieces[i].data();
            lens[i] = static_cast<uint32_t>(pieces[i].size());
        }
    }

    int32_t size() const { return static_cast<int32_t>(pieces.size()); }
};

bool mask_bit(const std::vector<uint32_t>& m, int32_t id) {
    return (m[static_cast<size_t>(id >> 5)] & (1u << static_cast<uint32_t>(id & 31))) != 0u;
}

bool feed_tokens(strix::GrammarConstraint& g,
                 const std::vector<int32_t>& toks,
                 strix_grammar_state_t& out_state) {
    strix_grammar_state_t st = g.initial_state();
    for (int32_t t : toks) {
        st = g.advance(st, t);
        if (st == strix::GrammarConstraint::kInvalidState) return false;
    }
    out_state = st;
    return true;
}

// ============================================================================
// 1. JSON Schema: strict objects, arrays, enums, const, anyOf, int/str bounds,
//    merged BPE tokens (": ", "\n  \""), control bytes & invalid UTF-8 masking
// ============================================================================
void test_json_schema_and_bpe_utf8() {
    std::printf("[test] 1. JSON Schema strict objects/arrays/enums/anyOf/bounds + BPE merged tokens + UTF-8/control masking...\n");
    strix::GrammarConstraint::cache_clear();

    VocabBuilder vb;
    const int32_t t_lbrace     = vb.add("{");
    const int32_t t_rbrace     = vb.add("}");
    const int32_t t_lbrack     = vb.add("[");
    const int32_t t_rbrack     = vb.add("]");
    const int32_t t_quote      = vb.add("\"");
    const int32_t t_colon_sp   = vb.add(": ");        // merged BPE token!
    const int32_t t_nl_indent_q= vb.add("\n  \"");    // merged BPE token!
    const int32_t t_comma_nl_q = vb.add(",\n  \"");   // merged BPE token!
    const int32_t t_q_colon_sp = vb.add("\": ");      // merged BPE token!
    const int32_t t_comma_sp   = vb.add(", ");
    const int32_t t_name       = vb.add("name");
    const int32_t t_age        = vb.add("age");
    const int32_t t_color      = vb.add("color");
    const int32_t t_tags       = vb.add("tags");
    const int32_t t_extra      = vb.add("extra");
    const int32_t t_alice      = vb.add("alice");
    const int32_t t_a          = vb.add("a");
    const int32_t t_toolong    = vb.add("abcdefg");
    const int32_t t_red_q      = vb.add("\"red\"");
    const int32_t t_blue_q     = vb.add("\"blue\"");
    const int32_t t_yellow_q   = vb.add("\"yellow\"");
    const int32_t t_42         = vb.add("42");
    const int32_t t_5          = vb.add("5");
    const int32_t t_250        = vb.add("250");
    const int32_t t_251        = vb.add("251");
    const int32_t t_neg1       = vb.add("-1");
    const int32_t t_zero       = vb.add("0");
    const int32_t t_x          = vb.add("x");
    const int32_t t_utf8_ok    = vb.add("caf\xC3\xA9"); // valid UTF-8 "café"
    const int32_t t_esc_nl     = vb.add("\\n");          // escaped newline (valid!)
    const int32_t t_raw_nl     = vb.add("\n");           // raw 0x0A control byte (INVALID in JSON string!)
    const int32_t t_raw_nul    = vb.add(std::string("\x00", 1)); // raw 0x00 (INVALID!)
    const int32_t t_raw_tab    = vb.add("\t");           // raw 0x09 (INVALID in JSON string!)
    const int32_t t_raw_ctrl   = vb.add("ok\x1F""bad");  // embedded 0x1F (INVALID!)
    const int32_t t_bad_utf8_1 = vb.add("\xFF");         // invalid UTF-8 lead
    const int32_t t_bad_utf8_2 = vb.add("\xC0\xAF");     // overlong UTF-8
    const int32_t t_bad_utf8_3 = vb.add("\xED\xA0\x80"); // UTF-16 surrogate U+D800
    const int32_t t_eos        = vb.add("<|im_end|>");
    vb.finalize();

    const char* schema = R"JSON({
        "type": "object",
        "strict": true,
        "properties": {
            "name": { "type": "string", "minLength": 2, "maxLength": 6 },
            "age":  { "type": "integer", "minimum": 10, "maximum": 250 },
            "color": { "enum": ["red", "blue"] },
            "tags": { "type": "array", "items": { "type": "string", "minLength": 1 }, "minItems": 1, "maxItems": 2 }
        },
        "required": ["name", "age", "color", "tags"],
        "additionalProperties": false
    })JSON";

    strix_grammar_options_t opts{};
    strix_grammar_default_options(&opts);
    opts.kind              = STRIX_GRAMMAR_JSON_SCHEMA;
    opts.enable_think_gate = 0;
    opts.eos_token_id      = t_eos;
    opts.tokenizer_id      = "test-bpe-json";

    strix::GrammarCompileResult cres{};
    auto g = strix::GrammarConstraint::compile(
        schema, std::strlen(schema), vb.ptrs.data(), vb.lens.data(), vb.size(), opts, &cres);
    EXPECT_TRUE(g != nullptr && cres.error_code == STRIX_GRAMMAR_OK, "strict JSON schema compiles");

    // Valid full sequence using merged BPE tokens (`\n  "`, `": `, `,\n  "`)
    strix_grammar_state_t st = strix::GrammarConstraint::kInvalidState;
    const std::vector<int32_t> valid_seq = {
        t_lbrace, t_nl_indent_q, t_name, t_q_colon_sp, t_quote, t_alice, t_quote,
        t_comma_nl_q, t_age, t_q_colon_sp, t_42,
        t_comma_nl_q, t_color, t_q_colon_sp, t_red_q,
        t_comma_nl_q, t_tags, t_q_colon_sp, t_lbrack, t_quote, t_x, t_quote, t_rbrack,
        t_rbrace
    };
    EXPECT_TRUE(feed_tokens(*g, valid_seq, st), "merged BPE JSON sequence accepted");
    EXPECT_TRUE(g->is_accepting(st), "complete JSON object is accepting");
    EXPECT_TRUE(g->is_token_allowed(st, t_eos), "EOS allowed when accepting");

    // Test string bounds, control bytes, and invalid UTF-8 right inside "name": "<HERE>
    strix_grammar_state_t st_str = strix::GrammarConstraint::kInvalidState;
    EXPECT_TRUE(feed_tokens(*g, {t_lbrace, t_nl_indent_q, t_name, t_quote, t_colon_sp, t_quote}, st_str),
                "advance into name string body");
    std::vector<uint32_t> mask(static_cast<size_t>(g->mask_words()), 0u);
    EXPECT_TRUE(g->next_mask(st_str, mask.data(), g->mask_words()) == STRIX_GRAMMAR_OK, "next_mask inside string ok");
    EXPECT_TRUE(!mask_bit(mask, t_quote), "minLength=2 blocks immediate closing quote");
    EXPECT_TRUE(!mask_bit(mask, t_toolong), "maxLength=6 blocks 7-char token");
    EXPECT_TRUE(mask_bit(mask, t_alice), "5-char 'alice' allowed");
    EXPECT_TRUE(mask_bit(mask, t_utf8_ok), "valid 4-cp UTF-8 'café' allowed");
    EXPECT_TRUE(mask_bit(mask, t_esc_nl), "escaped \\n allowed inside JSON string");
    EXPECT_TRUE(!mask_bit(mask, t_raw_nl), "raw 0x0A newline masked out inside JSON string");
    EXPECT_TRUE(!mask_bit(mask, t_raw_nul), "raw 0x00 NUL masked out inside JSON string");
    EXPECT_TRUE(!mask_bit(mask, t_raw_tab), "raw 0x09 TAB masked out inside JSON string");
    EXPECT_TRUE(!mask_bit(mask, t_raw_ctrl), "embedded 0x1F control byte masked out");
    EXPECT_TRUE(!mask_bit(mask, t_bad_utf8_1), "invalid UTF-8 0xFF masked out");
    EXPECT_TRUE(!mask_bit(mask, t_bad_utf8_2), "overlong UTF-8 0xC0 0xAF masked out");
    EXPECT_TRUE(!mask_bit(mask, t_bad_utf8_3), "UTF-16 surrogate 0xED 0xA0 0x80 masked out");
    EXPECT_TRUE(!mask_bit(mask, t_eos), "EOS masked out mid-string");

    // 1-char "a" -> still cannot close because minLength == 2
    const auto st_a = g->advance(st_str, t_a);
    EXPECT_TRUE(st_a != strix::GrammarConstraint::kInvalidState, "1 char allowed");
    EXPECT_TRUE(g->advance(st_a, t_quote) == strix::GrammarConstraint::kInvalidState, "cannot close at len 1 < minLength 2");
    // 5-char "alice" -> can close, and can add 1 more char ("a" -> len 6), then MUST close!
    const auto st_alice = g->advance(st_str, t_alice);
    const auto st_len6  = g->advance(st_alice, t_a);
    EXPECT_TRUE(st_len6 != strix::GrammarConstraint::kInvalidState, "len 6 == maxLength allowed");
    EXPECT_TRUE(g->advance(st_len6, t_a) == strix::GrammarConstraint::kInvalidState, "len 7 > maxLength rejected");
    EXPECT_TRUE(g->advance(st_len6, t_quote) != strix::GrammarConstraint::kInvalidState, "closing quote at len 6 allowed");

    // Test integer bounds [10, 250]
    strix_grammar_state_t st_age = strix::GrammarConstraint::kInvalidState;
    EXPECT_TRUE(feed_tokens(*g, {t_lbrace, t_nl_indent_q, t_age, t_q_colon_sp}, st_age), "advance to age value");
    EXPECT_TRUE(g->advance(st_age, t_neg1) == strix::GrammarConstraint::kInvalidState, "age=-1 rejected");
    EXPECT_TRUE(g->advance(st_age, t_zero) == strix::GrammarConstraint::kInvalidState, "age=0 rejected");
    EXPECT_TRUE(g->advance(st_age, t_251) == strix::GrammarConstraint::kInvalidState, "age=251 rejected");
    const auto st_5 = g->advance(st_age, t_5); // "5" can reach 50..59, so digit '5' allowed, but cannot terminate!
    EXPECT_TRUE(st_5 != strix::GrammarConstraint::kInvalidState, "prefix '5' reachable toward 50..59");
    EXPECT_TRUE(g->advance(st_5, t_comma_sp) == strix::GrammarConstraint::kInvalidState, "terminating at age=5 < 10 rejected");
    const auto st_250 = g->advance(st_age, t_250);
    EXPECT_TRUE(st_250 != strix::GrammarConstraint::kInvalidState, "age=250 accepted");
    EXPECT_TRUE(g->advance(st_250, t_comma_nl_q) != strix::GrammarConstraint::kInvalidState, "age=250 terminates cleanly");

    // Test enum rejection & additionalProperties=false & required keys
    strix_grammar_state_t st_col = strix::GrammarConstraint::kInvalidState;
    EXPECT_TRUE(feed_tokens(*g, {t_lbrace, t_nl_indent_q, t_color, t_q_colon_sp}, st_col), "advance to color");
    EXPECT_TRUE(g->advance(st_col, t_blue_q) != strix::GrammarConstraint::kInvalidState, "enum 'blue' allowed");
    EXPECT_TRUE(g->advance(st_col, t_yellow_q) == strix::GrammarConstraint::kInvalidState, "non-enum 'yellow' rejected");
    EXPECT_TRUE(g->advance(g->advance(g->initial_state(), t_lbrace), t_rbrace) == strix::GrammarConstraint::kInvalidState,
                "empty object rejected when required fields missing");
    EXPECT_TRUE(g->advance(g->advance(g->advance(g->initial_state(), t_lbrace), t_quote), t_extra) == strix::GrammarConstraint::kInvalidState,
                "undeclared key 'extra' rejected with additionalProperties:false");

    // Test array minItems=1, maxItems=2
    strix_grammar_state_t st_arr = strix::GrammarConstraint::kInvalidState;
    EXPECT_TRUE(feed_tokens(*g, {t_lbrace, t_nl_indent_q, t_tags, t_q_colon_sp, t_lbrack}, st_arr), "advance into tags array");
    EXPECT_TRUE(g->advance(st_arr, t_rbrack) == strix::GrammarConstraint::kInvalidState, "minItems=1 blocks empty []");
    auto st_arr1 = g->advance(g->advance(g->advance(st_arr, t_quote), t_x), t_quote);
    auto st_arr2 = g->advance(g->advance(g->advance(g->advance(st_arr1, t_comma_sp), t_quote), t_x), t_quote);
    EXPECT_TRUE(st_arr2 != strix::GrammarConstraint::kInvalidState, "2nd array item allowed (maxItems=2)");
    EXPECT_TRUE(g->advance(st_arr2, t_comma_sp) == strix::GrammarConstraint::kInvalidState, "3rd array item blocked by maxItems=2");
    EXPECT_TRUE(g->advance(st_arr2, t_rbrack) != strix::GrammarConstraint::kInvalidState, "closing ']' at 2 items allowed");

    // Test anyOf overlapping prefix disambiguation
    VocabBuilder vb2;
    const int32_t a_lb   = vb2.add("{");
    const int32_t a_rb   = vb2.add("}");
    const int32_t a_ka   = vb2.add("\"kind\":\"a\",");
    const int32_t a_kb   = vb2.add("\"kind\":\"b\",");
    const int32_t a_vx   = vb2.add("\"x\":7");
    const int32_t a_vy   = vb2.add("\"y\":\"hi\"");
    vb2.finalize();
    const char* anyof_schema = R"JSON({
        "anyOf": [
            {"type":"object","properties":{"kind":{"const":"a"},"x":{"type":"integer"}},"required":["kind","x"],"additionalProperties":false},
            {"type":"object","properties":{"kind":{"const":"b"},"y":{"type":"string"}},"required":["kind","y"],"additionalProperties":false}
        ]
    })JSON";
    auto ga = strix::GrammarConstraint::compile(
        anyof_schema, std::strlen(anyof_schema), vb2.ptrs.data(), vb2.lens.data(), vb2.size(), opts, &cres);
    EXPECT_TRUE(ga != nullptr, "anyOf schema compiles");
    strix_grammar_state_t sa = strix::GrammarConstraint::kInvalidState;
    EXPECT_TRUE(feed_tokens(*ga, {a_lb, a_ka, a_vx, a_rb}, sa) && ga->is_accepting(sa), "anyOf branch A accepted");
    EXPECT_TRUE(feed_tokens(*ga, {a_lb, a_kb, a_vy, a_rb}, sa) && ga->is_accepting(sa), "anyOf branch B accepted");
    EXPECT_TRUE(!feed_tokens(*ga, {a_lb, a_ka, a_vy, a_rb}, sa), "anyOf mismatched branch A+y rejected");
}

// ============================================================================
// 2. Unsupported Keyword Rejection, Recursion Depth > 16, Compile Timeout
// ============================================================================
void test_schema_errors_depth_and_timeout() {
    std::printf("[test] 2. Unsupported keywords, recursion depth > 16, compile timeout & libllguidance fallback...\n");
    VocabBuilder vb;
    vb.add("{"); vb.add("}"); vb.add("\"a\""); vb.add(":"); vb.add("1");
    vb.finalize();

    strix_grammar_options_t opts{};
    strix_grammar_default_options(&opts);
    opts.kind = STRIX_GRAMMAR_JSON_SCHEMA;
    opts.tokenizer_id = "test-err";

    const char* bad_schemas[] = {
        R"({"type":"object","properties":{"a":{"$ref":"#/$defs/Node"}}})",
        R"({"type":"object","patternProperties":{"^S_":{"type":"string"}}})",
        R"({"type":"object","dependentSchemas":{"a":{"required":["b"]}}})",
        R"({"not":{"type":"string"}})",
        R"({"if":{"type":"string"},"then":{"minLength":2},"else":{"type":"integer"}})",
        R"({"type":"array","items":{"type":"integer"},"uniqueItems":true})",
        R"({"type":"integer","multipleOf":5})"
    };
    const char* bad_names[] = {
        "$ref", "patternProperties", "dependentSchemas", "not", "if", "uniqueItems", "multipleOf"
    };

    for (size_t i = 0; i < std::size(bad_schemas); ++i) {
        strix::GrammarCompileResult res{};
        auto g = strix::GrammarConstraint::compile(
            bad_schemas[i], std::strlen(bad_schemas[i]), vb.ptrs.data(), vb.lens.data(), vb.size(), opts, &res);
        EXPECT_TRUE(g == nullptr, "unsupported schema rejected");
        EXPECT_TRUE(res.error_code == STRIX_GRAMMAR_ERR_UNSUPPORTED_KEYWORD, "error code == UNSUPPORTED_KEYWORD");
        EXPECT_TRUE(res.error_message.find(bad_names[i]) != std::string::npos, "error message names unsupported keyword");
    }

    // Recursion depth > 16 (adversarial 20-level nested schema)
    std::string deep_schema;
    for (int d = 0; d < 20; ++d) {
        deep_schema += R"({"type":"object","properties":{"n":)";
    }
    deep_schema += R"({"type":"integer"})";
    for (int d = 0; d < 20; ++d) {
        deep_schema += R"(},"required":["n"],"additionalProperties":false})";
    }
    {
        const auto t0 = std::chrono::steady_clock::now();
        strix::GrammarCompileResult res{};
        auto g = strix::GrammarConstraint::compile(
            deep_schema.data(), deep_schema.size(), vb.ptrs.data(), vb.lens.data(), vb.size(), opts, &res);
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        EXPECT_TRUE(g == nullptr, "depth-20 schema rejected");
        EXPECT_TRUE(res.error_code == STRIX_GRAMMAR_ERR_RECURSION_DEPTH, "error code == RECURSION_DEPTH");
        EXPECT_TRUE(ms <= 250.0, "adversarial recursive schema rejected well under 250ms cap");
    }

    // Compile timeout enforcement (adversarial giant quantifier expansion with 1ms deadline)
    {
        strix_grammar_options_t topts{};
        strix_grammar_default_options(&topts);
        topts.kind = STRIX_GRAMMAR_REGEX;
        topts.compile_timeout_ms = 1;
        topts.tokenizer_id = "test-timeout";
        // Build a large regex that takes >1ms to clone/expand
        std::string huge_re = "((a|b|c|d|e|f|g|h){100}){50}";
        strix::GrammarCompileResult res{};
        auto g = strix::GrammarConstraint::compile(
            huge_re.data(), huge_re.size(), vb.ptrs.data(), vb.lens.data(), vb.size(), topts, &res);
        // Either hits compile timeout OR if CPU is insanely fast, repeat with larger vocab/regex
        if (g != nullptr) {
            std::string huger_re = "(((a|b|c|d|e|f|g|h|i|j|k|l){200}){100}){10}";
            g = strix::GrammarConstraint::compile(
                huger_re.data(), huger_re.size(), vb.ptrs.data(), vb.lens.data(), vb.size(), topts, &res);
        }
        EXPECT_TRUE(g == nullptr && res.error_code == STRIX_GRAMMAR_ERR_COMPILE_TIMEOUT,
                    "adversarial compile exceeds 1ms timeout -> STRIX_GRAMMAR_ERR_COMPILE_TIMEOUT");
    }

    // Explicit missing libllguidance returns STRIX_GRAMMAR_ERR_BACKEND; AUTO falls back cleanly
    {
        strix_grammar_options_t lopts{};
        strix_grammar_default_options(&lopts);
        lopts.kind = STRIX_GRAMMAR_REGEX;
        lopts.backend = STRIX_GRAMMAR_BACKEND_LLGUIDANCE;
        lopts.llguidance_lib_path = "nonexistent_llguidance_lib_12345.dll";
        strix::GrammarCompileResult res{};
        auto g = strix::GrammarConstraint::compile("[a-z]+", 6, vb.ptrs.data(), vb.lens.data(), vb.size(), lopts, &res);
        EXPECT_TRUE(g == nullptr && res.error_code == STRIX_GRAMMAR_ERR_BACKEND,
                    "forced LLGUIDANCE backend fails cleanly when library missing");

        lopts.backend = STRIX_GRAMMAR_BACKEND_AUTO;
        auto g2 = strix::GrammarConstraint::compile("[a-z]+", 6, vb.ptrs.data(), vb.lens.data(), vb.size(), lopts, &res);
        EXPECT_TRUE(g2 != nullptr && std::strcmp(g2->backend_name(), "cleanroom") == 0,
                    "AUTO backend falls back cleanly to cleanroom when libllguidance absent");
    }
}

// ============================================================================
// 3. LRU Cache Hit/Miss & Capacity 64 Eviction
// ============================================================================
void test_lru_cache_64() {
    std::printf("[test] 3. Global (tokenizer_id, sha256(spec+opts)) LRU cache (capacity 64 eviction)...\n");
    strix::GrammarConstraint::cache_clear();
    strix::GrammarConstraint::cache_set_capacity(64u);

    VocabBuilder vb;
    vb.add("{"); vb.add("}"); vb.add("\"k\""); vb.add(":"); vb.add("1");
    vb.finalize();

    strix_grammar_options_t opts{};
    strix_grammar_default_options(&opts);
    opts.kind = STRIX_GRAMMAR_JSON_SCHEMA;
    opts.tokenizer_id = "cache-tok-v1";

    auto make_schema = [](int idx) {
        return std::string(R"({"type":"object","properties":{"k":{"type":"integer","minimum":)") +
               std::to_string(idx) + R"(}},"required":["k"],"additionalProperties":false})";
    };

    for (int i = 0; i < 64; ++i) {
        const std::string sc = make_schema(i);
        auto g = strix::GrammarConstraint::compile(sc.data(), sc.size(), vb.ptrs.data(), vb.lens.data(), vb.size(), opts);
        EXPECT_TRUE(g != nullptr, "compile cache entry");
    }
    auto st = strix::GrammarConstraint::cache_stats();
    EXPECT_TRUE(st.misses == 64 && st.hits == 0 && st.entries == 64 && st.evictions == 0 && st.capacity == 64,
                "64 distinct compiles -> 64 misses, 0 hits, 64 entries, 0 evictions");

    // Touch entry 0 -> hit + promoted to MRU (making entry 1 the LRU victim)
    {
        const std::string s0 = make_schema(0);
        auto g0 = strix::GrammarConstraint::compile(s0.data(), s0.size(), vb.ptrs.data(), vb.lens.data(), vb.size(), opts);
        EXPECT_TRUE(g0 != nullptr, "cache hit compile s0");
        st = strix::GrammarConstraint::cache_stats();
        EXPECT_TRUE(st.hits == 1 && st.misses == 64 && st.evictions == 0, "re-compile s0 hits LRU cache");
    }

    // Insert 65th schema -> evicts entry 1!
    {
        const std::string s64 = make_schema(64);
        auto g64 = strix::GrammarConstraint::compile(s64.data(), s64.size(), vb.ptrs.data(), vb.lens.data(), vb.size(), opts);
        EXPECT_TRUE(g64 != nullptr, "compile s64");
        st = strix::GrammarConstraint::cache_stats();
        EXPECT_TRUE(st.entries == 64 && st.evictions == 1 && st.misses == 65, "65th entry triggers 1 LRU eviction");

        // Entry 0 must still be a HIT; entry 1 must be a MISS
        const std::string s0 = make_schema(0);
        auto g0 = strix::GrammarConstraint::compile(s0.data(), s0.size(), vb.ptrs.data(), vb.lens.data(), vb.size(), opts);
        EXPECT_TRUE(g0 != nullptr, "s0 still cached");
        st = strix::GrammarConstraint::cache_stats();
        EXPECT_TRUE(st.hits == 2, "s0 was promoted to MRU and stayed cached");

        const std::string s1 = make_schema(1);
        auto g1 = strix::GrammarConstraint::compile(s1.data(), s1.size(), vb.ptrs.data(), vb.lens.data(), vb.size(), opts);
        EXPECT_TRUE(g1 != nullptr, "s1 recompiled");
        st = strix::GrammarConstraint::cache_stats();
        EXPECT_TRUE(st.misses == 66 && st.evictions == 2, "s1 was evicted as LRU victim");
    }
}

// ============================================================================
// 4. 128K & 256K Vocab next_mask() Median Latency Benchmark (<= 50 us gate)
// ============================================================================
double benchmark_vocab_next_mask(int32_t vocab_size) {
    VocabBuilder vb;
    vb.pieces.reserve(static_cast<size_t>(vocab_size));

    const int32_t t_lb     = vb.add("{");
    const int32_t t_rb     = vb.add("}");
    const int32_t t_q      = vb.add("\"");
    const int32_t t_k_name = vb.add("\"name\": \"");
    const int32_t t_val1   = vb.add("glacier");
    const int32_t t_val2   = vb.add("_engine");
    const int32_t t_q_age  = vb.add("\", \"age\": ");
    const int32_t t_num    = vb.add("42");
    const int32_t t_think0 = vb.add("<think>");
    const int32_t t_think1 = vb.add("</think>");
    const int32_t t_eos    = vb.add("<|im_end|>");
    (void)t_q; (void)t_think0; (void)t_think1;

    // Synthesize realistic diverse BPE vocabulary up to vocab_size (128K / 256K)
    static constexpr const char* kPrefixes[] = {
        " ", " the", "in", "re", "con", "pro", "pre", "sub", "inter", "trans",
        "\"", ":\"", ", \"", "\n  ", "0", "1", "2", "9", "{", "}", "[", "]", "a", "z"
    };
    char buf[32];
    for (int32_t i = vb.size(); i < vocab_size; ++i) {
        const char* pfx = kPrefixes[static_cast<size_t>(i) % std::size(kPrefixes)];
        const int n = std::snprintf(buf, sizeof(buf), "%s%x", pfx, static_cast<unsigned>(i));
        vb.add(std::string(buf, static_cast<size_t>(n)));
    }
    vb.finalize();

    const char* schema = R"JSON({
        "type": "object",
        "properties": {
            "name": { "type": "string", "minLength": 1 },
            "age":  { "type": "integer", "minimum": 0, "maximum": 150 }
        },
        "required": ["name", "age"],
        "additionalProperties": false
    })JSON";

    strix_grammar_options_t opts{};
    strix_grammar_default_options(&opts);
    opts.kind              = STRIX_GRAMMAR_JSON_SCHEMA;
    opts.enable_think_gate = 1;
    opts.eos_token_id      = t_eos;
    std::string tid = "bench-vocab-" + std::to_string(vocab_size);
    opts.tokenizer_id = tid.c_str();

    const auto tc0 = std::chrono::steady_clock::now();
    strix::GrammarCompileResult cres{};
    auto g = strix::GrammarConstraint::compile(
        schema, std::strlen(schema), vb.ptrs.data(), vb.lens.data(), vb.size(), opts, &cres);
    const double compile_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tc0).count();
    EXPECT_TRUE(g != nullptr && cres.error_code == STRIX_GRAMMAR_OK, "large vocab grammar compiles");

    // Walk full JSON sequence and collect states along the trajectory
    const std::vector<int32_t> seq = {t_lb, t_k_name, t_val1, t_val2, t_q_age, t_num, t_rb};
    std::vector<strix_grammar_state_t> states;
    strix_grammar_state_t cur = g->initial_state();
    states.push_back(cur);
    for (int32_t tok : seq) {
        cur = g->advance(cur, tok);
        EXPECT_TRUE(cur != strix::GrammarConstraint::kInvalidState, "large vocab sequence advance valid");
        states.push_back(cur);
    }
    EXPECT_TRUE(g->is_accepting(states.back()), "large vocab sequence accepting");

    std::vector<uint32_t> mask(static_cast<size_t>(g->mask_words()), 0u);
    // Warm up each state once (simulating steady-state cached bitmask serving)
    for (auto s : states) {
        EXPECT_TRUE(g->next_mask(s, mask.data(), g->mask_words()) == STRIX_GRAMMAR_OK, "warmup next_mask ok");
    }

    // Measure 256 next_mask() calls cycling across all states
    std::vector<double> samples_us;
    samples_us.reserve(256);
    for (int iter = 0; iter < 256; ++iter) {
        const auto s = states[static_cast<size_t>(iter) % states.size()];
        const auto t0 = std::chrono::steady_clock::now();
        const int32_t rc = g->next_mask(s, mask.data(), g->mask_words());
        const auto t1 = std::chrono::steady_clock::now();
        EXPECT_TRUE(rc == STRIX_GRAMMAR_OK, "bench next_mask ok");
        samples_us.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
    }
    std::sort(samples_us.begin(), samples_us.end());
    const double median_us = samples_us[samples_us.size() / 2];
    const double p95_us    = samples_us[(samples_us.size() * 95) / 100];
    std::printf("       vocab=%d compile=%.2f ms next_mask median=%.2f us p95=%.2f us (gate <= 50.0 us)\n",
                vocab_size, compile_ms, median_us, p95_us);
    EXPECT_TRUE(median_us <= 50.0, "next_mask() median CPU latency <= 50 us");
    return median_us;
}

void test_large_vocab_benchmarks() {
    std::printf("[test] 4. 128K & 256K vocab next_mask() median latency benchmark (<= 50 us)...\n");
    benchmark_vocab_next_mask(128000);
    benchmark_vocab_next_mask(256000);
}

// ============================================================================
// 5. <think>...</think> and Gemma <|channel>thought...<channel|> Dormancy Gate
// ============================================================================
void test_think_dormancy_gate() {
    std::printf("[test] 5. <think>...</think>, Gemma <|channel>thought...<channel|>, and tool trigger dormancy gate...\n");
    VocabBuilder vb;
    const int32_t t_think_open  = vb.add("<think>");
    const int32_t t_think_close = vb.add("</think>");
    const int32_t t_ch_open     = vb.add("<|channel>");
    const int32_t t_thought     = vb.add("thought");
    const int32_t t_ch_close    = vb.add("<channel|>");
    const int32_t t_tc_open     = vb.add("<tool_call>");
    const int32_t t_garbage     = vb.add("hmm... {{{ invalid json \x07 ???");
    const int32_t t_lbrace      = vb.add("{");
    const int32_t t_kv          = vb.add("\"ok\":true");
    const int32_t t_rbrace      = vb.add("}");
    vb.finalize();

    const char* schema = R"({"type":"object","properties":{"ok":{"type":"boolean"}},"required":["ok"],"additionalProperties":false})";

    // 5a. Qwen <think>...</think> starting dormant
    {
        strix_grammar_options_t opts{};
        strix_grammar_default_options(&opts);
        opts.kind = STRIX_GRAMMAR_JSON_SCHEMA;
        opts.enable_think_gate = 1;
        opts.start_dormant     = 1;
        opts.tokenizer_id      = "test-think-qwen";

        auto g = strix::GrammarConstraint::compile(schema, std::strlen(schema), vb.ptrs.data(), vb.lens.data(), vb.size(), opts);
        EXPECT_TRUE(g != nullptr, "compile think-gated JSON schema");
        auto st = g->initial_state();
        EXPECT_TRUE(g->is_dormant(st), "starts dormant inside <think>");
        std::vector<uint32_t> mask(static_cast<size_t>(g->mask_words()), 0u);
        EXPECT_TRUE(g->next_mask(st, mask.data(), g->mask_words()) == STRIX_GRAMMAR_OK, "dormant mask ok");
        EXPECT_TRUE(mask_bit(mask, t_garbage) && mask_bit(mask, t_think_close), "all tokens allowed while dormant");

        st = g->advance(st, t_garbage);
        EXPECT_TRUE(st != strix::GrammarConstraint::kInvalidState && g->is_dormant(st), "stays dormant during free-form reasoning");

        // Exact transition on </think>
        st = g->advance(st, t_think_close);
        EXPECT_TRUE(st != strix::GrammarConstraint::kInvalidState && !g->is_dormant(st), "arms immediately on token after </think>");
        EXPECT_TRUE(g->next_mask(st, mask.data(), g->mask_words()) == STRIX_GRAMMAR_OK, "armed mask ok");
        EXPECT_TRUE(mask_bit(mask, t_lbrace) && !mask_bit(mask, t_garbage), "post-</think> mask allows ONLY legal JSON root");

        st = g->advance(st, t_lbrace);
        st = g->advance(st, t_kv);
        st = g->advance(st, t_rbrace);
        EXPECT_TRUE(st != strix::GrammarConstraint::kInvalidState && g->is_accepting(st), "valid JSON after </think> accepted");
    }

    // 5b. Gemma 4 dynamic multi-token <|channel> + thought ... <channel|>
    {
        strix_grammar_options_t opts{};
        strix_grammar_default_options(&opts);
        opts.kind = STRIX_GRAMMAR_JSON_SCHEMA;
        opts.enable_think_gate = 1;
        opts.start_dormant     = 0;
        opts.tokenizer_id      = "test-think-gemma";

        auto g = strix::GrammarConstraint::compile(schema, std::strlen(schema), vb.ptrs.data(), vb.lens.data(), vb.size(), opts);
        EXPECT_TRUE(g != nullptr, "compile Gemma dynamic think-gate schema");
        auto st = g->initial_state();
        EXPECT_TRUE(!g->is_dormant(st), "initially ready for either grammar or think tag");
        EXPECT_TRUE(g->is_token_allowed(st, t_think_open), "<think> allowed at root");
        EXPECT_TRUE(g->is_token_allowed(st, t_ch_open), "<|channel> allowed at root");
        EXPECT_TRUE(g->is_token_allowed(st, t_lbrace), "'{' allowed at root");

        st = g->advance(st, t_ch_open);
        EXPECT_TRUE(st != strix::GrammarConstraint::kInvalidState, "advance <|channel>");
        st = g->advance(st, t_thought);
        EXPECT_TRUE(st != strix::GrammarConstraint::kInvalidState && g->is_dormant(st), "enters dormancy after <|channel>thought");
        st = g->advance(st, t_garbage);
        EXPECT_TRUE(st != strix::GrammarConstraint::kInvalidState && g->is_dormant(st), "dormant inside Gemma thought");
        st = g->advance(st, t_ch_close);
        EXPECT_TRUE(st != strix::GrammarConstraint::kInvalidState && !g->is_dormant(st), "arms immediately after <channel|>");
        EXPECT_TRUE(!g->is_token_allowed(st, t_garbage) && g->is_token_allowed(st, t_lbrace), "strictly armed after <channel|>");
    }

    // 5c. Trigger open tag (<tool_call>) arming
    {
        strix_grammar_options_t opts{};
        strix_grammar_default_options(&opts);
        opts.kind = STRIX_GRAMMAR_JSON_SCHEMA;
        opts.enable_think_gate = 0;
        opts.trigger_open_tag  = "<tool_call>";
        opts.tokenizer_id      = "test-trigger";

        auto g = strix::GrammarConstraint::compile(schema, std::strlen(schema), vb.ptrs.data(), vb.lens.data(), vb.size(), opts);
        EXPECT_TRUE(g != nullptr, "compile trigger-gated schema");
        auto st = g->initial_state();
        EXPECT_TRUE(g->is_dormant(st), "dormant before <tool_call>");
        st = g->advance(st, t_garbage);
        EXPECT_TRUE(g->is_dormant(st), "remains dormant on prose before <tool_call>");
        st = g->advance(st, t_tc_open);
        EXPECT_TRUE(!g->is_dormant(st), "arms immediately after <tool_call>");
        EXPECT_TRUE(g->is_token_allowed(st, t_lbrace) && !g->is_token_allowed(st, t_garbage), "strict JSON enforced after <tool_call>");
    }
}

// ============================================================================
// 6. FlashCUA RIL CFG, Unified-Diff CFG, Regex, OpenAI & Anthropic Tool Calls
// ============================================================================
void test_ril_diff_regex_and_tool_calls() {
    std::printf("[test] 6. FlashCUA RIL CFG, Unified-Diff CFG, Regex, and OpenAI/Anthropic Tool-Call envelopes...\n");

    // 6a. FlashCUA RIL built-in CFG
    {
        VocabBuilder vb;
        const int32_t t_click  = vb.add("\xC2\xAB""click!");
        const int32_t t_type   = vb.add("\xC2\xAB""type!");
        const int32_t t_scroll = vb.add("\xC2\xAB""scroll!");
        const int32_t t_key    = vb.add("\xC2\xAB""key!");
        const int32_t t_wait   = vb.add("\xC2\xAB""wait!");
        const int32_t t_done   = vb.add("\xC2\xAB""done\xC2\xBB");
        const int32_t t_xy     = vb.add("511,413");
        const int32_t t_close  = vb.add("\xC2\xBB");
        const int32_t t_hello  = vb.add("Hello Glacier!");
        const int32_t t_down3  = vb.add("down,3");
        const int32_t t_ctrlc  = vb.add("Ctrl+C");
        const int32_t t_ms     = vb.add("500");
        const int32_t t_badxy  = vb.add("abc,def");
        const int32_t t_badact = vb.add("\xC2\xAB""hack!");
        vb.finalize();

        strix_grammar_options_t opts{};
        strix_grammar_default_options(&opts);
        opts.kind              = STRIX_GRAMMAR_FLASHCUA_RIL;
        opts.enable_think_gate = 0;
        opts.tokenizer_id      = "test-ril";

        auto g = strix::GrammarConstraint::compile(nullptr, 0, vb.ptrs.data(), vb.lens.data(), vb.size(), opts);
        EXPECT_TRUE(g != nullptr, "FlashCUA RIL grammar compiles");
        strix_grammar_state_t st = strix::GrammarConstraint::kInvalidState;
        EXPECT_TRUE(feed_tokens(*g, {t_click, t_xy, t_close}, st) && g->is_accepting(st), "«click!511,413» accepted");
        EXPECT_TRUE(feed_tokens(*g, {t_type, t_hello, t_close}, st) && g->is_accepting(st), "«type!Hello Glacier!» accepted");
        EXPECT_TRUE(feed_tokens(*g, {t_scroll, t_down3, t_close}, st) && g->is_accepting(st), "«scroll!down,3» accepted");
        EXPECT_TRUE(feed_tokens(*g, {t_key, t_ctrlc, t_close}, st) && g->is_accepting(st), "«key!Ctrl+C» accepted");
        EXPECT_TRUE(feed_tokens(*g, {t_wait, t_ms, t_close}, st) && g->is_accepting(st), "«wait!500» accepted");
        EXPECT_TRUE(feed_tokens(*g, {t_done}, st) && g->is_accepting(st), "«done» accepted");
        EXPECT_TRUE(!feed_tokens(*g, {t_click, t_badxy, t_close}, st), "non-numeric click coords rejected");
        EXPECT_TRUE(!feed_tokens(*g, {t_badact, t_close}, st), "unknown RIL action rejected");
    }

    // 6b. Unified-Diff header CFG
    {
        VocabBuilder vb;
        const int32_t t_h1   = vb.add("--- a/src/foo.cpp\n");
        const int32_t t_h2   = vb.add("+++ b/src/foo.cpp\n");
        const int32_t t_hunk = vb.add("@@ -10,3 +10,4 @@\n");
        const int32_t t_line = vb.add("+return 42;\n");
        const int32_t t_bad  = vb.add("NOT A DIFF\n");
        vb.finalize();

        strix_grammar_options_t opts{};
        strix_grammar_default_options(&opts);
        opts.kind              = STRIX_GRAMMAR_CFG;
        opts.enable_think_gate = 0;
        opts.tokenizer_id      = "test-diff";
        auto g = strix::GrammarConstraint::compile("@unified_diff", 13, vb.ptrs.data(), vb.lens.data(), vb.size(), opts);
        EXPECT_TRUE(g != nullptr, "unified_diff CFG compiles");
        strix_grammar_state_t st = strix::GrammarConstraint::kInvalidState;
        EXPECT_TRUE(feed_tokens(*g, {t_h1, t_h2, t_hunk, t_line}, st) && g->is_accepting(st), "valid unified diff accepted");
        EXPECT_TRUE(!feed_tokens(*g, {t_bad}, st), "invalid diff header rejected");
    }

    // 6c. Regex grammar
    {
        VocabBuilder vb;
        const int32_t t_id1 = vb.add("USR-");
        const int32_t t_num = vb.add("1234");
        const int32_t t_bad = vb.add("12");
        vb.finalize();

        strix_grammar_options_t opts{};
        strix_grammar_default_options(&opts);
        opts.kind = STRIX_GRAMMAR_REGEX;
        opts.enable_think_gate = 0;
        opts.tokenizer_id = "test-regex";
        auto g = strix::GrammarConstraint::compile("^USR-[0-9]{4}$", 14, vb.ptrs.data(), vb.lens.data(), vb.size(), opts);
        EXPECT_TRUE(g != nullptr, "regex compiles");
        strix_grammar_state_t st = strix::GrammarConstraint::kInvalidState;
        EXPECT_TRUE(feed_tokens(*g, {t_id1, t_num}, st) && g->is_accepting(st), "USR-1234 matches regex");
        EXPECT_TRUE(feed_tokens(*g, {t_id1, t_bad}, st) && !g->is_accepting(st), "USR-12 incomplete (not accepting)");
    }

    // 6d. OpenAI & Anthropic Tool-Call Envelopes
    {
        VocabBuilder vb;
        const int32_t t_oai_ok   = vb.add(R"({"name":"get_weather","arguments":{"city":"London"}})");
        const int32_t t_oai_bad  = vb.add(R"({"name":"unknown_fn","arguments":{}})");
        const int32_t t_anth_ok  = vb.add(R"({"name":"calc","input":{"x":12}})");
        const int32_t t_anth_bad = vb.add(R"({"name":"calc","arguments":{"x":12}})");
        vb.finalize();

        strix_grammar_options_t opts{};
        strix_grammar_default_options(&opts);
        opts.kind              = STRIX_GRAMMAR_TOOL_CALL;
        opts.enable_think_gate = 0;
        opts.tokenizer_id      = "test-tools";

        const char* oai_tools = R"JSON([
            {"type":"function","function":{"name":"get_weather","parameters":{"type":"object","properties":{"city":{"type":"string","minLength":1}},"required":["city"],"additionalProperties":false}}}
        ])JSON";
        auto go = strix::GrammarConstraint::compile(oai_tools, std::strlen(oai_tools), vb.ptrs.data(), vb.lens.data(), vb.size(), opts);
        EXPECT_TRUE(go != nullptr, "OpenAI tool-call grammar compiles");
        strix_grammar_state_t st = strix::GrammarConstraint::kInvalidState;
        EXPECT_TRUE(feed_tokens(*go, {t_oai_ok}, st) && go->is_accepting(st), "OpenAI tool call accepted");
        EXPECT_TRUE(!feed_tokens(*go, {t_oai_bad}, st), "unknown OpenAI tool rejected");

        const char* anth_tools = R"JSON([
            {"name":"calc","input_schema":{"type":"object","properties":{"x":{"type":"integer","minimum":1}},"required":["x"],"additionalProperties":false}}
        ])JSON";
        auto ga = strix::GrammarConstraint::compile(anth_tools, std::strlen(anth_tools), vb.ptrs.data(), vb.lens.data(), vb.size(), opts);
        EXPECT_TRUE(ga != nullptr, "Anthropic tool-call grammar compiles");
        EXPECT_TRUE(feed_tokens(*ga, {t_anth_ok}, st) && ga->is_accepting(st), "Anthropic tool call accepted");
        EXPECT_TRUE(!feed_tokens(*ga, {t_anth_bad}, st), "Anthropic tool call with wrong 'arguments' key rejected");
    }
}

// ============================================================================
// Synthetic Gemma 4 GGUF Builder (for Speculative vs Non-Speculative Bit-Parity)
// ============================================================================
std::vector<uint8_t> build_synthetic_gemma4_gguf(int32_t vocab_size = 32,
                                                 int32_t d_model = 16,
                                                 int32_t n_layers = 2) {
    struct TensorSpec {
        std::string name;
        std::vector<uint64_t> ne;
        std::vector<float> data;
    };
    std::vector<TensorSpec> tensors;
    uint32_t rng_s = 0x13579BDFu;
    auto rand_vec = [&](size_t n, float scale) {
        std::vector<float> v(n);
        for (size_t i = 0; i < n; ++i) {
            rng_s = rng_s * 1664525u + 1013904223u;
            v[i] = (static_cast<float>(rng_s >> 8) * (1.0f / 16777216.0f) - 0.5f) * scale;
        }
        return v;
    };
    auto ones_vec = [&](size_t n) { return std::vector<float>(n, 1.0f); };

    const int32_t n_heads = 2, n_kv_heads = 1, head_dim = 8, ffn_dim = 32;
    tensors.push_back({"token_embd.weight", {static_cast<uint64_t>(d_model), static_cast<uint64_t>(vocab_size)},
                       rand_vec(static_cast<size_t>(vocab_size) * d_model, 0.4f)});
    tensors.push_back({"output_norm.weight", {static_cast<uint64_t>(d_model)}, ones_vec(d_model)});
    tensors.push_back({"output.weight", {static_cast<uint64_t>(d_model), static_cast<uint64_t>(vocab_size)},
                       rand_vec(static_cast<size_t>(vocab_size) * d_model, 0.45f)});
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
    auto put_u32 = [&](uint32_t v) { const auto* p = reinterpret_cast<const uint8_t*>(&v); buf.insert(buf.end(), p, p + 4); };
    auto put_u64 = [&](uint64_t v) { const auto* p = reinterpret_cast<const uint8_t*>(&v); buf.insert(buf.end(), p, p + 8); };
    auto put_f32 = [&](float v)    { const auto* p = reinterpret_cast<const uint8_t*>(&v); buf.insert(buf.end(), p, p + 4); };
    auto put_str = [&](const std::string& s) { put_u64(s.size()); buf.insert(buf.end(), s.begin(), s.end()); };
    auto kv_str  = [&](const std::string& k, const std::string& v) { put_str(k); put_u32(8u); put_str(v); };
    auto kv_u32  = [&](const std::string& k, uint32_t v)           { put_str(k); put_u32(4u); put_u32(v); };
    auto kv_f32  = [&](const std::string& k, float v)              { put_str(k); put_u32(6u); put_f32(v); };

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
        put_u32(0u);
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
// 7. CoW Tree Branching, O(1) Rollback, PromptLookupDrafter Pruning &
//    Exact Bit-Parity: Speculative DraftTree vs Non-Speculative Grammar Decode
// ============================================================================
void test_cow_branching_and_speculative_parity() {
    std::printf("[test] 7. CoW tree branching, O(1) rollback, and exact speculative vs non-speculative grammar bit-parity...\n");

    VocabBuilder vb;
    const int32_t t_lb    = vb.add("{");        // 0
    const int32_t t_rb    = vb.add("}");        // 1
    const int32_t t_k_a   = vb.add("\"a\":");   // 2
    const int32_t t_k_b   = vb.add("\"b\":");   // 3
    const int32_t t_comma = vb.add(",");        // 4
    const int32_t t_1     = vb.add("1");        // 5
    const int32_t t_2     = vb.add("2");        // 6
    const int32_t t_3     = vb.add("3");        // 7
    const int32_t t_true  = vb.add("true");     // 8
    const int32_t t_false = vb.add("false");    // 9
    const int32_t t_junk0 = vb.add("JUNK");     // 10
    const int32_t t_junk1 = vb.add("INVALID");  // 11
    const int32_t t_lbr   = vb.add("[");        // 12
    const int32_t t_rbr   = vb.add("]");        // 13
    const int32_t t_sp    = vb.add(" ");        // 14
    const int32_t t_eos   = vb.add("<eos>");    // 15
    while (vb.size() < 32) {
        vb.add("pad_" + std::to_string(vb.size()));
    }
    vb.finalize();

    const char* schema = R"JSON({
        "type": "array",
        "items": {
            "type": "object",
            "properties": {
                "a": { "type": "integer", "minimum": 1, "maximum": 3 },
                "b": { "type": "boolean" }
            },
            "required": ["a", "b"],
            "additionalProperties": false
        },
        "minItems": 2,
        "maxItems": 4
    })JSON";

    strix_grammar_options_t opts{};
    strix_grammar_default_options(&opts);
    opts.kind              = STRIX_GRAMMAR_JSON_SCHEMA;
    opts.enable_think_gate = 0;
    opts.eos_token_id      = t_eos;
    opts.tokenizer_id      = "test-spec-parity";

    auto g_base = strix::GrammarConstraint::compile(schema, std::strlen(schema), vb.ptrs.data(), vb.lens.data(), vb.size(), opts);
    auto g_spec = strix::GrammarConstraint::compile(schema, std::strlen(schema), vb.ptrs.data(), vb.lens.data(), vb.size(), opts);
    EXPECT_TRUE(g_base != nullptr && g_spec != nullptr, "compile grammar for parity test");

    // 7a. Direct CoW tree branching & O(1) rollback check
    {
        const auto s0   = g_spec->initial_state();
        const auto s_br = g_spec->advance(s0, t_lbr);
        const auto s_ob = g_spec->advance(s_br, t_lb);
        const size_t nodes_before = g_spec->state_node_count();

        // Branch 2 parallel paths from s_ob without mutating s_ob:
        //   Branch 1: "a": -> 1 -> , -> "b": -> true -> }
        //   Branch 2: "b": -> false -> , -> "a": -> 3 -> }
        const auto b1_1 = g_spec->advance(s_ob, t_k_a);
        const auto b1_2 = g_spec->advance(b1_1, t_1);
        const auto b1_3 = g_spec->advance(b1_2, t_comma);
        const auto b1_4 = g_spec->advance(b1_3, t_k_b);
        const auto b1_5 = g_spec->advance(b1_4, t_true);
        const auto b1_6 = g_spec->advance(b1_5, t_rb);

        const auto b2_1 = g_spec->advance(s_ob, t_k_b);
        const auto b2_2 = g_spec->advance(b2_1, t_false);
        const auto b2_3 = g_spec->advance(b2_2, t_comma);
        const auto b2_4 = g_spec->advance(b2_3, t_k_a);
        const auto b2_5 = g_spec->advance(b2_4, t_3);
        const auto b2_6 = g_spec->advance(b2_5, t_rb);

        EXPECT_TRUE(b1_6 != strix::GrammarConstraint::kInvalidState, "CoW branch 1 valid");
        EXPECT_TRUE(b2_6 != strix::GrammarConstraint::kInvalidState, "CoW branch 2 valid");
        // Verify O(1) node creation per step (12 transitions -> +12 CoW nodes, zero full copies!)
        EXPECT_TRUE(g_spec->state_node_count() == nodes_before + 12u, "exact O(1) CoW node allocation per branch step");
        // O(1) rollback to s_ob: parent handle s_ob is completely untouched and still allows BOTH "a": and "b":
        EXPECT_TRUE(g_spec->is_token_allowed(s_ob, t_k_a) && g_spec->is_token_allowed(s_ob, t_k_b),
                    "O(1) rollback to parent handle preserves exact parent state");
        // O(1) rollback to intermediate node b1_2: only ',' is allowed (since "b" is required)
        EXPECT_TRUE(g_spec->is_token_allowed(b1_2, t_comma) && !g_spec->is_token_allowed(b1_2, t_rb),
                    "O(1) rollback to accepted intermediate node b1_2 exact");
    }

    // 7b. PromptLookupDrafter prunes illegal draft tokens via GrammarConstraint
    {
        g_spec->reset_session_states();
        const auto s_root = g_spec->advance(g_spec->advance(g_spec->initial_state(), t_lbr), t_lb);
        strix::PromptLookupDrafter pld;
        pld.set_config(1, 8, /*allow_3gram=*/true, /*max_branches=*/2);
        // Context has a matching 4-gram followed by valid ("a":, 2) then ILLEGAL (t_junk0)!
        const int32_t ctx[] = {
            t_sp, t_sp, t_lbr, t_lb, t_k_a, t_2, t_junk0, t_junk1,
            t_sp, t_sp, t_lbr
        };
        pld.reset_context(ctx, static_cast<int32_t>(std::size(ctx)));
        pld.set_grammar(g_spec.get(), s_root);

        strix::SpeculativeTargetView view{};
        strix::DraftTree tree{};
        EXPECT_TRUE(pld.draft_tree(nullptr, view, t_lb, 12, 8, &tree), "PromptLookupDrafter drafts legal prefix");
        EXPECT_TRUE(tree.has_grammar_states, "DraftTree populated CoW grammar_states");
        EXPECT_TRUE(tree.num_nodes == 3, "PromptLookupDrafter pruned illegal token t_junk0 before tree insertion");
        EXPECT_TRUE(tree.token_ids[1] == t_k_a && tree.token_ids[2] == t_2, "drafted nodes are strictly legal");
        EXPECT_TRUE(tree.grammar_states[0] == s_root &&
                    tree.grammar_states[1] != strix::GrammarConstraint::kInvalidState &&
                    tree.grammar_states[2] != strix::GrammarConstraint::kInvalidState,
                    "DraftTree nodes hold valid CoW grammar handles");
    }

    // 7c. End-to-end Gemma4Runner greedy bit-parity:
    //     Non-speculative grammar-constrained decode == Speculative DraftTree grammar-constrained decode!
    {
        const auto gguf = build_synthetic_gemma4_gguf(32, 16, 2);
        strix::Gemma4LoadOptions lopts{};
        lopts.force_cpu   = true;
        lopts.max_seq_len = 128;
        lopts.max_batch   = 32;

        strix::Gemma4Runner runner_base;
        strix::Gemma4Runner runner_spec;
        std::string err;
        EXPECT_TRUE(runner_base.init_from_buffer(lopts, gguf.data(), gguf.size(), &err), "init baseline Gemma4Runner");
        EXPECT_TRUE(runner_spec.init_from_buffer(lopts, gguf.data(), gguf.size(), &err), "init speculative Gemma4Runner");

        // Prompt contains repeated JSON patterns so PromptLookupDrafter triggers DraftTree speculation!
        const int32_t prompt[] = {
            t_lbr, t_lb, t_k_a, t_1, t_comma, t_k_b, t_true, t_rb, t_comma,
            t_lb, t_k_a, t_2, t_comma, t_k_b, t_false, t_rb, t_rbr, t_sp,
            t_lbr, t_lb, t_k_a, t_1, t_comma, t_k_b, t_true, t_rb, t_comma,
            t_lb, t_k_a, t_2, t_comma, t_k_b, t_false, t_rb, t_rbr
        };

        strix_gen_params_t gp{};
        gp.max_tokens  = 24;
        gp.temperature = 0.0f;
        gp.top_k       = 1;
        gp.top_p       = 0.95f;

        auto cb = [](int32_t tok, const char*, void* ud) -> int {
            static_cast<std::vector<int32_t>*>(ud)->push_back(tok);
            return 0;
        };

        std::vector<int32_t> base_toks;
        runner_base.set_grammar(g_base.get());
        const int32_t n_base = runner_base.generate(prompt, static_cast<int32_t>(std::size(prompt)), gp, cb, &base_toks, nullptr);

        std::vector<int32_t> spec_toks;
        strix::PromptLookupDrafter pld;
        pld.set_config(1, 6, /*allow_3gram=*/true, /*max_branches=*/2);
        runner_spec.set_drafter(&pld);
        runner_spec.set_grammar(g_spec.get());
        const int32_t n_spec = runner_spec.generate(prompt, static_cast<int32_t>(std::size(prompt)), gp, cb, &spec_toks, nullptr);

        EXPECT_TRUE(n_base > 0 && n_spec == n_base, "both grammar runs generated identical length");
        EXPECT_TRUE(base_toks == spec_toks, "EXACT BIT-PARITY between speculative DraftTree and non-speculative grammar decode");

        // Verify generated sequence is 100% valid under the grammar (zero illegal tokens!)
        g_base->reset_session_states();
        strix_grammar_state_t verify_st = g_base->initial_state();
        std::string decoded;
        for (int32_t tok : spec_toks) {
            verify_st = g_base->advance(verify_st, tok);
            EXPECT_TRUE(verify_st != strix::GrammarConstraint::kInvalidState, "every emitted token is strictly grammar-valid");
            if (tok >= 0 && tok < vb.size()) decoded += vb.pieces[static_cast<size_t>(tok)];
        }
        std::printf("       End-to-end grammar-constrained output (%d tokens, 0 divergence): %s\n",
                    n_spec, decoded.c_str());
    }
}

} // namespace

int main() {
    test_json_schema_and_bpe_utf8();
    test_schema_errors_depth_and_timeout();
    test_lru_cache_64();
    test_large_vocab_benchmarks();
    test_think_dormancy_gate();
    test_ril_diff_regex_and_tool_calls();
    test_cow_branching_and_speculative_parity();

    if (g_failures == 0) {
        std::printf("[PASS] test_grammar_decoding all checks passed!\n");
        return 0;
    }
    std::fprintf(stderr, "[FAIL] test_grammar_decoding had %d failure(s).\n", g_failures);
    return 1;
}
