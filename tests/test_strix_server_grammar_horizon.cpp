#include "strix/server_grammar_horizon.h"
#include "strix/dense_gqa_model.h"
#include "strix/grammar.h"
#include "strix/horizon_kv.h"
#include "strix/speculative_drafter.h"

#include <array>
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

#define TEST_ASSERT(cond, msg)                                                                  \
    do {                                                                                        \
        if (!(cond)) {                                                                          \
            std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, (msg));              \
            std::exit(1);                                                                       \
        }                                                                                       \
    } while (0)

struct SyntheticVocab {
    std::vector<std::string> pieces;
    std::vector<const char*> ptrs;
    std::vector<uint32_t>    lens;
    int32_t                  eos_id = -1;

    int32_t add(const std::string& s) {
        const int32_t id = static_cast<int32_t>(pieces.size());
        pieces.push_back(s);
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

    int32_t find(const std::string& s) const {
        for (size_t i = 0; i < pieces.size(); ++i) {
            if (pieces[i] == s) return static_cast<int32_t>(i);
        }
        return -1;
    }
};

SyntheticVocab build_test_vocab() {
    SyntheticVocab v;
    for (int b = 0x20; b <= 0x7E; ++b) {
        v.add(std::string(1, static_cast<char>(b)));
    }
    v.add("\n");
    v.add("\t");
    v.add(std::string(1, '\0'));
    v.add("{\"ok\":");
    v.add("true");
    v.add("false");
    v.add("\"name\":");
    v.add("\"arguments\":");
    v.add("\"search_workspace\"");
    v.add("\"read_file\"");
    v.add("\"pattern\"");
    v.add("\"directory\"");
    v.add("\"path\"");
    v.add("\"PeerBounceService\"");
    v.add("\"Glacier.Serve/src\"");
    v.add("<think>");
    v.add("</think>");
    v.add("<|channel>thought");
    v.add("<channel|>");
    v.add("<tool_call>");
    v.add("</tool_call>");
    v.add("FINAL_ANSWER: ");
    v.add("«click!");
    v.add("«done»");
    v.add("»");
    v.add("thinking step ");
    v.add("Let me search: ");
    v.eos_id = v.add("");
    v.finalize();
    return v;
}

void test_response_format_variants(const SyntheticVocab& v) {
    std::printf("[test] 1. response_format (json_schema strict, json_object, regex, grammar, flashcua_ril, text)...\n");

    // 1a. Strict JSON Schema
    {
        const std::string body = R"({
            "model": "qwen4",
            "messages": [{"role": "user", "content": "hi"}],
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "status_obj",
                    "strict": true,
                    "schema": {
                        "type": "object",
                        "required": ["ok"],
                        "additionalProperties": false,
                        "properties": { "ok": { "type": "boolean" } }
                    }
                }
            }
        })";
        strix::server::ServerGrammarSpec spec{};
        int status = 0;
        std::string err_json;
        TEST_ASSERT(strix::server::parse_chat_grammar_request(body, false, false, false, spec, status, err_json),
                    "strict json_schema parse failed");
        TEST_ASSERT(spec.enabled && spec.kind == STRIX_GRAMMAR_JSON_SCHEMA && spec.strict_json,
                    "expected enabled strict JSON schema");

        std::unique_ptr<strix::GrammarConstraint> gc;
        TEST_ASSERT(strix::server::compile_server_grammar_for_vocab(
                        v.ptrs.data(), v.lens.data(), static_cast<int32_t>(v.pieces.size()),
                        v.eos_id, "test-server-vocab", spec, gc, status, err_json),
                    "strict json_schema compile failed");
        TEST_ASSERT(gc != nullptr && status == 200, "expected valid compiled grammar");

        uint64_t st = gc->initial_state();
        TEST_ASSERT(gc->is_token_allowed(st, v.find("{\"ok\":")), "merged BPE '{\"ok\":' should be allowed");
        TEST_ASSERT(!gc->is_token_allowed(st, v.find("thinking step ")), "free text must be masked");
        st = gc->advance(st, v.find("{\"ok\":"));
        TEST_ASSERT(st != strix::GrammarConstraint::kInvalidState, "advance '{\"ok\":' failed");
        st = gc->advance(st, v.find("true"));
        TEST_ASSERT(st != strix::GrammarConstraint::kInvalidState, "advance 'true' failed");
        st = gc->advance(st, v.find("}"));
        TEST_ASSERT(st != strix::GrammarConstraint::kInvalidState, "advance '}' failed");
        TEST_ASSERT(gc->is_accepting(st), "valid JSON object should be accepting");
    }

    // 1b. json_object
    {
        const std::string body = R"({"response_format":{"type":"json_object"}})";
        strix::server::ServerGrammarSpec spec{};
        int status = 0;
        std::string err_json;
        TEST_ASSERT(strix::server::parse_chat_grammar_request(body, false, false, false, spec, status, err_json),
                    "json_object parse failed");
        TEST_ASSERT(spec.enabled && !spec.strict_json, "expected enabled non-strict json_object");
        std::unique_ptr<strix::GrammarConstraint> gc;
        TEST_ASSERT(strix::server::compile_server_grammar_for_vocab(
                        v.ptrs.data(), v.lens.data(), static_cast<int32_t>(v.pieces.size()),
                        v.eos_id, "test-server-vocab", spec, gc, status, err_json),
                    "json_object compile failed");
        TEST_ASSERT(gc->is_token_allowed(gc->initial_state(), v.find("{")), "json_object must allow '{'");
    }

    // 1c. regex
    {
        const std::string body = R"({"response_format":{"type":"regex","regex":"FINAL_ANSWER: [0-9]+"}})";
        strix::server::ServerGrammarSpec spec{};
        int status = 0;
        std::string err_json;
        TEST_ASSERT(strix::server::parse_chat_grammar_request(body, false, false, false, spec, status, err_json),
                    "regex parse failed");
        TEST_ASSERT(spec.enabled && spec.kind == STRIX_GRAMMAR_REGEX, "expected regex kind");
        std::unique_ptr<strix::GrammarConstraint> gc;
        TEST_ASSERT(strix::server::compile_server_grammar_for_vocab(
                        v.ptrs.data(), v.lens.data(), static_cast<int32_t>(v.pieces.size()),
                        v.eos_id, "test-server-vocab", spec, gc, status, err_json),
                    "regex compile failed");
        uint64_t st = gc->initial_state();
        TEST_ASSERT(gc->is_token_allowed(st, v.find("FINAL_ANSWER: ")), "regex must allow prefix");
        TEST_ASSERT(!gc->is_token_allowed(st, v.find("{")), "regex must block '{'");
        st = gc->advance(st, v.find("FINAL_ANSWER: "));
        st = gc->advance(st, v.find("4"));
        st = gc->advance(st, v.find("2"));
        TEST_ASSERT(gc->is_accepting(st), "FINAL_ANSWER: 42 must accept");
    }

    // 1d. flashcua_ril
    {
        const std::string body = R"({"response_format":{"type":"flashcua_ril"}})";
        strix::server::ServerGrammarSpec spec{};
        int status = 0;
        std::string err_json;
        TEST_ASSERT(strix::server::parse_chat_grammar_request(body, false, false, false, spec, status, err_json),
                    "flashcua_ril parse failed");
        TEST_ASSERT(spec.enabled && spec.kind == STRIX_GRAMMAR_FLASHCUA_RIL, "expected flashcua_ril kind");
        std::unique_ptr<strix::GrammarConstraint> gc;
        TEST_ASSERT(strix::server::compile_server_grammar_for_vocab(
                        v.ptrs.data(), v.lens.data(), static_cast<int32_t>(v.pieces.size()),
                        v.eos_id, "test-server-vocab", spec, gc, status, err_json),
                    "flashcua_ril compile failed");
        uint64_t st = gc->initial_state();
        TEST_ASSERT(gc->is_token_allowed(st, v.find("«click!")), "flashcua_ril must allow «click!");
        TEST_ASSERT(!gc->is_token_allowed(st, v.find("{")), "flashcua_ril must reject '{'");
        for (const char* tok : {"«click!", "5", "1", "1", ",", "4", "1", "3", "»"}) {
            st = gc->advance(st, v.find(tok));
            TEST_ASSERT(st != strix::GrammarConstraint::kInvalidState, "valid RIL token rejected");
        }
        TEST_ASSERT(gc->is_accepting(st), "«click!511,413» should accept");
    }

    // 1e. text (unconstrained)
    {
        const std::string body = R"({"response_format":{"type":"text"}})";
        strix::server::ServerGrammarSpec spec{};
        int status = 0;
        std::string err_json;
        TEST_ASSERT(strix::server::parse_chat_grammar_request(body, false, false, false, spec, status, err_json),
                    "text parse failed");
        TEST_ASSERT(!spec.enabled, "response_format=text should keep grammar disabled");
    }
}

void test_strict_tools_and_tool_choice(const SyntheticVocab& v) {
    std::printf("[test] 2. strict tools + tool_choice (auto qwen_xml_body, required, named function, none)...\n");

    const std::string tools_json = R"([
        {
            "type": "function",
            "function": {
                "name": "search_workspace",
                "strict": true,
                "parameters": {
                    "type": "object",
                    "required": ["pattern", "directory"],
                    "additionalProperties": false,
                    "properties": {
                        "pattern": { "type": "string" },
                        "directory": { "type": "string" }
                    }
                }
            }
        },
        {
            "type": "function",
            "function": {
                "name": "read_file",
                "strict": true,
                "parameters": {
                    "type": "object",
                    "required": ["path"],
                    "additionalProperties": false,
                    "properties": {
                        "path": { "type": "string" }
                    }
                }
            }
        }
    ])";

    // 2a. auto + strict tools -> arms on <tool_call>, enforces qwen_xml_body + </tool_call>
    {
        const std::string body = "{\"tools\":" + tools_json + ",\"tool_choice\":\"auto\"}";
        strix::server::ServerGrammarSpec spec{};
        int status = 0;
        std::string err_json;
        TEST_ASSERT(strix::server::parse_chat_grammar_request(body, false, false, false, spec, status, err_json),
                    "auto strict tools parse failed");
        TEST_ASSERT(spec.enabled && spec.kind == STRIX_GRAMMAR_TOOL_CALL, "expected enabled tool-call grammar");
        TEST_ASSERT(spec.trigger_open_tag == "<tool_call>" && spec.trigger_close_tag == "</tool_call>",
                    "auto strict tools must arm on <tool_call> and close on </tool_call>");

        std::unique_ptr<strix::GrammarConstraint> gc;
        TEST_ASSERT(strix::server::compile_server_grammar_for_vocab(
                        v.ptrs.data(), v.lens.data(), static_cast<int32_t>(v.pieces.size()),
                        v.eos_id, "test-server-vocab", spec, gc, status, err_json),
                    "auto strict tools compile failed");

        uint64_t st = gc->initial_state();
        TEST_ASSERT(gc->is_dormant(st), "auto strict tools must start dormant waiting for <tool_call>");
        st = gc->advance(st, v.find("Let me search: "));
        TEST_ASSERT(st != strix::GrammarConstraint::kInvalidState && gc->is_dormant(st),
                    "free text before <tool_call> must stay dormant");
        st = gc->advance(st, v.find("<tool_call>"));
        TEST_ASSERT(st != strix::GrammarConstraint::kInvalidState && !gc->is_dormant(st),
                    "<tool_call> must arm grammar immediately");
        TEST_ASSERT(!gc->is_token_allowed(st, v.find("Let me search: ")),
                    "free text must be blocked after <tool_call>");

        for (const char* tok : {"{", "\"name\":", "\"search_workspace\"", ",", "\"arguments\":",
                                "{", "\"pattern\"", ":", "\"PeerBounceService\"", ",",
                                "\"directory\"", ":", "\"Glacier.Serve/src\"", "}", "}"}) {
            st = gc->advance(st, v.find(tok));
            TEST_ASSERT(st != strix::GrammarConstraint::kInvalidState,
                        (std::string("valid qwen_xml_body token rejected: ") + tok).c_str());
        }
        TEST_ASSERT(!gc->is_accepting(st), "must require </tool_call> before accepting/EOS");
        TEST_ASSERT(!gc->is_token_allowed(st, v.eos_id), "EOS must be blocked until </tool_call>");
        TEST_ASSERT(gc->is_token_allowed(st, v.find("</tool_call>")), "</tool_call> must be allowed after JSON body");
        st = gc->advance(st, v.find("</tool_call>"));
        TEST_ASSERT(st != strix::GrammarConstraint::kInvalidState && gc->is_accepting(st),
                    "state after </tool_call> must be accepting");
        TEST_ASSERT(gc->is_token_allowed(st, v.eos_id), "EOS must be allowed after </tool_call>");
    }

    // 2b. Named tool_choice forces ONLY read_file
    {
        const std::string body =
            "{\"tools\":" + tools_json + ",\"tool_choice\":{\"type\":\"function\",\"function\":{\"name\":\"read_file\"}}}";
        strix::server::ServerGrammarSpec spec{};
        int status = 0;
        std::string err_json;
        TEST_ASSERT(strix::server::parse_chat_grammar_request(body, false, false, false, spec, status, err_json),
                    "named tool_choice parse failed");
        TEST_ASSERT(spec.enabled && spec.trigger_open_tag.empty(), "named tool_choice must be immediately armed");
        std::unique_ptr<strix::GrammarConstraint> gc;
        TEST_ASSERT(strix::server::compile_server_grammar_for_vocab(
                        v.ptrs.data(), v.lens.data(), static_cast<int32_t>(v.pieces.size()),
                        v.eos_id, "test-server-vocab", spec, gc, status, err_json),
                    "named tool_choice compile failed");
        uint64_t st = gc->initial_state();
        st = gc->advance(st, v.find("{"));
        st = gc->advance(st, v.find("\"name\":"));
        TEST_ASSERT(gc->is_token_allowed(st, v.find("\"read_file\"")), "named tool read_file must be allowed");
        TEST_ASSERT(!gc->is_token_allowed(st, v.find("\"search_workspace\"")), "non-chosen tool must be blocked");
    }

    // 2c. tool_choice: none disables grammar
    {
        const std::string body = "{\"tools\":" + tools_json + ",\"tool_choice\":\"none\"}";
        strix::server::ServerGrammarSpec spec{};
        int status = 0;
        std::string err_json;
        TEST_ASSERT(strix::server::parse_chat_grammar_request(body, false, false, false, spec, status, err_json),
                    "tool_choice=none parse failed");
        TEST_ASSERT(!spec.enabled, "tool_choice=none must disable grammar");
    }
}

void test_http400_rejection_and_think_dormancy(const SyntheticVocab& v) {
    std::printf("[test] 3. HTTP 400 rejection (unsupported keywords, recursion > 16, malformed) & <think> dormancy...\n");

    // 3a. Unsupported keyword -> HTTP 400 invalid_request_error
    for (const char* bad_schema : {
             R"({"type":"object","patternProperties":{"^x-":{"type":"string"}}})",
             R"({"$ref":"#/$defs/node"})",
             R"({"not":{"type":"null"}})",
             R"({"type":"array","uniqueItems":true,"items":{"type":"string"}})",
             R"({"type":"integer","multipleOf":5})"
         }) {
        const std::string body =
            std::string(R"({"response_format":{"type":"json_schema","json_schema":{"name":"bad","strict":true,"schema":)") +
            bad_schema + "}}}";
        strix::server::ServerGrammarSpec spec{};
        int status = 0;
        std::string err_json;
        TEST_ASSERT(strix::server::parse_chat_grammar_request(body, false, false, false, spec, status, err_json),
                    "parse should succeed so compiler enforces keyword error");
        std::unique_ptr<strix::GrammarConstraint> gc;
        const bool ok = strix::server::compile_server_grammar_for_vocab(
            v.ptrs.data(), v.lens.data(), static_cast<int32_t>(v.pieces.size()),
            v.eos_id, "test-server-vocab", spec, gc, status, err_json);
        TEST_ASSERT(!ok && gc == nullptr, "unsupported schema keyword must fail compilation");
        TEST_ASSERT(status == 400, "unsupported keyword must return HTTP 400");
        TEST_ASSERT(err_json.find("invalid_request_error") != std::string::npos, "expected invalid_request_error");
        TEST_ASSERT(err_json.find("unsupported_schema_keyword") != std::string::npos,
                    "expected unsupported_schema_keyword code");
    }

    // 3b. Recursion depth > 16 -> HTTP 400 schema_recursion_depth_exceeded
    {
        std::string deep;
        for (int i = 0; i < 20; ++i) deep += R"({"type":"object","required":["a"],"properties":{"a":)";
        deep += R"({"type":"boolean"})";
        for (int i = 0; i < 20; ++i) deep += "}}";
        const std::string body =
            R"({"response_format":{"type":"json_schema","json_schema":{"name":"deep","strict":true,"schema":)" +
            deep + "}}}";
        strix::server::ServerGrammarSpec spec{};
        int status = 0;
        std::string err_json;
        TEST_ASSERT(strix::server::parse_chat_grammar_request(body, false, false, false, spec, status, err_json),
                    "deep schema parse should succeed");
        std::unique_ptr<strix::GrammarConstraint> gc;
        const bool ok = strix::server::compile_server_grammar_for_vocab(
            v.ptrs.data(), v.lens.data(), static_cast<int32_t>(v.pieces.size()),
            v.eos_id, "test-server-vocab", spec, gc, status, err_json);
        TEST_ASSERT(!ok && status == 400, "depth > 16 must return HTTP 400");
        TEST_ASSERT(err_json.find("schema_recursion_depth_exceeded") != std::string::npos,
                    "expected schema_recursion_depth_exceeded code");
    }

    // 3c. Malformed response_format -> HTTP 400
    {
        strix::server::ServerGrammarSpec spec{};
        int status = 0;
        std::string err_json;
        TEST_ASSERT(!strix::server::parse_chat_grammar_request(
                        R"({"response_format":{"type":"unknown_xyz"}})",
                        false, false, false, spec, status, err_json),
                    "unknown response_format.type must fail");
        TEST_ASSERT(status == 400 && err_json.find("invalid_request_error") != std::string::npos,
                    "expected HTTP 400 invalid_request_error");
    }

    // 3d. <think>...</think> and Gemma <|channel>thought...<channel|> dormancy preservation
    for (bool is_gemma4 : {false, true}) {
        const std::string body = R"({
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "ok_schema",
                    "strict": true,
                    "schema": {"type":"object","required":["ok"],"additionalProperties":false,"properties":{"ok":{"type":"boolean"}}}
                }
            }
        })";
        strix::server::ServerGrammarSpec spec{};
        int status = 0;
        std::string err_json;
        TEST_ASSERT(strix::server::parse_chat_grammar_request(body, /*enable_thinking_eff=*/true, is_gemma4, false, spec, status, err_json),
                    "thinking grammar parse failed");
        TEST_ASSERT(spec.enable_think_gate && spec.start_dormant, "must preserve think dormancy");
        std::unique_ptr<strix::GrammarConstraint> gc;
        TEST_ASSERT(strix::server::compile_server_grammar_for_vocab(
                        v.ptrs.data(), v.lens.data(), static_cast<int32_t>(v.pieces.size()),
                        v.eos_id, is_gemma4 ? "test-gemma4" : "test-qwen4", spec, gc, status, err_json),
                    "thinking grammar compile failed");
        uint64_t st = gc->initial_state();
        TEST_ASSERT(gc->is_dormant(st), "must start dormant inside thinking block");
        st = gc->advance(st, v.find("thinking step "));
        TEST_ASSERT(st != strix::GrammarConstraint::kInvalidState && gc->is_dormant(st),
                    "must remain dormant during reasoning tokens");
        const int32_t close_tok = v.find(is_gemma4 ? "<channel|>" : "</think>");
        st = gc->advance(st, close_tok);
        TEST_ASSERT(st != strix::GrammarConstraint::kInvalidState && !gc->is_dormant(st),
                    "must arm immediately after closing think tag");
        TEST_ASSERT(gc->is_token_allowed(st, v.find("{\"ok\":")), "must allow JSON root right after think close");
        TEST_ASSERT(!gc->is_token_allowed(st, v.find("thinking step ")), "must mask reasoning text right after think close");
    }
}

void test_raii_cleanup_and_lru_cache(const SyntheticVocab& v) {
    std::printf("[test] 4. RAII ScopedRunnerGrammarGuard cleanup (normal & exception) + LRU-64 cache reuse...\n");

    strix::GrammarConstraint::cache_clear();
    const std::string body = R"({"response_format":{"type":"json_object"}})";
    strix::server::ServerGrammarSpec spec{};
    int status = 0;
    std::string err_json;
    TEST_ASSERT(strix::server::parse_chat_grammar_request(body, false, false, false, spec, status, err_json), "parse");

    strix::GrammarConstraint* attached_ptr = nullptr;
    int attach_calls = 0;
    int detach_calls = 0;

    // Normal scope exit
    {
        std::unique_ptr<strix::GrammarConstraint> gc;
        TEST_ASSERT(strix::server::compile_server_grammar_for_vocab(
                        v.ptrs.data(), v.lens.data(), static_cast<int32_t>(v.pieces.size()),
                        v.eos_id, "test-lru-vocab", spec, gc, status, err_json),
                    "first compile");
        strix::server::ScopedRunnerGrammarGuard guard(std::move(gc), [&](strix::GrammarConstraint* p) {
            attached_ptr = p;
            if (p) ++attach_calls; else ++detach_calls;
        });
        TEST_ASSERT(guard.active() && attached_ptr != nullptr && attach_calls == 1, "expected attached");
    }
    TEST_ASSERT(attached_ptr == nullptr && detach_calls == 1, "expected clean detach on scope exit");

    // Exception scope exit + LRU cache hit check
    const auto stats_before = strix::GrammarConstraint::cache_stats();
    try {
        std::unique_ptr<strix::GrammarConstraint> gc2;
        TEST_ASSERT(strix::server::compile_server_grammar_for_vocab(
                        v.ptrs.data(), v.lens.data(), static_cast<int32_t>(v.pieces.size()),
                        v.eos_id, "test-lru-vocab", spec, gc2, status, err_json),
                    "second compile (cache hit)");
        strix::server::ScopedRunnerGrammarGuard guard(std::move(gc2), [&](strix::GrammarConstraint* p) {
            attached_ptr = p;
            if (p) ++attach_calls; else ++detach_calls;
        });
        TEST_ASSERT(guard.active() && attached_ptr != nullptr, "expected attached before throw");
        throw std::runtime_error("simulated client disconnect");
    } catch (const std::runtime_error&) {
    }
    const auto stats_after = strix::GrammarConstraint::cache_stats();
    TEST_ASSERT(attached_ptr == nullptr && detach_calls == 2, "expected RAII detach even on exception");
    TEST_ASSERT(stats_after.hits == stats_before.hits + 1, "expected LRU-64 cache hit on repeated schema");

    // Verify DenseGqaRunner::set_grammar(nullptr) propagates to attached ISpeculativeDrafter (zero dangling pointer!)
    {
        strix::DenseGqaRunner runner;
        strix::PromptLookupDrafter drafter;
        runner.set_drafter(&drafter);
        {
            std::unique_ptr<strix::GrammarConstraint> gc3;
            TEST_ASSERT(strix::server::compile_server_grammar_for_vocab(
                            v.ptrs.data(), v.lens.data(), static_cast<int32_t>(v.pieces.size()),
                            v.eos_id, "test-lru-vocab", spec, gc3, status, err_json),
                        "third compile");
            strix::server::ScopedRunnerGrammarGuard guard(std::move(gc3), [&](strix::GrammarConstraint* p) {
                runner.set_grammar(p);
            });
            TEST_ASSERT(runner.grammar() != nullptr && drafter.grammar() == runner.grammar(),
                        "expected drafter grammar synced on attach");
        }
        TEST_ASSERT(runner.grammar() == nullptr && drafter.grammar() == nullptr,
                    "expected drafter grammar cleared to nullptr on RAII detach");
    }
}

void test_horizon_kv_server_manager_and_admin_endpoints() {
    std::printf("[test] 5. HorizonKV server flags, auto-gate, /health, /v1/admin/horizon/status & resume...\n");

    const auto tmp_dir = std::filesystem::temp_directory_path() / "strix_test_server_horizon_kv";
    std::error_code ec;
    std::filesystem::remove_all(tmp_dir, ec);

    const auto compat = strix::horizon::compute_compat_hash_from_descriptor(
        "gemma4-26b-test.gguf", "gemma4", "tq3", 3, 262144, "cpu");

    // 5a. Disabled (--kv-tier vram)
    {
        strix::server::HorizonServerManager mgr;
        strix::server::HorizonServerConfig cfg{};
        cfg.kv_tier = "vram";
        TEST_ASSERT(mgr.init(cfg, compat), "vram init should succeed as no-op");
        TEST_ASSERT(!mgr.enabled(), "vram tier must report disabled");
        const std::string hfrag = mgr.health_json_fragment();
        TEST_ASSERT(hfrag.find("\"enabled\":false") != std::string::npos, "health must show enabled=false");
        TEST_ASSERT(hfrag.find("\"auto_gate_status\":\"inactive\"") != std::string::npos, "health must show inactive");
        int sc = 0;
        std::string rj;
        mgr.handle_resume_request(R"({"session_id":"s1"})", sc, rj);
        TEST_ASSERT(sc == 400 && rj.find("horizon_kv_disabled") != std::string::npos,
                    "resume when disabled must return 400");
    }

    // 5b. Enabled (--kv-tier horizon) + GLCKVS1 save/resume + security traversal checks
    {
        strix::server::HorizonServerManager mgr;
        strix::server::HorizonServerConfig cfg{};
        cfg.kv_tier       = "horizon";
        cfg.dir           = tmp_dir.string();
        cfg.quota_gb      = 8u;
        cfg.top_k         = 48u;
        cfg.use_direct_io = false;

        strix::horizon::StorageProbeConfig probe{};
        probe.use_direct_io       = false;
        probe.simulated_seq_mb_s  = 3200.0;
        probe.simulated_rand_mb_s = 410.0;

        std::string err;
        TEST_ASSERT(mgr.init(cfg, compat, &err, &probe), ("horizon init failed: " + err).c_str());
        TEST_ASSERT(mgr.enabled(), "horizon tier must report enabled");

        const std::string hfrag = mgr.health_json_fragment();
        TEST_ASSERT(hfrag.find("\"enabled\":true") != std::string::npos, "health must show enabled=true");
        TEST_ASSERT(hfrag.find("\"auto_gate_status\":\"enabled\"") != std::string::npos, "health must show gate enabled");
        TEST_ASSERT(hfrag.find("\"quota_gb\":8") != std::string::npos, "health must include quota_gb=8");
        TEST_ASSERT(hfrag.find("\"top_k\":48") != std::string::npos, "health must include top_k=48");
        TEST_ASSERT(hfrag.find("\"active_sessions\":0") != std::string::npos, "health must start with 0 active sessions");

        // Save a valid GLCKVS1 session snapshot
        strix::horizon::HorizonSessionSnapshot snap{};
        snap.session_id           = "sess_alpha_01";
        snap.compat_hash          = compat;
        snap.n_layers             = 2u;
        snap.n_kv_heads           = 2u;
        snap.head_dim             = 64u;
        snap.slot_bytes           = strix::horizon::tq3_slot_bytes(64u);
        snap.total_tokens         = 4096u;
        snap.sink_tokens          = 8u;
        snap.recent_window_tokens = 2048u;
        snap.layer_sliding_windows = {0u, 1024u};
        strix::horizon::Glckv2PageDirectoryEntry de{};
        de.layer_index        = 0u;
        de.block_index        = 0u;
        de.token_count        = 64u;
        de.aligned_file_bytes = 8192u;
        snap.directory.push_back(de);

        strix::horizon::HorizonIndexConfig icfg{};
        icfg.n_kv_heads = 2u;
        icfg.head_dim   = 64u;
        icfg.rope_dim   = 64u;
        strix::horizon::HorizonBoundingBoxIndex idx(icfg);
        std::vector<uint16_t> kmin(2u * 64u, strix::horizon::f32_to_fp16(-0.5f));
        std::vector<uint16_t> kmax(2u * 64u, strix::horizon::f32_to_fp16(0.5f));
        TEST_ASSERT(idx.upsert_block_bounds(0u, 64u, kmin.data(), kmax.data()), "upsert bounds failed");
        snap.layer_indices.emplace(0u, std::move(idx));

        std::string serr;
        TEST_ASSERT(strix::horizon::save_horizon_session(cfg.dir, snap, &serr) == strix::horizon::Glckv2Status::Ok,
                    ("save_horizon_session failed: " + serr).c_str());

        // Path traversal rejection -> HTTP 400
        int sc = 0;
        std::string rj;
        mgr.handle_resume_request(R"({"session_id":"../escape"})", sc, rj);
        TEST_ASSERT(sc == 400 && rj.find("invalid_session_id") != std::string::npos,
                    "path traversal session_id must return HTTP 400");

        // Missing session -> HTTP 404
        mgr.handle_resume_request(R"({"session_id":"missing_session"})", sc, rj);
        TEST_ASSERT(sc == 404, "missing session must return HTTP 404");

        // Valid resume -> HTTP 200 & active_sessions == 1
        mgr.handle_resume_request(R"({"session_id":"sess_alpha_01"})", sc, rj);
        TEST_ASSERT(sc == 200 && rj.find("\"ok\":true") != std::string::npos,
                    ("valid resume failed: " + rj).c_str());
        TEST_ASSERT(rj.find("\"total_tokens\":4096") != std::string::npos, "resume must report total_tokens=4096");
        TEST_ASSERT(rj.find("\"active_sessions\":1") != std::string::npos, "resume must increment active_sessions=1");

        const std::string status_js = mgr.status_json();
        TEST_ASSERT(status_js.find("\"sess_alpha_01\"") != std::string::npos,
                    "admin status must list resumed session");
        TEST_ASSERT(mgr.health_json_fragment().find("\"active_sessions\":1") != std::string::npos,
                    "health must reflect active_sessions=1");

        // Compat-hash mismatch -> HTTP 409
        strix::server::HorizonServerManager mgr_bad;
        auto wrong_compat = compat;
        wrong_compat[0] ^= 0xFFu;
        TEST_ASSERT(mgr_bad.init(cfg, wrong_compat, &err, &probe), "mgr_bad init");
        mgr_bad.handle_resume_request(R"({"session_id":"sess_alpha_01"})", sc, rj);
        TEST_ASSERT(sc == 409, "compat-hash mismatch must return HTTP 409");

        // Verify all 5 --kv modes produce distinct compat hashes (fp16, q8_0, fp32, tq3, k8v3)
        const std::pair<const char*, int32_t> kv_modes[5] = {
            {"fp16", 0}, {"q8_0", 1}, {"fp32", 2}, {"tq3", 3}, {"k8v3", 4}
        };
        std::array<std::array<uint8_t, 32>, 5> mode_hashes{};
        for (size_t i = 0; i < 5; ++i) {
            mode_hashes[i] = strix::horizon::compute_compat_hash_from_descriptor(
                "gemma4-26b-test.gguf", "gemma4", kv_modes[i].first, kv_modes[i].second, 262144, "cpu");
            for (size_t j = 0; j < i; ++j) {
                TEST_ASSERT(mode_hashes[i] != mode_hashes[j],
                            "all 5 --kv modes must produce distinct HorizonKV compat hashes");
            }
        }
    }

    std::filesystem::remove_all(tmp_dir, ec);
}

void test_dory2_loop_controls_and_kv_override() {
    std::printf("[test] 6. Dory 2.0 loop_count HTTP controls, bounds clamping, --override-kv & RAII restore...\n");

    // 6a. --override-kv parsing
    {
        int32_t k = 0;
        int32_t kv = -1;
        std::string err;
        TEST_ASSERT(strix::server::parse_dory2_kv_override("dory2.num_loops=int:2", k, kv, err) && k == 2,
                    "dory2.num_loops=int:2 must parse to K=2");
        TEST_ASSERT(strix::server::parse_dory2_kv_override("dory2.num_loops=int:99", k, kv, err) && k == 4,
                    "dory2.num_loops=int:99 must clamp to K=4");
        TEST_ASSERT(strix::server::parse_dory2_kv_override("dory2.num_loops=int:0", k, kv, err) && k == 1,
                    "dory2.num_loops=int:0 must clamp to K=1");
        TEST_ASSERT(strix::server::parse_dory2_kv_override("dory2.recurrent_kv_cache_mode=str:last_loop", k, kv, err) && kv == 1,
                    "recurrent_kv_cache_mode=str:last_loop must parse to 1");
        TEST_ASSERT(!strix::server::parse_dory2_kv_override("dory2.num_loops=str:abc", k, kv, err),
                    "non-int type for dory2.num_loops must fail");
    }

    // 6b. Per-request loop_count parsing & bounds clamping
    {
        strix::server::Dory2RequestControls ctrl{};
        int status = 0;
        std::string err_json;
        TEST_ASSERT(strix::server::parse_dory2_request_controls(R"({"model":"dory2","loop_count":2})", 4, 4, ctrl, status, err_json),
                    "valid loop_count=2 failed");
        TEST_ASSERT(ctrl.has_loop_count && ctrl.effective_loop_count == 2 && !ctrl.clamped,
                    "expected unclamped loop_count=2");

        TEST_ASSERT(strix::server::parse_dory2_request_controls(R"({"model":"dory2","loop_count":10})", 4, 4, ctrl, status, err_json),
                    "out-of-range high loop_count=10 should clamp");
        TEST_ASSERT(ctrl.effective_loop_count == 4 && ctrl.clamped, "loop_count=10 must clamp to 4");

        TEST_ASSERT(strix::server::parse_dory2_request_controls(R"({"model":"dory2","loop_count":-3})", 4, 4, ctrl, status, err_json),
                    "out-of-range low loop_count=-3 should clamp");
        TEST_ASSERT(ctrl.effective_loop_count == 1 && ctrl.clamped, "loop_count=-3 must clamp to 1");

        TEST_ASSERT(strix::server::parse_dory2_request_controls(
                        R"({"model":"dory2","dory2":{"num_loops":3,"kv_cache_mode":"last_loop","early_exit_tau":0.05}})",
                        4, 4, ctrl, status, err_json),
                    "nested dory2 object failed");
        TEST_ASSERT(ctrl.effective_loop_count == 3 && ctrl.kv_cache_mode == 1 && ctrl.has_early_exit_tau,
                    "nested dory2 fields mismatch");

        TEST_ASSERT(!strix::server::parse_dory2_request_controls(R"({"model":"dory2","loop_count":"two"})", 4, 4, ctrl, status, err_json) && status == 400,
                    "non-numeric loop_count must return HTTP 400");
    }

    // 6c. ScopedDory2LoopGuard RAII application & clean restore
    {
        struct MockDoryConfig {
            int32_t num_loops = 4;
            int32_t kv_cache_mode = 0;
            float   early_exit_tau = 0.0f;
            int32_t early_exit_min_loops = 2;
        };
        struct MockDoryRunner {
            MockDoryConfig cfg{};
            int set_calls = 0;
            const MockDoryConfig& config() const noexcept { return cfg; }
            bool set_num_loops(int32_t k, int32_t kv, std::string*) {
                cfg.num_loops = k;
                if (kv >= 0) cfg.kv_cache_mode = kv;
                ++set_calls;
                return true;
            }
            void set_early_exit(float tau, int32_t min_k) {
                cfg.early_exit_tau = tau;
                cfg.early_exit_min_loops = min_k;
            }
        } mock;

        strix::server::Dory2RequestControls ctrl{};
        ctrl.has_loop_count = true;
        ctrl.effective_loop_count = 2;
        ctrl.kv_cache_mode = 1;
        ctrl.has_early_exit_tau = true;
        ctrl.early_exit_tau = 0.08f;
        {
            strix::server::ScopedDory2LoopGuard<MockDoryRunner> guard(&mock, ctrl);
            TEST_ASSERT(guard.ok(), "ScopedDory2LoopGuard failed");
            TEST_ASSERT(mock.cfg.num_loops == 2 && mock.cfg.kv_cache_mode == 1 && mock.cfg.early_exit_tau > 0.07f,
                        "guard did not apply per-request Dory 2.0 controls");
        }
        TEST_ASSERT(mock.cfg.num_loops == 4 && mock.cfg.kv_cache_mode == 0 && mock.cfg.early_exit_tau == 0.0f && mock.set_calls == 2,
                    "ScopedDory2LoopGuard must restore server defaults on scope exit");
    }
}

} // namespace

int main() {
    const SyntheticVocab vocab = build_test_vocab();
    test_response_format_variants(vocab);
    test_strict_tools_and_tool_choice(vocab);
    test_http400_rejection_and_think_dormancy(vocab);
    test_raii_cleanup_and_lru_cache(vocab);
    test_horizon_kv_server_manager_and_admin_endpoints();
    test_dory2_loop_controls_and_kv_override();
    std::printf("[PASS] test_strix_server_grammar_horizon all checks passed!\n");
    return 0;
}
