#pragma once

#include "strix/grammar.h"
#include "strix/horizon_kv.h"
#include "strix/strix_api.h"
#include "strix/team_router.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <functional>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace strix::server {

// ============================================================================
// Pillar 25: HTTP Request Grammar Resolution, HTTP 400 Error Mapping & RAII
// ============================================================================

struct ServerGrammarSpec {
    bool        enabled                 = false;
    int32_t     kind                    = STRIX_GRAMMAR_JSON_SCHEMA;
    std::string spec_utf8;
    bool        strict_json             = true;
    bool        enable_think_gate       = false;
    bool        start_dormant           = false;
    bool        allow_whitespace_before = true;
    std::string think_open_tag;
    std::string think_close_tag;
    std::string trigger_open_tag;
    std::string trigger_close_tag;
    std::string source_label;
};

inline std::string grammar_error_code_name(int32_t err_code) {
    switch (err_code) {
        case STRIX_GRAMMAR_ERR_UNSUPPORTED_KEYWORD: return "unsupported_schema_keyword";
        case STRIX_GRAMMAR_ERR_RECURSION_DEPTH:     return "schema_recursion_depth_exceeded";
        case STRIX_GRAMMAR_ERR_COMPILE_TIMEOUT:     return "grammar_compile_timeout";
        case STRIX_GRAMMAR_ERR_SYNTAX:              return "invalid_grammar_syntax";
        case STRIX_GRAMMAR_ERR_INVALID_ARG:         return "invalid_grammar_argument";
        case STRIX_GRAMMAR_ERR_BACKEND:             return "grammar_backend_error";
        case STRIX_GRAMMAR_ERR_OOM:                 return "grammar_oom";
        default:                                    return "invalid_grammar_request";
    }
}

inline std::string make_openai_error_json(const std::string& message,
                                          const std::string& type = "invalid_request_error",
                                          const std::string& code = "") {
    std::ostringstream oss;
    oss << "{\"error\":{\"message\":\"" << strix::team::json_escape(message)
        << "\",\"type\":\"" << strix::team::json_escape(type) << "\"";
    if (!code.empty()) {
        oss << ",\"code\":\"" << strix::team::json_escape(code) << "\"";
    }
    oss << "}}";
    return oss.str();
}

inline std::string to_lower_copy(const std::string& s) {
    std::string out = s;
    for (char& c : out) {
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    return out;
}

inline std::string trim_copy(const std::string& s) {
    size_t a = 0;
    while (a < s.size() && std::isspace(static_cast<unsigned char>(s[a]))) ++a;
    size_t b = s.size();
    while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1]))) --b;
    return s.substr(a, b - a);
}

inline bool tools_array_has_any_strict(const std::string& tools_arr) {
    size_t cur = 1;
    while (cur < tools_arr.size()) {
        while (cur < tools_arr.size() &&
               (std::isspace(static_cast<unsigned char>(tools_arr[cur])) || tools_arr[cur] == ',')) {
            ++cur;
        }
        if (cur >= tools_arr.size() || tools_arr[cur] == ']') break;
        if (tools_arr[cur] != '{') {
            cur = strix::team::skip_json_value(tools_arr, cur);
            continue;
        }
        const size_t o1 = strix::team::find_matching_delim(tools_arr, cur, '{', '}');
        if (o1 == std::string::npos) break;
        const std::string tool_obj = tools_arr.substr(cur, o1 - cur + 1);
        cur = o1 + 1;

        if (strix::team::get_json_bool(tool_obj, "strict", false)) {
            return true;
        }
        std::string fn_raw;
        if (strix::team::find_top_level_value(tool_obj, "function", fn_raw) &&
            !fn_raw.empty() && fn_raw[0] == '{' &&
            strix::team::get_json_bool(fn_raw, "strict", false)) {
            return true;
        }
    }
    return false;
}

// Parse OpenAI response_format + strict tools/tool_choice from a /v1/chat/completions
// or /v1/team/dispatch JSON request body.
// Returns false with HTTP 400 invalid_request_error JSON on malformed/unsupported syntax.
inline bool parse_chat_grammar_request(const std::string& body,
                                       bool enable_thinking_eff,
                                       bool is_gemma4,
                                       bool is_nemochonk,
                                       ServerGrammarSpec& out_spec,
                                       int& out_http_status,
                                       std::string& out_error_json) {
    out_spec = ServerGrammarSpec{};
    out_http_status = 200;
    out_error_json.clear();

    // 1. Check response_format first (takes precedence over implicit tool grammars)
    std::string rf_raw;
    if (strix::team::find_top_level_value(body, "response_format", rf_raw)) {
        const std::string rf_trim = trim_copy(rf_raw);
        if (!rf_trim.empty() && rf_trim != "null") {
            if (rf_trim[0] != '{') {
                out_http_status = 400;
                out_error_json  = make_openai_error_json(
                    "response_format must be a JSON object", "invalid_request_error", "invalid_response_format");
                return false;
            }
            const std::string rf_type = to_lower_copy(trim_copy(strix::team::get_json_str(rf_trim, "type", "")));
            if (rf_type.empty() || rf_type == "text") {
                // Explicit unconstrained text mode
            } else if (rf_type == "json_object") {
                out_spec.enabled      = true;
                out_spec.kind         = STRIX_GRAMMAR_JSON_SCHEMA;
                out_spec.spec_utf8    = "{\"type\":\"object\"}";
                out_spec.strict_json  = false;
                out_spec.source_label = "response_format:json_object";
            } else if (rf_type == "json_schema") {
                std::string js_obj;
                if (!strix::team::find_top_level_value(rf_trim, "json_schema", js_obj) ||
                    js_obj.empty() || js_obj[0] != '{') {
                    out_http_status = 400;
                    out_error_json  = make_openai_error_json(
                        "response_format.type='json_schema' requires a 'json_schema' object",
                        "invalid_request_error", "invalid_response_format");
                    return false;
                }
                std::string schema_raw;
                if (!strix::team::find_top_level_value(js_obj, "schema", schema_raw) ||
                    schema_raw.empty() || schema_raw[0] != '{') {
                    out_http_status = 400;
                    out_error_json  = make_openai_error_json(
                        "response_format.json_schema requires a 'schema' JSON object",
                        "invalid_request_error", "invalid_response_format");
                    return false;
                }
                const bool strict_flag = strix::team::get_json_bool(js_obj, "strict", true);
                out_spec.enabled      = true;
                out_spec.kind         = STRIX_GRAMMAR_JSON_SCHEMA;
                out_spec.spec_utf8    = schema_raw;
                out_spec.strict_json  = strict_flag;
                out_spec.source_label = strict_flag ? "response_format:json_schema:strict" : "response_format:json_schema";
            } else if (rf_type == "regex") {
                std::string pat = strix::team::get_json_str(rf_trim, "regex", "");
                if (pat.empty()) pat = strix::team::get_json_str(rf_trim, "pattern", "");
                if (pat.empty()) {
                    out_http_status = 400;
                    out_error_json  = make_openai_error_json(
                        "response_format.type='regex' requires a non-empty 'regex' or 'pattern' string",
                        "invalid_request_error", "invalid_response_format");
                    return false;
                }
                out_spec.enabled      = true;
                out_spec.kind         = STRIX_GRAMMAR_REGEX;
                out_spec.spec_utf8    = std::move(pat);
                out_spec.source_label = "response_format:regex";
            } else if (rf_type == "grammar" || rf_type == "cfg") {
                std::string gstr = strix::team::get_json_str(rf_trim, "grammar", "");
                if (gstr.empty()) gstr = strix::team::get_json_str(rf_trim, "cfg", "");
                if (gstr.empty()) {
                    out_http_status = 400;
                    out_error_json  = make_openai_error_json(
                        "response_format.type='grammar' requires a non-empty 'grammar' string",
                        "invalid_request_error", "invalid_response_format");
                    return false;
                }
                out_spec.enabled      = true;
                out_spec.kind         = STRIX_GRAMMAR_CFG;
                out_spec.spec_utf8    = std::move(gstr);
                out_spec.source_label = "response_format:grammar";
            } else if (rf_type == "flashcua_ril") {
                out_spec.enabled      = true;
                out_spec.kind         = STRIX_GRAMMAR_FLASHCUA_RIL;
                out_spec.spec_utf8    = "";
                out_spec.source_label = "response_format:flashcua_ril";
            } else {
                out_http_status = 400;
                out_error_json  = make_openai_error_json(
                    "Unsupported response_format.type '" + rf_type +
                        "' (supported: text, json_object, json_schema, regex, grammar, flashcua_ril)",
                    "invalid_request_error", "unsupported_response_format");
                return false;
            }
        }
    }

    // 2. If no response_format grammar was activated, check strict tools + tool_choice
    if (!out_spec.enabled) {
        std::string tools_raw;
        if (strix::team::find_top_level_value(body, "tools", tools_raw)) {
            const std::string tools_trim = trim_copy(tools_raw);
            if (!tools_trim.empty() && tools_trim[0] == '[' && tools_trim != "[]") {
                std::string tc_raw;
                const bool has_tc = strix::team::find_top_level_value(body, "tool_choice", tc_raw);
                const std::string tc_trim = has_tc ? trim_copy(tc_raw) : "";

                std::string tc_mode = "auto";
                bool tc_is_named = false;
                if (!tc_trim.empty() && tc_trim != "null") {
                    if (tc_trim[0] == '\"') {
                        size_t p = 0;
                        tc_mode = to_lower_copy(trim_copy(strix::team::parse_json_string(tc_trim, p)));
                    } else if (tc_trim[0] == '{') {
                        const std::string tct = to_lower_copy(trim_copy(strix::team::get_json_str(tc_trim, "type", "")));
                        if (tct == "none" || tct == "auto" || tct == "required" || tct == "any") {
                            tc_mode = (tct == "any") ? "required" : tct;
                        } else if (tct == "function" || tct == "tool") {
                            tc_mode = "named";
                            tc_is_named = true;
                        } else {
                            out_http_status = 400;
                            out_error_json  = make_openai_error_json(
                                "Unsupported tool_choice.type '" + tct + "'",
                                "invalid_request_error", "invalid_tool_choice");
                            return false;
                        }
                    } else {
                        out_http_status = 400;
                        out_error_json  = make_openai_error_json(
                            "tool_choice must be a string or JSON object",
                            "invalid_request_error", "invalid_tool_choice");
                        return false;
                    }
                }

                const bool any_strict = tools_array_has_any_strict(tools_trim);
                if (tc_mode == "none") {
                    // Explicitly disabled tool calls
                } else if (tc_mode == "required" || tc_is_named) {
                    out_spec.enabled     = true;
                    out_spec.kind        = STRIX_GRAMMAR_TOOL_CALL;
                    out_spec.strict_json = true;
                    std::ostringstream spec_oss;
                    spec_oss << "{\"format\":\"openai\",\"tools\":" << tools_trim;
                    if (tc_is_named) {
                        spec_oss << ",\"tool_choice\":" << tc_trim;
                    }
                    spec_oss << "}";
                    out_spec.spec_utf8    = spec_oss.str();
                    out_spec.source_label = tc_is_named ? "tools:named" : "tools:required";
                } else if (tc_mode == "auto" && any_strict) {
                    // Auto strict tools: stay dormant in free text until "<tool_call>",
                    // then strictly enforce qwen_xml_body JSON + closing "</tool_call>".
                    out_spec.enabled           = true;
                    out_spec.kind              = STRIX_GRAMMAR_TOOL_CALL;
                    out_spec.strict_json       = true;
                    out_spec.trigger_open_tag  = "<tool_call>";
                    out_spec.trigger_close_tag = "</tool_call>";
                    out_spec.spec_utf8         = "{\"format\":\"qwen_xml_body\",\"tools\":" + tools_trim + "}";
                    out_spec.source_label      = "tools:auto_strict";
                } else if (tc_mode != "auto") {
                    out_http_status = 400;
                    out_error_json  = make_openai_error_json(
                        "Unsupported tool_choice value '" + tc_mode + "' (expected none|auto|required|function)",
                        "invalid_request_error", "invalid_tool_choice");
                    return false;
                }
            }
        }
    }

    // 3. Preserve <think>...</think> (or Gemma / NemoChonk) dormancy when thinking is enabled
    if (out_spec.enabled) {
        out_spec.enable_think_gate = enable_thinking_eff;
        out_spec.start_dormant     = enable_thinking_eff;
        if (is_gemma4) {
            out_spec.think_open_tag  = "<|channel>thought";
            out_spec.think_close_tag = "<channel|>";
        } else if (is_nemochonk) {
            out_spec.think_open_tag  = "[THINK]";
            out_spec.think_close_tag = "[/THINK]";
        } else {
            out_spec.think_open_tag  = "<think>";
            out_spec.think_close_tag = "</think>";
        }
    }

    return true;
}

inline strix_grammar_options_t make_grammar_c_options(const ServerGrammarSpec& spec,
                                                      const std::string& tokenizer_id,
                                                      int32_t eos_token_id = -1) noexcept {
    strix_grammar_options_t opts{};
    strix_grammar_default_options(&opts);
    opts.kind                    = spec.kind;
    opts.backend                 = STRIX_GRAMMAR_BACKEND_AUTO;
    opts.compile_timeout_ms      = 250;
    opts.max_recursion_depth     = 16;
    opts.enable_think_gate       = spec.enable_think_gate ? 1 : 0;
    opts.start_dormant           = spec.start_dormant ? 1 : 0;
    opts.allow_whitespace_before = spec.allow_whitespace_before ? 1 : 0;
    opts.strict_json             = spec.strict_json ? 1 : 0;
    opts.eos_token_id            = eos_token_id;
    opts.tokenizer_id            = tokenizer_id.empty() ? nullptr : tokenizer_id.c_str();
    opts.think_open_tag          = spec.think_open_tag.empty() ? nullptr : spec.think_open_tag.c_str();
    opts.think_close_tag         = spec.think_close_tag.empty() ? nullptr : spec.think_close_tag.c_str();
    opts.trigger_open_tag        = spec.trigger_open_tag.empty() ? nullptr : spec.trigger_open_tag.c_str();
    opts.trigger_close_tag       = spec.trigger_close_tag.empty() ? nullptr : spec.trigger_close_tag.c_str();
    return opts;
}

inline bool compile_server_grammar_for_tokenizer(const strix::Qwen4Tokenizer& tok,
                                                 const std::string& tokenizer_id,
                                                 const ServerGrammarSpec& spec,
                                                 std::unique_ptr<strix::GrammarConstraint>& out_gc,
                                                 int& out_http_status,
                                                 std::string& out_error_json) {
    out_gc.reset();
    out_http_status = 200;
    out_error_json.clear();
    if (!spec.enabled) return true;

    const strix_grammar_options_t opts = make_grammar_c_options(spec, tokenizer_id, -1);
    strix::GrammarCompileResult res{};
    out_gc = strix::GrammarConstraint::compile_for_tokenizer(
        tok, spec.spec_utf8.data(), spec.spec_utf8.size(), opts, &res);
    if (!out_gc || res.error_code != STRIX_GRAMMAR_OK) {
        out_gc.reset();
        const int32_t code = (res.error_code != STRIX_GRAMMAR_OK) ? res.error_code : STRIX_GRAMMAR_ERR_BACKEND;
        const bool is_client_err = (code == STRIX_GRAMMAR_ERR_UNSUPPORTED_KEYWORD ||
                                    code == STRIX_GRAMMAR_ERR_RECURSION_DEPTH ||
                                    code == STRIX_GRAMMAR_ERR_COMPILE_TIMEOUT ||
                                    code == STRIX_GRAMMAR_ERR_SYNTAX ||
                                    code == STRIX_GRAMMAR_ERR_INVALID_ARG);
        out_http_status = is_client_err ? 400 : 500;
        const std::string msg = res.error_message.empty()
            ? ("Grammar compilation failed (" + grammar_error_code_name(code) + ")")
            : res.error_message;
        out_error_json = make_openai_error_json(
            msg,
            is_client_err ? "invalid_request_error" : "server_error",
            grammar_error_code_name(code));
        return false;
    }
    return true;
}

inline bool compile_server_grammar_for_vocab(const char* const* token_pieces,
                                             const uint32_t* token_lengths,
                                             int32_t vocab_size,
                                             int32_t eos_token_id,
                                             const std::string& tokenizer_id,
                                             const ServerGrammarSpec& spec,
                                             std::unique_ptr<strix::GrammarConstraint>& out_gc,
                                             int& out_http_status,
                                             std::string& out_error_json) {
    out_gc.reset();
    out_http_status = 200;
    out_error_json.clear();
    if (!spec.enabled) return true;

    const strix_grammar_options_t opts = make_grammar_c_options(spec, tokenizer_id, eos_token_id);
    strix::GrammarCompileResult res{};
    out_gc = strix::GrammarConstraint::compile(
        spec.spec_utf8.data(), spec.spec_utf8.size(),
        token_pieces, token_lengths, vocab_size, opts, &res);
    if (!out_gc || res.error_code != STRIX_GRAMMAR_OK) {
        out_gc.reset();
        const int32_t code = (res.error_code != STRIX_GRAMMAR_OK) ? res.error_code : STRIX_GRAMMAR_ERR_BACKEND;
        const bool is_client_err = (code == STRIX_GRAMMAR_ERR_UNSUPPORTED_KEYWORD ||
                                    code == STRIX_GRAMMAR_ERR_RECURSION_DEPTH ||
                                    code == STRIX_GRAMMAR_ERR_COMPILE_TIMEOUT ||
                                    code == STRIX_GRAMMAR_ERR_SYNTAX ||
                                    code == STRIX_GRAMMAR_ERR_INVALID_ARG);
        out_http_status = is_client_err ? 400 : 500;
        const std::string msg = res.error_message.empty()
            ? ("Grammar compilation failed (" + grammar_error_code_name(code) + ")")
            : res.error_message;
        out_error_json = make_openai_error_json(
            msg,
            is_client_err ? "invalid_request_error" : "server_error",
            grammar_error_code_name(code));
        return false;
    }
    return true;
}

// Generic RAII guard: attaches a compiled GrammarConstraint on construction and ALWAYS
// detaches nullptr + releases the grammar on scope exit (normal return, error, or exception).
class ScopedRunnerGrammarGuard {
public:
    using AttachFn = std::function<void(strix::GrammarConstraint*)>;

    ScopedRunnerGrammarGuard() = default;
    ScopedRunnerGrammarGuard(std::unique_ptr<strix::GrammarConstraint> gc, AttachFn attach_fn)
        : gc_(std::move(gc)), attach_fn_(std::move(attach_fn)) {
        if (gc_ && attach_fn_) {
            attach_fn_(gc_.get());
            attached_ = true;
        }
    }
    ~ScopedRunnerGrammarGuard() {
        release();
    }

    ScopedRunnerGrammarGuard(const ScopedRunnerGrammarGuard&) = delete;
    ScopedRunnerGrammarGuard& operator=(const ScopedRunnerGrammarGuard&) = delete;

    ScopedRunnerGrammarGuard(ScopedRunnerGrammarGuard&& other) noexcept
        : gc_(std::move(other.gc_)),
          attach_fn_(std::move(other.attach_fn_)),
          attached_(other.attached_) {
        other.attached_ = false;
    }

    void release() noexcept {
        if (attached_ && attach_fn_) {
            try {
                attach_fn_(nullptr);
            } catch (...) {
            }
            attached_ = false;
        }
        gc_.reset();
    }

    bool active() const noexcept { return attached_ && gc_ != nullptr; }
    strix::GrammarConstraint* get() const noexcept { return gc_.get(); }

private:
    std::unique_ptr<strix::GrammarConstraint> gc_;
    AttachFn                                  attach_fn_;
    bool                                      attached_ = false;
};

// C-ABI RAII guard for callers holding a `strix_engine_t*` handle: compiles via
// `strix_grammar_compile_for_engine`, attaches via `strix_set_grammar`, and ALWAYS
// detaches (`strix_set_grammar(engine, nullptr)`) + frees via `strix_grammar_free`.
class ScopedCApiGrammarGuard {
public:
    ScopedCApiGrammarGuard(strix_engine_t* engine, strix_grammar_t* grammar) noexcept
        : engine_(engine), grammar_(grammar) {
        if (engine_ && grammar_) {
            strix_set_grammar(engine_, grammar_);
            attached_ = true;
        }
    }
    ~ScopedCApiGrammarGuard() noexcept {
        if (attached_ && engine_) {
            strix_set_grammar(engine_, nullptr);
            attached_ = false;
        }
        if (grammar_) {
            strix_grammar_free(grammar_);
            grammar_ = nullptr;
        }
    }

    ScopedCApiGrammarGuard(const ScopedCApiGrammarGuard&) = delete;
    ScopedCApiGrammarGuard& operator=(const ScopedCApiGrammarGuard&) = delete;

    bool active() const noexcept { return attached_ && grammar_ != nullptr; }
    strix_grammar_t* get() const noexcept { return grammar_; }

private:
    strix_engine_t*  engine_   = nullptr;
    strix_grammar_t* grammar_  = nullptr;
    bool             attached_ = false;
};

// ============================================================================
// Pillar 24: HorizonKV Server Configuration, Auto-Gate & Admin Endpoints
// ============================================================================

struct HorizonServerConfig {
    std::string kv_tier       = "vram"; // "vram" or "horizon"
    std::string dir;                    // root directory for GLCKV2 pages + GLCKVS1 sessions
    uint32_t    quota_gb      = 20u;    // default 20 GB
    uint32_t    top_k         = 32u;    // default K = 32 cold blocks
    bool        use_direct_io = true;

    bool is_horizon_enabled() const noexcept { return kv_tier == "horizon"; }
};

struct HorizonResumedSessionRecord {
    std::string session_id;
    uint32_t    total_tokens = 0u;
    uint32_t    n_layers     = 0u;
    uint32_t    page_count   = 0u;
    double      resume_ms    = 0.0;
};

inline bool is_safe_horizon_session_id(const std::string& id) noexcept {
    if (id.empty() || id.size() > 128u) return false;
    if (id == "." || id == ".." || id.find("..") != std::string::npos) return false;
    for (unsigned char c : id) {
        const bool ok = std::isalnum(c) || c == '_' || c == '-' || c == '.';
        if (!ok) return false;
    }
    return true;
}

class HorizonServerManager {
public:
    HorizonServerManager() = default;

    bool init(const HorizonServerConfig& cfg,
              const std::array<uint8_t, 32>& compat_hash,
              std::string* out_err = nullptr,
              const strix::horizon::StorageProbeConfig* probe_cfg_override = nullptr) {
        std::lock_guard<std::mutex> lk(mu_);
        cfg_         = cfg;
        compat_hash_ = compat_hash;
        initialized_ = false;
        sessions_.clear();

        if (!cfg_.is_horizon_enabled()) {
            return true;
        }
        if (cfg_.dir.empty()) {
            std::error_code ec;
            cfg_.dir = (std::filesystem::temp_directory_path(ec) / "glacier_horizon_kv").string();
        }
        cfg_.quota_gb = std::max<uint32_t>(1u, cfg_.quota_gb);
        cfg_.top_k    = std::clamp<uint32_t>(cfg_.top_k, 1u, 256u);

        strix::horizon::Glckv2StoreConfig scfg{};
        scfg.root_dir       = cfg_.dir;
        scfg.compat_hash    = compat_hash_;
        scfg.max_disk_bytes = static_cast<uint64_t>(cfg_.quota_gb) * 1024ull * 1024ull * 1024ull;
        scfg.use_direct_io  = cfg_.use_direct_io;

        std::string serr;
        if (!store_.open(scfg, &serr)) {
            if (out_err) *out_err = serr;
            return false;
        }

        strix::horizon::HorizonPoolConfig pcfg{};
        pcfg.use_direct_io   = cfg_.use_direct_io;
        pcfg.validate_glckv2 = true;
        pool_ = std::make_unique<strix::horizon::HorizonNvmePagePool>(pcfg);
        pool_->attach_kv_store(&store_);

        strix::horizon::StorageProbeConfig probe_cfg{};
        if (probe_cfg_override) {
            probe_cfg = *probe_cfg_override;
        } else {
            probe_cfg.use_direct_io = cfg_.use_direct_io;
        }
        probe_ = pool_->probe_and_gate(cfg_.dir, probe_cfg);
        initialized_ = true;
        return true;
    }

    bool enabled() const noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        return initialized_ && cfg_.is_horizon_enabled();
    }

    const char* auto_gate_status_locked() const noexcept {
        if (!initialized_ || !cfg_.is_horizon_enabled()) return "inactive";
        if (!probe_.ok) return "probe_error";
        return probe_.passed_auto_gate ? "enabled" : "disabled_slow_storage";
    }

    std::string health_json_fragment() const {
        std::lock_guard<std::mutex> lk(mu_);
        std::ostringstream oss;
        const bool en = initialized_ && cfg_.is_horizon_enabled();
        const double used_mb = en
            ? (static_cast<double>(store_.used_disk_bytes()) / (1024.0 * 1024.0))
            : 0.0;
        const size_t pages = en ? store_.page_count() : 0u;
        char num_buf[256];
        std::snprintf(num_buf, sizeof(num_buf),
                      ",\"horizon_kv\":{\"enabled\":%s,\"kv_tier\":\"%s\",\"auto_gate_status\":\"%s\","
                      "\"quota_gb\":%u,\"used_mb\":%.2f,\"page_count\":%zu,\"top_k\":%u,"
                      "\"active_sessions\":%zu,\"seq_read_mb_s\":%.1f,\"rand_read_mb_s\":%.1f}",
                      en ? "true" : "false",
                      cfg_.kv_tier.c_str(),
                      auto_gate_status_locked(),
                      cfg_.quota_gb,
                      used_mb,
                      pages,
                      cfg_.top_k,
                      sessions_.size(),
                      probe_.seq_read_mb_s,
                      probe_.rand_read_mb_s);
        oss << num_buf;
        return oss.str();
    }

    std::string status_json() const {
        std::lock_guard<std::mutex> lk(mu_);
        const bool en = initialized_ && cfg_.is_horizon_enabled();
        const auto pstats = pool_ ? pool_->stats() : strix::horizon::HorizonPoolStats{};
        const double used_mb = en
            ? (static_cast<double>(store_.used_disk_bytes()) / (1024.0 * 1024.0))
            : 0.0;
        std::ostringstream oss;
        oss << "{\"enabled\":" << (en ? "true" : "false")
            << ",\"kv_tier\":\"" << strix::team::json_escape(cfg_.kv_tier) << "\""
            << ",\"auto_gate_status\":\"" << auto_gate_status_locked() << "\""
            << ",\"paging_enabled\":" << (pstats.paging_enabled && en ? "true" : "false")
            << ",\"dir\":\"" << strix::team::json_escape(cfg_.dir) << "\""
            << ",\"quota_gb\":" << cfg_.quota_gb
            << ",\"used_mb\":" << used_mb
            << ",\"page_count\":" << (en ? store_.page_count() : 0u)
            << ",\"disk_evictions\":" << (en ? store_.eviction_count() : 0ull)
            << ",\"top_k\":" << cfg_.top_k
            << ",\"active_sessions\":" << sessions_.size()
            << ",\"storage_probe\":{\"ok\":" << (probe_.ok ? "true" : "false")
            << ",\"passed_auto_gate\":" << (probe_.passed_auto_gate ? "true" : "false")
            << ",\"seq_read_mb_s\":" << probe_.seq_read_mb_s
            << ",\"rand_read_mb_s\":" << probe_.rand_read_mb_s
            << ",\"avg_rand_us\":" << probe_.avg_rand_us
            << ",\"reason\":\"" << strix::team::json_escape(probe_.reason) << "\"}"
            << ",\"pool\":{\"ram_cache_bytes_used\":" << pstats.ram_cache_bytes_used
            << ",\"ram_cache_capacity\":" << pstats.ram_cache_capacity
            << ",\"cache_hits\":" << pstats.cache_hits
            << ",\"cache_misses\":" << pstats.cache_misses
            << ",\"disk_reads\":" << pstats.disk_reads
            << ",\"disk_bytes_read\":" << pstats.disk_bytes_read << "}"
            << ",\"sessions\":[";
        bool first = true;
        for (const auto& [sid, rec] : sessions_) {
            if (!first) oss << ",";
            first = false;
            oss << "{\"session_id\":\"" << strix::team::json_escape(rec.session_id) << "\""
                << ",\"total_tokens\":" << rec.total_tokens
                << ",\"n_layers\":" << rec.n_layers
                << ",\"page_count\":" << rec.page_count
                << ",\"resume_ms\":" << rec.resume_ms << "}";
        }
        oss << "]}";
        return oss.str();
    }

    // Handle POST /v1/admin/horizon/resume with body {"session_id": "..."}.
    // Restores GLCKVS1 snapshot, validates compat hash + CRC-64-ECMA-182 fail-closed,
    // and records active session telemetry.
    void handle_resume_request(const std::string& req_body,
                               int& out_status_code,
                               std::string& out_response_json) {
        std::lock_guard<std::mutex> lk(mu_);
        if (!initialized_ || !cfg_.is_horizon_enabled()) {
            out_status_code   = 400;
            out_response_json = make_openai_error_json(
                "HorizonKV is not enabled (start strix-serve with --kv-tier horizon)",
                "invalid_request_error", "horizon_kv_disabled");
            return;
        }
        const std::string sid = trim_copy(strix::team::get_json_str(req_body, "session_id", ""));
        if (!is_safe_horizon_session_id(sid)) {
            out_status_code   = 400;
            out_response_json = make_openai_error_json(
                "Invalid or missing 'session_id' (must match [A-Za-z0-9._-]{1,128} without '..')",
                "invalid_request_error", "invalid_session_id");
            return;
        }

        strix::horizon::HorizonSessionSnapshot snap{};
        double resume_ms = 0.0;
        std::string rerr;
        const auto st = strix::horizon::resume_horizon_session(
            cfg_.dir, sid, compat_hash_, &snap, &resume_ms, &rerr);
        if (st != strix::horizon::Glckv2Status::Ok) {
            if (st == strix::horizon::Glckv2Status::NotFound) {
                out_status_code = 404;
            } else if (st == strix::horizon::Glckv2Status::CompatHashMismatch ||
                       st == strix::horizon::Glckv2Status::CrcMismatch) {
                out_status_code = 409;
            } else {
                out_status_code = 400;
            }
            const std::string msg = rerr.empty()
                ? (std::string("Failed to resume HorizonKV session: ") + strix::horizon::glckv2_status_string(st))
                : rerr;
            out_response_json = make_openai_error_json(
                msg, "invalid_request_error", strix::horizon::glckv2_status_string(st));
            return;
        }

        HorizonResumedSessionRecord rec{};
        rec.session_id   = snap.session_id.empty() ? sid : snap.session_id;
        rec.total_tokens = snap.total_tokens;
        rec.n_layers     = snap.n_layers;
        rec.page_count   = static_cast<uint32_t>(snap.directory.size());
        rec.resume_ms    = resume_ms;
        sessions_[rec.session_id] = rec;

        std::ostringstream oss;
        oss << "{\"ok\":true"
            << ",\"session_id\":\"" << strix::team::json_escape(rec.session_id) << "\""
            << ",\"total_tokens\":" << rec.total_tokens
            << ",\"n_layers\":" << rec.n_layers
            << ",\"page_count\":" << rec.page_count
            << ",\"resume_ms\":" << rec.resume_ms
            << ",\"active_sessions\":" << sessions_.size() << "}";
        out_status_code   = 200;
        out_response_json = oss.str();
    }

    strix::horizon::Glckv2PageStore& store() noexcept { return store_; }
    const HorizonServerConfig& config() const noexcept { return cfg_; }
    const strix::horizon::StorageProbeResult& probe_result() const noexcept { return probe_; }

private:
    mutable std::mutex                                               mu_;
    HorizonServerConfig                                              cfg_{};
    std::array<uint8_t, 32>                                          compat_hash_{};
    strix::horizon::Glckv2PageStore                                  store_{};
    std::unique_ptr<strix::horizon::HorizonNvmePagePool>             pool_;
    strix::horizon::StorageProbeResult                               probe_{};
    std::unordered_map<std::string, HorizonResumedSessionRecord>     sessions_;
    bool                                                             initialized_ = false;
};

// ============================================================================
// Dory 2.0 Elastic Latent Recurrence Controls (Per-Request loop_count & --override-kv)
// ============================================================================

struct Dory2RequestControls {
    bool    has_loop_count       = false;
    int32_t requested_loop_count = 0;
    int32_t effective_loop_count = 0;
    bool    clamped              = false;
    int32_t kv_cache_mode        = -1; // -1 = keep server default; 0 = per_loop; 1 = last_loop
    bool    has_early_exit_tau   = false;
    float   early_exit_tau       = 0.0f;
};

inline int32_t clamp_dory2_loop_count(int32_t requested, int32_t max_loops) noexcept {
    const int32_t hi = (max_loops > 0) ? max_loops : 4;
    if (requested < 1) return 1;
    if (requested > hi) return hi;
    return requested;
}

// Parse `--override-kv` syntax matching llama.cpp / Dory 2.0 conventions:
//   - "dory2.num_loops=int:2" (also accepts bare "dory2.num_loops=2")
//   - "dory2.recurrent_kv_cache_mode=str:last_loop" (or "per_loop")
inline bool parse_dory2_kv_override(const std::string& spec,
                                    int32_t& out_num_loops,
                                    int32_t& out_kv_mode,
                                    std::string& out_err) {
    out_err.clear();
    const size_t eq = spec.find('=');
    if (eq == std::string::npos) {
        out_err = "Invalid --override-kv format '" + spec + "' (expected key=type:value)";
        return false;
    }
    const std::string key = trim_copy(spec.substr(0, eq));
    std::string rhs = trim_copy(spec.substr(eq + 1));
    std::string type_prefix;
    const size_t colon = rhs.find(':');
    if (colon != std::string::npos) {
        type_prefix = to_lower_copy(trim_copy(rhs.substr(0, colon)));
        rhs = trim_copy(rhs.substr(colon + 1));
    }

    if (key == "dory2.num_loops") {
        if (!type_prefix.empty() && type_prefix != "int" && type_prefix != "uint" && type_prefix != "i32" && type_prefix != "u32") {
            out_err = "dory2.num_loops override requires integer type (e.g., dory2.num_loops=int:2)";
            return false;
        }
        char* endp = nullptr;
        const long v = std::strtol(rhs.c_str(), &endp, 10);
        if (!endp || endp == rhs.c_str() || *endp != '\0') {
            out_err = "Invalid integer value for dory2.num_loops: '" + rhs + "'";
            return false;
        }
        out_num_loops = clamp_dory2_loop_count(static_cast<int32_t>(v), 4);
        return true;
    }

    if (key == "dory2.recurrent_kv_cache_mode") {
        if (!type_prefix.empty() && type_prefix != "str" && type_prefix != "string") {
            out_err = "dory2.recurrent_kv_cache_mode override requires string type";
            return false;
        }
        const std::string val = to_lower_copy(rhs);
        if (val == "per_loop") {
            out_kv_mode = 0;
            return true;
        }
        if (val == "last_loop") {
            out_kv_mode = 1;
            return true;
        }
        out_err = "Invalid dory2.recurrent_kv_cache_mode '" + rhs + "' (expected per_loop|last_loop)";
        return false;
    }

    out_err = "Unsupported --override-kv key '" + key + "' (supported: dory2.num_loops, dory2.recurrent_kv_cache_mode)";
    return false;
}

// Parse per-request Dory 2.0 Elastic Latent Recurrence controls from HTTP JSON body.
// Accepts top-level `loop_count` (or `dory2_loops`, `dory2.num_loops`) and optional nested
// `"dory2": {"num_loops": K, "kv_cache_mode": "per_loop"|"last_loop", "early_exit_tau": 0.05}`.
// Out-of-range integer values are safely clamped to [1, max_loops] with `out.clamped = true`;
// non-numeric values return HTTP 400.
inline bool parse_dory2_request_controls(const std::string& body,
                                         int32_t default_loops,
                                         int32_t max_loops,
                                         Dory2RequestControls& out,
                                         int& out_http_status,
                                         std::string& out_error_json) {
    out = Dory2RequestControls{};
    const int32_t hi = (max_loops > 0) ? max_loops : 4;
    out.effective_loop_count = clamp_dory2_loop_count(default_loops > 0 ? default_loops : hi, hi);
    out_http_status = 200;
    out_error_json.clear();

    auto parse_int_token = [&](const std::string& raw, const char* field_name, int32_t& dst) -> bool {
        const std::string t = trim_copy(raw);
        if (t.empty() || t == "null") return true;
        char* endp = nullptr;
        const double dv = std::strtod(t.c_str(), &endp);
        if (!endp || endp == t.c_str() || *endp != '\0' || !std::isfinite(dv)) {
            out_http_status = 400;
            out_error_json = make_openai_error_json(
                std::string(field_name) + " must be a finite integer",
                "invalid_request_error", "invalid_loop_count");
            return false;
        }
        dst = static_cast<int32_t>(std::llround(dv));
        out.has_loop_count = true;
        return true;
    };

    std::string raw_val;
    int32_t req_k = 0;
    if (strix::team::find_top_level_value(body, "loop_count", raw_val)) {
        if (!parse_int_token(raw_val, "loop_count", req_k)) return false;
    } else if (strix::team::find_top_level_value(body, "dory2_loops", raw_val)) {
        if (!parse_int_token(raw_val, "dory2_loops", req_k)) return false;
    } else if (strix::team::find_top_level_value(body, "dory2.num_loops", raw_val)) {
        if (!parse_int_token(raw_val, "dory2.num_loops", req_k)) return false;
    }

    std::string kv_raw;
    if (strix::team::find_top_level_value(body, "dory2_kv_mode", kv_raw)) {
        const std::string kv_str = to_lower_copy(trim_copy(strix::team::get_json_str(body, "dory2_kv_mode", "")));
        if (!kv_str.empty()) {
            if (kv_str == "per_loop") out.kv_cache_mode = 0;
            else if (kv_str == "last_loop") out.kv_cache_mode = 1;
            else {
                out_http_status = 400;
                out_error_json = make_openai_error_json(
                    "dory2_kv_mode must be 'per_loop' or 'last_loop'",
                    "invalid_request_error", "invalid_dory2_kv_mode");
                return false;
            }
        }
    }

    std::string dory2_obj;
    if (strix::team::find_top_level_value(body, "dory2", dory2_obj)) {
        const std::string dt = trim_copy(dory2_obj);
        if (!dt.empty() && dt != "null") {
            if (dt[0] != '{') {
                out_http_status = 400;
                out_error_json = make_openai_error_json(
                    "dory2 must be a JSON object", "invalid_request_error", "invalid_dory2_config");
                return false;
            }
            if (!out.has_loop_count) {
                std::string nk_raw;
                if (strix::team::find_top_level_value(dt, "num_loops", nk_raw)) {
                    if (!parse_int_token(nk_raw, "dory2.num_loops", req_k)) return false;
                } else if (strix::team::find_top_level_value(dt, "loop_count", nk_raw)) {
                    if (!parse_int_token(nk_raw, "dory2.loop_count", req_k)) return false;
                }
            }
            const std::string km = to_lower_copy(trim_copy(strix::team::get_json_str(dt, "kv_cache_mode", "")));
            if (!km.empty()) {
                if (km == "per_loop") out.kv_cache_mode = 0;
                else if (km == "last_loop") out.kv_cache_mode = 1;
                else {
                    out_http_status = 400;
                    out_error_json = make_openai_error_json(
                        "dory2.kv_cache_mode must be 'per_loop' or 'last_loop'",
                        "invalid_request_error", "invalid_dory2_kv_mode");
                    return false;
                }
            }
            std::string tau_raw;
            if (strix::team::find_top_level_value(dt, "early_exit_tau", tau_raw)) {
                const std::string tt = trim_copy(tau_raw);
                if (!tt.empty() && tt != "null") {
                    char* endp = nullptr;
                    const double dv = std::strtod(tt.c_str(), &endp);
                    if (!endp || endp == tt.c_str() || *endp != '\0' || !std::isfinite(dv) || dv < 0.0) {
                        out_http_status = 400;
                        out_error_json = make_openai_error_json(
                            "dory2.early_exit_tau must be a non-negative finite number",
                            "invalid_request_error", "invalid_dory2_tau");
                        return false;
                    }
                    out.has_early_exit_tau = true;
                    out.early_exit_tau     = static_cast<float>(dv);
                }
            }
        }
    }

    if (out.has_loop_count) {
        out.requested_loop_count = req_k;
        out.effective_loop_count = clamp_dory2_loop_count(req_k, hi);
        out.clamped              = (out.effective_loop_count != out.requested_loop_count);
    }
    return true;
}

// Generic RAII guard applying a per-request Dory 2.0 (loop_count, kv_mode, early_exit_tau)
// override and unconditionally restoring server defaults on scope exit.
template <typename DoryRunner>
class ScopedDory2LoopGuard {
public:
    ScopedDory2LoopGuard() = default;
    ScopedDory2LoopGuard(DoryRunner* runner, const Dory2RequestControls& ctrl, std::string* err = nullptr)
        : runner_(runner) {
        if (!runner_) return;
        prev_loops_   = runner_->config().num_loops;
        prev_kv_mode_ = static_cast<int32_t>(runner_->config().kv_cache_mode);
        prev_tau_     = runner_->config().early_exit_tau;
        prev_min_k_   = runner_->config().early_exit_min_loops;

        const int32_t target_k  = ctrl.has_loop_count ? ctrl.effective_loop_count : prev_loops_;
        const int32_t target_kv = (ctrl.kv_cache_mode >= 0) ? ctrl.kv_cache_mode : prev_kv_mode_;
        if (target_k != prev_loops_ || target_kv != prev_kv_mode_) {
            if (!runner_->set_num_loops(target_k, target_kv, err)) {
                ok_ = false;
                runner_ = nullptr;
                return;
            }
            changed_loops_ = true;
        }
        if (ctrl.has_early_exit_tau) {
            runner_->set_early_exit(ctrl.early_exit_tau, prev_min_k_);
            changed_tau_ = true;
        }
    }

    ~ScopedDory2LoopGuard() {
        restore();
    }

    ScopedDory2LoopGuard(const ScopedDory2LoopGuard&) = delete;
    ScopedDory2LoopGuard& operator=(const ScopedDory2LoopGuard&) = delete;

    void restore() noexcept {
        if (!runner_) return;
        if (changed_tau_) {
            runner_->set_early_exit(prev_tau_, prev_min_k_);
            changed_tau_ = false;
        }
        if (changed_loops_) {
            std::string ignored;
            (void)runner_->set_num_loops(prev_loops_, prev_kv_mode_, &ignored);
            changed_loops_ = false;
        }
        runner_ = nullptr;
    }

    bool ok() const noexcept { return ok_; }

private:
    DoryRunner* runner_        = nullptr;
    int32_t     prev_loops_    = 4;
    int32_t     prev_kv_mode_  = 0;
    float       prev_tau_      = 0.0f;
    int32_t     prev_min_k_    = 2;
    bool        changed_loops_ = false;
    bool        changed_tau_   = false;
    bool        ok_            = true;
};

} // namespace strix::server
