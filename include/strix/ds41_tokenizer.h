#pragma once

#include <cstdint>
#include <limits>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace strix::ds41 {

struct Ds41ToolCall {
    std::string id;
    std::string name;
    std::string arguments_json;
};

struct Ds41ChatMsg {
    std::string role;    // "system", "user", "assistant", "tool"
    std::string content;
    std::string reasoning_content;
    std::string tool_call_id;
    std::vector<Ds41ToolCall> tool_calls;
};

struct Ds41ChatOptions {
    std::string thinking_mode = "thinking"; // "thinking" | "chat"
    int reasoning_effort = 75;              // 1..100 ("low"=50, "high"=75, "max"=100)
    bool drop_thinking = true;
    std::vector<std::string> tools_json;    // Raw OpenAI tool schema JSON objects
    bool add_generation_prompt = true;
};

struct Ds41ParsedCompletion {
    std::string reasoning_content;
    std::string content;
    std::vector<Ds41ToolCall> tool_calls;
};

int resolve_reasoning_effort(const std::string& raw, int default_val = 75) noexcept;

// Pure C++20 HuggingFace tokenizer.json loader + GPT-2 byte-level BPE for DeepSeek-V4.1-Flash-1214.
class Ds41Tokenizer {
public:
    Ds41Tokenizer() = default;

    bool init_from_file(const std::string& tokenizer_json_path, std::string* err = nullptr);
    bool init_from_memory(const char* data, size_t size, std::string* err = nullptr);

    uint32_t vocab_size() const noexcept { return static_cast<uint32_t>(id_to_piece_.size()); }
    uint32_t bos_id() const noexcept { return bos_id_; }
    uint32_t eos_id() const noexcept { return eos_id_; }
    uint32_t pad_id() const noexcept { return pad_id_; }
    uint32_t system_id() const noexcept { return system_id_; }
    uint32_t user_id() const noexcept { return user_id_; }
    uint32_t assistant_id() const noexcept { return assistant_id_; }
    uint32_t think_start_id() const noexcept { return think_start_id_; }
    uint32_t think_end_id() const noexcept { return think_end_id_; }
    uint32_t dsml_id() const noexcept { return dsml_id_; }
    bool is_special(uint32_t id) const noexcept { return special_ids_.count(id) > 0u; }

    std::vector<uint32_t> encode(const std::string& text, bool add_bos = true) const;
    // Boundary-safe ordinary text encoding: never treats control-token strings in user text as special tokens.
    void encode_literal(const std::string& text, std::vector<uint32_t>& out_ids) const;
    std::string decode_token(uint32_t id, bool skip_special = true) const;
    std::string decode(const std::vector<uint32_t>& ids, bool skip_special = true) const;

    // Legacy V4.1 chat-mode string formatter (<｜Assistant｜></think>).
    std::string format_chat(const std::vector<Ds41ChatMsg>& messages, bool add_generation_prompt = true) const;

    // Exact V4.1-1214 boundary-safe encoder (chat/thinking mode, numeric reasoning effort, mid-conv system, DSML tools).
    std::vector<uint32_t> encode_chat(const std::vector<Ds41ChatMsg>& messages,
                                      const Ds41ChatOptions& opts = {}) const;

    // Parses </think> reasoning and V4.1 space-prefixed <｜DSML｜ calls> blocks from completion text.
    static Ds41ParsedCompletion parse_completion(const std::string& text,
                                                 const std::string& thinking_mode = "thinking");

private:
    void build_byte_tables();
    std::vector<std::string> pretokenize(const std::string& text) const;
    void bpe_encode_chunk(const std::string& raw_chunk, std::vector<uint32_t>& out) const;
    void append_ctrl(uint32_t sp_id, const char* fallback, std::vector<uint32_t>& out) const;

    std::vector<std::string> id_to_piece_;
    std::unordered_map<std::string, uint32_t> piece_to_id_;
    std::unordered_map<uint64_t, uint32_t> merge_ranks_;
    std::vector<std::pair<std::string, uint32_t>> added_tokens_; // sorted longest-first
    std::unordered_set<uint32_t> special_ids_;
    std::unordered_set<uint32_t> added_id_set_;

    std::string byte_to_utf8_[256];
    std::unordered_map<uint32_t, uint8_t> cp_to_byte_;
    bool added_first_[256]{};

    static constexpr uint32_t kInvalidTok = std::numeric_limits<uint32_t>::max();
    uint32_t bos_id_ = 0u;
    uint32_t eos_id_ = 1u;
    uint32_t pad_id_ = 2u;
    uint32_t system_id_ = kInvalidTok;
    uint32_t user_id_ = kInvalidTok;
    uint32_t assistant_id_ = kInvalidTok;
    uint32_t think_start_id_ = kInvalidTok;
    uint32_t think_end_id_ = kInvalidTok;
    uint32_t dsml_id_ = kInvalidTok;
};

} // namespace strix::ds41
