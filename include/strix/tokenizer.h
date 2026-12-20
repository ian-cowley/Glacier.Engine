#pragma once

#include "strix/gguf.h"

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace strix {

struct ChatMessage {
    std::string role;    // "system", "user", "assistant", "tool"
    std::string content;
};

// Pure C++20 GPT-2 byte-level BPE tokenizer matching Qwen4-35B-A3B (`tokenizer.ggml.pre = qwen4`).
// Loads directly from GGUF metadata (`tokenizer.ggml.tokens`, `tokenizer.ggml.merges`, `tokenizer.ggml.token_type`).
class Qwen4Tokenizer {
public:
    Qwen4Tokenizer() = default;

    bool init(const GgufArchive& archive, std::string* err = nullptr);

    int32_t vocab_size() const { return static_cast<int32_t>(id_to_piece_.size()); }
    int32_t bos_id() const { return bos_id_; }
    int32_t eos_id() const { return eos_id_; }
    int32_t pad_id() const { return pad_id_; }
    int32_t im_start_id() const { return im_start_id_; }
    int32_t im_end_id() const { return im_end_id_; }
    int32_t think_start_id() const { return think_start_id_; }
    int32_t think_end_id() const { return think_end_id_; }
    bool    is_nemochonk() const { return is_nemochonk_; }

    bool is_special_token(int32_t id) const;
    bool is_stop_token(int32_t id) const;

    // Encode UTF-8 text into Qwen4 token IDs (recognizing special tokens when parse_special == true).
    std::vector<int32_t> encode(const std::string& text, bool parse_special = true) const;

    // Decode a single token ID into raw UTF-8 bytes.
    std::string decode_token(int32_t id, bool skip_special = false) const;

    // Decode a sequence of token IDs into UTF-8 text.
    std::string decode(const std::vector<int32_t>& ids, bool skip_special = false) const;
    std::string decode(const int32_t* ids, size_t count, bool skip_special = false) const;

    // Format OpenAI-style chat messages using Qwen3/Qwen4 ChatML (`<|im_start|>role\n...<|im_end|>\n`),
    // supporting `--reasoning off` (injects empty `<think>\n\n</think>\n\n` prefix when enable_thinking == false)
    // and optional native tool definitions JSON.
    std::string apply_chat_template(const std::vector<ChatMessage>& messages,
                                    bool add_generation_prompt = true,
                                    bool enable_thinking = false,
                                    const std::string& tools_json = "") const;

    // Lookup token ID by exact piece string (-1 if not found).
    int32_t piece_to_id(const std::string& piece) const;

private:
    void bpe_encode_chunk(const std::string& byte_encoded, std::vector<int32_t>& out) const;
    std::vector<std::string> pretokenize_qwen(const std::string& text) const;
    std::vector<std::string> pretokenize_tekken(const std::string& text, bool num3) const;

    std::vector<std::string>             id_to_piece_;
    std::vector<int32_t>                 token_types_;
    std::unordered_map<std::string, int32_t> piece_to_id_;
    std::unordered_map<uint64_t, int32_t>    merge_ranks_; // key = ((uint64_t)id_a << 32) | id_b
    std::vector<std::pair<std::string, int32_t>> special_tokens_; // sorted longest-first
    bool                                 special_first_byte_[256]{};

    bool    is_nemochonk_   = false;
    bool    tekken_pre_     = false;
    bool    tekken_num3_    = false;
    int32_t bos_id_         = -1;
    int32_t eos_id_         = 248046;
    int32_t pad_id_         = 248044;
    int32_t im_start_id_    = -1;
    int32_t im_end_id_      = 248046;
    int32_t think_start_id_ = -1;
    int32_t think_end_id_   = -1;
};

} // namespace strix
