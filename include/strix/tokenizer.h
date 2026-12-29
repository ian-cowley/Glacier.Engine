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
    bool    is_gemma() const { return is_gemma_; }
    bool    is_sentencepiece() const { return is_sentencepiece_; }
    bool    has_gemma4_turns() const { return has_gemma4_turns_; }
    bool    add_bos_token() const { return add_bos_token_; }
    bool    add_eos_token() const { return add_eos_token_; }
    int32_t unk_id() const { return unk_id_; }
    int32_t turn_end_id() const { return turn_end_id_; }
    int32_t channel_start_id() const { return channel_start_id_; }
    int32_t channel_end_id() const { return channel_end_id_; }

    bool is_special_token(int32_t id) const;
    bool is_stop_token(int32_t id) const;

    // Encode UTF-8 text into token IDs (recognizing special tokens when parse_special == true).
    std::vector<int32_t> encode(const std::string& text, bool parse_special = true) const;
    std::vector<int32_t> encode(const std::string& text, bool parse_special, bool add_bos) const;

    // Decode a single token ID into raw UTF-8 bytes.
    std::string decode_token(int32_t id, bool skip_special = false) const;

    // Decode a sequence of token IDs into UTF-8 text.
    std::string decode(const std::vector<int32_t>& ids, bool skip_special = false) const;
    std::string decode(const int32_t* ids, size_t count, bool skip_special = false) const;

    // Format OpenAI-style chat messages using Qwen4 ChatML, Nemochonk, or Gemma 4 turns
    // (`<bos><|turn>system\n...<turn|>\n<|turn>user\n...<turn|>\n<|turn>model\n<|channel>thought\n<channel|>`).
    std::string apply_chat_template(const std::vector<ChatMessage>& messages,
                                    bool add_generation_prompt = true,
                                    bool enable_thinking = false,
                                    const std::string& tools_json = "") const;

    // Lookup token ID by exact piece string (-1 if not found).
    int32_t piece_to_id(const std::string& piece) const;

private:
    void bpe_encode_chunk(const std::string& byte_encoded, std::vector<int32_t>& out) const;
    void encode_sentencepiece_segment(const std::string& segment, bool prepend_space_prefix, std::vector<int32_t>& out) const;
    void bpe_merge_pieces(std::vector<std::string>& pieces) const;
    void add_utf8_byte_fallback(const std::string& piece, std::vector<int32_t>& out) const;
    std::vector<std::string> pretokenize_qwen(const std::string& text, int32_t max_num_digits = 1) const;
    std::vector<std::string> pretokenize_tekken(const std::string& text, bool num3) const;
    std::vector<std::string> pretokenize_gpt4o(const std::string& text) const;

    std::vector<std::string>             id_to_piece_;
    std::vector<int32_t>                 token_types_;
    std::unordered_map<std::string, int32_t> piece_to_id_;
    std::unordered_map<uint64_t, int32_t>    merge_ranks_; // key = ((uint64_t)id_a << 32) | id_b
    std::vector<std::pair<std::string, int32_t>> special_tokens_; // sorted longest-first
    bool                                 special_first_byte_[256]{};
    std::vector<int32_t>                 stop_token_ids_;

    bool    is_nemochonk_    = false;
    bool    is_gemma_        = false;
    bool    is_mistral3_     = false;
    bool    is_llama3_       = false;
    bool    is_olmo2_        = false;
    bool    is_muse_glimmer_ = false;
    bool    is_qwen2_        = false;
    bool    is_sentencepiece_ = false;
    bool    add_space_prefix_ = false;
    bool    add_bos_token_   = false;
    bool    add_eos_token_   = false;
    bool    has_gemma4_turns_ = false;
    bool    tekken_pre_      = false;
    bool    tekken_num3_     = false;
    bool    gpt4o_pre_       = false;
    bool    llama3_num3_pre_ = false;
    int32_t bos_id_          = -1;
    int32_t eos_id_          = 248046;
    int32_t pad_id_          = 248044;
    int32_t unk_id_          = 0;
    int32_t im_start_id_     = -1;
    int32_t im_end_id_       = 248046;
    int32_t think_start_id_  = -1;
    int32_t think_end_id_    = -1;
    int32_t turn_end_id_     = -1;
    int32_t channel_start_id_ = -1;
    int32_t channel_end_id_  = -1;
};

using Tokenizer = Qwen4Tokenizer;

} // namespace strix
