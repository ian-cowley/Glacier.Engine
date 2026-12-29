#include "strix/tokenizer.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cstring>
#include <functional>
#include <queue>
#include <sstream>

namespace strix {

namespace {

// UTF-8 decode / encode helpers
uint32_t utf8_decode(const std::string& s, size_t& pos) {
    const uint8_t b0 = static_cast<uint8_t>(s[pos]);
    if (b0 < 0x80u) {
        pos += 1;
        return b0;
    }
    if ((b0 & 0xE0u) == 0xC0u && pos + 1 < s.size()) {
        uint32_t cp = ((b0 & 0x1Fu) << 6) | (static_cast<uint8_t>(s[pos + 1]) & 0x3Fu);
        pos += 2;
        return cp;
    }
    if ((b0 & 0xF0u) == 0xE0u && pos + 2 < s.size()) {
        uint32_t cp = ((b0 & 0x0Fu) << 12) |
                      ((static_cast<uint8_t>(s[pos + 1]) & 0x3Fu) << 6) |
                      (static_cast<uint8_t>(s[pos + 2]) & 0x3Fu);
        pos += 3;
        return cp;
    }
    if ((b0 & 0xF8u) == 0xF0u && pos + 3 < s.size()) {
        uint32_t cp = ((b0 & 0x07u) << 18) |
                      ((static_cast<uint8_t>(s[pos + 1]) & 0x3Fu) << 12) |
                      ((static_cast<uint8_t>(s[pos + 2]) & 0x3Fu) << 6) |
                      (static_cast<uint8_t>(s[pos + 3]) & 0x3Fu);
        pos += 4;
        return cp;
    }
    pos += 1;
    return b0;
}

void utf8_append(std::string& out, uint32_t cp) {
    if (cp < 0x80u) {
        out.push_back(static_cast<char>(cp));
    } else if (cp < 0x800u) {
        out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else if (cp < 0x10000u) {
        out.push_back(static_cast<char>(0xE0u | (cp >> 12)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else {
        out.push_back(static_cast<char>(0xF0u | (cp >> 18)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    }
}

// GPT-2 byte <-> unicode bijection tables
struct Gpt2ByteCodec {
    std::array<std::string, 256> b2u;
    std::unordered_map<uint32_t, uint8_t> u2b;

    Gpt2ByteCodec() {
        std::array<bool, 256> direct{};
        for (int b = '!'; b <= '~'; ++b) direct[b] = true;
        for (int b = 0xA1; b <= 0xAC; ++b) direct[b] = true;
        for (int b = 0xAE; b <= 0xFF; ++b) direct[b] = true;

        uint32_t extra = 256;
        for (int b = 0; b < 256; ++b) {
            uint32_t cp = direct[b] ? static_cast<uint32_t>(b) : extra++;
            std::string s;
            utf8_append(s, cp);
            b2u[b] = s;
            u2b[cp] = static_cast<uint8_t>(b);
        }
    }

    std::string encode_bytes(const std::string& raw) const {
        std::string out;
        out.reserve(raw.size() * 2);
        for (unsigned char c : raw) out += b2u[c];
        return out;
    }

    std::string decode_bytes(const std::string& piece) const {
        std::string out;
        out.reserve(piece.size());
        size_t pos = 0;
        while (pos < piece.size()) {
            size_t start = pos;
            uint32_t cp = utf8_decode(piece, pos);
            auto it = u2b.find(cp);
            if (it != u2b.end()) {
                out.push_back(static_cast<char>(it->second));
            } else {
                out.append(piece, start, pos - start);
            }
        }
        return out;
    }
};

const Gpt2ByteCodec& gpt2_codec() {
    static const Gpt2ByteCodec codec;
    return codec;
}

// Unicode character classification for Qwen3.5/Qwen4 pre-tokenizer
inline bool is_cp_newline(uint32_t cp) { return cp == '\r' || cp == '\n'; }
inline bool is_cp_space(uint32_t cp) {
    return cp == ' ' || cp == '\t' || cp == '\n' || cp == '\r' || cp == '\v' || cp == '\f' ||
           cp == 0x00A0u || cp == 0x2000u || cp == 0x2001u || cp == 0x2002u || cp == 0x2003u || cp == 0x3000u;
}
inline bool is_cp_number(uint32_t cp) {
    return (cp >= '0' && cp <= '9') || (cp >= 0xFF10u && cp <= 0xFF19u);
}
inline bool is_cp_mark(uint32_t cp) {
    return (cp >= 0x0300u && cp <= 0x036Fu) || (cp >= 0x1AB0u && cp <= 0x1AFFu) ||
           (cp >= 0x1DC0u && cp <= 0x1DFFu) || (cp >= 0x20D0u && cp <= 0x20FFu) ||
           (cp >= 0xFE20u && cp <= 0xFE2Fu);
}
inline bool is_cp_letter(uint32_t cp) {
    if ((cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z')) return true;
    if (cp < 0x80u) return false;
    // Latin Extended, Greek, Cyrillic, Arabic, Hebrew, Devanagari, CJK, Kana, Hangul
    if ((cp >= 0x00C0u && cp <= 0x024Fu && cp != 0x00D7u && cp != 0x00F7u) ||
        (cp >= 0x0370u && cp <= 0x052Fu) ||
        (cp >= 0x0590u && cp <= 0x06FFu) ||
        (cp >= 0x0900u && cp <= 0x0D7Fu) ||
        (cp >= 0x1E00u && cp <= 0x1FFFu) ||
        (cp >= 0x3040u && cp <= 0x30FFu) ||
        (cp >= 0x3400u && cp <= 0x4DBFu) ||
        (cp >= 0x4E00u && cp <= 0x9FFFu) ||
        (cp >= 0xAC00u && cp <= 0xD7AFu) ||
        (cp >= 0xF900u && cp <= 0xFAFFu)) {
        return true;
    }
    return false;
}
inline bool is_cp_letter_or_mark(uint32_t cp) { return is_cp_letter(cp) || is_cp_mark(cp); }

constexpr const char* kSentencePieceSpace = "\xE2\x96\x81"; // U+2581

inline int hex_val(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'A' && c <= 'F') return 10 + (c - 'A');
    if (c >= 'a' && c <= 'f') return 10 + (c - 'a');
    return -1;
}

inline bool try_parse_byte_fallback_token(const std::string& piece, uint8_t& out_byte) {
    if (piece.size() == 6 && piece[0] == '<' && piece[1] == '0' && piece[2] == 'x' && piece[5] == '>') {
        const int hi = hex_val(piece[3]);
        const int lo = hex_val(piece[4]);
        if (hi >= 0 && lo >= 0) {
            out_byte = static_cast<uint8_t>((hi << 4) | lo);
            return true;
        }
    }
    return false;
}

inline std::string replace_sp_space_with_ascii(const std::string& s) {
    std::string out;
    out.reserve(s.size());
    for (size_t i = 0; i < s.size();) {
        if (i + 2 < s.size() &&
            static_cast<uint8_t>(s[i]) == 0xE2u &&
            static_cast<uint8_t>(s[i + 1]) == 0x96u &&
            static_cast<uint8_t>(s[i + 2]) == 0x81u) {
            out.push_back(' ');
            i += 3;
        } else {
            out.push_back(s[i]);
            ++i;
        }
    }
    return out;
}

inline std::string replace_ascii_space_with_sp(const std::string& s) {
    std::string out;
    out.reserve(s.size() * 2);
    for (char c : s) {
        if (c == ' ') {
            out += kSentencePieceSpace;
        } else {
            out.push_back(c);
        }
    }
    return out;
}

inline std::string format_hex_byte_token(uint8_t b, bool upper) {
    static constexpr char kHexUpper[] = "0123456789ABCDEF";
    static constexpr char kHexLower[] = "0123456789abcdef";
    const char* lut = upper ? kHexUpper : kHexLower;
    std::string s = "<0x00>";
    s[3] = lut[(b >> 4) & 0x0Fu];
    s[4] = lut[b & 0x0Fu];
    return s;
}

} // namespace

bool Qwen4Tokenizer::init(const GgufArchive& archive, std::string* err) {
    id_to_piece_ = archive.get_str_arr("tokenizer.ggml.tokens");
    if (id_to_piece_.empty()) {
        if (err) *err = "Missing tokenizer.ggml.tokens in GGUF";
        return false;
    }
    token_types_ = archive.get_i32_arr("tokenizer.ggml.token_type");
    if (token_types_.size() != id_to_piece_.size()) {
        token_types_.assign(id_to_piece_.size(), 1); // NORMAL
    }

    piece_to_id_.clear();
    piece_to_id_.reserve(id_to_piece_.size() * 2);
    special_tokens_.clear();
    stop_token_ids_.clear();
    std::memset(special_first_byte_, 0, sizeof(special_first_byte_));

    auto register_special = [&](const std::string& tok) {
        auto it = piece_to_id_.find(tok);
        if (it == piece_to_id_.end() || tok.empty()) return;
        for (const auto& existing : special_tokens_) {
            if (existing.second == it->second && existing.first == tok) return;
        }
        special_tokens_.emplace_back(tok, it->second);
        special_first_byte_[static_cast<unsigned char>(tok[0])] = true;
    };

    for (size_t i = 0; i < id_to_piece_.size(); ++i) {
        const auto id = static_cast<int32_t>(i);
        piece_to_id_[id_to_piece_[i]] = id;
        // GGUF token_type: 3 = CONTROL, 4 = USER_DEFINED (special tokens)
        if ((token_types_[i] == 3 || token_types_[i] == 4) && !id_to_piece_[i].empty() && id_to_piece_[i] != "<unk>") {
            special_tokens_.emplace_back(id_to_piece_[i], id);
            special_first_byte_[static_cast<unsigned char>(id_to_piece_[i][0])] = true;
        } else if (id_to_piece_[i].size() > 7 &&
                   id_to_piece_[i].compare(0, 7, "<|call:") == 0 &&
                   id_to_piece_[i].back() == '>') {
            special_tokens_.emplace_back(id_to_piece_[i], id);
            special_first_byte_[static_cast<unsigned char>(id_to_piece_[i][0])] = true;
        }
    }

    // Register known special / turn / channel / tool tokens matching BpeTokenizer.cs
    static constexpr const char* kKnownSpecials[] = {
        "<|im_start|>", "<|im_end|>", "<|im_sep|>", "<|endoftext|>",
        "<|begin_of_text|>", "<|end_of_text|>", "<|start_header_id|>", "<|end_header_id|>", "<|eot_id|>",
        "<|start|>", "<|message|>", "<|eot|>", "<|eom|>",
        "<s>", "</s>", "[INST]", "[/INST]", "[TOOL_CALLS]", "[TOOL_RESULTS]", "[/TOOL_RESULTS]",
        "<tool_call>", "</tool_call>", "<tool_response>", "</tool_response>",
        "<|tool_call|>", "<|/tool_call|>", "<|python_tag|>", "<think>", "</think>",
        // Gemma 2 / 4 special & turn/channel/tool tokens
        "<bos>", "<eos>", "<pad>", "<start_of_turn>", "<end_of_turn>",
        "<|turn>", "<turn|>", "<|channel>", "<channel|>", "<|channel>thought",
        "<|thought>", "<|think|>", "<|tool>", "<tool|>",
        "<|tool_call>", "<tool_call|>", "<|tool_response>", "<tool_response|>",
        "<|call>", "<call|>", "<|response>", "<response|>",
        "<|declaration>", "<declaration|>", "<|\"|>"
    };
    for (const char* sp : kKnownSpecials) {
        register_special(sp);
    }

    const std::string arch_str  = archive.get_str("general.architecture", "");
    const std::string pre_str   = archive.get_str("tokenizer.ggml.pre", "");
    const std::string tok_model = archive.get_str("tokenizer.ggml.model", "");
    is_nemochonk_    = (arch_str == "nemochonk");
    is_gemma_        = (arch_str == "gemma4" || arch_str == "gemma3" || arch_str == "gemma2" || arch_str == "gemma" ||
                        tok_model == "gemma" || tok_model == "gemma4");
    is_mistral3_     = (arch_str == "mistral3");
    is_olmo2_        = (arch_str == "olmo2");
    is_muse_glimmer_ = (arch_str == "muse-glimmer");
    is_qwen2_        = (arch_str == "qwen2");
    is_llama3_       = (arch_str == "llama" && piece_to_id("<|start_header_id|>") >= 0 && piece_to_id("<|eot_id|>") >= 0);
    tekken_num3_     = (pre_str == "tekken-num3");
    tekken_pre_      = tekken_num3_ || (pre_str == "tekken") || (pre_str == "pixtral") || is_nemochonk_ || is_mistral3_;
    gpt4o_pre_       = (pre_str == "inkling2") || (pre_str == "gpt-4o") || (pre_str == "gpt4o") || is_muse_glimmer_;
    llama3_num3_pre_ = (pre_str == "llama3") || (pre_str == "llama-bpe") || (pre_str == "olmo") || is_olmo2_ || is_llama3_;

    const bool has_sp_space   = piece_to_id("\xE2\x96\x81the") >= 0 || piece_to_id("\xE2\x96\x81" "a") >= 0 || piece_to_id(kSentencePieceSpace) >= 0;
    const bool has_gpt2_space = piece_to_id("\xC4\xA0the") >= 0 || piece_to_id("\xC4\xA0" "a") >= 0;
    is_sentencepiece_ = (tok_model == "llama" || tok_model == "gemma" || tok_model == "gemma4" || is_gemma_) ||
                        (has_sp_space && !has_gpt2_space && tok_model != "gpt2");
    add_space_prefix_ = archive.has_kv("tokenizer.ggml.add_space_prefix")
                            ? archive.get_bool("tokenizer.ggml.add_space_prefix", is_sentencepiece_ && !is_gemma_)
                            : (is_sentencepiece_ && !is_gemma_);
    add_bos_token_ = archive.get_bool("tokenizer.ggml.add_bos_token", is_gemma_);
    add_eos_token_ = archive.get_bool("tokenizer.ggml.add_eos_token", false);

    const int32_t def_bos = is_nemochonk_ ? 1 : (is_gemma_ ? 2 : -1);
    const int32_t def_eos = is_nemochonk_ ? 2 : (is_gemma_ ? 1 : 248046);
    const int32_t def_pad = is_nemochonk_ ? 11 : (is_gemma_ ? 0 : 248044);

    bos_id_ = archive.get_i32("tokenizer.ggml.bos_token_id", def_bos);
    if (bos_id_ < 0 && is_gemma_) bos_id_ = piece_to_id("<bos>");
    eos_id_ = archive.get_i32("tokenizer.ggml.eos_token_id", def_eos);
    if (is_gemma_ && (eos_id_ < 0 || eos_id_ >= vocab_size())) {
        int32_t cand = piece_to_id("<eos>");
        if (cand >= 0) eos_id_ = cand;
    }
    pad_id_ = archive.get_i32("tokenizer.ggml.padding_token_id", def_pad);
    unk_id_ = archive.get_i32("tokenizer.ggml.unknown_token_id", piece_to_id("<unk>") >= 0 ? piece_to_id("<unk>") : 0);

    if (bos_id_ >= 0 && bos_id_ < vocab_size()) register_special(id_to_piece_[bos_id_]);
    if (eos_id_ >= 0 && eos_id_ < vocab_size()) register_special(id_to_piece_[eos_id_]);
    for (int32_t eid : archive.get_i32_arr("tokenizer.ggml.eos_token_ids")) {
        if (eid >= 0 && eid < vocab_size()) {
            register_special(id_to_piece_[eid]);
            stop_token_ids_.push_back(eid);
        }
    }

    // Sort special tokens longest-first (lexicographic tie-break) for greedy matching
    std::sort(special_tokens_.begin(), special_tokens_.end(),
              [](const auto& a, const auto& b) {
                  if (a.first.size() != b.first.size()) return a.first.size() > b.first.size();
                  return a.first < b.first;
              });

    im_start_id_      = piece_to_id("<|im_start|>");
    im_end_id_        = piece_to_id("<|im_end|>");
    turn_end_id_      = piece_to_id("<turn|>");
    if (turn_end_id_ < 0) turn_end_id_ = piece_to_id("<end_of_turn>");
    channel_start_id_ = piece_to_id("<|channel>");
    channel_end_id_   = piece_to_id("<channel|>");
    has_gemma4_turns_ = piece_to_id("<|turn>") >= 0;

    think_start_id_ = piece_to_id(is_nemochonk_ ? "[THINK]" : (is_gemma_ ? "<|thought>" : "<think>"));
    think_end_id_   = piece_to_id(is_nemochonk_ ? "[/THINK]" : (is_gemma_ ? "<channel|>" : "</think>"));
    if (think_start_id_ < 0) think_start_id_ = piece_to_id("<|think|>");
    if (think_start_id_ < 0) think_start_id_ = piece_to_id("[THINK]");
    if (think_end_id_ < 0)   think_end_id_   = piece_to_id("[/THINK]");
    if (is_nemochonk_ && im_start_id_ < 0) im_start_id_ = piece_to_id("[INST]");
    if (im_end_id_ < 0) im_end_id_ = (turn_end_id_ >= 0) ? turn_end_id_ : eos_id_;

    auto add_stop = [&](int32_t id) {
        if (id >= 0 && std::find(stop_token_ids_.begin(), stop_token_ids_.end(), id) == stop_token_ids_.end()) {
            stop_token_ids_.push_back(id);
        }
    };
    add_stop(eos_id_);
    add_stop(im_end_id_);
    add_stop(pad_id_);
    const int32_t eot_id = archive.get_i32("tokenizer.ggml.eot_token_id", -1);
    if (eot_id >= 0 && eot_id < vocab_size()) {
        register_special(id_to_piece_[static_cast<size_t>(eot_id)]);
        add_stop(eot_id);
    }
    if (is_muse_glimmer_) {
        add_stop(piece_to_id("<|eot|>"));
        add_stop(piece_to_id("<|end_of_text|>"));
    }
    if (is_llama3_) {
        add_stop(piece_to_id("<|eot_id|>"));
        add_stop(piece_to_id("<|end_of_text|>"));
    }
    if (is_gemma_ || has_gemma4_turns_) {
        add_stop(piece_to_id("<turn|>"));
        add_stop(piece_to_id("<end_of_turn>"));
        add_stop(piece_to_id("<eos>"));
        add_stop(piece_to_id("<|tool_response>"));
        add_stop(piece_to_id("<|response>"));
    }

    // Load BPE merge ranks
    auto merges = archive.get_str_arr("tokenizer.ggml.merges");
    merge_ranks_.clear();
    merge_ranks_.reserve(merges.size() * 2);
    for (size_t rank = 0; rank < merges.size(); ++rank) {
        const std::string& m = merges[rank];
        size_t sp = m.find(' ', 1);
        if (sp == std::string::npos) sp = m.find(' ');
        if (sp == std::string::npos || sp == 0 || sp + 1 >= m.size()) continue;
        auto it_a = piece_to_id_.find(m.substr(0, sp));
        auto it_b = piece_to_id_.find(m.substr(sp + 1));
        if (it_a != piece_to_id_.end() && it_b != piece_to_id_.end()) {
            uint64_t key = (static_cast<uint64_t>(static_cast<uint32_t>(it_a->second)) << 32) |
                           static_cast<uint32_t>(it_b->second);
            merge_ranks_.emplace(key, static_cast<int32_t>(rank));
        }
    }
    return true;
}

int32_t Qwen4Tokenizer::piece_to_id(const std::string& piece) const {
    auto it = piece_to_id_.find(piece);
    return (it != piece_to_id_.end()) ? it->second : -1;
}

bool Qwen4Tokenizer::is_special_token(int32_t id) const {
    if (id < 0 || static_cast<size_t>(id) >= token_types_.size()) return false;
    if (token_types_[id] == 3 || token_types_[id] == 4) return true;
    const std::string& p = id_to_piece_[static_cast<size_t>(id)];
    for (const auto& sp : special_tokens_) {
        if (sp.second == id && sp.first == p) return true;
    }
    return false;
}

bool Qwen4Tokenizer::is_stop_token(int32_t id) const {
    if (id == eos_id_ || id == im_end_id_ || id == pad_id_) return true;
    return std::find(stop_token_ids_.begin(), stop_token_ids_.end(), id) != stop_token_ids_.end();
}

// Exact Qwen3.5 / Qwen4 pre-tokenizer regex:
// (?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
std::vector<std::string> Qwen4Tokenizer::pretokenize_qwen(const std::string& text, int32_t max_num_digits) const {
    std::vector<uint32_t> cps;
    std::vector<size_t> byte_off;
    cps.reserve(text.size());
    byte_off.reserve(text.size() + 1);
    size_t p = 0;
    while (p < text.size()) {
        byte_off.push_back(p);
        cps.push_back(utf8_decode(text, p));
    }
    byte_off.push_back(text.size());

    std::vector<std::string> out;
    const size_t n = cps.size();
    size_t i = 0;

    auto emit = [&](size_t start, size_t end) {
        if (end > start) {
            out.emplace_back(text.data() + byte_off[start], byte_off[end] - byte_off[start]);
        }
    };

    while (i < n) {
        // 1. Contractions: '(?:[sS]|[tT]|[rR][eE]|[vV][eE]|[mM]|[lL][lL]|[dD])
        if (cps[i] == '\'' && i + 1 < n) {
            uint32_t c1 = cps[i + 1];
            uint32_t c1l = (c1 >= 'A' && c1 <= 'Z') ? (c1 + 32) : c1;
            if (c1l == 's' || c1l == 't' || c1l == 'm' || c1l == 'd') {
                emit(i, i + 2);
                i += 2;
                continue;
            }
            if (i + 2 < n) {
                uint32_t c2 = cps[i + 2];
                uint32_t c2l = (c2 >= 'A' && c2 <= 'Z') ? (c2 + 32) : c2;
                if ((c1l == 'r' && c2l == 'e') || (c1l == 'v' && c2l == 'e') || (c1l == 'l' && c2l == 'l')) {
                    emit(i, i + 3);
                    i += 3;
                    continue;
                }
            }
        }

        // 2. [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+
        if (is_cp_letter_or_mark(cps[i])) {
            size_t j = i + 1;
            while (j < n && is_cp_letter_or_mark(cps[j])) ++j;
            emit(i, j);
            i = j;
            continue;
        }
        if (!is_cp_newline(cps[i]) && !is_cp_letter(cps[i]) && !is_cp_number(cps[i]) &&
            i + 1 < n && is_cp_letter_or_mark(cps[i + 1])) {
            size_t j = i + 2;
            while (j < n && is_cp_letter_or_mark(cps[j])) ++j;
            emit(i, j);
            i = j;
            continue;
        }

        // 3. \p{N} (1 digit for Qwen2/3/4, or 1..3 digits for Llama3/OLMo)
        if (is_cp_number(cps[i])) {
            size_t j = i + 1;
            const size_t max_d = static_cast<size_t>(std::max<int32_t>(1, max_num_digits));
            while (j < n && (j - i) < max_d && is_cp_number(cps[j])) ++j;
            emit(i, j);
            i = j;
            continue;
        }

        // 4.  ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*
        {
            size_t start = i;
            size_t cur = i;
            if (cps[cur] == ' ' && cur + 1 < n) ++cur;
            if (cur < n && !is_cp_space(cps[cur]) && !is_cp_letter_or_mark(cps[cur]) && !is_cp_number(cps[cur])) {
                size_t j = cur + 1;
                while (j < n && !is_cp_space(cps[j]) && !is_cp_letter_or_mark(cps[j]) && !is_cp_number(cps[j])) ++j;
                while (j < n && is_cp_newline(cps[j])) ++j;
                emit(start, j);
                i = j;
                continue;
            }
        }

        // 5. \s*[\r\n]+ | \s+(?!\S) | \s+
        if (is_cp_space(cps[i])) {
            size_t j = i;
            size_t last_nl = std::string::npos;
            while (j < n && is_cp_space(cps[j])) {
                if (is_cp_newline(cps[j])) last_nl = j;
                ++j;
            }
            if (last_nl != std::string::npos) {
                emit(i, last_nl + 1);
                i = last_nl + 1;
                continue;
            }
            // \s+(?!\S): if followed by non-space and length > 1, leave the last space for the next token!
            if (j < n && j - i > 1) {
                emit(i, j - 1);
                i = j - 1;
            } else {
                emit(i, j);
                i = j;
            }
            continue;
        }

        // Fallback single codepoint
        emit(i, i + 1);
        ++i;
    }
    return out;
}

// Exact Tekken / Tekken-Num3 pre-tokenizer (`llama-vocab.cpp:464`):
// [^\r\n\p{L}\p{N}]?((?=[\p{L}\p{M}])([^a-z]))*((?=[\p{L}\p{M}])([^A-Z]))+ |
// [^\r\n\p{L}\p{N}]?((?=[\p{L}\p{M}])([^a-z]))+((?=[\p{L}\p{M}])([^A-Z]))* |
// \p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))|\p{N}{1,2} |
//  ?[^\s\p{L}\p{N}]+[\r\n/]* | \s*[\r\n]+ | \s+(?!\S) | \s+
std::vector<std::string> Qwen4Tokenizer::pretokenize_tekken(const std::string& text, bool num3) const {
    std::vector<uint32_t> cps;
    std::vector<size_t> byte_off;
    cps.reserve(text.size());
    byte_off.reserve(text.size() + 1);
    size_t p = 0;
    while (p < text.size()) {
        byte_off.push_back(p);
        cps.push_back(utf8_decode(text, p));
    }
    byte_off.push_back(text.size());

    std::vector<std::string> out;
    const size_t n = cps.size();
    size_t i = 0;

    auto emit = [&](size_t start, size_t end) {
        if (end > start) {
            out.emplace_back(text.data() + byte_off[start], byte_off[end] - byte_off[start]);
        }
    };
    auto is_lower_ascii = [](uint32_t cp) { return cp >= 'a' && cp <= 'z'; };
    auto is_upper_ascii = [](uint32_t cp) { return cp >= 'A' && cp <= 'Z'; };

    while (i < n) {
        // 1. Optional non-\r\n\p{L}\p{N} prefix + cased letter/mark run
        size_t l0 = std::string::npos;
        if (is_cp_letter_or_mark(cps[i])) {
            l0 = i;
        } else if (!is_cp_newline(cps[i]) && !is_cp_number(cps[i]) &&
                   i + 1 < n && is_cp_letter_or_mark(cps[i + 1])) {
            l0 = i + 1;
        }
        if (l0 != std::string::npos) {
            size_t j = l0;
            while (j < n && is_cp_letter_or_mark(cps[j]) && !is_lower_ascii(cps[j])) {
                ++j;
            }
            size_t k = j;
            while (k < n && is_cp_letter_or_mark(cps[k]) && !is_upper_ascii(cps[k])) {
                ++k;
            }
            if (k > l0) {
                emit(i, k);
                i = k;
                continue;
            }
        }

        // 2. Numbers: tekken-num3 splits digits right-aligned in groups of 3; plain tekken uses single digit.
        if (is_cp_number(cps[i])) {
            if (!num3) {
                emit(i, i + 1);
                ++i;
            } else {
                size_t d_end = i + 1;
                while (d_end < n && is_cp_number(cps[d_end])) ++d_end;
                const size_t rem = d_end - i;
                const size_t chunk = ((rem - 1) % 3) + 1;
                emit(i, i + chunk);
                i += chunk;
            }
            continue;
        }

        // 3.  ?[^\s\p{L}\p{N}]+[\r\n/]*
        {
            const size_t start = i;
            size_t cur = i;
            if (cps[cur] == ' ' && cur + 1 < n) ++cur;
            if (cur < n && !is_cp_space(cps[cur]) && !is_cp_letter_or_mark(cps[cur]) && !is_cp_number(cps[cur])) {
                size_t j = cur + 1;
                while (j < n && !is_cp_space(cps[j]) && !is_cp_letter_or_mark(cps[j]) && !is_cp_number(cps[j])) ++j;
                while (j < n && (is_cp_newline(cps[j]) || cps[j] == '/')) ++j;
                emit(start, j);
                i = j;
                continue;
            }
        }

        // 4. \s*[\r\n]+ | \s+(?!\S) | \s+
        if (is_cp_space(cps[i])) {
            size_t j = i;
            size_t last_nl = std::string::npos;
            while (j < n && is_cp_space(cps[j])) {
                if (is_cp_newline(cps[j])) last_nl = j;
                ++j;
            }
            if (last_nl != std::string::npos) {
                emit(i, last_nl + 1);
                i = last_nl + 1;
                continue;
            }
            if (j < n && j - i > 1) {
                emit(i, j - 1);
                i = j - 1;
            } else {
                emit(i, j);
                i = j;
            }
            continue;
        }

        emit(i, i + 1);
        ++i;
    }
    return out;
}

// Exact GPT-4o / inkling2 pre-tokenizer (`llama-vocab.cpp:464`, used by Muse-Glimmer-1.5-30B):
// [^\r\n\p{L}\p{N}]?((?=[\p{L}\p{M}])([^a-z]))*((?=[\p{L}\p{M}])([^A-Z]))+(?:'s|'t|'re|'ve|'m|'ll|'d)? |
// [^\r\n\p{L}\p{N}]?((?=[\p{L}\p{M}])([^a-z]))+((?=[\p{L}\p{M}])([^A-Z]))*(?:'s|'t|'re|'ve|'m|'ll|'d)? |
// \p{N}{1,3} |  ?[^\s\p{L}\p{N}]+[\r\n/]* | \s*[\r\n]+ | \s+(?!\S) | \s+
std::vector<std::string> Qwen4Tokenizer::pretokenize_gpt4o(const std::string& text) const {
    std::vector<uint32_t> cps;
    std::vector<size_t> byte_off;
    cps.reserve(text.size());
    byte_off.reserve(text.size() + 1);
    size_t p = 0;
    while (p < text.size()) {
        byte_off.push_back(p);
        cps.push_back(utf8_decode(text, p));
    }
    byte_off.push_back(text.size());

    std::vector<std::string> out;
    const size_t n = cps.size();
    size_t i = 0;

    auto emit = [&](size_t start, size_t end) {
        if (end > start) {
            out.emplace_back(text.data() + byte_off[start], byte_off[end] - byte_off[start]);
        }
    };
    auto is_lower_ascii = [](uint32_t cp) { return cp >= 'a' && cp <= 'z'; };
    auto is_upper_ascii = [](uint32_t cp) { return cp >= 'A' && cp <= 'Z'; };
    auto match_contraction = [&](size_t pos) -> size_t {
        if (pos >= n || cps[pos] != '\'' || pos + 1 >= n) return 0;
        const uint32_t c1 = cps[pos + 1];
        const uint32_t c1l = (c1 >= 'A' && c1 <= 'Z') ? (c1 + 32) : c1;
        if (c1l == 's' || c1l == 't' || c1l == 'm' || c1l == 'd') return 2;
        if (pos + 2 < n) {
            const uint32_t c2 = cps[pos + 2];
            const uint32_t c2l = (c2 >= 'A' && c2 <= 'Z') ? (c2 + 32) : c2;
            if ((c1l == 'r' && c2l == 'e') || (c1l == 'v' && c2l == 'e') || (c1l == 'l' && c2l == 'l')) return 3;
        }
        return 0;
    };

    while (i < n) {
        // 1. Optional non-\r\n\p{L}\p{N} prefix + cased letter/mark run + optional trailing contraction
        size_t l0 = std::string::npos;
        if (is_cp_letter_or_mark(cps[i])) {
            l0 = i;
        } else if (!is_cp_newline(cps[i]) && !is_cp_number(cps[i]) &&
                   i + 1 < n && is_cp_letter_or_mark(cps[i + 1])) {
            l0 = i + 1;
        }
        if (l0 != std::string::npos) {
            size_t j = l0;
            while (j < n && is_cp_letter_or_mark(cps[j]) && !is_lower_ascii(cps[j])) ++j;
            size_t k = j;
            while (k < n && is_cp_letter_or_mark(cps[k]) && !is_upper_ascii(cps[k])) ++k;
            if (k > l0) {
                k += match_contraction(k);
                emit(i, k);
                i = k;
                continue;
            }
        }

        // 2. \p{N}{1,3} (left-aligned groups of up to 3 digits)
        if (is_cp_number(cps[i])) {
            size_t j = i + 1;
            while (j < n && (j - i) < 3 && is_cp_number(cps[j])) ++j;
            emit(i, j);
            i = j;
            continue;
        }

        // 3.  ?[^\s\p{L}\p{N}]+[\r\n/]*
        {
            const size_t start = i;
            size_t cur = i;
            if (cps[cur] == ' ' && cur + 1 < n) ++cur;
            if (cur < n && !is_cp_space(cps[cur]) && !is_cp_letter_or_mark(cps[cur]) && !is_cp_number(cps[cur])) {
                size_t j = cur + 1;
                while (j < n && !is_cp_space(cps[j]) && !is_cp_letter_or_mark(cps[j]) && !is_cp_number(cps[j])) ++j;
                while (j < n && (is_cp_newline(cps[j]) || cps[j] == '/')) ++j;
                emit(start, j);
                i = j;
                continue;
            }
        }

        // 4. \s*[\r\n]+ | \s+(?!\S) | \s+
        if (is_cp_space(cps[i])) {
            size_t j = i;
            size_t last_nl = std::string::npos;
            while (j < n && is_cp_space(cps[j])) {
                if (is_cp_newline(cps[j])) last_nl = j;
                ++j;
            }
            if (last_nl != std::string::npos) {
                emit(i, last_nl + 1);
                i = last_nl + 1;
                continue;
            }
            if (j < n && j - i > 1) {
                emit(i, j - 1);
                i = j - 1;
            } else {
                emit(i, j);
                i = j;
            }
            continue;
        }

        emit(i, i + 1);
        ++i;
    }
    return out;
}

void Qwen4Tokenizer::bpe_encode_chunk(const std::string& byte_encoded, std::vector<int32_t>& out) const {
    if (byte_encoded.empty()) return;

    // Qwen4 uses ignore_merges = true (llama-vocab.cpp:740, 2588):
    // if the entire pre-tokenized piece exists in vocab, emit it directly without running merges!
    auto direct_it = piece_to_id_.find(byte_encoded);
    if (direct_it != piece_to_id_.end()) {
        out.push_back(direct_it->second);
        return;
    }

    struct Sym {
        int32_t prev;
        int32_t next;
        int32_t id;
        std::string text;
        bool alive;
    };

    std::vector<Sym> syms;
    size_t pos = 0;
    while (pos < byte_encoded.size()) {
        size_t s = pos;
        (void)utf8_decode(byte_encoded, pos);
        std::string ch = byte_encoded.substr(s, pos - s);
        int32_t id = piece_to_id(ch);
        int32_t idx = static_cast<int32_t>(syms.size());
        syms.push_back(Sym{idx - 1, idx + 1, id, std::move(ch), true});
    }
    if (syms.empty()) return;
    syms.back().next = -1;

    struct Bigram {
        int32_t rank;
        int32_t left;
        int32_t right;
        int32_t left_id;
        int32_t right_id;
        bool operator>(const Bigram& o) const {
            return (rank != o.rank) ? (rank > o.rank) : (left > o.left);
        }
    };

    std::priority_queue<Bigram, std::vector<Bigram>, std::greater<Bigram>> pq;
    auto push_pair = [&](int32_t l, int32_t r) {
        if (l < 0 || r < 0 || !syms[l].alive || !syms[r].alive) return;
        if (syms[l].id < 0 || syms[r].id < 0) return;
        uint64_t key = (static_cast<uint64_t>(static_cast<uint32_t>(syms[l].id)) << 32) |
                       static_cast<uint32_t>(syms[r].id);
        auto it = merge_ranks_.find(key);
        if (it != merge_ranks_.end()) {
            pq.push(Bigram{it->second, l, r, syms[l].id, syms[r].id});
        }
    };

    for (int32_t i = 0; i + 1 < static_cast<int32_t>(syms.size()); ++i) {
        push_pair(i, i + 1);
    }

    while (!pq.empty()) {
        Bigram top = pq.top();
        pq.pop();
        if (!syms[top.left].alive || !syms[top.right].alive ||
            syms[top.left].next != top.right ||
            syms[top.left].id != top.left_id || syms[top.right].id != top.right_id) {
            continue;
        }
        std::string merged = syms[top.left].text + syms[top.right].text;
        int32_t merged_id = piece_to_id(merged);
        if (merged_id < 0) continue;

        syms[top.left].text = std::move(merged);
        syms[top.left].id   = merged_id;
        syms[top.right].alive = false;
        int32_t rnext = syms[top.right].next;
        syms[top.left].next = rnext;
        if (rnext >= 0) syms[rnext].prev = top.left;

        push_pair(syms[top.left].prev, top.left);
        push_pair(top.left, rnext);
    }

    for (int32_t i = 0; i >= 0; i = syms[i].next) {
        if (syms[i].id >= 0) {
            out.push_back(syms[i].id);
        }
    }
}

void Qwen4Tokenizer::add_utf8_byte_fallback(const std::string& piece, std::vector<int32_t>& out) const {
    for (unsigned char b : piece) {
        int32_t id = piece_to_id(format_hex_byte_token(b, true));
        if (id < 0) id = piece_to_id(format_hex_byte_token(b, false));
        if (id >= 0) {
            out.push_back(id);
        } else if (unk_id_ >= 0 && unk_id_ < vocab_size()) {
            out.push_back(unk_id_);
        }
    }
}

void Qwen4Tokenizer::bpe_merge_pieces(std::vector<std::string>& pieces) const {
    const int32_t n = static_cast<int32_t>(pieces.size());
    if (n <= 1 || merge_ranks_.empty()) return;

    struct Sym {
        int32_t     prev;
        int32_t     next;
        int32_t     id;
        std::string text;
        bool        alive;
    };
    std::vector<Sym> syms;
    syms.reserve(static_cast<size_t>(n));
    for (int32_t i = 0; i < n; ++i) {
        const int32_t id = piece_to_id(pieces[static_cast<size_t>(i)]);
        syms.push_back(Sym{i - 1, (i + 1 < n) ? (i + 1) : -1, id, pieces[static_cast<size_t>(i)], true});
    }

    struct Bigram {
        int32_t rank;
        int32_t left;
        int32_t right;
        int32_t left_id;
        int32_t right_id;
        bool operator>(const Bigram& o) const {
            return (rank != o.rank) ? (rank > o.rank) : (left > o.left);
        }
    };

    std::priority_queue<Bigram, std::vector<Bigram>, std::greater<Bigram>> pq;
    auto push_pair = [&](int32_t l, int32_t r) {
        if (l < 0 || r < 0 || !syms[l].alive || !syms[r].alive) return;
        if (syms[l].id < 0 || syms[r].id < 0) return;
        uint64_t key = (static_cast<uint64_t>(static_cast<uint32_t>(syms[l].id)) << 32) |
                       static_cast<uint32_t>(syms[r].id);
        auto it = merge_ranks_.find(key);
        if (it != merge_ranks_.end()) {
            pq.push(Bigram{it->second, l, r, syms[l].id, syms[r].id});
        }
    };

    for (int32_t i = 0; i + 1 < n; ++i) {
        push_pair(i, i + 1);
    }

    while (!pq.empty()) {
        Bigram top = pq.top();
        pq.pop();
        if (!syms[top.left].alive || !syms[top.right].alive ||
            syms[top.left].next != top.right ||
            syms[top.left].id != top.left_id || syms[top.right].id != top.right_id) {
            continue;
        }
        std::string merged = syms[top.left].text + syms[top.right].text;
        const int32_t merged_id = piece_to_id(merged);
        if (merged_id < 0) continue;

        syms[top.left].text   = std::move(merged);
        syms[top.left].id     = merged_id;
        syms[top.right].alive = false;
        const int32_t rnext   = syms[top.right].next;
        syms[top.left].next   = rnext;
        if (rnext >= 0) syms[rnext].prev = top.left;

        push_pair(syms[top.left].prev, top.left);
        push_pair(top.left, rnext);
    }

    pieces.clear();
    for (int32_t i = 0; i >= 0; i = syms[i].next) {
        if (syms[i].alive) {
            pieces.push_back(std::move(syms[i].text));
        }
    }
}

void Qwen4Tokenizer::encode_sentencepiece_segment(const std::string& segment,
                                                  bool prepend_space_prefix,
                                                  std::vector<int32_t>& out) const {
    if (segment.empty()) return;

    std::string normalized = replace_ascii_space_with_sp(segment);
    if (prepend_space_prefix &&
        (normalized.size() < 3 ||
         static_cast<uint8_t>(normalized[0]) != 0xE2u ||
         static_cast<uint8_t>(normalized[1]) != 0x96u ||
         static_cast<uint8_t>(normalized[2]) != 0x81u)) {
        normalized = std::string(kSentencePieceSpace) + normalized;
    }

    if (merge_ranks_.empty()) {
        // Greedy longest-match fallback (matches BpeTokenizer.cs:1020-1050)
        std::vector<size_t> cp_starts;
        cp_starts.reserve(normalized.size() + 1);
        size_t p = 0;
        while (p < normalized.size()) {
            cp_starts.push_back(p);
            (void)utf8_decode(normalized, p);
        }
        cp_starts.push_back(normalized.size());

        size_t cp_idx = 0;
        const size_t n_cp = cp_starts.size() - 1;
        while (cp_idx < n_cp) {
            const size_t max_cp = std::min<size_t>(32, n_cp - cp_idx);
            bool matched = false;
            for (size_t len = max_cp; len >= 1; --len) {
                const size_t b0 = cp_starts[cp_idx];
                const size_t b1 = cp_starts[cp_idx + len];
                const std::string cand = normalized.substr(b0, b1 - b0);
                const int32_t id = piece_to_id(cand);
                if (id >= 0) {
                    out.push_back(id);
                    cp_idx += len;
                    matched = true;
                    break;
                }
            }
            if (!matched) {
                const size_t b0 = cp_starts[cp_idx];
                const size_t b1 = cp_starts[cp_idx + 1];
                add_utf8_byte_fallback(normalized.substr(b0, b1 - b0), out);
                cp_idx += 1;
            }
        }
        return;
    }

    std::vector<std::string> symbols;
    symbols.reserve(normalized.size());
    size_t pos = 0;
    while (pos < normalized.size()) {
        const size_t s = pos;
        (void)utf8_decode(normalized, pos);
        std::string cp_str = normalized.substr(s, pos - s);
        if (piece_to_id(cp_str) >= 0) {
            symbols.push_back(std::move(cp_str));
        } else {
            for (unsigned char b : cp_str) {
                std::string hex_u = format_hex_byte_token(b, true);
                if (piece_to_id(hex_u) >= 0) {
                    symbols.push_back(std::move(hex_u));
                } else {
                    std::string hex_l = format_hex_byte_token(b, false);
                    symbols.push_back(piece_to_id(hex_l) >= 0 ? std::move(hex_l) : std::move(hex_u));
                }
            }
        }
    }

    bpe_merge_pieces(symbols);

    for (const std::string& piece : symbols) {
        const int32_t id = piece_to_id(piece);
        if (id >= 0) {
            out.push_back(id);
        } else {
            add_utf8_byte_fallback(piece, out);
        }
    }
}

std::vector<int32_t> Qwen4Tokenizer::encode(const std::string& text, bool parse_special) const {
    return encode(text, parse_special, /*add_bos=*/false);
}

std::vector<int32_t> Qwen4Tokenizer::encode(const std::string& text, bool parse_special, bool add_bos) const {
    std::vector<int32_t> out;
    if (add_bos && bos_id_ >= 0) {
        out.push_back(bos_id_);
    }
    if (text.empty()) return out;

    const auto& codec = gpt2_codec();
    auto encode_plain = [&](const std::string& seg, bool is_first_seg) {
        if (seg.empty()) return;
        if (is_sentencepiece_) {
            encode_sentencepiece_segment(seg, is_first_seg && add_space_prefix_, out);
            return;
        }
        auto chunks = gpt4o_pre_
            ? pretokenize_gpt4o(seg)
            : (tekken_pre_ ? pretokenize_tekken(seg, tekken_num3_) : pretokenize_qwen(seg, llama3_num3_pre_ ? 3 : 1));
        for (const auto& c : chunks) {
            bpe_encode_chunk(codec.encode_bytes(c), out);
        }
    };

    if (!parse_special || special_tokens_.empty()) {
        encode_plain(text, true);
        if (add_bos && bos_id_ >= 0 && out.size() >= 2 && out[0] == bos_id_ && out[1] == bos_id_) {
            out.erase(out.begin());
        }
        return out;
    }

    size_t pos = 0;
    size_t plain_start = 0;
    while (pos < text.size()) {
        bool matched = false;
        if (special_first_byte_[static_cast<unsigned char>(text[pos])]) {
            for (const auto& [sp, id] : special_tokens_) {
                if (pos + sp.size() <= text.size() &&
                    text.compare(pos, sp.size(), sp) == 0) {
                    if (pos > plain_start) {
                        encode_plain(text.substr(plain_start, pos - plain_start), plain_start == 0);
                    }
                    out.push_back(id);
                    pos += sp.size();
                    plain_start = pos;
                    matched = true;
                    break;
                }
            }
        }
        if (!matched) ++pos;
    }
    if (plain_start < text.size()) {
        encode_plain(text.substr(plain_start), plain_start == 0);
    }
    if (add_bos && bos_id_ >= 0 && out.size() >= 2 && out[0] == bos_id_ && out[1] == bos_id_) {
        out.erase(out.begin());
    }
    return out;
}

std::string Qwen4Tokenizer::decode_token(int32_t id, bool skip_special) const {
    if (id < 0 || static_cast<size_t>(id) >= id_to_piece_.size()) return {};
    if (skip_special && is_special_token(id)) return {};
    if (is_special_token(id)) return id_to_piece_[id];
    if (is_sentencepiece_) {
        uint8_t raw_byte = 0;
        if (try_parse_byte_fallback_token(id_to_piece_[id], raw_byte)) {
            return std::string(1, static_cast<char>(raw_byte));
        }
        return replace_sp_space_with_ascii(id_to_piece_[id]);
    }
    return gpt2_codec().decode_bytes(id_to_piece_[id]);
}

std::string Qwen4Tokenizer::decode(const std::vector<int32_t>& ids, bool skip_special) const {
    return decode(ids.data(), ids.size(), skip_special);
}

std::string Qwen4Tokenizer::decode(const int32_t* ids, size_t count, bool skip_special) const {
    std::string out;
    out.reserve(count * 4);
    for (size_t i = 0; i < count; ++i) {
        out += decode_token(ids[i], skip_special);
    }
    return out;
}

std::string Qwen4Tokenizer::apply_chat_template(const std::vector<ChatMessage>& messages,
                                                bool add_generation_prompt,
                                                bool enable_thinking,
                                                const std::string& tools_json) const {
    if (is_gemma_ || has_gemma4_turns_) {
        if (has_gemma4_turns_) {
            std::ostringstream oss;
            if (bos_id_ >= 0 && bos_id_ < vocab_size()) {
                oss << id_to_piece_[static_cast<size_t>(bos_id_)];
            } else {
                oss << "<bos>";
            }
            const bool has_think_tag = piece_to_id("<|think|>") >= 0;
            const bool use_pipe_tool = (piece_to_id("<|tool>") >= 0 || piece_to_id("<|declaration>") < 0);
            const bool use_pipe_resp = (piece_to_id("<|tool_response>") >= 0 || piece_to_id("<|response>") < 0);
            const std::string open_decl  = use_pipe_tool ? "<|tool>declaration:" : "<|declaration>";
            const std::string close_decl = use_pipe_tool ? "<tool|>" : "<declaration|>";
            const std::string open_resp  = use_pipe_resp ? "<|tool_response>response:" : "<|response>response:";
            const std::string close_resp = use_pipe_resp ? "<tool_response|>" : "<response|>";
            bool emitted_system = false;
            for (const auto& m : messages) {
                if (m.role == "system" && !emitted_system) {
                    emitted_system = true;
                    oss << "<|turn>system\n";
                    if (enable_thinking && has_think_tag &&
                        m.content.compare(0, 9, "<|think|>") != 0) {
                        oss << "<|think|>\n";
                    }
                    oss << m.content;
                    if (!tools_json.empty()) {
                        oss << "\n\n" << open_decl << tools_json << close_decl;
                    }
                    oss << "<turn|>\n";
                } else {
                    if (enable_thinking && has_think_tag && !emitted_system) {
                        emitted_system = true;
                        oss << "<|turn>system\n<|think|>\n";
                        if (!tools_json.empty()) {
                            oss << open_decl << tools_json << close_decl;
                        }
                        oss << "<turn|>\n";
                    } else if (!tools_json.empty() && !emitted_system) {
                        emitted_system = true;
                        oss << "<|turn>system\n" << open_decl << tools_json << close_decl << "<turn|>\n";
                    }
                    std::string role = m.role;
                    if (role == "assistant") role = "model";
                    else if (role == "tool") role = "user";
                    oss << "<|turn>" << role << "\n";
                    if (m.role == "tool") {
                        if (m.content.compare(0, 15, "<|tool_response>") == 0 ||
                            m.content.compare(0, 11, "<|response>") == 0) {
                            oss << m.content;
                        } else {
                            oss << open_resp << m.content << close_resp;
                        }
                    } else {
                        oss << m.content;
                    }
                    oss << "<turn|>\n";
                }
            }
            if (!emitted_system && ((enable_thinking && has_think_tag) || !tools_json.empty())) {
                oss << "<|turn>system\n";
                if (enable_thinking && has_think_tag) oss << "<|think|>\n";
                if (!tools_json.empty()) oss << open_decl << tools_json << close_decl;
                oss << "<turn|>\n";
            }
            if (add_generation_prompt) {
                oss << "<|turn>model\n";
                // Match official Gemma 4 chat_template: when enable_thinking == false, omit
                // `<|think|>` and end cleanly on `<|turn>model\n` (do NOT inject a synthetic
                // `<|channel>thought\n<channel|>`, which causes Gemma 4 E4B to leak thought chains).
                if (enable_thinking && piece_to_id("<|channel>") >= 0) {
                    oss << "<|channel>thought\n";
                }
            }
            return oss.str();
        }
        // Gemma 2 / 3 <start_of_turn> fallback
        std::ostringstream oss;
        if (bos_id_ >= 0 && bos_id_ < vocab_size()) {
            oss << id_to_piece_[static_cast<size_t>(bos_id_)];
        } else {
            oss << "<bos>";
        }
        for (const auto& m : messages) {
            std::string role = (m.role == "assistant") ? "model" : m.role;
            oss << "<start_of_turn>" << role << "\n" << m.content << "<end_of_turn>\n";
        }
        if (add_generation_prompt) {
            oss << "<start_of_turn>model\n";
        }
        return oss.str();
    }

    if (is_muse_glimmer_) {
        std::ostringstream oss;
        if (bos_id_ >= 0 && bos_id_ < vocab_size()) {
            oss << id_to_piece_[static_cast<size_t>(bos_id_)];
        }
        bool has_sys = (!messages.empty() && messages[0].role == "system");
        if (has_sys) {
            oss << "<|start|>system<|message|>" << messages[0].content << "<|eot|>";
        }
        const size_t s0 = has_sys ? 1 : 0;
        for (size_t i = s0; i < messages.size(); ++i) {
            const auto& m = messages[i];
            if (m.role == "user") {
                oss << "<|start|>user<|message|>" << m.content << "<|eot|>";
            } else if (m.role == "assistant") {
                oss << "<|start|>assistant to=user<|message|>" << m.content << "<|eot|>";
            } else if (m.role == "tool") {
                oss << "<|start|>tool<|message|>" << m.content << "<|eot|>";
            } else {
                oss << "<|start|>" << m.role << "<|message|>" << m.content << "<|eot|>";
            }
        }
        if (add_generation_prompt) {
            oss << "<|start|>assistant";
            if (!enable_thinking) {
                oss << " to=user<|message|>";
            }
        }
        return oss.str();
    }

    if (is_mistral3_) {
        std::ostringstream oss;
        oss << "<s>";
        bool first_user = true;
        for (size_t i = 0; i < messages.size(); ++i) {
            const auto& m = messages[i];
            if (m.role == "system") {
                oss << "[SYSTEM_PROMPT]" << m.content << "[/SYSTEM_PROMPT]";
            } else if (m.role == "user") {
                if (first_user) {
                    first_user = false;
                    if (!tools_json.empty()) {
                        oss << "[AVAILABLE_TOOLS]" << tools_json << "[/AVAILABLE_TOOLS]";
                    }
                }
                oss << "[INST]" << m.content << "[/INST]";
            } else if (m.role == "assistant") {
                oss << m.content << "</s>";
            } else if (m.role == "tool") {
                oss << "[TOOL_RESULTS]" << m.content << "[/TOOL_RESULTS]";
            }
        }
        return oss.str();
    }

    if (is_llama3_) {
        std::ostringstream oss;
        oss << "<|begin_of_text|>";
        for (const auto& m : messages) {
            oss << "<|start_header_id|>" << m.role << "<|end_header_id|>\n\n" << m.content << "<|eot_id|>";
        }
        if (add_generation_prompt) {
            oss << "<|start_header_id|>assistant<|end_header_id|>\n\n";
        }
        return oss.str();
    }

    if (is_nemochonk_) {
        std::ostringstream oss;
        oss << "<s>";
        bool first_user = true;
        for (size_t i = 0; i < messages.size(); ++i) {
            const auto& m = messages[i];
            if (m.role == "system") {
                oss << "[SYSTEM_PROMPT]" << m.content << "[/SYSTEM_PROMPT]";
            } else if (m.role == "user") {
                if (first_user) {
                    first_user = false;
                    if (!tools_json.empty()) {
                        oss << "[AVAILABLE_TOOLS]" << tools_json << "[/AVAILABLE_TOOLS]";
                    }
                    oss << "[MODEL_SETTINGS]{\"reasoning_effort\":\"high\"}[/MODEL_SETTINGS]";
                }
                oss << "[INST]" << m.content << "[/INST]";
            } else if (m.role == "assistant") {
                oss << m.content << "</s>";
            } else if (m.role == "tool") {
                oss << "[TOOL_RESULTS]" << m.content << "[/TOOL_RESULTS]";
            }
        }
        if (add_generation_prompt && !enable_thinking) {
            oss << "[THINK][/THINK]";
        }
        return oss.str();
    }

    std::ostringstream oss;
    bool has_system = (!messages.empty() && messages[0].role == "system");

    if (!tools_json.empty()) {
        oss << "<|im_start|>system\n";
        if (has_system) {
            oss << messages[0].content << "\n\n";
        }
        oss << "# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
            << "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n"
            << tools_json << "\n</tools>\n\n"
            << "For each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:\n"
            << "<tool_call>\n{\"name\": <function-name>, \"arguments\": <args-json-object>}\n</tool_call><|im_end|>\n";
    } else if (has_system) {
        oss << "<|im_start|>system\n" << messages[0].content << "<|im_end|>\n";
    }

    const size_t start_idx = has_system ? 1 : 0;
    for (size_t i = start_idx; i < messages.size(); ++i) {
        const auto& m = messages[i];
        if (m.role == "tool") {
            oss << "<|im_start|>user\n<tool_response>\n" << m.content << "\n</tool_response><|im_end|>\n";
        } else {
            oss << "<|im_start|>" << m.role << "\n" << m.content << "<|im_end|>\n";
        }
    }

    if (add_generation_prompt) {
        oss << "<|im_start|>assistant\n";
        const bool has_think_tokens = (!is_qwen2_ && !is_muse_glimmer_ && think_start_id_ >= 0 && think_end_id_ >= 0);
        if (is_olmo2_) {
            if (enable_thinking) {
                oss << "<think>\n";
            } else if (think_start_id_ >= 0 && think_end_id_ >= 0) {
                oss << "<think>\n</think>\n";
            }
        } else if (!enable_thinking && has_think_tokens) {
            oss << "<think>\n\n</think>\n\n";
        }
    }
    return oss.str();
}

} // namespace strix
