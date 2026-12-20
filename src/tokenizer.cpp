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
    std::memset(special_first_byte_, 0, sizeof(special_first_byte_));

    for (size_t i = 0; i < id_to_piece_.size(); ++i) {
        const auto id = static_cast<int32_t>(i);
        piece_to_id_[id_to_piece_[i]] = id;
        // GGUF token_type: 3 = CONTROL, 4 = USER_DEFINED (special tokens)
        if ((token_types_[i] == 3 || token_types_[i] == 4) && !id_to_piece_[i].empty()) {
            special_tokens_.emplace_back(id_to_piece_[i], id);
            special_first_byte_[static_cast<unsigned char>(id_to_piece_[i][0])] = true;
        }
    }
    // Sort special tokens longest-first for greedy matching
    std::sort(special_tokens_.begin(), special_tokens_.end(),
              [](const auto& a, const auto& b) { return a.first.size() > b.first.size(); });

    const std::string arch_str = archive.get_str("general.architecture", "");
    const std::string pre_str  = archive.get_str("tokenizer.ggml.pre", "");
    is_nemochonk_ = (arch_str == "nemochonk");
    tekken_num3_  = (pre_str == "tekken-num3");
    tekken_pre_   = tekken_num3_ || (pre_str == "tekken") || (pre_str == "pixtral") || is_nemochonk_;

    bos_id_ = archive.get_i32("tokenizer.ggml.bos_token_id", is_nemochonk_ ? 1 : -1);
    eos_id_ = archive.get_i32("tokenizer.ggml.eos_token_id", is_nemochonk_ ? 2 : 248046);
    pad_id_ = archive.get_i32("tokenizer.ggml.padding_token_id", is_nemochonk_ ? 11 : 248044);
    im_start_id_    = piece_to_id("<|im_start|>");
    im_end_id_      = piece_to_id("<|im_end|>");
    think_start_id_ = piece_to_id(is_nemochonk_ ? "[THINK]" : "<think>");
    think_end_id_   = piece_to_id(is_nemochonk_ ? "[/THINK]" : "</think>");
    if (think_start_id_ < 0) think_start_id_ = piece_to_id("[THINK]");
    if (think_end_id_ < 0)   think_end_id_   = piece_to_id("[/THINK]");
    if (is_nemochonk_ && im_start_id_ < 0) im_start_id_ = piece_to_id("[INST]");
    if (im_end_id_ < 0) im_end_id_ = eos_id_;

    // Load BPE merge ranks
    auto merges = archive.get_str_arr("tokenizer.ggml.merges");
    merge_ranks_.clear();
    merge_ranks_.reserve(merges.size() * 2);
    for (size_t rank = 0; rank < merges.size(); ++rank) {
        const std::string& m = merges[rank];
        size_t sp = m.find(' ');
        if (sp == std::string::npos) continue;
        auto it_a = piece_to_id_.find(m.substr(0, sp));
        auto it_b = piece_to_id_.find(m.substr(sp + 1));
        if (it_a != piece_to_id_.end() && it_b != piece_to_id_.end()) {
            uint64_t key = (static_cast<uint64_t>(static_cast<uint32_t>(it_a->second)) << 32) |
                           static_cast<uint32_t>(it_b->second);
            merge_ranks_[key] = static_cast<int32_t>(rank);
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
    return token_types_[id] == 3 || token_types_[id] == 4;
}

bool Qwen4Tokenizer::is_stop_token(int32_t id) const {
    return id == eos_id_ || id == im_end_id_ || id == pad_id_;
}

// Exact Qwen3.5 / Qwen4 pre-tokenizer regex:
// (?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
std::vector<std::string> Qwen4Tokenizer::pretokenize_qwen(const std::string& text) const {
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

        // 3. \p{N} (single digit!)
        if (is_cp_number(cps[i])) {
            emit(i, i + 1);
            ++i;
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

std::vector<int32_t> Qwen4Tokenizer::encode(const std::string& text, bool parse_special) const {
    std::vector<int32_t> out;
    if (text.empty()) return out;

    const auto& codec = gpt2_codec();
    auto encode_plain = [&](const std::string& seg) {
        if (seg.empty()) return;
        auto chunks = tekken_pre_ ? pretokenize_tekken(seg, tekken_num3_) : pretokenize_qwen(seg);
        for (const auto& c : chunks) {
            bpe_encode_chunk(codec.encode_bytes(c), out);
        }
    };

    if (!parse_special || special_tokens_.empty()) {
        encode_plain(text);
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
                        encode_plain(text.substr(plain_start, pos - plain_start));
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
        encode_plain(text.substr(plain_start));
    }
    return out;
}

std::string Qwen4Tokenizer::decode_token(int32_t id, bool skip_special) const {
    if (id < 0 || static_cast<size_t>(id) >= id_to_piece_.size()) return {};
    if (skip_special && is_special_token(id)) return {};
    if (is_special_token(id)) return id_to_piece_[id];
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
        if (!enable_thinking) {
            oss << "<think>\n\n</think>\n\n";
        }
    }
    return oss.str();
}

} // namespace strix
