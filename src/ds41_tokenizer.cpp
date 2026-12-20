#include "strix/ds41_tokenizer.h"

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <sstream>

namespace strix::ds41 {

namespace {

void append_utf8(uint32_t cp, std::string& out) {
    if (cp <= 0x7Fu) {
        out.push_back(static_cast<char>(cp));
    } else if (cp <= 0x7FFu) {
        out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else if (cp <= 0xFFFFu) {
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

uint32_t next_utf8_cp(const std::string& s, size_t& pos) noexcept {
    if (pos >= s.size()) return 0u;
    const uint8_t c0 = static_cast<uint8_t>(s[pos]);
    if (c0 < 0x80u) {
        ++pos;
        return c0;
    }
    if ((c0 & 0xE0u) == 0xC0u && pos + 1u < s.size()) {
        const uint32_t cp = ((c0 & 0x1Fu) << 6) | (static_cast<uint8_t>(s[pos + 1u]) & 0x3Fu);
        pos += 2u;
        return cp;
    }
    if ((c0 & 0xF0u) == 0xE0u && pos + 2u < s.size()) {
        const uint32_t cp = ((c0 & 0x0Fu) << 12) |
                            ((static_cast<uint8_t>(s[pos + 1u]) & 0x3Fu) << 6) |
                            (static_cast<uint8_t>(s[pos + 2u]) & 0x3Fu);
        pos += 3u;
        return cp;
    }
    if ((c0 & 0xF8u) == 0xF0u && pos + 3u < s.size()) {
        const uint32_t cp = ((c0 & 0x07u) << 18) |
                            ((static_cast<uint8_t>(s[pos + 1u]) & 0x3Fu) << 12) |
                            ((static_cast<uint8_t>(s[pos + 2u]) & 0x3Fu) << 6) |
                            (static_cast<uint8_t>(s[pos + 3u]) & 0x3Fu);
        pos += 4u;
        return cp;
    }
    ++pos;
    return c0;
}

class JsonCursor {
public:
    JsonCursor(const char* d, size_t n) : d_(d), n_(n), p_(0u) {}

    void skip_ws() noexcept {
        while (p_ < n_ && (d_[p_] == ' ' || d_[p_] == '\t' || d_[p_] == '\r' || d_[p_] == '\n')) ++p_;
    }

    char peek() noexcept {
        skip_ws();
        return (p_ < n_) ? d_[p_] : '\0';
    }

    bool consume(char ch) noexcept {
        skip_ws();
        if (p_ < n_ && d_[p_] == ch) {
            ++p_;
            return true;
        }
        return false;
    }

    bool parse_string(std::string& out) {
        skip_ws();
        if (p_ >= n_ || d_[p_] != '"') return false;
        ++p_;
        out.clear();
        while (p_ < n_) {
            const char c = d_[p_++];
            if (c == '"') return true;
            if (c != '\\') {
                out.push_back(c);
                continue;
            }
            if (p_ >= n_) return false;
            const char e = d_[p_++];
            switch (e) {
                case '"': out.push_back('"'); break;
                case '\\': out.push_back('\\'); break;
                case '/': out.push_back('/'); break;
                case 'b': out.push_back('\b'); break;
                case 'f': out.push_back('\f'); break;
                case 'n': out.push_back('\n'); break;
                case 'r': out.push_back('\r'); break;
                case 't': out.push_back('\t'); break;
                case 'u': {
                    if (p_ + 4u > n_) return false;
                    uint32_t cp = 0u;
                    for (int k = 0; k < 4; ++k) {
                        const char h = d_[p_++];
                        cp <<= 4;
                        if (h >= '0' && h <= '9') cp |= static_cast<uint32_t>(h - '0');
                        else if (h >= 'a' && h <= 'f') cp |= static_cast<uint32_t>(h - 'a' + 10);
                        else if (h >= 'A' && h <= 'F') cp |= static_cast<uint32_t>(h - 'A' + 10);
                        else return false;
                    }
                    if (cp >= 0xD800u && cp <= 0xDBFFu && p_ + 6u <= n_ && d_[p_] == '\\' && d_[p_ + 1u] == 'u') {
                        uint32_t lo = 0u;
                        for (int k = 0; k < 4; ++k) {
                            const char h = d_[p_ + 2u + k];
                            lo <<= 4;
                            if (h >= '0' && h <= '9') lo |= static_cast<uint32_t>(h - '0');
                            else if (h >= 'a' && h <= 'f') lo |= static_cast<uint32_t>(h - 'a' + 10);
                            else if (h >= 'A' && h <= 'F') lo |= static_cast<uint32_t>(h - 'A' + 10);
                        }
                        if (lo >= 0xDC00u && lo <= 0xDFFFu) {
                            cp = 0x10000u + (((cp - 0xD800u) << 10) | (lo - 0xDC00u));
                            p_ += 6u;
                        }
                    }
                    append_utf8(cp, out);
                    break;
                }
                default: out.push_back(e); break;
            }
        }
        return false;
    }

    bool parse_uint(uint32_t& out) {
        skip_ws();
        if (p_ >= n_ || d_[p_] < '0' || d_[p_] > '9') return false;
        uint64_t val = 0u;
        while (p_ < n_ && d_[p_] >= '0' && d_[p_] <= '9') {
            val = val * 10u + static_cast<uint64_t>(d_[p_++] - '0');
        }
        out = static_cast<uint32_t>(val);
        return true;
    }

    bool parse_bool(bool& out) {
        skip_ws();
        if (p_ + 4u <= n_ && std::memcmp(d_ + p_, "true", 4) == 0) {
            out = true;
            p_ += 4u;
            return true;
        }
        if (p_ + 5u <= n_ && std::memcmp(d_ + p_, "false", 5) == 0) {
            out = false;
            p_ += 5u;
            return true;
        }
        return false;
    }

    bool skip_value() {
        const char ch = peek();
        if (ch == '\0') return false;
        if (ch == '"') {
            std::string dummy;
            return parse_string(dummy);
        }
        if (ch == '{' || ch == '[') {
            const char open = d_[p_++];
            const char close = (open == '{') ? '}' : ']';
            int depth = 1;
            while (p_ < n_ && depth > 0) {
                const char c = d_[p_++];
                if (c == '"') {
                    while (p_ < n_) {
                        const char sc = d_[p_++];
                        if (sc == '\\') {
                            if (p_ < n_) ++p_;
                        } else if (sc == '"') {
                            break;
                        }
                    }
                } else if (c == open) {
                    ++depth;
                } else if (c == close) {
                    --depth;
                }
            }
            return depth == 0;
        }
        while (p_ < n_ && d_[p_] != ',' && d_[p_] != '}' && d_[p_] != ']' &&
               d_[p_] != ' ' && d_[p_] != '\t' && d_[p_] != '\r' && d_[p_] != '\n') {
            ++p_;
        }
        return true;
    }

private:
    const char* d_;
    size_t n_;
    size_t p_;
};

bool is_ascii_letter(uint8_t c) noexcept {
    return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z');
}

bool is_ascii_digit(uint8_t c) noexcept {
    return (c >= '0' && c <= '9');
}

bool is_cjk_cp(uint32_t cp) noexcept {
    return (cp >= 0x4E00u && cp <= 0x9FA5u) ||
           (cp >= 0x3040u && cp <= 0x309Fu) ||
           (cp >= 0x30A0u && cp <= 0x30FFu);
}

std::string json_esc_str(const std::string& in) {
    std::string out;
    out.reserve(in.size() + 8u);
    for (uint8_t c : in) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20u) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", c);
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(c));
                }
                break;
        }
    }
    return out;
}

std::string trim_copy(const std::string& s) {
    size_t b = 0u;
    while (b < s.size() && std::isspace(static_cast<unsigned char>(s[b]))) ++b;
    size_t e = s.size();
    while (e > b && std::isspace(static_cast<unsigned char>(s[e - 1u]))) --e;
    return s.substr(b, e - b);
}

// Extract flat JSON object key->(value_text, is_string) pairs from tool arguments_json.
std::vector<std::tuple<std::string, std::string, bool>> parse_flat_json_args(const std::string& args_json) {
    std::vector<std::tuple<std::string, std::string, bool>> out;
    size_t p = 0u;
    const size_t n = args_json.size();
    auto skip_ws = [&]() {
        while (p < n && std::isspace(static_cast<unsigned char>(args_json[p]))) ++p;
    };
    auto read_jstr = [&](std::string& dst) -> bool {
        skip_ws();
        if (p >= n || args_json[p] != '"') return false;
        JsonCursor sc(args_json.data() + p, n - p);
        if (!sc.parse_string(dst)) return false;
        ++p;
        while (p < n) {
            if (args_json[p] == '"') { ++p; return true; }
            if (args_json[p] == '\\' && p + 1u < n) p += 2u;
            else ++p;
        }
        return false;
    };
    skip_ws();
    if (p >= n || args_json[p] != '{') {
        if (!args_json.empty()) out.emplace_back("arguments", args_json, true);
        return out;
    }
    ++p;
    while (p < n) {
        skip_ws();
        if (p < n && args_json[p] == '}') break;
        std::string key;
        if (!read_jstr(key)) break;
        skip_ws();
        if (p >= n || args_json[p] != ':') break;
        ++p;
        skip_ws();
        if (p >= n) break;
        if (args_json[p] == '"') {
            std::string val;
            if (!read_jstr(val)) break;
            out.emplace_back(std::move(key), std::move(val), true);
        } else {
            const size_t v_beg = p;
            if (args_json[p] == '{' || args_json[p] == '[') {
                const char open = args_json[p++];
                const char close = (open == '{') ? '}' : ']';
                int depth = 1;
                while (p < n && depth > 0) {
                    if (args_json[p] == '"') {
                        std::string dummy;
                        if (!read_jstr(dummy)) break;
                    } else if (args_json[p] == open) { ++depth; ++p; }
                    else if (args_json[p] == close) { --depth; ++p; }
                    else ++p;
                }
            } else {
                while (p < n && args_json[p] != ',' && args_json[p] != '}' &&
                       !std::isspace(static_cast<unsigned char>(args_json[p]))) {
                    ++p;
                }
            }
            out.emplace_back(std::move(key), args_json.substr(v_beg, p - v_beg), false);
        }
        skip_ws();
        if (p < n && args_json[p] == ',') ++p;
    }
    return out;
}

} // namespace

int resolve_reasoning_effort(const std::string& raw, int default_val) noexcept {
    std::string lo = trim_copy(raw);
    for (char& ch : lo) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    if (lo == "low") return 50;
    if (lo == "high") return 75;
    if (lo == "max") return 100;
    if (!lo.empty()) {
        bool all_digits = true;
        for (char ch : lo) {
            if (ch < '0' || ch > '9') { all_digits = false; break; }
        }
        if (all_digits) {
            const int v = std::atoi(lo.c_str());
            return std::max(1, std::min(100, v));
        }
    }
    return std::max(1, std::min(100, default_val));
}

void Ds41Tokenizer::build_byte_tables() {
    bool is_direct[256]{};
    for (int b = 33; b <= 126; ++b) is_direct[b] = true;
    for (int b = 161; b <= 172; ++b) is_direct[b] = true;
    for (int b = 174; b <= 255; ++b) is_direct[b] = true;

    cp_to_byte_.clear();
    uint32_t extra = 0u;
    for (uint32_t b = 0u; b < 256u; ++b) {
        const uint32_t cp = is_direct[b] ? b : (256u + extra++);
        byte_to_utf8_[b].clear();
        append_utf8(cp, byte_to_utf8_[b]);
        cp_to_byte_[cp] = static_cast<uint8_t>(b);
    }
}

bool Ds41Tokenizer::init_from_file(const std::string& tokenizer_json_path, std::string* err) {
    std::ifstream ifs(tokenizer_json_path, std::ios::binary | std::ios::ate);
    if (!ifs) {
        if (err) *err = "Failed to open tokenizer.json: " + tokenizer_json_path;
        return false;
    }
    const auto sz = static_cast<size_t>(ifs.tellg());
    ifs.seekg(0);
    std::string buf(sz, '\0');
    if (!ifs.read(buf.data(), static_cast<std::streamsize>(sz))) {
        if (err) *err = "Failed to read tokenizer.json: " + tokenizer_json_path;
        return false;
    }
    return init_from_memory(buf.data(), buf.size(), err);
}

bool Ds41Tokenizer::init_from_memory(const char* data, size_t size, std::string* err) {
    build_byte_tables();
    id_to_piece_.clear();
    piece_to_id_.clear();
    merge_ranks_.clear();
    added_tokens_.clear();
    special_ids_.clear();
    added_id_set_.clear();
    system_id_ = kInvalidTok;
    user_id_ = kInvalidTok;
    assistant_id_ = kInvalidTok;
    think_start_id_ = kInvalidTok;
    think_end_id_ = kInvalidTok;
    dsml_id_ = kInvalidTok;

    JsonCursor cur(data, size);
    if (!cur.consume('{')) {
        if (err) *err = "Invalid tokenizer JSON root";
        return false;
    }

    std::vector<std::pair<std::string, uint32_t>> vocab_entries;
    std::vector<std::pair<std::string, std::string>> merge_pairs;
    struct AddedRec {
        uint32_t id = 0u;
        std::string content;
        bool special = false;
    };
    std::vector<AddedRec> added_recs;

    std::string key;
    while (cur.peek() != '}' && cur.peek() != '\0') {
        if (!cur.parse_string(key) || !cur.consume(':')) {
            if (err) *err = "Malformed tokenizer root key";
            return false;
        }
        if (key == "added_tokens") {
            if (!cur.consume('[')) {
                if (err) *err = "Expected array for added_tokens";
                return false;
            }
            while (cur.peek() != ']' && cur.peek() != '\0') {
                if (!cur.consume('{')) {
                    if (err) *err = "Malformed added_tokens entry";
                    return false;
                }
                AddedRec rec;
                std::string ak;
                while (cur.peek() != '}' && cur.peek() != '\0') {
                    if (!cur.parse_string(ak) || !cur.consume(':')) {
                        if (err) *err = "Malformed added_tokens field";
                        return false;
                    }
                    if (ak == "id") {
                        if (!cur.parse_uint(rec.id)) return false;
                    } else if (ak == "content") {
                        if (!cur.parse_string(rec.content)) return false;
                    } else if (ak == "special") {
                        if (!cur.parse_bool(rec.special)) return false;
                    } else {
                        if (!cur.skip_value()) return false;
                    }
                    cur.consume(',');
                }
                if (!cur.consume('}')) return false;
                if (!rec.content.empty()) added_recs.push_back(std::move(rec));
                cur.consume(',');
            }
            if (!cur.consume(']')) return false;
        } else if (key == "model") {
            if (!cur.consume('{')) {
                if (err) *err = "Expected object for model";
                return false;
            }
            std::string mk;
            while (cur.peek() != '}' && cur.peek() != '\0') {
                if (!cur.parse_string(mk) || !cur.consume(':')) {
                    if (err) *err = "Malformed model key";
                    return false;
                }
                if (mk == "vocab") {
                    if (!cur.consume('{')) {
                        if (err) *err = "Expected object for model.vocab";
                        return false;
                    }
                    std::string tok;
                    uint32_t tid = 0u;
                    vocab_entries.reserve(131072u);
                    while (cur.peek() != '}' && cur.peek() != '\0') {
                        if (!cur.parse_string(tok) || !cur.consume(':') || !cur.parse_uint(tid)) {
                            if (err) *err = "Malformed model.vocab entry";
                            return false;
                        }
                        vocab_entries.emplace_back(std::move(tok), tid);
                        cur.consume(',');
                    }
                    if (!cur.consume('}')) return false;
                } else if (mk == "merges") {
                    if (!cur.consume('[')) {
                        if (err) *err = "Expected array for model.merges";
                        return false;
                    }
                    merge_pairs.reserve(131072u);
                    std::string ms, p0, p1;
                    while (cur.peek() != ']' && cur.peek() != '\0') {
                        if (cur.peek() == '[') {
                            cur.consume('[');
                            if (!cur.parse_string(p0) || !cur.consume(',') || !cur.parse_string(p1) || !cur.consume(']')) {
                                if (err) *err = "Malformed array merge entry";
                                return false;
                            }
                            merge_pairs.emplace_back(std::move(p0), std::move(p1));
                        } else {
                            if (!cur.parse_string(ms)) {
                                if (err) *err = "Malformed string merge entry";
                                return false;
                            }
                            const size_t sp = ms.find(' ');
                            if (sp != std::string::npos) {
                                merge_pairs.emplace_back(ms.substr(0, sp), ms.substr(sp + 1u));
                            }
                        }
                        cur.consume(',');
                    }
                    if (!cur.consume(']')) return false;
                } else {
                    if (!cur.skip_value()) return false;
                }
                cur.consume(',');
            }
            if (!cur.consume('}')) return false;
        } else {
            if (!cur.skip_value()) return false;
        }
        cur.consume(',');
    }

    uint32_t max_id = 0u;
    for (const auto& kv : vocab_entries) max_id = std::max(max_id, kv.second);
    for (const auto& rec : added_recs) max_id = std::max(max_id, rec.id);
    if (vocab_entries.empty()) {
        if (err) *err = "Empty model.vocab in tokenizer";
        return false;
    }
    constexpr uint32_t kMaxTokenizerId = (1u << 22);
    if (max_id >= kMaxTokenizerId) {
        if (err) *err = "Tokenizer token id exceeds maximum bound";
        return false;
    }

    id_to_piece_.assign(static_cast<size_t>(max_id) + 1u, "");
    piece_to_id_.reserve(id_to_piece_.size() * 2u);
    for (const auto& kv : vocab_entries) {
        id_to_piece_[kv.second] = kv.first;
        piece_to_id_[kv.first] = kv.second;
    }
    for (const auto& rec : added_recs) {
        id_to_piece_[rec.id] = rec.content;
        piece_to_id_[rec.content] = rec.id;
        added_tokens_.emplace_back(rec.content, rec.id);
        added_id_set_.insert(rec.id);
        if (rec.special) special_ids_.insert(rec.id);
        if (rec.content == "<｜begin▁of▁sentence｜>" || rec.content == "<|begin_of_sentence|>") {
            bos_id_ = rec.id;
        } else if (rec.content == "<｜end▁of▁sentence｜>" || rec.content == "<|end_of_sentence|>") {
            eos_id_ = rec.id;
        } else if (rec.content == "<｜▁pad▁｜>" || rec.content == "<|pad|>") {
            pad_id_ = rec.id;
        } else if (rec.content == "<｜System｜>") {
            system_id_ = rec.id;
        } else if (rec.content == "<｜User｜>") {
            user_id_ = rec.id;
        } else if (rec.content == "<｜Assistant｜>") {
            assistant_id_ = rec.id;
        } else if (rec.content == "<think>") {
            think_start_id_ = rec.id;
        } else if (rec.content == "</think>") {
            think_end_id_ = rec.id;
        } else if (rec.content == "｜DSML｜") {
            dsml_id_ = rec.id;
        }
    }
    std::sort(added_tokens_.begin(), added_tokens_.end(),
              [](const auto& a, const auto& b) { return a.first.size() > b.first.size(); });
    std::memset(added_first_, 0, sizeof(added_first_));
    for (const auto& sp : added_tokens_) {
        if (!sp.first.empty()) added_first_[static_cast<uint8_t>(sp.first[0])] = true;
    }

    merge_ranks_.reserve(merge_pairs.size() * 2u);
    for (uint32_t r = 0u; r < static_cast<uint32_t>(merge_pairs.size()); ++r) {
        const auto ita = piece_to_id_.find(merge_pairs[r].first);
        const auto itb = piece_to_id_.find(merge_pairs[r].second);
        if (ita != piece_to_id_.end() && itb != piece_to_id_.end()) {
            const uint64_t key64 = (static_cast<uint64_t>(ita->second) << 32) | static_cast<uint64_t>(itb->second);
            merge_ranks_.emplace(key64, r);
        }
    }
    return true;
}

std::vector<std::string> Ds41Tokenizer::pretokenize(const std::string& text) const {
    std::vector<std::string> chunks;
    size_t i = 0u;
    const size_t n = text.size();
    while (i < n) {
        const uint8_t c = static_cast<uint8_t>(text[i]);
        // Newline sequences
        if (c == '\r' || c == '\n') {
            size_t j = i;
            if (text[j] == '\r' && j + 1u < n && text[j + 1u] == '\n') j += 2u;
            else ++j;
            chunks.push_back(text.substr(i, j - i));
            i = j;
            continue;
        }
        // Digits in groups of up to 3 (\p{N}{1,3})
        if (is_ascii_digit(c)) {
            size_t j = i;
            while (j < n && (j - i) < 3u && is_ascii_digit(static_cast<uint8_t>(text[j]))) ++j;
            chunks.push_back(text.substr(i, j - i));
            i = j;
            continue;
        }
        // CJK run
        size_t tmp_pos = i;
        const uint32_t cp0 = next_utf8_cp(text, tmp_pos);
        if (is_cjk_cp(cp0)) {
            size_t j = tmp_pos;
            while (j < n) {
                size_t p2 = j;
                const uint32_t cp = next_utf8_cp(text, p2);
                if (!is_cjk_cp(cp)) break;
                j = p2;
            }
            chunks.push_back(text.substr(i, j - i));
            i = j;
            continue;
        }
        // Optional single leading space + ASCII word
        if (c == ' ' && i + 1u < n && is_ascii_letter(static_cast<uint8_t>(text[i + 1u]))) {
            size_t j = i + 1u;
            while (j < n && is_ascii_letter(static_cast<uint8_t>(text[j]))) ++j;
            chunks.push_back(text.substr(i, j - i));
            i = j;
            continue;
        }
        if (is_ascii_letter(c)) {
            size_t j = i;
            while (j < n && is_ascii_letter(static_cast<uint8_t>(text[j]))) ++j;
            chunks.push_back(text.substr(i, j - i));
            i = j;
            continue;
        }
        // Multi-space runs (keep trailing space isolated if followed by letter)
        if (c == ' ') {
            size_t j = i;
            while (j < n && text[j] == ' ') ++j;
            if (j < n && is_ascii_letter(static_cast<uint8_t>(text[j])) && (j - i) > 1u) --j;
            chunks.push_back(text.substr(i, j - i));
            i = j;
            continue;
        }
        // Optional single leading space + punctuation (non-space/non-alnum/non-newline ASCII)
        if (c < 0x80u) {
            size_t j = i + 1u;
            while (j < n) {
                const uint8_t nc = static_cast<uint8_t>(text[j]);
                if (nc >= 0x80u || is_ascii_letter(nc) || is_ascii_digit(nc) || nc == ' ' || nc == '\r' || nc == '\n') {
                    break;
                }
                ++j;
            }
            chunks.push_back(text.substr(i, j - i));
            i = j;
            continue;
        }
        // Other UTF-8 char
        chunks.push_back(text.substr(i, tmp_pos - i));
        i = tmp_pos;
    }
    return chunks;
}

void Ds41Tokenizer::bpe_encode_chunk(const std::string& raw_chunk, std::vector<uint32_t>& out) const {
    if (raw_chunk.empty()) return;
    std::vector<uint32_t> word;
    word.reserve(raw_chunk.size());
    for (uint8_t b : raw_chunk) {
        const auto it = piece_to_id_.find(byte_to_utf8_[b]);
        if (it != piece_to_id_.end()) word.push_back(it->second);
    }
    if (word.size() <= 1u) {
        for (uint32_t id : word) out.push_back(id);
        return;
    }

    while (word.size() >= 2u) {
        uint32_t best_rank = std::numeric_limits<uint32_t>::max();
        size_t best_idx = std::numeric_limits<size_t>::max();
        uint32_t best_merged_id = 0u;

        for (size_t i = 0u; i + 1u < word.size(); ++i) {
            const uint64_t k64 = (static_cast<uint64_t>(word[i]) << 32) | static_cast<uint64_t>(word[i + 1u]);
            const auto it = merge_ranks_.find(k64);
            if (it != merge_ranks_.end() && it->second < best_rank) {
                const std::string merged_str = id_to_piece_[word[i]] + id_to_piece_[word[i + 1u]];
                const auto mit = piece_to_id_.find(merged_str);
                if (mit != piece_to_id_.end()) {
                    best_rank = it->second;
                    best_idx = i;
                    best_merged_id = mit->second;
                }
            }
        }
        if (best_idx == std::numeric_limits<size_t>::max()) break;

        std::vector<uint32_t> next_word;
        next_word.reserve(word.size() - 1u);
        size_t i = 0u;
        while (i < word.size()) {
            if (i + 1u < word.size() && word[i] == word[best_idx] && word[i + 1u] == word[best_idx + 1u]) {
                next_word.push_back(best_merged_id);
                i += 2u;
            } else {
                next_word.push_back(word[i]);
                ++i;
            }
        }
        word.swap(next_word);
    }

    for (uint32_t id : word) out.push_back(id);
}

std::vector<uint32_t> Ds41Tokenizer::encode(const std::string& text, bool add_bos) const {
    std::vector<uint32_t> ids;
    if (add_bos) ids.push_back(bos_id_);

    size_t pos = 0u;
    size_t plain_start = 0u;
    const size_t n = text.size();
    while (pos < n) {
        bool matched_special = false;
        if (added_first_[static_cast<uint8_t>(text[pos])]) {
            for (const auto& sp : added_tokens_) {
                if (pos + sp.first.size() <= n && text.compare(pos, sp.first.size(), sp.first) == 0) {
                    if (pos > plain_start) {
                        for (const auto& ch : pretokenize(text.substr(plain_start, pos - plain_start))) {
                            bpe_encode_chunk(ch, ids);
                        }
                    }
                    ids.push_back(sp.second);
                    pos += sp.first.size();
                    plain_start = pos;
                    matched_special = true;
                    break;
                }
            }
        }
        if (!matched_special) ++pos;
    }
    if (plain_start < n) {
        for (const auto& ch : pretokenize(text.substr(plain_start, n - plain_start))) {
            bpe_encode_chunk(ch, ids);
        }
    }
    return ids;
}

void Ds41Tokenizer::encode_literal(const std::string& text, std::vector<uint32_t>& out_ids) const {
    if (text.empty()) return;
    for (const auto& ch : pretokenize(text)) {
        bpe_encode_chunk(ch, out_ids);
    }
}

void Ds41Tokenizer::append_ctrl(uint32_t sp_id, const char* fallback, std::vector<uint32_t>& out) const {
    if (sp_id != kInvalidTok) {
        out.push_back(sp_id);
    } else if (fallback && *fallback) {
        encode_literal(fallback, out);
    }
}

std::string Ds41Tokenizer::decode_token(uint32_t id, bool skip_special) const {
    if (id >= id_to_piece_.size()) return "";
    if (skip_special && is_special(id)) return "";
    const std::string& piece = id_to_piece_[id];
    if (added_id_set_.count(id) > 0u) return piece;

    std::string out;
    out.reserve(piece.size());
    size_t pos = 0u;
    while (pos < piece.size()) {
        const size_t prev = pos;
        const uint32_t cp = next_utf8_cp(piece, pos);
        const auto it = cp_to_byte_.find(cp);
        if (it != cp_to_byte_.end()) {
            out.push_back(static_cast<char>(it->second));
        } else {
            out.append(piece, prev, pos - prev);
        }
    }
    return out;
}

std::string Ds41Tokenizer::decode(const std::vector<uint32_t>& ids, bool skip_special) const {
    std::string out;
    for (uint32_t id : ids) out.append(decode_token(id, skip_special));
    return out;
}

std::string Ds41Tokenizer::format_chat(const std::vector<Ds41ChatMsg>& messages, bool add_generation_prompt) const {
    const std::string bos_tok = (bos_id_ < id_to_piece_.size() && !id_to_piece_[bos_id_].empty())
        ? id_to_piece_[bos_id_] : "<｜begin▁of▁sentence｜>";
    const std::string eos_tok = (eos_id_ < id_to_piece_.size() && !id_to_piece_[eos_id_].empty())
        ? id_to_piece_[eos_id_] : "<｜end▁of▁sentence｜>";

    std::ostringstream oss;
    oss << bos_tok;
    for (size_t i = 0u; i < messages.size(); ++i) {
        const auto& m = messages[i];
        if (m.role == "system") {
            if (i == 0u || i > 0u) oss << "<｜System｜>" << m.content;
        } else if (m.role == "user") {
            oss << "<｜User｜>" << m.content;
        } else if (m.role == "assistant") {
            oss << "<｜Assistant｜>" << m.content << eos_tok;
        }
    }
    if (add_generation_prompt) {
        oss << "<｜Assistant｜></think>";
    }
    return oss.str();
}

std::vector<uint32_t> Ds41Tokenizer::encode_chat(const std::vector<Ds41ChatMsg>& raw_messages,
                                                 const Ds41ChatOptions& opts) const {
    // 1. Merge tool messages into <tool_result> blocks inside user messages (exact V4.1 merge_tool_messages behavior).
    std::vector<Ds41ChatMsg> merged;
    merged.reserve(raw_messages.size());
    for (size_t i = 0u; i < raw_messages.size(); ++i) {
        if (raw_messages[i].role == "tool") {
            std::string tr_block = "<tool_result>" + raw_messages[i].content + "</tool_result>";
            if (!merged.empty() && merged.back().role == "user") {
                if (!merged.back().content.empty()) merged.back().content += "\n\n";
                merged.back().content += tr_block;
            } else {
                Ds41ChatMsg u;
                u.role = "user";
                u.content = std::move(tr_block);
                merged.push_back(std::move(u));
            }
        } else {
            merged.push_back(raw_messages[i]);
        }
    }

    const bool is_thinking = (opts.thinking_mode != "chat");
    const bool effective_drop_thinking = opts.tools_json.empty() ? opts.drop_thinking : false;
    const int budget = std::max(1, std::min(100, opts.reasoning_effort));

    int last_user_idx = -1;
    for (int idx = static_cast<int>(merged.size()) - 1; idx >= 0; --idx) {
        const auto& role = merged[static_cast<size_t>(idx)].role;
        if (role == "user" || (role == "system" && idx > 0)) {
            // If purely tool_results, still search earlier unless no other user exists;
            // exact encoding.py skips tool-result-only turns when determining last_user_idx.
            const std::string& c = merged[static_cast<size_t>(idx)].content;
            if (role == "user" && c.rfind("<tool_result>", 0) == 0 &&
                c.find("</tool_result>") + 14u >= c.size()) {
                continue;
            }
            last_user_idx = idx;
            break;
        }
    }

    std::vector<uint32_t> ids;
    ids.reserve(512u);
    ids.push_back(bos_id_);

    auto emit_tools_block = [&]() {
        if (opts.tools_json.empty()) return;
        encode_literal(
            "## Tools\n\n"
            "You have access to a set of tools to help answer the user's question. You can invoke tools by writing a \"<",
            ids);
        append_ctrl(dsml_id_, "｜DSML｜", ids);
        encode_literal(" calls>\" block like the following:\n\n<", ids);
        append_ctrl(dsml_id_, "｜DSML｜", ids);
        encode_literal(" calls>\n<", ids);
        append_ctrl(dsml_id_, "｜DSML｜", ids);
        encode_literal(" invoke name=\"$TOOL_NAME\">\n<", ids);
        append_ctrl(dsml_id_, "｜DSML｜", ids);
        encode_literal(" parameter name=\"$PARAMETER_NAME\" string=\"true|false\">$PARAMETER_VALUE</", ids);
        append_ctrl(dsml_id_, "｜DSML｜", ids);
        encode_literal(" parameter>\n...\n</", ids);
        append_ctrl(dsml_id_, "｜DSML｜", ids);
        encode_literal(" invoke>\n<", ids);
        append_ctrl(dsml_id_, "｜DSML｜", ids);
        encode_literal(" invoke name=\"$TOOL_NAME2\">\n...\n</", ids);
        append_ctrl(dsml_id_, "｜DSML｜", ids);
        encode_literal(" invoke>\n</", ids);
        append_ctrl(dsml_id_, "｜DSML｜", ids);
        encode_literal(
            " calls>\n\n"
            "String parameters should be specified as is and set `string=\"true\"`. "
            "For all other types (numbers, booleans, arrays, objects), pass the value in JSON format and set `string=\"false\"`.\n\n"
            "If thinking_mode is enabled (triggered by ",
            ids);
        append_ctrl(think_start_id_, "<think>", ids);
        encode_literal("), you MUST output your complete reasoning inside ", ids);
        append_ctrl(think_start_id_, "<think>", ids);
        encode_literal("...", ids);
        append_ctrl(think_end_id_, "</think>", ids);
        encode_literal(" BEFORE any tool calls or final response.\n\nOtherwise, output directly after ", ids);
        append_ctrl(think_end_id_, "</think>", ids);
        encode_literal(" with tool calls or final response.\n\n### Available Tool Schemas\n\n", ids);
        for (size_t ti = 0u; ti < opts.tools_json.size(); ++ti) {
            if (ti > 0u) encode_literal("\n", ids);
            encode_literal(opts.tools_json[ti], ids);
        }
        encode_literal("\n\nYou MUST strictly follow the above defined tool name and parameter schemas to invoke tool calls.\n", ids);
    };

    const bool has_effort_prefix = is_thinking;
    std::string effort_str;
    if (has_effort_prefix) {
        effort_str = "Reasoning Effort: " + std::to_string(budget) +
                     " (range 1-100, the higher the value, the more thorough the reasoning)\n\n";
    }

    if (merged.empty()) {
        if (has_effort_prefix || !opts.tools_json.empty()) {
            append_ctrl(system_id_, "<｜System｜>", ids);
            if (has_effort_prefix) encode_literal(effort_str, ids);
            if (!opts.tools_json.empty()) emit_tools_block();
        }
        if (opts.add_generation_prompt) {
            append_ctrl(assistant_id_, "<｜Assistant｜>", ids);
            if (is_thinking) append_ctrl(think_start_id_, "<think>", ids);
            else append_ctrl(think_end_id_, "</think>", ids);
        }
        return ids;
    }

    for (size_t idx = 0u; idx < merged.size(); ++idx) {
        const auto& m = merged[idx];
        const bool first_needs_sys = (idx == 0u) && (has_effort_prefix || m.role == "system" || !opts.tools_json.empty());
        if (first_needs_sys) {
            append_ctrl(system_id_, "<｜System｜>", ids);
            if (has_effort_prefix) encode_literal(effort_str, ids);
            if (m.role != "system" && !opts.tools_json.empty()) {
                emit_tools_block();
            }
        }

        if (m.role == "system") {
            if (idx > 0u) {
                append_ctrl(system_id_, "<｜System｜>", ids);
            }
            encode_literal(m.content, ids);
            if (idx == 0u && !opts.tools_json.empty()) {
                encode_literal("\n\n", ids);
                emit_tools_block();
            }
        } else if (m.role == "user") {
            append_ctrl(user_id_, "<｜User｜>", ids);
            encode_literal(m.content, ids);
        } else if (m.role == "assistant") {
            if (is_thinking && (!effective_drop_thinking || static_cast<int>(idx) > last_user_idx)) {
                encode_literal(m.reasoning_content, ids);
                append_ctrl(think_end_id_, "</think>", ids);
            }
            encode_literal(m.content, ids);
            if (!m.tool_calls.empty()) {
                encode_literal("\n\n<", ids);
                append_ctrl(dsml_id_, "｜DSML｜", ids);
                encode_literal(" calls>\n", ids);
                for (size_t ti = 0u; ti < m.tool_calls.size(); ++ti) {
                    const auto& tc = m.tool_calls[ti];
                    encode_literal("<", ids);
                    append_ctrl(dsml_id_, "｜DSML｜", ids);
                    encode_literal(" invoke name=\"" + tc.name + "\">\n", ids);
                    const auto params = parse_flat_json_args(tc.arguments_json);
                    for (size_t pi = 0u; pi < params.size(); ++pi) {
                        const auto& [pk, pv, is_str] = params[pi];
                        encode_literal("<", ids);
                        append_ctrl(dsml_id_, "｜DSML｜", ids);
                        encode_literal(" parameter name=\"" + pk + "\" string=\"" + (is_str ? "true" : "false") + "\">", ids);
                        encode_literal(pv, ids);
                        encode_literal("</", ids);
                        append_ctrl(dsml_id_, "｜DSML｜", ids);
                        encode_literal(" parameter>", ids);
                        if (pi + 1u < params.size()) encode_literal("\n", ids);
                    }
                    encode_literal("\n</", ids);
                    append_ctrl(dsml_id_, "｜DSML｜", ids);
                    encode_literal(" invoke>", ids);
                    if (ti + 1u < m.tool_calls.size()) encode_literal("\n", ids);
                }
                encode_literal("\n</", ids);
                append_ctrl(dsml_id_, "｜DSML｜", ids);
                encode_literal(" calls>", ids);
            }
            ids.push_back(eos_id_);
        }

        const bool has_next_non_assistant =
            (idx + 1u < merged.size()) && (merged[idx + 1u].role != "assistant");
        if (has_next_non_assistant) continue;

        if ((m.role == "user" || (m.role == "system" && idx > 0u)) &&
            ((idx + 1u < merged.size()) || opts.add_generation_prompt)) {
            append_ctrl(assistant_id_, "<｜Assistant｜>", ids);
            if (!effective_drop_thinking && is_thinking) {
                append_ctrl(think_start_id_, "<think>", ids);
            } else if (effective_drop_thinking && is_thinking && static_cast<int>(idx) >= last_user_idx) {
                append_ctrl(think_start_id_, "<think>", ids);
            } else {
                append_ctrl(think_end_id_, "</think>", ids);
            }
        }
    }
    return ids;
}

Ds41ParsedCompletion Ds41Tokenizer::parse_completion(const std::string& raw_text,
                                                     const std::string& thinking_mode) {
    Ds41ParsedCompletion out;
    std::string text = raw_text;
    const std::string eos_str = "<｜end▁of▁sentence｜>";
    if (text.size() >= eos_str.size() &&
        text.compare(text.size() - eos_str.size(), eos_str.size(), eos_str) == 0) {
        text.resize(text.size() - eos_str.size());
    }

    std::string body = text;
    if (thinking_mode != "chat") {
        const std::string end_think = "</think>";
        const size_t tp = text.find(end_think);
        if (tp == std::string::npos) {
            out.reasoning_content = text;
            return out;
        }
        out.reasoning_content = text.substr(0u, tp);
        body = text.substr(tp + end_think.size());
    }

    const std::string calls_open = "<｜DSML｜ calls>";
    const std::string calls_close = "</｜DSML｜ calls>";
    const size_t cp = body.find(calls_open);
    if (cp == std::string::npos) {
        out.content = body;
        return out;
    }

    out.content = trim_copy(body.substr(0u, cp));
    const size_t ce = body.find(calls_close, cp + calls_open.size());
    const std::string dsml_block = (ce == std::string::npos)
        ? body.substr(cp + calls_open.size())
        : body.substr(cp + calls_open.size(), ce - (cp + calls_open.size()));

    const std::string inv_open = "<｜DSML｜ invoke name=\"";
    const std::string inv_close = "</｜DSML｜ invoke>";
    const std::string param_open = "<｜DSML｜ parameter name=\"";
    const std::string param_close = "</｜DSML｜ parameter>";

    size_t pos = 0u;
    size_t call_idx = 0u;
    while ((pos = dsml_block.find(inv_open, pos)) != std::string::npos) {
        pos += inv_open.size();
        const size_t name_end = dsml_block.find('"', pos);
        if (name_end == std::string::npos) break;
        const std::string fn_name = dsml_block.substr(pos, name_end - pos);
        const size_t tag_end = dsml_block.find('>', name_end);
        if (tag_end == std::string::npos) break;
        const size_t inv_end = dsml_block.find(inv_close, tag_end + 1u);
        const std::string inner = (inv_end == std::string::npos)
            ? dsml_block.substr(tag_end + 1u)
            : dsml_block.substr(tag_end + 1u, inv_end - (tag_end + 1u));

        std::string args = "{";
        size_t ppos = 0u;
        bool first_p = true;
        while ((ppos = inner.find(param_open, ppos)) != std::string::npos) {
            ppos += param_open.size();
            const size_t pk_end = inner.find('"', ppos);
            if (pk_end == std::string::npos) break;
            const std::string pk = inner.substr(ppos, pk_end - ppos);
            const size_t ptag_end = inner.find('>', pk_end);
            if (ptag_end == std::string::npos) break;
            const std::string attr_slice = inner.substr(pk_end, ptag_end - pk_end);
            const bool is_str = (attr_slice.find("string=\"true\"") != std::string::npos);
            const size_t val_end = inner.find(param_close, ptag_end + 1u);
            const std::string pval = (val_end == std::string::npos)
                ? inner.substr(ptag_end + 1u)
                : inner.substr(ptag_end + 1u, val_end - (ptag_end + 1u));

            if (!first_p) args.push_back(',');
            first_p = false;
            args += "\"" + json_esc_str(pk) + "\":";
            if (is_str) args += "\"" + json_esc_str(pval) + "\"";
            else args += (trim_copy(pval).empty() ? "null" : trim_copy(pval));

            ppos = (val_end == std::string::npos) ? inner.size() : (val_end + param_close.size());
        }
        args.push_back('}');

        Ds41ToolCall tc;
        tc.id = "call_" + std::to_string(call_idx++);
        tc.name = fn_name;
        tc.arguments_json = std::move(args);
        out.tool_calls.push_back(std::move(tc));

        pos = (inv_end == std::string::npos) ? dsml_block.size() : (inv_end + inv_close.size());
    }
    return out;
}

} // namespace strix::ds41
