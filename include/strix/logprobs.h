#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <sstream>
#include <string>
#include <vector>

namespace strix {

// ============================================================================
// OpenAI-Compatible Token Logprobs (Zero-Overhead When Disabled)
// Computes exact IEEE-754 double-precision log-softmax over full vocabulary
// logits and extracts the top-K (0..20) candidate tokens with UTF-8 byte arrays.
// ============================================================================

struct TopLogprobEntry {
    int32_t token_id = 0;
    float   logprob  = 0.0f;
};

struct TokenLogprobRecord {
    int32_t                      token_id = 0;
    float                        logprob  = 0.0f;
    std::vector<TopLogprobEntry> top_logprobs;
};

struct LogprobConfig {
    bool    enabled      = false;
    int32_t top_logprobs = 0; // clamped to [0, 20]

    static constexpr int32_t kMaxTopLogprobs = 20;

    static inline int32_t clamp_top_k(int32_t k) noexcept {
        return std::clamp<int32_t>(k, 0, kMaxTopLogprobs);
    }
};

using TokenLogprobCallback = void (*)(const TokenLogprobRecord& rec, void* user_data);

// Computes exact log-softmax logprob for `chosen_token_id` and top-K entries
// (sorted descending by logprob, ties broken by smaller token_id for determinism).
// Uses double-precision max-shifted logsumexp so it never overflows or underflows.
// Non-finite logits (NaN / Inf) are skipped safely; returns false if no finite logits exist.
inline bool compute_token_logprobs(const float* logits,
                                   int32_t vocab_size,
                                   int32_t chosen_token_id,
                                   int32_t top_k,
                                   TokenLogprobRecord* out) {
    if (!logits || vocab_size <= 0 || !out) {
        return false;
    }

    const int32_t k = std::min<int32_t>(LogprobConfig::clamp_top_k(top_k), vocab_size);

    std::array<int32_t, LogprobConfig::kMaxTopLogprobs> top_ids{};
    std::array<float, LogprobConfig::kMaxTopLogprobs>   top_vals{};
    int32_t top_count = 0;

    double max_logit = -1e308;
    bool   found_any = false;

    for (int32_t i = 0; i < vocab_size; ++i) {
        const float v = logits[i];
        if (!std::isfinite(v)) {
            continue;
        }
        const double dv = static_cast<double>(v);
        if (!found_any || dv > max_logit) {
            max_logit = dv;
            found_any = true;
        }
        if (k > 0) {
            if (top_count < k || v > top_vals[static_cast<size_t>(k - 1)]) {
                int32_t pos = (top_count < k) ? top_count++ : (k - 1);
                top_ids[static_cast<size_t>(pos)]  = i;
                top_vals[static_cast<size_t>(pos)] = v;
                while (pos > 0) {
                    const size_t cur  = static_cast<size_t>(pos);
                    const size_t prev = static_cast<size_t>(pos - 1);
                    if (top_vals[cur] > top_vals[prev] ||
                        (top_vals[cur] == top_vals[prev] && top_ids[cur] < top_ids[prev])) {
                        std::swap(top_vals[cur], top_vals[prev]);
                        std::swap(top_ids[cur], top_ids[prev]);
                        --pos;
                    } else {
                        break;
                    }
                }
            }
        }
    }

    if (!found_any) {
        return false;
    }

    double sum_exp = 0.0;
    for (int32_t i = 0; i < vocab_size; ++i) {
        const float v = logits[i];
        if (!std::isfinite(v)) {
            continue;
        }
        sum_exp += std::exp(static_cast<double>(v) - max_logit);
    }

    if (!(sum_exp > 0.0) || !std::isfinite(sum_exp)) {
        return false;
    }

    const double log_denom = max_logit + std::log(sum_exp);
    auto finalize_lp = [log_denom](float raw) -> float {
        const double lp = std::min(0.0, static_cast<double>(raw) - log_denom);
        return static_cast<float>(lp);
    };

    out->token_id = chosen_token_id;
    if (chosen_token_id >= 0 && chosen_token_id < vocab_size && std::isfinite(logits[chosen_token_id])) {
        out->logprob = finalize_lp(logits[chosen_token_id]);
    } else {
        out->logprob = -9999.0f;
    }

    out->top_logprobs.resize(static_cast<size_t>(top_count));
    for (int32_t j = 0; j < top_count; ++j) {
        out->top_logprobs[static_cast<size_t>(j)] = TopLogprobEntry{
            top_ids[static_cast<size_t>(j)],
            finalize_lp(top_vals[static_cast<size_t>(j)])
        };
    }
    return true;
}

inline void append_utf8_bytes_json(std::ostream& os, const std::string& piece) {
    os << '[';
    for (size_t i = 0; i < piece.size(); ++i) {
        if (i > 0) os << ',';
        os << static_cast<unsigned int>(static_cast<unsigned char>(piece[i]));
    }
    os << ']';
}

inline void append_logprob_float_json(std::ostream& os, float lp) {
    char buf[32];
    const float safe = std::isfinite(lp) ? std::min(0.0f, lp) : -9999.0f;
    std::snprintf(buf, sizeof(buf), "%.6f", static_cast<double>(safe));
    os << buf;
}

template <typename DecodeFn, typename EscapeFn>
inline void append_token_logprob_entry_json(std::ostream& os,
                                            const TokenLogprobRecord& rec,
                                            DecodeFn&& decode_fn,
                                            EscapeFn&& escape_fn) {
    const std::string tok_str = decode_fn(rec.token_id);
    os << "{\"token\":\"" << escape_fn(tok_str) << "\",\"logprob\":";
    append_logprob_float_json(os, rec.logprob);
    os << ",\"bytes\":";
    append_utf8_bytes_json(os, tok_str);
    os << ",\"top_logprobs\":[";
    for (size_t i = 0; i < rec.top_logprobs.size(); ++i) {
        if (i > 0) os << ',';
        const auto& e = rec.top_logprobs[i];
        const std::string estr = decode_fn(e.token_id);
        os << "{\"token\":\"" << escape_fn(estr) << "\",\"logprob\":";
        append_logprob_float_json(os, e.logprob);
        os << ",\"bytes\":";
        append_utf8_bytes_json(os, estr);
        os << '}';
    }
    os << "]}";
}

} // namespace strix
