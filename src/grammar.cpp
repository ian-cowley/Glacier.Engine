#include "strix/grammar.h"
#include "strix/tokenizer.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <list>
#include <memory>
#include <mutex>
#include <numeric>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#if defined(_WIN32)
#  ifndef NOMINMAX
#    define NOMINMAX
#  endif
#  ifndef WIN32_LEAN_AND_MEAN
#    define WIN32_LEAN_AND_MEAN
#  endif
#  include <windows.h>
#  include <intrin.h>
#else
#  include <dlfcn.h>
#endif

namespace strix {

namespace {

// ============================================================================
// Portable Bit / Hash / Deadline Utilities
// ============================================================================
inline uint32_t ctz32(uint32_t v) noexcept {
#if defined(_MSC_VER)
    unsigned long idx = 0;
    _BitScanForward(&idx, v);
    return static_cast<uint32_t>(idx);
#else
    return static_cast<uint32_t>(__builtin_ctz(v));
#endif
}

inline uint64_t splitmix64(uint64_t x) noexcept {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

inline void hash_combine(uint64_t& h, uint64_t v) noexcept {
    h ^= splitmix64(v + 0x9E3779B97F4A7C15ULL + (h << 6) + (h >> 2));
}

struct CompileDeadline {
    using Clock = std::chrono::steady_clock;
    Clock::time_point limit;
    uint32_t          counter = 0;

    explicit CompileDeadline(int32_t timeout_ms)
        : limit(Clock::now() + std::chrono::milliseconds(timeout_ms > 0 ? timeout_ms : 250)) {}

    inline bool expired() noexcept {
        if ((++counter & 63u) != 0u) return false;
        return Clock::now() >= limit;
    }

    inline bool expired_now() const noexcept {
        return Clock::now() >= limit;
    }
};

// ============================================================================
// Minimal FIPS 180-4 SHA-256 (Zero External Dependencies)
// ============================================================================
struct Sha256 {
    uint32_t h[8] = {
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u
    };
    uint8_t  buf[64]{};
    size_t   buf_len    = 0;
    uint64_t total_bits = 0;

    static inline uint32_t rotr(uint32_t x, uint32_t n) noexcept {
        return (x >> n) | (x << (32u - n));
    }

    void compress(const uint8_t block[64]) noexcept {
        static constexpr uint32_t K[64] = {
            0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u,
            0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
            0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u,
            0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
            0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu,
            0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
            0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u,
            0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
            0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u,
            0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
            0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u,
            0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
            0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u,
            0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
            0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u,
            0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
        };
        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            w[i] = (uint32_t(block[i * 4]) << 24) |
                   (uint32_t(block[i * 4 + 1]) << 16) |
                   (uint32_t(block[i * 4 + 2]) << 8) |
                   uint32_t(block[i * 4 + 3]);
        }
        for (int i = 16; i < 64; ++i) {
            const uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            const uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = h[0], b = h[1], c = h[2], d = h[3];
        uint32_t e = h[4], f = h[5], g = h[6], hh = h[7];
        for (int i = 0; i < 64; ++i) {
            const uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            const uint32_t ch = (e & f) ^ ((~e) & g);
            const uint32_t t1 = hh + S1 + ch + K[i] + w[i];
            const uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t t2 = S0 + maj;
            hh = g; g = f; f = e; e = d + t1;
            d = c; c = b; b = a; a = t1 + t2;
        }
        h[0] += a; h[1] += b; h[2] += c; h[3] += d;
        h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
    }

    void update(const void* data, size_t len) noexcept {
        const auto* p = static_cast<const uint8_t*>(data);
        total_bits += uint64_t(len) * 8ULL;
        while (len > 0) {
            const size_t take = std::min(len, 64 - buf_len);
            std::memcpy(buf + buf_len, p, take);
            buf_len += take;
            p += take;
            len -= take;
            if (buf_len == 64) {
                compress(buf);
                buf_len = 0;
            }
        }
    }

    void update_u32(uint32_t v) noexcept { update(&v, sizeof(v)); }
    void update_str(std::string_view s) noexcept {
        update_u32(static_cast<uint32_t>(s.size()));
        if (!s.empty()) update(s.data(), s.size());
    }

    std::string final_hex() noexcept {
        buf[buf_len++] = 0x80u;
        if (buf_len > 56) {
            while (buf_len < 64) buf[buf_len++] = 0;
            compress(buf);
            buf_len = 0;
        }
        while (buf_len < 56) buf[buf_len++] = 0;
        for (int i = 7; i >= 0; --i) {
            buf[buf_len++] = static_cast<uint8_t>((total_bits >> (i * 8)) & 0xFFu);
        }
        compress(buf);
        static constexpr char kHex[] = "0123456789abcdef";
        std::string out(64, '0');
        for (int i = 0; i < 8; ++i) {
            for (int j = 0; j < 8; ++j) {
                out[size_t(i * 8 + j)] = kHex[(h[i] >> ((7 - j) * 4)) & 0xFu];
            }
        }
        return out;
    }
};

// ============================================================================
// Exact RFC 3629 UTF-8 Byte Step Helper (for JSON strings & pure-token check)
// ============================================================================
enum Utf8State : uint8_t {
    UTF8_OK       = 0,
    UTF8_NEED1    = 1, // expects 0x80..0xBF -> OK
    UTF8_NEED2_E0 = 2, // expects 0xA0..0xBF -> NEED1
    UTF8_NEED2_ANY= 3, // expects 0x80..0xBF -> NEED1
    UTF8_NEED2_ED = 4, // expects 0x80..0x9F -> NEED1
    UTF8_NEED3_F0 = 5, // expects 0x90..0xBF -> NEED2_ANY
    UTF8_NEED3_ANY= 6, // expects 0x80..0xBF -> NEED2_ANY
    UTF8_NEED3_F4 = 7, // expects 0x80..0x8F -> NEED2_ANY
    UTF8_DEAD     = 8
};

// Advance UTF-8 decoder by 1 byte. Sets `completed_cp = true` when a full Unicode scalar finishes.
inline Utf8State utf8_step(Utf8State st, uint8_t b, bool& completed_cp) noexcept {
    completed_cp = false;
    switch (st) {
        case UTF8_OK:
            if (b <= 0x7Fu) { completed_cp = true; return UTF8_OK; }
            if (b >= 0xC2u && b <= 0xDFu) return UTF8_NEED1;
            if (b == 0xE0u) return UTF8_NEED2_E0;
            if ((b >= 0xE1u && b <= 0xECu) || (b >= 0xEEu && b <= 0xEFu)) return UTF8_NEED2_ANY;
            if (b == 0xEDu) return UTF8_NEED2_ED;
            if (b == 0xF0u) return UTF8_NEED3_F0;
            if (b >= 0xF1u && b <= 0xF3u) return UTF8_NEED3_ANY;
            if (b == 0xF4u) return UTF8_NEED3_F4;
            return UTF8_DEAD;
        case UTF8_NEED1:
            if (b >= 0x80u && b <= 0xBFu) { completed_cp = true; return UTF8_OK; }
            return UTF8_DEAD;
        case UTF8_NEED2_E0:
            return (b >= 0xA0u && b <= 0xBFu) ? UTF8_NEED1 : UTF8_DEAD;
        case UTF8_NEED2_ANY:
            return (b >= 0x80u && b <= 0xBFu) ? UTF8_NEED1 : UTF8_DEAD;
        case UTF8_NEED2_ED:
            return (b >= 0x80u && b <= 0x9Fu) ? UTF8_NEED1 : UTF8_DEAD;
        case UTF8_NEED3_F0:
            return (b >= 0x90u && b <= 0xBFu) ? UTF8_NEED2_ANY : UTF8_DEAD;
        case UTF8_NEED3_ANY:
            return (b >= 0x80u && b <= 0xBFu) ? UTF8_NEED2_ANY : UTF8_DEAD;
        case UTF8_NEED3_F4:
            return (b >= 0x80u && b <= 0x8Fu) ? UTF8_NEED2_ANY : UTF8_DEAD;
        default:
            return UTF8_DEAD;
    }
}

inline bool is_pure_json_string_token(const uint8_t* data, uint32_t len) noexcept {
    if (len == 0) return false;
    Utf8State st = UTF8_OK;
    for (uint32_t i = 0; i < len; ++i) {
        const uint8_t b = data[i];
        if (st == UTF8_OK) {
            if (b < 0x20u || b == '"' || b == '\\') return false;
        }
        bool done = false;
        st = utf8_step(st, b, done);
        if (st == UTF8_DEAD) return false;
    }
    return st == UTF8_OK;
}

// ============================================================================
// Flat Path-Compressed Token Byte Trie (128K-256K Vocab Optimized)
// ============================================================================
struct FlatTrieEdge {
    uint8_t  byte  = 0;
    uint32_t child = 0;
};

struct FlatTrieNode {
    uint32_t edge_offset   = 0;
    uint16_t edge_count    = 0;
    uint16_t flags         = 0; // bit 0 = compressed leaf suffix
    int32_t  token_id      = -1;
    uint32_t suffix_offset = 0;
    uint32_t suffix_len    = 0;
};

struct ByteTrie {
    std::vector<FlatTrieNode> nodes;
    std::vector<FlatTrieEdge> edges;
    std::array<int32_t, 256>  root_child{};
    std::vector<int32_t>      dup_next;

    void build(const std::vector<uint8_t>& raw_bytes,
               const std::vector<uint32_t>& tok_off,
               const std::vector<uint32_t>& tok_len,
               const std::vector<int32_t>& token_ids,
               int32_t vocab_size,
               CompileDeadline* deadline,
               bool& timed_out) {
        nodes.clear();
        edges.clear();
        root_child.fill(-1);
        dup_next.assign(static_cast<size_t>(vocab_size), -1);
        if (token_ids.empty()) {
            nodes.push_back(FlatTrieNode{});
            return;
        }

        // 1-pass MSD radix bucket on first byte, then sort inside each bucket.
        std::array<uint32_t, 257> bucket_counts{};
        std::vector<int32_t> empty_toks;
        for (int32_t id : token_ids) {
            if (tok_len[static_cast<size_t>(id)] == 0) {
                empty_toks.push_back(id);
            } else {
                const uint8_t b0 = raw_bytes[tok_off[static_cast<size_t>(id)]];
                ++bucket_counts[static_cast<size_t>(b0) + 1u];
            }
        }
        std::array<uint32_t, 257> bucket_off{};
        for (size_t i = 0; i < 256; ++i) {
            bucket_off[i + 1] = bucket_off[i] + bucket_counts[i + 1];
        }
        std::vector<int32_t> sorted(bucket_off[256]);
        std::array<uint32_t, 256> cursor{};
        for (size_t i = 0; i < 256; ++i) cursor[i] = bucket_off[i];
        for (int32_t id : token_ids) {
            if (tok_len[static_cast<size_t>(id)] == 0) continue;
            const uint8_t b0 = raw_bytes[tok_off[static_cast<size_t>(id)]];
            sorted[cursor[b0]++] = id;
        }

        auto cmp_tok = [&](int32_t a, int32_t b) -> bool {
            const uint32_t la = tok_len[static_cast<size_t>(a)];
            const uint32_t lb = tok_len[static_cast<size_t>(b)];
            const uint32_t m = std::min(la, lb);
            if (m > 1) {
                const int c = std::memcmp(raw_bytes.data() + tok_off[static_cast<size_t>(a)] + 1,
                                          raw_bytes.data() + tok_off[static_cast<size_t>(b)] + 1,
                                          m - 1);
                if (c != 0) return c < 0;
            }
            if (la != lb) return la < lb;
            return a < b;
        };

        for (size_t b = 0; b < 256; ++b) {
            if (deadline && deadline->expired()) { timed_out = true; return; }
            if (bucket_off[b + 1] > bucket_off[b] + 1) {
                std::sort(sorted.begin() + bucket_off[b], sorted.begin() + bucket_off[b + 1], cmp_tok);
            }
        }

        nodes.reserve(token_ids.size() * 2 + 16);
        edges.reserve(token_ids.size() * 2 + 16);

        // Iterative DFS build to avoid deep stack frames on long tokens
        struct BuildTask {
            uint32_t node_idx;
            uint32_t lo;
            uint32_t hi;
            uint32_t depth;
        };
        nodes.push_back(FlatTrieNode{});
        for (int32_t eid : empty_toks) {
            dup_next[static_cast<size_t>(eid)] = nodes[0].token_id;
            nodes[0].token_id = eid;
        }

        std::vector<BuildTask> stack;
        stack.reserve(256);
        stack.push_back({0u, 0u, static_cast<uint32_t>(sorted.size()), 0u});

        std::vector<std::pair<uint8_t, std::pair<uint32_t, uint32_t>>> groups;
        groups.reserve(256);

        while (!stack.empty()) {
            if (deadline && deadline->expired()) { timed_out = true; return; }
            const BuildTask task = stack.back();
            stack.pop_back();

            uint32_t lo = task.lo;
            const uint32_t hi = task.hi;
            const uint32_t d  = task.depth;

            // Attach tokens that end exactly at depth d
            while (lo < hi && tok_len[static_cast<size_t>(sorted[lo])] == d) {
                const int32_t tid = sorted[lo++];
                dup_next[static_cast<size_t>(tid)] = nodes[task.node_idx].token_id;
                nodes[task.node_idx].token_id = tid;
            }
            if (lo >= hi) continue;

            // Single-token leaf path compression (skip intermediate nodes!)
            if (lo + 1 == hi && task.node_idx != 0u) {
                const int32_t tid = sorted[lo];
                nodes[task.node_idx].flags |= 1u;
                nodes[task.node_idx].suffix_offset = tok_off[static_cast<size_t>(tid)] + d;
                nodes[task.node_idx].suffix_len    = tok_len[static_cast<size_t>(tid)] - d;
                dup_next[static_cast<size_t>(tid)] = nodes[task.node_idx].token_id;
                nodes[task.node_idx].token_id      = tid;
                continue;
            }

            groups.clear();
            uint32_t i = lo;
            while (i < hi) {
                const uint8_t b = raw_bytes[tok_off[static_cast<size_t>(sorted[i])] + d];
                uint32_t j = i + 1;
                while (j < hi && raw_bytes[tok_off[static_cast<size_t>(sorted[j])] + d] == b) {
                    ++j;
                }
                groups.push_back({b, {i, j}});
                i = j;
            }

            const uint32_t e_off = static_cast<uint32_t>(edges.size());
            nodes[task.node_idx].edge_offset = e_off;
            nodes[task.node_idx].edge_count  = static_cast<uint16_t>(groups.size());

            for (const auto& g : groups) {
                const uint32_t child_idx = static_cast<uint32_t>(nodes.size());
                nodes.push_back(FlatTrieNode{});
                edges.push_back(FlatTrieEdge{g.first, child_idx});
                if (task.node_idx == 0u) {
                    root_child[g.first] = static_cast<int32_t>(child_idx);
                }
                stack.push_back({child_idx, g.second.first, g.second.second, d + 1u});
            }
        }
    }
};

} // namespace

struct CompiledTokenTrie {
    int32_t               vocab_size = 0;
    int32_t               mask_words = 0;
    std::string           vocab_hash;
    std::vector<uint8_t>  raw_bytes;
    std::vector<uint32_t> tok_off;
    std::vector<uint32_t> tok_len;
    ByteTrie              full_trie;
    ByteTrie              non_pure_json_trie;
    std::vector<uint32_t> all_ones_mask;
    std::vector<uint32_t> pure_json_str_mask;
    uint32_t              max_token_len = 0;

    inline std::string_view token_sv(int32_t id) const noexcept {
        if (id < 0 || id >= vocab_size) return {};
        return std::string_view(
            reinterpret_cast<const char*>(raw_bytes.data() + tok_off[static_cast<size_t>(id)]),
            tok_len[static_cast<size_t>(id)]);
    }
};

namespace {

// Global small LRU cache of built token tries (avoids rebuilding 256K trie across schemas!)
struct TokenTrieCache {
    std::mutex mu;
    static constexpr size_t kCap = 8;
    std::list<std::pair<std::string, std::shared_ptr<CompiledTokenTrie>>> lru;

    std::shared_ptr<CompiledTokenTrie> get_or_build(
        const char* const* token_pieces,
        const uint32_t* token_lengths,
        int32_t vocab_size,
        CompileDeadline* deadline,
        bool& timed_out) {
        timed_out = false;
        // Compute fast vocab fingerprint
        Sha256 sha;
        sha.update_u32(static_cast<uint32_t>(vocab_size));
        std::vector<uint32_t> lens(static_cast<size_t>(vocab_size), 0u);
        size_t total_bytes = 0;
        for (int32_t i = 0; i < vocab_size; ++i) {
            if (deadline && deadline->expired()) { timed_out = true; return nullptr; }
            const char* p = token_pieces[i];
            const uint32_t l = token_lengths ? token_lengths[i] : (p ? static_cast<uint32_t>(std::strlen(p)) : 0u);
            lens[static_cast<size_t>(i)] = l;
            total_bytes += l;
            sha.update_u32(l);
            if (p && l > 0) sha.update(p, l);
        }
        const std::string vhash = sha.final_hex();

        {
            std::lock_guard<std::mutex> lk(mu);
            for (auto it = lru.begin(); it != lru.end(); ++it) {
                if (it->first == vhash && it->second->vocab_size == vocab_size) {
                    auto ptr = it->second;
                    lru.splice(lru.begin(), lru, it);
                    return ptr;
                }
            }
        }

        auto trie = std::make_shared<CompiledTokenTrie>();
        trie->vocab_size = vocab_size;
        trie->mask_words = (vocab_size + 31) / 32;
        trie->vocab_hash = vhash;
        trie->raw_bytes.resize(total_bytes);
        trie->tok_off.resize(static_cast<size_t>(vocab_size));
        trie->tok_len = std::move(lens);
        trie->all_ones_mask.assign(static_cast<size_t>(trie->mask_words), 0xFFFFFFFFu);
        if (vocab_size % 32 != 0 && trie->mask_words > 0) {
            const uint32_t rem = static_cast<uint32_t>(vocab_size % 32);
            trie->all_ones_mask.back() = (1u << rem) - 1u;
        }
        trie->pure_json_str_mask.assign(static_cast<size_t>(trie->mask_words), 0u);

        std::vector<int32_t> all_ids;
        all_ids.reserve(static_cast<size_t>(vocab_size));
        std::vector<int32_t> non_pure_ids;
        non_pure_ids.reserve(static_cast<size_t>(vocab_size) / 8 + 64);

        uint32_t off = 0;
        for (int32_t i = 0; i < vocab_size; ++i) {
            if (deadline && deadline->expired()) { timed_out = true; return nullptr; }
            const uint32_t l = trie->tok_len[static_cast<size_t>(i)];
            trie->tok_off[static_cast<size_t>(i)] = off;
            if (l > trie->max_token_len) trie->max_token_len = l;
            if (l > 0 && token_pieces[i]) {
                std::memcpy(trie->raw_bytes.data() + off, token_pieces[i], l);
            }
            all_ids.push_back(i);
            if (is_pure_json_string_token(trie->raw_bytes.data() + off, l)) {
                trie->pure_json_str_mask[static_cast<size_t>(i >> 5)] |= (1u << static_cast<uint32_t>(i & 31));
            } else {
                non_pure_ids.push_back(i);
            }
            off += l;
        }

        trie->full_trie.build(trie->raw_bytes, trie->tok_off, trie->tok_len, all_ids, vocab_size, deadline, timed_out);
        if (timed_out) return nullptr;
        trie->non_pure_json_trie.build(trie->raw_bytes, trie->tok_off, trie->tok_len, non_pure_ids, vocab_size, deadline, timed_out);
        if (timed_out) return nullptr;

        {
            std::lock_guard<std::mutex> lk(mu);
            lru.push_front({vhash, trie});
            while (lru.size() > kCap) lru.pop_back();
        }
        return trie;
    }
};

TokenTrieCache& global_trie_cache() {
    static TokenTrieCache inst;
    return inst;
}

// ============================================================================
// Byte-Level Thompson NFA -> Lazy-Cached Equivalence-Class DFA
// Used for Regex, Acyclic Compact CFGs, FlashCUA RIL, Unified Diff, and JSON pattern
// ============================================================================
struct ByteSet {
    std::array<uint64_t, 4> bits{};

    void set(uint8_t b) noexcept { bits[b >> 6] |= (1ULL << (b & 63u)); }
    void set_range(uint8_t lo, uint8_t hi) noexcept {
        for (uint32_t b = lo; b <= hi; ++b) set(static_cast<uint8_t>(b));
    }
    bool test(uint8_t b) const noexcept { return (bits[b >> 6] & (1ULL << (b & 63u))) != 0ULL; }
    bool any() const noexcept { return (bits[0] | bits[1] | bits[2] | bits[3]) != 0ULL; }
    void invert() noexcept {
        for (auto& w : bits) w = ~w;
    }
    bool operator==(const ByteSet& o) const noexcept { return bits == o.bits; }
};

struct NfaState {
    enum Kind : uint8_t { Eps = 0, Bytes = 1, Match = 2 };
    Kind    kind        = Eps;
    int32_t out0        = -1;
    int32_t out1        = -1;
    int32_t charset_idx = -1;
};

struct ByteDfa {
    std::vector<NfaState> nfa;
    std::vector<ByteSet>  charsets;
    int32_t               nfa_start = -1;

    struct DfaState {
        std::vector<int32_t>     nfa_set;
        std::array<int32_t, 256> trans{};
        ByteSet                  legal_bytes{};
        bool                     accepting = false;
        bool                     expanded  = false;
    };

    mutable std::mutex                             mu;
    mutable std::vector<DfaState>                  dfa_states;
    mutable std::unordered_map<uint64_t, std::vector<int32_t>> set_hash_buckets;
    int32_t                                        start_dfa = -1;

    int32_t add_state(NfaState::Kind k, int32_t o0 = -1, int32_t o1 = -1, int32_t cs = -1) {
        const int32_t id = static_cast<int32_t>(nfa.size());
        nfa.push_back(NfaState{k, o0, o1, cs});
        return id;
    }

    int32_t add_charset(const ByteSet& bs) {
        for (size_t i = 0; i < charsets.size(); ++i) {
            if (charsets[i] == bs) return static_cast<int32_t>(i);
        }
        const int32_t id = static_cast<int32_t>(charsets.size());
        charsets.push_back(bs);
        return id;
    }

    static uint64_t hash_nfa_set(const std::vector<int32_t>& s) noexcept {
        uint64_t h = 0x517CC1B727220A95ULL ^ s.size();
        for (int32_t v : s) hash_combine(h, static_cast<uint64_t>(v));
        return h;
    }

    void eps_closure(std::vector<int32_t>& seeds, bool& out_accept) const {
        out_accept = false;
        std::vector<uint8_t> vis(nfa.size(), 0);
        std::vector<int32_t> stk;
        stk.reserve(seeds.size() * 2 + 8);
        for (int32_t s : seeds) {
            if (s >= 0 && s < static_cast<int32_t>(nfa.size()) && !vis[static_cast<size_t>(s)]) {
                vis[static_cast<size_t>(s)] = 1;
                stk.push_back(s);
            }
        }
        seeds.clear();
        while (!stk.empty()) {
            const int32_t u = stk.back();
            stk.pop_back();
            const NfaState& st = nfa[static_cast<size_t>(u)];
            if (st.kind == NfaState::Eps) {
                if (st.out0 >= 0 && !vis[static_cast<size_t>(st.out0)]) {
                    vis[static_cast<size_t>(st.out0)] = 1;
                    stk.push_back(st.out0);
                }
                if (st.out1 >= 0 && !vis[static_cast<size_t>(st.out1)]) {
                    vis[static_cast<size_t>(st.out1)] = 1;
                    stk.push_back(st.out1);
                }
            } else {
                if (st.kind == NfaState::Match) out_accept = true;
                seeds.push_back(u);
            }
        }
        std::sort(seeds.begin(), seeds.end());
    }

    int32_t intern_dfa_state_locked(std::vector<int32_t>&& closure, bool acc) const {
        if (closure.empty()) return -1;
        const uint64_t h = hash_nfa_set(closure);
        auto& bucket = set_hash_buckets[h];
        for (int32_t id : bucket) {
            if (dfa_states[static_cast<size_t>(id)].nfa_set == closure) return id;
        }
        if (dfa_states.size() >= 65536u) return -1;
        const int32_t id = static_cast<int32_t>(dfa_states.size());
        DfaState ds{};
        ds.nfa_set = std::move(closure);
        ds.trans.fill(-1);
        ds.accepting = acc;
        ds.expanded  = false;
        dfa_states.push_back(std::move(ds));
        bucket.push_back(id);
        return id;
    }

    bool finalize(CompileDeadline* deadline, bool& timed_out) {
        if (nfa_start < 0) return false;
        std::vector<int32_t> init = {nfa_start};
        bool acc = false;
        eps_closure(init, acc);
        start_dfa = intern_dfa_state_locked(std::move(init), acc);
        if (start_dfa < 0) return false;
        // Pre-expand initial frontier up to a small cap (keeps warm-up instant)
        expand_locked(start_dfa);
        if (deadline && deadline->expired()) { timed_out = true; return false; }
        return true;
    }

    void expand_locked(int32_t dfa_id) const {
        if (dfa_id < 0 || dfa_id >= static_cast<int32_t>(dfa_states.size())) return;
        if (dfa_states[static_cast<size_t>(dfa_id)].expanded) return;

        // Collect all active (charset_idx, target_nfa_state) transitions
        struct ActiveEdge {
            int32_t cs_idx;
            int32_t target;
        };
        std::vector<ActiveEdge> active;
        {
            const auto& nset = dfa_states[static_cast<size_t>(dfa_id)].nfa_set;
            active.reserve(nset.size());
            for (int32_t s : nset) {
                const NfaState& ns = nfa[static_cast<size_t>(s)];
                if (ns.kind == NfaState::Bytes && ns.charset_idx >= 0 && ns.out0 >= 0) {
                    active.push_back({ns.charset_idx, ns.out0});
                }
            }
        }

        // Group bytes by identical target NFA-state signature (usually 2..12 equivalence classes!)
        std::array<int32_t, 256> trans{};
        trans.fill(-1);
        ByteSet legal{};

        if (!active.empty()) {
            // Compute signature hash per byte across active edges
            struct SigGroup {
                std::vector<int32_t> targets;
                std::vector<uint8_t> bytes;
            };
            std::unordered_map<uint64_t, std::vector<size_t>> sig_map;
            std::vector<SigGroup> groups;
            std::vector<int32_t> tmp;
            tmp.reserve(active.size());

            for (uint32_t b = 0; b < 256u; ++b) {
                tmp.clear();
                for (const auto& ae : active) {
                    if (charsets[static_cast<size_t>(ae.cs_idx)].test(static_cast<uint8_t>(b))) {
                        tmp.push_back(ae.target);
                    }
                }
                if (tmp.empty()) continue;
                legal.set(static_cast<uint8_t>(b));
                std::sort(tmp.begin(), tmp.end());
                tmp.erase(std::unique(tmp.begin(), tmp.end()), tmp.end());
                const uint64_t sh = hash_nfa_set(tmp);
                auto& bkt = sig_map[sh];
                size_t found = SIZE_MAX;
                for (size_t gi : bkt) {
                    if (groups[gi].targets == tmp) { found = gi; break; }
                }
                if (found == SIZE_MAX) {
                    found = groups.size();
                    groups.push_back({tmp, {static_cast<uint8_t>(b)}});
                    bkt.push_back(found);
                } else {
                    groups[found].bytes.push_back(static_cast<uint8_t>(b));
                }
            }

            for (auto& g : groups) {
                bool acc = false;
                eps_closure(g.targets, acc);
                const int32_t next_id = intern_dfa_state_locked(std::move(g.targets), acc);
                for (uint8_t b : g.bytes) {
                    trans[b] = next_id;
                }
            }
        }

        auto& ds = dfa_states[static_cast<size_t>(dfa_id)];
        ds.trans       = trans;
        ds.legal_bytes = legal;
        ds.expanded    = true;
    }

    int32_t step(int32_t dfa_id, uint8_t b) const {
        std::lock_guard<std::mutex> lk(mu);
        if (dfa_id < 0 || dfa_id >= static_cast<int32_t>(dfa_states.size())) return -1;
        if (!dfa_states[static_cast<size_t>(dfa_id)].expanded) {
            expand_locked(dfa_id);
        }
        return dfa_states[static_cast<size_t>(dfa_id)].trans[b];
    }

    bool is_accepting(int32_t dfa_id) const {
        std::lock_guard<std::mutex> lk(mu);
        if (dfa_id < 0 || dfa_id >= static_cast<int32_t>(dfa_states.size())) return false;
        return dfa_states[static_cast<size_t>(dfa_id)].accepting;
    }

    ByteSet legal_bytes_of(int32_t dfa_id) const {
        std::lock_guard<std::mutex> lk(mu);
        if (dfa_id < 0 || dfa_id >= static_cast<int32_t>(dfa_states.size())) return {};
        if (!dfa_states[static_cast<size_t>(dfa_id)].expanded) {
            expand_locked(dfa_id);
        }
        return dfa_states[static_cast<size_t>(dfa_id)].legal_bytes;
    }
};

// ============================================================================
// NFA Fragment Builder + Exact UTF-8 Codepoint Range Compiler + Regex Parser
// ============================================================================
struct NfaFrag {
    int32_t start = -1;
    int32_t end   = -1; // single open exit Eps state
};

inline NfaFrag nfa_empty(ByteDfa& dfa) {
    const int32_t s = dfa.add_state(NfaState::Eps);
    return {s, s};
}

inline NfaFrag nfa_byte(ByteDfa& dfa, uint8_t b) {
    ByteSet bs;
    bs.set(b);
    const int32_t cs = dfa.add_charset(bs);
    const int32_t e  = dfa.add_state(NfaState::Eps);
    const int32_t s  = dfa.add_state(NfaState::Bytes, e, -1, cs);
    return {s, e};
}

inline NfaFrag nfa_byteset(ByteDfa& dfa, const ByteSet& bs) {
    const int32_t cs = dfa.add_charset(bs);
    const int32_t e  = dfa.add_state(NfaState::Eps);
    const int32_t s  = dfa.add_state(NfaState::Bytes, e, -1, cs);
    return {s, e};
}

inline NfaFrag nfa_byte_range(ByteDfa& dfa, uint8_t lo, uint8_t hi) {
    ByteSet bs;
    bs.set_range(lo, hi);
    return nfa_byteset(dfa, bs);
}

inline NfaFrag nfa_concat(ByteDfa& dfa, NfaFrag a, NfaFrag b) {
    if (a.start < 0) return b;
    if (b.start < 0) return a;
    dfa.nfa[static_cast<size_t>(a.end)].out0 = b.start;
    return {a.start, b.end};
}

inline NfaFrag nfa_alt(ByteDfa& dfa, NfaFrag a, NfaFrag b) {
    if (a.start < 0) return b;
    if (b.start < 0) return a;
    const int32_t s = dfa.add_state(NfaState::Eps, a.start, b.start);
    const int32_t e = dfa.add_state(NfaState::Eps);
    dfa.nfa[static_cast<size_t>(a.end)].out0 = e;
    dfa.nfa[static_cast<size_t>(b.end)].out0 = e;
    return {s, e};
}

inline NfaFrag nfa_alt_many(ByteDfa& dfa, const std::vector<NfaFrag>& alts) {
    if (alts.empty()) return nfa_empty(dfa);
    NfaFrag cur = alts[0];
    for (size_t i = 1; i < alts.size(); ++i) {
        cur = nfa_alt(dfa, cur, alts[i]);
    }
    return cur;
}

inline NfaFrag nfa_opt(ByteDfa& dfa, NfaFrag a) {
    const int32_t e = dfa.add_state(NfaState::Eps);
    const int32_t s = dfa.add_state(NfaState::Eps, a.start, e);
    dfa.nfa[static_cast<size_t>(a.end)].out0 = e;
    return {s, e};
}

inline NfaFrag nfa_star(ByteDfa& dfa, NfaFrag a) {
    const int32_t e = dfa.add_state(NfaState::Eps);
    const int32_t s = dfa.add_state(NfaState::Eps, a.start, e);
    dfa.nfa[static_cast<size_t>(a.end)].out0 = a.start;
    dfa.nfa[static_cast<size_t>(a.end)].out1 = e;
    return {s, e};
}

inline NfaFrag nfa_plus(ByteDfa& dfa, NfaFrag a) {
    const int32_t e = dfa.add_state(NfaState::Eps);
    dfa.nfa[static_cast<size_t>(a.end)].out0 = a.start;
    dfa.nfa[static_cast<size_t>(a.end)].out1 = e;
    return {a.start, e};
}

inline NfaFrag nfa_literal(ByteDfa& dfa, std::string_view sv) {
    if (sv.empty()) return nfa_empty(dfa);
    NfaFrag cur = nfa_byte(dfa, static_cast<uint8_t>(sv[0]));
    for (size_t i = 1; i < sv.size(); ++i) {
        cur = nfa_concat(dfa, cur, nfa_byte(dfa, static_cast<uint8_t>(sv[i])));
    }
    return cur;
}

// Clone an NFA subgraph rooted at `frag` (used for {n,m} quantifiers and CFG rule inlining)
inline NfaFrag nfa_clone(ByteDfa& dfa, NfaFrag frag, CompileDeadline* dl, bool& timed_out) {
    std::unordered_map<int32_t, int32_t> remap;
    std::vector<int32_t> order;
    std::vector<int32_t> stk = {frag.start};
    remap[frag.start] = -1;
    while (!stk.empty()) {
        if (dl && dl->expired()) { timed_out = true; return {-1, -1}; }
        const int32_t u = stk.back();
        stk.pop_back();
        order.push_back(u);
        if (u == frag.end) continue;
        const NfaState& ns = dfa.nfa[static_cast<size_t>(u)];
        if (ns.out0 >= 0 && remap.find(ns.out0) == remap.end()) { remap[ns.out0] = -1; stk.push_back(ns.out0); }
        if (ns.out1 >= 0 && remap.find(ns.out1) == remap.end()) { remap[ns.out1] = -1; stk.push_back(ns.out1); }
    }
    if (remap.find(frag.end) == remap.end()) {
        remap[frag.end] = -1;
        order.push_back(frag.end);
    }
    for (int32_t u : order) {
        remap[u] = dfa.add_state(dfa.nfa[static_cast<size_t>(u)].kind, -1, -1,
                                 dfa.nfa[static_cast<size_t>(u)].charset_idx);
    }
    for (int32_t u : order) {
        if (u == frag.end) continue;
        const NfaState src = dfa.nfa[static_cast<size_t>(u)];
        auto& dst = dfa.nfa[static_cast<size_t>(remap[u])];
        dst.out0 = (src.out0 >= 0 && remap.count(src.out0)) ? remap[src.out0] : -1;
        dst.out1 = (src.out1 >= 0 && remap.count(src.out1)) ? remap[src.out1] : -1;
    }
    return {remap[frag.start], remap[frag.end]};
}

// Decode one UTF-8 codepoint from `s` starting at `pos`
inline bool decode_utf8_cp(std::string_view s, size_t& pos, uint32_t& cp) noexcept {
    if (pos >= s.size()) return false;
    const uint8_t b0 = static_cast<uint8_t>(s[pos]);
    if (b0 <= 0x7Fu) { cp = b0; ++pos; return true; }
    if ((b0 & 0xE0u) == 0xC0u && pos + 1 < s.size()) {
        cp = ((b0 & 0x1Fu) << 6) | (static_cast<uint8_t>(s[pos + 1]) & 0x3Fu);
        pos += 2; return true;
    }
    if ((b0 & 0xF0u) == 0xE0u && pos + 2 < s.size()) {
        cp = ((b0 & 0x0Fu) << 12) | ((static_cast<uint8_t>(s[pos + 1]) & 0x3Fu) << 6) |
             (static_cast<uint8_t>(s[pos + 2]) & 0x3Fu);
        pos += 3; return true;
    }
    if ((b0 & 0xF8u) == 0xF0u && pos + 3 < s.size()) {
        cp = ((b0 & 0x07u) << 18) | ((static_cast<uint8_t>(s[pos + 1]) & 0x3Fu) << 12) |
             ((static_cast<uint8_t>(s[pos + 2]) & 0x3Fu) << 6) |
             (static_cast<uint8_t>(s[pos + 3]) & 0x3Fu);
        pos += 4; return true;
    }
    cp = b0;
    ++pos;
    return true;
}

inline void encode_utf8_cp(uint32_t cp, std::string& out) {
    if (cp <= 0x7Fu) {
        out.push_back(static_cast<char>(cp));
    } else if (cp <= 0x7FFu) {
        out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else if (cp <= 0xFFFFu) {
        out.push_back(static_cast<char>(0xE0u | (cp >> 12)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else if (cp <= 0x10FFFFu) {
        out.push_back(static_cast<char>(0xF0u | (cp >> 18)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    }
}

// Emit an exact UTF-8 byte-sequence NFA fragment matching Unicode codepoints in [lo, hi] (same byte length).
void emit_utf8_same_len(ByteDfa& dfa, uint32_t lo, uint32_t hi, std::vector<NfaFrag>& out) {
    std::string a, b;
    encode_utf8_cp(lo, a);
    encode_utf8_cp(hi, b);
    if (a.size() != b.size() || a.empty()) return;
    const size_t n = a.size();
    if (n == 1) {
        out.push_back(nfa_byte_range(dfa, static_cast<uint8_t>(a[0]), static_cast<uint8_t>(b[0])));
        return;
    }
    // Split recursively along UTF-8 byte boundaries [0x80..0xBF]
    // Find first differing byte
    size_t diff = 0;
    while (diff < n && a[diff] == b[diff]) ++diff;
    if (diff == n) {
        out.push_back(nfa_literal(dfa, a));
        return;
    }
    // Check if suffix from diff+1 is full [0x80..0xBF]
    bool lo_min = true, hi_max = true;
    for (size_t i = diff + 1; i < n; ++i) {
        if (static_cast<uint8_t>(a[i]) != 0x80u) lo_min = false;
        if (static_cast<uint8_t>(b[i]) != 0xBFu) hi_max = false;
    }
    if (lo_min && hi_max) {
        NfaFrag f{-1, -1};
        for (size_t i = 0; i < diff; ++i) {
            f = nfa_concat(dfa, f, nfa_byte(dfa, static_cast<uint8_t>(a[i])));
        }
        f = nfa_concat(dfa, f, nfa_byte_range(dfa, static_cast<uint8_t>(a[diff]), static_cast<uint8_t>(b[diff])));
        for (size_t i = diff + 1; i < n; ++i) {
            f = nfa_concat(dfa, f, nfa_byte_range(dfa, 0x80u, 0xBFu));
        }
        out.push_back(f);
        return;
    }
    const uint32_t shift = static_cast<uint32_t>((n - 1 - diff) * 6);
    const uint32_t mask  = (1u << shift) - 1u;
    if (!lo_min) {
        const uint32_t split_hi = lo | mask;
        emit_utf8_same_len(dfa, lo, std::min(hi, split_hi), out);
        if (split_hi < hi) emit_utf8_same_len(dfa, split_hi + 1, hi, out);
        return;
    }
    if (!hi_max) {
        const uint32_t split_lo = hi & ~mask;
        if (lo < split_lo) emit_utf8_same_len(dfa, lo, split_lo - 1, out);
        emit_utf8_same_len(dfa, std::max(lo, split_lo), hi, out);
        return;
    }
}

NfaFrag emit_utf8_ranges(ByteDfa& dfa, const std::vector<std::pair<uint32_t, uint32_t>>& ranges) {
    // Merge & exclude UTF-16 surrogates 0xD800..0xDFFF
    std::vector<std::pair<uint32_t, uint32_t>> clean;
    for (auto [lo, hi] : ranges) {
        if (lo > hi || lo > 0x10FFFFu) continue;
        hi = std::min<uint32_t>(hi, 0x10FFFFu);
        if (hi < 0xD800u || lo > 0xDFFFu) {
            clean.push_back({lo, hi});
        } else {
            if (lo < 0xD800u) clean.push_back({lo, 0xD7FFu});
            if (hi > 0xDFFFu) clean.push_back({0xE000u, hi});
        }
    }
    if (clean.empty()) return nfa_byteset(dfa, ByteSet{}); // dead
    std::sort(clean.begin(), clean.end());
    std::vector<std::pair<uint32_t, uint32_t>> merged;
    for (auto r : clean) {
        if (merged.empty() || r.first > merged.back().second + 1) merged.push_back(r);
        else merged.back().second = std::max(merged.back().second, r.second);
    }

    // Split by UTF-8 length boundaries: [0..7F], [80..7FF], [800..FFFF], [10000..10FFFF]
    static constexpr uint32_t kBounds[4][2] = {
        {0x0000u, 0x007Fu}, {0x0080u, 0x07FFu}, {0x0800u, 0xFFFFu}, {0x10000u, 0x10FFFFu}
    };
    ByteSet ascii_bs;
    bool has_ascii = false;
    std::vector<NfaFrag> alts;
    for (auto [lo, hi] : merged) {
        for (const auto& b : kBounds) {
            const uint32_t rlo = std::max(lo, b[0]);
            const uint32_t rhi = std::min(hi, b[1]);
            if (rlo > rhi) continue;
            if (b[1] == 0x7Fu) {
                ascii_bs.set_range(static_cast<uint8_t>(rlo), static_cast<uint8_t>(rhi));
                has_ascii = true;
            } else {
                emit_utf8_same_len(dfa, rlo, rhi, alts);
            }
        }
    }
    if (has_ascii) alts.insert(alts.begin(), nfa_byteset(dfa, ascii_bs));
    return nfa_alt_many(dfa, alts);
}

std::vector<std::pair<uint32_t, uint32_t>> negate_cp_ranges(
    std::vector<std::pair<uint32_t, uint32_t>> excl) {
    std::sort(excl.begin(), excl.end());
    std::vector<std::pair<uint32_t, uint32_t>> merged;
    for (auto r : excl) {
        if (merged.empty() || r.first > merged.back().second + 1) merged.push_back(r);
        else merged.back().second = std::max(merged.back().second, r.second);
    }
    std::vector<std::pair<uint32_t, uint32_t>> res;
    uint32_t cur = 0;
    for (auto [lo, hi] : merged) {
        if (cur < lo) res.push_back({cur, lo - 1});
        if (hi >= 0x10FFFFu) return res;
        cur = hi + 1;
    }
    if (cur <= 0x10FFFFu) res.push_back({cur, 0x10FFFFu});
    return res;
}

class RegexParser {
public:
    RegexParser(std::string_view src, ByteDfa& dfa, int32_t max_depth, CompileDeadline* dl)
        : src_(src), dfa_(dfa), max_depth_(max_depth), dl_(dl) {}

    bool parse(NfaFrag& out, int32_t& err_code, std::string& err_msg) {
        pos_ = 0;
        if (pos_ < src_.size() && src_[pos_] == '^') ++pos_;
        out = parse_alt(0, err_code, err_msg);
        if (err_code != STRIX_GRAMMAR_OK) return false;
        if (pos_ < src_.size() && src_[pos_] == '$') ++pos_;
        if (pos_ != src_.size()) {
            err_code = STRIX_GRAMMAR_ERR_SYNTAX;
            err_msg  = "Unexpected trailing character in regex at offset " + std::to_string(pos_);
            return false;
        }
        return true;
    }

private:
    NfaFrag parse_alt(int32_t depth, int32_t& err_code, std::string& err_msg) {
        if (depth > max_depth_) {
            err_code = STRIX_GRAMMAR_ERR_RECURSION_DEPTH;
            err_msg  = "Regex nesting depth exceeded cap (" + std::to_string(max_depth_) + ")";
            return {-1, -1};
        }
        if (dl_ && dl_->expired()) {
            err_code = STRIX_GRAMMAR_ERR_COMPILE_TIMEOUT;
            err_msg  = "Regex compilation timed out";
            return {-1, -1};
        }
        NfaFrag lhs = parse_seq(depth, err_code, err_msg);
        if (err_code != STRIX_GRAMMAR_OK) return {-1, -1};
        while (pos_ < src_.size() && src_[pos_] == '|') {
            ++pos_;
            NfaFrag rhs = parse_seq(depth, err_code, err_msg);
            if (err_code != STRIX_GRAMMAR_OK) return {-1, -1};
            lhs = nfa_alt(dfa_, lhs, rhs);
        }
        return lhs;
    }

    NfaFrag parse_seq(int32_t depth, int32_t& err_code, std::string& err_msg) {
        NfaFrag cur = nfa_empty(dfa_);
        while (pos_ < src_.size()) {
            const char c = src_[pos_];
            if (c == '|' || c == ')') break;
            if (c == '$' && pos_ + 1 == src_.size()) break;
            NfaFrag atom = parse_quant(depth, err_code, err_msg);
            if (err_code != STRIX_GRAMMAR_OK) return {-1, -1};
            cur = nfa_concat(dfa_, cur, atom);
        }
        return cur;
    }

    NfaFrag parse_quant(int32_t depth, int32_t& err_code, std::string& err_msg) {
        NfaFrag atom = parse_atom(depth, err_code, err_msg);
        if (err_code != STRIX_GRAMMAR_OK) return {-1, -1};
        while (pos_ < src_.size()) {
            if (dl_ && dl_->expired()) {
                err_code = STRIX_GRAMMAR_ERR_COMPILE_TIMEOUT;
                err_msg  = "Regex compilation timed out";
                return {-1, -1};
            }
            const char c = src_[pos_];
            if (c == '*') {
                ++pos_;
                if (pos_ < src_.size() && src_[pos_] == '?') ++pos_;
                atom = nfa_star(dfa_, atom);
            } else if (c == '+') {
                ++pos_;
                if (pos_ < src_.size() && src_[pos_] == '?') ++pos_;
                atom = nfa_plus(dfa_, atom);
            } else if (c == '?') {
                ++pos_;
                if (pos_ < src_.size() && src_[pos_] == '?') ++pos_;
                atom = nfa_opt(dfa_, atom);
            } else if (c == '{') {
                size_t save = pos_++;
                int32_t lo = 0, hi = -1;
                bool has_lo = false, has_comma = false, has_hi = false;
                while (pos_ < src_.size() && std::isdigit(static_cast<unsigned char>(src_[pos_]))) {
                    lo = std::min(lo * 10 + (src_[pos_] - '0'), 10000);
                    has_lo = true; ++pos_;
                }
                if (pos_ < src_.size() && src_[pos_] == ',') {
                    has_comma = true; ++pos_;
                    hi = 0;
                    while (pos_ < src_.size() && std::isdigit(static_cast<unsigned char>(src_[pos_]))) {
                        hi = std::min(hi * 10 + (src_[pos_] - '0'), 10000);
                        has_hi = true; ++pos_;
                    }
                }
                if (!has_lo || pos_ >= src_.size() || src_[pos_] != '}') {
                    pos_ = save;
                    break;
                }
                ++pos_;
                if (pos_ < src_.size() && src_[pos_] == '?') ++pos_;
                if (!has_comma) hi = lo;
                if (has_hi && hi < lo) {
                    err_code = STRIX_GRAMMAR_ERR_SYNTAX;
                    err_msg  = "Invalid regex quantifier bounds {min,max}";
                    return {-1, -1};
                }
                const int32_t eff_max = has_comma ? (has_hi ? hi : lo) : lo;
                if (eff_max > 512) {
                    err_code = STRIX_GRAMMAR_ERR_SYNTAX;
                    err_msg  = "Regex quantifier bound exceeds 512";
                    return {-1, -1};
                }
                NfaFrag res = nfa_empty(dfa_);
                bool timed_out = false;
                for (int32_t i = 0; i < lo; ++i) {
                    NfaFrag copy = (i == 0 && !has_comma && lo == 1) ? atom : nfa_clone(dfa_, atom, dl_, timed_out);
                    if (timed_out) {
                        err_code = STRIX_GRAMMAR_ERR_COMPILE_TIMEOUT;
                        err_msg  = "Regex quantifier expansion timed out";
                        return {-1, -1};
                    }
                    res = nfa_concat(dfa_, res, copy);
                }
                if (has_comma && !has_hi) {
                    NfaFrag tail = nfa_clone(dfa_, atom, dl_, timed_out);
                    if (timed_out) {
                        err_code = STRIX_GRAMMAR_ERR_COMPILE_TIMEOUT;
                        err_msg  = "Regex quantifier expansion timed out";
                        return {-1, -1};
                    }
                    res = nfa_concat(dfa_, res, nfa_star(dfa_, tail));
                } else if (has_hi) {
                    for (int32_t i = lo; i < hi; ++i) {
                        NfaFrag copy = nfa_clone(dfa_, atom, dl_, timed_out);
                        if (timed_out) {
                            err_code = STRIX_GRAMMAR_ERR_COMPILE_TIMEOUT;
                            err_msg  = "Regex quantifier expansion timed out";
                            return {-1, -1};
                        }
                        res = nfa_concat(dfa_, res, nfa_opt(dfa_, copy));
                    }
                }
                atom = res;
            } else {
                break;
            }
        }
        return atom;
    }

    NfaFrag parse_atom(int32_t depth, int32_t& err_code, std::string& err_msg) {
        if (pos_ >= src_.size()) {
            err_code = STRIX_GRAMMAR_ERR_SYNTAX;
            err_msg  = "Unexpected end of regex";
            return {-1, -1};
        }
        const char c = src_[pos_];
        if (c == '(') {
            ++pos_;
            if (pos_ + 1 < src_.size() && src_[pos_] == '?' && src_[pos_ + 1] == ':') {
                pos_ += 2;
            }
            NfaFrag inner = parse_alt(depth + 1, err_code, err_msg);
            if (err_code != STRIX_GRAMMAR_OK) return {-1, -1};
            if (pos_ >= src_.size() || src_[pos_] != ')') {
                err_code = STRIX_GRAMMAR_ERR_SYNTAX;
                err_msg  = "Unclosed '(' in regex";
                return {-1, -1};
            }
            ++pos_;
            return inner;
        }
        if (c == '[') {
            return parse_char_class(err_code, err_msg);
        }
        if (c == '.') {
            ++pos_;
            // Any valid UTF-8 character except '\n'
            return emit_utf8_ranges(dfa_, negate_cp_ranges({{'\n', '\n'}}));
        }
        if (c == '\\') {
            return parse_escape(err_code, err_msg);
        }
        uint32_t cp = 0;
        decode_utf8_cp(src_, pos_, cp);
        std::string utf8;
        encode_utf8_cp(cp, utf8);
        return nfa_literal(dfa_, utf8);
    }

    void add_escape_ranges(char e, std::vector<std::pair<uint32_t, uint32_t>>& ranges, int32_t& err_code, std::string& err_msg) {
        switch (e) {
            case 'd': ranges.push_back({'0', '9'}); break;
            case 'D': {
                auto inv = negate_cp_ranges({{'0', '9'}});
                ranges.insert(ranges.end(), inv.begin(), inv.end());
                break;
            }
            case 'w':
                ranges.push_back({'0', '9'});
                ranges.push_back({'A', 'Z'});
                ranges.push_back({'_', '_'});
                ranges.push_back({'a', 'z'});
                break;
            case 'W': {
                auto inv = negate_cp_ranges({{'0', '9'}, {'A', 'Z'}, {'_', '_'}, {'a', 'z'}});
                ranges.insert(ranges.end(), inv.begin(), inv.end());
                break;
            }
            case 's':
                ranges.push_back({' ', ' '});
                ranges.push_back({'\t', '\t'});
                ranges.push_back({'\n', '\n'});
                ranges.push_back({'\r', '\r'});
                ranges.push_back({'\f', '\f'});
                break;
            case 'S': {
                auto inv = negate_cp_ranges({{' ', ' '}, {'\t', '\t'}, {'\n', '\n'}, {'\r', '\r'}, {'\f', '\f'}});
                ranges.insert(ranges.end(), inv.begin(), inv.end());
                break;
            }
            case 'n': ranges.push_back({'\n', '\n'}); break;
            case 'r': ranges.push_back({'\r', '\r'}); break;
            case 't': ranges.push_back({'\t', '\t'}); break;
            case 'x': {
                if (pos_ + 2 > src_.size()) {
                    err_code = STRIX_GRAMMAR_ERR_SYNTAX;
                    err_msg  = "Incomplete \\xHH escape in regex";
                    return;
                }
                auto hexv = [](char ch) -> int {
                    if (ch >= '0' && ch <= '9') return ch - '0';
                    if (ch >= 'a' && ch <= 'f') return ch - 'a' + 10;
                    if (ch >= 'A' && ch <= 'F') return ch - 'A' + 10;
                    return -1;
                };
                const int hi = hexv(src_[pos_]);
                const int lo = hexv(src_[pos_ + 1]);
                if (hi < 0 || lo < 0) {
                    err_code = STRIX_GRAMMAR_ERR_SYNTAX;
                    err_msg  = "Invalid hex digit in \\xHH escape";
                    return;
                }
                pos_ += 2;
                const uint32_t v = static_cast<uint32_t>((hi << 4) | lo);
                ranges.push_back({v, v});
                break;
            }
            default:
                ranges.push_back({static_cast<uint8_t>(e), static_cast<uint8_t>(e)});
                break;
        }
    }

    NfaFrag parse_escape(int32_t& err_code, std::string& err_msg) {
        ++pos_; // skip '\'
        if (pos_ >= src_.size()) {
            err_code = STRIX_GRAMMAR_ERR_SYNTAX;
            err_msg  = "Trailing '\\' in regex";
            return {-1, -1};
        }
        const char e = src_[pos_++];
        std::vector<std::pair<uint32_t, uint32_t>> ranges;
        add_escape_ranges(e, ranges, err_code, err_msg);
        if (err_code != STRIX_GRAMMAR_OK) return {-1, -1};
        return emit_utf8_ranges(dfa_, ranges);
    }

    NfaFrag parse_char_class(int32_t& err_code, std::string& err_msg) {
        ++pos_; // skip '['
        bool negated = false;
        if (pos_ < src_.size() && src_[pos_] == '^') {
            negated = true;
            ++pos_;
        }
        std::vector<std::pair<uint32_t, uint32_t>> ranges;
        bool first = true;
        while (pos_ < src_.size()) {
            if (src_[pos_] == ']' && !first) {
                ++pos_;
                return emit_utf8_ranges(dfa_, negated ? negate_cp_ranges(ranges) : ranges);
            }
            first = false;
            uint32_t cp1 = 0;
            bool single_cp = true;
            if (src_[pos_] == '\\') {
                ++pos_;
                if (pos_ >= src_.size()) {
                    err_code = STRIX_GRAMMAR_ERR_SYNTAX;
                    err_msg  = "Unclosed '[' after '\\' in regex";
                    return {-1, -1};
                }
                const char e = src_[pos_++];
                if (e == 'd' || e == 'D' || e == 'w' || e == 'W' || e == 's' || e == 'S') {
                    add_escape_ranges(e, ranges, err_code, err_msg);
                    if (err_code != STRIX_GRAMMAR_OK) return {-1, -1};
                    single_cp = false;
                } else {
                    std::vector<std::pair<uint32_t, uint32_t>> tmp;
                    add_escape_ranges(e, tmp, err_code, err_msg);
                    if (err_code != STRIX_GRAMMAR_OK || tmp.empty()) return {-1, -1};
                    cp1 = tmp[0].first;
                }
            } else {
                decode_utf8_cp(src_, pos_, cp1);
            }
            if (single_cp) {
                if (pos_ + 1 < src_.size() && src_[pos_] == '-' && src_[pos_ + 1] != ']') {
                    ++pos_; // skip '-'
                    uint32_t cp2 = 0;
                    if (src_[pos_] == '\\') {
                        ++pos_;
                        if (pos_ >= src_.size()) {
                            err_code = STRIX_GRAMMAR_ERR_SYNTAX;
                            err_msg  = "Unclosed '[' in regex range";
                            return {-1, -1};
                        }
                        std::vector<std::pair<uint32_t, uint32_t>> tmp;
                        add_escape_ranges(src_[pos_++], tmp, err_code, err_msg);
                        if (err_code != STRIX_GRAMMAR_OK || tmp.empty()) return {-1, -1};
                        cp2 = tmp[0].first;
                    } else {
                        decode_utf8_cp(src_, pos_, cp2);
                    }
                    if (cp2 < cp1) {
                        err_code = STRIX_GRAMMAR_ERR_SYNTAX;
                        err_msg  = "Inverted character class range in regex";
                        return {-1, -1};
                    }
                    ranges.push_back({cp1, cp2});
                } else {
                    ranges.push_back({cp1, cp1});
                }
            }
        }
        err_code = STRIX_GRAMMAR_ERR_SYNTAX;
        err_msg  = "Unclosed '[' in regex";
        return {-1, -1};
    }

    std::string_view src_;
    ByteDfa&         dfa_;
    int32_t          max_depth_ = 16;
    CompileDeadline* dl_        = nullptr;
    size_t           pos_       = 0;
};

bool compile_regex_dfa(std::string_view pattern,
                       int32_t max_depth,
                       CompileDeadline* dl,
                       ByteDfa& out_dfa,
                       int32_t& err_code,
                       std::string& err_msg) {
    err_code = STRIX_GRAMMAR_OK;
    RegexParser parser(pattern, out_dfa, max_depth, dl);
    NfaFrag frag{};
    if (!parser.parse(frag, err_code, err_msg)) return false;
    const int32_t m = out_dfa.add_state(NfaState::Match);
    out_dfa.nfa[static_cast<size_t>(frag.end)].out0 = m;
    out_dfa.nfa_start = frag.start;
    bool timed_out = false;
    if (!out_dfa.finalize(dl, timed_out)) {
        err_code = timed_out ? STRIX_GRAMMAR_ERR_COMPILE_TIMEOUT : STRIX_GRAMMAR_ERR_SYNTAX;
        err_msg  = timed_out ? "Regex DFA compilation timed out" : "Failed to finalize regex DFA";
        return false;
    }
    return true;
}

// ============================================================================
// Compact CFG Compiler (GBNF `::=` and Lark `:` + Built-in FlashCUA RIL & Diff)
// ============================================================================
static const char* kBuiltinFlashCuaRilCfg = R"CFG(
root ::= action
action ::= click_act | dbl_click_act | rclick_act | move_act | drag_act | type_act | scroll_act | key_act | wait_act | done_act
click_act ::= "«click!" coord "," coord "»"
dbl_click_act ::= "«double_click!" coord "," coord "»"
rclick_act ::= "«right_click!" coord "," coord "»"
move_act ::= "«move!" coord "," coord "»"
drag_act ::= "«drag!" coord "," coord "," coord "," coord "»"
type_act ::= "«type!" text "»"
scroll_act ::= "«scroll!" scroll_args "»"
scroll_args ::= dir ("," amount)? | coord "," coord "," (dir | signed_num) ("," signed_num)?
key_act ::= "«key!" keyname "»"
wait_act ::= "«wait!" ms "»"
done_act ::= "«done»"
coord ::= [0-9]{1,4}
amount ::= [0-9]{1,4}
signed_num ::= "-"? [0-9]{1,4}
ms ::= [0-9]{1,6}
dir ::= "up" | "down" | "left" | "right"
keyname ::= [a-zA-Z0-9_+.-]{1,32}
text ::= [^«»\x00-\x1f]{1,256}
)CFG";

static const char* kBuiltinUnifiedDiffCfg = R"CFG(
root ::= diff_header hunk+
diff_header ::= "--- " path "\n+++ " path "\n"
path ::= [^\n\r\x00-\x1f]{1,256}
hunk ::= "@@ -" num ("," num)? " +" num ("," num)? " @@" [^\n\r\x00-\x1f]* "\n" diff_line+
num ::= [0-9]{1,7}
diff_line ::= ("+" | "-" | " ") [^\n\r\x00-\x1f]* "\n"
)CFG";

struct CfgCompiler {
    struct RuleDef {
        std::string name;
        std::string rhs;
    };

    std::unordered_map<std::string, std::string> rules;
    std::string                                  entry_rule;

    static std::string trim(std::string_view sv) {
        size_t a = 0, b = sv.size();
        while (a < b && std::isspace(static_cast<unsigned char>(sv[a]))) ++a;
        while (b > a && std::isspace(static_cast<unsigned char>(sv[b - 1]))) --b;
        return std::string(sv.substr(a, b - a));
    }

    bool parse_rules(std::string_view src, int32_t& err_code, std::string& err_msg) {
        std::string cur_name;
        std::string cur_rhs;
        auto flush = [&]() {
            if (!cur_name.empty()) {
                if (entry_rule.empty()) entry_rule = cur_name;
                rules[cur_name] = trim(cur_rhs);
                cur_name.clear();
                cur_rhs.clear();
            }
        };

        size_t i = 0;
        while (i < src.size()) {
            size_t eol = src.find('\n', i);
            if (eol == std::string_view::npos) eol = src.size();
            std::string_view line = src.substr(i, eol - i);
            if (!line.empty() && line.back() == '\r') line.remove_suffix(1);
            i = (eol < src.size()) ? (eol + 1) : eol;

            std::string t = trim(line);
            if (t.empty() || t[0] == '#' || (t.size() >= 2 && t[0] == '/' && t[1] == '/')) continue;

            // Check if line starts a new rule: `ident ::=` or `ident :`
            size_t p = 0;
            while (p < t.size() && (std::isalnum(static_cast<unsigned char>(t[p])) || t[p] == '_' || t[p] == '-')) ++p;
            size_t q = p;
            while (q < t.size() && (t[q] == ' ' || t[q] == '\t')) ++q;
            bool is_rule = false;
            size_t rhs_start = 0;
            if (p > 0 && q + 2 < t.size() && t[q] == ':' && t[q + 1] == ':' && t[q + 2] == '=') {
                is_rule = true;
                rhs_start = q + 3;
            } else if (p > 0 && q < t.size() && t[q] == ':' && (q + 1 >= t.size() || t[q + 1] != ':')) {
                is_rule = true;
                rhs_start = q + 1;
            }
            if (is_rule) {
                flush();
                cur_name = t.substr(0, p);
                cur_rhs  = t.substr(rhs_start);
            } else if (!cur_name.empty()) {
                cur_rhs.push_back(' ');
                cur_rhs += t;
            } else {
                err_code = STRIX_GRAMMAR_ERR_SYNTAX;
                err_msg  = "CFG syntax error: expected rule definition (name ::= expr)";
                return false;
            }
        }
        flush();

        if (rules.empty()) {
            err_code = STRIX_GRAMMAR_ERR_SYNTAX;
            err_msg  = "CFG specification contains no rules";
            return false;
        }
        if (rules.count("root")) entry_rule = "root";
        else if (rules.count("start")) entry_rule = "start";
        return true;
    }

    NfaFrag compile_rule(const std::string& name,
                         int32_t depth,
                         int32_t max_depth,
                         ByteDfa& dfa,
                         CompileDeadline* dl,
                         int32_t& err_code,
                         std::string& err_msg) {
        if (depth > max_depth) {
            err_code = STRIX_GRAMMAR_ERR_RECURSION_DEPTH;
            err_msg  = "CFG recursion depth exceeded cap (" + std::to_string(max_depth) + ") at rule '" + name + "'";
            return {-1, -1};
        }
        if (dl && dl->expired()) {
            err_code = STRIX_GRAMMAR_ERR_COMPILE_TIMEOUT;
            err_msg  = "CFG compilation timed out";
            return {-1, -1};
        }
        auto it = rules.find(name);
        if (it == rules.end()) {
            err_code = STRIX_GRAMMAR_ERR_SYNTAX;
            err_msg  = "CFG references undefined rule '" + name + "'";
            return {-1, -1};
        }
        size_t pos = 0;
        const std::string_view expr = it->second;
        NfaFrag res = parse_alt(expr, pos, depth, max_depth, dfa, dl, err_code, err_msg);
        if (err_code != STRIX_GRAMMAR_OK) return {-1, -1};
        skip_ws(expr, pos);
        if (pos != expr.size()) {
            err_code = STRIX_GRAMMAR_ERR_SYNTAX;
            err_msg  = "Unexpected token in CFG rule '" + name + "' at offset " + std::to_string(pos);
            return {-1, -1};
        }
        return res;
    }

    static void skip_ws(std::string_view s, size_t& pos) {
        while (pos < s.size() && std::isspace(static_cast<unsigned char>(s[pos]))) ++pos;
    }

    NfaFrag parse_alt(std::string_view s, size_t& pos, int32_t depth, int32_t max_depth,
                      ByteDfa& dfa, CompileDeadline* dl, int32_t& err_code, std::string& err_msg) {
        if (depth > max_depth) {
            err_code = STRIX_GRAMMAR_ERR_RECURSION_DEPTH;
            err_msg  = "CFG nesting depth exceeded cap (" + std::to_string(max_depth) + ")";
            return {-1, -1};
        }
        NfaFrag lhs = parse_seq(s, pos, depth, max_depth, dfa, dl, err_code, err_msg);
        if (err_code != STRIX_GRAMMAR_OK) return {-1, -1};
        skip_ws(s, pos);
        while (pos < s.size() && s[pos] == '|') {
            ++pos;
            NfaFrag rhs = parse_seq(s, pos, depth, max_depth, dfa, dl, err_code, err_msg);
            if (err_code != STRIX_GRAMMAR_OK) return {-1, -1};
            lhs = nfa_alt(dfa, lhs, rhs);
            skip_ws(s, pos);
        }
        return lhs;
    }

    NfaFrag parse_seq(std::string_view s, size_t& pos, int32_t depth, int32_t max_depth,
                      ByteDfa& dfa, CompileDeadline* dl, int32_t& err_code, std::string& err_msg) {
        NfaFrag cur = nfa_empty(dfa);
        while (true) {
            skip_ws(s, pos);
            if (pos >= s.size() || s[pos] == '|' || s[pos] == ')') break;
            NfaFrag item = parse_quant(s, pos, depth, max_depth, dfa, dl, err_code, err_msg);
            if (err_code != STRIX_GRAMMAR_OK) return {-1, -1};
            cur = nfa_concat(dfa, cur, item);
        }
        return cur;
    }

    NfaFrag parse_quant(std::string_view s, size_t& pos, int32_t depth, int32_t max_depth,
                        ByteDfa& dfa, CompileDeadline* dl, int32_t& err_code, std::string& err_msg) {
        NfaFrag atom = parse_atom(s, pos, depth, max_depth, dfa, dl, err_code, err_msg);
        if (err_code != STRIX_GRAMMAR_OK) return {-1, -1};
        while (pos < s.size()) {
            const char c = s[pos];
            if (c == '*') { ++pos; atom = nfa_star(dfa, atom); }
            else if (c == '+') { ++pos; atom = nfa_plus(dfa, atom); }
            else if (c == '?') { ++pos; atom = nfa_opt(dfa, atom); }
            else if (c == '{') {
                size_t save = pos++;
                int32_t lo = 0, hi = -1;
                bool has_lo = false, has_comma = false, has_hi = false;
                while (pos < s.size() && std::isdigit(static_cast<unsigned char>(s[pos]))) {
                    lo = std::min(lo * 10 + (s[pos] - '0'), 10000); has_lo = true; ++pos;
                }
                if (pos < s.size() && s[pos] == ',') {
                    has_comma = true; ++pos; hi = 0;
                    while (pos < s.size() && std::isdigit(static_cast<unsigned char>(s[pos]))) {
                        hi = std::min(hi * 10 + (s[pos] - '0'), 10000); has_hi = true; ++pos;
                    }
                }
                if (!has_lo || pos >= s.size() || s[pos] != '}') { pos = save; break; }
                ++pos;
                if (!has_comma) hi = lo;
                if (has_hi && hi < lo) {
                    err_code = STRIX_GRAMMAR_ERR_SYNTAX;
                    err_msg  = "Invalid CFG quantifier {min,max}";
                    return {-1, -1};
                }
                if ((has_hi ? hi : lo) > 512) {
                    err_code = STRIX_GRAMMAR_ERR_SYNTAX;
                    err_msg  = "CFG quantifier bound exceeds 512";
                    return {-1, -1};
                }
                NfaFrag res = nfa_empty(dfa);
                bool timed_out = false;
                for (int32_t i = 0; i < lo; ++i) {
                    NfaFrag cp = nfa_clone(dfa, atom, dl, timed_out);
                    if (timed_out) { err_code = STRIX_GRAMMAR_ERR_COMPILE_TIMEOUT; err_msg = "CFG compile timed out"; return {-1, -1}; }
                    res = nfa_concat(dfa, res, cp);
                }
                if (has_comma && !has_hi) {
                    NfaFrag cp = nfa_clone(dfa, atom, dl, timed_out);
                    if (timed_out) { err_code = STRIX_GRAMMAR_ERR_COMPILE_TIMEOUT; err_msg = "CFG compile timed out"; return {-1, -1}; }
                    res = nfa_concat(dfa, res, nfa_star(dfa, cp));
                } else if (has_hi) {
                    for (int32_t i = lo; i < hi; ++i) {
                        NfaFrag cp = nfa_clone(dfa, atom, dl, timed_out);
                        if (timed_out) { err_code = STRIX_GRAMMAR_ERR_COMPILE_TIMEOUT; err_msg = "CFG compile timed out"; return {-1, -1}; }
                        res = nfa_concat(dfa, res, nfa_opt(dfa, cp));
                    }
                }
                atom = res;
            } else {
                break;
            }
        }
        return atom;
    }

    NfaFrag parse_atom(std::string_view s, size_t& pos, int32_t depth, int32_t max_depth,
                       ByteDfa& dfa, CompileDeadline* dl, int32_t& err_code, std::string& err_msg) {
        skip_ws(s, pos);
        if (pos >= s.size()) {
            err_code = STRIX_GRAMMAR_ERR_SYNTAX;
            err_msg  = "Unexpected end of CFG expression";
            return {-1, -1};
        }
        const char c = s[pos];
        if (c == '(') {
            ++pos;
            NfaFrag inner = parse_alt(s, pos, depth + 1, max_depth, dfa, dl, err_code, err_msg);
            if (err_code != STRIX_GRAMMAR_OK) return {-1, -1};
            skip_ws(s, pos);
            if (pos >= s.size() || s[pos] != ')') {
                err_code = STRIX_GRAMMAR_ERR_SYNTAX;
                err_msg  = "Unclosed '(' in CFG";
                return {-1, -1};
            }
            ++pos;
            return inner;
        }
        if (c == '"' || c == '\'') {
            const char q = c;
            ++pos;
            std::string lit;
            while (pos < s.size() && s[pos] != q) {
                if (s[pos] == '\\' && pos + 1 < s.size()) {
                    ++pos;
                    const char e = s[pos++];
                    switch (e) {
                        case 'n': lit.push_back('\n'); break;
                        case 'r': lit.push_back('\r'); break;
                        case 't': lit.push_back('\t'); break;
                        case '\\': lit.push_back('\\'); break;
                        case '"': lit.push_back('"'); break;
                        case '\'': lit.push_back('\''); break;
                        case 'x': {
                            if (pos + 2 <= s.size()) {
                                auto hv = [](char ch) -> int {
                                    if (ch >= '0' && ch <= '9') return ch - '0';
                                    if (ch >= 'a' && ch <= 'f') return ch - 'a' + 10;
                                    if (ch >= 'A' && ch <= 'F') return ch - 'A' + 10;
                                    return -1;
                                };
                                int a = hv(s[pos]), b = hv(s[pos + 1]);
                                if (a >= 0 && b >= 0) {
                                    lit.push_back(static_cast<char>((a << 4) | b));
                                    pos += 2;
                                    break;
                                }
                            }
                            err_code = STRIX_GRAMMAR_ERR_SYNTAX;
                            err_msg  = "Invalid \\xHH escape in CFG string literal";
                            return {-1, -1};
                        }
                        default: lit.push_back(e); break;
                    }
                } else {
                    lit.push_back(s[pos++]);
                }
            }
            if (pos >= s.size() || s[pos] != q) {
                err_code = STRIX_GRAMMAR_ERR_SYNTAX;
                err_msg  = "Unterminated string literal in CFG";
                return {-1, -1};
            }
            ++pos;
            return nfa_literal(dfa, lit);
        }
        if (c == '[') {
            // Find matching ']' and delegate directly to RegexParser!
            size_t start = pos++;
            if (pos < s.size() && s[pos] == '^') ++pos;
            if (pos < s.size() && s[pos] == ']') ++pos;
            while (pos < s.size() && s[pos] != ']') {
                if (s[pos] == '\\' && pos + 1 < s.size()) pos += 2;
                else ++pos;
            }
            if (pos >= s.size()) {
                err_code = STRIX_GRAMMAR_ERR_SYNTAX;
                err_msg  = "Unterminated '[' char class in CFG";
                return {-1, -1};
            }
            ++pos;
            RegexParser rp(s.substr(start, pos - start), dfa, max_depth, dl);
            NfaFrag f{};
            if (!rp.parse(f, err_code, err_msg)) return {-1, -1};
            return f;
        }
        if (c == '/') {
            size_t start = ++pos;
            while (pos < s.size() && s[pos] != '/') {
                if (s[pos] == '\\' && pos + 1 < s.size()) pos += 2;
                else ++pos;
            }
            if (pos >= s.size()) {
                err_code = STRIX_GRAMMAR_ERR_SYNTAX;
                err_msg  = "Unterminated /regex/ literal in CFG";
                return {-1, -1};
            }
            std::string_view re = s.substr(start, pos - start);
            ++pos;
            RegexParser rp(re, dfa, max_depth, dl);
            NfaFrag f{};
            if (!rp.parse(f, err_code, err_msg)) return {-1, -1};
            return f;
        }
        if (std::isalpha(static_cast<unsigned char>(c)) || c == '_') {
            size_t start = pos;
            while (pos < s.size() && (std::isalnum(static_cast<unsigned char>(s[pos])) || s[pos] == '_' || s[pos] == '-')) {
                ++pos;
            }
            return compile_rule(std::string(s.substr(start, pos - start)), depth + 1, max_depth, dfa, dl, err_code, err_msg);
        }
        err_code = STRIX_GRAMMAR_ERR_SYNTAX;
        err_msg  = std::string("Unexpected character '") + c + "' in CFG";
        return {-1, -1};
    }
};

bool compile_cfg_dfa(std::string_view cfg_spec,
                     int32_t max_depth,
                     CompileDeadline* dl,
                     ByteDfa& out_dfa,
                     int32_t& err_code,
                     std::string& err_msg) {
    err_code = STRIX_GRAMMAR_OK;
    std::string_view effective = cfg_spec;
    if (effective == "@flashcua_ril" || effective.empty()) {
        effective = kBuiltinFlashCuaRilCfg;
    } else if (effective == "@unified_diff") {
        effective = kBuiltinUnifiedDiffCfg;
    }
    CfgCompiler cc;
    if (!cc.parse_rules(effective, err_code, err_msg)) return false;
    NfaFrag frag = cc.compile_rule(cc.entry_rule, 0, max_depth, out_dfa, dl, err_code, err_msg);
    if (err_code != STRIX_GRAMMAR_OK) return false;
    const int32_t m = out_dfa.add_state(NfaState::Match);
    out_dfa.nfa[static_cast<size_t>(frag.end)].out0 = m;
    out_dfa.nfa_start = frag.start;
    bool timed_out = false;
    if (!out_dfa.finalize(dl, timed_out)) {
        err_code = timed_out ? STRIX_GRAMMAR_ERR_COMPILE_TIMEOUT : STRIX_GRAMMAR_ERR_SYNTAX;
        err_msg  = timed_out ? "CFG DFA compilation timed out" : "Failed to finalize CFG DFA";
        return false;
    }
    return true;
}

// ============================================================================
// Minimal Zero-Dependency JSON Parser (with Depth Cap & Timeout Enforcement)
// ============================================================================
struct JsonVal {
    enum Type : uint8_t { Null, Bool, Int, Double, String, Array, Object };
    Type                                      type = Null;
    bool                                      bval = false;
    int64_t                                   ival = 0;
    double                                    dval = 0.0;
    std::string                               sval;
    std::vector<JsonVal>                      arr;
    std::vector<std::pair<std::string, JsonVal>> obj; // preserves key declaration order!

    const JsonVal* find(std::string_view k) const noexcept {
        if (type != Object) return nullptr;
        for (const auto& kv : obj) {
            if (kv.first == k) return &kv.second;
        }
        return nullptr;
    }
    bool is_number() const noexcept { return type == Int || type == Double; }
    double as_double() const noexcept { return type == Int ? static_cast<double>(ival) : dval; }
};

std::string json_escape_string(std::string_view s) {
    std::string out;
    out.reserve(s.size() + 4);
    for (unsigned char c : s) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20u) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(c));
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(c));
                }
                break;
        }
    }
    return out;
}

class JsonParser {
public:
    JsonParser(std::string_view s, int32_t max_depth, CompileDeadline* dl)
        : s_(s), max_depth_(max_depth), dl_(dl) {}

    bool parse(JsonVal& out, int32_t& err_code, std::string& err_msg) {
        err_code = STRIX_GRAMMAR_OK;
        skip_ws();
        if (!parse_value(out, 0, err_code, err_msg)) return false;
        skip_ws();
        if (pos_ != s_.size()) {
            err_code = STRIX_GRAMMAR_ERR_SYNTAX;
            err_msg  = "Unexpected trailing tokens in JSON at offset " + std::to_string(pos_);
            return false;
        }
        return true;
    }

private:
    void skip_ws() noexcept {
        while (pos_ < s_.size() && (s_[pos_] == ' ' || s_[pos_] == '\t' || s_[pos_] == '\n' || s_[pos_] == '\r')) {
            ++pos_;
        }
    }

    bool parse_value(JsonVal& out, int32_t depth, int32_t& err_code, std::string& err_msg) {
        if (depth > max_depth_) {
            err_code = STRIX_GRAMMAR_ERR_RECURSION_DEPTH;
            err_msg  = "JSON nesting depth exceeded cap (" + std::to_string(max_depth_) + ")";
            return false;
        }
        if (dl_ && dl_->expired()) {
            err_code = STRIX_GRAMMAR_ERR_COMPILE_TIMEOUT;
            err_msg  = "JSON schema parsing timed out";
            return false;
        }
        skip_ws();
        if (pos_ >= s_.size()) {
            err_code = STRIX_GRAMMAR_ERR_SYNTAX;
            err_msg  = "Unexpected end of JSON input";
            return false;
        }
        const char c = s_[pos_];
        if (c == '{') return parse_object(out, depth, err_code, err_msg);
        if (c == '[') return parse_array(out, depth, err_code, err_msg);
        if (c == '"') {
            out.type = JsonVal::String;
            return parse_string(out.sval, err_code, err_msg);
        }
        if (c == 't' && s_.substr(pos_, 4) == "true") {
            pos_ += 4; out.type = JsonVal::Bool; out.bval = true; return true;
        }
        if (c == 'f' && s_.substr(pos_, 5) == "false") {
            pos_ += 5; out.type = JsonVal::Bool; out.bval = false; return true;
        }
        if (c == 'n' && s_.substr(pos_, 4) == "null") {
            pos_ += 4; out.type = JsonVal::Null; return true;
        }
        if (c == '-' || (c >= '0' && c <= '9')) return parse_number(out, err_code, err_msg);

        err_code = STRIX_GRAMMAR_ERR_SYNTAX;
        err_msg  = std::string("Invalid JSON token '") + c + "' at offset " + std::to_string(pos_);
        return false;
    }

    bool parse_object(JsonVal& out, int32_t depth, int32_t& err_code, std::string& err_msg) {
        out.type = JsonVal::Object;
        ++pos_; // '{'
        skip_ws();
        if (pos_ < s_.size() && s_[pos_] == '}') { ++pos_; return true; }
        while (pos_ < s_.size()) {
            skip_ws();
            if (pos_ >= s_.size() || s_[pos_] != '"') {
                err_code = STRIX_GRAMMAR_ERR_SYNTAX;
                err_msg  = "Expected object key string in JSON";
                return false;
            }
            std::string key;
            if (!parse_string(key, err_code, err_msg)) return false;
            skip_ws();
            if (pos_ >= s_.size() || s_[pos_] != ':') {
                err_code = STRIX_GRAMMAR_ERR_SYNTAX;
                err_msg  = "Expected ':' after JSON object key";
                return false;
            }
            ++pos_;
            JsonVal val;
            if (!parse_value(val, depth + 1, err_code, err_msg)) return false;
            out.obj.emplace_back(std::move(key), std::move(val));
            skip_ws();
            if (pos_ < s_.size() && s_[pos_] == ',') { ++pos_; continue; }
            if (pos_ < s_.size() && s_[pos_] == '}') { ++pos_; return true; }
            err_code = STRIX_GRAMMAR_ERR_SYNTAX;
            err_msg  = "Expected ',' or '}' in JSON object";
            return false;
        }
        err_code = STRIX_GRAMMAR_ERR_SYNTAX;
        err_msg  = "Unterminated JSON object";
        return false;
    }

    bool parse_array(JsonVal& out, int32_t depth, int32_t& err_code, std::string& err_msg) {
        out.type = JsonVal::Array;
        ++pos_; // '['
        skip_ws();
        if (pos_ < s_.size() && s_[pos_] == ']') { ++pos_; return true; }
        while (pos_ < s_.size()) {
            JsonVal elem;
            if (!parse_value(elem, depth + 1, err_code, err_msg)) return false;
            out.arr.push_back(std::move(elem));
            skip_ws();
            if (pos_ < s_.size() && s_[pos_] == ',') { ++pos_; continue; }
            if (pos_ < s_.size() && s_[pos_] == ']') { ++pos_; return true; }
            err_code = STRIX_GRAMMAR_ERR_SYNTAX;
            err_msg  = "Expected ',' or ']' in JSON array";
            return false;
        }
        err_code = STRIX_GRAMMAR_ERR_SYNTAX;
        err_msg  = "Unterminated JSON array";
        return false;
    }

    bool parse_string(std::string& out, int32_t& err_code, std::string& err_msg) {
        ++pos_; // '"'
        out.clear();
        while (pos_ < s_.size()) {
            const unsigned char c = static_cast<unsigned char>(s_[pos_++]);
            if (c == '"') return true;
            if (c < 0x20u) {
                err_code = STRIX_GRAMMAR_ERR_SYNTAX;
                err_msg  = "Unescaped control character in JSON string";
                return false;
            }
            if (c == '\\') {
                if (pos_ >= s_.size()) {
                    err_code = STRIX_GRAMMAR_ERR_SYNTAX;
                    err_msg  = "Unterminated escape in JSON string";
                    return false;
                }
                const char e = s_[pos_++];
                switch (e) {
                    case '"':  out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/':  out.push_back('/'); break;
                    case 'b':  out.push_back('\b'); break;
                    case 'f':  out.push_back('\f'); break;
                    case 'n':  out.push_back('\n'); break;
                    case 'r':  out.push_back('\r'); break;
                    case 't':  out.push_back('\t'); break;
                    case 'u': {
                        if (pos_ + 4 > s_.size()) {
                            err_code = STRIX_GRAMMAR_ERR_SYNTAX;
                            err_msg  = "Incomplete \\uXXXX escape in JSON string";
                            return false;
                        }
                        uint32_t cp = 0;
                        for (int i = 0; i < 4; ++i) {
                            const char h = s_[pos_++];
                            cp <<= 4;
                            if (h >= '0' && h <= '9') cp |= static_cast<uint32_t>(h - '0');
                            else if (h >= 'a' && h <= 'f') cp |= static_cast<uint32_t>(h - 'a' + 10);
                            else if (h >= 'A' && h <= 'F') cp |= static_cast<uint32_t>(h - 'A' + 10);
                            else {
                                err_code = STRIX_GRAMMAR_ERR_SYNTAX;
                                err_msg  = "Invalid hex digit in \\uXXXX escape";
                                return false;
                            }
                        }
                        if (cp >= 0xD800u && cp <= 0xDBFFu && pos_ + 6 <= s_.size() &&
                            s_[pos_] == '\\' && s_[pos_ + 1] == 'u') {
                            uint32_t lo = 0;
                            bool ok = true;
                            for (int i = 0; i < 4; ++i) {
                                const char h = s_[pos_ + 2 + i];
                                lo <<= 4;
                                if (h >= '0' && h <= '9') lo |= static_cast<uint32_t>(h - '0');
                                else if (h >= 'a' && h <= 'f') lo |= static_cast<uint32_t>(h - 'a' + 10);
                                else if (h >= 'A' && h <= 'F') lo |= static_cast<uint32_t>(h - 'A' + 10);
                                else ok = false;
                            }
                            if (ok && lo >= 0xDC00u && lo <= 0xDFFFu) {
                                pos_ += 6;
                                cp = 0x10000u + (((cp - 0xD800u) << 10) | (lo - 0xDC00u));
                            }
                        }
                        encode_utf8_cp(cp, out);
                        break;
                    }
                    default:
                        err_code = STRIX_GRAMMAR_ERR_SYNTAX;
                        err_msg  = "Invalid escape sequence in JSON string";
                        return false;
                }
            } else {
                out.push_back(static_cast<char>(c));
            }
        }
        err_code = STRIX_GRAMMAR_ERR_SYNTAX;
        err_msg  = "Unterminated JSON string";
        return false;
    }

    bool parse_number(JsonVal& out, int32_t& err_code, std::string& err_msg) {
        const size_t start = pos_;
        bool is_float = false;
        if (s_[pos_] == '-') ++pos_;
        if (pos_ >= s_.size() || !std::isdigit(static_cast<unsigned char>(s_[pos_]))) {
            err_code = STRIX_GRAMMAR_ERR_SYNTAX;
            err_msg  = "Invalid JSON number";
            return false;
        }
        if (s_[pos_] == '0') {
            ++pos_;
        } else {
            while (pos_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[pos_]))) ++pos_;
        }
        if (pos_ < s_.size() && s_[pos_] == '.') {
            is_float = true;
            ++pos_;
            if (pos_ >= s_.size() || !std::isdigit(static_cast<unsigned char>(s_[pos_]))) {
                err_code = STRIX_GRAMMAR_ERR_SYNTAX;
                err_msg  = "Invalid JSON fractional number";
                return false;
            }
            while (pos_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[pos_]))) ++pos_;
        }
        if (pos_ < s_.size() && (s_[pos_] == 'e' || s_[pos_] == 'E')) {
            is_float = true;
            ++pos_;
            if (pos_ < s_.size() && (s_[pos_] == '+' || s_[pos_] == '-')) ++pos_;
            if (pos_ >= s_.size() || !std::isdigit(static_cast<unsigned char>(s_[pos_]))) {
                err_code = STRIX_GRAMMAR_ERR_SYNTAX;
                err_msg  = "Invalid JSON exponent";
                return false;
            }
            while (pos_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[pos_]))) ++pos_;
        }
        std::string num_str(s_.substr(start, pos_ - start));
        if (!is_float) {
            char* endp = nullptr;
            const long long v = std::strtoll(num_str.c_str(), &endp, 10);
            if (endp && *endp == '\0') {
                out.type = JsonVal::Int;
                out.ival = static_cast<int64_t>(v);
                return true;
            }
        }
        out.type = JsonVal::Double;
        out.dval = std::strtod(num_str.c_str(), nullptr);
        return true;
    }

    std::string_view s_;
    int32_t          max_depth_ = 16;
    CompileDeadline* dl_        = nullptr;
    size_t           pos_       = 0;
};

// ============================================================================
// JSON Schema IR & Exact Byte-Level CoW PDA Automaton
// ============================================================================
struct SchemaNode {
    enum Kind : uint8_t {
        Any = 0,
        Null,
        Boolean,
        Integer,
        Number,
        String,
        Array,
        Object,
        Literal, // exact ASCII/UTF-8 bytes (e.g. "null", "true", "false", or exact quoted const string)
        AnyOf
    };

    Kind    kind = Any;
    // String bounds
    int64_t min_length = 0;
    int64_t max_length = -1;
    int32_t pattern_dfa = -1;
    // Integer / Number bounds
    bool    has_min  = false;
    bool    has_max  = false;
    bool    excl_min = false;
    bool    excl_max = false;
    int64_t min_int  = std::numeric_limits<int64_t>::min();
    int64_t max_int  = std::numeric_limits<int64_t>::max();
    double  min_val  = -std::numeric_limits<double>::infinity();
    double  max_val  =  std::numeric_limits<double>::infinity();
    // Array
    int32_t items_schema = -1;
    int64_t min_items    = 0;
    int64_t max_items    = -1;
    // Object
    struct Prop {
        std::string key;          // raw key
        std::string escaped_key;  // JSON-escaped key inside quotes (without outer '"')
        int32_t     schema_id = -1;
        bool        required  = false;
    };
    std::vector<Prop> props;
    uint64_t          required_mask = 0;
    bool              allow_additional = false;
    int32_t           additional_schema = -1;
    // Literal / AnyOf
    std::string          literal_bytes;
    std::vector<int32_t> children;
};

struct JsonSchemaProgram {
    std::vector<SchemaNode>               nodes;
    std::vector<std::unique_ptr<ByteDfa>> pattern_dfas;
    int32_t                               root_schema = -1;

    static bool is_unsupported_keyword(std::string_view k) noexcept {
        static constexpr std::string_view kUnsupported[] = {
            "$ref", "$defs", "definitions", "$dynamicRef", "$recursiveRef",
            "patternProperties", "dependentSchemas", "dependentRequired", "dependencies",
            "not", "if", "then", "else", "uniqueItems", "multipleOf",
            "allOf", "oneOf", "contains", "minContains", "maxContains",
            "propertyNames", "unevaluatedProperties", "unevaluatedItems",
            "prefixItems", "minProperties", "maxProperties"
        };
        for (auto u : kUnsupported) {
            if (k == u) return true;
        }
        return false;
    }

    int32_t compile_const_value(const JsonVal& v, int32_t depth, int32_t max_depth,
                                CompileDeadline* dl, int32_t& err_code, std::string& err_msg) {
        if (depth > max_depth) {
            err_code = STRIX_GRAMMAR_ERR_RECURSION_DEPTH;
            err_msg  = "Schema const/enum nesting depth exceeded cap (" + std::to_string(max_depth) + ")";
            return -1;
        }
        if (dl && dl->expired()) {
            err_code = STRIX_GRAMMAR_ERR_COMPILE_TIMEOUT;
            err_msg  = "Schema compilation timed out";
            return -1;
        }
        SchemaNode sn{};
        switch (v.type) {
            case JsonVal::Null:
                sn.kind = SchemaNode::Literal;
                sn.literal_bytes = "null";
                break;
            case JsonVal::Bool:
                sn.kind = SchemaNode::Literal;
                sn.literal_bytes = v.bval ? "true" : "false";
                break;
            case JsonVal::Int:
                sn.kind = SchemaNode::Literal;
                sn.literal_bytes = std::to_string(v.ival);
                break;
            case JsonVal::Double: {
                char buf[64];
                std::snprintf(buf, sizeof(buf), "%.17g", v.dval);
                sn.kind = SchemaNode::Literal;
                sn.literal_bytes = buf;
                break;
            }
            case JsonVal::String:
                sn.kind = SchemaNode::Literal;
                sn.literal_bytes = "\"" + json_escape_string(v.sval) + "\"";
                break;
            case JsonVal::Array: {
                // Exact fixed-length array literal -> compile as AnyOf or exact tuple?
                // For exact const array literal, serialize canonical JSON or single-element check
                sn.kind = SchemaNode::Array;
                sn.min_items = static_cast<int64_t>(v.arr.size());
                sn.max_items = static_cast<int64_t>(v.arr.size());
                if (!v.arr.empty()) {
                    SchemaNode uni{};
                    uni.kind = SchemaNode::AnyOf;
                    for (const auto& el : v.arr) {
                        const int32_t cid = compile_const_value(el, depth + 1, max_depth, dl, err_code, err_msg);
                        if (err_code != STRIX_GRAMMAR_OK) return -1;
                        uni.children.push_back(cid);
                    }
                    const int32_t uid = static_cast<int32_t>(nodes.size());
                    nodes.push_back(std::move(uni));
                    sn.items_schema = uid;
                }
                break;
            }
            case JsonVal::Object: {
                sn.kind = SchemaNode::Object;
                sn.allow_additional = false;
                for (size_t i = 0; i < v.obj.size(); ++i) {
                    const int32_t cid = compile_const_value(v.obj[i].second, depth + 1, max_depth, dl, err_code, err_msg);
                    if (err_code != STRIX_GRAMMAR_OK) return -1;
                    SchemaNode::Prop pr{};
                    pr.key         = v.obj[i].first;
                    pr.escaped_key = json_escape_string(pr.key);
                    pr.schema_id   = cid;
                    pr.required    = true;
                    if (i < 64) sn.required_mask |= (1ULL << i);
                    sn.props.push_back(std::move(pr));
                }
                break;
            }
        }
        const int32_t id = static_cast<int32_t>(nodes.size());
        nodes.push_back(std::move(sn));
        return id;
    }

    int32_t compile_schema_node(const JsonVal& jv,
                                int32_t depth,
                                int32_t max_depth,
                                bool strict_mode,
                                CompileDeadline* dl,
                                int32_t& err_code,
                                std::string& err_msg) {
        if (depth > max_depth) {
            err_code = STRIX_GRAMMAR_ERR_RECURSION_DEPTH;
            err_msg  = "JSON Schema recursion depth exceeded cap (" + std::to_string(max_depth) + ")";
            return -1;
        }
        if (dl && dl->expired()) {
            err_code = STRIX_GRAMMAR_ERR_COMPILE_TIMEOUT;
            err_msg  = "JSON Schema compilation timed out";
            return -1;
        }
        if (jv.type == JsonVal::Bool) {
            if (!jv.bval) {
                err_code = STRIX_GRAMMAR_ERR_SYNTAX;
                err_msg  = "Unsatisfiable boolean schema 'false'";
                return -1;
            }
            const int32_t id = static_cast<int32_t>(nodes.size());
            nodes.push_back(SchemaNode{SchemaNode::Any});
            return id;
        }
        if (jv.type != JsonVal::Object) {
            err_code = STRIX_GRAMMAR_ERR_SYNTAX;
            err_msg  = "JSON Schema node must be an object";
            return -1;
        }

        // Unwrap OpenAI response_format.json_schema wrapper `{ "name": "...", "strict": true, "schema": { ... } }`
        if (depth == 0) {
            if (const JsonVal* inner = jv.find("schema"); inner && inner->type == JsonVal::Object && !jv.find("type") && !jv.find("anyOf")) {
                bool eff_strict = strict_mode;
                if (const JsonVal* st = jv.find("strict"); st && st->type == JsonVal::Bool) {
                    eff_strict = st->bval;
                }
                return compile_schema_node(*inner, depth, max_depth, eff_strict, dl, err_code, err_msg);
            }
        }

        // Explicitly reject unsupported keywords!
        for (const auto& kv : jv.obj) {
            if (is_unsupported_keyword(kv.first)) {
                err_code = STRIX_GRAMMAR_ERR_UNSUPPORTED_KEYWORD;
                err_msg  = "Unsupported JSON Schema keyword '" + kv.first + "'";
                return -1;
            }
        }

        if (const JsonVal* st = jv.find("strict"); st && st->type == JsonVal::Bool) {
            strict_mode = st->bval;
        }

        // const
        if (const JsonVal* cv = jv.find("const")) {
            return compile_const_value(*cv, depth + 1, max_depth, dl, err_code, err_msg);
        }

        // enum
        if (const JsonVal* ev = jv.find("enum")) {
            if (ev->type != JsonVal::Array || ev->arr.empty()) {
                err_code = STRIX_GRAMMAR_ERR_SYNTAX;
                err_msg  = "JSON Schema 'enum' must be a non-empty array";
                return -1;
            }
            SchemaNode sn{};
            sn.kind = SchemaNode::AnyOf;
            for (const auto& item : ev->arr) {
                const int32_t cid = compile_const_value(item, depth + 1, max_depth, dl, err_code, err_msg);
                if (err_code != STRIX_GRAMMAR_OK) return -1;
                sn.children.push_back(cid);
            }
            const int32_t id = static_cast<int32_t>(nodes.size());
            nodes.push_back(std::move(sn));
            return id;
        }

        // anyOf
        if (const JsonVal* ao = jv.find("anyOf")) {
            if (ao->type != JsonVal::Array || ao->arr.empty()) {
                err_code = STRIX_GRAMMAR_ERR_SYNTAX;
                err_msg  = "JSON Schema 'anyOf' must be a non-empty array";
                return -1;
            }
            SchemaNode sn{};
            sn.kind = SchemaNode::AnyOf;
            for (const auto& branch : ao->arr) {
                const int32_t cid = compile_schema_node(branch, depth + 1, max_depth, strict_mode, dl, err_code, err_msg);
                if (err_code != STRIX_GRAMMAR_OK) return -1;
                sn.children.push_back(cid);
            }
            const int32_t id = static_cast<int32_t>(nodes.size());
            nodes.push_back(std::move(sn));
            return id;
        }

        // type: string or array of strings
        const JsonVal* tv = jv.find("type");
        if (tv && tv->type == JsonVal::Array) {
            if (tv->arr.empty()) {
                err_code = STRIX_GRAMMAR_ERR_SYNTAX;
                err_msg  = "JSON Schema 'type' array must be non-empty";
                return -1;
            }
            SchemaNode sn{};
            sn.kind = SchemaNode::AnyOf;
            for (const auto& titem : tv->arr) {
                if (titem.type != JsonVal::String) {
                    err_code = STRIX_GRAMMAR_ERR_SYNTAX;
                    err_msg  = "JSON Schema 'type' array elements must be strings";
                    return -1;
                }
                JsonVal sub = jv;
                for (auto& kv : sub.obj) {
                    if (kv.first == "type") { kv.second = titem; break; }
                }
                const int32_t cid = compile_schema_node(sub, depth + 1, max_depth, strict_mode, dl, err_code, err_msg);
                if (err_code != STRIX_GRAMMAR_OK) return -1;
                sn.children.push_back(cid);
            }
            const int32_t id = static_cast<int32_t>(nodes.size());
            nodes.push_back(std::move(sn));
            return id;
        }

        std::string type_name;
        if (tv) {
            if (tv->type != JsonVal::String) {
                err_code = STRIX_GRAMMAR_ERR_SYNTAX;
                err_msg  = "JSON Schema 'type' must be a string or array of strings";
                return -1;
            }
            type_name = tv->sval;
        } else if (jv.find("properties")) {
            type_name = "object";
        } else if (jv.find("items")) {
            type_name = "array";
        } else {
            const int32_t id = static_cast<int32_t>(nodes.size());
            nodes.push_back(SchemaNode{SchemaNode::Any});
            return id;
        }

        SchemaNode sn{};
        if (type_name == "null") {
            sn.kind = SchemaNode::Null;
        } else if (type_name == "boolean") {
            sn.kind = SchemaNode::Boolean;
        } else if (type_name == "string") {
            sn.kind = SchemaNode::String;
            if (const JsonVal* ml = jv.find("minLength"); ml && ml->is_number()) {
                sn.min_length = std::max<int64_t>(0, static_cast<int64_t>(ml->as_double()));
            }
            if (const JsonVal* xl = jv.find("maxLength"); xl && xl->is_number()) {
                sn.max_length = static_cast<int64_t>(xl->as_double());
                if (sn.max_length < sn.min_length) {
                    err_code = STRIX_GRAMMAR_ERR_SYNTAX;
                    err_msg  = "JSON Schema maxLength < minLength";
                    return -1;
                }
            }
            if (const JsonVal* pat = jv.find("pattern"); pat && pat->type == JsonVal::String) {
                auto pdfa = std::make_unique<ByteDfa>();
                if (!compile_regex_dfa(pat->sval, max_depth, dl, *pdfa, err_code, err_msg)) {
                    return -1;
                }
                sn.pattern_dfa = static_cast<int32_t>(pattern_dfas.size());
                pattern_dfas.push_back(std::move(pdfa));
            }
        } else if (type_name == "integer" || type_name == "number") {
            sn.kind = (type_name == "integer") ? SchemaNode::Integer : SchemaNode::Number;
            if (const JsonVal* mn = jv.find("minimum"); mn && mn->is_number()) {
                sn.has_min = true;
                sn.min_val = mn->as_double();
                sn.min_int = (mn->type == JsonVal::Int) ? mn->ival : static_cast<int64_t>(std::ceil(mn->dval));
            }
            if (const JsonVal* emn = jv.find("exclusiveMinimum"); emn && emn->is_number()) {
                sn.has_min  = true;
                sn.excl_min = true;
                sn.min_val  = emn->as_double();
                sn.min_int  = (emn->type == JsonVal::Int) ? (emn->ival + 1) : static_cast<int64_t>(std::floor(emn->dval) + 1.0);
            }
            if (const JsonVal* mx = jv.find("maximum"); mx && mx->is_number()) {
                sn.has_max = true;
                sn.max_val = mx->as_double();
                sn.max_int = (mx->type == JsonVal::Int) ? mx->ival : static_cast<int64_t>(std::floor(mx->dval));
            }
            if (const JsonVal* emx = jv.find("exclusiveMaximum"); emx && emx->is_number()) {
                sn.has_max  = true;
                sn.excl_max = true;
                sn.max_val  = emx->as_double();
                sn.max_int  = (emx->type == JsonVal::Int) ? (emx->ival - 1) : static_cast<int64_t>(std::ceil(emx->dval) - 1.0);
            }
            if (sn.has_min && sn.has_max) {
                if ((sn.kind == SchemaNode::Integer && sn.min_int > sn.max_int) ||
                    (sn.kind == SchemaNode::Number && (sn.min_val > sn.max_val || (sn.min_val == sn.max_val && (sn.excl_min || sn.excl_max))))) {
                    err_code = STRIX_GRAMMAR_ERR_SYNTAX;
                    err_msg  = "JSON Schema numeric minimum exceeds maximum";
                    return -1;
                }
            }
        } else if (type_name == "array") {
            sn.kind = SchemaNode::Array;
            if (const JsonVal* mi = jv.find("minItems"); mi && mi->is_number()) {
                sn.min_items = std::max<int64_t>(0, static_cast<int64_t>(mi->as_double()));
            }
            if (const JsonVal* xi = jv.find("maxItems"); xi && xi->is_number()) {
                sn.max_items = static_cast<int64_t>(xi->as_double());
                if (sn.max_items < sn.min_items) {
                    err_code = STRIX_GRAMMAR_ERR_SYNTAX;
                    err_msg  = "JSON Schema maxItems < minItems";
                    return -1;
                }
            }
            if (const JsonVal* it = jv.find("items")) {
                sn.items_schema = compile_schema_node(*it, depth + 1, max_depth, strict_mode, dl, err_code, err_msg);
                if (err_code != STRIX_GRAMMAR_OK) return -1;
            } else {
                const int32_t any_id = static_cast<int32_t>(nodes.size());
                nodes.push_back(SchemaNode{SchemaNode::Any});
                sn.items_schema = any_id;
            }
        } else if (type_name == "object") {
            sn.kind = SchemaNode::Object;
            std::unordered_set<std::string> req_set;
            if (const JsonVal* rv = jv.find("required"); rv && rv->type == JsonVal::Array) {
                for (const auto& r : rv->arr) {
                    if (r.type == JsonVal::String) req_set.insert(r.sval);
                }
            }
            const JsonVal* props_v = jv.find("properties");
            if (props_v && props_v->type == JsonVal::Object) {
                if (props_v->obj.size() > 64) {
                    err_code = STRIX_GRAMMAR_ERR_SYNTAX;
                    err_msg  = "JSON Schema object exceeds 64 properties limit";
                    return -1;
                }
                for (size_t i = 0; i < props_v->obj.size(); ++i) {
                    const auto& pkv = props_v->obj[i];
                    const int32_t ps = compile_schema_node(pkv.second, depth + 1, max_depth, strict_mode, dl, err_code, err_msg);
                    if (err_code != STRIX_GRAMMAR_OK) return -1;
                    SchemaNode::Prop pr{};
                    pr.key         = pkv.first;
                    pr.escaped_key = json_escape_string(pr.key);
                    pr.schema_id   = ps;
                    pr.required    = req_set.count(pr.key) > 0;
                    if (pr.required) sn.required_mask |= (1ULL << i);
                    sn.props.push_back(std::move(pr));
                }
            }
            if (const JsonVal* ap = jv.find("additionalProperties")) {
                if (ap->type == JsonVal::Bool) {
                    sn.allow_additional = ap->bval;
                    if (ap->bval) {
                        const int32_t any_id = static_cast<int32_t>(nodes.size());
                        nodes.push_back(SchemaNode{SchemaNode::Any});
                        sn.additional_schema = any_id;
                    }
                } else if (ap->type == JsonVal::Object) {
                    sn.allow_additional  = true;
                    sn.additional_schema = compile_schema_node(*ap, depth + 1, max_depth, strict_mode, dl, err_code, err_msg);
                    if (err_code != STRIX_GRAMMAR_OK) return -1;
                }
            } else {
                // In strict mode with declared properties, disallow extra keys by default;
                // for empty properties `{ "type": "object" }` allow arbitrary properties.
                sn.allow_additional = sn.props.empty() || !strict_mode;
                if (sn.allow_additional) {
                    const int32_t any_id = static_cast<int32_t>(nodes.size());
                    nodes.push_back(SchemaNode{SchemaNode::Any});
                    sn.additional_schema = any_id;
                }
            }
        } else {
            err_code = STRIX_GRAMMAR_ERR_SYNTAX;
            err_msg  = "Unknown JSON Schema type '" + type_name + "'";
            return -1;
        }

        const int32_t id = static_cast<int32_t>(nodes.size());
        nodes.push_back(std::move(sn));
        return id;
    }

    bool compile_tool_call(const JsonVal& root,
                           int32_t max_depth,
                           bool strict_mode,
                           CompileDeadline* dl,
                           int32_t& err_code,
                           std::string& err_msg) {
        const JsonVal* tools_arr = nullptr;
        std::string fmt;
        std::string forced_name;

        if (root.type == JsonVal::Array) {
            tools_arr = &root;
        } else if (root.type == JsonVal::Object) {
            tools_arr = root.find("tools");
            if (!tools_arr || tools_arr->type != JsonVal::Array) {
                err_code = STRIX_GRAMMAR_ERR_SYNTAX;
                err_msg  = "Tool-call grammar spec must be a JSON array of tools or object with 'tools' array";
                return false;
            }
            if (const JsonVal* f = root.find("format"); f && f->type == JsonVal::String) {
                fmt = f->sval;
            }
            if (const JsonVal* tc = root.find("tool_choice"); tc && tc->type == JsonVal::Object) {
                if (const JsonVal* fn = tc->find("function"); fn && fn->type == JsonVal::Object) {
                    if (const JsonVal* nm = fn->find("name"); nm && nm->type == JsonVal::String) forced_name = nm->sval;
                } else if (const JsonVal* nm = tc->find("name"); nm && nm->type == JsonVal::String) {
                    forced_name = nm->sval;
                }
            }
        } else {
            err_code = STRIX_GRAMMAR_ERR_SYNTAX;
            err_msg  = "Tool-call grammar spec must be a JSON array or object";
            return false;
        }

        if (tools_arr->arr.empty()) {
            err_code = STRIX_GRAMMAR_ERR_SYNTAX;
            err_msg  = "Tool-call grammar spec has empty tools list";
            return false;
        }

        SchemaNode union_node{};
        union_node.kind = SchemaNode::AnyOf;

        for (const auto& tdef : tools_arr->arr) {
            if (tdef.type != JsonVal::Object) continue;
            std::string name;
            const JsonVal* params = nullptr;
            bool is_anthropic = (fmt == "anthropic" || fmt == "anthropic_block");

            if (const JsonVal* fn = tdef.find("function"); fn && fn->type == JsonVal::Object) {
                if (const JsonVal* nm = fn->find("name"); nm && nm->type == JsonVal::String) name = nm->sval;
                params = fn->find("parameters");
            } else {
                if (const JsonVal* nm = tdef.find("name"); nm && nm->type == JsonVal::String) name = nm->sval;
                if (const JsonVal* inp = tdef.find("input_schema")) {
                    params = inp;
                    if (fmt.empty()) is_anthropic = true;
                } else {
                    params = tdef.find("parameters");
                }
            }
            if (name.empty()) {
                err_code = STRIX_GRAMMAR_ERR_SYNTAX;
                err_msg  = "Tool definition missing 'name'";
                return false;
            }
            if (!forced_name.empty() && name != forced_name) continue;

            int32_t params_schema = -1;
            if (params) {
                params_schema = compile_schema_node(*params, 1, max_depth, strict_mode, dl, err_code, err_msg);
                if (err_code != STRIX_GRAMMAR_OK) return false;
            } else {
                SchemaNode empty_obj{};
                empty_obj.kind = SchemaNode::Object;
                empty_obj.allow_additional = true;
                const int32_t any_id = static_cast<int32_t>(nodes.size());
                nodes.push_back(SchemaNode{SchemaNode::Any});
                empty_obj.additional_schema = any_id;
                params_schema = static_cast<int32_t>(nodes.size());
                nodes.push_back(std::move(empty_obj));
            }

            SchemaNode name_const{};
            name_const.kind = SchemaNode::Literal;
            name_const.literal_bytes = "\"" + json_escape_string(name) + "\"";
            const int32_t name_id = static_cast<int32_t>(nodes.size());
            nodes.push_back(std::move(name_const));

            SchemaNode env{};
            env.kind = SchemaNode::Object;
            env.allow_additional = false;

            if (fmt == "anthropic_block") {
                SchemaNode type_const{};
                type_const.kind = SchemaNode::Literal;
                type_const.literal_bytes = "\"tool_use\"";
                const int32_t type_id = static_cast<int32_t>(nodes.size());
                nodes.push_back(std::move(type_const));

                SchemaNode id_str{};
                id_str.kind = SchemaNode::String;
                id_str.min_length = 1;
                id_str.max_length = 128;
                const int32_t id_sid = static_cast<int32_t>(nodes.size());
                nodes.push_back(std::move(id_str));

                env.props.push_back({"type", "type", type_id, true});
                env.props.push_back({"id", "id", id_sid, true});
                env.props.push_back({"name", "name", name_id, true});
                env.props.push_back({"input", "input", params_schema, true});
                env.required_mask = 0x0FULL;
            } else if (is_anthropic) {
                env.props.push_back({"name", "name", name_id, true});
                env.props.push_back({"input", "input", params_schema, true});
                env.required_mask = 0x03ULL;
            } else {
                env.props.push_back({"name", "name", name_id, true});
                env.props.push_back({"arguments", "arguments", params_schema, true});
                env.required_mask = 0x03ULL;
            }

            const int32_t env_id = static_cast<int32_t>(nodes.size());
            nodes.push_back(std::move(env));
            union_node.children.push_back(env_id);
        }

        if (union_node.children.empty()) {
            err_code = STRIX_GRAMMAR_ERR_SYNTAX;
            err_msg  = "tool_choice matched no defined tool";
            return false;
        }
        if (union_node.children.size() == 1) {
            root_schema = union_node.children[0];
        } else {
            root_schema = static_cast<int32_t>(nodes.size());
            nodes.push_back(std::move(union_node));
        }
        return true;
    }
};

// ============================================================================
// Exact Integer & Number Prefix Range Feasibility Helpers
// ============================================================================
inline bool int_prefix_can_reach_range(std::string_view p, int64_t lo, int64_t hi) noexcept {
    if (p.empty()) return true;
    if (p == "-") return lo < 0;
    bool neg = false;
    size_t i = 0;
    if (p[0] == '-') { neg = true; i = 1; }
    if (i >= p.size()) return false;
    // Leading zero rule: "0" cannot be followed by more digits
    if (p[i] == '0') {
        if (p.size() > i + 1) return false;
        return !neg ? (lo <= 0 && 0 <= hi) : (lo <= 0 && 0 <= hi);
    }
    // Parse magnitude up to 19 digits (uint64_t)
    uint64_t mag = 0;
    const size_t digits = p.size() - i;
    if (digits > 19) return false;
    for (; i < p.size(); ++i) {
        if (p[i] < '0' || p[i] > '9') return false;
        const uint64_t d = static_cast<uint64_t>(p[i] - '0');
        if (mag > (UINT64_MAX - d) / 10ULL) return false;
        mag = mag * 10ULL + d;
    }

    // Check k = 0..(19 - digits) additional digits
    uint64_t pow10 = 1;
    for (size_t k = 0; k <= 19 - digits; ++k) {
        if (k > 0) {
            if (mag > UINT64_MAX / 10ULL) break;
            if (pow10 > UINT64_MAX / 10ULL) break;
            pow10 *= 10ULL;
        }
        if (mag > UINT64_MAX / pow10) break;
        const uint64_t min_m = mag * pow10;
        const uint64_t add   = pow10 - 1ULL;
        const uint64_t max_m = (min_m > UINT64_MAX - add) ? UINT64_MAX : (min_m + add);
        if (!neg) {
            if (min_m <= static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
                const int64_t rlo = static_cast<int64_t>(min_m);
                const int64_t rhi = (max_m >= static_cast<uint64_t>(std::numeric_limits<int64_t>::max()))
                    ? std::numeric_limits<int64_t>::max()
                    : static_cast<int64_t>(max_m);
                if (rlo <= hi && rhi >= lo) return true;
            }
        } else {
            // Negative numbers: [-max_m, -min_m]
            constexpr uint64_t kMaxNeg = static_cast<uint64_t>(std::numeric_limits<int64_t>::max()) + 1ULL;
            if (min_m <= kMaxNeg) {
                const int64_t rhi = (min_m == kMaxNeg) ? std::numeric_limits<int64_t>::min()
                                                       : -static_cast<int64_t>(min_m);
                const int64_t rlo = (max_m >= kMaxNeg) ? std::numeric_limits<int64_t>::min()
                                                       : -static_cast<int64_t>(max_m);
                if (rlo <= hi && rhi >= lo) return true;
            }
        }
    }
    return false;
}

inline bool int_complete_in_range(std::string_view p, bool has_min, int64_t lo, bool has_max, int64_t hi) noexcept {
    if (p.empty() || p == "-") return false;
    bool neg = false;
    size_t i = 0;
    if (p[0] == '-') { neg = true; i = 1; }
    if (i >= p.size()) return false;
    if (p[i] == '0' && p.size() > i + 1) return false;
    uint64_t mag = 0;
    for (; i < p.size(); ++i) {
        if (p[i] < '0' || p[i] > '9') return false;
        const uint64_t d = static_cast<uint64_t>(p[i] - '0');
        if (mag > (UINT64_MAX - d) / 10ULL) return false;
        mag = mag * 10ULL + d;
    }
    int64_t v = 0;
    if (!neg) {
        if (mag > static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) return false;
        v = static_cast<int64_t>(mag);
    } else {
        constexpr uint64_t kMaxNeg = static_cast<uint64_t>(std::numeric_limits<int64_t>::max()) + 1ULL;
        if (mag > kMaxNeg) return false;
        v = (mag == kMaxNeg) ? std::numeric_limits<int64_t>::min() : -static_cast<int64_t>(mag);
    }
    if (has_min && v < lo) return false;
    if (has_max && v > hi) return false;
    return true;
}

inline bool num_syntax_valid_prefix(std::string_view p, bool allow_float, bool& is_complete) noexcept {
    is_complete = false;
    if (p.empty()) return true;
    size_t i = 0;
    if (p[i] == '-') { ++i; if (i == p.size()) return true; }
    if (p[i] == '0') {
        ++i;
        is_complete = (i == p.size());
        if (i == p.size()) return true;
    } else if (p[i] >= '1' && p[i] <= '9') {
        while (i < p.size() && p[i] >= '0' && p[i] <= '9') ++i;
        is_complete = (i == p.size());
        if (i == p.size()) return true;
    } else {
        return false;
    }
    if (!allow_float) return false;
    if (p[i] == '.') {
        ++i;
        is_complete = false;
        if (i == p.size()) return true;
        if (p[i] < '0' || p[i] > '9') return false;
        while (i < p.size() && p[i] >= '0' && p[i] <= '9') ++i;
        is_complete = (i == p.size());
        if (i == p.size()) return true;
    }
    if (p[i] == 'e' || p[i] == 'E') {
        ++i;
        is_complete = false;
        if (i == p.size()) return true;
        if (p[i] == '+' || p[i] == '-') { ++i; if (i == p.size()) return true; }
        if (p[i] < '0' || p[i] > '9') return false;
        while (i < p.size() && p[i] >= '0' && p[i] <= '9') ++i;
        is_complete = (i == p.size());
        if (i == p.size()) return true;
    }
    return false;
}

inline bool num_complete_in_range(std::string_view p, const SchemaNode& sn) noexcept {
    bool complete = false;
    if (!num_syntax_valid_prefix(p, true, complete) || !complete) return false;
    if (!sn.has_min && !sn.has_max) return true;
    std::string tmp(p);
    const double v = std::strtod(tmp.c_str(), nullptr);
    if (!std::isfinite(v)) return false;
    if (sn.has_min) {
        if (sn.excl_min ? !(v > sn.min_val) : !(v >= sn.min_val)) return false;
    }
    if (sn.has_max) {
        if (sn.excl_max ? !(v < sn.max_val) : !(v <= sn.max_val)) return false;
    }
    return true;
}

// ============================================================================
// Persistent CoW PDA Stack Arena (O(1) Branching, O(1) Commit/Rollback)
// ============================================================================
enum class PdaPhase : uint8_t {
    ValueStart = 0,
    Literal,        // aux0 = byte index in literal_bytes
    BoolStart,      // expecting 't' or 'f'
    BoolTrue,       // aux0 = byte index in "true"
    BoolFalse,      // aux0 = byte index in "false"
    IntBody,        // aux0 = interned short string ID
    NumBody,        // aux0 = interned short string ID
    StrBody,        // aux0 = cp_count, aux1 = utf8(0..7) | (esc << 4) | (pat_dfa << 16)
    ArrOpen,        // after '['
    ArrAfterItem,   // after item, aux0 = item_count
    ArrAfterComma,  // after ',', aux0 = item_count
    ObjOpen,        // after '{', aux1 = seen_mask (0)
    ObjKey,         // inside '"..."', aux0 = interned key prefix ID, aux1 = seen_mask
    ObjKeyAnyStr,   // inside additionalProperties key '"..."', aux0 = utf8|(esc<<4), aux1 = seen_mask
    ObjColon,       // after key '"', aux0 = next_val_schema_id, aux1 = seen_mask
    ObjAfterColon,  // after ':', aux0 = next_val_schema_id, aux1 = seen_mask
    ObjAfterVal,    // after value, aux1 = seen_mask
    ObjAfterComma,  // after ',', aux1 = seen_mask
    Done            // trailing JSON whitespace; accepting!
};

struct PdaFrame {
    uint32_t parent    = UINT32_MAX;
    uint32_t schema_id = 0;
    PdaPhase phase     = PdaPhase::Done;
    uint8_t  depth     = 0;
    uint16_t pad       = 0;
    uint32_t aux0      = 0;
    uint64_t aux1      = 0;

    bool operator==(const PdaFrame& o) const noexcept {
        return parent == o.parent && schema_id == o.schema_id && phase == o.phase &&
               depth == o.depth && aux0 == o.aux0 && aux1 == o.aux1;
    }
};

struct PdaArena {
    std::vector<PdaFrame>                  frames;
    std::unordered_map<uint64_t, std::vector<uint32_t>> frame_intern;
    std::vector<std::string>               strings; // interned short prefixes (numbers / object keys)
    std::unordered_map<std::string, uint32_t> str_intern;

    PdaArena() {
        strings.emplace_back(); // id 0 = ""
        str_intern[""] = 0;
    }

    void clear() {
        frames.clear();
        frame_intern.clear();
        strings.clear();
        str_intern.clear();
        strings.emplace_back();
        str_intern[""] = 0;
    }

    uint32_t intern_str(const std::string& s) {
        auto it = str_intern.find(s);
        if (it != str_intern.end()) return it->second;
        const uint32_t id = static_cast<uint32_t>(strings.size());
        strings.push_back(s);
        str_intern.emplace(s, id);
        return id;
    }

    uint32_t intern_frame(const PdaFrame& f) {
        uint64_t h = 0xD6E8FEB86659FD93ULL;
        hash_combine(h, f.parent);
        hash_combine(h, (uint64_t(f.schema_id) << 16) | (uint64_t(f.phase) << 8) | f.depth);
        hash_combine(h, f.aux0);
        hash_combine(h, f.aux1);
        auto& bkt = frame_intern[h];
        for (uint32_t id : bkt) {
            if (frames[id] == f) return id;
        }
        const uint32_t id = static_cast<uint32_t>(frames.size());
        frames.push_back(f);
        bkt.push_back(id);
        return id;
    }
};

// ============================================================================
// Think / Trigger Dormancy Gate State (Immutable Value Type Stored in CoW Node)
// ============================================================================
enum class GateMode : uint8_t {
    Armed              = 0, // Grammar actively constraining logits
    DormantInThink     = 1, // Inside <think>...</think> or <|channel>thought...<channel|>
    DormantWaitTrigger = 2, // Waiting for trigger_open_tag (e.g. "<tool_call>")
    Finished           = 3, // Optional trigger_close_tag completed
    MatchCloseTag      = 4  // Consuming required trigger_close_tag (e.g. "</tool_call>")
};

struct GateConfig {
    bool                     enable_think_gate       = false;
    bool                     start_dormant           = false;
    bool                     allow_whitespace_before = false;
    std::vector<std::string> think_open_tags;
    std::vector<std::string> think_close_tags;
    std::string              trigger_open_tag;
    std::string              trigger_close_tag;
    int32_t                  eos_token_id            = -1;

    // Max tag length for tiny rolling byte buffer
    uint32_t max_tag_len = 0;

    void init_from_opts(const strix_grammar_options_t& opts) {
        enable_think_gate       = (opts.enable_think_gate != 0);
        start_dormant           = (opts.start_dormant != 0);
        allow_whitespace_before = (opts.allow_whitespace_before != 0);
        eos_token_id            = opts.eos_token_id;
        think_open_tags.clear();
        think_close_tags.clear();
        if (opts.think_open_tag && opts.think_open_tag[0] != '\0') {
            think_open_tags.emplace_back(opts.think_open_tag);
        } else {
            think_open_tags = {"<think>", "<|channel>thought", "[THINK]"};
        }
        if (opts.think_close_tag && opts.think_close_tag[0] != '\0') {
            think_close_tags.emplace_back(opts.think_close_tag);
        } else {
            think_close_tags = {"</think>", "<channel|>", "[/THINK]"};
        }
        if (opts.trigger_open_tag && opts.trigger_open_tag[0] != '\0') {
            trigger_open_tag = opts.trigger_open_tag;
        }
        if (opts.trigger_close_tag && opts.trigger_close_tag[0] != '\0') {
            trigger_close_tag = opts.trigger_close_tag;
        }
        max_tag_len = 0;
        for (const auto& s : think_open_tags)  max_tag_len = std::max<uint32_t>(max_tag_len, static_cast<uint32_t>(s.size()));
        for (const auto& s : think_close_tags) max_tag_len = std::max<uint32_t>(max_tag_len, static_cast<uint32_t>(s.size()));
        max_tag_len = std::max<uint32_t>(max_tag_len, static_cast<uint32_t>(trigger_open_tag.size()));
        max_tag_len = std::max<uint32_t>(max_tag_len, static_cast<uint32_t>(trigger_close_tag.size()));
        max_tag_len = std::min<uint32_t>(max_tag_len, 32u);
    }
};

// ============================================================================
// Optional Dynamic libllguidance Loader (LoadLibraryA / dlopen)
// ============================================================================
struct LlGuidanceApi {
    using LlgTokenizer  = void;
    using LlgConstraint = void;

    struct LlgMaskResult {
        const uint32_t* sample_mask;
        uint32_t        is_stop;
        float           temperature;
    };

    void* lib_handle = nullptr;
    bool  loaded     = false;

    using FnGetError        = const char* (*)(const LlgConstraint*);
    using FnFreeConstraint  = void (*)(LlgConstraint*);
    using FnCloneConstraint = LlgConstraint* (*)(const LlgConstraint*);
    using FnIsStopped       = uint32_t (*)(const LlgConstraint*);
    using FnComputeMask     = int32_t (*)(LlgConstraint*, LlgMaskResult*);
    using FnCommitToken     = int32_t (*)(LlgConstraint*, uint32_t);
    using FnFreeTokenizer   = void (*)(LlgTokenizer*);

    FnGetError        llg_get_error        = nullptr;
    FnFreeConstraint  llg_free_constraint  = nullptr;
    FnCloneConstraint llg_clone_constraint = nullptr;
    FnIsStopped       llg_is_stopped       = nullptr;
    FnComputeMask     llg_compute_mask     = nullptr;
    FnCommitToken     llg_commit_token     = nullptr;
    FnFreeTokenizer   llg_free_tokenizer   = nullptr;

    ~LlGuidanceApi() { unload(); }

    void unload() {
        if (lib_handle) {
#if defined(_WIN32)
            FreeLibrary(static_cast<HMODULE>(lib_handle));
#else
            dlclose(lib_handle);
#endif
            lib_handle = nullptr;
        }
        loaded = false;
    }

    bool try_load(const char* explicit_path, std::string* err_out) {
        if (loaded) return true;
        std::vector<const char*> candidates;
        if (explicit_path && explicit_path[0] != '\0') {
            candidates.push_back(explicit_path);
        } else {
#if defined(_WIN32)
            candidates.push_back("llguidance.dll");
            candidates.push_back("libllguidance.dll");
#elif defined(__APPLE__)
            candidates.push_back("libllguidance.dylib");
#else
            candidates.push_back("libllguidance.so");
            candidates.push_back("libllguidance.so.0");
#endif
        }

        for (const char* path : candidates) {
#if defined(_WIN32)
            HMODULE h = LoadLibraryA(path);
            if (!h) continue;
            lib_handle = static_cast<void*>(h);
            auto sym = [&](const char* name) -> void* {
                return reinterpret_cast<void*>(GetProcAddress(h, name));
            };
#else
            void* h = dlopen(path, RTLD_LAZY | RTLD_LOCAL);
            if (!h) continue;
            lib_handle = h;
            auto sym = [&](const char* name) -> void* {
                return dlsym(h, name);
            };
#endif
            llg_get_error        = reinterpret_cast<FnGetError>(sym("llg_get_error"));
            llg_free_constraint  = reinterpret_cast<FnFreeConstraint>(sym("llg_free_constraint"));
            llg_clone_constraint = reinterpret_cast<FnCloneConstraint>(sym("llg_clone_constraint"));
            llg_is_stopped       = reinterpret_cast<FnIsStopped>(sym("llg_is_stopped"));
            llg_compute_mask     = reinterpret_cast<FnComputeMask>(sym("llg_compute_mask"));
            llg_commit_token     = reinterpret_cast<FnCommitToken>(sym("llg_commit_token"));
            llg_free_tokenizer   = reinterpret_cast<FnFreeTokenizer>(sym("llg_free_tokenizer"));

            if (llg_free_constraint && llg_clone_constraint && llg_compute_mask && llg_commit_token) {
                loaded = true;
                return true;
            }
            unload();
        }
        if (err_out) {
            *err_out = explicit_path && explicit_path[0] != '\0'
                ? (std::string("Failed to load libllguidance from '") + explicit_path + "'")
                : "libllguidance shared library not found on system path";
        }
        return false;
    }
};

} // namespace

// ============================================================================
// Compiled Program (Cached in Global LRU Cache, Shared Across Instances)
// ============================================================================
struct GrammarCompiledProgram {
    enum EngineKind : uint8_t {
        EngineByteDfa    = 0,
        EngineJsonSchema = 1
    };

    EngineKind                        engine_kind = EngineByteDfa;
    std::string                       backend_name = "cleanroom";
    std::shared_ptr<CompiledTokenTrie> trie;
    GateConfig                        gate_cfg;
    int32_t                           max_recursion_depth = 16;

    // Engine payload (one of these is active)
    ByteDfa                           dfa;
    JsonSchemaProgram                 json_prog;
    int32_t                           initial_dfa_state = -1;

    // Thread-safe shared bitmask cache keyed by mask_equiv_key!
    mutable std::mutex                                      mask_mu;
    mutable std::vector<std::vector<uint32_t>>              masks;
    mutable std::unordered_map<uint64_t, int32_t>           equiv_to_mask_slot;

    // Shared PDA frame interning for canonical mask equivalence on JSON schema
    mutable std::mutex                                      pda_mu;
    mutable PdaArena                                        pda_arena;
    std::vector<uint32_t>                                   initial_pda_heads;

    int32_t lookup_or_store_mask(uint64_t key, std::vector<uint32_t>&& mask_vec) const {
        std::lock_guard<std::mutex> lk(mask_mu);
        auto it = equiv_to_mask_slot.find(key);
        if (it != equiv_to_mask_slot.end()) return it->second;
        const int32_t slot = static_cast<int32_t>(masks.size());
        masks.push_back(std::move(mask_vec));
        equiv_to_mask_slot.emplace(key, slot);
        return slot;
    }

    int32_t find_mask_slot(uint64_t key) const {
        std::lock_guard<std::mutex> lk(mask_mu);
        auto it = equiv_to_mask_slot.find(key);
        return (it != equiv_to_mask_slot.end()) ? it->second : -1;
    }

    const uint32_t* mask_ptr_by_slot(int32_t slot) const {
        std::lock_guard<std::mutex> lk(mask_mu);
        if (slot < 0 || slot >= static_cast<int32_t>(masks.size())) return nullptr;
        return masks[static_cast<size_t>(slot)].data();
    }
};

namespace {

// ============================================================================
// JSON Schema PDA Single-Byte Transition Engine (CoW Functional Stack)
// ============================================================================
inline bool is_json_ws(uint8_t b) noexcept {
    return b == ' ' || b == '\t' || b == '\n' || b == '\r';
}

void push_value_start(const JsonSchemaProgram& prog,
                      PdaArena& arena,
                      uint32_t parent_frame,
                      int32_t schema_id,
                      uint8_t depth,
                      int32_t max_depth,
                      std::vector<uint32_t>& out_heads) {
    if (schema_id < 0 || schema_id >= static_cast<int32_t>(prog.nodes.size())) return;
    if (depth > max_depth + 4) return;
    const SchemaNode& sn = prog.nodes[static_cast<size_t>(schema_id)];
    if (sn.kind == SchemaNode::AnyOf) {
        for (int32_t cid : sn.children) {
            push_value_start(prog, arena, parent_frame, cid, depth, max_depth, out_heads);
        }
        return;
    }
    PdaFrame f{};
    f.parent    = parent_frame;
    f.schema_id = static_cast<uint32_t>(schema_id);
    f.phase     = PdaPhase::ValueStart;
    f.depth     = depth;
    out_heads.push_back(arena.intern_frame(f));
}

bool pda_head_is_accepting(const JsonSchemaProgram& prog, const PdaArena& arena, uint32_t head) noexcept {
    if (head >= arena.frames.size()) return false;
    const PdaFrame& f = arena.frames[head];
    if (f.phase == PdaPhase::Done && f.parent == UINT32_MAX) return true;
    // Root-level number/integer can accept directly without a trailing delimiter
    if (f.parent != UINT32_MAX && arena.frames[f.parent].phase == PdaPhase::Done &&
        arena.frames[f.parent].parent == UINT32_MAX) {
        if (f.phase == PdaPhase::IntBody) {
            const SchemaNode& sn = prog.nodes[f.schema_id];
            return int_complete_in_range(arena.strings[f.aux0], sn.has_min, sn.min_int, sn.has_max, sn.max_int);
        }
        if (f.phase == PdaPhase::NumBody) {
            const SchemaNode& sn = prog.nodes[f.schema_id];
            return num_complete_in_range(arena.strings[f.aux0], sn);
        }
    }
    return false;
}

void pda_step_head(const JsonSchemaProgram& prog,
                   PdaArena& arena,
                   uint32_t head,
                   uint8_t b,
                   int32_t max_depth,
                   std::vector<uint32_t>& out_heads);

// After completing a value frame, return control to its parent frame!
uint32_t pda_pop_to_parent(PdaArena& arena, uint32_t parent_idx) {
    if (parent_idx == UINT32_MAX) {
        PdaFrame done{};
        done.parent = UINT32_MAX;
        done.phase  = PdaPhase::Done;
        return arena.intern_frame(done);
    }
    return parent_idx;
}

void pda_enter_any_value(const JsonSchemaProgram& prog,
                         PdaArena& arena,
                         const PdaFrame& f,
                         uint8_t b,
                         int32_t max_depth,
                         std::vector<uint32_t>& out_heads) {
    if (f.depth > max_depth) return;
    // Any JSON value: null, boolean, number, string, array(Any), object(Any)
    if (b == 'n') {
        PdaFrame nf = f;
        nf.phase = PdaPhase::Literal;
        nf.aux0  = 1;
        nf.aux1  = 0; // magic: 0 => "null" when schema is Any
        out_heads.push_back(arena.intern_frame(nf));
    } else if (b == 't') {
        PdaFrame nf = f; nf.phase = PdaPhase::BoolTrue; nf.aux0 = 1;
        out_heads.push_back(arena.intern_frame(nf));
    } else if (b == 'f') {
        PdaFrame nf = f; nf.phase = PdaPhase::BoolFalse; nf.aux0 = 1;
        out_heads.push_back(arena.intern_frame(nf));
    } else if (b == '"') {
        PdaFrame nf = f; nf.phase = PdaPhase::StrBody; nf.aux0 = 0; nf.aux1 = 0;
        out_heads.push_back(arena.intern_frame(nf));
    } else if (b == '-' || (b >= '0' && b <= '9')) {
        std::string s(1, static_cast<char>(b));
        PdaFrame nf = f; nf.phase = PdaPhase::NumBody; nf.aux0 = arena.intern_str(s);
        out_heads.push_back(arena.intern_frame(nf));
    } else if (b == '[') {
        PdaFrame nf = f; nf.phase = PdaPhase::ArrOpen; nf.aux0 = 0; nf.aux1 = 0;
        out_heads.push_back(arena.intern_frame(nf));
    } else if (b == '{') {
        PdaFrame nf = f; nf.phase = PdaPhase::ObjOpen; nf.aux0 = 0; nf.aux1 = 0;
        out_heads.push_back(arena.intern_frame(nf));
    }
}

void pda_step_head(const JsonSchemaProgram& prog,
                   PdaArena& arena,
                   uint32_t head,
                   uint8_t b,
                   int32_t max_depth,
                   std::vector<uint32_t>& out_heads) {
    if (head >= arena.frames.size()) return;
    const PdaFrame f = arena.frames[head];
    const SchemaNode& sn = prog.nodes[f.schema_id];

    switch (f.phase) {
        case PdaPhase::Done:
            if (is_json_ws(b)) out_heads.push_back(head);
            return;

        case PdaPhase::ValueStart: {
            if (is_json_ws(b)) { out_heads.push_back(head); return; }
            switch (sn.kind) {
                case SchemaNode::Any:
                    pda_enter_any_value(prog, arena, f, b, max_depth, out_heads);
                    return;
                case SchemaNode::Null:
                    if (b == 'n') {
                        PdaFrame nf = f; nf.phase = PdaPhase::Literal; nf.aux0 = 1; nf.aux1 = 0;
                        out_heads.push_back(arena.intern_frame(nf));
                    }
                    return;
                case SchemaNode::Boolean:
                    if (b == 't') {
                        PdaFrame nf = f; nf.phase = PdaPhase::BoolTrue; nf.aux0 = 1;
                        out_heads.push_back(arena.intern_frame(nf));
                    } else if (b == 'f') {
                        PdaFrame nf = f; nf.phase = PdaPhase::BoolFalse; nf.aux0 = 1;
                        out_heads.push_back(arena.intern_frame(nf));
                    }
                    return;
                case SchemaNode::Literal:
                    if (!sn.literal_bytes.empty() && static_cast<uint8_t>(sn.literal_bytes[0]) == b) {
                        if (sn.literal_bytes.size() == 1) {
                            out_heads.push_back(pda_pop_to_parent(arena, f.parent));
                        } else {
                            PdaFrame nf = f; nf.phase = PdaPhase::Literal; nf.aux0 = 1; nf.aux1 = 1;
                            out_heads.push_back(arena.intern_frame(nf));
                        }
                    }
                    return;
                case SchemaNode::Integer: {
                    if (b == '-' || (b >= '0' && b <= '9')) {
                        std::string s(1, static_cast<char>(b));
                        if (!sn.has_min && !sn.has_max) {
                            PdaFrame nf = f; nf.phase = PdaPhase::IntBody; nf.aux0 = arena.intern_str(s);
                            out_heads.push_back(arena.intern_frame(nf));
                        } else if (int_prefix_can_reach_range(s, sn.has_min ? sn.min_int : std::numeric_limits<int64_t>::min(),
                                                              sn.has_max ? sn.max_int : std::numeric_limits<int64_t>::max())) {
                            PdaFrame nf = f; nf.phase = PdaPhase::IntBody; nf.aux0 = arena.intern_str(s);
                            out_heads.push_back(arena.intern_frame(nf));
                        }
                    }
                    return;
                }
                case SchemaNode::Number: {
                    if (b == '-' || (b >= '0' && b <= '9')) {
                        if (b == '-' && sn.has_min && (sn.excl_min ? (sn.min_val >= 0.0) : (sn.min_val > 0.0))) return;
                        std::string s(1, static_cast<char>(b));
                        PdaFrame nf = f; nf.phase = PdaPhase::NumBody; nf.aux0 = arena.intern_str(s);
                        out_heads.push_back(arena.intern_frame(nf));
                    }
                    return;
                }
                case SchemaNode::String:
                    if (b == '"') {
                        PdaFrame nf = f;
                        nf.phase = PdaPhase::StrBody;
                        nf.aux0  = 0;
                        uint64_t pat_st = 0;
                        if (sn.pattern_dfa >= 0) {
                            pat_st = static_cast<uint64_t>(prog.pattern_dfas[static_cast<size_t>(sn.pattern_dfa)]->start_dfa);
                        }
                        nf.aux1 = (pat_st << 16);
                        out_heads.push_back(arena.intern_frame(nf));
                    }
                    return;
                case SchemaNode::Array:
                    if (b == '[') {
                        PdaFrame nf = f; nf.phase = PdaPhase::ArrOpen; nf.aux0 = 0; nf.aux1 = 0;
                        out_heads.push_back(arena.intern_frame(nf));
                    }
                    return;
                case SchemaNode::Object:
                    if (b == '{') {
                        PdaFrame nf = f; nf.phase = PdaPhase::ObjOpen; nf.aux0 = 0; nf.aux1 = 0;
                        out_heads.push_back(arena.intern_frame(nf));
                    }
                    return;
                case SchemaNode::AnyOf: {
                    std::vector<uint32_t> expanded;
                    push_value_start(prog, arena, f.parent, static_cast<int32_t>(f.schema_id), f.depth, max_depth, expanded);
                    for (uint32_t eh : expanded) pda_step_head(prog, arena, eh, b, max_depth, out_heads);
                    return;
                }
            }
            return;
        }

        case PdaPhase::Literal: {
            const std::string_view lit = (sn.kind == SchemaNode::Literal) ? std::string_view(sn.literal_bytes)
                                                                           : std::string_view("null");
            if (f.aux0 < lit.size() && static_cast<uint8_t>(lit[f.aux0]) == b) {
                if (f.aux0 + 1 == lit.size()) {
                    out_heads.push_back(pda_pop_to_parent(arena, f.parent));
                } else {
                    PdaFrame nf = f; nf.aux0 += 1;
                    out_heads.push_back(arena.intern_frame(nf));
                }
            }
            return;
        }

        case PdaPhase::BoolTrue: {
            static constexpr std::string_view kT = "true";
            if (f.aux0 < kT.size() && static_cast<uint8_t>(kT[f.aux0]) == b) {
                if (f.aux0 + 1 == kT.size()) out_heads.push_back(pda_pop_to_parent(arena, f.parent));
                else { PdaFrame nf = f; nf.aux0 += 1; out_heads.push_back(arena.intern_frame(nf)); }
            }
            return;
        }

        case PdaPhase::BoolFalse: {
            static constexpr std::string_view kF = "false";
            if (f.aux0 < kF.size() && static_cast<uint8_t>(kF[f.aux0]) == b) {
                if (f.aux0 + 1 == kF.size()) out_heads.push_back(pda_pop_to_parent(arena, f.parent));
                else { PdaFrame nf = f; nf.aux0 += 1; out_heads.push_back(arena.intern_frame(nf)); }
            }
            return;
        }

        case PdaPhase::IntBody: {
            const std::string cur = arena.strings[f.aux0];
            if (b >= '0' && b <= '9') {
                std::string nxt = cur;
                nxt.push_back(static_cast<char>(b));
                bool complete = false;
                if (num_syntax_valid_prefix(nxt, false, complete) && nxt.size() <= 20) {
                    const bool ok_range = (!sn.has_min && !sn.has_max) ||
                        int_prefix_can_reach_range(nxt,
                                                   sn.has_min ? sn.min_int : std::numeric_limits<int64_t>::min(),
                                                   sn.has_max ? sn.max_int : std::numeric_limits<int64_t>::max());
                    if (ok_range) {
                        PdaFrame nf = f; nf.aux0 = arena.intern_str(nxt);
                        out_heads.push_back(arena.intern_frame(nf));
                    }
                }
                return;
            }
            // Otherwise integer ends here -> check completion + bounds and re-dispatch byte to parent!
            if (int_complete_in_range(cur, sn.has_min, sn.min_int, sn.has_max, sn.max_int)) {
                const uint32_t ret = pda_pop_to_parent(arena, f.parent);
                pda_step_head(prog, arena, ret, b, max_depth, out_heads);
            }
            return;
        }

        case PdaPhase::NumBody: {
            const std::string cur = arena.strings[f.aux0];
            if ((b >= '0' && b <= '9') || b == '.' || b == 'e' || b == 'E' || b == '+' || b == '-') {
                std::string nxt = cur;
                nxt.push_back(static_cast<char>(b));
                bool complete = false;
                if (nxt.size() <= 32 && num_syntax_valid_prefix(nxt, true, complete)) {
                    // Reject clearly out-of-range integer prefixes when no exponent is present
                    bool ok = true;
                    if ((sn.has_min || sn.has_max) && nxt.find('e') == std::string::npos && nxt.find('E') == std::string::npos) {
                        const size_t dot = nxt.find('.');
                        if (dot != std::string::npos && complete) {
                            // Narrowed fractional interval [v, v + 10^-k) (or negated)
                            const size_t frac_len = nxt.size() - dot - 1;
                            const double v = std::strtod(nxt.c_str(), nullptr);
                            const double eps = std::pow(10.0, -static_cast<double>(frac_len));
                            const double ilo = (nxt[0] == '-') ? (v - eps) : v;
                            const double ihi = (nxt[0] == '-') ? v : (v + eps);
                            if (sn.has_max && ilo > sn.max_val) ok = false;
                            if (sn.has_min && ihi < sn.min_val) ok = false;
                        }
                    }
                    if (ok) {
                        PdaFrame nf = f; nf.aux0 = arena.intern_str(nxt);
                        out_heads.push_back(arena.intern_frame(nf));
                    }
                }
                return;
            }
            if (num_complete_in_range(cur, sn)) {
                const uint32_t ret = pda_pop_to_parent(arena, f.parent);
                pda_step_head(prog, arena, ret, b, max_depth, out_heads);
            }
            return;
        }

        case PdaPhase::StrBody: {
            const uint32_t cp_cnt = f.aux0;
            const Utf8State u8    = static_cast<Utf8State>(f.aux1 & 0xFu);
            const uint8_t   esc   = static_cast<uint8_t>((f.aux1 >> 4) & 0xFu);
            const int32_t   pat_s = static_cast<int32_t>(f.aux1 >> 16);
            const int64_t   min_l = (sn.kind == SchemaNode::String) ? sn.min_length : 0;
            const int64_t   max_l = (sn.kind == SchemaNode::String) ? sn.max_length : -1;
            const ByteDfa*  pdfa  = (sn.kind == SchemaNode::String && sn.pattern_dfa >= 0)
                ? prog.pattern_dfas[static_cast<size_t>(sn.pattern_dfa)].get() : nullptr;

            auto step_pat = [&](uint8_t ch, int32_t cur_ps) -> int32_t {
                return pdfa ? pdfa->step(cur_ps, ch) : 0;
            };

            if (esc == 1) {
                // Escape character after '\'
                uint8_t unescaped = 0;
                if (b == '"' || b == '\\' || b == '/') unescaped = b;
                else if (b == 'b') unescaped = '\b';
                else if (b == 'f') unescaped = '\f';
                else if (b == 'n') unescaped = '\n';
                else if (b == 'r') unescaped = '\r';
                else if (b == 't') unescaped = '\t';
                else if (b == 'u') {
                    // \uXXXX -> 4 hex digits
                    PdaFrame nf = f;
                    nf.aux1 = (uint64_t(2u) << 4) | (uint64_t(static_cast<uint32_t>(pat_s)) << 16);
                    out_heads.push_back(arena.intern_frame(nf));
                    return;
                } else {
                    return; // invalid JSON escape
                }
                const int32_t nps = step_pat(unescaped, pat_s);
                if (pdfa && nps < 0) return;
                PdaFrame nf = f;
                nf.aux0 = (max_l < 0 && static_cast<int64_t>(cp_cnt) >= min_l) ? cp_cnt : (cp_cnt + 1u);
                nf.aux1 = (uint64_t(static_cast<uint32_t>(nps)) << 16);
                out_heads.push_back(arena.intern_frame(nf));
                return;
            }
            if (esc >= 2 && esc <= 5) {
                // \uXXXX hex digits (esc=2,3,4,5 -> 4 digits)
                const bool is_hex = (b >= '0' && b <= '9') || (b >= 'a' && b <= 'f') || (b >= 'A' && b <= 'F');
                if (!is_hex) return;
                PdaFrame nf = f;
                if (esc == 5) {
                    nf.aux0 = (max_l < 0 && static_cast<int64_t>(cp_cnt) >= min_l) ? cp_cnt : (cp_cnt + 1u);
                    nf.aux1 = (uint64_t(static_cast<uint32_t>(pat_s)) << 16);
                } else {
                    nf.aux1 = (uint64_t(esc + 1u) << 4) | (uint64_t(static_cast<uint32_t>(pat_s)) << 16);
                }
                out_heads.push_back(arena.intern_frame(nf));
                return;
            }

            if (u8 == UTF8_OK) {
                if (b == '"') {
                    if (static_cast<int64_t>(cp_cnt) < min_l) return;
                    if (pdfa && !pdfa->is_accepting(pat_s)) return;
                    out_heads.push_back(pda_pop_to_parent(arena, f.parent));
                    return;
                }
                if (b < 0x20u) return; // Strictly mask out raw control bytes 0x00..0x1F!
                if (max_l >= 0 && static_cast<int64_t>(cp_cnt) >= max_l) return;
                if (b == '\\') {
                    PdaFrame nf = f;
                    nf.aux1 = (uint64_t(1u) << 4) | (uint64_t(static_cast<uint32_t>(pat_s)) << 16);
                    out_heads.push_back(arena.intern_frame(nf));
                    return;
                }
            }

            bool cp_done = false;
            const Utf8State nu8 = utf8_step(u8, b, cp_done);
            if (nu8 == UTF8_DEAD) return; // Strictly mask out invalid UTF-8 bytes!
            const int32_t nps = step_pat(b, pat_s);
            if (pdfa && nps < 0) return;

            PdaFrame nf = f;
            if (cp_done) {
                nf.aux0 = (max_l < 0 && static_cast<int64_t>(cp_cnt) >= min_l) ? cp_cnt : (cp_cnt + 1u);
            }
            nf.aux1 = static_cast<uint64_t>(nu8) | (uint64_t(static_cast<uint32_t>(nps)) << 16);
            out_heads.push_back(arena.intern_frame(nf));
            return;
        }

        case PdaPhase::ArrOpen: {
            if (is_json_ws(b)) { out_heads.push_back(head); return; }
            const int64_t min_i = (sn.kind == SchemaNode::Array) ? sn.min_items : 0;
            const int64_t max_i = (sn.kind == SchemaNode::Array) ? sn.max_items : -1;
            if (b == ']') {
                if (min_i == 0) out_heads.push_back(pda_pop_to_parent(arena, f.parent));
                return;
            }
            if (max_i == 0) return;
            PdaFrame after = f;
            after.phase = PdaPhase::ArrAfterItem;
            after.aux0  = 1;
            const uint32_t ret_idx = arena.intern_frame(after);
            const int32_t item_sid = (sn.kind == SchemaNode::Array && sn.items_schema >= 0) ? sn.items_schema : static_cast<int32_t>(f.schema_id);
            std::vector<uint32_t> children;
            push_value_start(prog, arena, ret_idx, item_sid, static_cast<uint8_t>(f.depth + 1), max_depth, children);
            for (uint32_t ch : children) pda_step_head(prog, arena, ch, b, max_depth, out_heads);
            return;
        }

        case PdaPhase::ArrAfterItem: {
            if (is_json_ws(b)) { out_heads.push_back(head); return; }
            const int64_t min_i = (sn.kind == SchemaNode::Array) ? sn.min_items : 0;
            const int64_t max_i = (sn.kind == SchemaNode::Array) ? sn.max_items : -1;
            if (b == ']') {
                if (static_cast<int64_t>(f.aux0) >= min_i) {
                    out_heads.push_back(pda_pop_to_parent(arena, f.parent));
                }
                return;
            }
            if (b == ',') {
                if (max_i < 0 || static_cast<int64_t>(f.aux0) < max_i) {
                    PdaFrame nf = f;
                    nf.phase = PdaPhase::ArrAfterComma;
                    out_heads.push_back(arena.intern_frame(nf));
                }
                return;
            }
            return;
        }

        case PdaPhase::ArrAfterComma: {
            if (is_json_ws(b)) { out_heads.push_back(head); return; }
            const int64_t min_i = (sn.kind == SchemaNode::Array) ? sn.min_items : 0;
            const int64_t max_i = (sn.kind == SchemaNode::Array) ? sn.max_items : -1;
            PdaFrame after = f;
            after.phase = PdaPhase::ArrAfterItem;
            after.aux0  = (max_i < 0 && static_cast<int64_t>(f.aux0) >= min_i) ? f.aux0 : (f.aux0 + 1u);
            const uint32_t ret_idx = arena.intern_frame(after);
            const int32_t item_sid = (sn.kind == SchemaNode::Array && sn.items_schema >= 0) ? sn.items_schema : static_cast<int32_t>(f.schema_id);
            std::vector<uint32_t> children;
            push_value_start(prog, arena, ret_idx, item_sid, static_cast<uint8_t>(f.depth + 1), max_depth, children);
            for (uint32_t ch : children) pda_step_head(prog, arena, ch, b, max_depth, out_heads);
            return;
        }

        case PdaPhase::ObjOpen: {
            if (is_json_ws(b)) { out_heads.push_back(head); return; }
            const uint64_t req_mask = (sn.kind == SchemaNode::Object) ? sn.required_mask : 0ULL;
            const bool allow_add    = (sn.kind == SchemaNode::Object) ? sn.allow_additional : true;
            if (b == '}') {
                if (req_mask == 0ULL) out_heads.push_back(pda_pop_to_parent(arena, f.parent));
                return;
            }
            if (b == '"') {
                if (sn.kind == SchemaNode::Object && !sn.props.empty()) {
                    PdaFrame nf = f; nf.phase = PdaPhase::ObjKey; nf.aux0 = 0; nf.aux1 = 0;
                    out_heads.push_back(arena.intern_frame(nf));
                }
                if (allow_add) {
                    PdaFrame nf = f; nf.phase = PdaPhase::ObjKeyAnyStr; nf.aux0 = 0; nf.aux1 = 0;
                    out_heads.push_back(arena.intern_frame(nf));
                }
            }
            return;
        }

        case PdaPhase::ObjKey: {
            const std::string pfx = arena.strings[f.aux0];
            if (b == '"') {
                // Must match an unseen declared property!
                for (size_t i = 0; i < sn.props.size(); ++i) {
                    if ((f.aux1 & (1ULL << i)) != 0ULL) continue;
                    if (sn.props[i].escaped_key == pfx) {
                        PdaFrame nf = f;
                        nf.phase = PdaPhase::ObjColon;
                        nf.aux0  = static_cast<uint32_t>(sn.props[i].schema_id);
                        nf.aux1  = f.aux1 | (1ULL << i);
                        out_heads.push_back(arena.intern_frame(nf));
                        return;
                    }
                }
                return;
            }
            // Check if pfx + b is a prefix of at least one unseen declared property
            const size_t pos = pfx.size();
            bool any_match = false;
            for (size_t i = 0; i < sn.props.size(); ++i) {
                if ((f.aux1 & (1ULL << i)) != 0ULL) continue;
                const std::string& ek = sn.props[i].escaped_key;
                if (ek.size() > pos && static_cast<uint8_t>(ek[pos]) == b &&
                    std::memcmp(ek.data(), pfx.data(), pos) == 0) {
                    any_match = true;
                    break;
                }
            }
            if (any_match) {
                std::string nxt = pfx;
                nxt.push_back(static_cast<char>(b));
                PdaFrame nf = f;
                nf.aux0 = arena.intern_str(nxt);
                out_heads.push_back(arena.intern_frame(nf));
            }
            return;
        }

        case PdaPhase::ObjKeyAnyStr: {
            const Utf8State u8  = static_cast<Utf8State>(f.aux0 & 0xFu);
            const uint8_t   esc = static_cast<uint8_t>((f.aux0 >> 4) & 0xFu);
            const uint32_t  str_id = (f.aux0 >> 8);
            const bool track_key = (sn.kind == SchemaNode::Object && !sn.props.empty());
            auto next_key_id = [&](char ch) -> uint32_t {
                if (!track_key) return 0u;
                std::string k = arena.strings[str_id];
                if (k.size() < 128) k.push_back(ch);
                return arena.intern_str(k);
            };
            if (esc == 1) {
                if (b == '"' || b == '\\' || b == '/' || b == 'b' || b == 'f' || b == 'n' || b == 'r' || b == 't') {
                    PdaFrame nf = f;
                    nf.aux0 = (next_key_id(static_cast<char>(b)) << 8);
                    out_heads.push_back(arena.intern_frame(nf));
                } else if (b == 'u') {
                    PdaFrame nf = f;
                    nf.aux0 = (2u << 4) | (next_key_id('u') << 8);
                    out_heads.push_back(arena.intern_frame(nf));
                }
                return;
            }
            if (esc >= 2 && esc <= 5) {
                const bool is_hex = (b >= '0' && b <= '9') || (b >= 'a' && b <= 'f') || (b >= 'A' && b <= 'F');
                if (!is_hex) return;
                const uint32_t nkid = next_key_id(static_cast<char>(b));
                PdaFrame nf = f;
                nf.aux0 = ((esc == 5) ? 0u : (uint32_t(esc + 1u) << 4)) | (nkid << 8);
                out_heads.push_back(arena.intern_frame(nf));
                return;
            }
            if (u8 == UTF8_OK) {
                if (b == '"') {
                    if (track_key) {
                        const std::string& seen_k = arena.strings[str_id];
                        for (const auto& pr : sn.props) {
                            if (pr.escaped_key == seen_k) return; // handled exclusively by ObjKey
                        }
                    }
                    PdaFrame nf = f;
                    nf.phase = PdaPhase::ObjColon;
                    nf.aux0  = (sn.kind == SchemaNode::Object && sn.additional_schema >= 0)
                        ? static_cast<uint32_t>(sn.additional_schema)
                        : f.schema_id;
                    out_heads.push_back(arena.intern_frame(nf));
                    return;
                }
                if (b < 0x20u) return;
                if (b == '\\') {
                    PdaFrame nf = f;
                    nf.aux0 = (1u << 4) | (next_key_id('\\') << 8);
                    out_heads.push_back(arena.intern_frame(nf));
                    return;
                }
            }
            bool done = false;
            const Utf8State nu8 = utf8_step(u8, b, done);
            if (nu8 == UTF8_DEAD) return;
            PdaFrame nf = f;
            nf.aux0 = static_cast<uint32_t>(nu8) | (next_key_id(static_cast<char>(b)) << 8);
            out_heads.push_back(arena.intern_frame(nf));
            return;
        }

        case PdaPhase::ObjColon: {
            if (is_json_ws(b)) { out_heads.push_back(head); return; }
            if (b == ':') {
                PdaFrame nf = f; nf.phase = PdaPhase::ObjAfterColon;
                out_heads.push_back(arena.intern_frame(nf));
            }
            return;
        }

        case PdaPhase::ObjAfterColon: {
            if (is_json_ws(b)) { out_heads.push_back(head); return; }
            PdaFrame after = f;
            after.phase = PdaPhase::ObjAfterVal;
            after.aux0  = 0;
            const uint32_t ret_idx = arena.intern_frame(after);
            std::vector<uint32_t> children;
            push_value_start(prog, arena, ret_idx, static_cast<int32_t>(f.aux0),
                             static_cast<uint8_t>(f.depth + 1), max_depth, children);
            for (uint32_t ch : children) pda_step_head(prog, arena, ch, b, max_depth, out_heads);
            return;
        }

        case PdaPhase::ObjAfterVal: {
            if (is_json_ws(b)) { out_heads.push_back(head); return; }
            const uint64_t req_mask = (sn.kind == SchemaNode::Object) ? sn.required_mask : 0ULL;
            const bool allow_add    = (sn.kind == SchemaNode::Object) ? sn.allow_additional : true;
            if (b == '}') {
                if ((f.aux1 & req_mask) == req_mask) {
                    out_heads.push_back(pda_pop_to_parent(arena, f.parent));
                }
                return;
            }
            if (b == ',') {
                const uint64_t all_props = (sn.props.size() == 64) ? ~0ULL : ((1ULL << sn.props.size()) - 1ULL);
                const bool has_unseen = (sn.kind == SchemaNode::Object) && ((f.aux1 & all_props) != all_props);
                if (has_unseen || allow_add) {
                    PdaFrame nf = f; nf.phase = PdaPhase::ObjAfterComma;
                    out_heads.push_back(arena.intern_frame(nf));
                }
                return;
            }
            return;
        }

        case PdaPhase::ObjAfterComma: {
            if (is_json_ws(b)) { out_heads.push_back(head); return; }
            if (b == '"') {
                const bool allow_add = (sn.kind == SchemaNode::Object) ? sn.allow_additional : true;
                const uint64_t all_props = (sn.props.size() == 64) ? ~0ULL : ((1ULL << sn.props.size()) - 1ULL);
                const bool has_unseen = (sn.kind == SchemaNode::Object) && ((f.aux1 & all_props) != all_props);
                if (has_unseen) {
                    PdaFrame nf = f; nf.phase = PdaPhase::ObjKey; nf.aux0 = 0;
                    out_heads.push_back(arena.intern_frame(nf));
                }
                if (allow_add) {
                    PdaFrame nf = f; nf.phase = PdaPhase::ObjKeyAnyStr; nf.aux0 = 0;
                    out_heads.push_back(arena.intern_frame(nf));
                }
            }
            return;
        }
    }
}

void pda_step_set(const JsonSchemaProgram& prog,
                  PdaArena& arena,
                  const std::vector<uint32_t>& heads,
                  uint8_t b,
                  int32_t max_depth,
                  std::vector<uint32_t>& out_heads) {
    out_heads.clear();
    for (uint32_t h : heads) {
        pda_step_head(prog, arena, h, b, max_depth, out_heads);
    }
    if (out_heads.size() > 1) {
        std::sort(out_heads.begin(), out_heads.end());
        out_heads.erase(std::unique(out_heads.begin(), out_heads.end()), out_heads.end());
        if (out_heads.size() > 64) out_heads.resize(64);
    }
}

// ============================================================================
// CoW Session State Node & Mask Equivalence Computation
// ============================================================================
struct GrammarStateNode {
    GateMode              gate_mode        = GateMode::Armed;
    bool                  grammar_started  = false; // true once >=1 grammar byte consumed in Armed mode
    bool                  seen_think_open  = false;
    uint8_t               tail_len         = 0;
    char                  tail_buf[32]{};           // rolling last 32 bytes for tag matching in dormant mode
    int32_t               dfa_state        = -1;    // for EngineByteDfa
    std::vector<uint32_t> pda_heads;                // for EngineJsonSchema (indices into prog->pda_arena)
    int32_t               cached_mask_slot = -1;
};

uint64_t compute_mask_equiv_key(const GrammarCompiledProgram& prog, const GrammarStateNode& st) noexcept {
    if (st.gate_mode == GateMode::DormantInThink || st.gate_mode == GateMode::DormantWaitTrigger) {
        return 0xA110000000000001ULL; // canonical all-ones dormant mask key!
    }
    uint64_t h = 0xC0FFEE123456789BULL;
    hash_combine(h, static_cast<uint64_t>(st.gate_mode));
    hash_combine(h, (uint64_t(st.grammar_started) << 1) | uint64_t(st.seen_think_open));
    if (st.tail_len > 0) {
        hash_combine(h, st.tail_len);
        for (uint8_t i = 0; i < st.tail_len; ++i) {
            hash_combine(h, static_cast<uint8_t>(st.tail_buf[i]));
        }
    }
    if (prog.engine_kind == GrammarCompiledProgram::EngineByteDfa) {
        hash_combine(h, static_cast<uint64_t>(st.dfa_state));
    } else {
        hash_combine(h, st.pda_heads.size());
        for (uint32_t head : st.pda_heads) {
            hash_combine(h, head);
        }
    }
    return h;
}

bool is_unbounded_pure_str_body(const GrammarCompiledProgram& prog, const GrammarStateNode& st) noexcept {
    if (st.gate_mode != GateMode::Armed) return false;
    if (prog.engine_kind != GrammarCompiledProgram::EngineJsonSchema) return false;
    if (st.pda_heads.size() != 1) return false;
    std::lock_guard<std::mutex> lk(prog.pda_mu);
    const PdaFrame& f = prog.pda_arena.frames[st.pda_heads[0]];
    if (f.phase != PdaPhase::StrBody) return false;
    const SchemaNode& sn = prog.json_prog.nodes[f.schema_id];
    const Utf8State u8 = static_cast<Utf8State>(f.aux1 & 0xFu);
    const uint8_t esc  = static_cast<uint8_t>((f.aux1 >> 4) & 0xFu);
    if (u8 != UTF8_OK || esc != 0) return false;
    if (sn.kind == SchemaNode::String) {
        if (sn.pattern_dfa >= 0) return false;
        if (sn.max_length >= 0) return false;
        if (static_cast<int64_t>(f.aux0) < sn.min_length) return false;
    }
    return true;
}

// Check if `buf[0..len-1]` ends with any tag in `tags`
bool ends_with_any_tag(const char* buf, size_t len, const std::vector<std::string>& tags) noexcept {
    for (const auto& t : tags) {
        if (!t.empty() && len >= t.size() && std::memcmp(buf + len - t.size(), t.data(), t.size()) == 0) {
            return true;
        }
    }
    return false;
}

bool ends_with_tag(const char* buf, size_t len, const std::string& tag) noexcept {
    return !tag.empty() && len >= tag.size() && std::memcmp(buf + len - tag.size(), tag.data(), tag.size()) == 0;
}

// Check if `sv` is a prefix of (or starts with) any think-open tag
bool matches_think_open_token(std::string_view sv, const GateConfig& gcfg) noexcept {
    if (sv.empty()) return false;
    for (const auto& t : gcfg.think_open_tags) {
        if (t.empty()) continue;
        // Exact match or token starts with full open tag (e.g. "<think>\n")
        if (sv.size() >= t.size() && std::memcmp(sv.data(), t.data(), t.size()) == 0) return true;
        // Or token is a strict prefix of the open tag (e.g. "<|channel>" of "<|channel>thought")
        if (sv.size() < t.size() && std::memcmp(t.data(), sv.data(), sv.size()) == 0) return true;
    }
    return false;
}

inline void append_tail(char tail_buf[32], uint8_t& tail_len, char c) noexcept {
    if (tail_len < 32) {
        tail_buf[tail_len++] = c;
    } else {
        std::memmove(tail_buf, tail_buf + 1, 31);
        tail_buf[31] = c;
    }
}

bool advance_node_bytes(const GrammarCompiledProgram& prog,
                        const GrammarStateNode& src,
                        std::string_view bytes,
                        GrammarStateNode& dst) {
    dst = src;
    dst.cached_mask_slot = -1;
    const GateConfig& gcfg = prog.gate_cfg;

    size_t idx = 0;

    // 1. Dormant inside <think>...</think>
    if (dst.gate_mode == GateMode::DormantInThink) {
        while (idx < bytes.size()) {
            append_tail(dst.tail_buf, dst.tail_len, bytes[idx++]);
            if (ends_with_any_tag(dst.tail_buf, dst.tail_len, gcfg.think_close_tags)) {
                dst.tail_len = 0;
                dst.seen_think_open = true;
                dst.gate_mode = gcfg.trigger_open_tag.empty() ? GateMode::Armed : GateMode::DormantWaitTrigger;
                break;
            }
        }
        if (idx >= bytes.size()) return true;
    }

    // 2. Dormant waiting for trigger_open_tag (e.g. "<tool_call>")
    if (dst.gate_mode == GateMode::DormantWaitTrigger) {
        while (idx < bytes.size()) {
            append_tail(dst.tail_buf, dst.tail_len, bytes[idx++]);
            if (gcfg.enable_think_gate && !dst.seen_think_open &&
                ends_with_any_tag(dst.tail_buf, dst.tail_len, gcfg.think_open_tags)) {
                dst.tail_len = 0;
                dst.seen_think_open = true;
                dst.gate_mode = GateMode::DormantInThink;
                // Continue scanning remaining bytes in think mode
                while (idx < bytes.size()) {
                    append_tail(dst.tail_buf, dst.tail_len, bytes[idx++]);
                    if (ends_with_any_tag(dst.tail_buf, dst.tail_len, gcfg.think_close_tags)) {
                        dst.tail_len = 0;
                        dst.gate_mode = GateMode::DormantWaitTrigger;
                        break;
                    }
                }
                continue;
            }
            if (ends_with_tag(dst.tail_buf, dst.tail_len, gcfg.trigger_open_tag)) {
                dst.tail_len = 0;
                dst.gate_mode = GateMode::Armed;
                break;
            }
        }
        if (idx >= bytes.size()) return true;
    }

    // 3. Armed mode — check dynamic think-open entry before grammar starts
    if (dst.gate_mode == GateMode::Armed && !dst.grammar_started && gcfg.enable_think_gate && !dst.seen_think_open) {
        // Check if current tail + incoming bytes match or prefix a think_open_tag
        std::string combined(dst.tail_buf, dst.tail_len);
        combined.append(bytes.data() + idx, bytes.size() - idx);
        // If full think_open_tag appears at start of combined:
        for (const auto& t : gcfg.think_open_tags) {
            if (!t.empty() && combined.size() >= t.size() && std::memcmp(combined.data(), t.data(), t.size()) == 0) {
                const size_t rem_start = t.size();
                dst.tail_len = 0;
                dst.seen_think_open = true;
                dst.gate_mode = GateMode::DormantInThink;
                for (size_t k = rem_start; k < combined.size(); ++k) {
                    append_tail(dst.tail_buf, dst.tail_len, combined[k]);
                    if (ends_with_any_tag(dst.tail_buf, dst.tail_len, gcfg.think_close_tags)) {
                        dst.tail_len = 0;
                        dst.gate_mode = gcfg.trigger_open_tag.empty() ? GateMode::Armed : GateMode::DormantWaitTrigger;
                        if (dst.gate_mode == GateMode::Armed && k + 1 < combined.size()) {
                            return advance_node_bytes(prog, dst, std::string_view(combined).substr(k + 1), dst);
                        }
                        break;
                    }
                }
                return true;
            }
            if (!t.empty() && combined.size() < t.size() && std::memcmp(t.data(), combined.data(), combined.size()) == 0) {
                dst.tail_len = static_cast<uint8_t>(combined.size());
                std::memcpy(dst.tail_buf, combined.data(), dst.tail_len);
                return true;
            }
        }
        // If we had accumulated a partial think-open prefix (tail_len > 0) and this token diverged -> illegal!
        if (dst.tail_len > 0) return false;
    }

    // 4. Optional leading whitespace before grammar root (e.g. "\n\n" between </think> and grammar)
    if (dst.gate_mode == GateMode::Armed && !dst.grammar_started && gcfg.allow_whitespace_before) {
        while (idx < bytes.size() && is_json_ws(static_cast<uint8_t>(bytes[idx]))) {
            ++idx;
        }
        if (idx >= bytes.size()) return true;
    }

    if (dst.gate_mode == GateMode::Finished) {
        // After trigger_close_tag completes, allow only optional trailing whitespace (EOS handled in advance()).
        while (idx < bytes.size()) {
            if (!is_json_ws(static_cast<uint8_t>(bytes[idx]))) return false;
            ++idx;
        }
        return true;
    }

    auto consume_close_tag = [&]() -> bool {
        const std::string& ctag = gcfg.trigger_close_tag;
        while (idx < bytes.size()) {
            if (dst.gate_mode == GateMode::Finished) {
                if (!is_json_ws(static_cast<uint8_t>(bytes[idx]))) return false;
                ++idx;
                continue;
            }
            const size_t pos = static_cast<size_t>(dst.tail_len);
            if (pos >= ctag.size() || bytes[idx] != ctag[pos]) return false;
            dst.tail_buf[dst.tail_len++] = bytes[idx++];
            if (static_cast<size_t>(dst.tail_len) == ctag.size()) {
                dst.tail_len  = 0;
                dst.gate_mode = GateMode::Finished;
            }
        }
        return true;
    };

    if (dst.gate_mode == GateMode::MatchCloseTag) {
        return consume_close_tag();
    }

    // 5. Feed bytes [idx..bytes.size()) into active grammar engine!
    if (idx < bytes.size()) {
        dst.grammar_started = true;
    }
    const bool has_close_tag = !gcfg.trigger_close_tag.empty();
    if (prog.engine_kind == GrammarCompiledProgram::EngineByteDfa) {
        int32_t s = dst.dfa_state;
        for (; idx < bytes.size(); ++idx) {
            const uint8_t b = static_cast<uint8_t>(bytes[idx]);
            const int32_t ns = prog.dfa.step(s, b);
            if (ns < 0) {
                if (has_close_tag && prog.dfa.is_accepting(s) &&
                    b == static_cast<uint8_t>(gcfg.trigger_close_tag[0])) {
                    dst.dfa_state = s;
                    dst.gate_mode = GateMode::MatchCloseTag;
                    dst.tail_len  = 0;
                    return consume_close_tag();
                }
                return false;
            }
            s = ns;
        }
        dst.dfa_state = s;
        return true;
    } else {
        std::lock_guard<std::mutex> lk(prog.pda_mu);
        std::vector<uint32_t> cur = dst.pda_heads;
        std::vector<uint32_t> nxt;
        nxt.reserve(cur.size() * 2 + 4);
        for (; idx < bytes.size(); ++idx) {
            const uint8_t b = static_cast<uint8_t>(bytes[idx]);
            pda_step_set(prog.json_prog, prog.pda_arena, cur, b,
                         prog.max_recursion_depth, nxt);
            if (nxt.empty()) {
                bool acc = false;
                if (has_close_tag && b == static_cast<uint8_t>(gcfg.trigger_close_tag[0])) {
                    for (uint32_t h : cur) {
                        if (pda_head_is_accepting(prog.json_prog, prog.pda_arena, h)) {
                            acc = true;
                            break;
                        }
                    }
                }
                if (acc) {
                    dst.pda_heads = std::move(cur);
                    dst.gate_mode = GateMode::MatchCloseTag;
                    dst.tail_len  = 0;
                    return consume_close_tag();
                }
                return false;
            }
            cur.swap(nxt);
        }
        dst.pda_heads = std::move(cur);
        return true;
    }
}

bool is_engine_accepting(const GrammarCompiledProgram& prog, const GrammarStateNode& st) noexcept {
    if (prog.engine_kind == GrammarCompiledProgram::EngineByteDfa) {
        return prog.dfa.is_accepting(st.dfa_state);
    }
    std::lock_guard<std::mutex> lk(prog.pda_mu);
    for (uint32_t h : st.pda_heads) {
        if (pda_head_is_accepting(prog.json_prog, prog.pda_arena, h)) return true;
    }
    return false;
}

bool is_node_accepting(const GrammarCompiledProgram& prog, const GrammarStateNode& st) noexcept {
    if (st.gate_mode == GateMode::DormantInThink ||
        st.gate_mode == GateMode::DormantWaitTrigger ||
        st.gate_mode == GateMode::MatchCloseTag) {
        return false;
    }
    if (st.gate_mode == GateMode::Finished) return true;
    if (!prog.gate_cfg.trigger_close_tag.empty()) return false;
    if (st.tail_len > 0) return false;
    return is_engine_accepting(prog, st);
}

inline void set_mask_bit(uint32_t* mask, int32_t id) noexcept {
    mask[static_cast<size_t>(id >> 5)] |= (1u << static_cast<uint32_t>(id & 31));
}

inline void clear_mask_bit(uint32_t* mask, int32_t id) noexcept {
    mask[static_cast<size_t>(id >> 5)] &= ~(1u << static_cast<uint32_t>(id & 31));
}

inline void mark_trie_node_tokens(const ByteTrie& bt, uint32_t node_idx, uint32_t* mask) noexcept {
    int32_t tid = bt.nodes[node_idx].token_id;
    while (tid >= 0) {
        set_mask_bit(mask, tid);
        tid = bt.dup_next[static_cast<size_t>(tid)];
    }
}

// Compute packed bitmask via Flat Path-Compressed ByteTrie DFS!
std::vector<uint32_t> compute_bitmask_for_state(const GrammarCompiledProgram& prog,
                                                const GrammarStateNode& st) {
    const CompiledTokenTrie& ct = *prog.trie;
    const int32_t mw = ct.mask_words;

    // Fast path 1: Dormant inside <think>...</think> or waiting for trigger -> all-1s mask!
    if (st.gate_mode == GateMode::DormantInThink || st.gate_mode == GateMode::DormantWaitTrigger) {
        return ct.all_ones_mask;
    }

    std::vector<uint32_t> mask(static_cast<size_t>(mw), 0u);
    auto allow_subtrie_by_advance = [&](uint8_t first_byte) {
        const int32_t child = ct.full_trie.root_child[first_byte];
        if (child < 0) return;
        std::vector<uint32_t> stk = {static_cast<uint32_t>(child)};
        while (!stk.empty()) {
            const uint32_t u = stk.back(); stk.pop_back();
            const auto& nd = ct.full_trie.nodes[u];
            if (nd.token_id >= 0) {
                int32_t tid = nd.token_id;
                while (tid >= 0) {
                    GrammarStateNode tmp;
                    if (advance_node_bytes(prog, st, ct.token_sv(tid), tmp)) {
                        set_mask_bit(mask.data(), tid);
                    }
                    tid = ct.full_trie.dup_next[static_cast<size_t>(tid)];
                }
            }
            for (uint16_t ei = 0; ei < nd.edge_count; ++ei) {
                stk.push_back(ct.full_trie.edges[nd.edge_offset + ei].child);
            }
        }
    };

    if (st.gate_mode == GateMode::Finished) {
        if (prog.gate_cfg.eos_token_id >= 0 && prog.gate_cfg.eos_token_id < ct.vocab_size) {
            set_mask_bit(mask.data(), prog.gate_cfg.eos_token_id);
        }
        for (uint8_t ws : {' ', '\t', '\r', '\n'}) {
            allow_subtrie_by_advance(ws);
        }
        return mask;
    }

    if (st.gate_mode == GateMode::MatchCloseTag) {
        const std::string& ctag = prog.gate_cfg.trigger_close_tag;
        if (static_cast<size_t>(st.tail_len) < ctag.size()) {
            allow_subtrie_by_advance(static_cast<uint8_t>(ctag[st.tail_len]));
        }
        return mask;
    }

    // Special case: mid-way through a multi-token think-open prefix (e.g. saw "<|channel>", need "thought")
    if (!st.grammar_started && st.tail_len > 0) {
        const std::string pfx(st.tail_buf, st.tail_len);
        for (const auto& t : prog.gate_cfg.think_open_tags) {
            if (t.size() > pfx.size() && std::memcmp(t.data(), pfx.data(), pfx.size()) == 0) {
                const uint8_t need_b0 = static_cast<uint8_t>(t[pfx.size()]);
                const int32_t child = ct.full_trie.root_child[need_b0];
                if (child >= 0) {
                    // Check tokens in subtrie
                    std::vector<uint32_t> stk = {static_cast<uint32_t>(child)};
                    while (!stk.empty()) {
                        const uint32_t u = stk.back(); stk.pop_back();
                        const auto& nd = ct.full_trie.nodes[u];
                        if (nd.token_id >= 0) {
                            int32_t tid = nd.token_id;
                            while (tid >= 0) {
                                GrammarStateNode tmp;
                                if (advance_node_bytes(prog, st, ct.token_sv(tid), tmp)) {
                                    set_mask_bit(mask.data(), tid);
                                }
                                tid = ct.full_trie.dup_next[static_cast<size_t>(tid)];
                            }
                        }
                        for (uint16_t ei = 0; ei < nd.edge_count; ++ei) {
                            stk.push_back(ct.full_trie.edges[nd.edge_offset + ei].child);
                        }
                    }
                }
            }
        }
        return mask;
    }

    // Fast path 2: Unbounded JSON StrBody (uses precomputed pure_json_str_mask + tiny non_pure_json_trie!)
    const bool use_pure_str_accel = is_unbounded_pure_str_body(prog, st);
    const ByteTrie& bt = use_pure_str_accel ? ct.non_pure_json_trie : ct.full_trie;
    if (use_pure_str_accel) {
        std::memcpy(mask.data(), ct.pure_json_str_mask.data(), static_cast<size_t>(mw) * sizeof(uint32_t));
    }

    if (prog.engine_kind == GrammarCompiledProgram::EngineByteDfa) {
        // DFS over ByteTrie carrying DFA state ID (and optional leading-WS flag)
        struct Frame {
            uint32_t trie_node;
            int32_t  dfa_state;
            bool     in_leading_ws;
        };
        std::vector<Frame> stk;
        stk.reserve(512);
        const bool lead_ws = (!st.grammar_started && prog.gate_cfg.allow_whitespace_before);
        stk.push_back({0u, st.dfa_state, lead_ws});

        while (!stk.empty()) {
            const Frame fr = stk.back();
            stk.pop_back();
            const FlatTrieNode& nd = bt.nodes[fr.trie_node];

            if (fr.trie_node != 0u && nd.token_id >= 0) {
                if ((nd.flags & 1u) != 0u) {
                    // Compressed leaf suffix: verify remaining bytes directly!
                    int32_t s = fr.dfa_state;
                    bool ws = fr.in_leading_ws;
                    bool ok = true;
                    const uint8_t* p = ct.raw_bytes.data() + nd.suffix_offset;
                    for (uint32_t k = 0; k < nd.suffix_len; ++k) {
                        const uint8_t b = p[k];
                        if (ws && is_json_ws(b)) continue;
                        ws = false;
                        s = prog.dfa.step(s, b);
                        if (s < 0) { ok = false; break; }
                    }
                    if (ok) mark_trie_node_tokens(bt, fr.trie_node, mask.data());
                    continue;
                } else {
                    mark_trie_node_tokens(bt, fr.trie_node, mask.data());
                }
            }

            const ByteSet lb = prog.dfa.legal_bytes_of(fr.dfa_state);
            for (uint16_t ei = 0; ei < nd.edge_count; ++ei) {
                const FlatTrieEdge& e = bt.edges[nd.edge_offset + ei];
                if (fr.in_leading_ws && is_json_ws(e.byte)) {
                    stk.push_back({e.child, fr.dfa_state, true});
                } else if (lb.test(e.byte)) {
                    const int32_t ns = prog.dfa.step(fr.dfa_state, e.byte);
                    if (ns >= 0) stk.push_back({e.child, ns, false});
                }
            }
        }
    } else {
        // JSON Schema PDA DFS over ByteTrie!
        std::lock_guard<std::mutex> lk(prog.pda_mu);
        struct Frame {
            uint32_t              trie_node;
            std::vector<uint32_t> heads;
        };
        std::vector<Frame> stk;
        stk.reserve(512);
        stk.push_back({0u, st.pda_heads});
        std::vector<uint32_t> nxt_heads;
        nxt_heads.reserve(16);

        while (!stk.empty()) {
            Frame fr = std::move(stk.back());
            stk.pop_back();
            const FlatTrieNode& nd = bt.nodes[fr.trie_node];

            if (fr.trie_node != 0u && nd.token_id >= 0) {
                if ((nd.flags & 1u) != 0u) {
                    // Compressed leaf suffix
                    std::vector<uint32_t> cur = std::move(fr.heads);
                    bool ok = true;
                    const uint8_t* p = ct.raw_bytes.data() + nd.suffix_offset;
                    for (uint32_t k = 0; k < nd.suffix_len; ++k) {
                        pda_step_set(prog.json_prog, prog.pda_arena, cur, p[k],
                                     prog.max_recursion_depth, nxt_heads);
                        if (nxt_heads.empty()) {
                            ok = false;
                            if (!prog.gate_cfg.trigger_close_tag.empty() &&
                                p[k] == static_cast<uint8_t>(prog.gate_cfg.trigger_close_tag[0])) {
                                bool acc = false;
                                for (uint32_t h : cur) {
                                    if (pda_head_is_accepting(prog.json_prog, prog.pda_arena, h)) { acc = true; break; }
                                }
                                if (acc) {
                                    const std::string& ctag = prog.gate_cfg.trigger_close_tag;
                                    size_t cpos = 0;
                                    ok = true;
                                    for (uint32_t j = k; j < nd.suffix_len; ++j) {
                                        if (cpos < ctag.size()) {
                                            if (p[j] != static_cast<uint8_t>(ctag[cpos++])) { ok = false; break; }
                                        } else if (!is_json_ws(p[j])) {
                                            ok = false; break;
                                        }
                                    }
                                }
                            }
                            break;
                        }
                        cur.swap(nxt_heads);
                    }
                    if (ok) mark_trie_node_tokens(bt, fr.trie_node, mask.data());
                    continue;
                } else {
                    mark_trie_node_tokens(bt, fr.trie_node, mask.data());
                }
            }

            // Fast root-edge pruning: if at root and only a few outgoing bytes can possibly match,
            // only iterate edges that transition to non-empty heads.
            for (uint16_t ei = 0; ei < nd.edge_count; ++ei) {
                const FlatTrieEdge& e = bt.edges[nd.edge_offset + ei];
                pda_step_set(prog.json_prog, prog.pda_arena, fr.heads, e.byte,
                             prog.max_recursion_depth, nxt_heads);
                if (!nxt_heads.empty()) {
                    stk.push_back({e.child, nxt_heads});
                }
            }
        }
    }

    // Also allow think-open tokens at initial armed state when enable_think_gate && !start_dormant
    if (!st.grammar_started && prog.gate_cfg.enable_think_gate && !st.seen_think_open) {
        for (const auto& t : prog.gate_cfg.think_open_tags) {
            if (t.empty()) continue;
            const int32_t child = ct.full_trie.root_child[static_cast<uint8_t>(t[0])];
            if (child < 0) continue;
            std::vector<uint32_t> stk = {static_cast<uint32_t>(child)};
            while (!stk.empty()) {
                const uint32_t u = stk.back(); stk.pop_back();
                const auto& nd = ct.full_trie.nodes[u];
                if (nd.token_id >= 0) {
                    int32_t tid = nd.token_id;
                    while (tid >= 0) {
                        if (matches_think_open_token(ct.token_sv(tid), prog.gate_cfg)) {
                            set_mask_bit(mask.data(), tid);
                        }
                        tid = ct.full_trie.dup_next[static_cast<size_t>(tid)];
                    }
                }
                for (uint16_t ei = 0; ei < nd.edge_count; ++ei) {
                    stk.push_back(ct.full_trie.edges[nd.edge_offset + ei].child);
                }
            }
        }
    }

    // Allow trigger_close_tag (e.g. "</tool_call>") once engine reaches an accepting state
    if (!prog.gate_cfg.trigger_close_tag.empty() && is_engine_accepting(prog, st)) {
        allow_subtrie_by_advance(static_cast<uint8_t>(prog.gate_cfg.trigger_close_tag[0]));
        for (uint8_t ws : {' ', '\t', '\r', '\n'}) {
            allow_subtrie_by_advance(ws);
        }
    }

    // EOS handling: allow EOS iff accepting; disallow EOS when not accepting
    if (prog.gate_cfg.eos_token_id >= 0 && prog.gate_cfg.eos_token_id < ct.vocab_size) {
        if (is_node_accepting(prog, st)) {
            set_mask_bit(mask.data(), prog.gate_cfg.eos_token_id);
        } else {
            clear_mask_bit(mask.data(), prog.gate_cfg.eos_token_id);
        }
    }

    return mask;
}

// ============================================================================
// Global Compiled-Grammar LRU Cache (Default Capacity = 64)
// Key = (tokenizer_id, vocab_hash, sha256(spec + opts))
// ============================================================================
struct GrammarLruCache {
    std::mutex mu;
    uint32_t   capacity  = 64u;
    uint64_t   hits      = 0;
    uint64_t   misses    = 0;
    uint64_t   evictions = 0;

    using Entry = std::pair<std::string, std::shared_ptr<GrammarCompiledProgram>>;
    std::list<Entry>                                     lru;
    std::unordered_map<std::string, std::list<Entry>::iterator> map;

    std::shared_ptr<GrammarCompiledProgram> get(const std::string& key) {
        std::lock_guard<std::mutex> lk(mu);
        auto it = map.find(key);
        if (it == map.end()) {
            ++misses;
            return nullptr;
        }
        ++hits;
        lru.splice(lru.begin(), lru, it->second);
        return it->second->second;
    }

    void put(const std::string& key, std::shared_ptr<GrammarCompiledProgram> prog) {
        std::lock_guard<std::mutex> lk(mu);
        if (capacity == 0u) return;
        auto it = map.find(key);
        if (it != map.end()) {
            it->second->second = std::move(prog);
            lru.splice(lru.begin(), lru, it->second);
            return;
        }
        while (lru.size() >= capacity) {
            const std::string& evict_key = lru.back().first;
            map.erase(evict_key);
            lru.pop_back();
            ++evictions;
        }
        lru.emplace_front(key, std::move(prog));
        map[key] = lru.begin();
    }

    strix_grammar_cache_stats_t stats() {
        std::lock_guard<std::mutex> lk(mu);
        strix_grammar_cache_stats_t s{};
        s.hits      = hits;
        s.misses    = misses;
        s.evictions = evictions;
        s.entries   = static_cast<uint32_t>(lru.size());
        s.capacity  = capacity;
        return s;
    }

    void set_capacity(uint32_t cap) {
        std::lock_guard<std::mutex> lk(mu);
        capacity = cap;
        while (lru.size() > capacity) {
            map.erase(lru.back().first);
            lru.pop_back();
            ++evictions;
        }
    }

    void clear() {
        std::lock_guard<std::mutex> lk(mu);
        lru.clear();
        map.clear();
        hits      = 0;
        misses    = 0;
        evictions = 0;
    }
};

GrammarLruCache& global_grammar_cache() {
    static GrammarLruCache inst;
    return inst;
}

std::string build_cache_key(const std::string& vocab_hash,
                            const char* spec_utf8,
                            size_t spec_len,
                            const strix_grammar_options_t& opts) {
    Sha256 sha;
    sha.update_str(opts.tokenizer_id ? opts.tokenizer_id : "");
    sha.update_str(vocab_hash);
    sha.update_u32(static_cast<uint32_t>(opts.kind));
    sha.update_u32(static_cast<uint32_t>(opts.backend));
    sha.update_u32(static_cast<uint32_t>(opts.max_recursion_depth));
    sha.update_u32(static_cast<uint32_t>(opts.enable_think_gate));
    sha.update_u32(static_cast<uint32_t>(opts.start_dormant));
    sha.update_u32(static_cast<uint32_t>(opts.allow_whitespace_before));
    sha.update_u32(static_cast<uint32_t>(opts.strict_json));
    sha.update_u32(static_cast<uint32_t>(opts.eos_token_id));
    sha.update_str(opts.think_open_tag ? opts.think_open_tag : "");
    sha.update_str(opts.think_close_tag ? opts.think_close_tag : "");
    sha.update_str(opts.trigger_open_tag ? opts.trigger_open_tag : "");
    sha.update_str(opts.trigger_close_tag ? opts.trigger_close_tag : "");
    sha.update_u32(static_cast<uint32_t>(spec_len));
    if (spec_utf8 && spec_len > 0) sha.update(spec_utf8, spec_len);
    return sha.final_hex();
}

} // namespace

// ============================================================================
// GrammarConstraint::Impl (Per-Request CoW Session State Arena)
// ============================================================================
struct GrammarConstraint::Impl {
    std::shared_ptr<GrammarCompiledProgram> prog;
    std::vector<GrammarStateNode>           states; // persistent immutable/CoW nodes (handle = index)
    std::mutex                              state_mu;

    void init_root_state() {
        states.clear();
        GrammarStateNode root{};
        const GateConfig& gc = prog->gate_cfg;
        if (gc.enable_think_gate && gc.start_dormant) {
            root.gate_mode = GateMode::DormantInThink;
        } else if (!gc.trigger_open_tag.empty()) {
            root.gate_mode = GateMode::DormantWaitTrigger;
        } else {
            root.gate_mode = GateMode::Armed;
        }
        root.dfa_state = prog->initial_dfa_state;
        root.pda_heads = prog->initial_pda_heads;
        root.cached_mask_slot = prog->find_mask_slot(compute_mask_equiv_key(*prog, root));
        states.push_back(std::move(root));
    }
};

GrammarConstraint::~GrammarConstraint() = default;

std::unique_ptr<GrammarConstraint> GrammarConstraint::compile(
    const char* spec_utf8,
    size_t spec_len,
    const char* const* token_pieces,
    const uint32_t* token_lengths,
    int32_t vocab_size,
    const strix_grammar_options_t& opts,
    GrammarCompileResult* out_result) {
    auto fail = [&](int32_t code, const std::string& msg) -> std::unique_ptr<GrammarConstraint> {
        if (out_result) {
            out_result->error_code    = code;
            out_result->error_message = msg;
        }
        return nullptr;
    };

    if (!token_pieces || vocab_size <= 0) {
        return fail(STRIX_GRAMMAR_ERR_INVALID_ARG, "token_pieces and positive vocab_size are required");
    }
    if (!spec_utf8 && opts.kind != STRIX_GRAMMAR_FLASHCUA_RIL) {
        return fail(STRIX_GRAMMAR_ERR_INVALID_ARG, "spec_utf8 is required");
    }
    if (spec_utf8 && spec_len == 0 && opts.kind != STRIX_GRAMMAR_FLASHCUA_RIL && opts.kind != STRIX_GRAMMAR_REGEX) {
        spec_len = std::strlen(spec_utf8);
    }

    const int32_t timeout_ms = (opts.compile_timeout_ms > 0) ? opts.compile_timeout_ms : 250;
    const int32_t max_depth  = (opts.max_recursion_depth > 0) ? opts.max_recursion_depth : 16;
    CompileDeadline deadline(timeout_ms);

    // Optional libllguidance dynamic probe
    static LlGuidanceApi s_llg_api;
    static std::mutex    s_llg_mu;
    if (opts.backend == STRIX_GRAMMAR_BACKEND_LLGUIDANCE) {
        std::lock_guard<std::mutex> lk(s_llg_mu);
        std::string lerr;
        if (!s_llg_api.try_load(opts.llguidance_lib_path, &lerr)) {
            return fail(STRIX_GRAMMAR_ERR_BACKEND, lerr);
        }
    } else if (opts.backend == STRIX_GRAMMAR_BACKEND_AUTO && opts.llguidance_lib_path && opts.llguidance_lib_path[0] != '\0') {
        std::lock_guard<std::mutex> lk(s_llg_mu);
        s_llg_api.try_load(opts.llguidance_lib_path, nullptr);
    }

    // 1. Build or fetch cached CompiledTokenTrie
    bool timed_out = false;
    auto trie = global_trie_cache().get_or_build(token_pieces, token_lengths, vocab_size, &deadline, timed_out);
    if (timed_out || !trie) {
        return fail(STRIX_GRAMMAR_ERR_COMPILE_TIMEOUT,
                    "Grammar compilation timed out while building byte-level token trie");
    }

    // 2. Check global (tokenizer_id, sha256(spec + opts)) LRU cache
    const std::string cache_key = build_cache_key(trie->vocab_hash, spec_utf8, spec_len, opts);
    std::shared_ptr<GrammarCompiledProgram> prog = global_grammar_cache().get(cache_key);

    if (!prog) {
        prog = std::make_shared<GrammarCompiledProgram>();
        prog->trie                = trie;
        prog->backend_name        = "cleanroom";
        prog->max_recursion_depth = max_depth;
        prog->gate_cfg.init_from_opts(opts);

        const std::string_view spec_sv(spec_utf8 ? spec_utf8 : "", spec_len);
        int32_t err_code = STRIX_GRAMMAR_OK;
        std::string err_msg;

        switch (opts.kind) {
            case STRIX_GRAMMAR_JSON_SCHEMA: {
                prog->engine_kind = GrammarCompiledProgram::EngineJsonSchema;
                JsonVal root_jv;
                JsonParser jp(spec_sv, max_depth + 4, &deadline);
                if (!jp.parse(root_jv, err_code, err_msg)) {
                    return fail(err_code, err_msg);
                }
                const bool strict = (opts.strict_json != 0);
                prog->json_prog.root_schema = prog->json_prog.compile_schema_node(
                    root_jv, 0, max_depth, strict, &deadline, err_code, err_msg);
                if (err_code != STRIX_GRAMMAR_OK) {
                    return fail(err_code, err_msg);
                }
                PdaFrame done{};
                done.parent = UINT32_MAX;
                done.phase  = PdaPhase::Done;
                const uint32_t done_id = prog->pda_arena.intern_frame(done);
                push_value_start(prog->json_prog, prog->pda_arena, done_id,
                                 prog->json_prog.root_schema, 0, max_depth, prog->initial_pda_heads);
                break;
            }
            case STRIX_GRAMMAR_TOOL_CALL: {
                prog->engine_kind = GrammarCompiledProgram::EngineJsonSchema;
                JsonVal root_jv;
                JsonParser jp(spec_sv, max_depth + 4, &deadline);
                if (!jp.parse(root_jv, err_code, err_msg)) {
                    return fail(err_code, err_msg);
                }
                const bool strict = (opts.strict_json != 0);
                if (!prog->json_prog.compile_tool_call(root_jv, max_depth, strict, &deadline, err_code, err_msg)) {
                    return fail(err_code, err_msg);
                }
                PdaFrame done{};
                done.parent = UINT32_MAX;
                done.phase  = PdaPhase::Done;
                const uint32_t done_id = prog->pda_arena.intern_frame(done);
                push_value_start(prog->json_prog, prog->pda_arena, done_id,
                                 prog->json_prog.root_schema, 0, max_depth, prog->initial_pda_heads);
                break;
            }
            case STRIX_GRAMMAR_REGEX: {
                prog->engine_kind = GrammarCompiledProgram::EngineByteDfa;
                if (!compile_regex_dfa(spec_sv, max_depth, &deadline, prog->dfa, err_code, err_msg)) {
                    return fail(err_code, err_msg);
                }
                prog->initial_dfa_state = prog->dfa.start_dfa;
                break;
            }
            case STRIX_GRAMMAR_CFG: {
                prog->engine_kind = GrammarCompiledProgram::EngineByteDfa;
                if (!compile_cfg_dfa(spec_sv, max_depth, &deadline, prog->dfa, err_code, err_msg)) {
                    return fail(err_code, err_msg);
                }
                prog->initial_dfa_state = prog->dfa.start_dfa;
                break;
            }
            case STRIX_GRAMMAR_FLASHCUA_RIL: {
                prog->engine_kind = GrammarCompiledProgram::EngineByteDfa;
                const std::string_view ril_sv = spec_sv.empty() ? std::string_view("@flashcua_ril") : spec_sv;
                if (!compile_cfg_dfa(ril_sv, max_depth, &deadline, prog->dfa, err_code, err_msg)) {
                    return fail(err_code, err_msg);
                }
                prog->initial_dfa_state = prog->dfa.start_dfa;
                break;
            }
            default:
                return fail(STRIX_GRAMMAR_ERR_INVALID_ARG, "Unknown strix_grammar_kind_t");
        }

        if (deadline.expired_now()) {
            return fail(STRIX_GRAMMAR_ERR_COMPILE_TIMEOUT, "Grammar compilation exceeded timeout cap");
        }

        // Precompute initial state's bitmask into shared mask cache
        GrammarStateNode init_node{};
        if (prog->gate_cfg.enable_think_gate && prog->gate_cfg.start_dormant) {
            init_node.gate_mode = GateMode::DormantInThink;
        } else if (!prog->gate_cfg.trigger_open_tag.empty()) {
            init_node.gate_mode = GateMode::DormantWaitTrigger;
        } else {
            init_node.gate_mode = GateMode::Armed;
        }
        init_node.dfa_state = prog->initial_dfa_state;
        init_node.pda_heads = prog->initial_pda_heads;
        auto init_mask = compute_bitmask_for_state(*prog, init_node);
        prog->lookup_or_store_mask(compute_mask_equiv_key(*prog, init_node), std::move(init_mask));

        if (deadline.expired_now()) {
            return fail(STRIX_GRAMMAR_ERR_COMPILE_TIMEOUT, "Grammar compilation exceeded timeout cap during mask precomputation");
        }

        global_grammar_cache().put(cache_key, prog);
    }

    auto gc = std::make_unique<GrammarConstraint>();
    gc->impl_ = std::make_unique<Impl>();
    gc->impl_->prog = std::move(prog);
    gc->impl_->init_root_state();

    if (out_result) {
        out_result->error_code = STRIX_GRAMMAR_OK;
        out_result->error_message.clear();
    }
    return gc;
}

std::unique_ptr<GrammarConstraint> GrammarConstraint::compile_for_tokenizer(
    const Qwen4Tokenizer& tokenizer,
    const char* spec_utf8,
    size_t spec_len,
    const strix_grammar_options_t& opts,
    GrammarCompileResult* out_result) {
    const int32_t vs = tokenizer.vocab_size();
    if (vs <= 0) {
        if (out_result) {
            out_result->error_code    = STRIX_GRAMMAR_ERR_INVALID_ARG;
            out_result->error_message = "Tokenizer has empty vocabulary";
        }
        return nullptr;
    }
    std::vector<std::string> pieces(static_cast<size_t>(vs));
    std::vector<const char*> ptrs(static_cast<size_t>(vs));
    std::vector<uint32_t>    lens(static_cast<size_t>(vs));
    for (int32_t i = 0; i < vs; ++i) {
        pieces[static_cast<size_t>(i)] = tokenizer.decode_token(i, /*skip_special=*/false);
        ptrs[static_cast<size_t>(i)]   = pieces[static_cast<size_t>(i)].data();
        lens[static_cast<size_t>(i)]   = static_cast<uint32_t>(pieces[static_cast<size_t>(i)].size());
    }
    strix_grammar_options_t eff = opts;
    if (eff.eos_token_id < 0 && tokenizer.eos_id() >= 0 && tokenizer.eos_id() < vs) {
        eff.eos_token_id = tokenizer.eos_id();
    }
    return compile(spec_utf8, spec_len, ptrs.data(), lens.data(), vs, eff, out_result);
}

int32_t GrammarConstraint::vocab_size() const noexcept {
    return (impl_ && impl_->prog && impl_->prog->trie) ? impl_->prog->trie->vocab_size : 0;
}

int32_t GrammarConstraint::mask_words() const noexcept {
    return (impl_ && impl_->prog && impl_->prog->trie) ? impl_->prog->trie->mask_words : 0;
}

const char* GrammarConstraint::backend_name() const noexcept {
    return (impl_ && impl_->prog) ? impl_->prog->backend_name.c_str() : "none";
}

strix_grammar_state_t GrammarConstraint::initial_state() const noexcept {
    return (impl_ && !impl_->states.empty()) ? 0ULL : kInvalidState;
}

bool GrammarConstraint::is_dormant(strix_grammar_state_t state) const noexcept {
    if (!impl_) return false;
    std::lock_guard<std::mutex> lk(impl_->state_mu);
    if (state >= impl_->states.size()) return false;
    const GateMode m = impl_->states[static_cast<size_t>(state)].gate_mode;
    return m == GateMode::DormantInThink || m == GateMode::DormantWaitTrigger;
}

bool GrammarConstraint::is_accepting(strix_grammar_state_t state) const noexcept {
    if (!impl_) return false;
    std::lock_guard<std::mutex> lk(impl_->state_mu);
    if (state >= impl_->states.size()) return false;
    return is_node_accepting(*impl_->prog, impl_->states[static_cast<size_t>(state)]);
}

const uint32_t* GrammarConstraint::next_mask_ptr(strix_grammar_state_t state) {
    if (!impl_) return nullptr;
    int32_t slot = -1;
    GrammarStateNode snap{};
    {
        std::lock_guard<std::mutex> lk(impl_->state_mu);
        if (state >= impl_->states.size()) return nullptr;
        slot = impl_->states[static_cast<size_t>(state)].cached_mask_slot;
        if (slot < 0) snap = impl_->states[static_cast<size_t>(state)];
    }
    if (slot >= 0) {
        return impl_->prog->mask_ptr_by_slot(slot);
    }

    const uint64_t eq_key = compute_mask_equiv_key(*impl_->prog, snap);
    slot = impl_->prog->find_mask_slot(eq_key);
    if (slot < 0) {
        auto mask_vec = compute_bitmask_for_state(*impl_->prog, snap);
        slot = impl_->prog->lookup_or_store_mask(eq_key, std::move(mask_vec));
    }
    {
        std::lock_guard<std::mutex> lk(impl_->state_mu);
        if (state < impl_->states.size()) {
            impl_->states[static_cast<size_t>(state)].cached_mask_slot = slot;
        }
    }
    return impl_->prog->mask_ptr_by_slot(slot);
}

int32_t GrammarConstraint::next_mask(strix_grammar_state_t state,
                                     uint32_t* out_mask_words,
                                     int32_t mask_word_count) {
    if (!impl_ || !out_mask_words) return STRIX_GRAMMAR_ERR_INVALID_ARG;
    const int32_t mw = impl_->prog->trie->mask_words;
    if (mask_word_count < mw) return STRIX_GRAMMAR_ERR_INVALID_ARG;
    const uint32_t* ptr = next_mask_ptr(state);
    if (!ptr) return STRIX_GRAMMAR_ERR_INVALID_STATE;
    std::memcpy(out_mask_words, ptr, static_cast<size_t>(mw) * sizeof(uint32_t));
    return STRIX_GRAMMAR_OK;
}

bool GrammarConstraint::is_token_allowed(strix_grammar_state_t state, int32_t token_id) {
    if (!impl_ || token_id < 0 || token_id >= impl_->prog->trie->vocab_size) return false;
    const uint32_t* ptr = next_mask_ptr(state);
    if (!ptr) return false;
    return (ptr[static_cast<size_t>(token_id >> 5)] & (1u << static_cast<uint32_t>(token_id & 31))) != 0u;
}

strix_grammar_state_t GrammarConstraint::advance(strix_grammar_state_t state, int32_t token_id) {
    if (!impl_) return kInvalidState;
    const CompiledTokenTrie& ct = *impl_->prog->trie;
    if (token_id < 0 || token_id >= ct.vocab_size) return kInvalidState;

    GrammarStateNode src{};
    {
        std::lock_guard<std::mutex> lk(impl_->state_mu);
        if (state >= impl_->states.size()) return kInvalidState;
        src = impl_->states[static_cast<size_t>(state)];
    }

    // EOS token transitions accepting state to Finished (or stays dormant if inside <think>)
    if (impl_->prog->gate_cfg.eos_token_id >= 0 && token_id == impl_->prog->gate_cfg.eos_token_id) {
        if (src.gate_mode == GateMode::MatchCloseTag) {
            return kInvalidState;
        }
        if (src.gate_mode == GateMode::Armed || src.gate_mode == GateMode::Finished) {
            if (!is_node_accepting(*impl_->prog, src)) return kInvalidState;
            GrammarStateNode dst = src;
            dst.gate_mode = GateMode::Finished;
            dst.cached_mask_slot = -1;
            std::lock_guard<std::mutex> lk(impl_->state_mu);
            const uint64_t nid = static_cast<uint64_t>(impl_->states.size());
            impl_->states.push_back(std::move(dst));
            return nid;
        }
    }

    GrammarStateNode dst{};
    if (!advance_node_bytes(*impl_->prog, src, ct.token_sv(token_id), dst)) {
        return kInvalidState;
    }
    dst.cached_mask_slot = impl_->prog->find_mask_slot(compute_mask_equiv_key(*impl_->prog, dst));

    std::lock_guard<std::mutex> lk(impl_->state_mu);
    const uint64_t nid = static_cast<uint64_t>(impl_->states.size());
    impl_->states.push_back(std::move(dst));
    return nid;
}

int32_t GrammarConstraint::apply_mask_f32(strix_grammar_state_t state, float* logits, int32_t vocab_size) {
    if (!impl_ || !logits || vocab_size <= 0) return STRIX_GRAMMAR_ERR_INVALID_ARG;
    const uint32_t* ptr = next_mask_ptr(state);
    if (!ptr) return STRIX_GRAMMAR_ERR_INVALID_STATE;
    const int32_t n = std::min(vocab_size, impl_->prog->trie->vocab_size);
    return apply_bitmask_f32(logits, n, ptr, impl_->prog->trie->mask_words);
}

int32_t GrammarConstraint::apply_bitmask_f32(float* logits,
                                             int32_t vocab_size,
                                             const uint32_t* mask_words,
                                             int32_t mask_word_count) noexcept {
    if (!logits || !mask_words || vocab_size <= 0) return STRIX_GRAMMAR_ERR_INVALID_ARG;
    const int32_t need_words = (vocab_size + 31) / 32;
    if (mask_word_count < need_words) return STRIX_GRAMMAR_ERR_INVALID_ARG;

    const float kNegInf = -std::numeric_limits<float>::infinity();
    const int32_t full_words = vocab_size / 32;
    for (int32_t wi = 0; wi < full_words; ++wi) {
        const uint32_t w = mask_words[wi];
        if (w == 0xFFFFFFFFu) continue;
        float* base = logits + static_cast<size_t>(wi) * 32u;
        if (w == 0u) {
            for (int32_t b = 0; b < 32; ++b) base[b] = kNegInf;
            continue;
        }
        uint32_t inv = ~w;
        while (inv != 0u) {
            const uint32_t bit = ctz32(inv);
            base[bit] = kNegInf;
            inv &= (inv - 1u);
        }
    }
    const int32_t rem = vocab_size - full_words * 32;
    if (rem > 0) {
        const uint32_t w = mask_words[full_words];
        float* base = logits + static_cast<size_t>(full_words) * 32u;
        for (int32_t b = 0; b < rem; ++b) {
            if ((w & (1u << static_cast<uint32_t>(b))) == 0u) {
                base[b] = kNegInf;
            }
        }
    }
    return STRIX_GRAMMAR_OK;
}

void GrammarConstraint::reset_session_states() {
    if (!impl_) return;
    std::lock_guard<std::mutex> lk(impl_->state_mu);
    impl_->init_root_state();
}

size_t GrammarConstraint::state_node_count() const noexcept {
    if (!impl_) return 0;
    std::lock_guard<std::mutex> lk(impl_->state_mu);
    return impl_->states.size();
}

strix_grammar_cache_stats_t GrammarConstraint::cache_stats() {
    return global_grammar_cache().stats();
}

void GrammarConstraint::cache_set_capacity(uint32_t capacity) {
    global_grammar_cache().set_capacity(capacity);
}

void GrammarConstraint::cache_clear() {
    global_grammar_cache().clear();
}

} // namespace strix

// ============================================================================
// C-ABI Implementation (Opaque strix_grammar_t wrapping strix::GrammarConstraint)
// ============================================================================
struct strix_grammar_t {
    std::unique_ptr<strix::GrammarConstraint> constraint;
};

namespace strix {

GrammarConstraint* unwrap_grammar(strix_grammar_t* g) noexcept {
    return g ? g->constraint.get() : nullptr;
}

const GrammarConstraint* unwrap_grammar(const strix_grammar_t* g) noexcept {
    return g ? g->constraint.get() : nullptr;
}

strix_grammar_t* wrap_grammar(std::unique_ptr<GrammarConstraint> g) {
    if (!g) return nullptr;
    auto h = std::make_unique<strix_grammar_t>();
    h->constraint = std::move(g);
    return h.release();
}

} // namespace strix

namespace {
static void copy_err_msg(char* err_buf, size_t err_buf_len, const std::string& msg) {
    if (!err_buf || err_buf_len == 0) return;
    const size_t n = std::min(msg.size(), err_buf_len - 1);
    std::memcpy(err_buf, msg.data(), n);
    err_buf[n] = '\0';
}
} // namespace

extern "C" {

STRIX_API void strix_grammar_default_options(strix_grammar_options_t* opts) {
    if (!opts) return;
    std::memset(opts, 0, sizeof(*opts));
    opts->struct_size             = static_cast<uint32_t>(sizeof(strix_grammar_options_t));
    opts->kind                    = STRIX_GRAMMAR_JSON_SCHEMA;
    opts->backend                 = STRIX_GRAMMAR_BACKEND_AUTO;
    opts->compile_timeout_ms      = 250;
    opts->max_recursion_depth     = 16;
    opts->enable_think_gate       = 1;
    opts->start_dormant           = 0;
    opts->allow_whitespace_before = 0;
    opts->strict_json             = 1;
    opts->eos_token_id            = -1;
}

STRIX_API strix_grammar_t* strix_grammar_compile(const char* spec_utf8,
                                                 size_t spec_len,
                                                 const char* const* token_pieces,
                                                 const uint32_t* token_lengths,
                                                 int32_t vocab_size,
                                                 const strix_grammar_options_t* opts,
                                                 int32_t* out_err_code,
                                                 char* err_buf,
                                                 size_t err_buf_len) {
    try {
        strix_grammar_options_t eff{};
        if (opts) {
            if (opts->struct_size != 0 && opts->struct_size != static_cast<uint32_t>(sizeof(strix_grammar_options_t))) {
                if (out_err_code) *out_err_code = STRIX_GRAMMAR_ERR_INVALID_ARG;
                copy_err_msg(err_buf, err_buf_len, "strix_grammar_compile: options struct_size mismatch");
                return nullptr;
            }
            eff = *opts;
        } else {
            strix_grammar_default_options(&eff);
        }

        strix::GrammarCompileResult res{};
        auto gc = strix::GrammarConstraint::compile(
            spec_utf8, spec_len, token_pieces, token_lengths, vocab_size, eff, &res);
        if (out_err_code) *out_err_code = res.error_code;
        if (!gc) {
            copy_err_msg(err_buf, err_buf_len, res.error_message);
            return nullptr;
        }
        auto handle = std::make_unique<strix_grammar_t>();
        handle->constraint = std::move(gc);
        return handle.release();
    } catch (const std::exception& ex) {
        if (out_err_code) *out_err_code = STRIX_GRAMMAR_ERR_BACKEND;
        copy_err_msg(err_buf, err_buf_len, ex.what());
        return nullptr;
    } catch (...) {
        if (out_err_code) *out_err_code = STRIX_GRAMMAR_ERR_BACKEND;
        copy_err_msg(err_buf, err_buf_len, "Unknown C++ exception in strix_grammar_compile");
        return nullptr;
    }
}

STRIX_API void strix_grammar_free(strix_grammar_t* grammar) {
    delete grammar;
}

STRIX_API int32_t strix_grammar_vocab_size(const strix_grammar_t* grammar) {
    return (grammar && grammar->constraint) ? grammar->constraint->vocab_size() : 0;
}

STRIX_API int32_t strix_grammar_mask_words(const strix_grammar_t* grammar) {
    return (grammar && grammar->constraint) ? grammar->constraint->mask_words() : 0;
}

STRIX_API const char* strix_grammar_backend_name(const strix_grammar_t* grammar) {
    return (grammar && grammar->constraint) ? grammar->constraint->backend_name() : "none";
}

STRIX_API strix_grammar_state_t strix_grammar_initial_state(const strix_grammar_t* grammar) {
    return (grammar && grammar->constraint) ? grammar->constraint->initial_state() : STRIX_GRAMMAR_INVALID_STATE;
}

STRIX_API int32_t strix_grammar_is_dormant(const strix_grammar_t* grammar, strix_grammar_state_t state) {
    return (grammar && grammar->constraint && grammar->constraint->is_dormant(state)) ? 1 : 0;
}

STRIX_API int32_t strix_grammar_is_accepting(const strix_grammar_t* grammar, strix_grammar_state_t state) {
    return (grammar && grammar->constraint && grammar->constraint->is_accepting(state)) ? 1 : 0;
}

STRIX_API int32_t strix_grammar_next_mask(strix_grammar_t* grammar,
                                          strix_grammar_state_t state,
                                          uint32_t* out_mask_words,
                                          int32_t mask_word_count) {
    if (!grammar || !grammar->constraint) return STRIX_GRAMMAR_ERR_INVALID_ARG;
    return grammar->constraint->next_mask(state, out_mask_words, mask_word_count);
}

STRIX_API strix_grammar_state_t strix_grammar_advance(strix_grammar_t* grammar,
                                                      strix_grammar_state_t state,
                                                      int32_t token_id) {
    if (!grammar || !grammar->constraint) return STRIX_GRAMMAR_INVALID_STATE;
    return grammar->constraint->advance(state, token_id);
}

STRIX_API int32_t strix_grammar_apply_bitmask_f32(float* logits,
                                                  int32_t vocab_size,
                                                  const uint32_t* mask_words,
                                                  int32_t mask_word_count) {
    return strix::GrammarConstraint::apply_bitmask_f32(logits, vocab_size, mask_words, mask_word_count);
}

STRIX_API void strix_grammar_cache_stats(strix_grammar_cache_stats_t* out_stats) {
    if (!out_stats) return;
    *out_stats = strix::GrammarConstraint::cache_stats();
}

STRIX_API void strix_grammar_cache_set_capacity(uint32_t capacity) {
    strix::GrammarConstraint::cache_set_capacity(capacity);
}

STRIX_API void strix_grammar_cache_clear(void) {
    strix::GrammarConstraint::cache_clear();
}

} // extern "C"
