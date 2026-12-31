#include "dory2_runner.h"
#include "engine_internal.h"
#include "nemotron_h_runner.h"
#include "strix/dense_gqa_model.h"
#include "strix/gemma4_model.h"
#include "strix/gemma4_multimodal.h"
#include "strix/muse_glimmer_vision.h"
#include "strix/logprobs.h"
#include "strix/neuralese.h"
#include "strix/server_grammar_horizon.h"
#include "strix/strix_api.h"
#include "strix/strix_link.h"
#include "strix/suffix_decoder.h"
#include "strix/team_router.h"

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <winsock2.h>
#include <ws2tcpip.h>
#else
#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>
#endif

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <concepts>
#include <condition_variable>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <type_traits>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace {

#ifdef _WIN32
using SocketHandle = SOCKET;
constexpr SocketHandle kInvalidSocket = INVALID_SOCKET;
inline void close_socket(SocketHandle s) {
    if (s != INVALID_SOCKET) ::closesocket(s);
}
inline bool sock_last_err_eintr() {
    return ::WSAGetLastError() == WSAEINTR;
}
struct WsaGuard {
    bool ok = false;
    WsaGuard() {
        WSADATA wsa{};
        ok = (::WSAStartup(MAKEWORD(2, 2), &wsa) == 0);
    }
    ~WsaGuard() {
        if (ok) ::WSACleanup();
    }
};
#else
using SocketHandle = int;
constexpr SocketHandle kInvalidSocket = -1;
inline void close_socket(SocketHandle s) {
    if (s >= 0) ::close(s);
}
inline bool sock_last_err_eintr() {
    return errno == EINTR;
}
#endif

// ---------------------------------------------------------------------------
// C++20 capability concepts so the same strix_server.cpp builds cleanly with:
//   - Local Windows/Linux tree (HybridDrafterRouter, no Steering/Probe)
//   - .200 Linux tree (Rank-1 Steering + Hidden-State Probe, with or without HybridDrafterRouter)
// ---------------------------------------------------------------------------
template <typename Runner>
concept HasSteering = requires(Runner& r, const std::string& p, bool b, float f) {
    { r.load_steering_file(p) } -> std::convertible_to<int>;
    r.clear_steering();
    { r.steering_enabled() } -> std::convertible_to<bool>;
    r.set_steering_paused(b);
    r.set_steering_clamp(f);
    r.clear_prefix_cache();
};

template <typename Runner>
concept HasProbe = requires(Runner& r, const std::string& p, bool b) {
    r.set_probe_active(b);
    { r.dump_probe_hidden(p) } -> std::convertible_to<bool>;
};

template <typename Opts>
concept HasHybridOpts = requires(Opts& o, bool b, int32_t lc) {
    o.hybrid_router = b;
    o.drafter_long_ctx = lc;
};

template <typename Spec>
concept HasHybridSpec = requires(Spec& s, bool b, int32_t lc) {
    s.set_hybrid_router(b, lc);
    { s.hybrid_router_enabled() } -> std::convertible_to<bool>;
    { s.drafter_long_ctx() } -> std::convertible_to<int32_t>;
    s.hybrid_router().state_name();
};

template <typename Stats>
concept HasDflashBreakdownStats = requires(const Stats& st) {
    st.dflash_rounds;
    st.dflash_accepted;
    st.dflash_drafted;
    st.blk40_rounds;
    st.blk40_accepted;
    st.blk40_drafted;
};

template <typename Runner>
concept HasScratchFinalHidden = requires(Runner& r) {
    { r.scratch().final_hidden.host_ptr } -> std::convertible_to<const void*>;
    { r.config().d_model } -> std::convertible_to<int32_t>;
};

template <typename Runner>
concept HasPrefixSteerTag = requires(Runner& r, uint8_t tag) {
    r.set_prefix_steer_tag(tag);
    { r.prefix_steer_tag() } -> std::convertible_to<uint8_t>;
};

template <typename Runner>
void try_set_prefix_steer_tag(Runner& r, uint8_t tag) {
    if constexpr (HasPrefixSteerTag<Runner>) {
        r.set_prefix_steer_tag(tag);
    } else {
        (void)r;
        (void)tag;
    }
}

template <typename Runner>
int try_load_steering_file(Runner& r, const std::string& path) {
    if constexpr (HasSteering<Runner>) {
        const int n = r.load_steering_file(path);
        try_set_prefix_steer_tag(r, (n > 0 && r.steering_enabled()) ? 1u : 0u);
        return n;
    } else {
        (void)r;
        (void)path;
        return -1;
    }
}

template <typename Runner>
void try_clear_steering(Runner& r) {
    if constexpr (HasSteering<Runner>) {
        r.clear_steering();
        try_set_prefix_steer_tag(r, 0u);
    } else {
        (void)r;
    }
}

template <typename Runner>
bool try_steering_enabled(const Runner& r) {
    if constexpr (HasSteering<Runner>) {
        return r.steering_enabled();
    } else {
        (void)r;
        return false;
    }
}

template <typename Runner>
void try_set_steering_paused(Runner& r, bool paused) {
    if constexpr (HasSteering<Runner>) {
        r.set_steering_paused(paused);
    } else {
        (void)r;
        (void)paused;
    }
}

template <typename Runner>
void try_set_steering_clamp(Runner& r, float clamp_frac) {
    if constexpr (HasSteering<Runner>) {
        r.set_steering_clamp(clamp_frac);
    } else {
        (void)r;
        (void)clamp_frac;
    }
}

template <typename Runner>
void try_update_thinking_steering(Runner& r, bool steer_thinking_only, bool& prev_paused, bool want_pause) {
    if constexpr (HasSteering<Runner>) {
        if (!r.steering_enabled()) {
            try_set_prefix_steer_tag(r, 0u);
            return;
        }
        if (steer_thinking_only) {
            prev_paused = want_pause;
            r.set_steering_paused(want_pause);
            try_set_prefix_steer_tag(r, want_pause ? 0u : 1u);
        } else {
            prev_paused = false;
            r.set_steering_paused(false);
            try_set_prefix_steer_tag(r, 1u);
        }
    } else {
        (void)r;
        (void)steer_thinking_only;
        (void)prev_paused;
        (void)want_pause;
    }
}

template <typename Opts>
concept HasPrefixRamOpt = requires(Opts& o, int32_t mb) {
    o.prefix_cache_ram_mb = mb;
};

template <typename Opts>
concept HasEngramDirectOpt = requires(Opts& o, int32_t v) {
    o.engram_direct = v;
};

template <typename Opts>
void try_set_opt_engram_direct(Opts& o, int32_t v) {
    if constexpr (HasEngramDirectOpt<Opts>) {
        o.engram_direct = v;
    } else {
        (void)o;
        (void)v;
    }
}

template <typename Opts>
concept HasCacheDiskOpts = requires(Opts& o, std::string d, int32_t gb) {
    o.cache_disk_dir    = d;
    o.cache_disk_max_gb = gb;
};

template <typename Opts>
void try_set_opt_drafter_long_ctx(Opts& o, int32_t v) {
    if constexpr (HasHybridOpts<Opts>) {
        o.drafter_long_ctx = v;
    } else {
        (void)o;
        (void)v;
    }
}

template <typename Opts>
void try_set_opt_prefix_ram_mb(Opts& o, int32_t mb) {
    if constexpr (HasPrefixRamOpt<Opts>) {
        o.prefix_cache_ram_mb = mb;
    } else {
        (void)o;
        (void)mb;
    }
}

template <typename Opts>
void try_set_opt_cache_disk_dir(Opts& o, const std::string& dir) {
    if constexpr (HasCacheDiskOpts<Opts>) {
        o.cache_disk_dir = dir;
    } else {
        (void)o;
        (void)dir;
    }
}

template <typename Opts>
void try_set_opt_cache_disk_gb(Opts& o, int32_t gb) {
    if constexpr (HasCacheDiskOpts<Opts>) {
        o.cache_disk_max_gb = gb;
    } else {
        (void)o;
        (void)gb;
    }
}

template <typename Opts, typename Spec>
void try_configure_hybrid_router(Opts& opts, Spec& spec, int hybrid_router_flag, bool both_drafters) {
    if constexpr (HasHybridOpts<Opts> && HasHybridSpec<Spec>) {
        opts.hybrid_router = (hybrid_router_flag >= 0) ? (hybrid_router_flag != 0) : both_drafters;
        spec.set_hybrid_router(opts.hybrid_router, opts.drafter_long_ctx);
    } else {
        (void)opts;
        (void)spec;
        (void)hybrid_router_flag;
        (void)both_drafters;
    }
}

template <typename Spec>
std::string format_hybrid_banner(const Spec& spec) {
    if constexpr (HasHybridSpec<Spec>) {
        return std::string(", HybridRouter=")
             + (spec.hybrid_router_enabled() ? "ON" : "OFF")
             + "(long_ctx=" + std::to_string(spec.drafter_long_ctx()) + ")";
    } else {
        (void)spec;
        return "";
    }
}

inline std::string format_expert_cache_log_suffix(const strix::ExpertMemoryManager* emgr) {
    if (!emgr || !emgr->is_initialized()) return "";
    const auto t = emgr->telemetry();
    const uint64_t total = t.tier0_hits + t.tier0_misses;
    char buf[160];
    std::snprintf(buf, sizeof(buf),
                  " exp_hit=%.1f%%(%llu/%llu,ev=%llu,slabs=%u/%u)",
                  100.0 * t.hit_rate(),
                  static_cast<unsigned long long>(t.tier0_hits),
                  static_cast<unsigned long long>(total),
                  static_cast<unsigned long long>(t.evictions),
                  emgr->tier0_resident_count(),
                  emgr->tier0_capacity());
    return std::string(buf);
}

template <typename Spec>
void log_local_req_stats(uint64_t                          req_seq,
                         const strix_metrics_t&            metrics,
                         int32_t                           cache_n,
                         const Spec&                       spec,
                         const std::string&                finish_reason,
                         const std::string&                member_id,
                         const strix::ExpertMemoryManager* emgr = nullptr) {
    const auto& st = spec.stats();
    const double cache_pct = (metrics.prompt_tokens > 0)
        ? (100.0 * static_cast<double>(cache_n) / static_cast<double>(metrics.prompt_tokens))
        : 0.0;
    const std::string tag = member_id.empty() ? "" : (" [" + member_id + "]");
    const std::string exp_sfx = format_expert_cache_log_suffix(emgr);
    if constexpr (HasDflashBreakdownStats<std::decay_t<decltype(st)>> && HasHybridSpec<Spec>) {
        std::printf("[strix-serve]%s req#%llu prompt=%d cache=%d (%.1f%%) pp=%.1f t/s gen=%d tg=%.1f t/s ttft=%.0fms lookup=%lld(%lld/%lld) mtp=%lld(%lld/%lld) df=%lld(%lld/%lld) blk40=%lld(%lld/%lld) router=%s%s finish=%s\n",
                    tag.c_str(),
                    static_cast<unsigned long long>(req_seq),
                    metrics.prompt_tokens, cache_n, cache_pct,
                    metrics.prefill_tok_per_sec,
                    metrics.generated_tokens, metrics.decode_tok_per_sec,
                    metrics.prefill_ms,
                    static_cast<long long>(st.lookup_rounds), static_cast<long long>(st.lookup_accepted), static_cast<long long>(st.lookup_drafted),
                    static_cast<long long>(st.mtp_rounds), static_cast<long long>(st.mtp_accepted), static_cast<long long>(st.mtp_drafted),
                    static_cast<long long>(st.dflash_rounds), static_cast<long long>(st.dflash_accepted), static_cast<long long>(st.dflash_drafted),
                    static_cast<long long>(st.blk40_rounds), static_cast<long long>(st.blk40_accepted), static_cast<long long>(st.blk40_drafted),
                    spec.hybrid_router().state_name(),
                    exp_sfx.c_str(),
                    finish_reason.c_str());
    } else {
        std::printf("[strix-serve]%s req#%llu prompt=%d cache=%d (%.1f%%) pp=%.1f t/s gen=%d tg=%.1f t/s ttft=%.0fms lookup=%lld(%lld/%lld) mtp=%lld(%lld/%lld)%s finish=%s\n",
                    tag.c_str(),
                    static_cast<unsigned long long>(req_seq),
                    metrics.prompt_tokens, cache_n, cache_pct,
                    metrics.prefill_tok_per_sec,
                    metrics.generated_tokens, metrics.decode_tok_per_sec,
                    metrics.prefill_ms,
                    static_cast<long long>(st.lookup_rounds), static_cast<long long>(st.lookup_accepted), static_cast<long long>(st.lookup_drafted),
                    static_cast<long long>(st.mtp_rounds), static_cast<long long>(st.mtp_accepted), static_cast<long long>(st.mtp_drafted),
                    exp_sfx.c_str(),
                    finish_reason.c_str());
    }
    std::fflush(stdout);
}

std::atomic<bool>     g_running{true};
std::atomic<uint64_t> g_req_seq{0};
void on_sigint(int) { g_running = false; }

static bool constant_time_equals(const std::string& a, const std::string& b) {
    const size_t max_len = std::max(a.size(), b.size());
    unsigned char diff = (a.size() != b.size()) ? 1u : 0u;
    for (size_t i = 0; i < max_len; ++i) {
        const unsigned char ca = (i < a.size()) ? static_cast<unsigned char>(a[i]) : 0u;
        const unsigned char cb = (i < b.size()) ? static_cast<unsigned char>(b[i]) : 0u;
        diff |= static_cast<unsigned char>(ca ^ cb);
    }
    return diff == 0u;
}

static bool is_loopback_origin(const std::string& origin) {
    std::string rest;
    if (origin.rfind("http://", 0) == 0) rest = origin.substr(7);
    else if (origin.rfind("https://", 0) == 0) rest = origin.substr(8);
    else return false;

    std::string host;
    if (!rest.empty() && rest.front() == '[') {
        const size_t close = rest.find(']');
        if (close == std::string::npos) return false;
        host = rest.substr(0, close + 1);
        const std::string tail = rest.substr(close + 1);
        if (!tail.empty() && tail.front() != ':') return false;
        if (!tail.empty()) {
            for (size_t i = 1; i < tail.size(); ++i) {
                if (!std::isdigit(static_cast<unsigned char>(tail[i]))) return false;
            }
        }
        return host == "[::1]";
    }
    const size_t colon = rest.find(':');
    host = (colon == std::string::npos) ? rest : rest.substr(0, colon);
    if (colon != std::string::npos) {
        const std::string port_str = rest.substr(colon + 1);
        if (port_str.empty()) return false;
        for (char c : port_str) {
            if (!std::isdigit(static_cast<unsigned char>(c))) return false;
        }
    }
    std::string host_lc = host;
    std::transform(host_lc.begin(), host_lc.end(), host_lc.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return host_lc == "localhost" || host_lc == "127.0.0.1";
}

static std::string resolve_allowed_cors_origin(
    const std::string& origin,
    const std::vector<std::string>& explicit_origins) {
    if (origin.empty()) return "";
    if (!explicit_origins.empty()) {
        for (const auto& allowed : explicit_origins) {
            if (allowed == origin) return origin;
        }
        return "";
    }
    return is_loopback_origin(origin) ? origin : "";
}

static std::string format_cors_headers_http(const std::string& allowed_origin) {
    if (allowed_origin.empty()) return "";
    return "Access-Control-Allow-Origin: " + allowed_origin + "\r\n"
           "Vary: Origin\r\n"
           "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
           "Access-Control-Allow-Headers: Content-Type, Authorization, X-API-Key, X-Requested-With, X-Agent-Id\r\n"
           "Access-Control-Expose-Headers: X-Strix-Member\r\n";
}

static bool is_path_within_dir(const std::string& allowed_dir, const std::string& target_path) {
    if (allowed_dir.empty() || target_path.empty()) return false;
    std::error_code ec;
    const auto base = std::filesystem::weakly_canonical(std::filesystem::path(allowed_dir), ec);
    if (ec) return false;
    const auto target = std::filesystem::weakly_canonical(std::filesystem::path(target_path), ec);
    if (ec) return false;

    auto bi = base.begin();
    auto ti = target.begin();
    for (; bi != base.end(); ++bi, ++ti) {
        if (ti == target.end()) return false;
#ifdef _WIN32
        std::string bs = bi->string();
        std::string ts = ti->string();
        std::transform(bs.begin(), bs.end(), bs.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
        std::transform(ts.begin(), ts.end(), ts.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
        if (bs != ts) return false;
#else
        if (*bi != *ti) return false;
#endif
    }
    return true;
}

static void set_socket_timeout_sec(SocketHandle fd, int optname, int seconds) {
#ifdef _WIN32
    DWORD ms = static_cast<DWORD>(std::max(1, seconds) * 1000);
    ::setsockopt(fd, SOL_SOCKET, optname, reinterpret_cast<const char*>(&ms), sizeof(ms));
#else
    struct timeval tv{};
    tv.tv_sec = std::max(1, seconds);
    tv.tv_usec = 0;
    ::setsockopt(fd, SOL_SOCKET, optname, &tv, sizeof(tv));
#endif
}

using strix::team::find_matching_delim;
using strix::team::find_top_level_value;
using strix::team::get_json_bool;
using strix::team::get_json_num;
using strix::team::get_json_str;
using strix::team::json_escape;
using strix::team::parse_json_string;
using strix::team::skip_json_value;

std::string trim_ws(const std::string& s) {
    size_t a = 0;
    while (a < s.size() && std::isspace(static_cast<unsigned char>(s[a]))) ++a;
    size_t b = s.size();
    while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1]))) --b;
    return s.substr(a, b - a);
}

// Parse all top-level key -> raw JSON value pairs of a JSON object `{ ... }` preserving order.
std::vector<std::pair<std::string, std::string>> parse_top_level_kv(const std::string& obj) {
    std::vector<std::pair<std::string, std::string>> out;
    size_t i = 0;
    while (i < obj.size() && std::isspace(static_cast<unsigned char>(obj[i]))) ++i;
    if (i >= obj.size() || obj[i] != '{') return out;
    ++i;
    while (i < obj.size()) {
        while (i < obj.size() && (std::isspace(static_cast<unsigned char>(obj[i])) || obj[i] == ',')) ++i;
        if (i >= obj.size() || obj[i] == '}') break;
        if (obj[i] != '\"') break;
        std::string key = parse_json_string(obj, i);
        while (i < obj.size() && std::isspace(static_cast<unsigned char>(obj[i]))) ++i;
        if (i >= obj.size() || obj[i] != ':') break;
        ++i;
        while (i < obj.size() && std::isspace(static_cast<unsigned char>(obj[i]))) ++i;
        size_t v_start = i;
        size_t v_end   = skip_json_value(obj, v_start);
        out.emplace_back(std::move(key), obj.substr(v_start, v_end - v_start));
        i = v_end;
    }
    return out;
}

// Compact a JSON snippet to single-line (removes whitespace outside strings).
std::string compact_json(const std::string& s) {
    std::string out;
    out.reserve(s.size());
    bool in_str = false;
    for (size_t i = 0; i < s.size(); ++i) {
        char c = s[i];
        if (in_str) {
            out.push_back(c);
            if (c == '\\' && i + 1 < s.size()) {
                out.push_back(s[++i]);
            } else if (c == '\"') {
                in_str = false;
            }
        } else {
            if (c == '\"') {
                in_str = true;
                out.push_back(c);
            } else if (!std::isspace(static_cast<unsigned char>(c))) {
                out.push_back(c);
            }
        }
    }
    return out;
}

// Parse OpenAI content field + optional multimodal image/audio parts (32 MiB decoded cap).
constexpr size_t kMaxDecodedMediaBytes = 32ULL * 1024ULL * 1024ULL;

struct MediaPayload {
    enum class Kind { ImagePatches, ImageRgb, AudioMel, AudioWav };
    Kind               kind = Kind::ImagePatches;
    int32_t            dim0 = 0; // grid_h (patches), width (rgb), num_frames (mel), sample_rate (wav)
    int32_t            dim1 = 0; // grid_w (patches), height (rgb), mel_bins (mel), 0 (wav)
    std::vector<float> data;
};

bool base64_decode_bounded(const std::string& in, size_t max_bytes, std::vector<uint8_t>& out) {
    out.clear();
    static constexpr int8_t kLut[256] = {
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,62,-1,-1,-1,63,52,53,54,55,56,57,58,59,60,61,-1,-1,-1,-2,-1,-1,
        -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,-1,-1,-1,-1,-1,
        -1,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,41,42,43,44,45,46,47,48,49,50,51,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
    };
    out.reserve(std::min<size_t>(max_bytes, (in.size() / 4u) * 3u + 3u));
    uint32_t acc = 0;
    int bits = 0;
    for (unsigned char ch : in) {
        if (ch == ' ' || ch == '\t' || ch == '\r' || ch == '\n') continue;
        const int8_t v = kLut[ch];
        if (v == -2) break; // '=' padding
        if (v < 0) return false;
        acc = (acc << 6) | static_cast<uint32_t>(v);
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            if (out.size() >= max_bytes) return false;
            out.push_back(static_cast<uint8_t>((acc >> bits) & 0xFFu));
        }
    }
    return true;
}

bool decode_ppm_p6(const std::vector<uint8_t>& bytes, MediaPayload& out) {
    if (bytes.size() < 11 || bytes[0] != 'P' || bytes[1] != '6') return false;
    size_t i = 2;
    auto read_int = [&](int32_t& dst) -> bool {
        while (i < bytes.size()) {
            const unsigned char c = bytes[i];
            if (c == '#') {
                while (i < bytes.size() && bytes[i] != '\n') ++i;
            } else if (c == ' ' || c == '\t' || c == '\r' || c == '\n') {
                ++i;
            } else break;
        }
        if (i >= bytes.size() || bytes[i] < '0' || bytes[i] > '9') return false;
        uint64_t val = 0;
        while (i < bytes.size() && bytes[i] >= '0' && bytes[i] <= '9') {
            val = val * 10u + static_cast<uint64_t>(bytes[i] - '0');
            if (val > 8192u) return false;
            ++i;
        }
        dst = static_cast<int32_t>(val);
        return true;
    };
    int32_t w = 0, h = 0, maxv = 0;
    if (!read_int(w) || !read_int(h) || !read_int(maxv) || w <= 0 || h <= 0 || maxv <= 0 || maxv > 255) return false;
    if (i >= bytes.size() || !std::isspace(bytes[i])) return false;
    ++i;
    const size_t px_bytes = static_cast<size_t>(w) * static_cast<size_t>(h) * 3u;
    if (bytes.size() - i < px_bytes) return false;
    out.kind = MediaPayload::Kind::ImageRgb;
    out.dim0 = w;
    out.dim1 = h;
    out.data.resize(px_bytes);
    const float inv = 1.0f / static_cast<float>(maxv);
    for (size_t k = 0; k < px_bytes; ++k) out.data[k] = static_cast<float>(bytes[i + k]) * inv;
    return true;
}

bool decode_bmp_uncompressed(const std::vector<uint8_t>& bytes, MediaPayload& out) {
    if (bytes.size() < 54 || bytes[0] != 'B' || bytes[1] != 'M') return false;
    auto u16 = [&](size_t off) -> uint16_t { return static_cast<uint16_t>(bytes[off] | (bytes[off + 1] << 8)); };
    auto u32 = [&](size_t off) -> uint32_t {
        return static_cast<uint32_t>(bytes[off]) |
               (static_cast<uint32_t>(bytes[off + 1]) << 8) |
               (static_cast<uint32_t>(bytes[off + 2]) << 16) |
               (static_cast<uint32_t>(bytes[off + 3]) << 24);
    };
    const uint32_t data_off = u32(10);
    const uint32_t hdr_size = u32(14);
    if (hdr_size < 40 || data_off >= bytes.size()) return false;
    const int32_t w = static_cast<int32_t>(u32(18));
    const int32_t raw_h = static_cast<int32_t>(u32(22));
    const bool top_down = (raw_h < 0);
    const int32_t h = top_down ? -raw_h : raw_h;
    const uint16_t bpp = u16(28);
    const uint32_t comp = u32(30);
    if (w <= 0 || h <= 0 || w > 8192 || h > 8192 || (bpp != 24 && bpp != 32) || comp != 0) return false;
    const size_t stride = ((static_cast<size_t>(w) * static_cast<size_t>(bpp) + 31u) / 32u) * 4u;
    if (static_cast<size_t>(data_off) + stride * static_cast<size_t>(h) > bytes.size()) return false;
    out.kind = MediaPayload::Kind::ImageRgb;
    out.dim0 = w;
    out.dim1 = h;
    out.data.resize(static_cast<size_t>(w) * static_cast<size_t>(h) * 3u);
    const size_t px_step = static_cast<size_t>(bpp / 8u);
    constexpr float kInv255 = 1.0f / 255.0f;
    for (int32_t y = 0; y < h; ++y) {
        const int32_t src_y = top_down ? y : (h - 1 - y);
        const uint8_t* row = bytes.data() + data_off + static_cast<size_t>(src_y) * stride;
        for (int32_t x = 0; x < w; ++x) {
            const uint8_t* px = row + static_cast<size_t>(x) * px_step;
            const size_t dst = (static_cast<size_t>(y) * static_cast<size_t>(w) + static_cast<size_t>(x)) * 3u;
            out.data[dst + 0] = static_cast<float>(px[2]) * kInv255; // R
            out.data[dst + 1] = static_cast<float>(px[1]) * kInv255; // G
            out.data[dst + 2] = static_cast<float>(px[0]) * kInv255; // B
        }
    }
    return true;
}

bool decode_wav_pcm16(const std::vector<uint8_t>& bytes, MediaPayload& out) {
    if (bytes.size() < 44 || std::memcmp(bytes.data(), "RIFF", 4) != 0 || std::memcmp(bytes.data() + 8, "WAVE", 4) != 0) {
        return false;
    }
    auto u16 = [&](size_t off) -> uint16_t { return static_cast<uint16_t>(bytes[off] | (bytes[off + 1] << 8)); };
    auto u32 = [&](size_t off) -> uint32_t {
        return static_cast<uint32_t>(bytes[off]) |
               (static_cast<uint32_t>(bytes[off + 1]) << 8) |
               (static_cast<uint32_t>(bytes[off + 2]) << 16) |
               (static_cast<uint32_t>(bytes[off + 3]) << 24);
    };
    uint16_t audio_fmt = 0, channels = 0, bps = 0;
    uint32_t sample_rate = 0;
    size_t data_off = 0, data_sz = 0;
    size_t pos = 12;
    while (pos + 8 <= bytes.size()) {
        const uint32_t sz = u32(pos + 4);
        const size_t next = pos + 8 + static_cast<size_t>(sz) + (sz & 1u);
        if (pos + 8 + sz > bytes.size()) break;
        if (std::memcmp(bytes.data() + pos, "fmt ", 4) == 0 && sz >= 16) {
            audio_fmt   = u16(pos + 8);
            channels    = u16(pos + 10);
            sample_rate = u32(pos + 12);
            bps         = u16(pos + 22);
        } else if (std::memcmp(bytes.data() + pos, "data", 4) == 0) {
            data_off = pos + 8;
            data_sz  = sz;
        }
        pos = next;
    }
    if (audio_fmt != 1 || channels == 0 || bps != 16 || sample_rate == 0 || data_sz < 2u * channels) return false;
    const size_t n_frames = data_sz / (2u * static_cast<size_t>(channels));
    out.kind = MediaPayload::Kind::AudioWav;
    out.dim0 = static_cast<int32_t>(sample_rate);
    out.dim1 = 0;
    out.data.resize(n_frames);
    const float inv = 1.0f / (32768.0f * static_cast<float>(channels));
    for (size_t i = 0; i < n_frames; ++i) {
        float acc = 0.0f;
        for (uint16_t c = 0; c < channels; ++c) {
            const size_t o = data_off + (i * channels + c) * 2u;
            const int16_t s = static_cast<int16_t>(bytes[o] | (bytes[o + 1] << 8));
            acc += static_cast<float>(s);
        }
        out.data[i] = acc * inv;
    }
    return true;
}

bool parse_float_array_json(const std::string& arr_raw, std::vector<float>& out);

bool parse_media_part(const std::string& part, std::vector<MediaPayload>& out_media, std::string& err) {
    const std::string ptype = get_json_str(part, "type");
    if (ptype == "image_url") {
        std::string img_obj;
        if (!find_top_level_value(part, "image_url", img_obj) || img_obj.empty()) {
            err = "image_url part missing object";
            return false;
        }
        const std::string url = (img_obj[0] == '{') ? get_json_str(img_obj, "url") : "";
        const size_t comma = url.find(',');
        if (url.compare(0, 5, "data:") != 0 || comma == std::string::npos) {
            err = "Only base64 data: URLs are supported for image_url (ppm, bmp, or x-strix-f32)";
            return false;
        }
        const std::string meta = url.substr(5, comma - 5);
        const std::string b64  = url.substr(comma + 1);
        std::vector<uint8_t> raw;
        if (!base64_decode_bounded(b64, kMaxDecodedMediaBytes, raw)) {
            err = "Invalid or oversized base64 image payload (32 MiB limit)";
            return false;
        }
        MediaPayload mp;
        if (meta.find("image/x-strix-f32") != std::string::npos) {
            const size_t gp = meta.find("grid=");
            int32_t gh = 0, gw = 0;
            if (gp != std::string::npos) {
                const size_t xp = meta.find('x', gp + 5);
                if (xp != std::string::npos) {
                    gh = std::atoi(meta.c_str() + gp + 5);
                    gw = std::atoi(meta.c_str() + xp + 1);
                }
            }
            if (gh <= 0 || gw <= 0 || (raw.size() % sizeof(float)) != 0) {
                err = "Invalid grid=HxW or byte length for image/x-strix-f32";
                return false;
            }
            mp.kind = MediaPayload::Kind::ImagePatches;
            mp.dim0 = gh;
            mp.dim1 = gw;
            mp.data.resize(raw.size() / sizeof(float));
            std::memcpy(mp.data.data(), raw.data(), raw.size());
        } else if (meta.find("image/ppm") != std::string::npos || (raw.size() >= 2 && raw[0] == 'P' && raw[1] == '6')) {
            if (!decode_ppm_p6(raw, mp)) {
                err = "Failed to decode binary P6 PPM image";
                return false;
            }
        } else if (meta.find("image/bmp") != std::string::npos || (raw.size() >= 2 && raw[0] == 'B' && raw[1] == 'M')) {
            if (!decode_bmp_uncompressed(raw, mp)) {
                err = "Failed to decode uncompressed 24/32-bit BMP image";
                return false;
            }
        } else {
            err = "Unsupported image MIME type (use image/ppm, image/bmp, or image/x-strix-f32;grid=HxW)";
            return false;
        }
        out_media.push_back(std::move(mp));
        return true;
    }
    if (ptype == "image_patches") {
        const int32_t gh = static_cast<int32_t>(get_json_num(part, "grid_h", 0.0));
        const int32_t gw = static_cast<int32_t>(get_json_num(part, "grid_w", 0.0));
        if (gh <= 0 || gw <= 0) {
            err = "image_patches requires positive grid_h and grid_w";
            return false;
        }
        MediaPayload mp;
        mp.kind = MediaPayload::Kind::ImagePatches;
        mp.dim0 = gh;
        mp.dim1 = gw;
        const std::string b64 = get_json_str(part, "data");
        if (!b64.empty()) {
            std::vector<uint8_t> raw;
            if (!base64_decode_bounded(b64, kMaxDecodedMediaBytes, raw) || (raw.size() % sizeof(float)) != 0) {
                err = "Invalid or oversized base64 image_patches data";
                return false;
            }
            mp.data.resize(raw.size() / sizeof(float));
            std::memcpy(mp.data.data(), raw.data(), raw.size());
        } else {
            std::string arr_raw;
            if (!find_top_level_value(part, "patches", arr_raw) || !parse_float_array_json(arr_raw, mp.data)) {
                err = "image_patches requires base64 'data' or float array 'patches'";
                return false;
            }
        }
        out_media.push_back(std::move(mp));
        return true;
    }
    if (ptype == "input_audio") {
        std::string aud_obj;
        if (!find_top_level_value(part, "input_audio", aud_obj) || aud_obj.empty() || aud_obj[0] != '{') {
            err = "input_audio part missing object";
            return false;
        }
        const std::string b64 = get_json_str(aud_obj, "data");
        const std::string fmt = get_json_str(aud_obj, "format");
        std::vector<uint8_t> raw;
        if (b64.empty() || !base64_decode_bounded(b64, kMaxDecodedMediaBytes, raw)) {
            err = "Invalid or oversized base64 input_audio data (32 MiB limit)";
            return false;
        }
        MediaPayload mp;
        if (fmt == "wav") {
            if (!decode_wav_pcm16(raw, mp)) {
                err = "Failed to decode 16-bit PCM WAV input_audio";
                return false;
            }
        } else if (fmt == "f32_mel" || fmt.empty()) {
            const int32_t nf = static_cast<int32_t>(get_json_num(aud_obj, "num_frames", 0.0));
            const int32_t mb = static_cast<int32_t>(get_json_num(aud_obj, "mel_bins", 0.0));
            if (nf <= 0 || mb <= 0 || (raw.size() % sizeof(float)) != 0 ||
                raw.size() / sizeof(float) != static_cast<size_t>(nf) * static_cast<size_t>(mb)) {
                err = "input_audio f32_mel requires matching num_frames, mel_bins, and float32 byte length";
                return false;
            }
            mp.kind = MediaPayload::Kind::AudioMel;
            mp.dim0 = nf;
            mp.dim1 = mb;
            mp.data.resize(raw.size() / sizeof(float));
            std::memcpy(mp.data.data(), raw.data(), raw.size());
        } else {
            err = "Unsupported input_audio format (expected 'wav' or 'f32_mel')";
            return false;
        }
        out_media.push_back(std::move(mp));
        return true;
    }
    return true;
}

std::string parse_message_content_rich(const std::string& msg_obj,
                                       std::vector<MediaPayload>& out_media,
                                       std::string& media_err) {
    std::string raw;
    if (!find_top_level_value(msg_obj, "content", raw) || raw.empty() || raw == "null") return "";
    if (raw[0] == '\"') {
        size_t p = 0;
        return parse_json_string(raw, p);
    }
    if (raw[0] == '[') {
        std::string out;
        size_t i = 1;
        while (i < raw.size()) {
            while (i < raw.size() && (std::isspace(static_cast<unsigned char>(raw[i])) || raw[i] == ',')) ++i;
            if (i >= raw.size() || raw[i] == ']') break;
            if (raw[i] == '\"') {
                out += parse_json_string(raw, i);
            } else if (raw[i] == '{') {
                size_t e = find_matching_delim(raw, i, '{', '}');
                if (e == std::string::npos) break;
                std::string part = raw.substr(i, e - i + 1);
                if (get_json_str(part, "type") == "text") {
                    out += get_json_str(part, "text");
                } else if (media_err.empty()) {
                    std::string perr;
                    if (!parse_media_part(part, out_media, perr)) {
                        media_err = std::move(perr);
                    }
                }
                i = e + 1;
            } else {
                i = skip_json_value(raw, i);
            }
        }
        return out;
    }
    return raw;
}

struct ParsedToolCall {
    std::string id;
    std::string name;
    std::string arguments;
};

struct RichMessage {
    std::string role;
    std::string content;
    std::string reasoning;
    std::string tool_call_id;
    std::vector<ParsedToolCall> tool_calls;
    std::vector<MediaPayload> media;
};

std::vector<RichMessage> parse_messages_rich(const std::string& body, std::string* out_media_err = nullptr) {
    std::vector<RichMessage> msgs;
    std::string arr;
    if (!find_top_level_value(body, "messages", arr) || arr.empty() || arr[0] != '[') return msgs;

    std::string media_err;
    size_t cur = 1;
    while (cur < arr.size()) {
        while (cur < arr.size() && (std::isspace(static_cast<unsigned char>(arr[cur])) || arr[cur] == ',')) ++cur;
        if (cur >= arr.size() || arr[cur] == ']') break;
        if (arr[cur] != '{') { cur = skip_json_value(arr, cur); continue; }
        size_t o1 = find_matching_delim(arr, cur, '{', '}');
        if (o1 == std::string::npos) break;
        std::string item = arr.substr(cur, o1 - cur + 1);
        cur = o1 + 1;

        RichMessage m;
        m.role         = get_json_str(item, "role");
        m.content      = parse_message_content_rich(item, m.media, media_err);
        m.reasoning    = get_json_str(item, "reasoning_content");
        if (m.reasoning.empty()) m.reasoning = get_json_str(item, "reasoning");
        m.tool_call_id = get_json_str(item, "tool_call_id");

        std::string tc_arr;
        if (m.role == "assistant" && find_top_level_value(item, "tool_calls", tc_arr) && !tc_arr.empty() && tc_arr[0] == '[') {
            size_t tc_cur = 1;
            while (tc_cur < tc_arr.size()) {
                while (tc_cur < tc_arr.size() && (std::isspace(static_cast<unsigned char>(tc_arr[tc_cur])) || tc_arr[tc_cur] == ',')) ++tc_cur;
                if (tc_cur >= tc_arr.size() || tc_arr[tc_cur] == ']') break;
                if (tc_arr[tc_cur] != '{') { tc_cur = skip_json_value(tc_arr, tc_cur); continue; }
                size_t f1 = find_matching_delim(tc_arr, tc_cur, '{', '}');
                if (f1 == std::string::npos) break;
                std::string tc_obj = tc_arr.substr(tc_cur, f1 - tc_cur + 1);
                tc_cur = f1 + 1;

                ParsedToolCall tc;
                tc.id = get_json_str(tc_obj, "id");
                std::string fn_raw;
                std::string fn_obj = tc_obj;
                if (find_top_level_value(tc_obj, "function", fn_raw) && !fn_raw.empty() && fn_raw[0] == '{') {
                    fn_obj = fn_raw;
                }
                tc.name = get_json_str(fn_obj, "name");
                std::string args_raw;
                if (find_top_level_value(fn_obj, "arguments", args_raw) && !args_raw.empty()) {
                    if (args_raw[0] == '\"') {
                        size_t p = 0;
                        tc.arguments = parse_json_string(args_raw, p);
                    } else if (args_raw[0] == '{') {
                        tc.arguments = args_raw;
                    }
                }
                if (tc.arguments.empty()) tc.arguments = "{}";
                if (!tc.name.empty()) m.tool_calls.push_back(std::move(tc));
            }
        }
        if (!m.role.empty()) msgs.push_back(std::move(m));
    }
    if (out_media_err && !media_err.empty()) {
        *out_media_err = std::move(media_err);
    }
    return msgs;
}

using ToolSchemaMap = std::unordered_map<std::string, std::unordered_map<std::string, std::string>>;

struct ParsedTools {
    std::vector<std::string> compact_defs;
    ToolSchemaMap            param_types;
};

ParsedTools parse_tools(const std::string& body) {
    ParsedTools pt;
    std::string arr;
    if (!find_top_level_value(body, "tools", arr) || arr.empty() || arr[0] != '[') return pt;

    size_t cur = 1;
    while (cur < arr.size()) {
        while (cur < arr.size() && (std::isspace(static_cast<unsigned char>(arr[cur])) || arr[cur] == ',')) ++cur;
        if (cur >= arr.size() || arr[cur] == ']') break;
        if (arr[cur] != '{') { cur = skip_json_value(arr, cur); continue; }
        size_t o1 = find_matching_delim(arr, cur, '{', '}');
        if (o1 == std::string::npos) break;
        std::string tool_obj = arr.substr(cur, o1 - cur + 1);
        cur = o1 + 1;

        std::string fn_raw;
        std::string fn_obj = tool_obj;
        if (find_top_level_value(tool_obj, "function", fn_raw) && !fn_raw.empty() && fn_raw[0] == '{') {
            fn_obj = fn_raw;
            if (get_json_str(tool_obj, "type") == "function") {
                pt.compact_defs.push_back(compact_json(tool_obj));
            } else {
                pt.compact_defs.push_back("{\"type\":\"function\",\"function\":" + compact_json(fn_raw) + "}");
            }
        } else {
            pt.compact_defs.push_back("{\"type\":\"function\",\"function\":" + compact_json(tool_obj) + "}");
        }

        std::string fn_name = get_json_str(fn_obj, "name");
        std::string params_raw, props_raw;
        if (!fn_name.empty() &&
            find_top_level_value(fn_obj, "parameters", params_raw) &&
            find_top_level_value(params_raw, "properties", props_raw)) {
            for (const auto& [pname, pdef] : parse_top_level_kv(props_raw)) {
                std::string ptype = get_json_str(pdef, "type");
                if (!ptype.empty()) {
                    pt.param_types[fn_name][pname] = ptype;
                }
            }
        }
    }
    return pt;
}

std::string render_qwen4_tool_calls_xml(const std::vector<ParsedToolCall>& calls) {
    std::ostringstream oss;
    for (const auto& tc : calls) {
        oss << "<tool_call>\n<function=" << tc.name << ">\n";
        for (const auto& [k, v_raw] : parse_top_level_kv(tc.arguments)) {
            oss << "<parameter=" << k << ">\n";
            if (!v_raw.empty() && v_raw[0] == '\"') {
                size_t p = 0;
                oss << parse_json_string(v_raw, p);
            } else {
                oss << v_raw;
            }
            oss << "\n</parameter>\n";
        }
        oss << "</function>\n</tool_call>";
    }
    return oss.str();
}

std::string format_qwen4_chat_prompt(const std::vector<RichMessage>& raw_msgs,
                                     const ParsedTools&              tools,
                                     const std::string&              effort,
                                     bool                            add_generation_prompt = true) {
    std::ostringstream oss;
    oss << "<|im_start|>system\nReasoning effort is set to " << effort << ".";
    if (!tools.compact_defs.empty()) {
        oss << "\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
            << "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n";
        for (const auto& td : tools.compact_defs) {
            oss << td << "\n";
        }
        oss << "</tools>\n\nIf you choose to call a function, use exactly this format:\n"
            << "<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n"
            << "{parameter-value}\n</parameter>\n</function>\n</tool_call>";
    }
    oss << "<|im_end|>\n";

    std::vector<RichMessage> ordered;
    ordered.reserve(raw_msgs.size());
    std::vector<std::string> last_call_ids;
    std::vector<std::pair<int, RichMessage>> pending_tools;
    bool unresolved = false;

    auto flush_pending = [&]() {
        if (pending_tools.empty()) return;
        if (!unresolved) {
            std::stable_sort(pending_tools.begin(), pending_tools.end(),
                             [](const auto& a, const auto& b) { return a.first < b.first; });
        }
        for (auto& item : pending_tools) {
            ordered.push_back(std::move(item.second));
        }
        pending_tools.clear();
        unresolved = false;
    };

    for (const auto& m : raw_msgs) {
        if (m.role != "tool") {
            flush_pending();
            if (m.role == "assistant") {
                last_call_ids.clear();
                for (const auto& tc : m.tool_calls) {
                    if (!tc.id.empty()) last_call_ids.push_back(tc.id);
                }
            }
            ordered.push_back(m);
        } else {
            int pos_idx = -1;
            if (!m.tool_call_id.empty()) {
                for (size_t k = 0; k < last_call_ids.size(); ++k) {
                    if (last_call_ids[k] == m.tool_call_id) {
                        pos_idx = static_cast<int>(k);
                        break;
                    }
                }
            }
            if (pos_idx < 0) unresolved = true;
            pending_tools.emplace_back(pos_idx, m);
        }
    }
    flush_pending();

    for (const auto& m : ordered) {
        std::string role = (m.role == "developer") ? "system" : m.role;
        if (role == "system" || role == "user") {
            oss << "<|im_start|>" << role << "\n" << m.content << "<|im_end|>\n";
        } else if (role == "assistant") {
            std::string body_txt = trim_ws(m.content);
            std::string reas_txt = trim_ws(m.reasoning);
            oss << "<|im_start|>assistant\n<think>" << reas_txt << "</think>" << body_txt;
            if (!m.tool_calls.empty()) {
                oss << render_qwen4_tool_calls_xml(m.tool_calls);
            }
            oss << "<|im_end|>\n";
        } else if (role == "tool") {
            oss << "<|im_start|>tool\n" << m.content << "\n<|im_end|>\n";
        }
    }

    if (add_generation_prompt) {
        oss << "<|im_start|>assistant\n<think>";
        if (effort == "off") {
            oss << "</think>";
        }
    }
    return oss.str();
}

std::string format_nemotron_h_chat_prompt(const std::vector<RichMessage>& raw_msgs,
                                          const ParsedTools&              tools,
                                          const std::string&              effort,
                                          bool                            add_generation_prompt = true) {
    std::ostringstream oss;
    size_t start_idx = 0;
    std::string sys_msg;
    if (!raw_msgs.empty() && (raw_msgs[0].role == "system" || raw_msgs[0].role == "developer")) {
        sys_msg = raw_msgs[0].content;
        start_idx = 1;
    }
    oss << "<|im_start|>system\n" << sys_msg;
    if (!tools.compact_defs.empty()) {
        oss << "\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
            << "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n";
        for (const auto& td : tools.compact_defs) {
            oss << td << "\n";
        }
        oss << "</tools>\n\nIf you choose to call a function, use exactly this format:\n"
            << "<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n"
            << "{parameter-value}\n</parameter>\n</function>\n</tool_call>";
    }
    oss << "<|im_end|>\n";

    for (size_t i = start_idx; i < raw_msgs.size(); ++i) {
        const auto& m = raw_msgs[i];
        const std::string role = (m.role == "developer") ? "system" : m.role;
        if (role == "system" || role == "user") {
            oss << "<|im_start|>" << role << "\n" << m.content << "<|im_end|>\n";
        } else if (role == "assistant") {
            std::string body_txt = trim_ws(m.content);
            std::string reas_txt = trim_ws(m.reasoning);
            if (!reas_txt.empty()) {
                oss << "<|im_start|>assistant\n<think>" << reas_txt << "</think>" << body_txt;
            } else {
                oss << "<|im_start|>assistant\n" << body_txt;
            }
            if (!m.tool_calls.empty()) {
                oss << render_qwen4_tool_calls_xml(m.tool_calls);
            }
            oss << "<|im_end|>\n";
        } else if (role == "tool") {
            oss << "<|im_start|>tool\n<tool_response>\n" << m.content << "\n</tool_response>\n<|im_end|>\n";
        }
    }

    if (add_generation_prompt) {
        oss << "<|im_start|>assistant\n<think>";
        if (effort == "off") {
            oss << "</think>";
        }
    }
    return oss.str();
}

bool is_valid_json_number(const std::string& s) {
    if (s.empty()) return false;
    char* endp = nullptr;
    (void)std::strtod(s.c_str(), &endp);
    if (endp != s.c_str() + s.size()) return false;
    size_t i = (s[0] == '-') ? 1 : 0;
    if (i >= s.size() || !std::isdigit(static_cast<unsigned char>(s[i]))) return false;
    if (s[i] == '0' && i + 1 < s.size() && std::isdigit(static_cast<unsigned char>(s[i + 1]))) return false;
    return true;
}

std::string serialize_param_value_json(const std::string& raw_val, const std::string& schema_type) {
    if (schema_type == "string") {
        return "\"" + json_escape(raw_val) + "\"";
    }
    const std::string trimmed = trim_ws(raw_val);
    if (trimmed == "true" || trimmed == "false" || trimmed == "null") {
        return trimmed;
    }
    if (is_valid_json_number(trimmed)) {
        return trimmed;
    }
    if (trimmed.size() >= 2 &&
        ((trimmed.front() == '{' && trimmed.back() == '}') ||
         (trimmed.front() == '[' && trimmed.back() == ']'))) {
        return trimmed;
    }
    return "\"" + json_escape(raw_val) + "\"";
}

struct ParsedQwen4Response {
    std::string                 content;
    std::string                 reasoning_content;
    std::vector<ParsedToolCall> tool_calls;
};

ParsedQwen4Response parse_qwen4_response(const std::string& raw_text, const ToolSchemaMap& param_types, uint64_t req_seq = 1) {
    ParsedQwen4Response res;
    std::string body = raw_text;

    size_t close_th = body.find("</think>");
    if (close_th != std::string::npos) {
        size_t open_th = body.find("<think>");
        if (open_th != std::string::npos && open_th < close_th) {
            res.reasoning_content = trim_ws(body.substr(open_th + 7, close_th - (open_th + 7)));
        } else {
            res.reasoning_content = trim_ws(body.substr(0, close_th));
        }
        body = body.substr(close_th + 8);
    }

    std::string clean;
    size_t pos = 0;
    int idx = 0;
    const std::string id_prefix = "call_" + std::to_string(req_seq) + "_";
    while (pos < body.size()) {
        size_t t0 = body.find("<tool_call>", pos);
        if (t0 == std::string::npos) {
            clean.append(body, pos, std::string::npos);
            break;
        }
        clean.append(body, pos, t0 - pos);
        size_t t1 = body.find("</tool_call>", t0 + 11);
        if (t1 == std::string::npos) {
            size_t fn_end = body.find("</function>", t0 + 11);
            if (fn_end == std::string::npos) {
                clean.append(body, t0, std::string::npos);
                break;
            }
            t1 = fn_end + 11;
        }
        std::string inner = body.substr(t0 + 11, t1 - (t0 + 11));
        pos = (t1 + 12 <= body.size() && body.compare(t1, 12, "</tool_call>") == 0) ? (t1 + 12) : t1;

        size_t fpos = 0;
        bool parsed_xml = false;
        while (true) {
            size_t f0 = inner.find("<function=", fpos);
            if (f0 == std::string::npos) break;
            size_t fn_start = f0 + 10;
            size_t fgt = inner.find_first_of(">\r\n<", fn_start);
            if (fgt == std::string::npos) break;
            std::string fn_name = trim_ws(inner.substr(fn_start, fgt - fn_start));
            size_t body_start = (inner[fgt] == '>') ? (fgt + 1) : fgt;
            if (body_start > inner.size()) body_start = inner.size();
            size_t fend = inner.find("</function>", body_start);
            std::string fn_body = (fend != std::string::npos)
                ? inner.substr(body_start, fend - body_start)
                : inner.substr(body_start);
            fpos = (fend != std::string::npos) ? (fend + 11) : inner.size();

            std::ostringstream args_js;
            args_js << "{";
            bool first_param = true;
            size_t pcur = 0;
            const auto fn_schema_it = param_types.find(fn_name);
            while (true) {
                size_t p0 = fn_body.find("<parameter=", pcur);
                if (p0 == std::string::npos) break;
                size_t pname_start = p0 + 11;
                size_t pgt = fn_body.find_first_of(">\r\n<", pname_start);
                if (pgt == std::string::npos) break;
                std::string pname = trim_ws(fn_body.substr(pname_start, pgt - pname_start));
                size_t val_start = (fn_body[pgt] == '>') ? (pgt + 1) : pgt;
                if (val_start > fn_body.size()) val_start = fn_body.size();
                size_t pend = fn_body.find("</parameter>", val_start);
                if (pend == std::string::npos) break;
                std::string pval = fn_body.substr(val_start, pend - val_start);
                pcur = pend + 12;

                if (pname.empty()) continue;

                if (!pval.empty() && pval.front() == '\r') pval.erase(pval.begin());
                if (!pval.empty() && pval.front() == '\n') pval.erase(pval.begin());
                if (!pval.empty() && pval.back() == '\n')  pval.pop_back();
                if (!pval.empty() && pval.back() == '\r')  pval.pop_back();

                std::string stype;
                if (fn_schema_it != param_types.end()) {
                    auto pit = fn_schema_it->second.find(pname);
                    if (pit != fn_schema_it->second.end()) stype = pit->second;
                }
                if (!first_param) args_js << ",";
                first_param = false;
                args_js << "\"" << json_escape(pname) << "\":" << serialize_param_value_json(pval, stype);
            }
            args_js << "}";
            if (!fn_name.empty()) {
                res.tool_calls.push_back({id_prefix + std::to_string(++idx), fn_name, args_js.str()});
                parsed_xml = true;
            }
        }

        if (!parsed_xml) {
            std::string trimmed_in = trim_ws(inner);
            if (!trimmed_in.empty() && trimmed_in.front() == '{') {
                std::string fn_name = get_json_str(trimmed_in, "name");
                std::string args_raw;
                std::string args_js = "{}";
                if (find_top_level_value(trimmed_in, "arguments", args_raw) && !args_raw.empty()) {
                    if (args_raw[0] == '{') {
                        args_js = compact_json(args_raw);
                    } else if (args_raw[0] == '\"') {
                        size_t p = 0;
                        args_js = parse_json_string(args_raw, p);
                    }
                }
                if (!fn_name.empty()) {
                    res.tool_calls.push_back({id_prefix + std::to_string(++idx), fn_name, args_js});
                }
            }
        }
    }

    res.content = trim_ws(clean);
    return res;
}

bool send_all_checked(SocketHandle fd, const char* data, size_t len) {
    size_t sent = 0;
    while (sent < len) {
#ifdef _WIN32
        const int chunk = static_cast<int>(std::min<size_t>(len - sent, 16ULL * 1024ULL * 1024ULL));
        const int n = ::send(fd, data + sent, chunk, 0);
#else
        const ssize_t n = ::send(fd, data + sent, len - sent, MSG_NOSIGNAL);
#endif
        if (n < 0) {
            if (sock_last_err_eintr()) continue;
            return false;
        }
        if (n == 0) return false;
        sent += static_cast<size_t>(n);
    }
    return true;
}

void send_all(SocketHandle fd, const std::string& data) {
    (void)send_all_checked(fd, data.data(), data.size());
}

const char* http_status_reason(int code) {
    switch (code) {
        case 200: return "OK";
        case 204: return "No Content";
        case 400: return "Bad Request";
        case 401: return "Unauthorized";
        case 403: return "Forbidden";
        case 404: return "Not Found";
        case 500: return "Internal Server Error";
        case 501: return "Not Implemented";
        case 502: return "Bad Gateway";
        case 503: return "Service Unavailable";
        case 504: return "Gateway Timeout";
        default:  return "OK";
    }
}

void send_json_response(SocketHandle       fd,
                        int                status_code,
                        const std::string& json_body,
                        const std::string& member_id_hdr  = "",
                        const std::string& content_type   = "application/json",
                        const std::string& allowed_origin = "") {
    std::ostringstream hdr;
    hdr << "HTTP/1.1 " << status_code << " " << http_status_reason(status_code) << "\r\n"
        << format_cors_headers_http(allowed_origin);
    if (!member_id_hdr.empty()) {
        hdr << "X-Strix-Member: " << member_id_hdr << "\r\n";
    }
    hdr << "Content-Type: " << (content_type.empty() ? "application/json" : content_type) << "\r\n"
        << "Content-Length: " << json_body.size() << "\r\n"
        << "Connection: close\r\n\r\n";
    send_all(fd, hdr.str());
    if (!json_body.empty()) {
        send_all(fd, json_body);
    }
}

// Unified response sink so plaintext HTTP and StrixLink-PQ v1 share the exact same dispatcher & SSE streaming!
struct ResponseSink {
    SocketHandle                     http_fd        = kInvalidSocket;
    strix::link::LinkResponseWriter* link_writer    = nullptr;
    std::string                      allowed_origin;

    std::vector<std::pair<std::string, std::string>> build_extra_headers(
        const std::string& member_id_hdr,
        bool               is_sse) const {
        std::vector<std::pair<std::string, std::string>> hdrs;
        if (!allowed_origin.empty()) {
            hdrs.emplace_back("Access-Control-Allow-Origin", allowed_origin);
            hdrs.emplace_back("Vary", "Origin");
            hdrs.emplace_back("Access-Control-Allow-Methods", "GET, POST, OPTIONS");
            hdrs.emplace_back("Access-Control-Allow-Headers", "Content-Type, Authorization, X-API-Key, X-Requested-With, X-Agent-Id");
            hdrs.emplace_back("Access-Control-Expose-Headers", "X-Strix-Member");
        }
        if (!member_id_hdr.empty()) {
            hdrs.emplace_back("X-Strix-Member", member_id_hdr);
        }
        if (is_sse) {
            hdrs.emplace_back("Cache-Control", "no-cache");
            hdrs.emplace_back("X-Accel-Buffering", "no");
        }
        return hdrs;
    }

    bool send_json(int                status_code,
                   const std::string& body,
                   const std::string& member_id_hdr = "",
                   const std::string& content_type  = "application/json") const {
        const std::string ct = content_type.empty() ? "application/json" : content_type;
        if (link_writer) {
            return link_writer->send_response(status_code, ct, body, build_extra_headers(member_id_hdr, false));
        }
        send_json_response(http_fd, status_code, body, member_id_hdr, ct, allowed_origin);
        return true;
    }

    bool send_no_content() const {
        if (link_writer) {
            return link_writer->send_response(204, "", "", build_extra_headers("", false));
        }
        std::string resp = std::string("HTTP/1.1 204 No Content\r\n")
                         + format_cors_headers_http(allowed_origin)
                         + "Content-Length: 0\r\nConnection: close\r\n\r\n";
        send_all(http_fd, resp);
        return true;
    }

    bool send_not_found() const {
        if (link_writer) {
            return link_writer->send_response(404, "application/json", "", build_extra_headers("", false));
        }
        const std::string not_found = std::string("HTTP/1.1 404 Not Found\r\n")
                                    + format_cors_headers_http(allowed_origin)
                                    + "Content-Length: 0\r\nConnection: close\r\n\r\n";
        send_all(http_fd, not_found);
        return true;
    }

    bool begin_stream(int                status_code,
                      const std::string& content_type,
                      bool               is_sse,
                      const std::string& member_id_hdr = "") const {
        const std::string ct = content_type.empty() ? "text/event-stream" : content_type;
        if (link_writer) {
            return link_writer->begin_stream(status_code, ct, build_extra_headers(member_id_hdr, is_sse));
        }
        std::ostringstream hdr;
        hdr << "HTTP/1.1 " << status_code << " " << http_status_reason(status_code) << "\r\n"
            << format_cors_headers_http(allowed_origin);
        if (!member_id_hdr.empty()) {
            hdr << "X-Strix-Member: " << member_id_hdr << "\r\n";
        }
        hdr << "Content-Type: " << ct << "\r\n";
        if (is_sse) {
            hdr << "Cache-Control: no-cache\r\n"
                << "X-Accel-Buffering: no\r\n";
        }
        hdr << "Connection: close\r\n\r\n";
        const std::string hstr = hdr.str();
        return send_all_checked(http_fd, hstr.data(), hstr.size());
    }

    bool write_stream_chunk(const char* data, size_t len) const {
        if (len == 0) return true;
        if (link_writer) {
            return link_writer->write_stream_chunk(data, len);
        }
        return send_all_checked(http_fd, data, len);
    }

    bool write_stream_chunk(const std::string& s) const {
        return write_stream_chunk(s.data(), s.size());
    }

    void end_stream() const {
        if (link_writer) {
            (void)link_writer->end_stream();
        }
    }
};

bool decode_chunked_body(SocketHandle fd, std::string& raw_buf, std::string& out_body) {
    constexpr size_t kMaxBody = 32ULL * 1024ULL * 1024ULL;
    std::vector<char> tmp(65536);
    out_body.clear();
    size_t pos = 0;

    auto ensure_bytes = [&](size_t need) -> bool {
        while (raw_buf.size() < need) {
            if (raw_buf.size() > kMaxBody + 65536) return false;
#ifdef _WIN32
            const int n = ::recv(fd, tmp.data(), static_cast<int>(tmp.size()), 0);
#else
            const ssize_t n = ::recv(fd, tmp.data(), tmp.size(), 0);
#endif
            if (n < 0) {
                if (sock_last_err_eintr()) continue;
                return false;
            }
            if (n == 0) return false;
            raw_buf.append(tmp.data(), static_cast<size_t>(n));
        }
        return true;
    };

    while (true) {
        size_t crlf = raw_buf.find("\r\n", pos);
        while (crlf == std::string::npos) {
            if (!ensure_bytes(raw_buf.size() + 1)) return false;
            crlf = raw_buf.find("\r\n", pos);
        }
        std::string sz_line = raw_buf.substr(pos, crlf - pos);
        size_t semi = sz_line.find(';');
        if (semi != std::string::npos) sz_line.resize(semi);
        size_t chunk_sz = static_cast<size_t>(std::strtoull(sz_line.c_str(), nullptr, 16));
        pos = crlf + 2;
        if (chunk_sz == 0) {
            return true;
        }
        if (out_body.size() + chunk_sz > kMaxBody) return false;
        if (!ensure_bytes(pos + chunk_sz + 2)) return false;
        out_body.append(raw_buf, pos, chunk_sz);
        pos += chunk_sz + 2;
    }
}

struct ParsedHttpRequest {
    std::string method;
    std::string path;
    std::string query;
    std::unordered_map<std::string, std::string> headers; // lowercased header names
    std::string body;
};

bool read_http_request(SocketHandle fd, ParsedHttpRequest& out) {
    constexpr size_t kMaxBody = 32ULL * 1024ULL * 1024ULL;
    std::string raw;
    raw.reserve(16384);
    std::vector<char> buf(65536);
    size_t header_end = std::string::npos;

    while (header_end == std::string::npos) {
#ifdef _WIN32
        const int n = ::recv(fd, buf.data(), static_cast<int>(buf.size()), 0);
#else
        const ssize_t n = ::recv(fd, buf.data(), buf.size(), 0);
#endif
        if (n < 0) {
            if (sock_last_err_eintr()) continue;
            return false;
        }
        if (n == 0) return false;
        raw.append(buf.data(), static_cast<size_t>(n));
        header_end = raw.find("\r\n\r\n");
        if (raw.size() > 1024ULL * 1024ULL && header_end == std::string::npos) return false;
    }

    std::string hdr = raw.substr(0, header_end);
    size_t line_end = hdr.find("\r\n");
    std::string req_line = (line_end != std::string::npos) ? hdr.substr(0, line_end) : hdr;
    {
        std::istringstream iss(req_line);
        iss >> out.method >> out.path;
    }
    size_t qpos = out.path.find('?');
    if (qpos != std::string::npos) {
        out.query = out.path.substr(qpos + 1);
        out.path.resize(qpos);
    }

    // Parse all HTTP headers into lowercased map
    size_t hpos = (line_end != std::string::npos) ? (line_end + 2) : hdr.size();
    while (hpos < hdr.size()) {
        size_t eol = hdr.find("\r\n", hpos);
        if (eol == std::string::npos) eol = hdr.size();
        const std::string line = hdr.substr(hpos, eol - hpos);
        hpos = (eol < hdr.size()) ? (eol + 2) : hdr.size();
        const size_t colon = line.find(':');
        if (colon == std::string::npos) continue;
        std::string k = trim_ws(line.substr(0, colon));
        std::transform(k.begin(), k.end(), k.begin(),
                       [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
        out.headers[std::move(k)] = trim_ws(line.substr(colon + 1));
    }

    auto hdr_it = out.headers.find("expect");
    if (hdr_it != out.headers.end()) {
        std::string ev = hdr_it->second;
        std::transform(ev.begin(), ev.end(), ev.begin(),
                       [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
        if (ev.find("100-continue") != std::string::npos) {
            send_all(fd, "HTTP/1.1 100 Continue\r\n\r\n");
        }
    }

    std::string remainder = raw.substr(header_end + 4);
    auto te_it = out.headers.find("transfer-encoding");
    if (te_it != out.headers.end()) {
        std::string tv = te_it->second;
        std::transform(tv.begin(), tv.end(), tv.begin(),
                       [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
        if (tv.find("chunked") != std::string::npos) {
            return decode_chunked_body(fd, remainder, out.body);
        }
    }

    size_t content_len = 0;
    auto cl_it = out.headers.find("content-length");
    if (cl_it != out.headers.end()) {
        content_len = static_cast<size_t>(std::strtoull(cl_it->second.c_str(), nullptr, 10));
        if (content_len > kMaxBody) return false;
    }

    out.body = std::move(remainder);
    if (content_len > out.body.size()) out.body.reserve(content_len);
    while (out.body.size() < content_len) {
#ifdef _WIN32
        const int n = ::recv(fd, buf.data(), static_cast<int>(buf.size()), 0);
#else
        const ssize_t n = ::recv(fd, buf.data(), buf.size(), 0);
#endif
        if (n < 0) {
            if (sock_last_err_eintr()) continue;
            break;
        }
        if (n == 0) break;
        out.body.append(buf.data(), static_cast<size_t>(n));
    }
    if (content_len > 0 && out.body.size() > content_len) {
        out.body.resize(content_len);
    }
    return true;
}

size_t partial_tag_suffix_len(const std::string& s, const char* tag, size_t tag_len) {
    const size_t max_k = std::min(s.size(), tag_len - 1);
    for (size_t k = max_k; k >= 1; --k) {
        if (s.compare(s.size() - k, k, tag, k) == 0) return k;
    }
    return 0;
}

size_t trailing_incomplete_utf8_len(const std::string& s) {
    const size_t n = s.size();
    if (n == 0) return 0;
    const size_t max_back = std::min<size_t>(n, 3);
    for (size_t back = 1; back <= max_back; ++back) {
        const unsigned char b = static_cast<unsigned char>(s[n - back]);
        if ((b & 0xC0u) == 0x80u) continue;
        size_t need = 1;
        if (b >= 0xC2u && b <= 0xDFu)      need = 2;
        else if (b >= 0xE0u && b <= 0xEFu) need = 3;
        else if (b >= 0xF0u && b <= 0xF4u) need = 4;
        else return 0;
        return (back < need) ? back : 0;
    }
    return 0;
}

bool query_has_flag(const std::string& query, const std::string& key) {
    if (query.empty()) return false;
    size_t pos = 0;
    while (pos < query.size()) {
        size_t amp = query.find('&', pos);
        if (amp == std::string::npos) amp = query.size();
        const std::string pair = query.substr(pos, amp - pos);
        pos = (amp < query.size()) ? (amp + 1) : query.size();
        const size_t eq = pair.find('=');
        if (eq == std::string::npos) {
            if (pair == key) return true;
        } else if (pair.substr(0, eq) == key) {
            const std::string val = pair.substr(eq + 1);
            return (val == "1" || val == "true" || val == "yes");
        }
    }
    return false;
}

// ---------------------------------------------------------------------------
// Shared concurrent server context (local GPU serialized via local_gpu_mu)
// ---------------------------------------------------------------------------
struct ActiveLeaderInfo {
    bool                 active        = false;
    bool                 done_prefill  = false;
    uint64_t             req_seq       = 0;
    uint8_t              steer_tag     = 0;
    int32_t              prefilled_pos = 0;
    int32_t              total_prompt  = 0;
    std::vector<int32_t> prompt_tokens;
    std::vector<int32_t> share_targets;
};

struct PrefillCoordState {
    std::mutex              mu;
    std::condition_variable cv;
    int32_t                 waiting_short         = 0;
    bool                    short_priority_active = false;
    bool                    leader_yielding       = false;
    int32_t                 short_burst_remaining = 0;
    ActiveLeaderInfo        leader;
};

struct ServerContext {
#if STRIX_HAS_VULKAN
    strix::StrixEngineImpl&             engine;
#endif
    std::unique_ptr<strix::Gemma4Runner> gemma4;
    std::unique_ptr<strix::Gemma4VisionTower> gemma4_vision;
    std::unique_ptr<strix::Gemma4AudioTower> gemma4_audio;
    std::unique_ptr<strix::PromptLookupDrafter> gemma4_lookup;
    std::unique_ptr<strix::SuffixTreeIndex>     suffix_corpus;
    std::unique_ptr<strix::SuffixDecoderDrafter> gemma4_suffix;
    std::unique_ptr<strix::SuffixDecoderDrafter> qwen4_suffix;
    bool                    is_gemma4 = false;
    std::string             gemma4_model_name = "gemma4";
    std::unique_ptr<strix::Dory2Runner> dory2;
    bool                    is_dory2 = false;
    std::string             dory2_model_name = "dory2-4b";
    std::unique_ptr<strix::NemotronHRunner> nemotron_h;
    bool                    is_nemotron_h = false;
    std::string             nemotron_h_model_name = "nemotron-h-moe";
    std::unique_ptr<strix::DenseGqaRunner> dense_gqa;
    std::unique_ptr<strix::MuseGlimmerVisionTower> muse_glimmer_vision;
    std::unique_ptr<strix::PromptLookupDrafter> dense_gqa_lookup;
    std::unique_ptr<strix::SuffixDecoderDrafter> dense_gqa_suffix;
    bool                    is_dense_gqa = false;
    std::string             dense_gqa_model_name = "dense-gqa";
    std::mutex              local_gpu_mu;
    std::string             default_effort;
    bool                    steer_thinking_only = false;
    bool                    steer_prev_paused   = false;
    std::atomic<bool>       steer_active{false};
    strix::team::TeamRouter team_router;
    strix::link::Psk        link_psk;
    bool                    require_secure_lan  = false;
    std::string             api_key;
    std::string             debug_allowed_dir;
    std::vector<std::string> allowed_cors_origins;

    std::atomic<int>        active_conns{0};
    std::mutex              conn_mu;
    std::condition_variable conn_cv;
    PrefillCoordState       coord;
    strix::server::HorizonServerManager horizon_mgr;
};

inline std::string to_lower_ascii(const std::string& s) {
    std::string out = s;
    for (char& ch : out) {
        ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    }
    return out;
}

std::string format_nemochonk_chat_prompt(const std::vector<RichMessage>& raw_msgs,
                                         const ParsedTools&              tools,
                                         const std::string&              effort,
                                         bool                            add_generation_prompt = true) {
    std::ostringstream oss;
    oss << "<s>";

    std::string sys_combined;
    for (const auto& m : raw_msgs) {
        const std::string r = to_lower_ascii(trim_ws(m.role));
        if (r == "system" || r == "developer") {
            if (!m.content.empty()) {
                if (!sys_combined.empty()) sys_combined += "\n\n";
                sys_combined += m.content;
            }
        }
    }
    if (!sys_combined.empty()) {
        oss << "[SYSTEM_PROMPT]" << sys_combined << "[/SYSTEM_PROMPT]";
    }

    if (!tools.compact_defs.empty()) {
        oss << "[AVAILABLE_TOOLS][";
        for (size_t i = 0; i < tools.compact_defs.size(); ++i) {
            if (i > 0) oss << ",";
            oss << tools.compact_defs[i];
        }
        oss << "][/AVAILABLE_TOOLS]";
    }

    const std::string m_effort =
        (effort == "low" || effort == "medium") ? "low"
        : (effort == "max" ? "max" : "high");
    oss << "[MODEL_SETTINGS]{\"reasoning_effort\":\"" << m_effort << "\"}[/MODEL_SETTINGS]";

    std::vector<RichMessage> ordered;
    ordered.reserve(raw_msgs.size());
    std::vector<std::string> last_call_ids;
    std::vector<std::pair<int, RichMessage>> pending_tools;
    bool unresolved = false;

    auto flush_pending = [&]() {
        if (pending_tools.empty()) return;
        if (!unresolved) {
            std::stable_sort(pending_tools.begin(), pending_tools.end(),
                             [](const auto& a, const auto& b) { return a.first < b.first; });
        }
        for (auto& item : pending_tools) {
            ordered.push_back(std::move(item.second));
        }
        pending_tools.clear();
        unresolved = false;
    };

    for (const auto& m : raw_msgs) {
        const std::string role = to_lower_ascii(trim_ws(m.role));
        if (role == "system" || role == "developer") continue;
        if (role != "tool") {
            flush_pending();
            if (role == "assistant") {
                last_call_ids.clear();
                for (const auto& tc : m.tool_calls) {
                    if (!tc.id.empty()) last_call_ids.push_back(tc.id);
                }
            }
            ordered.push_back(m);
        } else {
            int pos_idx = -1;
            if (!m.tool_call_id.empty()) {
                for (size_t k = 0; k < last_call_ids.size(); ++k) {
                    if (last_call_ids[k] == m.tool_call_id) {
                        pos_idx = static_cast<int>(k);
                        break;
                    }
                }
            }
            if (pos_idx < 0) unresolved = true;
            pending_tools.emplace_back(pos_idx, m);
        }
    }
    flush_pending();

    for (const auto& m : ordered) {
        const std::string role = to_lower_ascii(trim_ws(m.role));
        if (role == "user") {
            oss << "[INST]" << m.content << "[/INST]";
        } else if (role == "assistant") {
            std::string body_txt = trim_ws(m.content);
            std::string reas_txt = trim_ws(m.reasoning);
            if (!reas_txt.empty()) {
                oss << "[THINK]" << reas_txt << "[/THINK]";
            }
            oss << body_txt;
            for (const auto& tc : m.tool_calls) {
                std::string args = trim_ws(tc.arguments);
                if (args.empty()) args = "{}";
                oss << "[TOOL_CALLS]" << tc.name << "[ARGS]" << args;
            }
            oss << "</s>";
        } else if (role == "tool") {
            oss << "[TOOL_RESULTS]" << m.content << "[/TOOL_RESULTS]";
        }
    }

    if (add_generation_prompt && effort == "off") {
        oss << "[THINK][/THINK]";
    }
    return oss.str();
}

ParsedQwen4Response parse_nemochonk_response(const std::string& raw_text, uint64_t req_seq = 1) {
    ParsedQwen4Response res;
    std::string body = raw_text;
    while (body.size() >= 4 && body.compare(body.size() - 4, 4, "</s>") == 0) {
        body.erase(body.size() - 4);
    }

    const size_t close_th = body.find("[/THINK]");
    if (close_th != std::string::npos) {
        const size_t open_th = body.find("[THINK]");
        if (open_th != std::string::npos && open_th < close_th) {
            res.reasoning_content = trim_ws(body.substr(open_th + 7, close_th - (open_th + 7)));
        } else {
            res.reasoning_content = trim_ws(body.substr(0, close_th));
        }
        body = body.substr(close_th + 8);
    } else {
        const size_t open_th = body.find("[THINK]");
        if (open_th != std::string::npos) {
            res.reasoning_content = trim_ws(body.substr(open_th + 7));
            body = body.substr(0, open_th);
        }
    }

    const size_t first_tc = body.find("[TOOL_CALLS]");
    if (first_tc == std::string::npos) {
        res.content = trim_ws(body);
        return res;
    }

    res.content = trim_ws(body.substr(0, first_tc));
    size_t pos = first_tc;
    int idx = 0;
    const std::string id_prefix = "call_" + std::to_string(req_seq) + "_";
    while (pos < body.size()) {
        const size_t tc_tag = body.find("[TOOL_CALLS]", pos);
        if (tc_tag == std::string::npos) break;
        const size_t name_start = tc_tag + 12;
        const size_t args_tag = body.find("[ARGS]", name_start);
        if (args_tag == std::string::npos) break;
        const std::string fn_name = trim_ws(body.substr(name_start, args_tag - name_start));
        const size_t arg_start = args_tag + 6;
        const size_t next_tc = body.find("[TOOL_CALLS]", arg_start);
        const size_t slice_end = (next_tc != std::string::npos) ? next_tc : body.size();
        std::string raw_args = trim_ws(body.substr(arg_start, slice_end - arg_start));
        if (!raw_args.empty()) {
            const size_t brace = raw_args.find('{');
            if (brace != std::string::npos) {
                const size_t obj_end = find_matching_delim(raw_args, brace, '{', '}');
                if (obj_end != std::string::npos) {
                    raw_args = raw_args.substr(brace, obj_end - brace + 1);
                }
            }
        }
        if (raw_args.empty()) raw_args = "{}";
        if (!fn_name.empty()) {
            res.tool_calls.push_back(ParsedToolCall{id_prefix + std::to_string(idx++), fn_name, raw_args});
        }
        pos = slice_end;
    }
    return res;
}

std::string derive_gemma4_model_id(const strix::Gemma4Config& cfg) {
    if (cfg.n_experts > 0) return "gemma4-26b-a4b";
    if (cfg.ple_dim > 0) return "gemma4-e4b";
    if (cfg.d_model >= 4096) return "gemma4-31b";
    return "gemma4";
}

void append_json_as_gemma4(std::ostringstream& oss, const std::string& raw, size_t& i);

void append_json_str_as_gemma4(std::ostringstream& oss, const std::string& raw, size_t& i) {
    std::string s = parse_json_string(raw, i);
    oss << "<|\"|>" << s << "<|\"|>";
}

void append_json_as_gemma4(std::ostringstream& oss, const std::string& raw, size_t& i) {
    while (i < raw.size() && std::isspace(static_cast<unsigned char>(raw[i]))) ++i;
    if (i >= raw.size()) return;
    if (raw[i] == '\"') {
        append_json_str_as_gemma4(oss, raw, i);
        return;
    }
    if (raw[i] == '{') {
        oss << '{';
        ++i;
        bool first = true;
        while (i < raw.size()) {
            while (i < raw.size() && (std::isspace(static_cast<unsigned char>(raw[i])) || raw[i] == ',')) ++i;
            if (i >= raw.size() || raw[i] == '}') {
                if (i < raw.size()) ++i;
                break;
            }
            if (raw[i] != '\"') {
                i = skip_json_value(raw, i);
                continue;
            }
            std::string key = parse_json_string(raw, i);
            while (i < raw.size() && std::isspace(static_cast<unsigned char>(raw[i]))) ++i;
            if (i >= raw.size() || raw[i] != ':') break;
            ++i;
            if (!first) oss << ',';
            first = false;
            oss << key << ':';
            append_json_as_gemma4(oss, raw, i);
        }
        oss << '}';
        return;
    }
    if (raw[i] == '[') {
        oss << '[';
        ++i;
        bool first = true;
        while (i < raw.size()) {
            while (i < raw.size() && (std::isspace(static_cast<unsigned char>(raw[i])) || raw[i] == ',')) ++i;
            if (i >= raw.size() || raw[i] == ']') {
                if (i < raw.size()) ++i;
                break;
            }
            if (!first) oss << ',';
            first = false;
            append_json_as_gemma4(oss, raw, i);
        }
        oss << ']';
        return;
    }
    const size_t end = skip_json_value(raw, i);
    oss << raw.substr(i, end - i);
    i = end;
}

std::string format_gemma4_chat_prompt(const strix::Qwen4Tokenizer&     tok,
                                      const std::vector<RichMessage>& raw_msgs,
                                      const ParsedTools&              tools,
                                      const std::string&              effort,
                                      bool                            add_generation_prompt = true) {
    const bool enable_thinking = (effort != "off");
    const bool has_think_tag   = (tok.piece_to_id("<|think|>") >= 0);
    const bool has_ch_open     = (tok.piece_to_id("<|channel>") >= 0);
    const bool has_ch_close    = (tok.piece_to_id("<channel|>") >= 0);
    const bool use_pipe_tool   = (tok.piece_to_id("<|tool>") >= 0);
    const bool use_pipe_call   = (tok.piece_to_id("<|tool_call>") >= 0);
    const bool use_pipe_resp   = (tok.piece_to_id("<|tool_response>") >= 0);

    const std::string open_decl  = use_pipe_tool ? "<|tool>declaration:" : "<|declaration>";
    const std::string close_decl = use_pipe_tool ? "<tool|>" : "<declaration|>";
    const std::string open_call  = use_pipe_call ? "<|tool_call>call:" : "<|call>call:";
    const std::string close_call = use_pipe_call ? "<tool_call|>" : "<call|>";
    const std::string open_resp  = use_pipe_resp ? "<|tool_response>response:" : "<|response>response:";
    const std::string close_resp = use_pipe_resp ? "<tool_response|>" : "<response|>";

    std::string tool_decl_block;
    if (!tools.compact_defs.empty()) {
        std::ostringstream tss;
        for (const auto& td : tools.compact_defs) {
            std::string fn_raw;
            std::string fn_obj = td;
            if (find_top_level_value(td, "function", fn_raw) && !fn_raw.empty() && fn_raw[0] == '{') {
                fn_obj = fn_raw;
            }
            const std::string fn_name = get_json_str(fn_obj, "name");
            if (fn_name.empty()) continue;
            const std::string desc = get_json_str(fn_obj, "description");
            std::string params_raw;
            (void)find_top_level_value(fn_obj, "parameters", params_raw);
            tss << open_decl << fn_name << '{';
            bool need_comma = false;
            if (!desc.empty()) {
                tss << "description:<|\"|>" << desc << "<|\"|>";
                need_comma = true;
            }
            if (!params_raw.empty() && params_raw != "{}") {
                if (need_comma) tss << ',';
                tss << "parameters:";
                size_t idx = 0;
                append_json_as_gemma4(tss, params_raw, idx);
            }
            tss << '}' << close_decl << '\n';
        }
        tss << "To call tools, output `" << open_call << "function_name{key:value}" << close_call
            << "` blocks (you may emit multiple blocks in parallel).";
        tool_decl_block = tss.str();
    }

    std::ostringstream oss;
    oss << "<bos>";

    std::string sys_combined;
    for (const auto& m : raw_msgs) {
        const std::string r = to_lower_ascii(trim_ws(m.role));
        if (r == "system" || r == "developer") {
            if (!m.content.empty()) {
                if (!sys_combined.empty()) sys_combined += "\n\n";
                sys_combined += m.content;
            }
        }
    }
    if (!tool_decl_block.empty()) {
        if (!sys_combined.empty()) sys_combined += "\n\n";
        sys_combined += tool_decl_block;
    }

    if ((enable_thinking && has_think_tag) || !sys_combined.empty()) {
        oss << "<|turn>system\n";
        if (enable_thinking && has_think_tag) {
            oss << "<|think|>\n";
        }
        oss << sys_combined << "<turn|>\n";
    }

    for (const auto& m : raw_msgs) {
        const std::string role = to_lower_ascii(trim_ws(m.role));
        if (role == "system" || role == "developer") continue;
        if (role == "user") {
            oss << "<|turn>user\n" << m.content << "<turn|>\n";
        } else if (role == "assistant") {
            oss << "<|turn>model\n";
            if (!m.reasoning.empty() && has_ch_open && has_ch_close) {
                oss << "<|channel>thought\n" << trim_ws(m.reasoning) << "<channel|>";
            }
            oss << trim_ws(m.content);
            for (const auto& tc : m.tool_calls) {
                oss << open_call << tc.name;
                std::string args = trim_ws(tc.arguments);
                if (args.empty() || args[0] != '{') args = "{}";
                size_t idx = 0;
                append_json_as_gemma4(oss, args, idx);
                oss << close_call;
            }
            oss << "<turn|>\n";
        } else if (role == "tool") {
            const std::string safe_name = !m.tool_call_id.empty() ? m.tool_call_id : "tool";
            oss << "<|turn>user\n" << open_resp << safe_name << "{result:<|\"|>"
                << m.content << "<|\"|>}" << close_resp << "<turn|>\n";
        }
    }

    if (add_generation_prompt) {
        oss << "<|turn>model\n";
        // Official Gemma 4 chat_template omits <|think|> and ends cleanly on `<|turn>model\n`
        // when thinking is disabled (effort=off). Artificially injecting `<|channel>thought\n<channel|>`
        // causes Gemma 4 E4B to enter chain-of-thought narration and leak thinking tokens.
        if (has_ch_open && has_ch_close && enable_thinking) {
            oss << "<|channel>thought\n";
        }
    }
    return oss.str();
}

size_t find_gemma4_balanced_brace_end(const std::string& s, size_t open_brace) {
    int depth = 0;
    bool in_json_str = false;
    bool in_gemma_str = false;
    bool escaped = false;
    static constexpr const char kQuote[] = "<|\"|>";
    static constexpr size_t kQuoteLen = 5;

    for (size_t i = open_brace; i < s.size(); ++i) {
        if (in_gemma_str) {
            if (i + kQuoteLen <= s.size() && s.compare(i, kQuoteLen, kQuote) == 0) {
                in_gemma_str = false;
                i += kQuoteLen - 1;
            }
            continue;
        }
        if (in_json_str) {
            if (escaped) { escaped = false; continue; }
            if (s[i] == '\\') { escaped = true; continue; }
            if (s[i] == '\"') in_json_str = false;
            continue;
        }
        if (i + kQuoteLen <= s.size() && s.compare(i, kQuoteLen, kQuote) == 0) {
            in_gemma_str = true;
            i += kQuoteLen - 1;
            continue;
        }
        const char c = s[i];
        if (c == '\"') { in_json_str = true; continue; }
        if (c == '{') { ++depth; }
        else if (c == '}') {
            --depth;
            if (depth == 0) return i;
        }
    }
    return std::string::npos;
}

std::string normalize_gemma4_args_to_json(const std::string& raw_args) {
    static constexpr const char kQuote[] = "<|\"|>";
    static constexpr size_t kQuoteLen = 5;
    std::string replaced;
    replaced.reserve(raw_args.size() + 16);
    size_t pos = 0;
    while (pos < raw_args.size()) {
        size_t st = raw_args.find(kQuote, pos);
        if (st == std::string::npos) {
            replaced.append(raw_args, pos, std::string::npos);
            break;
        }
        replaced.append(raw_args, pos, st - pos);
        size_t cstart = st + kQuoteLen;
        size_t en = raw_args.find(kQuote, cstart);
        if (en == std::string::npos) {
            replaced.append(raw_args, st, std::string::npos);
            break;
        }
        replaced.push_back('\"');
        replaced.append(json_escape(raw_args.substr(cstart, en - cstart)));
        replaced.push_back('\"');
        pos = en + kQuoteLen;
    }

    std::string out;
    out.reserve(replaced.size() + 16);
    bool in_str = false;
    bool escaped = false;
    bool expect_key = false;
    for (size_t i = 0; i < replaced.size(); ++i) {
        const char c = replaced[i];
        if (in_str) {
            out.push_back(c);
            if (escaped) escaped = false;
            else if (c == '\\') escaped = true;
            else if (c == '\"') in_str = false;
            continue;
        }
        if (c == '\"') {
            in_str = true;
            expect_key = false;
            out.push_back(c);
            continue;
        }
        if (c == '{' || c == ',') {
            expect_key = true;
            out.push_back(c);
            continue;
        }
        if (std::isspace(static_cast<unsigned char>(c))) {
            out.push_back(c);
            continue;
        }
        if (expect_key && (std::isalpha(static_cast<unsigned char>(c)) || c == '_')) {
            size_t end = i + 1;
            while (end < replaced.size() &&
                   (std::isalnum(static_cast<unsigned char>(replaced[end])) || replaced[end] == '_' || replaced[end] == '-')) {
                ++end;
            }
            size_t ws = end;
            while (ws < replaced.size() && std::isspace(static_cast<unsigned char>(replaced[ws]))) ++ws;
            if (ws < replaced.size() && replaced[ws] == ':') {
                out.push_back('\"');
                out.append(replaced, i, end - i);
                out.push_back('\"');
                i = end - 1;
                expect_key = false;
                continue;
            }
        }
        expect_key = false;
        out.push_back(c);
    }
    return compact_json(out);
}

ParsedQwen4Response parse_gemma4_response(const std::string& raw_text, uint64_t req_seq = 1) {
    ParsedQwen4Response res;
    std::string body = raw_text;

    for (const char* suffix : {"<turn|>", "<eos>"}) {
        const size_t slen = std::strlen(suffix);
        while (body.size() >= slen && body.compare(body.size() - slen, slen, suffix) == 0) {
            body.erase(body.size() - slen);
        }
    }

    const size_t close_ch = body.find("<channel|>");
    if (close_ch != std::string::npos) {
        const size_t open_ch = body.find("<|channel>thought");
        if (open_ch != std::string::npos && open_ch < close_ch) {
            size_t start = open_ch + 17;
            if (start < close_ch && body[start] == '\r') ++start;
            if (start < close_ch && body[start] == '\n') ++start;
            res.reasoning_content = trim_ws(body.substr(start, close_ch - start));
        } else {
            res.reasoning_content = trim_ws(body.substr(0, close_ch));
        }
        body = body.substr(close_ch + 10);
    } else {
        const size_t open_ch = body.find("<|channel>thought");
        if (open_ch != std::string::npos) {
            size_t start = open_ch + 17;
            if (start < body.size() && body[start] == '\r') ++start;
            if (start < body.size() && body[start] == '\n') ++start;
            res.reasoning_content = trim_ws(body.substr(start));
            body = body.substr(0, open_ch);
        }
    }

    std::string clean;
    size_t pos = 0;
    int idx = 0;
    const std::string id_prefix = "call_" + std::to_string(req_seq) + "_";
    while (pos < body.size()) {
        const size_t p_pipe = body.find("<|tool_call>call:", pos);
        const size_t p_call = body.find("<|call>call:", pos);
        size_t start = std::string::npos;
        const char* prefix = nullptr;
        const char* close_tag = nullptr;
        if (p_pipe != std::string::npos && (p_call == std::string::npos || p_pipe <= p_call)) {
            start = p_pipe;
            prefix = "<|tool_call>call:";
            close_tag = "<tool_call|>";
        } else if (p_call != std::string::npos) {
            start = p_call;
            prefix = "<|call>call:";
            close_tag = "<call|>";
        } else {
            clean.append(body, pos, std::string::npos);
            break;
        }
        clean.append(body, pos, start - pos);
        const size_t name_start = start + std::strlen(prefix);
        const size_t brace_open = body.find('{', name_start);
        if (brace_open == std::string::npos) {
            clean.append(body, start, std::string::npos);
            break;
        }
        const std::string fn_name = trim_ws(body.substr(name_start, brace_open - name_start));
        const size_t brace_end = find_gemma4_balanced_brace_end(body, brace_open);
        if (fn_name.empty() || brace_end == std::string::npos) {
            clean.append(body, start, std::strlen(prefix));
            pos = name_start;
            continue;
        }
        const std::string raw_args = body.substr(brace_open, brace_end - brace_open + 1);
        res.tool_calls.push_back({id_prefix + std::to_string(++idx), fn_name, normalize_gemma4_args_to_json(raw_args)});

        size_t after = brace_end + 1;
        const size_t close_len = std::strlen(close_tag);
        if (after + close_len <= body.size() && body.compare(after, close_len, close_tag) == 0) {
            after += close_len;
        }
        pos = after;
    }

    res.content = trim_ws(clean);
    return res;
}

inline constexpr const char* kVerifiedDraftDirective =
    "During internal reasoning, use ultra-concise symbolic steps or terse bullet points (<=8 words per step), "
    "end reasoning with a 1-line check of the exact requirement and arithmetic, and keep prose minimal.";

bool normalize_reasoning_effort(const std::string& raw, std::string& out_effort, bool& out_draft_mode) {
    const std::string low = to_lower_ascii(trim_ws(raw));
    out_draft_mode = false;
    if (low.empty()) {
        out_effort.clear();
        return true;
    }
    if (low == "off" || low == "none") {
        out_effort = "off";
        return true;
    }
    if (low == "low" || low == "medium" || low == "high" || low == "max") {
        out_effort = low;
        return true;
    }
    if (low == "draft" || low == "concise" || low == "cod" || low == "fast") {
        out_effort     = "low";
        out_draft_mode = true;
        return true;
    }
    out_effort = low;
    return false;
}

void apply_verified_draft_directive(std::vector<RichMessage>& msgs) {
    for (const auto& m : msgs) {
        const std::string r = to_lower_ascii(trim_ws(m.role));
        if ((r == "system" || r == "developer") &&
            m.content.find(kVerifiedDraftDirective) != std::string::npos) {
            return;
        }
    }
    for (auto& m : msgs) {
        const std::string r = to_lower_ascii(trim_ws(m.role));
        if (r == "system" || r == "developer") {
            if (trim_ws(m.content).empty()) {
                m.content = kVerifiedDraftDirective;
            } else {
                m.content += "\n\n";
                m.content += kVerifiedDraftDirective;
            }
            return;
        }
    }
    RichMessage sys;
    sys.role    = "system";
    sys.content = kVerifiedDraftDirective;
    msgs.insert(msgs.begin(), std::move(sys));
}

bool parse_think_budget_from_obj(const std::string& obj, bool& out_found, int32_t& out_budget) {
    static constexpr const char* kKeys[] = {
        "max_think_tokens", "max_thinking_tokens", "max_reasoning_tokens", "reasoning_budget"
    };
    for (const char* key : kKeys) {
        std::string raw;
        if (!find_top_level_value(obj, key, raw)) continue;
        raw = trim_ws(raw);
        if (raw.empty() || raw == "null") continue;
        if (raw == "false") {
            out_found  = true;
            out_budget = 0;
            return true;
        }
        if (raw == "true") {
            out_found  = true;
            out_budget = -1;
            return true;
        }
        std::string str_val;
        if (raw.front() == '\"') {
            size_t p = 0;
            str_val = to_lower_ascii(trim_ws(parse_json_string(raw, p)));
        } else {
            str_val = to_lower_ascii(raw);
        }
        if (str_val == "auto") {
            out_found  = true;
            out_budget = -1;
            return true;
        }
        if (str_val == "off" || str_val == "none" || str_val == "unlimited") {
            out_found  = true;
            out_budget = 0;
            return true;
        }
        char* endp = nullptr;
        long long parsed = std::strtoll(str_val.c_str(), &endp, 10);
        if (endp != str_val.c_str() && *endp == '\0' && parsed >= -1 && parsed <= INT32_MAX) {
            out_found  = true;
            out_budget = static_cast<int32_t>(parsed);
            return true;
        }
        return false;
    }
    return true;
}

template <typename EncodeFn>
int32_t load_suffix_corpus_from_path(strix::SuffixTreeIndex& tree,
                                     const std::string& path_str,
                                     EncodeFn&& encode_fn,
                                     int32_t max_files = 200,
                                     size_t max_file_bytes = 512 * 1024) {
    namespace fs = std::filesystem;
    std::error_code ec;
    const fs::path root(path_str);
    if (!fs::exists(root, ec)) {
        return 0;
    }

    auto is_text_ext = [](const fs::path& p) -> bool {
        std::string ext = p.extension().string();
        for (char& ch : ext) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
        return ext == ".cs" || ext == ".cpp" || ext == ".cc" || ext == ".c" ||
               ext == ".h" || ext == ".hpp" || ext == ".py" || ext == ".js" ||
               ext == ".ts" || ext == ".md" || ext == ".comp" || ext == ".hlsl" ||
               ext == ".txt" || ext == ".json";
    };

    int32_t files_loaded = 0;
    auto ingest_file = [&](const fs::path& fp) {
        if (files_loaded >= max_files || tree.at_node_budget()) return;
        std::error_code fec;
        const auto fsz = fs::file_size(fp, fec);
        if (fec || fsz == 0 || fsz > max_file_bytes) return;
        std::ifstream ifs(fp, std::ios::binary);
        if (!ifs) return;
        std::string content(static_cast<size_t>(fsz), '\0');
        ifs.read(content.data(), static_cast<std::streamsize>(fsz));
        const auto nread = ifs.gcount();
        if (nread <= 0) return;
        content.resize(static_cast<size_t>(nread));
        // Skip binary files containing NUL bytes
        if (content.find('\0') != std::string::npos) return;
        const std::vector<int32_t> toks = encode_fn(content);
        if (!toks.empty()) {
            tree.append_sequence(toks.data(), static_cast<int32_t>(toks.size()), files_loaded + 1);
            tree.append_boundary();
            ++files_loaded;
        }
    };

    if (fs::is_regular_file(root, ec)) {
        ingest_file(root);
        return files_loaded;
    }
    if (fs::is_directory(root, ec)) {
        std::vector<fs::path> candidates;
        for (fs::recursive_directory_iterator it(root, fs::directory_options::skip_permission_denied, ec), end;
             it != end && !ec; it.increment(ec)) {
            if (it->is_regular_file(ec) && is_text_ext(it->path())) {
                candidates.push_back(it->path());
                if (candidates.size() >= static_cast<size_t>(max_files) * 4) break;
            }
        }
        std::sort(candidates.begin(), candidates.end());
        for (const auto& fp : candidates) {
            ingest_file(fp);
            if (files_loaded >= max_files || tree.at_node_budget()) break;
        }
    }
    return files_loaded;
}

struct LocalPreparedReq {
    uint64_t           req_seq    = 0;
    std::string        req_id;
    int64_t            created_ts = 0;
    ParsedTools        tools;
    bool               stream     = false;
    bool               logprobs   = false;
    int32_t            top_logprobs = 0;
    bool               thinking   = false;
    std::string        effort;
    std::string        prompt;
    double             raw_max_tok = -1.0;
    float              temp        = 0.0f;
    float              top_p       = 0.95f;
    int32_t            top_k       = 20;
    int32_t            max_think_tokens    = 0;
    bool               draft_mode          = false;
    bool               enable_thinking_eff = false;
    bool               raw_effort_empty    = false;
    std::vector<MediaPayload> media;
    std::string        media_err;
};

struct EncodedMediaBlock {
    bool               is_audio = false;
    int32_t            n_tokens = 0;
    std::vector<float> embeds;
};

bool encode_gemma4_media_blocks(const ServerContext& ctx,
                                const std::vector<MediaPayload>& media,
                                std::vector<EncodedMediaBlock>& out_blocks,
                                std::string& out_err) {
    out_blocks.clear();
    if (media.empty()) return true;
    for (const auto& mp : media) {
        if (mp.kind == MediaPayload::Kind::ImagePatches || mp.kind == MediaPayload::Kind::ImageRgb) {
            if (!ctx.gemma4_vision || !ctx.gemma4_vision->is_initialized()) {
                out_err = "Server has no Gemma 4 vision mmproj loaded (pass --mmproj <mmproj.gguf>)";
                return false;
            }
            const int32_t pin = ctx.gemma4_vision->patch_in_dim();
            int32_t gh = 0, gw = 0;
            std::vector<float> patches;
            const float* patch_ptr = nullptr;
            if (mp.kind == MediaPayload::Kind::ImagePatches) {
                gh = mp.dim0;
                gw = mp.dim1;
                if (static_cast<int32_t>(mp.data.size()) != gh * gw * pin) {
                    out_err = "image_patches element count mismatch with grid_h*grid_w*patch_in_dim";
                    return false;
                }
                patch_ptr = mp.data.data();
            } else {
                const int32_t ps = std::max(1, static_cast<int32_t>(std::lround(std::sqrt(static_cast<double>(pin / 3)))));
                if (ps * ps * 3 != pin) {
                    out_err = "Vision tower patch_in_dim is not 3*p*p";
                    return false;
                }
                // Resize RGB [w, h] to compact grid multiples of 3*ps (default 3x3 pooled => 3x6 = 2 tokens up to 12x12)
                const int32_t target_gh = std::max(3, std::min(12, ((mp.dim1 / ps + 2) / 3) * 3));
                const int32_t target_gw = std::max(3, std::min(12, ((mp.dim0 / ps + 2) / 3) * 3));
                const int32_t rw = target_gw * ps;
                const int32_t rh = target_gh * ps;
                patches.assign(static_cast<size_t>(target_gh * target_gw * pin), 0.0f);
                for (int32_t y = 0; y < rh; ++y) {
                    const float sy = (rh > 1 && mp.dim1 > 1) ? (static_cast<float>(y) * (mp.dim1 - 1) / (rh - 1)) : 0.0f;
                    const int32_t y0 = static_cast<int32_t>(sy);
                    const int32_t y1 = std::min(y0 + 1, mp.dim1 - 1);
                    const float fy = sy - y0;
                    for (int32_t x = 0; x < rw; ++x) {
                        const float sx = (rw > 1 && mp.dim0 > 1) ? (static_cast<float>(x) * (mp.dim0 - 1) / (rw - 1)) : 0.0f;
                        const int32_t x0 = static_cast<int32_t>(sx);
                        const int32_t x1 = std::min(x0 + 1, mp.dim0 - 1);
                        const float fx = sx - x0;
                        const int32_t py = y / ps, px = x / ps;
                        const int32_t iy = y % ps, ix = x % ps;
                        const size_t p_idx = static_cast<size_t>((py * target_gw + px) * pin + (iy * ps + ix) * 3);
                        for (int32_t c = 0; c < 3; ++c) {
                            const float v00 = mp.data[static_cast<size_t>((y0 * mp.dim0 + x0) * 3 + c)];
                            const float v01 = mp.data[static_cast<size_t>((y0 * mp.dim0 + x1) * 3 + c)];
                            const float v10 = mp.data[static_cast<size_t>((y1 * mp.dim0 + x0) * 3 + c)];
                            const float v11 = mp.data[static_cast<size_t>((y1 * mp.dim0 + x1) * 3 + c)];
                            const float top = v00 + (v01 - v00) * fx;
                            const float bot = v10 + (v11 - v10) * fx;
                            patches[p_idx + c] = top + (bot - top) * fy;
                        }
                    }
                }
                gh = target_gh;
                gw = target_gw;
                patch_ptr = patches.data();
            }
            EncodedMediaBlock blk;
            blk.is_audio = false;
            if (!ctx.gemma4_vision->encode(patch_ptr, gh, gw, blk.embeds, &out_err)) {
                return false;
            }
            blk.n_tokens = static_cast<int32_t>(blk.embeds.size() / static_cast<size_t>(ctx.gemma4_vision->out_dim()));
            out_blocks.push_back(std::move(blk));
        } else {
            if (!ctx.gemma4_audio || !ctx.gemma4_audio->is_initialized()) {
                out_err = "Server has no Gemma 4 audio mmproj loaded (pass --mmproj <mmproj.gguf>)";
                return false;
            }
            const int32_t mel_bins = ctx.gemma4_audio->mel_bins();
            int32_t num_frames = 0;
            std::vector<float> mel_buf;
            const float* mel_ptr = nullptr;
            if (mp.kind == MediaPayload::Kind::AudioMel) {
                num_frames = mp.dim0;
                if (mp.dim1 != mel_bins || static_cast<int32_t>(mp.data.size()) != num_frames * mel_bins) {
                    out_err = "input_audio mel_bins mismatch with loaded audio tower";
                    return false;
                }
                mel_ptr = mp.data.data();
            } else {
                // Lightweight Hann-windowed log-energy mel-band framing for 16-bit PCM WAV payloads
                const int32_t sr = std::max(1, mp.dim0);
                const int32_t win = std::max(16, (sr * 25) / 1000);
                const int32_t hop = std::max(8, (sr * 10) / 1000);
                num_frames = std::max(16, (static_cast<int32_t>(mp.data.size()) <= win) ? 16 : (1 + (static_cast<int32_t>(mp.data.size()) - win) / hop));
                mel_buf.assign(static_cast<size_t>(num_frames * mel_bins), -10.0f);
                const int32_t sub = std::max(1, win / mel_bins);
                for (int32_t t = 0; t < num_frames; ++t) {
                    const size_t base = static_cast<size_t>(t) * static_cast<size_t>(hop);
                    for (int32_t b = 0; b < mel_bins; ++b) {
                        double e = 1e-10;
                        const size_t s0 = base + static_cast<size_t>((b * win) / mel_bins);
                        for (int32_t k = 0; k < sub && s0 + k < mp.data.size(); ++k) {
                            const double v = mp.data[s0 + k];
                            e += v * v;
                        }
                        mel_buf[static_cast<size_t>(t * mel_bins + b)] = static_cast<float>(std::log(e / static_cast<double>(sub)));
                    }
                }
                mel_ptr = mel_buf.data();
            }
            EncodedMediaBlock blk;
            blk.is_audio = true;
            if (!ctx.gemma4_audio->encode(mel_ptr, num_frames, blk.embeds, &out_err)) {
                return false;
            }
            blk.n_tokens = static_cast<int32_t>(blk.embeds.size() / static_cast<size_t>(ctx.gemma4_audio->out_dim()));
            out_blocks.push_back(std::move(blk));
        }
    }
    return true;
}

bool encode_muse_glimmer_media_blocks(const ServerContext& ctx,
                                      const std::vector<MediaPayload>& media,
                                      std::vector<EncodedMediaBlock>& out_blocks,
                                      std::string& out_err) {
    out_blocks.clear();
    if (media.empty()) return true;
    if (!ctx.muse_glimmer_vision || !ctx.muse_glimmer_vision->is_initialized()) {
        out_err = "Server has no Muse-Glimmer vision mmproj loaded (pass --mmproj <mmproj.gguf>)";
        return false;
    }
    const auto& vt = *ctx.muse_glimmer_vision;
    for (const auto& mp : media) {
        if (mp.kind != MediaPayload::Kind::ImagePatches && mp.kind != MediaPayload::Kind::ImageRgb) {
            out_err = "Muse-Glimmer multimodal currently supports image payloads only";
            return false;
        }
        EncodedMediaBlock blk;
        blk.is_audio = false;
        if (mp.kind == MediaPayload::Kind::ImagePatches) {
            if (static_cast<int32_t>(mp.data.size()) != mp.dim0 * mp.dim1 * vt.patch_in_dim()) {
                out_err = "image_patches element count mismatch with grid_h*grid_w*patch_in_dim";
                return false;
            }
            if (!vt.encode_patches(mp.data.data(), mp.dim0, mp.dim1, blk.embeds, &out_err)) {
                return false;
            }
        } else {
            if (!vt.encode_rgb(mp.data.data(), mp.dim0, mp.dim1, blk.embeds, nullptr, nullptr, 0, &out_err)) {
                return false;
            }
        }
        blk.n_tokens = static_cast<int32_t>(blk.embeds.size() / static_cast<size_t>(vt.out_dim()));
        out_blocks.push_back(std::move(blk));
    }
    return true;
}

LocalPreparedReq prepare_local_chat_req(const ServerContext& ctx, const std::string& body) {
    LocalPreparedReq p;
    p.req_seq    = ++g_req_seq;
    p.req_id     = "chatcmpl-strix-" + std::to_string(p.req_seq);
    p.created_ts = static_cast<int64_t>(std::time(nullptr));

    auto msgs       = parse_messages_rich(body, &p.media_err);
    for (auto& m : msgs) {
        if (!m.media.empty()) {
            for (auto& mp : m.media) p.media.push_back(std::move(mp));
        }
    }
    p.tools         = parse_tools(body);
    p.stream        = get_json_bool(body, "stream", false);
    p.logprobs      = get_json_bool(body, "logprobs", false);
    p.top_logprobs  = p.logprobs
        ? strix::LogprobConfig::clamp_top_k(static_cast<int32_t>(get_json_num(body, "top_logprobs", 0.0)))
        : 0;

    p.raw_max_tok = get_json_num(body, "max_tokens", -1.0);
    if (p.raw_max_tok <= 0.0) {
        p.raw_max_tok = get_json_num(body, "max_completion_tokens", -1.0);
    }

    p.temp  = static_cast<float>(get_json_num(body, "temperature", 0.0));
    p.top_p = static_cast<float>(get_json_num(body, "top_p", 0.95));
    p.top_k = static_cast<int32_t>(get_json_num(body, "top_k", 20));

    bool has_en = false;
    p.thinking = get_json_bool(body, "enable_thinking", false, &has_en);
    std::string raw_eff = get_json_str(body, "reasoning_effort", "");
    std::string ctk_raw;
    if (find_top_level_value(body, "chat_template_kwargs", ctk_raw) && !ctk_raw.empty() && ctk_raw[0] == '{') {
        bool ctk_has_en = false;
        bool ctk_en = get_json_bool(ctk_raw, "enable_thinking", p.thinking, &ctk_has_en);
        if (ctk_has_en) { p.thinking = ctk_en; has_en = true; }
        std::string ctk_eff = get_json_str(ctk_raw, "reasoning_effort", "");
        if (!ctk_eff.empty()) raw_eff = ctk_eff;
    }

    bool draft_mode = false;
    (void)normalize_reasoning_effort(raw_eff, p.effort, draft_mode);
    p.raw_effort_empty = p.effort.empty();
    if (p.effort.empty()) {
        if (has_en && !p.thinking) {
            p.effort = "off";
        } else if (!ctx.default_effort.empty()) {
            p.effort = (has_en && p.thinking && ctx.default_effort == "off") ? "high" : ctx.default_effort;
        } else {
            p.effort = (has_en && p.thinking) ? "high" : "off";
        }
    } else if (has_en && !p.thinking) {
        p.effort   = "off";
        draft_mode = false;
    }
    p.draft_mode          = draft_mode;
    p.enable_thinking_eff = (p.effort != "off");

    bool has_budget = false;
    int32_t parsed_budget = 0;
    if (!parse_think_budget_from_obj(body, has_budget, parsed_budget)) {
        has_budget = false;
    }
    if (!has_budget) {
        std::string opts_raw;
        if (find_top_level_value(body, "options", opts_raw) && !opts_raw.empty() && opts_raw[0] == '{') {
            if (!parse_think_budget_from_obj(opts_raw, has_budget, parsed_budget)) {
                has_budget = false;
            }
        }
    }
    if (p.enable_thinking_eff) {
        p.max_think_tokens = has_budget ? parsed_budget : (draft_mode ? -1 : 0);
    } else {
        p.max_think_tokens = 0;
    }

    if (p.draft_mode && p.enable_thinking_eff) {
        apply_verified_draft_directive(msgs);
    }
    if (ctx.is_gemma4 && ctx.gemma4) {
        p.prompt = format_gemma4_chat_prompt(ctx.gemma4->tokenizer(), msgs, p.tools, p.effort, /*add_generation_prompt=*/true);
    } else if (ctx.is_dory2 && ctx.dory2) {
        p.prompt = format_qwen4_chat_prompt(msgs, p.tools, p.effort, /*add_generation_prompt=*/true);
    } else if (ctx.is_nemotron_h && ctx.nemotron_h) {
        p.prompt = format_nemotron_h_chat_prompt(msgs, p.tools, p.effort, /*add_generation_prompt=*/true);
    } else if (ctx.is_dense_gqa && ctx.dense_gqa) {
        std::vector<strix::ChatMessage> cmsgs;
        cmsgs.reserve(msgs.size());
        for (const auto& rm : msgs) cmsgs.push_back({rm.role, rm.content});
        std::string tools_joined;
        for (size_t ti = 0; ti < p.tools.compact_defs.size(); ++ti) {
            if (ti > 0) tools_joined += "\n";
            tools_joined += p.tools.compact_defs[ti];
        }
        p.prompt = ctx.dense_gqa->tokenizer().apply_chat_template(
            cmsgs, /*add_generation_prompt=*/true, p.enable_thinking_eff, tools_joined);
    } else {
#if STRIX_HAS_VULKAN
        p.prompt = ctx.engine.runner.is_nemochonk()
            ? format_nemochonk_chat_prompt(msgs, p.tools, p.effort, /*add_generation_prompt=*/true)
            : format_qwen4_chat_prompt(msgs, p.tools, p.effort, /*add_generation_prompt=*/true);
#else
        p.prompt.clear();
#endif
    }
    return p;
}

uint8_t expected_steer_tag(const ServerContext& ctx, bool enable_thinking_eff) {
    if (!ctx.steer_active.load()) return 0u;
    if (ctx.steer_thinking_only) return enable_thinking_eff ? 1u : 0u;
    return 1u;
}

int32_t compute_common_prefix(const std::vector<int32_t>& a, const std::vector<int32_t>& b) {
    const size_t n = std::min(a.size(), b.size());
    size_t i = 0;
    while (i < n && a[i] == b[i]) ++i;
    return static_cast<int32_t>(i);
}

// Pre-lock tokenization + AlignToLiveFrontier + WaitForSharedPrefix + short-request classification.
// Runs completely outside local_gpu_mu so tokenizer CPU work never blocks GPU decode!
bool prepare_and_coalesce_local_req(ServerContext&          ctx,
                                    const LocalPreparedReq& p,
                                    std::vector<int32_t>&   prompt_ids,
                                    int32_t&                out_max_tok,
                                    bool&                   out_is_short,
                                    std::string&            out_err_json) {
    if (ctx.is_gemma4 && ctx.gemma4) {
        prompt_ids = ctx.gemma4->tokenizer().encode(p.prompt, true);
        const int32_t max_ctx = ctx.gemma4->config().max_seq_len;
        if (static_cast<int32_t>(prompt_ids.size()) >= max_ctx - 8) {
            const std::string msg = "Prompt exceeds server context length ("
                                  + std::to_string(prompt_ids.size()) + " >= " + std::to_string(max_ctx) + ")";
            out_err_json = "{\"error\":{\"message\":\"" + json_escape(msg) + "\",\"type\":\"invalid_request_error\"}}";
            return false;
        }
        const int32_t rem = std::max<int32_t>(1, max_ctx - static_cast<int32_t>(prompt_ids.size()) - 8);
        out_max_tok = (p.raw_max_tok <= 0.0)
            ? std::min<int32_t>(32768, rem)
            : std::min<int32_t>(std::max<int32_t>(1, static_cast<int32_t>(p.raw_max_tok)), rem);
        out_is_short = (static_cast<int32_t>(prompt_ids.size()) <= 256 && out_max_tok <= 512);
        return true;
    }
    if (ctx.is_dory2 && ctx.dory2) {
        prompt_ids = ctx.dory2->tokenizer().encode(p.prompt, true);
        const int32_t max_ctx = ctx.dory2->config().max_seq_len;
        if (static_cast<int32_t>(prompt_ids.size()) >= max_ctx - 8) {
            const std::string msg = "Prompt exceeds server context length ("
                                  + std::to_string(prompt_ids.size()) + " >= " + std::to_string(max_ctx) + ")";
            out_err_json = "{\"error\":{\"message\":\"" + json_escape(msg) + "\",\"type\":\"invalid_request_error\"}}";
            return false;
        }
        const int32_t rem = std::max<int32_t>(1, max_ctx - static_cast<int32_t>(prompt_ids.size()) - 8);
        out_max_tok = (p.raw_max_tok <= 0.0)
            ? std::min<int32_t>(32768, rem)
            : std::min<int32_t>(std::max<int32_t>(1, static_cast<int32_t>(p.raw_max_tok)), rem);
        out_is_short = (static_cast<int32_t>(prompt_ids.size()) <= 256 && out_max_tok <= 512);
        return true;
    }
    if (ctx.is_nemotron_h && ctx.nemotron_h) {
        prompt_ids = ctx.nemotron_h->tokenizer().encode(p.prompt, true, ctx.nemotron_h->tokenizer().add_bos_token());
        const int32_t max_ctx = ctx.nemotron_h->config().max_seq_len;
        if (static_cast<int32_t>(prompt_ids.size()) >= max_ctx - 8) {
            const std::string msg = "Prompt exceeds server context length ("
                                  + std::to_string(prompt_ids.size()) + " >= " + std::to_string(max_ctx) + ")";
            out_err_json = "{\"error\":{\"message\":\"" + json_escape(msg) + "\",\"type\":\"invalid_request_error\"}}";
            return false;
        }
        const int32_t rem = std::max<int32_t>(1, max_ctx - static_cast<int32_t>(prompt_ids.size()) - 8);
        out_max_tok = (p.raw_max_tok <= 0.0)
            ? std::min<int32_t>(32768, rem)
            : std::min<int32_t>(std::max<int32_t>(1, static_cast<int32_t>(p.raw_max_tok)), rem);
        out_is_short = (static_cast<int32_t>(prompt_ids.size()) <= 256 && out_max_tok <= 512);
        return true;
    }
    if (ctx.is_dense_gqa && ctx.dense_gqa) {
        prompt_ids = ctx.dense_gqa->tokenizer().encode(p.prompt, true, ctx.dense_gqa->tokenizer().add_bos_token());
        const int32_t max_ctx = ctx.dense_gqa->config().max_seq_len;
        if (static_cast<int32_t>(prompt_ids.size()) >= max_ctx - 8) {
            const std::string msg = "Prompt exceeds server context length ("
                                  + std::to_string(prompt_ids.size()) + " >= " + std::to_string(max_ctx) + ")";
            out_err_json = "{\"error\":{\"message\":\"" + json_escape(msg) + "\",\"type\":\"invalid_request_error\"}}";
            return false;
        }
        const int32_t rem = std::max<int32_t>(1, max_ctx - static_cast<int32_t>(prompt_ids.size()) - 8);
        out_max_tok = (p.raw_max_tok <= 0.0)
            ? std::min<int32_t>(32768, rem)
            : std::min<int32_t>(std::max<int32_t>(1, static_cast<int32_t>(p.raw_max_tok)), rem);
        out_is_short = (static_cast<int32_t>(prompt_ids.size()) <= 256 && out_max_tok <= 512);
        return true;
    }

#if !STRIX_HAS_VULKAN
    (void)out_max_tok; (void)out_is_short;
    out_err_json = "{\"error\":{\"message\":\"Vulkan backend disabled (STRIX_HAS_VULKAN=0)\",\"type\":\"server_error\"}}";
    return false;
}
#else
    prompt_ids = ctx.engine.runner.tokenizer().encode(p.prompt, true);
    const int32_t max_ctx = ctx.engine.runner.config().max_seq_len;
    if (static_cast<int32_t>(prompt_ids.size()) >= max_ctx - 8) {
        const std::string msg = "Prompt exceeds server context length ("
                              + std::to_string(prompt_ids.size()) + " >= " + std::to_string(max_ctx) + ")";
        out_err_json = "{\"error\":{\"message\":\"" + json_escape(msg) + "\",\"type\":\"invalid_request_error\"}}";
        return false;
    }

    auto compute_max_tok = [&](size_t n_ids) -> int32_t {
        const int32_t rem = std::max<int32_t>(1, max_ctx - static_cast<int32_t>(n_ids) - 8);
        return (p.raw_max_tok <= 0.0)
            ? std::min<int32_t>(32768, rem)
            : std::min<int32_t>(std::max<int32_t>(1, static_cast<int32_t>(p.raw_max_tok)), rem);
    };

    out_max_tok = compute_max_tok(prompt_ids.size());
    const uint8_t want_tag = expected_steer_tag(ctx, p.enable_thinking_eff);
    const bool cache_ready = ctx.engine.enable_prefix_cache && ctx.engine.runner.prefix_cache_ready();

    if (cache_ready) {
        // 1. Align across any BPE seam mismatch against RAM/Disk checkpoints
        (void)ctx.engine.runner.align_to_live_frontier(prompt_ids, static_cast<int32_t>(want_tag));

        // 2. Align & optionally coalesce with an actively prefilling leader
        {
            std::unique_lock<std::mutex> lk(ctx.coord.mu);
            if (ctx.coord.leader.active && !ctx.coord.leader.done_prefill &&
                ctx.coord.leader.steer_tag == want_tag && !ctx.coord.leader.prompt_tokens.empty()) {
                const uint64_t leader_seq = ctx.coord.leader.req_seq;
                std::vector<int32_t> leader_toks = ctx.coord.leader.prompt_tokens;
                lk.unlock();
                (void)strix::align_tokens_to_candidate(ctx.engine.runner.tokenizer(),
                                                       prompt_ids, leader_toks, max_ctx - 8);
                lk.lock();

                if (ctx.coord.leader.active && !ctx.coord.leader.done_prefill &&
                    ctx.coord.leader.req_seq == leader_seq && ctx.coord.leader.steer_tag == want_tag) {
                    const int32_t common = compute_common_prefix(prompt_ids, ctx.coord.leader.prompt_tokens);
                    const int32_t best_cached = ctx.engine.runner.estimate_cached_prefix_len(
                        prompt_ids.data(), static_cast<int32_t>(prompt_ids.size()),
                        static_cast<int32_t>(want_tag));
                    const bool worthwhile = (common >= 512)
                                         && (common > ctx.coord.leader.prefilled_pos)
                                         && (common >= best_cached + 512 ||
                                             (common == static_cast<int32_t>(prompt_ids.size()) && common > best_cached));
                    if (worthwhile) {
                        auto& targets = ctx.coord.leader.share_targets;
                        if (std::find(targets.begin(), targets.end(), common) == targets.end()) {
                            targets.push_back(common);
                            std::sort(targets.begin(), targets.end());
                        }
                        std::printf("[strix-sched] req#%llu coalescing with leader req#%llu at common=%d/%zu (leader_pos=%d)\n",
                                    static_cast<unsigned long long>(p.req_seq),
                                    static_cast<unsigned long long>(leader_seq),
                                    common, prompt_ids.size(), ctx.coord.leader.prefilled_pos);
                        std::fflush(stdout);
                        ctx.coord.cv.wait_for(lk, std::chrono::milliseconds(20000), [&]() {
                            return !ctx.coord.leader.active
                                || ctx.coord.leader.req_seq != leader_seq
                                || ctx.coord.leader.done_prefill
                                || ctx.coord.leader.prefilled_pos >= common
                                || !g_running.load();
                        });
                    }
                }
            }
        }

        out_max_tok = compute_max_tok(prompt_ids.size());
        const int32_t best_cached = ctx.engine.runner.estimate_cached_prefix_len(
            prompt_ids.data(), static_cast<int32_t>(prompt_ids.size()),
            static_cast<int32_t>(want_tag));
        const int32_t np = static_cast<int32_t>(prompt_ids.size());
        const bool small_prompt = (np <= 256 && out_max_tok <= 512);
        const bool mostly_cached = (best_cached > 0 && best_cached * 5 >= np * 4 &&
                                    (np - best_cached) <= 512 && out_max_tok <= 2048);
        out_is_short = small_prompt || mostly_cached;
    } else {
        out_is_short = (static_cast<int32_t>(prompt_ids.size()) <= 256 && out_max_tok <= 512);
    }
    return true;
}
#endif

// Lock-order-safe RAII GPU lease (`local_gpu_mu` is ALWAYS locked outside `coord.mu`).
struct LocalGpuLease {
    ServerContext&               ctx;
    bool                         is_short = false;
    bool                         counted_waiting = false;
    std::unique_lock<std::mutex> gpu_lock;

    LocalGpuLease(ServerContext& c, bool short_req)
        : ctx(c), is_short(short_req), gpu_lock(c.local_gpu_mu, std::defer_lock) {
        if (is_short) {
            std::lock_guard<std::mutex> lk(ctx.coord.mu);
            ctx.coord.waiting_short += 1;
            counted_waiting = true;
        } else {
            std::unique_lock<std::mutex> lk(ctx.coord.mu);
            ctx.coord.cv.wait_for(lk, std::chrono::milliseconds(5000), [&]() {
                return (!ctx.coord.short_priority_active && !ctx.coord.leader_yielding) || !g_running.load();
            });
        }
        gpu_lock.lock();
        if (is_short) {
            std::lock_guard<std::mutex> lk(ctx.coord.mu);
            if (counted_waiting && ctx.coord.waiting_short > 0) {
                ctx.coord.waiting_short -= 1;
            }
            counted_waiting = false;
            if (ctx.coord.short_priority_active && ctx.coord.short_burst_remaining > 0) {
                ctx.coord.short_burst_remaining -= 1;
            }
        }
    }

    ~LocalGpuLease() {
        if (gpu_lock.owns_lock()) {
            gpu_lock.unlock();
        }
        if (is_short) {
            std::lock_guard<std::mutex> lk(ctx.coord.mu);
            if (counted_waiting && ctx.coord.waiting_short > 0) {
                ctx.coord.waiting_short -= 1;
            }
            if (ctx.coord.short_priority_active &&
                (ctx.coord.short_burst_remaining <= 0 || ctx.coord.waiting_short == 0)) {
                ctx.coord.short_priority_active = false;
            }
            ctx.coord.cv.notify_all();
        }
    }
};

#if STRIX_HAS_VULKAN
// Registers active prefill leader state & chunk-boundary yield/coalescing callbacks on StrixEngineImpl.
struct ScopedPrefillCoordinator {
    ServerContext&           ctx;
    const LocalPreparedReq&  req;
    LocalGpuLease&           lease;
    bool                     owns_leader = false;
    strix::PrefillCoordHook* prev_hook   = nullptr;
    strix::PrefillCoordHook  hook{};
    int32_t                  yields_done = 0;
    int32_t                  chunks_since_yield = 0;
    double                   total_yielded_ms = 0.0;

    ScopedPrefillCoordinator(ServerContext& c,
                             const LocalPreparedReq& p,
                             LocalGpuLease& l,
                             const std::vector<int32_t>& prompt_ids,
                             uint8_t steer_tag)
        : ctx(c), req(p), lease(l), prev_hook(c.engine.prefill_coord_hook) {
        {
            std::lock_guard<std::mutex> lk(ctx.coord.mu);
            // If another leader is temporarily yielded, preserve its active state & share_targets!
            if (!ctx.coord.leader_yielding && !ctx.coord.leader.active) {
                owns_leader                    = true;
                ctx.coord.leader.active        = true;
                ctx.coord.leader.done_prefill  = false;
                ctx.coord.leader.req_seq       = req.req_seq;
                ctx.coord.leader.steer_tag     = steer_tag;
                ctx.coord.leader.prefilled_pos = 0;
                ctx.coord.leader.total_prompt  = static_cast<int32_t>(prompt_ids.size());
                ctx.coord.leader.prompt_tokens = prompt_ids;
                ctx.coord.leader.share_targets.clear();
            }
        }
        if (!owns_leader) {
            ctx.engine.prefill_coord_hook = nullptr;
            return;
        }

        hook.full_prompt_tokens = &prompt_ids;
        hook.steer_tag          = steer_tag;
        hook.next_share_target = [this](int32_t cur_pos) -> int32_t {
            std::lock_guard<std::mutex> lk(ctx.coord.mu);
            if (!ctx.coord.leader.active || ctx.coord.leader.req_seq != req.req_seq) return 0;
            for (int32_t t : ctx.coord.leader.share_targets) {
                if (t > cur_pos) return t;
            }
            return 0;
        };
        hook.on_chunk_progress = [this](int32_t cur_pos, bool saved_ckpt) {
            std::lock_guard<std::mutex> lk(ctx.coord.mu);
            if (!ctx.coord.leader.active || ctx.coord.leader.req_seq != req.req_seq) return;
            ctx.coord.leader.prefilled_pos = cur_pos;
            const bool reached_end = (cur_pos >= ctx.coord.leader.total_prompt);
            if (reached_end) ctx.coord.leader.done_prefill = true;
            bool woke_target = reached_end;
            while (!ctx.coord.leader.share_targets.empty() &&
                   ctx.coord.leader.share_targets.front() <= cur_pos) {
                ctx.coord.leader.share_targets.erase(ctx.coord.leader.share_targets.begin());
                woke_target = true;
            }
            if (saved_ckpt || woke_target) {
                ctx.coord.cv.notify_all();
            }
        };
        hook.should_yield = [this](int32_t /*cur_pos*/, int32_t /*rem_tokens*/) -> bool {
            ++chunks_since_yield;
            if (yields_done >= 8 || total_yielded_ms >= 20000.0) return false;
            if (yields_done > 0 && chunks_since_yield < 2) return false;
            std::lock_guard<std::mutex> lk(ctx.coord.mu);
            return ctx.coord.waiting_short > 0;
        };
        hook.yield_and_wait_resume = [this]() {
            const auto y0 = std::chrono::steady_clock::now();
            {
                std::lock_guard<std::mutex> lk(ctx.coord.mu);
                if (ctx.coord.waiting_short <= 0) return;
                ctx.coord.short_priority_active = true;
                ctx.coord.leader_yielding       = true;
                ctx.coord.short_burst_remaining = std::min<int32_t>(ctx.coord.waiting_short, 2);
                ctx.coord.cv.notify_all();
            }
            lease.gpu_lock.unlock();
            {
                std::unique_lock<std::mutex> lk(ctx.coord.mu);
                ctx.coord.cv.wait_for(lk, std::chrono::milliseconds(5000), [&]() {
                    return !ctx.coord.short_priority_active || !g_running.load();
                });
                ctx.coord.short_priority_active = false;
            }
            lease.gpu_lock.lock();
            {
                std::lock_guard<std::mutex> lk(ctx.coord.mu);
                ctx.coord.leader_yielding = false;
                ctx.coord.cv.notify_all();
            }
            try_update_thinking_steering(ctx.engine.runner, ctx.steer_thinking_only, ctx.steer_prev_paused,
                                         !req.enable_thinking_eff);
            ++yields_done;
            chunks_since_yield = 0;
            const double yms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - y0).count();
            total_yielded_ms += yms;
            std::printf("[strix-sched] leader req#%llu yielded at pos=%d for %.1fms (yield #%d)\n",
                        static_cast<unsigned long long>(req.req_seq),
                        ctx.engine.runner.current_pos(), yms, yields_done);
            std::fflush(stdout);
        };

        ctx.engine.prefill_coord_hook = &hook;
    }

    ~ScopedPrefillCoordinator() {
        ctx.engine.prefill_coord_hook = prev_hook;
        if (!owns_leader) return;
        std::lock_guard<std::mutex> lk(ctx.coord.mu);
        if (ctx.coord.leader.req_seq == req.req_seq) {
            ctx.coord.leader.active        = false;
            ctx.coord.leader.done_prefill  = true;
            ctx.coord.leader.prompt_tokens.clear();
            ctx.coord.leader.share_targets.clear();
        }
        ctx.coord.leader_yielding = false;
        ctx.coord.cv.notify_all();
    }
};
#endif

// Compile Pillar 25 grammar constraint (using global LRU-64 cache) BEFORE acquiring local_gpu_mu
// so invalid schemas / unsupported keywords / recursion depth > 16 fail fast with HTTP 400.
bool compile_local_request_grammar(const ServerContext& ctx,
                                   const std::string& body,
                                   bool enable_thinking_eff,
                                   std::unique_ptr<strix::GrammarConstraint>& out_gc,
                                   int& out_status,
                                   std::string& out_err_json) {
    out_gc.reset();
    out_status = 200;
    out_err_json.clear();

#if STRIX_HAS_VULKAN
    const bool is_nc = !ctx.is_gemma4 && !ctx.is_dory2 && !ctx.is_nemotron_h && !ctx.is_dense_gqa &&
                       ctx.engine.runner.is_nemochonk();
#else
    const bool is_nc = false;
#endif
    strix::server::ServerGrammarSpec gspec{};
    if (!strix::server::parse_chat_grammar_request(
            body, enable_thinking_eff, ctx.is_gemma4, is_nc, gspec, out_status, out_err_json)) {
        return false;
    }
    if (!gspec.enabled) return true;

    const strix::Qwen4Tokenizer* tok_ptr = nullptr;
    std::string tok_id;
    if (ctx.is_gemma4 && ctx.gemma4) {
        tok_ptr = &ctx.gemma4->tokenizer();
        tok_id  = "gemma4:" + ctx.gemma4_model_name;
    } else if (ctx.is_dense_gqa && ctx.dense_gqa) {
        tok_ptr = &ctx.dense_gqa->tokenizer();
        tok_id  = "dense_gqa:" + ctx.dense_gqa_model_name;
    } else if (ctx.is_dory2 || ctx.is_nemotron_h) {
        out_status   = 400;
        out_err_json = strix::server::make_openai_error_json(
            "Grammar-constrained decoding is not supported on the active runner architecture",
            "invalid_request_error", "grammar_unsupported_runner");
        return false;
    } else {
#if STRIX_HAS_VULKAN
        tok_ptr = &ctx.engine.runner.tokenizer();
        tok_id  = is_nc ? "nemochonk" : "qwen4";
#else
        out_status   = 500;
        out_err_json = strix::server::make_openai_error_json(
            "Active runner backend unavailable for grammar compilation", "server_error", "grammar_backend_error");
        return false;
#endif
    }

    return strix::server::compile_server_grammar_for_tokenizer(
        *tok_ptr, tok_id, gspec, out_gc, out_status, out_err_json);
}

// Create an RAII scope guard that binds `gc` to the active runner under `local_gpu_mu`
// and ALWAYS detaches nullptr + frees the grammar on scope exit (normal, error, or disconnect).
strix::server::ScopedRunnerGrammarGuard attach_local_request_grammar(
    ServerContext& ctx,
    std::unique_ptr<strix::GrammarConstraint> gc) {
    if (!gc) return {};
    return strix::server::ScopedRunnerGrammarGuard(
        std::move(gc),
        [&ctx](strix::GrammarConstraint* ptr) {
            if (ctx.is_gemma4 && ctx.gemma4) {
                ctx.gemma4->set_grammar(ptr);
            } else if (ctx.is_dense_gqa && ctx.dense_gqa) {
                ctx.dense_gqa->set_grammar(ptr);
            }
#if STRIX_HAS_VULKAN
            else if (!ctx.is_dory2 && !ctx.is_nemotron_h) {
                ctx.engine.grammar       = ptr;
                ctx.engine.grammar_state = ptr ? ptr->initial_state() : strix::GrammarConstraint::kInvalidState;
                ctx.engine.speculator.set_grammar(ptr, ctx.engine.grammar_state);
            }
#endif
        });
}

// Run a buffered (non-streaming) local chat completion under local_gpu_mu (used by both HTTP and /v1/team/dispatch).
strix::team::LocalChatResult run_local_chat_buffered(ServerContext&     ctx,
                                                     const std::string& body,
                                                     const std::string& member_id_log) {
    strix::team::LocalChatResult out;
    LocalPreparedReq p = prepare_local_chat_req(ctx, body);
    if (!p.media_err.empty()) {
        out.ok            = false;
        out.status_code   = 400;
        out.error         = p.media_err;
        out.response_json = "{\"error\":{\"message\":\"" + json_escape(p.media_err) + "\",\"type\":\"invalid_request_error\"}}";
        return out;
    }

    std::unique_ptr<strix::GrammarConstraint> compiled_grammar;
    {
        int gstatus = 200;
        std::string gerr_json;
        if (!compile_local_request_grammar(ctx, body, p.enable_thinking_eff, compiled_grammar, gstatus, gerr_json)) {
            out.ok            = false;
            out.status_code   = gstatus;
            out.error         = "Grammar constraint compilation failed";
            out.response_json = std::move(gerr_json);
            return out;
        }
    }

    std::vector<EncodedMediaBlock> encoded_media;
    if (ctx.is_gemma4 && !p.media.empty()) {
        std::string merr;
        if (!encode_gemma4_media_blocks(ctx, p.media, encoded_media, merr)) {
            out.ok            = false;
            out.status_code   = 400;
            out.error         = merr;
            out.response_json = "{\"error\":{\"message\":\"" + json_escape(merr) + "\",\"type\":\"invalid_request_error\"}}";
            return out;
        }
    } else if (ctx.is_dense_gqa && !p.media.empty()) {
        std::string merr;
        if (!encode_muse_glimmer_media_blocks(ctx, p.media, encoded_media, merr)) {
            out.ok            = false;
            out.status_code   = 400;
            out.error         = merr;
            out.response_json = "{\"error\":{\"message\":\"" + json_escape(merr) + "\",\"type\":\"invalid_request_error\"}}";
            return out;
        }
    }

    strix::server::Dory2RequestControls dory2_ctrl{};
    if (ctx.is_dory2 && ctx.dory2) {
        int dstatus = 200;
        std::string derr_json;
        if (!strix::server::parse_dory2_request_controls(
                body, ctx.dory2->config().num_loops, ctx.dory2->config().max_loops,
                dory2_ctrl, dstatus, derr_json)) {
            out.ok            = false;
            out.status_code   = dstatus;
            out.error         = "Invalid Dory 2.0 loop_count parameters";
            out.response_json = std::move(derr_json);
            return out;
        }
    }

    std::vector<int32_t> prompt_ids;
    int32_t max_tok = 0;
    bool is_short = false;
    std::string err_json;
    if (!prepare_and_coalesce_local_req(ctx, p, prompt_ids, max_tok, is_short, err_json)) {
        out.ok            = false;
        out.status_code   = 400;
        out.error         = "Prompt exceeds server context length";
        out.response_json = std::move(err_json);
        return out;
    }

    LocalGpuLease lease(ctx, is_short);
    auto grammar_guard = attach_local_request_grammar(ctx, std::move(compiled_grammar));
    std::string dory2_guard_err;
    strix::server::ScopedDory2LoopGuard<strix::Dory2Runner> dory2_guard(
        (ctx.is_dory2 && ctx.dory2) ? ctx.dory2.get() : nullptr, dory2_ctrl, &dory2_guard_err);
    if (!dory2_guard.ok()) {
        out.ok            = false;
        out.status_code   = 400;
        out.error         = dory2_guard_err.empty() ? "Failed to apply Dory 2.0 loop_count" : dory2_guard_err;
        out.response_json = strix::server::make_openai_error_json(out.error, "invalid_request_error", "dory2_loop_error");
        return out;
    }
#if STRIX_HAS_VULKAN
    if (!ctx.is_gemma4 && !ctx.is_dory2 && !ctx.is_nemotron_h && !ctx.is_dense_gqa) {
        try_update_thinking_steering(ctx.engine.runner, ctx.steer_thinking_only, ctx.steer_prev_paused,
                                     !p.enable_thinking_eff);
    }

    const int32_t max_ctx = (ctx.is_gemma4 && ctx.gemma4)
        ? ctx.gemma4->config().max_seq_len
        : ((ctx.is_dory2 && ctx.dory2)
            ? ctx.dory2->config().max_seq_len
            : ((ctx.is_nemotron_h && ctx.nemotron_h)
                ? ctx.nemotron_h->config().max_seq_len
                : ((ctx.is_dense_gqa && ctx.dense_gqa)
                    ? ctx.dense_gqa->config().max_seq_len
                    : ctx.engine.runner.config().max_seq_len)));
    if (!ctx.is_gemma4 && !ctx.is_dory2 && !ctx.is_nemotron_h && !ctx.is_dense_gqa && ctx.engine.enable_prefix_cache && ctx.engine.runner.prefix_cache_ready()) {
        if (ctx.engine.runner.align_to_live_frontier(prompt_ids, static_cast<int32_t>(ctx.engine.runner.prefix_steer_tag()))) {
            const int32_t rem = std::max<int32_t>(1, max_ctx - static_cast<int32_t>(prompt_ids.size()) - 8);
            max_tok = (p.raw_max_tok <= 0.0)
                ? std::min<int32_t>(32768, rem)
                : std::min<int32_t>(std::max<int32_t>(1, static_cast<int32_t>(p.raw_max_tok)), rem);
        }
    }
#else
    const int32_t max_ctx = (ctx.is_gemma4 && ctx.gemma4)
        ? ctx.gemma4->config().max_seq_len
        : ((ctx.is_dory2 && ctx.dory2)
            ? ctx.dory2->config().max_seq_len
            : ((ctx.is_dense_gqa && ctx.dense_gqa) ? ctx.dense_gqa->config().max_seq_len : 0));
#endif

    strix_gen_params_t gp{};
    gp.max_tokens       = max_tok;
    gp.temperature      = p.temp;
    gp.top_k            = p.top_k;
    gp.top_p            = p.top_p;
    gp.enable_thinking  = p.enable_thinking_eff ? 1 : 0;
    gp.max_think_tokens = p.max_think_tokens;

    strix_metrics_t metrics{};
    std::string full_text;
    full_text.reserve(static_cast<size_t>(std::max<int32_t>(64, max_tok)) * 6 + 256);
    auto cb = [](int32_t /*tok*/, const char* piece, void* ud) -> int {
        static_cast<std::string*>(ud)->append(piece);
        return 0;
    };
    strix::LogprobConfig lp_cfg{};
    lp_cfg.enabled      = p.logprobs;
    lp_cfg.top_logprobs = p.top_logprobs;
    std::vector<strix::TokenLogprobRecord> lp_records;
    if (p.logprobs) {
        lp_records.reserve(static_cast<size_t>(std::min<int32_t>(std::max<int32_t>(16, max_tok), 4096)));
    }
    auto lp_cb = [](const strix::TokenLogprobRecord& rec, void* ud) {
        static_cast<std::vector<strix::TokenLogprobRecord>*>(ud)->push_back(rec);
    };
    const strix::LogprobConfig* lp_cfg_ptr = p.logprobs ? &lp_cfg : nullptr;
    strix::TokenLogprobCallback lp_cb_ptr  = p.logprobs ? lp_cb : nullptr;
    void*                       lp_ud_ptr  = p.logprobs ? &lp_records : nullptr;
    bool                        lp_supported = false;

    if (ctx.is_gemma4 && ctx.gemma4) {
        lp_supported = true;
        if (!encoded_media.empty()) {
            ctx.gemma4->reset();
            int32_t mpos = 0;
            std::string merr;
            for (const auto& blk : encoded_media) {
                const bool ok_m = blk.is_audio
                    ? ctx.gemma4->encode_audio_tokens(blk.embeds.data(), blk.n_tokens, mpos, &merr)
                    : ctx.gemma4->encode_image_tokens(blk.embeds.data(), blk.n_tokens, mpos, &merr);
                if (!ok_m) {
                    out.ok = false;
                    out.status_code = 400;
                    out.error = merr;
                    out.response_json = "{\"error\":{\"message\":\"" + json_escape(merr) + "\",\"type\":\"invalid_request_error\"}}";
                    return out;
                }
                mpos += blk.n_tokens;
            }
            ctx.gemma4->generate_continuation(prompt_ids.data(), static_cast<int32_t>(prompt_ids.size()), gp, cb, &full_text, &metrics, lp_cfg_ptr, lp_cb_ptr, lp_ud_ptr);
        } else {
            ctx.gemma4->generate(prompt_ids.data(), static_cast<int32_t>(prompt_ids.size()), gp, cb, &full_text, &metrics, lp_cfg_ptr, lp_cb_ptr, lp_ud_ptr);
        }
    } else if (ctx.is_dory2 && ctx.dory2) {
        ctx.dory2->generate(prompt_ids.data(), static_cast<int32_t>(prompt_ids.size()), gp, cb, &full_text, &metrics);
    } else if (ctx.is_nemotron_h && ctx.nemotron_h) {
        if (ctx.nemotron_h->is_device_lost()) {
            out.ok            = false;
            out.status_code   = 503;
            out.error         = "Vulkan GPU device lost (VK_ERROR_DEVICE_LOST)";
            out.response_json = "{\"error\":{\"message\":\"Vulkan GPU device lost (VK_ERROR_DEVICE_LOST); restart required\",\"type\":\"server_error\"}}";
            return out;
        }
        const int32_t gen_rc = ctx.nemotron_h->generate(prompt_ids.data(), static_cast<int32_t>(prompt_ids.size()), gp, cb, &full_text, &metrics);
        if (ctx.nemotron_h->is_device_lost() || gen_rc < 0) {
            out.ok            = false;
            out.status_code   = 503;
            out.error         = ctx.nemotron_h->is_device_lost()
                ? "Vulkan GPU device lost (VK_ERROR_DEVICE_LOST)"
                : "Inference generation failed";
            out.response_json = "{\"error\":{\"message\":\"" + json_escape(out.error) + "\",\"type\":\"server_error\"}}";
            return out;
        }
    } else if (ctx.is_dense_gqa && ctx.dense_gqa) {
        lp_supported = true;
        int32_t gen_rc = -1;
        if (!encoded_media.empty()) {
            ctx.dense_gqa->reset();
            int32_t mpos = 0;
            std::string merr;
            for (const auto& blk : encoded_media) {
                if (!ctx.dense_gqa->encode_image_tokens(blk.embeds.data(), blk.n_tokens, mpos, &merr)) {
                    out.ok = false;
                    out.status_code = 400;
                    out.error = merr;
                    out.response_json = "{\"error\":{\"message\":\"" + json_escape(merr) + "\",\"type\":\"invalid_request_error\"}}";
                    return out;
                }
                mpos += blk.n_tokens;
            }
            gen_rc = ctx.dense_gqa->generate_continuation(
                prompt_ids.data(), static_cast<int32_t>(prompt_ids.size()),
                gp, cb, &full_text, &metrics, lp_cfg_ptr, lp_cb_ptr, lp_ud_ptr);
        } else {
            gen_rc = ctx.dense_gqa->generate(
                prompt_ids.data(), static_cast<int32_t>(prompt_ids.size()),
                gp, cb, &full_text, &metrics, lp_cfg_ptr, lp_cb_ptr, lp_ud_ptr);
        }
        if (gen_rc < 0) {
            out.ok            = false;
            out.status_code   = 500;
            out.error         = "DenseGqa inference generation failed";
            out.response_json = "{\"error\":{\"message\":\"DenseGqa inference generation failed\",\"type\":\"server_error\"}}";
            return out;
        }
    } else {
#if STRIX_HAS_VULKAN
        lp_supported = true;
        if (ctx.engine.runner.is_device_lost()) {
            out.ok            = false;
            out.status_code   = 503;
            out.error         = "Vulkan GPU device lost (VK_ERROR_DEVICE_LOST)";
            out.response_json = "{\"error\":{\"message\":\"Vulkan GPU device lost (VK_ERROR_DEVICE_LOST); restart required\",\"type\":\"server_error\"}}";
            return out;
        }
        ScopedPrefillCoordinator coord_guard(ctx, p, lease, prompt_ids, ctx.engine.runner.prefix_steer_tag());
        const int32_t gen_rc = ctx.engine.generate(prompt_ids.data(), static_cast<int32_t>(prompt_ids.size()), gp, cb, &full_text, &metrics, lp_cfg_ptr, lp_cb_ptr, lp_ud_ptr);
        if (ctx.engine.runner.is_device_lost() || gen_rc < 0) {
            out.ok            = false;
            out.status_code   = 503;
            out.error         = ctx.engine.runner.is_device_lost()
                ? "Vulkan GPU device lost (VK_ERROR_DEVICE_LOST)"
                : "Inference generation failed";
            out.response_json = "{\"error\":{\"message\":\"" + json_escape(out.error) + "\",\"type\":\"server_error\"}}";
            return out;
        }
#else
        (void)lease;
        out.ok = false;
        out.status_code = 500;
        out.error = "Vulkan backend disabled";
        out.response_json = "{\"error\":{\"message\":\"Vulkan backend disabled\",\"type\":\"server_error\"}}";
        return out;
#endif
    }
    const size_t rem_utf8 = trailing_incomplete_utf8_len(full_text);
    if (rem_utf8 > 0 && rem_utf8 <= full_text.size()) {
        full_text.resize(full_text.size() - rem_utf8);
    }
#if STRIX_HAS_VULKAN
    const int32_t cache_n  = (ctx.is_gemma4 || ctx.is_dory2 || ctx.is_nemotron_h || ctx.is_dense_gqa) ? 0 : ctx.engine.last_cache_n;
#else
    const int32_t cache_n  = 0;
#endif
    const int32_t prompt_n = std::max<int32_t>(0, metrics.prompt_tokens - cache_n);

#if STRIX_HAS_VULKAN
    auto parsed = ctx.is_gemma4
        ? parse_gemma4_response(full_text, p.req_seq)
        : ((ctx.is_dory2 || ctx.is_nemotron_h || ctx.is_dense_gqa)
            ? parse_qwen4_response(full_text, p.tools.param_types, p.req_seq)
            : (ctx.engine.runner.is_nemochonk()
                ? parse_nemochonk_response(full_text, p.req_seq)
                : parse_qwen4_response(full_text, p.tools.param_types, p.req_seq)));
#else
    auto parsed = (ctx.is_dory2 || ctx.is_nemotron_h || ctx.is_dense_gqa)
        ? parse_qwen4_response(full_text, p.tools.param_types, p.req_seq)
        : parse_gemma4_response(full_text, p.req_seq);
#endif
    if (const size_t rem_c = trailing_incomplete_utf8_len(parsed.content); rem_c > 0 && rem_c <= parsed.content.size()) {
        parsed.content.resize(parsed.content.size() - rem_c);
    }
    if (const size_t rem_r = trailing_incomplete_utf8_len(parsed.reasoning_content); rem_r > 0 && rem_r <= parsed.reasoning_content.size()) {
        parsed.reasoning_content.resize(parsed.reasoning_content.size() - rem_r);
    }
    if (ctx.is_nemotron_h && p.enable_thinking_eff && parsed.reasoning_content.empty() &&
        full_text.find("</think>") == std::string::npos && !parsed.content.empty()) {
        parsed.reasoning_content = std::move(parsed.content);
        parsed.content.clear();
    }

#if STRIX_HAS_VULKAN
    const std::string model_id_str = ctx.is_gemma4
        ? ctx.gemma4_model_name
        : (ctx.is_dory2
            ? ctx.dory2_model_name
            : (ctx.is_nemotron_h
                ? ctx.nemotron_h_model_name
                : (ctx.is_dense_gqa
                    ? ctx.dense_gqa_model_name
                    : std::string(ctx.engine.runner.is_nemochonk() ? "nemochonk-nano-95b-a7b" : "qwen4-35b-a3b"))));
#else
    const std::string model_id_str = ctx.is_dory2
        ? ctx.dory2_model_name
        : (ctx.is_nemotron_h
            ? ctx.nemotron_h_model_name
            : (ctx.is_dense_gqa ? ctx.dense_gqa_model_name : ctx.gemma4_model_name));
#endif
    const char* model_id = model_id_str.c_str();
    std::ostringstream js;
    js << "{\"id\":\"" << p.req_id << "\",\"object\":\"chat.completion\",\"created\":" << p.created_ts
       << ",\"model\":\"" << model_id << "\",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":\""
       << json_escape(parsed.content) << "\"";
    if (!parsed.reasoning_content.empty()) {
        js << ",\"reasoning_content\":\"" << json_escape(parsed.reasoning_content) << "\"";
    }
    if (!parsed.tool_calls.empty()) {
        js << ",\"tool_calls\":[";
        for (size_t i = 0; i < parsed.tool_calls.size(); ++i) {
            if (i > 0) js << ",";
            js << "{\"id\":\"" << json_escape(parsed.tool_calls[i].id)
               << "\",\"type\":\"function\",\"function\":{\"name\":\""
               << json_escape(parsed.tool_calls[i].name) << "\",\"arguments\":\""
               << json_escape(parsed.tool_calls[i].arguments) << "\"}}";
        }
        js << "]";
    }
    const bool hit_limit = (metrics.generated_tokens >= gp.max_tokens)
                        || (static_cast<int32_t>(prompt_ids.size()) + metrics.generated_tokens >= max_ctx - 8);
    const std::string finish_reason = !parsed.tool_calls.empty()
        ? "tool_calls"
        : (hit_limit ? "length" : "stop");
    js << "}";
    if (p.logprobs && lp_supported) {
        auto decode_tok_piece = [&](int32_t tid) -> std::string {
            if (ctx.is_gemma4 && ctx.gemma4) {
                return ctx.gemma4->tokenizer().decode_token(tid, /*skip_special=*/false);
            }
            if (ctx.is_dense_gqa && ctx.dense_gqa) {
                return ctx.dense_gqa->tokenizer().decode_token(tid, /*skip_special=*/false);
            }
#if STRIX_HAS_VULKAN
            return ctx.engine.runner.tokenizer().decode_token(tid, /*skip_special=*/false);
#else
            return {};
#endif
        };
        js << ",\"logprobs\":{\"content\":[";
        for (size_t i = 0; i < lp_records.size(); ++i) {
            if (i > 0) js << ',';
            strix::append_token_logprob_entry_json(js, lp_records[i], decode_tok_piece, json_escape);
        }
        js << "]}";
    }
    js << ",\"finish_reason\":\"" << finish_reason << "\"}],"
       << "\"usage\":{\"prompt_tokens\":" << metrics.prompt_tokens
       << ",\"completion_tokens\":" << metrics.generated_tokens
       << ",\"total_tokens\":" << (metrics.prompt_tokens + metrics.generated_tokens)
       << ",\"prompt_tokens_details\":{\"cached_tokens\":" << cache_n << "}},"
       << "\"timings\":{\"prompt_n\":" << prompt_n
       << ",\"predicted_n\":" << metrics.generated_tokens
       << ",\"prompt_ms\":" << metrics.prefill_ms
       << ",\"predicted_ms\":" << metrics.decode_ms
       << ",\"prompt_per_second\":" << metrics.prefill_tok_per_sec
       << ",\"predicted_per_second\":" << metrics.decode_tok_per_sec
       << ",\"mtp_rounds\":" << metrics.mtp_rounds
       << ",\"mtp_accepted_tokens\":" << metrics.mtp_accepted_tokens
       << ",\"mtp_mean_accept_len\":" << metrics.mtp_mean_accept_len
       << ",\"mtp_accept_rate\":" << metrics.mtp_accept_rate
       << ",\"cache_n\":" << cache_n << "}";
    if (ctx.is_dory2 && ctx.dory2) {
        const auto& dc = ctx.dory2->config();
        const auto& ds = ctx.dory2->adaptive_stats();
        js << ",\"dory2\":{\"loop_count\":" << dc.num_loops
           << ",\"max_loops\":" << dc.max_loops
           << ",\"clamped\":" << (dory2_ctrl.clamped ? "true" : "false")
           << ",\"kv_cache_mode\":\"" << strix::dory2_kv_cache_mode_name(dc.kv_cache_mode) << "\""
           << ",\"avg_loops\":" << ds.avg_loops() << "}";
    }
    js << "}";

    if (ctx.is_gemma4) {
        const std::string tag = member_id_log.empty() ? "" : (" [" + member_id_log + "]");
        std::printf("[strix-serve]%s req#%llu arch=gemma4 prompt=%d pp=%.1f t/s gen=%d tg=%.1f t/s ttft=%.0fms mtp=%lld/%lld(%.1f%%) finish=%s\n",
                    tag.c_str(), static_cast<unsigned long long>(p.req_seq),
                    metrics.prompt_tokens, metrics.prefill_tok_per_sec,
                    metrics.generated_tokens, metrics.decode_tok_per_sec,
                    metrics.prefill_ms,
                    static_cast<long long>(metrics.mtp_accepted_tokens),
                    static_cast<long long>(metrics.mtp_rounds),
                    metrics.mtp_accept_rate * 100.0,
                    finish_reason.c_str());
        std::fflush(stdout);
    } else if (ctx.is_dory2 && ctx.dory2) {
        const std::string tag = member_id_log.empty() ? "" : (" [" + member_id_log + "]");
        std::printf("[strix-serve]%s req#%llu arch=dory2(K=%d,%s) prompt=%d pp=%.1f t/s gen=%d tg=%.1f t/s ttft=%.0fms finish=%s\n",
                    tag.c_str(), static_cast<unsigned long long>(p.req_seq),
                    ctx.dory2->config().num_loops,
                    strix::dory2_kv_cache_mode_name(ctx.dory2->config().kv_cache_mode),
                    metrics.prompt_tokens, metrics.prefill_tok_per_sec,
                    metrics.generated_tokens, metrics.decode_tok_per_sec,
                    metrics.prefill_ms, finish_reason.c_str());
        std::fflush(stdout);
    } else if (ctx.is_nemotron_h && ctx.nemotron_h) {
        const std::string tag = member_id_log.empty() ? "" : (" [" + member_id_log + "]");
        std::printf("[strix-serve]%s req#%llu arch=%s prompt=%d pp=%.1f t/s gen=%d tg=%.1f t/s ttft=%.0fms finish=%s\n",
                    tag.c_str(), static_cast<unsigned long long>(p.req_seq),
                    ctx.nemotron_h->config().arch_name.c_str(),
                    metrics.prompt_tokens, metrics.prefill_tok_per_sec,
                    metrics.generated_tokens, metrics.decode_tok_per_sec,
                    metrics.prefill_ms, finish_reason.c_str());
        std::fflush(stdout);
    } else if (ctx.is_dense_gqa && ctx.dense_gqa) {
        const std::string tag = member_id_log.empty() ? "" : (" [" + member_id_log + "]");
        std::printf("[strix-serve]%s req#%llu arch=%s(%s) prompt=%d pp=%.1f t/s gen=%d tg=%.1f t/s ttft=%.0fms spec=%lld/%lld(%.0f%%) finish=%s\n",
                    tag.c_str(), static_cast<unsigned long long>(p.req_seq),
                    ctx.dense_gqa->config().arch_name.c_str(),
                    ctx.dense_gqa->execution_backend(),
                    metrics.prompt_tokens, metrics.prefill_tok_per_sec,
                    metrics.generated_tokens, metrics.decode_tok_per_sec,
                    metrics.prefill_ms,
                    static_cast<long long>(metrics.mtp_accepted_tokens),
                    static_cast<long long>(metrics.mtp_rounds),
                    metrics.mtp_accept_rate * 100.0,
                    finish_reason.c_str());
        std::fflush(stdout);
    } else {
#if STRIX_HAS_VULKAN
        log_local_req_stats(p.req_seq, metrics, cache_n, ctx.engine.speculator, finish_reason, member_id_log,
                            &ctx.engine.runner.expert_memory_manager());
#endif
    }

    out.ok            = true;
    out.status_code   = 200;
    out.response_json = js.str();
    return out;
}

// Handle a local /v1/chat/completions HTTP/StrixLink request (both SSE streaming and non-streaming).
bool handle_local_chat_http(ServerContext&      ctx,
                            const ResponseSink& sink,
                            const std::string&  body,
                            const std::string&  member_id_hdr,
                            int*                out_completion_tokens = nullptr) {
    const bool stream = get_json_bool(body, "stream", false);
    if (!stream) {
        const auto lr = run_local_chat_buffered(ctx, body, member_id_hdr);
        if (out_completion_tokens) {
            std::string usage_raw;
            if (find_top_level_value(lr.response_json, "usage", usage_raw) && !usage_raw.empty()) {
                *out_completion_tokens = static_cast<int>(get_json_num(usage_raw, "completion_tokens", 0.0));
            }
        }
        sink.send_json(lr.status_code, lr.response_json, member_id_hdr);
        return lr.ok;
    }

    LocalPreparedReq p = prepare_local_chat_req(ctx, body);
    if (!p.media_err.empty()) {
        sink.send_json(400, "{\"error\":{\"message\":\"" + json_escape(p.media_err) + "\",\"type\":\"invalid_request_error\"}}", member_id_hdr);
        return false;
    }
    std::unique_ptr<strix::GrammarConstraint> compiled_grammar;
    {
        int gstatus = 200;
        std::string gerr_json;
        if (!compile_local_request_grammar(ctx, body, p.enable_thinking_eff, compiled_grammar, gstatus, gerr_json)) {
            sink.send_json(gstatus, gerr_json, member_id_hdr);
            return false;
        }
    }
    std::vector<EncodedMediaBlock> encoded_media;
    if (ctx.is_gemma4 && !p.media.empty()) {
        std::string merr;
        if (!encode_gemma4_media_blocks(ctx, p.media, encoded_media, merr)) {
            sink.send_json(400, "{\"error\":{\"message\":\"" + json_escape(merr) + "\",\"type\":\"invalid_request_error\"}}", member_id_hdr);
            return false;
        }
    } else if (ctx.is_dense_gqa && !p.media.empty()) {
        std::string merr;
        if (!encode_muse_glimmer_media_blocks(ctx, p.media, encoded_media, merr)) {
            sink.send_json(400, "{\"error\":{\"message\":\"" + json_escape(merr) + "\",\"type\":\"invalid_request_error\"}}", member_id_hdr);
            return false;
        }
    }
    strix::server::Dory2RequestControls dory2_ctrl{};
    if (ctx.is_dory2 && ctx.dory2) {
        int dstatus = 200;
        std::string derr_json;
        if (!strix::server::parse_dory2_request_controls(
                body, ctx.dory2->config().num_loops, ctx.dory2->config().max_loops,
                dory2_ctrl, dstatus, derr_json)) {
            sink.send_json(dstatus, derr_json, member_id_hdr);
            return false;
        }
    }
    std::vector<int32_t> prompt_ids;
    int32_t max_tok = 0;
    bool is_short = false;
    std::string err_json;
    if (!prepare_and_coalesce_local_req(ctx, p, prompt_ids, max_tok, is_short, err_json)) {
        sink.send_json(400, err_json, member_id_hdr);
        return false;
    }

    LocalGpuLease lease(ctx, is_short);
    auto grammar_guard = attach_local_request_grammar(ctx, std::move(compiled_grammar));
    std::string dory2_guard_err;
    strix::server::ScopedDory2LoopGuard<strix::Dory2Runner> dory2_guard(
        (ctx.is_dory2 && ctx.dory2) ? ctx.dory2.get() : nullptr, dory2_ctrl, &dory2_guard_err);
    if (!dory2_guard.ok()) {
        sink.send_json(400, strix::server::make_openai_error_json(
            dory2_guard_err.empty() ? "Failed to apply Dory 2.0 loop_count" : dory2_guard_err,
            "invalid_request_error", "dory2_loop_error"), member_id_hdr);
        return false;
    }
#if STRIX_HAS_VULKAN
    if (!ctx.is_gemma4 && !ctx.is_dory2 && !ctx.is_nemotron_h && !ctx.is_dense_gqa) {
        try_update_thinking_steering(ctx.engine.runner, ctx.steer_thinking_only, ctx.steer_prev_paused,
                                     !p.enable_thinking_eff);
    }

    const int32_t max_ctx = (ctx.is_gemma4 && ctx.gemma4)
        ? ctx.gemma4->config().max_seq_len
        : ((ctx.is_dory2 && ctx.dory2)
            ? ctx.dory2->config().max_seq_len
            : ((ctx.is_nemotron_h && ctx.nemotron_h)
                ? ctx.nemotron_h->config().max_seq_len
                : ((ctx.is_dense_gqa && ctx.dense_gqa)
                    ? ctx.dense_gqa->config().max_seq_len
                    : ctx.engine.runner.config().max_seq_len)));
    if (!ctx.is_gemma4 && !ctx.is_dory2 && !ctx.is_nemotron_h && !ctx.is_dense_gqa && ctx.engine.enable_prefix_cache && ctx.engine.runner.prefix_cache_ready()) {
        if (ctx.engine.runner.align_to_live_frontier(prompt_ids, static_cast<int32_t>(ctx.engine.runner.prefix_steer_tag()))) {
            const int32_t rem = std::max<int32_t>(1, max_ctx - static_cast<int32_t>(prompt_ids.size()) - 8);
            max_tok = (p.raw_max_tok <= 0.0)
                ? std::min<int32_t>(32768, rem)
                : std::min<int32_t>(std::max<int32_t>(1, static_cast<int32_t>(p.raw_max_tok)), rem);
        }
    }
#else
    const int32_t max_ctx = (ctx.is_gemma4 && ctx.gemma4)
        ? ctx.gemma4->config().max_seq_len
        : ((ctx.is_dory2 && ctx.dory2)
            ? ctx.dory2->config().max_seq_len
            : ((ctx.is_dense_gqa && ctx.dense_gqa) ? ctx.dense_gqa->config().max_seq_len : 0));
#endif

    strix_gen_params_t gp{};
    gp.max_tokens       = max_tok;
    gp.temperature      = p.temp;
    gp.top_k            = p.top_k;
    gp.top_p            = p.top_p;
    gp.enable_thinking  = p.enable_thinking_eff ? 1 : 0;
    gp.max_think_tokens = p.max_think_tokens;

    strix_metrics_t metrics{};

#if STRIX_HAS_VULKAN
    if ((!ctx.is_gemma4 && !ctx.is_dory2 && !ctx.is_nemotron_h && !ctx.is_dense_gqa && ctx.engine.runner.is_device_lost()) ||
        (ctx.is_nemotron_h && ctx.nemotron_h && ctx.nemotron_h->is_device_lost())) {
        sink.send_json(503,
            "{\"error\":{\"message\":\"Vulkan GPU device lost (VK_ERROR_DEVICE_LOST); restart required\",\"type\":\"server_error\"}}",
            member_id_hdr);
        return false;
    }
#endif

    if (!sink.begin_stream(200, "text/event-stream", /*is_sse=*/true, member_id_hdr)) {
        return false;
    }

    const bool is_g4 = ctx.is_gemma4 && ctx.gemma4;
    const bool is_d2 = ctx.is_dory2 && ctx.dory2;
    const bool is_nh = ctx.is_nemotron_h && ctx.nemotron_h;
    const bool is_dg = ctx.is_dense_gqa && ctx.dense_gqa;
#if STRIX_HAS_VULKAN
    const bool is_nc = !is_g4 && !is_d2 && !is_nh && !is_dg && ctx.engine.runner.is_nemochonk();
    const std::string model_id_str = is_g4
        ? ctx.gemma4_model_name
        : (is_d2
            ? ctx.dory2_model_name
            : (is_nh
                ? ctx.nemotron_h_model_name
                : (is_dg
                    ? ctx.dense_gqa_model_name
                    : std::string(is_nc ? "nemochonk-nano-95b-a7b" : "qwen4-35b-a3b"))));
#else
    const bool is_nc = false;
    const std::string model_id_str = is_d2
        ? ctx.dory2_model_name
        : (is_nh
            ? ctx.nemotron_h_model_name
            : (is_dg ? ctx.dense_gqa_model_name : ctx.gemma4_model_name));
#endif
    const char* model_id = model_id_str.c_str();
    const std::string chunk_pfx = "data: {\"id\":\"" + p.req_id
                                + "\",\"object\":\"chat.completion.chunk\",\"created\":"
                                + std::to_string(p.created_ts)
                                + ",\"model\":\"" + model_id + "\",\"choices\":[{\"index\":0,\"delta\":";

    sink.write_stream_chunk(chunk_pfx + "{\"role\":\"assistant\",\"content\":\"\"},\"finish_reason\":null}]}\n\n");

    struct StreamCtx {
        const ResponseSink* sink;
        bool                is_gemma4;
        bool                is_nemochonk;
        bool                is_dory2;
        bool                filter_tool_xml;
        bool                in_tool_call;
        bool                in_thinking;
        bool                trim_think_lead_nl;
        std::string         chunk_pfx;
        std::string         full_text;
        std::string         hold_buf;
        std::string         utf8_pending;
        std::string         utf8_pending_r;
        std::string         pending_sse;
        std::string         pending_lp_items;
        const ServerContext* srv_ctx = nullptr;
        bool                want_logprobs = false;

        void record_logprob(const strix::TokenLogprobRecord& rec) {
            if (!want_logprobs || !srv_ctx) return;
            std::ostringstream lps;
            if (!pending_lp_items.empty()) lps << ',';
            auto decode_tok_piece = [&](int32_t tid) -> std::string {
                if (srv_ctx->is_gemma4 && srv_ctx->gemma4) {
                    return srv_ctx->gemma4->tokenizer().decode_token(tid, /*skip_special=*/false);
                }
                if (srv_ctx->is_dense_gqa && srv_ctx->dense_gqa) {
                    return srv_ctx->dense_gqa->tokenizer().decode_token(tid, /*skip_special=*/false);
                }
#if STRIX_HAS_VULKAN
                return srv_ctx->engine.runner.tokenizer().decode_token(tid, /*skip_special=*/false);
#else
                return {};
#endif
            };
            strix::append_token_logprob_entry_json(lps, rec, decode_tok_piece, json_escape);
            pending_lp_items.append(lps.str());
        }

        void flush_logprobs_chunk() {
            if (pending_lp_items.empty()) return;
            pending_sse += chunk_pfx;
            pending_sse += "{},\"logprobs\":{\"content\":[";
            pending_sse += pending_lp_items;
            pending_sse += "]},\"finish_reason\":null}]}\n\n";
            pending_lp_items.clear();
        }

        void emit_raw_chunk(const char* field, const std::string& text) {
            if (text.empty()) return;
            pending_sse += chunk_pfx;
            pending_sse += "{\"";
            pending_sse += field;
            pending_sse += "\":\"";
            pending_sse += json_escape(text);
            pending_sse += "\"},\"finish_reason\":null}]}\n\n";
        }

        void emit_utf8_field(const char* field, std::string& pending, const std::string& text) {
            if (text.empty()) return;
            pending.append(text);
            const size_t rem = trailing_incomplete_utf8_len(pending);
            const size_t ready = pending.size() - rem;
            if (ready > 0) {
                emit_raw_chunk(field, pending.substr(0, ready));
                pending.erase(0, ready);
            }
        }

        void emit_content(const std::string& text) {
            emit_utf8_field("content", utf8_pending, text);
        }

        void emit_reasoning(const std::string& text) {
            emit_utf8_field("reasoning_content", utf8_pending_r, text);
        }

        void flush_utf8_field(const char* field, std::string& pending) {
            if (!pending.empty()) {
                const size_t rem = trailing_incomplete_utf8_len(pending);
                if (rem < pending.size()) {
                    emit_raw_chunk(field, pending.substr(0, pending.size() - rem));
                }
                pending.clear();
            }
        }

        void flush_utf8_tail() {
            flush_utf8_field("reasoning_content", utf8_pending_r);
            flush_utf8_field("content", utf8_pending);
        }
    };
    StreamCtx sctx{&sink, is_g4, is_nc, is_d2 || is_nh, !p.tools.compact_defs.empty(), false,
                   is_nc ? false : p.enable_thinking_eff, false, chunk_pfx, "", "", "", "", "", "", &ctx, p.logprobs && (is_g4 || (!is_d2 && !is_nh))};
    sctx.full_text.reserve(static_cast<size_t>(std::max<int32_t>(64, max_tok)) * 6);
    sctx.pending_sse.reserve(4096);
    strix::LogprobConfig stream_lp_cfg{};
    stream_lp_cfg.enabled      = sctx.want_logprobs;
    stream_lp_cfg.top_logprobs = p.top_logprobs;
    auto stream_lp_cb = [](const strix::TokenLogprobRecord& rec, void* ud) {
        static_cast<StreamCtx*>(ud)->record_logprob(rec);
    };
    const strix::LogprobConfig* stream_lp_cfg_ptr = sctx.want_logprobs ? &stream_lp_cfg : nullptr;
    strix::TokenLogprobCallback stream_lp_cb_ptr  = sctx.want_logprobs ? stream_lp_cb : nullptr;
    void*                       stream_lp_ud_ptr  = sctx.want_logprobs ? &sctx : nullptr;

    auto cb = [](int32_t /*tok*/, const char* piece, void* ud) -> int {
        auto* s = static_cast<StreamCtx*>(ud);
        s->full_text.append(piece);
        if (s->is_gemma4) {
            if (s->in_tool_call) return 0;
            s->hold_buf.append(piece);
            while (!s->hold_buf.empty()) {
                if (s->in_thinking) {
                    if (s->trim_think_lead_nl) {
                        while (!s->hold_buf.empty() && (s->hold_buf[0] == '\r' || s->hold_buf[0] == '\n')) {
                            const char ch = s->hold_buf[0];
                            s->hold_buf.erase(0, 1);
                            if (ch == '\n') {
                                s->trim_think_lead_nl = false;
                                break;
                            }
                        }
                        if (!s->hold_buf.empty()) s->trim_think_lead_nl = false;
                        if (s->hold_buf.empty()) break;
                    }
                    const size_t end_ch = s->hold_buf.find("<channel|>");
                    if (end_ch == std::string::npos) {
                        const size_t keep = partial_tag_suffix_len(s->hold_buf, "<channel|>", 10);
                        const size_t emit_len = s->hold_buf.size() - keep;
                        if (emit_len > 0) {
                            s->emit_reasoning(s->hold_buf.substr(0, emit_len));
                            s->hold_buf.erase(0, emit_len);
                        }
                        break;
                    }
                    if (end_ch > 0) s->emit_reasoning(s->hold_buf.substr(0, end_ch));
                    s->flush_utf8_field("reasoning_content", s->utf8_pending_r);
                    s->hold_buf.erase(0, end_ch + 10);
                    s->in_thinking = false;
                    s->trim_think_lead_nl = false;
                } else {
                    const size_t ch_pos   = s->hold_buf.find("<|channel>thought");
                    const size_t tc_pipe  = s->filter_tool_xml ? s->hold_buf.find("<|tool_call>call:") : std::string::npos;
                    const size_t tc_call  = s->filter_tool_xml ? s->hold_buf.find("<|call>call:") : std::string::npos;
                    const size_t turn_pos = s->hold_buf.find("<turn|>");
                    size_t earliest = std::string::npos;
                    int kind = 0;
                    if (ch_pos < earliest)   { earliest = ch_pos;   kind = 1; }
                    if (tc_pipe < earliest)  { earliest = tc_pipe;  kind = 2; }
                    if (tc_call < earliest)  { earliest = tc_call;  kind = 2; }
                    if (turn_pos < earliest) { earliest = turn_pos; kind = 3; }
                    if (kind != 0) {
                        if (earliest > 0) s->emit_content(s->hold_buf.substr(0, earliest));
                        if (kind == 1) {
                            size_t skip = earliest + 17;
                            bool consumed_nl = false;
                            if (skip < s->hold_buf.size() && s->hold_buf[skip] == '\r') ++skip;
                            if (skip < s->hold_buf.size() && s->hold_buf[skip] == '\n') { ++skip; consumed_nl = true; }
                            s->hold_buf.erase(0, skip);
                            s->in_thinking = true;
                            s->trim_think_lead_nl = !consumed_nl;
                        } else if (kind == 2) {
                            s->hold_buf.clear();
                            s->in_tool_call = true;
                            break;
                        } else {
                            s->hold_buf.erase(0, earliest + 7);
                        }
                    } else {
                        size_t keep = partial_tag_suffix_len(s->hold_buf, "<|channel>thought", 17);
                        if (s->filter_tool_xml) {
                            keep = std::max(keep, partial_tag_suffix_len(s->hold_buf, "<|tool_call>call:", 17));
                            keep = std::max(keep, partial_tag_suffix_len(s->hold_buf, "<|call>call:", 12));
                        }
                        keep = std::max(keep, partial_tag_suffix_len(s->hold_buf, "<turn|>", 7));
                        const size_t emit_len = s->hold_buf.size() - keep;
                        if (emit_len > 0) {
                            s->emit_content(s->hold_buf.substr(0, emit_len));
                            s->hold_buf.erase(0, emit_len);
                        }
                        break;
                    }
                }
            }
            if (!s->pending_sse.empty()) {
                s->sink->write_stream_chunk(s->pending_sse);
                s->pending_sse.clear();
            }
            return 0;
        }
        if (s->is_nemochonk) {
            if (s->in_tool_call) return 0;
            s->hold_buf.append(piece);
            while (!s->hold_buf.empty()) {
                if (s->in_thinking) {
                    const size_t end_th = s->hold_buf.find("[/THINK]");
                    if (end_th == std::string::npos) {
                        const size_t keep = partial_tag_suffix_len(s->hold_buf, "[/THINK]", 8);
                        const size_t emit_len = s->hold_buf.size() - keep;
                        if (emit_len > 0) {
                            s->emit_reasoning(s->hold_buf.substr(0, emit_len));
                            s->hold_buf.erase(0, emit_len);
                        }
                        break;
                    }
                    if (end_th > 0) s->emit_reasoning(s->hold_buf.substr(0, end_th));
                    s->flush_utf8_field("reasoning_content", s->utf8_pending_r);
                    s->hold_buf.erase(0, end_th + 8);
                    s->in_thinking = false;
                } else {
                    const size_t th_pos  = s->hold_buf.find("[THINK]");
                    const size_t tc_pos  = s->filter_tool_xml ? s->hold_buf.find("[TOOL_CALLS]") : std::string::npos;
                    const size_t eos_pos = s->hold_buf.find("</s>");
                    size_t earliest = std::string::npos;
                    int kind = 0;
                    if (th_pos < earliest)  { earliest = th_pos;  kind = 1; }
                    if (tc_pos < earliest)  { earliest = tc_pos;  kind = 2; }
                    if (eos_pos < earliest) { earliest = eos_pos; kind = 3; }
                    if (kind != 0) {
                        if (earliest > 0) s->emit_content(s->hold_buf.substr(0, earliest));
                        if (kind == 1) {
                            s->hold_buf.erase(0, earliest + 7);
                            s->in_thinking = true;
                        } else if (kind == 2) {
                            s->hold_buf.clear();
                            s->in_tool_call = true;
                            break;
                        } else {
                            s->hold_buf.erase(0, earliest + 4);
                        }
                    } else {
                        size_t keep = partial_tag_suffix_len(s->hold_buf, "[THINK]", 7);
                        if (s->filter_tool_xml) {
                            keep = std::max(keep, partial_tag_suffix_len(s->hold_buf, "[TOOL_CALLS]", 12));
                        }
                        keep = std::max(keep, partial_tag_suffix_len(s->hold_buf, "</s>", 4));
                        const size_t emit_len = s->hold_buf.size() - keep;
                        if (emit_len > 0) {
                            s->emit_content(s->hold_buf.substr(0, emit_len));
                            s->hold_buf.erase(0, emit_len);
                        }
                        break;
                    }
                }
            }
            return 0;
        }
        auto flush_dory2 = [&]() {
            if (s->is_dory2 && !s->pending_sse.empty()) {
                s->sink->write_stream_chunk(s->pending_sse);
                s->pending_sse.clear();
            }
        };
        if (s->in_thinking) {
            s->hold_buf.append(piece);
            size_t end_th = s->hold_buf.find("</think>");
            if (end_th == std::string::npos) {
                size_t keep = partial_tag_suffix_len(s->hold_buf, "</think>", 8);
                size_t emit_len = s->hold_buf.size() - keep;
                if (emit_len > 0) {
                    s->emit_reasoning(s->hold_buf.substr(0, emit_len));
                    s->hold_buf.erase(0, emit_len);
                }
                flush_dory2();
                return 0;
            }
            if (end_th > 0) {
                s->emit_reasoning(s->hold_buf.substr(0, end_th));
            }
            s->flush_utf8_field("reasoning_content", s->utf8_pending_r);
            s->hold_buf.erase(0, end_th + 8);
            s->in_thinking = false;
            if (!s->filter_tool_xml) {
                if (!s->hold_buf.empty()) {
                    s->emit_content(s->hold_buf);
                    s->hold_buf.clear();
                }
                flush_dory2();
                return 0;
            }
        } else {
            if (!s->filter_tool_xml) {
                s->emit_content(piece);
                flush_dory2();
                return 0;
            }
            s->hold_buf.append(piece);
        }
        while (!s->hold_buf.empty()) {
            if (s->in_tool_call) {
                size_t end_p = s->hold_buf.find("</tool_call>");
                if (end_p == std::string::npos) {
                    if (s->hold_buf.size() > 11) {
                        s->hold_buf.erase(0, s->hold_buf.size() - 11);
                    }
                    break;
                }
                s->hold_buf.erase(0, end_p + 12);
                s->in_tool_call = false;
            } else {
                size_t start_p = s->hold_buf.find("<tool_call>");
                if (start_p != std::string::npos) {
                    if (start_p > 0) {
                        s->emit_content(s->hold_buf.substr(0, start_p));
                    }
                    s->hold_buf.erase(0, start_p + 11);
                    s->in_tool_call = true;
                } else {
                    size_t keep = partial_tag_suffix_len(s->hold_buf, "<tool_call>", 11);
                    size_t emit_len = s->hold_buf.size() - keep;
                    if (emit_len > 0) {
                        s->emit_content(s->hold_buf.substr(0, emit_len));
                        s->hold_buf.erase(0, emit_len);
                    }
                    break;
                }
            }
        }
        flush_dory2();
        return 0;
    };
    auto flush_cb = [](void* ud) {
        auto* s = static_cast<StreamCtx*>(ud);
        s->flush_logprobs_chunk();
        if (!s->pending_sse.empty()) {
            s->sink->write_stream_chunk(s->pending_sse);
            s->pending_sse.clear();
        }
    };

    if (is_g4) {
        if (!encoded_media.empty()) {
            ctx.gemma4->reset();
            int32_t mpos = 0;
            std::string merr;
            for (const auto& blk : encoded_media) {
                const bool ok_m = blk.is_audio
                    ? ctx.gemma4->encode_audio_tokens(blk.embeds.data(), blk.n_tokens, mpos, &merr)
                    : ctx.gemma4->encode_image_tokens(blk.embeds.data(), blk.n_tokens, mpos, &merr);
                if (!ok_m) break;
                mpos += blk.n_tokens;
            }
            ctx.gemma4->generate_continuation(prompt_ids.data(), static_cast<int32_t>(prompt_ids.size()), gp, cb, &sctx, &metrics, stream_lp_cfg_ptr, stream_lp_cb_ptr, stream_lp_ud_ptr);
        } else {
            ctx.gemma4->generate(prompt_ids.data(), static_cast<int32_t>(prompt_ids.size()), gp, cb, &sctx, &metrics, stream_lp_cfg_ptr, stream_lp_cb_ptr, stream_lp_ud_ptr);
        }
    } else if (is_d2) {
        ctx.dory2->generate(prompt_ids.data(), static_cast<int32_t>(prompt_ids.size()), gp, cb, &sctx, &metrics);
    } else if (is_nh) {
        const int32_t gen_rc = ctx.nemotron_h->generate(prompt_ids.data(), static_cast<int32_t>(prompt_ids.size()), gp, cb, &sctx, &metrics);
        if (ctx.nemotron_h->is_device_lost() || gen_rc < 0) {
            const char* err_msg = ctx.nemotron_h->is_device_lost()
                ? "Vulkan GPU device lost (VK_ERROR_DEVICE_LOST); restart required"
                : "Inference generation failed";
            sink.write_stream_chunk(
                std::string("data: {\"error\":{\"message\":\"") + err_msg + "\",\"type\":\"server_error\"}}\n\n"
                + "data: [DONE]\n\n");
            return false;
        }
    } else if (is_dg) {
        int32_t gen_rc = -1;
        if (!encoded_media.empty()) {
            ctx.dense_gqa->reset();
            int32_t mpos = 0;
            std::string merr;
            bool ok_m = true;
            for (const auto& blk : encoded_media) {
                if (!ctx.dense_gqa->encode_image_tokens(blk.embeds.data(), blk.n_tokens, mpos, &merr)) {
                    ok_m = false;
                    break;
                }
                mpos += blk.n_tokens;
            }
            if (ok_m) {
                gen_rc = ctx.dense_gqa->generate_continuation(
                    prompt_ids.data(), static_cast<int32_t>(prompt_ids.size()),
                    gp, cb, &sctx, &metrics, stream_lp_cfg_ptr, stream_lp_cb_ptr, stream_lp_ud_ptr);
            }
        } else {
            gen_rc = ctx.dense_gqa->generate(
                prompt_ids.data(), static_cast<int32_t>(prompt_ids.size()),
                gp, cb, &sctx, &metrics, stream_lp_cfg_ptr, stream_lp_cb_ptr, stream_lp_ud_ptr);
        }
        if (gen_rc < 0) {
            sink.write_stream_chunk(
                std::string("data: {\"error\":{\"message\":\"DenseGqa inference generation failed\",\"type\":\"server_error\"}}\n\n")
                + "data: [DONE]\n\n");
            return false;
        }
    } else {
#if STRIX_HAS_VULKAN
        ctx.engine.round_flush_cb = flush_cb;
        ctx.engine.round_flush_ud = &sctx;
        int32_t gen_rc = 0;
        {
            ScopedPrefillCoordinator coord_guard(ctx, p, lease, prompt_ids, ctx.engine.runner.prefix_steer_tag());
            gen_rc = ctx.engine.generate(prompt_ids.data(), static_cast<int32_t>(prompt_ids.size()), gp, cb, &sctx, &metrics, stream_lp_cfg_ptr, stream_lp_cb_ptr, stream_lp_ud_ptr);
        }
        ctx.engine.round_flush_cb = nullptr;
        ctx.engine.round_flush_ud = nullptr;
        if (ctx.engine.runner.is_device_lost() || gen_rc < 0) {
            const char* err_msg = ctx.engine.runner.is_device_lost()
                ? "Vulkan GPU device lost (VK_ERROR_DEVICE_LOST); restart required"
                : "Inference generation failed";
            sink.write_stream_chunk(
                std::string("data: {\"error\":{\"message\":\"") + err_msg + "\",\"type\":\"server_error\"}}\n\n"
                + "data: [DONE]\n\n");
            return false;
        }
#else
        (void)lease;
#endif
    }

    if (sctx.in_thinking && !sctx.hold_buf.empty()) {
        sctx.emit_reasoning(sctx.hold_buf);
        sctx.hold_buf.clear();
    } else if (!sctx.in_tool_call && !sctx.hold_buf.empty()) {
        sctx.emit_content(sctx.hold_buf);
        sctx.hold_buf.clear();
    }
    sctx.flush_utf8_tail();
    flush_cb(&sctx);

#if STRIX_HAS_VULKAN
    const int32_t cache_n  = (is_g4 || is_d2 || is_nh || is_dg) ? 0 : ctx.engine.last_cache_n;
#else
    const int32_t cache_n  = 0;
#endif
    const int32_t prompt_n = std::max<int32_t>(0, metrics.prompt_tokens - cache_n);

    const bool hit_limit = (metrics.generated_tokens >= gp.max_tokens)
                        || (static_cast<int32_t>(prompt_ids.size()) + metrics.generated_tokens >= max_ctx - 8);
    std::string finish_reason = hit_limit ? "length" : "stop";
    if (!p.tools.compact_defs.empty()) {
#if STRIX_HAS_VULKAN
        auto parsed = is_g4
            ? parse_gemma4_response(sctx.full_text, p.req_seq)
            : ((is_d2 || is_nh)
                ? parse_qwen4_response(sctx.full_text, p.tools.param_types, p.req_seq)
                : (is_nc
                    ? parse_nemochonk_response(sctx.full_text, p.req_seq)
                    : parse_qwen4_response(sctx.full_text, p.tools.param_types, p.req_seq)));
#else
        (void)is_nc;
        auto parsed = (is_d2 || is_nh)
            ? parse_qwen4_response(sctx.full_text, p.tools.param_types, p.req_seq)
            : parse_gemma4_response(sctx.full_text, p.req_seq);
#endif
        if (!parsed.tool_calls.empty()) {
            finish_reason = "tool_calls";
            std::ostringstream tcs;
            tcs << chunk_pfx << "{\"tool_calls\":[";
            for (size_t i = 0; i < parsed.tool_calls.size(); ++i) {
                if (i > 0) tcs << ",";
                tcs << "{\"index\":" << i << ",\"id\":\"" << json_escape(parsed.tool_calls[i].id)
                    << "\",\"type\":\"function\",\"function\":{\"name\":\""
                    << json_escape(parsed.tool_calls[i].name) << "\",\"arguments\":\""
                    << json_escape(parsed.tool_calls[i].arguments) << "\"}}";
            }
            tcs << "]},\"finish_reason\":null}]}\n\n";
            sink.write_stream_chunk(tcs.str());
        } else if (sctx.in_tool_call && hit_limit) {
            sctx.emit_content("\n\n[Truncated at max_tokens=" + std::to_string(gp.max_tokens)
                + " before tool call completed -- split large writes or raise output limit.]");
            sctx.flush_utf8_tail();
            flush_cb(&sctx);
        }
    }

    std::ostringstream tail;
    tail << chunk_pfx << "{},\"finish_reason\":\"" << finish_reason << "\"}]}\n\n"
         << "data: {\"id\":\"" << p.req_id << "\",\"object\":\"chat.completion.chunk\",\"created\":"
         << p.created_ts << ",\"model\":\"" << model_id << "\",\"choices\":[],"
         << "\"usage\":{\"prompt_tokens\":" << metrics.prompt_tokens
         << ",\"completion_tokens\":" << metrics.generated_tokens
         << ",\"total_tokens\":" << (metrics.prompt_tokens + metrics.generated_tokens)
         << ",\"prompt_tokens_details\":{\"cached_tokens\":" << cache_n << "}},"
         << "\"timings\":{\"prompt_n\":" << prompt_n
         << ",\"predicted_n\":" << metrics.generated_tokens
         << ",\"prompt_ms\":" << metrics.prefill_ms
         << ",\"predicted_ms\":" << metrics.decode_ms
         << ",\"prompt_per_second\":" << metrics.prefill_tok_per_sec
         << ",\"predicted_per_second\":" << metrics.decode_tok_per_sec
         << ",\"mtp_rounds\":" << metrics.mtp_rounds
         << ",\"mtp_accepted_tokens\":" << metrics.mtp_accepted_tokens
         << ",\"mtp_mean_accept_len\":" << metrics.mtp_mean_accept_len
         << ",\"mtp_accept_rate\":" << metrics.mtp_accept_rate
         << ",\"cache_n\":" << cache_n << "}}\n\n"
         << "data: [DONE]\n\n";
    sink.write_stream_chunk(tail.str());
    sink.end_stream();

    if (out_completion_tokens) {
        *out_completion_tokens = metrics.generated_tokens;
    }
    if (is_g4) {
        const std::string tag = member_id_hdr.empty() ? "" : (" [" + member_id_hdr + "]");
        std::printf("[strix-serve]%s req#%llu arch=gemma4 prompt=%d pp=%.1f t/s gen=%d tg=%.1f t/s ttft=%.0fms mtp=%lld/%lld(%.1f%%) finish=%s\n",
                    tag.c_str(), static_cast<unsigned long long>(p.req_seq),
                    metrics.prompt_tokens, metrics.prefill_tok_per_sec,
                    metrics.generated_tokens, metrics.decode_tok_per_sec,
                    metrics.prefill_ms,
                    static_cast<long long>(metrics.mtp_accepted_tokens),
                    static_cast<long long>(metrics.mtp_rounds),
                    metrics.mtp_accept_rate * 100.0,
                    finish_reason.c_str());
        std::fflush(stdout);
    } else if (is_d2) {
        const std::string tag = member_id_hdr.empty() ? "" : (" [" + member_id_hdr + "]");
        std::printf("[strix-serve]%s req#%llu arch=dory2(K=%d,%s) prompt=%d pp=%.1f t/s gen=%d tg=%.1f t/s ttft=%.0fms finish=%s\n",
                    tag.c_str(), static_cast<unsigned long long>(p.req_seq),
                    ctx.dory2->config().num_loops,
                    strix::dory2_kv_cache_mode_name(ctx.dory2->config().kv_cache_mode),
                    metrics.prompt_tokens, metrics.prefill_tok_per_sec,
                    metrics.generated_tokens, metrics.decode_tok_per_sec,
                    metrics.prefill_ms, finish_reason.c_str());
        std::fflush(stdout);
    } else if (is_nh) {
        const std::string tag = member_id_hdr.empty() ? "" : (" [" + member_id_hdr + "]");
        std::printf("[strix-serve]%s req#%llu arch=%s prompt=%d pp=%.1f t/s gen=%d tg=%.1f t/s ttft=%.0fms finish=%s\n",
                    tag.c_str(), static_cast<unsigned long long>(p.req_seq),
                    ctx.nemotron_h->config().arch_name.c_str(),
                    metrics.prompt_tokens, metrics.prefill_tok_per_sec,
                    metrics.generated_tokens, metrics.decode_tok_per_sec,
                    metrics.prefill_ms, finish_reason.c_str());
        std::fflush(stdout);
    } else {
#if STRIX_HAS_VULKAN
        log_local_req_stats(p.req_seq, metrics, cache_n, ctx.engine.speculator, finish_reason, member_id_hdr,
                            &ctx.engine.runner.expert_memory_manager());
#endif
    }
    return true;
}

void handle_routed_chat_http(ServerContext&           ctx,
                             const ResponseSink&      sink,
                             const ParsedHttpRequest& req) {
    if (!ctx.team_router.enabled()) {
        (void)handle_local_chat_http(ctx, sink, req.body, "");
        return;
    }

    const std::string req_model = get_json_str(req.body, "model", "");
    const bool        stream    = get_json_bool(req.body, "stream", false);
    std::string x_agent_id;
    auto hdr_it = req.headers.find("x-agent-id");
    if (hdr_it != req.headers.end()) x_agent_id = hdr_it->second;
    const std::string affinity_key = strix::team::extract_affinity_key(x_agent_id, req.body);

    std::unordered_set<std::string> excluded;
    std::string last_err;

    for (int attempt = 0; attempt < 16; ++attempt) {
        auto lease = ctx.team_router.acquire_route(req_model, affinity_key, excluded,
                                                   /*fallback_to_local=*/excluded.empty());
        if (!lease.valid()) {
            if (excluded.empty()) {
                // No matching team member and no local member configured -> run local directly
                (void)handle_local_chat_http(ctx, sink, req.body, "");
                return;
            }
            const std::string err_js = "{\"error\":{\"message\":\"All candidate team members failed: "
                                     + json_escape(last_err) + "\",\"type\":\"server_error\"}}";
            sink.send_json(503, err_js);
            return;
        }

        const auto member = lease.member();
        const bool can_failover = lease.decision().allow_failover;

        if (member.backend == "local") {
            const auto t0 = std::chrono::steady_clock::now();
            int comp_toks = 0;
            const bool ok = handle_local_chat_http(ctx, sink, req.body, member.id, &comp_toks);
            const double ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t0).count();
            lease.finish(ok, ms, ok ? "" : "local inference error", /*mark_unhealthy_on_fail=*/false, comp_toks);
            return;
        }

        // Remote HTTP or StrixLink-PQ backend proxy
        const strix::link::Psk psk = ctx.team_router.effective_link_psk(member);
        const std::string fwd_body = strix::team::rewrite_json_model_field(req.body, member.model);
        strix::team::HttpRequest hreq;
        hreq.method             = "POST";
        hreq.base_url           = member.base_url;
        hreq.path               = "/v1/chat/completions";
        hreq.body               = fwd_body;
        hreq.bearer_token       = member.api_key;
        hreq.connect_timeout_ms = 2000;
        hreq.read_timeout_ms    = strix::team::TeamRouter::effective_read_timeout_ms(lease.decision());
        hreq.link_psk           = psk.valid ? &psk : nullptr;
        hreq.link_compress      = member.compress;
        if (!x_agent_id.empty()) {
            hreq.extra_headers.emplace_back("X-Agent-Id", x_agent_id);
        }

        if (stream) {
            bool client_headers_sent = false;
            bool trigger_failover    = false;
            size_t streamed_bytes    = 0;

            const auto sres = strix::team::http_proxy_stream(
                hreq,
                [&](int status_code, const std::string& content_type, bool is_sse) -> bool {
                    if (status_code >= 500 && can_failover) {
                        trigger_failover = true;
                        return false;
                    }
                    client_headers_sent = true;
                    return sink.begin_stream(status_code, content_type, is_sse, member.id);
                },
                [&](const char* data, size_t len) -> bool {
                    streamed_bytes += len;
                    return sink.write_stream_chunk(data, len);
                });

            lease.record_wire_stats(sres.raw_bytes_sent, sres.wire_bytes_sent,
                                    sres.raw_bytes_recv, sres.wire_bytes_recv);

            if (client_headers_sent) {
                sink.end_stream();
            }

            if (trigger_failover || (!sres.transport_ok && !client_headers_sent)) {
                last_err = trigger_failover
                    ? ("upstream HTTP " + std::to_string(sres.status_code))
                    : sres.error;
                lease.finish(false, sres.latency_ms, last_err, /*mark_unhealthy_on_fail=*/true);
                std::printf("[strix-team] proxy stream FAIL member=%s (%s) failover=%s\n",
                            member.id.c_str(), last_err.c_str(), can_failover ? "yes" : "no");
                std::fflush(stdout);
                if (can_failover) {
                    excluded.insert(member.id);
                    continue;
                }
                const std::string err_js = "{\"error\":{\"message\":\"Upstream member '" + json_escape(member.id)
                                         + "' failed: " + json_escape(last_err) + "\",\"type\":\"server_error\"}}";
                sink.send_json(502, err_js, member.id);
                return;
            }

            const bool ok = (sres.transport_ok || sres.aborted_by_cb) && sres.status_code < 500;
            const int est_toks = (ok && streamed_bytes > 0) ? std::max(1, static_cast<int>(streamed_bytes / 120)) : 0;
            lease.finish(ok, sres.latency_ms, ok ? "" : sres.error, !ok, est_toks);
            std::printf("[strix-team] proxy stream member=%s model=%s via=%s status=%d %.0fms\n",
                        member.id.c_str(), member.model.c_str(), lease.decision().matched_by.c_str(),
                        sres.status_code, sres.latency_ms);
            std::fflush(stdout);
            return;
        }

        // Non-streaming HTTP / StrixLink-PQ proxy
        const auto hres = strix::team::http_request(hreq);
        lease.record_wire_stats(hres.raw_bytes_sent, hres.wire_bytes_sent,
                                hres.raw_bytes_recv, hres.wire_bytes_recv);
        if (!hres.transport_ok || hres.status_code >= 500) {
            last_err = !hres.transport_ok
                ? hres.error
                : ("upstream HTTP " + std::to_string(hres.status_code));
            lease.finish(false, hres.latency_ms, last_err, /*mark_unhealthy_on_fail=*/true);
            std::printf("[strix-team] proxy FAIL member=%s (%s) failover=%s\n",
                        member.id.c_str(), last_err.c_str(), can_failover ? "yes" : "no");
            std::fflush(stdout);
            if (can_failover) {
                excluded.insert(member.id);
                continue;
            }
            const std::string err_js = "{\"error\":{\"message\":\"Upstream member '" + json_escape(member.id)
                                     + "' failed: " + json_escape(last_err) + "\",\"type\":\"server_error\"}}";
            sink.send_json(502, err_js, member.id);
            return;
        }

        const bool ok = (hres.status_code >= 200 && hres.status_code < 400);
        int comp_toks = 0;
        if (ok) {
            std::string usage_raw;
            if (find_top_level_value(hres.body, "usage", usage_raw) && !usage_raw.empty()) {
                comp_toks = static_cast<int>(get_json_num(usage_raw, "completion_tokens", 0.0));
            }
        }
        lease.finish(ok, hres.latency_ms, ok ? "" : ("upstream HTTP " + std::to_string(hres.status_code)), false, comp_toks);
        sink.send_json(hres.status_code, hres.body, member.id,
                       hres.content_type.empty() ? "application/json" : hres.content_type);
        std::printf("[strix-team] proxy member=%s model=%s via=%s status=%d %.0fms\n",
                    member.id.c_str(), member.model.c_str(), lease.decision().matched_by.c_str(),
                    hres.status_code, hres.latency_ms);
        std::fflush(stdout);
        return;
    }

    const std::string err_js = "{\"error\":{\"message\":\"Routing retry budget exhausted\",\"type\":\"server_error\"}}";
    sink.send_json(503, err_js);
}

template <typename Runner>
void handle_debug_steer_endpoint(ServerContext& ctx, Runner& runner, const ResponseSink& sink, const std::string& body) {
    if (ctx.debug_allowed_dir.empty()) {
        sink.send_json(403, "{\"ok\":false,\"error\":\"debug endpoints disabled; pass --enable-debug-endpoints <dir>\"}");
        return;
    }
    if constexpr (HasSteering<Runner>) {
        const bool do_clear = get_json_bool(body, "clear", false);
        const std::string spath = get_json_str(body, "path", "");
        if (!do_clear && !spath.empty() && !is_path_within_dir(ctx.debug_allowed_dir, spath)) {
            sink.send_json(403, "{\"ok\":false,\"error\":\"steering path is outside --enable-debug-endpoints directory\"}");
            return;
        }
        std::lock_guard<std::mutex> gpu_lock(ctx.local_gpu_mu);
        std::string json;
        if (do_clear || spath.empty()) {
            runner.clear_steering();
            try_set_prefix_steer_tag(runner, 0u);
            runner.clear_prefix_cache();
            ctx.steer_active.store(false);
            json = "{\"ok\":true,\"active_slots\":0}";
        } else {
            int n = runner.load_steering_file(spath);
            const float cfrac = static_cast<float>(get_json_num(body, "clamp_frac", 0.0));
            if (n > 0 && cfrac != 0.0f) runner.set_steering_clamp(cfrac);
            try_set_prefix_steer_tag(runner, (n > 0 && runner.steering_enabled()) ? 1u : 0u);
            if (n >= 0) runner.clear_prefix_cache();
            ctx.steer_active.store(runner.steering_enabled());
            json = (n >= 0)
                ? ("{\"ok\":true,\"active_slots\":" + std::to_string(n) + ",\"clamp_frac\":" + std::to_string(cfrac) + "}")
                : "{\"ok\":false,\"error\":\"failed to load steering file\"}";
        }
        sink.send_json(200, json);
    } else {
        (void)ctx;
        (void)runner;
        (void)body;
        sink.send_json(501, "{\"ok\":false,\"error\":\"steering not compiled into this binary\"}");
    }
}

template <typename Runner>
void handle_debug_probe_endpoint(ServerContext& ctx, Runner& runner, const ResponseSink& sink, const std::string& body) {
    if (ctx.debug_allowed_dir.empty()) {
        sink.send_json(403, "{\"ok\":false,\"error\":\"debug endpoints disabled; pass --enable-debug-endpoints <dir>\"}");
        return;
    }
    if constexpr (HasProbe<Runner>) {
        const std::string default_probe = (std::filesystem::path(ctx.debug_allowed_dir) / "strix_probe.bin").string();
        const std::string out_path      = get_json_str(body, "out_path", default_probe);
        if (!is_path_within_dir(ctx.debug_allowed_dir, out_path)) {
            sink.send_json(403, "{\"ok\":false,\"error\":\"probe out_path is outside --enable-debug-endpoints directory\"}");
            return;
        }
        std::lock_guard<std::mutex> gpu_lock(ctx.local_gpu_mu);
        const std::string raw_prompt = get_json_str(body, "prompt", "");
        std::string formatted = raw_prompt;
        if (formatted.empty()) {
            const auto msgs = parse_messages_rich(body);
            formatted = runner.is_nemochonk()
                ? format_nemochonk_chat_prompt(msgs, {}, "low", /*add_generation_prompt=*/true)
                : format_qwen4_chat_prompt(msgs, {}, "low", /*add_generation_prompt=*/true);
        }
        std::vector<int32_t> ptoks = runner.tokenizer().encode(formatted, /*add_special=*/true);
        runner.reset();
        runner.set_probe_active(true);
        bool ok = !ptoks.empty() && runner.prefill(ptoks.data(), static_cast<int32_t>(ptoks.size()), /*compute_logits=*/false);
        runner.set_probe_active(false);
        if (ok) ok = runner.dump_probe_hidden(out_path);
        std::string json = ok
            ? ("{\"ok\":true,\"n_layers\":" + std::to_string(runner.config().n_layers)
               + ",\"d_model\":" + std::to_string(runner.config().d_model)
               + ",\"n_tokens\":" + std::to_string(ptoks.size())
               + ",\"out_path\":\"" + json_escape(out_path) + "\"}")
            : "{\"ok\":false,\"error\":\"probe failed\"}";
        sink.send_json(200, json);
    } else {
        (void)ctx;
        (void)runner;
        (void)body;
        sink.send_json(501, "{\"ok\":false,\"error\":\"hidden-state probe not compiled into this binary\"}");
    }
}

// Parse a JSON array of numbers `[0.1, -0.2, ...]`
bool parse_float_array_json(const std::string& arr_raw, std::vector<float>& out) {
    out.clear();
    if (arr_raw.size() < 2 || arr_raw.front() != '[') return false;
    size_t i = 1;
    while (i < arr_raw.size()) {
        while (i < arr_raw.size() && (std::isspace(static_cast<unsigned char>(arr_raw[i])) || arr_raw[i] == ',')) ++i;
        if (i >= arr_raw.size() || arr_raw[i] == ']') break;
        char* endp = nullptr;
        const float v = std::strtof(arr_raw.c_str() + i, &endp);
        if (endp == arr_raw.c_str() + i) return false;
        out.push_back(v);
        i = static_cast<size_t>(endp - arr_raw.c_str());
    }
    return !out.empty();
}

template <typename Runner>
void handle_neuralese_encode_endpoint(ServerContext&      ctx,
                                      Runner&             runner,
                                      const ResponseSink& sink,
                                      const std::string&  body) {
    std::vector<std::vector<float>> vecs;
    std::vector<std::pair<int32_t, float>> anchors;
    std::string source = "input";

    std::string raw_vec;
    std::string raw_vecs;
    if (find_top_level_value(body, "vector", raw_vec) && !raw_vec.empty() && raw_vec[0] == '[') {
        std::vector<float> v;
        if (!parse_float_array_json(raw_vec, v)) {
            sink.send_json(400, "{\"ok\":false,\"error\":\"Invalid float array in 'vector'\"}");
            return;
        }
        vecs.push_back(std::move(v));
    } else if (find_top_level_value(body, "vectors", raw_vecs) && !raw_vecs.empty() && raw_vecs[0] == '[') {
        size_t i = 1;
        while (i < raw_vecs.size()) {
            while (i < raw_vecs.size() && (std::isspace(static_cast<unsigned char>(raw_vecs[i])) || raw_vecs[i] == ',')) ++i;
            if (i >= raw_vecs.size() || raw_vecs[i] == ']') break;
            if (raw_vecs[i] != '[') {
                sink.send_json(400, "{\"ok\":false,\"error\":\"'vectors' must be an array of float arrays\"}");
                return;
            }
            const size_t e = find_matching_delim(raw_vecs, i, '[', ']');
            if (e == std::string::npos) {
                sink.send_json(400, "{\"ok\":false,\"error\":\"Unterminated vector in 'vectors'\"}");
                return;
            }
            std::vector<float> v;
            if (!parse_float_array_json(raw_vecs.substr(i, e - i + 1), v)) {
                sink.send_json(400, "{\"ok\":false,\"error\":\"Invalid float vector in 'vectors'\"}");
                return;
            }
            vecs.push_back(std::move(v));
            i = e + 1;
        }
    } else if constexpr (HasScratchFinalHidden<Runner>) {
        std::lock_guard<std::mutex> gpu_lock(ctx.local_gpu_mu);
        const int32_t d = runner.config().d_model;
        const float* hptr = static_cast<const float*>(runner.scratch().final_hidden.host_ptr);
        if (hptr != nullptr && d > 0) {
            vecs.emplace_back(hptr, hptr + d);
            source = "last_hidden_state";
        }
    }

    if (vecs.empty()) {
        sink.send_json(400, "{\"ok\":false,\"error\":\"Provide 'vector', 'vectors', or ensure a hidden state is available\"}");
        return;
    }

    // Optional semantic token-ID anchors: [{"token_id": 123, "prob": 0.9}, ...]
    std::string raw_anchors;
    if (find_top_level_value(body, "anchors", raw_anchors) && !raw_anchors.empty() && raw_anchors[0] == '[') {
        size_t i = 1;
        while (i < raw_anchors.size()) {
            while (i < raw_anchors.size() && (std::isspace(static_cast<unsigned char>(raw_anchors[i])) || raw_anchors[i] == ',')) ++i;
            if (i >= raw_anchors.size() || raw_anchors[i] == ']') break;
            if (raw_anchors[i] == '{') {
                const size_t e = find_matching_delim(raw_anchors, i, '{', '}');
                if (e == std::string::npos) break;
                const std::string item = raw_anchors.substr(i, e - i + 1);
                const int32_t tid = static_cast<int32_t>(get_json_num(item, "token_id", 0.0));
                const float prob  = static_cast<float>(get_json_num(item, "prob", 0.0));
                anchors.emplace_back(tid, prob);
                i = e + 1;
            } else {
                i = skip_json_value(raw_anchors, i);
            }
        }
    }

    const auto packet = strix::neuralese::encode_latent_packet(vecs, anchors);
    if (packet.empty()) {
        sink.send_json(400, "{\"ok\":false,\"error\":\"Failed to encode NLAT v1 packet (check matching dimensions)\"}");
        return;
    }

    const size_t dim            = vecs[0].size();
    const size_t raw_fp32_bytes = vecs.size() * dim * sizeof(float);
    const double ratio          = (packet.size() > 0)
        ? (static_cast<double>(raw_fp32_bytes) / static_cast<double>(packet.size()))
        : 0.0;
    const std::string b64 = strix::neuralese::base64_encode(packet);

    std::ostringstream oss;
    oss << "{\"ok\":true,\"format\":\"NLAT/1\",\"source\":\"" << source
        << "\",\"dim\":" << dim
        << ",\"num_vectors\":" << vecs.size()
        << ",\"num_anchors\":" << anchors.size()
        << ",\"raw_fp32_bytes\":" << raw_fp32_bytes
        << ",\"packet_bytes\":" << packet.size()
        << ",\"compression_ratio\":" << ratio
        << ",\"packet_b64\":\"" << json_escape(b64) << "\"}";
    sink.send_json(200, oss.str());
}

void handle_neuralese_similarity_endpoint(const ResponseSink& sink, const std::string& body) {
    std::string b64_a = get_json_str(body, "packet_a", "");
    if (b64_a.empty()) b64_a = get_json_str(body, "a", "");
    std::string b64_b = get_json_str(body, "packet_b", "");
    if (b64_b.empty()) b64_b = get_json_str(body, "b", "");

    if (b64_a.empty() || b64_b.empty()) {
        sink.send_json(400, "{\"ok\":false,\"error\":\"Missing required 'packet_a' and 'packet_b' base64 NLAT v1 packets\"}");
        return;
    }

    std::vector<uint8_t> raw_a, raw_b;
    std::string err;
    if (!strix::neuralese::base64_decode(b64_a, raw_a, &err)) {
        sink.send_json(400, "{\"ok\":false,\"error\":\"Invalid base64 in packet_a: " + json_escape(err) + "\"}");
        return;
    }
    if (!strix::neuralese::base64_decode(b64_b, raw_b, &err)) {
        sink.send_json(400, "{\"ok\":false,\"error\":\"Invalid base64 in packet_b: " + json_escape(err) + "\"}");
        return;
    }

    strix::neuralese::LatentPacket pa, pb;
    if (!strix::neuralese::decode_latent_packet(raw_a, pa, &err)) {
        sink.send_json(400, "{\"ok\":false,\"error\":\"Invalid NLAT v1 packet_a: " + json_escape(err) + "\"}");
        return;
    }
    if (!strix::neuralese::decode_latent_packet(raw_b, pb, &err)) {
        sink.send_json(400, "{\"ok\":false,\"error\":\"Invalid NLAT v1 packet_b: " + json_escape(err) + "\"}");
        return;
    }
    if (pa.dim != pb.dim || pa.vectors.empty() || pb.vectors.empty()) {
        sink.send_json(400, "{\"ok\":false,\"error\":\"NLAT v1 packet dimension mismatch or empty vectors\"}");
        return;
    }

    const float sim = strix::neuralese::latent_packet_similarity(pa, pb);
    std::ostringstream oss;
    oss << "{\"ok\":true,\"cosine_similarity\":" << sim
        << ",\"dim\":" << pa.dim
        << ",\"vectors_a\":" << pa.vectors.size()
        << ",\"vectors_b\":" << pb.vectors.size() << "}";
    sink.send_json(200, oss.str());
}

void dispatch_http_request(ServerContext&           ctx,
                           const ParsedHttpRequest& req,
                           const ResponseSink&      raw_sink) {
    std::string req_origin;
    if (auto it = req.headers.find("origin"); it != req.headers.end()) {
        req_origin = it->second;
    }
    ResponseSink sink = raw_sink;
    sink.allowed_origin = resolve_allowed_cors_origin(req_origin, ctx.allowed_cors_origins);

    if (req.method == "OPTIONS") {
        if (!req_origin.empty() && sink.allowed_origin.empty()) {
            sink.send_json(403, "{\"error\":{\"message\":\"CORS origin not allowed\",\"type\":\"forbidden\"}}");
            return;
        }
        sink.send_no_content();
        return;
    }

    if (req.path == "/health") {
#if STRIX_HAS_VULKAN
        if ((!ctx.is_gemma4 && !ctx.is_dory2 && !ctx.is_nemotron_h && !ctx.is_dense_gqa && ctx.engine.runner.is_device_lost()) ||
            (ctx.is_nemotron_h && ctx.nemotron_h && ctx.nemotron_h->is_device_lost())) {
            sink.send_json(503,
                "{\"status\":\"error\",\"error\":{\"message\":\"Vulkan GPU device lost (VK_ERROR_DEVICE_LOST); restart required\",\"type\":\"server_error\"}}");
            return;
        }
#endif
        std::string body = std::string("{\"status\":\"ok\",\"version\":\"") + STRIX_VERSION_STRING
                         + "\",\"abi_version\":" + std::to_string(STRIX_ABI_VERSION);
#if STRIX_HAS_VULKAN
        if (!ctx.is_gemma4 && !ctx.is_dory2 && !ctx.is_nemotron_h && !ctx.is_dense_gqa) {
            const auto& emgr = ctx.engine.runner.expert_memory_manager();
            if (emgr.is_initialized()) {
                const auto et = emgr.telemetry();
                char ebuf[640];
                std::snprintf(ebuf, sizeof(ebuf),
                              ",\"expert_cache_hit_rate\":%.6f,"
                              "\"expert_cache\":{\"enabled\":true,\"budget_mb\":%u,\"hit_rate\":%.6f,"
                              "\"hits\":%llu,\"misses\":%llu,\"evictions\":%llu,\"dma_promotions\":%llu,"
                              "\"cpu_splits\":%llu,\"slabs_used\":%u,\"slabs_total\":%u,\"host_released_mb\":%.2f,"
                              "\"shallow_retention_bias\":%.2f,\"fate_recall\":%.6f,"
                              "\"fate_prefetches_issued\":%llu,\"fate_prefetch_hits\":%llu,"
                              "\"strixe2_cold_registered\":%llu,\"mixed_bit_htq2_slabs\":%llu}",
                              et.hit_rate(),
                              emgr.config().vram_expert_budget_mb,
                              et.hit_rate(),
                              static_cast<unsigned long long>(et.tier0_hits),
                              static_cast<unsigned long long>(et.tier0_misses),
                              static_cast<unsigned long long>(et.evictions),
                              static_cast<unsigned long long>(et.dma_promotions),
                              static_cast<unsigned long long>(et.cpu_split_events),
                              emgr.tier0_resident_count(),
                              emgr.tier0_capacity(),
                              static_cast<double>(et.host_bytes_released) / (1024.0 * 1024.0),
                              emgr.config().shallow_retention_bias,
                              et.fate_recall(),
                              static_cast<unsigned long long>(et.fate_prefetches_issued),
                              static_cast<unsigned long long>(et.fate_prefetch_hits),
                              static_cast<unsigned long long>(et.strixe2_cold_registered),
                              static_cast<unsigned long long>(et.mixed_bit_htq2_slabs));
                body += ebuf;
            } else {
                body += ",\"expert_cache\":{\"enabled\":false}";
            }
        }
#endif
        if (ctx.is_gemma4 && ctx.gemma4) {
            const auto kvs = ctx.gemma4->kv_memory_stats();
            char gbuf[448];
            std::snprintf(gbuf, sizeof(gbuf),
                          ",\"backend\":\"%s\",\"direct_moe\":%s,\"mtp\":%s,\"mtp_gpu\":%s,"
                          "\"kv_cache\":{\"fp16\":%s,\"turboquant_3bit\":%s,\"lean_attn_streamk\":%s,\"actual_mb\":%.2f,\"naive_f32_mb\":%.2f,"
                          "\"savings_pct\":%.2f,\"swa_layers\":%d,\"global_layers\":%d,\"shared_layers\":%d,\"host_freed\":%s}",
                          ctx.gemma4->execution_backend(),
                          ctx.gemma4->has_vulkan_direct_moe() ? "true" : "false",
                          ctx.gemma4->has_mtp() ? "true" : "false",
                          ctx.gemma4->has_mtp_gpu() ? "true" : "false",
                          kvs.kv_fp16 ? "true" : "false",
                          kvs.kv_turboquant ? "true" : "false",
                          kvs.lean_attn_streamk ? "true" : "false",
                          static_cast<double>(kvs.actual_kv_bytes) / (1024.0 * 1024.0),
                          static_cast<double>(kvs.naive_full_ctx_fp32_bytes) / (1024.0 * 1024.0),
                          kvs.savings_pct(),
                          kvs.swa_layers, kvs.global_layers, kvs.shared_kv_layers,
                          kvs.host_kv_released ? "true" : "false");
            body += gbuf;
        }
        if (ctx.is_dory2 && ctx.dory2) {
            const auto& ds = ctx.dory2->adaptive_stats();
            const auto& dc = ctx.dory2->config();
            char dbuf[384];
            std::snprintf(dbuf, sizeof(dbuf),
                          ",\"dory2\":{\"num_loops\":%d,\"kv_cache_mode\":\"%s\","
                          "\"early_exit_tau\":%.4f,\"early_exit_min_loops\":%d,"
                          "\"tokens_processed\":%llu,\"avg_loops\":%.3f,\"early_exits\":%llu,\"early_exit_rate\":%.4f}",
                          dc.num_loops,
                          strix::dory2_kv_cache_mode_name(dc.kv_cache_mode),
                          dc.early_exit_tau,
                          dc.early_exit_min_loops,
                          static_cast<unsigned long long>(ds.tokens_processed),
                          ds.avg_loops(),
                          static_cast<unsigned long long>(ds.early_exits),
                          ds.early_exit_rate());
            body += dbuf;
        }
        if (ctx.is_dense_gqa && ctx.dense_gqa) {
            const auto& dc = ctx.dense_gqa->config();
            const auto kvs = ctx.dense_gqa->kv_memory_stats();
            char dgbuf[448];
            std::snprintf(dgbuf, sizeof(dgbuf),
                          ",\"backend\":\"%s\",\"dense_gqa\":{\"arch\":\"%s\",\"layers\":%d,\"d_model\":%d,"
                          "\"n_heads\":%d,\"n_kv_heads\":%d,\"head_dim\":%d,\"swa_layers\":%d,\"global_layers\":%d,"
                          "\"sliding_window\":%d,\"kv_fp16\":%s,\"kv_int8\":%s,\"kv_k8v3\":%s,\"actual_kv_mb\":%.2f}",
                          ctx.dense_gqa->execution_backend(),
                          dc.arch_name.c_str(), dc.n_layers, dc.d_model,
                          dc.n_heads, dc.n_kv_heads, dc.head_dim,
                          kvs.swa_layers, kvs.global_layers, kvs.sliding_window,
                          kvs.kv_fp16 ? "true" : "false",
                          kvs.kv_int8 ? "true" : "false",
                          kvs.kv_k8v3 ? "true" : "false",
                          static_cast<double>(kvs.actual_kv_bytes) / (1024.0 * 1024.0));
            body += dgbuf;
        }
        body += ctx.horizon_mgr.health_json_fragment();
        body += "}";
        sink.send_json(200, body);
        return;
    }

    if (!ctx.api_key.empty()) {
        std::string candidate;
        if (auto it = req.headers.find("authorization"); it != req.headers.end()) {
            const std::string val = trim_ws(it->second);
            if (val.size() >= 7 && to_lower_ascii(val.substr(0, 7)) == "bearer ") {
                candidate = trim_ws(val.substr(7));
            }
        }
        if (candidate.empty()) {
            if (auto it = req.headers.find("x-api-key"); it != req.headers.end()) {
                candidate = trim_ws(it->second);
            }
        }
        if (candidate.empty() || !constant_time_equals(candidate, ctx.api_key)) {
            sink.send_json(401, "{\"error\":{\"message\":\"Unauthorized\",\"type\":\"authentication_error\"}}");
            return;
        }
    }

    if (req.path == "/v1/models" || req.path == "/models") {
#if STRIX_HAS_VULKAN
        const std::string mid = ctx.is_gemma4
            ? ctx.gemma4_model_name
            : (ctx.is_dory2
                ? ctx.dory2_model_name
                : (ctx.is_nemotron_h
                    ? ctx.nemotron_h_model_name
                    : (ctx.is_dense_gqa
                        ? ctx.dense_gqa_model_name
                        : std::string(ctx.engine.runner.is_nemochonk() ? "nemochonk-nano-95b-a7b" : "qwen4-35b-a3b"))));
#else
        const std::string mid = ctx.is_dory2
            ? ctx.dory2_model_name
            : (ctx.is_nemotron_h
                ? ctx.nemotron_h_model_name
                : (ctx.is_dense_gqa ? ctx.dense_gqa_model_name : ctx.gemma4_model_name));
#endif
        std::string json = ctx.team_router.enabled()
            ? ctx.team_router.build_models_json(mid)
            : ("{\"object\":\"list\",\"data\":[{\"id\":\"" + mid + "\",\"object\":\"model\",\"created\":1733356800,\"owned_by\":\"glacier-strix\"}]}");
        sink.send_json(200, json);
        return;
    }

    if (req.method == "GET" && (req.path == "/v1/team" || req.path == "/v1/swarm")) {
        if (ctx.team_router.enabled() && query_has_flag(req.query, "probe")) {
            ctx.team_router.probe_all_members();
        }
        sink.send_json(200, ctx.team_router.build_team_status_json());
        return;
    }

    if (req.method == "POST" && (req.path == "/v1/team/reload" || req.path == "/v1/swarm/reload")) {
        const std::string override_path = get_json_str(req.body, "path", "");
        if (!override_path.empty()) {
            sink.send_json(403,
                "{\"ok\":false,\"error\":\"HTTP override of team config path is disabled; reload uses startup --team path only\"}");
            return;
        }
        if (!ctx.team_router.enabled()) {
            sink.send_json(400,
                "{\"ok\":false,\"error\":\"Team mode is not enabled (start strix-serve with --team <path>)\"}");
            return;
        }
        std::string rerr;
        if (!ctx.team_router.reload("", &rerr)) {
            sink.send_json(400, "{\"ok\":false,\"error\":\"" + json_escape(rerr) + "\"}");
            return;
        }
        const auto snap = ctx.team_router.status_snapshot();
        std::printf("[strix-team] Hot-reloaded team '%s' (%zu members) from %s\n",
                    ctx.team_router.team_name().c_str(), snap.size(), ctx.team_router.config_path().c_str());
        std::fflush(stdout);
        std::string ok_js = "{\"ok\":true,\"team_name\":\"" + json_escape(ctx.team_router.team_name())
                          + "\",\"members\":" + std::to_string(snap.size()) + "}";
        sink.send_json(200, ok_js);
        return;
    }

    if (req.method == "POST" && (req.path == "/v1/team/dispatch" || req.path == "/v1/swarm/dispatch")) {
        if (!ctx.team_router.enabled()) {
            sink.send_json(400,
                "{\"error\":{\"message\":\"Team mode is not enabled (start strix-serve with --team <path>)\",\"type\":\"invalid_request_error\"}}");
            return;
        }
        auto local_fn = [&ctx](const std::string& task_body, const strix::team::TeamMemberConfig& m) {
            return run_local_chat_buffered(ctx, task_body, m.id);
        };
        const bool want_stream = strix::team::get_json_bool(req.body, "stream", false);
        if (!want_stream) {
            const auto [status_code, resp_json] = ctx.team_router.dispatch(req.body, local_fn);
            sink.send_json(status_code, resp_json);
            return;
        }

        bool stream_started = false;
        bool stream_broken  = false;
        const auto [status_code, resp_json] = ctx.team_router.dispatch(
            req.body,
            local_fn,
            [&](const std::string& event_name, const std::string& data_json) {
                if (stream_broken) return;
                if (!stream_started) {
                    if (!sink.begin_stream(200, "text/event-stream", /*is_sse=*/true)) {
                        stream_broken = true;
                        return;
                    }
                    stream_started = true;
                }
                const std::string frame = "event: " + event_name + "\ndata: " + data_json + "\n\n";
                if (!sink.write_stream_chunk(frame)) {
                    stream_broken = true;
                }
            });

        if (!stream_started) {
            sink.send_json(status_code, resp_json);
            return;
        }
        if (!stream_broken) {
            (void)sink.write_stream_chunk("data: [DONE]\n\n");
        }
        sink.end_stream();
        return;
    }

    if (req.method == "POST" && req.path == "/v1/neuralese/encode") {
        if (ctx.is_gemma4) {
            sink.send_json(501, "{\"ok\":false,\"error\":\"neuralese hidden-state capture is not enabled on Gemma4Runner\"}");
            return;
        }
#if STRIX_HAS_VULKAN
        handle_neuralese_encode_endpoint(ctx, ctx.engine.runner, sink, req.body);
#else
        sink.send_json(501, "{\"ok\":false,\"error\":\"Vulkan backend disabled\"}");
#endif
        return;
    }

    if (req.method == "POST" && req.path == "/v1/neuralese/similarity") {
        handle_neuralese_similarity_endpoint(sink, req.body);
        return;
    }

    if (req.method == "POST" && req.path == "/v1/debug/steer") {
        if (ctx.is_gemma4) {
            sink.send_json(501, "{\"ok\":false,\"error\":\"debug steering is not supported on Gemma4Runner\"}");
            return;
        }
#if STRIX_HAS_VULKAN
        handle_debug_steer_endpoint(ctx, ctx.engine.runner, sink, req.body);
#else
        sink.send_json(501, "{\"ok\":false,\"error\":\"Vulkan backend disabled\"}");
#endif
        return;
    }

    if (req.method == "POST" && req.path == "/v1/debug/probe") {
        if (ctx.is_gemma4) {
            sink.send_json(501, "{\"ok\":false,\"error\":\"debug hidden-state probe is not supported on Gemma4Runner\"}");
            return;
        }
#if STRIX_HAS_VULKAN
        handle_debug_probe_endpoint(ctx, ctx.engine.runner, sink, req.body);
#else
        sink.send_json(501, "{\"ok\":false,\"error\":\"Vulkan backend disabled\"}");
#endif
        return;
    }

    if (req.method == "POST" && (req.path == "/completion" || req.path == "/v1/completions" || req.path == "/completions")) {
        std::string raw_prompt = get_json_str(req.body, "prompt", "");
        const bool is_llama_ep = (req.path == "/completion");
        const int32_t max_tok_req = static_cast<int32_t>(
            get_json_num(req.body, is_llama_ep ? "n_predict" : "max_tokens",
                         get_json_num(req.body, "max_tokens", 64.0)));
        const float temp  = static_cast<float>(get_json_num(req.body, "temperature", 0.0));
        const int32_t tk  = static_cast<int32_t>(get_json_num(req.body, "top_k", 20.0));
        const float tp    = static_cast<float>(get_json_num(req.body, "top_p", 1.0));
        const uint64_t sd = static_cast<uint64_t>(std::max(0.0, get_json_num(req.body, "seed", 42.0)));
        const int32_t n_probs = std::clamp<int32_t>(
            static_cast<int32_t>(get_json_num(req.body, is_llama_ep ? "n_probs" : "logprobs", 0.0)),
            0, strix::LogprobConfig::kMaxTopLogprobs);
        const bool cache_prompt = get_json_bool(req.body, "cache_prompt", true);

        const strix::Qwen4Tokenizer* tok_ptr = nullptr;
        int32_t max_ctx = 0;
        if (ctx.is_dense_gqa && ctx.dense_gqa) {
            tok_ptr = &ctx.dense_gqa->tokenizer();
            max_ctx = ctx.dense_gqa->config().max_seq_len;
        } else if (ctx.is_gemma4 && ctx.gemma4) {
            tok_ptr = &ctx.gemma4->tokenizer();
            max_ctx = ctx.gemma4->config().max_seq_len;
        } else if (ctx.is_dory2 && ctx.dory2) {
            tok_ptr = &ctx.dory2->tokenizer();
            max_ctx = ctx.dory2->config().max_seq_len;
        } else if (ctx.is_nemotron_h && ctx.nemotron_h) {
            tok_ptr = &ctx.nemotron_h->tokenizer();
            max_ctx = ctx.nemotron_h->config().max_seq_len;
        }
#if STRIX_HAS_VULKAN
        else {
            tok_ptr = &ctx.engine.runner.tokenizer();
            max_ctx = ctx.engine.runner.config().max_seq_len;
        }
#endif
        if (!tok_ptr) {
            sink.send_json(500, "{\"error\":{\"message\":\"No active model\",\"type\":\"server_error\"}}");
            return;
        }
        std::vector<int32_t> prompt_ids = tok_ptr->encode(raw_prompt, /*parse_special=*/true, tok_ptr->add_bos_token());
        if (prompt_ids.empty() || static_cast<int32_t>(prompt_ids.size()) >= max_ctx - 2) {
            sink.send_json(400, "{\"error\":{\"message\":\"Invalid or too-long prompt\",\"type\":\"invalid_request_error\"}}");
            return;
        }
        const int32_t max_tok = std::clamp<int32_t>(max_tok_req, 1, max_ctx - static_cast<int32_t>(prompt_ids.size()) - 1);

        strix::server::Dory2RequestControls dory2_ctrl{};
        if (ctx.is_dory2 && ctx.dory2) {
            int dstatus = 200;
            std::string derr_json;
            if (!strix::server::parse_dory2_request_controls(
                    req.body, ctx.dory2->config().num_loops, ctx.dory2->config().max_loops,
                    dory2_ctrl, dstatus, derr_json)) {
                sink.send_json(dstatus, derr_json);
                return;
            }
        }

        LocalGpuLease lease(ctx, true);
        std::string dory2_guard_err;
        strix::server::ScopedDory2LoopGuard<strix::Dory2Runner> dory2_guard(
            (ctx.is_dory2 && ctx.dory2) ? ctx.dory2.get() : nullptr, dory2_ctrl, &dory2_guard_err);
        if (!dory2_guard.ok()) {
            sink.send_json(400, strix::server::make_openai_error_json(
                dory2_guard_err.empty() ? "Failed to apply Dory 2.0 loop_count" : dory2_guard_err,
                "invalid_request_error", "dory2_loop_error"));
            return;
        }
        if (!cache_prompt && ctx.is_dense_gqa && ctx.dense_gqa) {
            ctx.dense_gqa->clear_prefix_cache();
            ctx.dense_gqa->reset();
        }
        strix_gen_params_t gp{};
        gp.max_tokens  = max_tok;
        gp.temperature = temp;
        gp.top_k       = tk;
        gp.top_p       = tp;
        gp.seed        = sd;

        strix_metrics_t metrics{};
        std::string full_text;
        auto cb = [](int32_t /*tid*/, const char* piece, void* ud) -> int {
            static_cast<std::string*>(ud)->append(piece);
            return 0;
        };
        strix::LogprobConfig lp_cfg{};
        lp_cfg.enabled      = (n_probs > 0);
        lp_cfg.top_logprobs = n_probs;
        std::vector<strix::TokenLogprobRecord> lp_recs;
        auto lp_cb = [](const strix::TokenLogprobRecord& rec, void* ud) {
            static_cast<std::vector<strix::TokenLogprobRecord>*>(ud)->push_back(rec);
        };
        const strix::LogprobConfig* lp_ptr = lp_cfg.enabled ? &lp_cfg : nullptr;
        strix::TokenLogprobCallback lcb_ptr = lp_cfg.enabled ? lp_cb : nullptr;
        void* lud_ptr = lp_cfg.enabled ? &lp_recs : nullptr;

        int32_t gen_rc = -1;
        if (ctx.is_dense_gqa && ctx.dense_gqa) {
            gen_rc = ctx.dense_gqa->generate(prompt_ids.data(), static_cast<int32_t>(prompt_ids.size()),
                                             gp, cb, &full_text, &metrics, lp_ptr, lcb_ptr, lud_ptr);
        } else if (ctx.is_gemma4 && ctx.gemma4) {
            gen_rc = ctx.gemma4->generate(prompt_ids.data(), static_cast<int32_t>(prompt_ids.size()),
                                          gp, cb, &full_text, &metrics, lp_ptr, lcb_ptr, lud_ptr);
        } else if (ctx.is_dory2 && ctx.dory2) {
            gen_rc = ctx.dory2->generate(prompt_ids.data(), static_cast<int32_t>(prompt_ids.size()),
                                         gp, cb, &full_text, &metrics);
        } else if (ctx.is_nemotron_h && ctx.nemotron_h) {
            gen_rc = ctx.nemotron_h->generate(prompt_ids.data(), static_cast<int32_t>(prompt_ids.size()),
                                              gp, cb, &full_text, &metrics);
        }
#if STRIX_HAS_VULKAN
        else {
            gen_rc = ctx.engine.generate(prompt_ids.data(), static_cast<int32_t>(prompt_ids.size()),
                                         gp, cb, &full_text, &metrics, lp_ptr, lcb_ptr, lud_ptr);
        }
#endif
        if (gen_rc < 0) {
            sink.send_json(500, "{\"error\":{\"message\":\"Completion generation failed\",\"type\":\"server_error\"}}");
            return;
        }
        std::ostringstream js;
        if (is_llama_ep) {
            js << "{\"content\":\"" << json_escape(full_text) << "\""
               << ",\"tokens_predicted\":" << metrics.generated_tokens
               << ",\"tokens_evaluated\":" << metrics.prompt_tokens
               << ",\"timings\":{\"prompt_n\":" << metrics.prompt_tokens
               << ",\"prompt_ms\":" << metrics.prefill_ms
               << ",\"prompt_per_second\":" << metrics.prefill_tok_per_sec
               << ",\"predicted_n\":" << metrics.generated_tokens
               << ",\"predicted_ms\":" << metrics.decode_ms
               << ",\"predicted_per_second\":" << metrics.decode_tok_per_sec << "}";
            if (!lp_recs.empty()) {
                js << ",\"completion_probabilities\":[";
                for (size_t i = 0; i < lp_recs.size(); ++i) {
                    if (i > 0) js << ',';
                    const auto& r = lp_recs[i];
                    const std::string tstr = tok_ptr->decode_token(r.token_id, false);
                    js << "{\"id\":" << r.token_id << ",\"token\":\"" << json_escape(tstr)
                       << "\",\"logprob\":" << r.logprob << ",\"top_logprobs\":[";
                    for (size_t j = 0; j < r.top_logprobs.size(); ++j) {
                        if (j > 0) js << ',';
                        const std::string ts = tok_ptr->decode_token(r.top_logprobs[j].token_id, false);
                        js << "{\"id\":" << r.top_logprobs[j].token_id
                           << ",\"token\":\"" << json_escape(ts)
                           << "\",\"logprob\":" << r.top_logprobs[j].logprob << "}";
                    }
                    js << "]}";
                }
                js << "]";
            }
            js << "}";
        } else {
            js << "{\"object\":\"text_completion\",\"choices\":[{\"index\":0,\"text\":\"" << json_escape(full_text) << "\"";
            if (!lp_recs.empty()) {
                js << ",\"logprobs\":{\"tokens\":[";
                for (size_t i = 0; i < lp_recs.size(); ++i) {
                    if (i > 0) js << ',';
                    js << "\"" << json_escape(tok_ptr->decode_token(lp_recs[i].token_id, false)) << "\"";
                }
                js << "],\"top_logprobs\":[";
                for (size_t i = 0; i < lp_recs.size(); ++i) {
                    if (i > 0) js << ',';
                    js << "{";
                    for (size_t j = 0; j < lp_recs[i].top_logprobs.size(); ++j) {
                        if (j > 0) js << ',';
                        js << "\"" << json_escape(tok_ptr->decode_token(lp_recs[i].top_logprobs[j].token_id, false))
                           << "\":" << lp_recs[i].top_logprobs[j].logprob;
                    }
                    js << "}";
                }
                js << "]}";
            }
            js << ",\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":" << metrics.prompt_tokens
               << ",\"completion_tokens\":" << metrics.generated_tokens
               << ",\"total_tokens\":" << (metrics.prompt_tokens + metrics.generated_tokens) << "}}";
        }
        sink.send_json(200, js.str());
        return;
    }

    if (req.method == "GET" && req.path == "/v1/admin/horizon/status") {
        sink.send_json(200, ctx.horizon_mgr.status_json());
        return;
    }

    if (req.method == "POST" && req.path == "/v1/admin/horizon/resume") {
        int hstatus = 200;
        std::string hresp;
        ctx.horizon_mgr.handle_resume_request(req.body, hstatus, hresp);
        sink.send_json(hstatus, hresp);
        return;
    }

    if (req.method == "POST" && (req.path == "/v1/chat/completions" || req.path == "/chat/completions")) {
        handle_routed_chat_http(ctx, sink, req);
        return;
    }

    sink.send_not_found();
}

void handle_client_connection(ServerContext& ctx, SocketHandle cfd, bool peer_is_loopback) {
    // Auto-detect StrixLink-PQ v1 ("SLPQ") vs plaintext HTTP on the same TCP port!
    if (strix::link::peek_is_strix_link(static_cast<strix::link::NativeSocket>(cfd), 2000)) {
        if (!ctx.link_psk.valid) {
            std::fprintf(stderr, "[strix-link] Rejected SLPQ connection: no cluster PSK configured (--link-psk-file / --link-psk-env)\n");
            std::fflush(stderr);
            close_socket(cfd);
            return;
        }
        std::string lerr;
        const bool ok = strix::link::serve_http_over_strix_link(
            static_cast<strix::link::NativeSocket>(cfd),
            ctx.link_psk,
            [&ctx](const strix::link::LinkServerRequest& lreq, strix::link::LinkResponseWriter& writer) -> bool {
                ParsedHttpRequest req;
                req.method = lreq.method;
                req.path   = lreq.path;
                req.query  = lreq.query;
                req.body   = lreq.body;
                for (const auto& [hk, hv] : lreq.headers) {
                    std::string lk = hk;
                    std::transform(lk.begin(), lk.end(), lk.begin(),
                                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
                    req.headers[std::move(lk)] = hv;
                }
                ResponseSink sink{kInvalidSocket, &writer};
                dispatch_http_request(ctx, req, sink);
                return !writer.broken();
            },
            /*compress=*/true,
            /*handshake_timeout_ms=*/5000,
            /*idle_timeout_ms=*/120000,
            &lerr);
        if (!ok && !lerr.empty()) {
            std::fprintf(stderr, "[strix-link] Session closed: %s\n", lerr.c_str());
            std::fflush(stderr);
        }
        // serve_http_over_strix_link always closes cfd before returning.
        return;
    }

    // Plaintext HTTP connection
    if (ctx.require_secure_lan && !peer_is_loopback) {
        send_json_response(
            cfd, 403,
            "{\"error\":{\"message\":\"Plaintext LAN HTTP is disabled (--require-secure-lan); connect via StrixLink-PQ (strixs://)\",\"type\":\"forbidden\"}}");
        close_socket(cfd);
        return;
    }

    ParsedHttpRequest req;
    if (!read_http_request(cfd, req)) {
        close_socket(cfd);
        return;
    }

    ResponseSink sink{cfd, nullptr};
    dispatch_http_request(ctx, req, sink);
    close_socket(cfd);
}

} // namespace

int main(int argc, char** argv) {
#ifdef _WIN32
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    std::signal(SIGINT, on_sigint);
    std::signal(SIGTERM, on_sigint);
#ifdef SIGBREAK
    std::signal(SIGBREAK, on_sigint);
#endif
    WsaGuard wsa_guard;
    if (!wsa_guard.ok) {
        std::fprintf(stderr, "[strix-serve] WSAStartup failed\n");
        return 1;
    }
#else
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    struct sigaction sa{};
    sa.sa_handler = on_sigint;
    sigemptyset(&sa.sa_mask);
    sa.sa_flags = 0; // NO SA_RESTART -> SIGTERM/SIGINT interrupts accept/poll immediately!
    sigaction(SIGINT, &sa, nullptr);
    sigaction(SIGTERM, &sa, nullptr);
    std::signal(SIGPIPE, SIG_IGN);
#endif

    std::string model_path;
    std::string mmproj_path;
    std::string mtp_override_path;
    std::string steer_path;
    std::string default_effort;
    bool        steer_thinking_only = false;
    std::string team_config_path;
    std::string link_psk_file;
    std::string link_psk_env;
    bool        require_secure_lan = false;
    std::string host = "127.0.0.1";
    int         port = 8080;
    std::string api_key = (std::getenv("STRIX_API_KEY") != nullptr) ? std::getenv("STRIX_API_KEY") : "";
    bool        allow_unauthenticated_lan = false;
    std::string debug_allowed_dir;
    std::vector<std::string> allowed_cors_origins;
    bool        prefix_cache = true;
    bool        mtp_adaptive = false;
    bool        mtp_depth_explicit = false;
    int32_t     mtp_shortlist_rows = -1; // < 0 = auto, 0 = full vocab, > 0 = explicit shortlist rows
    int         prompt_lookup_flag = -1; // -1 = auto (ON by default when use_mtp=true), 0 = OFF, 1 = ON
    int         hybrid_router_flag = -1; // -1 = auto (ON when both DFlash2 and MTP loaded), 0 = OFF, 1 = ON
    int32_t     lookup_max = 6;
    bool        enable_suffix_decoding = false;
    int32_t     suffix_max_nodes = strix::DraftTree::kMaxNodes;
    int32_t     suffix_min_match = 2;
    bool        suffix_disable_wide_moe = false;
    std::string suffix_corpus_path;
    int32_t     dory2_num_loops      = 0;     // <= 0 -> GGUF dory2.num_loops
    int32_t     dory2_kv_mode        = -1;    // < 0 -> GGUF default; 0 = per_loop; 1 = last_loop
    float       dory2_early_exit_tau = 0.0f;  // <= 0 -> disabled; > 0 -> Ouro adaptive early-exit tau
    int32_t     dory2_min_loops      = 2;     // minimum loops before Ouro early-exit check
    bool        kv_force_f32         = false;
    bool        kv_turboquant        = false;
    bool        kv_k8v3              = false;
    strix::server::HorizonServerConfig horizon_cfg{};
    float       modes_top_p          = 0.0f;  // Opt-in MoDES (arXiv:2511.15690) top-p expert skipping
    float       xattention_keep      = 0.0f;  // Opt-in tiled XAttention global prefill keep ratio (0=off, rec 0.20..0.30)
    uint32_t    xattention_stride    = 16u;   // XAttention antidiagonal stride (8 or 16)
    bool        force_cpu       = false;

    strix::RuntimeOptions opts{};
    opts.max_seq_len = 16384;
    opts.max_batch   = 512;
    opts.use_mtp     = true;
    opts.mtp_depth   = 2;
    if (const char* e = std::getenv("STRIX_ENGRAM_DIRECT")) {
        try_set_opt_engram_direct(opts, (std::atoi(e) != 0) ? 1 : 0);
    }
    if (const char* e = std::getenv("STRIX_HYBRID_ROUTER")) {
        hybrid_router_flag = (std::atoi(e) != 0) ? 1 : 0;
        if (hybrid_router_flag == 1) opts.use_mtp = true;
    }
    if (const char* e = std::getenv("STRIX_DRAFTER_LONG_CTX")) {
        const int32_t v = std::atoi(e);
        if (v > 0) try_set_opt_drafter_long_ctx(opts, v);
    }
    if (const char* e = std::getenv("STRIX_CACHE_DISK")) {
        try_set_opt_cache_disk_dir(opts, e);
    }
    if (const char* e = std::getenv("STRIX_CACHE_DISK_GB")) {
        try_set_opt_cache_disk_gb(opts, std::max(0, std::atoi(e)));
    }
    if (const char* e = std::getenv("STRIX_MOE_CPU_LAYERS")) {
        const int32_t v = std::atoi(e);
        if (v >= 0) opts.moe_cpu_layers = v;
    }
    if (const char* e = std::getenv("STRIX_VRAM_BUDGET_GB")) {
        const float v = std::strtof(e, nullptr);
        if (v > 0.0f) opts.vram_budget_gb = v;
    }
    if (const char* e = std::getenv("STRIX_ARENA_BUDGET_MB")) {
        const long long v = std::strtoll(e, nullptr, 10);
        if (v > 0) opts.arena_budget_mb = static_cast<uint32_t>(std::min<long long>(v, UINT32_MAX));
    }

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next_val = [&]() -> std::string {
            if (i + 1 >= argc) { std::fprintf(stderr, "Missing value for %s\n", a.c_str()); std::exit(2); }
            return argv[++i];
        };
        if (a == "-h" || a == "--help") {
            std::printf(
                "Usage: %s -m <trunk.gguf> [--engram <ple.gguf>] [--shortlist <bin>] [--team <team.json>] "
                "[--host 127.0.0.1] [--port 8080] [--ctx 16384] [--batch 512] "
                "[--arena-mb N] [--expert-vram-mb N | --vram-expert-mb N] [--gmoe-profile <path>] [--strixe2-dir <dir>] [--flatquant-factors <path>] [--eora <path>] [--no-async-prefetch] "
                "[--moe-cpu-layers N] [--kv fp16|int8] [--kv-tier vram|horizon] [--horizon-kv-dir <dir>] [--horizon-kv-quota-gb N] [--horizon-kv-top-k K] "
                "[--dory-loops K] [--num-loops K] [--override-kv key=type:val] [--dory2-kv-mode per_loop|last_loop] [--force-cpu]\n",
                argv[0]);
            return 0;
        }
        else if (a == "-m" || a == "--model")          model_path = next_val();
        else if (a == "--engram" || a == "--ple") opts.engram_gguf_path = next_val();
        else if (a == "--engram-direct")          try_set_opt_engram_direct(opts, 1);
        else if (a == "--no-engram-direct")       try_set_opt_engram_direct(opts, 0);
        else if (a == "--mtp-gguf")               opts.mtp_gguf_path = next_val();
        else if (a == "--mmproj")                 mmproj_path = next_val();
        else if (a == "--steer")                  steer_path = next_val();
        else if (a == "--default-effort") {
            std::string raw_de = next_val();
            bool dummy_draft = false;
            if (!normalize_reasoning_effort(raw_de, default_effort, dummy_draft) || default_effort.empty()) {
                std::fprintf(stderr, "Invalid --default-effort '%s' (expected off|low|medium|high|max)\n", raw_de.c_str());
                return 2;
            }
        }
        else if (a == "--steer-thinking-only")    steer_thinking_only = true;
        else if (a == "--team" || a == "--swarm") team_config_path = next_val();
        else if (a == "--link-psk-file")          link_psk_file = next_val();
        else if (a == "--link-psk-env")           link_psk_env = next_val();
        else if (a == "--require-secure-lan")     require_secure_lan = true;
        else if (a == "--api-key")                api_key = next_val();
        else if (a == "--allow-unauthenticated-lan") allow_unauthenticated_lan = true;
        else if (a == "--enable-debug-endpoints") debug_allowed_dir = next_val();
        else if (a == "--cors-origin")            allowed_cors_origins.push_back(next_val());
        else if (a == "--mtp-override")           mtp_override_path = next_val();
        else if (a == "--dflash2")                opts.dflash2_gguf_path = next_val();
        else if (a == "--dflash2-bf16")           opts.dflash2_quant_mode = 0;
        else if (a == "--dflash2-q8")             opts.dflash2_quant_mode = 1;
        else if (a == "--dflash2-q4k")            opts.dflash2_quant_mode = 2;
        else if (a == "--dflash2-full-lmhead")    opts.dflash2_full_lmhead = true;
        else if (a == "--dflash2-depth")          opts.dflash2_depth = std::clamp(std::atoi(next_val().c_str()), 1, 7);
        else if (a == "--caddtree")               opts.dflash2_caddtree = true;
        else if (a == "--no-caddtree")            opts.dflash2_caddtree = false;
        else if (a == "--caddtree-max-nodes")     opts.dflash2_caddtree_max_nodes = std::clamp(std::atoi(next_val().c_str()), 2, strix::DraftTree::kMaxNodes);
        else if (a == "--caddtree-alpha")         opts.dflash2_caddtree_alpha = std::clamp(std::strtof(next_val().c_str(), nullptr), 0.25f, 4.0f);
        else if (a == "--hybrid-router")          { hybrid_router_flag = 1; opts.use_mtp = true; }
        else if (a == "--no-hybrid-router")       hybrid_router_flag = 0;
        else if (a == "--drafter-long-ctx")       try_set_opt_drafter_long_ctx(opts, std::max(0, std::atoi(next_val().c_str())));
        else if (a == "--shortlist")              opts.shortlist_path = next_val();
        else if (a == "--csv-svd")                opts.csv_svd_path = next_val();
        else if (a == "--shader-dir")             opts.shader_dir = next_val();
        else if (a == "--host")                   host = next_val();
        else if (a == "--port")                   port = std::atoi(next_val().c_str());
        else if (a == "--ctx" || a == "-c")       opts.max_seq_len = std::atoi(next_val().c_str());
        else if (a == "--batch" || a == "-b")     { opts.max_batch = std::atoi(next_val().c_str()); opts.max_batch_explicit = true; }
        else if (a == "--mtp")                    { opts.use_mtp = (std::atoi(next_val().c_str()) != 0); opts.mtp_explicit = true; }
        else if (a == "--mtp-depth")              { opts.mtp_depth = std::atoi(next_val().c_str()); mtp_depth_explicit = true; }
        else if (a == "--mtp-shortlist-rows")     mtp_shortlist_rows = std::max(0, std::atoi(next_val().c_str()));
        else if (a == "--mtp-full-lmhead")        mtp_shortlist_rows = 0;
        else if (a == "--mtp-adaptive")           { opts.use_mtp = true; opts.mtp_explicit = true; mtp_adaptive = true; }
        else if (a == "--prompt-lookup")          prompt_lookup_flag = 1;
        else if (a == "--no-prompt-lookup")       prompt_lookup_flag = 0;
        else if (a == "--lookup-max")             lookup_max = std::atoi(next_val().c_str());
        else if (a == "--suffix-decoding")        enable_suffix_decoding = true;
        else if (a == "--suffix-max-nodes")       suffix_max_nodes = std::max(0, std::atoi(next_val().c_str()));
        else if (a == "--suffix-min-match")       suffix_min_match = std::clamp(std::atoi(next_val().c_str()), 1, 8);
        else if (a == "--suffix-corpus")          suffix_corpus_path = next_val();
        else if (a == "--suffix-disable-wide-moe") suffix_disable_wide_moe = true;
        else if (a == "--tree")                   { opts.use_mtp = true; opts.use_tree_mtp = true; }
        else if (a == "--cpu-shortlist")          opts.use_cpu_shortlist = true;
        else if (a == "--use-csv-svd")            opts.use_csv_svd = true;
        else if (a == "--exact-bithead")          opts.use_exact_bithead = true;
        else if (a == "--xattention")             xattention_keep = 0.20f;
        else if (a == "--xattention-keep")        xattention_keep = std::clamp(std::strtof(next_val().c_str(), nullptr), 0.0f, 1.0f);
        else if (a == "--xattention-stride") {
            const int sv = std::atoi(next_val().c_str());
            xattention_stride = (sv == 8) ? 8u : 16u;
        }
        else if (a == "--tidal-qsa")              opts.tidal_qsa_stride = 2;
        else if (a == "--tidal-qsa-stride")       opts.tidal_qsa_stride = std::max(0, std::atoi(next_val().c_str()));
        else if (a == "--adaptive-k")             opts.adaptive_k_threshold = std::strtof(next_val().c_str(), nullptr);
        else if (a == "--adaptive-k-min")         opts.adaptive_k_min = std::atoi(next_val().c_str());
        else if (a == "--moe-spec" || a == "--moe-spec-budget") opts.moe_spec_budget = std::max(0, std::atoi(next_val().c_str()));
        else if (a == "--modes-top-p")            modes_top_p = std::clamp(std::strtof(next_val().c_str(), nullptr), 0.0f, 1.0f);
        else if (a == "--moe-cpu-layers")         opts.moe_cpu_layers = std::max(0, std::atoi(next_val().c_str()));
        else if (a == "--vram-budget-gb")         opts.vram_budget_gb = std::max(0.0f, std::strtof(next_val().c_str(), nullptr));
        else if (a == "--arena-mb")               opts.arena_budget_mb = static_cast<uint32_t>(std::max(0, std::atoi(next_val().c_str())));
        else if (a == "--vram-expert-mb" || a == "--expert-vram-mb") opts.vram_expert_budget_mb = static_cast<uint32_t>(std::max(0, std::atoi(next_val().c_str())));
        else if (a == "--gmoe-profile")           opts.gmoe_profile_path = next_val();
        else if (a == "--strixe2-dir")            opts.strixe2_cold_dir = next_val();
        else if (a == "--flatquant-factors")      opts.flatquant_factors_path = next_val();
        else if (a == "--eora")                   opts.eora_path = next_val();
        else if (a == "--no-async-prefetch")      { opts.enable_async_prefetch = false; opts.async_prefetch_override = 0; }
        else if (a == "--async-prefetch")         { opts.enable_async_prefetch = true;  opts.async_prefetch_override = 1; }
        else if (a == "--bf16-gdn")               opts.use_bf16_deltanet_state = true;
        else if (a == "--hadamard")               opts.use_hadamard_tier2 = true;
        else if (a == "--kv") {
            std::string kv = next_val();
            if (kv == "int8" || kv == "q8" || kv == "q8_0") { opts.use_int8_kv = true; kv_force_f32 = false; kv_turboquant = false; kv_k8v3 = false; }
            else if (kv == "fp16" || kv == "f16") { opts.use_int8_kv = false; kv_force_f32 = false; kv_turboquant = false; kv_k8v3 = false; }
            else if (kv == "fp32" || kv == "f32") { opts.use_int8_kv = false; kv_force_f32 = true; kv_turboquant = false; kv_k8v3 = false; }
            else if (kv == "tq3" || kv == "turboquant" || kv == "turboquant3") { opts.use_int8_kv = false; kv_force_f32 = false; kv_turboquant = true; kv_k8v3 = false; }
            else if (kv == "k8v3") { opts.use_int8_kv = false; kv_force_f32 = false; kv_turboquant = false; kv_k8v3 = true; }
            else { std::fprintf(stderr, "Invalid --kv value '%s' (expected fp16|int8|fp32|tq3|k8v3|turboquant)\n", kv.c_str()); return 2; }
        }
        else if (a == "--kv-tier") {
            std::string tier = to_lower_ascii(trim_ws(next_val()));
            if (tier == "vram" || tier == "horizon") {
                horizon_cfg.kv_tier = tier;
            } else {
                std::fprintf(stderr, "Invalid --kv-tier value '%s' (expected vram|horizon)\n", tier.c_str());
                return 2;
            }
        }
        else if (a == "--horizon-kv-dir")         horizon_cfg.dir = next_val();
        else if (a == "--horizon-kv-quota-gb")    horizon_cfg.quota_gb = static_cast<uint32_t>(std::max(1, std::atoi(next_val().c_str())));
        else if (a == "--horizon-kv-top-k")       horizon_cfg.top_k = static_cast<uint32_t>(std::clamp(std::atoi(next_val().c_str()), 1, 256));
        else if (a == "--no-prefix-cache")        prefix_cache = false;
        else if (a == "--prefix-ram-mb")          try_set_opt_prefix_ram_mb(opts, std::max(0, std::atoi(next_val().c_str())));
        else if (a == "--cache-disk")             try_set_opt_cache_disk_dir(opts, next_val());
        else if (a == "--cache-disk-gb")          try_set_opt_cache_disk_gb(opts, std::max(0, std::atoi(next_val().c_str())));
        else if (a == "--num-loops" || a == "--dory-loops") dory2_num_loops = strix::server::clamp_dory2_loop_count(std::atoi(next_val().c_str()), 4);
        else if (a == "--override-kv") {
            std::string kv_spec = next_val();
            std::string kv_err;
            if (!strix::server::parse_dory2_kv_override(kv_spec, dory2_num_loops, dory2_kv_mode, kv_err)) {
                std::fprintf(stderr, "[strix-serve] %s\n", kv_err.c_str());
                return 2;
            }
        }
        else if (a == "--dory2-early-exit-tau")   dory2_early_exit_tau = std::max(0.0f, std::strtof(next_val().c_str(), nullptr));
        else if (a == "--dory2-min-loops")        dory2_min_loops = std::max(1, std::atoi(next_val().c_str()));
        else if (a == "--dory2-kv-mode") {
            std::string dm = next_val();
            if (dm == "per_loop")       dory2_kv_mode = 0;
            else if (dm == "last_loop") dory2_kv_mode = 1;
            else { std::fprintf(stderr, "Invalid --dory2-kv-mode '%s' (expected per_loop|last_loop)\n", dm.c_str()); return 2; }
        }
        else if (a == "--force-cpu")              force_cpu = true;
        else if (a == "--test-prefix-cache") {
#if STRIX_HAS_VULKAN
            std::string report;
            const bool ok = strix::run_prefix_cache_selftest(&report);
            std::printf("[%s] prefix-cache selftest: %s\n", ok ? "PASS" : "FAIL", report.c_str());
            return ok ? 0 : 1;
#else
            std::fprintf(stderr, "[strix-serve] --test-prefix-cache requires Vulkan backend (STRIX_HAS_VULKAN=1)\n");
            return 1;
#endif
        }
        else {
            std::fprintf(stderr, "[strix-serve] Unknown option: %s (run with --help)\n", a.c_str());
            return 2;
        }
    }

    if (host == "localhost") {
        host = "127.0.0.1";
    }
    in_addr bind_in_addr{};
    if (::inet_pton(AF_INET, host.c_str(), &bind_in_addr) != 1) {
        std::fprintf(stderr, "[strix-serve] Invalid IPv4 bind address '%s'\n", host.c_str());
        return 2;
    }
    const bool bind_is_loopback = ((ntohl(bind_in_addr.s_addr) >> 24) == 127u);
    if (!bind_is_loopback && api_key.empty() && !allow_unauthenticated_lan) {
        std::fprintf(stderr,
            "[strix-serve] Refusing to bind non-loopback address '%s' without authentication. "
            "Pass --api-key <key>, set STRIX_API_KEY, bind to 127.0.0.1, or pass --allow-unauthenticated-lan.\n",
            host.c_str());
        return 2;
    }

    if (model_path.empty()) {
        std::fprintf(stderr,
            "Usage: %s -m <trunk.gguf> [--engram <ple.gguf>] [--shortlist <bin>] [--team <team.json>] [--port 8080]\n",
            argv[0]);
        return 2;
    }

    struct ServerLifetime {
#if STRIX_HAS_VULKAN
        strix::StrixEngineImpl engine;
        ServerContext          ctx;
        ServerLifetime() : ctx(engine) {}
#else
        ServerContext          ctx;
        ServerLifetime() = default;
#endif
    };
    auto lifetime = std::make_shared<ServerLifetime>();
#if STRIX_HAS_VULKAN
    strix::StrixEngineImpl& engine  = lifetime->engine;
#endif
    ServerContext&          srv_ctx = lifetime->ctx;
    const bool enable_prompt_lookup = (prompt_lookup_flag >= 0) ? (prompt_lookup_flag != 0) : opts.use_mtp;
    std::string probed_arch;
    {
        strix::GgufArchive probe;
        std::string probe_err;
        if (!probe.open(model_path, &probe_err)) {
            std::fprintf(stderr, "[strix-serve] INIT FAILED: %s\n", probe_err.c_str());
            return 1;
        }
        probed_arch = probe.get_str("general.architecture");
        probe.close();
    }

    if (probed_arch == "gemma4") {
        srv_ctx.is_gemma4 = true;
        srv_ctx.gemma4 = std::make_unique<strix::Gemma4Runner>();
        strix::Gemma4LoadOptions gopts{};
        gopts.device_ordinal        = opts.device_ordinal;
        gopts.max_seq_len           = opts.max_seq_len;
        gopts.max_batch             = opts.max_batch;
        gopts.shader_dir            = opts.shader_dir;
        if (opts.use_mtp && !opts.mtp_gguf_path.empty()) {
            gopts.mtp_gguf_path = opts.mtp_gguf_path;
            gopts.mtp_depth     = mtp_depth_explicit ? (opts.mtp_depth > 0 ? opts.mtp_depth : 1) : 3;
        }
        if (mtp_shortlist_rows == 0) {
            gopts.use_mtp_shortlist = false;
        } else if (mtp_shortlist_rows > 0) {
            gopts.use_mtp_shortlist  = true;
            gopts.mtp_shortlist_rows = mtp_shortlist_rows;
        } else {
            // PR-B default: FR-Spec frequency-ranked 16K draft shortlist (99.95% coverage, 100% lossless target verify).
            // Pass --mtp-shortlist-rows 0 to disable.
            gopts.use_mtp_shortlist  = true;
            gopts.mtp_shortlist_rows = 16384;
        }
        gopts.arena_budget_mb       = opts.arena_budget_mb;
        gopts.vram_expert_budget_mb   = opts.vram_expert_budget_mb;
        gopts.enable_async_prefetch   = opts.enable_async_prefetch ? 1u : 0u;
        gopts.async_prefetch_override = opts.async_prefetch_override;
        gopts.moe_cpu_layers          = opts.moe_cpu_layers;
        gopts.gmoe_profile_path     = opts.gmoe_profile_path;
        gopts.strixe2_cold_dir      = opts.strixe2_cold_dir;
        gopts.flatquant_factors_path = opts.flatquant_factors_path;
        gopts.moe_spec_budget       = opts.moe_spec_budget;
        gopts.modes_top_p           = modes_top_p;
        gopts.use_fp16_kv           = !kv_force_f32;
        gopts.use_turboquant_kv     = kv_turboquant;
        gopts.use_k8v3_kv           = kv_k8v3;
        gopts.xattention_keep       = xattention_keep;
        gopts.xattention_stride     = xattention_stride;
        gopts.force_cpu             = force_cpu;

        std::string err;
        if (!srv_ctx.gemma4->init(gopts, model_path, &err)) {
            std::fprintf(stderr, "[strix-serve] Gemma4 INIT FAILED: %s\n", err.c_str());
            return 1;
        }
        {
            const auto kvs = srv_ctx.gemma4->kv_memory_stats();
            const char* kv_label = kvs.kv_k8v3 ? "K8V3-SWA" : (kvs.kv_turboquant ? "TQ3-SWA" : (kvs.kv_fp16 ? "FP16-SWA" : "F32-SWA"));
            std::printf("[strix-serve] Gemma4 ready: backend=%s direct_moe=%s htq2=%s dp4a=%s moespec=%d modes=%.2f mtp=%s(gpu=%s,depth=%d,sl=%d) "
                        "KV=%s(lean=%s) %.1f MiB (vs %.1f MiB naive F32, -%.1f%%; swa=%d win=%d global=%d shared=%d host_freed=%s)\n",
                        srv_ctx.gemma4->execution_backend(),
                        (srv_ctx.gemma4->has_vulkan_direct_moe() || srv_ctx.gemma4->has_metal_direct_moe()) ? "on" : "off",
                        (srv_ctx.gemma4->has_vulkan_htq2_moe() || srv_ctx.gemma4->has_metal_htq2_moe()) ? "on" : "off",
                        srv_ctx.gemma4->has_vulkan_q4_dp4a() ? "on" : "off",
                        srv_ctx.gemma4->moe_spec_budget(),
                        srv_ctx.gemma4->modes_top_p(),
                        srv_ctx.gemma4->has_mtp() ? "on" : "off",
                        srv_ctx.gemma4->has_mtp_gpu() ? "on" : "off",
                        srv_ctx.gemma4->mtp_depth(),
                        srv_ctx.gemma4->mtp_shortlist_size(),
                        kv_label,
                        kvs.lean_attn_streamk ? "on" : "off",
                        static_cast<double>(kvs.actual_kv_bytes) / (1024.0 * 1024.0),
                        static_cast<double>(kvs.naive_full_ctx_fp32_bytes) / (1024.0 * 1024.0),
                        kvs.savings_pct(),
                        kvs.swa_layers, kvs.sliding_window, kvs.global_layers, kvs.shared_kv_layers,
                        kvs.host_kv_released ? "yes" : "no");
        }
        if (gopts.xattention_keep > 0.0f) {
            std::printf("[strix-serve] XAttention (opt-in): keep=%.2f stride=%u min_T=4096 (global FP16 KV prefill)\n",
                        gopts.xattention_keep, gopts.xattention_stride);
        }
        if (!mmproj_path.empty()) {
            strix::GgufArchive mm_ar;
            std::string mm_err;
            if (!mm_ar.open(mmproj_path, &mm_err)) {
                std::fprintf(stderr, "[strix-serve] WARNING: failed to open --mmproj %s: %s\n",
                             mmproj_path.c_str(), mm_err.c_str());
            } else {
                if (strix::Gemma4VisionTower::is_vision_mmproj(mm_ar)) {
                    auto vt = std::make_unique<strix::Gemma4VisionTower>();
                    if (vt->init_from_archive(mm_ar, &mm_err)) {
                        std::printf("[strix-serve] Loaded Vision mmproj %s | layers=%d hidden=%d out=%d\n",
                                    mmproj_path.c_str(), vt->num_layers(), vt->hidden_dim(), vt->out_dim());
                        srv_ctx.gemma4_vision = std::move(vt);
                    } else {
                        std::fprintf(stderr, "[strix-serve] WARNING: vision mmproj init failed: %s\n", mm_err.c_str());
                    }
                }
                if (strix::Gemma4AudioTower::is_audio_mmproj(mm_ar)) {
                    auto at = std::make_unique<strix::Gemma4AudioTower>();
                    if (at->init_from_archive(mm_ar, &mm_err)) {
                        std::printf("[strix-serve] Loaded Audio mmproj %s | layers=%d hidden=%d out=%d\n",
                                    mmproj_path.c_str(), at->num_layers(), at->hidden_dim(), at->out_dim());
                        srv_ctx.gemma4_audio = std::move(at);
                    } else {
                        std::fprintf(stderr, "[strix-serve] WARNING: audio mmproj init failed: %s\n", mm_err.c_str());
                    }
                }
                mm_ar.close();
            }
        }
        // When a neural MTP sidecar (--mtp-gguf) is loaded, do not auto-override it with
        // heuristic n-gram prompt lookup unless the caller explicitly passed --prompt-lookup.
        if (enable_suffix_decoding) {
            const auto& gcfg = srv_ctx.gemma4->config();
            const auto guard = strix::effective_suffix_max_nodes(
                suffix_max_nodes, gcfg.n_experts, gcfg.top_k, suffix_disable_wide_moe);
            std::printf("[strix-serve] SuffixDecoding (gemma4, E=%d, k=%d): req_N=%d -> eff_N=%d (%s)\n",
                        gcfg.n_experts, gcfg.top_k, suffix_max_nodes, guard.effective_max_nodes, guard.reason);
            if (!guard.disabled && guard.effective_max_nodes >= 2) {
                if (!suffix_corpus_path.empty()) {
                    srv_ctx.suffix_corpus = std::make_unique<strix::SuffixTreeIndex>(16, 2000000);
                    const auto* g4 = srv_ctx.gemma4.get();
                    const int32_t nf = load_suffix_corpus_from_path(
                        *srv_ctx.suffix_corpus, suffix_corpus_path,
                        [g4](const std::string& txt) { return g4->tokenizer().encode(txt, false); });
                    std::printf("[strix-serve] SuffixDecoding corpus: files=%d nodes=%zu mem=%.2f MiB\n",
                                nf, srv_ctx.suffix_corpus->num_nodes(),
                                static_cast<double>(srv_ctx.suffix_corpus->memory_bytes()) / (1024.0 * 1024.0));
                }
                srv_ctx.gemma4_suffix = std::make_unique<strix::SuffixDecoderDrafter>(
                    srv_ctx.suffix_corpus.get(), 16, 262144);
                srv_ctx.gemma4_suffix->set_config(guard.effective_max_nodes, suffix_min_match, 0.03f, 12);
                const auto* g4 = srv_ctx.gemma4.get();
                srv_ctx.gemma4_suffix->set_boundary_predicate([g4](int32_t tok) {
                    return g4->tokenizer().is_stop_token(tok) || g4->tokenizer().is_special_token(tok);
                });
                srv_ctx.gemma4->set_drafter(srv_ctx.gemma4_suffix.get());
            }
        } else {
            const bool g4_enable_lookup = (prompt_lookup_flag >= 0)
                ? (prompt_lookup_flag != 0)
                : (enable_prompt_lookup && !srv_ctx.gemma4->has_mtp());
            if (g4_enable_lookup) {
                srv_ctx.gemma4_lookup = std::make_unique<strix::PromptLookupDrafter>();
                srv_ctx.gemma4_lookup->set_config(2, lookup_max, false, 3);
                const auto* g4 = srv_ctx.gemma4.get();
                srv_ctx.gemma4_lookup->set_boundary_predicate([g4](int32_t tok) {
                    return g4->tokenizer().is_stop_token(tok) || g4->tokenizer().is_special_token(tok);
                });
                srv_ctx.gemma4->set_drafter(srv_ctx.gemma4_lookup.get());
            }
        }
        srv_ctx.gemma4_model_name = derive_gemma4_model_id(srv_ctx.gemma4->config());
    } else if (probed_arch == "dory2") {
        srv_ctx.is_dory2 = true;
        srv_ctx.dory2 = std::make_unique<strix::Dory2Runner>();
        strix::Dory2LoadOptions dopts{};
        dopts.device_ordinal = opts.device_ordinal;
        dopts.max_seq_len    = opts.max_seq_len;
        dopts.max_batch      = opts.max_batch;
        dopts.num_loops            = dory2_num_loops;
        dopts.kv_cache_mode        = dory2_kv_mode;
        dopts.early_exit_tau       = dory2_early_exit_tau;
        dopts.early_exit_min_loops = dory2_min_loops;
        dopts.shader_dir           = opts.shader_dir;
        dopts.force_cpu      = force_cpu;
        std::string err;
        if (!srv_ctx.dory2->init(dopts, model_path, &err)) {
            std::fprintf(stderr, "[strix-serve] Dory2 INIT FAILED: %s\n", err.c_str());
            return 1;
        }
        srv_ctx.dory2_model_name = "dory2-4b-k" + std::to_string(srv_ctx.dory2->config().num_loops);
    } else if (probed_arch == "nemotron_h_moe" || probed_arch == "nemotron_h") {
        srv_ctx.is_nemotron_h = true;
        srv_ctx.nemotron_h = std::make_unique<strix::NemotronHRunner>();
        strix::NemotronHLoadOptions nopts{};
        nopts.device_ordinal = opts.device_ordinal;
        nopts.max_seq_len    = opts.max_seq_len;
        nopts.max_batch      = std::min<int32_t>(opts.max_batch, 128);
        nopts.use_int8_kv    = opts.use_int8_kv;
        nopts.shader_dir     = opts.shader_dir;
        std::string err;
        if (!srv_ctx.nemotron_h->init(nopts, model_path, &err)) {
            std::fprintf(stderr, "[strix-serve] NemotronH INIT FAILED: %s\n", err.c_str());
            return 1;
        }
        srv_ctx.nemotron_h_model_name = srv_ctx.nemotron_h->config().model_name.empty()
            ? probed_arch : srv_ctx.nemotron_h->config().model_name;
    } else if (strix::is_dense_gqa_architecture(probed_arch)) {
        srv_ctx.is_dense_gqa = true;
        srv_ctx.dense_gqa = std::make_unique<strix::DenseGqaRunner>();
        strix::DenseGqaLoadOptions dgopts{};
        dgopts.device_ordinal     = opts.device_ordinal;
        dgopts.max_seq_len        = opts.max_seq_len;
        dgopts.max_batch          = opts.max_batch;
        dgopts.shader_dir         = opts.shader_dir;
        dgopts.use_fp16_kv        = !kv_force_f32 && !opts.use_int8_kv && !kv_k8v3;
        dgopts.use_int8_kv        = opts.use_int8_kv;
        dgopts.use_k8v3_kv        = kv_k8v3;
        dgopts.force_cpu          = force_cpu;
        dgopts.prefix_cache_slots = prefix_cache ? 4 : 0;
        std::string err;
        if (!srv_ctx.dense_gqa->init(dgopts, model_path, &err)) {
            std::fprintf(stderr, "[strix-serve] DenseGqa (%s) INIT FAILED: %s\n", probed_arch.c_str(), err.c_str());
            return 1;
        }
        if (!mmproj_path.empty()) {
            strix::GgufArchive mm_ar;
            std::string mm_err;
            if (!mm_ar.open(mmproj_path, &mm_err)) {
                std::fprintf(stderr, "[strix-serve] WARNING: failed to open --mmproj %s: %s\n",
                             mmproj_path.c_str(), mm_err.c_str());
            } else {
                if (strix::MuseGlimmerVisionTower::is_muse_glimmer_mmproj(mm_ar)) {
                    auto vt = std::make_unique<strix::MuseGlimmerVisionTower>();
                    if (vt->init_from_archive(mm_ar, &mm_err)) {
                        std::printf("[strix-serve] Loaded Muse-Glimmer Vision mmproj %s (%s) | layers=%d hidden=%d merge=%d out=%d temporal=%s\n",
                                    mmproj_path.c_str(), vt->projector_type().c_str(),
                                    vt->num_layers(), vt->hidden_dim(), vt->spatial_merge_size(), vt->out_dim(),
                                    vt->has_temporal_patch1() ? "pt2" : "pt1");
                        srv_ctx.muse_glimmer_vision = std::move(vt);
                    } else {
                        std::fprintf(stderr, "[strix-serve] WARNING: Muse-Glimmer vision mmproj init failed: %s\n", mm_err.c_str());
                    }
                } else {
                    std::fprintf(stderr, "[strix-serve] WARNING: unsupported --mmproj projector type '%s' for DenseGqa (%s)\n",
                                 mm_ar.get_str("clip.vision.projector_type", "unknown").c_str(), probed_arch.c_str());
                }
                mm_ar.close();
            }
        }
        if (enable_suffix_decoding) {
            const auto guard = strix::effective_suffix_max_nodes(suffix_max_nodes, 1, 1, false);
            if (!guard.disabled && guard.effective_max_nodes >= 2) {
                if (!suffix_corpus_path.empty()) {
                    srv_ctx.suffix_corpus = std::make_unique<strix::SuffixTreeIndex>(16, 2000000);
                    const auto* dg = srv_ctx.dense_gqa.get();
                    (void)load_suffix_corpus_from_path(
                        *srv_ctx.suffix_corpus, suffix_corpus_path,
                        [dg](const std::string& txt) { return dg->tokenizer().encode(txt, false); });
                }
                srv_ctx.dense_gqa_suffix = std::make_unique<strix::SuffixDecoderDrafter>(
                    srv_ctx.suffix_corpus.get(), 16, 262144);
                srv_ctx.dense_gqa_suffix->set_config(guard.effective_max_nodes, suffix_min_match, 0.03f, 12);
                const auto* dg = srv_ctx.dense_gqa.get();
                srv_ctx.dense_gqa_suffix->set_boundary_predicate([dg](int32_t tok) {
                    return dg->tokenizer().is_stop_token(tok) || dg->tokenizer().is_special_token(tok);
                });
                srv_ctx.dense_gqa->set_drafter(srv_ctx.dense_gqa_suffix.get());
            }
        } else if (prompt_lookup_flag == 1) {
            srv_ctx.dense_gqa_lookup = std::make_unique<strix::PromptLookupDrafter>();
            srv_ctx.dense_gqa_lookup->set_config(2, lookup_max, false, 3);
            const auto* dg = srv_ctx.dense_gqa.get();
            srv_ctx.dense_gqa_lookup->set_boundary_predicate([dg](int32_t tok) {
                return dg->tokenizer().is_stop_token(tok) || dg->tokenizer().is_special_token(tok);
            });
            srv_ctx.dense_gqa->set_drafter(srv_ctx.dense_gqa_lookup.get());
        }
        srv_ctx.dense_gqa_model_name = srv_ctx.dense_gqa->config().model_name.empty()
            ? probed_arch : srv_ctx.dense_gqa->config().model_name;
    } else {
#if STRIX_HAS_VULKAN
        engine.enable_prefix_cache = prefix_cache;
        engine.speculator.set_adaptive_depth(mtp_adaptive, 4);
        engine.speculator.set_prompt_lookup(enable_prompt_lookup, lookup_max, 3);
        if (!mtp_override_path.empty()) {
            engine.runner.set_mtp_override_path(mtp_override_path);
        }
        std::string err;
        if (!engine.runner.init(opts, model_path, &err)) {
            std::fprintf(stderr, "[strix-serve] INIT FAILED: %s\n", err.c_str());
            return 1;
        }
        if (enable_suffix_decoding) {
            const auto& qcfg = engine.runner.config();
            const int32_t eff_experts = engine.runner.is_nemochonk() ? 512 : qcfg.n_experts;
            const int32_t eff_topk    = engine.runner.is_nemochonk() ? 10 : qcfg.top_k;
            const auto guard = strix::effective_suffix_max_nodes(
                suffix_max_nodes, eff_experts, eff_topk, suffix_disable_wide_moe);
            std::printf("[strix-serve] SuffixDecoding (%s, E=%d, k=%d): req_N=%d -> eff_N=%d (%s)\n",
                        engine.runner.is_nemochonk() ? "nemochonk" : "qwen4",
                        eff_experts, eff_topk, suffix_max_nodes, guard.effective_max_nodes, guard.reason);
            if (!guard.disabled && guard.effective_max_nodes >= 2) {
                if (!suffix_corpus_path.empty()) {
                    srv_ctx.suffix_corpus = std::make_unique<strix::SuffixTreeIndex>(16, 2000000);
                    const int32_t nf = load_suffix_corpus_from_path(
                        *srv_ctx.suffix_corpus, suffix_corpus_path,
                        [&engine](const std::string& txt) { return engine.runner.tokenizer().encode(txt, false); });
                    std::printf("[strix-serve] SuffixDecoding corpus: files=%d nodes=%zu mem=%.2f MiB\n",
                                nf, srv_ctx.suffix_corpus->num_nodes(),
                                static_cast<double>(srv_ctx.suffix_corpus->memory_bytes()) / (1024.0 * 1024.0));
                }
                srv_ctx.qwen4_suffix = std::make_unique<strix::SuffixDecoderDrafter>(
                    srv_ctx.suffix_corpus.get(), 16, 262144);
                srv_ctx.qwen4_suffix->set_config(guard.effective_max_nodes, suffix_min_match, 0.03f, 12);
                srv_ctx.qwen4_suffix->set_boundary_predicate([&engine](int32_t tok) {
                    return engine.runner.tokenizer().is_stop_token(tok) || engine.runner.tokenizer().is_special_token(tok);
                });
                engine.speculator.set_suffix_decoder(srv_ctx.qwen4_suffix.get());
                engine.speculator.set_prompt_lookup(false, lookup_max, 3);
            }
        }
        const bool both_drafters = engine.runner.dflash2().valid() && opts.use_mtp && engine.runner.weights().has_mtp_layer;
        try_configure_hybrid_router(opts, engine.speculator, hybrid_router_flag, both_drafters);

        if (!steer_path.empty()) {
            int n_steer = try_load_steering_file(engine.runner, steer_path);
            if (n_steer <= 0) {
                std::fprintf(stderr, "[strix] WARNING: failed to load --steer %s\n", steer_path.c_str());
            }
        }
#else
        (void)prefix_cache; (void)mtp_adaptive; (void)hybrid_router_flag;
        (void)mtp_override_path; (void)steer_path;
        std::fprintf(stderr, "[strix-serve] INIT FAILED: Vulkan backend disabled (STRIX_HAS_VULKAN=0) and architecture '%s' requires Vulkan.\n",
                     probed_arch.c_str());
        return 1;
#endif
    }

    srv_ctx.default_effort       = default_effort;
    srv_ctx.steer_thinking_only  = steer_thinking_only;
    srv_ctx.require_secure_lan   = require_secure_lan;
    srv_ctx.api_key              = api_key;
    srv_ctx.debug_allowed_dir    = debug_allowed_dir;
    srv_ctx.allowed_cors_origins = allowed_cors_origins;

    {
        const std::string h_model_id = std::filesystem::path(model_path).filename().string();
        const std::string h_backend  = srv_ctx.is_gemma4 ? srv_ctx.gemma4->execution_backend()
            : (srv_ctx.is_dense_gqa ? srv_ctx.dense_gqa->execution_backend() : "strix");
        const char* h_kv_label = kv_k8v3 ? "k8v3"
            : (kv_turboquant ? "tq3"
                : (kv_force_f32 ? "fp32"
                    : (opts.use_int8_kv ? "q8_0" : "fp16")));
        const int32_t h_kv_id = kv_k8v3 ? 4
            : (kv_turboquant ? 3
                : (kv_force_f32 ? 2
                    : (opts.use_int8_kv ? 1 : 0)));
        const auto h_compat = strix::horizon::compute_compat_hash_from_descriptor(
            h_model_id, probed_arch, h_kv_label, h_kv_id, opts.max_seq_len, h_backend);
        std::string herr;
        if (!srv_ctx.horizon_mgr.init(horizon_cfg, h_compat, &herr)) {
            std::fprintf(stderr, "[strix-serve] HorizonKV INIT FAILED: %s\n", herr.c_str());
            return 1;
        }
        if (horizon_cfg.is_horizon_enabled()) {
            const auto& pr = srv_ctx.horizon_mgr.probe_result();
            std::printf("[strix-serve] HorizonKV ready: dir=%s quota=%uGiB top_k=%u gate=%s (seq=%.1f MB/s, rand=%.1f MB/s)\n",
                        srv_ctx.horizon_mgr.config().dir.c_str(),
                        srv_ctx.horizon_mgr.config().quota_gb,
                        srv_ctx.horizon_mgr.config().top_k,
                        pr.passed_auto_gate ? "ENABLED" : "DISABLED_SLOW_STORAGE",
                        pr.seq_read_mb_s, pr.rand_read_mb_s);
            std::fflush(stdout);
        }
    }
#if STRIX_HAS_VULKAN
    srv_ctx.steer_active.store(!srv_ctx.is_gemma4 && !srv_ctx.is_dory2 && !srv_ctx.is_nemotron_h && !srv_ctx.is_dense_gqa && try_steering_enabled(engine.runner));
#else
    srv_ctx.steer_active.store(false);
#endif

    if (!link_psk_file.empty()) {
        std::string perr;
        if (!strix::link::load_psk_from_file(link_psk_file, srv_ctx.link_psk, &perr)) {
            std::fprintf(stderr, "[strix-serve] Failed to load --link-psk-file %s: %s\n",
                         link_psk_file.c_str(), perr.c_str());
            return 1;
        }
    } else if (!link_psk_env.empty()) {
        std::string perr;
        if (!strix::link::load_psk_from_env(link_psk_env, srv_ctx.link_psk, &perr)) {
            std::fprintf(stderr, "[strix-serve] Failed to load --link-psk-env %s: %s\n",
                         link_psk_env.c_str(), perr.c_str());
            return 1;
        }
    }

    if (srv_ctx.link_psk.valid) {
        srv_ctx.team_router.set_default_link_psk(srv_ctx.link_psk);
    }

    if (!team_config_path.empty()) {
        std::string terr;
        if (!srv_ctx.team_router.load_from_file(team_config_path, &terr)) {
            std::fprintf(stderr, "[strix-serve] Failed to load --team %s: %s\n",
                         team_config_path.c_str(), terr.c_str());
            return 1;
        }
        if (!srv_ctx.link_psk.valid) {
            auto team_psk = srv_ctx.team_router.cluster_link_psk();
            if (team_psk.valid) {
                srv_ctx.link_psk = std::move(team_psk);
            }
        }
    }

    if (srv_ctx.require_secure_lan && !srv_ctx.link_psk.valid) {
        std::fprintf(stderr,
            "[strix-serve] --require-secure-lan requires a valid cluster PSK (--link-psk-file, --link-psk-env, or team security config)\n");
        return 1;
    }

    SocketHandle srv = ::socket(AF_INET, SOCK_STREAM, 0);
    if (srv == kInvalidSocket) {
        std::fprintf(stderr, "[strix-serve] Failed to create listen socket\n");
        return 1;
    }
    int optval = 1;
    ::setsockopt(srv, SOL_SOCKET, SO_REUSEADDR, reinterpret_cast<const char*>(&optval), sizeof(optval));
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port   = htons(static_cast<uint16_t>(port));
    addr.sin_addr   = bind_in_addr;
    if (::bind(srv, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0 || ::listen(srv, 64) != 0) {
        std::fprintf(stderr, "[strix-serve] Failed to bind/listen on %s:%d\n", host.c_str(), port);
        close_socket(srv);
        return 1;
    }

    if (srv_ctx.is_gemma4 && srv_ctx.gemma4) {
        const auto& gem_mgr = srv_ctx.gemma4->expert_memory();
        const uint32_t resolved_vram_exp_mb = gem_mgr.is_initialized()
            ? gem_mgr.config().vram_expert_budget_mb
            : opts.vram_expert_budget_mb;
        const bool resolved_async_pref = gem_mgr.is_initialized()
            ? (gem_mgr.config().enable_async_prefetch != 0u)
            : opts.enable_async_prefetch;
        std::printf("[strix-serve] Listening on http://%s:%d (%s, %s, Batch=%d, Ctx=%d, Experts=%d(top_k=%d), ArenaMB=%u, VramExpMB=%u, AsyncPrefetch=%s, PLE=%s, Lookup=%s(max=%d), MTP=%s(depth=%d,sl=%d), Vision=%s, Audio=%s, DefaultEffort=%s, StrixLinkPQ=%s, SecureLAN=%s)\n",
                    host.c_str(), port,
                    srv_ctx.gemma4_model_name.c_str(),
                    srv_ctx.gemma4->execution_backend(),
                    srv_ctx.gemma4->config().max_batch,
                    srv_ctx.gemma4->config().max_seq_len,
                    srv_ctx.gemma4->config().n_experts,
                    srv_ctx.gemma4->config().top_k,
                    opts.arena_budget_mb,
                    resolved_vram_exp_mb,
                    resolved_async_pref ? "ON" : "OFF",
                    srv_ctx.gemma4->ple().is_direct_token_mode() ? "DIRECT" : "OFF",
                    enable_prompt_lookup ? "ON" : "OFF",
                    lookup_max,
                    srv_ctx.gemma4->has_mtp() ? "ON" : "OFF",
                    srv_ctx.gemma4->has_mtp() ? srv_ctx.gemma4->mtp_depth() : 0,
                    srv_ctx.gemma4->has_mtp() ? srv_ctx.gemma4->mtp_shortlist_size() : 0,
                    (srv_ctx.gemma4_vision && srv_ctx.gemma4_vision->is_initialized()) ? "ON" : "OFF",
                    (srv_ctx.gemma4_audio && srv_ctx.gemma4_audio->is_initialized()) ? "ON" : "OFF",
                    default_effort.empty() ? "auto" : default_effort.c_str(),
                    srv_ctx.link_psk.valid ? "ON(X25519+ML-KEM-768+ChaCha20-Poly1305)" : "OFF",
                    srv_ctx.require_secure_lan ? "REQUIRED" : "OPTIONAL");
    } else if (srv_ctx.is_dory2 && srv_ctx.dory2) {
        std::printf("[strix-serve] Listening on http://%s:%d (%s, %s, Physical=%d, Loops=%d/%d, Virtual=%d, KvMode=%s(attn_slots=%d,gdp_slots=%d), Ctx=%d, DefaultEffort=%s, StrixLinkPQ=%s, SecureLAN=%s)\n",
                    host.c_str(), port,
                    srv_ctx.dory2_model_name.c_str(),
                    srv_ctx.dory2->execution_backend(),
                    srv_ctx.dory2->config().n_physical,
                    srv_ctx.dory2->config().num_loops,
                    srv_ctx.dory2->config().max_loops,
                    srv_ctx.dory2->config().n_virtual,
                    strix::dory2_kv_cache_mode_name(srv_ctx.dory2->config().kv_cache_mode),
                    srv_ctx.dory2->config().n_attn_kv_slots,
                    srv_ctx.dory2->config().n_gdp_slots,
                    srv_ctx.dory2->config().max_seq_len,
                    default_effort.empty() ? "auto" : default_effort.c_str(),
                    srv_ctx.link_psk.valid ? "ON(X25519+ML-KEM-768+ChaCha20-Poly1305)" : "OFF",
                    srv_ctx.require_secure_lan ? "REQUIRED" : "OPTIONAL");
    } else if (srv_ctx.is_nemotron_h && srv_ctx.nemotron_h) {
        const auto& nc = srv_ctx.nemotron_h->config();
        std::printf("[strix-serve] Listening on http://%s:%d (%s, %s, Layers=%d(M2=%d,MoE=%d,Attn=%d), Experts=%d/%d, KV=%s, Batch=%d, Ctx=%d, DefaultEffort=%s, StrixLinkPQ=%s, SecureLAN=%s)\n",
                    host.c_str(), port,
                    srv_ctx.nemotron_h_model_name.c_str(),
                    srv_ctx.nemotron_h->execution_backend(),
                    nc.n_layers, nc.n_mamba_layers, nc.n_moe_layers, nc.n_attn_layers,
                    nc.n_experts_used, nc.n_experts,
                    nc.kv_int8 ? "INT8" : "FP16",
                    nc.max_batch, nc.max_seq_len,
                    default_effort.empty() ? "auto" : default_effort.c_str(),
                    srv_ctx.link_psk.valid ? "ON(X25519+ML-KEM-768+ChaCha20-Poly1305)" : "OFF",
                    srv_ctx.require_secure_lan ? "REQUIRED" : "OPTIONAL");
    } else if (srv_ctx.is_dense_gqa && srv_ctx.dense_gqa) {
        const auto& dc = srv_ctx.dense_gqa->config();
        const auto kvs = srv_ctx.dense_gqa->kv_memory_stats();
        const char* kv_lbl = kvs.kv_k8v3 ? "K8V3" : (kvs.kv_int8 ? "INT8" : (kvs.kv_fp16 ? "FP16" : "F32"));
        std::printf("[strix-serve] Listening on http://%s:%d (%s [%s], %s, Layers=%d(SWA=%d,Global=%d,win=%d), D=%d, FF=%d, Heads=%d/%d(hd=%d), KV=%s(%.1fMiB), Batch=%d, Ctx=%d, Drafter=%s, StrixLinkPQ=%s, SecureLAN=%s)\n",
                    host.c_str(), port,
                    srv_ctx.dense_gqa_model_name.c_str(),
                    dc.arch_name.c_str(),
                    srv_ctx.dense_gqa->execution_backend(),
                    dc.n_layers, kvs.swa_layers, kvs.global_layers, kvs.sliding_window,
                    dc.d_model, dc.ffn_dim, dc.n_heads, dc.n_kv_heads, dc.head_dim,
                    kv_lbl, static_cast<double>(kvs.actual_kv_bytes) / (1024.0 * 1024.0),
                    dc.max_batch, dc.max_seq_len,
                    srv_ctx.dense_gqa->drafter() ? srv_ctx.dense_gqa->drafter()->name() : "OFF",
                    srv_ctx.link_psk.valid ? "ON(X25519+ML-KEM-768+ChaCha20-Poly1305)" : "OFF",
                    srv_ctx.require_secure_lan ? "REQUIRED" : "OPTIONAL");
    } else {
#if STRIX_HAS_VULKAN
        const std::string hybrid_banner = format_hybrid_banner(engine.speculator);
        const std::string disk_banner = opts.cache_disk_dir.empty()
            ? std::string("OFF")
            : (opts.cache_disk_dir + "(" + std::to_string(engine.runner.disk_cache_budget_bytes() >> 30) + "GiB)");
        const char* arch_label = engine.runner.is_nemochonk() ? "NemoChonk-95B-A7B" : "Qwen4-35B-A3B";
        const auto& emgr_b = engine.runner.expert_memory_manager();
        const std::string exp_slab_banner = (emgr_b.is_initialized() && (emgr_b.tier0_capacity() > 0u || !opts.strixe2_cold_dir.empty()))
            ? (", ExpSlab=" + std::to_string(emgr_b.config().vram_expert_budget_mb) + "MB(cap=" + std::to_string(emgr_b.tier0_capacity()) +
               (!opts.strixe2_cold_dir.empty() ? (",HTQ2=" + std::to_string(emgr_b.telemetry().strixe2_cold_registered)) : "") + ")")
            : std::string("");
        const std::string df_banner = engine.runner.dflash2().valid()
            ? (std::string(engine.runner.dflash2().quant_mode() == 2 ? "ON(Q4_K" : (engine.runner.dflash2().quant_mode() == 1 ? "ON(Q8_0" : "ON(BF16")) +
               (engine.runner.dflash2().caddtree_enabled()
                    ? (",CaDDTree<=N" + std::to_string(engine.runner.dflash2().caddtree_max_nodes()) + ")")
                    : ")"))
            : std::string("OFF");
        std::printf("[strix-serve] Listening on http://%s:%d (%s, Vulkan 1.4 RADV, KV=%s, Batch=%d, MoE-CPU=%d%s, MTP=%s%s, DFlash2=%s, Lookup=%s(max=%d)%s, PrefixCache=%s, DiskCache=%s, Hadamard=%s, Steer=%s, DefaultEffort=%s, StrixLinkPQ=%s, SecureLAN=%s)\n",
                    host.c_str(), port,
                    arch_label,
                    opts.use_int8_kv ? "INT8" : "FP16",
                    engine.runner.config().max_batch,
                    engine.runner.config().moe_cpu_layers,
                    exp_slab_banner.c_str(),
                    opts.use_mtp ? "ON" : "OFF",
                    mtp_adaptive ? "(adaptive)" : "",
                    df_banner.c_str(),
                    engine.speculator.prompt_lookup_enabled() ? "ON" : "OFF",
                    engine.speculator.lookup_max(),
                    hybrid_banner.c_str(),
                    prefix_cache ? "ON" : "OFF",
                    disk_banner.c_str(),
                    engine.runner.options().use_hadamard_tier2 ? "ON" : "OFF",
                    try_steering_enabled(engine.runner) ? (steer_thinking_only ? "ON(thinking-only)" : "ON") : "OFF",
                    default_effort.empty() ? "auto" : default_effort.c_str(),
                    srv_ctx.link_psk.valid ? "ON(X25519+ML-KEM-768+ChaCha20-Poly1305)" : "OFF",
                    srv_ctx.require_secure_lan ? "REQUIRED" : "OPTIONAL");
#endif
    }

    if (srv_ctx.team_router.enabled()) {
        const auto members = srv_ctx.team_router.status_snapshot();
        std::printf("[strix-team] Team '%s' active (strategy=%s, members=%zu, config=%s)\n",
                    srv_ctx.team_router.team_name().c_str(),
                    strix::team::strategy_to_string(srv_ctx.team_router.default_strategy()),
                    members.size(),
                    srv_ctx.team_router.config_path().c_str());
        for (const auto& m : members) {
            std::printf("[strix-team]   - %s (role=%s, backend=%s, target=%s, model=%s, prio=%d, max_conc=%d, enabled=%s)\n",
                        m.config.id.c_str(),
                        m.config.role.c_str(),
                        m.config.backend.c_str(),
                        m.config.backend == "local" ? "local-gpu" : m.config.base_url.c_str(),
                        m.config.model.c_str(),
                        m.config.priority,
                        m.config.max_concurrency,
                        m.config.enabled ? "true" : "false");
        }
    }
    std::fflush(stdout);

    constexpr int kMaxConcurrentConnections = 64;

    struct TrackedWorker {
        std::shared_ptr<std::atomic<bool>> done;
        std::thread thread;
    };
    std::vector<TrackedWorker> worker_threads;
    auto reap_finished_workers = [&]() {
        worker_threads.erase(
            std::remove_if(worker_threads.begin(), worker_threads.end(), [](TrackedWorker& w) {
                if (w.done->load(std::memory_order_acquire)) {
                    if (w.thread.joinable()) w.thread.join();
                    return true;
                }
                return false;
            }),
            worker_threads.end());
    };

    while (g_running) {
#ifdef _WIN32
        WSAPOLLFD pfd{};
        pfd.fd     = srv;
        pfd.events = POLLRDNORM;
        int pr = ::WSAPoll(&pfd, 1, 250);
#else
        struct pollfd pfd{};
        pfd.fd     = srv;
        pfd.events = POLLIN;
        int pr = ::poll(&pfd, 1, 250);
#endif
        if (pr <= 0) continue;
        sockaddr_in peer_addr{};
        socklen_t peer_len = static_cast<socklen_t>(sizeof(peer_addr));
        SocketHandle cfd = ::accept(srv, reinterpret_cast<sockaddr*>(&peer_addr), &peer_len);
        if (cfd == kInvalidSocket) continue;
        int nodelay = 1;
        ::setsockopt(cfd, IPPROTO_TCP, TCP_NODELAY, reinterpret_cast<const char*>(&nodelay), sizeof(nodelay));
        set_socket_timeout_sec(cfd, SO_RCVTIMEO, 30);
        set_socket_timeout_sec(cfd, SO_SNDTIMEO, 300);
        const uint32_t peer_ip_h = ntohl(peer_addr.sin_addr.s_addr);
        const bool peer_is_loopback = ((peer_ip_h >> 24) == 127u);

        if (srv_ctx.active_conns.load() >= kMaxConcurrentConnections) {
            send_json_response(cfd, 503,
                "{\"error\":{\"message\":\"Server busy: max concurrent connections reached\",\"type\":\"server_error\"}}");
            close_socket(cfd);
            continue;
        }

        reap_finished_workers();
        srv_ctx.active_conns.fetch_add(1);
        auto done_flag = std::make_shared<std::atomic<bool>>(false);
        worker_threads.push_back(TrackedWorker{
            done_flag,
            std::thread([lifetime, cfd, peer_is_loopback, done_flag]() {
                struct ConnGuard {
                    std::shared_ptr<ServerLifetime> life;
                    std::shared_ptr<std::atomic<bool>> done;
                    ~ConnGuard() {
                        done->store(true, std::memory_order_release);
                        if (life->ctx.active_conns.fetch_sub(1) == 1) {
                            std::lock_guard<std::mutex> lk(life->ctx.conn_mu);
                            life->ctx.conn_cv.notify_all();
                        }
                    }
                } guard{lifetime, done_flag};
                handle_client_connection(lifetime->ctx, cfd, peer_is_loopback);
            })
        });
    }

    close_socket(srv);

    // Join all in-flight worker threads cleanly before destroying engine/router
    for (auto& w : worker_threads) {
        if (w.thread.joinable()) w.thread.join();
    }
    return 0;
}
