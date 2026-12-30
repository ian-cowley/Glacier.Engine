#include "strix/ds41_engram.h"
#include "strix/ds41_gpu_moe.h"
#include "strix/ds41_pipeline.h"
#include "strix/ds41_runner.h"
#include "strix/ds41_tokenizer.h"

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
#ifdef __linux__
#include <cxxabi.h>
#include <execinfo.h>
#include <pthread.h>
#include <sched.h>
#endif
#include <sys/socket.h>
#include <unistd.h>
#endif

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <condition_variable>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <memory>
#include <mutex>
#include <sstream>
#ifdef _OPENMP
#include <omp.h>
#endif
#include <string>
#include <thread>
#include <vector>

namespace {

std::atomic<bool> g_stop{false};
std::atomic<uint32_t> g_diag_seq{0u};
std::atomic<uint32_t> g_diag_pos{0u};
std::atomic<uint32_t> g_diag_step{0u};
std::atomic<uint32_t> g_diag_B{0u};

void handle_sig(int) {
    g_stop.store(true);
}

#ifdef __linux__
void pin_aux_thread_off_omp() noexcept {
    const long ncpus = ::sysconf(_SC_NPROCESSORS_ONLN);
    if (ncpus <= 1) return;
    cpu_set_t cpuset;
    CPU_ZERO(&cpuset);
    const long first = (ncpus >= 24) ? 16 : 0;
    for (long c = first; c < ncpus; ++c) {
        CPU_SET(static_cast<size_t>(c), &cpuset);
    }
    (void)::pthread_setaffinity_np(::pthread_self(), sizeof(cpu_set_t), &cpuset);
}

void ds41_terminate_handler() noexcept {
    std::fprintf(stderr, "\n[ds41-server] std::terminate triggered | seq=%u pos=%u step=%u B=%u\n",
                 g_diag_seq.load(std::memory_order_relaxed),
                 g_diag_pos.load(std::memory_order_relaxed),
                 g_diag_step.load(std::memory_order_relaxed),
                 g_diag_B.load(std::memory_order_relaxed));
    std::exception_ptr eptr = std::current_exception();
    if (eptr) {
        try {
            std::rethrow_exception(eptr);
        } catch (const std::exception& e) {
            int status = -1;
            char* demangled = abi::__cxa_demangle(typeid(e).name(), nullptr, nullptr, &status);
            std::fprintf(stderr, "[ds41-server] exception (%s): %s\n",
                         demangled ? demangled : typeid(e).name(), e.what());
            std::free(demangled);
        } catch (...) {
            std::fprintf(stderr, "[ds41-server] unknown non-std exception\n");
        }
    }
    void* bt[32]{};
    const int n = ::backtrace(bt, 32);
    if (n > 0) {
        std::fprintf(stderr, "[ds41-server] backtrace (%d frames):\n", n);
        std::fflush(stderr);
        ::backtrace_symbols_fd(bt, n, STDERR_FILENO);
    }
    std::fflush(stderr);
    std::_Exit(134);
}

void install_crash_diagnostics() noexcept {
    std::set_terminate(ds41_terminate_handler);
}
#else
void install_crash_diagnostics() noexcept {}
#endif

class EngramPrefetchWorker {
public:
    EngramPrefetchWorker() = default;
    ~EngramPrefetchWorker() { stop(); }

    EngramPrefetchWorker(const EngramPrefetchWorker&) = delete;
    EngramPrefetchWorker& operator=(const EngramPrefetchWorker&) = delete;

    void start() {
        if (thr_.joinable()) return;
        stop_req_ = false;
        req_gen_ = 0u;
        done_gen_ = 0u;
        thr_ = std::thread([this]() { run(); });
    }

    void stop() {
        if (!thr_.joinable()) return;
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_req_ = true;
            cv_.notify_all();
        }
        thr_.join();
    }

    bool running() const noexcept { return thr_.joinable(); }

    void submit(const strix::ds41::Ds41EngramTable* tbl,
                const int64_t* hashes,
                uint32_t B,
                uint32_t ncols,
                std::vector<float>* out_embeds,
                std::string* out_err) {
        std::lock_guard<std::mutex> lk(mu_);
        tbl_ = tbl;
        hashes_ = hashes;
        b_ = B;
        ncols_ = ncols;
        out_embeds_ = out_embeds;
        out_err_ = out_err;
        active_gen_ = ++req_gen_;
        cv_.notify_one();
    }

    bool wait() {
        std::unique_lock<std::mutex> lk(mu_);
        if (active_gen_ == 0u) return true;
        done_cv_.wait(lk, [&]() { return done_gen_ >= active_gen_ || stop_req_; });
        const bool ok = result_ok_;
        active_gen_ = 0u;
        return ok;
    }

private:
    void run() {
#ifdef __linux__
        pin_aux_thread_off_omp();
#endif
        uint64_t seen_gen = 0u;
        while (true) {
            const strix::ds41::Ds41EngramTable* tbl = nullptr;
            const int64_t* hashes = nullptr;
            uint32_t B = 0u;
            uint32_t ncols = 0u;
            std::vector<float>* out_embeds = nullptr;
            std::string* out_err = nullptr;
            uint64_t cur_gen = 0u;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait(lk, [&]() { return stop_req_ || req_gen_ != seen_gen; });
                if (stop_req_) return;
                seen_gen = req_gen_;
                cur_gen = seen_gen;
                tbl = tbl_;
                hashes = hashes_;
                B = b_;
                ncols = ncols_;
                out_embeds = out_embeds_;
                out_err = out_err_;
            }
            const bool ok = (tbl && hashes && out_embeds)
                ? tbl->lookup(hashes, B, ncols, *out_embeds, out_err)
                : false;
            {
                std::lock_guard<std::mutex> lk(mu_);
                result_ok_ = ok;
                done_gen_ = cur_gen;
                done_cv_.notify_one();
            }
        }
    }

    std::thread thr_;
    std::mutex mu_;
    std::condition_variable cv_;
    std::condition_variable done_cv_;
    bool stop_req_ = false;
    uint64_t req_gen_ = 0u;
    uint64_t done_gen_ = 0u;
    uint64_t active_gen_ = 0u;
    bool result_ok_ = true;
    const strix::ds41::Ds41EngramTable* tbl_ = nullptr;
    const int64_t* hashes_ = nullptr;
    uint32_t b_ = 0u;
    uint32_t ncols_ = 0u;
    std::vector<float>* out_embeds_ = nullptr;
    std::string* out_err_ = nullptr;
};

#ifdef _WIN32
using SockFd = SOCKET;
constexpr SockFd kBadSock = INVALID_SOCKET;
void close_sock(SockFd s) { if (s != INVALID_SOCKET) ::closesocket(s); }
#else
using SockFd = int;
constexpr SockFd kBadSock = -1;
void close_sock(SockFd s) { if (s >= 0) ::close(s); }
#endif

bool send_all(SockFd s, const char* data, size_t len) {
    size_t sent = 0u;
    while (sent < len) {
        const int n = ::send(s, data + sent, static_cast<int>(len - sent), 0);
        if (n <= 0) return false;
        sent += static_cast<size_t>(n);
    }
    return true;
}

std::string json_escape(const std::string& in) {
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

bool read_json_string(const std::string& s, size_t& pos, std::string& out) {
    if (pos >= s.size() || s[pos] != '"') return false;
    ++pos;
    out.clear();
    while (pos < s.size()) {
        const char c = s[pos++];
        if (c == '"') return true;
        if (c != '\\') { out.push_back(c); continue; }
        if (pos >= s.size()) return false;
        const char e = s[pos++];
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
                if (pos + 4u <= s.size()) {
                    uint32_t cp = 0u;
                    bool hex_ok = true;
                    for (int k = 0; k < 4; ++k) {
                        const char h = s[pos + k];
                        cp <<= 4;
                        if (h >= '0' && h <= '9') cp |= static_cast<uint32_t>(h - '0');
                        else if (h >= 'a' && h <= 'f') cp |= static_cast<uint32_t>(h - 'a' + 10);
                        else if (h >= 'A' && h <= 'F') cp |= static_cast<uint32_t>(h - 'A' + 10);
                        else { hex_ok = false; break; }
                    }
                    if (hex_ok) {
                        pos += 4u;
                        if (cp <= 0x7Fu) out.push_back(static_cast<char>(cp));
                        else if (cp <= 0x7FFu) {
                            out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
                            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
                        } else {
                            out.push_back(static_cast<char>(0xE0u | (cp >> 12)));
                            out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
                            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
                        }
                        break;
                    }
                }
                out.push_back('u');
                break;
            }
            default: out.push_back(e); break;
        }
    }
    return false;
}

size_t skip_json_value(const std::string& s, size_t p) {
    while (p < s.size() && std::isspace(static_cast<unsigned char>(s[p]))) ++p;
    if (p >= s.size()) return p;
    if (s[p] == '"') {
        std::string dummy;
        read_json_string(s, p, dummy);
        return p;
    }
    if (s[p] == '{' || s[p] == '[') {
        const char open = s[p++];
        const char close = (open == '{') ? '}' : ']';
        int depth = 1;
        while (p < s.size() && depth > 0) {
            if (s[p] == '"') {
                std::string dummy;
                read_json_string(s, p, dummy);
            } else if (s[p] == open) { ++depth; ++p; }
            else if (s[p] == close) { --depth; ++p; }
            else ++p;
        }
        return p;
    }
    while (p < s.size() && s[p] != ',' && s[p] != '}' && s[p] != ']' &&
           !std::isspace(static_cast<unsigned char>(s[p]))) {
        ++p;
    }
    return p;
}

// Finds a key at JSON nesting depth 1 (top level of `json` object).
size_t find_top_json_key_value(const std::string& json, const std::string& key) {
    size_t p = 0u;
    while (p < json.size() && std::isspace(static_cast<unsigned char>(json[p]))) ++p;
    if (p >= json.size() || json[p] != '{') return std::string::npos;
    ++p;
    while (p < json.size()) {
        while (p < json.size() && (std::isspace(static_cast<unsigned char>(json[p])) || json[p] == ',')) ++p;
        if (p >= json.size() || json[p] == '}') break;
        if (json[p] != '"') break;
        std::string k;
        if (!read_json_string(json, p, k)) break;
        while (p < json.size() && std::isspace(static_cast<unsigned char>(json[p]))) ++p;
        if (p >= json.size() || json[p] != ':') break;
        ++p;
        while (p < json.size() && std::isspace(static_cast<unsigned char>(json[p]))) ++p;
        if (k == key) return p;
        p = skip_json_value(json, p);
    }
    return std::string::npos;
}

bool extract_json_string(const std::string& json, const std::string& key, std::string& out) {
    size_t p = find_top_json_key_value(json, key);
    if (p == std::string::npos || p >= json.size() || json[p] != '"') return false;
    return read_json_string(json, p, out);
}

int extract_json_int(const std::string& json, const std::string& key, int def_val) {
    size_t p = find_top_json_key_value(json, key);
    if (p == std::string::npos || p >= json.size()) return def_val;
    if (json[p] != '-' && (json[p] < '0' || json[p] > '9')) return def_val;
    return std::atoi(json.c_str() + p);
}

float extract_json_float(const std::string& json, const std::string& key, float def_val) {
    size_t p = find_top_json_key_value(json, key);
    if (p == std::string::npos || p >= json.size()) return def_val;
    if (json[p] != '-' && json[p] != '.' && (json[p] < '0' || json[p] > '9')) return def_val;
    return std::strtof(json.c_str() + p, nullptr);
}

bool extract_json_bool(const std::string& json, const std::string& key, bool def_val) {
    size_t p = find_top_json_key_value(json, key);
    if (p == std::string::npos || p >= json.size()) return def_val;
    if (p + 4u <= json.size() && json.compare(p, 4u, "true") == 0) return true;
    if (p + 5u <= json.size() && json.compare(p, 5u, "false") == 0) return false;
    return def_val;
}

std::vector<std::string> extract_json_string_array_or_single(const std::string& json, const std::string& key) {
    std::vector<std::string> out;
    size_t p = find_top_json_key_value(json, key);
    if (p == std::string::npos || p >= json.size()) return out;
    if (json[p] == '"') {
        std::string v;
        if (read_json_string(json, p, v) && !v.empty()) out.push_back(std::move(v));
        return out;
    }
    if (json[p] != '[') return out;
    ++p;
    while (p < json.size() && json[p] != ']') {
        while (p < json.size() && (std::isspace(static_cast<unsigned char>(json[p])) || json[p] == ',')) ++p;
        if (p < json.size() && json[p] == '"') {
            std::string v;
            if (read_json_string(json, p, v) && !v.empty()) out.push_back(std::move(v));
        } else if (p < json.size() && json[p] != ']') {
            p = skip_json_value(json, p);
        }
    }
    return out;
}

std::vector<std::string> extract_json_raw_object_array(const std::string& json, const std::string& key) {
    std::vector<std::string> out;
    size_t p = find_top_json_key_value(json, key);
    if (p == std::string::npos || p >= json.size() || json[p] != '[') return out;
    ++p;
    while (p < json.size() && json[p] != ']') {
        while (p < json.size() && (std::isspace(static_cast<unsigned char>(json[p])) || json[p] == ',')) ++p;
        if (p < json.size() && json[p] == '{') {
            const size_t start = p;
            p = skip_json_value(json, p);
            out.push_back(json.substr(start, p - start));
        } else if (p < json.size() && json[p] != ']') {
            p = skip_json_value(json, p);
        }
    }
    return out;
}

// Extract OpenAI content field whether string or [{"type":"text","text":"..."}] parts array.
std::string extract_message_content(const std::string& obj) {
    size_t p = find_top_json_key_value(obj, "content");
    if (p == std::string::npos || p >= obj.size()) return "";
    if (obj[p] == '"') {
        std::string s;
        read_json_string(obj, p, s);
        return s;
    }
    if (obj[p] == '[') {
        std::string joined;
        ++p;
        while (p < obj.size() && obj[p] != ']') {
            while (p < obj.size() && (std::isspace(static_cast<unsigned char>(obj[p])) || obj[p] == ',')) ++p;
            if (p < obj.size() && obj[p] == '{') {
                const size_t s = p;
                p = skip_json_value(obj, p);
                const std::string part = obj.substr(s, p - s);
                std::string ptype, ptext;
                extract_json_string(part, "type", ptype);
                if (ptype == "text" && extract_json_string(part, "text", ptext)) {
                    if (!joined.empty()) joined += "\n\n";
                    joined += ptext;
                }
            } else if (p < obj.size() && obj[p] != ']') {
                p = skip_json_value(obj, p);
            }
        }
        return joined;
    }
    return "";
}

std::vector<strix::ds41::Ds41ChatMsg> extract_messages(const std::string& json) {
    std::vector<strix::ds41::Ds41ChatMsg> msgs;
    const auto raw_objs = extract_json_raw_object_array(json, "messages");
    for (const auto& obj : raw_objs) {
        strix::ds41::Ds41ChatMsg m;
        extract_json_string(obj, "role", m.role);
        m.content = extract_message_content(obj);
        extract_json_string(obj, "reasoning_content", m.reasoning_content);
        extract_json_string(obj, "tool_call_id", m.tool_call_id);

        const auto tc_objs = extract_json_raw_object_array(obj, "tool_calls");
        for (const auto& tco : tc_objs) {
            strix::ds41::Ds41ToolCall tc;
            extract_json_string(tco, "id", tc.id);
            size_t fp = find_top_json_key_value(tco, "function");
            if (fp != std::string::npos && fp < tco.size() && tco[fp] == '{') {
                const size_t fe = skip_json_value(tco, fp);
                const std::string fn_obj = tco.substr(fp, fe - fp);
                extract_json_string(fn_obj, "name", tc.name);
                extract_json_string(fn_obj, "arguments", tc.arguments_json);
            } else {
                extract_json_string(tco, "name", tc.name);
                extract_json_string(tco, "arguments", tc.arguments_json);
            }
            if (!tc.name.empty()) m.tool_calls.push_back(std::move(tc));
        }
        if (!m.role.empty()) msgs.push_back(std::move(m));
    }
    return msgs;
}

int extract_reasoning_effort_param(const std::string& json, int default_val) {
    size_t p = find_top_json_key_value(json, "reasoning_effort");
    if (p == std::string::npos || p >= json.size()) return default_val;
    if (json[p] == '"') {
        std::string s;
        if (read_json_string(json, p, s)) {
            return strix::ds41::resolve_reasoning_effort(s, default_val);
        }
        return default_val;
    }
    if (json[p] >= '0' && json[p] <= '9') {
        const int v = std::atoi(json.c_str() + p);
        return std::max(1, std::min(100, v));
    }
    return default_val;
}

void send_http_json(SockFd client, int status, const char* status_text, const std::string& body) {
    std::ostringstream oss;
    oss << "HTTP/1.1 " << status << " " << status_text << "\r\n"
        << "Content-Type: application/json\r\n"
        << "Content-Length: " << body.size() << "\r\n"
        << "Connection: close\r\n\r\n"
        << body;
    const std::string resp = oss.str();
    send_all(client, resp.data(), resp.size());
}

bool send_sse_headers(SockFd client) {
    const char hdrs[] =
        "HTTP/1.1 200 OK\r\n"
        "Content-Type: text/event-stream\r\n"
        "Cache-Control: no-cache\r\n"
        "Connection: close\r\n\r\n";
    return send_all(client, hdrs, sizeof(hdrs) - 1u);
}

bool send_sse_data(SockFd client, const std::string& json_payload) {
    const std::string frame = "data: " + json_payload + "\n\n";
    return send_all(client, frame.data(), frame.size());
}

bool matches_any_stop(const std::string& text, const std::vector<std::string>& stops, size_t& out_cut_pos) {
    for (const auto& s : stops) {
        if (s.empty() || text.size() < s.size()) continue;
        const size_t pos = text.find(s);
        if (pos != std::string::npos) {
            out_cut_pos = pos;
            return true;
        }
    }
    return false;
}

void print_usage(const char* prog) {
    std::fprintf(stderr,
        "Usage: %s --model-dir <dir> --layers <S> <E> --http-port <port>\n"
        "          [--next-host <ip> --next-port <port> --psk-file <path> | --standalone-head]\n"
        "          [--engram-shard <path> --engram-meta <path>]\n"
        "          [--default-thinking-mode thinking|chat] [--default-reasoning-effort <1..100|low|high|max>]\n"
        "          [--max-thinking-tokens N] [--backend cpu|vulkan|cuda] [--gpu-device N] [--gpu-vram-mb MB]\n"
        "          [--shader-dir <dir>] [--cuda-lib <path>] [--codec q8|bf16] [--temperature F] [--threads N] [--prefault] [--hot-only-prefault] [--horizon-cold-moe] [--horizon-cold-ram-mb N] [--no-horizon-auto-gate] [--q8-dense|--no-q8-dense] [--q4-dense|--no-q4-dense]\n",
        prog);
}

} // namespace

int main(int argc, char** argv) {
    install_crash_diagnostics();
    std::string model_dir;
    uint32_t layer_start = 0u;
    uint32_t layer_end = 0u;
    bool has_layers = false;
    int http_port = 8080;
    std::string listen_host = "127.0.0.1";
    std::string api_key;
    bool allow_unauthenticated_lan = false;
    std::string next_host;
    int next_port = 0;
    std::string psk_file;
    bool standalone_head = false;
    std::string engram_shard;
    std::string engram_meta;
    std::string default_thinking_mode = "thinking";
    int default_reasoning_effort = 75;
    int default_max_thinking_tokens = 0;
    std::string backend_name = "cpu";
    int gpu_device = 0;
    uint32_t gpu_vram_mb = 4096u;
    std::string shader_dir;
    std::string cuda_lib;
    bool use_q8 = true;
    bool prefault = false;
    bool hot_only_prefault = false;
    bool horizon_cold_moe = false;
    bool horizon_auto_gate = true;
    uint64_t horizon_cold_ram_mb = 256u;
    int q8_dense_mode = 0; // 0 = auto (exact FP8 on AVX-512 BF16 CPUs, Q8_64 otherwise), 1 = force on, -1 = force off
    bool use_q4_dense = false;
    float default_temp = 0.0f;
    int threads = 0;

    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto need = [&](const char* flag) -> std::string {
            if (i + 1 >= argc) { std::fprintf(stderr, "Missing value for %s\n", flag); std::exit(2); }
            return argv[++i];
        };
        if (a == "--model-dir") model_dir = need("--model-dir");
        else if (a == "--layers") {
            if (i + 2 >= argc) { print_usage(argv[0]); return 2; }
            layer_start = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10));
            layer_end = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10));
            has_layers = true;
        } else if (a == "--http-port") http_port = std::atoi(need("--http-port").c_str());
        else if (a == "--host") listen_host = need("--host");
        else if (a == "--api-key") api_key = need("--api-key");
        else if (a == "--allow-unauthenticated-lan") allow_unauthenticated_lan = true;
        else if (a == "--next-host") next_host = need("--next-host");
        else if (a == "--next-port") next_port = std::atoi(need("--next-port").c_str());
        else if (a == "--psk-file") psk_file = need("--psk-file");
        else if (a == "--standalone-head") standalone_head = true;
        else if (a == "--engram-shard") engram_shard = need("--engram-shard");
        else if (a == "--engram-meta") engram_meta = need("--engram-meta");
        else if (a == "--default-thinking-mode") default_thinking_mode = need("--default-thinking-mode");
        else if (a == "--default-reasoning-effort") {
            default_reasoning_effort = strix::ds41::resolve_reasoning_effort(need("--default-reasoning-effort"), 75);
        }
        else if (a == "--max-thinking-tokens") default_max_thinking_tokens = std::max(0, std::atoi(need("--max-thinking-tokens").c_str()));
        else if (a == "--backend") backend_name = need("--backend");
        else if (a == "--gpu-device") gpu_device = std::atoi(need("--gpu-device").c_str());
        else if (a == "--gpu-vram-mb") gpu_vram_mb = static_cast<uint32_t>(std::strtoul(need("--gpu-vram-mb").c_str(), nullptr, 10));
        else if (a == "--shader-dir") shader_dir = need("--shader-dir");
        else if (a == "--cuda-lib") cuda_lib = need("--cuda-lib");
        else if (a == "--codec") use_q8 = (need("--codec") != "bf16");
        else if (a == "--temperature") default_temp = std::strtof(need("--temperature").c_str(), nullptr);
        else if (a == "--threads") threads = std::atoi(need("--threads").c_str());
        else if (a == "--prefault") prefault = true;
        else if (a == "--hot-only-prefault") { prefault = true; hot_only_prefault = true; }
        else if (a == "--horizon-cold-moe") horizon_cold_moe = true;
        else if (a == "--horizon-cold-ram-mb") horizon_cold_ram_mb = static_cast<uint64_t>(std::strtoull(need("--horizon-cold-ram-mb").c_str(), nullptr, 10));
        else if (a == "--no-horizon-auto-gate") horizon_auto_gate = false;
        else if (a == "--q8-dense") q8_dense_mode = 1;
        else if (a == "--no-q8-dense") q8_dense_mode = -1;
        else if (a == "--q4-dense") use_q4_dense = true;
        else if (a == "--no-q4-dense") use_q4_dense = false;
        else if (a == "--help" || a == "-h") { print_usage(argv[0]); return 0; }
        else { std::fprintf(stderr, "Unknown arg: %s\n", a.c_str()); return 2; }
    }

    if (model_dir.empty() || !has_layers || layer_end < layer_start) {
        print_usage(argv[0]);
        return 2;
    }
    if (!standalone_head && (next_host.empty() || next_port <= 0 || psk_file.empty())) {
        std::fprintf(stderr, "[ds41-server] Either --standalone-head or (--next-host & --next-port & --psk-file) required.\n");
        return 2;
    }
#ifdef _OPENMP
    if (threads > 0) omp_set_num_threads(threads);
#endif
    (void)threads;

    strix::link::ensure_sockets_initialized();
    std::string err;

    strix::ds41::Ds41Tokenizer tokenizer;
    if (!tokenizer.init_from_file((model_dir + "/core/tokenizer.json"), &err)) {
        std::fprintf(stderr, "[ds41-server] Tokenizer load failed: %s\n", err.c_str());
        return 1;
    }

    strix::ds41::Ds41EmbedTable embed_table;
    if (!embed_table.load(model_dir, &err)) {
        std::fprintf(stderr, "[ds41-server] Embed table load failed: %s\n", err.c_str());
        return 1;
    }

    std::unique_ptr<strix::ds41::Ds41MoeBackend> gpu_backend;
    if (backend_name == "vulkan") {
        gpu_backend = strix::ds41::create_ds41_vk_moe_backend(shader_dir, gpu_device, gpu_vram_mb, &err);
        if (!gpu_backend) std::fprintf(stderr, "[ds41-server] Vulkan MoE unavailable (%s); using CPU.\n", err.c_str());
    } else if (backend_name == "cuda") {
        gpu_backend = strix::ds41::create_ds41_cuda_moe_backend(cuda_lib, gpu_device, gpu_vram_mb, &err);
        if (!gpu_backend) std::fprintf(stderr, "[ds41-server] CUDA MoE unavailable (%s); using CPU.\n", err.c_str());
    }

    auto* db = strix::ds41::get_ds41_cuda_dense_backend(gpu_backend.get());
    const bool use_cpu_q8_dense = (!db) && (q8_dense_mode > 0 || use_q4_dense || (q8_dense_mode == 0 && !strix::ds41::ds41_cpu_has_avx512_bf16()));
    strix::ds41::Ds41Config cfg;
    std::unique_ptr<strix::ds41::Ds41HorizonColdMoeStreamer> horizon_streamer;
    if (horizon_cold_moe) {
        strix::ds41::Ds41ColdMoeConfig hcfg;
        hcfg.probe_dir = model_dir;
        hcfg.ram_cache_bytes = horizon_cold_ram_mb * 1024ull * 1024ull;
        hcfg.use_direct_io = true;
        hcfg.auto_gate = horizon_auto_gate;
        horizon_streamer = strix::ds41::create_ds41_horizon_cold_streamer(hcfg, &err);
        if (!horizon_streamer) {
            std::fprintf(stderr, "[ds41-server] Horizon cold MoE init failed: %s\n", err.c_str());
            return 1;
        }
    }
    size_t horizon_attached = 0u;
    std::vector<std::unique_ptr<strix::ds41::Ds41LayerRunner>> runners;
    for (uint32_t l = layer_start; l <= layer_end; ++l) {
        auto r = std::make_unique<strix::ds41::Ds41LayerRunner>(cfg);
        if (!r->init(l, model_dir, &err)) {
            std::fprintf(stderr, "[ds41-server] Layer %u init failed: %s\n", l, err.c_str());
            return 1;
        }
        if (horizon_streamer && r->weights_mut().expert_layer) {
            char cold_fname[48];
            std::snprintf(cold_fname, sizeof(cold_fname), "layer_%02u_cold.strixe", l);
            const std::string cold_path = (std::filesystem::path(model_dir) / cold_fname).string();
            std::FILE* chk = std::fopen(cold_path.c_str(), "rb");
            if (chk) {
                std::fclose(chk);
                if (!horizon_streamer->attach_layer(*r->weights_mut().expert_layer, cold_path, /*unmap_cold_mmap=*/true, &err)) {
                    std::fprintf(stderr, "[ds41-server] Horizon attach layer %u failed: %s\n", l, err.c_str());
                    return 1;
                }
                ++horizon_attached;
            }
        }
        if (gpu_backend) r->set_moe_backend(gpu_backend.get());
        if (db) {
            r->set_dense_backend(db);
            if (use_q4_dense) r->prepare_gpu_q4_big_dense();
        } else if (use_cpu_q8_dense) {
            r->prepare_cpu_q8_64(use_q4_dense);
        }
        runners.push_back(std::move(r));
    }
    if (horizon_streamer) {
        std::fprintf(stderr, "[ds41-server] horizon_cold_moe=ON gate=%s ram_mb=%llu layers_attached=%zu\n",
                     horizon_streamer->auto_gate_enabled() ? "ON" : "OFF",
                     static_cast<unsigned long long>(horizon_cold_ram_mb),
                     horizon_attached);
    }
    if (prefault) {
        if (!hot_only_prefault && !horizon_streamer && (gpu_backend != nullptr || runners.size() <= 14u)) {
            for (size_t ri = runners.size(); ri > 0u; --ri) {
                runners[ri - 1u]->advise_prefault_cold();
            }
        }
        for (auto& r : runners) r->advise_prefault_hot();
    }

    // Optional L1 NVMe Engram on Stage 1
    bool has_engram = false;
    uint32_t engram_layer_id = UINT32_MAX;
    strix::ds41::Ds41NgramHasher ng_hasher;
    strix::ds41::Ds41EngramTable engram_table;
    strix::ds41::Ds41EngramProj engram_proj;
    EngramPrefetchWorker engram_worker;
    if (!engram_shard.empty() && !engram_meta.empty()) {
        for (uint32_t el : cfg.engram_layers) {
            if (el >= layer_start && el <= layer_end) {
                engram_layer_id = el;
                break;
            }
        }
        if (engram_layer_id != UINT32_MAX) {
            if (!ng_hasher.load_meta(engram_meta, &err) ||
                !engram_table.open(engram_shard, engram_layer_id, &err) ||
                !engram_proj.load(engram_layer_id, model_dir, &err)) {
                std::fprintf(stderr, "[ds41-server] Engram L%02u init failed: %s\n", engram_layer_id, err.c_str());
                return 1;
            }
            has_engram = true;
            if (!runners.empty() && runners.front()->weights().layer_id != engram_layer_id) {
                engram_worker.start();
            }
        }
    }

    std::unique_ptr<strix::ds41::Ds41LmHead> lm_head;
    strix::link::Psk psk;
    strix::ds41::Ds41PipelineLeadClient lead_client;
    if (standalone_head) {
        lm_head = std::make_unique<strix::ds41::Ds41LmHead>();
        if (!lm_head->load(model_dir, &err)) {
            std::fprintf(stderr, "[ds41-server] LmHead init failed: %s\n", err.c_str());
            return 1;
        }
    } else {
        if (!strix::link::load_psk_from_file(psk_file, psk, &err)) {
            std::fprintf(stderr, "[ds41-server] PSK load failed: %s\n", err.c_str());
            return 1;
        }
        if (!lead_client.connect(next_host, next_port, psk, use_q8, &err)) {
            std::fprintf(stderr, "[ds41-server] Failed to connect to next stage %s:%d: %s\n",
                         next_host.c_str(), next_port, err.c_str());
            return 1;
        }
    }

    if (api_key.empty()) {
        if (const char* env_k = std::getenv("STRIX_API_KEY"); env_k && env_k[0] != '\0') {
            api_key = env_k;
        }
    }
    in_addr bind_ip{};
    if (::inet_pton(AF_INET, listen_host.c_str(), &bind_ip) != 1) {
        std::fprintf(stderr, "[ds41-server] Invalid --host IPv4 address: %s\n", listen_host.c_str());
        return 2;
    }
    const uint32_t bind_host_order = ntohl(bind_ip.s_addr);
    const bool bind_is_loopback = ((bind_host_order >> 24) == 127u);
    if (!bind_is_loopback && api_key.empty() && !allow_unauthenticated_lan) {
        std::fprintf(stderr,
            "[ds41-server] Refusing unauthenticated non-loopback bind on %s. "
            "Pass --api-key <key>, set STRIX_API_KEY, bind to 127.0.0.1, or pass --allow-unauthenticated-lan.\n",
            listen_host.c_str());
        return 2;
    }

    SockFd srv_fd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (srv_fd == kBadSock) {
        std::fprintf(stderr, "[ds41-server] socket() failed\n");
        return 1;
    }
    int reuse = 1;
    ::setsockopt(srv_fd, SOL_SOCKET, SO_REUSEADDR, reinterpret_cast<const char*>(&reuse), sizeof(reuse));
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(static_cast<uint16_t>(http_port));
    addr.sin_addr = bind_ip;
    if (::bind(srv_fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0 ||
        ::listen(srv_fd, 16) != 0) {
        std::fprintf(stderr, "[ds41-server] bind/listen failed on port %d\n", http_port);
        close_sock(srv_fd);
        return 1;
    }
    socklen_t alen = sizeof(addr);
    if (::getsockname(srv_fd, reinterpret_cast<sockaddr*>(&addr), &alen) == 0) {
        http_port = static_cast<int>(ntohs(addr.sin_port));
    }

    std::signal(SIGINT, handle_sig);
    std::signal(SIGTERM, handle_sig);

    std::mutex infer_mu;
    strix::ds41::Ds41SharedAttnState shared_attn;
    std::vector<uint32_t> cached_tokens;
    std::vector<uint32_t> standalone_recent_tokens;
    uint32_t seq_id = 1u;
    uint64_t s1_prof_steps = 0ull;
    const uint32_t next_layer = layer_end + 1u;
    const uint32_t outbound_kv_src = (!standalone_head && next_layer < cfg.n_layers && !cfg.is_kv_source(next_layer))
        ? cfg.kv_source_for(layer_end) : UINT32_MAX;
    const bool owns_outbound_kv = (outbound_kv_src != UINT32_MAX &&
                                   outbound_kv_src >= layer_start && outbound_kv_src <= layer_end);

    auto rollback_local_to = [&](uint32_t keep_pos) {
        if (keep_pos == 0u) {
            for (auto& r : runners) r->reset_cache();
            shared_attn.reset();
            if (has_engram) ng_hasher.reset();
            cached_tokens.clear();
            standalone_recent_tokens.clear();
        } else {
            for (auto& r : runners) r->rollback_cache(keep_pos);
            shared_attn.active_compress_len = keep_pos;
            shared_attn.active_topk_idxs.clear();
            shared_attn.active_topk_stride = 0u;
            shared_attn.active_candidates.clear();
            shared_attn.active_candidates_stride = 0u;
            if (has_engram) ng_hasher.rollback(keep_pos);
            if (cached_tokens.size() > keep_pos) cached_tokens.resize(keep_pos);
        }
    };

    struct StepResult {
        uint32_t n_emitted = 0u;
        uint32_t next_draft_len = 0u;
        uint32_t emitted[9]{};
        uint32_t next_draft[9]{};
    };

    auto run_stage1_local = [&](const std::vector<uint32_t>& toks,
                                uint32_t start_pos,
                                bool send_prefetch,
                                std::vector<float>& out_x,
                                std::vector<float>& out_pre_mix,
                                std::string& out_err) -> bool {
        const uint32_t B = static_cast<uint32_t>(toks.size());
        if (B == 0u) { out_err = "empty tokens"; return false; }
        g_diag_seq.store(seq_id, std::memory_order_relaxed);
        g_diag_pos.store(start_pos, std::memory_order_relaxed);
        g_diag_B.store(B, std::memory_order_relaxed);
        if (!embed_table.embed_tokens(toks.data(), B, cfg.dim, cfg.hc_mult, out_x, &out_err)) return false;

        if (start_pos == 0u) {
            for (auto& r : runners) r->reset_cache();
            shared_attn.reset();
            if (has_engram) ng_hasher.reset();
            cached_tokens.clear();
            standalone_recent_tokens.clear();
        }
        if (send_prefetch && !standalone_head) {
            lead_client.send_prefetch_engram(seq_id, start_pos, toks);
        }

        std::vector<int64_t> engram_hashes;
        std::vector<float> engram_embeds;
        std::string engram_lookup_err;
        bool engram_submitted = false;
        struct EngramWaitGuard {
            EngramPrefetchWorker& worker;
            bool& submitted;
            ~EngramWaitGuard() {
                if (submitted) (void)worker.wait();
            }
        } engram_wait_guard{engram_worker, engram_submitted};

        const bool use_async_engram =
            has_engram && (B >= 2u) && engram_worker.running() &&
            !runners.empty() && runners.front()->weights().layer_id != engram_layer_id;
        if (use_async_engram) {
            if (!ng_hasher.compute_hashes(engram_layer_id, toks.data(), B, start_pos,
                                          engram_hashes, true, &out_err)) {
                return false;
            }
            const uint32_t ncols = ng_hasher.n_hash_cols();
            engram_worker.submit(&engram_table, engram_hashes.data(), B, ncols, &engram_embeds, &engram_lookup_err);
            engram_submitted = true;
        }

        out_pre_mix.assign(static_cast<size_t>(B) * cfg.hc_mult, 0.0f);
        for (uint32_t b = 0; b < B; ++b) out_pre_mix[static_cast<size_t>(b) * cfg.hc_mult] = 1.0f;

        std::vector<std::vector<uint32_t>> prev_cold_experts(runners.size());
        for (size_t ri = 0; ri < runners.size(); ++ri) {
            auto& r = runners[ri];
            if (horizon_streamer && ri + 1u < runners.size() && !prev_cold_experts[ri + 1u].empty()) {
                (void)horizon_streamer->prefetch_layer_lookahead(
                    runners[ri + 1u]->weights().layer_id,
                    prev_cold_experts[ri + 1u].data(),
                    static_cast<uint32_t>(prev_cold_experts[ri + 1u].size()));
            }
            if (has_engram && r->weights().layer_id == engram_layer_id) {
                if (use_async_engram) {
                    const bool lookup_ok = engram_worker.wait();
                    engram_submitted = false;
                    if (!lookup_ok) {
                        out_err = engram_lookup_err;
                        return false;
                    }
                    if (!engram_proj.apply(out_x.data(), engram_embeds.data(), B, cfg.dim, cfg.hc_mult, &out_err)) {
                        return false;
                    }
                } else {
                    if (!ng_hasher.compute_hashes(engram_layer_id, toks.data(), B, start_pos,
                                                  engram_hashes, true, &out_err) ||
                        !engram_table.lookup(engram_hashes.data(), B, ng_hasher.n_hash_cols(),
                                             engram_embeds, &engram_lookup_err) ||
                        !engram_proj.apply(out_x.data(), engram_embeds.data(), B, cfg.dim, cfg.hc_mult, &out_err)) {
                        if (out_err.empty()) out_err = engram_lookup_err;
                        return false;
                    }
                }
            }
            strix::ds41::Ds41StepStats step_st;
            if (!r->forward(out_x.data(), B, start_pos, horizon_streamer ? &step_st : nullptr, &out_err, out_pre_mix.data(), &shared_attn)) {
                return false;
            }
            if (horizon_streamer && r->weights().expert_layer) {
                auto& pc = prev_cold_experts[ri];
                pc.clear();
                for (uint32_t eid : step_st.selected_experts) {
                    if (r->weights().expert_layer->cold_slot(eid) >= 0 &&
                        r->weights().expert_layer->hot_slot(eid) < 0 &&
                        std::find(pc.begin(), pc.end(), eid) == pc.end()) {
                        pc.push_back(eid);
                    }
                }
            }
        }

        for (uint32_t b = 0; b < B; ++b) {
            const size_t pos = static_cast<size_t>(start_pos) + b;
            if (pos < cached_tokens.size()) cached_tokens[pos] = toks[b];
            else cached_tokens.push_back(toks[b]);
        }
        return true;
    };

    auto build_stage1_packet = [&](uint8_t opcode,
                                   const std::vector<uint32_t>& toks,
                                   uint32_t start_pos,
                                   const strix::Ds41SampleParams& sp,
                                   bool skip_lm_head,
                                   bool is_verify_spec,
                                   std::vector<float>&& x,
                                   std::vector<float>&& pre_mix,
                                   strix::ds41::Ds41PipePacket& pkt,
                                   std::string& out_err,
                                   std::vector<uint8_t>* prepacked_l20 = nullptr) -> bool {
        const uint32_t B = static_cast<uint32_t>(toks.size());
        pkt.hdr = strix::StrixPipeFrameHeader{};
        pkt.hdr.opcode = opcode;
        pkt.hdr.batch_tokens = static_cast<uint16_t>(B);
        pkt.hdr.seq_id = seq_id;
        pkt.hdr.start_pos = start_pos;
        pkt.residual = std::move(x);
        pkt.pre_mix = std::move(pre_mix);
        pkt.l20_delta.clear();
        pkt.l20_state.clear();
        pkt.token_ids = toks;
        pkt.skip_lm_head = skip_lm_head;
        pkt.is_verify_spec = is_verify_spec;
        pkt.has_sample_params = true;
        pkt.sample_params = sp;
        if (owns_outbound_kv) {
            if (prepacked_l20 && !prepacked_l20->empty()) {
                pkt.l20_state = std::move(*prepacked_l20);
            } else {
                auto& r_src = runners[outbound_kv_src - layer_start];
                const bool send_ik_cand = (outbound_kv_src == cfg.candidate_source_layer);
                const bool send_topk = !cfg.is_index_source(next_layer);
                if (!r_src->pack_shared_kv_state(start_pos, B, shared_attn, send_ik_cand, send_topk, pkt.l20_state)) {
                    out_err = "Failed packing shared KV state";
                    return false;
                }
            }
        }
        return true;
    };

    auto decode_verify_reply = [&](const std::vector<uint8_t>& ret,
                                   uint32_t start_pos,
                                   uint32_t total_B,
                                   bool is_verify_spec,
                                   StepResult& out_step,
                                   std::string& out_err,
                                   bool already_rolled_back = false) -> bool {
        if (ret.size() >= 88u) {
            uint32_t n_em = 0u, nd_len = 0u;
            std::memcpy(&n_em, ret.data() + 0u, 4u);
            std::memcpy(&nd_len, ret.data() + 4u, 4u);
            if (n_em == 0u || n_em > 9u || nd_len > 9u) {
                out_err = "Invalid n_emitted/next_draft_len in DSpark B=9 payload";
                return false;
            }
            out_step.n_emitted = n_em;
            out_step.next_draft_len = nd_len;
            std::memcpy(out_step.emitted, ret.data() + 8u, 36u);
            std::memcpy(out_step.next_draft, ret.data() + 44u, 36u);
            if (!already_rolled_back && is_verify_spec && n_em < total_B) {
                rollback_local_to(start_pos + n_em);
            }
            return true;
        }
        if (ret.size() >= 48u) {
            uint32_t n_em = 0u, has_nd = 0u;
            std::memcpy(&n_em, ret.data() + 0u, 4u);
            std::memcpy(&has_nd, ret.data() + 4u, 4u);
            if (n_em == 0u || n_em > 5u) {
                out_err = "Invalid n_emitted in DSpark payload";
                return false;
            }
            out_step.n_emitted = n_em;
            out_step.next_draft_len = (has_nd != 0u) ? 5u : 0u;
            std::memcpy(out_step.emitted, ret.data() + 8u, 20u);
            std::memcpy(out_step.next_draft, ret.data() + 28u, 20u);
            if (!already_rolled_back && is_verify_spec && n_em < total_B) {
                rollback_local_to(start_pos + n_em);
            }
            return true;
        }
        if (ret.size() < 8u) {
            out_err = "Short terminal verify payload";
            return false;
        }
        uint32_t tok0 = 0u;
        std::memcpy(&tok0, ret.data(), 4u);
        out_step.n_emitted = 1u;
        out_step.next_draft_len = 0u;
        out_step.emitted[0] = tok0;
        return true;
    };

    auto run_forward_step = [&](const std::vector<uint32_t>& toks,
                                uint32_t start_pos,
                                const strix::Ds41SampleParams& sp,
                                bool skip_lm_head,
                                bool is_verify_spec,
                                StepResult& out_step,
                                std::string& out_err) -> bool {
        out_step = StepResult{};
        const uint32_t B = static_cast<uint32_t>(toks.size());
        const auto t_s1_0 = std::chrono::steady_clock::now();

        std::vector<float> x, pre_mix;
        if (!run_stage1_local(toks, start_pos, true, x, pre_mix, out_err)) {
            return false;
        }

        if (standalone_head && lm_head) {
            if (skip_lm_head) {
                return true;
            }
            uint32_t tok0 = 0u;
            float logit = 0.0f;
            if (!lm_head->forward_last(x.data(), pre_mix.data(), B, tok0, logit,
                                       sp, 0x123456789ull + seq_id + start_pos,
                                       &standalone_recent_tokens, nullptr, &out_err)) {
                return false;
            }
            standalone_recent_tokens.push_back(tok0);
            if (standalone_recent_tokens.size() > 256u) {
                standalone_recent_tokens.erase(
                    standalone_recent_tokens.begin(),
                    standalone_recent_tokens.begin() + static_cast<ptrdiff_t>(standalone_recent_tokens.size() - 256u));
            }
            out_step.n_emitted = 1u;
            out_step.next_draft_len = 0u;
            out_step.emitted[0] = tok0;
            return true;
        }

        strix::ds41::Ds41PipePacket pkt;
        if (!build_stage1_packet(strix::kPipeOpFwdHop1, toks, start_pos, sp, skip_lm_head, is_verify_spec,
                                 std::move(x), std::move(pre_mix), pkt, out_err)) {
            return false;
        }

        const double s1_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_s1_0).count();
        const auto t_down0 = std::chrono::steady_clock::now();
        std::vector<uint8_t> ret;
        if (!lead_client.step(pkt, ret, nullptr, &out_err)) return false;
        const auto t_down1 = std::chrono::steady_clock::now();
        if (!skip_lm_head) {
            const double down_ms = std::chrono::duration<double, std::milli>(t_down1 - t_down0).count();
            const double tot_ms = std::chrono::duration<double, std::milli>(t_down1 - t_s1_0).count();
            const uint64_t pstep = ++s1_prof_steps;
            if (pstep <= 5ull || (pstep % 10ull) == 0ull) {
                std::printf("[ds41-prof] S1 L%u..%u B=%u s1=%.1fms downstream=%.1fms total=%.1fms\n",
                            layer_start, layer_end, B, s1_ms, down_ms, tot_ms);
                std::fflush(stdout);
            }
        }
        if (skip_lm_head) {
            return true;
        }
        return decode_verify_reply(ret, start_pos, B, is_verify_spec, out_step, out_err);
    };

    std::printf("[ds41-server] HTTP OpenAI API ready on port %d | layers %u..%u | dense=%s | vocab=%u | mode=%s (%d) | engram=%s | %s\n",
                http_port, layer_start, layer_end,
                use_q4_dense ? "q4_64" : ((db || !use_cpu_q8_dense) ? "fp8" : "q8_64"),
                tokenizer.vocab_size(),
                default_thinking_mode.c_str(), default_reasoning_effort,
                has_engram ? ("L" + std::to_string(engram_layer_id)).c_str() : "off",
                standalone_head ? "STANDALONE" : ("PIPELINE->" + next_host + ":" + std::to_string(next_port)).c_str());
    std::fflush(stdout);

    while (!g_stop.load()) {
#ifdef _WIN32
        WSAPOLLFD pfd{srv_fd, POLLRDNORM, 0};
        if (::WSAPoll(&pfd, 1, 200) <= 0) continue;
#else
        struct pollfd pfd{srv_fd, POLLIN, 0};
        if (::poll(&pfd, 1, 200) <= 0) continue;
#endif
        SockFd cfd = ::accept(srv_fd, nullptr, nullptr);
        if (cfd == kBadSock) continue;
        int nodelay = 1;
        ::setsockopt(cfd, IPPROTO_TCP, TCP_NODELAY, reinterpret_cast<const char*>(&nodelay), sizeof(nodelay));
#ifdef _WIN32
        DWORD rcv_ms = 30000;
        ::setsockopt(cfd, SOL_SOCKET, SO_RCVTIMEO, reinterpret_cast<const char*>(&rcv_ms), sizeof(rcv_ms));
#else
        timeval rcv_tv{30, 0};
        ::setsockopt(cfd, SOL_SOCKET, SO_RCVTIMEO, &rcv_tv, sizeof(rcv_tv));
#endif

        constexpr size_t kMaxHeaderBytes = 64u * 1024u;
        constexpr size_t kMaxBodyBytes   = 16u * 1024u * 1024u;
        std::string raw_req;
        char buf[4096];
        size_t hdr_end = std::string::npos;
        size_t content_len = 0u;
        bool req_too_large = false;
        bool bad_cl = false;
        while (true) {
            const int r = ::recv(cfd, buf, sizeof(buf), 0);
            if (r <= 0) break;
            raw_req.append(buf, static_cast<size_t>(r));
            if (hdr_end == std::string::npos) {
                if (raw_req.size() > kMaxHeaderBytes) {
                    req_too_large = true;
                    break;
                }
                hdr_end = raw_req.find("\r\n\r\n");
                if (hdr_end != std::string::npos) {
                    if (hdr_end > kMaxHeaderBytes) {
                        req_too_large = true;
                        break;
                    }
                    const std::string hdrs = raw_req.substr(0, hdr_end);
                    std::string low = hdrs;
                    for (char& ch : low) ch = static_cast<char>(std::tolower(static_cast<uint8_t>(ch)));
                    const std::string needle = "\r\ncontent-length:";
                    const size_t clp = low.find(needle);
                    if (clp != std::string::npos) {
                        const char* p = low.c_str() + clp + needle.size();
                        while (*p == ' ' || *p == '\t') ++p;
                        if (*p < '0' || *p > '9') {
                            bad_cl = true;
                            break;
                        }
                        uint64_t parsed = 0u;
                        while (*p >= '0' && *p <= '9') {
                            const uint64_t digit = static_cast<uint64_t>(*p - '0');
                            if (parsed > (kMaxBodyBytes - digit) / 10u) {
                                req_too_large = true;
                                break;
                            }
                            parsed = parsed * 10u + digit;
                            ++p;
                        }
                        if (req_too_large) break;
                        while (*p == ' ' || *p == '\t') ++p;
                        if (*p != '\0' && *p != '\r') {
                            bad_cl = true;
                            break;
                        }
                        content_len = static_cast<size_t>(parsed);
                    }
                }
            } else if (raw_req.size() - (hdr_end + 4u) > kMaxBodyBytes) {
                req_too_large = true;
                break;
            }
            if (hdr_end != std::string::npos && content_len <= raw_req.size() - (hdr_end + 4u)) {
                break;
            }
        }

        if (req_too_large) {
            send_http_json(cfd, 413, "Payload Too Large", "{\"error\":{\"message\":\"Request header or body too large\"}}");
            close_sock(cfd);
            continue;
        }
        if (bad_cl || hdr_end == std::string::npos) {
            if (bad_cl) {
                send_http_json(cfd, 400, "Bad Request", "{\"error\":{\"message\":\"Invalid Content-Length header\"}}");
            }
            close_sock(cfd);
            continue;
        }
        const size_t line_end = raw_req.find("\r\n");
        const std::string req_line = raw_req.substr(0, line_end);
        const std::string body = raw_req.substr(hdr_end + 4u, std::min(content_len, raw_req.size() - (hdr_end + 4u)));

        if (!api_key.empty() && req_line.rfind("GET /health", 0) != 0) {
            const std::string hdrs_low = [&]() {
                std::string s = raw_req.substr(0, hdr_end);
                for (char& ch : s) ch = static_cast<char>(std::tolower(static_cast<uint8_t>(ch)));
                return s;
            }();
            const std::string orig_hdrs = raw_req.substr(0, hdr_end);
            std::string candidate;
            const std::string auth_key = "\r\nauthorization:";
            const size_t ap = hdrs_low.find(auth_key);
            if (ap != std::string::npos) {
                size_t vs = ap + auth_key.size();
                size_t ve = orig_hdrs.find("\r\n", vs);
                std::string val = orig_hdrs.substr(vs, (ve == std::string::npos) ? std::string::npos : (ve - vs));
                const size_t first_nb = val.find_first_not_of(" \t");
                if (first_nb != std::string::npos) {
                    val.erase(0, first_nb);
                } else {
                    val.clear();
                }
                if (val.size() >= 7u) {
                    std::string pfx = val.substr(0u, 7u);
                    for (char& ch : pfx) ch = static_cast<char>(std::tolower(static_cast<uint8_t>(ch)));
                    if (pfx == "bearer ") {
                        candidate = val.substr(7u);
                    }
                }
            }
            volatile unsigned char diff = (candidate.size() == api_key.size()) ? 0u : 1u;
            const size_t cmp_len = std::min(candidate.size(), api_key.size());
            for (size_t i = 0; i < cmp_len; ++i) {
                diff |= static_cast<unsigned char>(candidate[i] ^ api_key[i]);
            }
            if (diff != 0u) {
                send_http_json(cfd, 401, "Unauthorized", "{\"error\":{\"message\":\"Invalid or missing API key\"}}");
                close_sock(cfd);
                continue;
            }
        }

        if (req_line.rfind("GET /health", 0) == 0) {
            std::ostringstream js;
            js << "{\"status\":\"ok\",\"model\":\"deepseek-v4.1-flash-1214\",\"layers\":["
               << layer_start << "," << layer_end << "],\"mode\":\""
               << (standalone_head ? "standalone" : "cluster") << "\",\"vocab\":" << tokenizer.vocab_size()
               << ",\"engram\":" << (has_engram ? "true" : "false")
               << ",\"cached_prefix\":" << cached_tokens.size() << "}";
            send_http_json(cfd, 200, "OK", js.str());
        } else if (req_line.rfind("GET /v1/models", 0) == 0) {
            send_http_json(cfd, 200, "OK",
                "{\"object\":\"list\",\"data\":[{\"id\":\"deepseek-v4.1-flash-1214\",\"object\":\"model\",\"owned_by\":\"glacier\"}]}");
        } else if (req_line.rfind("POST /v1/chat/completions", 0) == 0 ||
                   req_line.rfind("POST /v1/completions", 0) == 0) {
            const bool is_chat = (req_line.rfind("POST /v1/chat/completions", 0) == 0);
            const bool stream = extract_json_bool(body, "stream", false);
            const int default_max = is_chat ? 512 : 128;
            const int max_tokens = std::max(1, std::min(8192, extract_json_int(body, "max_tokens", default_max)));
            const int max_thinking_tokens = std::max(0, extract_json_int(body, "max_thinking_tokens", default_max_thinking_tokens));
            const auto stop_seqs = extract_json_string_array_or_single(body, "stop");

            strix::Ds41SampleParams sp{};
            sp.temperature = extract_json_float(body, "temperature", default_temp);
            sp.top_p = extract_json_float(body, "top_p", 1.0f);
            sp.min_p = extract_json_float(body, "min_p", 0.0f);
            float rpen = extract_json_float(body, "repetition_penalty", -1.0f);
            if (rpen < 0.0f) rpen = extract_json_float(body, "repeat_penalty", 1.0f);
            sp.repeat_penalty = (rpen > 0.0f) ? rpen : 1.0f;
            sp.top_k = static_cast<uint32_t>(std::max(0, extract_json_int(body, "top_k", 0)));
            sp.seed_lo = static_cast<uint32_t>(extract_json_int(body, "seed", 0));

            std::string thinking_mode = default_thinking_mode;
            if (is_chat) {
                std::string tm;
                if (extract_json_string(body, "thinking_mode", tm) && (tm == "chat" || tm == "thinking")) {
                    thinking_mode = tm;
                } else {
                    size_t ep = find_top_json_key_value(body, "enable_thinking");
                    if (ep != std::string::npos) {
                        thinking_mode = extract_json_bool(body, "enable_thinking", true) ? "thinking" : "chat";
                    }
                }
            } else {
                thinking_mode = "chat";
            }

            std::vector<uint32_t> prompt_ids;
            if (is_chat) {
                const auto msgs = extract_messages(body);
                strix::ds41::Ds41ChatOptions copts;
                copts.thinking_mode = thinking_mode;
                copts.reasoning_effort = extract_reasoning_effort_param(body, default_reasoning_effort);
                copts.drop_thinking = extract_json_bool(body, "drop_thinking", true);
                copts.tools_json = extract_json_raw_object_array(body, "tools");
                copts.add_generation_prompt = true;
                prompt_ids = tokenizer.encode_chat(msgs, copts);
            } else {
                std::string prompt_text;
                extract_json_string(body, "prompt", prompt_text);
                prompt_ids = tokenizer.encode(prompt_text, true);
            }
            if (prompt_ids.empty()) prompt_ids.push_back(tokenizer.bos_id());

            std::vector<uint32_t> gen_ids;
            std::string ferr;
            double prefill_ms = 0.0;
            double decode_ms = 0.0;
            int decode_steps = 0;
            int thinking_tokens = 0;
            size_t lcp_used = 0u;
            bool ok = true;
            std::string finish_reason = "length";

            {
                std::lock_guard<std::mutex> lk(infer_mu);
                ++seq_id;

                // Multi-turn KV prefix cache match + exact rollback (bit-exact odd-pos ratio=2 ring)
                size_t lcp = 0u;
                const size_t max_lcp = std::min(cached_tokens.size(), prompt_ids.size() - 1u);
                while (lcp < max_lcp && cached_tokens[lcp] == prompt_ids[lcp]) ++lcp;

                if (lcp < cached_tokens.size()) {
                    const size_t drop = cached_tokens.size() - lcp;
                    if (drop <= 896u && lcp >= 1u) {
                        rollback_local_to(static_cast<uint32_t>(lcp));
                    } else {
                        lcp = 0u;
                        rollback_local_to(0u);
                    }
                }
                lcp_used = lcp;

                // Chunked B=32 prefill with skip_lm_head on intermediate chunks
                const auto tp0 = std::chrono::steady_clock::now();
                StepResult last_step{};
                constexpr size_t kPrefillChunk = 32u;
                for (size_t pos = lcp_used; pos < prompt_ids.size();) {
                    const size_t cend = std::min(prompt_ids.size(), pos + kPrefillChunk);
                    std::vector<uint32_t> chunk(prompt_ids.begin() + static_cast<ptrdiff_t>(pos),
                                                prompt_ids.begin() + static_cast<ptrdiff_t>(cend));
                    const bool skip_head = (cend < prompt_ids.size());
                    if (!run_forward_step(chunk, static_cast<uint32_t>(pos), sp, skip_head, false, last_step, ferr)) {
                        ok = false;
                        break;
                    }
                    pos = cend;
                }
                const auto tp1 = std::chrono::steady_clock::now();
                prefill_ms = std::chrono::duration<double, std::milli>(tp1 - tp0).count();
                uint32_t next_tok = ok ? last_step.emitted[0] : tokenizer.eos_id();

                bool sse_started = false;
                bool client_alive = true;
                bool in_thinking = is_chat && (thinking_mode == "thinking");
                bool still_thinking = is_chat && (thinking_mode == "thinking");
                std::string full_decoded;
                size_t sent_reason_len = 0u;
                size_t sent_content_len = 0u;
                std::string stream_reason;
                std::string stream_content;

                auto emit_sse_delta = [&](uint32_t tok) {
                    if (tok == tokenizer.eos_id()) return;
                    if (in_thinking && tok == tokenizer.think_end_id()) {
                        in_thinking = false;
                        return;
                    }
                    const std::string piece = tokenizer.decode_token(tok, true);
                    if (piece.empty()) return;
                    full_decoded += piece;
                    if (in_thinking) stream_reason += piece;
                    else stream_content += piece;

                    size_t cut = 0u;
                    if (!stop_seqs.empty() && matches_any_stop(full_decoded, stop_seqs, cut)) {
                        finish_reason = "stop";
                        return;
                    }

                    std::ostringstream djs;
                    djs << "{\"id\":\"ds41-" << seq_id << "\",\"object\":\""
                        << (is_chat ? "chat.completion.chunk" : "text_completion")
                        << "\",\"model\":\"deepseek-v4.1-flash-1214\",\"choices\":[{\"index\":0,";
                    if (is_chat) {
                        if (stream_reason.size() > sent_reason_len) {
                            const std::string d = stream_reason.substr(sent_reason_len);
                            sent_reason_len = stream_reason.size();
                            djs << "\"delta\":{\"reasoning_content\":\"" << json_escape(d) << "\"},";
                        } else if (stream_content.size() > sent_content_len) {
                            const std::string d = stream_content.substr(sent_content_len);
                            sent_content_len = stream_content.size();
                            djs << "\"delta\":{\"content\":\"" << json_escape(d) << "\"},";
                        } else {
                            return;
                        }
                    } else {
                        djs << "\"text\":\"" << json_escape(piece) << "\",";
                    }
                    djs << "\"finish_reason\":null}]}";
                    if (!send_sse_data(cfd, djs.str())) client_alive = false;
                };

                if (ok && stream) {
                    if (!send_sse_headers(cfd)) {
                        client_alive = false;
                    } else {
                        sse_started = true;
                        if (is_chat) {
                            send_sse_data(cfd,
                                "{\"id\":\"ds41-" + std::to_string(seq_id) +
                                "\",\"object\":\"chat.completion.chunk\",\"model\":\"deepseek-v4.1-flash-1214\","
                                "\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\"},\"finish_reason\":null}]}");
                        }
                    }
                }

                if (ok) {
                    gen_ids.push_back(next_tok);
                    if (still_thinking) {
                        if (next_tok == tokenizer.think_end_id()) still_thinking = false;
                        else ++thinking_tokens;
                    }
                    if (next_tok == tokenizer.eos_id()) {
                        finish_reason = "stop";
                    } else if (sse_started && client_alive) {
                        emit_sse_delta(next_tok);
                    } else if (!stop_seqs.empty()) {
                        const std::string piece = tokenizer.decode_token(next_tok, true);
                        full_decoded += piece;
                        size_t cut = 0u;
                        if (matches_any_stop(full_decoded, stop_seqs, cut)) finish_reason = "stop";
                    }

                    uint32_t cur_pos = static_cast<uint32_t>(prompt_ids.size());
                    struct PrecomputedC0 {
                        bool valid = false;
                        uint32_t tok = 0u;
                        uint32_t pos = 0u;
                        std::vector<float> x;
                        std::vector<float> pre_mix;
                        std::vector<uint8_t> l20_state;
                        double s1_ms = 0.0;
                    } pre_c0;

                    auto can_precompute_anchor = [&](uint32_t n_em, const uint32_t* em) -> bool {
                        if (standalone_head || !client_alive || n_em == 0u) return false;
                        if (static_cast<int>(gen_ids.size() + n_em) >= max_tokens) return false;
                        bool sim_still_thinking = still_thinking;
                        int sim_thinking_tokens = thinking_tokens;
                        std::string sim_decoded;
                        if (!stop_seqs.empty()) sim_decoded = full_decoded;
                        for (uint32_t k = 0u; k < n_em; ++k) {
                            const uint32_t tok = em[k];
                            if (tok == tokenizer.eos_id()) return false;
                            if (sim_still_thinking) {
                                if (tok == tokenizer.think_end_id()) {
                                    sim_still_thinking = false;
                                } else {
                                    ++sim_thinking_tokens;
                                    if (max_thinking_tokens > 0 && sim_thinking_tokens >= max_thinking_tokens) {
                                        return false;
                                    }
                                }
                            }
                            if (!stop_seqs.empty()) {
                                if (!is_chat || !sim_still_thinking || tok != tokenizer.think_end_id()) {
                                    sim_decoded += tokenizer.decode_token(tok, true);
                                    size_t cut = 0u;
                                    if (matches_any_stop(sim_decoded, stop_seqs, cut)) return false;
                                }
                            }
                        }
                        return true;
                    };

                    auto finish_decode_tail_with_overlap = [&](const strix::ds41::Ds41PipePacket& tail_pkt,
                                                               uint32_t step_start_pos,
                                                               uint32_t total_B,
                                                               bool is_verify_spec,
                                                               StepResult& out_step,
                                                               double& out_down_wait_ms,
                                                               double& out_overlap_c0_ms,
                                                               std::string& out_err) -> bool {
                        out_down_wait_ms = 0.0;
                        out_overlap_c0_ms = 0.0;
                        const auto t_tail0 = std::chrono::steady_clock::now();
                        strix::ds41::Ds41AnchorReadyInfo anchor;
                        std::vector<uint8_t> ret;
                        if (!lead_client.send_tail_and_wait_anchor(tail_pkt, anchor, ret, &out_err)) {
                            pre_c0.valid = false;
                            return false;
                        }
                        if (!anchor.got_anchor) {
                            out_down_wait_ms = std::chrono::duration<double, std::milli>(
                                std::chrono::steady_clock::now() - t_tail0).count();
                            pre_c0.valid = false;
                            return decode_verify_reply(ret, step_start_pos, total_B, is_verify_spec, out_step, out_err, false);
                        }
                        if (anchor.seq_id != seq_id || anchor.step_start_pos != step_start_pos ||
                            anchor.n_emitted == 0u || anchor.n_emitted > total_B) {
                            out_err = "Anchor ready metadata mismatch";
                            pre_c0.valid = false;
                            return false;
                        }
                        if (is_verify_spec && anchor.n_emitted < total_B) {
                            rollback_local_to(step_start_pos + anchor.n_emitted);
                        }
                        pre_c0.valid = false;
                        if (can_precompute_anchor(anchor.n_emitted, anchor.emitted)) {
                            const uint32_t next_pos = step_start_pos + anchor.n_emitted;
                            const uint32_t anchor_tok = anchor.emitted[anchor.n_emitted - 1u];
                            const auto t_c0_0 = std::chrono::steady_clock::now();
                            if (!run_stage1_local({anchor_tok}, next_pos, false, pre_c0.x, pre_c0.pre_mix, out_err)) {
                                return false;
                            }
                            if (owns_outbound_kv) {
                                auto& r_src = runners[outbound_kv_src - layer_start];
                                const bool send_ik_cand = (outbound_kv_src == cfg.candidate_source_layer);
                                const bool send_topk = !cfg.is_index_source(next_layer);
                                if (!r_src->pack_shared_kv_state(next_pos, 1u, shared_attn, send_ik_cand, send_topk, pre_c0.l20_state)) {
                                    out_err = "Failed packing pre_c0 shared KV state";
                                    return false;
                                }
                            } else {
                                pre_c0.l20_state.clear();
                            }
                            pre_c0.valid = true;
                            pre_c0.tok = anchor_tok;
                            pre_c0.pos = next_pos;
                            pre_c0.s1_ms = std::chrono::duration<double, std::milli>(
                                std::chrono::steady_clock::now() - t_c0_0).count();
                            out_overlap_c0_ms = pre_c0.s1_ms;
                        }
                        if (!lead_client.wait_verify_tail(ret, &out_err)) {
                            if (pre_c0.valid) {
                                rollback_local_to(step_start_pos + anchor.n_emitted);
                                pre_c0.valid = false;
                            }
                            return false;
                        }
                        out_down_wait_ms = std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now() - t_tail0).count();
                        if (!decode_verify_reply(ret, step_start_pos, total_B, is_verify_spec, out_step, out_err, true)) {
                            if (pre_c0.valid) {
                                rollback_local_to(step_start_pos + anchor.n_emitted);
                                pre_c0.valid = false;
                            }
                            return false;
                        }
                        if (pre_c0.valid &&
                            (out_step.n_emitted != anchor.n_emitted ||
                             (out_step.next_draft_len >= 2u && out_step.next_draft[0] != pre_c0.tok))) {
                            rollback_local_to(step_start_pos + out_step.n_emitted);
                            pre_c0.valid = false;
                        }
                        return true;
                    };

                    auto run_decode_split_step = [&](const std::vector<uint32_t>& toks,
                                                     uint32_t start_pos,
                                                     const strix::Ds41SampleParams& step_sp,
                                                     StepResult& out_step,
                                                     std::string& out_err) -> bool {
                        out_step = StepResult{};
                        const uint32_t total_B = static_cast<uint32_t>(toks.size());
                        if (total_B < 2u) {
                            return false;
                        }
                        const uint32_t rem = total_B - 1u;
                        std::vector<uint32_t> chunk_lens;
                        if (rem <= 4u) chunk_lens = {1u, rem};
                        else chunk_lens = {1u, rem / 2u, rem - (rem / 2u)};

                        const auto t_step0 = std::chrono::steady_clock::now();
                        uint32_t cur_off = 0u;
                        double s1_sum_ms = 0.0;
                        double down_ms = 0.0;
                        double overlap_c0_ms = 0.0;
                        std::string b_desc;
                        std::string s1_desc;
                        for (size_t ci = 0u; ci < chunk_lens.size(); ++ci) {
                            const uint32_t clen = chunk_lens[ci];
                            const bool is_last = (ci + 1u == chunk_lens.size());
                            const std::vector<uint32_t> c_toks(toks.begin() + cur_off, toks.begin() + cur_off + clen);
                            const auto t_c0 = std::chrono::steady_clock::now();
                            std::vector<float> x_c, pre_c;
                            std::vector<uint8_t> pre_l20;
                            double c_ms = 0.0;
                            bool used_pre = false;
                            if (ci == 0u && clen == 1u && pre_c0.valid &&
                                pre_c0.pos == start_pos && pre_c0.tok == c_toks[0]) {
                                x_c = std::move(pre_c0.x);
                                pre_c = std::move(pre_c0.pre_mix);
                                pre_l20 = std::move(pre_c0.l20_state);
                                pre_c0.valid = false;
                                used_pre = true;
                                if (has_engram) {
                                    lead_client.send_prefetch_engram(seq_id, start_pos, c_toks);
                                }
                            } else {
                                if (ci == 0u && pre_c0.valid) {
                                    rollback_local_to(start_pos);
                                    pre_c0.valid = false;
                                }
                                if (!run_stage1_local(c_toks, start_pos + cur_off, true, x_c, pre_c, out_err)) {
                                    return false;
                                }
                            }
                            strix::ds41::Ds41PipePacket pkt_c;
                            if (!build_stage1_packet(is_last ? strix::kPipeOpFwdHop1 : strix::kPipeOpFwdSplitA,
                                                     c_toks, start_pos + cur_off, step_sp, false, true,
                                                     std::move(x_c), std::move(pre_c), pkt_c, out_err,
                                                     used_pre ? &pre_l20 : nullptr)) {
                                return false;
                            }
                            c_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_c0).count();
                            s1_sum_ms += c_ms;
                            if (!b_desc.empty()) {
                                b_desc += "+";
                                s1_desc += "+";
                            }
                            b_desc += std::to_string(clen);
                            char ms_buf[32]{};
                            if (used_pre) std::snprintf(ms_buf, sizeof(ms_buf), "%.1f(pre)", c_ms);
                            else std::snprintf(ms_buf, sizeof(ms_buf), "%.1f", c_ms);
                            s1_desc += ms_buf;

                            if (!is_last) {
                                if (!lead_client.send_split_a(pkt_c, &out_err)) {
                                    pre_c0.valid = false;
                                    return false;
                                }
                            } else {
                                if (!finish_decode_tail_with_overlap(
                                        pkt_c, start_pos, total_B, true, out_step, down_ms, overlap_c0_ms, out_err)) {
                                    return false;
                                }
                            }
                            cur_off += clen;
                        }
                        const double tot_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_step0).count();
                        const uint64_t pstep = ++s1_prof_steps;
                        if (pstep <= 5ull || (pstep % 10ull) == 0ull) {
                            std::printf("[ds41-prof] S1 L%u..%u B=%s s1=(%s)ms(%.1f) downstream=%.1fms(c0_ov=%.1f) total=%.1fms\n",
                                        layer_start, layer_end, b_desc.c_str(), s1_desc.c_str(),
                                        s1_sum_ms, down_ms, overlap_c0_ms, tot_ms);
                            std::fflush(stdout);
                        }
                        return true;
                    };

                    auto run_decode_single_step = [&](uint32_t tok,
                                                      uint32_t start_pos,
                                                      const strix::Ds41SampleParams& step_sp,
                                                      StepResult& out_step,
                                                      std::string& out_err) -> bool {
                        out_step = StepResult{};
                        const auto t_step0 = std::chrono::steady_clock::now();
                        const std::vector<uint32_t> c_toks = {tok};
                        std::vector<float> x_c, pre_c;
                        std::vector<uint8_t> pre_l20;
                        bool used_pre = false;
                        if (pre_c0.valid && pre_c0.pos == start_pos && pre_c0.tok == tok) {
                            x_c = std::move(pre_c0.x);
                            pre_c = std::move(pre_c0.pre_mix);
                            pre_l20 = std::move(pre_c0.l20_state);
                            pre_c0.valid = false;
                            used_pre = true;
                            if (has_engram) {
                                lead_client.send_prefetch_engram(seq_id, start_pos, c_toks);
                            }
                        } else {
                            if (pre_c0.valid) {
                                rollback_local_to(start_pos);
                                pre_c0.valid = false;
                            }
                            if (!run_stage1_local(c_toks, start_pos, true, x_c, pre_c, out_err)) {
                                return false;
                            }
                        }
                        const double s1_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_step0).count();
                        strix::ds41::Ds41PipePacket pkt_c;
                        if (!build_stage1_packet(strix::kPipeOpFwdHop1, c_toks, start_pos, step_sp, false, false,
                                                 std::move(x_c), std::move(pre_c), pkt_c, out_err,
                                                 used_pre ? &pre_l20 : nullptr)) {
                            return false;
                        }
                        double down_ms = 0.0;
                        double overlap_c0_ms = 0.0;
                        if (!finish_decode_tail_with_overlap(
                                pkt_c, start_pos, 1u, false, out_step, down_ms, overlap_c0_ms, out_err)) {
                            return false;
                        }
                        const double tot_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_step0).count();
                        const uint64_t pstep = ++s1_prof_steps;
                        if (pstep <= 5ull || (pstep % 10ull) == 0ull) {
                            std::printf("[ds41-prof] S1 L%u..%u B=1%s s1=%.1fms downstream=%.1fms(c0_ov=%.1f) total=%.1fms\n",
                                        layer_start, layer_end, used_pre ? "(pre)" : "",
                                        s1_ms, down_ms, overlap_c0_ms, tot_ms);
                            std::fflush(stdout);
                        }
                        return true;
                    };

                    const auto td0 = std::chrono::steady_clock::now();
                    while (static_cast<int>(gen_ids.size()) < max_tokens &&
                           next_tok != tokenizer.eos_id() &&
                           finish_reason != "stop" &&
                           client_alive) {
                        if (still_thinking && max_thinking_tokens > 0 && thinking_tokens >= max_thinking_tokens) {
                            if (pre_c0.valid) {
                                rollback_local_to(cur_pos);
                                pre_c0.valid = false;
                            }
                            still_thinking = false;
                            const uint32_t end_th = tokenizer.think_end_id();
                            gen_ids.push_back(end_th);
                            if (sse_started && client_alive) {
                                emit_sse_delta(end_th);
                            }
                            if (static_cast<int>(gen_ids.size()) >= max_tokens || !client_alive) {
                                break;
                            }
                            ++decode_steps;
                        g_diag_step.store(static_cast<uint32_t>(decode_steps), std::memory_order_relaxed);
                            StepResult force_res{};
                            const std::vector<uint32_t> close_pair = {next_tok, end_th};
                            if (!run_forward_step(close_pair, cur_pos, sp, false, false, force_res, ferr)) {
                                ok = false;
                                break;
                            }
                            cur_pos += 2u;
                            next_tok = force_res.emitted[0];
                            gen_ids.push_back(next_tok);
                            if (next_tok == tokenizer.eos_id()) {
                                finish_reason = "stop";
                            } else if (sse_started && client_alive) {
                                emit_sse_delta(next_tok);
                            } else if (!stop_seqs.empty()) {
                                const std::string piece = tokenizer.decode_token(next_tok, true);
                                full_decoded += piece;
                                size_t cut = 0u;
                                if (matches_any_stop(full_decoded, stop_seqs, cut)) finish_reason = "stop";
                            }
                            last_step = force_res;
                            continue;
                        }
                        ++decode_steps;
                        g_diag_step.store(static_cast<uint32_t>(decode_steps), std::memory_order_relaxed);
                        const int remaining = max_tokens - static_cast<int>(gen_ids.size());
                        uint32_t spec_len = 1u;
                        if (last_step.next_draft_len >= 2u && remaining >= 2) {
                            spec_len = std::min<uint32_t>(
                                last_step.next_draft_len,
                                std::min<uint32_t>(9u, static_cast<uint32_t>(remaining)));
                        }
                        const bool use_spec = (spec_len > 1u);
                        std::vector<uint32_t> step_toks;
                        if (use_spec) {
                            step_toks.assign(last_step.next_draft, last_step.next_draft + spec_len);
                        } else {
                            step_toks = {next_tok};
                        }
                        StepResult step_res{};
                        const bool step_ok = standalone_head
                            ? run_forward_step(step_toks, cur_pos, sp, false, use_spec, step_res, ferr)
                            : (use_spec
                                ? run_decode_split_step(step_toks, cur_pos, sp, step_res, ferr)
                                : run_decode_single_step(next_tok, cur_pos, sp, step_res, ferr));
                        if (!step_ok) {
                            ok = false;
                            break;
                        }
                        uint32_t kept = 0u;
                        for (uint32_t k = 0u; k < step_res.n_emitted; ++k) {
                            if (static_cast<int>(gen_ids.size()) >= max_tokens) break;
                            next_tok = step_res.emitted[k];
                            gen_ids.push_back(next_tok);
                            ++kept;
                            bool hit_think_cap = false;
                            if (still_thinking) {
                                if (next_tok == tokenizer.think_end_id()) {
                                    still_thinking = false;
                                } else {
                                    ++thinking_tokens;
                                    if (max_thinking_tokens > 0 && thinking_tokens >= max_thinking_tokens) {
                                        hit_think_cap = true;
                                    }
                                }
                            }
                            if (next_tok == tokenizer.eos_id()) {
                                finish_reason = "stop";
                                break;
                            }
                            if (sse_started) {
                                emit_sse_delta(next_tok);
                            } else if (!stop_seqs.empty()) {
                                const std::string piece = tokenizer.decode_token(next_tok, true);
                                full_decoded += piece;
                                size_t cut = 0u;
                                if (matches_any_stop(full_decoded, stop_seqs, cut)) {
                                    finish_reason = "stop";
                                    break;
                                }
                            }
                            if (finish_reason == "stop" || !client_alive || hit_think_cap) break;
                        }
                        cur_pos += kept;
                        if (kept < step_res.n_emitted) {
                            rollback_local_to(cur_pos);
                            pre_c0.valid = false;
                        }
                        last_step = step_res;
                    }
                    if (pre_c0.valid) {
                        rollback_local_to(cur_pos);
                        pre_c0.valid = false;
                    }
                    const auto td1 = std::chrono::steady_clock::now();
                    decode_ms = std::chrono::duration<double, std::milli>(td1 - td0).count();
                }

                if (sse_started && client_alive) {
                    const double tok_s = (decode_ms > 0.0 && gen_ids.size() > 1u)
                        ? (static_cast<double>(gen_ids.size() - 1u) / (decode_ms / 1000.0))
                        : (static_cast<double>(gen_ids.size()) / std::max(0.001, (prefill_ms + decode_ms) / 1000.0));
                    const double avg_acc = (decode_steps > 0 && gen_ids.size() > 1u)
                        ? (static_cast<double>(gen_ids.size() - 1u) / static_cast<double>(decode_steps))
                        : 1.0;
                    std::ostringstream fjs;
                    fjs << "{\"id\":\"ds41-" << seq_id << "\",\"object\":\""
                        << (is_chat ? "chat.completion.chunk" : "text_completion")
                        << "\",\"model\":\"deepseek-v4.1-flash-1214\",\"choices\":[{\"index\":0,"
                        << (is_chat ? "\"delta\":{}," : "\"text\":\"\",")
                        << "\"finish_reason\":\"" << finish_reason << "\"}],\"usage\":{\"prompt_tokens\":"
                        << prompt_ids.size() << ",\"cached_prompt_tokens\":" << lcp_used
                        << ",\"completion_tokens\":" << gen_ids.size()
                        << ",\"thinking_tokens\":" << thinking_tokens
                        << ",\"total_tokens\":" << (prompt_ids.size() + gen_ids.size())
                        << "},\"timings\":{\"prefill_ms\":" << prefill_ms
                        << ",\"decode_ms\":" << decode_ms << ",\"tok_per_sec\":" << tok_s
                        << ",\"decode_steps\":" << decode_steps
                        << ",\"avg_accepted_tokens\":" << avg_acc << "}}";
                    send_sse_data(cfd, fjs.str());
                    send_all(cfd, "data: [DONE]\n\n", 14u);
                }
            }

            if (!stream) {
                if (!ok) {
                    send_http_json(cfd, 500, "Internal Server Error",
                        "{\"error\":{\"message\":\"" + json_escape(ferr) + "\"}}");
                } else {
                    std::string out_raw = tokenizer.decode(gen_ids, true);
                    size_t cut = 0u;
                    if (!stop_seqs.empty() && matches_any_stop(out_raw, stop_seqs, cut)) {
                        out_raw.resize(cut);
                        finish_reason = "stop";
                    }
                    const double tok_s = (decode_ms > 0.0 && gen_ids.size() > 1u)
                        ? (static_cast<double>(gen_ids.size() - 1u) / (decode_ms / 1000.0))
                        : (static_cast<double>(gen_ids.size()) / std::max(0.001, (prefill_ms + decode_ms) / 1000.0));
                    const double avg_acc = (decode_steps > 0 && gen_ids.size() > 1u)
                        ? (static_cast<double>(gen_ids.size() - 1u) / static_cast<double>(decode_steps))
                        : 1.0;

                    std::ostringstream js;
                    js << "{\"id\":\"ds41-" << seq_id << "\",\"object\":\""
                       << (is_chat ? "chat.completion" : "text_completion")
                       << "\",\"model\":\"deepseek-v4.1-flash-1214\",\"choices\":[{\"index\":0,";
                    if (is_chat) {
                        const auto parsed = strix::ds41::Ds41Tokenizer::parse_completion(out_raw, thinking_mode);
                        if (!parsed.tool_calls.empty()) finish_reason = "tool_calls";
                        js << "\"message\":{\"role\":\"assistant\",\"content\":\"" << json_escape(parsed.content) << "\"";
                        if (!parsed.reasoning_content.empty()) {
                            js << ",\"reasoning_content\":\"" << json_escape(parsed.reasoning_content) << "\"";
                        }
                        if (!parsed.tool_calls.empty()) {
                            js << ",\"tool_calls\":[";
                            for (size_t ti = 0u; ti < parsed.tool_calls.size(); ++ti) {
                                const auto& tc = parsed.tool_calls[ti];
                                if (ti > 0u) js << ",";
                                js << "{\"id\":\"" << json_escape(tc.id) << "\",\"type\":\"function\",\"function\":{"
                                   << "\"name\":\"" << json_escape(tc.name) << "\",\"arguments\":\""
                                   << json_escape(tc.arguments_json) << "\"}}";
                            }
                            js << "]";
                        }
                        js << "},";
                    } else {
                        js << "\"text\":\"" << json_escape(out_raw) << "\",";
                    }
                    js << "\"finish_reason\":\"" << finish_reason
                       << "\"}],\"usage\":{\"prompt_tokens\":" << prompt_ids.size()
                       << ",\"cached_prompt_tokens\":" << lcp_used
                       << ",\"completion_tokens\":" << gen_ids.size()
                       << ",\"thinking_tokens\":" << thinking_tokens
                       << ",\"total_tokens\":" << (prompt_ids.size() + gen_ids.size())
                       << "},\"timings\":{\"prefill_ms\":" << prefill_ms
                       << ",\"decode_ms\":" << decode_ms
                       << ",\"tok_per_sec\":" << tok_s
                       << ",\"decode_steps\":" << decode_steps
                       << ",\"avg_accepted_tokens\":" << avg_acc << "}}";
                    send_http_json(cfd, 200, "OK", js.str());
                }
            }
        } else {
            send_http_json(cfd, 404, "Not Found", "{\"error\":\"not found\"}");
        }
        close_sock(cfd);
    }

    close_sock(srv_fd);
    if (!standalone_head) {
        lead_client.close();
        psk.clear();
    }
    return 0;
}
