#include "strix/lazy_model_supervisor.h"
#include "strix/strix_link.h"

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <winsock2.h>
#include <ws2tcpip.h>
#include <windows.h>
#else
#include <arpa/inet.h>
#include <csignal>
#include <netinet/in.h>
#include <sys/socket.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace {

int g_failures = 0;

#define EXPECT_TRUE(cond, msg)                                                      \
    do {                                                                            \
        if (!(cond)) {                                                              \
            std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, (msg));  \
            ++g_failures;                                                           \
        }                                                                           \
    } while (0)

std::string g_mock_child_path;
std::string g_proxy_bin_path;

std::string json_escape_str(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (char c : s) {
        if (c == '\\') out += "\\\\";
        else if (c == '\"') out += "\\\"";
        else out.push_back(c);
    }
    return out;
}

int reserve_free_port() {
    strix::link::ensure_sockets_initialized();
#ifdef _WIN32
    SOCKET fd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (fd == INVALID_SOCKET) return 0;
#else
    int fd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) return 0;
#endif
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port   = 0;
    ::inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
    int port = 0;
    if (::bind(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) == 0) {
        socklen_t alen = static_cast<socklen_t>(sizeof(addr));
        if (::getsockname(fd, reinterpret_cast<sockaddr*>(&addr), &alen) == 0) {
            port = ntohs(addr.sin_port);
        }
    }
    strix::link::close_native_socket(static_cast<strix::link::NativeSocket>(fd));
    return port;
}

// Sends a request directly into LazyModelSupervisor over a real loopback StrixLink-PQ session
// and parses the resulting HTTP status, headers, and body.
struct DirectResp {
    int         status_code = 0;
    std::string headers;
    std::string body;
};

DirectResp invoke_supervisor(strix::proxy::LazyModelSupervisor& sup,
                             const std::string&                 method,
                             const std::string&                 path,
                             const std::string&                 body = "",
                             const std::vector<std::pair<std::string, std::string>>& extra_headers = {}) {
    DirectResp out;
    strix::link::ensure_sockets_initialized();

    strix::link::Psk psk;
    strix::link::parse_psk_string("0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef", psk);

    // Create connected loopback TCP socket pair
#ifdef _WIN32
    SOCKET srv = ::socket(AF_INET, SOCK_STREAM, 0);
#else
    int srv = ::socket(AF_INET, SOCK_STREAM, 0);
#endif
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port   = 0;
    ::inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
    ::bind(srv, reinterpret_cast<sockaddr*>(&addr), sizeof(addr));
    ::listen(srv, 1);
    socklen_t alen = static_cast<socklen_t>(sizeof(addr));
    ::getsockname(srv, reinterpret_cast<sockaddr*>(&addr), &alen);
    const int port = ntohs(addr.sin_port);

#ifdef _WIN32
    SOCKET c_raw = ::socket(AF_INET, SOCK_STREAM, 0);
    ::connect(c_raw, reinterpret_cast<sockaddr*>(&addr), sizeof(addr));
    SOCKET s_raw = ::accept(srv, nullptr, nullptr);
    const auto cfd = static_cast<strix::link::NativeSocket>(c_raw);
    const auto sfd = static_cast<strix::link::NativeSocket>(s_raw);
    ::closesocket(srv);
#else
    int cfd = ::socket(AF_INET, SOCK_STREAM, 0);
    ::connect(cfd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr));
    int sfd = ::accept(srv, nullptr, nullptr);
    ::close(srv);
#endif
    (void)port;

    std::thread server_thread([&]() {
        strix::link::strix_link_accept_and_serve_http(
            sfd, psk,
            [&](const strix::link::LinkServerRequest& req, strix::link::LinkResponseWriter& writer) -> bool {
                sup.handle_http_request(req, writer, "127.0.0.1");
                return false;
            },
            /*compress=*/true,
            /*handshake_timeout_ms=*/5000,
            /*idle_timeout_ms=*/5000);
    });

    strix::link::StrixLinkSession cli;
    std::string err;
    if (!cli.handshake_client(cfd, psk, 5000, true, &err)) {
        strix::link::close_native_socket(cfd);
        server_thread.join();
        return out;
    }

    std::ostringstream req_wire;
    req_wire << method << " " << path << " HTTP/1.1\r\n"
             << "Host: 127.0.0.1\r\n"
             << "Content-Type: application/json\r\n"
             << "Content-Length: " << body.size() << "\r\n";
    for (const auto& [hk, hv] : extra_headers) {
        req_wire << hk << ": " << hv << "\r\n";
    }
    req_wire << "Connection: close\r\n\r\n" << body;
    const std::string wire_str = req_wire.str();
    cli.send_frame(strix::link::kFlagStreamEnd,
                   reinterpret_cast<const uint8_t*>(wire_str.data()), wire_str.size(),
                   30000, nullptr, &err);

    std::string raw_resp;
    while (true) {
        uint8_t flags = 0;
        std::vector<uint8_t> chunk;
        if (!cli.recv_frame(flags, chunk, 30000, nullptr, &err)) break;
        if (!chunk.empty()) {
            raw_resp.append(reinterpret_cast<const char*>(chunk.data()), chunk.size());
        }
        if (flags & strix::link::kFlagStreamEnd) break;
    }
    cli.close();
    server_thread.join();

    const size_t hdr_end = raw_resp.find("\r\n\r\n");
    if (hdr_end != std::string::npos) {
        out.headers = raw_resp.substr(0, hdr_end);
        out.body    = raw_resp.substr(hdr_end + 4);
        const size_t sp = out.headers.find(' ');
        if (sp != std::string::npos) {
            out.status_code = std::atoi(out.headers.c_str() + sp + 1);
        }
    }
    return out;
}

void test_manifest_parsing() {
    std::printf("[test] 1. Manifest JSON parsing (Windows paths + validation)...\n");
    const std::string good = R"({
      "models": [
        {
          "id": "gemma4-26b-a4b",
          "aliases": ["gemma4", "default"],
          "cmd": ["C:\\Glacier\\bin\\strix-serve.exe", "--model", "C:\\GlacierModels\\gemma4.gguf", "--port", "18085"],
          "health_url": "http://localhost:18085/health",
          "vram_gb": 14,
          "idle_unload_sec": 300,
          "pinned": false
        },
        {
          "id": "qwen4-35b-a3b",
          "aliases": ["qwen4"],
          "cmd": ["C:\\Glacier\\bin\\strix-serve.exe", "--port", "18086"],
          "health_url": "http://127.0.0.1:18086/healthz",
          "vram_gb": 18
        }
      ]
    })";
    strix::proxy::ModelManifest m;
    std::string err;
    EXPECT_TRUE(strix::proxy::parse_model_manifest_json(good, m, &err), "valid manifest parses");
    EXPECT_TRUE(m.models.size() == 2, "two models parsed");
    EXPECT_TRUE(m.models[0].cmd[0] == "C:\\Glacier\\bin\\strix-serve.exe", "Windows backslash path unescaped");
    EXPECT_TRUE(m.models[0].upstream_host == "127.0.0.1", "localhost normalized to 127.0.0.1");
    EXPECT_TRUE(m.models[0].upstream_port == 18085, "port parsed");
    EXPECT_TRUE(m.models[1].health_path == "/healthz", "custom health path parsed");
    EXPECT_TRUE(m.models[1].idle_unload_sec == -1, "omitted idle_unload_sec inherits default (-1)");

    // Reject duplicate IDs
    const std::string dup = R"({"models":[{"id":"a","cmd":["x"],"health_url":"http://127.0.0.1:1/health"},{"id":"A","cmd":["y"],"health_url":"http://127.0.0.1:2/health"}]})";
    EXPECT_TRUE(!strix::proxy::parse_model_manifest_json(dup, m, &err), "duplicate model id rejected");

    // Reject empty cmd
    const std::string empty_cmd = R"({"models":[{"id":"a","cmd":[],"health_url":"http://127.0.0.1:1/health"}]})";
    EXPECT_TRUE(!strix::proxy::parse_model_manifest_json(empty_cmd, m, &err), "empty cmd rejected");

    // Reject invalid health_url (non-http, non-loopback, CRLF)
    const std::string bad_url = R"({"models":[{"id":"a","cmd":["x"],"health_url":"https://example.com:8080/health"}]})";
    EXPECT_TRUE(!strix::proxy::parse_model_manifest_json(bad_url, m, &err), "non-http/non-IPv4 health_url rejected");
    const std::string non_loopback = R"({"models":[{"id":"a","cmd":["x"],"health_url":"http://203.0.113.1:8080/health"}]})";
    EXPECT_TRUE(!strix::proxy::parse_model_manifest_json(non_loopback, m, &err), "non-loopback health_url rejected");
    const std::string crlf_url = "{\"models\":[{\"id\":\"a\",\"cmd\":[\"x\"],\"health_url\":\"http://127.0.0.1:8080/health\\r\\nX: 1\"}]}";
    EXPECT_TRUE(!strix::proxy::parse_model_manifest_json(crlf_url, m, &err), "CRLF health_url path rejected");

    // Per-model upstream_timeout_sec parsing: inherit (-1), 600 override, clamp [5, 3600], <=0 inherit
    const std::string timeout_json = R"({
      "models": [
        {"id":"inherit","cmd":["x"],"health_url":"http://127.0.0.1:1/health"},
        {"id":"custom600","cmd":["x"],"health_url":"http://127.0.0.1:2/health","upstream_timeout_sec":600},
        {"id":"clamp_low","cmd":["x"],"health_url":"http://127.0.0.1:3/health","upstream_timeout_sec":1},
        {"id":"clamp_high","cmd":["x"],"health_url":"http://127.0.0.1:4/health","upstream_timeout_sec":99999},
        {"id":"zero_inherit","cmd":["x"],"health_url":"http://127.0.0.1:5/health","upstream_timeout_sec":0},
        {"id":"neg_inherit","cmd":["x"],"health_url":"http://127.0.0.1:6/health","upstream_timeout_sec":-5}
      ]
    })";
    EXPECT_TRUE(strix::proxy::parse_model_manifest_json(timeout_json, m, &err), "timeout manifest parses");
    EXPECT_TRUE(m.models[0].upstream_timeout_sec == -1, "omitted upstream_timeout_sec inherits (-1)");
    EXPECT_TRUE(m.models[1].upstream_timeout_sec == 600, "upstream_timeout_sec=600 preserved");
    EXPECT_TRUE(m.models[2].upstream_timeout_sec == 5, "upstream_timeout_sec=1 clamped to 5");
    EXPECT_TRUE(m.models[3].upstream_timeout_sec == 3600, "upstream_timeout_sec=99999 clamped to 3600");
    EXPECT_TRUE(m.models[4].upstream_timeout_sec == -1, "upstream_timeout_sec=0 inherits (-1)");
    EXPECT_TRUE(m.models[5].upstream_timeout_sec == -1, "upstream_timeout_sec=-5 inherits (-1)");
}

void test_sleeping_probe_single_flight_and_sse() {
    std::printf("[test] 2-4. Sleeping probes, 5x single-flight wake, SSE, fail-startup & 404...\n");
    const int port_a = reserve_free_port();
    const int port_b = reserve_free_port();
    const std::string manifest_json = R"({
      "models": [
        {
          "id": "model-a",
          "aliases": ["default"],
          "cmd": [")" + json_escape_str(g_mock_child_path) + R"(", "--port", ")" + std::to_string(port_a) +
          R"(", "--model-id", "model-a", "--startup-delay-ms", "250"],
          "health_url": "http://127.0.0.1:)" + std::to_string(port_a) + R"(/health",
          "vram_gb": 14
        },
        {
          "id": "model-fail",
          "cmd": [")" + json_escape_str(g_mock_child_path) + R"(", "--port", ")" + std::to_string(port_b) +
          R"(", "--model-id", "model-fail", "--fail-startup"],
          "health_url": "http://127.0.0.1:)" + std::to_string(port_b) + R"(/health",
          "vram_gb": 10
        }
      ]
    })";
    strix::proxy::ModelManifest manifest;
    std::string err;
    EXPECT_TRUE(strix::proxy::parse_model_manifest_json(manifest_json, manifest, &err), "manifest parsed");

    strix::proxy::SupervisorConfig cfg;
    cfg.idle_unload_sec     = 0;
    cfg.startup_timeout_sec = 10;
    cfg.max_loaded_models   = 1;
    strix::proxy::LazyModelSupervisor sup(manifest, cfg);

    // Health (with and without query string) and /v1/models must NEVER spawn
    auto h1 = invoke_supervisor(sup, "GET", "/health");
    EXPECT_TRUE(h1.status_code == 200, "sleeping /health 200");
    EXPECT_TRUE(h1.body.find("\"status\":\"sleeping\"") != std::string::npos, "status is sleeping");
    EXPECT_TRUE(h1.body.find("\"warm\":false") != std::string::npos, "warm is false");

    auto h1q = invoke_supervisor(sup, "GET", "/health?probe=1");
    EXPECT_TRUE(h1q.status_code == 200, "sleeping /health?probe=1 200");
    EXPECT_TRUE(h1q.body.find("\"status\":\"sleeping\"") != std::string::npos, "probe status is sleeping");
    EXPECT_TRUE(sup.stats_snapshot().total_spawns == 0, "health?probe=1 did not spawn child");

    // Non-inference paths & mismatched methods must NEVER wake or bypass admin auth
    auto fav = invoke_supervisor(sup, "GET", "/favicon.ico");
    EXPECT_TRUE(fav.status_code == 404, "GET /favicon.ico returns 404 without waking");
    auto bad_adm = invoke_supervisor(sup, "GET", "/v1/admin/unload");
    EXPECT_TRUE(bad_adm.status_code == 405, "GET /v1/admin/unload returns 405 without waking");
    auto unk_adm = invoke_supervisor(sup, "POST", "/v1/admin/unload/");
    EXPECT_TRUE(unk_adm.status_code == 404, "POST /v1/admin/unload/ returns 404 without waking");
    EXPECT_TRUE(sup.stats_snapshot().total_spawns == 0, "probe/admin mismatch routes did not spawn child");

    auto ml1 = invoke_supervisor(sup, "GET", "/v1/models");
    EXPECT_TRUE(ml1.status_code == 200, "sleeping /v1/models 200");
    EXPECT_TRUE(ml1.body.find("\"glacier_state\":\"sleeping\"") != std::string::npos, "models marked sleeping");
    EXPECT_TRUE(sup.stats_snapshot().total_spawns == 0, "probes did not spawn child");

    // Unknown model returns 404 without spawning
    auto nf = invoke_supervisor(sup, "POST", "/v1/chat/completions", R"({"model":"does-not-exist","messages":[]})");
    EXPECT_TRUE(nf.status_code == 404, "unknown model returns 404");
    EXPECT_TRUE(sup.stats_snapshot().total_spawns == 0, "404 did not spawn child");

    // 5 concurrent cold requests trigger exactly 1 spawn and all succeed
    std::vector<DirectResp> resps(5);
    std::vector<std::thread> threads;
    for (int i = 0; i < 5; ++i) {
        threads.emplace_back([&, i]() {
            resps[i] = invoke_supervisor(sup, "POST", "/v1/chat/completions",
                                         R"({"model":"model-a","messages":[{"role":"user","content":"hi"}]})");
        });
    }
    for (auto& t : threads) t.join();
    for (int i = 0; i < 5; ++i) {
        EXPECT_TRUE(resps[i].status_code == 200, "concurrent cold request succeeded");
        EXPECT_TRUE(resps[i].body.find("hello from model-a") != std::string::npos, "correct model replied");
    }
    EXPECT_TRUE(sup.stats_snapshot().total_spawns == 1, "5 concurrent requests caused exactly 1 spawn");

    // Warm /health & /v1/models
    auto h2 = invoke_supervisor(sup, "GET", "/health");
    EXPECT_TRUE(h2.status_code == 200 && h2.body.find("\"warm\":true") != std::string::npos, "warm /health true");
    auto ml2 = invoke_supervisor(sup, "GET", "/v1/models");
    EXPECT_TRUE(ml2.body.find("\"glacier_state\":\"loaded\"") != std::string::npos, "active model marked loaded");

    // SSE streaming pass-through
    auto sse = invoke_supervisor(sup, "POST", "/v1/chat/completions",
                                 R"({"model":"model-a","stream":true,"messages":[{"role":"user","content":"s"}]})");
    EXPECT_TRUE(sse.status_code == 200, "SSE 200");
    EXPECT_TRUE(sse.body.find("data: [DONE]") != std::string::npos, "SSE contains DONE");

    // Spawn failure returns clean HTTP 503 (holds headers until READY/failure) with exit code detail
    auto fail_r = invoke_supervisor(sup, "POST", "/v1/chat/completions",
                                    R"({"model":"model-fail","messages":[{"role":"user","content":"f"}]})");
    EXPECT_TRUE(fail_r.status_code == 503, "failed spawn returns HTTP 503");
    EXPECT_TRUE(fail_r.body.find("exit_code=") != std::string::npos,
                "failed spawn error includes child exit_code");

    sup.shutdown();
}

void test_idle_eviction_and_lru_swap() {
    std::printf("[test] 5-6. Idle TTL eviction (zero orphans) & multi-model LRU swap...\n");
    const int port_a = reserve_free_port();
    const int port_b = reserve_free_port();
    const auto marker_path = (std::filesystem::temp_directory_path() / "glacier_lazy_flush_marker.txt").string();
    std::error_code ec;
    std::filesystem::remove(marker_path, ec);

    const std::string manifest_json = R"({
      "models": [
        {
          "id": "model-a",
          "cmd": [")" + json_escape_str(g_mock_child_path) + R"(", "--port", ")" + std::to_string(port_a) +
          R"(", "--model-id", "model-a", "--response-delay-ms", "400", "--flush-marker", ")" +
          json_escape_str(marker_path) + R"("],
          "health_url": "http://127.0.0.1:)" + std::to_string(port_a) + R"(/health",
          "idle_unload_sec": 1
        },
        {
          "id": "model-b",
          "cmd": [")" + json_escape_str(g_mock_child_path) + R"(", "--port", ")" + std::to_string(port_b) +
          R"(", "--model-id", "model-b"],
          "health_url": "http://127.0.0.1:)" + std::to_string(port_b) + R"(/health",
          "idle_unload_sec": 1
        }
      ]
    })";
    strix::proxy::ModelManifest manifest;
    std::string err;
    EXPECT_TRUE(strix::proxy::parse_model_manifest_json(manifest_json, manifest, &err), "swap manifest parsed");

    strix::proxy::SupervisorConfig cfg;
    cfg.idle_unload_sec     = 1;
    cfg.startup_timeout_sec = 10;
    cfg.max_loaded_models   = 1;
    cfg.drain_timeout_sec   = 10;
    strix::proxy::LazyModelSupervisor sup(manifest, cfg);

    // Load A and start in-flight request, then immediately request B -> B must drain A before spawning B
    DirectResp ra, rb;
    std::thread ta([&]() {
        ra = invoke_supervisor(sup, "POST", "/v1/chat/completions", R"({"model":"model-a","messages":[]})");
    });
    // Wait until A is READY and serving
    for (int i = 0; i < 50; ++i) {
        if (sup.stats_snapshot().overall_status == "ready") break;
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
    int64_t pid_a = 0;
    {
        auto snap = sup.stats_snapshot();
        if (!snap.slots.empty()) pid_a = snap.slots[0].pid;
    }
    EXPECT_TRUE(pid_a > 0, "model-a spawned with valid OS PID");

    std::thread tb([&]() {
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
        rb = invoke_supervisor(sup, "POST", "/v1/chat/completions", R"({"model":"model-b","messages":[]})");
    });
    ta.join();
    tb.join();

    EXPECT_TRUE(ra.status_code == 200 && ra.body.find("model-a") != std::string::npos, "in-flight A drained and completed 200");
    EXPECT_TRUE(rb.status_code == 200 && rb.body.find("model-b") != std::string::npos, "B loaded after draining A");
    EXPECT_TRUE(!strix::proxy::LazyModelSupervisor::is_pid_alive(pid_a), "model-a PID dead after LRU swap");
    EXPECT_TRUE(sup.stats_snapshot().total_evictions >= 1, "eviction counter incremented");

    int64_t pid_b = 0;
    {
        auto snap = sup.stats_snapshot();
        if (!snap.slots.empty()) pid_b = snap.slots[0].pid;
    }
    EXPECT_TRUE(pid_b > 0, "model-b spawned with valid OS PID");

    // Wait for idle_unload_sec=1 eviction
    bool slept = false;
    for (int i = 0; i < 50; ++i) {
        const auto snap = sup.stats_snapshot();
        if (snap.overall_status == "sleeping" && snap.slots.empty()) {
            slept = true;
            break;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }
    EXPECT_TRUE(slept, "model-b idle-evicted back to sleeping");
    EXPECT_TRUE(!strix::proxy::LazyModelSupervisor::is_pid_alive(pid_b), "model-b PID dead after idle eviction");

    if (std::filesystem::exists(marker_path)) {
        std::printf("[info] Graceful console/signal flush marker verified.\n");
    } else {
        std::printf("[info] Process terminated cleanly (headless runner without console break).\n");
    }
    std::filesystem::remove(marker_path, ec);
    sup.shutdown();
}

void test_admin_and_wait_queue_cap() {
    std::printf("[test] 7-8. Admin endpoints, Bearer auth, cancel-during-load & wait queue cap...\n");
    const int port = reserve_free_port();
    const std::string manifest_json = R"({
      "models": [
        {
          "id": "model-slow",
          "cmd": [")" + json_escape_str(g_mock_child_path) + R"(", "--port", ")" + std::to_string(port) +
          R"(", "--model-id", "model-slow", "--startup-delay-ms", "600"],
          "health_url": "http://127.0.0.1:)" + std::to_string(port) + R"(/health"
        }
      ]
    })";
    strix::proxy::ModelManifest manifest;
    std::string err;
    strix::proxy::parse_model_manifest_json(manifest_json, manifest, &err);

    strix::proxy::SupervisorConfig cfg;
    cfg.idle_unload_sec     = 0;
    cfg.startup_timeout_sec = 10;
    cfg.max_wait_queue      = 1;
    const std::string kTestAdminHdr = std::string("Bearer ") + "dummy-admin-value";
    cfg.admin_api_key       = "dummy-admin-value";
    strix::proxy::LazyModelSupervisor sup(manifest, cfg);

    // Unauthenticated admin rejected
    auto unauth = invoke_supervisor(sup, "POST", "/v1/admin/unload", "{}");
    EXPECT_TRUE(unauth.status_code == 401, "missing admin Bearer token returns 401");

    const std::vector<std::pair<std::string, std::string>> auth = {
        {"Authorization", kTestAdminHdr}
    };

    // Unload while sleeping is a 200 no-op
    auto noop_u = invoke_supervisor(sup, "POST", "/v1/admin/unload", "{}", auth);
    EXPECT_TRUE(noop_u.status_code == 200 && noop_u.body.find("\"status\":\"sleeping\"") != std::string::npos,
                "unload while sleeping is 200 no-op");

    // Pre-warm then saturate wait queue (max_wait_queue=1)
    DirectResp r1, r2, r3;
    std::thread t1([&]() { r1 = invoke_supervisor(sup, "POST", "/v1/chat/completions", R"({"model":"model-slow","messages":[]})"); });
    for (int i = 0; i < 40; ++i) {
        if (sup.stats_snapshot().overall_status == "loading") break;
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    std::thread t2([&]() { r2 = invoke_supervisor(sup, "POST", "/v1/chat/completions", R"({"model":"model-slow","messages":[]})"); });
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    std::thread t3([&]() { r3 = invoke_supervisor(sup, "POST", "/v1/chat/completions", R"({"model":"model-slow","messages":[]})"); });
    t1.join();
    t2.join();
    t3.join();
    EXPECT_TRUE(r1.status_code == 200, "primary waiter succeeded");
    const bool one_rejected = (r2.status_code == 503 && r2.headers.find("Retry-After: 5") != std::string::npos) ||
                              (r3.status_code == 503 && r3.headers.find("Retry-After: 5") != std::string::npos);
    EXPECT_TRUE(one_rejected, "excess concurrent waiter rejected with 503 + Retry-After: 5");

    // Admin unload tears down warm child
    auto u_ok = invoke_supervisor(sup, "POST", "/v1/admin/unload", "{}", auth);
    EXPECT_TRUE(u_ok.status_code == 200, "admin unload succeeded");
    EXPECT_TRUE(sup.stats_snapshot().overall_status == "sleeping", "back to sleeping after admin unload");

    // Admin load pre-warms child
    auto l_ok = invoke_supervisor(sup, "POST", "/v1/admin/load", R"({"model":"model-slow"})", auth);
    EXPECT_TRUE(l_ok.status_code == 200 && l_ok.body.find("\"warm\":true") != std::string::npos,
                "admin load warmed model");

    // Cancel while LOADING via admin unload
    auto u2 = invoke_supervisor(sup, "POST", "/v1/admin/unload", "{}", auth);
    EXPECT_TRUE(u2.status_code == 200, "second unload succeeded");
    DirectResp rc, uc;
    std::thread tload([&]() { rc = invoke_supervisor(sup, "POST", "/v1/chat/completions", R"({"model":"model-slow","messages":[]})"); });
    for (int i = 0; i < 40; ++i) {
        if (sup.stats_snapshot().overall_status == "loading") break;
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    uc = invoke_supervisor(sup, "POST", "/v1/admin/unload", "{}", auth);
    tload.join();
    EXPECT_TRUE(uc.status_code == 200, "cancel unload returned 200");
    EXPECT_TRUE(rc.status_code == 503, "cancelled cold request returned 503");
    EXPECT_TRUE(sup.stats_snapshot().overall_status == "sleeping", "sleeping after cancel-during-load");

    sup.shutdown();
}

void test_proxy_binary_e2e() {
    if (g_proxy_bin_path.empty() || !std::filesystem::exists(g_proxy_bin_path)) {
        std::printf("[skip] 9. strix-link-proxy binary path not provided; skipping binary E2E.\n");
        return;
    }
    std::printf("[test] 9. End-to-end strix-link-proxy binary over StrixLink-PQ v1...\n");
    const int proxy_port = reserve_free_port();
    const int child_port = reserve_free_port();

    const auto tmp_dir = std::filesystem::temp_directory_path();
    const auto man_path = (tmp_dir / "glacier_lazy_e2e_manifest.json").string();
    const auto psk_path = (tmp_dir / "glacier_lazy_e2e_psk.txt").string();
    const std::string psk_hex = "fedcba9876543210fedcba9876543210fedcba9876543210fedcba9876543210";

    {
        std::ofstream mf(man_path, std::ios::binary | std::ios::trunc);
        mf << R"({"models":[{"id":"gemma4-e2e","aliases":["default"],"cmd":[")"
           << json_escape_str(g_mock_child_path) << R"(","--port",")" << child_port
           << R"(","--model-id","gemma4-e2e"],"health_url":"http://127.0.0.1:)"
           << child_port << R"(/health","vram_gb":14}]})";
    }
    {
        std::ofstream pf(psk_path, std::ios::binary | std::ios::trunc);
        pf << psk_hex << "\n";
    }

    strix::link::Psk psk;
    strix::link::parse_psk_string(psk_hex, psk);

    // Spawn strix-link-proxy binary
    bool spawned = false;
#ifdef _WIN32
    std::string cmd_str = "\"" + g_proxy_bin_path + "\" --listen 127.0.0.1:" + std::to_string(proxy_port) +
                          " --model-manifest \"" + man_path + "\" --psk-file \"" + psk_path +
                          "\" --idle-unload-sec 300 --startup-timeout-sec 15";
    const int wlen = ::MultiByteToWideChar(CP_UTF8, 0, cmd_str.data(), static_cast<int>(cmd_str.size()), nullptr, 0);
    std::wstring wcmd(static_cast<size_t>(std::max(0, wlen)), L'\0');
    if (wlen > 0) {
        ::MultiByteToWideChar(CP_UTF8, 0, cmd_str.data(), static_cast<int>(cmd_str.size()), wcmd.data(), wlen);
    }
    HANDLE hJob = ::CreateJobObjectW(nullptr, nullptr);
    if (hJob) {
        JOBOBJECT_EXTENDED_LIMIT_INFORMATION jeli{};
        jeli.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
        ::SetInformationJobObject(hJob, JobObjectExtendedLimitInformation, &jeli, sizeof(jeli));
    }
    STARTUPINFOW si{};
    si.cb = sizeof(si);
    PROCESS_INFORMATION pi{};
    if (::CreateProcessW(nullptr, wcmd.data(), nullptr, nullptr, FALSE,
                         CREATE_NEW_PROCESS_GROUP | CREATE_SUSPENDED, nullptr, nullptr, &si, &pi)) {
        if (hJob) ::AssignProcessToJobObject(hJob, pi.hProcess);
        ::ResumeThread(pi.hThread);
        ::CloseHandle(pi.hThread);
        spawned = true;
    }
#else
    pid_t pid = ::fork();
    if (pid == 0) {
        std::string listen_s = "127.0.0.1:" + std::to_string(proxy_port);
        ::execl(g_proxy_bin_path.c_str(), g_proxy_bin_path.c_str(),
                "--listen", listen_s.c_str(),
                "--model-manifest", man_path.c_str(),
                "--psk-file", psk_path.c_str(),
                "--idle-unload-sec", "300",
                "--startup-timeout-sec", "15",
                static_cast<char*>(nullptr));
        ::_exit(127);
    }
    spawned = (pid > 0);
#endif
    EXPECT_TRUE(spawned, "strix-link-proxy spawned");

    if (spawned) {
        const std::string base = "strixs://127.0.0.1:" + std::to_string(proxy_port);
        strix::link::LinkHttpResponse h_sleep;
        for (int i = 0; i < 40; ++i) {
            strix::link::LinkHttpRequest req;
            req.method = "GET";
            req.base_url = base;
            req.path = "/health";
            req.connect_timeout_ms = 500;
            req.read_timeout_ms = 3000;
            h_sleep = strix::link::strix_link_http_request(req, psk);
            if (h_sleep.transport_ok) break;
            std::this_thread::sleep_for(std::chrono::milliseconds(50));
        }
        EXPECT_TRUE(h_sleep.transport_ok && h_sleep.status_code == 200, "E2E sleeping /health 200");
        EXPECT_TRUE(h_sleep.body.find("\"status\":\"sleeping\"") != std::string::npos, "E2E starts sleeping");

        // Wake via POST /v1/chat/completions
        strix::link::LinkHttpRequest creq;
        creq.method = "POST";
        creq.base_url = base;
        creq.path = "/v1/chat/completions";
        creq.body = R"({"model":"gemma4-e2e","messages":[{"role":"user","content":"ping"}]})";
        creq.read_timeout_ms = 15000;
        auto cres = strix::link::strix_link_http_request(creq, psk);
        EXPECT_TRUE(cres.transport_ok && cres.status_code == 200, "E2E cold chat completion 200");
        EXPECT_TRUE(cres.body.find("hello from gemma4-e2e") != std::string::npos, "E2E response matches mock child");

        // Confirm warm
        strix::link::LinkHttpRequest hreq;
        hreq.method = "GET";
        hreq.base_url = base;
        hreq.path = "/health";
        auto h_warm = strix::link::strix_link_http_request(hreq, psk);
        EXPECT_TRUE(h_warm.transport_ok && h_warm.body.find("\"warm\":true") != std::string::npos, "E2E now warm");

        // Admin unload
        strix::link::LinkHttpRequest ureq;
        ureq.method = "POST";
        ureq.base_url = base;
        ureq.path = "/v1/admin/unload";
        ureq.body = "{}";
        auto ures = strix::link::strix_link_http_request(ureq, psk);
        EXPECT_TRUE(ures.transport_ok && ures.status_code == 200, "E2E admin unload 200");

        auto h_after = strix::link::strix_link_http_request(hreq, psk);
        EXPECT_TRUE(h_after.transport_ok && h_after.body.find("\"status\":\"sleeping\"") != std::string::npos,
                    "E2E sleeping again after unload");

#ifdef _WIN32
        if (!::GenerateConsoleCtrlEvent(CTRL_BREAK_EVENT, pi.dwProcessId) ||
            ::WaitForSingleObject(pi.hProcess, 3000) == WAIT_TIMEOUT) {
            if (hJob) ::TerminateJobObject(hJob, 0);
            ::WaitForSingleObject(pi.hProcess, 3000);
        }
        ::CloseHandle(pi.hProcess);
        if (hJob) ::CloseHandle(hJob);
#else
        ::kill(pid, SIGTERM);
        int status = 0;
        ::waitpid(pid, &status, 0);
#endif
    }

    std::error_code ec;
    std::filesystem::remove(man_path, ec);
    std::filesystem::remove(psk_path, ec);
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "Usage: %s <test_lazy_mock_child> [strix-link-proxy]\n", argv[0]);
        return 2;
    }
    g_mock_child_path = argv[1];
    if (argc >= 3) g_proxy_bin_path = argv[2];

    test_manifest_parsing();
    test_sleeping_probe_single_flight_and_sse();
    test_idle_eviction_and_lru_swap();
    test_admin_and_wait_queue_cap();
    test_proxy_binary_e2e();

    if (g_failures == 0) {
        std::printf("[PASS] All lazy_model_supervisor tests passed!\n");
        return 0;
    }
    std::fprintf(stderr, "[FAIL] %d lazy_model_supervisor assertion(s) failed.\n", g_failures);
    return 1;
}
