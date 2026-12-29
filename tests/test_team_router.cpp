#include "strix/team_router.h"
#include "strix/strix_api.h"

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
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>
#endif

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace {

#ifdef _WIN32
using SockFd = SOCKET;
constexpr SockFd kBadSock = INVALID_SOCKET;
inline void close_fd(SockFd s) { if (s != INVALID_SOCKET) ::closesocket(s); }
#else
using SockFd = int;
constexpr SockFd kBadSock = -1;
inline void close_fd(SockFd s) { if (s >= 0) ::close(s); }
#endif

int g_failures = 0;

#define EXPECT_TRUE(cond, msg)                                                              \
    do {                                                                                    \
        if (!(cond)) {                                                                      \
            std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, (msg));          \
            ++g_failures;                                                                   \
        }                                                                                   \
    } while (0)

void send_bytes(SockFd fd, const std::string& s) {
    size_t sent = 0;
    while (sent < s.size()) {
#ifdef _WIN32
        int n = ::send(fd, s.data() + sent, static_cast<int>(s.size() - sent), 0);
#else
        ssize_t n = ::send(fd, s.data() + sent, s.size() - sent, MSG_NOSIGNAL);
#endif
        if (n <= 0) break;
        sent += static_cast<size_t>(n);
    }
}

// Tiny cross-platform loopback mock HTTP server on an ephemeral OS-chosen port
class MockHttpServer {
public:
    using Handler = std::function<void(SockFd cfd, const std::string& raw_req)>;

    explicit MockHttpServer(Handler h) : handler_(std::move(h)) {}
    ~MockHttpServer() { stop(); }

    bool start() {
        if (!strix::team::ensure_sockets_initialized()) return false;
        listen_fd_ = ::socket(AF_INET, SOCK_STREAM, 0);
        if (listen_fd_ == kBadSock) return false;
        int opt = 1;
        ::setsockopt(listen_fd_, SOL_SOCKET, SO_REUSEADDR, reinterpret_cast<const char*>(&opt), sizeof(opt));

        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_port   = 0; // ephemeral port
        ::inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
        if (::bind(listen_fd_, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0 ||
            ::listen(listen_fd_, 16) != 0) {
            close_fd(listen_fd_);
            listen_fd_ = kBadSock;
            return false;
        }
        socklen_t alen = static_cast<socklen_t>(sizeof(addr));
        if (::getsockname(listen_fd_, reinterpret_cast<sockaddr*>(&addr), &alen) != 0) {
            close_fd(listen_fd_);
            listen_fd_ = kBadSock;
            return false;
        }
        port_ = ntohs(addr.sin_port);
        running_ = true;
        accept_thread_ = std::thread([this]() { serve_loop(); });
        return true;
    }

    void stop() {
        running_ = false;
        if (accept_thread_.joinable()) accept_thread_.join();
        if (listen_fd_ != kBadSock) {
            close_fd(listen_fd_);
            listen_fd_ = kBadSock;
        }
        for (auto& t : workers_) {
            if (t.joinable()) t.join();
        }
        workers_.clear();
    }

    int port() const { return port_; }
    std::string base_url() const { return "http://127.0.0.1:" + std::to_string(port_); }

private:
    void serve_loop() {
        while (running_) {
#ifdef _WIN32
            WSAPOLLFD pfd{};
            pfd.fd     = listen_fd_;
            pfd.events = POLLRDNORM;
            int pr = ::WSAPoll(&pfd, 1, 30);
#else
            struct pollfd pfd{};
            pfd.fd     = listen_fd_;
            pfd.events = POLLIN;
            int pr = ::poll(&pfd, 1, 30);
#endif
            if (pr <= 0) continue;
            SockFd cfd = ::accept(listen_fd_, nullptr, nullptr);
            if (cfd == kBadSock) continue;
            workers_.emplace_back([this, cfd]() {
                std::string raw;
                char buf[8192];
                size_t hdr_end = std::string::npos;
                size_t content_len = 0;
                while (true) {
#ifdef _WIN32
                    int n = ::recv(cfd, buf, sizeof(buf), 0);
#else
                    ssize_t n = ::recv(cfd, buf, sizeof(buf), 0);
#endif
                    if (n <= 0) break;
                    raw.append(buf, static_cast<size_t>(n));
                    if (hdr_end == std::string::npos) {
                        hdr_end = raw.find("\r\n\r\n");
                        if (hdr_end != std::string::npos) {
                            std::string hdr = raw.substr(0, hdr_end);
                            size_t cl = hdr.find("Content-Length:");
                            if (cl == std::string::npos) cl = hdr.find("content-length:");
                            if (cl != std::string::npos) {
                                content_len = static_cast<size_t>(std::strtoull(hdr.c_str() + cl + 15, nullptr, 10));
                            }
                        }
                    }
                    if (hdr_end != std::string::npos && raw.size() >= hdr_end + 4 + content_len) {
                        break;
                    }
                }
                handler_(cfd, raw);
                close_fd(cfd);
            });
        }
    }

    Handler                  handler_;
    SockFd                   listen_fd_ = kBadSock;
    int                      port_      = 0;
    std::atomic<bool>        running_{false};
    std::thread              accept_thread_;
    std::vector<std::thread> workers_;
};

int reserve_closed_port() {
    strix::team::ensure_sockets_initialized();
    SockFd fd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (fd == kBadSock) return 59999;
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port   = 0;
    ::inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
    if (::bind(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
        close_fd(fd);
        return 59999;
    }
    socklen_t alen = static_cast<socklen_t>(sizeof(addr));
    ::getsockname(fd, reinterpret_cast<sockaddr*>(&addr), &alen);
    int port = ntohs(addr.sin_port);
    close_fd(fd);
    return port;
}

void test_config_parsing_and_json_helpers() {
    std::printf("[test] 1. JSON config parsing, validation & model rewrite...\n");
    const std::string cfg_json = R"({
        "team_name": "alpha-swarm",
        "default_strategy": "least_busy",
        "unhealthy_cooldown_sec": 15,
        "members": [
            {
                "id": "lead",
                "role": "lead",
                "aliases": ["architect", "strix-200"],
                "backend": "local",
                "model": "qwen4-35b-a3b",
                "description": "Local primary",
                "max_concurrency": 1,
                "timeout_sec": 120,
                "priority": 1,
                "enabled": true
            },
            {
                "id": "beast-108",
                "role": "worker",
                "aliases": ["fast", "beast"],
                "backend": "http",
                "base_url": "http://192.0.2.108:8085/",
                "model": "qwen3-coder-30b",
                "max_concurrency": 2,
                "timeout_sec": 90,
                "priority": 2
            }
        ]
    })";

    strix::team::TeamConfig cfg;
    std::string err;
    EXPECT_TRUE(strix::team::parse_team_config_json(cfg_json, cfg, &err), "valid config parses cleanly");
    EXPECT_TRUE(cfg.team_name == "alpha-swarm", "team_name parsed");
    EXPECT_TRUE(cfg.default_strategy == strix::team::RoutingStrategy::LeastBusy, "strategy parsed");
    EXPECT_TRUE(cfg.members.size() == 2, "2 members parsed");
    EXPECT_TRUE(cfg.members[0].aliases.size() == 2 && cfg.members[0].aliases[0] == "architect", "aliases parsed");
    EXPECT_TRUE(cfg.members[1].max_concurrency == 2 && cfg.members[1].priority == 2, "numeric fields parsed");

    // Duplicate ID must fail
    const std::string dup_json = R"({"members":[{"id":"a","backend":"local"},{"id":"A","backend":"local"}]})";
    EXPECT_TRUE(!strix::team::parse_team_config_json(dup_json, cfg, &err), "duplicate member id rejected");

    // Invalid base_url for http backend must fail
    const std::string bad_url = R"({"members":[{"id":"x","backend":"http","base_url":"ftp://1.2.3.4"}]})";
    EXPECT_TRUE(!strix::team::parse_team_config_json(bad_url, cfg, &err), "non-http base_url rejected");

    // Model rewrite must ONLY rewrite top-level "model", not nested strings/keys
    const std::string req_body = R"({"messages":[{"role":"user","content":"use \"model\":\"keep\""}],"model":"team","max_tokens":32})";
    const std::string rewritten = strix::team::rewrite_json_model_field(req_body, "qwen3-coder-30b");
    EXPECT_TRUE(strix::team::get_json_str(rewritten, "model") == "qwen3-coder-30b", "top-level model rewritten");
    EXPECT_TRUE(rewritten.find("\\\"model\\\":\\\"keep\\\"") != std::string::npos, "nested content untouched");

    // Model insertion when absent
    const std::string no_model = R"({"messages":[{"role":"user","content":"hi"}]})";
    const std::string inserted = strix::team::rewrite_json_model_field(no_model, "qwen4-35b-a3b");
    EXPECT_TRUE(strix::team::get_json_str(inserted, "model") == "qwen4-35b-a3b", "missing model inserted");

    // Affinity key precedence: X-Agent-Id > user > system prompt hash
    const std::string body_sys = R"({"messages":[{"role":"system","content":"You are a Rust coder."},{"role":"user","content":"hi"}]})";
    const std::string body_usr = R"({"user":"u-42","messages":[{"role":"system","content":"You are a Rust coder."}]})";
    EXPECT_TRUE(strix::team::extract_affinity_key("agent-9", body_usr) == "hdr:agent-9", "X-Agent-Id takes priority");
    EXPECT_TRUE(strix::team::extract_affinity_key("", body_usr) == "usr:u-42", "JSON user takes 2nd priority");
    const std::string sys_key1 = strix::team::extract_affinity_key("", body_sys);
    const std::string sys_key2 = strix::team::extract_affinity_key("", body_sys);
    EXPECT_TRUE(sys_key1.rfind("sys:", 0) == 0 && sys_key1 == sys_key2, "deterministic system prompt affinity hash");
}

void test_routing_sticky_and_failover() {
    std::printf("[test] 2. Direct/role/alias/pool/sticky routing & unhealthy failover...\n");
    const std::string cfg_json = R"({
        "team_name": "route-test",
        "default_strategy": "least_busy",
        "unhealthy_cooldown_sec": 15,
        "members": [
            {"id":"lead","role":"lead","aliases":["architect"],"backend":"local","model":"qwen4","max_concurrency":1,"priority":1},
            {"id":"beast-108","role":"worker","aliases":["fast","beast"],"backend":"http","base_url":"http://127.0.0.1:9901","model":"qwen3","max_concurrency":1,"priority":2},
            {"id":"worker-101","role":"worker","aliases":["standby"],"backend":"http","base_url":"http://127.0.0.1:9902","model":"qwen4","max_concurrency":1,"priority":3}
        ]
    })";

    strix::team::TeamRouter router;
    std::string err;
    EXPECT_TRUE(router.load_from_json(cfg_json, &err), "router loaded");

    // Direct ID & prefixed IDs
    {
        auto l1 = router.acquire_route("beast-108");
        EXPECT_TRUE(l1.valid() && l1.member().id == "beast-108" && !l1.decision().allow_failover, "direct id match");
        auto l2 = router.acquire_route("team/lead");
        EXPECT_TRUE(l2.valid() && l2.member().id == "lead", "team/<id> match");
        auto l3 = router.acquire_route("swarm/worker-101");
        EXPECT_TRUE(l3.valid() && l3.member().id == "worker-101", "swarm/<id> match");
    }

    // Alias routing
    {
        auto la = router.acquire_route("fast");
        EXPECT_TRUE(la.valid() && la.member().id == "beast-108" && la.decision().matched_by == "alias", "alias match");
    }

    // Pool least_busy concurrent spread: 1st gets lead (prio 1), 2nd gets beast-108 (prio 2), 3rd gets worker-101 (prio 3)
    {
        auto p1 = router.acquire_route("team");
        auto p2 = router.acquire_route("swarm");
        auto p3 = router.acquire_route("auto");
        EXPECT_TRUE(p1.valid() && p1.member().id == "lead", "pool #1 picks highest-priority idle lead");
        EXPECT_TRUE(p2.valid() && p2.member().id == "beast-108", "pool #2 spills to idle beast-108");
        EXPECT_TRUE(p3.valid() && p3.member().id == "worker-101", "pool #3 spills to idle worker-101");
        p1.finish(true, 10.0);
        p2.finish(true, 12.0);
        p3.finish(true, 15.0);
    }

    // Sticky affinity: complete a request for "hdr:coder-1" on beast-108, then verify auto routes back to beast-108 while idle!
    {
        auto s1 = router.acquire_route("beast-108", "hdr:coder-1");
        EXPECT_TRUE(s1.valid() && s1.member().id == "beast-108", "seed sticky affinity");
        s1.finish(true, 20.0);

        auto s2 = router.acquire_route("auto", "hdr:coder-1");
        EXPECT_TRUE(s2.valid() && s2.member().id == "beast-108" && s2.decision().matched_by == "sticky",
                    "sticky affinity reuses beast-108 when healthy & idle");

        // While beast-108 is busy (in_flight == max_concurrency), a 2nd concurrent call from same affinity spills to lead!
        auto s3 = router.acquire_route("auto", "hdr:coder-1");
        EXPECT_TRUE(s3.valid() && s3.member().id == "lead", "busy sticky member spills to idle lead");
        s2.finish(true, 15.0);
        s3.finish(true, 15.0);
    }

    // Role routing + unhealthy failover: mark beast-108 unhealthy -> role "worker" picks worker-101
    {
        router.mark_member_health("beast-108", false, "simulated timeout");
        auto rw = router.acquire_route("worker");
        EXPECT_TRUE(rw.valid() && rw.member().id == "worker-101" && rw.decision().allow_failover,
                    "role routing skips unhealthy beast-108 and routes to worker-101");
        rw.finish(true, 18.0);
        router.mark_member_health("beast-108", true);
    }

    // /v1/models JSON contains local model + team/swarm/auto + member IDs + roles
    const std::string models_js = router.build_models_json("qwen4-35b-a3b");
    EXPECT_TRUE(models_js.find("\"qwen4-35b-a3b\"") != std::string::npos, "models includes local model");
    EXPECT_TRUE(models_js.find("\"team\"") != std::string::npos && models_js.find("\"swarm\"") != std::string::npos,
                "models includes team & swarm");
    EXPECT_TRUE(models_js.find("\"beast-108\"") != std::string::npos && models_js.find("\"worker\"") != std::string::npos,
                "models includes member id & role");
}

void test_hot_reload() {
    std::printf("[test] 3. Hot-reload team JSON from disk...\n");
    const std::string path = "test_team_reload_tmp.json";
    {
        std::ofstream ofs(path, std::ios::binary);
        ofs << R"({"team_name":"v1","members":[{"id":"lead","role":"lead","backend":"local","model":"m1","priority":1}]})";
    }

    strix::team::TeamRouter router;
    std::string err;
    EXPECT_TRUE(router.load_from_file(path, &err), "initial load_from_file succeeds");
    EXPECT_TRUE(router.team_name() == "v1" && router.status_snapshot().size() == 1, "v1 loaded");

    {
        std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
        ofs << R"({"team_name":"v2","default_strategy":"round_robin","members":[
            {"id":"lead","role":"lead","backend":"local","model":"m1","priority":1},
            {"id":"reviewer","role":"reviewer","backend":"http","base_url":"http://127.0.0.1:9999","model":"m2","priority":2}
        ]})";
    }
    EXPECT_TRUE(router.reload("", &err), "reload succeeds");
    EXPECT_TRUE(router.team_name() == "v2", "team_name updated to v2");
    EXPECT_TRUE(router.default_strategy() == strix::team::RoutingStrategy::RoundRobin, "strategy updated");
    EXPECT_TRUE(router.status_snapshot().size() == 2, "new member present after reload");
    auto l = router.acquire_route("reviewer");
    EXPECT_TRUE(l.valid() && l.member().id == "reviewer", "reloaded member routable");

    std::remove(path.c_str());
}

void test_http_client_chunked_and_sse_streaming() {
    std::printf("[test] 4. Real localhost HTTP mock: Content-Length, chunked & incremental SSE pass-through...\n");
    std::atomic<bool> saw_auth_header{false};

    MockHttpServer srv([&](SockFd cfd, const std::string& raw) {
        if (raw.find("Authorization: Bearer secret-test-token") != std::string::npos) {
            saw_auth_header = true;
        }
        if (raw.rfind("GET /health", 0) == 0) {
            const std::string body = R"({"status":"ok"})";
            send_bytes(cfd, "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: "
                            + std::to_string(body.size()) + "\r\nConnection: close\r\n\r\n" + body);
            return;
        }
        if (raw.rfind("POST /chunked", 0) == 0) {
            // Chunked HTTP/1.1 JSON response
            const std::string p1 = R"({"id":"c1","choices":[{"message":{"role":"assistant","content":")";
            const std::string p2 = R"(hello chunked world"}}]})";
            std::ostringstream out;
            out << "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n"
                << std::hex << p1.size() << "\r\n" << p1 << "\r\n"
                << std::hex << p2.size() << "\r\n" << p2 << "\r\n"
                << "0\r\n\r\n";
            send_bytes(cfd, out.str());
            return;
        }
        if (raw.rfind("POST /sse-chunked", 0) == 0) {
            // True incremental chunked SSE stream with 70ms spacing between events
            send_bytes(cfd, "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n");
            const std::vector<std::string> evs = {
                "data: {\"choices\":[{\"delta\":{\"content\":\"one \"}}]}\n\n",
                "data: {\"choices\":[{\"delta\":{\"content\":\"two \"}}]}\n\n",
                "data: [DONE]\n\n"
            };
            for (size_t i = 0; i < evs.size(); ++i) {
                std::ostringstream c;
                c << std::hex << evs[i].size() << "\r\n" << evs[i] << "\r\n";
                send_bytes(cfd, c.str());
                if (i + 1 < evs.size()) {
                    std::this_thread::sleep_for(std::chrono::milliseconds(70));
                }
            }
            send_bytes(cfd, "0\r\n\r\n");
            return;
        }
        if (raw.rfind("POST /sse-raw", 0) == 0) {
            // Raw identity SSE stream (Connection: close, like strix-serve!)
            send_bytes(cfd, "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n");
            send_bytes(cfd, "data: {\"choices\":[{\"delta\":{\"content\":\"alpha\"}}]}\n\n");
            std::this_thread::sleep_for(std::chrono::milliseconds(60));
            send_bytes(cfd, "data: [DONE]\n\n");
            return;
        }
        send_bytes(cfd, "HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n");
    });

    EXPECT_TRUE(srv.start(), "mock HTTP server started");

    // 4a. Non-streaming Content-Length GET + Bearer token
    {
        strix::team::HttpRequest req;
        req.method       = "GET";
        req.base_url     = srv.base_url();
        req.path         = "/health";
        req.bearer_token = "secret-test-token";
        auto res = strix::team::http_request(req);
        EXPECT_TRUE(res.transport_ok && res.status_code == 200, "GET /health succeeded");
        EXPECT_TRUE(res.body == R"({"status":"ok"})", "GET /health body matched");
        EXPECT_TRUE(saw_auth_header.load(), "Bearer token forwarded");
    }

    // 4b. Chunked non-streaming POST
    {
        strix::team::HttpRequest req;
        req.method   = "POST";
        req.base_url = srv.base_url();
        req.path     = "/chunked";
        req.body     = R"({"model":"x"})";
        auto res = strix::team::http_request(req);
        EXPECT_TRUE(res.transport_ok && res.status_code == 200, "chunked POST succeeded");
        std::string content, reasoning, usage, err;
        strix::team::extract_chat_completion_fields(res.body, content, reasoning, usage, err);
        EXPECT_TRUE(content == "hello chunked world", "chunked body decoded intact");
    }

    // 4c. Incremental chunked SSE pass-through (verify chunks arrive incrementally, NOT all buffered at EOF!)
    {
        strix::team::HttpRequest req;
        req.method   = "POST";
        req.base_url = srv.base_url();
        req.path     = "/sse-chunked";
        req.body     = R"({"stream":true})";

        bool got_sse_hdr = false;
        std::vector<std::chrono::steady_clock::time_point> chunk_times;
        std::string full_sse;

        auto sres = strix::team::http_proxy_stream(
            req,
            [&](int status, const std::string&, bool is_sse) {
                got_sse_hdr = (status == 200 && is_sse);
                return true;
            },
            [&](const char* data, size_t len) {
                chunk_times.push_back(std::chrono::steady_clock::now());
                full_sse.append(data, len);
                return true;
            });

        EXPECT_TRUE(sres.transport_ok && got_sse_hdr, "chunked SSE stream succeeded");
        EXPECT_TRUE(full_sse.find("\"one \"") != std::string::npos &&
                    full_sse.find("\"two \"") != std::string::npos &&
                    full_sse.find("[DONE]") != std::string::npos,
                    "all SSE events received");
        EXPECT_TRUE(chunk_times.size() >= 2, "multiple incremental SSE callbacks fired");
        if (chunk_times.size() >= 2) {
            const double span_ms = std::chrono::duration<double, std::milli>(
                chunk_times.back() - chunk_times.front()).count();
            EXPECT_TRUE(span_ms >= 50.0, "SSE chunks arrived incrementally over time (true pass-through)");
        }
    }

    // 4d. Raw identity SSE pass-through
    {
        strix::team::HttpRequest req;
        req.method   = "POST";
        req.base_url = srv.base_url();
        req.path     = "/sse-raw";
        req.body     = R"({"stream":true})";

        std::string full_sse;
        auto sres = strix::team::http_proxy_stream(
            req,
            [](int status, const std::string&, bool is_sse) { return status == 200 && is_sse; },
            [&](const char* data, size_t len) {
                full_sse.append(data, len);
                return true;
            });
        EXPECT_TRUE(sres.transport_ok && full_sse.find("alpha") != std::string::npos &&
                    full_sse.find("[DONE]") != std::string::npos,
                    "raw identity SSE stream succeeded");
    }
}

void test_parallel_dispatch_synthesis_and_failover() {
    std::printf("[test] 5. Parallel /v1/team/dispatch fan-out speedup, synthesis & live HTTP failover...\n");

    std::atomic<int> http_worker_calls{0};
    MockHttpServer worker_srv([&](SockFd cfd, const std::string& raw) {
        if (raw.rfind("GET /health", 0) == 0) {
            const std::string body = R"({"status":"ok"})";
            send_bytes(cfd, "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: "
                            + std::to_string(body.size()) + "\r\nConnection: close\r\n\r\n" + body);
            return;
        }
        ++http_worker_calls;
        // Simulate 160ms remote GPU generation
        std::this_thread::sleep_for(std::chrono::milliseconds(160));
        const size_t body_pos = raw.find("\r\n\r\n");
        const std::string req_body = (body_pos != std::string::npos) ? raw.substr(body_pos + 4) : "";
        const std::string fwd_model = strix::team::get_json_str(req_body, "model", "unknown");

        const std::string resp_body =
            "{\"id\":\"mock-1\",\"object\":\"chat.completion\",\"model\":\"" + fwd_model
            + "\",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":\"remote-answer(model="
            + fwd_model + ")\"},\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":10,\"completion_tokens\":5,\"total_tokens\":15}}";
        send_bytes(cfd, "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: "
                        + std::to_string(resp_body.size()) + "\r\nConnection: close\r\n\r\n" + resp_body);
    });
    EXPECT_TRUE(worker_srv.start(), "mock worker server started");

    const int dead_port = reserve_closed_port();

    std::ostringstream cfg;
    cfg << R"({"team_name":"parallel-swarm","default_strategy":"least_busy","unhealthy_cooldown_sec":15,"members":[)"
        << R"({"id":"lead","role":"lead","backend":"local","model":"qwen4-local","max_concurrency":1,"priority":1},)"
        << R"({"id":"worker-ok","role":"worker","backend":"http","base_url":")" << worker_srv.base_url()
        << R"(","model":"qwen3-remote","max_concurrency":2,"priority":2},)"
        << R"({"id":"worker-dead","role":"failover-test","backend":"http","base_url":"http://127.0.0.1:)" << dead_port
        << R"(","model":"dead-model","max_concurrency":1,"priority":1},)"
        << R"({"id":"worker-backup","role":"failover-test","backend":"http","base_url":")" << worker_srv.base_url()
        << R"(","model":"backup-model","max_concurrency":1,"priority":2}]})";

    strix::team::TeamRouter router;
    std::string err;
    EXPECT_TRUE(router.load_from_json(cfg.str(), &err), "parallel swarm config loaded");

    std::atomic<int> local_calls{0};
    auto local_fn = [&](const std::string& req_body, const strix::team::TeamMemberConfig& m) -> strix::team::LocalChatResult {
        ++local_calls;
        const bool is_synth = (req_body.find("Worker outputs from parallel team dispatch") != std::string::npos);
        std::this_thread::sleep_for(std::chrono::milliseconds(is_synth ? 50 : 160));
        strix::team::LocalChatResult r;
        r.ok          = true;
        r.status_code = 200;
        const std::string reply = is_synth ? "synthesized-combined-answer" : ("local-answer(" + m.id + ")");
        r.response_json = "{\"id\":\"loc-1\",\"object\":\"chat.completion\",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":\""
                        + reply + "\"},\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":12,\"completion_tokens\":6,\"total_tokens\":18}}";
        return r;
    };

    // 5a. Parallel fan-out across lead (local) + worker-ok (http) + synthesis on lead
    const std::string dispatch_req = R"({
        "tasks": [
            {"id": "subtask-a", "member": "lead", "messages": [{"role": "user", "content": "Part A"}], "max_tokens": 64},
            {"id": "subtask-b", "member": "worker", "messages": [{"role": "user", "content": "Part B"}], "max_tokens": 64}
        ],
        "synthesize": true,
        "synthesizer": "lead",
        "synthesis_prompt": "Combine both parts."
    })";

    const auto [code, resp_json] = router.dispatch(dispatch_req, local_fn);
    EXPECT_TRUE(code == 200, "dispatch returned HTTP 200");
    EXPECT_TRUE(resp_json.find("local-answer(lead)") != std::string::npos, "lead task executed locally");
    EXPECT_TRUE(resp_json.find("remote-answer(model=qwen3-remote)") != std::string::npos,
                "worker task executed remotely with rewritten model");
    EXPECT_TRUE(resp_json.find("synthesized-combined-answer") != std::string::npos, "synthesis executed on lead");

    const double worker_wall = strix::team::get_json_num(resp_json, "worker_wall_ms", 0.0);
    const double worker_sum  = strix::team::get_json_num(resp_json, "worker_sum_ms", 0.0);
    const double total_wall  = strix::team::get_json_num(resp_json, "total_wall_ms", 0.0);
    const double sum_task    = strix::team::get_json_num(resp_json, "sum_task_ms", 0.0);
    std::printf("    dispatch timing: worker_wall=%.1fms worker_sum=%.1fms total_wall=%.1fms sum_task=%.1fms\n",
                worker_wall, worker_sum, total_wall, sum_task);
    EXPECT_TRUE(worker_sum >= 280.0, "both 160ms tasks ran (~320ms sum)");
    EXPECT_TRUE(worker_wall < worker_sum * 0.85, "parallel worker fan-out achieved real wall-time speedup");
    EXPECT_TRUE(sum_task > total_wall, "sum_task_ms > total_wall_ms");

    // 5b. Failover during dispatch: role "failover-test" tries worker-dead (prio 1) -> refuses -> fails over to worker-backup (prio 2)!
    const std::string failover_req = R"({
        "tasks": [
            {"id": "fo-1", "member": "failover-test", "messages": [{"role": "user", "content": "ping"}]}
        ],
        "synthesize": false
    })";
    const auto [fo_code, fo_json] = router.dispatch(failover_req, local_fn);
    EXPECT_TRUE(fo_code == 200, "failover dispatch returned HTTP 200");
    EXPECT_TRUE(fo_json.find("\"member\":\"worker-backup\"") != std::string::npos,
                "task failed over from dead worker to worker-backup");
    EXPECT_TRUE(fo_json.find("remote-answer(model=backup-model)") != std::string::npos,
                "failover task succeeded with backup-model");

    // Verify worker-dead is now marked unhealthy in status snapshot
    bool dead_is_unhealthy = false;
    bool ok_is_healthy     = false;
    for (const auto& s : router.status_snapshot()) {
        if (s.config.id == "worker-dead") dead_is_unhealthy = !s.healthy;
        if (s.config.id == "worker-backup") ok_is_healthy = s.healthy;
    }
    EXPECT_TRUE(dead_is_unhealthy, "worker-dead marked unhealthy after connection failure");
    EXPECT_TRUE(ok_is_healthy, "worker-backup remains healthy");

    // 5c. Active probe_all_members confirms live HTTP worker healthy & dead worker unhealthy
    router.probe_all_members(500, 1000);
    bool probed_dead_unhealthy = false;
    bool probed_ok_healthy     = false;
    for (const auto& s : router.status_snapshot()) {
        if (s.config.id == "worker-dead") probed_dead_unhealthy = !s.healthy;
        if (s.config.id == "worker-ok")   probed_ok_healthy = s.healthy;
    }
    EXPECT_TRUE(probed_dead_unhealthy, "probe marks unreachable member unhealthy");
    EXPECT_TRUE(probed_ok_healthy, "probe confirms live mock worker healthy");
}

void test_http_keepalive_pool_reuse() {
    std::printf("[test] 6. HTTP/1.1 Keep-Alive connection pool reuse...\n");
    strix::team::clear_http_keepalive_pool();

    std::atomic<int> accept_count{0};
    std::atomic<int> req_count{0};
    std::atomic<bool> running{true};

    strix::team::ensure_sockets_initialized();
    SockFd listen_fd = ::socket(AF_INET, SOCK_STREAM, 0);
    EXPECT_TRUE(listen_fd != kBadSock, "keepalive mock socket created");
    int opt = 1;
    ::setsockopt(listen_fd, SOL_SOCKET, SO_REUSEADDR, reinterpret_cast<const char*>(&opt), sizeof(opt));
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port   = 0;
    ::inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
    EXPECT_TRUE(::bind(listen_fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) == 0 &&
                ::listen(listen_fd, 8) == 0, "keepalive mock bound");
    socklen_t alen = static_cast<socklen_t>(sizeof(addr));
    ::getsockname(listen_fd, reinterpret_cast<sockaddr*>(&addr), &alen);
    const int port = ntohs(addr.sin_port);

    std::vector<std::thread> conns;
    std::thread accept_t([&]() {
        while (running.load()) {
#ifdef _WIN32
            WSAPOLLFD pfd{};
            pfd.fd     = listen_fd;
            pfd.events = POLLRDNORM;
            if (::WSAPoll(&pfd, 1, 30) <= 0) continue;
#else
            struct pollfd pfd{};
            pfd.fd     = listen_fd;
            pfd.events = POLLIN;
            if (::poll(&pfd, 1, 30) <= 0) continue;
#endif
            SockFd cfd = ::accept(listen_fd, nullptr, nullptr);
            if (cfd == kBadSock) continue;
            ++accept_count;
            conns.emplace_back([cfd, &req_count, &running]() {
                std::string buf;
                char tmp[4096];
                while (running.load()) {
#ifdef _WIN32
                    WSAPOLLFD pfd{};
                    pfd.fd     = cfd;
                    pfd.events = POLLRDNORM;
                    int pr = ::WSAPoll(&pfd, 1, 50);
#else
                    struct pollfd pfd{};
                    pfd.fd     = cfd;
                    pfd.events = POLLIN;
                    int pr = ::poll(&pfd, 1, 50);
#endif
                    if (pr == 0) continue;
                    if (pr < 0) break;
#ifdef _WIN32
                    int n = ::recv(cfd, tmp, sizeof(tmp), 0);
#else
                    ssize_t n = ::recv(cfd, tmp, sizeof(tmp), 0);
#endif
                    if (n <= 0) break;
                    buf.append(tmp, static_cast<size_t>(n));
                    size_t he = buf.find("\r\n\r\n");
                    if (he != std::string::npos) {
                        buf.erase(0, he + 4);
                        int seq = ++req_count;
                        std::string body = "{\"seq\":" + std::to_string(seq) + "}";
                        std::string resp = "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nConnection: keep-alive\r\nContent-Length: "
                                         + std::to_string(body.size()) + "\r\n\r\n" + body;
                        send_bytes(cfd, resp);
                    }
                }
                close_fd(cfd);
            });
        }
    });

    strix::team::HttpRequest req;
    req.method   = "GET";
    req.base_url = "http://127.0.0.1:" + std::to_string(port);
    req.path     = "/ping";

    auto r1 = strix::team::http_request(req);
    auto r2 = strix::team::http_request(req);
    auto r3 = strix::team::http_request(req);

    EXPECT_TRUE(r1.transport_ok && r1.status_code == 200 && !r1.reused_connection, "1st request opened new socket");
    EXPECT_TRUE(r2.transport_ok && r2.status_code == 200 && r2.reused_connection, "2nd request reused keep-alive socket");
    EXPECT_TRUE(r3.transport_ok && r3.status_code == 200 && r3.reused_connection, "3rd request reused keep-alive socket");
    EXPECT_TRUE(accept_count.load() == 1 && req_count.load() == 3, "only 1 TCP accept for 3 sequential HTTP requests");

    strix::team::clear_http_keepalive_pool();
    running = false;
    if (accept_t.joinable()) accept_t.join();
    close_fd(listen_fd);
    for (auto& t : conns) {
        if (t.joinable()) t.join();
    }
}

void test_fastest_ewma_routing() {
    std::printf("[test] 7. EWMA speed-aware 'fastest' routing strategy & synthesizer...\n");
    const std::string cfg_json = R"({
        "team_name": "speed-swarm",
        "default_strategy": "fastest",
        "members": [
            {"id":"node-slow","role":"worker","backend":"local","model":"m1","max_concurrency":1,"priority":1},
            {"id":"node-mid","role":"worker","backend":"local","model":"m2","max_concurrency":1,"priority":2},
            {"id":"node-fast","role":"worker","backend":"local","model":"m3","max_concurrency":1,"priority":3}
        ]
    })";

    strix::team::TeamRouter router;
    std::string err;
    EXPECT_TRUE(router.load_from_json(cfg_json, &err), "fastest router loaded");
    EXPECT_TRUE(router.default_strategy() == strix::team::RoutingStrategy::Fastest, "strategy is Fastest");

    // Seed speed telemetry: node-slow=20 tok/s, node-mid=50 tok/s, node-fast=100 tok/s
    {
        auto ls = router.acquire_route("node-slow");
        ls.finish(true, 1000.0, "", false, 20);
        auto lm = router.acquire_route("node-mid");
        lm.finish(true, 400.0, "", false, 20);
        auto lf = router.acquire_route("node-fast");
        lf.finish(true, 200.0, "", false, 20);
    }

    // Idle auto selection must pick node-fast despite priority=3!
    {
        auto p1 = router.acquire_route("auto");
        auto p2 = router.acquire_route("auto");
        auto p3 = router.acquire_route("auto");
        EXPECT_TRUE(p1.valid() && p1.member().id == "node-fast", "fastest #1 picks 100 tok/s node-fast");
        EXPECT_TRUE(p2.valid() && p2.member().id == "node-mid", "fastest #2 spreads to 50 tok/s node-mid");
        EXPECT_TRUE(p3.valid() && p3.member().id == "node-slow", "fastest #3 spreads to 20 tok/s node-slow");
        p1.finish(true, 200.0, "", false, 20);
        p2.finish(true, 400.0, "", false, 20);
        p3.finish(true, 1000.0, "", false, 20);
    }

    // Explicit "fastest" target also picks node-fast
    {
        auto lf = router.acquire_route("fastest");
        EXPECT_TRUE(lf.valid() && lf.member().id == "node-fast" && lf.decision().matched_by == "fastest",
                    "explicit 'fastest' route selects fastest node");
        lf.finish(true, 200.0, "", false, 20);
    }

    // Sticky affinity still takes precedence when the sticky node is idle
    {
        auto seed = router.acquire_route("node-mid", "hdr:sticky-agent");
        seed.finish(true, 400.0, "", false, 20);
        auto hit = router.acquire_route("auto", "hdr:sticky-agent");
        EXPECT_TRUE(hit.valid() && hit.member().id == "node-mid" && hit.decision().matched_by == "sticky",
                    "sticky affinity preserved under Fastest strategy");
        hit.finish(true, 400.0, "", false, 20);
    }

    const std::string status_js = router.build_team_status_json();
    EXPECT_TRUE(status_js.find(std::string("\"version\":\"") + STRIX_VERSION_STRING + "\"") != std::string::npos, "status JSON exposes version");
    EXPECT_TRUE(status_js.find("\"abi_version\":" + std::to_string(STRIX_ABI_VERSION)) != std::string::npos, "status JSON exposes abi_version");
    EXPECT_TRUE(status_js.find("\"ewma_tok_s\":100.00") != std::string::npos, "status JSON exposes ewma_tok_s");
    EXPECT_TRUE(status_js.find("\"ewma_latency_ms\":200.00") != std::string::npos, "status JSON exposes ewma_latency_ms");
}

void test_straggler_hedging() {
    std::printf("[test] 8. Optional straggler hedging (hedge_ms)...\n");

    MockHttpServer slow_srv([](SockFd cfd, const std::string&) {
        std::this_thread::sleep_for(std::chrono::milliseconds(400));
        const std::string body = R"({"id":"s","choices":[{"message":{"role":"assistant","content":"from-slow"}}],"usage":{"prompt_tokens":4,"completion_tokens":4}})";
        send_bytes(cfd, "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: "
                        + std::to_string(body.size()) + "\r\nConnection: close\r\n\r\n" + body);
    });
    MockHttpServer fast_srv([](SockFd cfd, const std::string&) {
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
        const std::string body = R"({"id":"f","choices":[{"message":{"role":"assistant","content":"from-fast-hedge"}}],"usage":{"prompt_tokens":4,"completion_tokens":8}})";
        send_bytes(cfd, "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: "
                        + std::to_string(body.size()) + "\r\nConnection: close\r\n\r\n" + body);
    });
    EXPECT_TRUE(slow_srv.start() && fast_srv.start(), "hedge mock servers started");

    std::ostringstream cfg;
    cfg << R"({"team_name":"hedge-swarm","default_strategy":"priority","members":[)"
        << R"({"id":"slow-node","role":"worker","backend":"http","base_url":")" << slow_srv.base_url()
        << R"(","model":"m-slow","max_concurrency":1,"priority":1},)"
        << R"({"id":"fast-node","role":"worker","backend":"http","base_url":")" << fast_srv.base_url()
        << R"(","model":"m-fast","max_concurrency":1,"priority":2}]})";

    strix::team::TeamRouter router;
    std::string err;
    EXPECT_TRUE(router.load_from_json(cfg.str(), &err), "hedge router loaded");

    const std::string req = R"({
        "tasks": [{"id":"h1","member":"auto","messages":[{"role":"user","content":"quick"}]}],
        "hedge_ms": 60,
        "synthesize": false
    })";
    const auto [code, resp_json] = router.dispatch(req, {});
    const double wall_ms = strix::team::get_json_num(resp_json, "worker_wall_ms", 9999.0);
    std::printf("    hedge timing: worker_wall=%.1fms\n", wall_ms);
    EXPECT_TRUE(code == 200, "hedged dispatch returned 200");
    EXPECT_TRUE(resp_json.find("from-fast-hedge") != std::string::npos, "faster hedged node won race");
    EXPECT_TRUE(resp_json.find("\"hedged\":true") != std::string::npos, "hedged flag set true");
    EXPECT_TRUE(wall_ms < 280.0, "hedged request finished well before 400ms straggler");
}

void test_strix_link_encrypted_dispatch_and_neuralese() {
    std::printf("[test] 9. StrixLink-PQ (strixs://) encrypted dispatch, SSE, keep-alive & NSL v1 Neuralese...\n");

    // Generate ephemeral 32-byte random PSK into a temp file (zero hardcoded secrets!)
    uint8_t raw_key[32]{};
    EXPECT_TRUE(strix::link::crypto::random_bytes(raw_key, sizeof(raw_key)), "OS CSPRNG generated ephemeral PSK");
    static const char kHex[] = "0123456789abcdef";
    std::string psk_hex;
    psk_hex.reserve(64);
    for (uint8_t b : raw_key) {
        psk_hex.push_back(kHex[b >> 4]);
        psk_hex.push_back(kHex[b & 0x0F]);
    }
    strix::link::crypto::secure_zero(raw_key, sizeof(raw_key));

    const std::string psk_path = "test_strix_ephemeral_psk.tmp";
    {
        std::ofstream ofs(psk_path, std::ios::binary | std::ios::trunc);
        ofs << psk_hex << "\n";
    }
    strix::link::Psk srv_psk;
    std::string perr;
    EXPECT_TRUE(strix::link::load_psk_from_file(psk_path, srv_psk, &perr), "loaded ephemeral PSK file");
    strix::link::crypto::secure_zero(psk_hex.data(), psk_hex.size());

    // Start local StrixLink-PQ mock server
    strix::team::ensure_sockets_initialized();
    SockFd lfd = ::socket(AF_INET, SOCK_STREAM, 0);
    EXPECT_TRUE(lfd != kBadSock, "strixs mock socket created");
    int opt = 1;
    ::setsockopt(lfd, SOL_SOCKET, SO_REUSEADDR, reinterpret_cast<const char*>(&opt), sizeof(opt));
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port   = 0;
    ::inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
    EXPECT_TRUE(::bind(lfd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) == 0 &&
                ::listen(lfd, 16) == 0, "strixs mock bound");
    socklen_t alen = static_cast<socklen_t>(sizeof(addr));
    ::getsockname(lfd, reinterpret_cast<sockaddr*>(&addr), &alen);
    const int port = ntohs(addr.sin_port);

    std::atomic<bool> running{true};
    std::atomic<bool> saw_nsl_prompt{false};
    std::atomic<bool> saw_tight_budget{false};
    std::atomic<bool> saw_synth_nsl_packet{false};
    std::vector<std::thread> srv_workers;

    std::thread accept_t([&]() {
        while (running.load()) {
#ifdef _WIN32
            WSAPOLLFD pfd{};
            pfd.fd     = lfd;
            pfd.events = POLLRDNORM;
            if (::WSAPoll(&pfd, 1, 30) <= 0) continue;
#else
            struct pollfd pfd{};
            pfd.fd     = lfd;
            pfd.events = POLLIN;
            if (::poll(&pfd, 1, 30) <= 0) continue;
#endif
            SockFd cfd = ::accept(lfd, nullptr, nullptr);
            if (cfd == kBadSock) continue;
            srv_workers.emplace_back([cfd, &srv_psk, &saw_nsl_prompt, &saw_tight_budget, &saw_synth_nsl_packet]() {
                strix::link::serve_http_over_strix_link(
                    static_cast<strix::link::NativeSocket>(cfd),
                    srv_psk,
                    [&](const strix::link::LinkServerRequest& req, strix::link::LinkResponseWriter& writer) -> bool {
                        if (req.path == "/health") {
                            return writer.send_response(200, "application/json", R"({"status":"ok"})");
                        }
                        if (req.path == "/v1/chat/completions" && strix::team::get_json_bool(req.body, "stream", false)) {
                            writer.begin_stream(200, "text/event-stream");
                            writer.write_stream_chunk("data: {\"choices\":[{\"delta\":{\"content\":\"pq-sse-1 \"}}]}\n\n");
                            std::this_thread::sleep_for(std::chrono::milliseconds(30));
                            writer.write_stream_chunk("data: {\"choices\":[{\"delta\":{\"content\":\"pq-sse-2\"}}]}\n\n");
                            writer.write_stream_chunk("data: [DONE]\n\n");
                            writer.end_stream();
                            return true;
                        }
                        if (req.path == "/v1/chat/completions") {
                            if (req.body.find("NSL/1") != std::string::npos) {
                                saw_nsl_prompt = true;
                            }
                            const double mt = strix::team::get_json_num(req.body, "max_tokens", 999.0);
                            if (mt > 0.0 && mt <= 160.0) {
                                saw_tight_budget = true;
                            }
                            if (req.body.find("@T:") != std::string::npos) {
                                saw_synth_nsl_packet = true;
                                const std::string synth_resp =
                                    R"({"id":"syn","object":"chat.completion","choices":[{"index":0,"message":{"role":"assistant","content":"Synthesized clean prose from NSL packets."},"finish_reason":"stop"}],"usage":{"prompt_tokens":40,"completion_tokens":12,"total_tokens":52}})";
                                return writer.send_response(200, "application/json", synth_resp);
                            }
                            // Verbose markdown output to verify compact_nsl_payload + LZ wire compression!
                            std::string content =
                                "Sure! Here is the analysis:\n\n### Architecture\n- **Queue**: lock-free ring buffer; "
                                "backpressure -> bounded_mem; !overflow; +drop_oldest\n"
                                "- **Worker**: worker_pool_size=8; worker_pool_size=8; worker_pool_size=8; "
                                "keepalive_reuse=true; keepalive_reuse=true; keepalive_reuse=true;\n\nHope this helps!";
                            std::string resp =
                                "{\"id\":\"w1\",\"object\":\"chat.completion\",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":\""
                                + strix::team::json_escape(content)
                                + "\"},\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":30,\"completion_tokens\":28,\"total_tokens\":58}}";
                            return writer.send_response(200, "application/json", resp);
                        }
                        return writer.send_response(404, "application/json", R"({"error":"not found"})");
                    },
                    /*compress=*/true, 5000, 10000);
            });
        }
    });

    strix::link::StrixLinkPool::global().clear();

    std::ostringstream cfg;
    cfg << R"({"team_name":"pq-neuralese-swarm","default_strategy":"fastest","default_neuralese":"shorthand",)"
        << R"("security":{"psk_file":")" << psk_path << R"(","compress":true},)"
        << R"("members":[)"
        << R"({"id":"pq-worker-1","role":"worker","backend":"strixs","base_url":"strixs://127.0.0.1:)" << port
        << R"(","model":"qwen-pq","max_concurrency":2,"priority":1}]})";

    strix::team::TeamRouter router;
    std::string err;
    EXPECT_TRUE(router.load_from_json(cfg.str(), &err), "strixs team config loaded cleanly");
    EXPECT_TRUE(router.default_neuralese() == strix::neuralese::NeuraleseMode::Shorthand, "default_neuralese parsed");

    // 9a. Encrypted probe over StrixLink-PQ
    router.probe_all_members(1500, 3000);
    const std::string status_js = router.build_team_status_json();
    EXPECT_TRUE(status_js.find("strixs (X25519+ML-KEM-768+ChaCha20-Poly1305)") != std::string::npos,
                "GET /v1/team surfaces strixs PQ transport string");
    EXPECT_TRUE(status_js.find("\"wire_bytes_saved_pct\"") != std::string::npos,
                "GET /v1/team surfaces wire_bytes_saved_pct");
    EXPECT_TRUE(status_js.find("\"healthy\":true") != std::string::npos, "strixs probe marked member healthy");

    // 9b. Verify persistent StrixLink-PQ keep-alive session reuse (probe created session; next req reuses it!)
    {
        strix::team::HttpRequest hreq;
        hreq.method        = "GET";
        hreq.base_url      = "strixs://127.0.0.1:" + std::to_string(port);
        hreq.path          = "/health";
        hreq.link_psk      = &srv_psk;
        hreq.link_compress = true;
        auto r = strix::team::http_request(hreq);
        EXPECT_TRUE(r.transport_ok && r.status_code == 200, "strixs GET /health succeeded");
        EXPECT_TRUE(r.reused_connection, "strixs keep-alive pool amortized 1-RTT PQ handshake");
    }

    // 9c. Verify SSE streaming over StrixLink-PQ
    {
        strix::team::HttpRequest sreq;
        sreq.method        = "POST";
        sreq.base_url      = "strixs://127.0.0.1:" + std::to_string(port);
        sreq.path          = "/v1/chat/completions";
        sreq.body          = R"({"model":"qwen-pq","stream":true,"messages":[{"role":"user","content":"hi"}]})";
        sreq.link_psk      = &srv_psk;
        sreq.link_compress = true;
        std::string sse_all;
        auto sres = strix::team::http_proxy_stream(
            sreq,
            [](int st, const std::string&, bool is_sse) { return st == 200 && is_sse; },
            [&](const char* d, size_t l) { sse_all.append(d, l); return true; });
        EXPECT_TRUE(sres.transport_ok && sse_all.find("pq-sse-1 ") != std::string::npos &&
                    sse_all.find("pq-sse-2") != std::string::npos &&
                    sse_all.find("[DONE]") != std::string::npos,
                    "SSE pass-through over StrixLink-PQ succeeded");
    }

    // 9d. Encrypted /v1/team/dispatch with Neuralese NSL v1 + fastest synthesizer
    const std::string disp_req = R"({
        "tasks": [
            {"id":"q-design","member":"auto","messages":[{"role":"user","content":"Design bounded queue."}],"max_tokens":400},
            {"id":"w-pool","member":"auto","messages":[{"role":"user","content":"Design worker pool."}],"max_tokens":400}
        ],
        "neuralese": "shorthand",
        "synthesize": true,
        "synthesizer": "fastest",
        "synthesis_prompt": "Produce a concise engineering summary."
    })";
    const auto [dcode, djson] = router.dispatch(disp_req, {});
    EXPECT_TRUE(dcode == 200, "encrypted NSL v1 dispatch returned 200");
    EXPECT_TRUE(saw_nsl_prompt.load(), "worker received NSL/1 shorthand instructions");
    EXPECT_TRUE(saw_tight_budget.load(), "worker received tightened NSL max_tokens budget");
    EXPECT_TRUE(saw_synth_nsl_packet.load(), "synthesizer received compact @T: NSL/1 packets");
    EXPECT_TRUE(djson.find("Synthesized clean prose from NSL packets.") != std::string::npos,
                "synthesis completed over StrixLink-PQ");
    EXPECT_TRUE(djson.find("\"neuralese\":{\"mode\":\"shorthand\",\"active\":true") != std::string::npos,
                "dispatch JSON includes neuralese telemetry object");
    EXPECT_TRUE(djson.find("\"wire_compression_ratio\"") != std::string::npos &&
                djson.find("\"raw_worker_chars\"") != std::string::npos &&
                djson.find("\"compact_worker_chars\"") != std::string::npos &&
                djson.find("\"worker_completion_tokens\":56") != std::string::npos,
                "neuralese telemetry includes char, token, and wire compression metrics");

    strix::link::StrixLinkPool::global().clear();
    running = false;
    if (accept_t.joinable()) accept_t.join();
    close_fd(lfd);
    for (auto& t : srv_workers) {
        if (t.joinable()) t.join();
    }
    std::remove(psk_path.c_str());
}

void test_dispatch_prefer_member_and_sse_events() {
    std::printf("[test] 10. Soft prefer_member routing + SSE dispatch event stream...\n");
    const std::string cfg = R"({
        "team_name": "sse-prefer-team",
        "default_strategy": "fastest",
        "members": [
            {"id":"lead","role":"lead","backend":"local","model":"m-lead","max_concurrency":1,"priority":1},
            {"id":"a7-177","role":"worker","backend":"local","model":"m-a7","max_concurrency":1,"priority":3}
        ]
    })";
    strix::team::TeamRouter router;
    std::string err;
    EXPECT_TRUE(router.load_from_json(cfg, &err), "sse+prefer config loaded");

    auto local_fn = [](const std::string& /*body*/, const strix::team::TeamMemberConfig& m) -> strix::team::LocalChatResult {
        strix::team::LocalChatResult r;
        r.ok = true;
        r.status_code = 200;
        r.response_json = "{\"id\":\"1\",\"choices\":[{\"message\":{\"role\":\"assistant\",\"content\":\"from-" + m.id + "\"}}],\"usage\":{\"prompt_tokens\":10,\"completion_tokens\":4}}";
        return r;
    };

    const std::string req = R"({
        "tasks": [
            {"id":"arch","member":"lead","messages":[{"role":"user","content":"A"}]},
            {"id":"risks","member":"auto","prefer_member":"a7-177","messages":[{"role":"user","content":"R"}]}
        ],
        "synthesize": true,
        "synthesizer": "lead"
    })";

    std::vector<std::string> ev_names;
    std::vector<std::string> ev_payloads;
    const auto [code, json] = router.dispatch(
        req,
        local_fn,
        [&](const std::string& name, const std::string& payload) {
            ev_names.push_back(name);
            ev_payloads.push_back(payload);
        });

    EXPECT_TRUE(code == 200, "sse dispatch returned 200");
    EXPECT_TRUE(ev_names.size() == 5, "emitted dispatch_start, 2x worker_done, synthesis_start, complete");
    if (ev_names.size() == 5) {
        EXPECT_TRUE(ev_names[0] == "dispatch_start", "first event is dispatch_start");
        EXPECT_TRUE(ev_names[1] == "worker_done" && ev_names[2] == "worker_done", "middle events are worker_done");
        EXPECT_TRUE(ev_names[3] == "synthesis_start", "fourth event is synthesis_start");
        EXPECT_TRUE(ev_names[4] == "complete", "fifth event is complete");
        EXPECT_TRUE(ev_payloads[4] == json, "complete payload matches returned response json");
    }
    EXPECT_TRUE(json.find("\"id\":\"risks\",\"member\":\"a7-177\"") != std::string::npos,
                "prefer_member routed risks to a7-177 while idle");

    // Mark a7-177 unhealthy and ensure prefer_member falls back cleanly to lead!
    router.mark_member_health("a7-177", false, "offline test");
    const auto [code2, json2] = router.dispatch(req, local_fn);
    EXPECT_TRUE(code2 == 200, "prefer_member fallback dispatch returned 200");
    EXPECT_TRUE(json2.find("\"id\":\"risks\",\"member\":\"lead\"") != std::string::npos,
                "unhealthy prefer_member fell back cleanly to healthy auto member");
}

void test_lazy_sleeping_probe_warm_preference_and_cold_timeout() {
    std::printf("[test] 11. Lazy sleeping peer probe, warm preference & cold-start timeout elevation...\n");
    std::atomic<int> sleeping_health_hits{0};
    std::atomic<int> sleeping_chat_hits{0};
    std::atomic<int> warm_chat_hits{0};

    MockHttpServer sleeping_srv([&](SockFd cfd, const std::string& raw_req) {
        if (raw_req.rfind("GET /health", 0) == 0) {
            sleeping_health_hits.fetch_add(1);
            const std::string body = R"({"status":"sleeping","loaded_model":null,"available_models":["gemma4-26b-a4b"]})";
            const std::string resp = "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: " +
                                     std::to_string(body.size()) + "\r\nConnection: close\r\n\r\n" + body;
            send_bytes(cfd, resp);
            return;
        }
        sleeping_chat_hits.fetch_add(1);
        std::this_thread::sleep_for(std::chrono::milliseconds(1500));
        const std::string body = R"({"id":"s1","choices":[{"message":{"role":"assistant","content":"woke-up"}}],"usage":{"prompt_tokens":5,"completion_tokens":2}})";
        const std::string resp = "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: " +
                                 std::to_string(body.size()) + "\r\nConnection: close\r\n\r\n" + body;
        send_bytes(cfd, resp);
    });

    MockHttpServer warm_srv([&](SockFd cfd, const std::string& raw_req) {
        if (raw_req.rfind("GET /health", 0) == 0) {
            const std::string body = R"({"status":"ok","warm":true,"loaded_model":"qwen4-35b-a3b"})";
            const std::string resp = "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: " +
                                     std::to_string(body.size()) + "\r\nConnection: close\r\n\r\n" + body;
            send_bytes(cfd, resp);
            return;
        }
        warm_chat_hits.fetch_add(1);
        const std::string body = R"({"id":"w1","choices":[{"message":{"role":"assistant","content":"already-warm"}}],"usage":{"prompt_tokens":5,"completion_tokens":2}})";
        const std::string resp = "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: " +
                                 std::to_string(body.size()) + "\r\nConnection: close\r\n\r\n" + body;
        send_bytes(cfd, resp);
    });

    EXPECT_TRUE(sleeping_srv.start(), "sleeping mock server started");
    EXPECT_TRUE(warm_srv.start(), "warm mock server started");

    const std::string cfg = R"({
        "team_name": "lazy-peer-team",
        "default_strategy": "priority",
        "members": [
            {"id":"sleep-177","role":"worker","backend":"http","base_url":")" + sleeping_srv.base_url() +
            R"(","model":"gemma4-26b-a4b","max_concurrency":1,"timeout_sec":1,"startup_timeout_sec":10,"priority":1},
            {"id":"warm-200","role":"worker","backend":"http","base_url":")" + warm_srv.base_url() +
            R"(","model":"qwen4-35b-a3b","max_concurrency":1,"timeout_sec":5,"startup_timeout_sec":10,"priority":2}
        ]
    })";

    strix::team::TeamRouter router;
    std::string err;
    EXPECT_TRUE(router.load_from_json(cfg, &err), "lazy-peer team config loaded");

    router.probe_all_members(1500, 3000);
    EXPECT_TRUE(sleeping_health_hits.load() == 1, "probe called GET /health on sleeping peer");
    EXPECT_TRUE(sleeping_chat_hits.load() == 0, "probe never woke sleeping peer");

    const auto snaps = router.status_snapshot();
    bool saw_sleep = false, saw_warm = false;
    for (const auto& s : snaps) {
        if (s.config.id == "sleep-177") {
            saw_sleep = true;
            EXPECT_TRUE(s.healthy, "sleeping peer marked healthy=true");
            EXPECT_TRUE(!s.warm, "sleeping peer marked warm=false");
            EXPECT_TRUE(s.health_status == "sleeping", "sleeping peer health_status is sleeping");
        } else if (s.config.id == "warm-200") {
            saw_warm = true;
            EXPECT_TRUE(s.healthy && s.warm, "warm peer marked healthy=true, warm=true");
        }
    }
    EXPECT_TRUE(saw_sleep && saw_warm, "both peers present in snapshot");

    const std::string status_js = router.build_team_status_json();
    EXPECT_TRUE(status_js.find("\"warm\":false") != std::string::npos, "status JSON exposes warm:false");
    EXPECT_TRUE(status_js.find("\"startup_timeout_sec\":10") != std::string::npos, "status JSON exposes startup_timeout_sec");

    // Warm preference even though sleep-177 has better priority (1 < 2)
    {
        auto l1 = router.acquire_route("auto");
        EXPECT_TRUE(l1.valid() && l1.member().id == "warm-200", "auto routing prefers warm peer over sleeping peer");
        EXPECT_TRUE(l1.decision().member_warm, "warm lease reports member_warm=true");

        auto l2 = router.acquire_route("worker");
        EXPECT_TRUE(l2.valid() && l2.member().id == "sleep-177", "falls back to sleeping peer when warm peer is busy");
        EXPECT_TRUE(!l2.decision().member_warm, "sleeping lease reports member_warm=false");
        EXPECT_TRUE(strix::team::TeamRouter::effective_read_timeout_ms(l2.decision()) == 10000,
                    "cold lease elevates read timeout to startup_timeout_sec (10000 ms)");
    }

    // Parallel dispatch wakes sleeping peer with cold timeout elevation (delay 1500 ms > timeout_sec 1s, < startup_timeout_sec 10s)
    const std::string dispatch_req = R"({
        "tasks": [
            {"id":"t-warm","member":"warm-200","messages":[{"role":"user","content":"hi"}]},
            {"id":"t-sleep","member":"sleep-177","messages":[{"role":"user","content":"wake"}]}
        ]
    })";
    const auto [code, djson] = router.dispatch(dispatch_req, nullptr);
    EXPECT_TRUE(code == 200, "parallel dispatch with sleeping peer returned 200");
    EXPECT_TRUE(djson.find("woke-up") != std::string::npos, "sleeping peer responded after 1.5s cold wake");
    EXPECT_TRUE(djson.find("already-warm") != std::string::npos, "warm peer responded normally");

    // Sleeping peer should now be marked warm=true after successful completion
    for (const auto& s : router.status_snapshot()) {
        if (s.config.id == "sleep-177") {
            EXPECT_TRUE(s.warm, "sleeping peer promoted to warm=true after successful request");
        }
    }

    sleeping_srv.stop();
    warm_srv.stop();
}

} // namespace

int main() {
    test_config_parsing_and_json_helpers();
    test_routing_sticky_and_failover();
    test_hot_reload();
    test_http_client_chunked_and_sse_streaming();
    test_parallel_dispatch_synthesis_and_failover();
    test_http_keepalive_pool_reuse();
    test_fastest_ewma_routing();
    test_straggler_hedging();
    test_strix_link_encrypted_dispatch_and_neuralese();
    test_dispatch_prefer_member_and_sse_events();
    test_lazy_sleeping_probe_warm_preference_and_cold_timeout();

    if (g_failures == 0) {
        std::printf("[PASS] All team_router unit tests passed!\n");
        return 0;
    }
    std::fprintf(stderr, "[FAIL] %d team_router test assertion(s) failed.\n", g_failures);
    return 1;
}
