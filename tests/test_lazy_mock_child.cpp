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
#include <netinet/in.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>
#endif

#include <algorithm>
#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <thread>
#include <vector>

namespace {

std::atomic<bool> g_running{true};
std::string       g_flush_marker;

void write_flush_marker() {
    if (g_flush_marker.empty()) return;
    std::ofstream ofs(g_flush_marker, std::ios::binary | std::ios::trunc);
    if (ofs.is_open()) {
        ofs << "flushed\n";
        ofs.flush();
    }
}

void on_signal(int) {
    g_running.store(false);
}

#ifdef _WIN32
BOOL WINAPI on_console_ctrl(DWORD ctrl_type) {
    if (ctrl_type == CTRL_BREAK_EVENT || ctrl_type == CTRL_C_EVENT || ctrl_type == CTRL_CLOSE_EVENT) {
        write_flush_marker();
        g_running.store(false);
        return TRUE;
    }
    return FALSE;
}

using SockFd = SOCKET;
constexpr SockFd kBadSock = INVALID_SOCKET;
inline void close_fd(SockFd s) { if (s != INVALID_SOCKET) ::closesocket(s); }
inline int64_t current_pid() { return static_cast<int64_t>(::GetCurrentProcessId()); }
#else
using SockFd = int;
constexpr SockFd kBadSock = -1;
inline void close_fd(SockFd s) { if (s >= 0) ::close(s); }
inline int64_t current_pid() { return static_cast<int64_t>(::getpid()); }
#endif

void send_all(SockFd fd, const std::string& s) {
    size_t sent = 0;
    while (sent < s.size()) {
#ifdef _WIN32
        const int n = ::send(fd, s.data() + sent, static_cast<int>(s.size() - sent), 0);
#else
#ifdef MSG_NOSIGNAL
        constexpr int kSendFlags = MSG_NOSIGNAL;
#else
        constexpr int kSendFlags = 0;
#endif
        const ssize_t n = ::send(fd, s.data() + sent, s.size() - sent, kSendFlags);
#endif
        if (n <= 0) break;
        sent += static_cast<size_t>(n);
    }
}

std::string make_http_response(int status, const char* reason, const std::string& content_type, const std::string& body) {
    return "HTTP/1.1 " + std::to_string(status) + " " + reason + "\r\n"
           "Content-Type: " + content_type + "\r\n"
           "Content-Length: " + std::to_string(body.size()) + "\r\n"
           "Connection: close\r\n\r\n" + body;
}

} // namespace

int main(int argc, char** argv) {
    int         port              = 0;
    std::string model_id          = "mock-model";
    int         startup_delay_ms  = 0;
    int         response_delay_ms = 0;
    bool        fail_startup      = false;

    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next_val = [&]() -> std::string {
            if (i + 1 >= argc) std::exit(2);
            return argv[++i];
        };
        if (a == "--port")                   port = std::atoi(next_val().c_str());
        else if (a == "--model-id")          model_id = next_val();
        else if (a == "--startup-delay-ms")  startup_delay_ms = std::max(0, std::atoi(next_val().c_str()));
        else if (a == "--response-delay-ms") response_delay_ms = std::max(0, std::atoi(next_val().c_str()));
        else if (a == "--flush-marker")      g_flush_marker = next_val();
        else if (a == "--fail-startup")      fail_startup = true;
    }

#ifdef _WIN32
    std::signal(SIGINT, on_signal);
    std::signal(SIGTERM, on_signal);
#ifdef SIGBREAK
    std::signal(SIGBREAK, on_signal);
#endif
    ::SetConsoleCtrlHandler(on_console_ctrl, TRUE);
    WSADATA wsa{};
    if (::WSAStartup(MAKEWORD(2, 2), &wsa) != 0) return 1;
#else
    struct sigaction sa{};
    sa.sa_handler = on_signal;
    sigemptyset(&sa.sa_mask);
    sa.sa_flags = 0;
    ::sigaction(SIGINT, &sa, nullptr);
    ::sigaction(SIGTERM, &sa, nullptr);
    std::signal(SIGPIPE, SIG_IGN);
#endif

    if (fail_startup) {
        if (startup_delay_ms > 0) {
            std::this_thread::sleep_for(std::chrono::milliseconds(startup_delay_ms));
        }
        return 17;
    }

    if (startup_delay_ms > 0) {
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(startup_delay_ms);
        while (g_running.load() && std::chrono::steady_clock::now() < deadline) {
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
        }
        if (!g_running.load()) {
            write_flush_marker();
            return 0;
        }
    }

    if (port <= 0 || port > 65535) return 2;

    SockFd srv = ::socket(AF_INET, SOCK_STREAM, 0);
    if (srv == kBadSock) return 1;
    int reuse = 1;
    ::setsockopt(srv, SOL_SOCKET, SO_REUSEADDR, reinterpret_cast<const char*>(&reuse), sizeof(reuse));

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port   = htons(static_cast<uint16_t>(port));
    ::inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
    if (::bind(srv, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0 ||
        ::listen(srv, 32) != 0) {
        close_fd(srv);
        return 1;
    }

    const int64_t pid = current_pid();
    std::vector<std::thread> workers;

    while (g_running.load()) {
#ifdef _WIN32
        WSAPOLLFD pfd{};
        pfd.fd     = srv;
        pfd.events = POLLRDNORM;
        const int pr = ::WSAPoll(&pfd, 1, 50);
#else
        struct pollfd pfd{};
        pfd.fd     = srv;
        pfd.events = POLLIN;
        const int pr = ::poll(&pfd, 1, 50);
#endif
        if (pr <= 0) continue;
        SockFd cfd = ::accept(srv, nullptr, nullptr);
        if (cfd == kBadSock) continue;

        workers.emplace_back([cfd, model_id, pid, response_delay_ms]() {
            std::string raw;
            char buf[4096];
            size_t hdr_end = std::string::npos;
            size_t content_len = 0;
            while (true) {
#ifdef _WIN32
                const int n = ::recv(cfd, buf, sizeof(buf), 0);
#else
                const ssize_t n = ::recv(cfd, buf, sizeof(buf), 0);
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

            if (raw.rfind("GET /health", 0) == 0) {
                const std::string body =
                    "{\"status\":\"ok\",\"model\":\"" + model_id + "\",\"pid\":" + std::to_string(pid) + "}";
                send_all(cfd, make_http_response(200, "OK", "application/json", body));
                close_fd(cfd);
                return;
            }

            if (raw.rfind("POST /v1/chat/completions", 0) == 0) {
                if (response_delay_ms > 0) {
                    std::this_thread::sleep_for(std::chrono::milliseconds(response_delay_ms));
                }
                const std::string req_body = (hdr_end != std::string::npos) ? raw.substr(hdr_end + 4) : "";
                const bool is_stream = req_body.find("\"stream\":true") != std::string::npos ||
                                       req_body.find("\"stream\": true") != std::string::npos;
                if (is_stream) {
                    std::string sse;
                    sse += "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n";
                    sse += "data: {\"id\":\"cmpl-1\",\"model\":\"" + model_id + "\",\"pid\":" + std::to_string(pid) +
                           ",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"hi \"}}]}\n\n";
                    sse += "data: {\"id\":\"cmpl-1\",\"model\":\"" + model_id + "\",\"pid\":" + std::to_string(pid) +
                           ",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"world\"}}]}\n\n";
                    sse += "data: [DONE]\n\n";
                    send_all(cfd, sse);
                } else {
                    const std::string body =
                        "{\"id\":\"cmpl-1\",\"object\":\"chat.completion\",\"model\":\"" + model_id +
                        "\",\"pid\":" + std::to_string(pid) +
                        ",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":\"hello from " +
                        model_id + "\"},\"finish_reason\":\"stop\"}],"
                        "\"usage\":{\"prompt_tokens\":4,\"completion_tokens\":3,\"total_tokens\":7}}";
                    send_all(cfd, make_http_response(200, "OK", "application/json", body));
                }
                close_fd(cfd);
                return;
            }

            send_all(cfd, make_http_response(404, "Not Found", "application/json", "{\"error\":\"not found\"}"));
            close_fd(cfd);
        });
    }

    close_fd(srv);
    for (auto& t : workers) {
        if (t.joinable()) t.join();
    }
    write_flush_marker();
#ifdef _WIN32
    ::WSACleanup();
#endif
    return 0;
}
