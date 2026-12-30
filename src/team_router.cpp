#include "strix/strix_api.h"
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
#include <fcntl.h>
#include <netdb.h>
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
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <thread>

namespace strix::team {

namespace {

#ifdef _WIN32
using SocketHandle = SOCKET;
constexpr SocketHandle kInvalidSocket = INVALID_SOCKET;

inline void close_socket(SocketHandle s) {
    if (s != INVALID_SOCKET) ::closesocket(s);
}
inline bool is_eintr() {
    return ::WSAGetLastError() == WSAEINTR;
}
inline bool is_in_progress() {
    const int e = ::WSAGetLastError();
    return e == WSAEWOULDBLOCK || e == WSAEINPROGRESS;
}
inline int last_sock_err() {
    return ::WSAGetLastError();
}
inline bool set_nonblocking(SocketHandle s, bool nb) {
    u_long mode = nb ? 1UL : 0UL;
    return ::ioctlsocket(s, FIONBIO, &mode) == 0;
}
#else
using SocketHandle = int;
constexpr SocketHandle kInvalidSocket = -1;

inline void close_socket(SocketHandle s) {
    if (s >= 0) ::close(s);
}
inline bool is_eintr() {
    return errno == EINTR;
}
inline bool is_in_progress() {
    return errno == EINPROGRESS || errno == EWOULDBLOCK || errno == EAGAIN;
}
inline int last_sock_err() {
    return errno;
}
inline bool set_nonblocking(SocketHandle s, bool nb) {
    int flags = ::fcntl(s, F_GETFL, 0);
    if (flags < 0) return false;
    flags = nb ? (flags | O_NONBLOCK) : (flags & ~O_NONBLOCK);
    return ::fcntl(s, F_SETFL, flags) == 0;
}
#endif

constexpr const char* kStrixsTransportLabel = "strixs (X25519+ML-KEM-768+ChaCha20-Poly1305)";
constexpr int         kPollCancelled        = -3;

std::string trim_ws(const std::string& s) {
    size_t a = 0;
    while (a < s.size() && std::isspace(static_cast<unsigned char>(s[a]))) ++a;
    size_t b = s.size();
    while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1]))) --b;
    return s.substr(a, b - a);
}

std::string to_lower(const std::string& s) {
    std::string out = s;
    std::transform(out.begin(), out.end(), out.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return out;
}

bool iequals(const std::string& a, const std::string& b) {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i) {
        if (std::tolower(static_cast<unsigned char>(a[i])) !=
            std::tolower(static_cast<unsigned char>(b[i]))) {
            return false;
        }
    }
    return true;
}

std::string expand_env_secret(const std::string& val) {
    if (val.size() > 4 && val.compare(0, 4, "env:") == 0) {
        const std::string var = val.substr(4);
        if (const char* e = std::getenv(var.c_str())) {
            return std::string(e);
        }
        return "";
    }
    return val;
}

double elapsed_ms(std::chrono::steady_clock::time_point t0) {
    const auto dt = std::chrono::steady_clock::now() - t0;
    return std::chrono::duration<double, std::milli>(dt).count();
}

std::string format_fixed(double v, int prec = 2) {
    if (!std::isfinite(v)) v = 0.0;
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(prec) << v;
    return oss.str();
}

bool is_cancelled(const std::shared_ptr<std::atomic<bool>>& cancel_flag) {
    return cancel_flag && cancel_flag->load(std::memory_order_relaxed);
}

int poll_socket_once(SocketHandle fd, bool for_write, int timeout_ms) {
    while (true) {
#ifdef _WIN32
        WSAPOLLFD pfd{};
        pfd.fd     = fd;
        pfd.events = for_write ? POLLWRNORM : POLLRDNORM;
        const int pr = ::WSAPoll(&pfd, 1, timeout_ms);
        if (pr < 0 && is_eintr()) continue;
        if (pr <= 0) return pr;
        if (for_write && (pfd.revents & (POLLERR | POLLHUP | POLLNVAL))) {
            return -2;
        }
        return pr;
#else
        struct pollfd pfd{};
        pfd.fd     = fd;
        pfd.events = for_write ? POLLOUT : POLLIN;
        const int pr = ::poll(&pfd, 1, timeout_ms);
        if (pr < 0 && is_eintr()) continue;
        if (pr <= 0) return pr;
        if (for_write && (pfd.revents & (POLLERR | POLLHUP | POLLNVAL))) {
            return -2;
        }
        return pr;
#endif
    }
}

int poll_socket(SocketHandle                              fd,
                bool                                      for_write,
                int                                       timeout_ms,
                const std::shared_ptr<std::atomic<bool>>& cancel_flag = nullptr) {
    if (!cancel_flag) {
        return poll_socket_once(fd, for_write, timeout_ms);
    }
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(std::max(1, timeout_ms));
    while (true) {
        if (is_cancelled(cancel_flag)) return kPollCancelled;
        const auto rem = std::chrono::duration_cast<std::chrono::milliseconds>(
            deadline - std::chrono::steady_clock::now()).count();
        if (rem <= 0) return 0;
        const int slice = static_cast<int>(std::min<long long>(rem, 25));
        const int pr = poll_socket_once(fd, for_write, std::max(1, slice));
        if (pr != 0) return pr;
    }
}

// ---------------------------------------------------------------------------
// DNS cache + HTTP/1.1 Keep-Alive Connection Pool (eliminates per-req RTTs)
// ---------------------------------------------------------------------------
struct CachedAddr {
    sockaddr_storage                      addr{};
    socklen_t                             addrlen  = 0;
    int                                   family   = AF_UNSPEC;
    int                                   socktype = SOCK_STREAM;
    int                                   protocol = IPPROTO_TCP;
    std::chrono::steady_clock::time_point expires{};
};

class HttpKeepAlivePool {
public:
    static HttpKeepAlivePool& global() {
        static HttpKeepAlivePool inst;
        return inst;
    }

    ~HttpKeepAlivePool() { clear(); }

    SocketHandle checkout(const std::string& host, int port) {
        const std::string key = make_key(host, port);
        const auto now = std::chrono::steady_clock::now();

        while (true) {
            SocketHandle candidate = kInvalidSocket;
            {
                std::lock_guard<std::mutex> lock(mu_);
                auto it = idle_.find(key);
                if (it == idle_.end() || it->second.empty()) {
                    return kInvalidSocket;
                }
                while (!it->second.empty()) {
                    auto entry = it->second.back();
                    it->second.pop_back();
                    if (now - entry.last_used > std::chrono::seconds(kIdleTtlSec)) {
                        close_socket(entry.fd);
                        continue;
                    }
                    candidate = entry.fd;
                    break;
                }
            }
            if (candidate == kInvalidSocket) return kInvalidSocket;
            if (is_socket_reusable(candidate)) {
                return candidate;
            }
            close_socket(candidate);
        }
    }

    void release(const std::string& host, int port, SocketHandle fd) {
        if (fd == kInvalidSocket) return;
        const std::string key = make_key(host, port);
        const auto now = std::chrono::steady_clock::now();

        std::lock_guard<std::mutex> lock(mu_);
        auto& vec = idle_[key];
        // Prune expired sockets first
        vec.erase(std::remove_if(vec.begin(), vec.end(), [&](const IdleEntry& e) {
            if (now - e.last_used > std::chrono::seconds(kIdleTtlSec)) {
                close_socket(e.fd);
                return true;
            }
            return false;
        }), vec.end());

        if (static_cast<int>(vec.size()) >= kMaxIdlePerHost) {
            close_socket(fd);
            return;
        }
        vec.push_back(IdleEntry{fd, now});
    }

    bool lookup_cached_addr(const std::string& host, int port, CachedAddr& out) {
        const std::string key = make_key(host, port);
        const auto now = std::chrono::steady_clock::now();
        std::lock_guard<std::mutex> lock(mu_);
        auto it = addr_cache_.find(key);
        if (it == addr_cache_.end()) return false;
        if (now >= it->second.expires) {
            addr_cache_.erase(it);
            return false;
        }
        out = it->second;
        return true;
    }

    void store_cached_addr(const std::string& host, int port, const CachedAddr& entry) {
        const std::string key = make_key(host, port);
        std::lock_guard<std::mutex> lock(mu_);
        if (addr_cache_.size() >= 256) addr_cache_.clear();
        addr_cache_[key] = entry;
    }

    void invalidate_cached_addr(const std::string& host, int port) {
        const std::string key = make_key(host, port);
        std::lock_guard<std::mutex> lock(mu_);
        addr_cache_.erase(key);
    }

    void clear() {
        std::lock_guard<std::mutex> lock(mu_);
        for (auto& [k, vec] : idle_) {
            for (auto& e : vec) close_socket(e.fd);
        }
        idle_.clear();
        addr_cache_.clear();
    }

private:
    struct IdleEntry {
        SocketHandle                          fd = kInvalidSocket;
        std::chrono::steady_clock::time_point last_used{};
    };

    static constexpr int kMaxIdlePerHost = 8;
    static constexpr int kIdleTtlSec     = 60;

    static std::string make_key(const std::string& host, int port) {
        return to_lower(host) + ":" + std::to_string(port);
    }

    static bool is_socket_reusable(SocketHandle fd) {
#ifdef _WIN32
        WSAPOLLFD pfd{};
        pfd.fd     = fd;
        pfd.events = POLLRDNORM;
        const int pr = ::WSAPoll(&pfd, 1, 0);
        if (pr < 0) return false;
        if (pr == 0) return true; // idle, no unread data, no hangup
        if (pfd.revents & (POLLERR | POLLHUP | POLLNVAL)) return false;
        char b = 0;
        const int n = ::recv(fd, &b, 1, MSG_PEEK);
        (void)n;
        // Either EOF (n == 0), error (n < 0), or unexpected stray unread data (n > 0) -> discard
        return false;
#else
        struct pollfd pfd{};
        pfd.fd     = fd;
        pfd.events = POLLIN;
        const int pr = ::poll(&pfd, 1, 0);
        if (pr < 0) return false;
        if (pr == 0) return true;
        if (pfd.revents & (POLLERR | POLLHUP | POLLNVAL)) return false;
        char b = 0;
        const ssize_t n = ::recv(fd, &b, 1, MSG_PEEK | MSG_DONTWAIT);
        (void)n;
        return false;
#endif
    }

    std::mutex                                          mu_;
    std::unordered_map<std::string, std::vector<IdleEntry>> idle_;
    std::unordered_map<std::string, CachedAddr>         addr_cache_;
};

void tune_tcp_socket(SocketHandle fd) {
    int one = 1;
    ::setsockopt(fd, IPPROTO_TCP, TCP_NODELAY,
                 reinterpret_cast<const char*>(&one), sizeof(one));
    ::setsockopt(fd, SOL_SOCKET, SO_KEEPALIVE,
                 reinterpret_cast<const char*>(&one), sizeof(one));
}

SocketHandle connect_addr_with_timeout(int                                       family,
                                       int                                       socktype,
                                       int                                       protocol,
                                       const struct sockaddr*                    sa,
                                       socklen_t                                 salen,
                                       int                                       connect_timeout_ms,
                                       const std::shared_ptr<std::atomic<bool>>& cancel_flag,
                                       std::string&                              out_err) {
    SocketHandle fd = ::socket(family, socktype, protocol);
    if (fd == kInvalidSocket) {
        out_err = "socket() failed (err=" + std::to_string(last_sock_err()) + ")";
        return kInvalidSocket;
    }

    if (!set_nonblocking(fd, true)) {
        close_socket(fd);
        out_err = "failed to set non-blocking mode";
        return kInvalidSocket;
    }

    const int rc = ::connect(fd, sa, salen);
    if (rc == 0) {
        (void)set_nonblocking(fd, false);
        tune_tcp_socket(fd);
        return fd;
    }
    if (!is_in_progress()) {
        out_err = "connect refused/failed (err=" + std::to_string(last_sock_err()) + ")";
        close_socket(fd);
        return kInvalidSocket;
    }

    const int pr = poll_socket(fd, /*for_write=*/true, std::max(50, connect_timeout_ms), cancel_flag);
    if (pr == kPollCancelled) {
        out_err = "cancelled";
        close_socket(fd);
        return kInvalidSocket;
    }
    if (pr == 0) {
        out_err = "connect timeout after " + std::to_string(connect_timeout_ms) + "ms";
        close_socket(fd);
        return kInvalidSocket;
    }
    int so_err = 0;
    socklen_t so_len = static_cast<socklen_t>(sizeof(so_err));
    ::getsockopt(fd, SOL_SOCKET, SO_ERROR, reinterpret_cast<char*>(&so_err), &so_len);
    if (pr < 0 || so_err != 0) {
        out_err = "connect error (so_err=" + std::to_string(so_err) + ")";
        close_socket(fd);
        return kInvalidSocket;
    }

    (void)set_nonblocking(fd, false);
    tune_tcp_socket(fd);
    return fd;
}

SocketHandle connect_with_timeout(const std::string&                        host,
                                  int                                       port,
                                  int                                       connect_timeout_ms,
                                  std::string&                              out_err,
                                  const std::shared_ptr<std::atomic<bool>>& cancel_flag = nullptr) {
    if (!ensure_sockets_initialized()) {
        out_err = "socket subsystem initialization failed";
        return kInvalidSocket;
    }

    // Fast path: reuse cached resolved sockaddr (skips getaddrinfo on reconnects)
    CachedAddr cached;
    if (HttpKeepAlivePool::global().lookup_cached_addr(host, port, cached)) {
        std::string fast_err;
        SocketHandle fd = connect_addr_with_timeout(
            cached.family, cached.socktype, cached.protocol,
            reinterpret_cast<const struct sockaddr*>(&cached.addr), cached.addrlen,
            connect_timeout_ms, cancel_flag, fast_err);
        if (fd != kInvalidSocket) return fd;
        if (is_cancelled(cancel_flag)) {
            out_err = "cancelled";
            return kInvalidSocket;
        }
        // Invalidate cache and fall through to fresh getaddrinfo
        HttpKeepAlivePool::global().invalidate_cached_addr(host, port);
    }

    struct addrinfo hints{};
    hints.ai_family   = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    hints.ai_protocol = IPPROTO_TCP;

    struct addrinfo* res = nullptr;
    const std::string port_str = std::to_string(port);
    const int gai = ::getaddrinfo(host.c_str(), port_str.c_str(), &hints, &res);
    if (gai != 0 || !res) {
        out_err = "DNS/host resolve failed for " + host + ":" + port_str;
        return kInvalidSocket;
    }

    SocketHandle connected_fd = kInvalidSocket;
    std::string last_err = "connect failed";

    for (struct addrinfo* ai = res; ai != nullptr; ai = ai->ai_next) {
        if (is_cancelled(cancel_flag)) {
            last_err = "cancelled";
            break;
        }
        SocketHandle fd = connect_addr_with_timeout(
            ai->ai_family, ai->ai_socktype, ai->ai_protocol,
            ai->ai_addr, static_cast<socklen_t>(ai->ai_addrlen),
            connect_timeout_ms, cancel_flag, last_err);
        if (fd != kInvalidSocket) {
            connected_fd = fd;
            if (ai->ai_addrlen <= sizeof(sockaddr_storage)) {
                CachedAddr entry{};
                std::memcpy(&entry.addr, ai->ai_addr, ai->ai_addrlen);
                entry.addrlen  = static_cast<socklen_t>(ai->ai_addrlen);
                entry.family   = ai->ai_family;
                entry.socktype = ai->ai_socktype;
                entry.protocol = ai->ai_protocol;
                entry.expires  = std::chrono::steady_clock::now() + std::chrono::seconds(60);
                HttpKeepAlivePool::global().store_cached_addr(host, port, entry);
            }
            break;
        }
    }

    ::freeaddrinfo(res);

    if (connected_fd == kInvalidSocket) {
        out_err = last_err;
        return kInvalidSocket;
    }
    return connected_fd;
}

bool send_all_timeout(SocketHandle                              fd,
                      const char*                               data,
                      size_t                                    len,
                      int                                       timeout_ms,
                      std::string&                              out_err,
                      const std::shared_ptr<std::atomic<bool>>& cancel_flag = nullptr) {
    size_t sent = 0;
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(std::max(100, timeout_ms));
    while (sent < len) {
        if (is_cancelled(cancel_flag)) {
            out_err = "cancelled";
            return false;
        }
        const auto rem = std::chrono::duration_cast<std::chrono::milliseconds>(
            deadline - std::chrono::steady_clock::now()).count();
        if (rem <= 0) {
            out_err = "send timeout";
            return false;
        }
        const int pr = poll_socket(fd, /*for_write=*/true,
                                   static_cast<int>(std::min<long long>(rem, 30000)), cancel_flag);
        if (pr == kPollCancelled) {
            out_err = "cancelled";
            return false;
        }
        if (pr == 0) {
            out_err = "send timeout";
            return false;
        }
        if (pr < 0) {
            out_err = "send poll error";
            return false;
        }
#ifdef _WIN32
        const int chunk = static_cast<int>(std::min<size_t>(len - sent, 16ULL * 1024ULL * 1024ULL));
        const int n = ::send(fd, data + sent, chunk, 0);
#else
        const ssize_t n = ::send(fd, data + sent, len - sent, MSG_NOSIGNAL);
#endif
        if (n < 0) {
            if (is_eintr()) continue;
            out_err = "send failed (err=" + std::to_string(last_sock_err()) + ")";
            return false;
        }
        if (n == 0) {
            out_err = "connection closed during send";
            return false;
        }
        sent += static_cast<size_t>(n);
    }
    return true;
}

// Returns >0 bytes read, 0 on clean EOF, -1 on error/timeout (sets out_err), -2 on cancel.
int recv_once_timeout(SocketHandle                              fd,
                      char*                                     buf,
                      size_t                                    cap,
                      int                                       timeout_ms,
                      std::string&                              out_err,
                      const std::shared_ptr<std::atomic<bool>>& cancel_flag = nullptr) {
    while (true) {
        if (is_cancelled(cancel_flag)) {
            out_err = "cancelled";
            return -2;
        }
        const int pr = poll_socket(fd, /*for_write=*/false, std::max(50, timeout_ms), cancel_flag);
        if (pr == kPollCancelled) {
            out_err = "cancelled";
            return -2;
        }
        if (pr == 0) {
            out_err = "read timeout after " + std::to_string(timeout_ms) + "ms";
            return -1;
        }
        if (pr < 0) {
            out_err = "read poll error";
            return -1;
        }
#ifdef _WIN32
        const int n = ::recv(fd, buf, static_cast<int>(cap), 0);
#else
        const ssize_t n = ::recv(fd, buf, cap, 0);
#endif
        if (n < 0) {
            if (is_eintr()) continue;
            out_err = "recv failed (err=" + std::to_string(last_sock_err()) + ")";
            return -1;
        }
        return static_cast<int>(n);
    }
}

struct ParsedHttpResponseHead {
    int         status_code        = 0;
    std::string content_type;
    bool        is_chunked         = false;
    bool        has_content_length = false;
    size_t      content_length     = 0;
    bool        connection_close   = false;
};

bool parse_http_response_head(const std::string& hdr, ParsedHttpResponseHead& out, std::string& out_err) {
    const size_t first_eol = hdr.find("\r\n");
    const std::string status_line = (first_eol != std::string::npos) ? hdr.substr(0, first_eol) : hdr;
    if (status_line.size() < 12 || status_line.compare(0, 5, "HTTP/") != 0) {
        out_err = "invalid HTTP response status line";
        return false;
    }
    const bool is_http10 = (status_line.compare(0, 8, "HTTP/1.0") == 0);
    bool saw_keep_alive = false;
    bool saw_close      = false;

    const size_t sp = status_line.find(' ');
    if (sp == std::string::npos) {
        out_err = "malformed HTTP status line";
        return false;
    }
    out.status_code = std::atoi(status_line.c_str() + sp + 1);
    if (out.status_code <= 0) {
        out_err = "invalid HTTP status code";
        return false;
    }

    size_t pos = (first_eol != std::string::npos) ? (first_eol + 2) : hdr.size();
    while (pos < hdr.size()) {
        size_t eol = hdr.find("\r\n", pos);
        if (eol == std::string::npos) eol = hdr.size();
        const std::string line = hdr.substr(pos, eol - pos);
        pos = (eol < hdr.size()) ? (eol + 2) : hdr.size();
        const size_t colon = line.find(':');
        if (colon == std::string::npos) continue;
        const std::string k = to_lower(trim_ws(line.substr(0, colon)));
        const std::string v = trim_ws(line.substr(colon + 1));
        if (k == "content-type") {
            out.content_type = v;
        } else if (k == "content-length") {
            out.has_content_length = true;
            out.content_length = static_cast<size_t>(std::strtoull(v.c_str(), nullptr, 10));
        } else if (k == "transfer-encoding") {
            if (to_lower(v).find("chunked") != std::string::npos) {
                out.is_chunked = true;
            }
        } else if (k == "connection") {
            const std::string lv = to_lower(v);
            if (lv.find("close") != std::string::npos)      saw_close = true;
            if (lv.find("keep-alive") != std::string::npos) saw_keep_alive = true;
        }
    }
    out.connection_close = saw_close || (is_http10 && !saw_keep_alive);
    return true;
}

std::string build_full_url_path(const ParsedUrl& url, const std::string& req_path) {
    std::string full_path = url.base_path;
    if (req_path.empty()) {
        full_path += "/";
    } else if (req_path[0] == '/') {
        full_path += req_path;
    } else {
        full_path += "/";
        full_path += req_path;
    }
    return full_path;
}

std::string build_http_request_wire(const HttpRequest& req, const ParsedUrl& url, bool keep_alive) {
    const std::string full_path = build_full_url_path(url, req.path);

    std::string host_hdr = url.host;
    if (url.port != 80) {
        host_hdr += ":" + std::to_string(url.port);
    }

    std::ostringstream oss;
    oss << req.method << " " << full_path << " HTTP/1.1\r\n"
        << "Host: " << host_hdr << "\r\n"
        << "User-Agent: Glacier-Strix-TeamRouter/2.0\r\n"
        << "Accept: */*\r\n"
        << "Connection: " << (keep_alive ? "keep-alive" : "close") << "\r\n";
    if (!req.bearer_token.empty()) {
        oss << "Authorization: Bearer " << req.bearer_token << "\r\n";
    }
    for (const auto& [hk, hv] : req.extra_headers) {
        oss << hk << ": " << hv << "\r\n";
    }
    if (!req.body.empty() || req.method == "POST" || req.method == "PUT") {
        if (!req.content_type.empty()) {
            oss << "Content-Type: " << req.content_type << "\r\n";
        }
        oss << "Content-Length: " << req.body.size() << "\r\n";
    }
    oss << "\r\n";
    std::string wire = oss.str();
    wire.append(req.body);
    return wire;
}

// Incrementally stream HTTP/1.1 Transfer-Encoding: chunked body from `fd` (starting with `buf`),
// invoking `on_chunk` immediately as payload bytes arrive.
bool stream_chunked_response(SocketHandle                              fd,
                             std::string&                              buf,
                             int                                       read_timeout_ms,
                             const HttpChunkCallback&                  on_chunk,
                             bool&                                     out_aborted_by_cb,
                             bool&                                     out_clean_keepalive_boundary,
                             uint64_t&                                 io_wire_bytes_recv,
                             std::string&                              out_err,
                             const std::shared_ptr<std::atomic<bool>>& cancel_flag = nullptr) {
    std::vector<char> tmp(16384);
    out_aborted_by_cb            = false;
    out_clean_keepalive_boundary = false;

    auto read_more = [&]() -> bool {
        const int n = recv_once_timeout(fd, tmp.data(), tmp.size(), read_timeout_ms, out_err, cancel_flag);
        if (n < 0) return false;
        if (n == 0) {
            out_err = "unexpected EOF in chunked response";
            return false;
        }
        io_wire_bytes_recv += static_cast<uint64_t>(n);
        buf.append(tmp.data(), static_cast<size_t>(n));
        return true;
    };

    while (true) {
        // 1. Read chunk-size line terminated by \r\n
        size_t crlf = buf.find("\r\n");
        while (crlf == std::string::npos) {
            if (buf.size() > 65536) {
                out_err = "chunk size line too long";
                return false;
            }
            if (!read_more()) return false;
            crlf = buf.find("\r\n");
        }
        std::string sz_line = buf.substr(0, crlf);
        const size_t semi = sz_line.find(';');
        if (semi != std::string::npos) sz_line.resize(semi);
        sz_line = trim_ws(sz_line);
        if (sz_line.empty()) {
            out_err = "empty chunk size";
            return false;
        }
        char* endp = nullptr;
        const size_t chunk_sz = static_cast<size_t>(std::strtoull(sz_line.c_str(), &endp, 16));
        if (endp == sz_line.c_str()) {
            out_err = "invalid hex chunk size";
            return false;
        }
        buf.erase(0, crlf + 2);

        if (chunk_sz == 0) {
            // Consume terminal CRLF (or optional trailer headers terminated by CRLFCRLF)
            // so the TCP stream stays aligned for HTTP/1.1 keep-alive reuse.
            while (buf.size() < 2) {
                const int n = recv_once_timeout(fd, tmp.data(), tmp.size(),
                                                std::min(read_timeout_ms, 2000), out_err, cancel_flag);
                if (n <= 0) {
                    // Server already closed after 0\r\n; still valid chunked termination, just don't reuse socket.
                    out_err.clear();
                    return true;
                }
                io_wire_bytes_recv += static_cast<uint64_t>(n);
                buf.append(tmp.data(), static_cast<size_t>(n));
            }
            if (buf[0] == '\r' && buf[1] == '\n') {
                buf.erase(0, 2);
                out_clean_keepalive_boundary = buf.empty();
            } else {
                const size_t tr_end = buf.find("\r\n\r\n");
                if (tr_end != std::string::npos) {
                    buf.erase(0, tr_end + 4);
                    out_clean_keepalive_boundary = buf.empty();
                }
            }
            return true;
        }

        // 2. Stream chunk_sz bytes immediately as they arrive
        size_t remaining = chunk_sz;
        while (remaining > 0) {
            if (buf.empty()) {
                if (!read_more()) return false;
            }
            const size_t take = std::min(remaining, buf.size());
            if (!on_chunk(buf.data(), take)) {
                out_aborted_by_cb = true;
                return false;
            }
            buf.erase(0, take);
            remaining -= take;
        }

        // 3. Consume trailing \r\n after chunk payload
        while (buf.size() < 2) {
            if (!read_more()) return false;
        }
        if (buf[0] == '\r' && buf[1] == '\n') {
            buf.erase(0, 2);
        } else {
            out_err = "missing CRLF after chunk payload";
            return false;
        }
    }
}

uint64_t fnv1a_64(const std::string& s) {
    uint64_t h = 14695981039346656037ULL;
    for (unsigned char c : s) {
        h ^= static_cast<uint64_t>(c);
        h *= 1099511628211ULL;
    }
    return h;
}

std::string to_hex64(uint64_t v) {
    char buf[17];
    std::snprintf(buf, sizeof(buf), "%016llx", static_cast<unsigned long long>(v));
    return std::string(buf);
}

// Parse OpenAI message content (string or [{"type":"text","text":"..."}])
std::string parse_msg_content_simple(const std::string& msg_obj) {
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
                const size_t e = find_matching_delim(raw, i, '{', '}');
                if (e == std::string::npos) break;
                const std::string part = raw.substr(i, e - i + 1);
                if (get_json_str(part, "type") == "text") {
                    out += get_json_str(part, "text");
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

bool load_psk_from_spec(const std::string& psk_file,
                        const std::string& psk_env,
                        strix::link::Psk&  out_psk,
                        std::string*       out_err) {
    if (psk_file.empty() && psk_env.empty()) {
        out_psk.clear();
        return true;
    }
    std::string file_err;
    if (!psk_file.empty()) {
        if (strix::link::load_psk_from_file(psk_file, out_psk, &file_err)) {
            return true;
        }
    }
    std::string env_err;
    if (!psk_env.empty()) {
        if (strix::link::load_psk_from_env(psk_env, out_psk, &env_err)) {
            return true;
        }
    }
    if (out_err) {
        if (!file_err.empty() && !env_err.empty()) {
            *out_err = "failed to load cluster PSK (" + file_err + "; fallback env: " + env_err + ")";
        } else if (!file_err.empty()) {
            *out_err = "failed to load cluster PSK from psk_file: " + file_err;
        } else {
            *out_err = "failed to load cluster PSK from psk_env: " + env_err;
        }
    }
    return false;
}

double compute_wire_saved_pct(uint64_t raw_tx, uint64_t wire_tx, uint64_t raw_rx, uint64_t wire_rx) {
    const uint64_t total_raw  = raw_tx + raw_rx;
    const uint64_t total_wire = wire_tx + wire_rx;
    if (total_raw == 0) return 0.0;
    return 100.0 * (1.0 - static_cast<double>(total_wire) / static_cast<double>(total_raw));
}

std::string member_transport_label(const TeamMemberConfig& cfg) {
    if (cfg.backend == "local") return "local";
    if (cfg.is_strixs()) return kStrixsTransportLabel;
    return "http";
}

int extract_completion_tokens(const std::string& usage_raw, const std::string& content) {
    if (!usage_raw.empty() && usage_raw[0] == '{') {
        const double ct = get_json_num(usage_raw, "completion_tokens", 0.0);
        if (ct > 0.0) return static_cast<int>(ct);
    }
    if (!content.empty()) {
        return std::max(1, static_cast<int>(strix::neuralese::estimate_token_count(content)));
    }
    return 0;
}

int extract_prompt_tokens(const std::string& usage_raw) {
    if (!usage_raw.empty() && usage_raw[0] == '{') {
        const double pt = get_json_num(usage_raw, "prompt_tokens", 0.0);
        if (pt > 0.0) return static_cast<int>(pt);
    }
    return 0;
}

} // namespace

// ---------------------------------------------------------------------------
// JSON Helpers
// ---------------------------------------------------------------------------
std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 16);
    const size_t n = s.size();
    for (size_t i = 0; i < n; ) {
        const unsigned char c = static_cast<unsigned char>(s[i]);
        if (c < 0x80u) {
            switch (c) {
                case '\"': out += "\\\""; break;
                case '\\': out += "\\\\"; break;
                case '\b': out += "\\b";  break;
                case '\f': out += "\\f";  break;
                case '\n': out += "\\n";  break;
                case '\r': out += "\\r";  break;
                case '\t': out += "\\t";  break;
                default:
                    if (c < 0x20u) {
                        char buf[8];
                        std::snprintf(buf, sizeof(buf), "\\u%04x", c);
                        out += buf;
                    } else {
                        out.push_back(static_cast<char>(c));
                    }
            }
            ++i;
        } else if (c >= 0xC2u && c <= 0xDFu && i + 1 < n) {
            const unsigned char c1 = static_cast<unsigned char>(s[i + 1]);
            if ((c1 & 0xC0u) == 0x80u) {
                out.push_back(static_cast<char>(c));
                out.push_back(static_cast<char>(c1));
                i += 2;
            } else {
                out += "\xEF\xBF\xBD";
                ++i;
            }
        } else if (c >= 0xE0u && c <= 0xEFu && i + 2 < n) {
            const unsigned char c1 = static_cast<unsigned char>(s[i + 1]);
            const unsigned char c2 = static_cast<unsigned char>(s[i + 2]);
            const bool ok1 = (c1 & 0xC0u) == 0x80u &&
                             !(c == 0xE0u && c1 < 0xA0u) &&
                             !(c == 0xEDu && c1 >= 0xA0u);
            const bool ok2 = (c2 & 0xC0u) == 0x80u;
            if (ok1 && ok2) {
                out.push_back(static_cast<char>(c));
                out.push_back(static_cast<char>(c1));
                out.push_back(static_cast<char>(c2));
                i += 3;
            } else {
                out += "\xEF\xBF\xBD";
                ++i;
            }
        } else if (c >= 0xF0u && c <= 0xF4u && i + 3 < n) {
            const unsigned char c1 = static_cast<unsigned char>(s[i + 1]);
            const unsigned char c2 = static_cast<unsigned char>(s[i + 2]);
            const unsigned char c3 = static_cast<unsigned char>(s[i + 3]);
            const bool ok1 = (c1 & 0xC0u) == 0x80u &&
                             !(c == 0xF0u && c1 < 0x90u) &&
                             !(c == 0xF4u && c1 > 0x8Fu);
            const bool ok2 = (c2 & 0xC0u) == 0x80u;
            const bool ok3 = (c3 & 0xC0u) == 0x80u;
            if (ok1 && ok2 && ok3) {
                out.push_back(static_cast<char>(c));
                out.push_back(static_cast<char>(c1));
                out.push_back(static_cast<char>(c2));
                out.push_back(static_cast<char>(c3));
                i += 4;
            } else {
                out += "\xEF\xBF\xBD";
                ++i;
            }
        } else {
            out += "\xEF\xBF\xBD";
            ++i;
        }
    }
    return out;
}

std::string parse_json_string(const std::string& s, size_t& pos) {
    std::string out;
    if (pos >= s.size() || s[pos] != '\"') return out;
    ++pos;
    while (pos < s.size()) {
        char c = s[pos++];
        if (c == '\"') break;
        if (c == '\\' && pos < s.size()) {
            char e = s[pos++];
            switch (e) {
                case '\"': out.push_back('\"'); break;
                case '\\': out.push_back('\\'); break;
                case '/':  out.push_back('/');  break;
                case 'b':  out.push_back('\b'); break;
                case 'f':  out.push_back('\f'); break;
                case 'n':  out.push_back('\n'); break;
                case 'r':  out.push_back('\r'); break;
                case 't':  out.push_back('\t'); break;
                case 'u':
                    if (pos + 4 <= s.size()) {
                        uint32_t code = static_cast<uint32_t>(std::strtoul(s.substr(pos, 4).c_str(), nullptr, 16));
                        pos += 4;
                        if (code >= 0xD800u && code <= 0xDBFFu && pos + 6 <= s.size() &&
                            s[pos] == '\\' && s[pos + 1] == 'u') {
                            uint32_t low = static_cast<uint32_t>(std::strtoul(s.substr(pos + 2, 4).c_str(), nullptr, 16));
                            if (low >= 0xDC00u && low <= 0xDFFFu) {
                                code = 0x10000u + (((code - 0xD800u) << 10) | (low - 0xDC00u));
                                pos += 6;
                            }
                        }
                        if (code < 0x80u) {
                            out.push_back(static_cast<char>(code));
                        } else if (code < 0x800u) {
                            out.push_back(static_cast<char>(0xC0u | (code >> 6)));
                            out.push_back(static_cast<char>(0x80u | (code & 0x3Fu)));
                        } else if (code < 0x10000u) {
                            out.push_back(static_cast<char>(0xE0u | (code >> 12)));
                            out.push_back(static_cast<char>(0x80u | ((code >> 6) & 0x3Fu)));
                            out.push_back(static_cast<char>(0x80u | (code & 0x3Fu)));
                        } else if (code <= 0x10FFFFu) {
                            out.push_back(static_cast<char>(0xF0u | (code >> 18)));
                            out.push_back(static_cast<char>(0x80u | ((code >> 12) & 0x3Fu)));
                            out.push_back(static_cast<char>(0x80u | ((code >> 6) & 0x3Fu)));
                            out.push_back(static_cast<char>(0x80u | (code & 0x3Fu)));
                        }
                    }
                    break;
                default: out.push_back(e); break;
            }
        } else {
            out.push_back(c);
        }
    }
    return out;
}

size_t find_matching_delim(const std::string& s, size_t open_pos, char open_ch, char close_ch) {
    int depth = 0;
    bool in_str = false;
    for (size_t i = open_pos; i < s.size(); ++i) {
        char c = s[i];
        if (in_str) {
            if (c == '\\') { ++i; continue; }
            if (c == '\"') in_str = false;
        } else {
            if (c == '\"') in_str = true;
            else if (c == open_ch) ++depth;
            else if (c == close_ch) {
                --depth;
                if (depth == 0) return i;
            }
        }
    }
    return std::string::npos;
}

size_t skip_json_value(const std::string& s, size_t pos) {
    while (pos < s.size() && std::isspace(static_cast<unsigned char>(s[pos]))) ++pos;
    if (pos >= s.size()) return pos;
    char c = s[pos];
    if (c == '\"') {
        size_t p = pos;
        (void)parse_json_string(s, p);
        return p;
    }
    if (c == '{') {
        size_t e = find_matching_delim(s, pos, '{', '}');
        return (e != std::string::npos) ? (e + 1) : s.size();
    }
    if (c == '[') {
        size_t e = find_matching_delim(s, pos, '[', ']');
        return (e != std::string::npos) ? (e + 1) : s.size();
    }
    while (pos < s.size() && s[pos] != ',' && s[pos] != '}' && s[pos] != ']' &&
           !std::isspace(static_cast<unsigned char>(s[pos]))) {
        ++pos;
    }
    return pos;
}

bool find_top_level_value(const std::string& obj, const std::string& target_key, std::string& out_raw) {
    size_t i = 0;
    while (i < obj.size() && std::isspace(static_cast<unsigned char>(obj[i]))) ++i;
    if (i >= obj.size() || obj[i] != '{') return false;
    ++i;
    while (i < obj.size()) {
        while (i < obj.size() && (std::isspace(static_cast<unsigned char>(obj[i])) || obj[i] == ',')) ++i;
        if (i >= obj.size() || obj[i] == '}') break;
        if (obj[i] != '\"') break;
        const std::string key = parse_json_string(obj, i);
        while (i < obj.size() && std::isspace(static_cast<unsigned char>(obj[i]))) ++i;
        if (i >= obj.size() || obj[i] != ':') break;
        ++i;
        while (i < obj.size() && std::isspace(static_cast<unsigned char>(obj[i]))) ++i;
        const size_t v_start = i;
        const size_t v_end   = skip_json_value(obj, v_start);
        if (key == target_key) {
            out_raw = obj.substr(v_start, v_end - v_start);
            return true;
        }
        i = v_end;
    }
    return false;
}

std::string get_json_str(const std::string& obj, const std::string& key, const std::string& def) {
    std::string raw;
    if (!find_top_level_value(obj, key, raw) || raw.empty()) return def;
    if (raw[0] == '\"') {
        size_t p = 0;
        return parse_json_string(raw, p);
    }
    return def;
}

double get_json_num(const std::string& obj, const std::string& key, double def) {
    std::string raw;
    if (!find_top_level_value(obj, key, raw) || raw.empty()) return def;
    char* endp = nullptr;
    const double v = std::strtod(raw.c_str(), &endp);
    return (endp != raw.c_str()) ? v : def;
}

bool get_json_bool(const std::string& obj, const std::string& key, bool def, bool* found) {
    std::string raw;
    if (!find_top_level_value(obj, key, raw)) {
        if (found) *found = false;
        return def;
    }
    if (found) *found = true;
    if (raw == "true")  return true;
    if (raw == "false") return false;
    return def;
}

std::vector<std::string> get_json_str_array(const std::string& obj, const std::string& key) {
    std::vector<std::string> out;
    std::string raw;
    if (!find_top_level_value(obj, key, raw) || raw.empty() || raw[0] != '[') return out;
    size_t i = 1;
    while (i < raw.size()) {
        while (i < raw.size() && (std::isspace(static_cast<unsigned char>(raw[i])) || raw[i] == ',')) ++i;
        if (i >= raw.size() || raw[i] == ']') break;
        if (raw[i] == '\"') {
            out.push_back(parse_json_string(raw, i));
        } else {
            i = skip_json_value(raw, i);
        }
    }
    return out;
}

std::string rewrite_json_model_field(const std::string& body, const std::string& new_model) {
    if (new_model.empty()) return body;

    size_t i = 0;
    while (i < body.size() && std::isspace(static_cast<unsigned char>(body[i]))) ++i;
    if (i >= body.size() || body[i] != '{') return body;
    const size_t open_brace = i;
    ++i;

    while (i < body.size()) {
        while (i < body.size() && (std::isspace(static_cast<unsigned char>(body[i])) || body[i] == ',')) ++i;
        if (i >= body.size() || body[i] == '}') break;
        if (body[i] != '\"') break;
        const std::string key = parse_json_string(body, i);
        while (i < body.size() && std::isspace(static_cast<unsigned char>(body[i]))) ++i;
        if (i >= body.size() || body[i] != ':') break;
        ++i;
        while (i < body.size() && std::isspace(static_cast<unsigned char>(body[i]))) ++i;
        const size_t v_start = i;
        const size_t v_end   = skip_json_value(body, v_start);
        if (key == "model") {
            std::string out;
            out.reserve(body.size() + new_model.size() + 8);
            out.append(body, 0, v_start);
            out.push_back('\"');
            out += json_escape(new_model);
            out.push_back('\"');
            out.append(body, v_end, std::string::npos);
            return out;
        }
        i = v_end;
    }

    // "model" was absent — insert after opening '{'
    size_t after_open = open_brace + 1;
    while (after_open < body.size() && std::isspace(static_cast<unsigned char>(body[after_open]))) ++after_open;
    const bool is_empty_obj = (after_open < body.size() && body[after_open] == '}');
    std::string out;
    out.reserve(body.size() + new_model.size() + 16);
    out.append(body, 0, open_brace + 1);
    out += "\"model\":\"";
    out += json_escape(new_model);
    out += is_empty_obj ? "\"" : "\",";
    out.append(body, open_brace + 1, std::string::npos);
    return out;
}

void extract_chat_completion_fields(const std::string& resp_json,
                                    std::string&       out_content,
                                    std::string&       out_reasoning,
                                    std::string&       out_usage_raw,
                                    std::string&       out_error) {
    out_content.clear();
    out_reasoning.clear();
    out_usage_raw = "{}";
    out_error.clear();

    std::string err_raw;
    if (find_top_level_value(resp_json, "error", err_raw) && !err_raw.empty() && err_raw != "null") {
        if (err_raw[0] == '{') {
            out_error = get_json_str(err_raw, "message", err_raw);
        } else if (err_raw[0] == '\"') {
            size_t p = 0;
            out_error = parse_json_string(err_raw, p);
        } else {
            out_error = err_raw;
        }
    }

    std::string usage_raw;
    if (find_top_level_value(resp_json, "usage", usage_raw) && !usage_raw.empty() && usage_raw[0] == '{') {
        out_usage_raw = usage_raw;
    }

    std::string choices_raw;
    if (find_top_level_value(resp_json, "choices", choices_raw) && !choices_raw.empty() && choices_raw[0] == '[') {
        size_t i = 1;
        while (i < choices_raw.size() && std::isspace(static_cast<unsigned char>(choices_raw[i]))) ++i;
        if (i < choices_raw.size() && choices_raw[i] == '{') {
            const size_t e = find_matching_delim(choices_raw, i, '{', '}');
            if (e != std::string::npos) {
                const std::string first_choice = choices_raw.substr(i, e - i + 1);
                std::string msg_raw;
                if (find_top_level_value(first_choice, "message", msg_raw) && !msg_raw.empty() && msg_raw[0] == '{') {
                    out_content   = parse_msg_content_simple(msg_raw);
                    out_reasoning = get_json_str(msg_raw, "reasoning_content", "");
                    if (out_reasoning.empty()) {
                        out_reasoning = get_json_str(msg_raw, "reasoning", "");
                    }
                }
            }
        }
    }
}

std::string extract_affinity_key(const std::string& x_agent_id_header, const std::string& body) {
    const std::string hdr = trim_ws(x_agent_id_header);
    if (!hdr.empty()) return "hdr:" + hdr;

    const std::string user = trim_ws(get_json_str(body, "user", ""));
    if (!user.empty()) return "usr:" + user;

    std::string arr;
    if (find_top_level_value(body, "messages", arr) && !arr.empty() && arr[0] == '[') {
        size_t cur = 1;
        while (cur < arr.size()) {
            while (cur < arr.size() && (std::isspace(static_cast<unsigned char>(arr[cur])) || arr[cur] == ',')) ++cur;
            if (cur >= arr.size() || arr[cur] == ']') break;
            if (arr[cur] != '{') { cur = skip_json_value(arr, cur); continue; }
            const size_t e = find_matching_delim(arr, cur, '{', '}');
            if (e == std::string::npos) break;
            const std::string item = arr.substr(cur, e - cur + 1);
            cur = e + 1;
            const std::string role = get_json_str(item, "role");
            if (role == "system" || role == "developer") {
                const std::string content = parse_msg_content_simple(item);
                if (!content.empty()) {
                    return "sys:" + to_hex64(fnv1a_64(content));
                }
                break;
            }
        }
    }
    return "";
}

// ---------------------------------------------------------------------------
// Cross-Platform HTTP/1.1 + StrixLink-PQ v1 Client
// ---------------------------------------------------------------------------
bool ensure_sockets_initialized() {
#ifdef _WIN32
    static std::once_flag once;
    static bool ok = false;
    std::call_once(once, []() {
        WSADATA wsa{};
        ok = (::WSAStartup(MAKEWORD(2, 2), &wsa) == 0);
    });
    return ok;
#else
    return true;
#endif
}

void clear_http_keepalive_pool() {
    HttpKeepAlivePool::global().clear();
}

ParsedUrl parse_http_url(const std::string& url_in) {
    ParsedUrl out;
    const std::string url = trim_ws(url_in);

    size_t auth_start = 0;
    int default_port = 80;
    if (url.size() > 7 && iequals(url.substr(0, 7), "http://")) {
        out.scheme   = "http";
        auth_start   = 7;
        default_port = 80;
    } else if (url.size() > 9 && iequals(url.substr(0, 9), "strixs://")) {
        out.scheme   = "strixs";
        auth_start   = 9;
        default_port = 8085;
    } else {
        return out;
    }

    const size_t slash = url.find('/', auth_start);
    const std::string authority = (slash == std::string::npos)
        ? url.substr(auth_start)
        : url.substr(auth_start, slash - auth_start);
    if (authority.empty()) return out;

    if (authority[0] == '[') {
        const size_t close_b = authority.find(']');
        if (close_b == std::string::npos) return out;
        out.host = authority.substr(1, close_b - 1);
        if (close_b + 1 < authority.size()) {
            if (authority[close_b + 1] != ':') return out;
            out.port = std::atoi(authority.c_str() + close_b + 2);
        } else {
            out.port = default_port;
        }
    } else {
        const size_t colon = authority.rfind(':');
        if (colon != std::string::npos) {
            out.host = authority.substr(0, colon);
            out.port = std::atoi(authority.c_str() + colon + 1);
        } else {
            out.host = authority;
            out.port = default_port;
        }
    }

    if (out.host.empty() || out.port <= 0 || out.port > 65535) return out;
    if (slash != std::string::npos) {
        out.base_path = url.substr(slash);
        while (!out.base_path.empty() && out.base_path.back() == '/') {
            out.base_path.pop_back();
        }
    }
    out.valid = true;
    return out;
}

HttpResponse http_request(const HttpRequest& req) {
    const auto t0 = std::chrono::steady_clock::now();
    HttpResponse resp;

    const ParsedUrl url = parse_http_url(req.base_url);
    if (!url.valid) {
        resp.error = "invalid base_url (expected http:// or strixs://): " + req.base_url;
        resp.latency_ms = elapsed_ms(t0);
        return resp;
    }

    // StrixLink-PQ v1 encrypted + LZ-compressed pooled transport
    if (url.is_strixs()) {
        if (!req.link_psk || !req.link_psk->valid) {
            resp.error = "strixs:// request requires a valid StrixLink-PQ PSK";
            resp.latency_ms = elapsed_ms(t0);
            return resp;
        }
        strix::link::LinkHttpRequest lreq;
        lreq.method             = req.method;
        lreq.host               = url.host;
        lreq.port               = url.port;
        lreq.path               = build_full_url_path(url, req.path);
        lreq.body               = req.body;
        lreq.content_type       = req.content_type;
        lreq.bearer_token       = req.bearer_token;
        lreq.extra_headers      = req.extra_headers;
        lreq.connect_timeout_ms = req.connect_timeout_ms;
        lreq.read_timeout_ms    = req.read_timeout_ms;
        lreq.compress           = req.link_compress;

        const auto lres = strix::link::strix_link_http_request(lreq, *req.link_psk);
        resp.transport_ok      = lres.transport_ok;
        resp.reused_connection = lres.stats.reused_session;
        resp.status_code       = lres.status_code;
        resp.content_type      = lres.content_type;
        resp.body              = lres.body;
        resp.error             = lres.error;
        resp.latency_ms        = lres.latency_ms;
        resp.handshake_ms      = lres.stats.handshake_ms;
        resp.raw_bytes_sent    = lres.stats.raw_bytes_sent;
        resp.wire_bytes_sent   = lres.stats.wire_bytes_sent;
        resp.raw_bytes_recv    = lres.stats.raw_bytes_recv;
        resp.wire_bytes_recv   = lres.stats.wire_bytes_recv;
        if (is_cancelled(req.cancel_flag)) resp.cancelled = true;
        return resp;
    }

    const std::string wire = build_http_request_wire(req, url, req.keep_alive);
    constexpr size_t kMaxRespBody = 64ULL * 1024ULL * 1024ULL;
    std::vector<char> tmp(16384);

    // Attempt 0: may reuse a pooled keep-alive socket; Attempt 1: fresh socket retry if reused socket went stale.
    for (int attempt = 0; attempt < 2; ++attempt) {
        if (is_cancelled(req.cancel_flag)) {
            resp.cancelled  = true;
            resp.error      = "cancelled";
            resp.latency_ms = elapsed_ms(t0);
            return resp;
        }

        SocketHandle fd = kInvalidSocket;
        bool reused = false;
        if (attempt == 0 && req.keep_alive) {
            fd = HttpKeepAlivePool::global().checkout(url.host, url.port);
            if (fd != kInvalidSocket) reused = true;
        }
        if (fd == kInvalidSocket) {
            fd = connect_with_timeout(url.host, url.port, req.connect_timeout_ms, resp.error, req.cancel_flag);
            if (fd == kInvalidSocket) {
                resp.cancelled  = is_cancelled(req.cancel_flag);
                resp.latency_ms = elapsed_ms(t0);
                return resp;
            }
        }

        resp.reused_connection = reused;
        resp.raw_bytes_sent    = wire.size();
        resp.wire_bytes_sent   = wire.size();
        resp.raw_bytes_recv    = 0;
        resp.wire_bytes_recv   = 0;

        if (!send_all_timeout(fd, wire.data(), wire.size(),
                              std::min(req.read_timeout_ms, 30000), resp.error, req.cancel_flag)) {
            close_socket(fd);
            if (reused && attempt == 0 && !is_cancelled(req.cancel_flag)) {
                resp.error.clear();
                continue; // Retry once on fresh connection
            }
            resp.cancelled  = is_cancelled(req.cancel_flag);
            resp.latency_ms = elapsed_ms(t0);
            return resp;
        }

        std::string raw;
        raw.reserve(16384);
        size_t hdr_end = std::string::npos;
        bool retry_fresh = false;

        while (hdr_end == std::string::npos) {
            const int n = recv_once_timeout(fd, tmp.data(), tmp.size(), req.read_timeout_ms, resp.error, req.cancel_flag);
            if (n < 0) {
                close_socket(fd);
                if (reused && attempt == 0 && raw.empty() && n != -2) {
                    resp.error.clear();
                    retry_fresh = true;
                    break;
                }
                resp.cancelled  = (n == -2) || is_cancelled(req.cancel_flag);
                resp.latency_ms = elapsed_ms(t0);
                return resp;
            }
            if (n == 0) {
                close_socket(fd);
                if (reused && attempt == 0 && raw.empty()) {
                    resp.error.clear();
                    retry_fresh = true;
                    break;
                }
                resp.error      = "EOF before HTTP response headers";
                resp.latency_ms = elapsed_ms(t0);
                return resp;
            }
            resp.wire_bytes_recv += static_cast<uint64_t>(n);
            resp.raw_bytes_recv   = resp.wire_bytes_recv;
            raw.append(tmp.data(), static_cast<size_t>(n));
            hdr_end = raw.find("\r\n\r\n");
            if (raw.size() > 262144 && hdr_end == std::string::npos) {
                resp.error = "HTTP response headers too large";
                close_socket(fd);
                resp.latency_ms = elapsed_ms(t0);
                return resp;
            }
        }
        if (retry_fresh) continue;

        ParsedHttpResponseHead head;
        if (!parse_http_response_head(raw.substr(0, hdr_end), head, resp.error)) {
            close_socket(fd);
            resp.latency_ms = elapsed_ms(t0);
            return resp;
        }
        resp.status_code  = head.status_code;
        resp.content_type = head.content_type;

        std::string remainder = raw.substr(hdr_end + 4);

        if (head.is_chunked) {
            bool aborted = false;
            bool clean_boundary = false;
            const bool ok = stream_chunked_response(
                fd, remainder, req.read_timeout_ms,
                [&](const char* data, size_t len) -> bool {
                    if (resp.body.size() + len > kMaxRespBody) {
                        resp.error = "response body exceeds 64MB limit";
                        return false;
                    }
                    resp.body.append(data, len);
                    return true;
                },
                aborted, clean_boundary, resp.wire_bytes_recv, resp.error, req.cancel_flag);
            resp.raw_bytes_recv = resp.wire_bytes_recv;
            if (ok && req.keep_alive && !head.connection_close && clean_boundary) {
                HttpKeepAlivePool::global().release(url.host, url.port, fd);
            } else {
                close_socket(fd);
            }
            resp.transport_ok = ok;
            resp.cancelled    = is_cancelled(req.cancel_flag);
            resp.latency_ms   = elapsed_ms(t0);
            return resp;
        }

        if (head.has_content_length) {
            if (head.content_length > kMaxRespBody) {
                resp.error = "Content-Length exceeds 64MB limit";
                close_socket(fd);
                resp.latency_ms = elapsed_ms(t0);
                return resp;
            }
            resp.body = std::move(remainder);
            if (head.content_length > resp.body.size()) resp.body.reserve(head.content_length);
            while (resp.body.size() < head.content_length) {
                const int n = recv_once_timeout(fd, tmp.data(), tmp.size(), req.read_timeout_ms, resp.error, req.cancel_flag);
                if (n < 0) {
                    close_socket(fd);
                    resp.cancelled  = (n == -2) || is_cancelled(req.cancel_flag);
                    resp.latency_ms = elapsed_ms(t0);
                    return resp;
                }
                if (n == 0) break;
                resp.wire_bytes_recv += static_cast<uint64_t>(n);
                resp.raw_bytes_recv   = resp.wire_bytes_recv;
                resp.body.append(tmp.data(), static_cast<size_t>(n));
            }
            const bool exact_fit = (resp.body.size() == head.content_length);
            if (resp.body.size() > head.content_length) {
                resp.body.resize(head.content_length);
            }
            resp.transport_ok = (resp.body.size() == head.content_length);
            if (resp.transport_ok && exact_fit && req.keep_alive && !head.connection_close) {
                HttpKeepAlivePool::global().release(url.host, url.port, fd);
            } else {
                close_socket(fd);
            }
            if (!resp.transport_ok && resp.error.empty()) {
                resp.error = "truncated HTTP body";
            }
            resp.latency_ms = elapsed_ms(t0);
            return resp;
        }

        // No Content-Length and not chunked: read until EOF (cannot reuse socket)
        resp.body = std::move(remainder);
        while (true) {
            const int n = recv_once_timeout(fd, tmp.data(), tmp.size(), req.read_timeout_ms, resp.error, req.cancel_flag);
            if (n < 0) {
                close_socket(fd);
                resp.cancelled  = (n == -2) || is_cancelled(req.cancel_flag);
                resp.latency_ms = elapsed_ms(t0);
                return resp;
            }
            if (n == 0) break;
            resp.wire_bytes_recv += static_cast<uint64_t>(n);
            resp.raw_bytes_recv   = resp.wire_bytes_recv;
            if (resp.body.size() + static_cast<size_t>(n) > kMaxRespBody) {
                resp.error = "response body exceeds 64MB limit";
                close_socket(fd);
                resp.latency_ms = elapsed_ms(t0);
                return resp;
            }
            resp.body.append(tmp.data(), static_cast<size_t>(n));
        }
        close_socket(fd);
        resp.transport_ok = true;
        resp.latency_ms   = elapsed_ms(t0);
        return resp;
    }

    resp.latency_ms = elapsed_ms(t0);
    return resp;
}

HttpStreamResult http_proxy_stream(const HttpRequest&        req,
                                   const HttpHeaderCallback& on_headers,
                                   const HttpChunkCallback&  on_chunk) {
    const auto t0 = std::chrono::steady_clock::now();
    HttpStreamResult res;

    const ParsedUrl url = parse_http_url(req.base_url);
    if (!url.valid) {
        res.error = "invalid base_url (expected http:// or strixs://): " + req.base_url;
        res.latency_ms = elapsed_ms(t0);
        return res;
    }

    if (url.is_strixs()) {
        if (!req.link_psk || !req.link_psk->valid) {
            res.error = "strixs:// stream request requires a valid StrixLink-PQ PSK";
            res.latency_ms = elapsed_ms(t0);
            return res;
        }
        strix::link::LinkHttpRequest lreq;
        lreq.method             = req.method;
        lreq.host               = url.host;
        lreq.port               = url.port;
        lreq.path               = build_full_url_path(url, req.path);
        lreq.body               = req.body;
        lreq.content_type       = req.content_type;
        lreq.bearer_token       = req.bearer_token;
        lreq.extra_headers      = req.extra_headers;
        lreq.connect_timeout_ms = req.connect_timeout_ms;
        lreq.read_timeout_ms    = req.read_timeout_ms;
        lreq.compress           = req.link_compress;

        const auto lres = strix::link::strix_link_http_proxy_stream(
            lreq, *req.link_psk, on_headers, on_chunk);
        res.transport_ok      = lres.transport_ok;
        res.headers_received  = lres.headers_received;
        res.aborted_by_cb     = lres.aborted_by_cb;
        res.reused_connection = lres.stats.reused_session;
        res.status_code       = lres.status_code;
        res.content_type      = lres.content_type;
        res.error             = lres.error;
        res.latency_ms        = lres.latency_ms;
        res.handshake_ms      = lres.stats.handshake_ms;
        res.raw_bytes_sent    = lres.stats.raw_bytes_sent;
        res.wire_bytes_sent   = lres.stats.wire_bytes_sent;
        res.raw_bytes_recv    = lres.stats.raw_bytes_recv;
        res.wire_bytes_recv   = lres.stats.wire_bytes_recv;
        return res;
    }

    const std::string wire = build_http_request_wire(req, url, req.keep_alive);
    std::vector<char> tmp(16384);

    for (int attempt = 0; attempt < 2; ++attempt) {
        SocketHandle fd = kInvalidSocket;
        bool reused = false;
        if (attempt == 0 && req.keep_alive) {
            fd = HttpKeepAlivePool::global().checkout(url.host, url.port);
            if (fd != kInvalidSocket) reused = true;
        }
        if (fd == kInvalidSocket) {
            fd = connect_with_timeout(url.host, url.port, req.connect_timeout_ms, res.error, req.cancel_flag);
            if (fd == kInvalidSocket) {
                res.latency_ms = elapsed_ms(t0);
                return res;
            }
        }

        res.reused_connection = reused;
        res.raw_bytes_sent    = wire.size();
        res.wire_bytes_sent   = wire.size();
        res.raw_bytes_recv    = 0;
        res.wire_bytes_recv   = 0;

        if (!send_all_timeout(fd, wire.data(), wire.size(),
                              std::min(req.read_timeout_ms, 30000), res.error, req.cancel_flag)) {
            close_socket(fd);
            if (reused && attempt == 0) {
                res.error.clear();
                continue;
            }
            res.latency_ms = elapsed_ms(t0);
            return res;
        }

        std::string raw;
        raw.reserve(8192);
        size_t hdr_end = std::string::npos;
        bool retry_fresh = false;

        while (hdr_end == std::string::npos) {
            const int n = recv_once_timeout(fd, tmp.data(), tmp.size(), req.read_timeout_ms, res.error, req.cancel_flag);
            if (n < 0) {
                close_socket(fd);
                if (reused && attempt == 0 && raw.empty() && n != -2) {
                    res.error.clear();
                    retry_fresh = true;
                    break;
                }
                res.latency_ms = elapsed_ms(t0);
                return res;
            }
            if (n == 0) {
                close_socket(fd);
                if (reused && attempt == 0 && raw.empty()) {
                    res.error.clear();
                    retry_fresh = true;
                    break;
                }
                res.error = "EOF before upstream response headers";
                res.latency_ms = elapsed_ms(t0);
                return res;
            }
            res.wire_bytes_recv += static_cast<uint64_t>(n);
            res.raw_bytes_recv   = res.wire_bytes_recv;
            raw.append(tmp.data(), static_cast<size_t>(n));
            hdr_end = raw.find("\r\n\r\n");
            if (raw.size() > 262144 && hdr_end == std::string::npos) {
                res.error = "upstream response headers too large";
                close_socket(fd);
                res.latency_ms = elapsed_ms(t0);
                return res;
            }
        }
        if (retry_fresh) continue;

        ParsedHttpResponseHead head;
        if (!parse_http_response_head(raw.substr(0, hdr_end), head, res.error)) {
            close_socket(fd);
            res.latency_ms = elapsed_ms(t0);
            return res;
        }
        res.headers_received = true;
        res.status_code      = head.status_code;
        res.content_type     = head.content_type;

        const bool is_sse = (to_lower(head.content_type).find("text/event-stream") != std::string::npos);
        if (on_headers && !on_headers(head.status_code, head.content_type, is_sse)) {
            res.aborted_by_cb = true;
            close_socket(fd);
            res.latency_ms = elapsed_ms(t0);
            return res;
        }

        std::string remainder = raw.substr(hdr_end + 4);

        if (head.is_chunked) {
            bool clean_boundary = false;
            const bool ok = stream_chunked_response(fd, remainder, req.read_timeout_ms, on_chunk,
                                                    res.aborted_by_cb, clean_boundary,
                                                    res.wire_bytes_recv, res.error, req.cancel_flag);
            res.raw_bytes_recv = res.wire_bytes_recv;
            if (ok && req.keep_alive && !head.connection_close && !res.aborted_by_cb && clean_boundary) {
                HttpKeepAlivePool::global().release(url.host, url.port, fd);
            } else {
                close_socket(fd);
            }
            res.transport_ok = ok;
            res.latency_ms = elapsed_ms(t0);
            return res;
        }

        if (head.has_content_length) {
            size_t remaining = head.content_length;
            const bool has_extra = (remainder.size() > remaining);
            if (!remainder.empty() && remaining > 0) {
                const size_t take = std::min(remaining, remainder.size());
                if (!on_chunk(remainder.data(), take)) {
                    res.aborted_by_cb = true;
                    close_socket(fd);
                    res.latency_ms = elapsed_ms(t0);
                    return res;
                }
                remaining -= take;
            }
            while (remaining > 0) {
                const size_t want = std::min(remaining, tmp.size());
                const int n = recv_once_timeout(fd, tmp.data(), want, req.read_timeout_ms, res.error, req.cancel_flag);
                if (n < 0) {
                    close_socket(fd);
                    res.latency_ms = elapsed_ms(t0);
                    return res;
                }
                if (n == 0) {
                    res.error = "truncated upstream stream";
                    close_socket(fd);
                    res.latency_ms = elapsed_ms(t0);
                    return res;
                }
                res.wire_bytes_recv += static_cast<uint64_t>(n);
                res.raw_bytes_recv   = res.wire_bytes_recv;
                if (!on_chunk(tmp.data(), static_cast<size_t>(n))) {
                    res.aborted_by_cb = true;
                    close_socket(fd);
                    res.latency_ms = elapsed_ms(t0);
                    return res;
                }
                remaining -= static_cast<size_t>(n);
            }
            if (req.keep_alive && !head.connection_close && !has_extra) {
                HttpKeepAlivePool::global().release(url.host, url.port, fd);
            } else {
                close_socket(fd);
            }
            res.transport_ok = true;
            res.latency_ms = elapsed_ms(t0);
            return res;
        }

        // Raw streaming until EOF (standard for identity SSE with Connection: close)
        if (!remainder.empty()) {
            if (!on_chunk(remainder.data(), remainder.size())) {
                res.aborted_by_cb = true;
                close_socket(fd);
                res.latency_ms = elapsed_ms(t0);
                return res;
            }
        }
        while (true) {
            const int n = recv_once_timeout(fd, tmp.data(), tmp.size(), req.read_timeout_ms, res.error, req.cancel_flag);
            if (n < 0) {
                close_socket(fd);
                res.latency_ms = elapsed_ms(t0);
                return res;
            }
            if (n == 0) break;
            res.wire_bytes_recv += static_cast<uint64_t>(n);
            res.raw_bytes_recv   = res.wire_bytes_recv;
            if (!on_chunk(tmp.data(), static_cast<size_t>(n))) {
                res.aborted_by_cb = true;
                close_socket(fd);
                res.latency_ms = elapsed_ms(t0);
                return res;
            }
        }
        close_socket(fd);
        res.transport_ok = true;
        res.latency_ms = elapsed_ms(t0);
        return res;
    }

    res.latency_ms = elapsed_ms(t0);
    return res;
}

// ---------------------------------------------------------------------------
// Config Parsing
// ---------------------------------------------------------------------------
const char* strategy_to_string(RoutingStrategy s) {
    switch (s) {
        case RoutingStrategy::LeastBusy:  return "least_busy";
        case RoutingStrategy::Priority:   return "priority";
        case RoutingStrategy::RoundRobin: return "round_robin";
        case RoutingStrategy::Fastest:    return "fastest";
    }
    return "least_busy";
}

RoutingStrategy strategy_from_string(const std::string& s) {
    const std::string low = to_lower(trim_ws(s));
    if (low == "priority")    return RoutingStrategy::Priority;
    if (low == "round_robin" || low == "round-robin" || low == "rr") return RoutingStrategy::RoundRobin;
    if (low == "fastest" || low == "speed" || low == "ewma") return RoutingStrategy::Fastest;
    return RoutingStrategy::LeastBusy;
}

bool parse_team_config_json(const std::string& json_text, TeamConfig& out_cfg, std::string* out_err) {
    auto set_err = [&](const std::string& msg) {
        if (out_err) *out_err = msg;
        return false;
    };

    size_t pos = 0;
    while (pos < json_text.size() && std::isspace(static_cast<unsigned char>(json_text[pos]))) ++pos;
    if (pos >= json_text.size() || json_text[pos] != '{') {
        return set_err("team config must be a JSON object");
    }

    TeamConfig cfg;
    cfg.team_name              = get_json_str(json_text, "team_name", "strix-team");
    cfg.default_strategy       = strategy_from_string(get_json_str(json_text, "default_strategy", "least_busy"));
    cfg.default_neuralese      = strix::neuralese::parse_neuralese_mode(get_json_str(json_text, "default_neuralese", "off"));
    cfg.unhealthy_cooldown_sec = std::max(1, static_cast<int>(get_json_num(json_text, "unhealthy_cooldown_sec", 15.0)));

    // Optional top-level "security": { "psk_file": "...", "psk_env": "STRIX_CLUSTER_KEY", "compress": true }
    std::string sec_raw;
    if (find_top_level_value(json_text, "security", sec_raw) && !sec_raw.empty() && sec_raw[0] == '{') {
        cfg.security.psk_file = trim_ws(get_json_str(sec_raw, "psk_file", ""));
        cfg.security.psk_env  = trim_ws(get_json_str(sec_raw, "psk_env", ""));
        cfg.security.compress = get_json_bool(sec_raw, "compress", true);
        std::string psk_err;
        if (!load_psk_from_spec(cfg.security.psk_file, cfg.security.psk_env, cfg.security.psk, &psk_err)) {
            return set_err(psk_err);
        }
    }

    std::string members_raw;
    if (!find_top_level_value(json_text, "members", members_raw) || members_raw.empty() || members_raw[0] != '[') {
        return set_err("team config missing required 'members' array");
    }

    std::unordered_set<std::string> seen_ids;
    size_t cur = 1;
    while (cur < members_raw.size()) {
        while (cur < members_raw.size() &&
               (std::isspace(static_cast<unsigned char>(members_raw[cur])) || members_raw[cur] == ',')) {
            ++cur;
        }
        if (cur >= members_raw.size() || members_raw[cur] == ']') break;
        if (members_raw[cur] != '{') {
            return set_err("each entry in 'members' must be a JSON object");
        }
        const size_t end_obj = find_matching_delim(members_raw, cur, '{', '}');
        if (end_obj == std::string::npos) {
            return set_err("unterminated member object in team config");
        }
        const std::string item = members_raw.substr(cur, end_obj - cur + 1);
        cur = end_obj + 1;

        TeamMemberConfig m;
        m.id              = trim_ws(get_json_str(item, "id"));
        m.role            = trim_ws(get_json_str(item, "role", "worker"));
        m.aliases         = get_json_str_array(item, "aliases");
        m.backend         = to_lower(trim_ws(get_json_str(item, "backend", "http")));
        m.base_url        = trim_ws(get_json_str(item, "base_url"));
        m.model           = trim_ws(get_json_str(item, "model"));
        m.api_key         = expand_env_secret(trim_ws(get_json_str(item, "api_key")));
        m.description     = get_json_str(item, "description");
        m.max_concurrency     = std::max(1, static_cast<int>(get_json_num(item, "max_concurrency", 1.0)));
        m.timeout_sec         = std::max(1, static_cast<int>(get_json_num(item, "timeout_sec", 300.0)));
        m.startup_timeout_sec = std::max(1, static_cast<int>(get_json_num(item, "startup_timeout_sec", 60.0)));
        m.priority            = static_cast<int>(get_json_num(item, "priority", 10.0));
        m.enabled             = get_json_bool(item, "enabled", true);
        m.compress        = cfg.security.compress;

        // Per-member optional security override (direct fields or nested "security" object)
        m.psk_file = trim_ws(get_json_str(item, "psk_file", ""));
        m.psk_env  = trim_ws(get_json_str(item, "psk_env", ""));
        bool has_m_compress = false;
        const bool m_comp = get_json_bool(item, "compress", m.compress, &has_m_compress);
        if (has_m_compress) m.compress = m_comp;

        std::string msec_raw;
        if (find_top_level_value(item, "security", msec_raw) && !msec_raw.empty() && msec_raw[0] == '{') {
            const std::string pf = trim_ws(get_json_str(msec_raw, "psk_file", ""));
            const std::string pe = trim_ws(get_json_str(msec_raw, "psk_env", ""));
            if (!pf.empty()) m.psk_file = pf;
            if (!pe.empty()) m.psk_env  = pe;
            bool has_sc = false;
            const bool sc = get_json_bool(msec_raw, "compress", m.compress, &has_sc);
            if (has_sc) m.compress = sc;
        }

        if (!m.psk_file.empty() || !m.psk_env.empty()) {
            std::string psk_err;
            if (!load_psk_from_spec(m.psk_file, m.psk_env, m.psk, &psk_err)) {
                return set_err("member '" + m.id + "': " + psk_err);
            }
        } else if (cfg.security.psk.valid) {
            m.psk = cfg.security.psk;
        }

        if (m.id.empty()) {
            return set_err("team member missing non-empty 'id'");
        }
        if (!seen_ids.insert(to_lower(m.id)).second) {
            return set_err("duplicate team member id: " + m.id);
        }
        if (m.backend != "local" && m.backend != "http" && m.backend != "strixs") {
            return set_err("member '" + m.id + "' has invalid backend '" + m.backend
                           + "' (expected 'local', 'http', or 'strixs')");
        }
        if (m.backend != "local") {
            const ParsedUrl u = parse_http_url(m.base_url);
            if (!u.valid) {
                return set_err("member '" + m.id + "' has invalid base_url (expected http:// or strixs://): '"
                               + m.base_url + "'");
            }
            if (u.is_strixs() && m.backend == "http") {
                m.backend = "strixs";
            }
        }
        cfg.members.push_back(std::move(m));
    }

    if (cfg.members.empty()) {
        return set_err("team config 'members' array must contain at least one member");
    }

    out_cfg = std::move(cfg);
    return true;
}

bool load_team_config_file(const std::string& path, TeamConfig& out_cfg, std::string* out_err) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs.is_open()) {
        if (out_err) *out_err = "failed to open team config file: " + path;
        return false;
    }
    std::ostringstream oss;
    oss << ifs.rdbuf();
    return parse_team_config_json(oss.str(), out_cfg, out_err);
}

// ---------------------------------------------------------------------------
// TeamRouter Implementation
// ---------------------------------------------------------------------------
struct TeamRouter::MemberState {
    TeamMemberConfig                      config;
    int                                   in_flight               = 0;
    uint64_t                              total_requests          = 0;
    uint64_t                              errors                  = 0;
    double                                last_latency_ms         = 0.0;
    double                                total_latency_ms        = 0.0;
    uint64_t                              completed_requests      = 0;
    double                                ewma_latency_ms         = 0.0;
    double                                ewma_tok_s              = 0.0;
    uint64_t                              total_completion_tokens = 0;
    uint64_t                              raw_bytes_tx            = 0;
    uint64_t                              wire_bytes_tx           = 0;
    uint64_t                              raw_bytes_rx            = 0;
    uint64_t                              wire_bytes_rx           = 0;
    std::chrono::steady_clock::time_point unhealthy_until{};
    bool                                  warm                    = true;
    std::string                           health_status;
    std::string                           loaded_model;
    std::string                           last_error;
};

TeamRouter::Lease::Lease(TeamRouter*                  router,
                         std::shared_ptr<MemberState> state,
                         RouteDecision                decision,
                         std::string                  affinity_key)
    : router_(router),
      state_(std::move(state)),
      decision_(std::move(decision)),
      affinity_key_(std::move(affinity_key)) {}

TeamRouter::Lease::~Lease() {
    if (!finished_ && router_ && state_) {
        router_->release_lease(state_, affinity_key_, /*ok=*/false, 0.0, "aborted",
                               /*mark_unhealthy_on_fail=*/false, 0);
    }
}

TeamRouter::Lease::Lease(Lease&& other) noexcept
    : router_(other.router_),
      state_(std::move(other.state_)),
      decision_(std::move(other.decision_)),
      affinity_key_(std::move(other.affinity_key_)),
      finished_(other.finished_) {
    other.router_   = nullptr;
    other.finished_ = true;
}

TeamRouter::Lease& TeamRouter::Lease::operator=(Lease&& other) noexcept {
    if (this != &other) {
        if (!finished_ && router_ && state_) {
            router_->release_lease(state_, affinity_key_, false, 0.0, "aborted", false, 0);
        }
        router_       = other.router_;
        state_        = std::move(other.state_);
        decision_     = std::move(other.decision_);
        affinity_key_ = std::move(other.affinity_key_);
        finished_     = other.finished_;
        other.router_   = nullptr;
        other.finished_ = true;
    }
    return *this;
}

void TeamRouter::Lease::record_wire_stats(uint64_t raw_tx, uint64_t wire_tx,
                                          uint64_t raw_rx, uint64_t wire_rx) {
    if (router_ && state_) {
        router_->record_wire_stats_internal(state_, raw_tx, wire_tx, raw_rx, wire_rx);
    }
}

void TeamRouter::Lease::finish(bool               ok,
                               double             latency_ms,
                               const std::string& error_msg,
                               bool               mark_unhealthy_on_fail,
                               int                completion_tokens) {
    if (finished_ || !router_ || !state_) return;
    finished_ = true;
    router_->release_lease(state_, affinity_key_, ok, latency_ms, error_msg,
                           mark_unhealthy_on_fail, completion_tokens);
}

void TeamRouter::set_default_link_psk(const strix::link::Psk& psk, bool compress) {
    std::lock_guard<std::mutex> lock(mu_);
    fallback_psk_      = psk;
    fallback_compress_ = compress;
}

strix::link::Psk TeamRouter::effective_link_psk(const TeamMemberConfig& member) const {
    if (member.psk.valid) return member.psk;
    std::lock_guard<std::mutex> lock(mu_);
    if (config_.security.psk.valid) return config_.security.psk;
    if (fallback_psk_.valid) return fallback_psk_;
    return strix::link::Psk{};
}

strix::link::Psk TeamRouter::cluster_link_psk() const {
    std::lock_guard<std::mutex> lock(mu_);
    if (config_.security.psk.valid) return config_.security.psk;
    if (fallback_psk_.valid) return fallback_psk_;
    return strix::link::Psk{};
}

bool TeamRouter::load_from_file(const std::string& path, std::string* out_err) {
    TeamConfig cfg;
    if (!load_team_config_file(path, cfg, out_err)) {
        return false;
    }
    std::lock_guard<std::mutex> lock(mu_);
    std::unordered_map<std::string, std::shared_ptr<MemberState>> existing;
    for (const auto& st : states_) {
        existing[to_lower(st->config.id)] = st;
    }

    std::vector<std::shared_ptr<MemberState>> next_states;
    next_states.reserve(cfg.members.size());
    for (const auto& m : cfg.members) {
        auto it = existing.find(to_lower(m.id));
        if (it != existing.end()) {
            it->second->config = m;
            // Reset unhealthy state on explicit reload so operators can recover immediately
            it->second->unhealthy_until = std::chrono::steady_clock::time_point{};
            it->second->last_error.clear();
            next_states.push_back(it->second);
        } else {
            auto st = std::make_shared<MemberState>();
            st->config = m;
            next_states.push_back(std::move(st));
        }
    }

    config_      = std::move(cfg);
    states_      = std::move(next_states);
    config_path_ = path;
    enabled_     = true;
    return true;
}

bool TeamRouter::load_from_json(const std::string& json_text, std::string* out_err) {
    TeamConfig cfg;
    if (!parse_team_config_json(json_text, cfg, out_err)) {
        return false;
    }
    std::lock_guard<std::mutex> lock(mu_);
    std::unordered_map<std::string, std::shared_ptr<MemberState>> existing;
    for (const auto& st : states_) {
        existing[to_lower(st->config.id)] = st;
    }
    std::vector<std::shared_ptr<MemberState>> next_states;
    next_states.reserve(cfg.members.size());
    for (const auto& m : cfg.members) {
        auto it = existing.find(to_lower(m.id));
        if (it != existing.end()) {
            it->second->config = m;
            it->second->unhealthy_until = std::chrono::steady_clock::time_point{};
            it->second->last_error.clear();
            next_states.push_back(it->second);
        } else {
            auto st = std::make_shared<MemberState>();
            st->config = m;
            next_states.push_back(std::move(st));
        }
    }
    config_  = std::move(cfg);
    states_  = std::move(next_states);
    enabled_ = true;
    return true;
}

bool TeamRouter::reload(const std::string& override_path, std::string* out_err) {
    std::string target;
    {
        std::lock_guard<std::mutex> lock(mu_);
        target = override_path.empty() ? config_path_ : override_path;
    }
    if (target.empty()) {
        if (out_err) *out_err = "no team config file path configured";
        return false;
    }
    return load_from_file(target, out_err);
}

bool TeamRouter::enabled() const {
    std::lock_guard<std::mutex> lock(mu_);
    return enabled_;
}

std::string TeamRouter::config_path() const {
    std::lock_guard<std::mutex> lock(mu_);
    return config_path_;
}

std::string TeamRouter::team_name() const {
    std::lock_guard<std::mutex> lock(mu_);
    return config_.team_name;
}

RoutingStrategy TeamRouter::default_strategy() const {
    std::lock_guard<std::mutex> lock(mu_);
    return config_.default_strategy;
}

strix::neuralese::NeuraleseMode TeamRouter::default_neuralese() const {
    std::lock_guard<std::mutex> lock(mu_);
    return config_.default_neuralese;
}

namespace {

bool fastest_better(const std::shared_ptr<TeamRouter::MemberState>& a,
                    const std::shared_ptr<TeamRouter::MemberState>& b) {
    auto load_ratio = [](const std::shared_ptr<TeamRouter::MemberState>& s) {
        return static_cast<double>(s->in_flight) / static_cast<double>(std::max(1, s->config.max_concurrency));
    };
    const double la = load_ratio(a);
    const double lb = load_ratio(b);
    if (std::fabs(la - lb) > 1e-9) return la < lb;

    const bool a_has_tok = (a->ewma_tok_s > 0.0);
    const bool b_has_tok = (b->ewma_tok_s > 0.0);
    if (a_has_tok && b_has_tok) {
        if (std::fabs(a->ewma_tok_s - b->ewma_tok_s) > 1e-6) {
            return a->ewma_tok_s > b->ewma_tok_s;
        }
    }

    const bool a_has_lat = (a->ewma_latency_ms > 0.0);
    const bool b_has_lat = (b->ewma_latency_ms > 0.0);
    if (a_has_lat && b_has_lat) {
        if (std::fabs(a->ewma_latency_ms - b->ewma_latency_ms) > 1e-6) {
            return a->ewma_latency_ms < b->ewma_latency_ms;
        }
    }

    const bool a_measured = a_has_tok || a_has_lat;
    const bool b_measured = b_has_tok || b_has_lat;
    if (a_measured != b_measured) return a_measured;

    if (a->config.priority != b->config.priority) return a->config.priority < b->config.priority;
    return a->in_flight < b->in_flight;
}

} // namespace

std::shared_ptr<TeamRouter::MemberState> TeamRouter::select_best_candidate_locked(
    const std::vector<std::shared_ptr<MemberState>>& candidates,
    const std::string&                               affinity_key,
    const std::unordered_set<std::string>&           excluded_ids,
    std::chrono::steady_clock::time_point            now,
    std::string&                                     out_matched_by,
    bool                                             force_fastest) {
    std::vector<std::shared_ptr<MemberState>> healthy;
    std::vector<std::shared_ptr<MemberState>> unhealthy;
    healthy.reserve(candidates.size());

    for (const auto& st : candidates) {
        if (!st->config.enabled) continue;
        if (excluded_ids.count(st->config.id) > 0) continue;
        if (now >= st->unhealthy_until) {
            healthy.push_back(st);
        } else {
            unhealthy.push_back(st);
        }
    }

    if (healthy.empty()) {
        // Only fall back to an unhealthy member if caller hasn't already tried & failed something in this loop
        if (unhealthy.empty() || !excluded_ids.empty()) {
            return nullptr;
        }
        auto best_unhealthy = std::min_element(
            unhealthy.begin(), unhealthy.end(),
            [](const auto& a, const auto& b) { return a->unhealthy_until < b->unhealthy_until; });
        return *best_unhealthy;
    }

    // 1. Sticky agent / prefix affinity: reuse last member if healthy AND idle/available
    // (prefer warm peers over sleeping peers when another healthy idle warm peer exists).
    bool any_warm_idle = false;
    for (const auto& st : healthy) {
        if (st->warm && st->in_flight < st->config.max_concurrency) {
            any_warm_idle = true;
            break;
        }
    }
    if (!affinity_key.empty()) {
        auto it = sticky_map_.find(affinity_key);
        if (it != sticky_map_.end()) {
            for (const auto& st : healthy) {
                if (st->config.id == it->second && st->in_flight < st->config.max_concurrency &&
                    (st->warm || !any_warm_idle)) {
                    out_matched_by = "sticky";
                    return st;
                }
            }
        }
    }

    // 2. Prefer healthy members with available capacity (in_flight < max_concurrency),
    // preferring already-warm peers over sleeping lazy-load peers.
    std::vector<std::shared_ptr<MemberState>> avail;
    std::vector<std::shared_ptr<MemberState>> warm_avail;
    avail.reserve(healthy.size());
    warm_avail.reserve(healthy.size());
    for (const auto& st : healthy) {
        if (st->in_flight < st->config.max_concurrency) {
            avail.push_back(st);
            if (st->warm) warm_avail.push_back(st);
        }
    }

    const auto& pool = !warm_avail.empty() ? warm_avail : (!avail.empty() ? avail : healthy);

    if (force_fastest || config_.default_strategy == RoutingStrategy::Fastest) {
        return *std::min_element(pool.begin(), pool.end(), fastest_better);
    }

    if (config_.default_strategy == RoutingStrategy::RoundRobin) {
        const size_t idx = static_cast<size_t>(rr_cursor_++ % pool.size());
        return pool[idx];
    }

    auto load_ratio = [](const std::shared_ptr<MemberState>& s) {
        return static_cast<double>(s->in_flight) / static_cast<double>(std::max(1, s->config.max_concurrency));
    };

    if (config_.default_strategy == RoutingStrategy::Priority && !avail.empty()) {
        return *std::min_element(pool.begin(), pool.end(), [&](const auto& a, const auto& b) {
            if (a->config.priority != b->config.priority) return a->config.priority < b->config.priority;
            const double la = load_ratio(a);
            const double lb = load_ratio(b);
            if (la != lb) return la < lb;
            return a->in_flight < b->in_flight;
        });
    }

    // Default LeastBusy (and fallback when all healthy members are busy):
    // Lowest load ratio first, tie-breaking by lowest priority (so idle pool prefers highest-priority member!).
    return *std::min_element(pool.begin(), pool.end(), [&](const auto& a, const auto& b) {
        const double la = load_ratio(a);
        const double lb = load_ratio(b);
        if (la != lb) return la < lb;
        if (a->config.priority != b->config.priority) return a->config.priority < b->config.priority;
        return a->in_flight < b->in_flight;
    });
}

TeamRouter::Lease TeamRouter::acquire_route(const std::string&                     requested_model,
                                            const std::string&                     affinity_key,
                                            const std::unordered_set<std::string>& excluded_ids,
                                            bool                                   fallback_to_local) {
    std::lock_guard<std::mutex> lock(mu_);
    if (!enabled_ || states_.empty()) {
        return Lease{};
    }

    const auto now = std::chrono::steady_clock::now();
    const std::string req = trim_ws(requested_model);
    const std::string req_low = to_lower(req);

    auto make_lease = [&](const std::shared_ptr<MemberState>& st,
                          bool                                allow_failover,
                          const std::string&                  matched_by) -> Lease {
        if (!st) return Lease{};
        st->in_flight++;
        st->total_requests++;
        RouteDecision d;
        d.found          = true;
        d.allow_failover = allow_failover;
        d.member_warm    = st->warm;
        d.member         = st->config;
        d.matched_by     = matched_by;
        return Lease(this, st, std::move(d), affinity_key);
    };

    // 0. Explicit "fastest" routing (e.g., synthesizer: "fastest" or model: "fastest")
    if (req_low == "fastest") {
        std::string matched_by = "fastest";
        auto st = select_best_candidate_locked(states_, affinity_key, excluded_ids, now, matched_by,
                                               /*force_fastest=*/true);
        return make_lease(st, /*allow_failover=*/true, matched_by);
    }

    // 1. Pool / auto routing ("team", "swarm", "auto", or empty)
    if (req_low.empty() || req_low == "team" || req_low == "swarm" || req_low == "auto") {
        std::string matched_by = "pool";
        auto st = select_best_candidate_locked(states_, affinity_key, excluded_ids, now, matched_by);
        return make_lease(st, /*allow_failover=*/true, matched_by);
    }

    // Strip optional "team/" or "swarm/" prefix for direct ID lookup
    std::string stripped = req;
    if (req_low.compare(0, 5, "team/") == 0) {
        stripped = req.substr(5);
    } else if (req_low.compare(0, 6, "swarm/") == 0) {
        stripped = req.substr(6);
    }

    // 2. Direct member ID match (exact then case-insensitive)
    for (const auto& st : states_) {
        if (!st->config.enabled) continue;
        if (st->config.id == stripped || iequals(st->config.id, stripped)) {
            if (excluded_ids.count(st->config.id) > 0) return Lease{};
            return make_lease(st, /*allow_failover=*/false, "direct");
        }
    }

    // 3. Role match (supports "<role>" or "role/<role>")
    std::string role_query = req;
    if (req_low.compare(0, 5, "role/") == 0) {
        role_query = req.substr(5);
    }
    std::vector<std::shared_ptr<MemberState>> role_matches;
    for (const auto& st : states_) {
        if (!st->config.enabled) continue;
        if (iequals(st->config.role, role_query)) {
            role_matches.push_back(st);
        }
    }
    if (!role_matches.empty()) {
        std::string matched_by = "role";
        auto st = select_best_candidate_locked(role_matches, affinity_key, excluded_ids, now, matched_by);
        return make_lease(st, /*allow_failover=*/true, matched_by);
    }

    // 4. Alias match
    std::vector<std::shared_ptr<MemberState>> alias_matches;
    for (const auto& st : states_) {
        if (!st->config.enabled) continue;
        for (const auto& al : st->config.aliases) {
            if (iequals(al, req) || iequals(al, stripped)) {
                alias_matches.push_back(st);
                break;
            }
        }
    }
    if (!alias_matches.empty()) {
        std::string matched_by = "alias";
        auto st = select_best_candidate_locked(alias_matches, affinity_key, excluded_ids, now, matched_by);
        return make_lease(st, /*allow_failover=*/(alias_matches.size() > 1), matched_by);
    }

    // 5. Optional fallback to local member (preserves OpenAI client compatibility for arbitrary model IDs)
    if (fallback_to_local) {
        for (const auto& st : states_) {
            if (st->config.enabled && st->config.backend == "local" &&
                excluded_ids.count(st->config.id) == 0) {
                return make_lease(st, /*allow_failover=*/false, "local_fallback");
            }
        }
    }

    return Lease{};
}

TeamRouter::Lease TeamRouter::acquire_idle_fastest_route(const std::unordered_set<std::string>& excluded_ids) {
    std::lock_guard<std::mutex> lock(mu_);
    if (!enabled_ || states_.empty()) return Lease{};

    const auto now = std::chrono::steady_clock::now();
    std::vector<std::shared_ptr<MemberState>> idle_healthy;
    std::vector<std::shared_ptr<MemberState>> idle_warm;
    idle_healthy.reserve(states_.size());
    idle_warm.reserve(states_.size());
    for (const auto& st : states_) {
        if (!st->config.enabled) continue;
        if (excluded_ids.count(st->config.id) > 0) continue;
        if (now < st->unhealthy_until) continue;
        if (st->in_flight >= st->config.max_concurrency) continue;
        idle_healthy.push_back(st);
        if (st->warm) idle_warm.push_back(st);
    }
    if (idle_healthy.empty()) return Lease{};

    const auto& pool = !idle_warm.empty() ? idle_warm : idle_healthy;
    auto best = *std::min_element(pool.begin(), pool.end(), fastest_better);
    best->in_flight++;
    best->total_requests++;
    RouteDecision d;
    d.found          = true;
    d.allow_failover = false;
    d.member_warm    = best->warm;
    d.member         = best->config;
    d.matched_by     = "hedge";
    return Lease(this, best, std::move(d), "");
}

TeamRouter::Lease TeamRouter::acquire_preferred_idle_route(const std::string& preferred_id,
                                                             const std::string& affinity_key) {
    std::lock_guard<std::mutex> lock(mu_);
    if (!enabled_ || states_.empty()) return Lease{};

    std::string req = trim_ws(preferred_id);
    const std::string req_low = to_lower(req);
    if (req_low.compare(0, 5, "team/") == 0) req = req.substr(5);
    else if (req_low.compare(0, 6, "swarm/") == 0) req = req.substr(6);
    if (req.empty()) return Lease{};

    const auto now = std::chrono::steady_clock::now();
    for (const auto& st : states_) {
        if (!st->config.enabled) continue;
        if (!(st->config.id == req || iequals(st->config.id, req))) continue;
        if (now < st->unhealthy_until) return Lease{};
        if (st->in_flight >= std::max(1, st->config.max_concurrency)) return Lease{};

        st->in_flight++;
        st->total_requests++;
        RouteDecision d;
        d.found          = true;
        d.allow_failover = true;
        d.member_warm    = st->warm;
        d.member         = st->config;
        d.matched_by     = "preferred";
        return Lease(this, st, std::move(d), affinity_key);
    }
    return Lease{};
}

void TeamRouter::record_wire_stats_internal(const std::shared_ptr<MemberState>& state,
                                            uint64_t raw_tx, uint64_t wire_tx,
                                            uint64_t raw_rx, uint64_t wire_rx) {
    std::lock_guard<std::mutex> lock(mu_);
    state->raw_bytes_tx  += raw_tx;
    state->wire_bytes_tx += wire_tx;
    state->raw_bytes_rx  += raw_rx;
    state->wire_bytes_rx += wire_rx;
}

void TeamRouter::release_lease(const std::shared_ptr<MemberState>& state,
                               const std::string&                  affinity_key,
                               bool                                ok,
                               double                              latency_ms,
                               const std::string&                  error_msg,
                               bool                                mark_unhealthy_on_fail,
                               int                                 completion_tokens) {
    std::lock_guard<std::mutex> lock(mu_);
    if (state->in_flight > 0) {
        state->in_flight--;
    }
    const auto now = std::chrono::steady_clock::now();
    if (ok) {
        state->unhealthy_until = std::chrono::steady_clock::time_point{};
        state->warm            = true;
        state->health_status   = "ok";
        state->last_error.clear();
        state->last_latency_ms = latency_ms;
        state->total_latency_ms += latency_ms;
        state->completed_requests++;

        constexpr double kEwmaAlpha = 0.30;
        if (latency_ms > 0.0 && std::isfinite(latency_ms)) {
            if (state->ewma_latency_ms <= 0.0) {
                state->ewma_latency_ms = latency_ms;
            } else {
                state->ewma_latency_ms = kEwmaAlpha * latency_ms + (1.0 - kEwmaAlpha) * state->ewma_latency_ms;
            }
            if (completion_tokens > 0) {
                const double tok_s = static_cast<double>(completion_tokens) / (latency_ms / 1000.0);
                if (std::isfinite(tok_s) && tok_s > 0.0) {
                    if (state->ewma_tok_s <= 0.0) {
                        state->ewma_tok_s = tok_s;
                    } else {
                        state->ewma_tok_s = kEwmaAlpha * tok_s + (1.0 - kEwmaAlpha) * state->ewma_tok_s;
                    }
                }
                state->total_completion_tokens += static_cast<uint64_t>(completion_tokens);
            }
        }

        if (!affinity_key.empty()) {
            if (sticky_map_.size() >= 4096) {
                sticky_map_.clear();
            }
            sticky_map_[affinity_key] = state->config.id;
        }
    } else {
        state->errors++;
        if (!error_msg.empty()) {
            state->last_error = error_msg;
        }
        if (mark_unhealthy_on_fail && state->config.backend != "local") {
            state->unhealthy_until = now + std::chrono::seconds(std::max(1, config_.unhealthy_cooldown_sec));
        }
    }
}

void TeamRouter::mark_member_health(const std::string& member_id,
                                    bool               healthy,
                                    const std::string& error_msg,
                                    int                cooldown_sec_override) {
    std::lock_guard<std::mutex> lock(mu_);
    const auto now = std::chrono::steady_clock::now();
    for (const auto& st : states_) {
        if (iequals(st->config.id, member_id)) {
            if (healthy) {
                st->unhealthy_until = std::chrono::steady_clock::time_point{};
                st->last_error.clear();
            } else {
                const int cd = (cooldown_sec_override > 0) ? cooldown_sec_override : std::max(1, config_.unhealthy_cooldown_sec);
                st->unhealthy_until = now + std::chrono::seconds(cd);
                st->last_error = error_msg;
            }
            break;
        }
    }
}

void TeamRouter::mark_member_warm(const std::string& member_id,
                                  bool               warm,
                                  const std::string& loaded_model) {
    std::lock_guard<std::mutex> lock(mu_);
    for (const auto& st : states_) {
        if (iequals(st->config.id, member_id)) {
            st->warm          = warm;
            st->health_status = warm ? "ok" : "sleeping";
            st->loaded_model  = warm ? loaded_model : "";
            break;
        }
    }
}

int TeamRouter::effective_read_timeout_ms(const RouteDecision& decision) {
    const int base_sec = std::max(1, decision.member.timeout_sec);
    if (!decision.member_warm) {
        const int cold_sec = std::max(base_sec, std::max(1, decision.member.startup_timeout_sec));
        return cold_sec * 1000;
    }
    return base_sec * 1000;
}

void TeamRouter::probe_all_members(int connect_timeout_ms, int read_timeout_ms) {
    std::vector<std::shared_ptr<MemberState>> to_probe;
    {
        std::lock_guard<std::mutex> lock(mu_);
        for (const auto& st : states_) {
            if (st->config.enabled) {
                to_probe.push_back(st);
            }
        }
    }

    std::vector<std::thread> threads;
    threads.reserve(to_probe.size());
    for (const auto& st : to_probe) {
        if (st->config.backend == "local") {
            mark_member_health(st->config.id, true);
            continue;
        }
        TeamMemberConfig cfg = st->config;
        strix::link::Psk psk = effective_link_psk(cfg);
        threads.emplace_back([this, cfg = std::move(cfg), psk = std::move(psk), connect_timeout_ms, read_timeout_ms]() {
            HttpRequest hreq;
            hreq.method             = "GET";
            hreq.base_url           = cfg.base_url;
            hreq.path               = "/health";
            hreq.bearer_token       = cfg.api_key;
            hreq.connect_timeout_ms = connect_timeout_ms;
            hreq.read_timeout_ms    = read_timeout_ms;
            hreq.link_psk           = psk.valid ? &psk : nullptr;
            hreq.link_compress      = cfg.compress;

            HttpResponse hres = http_request(hreq);
            if (hres.transport_ok && hres.status_code == 404) {
                // Fallback for OpenAI-compatible servers that expose /v1/models instead of /health
                hreq.path = "/v1/models";
                hres = http_request(hreq);
            }
            if (hres.transport_ok && hres.status_code >= 200 && hres.status_code < 400) {
                const std::string status_low = to_lower(trim_ws(get_json_str(hres.body, "status", "")));
                bool warm_found = false;
                const bool warm_val = get_json_bool(hres.body, "warm", true, &warm_found);
                const bool is_sleeping_or_loading =
                    (status_low == "sleeping" || status_low == "loading" || (warm_found && !warm_val));
                const std::string loaded_model = is_sleeping_or_loading
                    ? ""
                    : get_json_str(hres.body, "loaded_model", "");
                const std::string hstatus = status_low.empty()
                    ? (is_sleeping_or_loading ? "sleeping" : "ok")
                    : status_low;

                std::lock_guard<std::mutex> lock(mu_);
                for (const auto& s : states_) {
                    if (iequals(s->config.id, cfg.id)) {
                        s->unhealthy_until = std::chrono::steady_clock::time_point{};
                        s->warm            = !is_sleeping_or_loading;
                        s->health_status   = hstatus;
                        s->loaded_model    = loaded_model;
                        s->last_error.clear();
                        if (s->completed_requests == 0) {
                            s->last_latency_ms = hres.latency_ms;
                        }
                        s->raw_bytes_tx  += hres.raw_bytes_sent;
                        s->wire_bytes_tx += hres.wire_bytes_sent;
                        s->raw_bytes_rx  += hres.raw_bytes_recv;
                        s->wire_bytes_rx += hres.wire_bytes_recv;
                        break;
                    }
                }
            } else {
                const std::string err = !hres.transport_ok
                    ? hres.error
                    : ("HTTP " + std::to_string(hres.status_code));
                mark_member_health(cfg.id, false, "probe failed: " + err);
            }
        });
    }
    for (auto& t : threads) {
        if (t.joinable()) t.join();
    }
}

std::vector<MemberStatusSnapshot> TeamRouter::status_snapshot() const {
    std::lock_guard<std::mutex> lock(mu_);
    const auto now = std::chrono::steady_clock::now();
    std::vector<MemberStatusSnapshot> out;
    out.reserve(states_.size());
    for (const auto& st : states_) {
        MemberStatusSnapshot snap;
        snap.config          = st->config;
        snap.transport       = member_transport_label(st->config);
        snap.healthy         = (now >= st->unhealthy_until);
        snap.warm            = st->warm;
        snap.health_status   = st->health_status;
        snap.loaded_model    = st->loaded_model;
        snap.in_flight       = st->in_flight;
        snap.total_requests  = st->total_requests;
        snap.errors          = st->errors;
        snap.last_latency_ms = st->last_latency_ms;
        snap.avg_latency_ms  = (st->completed_requests > 0)
            ? (st->total_latency_ms / static_cast<double>(st->completed_requests))
            : 0.0;
        snap.ewma_latency_ms = st->ewma_latency_ms;
        snap.ewma_tok_s      = st->ewma_tok_s;
        snap.raw_bytes_tx    = st->raw_bytes_tx;
        snap.wire_bytes_tx   = st->wire_bytes_tx;
        snap.raw_bytes_rx    = st->raw_bytes_rx;
        snap.wire_bytes_rx   = st->wire_bytes_rx;
        snap.wire_bytes_saved_pct = compute_wire_saved_pct(
            st->raw_bytes_tx, st->wire_bytes_tx, st->raw_bytes_rx, st->wire_bytes_rx);
        snap.cooldown_rem_ms = snap.healthy
            ? 0
            : std::chrono::duration_cast<std::chrono::milliseconds>(st->unhealthy_until - now).count();
        snap.last_error      = st->last_error;
        out.push_back(std::move(snap));
    }
    return out;
}

std::string TeamRouter::build_team_status_json() const {
    std::lock_guard<std::mutex> lock(mu_);
    const auto now = std::chrono::steady_clock::now();

    uint64_t sum_raw_tx = 0, sum_wire_tx = 0, sum_raw_rx = 0, sum_wire_rx = 0;
    for (const auto& st : states_) {
        sum_raw_tx  += st->raw_bytes_tx;
        sum_wire_tx += st->wire_bytes_tx;
        sum_raw_rx  += st->raw_bytes_rx;
        sum_wire_rx += st->wire_bytes_rx;
    }
    const double total_saved_pct = compute_wire_saved_pct(sum_raw_tx, sum_wire_tx, sum_raw_rx, sum_wire_rx);
    const bool has_cluster_psk = config_.security.psk.valid || fallback_psk_.valid;

    std::ostringstream oss;
    oss << "{\"enabled\":" << (enabled_ ? "true" : "false")
        << ",\"version\":\"" << STRIX_VERSION_STRING << "\""
        << ",\"abi_version\":" << STRIX_ABI_VERSION
        << ",\"team_name\":\"" << json_escape(config_.team_name) << "\""
        << ",\"config_path\":\"" << json_escape(config_path_) << "\""
        << ",\"default_strategy\":\"" << strategy_to_string(config_.default_strategy) << "\""
        << ",\"default_neuralese\":\"" << strix::neuralese::neuralese_mode_to_string(config_.default_neuralese) << "\""
        << ",\"unhealthy_cooldown_sec\":" << config_.unhealthy_cooldown_sec
        << ",\"secure_cluster_psk\":" << (has_cluster_psk ? "true" : "false")
        << ",\"wire_bytes_saved_pct\":" << format_fixed(total_saved_pct, 2)
        << ",\"members\":[";
    for (size_t i = 0; i < states_.size(); ++i) {
        const auto& st = states_[i];
        const bool healthy = (now >= st->unhealthy_until);
        const double avg_ms = (st->completed_requests > 0)
            ? (st->total_latency_ms / static_cast<double>(st->completed_requests))
            : 0.0;
        const double saved_pct = compute_wire_saved_pct(
            st->raw_bytes_tx, st->wire_bytes_tx, st->raw_bytes_rx, st->wire_bytes_rx);
        const int64_t cd_ms = healthy
            ? 0
            : std::chrono::duration_cast<std::chrono::milliseconds>(st->unhealthy_until - now).count();
        if (i > 0) oss << ",";
        oss << "{\"id\":\"" << json_escape(st->config.id) << "\""
            << ",\"role\":\"" << json_escape(st->config.role) << "\""
            << ",\"aliases\":[";
        for (size_t j = 0; j < st->config.aliases.size(); ++j) {
            if (j > 0) oss << ",";
            oss << "\"" << json_escape(st->config.aliases[j]) << "\"";
        }
        oss << "],\"backend\":\"" << json_escape(st->config.backend) << "\""
            << ",\"transport\":\"" << json_escape(member_transport_label(st->config)) << "\""
            << ",\"base_url\":\"" << json_escape(st->config.base_url) << "\""
            << ",\"model\":\"" << json_escape(st->config.model) << "\""
            << ",\"description\":\"" << json_escape(st->config.description) << "\""
            << ",\"enabled\":" << (st->config.enabled ? "true" : "false")
            << ",\"priority\":" << st->config.priority
            << ",\"healthy\":" << (healthy ? "true" : "false")
            << ",\"warm\":" << (st->warm ? "true" : "false")
            << ",\"health_status\":\"" << json_escape(st->health_status) << "\""
            << ",\"loaded_model\":\"" << json_escape(st->loaded_model) << "\""
            << ",\"in_flight\":" << st->in_flight
            << ",\"max_concurrency\":" << st->config.max_concurrency
            << ",\"timeout_sec\":" << st->config.timeout_sec
            << ",\"startup_timeout_sec\":" << st->config.startup_timeout_sec
            << ",\"total_requests\":" << st->total_requests
            << ",\"errors\":" << st->errors
            << ",\"last_latency_ms\":" << format_fixed(st->last_latency_ms, 2)
            << ",\"avg_latency_ms\":" << format_fixed(avg_ms, 2)
            << ",\"ewma_latency_ms\":" << format_fixed(st->ewma_latency_ms, 2)
            << ",\"ewma_tok_s\":" << format_fixed(st->ewma_tok_s, 2)
            << ",\"raw_bytes_tx\":" << st->raw_bytes_tx
            << ",\"wire_bytes_tx\":" << st->wire_bytes_tx
            << ",\"raw_bytes_rx\":" << st->raw_bytes_rx
            << ",\"wire_bytes_rx\":" << st->wire_bytes_rx
            << ",\"wire_bytes_saved_pct\":" << format_fixed(saved_pct, 2)
            << ",\"cooldown_rem_ms\":" << cd_ms
            << ",\"last_error\":\"" << json_escape(st->last_error) << "\"}";
    }
    oss << "]}";
    return oss.str();
}

std::string TeamRouter::build_models_json(const std::string& local_model_id) const {
    std::lock_guard<std::mutex> lock(mu_);
    std::vector<std::pair<std::string, std::string>> entries; // (id, owned_by)
    std::unordered_set<std::string> seen;

    auto add_entry = [&](const std::string& id, const std::string& owner) {
        if (id.empty()) return;
        const std::string key = to_lower(id);
        if (seen.insert(key).second) {
            entries.emplace_back(id, owner);
        }
    };

    add_entry(local_model_id, "glacier-strix");
    if (enabled_) {
        add_entry("team", "glacier-strix-team");
        add_entry("swarm", "glacier-strix-team");
        add_entry("auto", "glacier-strix-team");
        add_entry("fastest", "glacier-strix-team");
        for (const auto& st : states_) {
            if (!st->config.enabled) continue;
            add_entry(st->config.id, "glacier-strix-member:" + st->config.backend);
        }
        for (const auto& st : states_) {
            if (!st->config.enabled) continue;
            add_entry(st->config.role, "glacier-strix-role");
        }
    }

    std::ostringstream oss;
    oss << "{\"object\":\"list\",\"data\":[";
    for (size_t i = 0; i < entries.size(); ++i) {
        if (i > 0) oss << ",";
        oss << "{\"id\":\"" << json_escape(entries[i].first)
            << "\",\"object\":\"model\",\"created\":1733356800,\"owned_by\":\""
            << json_escape(entries[i].second) << "\"}";
    }
    oss << "]}";
    return oss.str();
}

// ---------------------------------------------------------------------------
// Parallel Fan-Out, NSL v1 Neuralese, Straggler Hedging & Synthesis:
// POST /v1/team/dispatch
// ---------------------------------------------------------------------------
namespace {

struct DispatchTaskSpec {
    std::string id;
    std::string target_member; // "auto", "fastest", member id, role, or alias
    std::string prefer_member; // soft preference when target_member is a pool target; falls back to target_member if busy/unhealthy
    std::string affinity_key;
    std::string chat_body;     // OpenAI chat completions JSON with stream=false
    bool        allow_hedge = false;
};

struct DispatchTaskResult {
    std::string id;
    std::string member;
    bool        ok                = false;
    bool        hedged            = false;
    double      latency_ms        = 0.0;
    std::string content;
    std::string compact_content;
    std::string reasoning_content;
    std::string usage_raw         = "{}";
    std::string error;
    int         prompt_tokens     = 0;
    int         completion_tokens = 0;
    uint64_t    raw_bytes_tx      = 0;
    uint64_t    wire_bytes_tx     = 0;
    uint64_t    raw_bytes_rx      = 0;
    uint64_t    wire_bytes_rx     = 0;
};

std::string build_task_chat_body(const std::string& task_obj,
                                 const std::string& messages_raw,
                                 int                override_max_tokens = -1) {
    std::ostringstream oss;
    oss << "{\"model\":\"auto\",\"messages\":" << messages_raw << ",\"stream\":false";

    if (override_max_tokens > 0) {
        oss << ",\"max_tokens\":" << override_max_tokens;
    }

    static const char* kPassthroughKeys[] = {
        "max_tokens", "max_completion_tokens", "temperature", "top_p", "top_k",
        "enable_thinking", "reasoning_effort", "chat_template_kwargs",
        "response_format", "tools", "tool_choice", "user"
    };
    for (const char* k : kPassthroughKeys) {
        if (override_max_tokens > 0 &&
            (std::strcmp(k, "max_tokens") == 0 || std::strcmp(k, "max_completion_tokens") == 0)) {
            continue;
        }
        std::string vraw;
        if (find_top_level_value(task_obj, k, vraw) && !vraw.empty()) {
            oss << ",\"" << k << "\":" << vraw;
        }
    }
    oss << "}";
    return oss.str();
}

bool is_pool_target(const std::string& t) {
    const std::string low = to_lower(trim_ws(t));
    return low.empty() || low == "auto" || low == "team" || low == "swarm" || low == "fastest";
}

} // namespace

std::pair<int, std::string> TeamRouter::dispatch(const std::string&           req_body,
                                                 const LocalChatFn&           local_fn,
                                                 const DispatchEventCallback& on_event) {
    if (!enabled()) {
        return {400, "{\"error\":{\"message\":\"Team router is not enabled\",\"type\":\"invalid_request_error\"}}"};
    }

    std::string tasks_raw;
    if (!find_top_level_value(req_body, "tasks", tasks_raw) || tasks_raw.empty() || tasks_raw[0] != '[') {
        return {400, "{\"error\":{\"message\":\"Missing or invalid 'tasks' array\",\"type\":\"invalid_request_error\"}}"};
    }

    const bool        do_synth     = get_json_bool(req_body, "synthesize", false);
    const std::string synthesizer  = get_json_str(req_body, "synthesizer", "lead");
    const std::string synth_prompt = get_json_str(
        req_body, "synthesis_prompt",
        "You are the team lead. Synthesize the following parallel specialist outputs into one clear, accurate, cohesive final response.");
    const int synth_max_tokens = static_cast<int>(get_json_num(req_body, "synthesis_max_tokens",
                                                               get_json_num(req_body, "max_tokens", -1.0)));
    const double synth_temp = get_json_num(req_body, "synthesis_temperature",
                                           get_json_num(req_body, "temperature", 0.2));
    const int hedge_ms = std::max(0, static_cast<int>(get_json_num(req_body, "hedge_ms", 0.0)));

    // Resolve Neuralese mode (per-request field overrides team.json default_neuralese)
    strix::neuralese::NeuraleseMode nsl_mode = default_neuralese();
    {
        std::string nsl_raw;
        if (find_top_level_value(req_body, "neuralese", nsl_raw) && !nsl_raw.empty()) {
            if (nsl_raw[0] == '\"') {
                size_t p = 0;
                nsl_mode = strix::neuralese::parse_neuralese_mode(parse_json_string(nsl_raw, p));
            } else {
                nsl_mode = strix::neuralese::parse_neuralese_mode(nsl_raw);
            }
        }
    }

    // First pass: parse raw task objects so we know task_count for NeuraleseMode::Auto
    struct RawTaskItem {
        std::string item_json;
        std::string msgs_raw;
    };
    std::vector<RawTaskItem> raw_items;
    size_t cur = 1;
    while (cur < tasks_raw.size()) {
        while (cur < tasks_raw.size() &&
               (std::isspace(static_cast<unsigned char>(tasks_raw[cur])) || tasks_raw[cur] == ',')) {
            ++cur;
        }
        if (cur >= tasks_raw.size() || tasks_raw[cur] == ']') break;
        if (tasks_raw[cur] != '{') {
            return {400, "{\"error\":{\"message\":\"Each item in 'tasks' must be a JSON object\",\"type\":\"invalid_request_error\"}}"};
        }
        const size_t end_obj = find_matching_delim(tasks_raw, cur, '{', '}');
        if (end_obj == std::string::npos) {
            return {400, "{\"error\":{\"message\":\"Unterminated task object\",\"type\":\"invalid_request_error\"}}"};
        }
        const std::string item = tasks_raw.substr(cur, end_obj - cur + 1);
        cur = end_obj + 1;

        std::string msgs_raw;
        if (!find_top_level_value(item, "messages", msgs_raw) || msgs_raw.empty() || msgs_raw[0] != '[') {
            return {400, "{\"error\":{\"message\":\"Each task must include a 'messages' array\",\"type\":\"invalid_request_error\"}}"};
        }
        raw_items.push_back(RawTaskItem{item, std::move(msgs_raw)});
    }

    if (raw_items.empty()) {
        return {400, "{\"error\":{\"message\":\"'tasks' array must not be empty\",\"type\":\"invalid_request_error\"}}"};
    }

    const bool nsl_active = strix::neuralese::should_enable_nsl(nsl_mode, do_synth, raw_items.size());

    std::vector<DispatchTaskSpec> specs;
    specs.reserve(raw_items.size());
    for (size_t idx = 0; idx < raw_items.size(); ++idx) {
        const auto& ri = raw_items[idx];
        DispatchTaskSpec spec;
        spec.id = get_json_str(ri.item_json, "id", "task-" + std::to_string(idx + 1));
        spec.target_member = get_json_str(ri.item_json, "member", "");
        if (spec.target_member.empty()) {
            spec.target_member = get_json_str(ri.item_json, "model", "auto");
        }
        spec.prefer_member = trim_ws(get_json_str(ri.item_json, "prefer_member", ""));
        spec.allow_hedge   = (hedge_ms > 0) && is_pool_target(spec.target_member);

        std::string msgs_effective = ri.msgs_raw;
        int override_max_tok = -1;
        if (nsl_active) {
            const int req_max = static_cast<int>(get_json_num(
                ri.item_json, "max_tokens",
                get_json_num(ri.item_json, "max_completion_tokens", -1.0)));
            override_max_tok = strix::neuralese::nsl_effective_max_tokens(req_max);
            msgs_effective = strix::neuralese::inject_nsl_into_messages_json(ri.msgs_raw, override_max_tok);
        }

        spec.chat_body    = build_task_chat_body(ri.item_json, msgs_effective, override_max_tok);
        spec.affinity_key = extract_affinity_key("", spec.chat_body);
        specs.push_back(std::move(spec));
    }

    auto run_single_call = [&](const std::string&                        target_member,
                               const std::string&                        affinity_key,
                               const std::string&                        chat_body,
                               Lease                                     initial_lease,
                               bool                                      fallback_auto_if_missing,
                               const std::shared_ptr<std::atomic<bool>>& cancel_flag) -> DispatchTaskResult {
        DispatchTaskResult out;
        const auto t_start = std::chrono::steady_clock::now();
        std::unordered_set<std::string> excluded;
        std::string effective_target = target_member;

        Lease lease = std::move(initial_lease);
        for (int attempt = 0; attempt < 16; ++attempt) {
            if (is_cancelled(cancel_flag)) {
                out.error = "cancelled";
                break;
            }
            if (!lease.valid()) {
                lease = acquire_route(effective_target, affinity_key, excluded, /*fallback_to_local=*/false);
                if (!lease.valid() && fallback_auto_if_missing && excluded.empty() && !iequals(effective_target, "auto")) {
                    effective_target = "auto";
                    lease = acquire_route("auto", affinity_key, excluded, /*fallback_to_local=*/false);
                }
            }
            if (!lease.valid()) {
                if (out.error.empty()) {
                    out.error = "no healthy member available for target '" + target_member + "'";
                }
                break;
            }

            const TeamMemberConfig member = lease.member();
            const bool can_failover = lease.decision().allow_failover;
            out.member = member.id;

            const std::string fwd_body = rewrite_json_model_field(chat_body, member.model);
            const auto t_attempt = std::chrono::steady_clock::now();

            if (member.backend == "local") {
                if (!local_fn) {
                    const double ms = elapsed_ms(t_attempt);
                    lease.finish(false, ms, "local backend handler not configured", false, 0);
                    out.error = "local backend handler not configured";
                    break;
                }
                const LocalChatResult lr = local_fn(fwd_body, member);
                const double ms = elapsed_ms(t_attempt);
                if (lr.ok && lr.status_code >= 200 && lr.status_code < 300) {
                    extract_chat_completion_fields(lr.response_json, out.content, out.reasoning_content,
                                                   out.usage_raw, out.error);
                    out.prompt_tokens     = extract_prompt_tokens(out.usage_raw);
                    out.completion_tokens = extract_completion_tokens(out.usage_raw, out.content);
                    out.ok = out.error.empty();
                    lease.finish(out.ok, ms, out.error, /*mark_unhealthy_on_fail=*/false, out.completion_tokens);
                } else {
                    const std::string err = !lr.error.empty()
                        ? lr.error
                        : ("local HTTP " + std::to_string(lr.status_code));
                    lease.finish(false, ms, err, /*mark_unhealthy_on_fail=*/false, 0);
                    out.error = err;
                }
                break;
            } else {
                const strix::link::Psk psk = effective_link_psk(member);
                HttpRequest hreq;
                hreq.method             = "POST";
                hreq.base_url           = member.base_url;
                hreq.path               = "/v1/chat/completions";
                hreq.body               = fwd_body;
                hreq.bearer_token       = member.api_key;
                hreq.connect_timeout_ms = 2000;
                hreq.read_timeout_ms    = effective_read_timeout_ms(lease.decision());
                hreq.link_psk           = psk.valid ? &psk : nullptr;
                hreq.link_compress      = member.compress;
                hreq.cancel_flag        = cancel_flag;

                const HttpResponse hres = http_request(hreq);
                out.raw_bytes_tx  += hres.raw_bytes_sent;
                out.wire_bytes_tx += hres.wire_bytes_sent;
                out.raw_bytes_rx  += hres.raw_bytes_recv;
                out.wire_bytes_rx += hres.wire_bytes_recv;
                lease.record_wire_stats(hres.raw_bytes_sent, hres.wire_bytes_sent,
                                        hres.raw_bytes_recv, hres.wire_bytes_recv);

                if (hres.cancelled || is_cancelled(cancel_flag)) {
                    lease.finish(false, hres.latency_ms, "cancelled", /*mark_unhealthy_on_fail=*/false, 0);
                    out.error = "cancelled";
                    break;
                }

                if (!hres.transport_ok || hres.status_code >= 500) {
                    const std::string err = !hres.transport_ok
                        ? hres.error
                        : ("upstream HTTP " + std::to_string(hres.status_code));
                    lease.finish(false, hres.latency_ms, err, /*mark_unhealthy_on_fail=*/true, 0);
                    out.error = err;
                    if (can_failover) {
                        excluded.insert(member.id);
                        lease = Lease{};
                        continue;
                    }
                    break;
                }

                if (hres.status_code >= 200 && hres.status_code < 300) {
                    extract_chat_completion_fields(hres.body, out.content, out.reasoning_content,
                                                   out.usage_raw, out.error);
                    out.prompt_tokens     = extract_prompt_tokens(out.usage_raw);
                    out.completion_tokens = extract_completion_tokens(out.usage_raw, out.content);
                    out.ok = out.error.empty();
                    lease.finish(out.ok, hres.latency_ms, out.error, /*mark_unhealthy_on_fail=*/false,
                                 out.completion_tokens);
                } else {
                    std::string err_msg;
                    extract_chat_completion_fields(hres.body, out.content, out.reasoning_content,
                                                   out.usage_raw, err_msg);
                    if (err_msg.empty()) err_msg = "upstream HTTP " + std::to_string(hres.status_code);
                    lease.finish(false, hres.latency_ms, err_msg, /*mark_unhealthy_on_fail=*/false, 0);
                    out.error = err_msg;
                }
                break;
            }
        }

        out.latency_ms = elapsed_ms(t_start);
        return out;
    };

    const auto t_wall_start = std::chrono::steady_clock::now();

    // Pre-acquire initial leases in order so concurrent "auto"/role tasks spread deterministically
    // across all idle healthy members before worker threads begin executing.
    // Note: reserve explicit/prefer_member leases FIRST so an earlier generic "auto" task cannot steal
    // the node explicitly preferred by another task, then fill remaining pool slots.
    std::vector<Lease> initial_leases(specs.size());
    for (size_t i = 0; i < specs.size(); ++i) {
        if (!is_pool_target(specs[i].target_member)) {
            initial_leases[i] = acquire_route(specs[i].target_member, specs[i].affinity_key, {}, /*fallback_to_local=*/false);
        } else if (!specs[i].prefer_member.empty()) {
            initial_leases[i] = acquire_preferred_idle_route(specs[i].prefer_member, specs[i].affinity_key);
        }
    }
    for (size_t i = 0; i < specs.size(); ++i) {
        if (!initial_leases[i].valid()) {
            initial_leases[i] = acquire_route(specs[i].target_member, specs[i].affinity_key, {}, /*fallback_to_local=*/false);
        }
    }

    std::mutex event_mu;
    auto emit_sse = [&](const std::string& name, const std::string& payload) {
        if (!on_event) return;
        std::lock_guard<std::mutex> lk(event_mu);
        on_event(name, payload);
    };

    if (on_event) {
        std::ostringstream start_js;
        start_js << "{\"team\":\"" << json_escape(team_name())
                 << "\",\"task_count\":" << specs.size() << ",\"tasks\":[";
        for (size_t i = 0; i < specs.size(); ++i) {
            if (i > 0) start_js << ",";
            const std::string m_id = initial_leases[i].valid() ? initial_leases[i].member().id : specs[i].target_member;
            start_js << "{\"id\":\"" << json_escape(specs[i].id)
                     << "\",\"member\":\"" << json_escape(m_id) << "\"}";
        }
        start_js << "]}";
        emit_sse("dispatch_start", start_js.str());
    }

    std::vector<DispatchTaskResult> results(specs.size());
    std::vector<std::thread> workers;
    workers.reserve(specs.size());

    for (size_t i = 0; i < specs.size(); ++i) {
        workers.emplace_back([&, i, lease = std::move(initial_leases[i])]() mutable {
            const bool allow_fallback = is_pool_target(specs[i].target_member);
            if (!specs[i].allow_hedge || !lease.valid() || lease.member().backend == "local") {
                DispatchTaskResult r = run_single_call(specs[i].target_member, specs[i].affinity_key,
                                                       specs[i].chat_body, std::move(lease),
                                                       allow_fallback, nullptr);
                r.id = specs[i].id;
                results[i] = std::move(r);
            } else {
                // Optional straggler hedging for remote auto-routed tasks
                struct HedgeRace {
                    std::mutex              mu;
                    std::condition_variable cv;
                    bool                    primary_done = false;
                    bool                    has_winner   = false;
                    int                     finished     = 0;
                    DispatchTaskResult      winner;
                    DispatchTaskResult      last_result;
                };
                auto race           = std::make_shared<HedgeRace>();
                auto primary_cancel = std::make_shared<std::atomic<bool>>(false);
                auto hedge_cancel   = std::make_shared<std::atomic<bool>>(false);
                const std::string primary_member_id = lease.member().id;

                std::thread t_primary([&, race, primary_cancel, hedge_cancel, l = std::move(lease)]() mutable {
                    DispatchTaskResult r = run_single_call(specs[i].target_member, specs[i].affinity_key,
                                                           specs[i].chat_body, std::move(l),
                                                           allow_fallback, primary_cancel);
                    r.id = specs[i].id;
                    {
                        std::lock_guard<std::mutex> lk(race->mu);
                        race->primary_done = true;
                        race->finished++;
                        if (r.ok && !race->has_winner) {
                            race->has_winner = true;
                            race->winner     = std::move(r);
                            hedge_cancel->store(true, std::memory_order_relaxed);
                        } else {
                            race->last_result = std::move(r);
                        }
                    }
                    race->cv.notify_all();
                });

                std::thread t_hedge;
                bool launched_hedge = false;
                {
                    std::unique_lock<std::mutex> lk(race->mu);
                    race->cv.wait_for(lk, std::chrono::milliseconds(hedge_ms), [&]() {
                        return race->primary_done || race->has_winner;
                    });
                    if (!race->primary_done && !race->has_winner) {
                        Lease hedge_lease = acquire_idle_fastest_route({primary_member_id});
                        if (hedge_lease.valid()) {
                            launched_hedge = true;
                            t_hedge = std::thread([&, race, primary_cancel, hedge_cancel, hl = std::move(hedge_lease)]() mutable {
                                DispatchTaskResult r = run_single_call(specs[i].target_member, "",
                                                                       specs[i].chat_body, std::move(hl),
                                                                       /*fallback_auto_if_missing=*/false, hedge_cancel);
                                r.id     = specs[i].id;
                                r.hedged = true;
                                {
                                    std::lock_guard<std::mutex> lk2(race->mu);
                                    race->finished++;
                                    if (r.ok && !race->has_winner) {
                                        race->has_winner = true;
                                        race->winner     = std::move(r);
                                        primary_cancel->store(true, std::memory_order_relaxed);
                                    } else if (!race->has_winner) {
                                        race->last_result = std::move(r);
                                    }
                                }
                                race->cv.notify_all();
                            });
                        }
                    }
                }

                if (launched_hedge) {
                    std::unique_lock<std::mutex> lk(race->mu);
                    race->cv.wait(lk, [&]() { return race->has_winner || race->finished >= 2; });
                }
                if (t_primary.joinable()) t_primary.join();
                if (t_hedge.joinable())   t_hedge.join();

                results[i] = race->has_winner ? std::move(race->winner) : std::move(race->last_result);
            }

            if (on_event) {
                const auto& r = results[i];
                std::ostringstream wjs;
                wjs << "{\"id\":\"" << json_escape(r.id)
                    << "\",\"member\":\"" << json_escape(r.member)
                    << "\",\"ok\":" << (r.ok ? "true" : "false")
                    << ",\"hedged\":" << (r.hedged ? "true" : "false")
                    << ",\"latency_ms\":" << format_fixed(r.latency_ms, 2)
                    << ",\"content\":\"" << json_escape(r.content) << "\""
                    << ",\"error\":\"" << json_escape(r.error) << "\"}";
                emit_sse("worker_done", wjs.str());
            }
        });
    }
    for (auto& w : workers) {
        if (w.joinable()) w.join();
    }

    const double worker_wall_ms = elapsed_ms(t_wall_start);
    double worker_sum_ms = 0.0;
    uint64_t total_raw_tx = 0, total_wire_tx = 0, total_raw_rx = 0, total_wire_rx = 0;

    std::vector<strix::neuralese::NslTaskPacket> nsl_packets;
    nsl_packets.reserve(results.size());
    for (auto& r : results) {
        worker_sum_ms += r.latency_ms;
        total_raw_tx  += r.raw_bytes_tx;
        total_wire_tx += r.wire_bytes_tx;
        total_raw_rx  += r.raw_bytes_rx;
        total_wire_rx += r.wire_bytes_rx;

        strix::neuralese::NslTaskPacket pkt;
        pkt.id                = r.id;
        pkt.member            = r.member;
        pkt.ok                = r.ok;
        pkt.raw_content       = r.content;
        pkt.compact_content   = (nsl_active && r.ok)
            ? strix::neuralese::compact_nsl_payload(r.content)
            : r.content;
        pkt.error             = r.error;
        pkt.prompt_tokens     = r.prompt_tokens;
        pkt.completion_tokens = r.completion_tokens;
        if (nsl_active && r.ok) {
            r.compact_content = pkt.compact_content;
        }
        nsl_packets.push_back(std::move(pkt));
    }

    DispatchTaskResult synth_res;
    if (do_synth) {
        emit_sse("synthesis_start", std::string("{\"member\":\"") + json_escape(synthesizer) + "\"}");
        std::string synth_sys_prompt = synth_prompt;
        std::string synth_user_msg;

        if (nsl_active) {
            synth_sys_prompt = strix::neuralese::build_nsl_synthesizer_system_prompt(synth_prompt);
            synth_user_msg   = strix::neuralese::build_nsl_synthesizer_user_message(nsl_packets);
        } else {
            std::ostringstream user_msg;
            user_msg << "Worker outputs from parallel team dispatch:\n\n";
            for (const auto& r : results) {
                user_msg << "### Task `" << r.id << "` (member: " << (r.member.empty() ? "none" : r.member)
                         << ", status: " << (r.ok ? "ok" : "error") << ")\n";
                if (r.ok) {
                    user_msg << r.content << "\n\n";
                } else {
                    user_msg << "ERROR: " << r.error << "\n\n";
                }
            }
            synth_user_msg = user_msg.str();
        }

        std::ostringstream synth_body;
        synth_body << "{\"model\":\"" << json_escape(synthesizer)
                   << "\",\"messages\":["
                   << "{\"role\":\"system\",\"content\":\"" << json_escape(synth_sys_prompt) << "\"},"
                   << "{\"role\":\"user\",\"content\":\"" << json_escape(synth_user_msg) << "\"}"
                   << "],\"stream\":false,\"temperature\":" << format_fixed(synth_temp, 3);
        if (synth_max_tokens > 0) {
            synth_body << ",\"max_tokens\":" << synth_max_tokens;
        }
        synth_body << "}";

        synth_res = run_single_call(synthesizer, "", synth_body.str(), Lease{},
                                    /*fallback_auto_if_missing=*/true, nullptr);
        synth_res.id = "synthesis";
        total_raw_tx  += synth_res.raw_bytes_tx;
        total_wire_tx += synth_res.wire_bytes_tx;
        total_raw_rx  += synth_res.raw_bytes_rx;
        total_wire_rx += synth_res.wire_bytes_rx;
    }

    strix::neuralese::NslMetrics nsl_metrics =
        strix::neuralese::compute_nsl_metrics(nsl_mode, nsl_active, nsl_packets);
    nsl_metrics.raw_bytes_tx  = total_raw_tx;
    nsl_metrics.wire_bytes_tx = total_wire_tx;
    nsl_metrics.raw_bytes_rx  = total_raw_rx;
    nsl_metrics.wire_bytes_rx = total_wire_rx;

    const double total_wall_ms = elapsed_ms(t_wall_start);
    const double sum_task_ms   = worker_sum_ms + (do_synth ? synth_res.latency_ms : 0.0);
    const double speedup       = (total_wall_ms > 0.001) ? (sum_task_ms / total_wall_ms) : 1.0;

    std::ostringstream js;
    js << "{\"team\":\"" << json_escape(team_name()) << "\",\"tasks\":[";
    for (size_t i = 0; i < results.size(); ++i) {
        const auto& r = results[i];
        if (i > 0) js << ",";
        js << "{\"id\":\"" << json_escape(r.id) << "\""
           << ",\"member\":\"" << json_escape(r.member) << "\""
           << ",\"ok\":" << (r.ok ? "true" : "false")
           << ",\"hedged\":" << (r.hedged ? "true" : "false")
           << ",\"latency_ms\":" << format_fixed(r.latency_ms, 2)
           << ",\"content\":\"" << json_escape(r.content) << "\"";
        if (nsl_active && !r.compact_content.empty()) {
            js << ",\"compact_content\":\"" << json_escape(r.compact_content) << "\"";
        }
        if (!r.reasoning_content.empty()) {
            js << ",\"reasoning_content\":\"" << json_escape(r.reasoning_content) << "\"";
        }
        js << ",\"usage\":" << (r.usage_raw.empty() ? "{}" : r.usage_raw)
           << ",\"error\":\"" << json_escape(r.error) << "\"}";
    }
    js << "],\"synthesize\":" << (do_synth ? "true" : "false");
    if (do_synth) {
        js << ",\"synthesis\":{\"member\":\"" << json_escape(synth_res.member) << "\""
           << ",\"ok\":" << (synth_res.ok ? "true" : "false")
           << ",\"latency_ms\":" << format_fixed(synth_res.latency_ms, 2)
           << ",\"content\":\"" << json_escape(synth_res.content) << "\"";
        if (!synth_res.reasoning_content.empty()) {
            js << ",\"reasoning_content\":\"" << json_escape(synth_res.reasoning_content) << "\"";
        }
        js << ",\"usage\":" << (synth_res.usage_raw.empty() ? "{}" : synth_res.usage_raw)
           << ",\"error\":\"" << json_escape(synth_res.error) << "\"}";
    }
    js << ",\"neuralese\":" << strix::neuralese::nsl_metrics_to_json(nsl_metrics)
       << ",\"worker_wall_ms\":" << format_fixed(worker_wall_ms, 2)
       << ",\"worker_sum_ms\":" << format_fixed(worker_sum_ms, 2)
       << ",\"total_wall_ms\":" << format_fixed(total_wall_ms, 2)
       << ",\"sum_task_ms\":" << format_fixed(sum_task_ms, 2)
       << ",\"speedup\":" << format_fixed(speedup, 2) << "}";

    const std::string out_json = js.str();
    emit_sse("complete", out_json);
    return {200, out_json};
}

} // namespace strix::team
