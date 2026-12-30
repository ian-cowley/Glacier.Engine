#include "strix/lazy_model_supervisor.h"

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
#include <cerrno>
#include <csignal>
#include <fcntl.h>
#include <netinet/in.h>
#include <poll.h>
#include <sys/socket.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <sstream>
#include <unordered_set>

namespace strix::proxy {

namespace {

// ---------------------------------------------------------------------------
// Self-contained JSON helpers (full escape decoding including \uXXXX -> UTF-8)
// ---------------------------------------------------------------------------
std::string trim_ws(const std::string& s) {
    size_t a = 0;
    while (a < s.size() && std::isspace(static_cast<unsigned char>(s[a]))) ++a;
    size_t b = s.size();
    while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1]))) --b;
    return s.substr(a, b - a);
}

std::string to_lower_ascii(const std::string& s) {
    std::string out = s;
    std::transform(out.begin(), out.end(), out.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return out;
}

bool iequals_ascii(const std::string& a, const std::string& b) {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i) {
        if (std::tolower(static_cast<unsigned char>(a[i])) !=
            std::tolower(static_cast<unsigned char>(b[i]))) {
            return false;
        }
    }
    return true;
}

std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (unsigned char c : s) {
        switch (c) {
            case '\"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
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

void append_utf8(std::string& out, uint32_t cp) {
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

bool parse_hex4(const std::string& s, size_t pos, uint32_t& out) {
    if (pos + 4 > s.size()) return false;
    uint32_t val = 0;
    for (size_t i = 0; i < 4; ++i) {
        const char ch = s[pos + i];
        val <<= 4;
        if (ch >= '0' && ch <= '9') val |= static_cast<uint32_t>(ch - '0');
        else if (ch >= 'a' && ch <= 'f') val |= static_cast<uint32_t>(ch - 'a' + 10);
        else if (ch >= 'A' && ch <= 'F') val |= static_cast<uint32_t>(ch - 'A' + 10);
        else return false;
    }
    out = val;
    return true;
}

bool parse_json_string(const std::string& s, size_t& pos, std::string& out) {
    out.clear();
    if (pos >= s.size() || s[pos] != '\"') return false;
    ++pos;
    while (pos < s.size()) {
        const char c = s[pos++];
        if (c == '\"') return true;
        if (c == '\\') {
            if (pos >= s.size()) return false;
            const char e = s[pos++];
            switch (e) {
                case '\"': out.push_back('\"'); break;
                case '\\': out.push_back('\\'); break;
                case '/':  out.push_back('/');  break;
                case 'b':  out.push_back('\b'); break;
                case 'f':  out.push_back('\f'); break;
                case 'n':  out.push_back('\n'); break;
                case 'r':  out.push_back('\r'); break;
                case 't':  out.push_back('\t'); break;
                case 'u': {
                    uint32_t cp = 0;
                    if (!parse_hex4(s, pos, cp)) return false;
                    pos += 4;
                    if (cp >= 0xD800u && cp <= 0xDBFFu && pos + 6 <= s.size() &&
                        s[pos] == '\\' && s[pos + 1] == 'u') {
                        uint32_t low = 0;
                        if (parse_hex4(s, pos + 2, low) && low >= 0xDC00u && low <= 0xDFFFu) {
                            pos += 6;
                            cp = 0x10000u + (((cp - 0xD800u) << 10) | (low - 0xDC00u));
                        }
                    }
                    append_utf8(out, cp);
                    break;
                }
                default:
                    return false;
            }
        } else {
            out.push_back(c);
        }
    }
    return false;
}

size_t find_matching_delim(const std::string& s, size_t open_pos, char open_ch, char close_ch) {
    if (open_pos >= s.size() || s[open_pos] != open_ch) return std::string::npos;
    int depth = 0;
    bool in_str = false;
    bool esc = false;
    for (size_t i = open_pos; i < s.size(); ++i) {
        const char c = s[i];
        if (in_str) {
            if (esc) {
                esc = false;
            } else if (c == '\\') {
                esc = true;
            } else if (c == '\"') {
                in_str = false;
            }
            continue;
        }
        if (c == '\"') {
            in_str = true;
        } else if (c == open_ch) {
            ++depth;
        } else if (c == close_ch) {
            --depth;
            if (depth == 0) return i;
        }
    }
    return std::string::npos;
}

size_t skip_json_value(const std::string& s, size_t pos) {
    while (pos < s.size() && std::isspace(static_cast<unsigned char>(s[pos]))) ++pos;
    if (pos >= s.size()) return std::string::npos;
    if (s[pos] == '\"') {
        std::string tmp;
        if (!parse_json_string(s, pos, tmp)) return std::string::npos;
        return pos;
    }
    if (s[pos] == '{') {
        const size_t end = find_matching_delim(s, pos, '{', '}');
        return (end == std::string::npos) ? std::string::npos : end + 1;
    }
    if (s[pos] == '[') {
        const size_t end = find_matching_delim(s, pos, '[', ']');
        return (end == std::string::npos) ? std::string::npos : end + 1;
    }
    while (pos < s.size() && s[pos] != ',' && s[pos] != '}' && s[pos] != ']' &&
           !std::isspace(static_cast<unsigned char>(s[pos]))) {
        ++pos;
    }
    return pos;
}

bool find_top_level_value(const std::string& obj, const std::string& target_key, std::string& out_raw) {
    size_t pos = 0;
    while (pos < obj.size() && std::isspace(static_cast<unsigned char>(obj[pos]))) ++pos;
    if (pos >= obj.size() || obj[pos] != '{') return false;
    ++pos;

    while (pos < obj.size()) {
        while (pos < obj.size() &&
               (std::isspace(static_cast<unsigned char>(obj[pos])) || obj[pos] == ',')) {
            ++pos;
        }
        if (pos >= obj.size() || obj[pos] == '}') return false;
        if (obj[pos] != '\"') return false;
        std::string key;
        if (!parse_json_string(obj, pos, key)) return false;
        while (pos < obj.size() && std::isspace(static_cast<unsigned char>(obj[pos]))) ++pos;
        if (pos >= obj.size() || obj[pos] != ':') return false;
        ++pos;
        while (pos < obj.size() && std::isspace(static_cast<unsigned char>(obj[pos]))) ++pos;
        const size_t vstart = pos;
        const size_t vend   = skip_json_value(obj, vstart);
        if (vend == std::string::npos) return false;
        if (key == target_key) {
            out_raw = trim_ws(obj.substr(vstart, vend - vstart));
            return true;
        }
        pos = vend;
    }
    return false;
}

std::string get_json_str(const std::string& obj, const std::string& key, const std::string& def = "") {
    std::string raw;
    if (!find_top_level_value(obj, key, raw) || raw.empty() || raw[0] != '\"') return def;
    size_t pos = 0;
    std::string val;
    return parse_json_string(raw, pos, val) ? val : def;
}

double get_json_num(const std::string& obj, const std::string& key, double def, bool* found = nullptr) {
    if (found) *found = false;
    std::string raw;
    if (!find_top_level_value(obj, key, raw) || raw.empty()) return def;
    char* endp = nullptr;
    const double v = std::strtod(raw.c_str(), &endp);
    if (endp == raw.c_str()) return def;
    if (found) *found = true;
    return v;
}

bool get_json_bool(const std::string& obj, const std::string& key, bool def) {
    std::string raw;
    if (!find_top_level_value(obj, key, raw)) return def;
    if (raw == "true") return true;
    if (raw == "false") return false;
    return def;
}

bool get_json_str_array(const std::string& obj, const std::string& key,
                        std::vector<std::string>& out, bool& found) {
    out.clear();
    found = false;
    std::string raw;
    if (!find_top_level_value(obj, key, raw)) return true;
    found = true;
    if (raw.empty() || raw[0] != '[') return false;
    size_t pos = 1;
    while (pos < raw.size()) {
        while (pos < raw.size() &&
               (std::isspace(static_cast<unsigned char>(raw[pos])) || raw[pos] == ',')) {
            ++pos;
        }
        if (pos >= raw.size() || raw[pos] == ']') return (pos < raw.size() && raw[pos] == ']');
        if (raw[pos] != '\"') return false;
        std::string item;
        if (!parse_json_string(raw, pos, item)) return false;
        out.push_back(std::move(item));
    }
    return false;
}

bool parse_health_url(const std::string& url,
                      std::string&       out_host,
                      int&               out_port,
                      std::string&       out_path,
                      std::string*       out_err) {
    auto set_err = [&](const std::string& m) {
        if (out_err) *out_err = m;
        return false;
    };
    const std::string u = trim_ws(url);
    constexpr const char* kPrefix = "http://";
    if (u.size() <= 7 || to_lower_ascii(u.substr(0, 7)) != kPrefix) {
        return set_err("health_url must start with http://");
    }
    std::string rest = u.substr(7);
    const size_t slash = rest.find('/');
    std::string authority = (slash == std::string::npos) ? rest : rest.substr(0, slash);
    out_path = (slash == std::string::npos) ? "/health" : rest.substr(slash);
    if (out_path.empty()) out_path = "/health";
    for (unsigned char ch : out_path) {
        if (ch <= 0x20 || ch == 0x7f) {
            return set_err("health_url path contains control characters or whitespace");
        }
    }

    const size_t colon = authority.rfind(':');
    if (colon == std::string::npos || colon == 0 || colon + 1 >= authority.size()) {
        return set_err("health_url must include explicit host:port");
    }
    out_host = authority.substr(0, colon);
    const std::string port_str = authority.substr(colon + 1);
    for (char c : port_str) {
        if (!std::isdigit(static_cast<unsigned char>(c))) {
            return set_err("health_url contains non-numeric port");
        }
    }
    out_port = std::atoi(port_str.c_str());
    if (out_port <= 0 || out_port > 65535) {
        return set_err("health_url port out of range (1..65535)");
    }
    if (to_lower_ascii(out_host) == "localhost") {
        out_host = "127.0.0.1";
    }
    in_addr addr4{};
    if (::inet_pton(AF_INET, out_host.c_str(), &addr4) != 1) {
        return set_err("health_url host must be a valid IPv4 address or localhost");
    }
    if ((ntohl(addr4.s_addr) & 0xFF000000u) != 0x7F000000u) {
        return set_err("health_url host must be a loopback address (127.0.0.0/8 or localhost)");
    }
    return true;
}

std::string make_error_json(const std::string& msg, const std::string& type = "server_error") {
    return "{\"error\":{\"message\":\"" + json_escape(msg) + "\",\"type\":\"" + json_escape(type) + "\"}}";
}

// ---------------------------------------------------------------------------
// Minimal localhost HTTP GET probe helper (used for child /health checks)
// ---------------------------------------------------------------------------
struct LocalHttpGetResult {
    bool        transport_ok = false;
    int         status_code  = 0;
    std::string content_type;
    std::string body;
};

#ifdef _WIN32
using LocalSock = SOCKET;
constexpr LocalSock kBadLocalSock = INVALID_SOCKET;
inline void close_local_sock(LocalSock s) { if (s != INVALID_SOCKET) ::closesocket(s); }
#else
using LocalSock = int;
constexpr LocalSock kBadLocalSock = -1;
inline void close_local_sock(LocalSock s) { if (s >= 0) ::close(s); }
#endif

int poll_local_sock(LocalSock fd, bool for_write, int timeout_ms) {
#ifdef _WIN32
    WSAPOLLFD pfd{};
    pfd.fd     = fd;
    pfd.events = for_write ? POLLWRNORM : POLLRDNORM;
    return ::WSAPoll(&pfd, 1, timeout_ms);
#else
    struct pollfd pfd{};
    pfd.fd     = fd;
    pfd.events = for_write ? POLLOUT : POLLIN;
    return ::poll(&pfd, 1, timeout_ms);
#endif
}

LocalHttpGetResult local_http_get(const std::string& host,
                                  int                port,
                                  const std::string& path,
                                  int                connect_timeout_ms,
                                  int                read_timeout_ms) {
    LocalHttpGetResult res;
    if (!strix::link::ensure_sockets_initialized()) return res;

    LocalSock fd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (fd == kBadLocalSock) return res;
    struct Guard {
        LocalSock s;
        ~Guard() { close_local_sock(s); }
    } guard{fd};

#ifdef _WIN32
    u_long nb = 1;
    ::ioctlsocket(fd, FIONBIO, &nb);
#else
    int flags = ::fcntl(fd, F_GETFL, 0);
    if (flags >= 0) ::fcntl(fd, F_SETFL, flags | O_NONBLOCK);
#endif

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port   = htons(static_cast<uint16_t>(port));
    if (::inet_pton(AF_INET, host.c_str(), &addr.sin_addr) != 1) return res;

    const int crc = ::connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr));
    if (crc != 0) {
#ifdef _WIN32
        const int err = ::WSAGetLastError();
        if (err != WSAEWOULDBLOCK && err != WSAEINPROGRESS) return res;
#else
        if (errno != EINPROGRESS && errno != EWOULDBLOCK && errno != EAGAIN) return res;
#endif
        if (poll_local_sock(fd, /*for_write=*/true, connect_timeout_ms) <= 0) return res;
        int so_err = 0;
        socklen_t so_len = sizeof(so_err);
        if (::getsockopt(fd, SOL_SOCKET, SO_ERROR, reinterpret_cast<char*>(&so_err), &so_len) != 0 || so_err != 0) {
            return res;
        }
    }

    const std::string req = "GET " + path + " HTTP/1.1\r\n"
                            "Host: " + host + ":" + std::to_string(port) + "\r\n"
                            "Connection: close\r\n\r\n";

    size_t sent = 0;
    const auto send_deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(std::max(100, read_timeout_ms));
    while (sent < req.size()) {
        const auto rem = std::chrono::duration_cast<std::chrono::milliseconds>(
            send_deadline - std::chrono::steady_clock::now()).count();
        if (rem <= 0) return res;
        if (poll_local_sock(fd, true, static_cast<int>(rem)) <= 0) return res;
#ifdef _WIN32
        const int n = ::send(fd, req.data() + sent, static_cast<int>(req.size() - sent), 0);
#else
#ifdef MSG_NOSIGNAL
        constexpr int kSendFlags = MSG_NOSIGNAL;
#else
        constexpr int kSendFlags = 0;
#endif
        const ssize_t n = ::send(fd, req.data() + sent, req.size() - sent, kSendFlags);
#endif
        if (n <= 0) return res;
        sent += static_cast<size_t>(n);
    }

    std::string raw;
    char buf[4096];
    const auto read_deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(std::max(100, read_timeout_ms));
    while (raw.size() < 1024 * 1024) {
        const auto rem = std::chrono::duration_cast<std::chrono::milliseconds>(
            read_deadline - std::chrono::steady_clock::now()).count();
        if (rem <= 0) break;
        const int pr = poll_local_sock(fd, false, static_cast<int>(rem));
        if (pr <= 0) break;
#ifdef _WIN32
        const int n = ::recv(fd, buf, sizeof(buf), 0);
#else
        const ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
#endif
        if (n <= 0) break;
        raw.append(buf, static_cast<size_t>(n));
    }

    const size_t hdr_end = raw.find("\r\n\r\n");
    if (hdr_end == std::string::npos) return res;
    const std::string hdrs = raw.substr(0, hdr_end);
    const size_t first_eol = hdrs.find("\r\n");
    const std::string status_line = (first_eol == std::string::npos) ? hdrs : hdrs.substr(0, first_eol);
    const size_t sp1 = status_line.find(' ');
    if (sp1 == std::string::npos) return res;
    res.status_code  = std::atoi(status_line.c_str() + sp1 + 1);
    res.transport_ok = (res.status_code > 0);
    res.content_type = "application/json";

    size_t line_pos = (first_eol == std::string::npos) ? hdrs.size() : first_eol + 2;
    size_t content_len = std::string::npos;
    while (line_pos < hdrs.size()) {
        const size_t eol = hdrs.find("\r\n", line_pos);
        const std::string line = (eol == std::string::npos) ? hdrs.substr(line_pos) : hdrs.substr(line_pos, eol - line_pos);
        const size_t col = line.find(':');
        if (col != std::string::npos) {
            const std::string k = to_lower_ascii(trim_ws(line.substr(0, col)));
            const std::string v = trim_ws(line.substr(col + 1));
            if (k == "content-type") res.content_type = v;
            else if (k == "content-length") content_len = static_cast<size_t>(std::strtoull(v.c_str(), nullptr, 10));
        }
        if (eol == std::string::npos) break;
        line_pos = eol + 2;
    }

    res.body = raw.substr(hdr_end + 4);
    if (content_len != std::string::npos && res.body.size() > content_len) {
        res.body.resize(content_len);
    }
    return res;
}

#ifdef _WIN32
std::wstring utf8_to_wide(const std::string& s) {
    if (s.empty()) return {};
    const int n = ::MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), nullptr, 0);
    if (n <= 0) return {};
    std::wstring out(static_cast<size_t>(n), L'\0');
    ::MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), out.data(), n);
    return out;
}

// MSVC CommandLineToArgvW-compatible argument quoting.
void append_quoted_win_arg(std::wstring& cmdline, const std::wstring& arg) {
    if (!cmdline.empty()) cmdline.push_back(L' ');
    const bool needs_quotes = arg.empty() ||
        arg.find_first_of(L" \t\n\v\"") != std::wstring::npos;
    if (!needs_quotes) {
        cmdline += arg;
        return;
    }
    cmdline.push_back(L'"');
    for (size_t i = 0; ; ++i) {
        size_t num_bs = 0;
        while (i < arg.size() && arg[i] == L'\\') {
            ++i;
            ++num_bs;
        }
        if (i == arg.size()) {
            cmdline.append(num_bs * 2, L'\\');
            break;
        } else if (arg[i] == L'"') {
            cmdline.append(num_bs * 2 + 1, L'\\');
            cmdline.push_back(arg[i]);
        } else {
            cmdline.append(num_bs, L'\\');
            cmdline.push_back(arg[i]);
        }
    }
    cmdline.push_back(L'"');
}
#endif

} // namespace

// ---------------------------------------------------------------------------
// Manifest parsing & validation
// ---------------------------------------------------------------------------
bool parse_model_manifest_json(const std::string& json_text,
                               ModelManifest&     out_manifest,
                               std::string*       out_err) {
    auto set_err = [&](const std::string& m) {
        if (out_err) *out_err = m;
        return false;
    };

    size_t pos = 0;
    while (pos < json_text.size() && std::isspace(static_cast<unsigned char>(json_text[pos]))) ++pos;
    if (pos >= json_text.size() || json_text[pos] != '{') {
        return set_err("model manifest must be a JSON object");
    }

    std::string models_raw;
    if (!find_top_level_value(json_text, "models", models_raw) ||
        models_raw.empty() || models_raw[0] != '[') {
        return set_err("model manifest missing required 'models' array");
    }

    ModelManifest manifest;
    std::unordered_set<std::string> seen_ids;

    size_t cur = 1;
    while (cur < models_raw.size()) {
        while (cur < models_raw.size() &&
               (std::isspace(static_cast<unsigned char>(models_raw[cur])) || models_raw[cur] == ',')) {
            ++cur;
        }
        if (cur >= models_raw.size()) return set_err("unterminated 'models' array");
        if (models_raw[cur] == ']') break;
        if (models_raw[cur] != '{') return set_err("each entry in 'models' must be a JSON object");

        const size_t end_obj = find_matching_delim(models_raw, cur, '{', '}');
        if (end_obj == std::string::npos) return set_err("unterminated model object in manifest");
        const std::string item = models_raw.substr(cur, end_obj - cur + 1);
        cur = end_obj + 1;

        ModelManifestEntry e;
        e.id = trim_ws(get_json_str(item, "id"));
        if (e.id.empty()) return set_err("manifest model entry missing non-empty 'id'");
        const std::string id_low = to_lower_ascii(e.id);
        if (!seen_ids.insert(id_low).second) {
            return set_err("duplicate manifest model id: " + e.id);
        }

        bool has_aliases = false;
        if (!get_json_str_array(item, "aliases", e.aliases, has_aliases)) {
            return set_err("model '" + e.id + "': 'aliases' must be an array of strings");
        }

        bool has_cmd = false;
        if (!get_json_str_array(item, "cmd", e.cmd, has_cmd) || !has_cmd || e.cmd.empty() || e.cmd[0].empty()) {
            return set_err("model '" + e.id + "': 'cmd' must be a non-empty array of strings");
        }

        e.health_url = trim_ws(get_json_str(item, "health_url"));
        std::string url_err;
        if (!parse_health_url(e.health_url, e.upstream_host, e.upstream_port, e.health_path, &url_err)) {
            return set_err("model '" + e.id + "': " + url_err);
        }

        e.vram_gb = get_json_num(item, "vram_gb", 0.0);
        bool has_ttl = false;
        const double ttl_val = get_json_num(item, "idle_unload_sec", -1.0, &has_ttl);
        if (has_ttl) {
            e.idle_unload_sec = std::max(0, static_cast<int>(ttl_val));
        } else {
            e.idle_unload_sec = -1;
        }
        bool has_up_timeout = false;
        const double up_timeout_val = get_json_num(item, "upstream_timeout_sec", -1.0, &has_up_timeout);
        if (has_up_timeout && std::isfinite(up_timeout_val) && up_timeout_val > 0.0) {
            const double clamped = std::clamp(up_timeout_val, 5.0, 3600.0);
            e.upstream_timeout_sec = static_cast<int>(clamped);
        } else {
            e.upstream_timeout_sec = -1;
        }
        e.pinned = get_json_bool(item, "pinned", false);

        manifest.models.push_back(std::move(e));
    }

    if (manifest.models.empty()) {
        return set_err("model manifest 'models' array must contain at least one entry");
    }

    out_manifest = std::move(manifest);
    return true;
}

bool load_model_manifest_file(const std::string& path,
                              ModelManifest&     out_manifest,
                              std::string*       out_err) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs.is_open()) {
        if (out_err) *out_err = "failed to open model manifest file: " + path;
        return false;
    }
    std::ostringstream oss;
    oss << ifs.rdbuf();
    return parse_model_manifest_json(oss.str(), out_manifest, out_err);
}

const char* slot_state_to_string(SlotState s) noexcept {
    switch (s) {
        case SlotState::Sleeping: return "sleeping";
        case SlotState::Loading:  return "loading";
        case SlotState::Ready:    return "loaded";
        case SlotState::Draining: return "draining";
        case SlotState::Stopping: return "stopping";
    }
    return "sleeping";
}

// ---------------------------------------------------------------------------
// Cross-platform child process supervisor (Windows Job Object / POSIX pgid)
// ---------------------------------------------------------------------------
struct LazyModelSupervisor::ChildProcess {
#ifdef _WIN32
    HANDLE  hProcess = nullptr;
    HANDLE  hJob     = nullptr;
    DWORD   dwPid    = 0;
#else
    pid_t   pid      = -1;
    bool    exited   = true;
#endif
    std::atomic<int64_t> os_pid{0};
    int                  last_exit_code = -1;
    int                  last_term_sig  = 0;

    ~ChildProcess() { close_handles(); }

    void close_handles() noexcept {
#ifdef _WIN32
        if (hProcess) { ::CloseHandle(hProcess); hProcess = nullptr; }
        if (hJob)     { ::CloseHandle(hJob);     hJob     = nullptr; }
        dwPid = 0;
#else
        pid    = -1;
        exited = true;
#endif
        last_exit_code = -1;
        last_term_sig  = 0;
        os_pid.store(0, std::memory_order_release);
    }

    std::string exit_reason_suffix() const {
        if (last_term_sig > 0) {
            return " (signal=" + std::to_string(last_term_sig) + ")";
        }
        if (last_exit_code >= 0) {
            return " (exit_code=" + std::to_string(last_exit_code) + ")";
        }
        return "";
    }

    bool spawn(const std::vector<std::string>& argv, std::string& out_err) {
        close_handles();
        if (argv.empty() || argv[0].empty()) {
            out_err = "empty child command";
            return false;
        }
#ifdef _WIN32
        std::wstring cmdline;
        for (const auto& a : argv) {
            append_quoted_win_arg(cmdline, utf8_to_wide(a));
        }
        if (cmdline.empty()) {
            out_err = "failed converting child command line to UTF-16";
            return false;
        }

        hJob = ::CreateJobObjectW(nullptr, nullptr);
        if (hJob) {
            JOBOBJECT_EXTENDED_LIMIT_INFORMATION jeli{};
            jeli.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
            if (!::SetInformationJobObject(hJob, JobObjectExtendedLimitInformation, &jeli, sizeof(jeli))) {
                std::fprintf(stderr, "[strix-link-proxy] Warning: SetInformationJobObject failed (err=%lu)\n",
                             ::GetLastError());
            }
        }

        STARTUPINFOW si{};
        si.cb = sizeof(si);
        PROCESS_INFORMATION pi{};

        const DWORD flags = CREATE_NEW_PROCESS_GROUP | CREATE_SUSPENDED;
        if (!::CreateProcessW(nullptr, cmdline.data(), nullptr, nullptr, FALSE,
                              flags, nullptr, nullptr, &si, &pi)) {
            const DWORD err = ::GetLastError();
            out_err = "CreateProcessW failed (err=" + std::to_string(err) + ")";
            close_handles();
            return false;
        }

        if (hJob && !::AssignProcessToJobObject(hJob, pi.hProcess)) {
            std::fprintf(stderr, "[strix-link-proxy] Warning: AssignProcessToJobObject failed (err=%lu)\n",
                         ::GetLastError());
        }

        ::ResumeThread(pi.hThread);
        ::CloseHandle(pi.hThread);

        hProcess = pi.hProcess;
        dwPid    = pi.dwProcessId;
        os_pid.store(static_cast<int64_t>(pi.dwProcessId), std::memory_order_release);
        return true;
#else
        std::vector<char*> cargv;
        cargv.reserve(argv.size() + 1);
        for (const auto& a : argv) {
            cargv.push_back(const_cast<char*>(a.c_str()));
        }
        cargv.push_back(nullptr);

        const pid_t orig_ppid = ::getpid();
        const long max_fd = ::sysconf(_SC_OPEN_MAX);
        const int fd_limit = (max_fd > 3 && max_fd < 65536) ? static_cast<int>(max_fd) : 1024;

        pid_t child = ::fork();
        if (child < 0) {
            out_err = "fork() failed: errno=" + std::to_string(errno);
            return false;
        }
        if (child == 0) {
            // Note: Do NOT use PR_SET_PDEATHSIG here because spawn() may be called
            // from short-lived per-connection worker threads; on Linux PR_SET_PDEATHSIG
            // fires when the calling *thread* exits, killing warm model servers.
            if (::getppid() != orig_ppid) {
                ::_exit(1);
            }
            ::setpgid(0, 0);
            for (int fd = 3; fd < fd_limit; ++fd) {
                ::close(fd);
            }
            ::execvp(cargv[0], cargv.data());
            ::_exit(127);
        }
        ::setpgid(child, child);
        pid    = child;
        exited = false;
        os_pid.store(static_cast<int64_t>(child), std::memory_order_release);
        return true;
#endif
    }

    bool is_alive() {
#ifdef _WIN32
        if (!hProcess) return false;
        const DWORD wait_rc = ::WaitForSingleObject(hProcess, 0);
        if (wait_rc == WAIT_TIMEOUT) return true;
        DWORD ec = 0;
        if (::GetExitCodeProcess(hProcess, &ec) && ec != STILL_ACTIVE) {
            last_exit_code = static_cast<int>(ec);
        }
        return false;
#else
        if (pid <= 0 || exited) return false;
        int status = 0;
        const pid_t r = ::waitpid(pid, &status, WNOHANG);
        if (r == pid) {
            exited = true;
            if (WIFEXITED(status)) {
                last_exit_code = WEXITSTATUS(status);
            } else if (WIFSIGNALED(status)) {
                last_term_sig = WTERMSIG(status);
            }
            return false;
        }
        if (r < 0 && errno == ECHILD) {
            exited = true;
            return false;
        }
        return true;
#endif
    }

    void stop_graceful(int grace_ms) {
#ifdef _WIN32
        if (!hProcess) {
            close_handles();
            return;
        }
        if (::WaitForSingleObject(hProcess, 0) == WAIT_TIMEOUT) {
            BOOL signaled = FALSE;
            if (dwPid != 0) {
                signaled = ::GenerateConsoleCtrlEvent(CTRL_BREAK_EVENT, dwPid);
            }
            if (signaled) {
                ::WaitForSingleObject(hProcess, static_cast<DWORD>(std::max(0, grace_ms)));
            }
            if (::WaitForSingleObject(hProcess, 0) == WAIT_TIMEOUT) {
                if (hJob) {
                    ::TerminateJobObject(hJob, 0);
                }
                if (::WaitForSingleObject(hProcess, 1000) == WAIT_TIMEOUT) {
                    ::TerminateProcess(hProcess, 1);
                }
                ::WaitForSingleObject(hProcess, 5000);
            }
        }
        close_handles();
#else
        if (pid <= 0 || exited) {
            close_handles();
            return;
        }
        if (::kill(-pid, SIGTERM) != 0) {
            ::kill(pid, SIGTERM);
        }
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(std::max(0, grace_ms));
        while (std::chrono::steady_clock::now() < deadline) {
            int status = 0;
            const pid_t r = ::waitpid(pid, &status, WNOHANG);
            if (r == pid || (r < 0 && errno == ECHILD)) {
                exited = true;
                break;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(50));
        }
        if (!exited) {
            if (::kill(-pid, SIGKILL) != 0) {
                ::kill(pid, SIGKILL);
            }
            int status = 0;
            while (::waitpid(pid, &status, 0) < 0 && errno == EINTR) {}
            exited = true;
        }
        close_handles();
#endif
    }
};

struct LazyModelSupervisor::SpawnOutcome {
    bool        done = false;
    bool        ok   = false;
    std::string error;
};

struct LazyModelSupervisor::ModelSlot {
    ModelManifestEntry                    entry;
    SlotState                             state            = SlotState::Loading;
    int                                   in_flight        = 0;
    std::chrono::steady_clock::time_point last_used{};
    ChildProcess                          proc;
    bool                                  cancel_requested = false;
    std::shared_ptr<SpawnOutcome>         spawn_outcome;
};

// ---------------------------------------------------------------------------
// ModelLease RAII
// ---------------------------------------------------------------------------
LazyModelSupervisor::ModelLease::ModelLease(LazyModelSupervisor*      sup,
                                            std::shared_ptr<ModelSlot> slot,
                                            std::string                model_id,
                                            std::string                upstream_host,
                                            int                        upstream_port,
                                            int                        upstream_timeout_sec)
    : sup_(sup),
      slot_(std::move(slot)),
      model_id_(std::move(model_id)),
      upstream_host_(std::move(upstream_host)),
      upstream_port_(upstream_port),
      upstream_timeout_sec_(upstream_timeout_sec) {}

LazyModelSupervisor::ModelLease::~ModelLease() {
    release();
}

LazyModelSupervisor::ModelLease::ModelLease(ModelLease&& other) noexcept
    : sup_(other.sup_),
      slot_(std::move(other.slot_)),
      model_id_(std::move(other.model_id_)),
      upstream_host_(std::move(other.upstream_host_)),
      upstream_port_(other.upstream_port_),
      upstream_timeout_sec_(other.upstream_timeout_sec_) {
    other.sup_ = nullptr;
    other.upstream_port_ = 0;
    other.upstream_timeout_sec_ = 300;
}

LazyModelSupervisor::ModelLease& LazyModelSupervisor::ModelLease::operator=(ModelLease&& other) noexcept {
    if (this != &other) {
        release();
        sup_                  = other.sup_;
        slot_                 = std::move(other.slot_);
        model_id_             = std::move(other.model_id_);
        upstream_host_        = std::move(other.upstream_host_);
        upstream_port_        = other.upstream_port_;
        upstream_timeout_sec_ = other.upstream_timeout_sec_;
        other.sup_            = nullptr;
        other.upstream_port_  = 0;
        other.upstream_timeout_sec_ = 300;
    }
    return *this;
}

void LazyModelSupervisor::ModelLease::release() noexcept {
    if (sup_ && slot_) {
        auto s = std::move(slot_);
        auto* owner = sup_;
        sup_ = nullptr;
        owner->release_lease(s);
    }
}

// ---------------------------------------------------------------------------
// LazyModelSupervisor core
// ---------------------------------------------------------------------------
LazyModelSupervisor::LazyModelSupervisor(ModelManifest manifest, SupervisorConfig cfg)
    : manifest_(std::move(manifest)),
      cfg_(std::move(cfg)) {
    if (cfg_.max_loaded_models < 1) cfg_.max_loaded_models = 1;
    if (cfg_.idle_unload_sec < 0) cfg_.idle_unload_sec = 0;
    if (cfg_.startup_timeout_sec < 1) cfg_.startup_timeout_sec = 1;
    if (cfg_.drain_timeout_sec < 1) cfg_.drain_timeout_sec = 1;
    if (cfg_.upstream_timeout_sec < 1) cfg_.upstream_timeout_sec = 1;
    if (cfg_.max_wait_queue < 1) cfg_.max_wait_queue = 1;
    if (cfg_.health_poll_interval_ms < 20) cfg_.health_poll_interval_ms = 20;

    reaper_thread_ = std::thread([this]() { reaper_loop(); });
}

LazyModelSupervisor::~LazyModelSupervisor() {
    shutdown();
}

void LazyModelSupervisor::shutdown() {
    std::thread to_join;
    {
        std::unique_lock<std::mutex> lk(mu_);
        if (shutdown_done_) return;
        stopping_ = true;
        for (auto& [id, slot] : slots_) {
            slot->cancel_requested = true;
        }
        cv_.notify_all();
        if (reaper_thread_.joinable()) {
            to_join = std::move(reaper_thread_);
        }
    }
    if (to_join.joinable()) {
        to_join.join();
    }

    // Drain/stop any remaining slots cleanly so no orphan child survives exit.
    while (true) {
        std::shared_ptr<ModelSlot> victim;
        {
            std::unique_lock<std::mutex> lk(mu_);
            for (auto& [id, slot] : slots_) {
                if (slot->state == SlotState::Ready) {
                    victim = slot;
                    break;
                }
            }
            if (!victim) {
                if (slots_.empty()) {
                    shutdown_done_ = true;
                    break;
                }
                // Wait briefly for in-progress Loading/Draining/Stopping threads to finish
                cv_.wait_for(lk, std::chrono::milliseconds(50));
                continue;
            }
            stop_slot_locked(lk, victim, /*count_eviction=*/true);
        }
    }
}

bool LazyModelSupervisor::is_pid_alive(int64_t pid) {
    if (pid <= 0) return false;
#ifdef _WIN32
    HANDLE h = ::OpenProcess(SYNCHRONIZE | PROCESS_QUERY_LIMITED_INFORMATION, FALSE, static_cast<DWORD>(pid));
    if (!h) return false;
    const DWORD w = ::WaitForSingleObject(h, 0);
    ::CloseHandle(h);
    return w == WAIT_TIMEOUT;
#else
    if (::kill(static_cast<pid_t>(pid), 0) == 0) {
#ifdef __linux__
        std::ifstream stat_f("/proc/" + std::to_string(pid) + "/stat");
        if (stat_f.is_open()) {
            std::string line;
            if (std::getline(stat_f, line)) {
                const size_t rparen = line.rfind(')');
                if (rparen != std::string::npos && rparen + 2 < line.size()) {
                    const char state_ch = line[rparen + 2];
                    if (state_ch == 'Z' || state_ch == 'X') return false;
                }
            }
        }
#endif
        return true;
    }
    return errno == EPERM;
#endif
}

const ModelManifestEntry* LazyModelSupervisor::resolve_model_locked(const std::string& requested_model,
                                                                    bool               allow_default) const {
    const std::string q = trim_ws(requested_model);
    if (!q.empty()) {
        for (const auto& e : manifest_.models) {
            if (iequals_ascii(e.id, q)) return &e;
        }
        for (const auto& e : manifest_.models) {
            for (const auto& al : e.aliases) {
                if (iequals_ascii(al, q)) return &e;
            }
        }
        return nullptr;
    }
    if (!allow_default) return nullptr;
    for (const auto& e : manifest_.models) {
        for (const auto& al : e.aliases) {
            if (iequals_ascii(al, "default")) return &e;
        }
    }
    return manifest_.models.empty() ? nullptr : &manifest_.models.front();
}

int LazyModelSupervisor::effective_idle_unload_sec(const ModelManifestEntry& entry) const noexcept {
    if (entry.pinned) return 0;
    if (entry.idle_unload_sec >= 0) return entry.idle_unload_sec;
    return cfg_.idle_unload_sec;
}

int LazyModelSupervisor::effective_upstream_timeout_sec(const ModelManifestEntry& entry) const noexcept {
    if (entry.upstream_timeout_sec > 0) {
        return std::clamp(entry.upstream_timeout_sec, 5, 3600);
    }
    return std::max(1, cfg_.upstream_timeout_sec);
}

void LazyModelSupervisor::release_lease(const std::shared_ptr<ModelSlot>& slot) noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    if (slot->in_flight > 0) {
        slot->in_flight--;
    }
    slot->last_used = std::chrono::steady_clock::now();
    cv_.notify_all();
}

void LazyModelSupervisor::stop_slot_locked(std::unique_lock<std::mutex>&     lk,
                                           const std::shared_ptr<ModelSlot>& slot,
                                           bool                              count_eviction) {
    if (slot->state == SlotState::Draining || slot->state == SlotState::Stopping) {
        cv_.wait(lk, [&]() { return slots_.find(slot->entry.id) == slots_.end() || slots_[slot->entry.id] != slot; });
        return;
    }
    slot->state = SlotState::Draining;
    cv_.notify_all();

    const auto drain_deadline = std::chrono::steady_clock::now() +
                                std::chrono::seconds(std::max(1, cfg_.drain_timeout_sec));
    cv_.wait_until(lk, drain_deadline, [&]() { return slot->in_flight == 0; });

    slot->state = SlotState::Stopping;
    cv_.notify_all();

    lk.unlock();
    slot->proc.stop_graceful(cfg_.graceful_stop_timeout_ms);
    lk.lock();

    auto it = slots_.find(slot->entry.id);
    if (it != slots_.end() && it->second == slot) {
        slots_.erase(it);
        if (count_eviction) {
            total_evictions_++;
        }
    }
    cv_.notify_all();
}

bool LazyModelSupervisor::ensure_model_ready(const ModelManifestEntry& entry,
                                             ModelLease&               out_lease,
                                             int&                      out_http_status,
                                             int&                      out_retry_after,
                                             std::string&              out_err) {
    out_http_status = 503;
    out_retry_after = 0;

    std::unique_lock<std::mutex> lk(mu_);
    while (true) {
        if (stopping_) {
            out_err = "supervisor is shutting down";
            return false;
        }

        auto it = slots_.find(entry.id);
        if (it != slots_.end()) {
            auto slot = it->second;
            if (slot->state == SlotState::Ready) {
                if (!slot->proc.is_alive()) {
                    // Child crashed unexpectedly; reap and respawn cleanly.
                    stop_slot_locked(lk, slot, /*count_eviction=*/true);
                    continue;
                }
                slot->in_flight++;
                slot->last_used = std::chrono::steady_clock::now();
                out_lease = ModelLease(this, slot, entry.id, entry.upstream_host, entry.upstream_port,
                                       effective_upstream_timeout_sec(entry));
                return true;
            }
            if (slot->state == SlotState::Loading) {
                if (pending_waiters_ >= cfg_.max_wait_queue) {
                    out_http_status = 503;
                    out_retry_after = 5;
                    out_err = "model load wait queue full; retry shortly";
                    return false;
                }
                auto outcome = slot->spawn_outcome;
                pending_waiters_++;
                cv_.wait(lk, [&]() { return (outcome && outcome->done) || stopping_; });
                pending_waiters_--;
                if (stopping_) {
                    out_err = "supervisor is shutting down";
                    return false;
                }
                if (!outcome || !outcome->ok) {
                    out_err = (outcome && !outcome->error.empty()) ? outcome->error : "model failed to start";
                    return false;
                }
                continue;
            }
            // Slot is Draining or Stopping: wait until removed, then retry.
            if (pending_waiters_ >= cfg_.max_wait_queue) {
                out_http_status = 503;
                out_retry_after = 5;
                out_err = "model transition wait queue full; retry shortly";
                return false;
            }
            pending_waiters_++;
            cv_.wait(lk, [&]() {
                auto cur = slots_.find(entry.id);
                return cur == slots_.end() || cur->second != slot || stopping_;
            });
            pending_waiters_--;
            continue;
        }

        // Prevent two concurrent slots from sharing the same upstream host:port (misrouting/false-READY).
        std::shared_ptr<ModelSlot> port_conflict;
        for (const auto& [id, s] : slots_) {
            if (s->entry.upstream_host == entry.upstream_host &&
                s->entry.upstream_port == entry.upstream_port) {
                port_conflict = s;
                break;
            }
        }
        if (port_conflict) {
            if (port_conflict->entry.pinned) {
                out_err = "upstream port " + std::to_string(entry.upstream_port) +
                          " is pinned by model '" + port_conflict->entry.id + "'";
                return false;
            }
            if (port_conflict->state == SlotState::Ready) {
                std::printf("[strix-link-proxy] Evicting model '%s' sharing upstream %s:%d to load '%s'\n",
                            port_conflict->entry.id.c_str(),
                            entry.upstream_host.c_str(), entry.upstream_port,
                            entry.id.c_str());
                std::fflush(stdout);
                stop_slot_locked(lk, port_conflict, /*count_eviction=*/true);
                continue;
            }
            if (pending_waiters_ >= cfg_.max_wait_queue) {
                out_http_status = 503;
                out_retry_after = 5;
                out_err = "port transition wait queue full; retry shortly";
                return false;
            }
            pending_waiters_++;
            cv_.wait(lk, [&]() {
                auto cur = slots_.find(port_conflict->entry.id);
                return stopping_ || cur == slots_.end() || cur->second != port_conflict ||
                       cur->second->state == SlotState::Ready;
            });
            pending_waiters_--;
            continue;
        }

        // Need to spawn entry.id. First enforce max_loaded_models via LRU eviction.
        if (static_cast<int>(slots_.size()) >= cfg_.max_loaded_models) {
            std::shared_ptr<ModelSlot> victim;
            bool has_non_pinned_busy = false;
            for (const auto& [id, s] : slots_) {
                if (s->entry.pinned) continue;
                if (s->state == SlotState::Ready) {
                    if (!victim || s->last_used < victim->last_used) {
                        victim = s;
                    }
                } else {
                    has_non_pinned_busy = true;
                }
            }
            if (!victim) {
                if (!has_non_pinned_busy) {
                    out_err = "all loaded model slots are pinned; cannot load '" + entry.id + "'";
                    return false;
                }
                if (pending_waiters_ >= cfg_.max_wait_queue) {
                    out_http_status = 503;
                    out_retry_after = 5;
                    out_err = "model swap wait queue full; retry shortly";
                    return false;
                }
                const size_t prev_count = slots_.size();
                pending_waiters_++;
                cv_.wait(lk, [&]() {
                    if (stopping_ || slots_.size() < prev_count) return true;
                    for (const auto& [id, s] : slots_) {
                        if (!s->entry.pinned && s->state == SlotState::Ready) return true;
                    }
                    return false;
                });
                pending_waiters_--;
                continue;
            }

            std::printf("[strix-link-proxy] Evicting LRU model '%s' to load '%s'\n",
                        victim->entry.id.c_str(), entry.id.c_str());
            std::fflush(stdout);
            stop_slot_locked(lk, victim, /*count_eviction=*/true);
            continue;
        }

        // Reserve slot in Loading state (single-flight).
        auto slot           = std::make_shared<ModelSlot>();
        slot->entry         = entry;
        slot->state         = SlotState::Loading;
        slot->last_used     = std::chrono::steady_clock::now();
        slot->spawn_outcome = std::make_shared<SpawnOutcome>();
        slots_[entry.id]    = slot;
        total_spawns_++;
        cv_.notify_all();

        std::printf("[strix-link-proxy] Lazy-spawning model '%s' (health=%s)\n",
                    entry.id.c_str(), entry.health_url.c_str());
        std::fflush(stdout);

        // Perform spawn + health poll outside mu_.
        lk.unlock();
        std::string spawn_err;
        bool spawned = slot->proc.spawn(entry.cmd, spawn_err);
        bool ready   = false;
        if (spawned) {
            const auto deadline = std::chrono::steady_clock::now() +
                                  std::chrono::seconds(std::max(1, cfg_.startup_timeout_sec));
            while (std::chrono::steady_clock::now() < deadline) {
                {
                    std::lock_guard<std::mutex> chk(mu_);
                    if (stopping_ || slot->cancel_requested) {
                        spawn_err = "model startup cancelled";
                        break;
                    }
                }
                if (!slot->proc.is_alive()) {
                    spawn_err = "model process exited before becoming healthy" + slot->proc.exit_reason_suffix();
                    break;
                }
                const LocalHttpGetResult h = local_http_get(
                    entry.upstream_host, entry.upstream_port, entry.health_path,
                    /*connect_timeout_ms=*/500, /*read_timeout_ms=*/1000);
                if (h.transport_ok && h.status_code >= 200 && h.status_code < 300) {
                    ready = true;
                    break;
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(cfg_.health_poll_interval_ms));
            }
            if (!ready && spawn_err.empty()) {
                spawn_err = "timed out waiting for model health check after " +
                            std::to_string(cfg_.startup_timeout_sec) + "s";
            }
        }

        if (!ready) {
            if (spawned) {
                slot->proc.stop_graceful(cfg_.graceful_stop_timeout_ms);
            }
            lk.lock();
            slot->spawn_outcome->ok    = false;
            slot->spawn_outcome->error = spawn_err;
            slot->spawn_outcome->done  = true;
            auto cur = slots_.find(entry.id);
            if (cur != slots_.end() && cur->second == slot) {
                slots_.erase(cur);
            }
            cv_.notify_all();
            out_err = spawn_err;
            return false;
        }

        lk.lock();
        if (stopping_ || slot->cancel_requested) {
            slot->state = SlotState::Stopping;
            cv_.notify_all();
            lk.unlock();
            slot->proc.stop_graceful(cfg_.graceful_stop_timeout_ms);
            lk.lock();
            slot->spawn_outcome->ok    = false;
            slot->spawn_outcome->error = "model startup cancelled";
            slot->spawn_outcome->done  = true;
            auto cur = slots_.find(entry.id);
            if (cur != slots_.end() && cur->second == slot) {
                slots_.erase(cur);
                total_evictions_++;
            }
            cv_.notify_all();
            out_err = "model startup cancelled";
            return false;
        }

        slot->state               = SlotState::Ready;
        slot->last_used           = std::chrono::steady_clock::now();
        slot->in_flight           = 1;
        slot->spawn_outcome->ok   = true;
        slot->spawn_outcome->done = true;
        cv_.notify_all();

        std::printf("[strix-link-proxy] Model '%s' ready (pid=%lld)\n",
                    entry.id.c_str(), static_cast<long long>(slot->proc.os_pid.load(std::memory_order_acquire)));
        std::fflush(stdout);

        out_lease = ModelLease(this, slot, entry.id, entry.upstream_host, entry.upstream_port,
                               effective_upstream_timeout_sec(entry));
        return true;
    }
}

void LazyModelSupervisor::reaper_loop() {
    int min_ttl_sec = cfg_.idle_unload_sec;
    for (const auto& e : manifest_.models) {
        const int t = effective_idle_unload_sec(e);
        if (t > 0 && (min_ttl_sec <= 0 || t < min_ttl_sec)) {
            min_ttl_sec = t;
        }
    }
    int poll_ms = 1000;
    if (min_ttl_sec > 0) {
        poll_ms = std::clamp((min_ttl_sec * 1000) / 4, 100, 1000);
    }

    std::unique_lock<std::mutex> lk(mu_);
    while (!stopping_) {
        cv_.wait_for(lk, std::chrono::milliseconds(poll_ms), [&]() { return stopping_; });
        if (stopping_) break;

        const auto now = std::chrono::steady_clock::now();
        std::vector<std::shared_ptr<ModelSlot>> to_evict;
        for (const auto& [id, slot] : slots_) {
            if (slot->state != SlotState::Ready) continue;
            if (!slot->proc.is_alive()) {
                to_evict.push_back(slot);
                continue;
            }
            const int ttl = effective_idle_unload_sec(slot->entry);
            if (ttl > 0 && slot->in_flight == 0) {
                const auto idle_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                    now - slot->last_used).count();
                if (idle_ms >= static_cast<long long>(ttl) * 1000LL) {
                    to_evict.push_back(slot);
                }
            }
        }

        for (const auto& victim : to_evict) {
            if (stopping_) break;
            if (victim->state != SlotState::Ready) continue;
            // Re-verify idle state after any prior lock release.
            if (victim->proc.is_alive()) {
                const int ttl = effective_idle_unload_sec(victim->entry);
                if (ttl <= 0 || victim->in_flight > 0) continue;
                const auto idle_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                    std::chrono::steady_clock::now() - victim->last_used).count();
                if (idle_ms < static_cast<long long>(ttl) * 1000LL) continue;
            }
            std::printf("[strix-link-proxy] Idle-evicting model '%s' (pid=%lld)\n",
                        victim->entry.id.c_str(), static_cast<long long>(victim->proc.os_pid.load(std::memory_order_acquire)));
            std::fflush(stdout);
            stop_slot_locked(lk, victim, /*count_eviction=*/true);
        }
    }
}

SupervisorStatsSnapshot LazyModelSupervisor::stats_snapshot() const {
    std::lock_guard<std::mutex> lk(mu_);
    SupervisorStatsSnapshot snap;
    snap.total_spawns    = total_spawns_;
    snap.total_evictions = total_evictions_;
    bool has_ready    = false;
    bool has_loading  = false;
    bool has_stopping = false;
    for (const auto& [id, slot] : slots_) {
        SlotStatusSnapshot ss;
        ss.model_id  = slot->entry.id;
        ss.state     = slot->state;
        ss.in_flight = slot->in_flight;
        ss.pid       = slot->proc.os_pid.load(std::memory_order_acquire);
        ss.pinned    = slot->entry.pinned;
        if (slot->state == SlotState::Ready) has_ready = true;
        else if (slot->state == SlotState::Loading) has_loading = true;
        else if (slot->state == SlotState::Draining || slot->state == SlotState::Stopping) has_stopping = true;
        snap.slots.push_back(std::move(ss));
    }
    snap.overall_status = has_ready ? "ready"
                        : (has_loading ? "loading"
                        : (has_stopping ? "stopping" : "sleeping"));
    return snap;
}

std::string LazyModelSupervisor::available_models_json_locked() const {
    std::ostringstream oss;
    oss << "[";
    for (size_t i = 0; i < manifest_.models.size(); ++i) {
        if (i > 0) oss << ",";
        oss << "\"" << json_escape(manifest_.models[i].id) << "\"";
    }
    oss << "]";
    return oss.str();
}

bool LazyModelSupervisor::handle_health(strix::link::LinkResponseWriter& writer) {
    while (true) {
        std::shared_ptr<ModelSlot> ready_slot;
        std::string ready_id;
        std::string ready_host;
        int         ready_port = 0;
        std::string ready_health_path;
        std::string loading_model;
        bool has_stopping = false;
        std::string available_json;
        std::string loaded_models_json;
        {
            std::unique_lock<std::mutex> lk(mu_);
            available_json = available_models_json_locked();
            std::vector<std::string> ready_ids;
            for (const auto& [id, slot] : slots_) {
                if (slot->state == SlotState::Ready) {
                    if (!ready_slot) ready_slot = slot;
                    ready_ids.push_back(id);
                } else if (slot->state == SlotState::Loading && loading_model.empty()) {
                    loading_model = id;
                } else if (slot->state == SlotState::Draining || slot->state == SlotState::Stopping) {
                    has_stopping = true;
                }
            }
            if (ready_slot) {
                if (!ready_slot->proc.is_alive()) {
                    stop_slot_locked(lk, ready_slot, /*count_eviction=*/true);
                    continue;
                }
                ready_id          = ready_slot->entry.id;
                ready_host        = ready_slot->entry.upstream_host;
                ready_port        = ready_slot->entry.upstream_port;
                ready_health_path = ready_slot->entry.health_path;
            }
            if (!ready_ids.empty()) {
                std::ostringstream lm;
                lm << "[";
                for (size_t i = 0; i < ready_ids.size(); ++i) {
                    if (i > 0) lm << ",";
                    lm << "\"" << json_escape(ready_ids[i]) << "\"";
                }
                lm << "]";
                loaded_models_json = lm.str();
            }
        }

        if (ready_slot) {
            const LocalHttpGetResult h = local_http_get(
                ready_host,
                ready_port,
                ready_health_path,
                /*connect_timeout_ms=*/1000,
                /*read_timeout_ms=*/2000);
            if (h.transport_ok && h.status_code >= 200 && h.status_code < 300) {
                std::string body = trim_ws(h.body);
                if (!body.empty() && body.front() == '{' && body.back() == '}') {
                    const std::string extra =
                        "\"warm\":true,\"loaded_model\":\"" + json_escape(ready_id) +
                        "\",\"loaded_models\":" + loaded_models_json;
                    const std::string inner = trim_ws(body.substr(1, body.size() - 2));
                    body = inner.empty() ? ("{" + extra + "}") : ("{" + inner + "," + extra + "}");
                } else {
                    body = "{\"status\":\"ok\",\"warm\":true,\"loaded_model\":\"" +
                           json_escape(ready_id) +
                           "\",\"loaded_models\":" + loaded_models_json + "}";
                }
                writer.send_response(h.status_code, "application/json", body);
                return true;
            }
            // Re-lock before inspecting slot state or ChildProcess::is_alive().
            bool still_ready_alive = false;
            {
                std::lock_guard<std::mutex> lk(mu_);
                still_ready_alive = (ready_slot->state == SlotState::Ready && ready_slot->proc.is_alive());
            }
            if (still_ready_alive) {
                writer.send_response(
                    503, "application/json",
                    "{\"status\":\"unhealthy\",\"warm\":false,\"loaded_model\":\"" +
                        json_escape(ready_id) + "\"}");
                return true;
            }
            continue;
        }

        if (!loading_model.empty()) {
            const std::string body =
                "{\"status\":\"loading\",\"warm\":false,\"loading_model\":\"" +
                json_escape(loading_model) + "\",\"loaded_model\":null,\"available_models\":" +
                available_json + "}";
            writer.send_response(200, "application/json", body);
            return true;
        }

        if (has_stopping) {
            const std::string body =
                "{\"status\":\"stopping\",\"warm\":false,\"loaded_model\":null,\"available_models\":" +
                available_json + "}";
            writer.send_response(200, "application/json", body);
            return true;
        }

        const std::string body =
            "{\"status\":\"sleeping\",\"warm\":false,\"loaded_model\":null,\"available_models\":" +
            available_json + "}";
        writer.send_response(200, "application/json", body);
        return true;
    }
}

bool LazyModelSupervisor::handle_models(strix::link::LinkResponseWriter& writer) {
    std::lock_guard<std::mutex> lk(mu_);
    std::ostringstream oss;
    oss << "{\"object\":\"list\",\"data\":[";
    for (size_t i = 0; i < manifest_.models.size(); ++i) {
        const auto& e = manifest_.models[i];
        SlotState st = SlotState::Sleeping;
        auto it = slots_.find(e.id);
        if (it != slots_.end()) {
            st = it->second->state;
        }
        if (i > 0) oss << ",";
        oss << "{\"id\":\"" << json_escape(e.id) << "\""
            << ",\"object\":\"model\""
            << ",\"owned_by\":\"glacier-lazy-proxy\""
            << ",\"glacier_state\":\"" << slot_state_to_string(st) << "\""
            << ",\"vram_gb\":" << e.vram_gb
            << ",\"pinned\":" << (e.pinned ? "true" : "false")
            << ",\"aliases\":[";
        for (size_t j = 0; j < e.aliases.size(); ++j) {
            if (j > 0) oss << ",";
            oss << "\"" << json_escape(e.aliases[j]) << "\"";
        }
        oss << "]}";
    }
    oss << "]}";
    writer.send_response(200, "application/json", oss.str());
    return true;
}

bool LazyModelSupervisor::check_admin_auth(const strix::link::LinkServerRequest& req,
                                           strix::link::LinkResponseWriter&      writer) const {
    if (cfg_.admin_api_key.empty()) {
        // StrixLink-PQ mutual PSK authentication already guards every connection.
        return true;
    }
    const std::string auth = req.header("authorization");
    constexpr const char* kBearer = "Bearer ";
    std::string token;
    if (auth.size() > 7 && to_lower_ascii(auth.substr(0, 7)) == to_lower_ascii(kBearer)) {
        token = trim_ws(auth.substr(7));
    }
    bool ok = false;
    if (token.size() == cfg_.admin_api_key.size()) {
        ok = strix::link::crypto::constant_time_equal(
            reinterpret_cast<const uint8_t*>(token.data()),
            reinterpret_cast<const uint8_t*>(cfg_.admin_api_key.data()),
            token.size());
    }
    if (!ok) {
        writer.send_response(401, "application/json",
                             make_error_json("Unauthorized admin request", "authentication_error"));
        return false;
    }
    return true;
}

bool LazyModelSupervisor::handle_admin_unload(const strix::link::LinkServerRequest& req,
                                              strix::link::LinkResponseWriter&      writer) {
    if (!check_admin_auth(req, writer)) return true;

    const std::string target_raw = trim_ws(get_json_str(req.body, "model", ""));
    std::vector<std::string> unloaded;

    std::unique_lock<std::mutex> lk(mu_);
    std::vector<std::string> target_ids;
    if (!target_raw.empty()) {
        const auto* entry = resolve_model_locked(target_raw, /*allow_default=*/false);
        if (!entry) {
            writer.send_response(404, "application/json",
                                 make_error_json("Unknown model '" + target_raw + "'", "not_found_error"));
            return true;
        }
        target_ids.push_back(entry->id);
    } else {
        target_ids.reserve(slots_.size());
        for (const auto& [id, slot] : slots_) {
            target_ids.push_back(id);
        }
    }

    for (const auto& id : target_ids) {
        auto it = slots_.find(id);
        if (it == slots_.end()) continue;
        auto slot = it->second;
        if (slot->state == SlotState::Loading) {
            slot->cancel_requested = true;
            cv_.notify_all();
            cv_.wait(lk, [&]() {
                auto cur = slots_.find(id);
                return cur == slots_.end() || cur->second != slot || stopping_;
            });
            unloaded.push_back(id);
        } else if (slot->state == SlotState::Ready) {
            stop_slot_locked(lk, slot, /*count_eviction=*/true);
            unloaded.push_back(id);
        } else {
            cv_.wait(lk, [&]() {
                auto cur = slots_.find(id);
                return cur == slots_.end() || cur->second != slot || stopping_;
            });
            unloaded.push_back(id);
        }
    }

    const std::string status = slots_.empty() ? "sleeping" : "ready";
    std::ostringstream oss;
    oss << "{\"status\":\"" << status << "\",\"unloaded\":[";
    for (size_t i = 0; i < unloaded.size(); ++i) {
        if (i > 0) oss << ",";
        oss << "\"" << json_escape(unloaded[i]) << "\"";
    }
    oss << "]}";
    writer.send_response(200, "application/json", oss.str());
    return true;
}

bool LazyModelSupervisor::handle_admin_load(const strix::link::LinkServerRequest& req,
                                            strix::link::LinkResponseWriter&      writer) {
    if (!check_admin_auth(req, writer)) return true;

    const std::string req_model = trim_ws(get_json_str(req.body, "model", ""));
    ModelManifestEntry target;
    {
        std::lock_guard<std::mutex> lk(mu_);
        const auto* entry = resolve_model_locked(req_model, /*allow_default=*/true);
        if (!entry) {
            writer.send_response(404, "application/json",
                                 make_error_json("Unknown model '" + req_model + "'", "not_found_error"));
            return true;
        }
        target = *entry;
    }

    ModelLease lease;
    int status = 503;
    int retry_after = 0;
    std::string err;
    if (!ensure_model_ready(target, lease, status, retry_after, err)) {
        std::vector<std::pair<std::string, std::string>> hdrs;
        if (retry_after > 0) hdrs.emplace_back("Retry-After", std::to_string(retry_after));
        writer.send_response(status, "application/json", make_error_json(err), hdrs);
        return true;
    }
    lease.release();
    writer.send_response(200, "application/json",
                         "{\"status\":\"ready\",\"warm\":true,\"loaded_model\":\"" +
                             json_escape(target.id) + "\"}");
    return true;
}

bool LazyModelSupervisor::handle_http_request(const strix::link::LinkServerRequest& req,
                                              strix::link::LinkResponseWriter&      writer,
                                              const std::string&                    peer_str) {
    const size_t qpos = req.path.find('?');
    const std::string clean_path = (qpos == std::string::npos) ? req.path : req.path.substr(0, qpos);
    if (clean_path == "/health") {
        if (req.method == "GET" || req.method == "HEAD") {
            return handle_health(writer);
        }
        writer.send_response(405, "application/json",
                             make_error_json("Method not allowed on /health", "invalid_request_error"));
        return true;
    }
    if (clean_path == "/v1/models") {
        if (req.method == "GET" || req.method == "HEAD") {
            return handle_models(writer);
        }
        writer.send_response(405, "application/json",
                             make_error_json("Method not allowed on /v1/models", "invalid_request_error"));
        return true;
    }
    if (clean_path == "/v1/admin/unload") {
        if (req.method == "POST") {
            return handle_admin_unload(req, writer);
        }
        writer.send_response(405, "application/json",
                             make_error_json("Method not allowed on /v1/admin/unload", "invalid_request_error"));
        return true;
    }
    if (clean_path == "/v1/admin/load") {
        if (req.method == "POST") {
            return handle_admin_load(req, writer);
        }
        writer.send_response(405, "application/json",
                             make_error_json("Method not allowed on /v1/admin/load", "invalid_request_error"));
        return true;
    }
    if (clean_path.rfind("/v1/admin", 0) == 0) {
        writer.send_response(404, "application/json",
                             make_error_json("Unknown admin endpoint", "not_found_error"));
        return true;
    }

    // Only allow waking a sleeping model on explicit inference/API routes so probes,
    // favicons, OPTIONS, or mismatched methods never trigger a cold spawn.
    const bool is_wake_route =
        (req.method == "POST") &&
        (clean_path == "/completion" || clean_path.rfind("/v1/", 0) == 0);
    if (!is_wake_route) {
        writer.send_response(404, "application/json",
                             make_error_json("Endpoint not found on lazy proxy", "not_found_error"));
        return true;
    }

    // Inference / general API request: wake matching model (holding HTTP headers until READY).
    const std::string req_model = trim_ws(get_json_str(req.body, "model", ""));
    ModelManifestEntry target;
    {
        std::lock_guard<std::mutex> lk(mu_);
        const auto* entry = resolve_model_locked(req_model, /*allow_default=*/true);
        if (!entry) {
            writer.send_response(404, "application/json",
                                 make_error_json("Unknown model '" + req_model + "'", "not_found_error"));
            return true;
        }
        target = *entry;
    }

    ModelLease lease;
    int status = 503;
    int retry_after = 0;
    std::string err;
    if (!ensure_model_ready(target, lease, status, retry_after, err)) {
        std::printf("[strix-link-proxy] lazy-load error (%s %s model=%s from %s): %s\n",
                    req.method.c_str(), req.path.c_str(), target.id.c_str(),
                    peer_str.c_str(), err.c_str());
        std::fflush(stdout);
        std::vector<std::pair<std::string, std::string>> hdrs;
        if (retry_after > 0) hdrs.emplace_back("Retry-After", std::to_string(retry_after));
        writer.send_response(status, "application/json", make_error_json(err), hdrs);
        return true;
    }

    std::string fwd_err;
    const bool fwd_ok = strix::link::forward_http_to_local_upstream(
        lease.upstream_host(), lease.upstream_port(), req, writer,
        /*connect_timeout_ms=*/2000,
        /*read_timeout_ms=*/std::max(1, lease.upstream_timeout_sec()) * 1000,
        &fwd_err);
    if (!fwd_ok) {
        std::printf("[strix-link-proxy] upstream error (%s %s model=%s from %s): %s\n",
                    req.method.c_str(), req.path.c_str(), target.id.c_str(),
                    peer_str.c_str(), fwd_err.c_str());
        std::fflush(stdout);
    }
    return !writer.broken();
}

} // namespace strix::proxy
