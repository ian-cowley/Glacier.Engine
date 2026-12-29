#pragma once

#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace strix::link {

// ---------------------------------------------------------------------------
// Platform-independent native socket handle (matches SOCKET on Win64 / int on POSIX)
// without pulling <winsock2.h> into public headers.
// ---------------------------------------------------------------------------
#ifdef _WIN32
using NativeSocket = uintptr_t;
inline constexpr NativeSocket kInvalidSocket = static_cast<NativeSocket>(~uintptr_t(0));
#else
using NativeSocket = int;
inline constexpr NativeSocket kInvalidSocket = -1;
#endif

// ---------------------------------------------------------------------------
// StrixLink-PQ v1 protocol constants
// ---------------------------------------------------------------------------
inline constexpr uint8_t  kMagic[4]           = {'S', 'L', 'P', 'Q'};
inline constexpr uint8_t  kProtocolVersion    = 0x01;

inline constexpr size_t   kPskSize            = 32;
inline constexpr size_t   kNonceSize          = 32;
inline constexpr size_t   kX25519KeySize      = 32;
inline constexpr size_t   kMlKem768EkSize     = 1184;
inline constexpr size_t   kMlKem768DkSize     = 2400;
inline constexpr size_t   kMlKem768CtSize     = 1088;
inline constexpr size_t   kMlKem768SsSize     = 32;
inline constexpr size_t   kAeadKeySize        = 32;
inline constexpr size_t   kAeadIvPrefixSize   = 4;
inline constexpr size_t   kAeadNonceSize      = 12;
inline constexpr size_t   kAeadTagSize        = 16;
inline constexpr size_t   kMacSize            = 32;

inline constexpr size_t   kClientHelloSize    = 4 + 1 + kNonceSize + kX25519KeySize + kMlKem768EkSize + kMacSize; // 1285
inline constexpr size_t   kServerHelloSize    = 4 + 1 + kNonceSize + kX25519KeySize + kMlKem768CtSize + kMacSize; // 1189
inline constexpr size_t   kFrameHeaderSize    = 5;  // uint32_t body_len (BE) + uint8_t flags
inline constexpr uint32_t kMaxFrameBodyBytes  = 64u * 1024u * 1024u;

inline constexpr uint8_t  kFlagCompressed     = 0x01;
inline constexpr uint8_t  kFlagStreamChunk    = 0x02;
inline constexpr uint8_t  kFlagStreamEnd      = 0x04;
inline constexpr uint8_t  kFlagKeepalivePing  = 0x08;

// ---------------------------------------------------------------------------
// Cryptographic primitives (pure C++20, zero external dependencies)
// ---------------------------------------------------------------------------
namespace crypto {

void secure_zero(void* ptr, size_t len) noexcept;
bool constant_time_equal(const uint8_t* a, const uint8_t* b, size_t len) noexcept;
bool random_bytes(uint8_t* dst, size_t len);

// SHA-256 / HMAC-SHA256 / HKDF-SHA256 (RFC 5869)
void sha256(const uint8_t* data, size_t len, uint8_t out[32]);
void hmac_sha256(const uint8_t* key, size_t key_len,
                 const uint8_t* data, size_t data_len,
                 uint8_t out[32]);
void hkdf_extract_sha256(const uint8_t* salt, size_t salt_len,
                         const uint8_t* ikm, size_t ikm_len,
                         uint8_t prk[32]);
bool hkdf_expand_sha256(const uint8_t prk[32],
                        const uint8_t* info, size_t info_len,
                        uint8_t* okm, size_t okm_len);
bool hkdf_sha256(const uint8_t* salt, size_t salt_len,
                 const uint8_t* ikm, size_t ikm_len,
                 const uint8_t* info, size_t info_len,
                 uint8_t* okm, size_t okm_len);

// FIPS 202 SHA3-256 / SHA3-512 / SHAKE128 / SHAKE256
void sha3_256(const uint8_t* data, size_t len, uint8_t out[32]);
void sha3_512(const uint8_t* data, size_t len, uint8_t out[64]);
void shake128(const uint8_t* data, size_t len, uint8_t* out, size_t out_len);
void shake256(const uint8_t* data, size_t len, uint8_t* out, size_t out_len);

// RFC 7748 X25519 (constant-time Montgomery ladder; rejects all-zero shared secret)
bool x25519_scalarmult(uint8_t out[32], const uint8_t scalar[32], const uint8_t point[32]);
void x25519_public_from_private(uint8_t pub[32], const uint8_t priv[32]);
bool x25519_keygen(uint8_t priv[32], uint8_t pub[32]);

// FIPS 203 ML-KEM-768 (k=3, n=256, q=3329, eta1=2, eta2=2, du=10, dv=4, implicit rejection)
void mlkem768_keygen_internal(const uint8_t d[32], const uint8_t z[32],
                              uint8_t ek[kMlKem768EkSize], uint8_t dk[kMlKem768DkSize]);
bool mlkem768_encaps_internal(const uint8_t ek[kMlKem768EkSize], const uint8_t m[32],
                              uint8_t ct[kMlKem768CtSize], uint8_t ss[kMlKem768SsSize]);
bool mlkem768_keygen(uint8_t ek[kMlKem768EkSize], uint8_t dk[kMlKem768DkSize]);
bool mlkem768_encaps(const uint8_t ek[kMlKem768EkSize],
                     uint8_t ct[kMlKem768CtSize], uint8_t ss[kMlKem768SsSize]);
void mlkem768_decaps(const uint8_t dk[kMlKem768DkSize],
                     const uint8_t ct[kMlKem768CtSize],
                     uint8_t ss[kMlKem768SsSize]);

// RFC 8439 ChaCha20-Poly1305 AEAD
void chacha20_xor(const uint8_t key[32], uint32_t counter, const uint8_t nonce[12],
                  const uint8_t* in, uint8_t* out, size_t len);
void poly1305_mac(const uint8_t key[32], const uint8_t* msg, size_t msg_len, uint8_t tag[16]);
void chacha20_poly1305_encrypt(const uint8_t key[32], const uint8_t nonce[12],
                               const uint8_t* aad, size_t aad_len,
                               const uint8_t* pt, size_t pt_len,
                               uint8_t* ct, uint8_t tag[16]);
bool chacha20_poly1305_decrypt(const uint8_t key[32], const uint8_t nonce[12],
                               const uint8_t* aad, size_t aad_len,
                               const uint8_t* ct, size_t ct_len,
                               const uint8_t tag[16],
                               uint8_t* pt);

} // namespace crypto

// ---------------------------------------------------------------------------
// Built-in fast LZ77/LZ4-style block compression (zero external deps)
// ---------------------------------------------------------------------------
std::vector<uint8_t> compress_fast(const uint8_t* data, size_t len);
bool                 decompress_fast(const uint8_t* data, size_t len,
                                     std::vector<uint8_t>& out,
                                     size_t max_output_bytes = kMaxFrameBodyBytes);

// ---------------------------------------------------------------------------
// Pre-Shared Key container (auto-wipes on destruction; never log/print bytes)
// ---------------------------------------------------------------------------
struct Psk {
    std::array<uint8_t, kPskSize> bytes{};
    bool                          valid = false;

    Psk() = default;
    ~Psk() { clear(); }
    Psk(const Psk& other) = default;
    Psk& operator=(const Psk& other) = default;
    Psk(Psk&& other) noexcept : bytes(other.bytes), valid(other.valid) { other.clear(); }
    Psk& operator=(Psk&& other) noexcept {
        if (this != &other) {
            clear();
            bytes = other.bytes;
            valid = other.valid;
            other.clear();
        }
        return *this;
    }

    void clear() noexcept {
        crypto::secure_zero(bytes.data(), bytes.size());
        valid = false;
    }

    uint64_t pool_fingerprint() const;
};

// Parse PSK from 64-char hex string, exact 32-byte binary, or SHA-256(trimmed passphrase).
bool parse_psk_string(const std::string& text, Psk& out_psk, std::string* out_err = nullptr);
bool load_psk_from_file(const std::string& path, Psk& out_psk, std::string* out_err = nullptr);
bool load_psk_from_env(const std::string& env_var, Psk& out_psk, std::string* out_err = nullptr);

// ---------------------------------------------------------------------------
// Socket utilities & protocol auto-detection
// ---------------------------------------------------------------------------
bool ensure_sockets_initialized();
void close_native_socket(NativeSocket fd);

// Peeks the first bytes on `fd` with MSG_PEEK without consuming them.
// Returns true iff the stream begins with the 4-byte StrixLink-PQ magic "SLPQ".
// Returns false immediately if the first byte is not 'S' (zero overhead for HTTP).
bool peek_is_strix_link(NativeSocket fd, int timeout_ms = 2000);

// ---------------------------------------------------------------------------
// Low-level authenticated encrypted frame session (1-RTT X25519 + ML-KEM-768)
// ---------------------------------------------------------------------------
struct FrameCipher {
    std::array<uint8_t, kAeadKeySize>      key{};
    std::array<uint8_t, kAeadIvPrefixSize> iv_prefix{};
    uint64_t                               seq = 0;

    FrameCipher() = default;
    ~FrameCipher() { clear(); }
    FrameCipher(const FrameCipher&) = delete;
    FrameCipher& operator=(const FrameCipher&) = delete;
    FrameCipher(FrameCipher&& other) noexcept;
    FrameCipher& operator=(FrameCipher&& other) noexcept;

    void clear() noexcept;

    // Seal a frame into wire format: [len_be32(4) | flags(1) | ct(len) | tag(16)]
    // Increments `seq` on success.
    bool seal(uint8_t flags, const uint8_t* payload, size_t payload_len,
              bool enable_compression, std::vector<uint8_t>& out_wire,
              std::string* out_err = nullptr);

    // Open a wire frame using the current expected monotonic `seq`.
    // Rejects tampered header/flags/ct/tag and replayed/out-of-order seq.
    // Increments `seq` ONLY after authentication succeeds.
    bool open(const uint8_t* wire, size_t wire_len,
              uint8_t& out_flags, std::vector<uint8_t>& out_payload,
              std::string* out_err = nullptr);
};

class StrixLinkSession {
public:
    StrixLinkSession() = default;
    ~StrixLinkSession();
    StrixLinkSession(const StrixLinkSession&) = delete;
    StrixLinkSession& operator=(const StrixLinkSession&) = delete;
    StrixLinkSession(StrixLinkSession&& other) noexcept;
    StrixLinkSession& operator=(StrixLinkSession&& other) noexcept;

    // Connect TCP to host:port with TCP_NODELAY and perform 1-RTT PQ handshake.
    bool connect_and_handshake(const std::string& host, int port, const Psk& psk,
                               int connect_timeout_ms = 2000,
                               int handshake_timeout_ms = 5000,
                               bool compress = true,
                               std::string* out_err = nullptr);

    // Perform client or server 1-RTT handshake over an already-connected socket.
    // Takes ownership of `fd` on success (caller retains ownership on failure unless close_on_fail=true).
    bool handshake_client(NativeSocket fd, const Psk& psk, int timeout_ms = 5000,
                          bool compress = true, std::string* out_err = nullptr);
    bool handshake_server(NativeSocket fd, const Psk& psk, int timeout_ms = 5000,
                          bool compress = true, std::string* out_err = nullptr);

    bool send_frame(uint8_t flags, const uint8_t* payload, size_t len,
                    int timeout_ms = 30000,
                    uint64_t* out_wire_bytes = nullptr,
                    std::string* out_err = nullptr);
    bool recv_frame(uint8_t& out_flags, std::vector<uint8_t>& out_payload,
                    int timeout_ms = 300000,
                    uint64_t* out_wire_bytes = nullptr,
                    std::string* out_err = nullptr);

    // Polls fd_ for readability up to timeout_ms: returns 1 if readable, 0 on timeout, -1 if closed/error.
    int wait_readable(int timeout_ms) const noexcept;

    bool     established() const noexcept { return established_; }
    double   handshake_ms() const noexcept { return handshake_ms_; }
    uint64_t send_seq() const noexcept { return tx_.seq; }
    uint64_t recv_seq() const noexcept { return rx_.seq; }
    bool     compress_enabled() const noexcept { return compress_; }
    void     set_compress(bool c) noexcept { compress_ = c; }
    void     close() noexcept;

private:
    NativeSocket fd_           = kInvalidSocket;
    bool         established_  = false;
    bool         compress_     = true;
    double       handshake_ms_ = 0.0;
    FrameCipher  tx_;
    FrameCipher  rx_;
};

// ---------------------------------------------------------------------------
// Persistent Keep-Alive Connection Pool (amortizes 1-RTT PQ handshake)
// ---------------------------------------------------------------------------
class StrixLinkPool {
public:
    explicit StrixLinkPool(int max_idle_per_endpoint = 8, int idle_ttl_sec = 90);
    ~StrixLinkPool();

    static StrixLinkPool& global();

    // Acquire an existing idle session or open & handshake a new one.
    std::unique_ptr<StrixLinkSession> acquire(const std::string& host,
                                              int                port,
                                              const Psk&         psk,
                                              bool               compress,
                                              int                connect_timeout_ms,
                                              int                handshake_timeout_ms,
                                              bool&              out_reused,
                                              std::string*       out_err = nullptr);

    // Return a healthy session to the pool for reuse.
    void release(const std::string&                host,
                 int                               port,
                 const Psk&                        psk,
                 bool                              compress,
                 std::unique_ptr<StrixLinkSession> session);

    void clear();

private:
    struct PooledEntry {
        std::unique_ptr<StrixLinkSession>     session;
        std::chrono::steady_clock::time_point last_used;
    };

    static std::string make_key(const std::string& host, int port, uint64_t psk_fp, bool compress);

    std::mutex                                              mu_;
    int                                                     max_idle_per_endpoint_;
    int                                                     idle_ttl_sec_;
    std::unordered_map<std::string, std::vector<PooledEntry>> pools_;
};

// ---------------------------------------------------------------------------
// High-level HTTP-over-StrixLink Client API (for TeamRouter & tools)
// ---------------------------------------------------------------------------
struct LinkHttpRequest {
    std::string method = "POST";
    std::string host;            // e.g. "192.0.2.108" (or leave empty and set base_url)
    int         port   = 8085;
    std::string base_url;        // optional: e.g. "strixs://192.0.2.108:8091"
    std::string path   = "/";    // e.g. "/v1/chat/completions"
    std::string body;
    std::string content_type = "application/json";
    std::string bearer_token;
    std::vector<std::pair<std::string, std::string>> extra_headers;
    int         connect_timeout_ms = 2000;
    int         read_timeout_ms    = 300000;
    bool        compress           = true;
};

struct LinkWireStats {
    uint64_t raw_bytes_sent  = 0;
    uint64_t wire_bytes_sent = 0;
    uint64_t raw_bytes_recv  = 0;
    uint64_t wire_bytes_recv = 0;
    double   handshake_ms    = 0.0;
    bool     reused_session  = false;
};

struct LinkHttpResponse {
    bool          transport_ok = false;
    int           status_code  = 0;
    std::string   content_type;
    std::string   body;
    std::string   error;
    double        latency_ms   = 0.0;
    LinkWireStats stats;
};

struct LinkHttpStreamResult {
    bool          transport_ok     = false;
    bool          headers_received = false;
    bool          aborted_by_cb    = false;
    int           status_code      = 0;
    std::string   content_type;
    std::string   error;
    double        latency_ms       = 0.0;
    LinkWireStats stats;
};

using LinkHeaderCallback = std::function<bool(int status_code, const std::string& content_type, bool is_sse)>;
using LinkChunkCallback  = std::function<bool(const char* data, size_t len)>;

// Pooled keep-alive PQ-AEAD HTTP request/response (auto-reconnects once on stale keep-alive EOF).
LinkHttpResponse strix_link_http_request(const LinkHttpRequest& req,
                                         const Psk&             psk,
                                         StrixLinkPool*         pool = nullptr);

// Pooled keep-alive PQ-AEAD incremental HTTP/SSE pass-through.
LinkHttpStreamResult strix_link_http_proxy_stream(const LinkHttpRequest&    req,
                                                  const Psk&                psk,
                                                  const LinkHeaderCallback& on_headers,
                                                  const LinkChunkCallback&  on_chunk,
                                                  StrixLinkPool*            pool = nullptr);

// ---------------------------------------------------------------------------
// High-level HTTP-over-StrixLink Server API (for strix-serve & strix-link-proxy)
// ---------------------------------------------------------------------------
struct LinkServerRequest {
    std::string method;
    std::string raw_target; // path + optional ?query
    std::string path;
    std::string query;
    std::string raw_http;   // full raw HTTP/1.1 request wire bytes
    std::vector<std::pair<std::string, std::string>> headers;
    std::string body;

    // Case-insensitive header lookup (pass lowercase name, e.g. "x-agent-id").
    std::string header(const std::string& lower_name) const;
};

class LinkResponseWriter {
public:
    explicit LinkResponseWriter(StrixLinkSession& session, int write_timeout_ms = 60000);

    bool send_response(int                                                     status_code,
                       const std::string&                                      content_type,
                       const std::string&                                      body,
                       const std::vector<std::pair<std::string, std::string>>& extra_headers = {});

    bool begin_stream(int                                                     status_code,
                      const std::string&                                      content_type,
                      const std::vector<std::pair<std::string, std::string>>& extra_headers = {});

    bool write_stream_chunk(const char* data, size_t len);
    bool write_stream_chunk(const std::string& chunk) {
        return write_stream_chunk(chunk.data(), chunk.size());
    }
    bool end_stream();

    // Raw pass-through helpers (used by strix-link-proxy)
    bool send_raw_buffered(const uint8_t* data, size_t len);
    bool send_raw_stream_headers(const uint8_t* hdr_data, size_t hdr_len);

    bool completed() const noexcept { return completed_; }
    bool broken() const noexcept { return broken_; }
    const std::string& last_error() const noexcept { return last_err_; }

private:
    StrixLinkSession& session_;
    int               write_timeout_ms_;
    bool              stream_started_ = false;
    bool              completed_      = false;
    bool              broken_         = false;
    std::string       last_err_;
};

// Handler returns true to keep serving subsequent requests on the persistent StrixLink session,
// or false to close the session cleanly after this request.
using LinkHttpServerHandler = std::function<bool(const LinkServerRequest& req, LinkResponseWriter& writer)>;

// Accepts an already-connected socket whose first 4 bytes are "SLPQ", performs mutual PSK +
// X25519 + ML-KEM-768 handshake, and serves sequential keep-alive HTTP requests until EOF,
// idle timeout, or handler returning false. Always closes `client_fd` before returning.
bool strix_link_accept_and_serve_http(NativeSocket                 client_fd,
                                      const Psk&                   psk,
                                      const LinkHttpServerHandler& handler,
                                      bool                         compress             = true,
                                      int                          handshake_timeout_ms = 5000,
                                      int                          idle_timeout_ms      = 120000,
                                      std::string*                 out_err              = nullptr,
                                      const std::atomic<bool>*     stop_flag            = nullptr);

// Convenience alias matching strix_server.cpp integration naming.
inline bool serve_http_over_strix_link(NativeSocket                 client_fd,
                                       const Psk&                   psk,
                                       const LinkHttpServerHandler& handler,
                                       bool                         compress             = true,
                                       int                          handshake_timeout_ms = 5000,
                                       int                          idle_timeout_ms      = 120000,
                                       std::string*                 out_err              = nullptr,
                                       const std::atomic<bool>*     stop_flag            = nullptr) {
    return strix_link_accept_and_serve_http(client_fd, psk, handler, compress,
                                            handshake_timeout_ms, idle_timeout_ms, out_err, stop_flag);
}

// ---------------------------------------------------------------------------
// Simple standalone HTTP/1.1 client helper (used by strix-link-proxy to talk
// to localhost upstream llama-server without duplicating socket logic)
// ---------------------------------------------------------------------------
bool forward_http_to_local_upstream(const std::string&       upstream_host,
                                    int                      upstream_port,
                                    const LinkServerRequest& req,
                                    LinkResponseWriter&      writer,
                                    int                      connect_timeout_ms = 2000,
                                    int                      read_timeout_ms    = 300000,
                                    std::string*             out_err            = nullptr);

} // namespace strix::link
