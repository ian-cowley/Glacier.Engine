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
#else
#include <arpa/inet.h>
#include <netinet/in.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>
#endif

#include <atomic>
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

namespace {

int g_passed = 0;
int g_failed = 0;

#define CHECK(cond)                                                                                   \
    do {                                                                                              \
        if (!(cond)) {                                                                                \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, #cond);                    \
            ++g_failed;                                                                               \
        } else {                                                                                      \
            ++g_passed;                                                                               \
        }                                                                                             \
    } while (0)

std::vector<uint8_t> hex_to_bytes(const char* hex) {
    std::vector<uint8_t> out;
    auto val = [](char c) -> int {
        if (c >= '0' && c <= '9') return c - '0';
        if (c >= 'a' && c <= 'f') return c - 'a' + 10;
        if (c >= 'A' && c <= 'F') return c - 'A' + 10;
        return -1;
    };
    const size_t n = std::strlen(hex);
    for (size_t i = 0; i + 1 < n; i += 2) {
        const int hi = val(hex[i]);
        const int lo = val(hex[i + 1]);
        if (hi >= 0 && lo >= 0) out.push_back(static_cast<uint8_t>((hi << 4) | lo));
    }
    return out;
}

std::string bytes_to_hex(const uint8_t* data, size_t len) {
    static constexpr char kHex[] = "0123456789abcdef";
    std::string s;
    s.reserve(len * 2);
    for (size_t i = 0; i < len; ++i) {
        s.push_back(kHex[data[i] >> 4]);
        s.push_back(kHex[data[i] & 0x0Fu]);
    }
    return s;
}

// ---------------------------------------------------------------------------
// 1. SHA-256 / HMAC-SHA256 / HKDF-SHA256 (RFC 5869 Test Case 1)
// ---------------------------------------------------------------------------
void test_sha256_hmac_hkdf() {
    using namespace strix::link::crypto;

    uint8_t h[32];
    const char* abc = "abc";
    sha256(reinterpret_cast<const uint8_t*>(abc), 3, h);
    CHECK(bytes_to_hex(h, 32) == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");

    // RFC 5869 Test Case 1
    const auto ikm  = hex_to_bytes("0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b");
    const auto salt = hex_to_bytes("000102030405060708090a0b0c");
    const auto info = hex_to_bytes("f0f1f2f3f4f5f6f7f8f9");
    uint8_t prk[32];
    hkdf_extract_sha256(salt.data(), salt.size(), ikm.data(), ikm.size(), prk);
    CHECK(bytes_to_hex(prk, 32) == "077709362c2e32df0ddc3f0dc47bba6390b6c73bb50f9c3122ec844ad7c2b3e5");

    uint8_t okm[42];
    CHECK(hkdf_sha256(salt.data(), salt.size(), ikm.data(), ikm.size(), info.data(), info.size(), okm, sizeof(okm)));
    CHECK(bytes_to_hex(okm, sizeof(okm)) ==
          "3cb25f25faacd57a90434f64d0362f2a2d2d0a90cf1a5a4c5db02d56ecc4c5bf34007208d5b887185865");
}

// ---------------------------------------------------------------------------
// 2. FIPS 202 SHA3-256 / SHA3-512 / SHAKE128 / SHAKE256
// ---------------------------------------------------------------------------
void test_fips202_sha3_shake() {
    using namespace strix::link::crypto;

    uint8_t out32[32], out64[64];
    sha3_256(nullptr, 0, out32);
    CHECK(bytes_to_hex(out32, 32) == "a7ffc6f8bf1ed76651c14756a061d662f580ff4de43b49fa82d80a4b80f8434a");

    const uint8_t abc[3] = {'a', 'b', 'c'};
    sha3_256(abc, 3, out32);
    CHECK(bytes_to_hex(out32, 32) == "3a985da74fe225b2045c172d6bd390bd855f086e3e9d525b46bfe24511431532");

    sha3_512(nullptr, 0, out64);
    CHECK(bytes_to_hex(out64, 64) ==
          "a69f73cca23a9ac5c8b567dc185a756e97c982164fe25859e0d1dcc1475c80a6"
          "15b2123af1f5f94c11e3e9402c3ac558f500199d95b6d3e301758586281dcd26");

    shake128(nullptr, 0, out32, 32);
    CHECK(bytes_to_hex(out32, 32) == "7f9c2ba4e88f827d616045507605853ed73b8093f6efbc88eb1a6eacfa66ef26");

    shake256(nullptr, 0, out32, 32);
    CHECK(bytes_to_hex(out32, 32) == "46b9dd2b0ba88d13233b3feb743eeb243fcd52ea62b81b82b50c27646ed5762f");

    shake256(abc, 3, out64, 64);
    CHECK(bytes_to_hex(out64, 64) ==
          "483366601360a8771c6863080cc4114d8db44530f8f1e1ee4f94ea37e78b5739"
          "d5a15bef186a5386c75744c0527e1faa9f8726e462a12a4feb06bd8801e751e4");
}

// ---------------------------------------------------------------------------
// 3. RFC 7748 X25519 Official Test Vectors
// ---------------------------------------------------------------------------
void test_rfc7748_x25519() {
    using namespace strix::link::crypto;

    // Section 5.2 Test Vector 1
    {
        const auto s = hex_to_bytes("a546e36bf0527c9d3b16154b82465edd62144c0ac1fc5a18506a2244ba449ac4");
        const auto u = hex_to_bytes("e6db6867583030db3594c1a424b15f7c726624ec26b3353b10a903a6d0ab1c4c");
        uint8_t out[32];
        CHECK(x25519_scalarmult(out, s.data(), u.data()));
        CHECK(bytes_to_hex(out, 32) == "c3da55379de9c6908e94ea4df28d084f32eccf03491c71f754b4075577a28552");
    }

    // Section 5.2 Test Vector 2
    {
        const auto s = hex_to_bytes("4b66e9d4d1b4673c5ad22691957d6af5c11b6421e0ea01d42ca4169e7918ba0d");
        const auto u = hex_to_bytes("e5210f12786811d3f4b7959d0538ae2c31dbe7106fc03c3efc4cd549c715a493");
        uint8_t out[32];
        CHECK(x25519_scalarmult(out, s.data(), u.data()));
        CHECK(bytes_to_hex(out, 32) == "95cbde9476e8907d7aade45cb4b873f88b595a68799fa152e6f8f7647aac7957");
    }

    // Section 6.1 Diffie-Hellman Alice & Bob
    {
        const auto a_priv = hex_to_bytes("77076d0a7318a57d3c16c17251b26645df4c2f87ebc0992ab177fba51db92c2a");
        const auto b_priv = hex_to_bytes("5dab087e624a8a4b79e17f8b83800ee66f3bb1292618b6fd1c2f8b27ff88e0eb");
        uint8_t a_pub[32], b_pub[32], ss_a[32], ss_b[32];
        x25519_public_from_private(a_pub, a_priv.data());
        x25519_public_from_private(b_pub, b_priv.data());
        CHECK(bytes_to_hex(a_pub, 32) == "8520f0098930a754748b7ddcb43ef75a0dbf3a0d26381af4eba4a98eaa9b4e6a");
        CHECK(bytes_to_hex(b_pub, 32) == "de9edb7d7b7dc1b4d35b61c2ece435373f8343c85b78674dadfc7e146f882b4f");
        CHECK(x25519_scalarmult(ss_a, a_priv.data(), b_pub));
        CHECK(x25519_scalarmult(ss_b, b_priv.data(), a_pub));
        CHECK(bytes_to_hex(ss_a, 32) == "4a5d9d5ba4ce2de1728e3bf480350f25e07e21c947d19e3376f09b3c1e161742");
        CHECK(std::memcmp(ss_a, ss_b, 32) == 0);

        // Low-order all-zero point MUST be rejected
        uint8_t zero_pt[32]{};
        uint8_t zero_out[32]{};
        CHECK(!x25519_scalarmult(zero_out, a_priv.data(), zero_pt));
    }
}

// ---------------------------------------------------------------------------
// 4. RFC 8439 ChaCha20-Poly1305 Official Test Vectors
// ---------------------------------------------------------------------------
void test_rfc8439_chacha20_poly1305() {
    using namespace strix::link::crypto;

    // Section 2.5.2 Poly1305 test vector
    {
        const auto key = hex_to_bytes("85d6be7857556d337f4452fe42d506a80103808afb0db2fd4abff6af4149f51b");
        const char* msg = "Cryptographic Forum Research Group";
        uint8_t tag[16];
        poly1305_mac(key.data(), reinterpret_cast<const uint8_t*>(msg), std::strlen(msg), tag);
        CHECK(bytes_to_hex(tag, 16) == "a8061dc1305136c6c22b8baf0c0127a9");
    }

    // Section 2.8.2 AEAD ChaCha20-Poly1305 test vector
    {
        const auto key   = hex_to_bytes("808182838485868788898a8b8c8d8e8f909192939495969798999a9b9c9d9e9f");
        const auto nonce = hex_to_bytes("070000004041424344454647");
        const auto aad   = hex_to_bytes("50515253c0c1c2c3c4c5c6c7");
        const char* pt_s = "Ladies and Gentlemen of the class of '99: If I could offer you only one tip for the future, sunscreen would be it.";
        const size_t pt_len = std::strlen(pt_s);

        std::vector<uint8_t> ct(pt_len);
        uint8_t tag[16];
        chacha20_poly1305_encrypt(key.data(), nonce.data(), aad.data(), aad.size(),
                                  reinterpret_cast<const uint8_t*>(pt_s), pt_len,
                                  ct.data(), tag);

        const std::string expected_ct =
            "d31a8d34648e60db7b86afbc53ef7ec2a4aded51296e08fea9e2b5a736ee62d6"
            "3dbea45e8ca9671282fafb69da92728b1a71de0a9e060b2905d6a5b67ecd3b36"
            "92ddbd7f2d778b8c9803aee328091b58fab324e4fad675945585808b4831d7bc"
            "3ff4def08e4b7a9de576d26586cec64b6116";
        CHECK(bytes_to_hex(ct.data(), ct.size()) == expected_ct);
        CHECK(bytes_to_hex(tag, 16) == "1ae10b594f09e26a7e902ecbd0600691");

        std::vector<uint8_t> dec(pt_len);
        CHECK(chacha20_poly1305_decrypt(key.data(), nonce.data(), aad.data(), aad.size(),
                                        ct.data(), ct.size(), tag, dec.data()));
        CHECK(std::memcmp(dec.data(), pt_s, pt_len) == 0);

        // Tamper 1 bit of ciphertext -> MUST fail and wipe plaintext buffer
        ct[10] ^= 0x01u;
        CHECK(!chacha20_poly1305_decrypt(key.data(), nonce.data(), aad.data(), aad.size(),
                                         ct.data(), ct.size(), tag, dec.data()));
        bool all_zero = true;
        for (uint8_t b : dec) if (b != 0) all_zero = false;
        CHECK(all_zero);
    }

    // Multi-block AVX2 vs 64-byte scalar consistency & AEAD throughput (4096 B and 204,822 B)
    {
        std::array<uint8_t, 32> key{};
        std::array<uint8_t, 12> nonce{};
        for (size_t i = 0; i < key.size(); ++i) key[i] = static_cast<uint8_t>(0xA5u ^ (i * 17u));
        for (size_t i = 0; i < nonce.size(); ++i) nonce[i] = static_cast<uint8_t>(0x3Cu + i);
        const std::array<uint8_t, 16> aad{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16};

        for (size_t sz : {size_t(4096), size_t(204822)}) {
            std::vector<uint8_t> pt(sz), ct_fast(sz), ct_scalar(sz), dec(sz);
            for (size_t i = 0; i < sz; ++i) pt[i] = static_cast<uint8_t>((i * 73u + 19u) & 0xFFu);

            // Call in 64-byte chunks so each call takes scalar path (<512 B) as oracle
            uint32_t ctr = 7u;
            for (size_t off = 0; off < sz; off += 64u) {
                const size_t chunk = std::min<size_t>(64u, sz - off);
                chacha20_xor(key.data(), ctr++, nonce.data(), pt.data() + off, ct_scalar.data() + off, chunk);
            }
            // One-shot call takes AVX2 8-wide path when __AVX2__ is enabled
            chacha20_xor(key.data(), 7u, nonce.data(), pt.data(), ct_fast.data(), sz);
            CHECK(std::memcmp(ct_fast.data(), ct_scalar.data(), sz) == 0);

            uint8_t tag[16]{};
            const auto t0 = std::chrono::steady_clock::now();
            for (int r = 0; r < 20; ++r) {
                chacha20_poly1305_encrypt(key.data(), nonce.data(), aad.data(), aad.size(),
                                          pt.data(), sz, ct_fast.data(), tag);
            }
            const auto t1 = std::chrono::steady_clock::now();
            CHECK(chacha20_poly1305_decrypt(key.data(), nonce.data(), aad.data(), aad.size(),
                                            ct_fast.data(), sz, tag, dec.data()));
            CHECK(std::memcmp(dec.data(), pt.data(), sz) == 0);
            if (sz == 204822u) {
                const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / 20.0;
                const double mbps = (static_cast<double>(sz) / (1024.0 * 1024.0)) / (ms / 1000.0);
                std::printf("[test_strix_link] ChaCha20-Poly1305 AEAD 204,822 B: %.3f ms (%.1f MB/s)\n", ms, mbps);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 5. FIPS 203 ML-KEM-768 Roundtrip + Implicit Rejection + EK Validation
// ---------------------------------------------------------------------------
void test_fips203_mlkem768() {
    using namespace strix::link;
    using namespace strix::link::crypto;

    // 10 randomized KeyGen / Encaps / Decaps roundtrips
    for (int trial = 0; trial < 10; ++trial) {
        std::array<uint8_t, kMlKem768EkSize> ek{};
        std::array<uint8_t, kMlKem768DkSize> dk{};
        std::array<uint8_t, kMlKem768CtSize> ct{};
        uint8_t ss_enc[32]{}, ss_dec[32]{};

        CHECK(mlkem768_keygen(ek.data(), dk.data()));
        CHECK(mlkem768_encaps(ek.data(), ct.data(), ss_enc));
        mlkem768_decaps(dk.data(), ct.data(), ss_dec);
        CHECK(std::memcmp(ss_enc, ss_dec, 32) == 0);

        // Corrupt ciphertext -> implicit rejection MUST produce SHAKE256(z || bad_ct, 32) != ss_enc
        ct[trial * 97 % kMlKem768CtSize] ^= 0x80u;
        uint8_t ss_bad[32]{};
        mlkem768_decaps(dk.data(), ct.data(), ss_bad);
        CHECK(std::memcmp(ss_bad, ss_enc, 32) != 0);

        // Verify exact FIPS 203 implicit rejection formula J(z || bad_ct) = SHAKE256(z || bad_ct, 32)
        const uint8_t* z = dk.data() + 1152 + kMlKem768EkSize + 32;
        std::vector<uint8_t> z_ct(32 + kMlKem768CtSize);
        std::memcpy(z_ct.data(), z, 32);
        std::memcpy(z_ct.data() + 32, ct.data(), kMlKem768CtSize);
        uint8_t expected_rej[32]{};
        shake256(z_ct.data(), z_ct.size(), expected_rej, 32);
        CHECK(std::memcmp(ss_bad, expected_rej, 32) == 0);
    }

    // Invalid encapsulation key (coefficient >= 3329) MUST be rejected by encaps
    std::array<uint8_t, kMlKem768EkSize> bad_ek{};
    bad_ek.fill(0xFFu); // 12-bit value 4095 >= 3329
    std::array<uint8_t, kMlKem768CtSize> ct{};
    uint8_t ss[32]{};
    CHECK(!mlkem768_encaps(bad_ek.data(), ct.data(), ss));
}

// ---------------------------------------------------------------------------
// 6. Fast LZ Compressor Ratio & Bounds Safety
// ---------------------------------------------------------------------------
void test_lz_compression() {
    using namespace strix::link;

    // Highly structured JSON/Neuralese payload
    std::string json;
    for (int i = 0; i < 40; ++i) {
        json += "{\"id\":\"task_" + std::to_string(i) +
                "\",\"role\":\"worker\",\"model\":\"qwen4-35b-a3b\",\"content\":\"@queue|broker:redis;retry->backoff;+dlq\"}\n";
    }
    const auto comp = compress_fast(reinterpret_cast<const uint8_t*>(json.data()), json.size());
    CHECK(comp.size() * 3 < json.size()); // Expect >3x compression on repeated JSON

    std::vector<uint8_t> decomp;
    CHECK(decompress_fast(comp.data(), comp.size(), decomp));
    CHECK(decomp.size() == json.size());
    CHECK(std::memcmp(decomp.data(), json.data(), json.size()) == 0);

    // Empty & small inputs
    {
        const auto c0 = compress_fast(nullptr, 0);
        std::vector<uint8_t> d0;
        CHECK(decompress_fast(c0.data(), c0.size(), d0));
        CHECK(d0.empty());

        const std::string tiny = "hello";
        const auto c1 = compress_fast(reinterpret_cast<const uint8_t*>(tiny.data()), tiny.size());
        std::vector<uint8_t> d1;
        CHECK(decompress_fast(c1.data(), c1.size(), d1));
        CHECK(std::string(d1.begin(), d1.end()) == tiny);
    }

    // Malformed / truncated / out-of-bounds offset / decompression bombs MUST fail cleanly
    {
        const uint8_t bad1[3] = {1, 2, 3};
        std::vector<uint8_t> out;
        CHECK(!decompress_fast(bad1, sizeof(bad1), out));

        const uint8_t bad_offset[] = {0x10, 0x00, 0x00, 0x00, 0x10, 'A', 0x05, 0x00}; // offset 5 > out.size()=1
        CHECK(!decompress_fast(bad_offset, sizeof(bad_offset), out));

        // 4-byte header claiming 64 MiB (0x04000000) with zero body bytes
        const uint8_t header_only_bomb[4] = {0x00, 0x00, 0x00, 0x04};
        CHECK(!decompress_fast(header_only_bomb, sizeof(header_only_bomb), out, kMaxFrameBodyBytes));
        CHECK(out.empty());

        // Tiny crafted header claiming 64 MiB with 1 literal + repeating offset=1 match bomb
        std::vector<uint8_t> tiny_bomb = {0x00, 0x00, 0x00, 0x04, 0x1F, 'A', 0x01, 0x00, 0xFF, 0xFF, 0xFF, 0x00};
        CHECK(!decompress_fast(tiny_bomb.data(), tiny_bomb.size(), out, kMaxFrameBodyBytes));
        CHECK(out.size() <= kMaxFrameBodyBytes);

        // High-expansion repeating-byte stream exceeding a tighter caller cap (4096 B)
        std::vector<uint8_t> zeros(8192, 0x42u);
        const auto zcomp = compress_fast(zeros.data(), zeros.size());
        CHECK(zcomp.size() < 256u); // Verify >32x compression ratio
        CHECK(!decompress_fast(zcomp.data(), zcomp.size(), out, 4096u));
        CHECK(out.size() <= 4096u);
        CHECK(decompress_fast(zcomp.data(), zcomp.size(), out, 8192u));
        CHECK(out.size() == 8192u);
    }
}

// ---------------------------------------------------------------------------
// 7. FrameCipher Tampering & Replay Sequence Protection
// ---------------------------------------------------------------------------
void test_frame_cipher_security() {
    using namespace strix::link;

    FrameCipher tx, rx;
    CHECK(crypto::random_bytes(tx.key.data(), tx.key.size()));
    CHECK(crypto::random_bytes(tx.iv_prefix.data(), tx.iv_prefix.size()));
    rx.key = tx.key;
    rx.iv_prefix = tx.iv_prefix;

    const std::string msg0 = "First authenticated frame with some repetition repetition repetition repetition repetition";
    const std::string msg1 = "Second frame";
    std::vector<uint8_t> wire0, wire1;
    CHECK(tx.seal(0, reinterpret_cast<const uint8_t*>(msg0.data()), msg0.size(), true, wire0));
    CHECK(tx.seal(kFlagStreamChunk, reinterpret_cast<const uint8_t*>(msg1.data()), msg1.size(), false, wire1));

    // Tampered flags byte (AAD) MUST be rejected without advancing rx.seq
    {
        auto bad_aad = wire0;
        bad_aad[4] ^= kFlagStreamEnd;
        uint8_t f = 0;
        std::vector<uint8_t> pt;
        CHECK(!rx.open(bad_aad.data(), bad_aad.size(), f, pt));
        CHECK(rx.seq == 0);
    }

    // Tampered ciphertext byte MUST be rejected without advancing rx.seq
    {
        auto bad_ct = wire0;
        bad_ct[kFrameHeaderSize + 1] ^= 0x01u;
        uint8_t f = 0;
        std::vector<uint8_t> pt;
        CHECK(!rx.open(bad_ct.data(), bad_ct.size(), f, pt));
        CHECK(rx.seq == 0);
    }

    // Out-of-order (wire1 at seq 0) MUST be rejected
    {
        uint8_t f = 0;
        std::vector<uint8_t> pt;
        CHECK(!rx.open(wire1.data(), wire1.size(), f, pt));
        CHECK(rx.seq == 0);
    }

    // Valid wire0 succeeds and advances seq -> 1
    {
        uint8_t f = 0;
        std::vector<uint8_t> pt;
        CHECK(rx.open(wire0.data(), wire0.size(), f, pt));
        CHECK(rx.seq == 1);
        CHECK(std::string(pt.begin(), pt.end()) == msg0);
    }

    // Replay of wire0 at seq 1 MUST be rejected!
    {
        uint8_t f = 0;
        std::vector<uint8_t> pt;
        CHECK(!rx.open(wire0.data(), wire0.size(), f, pt));
        CHECK(rx.seq == 1);
    }

    // Valid wire1 at seq 1 succeeds and advances seq -> 2
    {
        uint8_t f = 0;
        std::vector<uint8_t> pt;
        CHECK(rx.open(wire1.data(), wire1.size(), f, pt));
        CHECK(rx.seq == 2);
        CHECK((f & kFlagStreamChunk) != 0);
        CHECK(std::string(pt.begin(), pt.end()) == msg1);
    }
}

// Helper to bind an ephemeral localhost TCP listening socket
strix::link::NativeSocket bind_ephemeral_loopback(int& out_port) {
    strix::link::ensure_sockets_initialized();
#ifdef _WIN32
    SOCKET s = ::socket(AF_INET, SOCK_STREAM, 0);
    if (s == INVALID_SOCKET) return strix::link::kInvalidSocket;
    strix::link::NativeSocket fd = static_cast<strix::link::NativeSocket>(s);
#else
    int fd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) return strix::link::kInvalidSocket;
#endif
    int reuse = 1;
#ifdef _WIN32
    ::setsockopt(static_cast<SOCKET>(fd), SOL_SOCKET, SO_REUSEADDR, reinterpret_cast<const char*>(&reuse), sizeof(reuse));
#else
    ::setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &reuse, sizeof(reuse));
#endif
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port   = 0;
    ::inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
#ifdef _WIN32
    if (::bind(static_cast<SOCKET>(fd), reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0 ||
        ::listen(static_cast<SOCKET>(fd), 16) != 0) {
        strix::link::close_native_socket(fd);
        return strix::link::kInvalidSocket;
    }
    int alen = sizeof(addr);
    ::getsockname(static_cast<SOCKET>(fd), reinterpret_cast<sockaddr*>(&addr), &alen);
#else
    if (::bind(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0 ||
        ::listen(fd, 16) != 0) {
        strix::link::close_native_socket(fd);
        return strix::link::kInvalidSocket;
    }
    socklen_t alen = sizeof(addr);
    ::getsockname(fd, reinterpret_cast<sockaddr*>(&addr), &alen);
#endif
    out_port = ntohs(addr.sin_port);
    return fd;
}

strix::link::NativeSocket accept_with_timeout(strix::link::NativeSocket srv, int timeout_ms) {
#ifdef _WIN32
    WSAPOLLFD pfd{};
    pfd.fd = static_cast<SOCKET>(srv);
    pfd.events = POLLRDNORM;
    if (::WSAPoll(&pfd, 1, timeout_ms) <= 0) return strix::link::kInvalidSocket;
    SOCKET c = ::accept(static_cast<SOCKET>(srv), nullptr, nullptr);
    return (c == INVALID_SOCKET) ? strix::link::kInvalidSocket : static_cast<strix::link::NativeSocket>(c);
#else
    struct pollfd pfd{};
    pfd.fd = srv;
    pfd.events = POLLIN;
    if (::poll(&pfd, 1, timeout_ms) <= 0) return strix::link::kInvalidSocket;
    int c = ::accept(srv, nullptr, nullptr);
    return (c < 0) ? strix::link::kInvalidSocket : c;
#endif
}

// ---------------------------------------------------------------------------
// 8. Live Localhost Encrypted HTTP + Keep-Alive + SSE + Wrong-PSK + Plaintext Rejection
// ---------------------------------------------------------------------------
void test_live_http_sse_and_auth() {
    using namespace strix::link;

    Psk good_psk, bad_psk;
    CHECK(parse_psk_string("0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef", good_psk));
    CHECK(parse_psk_string("fedcba9876543210fedcba9876543210fedcba9876543210fedcba9876543210", bad_psk));

    int srv_port = 0;
    NativeSocket srv = bind_ephemeral_loopback(srv_port);
    CHECK(srv != kInvalidSocket && srv_port > 0);

    std::atomic<bool> stop{false};
    std::atomic<int>  plaintext_rejects{0};
    std::atomic<int>  auth_rejects{0};

    std::thread server_thr([&]() {
        while (!stop.load()) {
            NativeSocket cfd = accept_with_timeout(srv, 50);
            if (cfd == kInvalidSocket) continue;

            if (!peek_is_strix_link(cfd, 1000)) {
                plaintext_rejects.fetch_add(1);
                close_native_socket(cfd);
                continue;
            }

            std::string err;
            const bool ok = serve_http_over_strix_link(
                cfd, good_psk,
                [](const LinkServerRequest& req, LinkResponseWriter& writer) -> bool {
                    if (req.path == "/health") {
                        writer.send_response(200, "application/json", "{\"status\":\"ok\"}");
                        return true;
                    }
                    if (req.path == "/v1/echo") {
                        std::string big_resp = "{\"echo\":";
                        big_resp += req.body;
                        big_resp += ",\"pad\":\"";
                        for (int i = 0; i < 64; ++i) big_resp += "strix_pq_hybrid_compressed_";
                        big_resp += "\"}";
                        writer.send_response(200, "application/json", big_resp);
                        return true;
                    }
                    if (req.path == "/v1/stream") {
                        writer.begin_stream(200, "text/event-stream");
                        writer.write_stream_chunk("data: {\"delta\":\"hello \"}\n\n");
                        writer.write_stream_chunk("data: {\"delta\":\"post-quantum\"}\n\n");
                        writer.write_stream_chunk("data: [DONE]\n\n");
                        writer.end_stream();
                        return true;
                    }
                    writer.send_response(404, "application/json", "{\"error\":\"not found\"}");
                    return true;
                },
                /*compress=*/true,
                /*handshake_timeout_ms=*/3000,
                /*idle_timeout_ms=*/2000,
                &err);
            if (!ok) {
                auth_rejects.fetch_add(1);
            }
        }
    });

    StrixLinkPool local_pool;

    // (A) First request: fresh 1-RTT X25519 + ML-KEM-768 handshake
    {
        LinkHttpRequest req;
        req.method   = "GET";
        req.base_url = "strixs://127.0.0.1:" + std::to_string(srv_port);
        req.path     = "/health";
        const auto resp = strix_link_http_request(req, good_psk, &local_pool);
        CHECK(resp.transport_ok);
        CHECK(resp.status_code == 200);
        CHECK(resp.body == "{\"status\":\"ok\"}");
        CHECK(!resp.stats.reused_session);
        CHECK(resp.stats.handshake_ms >= 0.0);
    }

    // (B) Second request on same pool: MUST reuse persistent keep-alive PQ session (0ms handshake) + LZ compress!
    {
        LinkHttpRequest req;
        req.method   = "POST";
        req.host     = "127.0.0.1";
        req.port     = srv_port;
        req.path     = "/v1/echo";
        req.body     = "{\"msg\":\"keepalive_pq\"}";
        req.compress = true;
        const auto resp = strix_link_http_request(req, good_psk, &local_pool);
        CHECK(resp.transport_ok);
        CHECK(resp.status_code == 200);
        CHECK(resp.stats.reused_session);
        CHECK(resp.stats.handshake_ms == 0.0);
        CHECK(resp.stats.wire_bytes_recv < resp.stats.raw_bytes_recv); // LZ compression active!
        CHECK(resp.body.find("keepalive_pq") != std::string::npos);
    }

    // (C) Third request on same persistent session: incremental SSE streaming!
    {
        LinkHttpRequest req;
        req.method = "POST";
        req.host   = "127.0.0.1";
        req.port   = srv_port;
        req.path   = "/v1/stream";
        req.body   = "{\"stream\":true}";
        int chunk_count = 0;
        bool saw_sse_hdr = false;
        std::string all_sse;
        const auto sres = strix_link_http_proxy_stream(
            req, good_psk,
            [&](int status, const std::string&, bool is_sse) {
                saw_sse_hdr = (status == 200 && is_sse);
                return true;
            },
            [&](const char* data, size_t len) {
                ++chunk_count;
                all_sse.append(data, len);
                return true;
            },
            &local_pool);
        CHECK(sres.transport_ok);
        CHECK(sres.headers_received);
        CHECK(saw_sse_hdr);
        CHECK(sres.stats.reused_session);
        CHECK(chunk_count == 3);
        CHECK(all_sse.find("post-quantum") != std::string::npos);
        CHECK(all_sse.find("[DONE]") != std::string::npos);
    }

    // Clear pool so keep-alive server thread returns to accept loop for auth tests
    local_pool.clear();

    // (D) Wrong PSK MUST be rejected during handshake!
    {
        LinkHttpRequest req;
        req.method = "GET";
        req.host   = "127.0.0.1";
        req.port   = srv_port;
        req.path   = "/health";
        const auto resp = strix_link_http_request(req, bad_psk, &local_pool);
        CHECK(!resp.transport_ok);
    }

    // (E) Plaintext HTTP probe MUST be rejected immediately!
    {
        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_port   = htons(static_cast<uint16_t>(srv_port));
        ::inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
#ifdef _WIN32
        SOCKET ps = ::socket(AF_INET, SOCK_STREAM, 0);
        CHECK(ps != INVALID_SOCKET);
        CHECK(::connect(ps, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) == 0);
        const char* http_probe = "GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n";
        ::send(ps, http_probe, static_cast<int>(std::strlen(http_probe)), 0);
        char rbuf[64];
        const int rn = ::recv(ps, rbuf, sizeof(rbuf), 0);
        CHECK(rn <= 0); // Rejected / closed with zero plaintext response!
        ::closesocket(ps);
#else
        int ps = ::socket(AF_INET, SOCK_STREAM, 0);
        CHECK(ps >= 0);
        CHECK(::connect(ps, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) == 0);
        const char* http_probe = "GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n";
        (void)::send(ps, http_probe, std::strlen(http_probe), 0);
        char rbuf[64];
        const ssize_t rn = ::recv(ps, rbuf, sizeof(rbuf), 0);
        CHECK(rn <= 0);
        ::close(ps);
#endif
    }

    stop.store(true);
    server_thr.join();
    close_native_socket(srv);

    CHECK(plaintext_rejects.load() >= 1);
    CHECK(auth_rejects.load() >= 1);
}

// ---------------------------------------------------------------------------
// 9. Localhost Proxy Forwarding Roundtrip (StrixLink-PQ -> Local HTTP/SSE Upstream)
// ---------------------------------------------------------------------------
void test_proxy_upstream_forwarding() {
    using namespace strix::link;

    Psk psk;
    CHECK(parse_psk_string("strix-cluster-test-passphrase-2026", psk));

    // Mock localhost upstream HTTP server (serves both buffered JSON and chunked SSE)
    int up_port = 0;
    NativeSocket up_srv = bind_ephemeral_loopback(up_port);
    CHECK(up_srv != kInvalidSocket);

    int proxy_port = 0;
    NativeSocket proxy_srv = bind_ephemeral_loopback(proxy_port);
    CHECK(proxy_srv != kInvalidSocket);

    std::atomic<bool> stop{false};

    std::thread up_thr([&]() {
        while (!stop.load()) {
            NativeSocket cfd = accept_with_timeout(up_srv, 50);
            if (cfd == kInvalidSocket) continue;
            char buf[2048]{};
#ifdef _WIN32
            const int n = ::recv(static_cast<SOCKET>(cfd), buf, sizeof(buf) - 1, 0);
#else
            const ssize_t n = ::recv(cfd, buf, sizeof(buf) - 1, 0);
#endif
            if (n > 0) {
                std::string req_s(buf, static_cast<size_t>(n));
                std::string resp;
                if (req_s.find("GET /health") == 0) {
                    const std::string body = "{\"status\":\"upstream-ok\"}";
                    resp = "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: "
                         + std::to_string(body.size()) + "\r\nConnection: close\r\n\r\n" + body;
                } else {
                    // Chunked SSE response
                    const std::string c1 = "data: {\"chunk\":1}\n\n";
                    const std::string c2 = "data: [DONE]\n\n";
                    char h1[16], h2[16];
                    std::snprintf(h1, sizeof(h1), "%zx\r\n", c1.size());
                    std::snprintf(h2, sizeof(h2), "%zx\r\n", c2.size());
                    resp = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n"
                         + std::string(h1) + c1 + "\r\n"
                         + std::string(h2) + c2 + "\r\n0\r\n\r\n";
                }
#ifdef _WIN32
                ::send(static_cast<SOCKET>(cfd), resp.data(), static_cast<int>(resp.size()), 0);
#else
                (void)::send(cfd, resp.data(), resp.size(), 0);
#endif
            }
            close_native_socket(cfd);
        }
    });

    std::thread proxy_thr([&]() {
        while (!stop.load()) {
            NativeSocket cfd = accept_with_timeout(proxy_srv, 50);
            if (cfd == kInvalidSocket) continue;
            serve_http_over_strix_link(
                cfd, psk,
                [&](const LinkServerRequest& req, LinkResponseWriter& writer) -> bool {
                    return forward_http_to_local_upstream("127.0.0.1", up_port, req, writer, 2000, 5000);
                },
                true, 3000, 2000);
        }
    });

    StrixLinkPool pool;
    {
        LinkHttpRequest req;
        req.method = "GET";
        req.host   = "127.0.0.1";
        req.port   = proxy_port;
        req.path   = "/health";
        const auto resp = strix_link_http_request(req, psk, &pool);
        CHECK(resp.transport_ok);
        CHECK(resp.status_code == 200);
        CHECK(resp.body == "{\"status\":\"upstream-ok\"}");
    }
    {
        LinkHttpRequest req;
        req.method = "POST";
        req.host   = "127.0.0.1";
        req.port   = proxy_port;
        req.path   = "/v1/chat/completions";
        req.body   = "{\"stream\":true}";
        std::string sse;
        const auto sres = strix_link_http_proxy_stream(
            req, psk,
            [](int st, const std::string&, bool is_sse) { return st == 200 && is_sse; },
            [&](const char* d, size_t l) { sse.append(d, l); return true; },
            &pool);
        CHECK(sres.transport_ok);
        CHECK(sres.stats.reused_session);
        CHECK(sse == "data: {\"chunk\":1}\n\ndata: [DONE]\n\n");
    }

    pool.clear();
    stop.store(true);
    proxy_thr.join();
    up_thr.join();
    close_native_socket(proxy_srv);
    close_native_socket(up_srv);
}

} // namespace

int main() {
    std::printf("[test_strix_link] Running StrixLink-PQ v1 cryptographic & transport verification...\n");
    test_sha256_hmac_hkdf();
    test_fips202_sha3_shake();
    test_rfc7748_x25519();
    test_rfc8439_chacha20_poly1305();
    test_fips203_mlkem768();
    test_lz_compression();
    test_frame_cipher_security();
    test_live_http_sse_and_auth();
    test_proxy_upstream_forwarding();

    std::printf("[test_strix_link] Passed: %d, Failed: %d\n", g_passed, g_failed);
    return (g_failed == 0) ? 0 : 1;
}
