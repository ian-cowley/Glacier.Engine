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
#include <bcrypt.h>
#else
#include <arpa/inet.h>
#include <fcntl.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/random.h>
#include <sys/socket.h>
#include <sys/types.h>
#include <unistd.h>
#endif

#include <algorithm>
#include <array>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <sstream>
#include <thread>
#if defined(__AVX2__)
#include <immintrin.h>
#endif

namespace strix::link {

namespace {

// ---------------------------------------------------------------------------
// Endian & bit helpers
// ---------------------------------------------------------------------------
inline uint32_t load_be32(const uint8_t* p) noexcept {
    return (static_cast<uint32_t>(p[0]) << 24) |
           (static_cast<uint32_t>(p[1]) << 16) |
           (static_cast<uint32_t>(p[2]) << 8)  |
           static_cast<uint32_t>(p[3]);
}

inline void store_be32(uint8_t* p, uint32_t v) noexcept {
    p[0] = static_cast<uint8_t>((v >> 24) & 0xFFu);
    p[1] = static_cast<uint8_t>((v >> 16) & 0xFFu);
    p[2] = static_cast<uint8_t>((v >> 8) & 0xFFu);
    p[3] = static_cast<uint8_t>(v & 0xFFu);
}

inline void store_be64(uint8_t* p, uint64_t v) noexcept {
    for (int i = 7; i >= 0; --i) {
        p[i] = static_cast<uint8_t>(v & 0xFFu);
        v >>= 8;
    }
}

inline uint16_t load_le16(const uint8_t* p) noexcept {
    return static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8);
}

inline void store_le16(uint8_t* p, uint16_t v) noexcept {
    p[0] = static_cast<uint8_t>(v & 0xFFu);
    p[1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
}

inline uint32_t load_le32(const uint8_t* p) noexcept {
    return static_cast<uint32_t>(p[0]) |
           (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) |
           (static_cast<uint32_t>(p[3]) << 24);
}

inline void store_le32(uint8_t* p, uint32_t v) noexcept {
    p[0] = static_cast<uint8_t>(v & 0xFFu);
    p[1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
    p[2] = static_cast<uint8_t>((v >> 16) & 0xFFu);
    p[3] = static_cast<uint8_t>((v >> 24) & 0xFFu);
}

inline uint64_t load_le64(const uint8_t* p) noexcept {
    uint64_t v = 0;
    for (int i = 7; i >= 0; --i) {
        v = (v << 8) | static_cast<uint64_t>(p[i]);
    }
    return v;
}

inline void store_le64(uint8_t* p, uint64_t v) noexcept {
    for (int i = 0; i < 8; ++i) {
        p[i] = static_cast<uint8_t>(v & 0xFFu);
        v >>= 8;
    }
}

inline uint32_t rotr32(uint32_t x, int n) noexcept {
    return (x >> n) | (x << (32 - n));
}

inline uint32_t rotl32(uint32_t x, int n) noexcept {
    return (x << n) | (x >> (32 - n));
}

inline uint64_t rotl64(uint64_t x, int n) noexcept {
    return (x << n) | (x >> (64 - n));
}

// ---------------------------------------------------------------------------
// SHA-256 implementation (FIPS 180-4)
// ---------------------------------------------------------------------------
constexpr uint32_t kSha256K[64] = {
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
    0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
    0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
    0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
    0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
    0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
    0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
    0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
};

struct Sha256Ctx {
    uint32_t state[8];
    uint8_t  buf[64];
    size_t   buf_len;
    uint64_t total_len;

    Sha256Ctx() noexcept { reset(); }
    ~Sha256Ctx() {
        crypto::secure_zero(state, sizeof(state));
        crypto::secure_zero(buf, sizeof(buf));
    }

    void reset() noexcept {
        state[0] = 0x6a09e667u; state[1] = 0xbb67ae85u; state[2] = 0x3c6ef372u; state[3] = 0xa54ff53au;
        state[4] = 0x510e527fu; state[5] = 0x9b05688cu; state[6] = 0x1f83d9abu; state[7] = 0x5be0cd19u;
        buf_len = 0;
        total_len = 0;
    }

    void compress(const uint8_t block[64]) noexcept {
        uint32_t w[64];
        for (int i = 0; i < 16; ++i) w[i] = load_be32(block + 4 * i);
        for (int i = 16; i < 64; ++i) {
            const uint32_t s0 = rotr32(w[i - 15], 7) ^ rotr32(w[i - 15], 18) ^ (w[i - 15] >> 3);
            const uint32_t s1 = rotr32(w[i - 2], 17) ^ rotr32(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = state[0], b = state[1], c = state[2], d = state[3];
        uint32_t e = state[4], f = state[5], g = state[6], h = state[7];
        for (int i = 0; i < 64; ++i) {
            const uint32_t S1 = rotr32(e, 6) ^ rotr32(e, 11) ^ rotr32(e, 25);
            const uint32_t ch = (e & f) ^ ((~e) & g);
            const uint32_t t1 = h + S1 + ch + kSha256K[i] + w[i];
            const uint32_t S0 = rotr32(a, 2) ^ rotr32(a, 13) ^ rotr32(a, 22);
            const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t t2 = S0 + maj;
            h = g; g = f; f = e; e = d + t1;
            d = c; c = b; b = a; a = t1 + t2;
        }
        state[0] += a; state[1] += b; state[2] += c; state[3] += d;
        state[4] += e; state[5] += f; state[6] += g; state[7] += h;
        crypto::secure_zero(w, sizeof(w));
    }

    void update(const uint8_t* data, size_t len) noexcept {
        if (len == 0) return;
        total_len += len;
        size_t off = 0;
        if (buf_len > 0) {
            const size_t take = std::min(len, 64 - buf_len);
            std::memcpy(buf + buf_len, data, take);
            buf_len += take;
            off += take;
            if (buf_len == 64) {
                compress(buf);
                buf_len = 0;
            }
        }
        while (off + 64 <= len) {
            compress(data + off);
            off += 64;
        }
        if (off < len) {
            buf_len = len - off;
            std::memcpy(buf, data + off, buf_len);
        }
    }

    void final(uint8_t out[32]) noexcept {
        const uint64_t bit_len = total_len * 8ULL;
        buf[buf_len++] = 0x80u;
        if (buf_len > 56) {
            std::memset(buf + buf_len, 0, 64 - buf_len);
            compress(buf);
            buf_len = 0;
        }
        std::memset(buf + buf_len, 0, 56 - buf_len);
        store_be64(buf + 56, bit_len);
        compress(buf);
        for (int i = 0; i < 8; ++i) store_be32(out + 4 * i, state[i]);
    }
};

// ---------------------------------------------------------------------------
// FIPS 202 Keccak-f[1600] sponge (SHA3-256, SHA3-512, SHAKE128, SHAKE256)
// ---------------------------------------------------------------------------
constexpr uint64_t kKeccakRC[24] = {
    0x0000000000000001ULL, 0x0000000000008082ULL, 0x800000000000808aULL,
    0x8000000080008000ULL, 0x000000000000808bULL, 0x0000000080000001ULL,
    0x8000000080008081ULL, 0x8000000000008009ULL, 0x000000000000008aULL,
    0x0000000000000088ULL, 0x0000000080008009ULL, 0x000000008000000aULL,
    0x000000008000808bULL, 0x800000000000008bULL, 0x8000000000008089ULL,
    0x8000000000008003ULL, 0x8000000000008002ULL, 0x8000000000000080ULL,
    0x000000000000800aULL, 0x800000008000000aULL, 0x8000000080008081ULL,
    0x8000000000008080ULL, 0x0000000080000001ULL, 0x8000000080008008ULL
};

constexpr int kKeccakRotC[24] = {
    1,  3,  6, 10, 15, 21, 28, 36, 45, 55,  2, 14,
    27, 41, 56, 8, 25, 43, 62, 18, 39, 61, 20, 44
};

constexpr int kKeccakPiLn[24] = {
    10,  7, 11, 17, 18,  3,  5, 16,  8, 21, 24,  4,
    15, 23, 19, 13, 12,  2, 20, 14, 22,  9,  6,  1
};

void keccak_f1600(uint64_t st[25]) noexcept {
    uint64_t bc[5];
    for (int round = 0; round < 24; ++round) {
        // Theta
        for (int i = 0; i < 5; ++i) {
            bc[i] = st[i] ^ st[i + 5] ^ st[i + 10] ^ st[i + 15] ^ st[i + 20];
        }
        for (int i = 0; i < 5; ++i) {
            const uint64_t t = bc[(i + 4) % 5] ^ rotl64(bc[(i + 1) % 5], 1);
            for (int j = 0; j < 25; j += 5) st[j + i] ^= t;
        }
        // Rho + Pi
        uint64_t t = st[1];
        for (int i = 0; i < 24; ++i) {
            const int j = kKeccakPiLn[i];
            bc[0] = st[j];
            st[j] = rotl64(t, kKeccakRotC[i]);
            t = bc[0];
        }
        // Chi
        for (int j = 0; j < 25; j += 5) {
            for (int i = 0; i < 5; ++i) bc[i] = st[j + i];
            for (int i = 0; i < 5; ++i) {
                st[j + i] ^= (~bc[(i + 1) % 5]) & bc[(i + 2) % 5];
            }
        }
        // Iota
        st[0] ^= kKeccakRC[round];
    }
}

struct KeccakSponge {
    uint64_t st[25]{};
    uint8_t  block[200]{};
    size_t   rate = 136;
    size_t   pos  = 0;
    bool     squeezing = false;

    explicit KeccakSponge(size_t r) noexcept : rate(r), pos(0), squeezing(false) {}
    ~KeccakSponge() {
        crypto::secure_zero(st, sizeof(st));
        crypto::secure_zero(block, sizeof(block));
    }

    void xor_block_into_state() noexcept {
        for (size_t i = 0; i < rate / 8; ++i) {
            st[i] ^= load_le64(block + 8 * i);
        }
    }

    void dump_state_to_block() noexcept {
        for (size_t i = 0; i < rate / 8; ++i) {
            store_le64(block + 8 * i, st[i]);
        }
    }

    void absorb(const uint8_t* data, size_t len) noexcept {
        size_t off = 0;
        while (off < len) {
            const size_t take = std::min(len - off, rate - pos);
            for (size_t i = 0; i < take; ++i) {
                block[pos + i] ^= data[off + i];
            }
            pos += take;
            off += take;
            if (pos == rate) {
                xor_block_into_state();
                keccak_f1600(st);
                std::memset(block, 0, rate);
                pos = 0;
            }
        }
    }

    void finalize(uint8_t domain_sep) noexcept {
        block[pos] ^= domain_sep;
        block[rate - 1] ^= 0x80u;
        xor_block_into_state();
        keccak_f1600(st);
        dump_state_to_block();
        pos = 0;
        squeezing = true;
    }

    void squeeze(uint8_t* out, size_t len) noexcept {
        size_t off = 0;
        while (off < len) {
            if (pos == rate) {
                keccak_f1600(st);
                dump_state_to_block();
                pos = 0;
            }
            const size_t take = std::min(len - off, rate - pos);
            std::memcpy(out + off, block + pos, take);
            pos += take;
            off += take;
        }
    }
};

// ---------------------------------------------------------------------------
// RFC 7748 X25519 (16-limb constant-time Montgomery ladder, zero 128-bit deps)
// ---------------------------------------------------------------------------
using Gf25519 = int64_t[16];

inline void gf_zero(Gf25519 o) noexcept {
    for (int i = 0; i < 16; ++i) o[i] = 0;
}

inline void gf_copy(Gf25519 o, const Gf25519 a) noexcept {
    for (int i = 0; i < 16; ++i) o[i] = a[i];
}

inline void gf_add(Gf25519 o, const Gf25519 a, const Gf25519 b) noexcept {
    for (int i = 0; i < 16; ++i) o[i] = a[i] + b[i];
}

inline void gf_sub(Gf25519 o, const Gf25519 a, const Gf25519 b) noexcept {
    for (int i = 0; i < 16; ++i) o[i] = a[i] - b[i];
}

inline void gf_carry(Gf25519 o) noexcept {
    for (int i = 0; i < 16; ++i) {
        o[i] += (1LL << 16);
        const int64_t c = o[i] >> 16;
        if (i < 15) {
            o[i + 1] += (c - 1);
        } else {
            o[0] += 38LL * (c - 1);
        }
        o[i] -= c * (1LL << 16);
    }
}

inline void gf_cswap(Gf25519 p, Gf25519 q, int64_t b) noexcept {
    const int64_t c = ~(b - 1);
    for (int i = 0; i < 16; ++i) {
        const int64_t t = c & (p[i] ^ q[i]);
        p[i] ^= t;
        q[i] ^= t;
    }
}

void gf_mul(Gf25519 o, const Gf25519 a, const Gf25519 b) noexcept {
    int64_t t[31]{};
    for (int i = 0; i < 16; ++i) {
        for (int j = 0; j < 16; ++j) {
            t[i + j] += a[i] * b[j];
        }
    }
    for (int i = 0; i < 15; ++i) {
        t[i] += 38LL * t[i + 16];
    }
    for (int i = 0; i < 16; ++i) o[i] = t[i];
    gf_carry(o);
    gf_carry(o);
}

inline void gf_sqr(Gf25519 o, const Gf25519 a) noexcept {
    gf_mul(o, a, a);
}

void gf_inv(Gf25519 o, const Gf25519 i) noexcept {
    Gf25519 c;
    gf_copy(c, i);
    for (int a = 253; a >= 0; --a) {
        gf_sqr(c, c);
        if (a != 2 && a != 4) gf_mul(c, c, i);
    }
    gf_copy(o, c);
}

void gf_unpack(Gf25519 o, const uint8_t n[32]) noexcept {
    for (int i = 0; i < 16; ++i) {
        o[i] = static_cast<int64_t>(n[2 * i]) + (static_cast<int64_t>(n[2 * i + 1]) << 8);
    }
    o[15] &= 0x7fffLL; // Clear bit 255 per RFC 7748
}

void gf_pack(uint8_t o[32], const Gf25519 n) noexcept {
    Gf25519 t, m;
    gf_copy(t, n);
    gf_carry(t);
    gf_carry(t);
    gf_carry(t);
    for (int j = 0; j < 2; ++j) {
        m[0] = t[0] - 0xffedLL;
        for (int i = 1; i < 15; ++i) {
            m[i] = t[i] - 0xffffLL - ((m[i - 1] >> 16) & 1LL);
            m[i - 1] &= 0xffffLL;
        }
        m[15] = t[15] - 0x7fffLL - ((m[14] >> 16) & 1LL);
        const int64_t b = (m[15] >> 16) & 1LL;
        m[14] &= 0xffffLL;
        gf_cswap(t, m, 1 - b);
    }
    for (int i = 0; i < 16; ++i) {
        o[2 * i]     = static_cast<uint8_t>(t[i] & 0xff);
        o[2 * i + 1] = static_cast<uint8_t>((t[i] >> 8) & 0xff);
    }
}

// ---------------------------------------------------------------------------
// FIPS 203 ML-KEM-768 internals (k=3, n=256, q=3329, eta1=2, eta2=2, du=10, dv=4)
// ---------------------------------------------------------------------------
constexpr int32_t kMlKemQ = 3329;
constexpr int     kMlKemK = 3;
constexpr int     kMlKemN = 256;

using KemPoly    = std::array<int16_t, kMlKemN>;
using KemPolyVec = std::array<KemPoly, kMlKemK>;

constexpr int16_t mod_q(int32_t x) noexcept {
    int32_t r = x % kMlKemQ;
    if (r < 0) r += kMlKemQ;
    return static_cast<int16_t>(r);
}

constexpr int bitrev7(int x) noexcept {
    int r = 0;
    for (int i = 0; i < 7; ++i) {
        r = (r << 1) | ((x >> i) & 1);
    }
    return r;
}

constexpr int16_t pow_mod_q(int32_t base, int exp) noexcept {
    int32_t res = 1;
    int32_t b = base % kMlKemQ;
    while (exp > 0) {
        if (exp & 1) res = (res * b) % kMlKemQ;
        b = (b * b) % kMlKemQ;
        exp >>= 1;
    }
    return static_cast<int16_t>(res);
}

constexpr std::array<int16_t, 128> make_kem_zetas() noexcept {
    std::array<int16_t, 128> t{};
    for (int i = 0; i < 128; ++i) {
        t[static_cast<size_t>(i)] = pow_mod_q(17, bitrev7(i));
    }
    return t;
}

constexpr std::array<int16_t, 128> make_kem_gammas() noexcept {
    std::array<int16_t, 128> t{};
    for (int i = 0; i < 128; ++i) {
        t[static_cast<size_t>(i)] = pow_mod_q(17, 2 * bitrev7(i) + 1);
    }
    return t;
}

constexpr auto kKemZetas  = make_kem_zetas();
constexpr auto kKemGammas = make_kem_gammas();

void kem_ntt(KemPoly& f) noexcept {
    int i = 1;
    for (int len = 128; len >= 2; len >>= 1) {
        for (int start = 0; start < 256; start += 2 * len) {
            const int32_t zeta = kKemZetas[static_cast<size_t>(i++)];
            for (int j = start; j < start + len; ++j) {
                const int32_t t = (zeta * static_cast<int32_t>(f[static_cast<size_t>(j + len)])) % kMlKemQ;
                const int32_t a = static_cast<int32_t>(f[static_cast<size_t>(j)]);
                f[static_cast<size_t>(j + len)] = mod_q(a - t);
                f[static_cast<size_t>(j)]       = mod_q(a + t);
            }
        }
    }
}

void kem_inv_ntt(KemPoly& f) noexcept {
    int i = 127;
    for (int len = 2; len <= 128; len <<= 1) {
        for (int start = 0; start < 256; start += 2 * len) {
            const int32_t zeta = kKemZetas[static_cast<size_t>(i--)];
            for (int j = start; j < start + len; ++j) {
                const int32_t t = static_cast<int32_t>(f[static_cast<size_t>(j)]);
                const int32_t b = static_cast<int32_t>(f[static_cast<size_t>(j + len)]);
                f[static_cast<size_t>(j)]       = mod_q(t + b);
                f[static_cast<size_t>(j + len)] = mod_q(zeta * (b - t));
            }
        }
    }
    // 3303 = 128^-1 mod 3329
    for (int j = 0; j < 256; ++j) {
        f[static_cast<size_t>(j)] = static_cast<int16_t>((static_cast<int32_t>(f[static_cast<size_t>(j)]) * 3303) % kMlKemQ);
    }
}

void kem_mul_ntts_acc(KemPoly& acc, const KemPoly& a, const KemPoly& b) noexcept {
    for (int i = 0; i < 128; ++i) {
        const int32_t a0 = a[static_cast<size_t>(2 * i)];
        const int32_t a1 = a[static_cast<size_t>(2 * i + 1)];
        const int32_t b0 = b[static_cast<size_t>(2 * i)];
        const int32_t b1 = b[static_cast<size_t>(2 * i + 1)];
        const int32_t g  = kKemGammas[static_cast<size_t>(i)];
        const int32_t a1b1 = (a1 * b1) % kMlKemQ;
        const int32_t c0 = (a0 * b0 + a1b1 * g) % kMlKemQ;
        const int32_t c1 = (a0 * b1 + a1 * b0) % kMlKemQ;
        acc[static_cast<size_t>(2 * i)]     = mod_q(static_cast<int32_t>(acc[static_cast<size_t>(2 * i)]) + c0);
        acc[static_cast<size_t>(2 * i + 1)] = mod_q(static_cast<int32_t>(acc[static_cast<size_t>(2 * i + 1)]) + c1);
    }
}

inline void kem_poly_add(KemPoly& out, const KemPoly& a, const KemPoly& b) noexcept {
    for (int i = 0; i < 256; ++i) out[static_cast<size_t>(i)] = mod_q(a[static_cast<size_t>(i)] + b[static_cast<size_t>(i)]);
}

inline void kem_poly_sub(KemPoly& out, const KemPoly& a, const KemPoly& b) noexcept {
    for (int i = 0; i < 256; ++i) out[static_cast<size_t>(i)] = mod_q(a[static_cast<size_t>(i)] - b[static_cast<size_t>(i)]);
}

inline uint16_t kem_compress(int16_t x, int d) noexcept {
    const uint64_t xu = static_cast<uint64_t>(mod_q(x));
    const uint64_t num = (xu << d) + static_cast<uint64_t>(kMlKemQ / 2);
    return static_cast<uint16_t>((num / static_cast<uint64_t>(kMlKemQ)) & ((1ULL << d) - 1ULL));
}

inline int16_t kem_decompress(uint16_t y, int d) noexcept {
    const uint32_t num = static_cast<uint32_t>(y) * static_cast<uint32_t>(kMlKemQ) + (1u << (d - 1));
    return static_cast<int16_t>(num >> d);
}

void kem_byte_encode(const KemPoly& f, int d, uint8_t* out) noexcept {
    const size_t total_bytes = static_cast<size_t>(32 * d);
    std::memset(out, 0, total_bytes);
    size_t bit_pos = 0;
    for (int i = 0; i < 256; ++i) {
        uint16_t v = static_cast<uint16_t>(f[static_cast<size_t>(i)]);
        for (int b = 0; b < d; ++b) {
            if ((v >> b) & 1u) {
                out[bit_pos >> 3] |= static_cast<uint8_t>(1u << (bit_pos & 7u));
            }
            ++bit_pos;
        }
    }
}

// Returns false if check_modulus is true (d == 12) and any coefficient >= q.
bool kem_byte_decode(const uint8_t* in, int d, KemPoly& out, bool check_modulus = false) noexcept {
    size_t bit_pos = 0;
    bool all_valid = true;
    for (int i = 0; i < 256; ++i) {
        uint16_t v = 0;
        for (int b = 0; b < d; ++b) {
            if ((in[bit_pos >> 3] >> (bit_pos & 7u)) & 1u) {
                v |= static_cast<uint16_t>(1u << b);
            }
            ++bit_pos;
        }
        if (check_modulus && v >= static_cast<uint16_t>(kMlKemQ)) {
            all_valid = false;
        }
        out[static_cast<size_t>(i)] = static_cast<int16_t>((d == 12) ? (v % static_cast<uint16_t>(kMlKemQ)) : v);
    }
    return all_valid;
}

void kem_sample_ntt(const uint8_t rho[32], uint8_t j_col, uint8_t i_row, KemPoly& a_hat) noexcept {
    uint8_t seed[34];
    std::memcpy(seed, rho, 32);
    seed[32] = j_col;
    seed[33] = i_row;
    KeccakSponge xof(168); // SHAKE128
    xof.absorb(seed, 34);
    xof.finalize(0x1Fu);

    int idx = 0;
    uint8_t buf[3];
    while (idx < 256) {
        xof.squeeze(buf, 3);
        const uint16_t d1 = static_cast<uint16_t>(buf[0]) | (static_cast<uint16_t>(buf[1] & 0x0Fu) << 8);
        const uint16_t d2 = static_cast<uint16_t>(buf[1] >> 4) | (static_cast<uint16_t>(buf[2]) << 4);
        if (d1 < static_cast<uint16_t>(kMlKemQ)) {
            a_hat[static_cast<size_t>(idx++)] = static_cast<int16_t>(d1);
        }
        if (d2 < static_cast<uint16_t>(kMlKemQ) && idx < 256) {
            a_hat[static_cast<size_t>(idx++)] = static_cast<int16_t>(d2);
        }
    }
}

void kem_sample_cbd2(const uint8_t sigma[32], uint8_t nonce, KemPoly& out) noexcept {
    uint8_t input[33];
    std::memcpy(input, sigma, 32);
    input[32] = nonce;
    uint8_t buf[128];
    crypto::shake256(input, 33, buf, 128);
    for (int i = 0; i < 128; ++i) {
        const uint8_t b = buf[i];
        const int x0 = (b & 1u) + ((b >> 1) & 1u);
        const int y0 = ((b >> 2) & 1u) + ((b >> 3) & 1u);
        const int x1 = ((b >> 4) & 1u) + ((b >> 5) & 1u);
        const int y1 = ((b >> 6) & 1u) + ((b >> 7) & 1u);
        out[static_cast<size_t>(2 * i)]     = mod_q(x0 - y0);
        out[static_cast<size_t>(2 * i + 1)] = mod_q(x1 - y1);
    }
    crypto::secure_zero(input, sizeof(input));
    crypto::secure_zero(buf, sizeof(buf));
}

bool kpke_encrypt(const uint8_t ek[kMlKem768EkSize], const uint8_t m[32], const uint8_t r[32],
                  uint8_t ct[kMlKem768CtSize], bool validate_ek) noexcept {
    KemPolyVec t_hat{};
    for (int i = 0; i < kMlKemK; ++i) {
        if (!kem_byte_decode(ek + 384 * i, 12, t_hat[static_cast<size_t>(i)], validate_ek) && validate_ek) {
            return false;
        }
    }
    const uint8_t* rho = ek + 384 * kMlKemK;

    KemPolyVec y_hat{};
    KemPolyVec e1{};
    KemPoly    e2{};
    uint8_t N = 0;
    for (int i = 0; i < kMlKemK; ++i) {
        kem_sample_cbd2(r, N++, y_hat[static_cast<size_t>(i)]);
        kem_ntt(y_hat[static_cast<size_t>(i)]);
    }
    for (int i = 0; i < kMlKemK; ++i) {
        kem_sample_cbd2(r, N++, e1[static_cast<size_t>(i)]);
    }
    kem_sample_cbd2(r, N++, e2);

    // u = NTT^-1(A_hat^T * y_hat) + e1
    KemPolyVec u{};
    for (int i = 0; i < kMlKemK; ++i) {
        KemPoly acc{};
        for (int j = 0; j < kMlKemK; ++j) {
            KemPoly a_ji{};
            // A_hat[j][i] = SampleNTT(rho || i || j)
            kem_sample_ntt(rho, static_cast<uint8_t>(i), static_cast<uint8_t>(j), a_ji);
            kem_mul_ntts_acc(acc, a_ji, y_hat[static_cast<size_t>(j)]);
        }
        kem_inv_ntt(acc);
        kem_poly_add(u[static_cast<size_t>(i)], acc, e1[static_cast<size_t>(i)]);
    }

    // mu = Decompress_1(ByteDecode_1(m))
    KemPoly mu{};
    kem_byte_decode(m, 1, mu, false);
    for (int i = 0; i < 256; ++i) {
        mu[static_cast<size_t>(i)] = kem_decompress(static_cast<uint16_t>(mu[static_cast<size_t>(i)]), 1);
    }

    // v = NTT^-1(t_hat^T * y_hat) + e2 + mu
    KemPoly v{};
    for (int i = 0; i < kMlKemK; ++i) {
        kem_mul_ntts_acc(v, t_hat[static_cast<size_t>(i)], y_hat[static_cast<size_t>(i)]);
    }
    kem_inv_ntt(v);
    kem_poly_add(v, v, e2);
    kem_poly_add(v, v, mu);

    // Compress and encode c1 (du=10 -> 320 B/poly = 960 B) and c2 (dv=4 -> 128 B)
    for (int i = 0; i < kMlKemK; ++i) {
        KemPoly uc{};
        for (int c = 0; c < 256; ++c) {
            uc[static_cast<size_t>(c)] = static_cast<int16_t>(kem_compress(u[static_cast<size_t>(i)][static_cast<size_t>(c)], 10));
        }
        kem_byte_encode(uc, 10, ct + 320 * i);
    }
    KemPoly vc{};
    for (int c = 0; c < 256; ++c) {
        vc[static_cast<size_t>(c)] = static_cast<int16_t>(kem_compress(v[static_cast<size_t>(c)], 4));
    }
    kem_byte_encode(vc, 4, ct + 960);

    crypto::secure_zero(&y_hat, sizeof(y_hat));
    crypto::secure_zero(&e1, sizeof(e1));
    crypto::secure_zero(&e2, sizeof(e2));
    crypto::secure_zero(&mu, sizeof(mu));
    return true;
}

void kpke_decrypt(const uint8_t dk_pke[1152], const uint8_t ct[kMlKem768CtSize], uint8_t out_m[32]) noexcept {
    KemPolyVec u{};
    for (int i = 0; i < kMlKemK; ++i) {
        kem_byte_decode(ct + 320 * i, 10, u[static_cast<size_t>(i)], false);
        for (int c = 0; c < 256; ++c) {
            u[static_cast<size_t>(i)][static_cast<size_t>(c)] =
                kem_decompress(static_cast<uint16_t>(u[static_cast<size_t>(i)][static_cast<size_t>(c)]), 10);
        }
        kem_ntt(u[static_cast<size_t>(i)]);
    }

    KemPoly v{};
    kem_byte_decode(ct + 960, 4, v, false);
    for (int c = 0; c < 256; ++c) {
        v[static_cast<size_t>(c)] = kem_decompress(static_cast<uint16_t>(v[static_cast<size_t>(c)]), 4);
    }

    KemPolyVec s_hat{};
    for (int i = 0; i < kMlKemK; ++i) {
        kem_byte_decode(dk_pke + 384 * i, 12, s_hat[static_cast<size_t>(i)], false);
    }

    KemPoly su{};
    for (int i = 0; i < kMlKemK; ++i) {
        kem_mul_ntts_acc(su, s_hat[static_cast<size_t>(i)], u[static_cast<size_t>(i)]);
    }
    kem_inv_ntt(su);

    KemPoly w{};
    kem_poly_sub(w, v, su);
    for (int c = 0; c < 256; ++c) {
        w[static_cast<size_t>(c)] = static_cast<int16_t>(kem_compress(w[static_cast<size_t>(c)], 1));
    }
    kem_byte_encode(w, 1, out_m);

    crypto::secure_zero(&s_hat, sizeof(s_hat));
    crypto::secure_zero(&su, sizeof(su));
    crypto::secure_zero(&w, sizeof(w));
}

// ---------------------------------------------------------------------------
// RFC 8439 ChaCha20 & Poly1305 internals
// ---------------------------------------------------------------------------
inline void chacha_qr(uint32_t& a, uint32_t& b, uint32_t& c, uint32_t& d) noexcept {
    a += b; d ^= a; d = rotl32(d, 16);
    c += d; b ^= c; b = rotl32(b, 12);
    a += b; d ^= a; d = rotl32(d, 8);
    c += d; b ^= c; b = rotl32(b, 7);
}

void chacha20_block(const uint8_t key[32], uint32_t counter, const uint8_t nonce[12], uint8_t out[64]) noexcept {
    uint32_t state[16] = {
        0x61707865u, 0x3320646eu, 0x79622d32u, 0x6b206574u,
        load_le32(key + 0),  load_le32(key + 4),  load_le32(key + 8),  load_le32(key + 12),
        load_le32(key + 16), load_le32(key + 20), load_le32(key + 24), load_le32(key + 28),
        counter,
        load_le32(nonce + 0), load_le32(nonce + 4), load_le32(nonce + 8)
    };
    uint32_t x[16];
    std::memcpy(x, state, sizeof(state));
    for (int i = 0; i < 10; ++i) {
        chacha_qr(x[0], x[4], x[8],  x[12]);
        chacha_qr(x[1], x[5], x[9],  x[13]);
        chacha_qr(x[2], x[6], x[10], x[14]);
        chacha_qr(x[3], x[7], x[11], x[15]);
        chacha_qr(x[0], x[5], x[10], x[15]);
        chacha_qr(x[1], x[6], x[11], x[12]);
        chacha_qr(x[2], x[7], x[8],  x[13]);
        chacha_qr(x[3], x[4], x[9],  x[14]);
    }
    for (int i = 0; i < 16; ++i) {
        store_le32(out + 4 * i, x[i] + state[i]);
    }
    crypto::secure_zero(state, sizeof(state));
    crypto::secure_zero(x, sizeof(x));
}

struct Poly1305Ctx {
    uint32_t r[5]{};
    uint32_t h[5]{};
    uint32_t pad[4]{};
    uint8_t  buf[16]{};
    size_t   buf_len = 0;

    explicit Poly1305Ctx(const uint8_t key[32]) noexcept {
        r[0] = (load_le32(key + 0)     ) & 0x3ffffffu;
        r[1] = (load_le32(key + 3) >> 2) & 0x3ffff03u;
        r[2] = (load_le32(key + 6) >> 4) & 0x3ffc0ffu;
        r[3] = (load_le32(key + 9) >> 6) & 0x3f03fffu;
        r[4] = (load_le32(key + 12)>> 8) & 0x00fffffu;
        pad[0] = load_le32(key + 16);
        pad[1] = load_le32(key + 20);
        pad[2] = load_le32(key + 24);
        pad[3] = load_le32(key + 28);
    }

    ~Poly1305Ctx() {
        crypto::secure_zero(r, sizeof(r));
        crypto::secure_zero(h, sizeof(h));
        crypto::secure_zero(pad, sizeof(pad));
        crypto::secure_zero(buf, sizeof(buf));
    }

    void process_block(const uint8_t m[16], bool is_final_partial) noexcept {
        const uint32_t hibit = is_final_partial ? 0u : (1u << 24);
        const uint32_t r0 = r[0], r1 = r[1], r2 = r[2], r3 = r[3], r4 = r[4];
        const uint32_t s1 = r1 * 5u, s2 = r2 * 5u, s3 = r3 * 5u, s4 = r4 * 5u;

        uint32_t h0 = h[0] + ((load_le32(m + 0)     ) & 0x3ffffffu);
        uint32_t h1 = h[1] + ((load_le32(m + 3) >> 2) & 0x3ffffffu);
        uint32_t h2 = h[2] + ((load_le32(m + 6) >> 4) & 0x3ffffffu);
        uint32_t h3 = h[3] + ((load_le32(m + 9) >> 6) & 0x3ffffffu);
        uint32_t h4 = h[4] + ((load_le32(m + 12)>> 8) | hibit);

        uint64_t d0 = (uint64_t)h0 * r0 + (uint64_t)h1 * s4 + (uint64_t)h2 * s3 + (uint64_t)h3 * s2 + (uint64_t)h4 * s1;
        uint64_t d1 = (uint64_t)h0 * r1 + (uint64_t)h1 * r0 + (uint64_t)h2 * s4 + (uint64_t)h3 * s3 + (uint64_t)h4 * s2;
        uint64_t d2 = (uint64_t)h0 * r2 + (uint64_t)h1 * r1 + (uint64_t)h2 * r0 + (uint64_t)h3 * s4 + (uint64_t)h4 * s3;
        uint64_t d3 = (uint64_t)h0 * r3 + (uint64_t)h1 * r2 + (uint64_t)h2 * r1 + (uint64_t)h3 * r0 + (uint64_t)h4 * s4;
        uint64_t d4 = (uint64_t)h0 * r4 + (uint64_t)h1 * r3 + (uint64_t)h2 * r2 + (uint64_t)h3 * r1 + (uint64_t)h4 * r0;

        uint32_t c = static_cast<uint32_t>(d0 >> 26); h0 = static_cast<uint32_t>(d0) & 0x3ffffffu;
        d1 += c; c = static_cast<uint32_t>(d1 >> 26); h1 = static_cast<uint32_t>(d1) & 0x3ffffffu;
        d2 += c; c = static_cast<uint32_t>(d2 >> 26); h2 = static_cast<uint32_t>(d2) & 0x3ffffffu;
        d3 += c; c = static_cast<uint32_t>(d3 >> 26); h3 = static_cast<uint32_t>(d3) & 0x3ffffffu;
        d4 += c; c = static_cast<uint32_t>(d4 >> 26); h4 = static_cast<uint32_t>(d4) & 0x3ffffffu;
        h0 += c * 5u; c = h0 >> 26; h0 &= 0x3ffffffu;
        h1 += c;

        h[0] = h0; h[1] = h1; h[2] = h2; h[3] = h3; h[4] = h4;
    }

    void update(const uint8_t* data, size_t len) noexcept {
        size_t off = 0;
        if (buf_len > 0) {
            const size_t take = std::min(len, 16 - buf_len);
            std::memcpy(buf + buf_len, data, take);
            buf_len += take;
            off += take;
            if (buf_len == 16) {
                process_block(buf, false);
                buf_len = 0;
            }
        }
        while (off + 16 <= len) {
            process_block(data + off, false);
            off += 16;
        }
        if (off < len) {
            buf_len = len - off;
            std::memcpy(buf, data + off, buf_len);
        }
    }

    void pad16_zero() noexcept {
        if (buf_len > 0) {
            static constexpr uint8_t kZeros[16]{};
            update(kZeros, 16 - buf_len);
        }
    }

    void finish(uint8_t tag[16]) noexcept {
        if (buf_len > 0) {
            buf[buf_len] = 1u;
            for (size_t i = buf_len + 1; i < 16; ++i) buf[i] = 0u;
            process_block(buf, true);
            buf_len = 0;
        }

        uint32_t h0 = h[0], h1 = h[1], h2 = h[2], h3 = h[3], h4 = h[4];
        uint32_t c;
        c = h1 >> 26; h1 &= 0x3ffffffu;
        h2 += c; c = h2 >> 26; h2 &= 0x3ffffffu;
        h3 += c; c = h3 >> 26; h3 &= 0x3ffffffu;
        h4 += c; c = h4 >> 26; h4 &= 0x3ffffffu;
        h0 += c * 5u; c = h0 >> 26; h0 &= 0x3ffffffu;
        h1 += c;

        // Compute h + 5 - 2^130
        uint32_t g0 = h0 + 5u; c = g0 >> 26; g0 &= 0x3ffffffu;
        uint32_t g1 = h1 + c;  c = g1 >> 26; g1 &= 0x3ffffffu;
        uint32_t g2 = h2 + c;  c = g2 >> 26; g2 &= 0x3ffffffu;
        uint32_t g3 = h3 + c;  c = g3 >> 26; g3 &= 0x3ffffffu;
        uint32_t g4 = h4 + c - (1u << 26);

        uint32_t mask = (g4 >> 31) - 1u;
        g0 &= mask; g1 &= mask; g2 &= mask; g3 &= mask; g4 &= mask;
        mask = ~mask;
        h0 = (h0 & mask) | g0;
        h1 = (h1 & mask) | g1;
        h2 = (h2 & mask) | g2;
        h3 = (h3 & mask) | g3;
        h4 = (h4 & mask) | g4;

        // Convert from 26-bit limbs to 32-bit words
        h0 = ((h0      ) | (h1 << 26)) & 0xffffffffu;
        h1 = ((h1 >>  6) | (h2 << 20)) & 0xffffffffu;
        h2 = ((h2 >> 12) | (h3 << 14)) & 0xffffffffu;
        h3 = ((h3 >> 18) | (h4 <<  8)) & 0xffffffffu;

        uint64_t f;
        f = (uint64_t)h0 + pad[0];              h0 = static_cast<uint32_t>(f);
        f = (uint64_t)h1 + pad[1] + (f >> 32);  h1 = static_cast<uint32_t>(f);
        f = (uint64_t)h2 + pad[2] + (f >> 32);  h2 = static_cast<uint32_t>(f);
        f = (uint64_t)h3 + pad[3] + (f >> 32);  h3 = static_cast<uint32_t>(f);

        store_le32(tag + 0,  h0);
        store_le32(tag + 4,  h1);
        store_le32(tag + 8,  h2);
        store_le32(tag + 12, h3);
    }
};

// ---------------------------------------------------------------------------
// Cross-platform socket helpers
// ---------------------------------------------------------------------------
inline bool set_nonblocking(NativeSocket fd, bool nonblocking) noexcept {
#ifdef _WIN32
    u_long mode = nonblocking ? 1UL : 0UL;
    return ::ioctlsocket(static_cast<SOCKET>(fd), FIONBIO, &mode) == 0;
#else
    int flags = ::fcntl(fd, F_GETFL, 0);
    if (flags < 0) return false;
    if (nonblocking) flags |= O_NONBLOCK;
    else flags &= ~O_NONBLOCK;
    return ::fcntl(fd, F_SETFL, flags) == 0;
#endif
}

inline void set_tcp_nodelay(NativeSocket fd) noexcept {
    int nodelay = 1;
#ifdef _WIN32
    ::setsockopt(static_cast<SOCKET>(fd), IPPROTO_TCP, TCP_NODELAY,
                 reinterpret_cast<const char*>(&nodelay), sizeof(nodelay));
#else
    ::setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &nodelay, sizeof(nodelay));
#endif
}

inline int last_sock_err() noexcept {
#ifdef _WIN32
    return ::WSAGetLastError();
#else
    return errno;
#endif
}

inline bool sock_err_eintr(int err) noexcept {
#ifdef _WIN32
    return err == WSAEINTR;
#else
    return err == EINTR;
#endif
}

inline bool sock_err_inprogress(int err) noexcept {
#ifdef _WIN32
    return err == WSAEWOULDBLOCK || err == WSAEINPROGRESS;
#else
    return err == EINPROGRESS || err == EWOULDBLOCK || err == EAGAIN;
#endif
}

int poll_socket(NativeSocket fd, bool for_write, int timeout_ms) noexcept {
#ifdef _WIN32
    WSAPOLLFD pfd{};
    pfd.fd     = static_cast<SOCKET>(fd);
    pfd.events = for_write ? POLLWRNORM : POLLRDNORM;
    return ::WSAPoll(&pfd, 1, timeout_ms);
#else
    struct pollfd pfd{};
    pfd.fd     = fd;
    pfd.events = for_write ? POLLOUT : POLLIN;
    return ::poll(&pfd, 1, timeout_ms);
#endif
}

NativeSocket connect_tcp_timeout(const std::string& host, int port, int connect_timeout_ms, std::string& out_err) {
    if (!ensure_sockets_initialized()) {
        out_err = "socket subsystem init failed";
        return kInvalidSocket;
    }

    addrinfo hints{};
    hints.ai_family   = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    hints.ai_protocol = IPPROTO_TCP;

    addrinfo* res = nullptr;
    const std::string port_str = std::to_string(port);
    if (::getaddrinfo(host.c_str(), port_str.c_str(), &hints, &res) != 0 || !res) {
        out_err = "DNS resolution failed for " + host + ":" + port_str;
        return kInvalidSocket;
    }

    NativeSocket fd = kInvalidSocket;
    for (addrinfo* rp = res; rp != nullptr; rp = rp->ai_next) {
#ifdef _WIN32
        SOCKET s = ::socket(rp->ai_family, rp->ai_socktype, rp->ai_protocol);
        if (s == INVALID_SOCKET) continue;
        NativeSocket ns = static_cast<NativeSocket>(s);
#else
        int ns = ::socket(rp->ai_family, rp->ai_socktype, rp->ai_protocol);
        if (ns < 0) continue;
#endif
        set_nonblocking(ns, true);
#ifdef _WIN32
        int rc = ::connect(static_cast<SOCKET>(ns), rp->ai_addr, static_cast<int>(rp->ai_addrlen));
#else
        int rc = ::connect(ns, rp->ai_addr, rp->ai_addrlen);
#endif
        if (rc == 0) {
            set_nonblocking(ns, false);
            set_tcp_nodelay(ns);
            fd = ns;
            break;
        }
        const int err = last_sock_err();
        if (sock_err_inprogress(err)) {
            const int pr = poll_socket(ns, /*for_write=*/true, connect_timeout_ms);
            if (pr > 0) {
                int so_err = 0;
                socklen_t slen = sizeof(so_err);
#ifdef _WIN32
                ::getsockopt(static_cast<SOCKET>(ns), SOL_SOCKET, SO_ERROR,
                             reinterpret_cast<char*>(&so_err), &slen);
#else
                ::getsockopt(ns, SOL_SOCKET, SO_ERROR, &so_err, &slen);
#endif
                if (so_err == 0) {
                    set_nonblocking(ns, false);
                    set_tcp_nodelay(ns);
                    fd = ns;
                    break;
                }
            }
        }
        close_native_socket(ns);
    }

    ::freeaddrinfo(res);
    if (fd == kInvalidSocket) {
        out_err = "TCP connect failed/timed out to " + host + ":" + port_str;
    }
    return fd;
}

bool send_all_timeout(NativeSocket fd, const uint8_t* data, size_t len, int timeout_ms, std::string& out_err) {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(std::max(1, timeout_ms));
    size_t sent = 0;
    while (sent < len) {
        const auto now = std::chrono::steady_clock::now();
        if (now >= deadline) {
            out_err = "socket send timed out";
            return false;
        }
        const int rem_ms = static_cast<int>(std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now).count());
        const int pr = poll_socket(fd, /*for_write=*/true, std::max(1, rem_ms));
        if (pr < 0) {
            if (sock_err_eintr(last_sock_err())) continue;
            out_err = "socket poll(write) error";
            return false;
        }
        if (pr == 0) {
            out_err = "socket send timed out";
            return false;
        }
#ifdef _WIN32
        const int chunk = static_cast<int>(std::min<size_t>(len - sent, 1u << 20));
        const int n = ::send(static_cast<SOCKET>(fd), reinterpret_cast<const char*>(data + sent), chunk, 0);
#else
        const size_t chunk = std::min<size_t>(len - sent, 1u << 20);
#ifdef MSG_NOSIGNAL
        const ssize_t n = ::send(fd, data + sent, chunk, MSG_NOSIGNAL);
#else
        const ssize_t n = ::send(fd, data + sent, chunk, 0);
#endif
#endif
        if (n < 0) {
            if (sock_err_eintr(last_sock_err())) continue;
            out_err = "socket send failed";
            return false;
        }
        if (n == 0) {
            out_err = "socket closed during send";
            return false;
        }
        sent += static_cast<size_t>(n);
    }
    return true;
}

// Returns >0 bytes read, 0 on clean EOF, -1 on error/timeout.
int recv_some_timeout(NativeSocket fd, uint8_t* dst, size_t cap, int timeout_ms, std::string& out_err) {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(std::max(1, timeout_ms));
    while (true) {
        const auto now = std::chrono::steady_clock::now();
        if (now >= deadline) {
            out_err = "socket recv timed out";
            return -1;
        }
        const int rem_ms = static_cast<int>(std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now).count());
        const int pr = poll_socket(fd, /*for_write=*/false, std::max(1, rem_ms));
        if (pr < 0) {
            if (sock_err_eintr(last_sock_err())) continue;
            out_err = "socket poll(read) error";
            return -1;
        }
        if (pr == 0) {
            out_err = "socket recv timed out";
            return -1;
        }
#ifdef _WIN32
        const int req_n = static_cast<int>(std::min<size_t>(cap, 1u << 20));
        const int n = ::recv(static_cast<SOCKET>(fd), reinterpret_cast<char*>(dst), req_n, 0);
#else
        const ssize_t n = ::recv(fd, dst, std::min<size_t>(cap, 1u << 20), 0);
#endif
        if (n < 0) {
            if (sock_err_eintr(last_sock_err())) continue;
            out_err = "socket recv failed";
            return -1;
        }
        return static_cast<int>(n);
    }
}

bool recv_exact_timeout(NativeSocket fd, uint8_t* dst, size_t len, int timeout_ms, std::string& out_err, bool* out_clean_eof = nullptr) {
    if (out_clean_eof) *out_clean_eof = false;
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(std::max(1, timeout_ms));
    size_t got = 0;
    while (got < len) {
        const auto now = std::chrono::steady_clock::now();
        if (now >= deadline) {
            out_err = "socket recv_exact timed out";
            return false;
        }
        const int rem_ms = static_cast<int>(std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now).count());
        const int n = recv_some_timeout(fd, dst + got, len - got, std::max(1, rem_ms), out_err);
        if (n < 0) return false;
        if (n == 0) {
            if (got == 0 && out_clean_eof) *out_clean_eof = true;
            out_err = (got == 0) ? "EOF" : "unexpected EOF mid-frame";
            return false;
        }
        got += static_cast<size_t>(n);
    }
    return true;
}

// ---------------------------------------------------------------------------
// String / HTTP helpers
// ---------------------------------------------------------------------------
std::string trim_ws(const std::string& s) {
    size_t b = 0;
    while (b < s.size() && std::isspace(static_cast<unsigned char>(s[b]))) ++b;
    size_t e = s.size();
    while (e > b && std::isspace(static_cast<unsigned char>(s[e - 1]))) --e;
    return s.substr(b, e - b);
}

std::string to_lower_ascii(const std::string& s) {
    std::string out = s;
    for (char& c : out) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return out;
}

const char* http_reason_phrase(int status_code) noexcept {
    switch (status_code) {
        case 200: return "OK";
        case 201: return "Created";
        case 204: return "No Content";
        case 400: return "Bad Request";
        case 401: return "Unauthorized";
        case 403: return "Forbidden";
        case 404: return "Not Found";
        case 405: return "Method Not Allowed";
        case 500: return "Internal Server Error";
        case 501: return "Not Implemented";
        case 502: return "Bad Gateway";
        case 503: return "Service Unavailable";
        case 504: return "Gateway Timeout";
        default:  return "Status";
    }
}

bool parse_link_url(const std::string& base_url, std::string& out_host, int& out_port, std::string& out_base_path) {
    out_host.clear();
    out_port = 8085;
    out_base_path.clear();
    if (base_url.empty()) return false;

    size_t pos = 0;
    const size_t scheme = base_url.find("://");
    if (scheme != std::string::npos) {
        const std::string sch = to_lower_ascii(base_url.substr(0, scheme));
        if (sch == "http") out_port = 80;
        else if (sch == "https") out_port = 443;
        else if (sch == "strixs" || sch == "slpq") out_port = 8085;
        else return false;
        pos = scheme + 3;
    }

    size_t path_pos = base_url.find('/', pos);
    const std::string authority = (path_pos == std::string::npos)
        ? base_url.substr(pos)
        : base_url.substr(pos, path_pos - pos);
    if (path_pos != std::string::npos) {
        out_base_path = base_url.substr(path_pos);
        while (!out_base_path.empty() && out_base_path.back() == '/') out_base_path.pop_back();
    }
    if (authority.empty()) return false;

    if (authority[0] == '[') {
        const size_t rb = authority.find(']');
        if (rb == std::string::npos) return false;
        out_host = authority.substr(1, rb - 1);
        if (rb + 1 < authority.size() && authority[rb + 1] == ':') {
            out_port = std::atoi(authority.c_str() + rb + 2);
        }
    } else {
        const size_t colon = authority.rfind(':');
        if (colon != std::string::npos) {
            out_host = authority.substr(0, colon);
            out_port = std::atoi(authority.c_str() + colon + 1);
        } else {
            out_host = authority;
        }
    }
    return !out_host.empty() && out_port > 0 && out_port <= 65535;
}

std::string build_http_request_wire(const LinkHttpRequest& req,
                                    const std::string&     host,
                                    int                    port,
                                    const std::string&     base_path) {
    std::string full_path = base_path;
    if (req.path.empty()) {
        full_path += "/";
    } else if (req.path[0] == '/') {
        full_path += req.path;
    } else {
        full_path += "/";
        full_path += req.path;
    }

    std::ostringstream oss;
    oss << req.method << " " << full_path << " HTTP/1.1\r\n"
        << "Host: " << host << ":" << port << "\r\n"
        << "User-Agent: Glacier-StrixLink-PQ/1.0\r\n"
        << "Accept: */*\r\n"
        << "Connection: keep-alive\r\n";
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

struct ParsedHttpRespHeaders {
    int         status_code        = 0;
    std::string content_type;
    bool        has_content_length = false;
    size_t      content_length     = 0;
    bool        is_chunked         = false;
    bool        is_sse             = false;
};

bool parse_http_resp_headers(const std::string& hdr, ParsedHttpRespHeaders& out, std::string& out_err) {
    out = ParsedHttpRespHeaders{};
    const size_t first_eol = hdr.find("\r\n");
    const std::string status_line = (first_eol == std::string::npos) ? hdr : hdr.substr(0, first_eol);
    if (status_line.size() < 12 || status_line.compare(0, 5, "HTTP/") != 0) {
        out_err = "invalid HTTP response status line";
        return false;
    }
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
        const std::string k = to_lower_ascii(trim_ws(line.substr(0, colon)));
        const std::string v = trim_ws(line.substr(colon + 1));
        if (k == "content-type") {
            out.content_type = v;
            if (to_lower_ascii(v).find("text/event-stream") != std::string::npos) {
                out.is_sse = true;
            }
        } else if (k == "content-length") {
            out.has_content_length = true;
            out.content_length = static_cast<size_t>(std::strtoull(v.c_str(), nullptr, 10));
        } else if (k == "transfer-encoding") {
            if (to_lower_ascii(v).find("chunked") != std::string::npos) {
                out.is_chunked = true;
            }
        }
    }
    return true;
}

bool parse_http_server_request(const uint8_t* data, size_t len, LinkServerRequest& out, std::string& out_err) {
    out = LinkServerRequest{};
    out.raw_http.assign(reinterpret_cast<const char*>(data), len);
    const size_t hdr_end = out.raw_http.find("\r\n\r\n");
    if (hdr_end == std::string::npos) {
        out_err = "malformed HTTP request (missing CRLFCRLF)";
        return false;
    }
    const std::string hdr_block = out.raw_http.substr(0, hdr_end);
    out.body = out.raw_http.substr(hdr_end + 4);

    const size_t line_end = hdr_block.find("\r\n");
    const std::string req_line = (line_end == std::string::npos) ? hdr_block : hdr_block.substr(0, line_end);
    const size_t sp1 = req_line.find(' ');
    const size_t sp2 = (sp1 == std::string::npos) ? std::string::npos : req_line.find(' ', sp1 + 1);
    if (sp1 == std::string::npos || sp2 == std::string::npos) {
        out_err = "malformed HTTP request line";
        return false;
    }
    out.method = req_line.substr(0, sp1);
    out.raw_target = req_line.substr(sp1 + 1, sp2 - sp1 - 1);
    const size_t qm = out.raw_target.find('?');
    if (qm == std::string::npos) {
        out.path = out.raw_target;
    } else {
        out.path  = out.raw_target.substr(0, qm);
        out.query = out.raw_target.substr(qm + 1);
    }

    size_t pos = (line_end != std::string::npos) ? (line_end + 2) : hdr_block.size();
    while (pos < hdr_block.size()) {
        size_t eol = hdr_block.find("\r\n", pos);
        if (eol == std::string::npos) eol = hdr_block.size();
        const std::string line = hdr_block.substr(pos, eol - pos);
        pos = (eol < hdr_block.size()) ? (eol + 2) : hdr_block.size();
        const size_t colon = line.find(':');
        if (colon == std::string::npos) continue;
        out.headers.emplace_back(trim_ws(line.substr(0, colon)), trim_ws(line.substr(colon + 1)));
    }
    return true;
}

// Derive session keys from handshake inputs
void derive_session_keys(const Psk&     psk,
                         const uint8_t  ss_ec[32],
                         const uint8_t  ss_pq[32],
                         const uint8_t  transcript_hash[32],
                         uint8_t        c2s_key[32],
                         uint8_t        s2c_key[32],
                         uint8_t        c2s_iv[4],
                         uint8_t        s2c_iv[4],
                         uint8_t        server_mac_key[32]) {
    uint8_t ikm[64];
    std::memcpy(ikm, ss_ec, 32);
    std::memcpy(ikm + 32, ss_pq, 32);

    uint8_t info[7 + 32];
    std::memcpy(info, "SLPQ-v1", 7);
    std::memcpy(info + 7, transcript_hash, 32);

    uint8_t okm[104];
    crypto::hkdf_sha256(psk.bytes.data(), kPskSize, ikm, sizeof(ikm), info, sizeof(info), okm, sizeof(okm));
    std::memcpy(c2s_key, okm + 0, 32);
    std::memcpy(s2c_key, okm + 32, 32);
    std::memcpy(c2s_iv,  okm + 64, 4);
    std::memcpy(s2c_iv,  okm + 68, 4);
    std::memcpy(server_mac_key, okm + 72, 32);

    crypto::secure_zero(ikm, sizeof(ikm));
    crypto::secure_zero(okm, sizeof(okm));
}

void compute_client_mac(const Psk& psk, const uint8_t* ch_body, size_t ch_body_len, uint8_t out_mac[32]) {
    std::vector<uint8_t> buf(9 + ch_body_len);
    std::memcpy(buf.data(), "SLPQ-v1-C", 9);
    std::memcpy(buf.data() + 9, ch_body, ch_body_len);
    crypto::hmac_sha256(psk.bytes.data(), kPskSize, buf.data(), buf.size(), out_mac);
    crypto::secure_zero(buf.data(), buf.size());
}

void compute_server_mac(const uint8_t server_mac_key[32], const uint8_t transcript_hash[32], uint8_t out_mac[32]) {
    uint8_t buf[9 + 32];
    std::memcpy(buf, "SLPQ-v1-S", 9);
    std::memcpy(buf + 9, transcript_hash, 32);
    crypto::hmac_sha256(server_mac_key, 32, buf, sizeof(buf), out_mac);
    crypto::secure_zero(buf, sizeof(buf));
}

} // namespace

// ===========================================================================
// Public Cryptographic Primitives
// ===========================================================================
namespace crypto {

void secure_zero(void* ptr, size_t len) noexcept {
    if (!ptr || len == 0) return;
#ifdef _WIN32
    ::SecureZeroMemory(ptr, len);
#else
    volatile uint8_t* p = static_cast<volatile uint8_t*>(ptr);
    while (len--) *p++ = 0;
#endif
}

bool constant_time_equal(const uint8_t* a, const uint8_t* b, size_t len) noexcept {
    uint8_t diff = 0;
    for (size_t i = 0; i < len; ++i) {
        diff |= static_cast<uint8_t>(a[i] ^ b[i]);
    }
    return diff == 0;
}

bool random_bytes(uint8_t* dst, size_t len) {
    if (len == 0) return true;
    if (!dst) return false;
#ifdef _WIN32
    size_t off = 0;
    while (off < len) {
        const ULONG chunk = static_cast<ULONG>(std::min<size_t>(len - off, 1u << 24));
        const NTSTATUS st = ::BCryptGenRandom(nullptr, dst + off, chunk, BCRYPT_USE_SYSTEM_PREFERRED_RNG);
        if (st != 0) return false;
        off += chunk;
    }
    return true;
#elif defined(__APPLE__)
    ::arc4random_buf(dst, len);
    return true;
#else
    size_t off = 0;
    while (off < len) {
        const ssize_t n = ::getrandom(dst + off, len - off, 0);
        if (n < 0) {
            if (errno == EINTR) continue;
            // Fallback to /dev/urandom if getrandom unavailable
            int fd = ::open("/dev/urandom", O_RDONLY);
            if (fd < 0) return false;
            while (off < len) {
                const ssize_t r = ::read(fd, dst + off, len - off);
                if (r < 0) {
                    if (errno == EINTR) continue;
                    ::close(fd);
                    return false;
                }
                if (r == 0) {
                    ::close(fd);
                    return false;
                }
                off += static_cast<size_t>(r);
            }
            ::close(fd);
            return true;
        }
        off += static_cast<size_t>(n);
    }
    return true;
#endif
}

void sha256(const uint8_t* data, size_t len, uint8_t out[32]) {
    Sha256Ctx ctx;
    if (len > 0) ctx.update(data, len);
    ctx.final(out);
}

void hmac_sha256(const uint8_t* key, size_t key_len,
                 const uint8_t* data, size_t data_len,
                 uint8_t out[32]) {
    uint8_t k_pad[64]{};
    if (key_len > 64) {
        sha256(key, key_len, k_pad);
    } else if (key_len > 0) {
        std::memcpy(k_pad, key, key_len);
    }
    uint8_t ipad[64], opad[64];
    for (int i = 0; i < 64; ++i) {
        ipad[i] = static_cast<uint8_t>(k_pad[i] ^ 0x36u);
        opad[i] = static_cast<uint8_t>(k_pad[i] ^ 0x5cu);
    }
    uint8_t inner[32];
    {
        Sha256Ctx ctx;
        ctx.update(ipad, 64);
        if (data_len > 0) ctx.update(data, data_len);
        ctx.final(inner);
    }
    {
        Sha256Ctx ctx;
        ctx.update(opad, 64);
        ctx.update(inner, 32);
        ctx.final(out);
    }
    secure_zero(k_pad, sizeof(k_pad));
    secure_zero(ipad, sizeof(ipad));
    secure_zero(opad, sizeof(opad));
    secure_zero(inner, sizeof(inner));
}

void hkdf_extract_sha256(const uint8_t* salt, size_t salt_len,
                         const uint8_t* ikm, size_t ikm_len,
                         uint8_t prk[32]) {
    static constexpr uint8_t kZeroSalt[32]{};
    if (!salt || salt_len == 0) {
        hmac_sha256(kZeroSalt, 32, ikm, ikm_len, prk);
    } else {
        hmac_sha256(salt, salt_len, ikm, ikm_len, prk);
    }
}

bool hkdf_expand_sha256(const uint8_t prk[32],
                        const uint8_t* info, size_t info_len,
                        uint8_t* okm, size_t okm_len) {
    if (okm_len == 0) return true;
    const size_t n_blocks = (okm_len + 31) / 32;
    if (n_blocks > 255) return false;

    uint8_t t_prev[32]{};
    size_t  t_len = 0;
    std::vector<uint8_t> msg;
    msg.reserve(32 + info_len + 1);
    size_t out_off = 0;

    for (size_t i = 1; i <= n_blocks; ++i) {
        msg.clear();
        if (t_len > 0) msg.insert(msg.end(), t_prev, t_prev + t_len);
        if (info && info_len > 0) msg.insert(msg.end(), info, info + info_len);
        msg.push_back(static_cast<uint8_t>(i));
        hmac_sha256(prk, 32, msg.data(), msg.size(), t_prev);
        t_len = 32;
        const size_t take = std::min<size_t>(32, okm_len - out_off);
        std::memcpy(okm + out_off, t_prev, take);
        out_off += take;
    }
    secure_zero(t_prev, sizeof(t_prev));
    secure_zero(msg.data(), msg.size());
    return true;
}

bool hkdf_sha256(const uint8_t* salt, size_t salt_len,
                 const uint8_t* ikm, size_t ikm_len,
                 const uint8_t* info, size_t info_len,
                 uint8_t* okm, size_t okm_len) {
    uint8_t prk[32];
    hkdf_extract_sha256(salt, salt_len, ikm, ikm_len, prk);
    const bool ok = hkdf_expand_sha256(prk, info, info_len, okm, okm_len);
    secure_zero(prk, sizeof(prk));
    return ok;
}

void sha3_256(const uint8_t* data, size_t len, uint8_t out[32]) {
    KeccakSponge sp(136);
    if (len > 0) sp.absorb(data, len);
    sp.finalize(0x06u);
    sp.squeeze(out, 32);
}

void sha3_512(const uint8_t* data, size_t len, uint8_t out[64]) {
    KeccakSponge sp(72);
    if (len > 0) sp.absorb(data, len);
    sp.finalize(0x06u);
    sp.squeeze(out, 64);
}

void shake128(const uint8_t* data, size_t len, uint8_t* out, size_t out_len) {
    KeccakSponge sp(168);
    if (len > 0) sp.absorb(data, len);
    sp.finalize(0x1Fu);
    if (out_len > 0) sp.squeeze(out, out_len);
}

void shake256(const uint8_t* data, size_t len, uint8_t* out, size_t out_len) {
    KeccakSponge sp(136);
    if (len > 0) sp.absorb(data, len);
    sp.finalize(0x1Fu);
    if (out_len > 0) sp.squeeze(out, out_len);
}

bool x25519_scalarmult(uint8_t out[32], const uint8_t scalar[32], const uint8_t point[32]) {
    uint8_t z[32];
    std::memcpy(z, scalar, 32);
    z[0]  &= 248u;
    z[31] &= 127u;
    z[31] |= 64u;

    static constexpr Gf25519 k121665 = {0xdb41, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};

    Gf25519 x, a, b, c, d, e, f;
    gf_unpack(x, point);
    gf_zero(a); a[0] = 1;
    gf_copy(b, x);
    gf_zero(c);
    gf_zero(d); d[0] = 1;

    for (int i = 254; i >= 0; --i) {
        const int64_t r = (z[i >> 3] >> (i & 7)) & 1;
        gf_cswap(a, b, r);
        gf_cswap(c, d, r);
        gf_add(e, a, c);
        gf_sub(a, a, c);
        gf_add(c, b, d);
        gf_sub(b, b, d);
        gf_sqr(d, e);
        gf_sqr(f, a);
        gf_mul(a, c, a);
        gf_mul(c, b, e);
        gf_add(e, a, c);
        gf_sub(a, a, c);
        gf_sqr(b, a);
        gf_sub(c, d, f);
        gf_mul(a, c, k121665);
        gf_add(a, a, d);
        gf_mul(c, c, a);
        gf_mul(a, d, f);
        gf_mul(d, b, x);
        gf_sqr(b, e);
        gf_cswap(a, b, r);
        gf_cswap(c, d, r);
    }

    gf_inv(c, c);
    gf_mul(a, a, c);
    gf_pack(out, a);

    secure_zero(z, sizeof(z));
    secure_zero(a, sizeof(a));
    secure_zero(b, sizeof(b));
    secure_zero(c, sizeof(c));
    secure_zero(d, sizeof(d));
    secure_zero(e, sizeof(e));
    secure_zero(f, sizeof(f));

    // Reject all-zero output (low-order input point) per RFC 7748 Section 6.1
    uint8_t acc = 0;
    for (int i = 0; i < 32; ++i) acc |= out[i];
    return acc != 0;
}

void x25519_public_from_private(uint8_t pub[32], const uint8_t priv[32]) {
    static constexpr uint8_t kBasepoint[32] = {9};
    (void)x25519_scalarmult(pub, priv, kBasepoint);
}

bool x25519_keygen(uint8_t priv[32], uint8_t pub[32]) {
    if (!random_bytes(priv, 32)) return false;
    x25519_public_from_private(pub, priv);
    return true;
}

void mlkem768_keygen_internal(const uint8_t d[32], const uint8_t z[32],
                              uint8_t ek[kMlKem768EkSize], uint8_t dk[kMlKem768DkSize]) {
    // FIPS 203 Algorithm 13: (rho, sigma) = G(d || k) with k = 3
    uint8_t d_k[33];
    std::memcpy(d_k, d, 32);
    d_k[32] = static_cast<uint8_t>(kMlKemK);
    uint8_t rho_sigma[64];
    sha3_512(d_k, 33, rho_sigma);
    const uint8_t* rho   = rho_sigma;
    const uint8_t* sigma = rho_sigma + 32;

    uint8_t N = 0;
    KemPolyVec s_hat{};
    KemPolyVec e_hat{};
    for (int i = 0; i < kMlKemK; ++i) {
        kem_sample_cbd2(sigma, N++, s_hat[static_cast<size_t>(i)]);
        kem_ntt(s_hat[static_cast<size_t>(i)]);
    }
    for (int i = 0; i < kMlKemK; ++i) {
        kem_sample_cbd2(sigma, N++, e_hat[static_cast<size_t>(i)]);
        kem_ntt(e_hat[static_cast<size_t>(i)]);
    }

    // t_hat = A_hat * s_hat + e_hat
    KemPolyVec t_hat{};
    for (int i = 0; i < kMlKemK; ++i) {
        KemPoly acc{};
        for (int j = 0; j < kMlKemK; ++j) {
            KemPoly a_ij{};
            kem_sample_ntt(rho, static_cast<uint8_t>(j), static_cast<uint8_t>(i), a_ij);
            kem_mul_ntts_acc(acc, a_ij, s_hat[static_cast<size_t>(j)]);
        }
        kem_poly_add(t_hat[static_cast<size_t>(i)], acc, e_hat[static_cast<size_t>(i)]);
    }

    // ek = ByteEncode_12(t_hat) || rho (1152 + 32 = 1184)
    for (int i = 0; i < kMlKemK; ++i) {
        kem_byte_encode(t_hat[static_cast<size_t>(i)], 12, ek + 384 * i);
    }
    std::memcpy(ek + 1152, rho, 32);

    // dk = dk_PKE(1152) || ek(1184) || H(ek)(32) || z(32) = 2400
    for (int i = 0; i < kMlKemK; ++i) {
        kem_byte_encode(s_hat[static_cast<size_t>(i)], 12, dk + 384 * i);
    }
    std::memcpy(dk + 1152, ek, kMlKem768EkSize);
    sha3_256(ek, kMlKem768EkSize, dk + 1152 + kMlKem768EkSize);
    std::memcpy(dk + 1152 + kMlKem768EkSize + 32, z, 32);

    secure_zero(d_k, sizeof(d_k));
    secure_zero(rho_sigma, sizeof(rho_sigma));
    secure_zero(&s_hat, sizeof(s_hat));
    secure_zero(&e_hat, sizeof(e_hat));
}

bool mlkem768_encaps_internal(const uint8_t ek[kMlKem768EkSize], const uint8_t m[32],
                              uint8_t ct[kMlKem768CtSize], uint8_t ss[kMlKem768SsSize]) {
    uint8_t m_h[64];
    std::memcpy(m_h, m, 32);
    sha3_256(ek, kMlKem768EkSize, m_h + 32);

    uint8_t kr[64];
    sha3_512(m_h, 64, kr);

    const bool ok = kpke_encrypt(ek, m, kr + 32, ct, /*validate_ek=*/true);
    if (ok) {
        std::memcpy(ss, kr, 32);
    } else {
        secure_zero(ss, 32);
    }
    secure_zero(m_h, sizeof(m_h));
    secure_zero(kr, sizeof(kr));
    return ok;
}

bool mlkem768_keygen(uint8_t ek[kMlKem768EkSize], uint8_t dk[kMlKem768DkSize]) {
    uint8_t dz[64];
    if (!random_bytes(dz, 64)) return false;
    mlkem768_keygen_internal(dz, dz + 32, ek, dk);
    secure_zero(dz, sizeof(dz));
    return true;
}

bool mlkem768_encaps(const uint8_t ek[kMlKem768EkSize],
                     uint8_t ct[kMlKem768CtSize], uint8_t ss[kMlKem768SsSize]) {
    uint8_t m[32];
    if (!random_bytes(m, 32)) return false;
    const bool ok = mlkem768_encaps_internal(ek, m, ct, ss);
    secure_zero(m, sizeof(m));
    return ok;
}

void mlkem768_decaps(const uint8_t dk[kMlKem768DkSize],
                     const uint8_t ct[kMlKem768CtSize],
                     uint8_t ss[kMlKem768SsSize]) {
    const uint8_t* dk_pke = dk;
    const uint8_t* ek_pke = dk + 1152;
    const uint8_t* h_ek   = dk + 1152 + kMlKem768EkSize;
    const uint8_t* z      = dk + 1152 + kMlKem768EkSize + 32;

    uint8_t m_prime[32];
    kpke_decrypt(dk_pke, ct, m_prime);

    uint8_t mh[64];
    std::memcpy(mh, m_prime, 32);
    std::memcpy(mh + 32, h_ek, 32);
    uint8_t kr_prime[64];
    sha3_512(mh, 64, kr_prime);

    // Implicit rejection key: K_bar = SHAKE256(z || ct, 32)
    uint8_t z_ct[32 + kMlKem768CtSize];
    std::memcpy(z_ct, z, 32);
    std::memcpy(z_ct + 32, ct, kMlKem768CtSize);
    uint8_t k_bar[32];
    shake256(z_ct, sizeof(z_ct), k_bar, 32);

    // Re-encrypt and compare in constant time
    uint8_t ct_prime[kMlKem768CtSize];
    (void)kpke_encrypt(ek_pke, m_prime, kr_prime + 32, ct_prime, /*validate_ek=*/false);

    uint8_t diff = 0;
    for (size_t i = 0; i < kMlKem768CtSize; ++i) {
        diff |= static_cast<uint8_t>(ct[i] ^ ct_prime[i]);
    }
    // sel = 0xFF if diff == 0 else 0x00 (constant-time, branchless)
    const uint32_t is_zero = ((static_cast<uint32_t>(diff) | static_cast<uint32_t>(0u - static_cast<uint32_t>(diff))) >> 31) ^ 1u;
    const uint8_t  sel = static_cast<uint8_t>(0u - is_zero);
    for (int i = 0; i < 32; ++i) {
        ss[i] = static_cast<uint8_t>((kr_prime[i] & sel) | (k_bar[i] & static_cast<uint8_t>(~sel)));
    }

    secure_zero(m_prime, sizeof(m_prime));
    secure_zero(mh, sizeof(mh));
    secure_zero(kr_prime, sizeof(kr_prime));
    secure_zero(z_ct, sizeof(z_ct));
    secure_zero(k_bar, sizeof(k_bar));
    secure_zero(ct_prime, sizeof(ct_prime));
}

#if defined(__AVX2__)
inline void chacha20_xor_avx2(const uint8_t key[32],
                              uint32_t& ctr,
                              const uint8_t nonce[12],
                              const uint8_t*& in,
                              uint8_t*& out,
                              size_t& remaining) noexcept {
    const __m256i rot16_mask = _mm256_setr_epi8(
        2, 3, 0, 1, 6, 7, 4, 5, 10, 11, 8, 9, 14, 15, 12, 13,
        2, 3, 0, 1, 6, 7, 4, 5, 10, 11, 8, 9, 14, 15, 12, 13);
    const __m256i rot8_mask = _mm256_setr_epi8(
        3, 0, 1, 2, 7, 4, 5, 6, 11, 8, 9, 10, 15, 12, 13, 14,
        3, 0, 1, 2, 7, 4, 5, 6, 11, 8, 9, 10, 15, 12, 13, 14);

    __m256i init[16];
    init[0]  = _mm256_set1_epi32(static_cast<int>(0x61707865u));
    init[1]  = _mm256_set1_epi32(static_cast<int>(0x3320646eu));
    init[2]  = _mm256_set1_epi32(static_cast<int>(0x79622d32u));
    init[3]  = _mm256_set1_epi32(static_cast<int>(0x6b206574u));
    for (int i = 0; i < 8; ++i) {
        init[4 + i] = _mm256_set1_epi32(static_cast<int>(load_le32(key + 4 * i)));
    }
    init[12] = _mm256_add_epi32(_mm256_set1_epi32(static_cast<int>(ctr)),
                                _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7));
    init[13] = _mm256_set1_epi32(static_cast<int>(load_le32(nonce + 0)));
    init[14] = _mm256_set1_epi32(static_cast<int>(load_le32(nonce + 4)));
    init[15] = _mm256_set1_epi32(static_cast<int>(load_le32(nonce + 8)));

    const __m256i ctr_step = _mm256_set1_epi32(8);

    auto qr_vec = [&](__m256i& a, __m256i& b, __m256i& c, __m256i& d) noexcept {
        a = _mm256_add_epi32(a, b);
        d = _mm256_shuffle_epi8(_mm256_xor_si256(d, a), rot16_mask);
        c = _mm256_add_epi32(c, d);
        __m256i t = _mm256_xor_si256(b, c);
        b = _mm256_or_si256(_mm256_slli_epi32(t, 12), _mm256_srli_epi32(t, 20));
        a = _mm256_add_epi32(a, b);
        d = _mm256_shuffle_epi8(_mm256_xor_si256(d, a), rot8_mask);
        c = _mm256_add_epi32(c, d);
        t = _mm256_xor_si256(b, c);
        b = _mm256_or_si256(_mm256_slli_epi32(t, 7), _mm256_srli_epi32(t, 25));
    };

    while (remaining >= 512) {
        __m256i x[16];
        for (int i = 0; i < 16; ++i) x[i] = init[i];

        for (int r = 0; r < 10; ++r) {
            qr_vec(x[0], x[4], x[8],  x[12]);
            qr_vec(x[1], x[5], x[9],  x[13]);
            qr_vec(x[2], x[6], x[10], x[14]);
            qr_vec(x[3], x[7], x[11], x[15]);
            qr_vec(x[0], x[5], x[10], x[15]);
            qr_vec(x[1], x[6], x[11], x[12]);
            qr_vec(x[2], x[7], x[8],  x[13]);
            qr_vec(x[3], x[4], x[9],  x[14]);
        }

        for (int i = 0; i < 16; ++i) x[i] = _mm256_add_epi32(x[i], init[i]);

        __m256i s0[4], s1[4], s2[4], s3[4];
        for (int q = 0; q < 4; ++q) {
            const __m256i r0 = x[4 * q + 0];
            const __m256i r1 = x[4 * q + 1];
            const __m256i r2 = x[4 * q + 2];
            const __m256i r3 = x[4 * q + 3];
            const __m256i t0 = _mm256_unpacklo_epi32(r0, r1);
            const __m256i t1 = _mm256_unpackhi_epi32(r0, r1);
            const __m256i t2 = _mm256_unpacklo_epi32(r2, r3);
            const __m256i t3 = _mm256_unpackhi_epi32(r2, r3);
            s0[q] = _mm256_unpacklo_epi64(t0, t2);
            s1[q] = _mm256_unpackhi_epi64(t0, t2);
            s2[q] = _mm256_unpacklo_epi64(t1, t3);
            s3[q] = _mm256_unpackhi_epi64(t1, t3);
        }

        auto xor_store_pair = [&](int blk_idx, const __m256i col[4]) noexcept {
            const __m256i ks0_lo = _mm256_permute2x128_si256(col[0], col[1], 0x20);
            const __m256i ks1_lo = _mm256_permute2x128_si256(col[2], col[3], 0x20);
            const __m256i ks0_hi = _mm256_permute2x128_si256(col[0], col[1], 0x31);
            const __m256i ks1_hi = _mm256_permute2x128_si256(col[2], col[3], 0x31);

            const size_t o_lo = static_cast<size_t>(blk_idx) * 64u;
            const size_t o_hi = static_cast<size_t>(blk_idx + 4) * 64u;
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + o_lo + 0),
                                _mm256_xor_si256(ks0_lo, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(in + o_lo + 0))));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + o_lo + 32),
                                _mm256_xor_si256(ks1_lo, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(in + o_lo + 32))));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + o_hi + 0),
                                _mm256_xor_si256(ks0_hi, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(in + o_hi + 0))));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + o_hi + 32),
                                _mm256_xor_si256(ks1_hi, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(in + o_hi + 32))));
        };

        xor_store_pair(0, s0);
        xor_store_pair(1, s1);
        xor_store_pair(2, s2);
        xor_store_pair(3, s3);

        init[12] = _mm256_add_epi32(init[12], ctr_step);
        ctr += 8u;
        in += 512;
        out += 512;
        remaining -= 512;
    }

    crypto::secure_zero(init, sizeof(init));
}
#endif

void chacha20_xor(const uint8_t key[32], uint32_t counter, const uint8_t nonce[12],
                  const uint8_t* in, uint8_t* out, size_t len) {
    size_t remaining = len;
    uint32_t ctr = counter;
#if defined(__AVX2__)
    if (remaining >= 512) {
        chacha20_xor_avx2(key, ctr, nonce, in, out, remaining);
    }
#endif
    if (remaining == 0) return;

    uint32_t state[16] = {
        0x61707865u, 0x3320646eu, 0x79622d32u, 0x6b206574u,
        load_le32(key + 0),  load_le32(key + 4),  load_le32(key + 8),  load_le32(key + 12),
        load_le32(key + 16), load_le32(key + 20), load_le32(key + 24), load_le32(key + 28),
        ctr,
        load_le32(nonce + 0), load_le32(nonce + 4), load_le32(nonce + 8)
    };
    uint32_t x[16];
    uint8_t block[64];
    while (remaining > 0) {
        state[12] = ctr++;
        std::memcpy(x, state, sizeof(state));
        for (int i = 0; i < 10; ++i) {
            chacha_qr(x[0], x[4], x[8],  x[12]);
            chacha_qr(x[1], x[5], x[9],  x[13]);
            chacha_qr(x[2], x[6], x[10], x[14]);
            chacha_qr(x[3], x[7], x[11], x[15]);
            chacha_qr(x[0], x[5], x[10], x[15]);
            chacha_qr(x[1], x[6], x[11], x[12]);
            chacha_qr(x[2], x[7], x[8],  x[13]);
            chacha_qr(x[3], x[4], x[9],  x[14]);
        }
        for (int i = 0; i < 16; ++i) {
            store_le32(block + 4 * i, x[i] + state[i]);
        }
        const size_t take = std::min<size_t>(64, remaining);
        for (size_t i = 0; i < take; ++i) {
            out[i] = static_cast<uint8_t>(in[i] ^ block[i]);
        }
        in += take;
        out += take;
        remaining -= take;
    }
    secure_zero(state, sizeof(state));
    secure_zero(x, sizeof(x));
    secure_zero(block, sizeof(block));
}

void poly1305_mac(const uint8_t key[32], const uint8_t* msg, size_t msg_len, uint8_t tag[16]) {
    Poly1305Ctx ctx(key);
    if (msg_len > 0) ctx.update(msg, msg_len);
    ctx.finish(tag);
}

void chacha20_poly1305_encrypt(const uint8_t key[32], const uint8_t nonce[12],
                               const uint8_t* aad, size_t aad_len,
                               const uint8_t* pt, size_t pt_len,
                               uint8_t* ct, uint8_t tag[16]) {
    uint8_t otk_block[64];
    chacha20_block(key, 0u, nonce, otk_block);

    if (pt_len > 0) {
        chacha20_xor(key, 1u, nonce, pt, ct, pt_len);
    }

    Poly1305Ctx poly(otk_block);
    if (aad && aad_len > 0) {
        poly.update(aad, aad_len);
        poly.pad16_zero();
    }
    if (ct && pt_len > 0) {
        poly.update(ct, pt_len);
        poly.pad16_zero();
    }
    uint8_t lens[16];
    store_le64(lens + 0, static_cast<uint64_t>(aad_len));
    store_le64(lens + 8, static_cast<uint64_t>(pt_len));
    poly.update(lens, 16);
    poly.finish(tag);

    secure_zero(otk_block, sizeof(otk_block));
}

bool chacha20_poly1305_decrypt(const uint8_t key[32], const uint8_t nonce[12],
                               const uint8_t* aad, size_t aad_len,
                               const uint8_t* ct, size_t ct_len,
                               const uint8_t tag[16],
                               uint8_t* pt) {
    uint8_t otk_block[64];
    chacha20_block(key, 0u, nonce, otk_block);

    Poly1305Ctx poly(otk_block);
    if (aad && aad_len > 0) {
        poly.update(aad, aad_len);
        poly.pad16_zero();
    }
    if (ct && ct_len > 0) {
        poly.update(ct, ct_len);
        poly.pad16_zero();
    }
    uint8_t lens[16];
    store_le64(lens + 0, static_cast<uint64_t>(aad_len));
    store_le64(lens + 8, static_cast<uint64_t>(ct_len));
    poly.update(lens, 16);

    uint8_t expected_tag[16];
    poly.finish(expected_tag);
    secure_zero(otk_block, sizeof(otk_block));

    if (!constant_time_equal(expected_tag, tag, 16)) {
        secure_zero(expected_tag, sizeof(expected_tag));
        if (pt && ct_len > 0) secure_zero(pt, ct_len);
        return false;
    }
    secure_zero(expected_tag, sizeof(expected_tag));

    if (ct_len > 0) {
        chacha20_xor(key, 1u, nonce, ct, pt, ct_len);
    }
    return true;
}

} // namespace crypto

// ===========================================================================
// Fast Built-In LZ77/LZ4-Style Block Compressor
// ===========================================================================
std::vector<uint8_t> compress_fast(const uint8_t* data, size_t len) {
    std::vector<uint8_t> out;
    out.reserve(4 + len + (len / 255) + 16);
    out.resize(4);
    store_le32(out.data(), static_cast<uint32_t>(len));
    if (len == 0) return out;

    auto emit_length = [&](size_t v) {
        while (v >= 255) {
            out.push_back(255u);
            v -= 255;
        }
        out.push_back(static_cast<uint8_t>(v));
    };

    constexpr size_t kHashBits = 12;
    constexpr size_t kHashSize = 1u << kHashBits;
    constexpr uint32_t kNoEntry = 0xFFFFFFFFu;
    std::array<uint32_t, kHashSize> htab;
    htab.fill(kNoEntry);

    auto hash4 = [](const uint8_t* p) -> uint32_t {
        return (load_le32(p) * 2654435761u) >> (32 - kHashBits);
    };

    size_t anchor = 0;
    size_t pos    = 0;
    const size_t match_limit = (len >= 12) ? (len - 5) : 0;

    while (pos < match_limit) {
        const uint32_t h = hash4(data + pos);
        const uint32_t cand = htab[h];
        htab[h] = static_cast<uint32_t>(pos);

        if (cand != kNoEntry && pos > cand && (pos - cand) <= 65535u &&
            load_le32(data + cand) == load_le32(data + pos)) {
            size_t mlen = 4;
            while (pos + mlen < len && data[cand + mlen] == data[pos + mlen]) {
                ++mlen;
            }
            const size_t lit_len = pos - anchor;
            const size_t ml_code = mlen - 4;
            const uint8_t tok = static_cast<uint8_t>(
                (std::min<size_t>(lit_len, 15) << 4) | std::min<size_t>(ml_code, 15));
            out.push_back(tok);
            if (lit_len >= 15) emit_length(lit_len - 15);
            if (lit_len > 0) out.insert(out.end(), data + anchor, data + pos);

            const uint16_t offset = static_cast<uint16_t>(pos - cand);
            out.push_back(static_cast<uint8_t>(offset & 0xFFu));
            out.push_back(static_cast<uint8_t>((offset >> 8) & 0xFFu));
            if (ml_code >= 15) emit_length(ml_code - 15);

            pos += mlen;
            anchor = pos;
            if (pos >= 2 && pos < match_limit) {
                htab[hash4(data + pos - 2)] = static_cast<uint32_t>(pos - 2);
            }
            continue;
        }
        ++pos;
    }

    // Emit trailing literals
    const size_t last_lit = len - anchor;
    const uint8_t tok = static_cast<uint8_t>(std::min<size_t>(last_lit, 15) << 4);
    out.push_back(tok);
    if (last_lit >= 15) emit_length(last_lit - 15);
    if (last_lit > 0) out.insert(out.end(), data + anchor, data + len);
    return out;
}

bool decompress_fast(const uint8_t* data, size_t len, std::vector<uint8_t>& out, size_t max_output_bytes) {
    out.clear();
    if (!data || len < 4) return false;
    const uint32_t orig_len = load_le32(data);
    if (orig_len > max_output_bytes) return false;
    if (orig_len == 0) return len == 4;

    // Mathematical upper bound on valid output expansion from `len` compressed bytes:
    // after 4-byte header and >=1 literal byte (for offset >= 1), each token/ext byte adds <= 255 bytes.
    const size_t body_len = len - 4;
    if (body_len == 0) return false;
    const size_t max_possible = (body_len <= (std::numeric_limits<size_t>::max() - 20) / 255)
                                    ? (body_len * 255 + 20)
                                    : max_output_bytes;
    if (orig_len > max_possible) return false;

    // Avoid upfront 64 MiB reserve() on small crafted headers.
    out.reserve(std::min<size_t>(orig_len, std::max<size_t>(len * 8, 4096)));
    size_t ip = 4;

    while (ip < len) {
        const uint8_t tok = data[ip++];
        size_t lit_len = static_cast<size_t>(tok >> 4);
        if (lit_len == 15) {
            while (true) {
                if (ip >= len) return false;
                const uint8_t b = data[ip++];
                if (lit_len > orig_len - out.size() || b > (orig_len - out.size()) - lit_len) return false;
                lit_len += b;
                if (b != 255) break;
            }
        }
        if (lit_len > len - ip || lit_len > orig_len - out.size()) return false;
        out.insert(out.end(), data + ip, data + ip + lit_len);
        ip += lit_len;

        if (ip >= len) break; // End of stream after trailing literals

        if (len - ip < 2) return false;
        const uint16_t offset = load_le16(data + ip);
        ip += 2;
        if (offset == 0 || offset > out.size()) return false;

        size_t match_len = static_cast<size_t>(tok & 0x0Fu) + 4;
        if ((tok & 0x0Fu) == 15) {
            while (true) {
                if (ip >= len) return false;
                const uint8_t b = data[ip++];
                if (match_len > orig_len - out.size() || b > (orig_len - out.size()) - match_len) return false;
                match_len += b;
                if (b != 255) break;
            }
        }
        if (match_len > orig_len - out.size()) return false;
        const size_t src_start = out.size() - offset;
        for (size_t i = 0; i < match_len; ++i) {
            out.push_back(out[src_start + i]);
        }
    }

    return out.size() == orig_len;
}

// ===========================================================================
// PSK Management
// ===========================================================================
uint64_t Psk::pool_fingerprint() const {
    uint8_t msg[8 + kPskSize];
    std::memcpy(msg, "pool-key", 8);
    std::memcpy(msg + 8, bytes.data(), kPskSize);
    uint8_t h[32];
    crypto::sha256(msg, sizeof(msg), h);
    const uint64_t fp = load_le64(h);
    crypto::secure_zero(msg, sizeof(msg));
    crypto::secure_zero(h, sizeof(h));
    return fp;
}

bool parse_psk_string(const std::string& text, Psk& out_psk, std::string* out_err) {
    out_psk.clear();
    if (text.size() == kPskSize) {
        // Check if it looks like raw 32 bytes (not ASCII hex — 32 hex chars would only be 16 bytes)
        std::memcpy(out_psk.bytes.data(), text.data(), kPskSize);
        out_psk.valid = true;
        return true;
    }

    const std::string trimmed = trim_ws(text);
    if (trimmed.empty()) {
        if (out_err) *out_err = "empty PSK value";
        return false;
    }

    // Check for 64-character hex string (exact 32-byte key)
    if (trimmed.size() == 64) {
        auto hex_val = [](char c) -> int {
            if (c >= '0' && c <= '9') return c - '0';
            if (c >= 'a' && c <= 'f') return c - 'a' + 10;
            if (c >= 'A' && c <= 'F') return c - 'A' + 10;
            return -1;
        };
        bool all_hex = true;
        for (size_t i = 0; i < 32; ++i) {
            const int hi = hex_val(trimmed[2 * i]);
            const int lo = hex_val(trimmed[2 * i + 1]);
            if (hi < 0 || lo < 0) {
                all_hex = false;
                break;
            }
            out_psk.bytes[i] = static_cast<uint8_t>((hi << 4) | lo);
        }
        if (all_hex) {
            out_psk.valid = true;
            return true;
        }
    }

    // Derive 32-byte key via SHA-256 of trimmed passphrase
    crypto::sha256(reinterpret_cast<const uint8_t*>(trimmed.data()), trimmed.size(), out_psk.bytes.data());
    out_psk.valid = true;
    return true;
}

bool load_psk_from_file(const std::string& path, Psk& out_psk, std::string* out_err) {
    out_psk.clear();
    if (path.empty()) {
        if (out_err) *out_err = "empty PSK file path";
        return false;
    }
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) {
        if (out_err) *out_err = "failed to open PSK file: " + path;
        return false;
    }
    std::string content((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
    const bool ok = parse_psk_string(content, out_psk, out_err);
    if (!content.empty()) crypto::secure_zero(content.data(), content.size());
    return ok;
}

bool load_psk_from_env(const std::string& env_var, Psk& out_psk, std::string* out_err) {
    out_psk.clear();
    if (env_var.empty()) {
        if (out_err) *out_err = "empty PSK env var name";
        return false;
    }
    const char* v = std::getenv(env_var.c_str());
    if (!v || *v == '\0') {
        if (out_err) *out_err = "PSK environment variable not set: " + env_var;
        return false;
    }
    std::string tmp(v);
    const bool ok = parse_psk_string(tmp, out_psk, out_err);
    if (!tmp.empty()) crypto::secure_zero(tmp.data(), tmp.size());
    return ok;
}

// ===========================================================================
// Socket Utilities & Protocol Peek
// ===========================================================================
bool ensure_sockets_initialized() {
#ifdef _WIN32
    static bool ok = []() {
        WSADATA wsa{};
        return ::WSAStartup(MAKEWORD(2, 2), &wsa) == 0;
    }();
    return ok;
#else
    return true;
#endif
}

void close_native_socket(NativeSocket fd) {
    if (fd == kInvalidSocket) return;
#ifdef _WIN32
    ::closesocket(static_cast<SOCKET>(fd));
#else
    ::close(fd);
#endif
}

bool peek_is_strix_link(NativeSocket fd, int timeout_ms) {
    if (fd == kInvalidSocket) return false;
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(std::max(1, timeout_ms));
    uint8_t buf[4]{};
    while (true) {
        const auto now = std::chrono::steady_clock::now();
        if (now >= deadline) return false;
        const int rem_ms = static_cast<int>(std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now).count());
        const int pr = poll_socket(fd, /*for_write=*/false, std::max(1, rem_ms));
        if (pr < 0) {
            if (sock_err_eintr(last_sock_err())) continue;
            return false;
        }
        if (pr == 0) return false;
#ifdef _WIN32
        const int n = ::recv(static_cast<SOCKET>(fd), reinterpret_cast<char*>(buf), 4, MSG_PEEK);
#else
        const ssize_t n = ::recv(fd, buf, 4, MSG_PEEK);
#endif
        if (n <= 0) {
            if (n < 0 && sock_err_eintr(last_sock_err())) continue;
            return false;
        }
        // Fast reject: no standard HTTP method starts with 'S'
        if (buf[0] != kMagic[0]) return false;
        if (n >= 4) {
            return std::memcmp(buf, kMagic, 4) == 0;
        }
        // Check prefix so far; if mismatch reject immediately
        for (int i = 0; i < static_cast<int>(n); ++i) {
            if (buf[i] != kMagic[i]) return false;
        }
        // Wait briefly for remaining magic bytes
        std::this_thread::yield();
    }
}

// ===========================================================================
// FrameCipher (Authenticated AEAD Framing + Monotonic Seq + Optional LZ)
// ===========================================================================
FrameCipher::FrameCipher(FrameCipher&& other) noexcept
    : key(other.key), iv_prefix(other.iv_prefix), seq(other.seq) {
    other.clear();
}

FrameCipher& FrameCipher::operator=(FrameCipher&& other) noexcept {
    if (this != &other) {
        clear();
        key       = other.key;
        iv_prefix = other.iv_prefix;
        seq       = other.seq;
        other.clear();
    }
    return *this;
}

void FrameCipher::clear() noexcept {
    crypto::secure_zero(key.data(), key.size());
    crypto::secure_zero(iv_prefix.data(), iv_prefix.size());
    seq = 0;
}

bool FrameCipher::seal(uint8_t flags, const uint8_t* payload, size_t payload_len,
                       bool enable_compression, std::vector<uint8_t>& out_wire,
                       std::string* out_err) {
    if (seq == UINT64_MAX) {
        if (out_err) *out_err = "sequence number exhausted";
        return false;
    }

    uint8_t eff_flags = static_cast<uint8_t>(flags & ~kFlagCompressed);
    std::vector<uint8_t> comp_buf;
    const uint8_t* pt_ptr = payload;
    size_t         pt_len = payload_len;

    if (enable_compression && payload && payload_len >= 64 && !(flags & kFlagKeepalivePing)) {
        comp_buf = compress_fast(payload, payload_len);
        if (comp_buf.size() < payload_len) {
            eff_flags |= kFlagCompressed;
            pt_ptr = comp_buf.data();
            pt_len = comp_buf.size();
        }
    }

    if (pt_len > kMaxFrameBodyBytes) {
        if (out_err) *out_err = "frame body exceeds maximum size";
        return false;
    }

    out_wire.resize(kFrameHeaderSize + pt_len + kAeadTagSize);
    store_be32(out_wire.data(), static_cast<uint32_t>(pt_len));
    out_wire[4] = eff_flags;

    // AAD = body_len_be32(4) || flags(1) || seq_be64(8)
    uint8_t aad[kFrameHeaderSize + 8];
    std::memcpy(aad, out_wire.data(), kFrameHeaderSize);
    store_be64(aad + kFrameHeaderSize, seq);

    // 96-bit Nonce = iv_prefix(4) || seq_be64(8)
    uint8_t nonce[kAeadNonceSize];
    std::memcpy(nonce, iv_prefix.data(), kAeadIvPrefixSize);
    store_be64(nonce + kAeadIvPrefixSize, seq);

    crypto::chacha20_poly1305_encrypt(key.data(), nonce,
                                      aad, sizeof(aad),
                                      pt_ptr, pt_len,
                                      out_wire.data() + kFrameHeaderSize,
                                      out_wire.data() + kFrameHeaderSize + pt_len);
    ++seq;
    return true;
}

bool FrameCipher::open(const uint8_t* wire, size_t wire_len,
                       uint8_t& out_flags, std::vector<uint8_t>& out_payload,
                       std::string* out_err) {
    out_payload.clear();
    if (seq == UINT64_MAX) {
        if (out_err) *out_err = "receive sequence number exhausted";
        return false;
    }
    if (wire_len < kFrameHeaderSize + kAeadTagSize) {
        if (out_err) *out_err = "truncated frame";
        return false;
    }
    const uint32_t body_len = load_be32(wire);
    const uint8_t  flags    = wire[4];
    if (body_len > kMaxFrameBodyBytes || wire_len != kFrameHeaderSize + static_cast<size_t>(body_len) + kAeadTagSize) {
        if (out_err) *out_err = "invalid frame length";
        return false;
    }

    uint8_t aad[kFrameHeaderSize + 8];
    std::memcpy(aad, wire, kFrameHeaderSize);
    store_be64(aad + kFrameHeaderSize, seq);

    uint8_t nonce[kAeadNonceSize];
    std::memcpy(nonce, iv_prefix.data(), kAeadIvPrefixSize);
    store_be64(nonce + kAeadIvPrefixSize, seq);

    std::vector<uint8_t> pt(body_len);
    const bool ok = crypto::chacha20_poly1305_decrypt(key.data(), nonce,
                                                      aad, sizeof(aad),
                                                      wire + kFrameHeaderSize, body_len,
                                                      wire + kFrameHeaderSize + body_len,
                                                      pt.data());
    if (!ok) {
        if (out_err) *out_err = "AEAD tag verification failed (tampered or replayed frame)";
        return false;
    }

    ++seq; // Monotonic increment ONLY after AEAD authentication succeeds!
    out_flags = flags;

    if (flags & kFlagCompressed) {
        if (!decompress_fast(pt.data(), pt.size(), out_payload, kMaxFrameBodyBytes)) {
            if (out_err) *out_err = "LZ decompression failed";
            return false;
        }
    } else {
        out_payload = std::move(pt);
    }
    return true;
}

// ===========================================================================
// StrixLinkSession (1-RTT Forward-Secret X25519 + ML-KEM-768 + PSK)
// ===========================================================================
StrixLinkSession::~StrixLinkSession() {
    close();
}

StrixLinkSession::StrixLinkSession(StrixLinkSession&& other) noexcept
    : fd_(other.fd_),
      established_(other.established_),
      compress_(other.compress_),
      handshake_ms_(other.handshake_ms_),
      tx_(std::move(other.tx_)),
      rx_(std::move(other.rx_)) {
    other.fd_ = kInvalidSocket;
    other.established_ = false;
    other.handshake_ms_ = 0.0;
}

StrixLinkSession& StrixLinkSession::operator=(StrixLinkSession&& other) noexcept {
    if (this != &other) {
        close();
        fd_           = other.fd_;
        established_  = other.established_;
        compress_     = other.compress_;
        handshake_ms_ = other.handshake_ms_;
        tx_           = std::move(other.tx_);
        rx_           = std::move(other.rx_);
        other.fd_ = kInvalidSocket;
        other.established_ = false;
        other.handshake_ms_ = 0.0;
    }
    return *this;
}

void StrixLinkSession::close() noexcept {
    if (fd_ != kInvalidSocket) {
        close_native_socket(fd_);
        fd_ = kInvalidSocket;
    }
    tx_.clear();
    rx_.clear();
    established_ = false;
}

bool StrixLinkSession::connect_and_handshake(const std::string& host, int port, const Psk& psk,
                                             int connect_timeout_ms, int handshake_timeout_ms,
                                             bool compress, std::string* out_err) {
    close();
    std::string err;
    NativeSocket s = connect_tcp_timeout(host, port, connect_timeout_ms, err);
    if (s == kInvalidSocket) {
        if (out_err) *out_err = err;
        return false;
    }
    if (!handshake_client(s, psk, handshake_timeout_ms, compress, &err)) {
        close_native_socket(s);
        if (out_err) *out_err = err;
        return false;
    }
    return true;
}

bool StrixLinkSession::handshake_client(NativeSocket fd, const Psk& psk, int timeout_ms,
                                        bool compress, std::string* out_err) {
    close();
    if (!psk.valid) {
        if (out_err) *out_err = "invalid PSK";
        return false;
    }
    const auto t0 = std::chrono::steady_clock::now();

    // Generate client ephemeral X25519 + ML-KEM-768 keypairs + nonce
    uint8_t client_nonce[kNonceSize]{};
    uint8_t c_x_priv[kX25519KeySize]{};
    uint8_t c_x_pub[kX25519KeySize]{};
    std::array<uint8_t, kMlKem768EkSize> c_ek{};
    std::array<uint8_t, kMlKem768DkSize> c_dk{};

    auto wipe_secrets = [&]() {
        crypto::secure_zero(c_x_priv, sizeof(c_x_priv));
        crypto::secure_zero(c_dk.data(), c_dk.size());
    };

    if (!crypto::random_bytes(client_nonce, kNonceSize) ||
        !crypto::x25519_keygen(c_x_priv, c_x_pub) ||
        !crypto::mlkem768_keygen(c_ek.data(), c_dk.data())) {
        wipe_secrets();
        if (out_err) *out_err = "CSPRNG / keygen failure";
        return false;
    }

    // Build ClientHello: MAGIC(4) | ver(1) | nonce(32) | x_pub(32) | ek(1184) | mac(32)
    std::array<uint8_t, kClientHelloSize> ch{};
    size_t off = 0;
    std::memcpy(ch.data() + off, kMagic, 4); off += 4;
    ch[off++] = kProtocolVersion;
    std::memcpy(ch.data() + off, client_nonce, kNonceSize); off += kNonceSize;
    std::memcpy(ch.data() + off, c_x_pub, kX25519KeySize); off += kX25519KeySize;
    std::memcpy(ch.data() + off, c_ek.data(), kMlKem768EkSize); off += kMlKem768EkSize;
    compute_client_mac(psk, ch.data(), off, ch.data() + off);

    std::string io_err;
    if (!send_all_timeout(fd, ch.data(), ch.size(), timeout_ms, io_err)) {
        wipe_secrets();
        if (out_err) *out_err = "failed sending ClientHello: " + io_err;
        return false;
    }

    // Receive ServerHello: MAGIC(4) | ver(1) | s_nonce(32) | s_x_pub(32) | mlkem_ct(1088) | server_mac(32)
    std::array<uint8_t, kServerHelloSize> sh{};
    if (!recv_exact_timeout(fd, sh.data(), sh.size(), timeout_ms, io_err)) {
        wipe_secrets();
        if (out_err) *out_err = "failed receiving ServerHello: " + io_err;
        return false;
    }
    if (std::memcmp(sh.data(), kMagic, 4) != 0 || sh[4] != kProtocolVersion) {
        wipe_secrets();
        if (out_err) *out_err = "invalid ServerHello magic/version";
        return false;
    }

    const uint8_t* s_x_pub    = sh.data() + 5 + kNonceSize;
    const uint8_t* mlkem_ct   = s_x_pub + kX25519KeySize;
    const uint8_t* server_mac = mlkem_ct + kMlKem768CtSize;
    const size_t   sh_body_len = kServerHelloSize - kMacSize;

    // Shared secrets
    uint8_t ss_ec[32]{};
    uint8_t ss_pq[32]{};
    if (!crypto::x25519_scalarmult(ss_ec, c_x_priv, s_x_pub)) {
        wipe_secrets();
        crypto::secure_zero(ss_ec, sizeof(ss_ec));
        if (out_err) *out_err = "invalid server X25519 public key";
        return false;
    }
    crypto::mlkem768_decaps(c_dk.data(), mlkem_ct, ss_pq);

    // Transcript hash = SHA-256(ClientHello || ServerHello_body)
    uint8_t transcript_hash[32]{};
    {
        Sha256Ctx hctx;
        hctx.update(ch.data(), ch.size());
        hctx.update(sh.data(), sh_body_len);
        hctx.final(transcript_hash);
    }

    uint8_t c2s_key[32], s2c_key[32], c2s_iv[4], s2c_iv[4], server_mac_key[32];
    derive_session_keys(psk, ss_ec, ss_pq, transcript_hash,
                        c2s_key, s2c_key, c2s_iv, s2c_iv, server_mac_key);

    uint8_t expected_server_mac[32]{};
    compute_server_mac(server_mac_key, transcript_hash, expected_server_mac);
    const bool mac_ok = crypto::constant_time_equal(expected_server_mac, server_mac, 32);

    wipe_secrets();
    crypto::secure_zero(ss_ec, sizeof(ss_ec));
    crypto::secure_zero(ss_pq, sizeof(ss_pq));
    crypto::secure_zero(server_mac_key, sizeof(server_mac_key));
    crypto::secure_zero(expected_server_mac, sizeof(expected_server_mac));

    if (!mac_ok) {
        crypto::secure_zero(c2s_key, sizeof(c2s_key));
        crypto::secure_zero(s2c_key, sizeof(s2c_key));
        if (out_err) *out_err = "ServerHello authentication failed (PSK or KEM mismatch)";
        return false;
    }

    std::memcpy(tx_.key.data(), c2s_key, 32);
    std::memcpy(tx_.iv_prefix.data(), c2s_iv, 4);
    tx_.seq = 0;

    std::memcpy(rx_.key.data(), s2c_key, 32);
    std::memcpy(rx_.iv_prefix.data(), s2c_iv, 4);
    rx_.seq = 0;

    crypto::secure_zero(c2s_key, sizeof(c2s_key));
    crypto::secure_zero(s2c_key, sizeof(s2c_key));

    fd_ = fd;
    compress_ = compress;
    established_ = true;
    handshake_ms_ = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return true;
}

bool StrixLinkSession::handshake_server(NativeSocket fd, const Psk& psk, int timeout_ms,
                                        bool compress, std::string* out_err) {
    close();
    if (!psk.valid) {
        if (out_err) *out_err = "invalid PSK";
        return false;
    }
    const auto t0 = std::chrono::steady_clock::now();

    std::array<uint8_t, kClientHelloSize> ch{};
    std::string io_err;
    // Read 5-byte magic + version first so plaintext/wrong-protocol traffic fails instantaneously
    if (!recv_exact_timeout(fd, ch.data(), 5, timeout_ms, io_err)) {
        if (out_err) *out_err = "failed receiving ClientHello header: " + io_err;
        return false;
    }
    if (std::memcmp(ch.data(), kMagic, 4) != 0 || ch[4] != kProtocolVersion) {
        if (out_err) *out_err = "invalid ClientHello magic/version";
        return false;
    }
    if (!recv_exact_timeout(fd, ch.data() + 5, ch.size() - 5, timeout_ms, io_err)) {
        if (out_err) *out_err = "failed receiving ClientHello body: " + io_err;
        return false;
    }

    // Verify PSK auth_mac in constant time BEFORE allocating ML-KEM/X25519 state!
    const size_t ch_body_len = kClientHelloSize - kMacSize;
    uint8_t expected_client_mac[32]{};
    compute_client_mac(psk, ch.data(), ch_body_len, expected_client_mac);
    const bool client_auth_ok = crypto::constant_time_equal(expected_client_mac, ch.data() + ch_body_len, 32);
    crypto::secure_zero(expected_client_mac, sizeof(expected_client_mac));
    if (!client_auth_ok) {
        if (out_err) *out_err = "ClientHello PSK authentication failed";
        return false;
    }

    const uint8_t* c_x_pub = ch.data() + 5 + kNonceSize;
    const uint8_t* c_ek    = c_x_pub + kX25519KeySize;

    uint8_t server_nonce[kNonceSize]{};
    uint8_t s_x_priv[kX25519KeySize]{};
    uint8_t s_x_pub[kX25519KeySize]{};
    uint8_t ss_ec[32]{};
    uint8_t ss_pq[32]{};
    std::array<uint8_t, kMlKem768CtSize> mlkem_ct{};

    auto wipe_secrets = [&]() {
        crypto::secure_zero(s_x_priv, sizeof(s_x_priv));
        crypto::secure_zero(ss_ec, sizeof(ss_ec));
        crypto::secure_zero(ss_pq, sizeof(ss_pq));
    };

    if (!crypto::random_bytes(server_nonce, kNonceSize) ||
        !crypto::x25519_keygen(s_x_priv, s_x_pub) ||
        !crypto::x25519_scalarmult(ss_ec, s_x_priv, c_x_pub) ||
        !crypto::mlkem768_encaps(c_ek, mlkem_ct.data(), ss_pq)) {
        wipe_secrets();
        if (out_err) *out_err = "server key exchange / ML-KEM encaps failed";
        return false;
    }

    // Build ServerHello
    std::array<uint8_t, kServerHelloSize> sh{};
    size_t off = 0;
    std::memcpy(sh.data() + off, kMagic, 4); off += 4;
    sh[off++] = kProtocolVersion;
    std::memcpy(sh.data() + off, server_nonce, kNonceSize); off += kNonceSize;
    std::memcpy(sh.data() + off, s_x_pub, kX25519KeySize); off += kX25519KeySize;
    std::memcpy(sh.data() + off, mlkem_ct.data(), kMlKem768CtSize); off += kMlKem768CtSize;

    uint8_t transcript_hash[32]{};
    {
        Sha256Ctx hctx;
        hctx.update(ch.data(), ch.size());
        hctx.update(sh.data(), off);
        hctx.final(transcript_hash);
    }

    uint8_t c2s_key[32], s2c_key[32], c2s_iv[4], s2c_iv[4], server_mac_key[32];
    derive_session_keys(psk, ss_ec, ss_pq, transcript_hash,
                        c2s_key, s2c_key, c2s_iv, s2c_iv, server_mac_key);
    compute_server_mac(server_mac_key, transcript_hash, sh.data() + off);

    wipe_secrets();
    crypto::secure_zero(server_mac_key, sizeof(server_mac_key));

    if (!send_all_timeout(fd, sh.data(), sh.size(), timeout_ms, io_err)) {
        crypto::secure_zero(c2s_key, sizeof(c2s_key));
        crypto::secure_zero(s2c_key, sizeof(s2c_key));
        if (out_err) *out_err = "failed sending ServerHello: " + io_err;
        return false;
    }

    // Server sends with s2c, receives with c2s
    std::memcpy(tx_.key.data(), s2c_key, 32);
    std::memcpy(tx_.iv_prefix.data(), s2c_iv, 4);
    tx_.seq = 0;

    std::memcpy(rx_.key.data(), c2s_key, 32);
    std::memcpy(rx_.iv_prefix.data(), c2s_iv, 4);
    rx_.seq = 0;

    crypto::secure_zero(c2s_key, sizeof(c2s_key));
    crypto::secure_zero(s2c_key, sizeof(s2c_key));

    fd_ = fd;
    compress_ = compress;
    established_ = true;
    handshake_ms_ = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return true;
}

bool StrixLinkSession::send_frame(uint8_t flags, const uint8_t* payload, size_t len,
                                  int timeout_ms, uint64_t* out_wire_bytes, std::string* out_err) {
    if (!established_ || fd_ == kInvalidSocket) {
        if (out_err) *out_err = "session not established";
        return false;
    }
    std::vector<uint8_t> wire;
    if (!tx_.seal(flags, payload, len, compress_, wire, out_err)) {
        return false;
    }
    std::string io_err;
    if (!send_all_timeout(fd_, wire.data(), wire.size(), timeout_ms, io_err)) {
        if (out_err) *out_err = io_err;
        return false;
    }
    if (out_wire_bytes) *out_wire_bytes += wire.size();
    return true;
}

bool StrixLinkSession::recv_frame(uint8_t& out_flags, std::vector<uint8_t>& out_payload,
                                  int timeout_ms, uint64_t* out_wire_bytes, std::string* out_err) {
    if (!established_ || fd_ == kInvalidSocket) {
        if (out_err) *out_err = "session not established";
        return false;
    }
    while (true) {
        uint8_t hdr[kFrameHeaderSize];
        std::string io_err;
        if (!recv_exact_timeout(fd_, hdr, kFrameHeaderSize, timeout_ms, io_err)) {
            if (out_err) *out_err = io_err;
            return false;
        }
        const uint32_t body_len = load_be32(hdr);
        if (body_len > kMaxFrameBodyBytes) {
            if (out_err) *out_err = "frame body_len exceeds maximum";
            return false;
        }
        std::vector<uint8_t> wire(kFrameHeaderSize + static_cast<size_t>(body_len) + kAeadTagSize);
        std::memcpy(wire.data(), hdr, kFrameHeaderSize);
        if (!recv_exact_timeout(fd_, wire.data() + kFrameHeaderSize,
                                static_cast<size_t>(body_len) + kAeadTagSize,
                                timeout_ms, io_err)) {
            if (out_err) *out_err = io_err;
            return false;
        }
        if (out_wire_bytes) *out_wire_bytes += wire.size();
        if (!rx_.open(wire.data(), wire.size(), out_flags, out_payload, out_err)) {
            return false;
        }
        if (out_flags & kFlagKeepalivePing) {
            continue; // Transparently skip keepalive pings
        }
        return true;
    }
}

int StrixLinkSession::wait_readable(int timeout_ms) const noexcept {
    if (!established_ || fd_ == kInvalidSocket) return -1;
    while (true) {
        const int pr = poll_socket(fd_, /*for_write=*/false, std::max(0, timeout_ms));
        if (pr < 0) {
            if (sock_err_eintr(last_sock_err())) continue;
            return -1;
        }
        return (pr > 0) ? 1 : 0;
    }
}

// ===========================================================================
// StrixLinkPool (Keep-Alive Session Pooling)
// ===========================================================================
StrixLinkPool::StrixLinkPool(int max_idle_per_endpoint, int idle_ttl_sec)
    : max_idle_per_endpoint_(std::max(1, max_idle_per_endpoint)),
      idle_ttl_sec_(std::max(5, idle_ttl_sec)) {}

StrixLinkPool::~StrixLinkPool() {
    clear();
}

StrixLinkPool& StrixLinkPool::global() {
    static StrixLinkPool instance;
    return instance;
}

std::string StrixLinkPool::make_key(const std::string& host, int port, uint64_t psk_fp, bool compress) {
    char buf[64];
    std::snprintf(buf, sizeof(buf), ":%d:%016llx:%d",
                  port, static_cast<unsigned long long>(psk_fp), compress ? 1 : 0);
    return host + buf;
}

std::unique_ptr<StrixLinkSession> StrixLinkPool::acquire(const std::string& host,
                                                         int                port,
                                                         const Psk&         psk,
                                                         bool               compress,
                                                         int                connect_timeout_ms,
                                                         int                handshake_timeout_ms,
                                                         bool&              out_reused,
                                                         std::string*       out_err) {
    out_reused = false;
    if (!psk.valid) {
        if (out_err) *out_err = "PSK is not loaded/valid";
        return nullptr;
    }

    const std::string key = make_key(host, port, psk.pool_fingerprint(), compress);
    const auto now = std::chrono::steady_clock::now();

    {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = pools_.find(key);
        if (it != pools_.end()) {
            auto& vec = it->second;
            while (!vec.empty()) {
                auto entry = std::move(vec.back());
                vec.pop_back();
                const auto age_sec = std::chrono::duration_cast<std::chrono::seconds>(now - entry.last_used).count();
                if (age_sec <= idle_ttl_sec_ && entry.session && entry.session->established()) {
                    out_reused = true;
                    return std::move(entry.session);
                }
            }
        }
    }

    auto sess = std::make_unique<StrixLinkSession>();
    if (!sess->connect_and_handshake(host, port, psk, connect_timeout_ms, handshake_timeout_ms, compress, out_err)) {
        return nullptr;
    }
    return sess;
}

void StrixLinkPool::release(const std::string&                host,
                            int                               port,
                            const Psk&                        psk,
                            bool                              compress,
                            std::unique_ptr<StrixLinkSession> session) {
    if (!session || !session->established() || !psk.valid) return;
    const std::string key = make_key(host, port, psk.pool_fingerprint(), compress);
    std::lock_guard<std::mutex> lk(mu_);
    auto& vec = pools_[key];
    if (static_cast<int>(vec.size()) < max_idle_per_endpoint_) {
        vec.push_back(PooledEntry{std::move(session), std::chrono::steady_clock::now()});
    }
}

void StrixLinkPool::clear() {
    std::lock_guard<std::mutex> lk(mu_);
    pools_.clear();
}

// ===========================================================================
// High-Level HTTP-over-StrixLink Client API
// ===========================================================================
LinkHttpResponse strix_link_http_request(const LinkHttpRequest& req,
                                         const Psk&             psk,
                                         StrixLinkPool*         pool) {
    LinkHttpResponse resp;
    const auto t0 = std::chrono::steady_clock::now();
    auto finish = [&]() -> LinkHttpResponse {
        resp.latency_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return resp;
    };

    std::string host = req.host;
    int         port = req.port;
    std::string base_path;
    if (host.empty()) {
        if (!parse_link_url(req.base_url, host, port, base_path)) {
            resp.error = "invalid host/base_url: " + req.base_url;
            return finish();
        }
    }
    if (!psk.valid) {
        resp.error = "invalid StrixLink PSK";
        return finish();
    }

    StrixLinkPool& active_pool = pool ? *pool : StrixLinkPool::global();
    const std::string http_wire = build_http_request_wire(req, host, port, base_path);
    const int hs_timeout = std::max(req.connect_timeout_ms, 5000);

    for (int attempt = 0; attempt < 2; ++attempt) {
        bool reused = false;
        std::string err;
        auto sess = active_pool.acquire(host, port, psk, req.compress,
                                        req.connect_timeout_ms, hs_timeout, reused, &err);
        if (!sess) {
            resp.error = err;
            return finish();
        }

        resp.stats = LinkWireStats{};
        resp.stats.reused_session = reused;
        resp.stats.handshake_ms   = reused ? 0.0 : sess->handshake_ms();
        resp.stats.raw_bytes_sent = http_wire.size();

        if (!sess->send_frame(0, reinterpret_cast<const uint8_t*>(http_wire.data()),
                              http_wire.size(), std::max(req.read_timeout_ms, 10000),
                              &resp.stats.wire_bytes_sent, &err)) {
            if (reused && attempt == 0) continue; // Stale keep-alive: retry fresh
            resp.error = "send failed: " + err;
            return finish();
        }

        uint8_t flags = 0;
        std::vector<uint8_t> payload;
        if (!sess->recv_frame(flags, payload, req.read_timeout_ms, &resp.stats.wire_bytes_recv, &err)) {
            if (reused && attempt == 0) continue; // Stale keep-alive closed by server: retry fresh
            resp.error = "recv failed: " + err;
            return finish();
        }
        resp.stats.raw_bytes_recv += payload.size();

        const std::string first_str(reinterpret_cast<const char*>(payload.data()), payload.size());
        const size_t hdr_end = first_str.find("\r\n\r\n");
        if (hdr_end == std::string::npos) {
            resp.error = "malformed HTTP response frame (missing CRLFCRLF)";
            return finish();
        }

        ParsedHttpRespHeaders hdrs;
        if (!parse_http_resp_headers(first_str.substr(0, hdr_end), hdrs, err)) {
            resp.error = err;
            return finish();
        }

        resp.status_code  = hdrs.status_code;
        resp.content_type = hdrs.content_type;
        resp.body         = first_str.substr(hdr_end + 4);

        // If server streamed response in chunks, collect remaining frames until kFlagStreamEnd
        if ((flags & kFlagStreamChunk) && !(flags & kFlagStreamEnd)) {
            while (true) {
                uint8_t cflags = 0;
                std::vector<uint8_t> cpay;
                if (!sess->recv_frame(cflags, cpay, req.read_timeout_ms, &resp.stats.wire_bytes_recv, &err)) {
                    resp.error = "stream recv failed: " + err;
                    return finish();
                }
                resp.stats.raw_bytes_recv += cpay.size();
                if (!cpay.empty()) {
                    resp.body.append(reinterpret_cast<const char*>(cpay.data()), cpay.size());
                }
                if (cflags & kFlagStreamEnd) break;
            }
        }

        resp.transport_ok = true;
        active_pool.release(host, port, psk, req.compress, std::move(sess));
        return finish();
    }

    return finish();
}

LinkHttpStreamResult strix_link_http_proxy_stream(const LinkHttpRequest&    req,
                                                  const Psk&                psk,
                                                  const LinkHeaderCallback& on_headers,
                                                  const LinkChunkCallback&  on_chunk,
                                                  StrixLinkPool*            pool) {
    LinkHttpStreamResult res;
    const auto t0 = std::chrono::steady_clock::now();
    auto finish = [&]() -> LinkHttpStreamResult {
        res.latency_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return res;
    };

    std::string host = req.host;
    int         port = req.port;
    std::string base_path;
    if (host.empty()) {
        if (!parse_link_url(req.base_url, host, port, base_path)) {
            res.error = "invalid host/base_url: " + req.base_url;
            return finish();
        }
    }
    if (!psk.valid) {
        res.error = "invalid StrixLink PSK";
        return finish();
    }

    StrixLinkPool& active_pool = pool ? *pool : StrixLinkPool::global();
    const std::string http_wire = build_http_request_wire(req, host, port, base_path);
    const int hs_timeout = std::max(req.connect_timeout_ms, 5000);

    for (int attempt = 0; attempt < 2; ++attempt) {
        bool reused = false;
        std::string err;
        auto sess = active_pool.acquire(host, port, psk, req.compress,
                                        req.connect_timeout_ms, hs_timeout, reused, &err);
        if (!sess) {
            res.error = err;
            return finish();
        }

        res.stats = LinkWireStats{};
        res.stats.reused_session = reused;
        res.stats.handshake_ms   = reused ? 0.0 : sess->handshake_ms();
        res.stats.raw_bytes_sent = http_wire.size();

        if (!sess->send_frame(0, reinterpret_cast<const uint8_t*>(http_wire.data()),
                              http_wire.size(), std::max(req.read_timeout_ms, 10000),
                              &res.stats.wire_bytes_sent, &err)) {
            if (reused && attempt == 0) continue;
            res.error = "send failed: " + err;
            return finish();
        }

        uint8_t flags = 0;
        std::vector<uint8_t> payload;
        if (!sess->recv_frame(flags, payload, req.read_timeout_ms, &res.stats.wire_bytes_recv, &err)) {
            if (reused && attempt == 0) continue;
            res.error = "recv failed: " + err;
            return finish();
        }
        res.stats.raw_bytes_recv += payload.size();

        const std::string first_str(reinterpret_cast<const char*>(payload.data()), payload.size());
        const size_t hdr_end = first_str.find("\r\n\r\n");
        if (hdr_end == std::string::npos) {
            res.error = "malformed HTTP stream header frame";
            return finish();
        }

        ParsedHttpRespHeaders hdrs;
        if (!parse_http_resp_headers(first_str.substr(0, hdr_end), hdrs, err)) {
            res.error = err;
            return finish();
        }

        res.headers_received = true;
        res.status_code      = hdrs.status_code;
        res.content_type     = hdrs.content_type;

        if (on_headers && !on_headers(res.status_code, res.content_type, hdrs.is_sse)) {
            res.aborted_by_cb = true;
            return finish(); // Do not return session to pool if aborted mid-stream
        }

        if (hdr_end + 4 < first_str.size()) {
            const char* body_ptr = first_str.data() + hdr_end + 4;
            const size_t body_len = first_str.size() - (hdr_end + 4);
            if (on_chunk && !on_chunk(body_ptr, body_len)) {
                res.aborted_by_cb = true;
                return finish();
            }
        }

        if ((flags & kFlagStreamChunk) && !(flags & kFlagStreamEnd)) {
            while (true) {
                uint8_t cflags = 0;
                std::vector<uint8_t> cpay;
                if (!sess->recv_frame(cflags, cpay, req.read_timeout_ms, &res.stats.wire_bytes_recv, &err)) {
                    res.error = "stream chunk recv failed: " + err;
                    return finish();
                }
                res.stats.raw_bytes_recv += cpay.size();
                if (!cpay.empty() && on_chunk) {
                    if (!on_chunk(reinterpret_cast<const char*>(cpay.data()), cpay.size())) {
                        res.aborted_by_cb = true;
                        return finish();
                    }
                }
                if (cflags & kFlagStreamEnd) break;
            }
        }

        res.transport_ok = true;
        active_pool.release(host, port, psk, req.compress, std::move(sess));
        return finish();
    }

    return finish();
}

// ===========================================================================
// High-Level HTTP-over-StrixLink Server API
// ===========================================================================
std::string LinkServerRequest::header(const std::string& lower_name) const {
    const std::string target = to_lower_ascii(lower_name);
    for (const auto& [k, v] : headers) {
        if (to_lower_ascii(k) == target) return v;
    }
    return "";
}

LinkResponseWriter::LinkResponseWriter(StrixLinkSession& session, int write_timeout_ms)
    : session_(session), write_timeout_ms_(write_timeout_ms) {}

bool LinkResponseWriter::send_response(int                                                     status_code,
                                       const std::string&                                      content_type,
                                       const std::string&                                      body,
                                       const std::vector<std::pair<std::string, std::string>>& extra_headers) {
    if (completed_ || broken_) return false;
    std::ostringstream oss;
    oss << "HTTP/1.1 " << status_code << " " << http_reason_phrase(status_code) << "\r\n"
        << "Content-Type: " << (content_type.empty() ? "application/json" : content_type) << "\r\n"
        << "Content-Length: " << body.size() << "\r\n";
    for (const auto& [hk, hv] : extra_headers) {
        oss << hk << ": " << hv << "\r\n";
    }
    oss << "\r\n";
    std::string wire = oss.str();
    wire.append(body);
    return send_raw_buffered(reinterpret_cast<const uint8_t*>(wire.data()), wire.size());
}

bool LinkResponseWriter::begin_stream(int                                                     status_code,
                                      const std::string&                                      content_type,
                                      const std::vector<std::pair<std::string, std::string>>& extra_headers) {
    if (completed_ || broken_ || stream_started_) return false;
    std::ostringstream oss;
    oss << "HTTP/1.1 " << status_code << " " << http_reason_phrase(status_code) << "\r\n"
        << "Content-Type: " << (content_type.empty() ? "text/event-stream" : content_type) << "\r\n"
        << "Cache-Control: no-cache\r\n";
    for (const auto& [hk, hv] : extra_headers) {
        oss << hk << ": " << hv << "\r\n";
    }
    oss << "\r\n";
    const std::string hdr = oss.str();
    return send_raw_stream_headers(reinterpret_cast<const uint8_t*>(hdr.data()), hdr.size());
}

bool LinkResponseWriter::write_stream_chunk(const char* data, size_t len) {
    if (!stream_started_ || completed_ || broken_) return false;
    if (len == 0) return true;
    if (!session_.send_frame(kFlagStreamChunk, reinterpret_cast<const uint8_t*>(data), len,
                             write_timeout_ms_, nullptr, &last_err_)) {
        broken_ = true;
        return false;
    }
    return true;
}

bool LinkResponseWriter::end_stream() {
    if (!stream_started_ || completed_ || broken_) return false;
    if (!session_.send_frame(static_cast<uint8_t>(kFlagStreamChunk | kFlagStreamEnd),
                             nullptr, 0, write_timeout_ms_, nullptr, &last_err_)) {
        broken_ = true;
        return false;
    }
    completed_ = true;
    return true;
}

bool LinkResponseWriter::send_raw_buffered(const uint8_t* data, size_t len) {
    if (completed_ || broken_) return false;
    if (!session_.send_frame(kFlagStreamEnd, data, len, write_timeout_ms_, nullptr, &last_err_)) {
        broken_ = true;
        return false;
    }
    completed_ = true;
    return true;
}

bool LinkResponseWriter::send_raw_stream_headers(const uint8_t* hdr_data, size_t hdr_len) {
    if (completed_ || broken_ || stream_started_) return false;
    if (!session_.send_frame(kFlagStreamChunk, hdr_data, hdr_len, write_timeout_ms_, nullptr, &last_err_)) {
        broken_ = true;
        return false;
    }
    stream_started_ = true;
    return true;
}

bool strix_link_accept_and_serve_http(NativeSocket                 client_fd,
                                      const Psk&                   psk,
                                      const LinkHttpServerHandler& handler,
                                      bool                         compress,
                                      int                          handshake_timeout_ms,
                                      int                          idle_timeout_ms,
                                      std::string*                 out_err,
                                      const std::atomic<bool>*     stop_flag) {
    if (client_fd == kInvalidSocket) {
        if (out_err) *out_err = "invalid client socket";
        return false;
    }
    set_tcp_nodelay(client_fd);

    StrixLinkSession session;
    std::string err;
    if (!session.handshake_server(client_fd, psk, handshake_timeout_ms, compress, &err)) {
        close_native_socket(client_fd);
        if (out_err) *out_err = err;
        return false;
    }

    // Serve sequential keep-alive HTTP requests on this authenticated PQ session
    while (true) {
        if (stop_flag) {
            const auto idle_deadline = std::chrono::steady_clock::now() +
                                       std::chrono::milliseconds(std::max(1, idle_timeout_ms));
            while (true) {
                if (stop_flag->load(std::memory_order_relaxed)) {
                    return true;
                }
                const auto rem_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                    idle_deadline - std::chrono::steady_clock::now()).count();
                if (rem_ms <= 0) {
                    return true;
                }
                const int slice_ms = static_cast<int>(std::min<long long>(250, rem_ms));
                const int ready = session.wait_readable(slice_ms);
                if (ready > 0) {
                    break;
                }
                if (ready < 0) {
                    return true;
                }
            }
        }
        uint8_t flags = 0;
        std::vector<uint8_t> req_payload;
        if (!session.recv_frame(flags, req_payload, idle_timeout_ms, nullptr, &err)) {
            // Normal idle timeout or clean EOF ends the persistent loop cleanly
            if (err == "EOF" || err.find("timed out") != std::string::npos) {
                return true;
            }
            if (out_err) *out_err = err;
            return false;
        }

        LinkServerRequest req;
        if (!parse_http_server_request(req_payload.data(), req_payload.size(), req, err)) {
            LinkResponseWriter writer(session);
            writer.send_response(400, "application/json",
                                 "{\"error\":{\"message\":\"Malformed HTTP request over StrixLink\"}}");
            if (out_err) *out_err = err;
            return false;
        }

        LinkResponseWriter writer(session);
        const bool keep_alive = handler ? handler(req, writer) : false;
        if (writer.broken()) {
            if (out_err) *out_err = writer.last_error();
            return false;
        }
        if (!writer.completed()) {
            if (!writer.send_response(500, "application/json",
                                      "{\"error\":{\"message\":\"Handler did not send a response\"}}")) {
                return false;
            }
        }
        if (!keep_alive) {
            return true;
        }
    }
}

// ===========================================================================
// Localhost Upstream HTTP Forwarder (used by strix-link-proxy)
// ===========================================================================
bool forward_http_to_local_upstream(const std::string&       upstream_host,
                                    int                      upstream_port,
                                    const LinkServerRequest& req,
                                    LinkResponseWriter&      writer,
                                    int                      connect_timeout_ms,
                                    int                      read_timeout_ms,
                                    std::string*             out_err) {
    std::string err;
    NativeSocket ufd = connect_tcp_timeout(upstream_host, upstream_port, connect_timeout_ms, err);
    if (ufd == kInvalidSocket) {
        writer.send_response(502, "application/json",
                             "{\"error\":{\"message\":\"StrixLink proxy failed to connect to local upstream\"}}");
        if (out_err) *out_err = err;
        return false;
    }

    struct SockGuard {
        NativeSocket fd;
        ~SockGuard() { close_native_socket(fd); }
    } uguard{ufd};

    // Rebuild HTTP/1.1 request with Connection: close so upstream delineates cleanly
    std::ostringstream oss;
    oss << req.method << " " << req.raw_target << " HTTP/1.1\r\n"
        << "Host: " << upstream_host << ":" << upstream_port << "\r\n";
    bool has_cl = false;
    for (const auto& [hk, hv] : req.headers) {
        const std::string lk = to_lower_ascii(hk);
        if (lk == "host" || lk == "connection" || lk == "transfer-encoding") continue;
        if (lk == "content-length") has_cl = true;
        oss << hk << ": " << hv << "\r\n";
    }
    if (!has_cl && (!req.body.empty() || req.method == "POST" || req.method == "PUT")) {
        oss << "Content-Length: " << req.body.size() << "\r\n";
    }
    oss << "Connection: close\r\n\r\n";
    std::string wire = oss.str();
    wire.append(req.body);

    if (!send_all_timeout(ufd, reinterpret_cast<const uint8_t*>(wire.data()), wire.size(),
                          std::max(connect_timeout_ms, 10000), err)) {
        writer.send_response(502, "application/json",
                             "{\"error\":{\"message\":\"StrixLink proxy failed sending to upstream\"}}");
        if (out_err) *out_err = err;
        return false;
    }

    // Read response headers from upstream
    std::string buf;
    buf.reserve(4096);
    std::vector<uint8_t> tmp(16384);
    size_t hdr_end = std::string::npos;
    while (hdr_end == std::string::npos) {
        if (buf.size() > 262144) {
            writer.send_response(502, "application/json",
                                 "{\"error\":{\"message\":\"Upstream response headers too large\"}}");
            if (out_err) *out_err = "upstream headers too large";
            return false;
        }
        const int n = recv_some_timeout(ufd, tmp.data(), tmp.size(), read_timeout_ms, err);
        if (n <= 0) {
            writer.send_response(502, "application/json",
                                 "{\"error\":{\"message\":\"Upstream closed before response headers\"}}");
            if (out_err) *out_err = (n == 0) ? "upstream EOF" : err;
            return false;
        }
        buf.append(reinterpret_cast<const char*>(tmp.data()), static_cast<size_t>(n));
        hdr_end = buf.find("\r\n\r\n");
    }

    const std::string hdr_block = buf.substr(0, hdr_end);
    std::string body_rem = buf.substr(hdr_end + 4);

    ParsedHttpRespHeaders hdrs;
    if (!parse_http_resp_headers(hdr_block, hdrs, err)) {
        writer.send_response(502, "application/json",
                             "{\"error\":{\"message\":\"Invalid HTTP headers from upstream\"}}");
        if (out_err) *out_err = err;
        return false;
    }

    // Streaming mode (SSE or chunked transfer-encoding without known Content-Length)
    if (hdrs.is_sse || (hdrs.is_chunked && !hdrs.has_content_length)) {
        if (!writer.begin_stream(hdrs.status_code, hdrs.content_type)) {
            if (out_err) *out_err = writer.last_error();
            return false;
        }

        if (hdrs.is_chunked) {
            auto read_more = [&]() -> bool {
                const int n = recv_some_timeout(ufd, tmp.data(), tmp.size(), read_timeout_ms, err);
                if (n <= 0) {
                    if (n == 0) err = "unexpected EOF in upstream chunked stream";
                    return false;
                }
                body_rem.append(reinterpret_cast<const char*>(tmp.data()), static_cast<size_t>(n));
                return true;
            };

            while (true) {
                size_t crlf = body_rem.find("\r\n");
                while (crlf == std::string::npos) {
                    if (body_rem.size() > 65536 || !read_more()) {
                        if (out_err) *out_err = err;
                        return false;
                    }
                    crlf = body_rem.find("\r\n");
                }
                std::string sz_line = body_rem.substr(0, crlf);
                const size_t semi = sz_line.find(';');
                if (semi != std::string::npos) sz_line.resize(semi);
                sz_line = trim_ws(sz_line);
                char* endp = nullptr;
                const size_t chunk_sz = static_cast<size_t>(std::strtoull(sz_line.c_str(), &endp, 16));
                if (endp == sz_line.c_str()) {
                    if (out_err) *out_err = "invalid upstream hex chunk size";
                    return false;
                }
                body_rem.erase(0, crlf + 2);
                if (chunk_sz == 0) break;

                size_t rem = chunk_sz;
                while (rem > 0) {
                    if (body_rem.empty() && !read_more()) {
                        if (out_err) *out_err = err;
                        return false;
                    }
                    const size_t take = std::min(rem, body_rem.size());
                    if (!writer.write_stream_chunk(body_rem.data(), take)) {
                        if (out_err) *out_err = writer.last_error();
                        return false;
                    }
                    body_rem.erase(0, take);
                    rem -= take;
                }
                while (body_rem.size() < 2) {
                    if (!read_more()) {
                        if (out_err) *out_err = err;
                        return false;
                    }
                }
                if (body_rem[0] == '\r' && body_rem[1] == '\n') body_rem.erase(0, 2);
            }
        } else {
            if (!body_rem.empty()) {
                if (!writer.write_stream_chunk(body_rem.data(), body_rem.size())) {
                    if (out_err) *out_err = writer.last_error();
                    return false;
                }
            }
            while (true) {
                const int n = recv_some_timeout(ufd, tmp.data(), tmp.size(), read_timeout_ms, err);
                if (n < 0) {
                    if (out_err) *out_err = err;
                    return false;
                }
                if (n == 0) break;
                if (!writer.write_stream_chunk(reinterpret_cast<const char*>(tmp.data()), static_cast<size_t>(n))) {
                    if (out_err) *out_err = writer.last_error();
                    return false;
                }
            }
        }

        if (!writer.end_stream()) {
            if (out_err) *out_err = writer.last_error();
            return false;
        }
        return true;
    }

    // Buffered response: read exact Content-Length or until EOF
    if (hdrs.status_code == 204 || hdrs.status_code == 304 || req.method == "HEAD") {
        body_rem.clear();
    } else if (hdrs.has_content_length) {
        while (body_rem.size() < hdrs.content_length) {
            const int n = recv_some_timeout(ufd, tmp.data(), tmp.size(), read_timeout_ms, err);
            if (n <= 0) break;
            body_rem.append(reinterpret_cast<const char*>(tmp.data()), static_cast<size_t>(n));
        }
        if (body_rem.size() > hdrs.content_length) body_rem.resize(hdrs.content_length);
    } else {
        while (true) {
            const int n = recv_some_timeout(ufd, tmp.data(), tmp.size(), read_timeout_ms, err);
            if (n <= 0) break;
            body_rem.append(reinterpret_cast<const char*>(tmp.data()), static_cast<size_t>(n));
        }
    }

    if (!writer.send_response(hdrs.status_code, hdrs.content_type, body_rem)) {
        if (out_err) *out_err = writer.last_error();
        return false;
    }
    return true;
}

} // namespace strix::link
