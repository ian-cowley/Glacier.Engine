#include "strix/horizon_kv.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <queue>
#include <thread>
#include <utility>

#if defined(_WIN32)
#  ifndef NOMINMAX
#    define NOMINMAX
#  endif
#  ifndef WIN32_LEAN_AND_MEAN
#    define WIN32_LEAN_AND_MEAN
#  endif
#  include <malloc.h>
#  include <windows.h>
#else
#  include <cerrno>
#  include <fcntl.h>
#  include <sys/mman.h>
#  include <sys/stat.h>
#  include <unistd.h>
#  if defined(__linux__) && defined(STRIX_HAS_IO_URING)
#    include <liburing.h>
#  endif
#endif

#if defined(__AVX512F__) || defined(__AVX2__) || defined(_M_AMD64) || defined(_M_X64)
#  include <immintrin.h>
#endif

#if defined(__ARM_NEON) || defined(__aarch64__)
#  include <arm_neon.h>
#endif

namespace strix::horizon {

namespace fs = std::filesystem;

namespace {

constexpr double   kPi             = 3.14159265358979323846;
constexpr uint64_t kDotNetEpochOff = 621355968000000000ull; // 100-ns ticks between 0001-01-01 and 1970-01-01

// ----------------------------------------------------------------------------
// Little-endian wire helpers
// ----------------------------------------------------------------------------
inline uint16_t read_u16_le(const uint8_t* p) noexcept {
    return static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8u);
}

inline uint32_t read_u32_le(const uint8_t* p) noexcept {
    return static_cast<uint32_t>(p[0])
         | (static_cast<uint32_t>(p[1]) << 8u)
         | (static_cast<uint32_t>(p[2]) << 16u)
         | (static_cast<uint32_t>(p[3]) << 24u);
}

inline uint64_t read_u64_le(const uint8_t* p) noexcept {
    return static_cast<uint64_t>(read_u32_le(p))
         | (static_cast<uint64_t>(read_u32_le(p + 4)) << 32u);
}

inline void write_u16_le(uint8_t* p, uint16_t v) noexcept {
    p[0] = static_cast<uint8_t>(v & 0xFFu);
    p[1] = static_cast<uint8_t>((v >> 8u) & 0xFFu);
}

inline void write_u32_le(uint8_t* p, uint32_t v) noexcept {
    p[0] = static_cast<uint8_t>(v & 0xFFu);
    p[1] = static_cast<uint8_t>((v >> 8u) & 0xFFu);
    p[2] = static_cast<uint8_t>((v >> 16u) & 0xFFu);
    p[3] = static_cast<uint8_t>((v >> 24u) & 0xFFu);
}

inline void write_u64_le(uint8_t* p, uint64_t v) noexcept {
    write_u32_le(p, static_cast<uint32_t>(v & 0xFFFFFFFFull));
    write_u32_le(p + 4, static_cast<uint32_t>((v >> 32u) & 0xFFFFFFFFull));
}

inline bool mul_u64_checked(uint64_t a, uint64_t b, uint64_t* out) noexcept {
    if (a != 0ull && b > (std::numeric_limits<uint64_t>::max() / a)) return false;
    *out = a * b;
    return true;
}

inline bool add_u64_checked(uint64_t a, uint64_t b, uint64_t* out) noexcept {
    if (b > (std::numeric_limits<uint64_t>::max() - a)) return false;
    *out = a + b;
    return true;
}

std::string hex_prefix16(const std::array<uint8_t, 32>& hash) {
    static constexpr char kHex[] = "0123456789abcdef";
    std::string s;
    s.reserve(16);
    for (int i = 0; i < 8; ++i) {
        s.push_back(kHex[(hash[i] >> 4u) & 0xFu]);
        s.push_back(kHex[hash[i] & 0xFu]);
    }
    return s;
}

std::string sanitize_session_id(const std::string& sid) {
    std::string out;
    out.reserve(sid.size());
    for (unsigned char c : sid) {
        if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
            (c >= '0' && c <= '9') || c == '-' || c == '_') {
            out.push_back(static_cast<char>(c));
        } else {
            out.push_back('_');
        }
    }
    if (out.empty()) out = "default";
    return out;
}

// ----------------------------------------------------------------------------
// Self-contained FIPS 180-4 SHA-256 (zero external library dependency)
// ----------------------------------------------------------------------------
class Sha256Hasher {
public:
    Sha256Hasher() noexcept { reset(); }

    void reset() noexcept {
        state_[0] = 0x6a09e667u; state_[1] = 0xbb67ae85u;
        state_[2] = 0x3c6ef372u; state_[3] = 0xa54ff53au;
        state_[4] = 0x510e527fu; state_[5] = 0x9b05688cu;
        state_[6] = 0x1f83d9abu; state_[7] = 0x5be0cd19u;
        bit_len_ = 0ull;
        buf_len_ = 0u;
    }

    void update(const uint8_t* data, size_t len) noexcept {
        if (!data || len == 0u) return;
        size_t i = 0u;
        if (buf_len_ > 0u) {
            while (i < len && buf_len_ < 64u) {
                buf_[buf_len_++] = data[i++];
            }
            if (buf_len_ == 64u) {
                transform(buf_);
                bit_len_ += 512ull;
                buf_len_ = 0u;
            }
        }
        while (i + 64u <= len) {
            transform(data + i);
            bit_len_ += 512ull;
            i += 64u;
        }
        while (i < len) {
            buf_[buf_len_++] = data[i++];
        }
    }

    std::array<uint8_t, 32> finalize() noexcept {
        const uint64_t total_bits = bit_len_ + static_cast<uint64_t>(buf_len_) * 8ull;
        buf_[buf_len_++] = 0x80u;
        if (buf_len_ > 56u) {
            while (buf_len_ < 64u) buf_[buf_len_++] = 0u;
            transform(buf_);
            buf_len_ = 0u;
        }
        while (buf_len_ < 56u) buf_[buf_len_++] = 0u;
        for (int i = 7; i >= 0; --i) {
            buf_[56 + (7 - i)] = static_cast<uint8_t>((total_bits >> (i * 8)) & 0xFFu);
        }
        transform(buf_);

        std::array<uint8_t, 32> digest{};
        for (int i = 0; i < 8; ++i) {
            digest[i * 4 + 0] = static_cast<uint8_t>((state_[i] >> 24u) & 0xFFu);
            digest[i * 4 + 1] = static_cast<uint8_t>((state_[i] >> 16u) & 0xFFu);
            digest[i * 4 + 2] = static_cast<uint8_t>((state_[i] >> 8u) & 0xFFu);
            digest[i * 4 + 3] = static_cast<uint8_t>(state_[i] & 0xFFu);
        }
        return digest;
    }

private:
    static inline uint32_t rotr(uint32_t x, uint32_t n) noexcept {
        return (x >> n) | (x << (32u - n));
    }

    void transform(const uint8_t block[64]) noexcept {
        static constexpr uint32_t kK[64] = {
            0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
            0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
            0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
            0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
            0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
            0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
            0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
            0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
        };

        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            w[i] = (static_cast<uint32_t>(block[i * 4 + 0]) << 24u)
                 | (static_cast<uint32_t>(block[i * 4 + 1]) << 16u)
                 | (static_cast<uint32_t>(block[i * 4 + 2]) << 8u)
                 |  static_cast<uint32_t>(block[i * 4 + 3]);
        }
        for (int i = 16; i < 64; ++i) {
            const uint32_t s0 = rotr(w[i - 15], 7u) ^ rotr(w[i - 15], 18u) ^ (w[i - 15] >> 3u);
            const uint32_t s1 = rotr(w[i - 2], 17u) ^ rotr(w[i - 2], 19u) ^ (w[i - 2] >> 10u);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }

        uint32_t a = state_[0], b = state_[1], c = state_[2], d = state_[3];
        uint32_t e = state_[4], f = state_[5], g = state_[6], h = state_[7];
        for (int i = 0; i < 64; ++i) {
            const uint32_t S1    = rotr(e, 6u) ^ rotr(e, 11u) ^ rotr(e, 25u);
            const uint32_t ch    = (e & f) ^ ((~e) & g);
            const uint32_t temp1 = h + S1 + ch + kK[i] + w[i];
            const uint32_t S0    = rotr(a, 2u) ^ rotr(a, 13u) ^ rotr(a, 22u);
            const uint32_t maj   = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t temp2 = S0 + maj;

            h = g; g = f; f = e; e = d + temp1;
            d = c; c = b; b = a; a = temp1 + temp2;
        }
        state_[0] += a; state_[1] += b; state_[2] += c; state_[3] += d;
        state_[4] += e; state_[5] += f; state_[6] += g; state_[7] += h;
    }

    uint32_t state_[8]{};
    uint64_t bit_len_ = 0ull;
    uint8_t  buf_[64]{};
    size_t   buf_len_ = 0u;
};

void sha_append_i32_le(Sha256Hasher& h, int32_t v) noexcept {
    uint8_t b[4];
    write_u32_le(b, static_cast<uint32_t>(v));
    h.update(b, 4u);
}

void sha_append_utf8_len(Sha256Hasher& h, const std::string& s) noexcept {
    sha_append_i32_le(h, static_cast<int32_t>(s.size()));
    if (!s.empty()) {
        h.update(reinterpret_cast<const uint8_t*>(s.data()), s.size());
    }
}

#if defined(_WIN32)
std::wstring utf8_to_wide(const std::string& s) {
    if (s.empty()) return {};
    const int n = MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), nullptr, 0);
    if (n <= 0) return {};
    std::wstring w(static_cast<size_t>(n), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), w.data(), n);
    return w;
}
#endif

// ----------------------------------------------------------------------------
// Exact TurboQuant 3-Bit Codec Constants (mirrors turboquant_lean_attn.metal)
// ----------------------------------------------------------------------------
constexpr float kBeta2_64[4]  = { -1.500566f, -0.452414f,  0.452414f,  1.500566f };
constexpr float kBeta2_128[4] = { -1.505941f, -0.452821f,  0.452821f,  1.505941f };
constexpr float kBeta2_256[4] = { -1.508273f, -0.452846f,  0.452846f,  1.508273f };
constexpr float kBeta2_512[4] = { -1.510008f, -0.453135f,  0.453135f,  1.510008f };

constexpr float kBeta3_64[8]  = { -2.113078f, -1.331041f, -0.751995f, -0.244316f,  0.244316f,  0.751995f,  1.331041f,  2.113078f };
constexpr float kBeta3_128[8] = { -2.134700f, -1.340248f, -0.756223f, -0.245515f,  0.245515f,  0.756223f,  1.340248f,  2.134700f };
constexpr float kBeta3_256[8] = { -2.145686f, -1.344144f, -0.757731f, -0.246021f,  0.246021f,  0.757731f,  1.344144f,  2.145686f };
constexpr float kBeta3_512[8] = { -2.152806f, -1.347982f, -0.760219f, -0.247019f,  0.247019f,  0.760219f,  1.347982f,  2.152806f };

constexpr uint32_t kSeedPi  = 0x51A7F3C1u;
constexpr uint32_t kSeedQjl = 0xD4B9E287u;

inline float tq_rademacher(uint32_t idx, uint32_t seed) noexcept {
    uint32_t x = (idx + 1u) * 0x9E3779B9u ^ seed;
    x ^= x >> 16u;
    x *= 0x85EBCA6Bu;
    x ^= x >> 13u;
    x *= 0xC2B2AE35u;
    x ^= x >> 16u;
    return (x & 1u) ? -1.0f : 1.0f;
}

inline float tq_beta2_centroid(uint32_t hd, uint32_t idx, float inv_sqrt_d) noexcept {
    const float c = (hd <= 64u)  ? kBeta2_64[idx]
                  : (hd <= 128u) ? kBeta2_128[idx]
                  : (hd <= 256u) ? kBeta2_256[idx]
                                 : kBeta2_512[idx];
    return c * inv_sqrt_d;
}

inline float tq_beta3_centroid(uint32_t hd, uint32_t idx, float inv_sqrt_d) noexcept {
    const float c = (hd <= 64u)  ? kBeta3_64[idx]
                  : (hd <= 128u) ? kBeta3_128[idx]
                  : (hd <= 256u) ? kBeta3_256[idx]
                                 : kBeta3_512[idx];
    return c * inv_sqrt_d;
}

inline uint32_t tq_quant2(float y_scaled, uint32_t hd) noexcept {
    const float t_pos = (hd <= 64u)  ? 0.976490f
                      : (hd <= 128u) ? 0.979381f
                      : (hd <= 256u) ? 0.980560f
                                     : 0.981572f;
    if (y_scaled < 0.0f) return (y_scaled < -t_pos) ? 0u : 1u;
    return (y_scaled >= t_pos) ? 3u : 2u;
}

inline uint32_t tq_quant3(float y_scaled, uint32_t hd) noexcept {
    const float b0 = (hd <= 64u) ? 1.722060f : (hd <= 128u) ? 1.737474f : (hd <= 256u) ? 1.744915f : 1.750394f;
    const float b1 = (hd <= 64u) ? 1.041518f : (hd <= 128u) ? 1.048236f : (hd <= 256u) ? 1.050938f : 1.054101f;
    const float b2 = (hd <= 64u) ? 0.498156f : (hd <= 128u) ? 0.500869f : (hd <= 256u) ? 0.501876f : 0.503619f;
    const float a  = std::fabs(y_scaled);
    const uint32_t mag = (a < b2) ? 0u : ((a < b1) ? 1u : ((a < b0) ? 2u : 3u));
    return (y_scaled < 0.0f) ? (3u - mag) : (4u + mag);
}

inline void fwht_normalized_cpu(float* buf, uint32_t hd) noexcept {
    for (uint32_t step = 1u; step < hd; step <<= 1u) {
        const uint32_t stride = step << 1u;
        for (uint32_t base = 0u; base < hd; base += stride) {
            for (uint32_t off = 0u; off < step; ++off) {
                const float a = buf[base + off];
                const float b = buf[base + off + step];
                buf[base + off]        = a + b;
                buf[base + off + step] = a - b;
            }
        }
    }
    const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(hd));
    for (uint32_t i = 0u; i < hd; ++i) buf[i] *= inv_sqrt_d;
}

inline float lean_apply_softcap_cpu(float s, float softcap) noexcept {
    if (softcap <= 0.0f) return s;
    const float r = s / softcap;
    if (r > 15.0f) return softcap;
    if (r < -15.0f) return -softcap;
    return softcap * std::tanh(r);
}

inline uint32_t pack_half2(float x, float y) noexcept {
    return static_cast<uint32_t>(f32_to_fp16(x)) | (static_cast<uint32_t>(f32_to_fp16(y)) << 16u);
}

inline void unpack_half2(uint32_t w, float* x, float* y) noexcept {
    *x = fp16_to_f32(static_cast<uint16_t>(w & 0xFFFFu));
    *y = fp16_to_f32(static_cast<uint16_t>((w >> 16u) & 0xFFFFu));
}

} // namespace

// ============================================================================
// Core Primitives Implementation
// ============================================================================

uint64_t compute_crc64_ecma(const uint8_t* data, size_t len, uint64_t seed) noexcept {
    static const std::array<uint64_t, 256> kTable = []() {
        constexpr uint64_t kPoly = 0xC96C5795D7870F42ull; // CRC-64-ECMA-182 reflected
        std::array<uint64_t, 256> tbl{};
        for (uint64_t i = 0ull; i < 256ull; ++i) {
            uint64_t c = i;
            for (int b = 0; b < 8; ++b) {
                c = (c & 1ull) ? ((c >> 1u) ^ kPoly) : (c >> 1u);
            }
            tbl[static_cast<size_t>(i)] = c;
        }
        return tbl;
    }();

    uint64_t crc = seed ^ ~0ull;
    if (data) {
        for (size_t i = 0u; i < len; ++i) {
            crc = kTable[static_cast<uint8_t>((crc ^ data[i]) & 0xFFu)] ^ (crc >> 8u);
        }
    }
    return crc ^ ~0ull;
}

std::array<uint8_t, 32> compute_sha256(const uint8_t* data, size_t len) noexcept {
    Sha256Hasher h;
    h.update(data, len);
    return h.finalize();
}

std::array<uint8_t, 32> compute_compat_hash_from_descriptor(
    const std::string& model_id,
    const std::string& architecture,
    const std::string& quant_profile,
    int32_t kv_precision_id,
    int32_t max_seq_len,
    const std::string& backend_tag) {
    Sha256Hasher h;
    sha_append_utf8_len(h, "GLACIER_CKPT_COMPAT_DESC_V1");
    sha_append_utf8_len(h, model_id);
    sha_append_utf8_len(h, architecture);
    sha_append_utf8_len(h, quant_profile);
    sha_append_i32_le(h, kv_precision_id);
    sha_append_i32_le(h, max_seq_len);
    sha_append_utf8_len(h, backend_tag);
    return h.finalize();
}

uint64_t current_utc_ticks() noexcept {
    const auto now = std::chrono::system_clock::now();
    const auto ns  = std::chrono::duration_cast<std::chrono::nanoseconds>(now.time_since_epoch()).count();
    if (ns < 0) return kDotNetEpochOff;
    return kDotNetEpochOff + static_cast<uint64_t>(ns / 100);
}

float fp16_to_f32(uint16_t h) noexcept {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16u;
    const uint32_t exp  = (h >> 10u) & 0x1Fu;
    const uint32_t mant = h & 0x03FFu;
    uint32_t bits = 0u;
    if (exp == 0u) {
        if (mant == 0u) {
            bits = sign;
        } else {
            uint32_t m = mant;
            int32_t  e = -14;
            while ((m & 0x0400u) == 0u) {
                m <<= 1u;
                --e;
            }
            m &= 0x03FFu;
            bits = sign | (static_cast<uint32_t>(e + 127) << 23u) | (m << 13u);
        }
    } else if (exp == 31u) {
        bits = sign | 0x7F800000u | (mant << 13u);
    } else {
        bits = sign | ((exp + 112u) << 23u) | (mant << 13u);
    }
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

uint16_t f32_to_fp16(float f) noexcept {
    uint32_t bits = 0u;
    std::memcpy(&bits, &f, sizeof(bits));
    const uint16_t sign = static_cast<uint16_t>((bits >> 16u) & 0x8000u);
    const int32_t  exp  = static_cast<int32_t>((bits >> 23u) & 0xFFu) - 127;
    const uint32_t mant = bits & 0x007FFFFFu;

    if (exp == 128) {
        return static_cast<uint16_t>(sign | 0x7C00u | (mant ? 0x0200u : 0x0000u));
    }
    if (exp > 15) {
        return static_cast<uint16_t>(sign | 0x7BFFu);
    }
    if (exp < -14) {
        if (exp < -24) return sign;
        const uint32_t full_m  = mant | 0x00800000u;
        const uint32_t shift   = static_cast<uint32_t>(-14 - exp + 13);
        const uint32_t rounded = (full_m + (1u << (shift - 1u))) >> shift;
        return static_cast<uint16_t>(sign | (rounded & 0x03FFu));
    }
    const uint32_t h_exp     = static_cast<uint32_t>(exp + 15);
    const uint32_t half_lsb  = (mant >> 13u) & 1u;
    const uint32_t rounded_m = mant + 0x00000FFFu + half_lsb;
    if (rounded_m & 0x00800000u) {
        if (h_exp + 1u >= 31u) return static_cast<uint16_t>(sign | 0x7BFFu);
        return static_cast<uint16_t>(sign | ((h_exp + 1u) << 10u));
    }
    return static_cast<uint16_t>(sign | (h_exp << 10u) | (rounded_m >> 13u));
}

uint16_t f32_to_fp16_floor(float f) noexcept {
    if (!std::isfinite(f)) return f32_to_fp16(f);
    uint16_t h = f32_to_fp16(f);
    if (fp16_to_f32(h) > f) {
        if ((h & 0x8000u) == 0u) {
            // Positive or +0: step down towards -inf
            if ((h & 0x7FFFu) == 0u) h = 0x8001u;
            else h = static_cast<uint16_t>(h - 1u);
        } else {
            // Negative: larger magnitude is more negative
            if ((h & 0x7FFFu) < 0x7BFFu) h = static_cast<uint16_t>(h + 1u);
        }
    }
    return h;
}

uint16_t f32_to_fp16_ceil(float f) noexcept {
    if (!std::isfinite(f)) return f32_to_fp16(f);
    uint16_t h = f32_to_fp16(f);
    if (fp16_to_f32(h) < f) {
        if ((h & 0x8000u) == 0u) {
            // Positive: larger magnitude is more positive
            if ((h & 0x7FFFu) < 0x7BFFu) h = static_cast<uint16_t>(h + 1u);
        } else {
            // Negative or -0: step up towards +inf
            if ((h & 0x7FFFu) == 0u) h = 0x0001u;
            else if ((h & 0x7FFFu) == 1u) h = 0x0000u;
            else h = static_cast<uint16_t>(h - 1u);
        }
    }
    return h;
}

// ----------------------------------------------------------------------------
// AlignedBuffer
// ----------------------------------------------------------------------------
AlignedBuffer::AlignedBuffer(size_t bytes, size_t alignment) {
    allocate(bytes, alignment);
}

AlignedBuffer::~AlignedBuffer() {
    reset();
}

AlignedBuffer::AlignedBuffer(AlignedBuffer&& other) noexcept
    : ptr_(other.ptr_), size_(other.size_), alignment_(other.alignment_) {
    other.ptr_  = nullptr;
    other.size_ = 0u;
}

AlignedBuffer& AlignedBuffer::operator=(AlignedBuffer&& other) noexcept {
    if (this != &other) {
        reset();
        ptr_        = other.ptr_;
        size_       = other.size_;
        alignment_  = other.alignment_;
        other.ptr_  = nullptr;
        other.size_ = 0u;
    }
    return *this;
}

bool AlignedBuffer::allocate(size_t bytes, size_t alignment) {
    reset();
    if (bytes == 0u) return true;
    const size_t align = std::max<size_t>(alignment, sizeof(void*));
#if defined(_WIN32)
    void* p = _aligned_malloc(bytes, align);
    if (!p) return false;
#else
    void* p = nullptr;
    if (posix_memalign(&p, align, bytes) != 0 || !p) return false;
#endif
    ptr_       = static_cast<uint8_t*>(p);
    size_      = bytes;
    alignment_ = align;
    return true;
}

void AlignedBuffer::reset() noexcept {
    if (ptr_) {
#if defined(_WIN32)
        _aligned_free(ptr_);
#else
        std::free(ptr_);
#endif
        ptr_  = nullptr;
        size_ = 0u;
    }
}

// ============================================================================
// Phase 0: Resident Tracker & GLCKV2 Store
// ============================================================================

HorizonResidentTracker::HorizonResidentTracker(HorizonResidentConfig cfg) noexcept
    : cfg_(cfg), total_tokens_(0u), next_evict_block_(first_cold_block_index()) {}

uint32_t HorizonResidentTracker::sink_count() const noexcept {
    return std::min(cfg_.sink_tokens, total_tokens_);
}

uint32_t HorizonResidentTracker::recent_start_pos() const noexcept {
    const uint32_t s = sink_count();
    if (total_tokens_ <= cfg_.recent_window_tokens) return s;
    return std::max(s, total_tokens_ - cfg_.recent_window_tokens);
}

uint32_t HorizonResidentTracker::recent_count() const noexcept {
    return total_tokens_ - recent_start_pos();
}

uint32_t HorizonResidentTracker::first_cold_block_index() const noexcept {
    // Include block (sink_tokens / 64) so non-64-aligned sink prefixes (e.g. 4..8 tokens)
    // never orphan tokens [sink_tokens..63]; overlap with [0..sink_tokens) is clamped on scan.
    return cfg_.sink_tokens / kHorizonBlockTokens;
}

uint32_t HorizonResidentTracker::evictable_cold_block_end() const noexcept {
    const uint32_t s      = sink_count();
    const uint32_t rstart = recent_start_pos();
    const uint32_t first  = first_cold_block_index();
    if (rstart <= s) return first;
    // Include ceil(rstart / 64) once complete (all 64 tokens arrived) so non-64-aligned
    // [floor(rstart/64)*64 .. rstart) tail tokens are never orphaned.
    const uint32_t needed_end      = (rstart + kHorizonBlockTokens - 1u) / kHorizonBlockTokens;
    const uint32_t completed_end   = total_tokens_ / kHorizonBlockTokens;
    const uint32_t evictable_end   = std::min(needed_end, completed_end);
    return std::max(evictable_end, first);
}

void HorizonResidentTracker::cold_block_active_range(uint32_t block_index,
                                                     uint32_t block_token_count,
                                                     uint32_t* out_local_start,
                                                     uint32_t* out_local_end) const noexcept {
    const uint32_t blk_start = block_index * kHorizonBlockTokens;
    const uint32_t s         = sink_count();
    const uint32_t rstart    = recent_start_pos();
    uint32_t lo = (s > blk_start) ? std::min(block_token_count, s - blk_start) : 0u;
    uint32_t hi = (rstart > blk_start) ? std::min(block_token_count, rstart - blk_start) : 0u;
    if (hi < lo) hi = lo;
    if (out_local_start) *out_local_start = lo;
    if (out_local_end) *out_local_end = hi;
}

void HorizonResidentTracker::advance(uint32_t delta_tokens, std::vector<uint32_t>* out_new_cold_blocks) {
    total_tokens_ += delta_tokens;
    const uint32_t end_blk = evictable_cold_block_end();
    if (next_evict_block_ < first_cold_block_index()) {
        next_evict_block_ = first_cold_block_index();
    }
    while (next_evict_block_ < end_blk) {
        if (out_new_cold_blocks) out_new_cold_blocks->push_back(next_evict_block_);
        ++next_evict_block_;
    }
}

void HorizonResidentTracker::restore_total_tokens(uint32_t total_tokens) noexcept {
    total_tokens_     = total_tokens;
    next_evict_block_ = evictable_cold_block_end();
}

uint64_t HorizonResidentTracker::estimate_active_vram_bytes(uint32_t n_global_layers,
                                                            uint32_t n_kv_heads,
                                                            uint32_t head_dim,
                                                            uint32_t n_swa_layers,
                                                            uint32_t swa_window,
                                                            uint32_t swa_kv_heads,
                                                            uint32_t swa_head_dim) const noexcept {
    const uint64_t g_slot = tq3_slot_bytes(head_dim);
    const uint64_t active_tokens = static_cast<uint64_t>(cfg_.sink_tokens)
                                 + static_cast<uint64_t>(cfg_.recent_window_tokens)
                                 + static_cast<uint64_t>(cfg_.top_k_cold_blocks) * kHorizonBlockTokens;
    // Both K and V are stored in packed 3-bit TQ3 (2 * slot_bytes per token per KV head).
    const uint64_t global_bytes = static_cast<uint64_t>(n_global_layers)
                                * static_cast<uint64_t>(n_kv_heads)
                                * active_tokens
                                * (2ull * g_slot);
    uint64_t swa_bytes = 0ull;
    if (n_swa_layers > 0u && swa_window > 0u && swa_kv_heads > 0u) {
        const uint64_t s_slot = tq3_slot_bytes(swa_head_dim);
        swa_bytes = static_cast<uint64_t>(n_swa_layers)
                  * static_cast<uint64_t>(swa_kv_heads)
                  * static_cast<uint64_t>(swa_window)
                  * (2ull * s_slot);
    }
    return global_bytes + swa_bytes;
}

const char* glckv2_status_string(Glckv2Status st) noexcept {
    switch (st) {
        case Glckv2Status::Ok:                     return "Ok";
        case Glckv2Status::AlreadyExistsImmutable: return "AlreadyExistsImmutable";
        case Glckv2Status::SkippedSwaLayer:        return "SkippedSwaLayer";
        case Glckv2Status::NotFound:               return "NotFound";
        case Glckv2Status::InvalidArgument:        return "InvalidArgument";
        case Glckv2Status::FormatError:            return "FormatError";
        case Glckv2Status::CompatHashMismatch:     return "CompatHashMismatch";
        case Glckv2Status::CrcMismatch:            return "CrcMismatch";
        case Glckv2Status::IoError:                return "IoError";
        default:                                   return "Unknown";
    }
}

Glckv2Status serialize_glckv2_page(uint32_t layer_index,
                                   uint32_t block_index,
                                   uint32_t token_count,
                                   uint32_t n_kv_heads,
                                   uint32_t head_dim,
                                   uint32_t flags,
                                   const std::array<uint8_t, 32>& compat_hash,
                                   const uint8_t* k_payload,
                                   size_t k_bytes,
                                   const uint8_t* v_payload,
                                   size_t v_bytes,
                                   const uint16_t* k_min_fp16,
                                   const uint16_t* k_max_fp16,
                                   AlignedBuffer* out_aligned,
                                   Glckv2Header* out_header,
                                   uint64_t* out_crc64) {
    if (!out_aligned || !k_payload || !v_payload) return Glckv2Status::InvalidArgument;
    if (token_count == 0u || token_count > kHorizonBlockTokens) return Glckv2Status::InvalidArgument;
    if (n_kv_heads == 0u || !is_valid_tq3_head_dim(head_dim)) return Glckv2Status::InvalidArgument;

    const uint32_t slot_b = tq3_slot_bytes(head_dim);
    uint64_t expected_kv = 0ull;
    if (!mul_u64_checked(static_cast<uint64_t>(token_count) * n_kv_heads, slot_b, &expected_kv)) {
        return Glckv2Status::InvalidArgument;
    }
    if (k_bytes != expected_kv || v_bytes != expected_kv) {
        return Glckv2Status::InvalidArgument;
    }

    const bool has_bounds = (k_min_fp16 != nullptr && k_max_fp16 != nullptr);
    if ((k_min_fp16 != nullptr) != (k_max_fp16 != nullptr)) {
        return Glckv2Status::InvalidArgument;
    }
    if (has_bounds) {
        flags |= kGlckv2FlagHasPreRopeBounds;
    } else {
        flags &= ~kGlckv2FlagHasPreRopeBounds;
    }

    const uint64_t bounds_elems = static_cast<uint64_t>(n_kv_heads) * static_cast<uint64_t>(head_dim);
    const uint64_t bounds_bytes = has_bounds ? (2ull * bounds_elems * sizeof(uint16_t)) : 0ull;

    uint64_t unpadded = 0ull;
    if (!add_u64_checked(kGlckv2HeaderBytes, expected_kv, &unpadded) ||
        !add_u64_checked(unpadded, expected_kv, &unpadded) ||
        !add_u64_checked(unpadded, bounds_bytes, &unpadded)) {
        return Glckv2Status::InvalidArgument;
    }

    uint64_t with_trailer = 0ull;
    if (!add_u64_checked(unpadded, kGlckv2TrailerBytes, &with_trailer)) {
        return Glckv2Status::InvalidArgument;
    }
    const uint64_t aligned_bytes = align_up_u64(with_trailer, kGlckv2AlignBytes);

    if (!out_aligned->allocate(static_cast<size_t>(aligned_bytes), kGlckv2AlignBytes)) {
        return Glckv2Status::IoError;
    }
    uint8_t* dst = out_aligned->data();
    std::memset(dst, 0, static_cast<size_t>(aligned_bytes));

    Glckv2Header hdr{};
    std::memcpy(hdr.magic, kGlckv2Magic, 8u);
    hdr.version                = kGlckv2Version;
    hdr.header_bytes           = kGlckv2HeaderBytes;
    hdr.flags                  = flags;
    hdr.layer_index            = layer_index;
    std::memcpy(hdr.compat_hash, compat_hash.data(), 32u);
    hdr.block_index            = block_index;
    hdr.token_count            = token_count;
    hdr.n_kv_heads             = n_kv_heads;
    hdr.head_dim               = head_dim;
    hdr.slot_bytes             = slot_b;
    hdr.reserved0              = 0u;
    hdr.k_payload_bytes        = expected_kv;
    hdr.v_payload_bytes        = expected_kv;
    hdr.bounds_bytes           = bounds_bytes;
    hdr.unpadded_content_bytes = unpadded;
    hdr.aligned_file_bytes     = aligned_bytes;
    hdr.created_utc_ticks      = current_utc_ticks();

    // Serialize header explicitly in LE wire order (matches Glckv2Header offsets 1:1)
    std::memcpy(dst + 0, hdr.magic, 8u);
    write_u32_le(dst + 8,   hdr.version);
    write_u32_le(dst + 12,  hdr.header_bytes);
    write_u32_le(dst + 16,  hdr.flags);
    write_u32_le(dst + 20,  hdr.layer_index);
    std::memcpy(dst + 24,   hdr.compat_hash, 32u);
    write_u32_le(dst + 56,  hdr.block_index);
    write_u32_le(dst + 60,  hdr.token_count);
    write_u32_le(dst + 64,  hdr.n_kv_heads);
    write_u32_le(dst + 68,  hdr.head_dim);
    write_u32_le(dst + 72,  hdr.slot_bytes);
    write_u32_le(dst + 76,  hdr.reserved0);
    write_u64_le(dst + 80,  hdr.k_payload_bytes);
    write_u64_le(dst + 88,  hdr.v_payload_bytes);
    write_u64_le(dst + 96,  hdr.bounds_bytes);
    write_u64_le(dst + 104, hdr.unpadded_content_bytes);
    write_u64_le(dst + 112, hdr.aligned_file_bytes);
    write_u64_le(dst + 120, hdr.created_utc_ticks);

    size_t off = kGlckv2HeaderBytes;
    std::memcpy(dst + off, k_payload, k_bytes);
    off += k_bytes;
    std::memcpy(dst + off, v_payload, v_bytes);
    off += v_bytes;

    if (has_bounds) {
        const size_t half_b = static_cast<size_t>(bounds_elems);
        for (size_t i = 0u; i < half_b; ++i) {
            write_u16_le(dst + off + i * 2u, k_min_fp16[i]);
        }
        off += half_b * 2u;
        for (size_t i = 0u; i < half_b; ++i) {
            write_u16_le(dst + off + i * 2u, k_max_fp16[i]);
        }
    }

    const uint64_t crc = compute_crc64_ecma(dst, static_cast<size_t>(aligned_bytes - kGlckv2TrailerBytes), 0ull);
    write_u64_le(dst + aligned_bytes - kGlckv2TrailerBytes, crc);

    if (out_header) *out_header = hdr;
    if (out_crc64)  *out_crc64  = crc;
    return Glckv2Status::Ok;
}

Glckv2Status parse_and_validate_glckv2_page(const uint8_t* data,
                                            size_t size,
                                            const std::array<uint8_t, 32>* expected_compat_hash,
                                            Glckv2PageData* out_page,
                                            std::string* err) {
    auto fail = [&](Glckv2Status st, const std::string& msg) -> Glckv2Status {
        if (err) *err = msg;
        return st;
    };

    if (!data || size < kGlckv2AlignBytes || (size % kGlckv2AlignBytes) != 0u) {
        return fail(Glckv2Status::FormatError, "GLCKV2 buffer size is not a non-zero multiple of 4096 bytes");
    }

    Glckv2Header hdr{};
    std::memcpy(hdr.magic, data + 0, 8u);
    hdr.version                = read_u32_le(data + 8);
    hdr.header_bytes           = read_u32_le(data + 12);
    hdr.flags                  = read_u32_le(data + 16);
    hdr.layer_index            = read_u32_le(data + 20);
    std::memcpy(hdr.compat_hash, data + 24, 32u);
    hdr.block_index            = read_u32_le(data + 56);
    hdr.token_count            = read_u32_le(data + 60);
    hdr.n_kv_heads             = read_u32_le(data + 64);
    hdr.head_dim               = read_u32_le(data + 68);
    hdr.slot_bytes             = read_u32_le(data + 72);
    hdr.reserved0              = read_u32_le(data + 76);
    hdr.k_payload_bytes        = read_u64_le(data + 80);
    hdr.v_payload_bytes        = read_u64_le(data + 88);
    hdr.bounds_bytes           = read_u64_le(data + 96);
    hdr.unpadded_content_bytes = read_u64_le(data + 104);
    hdr.aligned_file_bytes     = read_u64_le(data + 112);
    hdr.created_utc_ticks      = read_u64_le(data + 120);

    if (std::memcmp(hdr.magic, kGlckv2Magic, 8u) != 0) {
        return fail(Glckv2Status::FormatError, "GLCKV2 magic mismatch");
    }
    if (hdr.version != kGlckv2Version || hdr.header_bytes != kGlckv2HeaderBytes) {
        return fail(Glckv2Status::FormatError, "GLCKV2 version or header_bytes mismatch");
    }
    if (hdr.reserved0 != 0u) {
        return fail(Glckv2Status::FormatError, "GLCKV2 reserved0 must be 0");
    }
    if (hdr.aligned_file_bytes != static_cast<uint64_t>(size)) {
        return fail(Glckv2Status::FormatError, "GLCKV2 aligned_file_bytes does not match actual buffer length");
    }

    // Fail-closed CRC-64-ECMA-182 check BEFORE trusting payload
    const uint64_t stored_crc   = read_u64_le(data + size - kGlckv2TrailerBytes);
    const uint64_t computed_crc = compute_crc64_ecma(data, size - kGlckv2TrailerBytes, 0ull);
    if (stored_crc != computed_crc) {
        return fail(Glckv2Status::CrcMismatch, "GLCKV2 CRC-64-ECMA-182 mismatch");
    }

    if (expected_compat_hash != nullptr) {
        if (std::memcmp(hdr.compat_hash, expected_compat_hash->data(), 32u) != 0) {
            return fail(Glckv2Status::CompatHashMismatch, "GLCKV2 SHA-256 compatibility hash mismatch");
        }
    }

    if (hdr.token_count == 0u || hdr.token_count > kHorizonBlockTokens) {
        return fail(Glckv2Status::FormatError, "GLCKV2 invalid token_count");
    }
    if (hdr.n_kv_heads == 0u || !is_valid_tq3_head_dim(hdr.head_dim)) {
        return fail(Glckv2Status::FormatError, "GLCKV2 invalid n_kv_heads or head_dim");
    }
    if (hdr.slot_bytes != tq3_slot_bytes(hdr.head_dim)) {
        return fail(Glckv2Status::FormatError, "GLCKV2 slot_bytes mismatch for head_dim");
    }

    uint64_t expected_kv = 0ull;
    if (!mul_u64_checked(static_cast<uint64_t>(hdr.token_count) * hdr.n_kv_heads, hdr.slot_bytes, &expected_kv) ||
        hdr.k_payload_bytes != expected_kv || hdr.v_payload_bytes != expected_kv) {
        return fail(Glckv2Status::FormatError, "GLCKV2 k/v payload byte count mismatch");
    }

    const bool has_bounds = (hdr.flags & kGlckv2FlagHasPreRopeBounds) != 0u;
    const uint64_t bounds_elems = static_cast<uint64_t>(hdr.n_kv_heads) * static_cast<uint64_t>(hdr.head_dim);
    const uint64_t expected_bounds = has_bounds ? (2ull * bounds_elems * sizeof(uint16_t)) : 0ull;
    if (hdr.bounds_bytes != expected_bounds) {
        return fail(Glckv2Status::FormatError, "GLCKV2 bounds_bytes mismatch");
    }

    uint64_t expected_unpadded = 0ull;
    if (!add_u64_checked(kGlckv2HeaderBytes, hdr.k_payload_bytes, &expected_unpadded) ||
        !add_u64_checked(expected_unpadded, hdr.v_payload_bytes, &expected_unpadded) ||
        !add_u64_checked(expected_unpadded, hdr.bounds_bytes, &expected_unpadded) ||
        hdr.unpadded_content_bytes != expected_unpadded) {
        return fail(Glckv2Status::FormatError, "GLCKV2 unpadded_content_bytes mismatch");
    }
    if (align_up_u64(hdr.unpadded_content_bytes + kGlckv2TrailerBytes, kGlckv2AlignBytes) != hdr.aligned_file_bytes) {
        return fail(Glckv2Status::FormatError, "GLCKV2 aligned_file_bytes inconsistent with unpadded_content_bytes");
    }

    if (out_page) {
        out_page->header = hdr;
        out_page->crc64  = stored_crc;
        size_t off = kGlckv2HeaderBytes;
        out_page->k_payload.assign(data + off, data + off + static_cast<size_t>(hdr.k_payload_bytes));
        off += static_cast<size_t>(hdr.k_payload_bytes);
        out_page->v_payload.assign(data + off, data + off + static_cast<size_t>(hdr.v_payload_bytes));
        off += static_cast<size_t>(hdr.v_payload_bytes);

        out_page->k_min_fp16.clear();
        out_page->k_max_fp16.clear();
        if (has_bounds) {
            const size_t n = static_cast<size_t>(bounds_elems);
            out_page->k_min_fp16.resize(n);
            out_page->k_max_fp16.resize(n);
            for (size_t i = 0u; i < n; ++i) {
                out_page->k_min_fp16[i] = read_u16_le(data + off + i * 2u);
            }
            off += n * 2u;
            for (size_t i = 0u; i < n; ++i) {
                out_page->k_max_fp16[i] = read_u16_le(data + off + i * 2u);
            }
        }
    }
    return Glckv2Status::Ok;
}

// ----------------------------------------------------------------------------
// Cross-platform 4K-aligned Direct I/O helpers
// ----------------------------------------------------------------------------
bool Glckv2PageStore::write_file_aligned(const std::string& path,
                                         const uint8_t* aligned_data,
                                         size_t bytes,
                                         bool use_direct_io,
                                         std::string* err) {
    if (!aligned_data || bytes == 0u) {
        if (err) *err = "write_file_aligned: empty buffer";
        return false;
    }
    const bool aligned_ok = ((reinterpret_cast<uintptr_t>(aligned_data) % kGlckv2AlignBytes) == 0u) &&
                            ((bytes % kGlckv2AlignBytes) == 0u);
    const bool try_direct = use_direct_io && aligned_ok;

#if defined(_WIN32)
    const std::wstring wpath = utf8_to_wide(path);
    DWORD flags = FILE_ATTRIBUTE_NORMAL | (try_direct ? FILE_FLAG_NO_BUFFERING : 0u);
    HANDLE h = CreateFileW(wpath.c_str(), GENERIC_WRITE, 0, nullptr, CREATE_ALWAYS, flags, nullptr);
    if (h == INVALID_HANDLE_VALUE && try_direct) {
        h = CreateFileW(wpath.c_str(), GENERIC_WRITE, 0, nullptr, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
    }
    if (h == INVALID_HANDLE_VALUE) {
        if (err) *err = "CreateFileW failed for write: " + path;
        return false;
    }
    size_t written_total = 0u;
    bool ok = true;
    while (written_total < bytes) {
        const DWORD chunk = static_cast<DWORD>(std::min<size_t>(bytes - written_total, 64u * 1024u * 1024u));
        DWORD written = 0u;
        if (!WriteFile(h, aligned_data + written_total, chunk, &written, nullptr) || written == 0u) {
            ok = false;
            if (err) *err = "WriteFile failed for: " + path;
            break;
        }
        written_total += written;
    }
    CloseHandle(h);
    return ok;
#else
    int open_flags = O_WRONLY | O_CREAT | O_TRUNC;
#  if defined(__linux__) && defined(O_DIRECT)
    if (try_direct) open_flags |= O_DIRECT;
#  endif
    int fd = ::open(path.c_str(), open_flags, 0644);
#  if defined(__linux__) && defined(O_DIRECT)
    if (fd < 0 && try_direct) {
        fd = ::open(path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
    }
#  endif
    if (fd < 0) {
        if (err) *err = "open() failed for write: " + path;
        return false;
    }
#  if defined(__APPLE__) && defined(F_NOCACHE)
    if (try_direct) (void)::fcntl(fd, F_NOCACHE, 1);
#  endif
    size_t written_total = 0u;
    bool ok = true;
    while (written_total < bytes) {
        const ssize_t n = ::pwrite(fd, aligned_data + written_total, bytes - written_total,
                                   static_cast<off_t>(written_total));
        if (n <= 0) {
            if (n < 0 && errno == EINTR) continue;
            ok = false;
            if (err) *err = "pwrite() failed for: " + path;
            break;
        }
        written_total += static_cast<size_t>(n);
    }
    ::close(fd);
    return ok;
#endif
}

bool Glckv2PageStore::read_file_aligned(const std::string& path,
                                        uint64_t offset,
                                        size_t bytes,
                                        bool use_direct_io,
                                        AlignedBuffer* out_buf,
                                        std::string* err) {
    if (!out_buf) {
        if (err) *err = "read_file_aligned: null out_buf";
        return false;
    }
#if defined(_WIN32)
    const std::wstring wpath = utf8_to_wide(path);
    const bool try_direct = use_direct_io && ((offset % kGlckv2AlignBytes) == 0u) &&
                            (bytes == 0u || (bytes % kGlckv2AlignBytes) == 0u);
    DWORD flags = FILE_ATTRIBUTE_NORMAL | (try_direct ? FILE_FLAG_NO_BUFFERING : 0u);
    HANDLE h = CreateFileW(wpath.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, flags, nullptr);
    if (h == INVALID_HANDLE_VALUE && try_direct) {
        h = CreateFileW(wpath.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    }
    if (h == INVALID_HANDLE_VALUE) {
        if (err) *err = "CreateFileW failed for read: " + path;
        return false;
    }
    LARGE_INTEGER fsz{};
    if (!GetFileSizeEx(h, &fsz) || fsz.QuadPart <= 0) {
        CloseHandle(h);
        if (err) *err = "GetFileSizeEx failed or empty file: " + path;
        return false;
    }
    const uint64_t file_size = static_cast<uint64_t>(fsz.QuadPart);
    const size_t to_read = (bytes == 0u) ? static_cast<size_t>(file_size - std::min(offset, file_size)) : bytes;
    if (to_read == 0u || offset + to_read > file_size) {
        CloseHandle(h);
        if (err) *err = "Read range out of bounds: " + path;
        return false;
    }
    if (try_direct && (to_read % kGlckv2AlignBytes) != 0u) {
        CloseHandle(h);
        h = CreateFileW(wpath.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (h == INVALID_HANDLE_VALUE) {
            if (err) *err = "CreateFileW fallback failed for read: " + path;
            return false;
        }
    }
    if (!out_buf->allocate(to_read, kGlckv2AlignBytes)) {
        CloseHandle(h);
        if (err) *err = "AlignedBuffer allocation failed";
        return false;
    }
    LARGE_INTEGER seek_pos{};
    seek_pos.QuadPart = static_cast<LONGLONG>(offset);
    if (!SetFilePointerEx(h, seek_pos, nullptr, FILE_BEGIN)) {
        CloseHandle(h);
        if (err) *err = "SetFilePointerEx failed";
        return false;
    }
    size_t read_total = 0u;
    bool ok = true;
    while (read_total < to_read) {
        const DWORD chunk = static_cast<DWORD>(std::min<size_t>(to_read - read_total, 64u * 1024u * 1024u));
        DWORD got = 0u;
        if (!ReadFile(h, out_buf->data() + read_total, chunk, &got, nullptr) || got == 0u) {
            ok = false;
            if (err) *err = "ReadFile failed for: " + path;
            break;
        }
        read_total += got;
    }
    CloseHandle(h);
    return ok;
#else
    const bool try_direct = use_direct_io && ((offset % kGlckv2AlignBytes) == 0u) &&
                            (bytes == 0u || (bytes % kGlckv2AlignBytes) == 0u);
    int open_flags = O_RDONLY;
#  if defined(__linux__) && defined(O_DIRECT)
    if (try_direct) open_flags |= O_DIRECT;
#  endif
    int fd = ::open(path.c_str(), open_flags);
#  if defined(__linux__) && defined(O_DIRECT)
    if (fd < 0 && try_direct) {
        fd = ::open(path.c_str(), O_RDONLY);
    }
#  endif
    if (fd < 0) {
        if (err) *err = "open() failed for read: " + path;
        return false;
    }
#  if defined(__APPLE__) && defined(F_NOCACHE)
    if (try_direct) (void)::fcntl(fd, F_NOCACHE, 1);
#  endif
    struct stat st{};
    if (::fstat(fd, &st) != 0 || st.st_size <= 0) {
        ::close(fd);
        if (err) *err = "fstat() failed or empty file: " + path;
        return false;
    }
    const uint64_t file_size = static_cast<uint64_t>(st.st_size);
    const size_t to_read = (bytes == 0u) ? static_cast<size_t>(file_size - std::min(offset, file_size)) : bytes;
    if (to_read == 0u || offset + to_read > file_size) {
        ::close(fd);
        if (err) *err = "Read range out of bounds: " + path;
        return false;
    }
    if (!out_buf->allocate(to_read, kGlckv2AlignBytes)) {
        ::close(fd);
        if (err) *err = "AlignedBuffer allocation failed";
        return false;
    }
    size_t read_total = 0u;
    bool ok = true;
    while (read_total < to_read) {
        const ssize_t n = ::pread(fd, out_buf->data() + read_total, to_read - read_total,
                                  static_cast<off_t>(offset + read_total));
        if (n <= 0) {
            if (n < 0 && errno == EINTR) continue;
            ok = false;
            if (err) *err = "pread() failed for: " + path;
            break;
        }
        read_total += static_cast<size_t>(n);
    }
    ::close(fd);
    return ok;
#endif
}

// ----------------------------------------------------------------------------
// Glckv2PageStore Implementation
// ----------------------------------------------------------------------------
Glckv2PageStore::Glckv2PageStore(Glckv2StoreConfig cfg) {
    (void)open(std::move(cfg), nullptr);
}

bool Glckv2PageStore::open(Glckv2StoreConfig cfg, std::string* err) {
    std::lock_guard<std::mutex> lock(mutex_);
    open_ = false;
    lru_list_.clear();
    index_.clear();
    used_bytes_ = 0ull;
    evictions_  = 0ull;

    if (cfg.root_dir.empty()) {
        if (err) *err = "Glckv2PageStore root_dir must be non-empty";
        return false;
    }
    cfg_             = std::move(cfg);
    compat_prefix16_ = hex_prefix16(cfg_.compat_hash);

    std::error_code ec;
    const fs::path root(cfg_.root_dir);
    pages_dir_ = (root / "pages").string();
    tmp_dir_   = (root / "tmp").string();
    fs::create_directories(pages_dir_, ec);
    if (ec) {
        if (err) *err = "Failed to create pages dir: " + ec.message();
        return false;
    }
    fs::create_directories(tmp_dir_, ec);
    if (ec) {
        if (err) *err = "Failed to create tmp dir: " + ec.message();
        return false;
    }

    // Purge orphan temp files
    for (const auto& entry : fs::directory_iterator(tmp_dir_, ec)) {
        if (entry.is_regular_file(ec)) {
            fs::remove(entry.path(), ec);
        }
    }

    reload_index_locked();
    open_ = true;
    return true;
}

bool Glckv2PageStore::is_layer_paged(uint32_t layer_index) const noexcept {
    if (layer_index < cfg_.layer_sliding_windows.size()) {
        return is_global_paged_layer(cfg_.layer_sliding_windows[layer_index]);
    }
    return true;
}

std::string Glckv2PageStore::page_path(uint32_t layer_index, uint32_t block_index) const {
    char name[96];
    std::snprintf(name, sizeof(name), "l%03u_b%06u_%s.glckv2",
                  layer_index, block_index, compat_prefix16_.c_str());
    return (fs::path(pages_dir_) / name).string();
}

uint64_t Glckv2PageStore::used_disk_bytes() const noexcept {
    std::lock_guard<std::mutex> lock(mutex_);
    return used_bytes_;
}

size_t Glckv2PageStore::page_count() const noexcept {
    std::lock_guard<std::mutex> lock(mutex_);
    return index_.size();
}

uint64_t Glckv2PageStore::eviction_count() const noexcept {
    std::lock_guard<std::mutex> lock(mutex_);
    return evictions_;
}

void Glckv2PageStore::reload_index_locked() {
    std::error_code ec;
    for (const auto& entry : fs::directory_iterator(pages_dir_, ec)) {
        if (!entry.is_regular_file(ec)) continue;
        if (entry.path().extension() != ".glckv2") continue;
        AlignedBuffer raw;
        if (!read_file_aligned(entry.path().string(), 0ull, 0u, false, &raw, nullptr)) continue;
        Glckv2PageData parsed;
        if (parse_and_validate_glckv2_page(raw.data(), raw.size(), &cfg_.compat_hash, &parsed, nullptr) != Glckv2Status::Ok) {
            continue;
        }
        Glckv2PageKey key{parsed.header.layer_index, parsed.header.block_index};
        if (index_.find(key) != index_.end()) continue;

        LruEntry le{};
        le.meta.layer_index        = parsed.header.layer_index;
        le.meta.block_index        = parsed.header.block_index;
        le.meta.token_count        = parsed.header.token_count;
        le.meta.flags              = parsed.header.flags;
        le.meta.aligned_file_bytes = parsed.header.aligned_file_bytes;
        le.meta.crc64              = parsed.crc64;
        le.path                    = entry.path().string();
        lru_list_.push_front(std::move(le));
        index_[key] = lru_list_.begin();
        used_bytes_ += parsed.header.aligned_file_bytes;
    }
    evict_if_needed_locked(0ull);
}

void Glckv2PageStore::evict_if_needed_locked(uint64_t incoming_bytes) {
    if (cfg_.max_disk_bytes == 0ull) return;
    std::error_code ec;
    while (!lru_list_.empty() && (used_bytes_ + incoming_bytes > cfg_.max_disk_bytes)) {
        const LruEntry& victim = lru_list_.back();
        const Glckv2PageKey key{victim.meta.layer_index, victim.meta.block_index};
        fs::remove(victim.path, ec);
        used_bytes_ = (used_bytes_ >= victim.meta.aligned_file_bytes)
                    ? (used_bytes_ - victim.meta.aligned_file_bytes) : 0ull;
        index_.erase(key);
        lru_list_.pop_back();
        ++evictions_;
    }
}

void Glckv2PageStore::touch_lru_locked(const Glckv2PageKey& key) {
    auto it = index_.find(key);
    if (it != index_.end()) {
        lru_list_.splice(lru_list_.begin(), lru_list_, it->second);
    }
}

Glckv2Status Glckv2PageStore::write_page(uint32_t layer_index,
                                         uint32_t block_index,
                                         uint32_t token_count,
                                         uint32_t n_kv_heads,
                                         uint32_t head_dim,
                                         uint32_t flags,
                                         const uint8_t* k_payload,
                                         size_t k_bytes,
                                         const uint8_t* v_payload,
                                         size_t v_bytes,
                                         const uint16_t* k_min_fp16,
                                         const uint16_t* k_max_fp16,
                                         Glckv2PageDirectoryEntry* out_dir_entry,
                                         std::string* err) {
    if (!open_) {
        if (err) *err = "Glckv2PageStore is not open";
        return Glckv2Status::IoError;
    }
    if (!is_layer_paged(layer_index)) {
        if (err) *err = "Layer is SWA and skips GLCKV2 paging";
        return Glckv2Status::SkippedSwaLayer;
    }

    const Glckv2PageKey key{layer_index, block_index};
    const std::string final_path = page_path(layer_index, block_index);
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (index_.find(key) != index_.end()) {
            if (err) *err = "GLCKV2 page already exists (write-once immutable)";
            return Glckv2Status::AlreadyExistsImmutable;
        }
        std::error_code ec;
        if (fs::exists(final_path, ec)) {
            if (err) *err = "GLCKV2 page file already exists on disk (write-once immutable)";
            return Glckv2Status::AlreadyExistsImmutable;
        }
    }

    // Enforce write-once immutable flag
    flags |= kGlckv2FlagWriteOnce;
    AlignedBuffer aligned;
    Glckv2Header  hdr{};
    uint64_t      crc = 0ull;
    const Glckv2Status ser_st = serialize_glckv2_page(
        layer_index, block_index, token_count, n_kv_heads, head_dim, flags,
        cfg_.compat_hash, k_payload, k_bytes, v_payload, v_bytes,
        k_min_fp16, k_max_fp16, &aligned, &hdr, &crc);
    if (ser_st != Glckv2Status::Ok) {
        if (err) *err = "serialize_glckv2_page failed";
        return ser_st;
    }

    const uint64_t seq = tmp_seq_.fetch_add(1ull, std::memory_order_relaxed);
    const std::string tmp_path = (fs::path(tmp_dir_) / ("p_" + std::to_string(seq) + ".tmp")).string();
    if (!write_file_aligned(tmp_path, aligned.data(), aligned.size(), cfg_.use_direct_io, err)) {
        std::error_code ec;
        fs::remove(tmp_path, ec);
        return Glckv2Status::IoError;
    }

    std::lock_guard<std::mutex> lock(mutex_);
    if (index_.find(key) != index_.end()) {
        std::error_code ec;
        fs::remove(tmp_path, ec);
        if (err) *err = "GLCKV2 page raced with concurrent write (write-once immutable)";
        return Glckv2Status::AlreadyExistsImmutable;
    }

    evict_if_needed_locked(hdr.aligned_file_bytes);

    bool moved = false;
#if defined(_WIN32)
    const std::wstring wtmp   = utf8_to_wide(tmp_path);
    const std::wstring wfinal = utf8_to_wide(final_path);
    // MOVEFILE_REPLACE_EXISTING intentionally omitted to guarantee write-once immutability
    moved = (MoveFileExW(wtmp.c_str(), wfinal.c_str(), 0u) != 0);
#else
    if (::link(tmp_path.c_str(), final_path.c_str()) == 0) {
        (void)::unlink(tmp_path.c_str());
        moved = true;
    } else if (errno == EPERM || errno == EXDEV) {
        // Filesystems without hard links: fallback to rename after verifying non-existence
        std::error_code ec;
        if (!fs::exists(final_path, ec)) {
            moved = (::rename(tmp_path.c_str(), final_path.c_str()) == 0);
        }
    }
#endif
    if (!moved) {
        std::error_code ec;
        const bool existed = fs::exists(final_path, ec);
        fs::remove(tmp_path, ec);
        if (existed) {
            if (err) *err = "GLCKV2 page already exists (write-once immutable)";
            return Glckv2Status::AlreadyExistsImmutable;
        }
        if (err) *err = "Failed to atomically commit GLCKV2 page file";
        return Glckv2Status::IoError;
    }

    LruEntry le{};
    le.meta.layer_index        = layer_index;
    le.meta.block_index        = block_index;
    le.meta.token_count        = token_count;
    le.meta.flags              = hdr.flags;
    le.meta.aligned_file_bytes = hdr.aligned_file_bytes;
    le.meta.crc64              = crc;
    le.path                    = final_path;

    lru_list_.push_front(le);
    index_[key] = lru_list_.begin();
    used_bytes_ += hdr.aligned_file_bytes;

    if (out_dir_entry) *out_dir_entry = le.meta;
    return Glckv2Status::Ok;
}

Glckv2Status Glckv2PageStore::read_page_raw_aligned(uint32_t layer_index,
                                                    uint32_t block_index,
                                                    AlignedBuffer* out_buf,
                                                    std::string* err) {
    if (!open_ || !out_buf) return Glckv2Status::InvalidArgument;
    if (!is_layer_paged(layer_index)) return Glckv2Status::SkippedSwaLayer;

    const std::string path = page_path(layer_index, block_index);
    std::error_code ec;
    if (!fs::exists(path, ec)) {
        if (err) *err = "GLCKV2 page not found: " + path;
        return Glckv2Status::NotFound;
    }
    if (!read_file_aligned(path, 0ull, 0u, cfg_.use_direct_io, out_buf, err)) {
        return Glckv2Status::IoError;
    }
    std::lock_guard<std::mutex> lock(mutex_);
    touch_lru_locked(Glckv2PageKey{layer_index, block_index});
    return Glckv2Status::Ok;
}

Glckv2Status Glckv2PageStore::read_page(uint32_t layer_index,
                                        uint32_t block_index,
                                        Glckv2PageData* out_page,
                                        std::string* err) {
    AlignedBuffer raw;
    const Glckv2Status rst = read_page_raw_aligned(layer_index, block_index, &raw, err);
    if (rst != Glckv2Status::Ok) return rst;

    Glckv2PageData parsed;
    const Glckv2Status vst = parse_and_validate_glckv2_page(
        raw.data(), raw.size(), &cfg_.compat_hash, &parsed, err);
    if (vst != Glckv2Status::Ok) return vst;

    if (parsed.header.layer_index != layer_index || parsed.header.block_index != block_index) {
        if (err) *err = "GLCKV2 header layer/block does not match requested page key";
        return Glckv2Status::FormatError;
    }
    if (out_page) *out_page = std::move(parsed);
    return Glckv2Status::Ok;
}

bool Glckv2PageStore::has_page(uint32_t layer_index, uint32_t block_index) const {
    std::lock_guard<std::mutex> lock(mutex_);
    return index_.find(Glckv2PageKey{layer_index, block_index}) != index_.end();
}

std::vector<Glckv2PageDirectoryEntry> Glckv2PageStore::list_pages() const {
    std::lock_guard<std::mutex> lock(mutex_);
    std::vector<Glckv2PageDirectoryEntry> out;
    out.reserve(lru_list_.size());
    for (const auto& le : lru_list_) out.push_back(le.meta);
    return out;
}

// ============================================================================
// Phase 1: Pre-RoPE Two-Level Bounding-Box Index & SIMD Top-K Selector
// ============================================================================

void apply_rope_vec(float* vec,
                    uint32_t head_dim,
                    uint32_t rope_dim,
                    float rope_theta,
                    float position,
                    RopeLayout layout,
                    bool inverse) noexcept {
    if (!vec || rope_dim == 0u || rope_theta <= 0.0f) return;
    const uint32_t rdim  = std::min(rope_dim, head_dim) & ~1u;
    const uint32_t pairs = rdim >> 1u;
    const float    sign  = inverse ? -1.0f : 1.0f;

    for (uint32_t i = 0u; i < pairs; ++i) {
        const double inv_freq = std::pow(static_cast<double>(rope_theta),
                                         -static_cast<double>(2u * i) / static_cast<double>(rdim));
        const double angle = static_cast<double>(sign * position) * inv_freq;
        const float  c     = static_cast<float>(std::cos(angle));
        const float  s     = static_cast<float>(std::sin(angle));

        const uint32_t i0 = (layout == RopeLayout::HalfSplit) ? i : (2u * i);
        const uint32_t i1 = (layout == RopeLayout::HalfSplit) ? (i + pairs) : (2u * i + 1u);
        const float x0 = vec[i0];
        const float x1 = vec[i1];
        vec[i0] = x0 * c - x1 * s;
        vec[i1] = x0 * s + x1 * c;
    }
}

void compute_block_prerope_bounds_fp16(const float* k_prerope_f32,
                                       uint32_t token_count,
                                       uint32_t n_kv_heads,
                                       uint32_t head_dim,
                                       uint16_t* out_k_min_fp16,
                                       uint16_t* out_k_max_fp16) noexcept {
    if (!k_prerope_f32 || token_count == 0u || n_kv_heads == 0u || head_dim == 0u ||
        !out_k_min_fp16 || !out_k_max_fp16) {
        return;
    }
    const size_t stride_tok = static_cast<size_t>(n_kv_heads) * head_dim;
    for (uint32_t h = 0u; h < n_kv_heads; ++h) {
        const size_t h_off = static_cast<size_t>(h) * head_dim;
        for (uint32_t d = 0u; d < head_dim; ++d) {
            float mn = k_prerope_f32[h_off + d];
            float mx = mn;
            for (uint32_t t = 1u; t < token_count; ++t) {
                const float v = k_prerope_f32[t * stride_tok + h_off + d];
                if (v < mn) mn = v;
                if (v > mx) mx = v;
            }
            out_k_min_fp16[h_off + d] = f32_to_fp16_floor(mn);
            out_k_max_fp16[h_off + d] = f32_to_fp16_ceil(mx);
        }
    }
}

float score_box_upper_bound_scalar(const float* q_f32,
                                   const uint16_t* k_min_fp16,
                                   const uint16_t* k_max_fp16,
                                   uint32_t head_dim) noexcept {
    float acc = 0.0f;
    for (uint32_t d = 0u; d < head_dim; ++d) {
        const float q  = q_f32[d];
        const float p0 = q * fp16_to_f32(k_min_fp16[d]);
        const float p1 = q * fp16_to_f32(k_max_fp16[d]);
        acc += (p0 > p1) ? p0 : p1;
    }
    return acc;
}

float score_box_upper_bound_simd(const float* q_f32,
                                 const uint16_t* k_min_fp16,
                                 const uint16_t* k_max_fp16,
                                 uint32_t head_dim) noexcept {
#if defined(__AVX512F__)
    __m512 vsum = _mm512_setzero_ps();
    uint32_t d = 0u;
    for (; d + 16u <= head_dim; d += 16u) {
        const __m512 q   = _mm512_loadu_ps(q_f32 + d);
        const __m256i h0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(k_min_fp16 + d));
        const __m256i h1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(k_max_fp16 + d));
        const __m512 mn  = _mm512_cvtph_ps(h0);
        const __m512 mx  = _mm512_cvtph_ps(h1);
        const __m512 hi  = _mm512_max_ps(_mm512_mul_ps(q, mn), _mm512_mul_ps(q, mx));
        vsum = _mm512_add_ps(vsum, hi);
    }
    float acc = _mm512_reduce_add_ps(vsum);
    for (; d < head_dim; ++d) {
        const float q = q_f32[d];
        acc += std::max(q * fp16_to_f32(k_min_fp16[d]), q * fp16_to_f32(k_max_fp16[d]));
    }
    return acc;
#elif defined(__AVX2__) && (defined(__F16C__) || defined(_MSC_VER))
    __m256 vsum = _mm256_setzero_ps();
    uint32_t d = 0u;
    for (; d + 8u <= head_dim; d += 8u) {
        const __m256  q  = _mm256_loadu_ps(q_f32 + d);
        const __m128i h0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(k_min_fp16 + d));
        const __m128i h1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(k_max_fp16 + d));
        const __m256  mn = _mm256_cvtph_ps(h0);
        const __m256  mx = _mm256_cvtph_ps(h1);
        const __m256  hi = _mm256_max_ps(_mm256_mul_ps(q, mn), _mm256_mul_ps(q, mx));
        vsum = _mm256_add_ps(vsum, hi);
    }
    const __m128 lo = _mm256_castps256_ps128(vsum);
    const __m128 hi = _mm256_extractf128_ps(vsum, 1);
    __m128 s4 = _mm_add_ps(lo, hi);
    s4 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
    s4 = _mm_add_ss(s4, _mm_shuffle_ps(s4, s4, 1));
    float acc = _mm_cvtss_f32(s4);
    for (; d < head_dim; ++d) {
        const float q = q_f32[d];
        acc += std::max(q * fp16_to_f32(k_min_fp16[d]), q * fp16_to_f32(k_max_fp16[d]));
    }
    return acc;
#elif defined(__ARM_NEON) || defined(__aarch64__)
    float32x4_t vsum = vdupq_n_f32(0.0f);
    uint32_t d = 0u;
    for (; d + 4u <= head_dim; d += 4u) {
        const float32x4_t q  = vld1q_f32(q_f32 + d);
        const float16x4_t h0 = vreinterpret_f16_u16(vld1_u16(k_min_fp16 + d));
        const float16x4_t h1 = vreinterpret_f16_u16(vld1_u16(k_max_fp16 + d));
        const float32x4_t mn = vcvt_f32_f16(h0);
        const float32x4_t mx = vcvt_f32_f16(h1);
        vsum = vaddq_f32(vsum, vmaxq_f32(vmulq_f32(q, mn), vmulq_f32(q, mx)));
    }
#  if defined(__aarch64__)
    float acc = vaddvq_f32(vsum);
#  else
    float tmp[4];
    vst1q_f32(tmp, vsum);
    float acc = tmp[0] + tmp[1] + tmp[2] + tmp[3];
#  endif
    for (; d < head_dim; ++d) {
        const float q = q_f32[d];
        acc += std::max(q * fp16_to_f32(k_min_fp16[d]), q * fp16_to_f32(k_max_fp16[d]));
    }
    return acc;
#else
    return score_box_upper_bound_scalar(q_f32, k_min_fp16, k_max_fp16, head_dim);
#endif
}

// ----------------------------------------------------------------------------
// HorizonBoundingBoxIndex
// ----------------------------------------------------------------------------
HorizonBoundingBoxIndex::HorizonBoundingBoxIndex(HorizonIndexConfig cfg) {
    reset(cfg);
}

void HorizonBoundingBoxIndex::reset(HorizonIndexConfig cfg) {
    cfg_           = cfg;
    if (cfg_.block_tokens == 0u)     cfg_.block_tokens     = kHorizonBlockTokens;
    if (cfg_.superblock_ratio == 0u) cfg_.superblock_ratio = kHorizonSuperblockBlocks;
    n_blocks_      = 0u;
    n_superblocks_ = 0u;
    block_valid_.clear();
    block_toks_.clear();
    sb_valid_.clear();
    heads_.clear();
    heads_.resize(cfg_.n_kv_heads);
    init_rope_tables();
}

void HorizonBoundingBoxIndex::init_rope_tables() {
    trig_.clear();
    cos_blk_.clear(); sin_blk_.clear(); full_mask_blk_.clear(); step_blk_c_.clear(); step_blk_s_.clear();
    cos_sb_.clear();  sin_sb_.clear();  full_mask_sb_.clear();  step_sb_c_.clear();  step_sb_s_.clear();
    rope_pairs_ = 0u;
    if (cfg_.rope_dim == 0u || cfg_.rope_theta <= 0.0f ||
        cfg_.scoring_mode == RopeScoringMode::PreRopeDirect) {
        return;
    }
    const uint32_t rdim = std::min(cfg_.rope_dim, cfg_.head_dim) & ~1u;
    rope_pairs_ = rdim >> 1u;
    trig_.resize(rope_pairs_);
    cos_blk_.resize(rope_pairs_);
    sin_blk_.resize(rope_pairs_);
    full_mask_blk_.resize(rope_pairs_);
    step_blk_c_.resize(rope_pairs_);
    step_blk_s_.resize(rope_pairs_);
    cos_sb_.resize(rope_pairs_);
    sin_sb_.resize(rope_pairs_);
    full_mask_sb_.resize(rope_pairs_);
    step_sb_c_.resize(rope_pairs_);
    step_sb_s_.resize(rope_pairs_);

    const double blk_half = 0.5 * static_cast<double>(cfg_.block_tokens - 1u);
    const double sb_span  = static_cast<double>(cfg_.block_tokens) * static_cast<double>(cfg_.superblock_ratio);
    const double sb_half  = 0.5 * (sb_span - 1.0);

    for (uint32_t i = 0u; i < rope_pairs_; ++i) {
        const double inv_f = std::pow(static_cast<double>(cfg_.rope_theta),
                                      -static_cast<double>(2u * i) / static_cast<double>(rdim));
        const double d_blk = blk_half * inv_f;
        const double d_sb  = sb_half * inv_f;
        PairTrig pt{};
        pt.inv_freq   = static_cast<float>(inv_f);
        pt.blk_full   = (d_blk >= kPi - 1e-6);
        pt.sb_full    = (d_sb >= kPi - 1e-6);
        pt.cos_blk    = pt.blk_full ? -1.0f : static_cast<float>(std::cos(d_blk));
        pt.sin_blk    = pt.blk_full ?  0.0f : static_cast<float>(std::sin(d_blk));
        pt.cos_sb     = pt.sb_full  ? -1.0f : static_cast<float>(std::cos(d_sb));
        pt.sin_sb     = pt.sb_full  ?  0.0f : static_cast<float>(std::sin(d_sb));
        pt.step_blk_c = static_cast<float>(std::cos(-static_cast<double>(cfg_.block_tokens) * inv_f));
        pt.step_blk_s = static_cast<float>(std::sin(-static_cast<double>(cfg_.block_tokens) * inv_f));
        pt.step_sb_c  = static_cast<float>(std::cos(-sb_span * inv_f));
        pt.step_sb_s  = static_cast<float>(std::sin(-sb_span * inv_f));
        trig_[i] = pt;

        cos_blk_[i]    = pt.cos_blk;
        sin_blk_[i]    = pt.sin_blk;
        step_blk_c_[i] = pt.step_blk_c;
        step_blk_s_[i] = pt.step_blk_s;
        cos_sb_[i]     = pt.cos_sb;
        sin_sb_[i]     = pt.sin_sb;
        step_sb_c_[i]  = pt.step_sb_c;
        step_sb_s_[i]  = pt.step_sb_s;
        const uint32_t bm = pt.blk_full ? 0xFFFFFFFFu : 0u;
        const uint32_t sm = pt.sb_full  ? 0xFFFFFFFFu : 0u;
        std::memcpy(&full_mask_blk_[i], &bm, sizeof(float));
        std::memcpy(&full_mask_sb_[i],  &sm, sizeof(float));
    }
}

void HorizonBoundingBoxIndex::ensure_block_capacity(uint32_t block_index) {
    const uint32_t needed_blocks = block_index + 1u;
    if (needed_blocks <= n_blocks_) return;

    const uint32_t needed_sb = (needed_blocks + cfg_.superblock_ratio - 1u) / cfg_.superblock_ratio;
    n_blocks_      = needed_blocks;
    n_superblocks_ = needed_sb;

    block_valid_.resize(n_blocks_, 0u);
    block_toks_.resize(n_blocks_, 0u);
    sb_valid_.resize(n_superblocks_, 0u);

    const size_t hd = cfg_.head_dim;
    const size_t rp = rope_pairs_;
    for (uint32_t h = 0u; h < cfg_.n_kv_heads; ++h) {
        auto& hd_data = heads_[h];
        hd_data.blk_min.resize(static_cast<size_t>(n_blocks_) * hd, 0u);
        hd_data.blk_max.resize(static_cast<size_t>(n_blocks_) * hd, 0u);
        hd_data.sb_min.resize(static_cast<size_t>(n_superblocks_) * hd, 0u);
        hd_data.sb_max.resize(static_cast<size_t>(n_superblocks_) * hd, 0u);
        if (rp > 0u) {
            hd_data.blk_rho.resize(static_cast<size_t>(n_blocks_) * rp, 0u);
            hd_data.sb_rho.resize(static_cast<size_t>(n_superblocks_) * rp, 0u);
        }
    }
}

void HorizonBoundingBoxIndex::update_superblock(uint32_t sb_idx) {
    if (sb_idx >= n_superblocks_) return;
    const uint32_t b_start = sb_idx * cfg_.superblock_ratio;
    const uint32_t b_end   = std::min(n_blocks_, b_start + cfg_.superblock_ratio);
    const uint32_t hd      = cfg_.head_dim;
    const uint32_t rp      = rope_pairs_;

    bool any_valid = false;
    for (uint32_t b = b_start; b < b_end; ++b) {
        if (block_valid_[b]) { any_valid = true; break; }
    }
    sb_valid_[sb_idx] = any_valid ? 1u : 0u;
    if (!any_valid) return;

    for (uint32_t h = 0u; h < cfg_.n_kv_heads; ++h) {
        auto& hd_data = heads_[h];
        uint16_t* s_min = hd_data.sb_min.data() + static_cast<size_t>(sb_idx) * hd;
        uint16_t* s_max = hd_data.sb_max.data() + static_cast<size_t>(sb_idx) * hd;
        bool first = true;
        for (uint32_t b = b_start; b < b_end; ++b) {
            if (!block_valid_[b]) continue;
            const uint16_t* b_min = hd_data.blk_min.data() + static_cast<size_t>(b) * hd;
            const uint16_t* b_max = hd_data.blk_max.data() + static_cast<size_t>(b) * hd;
            if (first) {
                std::memcpy(s_min, b_min, hd * sizeof(uint16_t));
                std::memcpy(s_max, b_max, hd * sizeof(uint16_t));
                first = false;
            } else {
                for (uint32_t d = 0u; d < hd; ++d) {
                    if (fp16_to_f32(b_min[d]) < fp16_to_f32(s_min[d])) s_min[d] = b_min[d];
                    if (fp16_to_f32(b_max[d]) > fp16_to_f32(s_max[d])) s_max[d] = b_max[d];
                }
            }
        }
        if (rp > 0u) {
            uint16_t* s_rho = hd_data.sb_rho.data() + static_cast<size_t>(sb_idx) * rp;
            for (uint32_t p = 0u; p < rp; ++p) {
                const uint32_t i0 = (cfg_.rope_layout == RopeLayout::HalfSplit) ? p : (2u * p);
                const uint32_t i1 = (cfg_.rope_layout == RopeLayout::HalfSplit) ? (p + rp) : (2u * p + 1u);
                const float ax = std::max(std::fabs(fp16_to_f32(s_min[i0])), std::fabs(fp16_to_f32(s_max[i0])));
                const float ay = std::max(std::fabs(fp16_to_f32(s_min[i1])), std::fabs(fp16_to_f32(s_max[i1])));
                s_rho[p] = f32_to_fp16_ceil(std::sqrt(ax * ax + ay * ay));
            }
        }
    }
}

void HorizonBoundingBoxIndex::rebuild_superblocks() {
    const uint32_t hd = cfg_.head_dim;
    const uint32_t rp = rope_pairs_;
    if (rp > 0u) {
        for (uint32_t h = 0u; h < cfg_.n_kv_heads; ++h) {
            auto& hd_data = heads_[h];
            hd_data.blk_rho.resize(static_cast<size_t>(n_blocks_) * rp, 0u);
            hd_data.sb_rho.resize(static_cast<size_t>(n_superblocks_) * rp, 0u);
            for (uint32_t b = 0u; b < n_blocks_; ++b) {
                if (!block_valid_[b]) continue;
                const uint16_t* b_min = hd_data.blk_min.data() + static_cast<size_t>(b) * hd;
                const uint16_t* b_max = hd_data.blk_max.data() + static_cast<size_t>(b) * hd;
                uint16_t*       b_rho = hd_data.blk_rho.data() + static_cast<size_t>(b) * rp;
                for (uint32_t p = 0u; p < rp; ++p) {
                    const uint32_t i0 = (cfg_.rope_layout == RopeLayout::HalfSplit) ? p : (2u * p);
                    const uint32_t i1 = (cfg_.rope_layout == RopeLayout::HalfSplit) ? (p + rp) : (2u * p + 1u);
                    const float ax = std::max(std::fabs(fp16_to_f32(b_min[i0])), std::fabs(fp16_to_f32(b_max[i0])));
                    const float ay = std::max(std::fabs(fp16_to_f32(b_min[i1])), std::fabs(fp16_to_f32(b_max[i1])));
                    b_rho[p] = f32_to_fp16_ceil(std::sqrt(ax * ax + ay * ay));
                }
            }
        }
    }
    for (uint32_t sb = 0u; sb < n_superblocks_; ++sb) {
        update_superblock(sb);
    }
}

bool HorizonBoundingBoxIndex::load_block_bounds_bulk(uint32_t n_blocks,
                                                     const uint8_t* valid_mask,
                                                     const uint8_t* token_counts,
                                                     const uint16_t* const* per_head_min_fp16,
                                                     const uint16_t* const* per_head_max_fp16) {
    if (n_blocks == 0u) return true;
    if (!valid_mask || !token_counts || !per_head_min_fp16 || !per_head_max_fp16) return false;

    ensure_block_capacity(n_blocks - 1u);
    std::memcpy(block_valid_.data(), valid_mask, n_blocks);
    std::memcpy(block_toks_.data(), token_counts, n_blocks);

    const size_t head_elems = static_cast<size_t>(n_blocks) * cfg_.head_dim;
    for (uint32_t h = 0u; h < cfg_.n_kv_heads; ++h) {
        if (!per_head_min_fp16[h] || !per_head_max_fp16[h]) return false;
        std::memcpy(heads_[h].blk_min.data(), per_head_min_fp16[h], head_elems * sizeof(uint16_t));
        std::memcpy(heads_[h].blk_max.data(), per_head_max_fp16[h], head_elems * sizeof(uint16_t));
    }
    rebuild_superblocks();
    return true;
}

bool HorizonBoundingBoxIndex::upsert_block_bounds(uint32_t block_index,
                                                  uint32_t token_count,
                                                  const uint16_t* k_min_fp16,
                                                  const uint16_t* k_max_fp16) {
    if (!k_min_fp16 || !k_max_fp16 || token_count == 0u || token_count > cfg_.block_tokens) {
        return false;
    }
    ensure_block_capacity(block_index);
    block_valid_[block_index] = 1u;
    block_toks_[block_index]  = static_cast<uint8_t>(token_count);

    const uint32_t hd = cfg_.head_dim;
    const uint32_t rp = rope_pairs_;
    for (uint32_t h = 0u; h < cfg_.n_kv_heads; ++h) {
        auto& hd_data = heads_[h];
        const uint16_t* src_min = k_min_fp16 + static_cast<size_t>(h) * hd;
        const uint16_t* src_max = k_max_fp16 + static_cast<size_t>(h) * hd;
        uint16_t*       dst_min = hd_data.blk_min.data() + static_cast<size_t>(block_index) * hd;
        uint16_t*       dst_max = hd_data.blk_max.data() + static_cast<size_t>(block_index) * hd;
        std::memcpy(dst_min, src_min, hd * sizeof(uint16_t));
        std::memcpy(dst_max, src_max, hd * sizeof(uint16_t));

        if (rp > 0u) {
            uint16_t* dst_rho = hd_data.blk_rho.data() + static_cast<size_t>(block_index) * rp;
            for (uint32_t p = 0u; p < rp; ++p) {
                const uint32_t i0 = (cfg_.rope_layout == RopeLayout::HalfSplit) ? p : (2u * p);
                const uint32_t i1 = (cfg_.rope_layout == RopeLayout::HalfSplit) ? (p + rp) : (2u * p + 1u);
                const float ax = std::max(std::fabs(fp16_to_f32(dst_min[i0])), std::fabs(fp16_to_f32(dst_max[i0])));
                const float ay = std::max(std::fabs(fp16_to_f32(dst_min[i1])), std::fabs(fp16_to_f32(dst_max[i1])));
                dst_rho[p] = f32_to_fp16_ceil(std::sqrt(ax * ax + ay * ay));
            }
        }
    }

    update_superblock(block_index / cfg_.superblock_ratio);
    return true;
}

bool HorizonBoundingBoxIndex::insert_block_from_f32(uint32_t block_index,
                                                    uint32_t token_count,
                                                    const float* k_prerope_f32) {
    if (!k_prerope_f32 || token_count == 0u || token_count > cfg_.block_tokens) return false;
    const size_t n = static_cast<size_t>(cfg_.n_kv_heads) * cfg_.head_dim;
    std::vector<uint16_t> k_min(n);
    std::vector<uint16_t> k_max(n);
    compute_block_prerope_bounds_fp16(k_prerope_f32, token_count, cfg_.n_kv_heads, cfg_.head_dim,
                                      k_min.data(), k_max.data());
    return upsert_block_bounds(block_index, token_count, k_min.data(), k_max.data());
}

float HorizonBoundingBoxIndex::score_single_box_rope(const float* q_mid_rot,
                                                     const float* q_pair_norm,
                                                     const uint16_t* k_min_fp16,
                                                     const uint16_t* k_max_fp16,
                                                     const uint16_t* k_rho_fp16,
                                                     bool is_superblock) const noexcept {
    const uint32_t hd = cfg_.head_dim;
    if (rope_pairs_ == 0u || cfg_.scoring_mode == RopeScoringMode::PreRopeDirect ||
        cfg_.scoring_mode == RopeScoringMode::MidpointApprox) {
        return score_box_upper_bound_simd(q_mid_rot, k_min_fp16, k_max_fp16, hd);
    }

    const uint32_t rp = rope_pairs_;
    float acc = 0.0f;

#if defined(__AVX2__) && (defined(__F16C__) || defined(_MSC_VER))
    if (cfg_.rope_layout == RopeLayout::HalfSplit) {
        const float* cd_ptr   = is_superblock ? cos_sb_.data()       : cos_blk_.data();
        const float* sd_ptr   = is_superblock ? sin_sb_.data()       : sin_blk_.data();
        const float* fmsk_ptr = is_superblock ? full_mask_sb_.data() : full_mask_blk_.data();
        const __m256 vzero = _mm256_setzero_ps();
        __m256 vsum = _mm256_setzero_ps();
        uint32_t p = 0u;
        for (; p + 8u <= rp; p += 8u) {
            const __m256 r    = _mm256_loadu_ps(q_pair_norm + p);
            const __m256 fmsk = _mm256_loadu_ps(fmsk_ptr + p);
            const int    mb   = _mm256_movemask_ps(fmsk);
            if (mb == 0xFF) {
                // Fast path: all 8 high-freq pairs are full-circle -> single r * rho multiply-add!
                const __m256 rho = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(k_rho_fp16 + p)));
                vsum = _mm256_add_ps(vsum, _mm256_mul_ps(r, rho));
                continue;
            }
            const __m256 u    = _mm256_loadu_ps(q_mid_rot + p);
            const __m256 v    = _mm256_loadu_ps(q_mid_rot + rp + p);
            const __m256 c_d  = _mm256_loadu_ps(cd_ptr + p);
            const __m256 s_d  = _mm256_loadu_ps(sd_ptr + p);

            const __m256 a_min = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(k_min_fp16 + p)));
            const __m256 a_max = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(k_max_fp16 + p)));
            const __m256 b_min = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(k_min_fp16 + rp + p)));
            const __m256 b_max = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(k_max_fp16 + rp + p)));

            const __m256 uc = _mm256_mul_ps(u, c_d);
            const __m256 vs = _mm256_mul_ps(v, s_d);
            const __m256 us = _mm256_mul_ps(u, s_d);
            const __m256 vc = _mm256_mul_ps(v, c_d);

            const __m256 u_plus  = _mm256_sub_ps(uc, vs);
            const __m256 u_minus = _mm256_add_ps(uc, vs);
            const __m256 v_plus  = _mm256_add_ps(us, vc);
            const __m256 v_minus = _mm256_sub_ps(vc, us);

            const __m256 rc    = _mm256_mul_ps(r, c_d);
            const __m256 neg_r = _mm256_sub_ps(vzero, r);
            const __m256 neg_u = _mm256_sub_ps(vzero, u);
            const __m256 neg_v = _mm256_sub_ps(vzero, v);

            const __m256 u_max = _mm256_blendv_ps(_mm256_max_ps(u_plus, u_minus), r,     _mm256_cmp_ps(u,     rc, _CMP_GE_OQ));
            const __m256 u_min = _mm256_blendv_ps(_mm256_min_ps(u_plus, u_minus), neg_r, _mm256_cmp_ps(neg_u, rc, _CMP_GE_OQ));
            const __m256 v_max = _mm256_blendv_ps(_mm256_max_ps(v_plus, v_minus), r,     _mm256_cmp_ps(v,     rc, _CMP_GE_OQ));
            const __m256 v_min = _mm256_blendv_ps(_mm256_min_ps(v_plus, v_minus), neg_r, _mm256_cmp_ps(neg_v, rc, _CMP_GE_OQ));

            const __m256 du = _mm256_max_ps(
                _mm256_max_ps(_mm256_mul_ps(u_min, a_min), _mm256_mul_ps(u_min, a_max)),
                _mm256_max_ps(_mm256_mul_ps(u_max, a_min), _mm256_mul_ps(u_max, a_max)));
            const __m256 dv = _mm256_max_ps(
                _mm256_max_ps(_mm256_mul_ps(v_min, b_min), _mm256_mul_ps(v_min, b_max)),
                _mm256_max_ps(_mm256_mul_ps(v_max, b_min), _mm256_mul_ps(v_max, b_max)));

            const __m256 env_c = _mm256_add_ps(du, dv);
            if (mb == 0) {
                vsum = _mm256_add_ps(vsum, env_c);
            } else {
                const __m256 rho = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(k_rho_fp16 + p)));
                vsum = _mm256_add_ps(vsum, _mm256_blendv_ps(env_c, _mm256_mul_ps(r, rho), fmsk));
            }
        }
        const __m128 lo = _mm256_castps256_ps128(vsum);
        const __m128 hi = _mm256_extractf128_ps(vsum, 1);
        __m128 s4 = _mm_add_ps(lo, hi);
        s4 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
        s4 = _mm_add_ss(s4, _mm_shuffle_ps(s4, s4, 1));
        acc += _mm_cvtss_f32(s4);

        for (; p < rp; ++p) {
            const auto& pt = trig_[p];
            const bool full = is_superblock ? pt.sb_full : pt.blk_full;
            if (full) {
                acc += q_pair_norm[p] * fp16_to_f32(k_rho_fp16[p]);
            } else {
                const float u = q_mid_rot[p];
                const float v = q_mid_rot[rp + p];
                const float r = q_pair_norm[p];
                const float c_d = is_superblock ? pt.cos_sb : pt.cos_blk;
                const float s_d = is_superblock ? pt.sin_sb : pt.sin_blk;
                const float u_p = u * c_d - v * s_d;
                const float u_m = u * c_d + v * s_d;
                const float v_p = u * s_d + v * c_d;
                const float v_m = v * c_d - u * s_d;
                const float rc  = r * c_d;
                const float u_max = (u >= rc)  ?  r : std::max(u_p, u_m);
                const float u_min = (-u >= rc) ? -r : std::min(u_p, u_m);
                const float v_max = (v >= rc)  ?  r : std::max(v_p, v_m);
                const float v_min = (-v >= rc) ? -r : std::min(v_p, v_m);
                const float a0 = fp16_to_f32(k_min_fp16[p]);
                const float a1 = fp16_to_f32(k_max_fp16[p]);
                const float b0 = fp16_to_f32(k_min_fp16[rp + p]);
                const float b1 = fp16_to_f32(k_max_fp16[rp + p]);
                acc += std::max(std::max(u_min * a0, u_min * a1), std::max(u_max * a0, u_max * a1));
                acc += std::max(std::max(v_min * b0, v_min * b1), std::max(v_max * b0, v_max * b1));
            }
        }
        const uint32_t non_rot_start = rp * 2u;
        if (non_rot_start < hd) {
            acc += score_box_upper_bound_simd(q_mid_rot + non_rot_start,
                                              k_min_fp16 + non_rot_start,
                                              k_max_fp16 + non_rot_start,
                                              hd - non_rot_start);
        }
        return acc;
    }
#elif defined(__aarch64__) || defined(__ARM_NEON)
    if (cfg_.rope_layout == RopeLayout::HalfSplit) {
        const float* cd_ptr   = is_superblock ? cos_sb_.data()       : cos_blk_.data();
        const float* sd_ptr   = is_superblock ? sin_sb_.data()       : sin_blk_.data();
        const float* fmsk_ptr = is_superblock ? full_mask_sb_.data() : full_mask_blk_.data();
        float32x4_t vsum = vdupq_n_f32(0.0f);
        uint32_t p = 0u;
        for (; p + 4u <= rp; p += 4u) {
            const float32x4_t r    = vld1q_f32(q_pair_norm + p);
            const uint32x4_t  fmsk = vreinterpretq_u32_f32(vld1q_f32(fmsk_ptr + p));
            const uint64x2_t  m64  = vreinterpretq_u64_u32(fmsk);
            const uint64_t    andm = vgetq_lane_u64(m64, 0) & vgetq_lane_u64(m64, 1);
            if (andm == ~0ull) {
                const float32x4_t rho = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(k_rho_fp16 + p)));
                vsum = vmlaq_f32(vsum, r, rho);
                continue;
            }
            const float32x4_t u   = vld1q_f32(q_mid_rot + p);
            const float32x4_t v   = vld1q_f32(q_mid_rot + rp + p);
            const float32x4_t c_d = vld1q_f32(cd_ptr + p);
            const float32x4_t s_d = vld1q_f32(sd_ptr + p);

            const float32x4_t a_min = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(k_min_fp16 + p)));
            const float32x4_t a_max = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(k_max_fp16 + p)));
            const float32x4_t b_min = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(k_min_fp16 + rp + p)));
            const float32x4_t b_max = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(k_max_fp16 + rp + p)));

            const float32x4_t uc = vmulq_f32(u, c_d);
            const float32x4_t vs = vmulq_f32(v, s_d);
            const float32x4_t us = vmulq_f32(u, s_d);
            const float32x4_t vc = vmulq_f32(v, c_d);

            const float32x4_t u_plus  = vsubq_f32(uc, vs);
            const float32x4_t u_minus = vaddq_f32(uc, vs);
            const float32x4_t v_plus  = vaddq_f32(us, vc);
            const float32x4_t v_minus = vsubq_f32(vc, us);

            const float32x4_t rc    = vmulq_f32(r, c_d);
            const float32x4_t neg_r = vnegq_f32(r);
            const float32x4_t neg_u = vnegq_f32(u);
            const float32x4_t neg_v = vnegq_f32(v);

            const float32x4_t u_max = vbslq_f32(vcgeq_f32(u,     rc), r,     vmaxq_f32(u_plus, u_minus));
            const float32x4_t u_min = vbslq_f32(vcgeq_f32(neg_u, rc), neg_r, vminq_f32(u_plus, u_minus));
            const float32x4_t v_max = vbslq_f32(vcgeq_f32(v,     rc), r,     vmaxq_f32(v_plus, v_minus));
            const float32x4_t v_min = vbslq_f32(vcgeq_f32(neg_v, rc), neg_r, vminq_f32(v_plus, v_minus));

            const float32x4_t du = vmaxq_f32(
                vmaxq_f32(vmulq_f32(u_min, a_min), vmulq_f32(u_min, a_max)),
                vmaxq_f32(vmulq_f32(u_max, a_min), vmulq_f32(u_max, a_max)));
            const float32x4_t dv = vmaxq_f32(
                vmaxq_f32(vmulq_f32(v_min, b_min), vmulq_f32(v_min, b_max)),
                vmaxq_f32(vmulq_f32(v_max, b_min), vmulq_f32(v_max, b_max)));

            const float32x4_t env_c = vaddq_f32(du, dv);
            const uint64_t orm = vgetq_lane_u64(m64, 0) | vgetq_lane_u64(m64, 1);
            if (orm == 0ull) {
                vsum = vaddq_f32(vsum, env_c);
            } else {
                const float32x4_t rho = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(k_rho_fp16 + p)));
                vsum = vaddq_f32(vsum, vbslq_f32(fmsk, vmulq_f32(r, rho), env_c));
            }
        }
#  if defined(__aarch64__)
        acc += vaddvq_f32(vsum);
#  else
        float tmp4[4];
        vst1q_f32(tmp4, vsum);
        acc += tmp4[0] + tmp4[1] + tmp4[2] + tmp4[3];
#  endif
        for (; p < rp; ++p) {
            const auto& pt = trig_[p];
            const bool full = is_superblock ? pt.sb_full : pt.blk_full;
            if (full) {
                acc += q_pair_norm[p] * fp16_to_f32(k_rho_fp16[p]);
            } else {
                const float u = q_mid_rot[p];
                const float v = q_mid_rot[rp + p];
                const float r = q_pair_norm[p];
                const float c_d = is_superblock ? pt.cos_sb : pt.cos_blk;
                const float s_d = is_superblock ? pt.sin_sb : pt.sin_blk;
                const float u_p = u * c_d - v * s_d;
                const float u_m = u * c_d + v * s_d;
                const float v_p = u * s_d + v * c_d;
                const float v_m = v * c_d - u * s_d;
                const float rc  = r * c_d;
                const float u_max = (u >= rc)  ?  r : std::max(u_p, u_m);
                const float u_min = (-u >= rc) ? -r : std::min(u_p, u_m);
                const float v_max = (v >= rc)  ?  r : std::max(v_p, v_m);
                const float v_min = (-v >= rc) ? -r : std::min(v_p, v_m);
                const float a0 = fp16_to_f32(k_min_fp16[p]);
                const float a1 = fp16_to_f32(k_max_fp16[p]);
                const float b0 = fp16_to_f32(k_min_fp16[rp + p]);
                const float b1 = fp16_to_f32(k_max_fp16[rp + p]);
                acc += std::max(std::max(u_min * a0, u_min * a1), std::max(u_max * a0, u_max * a1));
                acc += std::max(std::max(v_min * b0, v_min * b1), std::max(v_max * b0, v_max * b1));
            }
        }
        const uint32_t non_rot_start = rp * 2u;
        if (non_rot_start < hd) {
            acc += score_box_upper_bound_simd(q_mid_rot + non_rot_start,
                                              k_min_fp16 + non_rot_start,
                                              k_max_fp16 + non_rot_start,
                                              hd - non_rot_start);
        }
        return acc;
    }
#endif

    // Portable scalar / Interleaved path
    for (uint32_t p = 0u; p < rp; ++p) {
        const auto& pt  = trig_[p];
        const bool full = is_superblock ? pt.sb_full : pt.blk_full;
        if (full) {
            acc += q_pair_norm[p] * fp16_to_f32(k_rho_fp16[p]);
        } else {
            const uint32_t i0 = (cfg_.rope_layout == RopeLayout::HalfSplit) ? p : (2u * p);
            const uint32_t i1 = (cfg_.rope_layout == RopeLayout::HalfSplit) ? (p + rp) : (2u * p + 1u);
            const float u   = q_mid_rot[i0];
            const float v   = q_mid_rot[i1];
            const float r   = q_pair_norm[p];
            const float c_d = is_superblock ? pt.cos_sb : pt.cos_blk;
            const float s_d = is_superblock ? pt.sin_sb : pt.sin_blk;
            const float u_p = u * c_d - v * s_d;
            const float u_m = u * c_d + v * s_d;
            const float v_p = u * s_d + v * c_d;
            const float v_m = v * c_d - u * s_d;
            const float rc  = r * c_d;
            const float u_max = (u >= rc)  ?  r : std::max(u_p, u_m);
            const float u_min = (-u >= rc) ? -r : std::min(u_p, u_m);
            const float v_max = (v >= rc)  ?  r : std::max(v_p, v_m);
            const float v_min = (-v >= rc) ? -r : std::min(v_p, v_m);
            const float a0 = fp16_to_f32(k_min_fp16[i0]);
            const float a1 = fp16_to_f32(k_max_fp16[i0]);
            const float b0 = fp16_to_f32(k_min_fp16[i1]);
            const float b1 = fp16_to_f32(k_max_fp16[i1]);
            acc += std::max(std::max(u_min * a0, u_min * a1), std::max(u_max * a0, u_max * a1));
            acc += std::max(std::max(v_min * b0, v_min * b1), std::max(v_max * b0, v_max * b1));
        }
    }
    const uint32_t non_rot_start = rp * 2u;
    if (non_rot_start < hd) {
        acc += score_box_upper_bound_simd(q_mid_rot + non_rot_start,
                                          k_min_fp16 + non_rot_start,
                                          k_max_fp16 + non_rot_start,
                                          hd - non_rot_start);
    }
    return acc;
}

void HorizonBoundingBoxIndex::score_all_superblocks(const float* q_rope,
                                                    uint32_t kv_head,
                                                    std::vector<float>* out_scores) const {
    if (!out_scores) return;
    out_scores->assign(n_superblocks_, -1e30f);
    if (!q_rope || kv_head >= cfg_.n_kv_heads || n_superblocks_ == 0u) return;

    const auto& hd_data = heads_[kv_head];
    const uint32_t hd   = cfg_.head_dim;
    const uint32_t rp   = rope_pairs_;

    if (rp == 0u || cfg_.scoring_mode == RopeScoringMode::PreRopeDirect) {
        for (uint32_t sb = 0u; sb < n_superblocks_; ++sb) {
            if (!sb_valid_[sb]) continue;
            (*out_scores)[sb] = score_box_upper_bound_simd(
                q_rope,
                hd_data.sb_min.data() + static_cast<size_t>(sb) * hd,
                hd_data.sb_max.data() + static_cast<size_t>(sb) * hd,
                hd);
        }
        return;
    }

    const uint32_t sb_tokens = cfg_.block_tokens * cfg_.superblock_ratio;
    const float    sb_mid0   = 0.5f * static_cast<float>(sb_tokens - 1u);

    alignas(32) float q_cur[512];
    alignas(32) float q_norm[256];
    std::memcpy(q_cur, q_rope, hd * sizeof(float));
    apply_rope_vec(q_cur, hd, rp * 2u, cfg_.rope_theta, sb_mid0, cfg_.rope_layout, /*inverse=*/true);

    for (uint32_t p = 0u; p < rp; ++p) {
        const uint32_t i0 = (cfg_.rope_layout == RopeLayout::HalfSplit) ? p : (2u * p);
        const uint32_t i1 = (cfg_.rope_layout == RopeLayout::HalfSplit) ? (p + rp) : (2u * p + 1u);
        q_norm[p] = std::sqrt(q_cur[i0] * q_cur[i0] + q_cur[i1] * q_cur[i1]);
    }

    for (uint32_t sb = 0u; sb < n_superblocks_; ++sb) {
        if (sb > 0u) {
            if ((sb & 255u) == 0u) {
                // Periodic exact re-sync using precomputed inv_freq (zero pow() calls!)
                const float pos = static_cast<float>(sb * sb_tokens) + sb_mid0;
                for (uint32_t p = 0u; p < rp; ++p) {
                    if (trig_[p].sb_full) continue;
                    const uint32_t i0 = (cfg_.rope_layout == RopeLayout::HalfSplit) ? p : (2u * p);
                    const uint32_t i1 = (cfg_.rope_layout == RopeLayout::HalfSplit) ? (p + rp) : (2u * p + 1u);
                    const float ang = -pos * trig_[p].inv_freq;
                    const float c = std::cos(ang);
                    const float s = std::sin(ang);
                    const float x0 = q_rope[i0], x1 = q_rope[i1];
                    q_cur[i0] = x0 * c - x1 * s;
                    q_cur[i1] = x0 * s + x1 * c;
                }
            } else {
                // Vectorized pure FMA recurrence: q_cur = R(-sb_tokens) q_cur (zero sin/cos calls!)
                uint32_t p = 0u;
#if defined(__AVX2__)
                if (cfg_.rope_layout == RopeLayout::HalfSplit) {
                    const float* sc = step_sb_c_.data();
                    const float* ss = step_sb_s_.data();
                    for (; p + 8u <= rp; p += 8u) {
                        const __m256 u = _mm256_loadu_ps(q_cur + p);
                        const __m256 v = _mm256_loadu_ps(q_cur + rp + p);
                        const __m256 c = _mm256_loadu_ps(sc + p);
                        const __m256 s = _mm256_loadu_ps(ss + p);
                        _mm256_storeu_ps(q_cur + p,      _mm256_sub_ps(_mm256_mul_ps(u, c), _mm256_mul_ps(v, s)));
                        _mm256_storeu_ps(q_cur + rp + p, _mm256_add_ps(_mm256_mul_ps(u, s), _mm256_mul_ps(v, c)));
                    }
                }
#elif defined(__aarch64__) || defined(__ARM_NEON)
                if (cfg_.rope_layout == RopeLayout::HalfSplit) {
                    const float* sc = step_sb_c_.data();
                    const float* ss = step_sb_s_.data();
                    for (; p + 4u <= rp; p += 4u) {
                        const float32x4_t u = vld1q_f32(q_cur + p);
                        const float32x4_t v = vld1q_f32(q_cur + rp + p);
                        const float32x4_t c = vld1q_f32(sc + p);
                        const float32x4_t s = vld1q_f32(ss + p);
                        vst1q_f32(q_cur + p,      vmlsq_f32(vmulq_f32(u, c), v, s));
                        vst1q_f32(q_cur + rp + p, vmlaq_f32(vmulq_f32(u, s), v, c));
                    }
                }
#endif
                for (; p < rp; ++p) {
                    const uint32_t i0 = (cfg_.rope_layout == RopeLayout::HalfSplit) ? p : (2u * p);
                    const uint32_t i1 = (cfg_.rope_layout == RopeLayout::HalfSplit) ? (p + rp) : (2u * p + 1u);
                    const float u = q_cur[i0];
                    const float v = q_cur[i1];
                    const float c = step_sb_c_[p];
                    const float s = step_sb_s_[p];
                    q_cur[i0] = u * c - v * s;
                    q_cur[i1] = u * s + v * c;
                }
            }
        }
        if (!sb_valid_[sb]) continue;
        (*out_scores)[sb] = score_single_box_rope(
            q_cur, q_norm,
            hd_data.sb_min.data() + static_cast<size_t>(sb) * hd,
            hd_data.sb_max.data() + static_cast<size_t>(sb) * hd,
            hd_data.sb_rho.data() + static_cast<size_t>(sb) * rp,
            /*is_superblock=*/true);
    }
}

std::vector<ScoredBlock> HorizonBoundingBoxIndex::select_top_k_blocks(const float* q_rope,
                                                                      uint32_t kv_head,
                                                                      uint32_t top_k,
                                                                      uint32_t max_block_exclusive,
                                                                      TopKQueryStats* out_stats) const {
    const auto t0 = std::chrono::steady_clock::now();
    std::vector<ScoredBlock> result;
    if (!q_rope || kv_head >= cfg_.n_kv_heads || top_k == 0u || n_blocks_ == 0u) {
        if (out_stats) *out_stats = TopKQueryStats{};
        return result;
    }

    const uint32_t blk_limit = (max_block_exclusive == 0u) ? n_blocks_ : std::min(max_block_exclusive, n_blocks_);
    if (blk_limit == 0u) {
        if (out_stats) *out_stats = TopKQueryStats{};
        return result;
    }
    const uint32_t sb_limit = (blk_limit + cfg_.superblock_ratio - 1u) / cfg_.superblock_ratio;

    // Step 1: Score all superblocks via SIMD
    std::vector<float> sb_scores;
    score_all_superblocks(q_rope, kv_head, &sb_scores);
    const auto t1 = std::chrono::steady_clock::now();

    // Max-heap over superblocks for best-first branch-and-bound
    struct SbCand {
        float    score;
        uint32_t sb_idx;
        bool operator<(const SbCand& o) const noexcept {
            return score != o.score ? (score < o.score) : (sb_idx > o.sb_idx);
        }
    };
    std::vector<SbCand> sb_heap;
    sb_heap.reserve(sb_limit);
    for (uint32_t sb = 0u; sb < sb_limit; ++sb) {
        if (sb_valid_[sb]) sb_heap.push_back(SbCand{sb_scores[sb], sb});
    }
    std::make_heap(sb_heap.begin(), sb_heap.end());

    // Min-heap of top-K block candidates (smallest score on top for O(log K) pruning threshold)
    struct BlkMinCmp {
        bool operator()(const ScoredBlock& a, const ScoredBlock& b) const noexcept {
            return a.upper_score != b.upper_score ? (a.upper_score > b.upper_score)
                                                  : (a.block_index < b.block_index);
        }
    };
    std::vector<ScoredBlock> topk_heap;
    topk_heap.reserve(top_k + 1u);

    const auto&    hd_data = heads_[kv_head];
    const uint32_t hd      = cfg_.head_dim;
    const uint32_t rp      = rope_pairs_;
    const bool     use_rope = (rp > 0u && cfg_.scoring_mode != RopeScoringMode::PreRopeDirect);
    const float    blk_mid0 = 0.5f * static_cast<float>(cfg_.block_tokens - 1u);

    alignas(32) float q_blk[512];
    alignas(32) float q_norm[256];
    if (use_rope) {
        for (uint32_t p = 0u; p < rp; ++p) {
            const uint32_t i0 = (cfg_.rope_layout == RopeLayout::HalfSplit) ? p : (2u * p);
            const uint32_t i1 = (cfg_.rope_layout == RopeLayout::HalfSplit) ? (p + rp) : (2u * p + 1u);
            q_norm[p] = std::sqrt(q_rope[i0] * q_rope[i0] + q_rope[i1] * q_rope[i1]);
        }
    }

    uint32_t expanded_sb   = 0u;
    uint32_t scored_blocks = 0u;

    while (!sb_heap.empty()) {
        const SbCand top_sb = sb_heap.front();
        // Exact branch-and-bound pruning: if superblock upper bound <= K-th best block score, done!
        if (topk_heap.size() >= top_k && top_sb.score <= topk_heap.front().upper_score) {
            break;
        }
        std::pop_heap(sb_heap.begin(), sb_heap.end());
        sb_heap.pop_back();
        ++expanded_sb;

        const uint32_t b_start = top_sb.sb_idx * cfg_.superblock_ratio;
        const uint32_t b_end   = std::min(blk_limit, b_start + cfg_.superblock_ratio);

        if (use_rope) {
            std::memcpy(q_blk, q_rope, hd * sizeof(float));
            apply_rope_vec(q_blk, hd, rp * 2u, cfg_.rope_theta,
                           static_cast<float>(b_start * cfg_.block_tokens) + blk_mid0,
                           cfg_.rope_layout, /*inverse=*/true);
        }

        for (uint32_t b = b_start; b < b_end; ++b) {
            if (use_rope && b > b_start) {
                for (uint32_t p = 0u; p < rp; ++p) {
                    const uint32_t i0 = (cfg_.rope_layout == RopeLayout::HalfSplit) ? p : (2u * p);
                    const uint32_t i1 = (cfg_.rope_layout == RopeLayout::HalfSplit) ? (p + rp) : (2u * p + 1u);
                    const float u = q_blk[i0];
                    const float v = q_blk[i1];
                    const float c = trig_[p].step_blk_c;
                    const float s = trig_[p].step_blk_s;
                    q_blk[i0] = u * c - v * s;
                    q_blk[i1] = u * s + v * c;
                }
            }
            if (!block_valid_[b]) continue;
            ++scored_blocks;

            const float score = use_rope
                ? score_single_box_rope(
                      q_blk, q_norm,
                      hd_data.blk_min.data() + static_cast<size_t>(b) * hd,
                      hd_data.blk_max.data() + static_cast<size_t>(b) * hd,
                      hd_data.blk_rho.data() + static_cast<size_t>(b) * rp,
                      /*is_superblock=*/false)
                : score_box_upper_bound_simd(
                      q_rope,
                      hd_data.blk_min.data() + static_cast<size_t>(b) * hd,
                      hd_data.blk_max.data() + static_cast<size_t>(b) * hd,
                      hd);

            if (topk_heap.size() < top_k) {
                topk_heap.push_back(ScoredBlock{b, score});
                std::push_heap(topk_heap.begin(), topk_heap.end(), BlkMinCmp{});
            } else if (score > topk_heap.front().upper_score) {
                std::pop_heap(topk_heap.begin(), topk_heap.end(), BlkMinCmp{});
                topk_heap.back() = ScoredBlock{b, score};
                std::push_heap(topk_heap.begin(), topk_heap.end(), BlkMinCmp{});
            }
        }
    }

    std::sort(topk_heap.begin(), topk_heap.end(), [](const ScoredBlock& a, const ScoredBlock& b) {
        return a.upper_score != b.upper_score ? (a.upper_score > b.upper_score)
                                              : (a.block_index < b.block_index);
    });

    const auto t2 = std::chrono::steady_clock::now();
    if (out_stats) {
        out_stats->total_superblocks    = sb_limit;
        out_stats->expanded_superblocks = expanded_sb;
        out_stats->scored_blocks        = scored_blocks;
        out_stats->superblock_scan_us   = std::chrono::duration<double, std::micro>(t1 - t0).count();
        out_stats->total_select_us      = std::chrono::duration<double, std::micro>(t2 - t0).count();
    }
    return topk_heap;
}

std::vector<ScoredBlock> HorizonBoundingBoxIndex::select_top_k_blocks_gqa(const float* q_heads_rope,
                                                                          uint32_t n_group_heads,
                                                                          uint32_t kv_head,
                                                                          uint32_t top_k,
                                                                          uint32_t max_block_exclusive,
                                                                          TopKQueryStats* out_stats) const {
    if (!q_heads_rope || n_group_heads == 0u || top_k == 0u) return {};
    if (n_group_heads == 1u) {
        return select_top_k_blocks(q_heads_rope, kv_head, top_k, max_block_exclusive, out_stats);
    }

    std::unordered_map<uint32_t, float> best_by_blk;
    TopKQueryStats agg{};
    for (uint32_t g = 0u; g < n_group_heads; ++g) {
        TopKQueryStats st{};
        auto sub = select_top_k_blocks(q_heads_rope + static_cast<size_t>(g) * cfg_.head_dim,
                                       kv_head, top_k, max_block_exclusive, &st);
        agg.total_superblocks     = std::max(agg.total_superblocks, st.total_superblocks);
        agg.expanded_superblocks += st.expanded_superblocks;
        agg.scored_blocks        += st.scored_blocks;
        agg.superblock_scan_us   += st.superblock_scan_us;
        agg.total_select_us      += st.total_select_us;
        for (const auto& sb : sub) {
            auto it = best_by_blk.find(sb.block_index);
            if (it == best_by_blk.end() || sb.upper_score > it->second) {
                best_by_blk[sb.block_index] = sb.upper_score;
            }
        }
    }

    std::vector<ScoredBlock> merged;
    merged.reserve(best_by_blk.size());
    for (const auto& kv : best_by_blk) merged.push_back(ScoredBlock{kv.first, kv.second});
    std::sort(merged.begin(), merged.end(), [](const ScoredBlock& a, const ScoredBlock& b) {
        return a.upper_score != b.upper_score ? (a.upper_score > b.upper_score)
                                              : (a.block_index < b.block_index);
    });
    if (merged.size() > top_k) merged.resize(top_k);
    if (out_stats) *out_stats = agg;
    return merged;
}

const uint16_t* HorizonBoundingBoxIndex::block_k_min_fp16(uint32_t kv_head) const noexcept {
    return (kv_head < heads_.size() && !heads_[kv_head].blk_min.empty()) ? heads_[kv_head].blk_min.data() : nullptr;
}
const uint16_t* HorizonBoundingBoxIndex::block_k_max_fp16(uint32_t kv_head) const noexcept {
    return (kv_head < heads_.size() && !heads_[kv_head].blk_max.empty()) ? heads_[kv_head].blk_max.data() : nullptr;
}
const uint16_t* HorizonBoundingBoxIndex::superblock_k_min_fp16(uint32_t kv_head) const noexcept {
    return (kv_head < heads_.size() && !heads_[kv_head].sb_min.empty()) ? heads_[kv_head].sb_min.data() : nullptr;
}
const uint16_t* HorizonBoundingBoxIndex::superblock_k_max_fp16(uint32_t kv_head) const noexcept {
    return (kv_head < heads_.size() && !heads_[kv_head].sb_max.empty()) ? heads_[kv_head].sb_max.data() : nullptr;
}

// ============================================================================
// Phase 2: HorizonNvmePagePool (Async/Direct IO + Pinned RAM LRU + Double Buffer)
// ============================================================================

struct HorizonNvmePagePool::PrefetchSlot {
    std::mutex                   mtx;
    std::condition_variable      cv_req;
    std::condition_variable      cv_done;
    std::vector<ColdPageRequest> pending;
    std::vector<CachedColdPage>  completed;
    bool                         has_work = false;
    bool                         busy     = false;
    bool                         stop     = false;
    std::thread                  worker;
};

HorizonNvmePagePool::HorizonNvmePagePool(HorizonPoolConfig cfg) : cfg_(cfg) {
    for (int s = 0; s < 2; ++s) {
        slots_[s] = std::make_unique<PrefetchSlot>();
        PrefetchSlot* slot = slots_[s].get();
        slot->worker = std::thread([this, slot]() {
            for (;;) {
                std::vector<ColdPageRequest> batch;
                {
                    std::unique_lock<std::mutex> lk(slot->mtx);
                    slot->cv_req.wait(lk, [slot]() { return slot->stop || slot->has_work; });
                    if (slot->stop) break;
                    batch.swap(slot->pending);
                    slot->has_work = false;
                }
                std::vector<CachedColdPage> out;
                out.reserve(batch.size());
                for (const auto& req : batch) {
                    out.push_back(this->load_single_page(req));
                }
                {
                    std::lock_guard<std::mutex> lk(slot->mtx);
                    slot->completed.swap(out);
                    slot->busy = false;
                }
                slot->cv_done.notify_all();
            }
        });
    }
}

HorizonNvmePagePool::~HorizonNvmePagePool() {
    for (int s = 0; s < 2; ++s) {
        if (!slots_[s]) continue;
        {
            std::lock_guard<std::mutex> lk(slots_[s]->mtx);
            slots_[s]->stop = true;
        }
        slots_[s]->cv_req.notify_all();
        if (slots_[s]->worker.joinable()) slots_[s]->worker.join();
    }
    clear_ram_cache();
}

void HorizonNvmePagePool::attach_kv_store(Glckv2PageStore* store) noexcept {
    kv_store_ = store;
}

void HorizonNvmePagePool::register_cold_blob(const ColdPageKey& key,
                                             const std::string& path,
                                             uint64_t file_offset,
                                             uint64_t byte_length) {
    std::lock_guard<std::mutex> lk(blob_mutex_);
    ColdPageRequest req{};
    req.key         = key;
    req.path        = path;
    req.file_offset = file_offset;
    req.byte_length = byte_length;
    registered_blobs_[key] = std::move(req);
}

StorageProbeResult HorizonNvmePagePool::probe_and_gate(const std::string& dir, const StorageProbeConfig& cfg) {
    StorageProbeResult res{};

    // Deterministic simulation path for SATA/HDD auto-gate testing
    if (cfg.simulated_seq_mb_s > 0.0 || cfg.simulated_rand_mb_s > 0.0) {
        res.ok               = true;
        res.seq_read_mb_s    = cfg.simulated_seq_mb_s;
        res.rand_read_mb_s   = cfg.simulated_rand_mb_s;
        res.avg_rand_us      = (cfg.simulated_rand_mb_s > 0.0)
                             ? ((static_cast<double>(cfg.random_page_bytes) / (1024.0 * 1024.0)) / cfg.simulated_rand_mb_s * 1e6)
                             : 1e6;
        res.passed_auto_gate = (res.seq_read_mb_s >= cfg.min_seq_read_mb_s) &&
                               (res.rand_read_mb_s >= cfg.min_rand_read_mb_s);
        res.reason           = res.passed_auto_gate
                             ? "Simulated storage meets NVMe throughput floor"
                             : "Simulated storage below NVMe floor (auto-disabled sparse NVMe paging)";
        set_paging_enabled(res.passed_auto_gate);
        return res;
    }

    std::error_code ec;
    fs::create_directories(dir, ec);
    const size_t probe_bytes = static_cast<size_t>(align_up_u64(std::max<size_t>(cfg.probe_file_bytes, 64u * 1024u), kGlckv2AlignBytes));
    const size_t page_bytes  = static_cast<size_t>(align_up_u64(std::max<size_t>(cfg.random_page_bytes, kGlckv2AlignBytes), kGlckv2AlignBytes));
    const std::string probe_path = (fs::path(dir) / ".horizon_storage_probe.bin").string();

    AlignedBuffer wbuf(probe_bytes, kGlckv2AlignBytes);
    if (wbuf.empty()) {
        res.reason = "Failed to allocate probe buffer";
        set_paging_enabled(false);
        return res;
    }
    for (size_t i = 0u; i < probe_bytes; i += 4096u) {
        wbuf.data()[i] = static_cast<uint8_t>((i >> 12u) & 0xFFu);
    }

    std::string io_err;
    if (!Glckv2PageStore::write_file_aligned(probe_path, wbuf.data(), probe_bytes, cfg.use_direct_io, &io_err)) {
        res.reason = "Storage probe write failed: " + io_err;
        set_paging_enabled(false);
        return res;
    }

    // Sequential read measurement
    AlignedBuffer rbuf;
    const auto ts0 = std::chrono::steady_clock::now();
    const bool seq_ok = read_file_async_direct(probe_path, 0ull, probe_bytes, &rbuf, &io_err);
    const auto ts1 = std::chrono::steady_clock::now();
    if (!seq_ok) {
        fs::remove(probe_path, ec);
        res.reason = "Storage probe sequential read failed: " + io_err;
        set_paging_enabled(false);
        return res;
    }
    const double seq_sec = std::max(1e-6, std::chrono::duration<double>(ts1 - ts0).count());
    res.seq_read_mb_s    = (static_cast<double>(probe_bytes) / (1024.0 * 1024.0)) / seq_sec;

    // Random 26-28 KiB 4K-aligned page reads
    const uint32_t n_reads = std::max(1u, cfg.random_reads);
    const uint64_t n_slots = std::max<uint64_t>(1ull, (probe_bytes - page_bytes) / kGlckv2AlignBytes);
    uint64_t lcg = 0x9E3779B97F4A7C15ull;

    const auto tr0 = std::chrono::steady_clock::now();
    for (uint32_t i = 0u; i < n_reads; ++i) {
        lcg = lcg * 6364136223846793005ull + 1442695040888963407ull;
        const uint64_t off = ((lcg >> 16u) % n_slots) * kGlckv2AlignBytes;
        AlignedBuffer pbuf;
        if (!read_file_async_direct(probe_path, off, page_bytes, &pbuf, &io_err)) {
            fs::remove(probe_path, ec);
            res.reason = "Storage probe random read failed: " + io_err;
            set_paging_enabled(false);
            return res;
        }
    }
    const auto tr1 = std::chrono::steady_clock::now();
    fs::remove(probe_path, ec);

    const double rand_sec = std::max(1e-6, std::chrono::duration<double>(tr1 - tr0).count());
    res.rand_read_mb_s    = (static_cast<double>(n_reads) * static_cast<double>(page_bytes) / (1024.0 * 1024.0)) / rand_sec;
    res.avg_rand_us       = (rand_sec * 1e6) / static_cast<double>(n_reads);
    res.ok                = true;
    res.passed_auto_gate  = (res.seq_read_mb_s >= cfg.min_seq_read_mb_s) &&
                            (res.rand_read_mb_s >= cfg.min_rand_read_mb_s);
    res.reason            = res.passed_auto_gate
                          ? "Storage meets NVMe throughput floor"
                          : "Storage below NVMe throughput floor (auto-disabled sparse NVMe paging)";
    set_paging_enabled(res.passed_auto_gate);
    return res;
}

bool HorizonNvmePagePool::read_file_async_direct(const std::string& path,
                                                 uint64_t offset,
                                                 size_t bytes,
                                                 AlignedBuffer* out_buf,
                                                 std::string* err) const {
    if (!out_buf) return false;

#if defined(_WIN32)
    // Windows Overlapped + FILE_FLAG_NO_BUFFERING with automatic buffered fallback
    const std::wstring wpath = utf8_to_wide(path);
    const bool try_direct = cfg_.use_direct_io && ((offset % kGlckv2AlignBytes) == 0u) &&
                            (bytes == 0u || (bytes % kGlckv2AlignBytes) == 0u);
    DWORD flags = FILE_FLAG_OVERLAPPED | (try_direct ? FILE_FLAG_NO_BUFFERING : 0u);
    HANDLE h = CreateFileW(wpath.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, flags, nullptr);
    if (h == INVALID_HANDLE_VALUE && try_direct) {
        h = CreateFileW(wpath.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_FLAG_OVERLAPPED, nullptr);
    }
    if (h == INVALID_HANDLE_VALUE) {
        if (err) *err = "Overlapped CreateFileW failed: " + path;
        return false;
    }
    LARGE_INTEGER fsz{};
    if (!GetFileSizeEx(h, &fsz) || fsz.QuadPart <= 0) {
        CloseHandle(h);
        if (err) *err = "GetFileSizeEx failed: " + path;
        return false;
    }
    const uint64_t file_size = static_cast<uint64_t>(fsz.QuadPart);
    const size_t to_read = (bytes == 0u) ? static_cast<size_t>(file_size - std::min(offset, file_size)) : bytes;
    if (to_read == 0u || offset + to_read > file_size) {
        CloseHandle(h);
        if (err) *err = "Overlapped read range out of bounds";
        return false;
    }
    if (try_direct && (to_read % kGlckv2AlignBytes) != 0u) {
        CloseHandle(h);
        h = CreateFileW(wpath.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_FLAG_OVERLAPPED, nullptr);
        if (h == INVALID_HANDLE_VALUE) return false;
    }
    if (!out_buf->allocate(to_read, kGlckv2AlignBytes)) {
        CloseHandle(h);
        return false;
    }

    HANDLE ev = CreateEventW(nullptr, TRUE, FALSE, nullptr);
    if (!ev) {
        CloseHandle(h);
        return false;
    }

    size_t read_total = 0u;
    bool ok = true;
    while (read_total < to_read) {
        ResetEvent(ev);
        OVERLAPPED ov{};
        const uint64_t cur_off = offset + read_total;
        ov.Offset     = static_cast<DWORD>(cur_off & 0xFFFFFFFFull);
        ov.OffsetHigh = static_cast<DWORD>((cur_off >> 32u) & 0xFFFFFFFFull);
        ov.hEvent     = ev;

        const DWORD chunk = static_cast<DWORD>(std::min<size_t>(to_read - read_total, 64u * 1024u * 1024u));
        DWORD got = 0u;
        const BOOL r = ReadFile(h, out_buf->data() + read_total, chunk, &got, &ov);
        if (!r) {
            const DWORD gle = GetLastError();
            if (gle == ERROR_IO_PENDING) {
                if (!GetOverlappedResult(h, &ov, &got, TRUE) || got == 0u) {
                    ok = false;
                    if (err) *err = "GetOverlappedResult failed";
                    break;
                }
            } else {
                ok = false;
                if (err) *err = "Overlapped ReadFile failed";
                break;
            }
        } else if (got == 0u) {
            ok = false;
            break;
        }
        read_total += got;
    }
    CloseHandle(ev);
    CloseHandle(h);
    return ok;
#elif defined(__linux__) && defined(STRIX_HAS_IO_URING)
    // Optional Linux io_uring path when compiled with liburing
    const bool try_direct = cfg_.use_direct_io && ((offset % kGlckv2AlignBytes) == 0u) &&
                            (bytes == 0u || (bytes % kGlckv2AlignBytes) == 0u);
    int fd = ::open(path.c_str(), O_RDONLY | (try_direct ? O_DIRECT : 0));
    if (fd < 0 && try_direct) fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) return false;
    struct stat st{};
    if (::fstat(fd, &st) != 0 || st.st_size <= 0) { ::close(fd); return false; }
    const uint64_t file_size = static_cast<uint64_t>(st.st_size);
    const size_t to_read = (bytes == 0u) ? static_cast<size_t>(file_size - std::min(offset, file_size)) : bytes;
    if (to_read == 0u || offset + to_read > file_size || !out_buf->allocate(to_read, kGlckv2AlignBytes)) {
        ::close(fd);
        return false;
    }
    struct io_uring ring{};
    if (io_uring_queue_init(4, &ring, 0) == 0) {
        struct io_uring_sqe* sqe = io_uring_get_sqe(&ring);
        io_uring_prep_read(sqe, fd, out_buf->data(), static_cast<unsigned>(to_read), offset);
        io_uring_submit(&ring);
        struct io_uring_cqe* cqe = nullptr;
        const int rc = io_uring_wait_cqe(&ring, &cqe);
        const bool ok = (rc == 0 && cqe && cqe->res == static_cast<int>(to_read));
        if (cqe) io_uring_cqe_seen(&ring, cqe);
        io_uring_queue_exit(&ring);
        ::close(fd);
        if (ok) return true;
    } else {
        ::close(fd);
    }
    return Glckv2PageStore::read_file_aligned(path, offset, bytes, cfg_.use_direct_io, out_buf, err);
#else
    // Linux pread + O_DIRECT (fallback buffered) / macOS pread + F_NOCACHE
    return Glckv2PageStore::read_file_aligned(path, offset, bytes, cfg_.use_direct_io, out_buf, err);
#endif
}

std::shared_ptr<AlignedBuffer> HorizonNvmePagePool::lookup_ram_cache(const ColdPageKey& key) {
    std::lock_guard<std::mutex> lk(cache_mutex_);
    auto it = ram_map_.find(key);
    if (it == ram_map_.end()) return nullptr;
    ram_lru_.splice(ram_lru_.begin(), ram_lru_, it->second);
    return it->second->buf;
}

void HorizonNvmePagePool::insert_ram_cache(const ColdPageKey& key, std::shared_ptr<AlignedBuffer> buf) {
    if (!buf || buf->empty() || cfg_.ram_cache_bytes == 0ull) return;
    const size_t bytes = buf->size();
    if (bytes > cfg_.ram_cache_bytes) return;

    if (cfg_.pin_ram_cache) {
#if defined(_WIN32)
        (void)VirtualLock(buf->data(), bytes);
#else
        (void)::mlock(buf->data(), bytes);
#endif
    }

    std::lock_guard<std::mutex> lk(cache_mutex_);
    auto it = ram_map_.find(key);
    if (it != ram_map_.end()) {
        ram_lru_.splice(ram_lru_.begin(), ram_lru_, it->second);
        return;
    }
    while (!ram_lru_.empty() && (ram_used_bytes_ + bytes > cfg_.ram_cache_bytes)) {
        const RamLruNode& victim = ram_lru_.back();
        if (cfg_.pin_ram_cache && victim.buf && !victim.buf->empty()) {
#if defined(_WIN32)
            (void)VirtualUnlock(victim.buf->data(), victim.bytes);
#else
            (void)::munlock(victim.buf->data(), victim.bytes);
#endif
        }
        ram_used_bytes_ = (ram_used_bytes_ >= victim.bytes) ? (ram_used_bytes_ - victim.bytes) : 0ull;
        ram_map_.erase(victim.key);
        ram_lru_.pop_back();
        stat_evictions_.fetch_add(1ull, std::memory_order_relaxed);
    }
    ram_lru_.push_front(RamLruNode{key, std::move(buf), bytes});
    ram_map_[key] = ram_lru_.begin();
    ram_used_bytes_ += bytes;
}

CachedColdPage HorizonNvmePagePool::load_single_page(const ColdPageRequest& req) {
    CachedColdPage out{};
    out.key = req.key;

    if (!paging_enabled_.load(std::memory_order_acquire)) {
        out.status = Glckv2Status::IoError;
        out.error  = "Sparse NVMe paging auto-disabled by storage throughput gate";
        return out;
    }

    // 1. Check aligned host RAM LRU cache first
    if (auto cached = lookup_ram_cache(req.key)) {
        stat_hits_.fetch_add(1ull, std::memory_order_relaxed);
        stat_ram_bytes_.fetch_add(cached->size(), std::memory_order_relaxed);
        out.buffer         = std::move(cached);
        out.from_ram_cache = true;
        out.status         = Glckv2Status::Ok;
        return out;
    }

    stat_misses_.fetch_add(1ull, std::memory_order_relaxed);

    // 2. Resolve path / offset / length
    std::string path   = req.path;
    uint64_t    offset = req.file_offset;
    uint64_t    length = req.byte_length;

    if (path.empty()) {
        {
            std::lock_guard<std::mutex> lk(blob_mutex_);
            auto it = registered_blobs_.find(req.key);
            if (it != registered_blobs_.end()) {
                path   = it->second.path;
                offset = it->second.file_offset;
                length = it->second.byte_length;
            }
        }
        if (path.empty() && req.key.domain_id == kColdDomainKvPage && kv_store_ != nullptr) {
            path   = kv_store_->page_path(req.key.layer_index, req.key.page_index);
            offset = 0ull;
            length = 0ull;
        }
    }
    if (path.empty()) {
        out.status = Glckv2Status::NotFound;
        out.error  = "No path registered for cold page key";
        return out;
    }

    auto buf = std::make_shared<AlignedBuffer>();
    std::string io_err;
    if (!read_file_async_direct(path, offset, static_cast<size_t>(length), buf.get(), &io_err)) {
        out.status = Glckv2Status::IoError;
        out.error  = io_err;
        return out;
    }

    // Fail-closed GLCKV2 verification for KV pages when enabled
    if (cfg_.validate_glckv2 && req.key.domain_id == kColdDomainKvPage) {
        const std::array<uint8_t, 32>* compat = kv_store_ ? &kv_store_->compat_hash() : nullptr;
        std::string verr;
        const Glckv2Status vst = parse_and_validate_glckv2_page(buf->data(), buf->size(), compat, nullptr, &verr);
        if (vst != Glckv2Status::Ok) {
            out.status = vst;
            out.error  = verr;
            return out;
        }
    }

    stat_disk_reads_.fetch_add(1ull, std::memory_order_relaxed);
    stat_disk_bytes_.fetch_add(buf->size(), std::memory_order_relaxed);
    insert_ram_cache(req.key, buf);

    out.buffer         = std::move(buf);
    out.from_ram_cache = false;
    out.status         = Glckv2Status::Ok;
    return out;
}

CachedColdPage HorizonNvmePagePool::read_page(const ColdPageRequest& req) {
    return load_single_page(req);
}

bool HorizonNvmePagePool::submit_prefetch(uint32_t slot_id, std::vector<ColdPageRequest> requests) {
    if (slot_id >= 2u || !slots_[slot_id]) return false;
    PrefetchSlot* slot = slots_[slot_id].get();
    {
        std::unique_lock<std::mutex> lk(slot->mtx);
        slot->cv_done.wait(lk, [slot]() { return !slot->busy; });
        slot->pending   = std::move(requests);
        slot->completed.clear();
        slot->has_work  = true;
        slot->busy      = true;
    }
    stat_prefetch_batches_.fetch_add(1ull, std::memory_order_relaxed);
    slot->cv_req.notify_one();
    return true;
}

std::vector<CachedColdPage> HorizonNvmePagePool::wait_prefetch(uint32_t slot_id) {
    if (slot_id >= 2u || !slots_[slot_id]) return {};
    PrefetchSlot* slot = slots_[slot_id].get();
    std::unique_lock<std::mutex> lk(slot->mtx);
    slot->cv_done.wait(lk, [slot]() { return !slot->busy; });
    std::vector<CachedColdPage> out;
    out.swap(slot->completed);
    return out;
}

void HorizonNvmePagePool::clear_ram_cache() {
    std::lock_guard<std::mutex> lk(cache_mutex_);
    if (cfg_.pin_ram_cache) {
        for (const auto& node : ram_lru_) {
            if (node.buf && !node.buf->empty()) {
#if defined(_WIN32)
                (void)VirtualUnlock(node.buf->data(), node.bytes);
#else
                (void)::munlock(node.buf->data(), node.bytes);
#endif
            }
        }
    }
    ram_lru_.clear();
    ram_map_.clear();
    ram_used_bytes_ = 0ull;
}

HorizonPoolStats HorizonNvmePagePool::stats() const noexcept {
    HorizonPoolStats s{};
    {
        std::lock_guard<std::mutex> lk(cache_mutex_);
        s.ram_cache_bytes_used = ram_used_bytes_;
    }
    s.ram_cache_capacity = cfg_.ram_cache_bytes;
    s.cache_hits         = stat_hits_.load(std::memory_order_relaxed);
    s.cache_misses       = stat_misses_.load(std::memory_order_relaxed);
    s.cache_evictions    = stat_evictions_.load(std::memory_order_relaxed);
    s.disk_reads         = stat_disk_reads_.load(std::memory_order_relaxed);
    s.disk_bytes_read    = stat_disk_bytes_.load(std::memory_order_relaxed);
    s.ram_bytes_served   = stat_ram_bytes_.load(std::memory_order_relaxed);
    s.prefetch_batches   = stat_prefetch_batches_.load(std::memory_order_relaxed);
    s.paging_enabled     = paging_enabled_.load(std::memory_order_acquire);
    return s;
}

// ============================================================================
// Exact CPU 3-Bit TurboQuant Codec + LeanAttention Stream-K Merge
// ============================================================================

bool tq3_encode_kv_cpu(const float* k_f32,
                       const float* v_f32,
                       uint32_t token_count,
                       uint32_t n_kv_heads,
                       uint32_t head_dim,
                       uint32_t* out_k_packed,
                       uint32_t* out_v_packed) noexcept {
    if (!k_f32 || !v_f32 || !out_k_packed || !out_v_packed ||
        token_count == 0u || n_kv_heads == 0u || !is_valid_tq3_head_dim(head_dim)) {
        return false;
    }

    const uint32_t blocks32   = head_dim >> 5u;
    const uint32_t n_mse_w    = head_dim >> 4u;
    const uint32_t slot_words = 1u + 3u * blocks32;
    const float    sqrt_d     = std::sqrt(static_cast<float>(head_dim));
    const float    inv_sqrt_d = 1.0f / sqrt_d;

    float buf[512];
    for (uint32_t tok = 0u; tok < token_count; ++tok) {
        for (uint32_t kvh = 0u; kvh < n_kv_heads; ++kvh) {
            const size_t in_off  = (static_cast<size_t>(tok) * n_kv_heads + kvh) * head_dim;
            const size_t dst_off = (static_cast<size_t>(tok) * n_kv_heads + kvh) * slot_words;

            // A. Encode K (2-bit Beta Lloyd-Max + 1-bit QJL residual)
            float sum_sq = 0.0f;
            for (uint32_t d = 0u; d < head_dim; ++d) {
                const float v = k_f32[in_off + d];
                buf[d] = v;
                sum_sq += v * v;
            }
            const float k_norm     = std::sqrt(sum_sq);
            const float inv_k_norm = (k_norm > 1e-12f) ? (1.0f / k_norm) : 0.0f;
            for (uint32_t d = 0u; d < head_dim; ++d) {
                buf[d] = (buf[d] * inv_k_norm) * tq_rademacher(d, kSeedPi);
            }
            fwht_normalized_cpu(buf, head_dim);

            float res_sq = 0.0f;
            for (uint32_t w = 0u; w < n_mse_w; ++w) {
                uint32_t packed = 0u;
                const uint32_t base = w * 16u;
                for (uint32_t i = 0u; i < 16u; ++i) {
                    const float    y = buf[base + i];
                    const uint32_t q = tq_quant2(y * sqrt_d, head_dim);
                    packed |= (q << (i * 2u));
                    const float r = y - tq_beta2_centroid(head_dim, q, inv_sqrt_d);
                    buf[base + i] = r;
                    res_sq += r * r;
                }
                out_k_packed[dst_off + 1u + w] = packed;
            }
            const float r_norm = std::sqrt(res_sq);
            out_k_packed[dst_off] = pack_half2(k_norm, r_norm);

            for (uint32_t d = 0u; d < head_dim; ++d) {
                buf[d] *= tq_rademacher(d, kSeedQjl);
            }
            fwht_normalized_cpu(buf, head_dim);
            for (uint32_t b = 0u; b < blocks32; ++b) {
                uint32_t bits = 0u;
                const uint32_t base = b * 32u;
                for (uint32_t i = 0u; i < 32u; ++i) {
                    if (buf[base + i] >= 0.0f) bits |= (1u << i);
                }
                out_k_packed[dst_off + 1u + n_mse_w + b] = bits;
            }

            // B. Encode V (3-bit Beta Lloyd-Max bit-planes in rotated domain)
            float v_sq = 0.0f;
            for (uint32_t d = 0u; d < head_dim; ++d) {
                const float v = v_f32[in_off + d];
                buf[d] = v;
                v_sq += v * v;
            }
            const float v_norm     = std::sqrt(v_sq);
            const float inv_v_norm = (v_norm > 1e-12f) ? (1.0f / v_norm) : 0.0f;
            out_v_packed[dst_off]  = pack_half2(v_norm, 0.0f);

            for (uint32_t d = 0u; d < head_dim; ++d) {
                buf[d] = (buf[d] * inv_v_norm) * tq_rademacher(d, kSeedPi);
            }
            fwht_normalized_cpu(buf, head_dim);

            for (uint32_t b = 0u; b < blocks32; ++b) {
                uint32_t b0 = 0u, b1 = 0u, b2 = 0u;
                const uint32_t base = b * 32u;
                for (uint32_t i = 0u; i < 32u; ++i) {
                    const uint32_t q = tq_quant3(buf[base + i] * sqrt_d, head_dim);
                    b0 |= ((q & 1u) << i);
                    b1 |= (((q >> 1u) & 1u) << i);
                    b2 |= (((q >> 2u) & 1u) << i);
                }
                out_v_packed[dst_off + 1u + b * 3u + 0u] = b0;
                out_v_packed[dst_off + 1u + b * 3u + 1u] = b1;
                out_v_packed[dst_off + 1u + b * 3u + 2u] = b2;
            }
        }
    }
    return true;
}

void tq3_streamk_partial_cpu(const float* q_f32,
                             const uint32_t* k_packed,
                             const uint32_t* v_packed,
                             uint32_t token_count,
                             uint32_t n_kv_heads,
                             uint32_t kv_head,
                             uint32_t head_dim,
                             float attn_scale,
                             float softcap,
                             StreamKPartial* out_partial) {
    if (!out_partial) return;
    out_partial->m = -1e30f;
    out_partial->l = 0.0f;
    out_partial->o_rot.assign(head_dim, 0.0f);
    if (!q_f32 || !k_packed || !v_packed || token_count == 0u || !is_valid_tq3_head_dim(head_dim)) return;

    const uint32_t blocks32   = head_dim >> 5u;
    const uint32_t n_mse_w    = head_dim >> 4u;
    const uint32_t slot_words = 1u + 3u * blocks32;
    const uint32_t row_words  = n_kv_heads * slot_words;
    const uint32_t kvh_off    = kv_head * slot_words;
    const float    inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(head_dim));
    const float    qjl_scale  = std::sqrt(1.5707963268f / static_cast<float>(head_dim));

    float q_rot[512];
    float q_qjl[512];
    for (uint32_t d = 0u; d < head_dim; ++d) {
        q_rot[d] = (q_f32[d] * attn_scale) * tq_rademacher(d, kSeedPi);
    }
    fwht_normalized_cpu(q_rot, head_dim);
    for (uint32_t d = 0u; d < head_dim; ++d) {
        q_qjl[d] = q_rot[d] * tq_rademacher(d, kSeedQjl);
    }
    fwht_normalized_cpu(q_qjl, head_dim);

    float m_val = -1e30f;
    float l_val = 0.0f;
    float* acc  = out_partial->o_rot.data();

    for (uint32_t p = 0u; p < token_count; ++p) {
        const uint32_t* kp = k_packed + static_cast<size_t>(p) * row_words + kvh_off;
        const uint32_t* vp = v_packed + static_cast<size_t>(p) * row_words + kvh_off;

        float k_norm = 0.0f, r_norm = 0.0f;
        unpack_half2(kp[0], &k_norm, &r_norm);

        float dp_mse = 0.0f;
        float dp_qjl = 0.0f;
        for (uint32_t b = 0u; b < blocks32; ++b) {
            const uint32_t w_qjl = kp[1u + n_mse_w + b];
            for (uint32_t lane = 0u; lane < 32u; ++lane) {
                const uint32_t d     = (b << 5u) + lane;
                const uint32_t w_mse = kp[1u + (b << 1u) + (lane >> 4u)];
                const uint32_t q2    = (w_mse >> ((lane & 15u) << 1u)) & 3u;
                dp_mse += q_rot[d] * tq_beta2_centroid(head_dim, q2, inv_sqrt_d);
                const float sgn = ((w_qjl >> lane) & 1u) ? 1.0f : -1.0f;
                dp_qjl += q_qjl[d] * sgn;
            }
        }

        const float score = lean_apply_softcap_cpu(k_norm * (dp_mse + qjl_scale * r_norm * dp_qjl), softcap);
        const float m_new = std::max(m_val, score);
        const float alpha = (l_val > 0.0f) ? std::exp(m_val - m_new) : 0.0f;
        const float w     = std::exp(score - m_new);
        l_val = l_val * alpha + w;
        m_val = m_new;

        float v_norm = 0.0f, dummy = 0.0f;
        unpack_half2(vp[0], &v_norm, &dummy);
        const float wv = w * v_norm;

        for (uint32_t b = 0u; b < blocks32; ++b) {
            const uint32_t b0 = vp[1u + b * 3u + 0u];
            const uint32_t b1 = vp[1u + b * 3u + 1u];
            const uint32_t b2 = vp[1u + b * 3u + 2u];
            for (uint32_t lane = 0u; lane < 32u; ++lane) {
                const uint32_t d  = (b << 5u) + lane;
                const uint32_t q3 = ((b0 >> lane) & 1u)
                                  | (((b1 >> lane) & 1u) << 1u)
                                  | (((b2 >> lane) & 1u) << 2u);
                const float v_val = tq_beta3_centroid(head_dim, q3, inv_sqrt_d);
                acc[d] = acc[d] * alpha + wv * v_val;
            }
        }
    }

    out_partial->m = m_val;
    out_partial->l = l_val;
}

void tq3_lean_attn_merge_cpu(const std::vector<StreamKPartial>& partials,
                             uint32_t head_dim,
                             float* out_f32) {
    if (!out_f32 || head_dim == 0u) return;
    float g_max = -1e30f;
    for (const auto& p : partials) {
        if (p.l > 0.0f) g_max = std::max(g_max, p.m);
    }
    float g_l = 0.0f;
    std::vector<float> weights(partials.size(), 0.0f);
    for (size_t i = 0u; i < partials.size(); ++i) {
        if (partials[i].l > 0.0f) {
            weights[i] = std::exp(partials[i].m - g_max);
            g_l += partials[i].l * weights[i];
        }
    }
    const float inv_l = (g_l > 0.0f) ? (1.0f / g_l) : 0.0f;
    float rot[512];
    for (uint32_t d = 0u; d < head_dim; ++d) {
        float acc = 0.0f;
        for (size_t i = 0u; i < partials.size(); ++i) {
            if (weights[i] > 0.0f && d < partials[i].o_rot.size()) {
                acc += partials[i].o_rot[d] * weights[i];
            }
        }
        rot[d] = acc * inv_l;
    }
    fwht_normalized_cpu(rot, head_dim);
    for (uint32_t d = 0u; d < head_dim; ++d) {
        out_f32[d] = rot[d] * tq_rademacher(d, kSeedPi);
    }
}

void horizon_lean_attn_sparse_cpu(const float* q_f32,
                                  const uint32_t* k_sink,
                                  const uint32_t* v_sink,
                                  uint32_t sink_tokens,
                                  const uint32_t* k_recent,
                                  const uint32_t* v_recent,
                                  uint32_t recent_tokens,
                                  const std::vector<ColdTq3PageSpan>& cold_pages,
                                  uint32_t n_kv_heads,
                                  uint32_t kv_head,
                                  uint32_t head_dim,
                                  float attn_scale,
                                  float softcap,
                                  float* out_f32) {
    std::vector<StreamKPartial> partials;
    partials.reserve(2u + cold_pages.size());

    if (k_sink && v_sink && sink_tokens > 0u) {
        StreamKPartial p{};
        tq3_streamk_partial_cpu(q_f32, k_sink, v_sink, sink_tokens, n_kv_heads, kv_head, head_dim,
                                attn_scale, softcap, &p);
        partials.push_back(std::move(p));
    }
    if (k_recent && v_recent && recent_tokens > 0u) {
        StreamKPartial p{};
        tq3_streamk_partial_cpu(q_f32, k_recent, v_recent, recent_tokens, n_kv_heads, kv_head, head_dim,
                                attn_scale, softcap, &p);
        partials.push_back(std::move(p));
    }
    for (const auto& cp : cold_pages) {
        if (!cp.k_packed || !cp.v_packed || cp.token_count == 0u) continue;
        StreamKPartial p{};
        tq3_streamk_partial_cpu(q_f32, cp.k_packed, cp.v_packed, cp.token_count, n_kv_heads, kv_head, head_dim,
                                attn_scale, softcap, &p);
        partials.push_back(std::move(p));
    }
    tq3_lean_attn_merge_cpu(partials, head_dim, out_f32);
}

// ============================================================================
// Phase 3: Instant Session Resume (GLCKVS1) & Cold-Page / MoE 2.14 Benchmark
// ============================================================================

Glckv2Status save_horizon_session(const std::string& root_dir,
                                  const HorizonSessionSnapshot& snapshot,
                                  std::string* err) {
    if (root_dir.empty() || snapshot.session_id.empty()) {
        if (err) *err = "save_horizon_session: root_dir and session_id must be non-empty";
        return Glckv2Status::InvalidArgument;
    }

    std::error_code ec;
    const fs::path sess_dir = fs::path(root_dir) / "sessions";
    fs::create_directories(sess_dir, ec);
    if (ec) {
        if (err) *err = "Failed to create sessions dir: " + ec.message();
        return Glckv2Status::IoError;
    }

    // Deterministic layer order
    std::vector<uint32_t> indexed_layers;
    indexed_layers.reserve(snapshot.layer_indices.size());
    for (const auto& kv : snapshot.layer_indices) indexed_layers.push_back(kv.first);
    std::sort(indexed_layers.begin(), indexed_layers.end());

    // Precompute exact byte length
    const uint32_t n_layers = snapshot.n_layers > 0u
                            ? snapshot.n_layers
                            : static_cast<uint32_t>(snapshot.layer_sliding_windows.size());
    size_t total_bytes = kGlckvs1HeaderBytes
                       + snapshot.session_id.size()
                       + static_cast<size_t>(n_layers) * sizeof(uint32_t)
                       + snapshot.directory.size() * 32u;

    for (uint32_t lid : indexed_layers) {
        const auto& idx = snapshot.layer_indices.at(lid);
        const size_t nb = idx.num_blocks();
        total_bytes += 16u; // layer_index, n_blocks, scoring_mode, reserved
        total_bytes += nb * 2u; // block_valid + block_toks
        total_bytes += static_cast<size_t>(snapshot.n_kv_heads) * nb * snapshot.head_dim * 4u; // k_min + k_max FP16
    }
    total_bytes += kGlckv2TrailerBytes;

    std::vector<uint8_t> buf(total_bytes, 0u);
    uint8_t* p = buf.data();

    uint32_t theta_bits = 0u;
    std::memcpy(&theta_bits, &snapshot.rope_theta, sizeof(theta_bits));

    // 128-byte GLCKVS1 header
    std::memcpy(p + 0, kGlckvs1Magic, 8u);
    write_u32_le(p + 8,   kGlckvs1Version);
    write_u32_le(p + 12,  kGlckvs1HeaderBytes);
    write_u32_le(p + 16,  n_layers);
    write_u32_le(p + 20,  snapshot.n_kv_heads);
    write_u32_le(p + 24,  snapshot.head_dim);
    write_u32_le(p + 28,  snapshot.slot_bytes > 0u ? snapshot.slot_bytes : tq3_slot_bytes(snapshot.head_dim));
    std::memcpy(p + 32,   snapshot.compat_hash.data(), 32u);
    write_u32_le(p + 64,  snapshot.total_tokens);
    write_u32_le(p + 68,  snapshot.sink_tokens);
    write_u32_le(p + 72,  snapshot.recent_window_tokens);
    write_u32_le(p + 76,  snapshot.rope_dim);
    write_u32_le(p + 80,  theta_bits);
    write_u32_le(p + 84,  static_cast<uint32_t>(snapshot.rope_layout));
    write_u32_le(p + 88,  static_cast<uint32_t>(snapshot.session_id.size()));
    write_u32_le(p + 92,  static_cast<uint32_t>(snapshot.directory.size()));
    write_u32_le(p + 96,  static_cast<uint32_t>(indexed_layers.size()));
    write_u32_le(p + 100, 0u);
    write_u64_le(p + 104, static_cast<uint64_t>(total_bytes));
    write_u64_le(p + 112, current_utc_ticks());
    write_u64_le(p + 120, 0ull);

    size_t off = kGlckvs1HeaderBytes;
    std::memcpy(p + off, snapshot.session_id.data(), snapshot.session_id.size());
    off += snapshot.session_id.size();

    for (uint32_t l = 0u; l < n_layers; ++l) {
        const uint32_t swa = (l < snapshot.layer_sliding_windows.size()) ? snapshot.layer_sliding_windows[l] : 0u;
        write_u32_le(p + off, swa);
        off += 4u;
    }

    for (const auto& de : snapshot.directory) {
        write_u32_le(p + off + 0,  de.layer_index);
        write_u32_le(p + off + 4,  de.block_index);
        write_u32_le(p + off + 8,  de.token_count);
        write_u32_le(p + off + 12, de.flags);
        write_u64_le(p + off + 16, de.aligned_file_bytes);
        write_u64_le(p + off + 24, de.crc64);
        off += 32u;
    }

    for (uint32_t lid : indexed_layers) {
        const auto& idx = snapshot.layer_indices.at(lid);
        const uint32_t nb = idx.num_blocks();
        write_u32_le(p + off + 0,  lid);
        write_u32_le(p + off + 4,  nb);
        write_u32_le(p + off + 8,  static_cast<uint32_t>(idx.config().scoring_mode));
        write_u32_le(p + off + 12, 0u);
        off += 16u;

        if (nb > 0u) {
            std::memcpy(p + off, idx.block_valid_mask().data(), nb);
            off += nb;
            std::memcpy(p + off, idx.block_token_counts().data(), nb);
            off += nb;
            const size_t head_elems = static_cast<size_t>(nb) * snapshot.head_dim;
            for (uint32_t h = 0u; h < snapshot.n_kv_heads; ++h) {
                const uint16_t* bmin = idx.block_k_min_fp16(h);
                const uint16_t* bmax = idx.block_k_max_fp16(h);
                if (bmin) std::memcpy(p + off, bmin, head_elems * sizeof(uint16_t));
                off += head_elems * sizeof(uint16_t);
                if (bmax) std::memcpy(p + off, bmax, head_elems * sizeof(uint16_t));
                off += head_elems * sizeof(uint16_t);
            }
        }
    }

    const uint64_t crc = compute_crc64_ecma(p, total_bytes - kGlckv2TrailerBytes, 0ull);
    write_u64_le(p + total_bytes - kGlckv2TrailerBytes, crc);

    const std::string safe_id = sanitize_session_id(snapshot.session_id);
    const fs::path final_path = sess_dir / (safe_id + ".glckvs1");
    const fs::path tmp_path   = sess_dir / (safe_id + ".glckvs1.tmp");

    {
        std::ofstream ofs(tmp_path, std::ios::binary | std::ios::trunc);
        if (!ofs.is_open()) {
            if (err) *err = "Failed to open session temp file for write";
            return Glckv2Status::IoError;
        }
        ofs.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
        if (!ofs.good()) {
            if (err) *err = "Failed writing session manifest";
            return Glckv2Status::IoError;
        }
    }
    fs::rename(tmp_path, final_path, ec);
    if (ec) {
        fs::remove(final_path, ec);
        ec.clear();
        fs::rename(tmp_path, final_path, ec);
        if (ec) {
            if (err) *err = "Failed to rename session manifest: " + ec.message();
            return Glckv2Status::IoError;
        }
    }
    return Glckv2Status::Ok;
}

Glckv2Status resume_horizon_session(const std::string& root_dir,
                                    const std::string& session_id,
                                    const std::array<uint8_t, 32>& expected_compat_hash,
                                    HorizonSessionSnapshot* out_snapshot,
                                    double* out_resume_ms,
                                    std::string* err) {
    const auto t0 = std::chrono::steady_clock::now();
    if (root_dir.empty() || session_id.empty() || !out_snapshot) {
        if (err) *err = "resume_horizon_session: invalid arguments";
        return Glckv2Status::InvalidArgument;
    }

    const fs::path path = fs::path(root_dir) / "sessions" / (sanitize_session_id(session_id) + ".glckvs1");
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs.is_open()) {
        if (err) *err = "Session manifest not found: " + path.string();
        return Glckv2Status::NotFound;
    }
    const std::streamsize sz = ifs.tellg();
    if (sz < static_cast<std::streamsize>(kGlckvs1HeaderBytes + kGlckv2TrailerBytes)) {
        if (err) *err = "Session manifest truncated";
        return Glckv2Status::FormatError;
    }
    std::vector<uint8_t> buf(static_cast<size_t>(sz));
    ifs.seekg(0, std::ios::beg);
    ifs.read(reinterpret_cast<char*>(buf.data()), sz);
    if (!ifs.good()) {
        if (err) *err = "Failed reading session manifest";
        return Glckv2Status::IoError;
    }

    const uint8_t* p = buf.data();
    if (std::memcmp(p, kGlckvs1Magic, 8u) != 0) {
        if (err) *err = "GLCKVS1 magic mismatch";
        return Glckv2Status::FormatError;
    }
    const uint32_t ver    = read_u32_le(p + 8);
    const uint32_t hdr_b  = read_u32_le(p + 12);
    const uint64_t fbytes = read_u64_le(p + 104);
    if (ver != kGlckvs1Version || hdr_b != kGlckvs1HeaderBytes || fbytes != buf.size()) {
        if (err) *err = "GLCKVS1 header mismatch";
        return Glckv2Status::FormatError;
    }

    const uint64_t stored_crc   = read_u64_le(p + buf.size() - kGlckv2TrailerBytes);
    const uint64_t computed_crc = compute_crc64_ecma(p, buf.size() - kGlckv2TrailerBytes, 0ull);
    if (stored_crc != computed_crc) {
        if (err) *err = "GLCKVS1 CRC-64-ECMA-182 mismatch";
        return Glckv2Status::CrcMismatch;
    }

    if (std::memcmp(p + 32, expected_compat_hash.data(), 32u) != 0) {
        if (err) *err = "GLCKVS1 SHA-256 compatibility hash mismatch";
        return Glckv2Status::CompatHashMismatch;
    }

    HorizonSessionSnapshot snap{};
    snap.n_layers             = read_u32_le(p + 16);
    snap.n_kv_heads           = read_u32_le(p + 20);
    snap.head_dim             = read_u32_le(p + 24);
    snap.slot_bytes           = read_u32_le(p + 28);
    std::memcpy(snap.compat_hash.data(), p + 32, 32u);
    snap.total_tokens         = read_u32_le(p + 64);
    snap.sink_tokens          = read_u32_le(p + 68);
    snap.recent_window_tokens = read_u32_le(p + 72);
    snap.rope_dim             = read_u32_le(p + 76);
    const uint32_t theta_bits = read_u32_le(p + 80);
    std::memcpy(&snap.rope_theta, &theta_bits, sizeof(float));
    snap.rope_layout          = static_cast<RopeLayout>(read_u32_le(p + 84));
    const uint32_t sid_len    = read_u32_le(p + 88);
    const uint32_t n_dir      = read_u32_le(p + 92);
    const uint32_t n_idx      = read_u32_le(p + 96);

    const size_t body_end = buf.size() - kGlckv2TrailerBytes;
    size_t off = kGlckvs1HeaderBytes;
    if (off + sid_len > body_end) return Glckv2Status::FormatError;
    snap.session_id.assign(reinterpret_cast<const char*>(p + off), sid_len);
    off += sid_len;

    if (off + static_cast<size_t>(snap.n_layers) * 4u > body_end) return Glckv2Status::FormatError;
    snap.layer_sliding_windows.resize(snap.n_layers);
    for (uint32_t l = 0u; l < snap.n_layers; ++l) {
        snap.layer_sliding_windows[l] = read_u32_le(p + off);
        off += 4u;
    }

    if (off + static_cast<size_t>(n_dir) * 32u > body_end) return Glckv2Status::FormatError;
    snap.directory.resize(n_dir);
    for (uint32_t i = 0u; i < n_dir; ++i) {
        auto& de = snap.directory[i];
        de.layer_index        = read_u32_le(p + off + 0);
        de.block_index        = read_u32_le(p + off + 4);
        de.token_count        = read_u32_le(p + off + 8);
        de.flags              = read_u32_le(p + off + 12);
        de.aligned_file_bytes = read_u64_le(p + off + 16);
        de.crc64              = read_u64_le(p + off + 24);
        off += 32u;
    }

    for (uint32_t i = 0u; i < n_idx; ++i) {
        if (off + 16u > body_end) return Glckv2Status::FormatError;
        const uint32_t lid  = read_u32_le(p + off + 0);
        const uint32_t nb   = read_u32_le(p + off + 4);
        const uint32_t mode = read_u32_le(p + off + 8);
        off += 16u;

        HorizonIndexConfig icfg{};
        icfg.n_kv_heads   = snap.n_kv_heads;
        icfg.head_dim     = snap.head_dim;
        icfg.rope_dim     = snap.rope_dim;
        icfg.rope_theta   = snap.rope_theta;
        icfg.rope_layout  = snap.rope_layout;
        icfg.scoring_mode = static_cast<RopeScoringMode>(mode);
        HorizonBoundingBoxIndex idx(icfg);

        if (nb > 0u) {
            const size_t head_elems = static_cast<size_t>(nb) * snap.head_dim;
            const size_t layer_bytes = static_cast<size_t>(nb) * 2u
                                     + static_cast<size_t>(snap.n_kv_heads) * head_elems * 4u;
            if (off + layer_bytes > body_end) return Glckv2Status::FormatError;

            const uint8_t* valid_ptr   = p + off;
            const uint8_t* toks_ptr    = p + off + nb;
            const uint8_t* bounds_base = p + off + 2u * nb;

            // Fast O(N) bulk load of contiguous [kvh][nb * hd] FP16 bounds + single rebuild_superblocks()
            std::vector<std::vector<uint16_t>> head_mins(snap.n_kv_heads);
            std::vector<std::vector<uint16_t>> head_maxs(snap.n_kv_heads);
            std::vector<const uint16_t*> min_ptrs(snap.n_kv_heads, nullptr);
            std::vector<const uint16_t*> max_ptrs(snap.n_kv_heads, nullptr);
            const size_t per_head_stride = head_elems * 4u;
            for (uint32_t h = 0u; h < snap.n_kv_heads; ++h) {
                head_mins[h].resize(head_elems);
                head_maxs[h].resize(head_elems);
                const uint8_t* h_base = bounds_base + h * per_head_stride;
                std::memcpy(head_mins[h].data(), h_base, head_elems * sizeof(uint16_t));
                std::memcpy(head_maxs[h].data(), h_base + head_elems * sizeof(uint16_t), head_elems * sizeof(uint16_t));
                min_ptrs[h] = head_mins[h].data();
                max_ptrs[h] = head_maxs[h].data();
            }
            if (!idx.load_block_bounds_bulk(nb, valid_ptr, toks_ptr, min_ptrs.data(), max_ptrs.data())) {
                return Glckv2Status::FormatError;
            }
            off += layer_bytes;
        }
        snap.layer_indices.emplace(lid, std::move(idx));
    }

    *out_snapshot = std::move(snap);
    const auto t1 = std::chrono::steady_clock::now();
    if (out_resume_ms) {
        *out_resume_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    }
    return Glckv2Status::Ok;
}

// ----------------------------------------------------------------------------
// Phase 3: Cold KV & Pillar 2.14 MoE Expert Streaming Benchmark Harness
// ----------------------------------------------------------------------------
HorizonBenchmarkResult run_horizon_cold_stream_benchmark(const HorizonBenchmarkConfig& cfg) {
    HorizonBenchmarkResult res{};
    if (cfg.work_dir.empty()) {
        res.error = "work_dir must be non-empty";
        return res;
    }

    std::error_code ec;
    const fs::path base(cfg.work_dir);
    fs::create_directories(base, ec);

    const auto compat = compute_compat_hash_from_descriptor("horizon-bench", "qwen4", "Q4_K", 3, 262144, "cpu");
    Glckv2StoreConfig scfg{};
    scfg.root_dir       = (base / "kv_store").string();
    scfg.compat_hash    = compat;
    scfg.max_disk_bytes = 2ull * 1024ull * 1024ull * 1024ull;
    scfg.use_direct_io  = cfg.use_direct_io;

    Glckv2PageStore store;
    std::string err;
    if (!store.open(scfg, &err)) {
        res.error = "store.open failed: " + err;
        return res;
    }

    const uint32_t slot_b     = tq3_slot_bytes(cfg.kv_head_dim);
    const size_t   kv_bytes   = static_cast<size_t>(kHorizonBlockTokens) * cfg.kv_n_kv_heads * slot_b;
    std::vector<uint8_t> k_buf(kv_bytes, 0xA5u);
    std::vector<uint8_t> v_buf(kv_bytes, 0x5Au);

    // Populate K pages across layers
    for (uint32_t l = 0u; l < cfg.kv_layers; ++l) {
        for (uint32_t b = 0u; b < cfg.kv_top_k_pages; ++b) {
            k_buf[0] = static_cast<uint8_t>((l ^ b) & 0xFFu);
            const auto st = store.write_page(l, b, kHorizonBlockTokens, cfg.kv_n_kv_heads, cfg.kv_head_dim,
                                             0u, k_buf.data(), kv_bytes, v_buf.data(), kv_bytes,
                                             nullptr, nullptr, nullptr, &err);
            if (st != Glckv2Status::Ok && st != Glckv2Status::AlreadyExistsImmutable) {
                res.error = "KV bench write_page failed: " + err;
                return res;
            }
        }
    }

    // Create 4K-aligned Pillar 2.14 MoE expert slab file
    const uint64_t exp_aligned = align_up_u64(cfg.moe_expert_bytes, kGlckv2AlignBytes);
    const std::string moe_path = (base / "ds41_cold_experts.bin").string();
    {
        AlignedBuffer slab(static_cast<size_t>(exp_aligned * cfg.moe_experts_total), kGlckv2AlignBytes);
        if (slab.empty()) {
            res.error = "Failed allocating MoE slab file buffer";
            return res;
        }
        for (uint32_t e = 0u; e < cfg.moe_experts_total; ++e) {
            slab.data()[e * exp_aligned] = static_cast<uint8_t>(e & 0xFFu);
        }
        if (!Glckv2PageStore::write_file_aligned(moe_path, slab.data(), slab.size(), cfg.use_direct_io, &err)) {
            res.error = "MoE slab write failed: " + err;
            return res;
        }
    }

    HorizonPoolConfig pcfg{};
    pcfg.ram_cache_bytes = 256ull * 1024ull * 1024ull;
    pcfg.use_direct_io   = cfg.use_direct_io;
    pcfg.validate_glckv2 = true;
    HorizonNvmePagePool pool(pcfg);
    pool.attach_kv_store(&store);

    for (uint32_t e = 0u; e < cfg.moe_experts_total; ++e) {
        pool.register_cold_blob(ColdPageKey{kColdDomainMoeExpert, 0u, e},
                                moe_path, e * exp_aligned, exp_aligned);
    }

    // 1. Cold KV double-buffered multi-layer streaming (cache cleared before each iter)
    const uint32_t iters = std::max(1u, cfg.iterations);
    double kv_cold_sec = 0.0;
    uint64_t kv_cold_bytes = 0ull;
    for (uint32_t it = 0u; it < iters; ++it) {
        pool.clear_ram_cache();
        const auto t0 = std::chrono::steady_clock::now();
        auto make_layer_reqs = [&](uint32_t l) {
            std::vector<ColdPageRequest> reqs;
            reqs.reserve(cfg.kv_top_k_pages);
            for (uint32_t b = 0u; b < cfg.kv_top_k_pages; ++b) {
                ColdPageRequest r{};
                r.key = ColdPageKey{kColdDomainKvPage, l, b};
                reqs.push_back(std::move(r));
            }
            return reqs;
        };
        pool.submit_prefetch(0u, make_layer_reqs(0u));
        for (uint32_t l = 0u; l < cfg.kv_layers; ++l) {
            if (l + 1u < cfg.kv_layers) {
                pool.submit_prefetch((l + 1u) & 1u, make_layer_reqs(l + 1u));
            }
            auto pages = pool.wait_prefetch(l & 1u);
            for (const auto& pg : pages) {
                if (pg.status != Glckv2Status::Ok || !pg.buffer) {
                    res.error = "KV bench read failed: " + pg.error;
                    return res;
                }
                kv_cold_bytes += pg.buffer->size();
            }
        }
        const auto t1 = std::chrono::steady_clock::now();
        kv_cold_sec += std::chrono::duration<double>(t1 - t0).count();
    }
    res.kv_cold_read_mb_s = (static_cast<double>(kv_cold_bytes) / (1024.0 * 1024.0)) / std::max(1e-6, kv_cold_sec);
    res.kv_token_pull_ms  = (kv_cold_sec * 1e3) / static_cast<double>(iters);

    // 2. Warm RAM LRU KV hit throughput (pages already in pinned/aligned host RAM cache)
    uint64_t kv_ram_bytes = 0ull;
    const auto tr0 = std::chrono::steady_clock::now();
    for (uint32_t l = 0u; l < cfg.kv_layers; ++l) {
        for (uint32_t b = 0u; b < cfg.kv_top_k_pages; ++b) {
            ColdPageRequest r{};
            r.key = ColdPageKey{kColdDomainKvPage, l, b};
            auto pg = pool.read_page(r);
            if (pg.status == Glckv2Status::Ok && pg.buffer) kv_ram_bytes += pg.buffer->size();
        }
    }
    const auto tr1 = std::chrono::steady_clock::now();
    res.kv_ram_hit_mb_s = (static_cast<double>(kv_ram_bytes) / (1024.0 * 1024.0))
                        / std::max(1e-6, std::chrono::duration<double>(tr1 - tr0).count());

    // 3. Pillar 2.14 Cold MoE Expert Streaming via same HorizonNvmePagePool
    double moe_cold_sec = 0.0;
    uint64_t moe_cold_bytes = 0ull;
    const uint32_t n_exp = std::min(cfg.moe_experts_per_step, cfg.moe_experts_total);
    for (uint32_t it = 0u; it < iters; ++it) {
        pool.clear_ram_cache();
        const auto t0 = std::chrono::steady_clock::now();
        std::vector<ColdPageRequest> reqs;
        reqs.reserve(n_exp);
        for (uint32_t i = 0u; i < n_exp; ++i) {
            const uint32_t eid = (it * n_exp + i) % cfg.moe_experts_total;
            ColdPageRequest r{};
            r.key = ColdPageKey{kColdDomainMoeExpert, 0u, eid};
            reqs.push_back(std::move(r));
        }
        pool.submit_prefetch(0u, std::move(reqs));
        auto slabs = pool.wait_prefetch(0u);
        for (const auto& s : slabs) {
            if (s.status != Glckv2Status::Ok || !s.buffer) {
                res.error = "MoE bench read failed: " + s.error;
                return res;
            }
            moe_cold_bytes += s.buffer->size();
        }
        const auto t1 = std::chrono::steady_clock::now();
        moe_cold_sec += std::chrono::duration<double>(t1 - t0).count();
    }
    res.moe_cold_stream_mb_s = (static_cast<double>(moe_cold_bytes) / (1024.0 * 1024.0)) / std::max(1e-6, moe_cold_sec);
    res.moe_step_pull_ms     = (moe_cold_sec * 1e3) / static_cast<double>(iters);

    // 4. Warm RAM LRU MoE hit throughput
    uint64_t moe_ram_bytes = 0ull;
    const auto tm0 = std::chrono::steady_clock::now();
    for (uint32_t i = 0u; i < n_exp; ++i) {
        const uint32_t eid = ((iters - 1u) * n_exp + i) % cfg.moe_experts_total;
        ColdPageRequest r{};
        r.key = ColdPageKey{kColdDomainMoeExpert, 0u, eid};
        auto s = pool.read_page(r);
        if (s.status == Glckv2Status::Ok && s.buffer) moe_ram_bytes += s.buffer->size();
    }
    const auto tm1 = std::chrono::steady_clock::now();
    res.moe_ram_hit_mb_s = (static_cast<double>(moe_ram_bytes) / (1024.0 * 1024.0))
                         / std::max(1e-6, std::chrono::duration<double>(tm1 - tm0).count());

    res.ok = true;
    return res;
}

} // namespace strix::horizon
