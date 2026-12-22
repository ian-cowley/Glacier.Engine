#include "strix/avx512_kernels.h"
#include "strix/gguf.h"
#include "strix/ple_engram.h"
#include "strix/vk_runtime.h"
#if __has_include("arm64_neon_kernels.h")
#include "arm64_neon_kernels.h"
#define STRIX_TEST_HAS_NEON 1
#else
#define STRIX_TEST_HAS_NEON 0
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <numeric>
#include <string>
#include <thread>
#include <vector>

namespace {

int g_failures = 0;

#define EXPECT_TRUE(cond, msg)                                                              \
    do {                                                                                    \
        if (!(cond)) {                                                                      \
            std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, (msg));          \
            ++g_failures;                                                                   \
        }                                                                                   \
    } while (0)

#define EXPECT_NEAR(a, b, tol, label)                                                       \
    do {                                                                                    \
        const float _va = (a);                                                              \
        const float _vb = (b);                                                              \
        const float _diff = std::fabs(_va - _vb);                                           \
        if (!(_diff <= (tol)) || std::isnan(_va) != std::isnan(_vb)) {                      \
            std::fprintf(stderr, "[FAIL] %s:%d: %s got=%.7g ref=%.7g diff=%.7g tol=%.7g\n", \
                         __FILE__, __LINE__, (label), _va, _vb, _diff, (tol));              \
            ++g_failures;                                                                   \
            return;                                                                         \
        }                                                                                   \
    } while (0)

// Deterministic PRNG for reproducible tests
struct TestRng {
    uint64_t state = 0x517CC1B727220A95ULL;
    uint32_t next_u32() {
        uint64_t x = state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        state = x;
        return static_cast<uint32_t>((x * 0x2545F4914F6CDD1DULL) >> 32);
    }
    uint8_t next_u8() { return static_cast<uint8_t>(next_u32() & 0xFFu); }
    int8_t  next_i8() { return static_cast<int8_t>(static_cast<int>(next_u32() % 255u) - 127); }
    float   next_f32(float lo = -1.0f, float hi = 1.0f) {
        const float u = static_cast<float>(next_u32() >> 8) * (1.0f / 16777216.0f);
        return lo + u * (hi - lo);
    }
};

// Portable IEEE-754 FP32 <-> FP16 helpers for reference generation
uint16_t f32_to_f16_ref(float f) {
    uint32_t x = 0;
    std::memcpy(&x, &f, sizeof(x));
    const uint32_t sign = (x >> 16) & 0x8000u;
    int32_t exp = static_cast<int32_t>((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = x & 0x007FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return static_cast<uint16_t>(sign);
        mant |= 0x00800000u;
        const int shift = 14 - exp;
        return static_cast<uint16_t>(sign | (mant >> shift));
    }
    if (exp >= 31) {
        return static_cast<uint16_t>(sign | 0x7C00u);
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | (mant >> 13));
}

uint16_t f32_to_f16_rne_ref(float f) {
    uint32_t x = 0;
    std::memcpy(&x, &f, sizeof(x));
    const uint32_t sign = (x >> 16) & 0x8000u;
    if ((x & 0x7FFFFFFFu) >= 0x7F800000u) {
        const uint32_t nan_bits = (x & 0x007FFFFFu) ? (0x0200u | ((x >> 13) & 0x01FFu)) : 0u;
        return static_cast<uint16_t>(sign | 0x7C00u | nan_bits);
    }
    int32_t exp = static_cast<int32_t>((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = x & 0x007FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return static_cast<uint16_t>(sign);
        mant |= 0x00800000u;
        const int shift = 14 - exp;
        uint32_t half_mant = mant >> shift;
        const uint32_t rem = mant & ((1u << shift) - 1u);
        const uint32_t halfway = 1u << (shift - 1);
        if (rem > halfway || (rem == halfway && (half_mant & 1u) != 0u)) {
            ++half_mant;
        }
        return static_cast<uint16_t>(sign | half_mant);
    }
    const uint32_t rounded = mant + 0x00000FFFu + ((mant >> 13) & 1u);
    uint32_t out_mant = rounded >> 13;
    if (out_mant >= 0x0400u) {
        out_mant = 0u;
        ++exp;
    }
    if (exp >= 31) {
        return static_cast<uint16_t>(sign | 0x7C00u);
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | out_mant);
}

float f16_to_f32_ref(uint16_t h) {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp  = static_cast<uint32_t>((h >> 10) & 0x1Fu);
    const uint32_t mant = static_cast<uint32_t>(h & 0x03FFu);
    uint32_t bits = 0;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            const float f = static_cast<float>(mant) * (1.0f / 16777216.0f);
            return sign ? -f : f;
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

uint16_t f32_to_bf16_ref(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    return static_cast<uint16_t>(u >> 16);
}

float bf16_to_f32_ref(uint16_t b) {
    const uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

float fp8_e4m3fn_to_f32_ref(uint8_t b) {
    const uint32_t sign = static_cast<uint32_t>(b & 0x80u) << 24;
    const uint32_t u    = static_cast<uint32_t>(b & 0x7Fu);
    if (u == 0x7Fu) return 0.0f;
    if (u < 8u) {
        const float mag = static_cast<float>(u) * (1.0f / 512.0f);
        return sign ? -mag : mag;
    }
    const uint32_t bits = sign | ((u << 20) + (120u << 23));
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

// Packed block mirror structs for test data construction
#ifdef _MSC_VER
#pragma pack(push, 1)
#define TEST_PACKED
#else
#define TEST_PACKED __attribute__((packed))
#endif

struct TEST_PACKED RefQ8_0   { uint16_t d; int8_t qs[32]; };
struct TEST_PACKED RefQ4_0   { uint16_t d; uint8_t qs[16]; };
struct TEST_PACKED RefIQ4_NL { uint16_t d; uint8_t qs[16]; };
struct TEST_PACKED RefQ3_K   { uint8_t hmask[32]; uint8_t qs[64]; uint8_t scales[12]; uint16_t d; };
struct TEST_PACKED RefQ4_K   { uint16_t d; uint16_t dmin; uint8_t scales[12]; uint8_t qs[128]; };
struct TEST_PACKED RefQ5_K   { uint16_t d; uint16_t dmin; uint8_t scales[12]; uint8_t qh[32]; uint8_t qs[128]; };
struct TEST_PACKED RefQ6_K   { uint8_t ql[128]; uint8_t qh[64]; int8_t scales[16]; uint16_t d; };
struct TEST_PACKED RefQ2_K   { uint8_t scales[16]; uint8_t qs[64]; uint16_t d; uint16_t dmin; };

#ifdef _MSC_VER
#pragma pack(pop)
#endif

static constexpr int8_t REF_IQ4NL[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10,
       1,   13,  25,  38,  53,  69,  89, 113
};

void ref_get_scale_min_k4(int j, const uint8_t* q, uint8_t& d, uint8_t& m) {
    if (j < 4) {
        d = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        d = static_cast<uint8_t>((q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4));
        m = static_cast<uint8_t>((q[j + 4] >> 4)   | ((q[j] >> 6) << 4));
    }
}

// ============================================================================
// 1. PLE Q8_0 Prefetch & Gather-Dequant
// ============================================================================
void test_ple_q8_0() {
    std::printf("[test] 1. ple_prefetch_q8_0 & ple_gather_dequant_q8_0 (serial + 4T parallel)...\n");
    TestRng rng{101};
    constexpr int32_t n_rows = 32;
    constexpr int32_t head_dim = 128;
    constexpr int32_t nb = head_dim / 32;
    constexpr int32_t n_heads = 16;

    std::vector<RefQ8_0> table(static_cast<size_t>(n_rows) * nb);
    for (auto& blk : table) {
        blk.d = f32_to_f16_ref(rng.next_f32(-0.5f, 0.5f));
        for (int i = 0; i < 32; ++i) blk.qs[i] = rng.next_i8();
    }

    int64_t row_ids[n_heads];
    for (int h = 0; h < n_heads; ++h) row_ids[h] = (h == 5) ? -1 : ((h * 7 + 3) % n_rows);

    const auto* base = reinterpret_cast<const uint8_t*>(table.data());
    strix::avx512::ple_prefetch_q8_0(base, row_ids, n_heads, head_dim);

    const float scale = 0.375f;
    std::vector<float> ref(static_cast<size_t>(n_heads) * head_dim, 0.0f);
    for (int h = 0; h < n_heads; ++h) {
        if (row_ids[h] < 0) continue;
        for (int b = 0; b < nb; ++b) {
            const auto& blk = table[static_cast<size_t>(row_ids[h]) * nb + b];
            const float s = f16_to_f32_ref(blk.d) * scale;
            for (int l = 0; l < 32; ++l) {
                ref[static_cast<size_t>(h) * head_dim + b * 32 + l] = static_cast<float>(blk.qs[l]) * s;
            }
        }
    }

    for (bool parallel : {false, true}) {
        std::vector<float> got(static_cast<size_t>(n_heads) * head_dim, -999.0f);
        strix::avx512::ple_gather_dequant_q8_0(base, row_ids, n_heads, head_dim, got.data(), scale, parallel);
        for (size_t i = 0; i < ref.size(); ++i) {
            EXPECT_NEAR(got[i], ref[i], 1e-6f, parallel ? "ple_q8_0_parallel" : "ple_q8_0_serial");
        }
    }
}

// ============================================================================
// 2. PLE FP8 E4M3FN Prefetch & Gather-Dequant (exhaustive all 256 codes)
// ============================================================================
void test_ple_fp8_e4m3() {
    std::printf("[test] 2. ple_prefetch_fp8_e4m3 & ple_gather_dequant_fp8_e4m3 (all 256 codes + tail + 4T)...\n");
    constexpr int32_t head_dim = 128;
    constexpr int32_t n_heads = 16;
    std::vector<uint8_t> table(static_cast<size_t>(n_heads) * head_dim);
    for (size_t i = 0; i < table.size(); ++i) {
        table[i] = static_cast<uint8_t>(i & 0xFFu); // covers all 256 byte patterns repeatedly
    }

    int64_t row_ids[n_heads];
    for (int h = 0; h < n_heads; ++h) row_ids[h] = (h == 11) ? -1 : h;

    strix::avx512::ple_prefetch_fp8_e4m3(table.data(), row_ids, n_heads, head_dim);

    const float scale = 8.72802734375e-3f;
    std::vector<float> ref(static_cast<size_t>(n_heads) * head_dim, 0.0f);
    for (int h = 0; h < n_heads; ++h) {
        if (row_ids[h] < 0) continue;
        for (int i = 0; i < head_dim; ++i) {
            ref[static_cast<size_t>(h) * head_dim + i] =
                fp8_e4m3fn_to_f32_ref(table[static_cast<size_t>(row_ids[h]) * head_dim + i]) * scale;
        }
    }

    for (bool parallel : {false, true}) {
        std::vector<float> got(static_cast<size_t>(n_heads) * head_dim, -999.0f);
        strix::avx512::ple_gather_dequant_fp8_e4m3(table.data(), row_ids, n_heads, head_dim, got.data(), scale, parallel);
        for (size_t i = 0; i < ref.size(); ++i) {
            EXPECT_NEAR(got[i], ref[i], 1e-6f, parallel ? "ple_fp8_parallel" : "ple_fp8_serial");
        }
    }

    // Also verify non-multiple-of-16 tail (head_dim = 259 covers all 256 bytes + 3 tail bytes)
    std::vector<uint8_t> tail_tbl(259);
    for (int i = 0; i < 259; ++i) tail_tbl[static_cast<size_t>(i)] = static_cast<uint8_t>(i & 0xFFu);
    int64_t r0 = 0;
    std::vector<float> got_tail(259, -1.0f);
    strix::avx512::ple_gather_dequant_fp8_e4m3(tail_tbl.data(), &r0, 1, 259, got_tail.data(), 1.0f, false);
    for (int i = 0; i < 259; ++i) {
        const float expected = fp8_e4m3fn_to_f32_ref(tail_tbl[static_cast<size_t>(i)]);
        EXPECT_NEAR(got_tail[static_cast<size_t>(i)], expected, 1e-6f, "ple_fp8_exhaustive_tail");
    }
    EXPECT_TRUE(got_tail[0x7F] == 0.0f && got_tail[0xFF] == 0.0f, "FP8 NaN encodings 0x7F/0xFF decode to 0.0f");
}

// ============================================================================
// 3. extract_embedding_row (ALL supported GgmlTypes + unsupported fallback)
// ============================================================================
void test_extract_embedding_row() {
    std::printf("[test] 3. extract_embedding_row (F32, F16, BF16, Q8_0, Q4_0, IQ4_NL, Q3_K, Q4_K, Q5_K, Q6_K)...\n");
    TestRng rng{303};
    constexpr int32_t n_tokens = 4;
    constexpr int32_t tok = 2;

    // F32
    {
        constexpr int32_t dim = 131;
        std::vector<float> emb(static_cast<size_t>(n_tokens) * dim);
        for (float& v : emb) v = rng.next_f32(-5.0f, 5.0f);
        std::vector<float> got(dim, 0.0f);
        strix::avx512::extract_embedding_row(strix::GgmlType::F32, reinterpret_cast<const uint8_t*>(emb.data()), tok, dim, got.data());
        for (int i = 0; i < dim; ++i) EXPECT_NEAR(got[i], emb[static_cast<size_t>(tok) * dim + i], 0.0f, "emb_F32");
    }

    // F16 (including subnormals & tail)
    {
        constexpr int32_t dim = 133;
        std::vector<uint16_t> emb(static_cast<size_t>(n_tokens) * dim);
        for (uint16_t& h : emb) h = f32_to_f16_ref(rng.next_f32(-10.0f, 10.0f));
        emb[static_cast<size_t>(tok) * dim + 0] = 0x0001u; // smallest +subnormal
        emb[static_cast<size_t>(tok) * dim + 1] = 0x8007u; // -subnormal
        emb[static_cast<size_t>(tok) * dim + 2] = 0x0000u; // +0
        emb[static_cast<size_t>(tok) * dim + 3] = 0x8000u; // -0
        std::vector<float> got(dim, 0.0f);
        strix::avx512::extract_embedding_row(strix::GgmlType::F16, reinterpret_cast<const uint8_t*>(emb.data()), tok, dim, got.data());
        for (int i = 0; i < dim; ++i) EXPECT_NEAR(got[i], f16_to_f32_ref(emb[static_cast<size_t>(tok) * dim + i]), 1e-6f, "emb_F16");
    }

    // BF16 (with tail)
    {
        constexpr int32_t dim = 133;
        std::vector<uint16_t> emb(static_cast<size_t>(n_tokens) * dim);
        for (uint16_t& b : emb) b = f32_to_bf16_ref(rng.next_f32(-10.0f, 10.0f));
        std::vector<float> got(dim, 0.0f);
        strix::avx512::extract_embedding_row(strix::GgmlType::BF16, reinterpret_cast<const uint8_t*>(emb.data()), tok, dim, got.data());
        for (int i = 0; i < dim; ++i) EXPECT_NEAR(got[i], bf16_to_f32_ref(emb[static_cast<size_t>(tok) * dim + i]), 0.0f, "emb_BF16");
    }

    // Q8_0
    {
        constexpr int32_t dim = 256;
        constexpr int32_t nb = dim / 32;
        std::vector<RefQ8_0> emb(static_cast<size_t>(n_tokens) * nb);
        for (auto& blk : emb) {
            blk.d = f32_to_f16_ref(rng.next_f32(-0.5f, 0.5f));
            for (int l = 0; l < 32; ++l) blk.qs[l] = rng.next_i8();
        }
        std::vector<float> got(dim, 0.0f);
        strix::avx512::extract_embedding_row(strix::GgmlType::Q8_0, reinterpret_cast<const uint8_t*>(emb.data()), tok, dim, got.data());
        for (int b = 0; b < nb; ++b) {
            const auto& blk = emb[static_cast<size_t>(tok) * nb + b];
            const float d = f16_to_f32_ref(blk.d);
            for (int l = 0; l < 32; ++l) EXPECT_NEAR(got[b * 32 + l], static_cast<float>(blk.qs[l]) * d, 1e-6f, "emb_Q8_0");
        }
    }

    // Q4_0
    {
        constexpr int32_t dim = 256;
        constexpr int32_t nb = dim / 32;
        std::vector<RefQ4_0> emb(static_cast<size_t>(n_tokens) * nb);
        for (auto& blk : emb) {
            blk.d = f32_to_f16_ref(rng.next_f32(-0.5f, 0.5f));
            for (int l = 0; l < 16; ++l) blk.qs[l] = rng.next_u8();
        }
        std::vector<float> got(dim, 0.0f);
        strix::avx512::extract_embedding_row(strix::GgmlType::Q4_0, reinterpret_cast<const uint8_t*>(emb.data()), tok, dim, got.data());
        for (int b = 0; b < nb; ++b) {
            const auto& blk = emb[static_cast<size_t>(tok) * nb + b];
            const float d = f16_to_f32_ref(blk.d);
            for (int l = 0; l < 16; ++l) {
                EXPECT_NEAR(got[b * 32 + l +  0], static_cast<float>(static_cast<int>(blk.qs[l] & 0x0F) - 8) * d, 1e-6f, "emb_Q4_0_lo");
                EXPECT_NEAR(got[b * 32 + l + 16], static_cast<float>(static_cast<int>(blk.qs[l] >> 4)   - 8) * d, 1e-6f, "emb_Q4_0_hi");
            }
        }
    }

    // IQ4_NL
    {
        constexpr int32_t dim = 256;
        constexpr int32_t nb = dim / 32;
        std::vector<RefIQ4_NL> emb(static_cast<size_t>(n_tokens) * nb);
        for (auto& blk : emb) {
            blk.d = f32_to_f16_ref(rng.next_f32(-0.5f, 0.5f));
            for (int l = 0; l < 16; ++l) blk.qs[l] = rng.next_u8();
        }
        std::vector<float> got(dim, 0.0f);
        strix::avx512::extract_embedding_row(strix::GgmlType::IQ4_NL, reinterpret_cast<const uint8_t*>(emb.data()), tok, dim, got.data());
        for (int b = 0; b < nb; ++b) {
            const auto& blk = emb[static_cast<size_t>(tok) * nb + b];
            const float d = f16_to_f32_ref(blk.d);
            for (int l = 0; l < 16; ++l) {
                EXPECT_NEAR(got[b * 32 + l +  0], static_cast<float>(REF_IQ4NL[blk.qs[l] & 0x0F]) * d, 1e-6f, "emb_IQ4_NL_lo");
                EXPECT_NEAR(got[b * 32 + l + 16], static_cast<float>(REF_IQ4NL[blk.qs[l] >> 4])   * d, 1e-6f, "emb_IQ4_NL_hi");
            }
        }
    }

    // Q3_K
    {
        constexpr int32_t dim = 512;
        constexpr int32_t nb = dim / 256;
        std::vector<RefQ3_K> emb(static_cast<size_t>(n_tokens) * nb);
        for (auto& blk : emb) {
            for (auto& v : blk.hmask) v = rng.next_u8();
            for (auto& v : blk.qs) v = rng.next_u8();
            for (auto& v : blk.scales) v = rng.next_u8();
            blk.d = f32_to_f16_ref(rng.next_f32(-0.25f, 0.25f));
        }
        std::vector<float> got(dim, 0.0f);
        strix::avx512::extract_embedding_row(strix::GgmlType::Q3_K, reinterpret_cast<const uint8_t*>(emb.data()), tok, dim, got.data());
        std::vector<float> ref(dim, 0.0f);
        float* y = ref.data();
        constexpr uint32_t kmask1 = 0x03030303u, kmask2 = 0x0f0f0f0fu;
        for (int b = 0; b < nb; ++b) {
            const auto& blk = emb[static_cast<size_t>(tok) * nb + b];
            const float d_all = f16_to_f32_ref(blk.d);
            const uint8_t* q = blk.qs;
            const uint8_t* hm = blk.hmask;
            uint8_t m = 1;
            uint32_t aux[4];
            std::memcpy(aux, blk.scales, 12);
            const uint32_t tmp = aux[2];
            aux[2] = ((aux[0] >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4);
            aux[3] = ((aux[1] >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4);
            aux[0] = (aux[0] & kmask2)        | (((tmp >> 0) & kmask1) << 4);
            aux[1] = (aux[1] & kmask2)        | (((tmp >> 2) & kmask1) << 4);
            const auto* scales = reinterpret_cast<const int8_t*>(aux);
            int is = 0;
            for (int n = 0; n < 256; n += 128) {
                int shift = 0;
                for (int j = 0; j < 4; ++j) {
                    float dl = d_all * static_cast<float>(scales[is++] - 32);
                    for (int l = 0; l < 16; ++l)
                        *y++ = dl * static_cast<float>(static_cast<int8_t>((q[l] >> shift) & 3) - ((hm[l] & m) ? 0 : 4));
                    dl = d_all * static_cast<float>(scales[is++] - 32);
                    for (int l = 0; l < 16; ++l)
                        *y++ = dl * static_cast<float>(static_cast<int8_t>((q[l + 16] >> shift) & 3) - ((hm[l + 16] & m) ? 0 : 4));
                    shift += 2;
                    m <<= 1;
                }
                q += 32;
            }
        }
        for (int i = 0; i < dim; ++i) EXPECT_NEAR(got[i], ref[i], 1e-6f, "emb_Q3_K");
    }

    // Q4_K
    {
        constexpr int32_t dim = 512;
        constexpr int32_t nb = dim / 256;
        std::vector<RefQ4_K> emb(static_cast<size_t>(n_tokens) * nb);
        for (auto& blk : emb) {
            blk.d    = f32_to_f16_ref(rng.next_f32(0.01f, 0.2f));
            blk.dmin = f32_to_f16_ref(rng.next_f32(0.01f, 0.2f));
            for (auto& v : blk.scales) v = rng.next_u8();
            for (auto& v : blk.qs) v = rng.next_u8();
        }
        std::vector<float> got(dim, 0.0f);
        strix::avx512::extract_embedding_row(strix::GgmlType::Q4_K, reinterpret_cast<const uint8_t*>(emb.data()), tok, dim, got.data());
        for (int b = 0; b < nb; ++b) {
            const auto& blk = emb[static_cast<size_t>(tok) * nb + b];
            const float d = f16_to_f32_ref(blk.d), dmin = f16_to_f32_ref(blk.dmin);
            for (int j = 0; j < 4; ++j) {
                uint8_t sc0, m0, sc1, m1;
                ref_get_scale_min_k4(2 * j, blk.scales, sc0, m0);
                ref_get_scale_min_k4(2 * j + 1, blk.scales, sc1, m1);
                for (int l = 0; l < 32; ++l) {
                    const float r0 = d * sc0 * static_cast<float>(blk.qs[j * 32 + l] & 0x0F) - dmin * m0;
                    const float r1 = d * sc1 * static_cast<float>(blk.qs[j * 32 + l] >> 4)   - dmin * m1;
                    EXPECT_NEAR(got[b * 256 + j * 64 + l],      r0, 1e-5f, "emb_Q4_K_lo");
                    EXPECT_NEAR(got[b * 256 + j * 64 + l + 32], r1, 1e-5f, "emb_Q4_K_hi");
                }
            }
        }
    }

    // Q5_K
    {
        constexpr int32_t dim = 512;
        constexpr int32_t nb = dim / 256;
        std::vector<RefQ5_K> emb(static_cast<size_t>(n_tokens) * nb);
        for (auto& blk : emb) {
            blk.d    = f32_to_f16_ref(rng.next_f32(0.01f, 0.2f));
            blk.dmin = f32_to_f16_ref(rng.next_f32(0.01f, 0.2f));
            for (auto& v : blk.scales) v = rng.next_u8();
            for (auto& v : blk.qh) v = rng.next_u8();
            for (auto& v : blk.qs) v = rng.next_u8();
        }
        std::vector<float> got(dim, 0.0f);
        strix::avx512::extract_embedding_row(strix::GgmlType::Q5_K, reinterpret_cast<const uint8_t*>(emb.data()), tok, dim, got.data());
        for (int b = 0; b < nb; ++b) {
            const auto& blk = emb[static_cast<size_t>(tok) * nb + b];
            const float d = f16_to_f32_ref(blk.d), dmin = f16_to_f32_ref(blk.dmin);
            uint8_t u1 = 1, u2 = 2;
            for (int j = 0; j < 4; ++j) {
                uint8_t sc0, m0, sc1, m1;
                ref_get_scale_min_k4(2 * j, blk.scales, sc0, m0);
                ref_get_scale_min_k4(2 * j + 1, blk.scales, sc1, m1);
                for (int l = 0; l < 32; ++l) {
                    const uint8_t lo = static_cast<uint8_t>((blk.qs[j * 32 + l] & 0x0F) + ((blk.qh[l] & u1) ? 16 : 0));
                    const uint8_t hi = static_cast<uint8_t>((blk.qs[j * 32 + l] >> 4)   + ((blk.qh[l] & u2) ? 16 : 0));
                    EXPECT_NEAR(got[b * 256 + j * 64 + l],      d * sc0 * lo - dmin * m0, 1e-5f, "emb_Q5_K_lo");
                    EXPECT_NEAR(got[b * 256 + j * 64 + l + 32], d * sc1 * hi - dmin * m1, 1e-5f, "emb_Q5_K_hi");
                }
                u1 <<= 2;
                u2 <<= 2;
            }
        }
    }

    // Q6_K
    {
        constexpr int32_t dim = 512;
        constexpr int32_t nb = dim / 256;
        std::vector<RefQ6_K> emb(static_cast<size_t>(n_tokens) * nb);
        for (auto& blk : emb) {
            for (auto& v : blk.ql) v = rng.next_u8();
            for (auto& v : blk.qh) v = rng.next_u8();
            for (auto& v : blk.scales) v = rng.next_i8();
            blk.d = f32_to_f16_ref(rng.next_f32(-0.1f, 0.1f));
        }
        std::vector<float> got(dim, 0.0f);
        strix::avx512::extract_embedding_row(strix::GgmlType::Q6_K, reinterpret_cast<const uint8_t*>(emb.data()), tok, dim, got.data());
        for (int b = 0; b < nb; ++b) {
            const auto& blk = emb[static_cast<size_t>(tok) * nb + b];
            const float d = f16_to_f32_ref(blk.d);
            for (int half = 0; half < 2; ++half) {
                const uint8_t* ql = blk.ql + half * 64;
                const uint8_t* qh = blk.qh + half * 32;
                const int8_t*  sc = blk.scales + half * 8;
                const int base = b * 256 + half * 128;
                for (int l = 0; l < 32; ++l) {
                    const int is = l / 16;
                    const int8_t q1 = static_cast<int8_t>(((ql[l +  0] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32);
                    const int8_t q2 = static_cast<int8_t>(((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32);
                    const int8_t q3 = static_cast<int8_t>(((ql[l +  0] >>  4) | (((qh[l] >> 4) & 3) << 4)) - 32);
                    const int8_t q4 = static_cast<int8_t>(((ql[l + 32] >>  4) | (((qh[l] >> 6) & 3) << 4)) - 32);
                    EXPECT_NEAR(got[base + l +  0], d * sc[is + 0] * q1, 1e-5f, "emb_Q6_K_q1");
                    EXPECT_NEAR(got[base + l + 32], d * sc[is + 2] * q2, 1e-5f, "emb_Q6_K_q2");
                    EXPECT_NEAR(got[base + l + 64], d * sc[is + 4] * q3, 1e-5f, "emb_Q6_K_q3");
                    EXPECT_NEAR(got[base + l + 96], d * sc[is + 6] * q4, 1e-5f, "emb_Q6_K_q4");
                }
            }
        }
    }

    // Unsupported type fallback -> zero-fill
    {
        std::vector<uint8_t> dummy(64, 0xAB);
        std::vector<float> got(32, 42.0f);
        strix::avx512::extract_embedding_row(strix::GgmlType::I8, dummy.data(), 0, 32, got.data());
        for (float v : got) EXPECT_TRUE(v == 0.0f, "unsupported GgmlType zero-fills dst_out");
    }
}

// ============================================================================
// 4. shortlist_q4_k_packed_bytes, shortlist_q4_k_pack, shortlist_lmhead_q4_k
// ============================================================================
void test_shortlist_q4_k() {
    std::printf("[test] 4. shortlist_q4_k_pack & shortlist_lmhead_q4_k (12T 4-row + remainder + argmax)...\n");
    TestRng rng{404};
    constexpr int32_t n_rows = 259; // non-multiple of 4 -> tests 64 quads (256 rows) + 3 remainder rows!
    constexpr int32_t dim = 512;
    constexpr int32_t nb = dim / 256;

    const size_t expected_bytes = static_cast<size_t>(n_rows) * nb * sizeof(RefQ4_K);
    EXPECT_TRUE(strix::avx512::shortlist_q4_k_packed_bytes(n_rows, dim) == expected_bytes,
                "shortlist_q4_k_packed_bytes matches exact byte size");

    std::vector<RefQ4_K> W(static_cast<size_t>(n_rows) * nb);
    for (auto& blk : W) {
        blk.d    = f32_to_f16_ref(rng.next_f32(0.005f, 0.05f));
        blk.dmin = f32_to_f16_ref(rng.next_f32(0.005f, 0.05f));
        for (auto& s : blk.scales) s = rng.next_u8();
        for (auto& q : blk.qs) q = rng.next_u8();
    }

    std::vector<uint8_t> packed(expected_bytes, 0);
    strix::avx512::shortlist_q4_k_pack(reinterpret_cast<const uint8_t*>(W.data()), packed.data(), n_rows, dim);
    EXPECT_TRUE(std::memcmp(W.data(), packed.data(), expected_bytes) == 0, "shortlist_q4_k_pack preserves bytes");

    std::vector<float> h_in(dim);
    for (float& v : h_in) v = rng.next_f32(-1.5f, 1.5f);

    // Scalar Q8_K activation quantization + Q4_K dot reference
    struct RefQ8K { int8_t qs[256]; float d; int16_t bsums[16]; };
    std::vector<RefQ8K> xq(nb);
    for (int b = 0; b < nb; ++b) {
        float amax = 0.0f;
        for (int i = 0; i < 256; ++i) amax = std::max(amax, std::fabs(h_in[b * 256 + i]));
        const float d = amax / 127.0f;
        const float id = d > 0.0f ? 1.0f / d : 0.0f;
        xq[b].d = d;
        for (int g = 0; g < 16; ++g) {
            int32_t s = 0;
            for (int l = 0; l < 16; ++l) {
                int32_t q = static_cast<int32_t>(std::nearbyintf(h_in[b * 256 + g * 16 + l] * id));
                q = std::max(-127, std::min(127, q));
                xq[b].qs[g * 16 + l] = static_cast<int8_t>(q);
                s += q;
            }
            xq[b].bsums[g] = static_cast<int16_t>(s);
        }
    }

    std::vector<float> ref_logits(n_rows, 0.0f);
    int32_t ref_argmax_idx = 0;
    float ref_argmax_val = -std::numeric_limits<float>::infinity();
    for (int32_t r = 0; r < n_rows; ++r) {
        double acc = 0.0;
        for (int b = 0; b < nb; ++b) {
            const auto& blk = W[static_cast<size_t>(r) * nb + b];
            uint8_t sc[8], mn[8];
            for (int j = 0; j < 8; ++j) ref_get_scale_min_k4(j, blk.scales, sc[j], mn[j]);
            int32_t m_dot = 0;
            for (int s = 0; s < 8; ++s) {
                m_dot += static_cast<int32_t>(mn[s]) *
                         (static_cast<int32_t>(xq[b].bsums[2 * s]) + static_cast<int32_t>(xq[b].bsums[2 * s + 1]));
            }
            int32_t sumi = 0;
            for (int j = 0; j < 4; ++j) {
                int32_t d_lo = 0, d_hi = 0;
                for (int l = 0; l < 32; ++l) {
                    const uint8_t q = blk.qs[j * 32 + l];
                    d_lo += static_cast<int32_t>(q & 0x0F) * static_cast<int32_t>(xq[b].qs[j * 64 + l]);
                    d_hi += static_cast<int32_t>(q >> 4)   * static_cast<int32_t>(xq[b].qs[j * 64 + 32 + l]);
                }
                sumi += d_lo * static_cast<int32_t>(sc[2 * j]) + d_hi * static_cast<int32_t>(sc[2 * j + 1]);
            }
            const float dd = f16_to_f32_ref(blk.d) * xq[b].d;
            const float dm = f16_to_f32_ref(blk.dmin) * xq[b].d;
            acc += static_cast<double>(dd) * static_cast<double>(sumi)
                 - static_cast<double>(dm) * static_cast<double>(m_dot);
        }
        ref_logits[r] = static_cast<float>(acc);
        if (ref_logits[r] > ref_argmax_val) {
            ref_argmax_val = ref_logits[r];
            ref_argmax_idx = r;
        }
    }

    std::vector<float> got_logits(n_rows, -999.0f);
    int32_t got_argmax_idx = -1;
    float got_argmax_val = 0.0f;
    strix::avx512::shortlist_lmhead_q4_k(packed.data(), n_rows, dim, h_in.data(),
                                         got_logits.data(), &got_argmax_idx, &got_argmax_val);

    for (int32_t r = 0; r < n_rows; ++r) {
        const float tol = 1e-4f * std::max(1.0f, std::fabs(ref_logits[r]));
        EXPECT_NEAR(got_logits[r], ref_logits[r], tol, "shortlist_lmhead_q4_k");
    }
    EXPECT_TRUE(got_argmax_idx == ref_argmax_idx, "shortlist_lmhead_q4_k exact argmax_idx parity");
    EXPECT_NEAR(got_argmax_val, ref_argmax_val, 1e-4f * std::max(1.0f, std::fabs(ref_argmax_val)), "shortlist_lmhead_q4_k argmax_val");

    // Zero-activation edge case
    std::vector<float> h_zero(dim, 0.0f);
    std::vector<float> got_zero(n_rows, 1.0f);
    strix::avx512::shortlist_lmhead_q4_k(packed.data(), n_rows, dim, h_zero.data(), got_zero.data(), nullptr, nullptr);
    for (float v : got_zero) EXPECT_NEAR(v, 0.0f, 1e-6f, "shortlist_lmhead_q4_k_zero_h");
}

// ============================================================================
// 5. csv_svd_select_candidates (rank=64 specialized + general rank=37)
// ============================================================================
void test_csv_svd_rank(int32_t R, int32_t D) {
    TestRng rng{static_cast<uint64_t>(500 + R * 13 + D)};
    constexpr int32_t V = 512;
    constexpr int32_t C = 19;
    constexpr int32_t top_m = 24;

    std::vector<float> v_r(static_cast<size_t>(R) * D);
    for (float& v : v_r) v = rng.next_f32(-0.15f, 0.15f);
    std::vector<int8_t> w_tilde_q8(static_cast<size_t>(V) * R);
    for (int8_t& w : w_tilde_q8) w = rng.next_i8();
    std::vector<float> w_tilde_sc(V);
    for (float& s : w_tilde_sc) s = rng.next_f32(0.002f, 0.02f);
    std::vector<uint16_t> centroids_f16(static_cast<size_t>(C) * D);
    for (uint16_t& h : centroids_f16) h = f32_to_f16_ref(rng.next_f32(-0.5f, 0.5f));
    std::vector<uint16_t> cluster_id(V);
    for (int32_t i = 0; i < V; ++i) cluster_id[i] = static_cast<uint16_t>(rng.next_u32() % C);
    std::vector<uint16_t> rho_f16(V);
    for (uint16_t& h : rho_f16) h = f32_to_f16_ref(rng.next_f32(0.01f, 0.3f));

    std::vector<float> h_in(D);
    for (float& v : h_in) v = rng.next_f32(-1.0f, 1.0f);

    // Scalar reference upper bounds
    std::vector<float> h_par(R, 0.0f);
    std::vector<float> h_perp = h_in;
    for (int32_t j = 0; j < R; ++j) {
        double pj = 0.0;
        for (int32_t d = 0; d < D; ++d) pj += static_cast<double>(v_r[static_cast<size_t>(j) * D + d]) * h_in[d];
        h_par[j] = static_cast<float>(pj);
        for (int32_t d = 0; d < D; ++d) h_perp[d] -= h_par[j] * v_r[static_cast<size_t>(j) * D + d];
    }
    double norm2 = 0.0;
    for (float v : h_perp) norm2 += static_cast<double>(v) * v;
    const float norm_h_perp = std::sqrt(static_cast<float>(std::max(0.0, norm2)));

    std::vector<float> cluster_dots(C, 0.0f);
    for (int32_t c = 0; c < C; ++c) {
        double s = 0.0;
        for (int32_t d = 0; d < D; ++d) s += static_cast<double>(f16_to_f32_ref(centroids_f16[static_cast<size_t>(c) * D + d])) * h_perp[d];
        cluster_dots[c] = static_cast<float>(s);
    }
    std::vector<float> ref_ubs(V, 0.0f);
    for (int32_t i = 0; i < V; ++i) {
        double par = 0.0;
        for (int32_t j = 0; j < R; ++j) par += static_cast<double>(w_tilde_q8[static_cast<size_t>(i) * R + j]) * h_par[j];
        ref_ubs[i] = static_cast<float>(par) * w_tilde_sc[i]
                   + cluster_dots[cluster_id[i]]
                   + f16_to_f32_ref(rho_f16[i]) * norm_h_perp;
    }

    strix::avx512::CsvSvdSidecarView view{};
    view.vocab_size = V;
    view.dim = D;
    view.rank = R;
    view.n_clusters = C;
    view.v_r = v_r.data();
    view.w_tilde_q8 = w_tilde_q8.data();
    view.w_tilde_sc = w_tilde_sc.data();
    view.centroids_f16 = centroids_f16.data();
    view.cluster_id = cluster_id.data();
    view.rho_f16 = rho_f16.data();

    const int32_t pinned[3] = {0, V - 1, 999999}; // last is out of range and must be ignored
    std::vector<int32_t> out_ids(top_m + 4, -1);
    std::vector<float> out_ubs(top_m + 4, 0.0f);
    std::vector<float> scratch_ubs(V, 0.0f);

    const float temp = 0.8f;
    const float log_shift = 2.0f;
    const auto sel = strix::avx512::csv_svd_select_candidates(
        view, h_in.data(), top_m, pinned, 3, out_ids.data(), out_ubs.data(), scratch_ubs.data(), temp, log_shift);

    for (int32_t i = 0; i < V; ++i) {
        const float tol = 1e-4f * std::max(1.0f, std::fabs(ref_ubs[i]));
        EXPECT_NEAR(scratch_ubs[i], ref_ubs[i], tol, "csv_svd_all_ubs");
    }

    EXPECT_TRUE(sel.n_selected >= top_m && sel.n_selected <= top_m + 2, "csv_svd n_selected in expected bounds");
    // Verify top_m are sorted descending
    for (int32_t k = 1; k < top_m; ++k) {
        EXPECT_TRUE(out_ubs[k - 1] >= out_ubs[k], "csv_svd top_m sorted descending");
    }
    // Verify pinned valid IDs are present
    std::vector<uint8_t> is_sel(V, 0);
    for (int32_t k = 0; k < sel.n_selected; ++k) {
        EXPECT_TRUE(out_ids[k] >= 0 && out_ids[k] < V, "csv_svd selected ID in range");
        EXPECT_TRUE(is_sel[out_ids[k]] == 0, "csv_svd no duplicate selected IDs");
        is_sel[out_ids[k]] = 1;
    }
    EXPECT_TRUE(is_sel[0] == 1 && is_sel[V - 1] == 1, "csv_svd pinned IDs force-included");

    // Verify exact max_unselected_ub and z_rem_max against unselected tokens
    float ref_max_unsel = -std::numeric_limits<float>::infinity();
    double ref_z_rem = 0.0;
    for (int32_t i = 0; i < V; ++i) {
        if (!is_sel[i]) {
            ref_max_unsel = std::max(ref_max_unsel, scratch_ubs[i]);
            ref_z_rem += std::exp((static_cast<double>(scratch_ubs[i]) - log_shift) / temp);
        }
    }
    EXPECT_NEAR(sel.max_unselected_ub, ref_max_unsel, 1e-6f, "csv_svd max_unselected_ub");
    EXPECT_TRUE(std::fabs(sel.z_rem_max - ref_z_rem) <= 1e-5 * std::max(1.0, ref_z_rem), "csv_svd z_rem_max");
    EXPECT_TRUE(out_ubs[top_m - 1] >= sel.max_unselected_ub - 1e-6f, "csv_svd top_m >= all unselected UBs");
}

void test_csv_svd() {
    std::printf("[test] 5. csv_svd_select_candidates (R=64/D=256 fast path + R=37/D=131 general path)...\n");
    test_csv_svd_rank(64, 256);
    test_csv_svd_rank(37, 131);
}

// ============================================================================
// 6. sample_greedy & sample_top_k_top_p
// ============================================================================
void test_samplers() {
    std::printf("[test] 6. sample_greedy (ties, NaN, tails) & sample_top_k_top_p...\n");
    TestRng rng{606};

    for (int32_t V : {1, 5, 8, 15, 16, 17, 1027}) {
        std::vector<float> logits(V);
        for (float& l : logits) l = rng.next_f32(-20.0f, 20.0f);
        int32_t ref_idx = 0;
        float ref_val = -std::numeric_limits<float>::infinity();
        for (int32_t i = 0; i < V; ++i) {
            if (logits[i] > ref_val) { ref_val = logits[i]; ref_idx = i; }
        }
        float got_val = 0.0f;
        const int32_t got_idx = strix::avx512::sample_greedy(logits.data(), V, &got_val);
        EXPECT_TRUE(got_idx == ref_idx, "sample_greedy exact argmax index");
        EXPECT_NEAR(got_val, ref_val, 0.0f, "sample_greedy exact max value");
    }

    // Lowest-index tie-breaking (same lane, cross-lane, and scalar tail) + NaN immunity
    {
        std::vector<float> logits(35, -10.0f);
        logits[0]  = std::numeric_limits<float>::quiet_NaN();
        logits[3]  = 7.5f; // earliest max -> MUST win!
        logits[5]  = 7.5f; // tie in same 8-wide vector
        logits[11] = 7.5f; // tie in same lane (3 + 8)
        logits[19] = 7.5f; // tie in same 16-wide lane (3 + 16)
        logits[33] = 7.5f; // tie in scalar tail
        logits[20] = std::numeric_limits<float>::quiet_NaN();
        float mv = 0.0f;
        const int32_t idx = strix::avx512::sample_greedy(logits.data(), 35, &mv);
        EXPECT_TRUE(idx == 3 && mv == 7.5f, "sample_greedy preserves lowest index on ties & ignores NaNs");
    }

    // sample_top_k_top_p
    {
        std::vector<float> logits(256);
        for (int i = 0; i < 256; ++i) logits[i] = -5.0f + 0.01f * static_cast<float>(i);
        logits[77] = 12.0f;
        logits[199] = 11.5f;
        logits[42] = 11.2f;

        uint64_t s1 = 42, s2 = 42;
        EXPECT_TRUE(strix::avx512::sample_top_k_top_p(logits.data(), 256, 0.0f, 10, 0.9f, &s1) == 77,
                    "sample_top_k_top_p T=0 matches greedy");
        EXPECT_TRUE(strix::avx512::sample_top_k_top_p(logits.data(), 256, 1.0f, 1, 0.9f, &s1) == 77,
                    "sample_top_k_top_p top_k=1 matches greedy");

        s1 = 0xDEADBEEF12345678ULL;
        s2 = s1;
        for (int iter = 0; iter < 32; ++iter) {
            const int32_t t1 = strix::avx512::sample_top_k_top_p(logits.data(), 256, 0.8f, 3, 0.95f, &s1);
            const int32_t t2 = strix::avx512::sample_top_k_top_p(logits.data(), 256, 0.8f, 3, 0.95f, &s2);
            EXPECT_TRUE(t1 == t2, "sample_top_k_top_p deterministic with same RNG state");
            EXPECT_TRUE(t1 == 77 || t1 == 199 || t1 == 42, "sample_top_k_top_p respects top_k=3");
        }
    }
}

// ============================================================================
// 7. tmac_vbmi_gemv_2bit
// ============================================================================
void test_tmac_2bit() {
    std::printf("[test] 7. tmac_vbmi_gemv_2bit (128x288, 2 tiles x 3 groups, 8T)...\n");
    TestRng rng{707};
    constexpr int32_t n_rows = 128;
    constexpr int32_t n_cols = 288;
    constexpr int32_t n_tiles = n_rows / 64;
    constexpr int32_t n_groups = n_cols / 96;

    std::vector<uint8_t> packed(static_cast<size_t>(n_tiles) * n_groups * 8 * 192);
    for (uint8_t& b : packed) b = rng.next_u8();
    std::vector<float> scales(static_cast<size_t>(n_tiles) * n_groups * 64);
    for (float& s : scales) s = rng.next_f32(-0.25f, 0.25f);
    std::vector<float> x_in(n_cols);
    for (float& x : x_in) x = rng.next_f32(-2.0f, 2.0f);

    // Scalar reference matching exact 2-bit T-MAC LUT quantization
    static constexpr int8_t LEVELS[4] = {-3, -1, 1, 3};
    std::vector<float> ref(n_rows, 0.0f);
    for (int32_t tile = 0; tile < n_tiles; ++tile) {
        const uint8_t* w_tile = packed.data() + static_cast<size_t>(tile) * n_groups * (8 * 192);
        const float*   s_tile = scales.data() + static_cast<size_t>(tile) * n_groups * 64;
        for (int32_t g = 0; g < n_groups; ++g) {
            const float* xg = x_in.data() + static_cast<size_t>(g) * 96;
            const uint8_t* wg = w_tile + static_cast<size_t>(g) * (8 * 192);
            const float*   sg = s_tile + static_cast<size_t>(g) * 64;
            for (int q = 0; q < 8; ++q) {
                const float* xq = xg + q * 12;
                float max_tri = 0.0f;
                for (int t = 0; t < 4; ++t) {
                    const float s = 3.0f * (std::fabs(xq[t * 3 + 0]) + std::fabs(xq[t * 3 + 1]) + std::fabs(xq[t * 3 + 2]));
                    if (s > max_tri) max_tri = s;
                }
                const float sc = max_tri / 31.0f;
                const float isc = sc > 0.0f ? 1.0f / sc : 0.0f;
                int8_t luts[4][64];
                for (int t = 0; t < 4; ++t) {
                    const float s0 = xq[t * 3 + 0] * isc;
                    const float s1 = xq[t * 3 + 1] * isc;
                    const float s2 = xq[t * 3 + 2] * isc;
                    for (int q2 = 0; q2 < 4; ++q2) {
                        for (int q1 = 0; q1 < 4; ++q1) {
                            for (int q0 = 0; q0 < 4; ++q0) {
                                const float val = LEVELS[q0] * s0 + LEVELS[q1] * s1 + LEVELS[q2] * s2;
                                int32_t iv = static_cast<int32_t>(std::nearbyintf(val));
                                iv = std::max(-31, std::min(31, iv));
                                luts[t][q2 * 16 + q1 * 4 + q0] = static_cast<int8_t>(iv);
                            }
                        }
                    }
                }
                const uint8_t* p = wg + q * 192;
                for (int r = 0; r < 64; ++r) {
                    const uint8_t b0 = p[r + 0], b1 = p[r + 64], b2 = p[r + 128];
                    const uint8_t i0 = b0 & 0x3Fu;
                    const uint8_t i1 = b1 & 0x3Fu;
                    const uint8_t i2 = b2 & 0x3Fu;
                    const uint8_t i3 = static_cast<uint8_t>(((b0 >> 6) & 0x03u) |
                                                            (((b1 >> 6) & 0x03u) << 2) |
                                                            (((b2 >> 6) & 0x03u) << 4));
                    const int8_t s8 = static_cast<int8_t>(luts[0][i0] + luts[1][i1] + luts[2][i2] + luts[3][i3]);
                    ref[tile * 64 + r] += static_cast<float>(s8) * (sg[r] * sc);
                }
            }
        }
    }

    std::vector<float> got(n_rows, -999.0f);
    strix::avx512::tmac_vbmi_gemv_2bit(packed.data(), scales.data(), x_in.data(), got.data(), n_rows, n_cols);
    for (int32_t r = 0; r < n_rows; ++r) {
        const float tol = 1e-4f * std::max(1.0f, std::fabs(ref[r]));
        EXPECT_NEAR(got[r], ref[r], tol, "tmac_vbmi_gemv_2bit");
    }
}

// ============================================================================
// 8. StrixSpinPool concurrency, sleep-wake, & multi-caller contention test
// ============================================================================
void test_spin_pool_concurrency() {
    std::printf("[test] 8. StrixSpinPool concurrency (4T/8T/12T bursts + WaitOnAddress/futex sleep-wake + 2-caller contention)...\n");
    TestRng rng{808};

    constexpr int32_t n_heads = 16, head_dim = 128;
    std::vector<uint8_t> fp8_table(static_cast<size_t>(n_heads) * head_dim);
    for (auto& b : fp8_table) b = rng.next_u8();
    int64_t row_ids[n_heads];
    for (int h = 0; h < n_heads; ++h) row_ids[h] = h;

    std::vector<float> ref_fp8(static_cast<size_t>(n_heads) * head_dim, 0.0f);
    strix::avx512::ple_gather_dequant_fp8_e4m3(fp8_table.data(), row_ids, n_heads, head_dim, ref_fp8.data(), 1.0f, false);

    constexpr int32_t q4_rows = 64, q4_dim = 256;
    std::vector<RefQ4_K> W(q4_rows);
    for (auto& blk : W) {
        blk.d = f32_to_f16_ref(0.05f);
        blk.dmin = f32_to_f16_ref(0.02f);
        for (auto& s : blk.scales) s = rng.next_u8();
        for (auto& q : blk.qs) q = rng.next_u8();
    }
    std::vector<float> h_in(q4_dim);
    for (float& v : h_in) v = rng.next_f32(-1.0f, 1.0f);
    std::vector<float> ref_q4(q4_rows, 0.0f);
    strix::avx512::shortlist_lmhead_q4_k(reinterpret_cast<const uint8_t*>(W.data()), q4_rows, q4_dim,
                                         h_in.data(), ref_q4.data(), nullptr, nullptr);

    // Burst 1: rapid alternating 4T and 12T calls
    for (int iter = 0; iter < 50; ++iter) {
        std::vector<float> got_fp8(ref_fp8.size(), 0.0f);
        std::vector<float> got_q4(q4_rows, 0.0f);
        strix::avx512::ple_gather_dequant_fp8_e4m3(fp8_table.data(), row_ids, n_heads, head_dim, got_fp8.data(), 1.0f, true);
        strix::avx512::shortlist_lmhead_q4_k(reinterpret_cast<const uint8_t*>(W.data()), q4_rows, q4_dim,
                                             h_in.data(), got_q4.data(), nullptr, nullptr);
        EXPECT_TRUE(std::memcmp(got_fp8.data(), ref_fp8.data(), ref_fp8.size() * sizeof(float)) == 0,
                    "spin pool burst1 fp8 exact parity");
        EXPECT_TRUE(std::memcmp(got_q4.data(), ref_q4.data(), ref_q4.size() * sizeof(float)) == 0,
                    "spin pool burst1 q4 exact parity");
    }

    // Sleep 50 ms so all workers exhaust spin loop and park on WaitOnAddress / futex
    std::this_thread::sleep_for(std::chrono::milliseconds(50));

    // Burst 2: wake from sleep under 2-thread external caller contention
    int t1_ok = 1, t2_ok = 1;
    std::thread th1([&]() {
        std::vector<float> got_fp8(ref_fp8.size(), 0.0f);
        for (int i = 0; i < 40; ++i) {
            strix::avx512::ple_gather_dequant_fp8_e4m3(fp8_table.data(), row_ids, n_heads, head_dim, got_fp8.data(), 1.0f, true);
            if (std::memcmp(got_fp8.data(), ref_fp8.data(), ref_fp8.size() * sizeof(float)) != 0) {
                t1_ok = 0;
                break;
            }
        }
    });
    std::thread th2([&]() {
        std::vector<float> got_q4(q4_rows, 0.0f);
        for (int i = 0; i < 40; ++i) {
            strix::avx512::shortlist_lmhead_q4_k(reinterpret_cast<const uint8_t*>(W.data()), q4_rows, q4_dim,
                                                 h_in.data(), got_q4.data(), nullptr, nullptr);
            if (std::memcmp(got_q4.data(), ref_q4.data(), ref_q4.size() * sizeof(float)) != 0) {
                t2_ok = 0;
                break;
            }
        }
    });
    th1.join();
    th2.join();
    EXPECT_TRUE(t1_ok == 1 && t2_ok == 1, "spin pool sleep-wake + multi-caller contention exact parity");
}

// ============================================================================
// 9. Vulkan Round-2 Shaders Parity & Throughput Verification
// ============================================================================
#ifndef STRIX_DEFAULT_SHADER_DIR
#define STRIX_DEFAULT_SHADER_DIR "build-win/shaders"
#endif

struct TestPcQuantQ8 { uint64_t x, xq, xds; uint32_t K, B; };
struct TestPcHcMix   { uint64_t a, b, c, d, e; uint32_t mode, p0, p1, p2; float eps; uint32_t _pad; };
struct TestPcGdnConv {
    uint64_t qkvz, conv_w, conv_st, conv_out, ba, ssm_a, ssm_dt, conv_snap, tree_parents;
    uint32_t mode, batch, flags; float eps;
};
struct TestPcGdnRec  { uint64_t conv_out, ba, state, y, qkvz, ssm_norm; uint32_t mode, batch, flags; float eps; };
struct TestPcGemmQ   { uint64_t w, xq, xds, y; uint32_t K, N, B, flags; };
struct TestPcMoeGU   {
    uint64_t wg, wu, xq, xds, out, idx_a, idx_b, idx_c, idx_d, idx_e, g_str, u_str;
    uint32_t K, N, B, pad; uint64_t out_ds, pad2;
};
struct TestPcMoeDn   {
    uint64_t wd, xq, xds, out, idx_a, idx_b, idx_c, idx_d, sh_gate, d_str, moe_xds, sh_xds;
    uint32_t K, N, B, pad;
};
struct TestPcQ6KToQ2K  { uint64_t src, dst; uint32_t K, N; };
struct TestPcTopkRadix {
    uint64_t logits, s_vals, s_ids, out_ids, out_vals, ctrl;
    uint32_t V, K, n_chunks, batch;
};
struct TestPcLmIndexed {
    uint64_t w, x, _unused, cand_ids, out;
    uint32_t K, n_cands, batch, pad;
};

void dequant_q2k_row_ref(const uint8_t* w_base, uint32_t row, uint32_t K, std::vector<float>& out) {
    out.assign(K, 0.0f);
    const uint32_t nb = K >> 8;
    const auto* blks = reinterpret_cast<const RefQ2_K*>(w_base) + size_t(row) * nb;
    for (uint32_t b = 0; b < nb; ++b) {
        const float d   = f16_to_f32_ref(blks[b].d);
        const float min = f16_to_f32_ref(blks[b].dmin);
        const uint8_t* q = blks[b].qs;
        int is = 0;
        for (int n = 0; n < 256; n += 128) {
            int shift = 0;
            for (int j = 0; j < 4; ++j) {
                uint8_t sc = blks[b].scales[is++];
                float dl = d * float(sc & 0x0F);
                float ml = min * float(sc >> 4);
                for (int l = 0; l < 16; ++l) {
                    out[b * 256 + n + j * 32 + l] = dl * float((q[l] >> shift) & 3) - ml;
                }
                sc = blks[b].scales[is++];
                dl = d * float(sc & 0x0F);
                ml = min * float(sc >> 4);
                for (int l = 0; l < 16; ++l) {
                    out[b * 256 + n + j * 32 + 16 + l] = dl * float((q[l + 16] >> shift) & 3) - ml;
                }
                shift += 2;
            }
            q += 32;
        }
    }
}

void fill_q4_k_mat(TestRng& rng, std::vector<RefQ4_K>& out, uint32_t N, uint32_t K) {
    const uint32_t nb = K >> 8;
    out.resize(size_t(N) * nb);
    for (auto& b : out) {
        b.d    = f32_to_f16_ref(rng.next_f32(0.001f, 0.005f));
        b.dmin = f32_to_f16_ref(rng.next_f32(0.0005f, 0.003f));
        for (auto& s : b.scales) s = rng.next_u8();
        for (auto& q : b.qs)     q = rng.next_u8();
    }
}

void fill_q5_k_mat(TestRng& rng, std::vector<RefQ5_K>& out, uint32_t N, uint32_t K) {
    const uint32_t nb = K >> 8;
    out.resize(size_t(N) * nb);
    for (auto& b : out) {
        b.d    = f32_to_f16_ref(rng.next_f32(0.001f, 0.005f));
        b.dmin = f32_to_f16_ref(rng.next_f32(0.0005f, 0.003f));
        for (auto& s : b.scales) s = rng.next_u8();
        for (auto& h : b.qh)     h = rng.next_u8();
        for (auto& q : b.qs)     q = rng.next_u8();
    }
}

void fill_q6_k_mat(TestRng& rng, std::vector<RefQ6_K>& out, uint32_t N, uint32_t K) {
    const uint32_t nb = K >> 8;
    out.resize(size_t(N) * nb);
    for (auto& b : out) {
        b.d = f32_to_f16_ref(rng.next_f32(0.001f, 0.005f));
        for (auto& s : b.scales) s = static_cast<int8_t>((int(rng.next_u8()) % 63) - 31);
        for (auto& q : b.ql)     q = rng.next_u8();
        for (auto& h : b.qh)     h = rng.next_u8();
    }
}

void fill_q8_0_mat(TestRng& rng, std::vector<RefQ8_0>& out, uint32_t N, uint32_t K) {
    const uint32_t nb = K >> 5;
    out.resize(size_t(N) * nb);
    for (auto& b : out) {
        b.d = f32_to_f16_ref(rng.next_f32(0.001f, 0.005f));
        for (auto& q : b.qs) q = rng.next_i8();
    }
}

void fill_q3_k_mat(TestRng& rng, std::vector<RefQ3_K>& out, uint32_t N, uint32_t K) {
    const uint32_t nb = K >> 8;
    out.resize(size_t(N) * nb);
    for (auto& b : out) {
        b.d = f32_to_f16_ref(rng.next_f32(0.001f, 0.005f));
        for (auto& s : b.scales) s = rng.next_u8();
        for (auto& h : b.hmask)  h = rng.next_u8();
        for (auto& q : b.qs)     q = rng.next_u8();
    }
}

void dequant_row_ref(uint32_t qt, const uint8_t* w_base, uint32_t row, uint32_t K, std::vector<float>& out) {
    out.assign(K, 0.0f);
    const uint32_t nb = K >> 8;
    if (qt == 0u) {
        const auto* blks = reinterpret_cast<const RefQ4_K*>(w_base) + size_t(row) * nb;
        for (uint32_t b = 0; b < nb; ++b) {
            const float d = f16_to_f32_ref(blks[b].d), dm = f16_to_f32_ref(blks[b].dmin);
            for (int g = 0; g < 4; ++g) {
                uint8_t s0, m0, s1, m1;
                ref_get_scale_min_k4(2 * g, blks[b].scales, s0, m0);
                ref_get_scale_min_k4(2 * g + 1, blks[b].scales, s1, m1);
                for (int l = 0; l < 32; ++l) {
                    const uint8_t q = blks[b].qs[g * 32 + l];
                    out[b * 256 + g * 64 + l]      = d * s0 * float(q & 0xF) - dm * m0;
                    out[b * 256 + g * 64 + 32 + l] = d * s1 * float(q >> 4)  - dm * m1;
                }
            }
        }
    } else if (qt == 1u) {
        const auto* blks = reinterpret_cast<const RefQ5_K*>(w_base) + size_t(row) * nb;
        for (uint32_t b = 0; b < nb; ++b) {
            const float d = f16_to_f32_ref(blks[b].d), dm = f16_to_f32_ref(blks[b].dmin);
            for (int g = 0; g < 4; ++g) {
                uint8_t s0, m0, s1, m1;
                ref_get_scale_min_k4(2 * g, blks[b].scales, s0, m0);
                ref_get_scale_min_k4(2 * g + 1, blks[b].scales, s1, m1);
                const uint8_t u0 = uint8_t(1u << (2 * g)), u1 = uint8_t(1u << (2 * g + 1));
                for (int l = 0; l < 32; ++l) {
                    const uint8_t q = blks[b].qs[g * 32 + l], h = blks[b].qh[l];
                    const int v0 = int(q & 0xF) + ((h & u0) ? 16 : 0);
                    const int v1 = int(q >> 4)  + ((h & u1) ? 16 : 0);
                    out[b * 256 + g * 64 + l]      = d * s0 * float(v0) - dm * m0;
                    out[b * 256 + g * 64 + 32 + l] = d * s1 * float(v1) - dm * m1;
                }
            }
        }
    } else if (qt == 2u) {
        const auto* blks = reinterpret_cast<const RefQ6_K*>(w_base) + size_t(row) * nb;
        for (uint32_t b = 0; b < nb; ++b) {
            const float d = f16_to_f32_ref(blks[b].d);
            for (int n = 0; n < 2; ++n) {
                for (int l = 0; l < 32; ++l) {
                    const int is = l / 16;
                    const uint8_t ql0 = blks[b].ql[n * 64 + l], ql1 = blks[b].ql[n * 64 + 32 + l], qh = blks[b].qh[n * 32 + l];
                    const int q1 = int((ql0 & 0xF) | (((qh >> 0) & 3) << 4)) - 32;
                    const int q2 = int((ql1 & 0xF) | (((qh >> 2) & 3) << 4)) - 32;
                    const int q3 = int((ql0 >> 4)  | (((qh >> 4) & 3) << 4)) - 32;
                    const int q4 = int((ql1 >> 4)  | (((qh >> 6) & 3) << 4)) - 32;
                    out[b * 256 + n * 128 + 0  + l] = d * float(blks[b].scales[n * 8 + is + 0]) * float(q1);
                    out[b * 256 + n * 128 + 32 + l] = d * float(blks[b].scales[n * 8 + is + 2]) * float(q2);
                    out[b * 256 + n * 128 + 64 + l] = d * float(blks[b].scales[n * 8 + is + 4]) * float(q3);
                    out[b * 256 + n * 128 + 96 + l] = d * float(blks[b].scales[n * 8 + is + 6]) * float(q4);
                }
            }
        }
    } else if (qt == 3u) {
        const auto* blks = reinterpret_cast<const RefQ8_0*>(w_base) + size_t(row) * (K >> 5);
        for (uint32_t b = 0; b < (K >> 5); ++b) {
            const float d = f16_to_f32_ref(blks[b].d);
            for (int l = 0; l < 32; ++l) out[b * 32 + l] = d * float(blks[b].qs[l]);
        }
    } else {
        const auto* blks = reinterpret_cast<const RefQ3_K*>(w_base) + size_t(row) * nb;
        for (uint32_t b = 0; b < nb; ++b) {
            const float d = f16_to_f32_ref(blks[b].d);
            uint32_t aux[4] = {};
            std::memcpy(aux, blks[b].scales, 12);
            const uint32_t km0 = 0x0F0F0F0Fu, km1 = 0x03030303u;
            const uint32_t tmp = aux[2];
            aux[2] = ((aux[0] >> 4) & km0) | (((tmp >> 4) & km1) << 4);
            aux[3] = ((aux[1] >> 4) & km0) | (((tmp >> 6) & km1) << 4);
            aux[0] = (aux[0] & km0)        | (((tmp >> 0) & km1) << 4);
            aux[1] = (aux[1] & km0)        | (((tmp >> 2) & km1) << 4);
            int8_t sc[16];
            std::memcpy(sc, aux, 16);
            uint8_t m = 1;
            int is = 0;
            for (int n = 0; n < 2; ++n) {
                int shift = 0;
                for (int j = 0; j < 4; ++j) {
                    const float dl0 = d * float(sc[is++] - 32);
                    for (int l = 0; l < 16; ++l) {
                        const int qv = int((blks[b].qs[n * 32 + l] >> shift) & 3) - ((blks[b].hmask[l] & m) ? 0 : 4);
                        out[b * 256 + n * 128 + j * 32 + l] = dl0 * float(qv);
                    }
                    const float dl1 = d * float(sc[is++] - 32);
                    for (int l = 0; l < 16; ++l) {
                        const int qv = int((blks[b].qs[n * 32 + 16 + l] >> shift) & 3) - ((blks[b].hmask[16 + l] & m) ? 0 : 4);
                        out[b * 256 + n * 128 + j * 32 + 16 + l] = dl1 * float(qv);
                    }
                    shift += 2;
                    m <<= 1;
                }
            }
        }
    }
}

void test_vk_round2_parity() {
    std::printf("[test] 9. Vulkan Round-2 GPU shader parity & throughput verification...\n");
    strix::VkRuntime rt;
    std::string err;
    int chosen_ord = 0;
    if (const char* env = std::getenv("STRIX_TEST_VK_ORDINAL")) chosen_ord = std::atoi(env);
    if (!rt.init(chosen_ord, &err)) {
        std::printf("[SKIP] Vulkan init unavailable (%s)\n", err.c_str());
        return;
    }
    const auto& caps = rt.caps();
    const std::string sdir = STRIX_DEFAULT_SHADER_DIR;
    std::printf("       GPU[%d]: %s (LDS=%u B, dp4a=%d, coop_f16=%d, sg=%u..%u)\n",
                chosen_ord, caps.device_name.c_str(), caps.max_compute_shared_memory,
                caps.has_dp4a ? 1 : 0, caps.has_coop_matrix_f16 ? 1 : 0,
                caps.min_subgroup_size, caps.max_subgroup_size);

    const uint32_t sg = caps.has_subgroup_size_ctrl ? 32u : 0u;
    VkCommandBuffer cb = rt.alloc_command_buffer();
    strix::VkMegaArena arena;
    arena.init(&rt, 64ULL * 1024ULL * 1024ULL, /*host_cached=*/true, /*device_only=*/false);
    TestRng rng{909};

    auto p_q8   = rt.create_pipeline_from_file(sdir + "/quantize_q8_1.spv", sizeof(TestPcQuantQ8), sg, {}, &err);
    auto p_hc   = rt.create_pipeline_from_file(sdir + "/hc_mix.spv", sizeof(TestPcHcMix), sg, {}, &err);
    auto p_gconv= rt.create_pipeline_from_file(sdir + "/gdn_conv_silu_l2.spv", sizeof(TestPcGdnConv), sg, {}, &err);
    auto p_grec = rt.create_pipeline_from_file(sdir + "/gdn_recurrence_single.spv", sizeof(TestPcGdnRec), sg, {}, &err);
    auto p_dfop = rt.create_pipeline_from_file(sdir + "/dflash_ops.spv", sizeof(strix::DFlashOpsPushConstants), sg, {}, &err);
    auto p_dfat = rt.create_pipeline_from_file(sdir + "/dflash_gqa_attn.spv", sizeof(strix::DFlashAttnPushConstants), sg, {}, &err);
    if (!p_q8.valid() || !p_hc.valid() || !p_gconv.valid() || !p_grec.valid() || !p_dfop.valid() || !p_dfat.valid()) {
        std::printf("[SKIP] Shaders not found in %s (%s)\n", sdir.c_str(), err.c_str());
        arena.destroy();
        rt.free_command_buffer(cb);
        return;
    }

    // 9a. hc_mix Mode 0 + Q8_1 and Mode 2 + Q8_1 exact bit parity vs quantize_q8_1
    {
        const uint32_t B = 4, HC = 4, D = 2048;
        auto b_R   = arena.alloc(size_t(B) * HC * D * 4);
        auto b_W   = arena.alloc(size_t(HC) * D * 4);
        auto b_UP  = arena.alloc(size_t(B) * HC * D * 4);
        auto b_XN  = arena.alloc(size_t(B) * HC * D * 4);
        auto b_MX  = arena.alloc(size_t(B) * D * 4);
        auto b_Q1  = arena.alloc(size_t(B) * HC * D);
        auto b_DS1 = arena.alloc(size_t(B) * HC * (D >> 5) * 8);
        auto b_Q2  = arena.alloc(size_t(B) * HC * D);
        auto b_DS2 = arena.alloc(size_t(B) * HC * (D >> 5) * 8);
        for (size_t i = 0; i < B * HC * D; ++i) {
            static_cast<float*>(b_R.host_ptr)[i]  = rng.next_f32(-3.0f, 3.0f);
            static_cast<float*>(b_UP.host_ptr)[i] = rng.next_f32(-2.0f, 2.0f);
        }
        for (size_t i = 0; i < HC * D; ++i) static_cast<float*>(b_W.host_ptr)[i] = rng.next_f32(0.5f, 1.5f);

        rt.begin_cmd(cb, true);
        TestPcHcMix pc0{b_R.bda, b_W.bda, b_XN.bda, b_Q1.bda, b_DS1.bda, 0u, D, HC, B, 1e-6f, 0u};
        rt.cmd_dispatch(cb, p_hc, &pc0, sizeof(pc0), B * HC);
        rt.cmd_barrier_compute(cb);
        TestPcQuantQ8 pq0{b_XN.bda, b_Q2.bda, b_DS2.bda, D, B * HC};
        rt.cmd_dispatch(cb, p_q8, &pq0, sizeof(pq0), ((B * HC * (D >> 5)) + 31u) >> 5);
        rt.cmd_barrier_host_read(cb);
        rt.end_cmd(cb);
        rt.submit_and_wait(cb);
        EXPECT_TRUE(std::memcmp(b_Q1.host_ptr, b_Q2.host_ptr, size_t(B) * HC * D) == 0, "hc_mix Mode 0 fused Q8_1 q bit-exact");
        for (uint32_t i = 0; i < B * HC * (D >> 5) * 2u; ++i) {
            const float v1 = static_cast<const float*>(b_DS1.host_ptr)[i];
            const float v2 = static_cast<const float*>(b_DS2.host_ptr)[i];
            EXPECT_NEAR(v1, v2, 1e-5f * std::max(1.0f, std::fabs(v2)), "hc_mix Mode 0 fused Q8_1 ds parity");
        }

        rt.begin_cmd(cb, true);
        TestPcHcMix pc2{b_XN.bda, b_UP.bda, b_MX.bda, b_Q1.bda, b_DS1.bda, 2u, D, HC, B, 0.0f, 0u};
        rt.cmd_dispatch(cb, p_hc, &pc2, sizeof(pc2), (B * D + 255u) >> 8);
        rt.cmd_barrier_compute(cb);
        TestPcQuantQ8 pq2{b_MX.bda, b_Q2.bda, b_DS2.bda, D, B};
        rt.cmd_dispatch(cb, p_q8, &pq2, sizeof(pq2), ((B * (D >> 5)) + 31u) >> 5);
        rt.cmd_barrier_host_read(cb);
        rt.end_cmd(cb);
        rt.submit_and_wait(cb);
        EXPECT_TRUE(std::memcmp(b_Q1.host_ptr, b_Q2.host_ptr, size_t(B) * D) == 0, "hc_mix Mode 2 fused Q8_1 q bit-exact");
        for (uint32_t i = 0; i < B * (D >> 5) * 2u; ++i) {
            const float v1 = static_cast<const float*>(b_DS1.host_ptr)[i];
            const float v2 = static_cast<const float*>(b_DS2.host_ptr)[i];
            EXPECT_NEAR(v1, v2, 1e-5f * std::max(1.0f, std::fabs(v2)), "hc_mix Mode 2 fused Q8_1 ds parity");
        }
    }

    // 9b. gdn_conv_silu_l2 Mode 2 (B=1 fused) vs Mode 0 + Mode 1, and gdn_recurrence_single Mode 1 fused Q8_1
    {
        auto b_qkvz = arena.alloc(12288 * 4);
        auto b_cw   = arena.alloc(8192 * 4 * 4);
        auto b_st0  = arena.alloc(3 * 8192 * 4);
        auto b_st1  = arena.alloc(3 * 8192 * 4);
        auto b_co0  = arena.alloc(8192 * 4);
        auto b_co1  = arena.alloc(8192 * 4);
        auto b_ba0  = arena.alloc(64 * 4);
        auto b_ba1  = arena.alloc(64 * 4);
        auto b_sa   = arena.alloc(32 * 4);
        auto b_dt   = arena.alloc(32 * 4);
        for (size_t i = 0; i < 12288; ++i) static_cast<float*>(b_qkvz.host_ptr)[i] = rng.next_f32(-1.5f, 1.5f);
        for (size_t i = 0; i < 8192 * 4; ++i) static_cast<float*>(b_cw.host_ptr)[i] = rng.next_f32(-0.5f, 0.5f);
        for (size_t i = 0; i < 3 * 8192; ++i) {
            const float v = rng.next_f32(-1.0f, 1.0f);
            static_cast<float*>(b_st0.host_ptr)[i] = v;
            static_cast<float*>(b_st1.host_ptr)[i] = v;
        }
        for (size_t i = 0; i < 64; ++i) {
            const float v = rng.next_f32(-1.0f, 1.0f);
            static_cast<float*>(b_ba0.host_ptr)[i] = v;
            static_cast<float*>(b_ba1.host_ptr)[i] = v;
        }
        for (size_t i = 0; i < 32; ++i) {
            static_cast<float*>(b_sa.host_ptr)[i] = rng.next_f32(-2.0f, -0.1f);
            static_cast<float*>(b_dt.host_ptr)[i] = rng.next_f32(-1.0f, 1.0f);
        }

        rt.begin_cmd(cb, true);
        TestPcGdnConv pc0{b_qkvz.bda, b_cw.bda, b_st0.bda, b_co0.bda, b_ba0.bda, b_sa.bda, b_dt.bda, 0ul, 0ul, 0u, 1u, 1u, 1e-6f};
        rt.cmd_dispatch(cb, p_gconv, &pc0, sizeof(pc0), (8192u + 255u) >> 8);
        rt.cmd_barrier_compute(cb);
        pc0.mode = 1u;
        rt.cmd_dispatch(cb, p_gconv, &pc0, sizeof(pc0), (33u + 7u) >> 3);

        TestPcGdnConv pc2{b_qkvz.bda, b_cw.bda, b_st1.bda, b_co1.bda, b_ba1.bda, b_sa.bda, b_dt.bda, 0ul, 0ul, 2u, 1u, 1u, 1e-6f};
        rt.cmd_dispatch(cb, p_gconv, &pc2, sizeof(pc2), 9u);
        rt.cmd_barrier_host_read(cb);
        rt.end_cmd(cb);
        rt.submit_and_wait(cb);

        for (uint32_t i = 0; i < 8192; ++i) {
            EXPECT_NEAR(static_cast<float*>(b_co1.host_ptr)[i], static_cast<float*>(b_co0.host_ptr)[i], 1e-6f, "gdn_conv Mode2 conv_out");
        }
        for (uint32_t i = 0; i < 64; ++i) {
            EXPECT_NEAR(static_cast<float*>(b_ba1.host_ptr)[i], static_cast<float*>(b_ba0.host_ptr)[i], 1e-6f, "gdn_conv Mode2 ba");
        }
        EXPECT_TRUE(std::memcmp(b_st0.host_ptr, b_st1.host_ptr, 3 * 8192 * 4) == 0, "gdn_conv Mode2 conv_state exact");

        // gdn_recurrence_single Mode 1 + Q8_1
        auto b_y    = arena.alloc(4096 * 4);
        auto b_sn   = arena.alloc(128 * 4);
        auto b_gq1  = arena.alloc(4096);
        auto b_gds1 = arena.alloc(128 * 8);
        auto b_gq2  = arena.alloc(4096);
        auto b_gds2 = arena.alloc(128 * 8);
        for (size_t i = 0; i < 4096; ++i) static_cast<float*>(b_y.host_ptr)[i] = rng.next_f32(-2.0f, 2.0f);
        for (size_t i = 0; i < 128; ++i)  static_cast<float*>(b_sn.host_ptr)[i] = rng.next_f32(0.5f, 1.5f);

        rt.begin_cmd(cb, true);
        TestPcGdnRec pr{b_gq1.bda, b_gds1.bda, 0ul, b_y.bda, b_qkvz.bda, b_sn.bda, 1u, 1u, 0u, 1e-6f};
        rt.cmd_dispatch(cb, p_grec, &pr, sizeof(pr), 32u >> 2);
        rt.cmd_barrier_compute(cb);
        TestPcQuantQ8 pqy{b_y.bda, b_gq2.bda, b_gds2.bda, 4096u, 1u};
        rt.cmd_dispatch(cb, p_q8, &pqy, sizeof(pqy), 128u >> 5);
        rt.cmd_barrier_host_read(cb);
        rt.end_cmd(cb);
        rt.submit_and_wait(cb);
        EXPECT_TRUE(std::memcmp(b_gq1.host_ptr, b_gq2.host_ptr, 4096) == 0, "gdn_rec Mode 1 fused Q8_1 q bit-exact");
        for (uint32_t i = 0; i < 128u * 2u; ++i) {
            const float v1 = static_cast<const float*>(b_gds1.host_ptr)[i];
            const float v2 = static_cast<const float*>(b_gds2.host_ptr)[i];
            EXPECT_NEAR(v1, v2, 1e-5f * std::max(1.0f, std::fabs(v2)), "gdn_rec Mode 1 fused Q8_1 ds parity");
        }
    }

    // 9c. RDNA2 DP4A MoE Prefill (_nocoop.spv) parity across Q4_K, Q5_K, Q6_K, Q8_0, Q3_K
    if (caps.has_dp4a) {
        const uint32_t B = 40, K_gu = 512, N_gu = 128, K_dn = 256, N_dn = 128;
        auto b_x    = arena.alloc(B * K_gu * 4);
        auto b_xq   = arena.alloc(B * K_gu);
        auto b_xds  = arena.alloc(B * (K_gu >> 5) * 8);
        auto b_ge   = arena.alloc(64);
        auto b_gs   = arena.alloc(64);
        auto b_gc   = arena.alloc(64);
        auto b_sp   = arena.alloc(B * 4);
        auto b_st   = arena.alloc(B * 4);
        for (size_t i = 0; i < B * K_gu; ++i) static_cast<float*>(b_x.host_ptr)[i] = rng.next_f32(-1.0f, 1.0f);
        static_cast<uint32_t*>(b_ge.host_ptr)[0] = 0u;
        static_cast<uint32_t*>(b_gs.host_ptr)[0] = 0u;
        static_cast<uint32_t*>(b_gc.host_ptr)[0] = B;
        for (uint32_t i = 0; i < B; ++i) {
            static_cast<uint32_t*>(b_sp.host_ptr)[i] = i;
            static_cast<uint32_t*>(b_st.host_ptr)[i] = i;
        }
        rt.begin_cmd(cb, true);
        TestPcQuantQ8 pq{b_x.bda, b_xq.bda, b_xds.bda, K_gu, B};
        rt.cmd_dispatch(cb, p_q8, &pq, sizeof(pq), ((B * (K_gu >> 5)) + 31u) >> 5);
        rt.cmd_barrier_host_read(cb);
        rt.end_cmd(cb);
        rt.submit_and_wait(cb);

        for (uint32_t qt = 0u; qt < 5u; ++qt) {
            auto p_gu_m1 = rt.create_pipeline_from_file(sdir + "/moe_fused_gate_up_swiglu_nocoop.spv", sizeof(TestPcMoeGU), sg,
                                                        {{0, qt}, {1, qt}, {2, 1u}, {3, 8u}, {4, 1u}}, &err);
            auto p_gu_m6 = rt.create_pipeline_from_file(sdir + "/moe_fused_gate_up_swiglu_nocoop.spv", sizeof(TestPcMoeGU), sg,
                                                        {{0, qt}, {1, qt}, {2, 6u}, {3, 8u}, {4, 1u}}, &err);
            auto p_gu_m8 = rt.create_pipeline_from_file(sdir + "/moe_fused_gate_up_swiglu_nocoop.spv", sizeof(TestPcMoeGU), sg,
                                                        {{0, qt}, {1, qt}, {2, 8u}, {3, 1u}, {4, 1u}}, &err);
            auto p_gu_m9 = rt.create_pipeline_from_file(sdir + "/moe_fused_gate_up_swiglu_nocoop.spv", sizeof(TestPcMoeGU), sg,
                                                        {{0, qt}, {1, qt}, {2, 9u}, {3, 1u}, {4, 1u}}, &err);
            auto p_dn_m1 = rt.create_pipeline_from_file(sdir + "/moe_fused_down_combine_nocoop.spv", sizeof(TestPcMoeDn), sg,
                                                        {{0, qt}, {1, 1u}, {2, 8u}, {3, 3u}, {4, 1u}}, &err);
            auto p_dn_m4 = rt.create_pipeline_from_file(sdir + "/moe_fused_down_combine_nocoop.spv", sizeof(TestPcMoeDn), sg,
                                                        {{0, qt}, {1, 4u}, {2, 1u}, {3, 3u}, {4, 1u}}, &err);
            EXPECT_TRUE(p_gu_m1.valid() && p_gu_m6.valid() && p_gu_m8.valid() && p_gu_m9.valid() && p_dn_m1.valid() && p_dn_m4.valid(),
                        "nocoop DP4A MoE prefill pipelines load");

            const size_t row_b_gu = (qt == 0u) ? (K_gu >> 8) * 144u : (qt == 1u) ? (K_gu >> 8) * 176u :
                                    (qt == 2u) ? (K_gu >> 8) * 210u : (qt == 3u) ? (K_gu >> 5) * 34u : (K_gu >> 8) * 110u;
            const size_t row_b_dn = (qt == 0u) ? (K_dn >> 8) * 144u : (qt == 1u) ? (K_dn >> 8) * 176u :
                                    (qt == 2u) ? (K_dn >> 8) * 210u : (qt == 3u) ? (K_dn >> 5) * 34u : (K_dn >> 8) * 110u;
            auto b_wg = arena.alloc(N_gu * row_b_gu);
            auto b_wu = arena.alloc(N_gu * row_b_gu);
            auto b_wd = arena.alloc(N_dn * row_b_dn);
            auto fill_w = [&](void* ptr, uint32_t Nr, uint32_t Kr) {
                if (qt == 0u) { std::vector<RefQ4_K> t; fill_q4_k_mat(rng, t, Nr, Kr); std::memcpy(ptr, t.data(), t.size() * sizeof(RefQ4_K)); }
                else if (qt == 1u) { std::vector<RefQ5_K> t; fill_q5_k_mat(rng, t, Nr, Kr); std::memcpy(ptr, t.data(), t.size() * sizeof(RefQ5_K)); }
                else if (qt == 2u) { std::vector<RefQ6_K> t; fill_q6_k_mat(rng, t, Nr, Kr); std::memcpy(ptr, t.data(), t.size() * sizeof(RefQ6_K)); }
                else if (qt == 3u) { std::vector<RefQ8_0> t; fill_q8_0_mat(rng, t, Nr, Kr); std::memcpy(ptr, t.data(), t.size() * sizeof(RefQ8_0)); }
                else { std::vector<RefQ3_K> t; fill_q3_k_mat(rng, t, Nr, Kr); std::memcpy(ptr, t.data(), t.size() * sizeof(RefQ3_K)); }
            };
            fill_w(b_wg.host_ptr, N_gu, K_gu);
            fill_w(b_wu.host_ptr, N_gu, K_gu);
            fill_w(b_wd.host_ptr, N_dn, K_dn);

            auto b_ref_f32= arena.alloc(B * N_gu * 4);
            auto b_ref_q  = arena.alloc(B * N_gu);
            auto b_ref_ds = arena.alloc(B * (N_gu >> 5) * 8);
            auto b_m8_q   = arena.alloc(B * N_gu);
            auto b_m8_ds  = arena.alloc(B * (N_gu >> 5) * 8);
            auto b_m9_f32 = arena.alloc(B * N_gu * 4);
            auto b_m9_q   = arena.alloc(B * N_gu);
            auto b_m9_ds  = arena.alloc(B * (N_gu >> 5) * 8);
            auto b_dn_ref = arena.alloc(B * N_dn * 4);
            auto b_dn_m4  = arena.alloc(B * N_dn * 4);

            rt.begin_cmd(cb, true);
            TestPcMoeGU pgu{b_wg.bda, b_wu.bda, b_xq.bda, b_xds.bda, b_ref_f32.bda,
                            b_ge.bda, b_gs.bda, b_gc.bda, b_sp.bda, b_st.bda, 0ul, 0ul,
                            K_gu, N_gu, B, 0u, 0ul, 0ul};
            rt.cmd_dispatch(cb, p_gu_m1, &pgu, sizeof(pgu), (N_gu + 3u) >> 2, 1u, 1u);
            pgu.out = b_ref_q.bda; pgu.out_ds = b_ref_ds.bda;
            rt.cmd_dispatch(cb, p_gu_m6, &pgu, sizeof(pgu), N_gu >> 5, 1u, 1u);
            pgu.out = b_m8_q.bda; pgu.out_ds = b_m8_ds.bda;
            rt.cmd_dispatch(cb, p_gu_m8, &pgu, sizeof(pgu), (N_gu + 63u) >> 6, 1u, 1u);
            pgu.out = b_m9_q.bda; pgu.out_ds = b_m9_ds.bda;
            rt.cmd_dispatch(cb, p_gu_m9, &pgu, sizeof(pgu), (N_gu + 63u) >> 6, (B + 31u) >> 5, 1u);
            pgu.out = b_m9_f32.bda; pgu.out_ds = 0ul;
            rt.cmd_dispatch(cb, p_gu_m9, &pgu, sizeof(pgu), (N_gu + 63u) >> 6, (B + 31u) >> 5, 1u);
            rt.cmd_barrier_compute(cb);

            TestPcMoeDn pdn{b_wd.bda, b_xq.bda, 0ul, b_dn_ref.bda,
                            b_ge.bda, b_gs.bda, b_gc.bda, b_sp.bda, 0ul, 0ul, b_xds.bda, 0ul,
                            K_dn, N_dn, B, 0u};
            rt.cmd_dispatch(cb, p_dn_m1, &pdn, sizeof(pdn), (N_dn + 3u) >> 2, 1u, 1u);
            pdn.out = b_dn_m4.bda;
            rt.cmd_dispatch(cb, p_dn_m4, &pdn, sizeof(pdn), (N_dn + 63u) >> 6, 1u, 1u);
            rt.cmd_barrier_host_read(cb);
            rt.end_cmd(cb);
            rt.submit_and_wait(cb);

            const float* f32_ref = static_cast<const float*>(b_ref_f32.host_ptr);
            const float* f32_m9  = static_cast<const float*>(b_m9_f32.host_ptr);
            float max_gu_diff = 0.0f;
            for (uint32_t i = 0; i < B * N_gu; ++i) {
                max_gu_diff = std::max(max_gu_diff, std::fabs(f32_m9[i] - f32_ref[i]) / std::max(1.0f, std::fabs(f32_ref[i])));
            }
            const float* dn_ref = static_cast<const float*>(b_dn_ref.host_ptr);
            const float* dn_m4  = static_cast<const float*>(b_dn_m4.host_ptr);
            float max_dn_diff = 0.0f;
            for (uint32_t i = 0; i < B * N_dn; ++i) {
                max_dn_diff = std::max(max_dn_diff, std::fabs(dn_m4[i] - dn_ref[i]) / std::max(1.0f, std::fabs(dn_ref[i])));
            }
            const int8_t* q_ref = static_cast<const int8_t*>(b_ref_q.host_ptr);
            const int8_t* q_m8  = static_cast<const int8_t*>(b_m8_q.host_ptr);
            const int8_t* q_m9  = static_cast<const int8_t*>(b_m9_q.host_ptr);
            int max_q_diff = 0;
            for (uint32_t i = 0; i < B * N_gu; ++i) {
                max_q_diff = std::max(max_q_diff, std::max(std::abs(int(q_m8[i]) - int(q_ref[i])), std::abs(int(q_m9[i]) - int(q_ref[i]))));
            }
            std::printf("       nocoop DP4A MoE qt=%u: max_gu_rel=%.2e max_dn_rel=%.2e max_q8_lsb=%d\n",
                        qt, max_gu_diff, max_dn_diff, max_q_diff);
            EXPECT_TRUE(max_gu_diff <= 1e-3f, "nocoop MoE GateUp F32 parity");
            EXPECT_TRUE(max_dn_diff <= 1e-4f, "nocoop MoE Down F32 parity");
            EXPECT_TRUE(max_q_diff <= 1, "nocoop MoE GateUp Q8_1 within 1 ULP");

            rt.destroy_pipeline(p_gu_m1);
            rt.destroy_pipeline(p_gu_m6);
            rt.destroy_pipeline(p_gu_m8);
            rt.destroy_pipeline(p_gu_m9);
            rt.destroy_pipeline(p_dn_m1);
            rt.destroy_pipeline(p_dn_m4);
        }

        // Benchmark nocoop DP4A MoE prefill (cnt=64 expert, K=2048, N=512) MODE 8 vs MODE 6
        {
            const uint32_t MB = 64, MK = 2048, MN = 512;
            auto mxq = arena.alloc(MB * MK), mxds = arena.alloc(MB * (MK >> 5) * 8);
            auto mwg = arena.alloc(MN * (MK >> 8) * 144u), mwu = arena.alloc(MN * (MK >> 8) * 144u);
            auto moq = arena.alloc(MB * MN), mods = arena.alloc(MB * (MN >> 5) * 8);
            auto mge = arena.alloc(64), mgs = arena.alloc(64), mgc = arena.alloc(64), msp = arena.alloc(MB * 4), mst = arena.alloc(MB * 4);
            std::memset(mxq.host_ptr, 0, mxq.size); std::memset(mxds.host_ptr, 0, mxds.size);
            std::memset(mwg.host_ptr, 0, mwg.size); std::memset(mwu.host_ptr, 0, mwu.size);
            static_cast<uint32_t*>(mge.host_ptr)[0] = 0u; static_cast<uint32_t*>(mgs.host_ptr)[0] = 0u;
            static_cast<uint32_t*>(mgc.host_ptr)[0] = MB;
            for (uint32_t i = 0; i < MB; ++i) { static_cast<uint32_t*>(msp.host_ptr)[i] = i; static_cast<uint32_t*>(mst.host_ptr)[i] = i; }
            auto pm6 = rt.create_pipeline_from_file(sdir + "/moe_fused_gate_up_swiglu_nocoop.spv", sizeof(TestPcMoeGU), sg,
                                                    {{0, 0u}, {1, 0u}, {2, 6u}, {3, 8u}, {4, 1u}}, &err);
            auto pm8 = rt.create_pipeline_from_file(sdir + "/moe_fused_gate_up_swiglu_nocoop.spv", sizeof(TestPcMoeGU), sg,
                                                    {{0, 0u}, {1, 0u}, {2, 8u}, {3, 1u}, {4, 1u}}, &err);
            TestPcMoeGU pc{mwg.bda, mwu.bda, mxq.bda, mxds.bda, moq.bda,
                           mge.bda, mgs.bda, mgc.bda, msp.bda, mst.bda, 0ul, 0ul,
                           MK, MN, MB, 0u, mods.bda, 0ul};
            double ms6 = 0.0, ms8 = 0.0;
            for (int it = 0; it < 3; ++it) {
                rt.begin_cmd(cb, true); rt.cmd_dispatch(cb, pm6, &pc, sizeof(pc), MN >> 5, 1u, 1u); rt.cmd_barrier_host_read(cb); rt.end_cmd(cb);
                ms6 = rt.submit_and_wait(cb);
                rt.begin_cmd(cb, true); rt.cmd_dispatch(cb, pm8, &pc, sizeof(pc), (MN + 63u) >> 6, 1u, 1u); rt.cmd_barrier_host_read(cb); rt.end_cmd(cb);
                ms8 = rt.submit_and_wait(cb);
            }
            std::printf("       nocoop DP4A MoE GateUp [cnt=64, 2048->512]: MODE6=%.3f ms vs MODE8=%.3f ms (%.2fx)\n",
                        ms6, ms8, ms6 / std::max(ms8, 1e-6));
            rt.destroy_pipeline(pm6);
            rt.destroy_pipeline(pm8);
        }
    }

    // 9d. RDNA 3.5 WMMA Q4_K / Q6_K / Q8_0 parity + throughput benchmark
    if (caps.has_coop_matrix_f16) {
        const uint32_t B = 64, K = 512, N = 256;
        auto b_x = arena.alloc(B * K * 4);
        auto b_y = arena.alloc(B * N * 4);
        for (size_t i = 0; i < B * K; ++i) static_cast<float*>(b_x.host_ptr)[i] = rng.next_f32(-0.5f, 0.5f);

        struct WmmaCase { uint32_t qt; const char* spv; size_t bytes; };
        const WmmaCase cases[3] = {
            {0u, "gemm_wmma_q4_k.spv", size_t(N) * (K >> 8) * 144u},
            {2u, "gemm_wmma_q6_k.spv", size_t(N) * (K >> 8) * 210u},
            {3u, "gemm_wmma_q8_0.spv", size_t(N) * (K >> 5) * 34u},
        };
        for (const auto& wc : cases) {
            auto pipe = rt.create_pipeline_from_file(sdir + "/" + wc.spv, sizeof(TestPcGemmQ), sg, {}, &err);
            EXPECT_TRUE(pipe.valid(), wc.spv);
            auto b_w = arena.alloc(wc.bytes);
            if (wc.qt == 0u) { std::vector<RefQ4_K> t; fill_q4_k_mat(rng, t, N, K); std::memcpy(b_w.host_ptr, t.data(), wc.bytes); }
            else if (wc.qt == 2u) { std::vector<RefQ6_K> t; fill_q6_k_mat(rng, t, N, K); std::memcpy(b_w.host_ptr, t.data(), wc.bytes); }
            else { std::vector<RefQ8_0> t; fill_q8_0_mat(rng, t, N, K); std::memcpy(b_w.host_ptr, t.data(), wc.bytes); }

            rt.begin_cmd(cb, true);
            TestPcGemmQ pc{b_w.bda, b_x.bda, 0ul, b_y.bda, K, N, B, 0u};
            rt.cmd_dispatch(cb, pipe, &pc, sizeof(pc), (B + 63u) >> 6, (N + 127u) >> 7, 1u);
            rt.cmd_barrier_host_read(cb);
            rt.end_cmd(cb);
            rt.submit_and_wait(cb);

            std::vector<float> wrow;
            const float* xp = static_cast<const float*>(b_x.host_ptr);
            const float* yp = static_cast<const float*>(b_y.host_ptr);
            float max_rel = 0.0f;
            float max_abs = 0.0f;
            for (uint32_t r = 0; r < N; ++r) {
                dequant_row_ref(wc.qt, static_cast<const uint8_t*>(b_w.host_ptr), r, K, wrow);
                for (float& wv : wrow) wv = f16_to_f32_ref(f32_to_f16_rne_ref(wv));
                for (uint32_t b = 0; b < B; b += 7u) {
                    double ref = 0.0;
                    for (uint32_t k = 0; k < K; ++k) {
                        const float x16 = f16_to_f32_ref(f32_to_f16_rne_ref(xp[b * K + k]));
                        ref += double(wrow[k]) * double(x16);
                    }
                    const float got_v = yp[b * N + r];
                    const float err_v = std::fabs(got_v - float(ref));
                    max_abs = std::max(max_abs, err_v);
                    const float tol = 5e-3f * std::max(1.0f, std::fabs(float(ref)));
                    max_rel = std::max(max_rel, err_v / std::max(1.0f, std::fabs(float(ref))));
                    EXPECT_TRUE(err_v <= tol, wc.spv);
                }
            }
            std::printf("       %s parity max_rel=%.5f max_abs=%.5f\n", wc.spv, max_rel, max_abs);
            rt.destroy_pipeline(pipe);
        }

        // Quick Radeon 890M prefill throughput check (B=512, K=2048, N=4096)
        const uint32_t PB = 512, PK = 2048, PN = 4096;
        auto pb_x = arena.alloc(size_t(PB) * PK * 4);
        auto pb_y = arena.alloc(size_t(PB) * PN * 4);
        auto pb_w = arena.alloc(size_t(PN) * (PK >> 8) * 210u);
        std::memset(pb_x.host_ptr, 0, pb_x.size);
        std::memset(pb_w.host_ptr, 0, pb_w.size);
        for (const auto& wc : cases) {
            auto pipe = rt.create_pipeline_from_file(sdir + "/" + wc.spv, sizeof(TestPcGemmQ), sg, {}, &err);
            TestPcGemmQ pc{pb_w.bda, pb_x.bda, 0ul, pb_y.bda, PK, PN, PB, 0u};
            for (int it = 0; it < 2; ++it) {
                rt.begin_cmd(cb, true);
                rt.cmd_dispatch(cb, pipe, &pc, sizeof(pc), (PB + 63u) >> 6, (PN + 127u) >> 7, 1u);
                rt.cmd_barrier_host_read(cb);
                rt.end_cmd(cb);
                double ms = rt.submit_and_wait(cb);
                if (it == 1) {
                    double tflops = (2.0 * PB * PK * PN) / (ms * 1e9);
                    std::printf("       %s [512x2048x4096]: %.3f ms (%.2f TFLOPS)\n", wc.spv, ms, tflops);
                }
            }
            rt.destroy_pipeline(pipe);
        }
    }

    // 9e. DFlash2 ctrl_bda (Mode 2 RoPE + GQA Attention) & Mode 6 parallel Top-K
    {
        const uint32_t B = 7, V = 16384, K_top = 16;
        auto b_ctrl = arena.alloc(sizeof(strix::DFlashControlBlock));
        auto* ctrl = static_cast<strix::DFlashControlBlock*>(b_ctrl.host_ptr);
        ctrl->start_pos = 123;
        ctrl->kv_len    = 123;
        ctrl->min_pos   = 100;
        ctrl->max_pos   = 130;
        ctrl->n_draft   = B;

        // Mode 6 parallel Top-K (including exact ties)
        auto b_logits = arena.alloc(size_t(B) * V * 4);
        auto b_oids   = arena.alloc(B * K_top * 4);
        auto b_ovals  = arena.alloc(B * K_top * 4);
        float* lp = static_cast<float*>(b_logits.host_ptr);
        for (size_t i = 0; i < size_t(B) * V; ++i) lp[i] = rng.next_f32(-20.0f, 20.0f);
        lp[100] = 50.0f; lp[200] = 50.0f; lp[300] = 50.0f; // tie-break lowest index first

        rt.begin_cmd(cb, true);
        strix::DFlashOpsPushConstants pc_top{};
        pc_top.a_addr = b_logits.bda;
        pc_top.b_addr = b_oids.bda;
        pc_top.c_addr = b_ovals.bda;
        pc_top.ctrl_addr = b_ctrl.bda;
        pc_top.mode = 6u;
        pc_top.p0 = V;
        pc_top.p1 = K_top;
        rt.cmd_dispatch(cb, p_dfop, &pc_top, sizeof(pc_top), B);
        rt.cmd_barrier_host_read(cb);
        rt.end_cmd(cb);
        double topk_ms = rt.submit_and_wait(cb);
        std::printf("       dflash_ops Mode 6 Top-16 [7x16384]: %.3f ms\n", topk_ms);

        for (uint32_t b = 0; b < B; ++b) {
            std::vector<std::pair<float, uint32_t>> items(V);
            for (uint32_t v = 0; v < V; ++v) items[v] = {lp[size_t(b) * V + v], v};
            std::partial_sort(items.begin(), items.begin() + K_top, items.end(),
                              [](const auto& x, const auto& y) {
                                  return (x.first > y.first) || (x.first == y.first && x.second < y.second);
                              });
            for (uint32_t k = 0; k < K_top; ++k) {
                const uint32_t gid = static_cast<uint32_t*>(b_oids.host_ptr)[b * K_top + k];
                const float gval   = static_cast<float*>(b_ovals.host_ptr)[b * K_top + k];
                EXPECT_TRUE(gid == items[k].second && gval == items[k].first, "dflash_ops Mode 6 parallel Top-K exact");
            }
        }

        // Mode 2 RoPE & GQA attention with ctrl_bda != 0 vs ctrl_bda == 0
        const uint32_t H = 16, KVH = 2, BS = 8, RING = 2048;
        auto b_q0  = arena.alloc(BS * H * 128 * 4);
        auto b_q1  = arena.alloc(BS * H * 128 * 4);
        auto b_qw  = arena.alloc(128 * 4);
        auto b_kb  = arena.alloc(BS * KVH * 128 * 4);
        auto b_vb  = arena.alloc(BS * KVH * 128 * 4);
        auto b_kr  = arena.alloc(RING * KVH * 128 * 4);
        auto b_vr  = arena.alloc(RING * KVH * 128 * 4);
        auto b_o0  = arena.alloc(BS * H * 128 * 4);
        auto b_o1  = arena.alloc(BS * H * 128 * 4);
        for (size_t i = 0; i < BS * H * 128; ++i) {
            const float v = rng.next_f32(-1.0f, 1.0f);
            static_cast<float*>(b_q0.host_ptr)[i] = v;
            static_cast<float*>(b_q1.host_ptr)[i] = v;
        }
        for (size_t i = 0; i < 128; ++i) static_cast<float*>(b_qw.host_ptr)[i] = rng.next_f32(0.5f, 1.5f);
        for (size_t i = 0; i < BS * KVH * 128; ++i) {
            static_cast<float*>(b_kb.host_ptr)[i] = rng.next_f32(-1.0f, 1.0f);
            static_cast<float*>(b_vb.host_ptr)[i] = rng.next_f32(-1.0f, 1.0f);
        }
        for (size_t i = 0; i < RING * KVH * 128; ++i) {
            static_cast<float*>(b_kr.host_ptr)[i] = rng.next_f32(-1.0f, 1.0f);
            static_cast<float*>(b_vr.host_ptr)[i] = rng.next_f32(-1.0f, 1.0f);
        }

        ctrl->start_pos = 123;
        ctrl->min_pos   = 0;
        ctrl->max_pos   = 0;
        rt.begin_cmd(cb, true);
        strix::DFlashOpsPushConstants pr0{b_q0.bda, b_qw.bda, 0ul, 0ul, 0ul, 0ul, 2u, H, 123u, 0u, 1e7f, 0u};
        strix::DFlashOpsPushConstants pr1{b_q1.bda, b_qw.bda, 0ul, 0ul, 0ul, b_ctrl.bda, 2u, H, 0u, 0u, 1e7f, 0u};
        rt.cmd_dispatch(cb, p_dfop, &pr0, sizeof(pr0), H, BS);
        rt.cmd_dispatch(cb, p_dfop, &pr1, sizeof(pr1), H, BS);
        rt.cmd_barrier_compute(cb);

        strix::DFlashAttnPushConstants pa0{b_q0.bda, b_kb.bda, b_vb.bda, b_kr.bda, b_vr.bda, b_o0.bda, 0ul,
                                           H, KVH, 123u, BS, RING, 1u, 0.0883883476f, 0u};
        strix::DFlashAttnPushConstants pa1{b_q1.bda, b_kb.bda, b_vb.bda, b_kr.bda, b_vr.bda, b_o1.bda, b_ctrl.bda,
                                           H, KVH, 0u, BS, RING, 1u, 0.0883883476f, 0u};
        rt.cmd_dispatch(cb, p_dfat, &pa0, sizeof(pa0), H, BS);
        rt.cmd_dispatch(cb, p_dfat, &pa1, sizeof(pa1), H, BS);
        rt.cmd_barrier_host_read(cb);
        rt.end_cmd(cb);
        rt.submit_and_wait(cb);

        EXPECT_TRUE(std::memcmp(b_q0.host_ptr, b_q1.host_ptr, BS * H * 128 * 4) == 0, "dflash_ops Mode 2 ctrl_bda exact");
        EXPECT_TRUE(std::memcmp(b_o0.host_ptr, b_o1.host_ptr, BS * H * 128 * 4) == 0, "dflash_gqa_attn ctrl_bda exact");
    }

    // 9f. DFlash2 Q2_K Rescore Pipeline Parity (q6k_to_q2k, gemv_q2_k, dflash_topk_radix, lm_head_indexed)
    if (caps.has_dp4a) {
        auto p_q6toq2 = rt.create_pipeline_from_file(sdir + "/q6k_to_q2k.spv", sizeof(TestPcQ6KToQ2K), sg, {}, &err);
        auto p_gemvq2 = rt.create_pipeline_from_file(sdir + "/gemv_q2_k.spv", sizeof(TestPcGemmQ), sg, {{0u, 8u}}, &err);
        auto p_gemvq6 = rt.create_pipeline_from_file(sdir + "/gemv_q6_k.spv", sizeof(TestPcGemmQ), sg, {{0u, 8u}, {1u, 0u}}, &err);
        auto p_tk_s1  = rt.create_pipeline_from_file(sdir + "/dflash_topk_radix.spv", sizeof(TestPcTopkRadix), sg, {{0u, 0u}}, &err);
        auto p_tk_s2  = rt.create_pipeline_from_file(sdir + "/dflash_topk_radix.spv", sizeof(TestPcTopkRadix), sg, {{0u, 1u}}, &err);
        auto p_lm_idx = rt.create_pipeline_from_file(sdir + "/lm_head_indexed.spv", sizeof(TestPcLmIndexed), sg, {{0u, 2u}}, &err);
        EXPECT_TRUE(p_q6toq2.valid() && p_gemvq2.valid() && p_gemvq6.valid() &&
                    p_tk_s1.valid() && p_tk_s2.valid() && p_lm_idx.valid(),
                    "DFlash2 Q2_K rescore shader pipelines load");

        // (i) q6k_to_q2k + gemv_q2_k vs CPU reference dequant+dot (K=2048 AND K=512 nb<8, B=7, prefix slice)
        for (uint32_t K : {2048u, 512u}) {
            const uint32_t N = 256u, N_slice = 192u, B = 7u;
            const uint32_t nb = K >> 8;
            std::vector<RefQ6_K> w_q6;
            fill_q6_k_mat(rng, w_q6, N, K);

            auto b_w6   = arena.alloc(size_t(N) * nb * 210u);
            auto b_w2   = arena.alloc(size_t(N) * nb * 84u);
            auto b_x    = arena.alloc(size_t(B) * K * 4u);
            auto b_xq   = arena.alloc(size_t(B) * K);
            auto b_xds  = arena.alloc(size_t(B) * (K >> 5) * 8u);
            auto b_y    = arena.alloc(size_t(B) * N_slice * 4u);
            std::memcpy(b_w6.host_ptr, w_q6.data(), b_w6.size);
            for (size_t i = 0; i < size_t(B) * K; ++i) {
                static_cast<float*>(b_x.host_ptr)[i] = rng.next_f32(-1.5f, 1.5f);
            }

            rt.begin_cmd(cb, true);
            const uint32_t q_wg = (N * nb + 3u) >> 2u;
            TestPcQ6KToQ2K pc_q62{b_w6.bda, b_w2.bda, K, N};
            rt.cmd_dispatch(cb, p_q6toq2, &pc_q62, sizeof(pc_q62), std::min(q_wg, 32768u), (q_wg + 32767u) / 32768u, 1u);
            TestPcQuantQ8 pq{b_x.bda, b_xq.bda, b_xds.bda, K, B};
            rt.cmd_dispatch(cb, p_q8, &pq, sizeof(pq), ((B * (K >> 5)) + 31u) >> 5);
            rt.cmd_barrier_compute(cb);

            const uint32_t g_wg = (N_slice + 3u) >> 2u;
            TestPcGemmQ pg2{b_w2.bda, b_xq.bda, b_xds.bda, b_y.bda, K, N_slice, B, 0u};
            rt.cmd_dispatch(cb, p_gemvq2, &pg2, sizeof(pg2), std::min(g_wg, 32768u), (g_wg + 32767u) / 32768u, 1u);
            rt.cmd_barrier_host_read(cb);
            rt.end_cmd(cb);
            rt.submit_and_wait(cb);

            // Check Q2_K dequant error vs original Q6_K AND exact Q2_K x Q8_1 dot parity
            std::vector<float> row_q6, row_q2;
            const int8_t* xq_ptr   = static_cast<const int8_t*>(b_xq.host_ptr);
            const float*  xds_ptr  = static_cast<const float*>(b_xds.host_ptr);
            const float*  y_ptr    = static_cast<const float*>(b_y.host_ptr);
            float max_dot_rel = 0.0f;
            double sum_sq_err = 0.0, sum_sq_ref = 0.0;
            for (uint32_t r = 0; r < N_slice; ++r) {
                dequant_row_ref(2u, static_cast<const uint8_t*>(b_w6.host_ptr), r, K, row_q6);
                dequant_q2k_row_ref(static_cast<const uint8_t*>(b_w2.host_ptr), r, K, row_q2);
                for (uint32_t k = 0; k < K; ++k) {
                    const double diff = double(row_q2[k]) - double(row_q6[k]);
                    sum_sq_err += diff * diff;
                    sum_sq_ref += double(row_q6[k]) * double(row_q6[k]);
                }
                for (uint32_t b = 0; b < B; ++b) {
                    double ref = 0.0;
                    for (uint32_t k = 0; k < K; ++k) {
                        const float dx = xds_ptr[(b * (K >> 5) + (k >> 5)) * 2u];
                        const float x_deq = dx * float(xq_ptr[b * K + k]);
                        ref += double(row_q2[k]) * double(x_deq);
                    }
                    const float got_v = y_ptr[b * N_slice + r];
                    const float err_v = std::fabs(got_v - float(ref));
                    const float rel   = err_v / std::max(1.0f, std::fabs(float(ref)));
                    max_dot_rel = std::max(max_dot_rel, rel);
                    EXPECT_TRUE(rel <= 1e-4f, "gemv_q2_k vs CPU dequant_q2k x Q8_1 parity");
                }
            }
            const double rmse_ratio = std::sqrt(sum_sq_err / std::max(1e-12, sum_sq_ref));
            std::printf("       q6k_to_q2k + gemv_q2_k (K=%u, N=%u, B=%u): rel_rmse=%.4f max_dot_rel=%.2e\n",
                        K, N_slice, B, rmse_ratio, max_dot_rel);
            EXPECT_TRUE(rmse_ratio < 0.35, "q6k_to_q2k quantization RMSE reasonable");
        }

        // (ii) dflash_topk_radix Top-64 (V=248320, B=7) & Top-128 (V=98304, B=7 + all-ties/neg/NaN row)
        for (uint32_t K_top : {64u, 128u}) {
            const uint32_t B = 7u;
            const uint32_t V = (K_top == 64u) ? 248320u : 98304u;
            const uint32_t n_chunks = std::min<uint32_t>(2048u / K_top, std::max<uint32_t>(1u, V / 1024u));
            auto b_logits = arena.alloc(size_t(B) * V * 4u);
            auto b_svals  = arena.alloc(size_t(B) * 2048u * 4u);
            auto b_sids   = arena.alloc(size_t(B) * 2048u * 4u);
            auto b_oids   = arena.alloc(size_t(B) * K_top * 4u);
            auto b_ovals  = arena.alloc(size_t(B) * K_top * 4u);

            float* lp = static_cast<float*>(b_logits.host_ptr);
            for (size_t i = 0; i < size_t(B) * V; ++i) lp[i] = rng.next_f32(-30.0f, 30.0f);
            // Row 0: exact ties at high values + NaN sentinel check
            lp[42] = 75.0f; lp[1000] = 75.0f; lp[V - 5] = 75.0f;
            lp[1234] = std::numeric_limits<float>::quiet_NaN();
            // Row 1: all equal values (tests 32-bit exact-tie fallback across chunks!)
            for (uint32_t v = 0; v < V; ++v) lp[size_t(1) * V + v] = -3.25f;
            lp[size_t(1) * V + 7777] = 1.0f;

            rt.begin_cmd(cb, true);
            TestPcTopkRadix pc_tk{b_logits.bda, b_svals.bda, b_sids.bda, b_oids.bda, b_ovals.bda, 0ul, V, K_top, n_chunks, B};
            rt.cmd_dispatch(cb, p_tk_s1, &pc_tk, sizeof(pc_tk), n_chunks, B, 1u);
            rt.cmd_barrier_compute(cb);
            rt.cmd_dispatch(cb, p_tk_s2, &pc_tk, sizeof(pc_tk), B, 1u, 1u);
            rt.cmd_barrier_host_read(cb);
            rt.end_cmd(cb);
            double tk_ms = rt.submit_and_wait(cb);
            std::printf("       dflash_topk_radix Top-%u [%ux%u, chunks=%u]: %.3f ms\n", K_top, B, V, n_chunks, tk_ms);

            for (uint32_t b = 0; b < B; ++b) {
                std::vector<std::pair<float, uint32_t>> items(V);
                for (uint32_t v = 0; v < V; ++v) {
                    float val = lp[size_t(b) * V + v];
                    if (std::isnan(val)) val = -std::numeric_limits<float>::infinity();
                    items[v] = {val, v};
                }
                std::partial_sort(items.begin(), items.begin() + K_top, items.end(),
                                  [](const auto& x, const auto& y) {
                                      return (x.first > y.first) || (x.first == y.first && x.second < y.second);
                                  });
                for (uint32_t k = 0; k < K_top; ++k) {
                    const uint32_t gid = static_cast<const uint32_t*>(b_oids.host_ptr)[b * K_top + k];
                    const float gval   = static_cast<const float*>(b_ovals.host_ptr)[b * K_top + k];
                    EXPECT_TRUE(gid == items[k].second && gval == items[k].first, "dflash_topk_radix exact sorted parity");
                }
            }
        }

        // (iii) End-to-end Q6_K -> Q2_K -> Top-64 -> lm_head_indexed Q6_K -> Top-16 vs direct Q6_K Top-16
        {
            const uint32_t N = 4096u, K = 2048u, B = 7u, K_coarse = 64u, K_top = 16u;
            const uint32_t nb = K >> 8;
            std::vector<RefQ6_K> w_q6;
            fill_q6_k_mat(rng, w_q6, N, K);

            auto b_w6   = arena.alloc(size_t(N) * nb * 210u);
            auto b_w2   = arena.alloc(size_t(N) * nb * 84u);
            auto b_x    = arena.alloc(size_t(B) * K * 4u);
            auto b_xq   = arena.alloc(size_t(B) * K);
            auto b_xds  = arena.alloc(size_t(B) * (K >> 5) * 8u);
            auto b_log2 = arena.alloc(size_t(B) * N * 4u);
            auto b_log6 = arena.alloc(size_t(B) * N * 4u);
            auto b_sv   = arena.alloc(size_t(B) * 2048u * 4u);
            auto b_si   = arena.alloc(size_t(B) * 2048u * 4u);
            auto b_cids = arena.alloc(size_t(B) * K_coarse * 4u);
            auto b_cval = arena.alloc(size_t(B) * K_coarse * 4u);
            auto b_rlog = arena.alloc(size_t(B) * K_coarse * 4u);
            auto b_tids = arena.alloc(size_t(B) * K_top * 4u);
            auto b_tval = arena.alloc(size_t(B) * K_top * 4u);
            auto b_rids = arena.alloc(size_t(B) * K_top * 4u);
            auto b_rval = arena.alloc(size_t(B) * K_top * 4u);

            std::memcpy(b_w6.host_ptr, w_q6.data(), b_w6.size);
            float* xp = static_cast<float*>(b_x.host_ptr);
            for (size_t i = 0; i < size_t(B) * K; ++i) xp[i] = rng.next_f32(-0.8f, 0.8f);

            // Plant 20 high-signal rows per batch item with realistic Q6_K correlation
            // (by constructing x[b] slightly aligned to distinct weight rows so Top-1..16 span clear margin)
            std::vector<float> tmp_row;
            for (uint32_t b = 0; b < B; ++b) {
                const uint32_t peak_row = 17u + b * 431u;
                dequant_row_ref(2u, static_cast<const uint8_t*>(b_w6.host_ptr), peak_row, K, tmp_row);
                for (uint32_t k = 0; k < K; ++k) {
                    xp[b * K + k] = 0.25f * xp[b * K + k] + 25.0f * tmp_row[k];
                }
            }

            const uint32_t n_chunks = std::min<uint32_t>(2048u / K_coarse, std::max<uint32_t>(1u, N / 1024u));
            rt.begin_cmd(cb, true);
            const uint32_t q_wg = (N * nb + 3u) >> 2u;
            TestPcQ6KToQ2K pc_q62{b_w6.bda, b_w2.bda, K, N};
            rt.cmd_dispatch(cb, p_q6toq2, &pc_q62, sizeof(pc_q62), std::min(q_wg, 32768u), (q_wg + 32767u) / 32768u, 1u);
            TestPcQuantQ8 pq{b_x.bda, b_xq.bda, b_xds.bda, K, B};
            rt.cmd_dispatch(cb, p_q8, &pq, sizeof(pq), ((B * (K >> 5)) + 31u) >> 5);
            rt.cmd_barrier_compute(cb);

            const uint32_t g_wg = (N + 3u) >> 2u;
            TestPcGemmQ pg2{b_w2.bda, b_xq.bda, b_xds.bda, b_log2.bda, K, N, B, 0u};
            rt.cmd_dispatch(cb, p_gemvq2, &pg2, sizeof(pg2), std::min(g_wg, 32768u), (g_wg + 32767u) / 32768u, 1u);
            TestPcGemmQ pg6{b_w6.bda, b_x.bda, 0ul, b_log6.bda, K, N, B, 0u};
            rt.cmd_dispatch(cb, p_gemvq6, &pg6, sizeof(pg6), std::min(g_wg, 32768u), (g_wg + 32767u) / 32768u, 1u);
            rt.cmd_barrier_compute(cb);

            TestPcTopkRadix pc_tk{b_log2.bda, b_sv.bda, b_si.bda, b_cids.bda, b_cval.bda, 0ul, N, K_coarse, n_chunks, B};
            rt.cmd_dispatch(cb, p_tk_s1, &pc_tk, sizeof(pc_tk), n_chunks, B, 1u);
            rt.cmd_barrier_compute(cb);
            rt.cmd_dispatch(cb, p_tk_s2, &pc_tk, sizeof(pc_tk), B, 1u, 1u);
            rt.cmd_barrier_compute(cb);

            TestPcLmIndexed pc_idx{b_w6.bda, b_x.bda, 0ul, b_cids.bda, b_rlog.bda, K, K_coarse, B, 0u};
            rt.cmd_dispatch(cb, p_lm_idx, &pc_idx, sizeof(pc_idx), (K_coarse + 3u) >> 2u, B, 1u);
            rt.cmd_barrier_compute(cb);

            strix::DFlashOpsPushConstants pc_res{b_rlog.bda, b_tids.bda, b_tval.bda, 0ul, 0ul, 0ul, 6u, K_coarse, K_top, 0u, 0.0f, 0u};
            rt.cmd_dispatch(cb, p_dfop, &pc_res, sizeof(pc_res), B);
            strix::DFlashOpsPushConstants pc_ref{b_log6.bda, b_rids.bda, b_rval.bda, 0ul, 0ul, 0ul, 6u, N, K_top, 0u, 0.0f, 0u};
            rt.cmd_dispatch(cb, p_dfop, &pc_ref, sizeof(pc_ref), B);
            rt.cmd_barrier_host_read(cb);
            rt.end_cmd(cb);
            rt.submit_and_wait(cb);

            const uint32_t* cids = static_cast<const uint32_t*>(b_cids.host_ptr);
            const float*    rlog = static_cast<const float*>(b_rlog.host_ptr);
            const float*    log6 = static_cast<const float*>(b_log6.host_ptr);
            const uint32_t* tids = static_cast<const uint32_t*>(b_tids.host_ptr);
            const float*    tval = static_cast<const float*>(b_tval.host_ptr);
            const uint32_t* rids = static_cast<const uint32_t*>(b_rids.host_ptr);
            const float*    rval = static_cast<const float*>(b_rval.host_ptr);

            uint32_t top1_hits = 0;
            float max_rescore_diff = 0.0f;
            for (uint32_t b = 0; b < B; ++b) {
                for (uint32_t c = 0; c < K_coarse; ++c) {
                    const uint32_t cid = cids[b * K_coarse + c];
                    const float diff = std::fabs(rlog[b * K_coarse + c] - log6[b * N + cid]);
                    max_rescore_diff = std::max(max_rescore_diff, diff);
                    EXPECT_TRUE(diff <= 1e-4f * std::max(1.0f, std::fabs(log6[b * N + cid])),
                                "lm_head_indexed Q6_K rescore matches direct Q6_K GEMV");
                }
                const uint32_t got_top1 = cids[b * K_coarse + tids[b * K_top]];
                const uint32_t ref_top1 = rids[b * K_top];
                if (got_top1 == ref_top1) ++top1_hits;
                EXPECT_NEAR(tval[b * K_top], rval[b * K_top], 1e-4f * std::max(1.0f, std::fabs(rval[b * K_top])),
                            "Q2_K -> Top-64 -> Q6_K rescore Top-1 matches direct Q6_K");
            }
            std::printf("       E2E Q2_K->Top64->Q6_K rescore vs direct Q6_K: top1=%u/%u max_rescore_diff=%.2e\n",
                        top1_hits, B, max_rescore_diff);
            EXPECT_TRUE(top1_hits == B, "E2E Q2_K->Top64->Q6_K rescore Top-1 exact parity");
        }

        rt.destroy_pipeline(p_q6toq2);
        rt.destroy_pipeline(p_gemvq2);
        rt.destroy_pipeline(p_gemvq6);
        rt.destroy_pipeline(p_tk_s1);
        rt.destroy_pipeline(p_tk_s2);
        rt.destroy_pipeline(p_lm_idx);
    }

    rt.destroy_pipeline(p_q8);
    rt.destroy_pipeline(p_hc);
    rt.destroy_pipeline(p_gconv);
    rt.destroy_pipeline(p_grec);
    rt.destroy_pipeline(p_dfop);
    rt.destroy_pipeline(p_dfat);
    arena.destroy();
    rt.free_command_buffer(cb);
}

// ============================================================================
// 10. PLE Engram IQ4_NL (mmap + direct) & Split-Shard Path Resolution
// ============================================================================
void write_synthetic_gguf(const std::filesystem::path& path,
                          const char* tensor_name,
                          uint32_t ggml_type,
                          uint64_t ne0,
                          uint64_t ne1,
                          const void* data,
                          size_t data_bytes) {
    std::vector<uint8_t> buf;
    auto push_pod = [&](const auto& v) {
        const auto* p = reinterpret_cast<const uint8_t*>(&v);
        buf.insert(buf.end(), p, p + sizeof(v));
    };
    auto push_str = [&](const char* s) {
        const uint64_t len = s ? std::strlen(s) : 0;
        push_pod(len);
        if (len > 0) {
            buf.insert(buf.end(), reinterpret_cast<const uint8_t*>(s), reinterpret_cast<const uint8_t*>(s) + len);
        }
    };

    const uint32_t magic      = 0x46554747u; // "GGUF"
    const uint32_t version    = 3u;
    const uint64_t tensor_cnt = tensor_name ? 1ULL : 0ULL;
    const uint64_t kv_cnt     = 0ULL;
    push_pod(magic);
    push_pod(version);
    push_pod(tensor_cnt);
    push_pod(kv_cnt);

    if (tensor_name) {
        push_str(tensor_name);
        const uint32_t n_dims = 2u;
        const uint64_t offset = 0ULL;
        push_pod(n_dims);
        push_pod(ne0);
        push_pod(ne1);
        push_pod(ggml_type);
        push_pod(offset);
    }

    while ((buf.size() % 32u) != 0u) {
        buf.push_back(0u);
    }
    if (data && data_bytes > 0) {
        const auto* p = static_cast<const uint8_t*>(data);
        buf.insert(buf.end(), p, p + data_bytes);
    }

    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    EXPECT_TRUE(ofs.good(), "open synthetic GGUF for writing");
    ofs.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
    ofs.flush();
    EXPECT_TRUE(ofs.good(), "write synthetic GGUF");
}

void test_ple_iq4_nl_and_split_shard() {
    std::printf("[test] 10. PleEngramEngine IQ4_NL (mmap + direct) & split-shard resolution...\n");

    // 10a. Sibling -00001-of-00002.gguf -> -00002-of-00002.gguf path resolution helper
    EXPECT_TRUE(strix::resolve_split_gguf_second_shard("Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf") ==
                    "Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf",
                "resolve_split_gguf_second_shard bare filename");
    EXPECT_TRUE(strix::resolve_split_gguf_second_shard("C:\\models\\LuceQwen4-35B-Fast-UD-Q4_K_XL-00001-of-00002.gguf") ==
                    "C:\\models\\LuceQwen4-35B-Fast-UD-Q4_K_XL-00002-of-00002.gguf",
                "resolve_split_gguf_second_shard Windows path");
    EXPECT_TRUE(strix::resolve_split_gguf_second_shard("/nvme/models/LuceQwen4-35B-Fast-UD-Q4_K_XL-00001-of-00002.gguf") ==
                    "/nvme/models/LuceQwen4-35B-Fast-UD-Q4_K_XL-00002-of-00002.gguf",
                "resolve_split_gguf_second_shard POSIX path");
    EXPECT_TRUE(strix::resolve_split_gguf_second_shard("").empty(), "resolve_split_gguf_second_shard empty");
    EXPECT_TRUE(strix::resolve_split_gguf_second_shard("single.gguf").empty(), "resolve_split_gguf_second_shard non-split");
    EXPECT_TRUE(strix::resolve_split_gguf_second_shard("m-00002-of-00002.gguf").empty(), "resolve_split_gguf_second_shard shard 2");
    EXPECT_TRUE(strix::resolve_split_gguf_second_shard("m-00001-of-00003.gguf").empty(), "resolve_split_gguf_second_shard 3 shards");
    EXPECT_TRUE(strix::resolve_split_gguf_second_shard("m-00001-of-00002.gguf.bak").empty(), "resolve_split_gguf_second_shard trailing suffix");

    // 10b. Synthetic IQ4_NL GGUF parity (mmap + direct)
    EXPECT_TRUE(strix::ggml_row_bytes(strix::GgmlType::IQ4_NL, 128) == 72u, "IQ4_NL head_dim=128 row_bytes == 72");

    TestRng rng{1001};
    constexpr int32_t n_rows   = 128;
    constexpr int32_t head_dim = 128;
    constexpr int32_t nb       = head_dim / 32;
    constexpr int32_t n_heads  = 16;

    std::vector<RefIQ4_NL> table(static_cast<size_t>(n_rows) * nb);
    for (auto& blk : table) {
        blk.d = f32_to_f16_ref(rng.next_f32(-0.5f, 0.5f));
        for (int l = 0; l < 16; ++l) blk.qs[l] = rng.next_u8();
    }

    auto dequant_row_ref_iq4 = [&](int64_t row, float* out) {
        if (row < 0 || row >= n_rows) {
            std::memset(out, 0, static_cast<size_t>(head_dim) * sizeof(float));
            return;
        }
        for (int b = 0; b < nb; ++b) {
            const auto& blk = table[static_cast<size_t>(row) * nb + b];
            const float d = f16_to_f32_ref(blk.d);
            for (int l = 0; l < 16; ++l) {
                out[b * 32 + l +  0] = static_cast<float>(REF_IQ4NL[blk.qs[l] & 0x0F]) * d;
                out[b * 32 + l + 16] = static_cast<float>(REF_IQ4NL[blk.qs[l] >> 4])   * d;
            }
        }
    };

    const std::filesystem::path tmp_dir = std::filesystem::temp_directory_path();
    const std::filesystem::path trunk_path  = tmp_dir / "strix_test_ple_iq4nl-00001-of-00002.gguf";
    const std::filesystem::path shard2_path = tmp_dir / "strix_test_ple_iq4nl-00002-of-00002.gguf";
    const std::filesystem::path bad_path    = tmp_dir / "strix_test_ple_unsupported.gguf";

    EXPECT_TRUE(strix::resolve_split_gguf_second_shard(trunk_path.string()) == shard2_path.string(),
                "resolve_split_gguf_second_shard temp trunk -> shard2");

    write_synthetic_gguf(trunk_path, nullptr, 0u, 0ULL, 0ULL, nullptr, 0u);
    write_synthetic_gguf(shard2_path,
                         "per_layer_token_embd.weight",
                         static_cast<uint32_t>(strix::GgmlType::IQ4_NL),
                         static_cast<uint64_t>(head_dim),
                         static_cast<uint64_t>(n_rows),
                         table.data(),
                         table.size() * sizeof(RefIQ4_NL));

    // Includes row 56 (straddles 4096-byte page boundary: 56*72 = 4032..4104), duplicates, -1, and out-of-range
    const int64_t test_rows[n_heads] = {
        0, 56, 57, 58, 127, -1, 128, 3,
        56, 71, 99, 12, 64, 65, 1, 126
    };
    std::vector<float> ref_2048(static_cast<size_t>(n_heads) * head_dim, 0.0f);
    for (int h = 0; h < n_heads; ++h) {
        dequant_row_ref_iq4(test_rows[h], ref_2048.data() + static_cast<size_t>(h) * head_dim);
    }

    strix::PleConfig pcfg{};
    pcfg.head_dim = head_dim;
    for (int h = 0; h < n_heads; ++h) {
        pcfg.head_offsets[h]     = static_cast<uint64_t>(h * 8);
        pcfg.head_vocab_sizes[h] = 8ULL;
    }

    for (bool direct : {false, true}) {
        strix::GgufArchive arch;
        std::string err;
        EXPECT_TRUE(arch.open(trunk_path.string(), &err), "open synthetic trunk GGUF");
        const std::string resolved_shard2 = strix::resolve_split_gguf_second_shard(trunk_path.string());
        EXPECT_TRUE(arch.attach_shard(resolved_shard2, /*overwrite=*/false, /*random_access=*/true, &err, /*no_mmap=*/direct),
                    direct ? "attach synthetic IQ4_NL shard (direct)" : "attach synthetic IQ4_NL shard (mmap)");

        strix::PleEngramEngine ple;
        EXPECT_TRUE(ple.init(arch, pcfg, &err), direct ? "PleEngramEngine::init IQ4_NL direct" : "PleEngramEngine::init IQ4_NL mmap");
        EXPECT_TRUE(ple.is_enabled(), "PleEngramEngine IQ4_NL enabled");
        EXPECT_TRUE(ple.is_direct() == direct, "PleEngramEngine is_direct matches attach mode");
        EXPECT_TRUE(ple.table_type() == strix::GgmlType::IQ4_NL, "PleEngramEngine table_type == IQ4_NL");
        EXPECT_NEAR(ple.table_scale(), 1.0f, 0.0f, "PleEngramEngine default scale == 1.0f");

        for (bool parallel_cold : {false, true}) {
            std::vector<float> got(static_cast<size_t>(n_heads) * head_dim, -999.0f);
            ple.gather_to_host(test_rows, got.data(), parallel_cold);
            for (size_t i = 0; i < ref_2048.size(); ++i) {
                EXPECT_NEAR(got[i], ref_2048[i], 1e-6f,
                            direct ? (parallel_cold ? "ple_iq4_nl_direct_par" : "ple_iq4_nl_direct_ser")
                                   : (parallel_cold ? "ple_iq4_nl_mmap_par" : "ple_iq4_nl_mmap_ser"));
            }
            // Second pass exercises the 2-way raw quantized row cache hit path
            std::vector<float> got_cached(static_cast<size_t>(n_heads) * head_dim, -999.0f);
            ple.gather_to_host(test_rows, got_cached.data(), parallel_cold);
            for (size_t i = 0; i < ref_2048.size(); ++i) {
                EXPECT_NEAR(got_cached[i], ref_2048[i], 1e-6f,
                            direct ? "ple_iq4_nl_direct_cache" : "ple_iq4_nl_mmap_cache");
            }
        }

        // Batch gather parity (exercises gather_batch + rolling prev window + dedup/sort)
        const int32_t toks[3] = {101, 202, 303};
        std::vector<float> got_batch(3u * static_cast<size_t>(n_heads) * head_dim, -999.0f);
        ple.reset();
        ple.gather_batch(toks, 3, got_batch.data(), /*advance_state=*/true);

        int32_t prev[2] = {-1, -1};
        for (int t = 0; t < 3; ++t) {
            int64_t r[16]{};
            strix::ple_compute_ngram_rows(pcfg, toks[t], prev, 2, r);
            for (int h = 0; h < n_heads; ++h) {
                std::vector<float> ref_row(head_dim, 0.0f);
                dequant_row_ref_iq4(r[h], ref_row.data());
                const size_t base = (static_cast<size_t>(t) * n_heads + h) * head_dim;
                for (int d = 0; d < head_dim; ++d) {
                    EXPECT_NEAR(got_batch[base + d], ref_row[d], 1e-6f,
                                direct ? "ple_iq4_nl_batch_direct" : "ple_iq4_nl_batch_mmap");
                }
            }
            prev[0] = prev[1];
            prev[1] = toks[t];
        }
    }

    // 10c. Unsupported PLE table type must fail init cleanly with non-empty error
    {
        std::vector<RefQ4_K> bad_data(4);
        std::memset(bad_data.data(), 0, bad_data.size() * sizeof(RefQ4_K));
        write_synthetic_gguf(bad_path,
                             "per_layer_token_embd.weight",
                             static_cast<uint32_t>(strix::GgmlType::Q4_K),
                             256ULL,
                             4ULL,
                             bad_data.data(),
                             bad_data.size() * sizeof(RefQ4_K));
        strix::GgufArchive bad_arch;
        std::string err;
        EXPECT_TRUE(bad_arch.open(bad_path.string(), &err), "open synthetic unsupported-type GGUF");
        strix::PleConfig bad_cfg{};
        bad_cfg.head_dim = 256;
        strix::PleEngramEngine bad_ple;
        std::string ple_err;
        EXPECT_TRUE(!bad_ple.init(bad_arch, bad_cfg, &ple_err), "PleEngramEngine rejects unsupported Q4_K type");
        EXPECT_TRUE(!ple_err.empty(), "PleEngramEngine provides error message on unsupported type");
        EXPECT_TRUE(!bad_ple.is_enabled(), "PleEngramEngine stays disabled on unsupported type");
    }

    std::error_code rm_ec;
    std::filesystem::remove(trunk_path, rm_ec);
    std::filesystem::remove(shard2_path, rm_ec);
    std::filesystem::remove(bad_path, rm_ec);
}

// ============================================================================
// 11. strix::neon vs strix::avx512 Parity (PLE, Embeddings, LM Head, Samplers, MoE GeLU-GLU)
// ============================================================================
void test_neon_vs_avx512_parity() {
#if !STRIX_TEST_HAS_NEON
    std::printf("[skip] 11. strix::neon vs strix::avx512 parity skipped (arm64_neon_kernels.h not found).\n");
#else
    std::printf("[test] 11. strix::neon vs strix::avx512 parity (PLE, embeddings, shortlist Q4_K, samplers, MoE SiluGlu/GeluGlu)...\n");
    TestRng rng{1101};

    // 11a. PLE gather_dequant Q8_0 & FP8 E4M3FN
    {
        constexpr int32_t n_heads = 16, head_dim = 128, n_rows = 24;
        std::vector<RefQ8_0> q8_tbl(static_cast<size_t>(n_rows) * (head_dim / 32));
        for (auto& blk : q8_tbl) {
            blk.d = f32_to_f16_ref(rng.next_f32(-0.4f, 0.4f));
            for (int i = 0; i < 32; ++i) blk.qs[i] = rng.next_i8();
        }
        int64_t rids[n_heads]{};
        for (int h = 0; h < n_heads; ++h) rids[h] = (h == 4) ? -1 : ((h * 5 + 1) % n_rows);

        std::vector<float> a_out(n_heads * head_dim), n_out(n_heads * head_dim);
        strix::avx512::ple_gather_dequant_q8_0(reinterpret_cast<const uint8_t*>(q8_tbl.data()), rids, n_heads, head_dim, a_out.data(), 0.5f, false);
        strix::neon::ple_gather_dequant_q8_0(reinterpret_cast<const uint8_t*>(q8_tbl.data()), rids, n_heads, head_dim, n_out.data(), 0.5f, false);
        for (size_t i = 0; i < a_out.size(); ++i) EXPECT_NEAR(n_out[i], a_out[i], 1e-4f, "neon_vs_avx_ple_q8_0");

        std::vector<uint8_t> fp8_tbl(static_cast<size_t>(n_heads) * head_dim);
        for (size_t i = 0; i < fp8_tbl.size(); ++i) fp8_tbl[i] = static_cast<uint8_t>(i & 0xFFu);
        for (int h = 0; h < n_heads; ++h) rids[h] = h;
        strix::avx512::ple_gather_dequant_fp8_e4m3(fp8_tbl.data(), rids, n_heads, head_dim, a_out.data(), 8.72802734375e-3f, false);
        strix::neon::ple_gather_dequant_fp8_e4m3(fp8_tbl.data(), rids, n_heads, head_dim, n_out.data(), 8.72802734375e-3f, false);
        for (size_t i = 0; i < a_out.size(); ++i) EXPECT_NEAR(n_out[i], a_out[i], 1e-4f, "neon_vs_avx_ple_fp8");
    }

    // 11b. extract_embedding_row (F32, F16, BF16, Q8_0, Q4_K, Q6_K)
    {
        constexpr int32_t dim = 256, n_tok = 3, tok = 2;
        std::vector<float> f32_emb(n_tok * dim);
        std::vector<uint16_t> f16_emb(n_tok * dim), bf16_emb(n_tok * dim);
        for (int i = 0; i < n_tok * dim; ++i) {
            f32_emb[i]  = rng.next_f32(-3.0f, 3.0f);
            f16_emb[i]  = f32_to_f16_ref(f32_emb[i]);
            bf16_emb[i] = f32_to_bf16_ref(f32_emb[i]);
        }
        std::vector<RefQ8_0> q8_emb(n_tok * (dim / 32));
        for (auto& b : q8_emb) { b.d = f32_to_f16_ref(0.05f); for (int l = 0; l < 32; ++l) b.qs[l] = rng.next_i8(); }
        std::vector<RefQ4_K> q4k_emb(n_tok * (dim / 256));
        for (auto& b : q4k_emb) { b.d = f32_to_f16_ref(0.05f); b.dmin = f32_to_f16_ref(0.02f); for (auto& s : b.scales) s = rng.next_u8(); for (auto& q : b.qs) q = rng.next_u8(); }
        std::vector<RefQ6_K> q6k_emb(n_tok * (dim / 256));
        for (auto& b : q6k_emb) { for (auto& q : b.ql) q = rng.next_u8(); for (auto& q : b.qh) q = rng.next_u8(); for (auto& s : b.scales) s = rng.next_i8(); b.d = f32_to_f16_ref(0.04f); }

        auto cmp_emb = [&](strix::GgmlType t, const void* base, float tol, const char* lbl) {
            std::vector<float> va(dim), vn(dim);
            strix::avx512::extract_embedding_row(t, reinterpret_cast<const uint8_t*>(base), tok, dim, va.data());
            strix::neon::extract_embedding_row(t, reinterpret_cast<const uint8_t*>(base), tok, dim, vn.data());
            for (int i = 0; i < dim; ++i) EXPECT_NEAR(vn[i], va[i], tol, lbl);
        };
        cmp_emb(strix::GgmlType::F32,  f32_emb.data(),  1e-4f, "neon_vs_avx_emb_F32");
        cmp_emb(strix::GgmlType::F16,  f16_emb.data(),  1e-4f, "neon_vs_avx_emb_F16");
        cmp_emb(strix::GgmlType::BF16, bf16_emb.data(), 1e-4f, "neon_vs_avx_emb_BF16");
        cmp_emb(strix::GgmlType::Q8_0, q8_emb.data(),   1e-2f, "neon_vs_avx_emb_Q8_0");
        cmp_emb(strix::GgmlType::Q4_K, q4k_emb.data(),  1e-2f, "neon_vs_avx_emb_Q4_K");
        cmp_emb(strix::GgmlType::Q6_K, q6k_emb.data(),  1e-2f, "neon_vs_avx_emb_Q6_K");
    }

    // 11c. shortlist_lmhead_q4_k & samplers
    {
        constexpr int32_t n_rows = 67, dim = 256;
        std::vector<RefQ4_K> w(n_rows);
        for (auto& b : w) {
            b.d = f32_to_f16_ref(rng.next_f32(0.01f, 0.05f));
            b.dmin = f32_to_f16_ref(rng.next_f32(0.005f, 0.03f));
            for (auto& s : b.scales) s = rng.next_u8();
            for (auto& q : b.qs) q = rng.next_u8();
        }
        std::vector<float> h(dim);
        for (float& v : h) v = rng.next_f32(-1.0f, 1.0f);

        std::vector<float> la(n_rows), ln(n_rows);
        int32_t ia = -1, in = -1;
        float va = 0.0f, vn = 0.0f;
        strix::avx512::shortlist_lmhead_q4_k(reinterpret_cast<const uint8_t*>(w.data()), n_rows, dim, h.data(), la.data(), &ia, &va);
        strix::neon::shortlist_lmhead_q4_k(reinterpret_cast<const uint8_t*>(w.data()), n_rows, dim, h.data(), ln.data(), &in, &vn);
        for (int32_t r = 0; r < n_rows; ++r) EXPECT_NEAR(ln[r], la[r], 1e-2f, "neon_vs_avx_shortlist_q4_k");
        EXPECT_TRUE(ia == in, "neon_vs_avx_shortlist_argmax_idx");

        float ga = 0.0f, gn = 0.0f;
        EXPECT_TRUE(strix::avx512::sample_greedy(la.data(), n_rows, &ga) ==
                    strix::neon::sample_greedy(ln.data(), n_rows, &gn),
                    "neon_vs_avx_sample_greedy_idx");
        uint64_t rng_a = 0xCAFE1234ULL, rng_n = 0xCAFE1234ULL;
        EXPECT_TRUE(strix::avx512::sample_top_k_top_p(la.data(), n_rows, 0.8f, 16, 0.95f, &rng_a) ==
                    strix::neon::sample_top_k_top_p(la.data(), n_rows, 0.8f, 16, 0.95f, &rng_n),
                    "neon_vs_avx_sample_top_k_top_p_parity");
    }

    // 11d. moe_routed_forward (F32 & Q4_K, SiluGlu & Gemma4 GeluGlu + down_exps_scale)
    {
        constexpr int32_t kD = 256, kMoe = 256, kExp = 4, kTopK = 2, kBatch = 2;
        std::vector<float> x_in(kBatch * kD);
        for (float& v : x_in) v = rng.next_f32(-0.5f, 0.5f);
        uint32_t tids[kBatch * kTopK] = {0u, 2u, 1u, 3u};
        float    twts[kBatch * kTopK] = {0.6f, 0.4f, 0.7f, 0.3f};
        uint32_t act_k[kBatch] = {kTopK, kTopK};
        float    dscales[kExp] = {0.8f, 1.1f, 0.95f, 1.25f};

        // F32 GeluGlu + down_exps_scale
        {
            std::vector<float> g_f32(kExp * kMoe * kD), u_f32(kExp * kMoe * kD), d_f32(kExp * kD * kMoe);
            for (float& v : g_f32) v = rng.next_f32(-0.2f, 0.2f);
            for (float& v : u_f32) v = rng.next_f32(-0.2f, 0.2f);
            for (float& v : d_f32) v = rng.next_f32(-0.2f, 0.2f);

            strix::avx512::MoeCpuLayerParams mp{};
            mp.gate_type       = strix::GgmlType::F32;
            mp.up_type         = strix::GgmlType::F32;
            mp.down_type       = strix::GgmlType::F32;
            mp.gate_exps       = reinterpret_cast<const uint8_t*>(g_f32.data());
            mp.up_exps         = reinterpret_cast<const uint8_t*>(u_f32.data());
            mp.down_exps       = reinterpret_cast<const uint8_t*>(d_f32.data());
            mp.gate_exp_stride = static_cast<uint64_t>(kMoe) * kD * sizeof(float);
            mp.up_exp_stride   = static_cast<uint64_t>(kMoe) * kD * sizeof(float);
            mp.down_exp_stride = static_cast<uint64_t>(kD) * kMoe * sizeof(float);
            mp.d_model         = kD;
            mp.moe_ffn         = kMoe;
            mp.shared_ffn      = 0;
            mp.n_experts       = kExp;
            mp.top_k           = kTopK;
            mp.activation      = strix::avx512::MoeActivation::GeluGlu;
            mp.down_exps_scale = dscales;

            std::vector<float> ya(kBatch * kD, 0.0f), yn(kBatch * kD, 0.0f);
            strix::avx512::moe_routed_forward(mp, x_in.data(), tids, twts, act_k, nullptr, nullptr, ya.data(), kBatch);
            strix::neon::moe_routed_forward(mp, x_in.data(), tids, twts, act_k, nullptr, nullptr, yn.data(), kBatch);
            for (size_t i = 0; i < ya.size(); ++i) EXPECT_NEAR(yn[i], ya[i], 1e-4f, "neon_vs_avx_moe_f32_geluglu");
        }

        // Quantized Q4_K / Q8_0 SiluGlu & GeluGlu
        {
            std::vector<RefQ4_K> g_q4(kExp * kMoe), u_q4(kExp * kMoe);
            std::vector<RefQ8_0> d_q8(kExp * kD * (kMoe / 32));
            for (auto& b : g_q4) { b.d = f32_to_f16_ref(0.0002f); b.dmin = f32_to_f16_ref(0.0001f); for (auto& s : b.scales) s = rng.next_u8(); for (auto& q : b.qs) q = rng.next_u8(); }
            for (auto& b : u_q4) { b.d = f32_to_f16_ref(0.0002f); b.dmin = f32_to_f16_ref(0.0001f); for (auto& s : b.scales) s = rng.next_u8(); for (auto& q : b.qs) q = rng.next_u8(); }
            for (auto& b : d_q8) { b.d = f32_to_f16_ref(0.002f); for (int l = 0; l < 32; ++l) b.qs[l] = rng.next_i8(); }

            strix::avx512::MoeCpuLayerParams mp{};
            mp.gate_type       = strix::GgmlType::Q4_K;
            mp.up_type         = strix::GgmlType::Q4_K;
            mp.down_type       = strix::GgmlType::Q8_0;
            mp.gate_exps       = reinterpret_cast<const uint8_t*>(g_q4.data());
            mp.up_exps         = reinterpret_cast<const uint8_t*>(u_q4.data());
            mp.down_exps       = reinterpret_cast<const uint8_t*>(d_q8.data());
            mp.gate_exp_stride = static_cast<uint64_t>(kMoe) * sizeof(RefQ4_K);
            mp.up_exp_stride   = static_cast<uint64_t>(kMoe) * sizeof(RefQ4_K);
            mp.down_exp_stride = static_cast<uint64_t>(kD) * (kMoe / 32) * sizeof(RefQ8_0);
            mp.d_model         = kD;
            mp.moe_ffn         = kMoe;
            mp.shared_ffn      = 0;
            mp.n_experts       = kExp;
            mp.top_k           = kTopK;
            mp.activation      = strix::avx512::MoeActivation::SiluGlu;

            std::vector<float> ya(kBatch * kD, 0.0f), yn(kBatch * kD, 0.0f);
            strix::avx512::moe_routed_forward(mp, x_in.data(), tids, twts, act_k, nullptr, nullptr, ya.data(), kBatch);
            strix::neon::moe_routed_forward(mp, x_in.data(), tids, twts, act_k, nullptr, nullptr, yn.data(), kBatch);
            for (size_t i = 0; i < ya.size(); ++i) EXPECT_NEAR(yn[i], ya[i], 1e-2f, "neon_vs_avx_moe_q4k_siluglu");

            mp.activation      = strix::avx512::MoeActivation::GeluGlu;
            mp.down_exps_scale = dscales;
            std::fill(ya.begin(), ya.end(), 0.0f);
            std::fill(yn.begin(), yn.end(), 0.0f);
            strix::avx512::moe_routed_forward(mp, x_in.data(), tids, twts, act_k, nullptr, nullptr, ya.data(), kBatch);
            strix::neon::moe_routed_forward_ex(
                mp, x_in.data(), tids, twts, act_k, nullptr, nullptr, yn.data(), kBatch,
                strix::neon::MoeActivation::GeluGlu, dscales);
            for (size_t i = 0; i < ya.size(); ++i) EXPECT_NEAR(yn[i], ya[i], 1e-2f, "neon_vs_avx_moe_q4k_geluglu");
        }
    }
#endif
}

} // namespace

int main(int argc, char** argv) {
    bool cpu_only = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--cpu-only") == 0) cpu_only = true;
    }
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    test_ple_q8_0();
    test_ple_fp8_e4m3();
    test_extract_embedding_row();
    test_shortlist_q4_k();
    test_csv_svd();
    test_samplers();
    test_tmac_2bit();
    test_spin_pool_concurrency();
    if (!cpu_only) {
        test_vk_round2_parity();
    } else {
        std::printf("[skip] 9. Vulkan Round-2 GPU shader parity skipped (--cpu-only).\n");
    }
    test_ple_iq4_nl_and_split_shard();
    test_neon_vs_avx512_parity();

    if (g_failures == 0) {
        std::printf("[PASS] All strix::avx512 SIMD & StrixSpinPool parity tests passed!\n");
        return 0;
    }
    std::fprintf(stderr, "[FAIL] %d SIMD parity test assertion(s) failed.\n", g_failures);
    return 1;
}
