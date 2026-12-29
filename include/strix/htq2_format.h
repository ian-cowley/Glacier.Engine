#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>
#if defined(__AVX2__) && !defined(__CUDACC__)
#include <immintrin.h>
#endif

namespace strix {

// ============================================================================
// HTQ2 (2.25 bpw Hadamard-Rotated Gaussian 2-bit) & StrixPipe Binary Structs
// ============================================================================
// Expert matrices are packed per expert as:
//   [ gate_exps: inter_dim x (dim/64) blocks ]
//   [ up_exps:   inter_dim x (dim/64) blocks ]
//   [ down_exps: dim       x (inter_dim/64) blocks ]
// For DeepSeek-V4.1-Flash-1214 (dim=5120, inter_dim=2304):
//   gate blocks = 2304 * 80 = 184,320
//   up   blocks = 2304 * 80 = 184,320
//   down blocks = 5120 * 36 = 184,320
//   total = 552,960 blocks * 18 B = 9,953,280 bytes = 2430 * 4096 B (exact 4K alignment!)

#pragma pack(push, 1)
struct BlockHtq2_64 {
    uint16_t fp16_scale; // RMS scale after orthonormal WHT-64 rotation
    uint8_t  q2[16];     // 64 x 2-bit Lloyd-Max Gaussian codes, LSB-first (4 codes/byte)
};
static_assert(sizeof(BlockHtq2_64) == 18, "BlockHtq2_64 must be exactly 18 packed bytes");

struct StrixExpertFileHeader {
    char     magic[8];            // "STRIXE1\0"
    uint32_t version;             // 1
    uint32_t layer_id;            // 0..39
    uint32_t dim;                 // 5120
    uint32_t inter_dim;           // 2304
    uint32_t n_total_experts;     // 384
    uint32_t n_hot_experts;       // 224 (resident in RAM)
    uint32_t n_cold_experts;      // 160 (NVMe O_DIRECT fallback)
    uint32_t expert_stride_bytes; // 9953280 (exact 4096-aligned per expert)
    uint64_t hot_data_offset;     // 4096-aligned byte offset to hot payload
    uint64_t cold_data_offset;    // 4096-aligned byte offset to cold payload (or 0 if split)
    uint64_t reserved;            // 0
};
static_assert(sizeof(StrixExpertFileHeader) == 64, "StrixExpertFileHeader must be 64 bytes");

inline constexpr uint8_t kPipeOpFwdHop1        = 0x51; // .200 (L0..13)  -> .108 (L14..31)
inline constexpr uint8_t kPipeOpFwdHop2        = 0x52; // .108 (L14..31) -> .101 (L32..39 + DSpark)
inline constexpr uint8_t kPipeOpVerifyRet      = 0x53; // .101 -> .200 verified token/logits delta
inline constexpr uint8_t kPipeOpPrefetchEngram = 0x54; // lead -> downstream best-effort Engram prefetch
inline constexpr uint8_t kPipeOpFwdSplitA      = 0x55; // pipelined split verify Part A (no VERIFY_RET)
inline constexpr uint8_t kPipeOpEarlyAbort     = 0x56; // terminal -> relay split early-abort hint (no reply)
inline constexpr uint8_t kPipeOpAnchorReady    = 0x57; // terminal -> lead fast anchor + emitted prefix before DSpark

inline constexpr uint8_t kPipeFlagHasL20Delta  = 0x01u;
inline constexpr uint8_t kPipeFlagResidualQ8_64 = 0x02u;
inline constexpr uint8_t kPipeFlagHasPreMix    = 0x04u;
inline constexpr uint8_t kPipeFlagSkipLmHead     = 0x08u;
inline constexpr uint8_t kPipeFlagHasL20State    = 0x10u;
inline constexpr uint8_t kPipeFlagHasSampleParam = 0x20u;
inline constexpr uint8_t kPipeFlagHasTokenIds    = 0x40u;
inline constexpr uint8_t kPipeFlagVerifySpec     = 0x80u;

inline constexpr size_t kPipeQ8BlockElems = 64u;
inline constexpr size_t kPipeQ8BlockBytes = 66u; // 2 B fp16 scale + 64 B int8

struct Ds41SampleParams {
    float    temperature = 0.0f;
    float    top_p = 1.0f;
    float    min_p = 0.0f;
    float    repeat_penalty = 1.0f;
    uint32_t top_k = 0u;
    uint32_t seed_lo = 0u;
};
static_assert(sizeof(Ds41SampleParams) == 24, "Ds41SampleParams must be 24 bytes");

struct StrixPipeFrameHeader {
    uint8_t  opcode;         // kPipeOp*
    uint8_t  has_l20_delta;  // bitmask: kPipeFlagHasL20Delta | kPipeFlagResidualQ8_64
    uint16_t batch_tokens;   // B = 1..5
    uint16_t l20_slot_count; // 0..B
    uint32_t seq_id;
    uint32_t start_pos;
    uint32_t l20_slot_start;
};
static_assert(sizeof(StrixPipeFrameHeader) == 18, "StrixPipeFrameHeader must be 18 bytes");
#pragma pack(pop)

inline constexpr uint32_t kMaxGroupTokens = 8u;
struct alignas(16) StrixExpertGroup {
    uint32_t expert_id;
    uint32_t count;
    uint32_t _pad0;
    uint32_t _pad1;
    uint32_t pair_idx[kMaxGroupTokens];
    uint32_t tok_idx[kMaxGroupTokens];
    float    weight[kMaxGroupTokens];
};
static_assert(sizeof(StrixExpertGroup) == 112, "StrixExpertGroup must be 112 bytes");

inline uint32_t build_expert_groups(const uint32_t* exp_ids,
                                    const float* exp_wts,
                                    uint32_t B,
                                    uint32_t topk,
                                    float routed_scale,
                                    StrixExpertGroup* out_groups,
                                    uint32_t max_per_group = 5u) noexcept {
    const uint32_t cap = (max_per_group == 0u) ? 1u : (max_per_group <= kMaxGroupTokens ? max_per_group : kMaxGroupTokens);
    const uint32_t total_pairs = B * topk;
    uint32_t n_groups = 0;
    for (uint32_t p = 0; p < total_pairs; ++p) {
        const uint32_t eid = exp_ids[p];
        const uint32_t tok = p / topk;
        const float wt = exp_wts[p] * routed_scale;
        uint32_t found = n_groups;
        for (uint32_t g = 0; g < n_groups; ++g) {
            if (out_groups[g].expert_id == eid && out_groups[g].count < cap) {
                found = g;
                break;
            }
        }
        if (found == n_groups) {
            StrixExpertGroup& grp = out_groups[n_groups++];
            std::memset(&grp, 0, sizeof(grp));
            grp.expert_id = eid;
            grp.count = 0u;
        }
        StrixExpertGroup& dst = out_groups[found];
        const uint32_t slot = dst.count++;
        dst.pair_idx[slot] = p;
        dst.tok_idx[slot] = tok;
        dst.weight[slot] = wt;
    }
    return n_groups;
}

// Lloyd-Max optimal 4-level centroids for N(0, 1) and decision midpoint.
inline constexpr float kHtq2Codebook[4] = {
    -1.5104176f, -0.4527800f, 0.4527800f, 1.5104176f
};
inline constexpr float kHtq2Threshold = 0.9815988f;

inline constexpr size_t htq2_expert_stride_bytes(uint32_t dim, uint32_t inter_dim) noexcept {
    const size_t gate_blks = static_cast<size_t>(inter_dim) * (dim / 64u);
    const size_t down_blks = static_cast<size_t>(dim) * (inter_dim / 64u);
    return (2u * gate_blks + down_blks) * sizeof(BlockHtq2_64);
}

inline constexpr size_t htq2_soa_q2_bytes(uint32_t rows, uint32_t K) noexcept {
    return static_cast<size_t>(rows) * (K / 4u);
}

inline constexpr size_t htq2_soa_scale_bytes(uint32_t rows, uint32_t K) noexcept {
    return static_cast<size_t>(rows) * (K / 64u) * sizeof(uint16_t);
}

inline constexpr size_t htq2_soa_mat_bytes(uint32_t rows, uint32_t K) noexcept {
    return htq2_soa_q2_bytes(rows, K) + htq2_soa_scale_bytes(rows, K);
}

inline constexpr size_t htq2_soa_expert_stride_bytes(uint32_t dim, uint32_t inter_dim) noexcept {
    return 2u * htq2_soa_mat_bytes(inter_dim, dim) + htq2_soa_mat_bytes(dim, inter_dim);
}

inline uint16_t f32_to_fp16(float f) noexcept {
    uint32_t x = 0;
    std::memcpy(&x, &f, sizeof(x));
    const uint32_t sign = (x >> 16) & 0x8000u;
    const int32_t exp = static_cast<int32_t>((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = x & 0x7FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return static_cast<uint16_t>(sign);
        mant = (mant | 0x800000u) >> (1 - exp);
        return static_cast<uint16_t>(sign | ((mant + 0x1000u) >> 13));
    }
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7BFFu);
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | ((mant + 0x1000u) >> 13));
}

inline float fp16_to_f32(uint16_t h) noexcept {
#if defined(__F16C__) && !defined(__CUDACC__)
    return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(static_cast<int>(h))));
#else
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x3FFu;
    uint32_t out = 0;
    if (exp == 0) {
        if (mant == 0) {
            out = sign;
        } else {
            exp = 1;
            while ((mant & 0x400u) == 0) {
                mant <<= 1;
                --exp;
            }
            mant &= 0x3FFu;
            out = sign | ((exp + (127u - 15u)) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        out = sign | 0x7F800000u | (mant << 13);
    } else {
        out = sign | ((exp + (127u - 15u)) << 23) | (mant << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &out, sizeof(f));
    return f;
#endif
}

inline constexpr float kHtq2ScalePer18_60 = 0.025171834f;

// HTQ1 (1.25 bpw: 8 B packed sign bits + 2 B FP16 scale per 64-weight WHT block)
inline constexpr size_t htq1_soa_q1_bytes(uint32_t rows, uint32_t K) noexcept {
    return static_cast<size_t>(rows) * (K / 8u);
}

inline constexpr size_t htq1_soa_scale_bytes(uint32_t rows, uint32_t K) noexcept {
    return static_cast<size_t>(rows) * (K / 64u) * sizeof(uint16_t);
}

inline constexpr size_t htq1_soa_mat_bytes(uint32_t rows, uint32_t K) noexcept {
    return htq1_soa_q1_bytes(rows, K) + htq1_soa_scale_bytes(rows, K);
}

inline constexpr size_t htq1_soa_expert_stride_bytes(uint32_t dim, uint32_t inter_dim) noexcept {
    return 2u * htq1_soa_mat_bytes(inter_dim, dim) + htq1_soa_mat_bytes(dim, inter_dim);
}

inline void convert_htq2_soa_mat_to_htq1_soa(const uint8_t* src_mat,
                                             uint8_t* dst_mat,
                                             uint32_t rows,
                                             uint32_t K) noexcept {
    const size_t nb = K / 64u;
    const uint8_t* src_q2 = src_mat;
    const auto* src_sc = reinterpret_cast<const uint16_t*>(src_mat + htq2_soa_q2_bytes(rows, K));
    uint8_t* dst_q1 = dst_mat;
    auto* dst_sc = reinterpret_cast<uint16_t*>(dst_mat + htq1_soa_q1_bytes(rows, K));
    constexpr float kInnerVal = 0.4527800f;
    constexpr float kOuterVal = 1.5104176f;
    constexpr float kScaleDiv = 60.0f * kHtq2ScalePer18_60;

    for (uint32_t r = 0u; r < rows; ++r) {
        const size_t r_off = static_cast<size_t>(r) * nb;
        for (size_t b = 0u; b < nb; ++b) {
            const uint8_t* q2 = src_q2 + (r_off + b) * 16u;
            const float s_htq2 = fp16_to_f32(src_sc[r_off + b]);
            uint64_t mask64 = 0ull;
            uint32_t n_outer = 0u;
            for (uint32_t g = 0u; g < 16u; ++g) {
                const uint8_t pk = q2[g];
                for (uint32_t p = 0u; p < 4u; ++p) {
                    const uint32_t code = (pk >> (2u * p)) & 3u;
                    const uint64_t sign_bit = static_cast<uint64_t>((code >> 1u) & 1u);
                    const uint32_t idx = p * 16u + g;
                    mask64 |= (sign_bit << idx);
                    n_outer += (code == 0u || code == 3u) ? 1u : 0u;
                }
            }
            std::memcpy(dst_q1 + (r_off + b) * 8u, &mask64, sizeof(mask64));
            const float mean_abs =
                (static_cast<float>(n_outer) * kOuterVal + static_cast<float>(64u - n_outer) * kInnerVal) *
                (1.0f / 64.0f);
            const float c1 = s_htq2 * mean_abs * 1.07f;
            dst_sc[r_off + b] = f32_to_fp16(c1 / kScaleDiv);
        }
    }
}

inline void convert_htq2_soa_expert_to_htq1_soa(const uint8_t* src_exp,
                                                uint8_t* dst_exp,
                                                uint32_t dim,
                                                uint32_t inter_dim) noexcept {
    const size_t src_gate_bytes = htq2_soa_mat_bytes(inter_dim, dim);
    const size_t dst_gate_bytes = htq1_soa_mat_bytes(inter_dim, dim);
    convert_htq2_soa_mat_to_htq1_soa(src_exp, dst_exp, inter_dim, dim);
    convert_htq2_soa_mat_to_htq1_soa(src_exp + src_gate_bytes, dst_exp + dst_gate_bytes, inter_dim, dim);
    convert_htq2_soa_mat_to_htq1_soa(src_exp + 2u * src_gate_bytes, dst_exp + 2u * dst_gate_bytes, dim, inter_dim);
}

// Orthonormal 64-point Walsh-Hadamard transform (forward == inverse: y = (1/8) * H_64 * x).
inline void wht64_inplace(float x[64]) noexcept {
#if defined(__AVX2__) && !defined(__CUDACC__)
    __m256 r0 = _mm256_loadu_ps(x + 0);
    __m256 r1 = _mm256_loadu_ps(x + 8);
    __m256 r2 = _mm256_loadu_ps(x + 16);
    __m256 r3 = _mm256_loadu_ps(x + 24);
    __m256 r4 = _mm256_loadu_ps(x + 32);
    __m256 r5 = _mm256_loadu_ps(x + 40);
    __m256 r6 = _mm256_loadu_ps(x + 48);
    __m256 r7 = _mm256_loadu_ps(x + 56);

    auto bfly = [](__m256& a, __m256& b) noexcept {
        const __m256 u = a;
        const __m256 v = b;
        a = _mm256_add_ps(u, v);
        b = _mm256_sub_ps(u, v);
    };
    bfly(r0, r4); bfly(r1, r5); bfly(r2, r6); bfly(r3, r7);
    bfly(r0, r2); bfly(r1, r3); bfly(r4, r6); bfly(r5, r7);
    bfly(r0, r1); bfly(r2, r3); bfly(r4, r5); bfly(r6, r7);

    const __m256 v_inv8 = _mm256_set1_ps(0.125f);
    const __m256 sign2 = _mm256_setr_ps(1.0f, 1.0f, -1.0f, -1.0f, 1.0f, 1.0f, -1.0f, -1.0f);
    const __m256 sign1 = _mm256_setr_ps(0.125f, -0.125f, 0.125f, -0.125f, 0.125f, -0.125f, 0.125f, -0.125f);
    auto finish8 = [&](__m256 r) noexcept -> __m256 {
        const __m128 lo = _mm256_castps256_ps128(r);
        const __m128 hi = _mm256_extractf128_ps(r, 1);
        r = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_add_ps(lo, hi)), _mm_sub_ps(lo, hi), 1);
        const __m256 u2 = _mm256_shuffle_ps(r, r, _MM_SHUFFLE(1, 0, 1, 0));
        const __m256 v2 = _mm256_shuffle_ps(r, r, _MM_SHUFFLE(3, 2, 3, 2));
        r = _mm256_fmadd_ps(v2, sign2, u2);
        const __m256 u1 = _mm256_moveldup_ps(r);
        const __m256 v1 = _mm256_movehdup_ps(r);
        return _mm256_fmadd_ps(v1, sign1, _mm256_mul_ps(u1, v_inv8));
    };

    _mm256_storeu_ps(x + 0, finish8(r0));
    _mm256_storeu_ps(x + 8, finish8(r1));
    _mm256_storeu_ps(x + 16, finish8(r2));
    _mm256_storeu_ps(x + 24, finish8(r3));
    _mm256_storeu_ps(x + 32, finish8(r4));
    _mm256_storeu_ps(x + 40, finish8(r5));
    _mm256_storeu_ps(x + 48, finish8(r6));
    _mm256_storeu_ps(x + 56, finish8(r7));
    return;
#endif
    for (int len = 1; len < 64; len <<= 1) {
        for (int i = 0; i < 64; i += (len << 1)) {
            for (int j = 0; j < len; ++j) {
                const float u = x[i + j];
                const float v = x[i + j + len];
                x[i + j] = u + v;
                x[i + j + len] = u - v;
            }
        }
    }
    constexpr float kInv8 = 0.125f;
    for (int i = 0; i < 64; ++i) {
        x[i] *= kInv8;
    }
}

inline void wht64_vector(const float* src, float* dst, size_t len) noexcept {
    float buf[64];
    for (size_t off = 0; off < len; off += 64) {
        std::memcpy(buf, src + off, 64 * sizeof(float));
        wht64_inplace(buf);
        std::memcpy(dst + off, buf, 64 * sizeof(float));
    }
}

inline void encode_htq2_block64(const float* src64, uint16_t& out_scale, uint8_t out_q2[16]) noexcept {
    float wrot[64];
    std::memcpy(wrot, src64, 64 * sizeof(float));
    wht64_inplace(wrot);

    float sum2 = 0.0f;
    for (int i = 0; i < 64; ++i) {
        sum2 += wrot[i] * wrot[i];
    }
    float sigma = std::sqrt(sum2 / 64.0f);
    if (sigma > 1e-12f) {
        float num = 0.0f;
        float den = 0.0f;
        const float inv = 1.0f / sigma;
        for (int i = 0; i < 64; ++i) {
            const float u = wrot[i] * inv;
            const uint8_t c = (u < -kHtq2Threshold) ? 0u : (u < 0.0f ? 1u : (u < kHtq2Threshold ? 2u : 3u));
            const float q = kHtq2Codebook[c];
            num += wrot[i] * q;
            den += q * q;
        }
        if (den > 1e-12f) {
            sigma = num / den;
        }
    }
    out_scale = f32_to_fp16(sigma);
    const float sc_q = fp16_to_f32(out_scale);
    const float inv_s = (std::fabs(sc_q) > 1e-12f) ? (1.0f / sc_q) : 0.0f;
    std::memset(out_q2, 0, 16);
    for (int i = 0; i < 64; ++i) {
        const float u = wrot[i] * inv_s;
        const uint8_t c = (u < -kHtq2Threshold) ? 0u : (u < 0.0f ? 1u : (u < kHtq2Threshold ? 2u : 3u));
        out_q2[i >> 2] |= static_cast<uint8_t>(c << ((i & 3) * 2));
    }
}

inline void encode_htq2_row(const float* src, size_t K, BlockHtq2_64* dst) noexcept {
    const size_t nb = K / 64u;
    for (size_t b = 0; b < nb; ++b) {
        encode_htq2_block64(src + b * 64u, dst[b].fp16_scale, dst[b].q2);
    }
}

inline void encode_htq2_soa_row(const float* src, size_t K, uint8_t* dst_q2_row, uint16_t* dst_sc_row) noexcept {
    const size_t nb = K / 64u;
    for (size_t b = 0; b < nb; ++b) {
        encode_htq2_block64(src + b * 64u, dst_sc_row[b], dst_q2_row + b * 16u);
    }
}

inline float decode_htq2_dot_f32(const BlockHtq2_64* row, const float* x_rot, size_t K) noexcept {
    const size_t nb = K / 64u;
    float total = 0.0f;
    for (size_t b = 0; b < nb; ++b) {
        const float sc = fp16_to_f32(row[b].fp16_scale);
        const float* xb = x_rot + b * 64u;
        float bsum = 0.0f;
        for (int i = 0; i < 64; ++i) {
            const uint8_t c = (row[b].q2[i >> 2] >> ((i & 3) * 2)) & 0x3u;
            bsum += kHtq2Codebook[c] * xb[i];
        }
        total += sc * bsum;
    }
    return total;
}

#if defined(__AVX2__) && !defined(__CUDACC__)
inline float hsum256_ps(__m256 v) noexcept {
    const __m128 lo = _mm256_castps256_ps128(v);
    const __m128 hi = _mm256_extractf128_ps(v, 1);
    const __m128 s128 = _mm_add_ps(lo, hi);
    const __m128 shuf = _mm_movehdup_ps(s128);
    const __m128 sums = _mm_add_ps(s128, shuf);
    return _mm_cvtss_f32(_mm_add_ss(sums, _mm_movehl_ps(shuf, sums)));
}
#endif

inline float decode_htq2_soa_dot_f32(const uint8_t* q2_row, const uint16_t* sc_row, const float* x_rot, size_t K) noexcept {
    const size_t nb = K / 64u;
    float total = 0.0f;
#if defined(__AVX2__) && !defined(__CUDACC__)
    const __m256 v_lut = _mm256_setr_ps(
        -1.5104176f, -0.4527800f, 0.4527800f, 1.5104176f,
        -1.5104176f, -0.4527800f, 0.4527800f, 1.5104176f);
    const __m256i v_shifts = _mm256_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14);
    const __m256i v_mask = _mm256_set1_epi32(3);
    for (size_t b = 0; b < nb; ++b) {
        const float sc = fp16_to_f32(sc_row[b]);
        const uint8_t* q2 = q2_row + b * 16u;
        const float* xb = x_rot + b * 64u;
        __m256 bacc = _mm256_setzero_ps();
        for (int g = 0; g < 8; ++g) {
            const uint32_t pk16 = static_cast<uint32_t>(q2[g * 2])
                                | (static_cast<uint32_t>(q2[g * 2 + 1]) << 8);
            const __m256i idx8 = _mm256_and_si256(
                _mm256_srlv_epi32(_mm256_set1_epi32(static_cast<int>(pk16)), v_shifts),
                v_mask);
            const __m256 w8 = _mm256_permutevar8x32_ps(v_lut, idx8);
            const __m256 x8 = _mm256_loadu_ps(xb + g * 8);
            bacc = _mm256_fmadd_ps(w8, x8, bacc);
        }
        total += sc * hsum256_ps(bacc);
    }
    return total;
#else
    for (size_t b = 0; b < nb; ++b) {
        const float sc = fp16_to_f32(sc_row[b]);
        const uint8_t* q2 = q2_row + b * 16u;
        const float* xb = x_rot + b * 64u;
        float bsum = 0.0f;
        for (int i = 0; i < 64; ++i) {
            const uint8_t c = (q2[i >> 2] >> ((i & 3) * 2)) & 0x3u;
            bsum += kHtq2Codebook[c] * xb[i];
        }
        total += sc * bsum;
    }
    return total;
#endif
}

inline void decode_htq2_soa_4rows_f32(const uint8_t* q2_base,
                                      size_t q2_row_stride,
                                      const uint16_t* sc_base,
                                      size_t sc_row_stride,
                                      const float* x_rot,
                                      size_t K,
                                      float out4[4]) noexcept {
#if defined(__AVX2__) && !defined(__CUDACC__)
    const size_t nb = K / 64u;
    const uint8_t* q2_0 = q2_base;
    const uint8_t* q2_1 = q2_base + q2_row_stride;
    const uint8_t* q2_2 = q2_base + 2u * q2_row_stride;
    const uint8_t* q2_3 = q2_base + 3u * q2_row_stride;
    const uint16_t* sc0 = sc_base;
    const uint16_t* sc1 = sc_base + sc_row_stride;
    const uint16_t* sc2 = sc_base + 2u * sc_row_stride;
    const uint16_t* sc3 = sc_base + 3u * sc_row_stride;
    const __m256 v_lut = _mm256_setr_ps(
        -1.5104176f, -0.4527800f, 0.4527800f, 1.5104176f,
        -1.5104176f, -0.4527800f, 0.4527800f, 1.5104176f);
    const __m256i v_shifts = _mm256_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14);
    const __m256i v_mask = _mm256_set1_epi32(3);
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    for (size_t b = 0; b < nb; ++b) {
        const size_t b16 = b * 16u;
        const float* xb = x_rot + b * 64u;
        __m256 ba0 = _mm256_setzero_ps();
        __m256 ba1 = _mm256_setzero_ps();
        __m256 ba2 = _mm256_setzero_ps();
        __m256 ba3 = _mm256_setzero_ps();
        for (int g = 0; g < 8; ++g) {
            const __m256 x8 = _mm256_loadu_ps(xb + g * 8);
            const size_t g2 = b16 + static_cast<size_t>(g * 2);
            const uint32_t pk0 = static_cast<uint32_t>(q2_0[g2]) | (static_cast<uint32_t>(q2_0[g2 + 1u]) << 8);
            const uint32_t pk1 = static_cast<uint32_t>(q2_1[g2]) | (static_cast<uint32_t>(q2_1[g2 + 1u]) << 8);
            const uint32_t pk2 = static_cast<uint32_t>(q2_2[g2]) | (static_cast<uint32_t>(q2_2[g2 + 1u]) << 8);
            const uint32_t pk3 = static_cast<uint32_t>(q2_3[g2]) | (static_cast<uint32_t>(q2_3[g2 + 1u]) << 8);
            ba0 = _mm256_fmadd_ps(_mm256_permutevar8x32_ps(v_lut, _mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32(static_cast<int>(pk0)), v_shifts), v_mask)), x8, ba0);
            ba1 = _mm256_fmadd_ps(_mm256_permutevar8x32_ps(v_lut, _mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32(static_cast<int>(pk1)), v_shifts), v_mask)), x8, ba1);
            ba2 = _mm256_fmadd_ps(_mm256_permutevar8x32_ps(v_lut, _mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32(static_cast<int>(pk2)), v_shifts), v_mask)), x8, ba2);
            ba3 = _mm256_fmadd_ps(_mm256_permutevar8x32_ps(v_lut, _mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32(static_cast<int>(pk3)), v_shifts), v_mask)), x8, ba3);
        }
        acc0 += fp16_to_f32(sc0[b]) * hsum256_ps(ba0);
        acc1 += fp16_to_f32(sc1[b]) * hsum256_ps(ba1);
        acc2 += fp16_to_f32(sc2[b]) * hsum256_ps(ba2);
        acc3 += fp16_to_f32(sc3[b]) * hsum256_ps(ba3);
    }
    out4[0] = acc0;
    out4[1] = acc1;
    out4[2] = acc2;
    out4[3] = acc3;
#else
    for (int i = 0; i < 4; ++i) {
        out4[i] = decode_htq2_soa_dot_f32(
            q2_base + static_cast<size_t>(i) * q2_row_stride,
            sc_base + static_cast<size_t>(i) * sc_row_stride,
            x_rot,
            K);
    }
#endif
}

// ============================================================================
// HTQ3 (3.25 bpw Hadamard-Rotated Gaussian 3-bit, 8-level Lloyd-Max N(0,1))
// ============================================================================
inline constexpr float kHtq3Codebook[8] = {
    -2.1519927f, -1.3439093f, -0.7560053f, -0.2450942f,
     0.2450942f,  0.7560053f,  1.3439093f,  2.1519927f
};
inline constexpr float kHtq3Thresholds[3] = {
    0.5005498f, 1.0499573f, 1.7479510f
};

#pragma pack(push, 1)
struct BlockHtq3_64 {
    uint16_t fp16_scale; // RMS scale after orthonormal WHT-64 rotation
    uint8_t  q3[24];     // 8 groups x 3 bytes (8 x 3-bit codes packed LSB-first into 24 bits)
};
#pragma pack(pop)
static_assert(sizeof(BlockHtq3_64) == 26, "BlockHtq3_64 must be exactly 26 packed bytes");

inline constexpr size_t htq3_soa_q3_bytes(uint32_t rows, uint32_t K) noexcept {
    return static_cast<size_t>(rows) * (K / 64u) * 24u;
}

inline constexpr size_t htq3_soa_scale_bytes(uint32_t rows, uint32_t K) noexcept {
    return static_cast<size_t>(rows) * (K / 64u) * sizeof(uint16_t);
}

inline constexpr size_t htq3_soa_mat_bytes(uint32_t rows, uint32_t K) noexcept {
    return htq3_soa_q3_bytes(rows, K) + htq3_soa_scale_bytes(rows, K);
}

inline uint8_t classify_htq3_level(float u) noexcept {
    if (u >= 0.0f) {
        if (u < kHtq3Thresholds[0]) return 4u;
        if (u < kHtq3Thresholds[1]) return 5u;
        if (u < kHtq3Thresholds[2]) return 6u;
        return 7u;
    }
    const float au = -u;
    if (au < kHtq3Thresholds[0]) return 3u;
    if (au < kHtq3Thresholds[1]) return 2u;
    if (au < kHtq3Thresholds[2]) return 1u;
    return 0u;
}

inline void encode_htq3_block64(const float* src64, uint16_t& out_scale, uint8_t out_q3[24]) noexcept {
    float wrot[64];
    std::memcpy(wrot, src64, 64 * sizeof(float));
    wht64_inplace(wrot);

    float sum2 = 0.0f;
    for (int i = 0; i < 64; ++i) {
        sum2 += wrot[i] * wrot[i];
    }
    float sigma = std::sqrt(sum2 / 64.0f);
    if (sigma > 1e-12f) {
        float num = 0.0f;
        float den = 0.0f;
        const float inv = 1.0f / sigma;
        for (int i = 0; i < 64; ++i) {
            const uint8_t c = classify_htq3_level(wrot[i] * inv);
            const float q = kHtq3Codebook[c];
            num += wrot[i] * q;
            den += q * q;
        }
        if (den > 1e-12f) {
            sigma = num / den;
        }
    }
    out_scale = f32_to_fp16(sigma);
    const float sc_q = fp16_to_f32(out_scale);
    const float inv_s = (std::fabs(sc_q) > 1e-12f) ? (1.0f / sc_q) : 0.0f;
    for (int g = 0; g < 8; ++g) {
        uint32_t packed24 = 0u;
        for (int i = 0; i < 8; ++i) {
            const uint32_t c = classify_htq3_level(wrot[g * 8 + i] * inv_s);
            packed24 |= (c << (i * 3));
        }
        out_q3[g * 3 + 0] = static_cast<uint8_t>(packed24 & 0xFFu);
        out_q3[g * 3 + 1] = static_cast<uint8_t>((packed24 >> 8) & 0xFFu);
        out_q3[g * 3 + 2] = static_cast<uint8_t>((packed24 >> 16) & 0xFFu);
    }
}

inline void encode_htq3_soa_row(const float* src, size_t K, uint8_t* dst_q3_row, uint16_t* dst_sc_row) noexcept {
    const size_t nb = K / 64u;
    for (size_t b = 0; b < nb; ++b) {
        encode_htq3_block64(src + b * 64u, dst_sc_row[b], dst_q3_row + b * 24u);
    }
}

inline float decode_htq3_soa_dot_f32(const uint8_t* q3_row, const uint16_t* sc_row, const float* x_rot, size_t K) noexcept {
    const size_t nb = K / 64u;
    float total = 0.0f;
#if defined(__AVX2__) && !defined(__CUDACC__)
    const __m256 v_lut = _mm256_loadu_ps(kHtq3Codebook);
    const __m256i v_shifts = _mm256_setr_epi32(0, 3, 6, 9, 12, 15, 18, 21);
    const __m256i v_mask = _mm256_set1_epi32(7);
    for (size_t b = 0; b < nb; ++b) {
        const float sc = fp16_to_f32(sc_row[b]);
        const uint8_t* q3 = q3_row + b * 24u;
        const float* xb = x_rot + b * 64u;
        __m256 bacc = _mm256_setzero_ps();
        for (int g = 0; g < 8; ++g) {
            const uint32_t packed24 = static_cast<uint32_t>(q3[g * 3 + 0])
                                    | (static_cast<uint32_t>(q3[g * 3 + 1]) << 8)
                                    | (static_cast<uint32_t>(q3[g * 3 + 2]) << 16);
            const __m256i idx8 = _mm256_and_si256(
                _mm256_srlv_epi32(_mm256_set1_epi32(static_cast<int>(packed24)), v_shifts),
                v_mask);
            const __m256 w8 = _mm256_permutevar8x32_ps(v_lut, idx8);
            const __m256 x8 = _mm256_loadu_ps(xb + g * 8);
            bacc = _mm256_fmadd_ps(w8, x8, bacc);
        }
        total += sc * hsum256_ps(bacc);
    }
    return total;
#else
    for (size_t b = 0; b < nb; ++b) {
        const float sc = fp16_to_f32(sc_row[b]);
        const uint8_t* q3 = q3_row + b * 24u;
        const float* xb = x_rot + b * 64u;
        float bsum = 0.0f;
        for (int g = 0; g < 8; ++g) {
            const uint32_t packed24 = static_cast<uint32_t>(q3[g * 3 + 0])
                                    | (static_cast<uint32_t>(q3[g * 3 + 1]) << 8)
                                    | (static_cast<uint32_t>(q3[g * 3 + 2]) << 16);
            for (int i = 0; i < 8; ++i) {
                const uint32_t c = (packed24 >> (i * 3)) & 0x7u;
                bsum += kHtq3Codebook[c] * xb[g * 8 + i];
            }
        }
        total += sc * bsum;
    }
    return total;
#endif
}

inline void decode_htq3_soa_4rows_f32(const uint8_t* q3_base,
                                      size_t q3_row_stride,
                                      const uint16_t* sc_base,
                                      size_t sc_row_stride,
                                      const float* x_rot,
                                      size_t K,
                                      float out4[4]) noexcept {
#if defined(__AVX2__) && !defined(__CUDACC__)
    const size_t nb = K / 64u;
    const uint8_t* q3_0 = q3_base;
    const uint8_t* q3_1 = q3_base + q3_row_stride;
    const uint8_t* q3_2 = q3_base + 2u * q3_row_stride;
    const uint8_t* q3_3 = q3_base + 3u * q3_row_stride;
    const uint16_t* sc0 = sc_base;
    const uint16_t* sc1 = sc_base + sc_row_stride;
    const uint16_t* sc2 = sc_base + 2u * sc_row_stride;
    const uint16_t* sc3 = sc_base + 3u * sc_row_stride;
    const __m256 v_lut = _mm256_loadu_ps(kHtq3Codebook);
    const __m256i v_shifts = _mm256_setr_epi32(0, 3, 6, 9, 12, 15, 18, 21);
    const __m256i v_mask = _mm256_set1_epi32(7);
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    for (size_t b = 0; b < nb; ++b) {
        const size_t b24 = b * 24u;
        const float* xb = x_rot + b * 64u;
        __m256 ba0 = _mm256_setzero_ps();
        __m256 ba1 = _mm256_setzero_ps();
        __m256 ba2 = _mm256_setzero_ps();
        __m256 ba3 = _mm256_setzero_ps();
        for (int g = 0; g < 8; ++g) {
            const __m256 x8 = _mm256_loadu_ps(xb + g * 8);
            const size_t g3 = b24 + static_cast<size_t>(g * 3);
            const uint32_t pk0 = static_cast<uint32_t>(q3_0[g3]) | (static_cast<uint32_t>(q3_0[g3 + 1u]) << 8) | (static_cast<uint32_t>(q3_0[g3 + 2u]) << 16);
            const uint32_t pk1 = static_cast<uint32_t>(q3_1[g3]) | (static_cast<uint32_t>(q3_1[g3 + 1u]) << 8) | (static_cast<uint32_t>(q3_1[g3 + 2u]) << 16);
            const uint32_t pk2 = static_cast<uint32_t>(q3_2[g3]) | (static_cast<uint32_t>(q3_2[g3 + 1u]) << 8) | (static_cast<uint32_t>(q3_2[g3 + 2u]) << 16);
            const uint32_t pk3 = static_cast<uint32_t>(q3_3[g3]) | (static_cast<uint32_t>(q3_3[g3 + 1u]) << 8) | (static_cast<uint32_t>(q3_3[g3 + 2u]) << 16);
            ba0 = _mm256_fmadd_ps(_mm256_permutevar8x32_ps(v_lut, _mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32(static_cast<int>(pk0)), v_shifts), v_mask)), x8, ba0);
            ba1 = _mm256_fmadd_ps(_mm256_permutevar8x32_ps(v_lut, _mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32(static_cast<int>(pk1)), v_shifts), v_mask)), x8, ba1);
            ba2 = _mm256_fmadd_ps(_mm256_permutevar8x32_ps(v_lut, _mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32(static_cast<int>(pk2)), v_shifts), v_mask)), x8, ba2);
            ba3 = _mm256_fmadd_ps(_mm256_permutevar8x32_ps(v_lut, _mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32(static_cast<int>(pk3)), v_shifts), v_mask)), x8, ba3);
        }
        acc0 += fp16_to_f32(sc0[b]) * hsum256_ps(ba0);
        acc1 += fp16_to_f32(sc1[b]) * hsum256_ps(ba1);
        acc2 += fp16_to_f32(sc2[b]) * hsum256_ps(ba2);
        acc3 += fp16_to_f32(sc3[b]) * hsum256_ps(ba3);
    }
    out4[0] = acc0;
    out4[1] = acc1;
    out4[2] = acc2;
    out4[3] = acc3;
#else
    for (int i = 0; i < 4; ++i) {
        out4[i] = decode_htq3_soa_dot_f32(
            q3_base + static_cast<size_t>(i) * q3_row_stride,
            sc_base + static_cast<size_t>(i) * sc_row_stride,
            x_rot,
            K);
    }
#endif
}

inline void encode_q8_64(const float* src, size_t n, uint8_t* dst) noexcept {
    const size_t nb = n / kPipeQ8BlockElems;
    for (size_t b = 0; b < nb; ++b) {
        const float* x = src + b * kPipeQ8BlockElems;
        float amax = 0.0f;
        for (size_t i = 0; i < kPipeQ8BlockElems; ++i) {
            const float v = std::fabs(x[i]);
            if (v > amax) amax = v;
        }
        const float sc = amax / 127.0f;
        const uint16_t fp16_sc = f32_to_fp16(sc);
        const float sc_q = fp16_to_f32(fp16_sc);
        const float inv = (std::fabs(sc_q) > 1e-12f) ? (1.0f / sc_q) : 0.0f;
        uint8_t* blk = dst + b * kPipeQ8BlockBytes;
        std::memcpy(blk, &fp16_sc, sizeof(fp16_sc));
        auto* q = reinterpret_cast<int8_t*>(blk + sizeof(fp16_sc));
        for (size_t i = 0; i < kPipeQ8BlockElems; ++i) {
            int v = static_cast<int>(std::lrintf(x[i] * inv));
            if (v < -127) v = -127;
            if (v > 127) v = 127;
            q[i] = static_cast<int8_t>(v);
        }
    }
}

inline void decode_q8_64(const uint8_t* src, size_t n, float* dst) noexcept {
    const size_t nb = n / kPipeQ8BlockElems;
    for (size_t b = 0; b < nb; ++b) {
        const uint8_t* blk = src + b * kPipeQ8BlockBytes;
        uint16_t fp16_sc = 0;
        std::memcpy(&fp16_sc, blk, sizeof(fp16_sc));
        const float sc = fp16_to_f32(fp16_sc);
        const auto* q = reinterpret_cast<const int8_t*>(blk + sizeof(fp16_sc));
        float* y = dst + b * kPipeQ8BlockElems;
        for (size_t i = 0; i < kPipeQ8BlockElems; ++i) {
            y[i] = sc * static_cast<float>(q[i]);
        }
    }
}

inline float ds41_clamped_swiglu(float gate, float up, float limit = 10.0f) noexcept {
    const float g = (gate > limit) ? limit : gate;
    const float u = (up < -limit) ? -limit : (up > limit ? limit : up);
    return (g / (1.0f + std::exp(-g))) * u;
}

// ============================================================================
// Frozen v1 Contract: STRIXE2 Cold-Expert Header Extensions & FlatQuant Kronecker
// ============================================================================

inline constexpr char     kStrixeMagicV1[8]             = {'S', 'T', 'R', 'I', 'X', 'E', '1', '\0'};
inline constexpr char     kStrixeMagicV2[8]             = {'S', 'T', 'R', 'I', 'X', 'E', '2', '\0'};
inline constexpr size_t   kStrixeHeaderPageBytes        = 4096u;
inline constexpr uint64_t kStrixeFlagHasExpertIdMap     = 1ULL << 0; // uint32_t expert_ids[n_cold] at byte offset 64
inline constexpr uint64_t kStrixeFlagFlatQuantAbsorbed  = 1ULL << 1; // gate/up rows pre-rotated by (P_L (x) P_R)
inline constexpr uint64_t kStrixeFlagInlineEora16       = 1ULL << 2; // inline FP16 B_gate/B_up[/B_down] (r=16) at tail of slab
inline constexpr uint64_t kStrixeFlagHtq3Down           = 1ULL << 3; // down_exps is SoA HTQ3 (3.25 bpw) instead of HTQ2; skips B_down
inline constexpr uint64_t kStrixeFlagMiloQ4Eora16Gu     = 1ULL << 4; // inline SoA MiLo Q4_0 B_gate/B_up (r=16, 10 B/row, NO B_down)
inline constexpr uint64_t kStrixeKnownFlagsMask         =
    kStrixeFlagHasExpertIdMap | kStrixeFlagFlatQuantAbsorbed | kStrixeFlagInlineEora16 |
    kStrixeFlagHtq3Down | kStrixeFlagMiloQ4Eora16Gu;
inline constexpr uint32_t kStrixeMaxInlineExpertIds     =
    static_cast<uint32_t>((kStrixeHeaderPageBytes - sizeof(StrixExpertFileHeader)) / sizeof(uint32_t)); // 1008

inline constexpr size_t htq2_inline_eora_b_bytes(uint32_t dim, uint32_t inter_dim, uint32_t rank = 16u) noexcept {
    // [B_gate: inter_dim x rank FP16][B_up: inter_dim x rank FP16][B_down: dim x rank FP16]
    return (2u * static_cast<size_t>(inter_dim) + static_cast<size_t>(dim)) * static_cast<size_t>(rank) * sizeof(uint16_t);
}

inline constexpr size_t htq2_inline_eora_gu_fp16_bytes(uint32_t inter_dim, uint32_t rank = 16u) noexcept {
    // [B_gate: inter_dim x rank FP16][B_up: inter_dim x rank FP16] (when down skips EoRA)
    return 2u * static_cast<size_t>(inter_dim) * static_cast<size_t>(rank) * sizeof(uint16_t);
}

inline constexpr size_t htq2_milo_q4_eora_gu_bytes(uint32_t inter_dim, uint32_t rank = 16u) noexcept {
    // SoA MiLo Q4_0 per-row-16 symmetric int4 [-7..+7] (stored as nibble q+8 in [1..15]):
    //   [B_gate_q4: inter_dim x (rank/2) B][B_gate_sc: inter_dim x 2 B FP16]
    //   [B_up_q4:   inter_dim x (rank/2) B][B_up_sc:   inter_dim x 2 B FP16]
    return 2u * static_cast<size_t>(inter_dim) * (static_cast<size_t>(rank) / 2u + sizeof(uint16_t));
}

inline constexpr size_t strixe2_soa_base_stride_bytes(uint32_t dim, uint32_t inter_dim, bool htq3_down) noexcept {
    return 2u * htq2_soa_mat_bytes(inter_dim, dim)
         + (htq3_down ? htq3_soa_mat_bytes(dim, inter_dim) : htq2_soa_mat_bytes(dim, inter_dim));
}

inline constexpr size_t strixe2_soa_expert_stride_bytes(uint32_t dim,
                                                        uint32_t inter_dim,
                                                        bool htq3_down,
                                                        bool inline_eora16,
                                                        bool milo_q4_eora16_gu,
                                                        uint32_t rank = 16u) noexcept {
    const size_t base = strixe2_soa_base_stride_bytes(dim, inter_dim, htq3_down);
    if (milo_q4_eora16_gu) {
        return base + htq2_milo_q4_eora_gu_bytes(inter_dim, rank);
    }
    if (inline_eora16) {
        return base + (htq3_down ? htq2_inline_eora_gu_fp16_bytes(inter_dim, rank)
                                 : htq2_inline_eora_b_bytes(dim, inter_dim, rank));
    }
    return base;
}

inline constexpr size_t htq2_soa_eora_expert_stride_bytes(uint32_t dim, uint32_t inter_dim, uint32_t rank = 16u) noexcept {
    return htq2_soa_expert_stride_bytes(dim, inter_dim) + htq2_inline_eora_b_bytes(dim, inter_dim, rank);
}

// Symmetric per-row-16 MiLo Q4_0 encoder/decoder (q in [-7..+7] stored as nibble q + 8 in [1..15]).
inline void encode_milo_q4_row16(const float src[16], uint8_t out_q4[8], uint16_t& out_sc) noexcept {
    float amax = 0.0f;
    for (int i = 0; i < 16; ++i) {
        const float a = std::fabs(src[i]);
        if (a > amax) amax = a;
    }
    const float sc = amax / 7.0f;
    out_sc = f32_to_fp16(sc);
    const float sc_q = fp16_to_f32(out_sc);
    const float inv = (sc_q > 1e-12f) ? (1.0f / sc_q) : 0.0f;
    for (int i = 0; i < 8; ++i) {
        int q0 = static_cast<int>(std::lrintf(src[2 * i + 0] * inv));
        int q1 = static_cast<int>(std::lrintf(src[2 * i + 1] * inv));
        if (q0 < -7) q0 = -7; else if (q0 > 7) q0 = 7;
        if (q1 < -7) q1 = -7; else if (q1 > 7) q1 = 7;
        out_q4[i] = static_cast<uint8_t>(((q0 + 8) & 0xFu) | (((q1 + 8) & 0xFu) << 4u));
    }
}

inline float decode_milo_q4_dot16_f32(const uint8_t q4[8], uint16_t fp16_sc, const float z[16]) noexcept {
    const float sc = fp16_to_f32(fp16_sc);
    float acc = 0.0f;
    for (int i = 0; i < 8; ++i) {
        const uint8_t pk = q4[i];
        const float b0 = static_cast<float>(static_cast<int>(pk & 0xFu) - 8);
        const float b1 = static_cast<float>(static_cast<int>(pk >> 4u) - 8);
        acc = std::fma(b0, z[2 * i + 0], std::fma(b1, z[2 * i + 1], acc));
    }
    return sc * acc;
}

struct Strixe2HeaderInfo {
    StrixExpertFileHeader header{};
    uint64_t              cold_payload_offset = 0; // cold_data_offset if non-zero, else hot_data_offset (split cold-only file)
    bool                  is_v2_soa           = false;
    bool                  has_expert_id_map   = false;
    bool                  flatquant_absorbed  = false;
    bool                  inline_eora16       = false;
    bool                  htq3_down           = false;
    bool                  milo_q4_eora16_gu   = false;
    std::vector<uint32_t> cold_expert_ids; // length == header.n_cold_experts
};

inline bool parse_strixe2_header(const void* page_bytes,
                                 size_t page_len,
                                 Strixe2HeaderInfo& out,
                                 std::string* err = nullptr) {
    out = {};
    if (!page_bytes || page_len < sizeof(StrixExpertFileHeader)) {
        if (err) *err = "STRIXE header buffer shorter than 64 bytes";
        return false;
    }
    std::memcpy(&out.header, page_bytes, sizeof(StrixExpertFileHeader));

    const bool is_v1 = (std::memcmp(out.header.magic, kStrixeMagicV1, 8) == 0 && out.header.version == 1u);
    const bool is_v2 = (std::memcmp(out.header.magic, kStrixeMagicV2, 8) == 0 && out.header.version == 2u);
    if (!is_v1 && !is_v2) {
        if (err) *err = "Invalid STRIXE magic/version (expected STRIXE1 v1 or STRIXE2 v2)";
        return false;
    }
    if (out.header.dim == 0u || out.header.inter_dim == 0u ||
        (out.header.dim % 64u) != 0u || (out.header.inter_dim % 64u) != 0u) {
        if (err) *err = "STRIXE dim/inter_dim must be positive multiples of 64";
        return false;
    }
    if ((out.header.reserved & ~kStrixeKnownFlagsMask) != 0ULL) {
        if (err) *err = "STRIXE header contains unknown reserved feature flags";
        return false;
    }
    const bool flag_eora16 = (out.header.reserved & kStrixeFlagInlineEora16) != 0ULL;
    const bool flag_htq3d  = (out.header.reserved & kStrixeFlagHtq3Down) != 0ULL;
    const bool flag_milo   = (out.header.reserved & kStrixeFlagMiloQ4Eora16Gu) != 0ULL;
    if (!is_v2 && (flag_eora16 || flag_htq3d || flag_milo)) {
        if (err) *err = "STRIXE1 v1 does not support v2 EoRA/HTQ3-down/MiLo flags";
        return false;
    }
    if (flag_eora16 && flag_milo) {
        if (err) *err = "STRIXE2 cannot combine FP16 InlineEora16 and MiLo Q4 EoRA16 flags";
        return false;
    }
    const size_t min_stride = is_v2
        ? strixe2_soa_expert_stride_bytes(out.header.dim, out.header.inter_dim,
                                          flag_htq3d, flag_eora16, flag_milo, 16u)
        : htq2_expert_stride_bytes(out.header.dim, out.header.inter_dim);
    if (out.header.expert_stride_bytes < min_stride) {
        if (err) *err = "STRIXE expert_stride_bytes smaller than packed HTQ2/HTQ3(+EoRA16/MiLo) payload";
        return false;
    }

    out.cold_payload_offset = (out.header.cold_data_offset != 0ULL)
        ? out.header.cold_data_offset
        : out.header.hot_data_offset;
    out.is_v2_soa           = is_v2;
    out.has_expert_id_map   = (out.header.reserved & kStrixeFlagHasExpertIdMap) != 0ULL;
    out.flatquant_absorbed  = (out.header.reserved & kStrixeFlagFlatQuantAbsorbed) != 0ULL;
    out.inline_eora16       = is_v2 && flag_eora16;
    out.htq3_down           = is_v2 && flag_htq3d;
    out.milo_q4_eora16_gu   = is_v2 && flag_milo;

    const uint32_t n_cold = out.header.n_cold_experts;
    out.cold_expert_ids.resize(n_cold);
    if (out.has_expert_id_map) {
        if (n_cold > kStrixeMaxInlineExpertIds) {
            if (err) *err = "STRIXE2 inline expert_id_map exceeds 1008-entry 4 KiB header capacity";
            return false;
        }
        const size_t map_end = sizeof(StrixExpertFileHeader) + static_cast<size_t>(n_cold) * sizeof(uint32_t);
        if (page_len < map_end) {
            if (err) *err = "STRIXE2 header page truncated before end of inline expert_id_map";
            return false;
        }
        if (n_cold > 0u && out.cold_payload_offset < map_end) {
            if (err) *err = "STRIXE2 cold payload offset overlaps header/expert_id_map";
            return false;
        }
        const auto* raw_ids = reinterpret_cast<const uint8_t*>(page_bytes) + sizeof(StrixExpertFileHeader);
        for (uint32_t i = 0; i < n_cold; ++i) {
            uint32_t eid = 0u;
            std::memcpy(&eid, raw_ids + static_cast<size_t>(i) * sizeof(uint32_t), sizeof(uint32_t));
            if (out.header.n_total_experts > 0u && eid >= out.header.n_total_experts) {
                if (err) *err = "STRIXE2 inline expert_id out of range";
                return false;
            }
            out.cold_expert_ids[i] = eid;
        }
    } else {
        if (n_cold > 0u && out.cold_payload_offset < sizeof(StrixExpertFileHeader)) {
            if (err) *err = "STRIXE2 cold payload offset overlaps 64-byte header";
            return false;
        }
        for (uint32_t i = 0; i < n_cold; ++i) {
            out.cold_expert_ids[i] = out.header.n_hot_experts + i;
        }
    }
    return true;
}

inline bool write_strixe2_header_page(const StrixExpertFileHeader& hdr,
                                      const uint32_t* cold_expert_ids,
                                      uint32_t cold_expert_id_count,
                                      uint8_t out_page[kStrixeHeaderPageBytes],
                                      std::string* err = nullptr) {
    if (!out_page) {
        if (err) *err = "Null output header page";
        return false;
    }
    StrixExpertFileHeader copy = hdr;
    if (cold_expert_ids && cold_expert_id_count > 0u) {
        if (cold_expert_id_count > kStrixeMaxInlineExpertIds) {
            if (err) *err = "cold_expert_id_count exceeds 1008 inline header entries";
            return false;
        }
        if (copy.n_cold_experts != cold_expert_id_count) {
            if (err) *err = "cold_expert_id_count must equal header.n_cold_experts";
            return false;
        }
        copy.reserved |= kStrixeFlagHasExpertIdMap;
    }
    std::memset(out_page, 0, kStrixeHeaderPageBytes);
    std::memcpy(out_page, &copy, sizeof(StrixExpertFileHeader));
    if (cold_expert_ids && cold_expert_id_count > 0u) {
        std::memcpy(out_page + sizeof(StrixExpertFileHeader),
                    cold_expert_ids,
                    static_cast<size_t>(cold_expert_id_count) * sizeof(uint32_t));
    }
    return true;
}

// FlatQuant Kronecker Online Rotation (P_L (x) P_R):
//   x in R^{m*n} -> reshape row-major to X in R^{m x n}
//   forward: Y = P_L * X * P_R^T, flattened row-major
//   inverse: Y = P_L^T * X * P_R, flattened row-major
inline constexpr uint32_t kFlatQuantKroneckerMaxDim = 8192u;
inline constexpr const char* kFlatQuantKroneckerTransformName = "orthogonal-kronecker-pl-pr";

struct FlatQuantKroneckerConfig {
    uint32_t    version   = 1u;
    uint32_t    kron_m    = 0u;
    uint32_t    kron_n    = 0u;
    std::string transform;
    bool        active    = false;

    uint32_t dim() const noexcept { return kron_m * kron_n; }
    bool valid() const noexcept {
        return active && version == 1u && kron_m > 0u && kron_n > 0u &&
               (static_cast<uint64_t>(kron_m) * static_cast<uint64_t>(kron_n) <= kFlatQuantKroneckerMaxDim);
    }
};

// Push-constant layout matching shaders/flatquant_kronecker.comp exactly.
struct PcFlatQuantKronecker {
    uint64_t x_addr;   // [batch, kron_m * kron_n] F32
    uint64_t pl_addr;  // [kron_m, kron_m] F32 row-major
    uint64_t pr_addr;  // [kron_n, kron_n] F32 row-major
    uint64_t y_addr;   // [batch, kron_m * kron_n] F32 (may alias x_addr)
    uint32_t batch;
    uint32_t kron_m;
    uint32_t kron_n;
    uint32_t mode;     // 0 = forward (P_L X P_R^T), 1 = inverse (P_L^T X P_R)
};
static_assert(sizeof(PcFlatQuantKronecker) == 48, "PcFlatQuantKronecker must match GLSL std430 layout (48 B)");

// Parse frozen v1 `flatquant.kronecker.*` metadata from any GgufArchive-compatible reader.
template <typename ArchiveT>
inline bool parse_flatquant_kronecker_metadata(const ArchiveT& archive,
                                               uint32_t expected_hidden_size,
                                               FlatQuantKroneckerConfig& out,
                                               std::string* err = nullptr) {
    out = {};
    if (!archive.has_kv("flatquant.kronecker.kron_m") || !archive.has_kv("flatquant.kronecker.kron_n")) {
        return false; // Absent is normal (no FlatQuant metadata attached)
    }
    const uint32_t ver = archive.get_u32("flatquant.kronecker.version", 1u);
    const uint32_t m   = archive.get_u32("flatquant.kronecker.kron_m", 0u);
    const uint32_t n   = archive.get_u32("flatquant.kronecker.kron_n", 0u);
    const std::string tr = archive.get_str("flatquant.kronecker.transform", kFlatQuantKroneckerTransformName);

    if (ver != 1u) {
        if (err) *err = "Unsupported flatquant.kronecker.version (expected 1)";
        return false;
    }
    if (tr != kFlatQuantKroneckerTransformName) {
        if (err) *err = "Unsupported flatquant.kronecker.transform: " + tr;
        return false;
    }
    const uint64_t prod = static_cast<uint64_t>(m) * static_cast<uint64_t>(n);
    if (m == 0u || n == 0u || prod > kFlatQuantKroneckerMaxDim ||
        (expected_hidden_size > 0u && prod != static_cast<uint64_t>(expected_hidden_size))) {
        if (err) *err = "Invalid flatquant.kronecker dimensions (m*n must equal hidden_size <= 8192)";
        return false;
    }

    out.version   = ver;
    out.kron_m    = m;
    out.kron_n    = n;
    out.transform = tr;
    out.active    = true;
    return true;
}

// Reference CPU Kronecker rotation matching shaders/flatquant_kronecker.comp.
// Supports in-place operation (y == x).
inline void flatquant_kronecker_apply_cpu(const float* x,
                                          const float* p_l,
                                          const float* p_r,
                                          uint32_t m,
                                          uint32_t n,
                                          float* y,
                                          bool inverse = false) {
    if (!x || !p_l || !p_r || !y || m == 0u || n == 0u) return;
    const size_t dim = static_cast<size_t>(m) * static_cast<size_t>(n);
    std::vector<float> tmp(dim, 0.0f);

    // Stage 1: T[i, k] = sum_{j=0..n-1} X[i, j] * (inverse ? P_R[j, k] : P_R[k, j])
    for (uint32_t i = 0u; i < m; ++i) {
        const float* x_row = x + static_cast<size_t>(i) * n;
        for (uint32_t k = 0u; k < n; ++k) {
            float acc = 0.0f;
            if (!inverse) {
                const float* pr_row = p_r + static_cast<size_t>(k) * n;
                for (uint32_t j = 0u; j < n; ++j) {
                    acc = std::fma(x_row[j], pr_row[j], acc);
                }
            } else {
                for (uint32_t j = 0u; j < n; ++j) {
                    acc = std::fma(x_row[j], p_r[static_cast<size_t>(j) * n + k], acc);
                }
            }
            tmp[static_cast<size_t>(i) * n + k] = acc;
        }
    }

    // Stage 2: Y[r, k] = sum_{i=0..m-1} (inverse ? P_L[i, r] : P_L[r, i]) * T[i, k]
    for (uint32_t r = 0u; r < m; ++r) {
        float* y_row = y + static_cast<size_t>(r) * n;
        for (uint32_t k = 0u; k < n; ++k) {
            float acc = 0.0f;
            if (!inverse) {
                const float* pl_row = p_l + static_cast<size_t>(r) * m;
                for (uint32_t i = 0u; i < m; ++i) {
                    acc = std::fma(pl_row[i], tmp[static_cast<size_t>(i) * n + k], acc);
                }
            } else {
                for (uint32_t i = 0u; i < m; ++i) {
                    acc = std::fma(p_l[static_cast<size_t>(i) * m + r], tmp[static_cast<size_t>(i) * n + k], acc);
                }
            }
            y_row[k] = acc;
        }
    }
}

// Absorb orthogonal (P_L (x) P_R) into every row of W [out_rows, m*n] so W_rot * (P x) == W * x.
inline void flatquant_kronecker_absorb_weight_cpu(const float* w_in,
                                                  const float* p_l,
                                                  const float* p_r,
                                                  uint32_t out_rows,
                                                  uint32_t m,
                                                  uint32_t n,
                                                  float* w_out) {
    if (!w_in || !p_l || !p_r || !w_out || out_rows == 0u || m == 0u || n == 0u) return;
    const size_t dim = static_cast<size_t>(m) * static_cast<size_t>(n);
    for (uint32_t row = 0u; row < out_rows; ++row) {
        flatquant_kronecker_apply_cpu(w_in + static_cast<size_t>(row) * dim,
                                      p_l, p_r, m, n,
                                      w_out + static_cast<size_t>(row) * dim,
                                      /*inverse=*/false);
    }
}

// ============================================================================
// Shared Vulkan Push-Constant Layouts for STRIXE2 SoA HTQ2 Shaders
// ============================================================================
struct PcHtq2Swiglu {
    uint64_t w_experts_addr;
    uint64_t x_rot_addr;
    uint64_t groups_addr;
    uint64_t out_addr;
    uint64_t expert_stride;
    uint32_t K;
    uint32_t N;
    uint32_t num_groups;
    uint32_t q8_sc_offset_bytes;
    float    swiglu_limit;
    uint32_t _pad1;
};
static_assert(sizeof(PcHtq2Swiglu) == 64, "PcHtq2Swiglu must match GLSL std430 layout (64 B)");

struct PcHtq2Down {
    uint64_t w_experts_addr;
    uint64_t mid_rot_addr;
    uint64_t groups_addr;
    uint64_t out_partial_addr;
    uint64_t expert_stride;
    uint32_t K;
    uint32_t N;
    uint32_t num_groups;
    uint32_t q8_sc_offset_bytes;
};
static_assert(sizeof(PcHtq2Down) == 56, "PcHtq2Down must match GLSL std430 layout (56 B)");

struct PcHtq2Combine {
    uint64_t partial_addr;
    uint64_t out_addr;
    uint32_t K;
    uint32_t B;
    uint32_t topk;
    uint32_t flags; // bit 0: accumulate (+=) into out_addr instead of overwrite
};
static_assert(sizeof(PcHtq2Combine) == 32, "PcHtq2Combine must match GLSL std430 layout (32 B)");

// Push-constant layout matching shaders/htq2_eora_moe.comp exactly (72 B).
struct PcHtq2EoraMoe {
    uint64_t a_or_w_addr;
    uint64_t x_addr;
    uint64_t groups_addr;
    uint64_t out_addr;
    uint64_t eora_z_addr;
    uint64_t expert_stride;
    uint32_t K;
    uint32_t N;
    uint32_t num_groups;
    uint32_t q8_sc_offset_bytes;
    float    swiglu_limit;
    uint32_t eora_b_offset;
};
static_assert(sizeof(PcHtq2EoraMoe) == 72, "PcHtq2EoraMoe must match GLSL std430 layout (72 B)");

// Shared-A EoRA-Eig sidecar binary ("SEOA" v1):
//   Header (32 B): magic[4]="SEOA", version=1, n_layers, dim, inter_dim, rank(16), reserved[2]
//   Payload: float a_in[n_layers * rank * dim] followed by float a_down[n_layers * rank * inter_dim].
inline constexpr char kEoraSharedAMagic[4] = {'S', 'E', 'O', 'A'};

#pragma pack(push, 1)
struct EoraSharedAHeader {
    char     magic[4];
    uint32_t version;
    uint32_t n_layers;
    uint32_t dim;
    uint32_t inter_dim;
    uint32_t rank;
    uint64_t reserved;
};
#pragma pack(pop)
static_assert(sizeof(EoraSharedAHeader) == 32, "EoraSharedAHeader must be 32 bytes");

struct EoraSharedAFactors {
    uint32_t           n_layers  = 0u;
    uint32_t           dim       = 0u;
    uint32_t           inter_dim = 0u;
    uint32_t           rank      = 0u;
    std::vector<float> a_in;   // [n_layers, rank, dim]
    std::vector<float> a_down; // [n_layers, rank, inter_dim]

    bool valid() const noexcept {
        return n_layers > 0u && dim > 0u && inter_dim > 0u && rank == 16u &&
               a_in.size() == static_cast<size_t>(n_layers) * rank * dim &&
               a_down.size() == static_cast<size_t>(n_layers) * rank * inter_dim;
    }

    const float* layer_a_in(uint32_t l) const noexcept {
        return (l < n_layers) ? (a_in.data() + static_cast<size_t>(l) * rank * dim) : nullptr;
    }
    const float* layer_a_down(uint32_t l) const noexcept {
        return (l < n_layers) ? (a_down.data() + static_cast<size_t>(l) * rank * inter_dim) : nullptr;
    }
};

inline bool save_eora_shared_a(const std::string& path,
                               const EoraSharedAFactors& fac,
                               std::string* err = nullptr) {
    if (!fac.valid()) {
        if (err) *err = "Invalid EoraSharedAFactors";
        return false;
    }
    EoraSharedAHeader h{};
    std::memcpy(h.magic, kEoraSharedAMagic, 4);
    h.version = 1u;
    h.n_layers = fac.n_layers;
    h.dim = fac.dim;
    h.inter_dim = fac.inter_dim;
    h.rank = fac.rank;
    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    if (!ofs) {
        if (err) *err = "Failed to open EoRA Shared-A output: " + path;
        return false;
    }
    ofs.write(reinterpret_cast<const char*>(&h), sizeof(h));
    ofs.write(reinterpret_cast<const char*>(fac.a_in.data()), static_cast<std::streamsize>(fac.a_in.size() * sizeof(float)));
    ofs.write(reinterpret_cast<const char*>(fac.a_down.data()), static_cast<std::streamsize>(fac.a_down.size() * sizeof(float)));
    if (!ofs) {
        if (err) *err = "Write failed for EoRA Shared-A: " + path;
        return false;
    }
    return true;
}

inline bool load_eora_shared_a(const std::string& path,
                               uint32_t expected_layers,
                               uint32_t expected_dim,
                               uint32_t expected_inter_dim,
                               EoraSharedAFactors& out,
                               std::string* err = nullptr) {
    out = {};
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) {
        if (err) *err = "Failed to open EoRA Shared-A file: " + path;
        return false;
    }
    const std::streamoff file_sz_off = ifs.tellg();
    if (file_sz_off < static_cast<std::streamoff>(sizeof(EoraSharedAHeader))) {
        if (err) *err = "Truncated EoRA Shared-A header in: " + path;
        return false;
    }
    const uint64_t file_sz = static_cast<uint64_t>(file_sz_off);
    ifs.seekg(0, std::ios::beg);
    EoraSharedAHeader h{};
    ifs.read(reinterpret_cast<char*>(&h), sizeof(h));
    if (!ifs || std::memcmp(h.magic, kEoraSharedAMagic, 4) != 0 || h.version != 1u || h.rank != 16u) {
        if (err) *err = "Invalid EoRA Shared-A header/version/rank in: " + path;
        return false;
    }
    if (h.n_layers < 1u || h.n_layers > 1024u ||
        h.dim < 64u || h.dim > 65536u || (h.dim % 64u) != 0u ||
        h.inter_dim < 64u || h.inter_dim > 65536u || (h.inter_dim % 64u) != 0u) {
        if (err) *err = "Out-of-bounds or unaligned EoRA Shared-A dimensions in: " + path;
        return false;
    }
    if ((expected_layers > 0u && h.n_layers != expected_layers) ||
        (expected_dim > 0u && h.dim != expected_dim) ||
        (expected_inter_dim > 0u && h.inter_dim != expected_inter_dim)) {
        if (err) *err = "EoRA Shared-A dimensions mismatch model in: " + path;
        return false;
    }
    const uint64_t n_in_u64   = static_cast<uint64_t>(h.n_layers) * static_cast<uint64_t>(h.rank) * static_cast<uint64_t>(h.dim);
    const uint64_t n_down_u64 = static_cast<uint64_t>(h.n_layers) * static_cast<uint64_t>(h.rank) * static_cast<uint64_t>(h.inter_dim);
    const uint64_t expected_file_sz = static_cast<uint64_t>(sizeof(EoraSharedAHeader)) + (n_in_u64 + n_down_u64) * sizeof(float);
    if (file_sz != expected_file_sz) {
        if (err) *err = "EoRA Shared-A exact file size mismatch in: " + path;
        return false;
    }
    const size_t n_in   = static_cast<size_t>(n_in_u64);
    const size_t n_down = static_cast<size_t>(n_down_u64);
    out.n_layers  = h.n_layers;
    out.dim       = h.dim;
    out.inter_dim = h.inter_dim;
    out.rank      = h.rank;
    out.a_in.resize(n_in);
    out.a_down.resize(n_down);
    ifs.read(reinterpret_cast<char*>(out.a_in.data()), static_cast<std::streamsize>(n_in * sizeof(float)));
    ifs.read(reinterpret_cast<char*>(out.a_down.data()), static_cast<std::streamsize>(n_down * sizeof(float)));
    if (!ifs) {
        out = {};
        if (err) *err = "Truncated EoRA Shared-A payload in: " + path;
        return false;
    }
    for (float v : out.a_in)   { if (!std::isfinite(v)) { out = {}; if (err) *err = "Non-finite A_in"; return false; } }
    for (float v : out.a_down) { if (!std::isfinite(v)) { out = {}; if (err) *err = "Non-finite A_down"; return false; } }
    return true;
}

// Unified CPU reference forward for STRIXE2 v2 SoA experts:
//   - HTQ2 gate/up + (HTQ3-down if htq3_down else HTQ2-down)
//   - Optional EoRA-Eig Shared-A r=16:
//       * milo_q4_eora16_gu: SoA MiLo Q4_0 B_gate/B_up (10 B/row, skips down EoRA!)
//       * inline_eora16:     FP16 B_gate/B_up (+ B_down iff !htq3_down)
inline void strixe2_soa_m1b_expert_forward_cpu(const uint8_t* expert_blob,
                                               uint32_t dim,
                                               uint32_t inter_dim,
                                               bool htq3_down,
                                               bool inline_eora16,
                                               bool milo_q4_eora16_gu,
                                               const float* x_orig,
                                               const float* x_wht_rot,
                                               const float* a_in,
                                               const float* a_down,
                                               float weight,
                                               float swiglu_limit,
                                               float* y_accum,
                                               std::vector<float>& mid_scratch) {
    if (!expert_blob || !x_wht_rot || !y_accum || dim == 0u || inter_dim == 0u ||
        (dim % 64u) != 0u || (inter_dim % 64u) != 0u || weight == 0.0f) {
        return;
    }
    const size_t gate_q2_bytes  = htq2_soa_q2_bytes(inter_dim, dim);
    const size_t gate_sc_bytes  = htq2_soa_scale_bytes(inter_dim, dim);
    const size_t gate_mat_bytes = gate_q2_bytes + gate_sc_bytes;
    const size_t down_off       = 2u * gate_mat_bytes;
    const size_t down_q_bytes   = htq3_down ? htq3_soa_q3_bytes(dim, inter_dim) : htq2_soa_q2_bytes(dim, inter_dim);
    const size_t eora_b_off     = strixe2_soa_base_stride_bytes(dim, inter_dim, htq3_down);

    const uint8_t*  wg_q2 = expert_blob;
    const uint16_t* wg_sc = reinterpret_cast<const uint16_t*>(expert_blob + gate_q2_bytes);
    const uint8_t*  wu_q2 = expert_blob + gate_mat_bytes;
    const uint16_t* wu_sc = reinterpret_cast<const uint16_t*>(expert_blob + gate_mat_bytes + gate_q2_bytes);
    const uint8_t*  wd_q  = expert_blob + down_off;
    const uint16_t* wd_sc = reinterpret_cast<const uint16_t*>(expert_blob + down_off + down_q_bytes);

    const bool has_gu_eora   = (inline_eora16 || milo_q4_eora16_gu) && (x_orig != nullptr && a_in != nullptr);
    const bool has_down_eora = inline_eora16 && !htq3_down && !milo_q4_eora16_gu && (a_down != nullptr);
    float z_in[16]{};
    if (has_gu_eora) {
        for (uint32_t r = 0u; r < 16u; ++r) {
            const float* ar = a_in + static_cast<size_t>(r) * dim;
            float acc = 0.0f;
            for (uint32_t j = 0u; j < dim; ++j) acc = std::fma(ar[j], x_orig[j], acc);
            z_in[r] = acc;
        }
    }

    const uint8_t*  bg_q4   = expert_blob + eora_b_off;
    const uint16_t* bg_q4sc = reinterpret_cast<const uint16_t*>(bg_q4 + static_cast<size_t>(inter_dim) * 8u);
    const uint8_t*  bu_q4   = reinterpret_cast<const uint8_t*>(bg_q4sc + inter_dim);
    const uint16_t* bu_q4sc = reinterpret_cast<const uint16_t*>(bu_q4 + static_cast<size_t>(inter_dim) * 8u);

    const uint16_t* bg_fp16 = reinterpret_cast<const uint16_t*>(expert_blob + eora_b_off);
    const uint16_t* bu_fp16 = bg_fp16 + static_cast<size_t>(inter_dim) * 16u;
    const uint16_t* bd_fp16 = bu_fp16 + static_cast<size_t>(inter_dim) * 16u;

    const size_t k_q2_stride = static_cast<size_t>(dim) / 4u;
    const size_t k_sc_stride = static_cast<size_t>(dim) / 64u;
    const size_t n_q_stride  = htq3_down ? (static_cast<size_t>(inter_dim) / 64u * 24u) : (static_cast<size_t>(inter_dim) / 4u);
    const size_t n_sc_stride = static_cast<size_t>(inter_dim) / 64u;

    mid_scratch.resize(static_cast<size_t>(inter_dim) * 2u);
    float* mid = mid_scratch.data();
    float* mid_rot = mid + inter_dim;

    for (uint32_t r = 0u; r < inter_dim; ++r) {
        float g = decode_htq2_soa_dot_f32(
            wg_q2 + static_cast<size_t>(r) * k_q2_stride,
            wg_sc + static_cast<size_t>(r) * k_sc_stride,
            x_wht_rot, dim);
        float u = decode_htq2_soa_dot_f32(
            wu_q2 + static_cast<size_t>(r) * k_q2_stride,
            wu_sc + static_cast<size_t>(r) * k_sc_stride,
            x_wht_rot, dim);
        if (has_gu_eora) {
            if (milo_q4_eora16_gu) {
                g += decode_milo_q4_dot16_f32(bg_q4 + static_cast<size_t>(r) * 8u, bg_q4sc[r], z_in);
                u += decode_milo_q4_dot16_f32(bu_q4 + static_cast<size_t>(r) * 8u, bu_q4sc[r], z_in);
            } else {
                const uint16_t* bgr = bg_fp16 + static_cast<size_t>(r) * 16u;
                const uint16_t* bur = bu_fp16 + static_cast<size_t>(r) * 16u;
                float dg = 0.0f, du = 0.0f;
                for (uint32_t j = 0u; j < 16u; ++j) {
                    dg = std::fma(fp16_to_f32(bgr[j]), z_in[j], dg);
                    du = std::fma(fp16_to_f32(bur[j]), z_in[j], du);
                }
                g += dg;
                u += du;
            }
        }
        mid[r] = ds41_clamped_swiglu(g, u, swiglu_limit);
    }

    float z_mid[16]{};
    if (has_down_eora) {
        for (uint32_t r = 0u; r < 16u; ++r) {
            const float* ar = a_down + static_cast<size_t>(r) * inter_dim;
            float acc = 0.0f;
            for (uint32_t j = 0u; j < inter_dim; ++j) acc = std::fma(ar[j], mid[j], acc);
            z_mid[r] = acc;
        }
    }

    wht64_vector(mid, mid_rot, inter_dim);

    for (uint32_t k = 0u; k < dim; ++k) {
        float d = htq3_down
            ? decode_htq3_soa_dot_f32(wd_q + static_cast<size_t>(k) * n_q_stride,
                                      wd_sc + static_cast<size_t>(k) * n_sc_stride,
                                      mid_rot, inter_dim)
            : decode_htq2_soa_dot_f32(wd_q + static_cast<size_t>(k) * n_q_stride,
                                      wd_sc + static_cast<size_t>(k) * n_sc_stride,
                                      mid_rot, inter_dim);
        if (has_down_eora) {
            const uint16_t* bdr = bd_fp16 + static_cast<size_t>(k) * 16u;
            float dd = 0.0f;
            for (uint32_t j = 0u; j < 16u; ++j) dd = std::fma(fp16_to_f32(bdr[j]), z_mid[j], dd);
            d += dd;
        }
        y_accum[k] += weight * d;
    }
}

// CPU reference forward for STRIXE2 SoA HTQ2 + optional Inline EoRA-Eig Shared-A r=16.
// x_orig [dim] is the unrotated input (for A_in @ x_orig); x_wht_rot [dim] is WHT64(x_orig).
inline void htq2_soa_eora16_expert_forward_cpu(const uint8_t* expert_blob,
                                               uint32_t dim,
                                               uint32_t inter_dim,
                                               const float* x_orig,
                                               const float* x_wht_rot,
                                               const float* a_in,
                                               const float* a_down,
                                               float weight,
                                               float swiglu_limit,
                                               float* y_accum,
                                               std::vector<float>& mid_scratch) {
    if (!expert_blob || !x_wht_rot || !y_accum || dim == 0u || inter_dim == 0u ||
        (dim % 64u) != 0u || (inter_dim % 64u) != 0u || weight == 0.0f) {
        return;
    }
    const size_t gate_q2_bytes = htq2_soa_q2_bytes(inter_dim, dim);
    const size_t gate_sc_bytes = htq2_soa_scale_bytes(inter_dim, dim);
    const size_t gate_mat_bytes = gate_q2_bytes + gate_sc_bytes;
    const size_t down_off = 2u * gate_mat_bytes;
    const size_t down_q2_bytes = htq2_soa_q2_bytes(dim, inter_dim);
    const size_t eora_b_off = htq2_soa_expert_stride_bytes(dim, inter_dim);

    const uint8_t*  wg_q2 = expert_blob;
    const uint16_t* wg_sc = reinterpret_cast<const uint16_t*>(expert_blob + gate_q2_bytes);
    const uint8_t*  wu_q2 = expert_blob + gate_mat_bytes;
    const uint16_t* wu_sc = reinterpret_cast<const uint16_t*>(expert_blob + gate_mat_bytes + gate_q2_bytes);
    const uint8_t*  wd_q2 = expert_blob + down_off;
    const uint16_t* wd_sc = reinterpret_cast<const uint16_t*>(expert_blob + down_off + down_q2_bytes);

    const bool has_eora = (x_orig != nullptr && a_in != nullptr && a_down != nullptr);
    float z_in[16]{};
    if (has_eora) {
        for (uint32_t r = 0u; r < 16u; ++r) {
            const float* ar = a_in + static_cast<size_t>(r) * dim;
            float acc = 0.0f;
            for (uint32_t j = 0u; j < dim; ++j) acc = std::fma(ar[j], x_orig[j], acc);
            z_in[r] = acc;
        }
    }
    const uint16_t* bg_fp16 = reinterpret_cast<const uint16_t*>(expert_blob + eora_b_off);
    const uint16_t* bu_fp16 = bg_fp16 + static_cast<size_t>(inter_dim) * 16u;
    const uint16_t* bd_fp16 = bu_fp16 + static_cast<size_t>(inter_dim) * 16u;

    const size_t k_q2_stride = static_cast<size_t>(dim) / 4u;
    const size_t k_sc_stride = static_cast<size_t>(dim) / 64u;
    const size_t n_q2_stride = static_cast<size_t>(inter_dim) / 4u;
    const size_t n_sc_stride = static_cast<size_t>(inter_dim) / 64u;

    mid_scratch.resize(static_cast<size_t>(inter_dim) * 2u);
    float* mid = mid_scratch.data();
    float* mid_rot = mid + inter_dim;

    for (uint32_t r = 0u; r < inter_dim; ++r) {
        float g = decode_htq2_soa_dot_f32(
            wg_q2 + static_cast<size_t>(r) * k_q2_stride,
            wg_sc + static_cast<size_t>(r) * k_sc_stride,
            x_wht_rot, dim);
        float u = decode_htq2_soa_dot_f32(
            wu_q2 + static_cast<size_t>(r) * k_q2_stride,
            wu_sc + static_cast<size_t>(r) * k_sc_stride,
            x_wht_rot, dim);
        if (has_eora) {
            const uint16_t* bgr = bg_fp16 + static_cast<size_t>(r) * 16u;
            const uint16_t* bur = bu_fp16 + static_cast<size_t>(r) * 16u;
            float dg = 0.0f, du = 0.0f;
            for (uint32_t j = 0u; j < 16u; ++j) {
                dg = std::fma(fp16_to_f32(bgr[j]), z_in[j], dg);
                du = std::fma(fp16_to_f32(bur[j]), z_in[j], du);
            }
            g += dg;
            u += du;
        }
        mid[r] = ds41_clamped_swiglu(g, u, swiglu_limit);
    }

    float z_mid[16]{};
    if (has_eora) {
        for (uint32_t r = 0u; r < 16u; ++r) {
            const float* ar = a_down + static_cast<size_t>(r) * inter_dim;
            float acc = 0.0f;
            for (uint32_t j = 0u; j < inter_dim; ++j) acc = std::fma(ar[j], mid[j], acc);
            z_mid[r] = acc;
        }
    }

    wht64_vector(mid, mid_rot, inter_dim);

    for (uint32_t k = 0u; k < dim; ++k) {
        float d = decode_htq2_soa_dot_f32(
            wd_q2 + static_cast<size_t>(k) * n_q2_stride,
            wd_sc + static_cast<size_t>(k) * n_sc_stride,
            mid_rot, inter_dim);
        if (has_eora) {
            const uint16_t* bdr = bd_fp16 + static_cast<size_t>(k) * 16u;
            float dd = 0.0f;
            for (uint32_t j = 0u; j < 16u; ++j) dd = std::fma(fp16_to_f32(bdr[j]), z_mid[j], dd);
            d += dd;
        }
        y_accum[k] += weight * d;
    }
}

// CPU Reference / Fallback Single-Expert STRIXE2 SoA HTQ2 Forward:
//   x_wht_rot [dim] MUST already be rotated by WHT-64 (and FlatQuant Kronecker BEFORE WHT-64
//   if and only if this layer's STRIXE2 header has kStrixeFlagFlatQuantAbsorbed!).
//   Accumulates weight * down(WHT64(swiglu(gate(x_wht_rot), up(x_wht_rot)))) into y_accum [dim].
inline void htq2_soa_expert_forward_cpu(const uint8_t* expert_blob,
                                        uint32_t dim,
                                        uint32_t inter_dim,
                                        const float* x_wht_rot,
                                        float weight,
                                        float swiglu_limit,
                                        float* y_accum,
                                        std::vector<float>& mid_scratch) {
    if (!expert_blob || !x_wht_rot || !y_accum || dim == 0u || inter_dim == 0u ||
        (dim % 64u) != 0u || (inter_dim % 64u) != 0u || weight == 0.0f) {
        return;
    }
    const size_t gate_q2_bytes = htq2_soa_q2_bytes(inter_dim, dim);
    const size_t gate_sc_bytes = htq2_soa_scale_bytes(inter_dim, dim);
    const size_t gate_mat_bytes = gate_q2_bytes + gate_sc_bytes;
    const size_t down_off = 2u * gate_mat_bytes;
    const size_t down_q2_bytes = htq2_soa_q2_bytes(dim, inter_dim);

    const uint8_t*  wg_q2 = expert_blob;
    const uint16_t* wg_sc = reinterpret_cast<const uint16_t*>(expert_blob + gate_q2_bytes);
    const uint8_t*  wu_q2 = expert_blob + gate_mat_bytes;
    const uint16_t* wu_sc = reinterpret_cast<const uint16_t*>(expert_blob + gate_mat_bytes + gate_q2_bytes);
    const uint8_t*  wd_q2 = expert_blob + down_off;
    const uint16_t* wd_sc = reinterpret_cast<const uint16_t*>(expert_blob + down_off + down_q2_bytes);

    const size_t k_q2_stride = static_cast<size_t>(dim) / 4u;
    const size_t k_sc_stride = static_cast<size_t>(dim) / 64u;
    const size_t n_q2_stride = static_cast<size_t>(inter_dim) / 4u;
    const size_t n_sc_stride = static_cast<size_t>(inter_dim) / 64u;

    mid_scratch.resize(static_cast<size_t>(inter_dim) * 2u);
    float* mid = mid_scratch.data();
    float* mid_rot = mid + inter_dim;

    for (uint32_t r = 0u; r < inter_dim; ++r) {
        const float g = decode_htq2_soa_dot_f32(
            wg_q2 + static_cast<size_t>(r) * k_q2_stride,
            wg_sc + static_cast<size_t>(r) * k_sc_stride,
            x_wht_rot, dim);
        const float u = decode_htq2_soa_dot_f32(
            wu_q2 + static_cast<size_t>(r) * k_q2_stride,
            wu_sc + static_cast<size_t>(r) * k_sc_stride,
            x_wht_rot, dim);
        mid[r] = ds41_clamped_swiglu(g, u, swiglu_limit);
    }

    wht64_vector(mid, mid_rot, inter_dim);

    for (uint32_t k = 0u; k < dim; ++k) {
        const float d = decode_htq2_soa_dot_f32(
            wd_q2 + static_cast<size_t>(k) * n_q2_stride,
            wd_sc + static_cast<size_t>(k) * n_sc_stride,
            mid_rot, inter_dim);
        y_accum[k] += weight * d;
    }
}

// ============================================================================
// FlatQuant Kronecker Factor Loader (Safetensors + GGUF Fallback)
// Supports frozen v1_304 per-layer keys (`blk.<L>.flatquant_ffn_pl.weight` /
// `blk.<L>.flatquant_ffn_pr.weight`, `blk.<L>.flatquant.pl.weight` / `pr.weight`)
// as well as global `flatquant.pl.weight` / `flatquant.pr.weight` factors.
// ============================================================================
struct FlatQuantLayerFactors {
    uint32_t           kron_m = 0u;
    uint32_t           kron_n = 0u;
    std::vector<float> p_l; // [kron_m * kron_m] F32 row-major
    std::vector<float> p_r; // [kron_n * kron_n] F32 row-major

    bool valid() const noexcept {
        return kron_m > 0u && kron_n > 0u &&
               (static_cast<uint64_t>(kron_m) * static_cast<uint64_t>(kron_n) <= kFlatQuantKroneckerMaxDim) &&
               p_l.size() == static_cast<size_t>(kron_m) * kron_m &&
               p_r.size() == static_cast<size_t>(kron_n) * kron_n;
    }
};

struct FlatQuantFactorSet {
    FlatQuantLayerFactors              global;
    std::vector<FlatQuantLayerFactors> layers; // indexed by layer_id

    const FlatQuantLayerFactors* for_layer(uint32_t layer_id) const noexcept {
        if (layer_id < layers.size() && layers[layer_id].valid()) {
            return &layers[layer_id];
        }
        return global.valid() ? &global : nullptr;
    }

    bool empty() const noexcept {
        if (global.valid()) return false;
        for (const auto& lf : layers) {
            if (lf.valid()) return false;
        }
        return true;
    }
};

namespace detail {

inline float bf16_to_f32_flatquant(uint16_t b) noexcept {
    const uint32_t bits = static_cast<uint32_t>(b) << 16;
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(float));
    return out;
}

inline void skip_json_ws(const std::string& s, size_t& pos) noexcept {
    while (pos < s.size() && (s[pos] == ' ' || s[pos] == '\t' || s[pos] == '\r' || s[pos] == '\n')) {
        ++pos;
    }
}

inline bool parse_json_string(const std::string& s, size_t& pos, std::string& out) {
    skip_json_ws(s, pos);
    if (pos >= s.size() || s[pos] != '"') return false;
    ++pos;
    out.clear();
    while (pos < s.size()) {
        const char ch = s[pos++];
        if (ch == '"') return true;
        if (ch == '\\') {
            if (pos >= s.size()) return false;
            const char esc = s[pos++];
            switch (esc) {
                case '"':  out.push_back('"'); break;
                case '\\': out.push_back('\\'); break;
                case '/':  out.push_back('/'); break;
                case 'b':  out.push_back('\b'); break;
                case 'f':  out.push_back('\f'); break;
                case 'n':  out.push_back('\n'); break;
                case 'r':  out.push_back('\r'); break;
                case 't':  out.push_back('\t'); break;
                case 'u':
                    if (pos + 4u > s.size()) return false;
                    pos += 4u;
                    out.push_back('?');
                    break;
                default:
                    return false;
            }
        } else {
            out.push_back(ch);
        }
    }
    return false;
}

inline bool parse_json_u64(const std::string& s, size_t& pos, uint64_t& out) {
    skip_json_ws(s, pos);
    if (pos >= s.size() || s[pos] < '0' || s[pos] > '9') return false;
    uint64_t v = 0u;
    while (pos < s.size() && s[pos] >= '0' && s[pos] <= '9') {
        const uint64_t d = static_cast<uint64_t>(s[pos] - '0');
        if (v > (UINT64_MAX - d) / 10u) return false;
        v = v * 10u + d;
        ++pos;
    }
    out = v;
    return true;
}

inline bool skip_json_value(const std::string& s, size_t& pos, int depth = 0) {
    if (depth > 32) return false;
    skip_json_ws(s, pos);
    if (pos >= s.size()) return false;
    const char ch = s[pos];
    if (ch == '"') {
        std::string tmp;
        return parse_json_string(s, pos, tmp);
    }
    if (ch == '{') {
        ++pos;
        skip_json_ws(s, pos);
        if (pos < s.size() && s[pos] == '}') { ++pos; return true; }
        while (pos < s.size()) {
            std::string k;
            if (!parse_json_string(s, pos, k)) return false;
            skip_json_ws(s, pos);
            if (pos >= s.size() || s[pos] != ':') return false;
            ++pos;
            if (!skip_json_value(s, pos, depth + 1)) return false;
            skip_json_ws(s, pos);
            if (pos >= s.size()) return false;
            if (s[pos] == ',') { ++pos; continue; }
            if (s[pos] == '}') { ++pos; return true; }
            return false;
        }
        return false;
    }
    if (ch == '[') {
        ++pos;
        skip_json_ws(s, pos);
        if (pos < s.size() && s[pos] == ']') { ++pos; return true; }
        while (pos < s.size()) {
            if (!skip_json_value(s, pos, depth + 1)) return false;
            skip_json_ws(s, pos);
            if (pos >= s.size()) return false;
            if (s[pos] == ',') { ++pos; continue; }
            if (s[pos] == ']') { ++pos; return true; }
            return false;
        }
        return false;
    }
    if (s.compare(pos, 4u, "true") == 0)  { pos += 4u; return true; }
    if (s.compare(pos, 5u, "false") == 0) { pos += 5u; return true; }
    if (s.compare(pos, 4u, "null") == 0)  { pos += 4u; return true; }
    // Number
    if (ch == '-' || (ch >= '0' && ch <= '9')) {
        if (s[pos] == '-') ++pos;
        bool any = false;
        while (pos < s.size() && s[pos] >= '0' && s[pos] <= '9') { ++pos; any = true; }
        if (!any) return false;
        if (pos < s.size() && s[pos] == '.') {
            ++pos;
            while (pos < s.size() && s[pos] >= '0' && s[pos] <= '9') ++pos;
        }
        if (pos < s.size() && (s[pos] == 'e' || s[pos] == 'E')) {
            ++pos;
            if (pos < s.size() && (s[pos] == '+' || s[pos] == '-')) ++pos;
            while (pos < s.size() && s[pos] >= '0' && s[pos] <= '9') ++pos;
        }
        return true;
    }
    return false;
}

inline bool parse_json_u64_array(const std::string& s, size_t& pos, std::vector<uint64_t>& out) {
    out.clear();
    skip_json_ws(s, pos);
    if (pos >= s.size() || s[pos] != '[') return false;
    ++pos;
    skip_json_ws(s, pos);
    if (pos < s.size() && s[pos] == ']') { ++pos; return true; }
    while (pos < s.size()) {
        uint64_t v = 0u;
        if (!parse_json_u64(s, pos, v)) return false;
        out.push_back(v);
        skip_json_ws(s, pos);
        if (pos >= s.size()) return false;
        if (s[pos] == ',') { ++pos; continue; }
        if (s[pos] == ']') { ++pos; return true; }
        return false;
    }
    return false;
}

// Match FlatQuant tensor key into (is_global, layer_id, is_pl). Returns false for unrecognized keys.
inline bool match_flatquant_tensor_key(const std::string& key,
                                       bool& out_is_global,
                                       uint32_t& out_layer_id,
                                       bool& out_is_pl) noexcept {
    out_is_global = false;
    out_layer_id  = 0u;
    out_is_pl     = false;

    if (key == "flatquant.pl.weight" || key == "flatquant_ffn_pl.weight" || key == "flatquant.kronecker.p_l") {
        out_is_global = true;
        out_is_pl     = true;
        return true;
    }
    if (key == "flatquant.pr.weight" || key == "flatquant_ffn_pr.weight" || key == "flatquant.kronecker.p_r") {
        out_is_global = true;
        out_is_pl     = false;
        return true;
    }
    if (key.size() > 4u && key.compare(0u, 4u, "blk.") == 0) {
        size_t i = 4u;
        uint32_t lid = 0u;
        if (i >= key.size() || key[i] < '0' || key[i] > '9') return false;
        while (i < key.size() && key[i] >= '0' && key[i] <= '9') {
            if (lid > 10000u) return false;
            lid = lid * 10u + static_cast<uint32_t>(key[i] - '0');
            ++i;
        }
        if (i >= key.size() || key[i] != '.') return false;
        const std::string suffix = key.substr(i + 1u);
        if (suffix == "flatquant_ffn_pl.weight" || suffix == "flatquant.pl.weight" || suffix == "flatquant.p_l") {
            out_is_global = false;
            out_layer_id  = lid;
            out_is_pl     = true;
            return true;
        }
        if (suffix == "flatquant_ffn_pr.weight" || suffix == "flatquant.pr.weight" || suffix == "flatquant.p_r") {
            out_is_global = false;
            out_layer_id  = lid;
            out_is_pl     = false;
            return true;
        }
    }
    return false;
}

inline bool decode_flatquant_raw_floats(const uint8_t* raw,
                                        size_t byte_len,
                                        const std::string& dtype,
                                        size_t expected_elems,
                                        std::vector<float>& out,
                                        std::string* err) {
    size_t elem_bytes = 0u;
    if (dtype == "F32") elem_bytes = 4u;
    else if (dtype == "F16" || dtype == "BF16") elem_bytes = 2u;
    else {
        if (err) *err = "Unsupported FlatQuant factor dtype: " + dtype;
        return false;
    }
    if (expected_elems == 0u || byte_len != expected_elems * elem_bytes) {
        if (err) *err = "FlatQuant factor byte size mismatch";
        return false;
    }
    out.resize(expected_elems);
    if (dtype == "F32") {
        std::memcpy(out.data(), raw, byte_len);
    } else if (dtype == "F16") {
        for (size_t i = 0; i < expected_elems; ++i) {
            uint16_t h = 0u;
            std::memcpy(&h, raw + i * 2u, 2u);
            out[i] = fp16_to_f32(h);
        }
    } else {
        for (size_t i = 0; i < expected_elems; ++i) {
            uint16_t b = 0u;
            std::memcpy(&b, raw + i * 2u, 2u);
            out[i] = bf16_to_f32_flatquant(b);
        }
    }
    return true;
}

} // namespace detail

// Load FlatQuant Kronecker factors from a HuggingFace/Colab .safetensors file (F32/F16/BF16).
inline bool load_flatquant_factors_safetensors(const std::string& path,
                                               uint32_t expected_hidden_size,
                                               FlatQuantFactorSet& out,
                                               std::string* err = nullptr) {
    out = {};
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) {
        if (err) *err = "Failed to open FlatQuant safetensors file: " + path;
        return false;
    }
    const std::streamoff fsize_off = ifs.tellg();
    if (fsize_off < 10) {
        if (err) *err = "FlatQuant safetensors file too small: " + path;
        return false;
    }
    const uint64_t fsize = static_cast<uint64_t>(fsize_off);
    ifs.seekg(0, std::ios::beg);

    uint64_t header_len = 0u;
    ifs.read(reinterpret_cast<char*>(&header_len), sizeof(header_len));
    if (!ifs || header_len == 0u || header_len > (64ULL << 20) || 8ULL + header_len > fsize) {
        if (err) *err = "Invalid safetensors header length in: " + path;
        return false;
    }

    std::string header(static_cast<size_t>(header_len), '\0');
    ifs.read(header.data(), static_cast<std::streamsize>(header_len));
    if (!ifs) {
        if (err) *err = "Truncated safetensors header in: " + path;
        return false;
    }

    const uint64_t payload_offset = 8ULL + header_len;
    const uint64_t payload_size   = fsize - payload_offset;

    size_t pos = 0u;
    detail::skip_json_ws(header, pos);
    if (pos >= header.size() || header[pos] != '{') {
        if (err) *err = "Malformed safetensors JSON header (expected '{')";
        return false;
    }
    ++pos;

    std::vector<uint8_t> raw_buf;
    detail::skip_json_ws(header, pos);
    while (pos < header.size() && header[pos] != '}') {
        std::string key;
        if (!detail::parse_json_string(header, pos, key)) {
            if (err) *err = "Malformed tensor key in safetensors header";
            return false;
        }
        detail::skip_json_ws(header, pos);
        if (pos >= header.size() || header[pos] != ':') {
            if (err) *err = "Expected ':' after safetensors key: " + key;
            return false;
        }
        ++pos;

        bool is_global = false, is_pl = false;
        uint32_t layer_id = 0u;
        if (key == "__metadata__" || !detail::match_flatquant_tensor_key(key, is_global, layer_id, is_pl)) {
            if (!detail::skip_json_value(header, pos)) {
                if (err) *err = "Malformed JSON value in safetensors header for key: " + key;
                return false;
            }
        } else {
            // Parse tensor entry object: { "dtype": "...", "shape": [k, k], "data_offsets": [s, e] }
            detail::skip_json_ws(header, pos);
            if (pos >= header.size() || header[pos] != '{') {
                if (err) *err = "Expected tensor object for safetensors key: " + key;
                return false;
            }
            ++pos;
            std::string dtype;
            std::vector<uint64_t> shape;
            std::vector<uint64_t> offsets;
            detail::skip_json_ws(header, pos);
            while (pos < header.size() && header[pos] != '}') {
                std::string field;
                if (!detail::parse_json_string(header, pos, field)) {
                    if (err) *err = "Malformed field name in safetensors entry: " + key;
                    return false;
                }
                detail::skip_json_ws(header, pos);
                if (pos >= header.size() || header[pos] != ':') {
                    if (err) *err = "Expected ':' after field in safetensors entry: " + key;
                    return false;
                }
                ++pos;
                if (field == "dtype") {
                    if (!detail::parse_json_string(header, pos, dtype)) {
                        if (err) *err = "Malformed dtype in safetensors entry: " + key;
                        return false;
                    }
                } else if (field == "shape") {
                    if (!detail::parse_json_u64_array(header, pos, shape)) {
                        if (err) *err = "Malformed shape in safetensors entry: " + key;
                        return false;
                    }
                } else if (field == "data_offsets") {
                    if (!detail::parse_json_u64_array(header, pos, offsets)) {
                        if (err) *err = "Malformed data_offsets in safetensors entry: " + key;
                        return false;
                    }
                } else {
                    if (!detail::skip_json_value(header, pos)) {
                        if (err) *err = "Malformed extra field in safetensors entry: " + key;
                        return false;
                    }
                }
                detail::skip_json_ws(header, pos);
                if (pos < header.size() && header[pos] == ',') {
                    ++pos;
                    detail::skip_json_ws(header, pos);
                }
            }
            if (pos >= header.size() || header[pos] != '}') {
                if (err) *err = "Unterminated safetensors entry object: " + key;
                return false;
            }
            ++pos;

            if (shape.size() != 2u || shape[0] == 0u || shape[0] != shape[1] || shape[0] > kFlatQuantKroneckerMaxDim) {
                if (err) *err = "FlatQuant factor tensor must be square 2D [k, k]: " + key;
                return false;
            }
            if (offsets.size() != 2u || offsets[0] > offsets[1] || offsets[1] > payload_size) {
                if (err) *err = "FlatQuant factor data_offsets out of file bounds: " + key;
                return false;
            }
            const uint32_t k = static_cast<uint32_t>(shape[0]);
            const size_t byte_len = static_cast<size_t>(offsets[1] - offsets[0]);
            const size_t expected_elems = static_cast<size_t>(k) * static_cast<size_t>(k);

            raw_buf.resize(byte_len);
            ifs.seekg(static_cast<std::streamoff>(payload_offset + offsets[0]), std::ios::beg);
            ifs.read(reinterpret_cast<char*>(raw_buf.data()), static_cast<std::streamsize>(byte_len));
            if (!ifs) {
                if (err) *err = "Truncated safetensors payload reading: " + key;
                return false;
            }

            FlatQuantLayerFactors* dst = nullptr;
            if (is_global) {
                dst = &out.global;
            } else {
                if (layer_id >= 4096u) {
                    if (err) *err = "FlatQuant layer index out of range: " + key;
                    return false;
                }
                if (layer_id >= out.layers.size()) {
                    out.layers.resize(static_cast<size_t>(layer_id) + 1u);
                }
                dst = &out.layers[layer_id];
            }

            std::vector<float>& vec = is_pl ? dst->p_l : dst->p_r;
            if (!detail::decode_flatquant_raw_floats(raw_buf.data(), byte_len, dtype, expected_elems, vec, err)) {
                return false;
            }
            if (is_pl) dst->kron_m = k;
            else       dst->kron_n = k;
        }

        detail::skip_json_ws(header, pos);
        if (pos < header.size() && header[pos] == ',') {
            ++pos;
            detail::skip_json_ws(header, pos);
        }
    }

    auto validate_lf = [&](const FlatQuantLayerFactors& lf, const char* label) -> bool {
        if (lf.p_l.empty() && lf.p_r.empty()) return true;
        if (!lf.valid()) {
            if (err) *err = std::string("Incomplete or invalid FlatQuant P_L/P_R pair for ") + label;
            return false;
        }
        const uint64_t prod = static_cast<uint64_t>(lf.kron_m) * static_cast<uint64_t>(lf.kron_n);
        if (expected_hidden_size > 0u && prod != static_cast<uint64_t>(expected_hidden_size)) {
            if (err) *err = std::string("FlatQuant kron_m * kron_n does not match model hidden_size for ") + label;
            return false;
        }
        return true;
    };

    if (!validate_lf(out.global, "global")) return false;
    for (size_t l = 0; l < out.layers.size(); ++l) {
        if (!validate_lf(out.layers[l], ("blk." + std::to_string(l)).c_str())) return false;
    }
    if (out.empty()) {
        if (err) *err = "No FlatQuant Kronecker factor tensors found in: " + path;
        return false;
    }
    return true;
}

// Load FlatQuant Kronecker factors from a GgufArchive (optional fallback when no safetensors sidecar is supplied).
template <typename ArchiveT>
inline bool load_flatquant_factors_from_gguf(const ArchiveT& archive,
                                             uint32_t n_layers,
                                             uint32_t expected_hidden_size,
                                             FlatQuantFactorSet& out,
                                             std::string* err = nullptr) {
    out = {};
    auto try_read_mat = [&](const std::string& name, uint32_t& out_k, std::vector<float>& out_vec) -> bool {
        const auto* ti = archive.find_tensor(name);
        if (!ti || !ti->host_ptr) return false;
        if (ti->n_dims != 2u || ti->ne[0] == 0u || ti->ne[0] != ti->ne[1] || ti->ne[0] > kFlatQuantKroneckerMaxDim) {
            return false;
        }
        const uint32_t k = static_cast<uint32_t>(ti->ne[0]);
        const size_t elems = static_cast<size_t>(k) * static_cast<size_t>(k);
        std::string dtype;
        if (static_cast<uint32_t>(ti->type) == 0u) dtype = "F32";
        else if (static_cast<uint32_t>(ti->type) == 1u) dtype = "F16";
        else if (static_cast<uint32_t>(ti->type) == 30u) dtype = "BF16";
        else return false;
        if (!detail::decode_flatquant_raw_floats(ti->host_ptr, ti->byte_size, dtype, elems, out_vec, err)) {
            return false;
        }
        out_k = k;
        return true;
    };

    auto try_pair = [&](const char* pl_a, const char* pr_a,
                        const char* pl_b, const char* pr_b,
                        FlatQuantLayerFactors& dst) -> bool {
        uint32_t m = 0u, n = 0u;
        std::vector<float> pl, pr;
        if (try_read_mat(pl_a, m, pl) && try_read_mat(pr_a, n, pr)) {
            if (expected_hidden_size == 0u || static_cast<uint64_t>(m) * n == expected_hidden_size) {
                dst.kron_m = m; dst.kron_n = n; dst.p_l = std::move(pl); dst.p_r = std::move(pr);
                return dst.valid();
            }
        }
        if (pl_b && pr_b && try_read_mat(pl_b, m, pl) && try_read_mat(pr_b, n, pr)) {
            if (expected_hidden_size == 0u || static_cast<uint64_t>(m) * n == expected_hidden_size) {
                dst.kron_m = m; dst.kron_n = n; dst.p_l = std::move(pl); dst.p_r = std::move(pr);
                return dst.valid();
            }
        }
        return false;
    };

    try_pair("flatquant.pl.weight", "flatquant.pr.weight",
             "flatquant_ffn_pl.weight", "flatquant_ffn_pr.weight",
             out.global);

    out.layers.resize(n_layers);
    for (uint32_t l = 0u; l < n_layers; ++l) {
        const std::string pfx = "blk." + std::to_string(l) + ".";
        try_pair((pfx + "flatquant_ffn_pl.weight").c_str(), (pfx + "flatquant_ffn_pr.weight").c_str(),
                 (pfx + "flatquant.pl.weight").c_str(),     (pfx + "flatquant.pr.weight").c_str(),
                 out.layers[l]);
    }
    return !out.empty();
}

} // namespace strix
