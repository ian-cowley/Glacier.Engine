#include "engine_internal.h"
#include "strix/nemochonk_runner.h"

#ifndef STRIX_DEFAULT_SHADER_DIR
#define STRIX_DEFAULT_SHADER_DIR "build/shaders"
#endif

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <limits>
#include <map>
#include <sstream>
#include <tuple>

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
#include <immintrin.h>
#define STRIX_MOE_CPU_NS strix::avx512
#else
#include "../backends/apple/arm64_neon_kernels.h"
#define STRIX_MOE_CPU_NS strix::neon
#endif

namespace strix {

namespace {

struct Qwen4CpuFallbackCtx {
    const Qwen4LayerWeights* lw          = nullptr;
    const Qwen4CpuMoeView*   view        = nullptr;
    const Qwen4Config*       cfg         = nullptr;
    bool                     gpu_shared  = false;
    const uint32_t*          topk_act_k  = nullptr;
    const float*             shared_gate = nullptr;
    const float*             sh_down     = nullptr;
};

inline void run_qwen4_cpu_moe(const Qwen4CpuFallbackCtx& ctx,
                              const float* mixed_in,
                              const uint32_t* topk_ids,
                              const float* topk_weights,
                              float* proj_out,
                              uint32_t batch) {
    if (!ctx.lw || !ctx.cfg || !mixed_in || !topk_ids || !topk_weights || !ctx.topk_act_k ||
        !ctx.shared_gate || !proj_out || batch == 0u) {
        return;
    }
    const auto& lw  = *ctx.lw;
    const auto& cfg = *ctx.cfg;
    const Qwen4CpuMoeView* v = ctx.view;
    avx512::MoeCpuLayerParams mp{};
    mp.gate_type       = v ? v->gate_type       : lw.ffn_gate_exps.type;
    mp.up_type         = v ? v->up_type         : lw.ffn_up_exps.type;
    mp.down_type       = v ? v->down_type       : lw.ffn_down_exps.type;
    mp.gate_exps       = v ? v->gate_exps       : static_cast<const uint8_t*>(lw.ffn_gate_exps.host_ptr);
    mp.up_exps         = v ? v->up_exps         : static_cast<const uint8_t*>(lw.ffn_up_exps.host_ptr);
    mp.down_exps       = v ? v->down_exps       : static_cast<const uint8_t*>(lw.ffn_down_exps.host_ptr);
    mp.gate_exp_stride = v ? v->gate_exp_stride : lw.gate_exp_stride;
    mp.up_exp_stride   = v ? v->up_exp_stride   : lw.up_exp_stride;
    mp.down_exp_stride = v ? v->down_exp_stride : lw.down_exp_stride;
    if (!ctx.gpu_shared) {
        mp.sh_gate_type = v ? v->sh_gate_type : lw.ffn_gate_shexp.type;
        mp.sh_up_type   = v ? v->sh_up_type   : lw.ffn_up_shexp.type;
        mp.sh_down_type = v ? v->sh_down_type : lw.ffn_down_shexp.type;
        mp.gate_shexp   = v ? v->gate_shexp   : static_cast<const uint8_t*>(lw.ffn_gate_shexp.host_ptr);
        mp.up_shexp     = v ? v->up_shexp     : static_cast<const uint8_t*>(lw.ffn_up_shexp.host_ptr);
        mp.down_shexp   = v ? v->down_shexp   : static_cast<const uint8_t*>(lw.ffn_down_shexp.host_ptr);
    }
    mp.d_model      = cfg.d_model;
    mp.moe_ffn      = cfg.moe_ffn;
    mp.shared_ffn   = cfg.shared_ffn;
    mp.n_experts    = cfg.n_experts;
    mp.top_k        = cfg.top_k;
    mp.has_had_down = cfg.strix_hadamard_moe_down && (lw.layer_idx < cfg.n_layers);

    if (!mp.gate_exps || !mp.up_exps || !mp.down_exps) {
        return;
    }

    STRIX_MOE_CPU_NS::moe_routed_forward(
        mp,
        mixed_in,
        topk_ids,
        topk_weights,
        ctx.topk_act_k,
        ctx.shared_gate,
        ctx.gpu_shared ? ctx.sh_down : nullptr,
        proj_out,
        static_cast<int32_t>(batch));
}

// Execute ONLY routed experts with weight > 0 on CPU (skipping shared expert completely;
// used by Strata dynamic VRAM slab cache to compute ONLY the unpromoted cache-miss subset!).
inline void run_qwen4_cpu_moe_routed_only(const Qwen4LayerWeights& lw,
                                          const Qwen4CpuMoeView* v,
                                          const Qwen4Config& cfg,
                                          const float* mixed_in,
                                          const uint32_t* topk_ids,
                                          const float* miss_weights,
                                          const uint32_t* topk_act_k,
                                          float* cpu_miss_out,
                                          uint32_t batch) {
    if (!mixed_in || !topk_ids || !miss_weights || !topk_act_k || !cpu_miss_out || batch == 0u) {
        return;
    }
    avx512::MoeCpuLayerParams mp{};
    mp.gate_type       = v ? v->gate_type       : lw.ffn_gate_exps.type;
    mp.up_type         = v ? v->up_type         : lw.ffn_up_exps.type;
    mp.down_type       = v ? v->down_type       : lw.ffn_down_exps.type;
    mp.gate_exps       = v ? v->gate_exps       : static_cast<const uint8_t*>(lw.ffn_gate_exps.host_ptr);
    mp.up_exps         = v ? v->up_exps         : static_cast<const uint8_t*>(lw.ffn_up_exps.host_ptr);
    mp.down_exps       = v ? v->down_exps       : static_cast<const uint8_t*>(lw.ffn_down_exps.host_ptr);
    mp.gate_exp_stride = v ? v->gate_exp_stride : lw.gate_exp_stride;
    mp.up_exp_stride   = v ? v->up_exp_stride   : lw.up_exp_stride;
    mp.down_exp_stride = v ? v->down_exp_stride : lw.down_exp_stride;
    // Leave shared expert pointers null so moe_routed_forward computes ONLY missed routed experts.
    mp.d_model      = cfg.d_model;
    mp.moe_ffn      = cfg.moe_ffn;
    mp.shared_ffn   = 0;
    mp.n_experts    = cfg.n_experts;
    mp.top_k        = cfg.top_k;
    mp.has_had_down = cfg.strix_hadamard_moe_down && (lw.layer_idx < cfg.n_layers);
    if (!mp.gate_exps || !mp.up_exps || !mp.down_exps) {
        return;
    }
    STRIX_MOE_CPU_NS::moe_routed_forward(
        mp,
        mixed_in,
        topk_ids,
        miss_weights,
        topk_act_k,
        nullptr,
        nullptr,
        cpu_miss_out,
        static_cast<int32_t>(batch));
}

inline float fate_fp16_to_f32(uint16_t h) noexcept {
#if defined(__F16C__)
    return _cvtsh_ss(h);
#else
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp  = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x03FFu;
    uint32_t bits = 0u;
    if (exp == 0u) {
        if (mant == 0u) {
            bits = sign;
        } else {
            uint32_t m = mant;
            uint32_t e = 127u - 14u;
            while ((m & 0x0400u) == 0u) { m <<= 1; --e; }
            m &= 0x03FFu;
            bits = sign | (e << 23) | (m << 13);
        }
    } else if (exp == 31u) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + (127u - 15u)) << 23) | (mant << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(float));
    return out;
#endif
}

inline float fate_bf16_to_f32(uint16_t b) noexcept {
    const uint32_t bits = static_cast<uint32_t>(b) << 16;
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(float));
    return out;
}

inline float fate_router_dot_row(GgmlType type,
                                 const uint8_t* base,
                                 uint32_t row,
                                 int32_t dim,
                                 const float* x) noexcept {
    if (!base || !x || dim <= 0) return 0.0f;
    if (type == GgmlType::F32) {
        const auto* wr = reinterpret_cast<const float*>(base) + static_cast<size_t>(row) * static_cast<size_t>(dim);
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        int32_t i = 0;
        for (; i + 3 < dim; i += 4) {
            s0 += wr[i + 0] * x[i + 0];
            s1 += wr[i + 1] * x[i + 1];
            s2 += wr[i + 2] * x[i + 2];
            s3 += wr[i + 3] * x[i + 3];
        }
        float s = (s0 + s1) + (s2 + s3);
        for (; i < dim; ++i) s += wr[i] * x[i];
        return s;
    }
    if (type == GgmlType::BF16) {
        const auto* wr = reinterpret_cast<const uint16_t*>(base) + static_cast<size_t>(row) * static_cast<size_t>(dim);
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        int32_t i = 0;
        for (; i + 3 < dim; i += 4) {
            s0 += fate_bf16_to_f32(wr[i + 0]) * x[i + 0];
            s1 += fate_bf16_to_f32(wr[i + 1]) * x[i + 1];
            s2 += fate_bf16_to_f32(wr[i + 2]) * x[i + 2];
            s3 += fate_bf16_to_f32(wr[i + 3]) * x[i + 3];
        }
        float s = (s0 + s1) + (s2 + s3);
        for (; i < dim; ++i) s += fate_bf16_to_f32(wr[i]) * x[i];
        return s;
    }
    if (type == GgmlType::F16) {
        const auto* wr = reinterpret_cast<const uint16_t*>(base) + static_cast<size_t>(row) * static_cast<size_t>(dim);
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        int32_t i = 0;
        for (; i + 3 < dim; i += 4) {
            s0 += fate_fp16_to_f32(wr[i + 0]) * x[i + 0];
            s1 += fate_fp16_to_f32(wr[i + 1]) * x[i + 1];
            s2 += fate_fp16_to_f32(wr[i + 2]) * x[i + 2];
            s3 += fate_fp16_to_f32(wr[i + 3]) * x[i + 3];
        }
        float s = (s0 + s1) + (s2 + s3);
        for (; i < dim; ++i) s += fate_fp16_to_f32(wr[i]) * x[i];
        return s;
    }
    if (type == GgmlType::Q8_0 && (dim % 32) == 0) {
        const int32_t n_blks = dim / 32;
        const size_t row_bytes = static_cast<size_t>(n_blks) * 34ULL;
        const uint8_t* rp = base + static_cast<size_t>(row) * row_bytes;
#if defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))
        __m256 vtotal = _mm256_setzero_ps();
        for (int32_t b = 0; b < n_blks; ++b) {
            const uint8_t* bp = rp + static_cast<size_t>(b) * 34ULL;
            uint16_t dh = 0u;
            std::memcpy(&dh, bp, sizeof(uint16_t));
            const __m256 vd = _mm256_set1_ps(fate_fp16_to_f32(dh));
            const auto* qs = reinterpret_cast<const int8_t*>(bp + 2);
            const float* xb = x + b * 32;
            const __m256 q0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(qs + 0))));
            const __m256 q1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(qs + 8))));
            const __m256 q2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(qs + 16))));
            const __m256 q3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(qs + 24))));
            __m256 bacc = _mm256_mul_ps(q0, _mm256_loadu_ps(xb + 0));
            bacc = _mm256_fmadd_ps(q1, _mm256_loadu_ps(xb + 8), bacc);
            bacc = _mm256_fmadd_ps(q2, _mm256_loadu_ps(xb + 16), bacc);
            bacc = _mm256_fmadd_ps(q3, _mm256_loadu_ps(xb + 24), bacc);
            vtotal = _mm256_fmadd_ps(vd, bacc, vtotal);
        }
        const __m128 lo = _mm256_castps256_ps128(vtotal);
        const __m128 hi = _mm256_extractf128_ps(vtotal, 1);
        __m128 s = _mm_add_ps(lo, hi);
        s = _mm_hadd_ps(s, s);
        s = _mm_hadd_ps(s, s);
        return _mm_cvtss_f32(s);
#else
        float total = 0.0f;
        for (int32_t b = 0; b < n_blks; ++b) {
            const uint8_t* bp = rp + static_cast<size_t>(b) * 34ULL;
            uint16_t dh = 0u;
            std::memcpy(&dh, bp, sizeof(uint16_t));
            const float d = fate_fp16_to_f32(dh);
            const auto* qs = reinterpret_cast<const int8_t*>(bp + 2);
            const float* xb = x + b * 32;
            float acc = 0.0f;
            for (int32_t j = 0; j < 32; ++j) {
                acc += static_cast<float>(qs[j]) * xb[j];
            }
            total += d * acc;
        }
        return total;
#endif
    }
    if (dim <= 8192) {
        float tmp[8192];
        STRIX_MOE_CPU_NS::extract_embedding_row(type, base, static_cast<int32_t>(row), dim, tmp);
        float s = 0.0f;
        for (int32_t i = 0; i < dim; ++i) s += tmp[i] * x[i];
        return s;
    }
    return 0.0f;
}

inline void fill_step_ctrl(StepControlBlock* ctrl, uint32_t pos, uint32_t mtp_pos, uint32_t batch_size, uint32_t flags = 0u) {
    ctrl->pos             = pos;
    ctrl->kv_len          = pos + 1;
    ctrl->n_complete_blks = (pos + 1) / 4;
    ctrl->tail_start      = ctrl->n_complete_blks * 4;
    ctrl->tail_len        = (pos + 1) - ctrl->tail_start;
    ctrl->qsa_active      = (ctrl->kv_len > 2051) ? 1u : 0u;
    ctrl->mtp_pos         = mtp_pos;
    ctrl->mtp_kv_len      = mtp_pos + 1;
    ctrl->batch_size      = batch_size;
    ctrl->flags           = flags;
}

inline void softmax_top2(const float* logits, int32_t n,
                         int32_t* out_i1, int32_t* out_i2,
                         float* out_p1, float* out_p2) {
    int32_t i1 = 0, i2 = (n > 1 ? 1 : 0);
    float v1 = -1e30f, v2 = -1e30f;
    for (int32_t i = 0; i < n; ++i) {
        const float v = logits[i];
        if (v > v1) {
            v2 = v1; i2 = i1;
            v1 = v;  i1 = i;
        } else if (v > v2) {
            v2 = v;  i2 = i;
        }
    }
    if (out_i1) *out_i1 = i1;
    if (out_i2) *out_i2 = i2;
    if (out_p1 || out_p2) {
        double sum = 0.0;
        for (int32_t i = 0; i < n; ++i) {
            sum += std::exp(static_cast<double>(logits[i] - v1));
        }
        if (out_p1) *out_p1 = static_cast<float>(1.0 / sum);
        if (out_p2) *out_p2 = static_cast<float>(std::exp(static_cast<double>(v2 - v1)) / sum);
    }
}

size_t detect_total_system_ram_bytes() {
#ifdef _WIN32
    MEMORYSTATUSEX ms{};
    ms.dwLength = sizeof(ms);
    if (::GlobalMemoryStatusEx(&ms)) {
        return static_cast<size_t>(ms.ullTotalPhys);
    }
    return 0;
#else
    const long pages = ::sysconf(_SC_PHYS_PAGES);
    const long page_sz = ::sysconf(_SC_PAGESIZE);
    if (pages > 0 && page_sz > 0) {
        return static_cast<size_t>(pages) * static_cast<size_t>(page_sz);
    }
    return 0;
#endif
}

inline bool is_strict_prefix(const std::vector<int32_t>& prefix, const std::vector<int32_t>& full) {
    if (prefix.empty() || prefix.size() >= full.size()) return false;
    return std::memcmp(prefix.data(), full.data(), prefix.size() * sizeof(int32_t)) == 0;
}

// Pure prefix-cache eviction/match policy shared between live Qwen4Runner and run_prefix_cache_selftest().
struct PolicyCkptView {
    bool                 valid         = false;
    bool                 is_boundary   = false;
    bool                 has_end_state = false;
    uint8_t              steer_tag     = 0;
    int32_t              vram_slot     = -1;
    uint32_t             hit_count     = 0;
    uint64_t             lru_tick      = 0;
    size_t               host_bytes    = 0;
    std::vector<int32_t> tokens;
};

template <typename CkptArray, typename VramArray>
int32_t select_vram_victim_slot(const CkptArray& ckpts,
                                const VramArray& vram_slots,
                                int32_t n_vram_slots,
                                const std::vector<int32_t>& incoming_tokens,
                                uint8_t incoming_steer_tag = 0) {
    int32_t longest_slot = 0;
    size_t  longest_len  = 0;
    for (int32_t v = 0; v < n_vram_slots; ++v) {
        const int32_t cidx = vram_slots[v].ckpt_idx;
        if (cidx < 0) return v;
        if (ckpts[cidx].tokens.size() > longest_len) {
            longest_len  = ckpts[cidx].tokens.size();
            longest_slot = v;
        }
    }
    auto rank = [&](int32_t v) -> std::tuple<int, int, int, int, uint64_t> {
        const auto& c = ckpts[vram_slots[v].ckpt_idx];
        const int same_lin_b = (c.is_boundary && c.steer_tag == incoming_steer_tag &&
                                is_strict_prefix(c.tokens, incoming_tokens)) ? 1 : 0;
        const int is_b       = c.is_boundary ? 1 : 0;
        const int is_long    = (v == longest_slot) ? 1 : 0;
        const int is_multi   = (c.hit_count > 0) ? 1 : 0;
        return {same_lin_b, is_b, is_long, is_multi, c.lru_tick};
    };
    int32_t best = 0;
    for (int32_t v = 1; v < n_vram_slots; ++v) {
        if (rank(v) < rank(best)) best = v;
    }
    return best;
}

template <typename CkptArray>
int32_t select_host_victim_ckpt(const CkptArray& ckpts,
                                int32_t n_ckpts,
                                const std::vector<int32_t>& incoming_tokens,
                                bool incoming_is_boundary,
                                uint8_t incoming_steer_tag = 0) {
    int32_t longest_idx = -1;
    size_t  longest_len = 0;
    for (int32_t i = 0; i < n_ckpts; ++i) {
        const auto& c = ckpts[i];
        if (!c.valid || c.vram_slot >= 0) continue;
        if (c.tokens.size() > longest_len) {
            longest_len = c.tokens.size();
            longest_idx = i;
        }
    }
    auto rank = [&](int32_t i) -> std::tuple<int, int, int, int, uint64_t> {
        const auto& c = ckpts[i];
        const int same_lin_b = (!incoming_is_boundary && c.is_boundary &&
                                c.steer_tag == incoming_steer_tag &&
                                is_strict_prefix(c.tokens, incoming_tokens)) ? 1 : 0;
        const int is_b       = c.is_boundary ? 1 : 0;
        const int is_long    = (i == longest_idx) ? 1 : 0;
        const int is_multi   = (c.hit_count > 0) ? 1 : 0;
        return {same_lin_b, is_b, is_long, is_multi, c.lru_tick};
    };
    int32_t best = -1;
    for (int32_t i = 0; i < n_ckpts; ++i) {
        const auto& c = ckpts[i];
        if (!c.valid || c.vram_slot >= 0) continue;
        if (best < 0 || rank(i) < rank(best)) best = i;
    }
    return best;
}

// ============================================================================
// Self-contained SHA-256 + CRC64-ECMA-182 + STRXCKP1 Binary Codec
// ============================================================================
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

inline uint32_t rotr32(uint32_t x, uint32_t n) noexcept { return (x >> n) | (x << (32u - n)); }

struct Sha256Stream {
    uint32_t state[8]{};
    uint64_t total_bits = 0;
    uint8_t  buf[64]{};
    size_t   buf_len = 0;

    Sha256Stream() noexcept { reset(); }

    void reset() noexcept {
        state[0] = 0x6a09e667u; state[1] = 0xbb67ae85u;
        state[2] = 0x3c6ef372u; state[3] = 0xa54ff53au;
        state[4] = 0x510e527fu; state[5] = 0x9b05688cu;
        state[6] = 0x1f83d9abu; state[7] = 0x5be0cd19u;
        total_bits = 0;
        buf_len = 0;
    }

    void transform(const uint8_t block[64]) noexcept {
        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            w[i] = (static_cast<uint32_t>(block[i * 4]) << 24) |
                   (static_cast<uint32_t>(block[i * 4 + 1]) << 16) |
                   (static_cast<uint32_t>(block[i * 4 + 2]) << 8) |
                   static_cast<uint32_t>(block[i * 4 + 3]);
        }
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
    }

    void update(const void* data, size_t len) noexcept {
        const auto* p = static_cast<const uint8_t*>(data);
        total_bits += static_cast<uint64_t>(len) * 8ULL;
        size_t i = 0;
        if (buf_len > 0) {
            const size_t take = std::min(64u - buf_len, len);
            std::memcpy(buf + buf_len, p, take);
            buf_len += take;
            i += take;
            if (buf_len == 64) {
                transform(buf);
                buf_len = 0;
            }
        }
        while (i + 64 <= len) {
            transform(p + i);
            i += 64;
        }
        if (i < len) {
            buf_len = len - i;
            std::memcpy(buf, p + i, buf_len);
        }
    }

    void update_str(const std::string& s) noexcept {
        const uint32_t len = static_cast<uint32_t>(s.size());
        update(&len, sizeof(len));
        if (len > 0) update(s.data(), len);
    }

    template <typename T>
    void update_pod(const T& v) noexcept {
        update(&v, sizeof(T));
    }

    std::array<uint8_t, 32> finish() noexcept {
        uint8_t pad_byte = 0x80u;
        const uint64_t saved_bits = total_bits;
        update(&pad_byte, 1);
        const uint8_t zero = 0u;
        while (buf_len != 56) {
            update(&zero, 1);
        }
        uint8_t len_be[8];
        for (int i = 0; i < 8; ++i) {
            len_be[i] = static_cast<uint8_t>((saved_bits >> ((7 - i) * 8)) & 0xFFu);
        }
        update(len_be, 8);
        std::array<uint8_t, 32> out{};
        for (int i = 0; i < 8; ++i) {
            out[i * 4]     = static_cast<uint8_t>((state[i] >> 24) & 0xFFu);
            out[i * 4 + 1] = static_cast<uint8_t>((state[i] >> 16) & 0xFFu);
            out[i * 4 + 2] = static_cast<uint8_t>((state[i] >> 8) & 0xFFu);
            out[i * 4 + 3] = static_cast<uint8_t>(state[i] & 0xFFu);
        }
        return out;
    }
};

std::string hex_encode(const uint8_t* p, size_t n) {
    static constexpr char kHex[] = "0123456789abcdef";
    std::string out;
    out.reserve(n * 2);
    for (size_t i = 0; i < n; ++i) {
        out.push_back(kHex[(p[i] >> 4) & 0xFu]);
        out.push_back(kHex[p[i] & 0xFu]);
    }
    return out;
}

const std::array<uint64_t, 256>& crc64_ecma_table() {
    static const std::array<uint64_t, 256> tbl = []() {
        std::array<uint64_t, 256> t{};
        constexpr uint64_t kPoly = 0xC96C5795D7870F42ULL; // CRC-64-ECMA-182 reflected
        for (uint64_t i = 0; i < 256; ++i) {
            uint64_t c = i;
            for (int b = 0; b < 8; ++b) {
                c = (c & 1ULL) ? ((c >> 1) ^ kPoly) : (c >> 1);
            }
            t[i] = c;
        }
        return t;
    }();
    return tbl;
}

inline uint64_t crc64_ecma_update(uint64_t crc, const void* data, size_t len) noexcept {
    const auto& tbl = crc64_ecma_table();
    const auto* p = static_cast<const uint8_t*>(data);
    crc = ~crc;
    for (size_t i = 0; i < len; ++i) {
        crc = tbl[static_cast<uint8_t>(crc ^ p[i])] ^ (crc >> 8);
    }
    return ~crc;
}

inline void write_u32_le(uint8_t* dst, uint32_t v) noexcept {
    dst[0] = static_cast<uint8_t>(v & 0xFFu);
    dst[1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
    dst[2] = static_cast<uint8_t>((v >> 16) & 0xFFu);
    dst[3] = static_cast<uint8_t>((v >> 24) & 0xFFu);
}

inline void write_u64_le(uint8_t* dst, uint64_t v) noexcept {
    for (int i = 0; i < 8; ++i) {
        dst[i] = static_cast<uint8_t>((v >> (i * 8)) & 0xFFu);
    }
}

inline uint32_t read_u32_le(const uint8_t* src) noexcept {
    return static_cast<uint32_t>(src[0]) |
           (static_cast<uint32_t>(src[1]) << 8) |
           (static_cast<uint32_t>(src[2]) << 16) |
           (static_cast<uint32_t>(src[3]) << 24);
}

inline uint64_t read_u64_le(const uint8_t* src) noexcept {
    uint64_t v = 0;
    for (int i = 0; i < 8; ++i) {
        v |= static_cast<uint64_t>(src[i]) << (i * 8);
    }
    return v;
}

constexpr char     kDiskCkptMagic[8]      = {'S', 'T', 'R', 'X', 'C', 'K', 'P', '1'};
constexpr uint32_t kDiskCkptVersion       = 1u;
constexpr uint32_t kDiskCkptHeaderBytes   = 128u;
constexpr uint32_t kCkptFlagBoundary      = 1u << 0;
constexpr uint32_t kCkptFlagEndState      = 1u << 1;
constexpr uint32_t kCkptFlagKvInt8        = 1u << 2;
constexpr uint32_t kCkptFlagBf16Gdn       = 1u << 3;
constexpr uint32_t kCkptFlagHadamardAttn  = 1u << 4;
constexpr uint32_t kCkptFlagHadamardMoeIn = 1u << 5;
constexpr uint32_t kCkptFlagHadamardMoeDn = 1u << 6;
constexpr uint32_t kCkptFlagHasDflash2    = 1u << 7;

struct DiskCkptParsedHeader {
    uint32_t               version            = 0;
    uint32_t               header_bytes       = 0;
    uint32_t               flags              = 0;
    uint8_t                steer_tag          = 0;
    std::array<uint8_t, 32> compat_hash{};
    uint32_t               n_tokens           = 0;
    int32_t                mtp_kv_pos         = 0;
    int32_t                argmax_tok         = 0;
    std::array<int32_t, 2> ple_prev_window    = {-1, -1};
    uint64_t               lru_tick           = 0;
    uint32_t               hit_count          = 0;
    uint32_t               final_hidden_bytes = 0;
    uint32_t               mtp_h_in_bytes     = 0;
    uint64_t               gdn_ple_bytes      = 0;
    uint64_t               qsa_bytes          = 0;
    uint64_t               dflash2_bytes      = 0;
    uint64_t               created_ns         = 0;
};

void encode_ckpt_header_128(const DiskCkptParsedHeader& h, uint8_t out[128]) noexcept {
    std::memset(out, 0, 128);
    std::memcpy(out + 0, kDiskCkptMagic, 8);
    write_u32_le(out + 8,  kDiskCkptVersion);
    write_u32_le(out + 12, kDiskCkptHeaderBytes);
    write_u32_le(out + 16, h.flags);
    out[20] = h.steer_tag;
    std::memcpy(out + 24, h.compat_hash.data(), 32);
    write_u32_le(out + 56,  h.n_tokens);
    write_u32_le(out + 60,  static_cast<uint32_t>(h.mtp_kv_pos));
    write_u32_le(out + 64,  static_cast<uint32_t>(h.argmax_tok));
    write_u32_le(out + 68,  static_cast<uint32_t>(h.ple_prev_window[0]));
    write_u32_le(out + 72,  static_cast<uint32_t>(h.ple_prev_window[1]));
    write_u64_le(out + 76,  h.lru_tick);
    write_u32_le(out + 84,  h.hit_count);
    write_u32_le(out + 88,  h.final_hidden_bytes);
    write_u32_le(out + 92,  h.mtp_h_in_bytes);
    write_u64_le(out + 96,  h.gdn_ple_bytes);
    write_u64_le(out + 104, h.qsa_bytes);
    write_u64_le(out + 112, h.dflash2_bytes);
    write_u64_le(out + 120, h.created_ns);
}

bool decode_ckpt_header_128(const uint8_t in[128], DiskCkptParsedHeader& out) noexcept {
    if (std::memcmp(in + 0, kDiskCkptMagic, 8) != 0) return false;
    out.version      = read_u32_le(in + 8);
    out.header_bytes = read_u32_le(in + 12);
    if (out.version != kDiskCkptVersion || out.header_bytes != kDiskCkptHeaderBytes) return false;
    out.flags              = read_u32_le(in + 16);
    out.steer_tag          = in[20];
    std::memcpy(out.compat_hash.data(), in + 24, 32);
    out.n_tokens           = read_u32_le(in + 56);
    out.mtp_kv_pos         = static_cast<int32_t>(read_u32_le(in + 60));
    out.argmax_tok         = static_cast<int32_t>(read_u32_le(in + 64));
    out.ple_prev_window[0] = static_cast<int32_t>(read_u32_le(in + 68));
    out.ple_prev_window[1] = static_cast<int32_t>(read_u32_le(in + 72));
    out.lru_tick           = read_u64_le(in + 76);
    out.hit_count          = read_u32_le(in + 84);
    out.final_hidden_bytes = read_u32_le(in + 88);
    out.mtp_h_in_bytes     = read_u32_le(in + 92);
    out.gdn_ple_bytes      = read_u64_le(in + 96);
    out.qsa_bytes          = read_u64_le(in + 104);
    out.dflash2_bytes      = read_u64_le(in + 112);
    out.created_ns         = read_u64_le(in + 120);
    return out.n_tokens > 0 && out.n_tokens <= (1u << 22);
}

bool ckpt_expected_file_size(const DiskCkptParsedHeader& h, uint64_t& out_size) noexcept {
    auto add_checked = [](uint64_t a, uint64_t b, uint64_t& dst) -> bool {
        if (a > (std::numeric_limits<uint64_t>::max)() - b) return false;
        dst = a + b;
        return true;
    };
    uint64_t total = kDiskCkptHeaderBytes;
    if (!add_checked(total, static_cast<uint64_t>(h.n_tokens) * 4ULL, total)) return false;
    if (!add_checked(total, h.final_hidden_bytes, total)) return false;
    if (!add_checked(total, h.mtp_h_in_bytes, total)) return false;
    if (!add_checked(total, h.gdn_ple_bytes, total)) return false;
    if (!add_checked(total, h.qsa_bytes, total)) return false;
    if (!add_checked(total, h.dflash2_bytes, total)) return false;
    if (!add_checked(total, 8ULL, total)) return false; // 8-byte CRC64 trailer
    out_size = total;
    return true;
}

bool write_ckpt_file_atomic(const std::filesystem::path& tmp_path,
                            const std::filesystem::path& final_path,
                            const std::filesystem::path& v1_dir,
                            const DiskCkptParsedHeader& hdr,
                            const std::vector<int32_t>& tokens,
                            const std::vector<float>& final_hidden_0,
                            const std::vector<float>& mtp_h_in_0,
                            const std::vector<uint8_t>& gdn_ple_blob,
                            const std::vector<uint8_t>& qsa_blob,
                            const std::vector<uint8_t>& dflash2_blob,
                            uint64_t* out_file_bytes) {
    uint8_t hdr_buf[128];
    encode_ckpt_header_128(hdr, hdr_buf);

    std::vector<uint8_t> tok_le(tokens.size() * 4ULL);
    for (size_t i = 0; i < tokens.size(); ++i) {
        write_u32_le(tok_le.data() + i * 4ULL, static_cast<uint32_t>(tokens[i]));
    }

    uint64_t crc = 0;
    crc = crc64_ecma_update(crc, hdr_buf, sizeof(hdr_buf));
    if (!tok_le.empty())          crc = crc64_ecma_update(crc, tok_le.data(), tok_le.size());
    if (!final_hidden_0.empty())  crc = crc64_ecma_update(crc, final_hidden_0.data(), final_hidden_0.size() * sizeof(float));
    if (!mtp_h_in_0.empty())      crc = crc64_ecma_update(crc, mtp_h_in_0.data(), mtp_h_in_0.size() * sizeof(float));
    if (!gdn_ple_blob.empty())    crc = crc64_ecma_update(crc, gdn_ple_blob.data(), gdn_ple_blob.size());
    if (!qsa_blob.empty())        crc = crc64_ecma_update(crc, qsa_blob.data(), qsa_blob.size());
    if (!dflash2_blob.empty())    crc = crc64_ecma_update(crc, dflash2_blob.data(), dflash2_blob.size());

    uint8_t crc_buf[8];
    write_u64_le(crc_buf, crc);

    uint64_t total_written = 0;
#ifdef _WIN32
    HANDLE hFile = ::CreateFileW(tmp_path.c_str(), GENERIC_WRITE, 0, nullptr,
                                 CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (hFile == INVALID_HANDLE_VALUE) return false;
    auto write_all = [&](const void* data, size_t len) -> bool {
        const auto* p = static_cast<const uint8_t*>(data);
        size_t off = 0;
        while (off < len) {
            const DWORD chunk = static_cast<DWORD>(std::min<size_t>(len - off, 64ULL << 20));
            DWORD written = 0;
            if (!::WriteFile(hFile, p + off, chunk, &written, nullptr) || written == 0) return false;
            off += written;
        }
        total_written += len;
        return true;
    };
    bool ok = write_all(hdr_buf, sizeof(hdr_buf))
           && (tok_le.empty() || write_all(tok_le.data(), tok_le.size()))
           && (final_hidden_0.empty() || write_all(final_hidden_0.data(), final_hidden_0.size() * sizeof(float)))
           && (mtp_h_in_0.empty() || write_all(mtp_h_in_0.data(), mtp_h_in_0.size() * sizeof(float)))
           && (gdn_ple_blob.empty() || write_all(gdn_ple_blob.data(), gdn_ple_blob.size()))
           && (qsa_blob.empty() || write_all(qsa_blob.data(), qsa_blob.size()))
           && (dflash2_blob.empty() || write_all(dflash2_blob.data(), dflash2_blob.size()))
           && write_all(crc_buf, sizeof(crc_buf));
    if (ok) ok = (::FlushFileBuffers(hFile) != 0);
    ::CloseHandle(hFile);
    if (!ok) {
        std::error_code ec;
        std::filesystem::remove(tmp_path, ec);
        return false;
    }
    if (!::MoveFileExW(tmp_path.c_str(), final_path.c_str(),
                       MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)) {
        std::error_code ec;
        std::filesystem::remove(tmp_path, ec);
        return false;
    }
#else
    const int fd = ::open(tmp_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (fd < 0) return false;
    auto write_all = [&](const void* data, size_t len) -> bool {
        const auto* p = static_cast<const uint8_t*>(data);
        size_t off = 0;
        while (off < len) {
            const ssize_t w = ::write(fd, p + off, len - off);
            if (w < 0) {
                if (errno == EINTR) continue;
                return false;
            }
            if (w == 0) return false;
            off += static_cast<size_t>(w);
        }
        total_written += len;
        return true;
    };
    bool ok = write_all(hdr_buf, sizeof(hdr_buf))
           && (tok_le.empty() || write_all(tok_le.data(), tok_le.size()))
           && (final_hidden_0.empty() || write_all(final_hidden_0.data(), final_hidden_0.size() * sizeof(float)))
           && (mtp_h_in_0.empty() || write_all(mtp_h_in_0.data(), mtp_h_in_0.size() * sizeof(float)))
           && (gdn_ple_blob.empty() || write_all(gdn_ple_blob.data(), gdn_ple_blob.size()))
           && (qsa_blob.empty() || write_all(qsa_blob.data(), qsa_blob.size()))
           && (dflash2_blob.empty() || write_all(dflash2_blob.data(), dflash2_blob.size()))
           && write_all(crc_buf, sizeof(crc_buf));
    if (ok) {
#ifdef __APPLE__
        if (::fsync(fd) != 0) ok = false;
#else
        if (::fdatasync(fd) != 0) ok = false;
#endif
#if defined(POSIX_FADV_DONTNEED)
        (void)::posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
#endif
    }
    ::close(fd);
    if (!ok) {
        ::unlink(tmp_path.c_str());
        return false;
    }
    if (::rename(tmp_path.c_str(), final_path.c_str()) != 0) {
        ::unlink(tmp_path.c_str());
        return false;
    }
    const int dfd = ::open(v1_dir.c_str(), O_RDONLY | O_DIRECTORY);
    if (dfd >= 0) {
        (void)::fsync(dfd);
        ::close(dfd);
    }
#endif
    if (out_file_bytes) *out_file_bytes = total_written;
    return true;
}

bool read_ckpt_header_and_tokens(const std::filesystem::path& path,
                                 const std::array<uint8_t, 32>& expected_compat,
                                 DiskCkptParsedHeader& out_hdr,
                                 std::vector<int32_t>& out_tokens,
                                 uint64_t& out_file_size) {
    std::error_code ec;
    const uint64_t fsz = std::filesystem::file_size(path, ec);
    if (ec || fsz < kDiskCkptHeaderBytes + 8ULL) return false;

    FILE* f = std::fopen(path.string().c_str(), "rb");
    if (!f) return false;
    uint8_t hdr_buf[128];
    const size_t nh = std::fread(hdr_buf, 1, sizeof(hdr_buf), f);
    if (nh != sizeof(hdr_buf)) {
        std::fclose(f);
        return false;
    }
    if (!decode_ckpt_header_128(hdr_buf, out_hdr)) {
        std::fclose(f);
        return false;
    }
    if (std::memcmp(out_hdr.compat_hash.data(), expected_compat.data(), 32) != 0) {
        std::fclose(f);
        return false;
    }
    uint64_t exp_sz = 0;
    if (!ckpt_expected_file_size(out_hdr, exp_sz) || exp_sz != fsz) {
        std::fclose(f);
        return false;
    }
    std::vector<uint8_t> tok_raw(static_cast<size_t>(out_hdr.n_tokens) * 4ULL);
    if (std::fread(tok_raw.data(), 1, tok_raw.size(), f) != tok_raw.size()) {
        std::fclose(f);
        return false;
    }
    std::fclose(f);
    out_tokens.resize(out_hdr.n_tokens);
    for (uint32_t i = 0; i < out_hdr.n_tokens; ++i) {
        out_tokens[i] = static_cast<int32_t>(read_u32_le(tok_raw.data() + static_cast<size_t>(i) * 4ULL));
    }
    out_file_size = fsz;
    return true;
}

bool read_ckpt_full_verified(const std::filesystem::path& path,
                             const std::array<uint8_t, 32>& expected_compat,
                             DiskCkptParsedHeader& out_hdr,
                             std::vector<int32_t>& out_tokens,
                             std::vector<float>& out_final_hidden,
                             std::vector<float>& out_mtp_h_in,
                             std::vector<uint8_t>& out_gdn_ple,
                             std::vector<uint8_t>& out_qsa,
                             std::vector<uint8_t>& out_dflash2,
                             std::string* out_err) {
    auto fail = [&](const char* msg) -> bool {
        if (out_err) *out_err = msg;
        return false;
    };
    std::error_code ec;
    const uint64_t fsz = std::filesystem::file_size(path, ec);
    if (ec || fsz < kDiskCkptHeaderBytes + 8ULL) return fail("file missing or truncated");

#ifdef _WIN32
    HANDLE hFile = ::CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr,
                                 OPEN_EXISTING, FILE_FLAG_SEQUENTIAL_SCAN, nullptr);
    if (hFile == INVALID_HANDLE_VALUE) return fail("open failed");
    auto read_all = [&](void* dst, size_t len) -> bool {
        auto* p = static_cast<uint8_t*>(dst);
        size_t off = 0;
        while (off < len) {
            const DWORD chunk = static_cast<DWORD>(std::min<size_t>(len - off, 64ULL << 20));
            DWORD got = 0;
            if (!::ReadFile(hFile, p + off, chunk, &got, nullptr) || got == 0) return false;
            off += got;
        }
        return true;
    };
    auto close_file = [&]() { ::CloseHandle(hFile); };
#else
    const int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) return fail("open failed");
    auto read_all = [&](void* dst, size_t len) -> bool {
        auto* p = static_cast<uint8_t*>(dst);
        size_t off = 0;
        while (off < len) {
            const ssize_t r = ::read(fd, p + off, len - off);
            if (r < 0) {
                if (errno == EINTR) continue;
                return false;
            }
            if (r == 0) return false;
            off += static_cast<size_t>(r);
        }
        return true;
    };
    auto close_file = [&]() {
#if defined(POSIX_FADV_DONTNEED)
        (void)::posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
#endif
        ::close(fd);
    };
#endif

    uint8_t hdr_buf[128];
    if (!read_all(hdr_buf, sizeof(hdr_buf))) { close_file(); return fail("header read failed"); }
    if (!decode_ckpt_header_128(hdr_buf, out_hdr)) { close_file(); return fail("bad magic/version"); }
    if (std::memcmp(out_hdr.compat_hash.data(), expected_compat.data(), 32) != 0) {
        close_file();
        return fail("compat_hash mismatch");
    }
    uint64_t exp_sz = 0;
    if (!ckpt_expected_file_size(out_hdr, exp_sz) || exp_sz != fsz) {
        close_file();
        return fail("file size mismatch");
    }
    if ((out_hdr.final_hidden_bytes % sizeof(float)) != 0 ||
        (out_hdr.mtp_h_in_bytes % sizeof(float)) != 0) {
        close_file();
        return fail("unaligned float state size");
    }

    std::vector<uint8_t> tok_raw(static_cast<size_t>(out_hdr.n_tokens) * 4ULL);
    out_final_hidden.resize(out_hdr.final_hidden_bytes / sizeof(float));
    out_mtp_h_in.resize(out_hdr.mtp_h_in_bytes / sizeof(float));
    out_gdn_ple.resize(static_cast<size_t>(out_hdr.gdn_ple_bytes));
    out_qsa.resize(static_cast<size_t>(out_hdr.qsa_bytes));
    out_dflash2.resize(static_cast<size_t>(out_hdr.dflash2_bytes));

    uint8_t crc_buf[8];
    const bool read_ok = read_all(tok_raw.data(), tok_raw.size())
                      && (out_hdr.final_hidden_bytes == 0 || read_all(out_final_hidden.data(), out_hdr.final_hidden_bytes))
                      && (out_hdr.mtp_h_in_bytes == 0 || read_all(out_mtp_h_in.data(), out_hdr.mtp_h_in_bytes))
                      && (out_hdr.gdn_ple_bytes == 0 || read_all(out_gdn_ple.data(), static_cast<size_t>(out_hdr.gdn_ple_bytes)))
                      && (out_hdr.qsa_bytes == 0 || read_all(out_qsa.data(), static_cast<size_t>(out_hdr.qsa_bytes)))
                      && (out_hdr.dflash2_bytes == 0 || read_all(out_dflash2.data(), static_cast<size_t>(out_hdr.dflash2_bytes)))
                      && read_all(crc_buf, sizeof(crc_buf));
    close_file();
    if (!read_ok) return fail("payload read failed");

    uint64_t calc_crc = 0;
    calc_crc = crc64_ecma_update(calc_crc, hdr_buf, sizeof(hdr_buf));
    if (!tok_raw.empty())          calc_crc = crc64_ecma_update(calc_crc, tok_raw.data(), tok_raw.size());
    if (!out_final_hidden.empty()) calc_crc = crc64_ecma_update(calc_crc, out_final_hidden.data(), out_hdr.final_hidden_bytes);
    if (!out_mtp_h_in.empty())     calc_crc = crc64_ecma_update(calc_crc, out_mtp_h_in.data(), out_hdr.mtp_h_in_bytes);
    if (!out_gdn_ple.empty())      calc_crc = crc64_ecma_update(calc_crc, out_gdn_ple.data(), out_gdn_ple.size());
    if (!out_qsa.empty())          calc_crc = crc64_ecma_update(calc_crc, out_qsa.data(), out_qsa.size());
    if (!out_dflash2.empty())      calc_crc = crc64_ecma_update(calc_crc, out_dflash2.data(), out_dflash2.size());

    const uint64_t expected_crc = read_u64_le(crc_buf);
    if (calc_crc != expected_crc) return fail("CRC64 mismatch");

    out_tokens.resize(out_hdr.n_tokens);
    for (uint32_t i = 0; i < out_hdr.n_tokens; ++i) {
        out_tokens[i] = static_cast<int32_t>(read_u32_le(tok_raw.data() + static_cast<size_t>(i) * 4ULL));
    }
    return true;
}

uint64_t ckpt_token_hash64(const std::vector<int32_t>& tokens, uint8_t steer_tag) noexcept {
    Sha256Stream sh;
    sh.update_pod(steer_tag);
    const uint32_t n = static_cast<uint32_t>(tokens.size());
    sh.update_pod(n);
    if (!tokens.empty()) sh.update(tokens.data(), tokens.size() * sizeof(int32_t));
    const auto digest = sh.finish();
    return read_u64_le(digest.data());
}

size_t utf8_incomplete_tail(const std::string& s) noexcept {
    const size_t n = s.size();
    if (n == 0) return 0;
    const size_t max_back = std::min<size_t>(n, 3);
    for (size_t back = 1; back <= max_back; ++back) {
        const unsigned char b = static_cast<unsigned char>(s[n - back]);
        if ((b & 0xC0u) == 0x80u) continue;
        size_t need = 1;
        if (b >= 0xC2u && b <= 0xDFu)      need = 2;
        else if (b >= 0xE0u && b <= 0xEFu) need = 3;
        else if (b >= 0xF0u && b <= 0xF4u) need = 4;
        else return 0;
        return (back < need) ? back : 0;
    }
    return 0;
}

} // namespace

bool align_tokens_to_candidate(const Qwen4Tokenizer& tok,
                               std::vector<int32_t>& prompt_tokens,
                               const std::vector<int32_t>& candidate,
                               int32_t max_ctx_limit) {
    const size_t n = prompt_tokens.size();
    const size_t m = candidate.size();
    if (n < 16 || m < 16) return false;

    size_t common = 0;
    const size_t lim = std::min(n, m);
    while (common < lim && prompt_tokens[common] == candidate[common]) {
        ++common;
    }
    if (common < 16 || common >= n || common >= m) return false;

    // Incrementally decode only from `common` onward until the decoded UTF-8 byte streams diverge
    std::string sc;
    std::string sp;
    size_t ic = common;
    size_t ip = common;
    size_t text_pos = 0;
    std::vector<std::pair<size_t, size_t>> cand_boundaries; // (end_token_idx, byte_len)
    cand_boundaries.reserve(64);

    while (true) {
        while (text_pos >= sc.size() && ic < m) {
            const size_t prev_sz = sc.size();
            sc += tok.decode_token(candidate[ic], /*skip_special=*/false);
            ++ic;
            if (sc.size() > prev_sz) {
                cand_boundaries.emplace_back(ic, sc.size());
            }
        }
        while (text_pos >= sp.size() && ip < n) {
            sp += tok.decode_token(prompt_tokens[ip], /*skip_special=*/false);
            ++ip;
        }
        const size_t avail = std::min(sc.size(), sp.size());
        if (text_pos >= avail) break;
        while (text_pos < avail && sc[text_pos] == sp[text_pos]) {
            ++text_pos;
        }
        if (text_pos < avail) break; // diverged!
    }

    if (text_pos == 0) return false;

    // Pick the furthest candidate token boundary `<= text_pos` that lands on a clean UTF-8 boundary
    // and does not bisect an unclosed `<|...` special token in the remaining prompt tail.
    size_t best_end = 0;
    size_t best_bytes = 0;
    for (auto it = cand_boundaries.rbegin(); it != cand_boundaries.rend(); ++it) {
        const size_t end_idx = it->first;
        const size_t bytes   = it->second;
        if (bytes > text_pos || end_idx <= common) continue;
        if (utf8_incomplete_tail(sc.substr(0, bytes)) != 0) continue;
        // Avoid splitting right before a closing `|>` of a special token
        bool splits_special = false;
        const size_t lookback = std::min<size_t>(bytes, 24);
        const size_t lt_pos = sc.rfind("<|", bytes - 1);
        if (lt_pos != std::string::npos && lt_pos >= bytes - lookback) {
            if (sc.find("|>", lt_pos) >= bytes) {
                splits_special = true;
            }
        }
        if (splits_special) continue;
        best_end   = end_idx;
        best_bytes = bytes;
        break;
    }

    if (best_end <= common || best_bytes == 0) return false;

    std::string rem_text;
    if (best_bytes < sp.size()) {
        rem_text.assign(sp.data() + best_bytes, sp.size() - best_bytes);
    }
    if (ip < n) {
        rem_text += tok.decode(prompt_tokens.data() + ip, n - ip, /*skip_special=*/false);
    }

    std::vector<int32_t> tail_ids;
    if (!rem_text.empty()) {
        tail_ids = tok.encode(rem_text, /*parse_special=*/true);
    }
    const size_t new_len = best_end + tail_ids.size();
    if (max_ctx_limit > 0 && new_len >= static_cast<size_t>(max_ctx_limit)) return false;

    std::vector<int32_t> aligned;
    aligned.reserve(new_len);
    aligned.insert(aligned.end(), candidate.begin(), candidate.begin() + static_cast<std::ptrdiff_t>(best_end));
    aligned.insert(aligned.end(), tail_ids.begin(), tail_ids.end());
    prompt_tokens = std::move(aligned);
    return true;
}

int32_t Qwen4Runner::current_pos() const {
    return nemochonk_ ? nemochonk_->current_pos() : cur_pos_;
}
void Qwen4Runner::set_current_pos(int32_t p) {
    if (nemochonk_) nemochonk_->set_current_pos(p);
    cur_pos_ = p;
}
int32_t Qwen4Runner::mtp_kv_pos() const {
    return nemochonk_ ? nemochonk_->mtp_kv_pos() : mtp_kv_pos_;
}
void Qwen4Runner::set_mtp_kv_pos(int32_t p) {
    if (nemochonk_) nemochonk_->set_mtp_kv_pos(p);
    mtp_kv_pos_ = p;
}

Qwen4Runner::~Qwen4Runner() {
    destroy();
}

bool Qwen4Runner::init(const RuntimeOptions& opts,
                       const std::string& trunk_gguf_path,
                       std::string* err) {
    destroy();
    opts_ = opts;
    model_path_ = trunk_gguf_path;

#if !STRIX_HAS_VULKAN
    (void)trunk_gguf_path;
    if (err) *err = "Vulkan backend disabled (STRIX_HAS_VULKAN=0)";
    return false;
#else
    if (!rt_.init(opts_.device_ordinal, err)) {
        return false;
    }

    {
        GgufArchive arch_probe;
        if (arch_probe.open(trunk_gguf_path, err)) {
            const std::string arch = arch_probe.get_str("general.architecture");
            if (arch == "nemochonk") {
                opts_.use_tree_mtp = false; // Nemochonk uses chain verify + STRIXM5 MoE
                if (opts_.mtp_depth <= 0) opts_.mtp_depth = 1;
                const std::string shader_dir = opts_.shader_dir.empty()
                    ? std::string(STRIX_DEFAULT_SHADER_DIR)
                    : opts_.shader_dir;
                if (!vk_.init(&rt_, shader_dir, err) || !tokenizer_.init(arch_probe, err)) {
                    arch_probe.close();
                    destroy();
                    return false;
                }
                arch_probe.close();

                nemochonk_ = std::make_unique<NemochonkRunner>();
                if (!nemochonk_->init(opts_, trunk_gguf_path, tokenizer_, rt_, vk_, scratch_, weights_.cfg, err)) {
                    destroy();
                    return false;
                }
                weights_.has_mtp_layer = true;
                cur_pos_ = 0;
                mtp_kv_pos_ = 0;
                active_kv_tokens_.clear();
                initialized_ = true;
                return true;
            }
            arch_probe.close();
        }
    }

    if (opts_.mtp_depth <= 0) opts_.mtp_depth = 2;
    if (!load_qwen4_weights(rt_, trunk_gguf_path, opts_, weights_, err)) {
        destroy();
        return false;
    }

    // Optional external GGUF override for blk.40.* MTP weights (e.g. external fine-tuned MTP rollout patch)
    if (!mtp_override_path_.empty()) {
        GgufArchive ov_arch;
        if (!ov_arch.open(mtp_override_path_, err)) {
            destroy();
            return false;
        }
        const std::string pfx_main = "blk." + std::to_string(weights_.cfg.n_layers) + ".";
        const std::string pfx_alt  = "blk.0.";
        int32_t replaced = 0;

        auto maybe_override = [&](TensorRef& dst, const char* suffix) -> bool {
            const GgufTensorInfo* ti = ov_arch.find_tensor(pfx_main + suffix);
            if (!ti) ti = ov_arch.find_tensor(pfx_alt + suffix);
            if (!ti) return true;
            VkBufferRef buf = weights_.weight_arena.alloc_copy(ti->host_ptr, ti->byte_size, 256);
            if (!buf.valid()) {
                if (err) *err = std::string("GPU allocation failed for MTP override tensor: ") + suffix;
                return false;
            }
            dst.bda      = buf.bda;
            dst.host_ptr = buf.host_ptr;
            dst.type     = ti->type;
            for (int d = 0; d < 4; ++d) dst.ne[d] = static_cast<uint32_t>(ti->ne[d]);
            dst.bytes    = ti->byte_size;
            ++replaced;
            return true;
        };

        auto& lw = weights_.mtp_layer;
        lw.layer_idx    = weights_.cfg.n_layers;
        lw.is_recurrent = false;
        lw.has_ple      = false;
        lw.gdn_slot     = -1;
        lw.qsa_slot     = weights_.n_qsa_layers;

        bool ok = true;
        ok = ok && maybe_override(lw.hc_attn_norm,        "hc_attn_norm.weight");
        ok = ok && maybe_override(lw.hc_attn_down_inject, "hc_attn_down_inject.weight");
        ok = ok && maybe_override(lw.hc_attn_down,        "hc_attn_down.weight");
        ok = ok && maybe_override(lw.hc_attn_inject,      "hc_attn_inject.weight");
        ok = ok && maybe_override(lw.hc_attn_up,          "hc_attn_up.weight");
        ok = ok && maybe_override(lw.hc_ffn_norm,         "hc_ffn_norm.weight");
        ok = ok && maybe_override(lw.hc_ffn_down_inject,  "hc_ffn_down_inject.weight");
        ok = ok && maybe_override(lw.hc_ffn_down,         "hc_ffn_down.weight");
        ok = ok && maybe_override(lw.hc_ffn_inject,       "hc_ffn_inject.weight");
        ok = ok && maybe_override(lw.hc_ffn_up,           "hc_ffn_up.weight");
        ok = ok && maybe_override(lw.attn_q,              "attn_q.weight");
        ok = ok && maybe_override(lw.attn_k,              "attn_k.weight");
        ok = ok && maybe_override(lw.attn_v,              "attn_v.weight");
        ok = ok && maybe_override(lw.attn_output,         "attn_output.weight");
        ok = ok && maybe_override(lw.attn_q_norm,         "attn_q_norm.weight");
        ok = ok && maybe_override(lw.attn_k_norm,         "attn_k_norm.weight");
        ok = ok && maybe_override(lw.idx_q_proj,          "indexer.q_proj.weight");
        ok = ok && maybe_override(lw.idx_k_proj,          "indexer.k_proj.weight");
        ok = ok && maybe_override(lw.idx_q_norm,          "indexer.q_norm.weight");
        ok = ok && maybe_override(lw.idx_k_norm,          "indexer.k_norm.weight");
        ok = ok && maybe_override(lw.ffn_gate_inp,        "ffn_gate_inp.weight");
        ok = ok && maybe_override(lw.ffn_gate_exps,       "ffn_gate_exps.weight");
        ok = ok && maybe_override(lw.ffn_up_exps,         "ffn_up_exps.weight");
        ok = ok && maybe_override(lw.ffn_down_exps,       "ffn_down_exps.weight");
        ok = ok && maybe_override(lw.ffn_gate_inp_shexp,  "ffn_gate_inp_shexp.weight");
        ok = ok && maybe_override(lw.ffn_gate_shexp,      "ffn_gate_shexp.weight");
        ok = ok && maybe_override(lw.ffn_up_shexp,        "ffn_up_shexp.weight");
        ok = ok && maybe_override(lw.ffn_down_shexp,      "ffn_down_shexp.weight");
        ok = ok && maybe_override(lw.nextn_eh_proj,       "nextn.eh_proj.weight");
        ok = ok && maybe_override(lw.nextn_enorm,         "nextn.enorm.weight");
        ok = ok && maybe_override(lw.nextn_hnorm,         "nextn.hnorm.weight");
        ok = ok && maybe_override(lw.nextn_hc_head_norm,  "nextn.hc_head_norm.weight");
        ok = ok && maybe_override(lw.nextn_hc_head_down,  "nextn.hc_head_down.weight");
        ok = ok && maybe_override(lw.nextn_hc_head_up,    "nextn.hc_head_up.weight");
        if (!ok) {
            destroy();
            return false;
        }
        if (lw.ffn_gate_exps.valid()) {
            lw.gate_exp_stride = static_cast<uint64_t>(weights_.cfg.moe_ffn) * ggml_row_bytes(lw.ffn_gate_exps.type, weights_.cfg.d_model);
        }
        if (lw.ffn_up_exps.valid()) {
            lw.up_exp_stride   = static_cast<uint64_t>(weights_.cfg.moe_ffn) * ggml_row_bytes(lw.ffn_up_exps.type, weights_.cfg.d_model);
        }
        if (lw.ffn_down_exps.valid()) {
            lw.down_exp_stride = static_cast<uint64_t>(weights_.cfg.d_model) * ggml_row_bytes(lw.ffn_down_exps.type, weights_.cfg.moe_ffn);
        }
        if (lw.nextn_eh_proj.valid() && lw.attn_q.valid() && lw.ffn_gate_exps.valid()) {
            weights_.has_mtp_layer = true;
            weights_.cfg.has_mtp   = true;
        }
        std::fprintf(stderr, "[strix] MTP override loaded: %s (%d tensors replaced on blk.%d)\n",
                     mtp_override_path_.c_str(), replaced, weights_.cfg.n_layers);
    }

    // Auto-detect Tier 2 Hadamard rotation metadata from GGUF (explicit per-site GGUF KV takes precedence over CLI --hadamard!)
    {
        const bool gguf_had = weights_.archive.get_bool("strix.hadamard", false);
        hadamard_attn_   = weights_.archive.has_kv("strix.hadamard_attn")
            ? weights_.archive.get_bool("strix.hadamard_attn", false)
            : (opts_.use_hadamard_tier2 || gguf_had);
        hadamard_moe_in_ = weights_.archive.has_kv("strix.hadamard_moe_in")
            ? weights_.archive.get_bool("strix.hadamard_moe_in", false)
            : (opts_.use_hadamard_tier2 || gguf_had);
        if (hadamard_attn_ || hadamard_moe_in_) {
            opts_.use_hadamard_tier2 = true;
        }
    }

    if (!alloc_qwen4_scratch(rt_, weights_.cfg, opts_, scratch_, err)) {
        destroy();
        return false;
    }

    const std::string shader_dir = opts_.shader_dir.empty()
        ? std::string(STRIX_DEFAULT_SHADER_DIR)
        : opts_.shader_dir;
    if (!vk_.init(&rt_, shader_dir, err)) {
        destroy();
        return false;
    }

    if (!tokenizer_.init(weights_.archive, err)) {
        destroy();
        return false;
    }

    // Initialize PLE 3-gram Engram engine if engram shard was attached
    if (weights_.archive.find_tensor("per_layer_token_embd.weight") != nullptr) {
        std::string ple_err;
        if (!ple_.init(weights_.archive, weights_.cfg.ple, &ple_err)) {
            std::fprintf(stderr, "[strix] WARN: PLE init failed (%s) — continuing without PLE\n", ple_err.c_str());
        }
    }

    // Load optional 16K Q4_K shortlist sidecar for ultra-fast MTP drafting
    if (!opts_.shortlist_path.empty()) {
        std::string sl_err;
        if (!shortlist_.load(rt_, opts_.shortlist_path, &sl_err)) {
            std::fprintf(stderr, "[strix] WARN: Shortlist load failed (%s) — MTP will use full lm_head\n", sl_err.c_str());
        }
    }

    // Load optional CSV-SVD exact branch-and-bound sidecar
    if (!opts_.csv_svd_path.empty() && opts_.use_csv_svd) {
        std::string csv_err;
        if (!csv_svd_.load(opts_.csv_svd_path, &csv_err)) {
            std::fprintf(stderr, "[strix] WARN: CSV-SVD load failed (%s) — using full lm_head\n", csv_err.c_str());
        }
    }

    // Initialize optional ExactBitHead (DP4A primary, FP32 fallback) for greedy Q8_0 lm_head
    if (opts_.use_exact_bithead) {
#if STRIX_HAS_VULKAN
        if (weights_.output.type != GgmlType::Q8_0 || !weights_.output.host_ptr) {
            std::fprintf(stderr, "[strix] WARN: --exact-bithead requested, but output.weight is type=%d (requires host-mapped Q8_0) — using full lm_head\n",
                         static_cast<int>(weights_.output.type));
        } else {
            const uint32_t dim   = static_cast<uint32_t>(weights_.cfg.d_model);
            const uint32_t vocab = static_cast<uint32_t>(weights_.cfg.vocab_size);
            const uint32_t n_cal = std::min<uint32_t>(64u, vocab);
            const uint32_t nb32  = dim / ExactBitHeadConfig::kBlockSize;
            const uint8_t* w8    = static_cast<const uint8_t*>(weights_.output.host_ptr);
            std::vector<float> cal_buf(static_cast<size_t>(n_cal) * dim, 0.0f);
            for (uint32_t r = 0; r < n_cal; ++r) {
                const uint8_t* row = w8 + static_cast<size_t>(r) * nb32 * 34ULL;
                float* dst = cal_buf.data() + static_cast<size_t>(r) * dim;
                for (uint32_t b = 0; b < nb32; ++b) {
                    uint16_t dh = 0;
                    std::memcpy(&dh, row + static_cast<size_t>(b) * 34ULL, 2);
                    const uint32_t e = (dh >> 10) & 0x1Fu, m = dh & 0x3FFu, s = (dh >> 15) & 1u;
                    uint32_t f = (e == 0u) ? 0u : ((e == 31u) ? (0x7F800000u | (m << 13)) : (((e + 112u) << 23) | (m << 13)));
                    f |= (s << 31);
                    float d = 0.0f;
                    std::memcpy(&d, &f, 4);
                    const auto* qs = reinterpret_cast<const int8_t*>(row + static_cast<size_t>(b) * 34ULL + 2ULL);
                    for (uint32_t j = 0; j < 32u; ++j) dst[b * 32u + j] = d * static_cast<float>(qs[j]);
                }
            }
            const auto out_idx = ExactBitHeadIndex::calibrate_sink_channels(
                cal_buf.data(), n_cal, dim, ExactBitHeadConfig::kNumOutliers);
            std::string eb_err;
            const std::string sdir = opts_.shader_dir.empty() ? std::string(STRIX_DEFAULT_SHADER_DIR) : opts_.shader_dir;
            if (exact_bithead_idx_.pack_q8_0(w8, vocab, dim, out_idx, &eb_err)) {
                if (rt_.caps().has_dp4a && exact_bithead_dp4a_.init(&rt_, exact_bithead_idx_, sdir, 2048u, &eb_err)) {
                    exact_bithead_ready_ = true;
                    exact_bithead_use_dp4a_ = true;
                    std::printf("[strix] ExactBitHeadDp4aVk enabled for greedy Q8_0 lm_head (V=%u, K=%u)\n", vocab, dim);
                } else if (exact_bithead_fp32_.init(&rt_, exact_bithead_idx_, sdir, 2048u, &eb_err)) {
                    exact_bithead_ready_ = true;
                    exact_bithead_use_dp4a_ = false;
                    std::printf("[strix] ExactBitHeadVk (FP32 fallback) enabled for greedy Q8_0 lm_head (V=%u, K=%u)\n", vocab, dim);
                } else {
                    std::fprintf(stderr, "[strix] WARN: ExactBitHead init failed (%s) — using full lm_head\n", eb_err.c_str());
                }
            } else {
                std::fprintf(stderr, "[strix] WARN: ExactBitHead pack_q8_0 failed (%s) — using full lm_head\n", eb_err.c_str());
            }
        }
#else
        std::fprintf(stderr, "[strix] WARN: --exact-bithead requires Vulkan build — using full lm_head\n");
#endif
    }

    work_cb_        = rt_.alloc_command_buffer();
    single_cb_      = rt_.alloc_command_buffer();
    single_nolm_cb_ = rt_.alloc_command_buffer();
    for (int i = 0; i < kMaxPreRecVerifyK - 1; ++i) {
        verify_cb_[i] = rt_.alloc_command_buffer();
    }
    for (int i = 0; i < 4; ++i) {
        mtp_cb_cache_[i] = {};
        mtp_cb_cache_[i].cb = rt_.alloc_command_buffer();
    }

    const int32_t n_gdn = weights_.n_gdn_layers;
    ple_conv_backup_.resize(9ULL * 8192ULL, 0.0f);
    gdn_conv_backup_.resize(static_cast<size_t>(n_gdn) * 3ULL * 8192ULL, 0.0f);
    qsa_k_tmp_.resize(static_cast<size_t>(weights_.cfg.max_verify_k) * weights_.cfg.qsa_kv_stride_bytes());
    qsa_v_tmp_.resize(qsa_k_tmp_.size());
    qsa_idx_tmp_.resize(static_cast<size_t>(weights_.cfg.max_verify_k) * weights_.cfg.idx_head_dim);
    cpu_shortlist_logits_.resize(16384);

    // Initialize Tiered Multi-Slot Prefix State Cache (up to 6 hot VRAM slots + Host-RAM spillover!)
    {
        auto align256 = [](size_t n) -> size_t { return (n + 255ULL) & ~255ULL; };
        ple_conv_floats_ = scratch_.ple_conv_hist.valid()
            ? static_cast<uint32_t>(scratch_.ple_conv_hist.size / sizeof(float)) : 0u;
        gdn_conv_floats_ = (n_gdn > 0 && scratch_.gdn_conv_state[0].valid())
            ? static_cast<uint32_t>(scratch_.gdn_conv_state[0].size / sizeof(float)) : 0u;
        gdn_rec_floats_  = (n_gdn > 0 && scratch_.gdn_rec_state[0].valid())
            ? static_cast<uint32_t>(scratch_.gdn_rec_state[0].size / sizeof(float)) : 0u;

        size_t slot_bytes = 0;
        slot_bytes += align256(static_cast<size_t>(ple_conv_floats_) * sizeof(float));
        slot_bytes += static_cast<size_t>(n_gdn) * align256(static_cast<size_t>(gdn_conv_floats_) * sizeof(float));
        slot_bytes += static_cast<size_t>(n_gdn) * align256(static_cast<size_t>(gdn_rec_floats_) * sizeof(float));
        prefix_slot_bytes_ = align256(slot_bytes);

        // Precompute per-layer offsets inside each slot's lazy QSA + MTP KV & Lightning Indexer backup buffer
        const size_t n_qsa_total = scratch_.k_cache.size(); // 10 trunk + 1 MTP blk.40 = 11
        qsa_k_off_.assign(n_qsa_total, 0);
        qsa_v_off_.assign(n_qsa_total, 0);
        qsa_raw_off_.assign(n_qsa_total, 0);
        qsa_pool_off_.assign(n_qsa_total, 0);
        size_t qoff = 0;
        for (size_t q = 0; q < n_qsa_total; ++q) {
            qsa_k_off_[q]    = qoff; qoff += align256(scratch_.k_cache[q].size);
            qsa_v_off_[q]    = qoff; qoff += align256(scratch_.v_cache[q].size);
            qsa_raw_off_[q]  = qoff; qoff += align256(scratch_.idx_k_raw_cache[q].size);
            qsa_pool_off_[q] = qoff; qoff += align256(scratch_.idx_k_pool_cache[q].size);
        }
        prefix_qsa_bytes_ = align256(qoff);

        // Memory-aware hot VRAM slot count:
        // On discrete <=16 GiB GPUs (e.g. RTX 3060 12 GB), back the single prefix cache slot in
        // host-pinned DMA RAM (prefix_host_pinned_=true), reclaiming ~553 MiB of DEVICE_LOCAL VRAM
        // for lossless Tier-0 experts while keeping full multi-turn prefix caching (~2 ms PCIe DMA).
        prefix_host_pinned_ = (!rt_.caps().is_unified_memory &&
                               rt_.caps().device_local_bytes > 0ULL &&
                               rt_.caps().device_local_bytes <= (16ULL << 30));
        if (prefix_host_pinned_) {
            prefix_max_slots_ = 1;
        } else if (rt_.caps().device_local_bytes >= (48ULL << 30) && prefix_qsa_bytes_ <= (1ULL << 30)) {
            prefix_max_slots_ = 6;
        } else if (rt_.caps().device_local_bytes >= (48ULL << 30) || prefix_qsa_bytes_ <= (2ULL << 30)) {
            prefix_max_slots_ = 4;
        } else if (prefix_qsa_bytes_ <= (4ULL << 30)) {
            prefix_max_slots_ = 3;
        } else {
            prefix_max_slots_ = 2;
        }
        prefix_max_slots_ = std::min(prefix_max_slots_, kMaxVramPrefixSlots);

        // Generous Host-RAM spillover budget leaving OS headroom
        int32_t ram_mb = opts_.prefix_cache_ram_mb;
        if (ram_mb < 0) {
            if (const char* e = std::getenv("STRIX_PREFIX_RAM_MB")) {
                ram_mb = std::atoi(e);
            }
        }
        if (ram_mb == 0) {
            host_ram_budget_bytes_ = 0;
        } else if (ram_mb > 0) {
            host_ram_budget_bytes_ = static_cast<size_t>(ram_mb) << 20;
        } else {
            const size_t sys_ram = detect_total_system_ram_bytes();
            if (sys_ram > (12ULL << 30)) {
                host_ram_budget_bytes_ = std::min<size_t>(sys_ram / 4, 24ULL << 30);
            } else if (sys_ram > 0) {
                host_ram_budget_bytes_ = sys_ram / 6;
            } else {
                host_ram_budget_bytes_ = 2ULL << 30;
            }
        }
        host_ram_used_bytes_ = 0;

        for (auto& vs : vram_slots_) vs = {};
        for (auto& ck : prefix_ckpts_) ck = {};

        if (prefix_slot_bytes_ > 0) {
            prefix_state_pool_ = rt_.alloc_buffer(prefix_slot_bytes_ * static_cast<size_t>(prefix_max_slots_),
                                                  /*host_cached=*/prefix_host_pinned_,
                                                  /*device_only=*/!prefix_host_pinned_);
            if (prefix_state_pool_.valid()) {
                for (int32_t s = 0; s < prefix_max_slots_; ++s) {
                    vram_slots_[s].ckpt_idx     = -1;
                    vram_slots_[s].gpu_base_bda = prefix_state_pool_.bda + static_cast<uint64_t>(s) * prefix_slot_bytes_;
                }
            }
        }
    }

    if (!opts_.dflash2_gguf_path.empty()) {
        const std::string sdir = opts_.shader_dir.empty() ? std::string(STRIX_DEFAULT_SHADER_DIR) : opts_.shader_dir;
        if (!dflash2_.init(&rt_, &vk_, opts_.dflash2_gguf_path, sdir,
                           weights_.cfg.max_batch, opts_.dflash2_quant_mode, err)) {
            return false;
        }
        dflash2_.configure_caddtree(opts_.dflash2_caddtree,
                                    opts_.dflash2_caddtree_max_nodes,
                                    opts_.dflash2_caddtree_alpha);
    }

    if (dflash2_.valid()) {
        active_drafter_ = &dflash2_;
    } else if (weights_.has_mtp_layer && opts_.use_mtp) {
        active_drafter_ = &mtp_drafter_;
    } else {
        active_drafter_ = &lookup_drafter_;
    }

    if (!init_expert_memory(err)) {
        destroy();
        return false;
    }

    probe_hidden_buf_ = rt_.alloc_buffer(static_cast<size_t>(weights_.cfg.n_layers) * static_cast<size_t>(weights_.cfg.d_model) * sizeof(float), /*host_cached=*/true);
    steer_buf_        = rt_.alloc_buffer(static_cast<size_t>(kMaxSteerLayers * 2) * kSteerSlotBytes, /*host_cached=*/true);
    if (steer_buf_.host_ptr) {
        std::memset(steer_buf_.host_ptr, 0, static_cast<size_t>(kMaxSteerLayers * 2) * kSteerSlotBytes);
    }

    if (std::getenv("STRIX_VK_PROFILE") != nullptr && rt_.caps().timestamp_period_ns > 0.0f) {
        vk_prof_pool_ = rt_.create_timestamp_query_pool(512u);
        if (vk_prof_pool_ != VK_NULL_HANDLE) {
            std::fprintf(stderr, "[strix-vkprof] Hardware VkQueryPool timestamp profiler ACTIVE (period=%.3f ns)\n",
                         rt_.caps().timestamp_period_ns);
        }
    }

    if (opts_.use_prerecorded_cb && weights_.cfg.moe_cpu_layers == 0 &&
        (!expert_mgr_.is_initialized() || gpu_direct_dual_prec_)) {
        record_prerecorded_single_cb();
    }

    // Reclaim upload staging buffer now that static weights/scratch/DFlash2 are loaded.
    rt_.release_staging_buffer();

    compute_compat_hash();
    init_disk_cache();

    initialized_ = true;
    reset();
    return true;
#endif
}

void Qwen4Runner::destroy() {
    release_pending_slab_pins();
    if (dynamic_slab_mode_ && !auto_profile_save_path_.empty() &&
        expert_mgr_.is_initialized() && expert_mgr_.profile_step_count() >= 100) {
        std::string save_err;
        if (expert_mgr_.save_profile(auto_profile_save_path_, &save_err)) {
            std::fprintf(stderr, "[strix-slab] Saved expert routing profile (%lld steps) -> %s\n",
                         static_cast<long long>(expert_mgr_.profile_step_count()),
                         auto_profile_save_path_.c_str());
        }
    }
    auto_profile_save_path_.clear();
    model_path_.clear();
    expert_mgr_.shutdown();
    dynamic_slab_mode_ = false;
    active_drafter_ = nullptr;
    lookup_drafter_.reset();
    mtp_drafter_.reset();
    if (!initialized_ && rt_.device() == VK_NULL_HANDLE && !nemochonk_) return;
    if (rt_.device() != VK_NULL_HANDLE) {
        rt_.wait_idle();
    }
    if (nemochonk_) {
        nemochonk_->destroy();
        nemochonk_.reset();
    }
    dflash2_.destroy();
    exact_bithead_dp4a_.destroy();
    exact_bithead_fp32_.destroy();
    exact_bithead_ready_ = false;
    exact_bithead_use_dp4a_ = false;
    shortlist_.destroy(rt_);
    for (auto& vs : vram_slots_) {
        if (vs.qsa_buf.valid()) {
            rt_.free_buffer(vs.qsa_buf);
        }
        if (vs.dflash2_kv_buf.valid()) {
            rt_.free_buffer(vs.dflash2_kv_buf);
        }
        vs = {};
    }
    if (spill_staging_buf_.valid()) {
        rt_.free_buffer(spill_staging_buf_);
    }
    if (end_state_read_buf_.valid()) {
        rt_.free_buffer(end_state_read_buf_);
    }
    if (prefix_state_pool_.valid()) {
        rt_.free_buffer(prefix_state_pool_);
    }
    if (probe_hidden_buf_.valid()) { rt_.free_buffer(probe_hidden_buf_); }
    if (steer_buf_.valid())        { rt_.free_buffer(steer_buf_); }
    if (scratch_.moe_cpu_xfer.valid()) {
        rt_.free_buffer(scratch_.moe_cpu_xfer);
        scratch_.moe_cpu_xfer = {};
    }
    if (scratch_.moe_slab_descs.valid()) {
        rt_.free_buffer(scratch_.moe_slab_descs);
        scratch_.moe_slab_descs = {};
    }
    if (scratch_.moe_slab_groups.valid()) {
        rt_.free_buffer(scratch_.moe_slab_groups);
        scratch_.moe_slab_groups = {};
    }
    if (scratch_.moe_slab_tok_ranges.valid()) {
        rt_.free_buffer(scratch_.moe_slab_tok_ranges);
        scratch_.moe_slab_tok_ranges = {};
    }
    if (scratch_.moe_slab_cpu_out.valid()) {
        rt_.free_buffer(scratch_.moe_slab_cpu_out);
        scratch_.moe_slab_cpu_out = {};
    }
    if (scratch_.htq2_x_rot.valid()) {
        rt_.free_buffer(scratch_.htq2_x_rot);
        scratch_.htq2_x_rot = {};
    }
    if (scratch_.htq2_mid.valid()) {
        rt_.free_buffer(scratch_.htq2_mid);
        scratch_.htq2_mid = {};
    }
    if (scratch_.htq2_x_q8.valid()) {
        rt_.free_buffer(scratch_.htq2_x_q8);
        scratch_.htq2_x_q8 = {};
    }
    if (scratch_.htq2_partial.valid()) {
        rt_.free_buffer(scratch_.htq2_partial);
        scratch_.htq2_partial = {};
    }
    if (scratch_.htq2_groups.valid()) {
        rt_.free_buffer(scratch_.htq2_groups);
        scratch_.htq2_groups = {};
    }
    if (scratch_.htq2_eora_z.valid()) {
        rt_.free_buffer(scratch_.htq2_eora_z);
        scratch_.htq2_eora_z = {};
    }
    if (flatquant_factors_buf_.valid()) {
        rt_.free_buffer(flatquant_factors_buf_);
        flatquant_factors_buf_ = {};
    }
    if (eora_shared_a_buf_.valid()) {
        rt_.free_buffer(eora_shared_a_buf_);
        eora_shared_a_buf_ = {};
    }
    if (expert_bda_table_buf_.valid()) {
        rt_.free_buffer(expert_bda_table_buf_);
        expert_bda_table_buf_ = {};
    }
    if (expert_hit_counts_buf_.valid()) {
        rt_.free_buffer(expert_hit_counts_buf_);
        expert_hit_counts_buf_ = {};
    }
    gpu_direct_dual_prec_ = false;
    if (!dump_moe_states_path_.empty() && !dump_moe_states_.empty() && weights_.cfg.d_model > 0) {
        std::ofstream ofs(dump_moe_states_path_, std::ios::binary | std::ios::trunc);
        if (ofs) {
            const uint32_t nl = static_cast<uint32_t>(dump_moe_states_.size());
            const uint32_t dim = static_cast<uint32_t>(weights_.cfg.d_model);
            const uint32_t ver = 1u;
            ofs.write("Q4HS", 4);
            ofs.write(reinterpret_cast<const char*>(&ver), 4);
            ofs.write(reinterpret_cast<const char*>(&nl), 4);
            ofs.write(reinterpret_cast<const char*>(&dim), 4);
            for (uint32_t l = 0; l < nl; ++l) {
                const uint32_t ntok = static_cast<uint32_t>(dump_moe_states_[l].size() / dim);
                ofs.write(reinterpret_cast<const char*>(&ntok), 4);
            }
            for (uint32_t l = 0; l < nl; ++l) {
                if (!dump_moe_states_[l].empty()) {
                    ofs.write(reinterpret_cast<const char*>(dump_moe_states_[l].data()),
                              static_cast<std::streamsize>(dump_moe_states_[l].size() * sizeof(uint16_t)));
                }
            }
            std::fprintf(stderr, "[strix-cal] Dumped real MoE hidden states (%u layers, L0=%zu toks) -> %s\n",
                         nl, dump_moe_states_[0].size() / dim, dump_moe_states_path_.c_str());
        }
    }
    dump_moe_states_path_.clear();
    dump_moe_states_.clear();
    has_strixe2_cold_    = false;
    strixe2_cold_layers_ = 0u;
    flatquant_factors_   = {};
    eora_shared_a_       = {};
    htq2_cpu_slice_scratch_.clear();
    htq2_cpu_x_rot_.clear();
    htq2_cpu_mid_.clear();
    clear_prefix_cache();
    {
        std::lock_guard<std::mutex> lk(prefix_meta_mu_);
        disk_index_.clear();
        disk_used_bytes_   = 0;
        disk_budget_bytes_ = 0;
        cache_disk_dir_.clear();
    }
    if (slab_fence_ != VK_NULL_HANDLE)     { rt_.destroy_fence(slab_fence_);           slab_fence_ = VK_NULL_HANDLE; }
    if (vk_prof_pool_ != VK_NULL_HANDLE)   { rt_.destroy_query_pool(vk_prof_pool_);    vk_prof_pool_ = VK_NULL_HANDLE; }
    fate_pred_layer_    = UINT32_MAX;
    fate_pred_exps_.clear();
    fate_pending_layer_ = UINT32_MAX;
    fate_pending_toks_  = 0u;
    fate_pending_h_.clear();
    if (work_cb_ != VK_NULL_HANDLE)        { rt_.free_command_buffer(work_cb_);        work_cb_ = VK_NULL_HANDLE; }
    if (single_cb_ != VK_NULL_HANDLE)      { rt_.free_command_buffer(single_cb_);      single_cb_ = VK_NULL_HANDLE; }
    if (single_nolm_cb_ != VK_NULL_HANDLE) { rt_.free_command_buffer(single_nolm_cb_); single_nolm_cb_ = VK_NULL_HANDLE; }
    for (int i = 0; i < kMaxPreRecVerifyK - 1; ++i) {
        if (verify_cb_[i] != VK_NULL_HANDLE) {
            rt_.free_command_buffer(verify_cb_[i]);
            verify_cb_[i] = VK_NULL_HANDLE;
        }
    }
    for (int i = 0; i < 4; ++i) {
        if (mtp_cb_cache_[i].cb != VK_NULL_HANDLE) {
            rt_.free_command_buffer(mtp_cb_cache_[i].cb);
        }
        mtp_cb_cache_[i] = {};
    }
#if STRIX_HAS_VULKAN
    vk_.destroy();
#endif
    scratch_.state_arena.destroy();
    weights_.weight_arena.destroy();
    ple_.destroy();
    weights_.archive.close();
    rt_.destroy();
    cpu_moe_in_tmp_.clear();
    cpu_moe_out_tmp_.clear();
    cpu_moe_views_.clear();
    single_cb_valid_ = false;
    initialized_     = false;
}

void Qwen4Runner::reset() {
    if (!initialized_) return;
    if (nemochonk_) {
        nemochonk_->reset();
        cur_pos_ = 0;
        mtp_kv_pos_ = 0;
        active_kv_tokens_.clear();
        return;
    }
    // Reset LIVE working state ONLY — keep independent multi-slot GPU prefix backups intact across side-requests!
    reset_qwen4_state(rt_, scratch_);
    ple_.reset();
    shortlist_.reset_dynamic();
    // Between-request zero-sync GPU-Direct Tier-0/Tier-1 hot-swap (GPU is idle, updates BDA table in-place!)
    if (gpu_direct_dual_prec_ && expert_hit_counts_buf_.valid() && expert_hit_counts_buf_.host_ptr &&
        expert_bda_table_buf_.valid() && expert_bda_table_buf_.host_ptr &&
        weights_.cfg.n_layers > 0 && weights_.cfg.n_experts > 0) {
        (void)expert_mgr_.hotswap_gpu_direct_experts(
            static_cast<uint32_t>(weights_.cfg.n_layers),
            static_cast<uint32_t>(weights_.cfg.n_experts),
            static_cast<uint32_t*>(expert_hit_counts_buf_.host_ptr),
            static_cast<uint64_t*>(expert_bda_table_buf_.host_ptr),
            /*max_swaps=*/48u);
    }
    if (dflash2_.valid()) dflash2_.reset();
    lookup_drafter_.reset();
    mtp_drafter_.reset();
    if (active_drafter_) active_drafter_->reset();
    cur_pos_             = 0;
    mtp_kv_pos_          = 0;
    high_water_pos_      = 0;
    active_kv_steer_tag_ = prefix_steer_tag_;
    active_kv_tokens_.clear();
    fate_pred_layer_    = UINT32_MAX;
    fate_pred_exps_.clear();
    fate_pending_layer_ = UINT32_MAX;
    fate_pending_toks_  = 0u;
}

void Qwen4Runner::clear_prefix_cache() {
    if (nemochonk_) {
        nemochonk_->clear_prefix_cache();
        return;
    }
    std::lock_guard<std::mutex> lk(prefix_meta_mu_);
    for (auto& vs : vram_slots_) {
        vs.ckpt_idx = -1;
    }
    for (auto& c : prefix_ckpts_) {
        c.valid           = false;
        c.is_boundary     = false;
        c.has_end_state   = false;
        c.disk_backed     = false;
        c.steer_tag       = 0;
        c.vram_slot       = -1;
        c.hit_count       = 0;
        c.lru_tick        = 0;
        c.mtp_kv_pos      = 0;
        c.argmax_tok      = 0;
        c.tokens.clear();
        c.final_hidden_0.clear();
        c.mtp_h_in_0.clear();
        c.disk_filename.clear();
        free_host_spill(c);
    }
    host_ram_used_bytes_ = 0;
}

size_t Qwen4Runner::prefix_cache_allocated_bytes() const {
    size_t total = prefix_state_pool_.valid() ? prefix_state_pool_.size : 0;
    for (const auto& vs : vram_slots_) {
        if (vs.qsa_buf.valid()) total += vs.qsa_buf.size;
        if (vs.dflash2_kv_buf.valid()) total += vs.dflash2_kv_buf.size;
    }
    if (spill_staging_buf_.valid()) total += spill_staging_buf_.size;
    total += host_ram_used_bytes_;
    return total;
}

void Qwen4Runner::free_host_spill(PrefixCheckpoint& ckpt) {
    if (ckpt.host_spill.valid) {
        const size_t sz = ckpt.host_spill.total_bytes();
        host_ram_used_bytes_ = (host_ram_used_bytes_ >= sz) ? (host_ram_used_bytes_ - sz) : 0;
    }
    ckpt.host_spill.valid      = false;
    ckpt.host_spill.qsa_kv_len = 0;
    std::vector<uint8_t>().swap(ckpt.host_spill.gdn_ple_blob);
    std::vector<uint8_t>().swap(ckpt.host_spill.qsa_blob);
    std::vector<uint8_t>().swap(ckpt.host_spill.dflash2_blob);
}

namespace {

struct GpuCopySeg {
    VkBuffer buf   = VK_NULL_HANDLE;
    size_t   off   = 0;
    size_t   bytes = 0;
};

bool ensure_spill_staging(VkRuntime& rt, VkBufferRef& staging) {
    if (staging.valid() && staging.host_ptr) return true;
    staging = rt.alloc_buffer(64ULL * 1024ULL * 1024ULL, /*host_cached=*/true, /*device_only=*/false);
    if (!staging.valid() || !staging.host_ptr) {
        if (staging.valid()) rt.free_buffer(staging);
        staging = rt.alloc_buffer(16ULL * 1024ULL * 1024ULL, /*host_cached=*/true, /*device_only=*/false);
    }
    if (!staging.valid() || !staging.host_ptr) {
        if (staging.valid()) rt.free_buffer(staging);
        return false;
    }
    return true;
}

bool copy_gpu_segs_to_host(VkRuntime& rt,
                           VkCommandBuffer cb,
                           VkBufferRef& staging,
                           const std::vector<GpuCopySeg>& segs,
                           std::vector<uint8_t>& out) {
#if !STRIX_HAS_VULKAN
    (void)rt; (void)cb; (void)staging; (void)segs; (void)out;
    return false;
#else
    size_t total_bytes = 0;
    for (const auto& s : segs) total_bytes += s.bytes;
    out.resize(total_bytes);
    if (total_bytes == 0) return true;
    if (!ensure_spill_staging(rt, staging)) return false;

    const size_t cap = staging.size;
    size_t out_cursor = 0;
    size_t stg_cursor = 0;
    bool cb_open = false;

    auto flush_batch = [&]() {
        if (!cb_open) return;
        rt.cmd_barrier_host_read(cb);
        rt.end_cmd(cb);
        rt.submit_and_wait(cb);
        std::memcpy(out.data() + out_cursor, staging.host_ptr, stg_cursor);
        out_cursor += stg_cursor;
        stg_cursor = 0;
        cb_open = false;
    };

    for (const auto& seg : segs) {
        size_t seg_off = 0;
        while (seg_off < seg.bytes) {
            if (!cb_open) {
                rt.begin_cmd(cb, true);
                cb_open = true;
            }
            const size_t avail = cap - stg_cursor;
            const size_t take  = std::min(avail, seg.bytes - seg_off);
            VkBufferCopy cpy{seg.off + seg_off, staging.offset + stg_cursor, take};
            vkCmdCopyBuffer(cb, seg.buf, staging.buffer, 1, &cpy);
            stg_cursor += take;
            seg_off    += take;
            if (stg_cursor == cap) flush_batch();
        }
    }
    flush_batch();
    return true;
#endif
}

bool copy_host_to_gpu_segs(VkRuntime& rt,
                           VkCommandBuffer cb,
                           VkBufferRef& staging,
                           const std::vector<uint8_t>& src,
                           const std::vector<GpuCopySeg>& segs) {
#if !STRIX_HAS_VULKAN
    (void)rt; (void)cb; (void)staging; (void)src; (void)segs;
    return false;
#else
    size_t total_bytes = 0;
    for (const auto& s : segs) total_bytes += s.bytes;
    if (total_bytes == 0) return true;
    if (src.size() < total_bytes) return false;
    if (!ensure_spill_staging(rt, staging)) return false;

    const size_t cap = staging.size;
    size_t src_cursor = 0;
    size_t seg_idx    = 0;
    size_t seg_off    = 0;
    while (src_cursor < total_bytes) {
        const size_t batch = std::min(cap, total_bytes - src_cursor);
        std::memcpy(staging.host_ptr, src.data() + src_cursor, batch);
        rt.begin_cmd(cb, true);
        size_t stg_off = 0;
        while (stg_off < batch && seg_idx < segs.size()) {
            const auto& seg = segs[seg_idx];
            const size_t take = std::min(batch - stg_off, seg.bytes - seg_off);
            VkBufferCopy cpy{staging.offset + stg_off, seg.off + seg_off, take};
            vkCmdCopyBuffer(cb, staging.buffer, seg.buf, 1, &cpy);
            stg_off += take;
            seg_off += take;
            if (seg_off >= seg.bytes) {
                ++seg_idx;
                seg_off = 0;
            }
        }
        rt.cmd_barrier_transfer_to_compute(cb);
        rt.end_cmd(cb);
        rt.submit_and_wait(cb);
        src_cursor += batch;
    }
    return true;
#endif
}

} // namespace

void Qwen4Runner::compute_compat_hash() {
    Sha256Stream sh;
    static constexpr char kTag[] = "STRIX_CKPT_COMPAT_V1";
    sh.update(kTag, sizeof(kTag) - 1);

    const auto& cfg = weights_.cfg;
    sh.update_pod(cfg.n_layers);
    sh.update_pod(cfg.n_layer_all);
    sh.update_pod(cfg.d_model);
    sh.update_pod(cfg.vocab_size);
    sh.update_pod(cfg.n_heads);
    sh.update_pod(cfg.n_kv_heads);
    sh.update_pod(cfg.head_dim);
    sh.update_pod(cfg.rope_dim);
    sh.update_pod(cfg.rope_freq_base);
    sh.update_pod(cfg.idx_n_heads);
    sh.update_pod(cfg.idx_head_dim);
    sh.update_pod(cfg.idx_kpool);
    sh.update_pod(cfg.ssm_conv_kernel);
    sh.update_pod(cfg.ssm_state_size);
    sh.update_pod(cfg.ssm_n_group);
    sh.update_pod(cfg.ssm_dt_rank);
    sh.update_pod(cfg.ssm_inner_size);
    sh.update_pod(cfg.hc_count);
    sh.update_pod(cfg.hc_low_rank);
    sh.update_pod(cfg.n_experts);
    sh.update_pod(cfg.top_k);
    sh.update_pod(cfg.moe_ffn);
    sh.update_pod(cfg.shared_ffn);
    sh.update_pod(weights_.n_gdn_layers);
    sh.update_pod(weights_.n_qsa_layers);
    sh.update_pod(weights_.has_mtp_layer);
    sh.update_pod(cfg.kv_int8);
    sh.update_pod(opts_.use_bf16_deltanet_state);
    sh.update_pod(hadamard_attn_);
    sh.update_pod(hadamard_moe_in_);
    sh.update_pod(cfg.strix_hadamard);
    sh.update_pod(cfg.strix_hadamard_attn);
    sh.update_pod(cfg.strix_hadamard_moe_in);
    sh.update_pod(cfg.strix_hadamard_moe_down);
    sh.update_str(cfg.strix_tier2_mode);

    // GGUF header / quant profile
    sh.update_str(weights_.archive.get_str("general.architecture"));
    sh.update_str(weights_.archive.get_str("general.name"));
    const uint32_t ftype = weights_.archive.get_u32("general.file_type", 0u);
    sh.update_pod(ftype);
    if (!weights_.archive.files().empty()) {
        const auto& mf = weights_.archive.files()[0];
        sh.update_pod(mf.file_size);
        sh.update_pod(mf.data_offset);
        sh.update_pod(mf.tensor_count);
        sh.update_pod(mf.kv_count);
    }
    sh.update_pod(weights_.tok_embd_type);
    sh.update_pod(weights_.output.type);
    if (!weights_.layers.empty()) {
        sh.update_pod(weights_.layers[0].attn_qkv_gate.type);
        sh.update_pod(weights_.layers[0].ffn_gate_exps.type);
        sh.update_pod(weights_.layers[0].ffn_down_exps.type);
    }
    if (weights_.layers.size() > 3) {
        sh.update_pod(weights_.layers[3].attn_q.type);
        sh.update_pod(weights_.layers[3].attn_k.type);
        sh.update_pod(weights_.layers[3].attn_v.type);
    }
    sh.update_str(mtp_override_path_);
    sh.update_pod(weights_.mtp_layer.attn_q.type);
    sh.update_pod(weights_.mtp_layer.ffn_gate_exps.type);

    // PLE hash
    const bool ple_on = ple_.is_enabled();
    sh.update_pod(ple_on);
    if (ple_on) {
        const auto& pcfg = ple_.config();
        sh.update_pod(pcfg.ple_layer);
        sh.update_pod(pcfg.ngram_size);
        sh.update_pod(pcfg.heads_per_ngram);
        sh.update_pod(pcfg.head_dim);
        sh.update_pod(pcfg.conv_kernel);
        sh.update_pod(pcfg.eos_token_id);
        sh.update_pod(pcfg.image_token_id);
        sh.update(pcfg.multipliers, sizeof(pcfg.multipliers));
        sh.update(pcfg.head_offsets, sizeof(pcfg.head_offsets));
        sh.update(pcfg.head_vocab_sizes, sizeof(pcfg.head_vocab_sizes));
        const GgmlType pt_type = ple_.table_type();
        const float pt_scale = ple_.table_scale();
        sh.update_pod(pt_type);
        sh.update_pod(pt_scale);
        if (const auto* pt = weights_.archive.find_tensor("per_layer_token_embd.weight")) {
            sh.update_pod(pt->type);
            sh.update_pod(pt->byte_size);
        }
    }

    // DFlash2 hash
    const bool df_on = dflash2_.valid();
    sh.update_pod(df_on);
    if (df_on) {
        const int32_t qm = dflash2_.quant_mode();
        const int32_t nt = dflash2_.n_taps();
        const int32_t wl = dflash2_.window_len();
        const int32_t bs = dflash2_.block_size();
        const size_t  kb = dflash2_.kv_backup_bytes();
        sh.update_pod(qm);
        sh.update_pod(nt);
        sh.update_pod(wl);
        sh.update_pod(bs);
        sh.update_pod(kb);
    }

    // Steering vector hash (excluding paused flag; paused vs active is tracked by steer_tag 0 vs 1)
    sh.update_pod(steer_enabled_);
    if (steer_enabled_ && steer_buf_.host_ptr) {
        const float* base = static_cast<const float*>(steer_buf_.host_ptr);
        for (int slot = 0; slot < kMaxSteerLayers * 2; ++slot) {
            if (!steer_slot_active_[slot]) continue;
            sh.update_pod(slot);
            const float* sp = base + static_cast<size_t>(slot) * kSteerSlotFloats;
            sh.update(sp, static_cast<size_t>(cfg.d_model + 2) * sizeof(float));
            sh.update_pod(sp[cfg.d_model + 3]); // clamp_frac
        }
    }

    compat_hash_ = sh.finish();
}

void Qwen4Runner::remove_disk_entry_at(size_t idx, bool unlink_file) {
    if (idx >= disk_index_.size()) return;
    const auto& entry = disk_index_[idx];
    const std::string fname = entry.filename;
    const uint64_t fbytes = entry.file_bytes;
    if (unlink_file && !cache_disk_dir_.empty() && !fname.empty()) {
        std::error_code ec;
        std::filesystem::remove(std::filesystem::path(cache_disk_dir_) / "v1" / fname, ec);
    }
    disk_used_bytes_ = (disk_used_bytes_ >= fbytes) ? (disk_used_bytes_ - static_cast<size_t>(fbytes)) : 0;
    for (auto& c : prefix_ckpts_) {
        if (c.valid && c.disk_backed && c.disk_filename == fname) {
            c.disk_backed = false;
            c.disk_filename.clear();
        }
    }
    if (idx + 1 < disk_index_.size()) {
        disk_index_[idx] = std::move(disk_index_.back());
    }
    disk_index_.pop_back();
}

bool Qwen4Runner::evict_disk_for_bytes(size_t need_bytes,
                                       const std::vector<int32_t>& incoming_tokens,
                                       bool incoming_is_boundary,
                                       uint8_t incoming_steer_tag) {
    if (disk_budget_bytes_ == 0 || need_bytes > disk_budget_bytes_) return false;
    while (disk_used_bytes_ + need_bytes > disk_budget_bytes_) {
        const int32_t dv = select_host_victim_ckpt(disk_index_, static_cast<int32_t>(disk_index_.size()),
                                                   incoming_tokens, incoming_is_boundary, incoming_steer_tag);
        if (dv < 0) return false;
        remove_disk_entry_at(static_cast<size_t>(dv), /*unlink_file=*/true);
    }
    return true;
}

void Qwen4Runner::reload_disk_index() {
    if (cache_disk_dir_.empty() || disk_budget_bytes_ == 0) return;
    const std::filesystem::path root(cache_disk_dir_);
    const std::filesystem::path tmp_dir = root / "tmp";
    const std::filesystem::path v1_dir  = root / "v1";

    std::error_code ec;
    // Purge orphan .tmp files from prior crash/interrupt
    if (std::filesystem::exists(tmp_dir, ec)) {
        for (const auto& de : std::filesystem::directory_iterator(tmp_dir, ec)) {
            if (de.is_regular_file(ec)) {
                std::filesystem::remove(de.path(), ec);
            }
        }
    }

    std::vector<DiskCkptIndex> loaded;
    size_t loaded_bytes = 0;
    uint64_t max_lru = prefix_lru_tick_;
    if (std::filesystem::exists(v1_dir, ec)) {
        for (const auto& de : std::filesystem::directory_iterator(v1_dir, ec)) {
            if (!de.is_regular_file(ec)) continue;
            const auto p = de.path();
            if (p.extension() != ".ckpt") continue;

            DiskCkptParsedHeader hdr{};
            std::vector<int32_t> toks;
            uint64_t fsz = 0;
            if (!read_ckpt_header_and_tokens(p, compat_hash_, hdr, toks, fsz)) {
                continue;
            }
            if (static_cast<int32_t>(hdr.n_tokens) > weights_.cfg.max_seq_len) {
                continue;
            }

            DiskCkptIndex idx;
            idx.valid           = true;
            idx.is_boundary     = (hdr.flags & kCkptFlagBoundary) != 0;
            idx.has_end_state   = (hdr.flags & kCkptFlagEndState) != 0;
            idx.steer_tag       = hdr.steer_tag;
            idx.vram_slot       = -1;
            idx.flags           = hdr.flags;
            idx.lru_tick        = hdr.lru_tick;
            idx.hit_count       = hdr.hit_count;
            idx.mtp_kv_pos      = hdr.mtp_kv_pos;
            idx.argmax_tok      = hdr.argmax_tok;
            idx.ple_prev_window = hdr.ple_prev_window;
            idx.file_bytes      = fsz;
            idx.created_ns      = hdr.created_ns;
            idx.filename        = p.filename().string();
            idx.tokens          = std::move(toks);
            max_lru             = std::max(max_lru, idx.lru_tick);
            loaded_bytes       += static_cast<size_t>(fsz);
            loaded.push_back(std::move(idx));
        }
    }

    {
        std::lock_guard<std::mutex> lk(prefix_meta_mu_);
        disk_index_      = std::move(loaded);
        disk_used_bytes_ = loaded_bytes;
        prefix_lru_tick_ = std::max(prefix_lru_tick_, max_lru);
        evict_disk_for_bytes(0, {}, false, 0);
    }

    std::printf("[strix-cache] Disk tier ready: dir=%s loaded=%zu ckpts (%.1f MiB / %.1f GiB budget)\n",
                cache_disk_dir_.c_str(),
                disk_index_.size(),
                static_cast<double>(disk_used_bytes_) / (1024.0 * 1024.0),
                static_cast<double>(disk_budget_bytes_) / static_cast<double>(1ULL << 30));
    std::fflush(stdout);
}

void Qwen4Runner::init_disk_cache() {
    cache_disk_dir_ = opts_.cache_disk_dir;
    if (cache_disk_dir_.empty()) {
        if (const char* e = std::getenv("STRIX_CACHE_DISK")) {
            cache_disk_dir_ = e;
        }
    }
    if (cache_disk_dir_.empty()) {
        disk_budget_bytes_ = 0;
        disk_used_bytes_   = 0;
        disk_index_.clear();
        return;
    }

    std::error_code ec;
    const std::filesystem::path root(cache_disk_dir_);
    std::filesystem::create_directories(root / "tmp", ec);
    std::filesystem::create_directories(root / "v1", ec);
    if (ec) {
        std::fprintf(stderr, "[strix-cache] WARN: failed to create --cache-disk dirs under '%s': %s\n",
                     cache_disk_dir_.c_str(), ec.message().c_str());
        cache_disk_dir_.clear();
        disk_budget_bytes_ = 0;
        return;
    }

    int32_t max_gb = opts_.cache_disk_max_gb;
    if (const char* e = std::getenv("STRIX_CACHE_DISK_GB")) {
        if (opts_.cache_disk_max_gb == 64) {
            max_gb = std::max(0, std::atoi(e));
        }
    }
    if (max_gb <= 0) {
        const auto sp = std::filesystem::space(root, ec);
        if (!ec && sp.available > 0) {
            disk_budget_bytes_ = static_cast<size_t>(std::min<uint64_t>(sp.available / 2ULL, 64ULL << 30));
        } else {
            disk_budget_bytes_ = 16ULL << 30;
        }
    } else {
        disk_budget_bytes_ = static_cast<size_t>(max_gb) << 30;
    }

    reload_disk_index();
}

bool Qwen4Runner::spill_ckpt_to_disk(PrefixCheckpoint& ckpt) {
    if (!disk_cache_enabled() || !ckpt.valid || ckpt.tokens.empty() || !ckpt.host_spill.valid) {
        return false;
    }

    // Check if an identical or richer entry already lives on disk
    {
        std::lock_guard<std::mutex> lk(prefix_meta_mu_);
        for (size_t i = 0; i < disk_index_.size(); ++i) {
            auto& d = disk_index_[i];
            if (!d.valid || d.steer_tag != ckpt.steer_tag || d.tokens.size() != ckpt.tokens.size()) continue;
            if (std::memcmp(d.tokens.data(), ckpt.tokens.data(), ckpt.tokens.size() * sizeof(int32_t)) != 0) continue;
            if (d.has_end_state >= ckpt.has_end_state && d.is_boundary >= ckpt.is_boundary) {
                d.lru_tick = std::max(d.lru_tick, ckpt.lru_tick);
                d.hit_count = std::max(d.hit_count, ckpt.hit_count);
                ckpt.disk_backed   = true;
                ckpt.disk_filename = d.filename;
                return true;
            }
            // Existing disk entry lacks end_state or boundary flag -> remove old and write upgraded version
            remove_disk_entry_at(i, /*unlink_file=*/true);
            break;
        }
    }

    DiskCkptParsedHeader hdr{};
    hdr.flags = 0u;
    if (ckpt.is_boundary)               hdr.flags |= kCkptFlagBoundary;
    if (ckpt.has_end_state)             hdr.flags |= kCkptFlagEndState;
    if (weights_.cfg.kv_int8)           hdr.flags |= kCkptFlagKvInt8;
    if (opts_.use_bf16_deltanet_state)  hdr.flags |= kCkptFlagBf16Gdn;
    if (hadamard_attn_)                 hdr.flags |= kCkptFlagHadamardAttn;
    if (hadamard_moe_in_)               hdr.flags |= kCkptFlagHadamardMoeIn;
    if (weights_.cfg.strix_hadamard_moe_down) hdr.flags |= kCkptFlagHadamardMoeDn;
    if (!ckpt.host_spill.dflash2_blob.empty()) hdr.flags |= kCkptFlagHasDflash2;
    hdr.steer_tag          = ckpt.steer_tag;
    hdr.compat_hash        = compat_hash_;
    hdr.n_tokens           = static_cast<uint32_t>(ckpt.tokens.size());
    hdr.mtp_kv_pos         = ckpt.mtp_kv_pos;
    hdr.argmax_tok         = ckpt.argmax_tok;
    hdr.ple_prev_window    = ckpt.ple_prev_window;
    hdr.lru_tick           = ckpt.lru_tick;
    hdr.hit_count          = ckpt.hit_count;
    hdr.final_hidden_bytes = static_cast<uint32_t>(ckpt.final_hidden_0.size() * sizeof(float));
    hdr.mtp_h_in_bytes     = static_cast<uint32_t>(ckpt.mtp_h_in_0.size() * sizeof(float));
    hdr.gdn_ple_bytes      = static_cast<uint64_t>(ckpt.host_spill.gdn_ple_blob.size());
    hdr.qsa_bytes          = static_cast<uint64_t>(ckpt.host_spill.qsa_blob.size());
    hdr.dflash2_bytes      = static_cast<uint64_t>(ckpt.host_spill.dflash2_blob.size());
    hdr.created_ns         = static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count());

    uint64_t need_bytes = 0;
    if (!ckpt_expected_file_size(hdr, need_bytes)) return false;

    {
        std::lock_guard<std::mutex> lk(prefix_meta_mu_);
        if (!evict_disk_for_bytes(static_cast<size_t>(need_bytes), ckpt.tokens, ckpt.is_boundary, ckpt.steer_tag)) {
            return false;
        }
    }

    const std::string compat16 = hex_encode(compat_hash_.data(), 8);
    const uint64_t tok_h64 = ckpt_token_hash64(ckpt.tokens, ckpt.steer_tag);
    uint8_t tok_h_be[8];
    write_u64_le(tok_h_be, tok_h64);
    const std::string id16 = hex_encode(tok_h_be, 8);
    const std::string fname = compat16 + "_" + id16 + ".ckpt";
    const uint64_t wseq = ++disk_write_seq_;

    const std::filesystem::path root(cache_disk_dir_);
    const std::filesystem::path v1_dir     = root / "v1";
    const std::filesystem::path tmp_path   = root / "tmp" / (compat16 + "_" + id16 + "_" + std::to_string(wseq) + ".tmp");
    const std::filesystem::path final_path = v1_dir / fname;

    uint64_t written_bytes = 0;
    if (!write_ckpt_file_atomic(tmp_path, final_path, v1_dir, hdr, ckpt.tokens,
                                ckpt.final_hidden_0, ckpt.mtp_h_in_0,
                                ckpt.host_spill.gdn_ple_blob, ckpt.host_spill.qsa_blob,
                                ckpt.host_spill.dflash2_blob, &written_bytes)) {
        return false;
    }

    {
        std::lock_guard<std::mutex> lk(prefix_meta_mu_);
        DiskCkptIndex idx;
        idx.valid           = true;
        idx.is_boundary     = ckpt.is_boundary;
        idx.has_end_state   = ckpt.has_end_state;
        idx.steer_tag       = ckpt.steer_tag;
        idx.vram_slot       = -1;
        idx.flags           = hdr.flags;
        idx.lru_tick        = ckpt.lru_tick;
        idx.hit_count       = ckpt.hit_count;
        idx.mtp_kv_pos      = ckpt.mtp_kv_pos;
        idx.argmax_tok      = ckpt.argmax_tok;
        idx.ple_prev_window = ckpt.ple_prev_window;
        idx.file_bytes      = written_bytes;
        idx.created_ns      = hdr.created_ns;
        idx.filename        = fname;
        idx.tokens          = ckpt.tokens;
        disk_used_bytes_   += static_cast<size_t>(written_bytes);
        disk_index_.push_back(std::move(idx));
        ckpt.disk_backed    = true;
        ckpt.disk_filename  = fname;
    }
    return true;
}

bool Qwen4Runner::spill_vram_slot_to_host(int32_t vram_slot) {
    if (vram_slot < 0 || vram_slot >= prefix_max_slots_) return false;
    auto& vs = vram_slots_[vram_slot];
    if (vs.ckpt_idx < 0 || vs.ckpt_idx >= kMaxPrefixCheckpoints) {
        vs.ckpt_idx = -1;
        return true;
    }
    auto& ckpt = prefix_ckpts_[vs.ckpt_idx];
    if (!ckpt.valid || ckpt.tokens.empty()) {
        std::lock_guard<std::mutex> lk(prefix_meta_mu_);
        ckpt.vram_slot = -1;
        vs.ckpt_idx = -1;
        return true;
    }
    if (ckpt.host_spill.valid) {
        std::lock_guard<std::mutex> lk(prefix_meta_mu_);
        ckpt.vram_slot = -1;
        vs.ckpt_idx = -1;
        return true;
    }

    const auto& cfg = weights_.cfg;
    const size_t L = ckpt.tokens.size();
    const size_t n_qsa_total = scratch_.k_cache.size();
    const size_t kv_bytes   = L * cfg.qsa_kv_stride_bytes();
    const size_t raw_bytes  = L * static_cast<size_t>(cfg.idx_head_dim) * sizeof(uint16_t);
    const size_t pool_bytes = (L / static_cast<size_t>(cfg.idx_kpool)) * static_cast<size_t>(cfg.idx_head_dim) * sizeof(uint16_t);
    const size_t qsa_need   = vs.qsa_buf.valid() ? n_qsa_total * (2 * kv_bytes + raw_bytes + pool_bytes) : 0;
    const size_t df_need    = (dflash2_.valid() && vs.dflash2_kv_buf.valid()) ? dflash2_.kv_backup_bytes() : 0;
    const size_t need_bytes = prefix_slot_bytes_ + qsa_need + df_need;

    const bool can_host = (host_ram_budget_bytes_ > 0 && need_bytes <= host_ram_budget_bytes_);
    if (!can_host && !disk_cache_enabled()) {
        return false;
    }

    // If Host RAM cannot hold this checkpoint, handle disk-only spill (or skip write if already disk_backed!)
    if (!can_host && ckpt.disk_backed) {
        std::lock_guard<std::mutex> lk(prefix_meta_mu_);
        for (auto& d : disk_index_) {
            if (d.valid && d.filename == ckpt.disk_filename) {
                d.lru_tick = std::max(d.lru_tick, ckpt.lru_tick);
                d.hit_count = std::max(d.hit_count, ckpt.hit_count);
                break;
            }
        }
        ckpt.valid = false;
        ckpt.is_boundary = false;
        ckpt.has_end_state = false;
        ckpt.disk_backed = false;
        ckpt.steer_tag = 0;
        ckpt.vram_slot = -1;
        ckpt.tokens.clear();
        ckpt.final_hidden_0.clear();
        ckpt.mtp_h_in_0.clear();
        ckpt.disk_filename.clear();
        vs.ckpt_idx = -1;
        return true;
    }

    // Evict lowest-priority already-spilled checkpoints if needed to stay within host RAM budget
    if (can_host) {
        while (host_ram_used_bytes_ + need_bytes > host_ram_budget_bytes_) {
            int32_t hv = -1;
            {
                std::lock_guard<std::mutex> lk(prefix_meta_mu_);
                hv = select_host_victim_ckpt(prefix_ckpts_, kMaxPrefixCheckpoints,
                                             ckpt.tokens, ckpt.is_boundary, ckpt.steer_tag);
            }
            if (hv < 0) {
                if (!disk_cache_enabled()) return false;
                break;
            }
            if (disk_cache_enabled() && prefix_ckpts_[hv].host_spill.valid && !prefix_ckpts_[hv].disk_backed) {
                (void)spill_ckpt_to_disk(prefix_ckpts_[hv]);
            }
            std::lock_guard<std::mutex> lk(prefix_meta_mu_);
            free_host_spill(prefix_ckpts_[hv]);
            prefix_ckpts_[hv].valid         = false;
            prefix_ckpts_[hv].is_boundary   = false;
            prefix_ckpts_[hv].has_end_state = false;
            prefix_ckpts_[hv].disk_backed   = false;
            prefix_ckpts_[hv].steer_tag     = 0;
            prefix_ckpts_[hv].tokens.clear();
            prefix_ckpts_[hv].final_hidden_0.clear();
            prefix_ckpts_[hv].mtp_h_in_0.clear();
            prefix_ckpts_[hv].disk_filename.clear();
        }
    }

    // Copy GDN + PLE state slice
    std::vector<GpuCopySeg> gdn_segs{
        {prefix_state_pool_.buffer,
         prefix_state_pool_.offset + static_cast<size_t>(vram_slot) * prefix_slot_bytes_,
         prefix_slot_bytes_}
    };
    if (!copy_gpu_segs_to_host(rt_, work_cb_, spill_staging_buf_, gdn_segs, ckpt.host_spill.gdn_ple_blob)) {
        free_host_spill(ckpt);
        return false;
    }

    // Copy active [0..L-1] QSA + MTP KV & Indexer slices
    if (qsa_need > 0) {
        std::vector<GpuCopySeg> qsa_segs;
        qsa_segs.reserve(n_qsa_total * 4);
        for (size_t q = 0; q < n_qsa_total; ++q) {
            qsa_segs.push_back({vs.qsa_buf.buffer, vs.qsa_buf.offset + qsa_k_off_[q], kv_bytes});
            qsa_segs.push_back({vs.qsa_buf.buffer, vs.qsa_buf.offset + qsa_v_off_[q], kv_bytes});
            qsa_segs.push_back({vs.qsa_buf.buffer, vs.qsa_buf.offset + qsa_raw_off_[q], raw_bytes});
            if (pool_bytes > 0) {
                qsa_segs.push_back({vs.qsa_buf.buffer, vs.qsa_buf.offset + qsa_pool_off_[q], pool_bytes});
            }
        }
        if (!copy_gpu_segs_to_host(rt_, work_cb_, spill_staging_buf_, qsa_segs, ckpt.host_spill.qsa_blob)) {
            free_host_spill(ckpt);
            return false;
        }
    }

    // Copy DFlash2 ring KV if active
    if (df_need > 0) {
        std::vector<GpuCopySeg> df_segs{
            {vs.dflash2_kv_buf.buffer, vs.dflash2_kv_buf.offset, df_need}
        };
        if (!copy_gpu_segs_to_host(rt_, work_cb_, spill_staging_buf_, df_segs, ckpt.host_spill.dflash2_blob)) {
            free_host_spill(ckpt);
            return false;
        }
    }

    ckpt.host_spill.valid      = true;
    ckpt.host_spill.qsa_kv_len = L;

    if (!can_host || (host_ram_used_bytes_ + ckpt.host_spill.total_bytes() > host_ram_budget_bytes_)) {
        const bool disk_ok = disk_cache_enabled() && spill_ckpt_to_disk(ckpt);
        free_host_spill(ckpt);
        if (!disk_ok) return false;
        std::lock_guard<std::mutex> lk(prefix_meta_mu_);
        ckpt.valid         = false;
        ckpt.is_boundary   = false;
        ckpt.has_end_state = false;
        ckpt.disk_backed   = false;
        ckpt.steer_tag     = 0;
        ckpt.vram_slot     = -1;
        ckpt.tokens.clear();
        ckpt.final_hidden_0.clear();
        ckpt.mtp_h_in_0.clear();
        ckpt.disk_filename.clear();
        vs.ckpt_idx = -1;
        return true;
    }

    {
        std::lock_guard<std::mutex> lk(prefix_meta_mu_);
        host_ram_used_bytes_ += ckpt.host_spill.total_bytes();
        ckpt.vram_slot = -1;
        vs.ckpt_idx    = -1;
    }
    return true;
}

void Qwen4Runner::save_prefix_checkpoint(bool is_boundary, bool has_end_state, int32_t steer_tag) {
    if (nemochonk_) {
        nemochonk_->save_prefix_checkpoint(
            is_boundary, has_end_state, steer_tag >= 0 ? steer_tag : static_cast<int32_t>(prefix_steer_tag_));
        return;
    }
#if !STRIX_HAS_VULKAN
    (void)is_boundary; (void)has_end_state; (void)steer_tag;
    return;
#else
    if (!initialized_ || !prefix_state_pool_.valid() || cur_pos_ <= 0) return;
    if (static_cast<int32_t>(active_kv_tokens_.size()) != cur_pos_) return;
    if (prefix_max_slots_ <= 0) return;
    const uint8_t tag = (steer_tag >= 0) ? static_cast<uint8_t>(steer_tag) : prefix_steer_tag_;
    if (active_kv_steer_tag_ != tag) return;

    const auto& cfg = weights_.cfg;
    auto& sc = scratch_;

    auto capture_end_state_host = [&](PrefixCheckpoint& dst) {
        if (!has_end_state) return;
        dst.final_hidden_0.resize(static_cast<size_t>(cfg.d_model));
        if (sc.final_hidden.host_ptr) {
            std::memcpy(dst.final_hidden_0.data(), sc.final_hidden.host_ptr,
                        static_cast<size_t>(cfg.d_model) * sizeof(float));
        }
        if (end_state_read_buf_.valid() && end_state_read_buf_.host_ptr) {
            dst.mtp_h_in_0.resize(static_cast<size_t>(cfg.hc_dim()));
            std::memcpy(dst.mtp_h_in_0.data(), end_state_read_buf_.host_ptr,
                        static_cast<size_t>(cfg.hc_dim()) * sizeof(float));
        }
        if (sc.argmax_out.host_ptr) {
            dst.argmax_tok = static_cast<int32_t>(*static_cast<const uint32_t*>(sc.argmax_out.host_ptr));
        }
        dst.has_end_state = true;
    };

    // 1. If an identical checkpoint with matching steer_tag already exists (in VRAM or Host RAM), refresh LRU/flags (0 ms!)
    for (int32_t i = 0; i < kMaxPrefixCheckpoints; ++i) {
        auto& c = prefix_ckpts_[i];
        if (c.valid && c.steer_tag == tag && static_cast<int32_t>(c.tokens.size()) == cur_pos_ &&
            std::memcmp(c.tokens.data(), active_kv_tokens_.data(),
                        static_cast<size_t>(cur_pos_) * sizeof(int32_t)) == 0) {
            bool upgraded_end = false;
            if (has_end_state && !c.has_end_state) {
                if (!end_state_read_buf_.valid()) {
                    end_state_read_buf_ = rt_.alloc_buffer(static_cast<size_t>(cfg.hc_dim()) * sizeof(float),
                                                           /*host_cached=*/true, /*device_only=*/false);
                }
                if (end_state_read_buf_.valid()) {
                    rt_.begin_cmd(work_cb_, true);
                    VkBufferCopy rc{sc.mtp_h_in.offset, end_state_read_buf_.offset,
                                    static_cast<size_t>(cfg.hc_dim()) * sizeof(float)};
                    vkCmdCopyBuffer(work_cb_, sc.mtp_h_in.buffer, end_state_read_buf_.buffer, 1, &rc);
                    rt_.cmd_barrier_host_read(work_cb_);
                    rt_.end_cmd(work_cb_);
                    rt_.submit_and_wait(work_cb_);
                }
                capture_end_state_host(c);
                upgraded_end = true;
            }
            {
                std::lock_guard<std::mutex> lk(prefix_meta_mu_);
                c.lru_tick    = ++prefix_lru_tick_;
                c.is_boundary = c.is_boundary || is_boundary;
                if (upgraded_end) {
                    c.disk_backed = false; // Allow upgraded end-state to persist on next spill
                    c.disk_filename.clear();
                }
            }
            return;
        }
    }

    // Inherit hit_count from strict-prefix lineage (matching steer_tag) so multi-turn chats keep priority
    uint32_t inherited_hits = 0;
    {
        std::lock_guard<std::mutex> lk(prefix_meta_mu_);
        for (int32_t i = 0; i < kMaxPrefixCheckpoints; ++i) {
            const auto& c = prefix_ckpts_[i];
            if (c.valid && c.steer_tag == tag && is_strict_prefix(c.tokens, active_kv_tokens_)) {
                if (c.hit_count > inherited_hits) inherited_hits = c.hit_count;
            }
        }
        for (const auto& d : disk_index_) {
            if (d.valid && d.steer_tag == tag && is_strict_prefix(d.tokens, active_kv_tokens_)) {
                if (d.hit_count > inherited_hits) inherited_hits = d.hit_count;
            }
        }
    }

    // 2. Pick a hot VRAM slot (free slot first, else spill victim slot to Host RAM / Disk!)
    int32_t vram_slot = -1;
    for (int32_t v = 0; v < prefix_max_slots_; ++v) {
        if (vram_slots_[v].ckpt_idx < 0) {
            vram_slot = v;
            break;
        }
    }
    if (vram_slot < 0) {
        vram_slot = select_vram_victim_slot(prefix_ckpts_, vram_slots_, prefix_max_slots_, active_kv_tokens_, tag);
        const int32_t victim_cidx = vram_slots_[vram_slot].ckpt_idx;
        if (!spill_vram_slot_to_host(vram_slot)) {
            // Host RAM & Disk unavailable/full: never allow a non-boundary L_turn_end to evict a boundary checkpoint from its own lineage!
            if (victim_cidx >= 0 && !is_boundary &&
                prefix_ckpts_[victim_cidx].is_boundary &&
                prefix_ckpts_[victim_cidx].steer_tag == tag &&
                is_strict_prefix(prefix_ckpts_[victim_cidx].tokens, active_kv_tokens_)) {
                return;
            }
            if (victim_cidx >= 0) {
                std::lock_guard<std::mutex> lk(prefix_meta_mu_);
                auto& vc = prefix_ckpts_[victim_cidx];
                vc.valid         = false;
                vc.is_boundary   = false;
                vc.has_end_state = false;
                vc.disk_backed   = false;
                vc.steer_tag     = 0;
                vc.vram_slot     = -1;
                vc.tokens.clear();
                vc.final_hidden_0.clear();
                vc.mtp_h_in_0.clear();
                vc.disk_filename.clear();
                free_host_spill(vc);
            }
            vram_slots_[vram_slot].ckpt_idx = -1;
        }
    }

    // 3. Pick a logical checkpoint slot in [0..kMaxPrefixCheckpoints-1]
    int32_t cidx = -1;
    for (int32_t i = 0; i < kMaxPrefixCheckpoints; ++i) {
        if (!prefix_ckpts_[i].valid) { cidx = i; break; }
    }
    if (cidx < 0) {
        cidx = select_host_victim_ckpt(prefix_ckpts_, kMaxPrefixCheckpoints, active_kv_tokens_, is_boundary, tag);
        if (cidx < 0) return;
        if (!is_boundary && prefix_ckpts_[cidx].is_boundary &&
            prefix_ckpts_[cidx].steer_tag == tag &&
            is_strict_prefix(prefix_ckpts_[cidx].tokens, active_kv_tokens_)) {
            return;
        }
        if (disk_cache_enabled() && prefix_ckpts_[cidx].host_spill.valid && !prefix_ckpts_[cidx].disk_backed) {
            (void)spill_ckpt_to_disk(prefix_ckpts_[cidx]);
        }
        std::lock_guard<std::mutex> lk(prefix_meta_mu_);
        free_host_spill(prefix_ckpts_[cidx]);
        prefix_ckpts_[cidx] = {};
    }

    auto& vs  = vram_slots_[vram_slot];
    auto& dst = prefix_ckpts_[cidx];
    // Lazily allocate this prefix slot's independent QSA + MTP KV & Indexer backup buffer on first use
    // (host-pinned DMA RAM on discrete <=16 GiB GPUs so prefix cache uses 0 MiB of DEVICE_LOCAL VRAM).
    if (!vs.qsa_buf.valid() && prefix_qsa_bytes_ > 0) {
        vs.qsa_buf = rt_.alloc_buffer(prefix_qsa_bytes_, /*host_cached=*/prefix_host_pinned_, /*device_only=*/!prefix_host_pinned_);
    }
    if (dflash2_.valid() && !vs.dflash2_kv_buf.valid() && dflash2_.kv_backup_bytes() > 0) {
        vs.dflash2_kv_buf = rt_.alloc_buffer(dflash2_.kv_backup_bytes(), /*host_cached=*/prefix_host_pinned_, /*device_only=*/!prefix_host_pinned_);
    }
    if (has_end_state && !end_state_read_buf_.valid()) {
        end_state_read_buf_ = rt_.alloc_buffer(static_cast<size_t>(cfg.hc_dim()) * sizeof(float),
                                               /*host_cached=*/true, /*device_only=*/false);
    }

    const int32_t n_gdn = weights_.n_gdn_layers;
    const size_t n_qsa_total = sc.k_cache.size();
    const size_t L = static_cast<size_t>(cur_pos_);
    const size_t kv_bytes   = L * cfg.qsa_kv_stride_bytes();
    const size_t raw_bytes  = L * static_cast<size_t>(cfg.idx_head_dim) * sizeof(uint16_t);
    const size_t pool_blks  = L / static_cast<size_t>(cfg.idx_kpool);
    const size_t pool_bytes = pool_blks * static_cast<size_t>(cfg.idx_head_dim) * sizeof(uint16_t);
    auto align256 = [](size_t n) -> size_t { return (n + 255ULL) & ~255ULL; };

    // Single GPU CB: copy ONLY active [0..L-1] QSA+MTP KV & Indexer (vkCmdCopyBuffer) + GDN/PLE states (cmd_copy_f32)!
    rt_.begin_cmd(work_cb_, true);
    {
        VkMemoryBarrier mb{};
        mb.sType         = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_TRANSFER_READ_BIT;
        vkCmdPipelineBarrier(work_cb_,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                             0, 1, &mb, 0, nullptr, 0, nullptr);
    }

    if (vs.qsa_buf.valid()) {
        for (size_t q = 0; q < n_qsa_total; ++q) {
            VkBufferCopy rk{sc.k_cache[q].offset, qsa_k_off_[q], kv_bytes};
            vkCmdCopyBuffer(work_cb_, sc.k_cache[q].buffer, vs.qsa_buf.buffer, 1, &rk);
            VkBufferCopy rv{sc.v_cache[q].offset, qsa_v_off_[q], kv_bytes};
            vkCmdCopyBuffer(work_cb_, sc.v_cache[q].buffer, vs.qsa_buf.buffer, 1, &rv);
            VkBufferCopy rr{sc.idx_k_raw_cache[q].offset, qsa_raw_off_[q], raw_bytes};
            vkCmdCopyBuffer(work_cb_, sc.idx_k_raw_cache[q].buffer, vs.qsa_buf.buffer, 1, &rr);
            if (pool_bytes > 0) {
                VkBufferCopy rp{sc.idx_k_pool_cache[q].offset, qsa_pool_off_[q], pool_bytes};
                vkCmdCopyBuffer(work_cb_, sc.idx_k_pool_cache[q].buffer, vs.qsa_buf.buffer, 1, &rp);
            }
        }
    }

    uint64_t off = 0;
    if (ple_conv_floats_ > 0 && sc.ple_conv_hist.valid()) {
        vk_.cmd_copy_f32(work_cb_, sc.ple_conv_hist.bda, vs.gpu_base_bda + off, ple_conv_floats_);
        off += align256(static_cast<size_t>(ple_conv_floats_) * sizeof(float));
    }
    const size_t gconv_stride = align256(static_cast<size_t>(gdn_conv_floats_) * sizeof(float));
    for (int32_t g = 0; g < n_gdn; ++g) {
        vk_.cmd_copy_f32(work_cb_, sc.gdn_conv_state[g].bda, vs.gpu_base_bda + off, gdn_conv_floats_);
        off += gconv_stride;
    }
    const size_t grec_stride = align256(static_cast<size_t>(gdn_rec_floats_) * sizeof(float));
    for (int32_t g = 0; g < n_gdn; ++g) {
        vk_.cmd_copy_f32(work_cb_, sc.gdn_rec_state[g].bda, vs.gpu_base_bda + off, gdn_rec_floats_);
        off += grec_stride;
    }
    if (dflash2_.valid() && vs.dflash2_kv_buf.valid()) {
        dflash2_.cmd_backup_kv(work_cb_, vs.dflash2_kv_buf.bda);
    }
    if (has_end_state && end_state_read_buf_.valid()) {
        VkBufferCopy rc{sc.mtp_h_in.offset, end_state_read_buf_.offset,
                        static_cast<size_t>(cfg.hc_dim()) * sizeof(float)};
        vkCmdCopyBuffer(work_cb_, sc.mtp_h_in.buffer, end_state_read_buf_.buffer, 1, &rc);
    }

    {
        VkMemoryBarrier mb{};
        mb.sType         = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_HOST_READ_BIT;
        vkCmdPipelineBarrier(work_cb_,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_HOST_BIT,
                             0, 1, &mb, 0, nullptr, 0, nullptr);
    }
    rt_.end_cmd(work_cb_);
    rt_.submit_and_wait(work_cb_);

    {
        std::lock_guard<std::mutex> lk(prefix_meta_mu_);
        free_host_spill(dst);
        dst.tokens          = active_kv_tokens_;
        dst.ple_prev_window = ple_.save_prev_window();
        dst.mtp_kv_pos      = mtp_kv_pos_;
        dst.hit_count       = inherited_hits;
        dst.lru_tick        = ++prefix_lru_tick_;
        dst.is_boundary     = is_boundary;
        dst.has_end_state   = false;
        dst.disk_backed     = false;
        dst.disk_filename.clear();
        dst.steer_tag       = tag;
        dst.vram_slot       = vram_slot;
        dst.valid           = true;
        vs.ckpt_idx         = cidx;
        if (has_end_state) {
            capture_end_state_host(dst);
        }
        // Check if an identical (and equally rich) entry is already persisted on disk
        for (const auto& d : disk_index_) {
            if (d.valid && d.steer_tag == tag && d.tokens.size() == dst.tokens.size() &&
                d.has_end_state >= dst.has_end_state && d.is_boundary >= dst.is_boundary &&
                std::memcmp(d.tokens.data(), dst.tokens.data(), dst.tokens.size() * sizeof(int32_t)) == 0) {
                dst.disk_backed   = true;
                dst.disk_filename = d.filename;
                break;
            }
        }
    }
#endif
}

int32_t Qwen4Runner::estimate_cached_prefix_len(const int32_t* prompt_tokens, int32_t n_prompt, int32_t steer_tag) const {
    if (nemochonk_) {
        return nemochonk_->estimate_cached_prefix_len(
            prompt_tokens, n_prompt, steer_tag >= 0 ? steer_tag : static_cast<int32_t>(prefix_steer_tag_));
    }
    if (!initialized_ || !prefix_state_pool_.valid() || !prompt_tokens || n_prompt <= 1) return 0;
    const uint8_t tag = (steer_tag >= 0) ? static_cast<uint8_t>(steer_tag) : prefix_steer_tag_;
    std::lock_guard<std::mutex> lk(prefix_meta_mu_);
    int32_t best_len = 0;
    for (int32_t i = 0; i < kMaxPrefixCheckpoints; ++i) {
        const auto& c = prefix_ckpts_[i];
        if (!c.valid || c.steer_tag != tag || c.tokens.empty()) continue;
        const int32_t L = static_cast<int32_t>(c.tokens.size());
        const bool len_ok = c.has_end_state ? (L <= n_prompt) : (L < n_prompt);
        if (!len_ok || L <= best_len) continue;
        if (c.vram_slot < 0 && !c.host_spill.valid) continue;
        if (std::memcmp(c.tokens.data(), prompt_tokens, static_cast<size_t>(L) * sizeof(int32_t)) == 0) {
            best_len = L;
        }
    }
    for (const auto& d : disk_index_) {
        if (!d.valid || d.steer_tag != tag || d.tokens.empty()) continue;
        const int32_t L = static_cast<int32_t>(d.tokens.size());
        const bool len_ok = d.has_end_state ? (L <= n_prompt) : (L < n_prompt);
        if (!len_ok || L <= best_len) continue;
        if (std::memcmp(d.tokens.data(), prompt_tokens, static_cast<size_t>(L) * sizeof(int32_t)) == 0) {
            best_len = L;
        }
    }
    return best_len;
}

bool Qwen4Runner::align_to_live_frontier(std::vector<int32_t>& prompt_tokens, int32_t steer_tag) const {
    if (nemochonk_) {
        return nemochonk_->align_to_live_frontier(
            tokenizer_, prompt_tokens, steer_tag >= 0 ? steer_tag : static_cast<int32_t>(prefix_steer_tag_));
    }
    if (!initialized_ || prompt_tokens.size() < 32) return false;
    const uint8_t tag = (steer_tag >= 0) ? static_cast<uint8_t>(steer_tag) : prefix_steer_tag_;

    // Snapshot candidate token lists under prefix_meta_mu_ that share >= 16 prefix tokens and diverge before end
    std::vector<std::vector<int32_t>> cands;
    {
        std::lock_guard<std::mutex> lk(prefix_meta_mu_);
        auto maybe_add = [&](const std::vector<int32_t>& toks) {
            if (toks.size() < 32) return;
            const size_t lim = std::min(toks.size(), prompt_tokens.size());
            size_t common = 0;
            while (common < lim && toks[common] == prompt_tokens[common]) ++common;
            if (common >= 16 && common < toks.size() && common < prompt_tokens.size()) {
                cands.push_back(toks);
            }
        };
        for (int32_t i = 0; i < kMaxPrefixCheckpoints; ++i) {
            const auto& c = prefix_ckpts_[i];
            if (c.valid && c.steer_tag == tag) maybe_add(c.tokens);
        }
        for (const auto& d : disk_index_) {
            if (d.valid && d.steer_tag == tag) maybe_add(d.tokens);
        }
    }

    if (cands.empty()) return false;
    // Prefer longest candidate first
    std::sort(cands.begin(), cands.end(), [](const auto& a, const auto& b) { return a.size() > b.size(); });
    for (const auto& cand : cands) {
        if (align_tokens_to_candidate(tokenizer_, prompt_tokens, cand, weights_.cfg.max_seq_len - 8)) {
            return true;
        }
    }
    return false;
}

int32_t Qwen4Runner::try_restore_prefix(const int32_t* prompt_tokens, int32_t n_prompt, int32_t steer_tag) {
    if (nemochonk_) {
        const int32_t restored = nemochonk_->try_restore_prefix(
            prompt_tokens, n_prompt, steer_tag >= 0 ? steer_tag : static_cast<int32_t>(prefix_steer_tag_));
        cur_pos_          = nemochonk_->current_pos();
        mtp_kv_pos_       = nemochonk_->mtp_kv_pos();
        active_kv_tokens_ = nemochonk_->active_kv_tokens();
        return restored;
    }
#if !STRIX_HAS_VULKAN
    (void)prompt_tokens; (void)n_prompt; (void)steer_tag;
    return 0;
#else
    if (!initialized_ || !prefix_state_pool_.valid() || !prompt_tokens || n_prompt <= 1) return 0;
    const uint8_t tag = (steer_tag >= 0) ? static_cast<uint8_t>(steer_tag) : prefix_steer_tag_;

    const auto& cfg = weights_.cfg;
    auto& sc  = scratch_;
    const int32_t n_gdn = weights_.n_gdn_layers;
    const size_t n_qsa_total = sc.k_cache.size();
    const size_t kv_stride_b  = cfg.qsa_kv_stride_bytes();
    const size_t raw_stride_b = static_cast<size_t>(cfg.idx_head_dim) * sizeof(uint16_t);
    auto align256 = [](size_t n) -> size_t { return (n + 255ULL) & ~255ULL; };

    int32_t best_idx = -1;
    int32_t best_len = 0;
    bool    best_live_kv_intact = false;
    bool    promoted_from_host  = false;
    bool    promoted_from_disk  = false;
    const auto t0 = std::chrono::steady_clock::now();

    // Retry loop allows clean fallback if a disk checkpoint fails CRC64 verification
    while (true) {
        best_idx            = -1;
        best_len            = 0;
        best_live_kv_intact = false;
        int32_t best_disk_idx = -1;
        int32_t best_disk_len = 0;
        std::string best_disk_fname;

        {
            std::lock_guard<std::mutex> lk(prefix_meta_mu_);
            for (int32_t i = 0; i < kMaxPrefixCheckpoints; ++i) {
                const auto& c = prefix_ckpts_[i];
                if (!c.valid || c.steer_tag != tag || c.tokens.empty()) continue;
                const int32_t L = static_cast<int32_t>(c.tokens.size());
                const bool len_ok = c.has_end_state ? (L <= n_prompt) : (L < n_prompt);
                if (!len_ok) continue;
                if (L < best_len) continue;
                if (L == best_len && (best_idx >= 0 && (prefix_ckpts_[best_idx].vram_slot >= 0 || c.vram_slot < 0))) continue;
                if (std::memcmp(c.tokens.data(), prompt_tokens,
                                static_cast<size_t>(L) * sizeof(int32_t)) != 0) continue;

                const bool live_ok = (active_kv_steer_tag_ == tag &&
                                      L <= static_cast<int32_t>(active_kv_tokens_.size()) &&
                                      std::memcmp(c.tokens.data(), active_kv_tokens_.data(),
                                                  static_cast<size_t>(L) * sizeof(int32_t)) == 0);
                const bool has_vram_backup = (c.vram_slot >= 0 && vram_slots_[c.vram_slot].qsa_buf.valid());
                const bool has_host_backup = c.host_spill.valid;
                if (c.vram_slot < 0 && !has_host_backup) continue;
                if (!live_ok && !has_vram_backup && !has_host_backup) continue;

                best_idx            = i;
                best_len            = L;
                best_live_kv_intact = live_ok;
            }

            for (size_t di = 0; di < disk_index_.size(); ++di) {
                const auto& d = disk_index_[di];
                if (!d.valid || d.steer_tag != tag || d.tokens.empty()) continue;
                const int32_t L = static_cast<int32_t>(d.tokens.size());
                const bool len_ok = d.has_end_state ? (L <= n_prompt) : (L < n_prompt);
                if (!len_ok || L <= best_disk_len) continue;
                if (std::memcmp(d.tokens.data(), prompt_tokens,
                                static_cast<size_t>(L) * sizeof(int32_t)) != 0) continue;
                best_disk_idx   = static_cast<int32_t>(di);
                best_disk_len   = L;
                best_disk_fname = d.filename;
            }
        }

        if (best_idx < 0 && best_disk_idx < 0) return 0;

        // Prefer RAM/VRAM whenever it is at least as long as disk!
        if (best_idx >= 0 && best_len >= best_disk_len) {
            break;
        }

        // Load disk checkpoint outside prefix_meta_mu_ and verify CRC64
        const std::filesystem::path fpath = std::filesystem::path(cache_disk_dir_) / "v1" / best_disk_fname;
        DiskCkptParsedHeader hdr{};
        std::vector<int32_t> tmp_tokens;
        std::vector<float>   tmp_final_hidden;
        std::vector<float>   tmp_mtp_h_in;
        std::vector<uint8_t> tmp_gdn_ple;
        std::vector<uint8_t> tmp_qsa;
        std::vector<uint8_t> tmp_dflash2;
        std::string read_err;
        bool disk_ok = read_ckpt_full_verified(fpath, compat_hash_, hdr, tmp_tokens,
                                               tmp_final_hidden, tmp_mtp_h_in,
                                               tmp_gdn_ple, tmp_qsa, tmp_dflash2, &read_err);
        if (disk_ok) {
            const size_t Ld = tmp_tokens.size();
            const size_t exp_kv   = Ld * kv_stride_b;
            const size_t exp_raw  = Ld * raw_stride_b;
            const size_t exp_pool = (Ld / static_cast<size_t>(cfg.idx_kpool)) * raw_stride_b;
            const size_t exp_qsa  = n_qsa_total * (2 * exp_kv + exp_raw + exp_pool);
            if (tmp_gdn_ple.size() != prefix_slot_bytes_ ||
                (prefix_qsa_bytes_ > 0 && tmp_qsa.size() != exp_qsa) ||
                static_cast<int32_t>(Ld) != best_disk_len) {
                disk_ok = false;
                read_err = "blob geometry mismatch";
            }
        }
        if (!disk_ok) {
            std::fprintf(stderr, "[strix-cache] WARN: rejecting corrupt/incompatible disk ckpt '%s': %s\n",
                         best_disk_fname.c_str(), read_err.c_str());
            std::lock_guard<std::mutex> lk(prefix_meta_mu_);
            for (size_t di = 0; di < disk_index_.size(); ++di) {
                if (disk_index_[di].filename == best_disk_fname) {
                    remove_disk_entry_at(di, /*unlink_file=*/true);
                    break;
                }
            }
            continue;
        }

        // Acquire a VRAM slot + PrefixCheckpoint slot for the disk-restored entry
        int32_t target_vs = -1;
        for (int32_t v = 0; v < prefix_max_slots_; ++v) {
            if (vram_slots_[v].ckpt_idx < 0) { target_vs = v; break; }
        }
        if (target_vs < 0) {
            std::vector<int32_t> incoming(prompt_tokens, prompt_tokens + n_prompt);
            target_vs = select_vram_victim_slot(prefix_ckpts_, vram_slots_, prefix_max_slots_, incoming, tag);
            const int32_t victim_cidx = vram_slots_[target_vs].ckpt_idx;
            if (!spill_vram_slot_to_host(target_vs)) {
                if (victim_cidx >= 0) {
                    std::lock_guard<std::mutex> lk(prefix_meta_mu_);
                    auto& vc = prefix_ckpts_[victim_cidx];
                    vc.valid = false;
                    vc.disk_backed = false;
                    vc.steer_tag = 0;
                    vc.vram_slot = -1;
                    vc.tokens.clear();
                    vc.disk_filename.clear();
                    free_host_spill(vc);
                }
                vram_slots_[target_vs].ckpt_idx = -1;
            }
        }

        int32_t cidx = -1;
        for (int32_t i = 0; i < kMaxPrefixCheckpoints; ++i) {
            if (!prefix_ckpts_[i].valid) { cidx = i; break; }
        }
        if (cidx < 0) {
            std::vector<int32_t> incoming(prompt_tokens, prompt_tokens + n_prompt);
            const bool inc_b = (hdr.flags & kCkptFlagBoundary) != 0;
            cidx = select_host_victim_ckpt(prefix_ckpts_, kMaxPrefixCheckpoints, incoming, inc_b, tag);
            if (cidx < 0) return 0;
            if (disk_cache_enabled() && prefix_ckpts_[cidx].host_spill.valid && !prefix_ckpts_[cidx].disk_backed) {
                (void)spill_ckpt_to_disk(prefix_ckpts_[cidx]);
            }
            std::lock_guard<std::mutex> lk(prefix_meta_mu_);
            free_host_spill(prefix_ckpts_[cidx]);
            prefix_ckpts_[cidx] = {};
        }

        auto& vs = vram_slots_[target_vs];
        if (!vs.qsa_buf.valid() && prefix_qsa_bytes_ > 0) {
            vs.qsa_buf = rt_.alloc_buffer(prefix_qsa_bytes_, /*host_cached=*/false, /*device_only=*/true);
        }
        if (dflash2_.valid() && !vs.dflash2_kv_buf.valid() && dflash2_.kv_backup_bytes() > 0) {
            vs.dflash2_kv_buf = rt_.alloc_buffer(dflash2_.kv_backup_bytes(), /*host_cached=*/false, /*device_only=*/true);
        }

        const size_t Ld = tmp_tokens.size();
        const size_t kv_b   = Ld * kv_stride_b;
        const size_t raw_b  = Ld * raw_stride_b;
        const size_t pool_b = (Ld / static_cast<size_t>(cfg.idx_kpool)) * raw_stride_b;

        std::vector<GpuCopySeg> gdn_segs{
            {prefix_state_pool_.buffer,
             prefix_state_pool_.offset + static_cast<size_t>(target_vs) * prefix_slot_bytes_,
             prefix_slot_bytes_}
        };
        if (!copy_host_to_gpu_segs(rt_, work_cb_, spill_staging_buf_, tmp_gdn_ple, gdn_segs)) {
            return 0;
        }
        if (!tmp_qsa.empty() && vs.qsa_buf.valid()) {
            std::vector<GpuCopySeg> qsa_segs;
            qsa_segs.reserve(n_qsa_total * 4);
            for (size_t q = 0; q < n_qsa_total; ++q) {
                qsa_segs.push_back({vs.qsa_buf.buffer, vs.qsa_buf.offset + qsa_k_off_[q], kv_b});
                qsa_segs.push_back({vs.qsa_buf.buffer, vs.qsa_buf.offset + qsa_v_off_[q], kv_b});
                qsa_segs.push_back({vs.qsa_buf.buffer, vs.qsa_buf.offset + qsa_raw_off_[q], raw_b});
                if (pool_b > 0) {
                    qsa_segs.push_back({vs.qsa_buf.buffer, vs.qsa_buf.offset + qsa_pool_off_[q], pool_b});
                }
            }
            if (!copy_host_to_gpu_segs(rt_, work_cb_, spill_staging_buf_, tmp_qsa, qsa_segs)) {
                return 0;
            }
        }
        if (!tmp_dflash2.empty() && vs.dflash2_kv_buf.valid()) {
            std::vector<GpuCopySeg> df_segs{
                {vs.dflash2_kv_buf.buffer, vs.dflash2_kv_buf.offset, tmp_dflash2.size()}
            };
            if (!copy_host_to_gpu_segs(rt_, work_cb_, spill_staging_buf_, tmp_dflash2, df_segs)) {
                return 0;
            }
        }

        {
            std::lock_guard<std::mutex> lk(prefix_meta_mu_);
            auto& dst = prefix_ckpts_[cidx];
            dst.valid           = true;
            dst.is_boundary     = (hdr.flags & kCkptFlagBoundary) != 0;
            dst.has_end_state   = (hdr.flags & kCkptFlagEndState) != 0;
            dst.disk_backed     = true;
            dst.disk_filename   = best_disk_fname;
            dst.steer_tag       = tag;
            dst.vram_slot       = target_vs;
            dst.lru_tick        = ++prefix_lru_tick_;
            dst.hit_count       = hdr.hit_count;
            dst.tokens          = std::move(tmp_tokens);
            dst.ple_prev_window = hdr.ple_prev_window;
            dst.mtp_kv_pos      = hdr.mtp_kv_pos;
            dst.argmax_tok      = hdr.argmax_tok;
            dst.final_hidden_0  = std::move(tmp_final_hidden);
            dst.mtp_h_in_0      = std::move(tmp_mtp_h_in);
            vs.ckpt_idx         = cidx;
            for (auto& d : disk_index_) {
                if (d.valid && d.filename == best_disk_fname) {
                    d.hit_count += 1;
                    d.lru_tick   = dst.lru_tick;
                    break;
                }
            }
        }

        best_idx            = cidx;
        best_len            = best_disk_len;
        best_live_kv_intact = false;
        promoted_from_disk  = true;
        break;
    }

    auto& src = prefix_ckpts_[best_idx];
    const size_t L = static_cast<size_t>(best_len);
    const size_t kv_bytes     = L * kv_stride_b;
    const size_t raw_bytes    = L * raw_stride_b;
    const size_t pool_blks    = L / static_cast<size_t>(cfg.idx_kpool);
    const size_t pool_bytes   = pool_blks * raw_stride_b;

    // If checkpoint was spilled to Host RAM, promote it back into a hot VRAM slot first!
    if (src.vram_slot < 0) {
        if (!src.host_spill.valid) return 0;
        int32_t target_vs = -1;
        for (int32_t v = 0; v < prefix_max_slots_; ++v) {
            if (vram_slots_[v].ckpt_idx < 0) { target_vs = v; break; }
        }
        if (target_vs < 0) {
            std::vector<int32_t> incoming(prompt_tokens, prompt_tokens + n_prompt);
            target_vs = select_vram_victim_slot(prefix_ckpts_, vram_slots_, prefix_max_slots_, incoming, tag);
            const int32_t victim_cidx = vram_slots_[target_vs].ckpt_idx;
            if (!spill_vram_slot_to_host(target_vs)) {
                if (victim_cidx >= 0) {
                    std::lock_guard<std::mutex> lk(prefix_meta_mu_);
                    auto& vc = prefix_ckpts_[victim_cidx];
                    vc.valid = false;
                    vc.disk_backed = false;
                    vc.steer_tag = 0;
                    vc.vram_slot = -1;
                    vc.tokens.clear();
                    vc.disk_filename.clear();
                    free_host_spill(vc);
                }
                vram_slots_[target_vs].ckpt_idx = -1;
            }
        }

        auto& vs = vram_slots_[target_vs];
        if (!vs.qsa_buf.valid() && prefix_qsa_bytes_ > 0) {
            vs.qsa_buf = rt_.alloc_buffer(prefix_qsa_bytes_, /*host_cached=*/false, /*device_only=*/true);
        }
        if (dflash2_.valid() && !vs.dflash2_kv_buf.valid() && dflash2_.kv_backup_bytes() > 0) {
            vs.dflash2_kv_buf = rt_.alloc_buffer(dflash2_.kv_backup_bytes(), /*host_cached=*/false, /*device_only=*/true);
        }

        std::vector<GpuCopySeg> gdn_segs{
            {prefix_state_pool_.buffer,
             prefix_state_pool_.offset + static_cast<size_t>(target_vs) * prefix_slot_bytes_,
             prefix_slot_bytes_}
        };
        if (!copy_host_to_gpu_segs(rt_, work_cb_, spill_staging_buf_, src.host_spill.gdn_ple_blob, gdn_segs)) {
            return 0;
        }
        if (!src.host_spill.qsa_blob.empty() && vs.qsa_buf.valid()) {
            std::vector<GpuCopySeg> qsa_segs;
            qsa_segs.reserve(n_qsa_total * 4);
            for (size_t q = 0; q < n_qsa_total; ++q) {
                qsa_segs.push_back({vs.qsa_buf.buffer, vs.qsa_buf.offset + qsa_k_off_[q], kv_bytes});
                qsa_segs.push_back({vs.qsa_buf.buffer, vs.qsa_buf.offset + qsa_v_off_[q], kv_bytes});
                qsa_segs.push_back({vs.qsa_buf.buffer, vs.qsa_buf.offset + qsa_raw_off_[q], raw_bytes});
                if (pool_bytes > 0) {
                    qsa_segs.push_back({vs.qsa_buf.buffer, vs.qsa_buf.offset + qsa_pool_off_[q], pool_bytes});
                }
            }
            if (!copy_host_to_gpu_segs(rt_, work_cb_, spill_staging_buf_, src.host_spill.qsa_blob, qsa_segs)) {
                return 0;
            }
        }
        if (!src.host_spill.dflash2_blob.empty() && vs.dflash2_kv_buf.valid()) {
            std::vector<GpuCopySeg> df_segs{
                {vs.dflash2_kv_buf.buffer, vs.dflash2_kv_buf.offset, src.host_spill.dflash2_blob.size()}
            };
            if (!copy_host_to_gpu_segs(rt_, work_cb_, spill_staging_buf_, src.host_spill.dflash2_blob, df_segs)) {
                return 0;
            }
        }
        {
            std::lock_guard<std::mutex> lk(prefix_meta_mu_);
            free_host_spill(src);
            src.vram_slot  = target_vs;
            vs.ckpt_idx    = best_idx;
        }
        promoted_from_host = true;
    }

    const auto& vs = vram_slots_[src.vram_slot];
    if (!best_live_kv_intact && !vs.qsa_buf.valid()) return 0;

    rt_.begin_cmd(work_cb_, true);
    {
        VkMemoryBarrier mb{};
        mb.sType         = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_TRANSFER_READ_BIT;
        vkCmdPipelineBarrier(work_cb_,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                             0, 1, &mb, 0, nullptr, 0, nullptr);
    }

    // Cross-session restore: GPU-copy [0..L-1] QSA + MTP KV & Indexer back from vs.qsa_buf (zero CPU WC reads!)
    if (!best_live_kv_intact) {
        for (size_t q = 0; q < n_qsa_total; ++q) {
            VkBufferCopy rk{qsa_k_off_[q], sc.k_cache[q].offset, kv_bytes};
            vkCmdCopyBuffer(work_cb_, vs.qsa_buf.buffer, sc.k_cache[q].buffer, 1, &rk);
            VkBufferCopy rv{qsa_v_off_[q], sc.v_cache[q].offset, kv_bytes};
            vkCmdCopyBuffer(work_cb_, vs.qsa_buf.buffer, sc.v_cache[q].buffer, 1, &rv);
            VkBufferCopy rr{qsa_raw_off_[q], sc.idx_k_raw_cache[q].offset, raw_bytes};
            vkCmdCopyBuffer(work_cb_, vs.qsa_buf.buffer, sc.idx_k_raw_cache[q].buffer, 1, &rr);
            if (pool_bytes > 0) {
                VkBufferCopy rp{qsa_pool_off_[q], sc.idx_k_pool_cache[q].offset, pool_bytes};
                vkCmdCopyBuffer(work_cb_, vs.qsa_buf.buffer, sc.idx_k_pool_cache[q].buffer, 1, &rp);
            }
        }
        // Clear any leftover MTP blk.40 tail [L .. high_water_pos_) written by an evicted longer side-request
        if (high_water_pos_ > best_len && n_qsa_total > static_cast<size_t>(weights_.n_qsa_layers)) {
            const size_t qm = static_cast<size_t>(weights_.n_qsa_layers);
            const size_t tail_toks = static_cast<size_t>(high_water_pos_ - best_len);
            vkCmdFillBuffer(work_cb_, sc.k_cache[qm].buffer, sc.k_cache[qm].offset + kv_bytes, tail_toks * kv_stride_b, 0u);
            vkCmdFillBuffer(work_cb_, sc.v_cache[qm].buffer, sc.v_cache[qm].offset + kv_bytes, tail_toks * kv_stride_b, 0u);
            vkCmdFillBuffer(work_cb_, sc.idx_k_raw_cache[qm].buffer, sc.idx_k_raw_cache[qm].offset + raw_bytes, tail_toks * raw_stride_b, 0u);
            const size_t hw_pool_blks = (static_cast<size_t>(high_water_pos_) + static_cast<size_t>(cfg.idx_kpool) - 1ULL)
                                      / static_cast<size_t>(cfg.idx_kpool);
            if (hw_pool_blks > pool_blks) {
                vkCmdFillBuffer(work_cb_, sc.idx_k_pool_cache[qm].buffer,
                                sc.idx_k_pool_cache[qm].offset + pool_bytes,
                                (hw_pool_blks - pool_blks) * raw_stride_b, 0u);
            }
        }
    }

    uint64_t off = 0;
    if (ple_conv_floats_ > 0 && sc.ple_conv_hist.valid()) {
        vk_.cmd_copy_f32(work_cb_, vs.gpu_base_bda + off, sc.ple_conv_hist.bda, ple_conv_floats_);
        off += align256(static_cast<size_t>(ple_conv_floats_) * sizeof(float));
    }
    const size_t gconv_stride = align256(static_cast<size_t>(gdn_conv_floats_) * sizeof(float));
    for (int32_t g = 0; g < n_gdn; ++g) {
        vk_.cmd_copy_f32(work_cb_, vs.gpu_base_bda + off, sc.gdn_conv_state[g].bda, gdn_conv_floats_);
        off += gconv_stride;
    }
    const size_t grec_stride = align256(static_cast<size_t>(gdn_rec_floats_) * sizeof(float));
    for (int32_t g = 0; g < n_gdn; ++g) {
        vk_.cmd_copy_f32(work_cb_, vs.gpu_base_bda + off, sc.gdn_rec_state[g].bda, gdn_rec_floats_);
        off += grec_stride;
    }
    // Always restore DFlash2 sliding-window KV ring (~20 MB, 0.18 ms) since ring slots wrap every 2048 tokens!
    if (dflash2_.valid() && vs.dflash2_kv_buf.valid()) {
        dflash2_.cmd_restore_kv(work_cb_, vs.dflash2_kv_buf.bda);
    }

    {
        VkMemoryBarrier mb{};
        mb.sType         = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_HOST_READ_BIT;
        vkCmdPipelineBarrier(work_cb_,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_HOST_BIT,
                             0, 1, &mb, 0, nullptr, 0, nullptr);
    }
    rt_.end_cmd(work_cb_);
    rt_.submit_and_wait(work_cb_);

    // Restore exact-length end-state (L == n_prompt) when matched
    if (best_len == n_prompt && src.has_end_state) {
        if (!src.final_hidden_0.empty() && sc.final_hidden.host_ptr) {
            std::memcpy(sc.final_hidden.host_ptr, src.final_hidden_0.data(),
                        src.final_hidden_0.size() * sizeof(float));
        }
        if (sc.argmax_out.host_ptr) {
            *static_cast<uint32_t*>(sc.argmax_out.host_ptr) = static_cast<uint32_t>(src.argmax_tok);
        }
        if (!src.mtp_h_in_0.empty()) {
            rt_.upload_to_buffer(sc.mtp_h_in, src.mtp_h_in_0.data(),
                                 src.mtp_h_in_0.size() * sizeof(float), 0);
        }
    }

    const double restore_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

    ple_.restore_prev_window(src.ple_prev_window);
    if (best_live_kv_intact) {
        active_kv_tokens_.resize(static_cast<size_t>(best_len));
    } else {
        active_kv_tokens_ = src.tokens;
        // Re-register restored session's tokens into dynamic 16K MTP shortlist after side-request reset
        if (shortlist_.valid()) {
            shortlist_.ensure_tokens(src.tokens.data(), best_len, weights_.output);
        }
        const double copied_mb = static_cast<double>(n_qsa_total * (2 * kv_bytes + raw_bytes + pool_bytes) + prefix_slot_bytes_) / (1024.0 * 1024.0);
        const char* tier_label = promoted_from_disk
            ? "Disk->GPU"
            : (promoted_from_host ? "Host-RAM->GPU" : "Cross-session GPU");
        std::printf("[strix-cache] %s restore: ckpt=%d vram=%d len=%d (%.1f MiB) in %.2f ms\n",
                    tier_label, best_idx, src.vram_slot, best_len, copied_mb, restore_ms);
        std::fflush(stdout);
    }

    cur_pos_             = best_len;
    mtp_kv_pos_          = src.mtp_kv_pos;
    high_water_pos_      = std::max(high_water_pos_, best_len);
    active_kv_steer_tag_ = tag;
    {
        std::lock_guard<std::mutex> lk(prefix_meta_mu_);
        src.hit_count += 1;
        src.lru_tick   = ++prefix_lru_tick_;
    }
    return best_len;
#endif
}

bool Qwen4Runner::eval_lm_head_from_final_hidden(float* out_logits) {
    if (!initialized_ || rt_.is_device_lost()) return false;
    if (nemochonk_) return nemochonk_->eval_lm_head_from_final_hidden(out_logits);
#if !STRIX_HAS_VULKAN
    (void)out_logits;
    return false;
#else
    const auto& cfg = weights_.cfg;
    auto& sc = scratch_;
    rt_.begin_cmd(work_cb_, true);
    rt_.cmd_barrier_transfer_to_compute(work_cb_);
    vk_.cmd_lm_head_and_argmax(work_cb_, weights_.output, sc, cfg, 1);
    rt_.cmd_barrier_host_read(work_cb_);
    rt_.end_cmd(work_cb_);
    rt_.submit_and_wait(work_cb_);
    if (rt_.is_device_lost()) return false;
    if (out_logits) {
        std::memcpy(out_logits, sc.logits.host_ptr, static_cast<size_t>(cfg.vocab_size) * sizeof(float));
    }
    return true;
#endif
}

void Qwen4Runner::record_layer(VkCommandBuffer cb,
                               const Qwen4LayerWeights& lw,
                               uint32_t start_pos,
                               uint32_t batch,
                               bool use_ctrl_block,
                               bool is_mtp,
                               bool is_tree_verify,
                               bool ffn_last_token_only,
                               bool skip_ffn,
                               uint32_t ffn_tail_tokens) {
#if !STRIX_HAS_VULKAN
    (void)cb; (void)lw; (void)start_pos; (void)batch; (void)use_ctrl_block;
    (void)is_mtp; (void)is_tree_verify; (void)ffn_last_token_only; (void)skip_ffn; (void)ffn_tail_tokens;
    return;
#else
    const auto& cfg = weights_.cfg;
    auto& sc = scratch_;

    const bool prof_this = (vk_prof_pool_ != VK_NULL_HANDLE && !is_mtp && lw.layer_idx >= 0 && lw.layer_idx < 40);
    const uint32_t pq_base = 16u + static_cast<uint32_t>(std::max(0, lw.layer_idx)) * 8u;
    if (prof_this) rt_.cmd_write_timestamp(cb, vk_prof_pool_, pq_base + 0u);

    // 1. Optional PLE 3-gram Engram injection (blk.1 only, BEFORE hc_attn_mix!)
    if (lw.has_ple && ple_.is_enabled()) {
        vk_.cmd_ple_inject(cb, lw, sc, cfg, batch, /*update_history=*/!is_tree_verify);
        rt_.cmd_barrier_compute(cb);
    }

    // 2. Pre-Attention Hyper-Connections mix: res_hc [B, 4, 2048] -> mixed [B, 2048] + inject [B, 4]
    //    When preceding layer's Post-FFN hc_combine fused this layer's hc_attn_norm into sc.hc_xn, skip Mode 0!
    const bool prev_fused_attn_norm = !is_mtp && (lw.layer_idx > 0) &&
                                      !(lw.has_ple && ple_.is_enabled()) &&
                                      lw.hc_attn_norm.valid();
    vk_.cmd_hc_mix(cb,
                   lw.hc_attn_norm,
                   lw.hc_attn_down_inject,
                   lw.hc_attn_down,
                   lw.hc_attn_inject,
                   lw.hc_attn_up,
                   sc.res_hc.bda, sc.hc_xn.bda, sc.hc_lo_inj.bda, sc.hc_up.bda,
                   sc.q8_act_q.bda, sc.q8_act_ds.bda, sc.mixed.bda,
                   static_cast<uint32_t>(cfg.d_model),
                   static_cast<uint32_t>(cfg.hc_count),
                   static_cast<uint32_t>(cfg.hc_low_rank),
                   cfg.rms_eps, batch, /*has_inject=*/true,
                   /*xn_already_ready=*/prev_fused_attn_norm);
    rt_.cmd_barrier_compute(cb);
    if (prof_this) rt_.cmd_write_timestamp(cb, vk_prof_pool_, pq_base + 1u);

    if (!is_mtp && probe_active_ && lw.layer_idx >= 0 && lw.layer_idx < cfg.n_layers && probe_hidden_buf_.bda != 0) {
        const uint64_t src_off = static_cast<uint64_t>(batch - 1u) * static_cast<uint64_t>(cfg.d_model) * sizeof(float);
        const uint64_t dst_off = static_cast<uint64_t>(lw.layer_idx) * static_cast<uint64_t>(cfg.d_model) * sizeof(float);
        vk_.cmd_copy_f32(cb, sc.mixed.bda + src_off, probe_hidden_buf_.bda + dst_off, static_cast<uint32_t>(cfg.d_model));
    }

    if (!is_mtp && active_drafter_) {
        active_drafter_->record_tap(cb, sc.mixed.bda, lw.layer_idx, batch);
        if (hadamard_attn_ && dflash2_.valid() && active_drafter_ == &dflash2_ &&
            dflash2_.target_layer_slot(lw.layer_idx) >= 0) {
            rt_.cmd_barrier_compute(cb);
        }
    } else if (!is_mtp && dflash2_.valid()) {
        const int32_t tap_slot = dflash2_.target_layer_slot(lw.layer_idx);
        if (tap_slot >= 0) {
            dflash2_.cmd_record_tap(cb, sc.mixed.bda, tap_slot, batch);
            if (hadamard_attn_) {
                rt_.cmd_barrier_compute(cb);
            }
        }
    }

    if (hadamard_attn_ && !is_mtp) {
        vk_.cmd_fwht(cb, sc.mixed.bda, static_cast<uint32_t>(cfg.d_model), batch * static_cast<uint32_t>(cfg.d_model));
        rt_.cmd_barrier_compute(cb);
    }

    // 3. Attention Sub-Block (30x Gated DeltaNet vs 10x QSA + MTP blk.40)
    // Note: vk_kernels cmd_linear now uses Direct-FP32 activations (zero quantize_q8_1 overhead!)
    if (lw.is_recurrent) {
        if (lw.attn_qkv_gate.valid()) {
            vk_.cmd_linear(cb, lw.attn_qkv_gate, sc.mixed.bda, sc.q8_act_q.bda, sc.q8_act_ds.bda,
                           sc.gdn_qkvz.bda, batch, /*x_already_q8=*/true);
        } else {
            vk_.cmd_linear(cb, lw.attn_qkv, sc.mixed.bda, sc.q8_act_q.bda, sc.q8_act_ds.bda,
                           sc.gdn_qkvz.bda, batch, true);
            vk_.cmd_linear(cb, lw.attn_gate, sc.mixed.bda, sc.q8_act_q.bda, sc.q8_act_ds.bda,
                           sc.gdn_qkvz.bda + 8192ULL * sizeof(float), batch, true);
        }

        if (lw.ssm_beta_alpha.valid()) {
            vk_.cmd_linear(cb, lw.ssm_beta_alpha, sc.mixed.bda, sc.q8_act_q.bda, sc.q8_act_ds.bda,
                           sc.gdn_ba.bda, batch, true);
        } else {
            vk_.cmd_linear(cb, lw.ssm_beta, sc.mixed.bda, sc.q8_act_q.bda, sc.q8_act_ds.bda,
                           sc.gdn_ba.bda, batch, true);
            vk_.cmd_linear(cb, lw.ssm_alpha, sc.mixed.bda, sc.q8_act_q.bda, sc.q8_act_ds.bda,
                           sc.gdn_ba.bda + 32ULL * sizeof(float), batch, true);
        }
        rt_.cmd_barrier_compute(cb);

        // Conv1d (k=4) + SiLU + per-head L2 norm (1e-6) + beta/decay gates
        vk_.cmd_gdn_conv_silu_l2(cb, lw, sc, cfg, batch, /*update_conv_state=*/!is_tree_verify);
        rt_.cmd_barrier_compute(cb);

        // Recurrence + fused RMSNorm * sigmoid(z) -> sc.gdn_y [batch, 4096]
        if (is_tree_verify) {
            vk_.cmd_gdn_tree_wy_verify(cb, lw, sc, cfg, batch, opts_.use_bf16_deltanet_state);
        } else {
            vk_.cmd_gdn_recurrence(cb, lw, sc, cfg, batch, opts_.use_bf16_deltanet_state);
        }
        rt_.cmd_barrier_compute(cb);

        // Output projection: ssm_out [4096 -> 2048] -> proj_out
        vk_.cmd_linear(cb, lw.ssm_out, sc.gdn_y.bda, sc.q8_act_q.bda, sc.q8_act_ds.bda,
                       sc.proj_out.bda, batch, /*x_already_q8=*/false);
        rt_.cmd_barrier_compute(cb);
    } else {
        // QSA + Lightning Indexer (all 5 projections run concurrently on Direct-FP32 mixed!)
        vk_.cmd_linear(cb, lw.attn_q, sc.mixed.bda, sc.q8_act_q.bda, sc.q8_act_ds.bda, sc.q_full.bda, batch, true);
        vk_.cmd_linear(cb, lw.attn_k, sc.mixed.bda, sc.q8_act_q.bda, sc.q8_act_ds.bda, sc.k_cur.bda, batch, true);
        vk_.cmd_linear(cb, lw.attn_v, sc.mixed.bda, sc.q8_act_q.bda, sc.q8_act_ds.bda, sc.v_cur.bda, batch, true);
        if (lw.idx_q_proj.valid()) {
            vk_.cmd_linear(cb, lw.idx_q_proj, sc.mixed.bda, sc.q8_act_q.bda, sc.q8_act_ds.bda, sc.idx_q.bda, batch, true);
            vk_.cmd_linear(cb, lw.idx_k_proj, sc.mixed.bda, sc.q8_act_q.bda, sc.q8_act_ds.bda, sc.idx_k_raw.bda, batch, true);
        }
        rt_.cmd_barrier_compute(cb);

        vk_.cmd_qsa_qkv_rope_and_index(cb, lw, sc, cfg, start_pos, batch, use_ctrl_block, is_mtp);
        rt_.cmd_barrier_compute(cb);
        if (!should_skip_qsa_indexer_tidal(opts_.tidal_qsa_stride, is_mtp, lw.qsa_slot)) {
            vk_.cmd_qsa_indexer_topk(cb, lw, sc, cfg, start_pos, batch, use_ctrl_block, is_mtp);
            rt_.cmd_barrier_compute(cb);
        }
        vk_.cmd_qsa_attention(cb, lw, sc, cfg, start_pos, batch, use_ctrl_block, is_mtp, is_tree_verify);
        rt_.cmd_barrier_compute(cb);

        vk_.cmd_linear(cb, lw.attn_output, sc.attn_out.bda, sc.q8_act_q.bda, sc.q8_act_ds.bda,
                       sc.proj_out.bda, batch, /*x_already_q8=*/false);
        rt_.cmd_barrier_compute(cb);
    }

    if (!is_mtp && steer_enabled_ && lw.layer_idx >= 0 && lw.layer_idx < kMaxSteerLayers && steer_slot_active_[lw.layer_idx * 2]) {
        vk_.cmd_rank1_steer(cb, sc.proj_out.bda,
                            steer_buf_.bda + static_cast<uint64_t>(lw.layer_idx * 2) * kSteerSlotBytes,
                            static_cast<uint32_t>(cfg.d_model), batch);
        rt_.cmd_barrier_compute(cb);
    }

    // 4. Post-Attention Hyper-Connections combine (+ fused Pre-FFN RMSNorm when full batch enters FFN!)
    if (prof_this) rt_.cmd_write_timestamp(cb, vk_prof_pool_, pq_base + 2u);
    const uint32_t eff_ffn_tail = (ffn_tail_tokens > 0u) ? ffn_tail_tokens : (ffn_last_token_only ? 1u : 0u);
    const uint32_t ffn_batch = (eff_ffn_tail > 0u && eff_ffn_tail < batch) ? eff_ffn_tail : batch;
    const uint64_t ffn_res_bda = (ffn_batch < batch)
        ? (sc.res_hc.bda + static_cast<uint64_t>(batch - ffn_batch) * static_cast<uint64_t>(cfg.hc_dim()) * sizeof(float))
        : sc.res_hc.bda;
    const bool fuse_post_attn_norm = !skip_ffn && (ffn_batch == batch) && lw.hc_ffn_norm.valid();
    vk_.cmd_hc_combine(cb, sc.res_hc.bda, sc.proj_out.bda, sc.hc_lo_inj.bda,
                       static_cast<uint32_t>(cfg.hc_low_rank),
                       static_cast<uint32_t>(cfg.hc_low_rank + cfg.hc_count),
                       static_cast<uint32_t>(cfg.d_model),
                       static_cast<uint32_t>(cfg.hc_count),
                       batch,
                       fuse_post_attn_norm ? lw.hc_ffn_norm.bda : 0ul,
                       fuse_post_attn_norm ? sc.hc_xn.bda : 0ul,
                       cfg.rms_eps);
    rt_.cmd_barrier_compute(cb);

    if (skip_ffn) {
        return;
    }

    // 5. Pre-FFN Hyper-Connections mix
    vk_.cmd_hc_mix(cb,
                   lw.hc_ffn_norm,
                   lw.hc_ffn_down_inject,
                   lw.hc_ffn_down,
                   lw.hc_ffn_inject,
                   lw.hc_ffn_up,
                   ffn_res_bda, sc.hc_xn.bda, sc.hc_lo_inj.bda, sc.hc_up.bda,
                   sc.q8_act_q.bda, sc.q8_act_ds.bda, sc.mixed.bda,
                   static_cast<uint32_t>(cfg.d_model),
                   static_cast<uint32_t>(cfg.hc_count),
                   static_cast<uint32_t>(cfg.hc_low_rank),
                   cfg.rms_eps, ffn_batch, /*has_inject=*/true,
                   /*xn_already_ready=*/fuse_post_attn_norm);
    rt_.cmd_barrier_compute(cb);

    if (hadamard_moe_in_ && !is_mtp) {
        vk_.cmd_fwht(cb, sc.mixed.bda, static_cast<uint32_t>(cfg.d_model), ffn_batch * static_cast<uint32_t>(cfg.d_model));
        rt_.cmd_barrier_compute(cb);
    }

    // 6. MoE FFN (256 experts Top-8 + 1 gated shared expert)
    if (prof_this) rt_.cmd_write_timestamp(cb, vk_prof_pool_, pq_base + 3u);
    vk_.cmd_moe_router(cb, lw, sc, cfg, ffn_batch,
                       opts_.adaptive_k_threshold,
                       opts_.adaptive_k_min,
                       is_tree_verify ? opts_.moe_spec_budget : 0);
    if (prof_this) rt_.cmd_write_timestamp(cb, vk_prof_pool_, pq_base + 4u);
    const bool use_gpu_direct_dp = (!is_mtp && gpu_direct_dual_prec_ && lw.dual_prec_bda_table != 0ul);
    const bool use_dynamic_slab = (!use_gpu_direct_dp && !is_mtp && dynamic_slab_mode_ && lw.routed_moe_dynamic_slab &&
                                   expert_mgr_.is_initialized() && sc.moe_cpu_xfer.valid() &&
                                   sc.moe_slab_descs.valid() && sc.moe_slab_tok_ranges.valid() &&
                                   lw.layer_idx >= 0 && lw.layer_idx < static_cast<int32_t>(cpu_moe_views_.size()));
    const bool use_expert_mgr = (!use_gpu_direct_dp && !is_mtp && !use_dynamic_slab && expert_mgr_.is_initialized() && sc.moe_cpu_xfer.valid() &&
                                 lw.layer_idx >= 0 && lw.layer_idx < static_cast<int32_t>(cpu_moe_views_.size()));
    const bool forced_cpu_moe = !use_gpu_direct_dp && (lw.routed_moe_on_cpu ||
                                (use_expert_mgr && expert_mgr_.is_layer_forced_cpu(static_cast<uint32_t>(lw.layer_idx))));

    if (use_gpu_direct_dp) {
        const bool router_q8_ready = !((ffn_batch >= 32u) && rt_.caps().has_coop_matrix_f16);
        vk_.cmd_moe_dual_prec_direct(cb, lw, sc, cfg, ffn_batch, router_q8_ready);
        rt_.cmd_barrier_compute(cb);
        if (prof_this) rt_.cmd_write_timestamp(cb, vk_prof_pool_, pq_base + 5u);
    } else if (use_dynamic_slab) {
        // Strata-style Per-Expert Dynamic LFU/LRU VRAM Slab Cache:
        //   1. Copy router outputs + mixed input to host-cached transfer buffer & sync GPU.
        //   2. Resolve active routed experts against Tier 0 VRAM slabs (promote cold-fill or 2-hit misses).
        //   3. Execute GPU-hit (and newly promoted) experts directly from dynamic slab BDAs on GPU,
        //      and ONLY unpromoted cold-miss experts on CPU!
        {
            VkMemoryBarrier mb{};
            mb.sType         = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
            mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
            mb.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
            vkCmdPipelineBarrier(cb,
                                 VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                 VK_PIPELINE_STAGE_TRANSFER_BIT,
                                 0, 1, &mb, 0, nullptr, 0, nullptr);
        }

        const auto& lay = sc.moe_cpu_layout;
        const size_t ffn_b    = static_cast<size_t>(ffn_batch);
        const size_t d_bytes  = ffn_b * static_cast<size_t>(cfg.d_model) * sizeof(float);
        const size_t id_bytes = ffn_b * static_cast<size_t>(cfg.top_k) * sizeof(uint32_t);
        const size_t wt_bytes = ffn_b * static_cast<size_t>(cfg.top_k) * sizeof(float);
        const size_t ak_bytes = ffn_b * sizeof(uint32_t);

        auto copy_to_xfer = [&](const VkBufferRef& src, size_t dst_off, size_t bytes) {
            VkBufferCopy cpy{src.offset, sc.moe_cpu_xfer.offset + dst_off, bytes};
            vkCmdCopyBuffer(cb, src.buffer, sc.moe_cpu_xfer.buffer, 1, &cpy);
        };
        copy_to_xfer(sc.mixed,         lay.mixed_off,        d_bytes);
        copy_to_xfer(sc.topk_ids,      lay.topk_ids_off,     id_bytes);
        copy_to_xfer(sc.topk_weights,  lay.topk_weights_off, wt_bytes);
        copy_to_xfer(sc.topk_active_k, lay.topk_act_k_off,   ak_bytes);

        rt_.cmd_barrier_host_read(cb);
        rt_.end_cmd(cb);

        const uint32_t u_layer = static_cast<uint32_t>(lw.layer_idx);
        const uint32_t u_n_exp = static_cast<uint32_t>(cfg.n_experts);
        const uint32_t u_topk  = static_cast<uint32_t>(cfg.top_k);
        const auto& view       = cpu_moe_views_[static_cast<size_t>(lw.layer_idx)];

        // True CPU-GPU overlapped Fate prefetch (arXiv:2502.12224):
        // Submit cb (Layer L-1 MoE + Layer L Attn + Layer L Router) asynchronously, then while the GPU
        // executes (~0.9 ms), project saved h_{L-1} through Layer L's router gate on CPU (~25 us) and
        // prefetch predicted Layer L experts into unpinned Tier 0 slots before waiting on slab_fence_!
        const bool prof_slab = (std::getenv("STRIX_PROFILE_SLAB") != nullptr);
        const auto t_sync0 = prof_slab ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        if (opts_.enable_async_prefetch && slab_fence_ != VK_NULL_HANDLE &&
            fate_pending_layer_ == u_layer && fate_pending_toks_ > 0u &&
            view.router_gate_host != nullptr && u_n_exp > 0u && u_n_exp <= 256u &&
            cfg.d_model > 0 && cfg.d_model <= 8192) {
            rt_.submit_async(cb, slab_fence_);
            const int32_t D = cfg.d_model;
            uint32_t pred_ids[256];
            uint8_t  pred_seen[256]{};
            uint32_t n_pred = 0u;
            float logits_e[256];
            for (uint32_t ti = 0; ti < fate_pending_toks_; ++ti) {
                const float* hb = fate_pending_h_.data() + static_cast<size_t>(ti) * static_cast<size_t>(D);
                for (uint32_t e = 0; e < u_n_exp; ++e) {
                    logits_e[e] = fate_router_dot_row(
                        view.router_gate_type, view.router_gate_host, e, D, hb);
                }
                const uint32_t pk = std::min<uint32_t>(u_topk, u_n_exp);
                for (uint32_t k = 0; k < pk; ++k) {
                    float best_v = -1e30f;
                    uint32_t best_e = 0u;
                    for (uint32_t e = 0; e < u_n_exp; ++e) {
                        if (logits_e[e] > best_v) {
                            best_v = logits_e[e];
                            best_e = e;
                        }
                    }
                    logits_e[best_e] = -1e30f;
                    if (!pred_seen[best_e]) {
                        pred_seen[best_e] = 1u;
                        pred_ids[n_pred++] = best_e;
                    }
                }
            }
            fate_pending_layer_ = UINT32_MAX;
            fate_pending_toks_  = 0u;
            if (n_pred > 0u) {
                fate_pred_layer_ = u_layer;
                fate_pred_exps_.assign(pred_ids, pred_ids + n_pred);
                (void)expert_mgr_.prefetch_experts_speculative(u_layer, pred_ids, n_pred, /*respect_admission=*/true);
            }
            rt_.wait_fence(slab_fence_);
        } else {
            fate_pending_layer_ = UINT32_MAX;
            fate_pending_toks_  = 0u;
            rt_.submit_and_wait(cb);
        }
        // Safe to release previous layer's GPU slab pins now that the GPU finished reading them!
        release_pending_slab_pins();
        const auto t_sync1 = prof_slab ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};

        uint8_t* xbase = static_cast<uint8_t*>(sc.moe_cpu_xfer.host_ptr);
        const auto* topk_ids_ptr = reinterpret_cast<const uint32_t*>(xbase + lay.topk_ids_off);
        const auto* topk_wts_ptr = reinterpret_cast<const float*>(xbase + lay.topk_weights_off);
        const auto* topk_ak_ptr  = reinterpret_cast<const uint32_t*>(xbase + lay.topk_act_k_off);
        const auto* mixed_ptr    = reinterpret_cast<const float*>(xbase + lay.mixed_off);
        if (!dump_moe_states_path_.empty() && u_layer < dump_moe_states_.size()) {
            const size_t D = static_cast<size_t>(cfg.d_model);
            constexpr size_t kMaxCalToks = 2048u;
            auto& dst = dump_moe_states_[u_layer];
            for (uint32_t b = 0; b < ffn_batch && (dst.size() / D) < kMaxCalToks; ++b) {
                const float* row = mixed_ptr + static_cast<size_t>(b) * D;
                const size_t base_i = dst.size();
                dst.resize(base_i + D);
                for (size_t j = 0; j < D; ++j) dst[base_i + j] = f32_to_fp16(row[j]);
            }
            if (u_layer + 1u == dump_moe_states_.size() && (dst.size() / D) >= kMaxCalToks) {
                std::ofstream ofs(dump_moe_states_path_, std::ios::binary | std::ios::trunc);
                if (ofs) {
                    const uint32_t nl = static_cast<uint32_t>(dump_moe_states_.size());
                    const uint32_t dim_u = static_cast<uint32_t>(D);
                    const uint32_t ver = 1u;
                    ofs.write("Q4HS", 4);
                    ofs.write(reinterpret_cast<const char*>(&ver), 4);
                    ofs.write(reinterpret_cast<const char*>(&nl), 4);
                    ofs.write(reinterpret_cast<const char*>(&dim_u), 4);
                    for (uint32_t l = 0; l < nl; ++l) {
                        const uint32_t ntok = static_cast<uint32_t>(dump_moe_states_[l].size() / D);
                        ofs.write(reinterpret_cast<const char*>(&ntok), 4);
                    }
                    for (uint32_t l = 0; l < nl; ++l) {
                        if (!dump_moe_states_[l].empty()) {
                            ofs.write(reinterpret_cast<const char*>(dump_moe_states_[l].data()),
                                      static_cast<std::streamsize>(dump_moe_states_[l].size() * sizeof(uint16_t)));
                        }
                    }
                    std::fprintf(stderr, "[strix-cal] Auto-flushed real MoE hidden states (%u layers x %zu toks) -> %s\n",
                                 nl, kMaxCalToks, dump_moe_states_path_.c_str());
                }
                dump_moe_states_path_.clear();
                dump_moe_states_.clear();
            }
        }

        // Deduplicate active expert IDs and track per-chunk frequency (prevents prefill thrashing)
        uint32_t unique_exps[256];
        uint32_t unique_counts[256];
        int16_t  exp_to_u[256];
        std::fill_n(exp_to_u, std::min<uint32_t>(u_n_exp, 256u), static_cast<int16_t>(-1));
        uint32_t uk = 0u;
        for (uint32_t b = 0; b < ffn_batch; ++b) {
            const uint32_t ak = std::min<uint32_t>(u_topk, topk_ak_ptr[b]);
            for (uint32_t k = 0; k < ak; ++k) {
                const size_t p = static_cast<size_t>(b) * u_topk + k;
                const uint32_t eid = topk_ids_ptr[p];
                if (eid < u_n_exp && eid < 256u && topk_wts_ptr[p] > 0.0f) {
                    int16_t ui = exp_to_u[eid];
                    if (ui < 0) {
                        exp_to_u[eid] = static_cast<int16_t>(uk);
                        unique_exps[uk]   = eid;
                        unique_counts[uk] = 1u;
                        ++uk;
                    } else {
                        ++unique_counts[ui];
                    }
                }
            }
        }

        uint32_t resolved_slots[256];
        uint32_t miss_indices[256];
        uint64_t slot_bdas[256];
        uint32_t miss_count = 0u;
        if (uk > 0u) {
            expert_mgr_.wait_and_resolve(u_layer, unique_exps, uk,
                                         resolved_slots, miss_indices, &miss_count, slot_bdas);
            expert_mgr_.record_profile_activations(u_layer, unique_exps, uk);
            // Measure zero-weight Fate cross-layer prediction Recall@K against Layer L's true routed experts
            if (fate_pred_layer_ == u_layer && !fate_pred_exps_.empty()) {
                uint32_t matched = 0u;
                uint32_t pref_hits = 0u;
                for (uint32_t i = 0; i < uk; ++i) {
                    const uint32_t eid = unique_exps[i];
                    if (std::find(fate_pred_exps_.begin(), fate_pred_exps_.end(), eid) != fate_pred_exps_.end()) {
                        ++matched;
                        if (resolved_slots[i] != UINT32_MAX && slot_bdas[i] != 0ul) {
                            ++pref_hits;
                        }
                    }
                }
                expert_mgr_.record_fate_prediction_accuracy(matched, uk);
                if (pref_hits > 0u) {
                    expert_mgr_.record_fate_prefetch_hit(pref_hits);
                }
                fate_pred_layer_ = UINT32_MAX;
                fate_pred_exps_.clear();
            }
        }

        pending_slab_layer_ = u_layer;
        pending_slab_pins_.clear();
        for (uint32_t i = 0; i < uk; ++i) {
            if (resolved_slots[i] != UINT32_MAX && slot_bdas[i] != 0ul) {
                pending_slab_pins_.push_back(unique_exps[i]);
            }
        }

        const auto t_res1 = prof_slab ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        // Promote cold-fill or Strata-admitted misses into Tier 0 VRAM slabs (pinned for this layer's GPU dispatch!)
        // In Dual-Precision STRIXE2 mode, cold HTQ2 misses execute directly over zero-copy Tier-1 GPU BDA
        // at PCIe Gen3 x16 speed (~70 us), so skip synchronous promotion during prefill (ffn_batch > 8) and
        // cap synchronous decode promotions to <= 1/layer to eliminate WDDM vkQueueSubmit/Wait stalls!
        const bool pool_full = (expert_mgr_.tier0_resident_count() >= expert_mgr_.tier0_capacity());
        const uint64_t kHtq2Tag = static_cast<uint64_t>(ExpertSlabQuantTag::Strixe2Htq2);
        uint32_t sync_promos_this_layer = 0u;
        uint64_t tier1_bdas[256]{};
        for (uint32_t mi = 0; mi < miss_count; ++mi) {
            const uint32_t u_idx = miss_indices[mi];
            const uint32_t eid   = unique_exps[u_idx];
            const bool is_htq2_cold = has_strixe2_cold_ &&
                (expert_mgr_.get_expert_aux_tag(ExpertKey::make(u_layer, eid)) == kHtq2Tag);
            if (is_htq2_cold && (ffn_batch > 8u || sync_promos_this_layer >= 1u)) {
                tier1_bdas[u_idx] = expert_mgr_.acquire_tier1_gpu_bda(ExpertKey::make(u_layer, eid));
                continue;
            }
            if (ffn_batch > 16u && pool_full && unique_counts[u_idx] < 2u) {
                continue;
            }
            uint64_t promo_bda = 0ul;
            const uint32_t sidx = expert_mgr_.admit_and_promote_to_tier0(
                ExpertKey::make(u_layer, eid), &promo_bda, /*pin_on_success=*/true);
            if (sidx != UINT32_MAX && promo_bda != 0ul) {
                resolved_slots[u_idx] = sidx;
                slot_bdas[u_idx]      = promo_bda;
                pending_slab_pins_.push_back(eid);
                ++sync_promos_this_layer;
            } else if (is_htq2_cold) {
                tier1_bdas[u_idx] = expert_mgr_.acquire_tier1_gpu_bda(ExpertKey::make(u_layer, eid));
            }
        }
        if (prof_slab) {
            const auto t_pro1 = std::chrono::steady_clock::now();
            static uint64_t s_calls = 0, s_t1_hits = 0, s_promos = 0, s_misses = 0;
            static double s_sync_ms = 0, s_res_ms = 0, s_pro_ms = 0;
            ++s_calls;
            s_promos += sync_promos_this_layer;
            s_misses += miss_count;
            for (uint32_t i = 0; i < uk; ++i) if (tier1_bdas[i] != 0ULL) ++s_t1_hits;
            s_sync_ms += std::chrono::duration<double, std::milli>(t_sync1 - t_sync0).count();
            s_res_ms  += std::chrono::duration<double, std::milli>(t_res1 - t_sync1).count();
            s_pro_ms  += std::chrono::duration<double, std::milli>(t_pro1 - t_res1).count();
            if ((s_calls % 400u) == 0u) {
                std::fprintf(stderr,
                             "[slab-prof] 400L(10 passes): sync=%.1fms (%.2fms/L) res=%.1fms pro+t1=%.1fms "
                             "misses=%llu t1_bda=%llu promos=%llu batch=%u\n",
                             s_sync_ms, s_sync_ms / 400.0, s_res_ms, s_pro_ms,
                             static_cast<unsigned long long>(s_misses),
                             static_cast<unsigned long long>(s_t1_hits),
                             static_cast<unsigned long long>(s_promos),
                             ffn_batch);
                s_sync_ms = s_res_ms = s_pro_ms = 0.0;
                s_misses = s_t1_hits = s_promos = 0;
            }
        }

        // Build per-hit GPU slab descriptor list (Native GGUF) + HTQ2 cold-expert groups (STRIXE2)
        // + CPU-miss lists (Native GGUF vs STRIXE2 HTQ2).
        auto* descs       = static_cast<MoeSlabHitDesc*>(sc.moe_slab_descs.host_ptr);
        auto* tok_ranges  = static_cast<uint32_t*>(sc.moe_slab_tok_ranges.host_ptr);
        auto* native_groups = (ffn_batch > 1u && sc.moe_slab_groups.valid())
            ? static_cast<StrixExpertGroup*>(sc.moe_slab_groups.host_ptr)
            : nullptr;
        auto* htq2_groups = (has_strixe2_cold_ && sc.htq2_groups.valid())
            ? static_cast<StrixExpertGroup*>(sc.htq2_groups.host_ptr)
            : nullptr;
        const size_t total_pairs = ffn_b * static_cast<size_t>(u_topk);
        if (slab_miss_wts_.size() < total_pairs) {
            slab_miss_wts_.resize(total_pairs);
        }
        struct Htq2CpuMissItem {
            uint32_t tok_idx;
            uint32_t expert_id;
            float    weight;
        };
        std::vector<Htq2CpuMissItem> htq2_cpu_misses;
        uint32_t n_gpu_hits        = 0u;
        uint32_t n_native_groups   = 0u;
        uint32_t n_htq2_gpu_hits   = 0u;
        uint32_t n_htq2_groups     = 0u;
        uint32_t n_native_cpu_miss = 0u;

        for (uint32_t b = 0; b < ffn_batch; ++b) {
            const uint32_t start_h = n_gpu_hits;
            const uint32_t ak = std::min<uint32_t>(u_topk, topk_ak_ptr[b]);
            for (uint32_t k = 0; k < u_topk; ++k) {
                const size_t p = static_cast<size_t>(b) * u_topk + k;
                slab_miss_wts_[p] = 0.0f;
                if (k >= ak) continue;
                const uint32_t eid = topk_ids_ptr[p];
                const float    w   = topk_wts_ptr[p];
                if (eid >= u_n_exp || eid >= 256u || w <= 0.0f) continue;
                const int16_t ui = exp_to_u[eid];
                const uint64_t bda = (ui >= 0) ? slot_bdas[ui] : 0ul;
                if (bda != 0ul) {
                    const uint32_t slot_idx = resolved_slots[ui];
                    const bool is_htq2_slab = has_strixe2_cold_ && (htq2_groups != nullptr) &&
                                              (slot_idx != UINT32_MAX) &&
                                              (expert_mgr_.slot_aux_tag(slot_idx) == kHtq2Tag);
                    if (is_htq2_slab) {
                        // Append into deduplicated StrixExpertGroup (max 5 tokens per group, slab BDA in _pad0/_pad1)
                        uint32_t g_found = n_htq2_groups;
                        for (uint32_t g = 0u; g < n_htq2_groups; ++g) {
                            if (htq2_groups[g].expert_id == eid && htq2_groups[g].count < 5u) {
                                g_found = g;
                                break;
                            }
                        }
                        if (g_found == n_htq2_groups) {
                            StrixExpertGroup& grp = htq2_groups[n_htq2_groups++];
                            std::memset(&grp, 0, sizeof(grp));
                            grp.expert_id = eid;
                            grp.count     = 0u;
                            grp._pad0     = static_cast<uint32_t>(bda & 0xFFFFFFFFull);
                            grp._pad1     = static_cast<uint32_t>(bda >> 32);
                        }
                        StrixExpertGroup& dst = htq2_groups[g_found];
                        const uint32_t slot = dst.count++;
                        dst.pair_idx[slot] = static_cast<uint32_t>(p);
                        dst.tok_idx[slot]  = b;
                        dst.weight[slot]   = w;
                        ++n_htq2_gpu_hits;
                    } else {
                        const uint32_t hit_idx = n_gpu_hits++;
                        MoeSlabHitDesc& d = descs[hit_idx];
                        d.gate_bda = bda + view.slab_gate_off;
                        d.up_bda   = bda + view.slab_up_off;
                        d.down_bda = bda + view.slab_down_off;
                        d.tok_idx  = b;
                        d.weight   = w;
                        if (native_groups != nullptr) {
                            uint32_t g_found = n_native_groups;
                            for (uint32_t g = 0u; g < n_native_groups; ++g) {
                                if (native_groups[g].expert_id == eid && native_groups[g].count < 5u) {
                                    g_found = g;
                                    break;
                                }
                            }
                            if (g_found == n_native_groups) {
                                StrixExpertGroup& grp = native_groups[n_native_groups++];
                                std::memset(&grp, 0, sizeof(grp));
                                grp.expert_id = eid;
                                grp.count     = 0u;
                                grp._pad0     = static_cast<uint32_t>(bda & 0xFFFFFFFFull);
                                grp._pad1     = static_cast<uint32_t>(bda >> 32);
                            }
                            StrixExpertGroup& dst = native_groups[g_found];
                            const uint32_t slot = dst.count++;
                            dst.pair_idx[slot] = hit_idx;
                            dst.tok_idx[slot]  = b;
                            dst.weight[slot]   = w;
                        }
                    }
                } else {
                    const bool is_htq2_miss = has_strixe2_cold_ &&
                        (expert_mgr_.get_expert_aux_tag(ExpertKey::make(u_layer, eid)) == kHtq2Tag);
                    if (is_htq2_miss) {
                        const uint64_t t1_bda = (htq2_groups != nullptr && ui >= 0) ? tier1_bdas[ui] : 0ULL;
                        if (t1_bda != 0ULL) {
                            uint32_t g_found = n_htq2_groups;
                            for (uint32_t g = 0u; g < n_htq2_groups; ++g) {
                                if (htq2_groups[g].expert_id == eid && htq2_groups[g].count < 5u) {
                                    g_found = g;
                                    break;
                                }
                            }
                            if (g_found == n_htq2_groups) {
                                StrixExpertGroup& grp = htq2_groups[n_htq2_groups++];
                                std::memset(&grp, 0, sizeof(grp));
                                grp.expert_id = eid;
                                grp.count     = 0u;
                                grp._pad0     = static_cast<uint32_t>(t1_bda & 0xFFFFFFFFull);
                                grp._pad1     = static_cast<uint32_t>(t1_bda >> 32);
                            }
                            StrixExpertGroup& dst = htq2_groups[g_found];
                            const uint32_t slot = dst.count++;
                            dst.pair_idx[slot] = static_cast<uint32_t>(p);
                            dst.tok_idx[slot]  = b;
                            dst.weight[slot]   = w;
                            ++n_htq2_gpu_hits;
                        } else {
                            htq2_cpu_misses.push_back(Htq2CpuMissItem{b, eid, w});
                        }
                    } else {
                        slab_miss_wts_[p] = w;
                        ++n_native_cpu_miss;
                    }
                }
            }
            tok_ranges[b * 2u + 0u] = start_h;
            tok_ranges[b * 2u + 1u] = n_gpu_hits - start_h;
        }

        // Concurrent Dual-Bus GPU+CPU Execution on Misses (Zero Quality Loss, Bit-Exact IEEE-754):
        // When both GPU work (Tier-0 hit experts + shared expert) and CPU cold-miss work exist,
        // submit GPU dispatches asynchronously FIRST (with has_cpu_miss=false), compute CPU cold misses
        // concurrently on AVX2/AVX-512 threads while the GPU executes at full GDDR6 bandwidth, then
        // wait on slab_fence_ and add moe_slab_cpu_out into proj_out (MODE 5) before HC combine!
        const bool has_any_cpu_miss = (n_native_cpu_miss > 0u) || !htq2_cpu_misses.empty();
        const bool can_overlap_gpu_cpu = has_any_cpu_miss &&
                                         (n_gpu_hits > 0u || n_htq2_gpu_hits > 0u) &&
                                         (slab_fence_ != VK_NULL_HANDLE);
        const bool router_q8_ready = !((ffn_batch >= 32u) && rt_.caps().has_coop_matrix_f16);

        if (can_overlap_gpu_cpu) {
            vk_.invalidate_q8();
            rt_.begin_cmd(cb, true);
            rt_.cmd_barrier_transfer_to_compute(cb);
            vk_.cmd_moe_slab_dispatch(cb, lw, sc, cfg, ffn_batch, n_gpu_hits,
                                      /*has_cpu_miss=*/false, router_q8_ready,
                                      n_native_groups,
                                      static_cast<uint32_t>(view.slab_gate_off),
                                      static_cast<uint32_t>(view.slab_up_off),
                                      static_cast<uint32_t>(view.slab_down_off));
            if (n_htq2_groups > 0u) {
                rt_.cmd_barrier_compute(cb);
                vk_.cmd_htq2_slab_dispatch(cb, lw, sc, cfg, ffn_batch, n_htq2_groups, n_htq2_gpu_hits,
                                           /*accumulate_into_proj_out=*/true, /*swiglu_limit=*/1e30f);
            }
            rt_.end_cmd(cb);
            rt_.submit_async(cb, slab_fence_);
        }

        if (has_any_cpu_miss) {
            expert_mgr_.record_cpu_split();
            auto* cpu_out = static_cast<float*>(sc.moe_slab_cpu_out.host_ptr);
            const size_t D = static_cast<size_t>(cfg.d_model);
            if (n_native_cpu_miss > 0u) {
                run_qwen4_cpu_moe_routed_only(lw, &view, cfg, mixed_ptr, topk_ids_ptr,
                                              slab_miss_wts_.data(), topk_ak_ptr, cpu_out, ffn_batch);
            } else {
                std::memset(cpu_out, 0, ffn_b * D * sizeof(float));
            }
            if (!htq2_cpu_misses.empty()) {
                const FlatQuantLayerFactors* fq_lf = lw.strixe2_flatquant_absorbed
                    ? flatquant_factors_.for_layer(u_layer) : nullptr;
                htq2_cpu_x_rot_.resize(ffn_b * D);
                std::vector<uint8_t> tok_rot_ready(ffn_b, 0u);
                std::vector<float> tmp_fq;
                for (const auto& item : htq2_cpu_misses) {
                    const uint32_t tb = item.tok_idx;
                    float* x_rot_b = htq2_cpu_x_rot_.data() + static_cast<size_t>(tb) * D;
                    if (!tok_rot_ready[tb]) {
                        const float* x_in_b = mixed_ptr + static_cast<size_t>(tb) * D;
                        if (fq_lf && fq_lf->valid()) {
                            tmp_fq.resize(D);
                            flatquant_kronecker_apply_cpu(x_in_b, fq_lf->p_l.data(), fq_lf->p_r.data(),
                                                          fq_lf->kron_m, fq_lf->kron_n, tmp_fq.data(), /*inverse=*/false);
                            wht64_vector(tmp_fq.data(), x_rot_b, D);
                        } else {
                            wht64_vector(x_in_b, x_rot_b, D);
                        }
                        tok_rot_ready[tb] = 1u;
                    }
                    const uint8_t* exp_blob = expert_mgr_.acquire_host_slice(
                        ExpertKey::make(u_layer, item.expert_id), htq2_cpu_slice_scratch_);
                    if (exp_blob) {
                        if (lw.strixe2_htq3_down || lw.strixe2_milo_q4_eora16_gu ||
                            (lw.strixe2_inline_eora16 && eora_shared_a_.valid())) {
                            strixe2_soa_m1b_expert_forward_cpu(
                                exp_blob,
                                static_cast<uint32_t>(cfg.d_model),
                                static_cast<uint32_t>(cfg.moe_ffn),
                                lw.strixe2_htq3_down,
                                lw.strixe2_inline_eora16 && eora_shared_a_.valid(),
                                lw.strixe2_milo_q4_eora16_gu && eora_shared_a_.valid(),
                                mixed_ptr + static_cast<size_t>(tb) * D,
                                x_rot_b,
                                eora_shared_a_.valid() ? eora_shared_a_.layer_a_in(u_layer) : nullptr,
                                eora_shared_a_.valid() ? eora_shared_a_.layer_a_down(u_layer) : nullptr,
                                item.weight,
                                /*swiglu_limit=*/1e30f,
                                cpu_out + static_cast<size_t>(tb) * D,
                                htq2_cpu_mid_);
                        } else {
                            htq2_soa_expert_forward_cpu(exp_blob,
                                                        static_cast<uint32_t>(cfg.d_model),
                                                        static_cast<uint32_t>(cfg.moe_ffn),
                                                        x_rot_b,
                                                        item.weight,
                                                        /*swiglu_limit=*/1e30f,
                                                        cpu_out + static_cast<size_t>(tb) * D,
                                                        htq2_cpu_mid_);
                        }
                    }
                }
            }
        }

        // Stage Layer L's hidden state h_L (8-16 KiB, ~0.2 us) so Layer L+1 executes Fate prediction
        // + prefetch overlapped with GPU execution of Layer L MoE + Layer L+1 Attn + Layer L+1 Router!
        if (opts_.enable_async_prefetch && ffn_batch <= 8u &&
            (lw.layer_idx + 1) < cfg.n_layers &&
            static_cast<size_t>(lw.layer_idx + 1) < cpu_moe_views_.size() &&
            cpu_moe_views_[static_cast<size_t>(lw.layer_idx + 1)].router_gate_host != nullptr &&
            cfg.d_model > 0 && cfg.d_model <= 8192) {
            const size_t D = static_cast<size_t>(cfg.d_model);
            const uint32_t tok_slots[2] = {0u, ffn_batch - 1u};
            const uint32_t n_tok_eval = (ffn_batch <= 1u) ? 1u : 2u;
            if (fate_pending_h_.size() < 2ULL * D) {
                fate_pending_h_.resize(2ULL * D);
            }
            for (uint32_t ti = 0; ti < n_tok_eval; ++ti) {
                std::memcpy(fate_pending_h_.data() + static_cast<size_t>(ti) * D,
                            mixed_ptr + static_cast<size_t>(tok_slots[ti]) * D,
                            D * sizeof(float));
            }
            fate_pending_layer_ = u_layer + 1u;
            fate_pending_toks_  = n_tok_eval;
        } else {
            fate_pending_layer_ = UINT32_MAX;
            fate_pending_toks_  = 0u;
        }

        if (can_overlap_gpu_cpu) {
            rt_.wait_fence(slab_fence_);
            rt_.begin_cmd(cb, true);
            rt_.cmd_barrier_transfer_to_compute(cb);
            vk_.cmd_moe_slab_add_cpu_miss(cb, sc.proj_out.bda, sc.moe_slab_cpu_out.bda,
                                          ffn_batch, static_cast<uint32_t>(cfg.d_model));
            rt_.cmd_barrier_compute(cb);
        } else {
            vk_.invalidate_q8();
            rt_.begin_cmd(cb, true);
            rt_.cmd_barrier_transfer_to_compute(cb);
            vk_.cmd_moe_slab_dispatch(cb, lw, sc, cfg, ffn_batch, n_gpu_hits,
                                      has_any_cpu_miss, router_q8_ready,
                                      n_native_groups,
                                      static_cast<uint32_t>(view.slab_gate_off),
                                      static_cast<uint32_t>(view.slab_up_off),
                                      static_cast<uint32_t>(view.slab_down_off));
            if (n_htq2_groups > 0u) {
                rt_.cmd_barrier_compute(cb);
                vk_.cmd_htq2_slab_dispatch(cb, lw, sc, cfg, ffn_batch, n_htq2_groups, n_htq2_gpu_hits,
                                           /*accumulate_into_proj_out=*/true, /*swiglu_limit=*/1e30f);
            }
            rt_.cmd_barrier_compute(cb);
        }
    } else if (forced_cpu_moe || use_expert_mgr) {
        const bool gpu_shared = forced_cpu_moe && vk_.shared_overlap_enabled();
        if (gpu_shared) {
            const bool use_wmma_moe = (ffn_batch >= 32u) && rt_.caps().has_coop_matrix_f16;
            const bool has_had_down = cfg.strix_hadamard_moe_down && (lw.layer_idx < cfg.n_layers);
            if (ffn_batch == 1u || (!use_wmma_moe && has_had_down)) {
                rt_.cmd_barrier_compute(cb);
                if (has_had_down) {
                    vk_.cmd_fwht(cb, sc.sh_act_f32.bda, static_cast<uint32_t>(cfg.shared_ffn),
                                 ffn_batch * static_cast<uint32_t>(cfg.shared_ffn));
                    rt_.cmd_barrier_compute(cb);
                }
                vk_.cmd_linear(cb, lw.ffn_down_shexp, sc.sh_act_f32.bda,
                               sc.sh_act_q8_q.bda, sc.sh_act_q8_ds.bda, sc.sh_down.bda, ffn_batch, false);
            }
        }

        {
            VkMemoryBarrier mb{};
            mb.sType         = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
            mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
            mb.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
            vkCmdPipelineBarrier(cb,
                                 VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                 VK_PIPELINE_STAGE_TRANSFER_BIT,
                                 0, 1, &mb, 0, nullptr, 0, nullptr);
        }

        const auto& lay = sc.moe_cpu_layout;
        const size_t ffn_b    = static_cast<size_t>(ffn_batch);
        const size_t d_bytes  = ffn_b * static_cast<size_t>(cfg.d_model) * sizeof(float);
        const size_t id_bytes = ffn_b * static_cast<size_t>(cfg.top_k) * sizeof(uint32_t);
        const size_t wt_bytes = ffn_b * static_cast<size_t>(cfg.top_k) * sizeof(float);
        const size_t ak_bytes = ffn_b * sizeof(uint32_t);
        const size_t sg_bytes = ffn_b * sizeof(float);

        auto copy_to_xfer = [&](const VkBufferRef& src, size_t dst_off, size_t bytes) {
            VkBufferCopy cpy{src.offset, sc.moe_cpu_xfer.offset + dst_off, bytes};
            vkCmdCopyBuffer(cb, src.buffer, sc.moe_cpu_xfer.buffer, 1, &cpy);
        };
        copy_to_xfer(sc.mixed,         lay.mixed_off,        d_bytes);
        copy_to_xfer(sc.topk_ids,      lay.topk_ids_off,     id_bytes);
        copy_to_xfer(sc.topk_weights,  lay.topk_weights_off, wt_bytes);
        copy_to_xfer(sc.topk_active_k, lay.topk_act_k_off,   ak_bytes);
        copy_to_xfer(sc.shared_gate,   lay.shared_gate_off,  sg_bytes);
        if (gpu_shared) {
            copy_to_xfer(sc.sh_down,   lay.sh_down_off,      d_bytes);
        }

        rt_.cmd_barrier_host_read(cb);
        rt_.end_cmd(cb);
        rt_.submit_and_wait(cb);

        uint8_t* xbase = static_cast<uint8_t*>(sc.moe_cpu_xfer.host_ptr);
        const auto* topk_ids_ptr = reinterpret_cast<const uint32_t*>(xbase + lay.topk_ids_off);
        const auto* topk_wts_ptr = reinterpret_cast<const float*>(xbase + lay.topk_weights_off);
        const auto* topk_ak_ptr  = reinterpret_cast<const uint32_t*>(xbase + lay.topk_act_k_off);
        const auto* sh_gate_ptr  = reinterpret_cast<const float*>(xbase + lay.shared_gate_off);
        const auto* sh_down_ptr  = gpu_shared ? reinterpret_cast<const float*>(xbase + lay.sh_down_off) : nullptr;
        const auto* mixed_ptr    = reinterpret_cast<const float*>(xbase + lay.mixed_off);
        auto*       proj_ptr     = reinterpret_cast<float*>(xbase + lay.proj_out_off);

        const Qwen4CpuMoeView* cpu_view =
            (lw.layer_idx >= 0 && lw.layer_idx < static_cast<int32_t>(cpu_moe_views_.size()))
            ? &cpu_moe_views_[static_cast<size_t>(lw.layer_idx)]
            : nullptr;

        Qwen4CpuFallbackCtx fb_ctx{};
        fb_ctx.lw          = &lw;
        fb_ctx.view        = cpu_view;
        fb_ctx.cfg         = &cfg;
        fb_ctx.gpu_shared  = gpu_shared;
        fb_ctx.topk_act_k  = topk_ak_ptr;
        fb_ctx.shared_gate = sh_gate_ptr;
        fb_ctx.sh_down     = sh_down_ptr;

        bool executed_on_cpu = forced_cpu_moe;
        if (use_expert_mgr) {
            std::vector<uint32_t> unique_exps;
            unique_exps.reserve(std::min<size_t>(64, ffn_b * static_cast<size_t>(cfg.top_k)));
            for (uint32_t b = 0; b < ffn_batch; ++b) {
                const uint32_t ak = std::min<uint32_t>(static_cast<uint32_t>(cfg.top_k), topk_ak_ptr[b]);
                for (uint32_t k = 0; k < ak; ++k) {
                    const uint32_t eid = topk_ids_ptr[b * static_cast<uint32_t>(cfg.top_k) + k];
                    if (eid < static_cast<uint32_t>(cfg.n_experts) &&
                        std::find(unique_exps.begin(), unique_exps.end(), eid) == unique_exps.end()) {
                        unique_exps.push_back(eid);
                    }
                }
            }
            const uint32_t u_layer      = static_cast<uint32_t>(lw.layer_idx);
            const uint32_t u_n_exp      = static_cast<uint32_t>(cfg.n_experts);
            const uint32_t uk           = static_cast<uint32_t>(unique_exps.size());
            const uint32_t total_slices = uk * 3u;
            std::vector<uint32_t> slice_ids(total_slices, 0u);
            for (uint32_t i = 0; i < uk; ++i) {
                const uint32_t eid = unique_exps[i];
                slice_ids[i * 3u + 0u] = eid;
                slice_ids[i * 3u + 1u] = u_n_exp + eid;
                slice_ids[i * 3u + 2u] = 2u * u_n_exp + eid;
            }
            std::vector<uint32_t> resolved_slots(total_slices, UINT32_MAX);
            std::vector<uint32_t> miss_indices(total_slices, 0u);
            uint32_t miss_count = 0u;
            if (total_slices > 0u) {
                if (opts_.enable_async_prefetch) {
                    expert_mgr_.prefetch_experts(u_layer, slice_ids.data(), total_slices);
                }
                expert_mgr_.wait_and_resolve(u_layer, slice_ids.data(), total_slices,
                                             resolved_slots.data(), miss_indices.data(), &miss_count);
            }
            const bool hit_miss_split = ExpertMemoryManager::should_cpu_split(miss_count, total_slices);
            executed_on_cpu = forced_cpu_moe || hit_miss_split;

            if (executed_on_cpu) {
                if (hit_miss_split) {
                    expert_mgr_.record_cpu_split();
                }
                MoeCpuFallbackRequest req{};
                req.layer_idx      = u_layer;
                req.batch          = ffn_batch;
                req.top_k          = static_cast<uint32_t>(cfg.top_k);
                req.expert_ids     = topk_ids_ptr;
                req.miss_indices   = miss_indices.empty() ? nullptr : miss_indices.data();
                req.miss_count     = miss_count;
                req.x_in           = mixed_ptr;
                req.expert_weights = topk_wts_ptr;
                req.y_out          = proj_ptr;
                req.user_ctx       = &fb_ctx;
                if (!expert_mgr_.invoke_cpu_fallback(req)) {
                    run_qwen4_cpu_moe(fb_ctx, mixed_ptr, topk_ids_ptr, topk_wts_ptr, proj_ptr, ffn_batch);
                }
            } else {
                for (uint32_t mi = 0; mi < miss_count; ++mi) {
                    expert_mgr_.promote_to_tier0(ExpertKey::make(u_layer, slice_ids[miss_indices[mi]]));
                }
            }
            if (total_slices > 0u) {
                expert_mgr_.release_pins(u_layer, slice_ids.data(), total_slices);
            }
        } else {
            run_qwen4_cpu_moe(fb_ctx, mixed_ptr, topk_ids_ptr, topk_wts_ptr, proj_ptr, ffn_batch);
        }

        vk_.invalidate_q8();
        rt_.begin_cmd(cb, true);
        if (executed_on_cpu) {
            VkBufferCopy up_cpy{sc.moe_cpu_xfer.offset + lay.proj_out_off, sc.proj_out.offset, d_bytes};
            vkCmdCopyBuffer(cb, sc.moe_cpu_xfer.buffer, sc.proj_out.buffer, 1, &up_cpy);
            rt_.cmd_barrier_transfer_to_compute(cb);
        } else {
            rt_.cmd_barrier_transfer_to_compute(cb);
            vk_.cmd_moe_ffn(cb, lw, sc, cfg, ffn_batch);
            rt_.cmd_barrier_compute(cb);
        }
    } else {
        if (!vk_.shared_overlap_enabled()) {
            rt_.cmd_barrier_compute(cb);
        }
        vk_.cmd_moe_ffn(cb, lw, sc, cfg, ffn_batch);
        rt_.cmd_barrier_compute(cb);
    }

    if (!is_mtp && steer_enabled_ && lw.layer_idx >= 0 && lw.layer_idx < kMaxSteerLayers && steer_slot_active_[lw.layer_idx * 2 + 1]) {
        vk_.cmd_rank1_steer(cb, sc.proj_out.bda,
                            steer_buf_.bda + static_cast<uint64_t>(lw.layer_idx * 2 + 1) * kSteerSlotBytes,
                            static_cast<uint32_t>(cfg.d_model), ffn_batch);
        rt_.cmd_barrier_compute(cb);
    }

    // 7. Post-FFN Hyper-Connections combine (+ fused next-layer Pre-Attn RMSNorm when eligible!)
    const bool fuse_next_attn_norm = !is_mtp && (ffn_batch == batch) &&
                                     (lw.layer_idx >= 0) && (lw.layer_idx + 1 < cfg.n_layers) &&
                                     !(weights_.layers[static_cast<size_t>(lw.layer_idx + 1)].has_ple && ple_.is_enabled()) &&
                                     weights_.layers[static_cast<size_t>(lw.layer_idx + 1)].hc_attn_norm.valid();
    vk_.cmd_hc_combine(cb, ffn_res_bda, sc.proj_out.bda, sc.hc_lo_inj.bda,
                       static_cast<uint32_t>(cfg.hc_low_rank),
                       static_cast<uint32_t>(cfg.hc_low_rank + cfg.hc_count),
                       static_cast<uint32_t>(cfg.d_model),
                       static_cast<uint32_t>(cfg.hc_count),
                       ffn_batch,
                       fuse_next_attn_norm ? weights_.layers[static_cast<size_t>(lw.layer_idx + 1)].hc_attn_norm.bda : 0ul,
                       fuse_next_attn_norm ? sc.hc_xn.bda : 0ul,
                       cfg.rms_eps);
    rt_.cmd_barrier_compute(cb);
    if (prof_this) rt_.cmd_write_timestamp(cb, vk_prof_pool_, pq_base + 6u);
#endif
}

void Qwen4Runner::dump_vk_profile(const char* tag, uint32_t batch, double wall_ms, int32_t n_layers_ran) {
#if !STRIX_HAS_VULKAN
    (void)tag; (void)batch; (void)wall_ms; (void)n_layers_ran;
    return;
#else
    if (vk_prof_pool_ == VK_NULL_HANDLE || n_layers_ran <= 0) return;
    std::vector<uint64_t> ts;
    const uint32_t nq = 16u + static_cast<uint32_t>(std::min(n_layers_ran, 40)) * 8u;
    if (!rt_.read_timestamp_queries_u64(vk_prof_pool_, nq, ts)) return;
    const double ns_to_ms = static_cast<double>(rt_.caps().timestamp_period_ns) * 1e-6;
    auto dm = [&](uint32_t a, uint32_t b) -> double {
        if (b >= ts.size() || a >= ts.size() || ts[a] == 0ULL || ts[b] == 0ULL || ts[b] < ts[a]) return 0.0;
        return static_cast<double>(ts[b] - ts[a]) * ns_to_ms;
    };
    double hc_pre = 0.0, gdn_ms = 0.0, qsa_ms = 0.0, hc_mid = 0.0, rtr_ms = 0.0, moe_ms = 0.0, hc_post = 0.0;
    for (int32_t il = 0; il < std::min(n_layers_ran, 40); ++il) {
        const uint32_t q = 16u + static_cast<uint32_t>(il) * 8u;
        hc_pre  += dm(q + 0u, q + 1u);
        if (weights_.layers[static_cast<size_t>(il)].is_recurrent) gdn_ms += dm(q + 1u, q + 2u);
        else                                                       qsa_ms += dm(q + 1u, q + 2u);
        hc_mid  += dm(q + 2u, q + 3u);
        rtr_ms  += dm(q + 3u, q + 4u);
        moe_ms  += dm(q + 4u, q + 5u);
        hc_post += dm(q + 5u, q + 6u);
    }
    const double gpu_tot = dm(0u, 4u);
    const double lm_ms   = dm(3u, 4u);
    const double out_hc  = dm(2u, 3u);
    std::fprintf(stderr,
                 "[strix-vkprof] %-8s B=%2u | wall=%6.2fms gpu=%6.2fms | PLE+HC=%5.2f GDN30=%5.2f QSA10=%5.2f "
                 "Rtr+Sh=%5.2f MoE_DP=%6.2f OutHC=%4.2f LM=%5.2f | sub/host=%5.2fms\n",
                 tag, batch, wall_ms, gpu_tot, hc_pre + hc_mid + hc_post, gdn_ms, qsa_ms,
                 rtr_ms, moe_ms, out_hc, lm_ms, wall_ms - gpu_tot);
    std::fflush(stderr);
#endif
}

void Qwen4Runner::record_prerecorded_single_cb() {
#if !STRIX_HAS_VULKAN
    return;
#else
    const auto& cfg = weights_.cfg;
    auto& sc = scratch_;

    auto build_one = [&](VkCommandBuffer cb, bool include_lm_head) {
        rt_.begin_cmd(cb, /*one_time_submit=*/false);
        if (vk_prof_pool_ != VK_NULL_HANDLE) {
            rt_.cmd_reset_query_pool(cb, vk_prof_pool_, 0u, 512u);
            rt_.cmd_write_timestamp(cb, vk_prof_pool_, 0u);
        }
        rt_.cmd_barrier_transfer_to_compute(cb);

        vk_.cmd_hc_broadcast(cb, sc.emb_in.bda, sc.res_hc.bda,
                             static_cast<uint32_t>(cfg.d_model),
                             static_cast<uint32_t>(cfg.hc_count), 1);
        rt_.cmd_barrier_compute(cb);
        if (vk_prof_pool_ != VK_NULL_HANDLE) rt_.cmd_write_timestamp(cb, vk_prof_pool_, 1u);

        for (int32_t il = 0; il < cfg.n_layers; ++il) {
            record_layer(cb, weights_.layers[il], /*start_pos=*/0, /*batch=*/1,
                         /*use_ctrl_block=*/true, /*is_mtp=*/false, /*is_tree_verify=*/false);
        }
        if (vk_prof_pool_ != VK_NULL_HANDLE) rt_.cmd_write_timestamp(cb, vk_prof_pool_, 2u);

        // Tap trunk res_hc [4, 2048] BEFORE final output_hc collapse for native MTP!
        vk_.cmd_copy_f32(cb, sc.res_hc.bda, sc.mtp_h_in.bda, static_cast<uint32_t>(cfg.hc_dim()));

        // Final HC collapse (no inject) -> sc.final_hidden [2048]
        vk_.cmd_hc_mix(cb,
                       weights_.output_hc_norm, TensorRef{},
                       weights_.output_hc_down, TensorRef{},
                       weights_.output_hc_up,
                       sc.res_hc.bda, sc.hc_xn.bda, sc.hc_lo_inj.bda, sc.hc_up.bda,
                       sc.q8_act_q.bda, sc.q8_act_ds.bda, sc.final_hidden.bda,
                       static_cast<uint32_t>(cfg.d_model),
                       static_cast<uint32_t>(cfg.hc_count),
                       static_cast<uint32_t>(cfg.hc_low_rank),
                       cfg.rms_eps, 1, /*has_inject=*/false);
        rt_.cmd_barrier_compute(cb);
        if (vk_prof_pool_ != VK_NULL_HANDLE) rt_.cmd_write_timestamp(cb, vk_prof_pool_, 3u);

        if (include_lm_head) {
            vk_.cmd_lm_head_and_argmax(cb, weights_.output, sc, cfg, 1);
        }

        rt_.cmd_barrier_host_read(cb);
        if (vk_prof_pool_ != VK_NULL_HANDLE) rt_.cmd_write_timestamp(cb, vk_prof_pool_, 4u);
        rt_.end_cmd(cb);
    };

    build_one(single_cb_, true);
    build_one(single_nolm_cb_, false);

    auto build_verify = [&](VkCommandBuffer cb, uint32_t k_nodes) {
        rt_.begin_cmd(cb, /*one_time_submit=*/false);
        if (vk_prof_pool_ != VK_NULL_HANDLE) {
            rt_.cmd_reset_query_pool(cb, vk_prof_pool_, 0u, 512u);
            rt_.cmd_write_timestamp(cb, vk_prof_pool_, 0u);
        }
        rt_.cmd_barrier_transfer_to_compute(cb);
        vk_.cmd_hc_broadcast(cb, sc.emb_in.bda, sc.res_hc.bda,
                             static_cast<uint32_t>(cfg.d_model),
                             static_cast<uint32_t>(cfg.hc_count), k_nodes);
        rt_.cmd_barrier_compute(cb);
        if (vk_prof_pool_ != VK_NULL_HANDLE) rt_.cmd_write_timestamp(cb, vk_prof_pool_, 1u);
        for (int32_t il = 0; il < cfg.n_layers; ++il) {
            record_layer(cb, weights_.layers[il], /*start_pos=*/0, k_nodes,
                         /*use_ctrl_block=*/true, /*is_mtp=*/false, /*is_tree_verify=*/true);
        }
        if (vk_prof_pool_ != VK_NULL_HANDLE) rt_.cmd_write_timestamp(cb, vk_prof_pool_, 2u);
        vk_.cmd_copy_f32(cb, sc.res_hc.bda, sc.mtp_h_in.bda, k_nodes * static_cast<uint32_t>(cfg.hc_dim()));
        vk_.cmd_hc_mix(cb, weights_.output_hc_norm, TensorRef{},
                       weights_.output_hc_down, TensorRef{}, weights_.output_hc_up,
                       sc.res_hc.bda, sc.hc_xn.bda, sc.hc_lo_inj.bda, sc.hc_up.bda,
                       sc.q8_act_q.bda, sc.q8_act_ds.bda, sc.final_hidden.bda,
                       static_cast<uint32_t>(cfg.d_model), static_cast<uint32_t>(cfg.hc_count),
                       static_cast<uint32_t>(cfg.hc_low_rank), cfg.rms_eps, k_nodes, false);
        rt_.cmd_barrier_compute(cb);
        if (vk_prof_pool_ != VK_NULL_HANDLE) rt_.cmd_write_timestamp(cb, vk_prof_pool_, 3u);
        vk_.cmd_lm_head_and_argmax(cb, weights_.output, sc, cfg, k_nodes);
        rt_.cmd_barrier_host_read(cb);
        if (vk_prof_pool_ != VK_NULL_HANDLE) rt_.cmd_write_timestamp(cb, vk_prof_pool_, 4u);
        rt_.end_cmd(cb);
    };
    for (uint32_t k = 2u; k <= static_cast<uint32_t>(kMaxPreRecVerifyK); ++k) {
        build_verify(verify_cb_[k - 2u], k);
    }

    single_cb_valid_ = true;
#endif
}

bool Qwen4Runner::prefill(const int32_t* tokens, int32_t n_tokens, int32_t start_pos, float* out_logits,
                          bool compute_logits, PrefillCoordHook* coord_hook) {
    if (!initialized_ || rt_.is_device_lost() || !tokens || n_tokens <= 0) return false;
    if (nemochonk_) {
        (void)coord_hook;
        const bool ok = nemochonk_->prefill(tokens, n_tokens, start_pos, out_logits, compute_logits);
        cur_pos_ = nemochonk_->current_pos();
        mtp_kv_pos_ = nemochonk_->mtp_kv_pos();
        active_kv_tokens_ = nemochonk_->active_kv_tokens();
        return ok;
    }
#if !STRIX_HAS_VULKAN
    (void)start_pos; (void)out_logits; (void)compute_logits; (void)coord_hook;
    return false;
#else
    const auto& cfg = weights_.cfg;
    auto& sc = scratch_;

    // Ensure StepControlBlock.flags is cleared so QSA shaders do not inherit tree-verify flags from prior turns
    static_cast<StepControlBlock*>(sc.step_ctrl.host_ptr)->flags = 0u;
    if (start_pos == 0) {
        active_kv_steer_tag_ = prefix_steer_tag_;
    }

    // Dynamically register prompt tokens in the 16K MTP shortlist so prompt-specific identifiers draft accurately!
    if (shortlist_.valid()) {
        shortlist_.ensure_tokens(tokens, n_tokens, weights_.output);
    }

    bool ple_async_overlap = ple_.is_enabled();
    if (ple_async_overlap) {
        if (const char* e = std::getenv("STRIX_ENGRAM_ASYNC")) {
            if (std::atoi(e) == 0) ple_async_overlap = false;
        }
    }
    struct PlePrefetchGuard {
        PleEngramEngine& ple;
        ~PlePrefetchGuard() { ple.wait_prefetch_batch(); }
    } ple_prefetch_guard{ple_};

    int32_t offset = 0;
    while (offset < n_tokens) {
        int32_t chunk = std::min<int32_t>(cfg.max_batch, n_tokens - offset);
        if (coord_hook && coord_hook->next_share_target) {
            const int32_t cur_abs = start_pos + offset;
            const int32_t target = coord_hook->next_share_target(cur_abs);
            if (target > cur_abs && target < cur_abs + chunk) {
                chunk = target - cur_abs;
            }
        }
        const bool is_last_chunk = (offset + chunk == n_tokens);
        const uint32_t chunk_pos = static_cast<uint32_t>(start_pos + offset);

        // Determine blk.40 MTP kv_only catch-up tail window on the final chunk so MTP is warm on token 0
        int32_t mtp_catchup_b0 = chunk;
        if (is_last_chunk && compute_logits && opts_.use_mtp && weights_.has_mtp_layer && chunk >= 2) {
            int32_t catchup_max = 64;
            if (const char* e = std::getenv("STRIX_MTP_CATCHUP_TOKENS")) {
                catchup_max = std::max<int32_t>(0, std::atoi(e));
            }
            if (catchup_max > 0) {
                int32_t b0 = std::max<int32_t>(1, chunk - catchup_max);
                const int32_t abs0 = static_cast<int32_t>(chunk_pos) + b0;
                if (abs0 >= 4 && (abs0 & 3) != 0) {
                    const int32_t aligned_b0 = b0 + (4 - (abs0 & 3));
                    if (aligned_b0 < chunk) {
                        b0 = aligned_b0;
                    }
                }
                mtp_catchup_b0 = b0;
            }
        }
        const uint32_t il39_ffn_tail = (mtp_catchup_b0 < chunk)
            ? static_cast<uint32_t>(chunk - (mtp_catchup_b0 - 1))
            : ((is_last_chunk && compute_logits) ? 1u : 0u);

        // Extract embeddings directly into persistently mapped Vulkan UMA staging buffer
        float* emb_dst = static_cast<float*>(sc.emb_in.host_ptr);
        for (int32_t b = 0; b < chunk; ++b) {
            STRIX_MOE_CPU_NS::extract_embedding_row(weights_.tok_embd_type, weights_.tok_embd_host_ptr,
                                                    tokens[offset + b], cfg.d_model,
                                                    emb_dst + static_cast<size_t>(b) * cfg.d_model);
        }

        // Gather PLE 3-gram Engram rows for the whole chunk (advancing rolling predecessor window),
        // consuming any prefetched result overlapped with the prior chunk's GPU execution.
        if (ple_.is_enabled()) {
            if (!ple_async_overlap ||
                !ple_.try_consume_prefetch_batch(tokens + offset, chunk,
                                                 static_cast<float*>(sc.ple_emb.host_ptr),
                                                 /*advance_state=*/true)) {
                ple_.gather_batch(tokens + offset, chunk, static_cast<float*>(sc.ple_emb.host_ptr), /*advance_state=*/true);
            }
            const int32_t next_offset = offset + chunk;
            if (ple_async_overlap && next_offset < n_tokens) {
                const int32_t next_chunk = std::min<int32_t>(cfg.max_batch, n_tokens - next_offset);
                ple_.begin_prefetch_batch(tokens + next_offset, next_chunk, ple_.save_prev_window());
            }
        }

        // Record & submit prefill chunk; split large chunks across smaller CBs so no single
        // GPU submission ever exceeds Linux amdgpu or Windows WDDM ~2s compute TDR timeout.
        int32_t layers_per_cb = cfg.n_layers;
        if (!rt_.caps().has_coop_matrix_f16 && chunk >= 64) {
            layers_per_cb = (chunk >= 128) ? 8 : 10;
        } else if (chunk >= 512) {
            layers_per_cb = 10;
        }
        if (const char* e = std::getenv("STRIX_PREFILL_LAYERS_PER_CB")) {
            const int32_t v = std::atoi(e);
            if (v >= 1 && v <= cfg.n_layers) layers_per_cb = v;
        }
        rt_.begin_cmd(work_cb_, true);
        if (vk_prof_pool_ != VK_NULL_HANDLE) {
            rt_.cmd_reset_query_pool(work_cb_, vk_prof_pool_, 0u, 512u);
            rt_.cmd_write_timestamp(work_cb_, vk_prof_pool_, 0u);
        }
        rt_.cmd_barrier_transfer_to_compute(work_cb_);

        vk_.cmd_hc_broadcast(work_cb_, sc.emb_in.bda, sc.res_hc.bda,
                             static_cast<uint32_t>(cfg.d_model),
                             static_cast<uint32_t>(cfg.hc_count),
                             static_cast<uint32_t>(chunk));
        rt_.cmd_barrier_compute(work_cb_);

        for (int32_t il = 0; il < cfg.n_layers; ++il) {
            // Tail pruning on final layer il=39: compute post-FFN states only for tokens read by MTP catch-up + head!
            const bool is_last_layer = (il == cfg.n_layers - 1);
            const bool skip_ffn      = is_last_layer && (!is_last_chunk || !compute_logits);
            const bool ffn_last_only = is_last_layer && is_last_chunk && compute_logits && (chunk > 1);
            record_layer(work_cb_, weights_.layers[il], chunk_pos, static_cast<uint32_t>(chunk),
                         /*use_ctrl_block=*/false, /*is_mtp=*/false, /*is_tree_verify=*/false,
                         ffn_last_only, skip_ffn, is_last_layer ? il39_ffn_tail : 0u);
            if (!weights_.layers[il].routed_moe_on_cpu &&
                (il + 1) < cfg.n_layers && ((il + 1) % layers_per_cb) == 0) {
                rt_.cmd_barrier_host_read(work_cb_);
                rt_.end_cmd(work_cb_);
                rt_.submit_and_wait(work_cb_);
                release_pending_slab_pins();
                if (rt_.is_device_lost()) {
                    ple_.wait_prefetch_batch();
                    return false;
                }
                rt_.begin_cmd(work_cb_, true);
                rt_.cmd_barrier_transfer_to_compute(work_cb_);
            }
        }

        if (active_drafter_) {
            rt_.cmd_barrier_compute(work_cb_);
            active_drafter_->inject_context(work_cb_, chunk_pos, static_cast<uint32_t>(chunk));
            if (dflash2_.valid() && active_drafter_ != &dflash2_) {
                dflash2_.cmd_inject_context(work_cb_, chunk_pos, static_cast<uint32_t>(chunk));
            }
        } else if (dflash2_.valid()) {
            rt_.cmd_barrier_compute(work_cb_);
            dflash2_.cmd_inject_context(work_cb_, chunk_pos, static_cast<uint32_t>(chunk));
        }

        if (is_last_chunk && compute_logits) {
            // Warm blk.40 MTP QSA KV + Lightning Indexer cache on the prompt tail (kv_only: zero perturbation to sc.res_hc!)
            if (mtp_catchup_b0 < chunk) {
                const auto& mtp_lw = weights_.mtp_layer;
                const int32_t catchup_n = chunk - mtp_catchup_b0;
                const uint32_t D = static_cast<uint32_t>(cfg.d_model);
                const uint32_t HCD = static_cast<uint32_t>(cfg.hc_dim());
                // Stash tail embeddings in dead sc.gdn_qkvz before mini-batches overwrite sc.emb_in[0..7]
                const uint64_t emb_tail_src = sc.emb_in.bda + static_cast<uint64_t>(mtp_catchup_b0) * D * sizeof(float);
                vk_.cmd_copy_f32(work_cb_, emb_tail_src, sc.gdn_qkvz.bda, static_cast<uint32_t>(catchup_n) * D);
                rt_.cmd_barrier_compute(work_cb_);

                const int32_t max_k = std::max<int32_t>(1, cfg.max_verify_k);
                for (int32_t off = 0; off < catchup_n; off += max_k) {
                    const uint32_t mb = static_cast<uint32_t>(std::min<int32_t>(max_k, catchup_n - off));
                    const int32_t b0  = mtp_catchup_b0 + off;
                    const uint64_t res_src = sc.res_hc.bda + static_cast<uint64_t>(b0 - 1) * HCD * sizeof(float);
                    const uint64_t emb_src = sc.gdn_qkvz.bda + static_cast<uint64_t>(off) * D * sizeof(float);
                    vk_.cmd_copy_f32(work_cb_, res_src, sc.mtp_h_in.bda, mb * HCD);
                    vk_.cmd_copy_f32(work_cb_, emb_src, sc.emb_in.bda, mb * D);
                    rt_.cmd_barrier_compute(work_cb_);

                    vk_.cmd_mtp_eh_prep(work_cb_, mtp_lw, sc, cfg, mb);
                    rt_.cmd_barrier_compute(work_cb_);

                    vk_.cmd_hc_mix(work_cb_,
                                   mtp_lw.hc_attn_norm,
                                   mtp_lw.hc_attn_down_inject,
                                   mtp_lw.hc_attn_down,
                                   mtp_lw.hc_attn_inject,
                                   mtp_lw.hc_attn_up,
                                   sc.mtp_res_hc.bda, sc.hc_xn.bda, sc.hc_lo_inj.bda, sc.hc_up.bda,
                                   sc.q8_act_q.bda, sc.q8_act_ds.bda, sc.mixed.bda,
                                   D, static_cast<uint32_t>(cfg.hc_count),
                                   static_cast<uint32_t>(cfg.hc_low_rank),
                                   cfg.rms_eps, mb, /*has_inject=*/false);
                    rt_.cmd_barrier_compute(work_cb_);

                    vk_.cmd_linear(work_cb_, mtp_lw.attn_k, sc.mixed.bda, sc.q8_act_q.bda, sc.q8_act_ds.bda,
                                   sc.k_cur.bda, mb, false);
                    vk_.cmd_linear(work_cb_, mtp_lw.attn_v, sc.mixed.bda, sc.q8_act_q.bda, sc.q8_act_ds.bda,
                                   sc.v_cur.bda, mb, false);
                    if (mtp_lw.idx_k_proj.valid()) {
                        vk_.cmd_linear(work_cb_, mtp_lw.idx_k_proj, sc.mixed.bda, sc.q8_act_q.bda, sc.q8_act_ds.bda,
                                       sc.idx_k_raw.bda, mb, false);
                    }
                    rt_.cmd_barrier_compute(work_cb_);

                    vk_.cmd_qsa_qkv_rope_and_index(work_cb_, mtp_lw, sc, cfg,
                                                   chunk_pos + static_cast<uint32_t>(b0), mb,
                                                   /*use_ctrl_block=*/false, /*is_mtp_ctrl=*/true);
                    rt_.cmd_barrier_compute(work_cb_);
                }
            }

            // Tap final prompt token's res_hc [4, 2048] into sc.mtp_h_in[0] for immediate MTP drafting!
            const uint64_t last_hc_off = static_cast<uint64_t>(chunk - 1) * cfg.hc_dim() * sizeof(float);
            vk_.cmd_copy_f32(work_cb_, sc.res_hc.bda + last_hc_off, sc.mtp_h_in.bda, static_cast<uint32_t>(cfg.hc_dim()));

            // Collapse ONLY the final prompt token (batch=1 on last_hc_off!) -> sc.final_hidden[0]
            vk_.cmd_hc_mix(work_cb_,
                           weights_.output_hc_norm, TensorRef{},
                           weights_.output_hc_down, TensorRef{},
                           weights_.output_hc_up,
                           sc.res_hc.bda + last_hc_off, sc.hc_xn.bda, sc.hc_lo_inj.bda, sc.hc_up.bda,
                           sc.q8_act_q.bda, sc.q8_act_ds.bda, sc.final_hidden.bda,
                           static_cast<uint32_t>(cfg.d_model),
                           static_cast<uint32_t>(cfg.hc_count),
                           static_cast<uint32_t>(cfg.hc_low_rank),
                           cfg.rms_eps, 1, /*has_inject=*/false);
            rt_.cmd_barrier_compute(work_cb_);

            if (vk_prof_pool_ != VK_NULL_HANDLE) rt_.cmd_write_timestamp(work_cb_, vk_prof_pool_, 3u);
            vk_.cmd_lm_head_and_argmax(work_cb_, weights_.output, sc, cfg, 1);
        }

        rt_.cmd_barrier_host_read(work_cb_);
        if (vk_prof_pool_ != VK_NULL_HANDLE) rt_.cmd_write_timestamp(work_cb_, vk_prof_pool_, 4u);
        rt_.end_cmd(work_cb_);
        const double pre_sub_ms = rt_.submit_and_wait(work_cb_);
        if (vk_prof_pool_ != VK_NULL_HANDLE && layers_per_cb >= cfg.n_layers && vk_prof_samples_pre_ < 8u) {
            ++vk_prof_samples_pre_;
            dump_vk_profile("prefill", static_cast<uint32_t>(chunk), pre_sub_ms, cfg.n_layers);
        }
        release_pending_slab_pins();
        ple_.wait_prefetch_batch();
        if (rt_.is_device_lost()) return false;

        const int32_t chunk_start_pos = start_pos + offset;
        offset += chunk;
        cur_pos_ = start_pos + offset;
        mtp_kv_pos_ = cur_pos_;
        high_water_pos_ = std::max(high_water_pos_, cur_pos_);
        if (static_cast<int32_t>(active_kv_tokens_.size()) > chunk_start_pos) {
            active_kv_tokens_.resize(static_cast<size_t>(chunk_start_pos));
        }
        active_kv_tokens_.insert(active_kv_tokens_.end(),
                                 tokens + (offset - chunk),
                                 tokens + offset);

        if (coord_hook) {
            bool saved_here = false;
            const bool at_final_end = (offset == n_tokens && compute_logits);
            const bool hit_share_target = coord_hook->next_share_target &&
                                          (coord_hook->next_share_target(cur_pos_ - 1) == cur_pos_);
            if (hit_share_target && !at_final_end && prefix_cache_ready()) {
                save_prefix_checkpoint(/*is_boundary=*/true, /*has_end_state=*/false,
                                       static_cast<int32_t>(coord_hook->steer_tag));
                saved_here = true;
            }
            if (coord_hook->on_chunk_progress && !at_final_end) {
                coord_hook->on_chunk_progress(cur_pos_, saved_here);
            }

            const int32_t rem_tokens = n_tokens - offset;
            if (rem_tokens > cfg.max_batch && coord_hook->should_yield &&
                coord_hook->yield_and_wait_resume && prefix_cache_ready() &&
                coord_hook->should_yield(cur_pos_, rem_tokens)) {
                const int32_t resume_pos = cur_pos_;
                if (!saved_here) {
                    save_prefix_checkpoint(/*is_boundary=*/true, /*has_end_state=*/false,
                                           static_cast<int32_t>(coord_hook->steer_tag));
                }
                std::vector<int32_t> restore_toks;
                if (coord_hook->full_prompt_tokens &&
                    static_cast<int32_t>(coord_hook->full_prompt_tokens->size()) > resume_pos) {
                    restore_toks.assign(coord_hook->full_prompt_tokens->begin(),
                                        coord_hook->full_prompt_tokens->begin() + resume_pos + 1);
                } else {
                    restore_toks = active_kv_tokens_;
                    restore_toks.push_back(tokens[offset]);
                }

                coord_hook->yield_and_wait_resume();

                static_cast<StepControlBlock*>(sc.step_ctrl.host_ptr)->flags = 0u;
                const int32_t restored = try_restore_prefix(
                    restore_toks.data(), static_cast<int32_t>(restore_toks.size()),
                    static_cast<int32_t>(coord_hook->steer_tag));
                if (restored != resume_pos) {
                    if (restored == 0) {
                        reset();
                    }
                    if (restored >= start_pos) {
                        offset = restored - start_pos;
                    } else if (coord_hook->full_prompt_tokens &&
                               static_cast<int32_t>(coord_hook->full_prompt_tokens->size()) >= start_pos) {
                        if (start_pos > restored) {
                            if (!prefill(coord_hook->full_prompt_tokens->data() + restored,
                                         start_pos - restored, restored, nullptr, false, nullptr)) {
                                return false;
                            }
                        }
                        offset = 0;
                    } else {
                        return false;
                    }
                }
                if (shortlist_.valid()) {
                    shortlist_.ensure_tokens(tokens + offset, n_tokens - offset, weights_.output);
                }
            }
        }
    }

    if (out_logits && compute_logits) {
        std::memcpy(out_logits, sc.logits.host_ptr, static_cast<size_t>(cfg.vocab_size) * sizeof(float));
    }
    return true;
#endif
}

int32_t Qwen4Runner::forward_single(int32_t token_id, int32_t pos, float* out_logits, bool compute_full_lmhead) {
    if (rt_.is_device_lost()) return -1;
    if (nemochonk_) {
        const int32_t tok = nemochonk_->forward_single(token_id, pos, out_logits, compute_full_lmhead);
        cur_pos_ = nemochonk_->current_pos();
        mtp_kv_pos_ = nemochonk_->mtp_kv_pos();
        active_kv_tokens_ = nemochonk_->active_kv_tokens();
        return tok;
    }
#if !STRIX_HAS_VULKAN
    (void)token_id; (void)pos; (void)out_logits; (void)compute_full_lmhead;
    return -1;
#else
    const auto& cfg = weights_.cfg;
    auto& sc = scratch_;

    // 1. Issue PLE MADV_WILLNEED prefetch immediately, then extract embedding + gather PLE into UMA staging
    int64_t ple_rows[16];
    if (ple_.is_enabled()) {
        ple_.hash_token(token_id, ple_rows);
        ple_.prefetch_rows(ple_rows);
    }

    STRIX_MOE_CPU_NS::extract_embedding_row(weights_.tok_embd_type, weights_.tok_embd_host_ptr,
                                            token_id, cfg.d_model, static_cast<float*>(sc.emb_in.host_ptr));

    if (ple_.is_enabled()) {
        ple_.gather_to_host(ple_rows, static_cast<float*>(sc.ple_emb.host_ptr), /*parallel_cold=*/false);
        ple_.push_token(token_id);
    }

    if (shortlist_.valid()) {
        shortlist_.ensure_token(token_id, weights_.output);
    }

    // 2. Update host-visible StepControlBlock and submit pre-recorded BDA CB!
    auto* ctrl = static_cast<StepControlBlock*>(sc.step_ctrl.host_ptr);
    fill_step_ctrl(ctrl, static_cast<uint32_t>(pos), static_cast<uint32_t>(mtp_kv_pos_), 1);

    const bool use_eb_greedy = compute_full_lmhead && !out_logits && opts_.use_exact_bithead &&
                               exact_bithead_ready_ && !suppress_exact_bithead_;
    const bool run_full_lm   = compute_full_lmhead && !use_eb_greedy;

    if (opts_.use_prerecorded_cb && single_cb_valid_) {
        const double sub_ms = rt_.submit_and_wait(run_full_lm ? single_cb_ : single_nolm_cb_);
        if (vk_prof_pool_ != VK_NULL_HANDLE && vk_prof_samples_b1_ < 8u) {
            ++vk_prof_samples_b1_;
            dump_vk_profile("decode", 1u, sub_ms, cfg.n_layers);
        }
        if (dflash2_.valid() || (active_drafter_ && active_drafter_ != &lookup_drafter_)) {
            rt_.begin_cmd(work_cb_, true);
            rt_.cmd_barrier_transfer_to_compute(work_cb_);
            if (active_drafter_) {
                active_drafter_->inject_context(work_cb_, static_cast<uint32_t>(pos), 1u);
                if (dflash2_.valid() && active_drafter_ != &dflash2_) {
                    dflash2_.cmd_inject_context(work_cb_, static_cast<uint32_t>(pos), 1u);
                }
            } else if (dflash2_.valid()) {
                dflash2_.cmd_inject_context(work_cb_, static_cast<uint32_t>(pos), 1u);
            }
            rt_.cmd_barrier_host_read(work_cb_);
            rt_.end_cmd(work_cb_);
            rt_.submit_and_wait(work_cb_);
        }
    } else {
        rt_.begin_cmd(work_cb_, true);
        if (vk_prof_pool_ != VK_NULL_HANDLE) {
            rt_.cmd_reset_query_pool(work_cb_, vk_prof_pool_, 0u, 512u);
            rt_.cmd_write_timestamp(work_cb_, vk_prof_pool_, 0u);
        }
        rt_.cmd_barrier_transfer_to_compute(work_cb_);
        vk_.cmd_hc_broadcast(work_cb_, sc.emb_in.bda, sc.res_hc.bda,
                             static_cast<uint32_t>(cfg.d_model), static_cast<uint32_t>(cfg.hc_count), 1);
        rt_.cmd_barrier_compute(work_cb_);
        for (int32_t il = 0; il < cfg.n_layers; ++il) {
            record_layer(work_cb_, weights_.layers[il], static_cast<uint32_t>(pos), 1,
                         false, false, false);
        }
        if (active_drafter_) {
            rt_.cmd_barrier_compute(work_cb_);
            active_drafter_->inject_context(work_cb_, static_cast<uint32_t>(pos), 1u);
            if (dflash2_.valid() && active_drafter_ != &dflash2_) {
                dflash2_.cmd_inject_context(work_cb_, static_cast<uint32_t>(pos), 1u);
            }
        } else if (dflash2_.valid()) {
            rt_.cmd_barrier_compute(work_cb_);
            dflash2_.cmd_inject_context(work_cb_, static_cast<uint32_t>(pos), 1u);
        }
        vk_.cmd_copy_f32(work_cb_, sc.res_hc.bda, sc.mtp_h_in.bda, static_cast<uint32_t>(cfg.hc_dim()));
        vk_.cmd_hc_mix(work_cb_, weights_.output_hc_norm, TensorRef{},
                       weights_.output_hc_down, TensorRef{}, weights_.output_hc_up,
                       sc.res_hc.bda, sc.hc_xn.bda, sc.hc_lo_inj.bda, sc.hc_up.bda,
                       sc.q8_act_q.bda, sc.q8_act_ds.bda, sc.final_hidden.bda,
                       static_cast<uint32_t>(cfg.d_model), static_cast<uint32_t>(cfg.hc_count),
                       static_cast<uint32_t>(cfg.hc_low_rank), cfg.rms_eps, 1, false);
        rt_.cmd_barrier_compute(work_cb_);
        if (run_full_lm) {
            vk_.cmd_lm_head_and_argmax(work_cb_, weights_.output, sc, cfg, 1);
        }
        rt_.cmd_barrier_host_read(work_cb_);
        rt_.end_cmd(work_cb_);
        rt_.submit_and_wait(work_cb_);
        release_pending_slab_pins();
    }
    if (rt_.is_device_lost()) return -1;

    cur_pos_ = pos + 1;
    high_water_pos_ = std::max(high_water_pos_, cur_pos_);
    if (static_cast<int32_t>(active_kv_tokens_.size()) > pos) {
        active_kv_tokens_.resize(static_cast<size_t>(pos));
    }
    active_kv_tokens_.push_back(token_id);

    if (use_eb_greedy && sc.final_hidden.host_ptr) {
        const auto* h_ptr = static_cast<const float*>(sc.final_hidden.host_ptr);
        const ExactBitHeadResult eb_res = exact_bithead_use_dp4a_
            ? exact_bithead_dp4a_.argmax_q8_0(weights_.output.bda, h_ptr)
            : exact_bithead_fp32_.argmax_q8_0(weights_.output.bda, h_ptr);
        if (eb_res.valid) {
            return static_cast<int32_t>(eb_res.argmax_id);
        }
        if (eval_lm_head_from_final_hidden(nullptr)) {
            return static_cast<int32_t>(*static_cast<const uint32_t*>(sc.argmax_out.host_ptr));
        }
        return -1;
    }

    if (!compute_full_lmhead && opts_.use_csv_svd && csv_svd_.valid()) {
        auto r = csv_svd_.eval_exact_greedy(rt_, vk_, work_cb_, weights_.output, sc, cfg,
                                            static_cast<const float*>(sc.final_hidden.host_ptr),
                                            sc.final_hidden.bda, nullptr, 0, out_logits);
        return r.top1_id;
    }

    if (out_logits) {
        std::memcpy(out_logits, sc.logits.host_ptr, static_cast<size_t>(cfg.vocab_size) * sizeof(float));
    }
    return static_cast<int32_t>(*static_cast<const uint32_t*>(sc.argmax_out.host_ptr));
#endif
}

int32_t Qwen4Runner::forward_single_latent(const float* soft_embed,
                                           int32_t pos,
                                           float* out_logits,
                                           bool compute_full_lmhead,
                                           float* out_hidden) {
    if (!initialized_ || !soft_embed || rt_.is_device_lost()) return -1;
#if !STRIX_HAS_VULKAN
    (void)pos; (void)out_logits; (void)compute_full_lmhead; (void)out_hidden;
    return -1;
#else
    const auto& cfg = weights_.cfg;
    auto& sc = scratch_;

    std::memcpy(sc.emb_in.host_ptr, soft_embed, static_cast<size_t>(cfg.d_model) * sizeof(float));
    if (ple_.is_enabled() && sc.ple_emb.host_ptr && sc.ple_emb.size > 0) {
        std::memset(sc.ple_emb.host_ptr, 0, sc.ple_emb.size);
    }

    auto* ctrl = static_cast<StepControlBlock*>(sc.step_ctrl.host_ptr);
    fill_step_ctrl(ctrl, static_cast<uint32_t>(pos), static_cast<uint32_t>(mtp_kv_pos_), 1);

    if (opts_.use_prerecorded_cb && single_cb_valid_) {
        rt_.submit_and_wait(compute_full_lmhead ? single_cb_ : single_nolm_cb_);
        if (dflash2_.valid() || (active_drafter_ && active_drafter_ != &lookup_drafter_)) {
            rt_.begin_cmd(work_cb_, true);
            rt_.cmd_barrier_transfer_to_compute(work_cb_);
            if (active_drafter_) {
                active_drafter_->inject_context(work_cb_, static_cast<uint32_t>(pos), 1u);
                if (dflash2_.valid() && active_drafter_ != &dflash2_) {
                    dflash2_.cmd_inject_context(work_cb_, static_cast<uint32_t>(pos), 1u);
                }
            } else if (dflash2_.valid()) {
                dflash2_.cmd_inject_context(work_cb_, static_cast<uint32_t>(pos), 1u);
            }
            rt_.cmd_barrier_host_read(work_cb_);
            rt_.end_cmd(work_cb_);
            rt_.submit_and_wait(work_cb_);
        }
    } else {
        rt_.begin_cmd(work_cb_, true);
        if (vk_prof_pool_ != VK_NULL_HANDLE) {
            rt_.cmd_reset_query_pool(work_cb_, vk_prof_pool_, 0u, 512u);
            rt_.cmd_write_timestamp(work_cb_, vk_prof_pool_, 0u);
        }
        rt_.cmd_barrier_transfer_to_compute(work_cb_);
        vk_.cmd_hc_broadcast(work_cb_, sc.emb_in.bda, sc.res_hc.bda,
                             static_cast<uint32_t>(cfg.d_model), static_cast<uint32_t>(cfg.hc_count), 1);
        rt_.cmd_barrier_compute(work_cb_);
        for (int32_t il = 0; il < cfg.n_layers; ++il) {
            record_layer(work_cb_, weights_.layers[il], static_cast<uint32_t>(pos), 1,
                         false, false, false);
        }
        if (active_drafter_) {
            rt_.cmd_barrier_compute(work_cb_);
            active_drafter_->inject_context(work_cb_, static_cast<uint32_t>(pos), 1u);
            if (dflash2_.valid() && active_drafter_ != &dflash2_) {
                dflash2_.cmd_inject_context(work_cb_, static_cast<uint32_t>(pos), 1u);
            }
        } else if (dflash2_.valid()) {
            rt_.cmd_barrier_compute(work_cb_);
            dflash2_.cmd_inject_context(work_cb_, static_cast<uint32_t>(pos), 1u);
        }
        vk_.cmd_copy_f32(work_cb_, sc.res_hc.bda, sc.mtp_h_in.bda, static_cast<uint32_t>(cfg.hc_dim()));
        vk_.cmd_hc_mix(work_cb_, weights_.output_hc_norm, TensorRef{},
                       weights_.output_hc_down, TensorRef{}, weights_.output_hc_up,
                       sc.res_hc.bda, sc.hc_xn.bda, sc.hc_lo_inj.bda, sc.hc_up.bda,
                       sc.q8_act_q.bda, sc.q8_act_ds.bda, sc.final_hidden.bda,
                       static_cast<uint32_t>(cfg.d_model), static_cast<uint32_t>(cfg.hc_count),
                       static_cast<uint32_t>(cfg.hc_low_rank), cfg.rms_eps, 1, false);
        rt_.cmd_barrier_compute(work_cb_);
        if (compute_full_lmhead) {
            vk_.cmd_lm_head_and_argmax(work_cb_, weights_.output, sc, cfg, 1);
        }
        rt_.cmd_barrier_host_read(work_cb_);
        rt_.end_cmd(work_cb_);
        rt_.submit_and_wait(work_cb_);
        release_pending_slab_pins();
    }
    if (rt_.is_device_lost()) return -1;

    cur_pos_ = pos + 1;
    high_water_pos_ = std::max(high_water_pos_, cur_pos_);
    if (static_cast<int32_t>(active_kv_tokens_.size()) > pos) {
        active_kv_tokens_.resize(static_cast<size_t>(pos));
    }
    active_kv_tokens_.push_back(-1);

    if (out_hidden && sc.final_hidden.host_ptr) {
        std::memcpy(out_hidden, sc.final_hidden.host_ptr, static_cast<size_t>(cfg.d_model) * sizeof(float));
    }

    if (!compute_full_lmhead) {
        return -1;
    }

    if (out_logits) {
        std::memcpy(out_logits, sc.logits.host_ptr, static_cast<size_t>(cfg.vocab_size) * sizeof(float));
    }
    return static_cast<int32_t>(*static_cast<const uint32_t*>(sc.argmax_out.host_ptr));
#endif
}

bool Qwen4Runner::forward_verify_tree(const int32_t* tokens,
                                      const int32_t* parents,
                                      const int32_t* node_pos,
                                      int32_t n_nodes,
                                      int32_t start_pos,
                                      bool compute_full_lmhead) {
    if (!initialized_ || rt_.is_device_lost() || n_nodes <= 0 || n_nodes > weights_.cfg.max_verify_k) return false;
    if (nemochonk_) {
        return nemochonk_->forward_verify_tree(tokens, parents, node_pos, n_nodes, start_pos, compute_full_lmhead);
    }
#if !STRIX_HAS_VULKAN
    (void)tokens; (void)parents; (void)node_pos; (void)start_pos; (void)compute_full_lmhead;
    return false;
#else
    const auto& cfg = weights_.cfg;
    auto& sc = scratch_;

    // 1. Snapshot ONLY the 2-int PLE rolling predecessor window on CPU!
    // GPU conv states (ple_conv_hist, gdn_conv_state[0..29]) and DeltaNet S_0 (63 MB) are NEVER mutated
    // during verify (update_history=false, update_conv_state=false, TreeWY read-only), so ZERO copies needed!
    ple_prev_snap_ = ple_.save_prev_window();

    // 2. Write embeddings, tree PLE Engrams, and tree parent indices into UMA staging
    float* emb_dst = static_cast<float*>(sc.emb_in.host_ptr);
    for (int32_t i = 0; i < n_nodes; ++i) {
        STRIX_MOE_CPU_NS::extract_embedding_row(weights_.tok_embd_type, weights_.tok_embd_host_ptr,
                                                tokens[i], cfg.d_model,
                                                emb_dst + static_cast<size_t>(i) * cfg.d_model);
    }
    if (ple_.is_enabled()) {
        ple_.gather_tree(tokens, parents, n_nodes, static_cast<float*>(sc.ple_emb.host_ptr));
    }
    std::memcpy(sc.tree_parents.host_ptr, parents, static_cast<size_t>(n_nodes) * sizeof(int32_t));
    // Populate sc.tok_ids[0..n_nodes-1] with exact logical tree RoPE positions (or start_pos + i fallback)
    auto* pos_dst = static_cast<uint32_t*>(sc.tok_ids.host_ptr);
    if (node_pos) {
        for (int32_t i = 0; i < n_nodes; ++i) {
            pos_dst[i] = static_cast<uint32_t>(node_pos[i]);
        }
    } else {
        for (int32_t i = 0; i < n_nodes; ++i) {
            pos_dst[i] = static_cast<uint32_t>(start_pos + i);
        }
    }

    // Set StepControlBlock.flags bit 0 (is_tree_verify = 1) for BOTH pre-recorded AND dynamic paths!
    // QSA RoPE & Lightning Indexer shaders read ctrl->flags to rotate at sc.tok_ids[b], skip Mode 2
    // mutation, and pool newly completed tree blocks on-the-fly along each node's ancestor branch.
    auto* ctrl = static_cast<StepControlBlock*>(sc.step_ctrl.host_ptr);
    fill_step_ctrl(ctrl, static_cast<uint32_t>(start_pos), static_cast<uint32_t>(mtp_kv_pos_),
                   static_cast<uint32_t>(n_nodes), /*flags=*/1u);

    // 3. Submit pre-recorded verify CB for K=2..16 (ZERO CPU CB recording overhead!) or dynamic fallback
    high_water_pos_ = std::max(high_water_pos_, start_pos + n_nodes);
    if (opts_.use_prerecorded_cb && single_cb_valid_ && compute_full_lmhead &&
        n_nodes >= 2 && n_nodes <= kMaxPreRecVerifyK) {
        const double sub_ms = rt_.submit_and_wait(verify_cb_[n_nodes - 2]);
        if (vk_prof_pool_ != VK_NULL_HANDLE && vk_prof_samples_ver_ < 8u) {
            ++vk_prof_samples_ver_;
            dump_vk_profile("verify", static_cast<uint32_t>(n_nodes), sub_ms, cfg.n_layers);
        }
        return !rt_.is_device_lost();
    }

    rt_.begin_cmd(work_cb_, true);
    rt_.cmd_barrier_transfer_to_compute(work_cb_);

    vk_.cmd_hc_broadcast(work_cb_, sc.emb_in.bda, sc.res_hc.bda,
                         static_cast<uint32_t>(cfg.d_model),
                         static_cast<uint32_t>(cfg.hc_count),
                         static_cast<uint32_t>(n_nodes));
    rt_.cmd_barrier_compute(work_cb_);

    for (int32_t il = 0; il < cfg.n_layers; ++il) {
        record_layer(work_cb_, weights_.layers[il],
                     static_cast<uint32_t>(start_pos),
                     static_cast<uint32_t>(n_nodes),
                     /*use_ctrl_block=*/false, /*is_mtp=*/false, /*is_tree_verify=*/true);
    }

    // Tap ALL n_nodes res_hc vectors [n_nodes, 8192] into sc.mtp_h_in for zero-recompute next MTP round!
    vk_.cmd_copy_f32(work_cb_, sc.res_hc.bda, sc.mtp_h_in.bda,
                     static_cast<uint32_t>(n_nodes * cfg.hc_dim()));

    // Collapse all n_nodes -> sc.final_hidden [n_nodes, 2048]
    vk_.cmd_hc_mix(work_cb_,
                   weights_.output_hc_norm, TensorRef{},
                   weights_.output_hc_down, TensorRef{},
                   weights_.output_hc_up,
                   sc.res_hc.bda, sc.hc_xn.bda, sc.hc_lo_inj.bda, sc.hc_up.bda,
                   sc.q8_act_q.bda, sc.q8_act_ds.bda, sc.final_hidden.bda,
                   static_cast<uint32_t>(cfg.d_model),
                   static_cast<uint32_t>(cfg.hc_count),
                   static_cast<uint32_t>(cfg.hc_low_rank),
                   cfg.rms_eps, static_cast<uint32_t>(n_nodes), /*has_inject=*/false);
    rt_.cmd_barrier_compute(work_cb_);

    if (compute_full_lmhead) {
        vk_.cmd_lm_head_and_argmax(work_cb_, weights_.output, sc, cfg, static_cast<uint32_t>(n_nodes));
    }

    rt_.cmd_barrier_host_read(work_cb_);
    rt_.end_cmd(work_cb_);
    rt_.submit_and_wait(work_cb_);
    release_pending_slab_pins();
    return !rt_.is_device_lost();
#endif
}

bool Qwen4Runner::commit_verify_path(const int32_t* tokens,
                                     const int32_t* accept_nodes,
                                     int32_t n_accept,
                                     int32_t start_pos) {
    if (!initialized_ || rt_.is_device_lost() || n_accept <= 0) return false;
    if (nemochonk_) {
        const bool ok = nemochonk_->commit_verify_path(tokens, accept_nodes, n_accept, start_pos);
        cur_pos_ = nemochonk_->current_pos();
        mtp_kv_pos_ = nemochonk_->mtp_kv_pos();
        active_kv_tokens_ = nemochonk_->active_kv_tokens();
        return ok;
    }
#if !STRIX_HAS_VULKAN
    (void)tokens; (void)accept_nodes; (void)start_pos;
    return false;
#else
    const auto& cfg = weights_.cfg;
    auto& sc = scratch_;

    // 1. Write accepted node indices for TreeWY DeltaNet commit
    std::memcpy(sc.tree_accept_path.host_ptr, accept_nodes, static_cast<size_t>(n_accept) * sizeof(int32_t));

    // Check if accepted path is non-contiguous (e.g. branching tree took branch 2: [0, 2, 4])
    bool contiguous = true;
    for (int32_t i = 0; i < n_accept; ++i) {
        if (accept_nodes[i] != i) {
            contiguous = false;
            break;
        }
    }

    // 2. Advance CPU PLE rolling predecessor window strictly along the accepted path!
    const int32_t last_node = accept_nodes[n_accept - 1];
    ple_.restore_prev_window(ple_prev_snap_);
    for (int32_t i = 0; i < n_accept; ++i) {
        ple_.push_token(tokens[accept_nodes[i]]);
    }

    // 3. If branching tree took a non-contiguous path, compact QSA KV & raw indexer cells into [start_pos .. start_pos+n_accept-1]
    const bool qsa_host_mapped = (weights_.n_qsa_layers > 0 && sc.k_cache[0].host_ptr != nullptr);
    if (!contiguous && qsa_host_mapped) {
        const size_t kv_stride_b = cfg.qsa_kv_stride_bytes();
        const size_t idx_stride  = static_cast<size_t>(cfg.idx_head_dim); // 128 f16
        for (int32_t q = 0; q < weights_.n_qsa_layers; ++q) {
            auto* k_base = static_cast<uint8_t*>(sc.k_cache[q].host_ptr);
            auto* v_base = static_cast<uint8_t*>(sc.v_cache[q].host_ptr);
            auto* r_base = static_cast<uint16_t*>(sc.idx_k_raw_cache[q].host_ptr);
            for (int32_t i = 0; i < n_accept; ++i) {
                const int32_t src_slot = start_pos + accept_nodes[i];
                std::memcpy(qsa_k_tmp_.data() + i * kv_stride_b, k_base + src_slot * kv_stride_b, kv_stride_b);
                std::memcpy(qsa_v_tmp_.data() + i * kv_stride_b, v_base + src_slot * kv_stride_b, kv_stride_b);
                std::memcpy(qsa_idx_tmp_.data() + i * idx_stride, r_base + src_slot * idx_stride, idx_stride * sizeof(uint16_t));
            }
            std::memcpy(k_base + start_pos * kv_stride_b, qsa_k_tmp_.data(), n_accept * kv_stride_b);
            std::memcpy(v_base + start_pos * kv_stride_b, qsa_v_tmp_.data(), n_accept * kv_stride_b);
            std::memcpy(r_base + start_pos * idx_stride, qsa_idx_tmp_.data(), n_accept * idx_stride * sizeof(uint16_t));
        }
    }

    // Check whether any accepted token completes a 4-token Lightning Indexer block ((p & 3) == 3)
    bool has_completed_qsa_blk = false;
    for (int32_t p = start_pos; p < start_pos + n_accept; ++p) {
        if ((p & 3) == 3) {
            has_completed_qsa_blk = true;
            break;
        }
    }

    // 4. Single GPU commit CB (ALL copies & QSA block pooling on GPU @ 110 GB/s — ZERO slow CPU WC reads!):
    //    - Commit 30 DeltaNet TreeWY states into S_0
    //    - Copy accepted post-conv snapshots from gdn_conv_snap & ple_conv_snap on GPU
    //    - Compact QSA KV & raw indexer cells on GPU when device_only (!qsa_host_mapped)
    //    - Pool any newly completed 4-token Lightning Indexer blocks into idx_k_pool_cache via ctrl->flags = 2u
    //    - Copy last accepted node's tapped res_hc into sc.mtp_h_in[0]
    auto* ctrl = static_cast<StepControlBlock*>(sc.step_ctrl.host_ptr);
    ctrl->flags = has_completed_qsa_blk ? 2u : 0u;

    rt_.begin_cmd(work_cb_, true);
    rt_.cmd_barrier_transfer_to_compute(work_cb_);

    if (!contiguous && !qsa_host_mapped) {
        // Topological tree order guarantees accept_nodes[i] >= i and strictly increasing,
        // so copying in ascending i order with per-step transfer barriers never clobbers future sources.
        const size_t kv_stride_b  = cfg.qsa_kv_stride_bytes();
        const size_t raw_stride_b = static_cast<size_t>(cfg.idx_head_dim) * sizeof(uint16_t);
        bool did_copy = false;
        for (int32_t i = 0; i < n_accept; ++i) {
            if (accept_nodes[i] == i) continue;
            const size_t src_slot = static_cast<size_t>(start_pos + accept_nodes[i]);
            const size_t dst_slot = static_cast<size_t>(start_pos + i);
            for (int32_t q = 0; q < weights_.n_qsa_layers; ++q) {
                VkBufferCopy rk{sc.k_cache[q].offset + src_slot * kv_stride_b,
                                sc.k_cache[q].offset + dst_slot * kv_stride_b, kv_stride_b};
                vkCmdCopyBuffer(work_cb_, sc.k_cache[q].buffer, sc.k_cache[q].buffer, 1, &rk);
                VkBufferCopy rv{sc.v_cache[q].offset + src_slot * kv_stride_b,
                                sc.v_cache[q].offset + dst_slot * kv_stride_b, kv_stride_b};
                vkCmdCopyBuffer(work_cb_, sc.v_cache[q].buffer, sc.v_cache[q].buffer, 1, &rv);
                VkBufferCopy rr{sc.idx_k_raw_cache[q].offset + src_slot * raw_stride_b,
                                sc.idx_k_raw_cache[q].offset + dst_slot * raw_stride_b, raw_stride_b};
                vkCmdCopyBuffer(work_cb_, sc.idx_k_raw_cache[q].buffer, sc.idx_k_raw_cache[q].buffer, 1, &rr);
            }
            VkMemoryBarrier mb{};
            mb.sType         = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
            mb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            mb.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
            vkCmdPipelineBarrier(work_cb_,
                                 VK_PIPELINE_STAGE_TRANSFER_BIT,
                                 VK_PIPELINE_STAGE_TRANSFER_BIT,
                                 0, 1, &mb, 0, nullptr, 0, nullptr);
            did_copy = true;
        }
        if (did_copy) {
            rt_.cmd_barrier_transfer_to_compute(work_cb_);
        }
    }

    if (ple_.is_enabled() && sc.ple_conv_hist.valid() && sc.ple_conv_snap.valid()) {
        const uint64_t snap_off = static_cast<uint64_t>(last_node) * 9ULL * 8192ULL * sizeof(float);
        vk_.cmd_copy_f32(work_cb_, sc.ple_conv_snap.bda + snap_off, sc.ple_conv_hist.bda, 9u * 8192u);
    }

    for (int32_t il = 0; il < cfg.n_layers; ++il) {
        if (weights_.layers[il].is_recurrent) {
            const int32_t g = weights_.layers[il].gdn_slot;
            vk_.cmd_gdn_tree_wy_commit(work_cb_, weights_.layers[il], sc, cfg,
                                       static_cast<uint32_t>(n_accept), opts_.use_bf16_deltanet_state);
            const uint64_t snap_off = (static_cast<uint64_t>(g) * cfg.max_verify_k + last_node)
                                    * 3ULL * 8192ULL * sizeof(float);
            vk_.cmd_copy_f32(work_cb_, sc.gdn_conv_snap.bda + snap_off,
                             sc.gdn_conv_state[g].bda, 3u * 8192u);
        } else if (has_completed_qsa_blk && weights_.layers[il].idx_q_proj.valid()) {
            // Mode 0 & Mode 1 auto-skip on ctrl->flags bit 1 (commit_pool_only); Mode 2 pools newly completed blocks!
            vk_.cmd_qsa_qkv_rope_and_index(work_cb_, weights_.layers[il], sc, cfg,
                                           static_cast<uint32_t>(start_pos), static_cast<uint32_t>(n_accept),
                                           /*use_ctrl_block=*/false, /*is_mtp_ctrl=*/false);
        }
    }

    if (last_node != 0) {
        const uint64_t src_off = static_cast<uint64_t>(last_node) * cfg.hc_dim() * sizeof(float);
        vk_.cmd_copy_f32(work_cb_, sc.mtp_h_in.bda + src_off, sc.mtp_h_in.bda, static_cast<uint32_t>(cfg.hc_dim()));
    }

    if (active_drafter_ == &dflash2_) {
        if (!contiguous) {
            dflash2_.cmd_compact_taps(work_cb_, n_accept, accept_nodes);
        }
        active_drafter_->inject_context(work_cb_, static_cast<uint32_t>(start_pos), static_cast<uint32_t>(n_accept));
        active_drafter_->commit_accepted(nullptr, n_accept, accept_nodes);
    } else {
        if (dflash2_.valid()) {
            if (!contiguous) {
                dflash2_.cmd_compact_taps(work_cb_, n_accept, accept_nodes);
            }
            dflash2_.cmd_inject_context(work_cb_, static_cast<uint32_t>(start_pos), static_cast<uint32_t>(n_accept));
        }
        if (active_drafter_) {
            active_drafter_->commit_accepted(work_cb_, n_accept, accept_nodes);
        }
    }

    rt_.cmd_barrier_host_read(work_cb_);
    rt_.end_cmd(work_cb_);
    rt_.submit_and_wait(work_cb_);
    ctrl->flags = 0u;
    if (rt_.is_device_lost()) return false;

    cur_pos_ = start_pos + n_accept;
    high_water_pos_ = std::max(high_water_pos_, cur_pos_);
    if (static_cast<int32_t>(active_kv_tokens_.size()) > start_pos) {
        active_kv_tokens_.resize(static_cast<size_t>(start_pos));
    }
    for (int32_t i = 0; i < n_accept; ++i) {
        active_kv_tokens_.push_back(tokens[accept_nodes[i]]);
    }
    return true;
#endif
}

bool Qwen4Runner::mtp_draft_step(int32_t token_id,
                                 int32_t mtp_pos,
                                 int32_t h_in_slot,
                                 int32_t h_out_slot,
                                 int32_t* out_top1,
                                 int32_t* out_top2,
                                 float* out_top1_prob,
                                 float* out_top2_prob) {
    if (!initialized_ || rt_.is_device_lost() || !weights_.has_mtp_layer) return false;
    if (nemochonk_) {
        const bool ok = nemochonk_->mtp_draft_step(token_id, mtp_pos, h_in_slot, h_out_slot,
                                                   out_top1, out_top2, out_top1_prob, out_top2_prob);
        mtp_kv_pos_ = nemochonk_->mtp_kv_pos();
        return ok;
    }
#if !STRIX_HAS_VULKAN
    (void)token_id; (void)mtp_pos; (void)h_in_slot; (void)h_out_slot;
    (void)out_top1; (void)out_top2; (void)out_top1_prob; (void)out_top2_prob;
    return false;
#else
    const auto& cfg = weights_.cfg;
    auto& sc = scratch_;

    STRIX_MOE_CPU_NS::extract_embedding_row(weights_.tok_embd_type, weights_.tok_embd_host_ptr,
                                            token_id, cfg.d_model, static_cast<float*>(sc.emb_in.host_ptr));

    const bool use_shortlist = opts_.use_shortlist_lmhead && shortlist_.valid();
    const bool use_cpu_sl    = use_shortlist && opts_.use_cpu_shortlist;
    const bool need_probs    = (out_top2 != nullptr || out_top1_prob != nullptr || out_top2_prob != nullptr);
    const int32_t lm_mode    = use_cpu_sl ? 2 : (use_shortlist ? (need_probs ? 1 : 0) : (need_probs ? 4 : 3));

    auto record_mtp_cb = [&](VkCommandBuffer cb, bool one_time, bool use_ctrl) {
        rt_.begin_cmd(cb, one_time);
        rt_.cmd_barrier_transfer_to_compute(cb);

        // Ensure requested h_in_slot is at mtp_h_in[0] for cmd_mtp_eh_prep
        if (h_in_slot != 0) {
            const uint64_t src_off = static_cast<uint64_t>(h_in_slot) * cfg.hc_dim() * sizeof(float);
            vk_.cmd_copy_f32(cb, sc.mtp_h_in.bda + src_off, sc.mtp_h_in.bda, static_cast<uint32_t>(cfg.hc_dim()));
            rt_.cmd_barrier_compute(cb);
        }

        // 1. MTP input fusion: e_norm + h_norm[0..3] -> eh_proj -> mtp_res_hc [4, 2048] -> copy to res_hc
        vk_.cmd_mtp_eh_prep(cb, weights_.mtp_layer, sc, cfg, 1);
        rt_.cmd_barrier_compute(cb);
        vk_.cmd_copy_f32(cb, sc.mtp_res_hc.bda, sc.res_hc.bda, static_cast<uint32_t>(cfg.hc_dim()));
        rt_.cmd_barrier_compute(cb);

        // 2. Run blk.40 (QSA + MoE on dedicated qsa_slot=10 reading StepControlBlock::mtp_pos when use_ctrl==true)
        record_layer(cb, weights_.mtp_layer, static_cast<uint32_t>(mtp_pos), 1,
                     /*use_ctrl_block=*/use_ctrl, /*is_mtp=*/true, /*is_tree_verify=*/false);

        // 3. Save updated res_hc into h_out_slot for chained/branching MTP depth j+1
        {
            const uint64_t dst_off = static_cast<uint64_t>(h_out_slot) * cfg.hc_dim() * sizeof(float);
            vk_.cmd_copy_f32(cb, sc.res_hc.bda, sc.mtp_h_in.bda + dst_off, static_cast<uint32_t>(cfg.hc_dim()));
        }

        // 4. Collapse MTP res_hc via nextn_hc_head_{norm,down,up} -> sc.final_hidden[0]
        vk_.cmd_hc_mix(cb,
                       weights_.mtp_layer.nextn_hc_head_norm, TensorRef{},
                       weights_.mtp_layer.nextn_hc_head_down, TensorRef{},
                       weights_.mtp_layer.nextn_hc_head_up,
                       sc.res_hc.bda, sc.hc_xn.bda, sc.hc_lo_inj.bda, sc.hc_up.bda,
                       sc.q8_act_q.bda, sc.q8_act_ds.bda, sc.final_hidden.bda,
                       static_cast<uint32_t>(cfg.d_model),
                       static_cast<uint32_t>(cfg.hc_count),
                       static_cast<uint32_t>(cfg.hc_low_rank),
                       cfg.rms_eps, 1, /*has_inject=*/false);
        rt_.cmd_barrier_compute(cb);

        // 5. LM head scoring (GPU 16K Q4_K shortlist OR CPU L3 shortlist OR full Q6_K fallback)
        if (use_shortlist && !use_cpu_sl) {
            vk_.cmd_lm_head_shortlist(cb,
                                      shortlist_.weights_bda(),
                                      shortlist_.active_count(),
                                      sc.final_hidden.bda,
                                      sc.q8_act_q.bda,
                                      sc.q8_act_ds.bda,
                                      sc.shortlist_logits.bda,
                                      static_cast<uint32_t>(cfg.d_model));
            if (!need_probs) {
                rt_.cmd_barrier_compute(cb);
                vk_.cmd_argmax(cb, sc.shortlist_logits.bda, shortlist_.active_count(), 1,
                               sc.argmax_out.bda, sc.argmax_val.bda);
            }
        } else if (!use_shortlist) {
            if (!need_probs) {
                vk_.cmd_lm_head_and_argmax(cb, weights_.output, sc, cfg, 1);
            } else {
                vk_.cmd_lm_head_full(cb, weights_.output, sc, cfg, 1);
            }
        }

        rt_.cmd_barrier_host_read(cb);
        rt_.end_cmd(cb);
    };

    if (opts_.use_prerecorded_cb) {
        auto* ctrl = static_cast<StepControlBlock*>(sc.step_ctrl.host_ptr);
        fill_step_ctrl(ctrl, static_cast<uint32_t>(cur_pos_), static_cast<uint32_t>(mtp_pos), 1u, 0u);

        int32_t slot_i = 0;
        if (h_in_slot == 0 && h_out_slot == 0) slot_i = 0;
        else if (h_in_slot == 0 && h_out_slot == 1) slot_i = 1;
        else if (h_in_slot == 1 && h_out_slot == 2) slot_i = 2;
        else slot_i = 3;

        auto& slot = mtp_cb_cache_[slot_i];
        const bool uses_gpu_sl = (use_shortlist && !use_cpu_sl);
        const uint32_t cur_sl_count = uses_gpu_sl ? shortlist_.active_count() : 0u;
        if (!slot.valid || slot.h_in != h_in_slot || slot.h_out != h_out_slot ||
            slot.lm_mode != lm_mode || (uses_gpu_sl && slot.sl_count != cur_sl_count)) {
            record_mtp_cb(slot.cb, /*one_time=*/false, /*use_ctrl=*/true);
            slot.h_in     = h_in_slot;
            slot.h_out    = h_out_slot;
            slot.lm_mode  = lm_mode;
            slot.sl_count = cur_sl_count;
            slot.valid    = true;
        }
        rt_.submit_and_wait(slot.cb);
    } else {
        record_mtp_cb(work_cb_, /*one_time=*/true, /*use_ctrl=*/false);
        rt_.submit_and_wait(work_cb_);
    }
    if (rt_.is_device_lost()) return false;
    high_water_pos_ = std::max(high_water_pos_, mtp_pos + 1);

    if (use_cpu_sl) {
        const uint32_t n_sl = shortlist_.active_count();
        int32_t s1 = 0;
        float v1 = 0.0f;
        // Copy 8 KB final_hidden out of WC GPU memory into L1-cached stack buffer ONCE before 12T AVX-512!
        alignas(64) float h_cached[4096];
        std::memcpy(h_cached, sc.final_hidden.host_ptr, static_cast<size_t>(cfg.d_model) * sizeof(float));
        STRIX_MOE_CPU_NS::shortlist_lmhead_q4_k(shortlist_.weights_host(),
                                                static_cast<int32_t>(n_sl),
                                                cfg.d_model,
                                                h_cached,
                                                cpu_shortlist_logits_.data(),
                                                &s1, &v1);
        if (out_top2 || out_top1_prob || out_top2_prob) {
            int32_t idx1 = 0, idx2 = 0;
            softmax_top2(cpu_shortlist_logits_.data(), static_cast<int32_t>(n_sl),
                         &idx1, &idx2, out_top1_prob, out_top2_prob);
            if (out_top1) *out_top1 = shortlist_.slot_to_token(idx1);
            if (out_top2) *out_top2 = shortlist_.slot_to_token(idx2);
        } else {
            if (out_top1) *out_top1 = shortlist_.slot_to_token(s1);
        }
    } else if (use_shortlist) {
        const uint32_t n_sl = shortlist_.active_count();
        if (out_top2 || out_top1_prob || out_top2_prob) {
            int32_t idx1 = 0, idx2 = 0;
            softmax_top2(static_cast<const float*>(sc.shortlist_logits.host_ptr),
                         static_cast<int32_t>(n_sl),
                         &idx1, &idx2, out_top1_prob, out_top2_prob);
            if (out_top1) *out_top1 = shortlist_.slot_to_token(idx1);
            if (out_top2) *out_top2 = shortlist_.slot_to_token(idx2);
        } else {
            const int32_t s1 = static_cast<int32_t>(*static_cast<const uint32_t*>(sc.argmax_out.host_ptr));
            if (out_top1) *out_top1 = shortlist_.slot_to_token(s1);
        }
    } else {
        if (out_top2 || out_top1_prob || out_top2_prob) {
            softmax_top2(static_cast<const float*>(sc.logits.host_ptr),
                         cfg.vocab_size, out_top1, out_top2, out_top1_prob, out_top2_prob);
        } else {
            if (out_top1) *out_top1 = static_cast<int32_t>(*static_cast<const uint32_t*>(sc.argmax_out.host_ptr));
        }
    }

    return true;
#endif
}

bool run_prefix_cache_selftest(std::string* report) {
    struct MockVramSlot { int32_t ckpt_idx = -1; };
    constexpr int32_t kVramSlots = 4;
    constexpr int32_t kTotalSlots = 32;

    std::array<PolicyCkptView, kTotalSlots> ckpts{};
    std::array<MockVramSlot, kVramSlots>    vram{};
    uint64_t lru = 0;
    size_t host_budget = 256ULL * 1024ULL * 1024ULL;
    size_t host_used   = 0;

    auto spill_vram = [&](int32_t vs) -> bool {
        const int32_t ci = vram[vs].ckpt_idx;
        if (ci < 0) return true;
        auto& c = ckpts[ci];
        if (c.host_bytes == 0) c.host_bytes = 64ULL * 1024ULL + c.tokens.size() * 512ULL;
        if (host_budget == 0 || c.host_bytes > host_budget) return false;
        while (host_used + c.host_bytes > host_budget) {
            const int32_t hv = select_host_victim_ckpt(ckpts, kTotalSlots, c.tokens, c.is_boundary, c.steer_tag);
            if (hv < 0) return false;
            host_used -= ckpts[hv].host_bytes;
            ckpts[hv] = {};
        }
        host_used += c.host_bytes;
        c.vram_slot = -1;
        vram[vs].ckpt_idx = -1;
        return true;
    };

    auto save = [&](const std::vector<int32_t>& toks, bool is_boundary, bool has_end_state,
                    uint8_t steer_tag = 0) -> bool {
        for (int32_t i = 0; i < kTotalSlots; ++i) {
            if (ckpts[i].valid && ckpts[i].steer_tag == steer_tag && ckpts[i].tokens == toks) {
                ckpts[i].lru_tick = ++lru;
                ckpts[i].is_boundary |= is_boundary;
                ckpts[i].has_end_state |= has_end_state;
                return true;
            }
        }
        uint32_t inh = 0;
        for (int32_t i = 0; i < kTotalSlots; ++i) {
            if (ckpts[i].valid && ckpts[i].steer_tag == steer_tag && is_strict_prefix(ckpts[i].tokens, toks)) {
                inh = std::max(inh, ckpts[i].hit_count);
            }
        }
        int32_t vs = -1;
        for (int32_t v = 0; v < kVramSlots; ++v) {
            if (vram[v].ckpt_idx < 0) { vs = v; break; }
        }
        if (vs < 0) {
            vs = select_vram_victim_slot(ckpts, vram, kVramSlots, toks, steer_tag);
            const int32_t vc = vram[vs].ckpt_idx;
            if (!spill_vram(vs)) {
                if (vc >= 0 && !is_boundary && ckpts[vc].is_boundary &&
                    ckpts[vc].steer_tag == steer_tag && is_strict_prefix(ckpts[vc].tokens, toks)) {
                    return false;
                }
                if (vc >= 0) ckpts[vc] = {};
                vram[vs].ckpt_idx = -1;
            }
        }
        int32_t ci = -1;
        for (int32_t i = 0; i < kTotalSlots; ++i) {
            if (!ckpts[i].valid) { ci = i; break; }
        }
        if (ci < 0) {
            ci = select_host_victim_ckpt(ckpts, kTotalSlots, toks, is_boundary, steer_tag);
            if (ci < 0) return false;
            host_used -= ckpts[ci].host_bytes;
            ckpts[ci] = {};
        }
        ckpts[ci].valid         = true;
        ckpts[ci].is_boundary   = is_boundary;
        ckpts[ci].has_end_state = has_end_state;
        ckpts[ci].steer_tag     = steer_tag;
        ckpts[ci].vram_slot     = vs;
        ckpts[ci].hit_count     = inh;
        ckpts[ci].lru_tick      = ++lru;
        ckpts[ci].tokens        = toks;
        vram[vs].ckpt_idx       = ci;
        return true;
    };

    auto restore = [&](const std::vector<int32_t>& prompt, bool* was_host_spilled = nullptr,
                       uint8_t steer_tag = 0) -> int32_t {
        int32_t best_ci = -1, best_len = 0;
        const int32_t np = static_cast<int32_t>(prompt.size());
        for (int32_t i = 0; i < kTotalSlots; ++i) {
            const auto& c = ckpts[i];
            if (!c.valid || c.steer_tag != steer_tag || c.tokens.empty()) continue;
            const int32_t L = static_cast<int32_t>(c.tokens.size());
            if (!(c.has_end_state ? (L <= np) : (L < np))) continue;
            if (L < best_len) continue;
            if (L == best_len && (best_ci >= 0 && (ckpts[best_ci].vram_slot >= 0 || c.vram_slot < 0))) continue;
            if (std::memcmp(c.tokens.data(), prompt.data(), static_cast<size_t>(L) * sizeof(int32_t)) != 0) continue;
            best_ci = i; best_len = L;
        }
        if (best_ci < 0) return 0;
        if (was_host_spilled) *was_host_spilled = (ckpts[best_ci].vram_slot < 0);
        if (ckpts[best_ci].vram_slot < 0) {
            int32_t vs = -1;
            for (int32_t v = 0; v < kVramSlots; ++v) {
                if (vram[v].ckpt_idx < 0) { vs = v; break; }
            }
            if (vs < 0) {
                vs = select_vram_victim_slot(ckpts, vram, kVramSlots, prompt, steer_tag);
                if (!spill_vram(vs)) {
                    const int32_t vc = vram[vs].ckpt_idx;
                    if (vc >= 0) ckpts[vc] = {};
                    vram[vs].ckpt_idx = -1;
                }
            }
            host_used -= ckpts[best_ci].host_bytes;
            ckpts[best_ci].host_bytes = 0;
            ckpts[best_ci].vram_slot  = vs;
            vram[vs].ckpt_idx         = best_ci;
        }
        ckpts[best_ci].hit_count += 1;
        ckpts[best_ci].lru_tick   = ++lru;
        return best_len;
    };

    auto make_seq = [](int32_t seed, int32_t len) {
        std::vector<int32_t> v(static_cast<size_t>(len));
        for (int32_t i = 0; i < len; ++i) v[i] = seed * 100000 + i;
        return v;
    };

    // 1. Fill all 4 VRAM slots with prior sessions (code, prose, 4K cold, d1 multi-turn)
    save(make_seq(1, 258), false, false);
    save(make_seq(2, 312), false, false);
    save(make_seq(3, 4033), true, true);
    auto d1_p = make_seq(4, 82);
    save(d1_p, true, true);
    restore(make_seq(4, 288)); // d1 gets hit_count=1

    // 2. Run (d2) Turn 1: L_prompt=1000 (pre-<think>) then L_turn_end=1250 (<think>...</think> + answer)
    auto d2_prompt = make_seq(5, 1000);
    save(d2_prompt, true, true);
    auto d2_turn_end = d2_prompt;
    for (int i = 0; i < 250; ++i) d2_turn_end.push_back(900000 + i);
    save(d2_turn_end, false, false);

    // 3. Run 6 more unrelated prompts (forces Host-RAM spillover beyond 4 VRAM slots!)
    for (int s = 10; s < 16; ++s) {
        save(make_seq(s, 300 + s * 10), true, true);
    }

    // 4. Turn 2 of (d2) arrives with <think>...</think> stripped + 60 new answer/user tokens (1060 total)
    auto d2_turn2 = d2_prompt;
    for (int i = 0; i < 60; ++i) d2_turn2.push_back(700000 + i); // diverges right after L_prompt=1000!
    bool spilled = false;
    const int32_t hit_len = restore(d2_turn2, &spilled);
    const double hit_pct = 100.0 * static_cast<double>(hit_len) / static_cast<double>(d2_turn2.size());

    // 5. Exact-length replay (L == n_prompt)
    const int32_t exact_hit = restore(d2_prompt);

    // 6. Test VRAM-only mode (host_budget=0): L_turn_end MUST NOT evict same-lineage L_prompt!
    std::fill(ckpts.begin(), ckpts.end(), PolicyCkptView{});
    std::fill(vram.begin(), vram.end(), MockVramSlot{});
    host_budget = 0;
    host_used   = 0;
    for (int s = 20; s < 23; ++s) save(make_seq(s, 200 + s), true, true);
    auto sess_p = make_seq(30, 500);
    save(sess_p, true, true);
    auto sess_end = sess_p;
    for (int i = 0; i < 120; ++i) sess_end.push_back(800000 + i);
    save(sess_end, false, false);
    auto sess_t2 = sess_p;
    for (int i = 0; i < 40; ++i) sess_t2.push_back(750000 + i);
    const int32_t no_spill_hit = restore(sess_t2);

    // 7. Toggling steer_tag (0 <-> 1) retains BOTH unsteered ("off") and steered ("low") lineages without wiping!
    std::fill(ckpts.begin(), ckpts.end(), PolicyCkptView{});
    std::fill(vram.begin(), vram.end(), MockVramSlot{});
    host_budget = 256ULL * 1024ULL * 1024ULL;
    host_used   = 0;

    auto shared_sys = make_seq(40, 400);
    auto off_p = shared_sys;
    off_p.push_back(990001); // </think>
    auto off_end = off_p;
    for (int i = 0; i < 120; ++i) off_end.push_back(910000 + i);

    auto low_p = shared_sys;
    auto low_end = low_p;
    for (int i = 0; i < 150; ++i) low_end.push_back(920000 + i);

    // Save same shared prefix under BOTH steer_tag=0 (unsteered) and steer_tag=1 (steered)
    save(shared_sys, true, true, 0);
    save(off_p, true, true, 0);
    save(off_end, false, false, 0);

    save(low_p, true, true, 1);
    save(low_end, false, false, 1);

    // Force spillover across both tags
    for (int s = 50; s < 56; ++s) {
        save(make_seq(s, 250 + s), true, true, static_cast<uint8_t>(s & 1));
    }

    auto off_t2 = off_p;
    for (int i = 0; i < 40; ++i) off_t2.push_back(710000 + i);
    auto low_t2 = low_p;
    for (int i = 0; i < 40; ++i) low_t2.push_back(720000 + i);

    const int32_t steer_off_hit   = restore(off_t2, nullptr, 0);
    const int32_t steer_low_hit   = restore(low_t2, nullptr, 1);
    const int32_t steer_exact_0   = restore(shared_sys, nullptr, 0);
    const int32_t steer_exact_1   = restore(shared_sys, nullptr, 1);
    const int32_t steer_cross_off = restore(low_t2, nullptr, 0); // matches shared_sys (400, steer_tag=0), NOT low_end (steer_tag=1)

    const bool ram_ok = (hit_len == 1000) && (hit_pct > 90.0) && spilled &&
                        (exact_hit == 1000) && (no_spill_hit == 500) &&
                        (steer_off_hit == 401) && (steer_low_hit == 400) &&
                        (steer_exact_0 == 400) && (steer_exact_1 == 400) &&
                        (steer_cross_off == 400);

    // ------------------------------------------------------------------------
    // 8. NVMe Disk Tier Tests (--cache-disk STRXCKP1, CRC64, compat_hash, LRU)
    // ------------------------------------------------------------------------
    const auto test_pid = std::chrono::steady_clock::now().time_since_epoch().count();
    const std::filesystem::path disk_root =
        std::filesystem::temp_directory_path() / ("strix_ckpt_selftest_" + std::to_string(test_pid));
    struct DiskDirGuard {
        std::filesystem::path p;
        ~DiskDirGuard() {
            std::error_code ec;
            std::filesystem::remove_all(p, ec);
        }
    } disk_guard{disk_root};

    std::error_code fs_ec;
    std::filesystem::create_directories(disk_root / "tmp", fs_ec);
    std::filesystem::create_directories(disk_root / "v1", fs_ec);

    // Create an orphan .tmp file to verify startup purge removes it
    const std::filesystem::path orphan_tmp = disk_root / "tmp" / "orphan_crash_leftover.tmp";
    {
        FILE* tf = std::fopen(orphan_tmp.string().c_str(), "wb");
        if (tf) {
            const char junk[] = "partial";
            std::fwrite(junk, 1, sizeof(junk), tf);
            std::fclose(tf);
        }
    }

    Sha256Stream sh_a;
    sh_a.update("TEST_COMPAT_A", 13);
    const std::array<uint8_t, 32> compat_a = sh_a.finish();
    Sha256Stream sh_b;
    sh_b.update("TEST_COMPAT_B", 13);
    const std::array<uint8_t, 32> compat_b = sh_b.finish();
    const std::string compat16_a = hex_encode(compat_a.data(), 8);

    struct DiskTestCkpt {
        bool                   valid           = false;
        bool                   is_boundary     = false;
        bool                   has_end_state   = false;
        bool                   disk_backed     = false;
        uint8_t                steer_tag       = 0;
        int32_t                vram_slot       = -1;
        uint64_t               lru_tick        = 0;
        uint32_t               hit_count       = 0;
        int32_t                mtp_kv_pos      = 0;
        int32_t                argmax_tok      = 0;
        std::array<int32_t, 2> ple_prev_window = {-1, -1};
        std::vector<int32_t>   tokens;
        std::vector<float>     final_hidden_0;
        std::vector<float>     mtp_h_in_0;
        std::vector<uint8_t>   gdn_ple_blob;
        std::vector<uint8_t>   qsa_blob;
        std::vector<uint8_t>   dflash2_blob;
        std::string            filename;
        uint64_t               file_bytes      = 0;
    };

    auto make_payload_ckpt = [&](int32_t seed, int32_t n_toks, size_t blob_bytes,
                                 bool is_b, bool has_end, uint8_t tag, uint64_t tick, uint32_t hits) {
        DiskTestCkpt c;
        c.valid           = true;
        c.is_boundary     = is_b;
        c.has_end_state   = has_end;
        c.steer_tag       = tag;
        c.lru_tick        = tick;
        c.hit_count       = hits;
        c.mtp_kv_pos      = n_toks;
        c.argmax_tok      = 12345 + seed;
        c.ple_prev_window = {seed * 10 + 1, seed * 10 + 2};
        c.tokens          = make_seq(seed, n_toks);
        if (has_end) {
            c.final_hidden_0.resize(64);
            c.mtp_h_in_0.resize(128);
            for (size_t i = 0; i < 64; ++i) c.final_hidden_0[i] = static_cast<float>(seed) + 0.01f * static_cast<float>(i);
            for (size_t i = 0; i < 128; ++i) c.mtp_h_in_0[i]  = static_cast<float>(seed) - 0.02f * static_cast<float>(i);
        }
        c.gdn_ple_blob.resize(blob_bytes);
        c.qsa_blob.resize(blob_bytes);
        c.dflash2_blob.resize(1024);
        for (size_t i = 0; i < c.gdn_ple_blob.size(); ++i) c.gdn_ple_blob[i] = static_cast<uint8_t>((seed * 31 + i) & 0xFF);
        for (size_t i = 0; i < c.qsa_blob.size(); ++i)     c.qsa_blob[i]     = static_cast<uint8_t>((seed * 17 + i) & 0xFF);
        for (size_t i = 0; i < c.dflash2_blob.size(); ++i) c.dflash2_blob[i] = static_cast<uint8_t>((seed * 7 + i) & 0xFF);
        return c;
    };

    uint64_t test_seq = 0;
    auto write_test_disk = [&](DiskTestCkpt& c, const std::array<uint8_t, 32>& comp,
                               std::vector<DiskTestCkpt>& d_idx, size_t& d_used, size_t d_budget) -> bool {
        if (c.disk_backed) return true; // Never re-demote disk-restored entries
        DiskCkptParsedHeader hdr{};
        hdr.flags = kCkptFlagKvInt8 | kCkptFlagHasDflash2;
        if (c.is_boundary)   hdr.flags |= kCkptFlagBoundary;
        if (c.has_end_state) hdr.flags |= kCkptFlagEndState;
        hdr.steer_tag          = c.steer_tag;
        hdr.compat_hash        = comp;
        hdr.n_tokens           = static_cast<uint32_t>(c.tokens.size());
        hdr.mtp_kv_pos         = c.mtp_kv_pos;
        hdr.argmax_tok         = c.argmax_tok;
        hdr.ple_prev_window    = c.ple_prev_window;
        hdr.lru_tick           = c.lru_tick;
        hdr.hit_count          = c.hit_count;
        hdr.final_hidden_bytes = static_cast<uint32_t>(c.final_hidden_0.size() * sizeof(float));
        hdr.mtp_h_in_bytes     = static_cast<uint32_t>(c.mtp_h_in_0.size() * sizeof(float));
        hdr.gdn_ple_bytes      = c.gdn_ple_blob.size();
        hdr.qsa_bytes          = c.qsa_blob.size();
        hdr.dflash2_bytes      = c.dflash2_blob.size();
        hdr.created_ns         = ++test_seq;
        uint64_t need = 0;
        if (!ckpt_expected_file_size(hdr, need) || need > d_budget) return false;
        while (d_used + need > d_budget) {
            const int32_t dv = select_host_victim_ckpt(d_idx, static_cast<int32_t>(d_idx.size()),
                                                       c.tokens, c.is_boundary, c.steer_tag);
            if (dv < 0) return false;
            std::error_code rec;
            std::filesystem::remove(disk_root / "v1" / d_idx[dv].filename, rec);
            d_used -= static_cast<size_t>(d_idx[dv].file_bytes);
            d_idx.erase(d_idx.begin() + dv);
        }
        const uint64_t th = ckpt_token_hash64(c.tokens, c.steer_tag);
        uint8_t thb[8];
        write_u64_le(thb, th);
        const std::string c16 = hex_encode(comp.data(), 8);
        const std::string fname = c16 + "_" + hex_encode(thb, 8) + ".ckpt";
        const auto tmp_p = disk_root / "tmp" / (fname + "." + std::to_string(++test_seq) + ".tmp");
        const auto dst_p = disk_root / "v1" / fname;
        uint64_t wbytes = 0;
        if (!write_ckpt_file_atomic(tmp_p, dst_p, disk_root / "v1", hdr, c.tokens,
                                    c.final_hidden_0, c.mtp_h_in_0,
                                    c.gdn_ple_blob, c.qsa_blob, c.dflash2_blob, &wbytes)) {
            return false;
        }
        c.filename    = fname;
        c.file_bytes  = wbytes;
        c.disk_backed = true;
        d_idx.push_back(c);
        d_used += static_cast<size_t>(wbytes);
        return true;
    };

    auto reload_test_disk = [&](const std::array<uint8_t, 32>& comp,
                                std::vector<DiskTestCkpt>& d_idx, size_t& d_used) {
        d_idx.clear();
        d_used = 0;
        std::error_code rec;
        if (std::filesystem::exists(disk_root / "tmp", rec)) {
            for (const auto& de : std::filesystem::directory_iterator(disk_root / "tmp", rec)) {
                if (de.is_regular_file(rec)) std::filesystem::remove(de.path(), rec);
            }
        }
        for (const auto& de : std::filesystem::directory_iterator(disk_root / "v1", rec)) {
            if (!de.is_regular_file(rec) || de.path().extension() != ".ckpt") continue;
            DiskCkptParsedHeader hdr{};
            std::vector<int32_t> toks;
            uint64_t fsz = 0;
            if (!read_ckpt_header_and_tokens(de.path(), comp, hdr, toks, fsz)) continue;
            DiskTestCkpt e;
            e.valid           = true;
            e.is_boundary     = (hdr.flags & kCkptFlagBoundary) != 0;
            e.has_end_state   = (hdr.flags & kCkptFlagEndState) != 0;
            e.disk_backed     = true;
            e.steer_tag       = hdr.steer_tag;
            e.lru_tick        = hdr.lru_tick;
            e.hit_count       = hdr.hit_count;
            e.mtp_kv_pos      = hdr.mtp_kv_pos;
            e.argmax_tok      = hdr.argmax_tok;
            e.ple_prev_window = hdr.ple_prev_window;
            e.tokens          = std::move(toks);
            e.filename        = de.path().filename().string();
            e.file_bytes      = fsz;
            d_used += static_cast<size_t>(fsz);
            d_idx.push_back(std::move(e));
        }
    };

    // (i) Write to disk -> simulated restart (clear RAM + reload) -> CRC64 verify -> exact restore + no re-demote
    std::vector<DiskTestCkpt> disk_idx;
    size_t disk_used = 0;
    const size_t big_budget = 64ULL << 20;
    auto orig_c1 = make_payload_ckpt(101, 256, 32768, true, true, 0, 10, 2);
    auto orig_c2 = make_payload_ckpt(102, 192, 16384, false, false, 0, 11, 0);
    const bool w_ok = write_test_disk(orig_c1, compat_a, disk_idx, disk_used, big_budget)
                   && write_test_disk(orig_c2, compat_a, disk_idx, disk_used, big_budget);
    // Simulate restart: wipe in-memory index, reload from disk
    disk_idx.clear();
    disk_used = 0;
    reload_test_disk(compat_a, disk_idx, disk_used);
    const bool orphan_purged = !std::filesystem::exists(orphan_tmp, fs_ec);
    const bool reload_ok     = (disk_idx.size() == 2) && orphan_purged;

    // Verify full CRC64 read & exact byte-for-byte restoration
    bool disk_restore_exact = false;
    bool no_redemote_ok = false;
    {
        std::string rerr;
        DiskCkptParsedHeader rhdr{};
        std::vector<int32_t> rtoks;
        std::vector<float> rfh, rmtp;
        std::vector<uint8_t> rgdn, rqsa, rdf;
        if (read_ckpt_full_verified(disk_root / "v1" / orig_c1.filename, compat_a,
                                    rhdr, rtoks, rfh, rmtp, rgdn, rqsa, rdf, &rerr)) {
            disk_restore_exact = (rtoks == orig_c1.tokens)
                              && (rfh == orig_c1.final_hidden_0)
                              && (rmtp == orig_c1.mtp_h_in_0)
                              && (rgdn == orig_c1.gdn_ple_blob)
                              && (rqsa == orig_c1.qsa_blob)
                              && (rdf == orig_c1.dflash2_blob)
                              && (rhdr.ple_prev_window == orig_c1.ple_prev_window)
                              && (rhdr.argmax_tok == orig_c1.argmax_tok)
                              && (rhdr.mtp_kv_pos == orig_c1.mtp_kv_pos);
            // Restored entry carries disk_backed=true and must NOT re-demote to disk
            DiskTestCkpt restored_c = orig_c1;
            restored_c.disk_backed = true;
            const size_t used_before = disk_used;
            const bool skip_write = write_test_disk(restored_c, compat_a, disk_idx, disk_used, big_budget);
            no_redemote_ok = skip_write && (disk_used == used_before) && (disk_idx.size() == 2);
        }
    }

    // (ii) CRC64 corruption rejection: flip 1 byte inside payload of orig_c2, verify rejection!
    bool crc_reject_ok = false;
    {
        const auto corrupt_path = disk_root / "v1" / orig_c2.filename;
        FILE* cf = std::fopen(corrupt_path.string().c_str(), "r+b");
        if (cf) {
            std::fseek(cf, 200, SEEK_SET);
            uint8_t byte_val = 0;
            if (std::fread(&byte_val, 1, 1, cf) == 1) {
                byte_val ^= 0x5Au;
                std::fseek(cf, 200, SEEK_SET);
                std::fwrite(&byte_val, 1, 1, cf);
            }
            std::fclose(cf);
        }
        std::string rerr;
        DiskCkptParsedHeader rhdr{};
        std::vector<int32_t> rtoks;
        std::vector<float> rfh, rmtp;
        std::vector<uint8_t> rgdn, rqsa, rdf;
        crc_reject_ok = !read_ckpt_full_verified(corrupt_path, compat_a,
                                                 rhdr, rtoks, rfh, rmtp, rgdn, rqsa, rdf, &rerr)
                     && (rerr.find("CRC64") != std::string::npos);
    }

    // (iii) compat_hash mismatch rejection (both index reload & direct read!)
    bool compat_reject_ok = false;
    {
        std::vector<DiskTestCkpt> wrong_idx;
        size_t wrong_used = 0;
        reload_test_disk(compat_b, wrong_idx, wrong_used);
        std::string rerr;
        DiskCkptParsedHeader rhdr{};
        std::vector<int32_t> rtoks;
        std::vector<float> rfh, rmtp;
        std::vector<uint8_t> rgdn, rqsa, rdf;
        const bool direct_rejected = !read_ckpt_full_verified(disk_root / "v1" / orig_c1.filename, compat_b,
                                                              rhdr, rtoks, rfh, rmtp, rgdn, rqsa, rdf, &rerr);
        compat_reject_ok = wrong_idx.empty() && direct_rejected && (rerr.find("compat_hash") != std::string::npos);
    }

    // (iv) Disk LRU eviction respecting select_host_victim_ckpt priority
    bool disk_lru_ok = false;
    {
        // Clear v1/ and run tight budget (~200 KiB, each ckpt ~70 KiB -> holds at most 2)
        for (const auto& de : std::filesystem::directory_iterator(disk_root / "v1", fs_ec)) {
            std::filesystem::remove(de.path(), fs_ec);
        }
        disk_idx.clear();
        disk_used = 0;
        const size_t tight_budget = 160ULL * 1024ULL;
        auto lru_a = make_payload_ckpt(201, 128, 32768, false, false, 0, 1, 0); // non-boundary, hit=0, old -> evict 1st!
        auto lru_b = make_payload_ckpt(202, 128, 32768, true,  true,  0, 2, 3); // boundary, hit=3 -> survives!
        auto lru_c = make_payload_ckpt(203, 128, 32768, false, false, 0, 3, 0); // non-boundary, hit=0, newer -> evict 2nd!
        auto lru_d = make_payload_ckpt(204, 128, 32768, true,  true,  0, 4, 1); // boundary, hit=1 -> survives!
        const bool ok_all = write_test_disk(lru_a, compat_a, disk_idx, disk_used, tight_budget)
                         && write_test_disk(lru_b, compat_a, disk_idx, disk_used, tight_budget)
                         && write_test_disk(lru_c, compat_a, disk_idx, disk_used, tight_budget)
                         && write_test_disk(lru_d, compat_a, disk_idx, disk_used, tight_budget);
        bool has_b = false, has_d = false, has_a = false;
        for (const auto& e : disk_idx) {
            if (e.tokens == lru_b.tokens) has_b = true;
            if (e.tokens == lru_d.tokens) has_d = true;
            if (e.tokens == lru_a.tokens) has_a = true;
        }
        disk_lru_ok = ok_all && (disk_used <= tight_budget) && (disk_idx.size() == 2)
                   && has_b && has_d && !has_a
                   && !std::filesystem::exists(disk_root / "v1" / lru_a.filename, fs_ec);
    }

    // 9. Cross-Turn Prompt-Lookup rolling pool & -1 boundary sentinel safety
    bool cross_turn_lookup_ok = false;
    {
        MtpSpeculator spec(nullptr);
        Qwen4Tokenizer dummy_tok;
        spec.set_prompt_lookup(true, 6, 3);

        const int32_t turn1[] = { 101, 102, 103, 104, 105, 106, 107, 108 };
        spec.append_cross_turn_tokens(turn1, 8);

        // Turn 2 ends with [101, 102, 103, 104] -> must draft [105, 106, 107, 108] from Turn 1
        const int32_t turn2_hit[] = { 500, 501, 101, 102, 103, 104 };
        spec.reset_context(turn2_hit, 6);
        int32_t draft[8] = {};
        int32_t match_ngram = 0;
        const int32_t n_hit = spec.lookup_index().lookup(dummy_tok, 3, 6, false, draft, &match_ngram);
        const bool hit_ok = (n_hit == 4 && draft[0] == 105 && draft[1] == 106 && draft[2] == 107 && draft[3] == 108);

        // Turn 2 suffix bridging Turn 1 end [107, 108] + Turn 2 start [500, 501] must NOT match across -1 sentinel!
        const int32_t turn2_bridge[] = { 700, 701, 107, 108, 500, 501 };
        // Seed turn2_hit into pool then reset with bridge query
        spec.append_cross_turn_tokens(turn2_hit, 6);
        spec.reset_context(turn2_bridge, 6);
        int32_t draft_bridge[8] = {};
        const int32_t n_bridge = spec.lookup_index().lookup(dummy_tok, 3, 6, false, draft_bridge, nullptr);

        // Rolling cap <= 8192 tokens
        std::vector<int32_t> big(9000, 42);
        spec.append_cross_turn_tokens(big.data(), static_cast<int32_t>(big.size()));
        const bool cap_ok = (spec.cross_turn_pool_size() <= 8192);

        cross_turn_lookup_ok = hit_ok && (n_bridge == 0) && cap_ok;
    }

    const bool disk_ok = w_ok && reload_ok && disk_restore_exact && no_redemote_ok &&
                         crc_reject_ok && compat_reject_ok && disk_lru_ok;
    const bool ok = ram_ok && disk_ok && cross_turn_lookup_ok;
    if (report) {
        std::ostringstream oss;
        oss << "turn2_stripped_hit=" << hit_len << "/" << d2_turn2.size()
            << " (" << hit_pct << "%, from_host_spill=" << (spilled ? "yes" : "no") << ")"
            << ", exact_len_hit=" << exact_hit << "/" << d2_prompt.size()
            << ", vram_only_lineage_hit=" << no_spill_hit << "/" << sess_t2.size()
            << ", steer_toggle_off=" << steer_off_hit << "/" << off_t2.size()
            << ", steer_toggle_low=" << steer_low_hit << "/" << low_t2.size()
            << ", disk_reload_crc_exact=" << (disk_restore_exact && reload_ok && no_redemote_ok ? "PASS" : "FAIL")
            << ", disk_crc_corrupt_reject=" << (crc_reject_ok ? "PASS" : "FAIL")
            << ", disk_compat_reject=" << (compat_reject_ok ? "PASS" : "FAIL")
            << ", disk_lru_evict=" << (disk_lru_ok ? "PASS" : "FAIL")
            << ", cross_turn_lookup_pool=" << (cross_turn_lookup_ok ? "PASS" : "FAIL");
        *report = oss.str();
    }
    return ok;
}

bool Qwen4Runner::dump_probe_hidden(const std::string& out_path) const {
    if (!probe_hidden_buf_.host_ptr) return false;
    FILE* f = std::fopen(out_path.c_str(), "wb");
    if (!f) return false;
    const size_t n_floats = static_cast<size_t>(weights_.cfg.n_layers) * static_cast<size_t>(weights_.cfg.d_model);
    const size_t written = std::fwrite(probe_hidden_buf_.host_ptr, sizeof(float), n_floats, f);
    std::fclose(f);
    return written == n_floats;
}

void Qwen4Runner::set_steering_clamp(float clamp_frac) {
    if (!steer_enabled_ || !steer_buf_.host_ptr) return;
    const int32_t D = weights_.cfg.d_model;
    float* base = static_cast<float*>(steer_buf_.host_ptr);
    for (int slot = 0; slot < kMaxSteerLayers * 2; ++slot) {
        if (steer_slot_active_[slot]) {
            base[static_cast<size_t>(slot) * kSteerSlotFloats + static_cast<size_t>(D) + 3u] = clamp_frac;
        }
    }
    clear_prefix_cache();
    compute_compat_hash();
    reload_disk_index();
}

void Qwen4Runner::set_steering_paused(bool paused) {
    if (!steer_enabled_ || !steer_buf_.host_ptr) return;
    const int32_t D = weights_.cfg.d_model;
    float* base = static_cast<float*>(steer_buf_.host_ptr);
    for (int slot = 0; slot < kMaxSteerLayers * 2; ++slot) {
        if (steer_slot_active_[slot]) {
            base[static_cast<size_t>(slot) * kSteerSlotFloats + static_cast<size_t>(D) + 2u] = paused ? 0.0f : 1.0f;
        }
    }
}

void Qwen4Runner::clear_steering() {
    steer_enabled_ = false;
    std::memset(steer_slot_active_, 0, sizeof(steer_slot_active_));
    if (steer_buf_.host_ptr) {
        std::memset(steer_buf_.host_ptr, 0, static_cast<size_t>(kMaxSteerLayers * 2) * kSteerSlotBytes);
    }
    clear_prefix_cache();
    compute_compat_hash();
    reload_disk_index();
    if (opts_.use_prerecorded_cb && weights_.cfg.moe_cpu_layers == 0 &&
        (!expert_mgr_.is_initialized() || gpu_direct_dual_prec_)) {
        record_prerecorded_single_cb();
    }
}

int Qwen4Runner::load_steering_file(const std::string& path) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f || !steer_buf_.host_ptr) {
        if (f) std::fclose(f);
        return -1;
    }
    std::memset(steer_slot_active_, 0, sizeof(steer_slot_active_));
    std::memset(steer_buf_.host_ptr, 0, static_cast<size_t>(kMaxSteerLayers * 2) * kSteerSlotBytes);

    struct EntryHdr { int32_t layer; int32_t target; float alpha; float beta; };
    const int32_t D = weights_.cfg.d_model;
    std::vector<float> vec(static_cast<size_t>(D));
    int count = 0;
    EntryHdr hdr{};
    while (std::fread(&hdr, sizeof(hdr), 1, f) == 1) {
        if (std::fread(vec.data(), sizeof(float), static_cast<size_t>(D), f) != static_cast<size_t>(D)) break;
        if (hdr.layer < 0 || hdr.layer >= kMaxSteerLayers || hdr.layer >= weights_.cfg.n_layers) continue;
        auto write_slot = [&](int slot) {
            float* dst = static_cast<float*>(steer_buf_.host_ptr) + static_cast<size_t>(slot) * kSteerSlotFloats;
            std::memcpy(dst, vec.data(), static_cast<size_t>(D) * sizeof(float));
            dst[D]     = hdr.alpha;
            dst[D + 1] = hdr.beta;
            dst[D + 2] = 1.0f;
            steer_slot_active_[slot] = true;
            ++count;
        };
        if (hdr.target == 0 || hdr.target == 2) write_slot(hdr.layer * 2);
        if (hdr.target == 1 || hdr.target == 2) write_slot(hdr.layer * 2 + 1);
    }
    std::fclose(f);
    steer_enabled_ = (count > 0);
    clear_prefix_cache();
    compute_compat_hash();
    reload_disk_index();
    if (opts_.use_prerecorded_cb && weights_.cfg.moe_cpu_layers == 0 &&
        (!expert_mgr_.is_initialized() || gpu_direct_dual_prec_)) {
        record_prerecorded_single_cb();
    }
    std::fprintf(stderr, "[strix-steer] loaded %d active steering slot(s) from %s\n", count, path.c_str());
    return count;
}

void Qwen4Runner::release_pending_slab_pins() {
    if (pending_slab_layer_ != UINT32_MAX && !pending_slab_pins_.empty()) {
        if (expert_mgr_.is_initialized()) {
            expert_mgr_.release_pins(pending_slab_layer_, pending_slab_pins_.data(),
                                     static_cast<uint32_t>(pending_slab_pins_.size()));
        }
        pending_slab_pins_.clear();
        pending_slab_layer_ = UINT32_MAX;
    }
}

bool Qwen4Runner::init_expert_memory(std::string* err) {
    const bool want_strixe2 = !opts_.strixe2_cold_dir.empty();
    dynamic_slab_mode_ = (opts_.vram_expert_budget_mb > 0u || want_strixe2 || weights_.auto_dynamic_slab);
    const bool need_expert_mgr = (weights_.cfg.moe_cpu_layers > 0 ||
                                  opts_.arena_budget_mb > 0 ||
                                  opts_.vram_expert_budget_mb > 0 ||
                                  weights_.auto_dynamic_slab ||
                                  !opts_.gmoe_profile_path.empty() ||
                                  want_strixe2);
    if (!need_expert_mgr) {
        return true;
    }

    const int32_t n_layers = weights_.cfg.n_layers;
    const int32_t n_exp    = weights_.cfg.n_experts;
    cpu_moe_views_.assign(static_cast<size_t>(std::max(0, n_layers)), Qwen4CpuMoeView{});

    auto align256 = [](size_t n) -> size_t { return (n + 255ULL) & ~255ULL; };
    size_t max_exp_bytes = 0;
    for (int32_t il = 0; il < n_layers; ++il) {
        const auto& lw = weights_.layers[static_cast<size_t>(il)];
        auto& view     = cpu_moe_views_[static_cast<size_t>(il)];
        const std::string pfx = "blk." + std::to_string(il) + ".";

        auto resolve_exps = [&](const TensorRef& ref, const char* suffix,
                                GgmlType& out_type, const uint8_t*& out_ptr, uint64_t& out_stride,
                                uint64_t fallback_stride) {
            out_type   = ref.type;
            out_ptr    = static_cast<const uint8_t*>(ref.host_ptr);
            out_stride = fallback_stride;
            if (!out_ptr || out_stride == 0) {
                if (const GgufTensorInfo* ti = weights_.archive.find_tensor(pfx + suffix)) {
                    out_type = ti->type;
                    if (!out_ptr) out_ptr = ti->host_ptr;
                    if (out_stride == 0 && n_exp > 0) {
                        out_stride = ti->byte_size / static_cast<uint64_t>(n_exp);
                    }
                }
            }
        };

        auto resolve_shexp = [&](const TensorRef& ref, const char* suffix,
                                 GgmlType& out_type, const uint8_t*& out_ptr) {
            out_type = ref.type;
            out_ptr  = static_cast<const uint8_t*>(ref.host_ptr);
            if (!out_ptr) {
                if (const GgufTensorInfo* ti = weights_.archive.find_tensor(pfx + suffix)) {
                    out_type = ti->type;
                    out_ptr  = ti->host_ptr;
                }
            }
        };

        resolve_exps(lw.ffn_gate_exps, "ffn_gate_exps.weight", view.gate_type, view.gate_exps, view.gate_exp_stride, lw.gate_exp_stride);
        resolve_exps(lw.ffn_up_exps,   "ffn_up_exps.weight",   view.up_type,   view.up_exps,   view.up_exp_stride,   lw.up_exp_stride);
        resolve_exps(lw.ffn_down_exps, "ffn_down_exps.weight", view.down_type, view.down_exps, view.down_exp_stride, lw.down_exp_stride);
        resolve_shexp(lw.ffn_gate_shexp, "ffn_gate_shexp.weight", view.sh_gate_type, view.gate_shexp);
        resolve_shexp(lw.ffn_up_shexp,   "ffn_up_shexp.weight",   view.sh_up_type,   view.up_shexp);
        resolve_shexp(lw.ffn_down_shexp, "ffn_down_shexp.weight", view.sh_down_type, view.down_shexp);
        // Prefer cached host mmap pointer for Fate CPU router dot product (avoids uncached WC VRAM reads on UMA).
        if (const GgufTensorInfo* rti = weights_.archive.find_tensor(pfx + "ffn_gate_inp.weight")) {
            view.router_gate_type = rti->type;
            view.router_gate_host = rti->host_ptr;
        }
        if (!view.router_gate_host) {
            resolve_shexp(lw.ffn_gate_inp, "ffn_gate_inp.weight", view.router_gate_type, view.router_gate_host);
        }

        if (dynamic_slab_mode_) {
            view.slab_gate_off    = 0;
            view.slab_up_off      = align256(static_cast<size_t>(view.gate_exp_stride));
            view.slab_down_off    = view.slab_up_off + align256(static_cast<size_t>(view.up_exp_stride));
            view.slab_total_bytes = view.slab_down_off + static_cast<size_t>(view.down_exp_stride);
            max_exp_bytes         = std::max<size_t>(max_exp_bytes, view.slab_total_bytes);
        } else {
            max_exp_bytes = std::max<size_t>(max_exp_bytes, static_cast<size_t>(view.gate_exp_stride));
            max_exp_bytes = std::max<size_t>(max_exp_bytes, static_cast<size_t>(view.up_exp_stride));
            max_exp_bytes = std::max<size_t>(max_exp_bytes, static_cast<size_t>(view.down_exp_stride));
        }
    }

    // Phase B: Pre-scan STRIXE2 cold-expert sidecar directory so slot_size_bytes and FlatQuant/EoRA factors
    // are validated BEFORE ExpertMemoryManager allocates Tier-0 VRAM slabs.
    if (const char* dump_env = std::getenv("STRIX_DUMP_MOE_STATES"); dump_env && dump_env[0] != '\0') {
        dump_moe_states_path_ = dump_env;
        dump_moe_states_.assign(static_cast<size_t>(std::max(0, n_layers)), {});
    }
    struct Strixe2LayerPlan {
        int32_t               layer_idx          = -1;
        std::string           path;
        uint32_t              n_cold             = 0u;
        size_t                stride_bytes       = 0u;
        bool                  flatquant_absorbed = false;
        bool                  inline_eora16      = false;
        bool                  htq3_down          = false;
        bool                  milo_q4_eora16_gu  = false;
        std::vector<uint32_t> cold_expert_ids;
    };
    std::vector<Strixe2LayerPlan> strixe2_plans;
    bool any_flatquant_absorbed = false;
    bool any_inline_eora16 = false;
    bool any_htq3_down = false;
    bool any_milo_q4_eora16_gu = false;
    if (want_strixe2) {
        if ((weights_.cfg.d_model % 64) != 0 || (weights_.cfg.moe_ffn % 64) != 0) {
            if (err) *err = "STRIXE2 HTQ2 requires d_model and moe_ffn to be multiples of 64";
            return false;
        }
        const std::filesystem::path dir(opts_.strixe2_cold_dir);
        std::error_code ec;
        if (!std::filesystem::exists(dir, ec) || !std::filesystem::is_directory(dir, ec)) {
            if (err) *err = "STRIXE2 cold-expert directory not found: " + opts_.strixe2_cold_dir;
            return false;
        }
        for (int32_t il = 0; il < n_layers; ++il) {
            char f0[64], f1[64], f2[64];
            std::snprintf(f0, sizeof(f0), "layer_%02d_cold.strixe", il);
            std::snprintf(f1, sizeof(f1), "layer_%02d_cold.strixe2", il);
            std::snprintf(f2, sizeof(f2), "layer_%d_cold.strixe", il);
            std::filesystem::path found;
            for (const char* cand : {f0, f1, f2}) {
                const auto p = dir / cand;
                if (std::filesystem::exists(p, ec) && !ec) { found = p; break; }
            }
            if (found.empty()) continue;

            uint8_t hpage[kStrixeHeaderPageBytes]{};
            std::ifstream ifs(found, std::ios::binary);
            if (!ifs) {
                if (err) *err = "Failed to open STRIXE2 cold file: " + found.string();
                return false;
            }
            ifs.read(reinterpret_cast<char*>(hpage), static_cast<std::streamsize>(sizeof(hpage)));
            const size_t got = static_cast<size_t>(ifs.gcount());
            Strixe2HeaderInfo probe{};
            if (!parse_strixe2_header(hpage, got, probe, err)) {
                return false;
            }
            if (!probe.is_v2_soa) {
                if (err) *err = "STRIXE2 sidecar must be v2 SoA format: " + found.string();
                return false;
            }
            if (probe.header.dim != static_cast<uint32_t>(weights_.cfg.d_model) ||
                probe.header.inter_dim != static_cast<uint32_t>(weights_.cfg.moe_ffn)) {
                if (err) {
                    *err = "STRIXE2 dimension mismatch in " + found.string() +
                           " (file=" + std::to_string(probe.header.dim) + "x" + std::to_string(probe.header.inter_dim) +
                           ", model=" + std::to_string(weights_.cfg.d_model) + "x" + std::to_string(weights_.cfg.moe_ffn) + ")";
                }
                return false;
            }
            max_exp_bytes = std::max<size_t>(max_exp_bytes, static_cast<size_t>(probe.header.expert_stride_bytes));
            any_flatquant_absorbed = any_flatquant_absorbed || probe.flatquant_absorbed;
            any_inline_eora16 = any_inline_eora16 || probe.inline_eora16;
            any_htq3_down = any_htq3_down || probe.htq3_down;
            any_milo_q4_eora16_gu = any_milo_q4_eora16_gu || probe.milo_q4_eora16_gu;
            strixe2_plans.push_back(Strixe2LayerPlan{
                il, found.string(), probe.header.n_cold_experts,
                static_cast<size_t>(probe.header.expert_stride_bytes), probe.flatquant_absorbed,
                probe.inline_eora16, probe.htq3_down, probe.milo_q4_eora16_gu,
                std::move(probe.cold_expert_ids)
            });
        }
        if (strixe2_plans.empty()) {
            if (err) *err = "No layer_XX_cold.strixe files found in --strixe2-dir: " + opts_.strixe2_cold_dir;
            return false;
        }
        if ((any_htq3_down || any_milo_q4_eora16_gu) && !rt_.caps().has_dp4a) {
            if (err) {
                *err = "STRIXE2 M1B (HTQ3-down / MiLo Q4_0 EoRA) requires Vulkan DP4A (VK_KHR_shader_integer_dot_product)";
            }
            return false;
        }

        // Load FlatQuant Kronecker factors (explicit --flatquant-factors > <strixe2-dir>/flatquant_factors.safetensors > GGUF)
        flatquant_factors_ = {};
        std::string fq_path = opts_.flatquant_factors_path;
        if (fq_path.empty()) {
            const auto auto_sf = dir / "flatquant_factors.safetensors";
            if (std::filesystem::exists(auto_sf, ec) && !ec) {
                fq_path = auto_sf.string();
            }
        }
        if (!fq_path.empty()) {
            if (!load_flatquant_factors_safetensors(fq_path, static_cast<uint32_t>(weights_.cfg.d_model),
                                                    flatquant_factors_, err)) {
                return false;
            }
        } else {
            (void)load_flatquant_factors_from_gguf(weights_.archive, static_cast<uint32_t>(n_layers),
                                                   static_cast<uint32_t>(weights_.cfg.d_model),
                                                   flatquant_factors_, nullptr);
        }

        // Fail fast if any STRIXE2 layer has EoRA-16 (FP16 or MiLo Q4_0) set without valid eora_shared_a.bin!
        eora_shared_a_ = {};
        if (any_inline_eora16 || any_milo_q4_eora16_gu) {
            const auto eora_a_path = dir / "eora_shared_a.bin";
            if (!load_eora_shared_a(eora_a_path.string(),
                                    static_cast<uint32_t>(n_layers),
                                    static_cast<uint32_t>(weights_.cfg.d_model),
                                    static_cast<uint32_t>(weights_.cfg.moe_ffn),
                                    eora_shared_a_, err)) {
                return false;
            }
        }

        // Fail fast if any STRIXE2 layer has kStrixeFlagFlatQuantAbsorbed set without valid P_L/P_R factors!
        if (any_flatquant_absorbed) {
            for (const auto& plan : strixe2_plans) {
                if (plan.flatquant_absorbed &&
                    flatquant_factors_.for_layer(static_cast<uint32_t>(plan.layer_idx)) == nullptr) {
                    if (err) {
                        *err = "STRIXE2 layer " + std::to_string(plan.layer_idx) +
                               " has kStrixeFlagFlatQuantAbsorbed set, but no matching FlatQuant P_L/P_R factors were found";
                    }
                    return false;
                }
            }
        }
    }

    if (max_exp_bytes == 0) {
        max_exp_bytes = 1ULL << 20;
    }

    // Ensure host-cached transfer buffer exists when budget-constrained dynamic slab / CPU split triggers
    if (!scratch_.moe_cpu_xfer.valid()) {
        auto align64 = [](size_t n) -> size_t { return (n + 63ULL) & ~63ULL; };
        const size_t B    = static_cast<size_t>(std::max(1, weights_.cfg.max_batch));
        const size_t D    = static_cast<size_t>(std::max(1, weights_.cfg.d_model));
        const size_t topk = static_cast<size_t>(std::max(1, weights_.cfg.top_k));
        auto& lay = scratch_.moe_cpu_layout;
        size_t off = 0;
        lay.mixed_off        = off; off += align64(B * D * sizeof(float));
        lay.topk_ids_off     = off; off += align64(B * topk * sizeof(uint32_t));
        lay.topk_weights_off = off; off += align64(B * topk * sizeof(float));
        lay.topk_act_k_off   = off; off += align64(B * sizeof(uint32_t));
        lay.shared_gate_off  = off; off += align64(B * sizeof(float));
        lay.sh_down_off      = off; off += align64(B * D * sizeof(float));
        lay.proj_out_off     = off; off += align64(B * D * sizeof(float));
        lay.total_bytes      = off;
        scratch_.moe_cpu_xfer = rt_.alloc_buffer(lay.total_bytes, /*host_cached=*/true, /*device_only=*/false);
        if (!scratch_.moe_cpu_xfer.valid() || !scratch_.moe_cpu_xfer.host_ptr) {
            if (err) *err = "Failed to allocate host-cached ExpertMemoryManager MoE transfer buffer";
            return false;
        }
    }

    if (dynamic_slab_mode_) {
        const size_t B    = static_cast<size_t>(std::max(1, weights_.cfg.max_batch));
        const size_t D    = static_cast<size_t>(std::max(1, weights_.cfg.d_model));
        const size_t topk = static_cast<size_t>(std::max(1, weights_.cfg.top_k));
        scratch_.moe_slab_descs      = rt_.alloc_buffer(B * topk * sizeof(MoeSlabHitDesc), /*host_cached=*/true, /*device_only=*/false);
        scratch_.moe_slab_groups     = rt_.alloc_buffer(B * topk * sizeof(StrixExpertGroup), /*host_cached=*/true, /*device_only=*/false);
        scratch_.moe_slab_tok_ranges = rt_.alloc_buffer(B * 2ULL * sizeof(uint32_t), /*host_cached=*/true, /*device_only=*/false);
        scratch_.moe_slab_cpu_out    = rt_.alloc_buffer(B * D * sizeof(float), /*host_cached=*/true, /*device_only=*/false);
        if (!scratch_.moe_slab_descs.valid() || !scratch_.moe_slab_descs.host_ptr ||
            !scratch_.moe_slab_groups.valid() || !scratch_.moe_slab_groups.host_ptr ||
            !scratch_.moe_slab_tok_ranges.valid() || !scratch_.moe_slab_tok_ranges.host_ptr ||
            !scratch_.moe_slab_cpu_out.valid() || !scratch_.moe_slab_cpu_out.host_ptr) {
            if (err) *err = "Failed to allocate dynamic expert slab dispatch buffers";
            return false;
        }
        if (slab_fence_ == VK_NULL_HANDLE) {
            slab_fence_ = rt_.create_fence(false);
        }
    }

    // Resolve async prefetch default: ON on large-ReBAR UMA GPUs, OFF on discrete non-UMA GPUs
    // (eliminates Windows NVIDIA Vulkan async DMA fence contention unless explicitly opted in).
    const int32_t pref_ov = (opts_.async_prefetch_override >= 0)
        ? opts_.async_prefetch_override
        : (opts_.enable_async_prefetch ? -1 : 0);
    opts_.enable_async_prefetch = (resolve_async_prefetch_default(pref_ov, rt_.caps().has_large_rebar_uma) != 0u);

    ExpertMemoryConfig emc{};
    emc.arena_budget_mb = opts_.arena_budget_mb;
    const uint64_t total_exps = static_cast<uint64_t>(std::max(1, n_layers)) * static_cast<uint64_t>(std::max(1, n_exp));
    const uint64_t all_mb = (total_exps * align256(max_exp_bytes) + (1ULL << 20) - 1ULL) >> 20;
    if (opts_.vram_expert_budget_mb > 0u) {
        emc.vram_expert_budget_mb = opts_.vram_expert_budget_mb;
    } else if (dynamic_slab_mode_ && !rt_.caps().is_unified_memory) {
        // Auto-size lossless Tier-0 expert budget on discrete GPUs using real VK_EXT_memory_budget
        // while preserving 1,536 MiB WDDM safety floor (512 MiB POSIX) + lazy prefix slot headroom.
        const VkMemoryBudgetInfo vbi = rt_.query_device_local_memory_budget();
        const uint64_t lazy_prefix_bytes = (!prefix_host_pinned_ && prefix_max_slots_ > 0)
            ? static_cast<uint64_t>(prefix_max_slots_) *
              (prefix_qsa_bytes_ + (dflash2_.valid() ? dflash2_.kv_backup_bytes() : 0ULL))
            : 0ULL;
        const uint64_t htq2_pad_bytes = want_strixe2 ? (32ULL << 20) : 0ULL;
#ifdef _WIN32
        const uint64_t os_reserve = vbi.from_ext ? (1024ULL << 20) : kDefaultWindowsWddmReserveBytes;
        const uint64_t budget_guard = 640ULL << 20; // VK_EXT_memory_budget already accounts for WDDM OS/DWM overhead
#else
        const uint64_t os_reserve = kDefaultDiscreteReserveBytes;
        const uint64_t budget_guard = 512ULL << 20;
#endif
        const uint64_t heap_ceiling = (vbi.heap_size_bytes > os_reserve)
            ? (vbi.heap_size_bytes - os_reserve) : 0ULL;
        const uint64_t ext_ceiling = (vbi.from_ext && vbi.budget_bytes > budget_guard)
            ? (vbi.budget_bytes - budget_guard) : heap_ceiling;
        const uint64_t safe_ceiling = std::min(heap_ceiling, ext_ceiling);
        const uint64_t used_plus_lazy = vbi.usage_bytes + lazy_prefix_bytes + htq2_pad_bytes;
        const uint64_t safe_bytes = (safe_ceiling > used_plus_lazy) ? (safe_ceiling - used_plus_lazy) : 0ULL;
        const uint64_t auto_mb_raw = (safe_bytes >> 20) & ~63ULL;
        emc.vram_expert_budget_mb = static_cast<uint32_t>(std::clamp<uint64_t>(auto_mb_raw, 256ULL, all_mb));
        std::fprintf(stderr,
                     "[strix-vram] Discrete auto-budget (%s): heap=%llu MiB budget=%llu MiB ceiling=%llu MiB "
                     "used=%llu MiB tracked=%llu MiB (weights=%llu MiB scratch=%llu MiB batch=%d mtp=%d "
                     "prefix_slots=%d(%s) lazy_prefix=%llu MiB reserve=%llu MiB) -> expert_slab=%u MiB\n",
                     vbi.from_ext ? "VK_EXT_memory_budget" : "tracked",
                     static_cast<unsigned long long>(vbi.heap_size_bytes >> 20),
                     static_cast<unsigned long long>(vbi.budget_bytes >> 20),
                     static_cast<unsigned long long>(safe_ceiling >> 20),
                     static_cast<unsigned long long>(vbi.usage_bytes >> 20),
                     static_cast<unsigned long long>(vbi.tracked_alloc_bytes >> 20),
                     static_cast<unsigned long long>(weights_.weight_arena.total_allocated_bytes() >> 20),
                     static_cast<unsigned long long>(scratch_.state_arena.total_allocated_bytes() >> 20),
                     weights_.cfg.max_batch,
                     weights_.has_mtp_layer ? 1 : 0,
                     prefix_max_slots_,
                     prefix_host_pinned_ ? "host-dma" : "vram",
                     static_cast<unsigned long long>(lazy_prefix_bytes >> 20),
                     static_cast<unsigned long long>(os_reserve >> 20),
                     emc.vram_expert_budget_mb);
    } else if (want_strixe2) {
        const uint64_t uma_cap_mb = (rt_.caps().is_unified_memory && rt_.caps().device_local_bytes > (4ULL << 30))
            ? ((rt_.caps().device_local_bytes - (3ULL << 30)) >> 20)
            : 8192ULL;
        emc.vram_expert_budget_mb = static_cast<uint32_t>(std::clamp<uint64_t>(all_mb, 256ULL, std::max<uint64_t>(8192ULL, uma_cap_mb)));
    }
    emc.enable_async_prefetch        = opts_.enable_async_prefetch ? 1u : 0u;

    // Auto-discover & persist .gmoe.profile sidecar (supports both GPRF v1 and Strata Q4US v1).
    std::string effective_profile = opts_.gmoe_profile_path;
    const std::string sidecar_profile = model_path_.empty() ? std::string() : (model_path_ + ".gmoe.profile");
    if (effective_profile.empty() && !sidecar_profile.empty()) {
        std::error_code pec;
        if (std::filesystem::is_regular_file(std::filesystem::path(sidecar_profile), pec) && !pec) {
            effective_profile = sidecar_profile;
            std::fprintf(stderr, "[strix-slab] Auto-loading expert routing profile: %s\n", effective_profile.c_str());
        }
    }
    if (!effective_profile.empty() && !is_q4us_profile_file(effective_profile)) {
        auto_profile_save_path_ = effective_profile;
    } else {
        auto_profile_save_path_ = sidecar_profile;
    }
    emc.gmoe_profile_path            = effective_profile;
    emc.moe_cpu_layers               = weights_.cfg.moe_cpu_layers;
    emc.total_layers                 = n_layers;
    emc.experts_per_layer            = dynamic_slab_mode_ ? n_exp : (n_exp * 3);
    emc.slot_size_bytes              = align256(max_exp_bytes);
    // Build tight Multi-Size-Class Tier-0 VRAM pools in dynamic slab mode:
    //  - 100% lossless UD-Q4_K_XL: eliminates ~9.3% cross-layer padding waste across Q4_K/Q5_K/Q6_K classes.
    //  - Dual-Precision STRIXE2 HTQ2: packs cold ~0.85 MiB HTQ2 experts at 2.6x density without wasting 2.20 MiB slots!
    std::vector<std::vector<uint8_t>> is_strixe2_cold_mask;
    std::vector<size_t> layer_strixe2_stride(static_cast<size_t>(std::max(0, n_layers)), 0u);
    if (dynamic_slab_mode_ && n_layers > 0 && n_exp > 0) {
        if (!strixe2_plans.empty()) {
            is_strixe2_cold_mask.assign(static_cast<size_t>(n_layers),
                                        std::vector<uint8_t>(static_cast<size_t>(n_exp), 0u));
            for (const auto& plan : strixe2_plans) {
                if (plan.layer_idx < 0 || plan.layer_idx >= n_layers) continue;
                layer_strixe2_stride[static_cast<size_t>(plan.layer_idx)] = align256(plan.stride_bytes);
                for (uint32_t eid : plan.cold_expert_ids) {
                    if (eid < static_cast<uint32_t>(n_exp)) {
                        is_strixe2_cold_mask[static_cast<size_t>(plan.layer_idx)][eid] = 1u;
                    }
                }
            }
        }
        std::vector<size_t> layer_native_bytes(static_cast<size_t>(n_layers), 0u);
        std::map<size_t, uint32_t> native_class_counts;
        std::map<size_t, uint32_t> cold_class_counts;
        uint64_t total_hot_native_bytes = 0ULL;
        for (int32_t il = 0; il < n_layers; ++il) {
            const size_t nsz = align256(cpu_moe_views_[static_cast<size_t>(il)].slab_total_bytes);
            layer_native_bytes[static_cast<size_t>(il)] = nsz;
            uint32_t n_cold_il = 0u;
            if (!is_strixe2_cold_mask.empty()) {
                for (uint8_t m : is_strixe2_cold_mask[static_cast<size_t>(il)]) {
                    if (m) ++n_cold_il;
                }
            }
            const uint32_t n_hot_il = (static_cast<uint32_t>(n_exp) > n_cold_il)
                ? (static_cast<uint32_t>(n_exp) - n_cold_il) : 0u;
            if (nsz > 0u && n_hot_il > 0u) {
                native_class_counts[nsz] += n_hot_il;
                total_hot_native_bytes += static_cast<uint64_t>(n_hot_il) * nsz;
            }
            if (n_cold_il > 0u && layer_strixe2_stride[static_cast<size_t>(il)] > 0u) {
                cold_class_counts[layer_strixe2_stride[static_cast<size_t>(il)]] += n_cold_il;
            }
        }
        const uint64_t est_tier0_bytes = static_cast<uint64_t>(emc.vram_expert_budget_mb) << 20;
        // When Dual-Precision STRIXE2 cold layers are present and the hot lossless subset fits comfortably
        // within <= 80% of Tier 0 VRAM, guarantee 100% residency for every hot lossless expert and give
        // all remaining VRAM to the dense ~0.85 MiB STRIXE2 HTQ2 class!
        const bool pin_all_hot_native = (!cold_class_counts.empty() &&
                                         est_tier0_bytes > 0ULL &&
                                         total_hot_native_bytes > 0ULL &&
                                         total_hot_native_bytes <= (est_tier0_bytes * 4ULL) / 5ULL);
        for (const auto& [csz, cnt] : cold_class_counts) {
            emc.size_classes.push_back(ExpertSizeClassSpec{csz, cnt, 0ULL});
        }
        for (const auto& [nsz, cnt] : native_class_counts) {
            const uint64_t explicit_b = pin_all_hot_native ? (static_cast<uint64_t>(cnt) * nsz) : 0ULL;
            emc.size_classes.push_back(ExpertSizeClassSpec{nsz, cnt, explicit_b});
        }
        if (!emc.size_classes.empty()) {
            emc.expert_size_lookup = [layer_native_bytes, is_strixe2_cold_mask, layer_strixe2_stride](
                                         uint32_t layer, uint32_t expert) -> size_t {
                if (!is_strixe2_cold_mask.empty() &&
                    layer < is_strixe2_cold_mask.size() &&
                    expert < is_strixe2_cold_mask[layer].size() &&
                    is_strixe2_cold_mask[layer][expert] != 0u &&
                    layer_strixe2_stride[layer] > 0u) {
                    return layer_strixe2_stride[layer];
                }
                if (layer < layer_native_bytes.size() && layer_native_bytes[layer] > 0u) {
                    return layer_native_bytes[layer];
                }
                return 0u;
            };
        }
    }
    emc.is_unified_memory            = rt_.caps().is_unified_memory;
    emc.uma_shared_alias             = rt_.caps().has_large_rebar_uma;
    emc.allow_host_tier0_fallback    = true;
    emc.release_host_pages_on_upload = true;
    emc.admission_min_hits           = dynamic_slab_mode_ ? 2u : 1u;
    emc.lfu_decay_tau                = dynamic_slab_mode_ ? (256.0 * static_cast<double>(std::max(1, n_layers))) : 64.0;
    emc.shallow_retention_bias       = dynamic_slab_mode_ ? 0.35 : 0.0;
    emc.cpu_fallback = [](const MoeCpuFallbackRequest& req) {
        const auto* ctx = static_cast<const Qwen4CpuFallbackCtx*>(req.user_ctx);
        if (ctx) {
            run_qwen4_cpu_moe(*ctx, req.x_in, req.expert_ids, req.expert_weights, req.y_out, req.batch);
        }
    };

    if (!expert_mgr_.init(emc, &rt_, err)) {
        return false;
    }

    const uint32_t u_n_exp = static_cast<uint32_t>(std::max(0, n_exp));
    for (int32_t il = 0; il < n_layers; ++il) {
        const auto& view = cpu_moe_views_[static_cast<size_t>(il)];
        const uint32_t u_layer = static_cast<uint32_t>(il);
        for (uint32_t e = 0; e < u_n_exp; ++e) {
            if (dynamic_slab_mode_) {
                // Skip redundant native upload for cold experts that will be registered as STRIXE2 HTQ2 right below
                if (!is_strixe2_cold_mask.empty() &&
                    static_cast<size_t>(il) < is_strixe2_cold_mask.size() &&
                    e < is_strixe2_cold_mask[static_cast<size_t>(il)].size() &&
                    is_strixe2_cold_mask[static_cast<size_t>(il)][e] != 0u) {
                    continue;
                }
                if (view.gate_exps && view.up_exps && view.down_exps &&
                    view.gate_exp_stride > 0 && view.up_exp_stride > 0 && view.down_exp_stride > 0) {
                    ExpertSliceSource packed{};
                    packed.byte_size    = view.slab_total_bytes;
                    packed.is_file_mmap = true;
                    packed.part_count   = 3u;
                    packed.parts[0]     = {view.gate_exps + static_cast<size_t>(e) * static_cast<size_t>(view.gate_exp_stride),
                                           static_cast<size_t>(view.gate_exp_stride), view.slab_gate_off};
                    packed.parts[1]     = {view.up_exps + static_cast<size_t>(e) * static_cast<size_t>(view.up_exp_stride),
                                           static_cast<size_t>(view.up_exp_stride), view.slab_up_off};
                    packed.parts[2]     = {view.down_exps + static_cast<size_t>(e) * static_cast<size_t>(view.down_exp_stride),
                                           static_cast<size_t>(view.down_exp_stride), view.slab_down_off};
                    (void)expert_mgr_.register_expert_slice(ExpertKey::make(u_layer, e), packed);
                }
            } else {
                if (view.gate_exps && view.gate_exp_stride > 0) {
                    ExpertSliceSource g_src{};
                    g_src.host_ptr     = view.gate_exps + static_cast<size_t>(e) * static_cast<size_t>(view.gate_exp_stride);
                    g_src.byte_size    = static_cast<size_t>(view.gate_exp_stride);
                    g_src.is_file_mmap = true;
                    (void)expert_mgr_.register_expert_slice(ExpertKey::make(u_layer, e), g_src);
                }
                if (view.up_exps && view.up_exp_stride > 0) {
                    ExpertSliceSource u_src{};
                    u_src.host_ptr     = view.up_exps + static_cast<size_t>(e) * static_cast<size_t>(view.up_exp_stride);
                    u_src.byte_size    = static_cast<size_t>(view.up_exp_stride);
                    u_src.is_file_mmap = true;
                    (void)expert_mgr_.register_expert_slice(ExpertKey::make(u_layer, u_n_exp + e), u_src);
                }
                if (view.down_exps && view.down_exp_stride > 0) {
                    ExpertSliceSource d_src{};
                    d_src.host_ptr     = view.down_exps + static_cast<size_t>(e) * static_cast<size_t>(view.down_exp_stride);
                    d_src.byte_size    = static_cast<size_t>(view.down_exp_stride);
                    d_src.is_file_mmap = true;
                    (void)expert_mgr_.register_expert_slice(ExpertKey::make(u_layer, 2u * u_n_exp + e), d_src);
                }
            }
        }
    }

    // Phase B: Register STRIXE2 cold-expert slices (overriding cold expert IDs with ExpertSlabQuantTag::Strixe2Htq2),
    // upload FlatQuant Kronecker P_L/P_R factor matrices, and allocate HTQ2 GPU scratch.
    if (!strixe2_plans.empty()) {
        // Compute contiguous GPU buffer size for all required FlatQuant factors (global + per-layer)
        size_t fq_buf_bytes = 0u;
        size_t global_pl_off = 0u, global_pr_off = 0u;
        const bool has_global_fq = flatquant_factors_.global.valid();
        if (has_global_fq) {
            global_pl_off = fq_buf_bytes;
            fq_buf_bytes += align256(flatquant_factors_.global.p_l.size() * sizeof(float));
            global_pr_off = fq_buf_bytes;
            fq_buf_bytes += align256(flatquant_factors_.global.p_r.size() * sizeof(float));
        }
        std::vector<size_t> layer_pl_off(static_cast<size_t>(n_layers), SIZE_MAX);
        std::vector<size_t> layer_pr_off(static_cast<size_t>(n_layers), SIZE_MAX);
        for (const auto& plan : strixe2_plans) {
            if (!plan.flatquant_absorbed) continue;
            const uint32_t ul = static_cast<uint32_t>(plan.layer_idx);
            if (ul < flatquant_factors_.layers.size() && flatquant_factors_.layers[ul].valid()) {
                layer_pl_off[ul] = fq_buf_bytes;
                fq_buf_bytes += align256(flatquant_factors_.layers[ul].p_l.size() * sizeof(float));
                layer_pr_off[ul] = fq_buf_bytes;
                fq_buf_bytes += align256(flatquant_factors_.layers[ul].p_r.size() * sizeof(float));
            }
        }
        if (fq_buf_bytes > 0u) {
            flatquant_factors_buf_ = rt_.alloc_buffer(fq_buf_bytes, /*host_cached=*/false, /*device_only=*/false);
            if (!flatquant_factors_buf_.valid() || !flatquant_factors_buf_.host_ptr) {
                if (err) *err = "Failed to allocate GPU buffer for FlatQuant Kronecker P_L/P_R factors";
                return false;
            }
            auto* dst_base = static_cast<uint8_t*>(flatquant_factors_buf_.host_ptr);
            std::memset(dst_base, 0, fq_buf_bytes);
            if (has_global_fq) {
                std::memcpy(dst_base + global_pl_off, flatquant_factors_.global.p_l.data(),
                            flatquant_factors_.global.p_l.size() * sizeof(float));
                std::memcpy(dst_base + global_pr_off, flatquant_factors_.global.p_r.data(),
                            flatquant_factors_.global.p_r.size() * sizeof(float));
            }
            for (const auto& plan : strixe2_plans) {
                const uint32_t ul = static_cast<uint32_t>(plan.layer_idx);
                if (layer_pl_off[ul] != SIZE_MAX) {
                    const auto& lf = flatquant_factors_.layers[ul];
                    std::memcpy(dst_base + layer_pl_off[ul], lf.p_l.data(), lf.p_l.size() * sizeof(float));
                    std::memcpy(dst_base + layer_pr_off[ul], lf.p_r.data(), lf.p_r.size() * sizeof(float));
                }
            }
        }

        // Upload Shared-A EoRA-Eig r=16 factors (5.00 MiB A_in only for MiLo/HTQ3-down, or 6.25 MiB with A_down) to VRAM
        size_t eora_a_in_layer_bytes = 0u;
        size_t eora_a_down_base_off = 0u;
        size_t eora_a_down_layer_bytes = 0u;
        if ((any_inline_eora16 || any_milo_q4_eora16_gu) && eora_shared_a_.valid()) {
            eora_a_in_layer_bytes   = static_cast<size_t>(eora_shared_a_.rank) * eora_shared_a_.dim * sizeof(float);
            eora_a_down_layer_bytes = static_cast<size_t>(eora_shared_a_.rank) * eora_shared_a_.inter_dim * sizeof(float);
            const size_t total_in_b = align256(static_cast<size_t>(n_layers) * eora_a_in_layer_bytes);
            eora_a_down_base_off    = total_in_b;
            const size_t total_dn_b = any_inline_eora16 ? align256(static_cast<size_t>(n_layers) * eora_a_down_layer_bytes) : 0u;
            eora_shared_a_buf_ = rt_.alloc_buffer(total_in_b + total_dn_b, /*host_cached=*/false, /*device_only=*/false);
            if (!eora_shared_a_buf_.valid() || !eora_shared_a_buf_.host_ptr) {
                if (err) *err = "Failed to allocate GPU buffer for EoRA-Eig Shared-A factors";
                return false;
            }
            auto* dst_a = static_cast<uint8_t*>(eora_shared_a_buf_.host_ptr);
            std::memset(dst_a, 0, total_in_b + total_dn_b);
            std::memcpy(dst_a, eora_shared_a_.a_in.data(), eora_shared_a_.a_in.size() * sizeof(float));
            if (any_inline_eora16 && total_dn_b > 0u) {
                std::memcpy(dst_a + eora_a_down_base_off, eora_shared_a_.a_down.data(), eora_shared_a_.a_down.size() * sizeof(float));
            }
        }

        uint32_t total_cold_registered = 0u;
        uint32_t fq_absorbed_layers = 0u;
        uint32_t eora16_layers = 0u;
        uint32_t htq3_down_layers = 0u;
        uint32_t milo_q4_layers = 0u;
        uint32_t sample_m = 0u, sample_n = 0u;
        for (const auto& plan : strixe2_plans) {
            uint32_t reg_cnt = 0u;
            bool fq_abs = false;
            if (!expert_mgr_.register_strixe2_cold_layer(plan.path,
                                                         static_cast<uint32_t>(plan.layer_idx),
                                                         &reg_cnt, &fq_abs, err)) {
                return false;
            }
            auto& lw = weights_.layers[static_cast<size_t>(plan.layer_idx)];
            lw.strixe2_cold_count         = reg_cnt;
            lw.strixe2_expert_stride      = plan.stride_bytes;
            lw.strixe2_flatquant_absorbed = fq_abs;
            lw.strixe2_inline_eora16      = plan.inline_eora16;
            lw.strixe2_htq3_down          = plan.htq3_down;
            lw.strixe2_milo_q4_eora16_gu  = plan.milo_q4_eora16_gu;
            if (plan.htq3_down) ++htq3_down_layers;
            if (plan.milo_q4_eora16_gu) ++milo_q4_layers;
            if ((plan.inline_eora16 || plan.milo_q4_eora16_gu) && eora_shared_a_buf_.valid()) {
                const size_t ul = static_cast<size_t>(plan.layer_idx);
                lw.eora_a_in_bda   = eora_shared_a_buf_.bda + ul * eora_a_in_layer_bytes;
                lw.eora_a_down_bda = (plan.inline_eora16 && !plan.htq3_down)
                    ? (eora_shared_a_buf_.bda + eora_a_down_base_off + ul * eora_a_down_layer_bytes)
                    : 0ul;
                ++eora16_layers;
            }
            if (fq_abs) {
                const uint32_t ul = static_cast<uint32_t>(plan.layer_idx);
                const FlatQuantLayerFactors* lf = flatquant_factors_.for_layer(ul);
                if (!lf || !lf->valid() || !flatquant_factors_buf_.valid()) {
                    if (err) *err = "Internal error: missing uploaded FlatQuant factors for absorbed layer";
                    return false;
                }
                lw.flatquant_kron_m = lf->kron_m;
                lw.flatquant_kron_n = lf->kron_n;
                if (layer_pl_off[ul] != SIZE_MAX) {
                    lw.flatquant_pl_bda = flatquant_factors_buf_.bda + layer_pl_off[ul];
                    lw.flatquant_pr_bda = flatquant_factors_buf_.bda + layer_pr_off[ul];
                } else {
                    lw.flatquant_pl_bda = flatquant_factors_buf_.bda + global_pl_off;
                    lw.flatquant_pr_bda = flatquant_factors_buf_.bda + global_pr_off;
                }
                sample_m = lf->kron_m;
                sample_n = lf->kron_n;
                ++fq_absorbed_layers;
            }
            total_cold_registered += reg_cnt;
        }

        const size_t B    = static_cast<size_t>(std::max(1, weights_.cfg.max_batch));
        const size_t D    = static_cast<size_t>(std::max(1, weights_.cfg.d_model));
        const size_t F    = static_cast<size_t>(std::max(1, weights_.cfg.moe_ffn));
        const size_t topk = static_cast<size_t>(std::max(1, weights_.cfg.top_k));
        scratch_.htq2_x_rot   = rt_.alloc_buffer(B * D * sizeof(float), /*host_cached=*/false, /*device_only=*/true);
        scratch_.htq2_mid     = rt_.alloc_buffer(B * topk * F * sizeof(float), /*host_cached=*/false, /*device_only=*/true);
        const size_t max_q8_elems = std::max(B * D, B * topk * F);
        const size_t q8_sc_off    = (max_q8_elems + 255u) & ~size_t(255u);
        const size_t q8_sc_bytes  = ((max_q8_elems / 64u) * sizeof(float) + 255u) & ~size_t(255u);
        scratch_.htq2_x_q8    = rt_.alloc_buffer(q8_sc_off + q8_sc_bytes, /*host_cached=*/false, /*device_only=*/true);
        scratch_.htq2_partial = rt_.alloc_buffer(B * topk * D * sizeof(float), /*host_cached=*/false, /*device_only=*/true);
        scratch_.htq2_groups  = rt_.alloc_buffer(B * topk * sizeof(StrixExpertGroup), /*host_cached=*/true, /*device_only=*/false);
        scratch_.htq2_eora_z  = rt_.alloc_buffer(B * topk * 16u * sizeof(float), /*host_cached=*/false, /*device_only=*/true);
        if (!scratch_.htq2_x_rot.valid() || !scratch_.htq2_mid.valid() || !scratch_.htq2_x_q8.valid() ||
            !scratch_.htq2_partial.valid() || !scratch_.htq2_groups.valid() ||
            !scratch_.htq2_groups.host_ptr || !scratch_.htq2_eora_z.valid()) {
            if (err) *err = "Failed to allocate Vulkan HTQ2/FlatQuant scratch buffers";
            return false;
        }

        has_strixe2_cold_    = true;
        strixe2_cold_layers_ = static_cast<uint32_t>(strixe2_plans.size());
        std::fprintf(stderr,
                     "[strix-strixe2] Mixed-bit cold-expert active: layers=%u/%d, cold_experts=%u, "
                     "htq3_down=%u, milo_q4_eora16=%u, inline_eora16=%u (shared_a=%.2f MiB), "
                     "flatquant_absorbed=%u (kron=%ux%u, factors_buf=%.1f KiB)\n",
                     strixe2_cold_layers_, n_layers, total_cold_registered,
                     htq3_down_layers, milo_q4_layers, eora16_layers,
                     static_cast<double>(eora_shared_a_buf_.size) / (1024.0 * 1024.0),
                     fq_absorbed_layers, sample_m, sample_n,
                     static_cast<double>(fq_buf_bytes) / 1024.0);
    }

    if (dynamic_slab_mode_) {
        const uint64_t total_exps = static_cast<uint64_t>(std::max(1, n_layers)) * static_cast<uint64_t>(std::max(1, n_exp));
        const double pct = 100.0 * static_cast<double>(expert_mgr_.tier0_capacity()) / static_cast<double>(total_exps);
        const char* rtype_name = (!cpu_moe_views_.empty() && cpu_moe_views_[0].router_gate_host != nullptr)
            ? ggml_type_name(cpu_moe_views_[0].router_gate_type) : "NONE";
        std::string cls_summary;
        const uint16_t n_cls = expert_mgr_.size_class_count();
        for (uint16_t ci = 0; ci < n_cls; ++ci) {
            const auto ci_info = expert_mgr_.size_class_info(ci);
            char cbuf[64];
            std::snprintf(cbuf, sizeof(cbuf), "%s%.2fMiB:%u",
                          (ci > 0 ? "," : ""),
                          static_cast<double>(ci_info.slot_size_bytes) / (1024.0 * 1024.0),
                          ci_info.capacity());
            cls_summary += cbuf;
        }
        std::fprintf(stderr,
                     "[strix-slab] Dynamic VRAM expert slab cache active: budget=%u MiB, classes=[%s], "
                     "capacity=%u/%llu experts (%.1f%%), admission=%u-hit, tau=%.0f, shallow_bias=%.2f, fate_prefetch=%s(router=%s), MADV_DONTNEED=ON\n",
                     emc.vram_expert_budget_mb,
                     cls_summary.c_str(),
                     expert_mgr_.tier0_capacity(),
                     static_cast<unsigned long long>(total_exps),
                     pct,
                     emc.admission_min_hits,
                     emc.lfu_decay_tau,
                     emc.shallow_retention_bias,
                     emc.enable_async_prefetch ? "ON" : "OFF",
                     rtype_name);

        // Zero-CPU-Sync GPU-Direct Dual-Precision mode (0 per-layer WDDM submit_and_wait!):
        // Enabled automatically when STRIXE2 cold layers cover all layers, FlatQuant is not absorbed,
        // and 100% of experts fit across Tier-0 VRAM + Tier-1 pinned host GPU-BDA slabs.
        gpu_direct_dual_prec_ = false;
        const bool disable_gpu_direct = (std::getenv("STRIX_NO_GPU_DIRECT_DP") != nullptr);
        const bool all_q456k = [&]() {
            for (int32_t il = 0; il < n_layers; ++il) {
                const auto& lw = weights_.layers[static_cast<size_t>(il)];
                auto ok_qt = [](GgmlType t) { return t == GgmlType::Q4_K || t == GgmlType::Q5_K || t == GgmlType::Q6_K; };
                if (!ok_qt(lw.ffn_gate_exps.type) || !ok_qt(lw.ffn_up_exps.type) || !ok_qt(lw.ffn_down_exps.type)) return false;
            }
            return true;
        }();
        const bool any_inline_eora16 = [&]() {
            for (int32_t il = 0; il < n_layers; ++il) {
                const auto& lw = weights_.layers[static_cast<size_t>(il)];
                if (lw.strixe2_inline_eora16 || lw.strixe2_milo_q4_eora16_gu) return true;
            }
            return false;
        }();
        if (!disable_gpu_direct && has_strixe2_cold_ && !any_flatquant_absorbed &&
            !weights_.cfg.strix_hadamard_moe_down && dump_moe_states_path_.empty() &&
            all_q456k && n_layers > 0 && n_exp > 0 &&
            vk_.supports_dual_prec_direct(weights_.cfg, weights_.layers, any_inline_eora16)) {
            std::vector<uint64_t> bda_table;
            uint32_t t0_cnt = 0u, t1_cnt = 0u;
            if (expert_mgr_.build_gpu_direct_bda_table(static_cast<uint32_t>(n_layers),
                                                       static_cast<uint32_t>(n_exp),
                                                       bda_table, &t0_cnt, &t1_cnt)) {
                const size_t tbytes = bda_table.size() * sizeof(uint64_t);
                expert_bda_table_buf_ = rt_.alloc_buffer(tbytes, /*host_cached=*/false, /*device_only=*/false);
                const size_t hbytes = bda_table.size() * sizeof(uint32_t);
                expert_hit_counts_buf_ = rt_.alloc_buffer(hbytes, /*host_cached=*/false, /*device_only=*/false);
                if (expert_hit_counts_buf_.valid() && expert_hit_counts_buf_.host_ptr) {
                    std::memset(expert_hit_counts_buf_.host_ptr, 0, hbytes);
                }
                if (expert_bda_table_buf_.valid() && expert_bda_table_buf_.host_ptr) {
                    std::memcpy(expert_bda_table_buf_.host_ptr, bda_table.data(), tbytes);
                    for (int32_t il = 0; il < n_layers; ++il) {
                        auto& lw = weights_.layers[static_cast<size_t>(il)];
                        const auto& view = cpu_moe_views_[static_cast<size_t>(il)];
                        lw.dual_prec_bda_table = expert_bda_table_buf_.bda +
                            static_cast<uint64_t>(il) * static_cast<uint64_t>(n_exp) * sizeof(uint64_t);
                        lw.dual_prec_hits_bda = (expert_hit_counts_buf_.valid() && expert_hit_counts_buf_.host_ptr)
                            ? (expert_hit_counts_buf_.bda +
                               static_cast<uint64_t>(il) * static_cast<uint64_t>(n_exp) * sizeof(uint32_t))
                            : 0ul;
                        lw.slab_up_off   = static_cast<uint32_t>(view.slab_up_off);
                        lw.slab_down_off = static_cast<uint32_t>(view.slab_down_off);
                    }
                    gpu_direct_dual_prec_ = true;
                    std::fprintf(stderr,
                                 "[strix-direct] Zero-CPU-Sync GPU-Direct Dual-Precision ACTIVE: "
                                 "table=%.1f KiB hits=%.1f KiB (Tier0-VRAM=%u, Tier1-PCIe-BDA=%u, 0 per-layer WDDM syncs, between-req hot-swap=ON!)\n",
                                 static_cast<double>(tbytes) / 1024.0,
                                 expert_hit_counts_buf_.valid() ? (static_cast<double>(hbytes) / 1024.0) : 0.0,
                                 t0_cnt, t1_cnt);
                }
            }
        }
    }
    return true;
}

SpeculativeTargetView Qwen4Runner::target_view(bool use_shortlist) const {
    if (nemochonk_) {
        return nemochonk_->target_view(use_shortlist);
    }
    SpeculativeTargetView view{};
    view.embed_bda             = 0;
    view.lm_head_bda           = weights_.output.bda;
    view.logits_bda            = scratch_.logits.bda;
    view.argmax_bda            = scratch_.argmax_out.bda;
    view.tok_embd_host_ptr     = weights_.tok_embd_host_ptr;
    view.tok_embd_type         = static_cast<int32_t>(weights_.tok_embd_type);
    view.lm_head_type          = static_cast<int32_t>(weights_.output.type);
    view.d_model               = weights_.cfg.d_model;
    view.vocab_size            = weights_.cfg.vocab_size;
    view.n_layers              = weights_.cfg.n_layers;
    view.shortlist_lm_head     = (use_shortlist && shortlist_.valid()) ? 1 : 0;
    view.shortlist_lm_head_ptr = (use_shortlist && shortlist_.valid())
        ? const_cast<ShortlistLmHead*>(&shortlist_)
        : nullptr;
    view.logits_bytes          = scratch_.logits.size;
    if (dflash2_.valid()) {
        int32_t slot_count = 0;
        for (int32_t il = 0; il < weights_.cfg.n_layers && slot_count < 8; ++il) {
            if (dflash2_.target_layer_slot(il) >= 0) {
                view.tap_layer_slots[slot_count++] = il;
            }
        }
    }
    return view;
}

bool Qwen4Runner::verify_draft_tree(const DraftTree& tree,
                                    int32_t start_pos,
                                    std::vector<int32_t>* out_node_argmax,
                                    bool compute_full_lmhead) {
    if (!initialized_ || !tree.is_valid()) return false;
    if (nemochonk_) {
        return nemochonk_->verify_draft_tree(tree, start_pos, out_node_argmax, compute_full_lmhead);
    }
    if (tree.num_nodes > weights_.cfg.max_verify_k) return false;
    int32_t node_pos[DraftTree::kMaxNodes]{};
    tree.fill_node_positions(start_pos, node_pos);
    if (!forward_verify_tree(tree.token_ids, tree.parent_idx, node_pos, tree.num_nodes,
                             start_pos, compute_full_lmhead)) {
        return false;
    }
    if (out_node_argmax) {
        out_node_argmax->resize(static_cast<size_t>(tree.num_nodes));
        if (scratch_.argmax_out.host_ptr) {
            const auto* am = static_cast<const uint32_t*>(scratch_.argmax_out.host_ptr);
            for (int32_t i = 0; i < tree.num_nodes; ++i) {
                (*out_node_argmax)[static_cast<size_t>(i)] = static_cast<int32_t>(am[i]);
            }
        }
    }
    return true;
}

bool Qwen4Runner::commit_draft_tree_path(const DraftTree& tree,
                                         const TreeVerifyPathResult& path,
                                         int32_t start_pos) {
    if (!initialized_ || !tree.is_valid() || path.path_len <= 0 || path.path_len > tree.num_nodes) {
        return false;
    }
    if (nemochonk_) {
        return nemochonk_->commit_draft_tree_path(tree, path, start_pos);
    }
    return commit_verify_path(tree.token_ids, path.path_indices, path.path_len, start_pos);
}

void Qwen4Runner::rollback_to_pos(int32_t new_pos) {
    if (!initialized_) return;
    if (nemochonk_) {
        nemochonk_->rollback_to_pos(new_pos);
        cur_pos_ = nemochonk_->current_pos();
        mtp_kv_pos_ = nemochonk_->mtp_kv_pos();
        active_kv_tokens_ = nemochonk_->active_kv_tokens();
        return;
    }
    const int32_t clamped = std::clamp<int32_t>(new_pos, 0, cur_pos_);
    cur_pos_    = clamped;
    mtp_kv_pos_ = std::min(mtp_kv_pos_, clamped);
    if (static_cast<int32_t>(active_kv_tokens_.size()) > clamped) {
        active_kv_tokens_.resize(static_cast<size_t>(clamped));
    }
    if (active_drafter_) {
        active_drafter_->rollback_state(static_cast<uint32_t>(clamped));
    }
    if (dflash2_.valid() && active_drafter_ != &dflash2_) {
        dflash2_.rollback_state(static_cast<uint32_t>(clamped));
    }
    lookup_drafter_.rollback_state(static_cast<uint32_t>(clamped));
}

} // namespace strix
