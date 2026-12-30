#include "strix/dflash2.h"
#include "strix/grammar.h"

#if STRIX_HAS_VULKAN
#include "engine_internal.h"
#include "strix/avx512_kernels.h"
#include "strix/qwen4_model.h"
#endif

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <queue>
#include <thread>

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
#include <immintrin.h>
#endif

namespace strix {

namespace {

inline float bf16_to_f32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

inline uint16_t f32_to_fp16_portable(float x) {
    uint32_t bits;
    std::memcpy(&bits, &x, sizeof(bits));
    const uint32_t sign = (bits >> 16) & 0x8000u;
    const uint32_t abs_bits = bits & 0x7FFFFFFFu;

    if (abs_bits > 0x7F800000u) {
        // NaN -> quiet NaN
        return static_cast<uint16_t>(sign | 0x7E00u | ((abs_bits >> 13) & 0x01FFu) | 1u);
    }
    if (abs_bits >= 0x47800000u) {
        // Overflow / Inf -> +/-Inf
        return static_cast<uint16_t>(sign | 0x7C00u);
    }
    if (abs_bits < 0x38800000u) {
        // Subnormal or underflow to zero
        if (abs_bits < 0x33000000u) {
            return static_cast<uint16_t>(sign);
        }
        const uint32_t exp = (abs_bits >> 23) & 0xFFu;
        const uint32_t mant = (abs_bits & 0x7FFFFFu) | 0x800000u;
        const uint32_t shift = 126u - exp; // in [14..24]
        const uint32_t half_mant = mant >> shift;
        const uint32_t rem = mant & ((1u << shift) - 1u);
        const uint32_t half_way = 1u << (shift - 1u);
        uint32_t rounded = half_mant;
        if (rem > half_way || (rem == half_way && (half_mant & 1u) != 0u)) {
            ++rounded;
        }
        return static_cast<uint16_t>(sign | rounded);
    }

    const uint32_t exp = ((abs_bits >> 23) - 112u) << 10;
    const uint32_t mant = (abs_bits & 0x7FFFFFu) >> 13;
    const uint32_t rem = abs_bits & 0x1FFFu;
    uint32_t result = sign | exp | mant;
    if (rem > 0x1000u || (rem == 0x1000u && (mant & 1u) != 0u)) {
        ++result;
    }
    return static_cast<uint16_t>(result);
}

inline float fp16_to_f32_portable(uint16_t h) {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp  = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x03FFu;
    uint32_t out = 0;
    if (exp == 0u) {
        if (mant == 0u) {
            out = sign;
        } else {
            uint32_t m = mant;
            uint32_t e = 127u - 14u;
            while ((m & 0x0400u) == 0u) {
                m <<= 1;
                --e;
            }
            m &= 0x03FFu;
            out = sign | (e << 23) | (m << 13);
        }
    } else if (exp == 31u) {
        out = sign | 0x7F800000u | (mant << 13);
    } else {
        out = sign | ((exp + (127u - 15u)) << 23) | (mant << 13);
    }
    float f;
    std::memcpy(&f, &out, sizeof(f));
    return f;
}

inline uint16_t f32_to_fp16(float x) {
#if defined(__F16C__) || (defined(_MSC_VER) && defined(__AVX2__))
    // Hardware F16C instruction: exact IEEE-754 FP16 with full subnormal support & RNE!
    return static_cast<uint16_t>(
        _mm_cvtsi128_si32(_mm_cvtps_ph(_mm_set_ss(x), _MM_FROUND_TO_NEAREST_INT)));
#else
    return f32_to_fp16_portable(x);
#endif
}

inline float fp16_to_f32(uint16_t h) {
#if defined(__F16C__) || (defined(_MSC_VER) && defined(__AVX2__))
    return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(static_cast<int>(h))));
#else
    return fp16_to_f32_portable(h);
#endif
}

#if STRIX_HAS_VULKAN

// Quantize a [rows, cols] BF16 matrix into canonical GGML Q4_K (144 bytes per 256 elements).
void quantize_bf16_to_q4_k(const uint16_t* src, uint8_t* dst, uint32_t rows, uint32_t cols) {
    const uint32_t nb = cols / 256u;
    const size_t row_bytes = static_cast<size_t>(nb) * 144u;
    const uint32_t n_threads = std::min<uint32_t>(16u, std::max<uint32_t>(1u, std::thread::hardware_concurrency()));
    auto worker = [&](uint32_t r0, uint32_t r1) {
        float x[256];
        for (uint32_t r = r0; r < r1; ++r) {
            const uint16_t* srow = src + static_cast<size_t>(r) * cols;
            uint8_t* drow = dst + static_cast<size_t>(r) * row_bytes;
            for (uint32_t b = 0; b < nb; ++b) {
                const uint16_t* sb_src = srow + b * 256u;
                for (int i = 0; i < 256; ++i) x[i] = bf16_to_f32(sb_src[i]);
                uint8_t* out = drow + static_cast<size_t>(b) * 144u;

                float scales[8], mins[8];
                float max_scale = 0.0f, max_min = 0.0f;
                for (int sb = 0; sb < 8; ++sb) {
                    float mn = 0.0f, mx = 0.0f;
                    for (int i = 0; i < 32; ++i) {
                        float v = x[sb * 32 + i];
                        if (v < mn) mn = v;
                        if (v > mx) mx = v;
                    }
                    mins[sb]   = -mn;
                    scales[sb] = (mx - mn) / 15.0f;
                    if (scales[sb] > max_scale) max_scale = scales[sb];
                    if (mins[sb] > max_min)     max_min   = mins[sb];
                }
                const uint16_t d_h    = f32_to_fp16(max_scale > 0.0f ? max_scale / 63.0f : 0.0f);
                const uint16_t dmin_h = f32_to_fp16(max_min > 0.0f ? max_min / 63.0f : 0.0f);
                const float df        = fp16_to_f32(d_h);
                const float dmf       = fp16_to_f32(dmin_h);
                std::memcpy(out + 0, &d_h, 2);
                std::memcpy(out + 2, &dmin_h, 2);

                uint8_t sc_q[8], mn_q[8];
                for (int sb = 0; sb < 8; ++sb) {
                    int sq = df > 0.0f ? static_cast<int>(std::lrintf(scales[sb] / df)) : 0;
                    int mq = dmf > 0.0f ? static_cast<int>(std::lrintf(mins[sb] / dmf)) : 0;
                    sc_q[sb] = static_cast<uint8_t>(std::clamp(sq, 0, 63));
                    mn_q[sb] = static_cast<uint8_t>(std::clamp(mq, 0, 63));
                }
                uint8_t* sc_bytes = out + 4;
                for (int j = 0; j < 4; ++j) {
                    sc_bytes[j]     = static_cast<uint8_t>((sc_q[j] & 0x3Fu) | ((sc_q[j + 4] >> 4) << 6));
                    sc_bytes[j + 4] = static_cast<uint8_t>((mn_q[j] & 0x3Fu) | ((mn_q[j + 4] >> 4) << 6));
                    sc_bytes[j + 8] = static_cast<uint8_t>((sc_q[j + 4] & 0x0Fu) | ((mn_q[j + 4] & 0x0Fu) << 4));
                }
                uint8_t* qs = out + 16;
                for (int k = 0; k < 4; ++k) {
                    const float esc0 = df * static_cast<float>(sc_q[2 * k]);
                    const float emn0 = dmf * static_cast<float>(mn_q[2 * k]);
                    const float esc1 = df * static_cast<float>(sc_q[2 * k + 1]);
                    const float emn1 = dmf * static_cast<float>(mn_q[2 * k + 1]);
                    for (int i = 0; i < 32; ++i) {
                        int q0 = esc0 > 0.0f ? static_cast<int>(std::lrintf((x[(2 * k) * 32 + i] + emn0) / esc0)) : 0;
                        int q1 = esc1 > 0.0f ? static_cast<int>(std::lrintf((x[(2 * k + 1) * 32 + i] + emn1) / esc1)) : 0;
                        q0 = std::clamp(q0, 0, 15);
                        q1 = std::clamp(q1, 0, 15);
                        qs[k * 32 + i] = static_cast<uint8_t>(q0 | (q1 << 4));
                    }
                }
            }
        }
    };
    if (rows < 128u || n_threads <= 1u) { worker(0, rows); return; }
    std::vector<std::thread> ts;
    uint32_t chunk = (rows + n_threads - 1u) / n_threads;
    for (uint32_t t = 0; t < n_threads; ++t) {
        uint32_t r0 = t * chunk;
        uint32_t r1 = std::min(rows, r0 + chunk);
        if (r0 < r1) ts.emplace_back(worker, r0, r1);
    }
    for (auto& th : ts) th.join();
}

// Quantize a [rows, cols] BF16 matrix into GGML Q8_0 (34 bytes per 32 elements: fp16 d + 32 x int8).
void quantize_bf16_to_q8_0(const uint16_t* src, uint8_t* dst, uint32_t rows, uint32_t cols) {
    const uint32_t nb = cols / 32u;
    const size_t row_bytes = static_cast<size_t>(nb) * 34u;
    const uint32_t n_threads = std::min<uint32_t>(16u, std::max<uint32_t>(1u, std::thread::hardware_concurrency()));
    auto worker = [&](uint32_t r0, uint32_t r1) {
        for (uint32_t r = r0; r < r1; ++r) {
            const uint16_t* srow = src + static_cast<size_t>(r) * cols;
            uint8_t* drow = dst + static_cast<size_t>(r) * row_bytes;
            for (uint32_t b = 0; b < nb; ++b) {
                const uint16_t* sb = srow + b * 32u;
                float vals[32];
                float amax = 0.0f;
                for (int i = 0; i < 32; ++i) {
                    float v = bf16_to_f32(sb[i]);
                    vals[i] = v;
                    float av = std::fabs(v);
                    if (av > amax) amax = av;
                }
                const float d = amax / 127.0f;
                const float inv_d = (d > 0.0f) ? (1.0f / d) : 0.0f;
                uint8_t* db = drow + static_cast<size_t>(b) * 34u;
                const uint16_t d16 = f32_to_fp16(d);
                std::memcpy(db, &d16, 2);
                int8_t* qs = reinterpret_cast<int8_t*>(db + 2);
                for (int i = 0; i < 32; ++i) {
                    int q = static_cast<int>(std::lrintf(vals[i] * inv_d));
                    if (q > 127) q = 127;
                    if (q < -127) q = -127;
                    qs[i] = static_cast<int8_t>(q);
                }
            }
        }
    };
    if (rows < 128u || n_threads <= 1u) {
        worker(0, rows);
        return;
    }
    std::vector<std::thread> ts;
    uint32_t chunk = (rows + n_threads - 1u) / n_threads;
    for (uint32_t t = 0; t < n_threads; ++t) {
        uint32_t r0 = t * chunk;
        uint32_t r1 = std::min(rows, r0 + chunk);
        if (r0 < r1) ts.emplace_back(worker, r0, r1);
    }
    for (auto& th : ts) th.join();
}

inline bool is_ggml_quant_type(GgmlType t) {
    return t == GgmlType::Q4_K || t == GgmlType::Q5_K || t == GgmlType::Q6_K ||
           t == GgmlType::Q8_0 || t == GgmlType::Q3_K;
}

template <typename WRef>
inline TensorRef to_tensor_ref(const WRef& w) {
    TensorRef tr{};
    tr.bda      = w.bda;
    tr.host_ptr = w.host_ptr;
    tr.type     = w.type;
    tr.ne[0]    = w.ne[0];
    tr.ne[1]    = w.ne[1];
    tr.ne[2]    = w.ne[2];
    tr.ne[3]    = w.ne[3];
    tr.bytes    = w.bytes;
    return tr;
}

template <typename WRef>
inline bool dflash_can_wmma(const VkRuntime* rt, const WRef& w, uint32_t batch) {
    if (!rt || !rt->caps().has_coop_matrix_f16) return false;
    const uint32_t K = w.in_dim();
    const uint32_t N = w.out_dim();
    if (w.type == GgmlType::BF16 || w.type == GgmlType::F32) {
        return batch >= 16u && (K & 31u) == 0u;
    }
    if (!is_ggml_quant_type(w.type)) return false;
    const bool k_ok = (w.type == GgmlType::Q8_0) ? ((K & 31u) == 0u) : ((K & 255u) == 0u);
    const bool small_b = (batch >= 6u) && (N >= 1024u) && (w.type != GgmlType::Q6_K);
    return k_ok && (batch >= 16u || small_b);
}

template <typename WRef>
inline bool dflash_supports_dp4a(const WRef& w, uint32_t batch) {
    if (!is_ggml_quant_type(w.type)) return false;
    const uint32_t K = w.in_dim();
    if ((K & 31u) != 0u) return false;
    if (w.type == GgmlType::Q8_0) {
        return (batch > 1u && K >= 256u) || (K == 256u);
    }
    return true;
}

inline float dot_f32_simd(const float* a, const float* b, uint32_t n) {
#if defined(__AVX512F__)
    __m512 acc0 = _mm512_setzero_ps();
    __m512 acc1 = _mm512_setzero_ps();
    uint32_t i = 0;
    for (; i + 32u <= n; i += 32u) {
        acc0 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i),       _mm512_loadu_ps(b + i),       acc0);
        acc1 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i + 16u), _mm512_loadu_ps(b + i + 16u), acc1);
    }
    acc0 = _mm512_add_ps(acc0, acc1);
    for (; i + 16u <= n; i += 16u) {
        acc0 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i), _mm512_loadu_ps(b + i), acc0);
    }
    float sum = _mm512_reduce_add_ps(acc0);
    for (; i < n; ++i) sum += a[i] * b[i];
    return sum;
#elif defined(__AVX2__)
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    uint32_t i = 0;
    for (; i + 16u <= n; i += 16u) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i),      _mm256_loadu_ps(b + i),      acc0);
        acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8u), _mm256_loadu_ps(b + i + 8u), acc1);
    }
    acc0 = _mm256_add_ps(acc0, acc1);
    for (; i + 8u <= n; i += 8u) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc0);
    }
    __m128 lo = _mm256_castps256_ps128(acc0);
    __m128 hi = _mm256_extractf128_ps(acc0, 1);
    __m128 s4 = _mm_add_ps(lo, hi);
    s4 = _mm_hadd_ps(s4, s4);
    s4 = _mm_hadd_ps(s4, s4);
    float sum = _mm_cvtss_f32(s4);
    for (; i < n; ++i) sum += a[i] * b[i];
    return sum;
#else
    float sum = 0.0f;
    for (uint32_t i = 0; i < n; ++i) sum += a[i] * b[i];
    return sum;
#endif
}

inline float dot_f32_bf16_simd(const float* a, const uint16_t* b, int32_t n) {
#if defined(__AVX2__)
    __m256 acc = _mm256_setzero_ps();
    int32_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m128i b16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(b + i));
        __m256i b32 = _mm256_slli_epi32(_mm256_cvtepu16_epi32(b16), 16);
        acc = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_castsi256_ps(b32), acc);
    }
    __m128 lo = _mm256_castps256_ps128(acc);
    __m128 hi = _mm256_extractf128_ps(acc, 1);
    __m128 s4 = _mm_add_ps(lo, hi);
    s4 = _mm_hadd_ps(s4, s4);
    s4 = _mm_hadd_ps(s4, s4);
    float sum = _mm_cvtss_f32(s4);
    for (; i < n; ++i) sum += a[i] * bf16_to_f32(b[i]);
    return sum;
#else
    float sum = 0.0f;
    for (int32_t i = 0; i < n; ++i) sum += a[i] * bf16_to_f32(b[i]);
    return sum;
#endif
}

struct PcQ6KToQ2K {
    uint64_t src_addr;
    uint64_t dst_addr;
    uint32_t K;
    uint32_t N;
};
static_assert(sizeof(PcQ6KToQ2K) == 24, "PcQ6KToQ2K must match GLSL std430 PC");

struct PcGemvQ2K {
    uint64_t w_addr;
    uint64_t x_addr;
    uint64_t xds_addr;
    uint64_t y_addr;
    uint32_t K;
    uint32_t N;
    uint32_t B;
    uint32_t flags;
};
static_assert(sizeof(PcGemvQ2K) == 48, "PcGemvQ2K must match GLSL std430 PC");

struct PcTopkRadix {
    uint64_t logits_addr;
    uint64_t scratch_vals_addr;
    uint64_t scratch_ids_addr;
    uint64_t out_ids_addr;
    uint64_t out_vals_addr;
    uint64_t ctrl_addr;
    uint32_t V;
    uint32_t K;
    uint32_t n_chunks;
    uint32_t batch;
};
static_assert(sizeof(PcTopkRadix) == 64, "PcTopkRadix must match GLSL std430 PC");

int32_t parse_rescore_env() {
    const char* env = std::getenv("STRIX_DFLASH2_RESCORE");
    if (!env || env[0] == '\0') return 1; // auto
    std::string s;
    for (const char* p = env; *p; ++p) {
        s.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(*p))));
    }
    if (s == "0" || s == "off" || s == "false" || s == "no" || s == "16k" || s == "shortlist") return 0;
    if (s == "98k" || s == "98304") return 2;
    if (s == "248k" || s == "248320" || s == "full") return 3;
    return 1; // auto
}

#endif // STRIX_HAS_VULKAN

} // namespace

DFlash2Drafter::~DFlash2Drafter() {
    destroy();
}

void DFlash2Drafter::destroy() {
#if STRIX_HAS_VULKAN
    if (rt_) {
        if (rt_->device() != VK_NULL_HANDLE) {
            for (auto& row : draft_cb_cache_) {
                for (auto& s : row) {
                    if (s.cb != VK_NULL_HANDLE) {
                        rt_->free_command_buffer(s.cb);
                    }
                    s = {};
                }
            }
        } else {
            for (auto& row : draft_cb_cache_) {
                for (auto& s : row) s = {};
            }
        }
        rt_->destroy_pipeline(p_ops_);
        rt_->destroy_pipeline(p_attn_);
        rt_->destroy_pipeline(p_q6k_to_q2k_);
        for (auto& p : p_gemv_q2k_) rt_->destroy_pipeline(p);
        rt_->destroy_pipeline(p_topk_s1_);
        rt_->destroy_pipeline(p_topk_s2_);
        if (q2k_head_.valid()) {
            rt_->free_buffer(q2k_head_);
        }
    } else {
        for (auto& row : draft_cb_cache_) {
            for (auto& s : row) s = {};
        }
    }
    arena_.destroy();
#else
    for (auto& row : draft_cb_cache_) {
        for (auto& s : row) s = {};
    }
#endif
    archive_.close();
    layers_.clear();
    kv_k_.clear();
    kv_v_.clear();
    target_layers_.clear();
    ctrl_buf_             = {};
    q2k_head_             = {};
    topk_scratch_vals_    = {};
    topk_scratch_ids_     = {};
    coarse_ids_           = {};
    coarse_vals_          = {};
    rescore_logits_       = {};
    q2k_ready_            = false;
    q2k_src_bda_          = 0;
    q2k_src_rows_         = 0;
    q2k_src_cols_         = 0;
    rescore_248k_window_  = 0;
    last_draft_start_pos_ = -1;
    last_target_out_bda_  = 0;
    active_batch_         = 1;
    sel_hidden_bf16_ = nullptr;
    sel_prev_bf16_   = nullptr;
    sel_next_bf16_   = nullptr;
    mask_emb_src_    = nullptr;
    mask_emb_f32_.clear();
    gate_cache_.clear();
    cond_cache_.clear();
    loaded_ = false;
}

void DFlash2Drafter::reset() {
    rescore_248k_window_  = 0;
    last_draft_start_pos_ = -1;
    last_target_out_bda_  = 0;
    active_batch_         = 1;
#if STRIX_HAS_VULKAN
    if (loaded_ && rt_ && rt_->device() != VK_NULL_HANDLE) {
        if (!kv_k_.empty()) rt_->zero_buffers(kv_k_.data(), kv_k_.size());
        if (!kv_v_.empty()) rt_->zero_buffers(kv_v_.data(), kv_v_.size());
    }
#endif
}

void DFlash2Drafter::record_tap(void* cmd_buf, uint64_t hidden_bda, int32_t layer_idx, uint32_t batch) {
    if (!loaded_ || !cmd_buf || hidden_bda == 0) return;
    const int32_t tap_slot = target_layer_slot(layer_idx);
    if (tap_slot < 0) return;
    active_batch_ = std::max<uint32_t>(1u, batch);
    cmd_record_tap(static_cast<VkCommandBuffer>(cmd_buf), hidden_bda, tap_slot, batch);
}

void DFlash2Drafter::inject_context(void* cmd_buf, uint32_t start_pos, uint32_t n_tokens) {
    if (!loaded_ || !cmd_buf || n_tokens == 0) return;
    cmd_inject_context(static_cast<VkCommandBuffer>(cmd_buf), start_pos, n_tokens);
}

bool DFlash2Drafter::draft_tree(void* cmd_buf,
                                const SpeculativeTargetView& view,
                                int32_t anchor_tok,
                                int32_t start_pos,
                                int32_t max_nodes,
                                DraftTree* out_tree) {
    if (!out_tree) return false;
    const int32_t target_nodes = std::clamp<int32_t>(max_nodes, 1, DraftTree::kMaxNodes);
    if (target_nodes == 1) {
        out_tree->num_nodes          = 1;
        out_tree->token_ids[0]       = anchor_tok;
        out_tree->parent_idx[0]      = -1;
        out_tree->draft_probs[0]     = 1.0f;
        out_tree->has_grammar_states = (grammar_ != nullptr && grammar_state_ != GrammarConstraint::kInvalidState);
        if (out_tree->has_grammar_states) {
            out_tree->grammar_states[0] = grammar_state_;
        }
        return out_tree->rebuild_masks();
    }
    if (!loaded_) return false;
    const int32_t n_draft_req = std::min<int32_t>(block_size_ - 1, target_nodes - 1);
    const bool use_full = (view.shortlist_lm_head == 0 && view.shortlist_lm_head_ptr == nullptr && rescore_mode_ == 0);
    return draft_block_core(static_cast<VkCommandBuffer>(cmd_buf),
                            view,
                            anchor_tok,
                            start_pos,
                            n_draft_req,
                            use_full,
                            /*out_draft=*/nullptr,
                            out_tree,
                            target_nodes);
}

void DFlash2Drafter::commit_accepted(void* cmd_buf, int32_t accepted_len, const int32_t* path_indices) {
    if (!loaded_ || accepted_len <= 0) return;
    bool contiguous = true;
    if (path_indices) {
        for (int32_t i = 0; i < accepted_len; ++i) {
            if (path_indices[i] != i) {
                contiguous = false;
                break;
            }
        }
    }
    if (cmd_buf && last_draft_start_pos_ >= 0) {
        auto* vk_cb = static_cast<VkCommandBuffer>(cmd_buf);
        if (!contiguous && path_indices) {
            cmd_compact_taps(vk_cb, accepted_len, path_indices);
        }
        cmd_inject_context(vk_cb,
                           static_cast<uint32_t>(last_draft_start_pos_),
                           static_cast<uint32_t>(accepted_len));
    }
    if (last_draft_start_pos_ >= 0) {
        last_draft_start_pos_ += accepted_len;
    }
    if (has_last_tree_ && last_tree_.has_grammar_states && path_indices && accepted_len > 0) {
        const int32_t last_node = path_indices[accepted_len - 1];
        if (last_node >= 0 && last_node < last_tree_.num_nodes) {
            grammar_state_ = last_tree_.grammar_states[last_node];
        }
    }
    has_last_tree_ = false;
}

void DFlash2Drafter::configure_caddtree(bool enabled, int32_t max_nodes, float alpha) noexcept {
    caddtree_enabled_   = enabled;
    caddtree_max_nodes_ = std::clamp<int32_t>(max_nodes, 2, DraftTree::kMaxNodes);
    caddtree_alpha_     = std::clamp<float>(alpha, 0.25f, 4.0f);
    const char* env_en = std::getenv("STRIX_CADDTREE");
    if (env_en && env_en[0] != '\0') {
        if (env_en[0] == '0' || env_en[0] == 'f' || env_en[0] == 'F' || env_en[0] == 'n' || env_en[0] == 'N') {
            caddtree_enabled_ = false;
        } else if (env_en[0] == '1' || env_en[0] == 't' || env_en[0] == 'T' || env_en[0] == 'y' || env_en[0] == 'Y') {
            caddtree_enabled_ = true;
        }
    }
    const char* env_a = std::getenv("STRIX_CADDTREE_ALPHA");
    if (env_a && env_a[0] != '\0') {
        const float parsed = std::strtof(env_a, nullptr);
        if (std::isfinite(parsed) && parsed >= 0.25f && parsed <= 4.0f) {
            caddtree_alpha_ = parsed;
        }
    }
    const char* env_m = std::getenv("STRIX_CADDTREE_MAX_NODES");
    if (env_m && env_m[0] != '\0') {
        const int parsed = std::atoi(env_m);
        if (parsed >= 2 && parsed <= DraftTree::kMaxNodes) {
            caddtree_max_nodes_ = parsed;
        }
    }
}

void DFlash2Drafter::observe_single_ms(double single_ms) noexcept {
    if (!std::isfinite(single_ms) || single_ms < 0.5 || single_ms > 5000.0) return;
    if (!ewma_single_init_) {
        ewma_single_ms_   = single_ms;
        ewma_single_init_ = true;
    } else {
        ewma_single_ms_ = 0.80 * ewma_single_ms_ + 0.20 * single_ms;
    }
}

void DFlash2Drafter::observe_verify_ms(int32_t n_nodes, double verify_plus_commit_ms) noexcept {
    if (n_nodes < 2 || n_nodes > DraftTree::kMaxNodes) return;
    if (!std::isfinite(verify_plus_commit_ms) || verify_plus_commit_ms < 0.5 || verify_plus_commit_ms > 5000.0) return;
    const size_t idx = static_cast<size_t>(n_nodes);
    if (ewma_verify_cnt_[idx] == 0u) {
        ewma_verify_ms_[idx] = verify_plus_commit_ms;
    } else {
        const double w = (ewma_verify_cnt_[idx] < 8u) ? 0.30 : 0.15;
        ewma_verify_ms_[idx] = (1.0 - w) * ewma_verify_ms_[idx] + w * verify_plus_commit_ms;
    }
    ++ewma_verify_cnt_[idx];
    // Anchor single_ms_ewma_ gently from verify(N) prior until a real B=1 step is observed
    if (!ewma_single_init_) {
        static constexpr double kPriorRatio[17] = {
            0.0, 1.00, 1.60, 1.85, 1.92, 2.28, 2.58, 2.85, 3.10,
            3.45, 3.85, 4.25, 4.65, 4.95, 5.25, 5.55, 5.85
        };
        ewma_single_ms_ = std::max(2.0, verify_plus_commit_ms / kPriorRatio[idx]);
    }
}

double DFlash2Drafter::estimate_round_cost_ms(int32_t n_nodes) const noexcept {
    static constexpr double kPriorRatio[17] = {
        0.0, 1.00, 1.60, 1.85, 1.92, 2.28, 2.58, 2.85, 3.10,
        3.45, 3.85, 4.25, 4.65, 4.95, 5.25, 5.55, 5.85
    };
    const int32_t n = std::clamp<int32_t>(n_nodes, 1, DraftTree::kMaxNodes);
    const double t_draft = std::max(0.5, ewma_draft_ms_);
    if (n == 1) {
        return t_draft + std::max(2.0, ewma_single_ms_);
    }
    const size_t idx = static_cast<size_t>(n);
    if (ewma_verify_cnt_[idx] > 0u && ewma_verify_ms_[idx] > 0.5) {
        return t_draft + ewma_verify_ms_[idx];
    }
    // Smoothly interpolate from nearest observed verify_ms[lo..hi] or fall back to hardware-scaled prior
    int32_t lo = n - 1, hi = n + 1;
    while (lo >= 2 && ewma_verify_cnt_[static_cast<size_t>(lo)] == 0u) --lo;
    while (hi <= DraftTree::kMaxNodes && ewma_verify_cnt_[static_cast<size_t>(hi)] == 0u) ++hi;
    if (lo >= 2 && hi <= DraftTree::kMaxNodes) {
        const double frac = static_cast<double>(n - lo) / static_cast<double>(hi - lo);
        const double v = ewma_verify_ms_[static_cast<size_t>(lo)] +
                         frac * (ewma_verify_ms_[static_cast<size_t>(hi)] - ewma_verify_ms_[static_cast<size_t>(lo)]);
        return t_draft + v;
    }
    return t_draft + std::max(2.0, ewma_single_ms_) * kPriorRatio[idx];
}

void DFlash2Drafter::rollback_state(uint32_t new_pos) {
    last_draft_start_pos_ = static_cast<int32_t>(new_pos) - 1;
    rescore_248k_window_  = 0;
}

DFlash2Drafter::WeightRef DFlash2Drafter::upload_weight(const std::string& name, int32_t target_quant, std::string* err) {
#if !STRIX_HAS_VULKAN
    (void)name;
    (void)target_quant;
    if (err) *err = "Vulkan backend disabled (STRIX_HAS_VULKAN=0)";
    return {};
#else
    const GgufTensorInfo* ti = archive_.find_tensor(name);
    if (!ti) {
        if (err) *err = "DFlash2 missing tensor: " + name;
        return {};
    }
    WeightRef ref{};
    for (int d = 0; d < 4; ++d) ref.ne[d] = static_cast<uint32_t>(ti->ne[d]);

    const int32_t eff_q = std::min(target_quant, quant_mode_);
    if (eff_q == 2 && ti->type == GgmlType::BF16 && (ti->ne[0] % 256 == 0)) {
        const uint32_t cols = static_cast<uint32_t>(ti->ne[0]);
        const uint32_t rows = static_cast<uint32_t>(ti->ne[1]);
        const size_t q4_bytes = static_cast<size_t>(rows) * (cols / 256u) * 144u;
        VkBufferRef buf{};
        if (arena_.is_device_only()) {
            std::vector<uint8_t> tmp(q4_bytes);
            quantize_bf16_to_q4_k(reinterpret_cast<const uint16_t*>(ti->host_ptr),
                                  tmp.data(), rows, cols);
            buf = arena_.alloc_copy(tmp.data(), q4_bytes, 256);
        } else {
            buf = arena_.alloc(q4_bytes, 256);
            if (buf.valid()) {
                quantize_bf16_to_q4_k(reinterpret_cast<const uint16_t*>(ti->host_ptr),
                                      static_cast<uint8_t*>(buf.host_ptr), rows, cols);
            }
        }
        if (!buf.valid()) {
            if (err) *err = "DFlash2 GPU alloc failed for Q4_K tensor: " + name;
            return {};
        }
        ref.bda      = buf.bda;
        ref.host_ptr = buf.host_ptr;
        ref.type     = GgmlType::Q4_K;
        ref.bytes    = q4_bytes;
        return ref;
    }

    if (eff_q >= 1 && ti->type == GgmlType::BF16 && (ti->ne[0] % 32 == 0)) {
        const uint32_t cols = static_cast<uint32_t>(ti->ne[0]);
        const uint32_t rows = static_cast<uint32_t>(ti->ne[1]);
        const size_t q8_bytes = static_cast<size_t>(rows) * (cols / 32u) * 34u;
        VkBufferRef buf{};
        if (arena_.is_device_only()) {
            std::vector<uint8_t> tmp(q8_bytes);
            quantize_bf16_to_q8_0(reinterpret_cast<const uint16_t*>(ti->host_ptr),
                                  tmp.data(), rows, cols);
            buf = arena_.alloc_copy(tmp.data(), q8_bytes, 256);
        } else {
            buf = arena_.alloc(q8_bytes, 256);
            if (buf.valid()) {
                quantize_bf16_to_q8_0(reinterpret_cast<const uint16_t*>(ti->host_ptr),
                                      static_cast<uint8_t*>(buf.host_ptr), rows, cols);
            }
        }
        if (!buf.valid()) {
            if (err) *err = "DFlash2 GPU alloc failed for Q8_0 tensor: " + name;
            return {};
        }
        ref.bda      = buf.bda;
        ref.host_ptr = buf.host_ptr;
        ref.type     = GgmlType::Q8_0;
        ref.bytes    = q8_bytes;
        return ref;
    }

    VkBufferRef buf = arena_.alloc_copy(ti->host_ptr, ti->byte_size, 256);
    if (!buf.valid()) {
        if (err) *err = "DFlash2 GPU alloc failed for tensor: " + name;
        return {};
    }
    ref.bda      = buf.bda;
    ref.host_ptr = buf.host_ptr;
    ref.type     = ti->type;
    ref.bytes    = ti->byte_size;
    return ref;
#endif
}

bool DFlash2Drafter::init(VkRuntime* rt,
                          VkKernelDispatch* vk,
                          const std::string& gguf_path,
                          const std::string& shader_dir,
                          int32_t max_target_batch,
                          int32_t quant_mode,
                          std::string* err) {
#if !STRIX_HAS_VULKAN
    (void)rt;
    (void)vk;
    (void)gguf_path;
    (void)shader_dir;
    (void)max_target_batch;
    (void)quant_mode;
    destroy();
    if (err) *err = "DFlash2Drafter requires Vulkan backend (STRIX_HAS_VULKAN=0)";
    return false;
#else
    destroy();
    rt_               = rt;
    vk_               = vk;
    quant_mode_       = quant_mode;
    max_target_batch_ = std::max<int32_t>(8, max_target_batch);

    if (!rt_ || !vk_) {
        if (err) *err = "DFlash2Drafter::init null VkRuntime/VkKernelDispatch";
        return false;
    }
    if (!archive_.open(gguf_path, err)) return false;

    n_layers_       = static_cast<int32_t>(archive_.get_u32("dflash.block_count", 5));
    d_model_        = static_cast<int32_t>(archive_.get_u32("dflash.embedding_length", 2048));
    ffn_dim_        = static_cast<int32_t>(archive_.get_u32("dflash.feed_forward_length", 6144));
    n_heads_        = static_cast<int32_t>(archive_.get_u32("dflash.attention.head_count", 16));
    n_kv_heads_     = static_cast<int32_t>(archive_.get_u32("dflash.attention.head_count_kv", 2));
    head_dim_       = static_cast<int32_t>(archive_.get_u32("dflash.attention.key_length", 128));
    block_size_     = static_cast<int32_t>(archive_.get_u32("dflash.block_size", 8));
    mask_token_id_  = static_cast<int32_t>(archive_.get_u32("tokenizer.ggml.mask_token_id", 248077));
    conv_kernel_    = static_cast<int32_t>(archive_.get_u32("dflash.conv_kernel_size", 2));
    conv_group_     = static_cast<int32_t>(archive_.get_u32("dflash.conv_group_size", 16));
    selector_rank_  = static_cast<int32_t>(archive_.get_u32("dflash.selector_rank", 256));
    selector_top_k_ = static_cast<int32_t>(archive_.get_u32("dflash.selector_top_k", 16));
    sliding_window_ = static_cast<int32_t>(archive_.get_u32("dflash.attention.sliding_window", 2048));
    causal_         = archive_.get_bool("dflash.attention.causal", true) ? 1 : 0;
    rms_eps_        = archive_.get_f32("dflash.attention.layer_norm_rms_epsilon", 1e-6f);
    rope_theta_     = archive_.get_f32("dflash.rope.freq_base", 10000000.0f);

    target_layers_.clear();
    {
        auto tl_i32 = archive_.get_i32_arr("dflash.target_layers");
        if (!tl_i32.empty()) {
            target_layers_ = tl_i32;
        } else {
            auto tl_u32 = archive_.get_u32_arr("dflash.target_layers");
            for (uint32_t v : tl_u32) target_layers_.push_back(static_cast<int32_t>(v));
        }
        if (target_layers_.empty()) {
            target_layers_ = {20, 24, 28, 32, 36};
        }
    }

    const std::string sdir = shader_dir.empty() ? std::string(STRIX_DEFAULT_SHADER_DIR) : shader_dir;
    const uint32_t sg32 = rt_->caps().has_subgroup_size_ctrl ? 32u : 0u;
    p_ops_ = rt_->create_pipeline_from_file(sdir + "/dflash_ops.spv", sizeof(DFlashOpsPushConstants), sg32, {}, err);
    if (!p_ops_.valid()) return false;
    p_attn_ = rt_->create_pipeline_from_file(sdir + "/dflash_gqa_attn.spv", sizeof(DFlashAttnPushConstants), sg32, {}, err);
    if (!p_attn_.valid()) return false;

    rescore_mode_ = parse_rescore_env();
    if (rescore_mode_ != 0 && rt_->caps().has_dp4a) {
        std::string r_err;
        p_q6k_to_q2k_ = rt_->create_pipeline_from_file(sdir + "/q6k_to_q2k.spv", sizeof(PcQ6KToQ2K), sg32, {}, &r_err);
        const uint32_t max_b_buckets[4] = {1u, 3u, 5u, 8u};
        bool gemv_ok = p_q6k_to_q2k_.valid();
        for (int bi = 0; bi < 4 && gemv_ok; ++bi) {
            p_gemv_q2k_[bi] = rt_->create_pipeline_from_file(
                sdir + "/gemv_q2_k.spv", sizeof(PcGemvQ2K), sg32, {{0u, max_b_buckets[bi]}}, &r_err);
            if (!p_gemv_q2k_[bi].valid()) gemv_ok = false;
        }
        p_topk_s1_ = rt_->create_pipeline_from_file(sdir + "/dflash_topk_radix.spv", sizeof(PcTopkRadix), sg32, {{0u, 0u}}, &r_err);
        p_topk_s2_ = rt_->create_pipeline_from_file(sdir + "/dflash_topk_radix.spv", sizeof(PcTopkRadix), sg32, {{0u, 1u}}, &r_err);
        if (!gemv_ok || !p_topk_s1_.valid() || !p_topk_s2_.valid()) {
            std::fprintf(stderr, "[strix] DFlash2 Q2_K rescore shaders unavailable (%s); falling back to shortlist\n",
                         r_err.c_str());
            rt_->destroy_pipeline(p_q6k_to_q2k_);
            for (auto& p : p_gemv_q2k_) rt_->destroy_pipeline(p);
            rt_->destroy_pipeline(p_topk_s1_);
            rt_->destroy_pipeline(p_topk_s2_);
        }
    }

    arena_.init(rt_, 256ULL * 1024ULL * 1024ULL, /*host_cached=*/false, /*device_only=*/true);
    ctrl_buf_ = arena_.alloc_host_zeroed(sizeof(DFlashControlBlock), 256);
    if (!ctrl_buf_.valid() || !ctrl_buf_.host_ptr) {
        if (err) *err = "DFlash2 GPU alloc failed for DFlashControlBlock";
        return false;
    }

    fc_       = upload_weight("fc.weight", 1, err);
    enc_norm_ = upload_weight("enc.output_norm.weight", 0, err);
    out_norm_ = upload_weight("output_norm.weight", 0, err);
    if (!fc_.valid() || !enc_norm_.valid() || !out_norm_.valid()) return false;

    layers_.resize(n_layers_);
    for (int32_t i = 0; i < n_layers_; ++i) {
        const std::string p = "blk." + std::to_string(i) + ".";
        auto& lw = layers_[i];
        lw.attn_norm      = upload_weight(p + "attn_norm.weight", 0, err);
        lw.attn_conv_base = upload_weight(p + "attn_conv_base", 0, err);
        lw.attn_conv_proj = upload_weight(p + "attn_conv_proj.weight", 1, err);
        lw.attn_q         = upload_weight(p + "attn_q.weight", 2, err);
        lw.attn_k         = upload_weight(p + "attn_k.weight", 1, err);
        lw.attn_v         = upload_weight(p + "attn_v.weight", 1, err);
        lw.attn_output    = upload_weight(p + "attn_output.weight", 2, err);
        lw.attn_q_norm    = upload_weight(p + "attn_q_norm.weight", 0, err);
        lw.attn_k_norm    = upload_weight(p + "attn_k_norm.weight", 0, err);
        lw.ffn_norm       = upload_weight(p + "ffn_norm.weight", 0, err);
        lw.ffn_conv_base  = upload_weight(p + "ffn_conv_base", 0, err);
        lw.ffn_conv_proj  = upload_weight(p + "ffn_conv_proj.weight", 1, err);
        lw.ffn_gate       = upload_weight(p + "ffn_gate.weight", 2, err);
        lw.ffn_up         = upload_weight(p + "ffn_up.weight", 2, err);
        lw.ffn_down       = upload_weight(p + "ffn_down.weight", 2, err);
        if (!lw.attn_norm.valid() || !lw.attn_q.valid() || !lw.ffn_down.valid()) return false;
    }

    // Host mmap pointers for CPU candidate selector
    const GgufTensorInfo* ti_sh = archive_.find_tensor("selector_hidden.weight");
    const GgufTensorInfo* ti_sp = archive_.find_tensor("selector_predecessor.weight");
    const GgufTensorInfo* ti_sn = archive_.find_tensor("selector_successor.weight");
    if (!ti_sh || !ti_sp || !ti_sn) {
        if (err) *err = "DFlash2 missing selector tensors";
        return false;
    }
    sel_hidden_bf16_ = reinterpret_cast<const uint16_t*>(ti_sh->host_ptr);
    sel_prev_bf16_   = reinterpret_cast<const uint16_t*>(ti_sp->host_ptr);
    sel_next_bf16_   = reinterpret_cast<const uint16_t*>(ti_sn->host_ptr);
    sel_hidden_f32_.resize(static_cast<size_t>(selector_rank_) * static_cast<size_t>(d_model_));
    for (size_t i = 0; i < sel_hidden_f32_.size(); ++i) {
        sel_hidden_f32_[i] = bf16_to_f32(sel_hidden_bf16_[i]);
    }
    h_norm_cache_.resize(static_cast<size_t>(block_size_) * static_cast<size_t>(d_model_));
    gate_cache_.resize(static_cast<size_t>(std::max<int32_t>(1, block_size_ - 1)) * static_cast<size_t>(selector_rank_));
    cond_cache_.resize(static_cast<size_t>(selector_rank_));
    mask_emb_f32_.resize(static_cast<size_t>(d_model_));
    mask_emb_src_ = nullptr;
    vocab_size_      = static_cast<int32_t>(ti_sp->ne[1]);

    // Allocate GPU scratch & KV ring buffers
    const size_t n_taps = target_layers_.size();
    const size_t enc_dim = n_taps * static_cast<size_t>(d_model_);
    taps_      = arena_.alloc(static_cast<size_t>(max_target_batch_) * enc_dim * sizeof(float));
    inj_h_     = arena_.alloc(static_cast<size_t>(max_target_batch_) * d_model_ * sizeof(float));
    inj_k_     = arena_.alloc(static_cast<size_t>(max_target_batch_) * n_kv_heads_ * head_dim_ * sizeof(float));
    inj_v_     = arena_.alloc(static_cast<size_t>(max_target_batch_) * n_kv_heads_ * head_dim_ * sizeof(float));

    blk_h_     = arena_.alloc_host(static_cast<size_t>(block_size_) * d_model_ * sizeof(float));
    blk_norm_  = arena_.alloc_host(static_cast<size_t>(block_size_) * d_model_ * sizeof(float));
    blk_conv_  = arena_.alloc(static_cast<size_t>(block_size_) * d_model_ * sizeof(float));
    blk_dyn_   = arena_.alloc(static_cast<size_t>(block_size_) * 512u * sizeof(float));
    blk_q_     = arena_.alloc(static_cast<size_t>(block_size_) * n_heads_ * head_dim_ * sizeof(float));
    blk_k_     = arena_.alloc(static_cast<size_t>(block_size_) * n_kv_heads_ * head_dim_ * sizeof(float));
    blk_v_     = arena_.alloc(static_cast<size_t>(block_size_) * n_kv_heads_ * head_dim_ * sizeof(float));
    blk_attn_  = arena_.alloc(static_cast<size_t>(block_size_) * n_heads_ * head_dim_ * sizeof(float));
    blk_out_   = arena_.alloc(static_cast<size_t>(block_size_) * d_model_ * sizeof(float));
    blk_gate_  = arena_.alloc(static_cast<size_t>(block_size_) * ffn_dim_ * sizeof(float));
    blk_up_    = arena_.alloc(static_cast<size_t>(block_size_) * ffn_dim_ * sizeof(float));
    blk_act_   = arena_.alloc(static_cast<size_t>(block_size_) * ffn_dim_ * sizeof(float));
    blk_logits_= arena_.alloc(static_cast<size_t>(block_size_ - 1) * 16384u * sizeof(float));
    topk_ids_  = arena_.alloc_host(static_cast<size_t>(block_size_ - 1) * 32u * sizeof(uint32_t));
    topk_vals_ = arena_.alloc_host(static_cast<size_t>(block_size_ - 1) * 32u * sizeof(float));
    q8_q_      = arena_.alloc(static_cast<size_t>(max_target_batch_) * enc_dim);
    q8_ds_     = arena_.alloc(static_cast<size_t>(max_target_batch_) * (enc_dim / 32u) * 2u * sizeof(float));

    const size_t max_d = static_cast<size_t>(std::max<int32_t>(1, block_size_ - 1));
    topk_scratch_vals_ = arena_.alloc(max_d * 2048u * sizeof(float));
    topk_scratch_ids_  = arena_.alloc(max_d * 2048u * sizeof(uint32_t));
    coarse_ids_        = arena_.alloc_host(max_d * kRescoreK * sizeof(uint32_t));
    coarse_vals_       = arena_.alloc(max_d * kRescoreK * sizeof(float));
    rescore_logits_    = arena_.alloc(max_d * kRescoreK * sizeof(float));

    kv_k_.resize(n_layers_);
    kv_v_.resize(n_layers_);
    const size_t kv_layer_bytes = static_cast<size_t>(sliding_window_) * n_kv_heads_ * head_dim_ * sizeof(float);
    for (int32_t i = 0; i < n_layers_; ++i) {
        kv_k_[i] = arena_.alloc_zeroed(kv_layer_bytes);
        kv_v_[i] = arena_.alloc_zeroed(kv_layer_bytes);
    }

    loaded_ = true;
    std::fprintf(stderr,
                 "[strix] DFlash2 loaded: %s (%dL, block=%d, taps=[%d..%d], weights=%s, GPU=%.1f MB)\n",
                 gguf_path.c_str(), n_layers_, block_size_,
                 target_layers_.front(), target_layers_.back(),
                 quant_mode_ == 2 ? "Q4_K+Q8_0" : (quant_mode_ == 1 ? "Q8_0" : "BF16"),
                 static_cast<double>(arena_.total_allocated_bytes()) / (1024.0 * 1024.0));
    return true;
#endif
}

int32_t DFlash2Drafter::target_layer_slot(int32_t layer_idx) const {
    if (!loaded_) return -1;
    for (size_t i = 0; i < target_layers_.size(); ++i) {
        if (target_layers_[i] == layer_idx) return static_cast<int32_t>(i);
    }
    return -1;
}

void DFlash2Drafter::cmd_record_tap(VkCommandBuffer cb, uint64_t mixed_bda, int32_t tap_slot, uint32_t batch) {
#if !STRIX_HAS_VULKAN
    (void)cb; (void)mixed_bda; (void)tap_slot; (void)batch;
#else
    if (!loaded_ || tap_slot < 0) return;
    DFlashOpsPushConstants pc{};
    pc.a_addr = mixed_bda;
    pc.b_addr = taps_.bda;
    pc.mode   = 5u;
    pc.p0     = static_cast<uint32_t>(d_model_);
    pc.p1     = static_cast<uint32_t>(tap_slot);
    pc.p2     = static_cast<uint32_t>(target_layers_.size());
    pc.f0     = static_cast<float>(batch);
    const uint32_t total = batch * static_cast<uint32_t>(d_model_);
    rt_->cmd_dispatch(cb, p_ops_, &pc, sizeof(pc), (total + 255u) / 256u);
#endif
}

void DFlash2Drafter::cmd_compact_taps(VkCommandBuffer cb, int32_t n_accept, const int32_t* accept_nodes) {
#if !STRIX_HAS_VULKAN
    (void)cb; (void)n_accept; (void)accept_nodes;
#else
    if (!loaded_ || !taps_.valid() || n_accept <= 0 || !accept_nodes) return;
    const size_t row_bytes = target_layers_.size() * static_cast<size_t>(d_model_) * sizeof(float);
    if (row_bytes == 0u) return;
    // Topological DraftTree order guarantees accept_nodes[i] >= i and strictly increasing,
    // so ascending i copies with transfer barriers never clobber future source rows.
    bool did_copy = false;
    for (int32_t i = 0; i < n_accept; ++i) {
        const int32_t src = accept_nodes[i];
        if (src < 0 || src >= max_target_batch_ || src == i) continue;
        if (src < i) return; // defensive guard against non-topological caller
        if (!did_copy) {
            VkMemoryBarrier c2t{};
            c2t.sType         = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
            c2t.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
            c2t.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
            vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                 VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &c2t, 0, nullptr, 0, nullptr);
        }
        VkBufferCopy region{};
        region.srcOffset = taps_.offset + static_cast<VkDeviceSize>(src) * row_bytes;
        region.dstOffset = taps_.offset + static_cast<VkDeviceSize>(i)   * row_bytes;
        region.size      = row_bytes;
        vkCmdCopyBuffer(cb, taps_.buffer, taps_.buffer, 1, &region);
        VkMemoryBarrier t2t{};
        t2t.sType         = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        t2t.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        t2t.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
        vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT,
                             VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &t2t, 0, nullptr, 0, nullptr);
        did_copy = true;
    }
    if (did_copy) {
        rt_->cmd_barrier_transfer_to_compute(cb);
    }
#endif
}

void DFlash2Drafter::cmd_inject_context(VkCommandBuffer cb, uint32_t start_pos, uint32_t n_tokens) {
#if !STRIX_HAS_VULKAN
    (void)cb; (void)start_pos; (void)n_tokens;
#else
    if (!loaded_ || n_tokens == 0) return;
    // 1. inp_g = RMSNorm(taps @ fc^T, enc_norm)
    const TensorRef fc_ref = to_tensor_ref(fc_);
    if (!dflash_can_wmma(rt_, fc_, n_tokens) && dflash_supports_dp4a(fc_, n_tokens)) {
        vk_->cmd_quantize_q8_1(cb, taps_.bda, q8_q_.bda, q8_ds_.bda, fc_.in_dim(), n_tokens);
        rt_->cmd_barrier_compute(cb);
        vk_->cmd_linear(cb, fc_ref, 0ul, q8_q_.bda, q8_ds_.bda, inj_h_.bda, n_tokens, true);
    } else {
        vk_->cmd_linear(cb, fc_ref, taps_.bda, 0ul, 0ul, inj_h_.bda, n_tokens, false);
    }
    rt_->cmd_barrier_compute(cb);

    {
        DFlashOpsPushConstants pc{};
        pc.a_addr = inj_h_.bda;
        pc.b_addr = enc_norm_.bda;
        pc.c_addr = inj_h_.bda;
        pc.mode   = 0u;
        pc.p0     = static_cast<uint32_t>(d_model_);
        pc.f0     = rms_eps_;
        rt_->cmd_dispatch(cb, p_ops_, &pc, sizeof(pc), n_tokens);
        rt_->cmd_barrier_compute(cb);
    }

    // 2. Project K, V for all 5 layers and write into sliding-window ring KV cache.
    //    inj_h_ is invariant across layers, so quantize ONCE to Q8_1 when DP4A applies!
    bool inj_q8_ready = false;
    if (n_layers_ > 0) {
        const auto& w0 = layers_[0].attn_k;
        if (!dflash_can_wmma(rt_, w0, n_tokens) && dflash_supports_dp4a(w0, n_tokens)) {
            vk_->cmd_quantize_q8_1(cb, inj_h_.bda, q8_q_.bda, q8_ds_.bda, static_cast<uint32_t>(d_model_), n_tokens);
            rt_->cmd_barrier_compute(cb);
            inj_q8_ready = true;
        }
    }
    for (int32_t il = 0; il < n_layers_; ++il) {
        const auto& lw = layers_[il];
        const bool k_dp4a = inj_q8_ready && !dflash_can_wmma(rt_, lw.attn_k, n_tokens) && dflash_supports_dp4a(lw.attn_k, n_tokens);
        const bool v_dp4a = inj_q8_ready && !dflash_can_wmma(rt_, lw.attn_v, n_tokens) && dflash_supports_dp4a(lw.attn_v, n_tokens);
        vk_->cmd_linear(cb, to_tensor_ref(lw.attn_k), k_dp4a ? 0ul : inj_h_.bda, k_dp4a ? q8_q_.bda : 0ul, k_dp4a ? q8_ds_.bda : 0ul, inj_k_.bda, n_tokens, k_dp4a);
        vk_->cmd_linear(cb, to_tensor_ref(lw.attn_v), v_dp4a ? 0ul : inj_h_.bda, v_dp4a ? q8_q_.bda : 0ul, v_dp4a ? q8_ds_.bda : 0ul, inj_v_.bda, n_tokens, v_dp4a);
        rt_->cmd_barrier_compute(cb);

        DFlashOpsPushConstants pc{};
        pc.a_addr = inj_k_.bda;
        pc.b_addr = lw.attn_k_norm.bda;
        pc.c_addr = kv_k_[il].bda;
        pc.d_addr = inj_v_.bda;
        pc.e_addr = kv_v_[il].bda;
        pc.mode   = 2u;
        pc.p0     = static_cast<uint32_t>(n_kv_heads_);
        pc.p1     = start_pos;
        pc.p2     = static_cast<uint32_t>(sliding_window_);
        pc.f0     = rope_theta_;
        rt_->cmd_dispatch(cb, p_ops_, &pc, sizeof(pc), static_cast<uint32_t>(n_kv_heads_), n_tokens);
        rt_->cmd_barrier_compute(cb);
    }
#endif
}

bool DFlash2Drafter::draft_block(VkCommandBuffer cb,
                                 const SpeculativeTargetView& view,
                                 int32_t anchor_tok,
                                 int32_t start_pos,
                                 int32_t* out_draft,
                                 int32_t max_draft,
                                 bool use_full_lmhead) {
    if (!out_draft) return false;
    return draft_block_core(cb, view, anchor_tok, start_pos, max_draft, use_full_lmhead,
                            out_draft, /*out_tree=*/nullptr, 0);
}

bool DFlash2Drafter::draft_block(VkCommandBuffer cb,
                                 const Qwen4Weights& target_w,
                                 Qwen4Scratch& target_sc,
                                 ShortlistLmHead* shortlist,
                                 int32_t anchor_tok,
                                 int32_t start_pos,
                                 int32_t* out_draft,
                                 int32_t max_draft,
                                 bool use_full_lmhead) {
#if !STRIX_HAS_VULKAN
    (void)cb; (void)target_w; (void)target_sc; (void)shortlist;
    (void)anchor_tok; (void)start_pos; (void)out_draft; (void)max_draft; (void)use_full_lmhead;
    return false;
#else
    if (!out_draft) return false;
    SpeculativeTargetView view{};
    view.embed_bda             = target_w.tok_embd_gpu.bda;
    view.lm_head_bda           = target_w.output.bda;
    view.logits_bda            = target_sc.logits.bda;
    view.logits_bytes          = target_sc.logits.size;
    view.argmax_bda            = target_sc.argmax_out.bda;
    view.tok_embd_host_ptr     = target_w.tok_embd_host_ptr;
    view.tok_embd_type         = static_cast<int32_t>(target_w.tok_embd_type);
    view.lm_head_type          = static_cast<int32_t>(target_w.output.type);
    view.d_model               = target_w.output.valid() ? static_cast<int32_t>(target_w.output.in_dim())
                                                         : target_w.cfg.d_model;
    view.vocab_size            = target_w.output.valid() ? static_cast<int32_t>(target_w.output.out_dim())
                                                         : target_w.cfg.vocab_size;
    view.n_layers              = target_w.cfg.n_layers;
    view.shortlist_lm_head     = (shortlist && shortlist->valid()) ? 1 : 0;
    view.shortlist_lm_head_ptr = shortlist;
    for (size_t i = 0; i < target_layers_.size() && i < 8; ++i) {
        view.tap_layer_slots[i] = target_layers_[i];
    }
    return draft_block_core(cb, view, anchor_tok, start_pos, max_draft, use_full_lmhead,
                            out_draft, /*out_tree=*/nullptr, 0);
#endif
}

bool DFlash2Drafter::draft_block_core(VkCommandBuffer cb,
                                      const SpeculativeTargetView& view,
                                      int32_t anchor_tok,
                                      int32_t start_pos,
                                      int32_t max_draft,
                                      bool use_full_lmhead,
                                      int32_t* out_draft,
                                      DraftTree* out_tree,
                                      int32_t max_tree_nodes) {
#if !STRIX_HAS_VULKAN
    (void)cb; (void)view; (void)anchor_tok; (void)start_pos; (void)max_draft;
    (void)use_full_lmhead; (void)out_draft; (void)out_tree; (void)max_tree_nodes;
    return false;
#else
    if (!loaded_ || (!out_draft && !out_tree)) return false;
    if (!view.tok_embd_host_ptr) return false;
    if (view.d_model > 0 && view.d_model != d_model_) return false;

    const uint32_t B = static_cast<uint32_t>(block_size_);
    const uint32_t D = static_cast<uint32_t>(d_model_);
    const uint32_t n_draft = static_cast<uint32_t>(std::clamp<int32_t>(max_draft, 1, block_size_ - 1));
    const int32_t  K = std::clamp<int32_t>(selector_top_k_, 1, 32);

    // 1. Write [anchor_tok, MASK, MASK, ..., MASK] target embeddings into blk_h_ (write-only to WC VRAM!)
    const GgmlType emb_type = static_cast<GgmlType>(view.tok_embd_type);
    if (mask_emb_src_ != view.tok_embd_host_ptr) {
        avx512::extract_embedding_row(emb_type, view.tok_embd_host_ptr,
                                      mask_token_id_, d_model_, mask_emb_f32_.data());
        mask_emb_src_ = view.tok_embd_host_ptr;
    }
    float* h_host = static_cast<float*>(blk_h_.host_ptr);
    avx512::extract_embedding_row(emb_type, view.tok_embd_host_ptr,
                                  anchor_tok, d_model_, h_host);
    for (uint32_t b = 1; b < B; ++b) {
        std::memcpy(h_host + b * D, mask_emb_f32_.data(), static_cast<size_t>(D) * sizeof(float));
    }

    const uint32_t full_vocab = (view.vocab_size > 0) ? static_cast<uint32_t>(view.vocab_size)
                                                      : static_cast<uint32_t>(vocab_size_);
    const GgmlType lm_type = static_cast<GgmlType>(view.lm_head_type);
    TensorRef target_output_ref{};
    target_output_ref.bda   = view.lm_head_bda;
    target_output_ref.type  = lm_type;
    target_output_ref.ne[0] = D;
    target_output_ref.ne[1] = full_vocab;

    ShortlistLmHead* shortlist = static_cast<ShortlistLmHead*>(view.shortlist_lm_head_ptr);
    const bool has_valid_shortlist = (shortlist != nullptr && shortlist->valid());
    const bool has_logits_buf = (view.logits_bda != 0) &&
                                (view.logits_bytes == 0 ||
                                 view.logits_bytes >= static_cast<size_t>(n_draft) * full_vocab * sizeof(float));

    const bool rescore_pipes_ready = p_q6k_to_q2k_.valid() && p_gemv_q2k_[0].valid() &&
                                     p_gemv_q2k_[1].valid() && p_gemv_q2k_[2].valid() &&
                                     p_gemv_q2k_[3].valid() && p_topk_s1_.valid() &&
                                     p_topk_s2_.valid() && topk_scratch_vals_.valid() &&
                                     topk_scratch_ids_.valid() && coarse_ids_.valid() &&
                                     coarse_ids_.host_ptr != nullptr && coarse_vals_.valid() &&
                                     rescore_logits_.valid();
    bool use_rescore = (!use_full_lmhead &&
                        rescore_mode_ != 0 &&
                        rescore_pipes_ready &&
                        target_output_ref.valid() &&
                        target_output_ref.type == GgmlType::Q6_K &&
                        (D % 256u == 0u) &&
                        full_vocab >= kRescoreK &&
                        has_logits_buf);

    // Lazy on-GPU Q6_K -> canonical GGML Q2_K quantization (0 host staging, non-ReBAR safe!)
    if (use_rescore &&
        (!q2k_ready_ || q2k_src_bda_ != target_output_ref.bda ||
         q2k_src_rows_ != full_vocab || q2k_src_cols_ != D)) {
        const uint32_t nb = D >> 8;
        const size_t q2k_bytes = static_cast<size_t>(full_vocab) * nb * 84ull;
        const uint64_t prev_q2k_bda = q2k_head_.bda;
        if (q2k_head_.valid() && q2k_head_.size < q2k_bytes) {
            rt_->free_buffer(q2k_head_);
        }
        if (!q2k_head_.valid()) {
            q2k_head_ = rt_->alloc_buffer(q2k_bytes, /*host_cached=*/false, /*device_only=*/true);
        }
        if (q2k_head_.bda != prev_q2k_bda) {
            for (auto& row : draft_cb_cache_) {
                for (auto& s : row) s.valid = false;
            }
        }
        if (!q2k_head_.valid()) {
            use_rescore = false;
        } else {
            VkCommandBuffer qcb = rt_->alloc_command_buffer();
            if (qcb == VK_NULL_HANDLE) {
                use_rescore = false;
            } else {
                const uint32_t total_blks = full_vocab * nb;
                const uint32_t n_wg = (total_blks + 3u) >> 2u;
                const uint32_t gx = std::min<uint32_t>(n_wg, 32768u);
                const uint32_t gy = (n_wg + 32767u) / 32768u;
                PcQ6KToQ2K pc_q{target_output_ref.bda, q2k_head_.bda, D, full_vocab};
                rt_->begin_cmd(qcb, /*one_time_submit=*/true);
                rt_->cmd_dispatch(qcb, p_q6k_to_q2k_, &pc_q, sizeof(pc_q), gx, gy, 1u);
                rt_->cmd_barrier_compute(qcb);
                rt_->end_cmd(qcb);
                const double q_ms = rt_->submit_and_wait(qcb);
                rt_->free_command_buffer(qcb);

                q2k_ready_    = true;
                q2k_src_bda_  = target_output_ref.bda;
                q2k_src_rows_ = full_vocab;
                q2k_src_cols_ = D;
                std::fprintf(stderr,
                             "[strix] DFlash2 Q2_K rescore head quantized on-GPU: %ux%u Q6_K -> Q2_K (%.1f MiB) in %.2f ms\n",
                             full_vocab, D,
                             static_cast<double>(q2k_bytes) / (1024.0 * 1024.0),
                             q_ms);
            }
        }
    }

    // Adaptive 98K vs 248K DraftVocab gate (window=32 steps on non-special token >= 98304)
    if (last_target_out_bda_ != target_output_ref.bda || start_pos <= last_draft_start_pos_) {
        rescore_248k_window_ = 0;
        last_target_out_bda_ = target_output_ref.bda;
    }
    last_draft_start_pos_ = start_pos;

    const bool anchor_is_high_non_special =
        (anchor_tok >= static_cast<int32_t>(kDraftPrefixVocab)) &&
        !(anchor_tok >= 248000 && anchor_tok <= 248319);
    if (anchor_is_high_non_special) {
        rescore_248k_window_ = kRescoreWindowSteps;
    }

    bool use_248k = false;
    if (use_rescore) {
        use_248k = (rescore_mode_ == 3) || (rescore_mode_ == 1 && rescore_248k_window_ > 0);
        if (rescore_mode_ == 1 && rescore_248k_window_ > 0 && !anchor_is_high_non_special) {
            --rescore_248k_window_;
        }
    }

    const bool use_shortlist = (!use_full_lmhead && !use_rescore && has_valid_shortlist);
    if (!use_rescore && !use_shortlist && (!target_output_ref.valid() || !has_logits_buf)) {
        return false;
    }

    // vocab_mode: 0=16K shortlist, 1=98K Q2_K->Q6_K, 2=248K Q2_K->Q6_K, 3=full lmhead
    const uint32_t vocab_mode = use_rescore ? (use_248k ? 2u : 1u) : (use_shortlist ? 0u : 3u);
    const uint32_t lm_vocab = use_rescore
        ? (use_248k ? full_vocab : std::min<uint32_t>(kDraftPrefixVocab, full_vocab))
        : (use_shortlist ? shortlist->active_count() : full_vocab);
    const uint64_t target_out_bda = use_rescore ? target_output_ref.bda
                                                : (use_shortlist ? shortlist->weights_bda() : target_output_ref.bda);

    // 2. Update host-visible DFlashControlBlock for pre-recorded CB execution
    const bool use_prerecorded = ctrl_buf_.valid() && ctrl_buf_.host_ptr != nullptr &&
                                 (n_draft < static_cast<uint32_t>(kMaxDraftCbSlots));
    if (use_prerecorded) {
        auto* ctrl = static_cast<DFlashControlBlock*>(ctrl_buf_.host_ptr);
        ctrl->start_pos = static_cast<uint32_t>(start_pos);
        ctrl->kv_len    = static_cast<uint32_t>(start_pos);
        ctrl->min_pos   = 0u;
        ctrl->max_pos   = 0u;
        ctrl->n_draft   = n_draft;
    }

    auto record_draft_cb = [&](VkCommandBuffer rec_cb, bool one_time, uint64_t ctrl_bda) {
        auto linear_q8 = [&](const TensorRef& w, uint64_t x_f32_bda, uint64_t y_f32_bda, uint32_t batch) {
            if (!dflash_can_wmma(rt_, w, batch) && dflash_supports_dp4a(w, batch)) {
                vk_->cmd_quantize_q8_1(rec_cb, x_f32_bda, q8_q_.bda, q8_ds_.bda, w.in_dim(), batch);
                rt_->cmd_barrier_compute(rec_cb);
                vk_->cmd_linear(rec_cb, w, 0ul, q8_q_.bda, q8_ds_.bda, y_f32_bda, batch, true);
            } else {
                vk_->cmd_linear(rec_cb, w, x_f32_bda, 0ul, 0ul, y_f32_bda, batch, false);
            }
        };

        rt_->begin_cmd(rec_cb, one_time);
        rt_->cmd_barrier_transfer_to_compute(rec_cb);

        for (int32_t il = 0; il < n_layers_; ++il) {
            const auto& lw = layers_[il];

            // 2a. Pre-attention RMSNorm: blk_h_ -> blk_norm_
            {
                DFlashOpsPushConstants pc{};
                pc.a_addr = blk_h_.bda;
                pc.b_addr = lw.attn_norm.bda;
                pc.c_addr = blk_norm_.bda;
                pc.mode   = 0u;
                pc.p0     = D;
                pc.f0     = rms_eps_;
                rt_->cmd_dispatch(rec_cb, p_ops_, &pc, sizeof(pc), B);
                rt_->cmd_barrier_compute(rec_cb);
            }

            // 2b. Dynamic conv projection + pre-attn conv (side=0): blk_norm_ -> blk_conv_
            linear_q8(to_tensor_ref(lw.attn_conv_proj), blk_norm_.bda, blk_dyn_.bda, B);
            rt_->cmd_barrier_compute(rec_cb);
            {
                DFlashOpsPushConstants pc{};
                pc.a_addr = blk_norm_.bda;
                pc.b_addr = blk_dyn_.bda;
                pc.c_addr = lw.attn_conv_base.bda;
                pc.d_addr = blk_conv_.bda;
                pc.mode   = 1u;
                pc.p0     = D;
                pc.p1     = 0u; // side 0
                pc.p2     = static_cast<uint32_t>(conv_group_);
                pc.f0     = static_cast<float>(B);
                rt_->cmd_dispatch(rec_cb, p_ops_, &pc, sizeof(pc), (B * D + 255u) / 256u);
                rt_->cmd_barrier_compute(rec_cb);
            }

            // 2c. Q, K, V projections (share single Q8_1 quantization of blk_conv_ across Q/K/V!)
            {
                const bool q_wmma = dflash_can_wmma(rt_, lw.attn_q, B);
                const bool q_dp4a = !q_wmma && dflash_supports_dp4a(lw.attn_q, B);
                const bool k_dp4a = !dflash_can_wmma(rt_, lw.attn_k, B) && dflash_supports_dp4a(lw.attn_k, B);
                const bool v_dp4a = !dflash_can_wmma(rt_, lw.attn_v, B) && dflash_supports_dp4a(lw.attn_v, B);
                if (q_dp4a || k_dp4a || v_dp4a) {
                    vk_->cmd_quantize_q8_1(rec_cb, blk_conv_.bda, q8_q_.bda, q8_ds_.bda, D, B);
                    rt_->cmd_barrier_compute(rec_cb);
                }
                vk_->cmd_linear(rec_cb, to_tensor_ref(lw.attn_q), q_dp4a ? 0ul : blk_conv_.bda, q_dp4a ? q8_q_.bda : 0ul, q_dp4a ? q8_ds_.bda : 0ul, blk_q_.bda, B, q_dp4a);
                vk_->cmd_linear(rec_cb, to_tensor_ref(lw.attn_k), k_dp4a ? 0ul : blk_conv_.bda, k_dp4a ? q8_q_.bda : 0ul, k_dp4a ? q8_ds_.bda : 0ul, blk_k_.bda, B, k_dp4a);
                vk_->cmd_linear(rec_cb, to_tensor_ref(lw.attn_v), v_dp4a ? 0ul : blk_conv_.bda, v_dp4a ? q8_q_.bda : 0ul, v_dp4a ? q8_ds_.bda : 0ul, blk_v_.bda, B, v_dp4a);
                rt_->cmd_barrier_compute(rec_cb);
            }

            // 2d. Q/K per-head RMSNorm + NeoX RoPE (ring_len=0 -> in-place only, reads ctrl_bda when non-zero!)
            {
                DFlashOpsPushConstants pc{};
                pc.a_addr    = blk_q_.bda;
                pc.b_addr    = lw.attn_q_norm.bda;
                pc.ctrl_addr = ctrl_bda;
                pc.mode      = 2u;
                pc.p0        = static_cast<uint32_t>(n_heads_);
                pc.p1        = ctrl_bda ? 0u : static_cast<uint32_t>(start_pos);
                pc.p2        = 0u;
                pc.f0        = rope_theta_;
                rt_->cmd_dispatch(rec_cb, p_ops_, &pc, sizeof(pc), static_cast<uint32_t>(n_heads_), B);

                pc.a_addr = blk_k_.bda;
                pc.b_addr = lw.attn_k_norm.bda;
                pc.p0     = static_cast<uint32_t>(n_kv_heads_);
                rt_->cmd_dispatch(rec_cb, p_ops_, &pc, sizeof(pc), static_cast<uint32_t>(n_kv_heads_), B);
                rt_->cmd_barrier_compute(rec_cb);
            }

            // 2e. Sliding-window causal GQA attention (reads ctrl_bda when non-zero!)
            {
                DFlashAttnPushConstants pc{};
                pc.q_addr      = blk_q_.bda;
                pc.k_blk_addr  = blk_k_.bda;
                pc.v_blk_addr  = blk_v_.bda;
                pc.k_ring_addr = kv_k_[il].bda;
                pc.v_ring_addr = kv_v_[il].bda;
                pc.out_addr    = blk_attn_.bda;
                pc.ctrl_addr   = ctrl_bda;
                pc.n_heads     = static_cast<uint32_t>(n_heads_);
                pc.n_kv_heads  = static_cast<uint32_t>(n_kv_heads_);
                pc.start_pos   = ctrl_bda ? 0u : static_cast<uint32_t>(start_pos);
                pc.block_size  = B;
                pc.ring_len    = static_cast<uint32_t>(sliding_window_);
                pc.causal      = static_cast<uint32_t>(causal_);
                pc.scale       = 1.0f / std::sqrt(static_cast<float>(head_dim_));
                rt_->cmd_dispatch(rec_cb, p_attn_, &pc, sizeof(pc), static_cast<uint32_t>(n_heads_), B);
                rt_->cmd_barrier_compute(rec_cb);
            }

            // 2f. O projection + post-attn conv (side=1) + residual add into blk_h_
            linear_q8(to_tensor_ref(lw.attn_output), blk_attn_.bda, blk_out_.bda, B);
            rt_->cmd_barrier_compute(rec_cb);
            {
                DFlashOpsPushConstants pc{};
                pc.a_addr = blk_out_.bda;
                pc.b_addr = blk_dyn_.bda;
                pc.c_addr = lw.attn_conv_base.bda;
                pc.d_addr = blk_conv_.bda;
                pc.mode   = 1u;
                pc.p0     = D;
                pc.p1     = 1u; // side 1
                pc.p2     = static_cast<uint32_t>(conv_group_);
                pc.f0     = static_cast<float>(B);
                rt_->cmd_dispatch(rec_cb, p_ops_, &pc, sizeof(pc), (B * D + 255u) / 256u);
                rt_->cmd_barrier_compute(rec_cb);

                DFlashOpsPushConstants add_pc{};
                add_pc.a_addr = blk_h_.bda;
                add_pc.b_addr = blk_conv_.bda;
                add_pc.mode   = 4u;
                add_pc.p0     = B * D;
                rt_->cmd_dispatch(rec_cb, p_ops_, &add_pc, sizeof(add_pc), (B * D + 255u) / 256u);
                rt_->cmd_barrier_compute(rec_cb);
            }

            // 2g. Pre-FFN RMSNorm + ffn conv (side=0) + SwiGLU MLP + post-FFN conv (side=1) + residual add
            {
                DFlashOpsPushConstants pc{};
                pc.a_addr = blk_h_.bda;
                pc.b_addr = lw.ffn_norm.bda;
                pc.c_addr = blk_norm_.bda;
                pc.mode   = 0u;
                pc.p0     = D;
                pc.f0     = rms_eps_;
                rt_->cmd_dispatch(rec_cb, p_ops_, &pc, sizeof(pc), B);
                rt_->cmd_barrier_compute(rec_cb);
            }
            linear_q8(to_tensor_ref(lw.ffn_conv_proj), blk_norm_.bda, blk_dyn_.bda, B);
            rt_->cmd_barrier_compute(rec_cb);
            {
                DFlashOpsPushConstants pc{};
                pc.a_addr = blk_norm_.bda;
                pc.b_addr = blk_dyn_.bda;
                pc.c_addr = lw.ffn_conv_base.bda;
                pc.d_addr = blk_conv_.bda;
                pc.mode   = 1u;
                pc.p0     = D;
                pc.p1     = 0u;
                pc.p2     = static_cast<uint32_t>(conv_group_);
                pc.f0     = static_cast<float>(B);
                rt_->cmd_dispatch(rec_cb, p_ops_, &pc, sizeof(pc), (B * D + 255u) / 256u);
                rt_->cmd_barrier_compute(rec_cb);
            }

            {
                const bool g_dp4a = !dflash_can_wmma(rt_, lw.ffn_gate, B) && dflash_supports_dp4a(lw.ffn_gate, B);
                const bool u_dp4a = !dflash_can_wmma(rt_, lw.ffn_up,   B) && dflash_supports_dp4a(lw.ffn_up,   B);
                if (g_dp4a || u_dp4a) {
                    vk_->cmd_quantize_q8_1(rec_cb, blk_conv_.bda, q8_q_.bda, q8_ds_.bda, D, B);
                    rt_->cmd_barrier_compute(rec_cb);
                }
                vk_->cmd_linear(rec_cb, to_tensor_ref(lw.ffn_gate), g_dp4a ? 0ul : blk_conv_.bda, g_dp4a ? q8_q_.bda : 0ul, g_dp4a ? q8_ds_.bda : 0ul, blk_gate_.bda, B, g_dp4a);
                vk_->cmd_linear(rec_cb, to_tensor_ref(lw.ffn_up),   u_dp4a ? 0ul : blk_conv_.bda, u_dp4a ? q8_q_.bda : 0ul, u_dp4a ? q8_ds_.bda : 0ul, blk_up_.bda,   B, u_dp4a);
                rt_->cmd_barrier_compute(rec_cb);
            }
            {
                DFlashOpsPushConstants pc{};
                pc.a_addr = blk_gate_.bda;
                pc.b_addr = blk_up_.bda;
                pc.c_addr = blk_act_.bda;
                pc.mode   = 3u;
                pc.p0     = B * static_cast<uint32_t>(ffn_dim_);
                rt_->cmd_dispatch(rec_cb, p_ops_, &pc, sizeof(pc), (pc.p0 + 255u) / 256u);
                rt_->cmd_barrier_compute(rec_cb);
            }
            linear_q8(to_tensor_ref(lw.ffn_down), blk_act_.bda, blk_out_.bda, B);
            rt_->cmd_barrier_compute(rec_cb);
            {
                DFlashOpsPushConstants pc{};
                pc.a_addr = blk_out_.bda;
                pc.b_addr = blk_dyn_.bda;
                pc.c_addr = lw.ffn_conv_base.bda;
                pc.d_addr = blk_conv_.bda;
                pc.mode   = 1u;
                pc.p0     = D;
                pc.p1     = 1u;
                pc.p2     = static_cast<uint32_t>(conv_group_);
                pc.f0     = static_cast<float>(B);
                rt_->cmd_dispatch(rec_cb, p_ops_, &pc, sizeof(pc), (B * D + 255u) / 256u);
                rt_->cmd_barrier_compute(rec_cb);

                DFlashOpsPushConstants add_pc{};
                add_pc.a_addr = blk_h_.bda;
                add_pc.b_addr = blk_conv_.bda;
                add_pc.mode   = 4u;
                add_pc.p0     = B * D;
                rt_->cmd_dispatch(rec_cb, p_ops_, &add_pc, sizeof(add_pc), (B * D + 255u) / 256u);
                rt_->cmd_barrier_compute(rec_cb);
            }
        }

        // 3. Final RMSNorm: blk_h_ -> blk_norm_
        {
            DFlashOpsPushConstants pc{};
            pc.a_addr = blk_h_.bda;
            pc.b_addr = out_norm_.bda;
            pc.c_addr = blk_norm_.bda;
            pc.mode   = 0u;
            pc.p0     = D;
            pc.f0     = rms_eps_;
            rt_->cmd_dispatch(rec_cb, p_ops_, &pc, sizeof(pc), B);
            rt_->cmd_barrier_compute(rec_cb);
        }

        // 4. Draft LM head on masked positions 1..n_draft + parallel GPU Top-K
        const uint64_t masked_h_bda = blk_norm_.bda + static_cast<uint64_t>(D) * sizeof(float);
        if (use_rescore) {
            // 4a. Quantize masked_h [n_draft, D] -> Q8_1 once
            vk_->cmd_quantize_q8_1(rec_cb, masked_h_bda, q8_q_.bda, q8_ds_.bda, D, n_draft);
            rt_->cmd_barrier_compute(rec_cb);

            // 4b. Coarse Q2_K GEMV over prefix 98K (98,304) or full 248K (248,320)
            const int b_idx = (n_draft <= 1u) ? 0 : ((n_draft <= 3u) ? 1 : ((n_draft <= 5u) ? 2 : 3));
            const uint32_t n_wg = (lm_vocab + 3u) >> 2u;
            const uint32_t gx = std::min<uint32_t>(n_wg, 32768u);
            const uint32_t gy = (n_wg + 32767u) / 32768u;
            PcGemvQ2K pc_q2{q2k_head_.bda, q8_q_.bda, q8_ds_.bda, view.logits_bda, D, lm_vocab, n_draft, 0u};
            rt_->cmd_dispatch(rec_cb, p_gemv_q2k_[b_idx], &pc_q2, sizeof(pc_q2), gx, gy, 1u);
            rt_->cmd_barrier_compute(rec_cb);

            // 4c. 2-Stage Radix Top-64 -> coarse_ids_ [n_draft, 64]
            const uint32_t n_chunks = std::min<uint32_t>(2048u / kRescoreK, std::max<uint32_t>(1u, lm_vocab / 1024u));
            PcTopkRadix pc_tk{
                view.logits_bda, topk_scratch_vals_.bda, topk_scratch_ids_.bda,
                coarse_ids_.bda, coarse_vals_.bda, ctrl_bda,
                lm_vocab, kRescoreK, n_chunks, n_draft
            };
            rt_->cmd_dispatch(rec_cb, p_topk_s1_, &pc_tk, sizeof(pc_tk), n_chunks, n_draft, 1u);
            rt_->cmd_barrier_compute(rec_cb);
            rt_->cmd_dispatch(rec_cb, p_topk_s2_, &pc_tk, sizeof(pc_tk), n_draft, 1u, 1u);
            rt_->cmd_barrier_compute(rec_cb);

            // 4d. Exact Q6_K Direct-FP32 rescore on ONLY the 64 candidate rows per draft token
            vk_->cmd_lm_head_indexed(rec_cb, target_output_ref, masked_h_bda, 0ul, 0ul,
                                     coarse_ids_.bda, kRescoreK, rescore_logits_.bda, D, n_draft);
            rt_->cmd_barrier_compute(rec_cb);

            // 4e. Final Top-K (K <= 16) over rescored Q6_K logits
            DFlashOpsPushConstants pc{};
            pc.a_addr    = rescore_logits_.bda;
            pc.b_addr    = topk_ids_.bda;
            pc.c_addr    = topk_vals_.bda;
            pc.ctrl_addr = ctrl_bda;
            pc.mode      = 6u;
            pc.p0        = kRescoreK;
            pc.p1        = static_cast<uint32_t>(K);
            rt_->cmd_dispatch(rec_cb, p_ops_, &pc, sizeof(pc), n_draft);
        } else {
            uint64_t lm_logits_bda = 0;
            if (use_shortlist) {
                TensorRef sl_w{};
                sl_w.bda   = target_out_bda;
                sl_w.type  = GgmlType::Q4_K;
                sl_w.ne[0] = D;
                sl_w.ne[1] = lm_vocab;
                linear_q8(sl_w, masked_h_bda, blk_logits_.bda, n_draft);
                lm_logits_bda = blk_logits_.bda;
            } else {
                linear_q8(target_output_ref, masked_h_bda, view.logits_bda, n_draft);
                lm_logits_bda = view.logits_bda;
            }
            rt_->cmd_barrier_compute(rec_cb);
            {
                DFlashOpsPushConstants pc{};
                pc.a_addr    = lm_logits_bda;
                pc.b_addr    = topk_ids_.bda;
                pc.c_addr    = topk_vals_.bda;
                pc.ctrl_addr = ctrl_bda;
                pc.mode      = 6u;
                pc.p0        = lm_vocab;
                pc.p1        = static_cast<uint32_t>(K);
                rt_->cmd_dispatch(rec_cb, p_ops_, &pc, sizeof(pc), n_draft);
            }
        }

        rt_->cmd_barrier_host_read(rec_cb);
        rt_->end_cmd(rec_cb);
    };

    const auto draft_t0 = std::chrono::steady_clock::now();
    if (use_prerecorded) {
        auto& slot = draft_cb_cache_[n_draft][vocab_mode];
        if (!slot.valid || slot.n_draft != n_draft || slot.vocab_mode != vocab_mode ||
            slot.lm_vocab != lm_vocab || slot.target_out_bda != target_out_bda) {
            if (slot.cb == VK_NULL_HANDLE) {
                slot.cb = rt_->alloc_command_buffer();
            }
            record_draft_cb(slot.cb, /*one_time=*/false, ctrl_buf_.bda);
            slot.valid          = true;
            slot.n_draft        = n_draft;
            slot.vocab_mode     = vocab_mode;
            slot.lm_vocab       = lm_vocab;
            slot.target_out_bda = target_out_bda;
        }
        rt_->submit_and_wait(slot.cb);
    } else {
        VkCommandBuffer run_cb = cb ? cb : rt_->alloc_command_buffer();
        if (run_cb == VK_NULL_HANDLE) return false;
        record_draft_cb(run_cb, /*one_time=*/true, 0ul);
        rt_->submit_and_wait(run_cb);
        if (!cb) rt_->free_command_buffer(run_cb);
    }

    // 5. CPU Candidate Selector (reads ONLY n_draft*K top-K entries + masked rows 1..n_draft of blk_norm_!)
    if (n_draft > 8u || K <= 0 || K > 32) return false;
    if (anchor_tok < 0 || anchor_tok >= vocab_size_) return false;
    const int32_t R = selector_rank_;
    std::memcpy(h_norm_cache_.data() + D,
                static_cast<const float*>(blk_norm_.host_ptr) + D,
                static_cast<size_t>(n_draft) * D * sizeof(float));
    uint32_t topk_ids_local[8 * 32];
    float    topk_vals_local[8 * 32];
    uint32_t coarse_ids_local[8 * kRescoreK];
    std::memcpy(topk_ids_local, topk_ids_.host_ptr, static_cast<size_t>(n_draft) * K * sizeof(uint32_t));
    std::memcpy(topk_vals_local, topk_vals_.host_ptr, static_cast<size_t>(n_draft) * K * sizeof(float));
    if (use_rescore) {
        std::memcpy(coarse_ids_local, coarse_ids_.host_ptr, static_cast<size_t>(n_draft) * kRescoreK * sizeof(uint32_t));
    }

    int32_t cand_ids[8 * 32];
    float   cand_unary[8 * 32];
    for (uint32_t i = 0; i < n_draft; ++i) {
        for (int32_t j = 0; j < K; ++j) {
            const int32_t raw_idx = static_cast<int32_t>(topk_ids_local[i * K + j]);
            if (use_rescore) {
                cand_ids[i * K + j] = (raw_idx >= 0 && raw_idx < static_cast<int32_t>(kRescoreK))
                                      ? static_cast<int32_t>(coarse_ids_local[i * kRescoreK + raw_idx])
                                      : -1;
            } else if (use_shortlist) {
                cand_ids[i * K + j] = shortlist->slot_to_token(raw_idx);
            } else {
                cand_ids[i * K + j] = raw_idx;
            }
            cand_unary[i * K + j] = topk_vals_local[i * K + j];
        }
    }

    // Stream sel_hidden_f32_ [R, D] ONCE across all n_draft masked hidden rows (cuts L3/RAM reads by n_draft x!)
    if (gate_cache_.size() < static_cast<size_t>(n_draft) * static_cast<size_t>(R)) {
        gate_cache_.resize(static_cast<size_t>(n_draft) * static_cast<size_t>(R));
    }
    for (int32_t r = 0; r < R; ++r) {
        const float* wrow = sel_hidden_f32_.data() + static_cast<size_t>(r) * D;
        for (uint32_t i = 0; i < n_draft; ++i) {
            const float* hi = h_norm_cache_.data() + static_cast<size_t>(i + 1u) * D;
            gate_cache_[static_cast<size_t>(i) * R + r] = dot_f32_simd(hi, wrow, D);
        }
    }

    if (cond_cache_.size() < static_cast<size_t>(R)) {
        cond_cache_.resize(static_cast<size_t>(R));
    }
    float* cond = cond_cache_.data();

    const bool use_grammar = (grammar_ != nullptr && grammar_state_ != GrammarConstraint::kInvalidState);
    auto score_step = [&](uint32_t pos_idx, int32_t parent_tok, uint64_t parent_gstate,
                          std::pair<int32_t, float>* out_ranked, int32_t& out_cnt) {
        out_cnt = 0;
        const uint32_t* gmask = (use_grammar && parent_gstate != GrammarConstraint::kInvalidState)
            ? grammar_->next_mask_ptr(parent_gstate)
            : nullptr;
        const int32_t gvocab = gmask ? grammar_->vocab_size() : 0;
        const float* gate = gate_cache_.data() + static_cast<size_t>(pos_idx) * R;
        const uint16_t* prev_row = sel_prev_bf16_ + static_cast<size_t>(parent_tok) * R;
        for (int32_t r = 0; r < R; ++r) {
            cond[r] = bf16_to_f32(prev_row[r]) * gate[r];
        }
        float max_sc = -1e30f;
        for (int32_t k = 0; k < K; ++k) {
            const int32_t cid = cand_ids[pos_idx * K + k];
            if (cid < 0 || cid >= vocab_size_) continue;
            if (gmask && (cid >= gvocab || (gmask[static_cast<size_t>(cid >> 5)] & (1u << static_cast<uint32_t>(cid & 31))) == 0u)) {
                continue; // Mask out illegal candidate BEFORE proposing draft token!
            }
            const uint16_t* next_row = sel_next_bf16_ + static_cast<size_t>(cid) * R;
            const float dot = dot_f32_bf16_simd(cond, next_row, R);
            const float sc  = cand_unary[pos_idx * K + k] + dot;
            out_ranked[out_cnt++] = {cid, sc};
            if (sc > max_sc) max_sc = sc;
        }
        if (out_cnt <= 0) return;
        std::sort(out_ranked, out_ranked + out_cnt,
                  [](const auto& a, const auto& b) { return a.second > b.second; });
        double z = 0.0;
        for (int32_t j = 0; j < out_cnt; ++j) {
            out_ranked[j].second = std::exp(out_ranked[j].second - max_sc);
            z += static_cast<double>(out_ranked[j].second);
        }
        if (z > 0.0) {
            const float inv_z = static_cast<float>(1.0 / z);
            for (int32_t j = 0; j < out_cnt; ++j) out_ranked[j].second *= inv_z;
        }
    };

    // Primary greedy walk over positions 0..n_draft-1 (grammar-masked when active!)
    std::pair<int32_t, float> ranked[8][32];
    int32_t  ranked_cnt[8]       = {};
    int32_t  primary_toks[8]     = {};
    float    primary_probs[8]    = {};
    uint64_t primary_gstates[8]  = {};
    uint32_t primary_valid_len   = 0;
    int32_t  prev_tok            = anchor_tok;
    uint64_t cur_gstate          = use_grammar ? grammar_state_ : GrammarConstraint::kInvalidState;
    for (uint32_t i = 0; i < n_draft; ++i) {
        score_step(i, prev_tok, cur_gstate, ranked[i], ranked_cnt[i]);
        if (use_grammar && ranked_cnt[i] <= 0) {
            break; // All draft candidates were grammar-masked out; stop chain cleanly!
        }
        const int32_t best_tok  = (ranked_cnt[i] > 0) ? ranked[i][0].first : cand_ids[i * K];
        const float   best_prob = (ranked_cnt[i] > 0) ? ranked[i][0].second : 1.0f;
        uint64_t next_gs = GrammarConstraint::kInvalidState;
        if (use_grammar) {
            next_gs = grammar_->advance(cur_gstate, best_tok);
            if (next_gs == GrammarConstraint::kInvalidState) break;
        }
        primary_toks[i]    = best_tok;
        primary_probs[i]   = best_prob;
        primary_gstates[i] = next_gs;
        if (out_draft) out_draft[i] = best_tok;
        prev_tok   = best_tok;
        cur_gstate = next_gs;
        primary_valid_len = i + 1u;
    }

    if (out_tree) {
        const int32_t cap_nodes = std::clamp<int32_t>(max_tree_nodes, 1, DraftTree::kMaxNodes);

        if (caddtree_enabled_ && cap_nodes >= 2) {
            struct HeapNode {
                float    path_prob;
                float    edge_prob;
                int32_t  parent;
                uint32_t depth_pos;
                int32_t  tok;
                uint64_t gstate;
                bool operator<(const HeapNode& o) const noexcept { return path_prob < o.path_prob; }
            };

            DraftTree ct{};
            float path_probs[DraftTree::kMaxNodes] = {};
            ct.num_nodes          = 1;
            ct.token_ids[0]       = anchor_tok;
            ct.parent_idx[0]      = -1;
            ct.draft_probs[0]     = 1.0f;
            ct.has_grammar_states = use_grammar;
            ct.grammar_states[0]  = use_grammar ? grammar_state_ : GrammarConstraint::kInvalidState;
            path_probs[0]         = 1.0f;

            const char* env_br = std::getenv("STRIX_CADDTREE_BRANCH");
            const bool allow_branch = (env_br && (env_br[0] == '1' || env_br[0] == 't' || env_br[0] == 'T' ||
                                                  env_br[0] == 'y' || env_br[0] == 'Y'));

            if (!allow_branch) {
                float cp = 1.0f;
                for (uint32_t i = 0; i < primary_valid_len && ct.num_nodes < cap_nodes; ++i) {
                    const int32_t idx = ct.num_nodes++;
                    ct.token_ids[idx]      = primary_toks[i];
                    ct.parent_idx[idx]     = static_cast<int32_t>(i);
                    ct.draft_probs[idx]    = primary_probs[i];
                    ct.grammar_states[idx] = primary_gstates[i];
                    cp *= primary_probs[i];
                    path_probs[idx]        = cp;
                }
            } else {
                std::priority_queue<HeapNode> pq;
                for (int32_t r = 0; r < ranked_cnt[0]; ++r) {
                    const int32_t tok = ranked[0][r].first;
                    const uint64_t gs = use_grammar ? grammar_->advance(grammar_state_, tok) : GrammarConstraint::kInvalidState;
                    if (use_grammar && gs == GrammarConstraint::kInvalidState) continue;
                    const float ep = ranked[0][r].second;
                    pq.push({ep, ep, 0, 0u, tok, gs});
                }
                std::pair<int32_t, float> sub[32];
                int32_t sub_cnt = 0;
                while (ct.num_nodes < cap_nodes && !pq.empty()) {
                    const HeapNode cur = pq.top();
                    pq.pop();
                    const int32_t idx = ct.num_nodes++;
                    ct.token_ids[idx]      = cur.tok;
                    ct.parent_idx[idx]     = cur.parent;
                    ct.draft_probs[idx]    = cur.edge_prob;
                    ct.grammar_states[idx] = cur.gstate;
                    path_probs[idx]        = cur.path_prob;
                    if (cur.depth_pos + 1u < n_draft) {
                        const uint32_t nd = cur.depth_pos + 1u;
                        score_step(nd, cur.tok, cur.gstate, sub, sub_cnt);
                        for (int32_t r = 0; r < sub_cnt; ++r) {
                            const int32_t ntok = sub[r].first;
                            const uint64_t ngs = use_grammar ? grammar_->advance(cur.gstate, ntok) : GrammarConstraint::kInvalidState;
                            if (use_grammar && ngs == GrammarConstraint::kInvalidState) continue;
                            const float ep = sub[r].second;
                            pq.push({cur.path_prob * ep, ep, idx, nd, ntok, ngs});
                        }
                    }
                }
            }

            const double draft_ms_now = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - draft_t0).count();
            if (std::isfinite(draft_ms_now) && draft_ms_now >= 0.2 && draft_ms_now <= 500.0) {
                ewma_draft_ms_ = 0.80 * ewma_draft_ms_ + 0.20 * draft_ms_now;
            }

            double round_costs[DraftTree::kMaxNodes + 1] = {};
            for (int32_t n = 1; n <= ct.num_nodes; ++n) {
                round_costs[n] = estimate_round_cost_ms(n);
            }
            const int32_t best_n = select_caddtree_budget(
                path_probs, ct.num_nodes, round_costs, /*min_nodes=*/1, ct.num_nodes, caddtree_alpha_);
            *out_tree = ct;
            out_tree->num_nodes = best_n;
        } else {
            out_tree->num_nodes          = 1;
            out_tree->token_ids[0]       = anchor_tok;
            out_tree->parent_idx[0]      = -1;
            out_tree->draft_probs[0]     = 1.0f;
            out_tree->has_grammar_states = use_grammar;
            out_tree->grammar_states[0]  = use_grammar ? grammar_state_ : GrammarConstraint::kInvalidState;

            for (uint32_t i = 0; i < primary_valid_len && out_tree->num_nodes < cap_nodes; ++i) {
                const int32_t idx = out_tree->num_nodes++;
                out_tree->token_ids[idx]      = primary_toks[i];
                out_tree->parent_idx[idx]     = static_cast<int32_t>(i);
                out_tree->draft_probs[idx]    = primary_probs[i];
                out_tree->grammar_states[idx] = primary_gstates[i];
            }

            if (cap_nodes > static_cast<int32_t>(n_draft) + 1) {
                struct HeapNode {
                    float    path_prob;
                    float    edge_prob;
                    int32_t  parent;
                    uint32_t depth_pos;
                    int32_t  tok;
                    uint64_t gstate;
                    bool operator<(const HeapNode& o) const noexcept { return path_prob < o.path_prob; }
                };
                DraftTree ct{};
                ct.num_nodes          = 1;
                ct.token_ids[0]       = anchor_tok;
                ct.parent_idx[0]      = -1;
                ct.draft_probs[0]     = 1.0f;
                ct.has_grammar_states = use_grammar;
                ct.grammar_states[0]  = use_grammar ? grammar_state_ : GrammarConstraint::kInvalidState;
                std::priority_queue<HeapNode> pq;
                for (int32_t r = 0; r < ranked_cnt[0]; ++r) {
                    const int32_t tok = ranked[0][r].first;
                    const uint64_t gs = use_grammar ? grammar_->advance(grammar_state_, tok) : GrammarConstraint::kInvalidState;
                    if (use_grammar && gs == GrammarConstraint::kInvalidState) continue;
                    const float ep = ranked[0][r].second;
                    pq.push({ep, ep, 0, 0u, tok, gs});
                }
                std::pair<int32_t, float> sub[32];
                int32_t sub_cnt = 0;
                while (ct.num_nodes < cap_nodes && !pq.empty()) {
                    const HeapNode cur = pq.top();
                    pq.pop();
                    const int32_t idx = ct.num_nodes++;
                    ct.token_ids[idx]      = cur.tok;
                    ct.parent_idx[idx]     = cur.parent;
                    ct.draft_probs[idx]    = cur.edge_prob;
                    ct.grammar_states[idx] = cur.gstate;
                    if (cur.depth_pos + 1u < n_draft) {
                        const uint32_t nd = cur.depth_pos + 1u;
                        score_step(nd, cur.tok, cur.gstate, sub, sub_cnt);
                        for (int32_t r = 0; r < sub_cnt; ++r) {
                            const int32_t ntok = sub[r].first;
                            const uint64_t ngs = use_grammar ? grammar_->advance(cur.gstate, ntok) : GrammarConstraint::kInvalidState;
                            if (use_grammar && ngs == GrammarConstraint::kInvalidState) continue;
                            const float ep = sub[r].second;
                            pq.push({cur.path_prob * ep, ep, idx, nd, ntok, ngs});
                        }
                    }
                }
                *out_tree = ct;
            }
        }

        if (!out_tree->rebuild_masks()) {
            return false;
        }
        last_tree_     = *out_tree;
        has_last_tree_ = true;
    }

    return true;
#endif
}

size_t DFlash2Drafter::kv_backup_bytes() const {
    if (!loaded_) return 0;
    return static_cast<size_t>(n_layers_) * 2u * static_cast<size_t>(sliding_window_)
         * static_cast<size_t>(n_kv_heads_) * static_cast<size_t>(head_dim_) * sizeof(float);
}

void DFlash2Drafter::cmd_backup_kv(VkCommandBuffer cb, uint64_t dst_bda) {
#if !STRIX_HAS_VULKAN
    (void)cb; (void)dst_bda;
#else
    if (!loaded_) return;
    const uint32_t layer_floats = static_cast<uint32_t>(sliding_window_ * n_kv_heads_ * head_dim_);
    uint64_t off = 0;
    for (int32_t i = 0; i < n_layers_; ++i) {
        vk_->cmd_copy_f32(cb, kv_k_[i].bda, dst_bda + off, layer_floats);
        off += static_cast<uint64_t>(layer_floats) * sizeof(float);
        vk_->cmd_copy_f32(cb, kv_v_[i].bda, dst_bda + off, layer_floats);
        off += static_cast<uint64_t>(layer_floats) * sizeof(float);
    }
#endif
}

void DFlash2Drafter::cmd_restore_kv(VkCommandBuffer cb, uint64_t src_bda) {
#if !STRIX_HAS_VULKAN
    (void)cb; (void)src_bda;
#else
    if (!loaded_) return;
    const uint32_t layer_floats = static_cast<uint32_t>(sliding_window_ * n_kv_heads_ * head_dim_);
    uint64_t off = 0;
    for (int32_t i = 0; i < n_layers_; ++i) {
        vk_->cmd_copy_f32(cb, src_bda + off, kv_k_[i].bda, layer_floats);
        off += static_cast<uint64_t>(layer_floats) * sizeof(float);
        vk_->cmd_copy_f32(cb, src_bda + off, kv_v_[i].bda, layer_floats);
        off += static_cast<uint64_t>(layer_floats) * sizeof(float);
    }
#endif
}

} // namespace strix
