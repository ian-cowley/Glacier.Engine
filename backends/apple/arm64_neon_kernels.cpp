#include "arm64_neon_kernels.h"

#if defined(__aarch64__)
#include <arm_neon.h>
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
#include <sys/mman.h>
#include <unistd.h>
#endif

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <limits>
#include <mutex>
#include <numeric>
#include <thread>
#include <vector>

namespace strix::neon {

namespace {

// ============================================================================
// Portable Worker Pool (macOS Darwin / Linux / Windows MSVC compatible)
// ============================================================================
class NeonSpinPool {
public:
    static constexpr int kMaxThreads = 12;

    static NeonSpinPool& instance() {
        static NeonSpinPool pool;
        return pool;
    }

    template <typename Fn>
    void parallel_for(int requested_threads, Fn&& fn) noexcept {
        const int n_threads = std::min(requested_threads, pool_threads_);
        if (n_threads <= 1) {
            fn(0, 1);
            return;
        }

        std::unique_lock<std::mutex> dispatch_lk(dispatch_mutex_);
        auto thunk = +[](int tid, int nt, void* p) {
            (*static_cast<Fn*>(p))(tid, nt);
        };
        {
            std::lock_guard<std::mutex> lk(mu_);
            fn_ = thunk;
            ctx_ = &fn;
            active_nt_ = n_threads;
            remaining_.store(n_threads - 1, std::memory_order_release);
            ++gen_;
        }
        cv_work_.notify_all();

        fn(0, n_threads);

        if (remaining_.load(std::memory_order_acquire) > 0) {
            std::unique_lock<std::mutex> lk(done_mu_);
            cv_done_.wait(lk, [&]() {
                return remaining_.load(std::memory_order_acquire) == 0;
            });
        }
        fn_ = nullptr;
        ctx_ = nullptr;
    }

private:
    NeonSpinPool() {
        const unsigned hw = std::thread::hardware_concurrency();
        pool_threads_ = hw > 0 ? std::min<int>(static_cast<int>(hw), kMaxThreads) : 4;
        for (int w = 1; w < pool_threads_; ++w) {
            workers_[w] = std::thread([this, w]() { worker_loop(w); });
        }
    }

    ~NeonSpinPool() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
            ++gen_;
        }
        cv_work_.notify_all();
        for (int w = 1; w < pool_threads_; ++w) {
            if (workers_[w].joinable()) workers_[w].join();
        }
    }

    void worker_loop(int tid) noexcept {
        uint64_t seen = 0;
        for (;;) {
            void (*f)(int, int, void*) = nullptr;
            void* c = nullptr;
            int nt = 1;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_work_.wait(lk, [&]() { return stop_ || gen_ != seen; });
                if (stop_) return;
                seen = gen_;
                if (tid >= active_nt_) continue;
                f = fn_;
                c = ctx_;
                nt = active_nt_;
            }
            if (f) f(tid, nt, c);
            if (remaining_.fetch_sub(1, std::memory_order_acq_rel) == 1) {
                std::lock_guard<std::mutex> dlk(done_mu_);
                cv_done_.notify_one();
            }
        }
    }

    int pool_threads_ = 4;
    std::mutex dispatch_mutex_;
    std::mutex mu_;
    std::mutex done_mu_;
    std::condition_variable cv_work_;
    std::condition_variable cv_done_;
    bool stop_ = false;
    uint64_t gen_ = 0;
    int active_nt_ = 1;
    std::atomic<int> remaining_{0};
    void (*fn_)(int, int, void*) = nullptr;
    void* ctx_ = nullptr;
    std::thread workers_[kMaxThreads]{};
};

#ifdef _WIN32
struct NeonMemRangeEntry {
    void*  VirtualAddress;
    size_t NumberOfBytes;
};
using PrefetchVirtualMemoryFn = BOOL (WINAPI*)(HANDLE, ULONG_PTR, NeonMemRangeEntry*, ULONG);

static inline void win32_prefetch_pages(const uint8_t* table_base,
                                        const int64_t* row_ids,
                                        int32_t n_heads,
                                        size_t row_bytes) noexcept {
    static const PrefetchVirtualMemoryFn pfn = []() -> PrefetchVirtualMemoryFn {
        HMODULE k32 = GetModuleHandleW(L"kernel32.dll");
        if (!k32) return nullptr;
        return reinterpret_cast<PrefetchVirtualMemoryFn>(
            GetProcAddress(k32, "PrefetchVirtualMemory"));
    }();
    if (!pfn) return;

    NeonMemRangeEntry stack_entries[64];
    std::vector<NeonMemRangeEntry> heap_entries;
    NeonMemRangeEntry* entries = stack_entries;
    if (n_heads > 64) {
        heap_entries.resize(static_cast<size_t>(n_heads));
        entries = heap_entries.data();
    }

    ULONG_PTR count = 0;
    for (int32_t h = 0; h < n_heads; ++h) {
        if (row_ids[h] < 0) continue;
        const uintptr_t raw = reinterpret_cast<uintptr_t>(
            table_base + static_cast<size_t>(row_ids[h]) * row_bytes);
        const uintptr_t aligned = raw & ~static_cast<uintptr_t>(4095);
        const size_t len = ((raw + row_bytes - aligned) + 4095) & ~static_cast<size_t>(4095);
        entries[count].VirtualAddress = reinterpret_cast<void*>(aligned);
        entries[count].NumberOfBytes  = len;
        ++count;
    }
    if (count > 0) {
        pfn(GetCurrentProcess(), count, entries, 0);
    }
}
#endif

static inline float fp16_to_fp32(uint16_t h) noexcept {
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
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

static inline float bf16_to_fp32(uint16_t b) noexcept {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

static inline float fp8_e4m3fn_to_fp32_scalar(uint8_t b) noexcept {
    const uint32_t sign = static_cast<uint32_t>(b & 0x80u) << 24;
    const uint32_t u    = static_cast<uint32_t>(b & 0x7Fu);
    if (u == 0x7Fu) return 0.0f;
    if (u < 8u) {
        const float mag = static_cast<float>(u) * (1.0f / 512.0f);
        return sign ? -mag : mag;
    }
    const uint32_t bits = sign | ((u << 20) + (120u << 23));
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(float));
    return f;
}

// ============================================================================
// Exact GGML packed block definitions
// ============================================================================
#ifdef _MSC_VER
#pragma pack(push, 1)
#define NEON_PACKED
#else
#define NEON_PACKED __attribute__((packed))
#endif

struct NEON_PACKED BlockQ8_0 {
    uint16_t d;
    int8_t   qs[32];
};
static_assert(sizeof(BlockQ8_0) == 34);

struct NEON_PACKED BlockQ4_0 {
    uint16_t d;
    uint8_t  qs[16];
};
static_assert(sizeof(BlockQ4_0) == 18);

struct NEON_PACKED BlockIQ4_NL {
    uint16_t d;
    uint8_t  qs[16];
};
static_assert(sizeof(BlockIQ4_NL) == 18);

struct NEON_PACKED BlockQ2_K {
    uint8_t  scales[16];
    uint8_t  qs[64];
    uint16_t d;
    uint16_t dmin;
};
static_assert(sizeof(BlockQ2_K) == 84);

struct NEON_PACKED BlockQ3_K {
    uint8_t  hmask[32];
    uint8_t  qs[64];
    uint8_t  scales[12];
    uint16_t d;
};
static_assert(sizeof(BlockQ3_K) == 110);

struct NEON_PACKED BlockQ4_K {
    uint16_t d;
    uint16_t dmin;
    uint8_t  scales[12];
    uint8_t  qs[128];
};
static_assert(sizeof(BlockQ4_K) == 144);

struct NEON_PACKED BlockQ5_K {
    uint16_t d;
    uint16_t dmin;
    uint8_t  scales[12];
    uint8_t  qh[32];
    uint8_t  qs[128];
};
static_assert(sizeof(BlockQ5_K) == 176);

struct NEON_PACKED BlockQ6_K {
    uint8_t  ql[128];
    uint8_t  qh[64];
    int8_t   scales[16];
    uint16_t d;
};
static_assert(sizeof(BlockQ6_K) == 210);

#ifdef _MSC_VER
#pragma pack(pop)
#endif

struct alignas(64) BlockQ8_K_Act {
    int8_t  qs[256];
    float   d;
    int16_t bsums[16];
};

struct alignas(64) BlockQ8_1_256 {
    int8_t  qs[256];
    float   d[8];
    float   s[8];
    int16_t bsums16[16];
    uint8_t _pad[32];
};
static_assert(sizeof(BlockQ8_1_256) == 384);

static constexpr int8_t KVALUES_IQ4NL[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10,
       1,   13,  25,  38,  53,  69,  89, 113
};

static inline void get_scale_min_k4(int j, const uint8_t* q, uint8_t& d, uint8_t& m) noexcept {
    if (j < 4) {
        d = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        d = static_cast<uint8_t>((q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4));
        m = static_cast<uint8_t>((q[j + 4] >> 4)   | ((q[j] >> 6) << 4));
    }
}

static inline float silu_f32(float x) noexcept {
    return x / (1.0f + std::exp(-x));
}

// Exact Gemma 4 GeLU-tanh formula matching QuantKernels.Ops.cs & avx512_kernels.cpp
static inline float gelu_tanh_f32(float g) noexcept {
    const float z = -1.5957691216f * g * (1.0f + 0.044715f * g * g);
    if (z > 15.0f) return 0.0f;
    if (z < -15.0f) return g;
    return g / (1.0f + std::exp(z));
}

// ============================================================================
// NEON / Scalar Dequantization Helpers
// ============================================================================
static inline void dequant_q8_0_row(const uint8_t* row_ptr, int32_t dim, float* dst, float scale) noexcept {
    const int32_t nb = dim / 32;
#if defined(__aarch64__)
    for (int32_t b = 0; b < nb; ++b) {
        const auto* blk = reinterpret_cast<const BlockQ8_0*>(row_ptr + static_cast<size_t>(b) * 34);
        const float32x4_t vs = vdupq_n_f32(fp16_to_fp32(blk->d) * scale);
        const int8x16_t q0 = vld1q_s8(blk->qs + 0);
        const int8x16_t q1 = vld1q_s8(blk->qs + 16);
        const int16x8_t l0 = vmovl_s8(vget_low_s8(q0));
        const int16x8_t h0 = vmovl_s8(vget_high_s8(q0));
        const int16x8_t l1 = vmovl_s8(vget_low_s8(q1));
        const int16x8_t h1 = vmovl_s8(vget_high_s8(q1));
        vst1q_f32(dst + b * 32 +  0, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(l0))), vs));
        vst1q_f32(dst + b * 32 +  4, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(l0))), vs));
        vst1q_f32(dst + b * 32 +  8, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(h0))), vs));
        vst1q_f32(dst + b * 32 + 12, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(h0))), vs));
        vst1q_f32(dst + b * 32 + 16, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(l1))), vs));
        vst1q_f32(dst + b * 32 + 20, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(l1))), vs));
        vst1q_f32(dst + b * 32 + 24, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(h1))), vs));
        vst1q_f32(dst + b * 32 + 28, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(h1))), vs));
    }
#else
    for (int32_t b = 0; b < nb; ++b) {
        const auto* blk = reinterpret_cast<const BlockQ8_0*>(row_ptr + static_cast<size_t>(b) * 34);
        const float s = fp16_to_fp32(blk->d) * scale;
        for (int l = 0; l < 32; ++l) {
            dst[b * 32 + l] = static_cast<float>(blk->qs[l]) * s;
        }
    }
#endif
}

static inline void dequant_fp8_e4m3_row(const uint8_t* row_ptr, int32_t dim, float* dst, float scale) noexcept {
#if defined(__aarch64__)
    const uint32x4_t v_mask7f   = vdupq_n_u32(0x7Fu);
    const uint32x4_t v_mask80   = vdupq_n_u32(0x80u);
    const uint32x4_t v_8        = vdupq_n_u32(8u);
    const uint32x4_t v_nan      = vdupq_n_u32(0x7Fu);
    const uint32x4_t v_exp_bias = vdupq_n_u32(120u << 23);
    const float32x4_t v_scale    = vdupq_n_f32(scale);
    const float32x4_t v_subscale = vdupq_n_f32(scale * (1.0f / 512.0f));

    int32_t i = 0;
    for (; i + 16 <= dim; i += 16) {
        const uint8x16_t raw = vld1q_u8(row_ptr + i);
        const uint16x8_t raw_lo = vmovl_u8(vget_low_u8(raw));
        const uint16x8_t raw_hi = vmovl_u8(vget_high_u8(raw));
        const uint32x4_t chunks[4] = {
            vmovl_u16(vget_low_u16(raw_lo)),
            vmovl_u16(vget_high_u16(raw_lo)),
            vmovl_u16(vget_low_u16(raw_hi)),
            vmovl_u16(vget_high_u16(raw_hi))
        };
        for (int c = 0; c < 4; ++c) {
            const uint32x4_t b    = chunks[c];
            const uint32x4_t u    = vandq_u32(b, v_mask7f);
            const uint32x4_t sign = vshlq_n_u32(vandq_u32(b, v_mask80), 24);
            const uint32x4_t k_sub = vcltq_u32(u, v_8);
            const uint32x4_t k_ok  = vmvnq_u32(vceqq_u32(u, v_nan));

            const uint32x4_t norm_bits = vaddq_u32(vshlq_n_u32(u, 20), v_exp_bias);
            const float32x4_t norm_mag = vmulq_f32(vreinterpretq_f32_u32(norm_bits), v_scale);
            const float32x4_t sub_mag  = vmulq_f32(vcvtq_f32_u32(u), v_subscale);
            const float32x4_t mag      = vbslq_f32(k_sub, sub_mag, norm_mag);
            const uint32x4_t signed_i  = veorq_u32(vreinterpretq_u32_f32(mag), sign);
            const uint32x4_t out_u     = vandq_u32(signed_i, k_ok);
            vst1q_f32(dst + i + c * 4, vreinterpretq_f32_u32(out_u));
        }
    }
    for (; i < dim; ++i) {
        dst[i] = fp8_e4m3fn_to_fp32_scalar(row_ptr[i]) * scale;
    }
#else
    for (int32_t i = 0; i < dim; ++i) {
        dst[i] = fp8_e4m3fn_to_fp32_scalar(row_ptr[i]) * scale;
    }
#endif
}

// ============================================================================
// Activation F32 -> Q8_K & Q8_1_256 quantization
// ============================================================================
static inline void quantize_f32_to_q8_k(const float* x, BlockQ8_K_Act* out, int32_t K) noexcept {
    const int32_t nb = K / 256;
#if defined(__aarch64__)
    const int32x4_t v_min = vdupq_n_s32(-127);
    const int32x4_t v_max = vdupq_n_s32(127);
    for (int32_t b = 0; b < nb; ++b) {
        const float* xb = x + b * 256;
        float32x4_t amax_v = vdupq_n_f32(0.0f);
        for (int i = 0; i < 256; i += 4) {
            amax_v = vmaxq_f32(amax_v, vabsq_f32(vld1q_f32(xb + i)));
        }
        const float amax = vmaxvq_f32(amax_v);
        const float d = amax / 127.0f;
        const float id = (d > 0.0f) ? (1.0f / d) : 0.0f;
        out[b].d = d;
        const float32x4_t vid = vdupq_n_f32(id);

        for (int g = 0; g < 16; ++g) {
            const float* xg = xb + g * 16;
            int32x4_t i0 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xg +  0), vid));
            int32x4_t i1 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xg +  4), vid));
            int32x4_t i2 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xg +  8), vid));
            int32x4_t i3 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xg + 12), vid));
            i0 = vmaxq_s32(v_min, vminq_s32(v_max, i0));
            i1 = vmaxq_s32(v_min, vminq_s32(v_max, i1));
            i2 = vmaxq_s32(v_min, vminq_s32(v_max, i2));
            i3 = vmaxq_s32(v_min, vminq_s32(v_max, i3));
            const int32_t bsum = vaddvq_s32(vaddq_s32(vaddq_s32(i0, i1), vaddq_s32(i2, i3)));
            out[b].bsums[g] = static_cast<int16_t>(bsum);
            const int16x8_t p01 = vcombine_s16(vqmovn_s32(i0), vqmovn_s32(i1));
            const int16x8_t p23 = vcombine_s16(vqmovn_s32(i2), vqmovn_s32(i3));
            vst1q_s8(out[b].qs + g * 16, vcombine_s8(vqmovn_s16(p01), vqmovn_s16(p23)));
        }
    }
#else
    for (int32_t b = 0; b < nb; ++b) {
        const float* xb = x + b * 256;
        float amax = 0.0f;
        for (int i = 0; i < 256; ++i) {
            const float a = std::fabs(xb[i]);
            if (a > amax) amax = a;
        }
        const float d = amax / 127.0f;
        const float id = (d > 0.0f) ? (1.0f / d) : 0.0f;
        out[b].d = d;
        for (int g = 0; g < 16; ++g) {
            int32_t bsum = 0;
            for (int l = 0; l < 16; ++l) {
                int32_t q = static_cast<int32_t>(std::nearbyintf(xb[g * 16 + l] * id));
                q = std::max(-127, std::min(127, q));
                out[b].qs[g * 16 + l] = static_cast<int8_t>(q);
                bsum += q;
            }
            out[b].bsums[g] = static_cast<int16_t>(bsum);
        }
    }
#endif
}

static inline void quantize_sub32_to_q8_1(const float* x32,
                                          int8_t* qs32,
                                          float* out_d,
                                          float* out_s,
                                          int16_t* out_bsum16) noexcept {
#if defined(__aarch64__)
    const int32x4_t v_min = vdupq_n_s32(-127);
    const int32x4_t v_max = vdupq_n_s32(127);
    float32x4_t am = vdupq_n_f32(0.0f);
    float32x4_t sm = vdupq_n_f32(0.0f);
    float32x4_t xv[8];
    for (int k = 0; k < 8; ++k) {
        xv[k] = vld1q_f32(x32 + k * 4);
        am = vmaxq_f32(am, vabsq_f32(xv[k]));
        sm = vaddq_f32(sm, xv[k]);
    }
    const float amax = vmaxvq_f32(am);
    const float fsum = vaddvq_f32(sm);
    const float d = amax / 127.0f;
    const float id = (d > 0.0f) ? (1.0f / d) : 0.0f;
    const float32x4_t vid = vdupq_n_f32(id);
    *out_d = d;
    *out_s = fsum;

    for (int h = 0; h < 2; ++h) {
        int32x4_t i0 = vmaxq_s32(v_min, vminq_s32(v_max, vcvtnq_s32_f32(vmulq_f32(xv[h * 4 + 0], vid))));
        int32x4_t i1 = vmaxq_s32(v_min, vminq_s32(v_max, vcvtnq_s32_f32(vmulq_f32(xv[h * 4 + 1], vid))));
        int32x4_t i2 = vmaxq_s32(v_min, vminq_s32(v_max, vcvtnq_s32_f32(vmulq_f32(xv[h * 4 + 2], vid))));
        int32x4_t i3 = vmaxq_s32(v_min, vminq_s32(v_max, vcvtnq_s32_f32(vmulq_f32(xv[h * 4 + 3], vid))));
        out_bsum16[h] = static_cast<int16_t>(vaddvq_s32(vaddq_s32(vaddq_s32(i0, i1), vaddq_s32(i2, i3))));
        const int16x8_t p01 = vcombine_s16(vqmovn_s32(i0), vqmovn_s32(i1));
        const int16x8_t p23 = vcombine_s16(vqmovn_s32(i2), vqmovn_s32(i3));
        vst1q_s8(qs32 + h * 16, vcombine_s8(vqmovn_s16(p01), vqmovn_s16(p23)));
    }
#else
    float amax = 0.0f;
    float fsum = 0.0f;
    for (int i = 0; i < 32; ++i) {
        const float v = x32[i];
        fsum += v;
        const float a = std::fabs(v);
        if (a > amax) amax = a;
    }
    const float d = amax / 127.0f;
    const float id = (d > 0.0f) ? (1.0f / d) : 0.0f;
    *out_d = d;
    *out_s = fsum;
    for (int h = 0; h < 2; ++h) {
        int32_t bs = 0;
        for (int l = 0; l < 16; ++l) {
            int32_t q = static_cast<int32_t>(std::nearbyintf(x32[h * 16 + l] * id));
            q = std::max(-127, std::min(127, q));
            qs32[h * 16 + l] = static_cast<int8_t>(q);
            bs += q;
        }
        out_bsum16[h] = static_cast<int16_t>(bs);
    }
#endif
}

static inline void quantize_f32_to_q8_1_256(const float* x, BlockQ8_1_256* out, int32_t K) noexcept {
    const int32_t nb = K / 256;
    for (int32_t b = 0; b < nb; ++b) {
        const float* xb = x + b * 256;
        for (int s = 0; s < 8; ++s) {
            quantize_sub32_to_q8_1(xb + s * 32,
                                   out[b].qs + s * 32,
                                   &out[b].d[s],
                                   &out[b].s[s],
                                   &out[b].bsums16[s * 2]);
        }
    }
}

static inline void fwht_f32_inplace(float* d, int32_t n) noexcept {
    for (int32_t stride = 1; stride < n; stride <<= 1) {
        const int32_t step = stride << 1;
        for (int32_t base = 0; base < n; base += step) {
            int32_t j = 0;
#if defined(__aarch64__)
            for (; j + 4 <= stride; j += 4) {
                const float32x4_t a = vld1q_f32(d + base + j);
                const float32x4_t b = vld1q_f32(d + base + j + stride);
                vst1q_f32(d + base + j,          vaddq_f32(a, b));
                vst1q_f32(d + base + j + stride, vsubq_f32(a, b));
            }
#endif
            for (; j < stride; ++j) {
                const float a = d[base + j];
                const float b = d[base + j + stride];
                d[base + j]          = a + b;
                d[base + j + stride] = a - b;
            }
        }
    }
    const float scale = 1.0f / std::sqrt(static_cast<float>(n));
    int32_t i = 0;
#if defined(__aarch64__)
    const float32x4_t vs = vdupq_n_f32(scale);
    for (; i + 4 <= n; i += 4) {
        vst1q_f32(d + i, vmulq_f32(vld1q_f32(d + i), vs));
    }
#endif
    for (; i < n; ++i) d[i] *= scale;
}

#if defined(__aarch64__)
// Helper: 16-byte signed int8 dot product accumulated into int32x4_t.
static inline int32x4_t neon_dot_s8x16(int32x4_t acc, int8x16_t a, int8x16_t b) noexcept {
#if defined(__ARM_FEATURE_DOTPROD)
    return vdotq_s32(acc, a, b);
#else
    const int16x8_t p0 = vmull_s8(vget_low_s8(a), vget_low_s8(b));
    const int16x8_t p1 = vmull_s8(vget_high_s8(a), vget_high_s8(b));
    acc = vpadalq_s16(acc, p0);
    acc = vpadalq_s16(acc, p1);
    return acc;
#endif
}
#endif

static inline float dot_q4_k_1row(const BlockQ4_K* w, const BlockQ8_K_Act* x, int32_t nb) noexcept {
#if defined(__aarch64__)
    float acc = 0.0f;
    const uint8x16_t m0f = vdupq_n_u8(0x0F);
    for (int32_t b = 0; b < nb; ++b) {
        const BlockQ4_K& blk = w[b];
        uint8_t sc[8], mn[8];
        for (int j = 0; j < 8; ++j) get_scale_min_k4(j, blk.scales, sc[j], mn[j]);
        int32_t m_dot = 0;
        for (int s = 0; s < 8; ++s) {
            m_dot += static_cast<int32_t>(mn[s]) *
                     (static_cast<int32_t>(x[b].bsums[2 * s]) + static_cast<int32_t>(x[b].bsums[2 * s + 1]));
        }
        int32_t sumi = 0;
        for (int j = 0; j < 4; ++j) {
            const uint8x16_t q0 = vld1q_u8(blk.qs + j * 32 + 0);
            const uint8x16_t q1 = vld1q_u8(blk.qs + j * 32 + 16);
            int32x4_t s_lo = vdupq_n_s32(0);
            int32x4_t s_hi = vdupq_n_s32(0);
            s_lo = neon_dot_s8x16(s_lo, vreinterpretq_s8_u8(vandq_u8(q0, m0f)), vld1q_s8(x[b].qs + j * 64 +  0));
            s_lo = neon_dot_s8x16(s_lo, vreinterpretq_s8_u8(vandq_u8(q1, m0f)), vld1q_s8(x[b].qs + j * 64 + 16));
            s_hi = neon_dot_s8x16(s_hi, vreinterpretq_s8_u8(vshrq_n_u8(q0, 4)), vld1q_s8(x[b].qs + j * 64 + 32));
            s_hi = neon_dot_s8x16(s_hi, vreinterpretq_s8_u8(vshrq_n_u8(q1, 4)), vld1q_s8(x[b].qs + j * 64 + 48));
            sumi += vaddvq_s32(s_lo) * static_cast<int32_t>(sc[2 * j])
                  + vaddvq_s32(s_hi) * static_cast<int32_t>(sc[2 * j + 1]);
        }
        const float dd = fp16_to_fp32(blk.d) * x[b].d;
        const float dm = fp16_to_fp32(blk.dmin) * x[b].d;
        acc += dd * static_cast<float>(sumi) - dm * static_cast<float>(m_dot);
    }
    return acc;
#else
    float acc = 0.0f;
    for (int32_t b = 0; b < nb; ++b) {
        const BlockQ4_K& blk = w[b];
        uint8_t sc[8], mn[8];
        for (int j = 0; j < 8; ++j) get_scale_min_k4(j, blk.scales, sc[j], mn[j]);
        int32_t m_dot = 0;
        for (int s = 0; s < 8; ++s) {
            m_dot += static_cast<int32_t>(mn[s]) *
                     (static_cast<int32_t>(x[b].bsums[2 * s]) + static_cast<int32_t>(x[b].bsums[2 * s + 1]));
        }
        int32_t sumi = 0;
        for (int j = 0; j < 4; ++j) {
            int32_t d_lo = 0, d_hi = 0;
            for (int l = 0; l < 32; ++l) {
                const uint8_t q = blk.qs[j * 32 + l];
                d_lo += static_cast<int32_t>(q & 0x0F) * static_cast<int32_t>(x[b].qs[j * 64 + l]);
                d_hi += static_cast<int32_t>(q >> 4)   * static_cast<int32_t>(x[b].qs[j * 64 + 32 + l]);
            }
            sumi += d_lo * static_cast<int32_t>(sc[2 * j]) + d_hi * static_cast<int32_t>(sc[2 * j + 1]);
        }
        const float dd = fp16_to_fp32(blk.d) * x[b].d;
        const float dm = fp16_to_fp32(blk.dmin) * x[b].d;
        acc += dd * static_cast<float>(sumi) - dm * static_cast<float>(m_dot);
    }
    return acc;
#endif
}

static inline float dot_f16_f32(const uint16_t* a_f16, const float* b, int32_t n) noexcept {
#if defined(__aarch64__)
    float32x4_t acc0 = vdupq_n_f32(0.0f);
    float32x4_t acc1 = vdupq_n_f32(0.0f);
    int32_t i = 0;
    for (; i + 8 <= n; i += 8) {
        const float32x4_t a0 = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(a_f16 + i + 0)));
        const float32x4_t a1 = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(a_f16 + i + 4)));
        acc0 = vfmaq_f32(acc0, a0, vld1q_f32(b + i + 0));
        acc1 = vfmaq_f32(acc1, a1, vld1q_f32(b + i + 4));
    }
    float sum = vaddvq_f32(vaddq_f32(acc0, acc1));
    for (; i < n; ++i) sum += fp16_to_fp32(a_f16[i]) * b[i];
    return sum;
#else
    float sum = 0.0f;
    for (int32_t i = 0; i < n; ++i) sum += fp16_to_fp32(a_f16[i]) * b[i];
    return sum;
#endif
}

static inline uint64_t xorshift64star(uint64_t* state) noexcept {
    uint64_t x = *state;
    if (x == 0) x = 0x9E3779B97F4A7C15ULL;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *state = x;
    return x * 0x2545F4914F6CDD1DULL;
}

static constexpr int8_t TMAC_LEVELS_2B[4] = {-3, -1, 1, 3};

static inline void build_lut3_i8(float a0, float a1, float a2, float inv_scale, int8_t lut[64]) noexcept {
    const float s0 = a0 * inv_scale, s1 = a1 * inv_scale, s2 = a2 * inv_scale;
    float p01[16];
    for (int q1 = 0; q1 < 4; ++q1) {
        for (int q0 = 0; q0 < 4; ++q0) {
            p01[q1 * 4 + q0] = TMAC_LEVELS_2B[q0] * s0 + TMAC_LEVELS_2B[q1] * s1;
        }
    }
    for (int q2 = 0; q2 < 4; ++q2) {
        const float off = static_cast<float>(TMAC_LEVELS_2B[q2]) * s2;
        for (int j = 0; j < 16; ++j) {
            int32_t v = static_cast<int32_t>(std::nearbyintf(p01[j] + off));
            v = std::max(-31, std::min(31, v));
            lut[q2 * 16 + j] = static_cast<int8_t>(v);
        }
    }
}

struct alignas(64) TMacActGroup96 {
    int8_t lut[32][64];
    float  scale[8];
};

// ============================================================================
// Multi-row x Multi-token Quantized Dot Kernels over BlockQ8_1_256
// ============================================================================
template <int NR, int NT>
static inline void dot_q4_k_nr_nt(const BlockQ4_K* const (&w)[NR],
                                  const BlockQ8_1_256* const (&x)[NT],
                                  int32_t nb,
                                  float (&out)[NR][NT]) noexcept {
    for (int r = 0; r < NR; ++r) {
        for (int t = 0; t < NT; ++t) out[r][t] = 0.0f;
    }
#if defined(__aarch64__)
    const uint8x16_t m0f = vdupq_n_u8(0x0F);
    for (int32_t b = 0; b < nb; ++b) {
        for (int r = 0; r < NR; ++r) {
            const BlockQ4_K& blk = w[r][b];
            const float d  = fp16_to_fp32(blk.d);
            const float dm = fp16_to_fp32(blk.dmin);
            for (int j = 0; j < 4; ++j) {
                uint8_t sc0, mn0, sc1, mn1;
                get_scale_min_k4(2 * j,     blk.scales, sc0, mn0);
                get_scale_min_k4(2 * j + 1, blk.scales, sc1, mn1);
                const float d0 = d * static_cast<float>(sc0);
                const float d1 = d * static_cast<float>(sc1);
                const float m0 = dm * static_cast<float>(mn0);
                const float m1 = dm * static_cast<float>(mn1);
                const uint8x16_t q0 = vld1q_u8(blk.qs + j * 32 +  0);
                const uint8x16_t q1 = vld1q_u8(blk.qs + j * 32 + 16);
                const int8x16_t lo0 = vreinterpretq_s8_u8(vandq_u8(q0, m0f));
                const int8x16_t lo1 = vreinterpretq_s8_u8(vandq_u8(q1, m0f));
                const int8x16_t hi0 = vreinterpretq_s8_u8(vshrq_n_u8(q0, 4));
                const int8x16_t hi1 = vreinterpretq_s8_u8(vshrq_n_u8(q1, 4));
                for (int t = 0; t < NT; ++t) {
                    const int8_t* xq = x[t][b].qs + j * 64;
                    int32x4_t s_lo = vdupq_n_s32(0);
                    int32x4_t s_hi = vdupq_n_s32(0);
                    s_lo = neon_dot_s8x16(s_lo, lo0, vld1q_s8(xq +  0));
                    s_lo = neon_dot_s8x16(s_lo, lo1, vld1q_s8(xq + 16));
                    s_hi = neon_dot_s8x16(s_hi, hi0, vld1q_s8(xq + 32));
                    s_hi = neon_dot_s8x16(s_hi, hi1, vld1q_s8(xq + 48));
                    out[r][t] += d0 * x[t][b].d[2 * j]     * static_cast<float>(vaddvq_s32(s_lo))
                               + d1 * x[t][b].d[2 * j + 1] * static_cast<float>(vaddvq_s32(s_hi))
                               - m0 * x[t][b].s[2 * j] - m1 * x[t][b].s[2 * j + 1];
                }
            }
        }
    }
#else
    for (int32_t b = 0; b < nb; ++b) {
        for (int r = 0; r < NR; ++r) {
            const BlockQ4_K& blk = w[r][b];
            const float d  = fp16_to_fp32(blk.d);
            const float dm = fp16_to_fp32(blk.dmin);
            for (int j = 0; j < 4; ++j) {
                uint8_t sc0, mn0, sc1, mn1;
                get_scale_min_k4(2 * j,     blk.scales, sc0, mn0);
                get_scale_min_k4(2 * j + 1, blk.scales, sc1, mn1);
                const float d0 = d * static_cast<float>(sc0);
                const float d1 = d * static_cast<float>(sc1);
                const float m0 = dm * static_cast<float>(mn0);
                const float m1 = dm * static_cast<float>(mn1);
                for (int t = 0; t < NT; ++t) {
                    int32_t sum_lo = 0, sum_hi = 0;
                    for (int l = 0; l < 32; ++l) {
                        const uint8_t q = blk.qs[j * 32 + l];
                        sum_lo += static_cast<int32_t>(q & 0x0F) * static_cast<int32_t>(x[t][b].qs[j * 64 + l]);
                        sum_hi += static_cast<int32_t>(q >> 4)   * static_cast<int32_t>(x[t][b].qs[j * 64 + 32 + l]);
                    }
                    out[r][t] += d0 * x[t][b].d[2 * j]     * static_cast<float>(sum_lo)
                               + d1 * x[t][b].d[2 * j + 1] * static_cast<float>(sum_hi)
                               - m0 * x[t][b].s[2 * j] - m1 * x[t][b].s[2 * j + 1];
                }
            }
        }
    }
#endif
}

template <int NR, int NT>
static inline void dot_q5_k_nr_nt(const BlockQ5_K* const (&w)[NR],
                                  const BlockQ8_1_256* const (&x)[NT],
                                  int32_t nb,
                                  float (&out)[NR][NT]) noexcept {
    for (int r = 0; r < NR; ++r) {
        for (int t = 0; t < NT; ++t) out[r][t] = 0.0f;
    }
#if defined(__aarch64__)
    const uint8x16_t m0f  = vdupq_n_u8(0x0F);
    const uint8x16_t bit4 = vdupq_n_u8(0x10);
    for (int32_t b = 0; b < nb; ++b) {
        for (int r = 0; r < NR; ++r) {
            const BlockQ5_K& blk = w[r][b];
            const float d  = fp16_to_fp32(blk.d);
            const float dm = fp16_to_fp32(blk.dmin);
            const uint8x16_t qh0 = vld1q_u8(blk.qh +  0);
            const uint8x16_t qh1 = vld1q_u8(blk.qh + 16);
            for (int j = 0; j < 4; ++j) {
                uint8_t sc0, mn0, sc1, mn1;
                get_scale_min_k4(2 * j,     blk.scales, sc0, mn0);
                get_scale_min_k4(2 * j + 1, blk.scales, sc1, mn1);
                const float d0 = d * static_cast<float>(sc0);
                const float d1 = d * static_cast<float>(sc1);
                const float m0 = dm * static_cast<float>(mn0);
                const float m1 = dm * static_cast<float>(mn1);
                const uint8x16_t u1v = vdupq_n_u8(static_cast<uint8_t>(1u << (2 * j)));
                const uint8x16_t u2v = vdupq_n_u8(static_cast<uint8_t>(2u << (2 * j)));
                const uint8x16_t q0  = vld1q_u8(blk.qs + j * 32 +  0);
                const uint8x16_t q1  = vld1q_u8(blk.qs + j * 32 + 16);
                const int8x16_t lo0 = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(q0, m0f), vandq_u8(vtstq_u8(qh0, u1v), bit4)));
                const int8x16_t lo1 = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(q1, m0f), vandq_u8(vtstq_u8(qh1, u1v), bit4)));
                const int8x16_t hi0 = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(q0, 4), vandq_u8(vtstq_u8(qh0, u2v), bit4)));
                const int8x16_t hi1 = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(q1, 4), vandq_u8(vtstq_u8(qh1, u2v), bit4)));
                for (int t = 0; t < NT; ++t) {
                    const int8_t* xq = x[t][b].qs + j * 64;
                    int32x4_t s_lo = vdupq_n_s32(0);
                    int32x4_t s_hi = vdupq_n_s32(0);
                    s_lo = neon_dot_s8x16(s_lo, lo0, vld1q_s8(xq +  0));
                    s_lo = neon_dot_s8x16(s_lo, lo1, vld1q_s8(xq + 16));
                    s_hi = neon_dot_s8x16(s_hi, hi0, vld1q_s8(xq + 32));
                    s_hi = neon_dot_s8x16(s_hi, hi1, vld1q_s8(xq + 48));
                    out[r][t] += d0 * x[t][b].d[2 * j]     * static_cast<float>(vaddvq_s32(s_lo))
                               + d1 * x[t][b].d[2 * j + 1] * static_cast<float>(vaddvq_s32(s_hi))
                               - m0 * x[t][b].s[2 * j] - m1 * x[t][b].s[2 * j + 1];
                }
            }
        }
    }
#else
    for (int32_t b = 0; b < nb; ++b) {
        for (int r = 0; r < NR; ++r) {
            const BlockQ5_K& blk = w[r][b];
            const float d  = fp16_to_fp32(blk.d);
            const float dm = fp16_to_fp32(blk.dmin);
            for (int j = 0; j < 4; ++j) {
                uint8_t sc0, mn0, sc1, mn1;
                get_scale_min_k4(2 * j,     blk.scales, sc0, mn0);
                get_scale_min_k4(2 * j + 1, blk.scales, sc1, mn1);
                const float d0 = d * static_cast<float>(sc0);
                const float d1 = d * static_cast<float>(sc1);
                const float m0 = dm * static_cast<float>(mn0);
                const float m1 = dm * static_cast<float>(mn1);
                const uint8_t u1 = static_cast<uint8_t>(1u << (2 * j));
                const uint8_t u2 = static_cast<uint8_t>(2u << (2 * j));
                for (int t = 0; t < NT; ++t) {
                    int32_t sum_lo = 0, sum_hi = 0;
                    for (int l = 0; l < 32; ++l) {
                        const uint8_t q  = blk.qs[j * 32 + l];
                        const uint8_t lo = static_cast<uint8_t>((q & 0x0F) + ((blk.qh[l] & u1) ? 16 : 0));
                        const uint8_t hi = static_cast<uint8_t>((q >> 4)   + ((blk.qh[l] & u2) ? 16 : 0));
                        sum_lo += static_cast<int32_t>(lo) * static_cast<int32_t>(x[t][b].qs[j * 64 + l]);
                        sum_hi += static_cast<int32_t>(hi) * static_cast<int32_t>(x[t][b].qs[j * 64 + 32 + l]);
                    }
                    out[r][t] += d0 * x[t][b].d[2 * j]     * static_cast<float>(sum_lo)
                               + d1 * x[t][b].d[2 * j + 1] * static_cast<float>(sum_hi)
                               - m0 * x[t][b].s[2 * j] - m1 * x[t][b].s[2 * j + 1];
                }
            }
        }
    }
#endif
}

template <int NR, int NT>
static inline void dot_q6_k_nr_nt(const BlockQ6_K* const (&w)[NR],
                                  const BlockQ8_1_256* const (&x)[NT],
                                  int32_t nb,
                                  float (&out)[NR][NT]) noexcept {
    for (int r = 0; r < NR; ++r) {
        for (int t = 0; t < NT; ++t) out[r][t] = 0.0f;
    }
#if defined(__aarch64__)
    const uint8x16_t m0f = vdupq_n_u8(0x0F);
    const uint8x16_t m03 = vdupq_n_u8(0x03);
    const int8x16_t  s32 = vdupq_n_s8(32);
    for (int32_t b = 0; b < nb; ++b) {
        for (int r = 0; r < NR; ++r) {
            const BlockQ6_K& blk = w[r][b];
            const float d = fp16_to_fp32(blk.d);
            for (int half = 0; half < 2; ++half) {
                const uint8_t* ql = blk.ql + half * 64;
                const uint8_t* qh = blk.qh + half * 32;
                const int8_t*  sc = blk.scales + half * 8;
                const int sub0 = half * 4;
                for (int is = 0; is < 2; ++is) {
                    const uint8x16_t ql0 = vld1q_u8(ql + is * 16 +  0);
                    const uint8x16_t ql1 = vld1q_u8(ql + is * 16 + 32);
                    const uint8x16_t qhv = vld1q_u8(qh + is * 16);
                    const int8x16_t q1 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(ql0, m0f), vshlq_n_u8(vandq_u8(qhv, m03), 4))), s32);
                    const int8x16_t q2 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(ql1, m0f), vshlq_n_u8(vandq_u8(vshrq_n_u8(qhv, 2), m03), 4))), s32);
                    const int8x16_t q3 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(ql0, 4), vshlq_n_u8(vandq_u8(vshrq_n_u8(qhv, 4), m03), 4))), s32);
                    const int8x16_t q4 = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(ql1, 4), vshlq_n_u8(vandq_u8(vshrq_n_u8(qhv, 6), m03), 4))), s32);
                    for (int t = 0; t < NT; ++t) {
                        const int32_t d0 = vaddvq_s32(neon_dot_s8x16(vdupq_n_s32(0), q1, vld1q_s8(x[t][b].qs + (sub0 + 0) * 32 + is * 16)));
                        const int32_t d1 = vaddvq_s32(neon_dot_s8x16(vdupq_n_s32(0), q2, vld1q_s8(x[t][b].qs + (sub0 + 1) * 32 + is * 16)));
                        const int32_t d2 = vaddvq_s32(neon_dot_s8x16(vdupq_n_s32(0), q3, vld1q_s8(x[t][b].qs + (sub0 + 2) * 32 + is * 16)));
                        const int32_t d3 = vaddvq_s32(neon_dot_s8x16(vdupq_n_s32(0), q4, vld1q_s8(x[t][b].qs + (sub0 + 3) * 32 + is * 16)));
                        out[r][t] += d * (
                            x[t][b].d[sub0 + 0] * static_cast<float>(sc[is + 0]) * static_cast<float>(d0) +
                            x[t][b].d[sub0 + 1] * static_cast<float>(sc[is + 2]) * static_cast<float>(d1) +
                            x[t][b].d[sub0 + 2] * static_cast<float>(sc[is + 4]) * static_cast<float>(d2) +
                            x[t][b].d[sub0 + 3] * static_cast<float>(sc[is + 6]) * static_cast<float>(d3));
                    }
                }
            }
        }
    }
#else
    for (int32_t b = 0; b < nb; ++b) {
        for (int r = 0; r < NR; ++r) {
            const BlockQ6_K& blk = w[r][b];
            const float d = fp16_to_fp32(blk.d);
            for (int half = 0; half < 2; ++half) {
                const uint8_t* ql = blk.ql + half * 64;
                const uint8_t* qh = blk.qh + half * 32;
                const int8_t*  sc = blk.scales + half * 8;
                const int sub0 = half * 4;
                for (int t = 0; t < NT; ++t) {
                    const int8_t* x0 = x[t][b].qs + (sub0 + 0) * 32;
                    const int8_t* x1 = x[t][b].qs + (sub0 + 1) * 32;
                    const int8_t* x2 = x[t][b].qs + (sub0 + 2) * 32;
                    const int8_t* x3 = x[t][b].qs + (sub0 + 3) * 32;
                    float sum_h = 0.0f;
                    for (int is = 0; is < 2; ++is) {
                        int32_t s0 = 0, s1 = 0, s2 = 0, s3 = 0;
                        for (int k = 0; k < 16; ++k) {
                            const int l = is * 16 + k;
                            const int32_t q1 = static_cast<int32_t>((ql[l +  0] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
                            const int32_t q2 = static_cast<int32_t>((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
                            const int32_t q3 = static_cast<int32_t>((ql[l +  0] >>  4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                            const int32_t q4 = static_cast<int32_t>((ql[l + 32] >>  4) | (((qh[l] >> 6) & 3) << 4)) - 32;
                            s0 += q1 * static_cast<int32_t>(x0[l]);
                            s1 += q2 * static_cast<int32_t>(x1[l]);
                            s2 += q3 * static_cast<int32_t>(x2[l]);
                            s3 += q4 * static_cast<int32_t>(x3[l]);
                        }
                        sum_h += x[t][b].d[sub0 + 0] * static_cast<float>(sc[is + 0]) * static_cast<float>(s0)
                               + x[t][b].d[sub0 + 1] * static_cast<float>(sc[is + 2]) * static_cast<float>(s1)
                               + x[t][b].d[sub0 + 2] * static_cast<float>(sc[is + 4]) * static_cast<float>(s2)
                               + x[t][b].d[sub0 + 3] * static_cast<float>(sc[is + 6]) * static_cast<float>(s3);
                    }
                    out[r][t] += d * sum_h;
                }
            }
        }
    }
#endif
}

template <int NR, int NT>
static inline void dot_q3_k_nr_nt(const BlockQ3_K* const (&w)[NR],
                                  const BlockQ8_1_256* const (&x)[NT],
                                  int32_t nb,
                                  float (&out)[NR][NT]) noexcept {
    constexpr uint32_t kmask1 = 0x03030303u;
    constexpr uint32_t kmask2 = 0x0f0f0f0fu;
    auto unpack_scales = [](const uint8_t* raw, int8_t out_sc[16]) {
        uint32_t aux[4];
        std::memcpy(aux, raw, 12);
        const uint32_t tmp = aux[2];
        aux[2] = ((aux[0] >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4);
        aux[3] = ((aux[1] >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4);
        aux[0] = (aux[0] & kmask2)        | (((tmp >> 0) & kmask1) << 4);
        aux[1] = (aux[1] & kmask2)        | (((tmp >> 2) & kmask1) << 4);
        const auto* s = reinterpret_cast<const int8_t*>(aux);
        for (int i = 0; i < 16; ++i) out_sc[i] = static_cast<int8_t>(s[i] - 32);
    };

    for (int r = 0; r < NR; ++r) {
        for (int t = 0; t < NT; ++t) out[r][t] = 0.0f;
    }
    for (int32_t b = 0; b < nb; ++b) {
        for (int r = 0; r < NR; ++r) {
            const BlockQ3_K& blk = w[r][b];
            int8_t sc[16];
            unpack_scales(blk.scales, sc);
            const float d_all = fp16_to_fp32(blk.d);
            for (int n = 0; n < 2; ++n) {
                const uint8_t* q = blk.qs + n * 32;
                for (int j = 0; j < 4; ++j) {
                    const int sub = n * 4 + j;
                    const uint8_t m = static_cast<uint8_t>(1u << sub);
                    const int shift = j * 2;
#if defined(__aarch64__)
                    const uint8x16_t q_a = vld1q_u8(q +  0);
                    const uint8x16_t q_b = vld1q_u8(q + 16);
                    const uint8x16_t h_a = vld1q_u8(blk.hmask +  0);
                    const uint8x16_t h_b = vld1q_u8(blk.hmask + 16);
                    const uint8x16_t m_v = vdupq_n_u8(m);
                    const uint8x16_t c3  = vdupq_n_u8(3);
                    const int8x16_t  c4  = vdupq_n_s8(4);
                    const int8x16_t  shv = vdupq_n_s8(static_cast<int8_t>(-shift));
                    const int8x16_t w0 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(vshlq_u8(q_a, shv), c3)),
                                                  vreinterpretq_s8_u8(vandq_u8(vmvnq_u8(vtstq_u8(h_a, m_v)), vreinterpretq_u8_s8(c4))));
                    const int8x16_t w1 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(vshlq_u8(q_b, shv), c3)),
                                                  vreinterpretq_s8_u8(vandq_u8(vmvnq_u8(vtstq_u8(h_b, m_v)), vreinterpretq_u8_s8(c4))));
                    for (int t = 0; t < NT; ++t) {
                        const int8_t* xs = x[t][b].qs + sub * 32;
                        const int32_t s0 = vaddvq_s32(neon_dot_s8x16(vdupq_n_s32(0), w0, vld1q_s8(xs +  0)));
                        const int32_t s1 = vaddvq_s32(neon_dot_s8x16(vdupq_n_s32(0), w1, vld1q_s8(xs + 16)));
                        out[r][t] += d_all * x[t][b].d[sub] * static_cast<float>(sc[sub * 2 + 0] * s0 + sc[sub * 2 + 1] * s1);
                    }
#else
                    for (int t = 0; t < NT; ++t) {
                        const int8_t* xs = x[t][b].qs + sub * 32;
                        int32_t s0 = 0, s1 = 0;
                        for (int l = 0; l < 16; ++l) {
                            const int32_t w0 = static_cast<int32_t>((q[l +  0] >> shift) & 3) - ((blk.hmask[l +  0] & m) ? 0 : 4);
                            const int32_t w1 = static_cast<int32_t>((q[l + 16] >> shift) & 3) - ((blk.hmask[l + 16] & m) ? 0 : 4);
                            s0 += w0 * static_cast<int32_t>(xs[l +  0]);
                            s1 += w1 * static_cast<int32_t>(xs[l + 16]);
                        }
                        out[r][t] += d_all * x[t][b].d[sub] * static_cast<float>(sc[sub * 2 + 0] * s0 + sc[sub * 2 + 1] * s1);
                    }
#endif
                }
            }
        }
    }
}

template <int NR, int NT>
static inline void dot_q8_0_nr_nt(const BlockQ8_0* const (&w)[NR],
                                  const BlockQ8_1_256* const (&x)[NT],
                                  int32_t nb,
                                  float (&out)[NR][NT]) noexcept {
    for (int r = 0; r < NR; ++r) {
        for (int t = 0; t < NT; ++t) out[r][t] = 0.0f;
    }
#if defined(__aarch64__)
    for (int32_t b = 0; b < nb; ++b) {
        for (int sub = 0; sub < 8; ++sub) {
            for (int r = 0; r < NR; ++r) {
                const BlockQ8_0& blk = w[r][b * 8 + sub];
                const float wd = fp16_to_fp32(blk.d);
                const int8x16_t w0 = vld1q_s8(blk.qs +  0);
                const int8x16_t w1 = vld1q_s8(blk.qs + 16);
                for (int t = 0; t < NT; ++t) {
                    const int8_t* xq = x[t][b].qs + sub * 32;
                    int32x4_t acc = vdupq_n_s32(0);
                    acc = neon_dot_s8x16(acc, w0, vld1q_s8(xq +  0));
                    acc = neon_dot_s8x16(acc, w1, vld1q_s8(xq + 16));
                    out[r][t] += wd * x[t][b].d[sub] * static_cast<float>(vaddvq_s32(acc));
                }
            }
        }
    }
#else
    for (int32_t b = 0; b < nb; ++b) {
        for (int sub = 0; sub < 8; ++sub) {
            for (int r = 0; r < NR; ++r) {
                const BlockQ8_0& blk = w[r][b * 8 + sub];
                const float wd = fp16_to_fp32(blk.d);
                for (int t = 0; t < NT; ++t) {
                    const int8_t* xq = x[t][b].qs + sub * 32;
                    int32_t sumi = 0;
                    for (int l = 0; l < 32; ++l) {
                        sumi += static_cast<int32_t>(blk.qs[l]) * static_cast<int32_t>(xq[l]);
                    }
                    out[r][t] += wd * x[t][b].d[sub] * static_cast<float>(sumi);
                }
            }
        }
    }
#endif
}

template <int NR, int NT>
static inline void dot_f32_nr_nt(const float* const (&w)[NR],
                                 const float* const (&x)[NT],
                                 int32_t K,
                                 float (&out)[NR][NT]) noexcept {
    for (int r = 0; r < NR; ++r) {
        for (int t = 0; t < NT; ++t) {
            out[r][t] = vec_dot_f32(w[r], x[t], K);
        }
    }
}

template <int NR, int NT>
static inline void dot_bf16_nr_nt(const uint16_t* const (&w)[NR],
                                  const float* const (&x)[NT],
                                  int32_t K,
                                  float (&out)[NR][NT]) noexcept {
    for (int r = 0; r < NR; ++r) {
        for (int t = 0; t < NT; ++t) {
            out[r][t] = vec_dot_bf16_f32(w[r], x[t], K);
        }
    }
}

template <int NR, int NT>
static inline void dot_quant_nr_nt(GgmlType type,
                                   const uint8_t* w_base,
                                   size_t row_bytes,
                                   int32_t row0,
                                   const BlockQ8_1_256* const (&x)[NT],
                                   const float* const (&xf)[NT],
                                   int32_t K,
                                   int32_t nb,
                                   float (&out)[NR][NT]) noexcept {
    switch (type) {
        case GgmlType::Q4_K: {
            const BlockQ4_K* wp[NR];
            for (int r = 0; r < NR; ++r) wp[r] = reinterpret_cast<const BlockQ4_K*>(w_base + static_cast<size_t>(row0 + r) * row_bytes);
            dot_q4_k_nr_nt<NR, NT>(wp, x, nb, out);
            break;
        }
        case GgmlType::Q5_K: {
            const BlockQ5_K* wp[NR];
            for (int r = 0; r < NR; ++r) wp[r] = reinterpret_cast<const BlockQ5_K*>(w_base + static_cast<size_t>(row0 + r) * row_bytes);
            dot_q5_k_nr_nt<NR, NT>(wp, x, nb, out);
            break;
        }
        case GgmlType::Q6_K: {
            const BlockQ6_K* wp[NR];
            for (int r = 0; r < NR; ++r) wp[r] = reinterpret_cast<const BlockQ6_K*>(w_base + static_cast<size_t>(row0 + r) * row_bytes);
            dot_q6_k_nr_nt<NR, NT>(wp, x, nb, out);
            break;
        }
        case GgmlType::Q3_K: {
            const BlockQ3_K* wp[NR];
            for (int r = 0; r < NR; ++r) wp[r] = reinterpret_cast<const BlockQ3_K*>(w_base + static_cast<size_t>(row0 + r) * row_bytes);
            dot_q3_k_nr_nt<NR, NT>(wp, x, nb, out);
            break;
        }
        case GgmlType::Q8_0: {
            const BlockQ8_0* wp[NR];
            for (int r = 0; r < NR; ++r) wp[r] = reinterpret_cast<const BlockQ8_0*>(w_base + static_cast<size_t>(row0 + r) * row_bytes);
            dot_q8_0_nr_nt<NR, NT>(wp, x, nb, out);
            break;
        }
        case GgmlType::F32: {
            const float* wp[NR];
            for (int r = 0; r < NR; ++r) wp[r] = reinterpret_cast<const float*>(w_base + static_cast<size_t>(row0 + r) * row_bytes);
            dot_f32_nr_nt<NR, NT>(wp, xf, K, out);
            break;
        }
        case GgmlType::BF16: {
            const uint16_t* wp[NR];
            for (int r = 0; r < NR; ++r) wp[r] = reinterpret_cast<const uint16_t*>(w_base + static_cast<size_t>(row0 + r) * row_bytes);
            dot_bf16_nr_nt<NR, NT>(wp, xf, K, out);
            break;
        }
        default: {
            for (int r = 0; r < NR; ++r) {
                for (int t = 0; t < NT; ++t) out[r][t] = 0.0f;
            }
            break;
        }
    }
}

template <int NT>
static inline void eval_gate_up_rows_nt(GgmlType g_type, const uint8_t* g_base, size_t g_rb,
                                        GgmlType u_type, const uint8_t* u_base, size_t u_rb,
                                        const BlockQ8_1_256* const (&x)[NT],
                                        const float* const (&xf)[NT],
                                        int32_t K,
                                        int32_t r0, int32_t r1, int32_t nb_d,
                                        bool is_gelu,
                                        float* const (&act_out)[NT]) noexcept {
    constexpr int kFastNR = (NT == 1) ? 4 : 2;
    int32_t r = r0;
    for (; r + kFastNR <= r1; r += kFastNR) {
        float g_val[kFastNR][NT];
        float u_val[kFastNR][NT];
        dot_quant_nr_nt<kFastNR, NT>(g_type, g_base, g_rb, r, x, xf, K, nb_d, g_val);
        dot_quant_nr_nt<kFastNR, NT>(u_type, u_base, u_rb, r, x, xf, K, nb_d, u_val);
        for (int t = 0; t < NT; ++t) {
            for (int k = 0; k < kFastNR; ++k) {
                const float g = g_val[k][t];
                const float act = is_gelu ? gelu_tanh_f32(g) : silu_f32(g);
                act_out[t][(r - r0) + k] = act * u_val[k][t];
            }
        }
    }
    for (; r < r1; ++r) {
        float g_val[1][NT];
        float u_val[1][NT];
        dot_quant_nr_nt<1, NT>(g_type, g_base, g_rb, r, x, xf, K, nb_d, g_val);
        dot_quant_nr_nt<1, NT>(u_type, u_base, u_rb, r, x, xf, K, nb_d, u_val);
        for (int t = 0; t < NT; ++t) {
            const float g = g_val[0][t];
            const float act = is_gelu ? gelu_tanh_f32(g) : silu_f32(g);
            act_out[t][r - r0] = act * u_val[0][t];
        }
    }
}

template <int NT>
static inline void accum_down_rows_nt(GgmlType d_type, const uint8_t* d_base, size_t d_rb,
                                      const BlockQ8_1_256* const (&a)[NT],
                                      const float* const (&af)[NT],
                                      int32_t K_down,
                                      const float (&wts)[NT],
                                      int32_t d0, int32_t d1, int32_t nb_f,
                                      float* const (&out_ptrs)[NT]) noexcept {
    constexpr int kFastNR = (NT == 1) ? 4 : 2;
    int32_t d = d0;
    for (; d + kFastNR <= d1; d += kFastNR) {
        float y_val[kFastNR][NT];
        dot_quant_nr_nt<kFastNR, NT>(d_type, d_base, d_rb, d, a, af, K_down, nb_f, y_val);
        for (int t = 0; t < NT; ++t) {
            const float w = wts[t];
            float* dst = out_ptrs[t] + d;
            for (int k = 0; k < kFastNR; ++k) {
                dst[k] += w * y_val[k][t];
            }
        }
    }
    for (; d < d1; ++d) {
        float y_val[1][NT];
        dot_quant_nr_nt<1, NT>(d_type, d_base, d_rb, d, a, af, K_down, nb_f, y_val);
        for (int t = 0; t < NT; ++t) {
            out_ptrs[t][d] += wts[t] * y_val[0][t];
        }
    }
}

struct MoeActiveGroup {
    int32_t expert_id;
    int32_t start;
    int32_t count;
};

struct MoePairInfo {
    int32_t tok;
    float   weight;
};

struct MoePhase1Task {
    int32_t group_idx;
    int32_t t0;
    int32_t nt;
    int32_t sb;
};

struct MoeCpuScratch {
    std::vector<BlockQ8_1_256> x_q8;
    std::vector<float>         moe_act_f32;
    std::vector<BlockQ8_1_256> moe_act_q8;
    std::vector<float>         sh_act_f32;
    std::vector<BlockQ8_1_256> sh_act_q8;
    std::vector<MoeActiveGroup> groups;
    std::vector<MoePairInfo>    pairs;
    std::vector<MoePhase1Task>  p1_tasks;
};

template <int NT_C>
struct NtTag { static constexpr int value = NT_C; };

template <typename Fn>
static inline void dispatch_nt(int32_t nt_c, Fn&& fn) noexcept {
    switch (nt_c) {
        case 1: fn(NtTag<1>{}); break;
        case 2: fn(NtTag<2>{}); break;
        case 3: fn(NtTag<3>{}); break;
        default: fn(NtTag<4>{}); break;
    }
}

// C++20 reflection helpers so arm64_neon_kernels.cpp automatically reads M2-A's
// MoeCpuLayerParams::activation & down_exps_scale while compiling cleanly against v2/v3 headers.
template <typename P>
static inline bool extract_param_is_gelu(const P& p) noexcept {
    if constexpr (requires { p.activation; }) {
        return static_cast<uint8_t>(p.activation) != 0;
    } else if constexpr (requires { p.use_gelu; }) {
        return p.use_gelu;
    } else {
        return false;
    }
}

template <typename P>
static inline const float* extract_param_down_exps_scale(const P& p) noexcept {
    if constexpr (requires { p.down_exps_scale; }) {
        return p.down_exps_scale;
    } else {
        return nullptr;
    }
}

} // anonymous namespace

// ============================================================================
// Core NEON Vector / Norm / Quantized Dot-Product Primitives
// ============================================================================
float vec_dot_f32(const float* a, const float* b, int32_t n) {
    if (!a || !b || n <= 0) return 0.0f;
#if defined(__aarch64__)
    float32x4_t acc0 = vdupq_n_f32(0.0f);
    float32x4_t acc1 = vdupq_n_f32(0.0f);
    int32_t i = 0;
    for (; i + 8 <= n; i += 8) {
        acc0 = vfmaq_f32(acc0, vld1q_f32(a + i + 0), vld1q_f32(b + i + 0));
        acc1 = vfmaq_f32(acc1, vld1q_f32(a + i + 4), vld1q_f32(b + i + 4));
    }
    for (; i + 4 <= n; i += 4) {
        acc0 = vfmaq_f32(acc0, vld1q_f32(a + i), vld1q_f32(b + i));
    }
    float sum = vaddvq_f32(vaddq_f32(acc0, acc1));
    for (; i < n; ++i) sum += a[i] * b[i];
    return sum;
#else
    float sum = 0.0f;
    for (int32_t i = 0; i < n; ++i) sum += a[i] * b[i];
    return sum;
#endif
}

float vec_dot_bf16_f32(const uint16_t* w_bf16, const float* x, int32_t n) {
    if (!w_bf16 || !x || n <= 0) return 0.0f;
#if defined(__aarch64__)
    float32x4_t acc0 = vdupq_n_f32(0.0f);
    float32x4_t acc1 = vdupq_n_f32(0.0f);
    int32_t i = 0;
    for (; i + 8 <= n; i += 8) {
        const uint16x8_t bw = vld1q_u16(w_bf16 + i);
        const float32x4_t w0 = vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(bw), 16));
        const float32x4_t w1 = vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(bw), 16));
        acc0 = vfmaq_f32(acc0, w0, vld1q_f32(x + i + 0));
        acc1 = vfmaq_f32(acc1, w1, vld1q_f32(x + i + 4));
    }
    float sum = vaddvq_f32(vaddq_f32(acc0, acc1));
    for (; i < n; ++i) sum += bf16_to_fp32(w_bf16[i]) * x[i];
    return sum;
#else
    float sum = 0.0f;
    for (int32_t i = 0; i < n; ++i) sum += bf16_to_fp32(w_bf16[i]) * x[i];
    return sum;
#endif
}

float vec_dot_q8_0_f32(const uint8_t* w_q8_0, const float* x, int32_t n) {
    if (!w_q8_0 || !x || n <= 0 || (n % 32) != 0) return 0.0f;
    const int32_t nb = n / 32;
    const auto* blks = reinterpret_cast<const BlockQ8_0*>(w_q8_0);
    float acc = 0.0f;
#if defined(__aarch64__)
    for (int32_t b = 0; b < nb; ++b) {
        const float wd = fp16_to_fp32(blks[b].d);
        const int8x16_t q0 = vld1q_s8(blks[b].qs +  0);
        const int8x16_t q1 = vld1q_s8(blks[b].qs + 16);
        const float* xb = x + b * 32;
        float32x4_t s0 = vdupq_n_f32(0.0f);
        float32x4_t s1 = vdupq_n_f32(0.0f);
        const int16x8_t l0 = vmovl_s8(vget_low_s8(q0));
        const int16x8_t h0 = vmovl_s8(vget_high_s8(q0));
        const int16x8_t l1 = vmovl_s8(vget_low_s8(q1));
        const int16x8_t h1 = vmovl_s8(vget_high_s8(q1));
        s0 = vfmaq_f32(s0, vcvtq_f32_s32(vmovl_s16(vget_low_s16(l0))),  vld1q_f32(xb +  0));
        s1 = vfmaq_f32(s1, vcvtq_f32_s32(vmovl_s16(vget_high_s16(l0))), vld1q_f32(xb +  4));
        s0 = vfmaq_f32(s0, vcvtq_f32_s32(vmovl_s16(vget_low_s16(h0))),  vld1q_f32(xb +  8));
        s1 = vfmaq_f32(s1, vcvtq_f32_s32(vmovl_s16(vget_high_s16(h0))), vld1q_f32(xb + 12));
        s0 = vfmaq_f32(s0, vcvtq_f32_s32(vmovl_s16(vget_low_s16(l1))),  vld1q_f32(xb + 16));
        s1 = vfmaq_f32(s1, vcvtq_f32_s32(vmovl_s16(vget_high_s16(l1))), vld1q_f32(xb + 20));
        s0 = vfmaq_f32(s0, vcvtq_f32_s32(vmovl_s16(vget_low_s16(h1))),  vld1q_f32(xb + 24));
        s1 = vfmaq_f32(s1, vcvtq_f32_s32(vmovl_s16(vget_high_s16(h1))), vld1q_f32(xb + 28));
        acc += wd * vaddvq_f32(vaddq_f32(s0, s1));
    }
#else
    for (int32_t b = 0; b < nb; ++b) {
        const float wd = fp16_to_fp32(blks[b].d);
        float s = 0.0f;
        for (int l = 0; l < 32; ++l) {
            s += static_cast<float>(blks[b].qs[l]) * x[b * 32 + l];
        }
        acc += wd * s;
    }
#endif
    return acc;
}

float vec_dot_q4_k_f32(const uint8_t* w_q4_k, const float* x, int32_t n) {
    if (!w_q4_k || !x || n <= 0 || (n % 256) != 0) return 0.0f;
    const int32_t nb = n / 256;
    const auto* blks = reinterpret_cast<const BlockQ4_K*>(w_q4_k);
    float acc = 0.0f;
    for (int32_t b = 0; b < nb; ++b) {
        const float d = fp16_to_fp32(blks[b].d);
        const float dm = fp16_to_fp32(blks[b].dmin);
        for (int j = 0; j < 4; ++j) {
            uint8_t sc0, m0, sc1, m1;
            get_scale_min_k4(2 * j,     blks[b].scales, sc0, m0);
            get_scale_min_k4(2 * j + 1, blks[b].scales, sc1, m1);
            float sl = 0.0f, sh = 0.0f, sx0 = 0.0f, sx1 = 0.0f;
            for (int l = 0; l < 32; ++l) {
                const uint8_t q = blks[b].qs[j * 32 + l];
                const float x0 = x[b * 256 + j * 64 + l];
                const float x1 = x[b * 256 + j * 64 + 32 + l];
                sl += static_cast<float>(q & 0x0Fu) * x0;
                sh += static_cast<float>(q >> 4)    * x1;
                sx0 += x0;
                sx1 += x1;
            }
            acc += d * (static_cast<float>(sc0) * sl + static_cast<float>(sc1) * sh)
                 - dm * (static_cast<float>(m0) * sx0 + static_cast<float>(m1) * sx1);
        }
    }
    return acc;
}

float vec_dot_q5_k_f32(const uint8_t* w_q5_k, const float* x, int32_t n) {
    if (!w_q5_k || !x || n <= 0 || (n % 256) != 0) return 0.0f;
    const int32_t nb = n / 256;
    const auto* blks = reinterpret_cast<const BlockQ5_K*>(w_q5_k);
    float acc = 0.0f;
    for (int32_t b = 0; b < nb; ++b) {
        const float d = fp16_to_fp32(blks[b].d);
        const float dm = fp16_to_fp32(blks[b].dmin);
        uint8_t u1 = 1, u2 = 2;
        for (int j = 0; j < 4; ++j) {
            uint8_t sc0, m0, sc1, m1;
            get_scale_min_k4(2 * j,     blks[b].scales, sc0, m0);
            get_scale_min_k4(2 * j + 1, blks[b].scales, sc1, m1);
            float sl = 0.0f, sh = 0.0f, sx0 = 0.0f, sx1 = 0.0f;
            for (int l = 0; l < 32; ++l) {
                const uint8_t q  = blks[b].qs[j * 32 + l];
                const uint8_t lo = static_cast<uint8_t>((q & 0x0Fu) + ((blks[b].qh[l] & u1) ? 16u : 0u));
                const uint8_t hi = static_cast<uint8_t>((q >> 4)    + ((blks[b].qh[l] & u2) ? 16u : 0u));
                const float x0 = x[b * 256 + j * 64 + l];
                const float x1 = x[b * 256 + j * 64 + 32 + l];
                sl += static_cast<float>(lo) * x0;
                sh += static_cast<float>(hi) * x1;
                sx0 += x0;
                sx1 += x1;
            }
            acc += d * (static_cast<float>(sc0) * sl + static_cast<float>(sc1) * sh)
                 - dm * (static_cast<float>(m0) * sx0 + static_cast<float>(m1) * sx1);
            u1 <<= 2;
            u2 <<= 2;
        }
    }
    return acc;
}

float vec_dot_q6_k_f32(const uint8_t* w_q6_k, const float* x, int32_t n) {
    if (!w_q6_k || !x || n <= 0 || (n % 256) != 0) return 0.0f;
    const int32_t nb = n / 256;
    const auto* blks = reinterpret_cast<const BlockQ6_K*>(w_q6_k);
    float acc = 0.0f;
    for (int32_t b = 0; b < nb; ++b) {
        const float d = fp16_to_fp32(blks[b].d);
        for (int half = 0; half < 2; ++half) {
            const uint8_t* ql = blks[b].ql + half * 64;
            const uint8_t* qh = blks[b].qh + half * 32;
            const int8_t*  sc = blks[b].scales + half * 8;
            const float*   xh = x + b * 256 + half * 128;
            for (int l = 0; l < 32; ++l) {
                const int is = l / 16;
                const int8_t q1 = static_cast<int8_t>(((ql[l +  0] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32);
                const int8_t q2 = static_cast<int8_t>(((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32);
                const int8_t q3 = static_cast<int8_t>(((ql[l +  0] >>  4) | (((qh[l] >> 4) & 3) << 4)) - 32);
                const int8_t q4 = static_cast<int8_t>(((ql[l + 32] >>  4) | (((qh[l] >> 6) & 3) << 4)) - 32);
                acc += d * (static_cast<float>(sc[is + 0] * q1) * xh[l +  0]
                          + static_cast<float>(sc[is + 2] * q2) * xh[l + 32]
                          + static_cast<float>(sc[is + 4] * q3) * xh[l + 64]
                          + static_cast<float>(sc[is + 6] * q4) * xh[l + 96]);
            }
        }
    }
    return acc;
}

float vec_dot_q2_k_f32(const uint8_t* w_q2_k, const float* x, int32_t n) {
    if (!w_q2_k || !x || n <= 0 || (n % 256) != 0) return 0.0f;
    const int32_t nb = n / 256;
    const auto* blks = reinterpret_cast<const BlockQ2_K*>(w_q2_k);
    float acc = 0.0f;
    for (int32_t b = 0; b < nb; ++b) {
        const float d   = fp16_to_fp32(blks[b].d);
        const float min = fp16_to_fp32(blks[b].dmin);
        const uint8_t* q = blks[b].qs;
        int is = 0;
        for (int half = 0; half < 256; half += 128) {
            int shift = 0;
            for (int j = 0; j < 4; ++j) {
                uint8_t sc = blks[b].scales[is++];
                float dl = d * static_cast<float>(sc & 0x0Fu);
                float ml = min * static_cast<float>(sc >> 4);
                for (int l = 0; l < 16; ++l) {
                    const float xv = x[b * 256 + half + j * 32 + l];
                    acc += (dl * static_cast<float>((q[l] >> shift) & 3u) - ml) * xv;
                }
                sc = blks[b].scales[is++];
                dl = d * static_cast<float>(sc & 0x0Fu);
                ml = min * static_cast<float>(sc >> 4);
                for (int l = 0; l < 16; ++l) {
                    const float xv = x[b * 256 + half + j * 32 + 16 + l];
                    acc += (dl * static_cast<float>((q[l + 16] >> shift) & 3u) - ml) * xv;
                }
                shift += 2;
            }
            q += 32;
        }
    }
    return acc;
}

void rmsnorm(const float* x, const float* weight, float* dst, int32_t dim, float eps) {
    if (!x || !dst || dim <= 0) return;
    const float ss = vec_dot_f32(x, x, dim);
    const float inv = 1.0f / std::sqrt(ss / static_cast<float>(dim) + eps);
    int32_t i = 0;
#if defined(__aarch64__)
    const float32x4_t v_inv = vdupq_n_f32(inv);
    if (weight) {
        for (; i + 4 <= dim; i += 4) {
            const float32x4_t vx = vld1q_f32(x + i);
            const float32x4_t vw = vld1q_f32(weight + i);
            vst1q_f32(dst + i, vmulq_f32(vmulq_f32(vx, v_inv), vw));
        }
    } else {
        for (; i + 4 <= dim; i += 4) {
            vst1q_f32(dst + i, vmulq_f32(vld1q_f32(x + i), v_inv));
        }
    }
#endif
    if (weight) {
        for (; i < dim; ++i) dst[i] = x[i] * inv * weight[i];
    } else {
        for (; i < dim; ++i) dst[i] = x[i] * inv;
    }
}

void gelu_glu_f32(const float* gate, const float* up, float* dst, int32_t n) {
    if (!gate || !up || !dst || n <= 0) return;
    for (int32_t i = 0; i < n; ++i) {
        dst[i] = gelu_tanh_f32(gate[i]) * up[i];
    }
}

// ============================================================================
// 1. PLE Engram Prefetch & Gather-Dequant + Direct PLE Gather
// ============================================================================
void ple_prefetch_q8_0(const uint8_t* table_base,
                       const int64_t* row_ids,
                       int32_t n_heads,
                       int32_t head_dim) {
    if (!table_base || !row_ids || n_heads <= 0 || head_dim <= 0) return;
    const size_t row_bytes = static_cast<size_t>(head_dim / 32) * 34;
#ifdef _WIN32
    win32_prefetch_pages(table_base, row_ids, n_heads, row_bytes);
#else
    for (int32_t h = 0; h < n_heads; ++h) {
        if (row_ids[h] < 0) continue;
        const uintptr_t raw = reinterpret_cast<uintptr_t>(table_base + static_cast<size_t>(row_ids[h]) * row_bytes);
        const uintptr_t aligned = raw & ~static_cast<uintptr_t>(4095);
        const size_t len = ((raw + row_bytes - aligned) + 4095) & ~static_cast<size_t>(4095);
        madvise(reinterpret_cast<void*>(aligned), len, MADV_WILLNEED);
    }
#endif
}

void ple_gather_dequant_q8_0(const uint8_t* table_base,
                             const int64_t* row_ids,
                             int32_t n_heads,
                             int32_t head_dim,
                             float* dst_out,
                             float scale,
                             bool parallel_cold) {
    if (!table_base || !row_ids || !dst_out || n_heads <= 0 || head_dim <= 0) return;
    const size_t row_bytes = static_cast<size_t>(head_dim / 32) * 34;

    if (!parallel_cold || n_heads < 4) {
        for (int32_t h = 0; h < n_heads; ++h) {
            float* dst = dst_out + static_cast<size_t>(h) * head_dim;
            if (row_ids[h] < 0) {
                std::memset(dst, 0, static_cast<size_t>(head_dim) * sizeof(float));
                continue;
            }
            dequant_q8_0_row(table_base + static_cast<size_t>(row_ids[h]) * row_bytes, head_dim, dst, scale);
        }
        return;
    }

    NeonSpinPool::instance().parallel_for(4, [&](int tid, int nt) {
        const int32_t chunk = (n_heads + nt - 1) / nt;
        const int32_t h0 = tid * chunk;
        const int32_t h1 = std::min(h0 + chunk, n_heads);
        for (int32_t h = h0; h < h1; ++h) {
            float* dst = dst_out + static_cast<size_t>(h) * head_dim;
            if (row_ids[h] < 0) {
                std::memset(dst, 0, static_cast<size_t>(head_dim) * sizeof(float));
                continue;
            }
            dequant_q8_0_row(table_base + static_cast<size_t>(row_ids[h]) * row_bytes, head_dim, dst, scale);
        }
    });
}

void ple_prefetch_fp8_e4m3(const uint8_t* table_base,
                           const int64_t* row_ids,
                           int32_t n_heads,
                           int32_t head_dim) {
    if (!table_base || !row_ids || n_heads <= 0 || head_dim <= 0) return;
    const size_t row_bytes = static_cast<size_t>(head_dim);
#ifdef _WIN32
    win32_prefetch_pages(table_base, row_ids, n_heads, row_bytes);
#else
    for (int32_t h = 0; h < n_heads; ++h) {
        if (row_ids[h] < 0) continue;
        const uintptr_t raw = reinterpret_cast<uintptr_t>(table_base + static_cast<size_t>(row_ids[h]) * row_bytes);
        const uintptr_t aligned = raw & ~static_cast<uintptr_t>(4095);
        const size_t len = ((raw + row_bytes - aligned) + 4095) & ~static_cast<size_t>(4095);
        madvise(reinterpret_cast<void*>(aligned), len, MADV_WILLNEED);
    }
#endif
}

void ple_gather_dequant_fp8_e4m3(const uint8_t* table_base,
                                 const int64_t* row_ids,
                                 int32_t n_heads,
                                 int32_t head_dim,
                                 float* dst_out,
                                 float scale,
                                 bool parallel_cold) {
    if (!table_base || !row_ids || !dst_out || n_heads <= 0 || head_dim <= 0) return;
    const size_t row_bytes = static_cast<size_t>(head_dim);

    if (!parallel_cold || n_heads < 4) {
        for (int32_t h = 0; h < n_heads; ++h) {
            float* dst = dst_out + static_cast<size_t>(h) * head_dim;
            if (row_ids[h] < 0) {
                std::memset(dst, 0, static_cast<size_t>(head_dim) * sizeof(float));
                continue;
            }
            dequant_fp8_e4m3_row(table_base + static_cast<size_t>(row_ids[h]) * row_bytes, head_dim, dst, scale);
        }
        return;
    }

    NeonSpinPool::instance().parallel_for(4, [&](int tid, int nt) {
        const int32_t chunk = (n_heads + nt - 1) / nt;
        const int32_t h0 = tid * chunk;
        const int32_t h1 = std::min(h0 + chunk, n_heads);
        for (int32_t h = h0; h < h1; ++h) {
            float* dst = dst_out + static_cast<size_t>(h) * head_dim;
            if (row_ids[h] < 0) {
                std::memset(dst, 0, static_cast<size_t>(head_dim) * sizeof(float));
                continue;
            }
            dequant_fp8_e4m3_row(table_base + static_cast<size_t>(row_ids[h]) * row_bytes, head_dim, dst, scale);
        }
    });
}

void ple_direct_gather(GgmlType type,
                       const uint8_t* table_base,
                       int32_t token_id,
                       int32_t n_layers,
                       int32_t ple_dim,
                       float* dst_out,
                       float scale) {
    if (!table_base || !dst_out || token_id < 0 || n_layers <= 0 || ple_dim <= 0) return;
    const int32_t total_dim = n_layers * ple_dim;
    if (type == GgmlType::I8) {
        dequant_fp8_e4m3_row(table_base + static_cast<size_t>(token_id) * total_dim, total_dim, dst_out, scale);
        return;
    }
    extract_embedding_row(type, table_base, token_id, total_dim, dst_out);
    if (scale != 1.0f) {
        int32_t i = 0;
#if defined(__aarch64__)
        const float32x4_t vs = vdupq_n_f32(scale);
        for (; i + 4 <= total_dim; i += 4) {
            vst1q_f32(dst_out + i, vmulq_f32(vld1q_f32(dst_out + i), vs));
        }
#endif
        for (; i < total_dim; ++i) dst_out[i] *= scale;
    }
}

// ============================================================================
// 2. O(1) CPU Embedding Row Extraction
// ============================================================================
void extract_embedding_row(GgmlType type,
                           const uint8_t* embd_base,
                           int32_t token_id,
                           int32_t dim,
                           float* dst_out) {
    if (!embd_base || !dst_out || token_id < 0 || dim <= 0) return;

    switch (type) {
    case GgmlType::F32: {
        const float* src = reinterpret_cast<const float*>(embd_base) + static_cast<size_t>(token_id) * dim;
        std::memcpy(dst_out, src, static_cast<size_t>(dim) * sizeof(float));
        break;
    }
    case GgmlType::F16: {
        const uint16_t* src = reinterpret_cast<const uint16_t*>(embd_base) + static_cast<size_t>(token_id) * dim;
        int32_t i = 0;
#if defined(__aarch64__)
        for (; i + 4 <= dim; i += 4) {
            vst1q_f32(dst_out + i, vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(src + i))));
        }
#endif
        for (; i < dim; ++i) dst_out[i] = fp16_to_fp32(src[i]);
        break;
    }
    case GgmlType::BF16: {
        const uint16_t* src = reinterpret_cast<const uint16_t*>(embd_base) + static_cast<size_t>(token_id) * dim;
        int32_t i = 0;
#if defined(__aarch64__)
        for (; i + 8 <= dim; i += 8) {
            const uint16x8_t bw = vld1q_u16(src + i);
            vst1q_f32(dst_out + i + 0, vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(bw), 16)));
            vst1q_f32(dst_out + i + 4, vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(bw), 16)));
        }
#endif
        for (; i < dim; ++i) dst_out[i] = bf16_to_fp32(src[i]);
        break;
    }
    case GgmlType::Q8_0: {
        const size_t row_bytes = static_cast<size_t>(dim / 32) * sizeof(BlockQ8_0);
        dequant_q8_0_row(embd_base + static_cast<size_t>(token_id) * row_bytes, dim, dst_out, 1.0f);
        break;
    }
    case GgmlType::Q4_0: {
        const int32_t nb = dim / 32;
        const size_t row_bytes = static_cast<size_t>(nb) * sizeof(BlockQ4_0);
        const auto* row = reinterpret_cast<const BlockQ4_0*>(embd_base + static_cast<size_t>(token_id) * row_bytes);
        for (int32_t b = 0; b < nb; ++b) {
            const float d = fp16_to_fp32(row[b].d);
            for (int l = 0; l < 16; ++l) {
                dst_out[b * 32 + l +  0] = static_cast<float>(static_cast<int>(row[b].qs[l] & 0x0Fu) - 8) * d;
                dst_out[b * 32 + l + 16] = static_cast<float>(static_cast<int>(row[b].qs[l] >> 4)    - 8) * d;
            }
        }
        break;
    }
    case GgmlType::IQ4_NL: {
        const int32_t nb = dim / 32;
        const size_t row_bytes = static_cast<size_t>(nb) * sizeof(BlockIQ4_NL);
        const auto* row = reinterpret_cast<const BlockIQ4_NL*>(embd_base + static_cast<size_t>(token_id) * row_bytes);
#if defined(__aarch64__)
        const int8x16_t lut = vld1q_s8(KVALUES_IQ4NL);
        const uint8x16_t m0f = vdupq_n_u8(0x0F);
        for (int32_t b = 0; b < nb; ++b) {
            const float32x4_t vd = vdupq_n_f32(fp16_to_fp32(row[b].d));
            const uint8x16_t q  = vld1q_u8(row[b].qs);
            const int8x16_t lo  = vqtbl1q_s8(lut, vandq_u8(q, m0f));
            const int8x16_t hi  = vqtbl1q_s8(lut, vshrq_n_u8(q, 4));
            const int16x8_t lo0 = vmovl_s8(vget_low_s8(lo));
            const int16x8_t lo1 = vmovl_s8(vget_high_s8(lo));
            const int16x8_t hi0 = vmovl_s8(vget_low_s8(hi));
            const int16x8_t hi1 = vmovl_s8(vget_high_s8(hi));
            vst1q_f32(dst_out + b * 32 +  0, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo0))),  vd));
            vst1q_f32(dst_out + b * 32 +  4, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo0))), vd));
            vst1q_f32(dst_out + b * 32 +  8, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo1))),  vd));
            vst1q_f32(dst_out + b * 32 + 12, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo1))), vd));
            vst1q_f32(dst_out + b * 32 + 16, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi0))),  vd));
            vst1q_f32(dst_out + b * 32 + 20, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi0))), vd));
            vst1q_f32(dst_out + b * 32 + 24, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi1))),  vd));
            vst1q_f32(dst_out + b * 32 + 28, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi1))), vd));
        }
#else
        for (int32_t b = 0; b < nb; ++b) {
            const float d = fp16_to_fp32(row[b].d);
            for (int l = 0; l < 16; ++l) {
                dst_out[b * 32 + l +  0] = static_cast<float>(KVALUES_IQ4NL[row[b].qs[l] & 0x0Fu]) * d;
                dst_out[b * 32 + l + 16] = static_cast<float>(KVALUES_IQ4NL[row[b].qs[l] >> 4])    * d;
            }
        }
#endif
        break;
    }
    case GgmlType::Q2_K: {
        const int32_t nb = dim / 256;
        const size_t row_bytes = static_cast<size_t>(nb) * sizeof(BlockQ2_K);
        const auto* row = reinterpret_cast<const BlockQ2_K*>(embd_base + static_cast<size_t>(token_id) * row_bytes);
        for (int32_t b = 0; b < nb; ++b) {
            const float d   = fp16_to_fp32(row[b].d);
            const float min = fp16_to_fp32(row[b].dmin);
            const uint8_t* q = row[b].qs;
            int is = 0;
            for (int n = 0; n < 256; n += 128) {
                int shift = 0;
                for (int j = 0; j < 4; ++j) {
                    uint8_t sc = row[b].scales[is++];
                    float dl = d * static_cast<float>(sc & 0x0Fu);
                    float ml = min * static_cast<float>(sc >> 4);
                    for (int l = 0; l < 16; ++l) {
                        dst_out[b * 256 + n + j * 32 + l] = dl * static_cast<float>((q[l] >> shift) & 3u) - ml;
                    }
                    sc = row[b].scales[is++];
                    dl = d * static_cast<float>(sc & 0x0Fu);
                    ml = min * static_cast<float>(sc >> 4);
                    for (int l = 0; l < 16; ++l) {
                        dst_out[b * 256 + n + j * 32 + 16 + l] = dl * static_cast<float>((q[l + 16] >> shift) & 3u) - ml;
                    }
                    shift += 2;
                }
                q += 32;
            }
        }
        break;
    }
    case GgmlType::Q3_K: {
        constexpr uint32_t kmask1 = 0x03030303u;
        constexpr uint32_t kmask2 = 0x0f0f0f0fu;
        const int32_t nb = dim / 256;
        const size_t row_bytes = static_cast<size_t>(nb) * sizeof(BlockQ3_K);
        const auto* row = reinterpret_cast<const BlockQ3_K*>(embd_base + static_cast<size_t>(token_id) * row_bytes);
        float* y = dst_out;
        for (int32_t b = 0; b < nb; ++b) {
            const float d_all = fp16_to_fp32(row[b].d);
            const uint8_t* q  = row[b].qs;
            const uint8_t* hm = row[b].hmask;
            uint8_t m = 1;
            uint32_t aux[4];
            std::memcpy(aux, row[b].scales, 12);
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
                    for (int l = 0; l < 16; ++l) {
                        *y++ = dl * static_cast<float>(static_cast<int8_t>((q[l + 0] >> shift) & 3) - ((hm[l + 0] & m) ? 0 : 4));
                    }
                    dl = d_all * static_cast<float>(scales[is++] - 32);
                    for (int l = 0; l < 16; ++l) {
                        *y++ = dl * static_cast<float>(static_cast<int8_t>((q[l + 16] >> shift) & 3) - ((hm[l + 16] & m) ? 0 : 4));
                    }
                    shift += 2;
                    m <<= 1;
                }
                q += 32;
            }
        }
        break;
    }
    case GgmlType::Q4_K: {
        const int32_t nb = dim / 256;
        const size_t row_bytes = static_cast<size_t>(nb) * sizeof(BlockQ4_K);
        const auto* row = reinterpret_cast<const BlockQ4_K*>(embd_base + static_cast<size_t>(token_id) * row_bytes);
        for (int32_t b = 0; b < nb; ++b) {
            const float d = fp16_to_fp32(row[b].d);
            const float dmin = fp16_to_fp32(row[b].dmin);
            float* y = dst_out + b * 256;
            const uint8_t* q = row[b].qs;
            for (int j = 0; j < 4; ++j) {
                uint8_t sc0, m0, sc1, m1;
                get_scale_min_k4(2 * j,     row[b].scales, sc0, m0);
                get_scale_min_k4(2 * j + 1, row[b].scales, sc1, m1);
                const float d1 = d * sc0, min1 = dmin * m0;
                const float d2 = d * sc1, min2 = dmin * m1;
                for (int l = 0; l < 32; ++l) {
                    y[j * 64 + l]      = d1 * static_cast<float>(q[j * 32 + l] & 0x0Fu) - min1;
                    y[j * 64 + l + 32] = d2 * static_cast<float>(q[j * 32 + l] >> 4)    - min2;
                }
            }
        }
        break;
    }
    case GgmlType::Q5_K: {
        const int32_t nb = dim / 256;
        const size_t row_bytes = static_cast<size_t>(nb) * sizeof(BlockQ5_K);
        const auto* row = reinterpret_cast<const BlockQ5_K*>(embd_base + static_cast<size_t>(token_id) * row_bytes);
        for (int32_t b = 0; b < nb; ++b) {
            const float d = fp16_to_fp32(row[b].d);
            const float dmin = fp16_to_fp32(row[b].dmin);
            float* y = dst_out + b * 256;
            const uint8_t* ql = row[b].qs;
            const uint8_t* qh = row[b].qh;
            uint8_t u1 = 1, u2 = 2;
            for (int j = 0; j < 4; ++j) {
                uint8_t sc0, m0, sc1, m1;
                get_scale_min_k4(2 * j,     row[b].scales, sc0, m0);
                get_scale_min_k4(2 * j + 1, row[b].scales, sc1, m1);
                const float d1 = d * sc0, min1 = dmin * m0;
                const float d2 = d * sc1, min2 = dmin * m1;
                for (int l = 0; l < 32; ++l) {
                    const uint8_t lo = static_cast<uint8_t>((ql[j * 32 + l] & 0x0Fu) + ((qh[l] & u1) ? 16 : 0));
                    const uint8_t hi = static_cast<uint8_t>((ql[j * 32 + l] >> 4)    + ((qh[l] & u2) ? 16 : 0));
                    y[j * 64 + l]      = d1 * static_cast<float>(lo) - min1;
                    y[j * 64 + l + 32] = d2 * static_cast<float>(hi) - min2;
                }
                u1 <<= 2;
                u2 <<= 2;
            }
        }
        break;
    }
    case GgmlType::Q6_K: {
        const int32_t nb = dim / 256;
        const size_t row_bytes = static_cast<size_t>(nb) * sizeof(BlockQ6_K);
        const auto* row = reinterpret_cast<const BlockQ6_K*>(embd_base + static_cast<size_t>(token_id) * row_bytes);
        for (int32_t b = 0; b < nb; ++b) {
            const float d = fp16_to_fp32(row[b].d);
            float* y = dst_out + b * 256;
            for (int half = 0; half < 2; ++half) {
                const uint8_t* ql = row[b].ql + half * 64;
                const uint8_t* qh = row[b].qh + half * 32;
                const int8_t*  sc = row[b].scales + half * 8;
                float* yh = y + half * 128;
                for (int l = 0; l < 32; ++l) {
                    const int is = l / 16;
                    const int8_t q1 = static_cast<int8_t>(((ql[l +  0] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32);
                    const int8_t q2 = static_cast<int8_t>(((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32);
                    const int8_t q3 = static_cast<int8_t>(((ql[l +  0] >>  4) | (((qh[l] >> 4) & 3) << 4)) - 32);
                    const int8_t q4 = static_cast<int8_t>(((ql[l + 32] >>  4) | (((qh[l] >> 6) & 3) << 4)) - 32);
                    yh[l +  0] = d * sc[is + 0] * q1;
                    yh[l + 32] = d * sc[is + 2] * q2;
                    yh[l + 64] = d * sc[is + 4] * q3;
                    yh[l + 96] = d * sc[is + 6] * q4;
                }
            }
        }
        break;
    }
    default:
        std::memset(dst_out, 0, static_cast<size_t>(dim) * sizeof(float));
        break;
    }
}

// ============================================================================
// 3. Shortlisted Q4_K LM Head
// ============================================================================
size_t shortlist_q4_k_packed_bytes(int32_t n_rows, int32_t dim) {
    return static_cast<size_t>(n_rows) * static_cast<size_t>(dim / 256) * sizeof(BlockQ4_K);
}

void shortlist_q4_k_pack(const uint8_t* src_q4k, uint8_t* dst_packed, int32_t n_rows, int32_t dim) {
    if (!src_q4k || !dst_packed || src_q4k == dst_packed) return;
    std::memcpy(dst_packed, src_q4k, shortlist_q4_k_packed_bytes(n_rows, dim));
}

void shortlist_lmhead_q4_k(const uint8_t* q4k_weights,
                           int32_t n_rows,
                           int32_t dim,
                           const float* h_in,
                           float* logits_out,
                           int32_t* out_argmax_idx,
                           float* out_argmax_val) {
    if (!q4k_weights || !h_in || !logits_out || n_rows <= 0 || dim <= 0 || (dim % 256) != 0) return;
    const int32_t nb = dim / 256;

    alignas(64) BlockQ8_K_Act stack_x[64];
    std::vector<BlockQ8_K_Act> heap_x;
    BlockQ8_K_Act* x_q8 = stack_x;
    if (nb > 64) {
        heap_x.resize(static_cast<size_t>(nb));
        x_q8 = heap_x.data();
    }
    quantize_f32_to_q8_k(h_in, x_q8, dim);

    const auto* W = reinterpret_cast<const BlockQ4_K*>(q4k_weights);
    int32_t t_idx[NeonSpinPool::kMaxThreads]{};
    float   t_val[NeonSpinPool::kMaxThreads];
    for (int t = 0; t < NeonSpinPool::kMaxThreads; ++t) {
        t_val[t] = -std::numeric_limits<float>::infinity();
    }

    NeonSpinPool::instance().parallel_for(8, [&](int tid, int nt) {
        const int32_t chunk = (n_rows + nt - 1) / nt;
        const int32_t r0 = tid * chunk;
        const int32_t r1 = std::min(r0 + chunk, n_rows);
        int32_t loc_idx = 0;
        float   loc_val = -std::numeric_limits<float>::infinity();
        for (int32_t r = r0; r < r1; ++r) {
            const float y = dot_q4_k_1row(W + static_cast<size_t>(r) * nb, x_q8, nb);
            logits_out[r] = y;
            if (y > loc_val || (y == loc_val && r < loc_idx)) {
                loc_val = y;
                loc_idx = r;
            }
        }
        t_idx[tid] = loc_idx;
        t_val[tid] = loc_val;
    });

    if (out_argmax_idx || out_argmax_val) {
        int32_t best_idx = 0;
        float   best_val = -std::numeric_limits<float>::infinity();
        for (int t = 0; t < NeonSpinPool::kMaxThreads; ++t) {
            if (t_val[t] > best_val || (t_val[t] == best_val && t_idx[t] < best_idx)) {
                best_val = t_val[t];
                best_idx = t_idx[t];
            }
        }
        if (out_argmax_idx) *out_argmax_idx = best_idx;
        if (out_argmax_val) *out_argmax_val = best_val;
    }
}

// ============================================================================
// 4. Exact CSV-SVD Candidate Selection
// ============================================================================
CsvSvdSelection csv_svd_select_candidates(const CsvSvdSidecarView& sidecar,
                                          const float* h_in,
                                          int32_t top_m,
                                          const int32_t* pinned_ids,
                                          int32_t n_pinned,
                                          int32_t* out_cand_ids,
                                          float* out_cand_ubs,
                                          float* scratch_all_ubs,
                                          float temperature,
                                          float log_shift) {
    CsvSvdSelection sel{};
    const int32_t V = sidecar.vocab_size;
    const int32_t D = sidecar.dim;
    const int32_t R = sidecar.rank;
    const int32_t C = sidecar.n_clusters;
    if (V <= 0 || D <= 0 || R <= 0 || C <= 0 || !h_in || !out_cand_ids || !scratch_all_ubs) {
        return sel;
    }
    if (top_m > V) top_m = V;
    if (top_m < 1) top_m = 1;

    alignas(64) float h_par_buf[128];
    std::vector<float> h_par_vec;
    float* h_par = h_par_buf;
    if (R > 128) {
        h_par_vec.resize(static_cast<size_t>(R));
        h_par = h_par_vec.data();
    }

    alignas(64) float h_perp_buf[4096];
    std::vector<float> h_perp_vec;
    float* h_perp = h_perp_buf;
    if (D > 4096) {
        h_perp_vec.resize(static_cast<size_t>(D));
        h_perp = h_perp_vec.data();
    }
    std::memcpy(h_perp, h_in, static_cast<size_t>(D) * sizeof(float));

    for (int32_t j = 0; j < R; ++j) {
        const float* vj = sidecar.v_r + static_cast<size_t>(j) * D;
        const float pj = vec_dot_f32(vj, h_in, D);
        h_par[j] = pj;
        int32_t d = 0;
#if defined(__aarch64__)
        const float32x4_t vpj = vdupq_n_f32(pj);
        for (; d + 4 <= D; d += 4) {
            vst1q_f32(h_perp + d, vfmsq_f32(vld1q_f32(h_perp + d), vpj, vld1q_f32(vj + d)));
        }
#endif
        for (; d < D; ++d) h_perp[d] -= pj * vj[d];
    }
    const float norm_h_perp = std::sqrt(std::max(0.0f, vec_dot_f32(h_perp, h_perp, D)));

    alignas(64) float cluster_dots_buf[4096];
    std::vector<float> cluster_dots_vec;
    float* cluster_dots = cluster_dots_buf;
    if (C > 4096) {
        cluster_dots_vec.resize(static_cast<size_t>(C));
        cluster_dots = cluster_dots_vec.data();
    }

    NeonSpinPool::instance().parallel_for(4, [&](int tid, int nt) {
        const int32_t chunk = (C + nt - 1) / nt;
        const int32_t c0 = tid * chunk;
        const int32_t c1 = std::min(c0 + chunk, C);
        for (int32_t c = c0; c < c1; ++c) {
            const uint16_t* mu_c = sidecar.centroids_f16 + static_cast<size_t>(c) * D;
            cluster_dots[c] = dot_f16_f32(mu_c, h_perp, D);
        }
    });

    NeonSpinPool::instance().parallel_for(4, [&](int tid, int nt) {
        const int32_t chunk = (V + nt - 1) / nt;
        const int32_t i0 = tid * chunk;
        const int32_t i1 = std::min(i0 + chunk, V);
        for (int32_t i = i0; i < i1; ++i) {
            const int8_t* wrow = sidecar.w_tilde_q8 + static_cast<size_t>(i) * R;
            float par_dot = 0.0f;
            int32_t j = 0;
#if defined(__aarch64__)
            float32x4_t acc = vdupq_n_f32(0.0f);
            for (; j + 8 <= R; j += 8) {
                const int16x8_t w16 = vmovl_s8(vld1_s8(wrow + j));
                acc = vfmaq_f32(acc, vcvtq_f32_s32(vmovl_s16(vget_low_s16(w16))),  vld1q_f32(h_par + j + 0));
                acc = vfmaq_f32(acc, vcvtq_f32_s32(vmovl_s16(vget_high_s16(w16))), vld1q_f32(h_par + j + 4));
            }
            par_dot = vaddvq_f32(acc);
#endif
            for (; j < R; ++j) par_dot += static_cast<float>(wrow[j]) * h_par[j];
            par_dot *= sidecar.w_tilde_sc[i];
            scratch_all_ubs[i] = par_dot + cluster_dots[sidecar.cluster_id[i]]
                               + fp16_to_fp32(sidecar.rho_f16[i]) * norm_h_perp;
        }
    });

    thread_local std::vector<int32_t> tl_idx;
    if (static_cast<int32_t>(tl_idx.size()) != V) tl_idx.resize(static_cast<size_t>(V));
    std::iota(tl_idx.begin(), tl_idx.end(), 0);

    thread_local std::vector<uint8_t> tl_selected;
    if (static_cast<int32_t>(tl_selected.size()) < V) tl_selected.assign(static_cast<size_t>(V), 0);

    std::nth_element(tl_idx.begin(), tl_idx.begin() + top_m, tl_idx.end(),
        [&](int32_t a, int32_t b) { return scratch_all_ubs[a] > scratch_all_ubs[b]; });
    std::sort(tl_idx.begin(), tl_idx.begin() + top_m,
        [&](int32_t a, int32_t b) { return scratch_all_ubs[a] > scratch_all_ubs[b]; });

    int32_t n_sel = 0;
    for (int32_t k = 0; k < top_m; ++k) {
        const int32_t id = tl_idx[static_cast<size_t>(k)];
        out_cand_ids[n_sel] = id;
        if (out_cand_ubs) out_cand_ubs[n_sel] = scratch_all_ubs[id];
        tl_selected[static_cast<size_t>(id)] = 1;
        ++n_sel;
    }

    if (pinned_ids && n_pinned > 0) {
        for (int32_t p = 0; p < n_pinned; ++p) {
            const int32_t pid = pinned_ids[p];
            if (pid >= 0 && pid < V && !tl_selected[static_cast<size_t>(pid)]) {
                out_cand_ids[n_sel] = pid;
                if (out_cand_ubs) out_cand_ubs[n_sel] = scratch_all_ubs[pid];
                tl_selected[static_cast<size_t>(pid)] = 1;
                ++n_sel;
            }
        }
    }

    float max_unsel = -std::numeric_limits<float>::infinity();
    double z_rem = 0.0;
    if (temperature > 0.0f) {
        const double inv_t = 1.0 / static_cast<double>(temperature);
        const double shift = static_cast<double>(log_shift);
        for (int32_t i = 0; i < V; ++i) {
            if (!tl_selected[static_cast<size_t>(i)]) {
                const float u = scratch_all_ubs[i];
                if (u > max_unsel) max_unsel = u;
                z_rem += std::exp((static_cast<double>(u) - shift) * inv_t);
            }
        }
    } else {
        for (int32_t i = 0; i < V; ++i) {
            if (!tl_selected[static_cast<size_t>(i)]) {
                const float u = scratch_all_ubs[i];
                if (u > max_unsel) max_unsel = u;
            }
        }
    }

    for (int32_t k = 0; k < n_sel; ++k) tl_selected[static_cast<size_t>(out_cand_ids[k])] = 0;

    sel.n_selected        = n_sel;
    sel.max_unselected_ub = max_unsel;
    sel.z_rem_max         = z_rem;
    return sel;
}

// ============================================================================
// 5. Samplers (Greedy & Top-K / Top-P)
// ============================================================================
int32_t sample_greedy(const float* logits, int32_t vocab_size, float* out_max_val) {
    if (!logits || vocab_size <= 0) {
        if (out_max_val) *out_max_val = -std::numeric_limits<float>::infinity();
        return 0;
    }

#if defined(__aarch64__)
    float32x4_t best_v = vdupq_n_f32(-std::numeric_limits<float>::infinity());
    int32x4_t   best_i = vdupq_n_s32(0);
    const int32x4_t step = vdupq_n_s32(4);
    const int32_t init_arr[4] = {0, 1, 2, 3};
    int32x4_t cur_i = vld1q_s32(init_arr);

    int32_t i = 0;
    for (; i + 4 <= vocab_size; i += 4) {
        const float32x4_t v = vld1q_f32(logits + i);
        // Strictly greater (`vcgtq_f32`) ignores NaNs and keeps lowest index on ties!
        const uint32x4_t gt = vcgtq_f32(v, best_v);
        best_v = vbslq_f32(gt, v, best_v);
        best_i = vbslq_s32(gt, cur_i, best_i);
        cur_i  = vaddq_s32(cur_i, step);
    }

    float vals[4];
    int32_t idxs[4];
    vst1q_f32(vals, best_v);
    vst1q_s32(idxs, best_i);

    int32_t best_idx = idxs[0];
    float   best_val = vals[0];
    for (int lane = 1; lane < 4; ++lane) {
        if (vals[lane] > best_val || (vals[lane] == best_val && idxs[lane] < best_idx)) {
            best_val = vals[lane];
            best_idx = idxs[lane];
        }
    }
    for (; i < vocab_size; ++i) {
        if (logits[i] > best_val) {
            best_val = logits[i];
            best_idx = i;
        }
    }
#else
    int32_t best_idx = 0;
    float   best_val = -std::numeric_limits<float>::infinity();
    for (int32_t i = 0; i < vocab_size; ++i) {
        if (logits[i] > best_val) {
            best_val = logits[i];
            best_idx = i;
        }
    }
#endif

    if (out_max_val) *out_max_val = best_val;
    return best_idx;
}

int32_t sample_top_k_top_p(const float* logits,
                           int32_t vocab_size,
                           float temperature,
                           int32_t top_k,
                           float top_p,
                           uint64_t* rng_state) {
    if (!logits || vocab_size <= 0) return 0;
    if (temperature <= 1e-6f || top_k == 1) {
        return sample_greedy(logits, vocab_size, nullptr);
    }

    float max_logit = 0.0f;
    const int32_t greedy_id = sample_greedy(logits, vocab_size, &max_logit);
    if (!std::isfinite(max_logit)) return greedy_id;

    int32_t k = (top_k > 0 && top_k < vocab_size) ? top_k : vocab_size;

    struct Cand { int32_t id; float logit; };
    thread_local std::vector<Cand> tl_cands;
    tl_cands.clear();

    const float cutoff = max_logit - 16.0f * temperature;
    if (k < vocab_size) {
        tl_cands.reserve(static_cast<size_t>(std::min(vocab_size, std::max(k * 4, 256))));
        for (int32_t i = 0; i < vocab_size; ++i) {
            const float l = logits[i];
            if (l >= cutoff) tl_cands.push_back({i, l});
        }
        if (static_cast<int32_t>(tl_cands.size()) < k) {
            tl_cands.resize(static_cast<size_t>(vocab_size));
            for (int32_t i = 0; i < vocab_size; ++i) tl_cands[static_cast<size_t>(i)] = {i, logits[i]};
        }
        if (static_cast<int32_t>(tl_cands.size()) > k) {
            std::nth_element(tl_cands.begin(), tl_cands.begin() + k, tl_cands.end(),
                [](const Cand& a, const Cand& b) { return a.logit > b.logit; });
            tl_cands.resize(static_cast<size_t>(k));
        }
    } else {
        tl_cands.reserve(4096);
        for (int32_t i = 0; i < vocab_size; ++i) {
            const float l = logits[i];
            if (l >= cutoff) tl_cands.push_back({i, l});
        }
        if (tl_cands.empty()) return greedy_id;
    }

    std::sort(tl_cands.begin(), tl_cands.end(),
        [](const Cand& a, const Cand& b) { return a.logit > b.logit; });

    const float inv_t = 1.0f / temperature;
    double sum_p = 0.0;
    const size_t n = tl_cands.size();
    thread_local std::vector<double> tl_probs;
    tl_probs.resize(n);
    for (size_t i = 0; i < n; ++i) {
        const double p = std::exp(static_cast<double>((tl_cands[i].logit - max_logit) * inv_t));
        tl_probs[i] = p;
        sum_p += p;
    }
    if (sum_p <= 0.0) return greedy_id;

    size_t keep = n;
    if (top_p > 0.0f && top_p < 1.0f) {
        double cum = 0.0;
        const double thresh = static_cast<double>(top_p) * sum_p;
        for (size_t i = 0; i < n; ++i) {
            cum += tl_probs[i];
            if (cum >= thresh) {
                keep = i + 1;
                sum_p = cum;
                break;
            }
        }
    }

    uint64_t dummy_rng = 0x123456789ABCDEF0ULL;
    uint64_t* rng = rng_state ? rng_state : &dummy_rng;
    const double u = static_cast<double>(xorshift64star(rng) >> 11) * (1.0 / 9007199254740992.0);
    double target = u * sum_p;
    for (size_t i = 0; i < keep; ++i) {
        target -= tl_probs[i];
        if (target <= 0.0) return tl_cands[i].id;
    }
    return tl_cands[keep - 1].id;
}

// ============================================================================
// 6. 2-bit T-MAC LUT GEMV (NEON vqtbl4q_s8 / Scalar)
// ============================================================================
void tmac_vbmi_gemv_2bit(const uint8_t* packed_weights,
                         const float* group_scales,
                         const float* x_in,
                         float* y_out,
                         int32_t n_rows,
                         int32_t n_cols) {
    if (!packed_weights || !group_scales || !x_in || !y_out) return;
    if (n_rows <= 0 || n_cols <= 0 || (n_rows % 64) != 0 || (n_cols % 96) != 0) return;

    const int32_t n_groups = n_cols / 96;
    const int32_t n_tiles  = n_rows / 64;

    thread_local std::vector<TMacActGroup96> tl_act;
    if (static_cast<int32_t>(tl_act.size()) < n_groups) {
        tl_act.resize(static_cast<size_t>(n_groups));
    }

    for (int32_t g = 0; g < n_groups; ++g) {
        const float* xg = x_in + static_cast<size_t>(g) * 96;
        for (int q = 0; q < 8; ++q) {
            const float* xq = xg + q * 12;
            float max_tri = 0.0f;
            for (int t = 0; t < 4; ++t) {
                const float s = 3.0f * (std::fabs(xq[t * 3 + 0]) + std::fabs(xq[t * 3 + 1]) + std::fabs(xq[t * 3 + 2]));
                if (s > max_tri) max_tri = s;
            }
            const float sc = max_tri / 31.0f;
            const float isc = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
            tl_act[static_cast<size_t>(g)].scale[q] = sc;
            for (int t = 0; t < 4; ++t) {
                build_lut3_i8(xq[t * 3 + 0], xq[t * 3 + 1], xq[t * 3 + 2],
                              isc, tl_act[static_cast<size_t>(g)].lut[q * 4 + t]);
            }
        }
    }

    const TMacActGroup96* act_ptr = tl_act.data();

    NeonSpinPool::instance().parallel_for(8, [&](int tid, int nt) {
        const int32_t chunk = (n_tiles + nt - 1) / nt;
        const int32_t t0 = tid * chunk;
        const int32_t t1 = std::min(t0 + chunk, n_tiles);
        for (int32_t tile = t0; tile < t1; ++tile) {
            float f[64]{};
            const uint8_t* w_tile = packed_weights + static_cast<size_t>(tile) * n_groups * (8 * 192);
            const float*   s_tile = group_scales   + static_cast<size_t>(tile) * n_groups * 64;

            for (int32_t g = 0; g < n_groups; ++g) {
                const uint8_t* wg = w_tile + static_cast<size_t>(g) * (8 * 192);
                const float*   sg = s_tile + static_cast<size_t>(g) * 64;
                const TMacActGroup96& ag = act_ptr[g];

                for (int q = 0; q < 8; ++q) {
                    const uint8_t* p = wg + q * 192;
                    const float as = ag.scale[q];
                    const int8_t* lut0 = ag.lut[q * 4 + 0];
                    const int8_t* lut1 = ag.lut[q * 4 + 1];
                    const int8_t* lut2 = ag.lut[q * 4 + 2];
                    const int8_t* lut3 = ag.lut[q * 4 + 3];
#if defined(__aarch64__)
                    const int8x16x4_t L0 = vld1q_s8_x4(lut0);
                    const int8x16x4_t L1 = vld1q_s8_x4(lut1);
                    const int8x16x4_t L2 = vld1q_s8_x4(lut2);
                    const int8x16x4_t L3 = vld1q_s8_x4(lut3);
                    const uint8x16_t m3f = vdupq_n_u8(0x3F);
                    const uint8x16_t m03 = vdupq_n_u8(0x03);
                    const uint8x16_t m0c = vdupq_n_u8(0x0C);
                    const uint8x16_t m30 = vdupq_n_u8(0x30);
                    const float32x4_t vas = vdupq_n_f32(as);
                    for (int r = 0; r < 64; r += 16) {
                        const uint8x16_t b0 = vld1q_u8(p +   0 + r);
                        const uint8x16_t b1 = vld1q_u8(p +  64 + r);
                        const uint8x16_t b2 = vld1q_u8(p + 128 + r);
                        const uint8x16_t idx0 = vandq_u8(b0, m3f);
                        const uint8x16_t idx1 = vandq_u8(b1, m3f);
                        const uint8x16_t idx2 = vandq_u8(b2, m3f);
                        const uint8x16_t idx3 = vorrq_u8(
                            vorrq_u8(vandq_u8(vshrq_n_u8(b0, 6), m03),
                                     vandq_u8(vshrq_n_u8(b1, 4), m0c)),
                            vandq_u8(vshrq_n_u8(b2, 2), m30));
                        const int8x16_t s8 = vaddq_s8(
                            vaddq_s8(vqtbl4q_s8(L0, idx0), vqtbl4q_s8(L1, idx1)),
                            vaddq_s8(vqtbl4q_s8(L2, idx2), vqtbl4q_s8(L3, idx3)));
                        const int16x8_t lo = vmovl_s8(vget_low_s8(s8));
                        const int16x8_t hi = vmovl_s8(vget_high_s8(s8));
                        vst1q_f32(f + r +  0, vfmaq_f32(vld1q_f32(f + r +  0), vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo))),  vmulq_f32(vld1q_f32(sg + r +  0), vas)));
                        vst1q_f32(f + r +  4, vfmaq_f32(vld1q_f32(f + r +  4), vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo))), vmulq_f32(vld1q_f32(sg + r +  4), vas)));
                        vst1q_f32(f + r +  8, vfmaq_f32(vld1q_f32(f + r +  8), vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi))),  vmulq_f32(vld1q_f32(sg + r +  8), vas)));
                        vst1q_f32(f + r + 12, vfmaq_f32(vld1q_f32(f + r + 12), vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi))), vmulq_f32(vld1q_f32(sg + r + 12), vas)));
                    }
#else
                    for (int r = 0; r < 64; ++r) {
                        const uint8_t b0 = p[r + 0], b1 = p[r + 64], b2 = p[r + 128];
                        const uint8_t idx0 = b0 & 0x3Fu;
                        const uint8_t idx1 = b1 & 0x3Fu;
                        const uint8_t idx2 = b2 & 0x3Fu;
                        const uint8_t idx3 = static_cast<uint8_t>(((b0 >> 6) & 0x03u) |
                                                                  (((b1 >> 6) & 0x03u) << 2) |
                                                                  (((b2 >> 6) & 0x03u) << 4));
                        const int8_t s8 = static_cast<int8_t>(lut0[idx0] + lut1[idx1] + lut2[idx2] + lut3[idx3]);
                        f[r] += static_cast<float>(s8) * (sg[r] * as);
                    }
#endif
                }
            }
            std::memcpy(y_out + static_cast<size_t>(tile) * 64, f, 64 * sizeof(float));
        }
    });
}

// ============================================================================
// 7. Tiered CPU-MoE Routed Forward (SiLU-GLU / Gemma 4 GeLU-GLU + down_exps_scale)
// ============================================================================
void moe_routed_forward_ex(const MoeCpuLayerParams& params,
                           const float* mixed_in,
                           const uint32_t* topk_ids,
                           const float* topk_weights,
                           const uint32_t* topk_act_k,
                           const float* shared_gate,
                           const float* sh_down_in,
                           float* proj_out,
                           int32_t batch,
                           MoeActivation activation_override,
                           const float* down_exps_scale_override) {
    if (!mixed_in || !topk_ids || !topk_weights || !proj_out || batch <= 0) return;
    if (!params.gate_exps || !params.down_exps) return;
    const int32_t D  = params.d_model;
    const int32_t F  = params.moe_ffn;
    const int32_t SF = params.shared_ffn;
    const int32_t E  = params.n_experts;
    const int32_t K  = params.top_k;
    if (D <= 0 || F <= 0 || E <= 0 || K <= 0 || (D % 256) != 0 || (F % 256) != 0) return;

    const bool is_gelu = (activation_override == MoeActivation::GeluGlu);
    const float* down_scale = down_exps_scale_override;

    const int32_t nb_d  = D / 256;
    const int32_t nb_f  = F / 256;
    const int32_t nb_sf = SF / 256;

    const GgmlType eff_up_type = params.up_exps ? params.up_type : params.gate_type;
    const size_t g_rb = ggml_row_bytes(params.gate_type, static_cast<uint64_t>(D));
    const size_t u_rb = ggml_row_bytes(eff_up_type, static_cast<uint64_t>(D));
    const size_t d_rb = ggml_row_bytes(params.down_type, static_cast<uint64_t>(F));

    const bool cpu_shared = (sh_down_in == nullptr && params.gate_shexp && params.up_shexp && params.down_shexp &&
                             SF > 0 && (SF % 256) == 0);

    thread_local MoeCpuScratch tl;
    MoeCpuScratch& sc = tl;
    const size_t x_q8_need = static_cast<size_t>(batch) * static_cast<size_t>(nb_d);
    if (sc.x_q8.size() < x_q8_need) sc.x_q8.resize(x_q8_need);

    if (batch == 1) {
        quantize_f32_to_q8_1_256(mixed_in, sc.x_q8.data(), D);
    } else {
        NeonSpinPool::instance().parallel_for(8, [&, mixed_in, batch, D, nb_d](int tid, int nt) {
            const int32_t chunk = (batch + nt - 1) / nt;
            const int32_t b0 = tid * chunk;
            const int32_t b1 = std::min(b0 + chunk, batch);
            for (int32_t b = b0; b < b1; ++b) {
                quantize_f32_to_q8_1_256(mixed_in + static_cast<size_t>(b) * D,
                                         sc.x_q8.data() + static_cast<size_t>(b) * nb_d,
                                         D);
            }
        });
    }

    std::vector<int32_t> counts(static_cast<size_t>(E), 0);
    int32_t total_pairs = 0;
    for (int32_t b = 0; b < batch; ++b) {
        const uint32_t ak = topk_act_k ? std::min<uint32_t>(topk_act_k[b], static_cast<uint32_t>(K))
                                       : static_cast<uint32_t>(K);
        for (uint32_t k = 0; k < ak; ++k) {
            const size_t p = static_cast<size_t>(b) * static_cast<size_t>(K) + k;
            const uint32_t e = topk_ids[p];
            if (e < static_cast<uint32_t>(E) && topk_weights[p] > 0.0f) {
                counts[e]++;
                total_pairs++;
            }
        }
    }

    if (total_pairs == 0 && !cpu_shared) {
        if (sh_down_in && shared_gate) {
            for (int32_t b = 0; b < batch; ++b) {
                const float sg = shared_gate[b];
                const float* src = sh_down_in + static_cast<size_t>(b) * D;
                float* dst = proj_out + static_cast<size_t>(b) * D;
                for (int32_t d = 0; d < D; ++d) dst[d] = sg * src[d];
            }
        } else {
            std::memset(proj_out, 0, static_cast<size_t>(batch) * D * sizeof(float));
        }
        return;
    }

    sc.groups.clear();
    sc.pairs.resize(static_cast<size_t>(total_pairs));

    std::vector<int32_t> starts(static_cast<size_t>(E), 0);
    int32_t cur_off = 0;
    for (int32_t e = 0; e < E; ++e) {
        if (counts[e] > 0) {
            starts[e] = cur_off;
            sc.groups.push_back({e, cur_off, counts[e]});
            cur_off += counts[e];
        }
    }

    for (int32_t b = 0; b < batch; ++b) {
        const uint32_t ak = topk_act_k ? std::min<uint32_t>(topk_act_k[b], static_cast<uint32_t>(K))
                                       : static_cast<uint32_t>(K);
        for (uint32_t k = 0; k < ak; ++k) {
            const size_t p = static_cast<size_t>(b) * static_cast<size_t>(K) + k;
            const uint32_t e = topk_ids[p];
            const float w = topk_weights[p];
            if (e < static_cast<uint32_t>(E) && w > 0.0f) {
                const int32_t dst_idx = starts[e]++;
                const float eff_w = down_scale ? (w * down_scale[e]) : w;
                sc.pairs[static_cast<size_t>(dst_idx)] = {b, eff_w};
            }
        }
    }

    const size_t act_q8_need = static_cast<size_t>(total_pairs) * static_cast<size_t>(nb_f);
    if (sc.moe_act_q8.size() < act_q8_need) sc.moe_act_q8.resize(act_q8_need);
    const size_t act_f32_need = static_cast<size_t>(total_pairs) * static_cast<size_t>(F);
    if (sc.moe_act_f32.size() < act_f32_need) sc.moe_act_f32.resize(act_f32_need);

    if (cpu_shared) {
        const size_t sh_q8_need = static_cast<size_t>(batch) * static_cast<size_t>(nb_sf);
        if (sc.sh_act_q8.size() < sh_q8_need) sc.sh_act_q8.resize(sh_q8_need);
        const size_t sh_f32_need = static_cast<size_t>(batch) * static_cast<size_t>(SF);
        if (sc.sh_act_f32.size() < sh_f32_need) sc.sh_act_f32.resize(sh_f32_need);
    }

    sc.p1_tasks.clear();
    const int32_t n_groups = static_cast<int32_t>(sc.groups.size());
    for (int32_t g = 0; g < n_groups; ++g) {
        const int32_t cnt = sc.groups[static_cast<size_t>(g)].count;
        for (int32_t t0 = 0; t0 < cnt; t0 += 4) {
            const int32_t nt_c = std::min(4, cnt - t0);
            for (int32_t sb = 0; sb < nb_f; ++sb) {
                sc.p1_tasks.push_back({g, t0, nt_c, sb});
            }
        }
    }
    if (cpu_shared) {
        for (int32_t t0 = 0; t0 < batch; t0 += 4) {
            const int32_t nt_c = std::min(4, batch - t0);
            for (int32_t sb = 0; sb < nb_sf; ++sb) {
                sc.p1_tasks.push_back({-1, t0, nt_c, sb});
            }
        }
    }

    const int32_t n_p1 = static_cast<int32_t>(sc.p1_tasks.size());
    if (n_p1 > 0) {
        NeonSpinPool::instance().parallel_for(8, [&, n_p1, cpu_shared, g_rb, u_rb, eff_up_type, D, F, SF, nb_d, nb_f, nb_sf, is_gelu](int tid, int nt) {
            const int32_t chunk = (n_p1 + nt - 1) / nt;
            const int32_t i0 = tid * chunk;
            const int32_t i1 = std::min(i0 + chunk, n_p1);

            for (int32_t idx = i0; idx < i1; ++idx) {
                const MoePhase1Task& tk = sc.p1_tasks[static_cast<size_t>(idx)];
                const bool is_sh = (tk.group_idx < 0);
                const uint8_t* g_base = nullptr;
                const uint8_t* u_base = nullptr;
                GgmlType g_type = params.gate_type;
                GgmlType u_type = eff_up_type;
                size_t cur_g_rb = g_rb;
                size_t cur_u_rb = u_rb;
                int32_t row_total = F;

                if (is_sh) {
                    g_type = params.sh_gate_type;
                    u_type = params.sh_up_type;
                    g_base = params.gate_shexp;
                    u_base = params.up_shexp;
                    cur_g_rb = ggml_row_bytes(g_type, static_cast<uint64_t>(D));
                    cur_u_rb = ggml_row_bytes(u_type, static_cast<uint64_t>(D));
                    row_total = SF;
                } else {
                    const auto& grp = sc.groups[static_cast<size_t>(tk.group_idx)];
                    g_base = params.gate_exps + static_cast<size_t>(grp.expert_id) * params.gate_exp_stride;
                    if (params.up_exps) {
                        u_base = params.up_exps + static_cast<size_t>(grp.expert_id) * params.up_exp_stride;
                    } else {
                        // Gemma 4 fused ffn_gate_up_exps layout: up rows follow gate rows immediately
                        u_base = g_base + static_cast<size_t>(F) * cur_g_rb;
                    }
                }

                const int32_t r0 = tk.sb * 256;
                const int32_t r1 = std::min(r0 + 256, row_total);
                const int32_t pair_base = is_sh ? tk.t0 : (sc.groups[static_cast<size_t>(tk.group_idx)].start + tk.t0);

                dispatch_nt(tk.nt, [&](auto tag) {
                    constexpr int NT_C = decltype(tag)::value;
                    const BlockQ8_1_256* xp[NT_C];
                    const float* xfp[NT_C];
                    float* ap[NT_C];
                    for (int t = 0; t < NT_C; ++t) {
                        const int32_t tok = is_sh ? (tk.t0 + t) : sc.pairs[static_cast<size_t>(pair_base + t)].tok;
                        xp[t]  = sc.x_q8.data() + static_cast<size_t>(tok) * nb_d;
                        xfp[t] = mixed_in + static_cast<size_t>(tok) * D;
                        float* base_f32 = is_sh ? (sc.sh_act_f32.data() + static_cast<size_t>(pair_base + t) * row_total)
                                                : (sc.moe_act_f32.data() + static_cast<size_t>(pair_base + t) * row_total);
                        ap[t] = base_f32 + r0;
                    }
                    eval_gate_up_rows_nt<NT_C>(g_type, g_base, cur_g_rb,
                                               u_type, u_base, cur_u_rb,
                                               xp, xfp, D, r0, r1, nb_d, is_gelu, ap);
                    if (!params.has_had_down) {
                        for (int t = 0; t < NT_C; ++t) {
                            BlockQ8_1_256* dst_q8 = is_sh
                                ? (sc.sh_act_q8.data() + static_cast<size_t>(pair_base + t) * nb_sf + tk.sb)
                                : (sc.moe_act_q8.data() + static_cast<size_t>(pair_base + t) * nb_f + tk.sb);
                            quantize_f32_to_q8_1_256(ap[t], dst_q8, 256);
                        }
                    }
                });
            }
        });
    }

    if (params.has_had_down) {
        const int32_t total_had = total_pairs + (cpu_shared ? batch : 0);
        if (total_had > 0) {
            NeonSpinPool::instance().parallel_for(8, [&, total_had, total_pairs, F, SF, nb_f, nb_sf](int tid, int nt) {
                const int32_t chunk = (total_had + nt - 1) / nt;
                const int32_t i0 = tid * chunk;
                const int32_t i1 = std::min(i0 + chunk, total_had);
                for (int32_t idx = i0; idx < i1; ++idx) {
                    if (idx < total_pairs) {
                        float* f = sc.moe_act_f32.data() + static_cast<size_t>(idx) * F;
                        fwht_f32_inplace(f, F);
                        quantize_f32_to_q8_1_256(f, sc.moe_act_q8.data() + static_cast<size_t>(idx) * nb_f, F);
                    } else {
                        const int32_t b = idx - total_pairs;
                        float* f = sc.sh_act_f32.data() + static_cast<size_t>(b) * SF;
                        fwht_f32_inplace(f, SF);
                        quantize_f32_to_q8_1_256(f, sc.sh_act_q8.data() + static_cast<size_t>(b) * nb_sf, SF);
                    }
                }
            });
        }
    }

    constexpr int32_t kRowSlice = 32;
    const int32_t n_slices = (D + kRowSlice - 1) / kRowSlice;
    const size_t sh_d_rb = cpu_shared ? ggml_row_bytes(params.sh_down_type, static_cast<uint64_t>(SF)) : 0;

    NeonSpinPool::instance().parallel_for(8, [&, n_slices, n_groups, cpu_shared, d_rb, sh_d_rb, D, F, SF, nb_f, nb_sf](int tid, int nt) {
        const int32_t chunk = (n_slices + nt - 1) / nt;
        const int32_t s0 = tid * chunk;
        const int32_t s1 = std::min(s0 + chunk, n_slices);

        for (int32_t s = s0; s < s1; ++s) {
            const int32_t d0 = s * kRowSlice;
            const int32_t d1 = std::min(d0 + kRowSlice, D);

            if (sh_down_in && shared_gate) {
                for (int32_t b = 0; b < batch; ++b) {
                    const float sg = shared_gate[b];
                    const float* src = sh_down_in + static_cast<size_t>(b) * D + d0;
                    float* dst = proj_out + static_cast<size_t>(b) * D + d0;
                    for (int32_t d = 0; d < (d1 - d0); ++d) dst[d] = sg * src[d];
                }
            } else {
                for (int32_t b = 0; b < batch; ++b) {
                    std::memset(proj_out + static_cast<size_t>(b) * D + d0, 0,
                                static_cast<size_t>(d1 - d0) * sizeof(float));
                }
            }

            if (cpu_shared) {
                for (int32_t t0 = 0; t0 < batch; t0 += 4) {
                    const int32_t nt_c = std::min(4, batch - t0);
                    dispatch_nt(nt_c, [&](auto tag) {
                        constexpr int NT_C = decltype(tag)::value;
                        const BlockQ8_1_256* ap[NT_C];
                        const float* afp[NT_C];
                        float wts[NT_C];
                        float* op[NT_C];
                        for (int t = 0; t < NT_C; ++t) {
                            const int32_t b = t0 + t;
                            ap[t]  = sc.sh_act_q8.data() + static_cast<size_t>(b) * nb_sf;
                            afp[t] = sc.sh_act_f32.data() + static_cast<size_t>(b) * SF;
                            wts[t] = shared_gate ? shared_gate[b] : 1.0f;
                            op[t]  = proj_out + static_cast<size_t>(b) * D;
                        }
                        accum_down_rows_nt<NT_C>(params.sh_down_type, params.down_shexp, sh_d_rb,
                                                 ap, afp, SF, wts, d0, d1, nb_sf, op);
                    });
                }
            }

            for (int32_t g = 0; g < n_groups; ++g) {
                const auto& grp = sc.groups[static_cast<size_t>(g)];
                const uint8_t* d_base = params.down_exps + static_cast<size_t>(grp.expert_id) * params.down_exp_stride;
                for (int32_t t0 = 0; t0 < grp.count; t0 += 4) {
                    const int32_t nt_c = std::min(4, grp.count - t0);
                    dispatch_nt(nt_c, [&](auto tag) {
                        constexpr int NT_C = decltype(tag)::value;
                        const BlockQ8_1_256* ap[NT_C];
                        const float* afp[NT_C];
                        float wts[NT_C];
                        float* op[NT_C];
                        for (int t = 0; t < NT_C; ++t) {
                            const int32_t pidx = grp.start + t0 + t;
                            const MoePairInfo& pi = sc.pairs[static_cast<size_t>(pidx)];
                            ap[t]  = sc.moe_act_q8.data() + static_cast<size_t>(pidx) * nb_f;
                            afp[t] = sc.moe_act_f32.data() + static_cast<size_t>(pidx) * F;
                            wts[t] = pi.weight;
                            op[t]  = proj_out + static_cast<size_t>(pi.tok) * D;
                        }
                        accum_down_rows_nt<NT_C>(params.down_type, d_base, d_rb,
                                                 ap, afp, F, wts, d0, d1, nb_f, op);
                    });
                }
            }
        }
    });
}

void moe_routed_forward(const MoeCpuLayerParams& params,
                        const float* mixed_in,
                        const uint32_t* topk_ids,
                        const float* topk_weights,
                        const uint32_t* topk_act_k,
                        const float* shared_gate,
                        const float* sh_down_in,
                        float* proj_out,
                        int32_t batch) {
    const MoeActivation act = extract_param_is_gelu(params)
        ? MoeActivation::GeluGlu
        : MoeActivation::SiluGlu;
    const float* dscale = extract_param_down_exps_scale(params);
    moe_routed_forward_ex(params, mixed_in, topk_ids, topk_weights, topk_act_k,
                          shared_gate, sh_down_in, proj_out, batch, act, dscale);
}

} // namespace strix::neon

// ============================================================================
// Non-x86_64 Bridge: forward strix::avx512::* to strix::neon::* when
// avx512_kernels.cpp is not compiled/linked (e.g. macOS Apple Silicon ARM64).
// Never emitted on x86 / x86_64 / AVX2 builds or when STRIX_DISABLE_AVX512_NEON_BRIDGE
// is defined so test_simd_parity and mixed targets can link both safely!
// ============================================================================
#if !defined(__x86_64__) && !defined(_M_X64) && !defined(__i386__) && !defined(_M_IX86) && !defined(__AVX2__) && !defined(STRIX_DISABLE_AVX512_NEON_BRIDGE)
namespace strix::avx512 {

void ple_prefetch_q8_0(const uint8_t* table_base, const int64_t* row_ids, int32_t n_heads, int32_t head_dim) {
    strix::neon::ple_prefetch_q8_0(table_base, row_ids, n_heads, head_dim);
}

void ple_gather_dequant_q8_0(const uint8_t* table_base, const int64_t* row_ids, int32_t n_heads, int32_t head_dim,
                             float* dst_out, float scale, bool parallel_cold) {
    strix::neon::ple_gather_dequant_q8_0(table_base, row_ids, n_heads, head_dim, dst_out, scale, parallel_cold);
}

void ple_prefetch_fp8_e4m3(const uint8_t* table_base, const int64_t* row_ids, int32_t n_heads, int32_t head_dim) {
    strix::neon::ple_prefetch_fp8_e4m3(table_base, row_ids, n_heads, head_dim);
}

void ple_gather_dequant_fp8_e4m3(const uint8_t* table_base, const int64_t* row_ids, int32_t n_heads, int32_t head_dim,
                                 float* dst_out, float scale, bool parallel_cold) {
    strix::neon::ple_gather_dequant_fp8_e4m3(table_base, row_ids, n_heads, head_dim, dst_out, scale, parallel_cold);
}

void extract_embedding_row(GgmlType type, const uint8_t* embd_base, int32_t token_id, int32_t dim, float* dst_out) {
    strix::neon::extract_embedding_row(type, embd_base, token_id, dim, dst_out);
}

void shortlist_lmhead_q4_k(const uint8_t* q4k_weights, int32_t n_rows, int32_t dim, const float* h_in,
                           float* logits_out, int32_t* out_argmax_idx, float* out_argmax_val) {
    strix::neon::shortlist_lmhead_q4_k(q4k_weights, n_rows, dim, h_in, logits_out, out_argmax_idx, out_argmax_val);
}

size_t shortlist_q4_k_packed_bytes(int32_t n_rows, int32_t dim) {
    return strix::neon::shortlist_q4_k_packed_bytes(n_rows, dim);
}

void shortlist_q4_k_pack(const uint8_t* src_q4k, uint8_t* dst_packed, int32_t n_rows, int32_t dim) {
    strix::neon::shortlist_q4_k_pack(src_q4k, dst_packed, n_rows, dim);
}

CsvSvdSelection csv_svd_select_candidates(const CsvSvdSidecarView& sidecar, const float* h_in, int32_t top_m,
                                          const int32_t* pinned_ids, int32_t n_pinned, int32_t* out_cand_ids,
                                          float* out_cand_ubs, float* scratch_all_ubs, float temperature, float log_shift) {
    return strix::neon::csv_svd_select_candidates(sidecar, h_in, top_m, pinned_ids, n_pinned,
                                                  out_cand_ids, out_cand_ubs, scratch_all_ubs, temperature, log_shift);
}

int32_t sample_greedy(const float* logits, int32_t vocab_size, float* out_max_val) {
    return strix::neon::sample_greedy(logits, vocab_size, out_max_val);
}

int32_t sample_top_k_top_p(const float* logits, int32_t vocab_size, float temperature, int32_t top_k, float top_p, uint64_t* rng_state) {
    return strix::neon::sample_top_k_top_p(logits, vocab_size, temperature, top_k, top_p, rng_state);
}

void tmac_vbmi_gemv_2bit(const uint8_t* packed_weights, const float* group_scales, const float* x_in, float* y_out,
                         int32_t n_rows, int32_t n_cols) {
    strix::neon::tmac_vbmi_gemv_2bit(packed_weights, group_scales, x_in, y_out, n_rows, n_cols);
}

void moe_routed_forward(const MoeCpuLayerParams& params, const float* mixed_in, const uint32_t* topk_ids,
                        const float* topk_weights, const uint32_t* topk_act_k, const float* shared_gate,
                        const float* sh_down_in, float* proj_out, int32_t batch) {
    strix::neon::moe_routed_forward(params, mixed_in, topk_ids, topk_weights, topk_act_k,
                                    shared_gate, sh_down_in, proj_out, batch);
}

} // namespace strix::avx512
#endif
