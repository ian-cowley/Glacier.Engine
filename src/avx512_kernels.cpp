#include "strix/avx512_kernels.h"

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
#include <immintrin.h>
#endif

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#if defined(_MSC_VER)
#pragma comment(lib, "Synchronization.lib")
#endif
#elif defined(__linux__)
#include <linux/futex.h>
#include <sched.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>
#else
#include <sys/mman.h>
#include <unistd.h>
#endif

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <numeric>
#include <thread>
#include <vector>

// ============================================================================
// Compile-time ISA & compiler portability feature gates
// ============================================================================
#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VL__) && defined(__AVX512VNNI__)
#define STRIX_HAS_AVX512_VNNI 1
#else
#define STRIX_HAS_AVX512_VNNI 0
#endif

#if STRIX_HAS_AVX512_VNNI && defined(__AVX512VBMI__)
#define STRIX_HAS_AVX512_VBMI 1
#else
#define STRIX_HAS_AVX512_VBMI 0
#endif

#if defined(__AVX2__)
#define STRIX_HAS_AVX2 1
#else
#define STRIX_HAS_AVX2 0
#endif

// MSVC /arch:AVX2 enables FMA and F16C without defining __FMA__ or __F16C__.
#if defined(__FMA__) || (defined(_MSC_VER) && defined(__AVX2__))
#define STRIX_HAS_FMA 1
#else
#define STRIX_HAS_FMA 0
#endif

#if defined(__F16C__) || (defined(_MSC_VER) && defined(__AVX2__))
#define STRIX_HAS_F16C 1
#else
#define STRIX_HAS_F16C 0
#endif

#ifdef _MSC_VER
#define STRIX_RESTRICT __restrict
#else
#define STRIX_RESTRICT __restrict__
#endif

namespace strix::avx512 {

namespace {

static_assert(sizeof(std::atomic<uint32_t>) == sizeof(uint32_t),
              "std::atomic<uint32_t> must be 4 bytes for futex / WaitOnAddress");

static inline void cpu_spin_pause() noexcept {
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
    _mm_pause();
#elif defined(__aarch64__) || defined(_M_ARM64)
#if defined(__clang__) || defined(__GNUC__)
    __builtin_arm_yield();
#else
    __yield();
#endif
#else
    std::this_thread::yield();
#endif
}

static inline void futex_wait_u32(std::atomic<uint32_t>* addr, uint32_t expected) noexcept {
#ifdef _WIN32
    uint32_t cmp = expected;
    WaitOnAddress(static_cast<void*>(addr), &cmp, sizeof(uint32_t), INFINITE);
#elif defined(__linux__)
    syscall(SYS_futex, reinterpret_cast<uint32_t*>(addr), FUTEX_WAIT_PRIVATE, expected, nullptr, nullptr, 0);
#elif defined(__cpp_lib_atomic_wait) && __cpp_lib_atomic_wait >= 201907L
    addr->wait(expected, std::memory_order_relaxed);
#else
    (void)addr;
    (void)expected;
    std::this_thread::yield();
#endif
}

static inline void futex_wake_one_u32(std::atomic<uint32_t>* addr) noexcept {
#ifdef _WIN32
    WakeByAddressSingle(static_cast<void*>(addr));
#elif defined(__linux__)
    syscall(SYS_futex, reinterpret_cast<uint32_t*>(addr), FUTEX_WAKE_PRIVATE, 1, nullptr, nullptr, 0);
#elif defined(__cpp_lib_atomic_wait) && __cpp_lib_atomic_wait >= 201907L
    addr->notify_one();
#else
    (void)addr;
#endif
}

static inline void pin_current_thread_cpu(int cpu_id) noexcept {
    thread_local int tl_last_cpu = -1;
    if (tl_last_cpu == cpu_id) return;
#ifdef _WIN32
    if (cpu_id >= 0 && cpu_id < static_cast<int>(sizeof(DWORD_PTR) * 8)) {
        const DWORD_PTR mask = static_cast<DWORD_PTR>(1) << cpu_id;
        if (SetThreadAffinityMask(GetCurrentThread(), mask) != 0) {
            tl_last_cpu = cpu_id;
        }
    }
#elif defined(__linux__)
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(cpu_id, &set);
    if (sched_setaffinity(0, sizeof(set), &set) == 0) {
        tl_last_cpu = cpu_id;
    }
#else
    (void)cpu_id;
#endif
}

#ifdef _WIN32
struct StrixMemRangeEntry {
    void*  VirtualAddress;
    size_t NumberOfBytes;
};
using PrefetchVirtualMemoryFn = BOOL (WINAPI*)(HANDLE, ULONG_PTR, StrixMemRangeEntry*, ULONG);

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

    StrixMemRangeEntry stack_entries[64];
    std::vector<StrixMemRangeEntry> heap_entries;
    StrixMemRangeEntry* entries = stack_entries;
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

// Persistent spin-then-futex/WaitOnAddress worker pool (up to 12 threads) avoiding libgomp team-resize stalls across 4T/8T/12T calls.
struct alignas(64) PoolWorkerSlot {
    std::atomic<uint64_t> done_gen{0};
    std::atomic<uint32_t> wake_seq{0};
    std::atomic<uint32_t> sleeping{0};
};

class StrixSpinPool {
public:
    static constexpr int kMaxThreads = 12;

    static StrixSpinPool& instance() {
        static StrixSpinPool pool;
        return pool;
    }

    int capacity() const noexcept { return pool_threads_; }

    template <typename Fn>
    void parallel_for(int requested_threads, Fn&& fn) noexcept {
        int n_threads = std::min(requested_threads, pool_threads_);
        if (n_threads <= 1) {
            fn(0, 1);
            return;
        }

        while (in_use_.exchange(true, std::memory_order_acquire)) {
            cpu_spin_pause();
        }

        auto thunk = +[](int tid, int nt, void* p) {
            (*static_cast<Fn*>(p))(tid, nt);
        };
        ctx_ = &fn;
        fn_ = thunk;
        const uint64_t g = ++next_gen_;
        dispatch_word_.store((g << 8) | static_cast<uint64_t>(n_threads), std::memory_order_seq_cst);

        for (int w = 1; w < n_threads; ++w) {
            if (slots_[w].sleeping.load(std::memory_order_seq_cst) != 0) {
                slots_[w].wake_seq.fetch_add(1, std::memory_order_seq_cst);
                futex_wake_one_u32(&slots_[w].wake_seq);
            }
        }

        fn(0, n_threads);

        for (int w = 1; w < n_threads; ++w) {
            while (slots_[w].done_gen.load(std::memory_order_acquire) < g) {
                cpu_spin_pause();
            }
        }

        fn_ = nullptr;
        ctx_ = nullptr;
        in_use_.store(false, std::memory_order_release);
    }

private:
    StrixSpinPool() {
        const unsigned hw = std::thread::hardware_concurrency();
        pool_threads_ = hw > 0 ? std::min<int>(static_cast<int>(hw), kMaxThreads) : kMaxThreads;
        for (int w = 1; w < pool_threads_; ++w) {
            workers_[w] = std::thread([this, w]() { worker_loop(w); });
        }
    }

    ~StrixSpinPool() {
        fn_ = nullptr;
        ctx_ = nullptr;
        stop_.store(true, std::memory_order_seq_cst);
        const uint64_t g = ++next_gen_;
        dispatch_word_.store((g << 8) | static_cast<uint64_t>(pool_threads_), std::memory_order_seq_cst);
        for (int w = 1; w < pool_threads_; ++w) {
            slots_[w].wake_seq.fetch_add(1, std::memory_order_seq_cst);
            futex_wake_one_u32(&slots_[w].wake_seq);
        }
        for (int w = 1; w < pool_threads_; ++w) {
            if (workers_[w].joinable()) workers_[w].join();
        }
    }

    void worker_loop(int tid) noexcept {
        pin_current_thread_cpu(tid);

        uint64_t seen = 0;
        while (!stop_.load(std::memory_order_relaxed)) {
            uint64_t dw = 0;
            uint64_t g = seen;
            int nt = 0;

            for (int s = 0; s < 16384; ++s) {
                if (stop_.load(std::memory_order_relaxed)) break;
                dw = dispatch_word_.load(std::memory_order_acquire);
                g = dw >> 8;
                nt = static_cast<int>(dw & 0xFFu);
                if (g != seen && tid < nt)
                    break;
                if (g != seen && tid >= nt)
                    seen = g;
                cpu_spin_pause();
            }

            if (stop_.load(std::memory_order_acquire)) break;

            if (g == seen || tid >= nt) {
                const uint32_t seq = slots_[tid].wake_seq.load(std::memory_order_seq_cst);
                slots_[tid].sleeping.store(1, std::memory_order_seq_cst);
                dw = dispatch_word_.load(std::memory_order_seq_cst);
                g = dw >> 8;
                nt = static_cast<int>(dw & 0xFFu);
                const bool stopping = stop_.load(std::memory_order_seq_cst);
                if (!stopping && (g == seen || tid >= nt)) {
                    seen = g;
                    futex_wait_u32(&slots_[tid].wake_seq, seq);
                }
                slots_[tid].sleeping.store(0, std::memory_order_release);
                if (stop_.load(std::memory_order_acquire)) break;
                dw = dispatch_word_.load(std::memory_order_acquire);
                g = dw >> 8;
                nt = static_cast<int>(dw & 0xFFu);
                if (g == seen || tid >= nt) {
                    seen = g;
                    continue;
                }
            }

            if (stop_.load(std::memory_order_acquire)) break;
            seen = g;
            auto f = fn_;
            void* c = ctx_;
            if (f) f(tid, nt, c);
            slots_[tid].done_gen.store(seen, std::memory_order_release);
        }
    }

    int pool_threads_ = kMaxThreads;
    uint64_t next_gen_ = 0;
    alignas(64) std::atomic<bool> in_use_{false};
    alignas(64) std::atomic<bool> stop_{false};
    alignas(64) std::atomic<uint64_t> dispatch_word_{0};
    void (*fn_)(int, int, void*) = nullptr;
    void* ctx_ = nullptr;
    PoolWorkerSlot slots_[kMaxThreads]{};
    std::thread workers_[kMaxThreads]{};
};

static inline float fp16_to_fp32(uint16_t h) noexcept {
#if STRIX_HAS_F16C
#if defined(_MSC_VER)
    return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(static_cast<int>(h))));
#else
    return _cvtsh_ss(h);
#endif
#else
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
#endif
}

static inline float bf16_to_fp32(uint16_t b) noexcept {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

// ============================================================================
// Exact GGML packed block definitions
// ============================================================================
#ifdef _MSC_VER
#pragma pack(push, 1)
#define STRIX_PACKED
#else
#define STRIX_PACKED __attribute__((packed))
#endif

struct STRIX_PACKED BlockQ8_0 {
    uint16_t d;
    int8_t   qs[32];
};
static_assert(sizeof(BlockQ8_0) == 34);

struct STRIX_PACKED BlockQ4_0 {
    uint16_t d;
    uint8_t  qs[16];
};
static_assert(sizeof(BlockQ4_0) == 18);

struct STRIX_PACKED BlockIQ4_NL {
    uint16_t d;
    uint8_t  qs[16];
};
static_assert(sizeof(BlockIQ4_NL) == 18);

struct STRIX_PACKED BlockQ3_K {
    uint8_t  hmask[32];
    uint8_t  qs[64];
    uint8_t  scales[12];
    uint16_t d;
};
static_assert(sizeof(BlockQ3_K) == 110);

struct STRIX_PACKED BlockQ4_K {
    uint16_t d;
    uint16_t dmin;
    uint8_t  scales[12];
    uint8_t  qs[128];
};
static_assert(sizeof(BlockQ4_K) == 144);

struct STRIX_PACKED BlockQ5_K {
    uint16_t d;
    uint16_t dmin;
    uint8_t  scales[12];
    uint8_t  qh[32];
    uint8_t  qs[128];
};
static_assert(sizeof(BlockQ5_K) == 176);

struct STRIX_PACKED BlockQ6_K {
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
    int8_t  qs[256];     // 64-byte aligned for _mm512_load_si512 / _mm256_load_si256
    float   d;
    int16_t bsums[16];
};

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

#if !STRIX_HAS_AVX512_VNNI && STRIX_HAS_AVX2
static inline float hsum256_ps(__m256 v) noexcept {
    const __m128 lo = _mm256_castps256_ps128(v);
    const __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    __m128 sh = _mm_movehdup_ps(s);
    s = _mm_add_ps(s, sh);
    sh = _mm_movehl_ps(sh, s);
    s = _mm_add_ss(s, sh);
    return _mm_cvtss_f32(s);
}

static inline float hmax256_ps(__m256 v) noexcept {
    const __m128 lo = _mm256_castps256_ps128(v);
    const __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 m = _mm_max_ps(lo, hi);
    __m128 sh = _mm_movehdup_ps(m);
    m = _mm_max_ps(m, sh);
    sh = _mm_movehl_ps(sh, m);
    m = _mm_max_ss(m, sh);
    return _mm_cvtss_f32(m);
}

static inline int32_t hsum256_epi32(__m256i v) noexcept {
    const __m128i lo = _mm256_castsi256_si128(v);
    const __m128i hi = _mm256_extracti128_si256(v, 1);
    __m128i s = _mm_add_epi32(lo, hi);
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(1, 0, 3, 2)));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(2, 3, 0, 1)));
    return _mm_cvtsi128_si32(s);
}

static inline __m256 strix_fmadd_ps(__m256 a, __m256 b, __m256 c) noexcept {
#if STRIX_HAS_FMA
    return _mm256_fmadd_ps(a, b, c);
#else
    return _mm256_add_ps(_mm256_mul_ps(a, b), c);
#endif
}

static inline __m256 strix_fnmadd_ps(__m256 a, __m256 b, __m256 c) noexcept {
#if STRIX_HAS_FMA
    return _mm256_fnmadd_ps(a, b, c);
#else
    return _mm256_sub_ps(c, _mm256_mul_ps(a, b));
#endif
}

static inline __m128i pack_16xi32_to_i8(__m256i i0, __m256i i1) noexcept {
    const __m128i p0 = _mm_packs_epi32(_mm256_castsi256_si128(i0), _mm256_extracti128_si256(i0, 1));
    const __m128i p1 = _mm_packs_epi32(_mm256_castsi256_si128(i1), _mm256_extracti128_si256(i1, 1));
    return _mm_packs_epi16(p0, p1);
}
#endif

// ============================================================================
// Dequant Q8_0 row
// ============================================================================
static inline void dequant_q8_0_row(const uint8_t* row_ptr, int32_t dim, float* dst, float scale) noexcept {
    const int32_t nb = dim / 32;
#if STRIX_HAS_AVX512_VNNI
    for (int32_t b = 0; b < nb; ++b) {
        const auto* blk = reinterpret_cast<const BlockQ8_0*>(row_ptr + static_cast<size_t>(b) * 34);
        const __m512 vs = _mm512_set1_ps(fp16_to_fp32(blk->d) * scale);
        const __m128i lo = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk->qs + 0));
        const __m128i hi = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk->qs + 16));
        const __m512 f0 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(lo)), vs);
        const __m512 f1 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(hi)), vs);
        _mm512_storeu_ps(dst + b * 32 + 0,  f0);
        _mm512_storeu_ps(dst + b * 32 + 16, f1);
    }
#elif STRIX_HAS_AVX2
    for (int32_t b = 0; b < nb; ++b) {
        const auto* blk = reinterpret_cast<const BlockQ8_0*>(row_ptr + static_cast<size_t>(b) * 34);
        const __m256 vs = _mm256_set1_ps(fp16_to_fp32(blk->d) * scale);
        const __m128i q0 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(blk->qs + 0));
        const __m128i q1 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(blk->qs + 8));
        const __m128i q2 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(blk->qs + 16));
        const __m128i q3 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(blk->qs + 24));
        _mm256_storeu_ps(dst + b * 32 +  0, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q0)), vs));
        _mm256_storeu_ps(dst + b * 32 +  8, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q1)), vs));
        _mm256_storeu_ps(dst + b * 32 + 16, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q2)), vs));
        _mm256_storeu_ps(dst + b * 32 + 24, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q3)), vs));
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

// ============================================================================
// Dequant FP8 E4M3FN row
// ============================================================================
static inline void dequant_fp8_e4m3_row(const uint8_t* row_ptr, int32_t dim, float* dst, float scale) noexcept {
#if STRIX_HAS_AVX512_VNNI
    const __m512i v_mask7f   = _mm512_set1_epi32(0x7F);
    const __m512i v_mask80   = _mm512_set1_epi32(0x80);
    const __m512i v_8        = _mm512_set1_epi32(8);
    const __m512i v_nan      = _mm512_set1_epi32(0x7F);
    const __m512i v_exp_bias = _mm512_set1_epi32(120 << 23);
    const __m512  v_scale    = _mm512_set1_ps(scale);
    const __m512  v_subscale = _mm512_set1_ps(scale * (1.0f / 512.0f));

    int32_t i = 0;
    for (; i + 16 <= dim; i += 16) {
        const __m128i raw8  = _mm_loadu_si128(reinterpret_cast<const __m128i*>(row_ptr + i));
        const __m512i b     = _mm512_cvtepu8_epi32(raw8);
        const __m512i u     = _mm512_and_si512(b, v_mask7f);
        const __m512i sign  = _mm512_slli_epi32(_mm512_and_si512(b, v_mask80), 24);

        const __mmask16 k_sub = _mm512_cmplt_epu32_mask(u, v_8);
        const __mmask16 k_ok  = _mm512_cmpneq_epi32_mask(u, v_nan);

        const __m512i norm_bits = _mm512_add_epi32(_mm512_slli_epi32(u, 20), v_exp_bias);
        const __m512  norm_mag  = _mm512_mul_ps(_mm512_castsi512_ps(norm_bits), v_scale);
        const __m512  sub_mag   = _mm512_mul_ps(_mm512_cvtepi32_ps(u), v_subscale);

        const __m512  mag      = _mm512_mask_blend_ps(k_sub, norm_mag, sub_mag);
        const __m512i signed_i = _mm512_xor_si512(_mm512_castps_si512(mag), sign);
        const __m512  out_v    = _mm512_maskz_mov_ps(k_ok, _mm512_castsi512_ps(signed_i));
        _mm512_storeu_ps(dst + i, out_v);
    }
    for (; i < dim; ++i) {
        dst[i] = fp8_e4m3fn_to_fp32_scalar(row_ptr[i]) * scale;
    }
#elif STRIX_HAS_AVX2
    const __m256i v_mask7f   = _mm256_set1_epi32(0x7F);
    const __m256i v_mask80   = _mm256_set1_epi32(0x80);
    const __m256i v_8        = _mm256_set1_epi32(8);
    const __m256i v_nan      = _mm256_set1_epi32(0x7F);
    const __m256i v_exp_bias = _mm256_set1_epi32(120 << 23);
    const __m256  v_scale    = _mm256_set1_ps(scale);
    const __m256  v_subscale = _mm256_set1_ps(scale * (1.0f / 512.0f));

    int32_t i = 0;
    for (; i + 8 <= dim; i += 8) {
        const __m128i raw8  = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(row_ptr + i));
        const __m256i b     = _mm256_cvtepu8_epi32(raw8);
        const __m256i u     = _mm256_and_si256(b, v_mask7f);
        const __m256i sign  = _mm256_slli_epi32(_mm256_and_si256(b, v_mask80), 24);

        const __m256i m_sub = _mm256_cmpgt_epi32(v_8, u);
        const __m256i m_nan = _mm256_cmpeq_epi32(u, v_nan);

        const __m256i norm_bits = _mm256_add_epi32(_mm256_slli_epi32(u, 20), v_exp_bias);
        const __m256  norm_mag  = _mm256_mul_ps(_mm256_castsi256_ps(norm_bits), v_scale);
        const __m256  sub_mag   = _mm256_mul_ps(_mm256_cvtepi32_ps(u), v_subscale);

        const __m256  mag      = _mm256_blendv_ps(norm_mag, sub_mag, _mm256_castsi256_ps(m_sub));
        const __m256i signed_i = _mm256_xor_si256(_mm256_castps_si256(mag), sign);
        const __m256i out_i    = _mm256_andnot_si256(m_nan, signed_i);
        _mm256_storeu_ps(dst + i, _mm256_castsi256_ps(out_i));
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
// Activation F32 -> Q8_K quantization
// ============================================================================
static inline void quantize_f32_to_q8_k(const float* x, BlockQ8_K_Act* out, int32_t K) noexcept {
    const int32_t nb = K / 256;
#if STRIX_HAS_AVX512_VNNI
    const __m512 sign_mask = _mm512_set1_ps(-0.0f);
    const __m512i v_min = _mm512_set1_epi32(-127);
    const __m512i v_max = _mm512_set1_epi32(127);

    for (int32_t b = 0; b < nb; ++b) {
        const float* xb = x + b * 256;
        __m512 amax_v = _mm512_setzero_ps();
        for (int i = 0; i < 256; i += 16) {
            __m512 v = _mm512_andnot_ps(sign_mask, _mm512_loadu_ps(xb + i));
            amax_v = _mm512_max_ps(amax_v, v);
        }
        const float amax = _mm512_reduce_max_ps(amax_v);
        const float d = amax / 127.0f;
        const float id = (d > 0.0f) ? (1.0f / d) : 0.0f;
        out[b].d = d;
        const __m512 vid = _mm512_set1_ps(id);

        for (int g = 0; g < 16; ++g) {
            __m512 vf = _mm512_mul_ps(_mm512_loadu_ps(xb + g * 16), vid);
            __m512i vi = _mm512_cvtps_epi32(vf); // round to nearest even
            vi = _mm512_max_epi32(v_min, _mm512_min_epi32(v_max, vi));
            out[b].bsums[g] = static_cast<int16_t>(_mm512_reduce_add_epi32(vi));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(out[b].qs + g * 16), _mm512_cvtepi32_epi8(vi));
        }
    }
#elif STRIX_HAS_AVX2
    const __m256 sign_mask = _mm256_set1_ps(-0.0f);
    const __m256i v_min = _mm256_set1_epi32(-127);
    const __m256i v_max = _mm256_set1_epi32(127);

    for (int32_t b = 0; b < nb; ++b) {
        const float* xb = x + b * 256;
        __m256 amax0 = _mm256_setzero_ps();
        __m256 amax1 = _mm256_setzero_ps();
        for (int i = 0; i < 256; i += 16) {
            amax0 = _mm256_max_ps(amax0, _mm256_andnot_ps(sign_mask, _mm256_loadu_ps(xb + i + 0)));
            amax1 = _mm256_max_ps(amax1, _mm256_andnot_ps(sign_mask, _mm256_loadu_ps(xb + i + 8)));
        }
        const float amax = hmax256_ps(_mm256_max_ps(amax0, amax1));
        const float d = amax / 127.0f;
        const float id = (d > 0.0f) ? (1.0f / d) : 0.0f;
        out[b].d = d;
        const __m256 vid = _mm256_set1_ps(id);

        for (int g = 0; g < 16; ++g) {
            __m256i i0 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(xb + g * 16 + 0), vid));
            __m256i i1 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(xb + g * 16 + 8), vid));
            i0 = _mm256_max_epi32(v_min, _mm256_min_epi32(v_max, i0));
            i1 = _mm256_max_epi32(v_min, _mm256_min_epi32(v_max, i1));
            out[b].bsums[g] = static_cast<int16_t>(hsum256_epi32(_mm256_add_epi32(i0, i1)));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(out[b].qs + g * 16), pack_16xi32_to_i8(i0, i1));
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

// ============================================================================
// Q4_K x Q8_K 4-row unrolled GEMV & 1-row dot product
// ============================================================================
static inline void gemv_q4_k_4rows(
    const BlockQ4_K* STRIX_RESTRICT w0,
    const BlockQ4_K* STRIX_RESTRICT w1,
    const BlockQ4_K* STRIX_RESTRICT w2,
    const BlockQ4_K* STRIX_RESTRICT w3,
    const BlockQ8_K_Act* STRIX_RESTRICT x,
    int32_t nb,
    float* STRIX_RESTRICT y0,
    float* STRIX_RESTRICT y1,
    float* STRIX_RESTRICT y2,
    float* STRIX_RESTRICT y3) noexcept
{
#if STRIX_HAS_AVX512_VNNI
    // True 512-bit AVX-512 VNNI (_mm512_dpbusd_epi32) Q4_K 4-row unrolled GEMV kernel
    __m512 accf0 = _mm512_setzero_ps();
    __m512 accf1 = _mm512_setzero_ps();
    __m512 accf2 = _mm512_setzero_ps();
    __m512 accf3 = _mm512_setzero_ps();
    float msum0 = 0.0f, msum1 = 0.0f, msum2 = 0.0f, msum3 = 0.0f;
    const __m256i m0f = _mm256_set1_epi8(0x0F);

    for (int32_t b = 0; b < nb; ++b) {
        const __m512i xv0 = _mm512_load_si512(x[b].qs + 0);
        const __m512i xv1 = _mm512_load_si512(x[b].qs + 64);
        const __m512i xv2 = _mm512_load_si512(x[b].qs + 128);
        const __m512i xv3 = _mm512_load_si512(x[b].qs + 192);
        const __m512i xvs[4] = {xv0, xv1, xv2, xv3};
        const float xd = x[b].d;

        int32_t bs[8];
        for (int s = 0; s < 8; ++s) {
            bs[s] = static_cast<int32_t>(x[b].bsums[2 * s]) + static_cast<int32_t>(x[b].bsums[2 * s + 1]);
        }

        auto proc = [&](const BlockQ4_K& blk, __m512& accf, float& msum) {
            uint8_t sc[8], mn[8];
            for (int j = 0; j < 4; ++j) {
                sc[j] = blk.scales[j] & 63;
                mn[j] = blk.scales[j + 4] & 63;
            }
            for (int j = 4; j < 8; ++j) {
                sc[j] = static_cast<uint8_t>((blk.scales[j + 4] & 0x0F) | ((blk.scales[j - 4] >> 6) << 4));
                mn[j] = static_cast<uint8_t>((blk.scales[j + 4] >> 4)   | ((blk.scales[j] >> 6) << 4));
            }
            int32_t m_dot = 0;
            for (int s = 0; s < 8; ++s) m_dot += static_cast<int32_t>(mn[s]) * bs[s];

            __m512i sumi = _mm512_setzero_si512();
            for (int j = 0; j < 4; ++j) {
                __m256i q256 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk.qs + j * 32));
                __m256i lo = _mm256_and_si256(q256, m0f);
                __m256i hi = _mm256_and_si256(_mm256_srli_epi16(q256, 4), m0f);
                __m512i q512 = _mm512_inserti64x4(_mm512_castsi256_si512(lo), hi, 1);
                __m512i dp = _mm512_dpbusd_epi32(_mm512_setzero_si512(), q512, xvs[j]);
                __m512i sc512 = _mm512_inserti64x4(
                    _mm512_castsi256_si512(_mm256_set1_epi32(static_cast<int32_t>(sc[2 * j]))),
                    _mm256_set1_epi32(static_cast<int32_t>(sc[2 * j + 1])), 1);
                sumi = _mm512_add_epi32(sumi, _mm512_mullo_epi32(dp, sc512));
            }
            const float dd = fp16_to_fp32(blk.d) * xd;
            const float dm = fp16_to_fp32(blk.dmin) * xd;
            accf = _mm512_fmadd_ps(_mm512_cvtepi32_ps(sumi), _mm512_set1_ps(dd), accf);
            msum -= dm * static_cast<float>(m_dot);
        };

        proc(w0[b], accf0, msum0);
        proc(w1[b], accf1, msum1);
        proc(w2[b], accf2, msum2);
        proc(w3[b], accf3, msum3);
    }

    *y0 = _mm512_reduce_add_ps(accf0) + msum0;
    *y1 = _mm512_reduce_add_ps(accf1) + msum1;
    *y2 = _mm512_reduce_add_ps(accf2) + msum2;
    *y3 = _mm512_reduce_add_ps(accf3) + msum3;
#elif STRIX_HAS_AVX2
    // AVX2 + FMA 4-row unrolled Q4_K GEMV using vpmaddubsw + vpmaddwd (zero overflow: max lane ~3.84M)
    __m256 accf0 = _mm256_setzero_ps();
    __m256 accf1 = _mm256_setzero_ps();
    __m256 accf2 = _mm256_setzero_ps();
    __m256 accf3 = _mm256_setzero_ps();
    float msum0 = 0.0f, msum1 = 0.0f, msum2 = 0.0f, msum3 = 0.0f;
    const __m256i m0f = _mm256_set1_epi8(0x0F);

    for (int32_t b = 0; b < nb; ++b) {
        const __m256i xvs[8] = {
            _mm256_load_si256(reinterpret_cast<const __m256i*>(x[b].qs +   0)),
            _mm256_load_si256(reinterpret_cast<const __m256i*>(x[b].qs +  32)),
            _mm256_load_si256(reinterpret_cast<const __m256i*>(x[b].qs +  64)),
            _mm256_load_si256(reinterpret_cast<const __m256i*>(x[b].qs +  96)),
            _mm256_load_si256(reinterpret_cast<const __m256i*>(x[b].qs + 128)),
            _mm256_load_si256(reinterpret_cast<const __m256i*>(x[b].qs + 160)),
            _mm256_load_si256(reinterpret_cast<const __m256i*>(x[b].qs + 192)),
            _mm256_load_si256(reinterpret_cast<const __m256i*>(x[b].qs + 224))
        };
        const float xd = x[b].d;

        int32_t bs[8];
        for (int s = 0; s < 8; ++s) {
            bs[s] = static_cast<int32_t>(x[b].bsums[2 * s]) + static_cast<int32_t>(x[b].bsums[2 * s + 1]);
        }

        auto proc = [&](const BlockQ4_K& blk, __m256& accf, float& msum) {
            uint8_t sc[8], mn[8];
            for (int j = 0; j < 4; ++j) {
                sc[j] = blk.scales[j] & 63;
                mn[j] = blk.scales[j + 4] & 63;
            }
            for (int j = 4; j < 8; ++j) {
                sc[j] = static_cast<uint8_t>((blk.scales[j + 4] & 0x0F) | ((blk.scales[j - 4] >> 6) << 4));
                mn[j] = static_cast<uint8_t>((blk.scales[j + 4] >> 4)   | ((blk.scales[j] >> 6) << 4));
            }
            int32_t m_dot = 0;
            for (int s = 0; s < 8; ++s) m_dot += static_cast<int32_t>(mn[s]) * bs[s];

            __m256i sumi = _mm256_setzero_si256();
            for (int j = 0; j < 4; ++j) {
                const __m256i q256 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk.qs + j * 32));
                const __m256i lo = _mm256_and_si256(q256, m0f);
                const __m256i hi = _mm256_and_si256(_mm256_srli_epi16(q256, 4), m0f);
                const __m256i p_lo = _mm256_maddubs_epi16(lo, xvs[2 * j + 0]);
                const __m256i p_hi = _mm256_maddubs_epi16(hi, xvs[2 * j + 1]);
                const __m256i s_lo = _mm256_madd_epi16(p_lo, _mm256_set1_epi16(static_cast<int16_t>(sc[2 * j + 0])));
                const __m256i s_hi = _mm256_madd_epi16(p_hi, _mm256_set1_epi16(static_cast<int16_t>(sc[2 * j + 1])));
                sumi = _mm256_add_epi32(sumi, _mm256_add_epi32(s_lo, s_hi));
            }
            const float dd = fp16_to_fp32(blk.d) * xd;
            const float dm = fp16_to_fp32(blk.dmin) * xd;
            accf = strix_fmadd_ps(_mm256_cvtepi32_ps(sumi), _mm256_set1_ps(dd), accf);
            msum -= dm * static_cast<float>(m_dot);
        };

        proc(w0[b], accf0, msum0);
        proc(w1[b], accf1, msum1);
        proc(w2[b], accf2, msum2);
        proc(w3[b], accf3, msum3);
    }

    *y0 = hsum256_ps(accf0) + msum0;
    *y1 = hsum256_ps(accf1) + msum1;
    *y2 = hsum256_ps(accf2) + msum2;
    *y3 = hsum256_ps(accf3) + msum3;
#else
    auto dot1 = [&](const BlockQ4_K* w) -> float {
        float acc = 0.0f;
        for (int32_t b = 0; b < nb; ++b) {
            const BlockQ4_K& blk = w[b];
            uint8_t sc[8], mn[8];
            for (int j = 0; j < 4; ++j) {
                sc[j] = blk.scales[j] & 63;
                mn[j] = blk.scales[j + 4] & 63;
            }
            for (int j = 4; j < 8; ++j) {
                sc[j] = static_cast<uint8_t>((blk.scales[j + 4] & 0x0F) | ((blk.scales[j - 4] >> 6) << 4));
                mn[j] = static_cast<uint8_t>((blk.scales[j + 4] >> 4)   | ((blk.scales[j] >> 6) << 4));
            }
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
    };
    *y0 = dot1(w0);
    *y1 = dot1(w1);
    *y2 = dot1(w2);
    *y3 = dot1(w3);
#endif
}

static inline float dot_q4_k_1row(
    const BlockQ4_K* STRIX_RESTRICT w,
    const BlockQ8_K_Act* STRIX_RESTRICT x,
    int32_t nb) noexcept
{
#if STRIX_HAS_AVX512_VNNI
    __m512 accf = _mm512_setzero_ps();
    float msum = 0.0f;
    const __m256i m0f = _mm256_set1_epi8(0x0F);

    for (int32_t b = 0; b < nb; ++b) {
        const BlockQ4_K& blk = w[b];
        uint8_t sc[8], mn[8];
        for (int j = 0; j < 4; ++j) { sc[j] = blk.scales[j] & 63; mn[j] = blk.scales[j + 4] & 63; }
        for (int j = 4; j < 8; ++j) {
            sc[j] = static_cast<uint8_t>((blk.scales[j + 4] & 0x0F) | ((blk.scales[j - 4] >> 6) << 4));
            mn[j] = static_cast<uint8_t>((blk.scales[j + 4] >> 4)   | ((blk.scales[j] >> 6) << 4));
        }
        int32_t m_dot = 0;
        for (int s = 0; s < 8; ++s) {
            m_dot += static_cast<int32_t>(mn[s]) *
                     (static_cast<int32_t>(x[b].bsums[2 * s]) + static_cast<int32_t>(x[b].bsums[2 * s + 1]));
        }
        __m512i sumi = _mm512_setzero_si512();
        for (int j = 0; j < 4; ++j) {
            __m512i xv = _mm512_load_si512(x[b].qs + j * 64);
            __m256i q256 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk.qs + j * 32));
            __m256i lo = _mm256_and_si256(q256, m0f);
            __m256i hi = _mm256_and_si256(_mm256_srli_epi16(q256, 4), m0f);
            __m512i q512 = _mm512_inserti64x4(_mm512_castsi256_si512(lo), hi, 1);
            __m512i dp = _mm512_dpbusd_epi32(_mm512_setzero_si512(), q512, xv);
            __m512i sc512 = _mm512_inserti64x4(
                _mm512_castsi256_si512(_mm256_set1_epi32(static_cast<int32_t>(sc[2 * j]))),
                _mm256_set1_epi32(static_cast<int32_t>(sc[2 * j + 1])), 1);
            sumi = _mm512_add_epi32(sumi, _mm512_mullo_epi32(dp, sc512));
        }
        const float dd = fp16_to_fp32(blk.d) * x[b].d;
        const float dm = fp16_to_fp32(blk.dmin) * x[b].d;
        accf = _mm512_fmadd_ps(_mm512_cvtepi32_ps(sumi), _mm512_set1_ps(dd), accf);
        msum -= dm * static_cast<float>(m_dot);
    }
    return _mm512_reduce_add_ps(accf) + msum;
#elif STRIX_HAS_AVX2
    __m256 accf = _mm256_setzero_ps();
    float msum = 0.0f;
    const __m256i m0f = _mm256_set1_epi8(0x0F);

    for (int32_t b = 0; b < nb; ++b) {
        const BlockQ4_K& blk = w[b];
        uint8_t sc[8], mn[8];
        for (int j = 0; j < 4; ++j) { sc[j] = blk.scales[j] & 63; mn[j] = blk.scales[j + 4] & 63; }
        for (int j = 4; j < 8; ++j) {
            sc[j] = static_cast<uint8_t>((blk.scales[j + 4] & 0x0F) | ((blk.scales[j - 4] >> 6) << 4));
            mn[j] = static_cast<uint8_t>((blk.scales[j + 4] >> 4)   | ((blk.scales[j] >> 6) << 4));
        }
        int32_t m_dot = 0;
        for (int s = 0; s < 8; ++s) {
            m_dot += static_cast<int32_t>(mn[s]) *
                     (static_cast<int32_t>(x[b].bsums[2 * s]) + static_cast<int32_t>(x[b].bsums[2 * s + 1]));
        }
        __m256i sumi = _mm256_setzero_si256();
        for (int j = 0; j < 4; ++j) {
            const __m256i xv_lo = _mm256_load_si256(reinterpret_cast<const __m256i*>(x[b].qs + j * 64 + 0));
            const __m256i xv_hi = _mm256_load_si256(reinterpret_cast<const __m256i*>(x[b].qs + j * 64 + 32));
            const __m256i q256 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk.qs + j * 32));
            const __m256i lo = _mm256_and_si256(q256, m0f);
            const __m256i hi = _mm256_and_si256(_mm256_srli_epi16(q256, 4), m0f);
            const __m256i p_lo = _mm256_maddubs_epi16(lo, xv_lo);
            const __m256i p_hi = _mm256_maddubs_epi16(hi, xv_hi);
            const __m256i s_lo = _mm256_madd_epi16(p_lo, _mm256_set1_epi16(static_cast<int16_t>(sc[2 * j + 0])));
            const __m256i s_hi = _mm256_madd_epi16(p_hi, _mm256_set1_epi16(static_cast<int16_t>(sc[2 * j + 1])));
            sumi = _mm256_add_epi32(sumi, _mm256_add_epi32(s_lo, s_hi));
        }
        const float dd = fp16_to_fp32(blk.d) * x[b].d;
        const float dm = fp16_to_fp32(blk.dmin) * x[b].d;
        accf = strix_fmadd_ps(_mm256_cvtepi32_ps(sumi), _mm256_set1_ps(dd), accf);
        msum -= dm * static_cast<float>(m_dot);
    }
    return hsum256_ps(accf) + msum;
#else
    float acc = 0.0f;
    for (int32_t b = 0; b < nb; ++b) {
        const BlockQ4_K& blk = w[b];
        uint8_t sc[8], mn[8];
        for (int j = 0; j < 4; ++j) { sc[j] = blk.scales[j] & 63; mn[j] = blk.scales[j + 4] & 63; }
        for (int j = 4; j < 8; ++j) {
            sc[j] = static_cast<uint8_t>((blk.scales[j + 4] & 0x0F) | ((blk.scales[j - 4] >> 6) << 4));
            mn[j] = static_cast<uint8_t>((blk.scales[j + 4] >> 4)   | ((blk.scales[j] >> 6) << 4));
        }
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

// ============================================================================
// Vector dot products & reductions (CSV-SVD helpers)
// ============================================================================
static inline float dot_f32(const float* STRIX_RESTRICT a, const float* STRIX_RESTRICT b, int32_t n) noexcept {
#if STRIX_HAS_AVX512_VNNI
    __m512 acc0 = _mm512_setzero_ps();
    __m512 acc1 = _mm512_setzero_ps();
    int32_t i = 0;
    for (; i + 32 <= n; i += 32) {
        acc0 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i),      _mm512_loadu_ps(b + i),      acc0);
        acc1 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i + 16), _mm512_loadu_ps(b + i + 16), acc1);
    }
    for (; i + 16 <= n; i += 16) {
        acc0 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i), _mm512_loadu_ps(b + i), acc0);
    }
    float sum = _mm512_reduce_add_ps(_mm512_add_ps(acc0, acc1));
    for (; i < n; ++i) sum += a[i] * b[i];
    return sum;
#elif STRIX_HAS_AVX2
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    int32_t i = 0;
    for (; i + 16 <= n; i += 16) {
        acc0 = strix_fmadd_ps(_mm256_loadu_ps(a + i),     _mm256_loadu_ps(b + i),     acc0);
        acc1 = strix_fmadd_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8), acc1);
    }
    for (; i + 8 <= n; i += 8) {
        acc0 = strix_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc0);
    }
    float sum = hsum256_ps(_mm256_add_ps(acc0, acc1));
    for (; i < n; ++i) sum += a[i] * b[i];
    return sum;
#else
    float sum = 0.0f;
    for (int32_t i = 0; i < n; ++i) sum += a[i] * b[i];
    return sum;
#endif
}

static inline float dot_f16_f32(const uint16_t* STRIX_RESTRICT a_f16, const float* STRIX_RESTRICT b, int32_t n) noexcept {
#if STRIX_HAS_AVX512_VNNI
    __m512 acc0 = _mm512_setzero_ps();
    __m512 acc1 = _mm512_setzero_ps();
    int32_t i = 0;
    for (; i + 32 <= n; i += 32) {
        __m512 va0 = _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(a_f16 + i)));
        __m512 va1 = _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(a_f16 + i + 16)));
        acc0 = _mm512_fmadd_ps(va0, _mm512_loadu_ps(b + i),      acc0);
        acc1 = _mm512_fmadd_ps(va1, _mm512_loadu_ps(b + i + 16), acc1);
    }
    for (; i + 16 <= n; i += 16) {
        __m512 va = _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(a_f16 + i)));
        acc0 = _mm512_fmadd_ps(va, _mm512_loadu_ps(b + i), acc0);
    }
    float sum = _mm512_reduce_add_ps(_mm512_add_ps(acc0, acc1));
    for (; i < n; ++i) sum += fp16_to_fp32(a_f16[i]) * b[i];
    return sum;
#elif STRIX_HAS_AVX2 && STRIX_HAS_F16C
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    int32_t i = 0;
    for (; i + 16 <= n; i += 16) {
        const __m256 va0 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(a_f16 + i)));
        const __m256 va1 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(a_f16 + i + 8)));
        acc0 = strix_fmadd_ps(va0, _mm256_loadu_ps(b + i),     acc0);
        acc1 = strix_fmadd_ps(va1, _mm256_loadu_ps(b + i + 8), acc1);
    }
    for (; i + 8 <= n; i += 8) {
        const __m256 va = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(a_f16 + i)));
        acc0 = strix_fmadd_ps(va, _mm256_loadu_ps(b + i), acc0);
    }
    float sum = hsum256_ps(_mm256_add_ps(acc0, acc1));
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
    alignas(64) float p01[16];
    for (int q1 = 0; q1 < 4; ++q1) {
        for (int q0 = 0; q0 < 4; ++q0) {
            p01[q1 * 4 + q0] = TMAC_LEVELS_2B[q0] * s0 + TMAC_LEVELS_2B[q1] * s1;
        }
    }
#if STRIX_HAS_AVX512_VNNI
    const __m512 v01 = _mm512_load_ps(p01);
    const __m512i mn = _mm512_set1_epi32(-31);
    const __m512i mx = _mm512_set1_epi32(31);
    auto pack16 = [&](float c2, int8_t* dst) {
        __m512i vi = _mm512_cvtps_epi32(_mm512_add_ps(v01, _mm512_set1_ps(c2 * s2)));
        vi = _mm512_max_epi32(mn, _mm512_min_epi32(mx, vi));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst), _mm512_cvtepi32_epi8(vi));
    };
    pack16(-3.0f, lut + 0);
    pack16(-1.0f, lut + 16);
    pack16( 1.0f, lut + 32);
    pack16( 3.0f, lut + 48);
#elif STRIX_HAS_AVX2
    const __m256 v01_lo = _mm256_load_ps(p01 + 0);
    const __m256 v01_hi = _mm256_load_ps(p01 + 8);
    const __m256i mn = _mm256_set1_epi32(-31);
    const __m256i mx = _mm256_set1_epi32(31);
    auto pack16 = [&](float c2, int8_t* dst) {
        const __m256 vc2 = _mm256_set1_ps(c2 * s2);
        __m256i i0 = _mm256_cvtps_epi32(_mm256_add_ps(v01_lo, vc2));
        __m256i i1 = _mm256_cvtps_epi32(_mm256_add_ps(v01_hi, vc2));
        i0 = _mm256_max_epi32(mn, _mm256_min_epi32(mx, i0));
        i1 = _mm256_max_epi32(mn, _mm256_min_epi32(mx, i1));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst), pack_16xi32_to_i8(i0, i1));
    };
    pack16(-3.0f, lut + 0);
    pack16(-1.0f, lut + 16);
    pack16( 1.0f, lut + 32);
    pack16( 3.0f, lut + 48);
#else
    for (int q2 = 0; q2 < 4; ++q2) {
        const float off = static_cast<float>(TMAC_LEVELS_2B[q2]) * s2;
        for (int j = 0; j < 16; ++j) {
            int32_t v = static_cast<int32_t>(std::nearbyintf(p01[j] + off));
            v = std::max(-31, std::min(31, v));
            lut[q2 * 16 + j] = static_cast<int8_t>(v);
        }
    }
#endif
}

struct alignas(64) TMacActGroup96 {
    int8_t lut[32][64];
    float  scale[8];
};

#if !STRIX_HAS_AVX512_VBMI && STRIX_HAS_AVX2
// Pure-register 64-entry byte LUT lookup for 32 6-bit indices using 4x vpshufb + 3x vpblendvb.
static inline __m256i tmac_lut64_lookup_avx2(__m256i idx6, const int8_t lut[64]) noexcept {
    const __m256i lo4    = _mm256_and_si256(idx6, _mm256_set1_epi8(0x0F));
    const __m256i sel_b4 = _mm256_slli_epi16(idx6, 3); // bit 4 -> bit 7 of each byte
    const __m256i sel_b5 = _mm256_slli_epi16(idx6, 2); // bit 5 -> bit 7 of each byte

    const __m256i L0 = _mm256_broadcastsi128_si256(_mm_load_si128(reinterpret_cast<const __m128i*>(lut +  0)));
    const __m256i L1 = _mm256_broadcastsi128_si256(_mm_load_si128(reinterpret_cast<const __m128i*>(lut + 16)));
    const __m256i L2 = _mm256_broadcastsi128_si256(_mm_load_si128(reinterpret_cast<const __m128i*>(lut + 32)));
    const __m256i L3 = _mm256_broadcastsi128_si256(_mm_load_si128(reinterpret_cast<const __m128i*>(lut + 48)));

    const __m256i r0 = _mm256_shuffle_epi8(L0, lo4);
    const __m256i r1 = _mm256_shuffle_epi8(L1, lo4);
    const __m256i r2 = _mm256_shuffle_epi8(L2, lo4);
    const __m256i r3 = _mm256_shuffle_epi8(L3, lo4);

    const __m256i r01 = _mm256_blendv_epi8(r0, r1, sel_b4);
    const __m256i r23 = _mm256_blendv_epi8(r2, r3, sel_b4);
    return _mm256_blendv_epi8(r01, r23, sel_b5);
}
#endif

} // anonymous namespace

// ============================================================================
// 1. PLE 3-gram Engram Q8_0 & FP8 E4M3FN Prefetch & Gather-Dequant
// ============================================================================
void ple_prefetch_q8_0(const uint8_t* table_base,
                       const int64_t* row_ids,
                       int32_t n_heads,
                       int32_t head_dim)
{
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
                             bool parallel_cold)
{
    if (!table_base || !row_ids || !dst_out || n_heads <= 0 || head_dim <= 0) return;
    const size_t row_bytes = static_cast<size_t>(head_dim / 32) * 34;

    if (!parallel_cold || n_heads < 4) {
        for (int32_t h = 0; h < n_heads; ++h) {
            float* dst = dst_out + static_cast<size_t>(h) * head_dim;
            if (row_ids[h] < 0) {
                std::memset(dst, 0, static_cast<size_t>(head_dim) * sizeof(float));
                continue;
            }
            const uint8_t* row_ptr = table_base + static_cast<size_t>(row_ids[h]) * row_bytes;
            dequant_q8_0_row(row_ptr, head_dim, dst, scale);
        }
        return;
    }

    // Parallel cold NVMe QD4 fault path (CPUs 0-3)
    StrixSpinPool::instance().parallel_for(4, [&](int tid, int nt) {
        pin_current_thread_cpu(tid);
        const int32_t chunk = (n_heads + nt - 1) / nt;
        const int32_t h0 = tid * chunk;
        const int32_t h1 = std::min(h0 + chunk, n_heads);
        for (int32_t h = h0; h < h1; ++h) {
            float* dst = dst_out + static_cast<size_t>(h) * head_dim;
            if (row_ids[h] < 0) {
                std::memset(dst, 0, static_cast<size_t>(head_dim) * sizeof(float));
                continue;
            }
            const uint8_t* row_ptr = table_base + static_cast<size_t>(row_ids[h]) * row_bytes;
            dequant_q8_0_row(row_ptr, head_dim, dst, scale);
        }
    });
}

void ple_prefetch_fp8_e4m3(const uint8_t* table_base,
                           const int64_t* row_ids,
                           int32_t n_heads,
                           int32_t head_dim)
{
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
                                 bool parallel_cold)
{
    if (!table_base || !row_ids || !dst_out || n_heads <= 0 || head_dim <= 0) return;
    const size_t row_bytes = static_cast<size_t>(head_dim);

    if (!parallel_cold || n_heads < 4) {
        for (int32_t h = 0; h < n_heads; ++h) {
            float* dst = dst_out + static_cast<size_t>(h) * head_dim;
            if (row_ids[h] < 0) {
                std::memset(dst, 0, static_cast<size_t>(head_dim) * sizeof(float));
                continue;
            }
            const uint8_t* row_ptr = table_base + static_cast<size_t>(row_ids[h]) * row_bytes;
            dequant_fp8_e4m3_row(row_ptr, head_dim, dst, scale);
        }
        return;
    }

    // Parallel cold NVMe QD4 fault path (CPUs 0-3)
    StrixSpinPool::instance().parallel_for(4, [&](int tid, int nt) {
        pin_current_thread_cpu(tid);
        const int32_t chunk = (n_heads + nt - 1) / nt;
        const int32_t h0 = tid * chunk;
        const int32_t h1 = std::min(h0 + chunk, n_heads);
        for (int32_t h = h0; h < h1; ++h) {
            float* dst = dst_out + static_cast<size_t>(h) * head_dim;
            if (row_ids[h] < 0) {
                std::memset(dst, 0, static_cast<size_t>(head_dim) * sizeof(float));
                continue;
            }
            const uint8_t* row_ptr = table_base + static_cast<size_t>(row_ids[h]) * row_bytes;
            dequant_fp8_e4m3_row(row_ptr, head_dim, dst, scale);
        }
    });
}

// ============================================================================
// 2. O(1) CPU Embedding Row Extraction (IQ4_NL, Q8_0, Q4_0, Q3_K, Q4_K, Q5_K, Q6_K, BF16, F16, F32)
// ============================================================================
void extract_embedding_row(GgmlType type,
                           const uint8_t* embd_base,
                           int32_t token_id,
                           int32_t dim,
                           float* dst_out)
{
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
#if STRIX_HAS_AVX512_VNNI
        for (; i + 16 <= dim; i += 16) {
            __m512 f = _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i)));
            _mm512_storeu_ps(dst_out + i, f);
        }
#elif STRIX_HAS_AVX2 && STRIX_HAS_F16C
        for (; i + 8 <= dim; i += 8) {
            __m256 f = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i)));
            _mm256_storeu_ps(dst_out + i, f);
        }
#endif
        for (; i < dim; ++i) dst_out[i] = fp16_to_fp32(src[i]);
        break;
    }
    case GgmlType::BF16: {
        const uint16_t* src = reinterpret_cast<const uint16_t*>(embd_base) + static_cast<size_t>(token_id) * dim;
        int32_t i = 0;
#if STRIX_HAS_AVX512_VNNI
        for (; i + 16 <= dim; i += 16) {
            __m512i u16 = _mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i)));
            __m512i u32 = _mm512_slli_epi32(u16, 16);
            _mm512_storeu_ps(dst_out + i, _mm512_castsi512_ps(u32));
        }
#elif STRIX_HAS_AVX2
        for (; i + 8 <= dim; i += 8) {
            __m256i u16 = _mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i)));
            __m256i u32 = _mm256_slli_epi32(u16, 16);
            _mm256_storeu_ps(dst_out + i, _mm256_castsi256_ps(u32));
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
#if STRIX_HAS_AVX512_VNNI
        const __m128i m0f = _mm_set1_epi8(0x0F);
        const __m512i v8  = _mm512_set1_epi32(8);
        for (int32_t b = 0; b < nb; ++b) {
            const __m512 vd = _mm512_set1_ps(fp16_to_fp32(row[b].d));
            const __m128i q = _mm_loadu_si128(reinterpret_cast<const __m128i*>(row[b].qs));
            const __m128i lo = _mm_and_si128(q, m0f);
            const __m128i hi = _mm_and_si128(_mm_srli_epi16(q, 4), m0f);
            const __m512 f0 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_cvtepu8_epi32(lo), v8)), vd);
            const __m512 f1 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_cvtepu8_epi32(hi), v8)), vd);
            _mm512_storeu_ps(dst_out + b * 32 + 0,  f0);
            _mm512_storeu_ps(dst_out + b * 32 + 16, f1);
        }
#elif STRIX_HAS_AVX2
        const __m128i m0f = _mm_set1_epi8(0x0F);
        const __m256i v8  = _mm256_set1_epi32(8);
        for (int32_t b = 0; b < nb; ++b) {
            const __m256 vd = _mm256_set1_ps(fp16_to_fp32(row[b].d));
            const __m128i q  = _mm_loadu_si128(reinterpret_cast<const __m128i*>(row[b].qs));
            const __m128i lo = _mm_and_si128(q, m0f);
            const __m128i hi = _mm_and_si128(_mm_srli_epi16(q, 4), m0f);
            const __m256 f0 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_cvtepu8_epi32(lo), v8)), vd);
            const __m256 f1 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_cvtepu8_epi32(_mm_srli_si128(lo, 8)), v8)), vd);
            const __m256 f2 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_cvtepu8_epi32(hi), v8)), vd);
            const __m256 f3 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_cvtepu8_epi32(_mm_srli_si128(hi, 8)), v8)), vd);
            _mm256_storeu_ps(dst_out + b * 32 +  0, f0);
            _mm256_storeu_ps(dst_out + b * 32 +  8, f1);
            _mm256_storeu_ps(dst_out + b * 32 + 16, f2);
            _mm256_storeu_ps(dst_out + b * 32 + 24, f3);
        }
#else
        for (int32_t b = 0; b < nb; ++b) {
            const float d = fp16_to_fp32(row[b].d);
            for (int l = 0; l < 16; ++l) {
                dst_out[b * 32 + l +  0] = static_cast<float>(static_cast<int>(row[b].qs[l] & 0x0F) - 8) * d;
                dst_out[b * 32 + l + 16] = static_cast<float>(static_cast<int>(row[b].qs[l] >> 4)   - 8) * d;
            }
        }
#endif
        break;
    }
    case GgmlType::IQ4_NL: {
        // Exact GGML dequantize_row_iq4_nl (18B / 32 weights, split-half nibble order 0..15 / 16..31)
        const int32_t nb = dim / 32;
        const size_t row_bytes = static_cast<size_t>(nb) * sizeof(BlockIQ4_NL);
        const auto* row = reinterpret_cast<const BlockIQ4_NL*>(embd_base + static_cast<size_t>(token_id) * row_bytes);
#if STRIX_HAS_AVX512_VNNI
        const __m128i lut = _mm_loadu_si128(reinterpret_cast<const __m128i*>(KVALUES_IQ4NL));
        const __m128i m0f = _mm_set1_epi8(0x0F);
        for (int32_t b = 0; b < nb; ++b) {
            const __m512 vd = _mm512_set1_ps(fp16_to_fp32(row[b].d));
            const __m128i q  = _mm_loadu_si128(reinterpret_cast<const __m128i*>(row[b].qs));
            const __m128i lo = _mm_shuffle_epi8(lut, _mm_and_si128(q, m0f));
            const __m128i hi = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(q, 4), m0f));
            const __m512 f0 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(lo)), vd);
            const __m512 f1 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(hi)), vd);
            _mm512_storeu_ps(dst_out + b * 32 + 0,  f0);
            _mm512_storeu_ps(dst_out + b * 32 + 16, f1);
        }
#elif STRIX_HAS_AVX2
        const __m128i lut = _mm_loadu_si128(reinterpret_cast<const __m128i*>(KVALUES_IQ4NL));
        const __m128i m0f = _mm_set1_epi8(0x0F);
        for (int32_t b = 0; b < nb; ++b) {
            const __m256 vd = _mm256_set1_ps(fp16_to_fp32(row[b].d));
            const __m128i q  = _mm_loadu_si128(reinterpret_cast<const __m128i*>(row[b].qs));
            const __m128i lo = _mm_shuffle_epi8(lut, _mm_and_si128(q, m0f));
            const __m128i hi = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(q, 4), m0f));
            const __m256 f0 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo)), vd);
            const __m256 f1 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo, 8))), vd);
            const __m256 f2 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi)), vd);
            const __m256 f3 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi, 8))), vd);
            _mm256_storeu_ps(dst_out + b * 32 +  0, f0);
            _mm256_storeu_ps(dst_out + b * 32 +  8, f1);
            _mm256_storeu_ps(dst_out + b * 32 + 16, f2);
            _mm256_storeu_ps(dst_out + b * 32 + 24, f3);
        }
#else
        for (int32_t b = 0; b < nb; ++b) {
            const float d = fp16_to_fp32(row[b].d);
            for (int l = 0; l < 16; ++l) {
                dst_out[b * 32 + l +  0] = static_cast<float>(KVALUES_IQ4NL[row[b].qs[l] & 0x0F]) * d;
                dst_out[b * 32 + l + 16] = static_cast<float>(KVALUES_IQ4NL[row[b].qs[l] >> 4])   * d;
            }
        }
#endif
        break;
    }
    case GgmlType::Q3_K: {
        // Exact GGML dequantize_row_q3_K (110 bytes / 256 elements)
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
                    y[j * 64 + l]      = d1 * static_cast<float>(q[j * 32 + l] & 0x0F) - min1;
                    y[j * 64 + l + 32] = d2 * static_cast<float>(q[j * 32 + l] >> 4)   - min2;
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
                    const uint8_t lo = static_cast<uint8_t>((ql[j * 32 + l] & 0x0F) + ((qh[l] & u1) ? 16 : 0));
                    const uint8_t hi = static_cast<uint8_t>((ql[j * 32 + l] >> 4)   + ((qh[l] & u2) ? 16 : 0));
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
// 3. L3-Resident 16K x 2048 Q4_K Shortlisted MTP lm_head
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
                           float* out_argmax_val)
{
    if (!q4k_weights || !h_in || !logits_out || n_rows <= 0 || dim <= 0 || (dim % 256) != 0) return;
    const int32_t nb = dim / 256;

    // Zero-alloc stack activation quantization (supports up to dim=16384 -> 64 blocks)
    alignas(64) BlockQ8_K_Act stack_x[64];
    std::vector<BlockQ8_K_Act> heap_x;
    BlockQ8_K_Act* x_q8 = stack_x;
    if (nb > 64) {
        heap_x.resize(static_cast<size_t>(nb));
        x_q8 = heap_x.data();
    }
    quantize_f32_to_q8_k(h_in, x_q8, dim);

    const auto* W = reinterpret_cast<const BlockQ4_K*>(q4k_weights);
    const int32_t n_rows4 = n_rows & ~3;

    int32_t best_idx = 0;
    float   best_val = -std::numeric_limits<float>::infinity();

    const int32_t n_quads = n_rows4 / 4;
    int32_t t_idx[StrixSpinPool::kMaxThreads]{};
    float   t_val[StrixSpinPool::kMaxThreads];
    for (int t = 0; t < StrixSpinPool::kMaxThreads; ++t) t_val[t] = -std::numeric_limits<float>::infinity();

    StrixSpinPool::instance().parallel_for(12, [&](int tid, int nt) {
        pin_current_thread_cpu(tid);
        const int32_t chunk = (n_quads + nt - 1) / nt;
        const int32_t q0 = tid * chunk;
        const int32_t q1 = std::min(q0 + chunk, n_quads);

        int32_t loc_idx = 0;
        float   loc_val = -std::numeric_limits<float>::infinity();

        for (int32_t q = q0; q < q1; ++q) {
            const int32_t n = q * 4;
            float y0, y1, y2, y3;
            gemv_q4_k_4rows(
                W + static_cast<size_t>(n + 0) * nb,
                W + static_cast<size_t>(n + 1) * nb,
                W + static_cast<size_t>(n + 2) * nb,
                W + static_cast<size_t>(n + 3) * nb,
                x_q8, nb, &y0, &y1, &y2, &y3);
            logits_out[n + 0] = y0;
            logits_out[n + 1] = y1;
            logits_out[n + 2] = y2;
            logits_out[n + 3] = y3;
            if (out_argmax_idx || out_argmax_val) {
                if (y0 > loc_val || (y0 == loc_val && (n + 0) < loc_idx)) { loc_val = y0; loc_idx = n + 0; }
                if (y1 > loc_val || (y1 == loc_val && (n + 1) < loc_idx)) { loc_val = y1; loc_idx = n + 1; }
                if (y2 > loc_val || (y2 == loc_val && (n + 2) < loc_idx)) { loc_val = y2; loc_idx = n + 2; }
                if (y3 > loc_val || (y3 == loc_val && (n + 3) < loc_idx)) { loc_val = y3; loc_idx = n + 3; }
            }
        }
        t_idx[tid] = loc_idx;
        t_val[tid] = loc_val;
    });

    if (out_argmax_idx || out_argmax_val) {
        for (int t = 0; t < StrixSpinPool::kMaxThreads; ++t) {
            if (t_val[t] > best_val || (t_val[t] == best_val && t_idx[t] < best_idx)) {
                best_val = t_val[t];
                best_idx = t_idx[t];
            }
        }
    }

    // Remainder rows (if n_rows not divisible by 4)
    for (int32_t n = n_rows4; n < n_rows; ++n) {
        const float y = dot_q4_k_1row(W + static_cast<size_t>(n) * nb, x_q8, nb);
        logits_out[n] = y;
        if (y > best_val || (y == best_val && n < best_idx)) {
            best_val = y;
            best_idx = n;
        }
    }

    if (out_argmax_idx) *out_argmax_idx = best_idx;
    if (out_argmax_val) *out_argmax_val = best_val;
}

// ============================================================================
// 4. Exact CSV-SVD Branch-and-Bound Verify lm_head Scoring (CPUs 0-3)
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
                                          float log_shift)
{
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

    // Step 1: Project h_par = V_r @ h_in ([R]), reconstruct h_perp = h_in - V_r^T @ h_par ([D])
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
        const float pj = dot_f32(vj, h_in, D);
        h_par[j] = pj;
        int32_t d = 0;
#if STRIX_HAS_AVX512_VNNI
        const __m512 vpj = _mm512_set1_ps(pj);
        for (; d + 16 <= D; d += 16) {
            __m512 hp = _mm512_loadu_ps(h_perp + d);
            hp = _mm512_fnmadd_ps(vpj, _mm512_loadu_ps(vj + d), hp);
            _mm512_storeu_ps(h_perp + d, hp);
        }
#elif STRIX_HAS_AVX2
        const __m256 vpj = _mm256_set1_ps(pj);
        for (; d + 8 <= D; d += 8) {
            __m256 hp = _mm256_loadu_ps(h_perp + d);
            hp = strix_fnmadd_ps(vpj, _mm256_loadu_ps(vj + d), hp);
            _mm256_storeu_ps(h_perp + d, hp);
        }
#endif
        for (; d < D; ++d) h_perp[d] -= pj * vj[d];
    }
    const float norm_h_perp = std::sqrt(std::max(0.0f, dot_f32(h_perp, h_perp, D)));

    // Step 2: Cluster centroid dots [C] and exact per-token upper bounds [V] on CPUs 0-3
    alignas(64) float cluster_dots_buf[4096];
    std::vector<float> cluster_dots_vec;
    float* cluster_dots = cluster_dots_buf;
    if (C > 4096) {
        cluster_dots_vec.resize(static_cast<size_t>(C));
        cluster_dots = cluster_dots_vec.data();
    }

    StrixSpinPool::instance().parallel_for(4, [&](int tid, int nt) {
        pin_current_thread_cpu(tid);
        const int32_t chunk = (C + nt - 1) / nt;
        const int32_t c0 = tid * chunk;
        const int32_t c1 = std::min(c0 + chunk, C);
        for (int32_t c = c0; c < c1; ++c) {
            const uint16_t* mu_c = sidecar.centroids_f16 + static_cast<size_t>(c) * D;
            cluster_dots[c] = dot_f16_f32(mu_c, h_perp, D);
        }
    });

    StrixSpinPool::instance().parallel_for(4, [&](int tid, int nt) {
        pin_current_thread_cpu(tid);
        const int32_t chunk = (V + nt - 1) / nt;
        const int32_t i0 = tid * chunk;
        const int32_t i1 = std::min(i0 + chunk, V);
#if STRIX_HAS_AVX512_VNNI
        if (R == 64) {
            const __m512 hp0 = _mm512_loadu_ps(h_par + 0);
            const __m512 hp1 = _mm512_loadu_ps(h_par + 16);
            const __m512 hp2 = _mm512_loadu_ps(h_par + 32);
            const __m512 hp3 = _mm512_loadu_ps(h_par + 48);
            for (int32_t i = i0; i < i1; ++i) {
                const int8_t* wrow = sidecar.w_tilde_q8 + static_cast<size_t>(i) * 64;
                __m512 acc = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(wrow + 0)))),  hp0);
                acc = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(wrow + 16)))), hp1, acc);
                acc = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(wrow + 32)))), hp2, acc);
                acc = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(wrow + 48)))), hp3, acc);
                const float par_dot = _mm512_reduce_add_ps(acc) * sidecar.w_tilde_sc[i];
                const float c_dot   = cluster_dots[sidecar.cluster_id[i]];
                const float rho_rem = fp16_to_fp32(sidecar.rho_f16[i]) * norm_h_perp;
                scratch_all_ubs[i]  = par_dot + c_dot + rho_rem;
            }
        } else {
            for (int32_t i = i0; i < i1; ++i) {
                const int8_t* wrow = sidecar.w_tilde_q8 + static_cast<size_t>(i) * R;
                __m512 acc = _mm512_setzero_ps();
                int32_t j = 0;
                for (; j + 16 <= R; j += 16) {
                    __m512 wf = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(
                        _mm_loadu_si128(reinterpret_cast<const __m128i*>(wrow + j))));
                    acc = _mm512_fmadd_ps(wf, _mm512_loadu_ps(h_par + j), acc);
                }
                float par_dot = _mm512_reduce_add_ps(acc);
                for (; j < R; ++j) par_dot += static_cast<float>(wrow[j]) * h_par[j];
                par_dot *= sidecar.w_tilde_sc[i];
                scratch_all_ubs[i] = par_dot + cluster_dots[sidecar.cluster_id[i]]
                                   + fp16_to_fp32(sidecar.rho_f16[i]) * norm_h_perp;
            }
        }
#elif STRIX_HAS_AVX2
        if (R == 64) {
            const __m256 hp0 = _mm256_loadu_ps(h_par +  0);
            const __m256 hp1 = _mm256_loadu_ps(h_par +  8);
            const __m256 hp2 = _mm256_loadu_ps(h_par + 16);
            const __m256 hp3 = _mm256_loadu_ps(h_par + 24);
            const __m256 hp4 = _mm256_loadu_ps(h_par + 32);
            const __m256 hp5 = _mm256_loadu_ps(h_par + 40);
            const __m256 hp6 = _mm256_loadu_ps(h_par + 48);
            const __m256 hp7 = _mm256_loadu_ps(h_par + 56);
            for (int32_t i = i0; i < i1; ++i) {
                const int8_t* wrow = sidecar.w_tilde_q8 + static_cast<size_t>(i) * 64;
                __m256 acc0 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(wrow +  0)))), hp0);
                __m256 acc1 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(wrow +  8)))), hp1);
                acc0 = strix_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(wrow + 16)))), hp2, acc0);
                acc1 = strix_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(wrow + 24)))), hp3, acc1);
                acc0 = strix_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(wrow + 32)))), hp4, acc0);
                acc1 = strix_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(wrow + 40)))), hp5, acc1);
                acc0 = strix_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(wrow + 48)))), hp6, acc0);
                acc1 = strix_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(wrow + 56)))), hp7, acc1);
                const float par_dot = hsum256_ps(_mm256_add_ps(acc0, acc1)) * sidecar.w_tilde_sc[i];
                const float c_dot   = cluster_dots[sidecar.cluster_id[i]];
                const float rho_rem = fp16_to_fp32(sidecar.rho_f16[i]) * norm_h_perp;
                scratch_all_ubs[i]  = par_dot + c_dot + rho_rem;
            }
        } else {
            for (int32_t i = i0; i < i1; ++i) {
                const int8_t* wrow = sidecar.w_tilde_q8 + static_cast<size_t>(i) * R;
                __m256 acc = _mm256_setzero_ps();
                int32_t j = 0;
                for (; j + 8 <= R; j += 8) {
                    const __m256 wf = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(
                        _mm_loadl_epi64(reinterpret_cast<const __m128i*>(wrow + j))));
                    acc = strix_fmadd_ps(wf, _mm256_loadu_ps(h_par + j), acc);
                }
                float par_dot = hsum256_ps(acc);
                for (; j < R; ++j) par_dot += static_cast<float>(wrow[j]) * h_par[j];
                par_dot *= sidecar.w_tilde_sc[i];
                scratch_all_ubs[i] = par_dot + cluster_dots[sidecar.cluster_id[i]]
                                   + fp16_to_fp32(sidecar.rho_f16[i]) * norm_h_perp;
            }
        }
#else
        for (int32_t i = i0; i < i1; ++i) {
            const int8_t* wrow = sidecar.w_tilde_q8 + static_cast<size_t>(i) * R;
            float par_dot = 0.0f;
            for (int32_t j = 0; j < R; ++j) par_dot += static_cast<float>(wrow[j]) * h_par[j];
            par_dot *= sidecar.w_tilde_sc[i];
            scratch_all_ubs[i] = par_dot + cluster_dots[sidecar.cluster_id[i]]
                               + fp16_to_fp32(sidecar.rho_f16[i]) * norm_h_perp;
        }
#endif
    });

    // Step 3: Fast top_m selection + force-include pinned_ids (reusing thread_local index buffer to avoid malloc)
    thread_local std::vector<int32_t> tl_idx;
    if (static_cast<int32_t>(tl_idx.size()) != V) {
        tl_idx.resize(static_cast<size_t>(V));
    }
    std::iota(tl_idx.begin(), tl_idx.end(), 0);

    int32_t n_sel = 0;
    thread_local std::vector<uint8_t> tl_selected;
    if (static_cast<int32_t>(tl_selected.size()) < V) {
        tl_selected.assign(static_cast<size_t>(V), 0);
    }

    float max_ub = -std::numeric_limits<float>::infinity();
    {
        int32_t i = 0;
#if STRIX_HAS_AVX512_VNNI
        __m512 vmax = _mm512_set1_ps(-std::numeric_limits<float>::infinity());
        for (; i + 16 <= V; i += 16) vmax = _mm512_max_ps(vmax, _mm512_loadu_ps(scratch_all_ubs + i));
        max_ub = _mm512_reduce_max_ps(vmax);
#elif STRIX_HAS_AVX2
        __m256 vmax = _mm256_set1_ps(-std::numeric_limits<float>::infinity());
        for (; i + 8 <= V; i += 8) vmax = _mm256_max_ps(vmax, _mm256_loadu_ps(scratch_all_ubs + i));
        max_ub = hmax256_ps(vmax);
#endif
        for (; i < V; ++i) max_ub = std::max(max_ub, scratch_all_ubs[i]);
    }

    // Bucket top candidates into 256 bins over [max_ub - 32.0f, max_ub] -> O(V) single-pass filter!
    constexpr int NBINS = 256;
    constexpr float SPAN = 32.0f;
    const float lo_edge = max_ub - SPAN;
    const float inv_bin = static_cast<float>(NBINS - 1) / SPAN;
    int32_t hist[NBINS + 1] = {};
    for (int32_t i = 0; i < V; ++i) {
        const float u = scratch_all_ubs[i];
        int bin = (u <= lo_edge) ? 0 : static_cast<int>((u - lo_edge) * inv_bin) + 1;
        if (bin > NBINS) bin = NBINS;
        hist[bin]++;
    }
    int32_t cum = 0;
    int cut_bin = NBINS;
    for (int b = NBINS; b >= 1; --b) {
        cum += hist[b];
        cut_bin = b;
        if (cum >= top_m) break;
    }

    thread_local std::vector<int32_t> tl_short;
    tl_short.clear();
    if (cum >= top_m && cut_bin >= 1) {
        const float thresh = lo_edge + static_cast<float>(cut_bin - 1) / inv_bin;
        tl_short.reserve(static_cast<size_t>(cum + 64));
        for (int32_t i = 0; i < V; ++i) {
            if (scratch_all_ubs[i] >= thresh) tl_short.push_back(i);
        }
        if (static_cast<int32_t>(tl_short.size()) > top_m) {
            std::nth_element(tl_short.begin(), tl_short.begin() + top_m, tl_short.end(),
                [&](int32_t a, int32_t b) { return scratch_all_ubs[a] > scratch_all_ubs[b]; });
            tl_short.resize(static_cast<size_t>(top_m));
        }
        std::sort(tl_short.begin(), tl_short.end(),
            [&](int32_t a, int32_t b) { return scratch_all_ubs[a] > scratch_all_ubs[b]; });
        for (int32_t id : tl_short) {
            out_cand_ids[n_sel] = id;
            if (out_cand_ubs) out_cand_ubs[n_sel] = scratch_all_ubs[id];
            tl_selected[static_cast<size_t>(id)] = 1;
            ++n_sel;
        }
    } else {
        std::nth_element(tl_idx.begin(), tl_idx.begin() + top_m, tl_idx.end(),
            [&](int32_t a, int32_t b) { return scratch_all_ubs[a] > scratch_all_ubs[b]; });
        std::sort(tl_idx.begin(), tl_idx.begin() + top_m,
            [&](int32_t a, int32_t b) { return scratch_all_ubs[a] > scratch_all_ubs[b]; });
        for (int32_t k = 0; k < top_m; ++k) {
            const int32_t id = tl_idx[static_cast<size_t>(k)];
            out_cand_ids[n_sel] = id;
            if (out_cand_ubs) out_cand_ubs[n_sel] = scratch_all_ubs[id];
            tl_selected[static_cast<size_t>(id)] = 1;
            ++n_sel;
        }
    }

    // Force-include pinned IDs (e.g. MTP drafted tokens) if not already selected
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

    // Compute exact max_unselected_ub (and z_rem_max if temperature > 0) over all unselected tokens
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

    // Clean only selected flags (O(n_sel) instead of O(V)!)
    for (int32_t k = 0; k < n_sel; ++k) {
        tl_selected[static_cast<size_t>(out_cand_ids[k])] = 0;
    }

    sel.n_selected        = n_sel;
    sel.max_unselected_ub = max_unsel;
    sel.z_rem_max         = z_rem;
    return sel;
}

// ============================================================================
// 5. Fast SIMD Samplers (Greedy & Top-K / Top-P, Zero Hot-Path Heap Alloc)
// ============================================================================
int32_t sample_greedy(const float* logits, int32_t vocab_size, float* out_max_val) {
    if (!logits || vocab_size <= 0) {
        if (out_max_val) *out_max_val = -std::numeric_limits<float>::infinity();
        return 0;
    }

#if STRIX_HAS_AVX512_VNNI
    __m512 best_v = _mm512_set1_ps(-std::numeric_limits<float>::infinity());
    __m512i best_i = _mm512_setzero_si512();
    const __m512i step = _mm512_set1_epi32(16);
    __m512i cur_i = _mm512_setr_epi32(0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15);

    int32_t i = 0;
    for (; i + 16 <= vocab_size; i += 16) {
        const __m512 v = _mm512_loadu_ps(logits + i);
        // Strictly greater (`_CMP_GT_OQ`): preserves lowest index on ties!
        const __mmask16 gt = _mm512_cmp_ps_mask(v, best_v, _CMP_GT_OQ);
        best_v = _mm512_mask_mov_ps(best_v, gt, v);
        best_i = _mm512_mask_mov_epi32(best_i, gt, cur_i);
        cur_i  = _mm512_add_epi32(cur_i, step);
    }

    alignas(64) float   vals[16];
    alignas(64) int32_t idxs[16];
    _mm512_store_ps(vals, best_v);
    _mm512_store_si512(idxs, best_i);

    int32_t best_idx = idxs[0];
    float   best_val = vals[0];
    for (int lane = 1; lane < 16; ++lane) {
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
#elif STRIX_HAS_AVX2
    __m256  best_v = _mm256_set1_ps(-std::numeric_limits<float>::infinity());
    __m256i best_i = _mm256_setzero_si256();
    const __m256i step = _mm256_set1_epi32(8);
    __m256i cur_i = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);

    int32_t i = 0;
    for (; i + 8 <= vocab_size; i += 8) {
        const __m256 v = _mm256_loadu_ps(logits + i);
        // Strictly greater (`_CMP_GT_OQ`): preserves lowest index on ties and ignores NaN!
        const __m256 gt = _mm256_cmp_ps(v, best_v, _CMP_GT_OQ);
        best_v = _mm256_blendv_ps(best_v, v, gt);
        best_i = _mm256_blendv_epi8(best_i, cur_i, _mm256_castps_si256(gt));
        cur_i  = _mm256_add_epi32(cur_i, step);
    }

    alignas(32) float   vals[8];
    alignas(32) int32_t idxs[8];
    _mm256_store_ps(vals, best_v);
    _mm256_store_si256(reinterpret_cast<__m256i*>(idxs), best_i);

    int32_t best_idx = idxs[0];
    float   best_val = vals[0];
    for (int lane = 1; lane < 8; ++lane) {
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
                           uint64_t* rng_state)
{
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

    // Fast pre-filter: anything below max_logit - 16 * temperature has prob < 1e-7
    const float cutoff = max_logit - 16.0f * temperature;
    if (k < vocab_size) {
        tl_cands.reserve(static_cast<size_t>(std::min(vocab_size, std::max(k * 4, 256))));
        for (int32_t i = 0; i < vocab_size; ++i) {
            const float l = logits[i];
            if (l >= cutoff) tl_cands.push_back({i, l});
        }
        if (static_cast<int32_t>(tl_cands.size()) < k) {
            // Rare: extremely flat distribution -> include full vocab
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

    // Nucleus top-p truncation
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
// 6. Tier 2 Ready: 2-bit T-MAC LUT GEMV (AVX-512 VBMI / AVX2 vpshufb / Scalar)
// Layout:
//   - n_rows divisible by 64 (interleaved 64-row tiles), n_cols divisible by 96 (n_groups = n_cols / 96).
//   - packed_weights: [n_rows/64, n_groups, 8 quads, 192 bytes] (exact 2.00 bpw: 4 x 6-bit indices in 3 x 64B).
//   - group_scales:   [n_rows/64, n_groups, 64] FP32 row scales per 96-weight group.
// ============================================================================
void tmac_vbmi_gemv_2bit(const uint8_t* packed_weights,
                         const float* group_scales,
                         const float* x_in,
                         float* y_out,
                         int32_t n_rows,
                         int32_t n_cols)
{
    if (!packed_weights || !group_scales || !x_in || !y_out) return;
    if (n_rows <= 0 || n_cols <= 0 || (n_rows % 64) != 0 || (n_cols % 96) != 0) return;

    const int32_t n_groups = n_cols / 96;
    const int32_t n_tiles  = n_rows / 64;

    thread_local std::vector<TMacActGroup96> tl_act;
    if (static_cast<int32_t>(tl_act.size()) < n_groups) {
        tl_act.resize(static_cast<size_t>(n_groups));
    }

    // Build 64-entry int8 LUTs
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

#if STRIX_HAS_AVX512_VBMI
    const __m512i m3f = _mm512_set1_epi8(0x3F);
    const __m512i m03 = _mm512_set1_epi8(0x03);
    const __m512i m0c = _mm512_set1_epi8(0x0C);
    const __m512i m30 = _mm512_set1_epi8(0x30);

    // 8T Mixed (CPUs 0-7: 4x Zen 5 + 4x Zen 5c across BOTH CCXs) -> 86.1 GB/s / 636 GOPS cold DRAM!
    StrixSpinPool::instance().parallel_for(8, [&](int tid, int nt) {
        pin_current_thread_cpu(tid);
        const int32_t chunk = (n_tiles + nt - 1) / nt;
        const int32_t t0 = tid * chunk;
        const int32_t t1 = std::min(t0 + chunk, n_tiles);
        for (int32_t tile = t0; tile < t1; ++tile) {
            __m512 f0 = _mm512_setzero_ps();
            __m512 f1 = _mm512_setzero_ps();
            __m512 f2 = _mm512_setzero_ps();
            __m512 f3 = _mm512_setzero_ps();

            const uint8_t* w_tile = packed_weights + static_cast<size_t>(tile) * n_groups * (8 * 192);
            const float*   s_tile = group_scales   + static_cast<size_t>(tile) * n_groups * 64;

            for (int32_t g = 0; g < n_groups; ++g) {
                const uint8_t* wg = w_tile + static_cast<size_t>(g) * (8 * 192);
                const float*   sg = s_tile + static_cast<size_t>(g) * 64;
                const TMacActGroup96& ag = act_ptr[g];

                const __m512 ws0 = _mm512_loadu_ps(sg + 0);
                const __m512 ws1 = _mm512_loadu_ps(sg + 16);
                const __m512 ws2 = _mm512_loadu_ps(sg + 32);
                const __m512 ws3 = _mm512_loadu_ps(sg + 48);

                for (int q = 0; q < 8; ++q) {
                    const uint8_t* p = wg + q * 192;
                    const __m512i b0 = _mm512_loadu_si512(p + 0);
                    const __m512i b1 = _mm512_loadu_si512(p + 64);
                    const __m512i b2 = _mm512_loadu_si512(p + 128);

                    const __m512i idx0 = _mm512_and_si512(b0, m3f);
                    const __m512i idx1 = _mm512_and_si512(b1, m3f);
                    const __m512i idx2 = _mm512_and_si512(b2, m3f);
                    const __m512i idx3 = _mm512_or_si512(
                        _mm512_or_si512(
                            _mm512_and_si512(_mm512_srli_epi16(b0, 6), m03),
                            _mm512_and_si512(_mm512_srli_epi16(b1, 4), m0c)),
                        _mm512_and_si512(_mm512_srli_epi16(b2, 2), m30));

                    const __m512i lut0 = _mm512_load_si512(ag.lut[q * 4 + 0]);
                    const __m512i lut1 = _mm512_load_si512(ag.lut[q * 4 + 1]);
                    const __m512i lut2 = _mm512_load_si512(ag.lut[q * 4 + 2]);
                    const __m512i lut3 = _mm512_load_si512(ag.lut[q * 4 + 3]);

                    const __m512i s8 = _mm512_add_epi8(
                        _mm512_add_epi8(_mm512_permutexvar_epi8(idx0, lut0), _mm512_permutexvar_epi8(idx1, lut1)),
                        _mm512_add_epi8(_mm512_permutexvar_epi8(idx2, lut2), _mm512_permutexvar_epi8(idx3, lut3)));

                    const __m512 as = _mm512_set1_ps(ag.scale[q]);
                    const __m128i c0 = _mm512_extracti32x4_epi32(s8, 0);
                    const __m128i c1 = _mm512_extracti32x4_epi32(s8, 1);
                    const __m128i c2 = _mm512_extracti32x4_epi32(s8, 2);
                    const __m128i c3 = _mm512_extracti32x4_epi32(s8, 3);
                    f0 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(c0)), _mm512_mul_ps(ws0, as), f0);
                    f1 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(c1)), _mm512_mul_ps(ws1, as), f1);
                    f2 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(c2)), _mm512_mul_ps(ws2, as), f2);
                    f3 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(c3)), _mm512_mul_ps(ws3, as), f3);
                }
            }

            float* yt = y_out + static_cast<size_t>(tile) * 64;
            _mm512_storeu_ps(yt + 0,  f0);
            _mm512_storeu_ps(yt + 16, f1);
            _mm512_storeu_ps(yt + 32, f2);
            _mm512_storeu_ps(yt + 48, f3);
        }
    });
#elif STRIX_HAS_AVX2
    const __m256i m3f = _mm256_set1_epi8(0x3F);
    const __m256i m03 = _mm256_set1_epi8(0x03);
    const __m256i m0c = _mm256_set1_epi8(0x0C);
    const __m256i m30 = _mm256_set1_epi8(0x30);

    StrixSpinPool::instance().parallel_for(8, [&](int tid, int nt) {
        pin_current_thread_cpu(tid);
        const int32_t chunk = (n_tiles + nt - 1) / nt;
        const int32_t t0 = tid * chunk;
        const int32_t t1 = std::min(t0 + chunk, n_tiles);
        for (int32_t tile = t0; tile < t1; ++tile) {
            __m256 f[8];
            for (int k = 0; k < 8; ++k) f[k] = _mm256_setzero_ps();

            const uint8_t* w_tile = packed_weights + static_cast<size_t>(tile) * n_groups * (8 * 192);
            const float*   s_tile = group_scales   + static_cast<size_t>(tile) * n_groups * 64;

            for (int32_t g = 0; g < n_groups; ++g) {
                const uint8_t* wg = w_tile + static_cast<size_t>(g) * (8 * 192);
                const float*   sg = s_tile + static_cast<size_t>(g) * 64;
                const TMacActGroup96& ag = act_ptr[g];

                __m256 ws[8];
                for (int k = 0; k < 8; ++k) ws[k] = _mm256_loadu_ps(sg + k * 8);

                for (int q = 0; q < 8; ++q) {
                    const uint8_t* p = wg + q * 192;
                    const __m256 as = _mm256_set1_ps(ag.scale[q]);

                    for (int half = 0; half < 2; ++half) {
                        const int off = half * 32;
                        const __m256i b0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p +   0 + off));
                        const __m256i b1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p +  64 + off));
                        const __m256i b2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 128 + off));

                        const __m256i idx0 = _mm256_and_si256(b0, m3f);
                        const __m256i idx1 = _mm256_and_si256(b1, m3f);
                        const __m256i idx2 = _mm256_and_si256(b2, m3f);
                        const __m256i idx3 = _mm256_or_si256(
                            _mm256_or_si256(
                                _mm256_and_si256(_mm256_srli_epi16(b0, 6), m03),
                                _mm256_and_si256(_mm256_srli_epi16(b1, 4), m0c)),
                            _mm256_and_si256(_mm256_srli_epi16(b2, 2), m30));

                        const __m256i v0 = tmac_lut64_lookup_avx2(idx0, ag.lut[q * 4 + 0]);
                        const __m256i v1 = tmac_lut64_lookup_avx2(idx1, ag.lut[q * 4 + 1]);
                        const __m256i v2 = tmac_lut64_lookup_avx2(idx2, ag.lut[q * 4 + 2]);
                        const __m256i v3 = tmac_lut64_lookup_avx2(idx3, ag.lut[q * 4 + 3]);

                        const __m256i s8 = _mm256_add_epi8(_mm256_add_epi8(v0, v1), _mm256_add_epi8(v2, v3));
                        const __m128i lo16 = _mm256_castsi256_si128(s8);
                        const __m128i hi16 = _mm256_extracti128_si256(s8, 1);

                        const int base = half * 4;
                        f[base + 0] = strix_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo16)),
                                                     _mm256_mul_ps(ws[base + 0], as), f[base + 0]);
                        f[base + 1] = strix_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo16, 8))),
                                                     _mm256_mul_ps(ws[base + 1], as), f[base + 1]);
                        f[base + 2] = strix_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi16)),
                                                     _mm256_mul_ps(ws[base + 2], as), f[base + 2]);
                        f[base + 3] = strix_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi16, 8))),
                                                     _mm256_mul_ps(ws[base + 3], as), f[base + 3]);
                    }
                }
            }

            float* yt = y_out + static_cast<size_t>(tile) * 64;
            for (int k = 0; k < 8; ++k) _mm256_storeu_ps(yt + k * 8, f[k]);
        }
    });
#else
    StrixSpinPool::instance().parallel_for(8, [&](int tid, int nt) {
        pin_current_thread_cpu(tid);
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
                    for (int r = 0; r < 64; ++r) {
                        const uint8_t b0 = p[r + 0];
                        const uint8_t b1 = p[r + 64];
                        const uint8_t b2 = p[r + 128];
                        const uint8_t idx0 = b0 & 0x3Fu;
                        const uint8_t idx1 = b1 & 0x3Fu;
                        const uint8_t idx2 = b2 & 0x3Fu;
                        const uint8_t idx3 = static_cast<uint8_t>(((b0 >> 6) & 0x03u) |
                                                                  (((b1 >> 6) & 0x03u) << 2) |
                                                                  (((b2 >> 6) & 0x03u) << 4));
                        const int8_t s8 = static_cast<int8_t>(lut0[idx0] + lut1[idx1] + lut2[idx2] + lut3[idx3]);
                        f[r] += static_cast<float>(s8) * (sg[r] * as);
                    }
                }
            }

            std::memcpy(y_out + static_cast<size_t>(tile) * 64, f, 64 * sizeof(float));
        }
    });
#endif
}

// ============================================================================
// 7. Tiered CPU-MoE Routed Forward (AVX-512 VNNI / AVX2+FMA+F16C / Scalar)
// ============================================================================
namespace {

struct alignas(64) BlockQ8_1_256 {
    int8_t  qs[256];      // contiguous 64-byte aligned int8 activations
    float   d[8];         // per-32 scale = amax32 / 127.0f
    float   s[8];         // per-32 float sum = sum(x[32])
    int16_t bsums16[16];  // per-16 int8 sum (for Q6_K / Q3_K / Q8_0 bias)
    uint8_t _pad[32];
};
static_assert(sizeof(BlockQ8_1_256) == 384);

static inline float silu_f32(float x) noexcept {
    return x / (1.0f + std::exp(-x));
}

static inline float gelu_f32(float g) noexcept {
    const float z = -1.5957691216f * g * (1.0f + 0.044715f * g * g);
    if (z > 15.0f) return 0.0f;
    if (z < -15.0f) return g;
    return g / (1.0f + std::exp(z));
}

static inline float apply_glu_act(MoeActivation act, float g, float u) noexcept {
    return (act == MoeActivation::GeluGlu) ? (gelu_f32(g) * u) : (silu_f32(g) * u);
}

static inline float dot_bf16_f32(const uint16_t* STRIX_RESTRICT w_bf16,
                                 const float* STRIX_RESTRICT x,
                                 int32_t n) noexcept {
#if STRIX_HAS_AVX512_VNNI
    __m512 acc0 = _mm512_setzero_ps();
    __m512 acc1 = _mm512_setzero_ps();
    int32_t i = 0;
    for (; i + 32 <= n; i += 32) {
        const __m512 w0 = _mm512_castsi512_ps(_mm512_slli_epi32(
            _mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(w_bf16 + i))), 16));
        const __m512 w1 = _mm512_castsi512_ps(_mm512_slli_epi32(
            _mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(w_bf16 + i + 16))), 16));
        acc0 = _mm512_fmadd_ps(w0, _mm512_loadu_ps(x + i),      acc0);
        acc1 = _mm512_fmadd_ps(w1, _mm512_loadu_ps(x + i + 16), acc1);
    }
    for (; i + 16 <= n; i += 16) {
        const __m512 w0 = _mm512_castsi512_ps(_mm512_slli_epi32(
            _mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(w_bf16 + i))), 16));
        acc0 = _mm512_fmadd_ps(w0, _mm512_loadu_ps(x + i), acc0);
    }
    float sum = _mm512_reduce_add_ps(_mm512_add_ps(acc0, acc1));
    for (; i < n; ++i) sum += bf16_to_fp32(w_bf16[i]) * x[i];
    return sum;
#elif STRIX_HAS_AVX2
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    int32_t i = 0;
    for (; i + 16 <= n; i += 16) {
        const __m256 w0 = _mm256_castsi256_ps(_mm256_slli_epi32(
            _mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w_bf16 + i))), 16));
        const __m256 w1 = _mm256_castsi256_ps(_mm256_slli_epi32(
            _mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w_bf16 + i + 8))), 16));
        acc0 = strix_fmadd_ps(w0, _mm256_loadu_ps(x + i),     acc0);
        acc1 = strix_fmadd_ps(w1, _mm256_loadu_ps(x + i + 8), acc1);
    }
    for (; i + 8 <= n; i += 8) {
        const __m256 w0 = _mm256_castsi256_ps(_mm256_slli_epi32(
            _mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w_bf16 + i))), 16));
        acc0 = strix_fmadd_ps(w0, _mm256_loadu_ps(x + i), acc0);
    }
    float sum = hsum256_ps(_mm256_add_ps(acc0, acc1));
    for (; i < n; ++i) sum += bf16_to_fp32(w_bf16[i]) * x[i];
    return sum;
#else
    float sum = 0.0f;
    for (int32_t i = 0; i < n; ++i) sum += bf16_to_fp32(w_bf16[i]) * x[i];
    return sum;
#endif
}

static inline void quantize_sub32_to_q8_1(const float* STRIX_RESTRICT x32,
                                          int8_t* STRIX_RESTRICT qs32,
                                          float* STRIX_RESTRICT out_d,
                                          float* STRIX_RESTRICT out_s,
                                          int16_t* STRIX_RESTRICT out_bsum16) noexcept {
#if STRIX_HAS_AVX512_VNNI
    const __m512 sign_mask = _mm512_set1_ps(-0.0f);
    const __m512i v_min = _mm512_set1_epi32(-127);
    const __m512i v_max = _mm512_set1_epi32(127);
    const __m512 x0 = _mm512_loadu_ps(x32 + 0);
    const __m512 x1 = _mm512_loadu_ps(x32 + 16);
    const __m512 am = _mm512_max_ps(_mm512_andnot_ps(sign_mask, x0), _mm512_andnot_ps(sign_mask, x1));
    const float amax = _mm512_reduce_max_ps(am);
    const float fsum = _mm512_reduce_add_ps(_mm512_add_ps(x0, x1));
    const float d = amax / 127.0f;
    const float id = (d > 0.0f) ? (1.0f / d) : 0.0f;
    const __m512 vid = _mm512_set1_ps(id);
    __m512i i0 = _mm512_cvtps_epi32(_mm512_mul_ps(x0, vid));
    __m512i i1 = _mm512_cvtps_epi32(_mm512_mul_ps(x1, vid));
    i0 = _mm512_max_epi32(v_min, _mm512_min_epi32(v_max, i0));
    i1 = _mm512_max_epi32(v_min, _mm512_min_epi32(v_max, i1));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(qs32 + 0),  _mm512_cvtepi32_epi8(i0));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(qs32 + 16), _mm512_cvtepi32_epi8(i1));
    *out_d = d;
    *out_s = fsum;
    out_bsum16[0] = static_cast<int16_t>(_mm512_reduce_add_epi32(i0));
    out_bsum16[1] = static_cast<int16_t>(_mm512_reduce_add_epi32(i1));
#elif STRIX_HAS_AVX2
    const __m256 sign_mask = _mm256_set1_ps(-0.0f);
    const __m256i v_min = _mm256_set1_epi32(-127);
    const __m256i v_max = _mm256_set1_epi32(127);
    const __m256 x0 = _mm256_loadu_ps(x32 + 0);
    const __m256 x1 = _mm256_loadu_ps(x32 + 8);
    const __m256 x2 = _mm256_loadu_ps(x32 + 16);
    const __m256 x3 = _mm256_loadu_ps(x32 + 24);
    const __m256 am01 = _mm256_max_ps(_mm256_andnot_ps(sign_mask, x0), _mm256_andnot_ps(sign_mask, x1));
    const __m256 am23 = _mm256_max_ps(_mm256_andnot_ps(sign_mask, x2), _mm256_andnot_ps(sign_mask, x3));
    const float amax = hmax256_ps(_mm256_max_ps(am01, am23));
    const float fsum = hsum256_ps(_mm256_add_ps(_mm256_add_ps(x0, x1), _mm256_add_ps(x2, x3)));
    const float d = amax / 127.0f;
    const float id = (d > 0.0f) ? (1.0f / d) : 0.0f;
    const __m256 vid = _mm256_set1_ps(id);
    __m256i i0 = _mm256_max_epi32(v_min, _mm256_min_epi32(v_max, _mm256_cvtps_epi32(_mm256_mul_ps(x0, vid))));
    __m256i i1 = _mm256_max_epi32(v_min, _mm256_min_epi32(v_max, _mm256_cvtps_epi32(_mm256_mul_ps(x1, vid))));
    __m256i i2 = _mm256_max_epi32(v_min, _mm256_min_epi32(v_max, _mm256_cvtps_epi32(_mm256_mul_ps(x2, vid))));
    __m256i i3 = _mm256_max_epi32(v_min, _mm256_min_epi32(v_max, _mm256_cvtps_epi32(_mm256_mul_ps(x3, vid))));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(qs32 + 0),  pack_16xi32_to_i8(i0, i1));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(qs32 + 16), pack_16xi32_to_i8(i2, i3));
    *out_d = d;
    *out_s = fsum;
    out_bsum16[0] = static_cast<int16_t>(hsum256_epi32(_mm256_add_epi32(i0, i1)));
    out_bsum16[1] = static_cast<int16_t>(hsum256_epi32(_mm256_add_epi32(i2, i3)));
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

static inline void quantize_f32_to_q8_1_256(const float* STRIX_RESTRICT x,
                                            BlockQ8_1_256* STRIX_RESTRICT out,
                                            int32_t K) noexcept {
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
#if STRIX_HAS_AVX512_VNNI
            for (; j + 16 <= stride; j += 16) {
                const __m512 a = _mm512_loadu_ps(d + base + j);
                const __m512 b = _mm512_loadu_ps(d + base + j + stride);
                _mm512_storeu_ps(d + base + j,          _mm512_add_ps(a, b));
                _mm512_storeu_ps(d + base + j + stride, _mm512_sub_ps(a, b));
            }
#elif STRIX_HAS_AVX2
            for (; j + 8 <= stride; j += 8) {
                const __m256 a = _mm256_loadu_ps(d + base + j);
                const __m256 b = _mm256_loadu_ps(d + base + j + stride);
                _mm256_storeu_ps(d + base + j,          _mm256_add_ps(a, b));
                _mm256_storeu_ps(d + base + j + stride, _mm256_sub_ps(a, b));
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
#if STRIX_HAS_AVX512_VNNI
    const __m512 vs = _mm512_set1_ps(scale);
    for (; i + 16 <= n; i += 16) {
        _mm512_storeu_ps(d + i, _mm512_mul_ps(_mm512_loadu_ps(d + i), vs));
    }
#elif STRIX_HAS_AVX2
    const __m256 vs = _mm256_set1_ps(scale);
    for (; i + 8 <= n; i += 8) {
        _mm256_storeu_ps(d + i, _mm256_mul_ps(_mm256_loadu_ps(d + i), vs));
    }
#endif
    for (; i < n; ++i) d[i] *= scale;
}

// ----------------------------------------------------------------------------
// NR-row x NT-token quantized dot kernels over BlockQ8_1_256
// ----------------------------------------------------------------------------
template <int NR, int NT>
static inline void dot_q4_k_nr_nt(const BlockQ4_K* const (&w)[NR],
                                  const BlockQ8_1_256* const (&x)[NT],
                                  int32_t nb,
                                  float (&out)[NR][NT]) noexcept {
#if STRIX_HAS_AVX512_VNNI
    __m512 accf[NR][NT];
    float msum[NR][NT];
    for (int r = 0; r < NR; ++r) {
        for (int t = 0; t < NT; ++t) {
            accf[r][t] = _mm512_setzero_ps();
            msum[r][t] = 0.0f;
        }
    }
    const __m256i m0f = _mm256_set1_epi8(0x0F);

    for (int32_t b = 0; b < nb; ++b) {
        for (int j = 0; j < 4; ++j) {
            __m512i xvs[NT];
            for (int t = 0; t < NT; ++t) {
                xvs[t] = _mm512_load_si512(x[t][b].qs + j * 64);
            }
            for (int r = 0; r < NR; ++r) {
                const BlockQ4_K& blk = w[r][b];
                uint8_t sc0, mn0, sc1, mn1;
                get_scale_min_k4(2 * j,     blk.scales, sc0, mn0);
                get_scale_min_k4(2 * j + 1, blk.scales, sc1, mn1);
                const float d  = fp16_to_fp32(blk.d);
                const float dm = fp16_to_fp32(blk.dmin);
                const float d0 = d * static_cast<float>(sc0);
                const float d1 = d * static_cast<float>(sc1);
                const float m0 = dm * static_cast<float>(mn0);
                const float m1 = dm * static_cast<float>(mn1);

                const __m256i q256 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk.qs + j * 32));
                const __m256i lo = _mm256_and_si256(q256, m0f);
                const __m256i hi = _mm256_and_si256(_mm256_srli_epi16(q256, 4), m0f);
                const __m512i q512 = _mm512_inserti64x4(_mm512_castsi256_si512(lo), hi, 1);

                for (int t = 0; t < NT; ++t) {
                    const __m512i dp = _mm512_dpbusd_epi32(_mm512_setzero_si512(), q512, xvs[t]);
                    const __m512 sv = _mm512_insertf32x8(
                        _mm512_castps256_ps512(_mm256_set1_ps(d0 * x[t][b].d[2 * j])),
                        _mm256_set1_ps(d1 * x[t][b].d[2 * j + 1]), 1);
                    accf[r][t] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(dp), sv, accf[r][t]);
                    msum[r][t] -= m0 * x[t][b].s[2 * j] + m1 * x[t][b].s[2 * j + 1];
                }
            }
        }
    }
    for (int r = 0; r < NR; ++r) {
        for (int t = 0; t < NT; ++t) {
            out[r][t] = _mm512_reduce_add_ps(accf[r][t]) + msum[r][t];
        }
    }
#elif STRIX_HAS_AVX2
    __m256 accf[NR][NT];
    float msum[NR][NT];
    for (int r = 0; r < NR; ++r) {
        for (int t = 0; t < NT; ++t) {
            accf[r][t] = _mm256_setzero_ps();
            msum[r][t] = 0.0f;
        }
    }
    const __m256i m0f = _mm256_set1_epi8(0x0F);
    const __m256i one16 = _mm256_set1_epi16(1);

    for (int32_t b = 0; b < nb; ++b) {
        for (int j = 0; j < 4; ++j) {
            __m256i xv_lo[NT], xv_hi[NT];
            for (int t = 0; t < NT; ++t) {
                xv_lo[t] = _mm256_load_si256(reinterpret_cast<const __m256i*>(x[t][b].qs + j * 64 + 0));
                xv_hi[t] = _mm256_load_si256(reinterpret_cast<const __m256i*>(x[t][b].qs + j * 64 + 32));
            }
            for (int r = 0; r < NR; ++r) {
                const BlockQ4_K& blk = w[r][b];
                uint8_t sc0, mn0, sc1, mn1;
                get_scale_min_k4(2 * j,     blk.scales, sc0, mn0);
                get_scale_min_k4(2 * j + 1, blk.scales, sc1, mn1);
                const float d  = fp16_to_fp32(blk.d);
                const float dm = fp16_to_fp32(blk.dmin);
                const float d0 = d * static_cast<float>(sc0);
                const float d1 = d * static_cast<float>(sc1);
                const float m0 = dm * static_cast<float>(mn0);
                const float m1 = dm * static_cast<float>(mn1);

                const __m256i q256 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk.qs + j * 32));
                const __m256i lo = _mm256_and_si256(q256, m0f);
                const __m256i hi = _mm256_and_si256(_mm256_srli_epi16(q256, 4), m0f);

                for (int t = 0; t < NT; ++t) {
                    const __m256i s_lo = _mm256_madd_epi16(_mm256_maddubs_epi16(lo, xv_lo[t]), one16);
                    const __m256i s_hi = _mm256_madd_epi16(_mm256_maddubs_epi16(hi, xv_hi[t]), one16);
                    accf[r][t] = strix_fmadd_ps(_mm256_cvtepi32_ps(s_lo), _mm256_set1_ps(d0 * x[t][b].d[2 * j]), accf[r][t]);
                    accf[r][t] = strix_fmadd_ps(_mm256_cvtepi32_ps(s_hi), _mm256_set1_ps(d1 * x[t][b].d[2 * j + 1]), accf[r][t]);
                    msum[r][t] -= m0 * x[t][b].s[2 * j] + m1 * x[t][b].s[2 * j + 1];
                }
            }
        }
    }
    for (int r = 0; r < NR; ++r) {
        for (int t = 0; t < NT; ++t) {
            out[r][t] = hsum256_ps(accf[r][t]) + msum[r][t];
        }
    }
#else
    for (int r = 0; r < NR; ++r) {
        for (int t = 0; t < NT; ++t) out[r][t] = 0.0f;
    }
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
                    out[r][t] += d0 * x[t][b].d[2 * j] * static_cast<float>(sum_lo)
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
#if STRIX_HAS_AVX512_VNNI
    __m512 accf[NR][NT];
    float msum[NR][NT];
    for (int r = 0; r < NR; ++r) {
        for (int t = 0; t < NT; ++t) {
            accf[r][t] = _mm512_setzero_ps();
            msum[r][t] = 0.0f;
        }
    }
    const __m256i m0f = _mm256_set1_epi8(0x0F);
    const __m256i bit4 = _mm256_set1_epi8(0x10);

    for (int32_t b = 0; b < nb; ++b) {
        for (int j = 0; j < 4; ++j) {
            __m512i xvs[NT];
            for (int t = 0; t < NT; ++t) {
                xvs[t] = _mm512_load_si512(x[t][b].qs + j * 64);
            }
            const __m256i m_lo = _mm256_set1_epi8(static_cast<char>(1u << (2 * j)));
            const __m256i m_hi = _mm256_set1_epi8(static_cast<char>(2u << (2 * j)));
            for (int r = 0; r < NR; ++r) {
                const BlockQ5_K& blk = w[r][b];
                uint8_t sc0, mn0, sc1, mn1;
                get_scale_min_k4(2 * j,     blk.scales, sc0, mn0);
                get_scale_min_k4(2 * j + 1, blk.scales, sc1, mn1);
                const float d  = fp16_to_fp32(blk.d);
                const float dm = fp16_to_fp32(blk.dmin);
                const float d0 = d * static_cast<float>(sc0);
                const float d1 = d * static_cast<float>(sc1);
                const float m0 = dm * static_cast<float>(mn0);
                const float m1 = dm * static_cast<float>(mn1);

                const __m256i qh256 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk.qh));
                const __m256i q256  = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk.qs + j * 32));
                const __m256i h_lo  = _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(qh256, m_lo), m_lo), bit4);
                const __m256i h_hi  = _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(qh256, m_hi), m_hi), bit4);
                const __m256i lo    = _mm256_or_si256(_mm256_and_si256(q256, m0f), h_lo);
                const __m256i hi    = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(q256, 4), m0f), h_hi);
                const __m512i q512  = _mm512_inserti64x4(_mm512_castsi256_si512(lo), hi, 1);

                for (int t = 0; t < NT; ++t) {
                    const __m512i dp = _mm512_dpbusd_epi32(_mm512_setzero_si512(), q512, xvs[t]);
                    const __m512 sv = _mm512_insertf32x8(
                        _mm512_castps256_ps512(_mm256_set1_ps(d0 * x[t][b].d[2 * j])),
                        _mm256_set1_ps(d1 * x[t][b].d[2 * j + 1]), 1);
                    accf[r][t] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(dp), sv, accf[r][t]);
                    msum[r][t] -= m0 * x[t][b].s[2 * j] + m1 * x[t][b].s[2 * j + 1];
                }
            }
        }
    }
    for (int r = 0; r < NR; ++r) {
        for (int t = 0; t < NT; ++t) {
            out[r][t] = _mm512_reduce_add_ps(accf[r][t]) + msum[r][t];
        }
    }
#elif STRIX_HAS_AVX2
    __m256 accf[NR][NT];
    float msum[NR][NT];
    for (int r = 0; r < NR; ++r) {
        for (int t = 0; t < NT; ++t) {
            accf[r][t] = _mm256_setzero_ps();
            msum[r][t] = 0.0f;
        }
    }
    const __m256i m0f = _mm256_set1_epi8(0x0F);
    const __m256i bit4 = _mm256_set1_epi8(0x10);
    const __m256i one16 = _mm256_set1_epi16(1);

    for (int32_t b = 0; b < nb; ++b) {
        for (int j = 0; j < 4; ++j) {
            __m256i xv_lo[NT], xv_hi[NT];
            for (int t = 0; t < NT; ++t) {
                xv_lo[t] = _mm256_load_si256(reinterpret_cast<const __m256i*>(x[t][b].qs + j * 64 + 0));
                xv_hi[t] = _mm256_load_si256(reinterpret_cast<const __m256i*>(x[t][b].qs + j * 64 + 32));
            }
            const __m256i m_lo = _mm256_set1_epi8(static_cast<char>(1u << (2 * j)));
            const __m256i m_hi = _mm256_set1_epi8(static_cast<char>(2u << (2 * j)));
            for (int r = 0; r < NR; ++r) {
                const BlockQ5_K& blk = w[r][b];
                uint8_t sc0, mn0, sc1, mn1;
                get_scale_min_k4(2 * j,     blk.scales, sc0, mn0);
                get_scale_min_k4(2 * j + 1, blk.scales, sc1, mn1);
                const float d  = fp16_to_fp32(blk.d);
                const float dm = fp16_to_fp32(blk.dmin);
                const float d0 = d * static_cast<float>(sc0);
                const float d1 = d * static_cast<float>(sc1);
                const float m0 = dm * static_cast<float>(mn0);
                const float m1 = dm * static_cast<float>(mn1);

                const __m256i qh256 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk.qh));
                const __m256i q256  = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk.qs + j * 32));
                const __m256i h_lo  = _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(qh256, m_lo), m_lo), bit4);
                const __m256i h_hi  = _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(qh256, m_hi), m_hi), bit4);
                const __m256i lo    = _mm256_or_si256(_mm256_and_si256(q256, m0f), h_lo);
                const __m256i hi    = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(q256, 4), m0f), h_hi);

                for (int t = 0; t < NT; ++t) {
                    const __m256i s_lo = _mm256_madd_epi16(_mm256_maddubs_epi16(lo, xv_lo[t]), one16);
                    const __m256i s_hi = _mm256_madd_epi16(_mm256_maddubs_epi16(hi, xv_hi[t]), one16);
                    accf[r][t] = strix_fmadd_ps(_mm256_cvtepi32_ps(s_lo), _mm256_set1_ps(d0 * x[t][b].d[2 * j]), accf[r][t]);
                    accf[r][t] = strix_fmadd_ps(_mm256_cvtepi32_ps(s_hi), _mm256_set1_ps(d1 * x[t][b].d[2 * j + 1]), accf[r][t]);
                    msum[r][t] -= m0 * x[t][b].s[2 * j] + m1 * x[t][b].s[2 * j + 1];
                }
            }
        }
    }
    for (int r = 0; r < NR; ++r) {
        for (int t = 0; t < NT; ++t) {
            out[r][t] = hsum256_ps(accf[r][t]) + msum[r][t];
        }
    }
#else
    for (int r = 0; r < NR; ++r) {
        for (int t = 0; t < NT; ++t) out[r][t] = 0.0f;
    }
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
                    out[r][t] += d0 * x[t][b].d[2 * j] * static_cast<float>(sum_lo)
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
#if STRIX_HAS_AVX512_VNNI
    __m512 accf[NR][NT];
    float msum[NR][NT];
    for (int r = 0; r < NR; ++r) {
        for (int t = 0; t < NT; ++t) {
            accf[r][t] = _mm512_setzero_ps();
            msum[r][t] = 0.0f;
        }
    }
    const __m256i m0f = _mm256_set1_epi8(0x0F);
    const __m256i m03 = _mm256_set1_epi8(0x03);

    for (int32_t b = 0; b < nb; ++b) {
        for (int half = 0; half < 2; ++half) {
            const int sub0 = half * 4;
            const int hb   = half * 8;
            __m512i xva[NT], xvb[NT];
            for (int t = 0; t < NT; ++t) {
                xva[t] = _mm512_load_si512(x[t][b].qs + half * 128 + 0);
                xvb[t] = _mm512_load_si512(x[t][b].qs + half * 128 + 64);
            }
            for (int r = 0; r < NR; ++r) {
                const BlockQ6_K& blk = w[r][b];
                const float d = fp16_to_fp32(blk.d);
                const int8_t* sc = blk.scales + half * 8;
                const __m256i ql0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk.ql + half * 64 + 0));
                const __m256i ql1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk.ql + half * 64 + 32));
                const __m256i qhw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk.qh + half * 32));

                const __m256i q0 = _mm256_or_si256(_mm256_and_si256(ql0, m0f),
                                                   _mm256_slli_epi16(_mm256_and_si256(qhw, m03), 4));
                const __m256i q1 = _mm256_or_si256(_mm256_and_si256(ql1, m0f),
                                                   _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhw, 2), m03), 4));
                const __m256i q2 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql0, 4), m0f),
                                                   _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhw, 4), m03), 4));
                const __m256i q3 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql1, 4), m0f),
                                                   _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhw, 6), m03), 4));
                const __m512i q512a = _mm512_inserti64x4(_mm512_castsi256_si512(q0), q1, 1);
                const __m512i q512b = _mm512_inserti64x4(_mm512_castsi256_si512(q2), q3, 1);

                const __m512i sc_a = _mm512_set_epi32(
                    sc[3], sc[3], sc[3], sc[3], sc[2], sc[2], sc[2], sc[2],
                    sc[1], sc[1], sc[1], sc[1], sc[0], sc[0], sc[0], sc[0]);
                const __m512i sc_b = _mm512_set_epi32(
                    sc[7], sc[7], sc[7], sc[7], sc[6], sc[6], sc[6], sc[6],
                    sc[5], sc[5], sc[5], sc[5], sc[4], sc[4], sc[4], sc[4]);

                for (int t = 0; t < NT; ++t) {
                    const __m512i dpa = _mm512_mullo_epi32(_mm512_dpbusd_epi32(_mm512_setzero_si512(), q512a, xva[t]), sc_a);
                    const __m512i dpb = _mm512_mullo_epi32(_mm512_dpbusd_epi32(_mm512_setzero_si512(), q512b, xvb[t]), sc_b);
                    const __m512 sva = _mm512_insertf32x8(
                        _mm512_castps256_ps512(_mm256_set1_ps(d * x[t][b].d[sub0 + 0])),
                        _mm256_set1_ps(d * x[t][b].d[sub0 + 1]), 1);
                    const __m512 svb = _mm512_insertf32x8(
                        _mm512_castps256_ps512(_mm256_set1_ps(d * x[t][b].d[sub0 + 2])),
                        _mm256_set1_ps(d * x[t][b].d[sub0 + 3]), 1);
                    accf[r][t] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(dpa), sva, accf[r][t]);
                    accf[r][t] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(dpb), svb, accf[r][t]);

                    const float b0 = x[t][b].d[sub0 + 0] * static_cast<float>(sc[0] * x[t][b].bsums16[hb + 0] + sc[1] * x[t][b].bsums16[hb + 1]);
                    const float b1 = x[t][b].d[sub0 + 1] * static_cast<float>(sc[2] * x[t][b].bsums16[hb + 2] + sc[3] * x[t][b].bsums16[hb + 3]);
                    const float b2 = x[t][b].d[sub0 + 2] * static_cast<float>(sc[4] * x[t][b].bsums16[hb + 4] + sc[5] * x[t][b].bsums16[hb + 5]);
                    const float b3 = x[t][b].d[sub0 + 3] * static_cast<float>(sc[6] * x[t][b].bsums16[hb + 6] + sc[7] * x[t][b].bsums16[hb + 7]);
                    msum[r][t] -= 32.0f * d * (b0 + b1 + b2 + b3);
                }
            }
        }
    }
    for (int r = 0; r < NR; ++r) {
        for (int t = 0; t < NT; ++t) {
            out[r][t] = _mm512_reduce_add_ps(accf[r][t]) + msum[r][t];
        }
    }
#elif STRIX_HAS_AVX2
    __m256 accf[NR][NT];
    float msum[NR][NT];
    for (int r = 0; r < NR; ++r) {
        for (int t = 0; t < NT; ++t) {
            accf[r][t] = _mm256_setzero_ps();
            msum[r][t] = 0.0f;
        }
    }
    const __m256i m0f = _mm256_set1_epi8(0x0F);
    const __m256i m03 = _mm256_set1_epi8(0x03);
    const __m256i one16 = _mm256_set1_epi16(1);

    for (int32_t b = 0; b < nb; ++b) {
        for (int half = 0; half < 2; ++half) {
            const int sub0 = half * 4;
            const int hb   = half * 8;
            __m256i xvs[4][NT];
            for (int c = 0; c < 4; ++c) {
                for (int t = 0; t < NT; ++t) {
                    xvs[c][t] = _mm256_load_si256(reinterpret_cast<const __m256i*>(x[t][b].qs + (sub0 + c) * 32));
                }
            }
            for (int r = 0; r < NR; ++r) {
                const BlockQ6_K& blk = w[r][b];
                const float d = fp16_to_fp32(blk.d);
                const int8_t* sc = blk.scales + half * 8;
                const __m256i ql0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk.ql + half * 64 + 0));
                const __m256i ql1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk.ql + half * 64 + 32));
                const __m256i qhw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk.qh + half * 32));

                const __m256i qs[4] = {
                    _mm256_or_si256(_mm256_and_si256(ql0, m0f), _mm256_slli_epi16(_mm256_and_si256(qhw, m03), 4)),
                    _mm256_or_si256(_mm256_and_si256(ql1, m0f), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhw, 2), m03), 4)),
                    _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql0, 4), m0f), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhw, 4), m03), 4)),
                    _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql1, 4), m0f), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhw, 6), m03), 4))
                };

                for (int c = 0; c < 4; ++c) {
                    const int sc_lo = sc[2 * c + 0];
                    const int sc_hi = sc[2 * c + 1];
                    const __m256i sc_v = _mm256_set_epi32(sc_hi, sc_hi, sc_hi, sc_hi, sc_lo, sc_lo, sc_lo, sc_lo);
                    for (int t = 0; t < NT; ++t) {
                        const __m256i p = _mm256_maddubs_epi16(qs[c], xvs[c][t]);
                        const __m256i s = _mm256_mullo_epi32(_mm256_madd_epi16(p, one16), sc_v);
                        const float dx = d * x[t][b].d[sub0 + c];
                        accf[r][t] = strix_fmadd_ps(_mm256_cvtepi32_ps(s), _mm256_set1_ps(dx), accf[r][t]);
                        msum[r][t] -= 32.0f * dx * static_cast<float>(sc_lo * x[t][b].bsums16[hb + 2 * c] + sc_hi * x[t][b].bsums16[hb + 2 * c + 1]);
                    }
                }
            }
        }
    }
    for (int r = 0; r < NR; ++r) {
        for (int t = 0; t < NT; ++t) {
            out[r][t] = hsum256_ps(accf[r][t]) + msum[r][t];
        }
    }
#else
    for (int r = 0; r < NR; ++r) {
        for (int t = 0; t < NT; ++t) out[r][t] = 0.0f;
    }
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

#if STRIX_HAS_AVX512_VNNI
    __m512 accf[NR][NT];
    float msum[NR][NT];
    for (int r = 0; r < NR; ++r) {
        for (int t = 0; t < NT; ++t) {
            accf[r][t] = _mm512_setzero_ps();
            msum[r][t] = 0.0f;
        }
    }
    const __m256i m03  = _mm256_set1_epi8(0x03);
    const __m256i bit2 = _mm256_set1_epi8(0x04);

    for (int32_t b = 0; b < nb; ++b) {
        for (int n = 0; n < 2; ++n) {
            for (int p = 0; p < 2; ++p) {
                const int sub0 = n * 4 + p * 2;
                const int hb   = sub0 * 2;
                __m512i xvs[NT];
                for (int t = 0; t < NT; ++t) {
                    xvs[t] = _mm512_load_si512(x[t][b].qs + sub0 * 32);
                }
                const int j0 = p * 2;
                const int j1 = p * 2 + 1;
                const __m256i m0 = _mm256_set1_epi8(static_cast<char>(1u << (n * 4 + j0)));
                const __m256i m1 = _mm256_set1_epi8(static_cast<char>(1u << (n * 4 + j1)));

                for (int r = 0; r < NR; ++r) {
                    const BlockQ3_K& blk = w[r][b];
                    int8_t sc[16];
                    unpack_scales(blk.scales, sc);
                    const float d_all = fp16_to_fp32(blk.d);
                    const __m256i hm256 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk.hmask));
                    const __m256i q256  = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk.qs + n * 32));

                    const __m256i q2_a = _mm256_and_si256(_mm256_srli_epi16(q256, j0 * 2), m03);
                    const __m256i h_a  = _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(hm256, m0), m0), bit2);
                    const __m256i qa   = _mm256_or_si256(q2_a, h_a);

                    const __m256i q2_b = _mm256_and_si256(_mm256_srli_epi16(q256, j1 * 2), m03);
                    const __m256i h_b  = _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(hm256, m1), m1), bit2);
                    const __m256i qb   = _mm256_or_si256(q2_b, h_b);

                    const __m512i q512 = _mm512_inserti64x4(_mm512_castsi256_si512(qa), qb, 1);
                    const __m512i sc_v = _mm512_set_epi32(
                        sc[hb + 3], sc[hb + 3], sc[hb + 3], sc[hb + 3],
                        sc[hb + 2], sc[hb + 2], sc[hb + 2], sc[hb + 2],
                        sc[hb + 1], sc[hb + 1], sc[hb + 1], sc[hb + 1],
                        sc[hb + 0], sc[hb + 0], sc[hb + 0], sc[hb + 0]);

                    for (int t = 0; t < NT; ++t) {
                        const __m512i dp = _mm512_mullo_epi32(_mm512_dpbusd_epi32(_mm512_setzero_si512(), q512, xvs[t]), sc_v);
                        const __m512 sv = _mm512_insertf32x8(
                            _mm512_castps256_ps512(_mm256_set1_ps(d_all * x[t][b].d[sub0 + 0])),
                            _mm256_set1_ps(d_all * x[t][b].d[sub0 + 1]), 1);
                        accf[r][t] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(dp), sv, accf[r][t]);

                        const float b0 = x[t][b].d[sub0 + 0] * static_cast<float>(sc[hb + 0] * x[t][b].bsums16[hb + 0] + sc[hb + 1] * x[t][b].bsums16[hb + 1]);
                        const float b1 = x[t][b].d[sub0 + 1] * static_cast<float>(sc[hb + 2] * x[t][b].bsums16[hb + 2] + sc[hb + 3] * x[t][b].bsums16[hb + 3]);
                        msum[r][t] -= 4.0f * d_all * (b0 + b1);
                    }
                }
            }
        }
    }
    for (int r = 0; r < NR; ++r) {
        for (int t = 0; t < NT; ++t) {
            out[r][t] = _mm512_reduce_add_ps(accf[r][t]) + msum[r][t];
        }
    }
#elif STRIX_HAS_AVX2
    __m256 accf[NR][NT];
    float msum[NR][NT];
    for (int r = 0; r < NR; ++r) {
        for (int t = 0; t < NT; ++t) {
            accf[r][t] = _mm256_setzero_ps();
            msum[r][t] = 0.0f;
        }
    }
    const __m256i m03   = _mm256_set1_epi8(0x03);
    const __m256i bit2  = _mm256_set1_epi8(0x04);
    const __m256i one16 = _mm256_set1_epi16(1);

    for (int32_t b = 0; b < nb; ++b) {
        for (int n = 0; n < 2; ++n) {
            for (int j = 0; j < 4; ++j) {
                const int sub = n * 4 + j;
                const int hb  = sub * 2;
                __m256i xvs[NT];
                for (int t = 0; t < NT; ++t) {
                    xvs[t] = _mm256_load_si256(reinterpret_cast<const __m256i*>(x[t][b].qs + sub * 32));
                }
                const __m256i m_bit = _mm256_set1_epi8(static_cast<char>(1u << sub));
                for (int r = 0; r < NR; ++r) {
                    const BlockQ3_K& blk = w[r][b];
                    int8_t sc[16];
                    unpack_scales(blk.scales, sc);
                    const float d_all = fp16_to_fp32(blk.d);
                    const __m256i hm256 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk.hmask));
                    const __m256i q256  = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk.qs + n * 32));
                    const __m256i q2    = _mm256_and_si256(_mm256_srli_epi16(q256, j * 2), m03);
                    const __m256i h1    = _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(hm256, m_bit), m_bit), bit2);
                    const __m256i qu3   = _mm256_or_si256(q2, h1);

                    const int sc_lo = sc[hb + 0];
                    const int sc_hi = sc[hb + 1];
                    const __m256i sc_v = _mm256_set_epi32(sc_hi, sc_hi, sc_hi, sc_hi, sc_lo, sc_lo, sc_lo, sc_lo);
                    for (int t = 0; t < NT; ++t) {
                        const __m256i p = _mm256_maddubs_epi16(qu3, xvs[t]);
                        const __m256i s = _mm256_mullo_epi32(_mm256_madd_epi16(p, one16), sc_v);
                        const float dx = d_all * x[t][b].d[sub];
                        accf[r][t] = strix_fmadd_ps(_mm256_cvtepi32_ps(s), _mm256_set1_ps(dx), accf[r][t]);
                        msum[r][t] -= 4.0f * dx * static_cast<float>(sc_lo * x[t][b].bsums16[hb + 0] + sc_hi * x[t][b].bsums16[hb + 1]);
                    }
                }
            }
        }
    }
    for (int r = 0; r < NR; ++r) {
        for (int t = 0; t < NT; ++t) {
            out[r][t] = hsum256_ps(accf[r][t]) + msum[r][t];
        }
    }
#else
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
                }
            }
        }
    }
#endif
}

template <int NR, int NT>
static inline void dot_q8_0_nr_nt(const BlockQ8_0* const (&w)[NR],
                                  const BlockQ8_1_256* const (&x)[NT],
                                  int32_t nb,
                                  float (&out)[NR][NT]) noexcept {
#if STRIX_HAS_AVX512_VNNI
    __m512 accf[NR][NT];
    float msum[NR][NT];
    for (int r = 0; r < NR; ++r) {
        for (int t = 0; t < NT; ++t) {
            accf[r][t] = _mm512_setzero_ps();
            msum[r][t] = 0.0f;
        }
    }
    const __m512i bias80 = _mm512_set1_epi8(static_cast<char>(0x80));

    for (int32_t b = 0; b < nb; ++b) {
        for (int j = 0; j < 4; ++j) {
            const int sub0 = 2 * j;
            const int sub1 = 2 * j + 1;
            __m512i xvs[NT];
            for (int t = 0; t < NT; ++t) {
                xvs[t] = _mm512_load_si512(x[t][b].qs + j * 64);
            }
            for (int r = 0; r < NR; ++r) {
                const BlockQ8_0& b0 = w[r][b * 8 + sub0];
                const BlockQ8_0& b1 = w[r][b * 8 + sub1];
                const float wd0 = fp16_to_fp32(b0.d);
                const float wd1 = fp16_to_fp32(b1.d);
                const __m256i w_lo = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b0.qs));
                const __m256i w_hi = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b1.qs));
                const __m512i w512 = _mm512_xor_si512(_mm512_inserti64x4(_mm512_castsi256_si512(w_lo), w_hi, 1), bias80);

                for (int t = 0; t < NT; ++t) {
                    const __m512i dp = _mm512_dpbusd_epi32(_mm512_setzero_si512(), w512, xvs[t]);
                    const float dx0 = wd0 * x[t][b].d[sub0];
                    const float dx1 = wd1 * x[t][b].d[sub1];
                    const __m512 sv = _mm512_insertf32x8(
                        _mm512_castps256_ps512(_mm256_set1_ps(dx0)),
                        _mm256_set1_ps(dx1), 1);
                    accf[r][t] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(dp), sv, accf[r][t]);
                    const int32_t bs0 = static_cast<int32_t>(x[t][b].bsums16[2 * sub0]) + static_cast<int32_t>(x[t][b].bsums16[2 * sub0 + 1]);
                    const int32_t bs1 = static_cast<int32_t>(x[t][b].bsums16[2 * sub1]) + static_cast<int32_t>(x[t][b].bsums16[2 * sub1 + 1]);
                    msum[r][t] -= 128.0f * (dx0 * static_cast<float>(bs0) + dx1 * static_cast<float>(bs1));
                }
            }
        }
    }
    for (int r = 0; r < NR; ++r) {
        for (int t = 0; t < NT; ++t) {
            out[r][t] = _mm512_reduce_add_ps(accf[r][t]) + msum[r][t];
        }
    }
#elif STRIX_HAS_AVX2
    __m256 accf[NR][NT];
    for (int r = 0; r < NR; ++r) {
        for (int t = 0; t < NT; ++t) accf[r][t] = _mm256_setzero_ps();
    }
    const __m256i one16 = _mm256_set1_epi16(1);

    for (int32_t b = 0; b < nb; ++b) {
        for (int sub = 0; sub < 8; ++sub) {
            __m256i xvs[NT];
            for (int t = 0; t < NT; ++t) {
                xvs[t] = _mm256_load_si256(reinterpret_cast<const __m256i*>(x[t][b].qs + sub * 32));
            }
            for (int r = 0; r < NR; ++r) {
                const BlockQ8_0& blk = w[r][b * 8 + sub];
                const float wd = fp16_to_fp32(blk.d);
                const __m256i ws8  = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk.qs));
                const __m256i absw = _mm256_abs_epi8(ws8);
                for (int t = 0; t < NT; ++t) {
                    const __m256i sgnx = _mm256_sign_epi8(xvs[t], ws8);
                    const __m256i s    = _mm256_madd_epi16(_mm256_maddubs_epi16(absw, sgnx), one16);
                    accf[r][t] = strix_fmadd_ps(_mm256_cvtepi32_ps(s), _mm256_set1_ps(wd * x[t][b].d[sub]), accf[r][t]);
                }
            }
        }
    }
    for (int r = 0; r < NR; ++r) {
        for (int t = 0; t < NT; ++t) out[r][t] = hsum256_ps(accf[r][t]);
    }
#else
    for (int r = 0; r < NR; ++r) {
        for (int t = 0; t < NT; ++t) out[r][t] = 0.0f;
    }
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
static inline void dot_quant_nr_nt(GgmlType type,
                                   const uint8_t* w_base,
                                   size_t row_bytes,
                                   int32_t row0,
                                   const BlockQ8_1_256* const (&x)[NT],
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
        default: {
            for (int r = 0; r < NR; ++r) {
                for (int t = 0; t < NT; ++t) out[r][t] = 0.0f;
            }
            break;
        }
    }
}

template <int NR, int NT>
static inline void dot_matrix_nr_nt(GgmlType type,
                                    const uint8_t* w_base,
                                    size_t row_bytes,
                                    int32_t row0,
                                    const BlockQ8_1_256* const (&xq8)[NT],
                                    const float* const (&xf)[NT],
                                    int32_t k_elems,
                                    int32_t nb,
                                    float (&out)[NR][NT]) noexcept {
    if (type == GgmlType::F32) {
        for (int r = 0; r < NR; ++r) {
            const float* wp = reinterpret_cast<const float*>(w_base + static_cast<size_t>(row0 + r) * row_bytes);
            for (int t = 0; t < NT; ++t) {
                out[r][t] = dot_f32(wp, xf[t], k_elems);
            }
        }
        return;
    }
    if (type == GgmlType::BF16) {
        for (int r = 0; r < NR; ++r) {
            const uint16_t* wp = reinterpret_cast<const uint16_t*>(w_base + static_cast<size_t>(row0 + r) * row_bytes);
            for (int t = 0; t < NT; ++t) {
                out[r][t] = dot_bf16_f32(wp, xf[t], k_elems);
            }
        }
        return;
    }
    dot_quant_nr_nt<NR, NT>(type, w_base, row_bytes, row0, xq8, nb, out);
}

template <int NT>
static inline void eval_gate_up_rows_nt(GgmlType g_type, const uint8_t* g_base, size_t g_rb,
                                        GgmlType u_type, const uint8_t* u_base, size_t u_rb,
                                        const BlockQ8_1_256* const (&xq8)[NT],
                                        const float* const (&xf)[NT],
                                        int32_t r0, int32_t r1, int32_t d_elems, int32_t nb_d,
                                        MoeActivation act_mode,
                                        float* const (&act_out)[NT]) noexcept {
#if STRIX_HAS_AVX512_VNNI
    constexpr int kFastNR = 4;
#else
    constexpr int kFastNR = (NT == 1) ? 4 : 2;
#endif
    int32_t r = r0;
    for (; r + kFastNR <= r1; r += kFastNR) {
        float g_val[kFastNR][NT];
        float u_val[kFastNR][NT];
        dot_matrix_nr_nt<kFastNR, NT>(g_type, g_base, g_rb, r, xq8, xf, d_elems, nb_d, g_val);
        dot_matrix_nr_nt<kFastNR, NT>(u_type, u_base, u_rb, r, xq8, xf, d_elems, nb_d, u_val);
        for (int t = 0; t < NT; ++t) {
            for (int k = 0; k < kFastNR; ++k) {
                act_out[t][(r - r0) + k] = apply_glu_act(act_mode, g_val[k][t], u_val[k][t]);
            }
        }
    }
    for (; r < r1; ++r) {
        float g_val[1][NT];
        float u_val[1][NT];
        dot_matrix_nr_nt<1, NT>(g_type, g_base, g_rb, r, xq8, xf, d_elems, nb_d, g_val);
        dot_matrix_nr_nt<1, NT>(u_type, u_base, u_rb, r, xq8, xf, d_elems, nb_d, u_val);
        for (int t = 0; t < NT; ++t) {
            act_out[t][r - r0] = apply_glu_act(act_mode, g_val[0][t], u_val[0][t]);
        }
    }
}

template <int NT>
static inline void accum_down_rows_nt(GgmlType d_type, const uint8_t* d_base, size_t d_rb,
                                      const BlockQ8_1_256* const (&aq8)[NT],
                                      const float* const (&af)[NT],
                                      const float (&wts)[NT],
                                      int32_t d0, int32_t d1, int32_t f_elems, int32_t nb_f,
                                      float* const (&out_ptrs)[NT]) noexcept {
#if STRIX_HAS_AVX512_VNNI
    constexpr int kFastNR = 4;
#else
    constexpr int kFastNR = (NT == 1) ? 4 : 2;
#endif
    int32_t d = d0;
    for (; d + kFastNR <= d1; d += kFastNR) {
        float y_val[kFastNR][NT];
        dot_matrix_nr_nt<kFastNR, NT>(d_type, d_base, d_rb, d, aq8, af, f_elems, nb_f, y_val);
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
        dot_matrix_nr_nt<1, NT>(d_type, d_base, d_rb, d, aq8, af, f_elems, nb_f, y_val);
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
    int32_t group_idx; // -1 = shared expert CPU fallback
    int32_t t0;
    int32_t nt;        // 1..4
    int32_t sb;        // 0..n_tiles_f-1 (256-row tile)
};

struct MoeCpuScratch {
    std::vector<int32_t>       counts;
    std::vector<int32_t>       starts;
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

} // anonymous namespace

void moe_routed_forward(const MoeCpuLayerParams& params,
                        const float* mixed_in,
                        const uint32_t* topk_ids,
                        const float* topk_weights,
                        const uint32_t* topk_act_k,
                        const float* shared_gate,
                        const float* sh_down_in,
                        float* proj_out,
                        int32_t batch)
{
    if (!mixed_in || !topk_ids || !topk_weights || !proj_out || batch <= 0) return;
    if (!params.gate_exps || !params.down_exps) return;
    const int32_t D  = params.d_model;
    const int32_t F  = params.moe_ffn;
    const int32_t SF = params.shared_ffn;
    const int32_t E  = params.n_experts;
    const int32_t K  = params.top_k;
    if (D <= 0 || F <= 0 || E <= 0 || K <= 0) return;

    const bool fused_gate_up = (params.up_exps == nullptr);
    const GgmlType eff_up_type = fused_gate_up ? params.gate_type : params.up_type;

    const bool cpu_shared = (sh_down_in == nullptr && params.gate_shexp && params.up_shexp && params.down_shexp && SF > 0);

    auto needs_q8_act = [](GgmlType t) noexcept {
        return t != GgmlType::F32 && t != GgmlType::BF16;
    };
    const bool need_x_q8 = needs_q8_act(params.gate_type) || needs_q8_act(eff_up_type) ||
                           (cpu_shared && (needs_q8_act(params.sh_gate_type) || needs_q8_act(params.sh_up_type)));
    const bool need_moe_act_q8 = needs_q8_act(params.down_type);
    const bool need_sh_act_q8  = cpu_shared && needs_q8_act(params.sh_down_type);

    if (need_x_q8 && (D % 256) != 0) return;
    if (need_moe_act_q8 && (F % 256) != 0) return;
    if (need_sh_act_q8 && (SF % 256) != 0) return;

    const int32_t nb_d  = D / 256;
    const int32_t nb_f  = F / 256;
    const int32_t nb_sf = SF / 256;
    const int32_t n_tiles_f  = (F + 255) / 256;
    const int32_t n_tiles_sf = cpu_shared ? ((SF + 255) / 256) : 0;

    const size_t g_rb = ggml_row_bytes(params.gate_type, static_cast<uint64_t>(D));
    const size_t u_rb = ggml_row_bytes(eff_up_type,      static_cast<uint64_t>(D));
    const size_t d_rb = ggml_row_bytes(params.down_type, static_cast<uint64_t>(F));
    const uint64_t eff_gate_stride = (params.gate_exp_stride > 0)
        ? params.gate_exp_stride
        : (static_cast<uint64_t>(fused_gate_up ? 2 * F : F) * g_rb);
    const uint64_t eff_up_stride = (params.up_exp_stride > 0)
        ? params.up_exp_stride
        : (static_cast<uint64_t>(F) * u_rb);
    const uint64_t eff_down_stride = (params.down_exp_stride > 0)
        ? params.down_exp_stride
        : (static_cast<uint64_t>(D) * d_rb);

    thread_local MoeCpuScratch tl;
    MoeCpuScratch& sc = tl;

    // 1. Quantize input mixed[batch, D] -> Q8_1_256 (when any weight is quantized)
    if (need_x_q8) {
        const size_t x_q8_need = static_cast<size_t>(batch) * static_cast<size_t>(nb_d);
        if (sc.x_q8.size() < x_q8_need) sc.x_q8.resize(x_q8_need);
        if (batch == 1) {
            quantize_f32_to_q8_1_256(mixed_in, sc.x_q8.data(), D);
        } else {
            StrixSpinPool::instance().parallel_for(12, [&, mixed_in, batch, D, nb_d](int tid, int nt) {
                pin_current_thread_cpu(tid);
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
    }

    // 2. Group active (token, slot) pairs by expert ID
    sc.counts.assign(static_cast<size_t>(E), 0);
    sc.starts.assign(static_cast<size_t>(E), 0);
    int32_t total_pairs = 0;
    for (int32_t b = 0; b < batch; ++b) {
        const uint32_t ak = topk_act_k ? std::min<uint32_t>(topk_act_k[b], static_cast<uint32_t>(K))
                                       : static_cast<uint32_t>(K);
        for (uint32_t k = 0; k < ak; ++k) {
            const size_t p = static_cast<size_t>(b) * static_cast<size_t>(K) + k;
            const uint32_t e = topk_ids[p];
            if (e < static_cast<uint32_t>(E) && topk_weights[p] > 0.0f) {
                sc.counts[e]++;
                total_pairs++;
            }
        }
    }

    if (total_pairs == 0 && !cpu_shared) {
        // Rare edge case: zero active routed experts; still apply GPU shared expert if present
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

    int32_t cur_off = 0;
    for (int32_t e = 0; e < E; ++e) {
        if (sc.counts[e] > 0) {
            sc.starts[e] = cur_off;
            sc.groups.push_back({e, cur_off, sc.counts[e]});
            cur_off += sc.counts[e];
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
                const int32_t dst_idx = sc.starts[e]++;
                sc.pairs[static_cast<size_t>(dst_idx)] = {b, w};
            }
        }
    }

    const bool keep_moe_f32 = params.has_had_down || !need_moe_act_q8;
    const bool keep_sh_f32  = params.has_had_down || !need_sh_act_q8;

    if (need_moe_act_q8) {
        const size_t act_q8_need = static_cast<size_t>(total_pairs) * static_cast<size_t>(nb_f);
        if (sc.moe_act_q8.size() < act_q8_need) sc.moe_act_q8.resize(act_q8_need);
    }
    if (keep_moe_f32) {
        const size_t act_f32_need = static_cast<size_t>(total_pairs) * static_cast<size_t>(F);
        if (sc.moe_act_f32.size() < act_f32_need) sc.moe_act_f32.resize(act_f32_need);
    }
    if (cpu_shared) {
        if (need_sh_act_q8) {
            const size_t sh_q8_need = static_cast<size_t>(batch) * static_cast<size_t>(nb_sf);
            if (sc.sh_act_q8.size() < sh_q8_need) sc.sh_act_q8.resize(sh_q8_need);
        }
        if (keep_sh_f32) {
            const size_t sh_f32_need = static_cast<size_t>(batch) * static_cast<size_t>(SF);
            if (sc.sh_act_f32.size() < sh_f32_need) sc.sh_act_f32.resize(sh_f32_need);
        }
    }

    // 3. Phase 1: Fused Gate + Up + (SiLU-GLU | GeLU-GLU) (+ optional H_512 FWHT -> Q8_1_256 / F32)
    sc.p1_tasks.clear();
    const int32_t n_groups = static_cast<int32_t>(sc.groups.size());
    for (int32_t g = 0; g < n_groups; ++g) {
        const int32_t cnt = sc.groups[static_cast<size_t>(g)].count;
        for (int32_t t0 = 0; t0 < cnt; t0 += 4) {
            const int32_t nt_c = std::min(4, cnt - t0);
            for (int32_t sb = 0; sb < n_tiles_f; ++sb) {
                sc.p1_tasks.push_back({g, t0, nt_c, sb});
            }
        }
    }
    if (cpu_shared) {
        for (int32_t t0 = 0; t0 < batch; t0 += 4) {
            const int32_t nt_c = std::min(4, batch - t0);
            for (int32_t sb = 0; sb < n_tiles_sf; ++sb) {
                sc.p1_tasks.push_back({-1, t0, nt_c, sb});
            }
        }
    }

    const int32_t n_p1 = static_cast<int32_t>(sc.p1_tasks.size());
    if (n_p1 > 0) {
        StrixSpinPool::instance().parallel_for(12, [&, n_p1, cpu_shared, fused_gate_up, eff_up_type,
                                                    g_rb, u_rb, eff_gate_stride, eff_up_stride,
                                                    D, F, SF, nb_d, nb_f, nb_sf](int tid, int nt) {
            pin_current_thread_cpu(tid);
            const int32_t chunk = (n_p1 + nt - 1) / nt;
            const int32_t i0 = tid * chunk;
            const int32_t i1 = std::min(i0 + chunk, n_p1);

            alignas(64) float buf_act[4][256];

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
                    g_base = params.gate_exps + static_cast<size_t>(grp.expert_id) * eff_gate_stride;
                    u_base = fused_gate_up
                        ? (g_base + static_cast<size_t>(F) * g_rb)
                        : (params.up_exps + static_cast<size_t>(grp.expert_id) * eff_up_stride);
                }

                const int32_t r0 = tk.sb * 256;
                const int32_t r1 = std::min(r0 + 256, row_total);
                const int32_t pair_base = is_sh ? tk.t0 : (sc.groups[static_cast<size_t>(tk.group_idx)].start + tk.t0);
                const bool write_f32_directly = is_sh ? keep_sh_f32 : keep_moe_f32;

                dispatch_nt(tk.nt, [&](auto tag) {
                    constexpr int NT_C = decltype(tag)::value;
                    const BlockQ8_1_256* xp_q8[NT_C];
                    const float* xp_f[NT_C];
                    float* ap[NT_C];
                    for (int t = 0; t < NT_C; ++t) {
                        const int32_t tok = is_sh ? (tk.t0 + t) : sc.pairs[static_cast<size_t>(pair_base + t)].tok;
                        xp_q8[t] = need_x_q8 ? (sc.x_q8.data() + static_cast<size_t>(tok) * nb_d) : nullptr;
                        xp_f[t]  = mixed_in + static_cast<size_t>(tok) * D;
                        if (write_f32_directly) {
                            float* base_f32 = is_sh ? (sc.sh_act_f32.data() + static_cast<size_t>(pair_base + t) * row_total)
                                                    : (sc.moe_act_f32.data() + static_cast<size_t>(pair_base + t) * row_total);
                            ap[t] = base_f32 + r0;
                        } else {
                            ap[t] = buf_act[t];
                        }
                    }
                    eval_gate_up_rows_nt<NT_C>(g_type, g_base, cur_g_rb,
                                               u_type, u_base, cur_u_rb,
                                               xp_q8, xp_f, r0, r1, D, nb_d,
                                               params.activation, ap);
                    if (!write_f32_directly) {
                        for (int t = 0; t < NT_C; ++t) {
                            BlockQ8_1_256* dst_q8 = is_sh
                                ? (sc.sh_act_q8.data() + static_cast<size_t>(pair_base + t) * nb_sf + tk.sb)
                                : (sc.moe_act_q8.data() + static_cast<size_t>(pair_base + t) * nb_f + tk.sb);
                            quantize_f32_to_q8_1_256(buf_act[t], dst_q8, 256);
                        }
                    }
                });
            }
        });
    }

    if (params.has_had_down) {
        const int32_t total_had = total_pairs + (cpu_shared ? batch : 0);
        if (total_had > 0) {
            StrixSpinPool::instance().parallel_for(12, [&, total_had, total_pairs, F, SF, nb_f, nb_sf,
                                                        need_moe_act_q8, need_sh_act_q8](int tid, int nt) {
                pin_current_thread_cpu(tid);
                const int32_t chunk = (total_had + nt - 1) / nt;
                const int32_t i0 = tid * chunk;
                const int32_t i1 = std::min(i0 + chunk, total_had);
                for (int32_t idx = i0; idx < i1; ++idx) {
                    if (idx < total_pairs) {
                        float* f = sc.moe_act_f32.data() + static_cast<size_t>(idx) * F;
                        fwht_f32_inplace(f, F);
                        if (need_moe_act_q8) {
                            quantize_f32_to_q8_1_256(f, sc.moe_act_q8.data() + static_cast<size_t>(idx) * nb_f, F);
                        }
                    } else {
                        const int32_t b = idx - total_pairs;
                        float* f = sc.sh_act_f32.data() + static_cast<size_t>(b) * SF;
                        fwht_f32_inplace(f, SF);
                        if (need_sh_act_q8) {
                            quantize_f32_to_q8_1_256(f, sc.sh_act_q8.data() + static_cast<size_t>(b) * nb_sf, SF);
                        }
                    }
                }
            });
        }
    }

    // 4. Phase 2: Disjoint output row slices [d0, d1) across D -> zero atomics, L1-resident W_down!
    constexpr int32_t kRowSlice = 32;
    const int32_t n_slices = (D + kRowSlice - 1) / kRowSlice;
    const size_t sh_d_rb = cpu_shared ? ggml_row_bytes(params.sh_down_type, static_cast<uint64_t>(SF)) : 0;

    StrixSpinPool::instance().parallel_for(12, [&, n_slices, n_groups, cpu_shared, d_rb, sh_d_rb,
                                                eff_down_stride, D, F, SF, nb_f, nb_sf,
                                                need_moe_act_q8, need_sh_act_q8, keep_moe_f32, keep_sh_f32](int tid, int nt) {
        pin_current_thread_cpu(tid);
        const int32_t chunk = (n_slices + nt - 1) / nt;
        const int32_t s0 = tid * chunk;
        const int32_t s1 = std::min(s0 + chunk, n_slices);

        for (int32_t s = s0; s < s1; ++s) {
            const int32_t d0 = s * kRowSlice;
            const int32_t d1 = std::min(d0 + kRowSlice, D);

            // Initialize slice with GPU shared_gate * sh_down (or 0 if CPU shared fallback)
            if (sh_down_in && shared_gate) {
                for (int32_t b = 0; b < batch; ++b) {
                    const float sg = shared_gate[b];
                    const float* src = sh_down_in + static_cast<size_t>(b) * D + d0;
                    float* dst = proj_out + static_cast<size_t>(b) * D + d0;
                    for (int32_t d = 0; d < (d1 - d0); ++d) {
                        dst[d] = sg * src[d];
                    }
                }
            } else {
                for (int32_t b = 0; b < batch; ++b) {
                    std::memset(proj_out + static_cast<size_t>(b) * D + d0, 0,
                                static_cast<size_t>(d1 - d0) * sizeof(float));
                }
            }

            // Optional CPU shared expert fallback (when STRIX_SHARED_OVERLAP=0)
            if (cpu_shared) {
                for (int32_t t0 = 0; t0 < batch; t0 += 4) {
                    const int32_t nt_c = std::min(4, batch - t0);
                    dispatch_nt(nt_c, [&](auto tag) {
                        constexpr int NT_C = decltype(tag)::value;
                        const BlockQ8_1_256* ap_q8[NT_C];
                        const float* ap_f[NT_C];
                        float wts[NT_C];
                        float* op[NT_C];
                        for (int t = 0; t < NT_C; ++t) {
                            const int32_t b = t0 + t;
                            ap_q8[t] = need_sh_act_q8 ? (sc.sh_act_q8.data() + static_cast<size_t>(b) * nb_sf) : nullptr;
                            ap_f[t]  = keep_sh_f32 ? (sc.sh_act_f32.data() + static_cast<size_t>(b) * SF) : nullptr;
                            wts[t]   = shared_gate ? shared_gate[b] : 1.0f;
                            op[t]    = proj_out + static_cast<size_t>(b) * D;
                        }
                        accum_down_rows_nt<NT_C>(params.sh_down_type, params.down_shexp, sh_d_rb,
                                                 ap_q8, ap_f, wts, d0, d1, SF, nb_sf, op);
                    });
                }
            }

            // Accumulate routed experts (grouped by expert so W_down[exp, d0..d1] stays hot in L1!)
            for (int32_t g = 0; g < n_groups; ++g) {
                const auto& grp = sc.groups[static_cast<size_t>(g)];
                const uint8_t* d_base = params.down_exps + static_cast<size_t>(grp.expert_id) * eff_down_stride;
                const float exp_scale = params.down_exps_scale ? params.down_exps_scale[grp.expert_id] : 1.0f;
                for (int32_t t0 = 0; t0 < grp.count; t0 += 4) {
                    const int32_t nt_c = std::min(4, grp.count - t0);
                    dispatch_nt(nt_c, [&](auto tag) {
                        constexpr int NT_C = decltype(tag)::value;
                        const BlockQ8_1_256* ap_q8[NT_C];
                        const float* ap_f[NT_C];
                        float wts[NT_C];
                        float* op[NT_C];
                        for (int t = 0; t < NT_C; ++t) {
                            const int32_t pidx = grp.start + t0 + t;
                            const MoePairInfo& pi = sc.pairs[static_cast<size_t>(pidx)];
                            ap_q8[t] = need_moe_act_q8 ? (sc.moe_act_q8.data() + static_cast<size_t>(pidx) * nb_f) : nullptr;
                            ap_f[t]  = keep_moe_f32 ? (sc.moe_act_f32.data() + static_cast<size_t>(pidx) * F) : nullptr;
                            wts[t]   = pi.weight * exp_scale;
                            op[t]    = proj_out + static_cast<size_t>(pi.tok) * D;
                        }
                        accum_down_rows_nt<NT_C>(params.down_type, d_base, d_rb,
                                                 ap_q8, ap_f, wts, d0, d1, F, nb_f, op);
                    });
                }
            }
        }
    });
}

} // namespace strix::avx512
