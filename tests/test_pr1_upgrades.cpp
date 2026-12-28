#include "strix/exact_bithead.h"
#include "strix/nemochonk_moe.h"
#include "strix/qwen4_model.h"
#include "strix/vk_runtime.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <string>
#include <vector>

#ifndef STRIX_DEFAULT_SHADER_DIR
#define STRIX_DEFAULT_SHADER_DIR "shaders"
#endif

namespace {

int g_failures = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++g_failures;
    } else {
        std::printf("PASS: %s\n", msg);
    }
}

uint16_t float_to_half_test(float f) {
    uint32_t x = 0;
    std::memcpy(&x, &f, 4);
    uint32_t sign = (x >> 16) & 0x8000u;
    int32_t exp = static_cast<int32_t>((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = x & 0x7FFFFFu;
    if (exp <= 0) return static_cast<uint16_t>(sign);
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7BFFu);
    uint32_t h = sign | (static_cast<uint32_t>(exp) << 10) | (mant >> 13);
    if ((mant & 0x1FFFu) >= 0x1000u) h += 1u;
    return static_cast<uint16_t>(h);
}

void test_nemochonk_2bucket_slot_pool() {
    // Real StageB-Final layout: 17 layers @ 2.75 bpw (2,162,688 B) + 12 layers @ 2.25 bpw (1,769,472 B)
    std::vector<uint32_t> strides(41, 0u);
    const int hi_ids[] = {3, 4, 5, 7, 10, 12, 15, 17, 20, 22, 25, 27, 32, 34, 36, 37, 40};
    const int lo_ids[] = {8, 9, 13, 14, 18, 19, 23, 24, 28, 29, 30, 33};
    for (int id : hi_ids) strides[id] = strix::nemochonk::kMistral5ExpertStrideBytes;
    for (int id : lo_ids) strides[id] = strix::nemochonk::kMistral5ExpertStride2Bytes;

    auto plan = strix::nemochonk::compute_nemochonk_slot_pool_plan(strides, 512u);
    check(plan.is_mixed(), "2-bucket plan detects mixed strides");
    check(plan.hi_layers == 17u && plan.lo_layers == 12u, "2-bucket counts 17 hi + 12 lo layers");
    check(plan.hi_stride_bytes == 2162688ULL, "hi stride == 2,162,688 B");
    check(plan.lo_stride_bytes == 1769472ULL, "lo stride == 1,769,472 B");
    check(plan.reclaimed_bytes == 2304ULL * 1024ULL * 1024ULL, "reclaimed == exact 2,304 MiB (2.25 GiB)");
    check(plan.bda_table_meta_bytes == 29ULL * 512ULL * 8ULL, "BDA table metadata == 116 KiB");
    check(plan.layer_bucket[3] == 0u && plan.layer_bucket[8] == 1u, "layer bucket routing matches shard type");

    // Uniform baseline: 0 reclaimed
    std::vector<uint32_t> uni(29, strix::nemochonk::kMistral5ExpertStrideBytes);
    auto uplan = strix::nemochonk::compute_nemochonk_slot_pool_plan(uni, 512u);
    check(!uplan.is_mixed() && uplan.reclaimed_bytes == 0ULL, "uniform strides stay single-bucket with 0 reclaimed");
}

void test_tq3_key_centering() {
    constexpr size_t T = 128, H = 4, D = 64;
    std::mt19937 rng(42);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    // Case 1: Non-QK-Norm keys with large DC bias
    std::vector<float> keys_biased(T * H * D);
    for (size_t t = 0; t < T; ++t)
        for (size_t h = 0; h < H; ++h)
            for (size_t d = 0; d < D; ++d)
                keys_biased[(t * H + h) * D + d] = 5.0f + 0.5f * nd(rng);

    std::vector<float> k_mean;
    bool rec_biased = strix::compute_tq3_k_mean_per_head(keys_biased.data(), T, H, D, k_mean, 0.0f);
    check(rec_biased && k_mean.size() == H * D, "TQ3 key centering activates on DC-biased non-QK-Norm keys");
    float max_err = 0.0f;
    for (float v : k_mean) max_err = std::max(max_err, std::fabs(v - 5.0f));
    check(max_err < 0.25f, "TQ3 per-head mean recovers ~5.0 DC bias accurately");

    // Case 2: Gemma 4 (softcap > 0) auto-skips centering to preserve exact parity
    bool rec_softcap = strix::compute_tq3_k_mean_per_head(keys_biased.data(), T, H, D, k_mean, 50.0f);
    check(!rec_softcap, "TQ3 key centering skips when softcap > 0 (Gemma 4 exact parity)");

    // Case 3: Zero-mean QK-Norm keys stay uncentered
    std::vector<float> keys_zero(T * H * D);
    for (auto& v : keys_zero) v = nd(rng);
    bool rec_zero = strix::compute_tq3_k_mean_per_head(keys_zero.data(), T, H, D, k_mean, 0.0f);
    check(!rec_zero, "TQ3 key centering skips zero-mean QK-Norm keys");
}

void test_exact_bithead_cpu_and_vk() {
    // Verify strict FP16 ceiling rounding invariant
    for (float v : {0.0f, 1e-4f, 0.123456f, 3.1415926f, 17.777f, 1024.13f, 65000.3f}) {
        uint16_t h = strix::fp32_to_fp16_ceil(v);
        float back = strix::fp16_to_fp32_exact(h);
        if (back < v) {
            std::fprintf(stderr, "FAIL: fp16_ceil violated for %g -> %g\n", v, back);
            ++g_failures;
            return;
        }
    }
    check(true, "fp32_to_fp16_ceil strictly >= input for all test magnitudes");

    // Build realistic outlier-heavy Q8_0 LM head (V=1024, K=256) with 32 fixed sink channels
    constexpr uint32_t V = 1024u, K = 256u, NB = K / 32u;
    const size_t row_bytes = NB * 34u;
    std::mt19937 rng(1234);
    std::normal_distribution<float> nd(0.0f, 0.1f);
    std::vector<uint8_t> q8(V * row_bytes, 0u);
    for (uint32_t r = 0; r < V; ++r) {
        for (uint32_t b = 0; b < NB; ++b) {
            uint8_t* bp = q8.data() + static_cast<size_t>(r) * row_bytes + static_cast<size_t>(b) * 34u;
            uint16_t d16 = float_to_half_test(0.015f + 0.005f * std::fabs(nd(rng)));
            std::memcpy(bp, &d16, 2);
            for (uint32_t j = 0; j < 32u; ++j) {
                int q = std::clamp(static_cast<int>(std::llround(nd(rng) * 300.0f)), -127, 127);
                bp[2 + j] = static_cast<uint8_t>(static_cast<int8_t>(q));
            }
        }
    }

    // Create 16 calibration + 16 held-out hidden states with strong fixed outlier channels [0..31]
    auto make_h = [&](uint32_t n) {
        std::vector<float> H(n * K, 0.0f);
        for (uint32_t i = 0; i < n; ++i) {
            for (uint32_t d = 0; d < K; ++d) {
                float s = (d < 32u) ? 4.0f : 0.25f;
                H[i * K + d] = s * nd(rng);
            }
        }
        return H;
    };
    auto H_cal  = make_h(16u);
    auto H_test = make_h(16u);

    auto sinks = strix::ExactBitHeadIndex::calibrate_sink_channels(H_cal.data(), 16u, K, 32u);
    check(sinks.size() == 32u, "ExactBitHead calibrated 32 sink channels");

    strix::ExactBitHeadIndex idx;
    std::string err;
    check(idx.pack_q8_0(q8.data(), V, K, sinks, &err), "ExactBitHead pack_q8_0 succeeded");

    // Duplicate outlier indices must be rejected so w_out never double-counts channels.
    auto dup_sinks = sinks;
    dup_sinks[1] = dup_sinks[0];
    strix::ExactBitHeadIndex dup_idx;
    std::string dup_err;
    check(!dup_idx.pack_q8_0(q8.data(), V, K, dup_sinks, &dup_err), "ExactBitHead rejects duplicate outlier indices");

    uint32_t cpu_mismatches = 0u;
    uint32_t tot_surv = 0u;
    for (uint32_t i = 0; i < 16u; ++i) {
        const float* h = H_test.data() + i * K;
        float best_ref = -std::numeric_limits<float>::infinity();
        uint32_t ref_id = 0u;
        for (uint32_t r = 0; r < V; ++r) {
            float z = idx.exact_dot_row_cpu(q8.data(), r, h);
            if (z > best_ref) { best_ref = z; ref_id = r; }
        }
        auto res = idx.argmax_cpu(q8.data(), h);
        tot_surv += res.survivors;
        if (!res.valid || res.argmax_id != ref_id) ++cpu_mismatches;
    }
    std::printf("  ExactBitHead CPU avg survivors: %.1f / %u (%.2f%%)\n",
                static_cast<double>(tot_surv) / 16.0, V, 100.0 * static_cast<double>(tot_surv) / (16.0 * V));
    check(cpu_mismatches == 0u, "ExactBitHead CPU certified 0/16 argmax mismatches");

#if STRIX_HAS_VULKAN
    strix::VkRuntime rt;
    if (rt.init(0, &err)) {
        std::printf("  Vulkan device: %s | host_cached=%d ext_host=%d ext_host_verified=%d\n",
                    rt.caps().device_name.c_str(),
                    rt.caps().has_host_cached_mem_type ? 1 : 0,
                    rt.caps().has_ext_external_memory_host ? 1 : 0,
                    rt.caps().ext_host_coherent_verified ? 1 : 0);

        // Verify host_cached buffer GPU->CPU coherency & free_buffer safety
        const size_t hc_bytes = 4ULL * 1024ULL * 1024ULL;
        auto hc = rt.alloc_buffer(hc_bytes, /*host_cached=*/true, /*device_only=*/false);
        check(hc.valid() && hc.host_ptr != nullptr, "VkRuntime host_cached buffer allocation valid");
        if (!rt.caps().has_host_cached_mem_type && rt.caps().has_ext_external_memory_host) {
            check(rt.caps().ext_host_coherent_verified && hc.imported_host_ptr != nullptr,
                  "RADV missing HOST_CACHED uses verified VK_EXT_external_memory_host WB import");
        }
        // Real GPU fill -> CPU readback check on host_cached buffer
        {
            VkCommandBuffer cb = rt.alloc_command_buffer();
            VkFence f = rt.create_fence(false);
            rt.begin_cmd(cb, true);
            vkCmdFillBuffer(cb, hc.buffer, 0, hc_bytes, 0xA55A1234u);
            rt.cmd_barrier_host_read(cb);
            rt.end_cmd(cb);
            rt.submit_and_wait(cb, f);
            const auto* p32 = static_cast<const uint32_t*>(hc.host_ptr);
            bool ok = true;
            for (size_t i = 0; i < hc_bytes / 4; i += 64) {
                if (p32[i] != 0xA55A1234u) { ok = false; break; }
            }
            check(ok, "VkRuntime host_cached GPU->CPU coherency verified");
            rt.free_command_buffer(cb);
            rt.destroy_fence(f);
        }
        rt.free_buffer(hc);

        strix::ExactBitHeadVk vk_ebh;
        if (vk_ebh.init(&rt, idx, STRIX_DEFAULT_SHADER_DIR, 1024u, &err)) {
            auto wbuf = rt.alloc_buffer(q8.size(), false, false);
            rt.upload_to_buffer(wbuf, q8.data(), q8.size(), 0);
            uint32_t vk_mismatches = 0u;
            for (uint32_t i = 0; i < 16u; ++i) {
                const float* h = H_test.data() + i * K;
                auto ref = idx.argmax_cpu(q8.data(), h);
                auto got = vk_ebh.argmax_q8_0(wbuf.bda, h);
                if (!got.valid || got.argmax_id != ref.argmax_id) ++vk_mismatches;
            }
            rt.free_buffer(wbuf);
            vk_ebh.destroy();
            check(vk_mismatches == 0u, "ExactBitHead Vulkan 2-pass certified 0/16 argmax mismatches");
        } else {
            std::printf("  SKIP Vulkan ExactBitHead (shaders unavailable: %s)\n", err.c_str());
        }
        rt.destroy();
    } else {
        std::printf("  SKIP Vulkan runtime tests (%s)\n", err.c_str());
    }
#endif
}

} // namespace

void test_tidal_qsa_policy() {
    // stride 0/1 = disabled (exact): never skip any trunk or MTP slot
    for (int32_t s : {0, 1}) {
        for (int32_t slot = 0; slot < 11; ++slot) {
            check(!strix::should_skip_qsa_indexer_tidal(s, false, slot), "tidal stride<=1 never skips trunk slot");
        }
        check(!strix::should_skip_qsa_indexer_tidal(s, true, 10), "tidal stride<=1 never skips MTP");
    }
    // stride 2 (Skip1): keep {0,2,4,6,8}, skip {1,3,5,7,9}, never skip MTP or negative slots
    bool ok2 = true;
    for (int32_t slot = 0; slot < 10; ++slot) {
        const bool expected = (slot % 2) != 0;
        if (strix::should_skip_qsa_indexer_tidal(2, false, slot) != expected) ok2 = false;
    }
    check(ok2, "tidal stride=2 keeps even trunk QSA slots and skips odd slots");
    check(!strix::should_skip_qsa_indexer_tidal(2, true, 1), "tidal stride=2 never skips MTP even on odd slot");
    check(!strix::should_skip_qsa_indexer_tidal(2, true, 10), "tidal stride=2 never skips MTP slot 10");
    check(!strix::should_skip_qsa_indexer_tidal(2, false, -1), "tidal stride=2 never skips invalid negative slot");

    // stride 4: keep {0,4,8}, skip {1,2,3,5,6,7,9}
    bool ok4 = true;
    for (int32_t slot = 0; slot < 10; ++slot) {
        const bool expected = (slot % 4) != 0;
        if (strix::should_skip_qsa_indexer_tidal(4, false, slot) != expected) ok4 = false;
    }
    check(ok4, "tidal stride=4 keeps {0,4,8} and skips {1,2,3,5,6,7,9}");
}

int main() {
    test_nemochonk_2bucket_slot_pool();
    test_tq3_key_centering();
    test_exact_bithead_cpu_and_vk();
    test_tidal_qsa_policy();
    if (g_failures > 0) {
        std::fprintf(stderr, "test_pr1_upgrades FAILED (%d failures)\n", g_failures);
        return 1;
    }
    std::printf("test_pr1_upgrades: ALL PASSED\n");
    return 0;
}
