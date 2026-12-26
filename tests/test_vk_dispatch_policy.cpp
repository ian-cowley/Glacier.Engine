#include "strix/qwen4_model.h"
#include "strix/vk_runtime.h"

#include <cstdio>
#include <cstdlib>

namespace {

int g_failures = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "[FAIL] %s\n", msg);
        ++g_failures;
    }
}

void test_dp4a_linear_prequantized_q8_0_batch_2_to_5() {
    constexpr uint32_t kQ8_0 = 3u;
    constexpr uint32_t kQ4_K = 0u;
    constexpr uint32_t kQ2_K = 5u;
    constexpr uint64_t kNonNull = 0x10000000ULL;

    // Exact regression from Qwen4-35B-A3B-UD-Q4_K_XL on RADV:
    // cmd_moe_router / cmd_moe_ffn calls cmd_linear(ffn_down_shexp[Q8_0], x_f32_bda=0, x_q8_q, x_q8_ds, ..., batch)
    // for MTP (batch=2), prefill remainder 11396%128 (batch=4), and DFlash2 (batch=5) with K=512.
    // MUST select DP4A whenever x_f32_bda == 0 so x_in is NEVER 0x00000000!
    for (uint32_t b = 1u; b <= 8u; ++b) {
        check(strix::should_use_dp4a_linear(true, kQ8_0, 512u, b, 0ul, kNonNull, kNonNull),
              "Q8_0 K=512 with x_f32_bda==0 MUST use DP4A across batch 1..8");
    }

    // When FP32 activations ARE provided (x_f32_bda != 0), preserve Phase 5A direct-FP32 accuracy for B<=5 Q8_0 (K!=256).
    for (uint32_t b = 1u; b <= 5u; ++b) {
        check(!strix::should_use_dp4a_linear(true, kQ8_0, 512u, b, kNonNull, kNonNull, kNonNull),
              "Q8_0 K=512 with non-null x_f32_bda preserves direct FP32 for B<=5");
    }
    check(strix::should_use_dp4a_linear(true, kQ8_0, 512u, 6u, kNonNull, kNonNull, kNonNull),
          "Q8_0 K=512 with non-null x_f32_bda uses DP4A for B>5");
    check(strix::should_use_dp4a_linear(true, kQ8_0, 256u, 2u, kNonNull, kNonNull, kNonNull),
          "Q8_0 K=256 uses DP4A even at B=2");

    // Non-Q8_0 quants (e.g. Q4_K) use DP4A when Q8_1 buffers are provided.
    check(strix::should_use_dp4a_linear(true, kQ4_K, 512u, 4u, 0ul, kNonNull, kNonNull),
          "Q4_K with pre-quantized Q8_1 uses DP4A");

    // Missing DP4A or missing Q8_1 buffers or non-quantized qt >= 5 must never claim DP4A.
    check(!strix::should_use_dp4a_linear(false, kQ8_0, 512u, 4u, 0ul, kNonNull, kNonNull),
          "has_dp4a==false must return false");
    check(!strix::should_use_dp4a_linear(true, kQ8_0, 512u, 4u, 0ul, 0ul, kNonNull),
          "null x_q8_q_bda must return false");
    check(!strix::should_use_dp4a_linear(true, kQ8_0, 512u, 4u, 0ul, kNonNull, 0ul),
          "null x_q8_ds_bda must return false");
    check(!strix::should_use_dp4a_linear(true, kQ2_K, 512u, 4u, 0ul, kNonNull, kNonNull),
          "qt==5 (Q2_K) handled by dedicated Q2_K path, not qt<5 DP4A");
}

void test_fused_q8_gate_up_policy() {
    constexpr uint32_t kQ4_K = 0u;
    constexpr uint32_t kQ6_K = 2u;
    constexpr uint32_t kQ8_0 = 3u;
    constexpr uint32_t kQ2_K = 5u;
    constexpr uint32_t kDense = 0xFFFFFFFFu;

    // Qwen4-35B-A3B-UD-Q4_K_XL typical layer: D=2048, F=512, SF=512, routed Q4_K/Q6_K, shared Q8_0.
    for (uint32_t b : {1u, 2u, 4u, 5u, 8u, 16u}) {
        check(strix::can_use_fused_q8_gate_up(true, false, false, true,
                                              2048u, 512u, 512u, b,
                                              kQ4_K, kQ4_K, kQ6_K,
                                              kQ8_0, kQ8_0, kQ8_0),
              "Qwen4 UD-Q4_K_XL layer should allow fused Q8 gate+up for batch 1..16");
    }

    // Must disable when shared down weight is BF16/F32 (otherwise cmd_linear would see x_f32_bda==0!).
    check(!strix::can_use_fused_q8_gate_up(true, false, false, true,
                                           2048u, 512u, 512u, 4u,
                                           kQ4_K, kQ4_K, kQ6_K,
                                           kQ8_0, kQ8_0, kDense),
          "BF16/F32 ffn_down_shexp MUST disable fused Q8 gate+up");

    // Must disable when routed down weight is BF16/F32 or Q2_K.
    check(!strix::can_use_fused_q8_gate_up(true, false, false, true,
                                           2048u, 512u, 512u, 4u,
                                           kQ4_K, kQ4_K, kDense,
                                           kQ8_0, kQ8_0, kQ8_0),
          "BF16/F32 ffn_down_exps MUST disable fused Q8 gate+up");
    check(!strix::can_use_fused_q8_gate_up(true, false, false, true,
                                           2048u, 512u, 512u, 4u,
                                           kQ4_K, kQ4_K, kQ2_K,
                                           kQ8_0, kQ8_0, kQ8_0),
          "Q2_K ffn_down_exps MUST disable fused Q8 gate+up");

    // Must disable when DP4A is unavailable, WMMA MoE is active, or Hadamard down is active.
    check(!strix::can_use_fused_q8_gate_up(false, false, false, true,
                                           2048u, 512u, 512u, 4u,
                                           kQ4_K, kQ4_K, kQ6_K,
                                           kQ8_0, kQ8_0, kQ8_0),
          "has_dp4a==false MUST disable fused Q8 gate+up");
    check(!strix::can_use_fused_q8_gate_up(true, true, false, true,
                                           2048u, 512u, 512u, 32u,
                                           kQ4_K, kQ4_K, kQ6_K,
                                           kQ8_0, kQ8_0, kQ8_0),
          "use_wmma_moe==true MUST disable fused Q8 gate+up");
    check(!strix::can_use_fused_q8_gate_up(true, false, true, true,
                                           2048u, 512u, 512u, 4u,
                                           kQ4_K, kQ4_K, kQ6_K,
                                           kQ8_0, kQ8_0, kQ8_0),
          "has_had_down==true MUST disable fused Q8 gate+up");
}

void test_vk_runtime_device_lost_latch() {
    strix::VkRuntime rt;
    check(!rt.is_device_lost(), "fresh VkRuntime is not device-lost");
    rt.mark_device_lost("unit_test_submit", static_cast<VkResult>(-4));
    check(rt.is_device_lost(), "mark_device_lost latches is_device_lost()==true");
    rt.destroy();
    check(!rt.is_device_lost(), "destroy() resets is_device_lost()==false");
}

} // namespace

int main() {
    test_dp4a_linear_prequantized_q8_0_batch_2_to_5();
    test_fused_q8_gate_up_policy();
    test_vk_runtime_device_lost_latch();

    if (g_failures > 0) {
        std::fprintf(stderr, "test_vk_dispatch_policy FAILED (%d failures)\n", g_failures);
        return 1;
    }
    std::printf("test_vk_dispatch_policy PASSED\n");
    return 0;
}
