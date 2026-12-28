#include "strix/exact_bithead.h"
#include "strix/htq2_format.h"
#include "strix/vk_runtime.h"
#include "strix/xattention.h"

#include <algorithm>
#include <chrono>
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

void test_cpu_invariants() {
    // 1. HTQ2 {-127, -38, +38, +127} codebook accuracy
    const double fp_cb[4] = {-1.5104176, -0.4527800, 0.4527800, 1.5104176};
    const double i8_cb[4] = {-127.0, -38.0, 38.0, 127.0};
    double dot = 0.0, nf = 0.0, ni = 0.0;
    for (int i = 0; i < 4; ++i) {
        dot += fp_cb[i] * i8_cb[i];
        nf += fp_cb[i] * fp_cb[i];
        ni += i8_cb[i] * i8_cb[i];
    }
    const double cb_cos = dot / (std::sqrt(nf) * std::sqrt(ni));
    check(cb_cos > 0.999999, "HTQ2 int8 {-127,-38,+38,+127} codebook cosine > 0.999999");

    // 2. Zero-I2F 0x4B400000 exactness across worst-case 64-elem int8 dot range
    bool i2f_ok = true;
    for (int32_t v : {-1032256, -500000, -127, -1, 0, 1, 127, 500000, 1032256}) {
        uint32_t bits = static_cast<uint32_t>(0x4B400000 + v);
        float f = 0.0f;
        std::memcpy(&f, &bits, 4);
        f -= 12582912.0f;
        if (f != static_cast<float>(v)) i2f_ok = false;
    }
    check(i2f_ok, "Zero-I2F magic constant 0x4B400000 exact on [-1032256, +1032256]");

    // 3. XAttention keep-block selection invariants
    check(strix::compute_xattention_k_keep(387u, 0.20f) == 78u, "XAttention k_keep(387, 0.20) == 78");
    const float scores[10] = {1.0f, 0.2f, 5.0f, 0.1f, 3.0f, 5.0f, 0.3f, 2.0f, 0.4f, 0.9f};
    uint32_t keep[4]{};
    strix::select_xattention_keep_blocks(scores, 9u, 4u, keep);
    // Must always keep 0 (sink) and 9 (local diagonal), plus top-2 tied 5.0f blocks (2 and 5)
    check(keep[0] == 0u && keep[1] == 2u && keep[2] == 5u && keep[3] == 9u,
          "XAttention select_xattention_keep_blocks retains sink=0, diag=qb, and deterministic top-K");
}

#if STRIX_HAS_VULKAN
void test_exact_bithead_dp4a_vk(strix::VkRuntime& rt, const std::string& sdir) {
    if (!rt.caps().has_dp4a) {
        std::printf("SKIP: ExactBitHeadDp4aVk (no DP4A support)\n");
        return;
    }
    constexpr uint32_t V = 4096u, K = 512u, nb32 = K / 32u;
    const size_t row_bytes = static_cast<size_t>(nb32) * 34ULL;
    std::mt19937 rng(2026);
    std::uniform_int_distribution<int> qdist(-127, 127);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    std::vector<uint8_t> q8_weights(static_cast<size_t>(V) * row_bytes);
    for (uint32_t r = 0; r < V; ++r) {
        for (uint32_t b = 0; b < nb32; ++b) {
            uint8_t* bp = q8_weights.data() + static_cast<size_t>(r) * row_bytes + static_cast<size_t>(b) * 34ULL;
            const uint16_t d16 = float_to_half_test(0.015f + 0.005f * std::fabs(nd(rng)));
            std::memcpy(bp, &d16, 2);
            for (uint32_t j = 0; j < 32u; ++j) bp[2 + j] = static_cast<uint8_t>(static_cast<int8_t>(qdist(rng)));
        }
    }

    // Calibrate top-32 sink channels with realistic outliers
    std::vector<float> calib(16ULL * K);
    for (size_t t = 0; t < 16; ++t) {
        for (uint32_t d = 0; d < K; ++d) {
            calib[t * K + d] = nd(rng) * (d < 32u ? 18.0f : 1.0f);
        }
    }
    auto sinks = strix::ExactBitHeadIndex::calibrate_sink_channels(calib.data(), 16, K, 32u);
    strix::ExactBitHeadIndex idx;
    std::string err;
    check(idx.pack_q8_0(q8_weights.data(), V, K, sinks, &err), "ExactBitHeadIndex::pack_q8_0 w/ r_whi");
    check(idx.r_whi_fp16().size() == V, "ExactBitHeadIndex computes r_whi for all rows");

    strix::ExactBitHeadVk fp32_vk;
    strix::ExactBitHeadDp4aVk dp4a_vk;
    if (!fp32_vk.init(&rt, idx, sdir, 4096u, &err) || !dp4a_vk.init(&rt, idx, sdir, 4096u, &err)) {
        std::fprintf(stderr, "FAIL: ExactBitHead init failed: %s\n", err.c_str());
        ++g_failures;
        return;
    }
    strix::VkBufferRef wbuf = rt.alloc_buffer(q8_weights.size(), false, false);
    rt.upload_to_buffer(wbuf, q8_weights.data(), q8_weights.size(), 0);

    int mism_cpu = 0, mism_fp32 = 0, invalid_cnt = 0;
    uint64_t surv_sum = 0;
    std::vector<float> h(K);
    for (int q = 0; q < 16; ++q) {
        for (uint32_t d = 0; d < K; ++d) h[d] = nd(rng) * (d < 32u ? 15.0f : 1.0f);
        auto r_cpu  = idx.argmax_cpu(q8_weights.data(), h.data());
        auto r_fp32 = fp32_vk.argmax_q8_0(wbuf.bda, h.data());
        auto r_dp4a = dp4a_vk.argmax_q8_0(wbuf.bda, h.data());
        if (!r_dp4a.valid) ++invalid_cnt;
        if (r_dp4a.argmax_id != r_cpu.argmax_id) ++mism_cpu;
        if (r_dp4a.argmax_id != r_fp32.argmax_id) ++mism_fp32;
        surv_sum += r_dp4a.survivors;
    }
    // Fail-closed NaN guard check (P2)
    h[0] = std::numeric_limits<float>::quiet_NaN();
    const auto nan_res = dp4a_vk.argmax_q8_0(wbuf.bda, h.data());
    check(!nan_res.valid, "ExactBitHeadDp4aVk fails closed (valid=false) on NaN activation");
    rt.free_buffer(wbuf);
    std::printf("  [ExactBitHeadDp4aVk] V=%u K=%u | mism_cpu=%d/16 mism_fp32=%d/16 invalid=%d avg_surv=%.1f\n",
                V, K, mism_cpu, mism_fp32, invalid_cnt, static_cast<double>(surv_sum) / 16.0);
    check(invalid_cnt == 0 && mism_cpu == 0 && mism_fp32 == 0,
          "ExactBitHeadDp4aVk achieves 0/16 certified-exact argmax mismatches vs CPU & FP32 VK");
}

void test_htq2_dp4a_vk(strix::VkRuntime& rt, const std::string& sdir) {
    if (!rt.caps().has_dp4a) {
        std::printf("SKIP: HTQ2-LUT256-DP4A VK test (no DP4A support)\n");
        return;
    }
    constexpr uint32_t K = 2048u, N = 1024u, B = 5u, topk = 4u, n_exp = 8u;
    constexpr uint32_t total_pairs = B * topk;
    const size_t exp_stride = strix::htq2_soa_expert_stride_bytes(K, N);
    const size_t q2_gu = strix::htq2_soa_q2_bytes(N, K);
    const size_t sc_gu = strix::htq2_soa_scale_bytes(N, K);
    const size_t q2_dn = strix::htq2_soa_q2_bytes(K, N);
    const size_t sc_dn = strix::htq2_soa_scale_bytes(K, N);

    std::mt19937 rng(777);
    std::uniform_int_distribution<int> bdist(0, 255);
    std::normal_distribution<float> nd(0.0f, 0.5f);

    std::vector<uint8_t> h_exp(n_exp * exp_stride, 0u);
    for (uint32_t e = 0; e < n_exp; ++e) {
        uint8_t* base = h_exp.data() + e * exp_stride;
        for (size_t i = 0; i < q2_gu; ++i) base[i] = static_cast<uint8_t>(bdist(rng));
        for (size_t i = 0; i < sc_gu / 2; ++i) {
            uint16_t h16 = float_to_half_test(0.02f + 0.01f * std::fabs(nd(rng)));
            std::memcpy(base + q2_gu + i * 2, &h16, 2);
        }
        uint8_t* up = base + q2_gu + sc_gu;
        for (size_t i = 0; i < q2_gu; ++i) up[i] = static_cast<uint8_t>(bdist(rng));
        for (size_t i = 0; i < sc_gu / 2; ++i) {
            uint16_t h16 = float_to_half_test(0.02f + 0.01f * std::fabs(nd(rng)));
            std::memcpy(up + q2_gu + i * 2, &h16, 2);
        }
        uint8_t* dn = base + 2 * (q2_gu + sc_gu);
        for (size_t i = 0; i < q2_dn; ++i) dn[i] = static_cast<uint8_t>(bdist(rng));
        for (size_t i = 0; i < sc_dn / 2; ++i) {
            uint16_t h16 = float_to_half_test(0.02f + 0.01f * std::fabs(nd(rng)));
            std::memcpy(dn + q2_dn + i * 2, &h16, 2);
        }
    }

    std::vector<float> h_x(B * K);
    for (float& v : h_x) v = nd(rng);
    std::vector<uint32_t> h_ids(total_pairs);
    std::vector<float> h_wts(total_pairs);
    for (uint32_t b = 0; b < B; ++b) {
        for (uint32_t t = 0; t < topk; ++t) {
            h_ids[b * topk + t] = (b + t) % n_exp;
            h_wts[b * topk + t] = 0.25f;
        }
    }
    std::vector<strix::StrixExpertGroup> h_grps(total_pairs);
    const uint32_t ng = strix::build_expert_groups(h_ids.data(), h_wts.data(), B, topk, 1.0f, h_grps.data());

    std::string err;
    struct PcWht64Q8 { uint64_t src_addr; uint64_t dst_addr; uint32_t total_blocks; uint32_t sc_offset_bytes; };
    struct PcFwht { uint64_t data_addr; uint32_t block_size; uint32_t total_elems; };
    auto p_fwht    = rt.create_pipeline_from_file(sdir + "/fwht.spv", sizeof(PcFwht), 32, {}, &err);
    auto p_wq8     = rt.create_pipeline_from_file(sdir + "/wht64_q8_64.spv", sizeof(PcWht64Q8), 32, {}, &err);
    auto p_gu_fp32 = rt.create_pipeline_from_file(sdir + "/htq2_moe_swiglu.spv", sizeof(strix::PcHtq2Swiglu), 32, {{0, 0u}}, &err);
    auto p_gu_dp4a = rt.create_pipeline_from_file(sdir + "/htq2_moe_swiglu.spv", sizeof(strix::PcHtq2Swiglu), 32, {{0, 1u}}, &err);
    auto p_dn_fp32 = rt.create_pipeline_from_file(sdir + "/htq2_moe_down.spv", sizeof(strix::PcHtq2Down), 32, {{0, 0u}}, &err);
    auto p_dn_dp4a = rt.create_pipeline_from_file(sdir + "/htq2_moe_down.spv", sizeof(strix::PcHtq2Down), 32, {{0, 1u}}, &err);
    if (!p_fwht.valid() || !p_wq8.valid() || !p_gu_fp32.valid() || !p_gu_dp4a.valid() || !p_dn_fp32.valid() || !p_dn_dp4a.valid()) {
        std::fprintf(stderr, "FAIL: HTQ2 pipeline load failed: %s\n", err.c_str());
        ++g_failures;
        return;
    }

    auto b_exp = rt.alloc_buffer(h_exp.size(), false, false);
    auto b_x   = rt.alloc_buffer(h_x.size() * sizeof(float), false, false);
    auto b_xr  = rt.alloc_buffer(h_x.size() * sizeof(float), false, false);
    auto b_mid = rt.alloc_buffer(static_cast<size_t>(total_pairs) * N * sizeof(float), false, false);
    auto b_mr  = rt.alloc_buffer(static_cast<size_t>(total_pairs) * N * sizeof(float), false, false);
    auto b_out_fp = rt.alloc_buffer(static_cast<size_t>(total_pairs) * K * sizeof(float), true, false);
    auto b_out_dp = rt.alloc_buffer(static_cast<size_t>(total_pairs) * K * sizeof(float), true, false);
    auto b_grp = rt.alloc_buffer(ng * sizeof(strix::StrixExpertGroup), false, false);
    const size_t max_el = std::max<size_t>(B * K, total_pairs * N);
    const uint32_t x_sc_off = static_cast<uint32_t>((B * K + 255u) & ~255u);
    const uint32_t m_sc_off = static_cast<uint32_t>((total_pairs * N + 255u) & ~255u);
    auto b_q8  = rt.alloc_buffer(((max_el + 255u) & ~size_t(255u)) + ((max_el / 64u) * 4u + 255u), false, false);
    rt.upload_to_buffer(b_exp, h_exp.data(), h_exp.size(), 0);
    rt.upload_to_buffer(b_x, h_x.data(), h_x.size() * sizeof(float), 0);
    rt.upload_to_buffer(b_grp, h_grps.data(), ng * sizeof(strix::StrixExpertGroup), 0);

    VkCommandBuffer cb = rt.alloc_command_buffer();
    VkFence fn = rt.create_fence(false);

    auto run_fp32 = [&]() {
        rt.begin_cmd(cb, true);
        VkBufferCopy bc_x{b_x.offset, b_xr.offset, h_x.size() * sizeof(float)};
        vkCmdCopyBuffer(cb, b_x.buffer, b_xr.buffer, 1, &bc_x);
        rt.cmd_barrier_transfer_to_compute(cb);
        PcFwht pf{b_xr.bda, 64u, B * K};
        rt.cmd_dispatch(cb, p_fwht, &pf, sizeof(pf), (B * K) / 64u, 1u, 1u);
        rt.cmd_barrier_compute(cb);
        strix::PcHtq2Swiglu ps{b_exp.bda, b_xr.bda, b_grp.bda, b_mid.bda, exp_stride, K, N, ng, 0u, 10.0f, 0u};
        rt.cmd_dispatch(cb, p_gu_fp32, &ps, sizeof(ps), (N + 3u) / 4u, ng, 1u);
        rt.cmd_barrier_compute(cb);
        VkBufferCopy bc_m{b_mid.offset, b_mr.offset, static_cast<size_t>(total_pairs) * N * sizeof(float)};
        vkCmdCopyBuffer(cb, b_mid.buffer, b_mr.buffer, 1, &bc_m);
        rt.cmd_barrier_transfer_to_compute(cb);
        PcFwht pfm{b_mr.bda, 64u, total_pairs * N};
        rt.cmd_dispatch(cb, p_fwht, &pfm, sizeof(pfm), (total_pairs * N) / 64u, 1u, 1u);
        rt.cmd_barrier_compute(cb);
        strix::PcHtq2Down pd{b_exp.bda, b_mr.bda, b_grp.bda, b_out_fp.bda, exp_stride, K, N, ng, 0u};
        rt.cmd_dispatch(cb, p_dn_fp32, &pd, sizeof(pd), (K + 3u) / 4u, ng, 1u);
        rt.cmd_barrier_host_read(cb);
        rt.end_cmd(cb);
        rt.submit_and_wait(cb, fn);
    };

    auto run_dp4a = [&]() {
        rt.begin_cmd(cb, true);
        PcWht64Q8 px{b_x.bda, b_q8.bda, (B * K) / 64u, x_sc_off};
        rt.cmd_dispatch(cb, p_wq8, &px, sizeof(px), ((B * K) / 64u + 3u) / 4u, 1u, 1u);
        rt.cmd_barrier_compute(cb);
        strix::PcHtq2Swiglu ps{b_exp.bda, b_q8.bda, b_grp.bda, b_mid.bda, exp_stride, K, N, ng, x_sc_off, 10.0f, 0u};
        rt.cmd_dispatch(cb, p_gu_dp4a, &ps, sizeof(ps), (N + 3u) / 4u, ng, 1u);
        rt.cmd_barrier_compute(cb);
        PcWht64Q8 pm{b_mid.bda, b_q8.bda, (total_pairs * N) / 64u, m_sc_off};
        rt.cmd_dispatch(cb, p_wq8, &pm, sizeof(pm), ((total_pairs * N) / 64u + 3u) / 4u, 1u, 1u);
        rt.cmd_barrier_compute(cb);
        strix::PcHtq2Down pd{b_exp.bda, b_q8.bda, b_grp.bda, b_out_dp.bda, exp_stride, K, N, ng, m_sc_off};
        rt.cmd_dispatch(cb, p_dn_dp4a, &pd, sizeof(pd), (K + 3u) / 4u, ng, 1u);
        rt.cmd_barrier_host_read(cb);
        rt.end_cmd(cb);
        rt.submit_and_wait(cb, fn);
    };

    run_fp32();
    run_dp4a();
    const auto* out_fp = static_cast<const float*>(b_out_fp.host_ptr);
    const auto* out_dp = static_cast<const float*>(b_out_dp.host_ptr);
    double dot = 0.0, nf = 0.0, nd_ = 0.0;
    bool non_fin = false;
    for (size_t i = 0; i < static_cast<size_t>(total_pairs) * K; ++i) {
        if (!std::isfinite(out_dp[i])) non_fin = true;
        dot += static_cast<double>(out_fp[i]) * out_dp[i];
        nf  += static_cast<double>(out_fp[i]) * out_fp[i];
        nd_ += static_cast<double>(out_dp[i]) * out_dp[i];
    }
    const double cos_sim = dot / (std::sqrt(nf) * std::sqrt(nd_));

    auto bench_ms = [&](auto&& fn_run) {
        for (int i = 0; i < 3; ++i) fn_run();
        auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < 20; ++i) fn_run();
        auto t1 = std::chrono::steady_clock::now();
        return std::chrono::duration<double, std::milli>(t1 - t0).count() / 20.0;
    };
    const double ms_fp = bench_ms(run_fp32);
    const double ms_dp = bench_ms(run_dp4a);
    std::printf("  [HTQ2-LUT256-DP4A] K=%u N=%u B=%u ng=%u | cos=%.6f nonFin=%d | FP32=%.3f ms DP4A=%.3f ms (%.2fx)\n",
                K, N, B, ng, cos_sim, non_fin ? 1 : 0, ms_fp, ms_dp, ms_fp / ms_dp);
    check(!non_fin && cos_sim >= 0.9995, "HTQ2-LUT256-DP4A VK matches FP32 reference (cos >= 0.9995, nf=0)");

    rt.free_command_buffer(cb);
    rt.destroy_fence(fn);
    rt.destroy_pipeline(p_fwht); rt.destroy_pipeline(p_wq8);
    rt.destroy_pipeline(p_gu_fp32); rt.destroy_pipeline(p_gu_dp4a);
    rt.destroy_pipeline(p_dn_fp32); rt.destroy_pipeline(p_dn_dp4a);
    rt.free_buffer(b_exp); rt.free_buffer(b_x); rt.free_buffer(b_xr);
    rt.free_buffer(b_mid); rt.free_buffer(b_mr); rt.free_buffer(b_q8);
    rt.free_buffer(b_out_fp); rt.free_buffer(b_out_dp); rt.free_buffer(b_grp);
}

void test_xattention_tiled_vk(strix::VkRuntime& rt, const std::string& sdir) {
    constexpr uint32_t T = 1024u, nQH = 2u, nKVH = 1u, HD = 512u, STRIDE = 16u;
    constexpr uint32_t n_blk = (T + 63u) / 64u;
    const uint32_t k_keep = strix::compute_xattention_k_keep(n_blk, 0.25f);
    std::string err;
    auto p_dense  = rt.create_pipeline_from_file(sdir + "/flash_xattn_tiled.spv", sizeof(strix::PcXAttentionTiled), 32, {{0, 0u}, {1, HD}, {2, STRIDE}}, &err);
    auto p_score  = rt.create_pipeline_from_file(sdir + "/flash_xattn_tiled.spv", sizeof(strix::PcXAttentionTiled), 32, {{0, 1u}, {1, HD}, {2, STRIDE}}, &err);
    auto p_sparse = rt.create_pipeline_from_file(sdir + "/flash_xattn_tiled.spv", sizeof(strix::PcXAttentionTiled), 32, {{0, 2u}, {1, HD}, {2, STRIDE}}, &err);
    if (!p_dense.valid() || !p_score.valid() || !p_sparse.valid()) {
        std::fprintf(stderr, "FAIL: XAttention pipeline load failed: %s\n", err.c_str());
        ++g_failures;
        return;
    }

    std::mt19937 rng(12345);
    std::normal_distribution<float> nd(0.0f, 0.2f);
    std::vector<uint16_t> hq(T * nQH * HD), hk(T * nKVH * HD), hv(T * nKVH * HD);
    for (auto& x : hq) x = float_to_half_test(nd(rng));
    for (auto& x : hk) x = float_to_half_test(nd(rng));
    for (auto& x : hv) x = float_to_half_test(nd(rng));

    auto bq = rt.alloc_buffer(hq.size() * 2, false, false);
    auto bk = rt.alloc_buffer(hk.size() * 2, false, false);
    auto bv = rt.alloc_buffer(hv.size() * 2, false, false);
    auto bo_d = rt.alloc_buffer(static_cast<size_t>(T) * nQH * HD * 4, true, false);
    auto bo_s = rt.alloc_buffer(static_cast<size_t>(T) * nQH * HD * 4, true, false);
    auto bsc  = rt.alloc_buffer(static_cast<size_t>(nQH) * n_blk * n_blk * 4, true, false);
    auto bkp  = rt.alloc_buffer(static_cast<size_t>(nQH) * n_blk * k_keep * 4, false, false);
    rt.upload_to_buffer(bq, hq.data(), hq.size() * 2, 0);
    rt.upload_to_buffer(bk, hk.data(), hk.size() * 2, 0);
    rt.upload_to_buffer(bv, hv.data(), hv.size() * 2, 0);

    strix::PcXAttentionTiled pc{bq.bda, bk.bda, bv.bda, bo_d.bda, bsc.bda, bkp.bda, T, nQH, nKVH, n_blk, k_keep, 1.0f, 0u, 0u};
    VkCommandBuffer cb = rt.alloc_command_buffer();
    VkFence fn = rt.create_fence(false);

    // 1. Dense + Tiled Antidiagonal Scorer
    rt.begin_cmd(cb, true);
    rt.cmd_dispatch(cb, p_dense, &pc, sizeof(pc), (T + 3u) / 4u, 1u, nQH);
    rt.cmd_dispatch(cb, p_score, &pc, sizeof(pc), (n_blk + 15u) / 16u, n_blk, nQH);
    rt.cmd_barrier_host_read(cb);
    rt.end_cmd(cb);
    rt.submit_and_wait(cb, fn);

    // 2. Select keep blocks from scores (with sink=0 & diag=qb)
    const auto* sc_ptr = static_cast<const float*>(bsc.host_ptr);
    std::vector<uint32_t> h_keep(static_cast<size_t>(nQH) * n_blk * k_keep, 0u);
    for (uint32_t qh = 0; qh < nQH; ++qh) {
        for (uint32_t qb = 0; qb < n_blk; ++qb) {
            strix::select_xattention_keep_blocks(
                sc_ptr + (static_cast<size_t>(qh) * n_blk + qb) * n_blk,
                qb, k_keep,
                h_keep.data() + (static_cast<size_t>(qh) * n_blk + qb) * k_keep);
        }
    }
    rt.upload_to_buffer(bkp, h_keep.data(), h_keep.size() * 4, 0);

    // 3. Sparse XAttention (MODE=2)
    pc.out_addr = bo_s.bda;
    rt.begin_cmd(cb, true);
    rt.cmd_dispatch(cb, p_sparse, &pc, sizeof(pc), (T + 3u) / 4u, 1u, nQH);
    rt.cmd_barrier_host_read(cb);
    rt.end_cmd(cb);
    rt.submit_and_wait(cb, fn);

    const auto* od = static_cast<const float*>(bo_d.host_ptr);
    const auto* os = static_cast<const float*>(bo_s.host_ptr);
    bool non_fin = false;
    double dot = 0.0, nd_ = 0.0, ns = 0.0;
    for (size_t i = 0; i < static_cast<size_t>(T) * nQH * HD; ++i) {
        if (!std::isfinite(od[i]) || !std::isfinite(os[i])) non_fin = true;
        dot += static_cast<double>(od[i]) * os[i];
        nd_ += static_cast<double>(od[i]) * od[i];
        ns  += static_cast<double>(os[i]) * os[i];
    }
    const double cos_sim = dot / (std::sqrt(nd_) * std::sqrt(ns));
    std::printf("  [XAttention-Tiled] T=%u HD=%u str=%u k_keep=%u/%u | cos=%.6f nonFin=%d\n",
                T, HD, STRIDE, k_keep, n_blk, cos_sim, non_fin ? 1 : 0);
    check(!non_fin && cos_sim > 0.50, "flash_xattn_tiled.spv MODE=0/1/2 finite & valid on random HD=512 inputs");

    rt.free_command_buffer(cb);
    rt.destroy_fence(fn);
    rt.free_buffer(bq); rt.free_buffer(bk); rt.free_buffer(bv);
    rt.free_buffer(bo_d); rt.free_buffer(bo_s); rt.free_buffer(bsc); rt.free_buffer(bkp);

    // Non-multiple-of-64 T test (P1 OOB guard regression: T=1025, n_blk=17) + chunked tq_off/qb_off test
    {
        constexpr uint32_t Tu = 1025u, nb_u = (Tu + 63u) / 64u;
        const uint32_t kk_u = strix::compute_xattention_k_keep(nb_u, 0.25f);
        std::vector<uint16_t> hq2(Tu * nQH * HD), hk2(Tu * nKVH * HD), hv2(Tu * nKVH * HD);
        for (auto& x : hq2) x = float_to_half_test(nd(rng));
        for (auto& x : hk2) x = float_to_half_test(nd(rng));
        for (auto& x : hv2) x = float_to_half_test(nd(rng));
        auto bq2 = rt.alloc_buffer(hq2.size() * 2, false, false);
        auto bk2 = rt.alloc_buffer(hk2.size() * 2, false, false);
        auto bv2 = rt.alloc_buffer(hv2.size() * 2, false, false);
        auto bo2 = rt.alloc_buffer(static_cast<size_t>(Tu) * nQH * HD * 4, true, false);
        auto bsc2 = rt.alloc_buffer(static_cast<size_t>(nQH) * nb_u * nb_u * 4, true, false);
        auto bkp2 = rt.alloc_buffer(static_cast<size_t>(nQH) * nb_u * kk_u * 4, false, false);
        rt.upload_to_buffer(bq2, hq2.data(), hq2.size() * 2, 0);
        rt.upload_to_buffer(bk2, hk2.data(), hk2.size() * 2, 0);
        rt.upload_to_buffer(bv2, hv2.data(), hv2.size() * 2, 0);
        strix::PcXAttentionTiled pc2{bq2.bda, bk2.bda, bv2.bda, bo2.bda, bsc2.bda, bkp2.bda, Tu, nQH, nKVH, nb_u, kk_u, 1.0f, 0u, 0u};
        VkCommandBuffer cb2 = rt.alloc_command_buffer();
        VkFence fn2 = rt.create_fence(false);
        rt.begin_cmd(cb2, true);
        rt.cmd_dispatch(cb2, p_score, &pc2, sizeof(pc2), (nb_u + 15u) / 16u, nb_u, nQH);
        rt.cmd_barrier_host_read(cb2);
        rt.end_cmd(cb2);
        rt.submit_and_wait(cb2, fn2);
        const auto* sp2 = static_cast<const float*>(bsc2.host_ptr);
        std::vector<uint32_t> kp2(static_cast<size_t>(nQH) * nb_u * kk_u, 0u);
        bool sc_nf = false;
        for (uint32_t qh = 0; qh < nQH; ++qh) {
            for (uint32_t qb = 0; qb < nb_u; ++qb) {
                for (uint32_t kb = 0; kb <= qb; ++kb) {
                    if (!std::isfinite(sp2[(static_cast<size_t>(qh) * nb_u + qb) * nb_u + kb])) sc_nf = true;
                }
                strix::select_xattention_keep_blocks(
                    sp2 + (static_cast<size_t>(qh) * nb_u + qb) * nb_u, qb, kk_u,
                    kp2.data() + (static_cast<size_t>(qh) * nb_u + qb) * kk_u);
            }
        }
        rt.upload_to_buffer(bkp2, kp2.data(), kp2.size() * 4, 0);
        rt.begin_cmd(cb2, true);
        rt.cmd_dispatch(cb2, p_sparse, &pc2, sizeof(pc2), (Tu + 3u) / 4u, 1u, nQH);
        rt.cmd_barrier_host_read(cb2);
        rt.end_cmd(cb2);
        rt.submit_and_wait(cb2, fn2);
        const auto* op2 = static_cast<const float*>(bo2.host_ptr);
        bool out_nf = false;
        for (size_t i = 0; i < static_cast<size_t>(Tu) * nQH * HD; ++i) {
            if (!std::isfinite(op2[i])) out_nf = true;
        }
        std::printf("  [XAttention-Tiled Unaligned] T=%u nb=%u kk=%u | scNonFin=%d outNonFin=%d\n",
                    Tu, nb_u, kk_u, sc_nf ? 1 : 0, out_nf ? 1 : 0);
        check(!sc_nf && !out_nf, "flash_xattn_tiled.spv T=1025 (non-64-aligned) finite with zero OOB");

        // Chunked prefill test (tq_off=512, qb_off=8, chunk=513 -> total T=1025)
        constexpr uint32_t tq_off = 512u, qb_off = 8u, nb_ch = nb_u - qb_off;
        auto bo_ch  = rt.alloc_buffer(static_cast<size_t>(Tu - tq_off) * nQH * HD * 4, true, false);
        auto bsc_ch = rt.alloc_buffer(static_cast<size_t>(nQH) * nb_ch * nb_u * 4, true, false);
        auto bkp_ch = rt.alloc_buffer(static_cast<size_t>(nQH) * nb_ch * kk_u * 4, false, false);
        const uint64_t q_ch_bda = bq2.bda + static_cast<uint64_t>(tq_off) * nQH * HD * 2ULL;
        strix::PcXAttentionTiled pcc{q_ch_bda, bk2.bda, bv2.bda, bo_ch.bda, bsc_ch.bda, bkp_ch.bda,
                                     Tu, nQH, nKVH, nb_u, kk_u, 1.0f, tq_off, qb_off};
        rt.begin_cmd(cb2, true);
        rt.cmd_dispatch(cb2, p_score, &pcc, sizeof(pcc), (nb_u + 15u) / 16u, nb_ch, nQH);
        rt.cmd_barrier_host_read(cb2);
        rt.end_cmd(cb2);
        rt.submit_and_wait(cb2, fn2);
        const auto* spc = static_cast<const float*>(bsc_ch.host_ptr);
        std::vector<uint32_t> kpc(static_cast<size_t>(nQH) * nb_ch * kk_u, 0u);
        for (uint32_t qh = 0; qh < nQH; ++qh) {
            for (uint32_t qbl = 0; qbl < nb_ch; ++qbl) {
                strix::select_xattention_keep_blocks(
                    spc + (static_cast<size_t>(qh) * nb_ch + qbl) * nb_u, qb_off + qbl, kk_u,
                    kpc.data() + (static_cast<size_t>(qh) * nb_ch + qbl) * kk_u);
            }
        }
        rt.upload_to_buffer(bkp_ch, kpc.data(), kpc.size() * 4, 0);
        rt.begin_cmd(cb2, true);
        rt.cmd_dispatch(cb2, p_sparse, &pcc, sizeof(pcc), (Tu - tq_off + 3u) / 4u, 1u, nQH);
        rt.cmd_barrier_host_read(cb2);
        rt.end_cmd(cb2);
        rt.submit_and_wait(cb2, fn2);
        const auto* opc = static_cast<const float*>(bo_ch.host_ptr);
        double max_diff = 0.0;
        const size_t base_off = static_cast<size_t>(tq_off) * nQH * HD;
        for (size_t i = 0; i < static_cast<size_t>(Tu - tq_off) * nQH * HD; ++i) {
            max_diff = std::max(max_diff, std::fabs(static_cast<double>(opc[i]) - static_cast<double>(op2[base_off + i])));
        }
        std::printf("  [XAttention-Tiled Chunked] tq_off=%u qb_off=%u max_abs_diff=%.6g\n", tq_off, qb_off, max_diff);
        check(max_diff < 1e-5, "flash_xattn_tiled.spv chunked tq_off/qb_off matches full-seq exact");

        rt.free_command_buffer(cb2);
        rt.destroy_fence(fn2);
        rt.free_buffer(bq2); rt.free_buffer(bk2); rt.free_buffer(bv2);
        rt.free_buffer(bo2); rt.free_buffer(bsc2); rt.free_buffer(bkp2);
        rt.free_buffer(bo_ch); rt.free_buffer(bsc_ch); rt.free_buffer(bkp_ch);
    }
    rt.destroy_pipeline(p_dense); rt.destroy_pipeline(p_score); rt.destroy_pipeline(p_sparse);
}

void test_xattn_ongpu_wmma_vk(strix::VkRuntime& rt, const std::string& sdir) {
    if (!rt.caps().has_coop_matrix_f16) {
        std::printf("  [XAttention-OnGPU-WMMA] SKIP (no KHR_coopmat f16)\n");
        return;
    }
    struct PcGemma4AttnLean {
        uint64_t q_addr, k_cache_addr, v_cache_addr, k_verify_addr, v_verify_addr, out_addr;
        uint64_t partial_ml_addr, tree_mask_addr, node_pos_addr;
        uint32_t n_heads, n_kv_heads, head_dim, base_pos, batch, sliding_window, flags, n_splits;
        float attn_scale, softcap;
        uint32_t verify_node_idx, _pad;
    };
    static_assert(sizeof(PcGemma4AttnLean) == 120, "PcGemma4AttnLean ABI mismatch");

    std::string err;
    auto p_cast  = rt.create_pipeline_from_file(sdir + "/xattn_prep.spv", sizeof(strix::PcXAttnPrep), 32, {{0, 0u}}, &err);
    auto p_topk  = rt.create_pipeline_from_file(sdir + "/xattn_prep.spv", sizeof(strix::PcXAttnPrep), 32, {{0, 1u}}, &err);
    auto p_score = rt.create_pipeline_from_file(sdir + "/flash_xattn_tiled.spv", sizeof(strix::PcXAttentionTiled), 32, {{0, 1u}, {1, 512u}, {2, 16u}}, &err);
    auto p_xwmma = rt.create_pipeline_from_file(sdir + "/gemma4_attn_xattn_wmma.spv", sizeof(strix::PcGemma4AttnXAttnWmma), 32, {{0, 0u}}, &err);
    auto p_dwmma = rt.create_pipeline_from_file(sdir + "/gemma4_attn_flash_wmma.spv", sizeof(PcGemma4AttnLean), 32, {{0, 1u}, {1, 0u}}, &err);
    if (!p_cast.valid() || !p_topk.valid() || !p_score.valid() || !p_xwmma.valid() || !p_dwmma.valid()) {
        std::fprintf(stderr, "FAIL: XAttention OnGPU-WMMA pipeline load failed: %s\n", err.c_str());
        ++g_failures;
        return;
    }

    constexpr uint32_t nQH = 4u, nKVH = 2u, HD = 512u;
    constexpr uint32_t base_pos = 512u, batch = 513u, T = base_pos + batch;
    constexpr uint32_t n_blk = (T + 63u) / 64u, qb_off = base_pos / 64u, n_blk_chunk = n_blk - qb_off;
    constexpr uint32_t k_keep_full = n_blk;

    std::mt19937 rng(2026);
    std::normal_distribution<float> nd(0.0f, 0.15f);
    std::vector<float> h_qf(static_cast<size_t>(batch) * nQH * HD);
    std::vector<uint16_t> h_k16(static_cast<size_t>(T) * nKVH * HD), h_v16(static_cast<size_t>(T) * nKVH * HD);
    for (float& x : h_qf) x = nd(rng);
    for (auto& x : h_k16) x = float_to_half_test(nd(rng));
    for (auto& x : h_v16) x = float_to_half_test(nd(rng));

    auto b_qf  = rt.alloc_buffer(h_qf.size() * 4, false, false);
    auto b_qh  = rt.alloc_buffer(h_qf.size() * 2, true, false);
    auto b_k   = rt.alloc_buffer(h_k16.size() * 2, false, false);
    auto b_v   = rt.alloc_buffer(h_v16.size() * 2, false, false);
    auto b_od  = rt.alloc_buffer(h_qf.size() * 4, true, false);
    auto b_ox  = rt.alloc_buffer(h_qf.size() * 4, true, false);
    auto b_sc  = rt.alloc_buffer(static_cast<size_t>(nQH) * n_blk_chunk * n_blk * 4, true, false);
    auto b_kp  = rt.alloc_buffer(static_cast<size_t>(nQH) * n_blk_chunk * k_keep_full * 4, true, false);
    rt.upload_to_buffer(b_qf, h_qf.data(), h_qf.size() * 4, 0);
    rt.upload_to_buffer(b_k, h_k16.data(), h_k16.size() * 2, 0);
    rt.upload_to_buffer(b_v, h_v16.data(), h_v16.size() * 2, 0);

    VkCommandBuffer cb = rt.alloc_command_buffer();
    VkFence fn = rt.create_fence(false);

    // 1. Cast + Score + On-GPU Top-K (k_keep = 5 for strict tie-break parity check vs CPU)
    const uint32_t k_test = 5u;
    const uint32_t q_elems = batch * nQH * HD;
    strix::PcXAttnPrep pc_cast{b_qf.bda, b_qh.bda, q_elems, 0u, 0u, 0u, 0u, 0u};
    strix::PcXAttentionTiled pc_sc{b_qh.bda, b_k.bda, b_v.bda, b_ox.bda, b_sc.bda, b_kp.bda,
                                   T, nQH, nKVH, n_blk, k_test, 1.0f, base_pos, qb_off};
    strix::PcXAttnPrep pc_tk{b_sc.bda, b_kp.bda, n_blk, n_blk_chunk, qb_off, k_test, 0u, 0u};
    rt.begin_cmd(cb, true);
    rt.cmd_dispatch(cb, p_cast, &pc_cast, sizeof(pc_cast), (q_elems + 511u) / 512u, 1u, 1u);
    rt.cmd_barrier_compute(cb);
    rt.cmd_dispatch(cb, p_score, &pc_sc, sizeof(pc_sc), (n_blk + 15u) / 16u, n_blk_chunk, nQH);
    rt.cmd_barrier_compute(cb);
    rt.cmd_dispatch(cb, p_topk, &pc_tk, sizeof(pc_tk), n_blk_chunk, nQH, 1u);
    rt.cmd_barrier_host_read(cb);
    rt.end_cmd(cb);
    rt.submit_and_wait(cb, fn);

    const auto* sc_ptr = static_cast<const float*>(b_sc.host_ptr);
    const auto* kp_gpu = static_cast<const uint32_t*>(b_kp.host_ptr);
    uint32_t topk_mism = 0u;
    std::vector<uint32_t> kp_cpu(k_test);
    for (uint32_t qh = 0; qh < nQH; ++qh) {
        for (uint32_t qbl = 0; qbl < n_blk_chunk; ++qbl) {
            strix::select_xattention_keep_blocks(
                sc_ptr + (static_cast<size_t>(qh) * n_blk_chunk + qbl) * n_blk,
                qb_off + qbl, k_test, kp_cpu.data());
            for (uint32_t i = 0; i < k_test; ++i) {
                const uint32_t g = kp_gpu[(static_cast<size_t>(qh) * n_blk_chunk + qbl) * k_test + i];
                if (g != kp_cpu[i]) ++topk_mism;
            }
        }
    }
    std::printf("  [XAttention-OnGPU TopK] qh=%u nb_ch=%u nb=%u k=%u | mismatches=%u\n",
                nQH, n_blk_chunk, n_blk, k_test, topk_mism);
    check(topk_mism == 0u, "xattn_prep.spv MODE=1 on-GPU Top-K matches CPU exact");

    // 2. Full-keep WMMA parity: gemma4_attn_xattn_wmma.spv (k_keep == n_blk) vs gemma4_attn_flash_wmma.spv
    strix::PcXAttnPrep pc_tk_full{b_sc.bda, b_kp.bda, n_blk, n_blk_chunk, qb_off, k_keep_full, 0u, 0u};
    PcGemma4AttnLean pc_dw{b_qf.bda, b_k.bda, b_v.bda, 0ul, 0ul, b_od.bda, 0ul, 0ul, 0ul,
                           nQH, nKVH, HD, base_pos, batch, 0u, 0u, 1u, 1.0f, 0.0f, 0u, 0u};
    strix::PcGemma4AttnXAttnWmma pc_xw{b_qf.bda, b_k.bda, b_v.bda, b_ox.bda, b_kp.bda,
                                       nQH, nKVH, base_pos, batch, n_blk, qb_off, k_keep_full, 1.0f, 0.0f, 0u};
    rt.begin_cmd(cb, true);
    rt.cmd_dispatch(cb, p_topk, &pc_tk_full, sizeof(pc_tk_full), n_blk_chunk, nQH, 1u);
    rt.cmd_barrier_compute(cb);
    rt.cmd_dispatch(cb, p_dwmma, &pc_dw, sizeof(pc_dw), (batch + 31u) / 32u, nQH, 1u);
    rt.cmd_dispatch(cb, p_xwmma, &pc_xw, sizeof(pc_xw), (batch + 31u) / 32u, nQH, 1u);
    rt.cmd_barrier_host_read(cb);
    rt.end_cmd(cb);
    rt.submit_and_wait(cb, fn);

    const auto* od = static_cast<const float*>(b_od.host_ptr);
    const auto* ox = static_cast<const float*>(b_ox.host_ptr);
    double dot = 0.0, nd_ = 0.0, nx = 0.0, max_diff = 0.0;
    bool nf = false;
    for (size_t i = 0; i < h_qf.size(); ++i) {
        if (!std::isfinite(ox[i])) nf = true;
        dot += static_cast<double>(od[i]) * ox[i];
        nd_ += static_cast<double>(od[i]) * od[i];
        nx  += static_cast<double>(ox[i]) * ox[i];
        max_diff = std::max(max_diff, std::fabs(static_cast<double>(od[i]) - ox[i]));
    }
    const double cos_sim = dot / (std::sqrt(nd_) * std::sqrt(nx));
    std::printf("  [XAttention-WMMA FullKeep] base=%u batch=%u T=%u HD=%u | cos=%.6f maxDiff=%.6g nonFin=%d\n",
                base_pos, batch, T, HD, cos_sim, max_diff, nf ? 1 : 0);
    check(!nf && cos_sim >= 0.99999 && max_diff < 1e-4,
          "gemma4_attn_xattn_wmma.spv matches gemma4_attn_flash_wmma.spv exact (k_keep==n_blk)");

    rt.free_command_buffer(cb);
    rt.destroy_fence(fn);
    rt.free_buffer(b_qf); rt.free_buffer(b_qh); rt.free_buffer(b_k); rt.free_buffer(b_v);
    rt.free_buffer(b_od); rt.free_buffer(b_ox); rt.free_buffer(b_sc); rt.free_buffer(b_kp);

    // 3. Gemma 4 26B global-layer single-chunk microbenchmark (T=24576, chunk=512, nQH=16, nKVH=8, HD=512, keep=0.25)
    {
        constexpr uint32_t bQH = 16u, bKVH = 8u, bB = 512u, bBase = 24064u, bT = bBase + bB;
        constexpr uint32_t bNB = bT / 64u, bQbOff = bBase / 64u, bCh = bNB - bQbOff;
        const uint32_t bKeep = strix::compute_xattention_k_keep(bNB, 0.25f);
        auto bqf = rt.alloc_buffer(static_cast<size_t>(bB) * bQH * HD * 4, false, false);
        auto bqh = rt.alloc_buffer(static_cast<size_t>(bB) * bQH * HD * 2, false, false);
        auto bk  = rt.alloc_buffer(static_cast<size_t>(bT) * bKVH * HD * 2, false, false);
        auto bv  = rt.alloc_buffer(static_cast<size_t>(bT) * bKVH * HD * 2, false, false);
        auto bo  = rt.alloc_buffer(static_cast<size_t>(bB) * bQH * HD * 4, false, false);
        auto bsc = rt.alloc_buffer(static_cast<size_t>(bQH) * bCh * bNB * 4, false, false);
        auto bkp = rt.alloc_buffer(static_cast<size_t>(bQH) * bCh * bNB * 4, false, false);
        rt.zero_buffer(bqf); rt.zero_buffer(bk); rt.zero_buffer(bv);
        VkCommandBuffer bcb = rt.alloc_command_buffer();
        VkFence bfn = rt.create_fence(false);
        const uint32_t qe = bB * bQH * HD;
        PcGemma4AttnLean pcd{bqf.bda, bk.bda, bv.bda, 0ul, 0ul, bo.bda, 0ul, 0ul, 0ul,
                             bQH, bKVH, HD, bBase, bB, 0u, 0u, 1u, 1.0f, 0.0f, 0u, 0u};
        strix::PcXAttnPrep pcc{bqf.bda, bqh.bda, qe, 0u, 0u, 0u, 0u, 0u};
        strix::PcXAttentionTiled pcs{bqh.bda, bk.bda, bv.bda, bo.bda, bsc.bda, bkp.bda,
                                     bT, bQH, bKVH, bNB, bKeep, 1.0f, bBase, bQbOff};
        strix::PcXAttnPrep pct{bsc.bda, bkp.bda, bNB, bCh, bQbOff, bKeep, 0u, 0u};
        strix::PcGemma4AttnXAttnWmma pcx{bqf.bda, bk.bda, bv.bda, bo.bda, bkp.bda,
                                         bQH, bKVH, bBase, bB, bNB, bQbOff, bKeep, 1.0f, 0.0f, 0u};

        auto run_dense = [&]() {
            rt.begin_cmd(bcb, true);
            rt.cmd_dispatch(bcb, p_dwmma, &pcd, sizeof(pcd), (bB + 31u) / 32u, bQH, 1u);
            rt.end_cmd(bcb);
            return rt.submit_and_wait(bcb, bfn);
        };
        auto run_xattn = [&]() {
            rt.begin_cmd(bcb, true);
            rt.cmd_dispatch(bcb, p_cast, &pcc, sizeof(pcc), (qe + 511u) / 512u, 1u, 1u);
            rt.cmd_barrier_compute(bcb);
            rt.cmd_dispatch(bcb, p_score, &pcs, sizeof(pcs), (bNB + 15u) / 16u, bCh, bQH);
            rt.cmd_barrier_compute(bcb);
            rt.cmd_dispatch(bcb, p_topk, &pct, sizeof(pct), bCh, bQH, 1u);
            rt.cmd_barrier_compute(bcb);
            rt.cmd_dispatch(bcb, p_xwmma, &pcx, sizeof(pcx), (bB + 31u) / 32u, bQH, 1u);
            rt.end_cmd(bcb);
            return rt.submit_and_wait(bcb, bfn);
        };
        run_dense(); run_xattn();
        double td = 0.0, tx = 0.0;
        for (int it = 0; it < 5; ++it) td += run_dense();
        for (int it = 0; it < 5; ++it) tx += run_xattn();
        td /= 5.0; tx /= 5.0;
        std::printf("  [XAttention-WMMA Bench L05 T=24576 chunk=512 keep=%u/%u] DenseWMMA=%.2f ms OnGPU-XAttn=%.2f ms (%.2fx)\n",
                    bKeep, bNB, td, tx, td / tx);
        rt.free_command_buffer(bcb); rt.destroy_fence(bfn);
        rt.free_buffer(bqf); rt.free_buffer(bqh); rt.free_buffer(bk); rt.free_buffer(bv);
        rt.free_buffer(bo); rt.free_buffer(bsc); rt.free_buffer(bkp);
    }

    rt.destroy_pipeline(p_cast); rt.destroy_pipeline(p_topk);
    rt.destroy_pipeline(p_score); rt.destroy_pipeline(p_xwmma); rt.destroy_pipeline(p_dwmma);
}

void test_gemma4_htq2_grp_dp4a_vk(strix::VkRuntime& rt, const std::string& sdir) {
    if (!rt.caps().has_dp4a) {
        std::printf("  [Gemma4-HTQ2-Grp-DP4A] SKIP (no integer dot product)\n");
        return;
    }
    struct PcGemma4Htq2Grp {
        uint64_t w_experts_addr, x_addr, y_addr, ids_addr, wts_addr, down_scale_addr;
        uint64_t exp_counts_addr, exp_slots_addr, exp_stride, active_meta_addr;
        uint32_t K, N, batch, top_k, n_experts, max_per_exp, mode, spec_budget;
    };
    static_assert(sizeof(PcGemma4Htq2Grp) == 112, "PcGemma4Htq2Grp must match 112-byte GLSL PC");

    std::string err;
    auto p_fp = rt.create_pipeline_from_file(sdir + "/gemma4_moe_htq2_grp.spv", sizeof(PcGemma4Htq2Grp), 32, {{0, 0u}}, &err);
    auto p_dp = rt.create_pipeline_from_file(sdir + "/gemma4_moe_htq2_grp.spv", sizeof(PcGemma4Htq2Grp), 32, {{0, 1u}}, &err);
    if (!p_fp.valid() || !p_dp.valid()) {
        std::fprintf(stderr, "FAIL: gemma4_moe_htq2_grp pipeline load failed: %s\n", err.c_str());
        ++g_failures;
        return;
    }

    auto run_case = [&](uint32_t K, uint32_t N, uint32_t B, const char* tag) {
        constexpr uint32_t topk = 2u, n_exp = 2u, max_pe = 4u;
        const uint32_t total_slots = B * topk;
        const size_t gate_bytes = static_cast<size_t>(N) * (K / 4u + (K / 64u) * 2u);
        const size_t exp_stride = 3u * gate_bytes;
        std::mt19937 rng(777 + K + B);
        std::uniform_int_distribution<uint32_t> bd(0, 255);
        std::normal_distribution<float> nd(0.0f, 0.35f);
        std::vector<uint8_t> h_exp(n_exp * exp_stride, 0);
        for (uint32_t e = 0; e < n_exp; ++e) {
            uint8_t* ep = h_exp.data() + e * exp_stride;
            for (int m = 0; m < 3; ++m) {
                const uint32_t mK = (m < 2) ? K : N;
                const uint32_t mN = (m < 2) ? N : K;
                uint8_t* mp = ep + m * gate_bytes;
                const size_t q2b = static_cast<size_t>(mN) * (mK / 4u);
                for (size_t i = 0; i < q2b; ++i) mp[i] = static_cast<uint8_t>(bd(rng));
                for (size_t i = 0; i < static_cast<size_t>(mN) * (mK / 64u); ++i) {
                    const uint16_t h16 = float_to_half_test(0.02f + 0.01f * std::fabs(nd(rng)));
                    std::memcpy(mp + q2b + i * 2, &h16, 2);
                }
            }
        }
        std::vector<float> h_x(B * K);
        for (float& v : h_x) v = nd(rng);
        std::vector<uint32_t> h_ids(total_slots);
        std::vector<float> h_wts(total_slots, 0.5f);
        for (uint32_t b = 0; b < B; ++b) {
            h_ids[b * topk + 0] = 0u;
            h_ids[b * topk + 1] = 1u;
        }
        std::vector<uint32_t> h_cnt(n_exp, B);
        std::vector<uint32_t> h_slots(n_exp * max_pe, 0u);
        for (uint32_t b = 0; b < B; ++b) {
            h_slots[0 * max_pe + b] = b * topk + 0u;
            h_slots[1 * max_pe + b] = b * topk + 1u;
        }

        auto b_exp = rt.alloc_buffer(h_exp.size(), false, false);
        auto b_x   = rt.alloc_buffer(h_x.size() * 4, false, false);
        auto b_xr  = rt.alloc_buffer(h_x.size() * 4, false, false);
        auto b_xq  = rt.alloc_buffer(std::max(h_x.size(), static_cast<size_t>(total_slots) * N), false, false);
        auto b_xds = rt.alloc_buffer(std::max(h_x.size(), static_cast<size_t>(total_slots) * N) / 32u * 8u, false, false);
        auto b_mid = rt.alloc_buffer(static_cast<size_t>(total_slots) * N * 4, false, false);
        auto b_mr  = rt.alloc_buffer(static_cast<size_t>(total_slots) * N * 4, false, false);
        auto b_ofp = rt.alloc_buffer(static_cast<size_t>(total_slots) * K * 4, true, false);
        auto b_odp = rt.alloc_buffer(static_cast<size_t>(total_slots) * K * 4, true, false);
        auto b_cnt = rt.alloc_buffer(n_exp * 4, false, false);
        auto b_slt = rt.alloc_buffer(n_exp * max_pe * 4, false, false);
        auto b_wts = rt.alloc_buffer(total_slots * 4, false, false);
        rt.upload_to_buffer(b_exp, h_exp.data(), h_exp.size(), 0);
        rt.upload_to_buffer(b_x, h_x.data(), h_x.size() * 4, 0);
        rt.upload_to_buffer(b_cnt, h_cnt.data(), n_exp * 4, 0);
        rt.upload_to_buffer(b_slt, h_slots.data(), h_slots.size() * 4, 0);
        rt.upload_to_buffer(b_wts, h_wts.data(), total_slots * 4, 0);

        VkCommandBuffer cb = rt.alloc_command_buffer();
        VkFence fn = rt.create_fence(false);

        auto dispatch_seq = [&](const strix::VkComputePipeline& p, const strix::VkBufferRef& bout, bool is_dp4a) {
            rt.begin_cmd(cb, true);
            PcGemma4Htq2Grp pw{b_exp.bda, b_x.bda, is_dp4a ? b_xq.bda : b_xr.bda, is_dp4a ? b_xds.bda : 0ul,
                               b_wts.bda, 0ul, b_cnt.bda, b_slt.bda, exp_stride, 0ul,
                               (B * K) / 64u, 0u, B, topk, n_exp, max_pe, 3u, 0u};
            rt.cmd_dispatch(cb, p, &pw, sizeof(pw), (pw.K + 3u) / 4u, 1u, 1u);
            rt.cmd_barrier_compute(cb);
            PcGemma4Htq2Grp p1{b_exp.bda, is_dp4a ? b_xq.bda : b_xr.bda, b_mid.bda, is_dp4a ? b_xds.bda : 0ul,
                               b_wts.bda, 0ul, b_cnt.bda, b_slt.bda, exp_stride, 0ul,
                               K, N, B, topk, n_exp, max_pe, 1u, 0u};
            rt.cmd_dispatch(cb, p, &p1, sizeof(p1), (N + 3u) / 4u, n_exp, 1u);
            rt.cmd_barrier_compute(cb);
            PcGemma4Htq2Grp pwm{b_exp.bda, b_mid.bda, is_dp4a ? b_xq.bda : b_mr.bda, is_dp4a ? b_xds.bda : 0ul,
                                b_wts.bda, 0ul, b_cnt.bda, b_slt.bda, exp_stride, 0ul,
                                (total_slots * N) / 64u, 0u, B, topk, n_exp, max_pe, 3u, 0u};
            rt.cmd_dispatch(cb, p, &pwm, sizeof(pwm), (pwm.K + 3u) / 4u, 1u, 1u);
            rt.cmd_barrier_compute(cb);
            PcGemma4Htq2Grp p2{b_exp.bda, is_dp4a ? b_xq.bda : b_mr.bda, bout.bda, is_dp4a ? b_xds.bda : 0ul,
                               b_wts.bda, 0ul, b_cnt.bda, b_slt.bda, exp_stride, 0ul,
                               N, K, B, topk, n_exp, max_pe, 2u, 0u};
            rt.cmd_dispatch(cb, p, &p2, sizeof(p2), (K + 3u) / 4u, n_exp, 1u);
            rt.cmd_barrier_host_read(cb);
            rt.end_cmd(cb);
            rt.submit_and_wait(cb, fn);
        };

        dispatch_seq(p_fp, b_ofp, false);
        dispatch_seq(p_dp, b_odp, true);

        const auto* ofp = static_cast<const float*>(b_ofp.host_ptr);
        const auto* odp = static_cast<const float*>(b_odp.host_ptr);
        double dot = 0.0, nf = 0.0, nd_ = 0.0;
        bool non_fin = false;
        for (size_t i = 0; i < static_cast<size_t>(total_slots) * K; ++i) {
            if (!std::isfinite(odp[i])) non_fin = true;
            dot += static_cast<double>(ofp[i]) * odp[i];
            nf  += static_cast<double>(ofp[i]) * ofp[i];
            nd_ += static_cast<double>(odp[i]) * odp[i];
        }
        const double cos_sim = dot / (std::sqrt(nf) * std::sqrt(nd_));
        std::printf("  [Gemma4-HTQ2-Grp-DP4A %s] K=%u N=%u B=%u | cos=%.6f nonFin=%d\n", tag, K, N, B, cos_sim, non_fin ? 1 : 0);
        check(!non_fin && cos_sim >= 0.9995, "gemma4_moe_htq2_grp.spv DP4A uvec4 matches FP32 (cos >= 0.9995)");

        rt.free_command_buffer(cb);
        rt.destroy_fence(fn);
        rt.free_buffer(b_exp); rt.free_buffer(b_x); rt.free_buffer(b_xr);
        rt.free_buffer(b_xq); rt.free_buffer(b_xds); rt.free_buffer(b_mid);
        rt.free_buffer(b_mr); rt.free_buffer(b_ofp); rt.free_buffer(b_odp);
        rt.free_buffer(b_cnt); rt.free_buffer(b_slt); rt.free_buffer(b_wts);
    };

    run_case(2816u, 704u, 1u, "smallN-B1");   // n_uvec2 < 32 in mode 2, cnt=1
    run_case(2816u, 704u, 3u, "smallN-B3");   // n_uvec2 < 32 in mode 2, cnt=3
    run_case(2048u, 1024u, 1u, "uvec4-B1");   // n_uvec2 >= 32 in mode 2 (uvec4!), cnt=1
    run_case(2048u, 1024u, 3u, "uvec4-B3");   // n_uvec2 >= 32 in mode 2 (uvec4!), cnt=3
    rt.destroy_pipeline(p_fp);
    rt.destroy_pipeline(p_dp);
}
#endif

} // namespace

int main() {
    test_cpu_invariants();
#if STRIX_HAS_VULKAN
    strix::VkRuntime rt;
    std::string err;
    if (rt.init(0, &err)) {
        const std::string sdir = STRIX_DEFAULT_SHADER_DIR;
        test_exact_bithead_dp4a_vk(rt, sdir);
        test_htq2_dp4a_vk(rt, sdir);
        test_gemma4_htq2_grp_dp4a_vk(rt, sdir);
        test_xattention_tiled_vk(rt, sdir);
        test_xattn_ongpu_wmma_vk(rt, sdir);
        rt.destroy();
    } else {
        std::printf("SKIP: Vulkan tests (%s)\n", err.c_str());
    }
#endif
    if (g_failures > 0) {
        std::fprintf(stderr, "TOTAL FAILURES: %d\n", g_failures);
        return 1;
    }
    std::printf("ALL WAVE-2 UPGRADE TESTS PASSED (0 failures)\n");
    return 0;
}
