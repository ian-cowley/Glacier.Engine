#include "strix/expert_memory_manager.h"
#include "strix/htq2_format.h"
#include "strix/qwen4_model.h"
#include "strix/vk_runtime.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

namespace {

int g_failures = 0;

#define CHECK(cond, msg)                                                        \
    do {                                                                        \
        if (!(cond)) {                                                          \
            std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, msg); \
            ++g_failures;                                                       \
        }                                                                       \
    } while (0)

std::vector<float> make_orthogonal_matrix(uint32_t n, float seed_angle) {
    std::vector<float> p(static_cast<size_t>(n) * n, 0.0f);
    for (uint32_t i = 0; i < n; ++i) p[static_cast<size_t>(i) * n + i] = 1.0f;
    for (uint32_t sweep = 0; sweep < 3u; ++sweep) {
        for (uint32_t i = 0; i + 1u < n; ++i) {
            const uint32_t j = (i + 1u + sweep) % n;
            if (i == j) continue;
            const float theta = seed_angle + 0.173f * static_cast<float>(i + 1u) + 0.311f * static_cast<float>(sweep + 1u);
            const float c = std::cos(theta);
            const float s = std::sin(theta);
            for (uint32_t col = 0; col < n; ++col) {
                const float ai = p[static_cast<size_t>(i) * n + col];
                const float aj = p[static_cast<size_t>(j) * n + col];
                p[static_cast<size_t>(i) * n + col] = c * ai - s * aj;
                p[static_cast<size_t>(j) * n + col] = s * ai + c * aj;
            }
        }
    }
    return p;
}

void encode_synthetic_strixe2_expert(uint32_t dim, uint32_t inter_dim, uint32_t seed, std::vector<uint8_t>& out_blob) {
    const size_t stride = strix::htq2_soa_expert_stride_bytes(dim, inter_dim);
    out_blob.assign(stride, 0u);
    const size_t gate_q2 = strix::htq2_soa_q2_bytes(inter_dim, dim);
    const size_t gate_sc = strix::htq2_soa_scale_bytes(inter_dim, dim);
    const size_t gate_mat = gate_q2 + gate_sc;
    const size_t down_off = 2u * gate_mat;
    const size_t down_q2 = strix::htq2_soa_q2_bytes(dim, inter_dim);

    std::vector<float> row_d(dim), row_f(inter_dim);
    auto fill_mat = [&](uint8_t* q2_base, uint16_t* sc_base, uint32_t rows, uint32_t cols, uint32_t tag) {
        std::vector<float>& buf = (cols == dim) ? row_d : row_f;
        for (uint32_t r = 0; r < rows; ++r) {
            for (uint32_t c = 0; c < cols; ++c) {
                const float v = std::sin(static_cast<float>((seed + 1u) * 997u + tag * 313u + r * 37u + c * 13u) * 0.017f) * 0.25f;
                buf[c] = v;
            }
            strix::encode_htq2_soa_row(buf.data(), cols,
                                       q2_base + static_cast<size_t>(r) * (cols / 4u),
                                       sc_base + static_cast<size_t>(r) * (cols / 64u));
        }
    };

    fill_mat(out_blob.data(),
             reinterpret_cast<uint16_t*>(out_blob.data() + gate_q2), inter_dim, dim, 1u);
    fill_mat(out_blob.data() + gate_mat,
             reinterpret_cast<uint16_t*>(out_blob.data() + gate_mat + gate_q2), inter_dim, dim, 2u);
    fill_mat(out_blob.data() + down_off,
             reinterpret_cast<uint16_t*>(out_blob.data() + down_off + down_q2), dim, inter_dim, 3u);
}

void check_parity(const char* label, const float* got, const float* ref, size_t n, float max_tol = 1e-3f) {
    float max_abs = 0.0f;
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const float err = std::fabs(got[i] - ref[i]);
        if (err > max_abs) max_abs = err;
        dot += static_cast<double>(got[i]) * static_cast<double>(ref[i]);
        na  += static_cast<double>(got[i]) * static_cast<double>(got[i]);
        nb  += static_cast<double>(ref[i]) * static_cast<double>(ref[i]);
    }
    const double cos_sim = (na > 0.0 && nb > 0.0) ? (dot / (std::sqrt(na) * std::sqrt(nb))) : 0.0;
    std::printf("[PARITY] %s: maxAbsErr=%.3e | cosSim=%.8f\n", label, max_abs, cos_sim);
    CHECK(max_abs < max_tol && cos_sim >= 0.99999, label);
}

void run_vulkan_htq2_slab_parity_suite() {
    strix::VkRuntime rt;
    std::string err;
    if (!rt.init(0, &err)) {
        std::printf("[SKIP] No Vulkan GPU ICD available for test_flatquant_htq2_vk (%s)\n", err.c_str());
        return;
    }

    strix::VkKernelDispatch vk;
    if (!vk.init(&rt, STRIX_DEFAULT_SHADER_DIR, &err)) {
        std::fprintf(stderr, "[FAIL] VkKernelDispatch::init failed: %s\n", err.c_str());
        ++g_failures;
        rt.destroy();
        return;
    }

    VkCommandBuffer cb = rt.alloc_command_buffer();

    // ------------------------------------------------------------------------
    // Test 1 & 2: Synthetic Mixed-Bit Tier-0 STRIXE2 Slab Dispatch via VkKernelDispatch
    //   - D=2048 (32x64 Kronecker), F=512, top_k=8, B=4 (mixed partial hits + pre-populated proj_out)
    //   - Verifies BOTH flatquant_absorbed=true AND flatquant_absorbed=false (non-absorbed gate!)
    // ------------------------------------------------------------------------
    {
        constexpr uint32_t D = 2048u, F = 512u, M = 32u, N = 64u, TOPK = 8u, B = 4u;
        const size_t exp_stride = strix::htq2_soa_expert_stride_bytes(D, F);
        const size_t slot_bytes = (exp_stride + 255u) & ~size_t(255u);

        std::vector<uint8_t> exp0, exp1, exp2;
        encode_synthetic_strixe2_expert(D, F, 0u, exp0);
        encode_synthetic_strixe2_expert(D, F, 1u, exp1);
        encode_synthetic_strixe2_expert(D, F, 2u, exp2);
        const auto pl = make_orthogonal_matrix(M, 0.37f);
        const auto pr = make_orthogonal_matrix(N, 0.89f);

        strix::VkMegaArena arena;
        arena.init(&rt, 32ULL * 1024ULL * 1024ULL, /*host_cached=*/false, /*device_only=*/false);
        auto b_slab0 = arena.alloc_host_zeroed(slot_bytes);
        auto b_slab1 = arena.alloc_host_zeroed(slot_bytes);
        auto b_slab2 = arena.alloc_host_zeroed(slot_bytes);
        auto b_pl    = arena.alloc_host_zeroed(M * M * sizeof(float));
        auto b_pr    = arena.alloc_host_zeroed(N * N * sizeof(float));

        strix::Qwen4Config cfg{};
        cfg.d_model = static_cast<int32_t>(D);
        cfg.moe_ffn = static_cast<int32_t>(F);
        cfg.top_k   = static_cast<int32_t>(TOPK);

        strix::Qwen4Scratch sc{};
        sc.mixed        = arena.alloc_host_zeroed(B * D * sizeof(float));
        sc.proj_out     = arena.alloc_host_zeroed(B * D * sizeof(float));
        sc.htq2_x_rot   = arena.alloc_host_zeroed(B * D * sizeof(float));
        sc.htq2_mid     = arena.alloc_host_zeroed(B * TOPK * F * sizeof(float));
        sc.htq2_partial = arena.alloc_host_zeroed(B * TOPK * D * sizeof(float));
        sc.htq2_groups  = arena.alloc_host_zeroed(B * TOPK * sizeof(strix::StrixExpertGroup));
        CHECK(b_slab0.valid() && b_slab1.valid() && b_slab2.valid() &&
              sc.mixed.valid() && sc.proj_out.valid() && sc.htq2_groups.valid(),
              "allocate synthetic HTQ2 GPU slab buffers");

        std::memcpy(b_slab0.host_ptr, exp0.data(), exp0.size());
        std::memcpy(b_slab1.host_ptr, exp1.data(), exp1.size());
        std::memcpy(b_slab2.host_ptr, exp2.data(), exp2.size());
        std::memcpy(b_pl.host_ptr, pl.data(), pl.size() * sizeof(float));
        std::memcpy(b_pr.host_ptr, pr.data(), pr.size() * sizeof(float));

        std::vector<float> x_in(B * D), base_proj(B * D);
        for (uint32_t i = 0; i < B * D; ++i) {
            x_in[i] = std::sin(static_cast<float>(i) * 0.041f + 0.13f) * 0.6f;
            base_proj[i] = std::cos(static_cast<float>(i) * 0.029f - 0.5f) * 0.35f;
        }
        // Inject heavy outlier activations to prove FlatQuant rotation is genuinely exercised
        x_in[19] = 17.5f;
        x_in[D + 777] = -21.25f;
        std::memcpy(sc.mixed.host_ptr, x_in.data(), B * D * sizeof(float));

        // Mixed partial routing: ONLY 3 of 8 top_k slots per token are HTQ2 cold slabs (other 5 are native GGUF!)
        //   tok 0 -> (k=1: e0 w=0.30), (k=5: e1 w=0.22)
        //   tok 1 -> (k=0: e0 w=0.41), (k=3: e2 w=0.19)
        //   tok 2 -> (k=2: e1 w=0.28), (k=7: e2 w=0.33)
        //   tok 3 -> (k=4: e0 w=0.35)
        struct HitSpec { uint32_t b, k, eid; float w; uint64_t bda; const std::vector<uint8_t>* blob; };
        const std::vector<HitSpec> hits = {
            {0, 1, 0, 0.30f, b_slab0.bda, &exp0},
            {0, 5, 1, 0.22f, b_slab1.bda, &exp1},
            {1, 0, 0, 0.41f, b_slab0.bda, &exp0},
            {1, 3, 2, 0.19f, b_slab2.bda, &exp2},
            {2, 2, 1, 0.28f, b_slab1.bda, &exp1},
            {2, 7, 2, 0.33f, b_slab2.bda, &exp2},
            {3, 4, 0, 0.35f, b_slab0.bda, &exp0},
        };

        auto* grps = static_cast<strix::StrixExpertGroup*>(sc.htq2_groups.host_ptr);
        uint32_t ng = 0u;
        for (const auto& h : hits) {
            uint32_t gf = ng;
            for (uint32_t g = 0; g < ng; ++g) {
                if (grps[g].expert_id == h.eid && grps[g].count < 5u) { gf = g; break; }
            }
            if (gf == ng) {
                std::memset(&grps[ng], 0, sizeof(strix::StrixExpertGroup));
                grps[ng].expert_id = h.eid;
                grps[ng]._pad0 = static_cast<uint32_t>(h.bda & 0xFFFFFFFFull);
                grps[ng]._pad1 = static_cast<uint32_t>(h.bda >> 32);
                ++ng;
            }
            const uint32_t slot = grps[gf].count++;
            grps[gf].pair_idx[slot] = h.b * TOPK + h.k;
            grps[gf].tok_idx[slot]  = h.b;
            grps[gf].weight[slot]   = h.w;
        }

        // Fill htq2_partial with sentinel garbage before dispatch to verify partial zeroing works!
        std::fill_n(static_cast<float*>(sc.htq2_partial.host_ptr), B * TOPK * D, 12345.0f);

        auto run_case = [&](bool fq_absorbed, bool accumulate_mode, const char* label) {
            std::memcpy(sc.proj_out.host_ptr, base_proj.data(), B * D * sizeof(float));
            std::fill_n(static_cast<float*>(sc.htq2_partial.host_ptr), B * TOPK * D, 9999.0f);

            strix::Qwen4LayerWeights lw{};
            lw.strixe2_flatquant_absorbed = fq_absorbed;
            lw.strixe2_expert_stride      = exp_stride;
            lw.flatquant_kron_m           = M;
            lw.flatquant_kron_n           = N;
            lw.flatquant_pl_bda           = b_pl.bda; // intentionally non-zero even when fq_absorbed==false!
            lw.flatquant_pr_bda           = b_pr.bda;

            rt.begin_cmd(cb, true);
            rt.cmd_barrier_transfer_to_compute(cb);
            vk.cmd_htq2_slab_dispatch(cb, lw, sc, cfg, B, ng, static_cast<uint32_t>(hits.size()),
                                      accumulate_mode, /*swiglu_limit=*/1e30f);
            rt.cmd_barrier_host_read(cb);
            rt.end_cmd(cb);
            rt.submit_and_wait(cb);

            // Compute exact CPU reference
            std::vector<float> ref_out = accumulate_mode ? base_proj : std::vector<float>(B * D, 0.0f);
            std::vector<float> tmp_fq(D), x_wht(B * D), mid_scr;
            for (uint32_t b = 0; b < B; ++b) {
                const float* xb = x_in.data() + b * D;
                if (fq_absorbed) {
                    strix::flatquant_kronecker_apply_cpu(xb, pl.data(), pr.data(), M, N, tmp_fq.data(), false);
                    strix::wht64_vector(tmp_fq.data(), x_wht.data() + b * D, D);
                } else {
                    strix::wht64_vector(xb, x_wht.data() + b * D, D);
                }
            }
            for (const auto& h : hits) {
                strix::htq2_soa_expert_forward_cpu(h.blob->data(), D, F,
                                                   x_wht.data() + h.b * D, h.w, 1e30f,
                                                   ref_out.data() + h.b * D, mid_scr);
            }

            check_parity(label, static_cast<const float*>(sc.proj_out.host_ptr), ref_out.data(), B * D, 5e-4f);
        };

        run_case(/*fq_absorbed=*/true,  /*accumulate_mode=*/true,  "HTQ2+FlatQuant(absorbed=ON, accum=ON, B=4, 2048x512)");
        run_case(/*fq_absorbed=*/true,  /*accumulate_mode=*/false, "HTQ2+FlatQuant(absorbed=ON, accum=OFF, B=4, 2048x512)");
        run_case(/*fq_absorbed=*/false, /*accumulate_mode=*/true,  "HTQ2+NoFlatQuant(absorbed=OFF gate, accum=ON, B=4, 2048x512)");

        arena.destroy();
    }

    // ------------------------------------------------------------------------
    // Test 3: Real Staged Colab Qwen3-Coder-30B-A3B Artifacts on Vulkan Hardware (when present)
    //   /home/ian/models/colab_staging/qwen3_coder_30b_fq_htq2/{flatquant_factors.safetensors, layer_00_cold.strixe}
    // ------------------------------------------------------------------------
    {
        const std::filesystem::path staged_dir = "/home/ian/models/colab_staging/qwen3_coder_30b_fq_htq2";
        const auto sf_path = staged_dir / "flatquant_factors.safetensors";
        const auto l0_path = staged_dir / "layer_00_cold.strixe";
        std::error_code ec;
        if (std::filesystem::exists(sf_path, ec) && std::filesystem::exists(l0_path, ec) && !ec) {
            constexpr uint32_t D = 2048u, F = 768u, TOPK = 8u, B = 2u;
            strix::FlatQuantFactorSet fq_set{};
            CHECK(strix::load_flatquant_factors_safetensors(sf_path.string(), D, fq_set, &err),
                  ("load real Qwen3-Coder-30B flatquant_factors.safetensors: " + err).c_str());
            const auto* lf0 = fq_set.for_layer(0u);
            CHECK(lf0 != nullptr && lf0->valid() && lf0->kron_m == 32u && lf0->kron_n == 64u,
                  "real Qwen3-Coder-30B L0 32x64 factors valid");

            strix::ExpertMemoryConfig emc{};
            emc.vram_expert_budget_mb        = 32u;
            emc.total_layers                 = 48;
            emc.experts_per_layer            = 128;
            emc.slot_size_bytes              = 1327104u; // exact 4096-aligned STRIXE2 stride for 2048x768
            emc.is_unified_memory            = rt.caps().is_unified_memory;
            emc.uma_shared_alias             = rt.caps().has_large_rebar_uma;
            emc.allow_host_tier0_fallback    = false;
            emc.enable_async_prefetch        = 0u;
            emc.admission_min_hits           = 1u;
            emc.release_host_pages_on_upload = false;

            strix::ExpertMemoryManager emgr;
            CHECK(emgr.init(emc, &rt, &err), ("init Vulkan Tier-0 ExpertMemoryManager for real Colab Qwen3: " + err).c_str());

            uint32_t reg_cnt = 0u;
            bool fq_abs = false;
            CHECK(emgr.register_strixe2_cold_layer(l0_path.string(), 0u, &reg_cnt, &fq_abs, &err),
                  ("register real Qwen3 L00 STRIXE2 cold layer: " + err).c_str());
            CHECK(reg_cnt == 77u && fq_abs, "real Qwen3 L00 has 77 cold HTQ2 experts with flatquant_absorbed=true");

            // Find first 2 real cold experts and promote them to live Vulkan Tier-0 VRAM slabs!
            std::vector<uint32_t> cold_eids;
            for (uint32_t e = 0u; e < 128u && cold_eids.size() < 2u; ++e) {
                if (emgr.get_expert_aux_tag(strix::ExpertKey::make(0u, e)) ==
                    static_cast<uint64_t>(strix::ExpertSlabQuantTag::Strixe2Htq2)) {
                    cold_eids.push_back(e);
                }
            }
            CHECK(cold_eids.size() == 2u, "found 2 real Qwen3 L00 cold experts");

            uint64_t bda0 = 0ul, bda1 = 0ul;
            const uint32_t s0 = emgr.promote_to_tier0(strix::ExpertKey::make(0u, cold_eids[0]), &bda0);
            const uint32_t s1 = emgr.promote_to_tier0(strix::ExpertKey::make(0u, cold_eids[1]), &bda1);
            CHECK(s0 != UINT32_MAX && s1 != UINT32_MAX && bda0 != 0ul && bda1 != 0ul,
                  "promoted real Qwen3 L00 cold experts into Vulkan Tier-0 VRAM slabs");

            strix::VkMegaArena arena;
            arena.init(&rt, 16ULL * 1024ULL * 1024ULL, /*host_cached=*/false, /*device_only=*/false);
            auto b_pl = arena.alloc_host_zeroed(lf0->p_l.size() * sizeof(float));
            auto b_pr = arena.alloc_host_zeroed(lf0->p_r.size() * sizeof(float));
            std::memcpy(b_pl.host_ptr, lf0->p_l.data(), lf0->p_l.size() * sizeof(float));
            std::memcpy(b_pr.host_ptr, lf0->p_r.data(), lf0->p_r.size() * sizeof(float));

            strix::Qwen4Config cfg{};
            cfg.d_model = static_cast<int32_t>(D);
            cfg.moe_ffn = static_cast<int32_t>(F);
            cfg.top_k   = static_cast<int32_t>(TOPK);

            strix::Qwen4Scratch sc{};
            sc.mixed        = arena.alloc_host_zeroed(B * D * sizeof(float));
            sc.proj_out     = arena.alloc_host_zeroed(B * D * sizeof(float));
            sc.htq2_x_rot   = arena.alloc_host_zeroed(B * D * sizeof(float));
            sc.htq2_mid     = arena.alloc_host_zeroed(B * TOPK * F * sizeof(float));
            sc.htq2_partial = arena.alloc_host_zeroed(B * TOPK * D * sizeof(float));
            sc.htq2_groups  = arena.alloc_host_zeroed(B * TOPK * sizeof(strix::StrixExpertGroup));

            std::vector<float> x_in(B * D);
            for (uint32_t i = 0; i < B * D; ++i) x_in[i] = std::sin(static_cast<float>(i) * 0.031f + 0.07f) * 0.4f;
            x_in[101] = 15.0f;
            std::memcpy(sc.mixed.host_ptr, x_in.data(), B * D * sizeof(float));

            auto* grps = static_cast<strix::StrixExpertGroup*>(sc.htq2_groups.host_ptr);
            std::memset(grps, 0, 2u * sizeof(strix::StrixExpertGroup));
            // Group 0: cold_eids[0] used by tok 0 (k=0, w=0.6) and tok 1 (k=2, w=0.45)
            grps[0].expert_id   = cold_eids[0];
            grps[0].count       = 2u;
            grps[0]._pad0       = static_cast<uint32_t>(bda0 & 0xFFFFFFFFull);
            grps[0]._pad1       = static_cast<uint32_t>(bda0 >> 32);
            grps[0].pair_idx[0] = 0u;            grps[0].tok_idx[0] = 0u; grps[0].weight[0] = 0.60f;
            grps[0].pair_idx[1] = 1u * TOPK + 2u; grps[0].tok_idx[1] = 1u; grps[0].weight[1] = 0.45f;
            // Group 1: cold_eids[1] used by tok 1 (k=5, w=0.55)
            grps[1].expert_id   = cold_eids[1];
            grps[1].count       = 1u;
            grps[1]._pad0       = static_cast<uint32_t>(bda1 & 0xFFFFFFFFull);
            grps[1]._pad1       = static_cast<uint32_t>(bda1 >> 32);
            grps[1].pair_idx[0] = 1u * TOPK + 5u; grps[1].tok_idx[0] = 1u; grps[1].weight[0] = 0.55f;

            strix::Qwen4LayerWeights lw{};
            lw.strixe2_flatquant_absorbed = true;
            lw.strixe2_expert_stride      = 1327104u;
            lw.flatquant_kron_m           = lf0->kron_m;
            lw.flatquant_kron_n           = lf0->kron_n;
            lw.flatquant_pl_bda           = b_pl.bda;
            lw.flatquant_pr_bda           = b_pr.bda;

            rt.begin_cmd(cb, true);
            rt.cmd_barrier_transfer_to_compute(cb);
            vk.cmd_htq2_slab_dispatch(cb, lw, sc, cfg, B, 2u, 3u, /*accumulate_into_proj_out=*/false, 1e30f);
            rt.cmd_barrier_host_read(cb);
            rt.end_cmd(cb);
            rt.submit_and_wait(cb);

            // CPU reference using acquire_host_slice on the exact same real STRIXE2 cold experts!
            std::vector<float> ref_out(B * D, 0.0f), tmp_fq(D), x_wht(B * D), mid_scr;
            std::vector<uint8_t> slice0, slice1;
            const uint8_t* p0 = emgr.acquire_host_slice(strix::ExpertKey::make(0u, cold_eids[0]), slice0);
            const uint8_t* p1 = emgr.acquire_host_slice(strix::ExpertKey::make(0u, cold_eids[1]), slice1);
            CHECK(p0 != nullptr && p1 != nullptr, "acquire_host_slice for real Qwen3 L00 cold experts");
            for (uint32_t b = 0; b < B; ++b) {
                strix::flatquant_kronecker_apply_cpu(x_in.data() + b * D, lf0->p_l.data(), lf0->p_r.data(),
                                                     lf0->kron_m, lf0->kron_n, tmp_fq.data(), false);
                strix::wht64_vector(tmp_fq.data(), x_wht.data() + b * D, D);
            }
            if (p0 && p1) {
                strix::htq2_soa_expert_forward_cpu(p0, D, F, x_wht.data() + 0 * D, 0.60f, 1e30f, ref_out.data() + 0 * D, mid_scr);
                strix::htq2_soa_expert_forward_cpu(p0, D, F, x_wht.data() + 1 * D, 0.45f, 1e30f, ref_out.data() + 1 * D, mid_scr);
                strix::htq2_soa_expert_forward_cpu(p1, D, F, x_wht.data() + 1 * D, 0.55f, 1e30f, ref_out.data() + 1 * D, mid_scr);
            }
            check_parity("REAL-COLAB Qwen3-Coder-30B L00 FlatQuant+STRIXE2 Vulkan Tier-0 Slab vs CPU",
                         static_cast<const float*>(sc.proj_out.host_ptr), ref_out.data(), B * D, 1e-3f);

            arena.destroy();
            emgr.shutdown();
        }
    }

    // Negative bounds test for load_eora_shared_a (P2 fail-closed: malformed 32B header must reject before resize)
    {
        const auto bad_path = std::filesystem::temp_directory_path() / "strix_bad_eora_shared_a_test.bin";
        {
            std::ofstream ofs(bad_path, std::ios::binary | std::ios::trunc);
            strix::EoraSharedAHeader bh{};
            std::memcpy(bh.magic, strix::kEoraSharedAMagic, 4);
            bh.version   = 1u;
            bh.n_layers  = 40u;
            bh.dim       = 2048u;
            bh.inter_dim = 512u;
            bh.rank      = 16u;
            ofs.write(reinterpret_cast<const char*>(&bh), sizeof(bh)); // 32B header only, missing payload!
        }
        strix::EoraSharedAFactors bad_fac{};
        std::string bad_err;
        CHECK(!strix::load_eora_shared_a(bad_path.string(), 0u, 0u, 0u, bad_fac, &bad_err),
              "load_eora_shared_a rejects truncated 32B header with expected_*==0 before allocating");
        std::error_code ec;
        std::filesystem::remove(bad_path, ec);
    }

    const bool can_run_wave32_dp4a = rt.caps().has_dp4a &&
                                     (rt.caps().subgroup_size == 32u || rt.caps().has_subgroup_size_ctrl);

    // Test 7: Qwen4-shaped (D=2048, F=512 -> nb==8 4-row/warp fast path!) STRIXE2 HTQ2 + Inline EoRA-Eig r=16
    // Vulkan GPU vs CPU parity (verifies MODE 0 Shared-A, MODE 1 SwiGLU+B_gate/B_up, MODE 2 4-row/warp Down+B_down!)
    if (!can_run_wave32_dp4a) {
        std::printf("  [SKIP] Tests 7 & 8 require Wave32 + DP4A (has_dp4a=%d, sg=%u, sg_ctrl=%d)\n",
                    rt.caps().has_dp4a ? 1 : 0, rt.caps().subgroup_size, rt.caps().has_subgroup_size_ctrl ? 1 : 0);
    } else {
        constexpr uint32_t Q_D = 2048u;
        constexpr uint32_t Q_F = 512u;
        constexpr uint32_t Q_B = 3u;
        constexpr uint32_t Q_TOPK = 2u;
        constexpr uint32_t Q_R = 16u;
        const size_t htq2_bytes = strix::htq2_soa_expert_stride_bytes(Q_D, Q_F);
        const size_t eora_b_bytes = strix::htq2_inline_eora_b_bytes(Q_D, Q_F, Q_R);
        const size_t full_stride = strix::htq2_soa_eora_expert_stride_bytes(Q_D, Q_F, Q_R);
        CHECK(htq2_bytes == 884736u && eora_b_bytes == 98304u && full_stride == 983040u,
              "Qwen4 HTQ2+Inline EoRA16 exact 4K-aligned stride (983040 B)");

        std::vector<uint8_t> exp_blob(2u * full_stride, 0u);
        uint32_t erng = 0x5E0A16u;
        auto rand_sym = [](uint32_t& s) -> float {
            s = s * 1664525u + 1013904223u;
            return (static_cast<float>(s & 0xFFFFu) / 32767.5f) - 1.0f;
        };
        auto fill_eora_exp = [&](uint8_t* dst) {
            std::vector<float> row_d(Q_D), row_f(Q_F);
            const size_t g_q2 = strix::htq2_soa_q2_bytes(Q_F, Q_D);
            const size_t g_mat = strix::htq2_soa_mat_bytes(Q_F, Q_D);
            const size_t d_q2 = strix::htq2_soa_q2_bytes(Q_D, Q_F);
            for (uint32_t r = 0; r < Q_F; ++r) {
                for (uint32_t c = 0; c < Q_D; ++c) row_d[c] = rand_sym(erng) * 0.15f;
                strix::encode_htq2_soa_row(row_d.data(), Q_D, dst + r * (Q_D / 4u),
                                           reinterpret_cast<uint16_t*>(dst + g_q2) + r * (Q_D / 64u));
                for (uint32_t c = 0; c < Q_D; ++c) row_d[c] = rand_sym(erng) * 0.15f;
                strix::encode_htq2_soa_row(row_d.data(), Q_D, dst + g_mat + r * (Q_D / 4u),
                                           reinterpret_cast<uint16_t*>(dst + g_mat + g_q2) + r * (Q_D / 64u));
            }
            for (uint32_t r = 0; r < Q_D; ++r) {
                for (uint32_t c = 0; c < Q_F; ++c) row_f[c] = rand_sym(erng) * 0.15f;
                strix::encode_htq2_soa_row(row_f.data(), Q_F, dst + 2u * g_mat + r * (Q_F / 4u),
                                           reinterpret_cast<uint16_t*>(dst + 2u * g_mat + d_q2) + r * (Q_F / 64u));
            }
            auto* b_fp16 = reinterpret_cast<uint16_t*>(dst + htq2_bytes);
            const size_t n_b = eora_b_bytes / sizeof(uint16_t);
            for (size_t i = 0; i < n_b; ++i) b_fp16[i] = strix::f32_to_fp16(rand_sym(erng) * 0.08f);
        };
        fill_eora_exp(exp_blob.data());
        fill_eora_exp(exp_blob.data() + full_stride);

        std::vector<float> a_in(Q_R * Q_D), a_down(Q_R * Q_F), x_q(Q_B * Q_D);
        for (float& v : a_in)   v = rand_sym(erng) * 0.05f;
        for (float& v : a_down) v = rand_sym(erng) * 0.08f;
        for (float& v : x_q)    v = rand_sym(erng) * 0.6f;

        strix::VkMegaArena qarena;
        qarena.init(&rt, 32ULL << 20, /*host_cached=*/true, /*device_only=*/false);
        auto b_exps  = qarena.alloc_host_zeroed(exp_blob.size());
        auto b_ain   = qarena.alloc_host_zeroed(a_in.size() * sizeof(float));
        auto b_adn   = qarena.alloc_host_zeroed(a_down.size() * sizeof(float));
        std::memcpy(b_exps.host_ptr, exp_blob.data(), exp_blob.size());
        std::memcpy(b_ain.host_ptr, a_in.data(), a_in.size() * sizeof(float));
        std::memcpy(b_adn.host_ptr, a_down.data(), a_down.size() * sizeof(float));

        strix::Qwen4Config qcfg{};
        qcfg.d_model = static_cast<int32_t>(Q_D);
        qcfg.moe_ffn = static_cast<int32_t>(Q_F);
        qcfg.top_k   = static_cast<int32_t>(Q_TOPK);
        qcfg.max_batch = static_cast<int32_t>(Q_B);

        strix::Qwen4Scratch qsc{};
        qsc.mixed        = qarena.alloc_host_zeroed(Q_B * Q_D * sizeof(float));
        qsc.proj_out     = qarena.alloc_host_zeroed(Q_B * Q_D * sizeof(float));
        qsc.htq2_x_rot   = qarena.alloc_host_zeroed(Q_B * Q_D * sizeof(float));
        qsc.htq2_mid     = qarena.alloc_host_zeroed(Q_B * Q_TOPK * Q_F * sizeof(float));
        const size_t q8_max = std::max<size_t>(Q_B * Q_D, Q_B * Q_TOPK * Q_F);
        const size_t q8_sc_o = (q8_max + 255u) & ~size_t(255u);
        qsc.htq2_x_q8    = qarena.alloc_host_zeroed(q8_sc_o + ((q8_max / 64u) * sizeof(float) + 255u));
        qsc.htq2_partial = qarena.alloc_host_zeroed(Q_B * Q_TOPK * Q_D * sizeof(float));
        qsc.htq2_groups  = qarena.alloc_host_zeroed(4u * sizeof(strix::StrixExpertGroup));
        qsc.htq2_eora_z  = qarena.alloc_host_zeroed(Q_B * Q_TOPK * Q_R * sizeof(float));
        std::memcpy(qsc.mixed.host_ptr, x_q.data(), x_q.size() * sizeof(float));
        std::memset(qsc.proj_out.host_ptr, 0, Q_B * Q_D * sizeof(float));

        auto* grps = static_cast<strix::StrixExpertGroup*>(qsc.htq2_groups.host_ptr);
        std::memset(grps, 0, 2u * sizeof(strix::StrixExpertGroup));
        const uint64_t bda0 = b_exps.bda;
        const uint64_t bda1 = b_exps.bda + full_stride;
        // Group 0 (expert 0): tokens 0, 1, 2 (cnt=3 tests cnt 3..5 path!)
        grps[0].expert_id = 0u; grps[0].count = 3u;
        grps[0]._pad0 = static_cast<uint32_t>(bda0 & 0xFFFFFFFFull); grps[0]._pad1 = static_cast<uint32_t>(bda0 >> 32);
        grps[0].pair_idx[0] = 0u; grps[0].tok_idx[0] = 0u; grps[0].weight[0] = 0.65f;
        grps[0].pair_idx[1] = 2u; grps[0].tok_idx[1] = 1u; grps[0].weight[1] = 0.40f;
        grps[0].pair_idx[2] = 4u; grps[0].tok_idx[2] = 2u; grps[0].weight[2] = 0.55f;
        // Group 1 (expert 1): token 1 (cnt=1 tests cnt==1 path!)
        grps[1].expert_id = 1u; grps[1].count = 1u;
        grps[1]._pad0 = static_cast<uint32_t>(bda1 & 0xFFFFFFFFull); grps[1]._pad1 = static_cast<uint32_t>(bda1 >> 32);
        grps[1].pair_idx[0] = 3u; grps[1].tok_idx[0] = 1u; grps[1].weight[0] = 0.60f;

        strix::Qwen4LayerWeights qlw{};
        qlw.strixe2_expert_stride = full_stride;
        qlw.strixe2_inline_eora16 = true;
        qlw.eora_a_in_bda         = b_ain.bda;
        qlw.eora_a_down_bda       = b_adn.bda;

        rt.begin_cmd(cb, true);
        rt.cmd_barrier_transfer_to_compute(cb);
        vk.cmd_htq2_slab_dispatch(cb, qlw, qsc, qcfg, Q_B, 2u, 4u, /*accumulate_into_proj_out=*/false, 1e30f);
        rt.cmd_barrier_host_read(cb);
        rt.end_cmd(cb);
        rt.submit_and_wait(cb);

        std::vector<float> ref_q(Q_B * Q_D, 0.0f), x_wht_q(Q_B * Q_D), mid_q;
        for (uint32_t b = 0; b < Q_B; ++b) strix::wht64_vector(x_q.data() + b * Q_D, x_wht_q.data() + b * Q_D, Q_D);
        strix::htq2_soa_eora16_expert_forward_cpu(exp_blob.data(), Q_D, Q_F, x_q.data() + 0 * Q_D, x_wht_q.data() + 0 * Q_D, a_in.data(), a_down.data(), 0.65f, 1e30f, ref_q.data() + 0 * Q_D, mid_q);
        strix::htq2_soa_eora16_expert_forward_cpu(exp_blob.data(), Q_D, Q_F, x_q.data() + 1 * Q_D, x_wht_q.data() + 1 * Q_D, a_in.data(), a_down.data(), 0.40f, 1e30f, ref_q.data() + 1 * Q_D, mid_q);
        strix::htq2_soa_eora16_expert_forward_cpu(exp_blob.data() + full_stride, Q_D, Q_F, x_q.data() + 1 * Q_D, x_wht_q.data() + 1 * Q_D, a_in.data(), a_down.data(), 0.60f, 1e30f, ref_q.data() + 1 * Q_D, mid_q);
        strix::htq2_soa_eora16_expert_forward_cpu(exp_blob.data(), Q_D, Q_F, x_q.data() + 2 * Q_D, x_wht_q.data() + 2 * Q_D, a_in.data(), a_down.data(), 0.55f, 1e30f, ref_q.data() + 2 * Q_D, mid_q);

        // DP4A Q8_64 vs FP32 reference has ~1e-2 L_inf / >=0.999 cosine parity
        const float* gpu_q = static_cast<const float*>(qsc.proj_out.host_ptr);
        double dot = 0.0, na = 0.0, nb2 = 0.0;
        bool finite = true;
        for (size_t i = 0; i < Q_B * Q_D; ++i) {
            if (!std::isfinite(gpu_q[i])) finite = false;
            dot += static_cast<double>(gpu_q[i]) * static_cast<double>(ref_q[i]);
            na  += static_cast<double>(gpu_q[i]) * static_cast<double>(gpu_q[i]);
            nb2 += static_cast<double>(ref_q[i]) * static_cast<double>(ref_q[i]);
        }
        const double cos_sim = dot / (std::sqrt(na) * std::sqrt(nb2) + 1e-18);
        std::printf("  [parity] Qwen4 HTQ2+Inline EoRA-Eig r=16 (4-row/warp N=512) Vulkan vs CPU: cos=%.6f finite=%d\n",
                    cos_sim, finite ? 1 : 0);
        CHECK(finite && cos_sim >= 0.9995, "Qwen4 HTQ2+Inline EoRA16 Vulkan GPU vs CPU cosine >= 0.9995");
        qarena.destroy();
    }

    // 8. End-to-end GPU-Direct Dual-Precision (Hot Native Q4_K + Cold HTQ2+EoRA16 + Shared Q4_K)
    //    Tests BOTH B=1 (4-row/warp moe_dual_prec_direct.spv) AND B=10 (vkCmdDispatchIndirect moe_dual_prec_grouped.spv,
    //    covering full 8-token MODE 0 register blocking + 2-token tail and 4-subwarp nb==8 MODE 1 Down + 2-token tail)!
    if (can_run_wave32_dp4a) {
        constexpr uint32_t Q_D = 2048u;
        constexpr uint32_t Q_F = 512u;
        constexpr uint32_t Q_R = 16u;
        constexpr uint32_t Q_TOPK = 8u;
        constexpr uint32_t Q_ACTIVE_K = 2u;
        constexpr uint32_t Q_BMAX = 10u;
        const size_t htq2_bytes = strix::htq2_soa_expert_stride_bytes(Q_D, Q_F);
        const size_t eora_b_bytes = strix::htq2_inline_eora_b_bytes(Q_D, Q_F, Q_R);
        const size_t cold_stride = strix::htq2_soa_eora_expert_stride_bytes(Q_D, Q_F, Q_R);

        // Native Q4_K layout: 144 bytes per 256 elements
        const size_t q4k_gate_bytes = static_cast<size_t>(Q_F) * (Q_D / 256u) * 144u;
        const size_t q4k_down_bytes = static_cast<size_t>(Q_D) * (Q_F / 256u) * 144u;
        const uint32_t slab_up_off   = static_cast<uint32_t>((q4k_gate_bytes + 255u) & ~size_t(255u));
        const uint32_t slab_down_off = static_cast<uint32_t>((slab_up_off + q4k_gate_bytes + 255u) & ~size_t(255u));
        const size_t hot_stride      = (slab_down_off + q4k_down_bytes + 255u) & ~size_t(255u);

        uint32_t drng = 0xD0A1986u;
        auto rand_sym = [](uint32_t& s) -> float {
            s = s * 1664525u + 1013904223u;
            return (static_cast<float>(s & 0xFFFFu) / 32767.5f) - 1.0f;
        };
        auto fill_q4k_mat = [&](uint8_t* dst, uint32_t rows, uint32_t cols, std::vector<float>& f32_out, float sc_val) {
            f32_out.assign(static_cast<size_t>(rows) * cols, 0.0f);
            const uint32_t nb = cols / 256u;
            const uint16_t d_fp16 = strix::f32_to_fp16(sc_val);
            const float d_real = strix::fp16_to_f32(d_fp16);
            for (uint32_t r = 0; r < rows; ++r) {
                for (uint32_t b = 0; b < nb; ++b) {
                    uint8_t* blk = dst + (static_cast<size_t>(r) * nb + b) * 144u;
                    std::memset(blk, 0, 144u);
                    std::memcpy(blk, &d_fp16, 2u);
                    // sc=1, mn=0 for all 8 sub-blocks
                    blk[4] = 1; blk[5] = 1; blk[6] = 1; blk[7] = 1;
                    blk[12] = 1; blk[13] = 1; blk[14] = 1; blk[15] = 1;
                    for (uint32_t g = 0; g < 4u; ++g) {
                        for (uint32_t i = 0; i < 32u; ++i) {
                            drng = drng * 1664525u + 1013904223u;
                            uint8_t ql = static_cast<uint8_t>((drng >> 16) & 7u);
                            uint8_t qh = static_cast<uint8_t>((drng >> 20) & 7u);
                            blk[16u + g * 32u + i] = static_cast<uint8_t>((qh << 4) | ql);
                            f32_out[static_cast<size_t>(r) * cols + b * 256u + g * 64u + i]      = d_real * float(ql);
                            f32_out[static_cast<size_t>(r) * cols + b * 256u + g * 64u + 32u + i] = d_real * float(qh);
                        }
                    }
                }
            }
        };

        std::vector<uint8_t> hot_slab(hot_stride, 0u);
        std::vector<float> hg_f32, hu_f32, hd_f32;
        fill_q4k_mat(hot_slab.data(),                 Q_F, Q_D, hg_f32, 0.012f);
        fill_q4k_mat(hot_slab.data() + slab_up_off,   Q_F, Q_D, hu_f32, 0.012f);
        fill_q4k_mat(hot_slab.data() + slab_down_off, Q_D, Q_F, hd_f32, 0.015f);

        std::vector<uint8_t> sh_down_q4k(q4k_down_bytes, 0u);
        std::vector<float> shd_f32;
        fill_q4k_mat(sh_down_q4k.data(), Q_D, Q_F, shd_f32, 0.010f);

        std::vector<uint8_t> cold_slab(cold_stride, 0u);
        {
            std::vector<float> row_d(Q_D), row_f(Q_F);
            const size_t g_q2 = strix::htq2_soa_q2_bytes(Q_F, Q_D);
            const size_t g_mat = strix::htq2_soa_mat_bytes(Q_F, Q_D);
            const size_t d_q2 = strix::htq2_soa_q2_bytes(Q_D, Q_F);
            for (uint32_t r = 0; r < Q_F; ++r) {
                for (uint32_t c = 0; c < Q_D; ++c) row_d[c] = rand_sym(drng) * 0.14f;
                strix::encode_htq2_soa_row(row_d.data(), Q_D, cold_slab.data() + r * (Q_D / 4u),
                                           reinterpret_cast<uint16_t*>(cold_slab.data() + g_q2) + r * (Q_D / 64u));
                for (uint32_t c = 0; c < Q_D; ++c) row_d[c] = rand_sym(drng) * 0.14f;
                strix::encode_htq2_soa_row(row_d.data(), Q_D, cold_slab.data() + g_mat + r * (Q_D / 4u),
                                           reinterpret_cast<uint16_t*>(cold_slab.data() + g_mat + g_q2) + r * (Q_D / 64u));
            }
            for (uint32_t r = 0; r < Q_D; ++r) {
                for (uint32_t c = 0; c < Q_F; ++c) row_f[c] = rand_sym(drng) * 0.14f;
                strix::encode_htq2_soa_row(row_f.data(), Q_F, cold_slab.data() + 2u * g_mat + r * (Q_F / 4u),
                                           reinterpret_cast<uint16_t*>(cold_slab.data() + 2u * g_mat + d_q2) + r * (Q_F / 64u));
            }
            auto* b_fp16 = reinterpret_cast<uint16_t*>(cold_slab.data() + htq2_bytes);
            for (size_t i = 0; i < eora_b_bytes / sizeof(uint16_t); ++i) {
                b_fp16[i] = strix::f32_to_fp16(rand_sym(drng) * 0.06f);
            }
        }

        std::vector<float> a_in(Q_R * Q_D), a_down(Q_R * Q_F), x_in(Q_BMAX * Q_D), sh_act(Q_BMAX * Q_F), sh_gate(Q_BMAX);
        for (float& v : a_in)    v = rand_sym(drng) * 0.05f;
        for (float& v : a_down)  v = rand_sym(drng) * 0.08f;
        for (float& v : x_in)    v = rand_sym(drng) * 0.5f;
        for (float& v : sh_act)  v = rand_sym(drng) * 0.4f;
        for (float& v : sh_gate) v = 0.6f;

        strix::VkMegaArena darena;
        darena.init(&rt, 64ULL << 20, /*host_cached=*/true, /*device_only=*/false);
        auto b_hot   = darena.alloc_host_zeroed(hot_slab.size());
        auto b_cold  = darena.alloc_host_zeroed(cold_slab.size());
        auto b_shd   = darena.alloc_host_zeroed(sh_down_q4k.size());
        auto b_ain   = darena.alloc_host_zeroed(a_in.size() * sizeof(float));
        auto b_adn   = darena.alloc_host_zeroed(a_down.size() * sizeof(float));
        auto b_tbl   = darena.alloc_host_zeroed(256u * sizeof(uint64_t));
        std::memcpy(b_hot.host_ptr, hot_slab.data(), hot_slab.size());
        std::memcpy(b_cold.host_ptr, cold_slab.data(), cold_slab.size());
        std::memcpy(b_shd.host_ptr, sh_down_q4k.data(), sh_down_q4k.size());
        std::memcpy(b_ain.host_ptr, a_in.data(), a_in.size() * sizeof(float));
        std::memcpy(b_adn.host_ptr, a_down.data(), a_down.size() * sizeof(float));
        auto* tbl = static_cast<uint64_t*>(b_tbl.host_ptr);
        tbl[0] = b_hot.bda;            // Expert 0 = Hot Native Q4_K (bit 0 == 0)
        tbl[1] = b_cold.bda | 1ULL;    // Expert 1 = Cold HTQ2+EoRA16 (bit 0 == 1)

        strix::Qwen4Config dcfg{};
        dcfg.d_model    = static_cast<int32_t>(Q_D);
        dcfg.moe_ffn    = static_cast<int32_t>(Q_F);
        dcfg.shared_ffn = static_cast<int32_t>(Q_F);
        dcfg.n_experts  = 256;
        dcfg.top_k      = static_cast<int32_t>(Q_TOPK);
        dcfg.max_batch  = static_cast<int32_t>(Q_BMAX);

        strix::Qwen4Scratch dsc{};
        dsc.mixed             = darena.alloc_host_zeroed(Q_BMAX * Q_D * sizeof(float));
        dsc.proj_out          = darena.alloc_host_zeroed(Q_BMAX * Q_D * sizeof(float));
        dsc.q8_act_q          = darena.alloc_host_zeroed(Q_BMAX * Q_D);
        dsc.q8_act_ds         = darena.alloc_host_zeroed(Q_BMAX * (Q_D / 32u) * 8u);
        dsc.moe_act_q8_q      = darena.alloc_host_zeroed(Q_BMAX * Q_TOPK * Q_F);
        dsc.moe_act_q8_ds     = darena.alloc_host_zeroed(Q_BMAX * Q_TOPK * (Q_F / 32u) * 8u);
        dsc.moe_down          = darena.alloc_host_zeroed(Q_BMAX * Q_TOPK * Q_D * sizeof(float));
        dsc.sh_act_f32        = darena.alloc_host_zeroed(Q_BMAX * Q_F * sizeof(float));
        dsc.sh_act_q8_q       = darena.alloc_host_zeroed(Q_BMAX * Q_F);
        dsc.sh_act_q8_ds      = darena.alloc_host_zeroed(Q_BMAX * (Q_F / 32u) * 8u);
        dsc.sh_down           = darena.alloc_host_zeroed(Q_BMAX * Q_D * sizeof(float));
        dsc.shared_gate       = darena.alloc_host_zeroed(Q_BMAX * sizeof(float));
        dsc.topk_ids          = darena.alloc_host_zeroed(Q_BMAX * Q_TOPK * sizeof(uint32_t));
        dsc.topk_weights      = darena.alloc_host_zeroed(Q_BMAX * Q_TOPK * sizeof(float));
        dsc.topk_active_k     = darena.alloc_host_zeroed(Q_BMAX * sizeof(uint32_t));
        dsc.moe_group_expert  = darena.alloc_host_zeroed(256u * sizeof(uint32_t));
        dsc.moe_group_start   = darena.alloc_host_zeroed(256u * sizeof(uint32_t));
        dsc.moe_group_count   = darena.alloc_host_zeroed(256u * sizeof(uint32_t));
        dsc.moe_sorted_pairs  = darena.alloc_host_zeroed(Q_BMAX * Q_TOPK * sizeof(uint32_t));
        dsc.moe_sorted_toks   = darena.alloc_host_zeroed(Q_BMAX * Q_TOPK * sizeof(uint32_t));
        dsc.moe_indirect_cmd  = darena.alloc_host_zeroed(64u);
        dsc.htq2_mid          = darena.alloc_host_zeroed(Q_BMAX * Q_TOPK * Q_F * sizeof(float));
        const size_t q8_max = std::max<size_t>(Q_BMAX * Q_D, Q_BMAX * Q_TOPK * Q_F);
        const size_t q8_sc_o = (q8_max + 255u) & ~size_t(255u);
        dsc.htq2_x_q8         = darena.alloc_host_zeroed(q8_sc_o + ((q8_max / 64u) * sizeof(float) + 255u));
        dsc.htq2_eora_z       = darena.alloc_host_zeroed(Q_BMAX * Q_TOPK * Q_R * sizeof(float));

        std::memcpy(dsc.mixed.host_ptr, x_in.data(), x_in.size() * sizeof(float));
        std::memcpy(dsc.sh_act_f32.host_ptr, sh_act.data(), sh_act.size() * sizeof(float));
        std::memcpy(dsc.shared_gate.host_ptr, sh_gate.data(), sh_gate.size() * sizeof(float));

        auto* tids = static_cast<uint32_t*>(dsc.topk_ids.host_ptr);
        auto* twts = static_cast<float*>(dsc.topk_weights.host_ptr);
        auto* tak  = static_cast<uint32_t*>(dsc.topk_active_k.host_ptr);
        for (uint32_t b = 0; b < Q_BMAX; ++b) {
            tids[b * Q_TOPK + 0u] = 0u; twts[b * Q_TOPK + 0u] = 0.55f;
            tids[b * Q_TOPK + 1u] = 1u; twts[b * Q_TOPK + 1u] = 0.45f;
            tak[b] = Q_ACTIVE_K;
        }
        // Populate indirect group metadata for B=4 (2 groups: expert 0 on pairs 0,2,4,6; expert 1 on pairs 1,3,5,7)
        auto* gexp = static_cast<uint32_t*>(dsc.moe_group_expert.host_ptr);
        auto* gsta = static_cast<uint32_t*>(dsc.moe_group_start.host_ptr);
        auto* gcnt = static_cast<uint32_t*>(dsc.moe_group_count.host_ptr);
        auto* spai = static_cast<uint32_t*>(dsc.moe_sorted_pairs.host_ptr);
        auto* stok = static_cast<uint32_t*>(dsc.moe_sorted_toks.host_ptr);
        auto* icmd = static_cast<uint32_t*>(dsc.moe_indirect_cmd.host_ptr);
        gexp[0] = 0u; gsta[0] = 0u; gcnt[0] = Q_BMAX;
        gexp[1] = 1u; gsta[1] = Q_BMAX; gcnt[1] = Q_BMAX;
        for (uint32_t b = 0; b < Q_BMAX; ++b) {
            spai[b]          = b * Q_TOPK + 0u; stok[b]          = b;
            spai[Q_BMAX + b] = b * Q_TOPK + 1u; stok[Q_BMAX + b] = b;
        }
        icmd[0] = Q_F >> 5;       icmd[1] = 2u; icmd[2] = 1u; icmd[3] = 0u; // Gate+Up indirect
        icmd[4] = (Q_D + 3u) >> 2; icmd[5] = 2u; icmd[6] = 1u; icmd[7] = 0u; // Down indirect

        strix::Qwen4LayerWeights dlw{};
        dlw.ffn_gate_exps.type   = strix::GgmlType::Q4_K;
        dlw.ffn_up_exps.type     = strix::GgmlType::Q4_K;
        dlw.ffn_down_exps.type   = strix::GgmlType::Q4_K;
        dlw.ffn_gate_shexp.type  = strix::GgmlType::Q4_K;
        dlw.ffn_up_shexp.type    = strix::GgmlType::Q4_K;
        dlw.ffn_down_shexp.type  = strix::GgmlType::Q4_K;
        dlw.ffn_down_shexp.bda   = b_shd.bda;
        dlw.ffn_down_shexp.ne[0] = Q_F;
        dlw.ffn_down_shexp.ne[1] = Q_D;
        dlw.slab_up_off          = slab_up_off;
        dlw.slab_down_off        = slab_down_off;
        dlw.dual_prec_bda_table  = b_tbl.bda;
        dlw.strixe2_expert_stride = cold_stride;
        dlw.strixe2_inline_eora16 = true;
        dlw.eora_a_in_bda        = b_ain.bda;
        dlw.eora_a_down_bda      = b_adn.bda;

        // CPU reference for all B=4 tokens
        std::vector<float> ref_all(Q_BMAX * Q_D, 0.0f), mid_tmp;
        for (uint32_t b = 0; b < Q_BMAX; ++b) {
            const float* xb = x_in.data() + b * Q_D;
            float* yb = ref_all.data() + b * Q_D;
            // Shared expert: sh_gate * (shd @ sh_act)
            const float* sb = sh_act.data() + b * Q_F;
            for (uint32_t r = 0; r < Q_D; ++r) {
                float acc = 0.0f;
                for (uint32_t c = 0; c < Q_F; ++c) acc += shd_f32[static_cast<size_t>(r) * Q_F + c] * sb[c];
                yb[r] += sh_gate[b] * acc;
            }
            // Expert 0 (Hot Native Q4_K, weight 0.55)
            std::vector<float> hmid(Q_F, 0.0f);
            for (uint32_t r = 0; r < Q_F; ++r) {
                float g = 0.0f, u = 0.0f;
                for (uint32_t c = 0; c < Q_D; ++c) {
                    g += hg_f32[static_cast<size_t>(r) * Q_D + c] * xb[c];
                    u += hu_f32[static_cast<size_t>(r) * Q_D + c] * xb[c];
                }
                hmid[r] = (g / (1.0f + std::exp(-g))) * u;
            }
            for (uint32_t r = 0; r < Q_D; ++r) {
                float acc = 0.0f;
                for (uint32_t c = 0; c < Q_F; ++c) acc += hd_f32[static_cast<size_t>(r) * Q_F + c] * hmid[c];
                yb[r] += 0.55f * acc;
            }
            // Expert 1 (Cold HTQ2+EoRA16, weight 0.45)
            std::vector<float> xw(Q_D);
            strix::wht64_vector(xb, xw.data(), Q_D);
            strix::htq2_soa_eora16_expert_forward_cpu(cold_slab.data(), Q_D, Q_F, xb, xw.data(),
                                                      a_in.data(), a_down.data(), 0.45f, 1e30f, yb, mid_tmp);
        }

        auto check_cos = [&](const char* label, uint32_t B_run) {
            const float* gpu = static_cast<const float*>(dsc.proj_out.host_ptr);
            double dot = 0.0, na = 0.0, nb2 = 0.0;
            bool fin = true;
            for (size_t i = 0; i < static_cast<size_t>(B_run) * Q_D; ++i) {
                if (!std::isfinite(gpu[i])) fin = false;
                dot += static_cast<double>(gpu[i]) * static_cast<double>(ref_all[i]);
                na  += static_cast<double>(gpu[i]) * static_cast<double>(gpu[i]);
                nb2 += static_cast<double>(ref_all[i]) * static_cast<double>(ref_all[i]);
            }
            const double cs = dot / (std::sqrt(na) * std::sqrt(nb2) + 1e-18);
            std::printf("  [parity] %s Vulkan vs CPU: cos=%.6f finite=%d\n", label, cs, fin ? 1 : 0);
            CHECK(fin && cs >= 0.9990, label);
        };

        // 8a. B=1 (4-row/warp moe_dual_prec_direct.spv, inline shared Q4_K)
        std::memset(dsc.proj_out.host_ptr, 0, Q_BMAX * Q_D * sizeof(float));
        rt.begin_cmd(cb, true);
        rt.cmd_barrier_transfer_to_compute(cb);
        vk.cmd_moe_dual_prec_direct(cb, dlw, dsc, dcfg, /*batch=*/1u, /*router_already_q8=*/false);
        rt.cmd_barrier_host_read(cb);
        rt.end_cmd(cb);
        rt.submit_and_wait(cb);
        check_cos("GPU-Direct Dual-Prec B=1 (4-row/warp Hot Q4K + Cold HTQ2+EoRA16)", 1u);

        // 8b. B=10 (vkCmdDispatchIndirect moe_dual_prec_grouped.spv, precomputed sh_down)
        std::memset(dsc.proj_out.host_ptr, 0, Q_BMAX * Q_D * sizeof(float));
        rt.begin_cmd(cb, true);
        rt.cmd_barrier_transfer_to_compute(cb);
        vk.cmd_linear(cb, dlw.ffn_down_shexp, dsc.sh_act_f32.bda, dsc.sh_act_q8_q.bda, dsc.sh_act_q8_ds.bda, dsc.sh_down.bda, Q_BMAX, false);
        rt.cmd_barrier_compute(cb);
        vk.cmd_moe_dual_prec_direct(cb, dlw, dsc, dcfg, /*batch=*/Q_BMAX, /*router_already_q8=*/false);
        rt.cmd_barrier_host_read(cb);
        rt.end_cmd(cb);
        rt.submit_and_wait(cb);
        check_cos("GPU-Direct Dual-Prec B=10 (Indirect-Grouped 8-tok/4-subwarp Hot Q4K + Cold HTQ2+EoRA16)", Q_BMAX);

        darena.destroy();
    }

    // 8c. Phase 5 M1B (HTQ3-down + HTQ2-gate/up + MiLo Q4_0 EoRA(16/16/0), COLD_FMT=3u):
    //     1) Fail-closed STRIXE2 header validation (conflict, unknown flag, v1 rejection, truncated stride)
    //     2) Full Vulkan vs CPU parity across htq2_eora_moe (B=3), moe_dual_prec_direct (B=1), and
    //        indirect moe_dual_prec_grouped (B=10) with eora_a_down_bda == 0ul (skipping down EoRA completely!)
    {
        constexpr uint32_t M_D = 2048u, M_F = 512u, M_R = 16u;
        const size_t min_m1b = strix::strixe2_soa_expert_stride_bytes(M_D, M_F, /*htq3_down=*/true, /*inline_eora16=*/false, /*milo=*/true, M_R);
        const size_t stride_m1b = (min_m1b + 4095u) & ~size_t(4095u);
        CHECK(min_m1b == 1026048u && stride_m1b == 1028096u, "M1B + MiLo Q4_0 exact payload (1,026,048 B) and 4K stride (1,028,096 B)");

        auto make_hdr = [&](uint64_t flags, uint32_t ver, uint32_t stride) {
            strix::StrixExpertFileHeader h{};
            std::memcpy(h.magic, (ver == 2u) ? strix::kStrixeMagicV2 : strix::kStrixeMagicV1, 8);
            h.version = ver; h.layer_id = 0u; h.dim = M_D; h.inter_dim = M_F;
            h.n_total_experts = 256u; h.n_hot_experts = 254u; h.n_cold_experts = 2u;
            h.expert_stride_bytes = stride;
            h.cold_data_offset = strix::kStrixeHeaderPageBytes;
            h.reserved = flags;
            return h;
        };
        uint8_t page[strix::kStrixeHeaderPageBytes]{};
        const uint32_t cids[2] = {7u, 199u};
        strix::Strixe2HeaderInfo info{};
        std::string herr;

        // Valid M1B + MiLo Q4_0 header
        auto h_ok = make_hdr(strix::kStrixeFlagHtq3Down | strix::kStrixeFlagMiloQ4Eora16Gu, 2u, static_cast<uint32_t>(stride_m1b));
        CHECK(strix::write_strixe2_header_page(h_ok, cids, 2u, page, &herr), "write valid M1B+MiLo header");
        CHECK(strix::parse_strixe2_header(page, sizeof(page), info, &herr) &&
              info.is_v2_soa && info.htq3_down && info.milo_q4_eora16_gu && !info.inline_eora16,
              "parse valid M1B+MiLo header");

        // Reject conflicting FP16 EoRA16 + MiLo Q4 EoRA16
        auto h_conf = make_hdr(strix::kStrixeFlagInlineEora16 | strix::kStrixeFlagMiloQ4Eora16Gu, 2u, static_cast<uint32_t>(stride_m1b + 131072u));
        std::memcpy(page, &h_conf, sizeof(h_conf));
        CHECK(!strix::parse_strixe2_header(page, sizeof(page), info, &herr), "fail-closed reject InlineEora16 | MiloQ4Eora16Gu");

        // Reject unknown reserved flag bit
        auto h_unk = make_hdr(strix::kStrixeFlagHtq3Down | (1ULL << 15), 2u, static_cast<uint32_t>(stride_m1b));
        std::memcpy(page, &h_unk, sizeof(h_unk));
        CHECK(!strix::parse_strixe2_header(page, sizeof(page), info, &herr), "fail-closed reject unknown reserved flag");

        // Reject v1 + HTQ3-down / MiLo flags
        auto h_v1 = make_hdr(strix::kStrixeFlagHtq3Down, 1u, static_cast<uint32_t>(stride_m1b));
        std::memcpy(page, &h_v1, sizeof(h_v1));
        CHECK(!strix::parse_strixe2_header(page, sizeof(page), info, &herr), "fail-closed reject STRIXE1 v1 + HTQ3-down");

        // Reject truncated expert_stride_bytes
        auto h_trunc = make_hdr(strix::kStrixeFlagHtq3Down | strix::kStrixeFlagMiloQ4Eora16Gu, 2u, static_cast<uint32_t>(min_m1b - 1u));
        std::memcpy(page, &h_trunc, sizeof(h_trunc));
        CHECK(!strix::parse_strixe2_header(page, sizeof(page), info, &herr), "fail-closed reject truncated M1B+MiLo stride");
    }

    if (can_run_wave32_dp4a) {
        constexpr uint32_t Q_D = 2048u, Q_F = 512u, Q_R = 16u, Q_TOPK = 8u, Q_BMAX = 10u;
        const size_t base_m1b  = strix::strixe2_soa_base_stride_bytes(Q_D, Q_F, /*htq3_down=*/true);
        const size_t cold_stride = (strix::strixe2_soa_expert_stride_bytes(Q_D, Q_F, true, false, true, Q_R) + 4095u) & ~size_t(4095u);

        const size_t q4k_gate_bytes = static_cast<size_t>(Q_F) * (Q_D / 256u) * 144u;
        const size_t q4k_down_bytes = static_cast<size_t>(Q_D) * (Q_F / 256u) * 144u;
        const uint32_t slab_up_off   = static_cast<uint32_t>((q4k_gate_bytes + 255u) & ~size_t(255u));
        const uint32_t slab_down_off = static_cast<uint32_t>((slab_up_off + q4k_gate_bytes + 255u) & ~size_t(255u));
        const size_t hot_stride      = (slab_down_off + q4k_down_bytes + 255u) & ~size_t(255u);

        uint32_t mrng = 0x51A5E51Bu;
        auto rand_sym = [](uint32_t& s) -> float {
            s = s * 1664525u + 1013904223u;
            return (static_cast<float>(s & 0xFFFFu) / 32767.5f) - 1.0f;
        };
        auto fill_q4k = [&](uint8_t* dst, uint32_t rows, uint32_t cols, std::vector<float>& f32_out, float sc_val) {
            f32_out.assign(static_cast<size_t>(rows) * cols, 0.0f);
            const uint32_t nb = cols / 256u;
            const uint16_t d_fp16 = strix::f32_to_fp16(sc_val);
            const float d_real = strix::fp16_to_f32(d_fp16);
            for (uint32_t r = 0; r < rows; ++r) {
                for (uint32_t b = 0; b < nb; ++b) {
                    uint8_t* blk = dst + (static_cast<size_t>(r) * nb + b) * 144u;
                    std::memset(blk, 0, 144u);
                    std::memcpy(blk, &d_fp16, 2u);
                    blk[4] = 1; blk[5] = 1; blk[6] = 1; blk[7] = 1;
                    blk[12] = 1; blk[13] = 1; blk[14] = 1; blk[15] = 1;
                    for (uint32_t g = 0; g < 4u; ++g) {
                        for (uint32_t i = 0; i < 32u; ++i) {
                            mrng = mrng * 1664525u + 1013904223u;
                            uint8_t ql = static_cast<uint8_t>((mrng >> 16) & 7u);
                            uint8_t qh = static_cast<uint8_t>((mrng >> 20) & 7u);
                            blk[16u + g * 32u + i] = static_cast<uint8_t>((qh << 4) | ql);
                            f32_out[static_cast<size_t>(r) * cols + b * 256u + g * 64u + i]      = d_real * float(ql);
                            f32_out[static_cast<size_t>(r) * cols + b * 256u + g * 64u + 32u + i] = d_real * float(qh);
                        }
                    }
                }
            }
        };

        std::vector<uint8_t> hot_slab(hot_stride, 0u), sh_down_q4k(q4k_down_bytes, 0u);
        std::vector<float> hg_f32, hu_f32, hd_f32, shd_f32;
        fill_q4k(hot_slab.data(),                 Q_F, Q_D, hg_f32, 0.011f);
        fill_q4k(hot_slab.data() + slab_up_off,   Q_F, Q_D, hu_f32, 0.011f);
        fill_q4k(hot_slab.data() + slab_down_off, Q_D, Q_F, hd_f32, 0.014f);
        fill_q4k(sh_down_q4k.data(),              Q_D, Q_F, shd_f32, 0.009f);

        // Build M1B + MiLo Q4_0 cold expert: HTQ2 gate/up + HTQ3 down + SoA MiLo Q4_0 B_gate/B_up (NO B_down!)
        std::vector<uint8_t> cold_slab(cold_stride, 0u);
        {
            std::vector<float> row_d(Q_D), row_f(Q_F);
            const size_t g_q2  = strix::htq2_soa_q2_bytes(Q_F, Q_D);
            const size_t g_mat = strix::htq2_soa_mat_bytes(Q_F, Q_D);
            const size_t d_q3  = strix::htq3_soa_q3_bytes(Q_D, Q_F);
            for (uint32_t r = 0; r < Q_F; ++r) {
                for (uint32_t c = 0; c < Q_D; ++c) row_d[c] = rand_sym(mrng) * 0.14f;
                strix::encode_htq2_soa_row(row_d.data(), Q_D, cold_slab.data() + r * (Q_D / 4u),
                                           reinterpret_cast<uint16_t*>(cold_slab.data() + g_q2) + r * (Q_D / 64u));
                for (uint32_t c = 0; c < Q_D; ++c) row_d[c] = rand_sym(mrng) * 0.14f;
                strix::encode_htq2_soa_row(row_d.data(), Q_D, cold_slab.data() + g_mat + r * (Q_D / 4u),
                                           reinterpret_cast<uint16_t*>(cold_slab.data() + g_mat + g_q2) + r * (Q_D / 64u));
            }
            for (uint32_t r = 0; r < Q_D; ++r) {
                for (uint32_t c = 0; c < Q_F; ++c) row_f[c] = rand_sym(mrng) * 0.16f;
                strix::encode_htq3_soa_row(row_f.data(), Q_F, cold_slab.data() + 2u * g_mat + r * (Q_F / 64u) * 24u,
                                           reinterpret_cast<uint16_t*>(cold_slab.data() + 2u * g_mat + d_q3) + r * (Q_F / 64u));
            }
            uint8_t*  bg_q4 = cold_slab.data() + base_m1b;
            uint16_t* bg_sc = reinterpret_cast<uint16_t*>(bg_q4 + static_cast<size_t>(Q_F) * 8u);
            uint8_t*  bu_q4 = reinterpret_cast<uint8_t*>(bg_sc + Q_F);
            uint16_t* bu_sc = reinterpret_cast<uint16_t*>(bu_q4 + static_cast<size_t>(Q_F) * 8u);
            float tmp16[16];
            for (uint32_t r = 0; r < Q_F; ++r) {
                for (uint32_t k = 0; k < 16u; ++k) tmp16[k] = rand_sym(mrng) * 0.08f;
                strix::encode_milo_q4_row16(tmp16, bg_q4 + r * 8u, bg_sc[r]);
                for (uint32_t k = 0; k < 16u; ++k) tmp16[k] = rand_sym(mrng) * 0.08f;
                strix::encode_milo_q4_row16(tmp16, bu_q4 + r * 8u, bu_sc[r]);
            }
        }

        std::vector<float> a_in(Q_R * Q_D), x_in(Q_BMAX * Q_D), sh_act(Q_BMAX * Q_F), sh_gate(Q_BMAX);
        for (float& v : a_in)    v = rand_sym(mrng) * 0.05f;
        for (float& v : x_in)    v = rand_sym(mrng) * 0.5f;
        for (float& v : sh_act)  v = rand_sym(mrng) * 0.4f;
        for (float& v : sh_gate) v = 0.6f;

        strix::VkMegaArena marena;
        marena.init(&rt, 64ULL << 20, /*host_cached=*/true, /*device_only=*/false);
        auto b_hot  = marena.alloc_host_zeroed(hot_slab.size());
        auto b_cold = marena.alloc_host_zeroed(cold_slab.size());
        auto b_shd  = marena.alloc_host_zeroed(sh_down_q4k.size());
        auto b_ain  = marena.alloc_host_zeroed(a_in.size() * sizeof(float));
        auto b_tbl  = marena.alloc_host_zeroed(256u * sizeof(uint64_t));
        std::memcpy(b_hot.host_ptr, hot_slab.data(), hot_slab.size());
        std::memcpy(b_cold.host_ptr, cold_slab.data(), cold_slab.size());
        std::memcpy(b_shd.host_ptr, sh_down_q4k.data(), sh_down_q4k.size());
        std::memcpy(b_ain.host_ptr, a_in.data(), a_in.size() * sizeof(float));
        auto* tbl = static_cast<uint64_t*>(b_tbl.host_ptr);
        tbl[0] = b_hot.bda;
        tbl[1] = b_cold.bda | 1ULL;

        strix::Qwen4Config mcfg{};
        mcfg.d_model = static_cast<int32_t>(Q_D); mcfg.moe_ffn = static_cast<int32_t>(Q_F);
        mcfg.shared_ffn = static_cast<int32_t>(Q_F); mcfg.n_experts = 256; mcfg.top_k = static_cast<int32_t>(Q_TOPK);
        mcfg.max_batch = static_cast<int32_t>(Q_BMAX);

        strix::Qwen4Scratch msc{};
        msc.mixed            = marena.alloc_host_zeroed(Q_BMAX * Q_D * sizeof(float));
        msc.proj_out         = marena.alloc_host_zeroed(Q_BMAX * Q_D * sizeof(float));
        msc.q8_act_q         = marena.alloc_host_zeroed(Q_BMAX * Q_D);
        msc.q8_act_ds        = marena.alloc_host_zeroed(Q_BMAX * (Q_D / 32u) * 8u);
        msc.moe_act_q8_q     = marena.alloc_host_zeroed(Q_BMAX * Q_TOPK * Q_F);
        msc.moe_act_q8_ds    = marena.alloc_host_zeroed(Q_BMAX * Q_TOPK * (Q_F / 32u) * 8u);
        msc.moe_down         = marena.alloc_host_zeroed(Q_BMAX * Q_TOPK * Q_D * sizeof(float));
        msc.sh_act_f32       = marena.alloc_host_zeroed(Q_BMAX * Q_F * sizeof(float));
        msc.sh_act_q8_q      = marena.alloc_host_zeroed(Q_BMAX * Q_F);
        msc.sh_act_q8_ds     = marena.alloc_host_zeroed(Q_BMAX * (Q_F / 32u) * 8u);
        msc.sh_down          = marena.alloc_host_zeroed(Q_BMAX * Q_D * sizeof(float));
        msc.shared_gate      = marena.alloc_host_zeroed(Q_BMAX * sizeof(float));
        msc.topk_ids         = marena.alloc_host_zeroed(Q_BMAX * Q_TOPK * sizeof(uint32_t));
        msc.topk_weights     = marena.alloc_host_zeroed(Q_BMAX * Q_TOPK * sizeof(float));
        msc.topk_active_k    = marena.alloc_host_zeroed(Q_BMAX * sizeof(uint32_t));
        msc.moe_group_expert = marena.alloc_host_zeroed(256u * sizeof(uint32_t));
        msc.moe_group_start  = marena.alloc_host_zeroed(256u * sizeof(uint32_t));
        msc.moe_group_count  = marena.alloc_host_zeroed(256u * sizeof(uint32_t));
        msc.moe_sorted_pairs = marena.alloc_host_zeroed(Q_BMAX * Q_TOPK * sizeof(uint32_t));
        msc.moe_sorted_toks  = marena.alloc_host_zeroed(Q_BMAX * Q_TOPK * sizeof(uint32_t));
        msc.moe_indirect_cmd = marena.alloc_host_zeroed(64u);
        msc.htq2_x_rot       = marena.alloc_host_zeroed(Q_BMAX * Q_D * sizeof(float));
        msc.htq2_mid         = marena.alloc_host_zeroed(Q_BMAX * Q_TOPK * Q_F * sizeof(float));
        msc.htq2_partial     = marena.alloc_host_zeroed(Q_BMAX * Q_TOPK * Q_D * sizeof(float));
        msc.htq2_groups      = marena.alloc_host_zeroed(Q_BMAX * Q_TOPK * sizeof(strix::StrixExpertGroup));
        const size_t q8_max  = std::max<size_t>(Q_BMAX * Q_D, Q_BMAX * Q_TOPK * Q_F);
        const size_t q8_sc_o = (q8_max + 255u) & ~size_t(255u);
        msc.htq2_x_q8        = marena.alloc_host_zeroed(q8_sc_o + ((q8_max / 64u) * sizeof(float) + 255u));
        msc.htq2_eora_z      = marena.alloc_host_zeroed(Q_BMAX * Q_TOPK * Q_R * sizeof(float));

        std::memcpy(msc.mixed.host_ptr, x_in.data(), x_in.size() * sizeof(float));
        std::memcpy(msc.sh_act_f32.host_ptr, sh_act.data(), sh_act.size() * sizeof(float));
        std::memcpy(msc.shared_gate.host_ptr, sh_gate.data(), sh_gate.size() * sizeof(float));

        auto* tids = static_cast<uint32_t*>(msc.topk_ids.host_ptr);
        auto* twts = static_cast<float*>(msc.topk_weights.host_ptr);
        auto* tak  = static_cast<uint32_t*>(msc.topk_active_k.host_ptr);
        for (uint32_t b = 0; b < Q_BMAX; ++b) {
            tids[b * Q_TOPK + 0u] = 0u; twts[b * Q_TOPK + 0u] = 0.55f;
            tids[b * Q_TOPK + 1u] = 1u; twts[b * Q_TOPK + 1u] = 0.45f;
            tak[b] = 2u;
        }
        auto* gexp = static_cast<uint32_t*>(msc.moe_group_expert.host_ptr);
        auto* gsta = static_cast<uint32_t*>(msc.moe_group_start.host_ptr);
        auto* gcnt = static_cast<uint32_t*>(msc.moe_group_count.host_ptr);
        auto* spai = static_cast<uint32_t*>(msc.moe_sorted_pairs.host_ptr);
        auto* stok = static_cast<uint32_t*>(msc.moe_sorted_toks.host_ptr);
        auto* icmd = static_cast<uint32_t*>(msc.moe_indirect_cmd.host_ptr);
        gexp[0] = 0u; gsta[0] = 0u; gcnt[0] = Q_BMAX;
        gexp[1] = 1u; gsta[1] = Q_BMAX; gcnt[1] = Q_BMAX;
        for (uint32_t b = 0; b < Q_BMAX; ++b) {
            spai[b]          = b * Q_TOPK + 0u; stok[b]          = b;
            spai[Q_BMAX + b] = b * Q_TOPK + 1u; stok[Q_BMAX + b] = b;
        }
        icmd[0] = Q_F >> 5;        icmd[1] = 2u; icmd[2] = 1u; icmd[3] = 0u;
        icmd[4] = (Q_D + 3u) >> 2; icmd[5] = 2u; icmd[6] = 1u; icmd[7] = 0u;

        strix::Qwen4LayerWeights mlw{};
        mlw.ffn_gate_exps.type   = strix::GgmlType::Q4_K;
        mlw.ffn_up_exps.type     = strix::GgmlType::Q4_K;
        mlw.ffn_down_exps.type   = strix::GgmlType::Q4_K;
        mlw.ffn_gate_shexp.type  = strix::GgmlType::Q4_K;
        mlw.ffn_up_shexp.type    = strix::GgmlType::Q4_K;
        mlw.ffn_down_shexp.type  = strix::GgmlType::Q4_K;
        mlw.ffn_down_shexp.bda   = b_shd.bda;
        mlw.ffn_down_shexp.ne[0] = Q_F;
        mlw.ffn_down_shexp.ne[1] = Q_D;
        mlw.slab_up_off              = slab_up_off;
        mlw.slab_down_off            = slab_down_off;
        mlw.dual_prec_bda_table      = b_tbl.bda;
        mlw.strixe2_expert_stride    = cold_stride;
        mlw.strixe2_htq3_down        = true;
        mlw.strixe2_milo_q4_eora16_gu = true;
        mlw.eora_a_in_bda            = b_ain.bda;
        mlw.eora_a_down_bda          = 0ul; // Explicitly 0ul — proves down EoRA is completely skipped!

        std::vector<float> ref_dp(Q_BMAX * Q_D, 0.0f), ref_cold_only(3u * Q_D, 0.0f), mid_tmp;
        for (uint32_t b = 0; b < Q_BMAX; ++b) {
            const float* xb = x_in.data() + b * Q_D;
            float* yb = ref_dp.data() + b * Q_D;
            const float* sb = sh_act.data() + b * Q_F;
            for (uint32_t r = 0; r < Q_D; ++r) {
                float acc = 0.0f;
                for (uint32_t c = 0; c < Q_F; ++c) acc += shd_f32[static_cast<size_t>(r) * Q_F + c] * sb[c];
                yb[r] += sh_gate[b] * acc;
            }
            std::vector<float> hmid(Q_F, 0.0f);
            for (uint32_t r = 0; r < Q_F; ++r) {
                float g = 0.0f, u = 0.0f;
                for (uint32_t c = 0; c < Q_D; ++c) {
                    g += hg_f32[static_cast<size_t>(r) * Q_D + c] * xb[c];
                    u += hu_f32[static_cast<size_t>(r) * Q_D + c] * xb[c];
                }
                hmid[r] = (g / (1.0f + std::exp(-g))) * u;
            }
            for (uint32_t r = 0; r < Q_D; ++r) {
                float acc = 0.0f;
                for (uint32_t c = 0; c < Q_F; ++c) acc += hd_f32[static_cast<size_t>(r) * Q_F + c] * hmid[c];
                yb[r] += 0.55f * acc;
            }
            std::vector<float> xw(Q_D);
            strix::wht64_vector(xb, xw.data(), Q_D);
            strix::strixe2_soa_m1b_expert_forward_cpu(cold_slab.data(), Q_D, Q_F, true, false, true,
                                                      xb, xw.data(), a_in.data(), nullptr, 0.45f, 1e30f, yb, mid_tmp);
            if (b < 3u) {
                strix::strixe2_soa_m1b_expert_forward_cpu(cold_slab.data(), Q_D, Q_F, true, false, true,
                                                          xb, xw.data(), a_in.data(), nullptr, 0.45f, 1e30f,
                                                          ref_cold_only.data() + b * Q_D, mid_tmp);
            }
        }

        auto check_m1b_cos = [&](const char* label, const float* ref, uint32_t B_run) {
            const float* gpu = static_cast<const float*>(msc.proj_out.host_ptr);
            double dot = 0.0, na = 0.0, nb2 = 0.0;
            bool fin = true;
            for (size_t i = 0; i < static_cast<size_t>(B_run) * Q_D; ++i) {
                if (!std::isfinite(gpu[i])) fin = false;
                dot += static_cast<double>(gpu[i]) * static_cast<double>(ref[i]);
                na  += static_cast<double>(gpu[i]) * static_cast<double>(gpu[i]);
                nb2 += static_cast<double>(ref[i]) * static_cast<double>(ref[i]);
            }
            const double cs = dot / (std::sqrt(na) * std::sqrt(nb2) + 1e-18);
            std::printf("  [parity] %s Vulkan vs CPU: cos=%.6f finite=%d\n", label, cs, fin ? 1 : 0);
            CHECK(fin && cs >= 0.9990, label);
        };

        // 1) Direct slab path (htq2_eora_moe.spv COLD_FMT=3u, B=3)
        auto* hgrps = static_cast<strix::StrixExpertGroup*>(msc.htq2_groups.host_ptr);
        std::memset(hgrps, 0, sizeof(strix::StrixExpertGroup));
        hgrps[0].expert_id = 1u; hgrps[0].count = 3u;
        hgrps[0]._pad0 = static_cast<uint32_t>(b_cold.bda & 0xFFFFFFFFull);
        hgrps[0]._pad1 = static_cast<uint32_t>(b_cold.bda >> 32);
        for (uint32_t b = 0; b < 3u; ++b) {
            hgrps[0].pair_idx[b] = b * Q_TOPK + 1u;
            hgrps[0].tok_idx[b]  = b;
            hgrps[0].weight[b]   = 0.45f;
        }
        std::memset(msc.proj_out.host_ptr, 0, 3u * Q_D * sizeof(float));
        rt.begin_cmd(cb, true);
        rt.cmd_barrier_transfer_to_compute(cb);
        vk.cmd_htq2_slab_dispatch(cb, mlw, msc, mcfg, 3u, 1u, 3u, /*accumulate_into_proj_out=*/false, 1e30f);
        rt.cmd_barrier_host_read(cb);
        rt.end_cmd(cb);
        rt.submit_and_wait(cb);
        check_m1b_cos("M1B+MiLo Q4_0 Slab (htq2_eora_moe COLD_FMT=3, B=3, HTQ3-down)", ref_cold_only.data(), 3u);

        // 2) GPU-Direct B=1 (moe_dual_prec_direct.spv COLD_FMT=3u)
        std::memset(msc.proj_out.host_ptr, 0, Q_BMAX * Q_D * sizeof(float));
        rt.begin_cmd(cb, true);
        rt.cmd_barrier_transfer_to_compute(cb);
        vk.cmd_moe_dual_prec_direct(cb, mlw, msc, mcfg, /*batch=*/1u, /*router_already_q8=*/false);
        rt.cmd_barrier_host_read(cb);
        rt.end_cmd(cb);
        rt.submit_and_wait(cb);
        check_m1b_cos("GPU-Direct M1B+MiLo B=1 (Hot Q4K + Cold HTQ3-down + MiLo Q4_0 EoRA)", ref_dp.data(), 1u);

        // 3) GPU-Direct Indirect Grouped B=10 (moe_dual_prec_grouped.spv COLD_FMT=3u)
        std::memset(msc.proj_out.host_ptr, 0, Q_BMAX * Q_D * sizeof(float));
        rt.begin_cmd(cb, true);
        rt.cmd_barrier_transfer_to_compute(cb);
        vk.cmd_linear(cb, mlw.ffn_down_shexp, msc.sh_act_f32.bda, msc.sh_act_q8_q.bda, msc.sh_act_q8_ds.bda, msc.sh_down.bda, Q_BMAX, false);
        rt.cmd_barrier_compute(cb);
        vk.cmd_moe_dual_prec_direct(cb, mlw, msc, mcfg, /*batch=*/Q_BMAX, /*router_already_q8=*/false);
        rt.cmd_barrier_host_read(cb);
        rt.end_cmd(cb);
        rt.submit_and_wait(cb);
        check_m1b_cos("GPU-Direct M1B+MiLo B=10 (Indirect-Grouped HTQ3-down + MiLo Q4_0 EoRA)", ref_dp.data(), Q_BMAX);

        marena.destroy();
    }

    // 9. Phase 4 Fused HC Combine+RMSNorm & Small-N Q8_0 Split-K WMMA (16x16x128) Parity
    {
        constexpr uint32_t HC_B = 5u, HC_C = 4u, HC_D = 2048u, HC_STRIDE = 260u, HC_INJ_OFF = 256u;
        strix::VkMegaArena harena;
        harena.init(&rt, 32ULL << 20, /*host_cached=*/true, /*device_only=*/false);
        auto b_res  = harena.alloc_host_zeroed(HC_B * HC_C * HC_D * sizeof(float));
        auto b_out  = harena.alloc_host_zeroed(HC_B * HC_D * sizeof(float));
        auto b_inj  = harena.alloc_host_zeroed(HC_B * HC_STRIDE * sizeof(float));
        auto b_wn   = harena.alloc_host_zeroed(HC_C * HC_D * sizeof(float));
        auto b_xn   = harena.alloc_host_zeroed(HC_B * HC_C * HC_D * sizeof(float));

        uint32_t hrng = 0x91A42026u;
        auto rf = [&]() -> float {
            hrng = hrng * 1664525u + 1013904223u;
            return (static_cast<float>(hrng & 0xFFFFu) / 32767.5f) - 1.0f;
        };
        auto* p_res = static_cast<float*>(b_res.host_ptr);
        auto* p_out = static_cast<float*>(b_out.host_ptr);
        auto* p_inj = static_cast<float*>(b_inj.host_ptr);
        auto* p_wn  = static_cast<float*>(b_wn.host_ptr);
        std::vector<float> ref_res(HC_B * HC_C * HC_D), ref_xn(HC_B * HC_C * HC_D);
        for (size_t i = 0; i < ref_res.size(); ++i) { p_res[i] = rf() * 2.0f; ref_res[i] = p_res[i]; }
        for (size_t i = 0; i < HC_B * HC_D; ++i) p_out[i] = rf() * 1.5f;
        for (size_t i = 0; i < HC_B * HC_STRIDE; ++i) p_inj[i] = rf() * 0.8f;
        for (size_t i = 0; i < HC_C * HC_D; ++i) p_wn[i] = 0.5f + rf() * 0.5f;

        const float eps = 1e-6f;
        for (uint32_t b = 0; b < HC_B; ++b) {
            for (uint32_t c = 0; c < HC_C; ++c) {
                const float inj = p_inj[b * HC_STRIDE + HC_INJ_OFF + c];
                const float sc  = 2.0f / (1.0f + std::exp(-inj));
                double ss = 0.0;
                const size_t base = (static_cast<size_t>(b) * HC_C + c) * HC_D;
                for (uint32_t d = 0; d < HC_D; ++d) {
                    const float v = ref_res[base + d] + sc * p_out[b * HC_D + d];
                    ref_res[base + d] = v;
                    ss += static_cast<double>(v) * static_cast<double>(v);
                }
                const float inv_rms = 1.0f / std::sqrt(static_cast<float>(ss / HC_D) + eps);
                for (uint32_t d = 0; d < HC_D; ++d) {
                    ref_xn[base + d] = ref_res[base + d] * inv_rms * p_wn[c * HC_D + d];
                }
            }
        }

        rt.begin_cmd(cb, true);
        rt.cmd_barrier_transfer_to_compute(cb);
        vk.cmd_hc_combine(cb, b_res.bda, b_out.bda, b_inj.bda, HC_INJ_OFF, HC_STRIDE,
                          HC_D, HC_C, HC_B, b_wn.bda, b_xn.bda, eps);
        rt.cmd_barrier_host_read(cb);
        rt.end_cmd(cb);
        rt.submit_and_wait(cb);

        double max_res_err = 0.0, max_xn_err = 0.0;
        const auto* g_xn = static_cast<const float*>(b_xn.host_ptr);
        for (size_t i = 0; i < ref_res.size(); ++i) {
            max_res_err = std::max(max_res_err, std::abs(static_cast<double>(p_res[i]) - ref_res[i]));
            max_xn_err  = std::max(max_xn_err,  std::abs(static_cast<double>(g_xn[i])  - ref_xn[i]));
        }
        std::printf("  [parity] Fused HC Combine+RMSNorm (B=5, hc=4, D=2048): maxResErr=%.3e maxXnErr=%.3e\n",
                    max_res_err, max_xn_err);
        CHECK(max_res_err < 1e-5 && max_xn_err < 1e-5, "Fused HC Combine+RMSNorm exact parity (<1e-5)");

        // 9b. Small-N Q8_0 Split-K WMMA (K=4096, N=260, B=5 and B=20) when coop_matrix_f16 is available
        if (rt.caps().has_coop_matrix_f16) {
            constexpr uint32_t WK = 4096u, WN = 260u, WB = 20u;
            const uint32_t nb32 = WK / 32u;
            auto b_w = harena.alloc_host_zeroed(static_cast<size_t>(WN) * nb32 * 34u);
            auto b_x = harena.alloc_host_zeroed(static_cast<size_t>(WB) * WK * sizeof(float));
            auto b_y = harena.alloc_host_zeroed(static_cast<size_t>(WB) * WN * sizeof(float));
            auto* pw = static_cast<uint8_t*>(b_w.host_ptr);
            auto* px = static_cast<float*>(b_x.host_ptr);
            std::vector<float> w_f32(static_cast<size_t>(WN) * WK);
            for (uint32_t r = 0; r < WN; ++r) {
                for (uint32_t b = 0; b < nb32; ++b) {
                    uint8_t* blk = pw + (static_cast<size_t>(r) * nb32 + b) * 34u;
                    const uint16_t d16 = strix::f32_to_fp16(0.01f * (1.0f + 0.3f * rf()));
                    const float df = strix::fp16_to_f32(d16);
                    std::memcpy(blk, &d16, 2u);
                    auto* qs = reinterpret_cast<int8_t*>(blk + 2u);
                    for (uint32_t j = 0; j < 32u; ++j) {
                        hrng = hrng * 1664525u + 1013904223u;
                        qs[j] = static_cast<int8_t>(static_cast<int>((hrng >> 16) & 63u) - 32);
                        w_f32[static_cast<size_t>(r) * WK + b * 32u + j] = df * static_cast<float>(qs[j]);
                    }
                }
            }
            for (size_t i = 0; i < static_cast<size_t>(WB) * WK; ++i) px[i] = rf() * 0.5f;

            strix::TensorRef tw{};
            tw.bda = b_w.bda; tw.type = strix::GgmlType::Q8_0; tw.ne[0] = WK; tw.ne[1] = WN;

            for (uint32_t b_run : {5u, 20u}) {
                std::memset(b_y.host_ptr, 0, static_cast<size_t>(b_run) * WN * sizeof(float));
                rt.begin_cmd(cb, true);
                rt.cmd_barrier_transfer_to_compute(cb);
                vk.cmd_linear(cb, tw, b_x.bda, 0ul, 0ul, b_y.bda, b_run, false);
                rt.cmd_barrier_host_read(cb);
                rt.end_cmd(cb);
                rt.submit_and_wait(cb);

                const auto* gy = static_cast<const float*>(b_y.host_ptr);
                double dot = 0.0, na = 0.0, nb2 = 0.0;
                bool fin = true;
                for (uint32_t bi = 0; bi < b_run; ++bi) {
                    for (uint32_t r = 0; r < WN; ++r) {
                        double ref = 0.0;
                        const float* xr = px + static_cast<size_t>(bi) * WK;
                        const float* wr = w_f32.data() + static_cast<size_t>(r) * WK;
                        for (uint32_t k = 0; k < WK; ++k) ref += static_cast<double>(xr[k]) * wr[k];
                        const double g = gy[static_cast<size_t>(bi) * WN + r];
                        if (!std::isfinite(g)) fin = false;
                        dot += g * ref; na += g * g; nb2 += ref * ref;
                    }
                }
                const double cs = dot / (std::sqrt(na) * std::sqrt(nb2) + 1e-18);
                std::printf("  [parity] Small-N Q8_0 Split-K WMMA (K=4096, N=260, B=%u): cos=%.6f finite=%d\n",
                            b_run, cs, fin ? 1 : 0);
                CHECK(fin && cs >= 0.9998, "Small-N Q8_0 Split-K WMMA parity >= 0.9998");
            }

            // 9c. Coalesced 16x64x128 FP16 WMMA LM Head + Fused Chunk Extrema (K=2048, V=256, B=5)
            {
                constexpr uint32_t LK = 2048u, LV = 256u, LB = 5u;
                const uint32_t lnb32 = LK / 32u;
                const uint32_t n_chunks = (LV + 63u) / 64u;
                auto b_lw = harena.alloc_host_zeroed(static_cast<size_t>(LV) * lnb32 * 34u);
                auto b_lx = harena.alloc_host_zeroed(static_cast<size_t>(LB) * LK * sizeof(float));
                auto* plw = static_cast<uint8_t*>(b_lw.host_ptr);
                auto* plx = static_cast<float*>(b_lx.host_ptr);
                std::vector<float> lw_f32(static_cast<size_t>(LV) * LK);
                for (uint32_t r = 0; r < LV; ++r) {
                    for (uint32_t b = 0; b < lnb32; ++b) {
                        uint8_t* blk = plw + (static_cast<size_t>(r) * lnb32 + b) * 34u;
                        const uint16_t d16 = strix::f32_to_fp16(0.015f * (1.0f + 0.4f * rf()));
                        const float df = strix::fp16_to_f32(d16);
                        std::memcpy(blk, &d16, 2u);
                        auto* qs = reinterpret_cast<int8_t*>(blk + 2u);
                        for (uint32_t j = 0; j < 32u; ++j) {
                            hrng = hrng * 1664525u + 1013904223u;
                            qs[j] = static_cast<int8_t>(static_cast<int>((hrng >> 16) & 63u) - 32);
                            lw_f32[static_cast<size_t>(r) * LK + b * 32u + j] = df * static_cast<float>(qs[j]);
                        }
                    }
                }
                for (size_t i = 0; i < static_cast<size_t>(LB) * LK; ++i) plx[i] = rf() * 0.5f;

                strix::Qwen4Config lcfg{};
                lcfg.d_model = LK;
                lcfg.vocab_size = LV;
                lcfg.max_verify_k = 8;
                strix::Qwen4Scratch lsc{};
                lsc.final_hidden   = b_lx;
                lsc.logits         = harena.alloc_host_zeroed(static_cast<size_t>(LB) * LV * sizeof(float));
                lsc.lm_extrema_vals = harena.alloc_host_zeroed(static_cast<size_t>(LB) * n_chunks * sizeof(float));
                lsc.lm_extrema_ids  = harena.alloc_host_zeroed(static_cast<size_t>(LB) * n_chunks * sizeof(uint32_t));
                lsc.argmax_out     = harena.alloc_host_zeroed(static_cast<size_t>(LB) * sizeof(uint32_t));
                lsc.argmax_val     = harena.alloc_host_zeroed(static_cast<size_t>(LB) * sizeof(float));
                strix::TensorRef ltw{};
                ltw.bda = b_lw.bda; ltw.type = strix::GgmlType::Q8_0; ltw.ne[0] = LK; ltw.ne[1] = LV;

                rt.begin_cmd(cb, true);
                rt.cmd_barrier_transfer_to_compute(cb);
                vk.cmd_lm_head_and_argmax(cb, ltw, lsc, lcfg, LB);
                rt.cmd_barrier_host_read(cb);
                rt.end_cmd(cb);
                rt.submit_and_wait(cb);

                const auto* glog = static_cast<const float*>(lsc.logits.host_ptr);
                const auto* gids = static_cast<const uint32_t*>(lsc.argmax_out.host_ptr);
                const auto* gval = static_cast<const float*>(lsc.argmax_val.host_ptr);
                double dot = 0.0, na = 0.0, nb2 = 0.0;
                bool fin = true, argmax_ok = true;
                for (uint32_t bi = 0; bi < LB; ++bi) {
                    double best_v = -1e30;
                    uint32_t best_i = 0u;
                    for (uint32_t r = 0; r < LV; ++r) {
                        double ref = 0.0;
                        const float* xr = plx + static_cast<size_t>(bi) * LK;
                        const float* wr = lw_f32.data() + static_cast<size_t>(r) * LK;
                        for (uint32_t k = 0; k < LK; ++k) ref += static_cast<double>(xr[k]) * wr[k];
                        const double g = glog[static_cast<size_t>(bi) * LV + r];
                        if (!std::isfinite(g)) fin = false;
                        dot += g * ref; na += g * g; nb2 += ref * ref;
                        if (g > best_v) { best_v = g; best_i = r; }
                    }
                    if (gids[bi] != best_i || std::abs(static_cast<double>(gval[bi]) - best_v) > 1e-5) {
                        argmax_ok = false;
                    }
                }
                const double cs = dot / (std::sqrt(na) * std::sqrt(nb2) + 1e-18);
                std::printf("  [parity] Coalesced 16x64x128 Q8_0 WMMA LM Head + Fused Extrema (K=2048, V=256, B=5): cos=%.6f argmaxOk=%d finite=%d\n",
                            cs, argmax_ok ? 1 : 0, fin ? 1 : 0);
                CHECK(fin && argmax_ok && cs >= 0.9998, "Coalesced 16x64x128 Q8_0 WMMA LM Head + Extrema parity");
            }
        }
        harena.destroy();
    }

    rt.free_command_buffer(cb);
    vk.destroy();
    rt.destroy();
}

} // namespace

int main() {
    run_vulkan_htq2_slab_parity_suite();
    if (g_failures == 0) {
        std::printf("[PASS] test_flatquant_htq2_vk: all Vulkan FlatQuant + STRIXE2 HTQ2 slab parity tests passed!\n");
        return 0;
    }
    std::fprintf(stderr, "[FAIL] test_flatquant_htq2_vk: %d failure(s)\n", g_failures);
    return 1;
}
