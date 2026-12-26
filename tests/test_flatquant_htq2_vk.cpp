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
