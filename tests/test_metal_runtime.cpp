#include "metal_runtime.h"
#include "strix/expert_memory_manager.h"
#include "strix/htq2_format.h"
#include "strix/speculative_drafter.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {

int g_failures = 0;

#define EXPECT_TRUE(cond, msg)                                                              \
    do {                                                                                    \
        if (!(cond)) {                                                                      \
            std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, (msg));          \
            ++g_failures;                                                                   \
        }                                                                                   \
    } while (0)

double cosine_sim(const float* a, const float* b, size_t n) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < n; ++i) {
        dot += static_cast<double>(a[i]) * b[i];
        na  += static_cast<double>(a[i]) * a[i];
        nb  += static_cast<double>(b[i]) * b[i];
    }
    const double den = std::sqrt(na) * std::sqrt(nb);
    return den > 0.0 ? (dot / den) : 0.0;
}

bool all_finite(const float* a, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        if (!std::isfinite(a[i])) return false;
    }
    return true;
}

float gelu_tanh_ref(float g) {
    const float z = -1.5957691216f * g * (1.0f + 0.044715f * g * g);
    if (z > 15.0f) return 0.0f;
    if (z < -15.0f) return g;
    return g / (1.0f + std::exp(z));
}

struct GegluParams {
    uint32_t dim;
    uint32_t batch;
    uint32_t mode;
    uint32_t _pad;
};

struct GemvF32Params {
    uint32_t K;
    uint32_t N;
    uint32_t B;
    uint32_t flags;
};

struct GqaTreeAttnParams {
    uint32_t n_heads;
    uint32_t n_kv_heads;
    uint32_t head_dim;
    uint32_t max_seq_len;
    uint32_t start_pos;
    uint32_t n_nodes;
    uint32_t sliding_window;
    uint32_t flags;
    float    attn_scale;
    float    softcap;
    uint32_t ancestor_mask[16];
};

} // namespace

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);

    strix::MetalRuntime rt;
    std::string err;
    EXPECT_TRUE(strix::MetalRuntime::is_available(), "MetalRuntime::is_available()");
    if (!rt.init(0, &err)) {
        std::fprintf(stderr, "[FAIL] MetalRuntime::init failed: %s\n", err.c_str());
        return 1;
    }

    const auto& caps = rt.caps();
    std::printf("[METAL] Device=%s | UMA=%d | Apple11=%d | Metal3=%d | Metal4=%d | SIMD=%u | MaxTG=%u | MaxTGMem=%u | PhysGiB=%.2f | RecWorkGiB=%.2f\n",
                caps.device_name.c_str(),
                caps.has_unified_memory ? 1 : 0,
                caps.supports_apple11 ? 1 : 0,
                caps.supports_metal3 ? 1 : 0,
                caps.supports_metal4 ? 1 : 0,
                caps.thread_execution_width,
                caps.max_threads_per_threadgroup,
                caps.max_threadgroup_memory_length,
                static_cast<double>(caps.physical_memory_bytes) / (1024.0 * 1024.0 * 1024.0),
                static_cast<double>(caps.recommended_max_working_set_size) / (1024.0 * 1024.0 * 1024.0));
    EXPECT_TRUE(caps.has_unified_memory, "Apple Silicon UMA reported");
    EXPECT_TRUE(caps.thread_execution_width == 32u, "Apple Silicon simdgroup width == 32");
    EXPECT_TRUE(caps.max_threadgroup_memory_length >= 32768u, "Threadgroup memory >= 32 KiB");

    // 1. Runtime-compile ALL .metal shaders in STRIX_DEFAULT_METAL_SHADER_DIR via newLibraryWithSource:options:error:
    const std::string shader_dir = STRIX_DEFAULT_METAL_SHADER_DIR;
    int metal_files = 0;
    std::vector<std::pair<std::string, std::string>> lib_kernels;
    for (const auto& entry : fs::directory_iterator(shader_dir)) {
        if (entry.path().extension() != ".metal") continue;
        const std::string stem = entry.path().stem().string();
        std::string lerr;
        const bool ok = rt.load_library_from_source_file(entry.path().string(), stem, &lerr);
        if (!ok) {
            std::fprintf(stderr, "[FAIL] compile %s: %s\n", entry.path().filename().string().c_str(), lerr.c_str());
        }
        EXPECT_TRUE(ok, (std::string("runtime compile ") + stem + ".metal").c_str());
        if (ok) {
            ++metal_files;
            if (stem == "nemotron_h_mamba2") {
                lib_kernels.emplace_back(stem, "nemotron_h_conv1d_silu");
                lib_kernels.emplace_back(stem, "nemotron_h_ssm_scan_gate");
                lib_kernels.emplace_back(stem, "nemotron_h_group_rmsnorm");
                lib_kernels.emplace_back(stem, "nemotron_h_conv1d_silu_verify");
                lib_kernels.emplace_back(stem, "nemotron_h_ssm_scan_gate_verify");
                lib_kernels.emplace_back(stem, "nemotron_h_mamba2_commit_conv");
                lib_kernels.emplace_back(stem, "nemotron_h_mamba2_commit_ssm");
            } else if (stem == "nemotron_h_moe") {
                lib_kernels.emplace_back(stem, "nemotron_h_router_topk");
                lib_kernels.emplace_back(stem, "nemotron_h_moe_up_relu2_q5_0");
                lib_kernels.emplace_back(stem, "nemotron_h_moe_down_combine_q5_0");
            } else if (stem == "nemotron_h_ops") {
                lib_kernels.emplace_back(stem, "nemotron_h_rmsnorm");
                lib_kernels.emplace_back(stem, "nemotron_h_kv_write");
                lib_kernels.emplace_back(stem, "nemotron_h_nope_attn");
                lib_kernels.emplace_back(stem, "nemotron_h_argmax");
            } else if (stem == "turboquant_lean_attn") {
                lib_kernels.emplace_back(stem, "gemma4_lean_attn_streamk");
                lib_kernels.emplace_back(stem, "gemma4_lean_attn_merge");
                lib_kernels.emplace_back(stem, "turboquant_kv_encode");
                lib_kernels.emplace_back(stem, "turboquant_kv_commit");
                lib_kernels.emplace_back(stem, "turboquant_attn_streamk");
                lib_kernels.emplace_back(stem, "horizonkv_tq_sparse_streamk");
                lib_kernels.emplace_back(stem, "horizonkv_bbox_score_blocks");
            } else if (stem == "gemm_kquant") {
                lib_kernels.emplace_back(stem, "gemm_q4_k_sg");
                lib_kernels.emplace_back(stem, "gemm_q6_k_sg");
                if (caps.supports_tensor_ops) {
                    lib_kernels.emplace_back(stem, "gemm_q4_k_16x64_h");
                    lib_kernels.emplace_back(stem, "gemm_q4_k_32x64_h");
                    lib_kernels.emplace_back(stem, "gemm_q4_k_64x64_h");
                    lib_kernels.emplace_back(stem, "gemm_q4_k_128x64_h");
                    lib_kernels.emplace_back(stem, "gemm_q5_k_64x64_h");
                    lib_kernels.emplace_back(stem, "gemm_q6_k_16x64_h");
                    lib_kernels.emplace_back(stem, "gemm_q6_k_32x64_h");
                    lib_kernels.emplace_back(stem, "gemm_q6_k_64x64_h");
                    lib_kernels.emplace_back(stem, "gemm_q6_k_128x64_h");
                }
            } else if (stem == "dense_gqa_ops") {
                lib_kernels.emplace_back(stem, "dense_gqa_rmsnorm");
                lib_kernels.emplace_back(stem, "dense_gqa_qk_norm_rope");
                lib_kernels.emplace_back(stem, "dense_gqa_rope_table");
                lib_kernels.emplace_back(stem, "dense_gqa_act_glu");
                lib_kernels.emplace_back(stem, "dense_gqa_elem");
                lib_kernels.emplace_back(stem, "dense_gqa_kv_scatter");
                lib_kernels.emplace_back(stem, "dense_gqa_argmax");
                lib_kernels.emplace_back(stem, "dense_gqa_embed_lookup");
                lib_kernels.emplace_back(stem, "dense_gqa_sigmoid_mul");
                lib_kernels.emplace_back(stem, "dense_gqa_bias_add");
            } else if (stem == "strixe2_htq2_gemv") {
                lib_kernels.emplace_back(stem, "wht64_transform_f32");
                lib_kernels.emplace_back(stem, "strixe2_htq2_gemv");
                lib_kernels.emplace_back(stem, "strixe2_htq2_moe_swiglu");
                lib_kernels.emplace_back(stem, "strixe2_htq2_moe_down");
                lib_kernels.emplace_back(stem, "strixe2_htq2_gemma4_geglu_grouped");
                lib_kernels.emplace_back(stem, "strixe2_htq2_gemma4_down_grouped");
            } else {
                lib_kernels.emplace_back(stem, stem);
                if (stem == "gemma4_moe") {
                    lib_kernels.emplace_back(stem, "gemma4_moe_group_experts");
                    lib_kernels.emplace_back(stem, "gemma4_moe_group_experts_budgeted");
                    lib_kernels.emplace_back(stem, "gemma4_moe_gemv_q4_0");
                    lib_kernels.emplace_back(stem, "gemma4_moe_gemv_q4_0_grouped");
                }
                if (stem == "gemma4_attn") {
                    lib_kernels.emplace_back(stem, "gemma4_flash_attn_prefill");
                    if (caps.supports_tensor_ops) {
                        lib_kernels.emplace_back(stem, "gemma4_flash_attn_tensor_d64");
                        lib_kernels.emplace_back(stem, "gemma4_flash_attn_tensor_d128");
                        lib_kernels.emplace_back(stem, "gemma4_flash_attn_tensor_d256");
                        lib_kernels.emplace_back(stem, "gemma4_flash_attn_tensor_d512");
                    }
                }
                if (stem == "gemm_q4_0") {
                    lib_kernels.emplace_back(stem, "gemm_q4_0_64x64");
                    if (caps.supports_tensor_ops) {
                        lib_kernels.emplace_back(stem, "gemm_q4_0_128x64");
                    }
                }
                if (stem == "gemv_f16" && caps.supports_tensor_ops) {
                    lib_kernels.emplace_back(stem, "gemm_f16_64x64");
                }
                if (stem == "gemv_q5_0")   lib_kernels.emplace_back(stem, "gemm_q5_0");
                if (stem == "gemv_q4_k")   lib_kernels.emplace_back(stem, "gemv_q4_k_4r_b1");
            }
        }
    }
    std::printf("[METAL] Runtime-compiled %d .metal shader files from %s\n", metal_files, shader_dir.c_str());
    EXPECT_TRUE(metal_files >= 15, "compiled all .metal shaders (>= 15)");

    // Build compute pipeline for every compiled shader and verify static threadgroup memory <= 32 KiB
    for (const auto& [lib, fn] : lib_kernels) {
        std::string perr;
        auto pipe = rt.create_pipeline(fn, lib, {}, &perr);
        if (!pipe.valid()) {
            std::fprintf(stderr, "[FAIL] create_pipeline(%s): %s\n", fn.c_str(), perr.c_str());
        }
        EXPECT_TRUE(pipe.valid(), (std::string("pipeline valid: ") + fn).c_str());
        if (pipe.valid()) {
            std::printf("  [PIPE] %-22s simd=%u max_threads=%u static_tg=%u B\n",
                        fn.c_str(),
                        pipe.thread_execution_width,
                        pipe.max_total_threads_per_threadgroup,
                        pipe.static_threadgroup_memory_length);
            EXPECT_TRUE(pipe.static_threadgroup_memory_length <= 32768u,
                        (std::string("static threadgroup <= 32 KiB: ") + fn).c_str());
            rt.destroy_pipeline(pipe);
        }
    }

    // 2. Live GPU parity: geglu (split mode=0)
    {
        auto p_geglu = rt.create_pipeline("geglu", "geglu", {}, &err);
        EXPECT_TRUE(p_geglu.valid(), "create geglu pipeline");
        constexpr uint32_t kDim = 256, kBatch = 4, kTotal = kDim * kBatch;
        auto b_g = rt.alloc_buffer(kTotal * sizeof(float));
        auto b_u = rt.alloc_buffer(kTotal * sizeof(float));
        auto b_d = rt.alloc_buffer(kTotal * sizeof(float));
        float* gp = static_cast<float*>(b_g.host_ptr);
        float* up = static_cast<float*>(b_u.host_ptr);
        float* dp = static_cast<float*>(b_d.host_ptr);
        for (uint32_t i = 0; i < kTotal; ++i) {
            gp[i] = std::sin(static_cast<float>(i) * 0.13f) * 3.0f;
            up[i] = std::cos(static_cast<float>(i) * 0.07f) * 2.0f;
            dp[i] = 0.0f;
        }
        GegluParams pc{kDim, kBatch, 0u, 0u};
        void* cb = rt.begin_step_command_buffer();
        void* enc = rt.begin_compute_encoder(cb);
        rt.encoder_set_pipeline(enc, p_geglu);
        rt.encoder_set_bytes(enc, &pc, sizeof(pc), 0, cb);
        rt.encoder_set_buffer(enc, &b_g, 0, 1);
        rt.encoder_set_buffer(enc, &b_u, 0, 2);
        rt.encoder_set_buffer(enc, &b_d, 0, 3);
        rt.encoder_dispatch_threads(enc, kTotal, 1, 1, 256, 1, 1);
        rt.end_encoder(enc);
        const double ms = rt.commit_and_wait(cb);

        std::vector<float> ref(kTotal);
        float max_abs = 0.0f;
        for (uint32_t i = 0; i < kTotal; ++i) {
            ref[i] = gelu_tanh_ref(gp[i]) * up[i];
            max_abs = std::max(max_abs, std::fabs(dp[i] - ref[i]));
        }
        const double cos = cosine_sim(dp, ref.data(), kTotal);
        std::printf("[PARITY] geglu: %.3f ms | finite=%d | maxAbsErr=%.3e | cosSim=%.6f\n",
                    ms, all_finite(dp, kTotal) ? 1 : 0, max_abs, cos);
        EXPECT_TRUE(all_finite(dp, kTotal) && max_abs <= 1e-4f && cos >= 0.9999, "geglu parity");

        rt.free_buffer(b_g);
        rt.free_buffer(b_u);
        rt.free_buffer(b_d);
        rt.destroy_pipeline(p_geglu);
    }

    // 3. Live GPU parity: gemv_f32 (B=2, K=256, N=64)
    {
        auto p_gemv = rt.create_pipeline("gemv_f32", "gemv_f32", {}, &err);
        EXPECT_TRUE(p_gemv.valid(), "create gemv_f32 pipeline");
        constexpr uint32_t kK = 256, kN = 64, kB = 2;
        auto b_w = rt.alloc_buffer(static_cast<size_t>(kN) * kK * sizeof(float));
        auto b_x = rt.alloc_buffer(static_cast<size_t>(kB) * kK * sizeof(float));
        auto b_y = rt.alloc_buffer(static_cast<size_t>(kB) * kN * sizeof(float));
        float* wp = static_cast<float*>(b_w.host_ptr);
        float* xp = static_cast<float*>(b_x.host_ptr);
        float* yp = static_cast<float*>(b_y.host_ptr);
        for (uint32_t i = 0; i < kN * kK; ++i) wp[i] = std::sin(static_cast<float>(i) * 0.031f) * 0.25f;
        for (uint32_t i = 0; i < kB * kK; ++i) xp[i] = std::cos(static_cast<float>(i) * 0.071f) * 0.75f;
        std::memset(yp, 0, b_y.size);

        GemvF32Params pc{kK, kN, kB, 0u};
        void* cb = rt.begin_step_command_buffer();
        void* enc = rt.begin_compute_encoder(cb);
        rt.encoder_set_pipeline(enc, p_gemv);
        rt.encoder_set_bytes(enc, &pc, sizeof(pc), 0, cb);
        rt.encoder_set_buffer(enc, &b_w, 0, 1);
        rt.encoder_set_buffer(enc, &b_x, 0, 2);
        rt.encoder_set_buffer(enc, &b_y, 0, 3);
        rt.encoder_dispatch_threadgroups(enc, (kN + 1u) / 2u, 1, 1, 64, 1, 1);
        rt.end_encoder(enc);
        const double ms = rt.commit_and_wait(cb);

        std::vector<float> ref(kB * kN, 0.0f);
        float max_abs = 0.0f;
        for (uint32_t bi = 0; bi < kB; ++bi) {
            for (uint32_t n = 0; n < kN; ++n) {
                double acc = 0.0;
                for (uint32_t k = 0; k < kK; ++k) acc += static_cast<double>(wp[n * kK + k]) * xp[bi * kK + k];
                ref[bi * kN + n] = static_cast<float>(acc);
                max_abs = std::max(max_abs, std::fabs(yp[bi * kN + n] - ref[bi * kN + n]));
            }
        }
        const double cos = cosine_sim(yp, ref.data(), kB * kN);
        std::printf("[PARITY] gemv_f32: %.3f ms | finite=%d | maxAbsErr=%.3e | cosSim=%.6f\n",
                    ms, all_finite(yp, kB * kN) ? 1 : 0, max_abs, cos);
        EXPECT_TRUE(all_finite(yp, kB * kN) && max_abs <= 1e-4f && cos >= 0.9999, "gemv_f32 parity");

        rt.free_buffer(b_w);
        rt.free_buffer(b_x);
        rt.free_buffer(b_y);
        rt.destroy_pipeline(p_gemv);
    }

    // 4. Live GPU parity: gqa_tree_attn (16-node DraftTree, Gemma 4 softcap=50, attn_scale=1.0)
    {
        auto p_attn = rt.create_pipeline("gqa_tree_attn", "gqa_tree_attn", {}, &err);
        EXPECT_TRUE(p_attn.valid(), "create gqa_tree_attn pipeline");
        constexpr uint32_t kH = 4, kKvH = 2, kHd = 64, kStart = 8, kNodes = 16, kMaxSeq = 32;
        strix::DraftTree tree{};
        tree.num_nodes = kNodes;
        tree.parent_idx[0] = -1;
        for (int32_t i = 1; i < static_cast<int32_t>(kNodes); ++i) tree.parent_idx[i] = (i - 1) / 2;
        tree.rebuild_masks();

        auto b_q   = rt.alloc_buffer(static_cast<size_t>(kNodes) * kH * kHd * sizeof(float));
        auto b_k   = rt.alloc_buffer(static_cast<size_t>(kMaxSeq) * kKvH * kHd * sizeof(float));
        auto b_v   = rt.alloc_buffer(static_cast<size_t>(kMaxSeq) * kKvH * kHd * sizeof(float));
        auto b_anc = rt.alloc_buffer(kNodes * sizeof(uint32_t));
        auto b_out = rt.alloc_buffer(static_cast<size_t>(kNodes) * kH * kHd * sizeof(float));

        float* qp = static_cast<float*>(b_q.host_ptr);
        float* kp = static_cast<float*>(b_k.host_ptr);
        float* vp = static_cast<float*>(b_v.host_ptr);
        float* op = static_cast<float*>(b_out.host_ptr);
        for (size_t i = 0; i < b_q.size / 4; ++i) qp[i] = std::sin(static_cast<float>(i) * 0.09f) * 0.3f;
        for (size_t i = 0; i < b_k.size / 4; ++i) kp[i] = std::cos(static_cast<float>(i) * 0.05f) * 0.3f;
        for (size_t i = 0; i < b_v.size / 4; ++i) vp[i] = std::sin(static_cast<float>(i) * 0.03f) * 0.5f;
        std::memcpy(b_anc.host_ptr, tree.ancestor_mask, kNodes * sizeof(uint32_t));
        std::memset(op, 0, b_out.size);

        GqaTreeAttnParams pc{};
        pc.n_heads = kH;
        pc.n_kv_heads = kKvH;
        pc.head_dim = kHd;
        pc.max_seq_len = kMaxSeq;
        pc.start_pos = kStart;
        pc.n_nodes = kNodes;
        pc.sliding_window = 0u;
        pc.flags = 0u;
        pc.attn_scale = 1.0f;
        pc.softcap = 50.0f;
        std::memcpy(pc.ancestor_mask, tree.ancestor_mask, sizeof(pc.ancestor_mask));

        void* cb = rt.begin_step_command_buffer();
        void* enc = rt.begin_compute_encoder(cb);
        rt.encoder_set_pipeline(enc, p_attn);
        rt.encoder_set_bytes(enc, &pc, sizeof(pc), 0, cb);
        rt.encoder_set_buffer(enc, &b_q, 0, 1);
        rt.encoder_set_buffer(enc, &b_k, 0, 2);
        rt.encoder_set_buffer(enc, &b_v, 0, 3);
        rt.encoder_set_buffer(enc, &b_anc, 0, 4);
        rt.encoder_set_buffer(enc, &b_out, 0, 5);
        rt.encoder_dispatch_threadgroups(enc, kH, kNodes, 1, 256, 1, 1);
        rt.end_encoder(enc);
        const double ms = rt.commit_and_wait(cb);

        std::vector<float> ref(static_cast<size_t>(kNodes) * kH * kHd, 0.0f);
        float max_abs = 0.0f;
        for (uint32_t tok = 0; tok < kNodes; ++tok) {
            for (uint32_t h = 0; h < kH; ++h) {
                const uint32_t kvh = h / (kH / kKvH);
                const float* qh = qp + (tok * kH + h) * kHd;
                std::vector<float> scores;
                std::vector<uint32_t> pos_list;
                for (uint32_t p = 0; p < kStart + kNodes; ++p) {
                    if (p >= kStart) {
                        const uint32_t rel = p - kStart;
                        if (((tree.ancestor_mask[tok] >> rel) & 1u) == 0u) continue;
                    }
                    const float* kh = kp + (p * kKvH + kvh) * kHd;
                    float s = 0.0f;
                    for (uint32_t d = 0; d < kHd; ++d) s += qh[d] * kh[d];
                    s = 50.0f * std::tanh(s / 50.0f);
                    scores.push_back(s);
                    pos_list.push_back(p);
                }
                const float mx = *std::max_element(scores.begin(), scores.end());
                double sum = 0.0;
                for (float& s : scores) { s = std::exp(s - mx); sum += s; }
                for (uint32_t d = 0; d < kHd; ++d) {
                    double acc = 0.0;
                    for (size_t i = 0; i < scores.size(); ++i) {
                        acc += (scores[i] / sum) * vp[(pos_list[i] * kKvH + kvh) * kHd + d];
                    }
                    const size_t idx = (static_cast<size_t>(tok) * kH + h) * kHd + d;
                    ref[idx] = static_cast<float>(acc);
                    max_abs = std::max(max_abs, std::fabs(op[idx] - ref[idx]));
                }
            }
        }
        const double cos = cosine_sim(op, ref.data(), ref.size());
        std::printf("[PARITY] gqa_tree_attn(16-node): %.3f ms | finite=%d | maxAbsErr=%.3e | cosSim=%.6f\n",
                    ms, all_finite(op, ref.size()) ? 1 : 0, max_abs, cos);
        EXPECT_TRUE(all_finite(op, ref.size()) && max_abs <= 1e-4f && cos >= 0.9999, "gqa_tree_attn parity");

        rt.free_buffer(b_q);
        rt.free_buffer(b_k);
        rt.free_buffer(b_v);
        rt.free_buffer(b_anc);
        rt.free_buffer(b_out);
        rt.destroy_pipeline(p_attn);
    }

    // 5. Live GPU parity: gemv_q4_0 (K=704 [nb32=22, Gemma4 26B MoE down] & K=256 [nb32=8])
    {
        auto p_q40 = rt.create_pipeline("gemv_q4_0", "gemv_q4_0", {}, &err);
        EXPECT_TRUE(p_q40.valid(), "create gemv_q4_0 pipeline");

        auto f32_to_fp16 = [](float f) -> uint16_t {
            uint32_t x = 0;
            std::memcpy(&x, &f, 4);
            uint32_t sign = (x >> 16) & 0x8000u;
            int32_t  exp  = static_cast<int32_t>((x >> 23) & 0xFFu) - 127 + 15;
            uint32_t mant = (x >> 13) & 0x03FFu;
            if (exp <= 0) return static_cast<uint16_t>(sign);
            if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
            return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | mant);
        };
        auto fp16_to_f32 = [](uint16_t h) -> float {
            uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
            uint32_t exp  = (h >> 10) & 0x1Fu;
            uint32_t mant = h & 0x03FFu;
            uint32_t bits = 0;
            if (exp == 0u) {
                bits = sign;
            } else {
                bits = sign | ((exp + 112u) << 23) | (mant << 13);
            }
            float f = 0.0f;
            std::memcpy(&f, &bits, 4);
            return f;
        };

        for (uint32_t kK : {704u, 256u}) {
            for (uint32_t kB : {1u, 5u}) {
            constexpr uint32_t kN = 64;
            const uint32_t nb32 = kK / 32u;
            const size_t row_bytes = static_cast<size_t>(nb32) * 18u;
            auto b_w = rt.alloc_buffer(static_cast<size_t>(kN) * row_bytes);
            auto b_x = rt.alloc_buffer(static_cast<size_t>(kB) * kK * sizeof(float));
            auto b_y = rt.alloc_buffer(static_cast<size_t>(kB) * kN * sizeof(float));

            uint8_t* wp = static_cast<uint8_t*>(b_w.host_ptr);
            float*   xp = static_cast<float*>(b_x.host_ptr);
            float*   yp = static_cast<float*>(b_y.host_ptr);
            for (uint32_t n = 0; n < kN; ++n) {
                for (uint32_t b = 0; b < nb32; ++b) {
                    uint8_t* blk = wp + static_cast<size_t>(n) * row_bytes + static_cast<size_t>(b) * 18u;
                    const uint16_t dh = f32_to_fp16(0.05f + 0.01f * static_cast<float>((n + b) % 7));
                    std::memcpy(blk, &dh, 2);
                    for (uint32_t l = 0; l < 16; ++l) {
                        const uint8_t lo = static_cast<uint8_t>((n * 5 + b * 3 + l) & 0x0Fu);
                        const uint8_t hi = static_cast<uint8_t>((n * 7 + b * 11 + l + 4) & 0x0Fu);
                        blk[2 + l] = static_cast<uint8_t>(lo | (hi << 4));
                    }
                }
            }
            for (uint32_t i = 0; i < kB * kK; ++i) {
                xp[i] = std::sin(static_cast<float>(i) * 0.043f) * 0.8f;
            }
            std::memset(yp, 0, b_y.size);

            GemvF32Params pc{kK, kN, kB, 0u};
            const uint32_t n_wg = (kN + 15u) / 16u;
            void* cb = rt.begin_step_command_buffer();
            void* enc = rt.begin_compute_encoder(cb);
            rt.encoder_set_pipeline(enc, p_q40);
            rt.encoder_set_bytes(enc, &pc, sizeof(pc), 0, cb);
            rt.encoder_set_buffer(enc, &b_w, 0, 1);
            rt.encoder_set_buffer(enc, &b_x, 0, 2);
            rt.encoder_set_buffer(enc, &b_y, 0, 3);
            rt.encoder_dispatch_threadgroups(enc, n_wg, 1, kB, 128, 1, 1);
            rt.end_encoder(enc);
            const double ms = rt.commit_and_wait(cb);

            std::vector<float> ref(kB * kN, 0.0f);
            float max_abs = 0.0f;
            for (uint32_t bi = 0; bi < kB; ++bi) {
                for (uint32_t n = 0; n < kN; ++n) {
                    double acc = 0.0;
                    for (uint32_t b = 0; b < nb32; ++b) {
                        const uint8_t* blk = wp + static_cast<size_t>(n) * row_bytes + static_cast<size_t>(b) * 18u;
                        uint16_t dh = 0;
                        std::memcpy(&dh, blk, 2);
                        const double d = static_cast<double>(fp16_to_f32(dh));
                        for (uint32_t l = 0; l < 16; ++l) {
                            const int q0 = static_cast<int>(blk[2 + l] & 0x0Fu) - 8;
                            const int q1 = static_cast<int>(blk[2 + l] >> 4u)   - 8;
                            acc += (q0 * d) * xp[bi * kK + b * 32u + l];
                            acc += (q1 * d) * xp[bi * kK + b * 32u + l + 16u];
                        }
                    }
                    ref[bi * kN + n] = static_cast<float>(acc);
                    max_abs = std::max(max_abs, std::fabs(yp[bi * kN + n] - ref[bi * kN + n]));
                }
            }
            const double cos = cosine_sim(yp, ref.data(), kB * kN);
            std::printf("[PARITY] gemv_q4_0(K=%u,B=%u): %.3f ms | finite=%d | maxAbsErr=%.3e | cosSim=%.6f\n",
                        kK, kB, ms, all_finite(yp, kB * kN) ? 1 : 0, max_abs, cos);
            EXPECT_TRUE(all_finite(yp, kB * kN) && max_abs <= 1e-3f && cos >= 0.9999, "gemv_q4_0 parity");

            rt.free_buffer(b_w);
            rt.free_buffer(b_x);
            rt.free_buffer(b_y);
            }
        }
        rt.destroy_pipeline(p_q40);

        // 5b. Live GPU parity: gemv_f16 (native FP16 2-row/simdgroup GEMV for gemma4-assistant)
        auto p_f16 = rt.create_pipeline("gemv_f16", "gemv_f16", {}, &err);
        EXPECT_TRUE(p_f16.valid(), "create gemv_f16 pipeline");
        for (uint32_t kB : {1u, 3u}) {
            constexpr uint32_t kK = 1024, kN = 131; // odd N tests has1 boundary
            auto b_w = rt.alloc_buffer(static_cast<size_t>(kN) * kK * sizeof(uint16_t));
            auto b_x = rt.alloc_buffer(static_cast<size_t>(kB) * kK * sizeof(float));
            auto b_y = rt.alloc_buffer(static_cast<size_t>(kB) * kN * sizeof(float));
            uint16_t* wp = static_cast<uint16_t*>(b_w.host_ptr);
            float*    xp = static_cast<float*>(b_x.host_ptr);
            float*    yp = static_cast<float*>(b_y.host_ptr);
            for (uint32_t i = 0; i < kN * kK; ++i) wp[i] = f32_to_fp16(std::sin(static_cast<float>(i) * 0.017f) * 0.5f);
            for (uint32_t i = 0; i < kB * kK; ++i) xp[i] = std::cos(static_cast<float>(i) * 0.029f) * 0.75f;
            std::memset(yp, 0, b_y.size);

            GemvF32Params pc{kK, kN, kB, 0u};
            const uint32_t n_wg = (kN + 15u) / 16u;
            void* cb = rt.begin_step_command_buffer();
            void* enc = rt.begin_compute_encoder(cb);
            rt.encoder_set_pipeline(enc, p_f16);
            rt.encoder_set_bytes(enc, &pc, sizeof(pc), 0, cb);
            rt.encoder_set_buffer(enc, &b_w, 0, 1);
            rt.encoder_set_buffer(enc, &b_x, 0, 2);
            rt.encoder_set_buffer(enc, &b_y, 0, 3);
            rt.encoder_dispatch_threadgroups(enc, n_wg, 1, 1, 128, 1, 1);
            rt.end_encoder(enc);
            const double ms = rt.commit_and_wait(cb);

            std::vector<float> ref(kB * kN, 0.0f);
            float max_abs = 0.0f;
            for (uint32_t bi = 0; bi < kB; ++bi) {
                for (uint32_t n = 0; n < kN; ++n) {
                    double acc = 0.0;
                    for (uint32_t k = 0; k < kK; ++k) {
                        acc += static_cast<double>(fp16_to_f32(wp[n * kK + k])) * xp[bi * kK + k];
                    }
                    ref[bi * kN + n] = static_cast<float>(acc);
                    max_abs = std::max(max_abs, std::fabs(yp[bi * kN + n] - ref[bi * kN + n]));
                }
            }
            const double cos = cosine_sim(yp, ref.data(), kB * kN);
            std::printf("[PARITY] gemv_f16(K=%u,N=%u,B=%u): %.3f ms | finite=%d | maxAbsErr=%.3e | cosSim=%.6f\n",
                        kK, kN, kB, ms, all_finite(yp, kB * kN) ? 1 : 0, max_abs, cos);
            EXPECT_TRUE(all_finite(yp, kB * kN) && max_abs <= 1e-3f && cos >= 0.9999, "gemv_f16 parity");
            rt.free_buffer(b_w);
            rt.free_buffer(b_x);
            rt.free_buffer(b_y);
        }
        rt.destroy_pipeline(p_f16);

        // 5c. Live GPU parity: gemm_q4_0 (tiled 32x32x32 simdgroup_matrix prefill GEMM)
        auto p_mm = rt.create_pipeline("gemm_q4_0", "gemm_q4_0", {}, &err);
        EXPECT_TRUE(p_mm.valid(), "create gemm_q4_0 pipeline");
        {
            constexpr uint32_t kM = 40, kN = 80, kK = 256; // non-32-aligned M, N tests tile boundary guards
            const uint32_t nb32 = kK / 32u;
            const size_t row_bytes = static_cast<size_t>(nb32) * 18u;
            auto b_w = rt.alloc_buffer(static_cast<size_t>(kN) * row_bytes);
            auto b_x = rt.alloc_buffer(static_cast<size_t>(kM) * kK * sizeof(float));
            auto b_y = rt.alloc_buffer(static_cast<size_t>(kM) * kN * sizeof(float));
            uint8_t* wp = static_cast<uint8_t*>(b_w.host_ptr);
            float*   xp = static_cast<float*>(b_x.host_ptr);
            float*   yp = static_cast<float*>(b_y.host_ptr);
            for (uint32_t n = 0; n < kN; ++n) {
                for (uint32_t b = 0; b < nb32; ++b) {
                    uint8_t* blk = wp + static_cast<size_t>(n) * row_bytes + static_cast<size_t>(b) * 18u;
                    const uint16_t dh = f32_to_fp16(0.04f + 0.01f * static_cast<float>((n + b) % 5));
                    std::memcpy(blk, &dh, 2);
                    for (uint32_t l = 0; l < 16; ++l) {
                        const uint8_t lo = static_cast<uint8_t>((n * 3 + b * 7 + l) & 0x0Fu);
                        const uint8_t hi = static_cast<uint8_t>((n * 5 + b * 11 + l + 2) & 0x0Fu);
                        blk[2 + l] = static_cast<uint8_t>(lo | (hi << 4));
                    }
                }
            }
            for (uint32_t i = 0; i < kM * kK; ++i) xp[i] = std::sin(static_cast<float>(i) * 0.031f) * 0.6f;
            std::memset(yp, 0, b_y.size);

            GemvF32Params pc{kK, kN, kM, 0u};
            void* cb = rt.begin_step_command_buffer();
            void* enc = rt.begin_compute_encoder(cb);
            rt.encoder_set_pipeline(enc, p_mm);
            rt.encoder_set_bytes(enc, &pc, sizeof(pc), 0, cb);
            rt.encoder_set_buffer(enc, &b_w, 0, 1);
            rt.encoder_set_buffer(enc, &b_x, 0, 2);
            rt.encoder_set_buffer(enc, &b_y, 0, 3);
            rt.encoder_dispatch_threadgroups(enc, (kN + 31u) / 32u, (kM + 31u) / 32u, 1, 128, 1, 1);
            rt.end_encoder(enc);
            const double ms = rt.commit_and_wait(cb);

            std::vector<float> ref(kM * kN, 0.0f);
            float max_abs = 0.0f;
            for (uint32_t m = 0; m < kM; ++m) {
                for (uint32_t n = 0; n < kN; ++n) {
                    double acc = 0.0;
                    for (uint32_t b = 0; b < nb32; ++b) {
                        const uint8_t* blk = wp + static_cast<size_t>(n) * row_bytes + static_cast<size_t>(b) * 18u;
                        uint16_t dh = 0;
                        std::memcpy(&dh, blk, 2);
                        const double d = static_cast<double>(fp16_to_f32(dh));
                        for (uint32_t l = 0; l < 16; ++l) {
                            const int q0 = static_cast<int>(blk[2 + l] & 0x0Fu) - 8;
                            const int q1 = static_cast<int>(blk[2 + l] >> 4u)   - 8;
                            acc += (q0 * d) * xp[m * kK + b * 32u + l];
                            acc += (q1 * d) * xp[m * kK + b * 32u + l + 16u];
                        }
                    }
                    ref[m * kN + n] = static_cast<float>(acc);
                    max_abs = std::max(max_abs, std::fabs(yp[m * kN + n] - ref[m * kN + n]));
                }
            }
            const double cos = cosine_sim(yp, ref.data(), kM * kN);
            std::printf("[PARITY] gemm_q4_0(M=%u,N=%u,K=%u): %.3f ms | finite=%d | maxAbsErr=%.3e | cosSim=%.6f\n",
                        kM, kN, kK, ms, all_finite(yp, kM * kN) ? 1 : 0, max_abs, cos);
            EXPECT_TRUE(all_finite(yp, kM * kN) && max_abs <= 5e-2f && cos >= 0.9995, "gemm_q4_0 parity");
            rt.free_buffer(b_w);
            rt.free_buffer(b_x);
            rt.free_buffer(b_y);
        }
        rt.destroy_pipeline(p_mm);
    }

    // 6. Live GPU parity: gemma4_moe_gemv_q4_0 + gemma4_moe combine
    {
        auto p_moe_q40 = rt.create_pipeline("gemma4_moe_gemv_q4_0", "gemma4_moe", {}, &err);
        auto p_moe_cmb = rt.create_pipeline("gemma4_moe", "gemma4_moe", {}, &err);
        EXPECT_TRUE(p_moe_q40.valid() && p_moe_cmb.valid(), "create gemma4_moe pipelines");

        constexpr uint32_t kExp = 6, kTopK = 3, kB = 2, kK = 704, kN = 32;
        const uint32_t nb32 = kK / 32u;
        const size_t row_bytes = static_cast<size_t>(nb32) * 18u;
        const size_t exp_stride = static_cast<size_t>(kN) * row_bytes;
        auto b_w   = rt.alloc_buffer(static_cast<size_t>(kExp) * exp_stride);
        auto b_x   = rt.alloc_buffer(static_cast<size_t>(kB) * kK * sizeof(float));
        auto b_ids = rt.alloc_buffer(static_cast<size_t>(kB) * kTopK * sizeof(uint32_t));
        auto b_wts = rt.alloc_buffer(static_cast<size_t>(kB) * kTopK * sizeof(float));
        auto b_sc  = rt.alloc_buffer(static_cast<size_t>(kExp) * sizeof(float));
        auto b_eo  = rt.alloc_buffer(static_cast<size_t>(kB) * kTopK * kN * sizeof(float));
        auto b_out = rt.alloc_buffer(static_cast<size_t>(kB) * kN * sizeof(float));

        uint8_t* wp = static_cast<uint8_t*>(b_w.host_ptr);
        for (uint32_t e = 0; e < kExp; ++e) {
            for (uint32_t n = 0; n < kN; ++n) {
                for (uint32_t b = 0; b < nb32; ++b) {
                    uint8_t* blk = wp + e * exp_stride + n * row_bytes + b * 18u;
                    const uint16_t dh = 0x2E66u; // ~0.1f in fp16
                    std::memcpy(blk, &dh, 2);
                    for (uint32_t l = 0; l < 16; ++l) {
                        const uint8_t lo = static_cast<uint8_t>((e * 3 + n + b + l) & 0x0Fu);
                        const uint8_t hi = static_cast<uint8_t>((e * 5 + n * 2 + b + l) & 0x0Fu);
                        blk[2 + l] = static_cast<uint8_t>(lo | (hi << 4));
                    }
                }
            }
            static_cast<float*>(b_sc.host_ptr)[e] = 0.8f + 0.1f * static_cast<float>(e);
        }
        float* xp = static_cast<float*>(b_x.host_ptr);
        for (uint32_t i = 0; i < kB * kK; ++i) xp[i] = std::cos(static_cast<float>(i) * 0.037f);
        uint32_t* idp = static_cast<uint32_t*>(b_ids.host_ptr);
        float*    wtp = static_cast<float*>(b_wts.host_ptr);
        idp[0] = 4; idp[1] = 1; idp[2] = 5;
        idp[3] = 2; idp[4] = 0; idp[5] = 3;
        wtp[0] = 0.5f; wtp[1] = 0.3f; wtp[2] = 0.2f;
        wtp[3] = 0.4f; wtp[4] = 0.4f; wtp[5] = 0.2f;

        struct MoeGemvPc { uint32_t K, N, batch, top_k, exp_stride_elems, x_per_slot, n_experts, _pad; };
        struct MoeCombPc { uint32_t d_model, batch, top_k, n_experts, flags, _p0, _p1, _p2; };
        MoeGemvPc pcg{kK, kN, kB, kTopK, static_cast<uint32_t>(exp_stride / 2u), 0u, kExp, 0u};
        MoeCombPc pcc{kN, kB, kTopK, kExp, 1u, 0u, 0u, 0u};

        void* cb = rt.begin_step_command_buffer();
        void* enc = rt.begin_compute_encoder(cb);
        rt.encoder_set_pipeline(enc, p_moe_q40);
        rt.encoder_set_bytes(enc, &pcg, sizeof(pcg), 0, cb);
        rt.encoder_set_buffer(enc, &b_w, 0, 1);
        rt.encoder_set_buffer(enc, &b_x, 0, 2);
        rt.encoder_set_buffer(enc, &b_ids, 0, 3);
        rt.encoder_set_buffer(enc, &b_eo, 0, 4);
        rt.encoder_dispatch_threadgroups(enc, (kN + 15u) / 16u, kB * kTopK, 1, 128, 1, 1);
        rt.encoder_memory_barrier(enc);
        rt.encoder_set_pipeline(enc, p_moe_cmb);
        rt.encoder_set_bytes(enc, &pcc, sizeof(pcc), 0, cb);
        rt.encoder_set_buffer(enc, &b_eo, 0, 1);
        rt.encoder_set_buffer(enc, &b_ids, 0, 2);
        rt.encoder_set_buffer(enc, &b_wts, 0, 3);
        rt.encoder_set_buffer(enc, &b_sc, 0, 4);
        rt.encoder_set_buffer(enc, &b_out, 0, 5);
        rt.encoder_dispatch_threads(enc, kB * kN, 1, 1, 256, 1, 1);
        rt.end_encoder(enc);
        const double ms = rt.commit_and_wait(cb);

        auto fp16_val = [](uint16_t h) -> float {
            uint32_t bits = (static_cast<uint32_t>(h & 0x8000u) << 16) | ((((h >> 10) & 0x1Fu) + 112u) << 23) | ((h & 0x03FFu) << 13);
            float f = 0.0f; std::memcpy(&f, &bits, 4); return f;
        };
        const float d_val = fp16_val(0x2E66u);
        std::vector<float> ref(kB * kN, 0.0f);
        float max_abs = 0.0f;
        const float* op = static_cast<const float*>(b_out.host_ptr);
        const float* scp = static_cast<const float*>(b_sc.host_ptr);
        for (uint32_t bi = 0; bi < kB; ++bi) {
            for (uint32_t n = 0; n < kN; ++n) {
                double tot = 0.0;
                for (uint32_t k = 0; k < kTopK; ++k) {
                    const uint32_t eid = idp[bi * kTopK + k];
                    const double w = static_cast<double>(wtp[bi * kTopK + k]) * scp[eid];
                    double acc = 0.0;
                    for (uint32_t b = 0; b < nb32; ++b) {
                        const uint8_t* blk = wp + eid * exp_stride + n * row_bytes + b * 18u;
                        for (uint32_t l = 0; l < 16; ++l) {
                            acc += (static_cast<int>(blk[2 + l] & 0x0Fu) - 8) * static_cast<double>(d_val) * xp[bi * kK + b * 32u + l];
                            acc += (static_cast<int>(blk[2 + l] >> 4u)   - 8) * static_cast<double>(d_val) * xp[bi * kK + b * 32u + l + 16u];
                        }
                    }
                    tot += acc * w;
                }
                ref[bi * kN + n] = static_cast<float>(tot);
                max_abs = std::max(max_abs, std::fabs(op[bi * kN + n] - ref[bi * kN + n]));
            }
        }
        const double cos = cosine_sim(op, ref.data(), kB * kN);
        std::printf("[PARITY] gemma4_moe(Q4_0+combine): %.3f ms | finite=%d | maxAbsErr=%.3e | cosSim=%.6f\n",
                    ms, all_finite(op, kB * kN) ? 1 : 0, max_abs, cos);
        EXPECT_TRUE(all_finite(op, kB * kN) && max_abs <= 1e-3f && cos >= 0.9999, "gemma4_moe Q4_0 parity");

        rt.free_buffer(b_w);
        rt.free_buffer(b_x);
        rt.free_buffer(b_ids);
        rt.free_buffer(b_wts);
        rt.free_buffer(b_sc);
        rt.free_buffer(b_eo);
        rt.free_buffer(b_out);
        rt.destroy_pipeline(p_moe_q40);
        rt.destroy_pipeline(p_moe_cmb);
    }

    // 9. Live GPU parity: gemma4_flash_attn_prefill (head_dim=256 SWA staged & head_dim=512 Global, FP16 KV)
    {
        auto p_flash = rt.create_pipeline("gemma4_flash_attn_prefill", "gemma4_attn", {}, &err);
        EXPECT_TRUE(p_flash.valid(), "create gemma4_flash_attn_prefill pipeline");

        auto f32_to_fp16 = [](float f) -> uint16_t {
            uint32_t x = 0; std::memcpy(&x, &f, 4);
            uint32_t sign = (x >> 16) & 0x8000u;
            int32_t  exp  = static_cast<int32_t>((x >> 23) & 0xFFu) - 127 + 15;
            uint32_t mant = (x >> 13) & 0x03FFu;
            if (exp <= 0) return static_cast<uint16_t>(sign);
            if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
            return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | mant);
        };
        auto fp16_to_f32 = [](uint16_t h) -> float {
            uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
            uint32_t exp  = (h >> 10) & 0x1Fu;
            uint32_t mant = h & 0x03FFu;
            uint32_t bits = (exp == 0) ? sign : (sign | ((exp + 112u) << 23) | (mant << 13));
            float out = 0.0f; std::memcpy(&out, &bits, 4); return out;
        };

        struct G4AttnPc {
            uint32_t n_heads, n_kv_heads, head_dim, base_pos, batch, sliding_window, flags;
            float attn_scale, softcap;
            uint32_t _pad;
        };

        for (int cfg_idx = 0; cfg_idx < 2; ++cfg_idx) {
            const bool is_swa = (cfg_idx == 0);
            const uint32_t kH = 4, kKvH = 2;
            const uint32_t kHd = is_swa ? 256u : 512u;
            const uint32_t kSwa = is_swa ? 64u : 0u;
            const uint32_t kBase = 80u;
            const uint32_t kBatch = 40u; // non-multiple of 16 to test edge tiles!
            const uint32_t kCap = is_swa ? kSwa : (kBase + kBatch);

            auto b_q  = rt.alloc_buffer(static_cast<size_t>(kBatch) * kH * kHd * sizeof(float));
            auto b_kc = rt.alloc_buffer(static_cast<size_t>(kCap) * kKvH * kHd * sizeof(uint16_t));
            auto b_vc = rt.alloc_buffer(static_cast<size_t>(kCap) * kKvH * kHd * sizeof(uint16_t));
            auto b_kv = rt.alloc_buffer(static_cast<size_t>(kBatch) * kKvH * kHd * sizeof(uint16_t));
            auto b_vv = rt.alloc_buffer(static_cast<size_t>(kBatch) * kKvH * kHd * sizeof(uint16_t));
            auto b_o  = rt.alloc_buffer(static_cast<size_t>(kBatch) * kH * kHd * sizeof(float));

            float* qp = static_cast<float*>(b_q.host_ptr);
            uint16_t* kcp = static_cast<uint16_t*>(b_kc.host_ptr);
            uint16_t* vcp = static_cast<uint16_t*>(b_vc.host_ptr);
            uint16_t* kvp = static_cast<uint16_t*>(b_kv.host_ptr);
            uint16_t* vvp = static_cast<uint16_t*>(b_vv.host_ptr);
            float* op = static_cast<float*>(b_o.host_ptr);

            for (size_t i = 0; i < b_q.size / 4; ++i) qp[i] = std::sin(static_cast<float>(i) * 0.041f) * 0.12f;
            for (size_t i = 0; i < b_kc.size / 2; ++i) {
                kcp[i] = f32_to_fp16(std::cos(static_cast<float>(i) * 0.029f) * 0.12f);
                vcp[i] = f32_to_fp16(std::sin(static_cast<float>(i) * 0.017f) * 0.35f);
            }
            for (size_t i = 0; i < b_kv.size / 2; ++i) {
                kvp[i] = f32_to_fp16(std::cos(static_cast<float>(i + 777) * 0.031f) * 0.12f);
                vvp[i] = f32_to_fp16(std::sin(static_cast<float>(i + 333) * 0.023f) * 0.35f);
            }
            std::memset(op, 0, b_o.size);

            G4AttnPc pc{kH, kKvH, kHd, kBase, kBatch, kSwa, (is_swa ? 1u : 0u) | 32u, 1.0f, 50.0f, 0u};
            void* cb = rt.begin_step_command_buffer();
            void* enc = rt.begin_compute_encoder(cb);
            rt.encoder_set_pipeline(enc, p_flash);
            rt.encoder_set_bytes(enc, &pc, sizeof(pc), 0, cb);
            rt.encoder_set_buffer(enc, &b_q, 0, 1);
            rt.encoder_set_buffer(enc, &b_kc, 0, 2);
            rt.encoder_set_buffer(enc, &b_vc, 0, 3);
            rt.encoder_set_buffer(enc, is_swa ? &b_kv : nullptr, 0, 4);
            rt.encoder_set_buffer(enc, is_swa ? &b_vv : nullptr, 0, 5);
            rt.encoder_set_buffer(enc, nullptr, 0, 6);
            rt.encoder_set_buffer(enc, nullptr, 0, 7);
            rt.encoder_set_buffer(enc, &b_o, 0, 8);
            rt.encoder_dispatch_threadgroups(enc, (kBatch + 15u) / 16u, kH, 1u, 256u, 1u, 1u);
            rt.end_encoder(enc);
            const double ms = rt.commit_and_wait(cb);

            std::vector<float> ref(static_cast<size_t>(kBatch) * kH * kHd, 0.0f);
            float max_abs = 0.0f;
            for (uint32_t tok = 0; tok < kBatch; ++tok) {
                const uint32_t qPos = kBase + tok;
                const uint32_t winMin = (kSwa > 0u && qPos + 1u > kSwa) ? (qPos + 1u - kSwa) : 0u;
                for (uint32_t h = 0; h < kH; ++h) {
                    const uint32_t kvh = h / (kH / kKvH);
                    const float* qh = qp + (static_cast<size_t>(tok) * kH + h) * kHd;
                    std::vector<float> scores;
                    std::vector<uint32_t> pos_list;
                    for (uint32_t p = winMin; p <= qPos; ++p) {
                        const bool from_ver = is_swa && (p >= kBase);
                        const uint32_t slot = from_ver ? (p - kBase) : (kSwa > 0u ? (p % kSwa) : p);
                        const uint16_t* kh = (from_ver ? kvp : kcp) + (static_cast<size_t>(slot) * kKvH + kvh) * kHd;
                        double s = 0.0;
                        for (uint32_t d = 0; d < kHd; ++d) s += static_cast<double>(qh[d]) * fp16_to_f32(kh[d]);
                        const float sf = 50.0f * std::tanh(static_cast<float>(s) / 50.0f);
                        scores.push_back(sf);
                        pos_list.push_back(p);
                    }
                    const float mx = *std::max_element(scores.begin(), scores.end());
                    double sum = 0.0;
                    for (float& s : scores) { s = std::exp(s - mx); sum += s; }
                    for (uint32_t d = 0; d < kHd; ++d) {
                        double acc = 0.0;
                        for (size_t i = 0; i < scores.size(); ++i) {
                            const uint32_t p = pos_list[i];
                            const bool from_ver = is_swa && (p >= kBase);
                            const uint32_t slot = from_ver ? (p - kBase) : (kSwa > 0u ? (p % kSwa) : p);
                            const uint16_t* vh = (from_ver ? vvp : vcp) + (static_cast<size_t>(slot) * kKvH + kvh) * kHd;
                            acc += (scores[i] / sum) * fp16_to_f32(vh[d]);
                        }
                        const size_t idx = (static_cast<size_t>(tok) * kH + h) * kHd + d;
                        ref[idx] = static_cast<float>(acc);
                        max_abs = std::max(max_abs, std::fabs(op[idx] - ref[idx]));
                    }
                }
            }
            const double cos = cosine_sim(op, ref.data(), ref.size());
            std::printf("[PARITY] gemma4_flash_attn_prefill(%s, hd=%u, B=%u): %.3f ms | finite=%d | maxAbsErr=%.3e | cosSim=%.6f\n",
                        is_swa ? "SWA-staged" : "Global", kHd, kBatch, ms, all_finite(op, ref.size()) ? 1 : 0, max_abs, cos);
            EXPECT_TRUE(all_finite(op, ref.size()) && max_abs <= 3e-3f && cos >= 0.9999,
                        "gemma4_flash_attn_prefill parity");

            rt.free_buffer(b_q); rt.free_buffer(b_kc); rt.free_buffer(b_vc);
            rt.free_buffer(b_kv); rt.free_buffer(b_vv); rt.free_buffer(b_o);
        }
        rt.destroy_pipeline(p_flash);
    }

    // 10. Live GPU parity: gemm_q4_0_64x64 (M=96, N=160, K=256)
    {
        auto p_g64 = rt.create_pipeline("gemm_q4_0_64x64", "gemm_q4_0", {}, &err);
        EXPECT_TRUE(p_g64.valid(), "create gemm_q4_0_64x64 pipeline");

        constexpr uint32_t kM = 96, kN = 160, kK = 256, nb32 = kK / 32;
        const size_t row_bytes = static_cast<size_t>(nb32) * 18u;
        auto b_w = rt.alloc_buffer(static_cast<size_t>(kN) * row_bytes);
        auto b_x = rt.alloc_buffer(static_cast<size_t>(kM) * kK * sizeof(float));
        auto b_y = rt.alloc_buffer(static_cast<size_t>(kM) * kN * sizeof(float));
        uint8_t* wp = static_cast<uint8_t*>(b_w.host_ptr);
        float* xp = static_cast<float*>(b_x.host_ptr);
        float* yp = static_cast<float*>(b_y.host_ptr);
        for (uint32_t n = 0; n < kN; ++n) {
            for (uint32_t b = 0; b < nb32; ++b) {
                uint8_t* blk = wp + n * row_bytes + b * 18u;
                uint16_t dh = 0x2E66u; // ~0.1f
                std::memcpy(blk, &dh, 2);
                for (uint32_t l = 0; l < 16; ++l) {
                    blk[2 + l] = static_cast<uint8_t>((((n + b + l) % 15) & 0x0F) | ((((n * 3 + l + 5) % 15) & 0x0F) << 4));
                }
            }
        }
        for (uint32_t i = 0; i < kM * kK; ++i) xp[i] = std::sin(static_cast<float>(i) * 0.037f) * 0.4f;
        std::memset(yp, 0, b_y.size);

        GemvF32Params pc{kK, kN, kM, 0u};
        void* cb = rt.begin_step_command_buffer();
        void* enc = rt.begin_compute_encoder(cb);
        rt.encoder_set_pipeline(enc, p_g64);
        rt.encoder_set_bytes(enc, &pc, sizeof(pc), 0, cb);
        rt.encoder_set_buffer(enc, &b_w, 0, 1);
        rt.encoder_set_buffer(enc, &b_x, 0, 2);
        rt.encoder_set_buffer(enc, &b_y, 0, 3);
        rt.encoder_dispatch_threadgroups(enc, (kN + 63u) / 64u, (kM + 63u) / 64u, 1u, 128u, 1u, 1u);
        rt.end_encoder(enc);
        const double ms = rt.commit_and_wait(cb);

        uint32_t dbits = (((0x2E66u >> 10) & 0x1Fu) + 112u) << 23 | ((0x2E66u & 0x03FFu) << 13);
        float d_val = 0.0f; std::memcpy(&d_val, &dbits, 4);
        std::vector<float> ref(static_cast<size_t>(kM) * kN, 0.0f);
        float max_abs = 0.0f;
        for (uint32_t m = 0; m < kM; ++m) {
            for (uint32_t n = 0; n < kN; ++n) {
                double acc = 0.0;
                for (uint32_t b = 0; b < nb32; ++b) {
                    const uint8_t* blk = wp + n * row_bytes + b * 18u;
                    for (uint32_t l = 0; l < 16; ++l) {
                        acc += (static_cast<int>(blk[2 + l] & 0x0Fu) - 8) * static_cast<double>(d_val) * xp[m * kK + b * 32u + l];
                        acc += (static_cast<int>(blk[2 + l] >> 4u)   - 8) * static_cast<double>(d_val) * xp[m * kK + b * 32u + l + 16u];
                    }
                }
                ref[m * kN + n] = static_cast<float>(acc);
                max_abs = std::max(max_abs, std::fabs(yp[m * kN + n] - ref[m * kN + n]));
            }
        }
        const double cos = cosine_sim(yp, ref.data(), ref.size());
        std::printf("[PARITY] gemm_q4_0_64x64(M=%u,N=%u,K=%u): %.3f ms | finite=%d | maxAbsErr=%.3e | cosSim=%.6f\n",
                    kM, kN, kK, ms, all_finite(yp, ref.size()) ? 1 : 0, max_abs, cos);
        EXPECT_TRUE(all_finite(yp, ref.size()) && max_abs <= 5e-3f && cos >= 0.9999, "gemm_q4_0_64x64 parity");

        rt.free_buffer(b_w); rt.free_buffer(b_x); rt.free_buffer(b_y);
        rt.destroy_pipeline(p_g64);
    }

    // 11. Live GPU parity: gemv_q5_0 (B=5) & gemm_q5_0 (M=40, N=80, K=256)
    {
        auto p_q5v = rt.create_pipeline("gemv_q5_0", "gemv_q5_0", {}, &err);
        auto p_q5m = rt.create_pipeline("gemm_q5_0", "gemv_q5_0", {}, &err);
        EXPECT_TRUE(p_q5v.valid() && p_q5m.valid(), "create gemv_q5_0 & gemm_q5_0 pipelines");

        constexpr uint32_t kM = 40, kN = 80, kK = 256, nb32 = kK / 32;
        const size_t row_bytes = static_cast<size_t>(nb32) * 22u;
        auto b_w  = rt.alloc_buffer(static_cast<size_t>(kN) * row_bytes);
        auto b_x  = rt.alloc_buffer(static_cast<size_t>(kM) * kK * sizeof(float));
        auto b_yv = rt.alloc_buffer(static_cast<size_t>(5u) * kN * sizeof(float));
        auto b_ym = rt.alloc_buffer(static_cast<size_t>(kM) * kN * sizeof(float));

        uint8_t* wp = static_cast<uint8_t*>(b_w.host_ptr);
        float* xp = static_cast<float*>(b_x.host_ptr);
        float* yvp = static_cast<float*>(b_yv.host_ptr);
        float* ymp = static_cast<float*>(b_ym.host_ptr);
        for (uint32_t n = 0; n < kN; ++n) {
            for (uint32_t b = 0; b < nb32; ++b) {
                uint8_t* blk = wp + n * row_bytes + b * 22u;
                uint16_t dh = 0x2E66u;
                uint32_t qh = (n * 2654435761u) ^ (b * 40503u);
                std::memcpy(blk, &dh, 2);
                std::memcpy(blk + 2, &qh, 4);
                for (uint32_t l = 0; l < 16; ++l) {
                    blk[6 + l] = static_cast<uint8_t>((((n + b * 7 + l) % 16) & 0x0F) | ((((n * 5 + l + 3) % 16) & 0x0F) << 4));
                }
            }
        }
        for (uint32_t i = 0; i < kM * kK; ++i) xp[i] = std::cos(static_cast<float>(i) * 0.043f) * 0.4f;
        std::memset(yvp, 0, b_yv.size);
        std::memset(ymp, 0, b_ym.size);

        {
            GemvF32Params pc{kK, kN, 5u, 0u};
            void* cb = rt.begin_step_command_buffer();
            void* enc = rt.begin_compute_encoder(cb);
            rt.encoder_set_pipeline(enc, p_q5v);
            rt.encoder_set_bytes(enc, &pc, sizeof(pc), 0, cb);
            rt.encoder_set_buffer(enc, &b_w, 0, 1);
            rt.encoder_set_buffer(enc, &b_x, 0, 2);
            rt.encoder_set_buffer(enc, &b_yv, 0, 3);
            rt.encoder_dispatch_threadgroups(enc, (kN + 15u) / 16u, 1u, 5u, 128u, 1u, 1u);
            rt.end_encoder(enc);
            rt.commit_and_wait(cb);
        }
        {
            GemvF32Params pc{kK, kN, kM, 0u};
            void* cb = rt.begin_step_command_buffer();
            void* enc = rt.begin_compute_encoder(cb);
            rt.encoder_set_pipeline(enc, p_q5m);
            rt.encoder_set_bytes(enc, &pc, sizeof(pc), 0, cb);
            rt.encoder_set_buffer(enc, &b_w, 0, 1);
            rt.encoder_set_buffer(enc, &b_x, 0, 2);
            rt.encoder_set_buffer(enc, &b_ym, 0, 3);
            rt.encoder_dispatch_threadgroups(enc, (kN + 31u) / 32u, (kM + 31u) / 32u, 1u, 128u, 1u, 1u);
            rt.end_encoder(enc);
            rt.commit_and_wait(cb);
        }

        uint32_t dbits = (((0x2E66u >> 10) & 0x1Fu) + 112u) << 23 | ((0x2E66u & 0x03FFu) << 13);
        float d_val = 0.0f; std::memcpy(&d_val, &dbits, 4);
        std::vector<float> ref(static_cast<size_t>(kM) * kN, 0.0f);
        float max_v = 0.0f, max_m = 0.0f;
        for (uint32_t m = 0; m < kM; ++m) {
            for (uint32_t n = 0; n < kN; ++n) {
                double acc = 0.0;
                for (uint32_t b = 0; b < nb32; ++b) {
                    const uint8_t* blk = wp + n * row_bytes + b * 22u;
                    uint32_t qh = 0; std::memcpy(&qh, blk + 2, 4);
                    for (uint32_t l = 0; l < 16; ++l) {
                        int q0 = static_cast<int>((blk[6 + l] & 0x0Fu) | (((qh >> l) & 1u) << 4u)) - 16;
                        int q1 = static_cast<int>((blk[6 + l] >> 4u)   | (((qh >> (l + 16u)) & 1u) << 4u)) - 16;
                        acc += static_cast<double>(q0) * d_val * xp[m * kK + b * 32u + l];
                        acc += static_cast<double>(q1) * d_val * xp[m * kK + b * 32u + l + 16u];
                    }
                }
                ref[m * kN + n] = static_cast<float>(acc);
                if (m < 5u) max_v = std::max(max_v, std::fabs(yvp[m * kN + n] - ref[m * kN + n]));
                max_m = std::max(max_m, std::fabs(ymp[m * kN + n] - ref[m * kN + n]));
            }
        }
        const double cos_v = cosine_sim(yvp, ref.data(), 5u * kN);
        const double cos_m = cosine_sim(ymp, ref.data(), ref.size());
        std::printf("[PARITY] gemv_q5_0(B=5): maxAbsErr=%.3e cosSim=%.6f | gemm_q5_0(M=40): maxAbsErr=%.3e cosSim=%.6f\n",
                    max_v, cos_v, max_m, cos_m);
        EXPECT_TRUE(all_finite(yvp, 5u * kN) && max_v <= 1e-4f && cos_v >= 0.9999, "gemv_q5_0 parity");
        EXPECT_TRUE(all_finite(ymp, ref.size()) && max_m <= 5e-3f && cos_m >= 0.9999, "gemm_q5_0 parity");

        rt.free_buffer(b_w); rt.free_buffer(b_x); rt.free_buffer(b_yv); rt.free_buffer(b_ym);
        rt.destroy_pipeline(p_q5v); rt.destroy_pipeline(p_q5m);
    }

    // 12. Live GPU parity (Metal 4 Neural Accelerators): gemm_q4_0_128x64 + gemma4_flash_attn_tensor_d256/d512
    if (caps.supports_tensor_ops) {
        auto p_g128 = rt.create_pipeline("gemm_q4_0_128x64", "gemm_q4_0", {}, &err);
        EXPECT_TRUE(p_g128.valid(), "create gemm_q4_0_128x64 pipeline");
        if (p_g128.valid()) {
            constexpr uint32_t kM = 160, kN = 160, kK = 256, nb32 = kK / 32;
            const size_t row_bytes = static_cast<size_t>(nb32) * 18u;
            auto b_w = rt.alloc_buffer(static_cast<size_t>(kN) * row_bytes);
            auto b_x = rt.alloc_buffer(static_cast<size_t>(kM) * kK * sizeof(float));
            auto b_y = rt.alloc_buffer(static_cast<size_t>(kM) * kN * sizeof(float));
            uint8_t* wp = static_cast<uint8_t*>(b_w.host_ptr);
            float* xp = static_cast<float*>(b_x.host_ptr);
            float* yp = static_cast<float*>(b_y.host_ptr);
            for (uint32_t n = 0; n < kN; ++n) {
                for (uint32_t b = 0; b < nb32; ++b) {
                    uint8_t* blk = wp + n * row_bytes + b * 18u;
                    uint16_t dh = 0x2E66u;
                    std::memcpy(blk, &dh, 2);
                    for (uint32_t l = 0; l < 16; ++l) {
                        blk[2 + l] = static_cast<uint8_t>((((n + b + l) % 15) & 0x0F) | ((((n * 3 + l + 5) % 15) & 0x0F) << 4));
                    }
                }
            }
            for (uint32_t i = 0; i < kM * kK; ++i) xp[i] = std::sin(static_cast<float>(i) * 0.037f) * 0.4f;
            std::memset(yp, 0, b_y.size);

            GemvF32Params pc{kK, kN, kM, 0u};
            void* cb = rt.begin_step_command_buffer();
            void* enc = rt.begin_compute_encoder(cb);
            rt.encoder_set_pipeline(enc, p_g128);
            rt.encoder_set_bytes(enc, &pc, sizeof(pc), 0, cb);
            rt.encoder_set_buffer(enc, &b_w, 0, 1);
            rt.encoder_set_buffer(enc, &b_x, 0, 2);
            rt.encoder_set_buffer(enc, &b_y, 0, 3);
            rt.encoder_dispatch_threadgroups(enc, (kN + 63u) / 64u, (kM + 127u) / 128u, 1u, 128u, 1u, 1u);
            rt.end_encoder(enc);
            const double ms = rt.commit_and_wait(cb);

            uint32_t dbits = (((0x2E66u >> 10) & 0x1Fu) + 112u) << 23 | ((0x2E66u & 0x03FFu) << 13);
            float d_val = 0.0f; std::memcpy(&d_val, &dbits, 4);
            std::vector<float> ref(static_cast<size_t>(kM) * kN, 0.0f);
            float max_abs = 0.0f;
            for (uint32_t m = 0; m < kM; ++m) {
                for (uint32_t n = 0; n < kN; ++n) {
                    double acc = 0.0;
                    for (uint32_t b = 0; b < nb32; ++b) {
                        const uint8_t* blk = wp + n * row_bytes + b * 18u;
                        for (uint32_t l = 0; l < 16; ++l) {
                            acc += (static_cast<int>(blk[2 + l] & 0x0Fu) - 8) * static_cast<double>(d_val) * xp[m * kK + b * 32u + l];
                            acc += (static_cast<int>(blk[2 + l] >> 4u)   - 8) * static_cast<double>(d_val) * xp[m * kK + b * 32u + l + 16u];
                        }
                    }
                    ref[m * kN + n] = static_cast<float>(acc);
                    max_abs = std::max(max_abs, std::fabs(yp[m * kN + n] - ref[m * kN + n]));
                }
            }
            const double cos = cosine_sim(yp, ref.data(), ref.size());
            std::printf("[PARITY] gemm_q4_0_128x64(M=%u,N=%u,K=%u): %.3f ms | finite=%d | maxAbsErr=%.3e | cosSim=%.6f\n",
                        kM, kN, kK, ms, all_finite(yp, ref.size()) ? 1 : 0, max_abs, cos);
            EXPECT_TRUE(all_finite(yp, ref.size()) && max_abs <= 5e-3f && cos >= 0.9999, "gemm_q4_0_128x64 parity");
            rt.free_buffer(b_w); rt.free_buffer(b_x); rt.free_buffer(b_y);
            rt.destroy_pipeline(p_g128);
        }

        // FlashAttention-2 tensor parity: SWA wraparound (hd=256) + Global partial tile (hd=512)
        auto run_tensor_fa_case = [&](const char* fn, uint32_t qTile, uint32_t hd, uint32_t swa, uint32_t basePos, uint32_t batch) {
            auto p_fa = rt.create_pipeline(fn, "gemma4_attn", {}, &err);
            EXPECT_TRUE(p_fa.valid(), (std::string("create ") + fn).c_str());
            if (!p_fa.valid()) return;
            const uint32_t nh = 4u, nkvh = 2u;
            const uint32_t cap = (swa > 0u) ? swa : (basePos + batch);
            auto f32_to_f16 = [](float f) -> uint16_t {
                uint32_t x = 0; std::memcpy(&x, &f, 4);
                uint32_t sign = (x >> 16) & 0x8000u;
                int32_t exp = static_cast<int32_t>((x >> 23) & 0xFFu) - 112;
                uint32_t mant = x & 0x7FFFFFu;
                if (exp <= 0) return static_cast<uint16_t>(sign);
                if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
                return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | (mant >> 13));
            };
            auto f16_to_f32 = [](uint16_t h) -> float {
                uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
                uint32_t exp = (h >> 10) & 0x1Fu;
                uint32_t mant = h & 0x03FFu;
                uint32_t f = (exp == 0) ? sign : (sign | ((exp + 112u) << 23) | (mant << 13));
                float out = 0.0f; std::memcpy(&out, &f, 4); return out;
            };
            auto b_q  = rt.alloc_buffer(size_t(batch) * nh * hd * sizeof(float));
            auto b_kc = rt.alloc_buffer(size_t(cap) * nkvh * hd * sizeof(uint16_t));
            auto b_vc = rt.alloc_buffer(size_t(cap) * nkvh * hd * sizeof(uint16_t));
            auto b_kv = rt.alloc_buffer(size_t(batch) * nkvh * hd * sizeof(uint16_t));
            auto b_vv = rt.alloc_buffer(size_t(batch) * nkvh * hd * sizeof(uint16_t));
            auto b_o  = rt.alloc_buffer(size_t(batch) * nh * hd * sizeof(float));
            float* qp = static_cast<float*>(b_q.host_ptr);
            uint16_t* kcp = static_cast<uint16_t*>(b_kc.host_ptr);
            uint16_t* vcp = static_cast<uint16_t*>(b_vc.host_ptr);
            uint16_t* kvp = static_cast<uint16_t*>(b_kv.host_ptr);
            uint16_t* vvp = static_cast<uint16_t*>(b_vv.host_ptr);
            float* op = static_cast<float*>(b_o.host_ptr);
            for (size_t i = 0; i < size_t(batch) * nh * hd; ++i) qp[i] = std::sin(float(i) * 0.017f) * 0.25f;
            for (size_t i = 0; i < size_t(cap) * nkvh * hd; ++i) {
                kcp[i] = f32_to_f16(std::cos(float(i) * 0.013f) * 0.25f);
                vcp[i] = f32_to_f16(std::sin(float(i) * 0.019f) * 0.35f);
            }
            for (size_t i = 0; i < size_t(batch) * nkvh * hd; ++i) {
                kvp[i] = f32_to_f16(std::cos(float(i + 777) * 0.011f) * 0.25f);
                vvp[i] = f32_to_f16(std::sin(float(i + 777) * 0.023f) * 0.35f);
            }
            std::memset(op, 0, b_o.size);

            struct AttnPc { uint32_t nh, nkvh, hd, basePos, batch, swa, flags; float scale, softcap; uint32_t pad; }
            pc{nh, nkvh, hd, basePos, batch, swa, (swa > 0u ? 1u : 0u) | 32u, 1.0f, 0.0f, 0u};
            void* cb = rt.begin_step_command_buffer();
            void* enc = rt.begin_compute_encoder(cb);
            rt.encoder_set_pipeline(enc, p_fa);
            rt.encoder_set_bytes(enc, &pc, sizeof(pc), 0, cb);
            rt.encoder_set_buffer(enc, &b_q, 0, 1);
            rt.encoder_set_buffer(enc, &b_kc, 0, 2);
            rt.encoder_set_buffer(enc, &b_vc, 0, 3);
            rt.encoder_set_buffer(enc, &b_kv, 0, 4);
            rt.encoder_set_buffer(enc, &b_vv, 0, 5);
            rt.encoder_set_buffer(enc, nullptr, 0, 6);
            rt.encoder_set_buffer(enc, nullptr, 0, 7);
            rt.encoder_set_buffer(enc, &b_o, 0, 8);
            rt.encoder_dispatch_threadgroups(enc, (batch + qTile - 1u) / qTile, nh, 1u, 256u, 1u, 1u);
            rt.end_encoder(enc);
            const double ms = rt.commit_and_wait(cb);

            std::vector<float> ref(size_t(batch) * nh * hd, 0.0f);
            float max_abs = 0.0f;
            for (uint32_t qi = 0; qi < batch; ++qi) {
                uint32_t qPos = basePos + qi;
                uint32_t winMin = (swa > 0u && (qPos + 1u) > swa) ? ((qPos + 1u) - swa) : 0u;
                for (uint32_t qh = 0; qh < nh; ++qh) {
                    uint32_t kvh = qh / (nh / nkvh);
                    std::vector<double> scores;
                    double m = -1e30;
                    for (uint32_t p = winMin; p <= qPos; ++p) {
                        bool ver = (swa > 0u) && (p >= basePos);
                        uint32_t slot = ver ? (p - basePos) : ((swa > 0u) ? (p % swa) : p);
                        const uint16_t* krow = (ver ? kvp : kcp) + (size_t(slot) * nkvh + kvh) * hd;
                        double dp = 0.0;
                        for (uint32_t d = 0; d < hd; ++d) dp += double(qp[(size_t(qi) * nh + qh) * hd + d]) * double(f16_to_f32(krow[d]));
                        scores.push_back(dp);
                        m = std::max(m, dp);
                    }
                    double sum = 0.0;
                    for (double& s : scores) { s = std::exp(s - m); sum += s; }
                    for (uint32_t d = 0; d < hd; ++d) {
                        double acc = 0.0;
                        for (uint32_t idx = 0; idx < scores.size(); ++idx) {
                            uint32_t p = winMin + idx;
                            bool ver = (swa > 0u) && (p >= basePos);
                            uint32_t slot = ver ? (p - basePos) : ((swa > 0u) ? (p % swa) : p);
                            const uint16_t* vrow = (ver ? vvp : vcp) + (size_t(slot) * nkvh + kvh) * hd;
                            acc += (scores[idx] / sum) * double(f16_to_f32(vrow[d]));
                        }
                        size_t oidx = (size_t(qi) * nh + qh) * hd + d;
                        ref[oidx] = static_cast<float>(acc);
                        max_abs = std::max(max_abs, std::fabs(op[oidx] - ref[oidx]));
                    }
                }
            }
            const double cos = cosine_sim(op, ref.data(), ref.size());
            std::printf("[PARITY] %s(hd=%u,swa=%u,pos=%u,B=%u): %.3f ms | finite=%d | maxAbsErr=%.3e | cosSim=%.6f\n",
                        fn, hd, swa, basePos, batch, ms, all_finite(op, ref.size()) ? 1 : 0, max_abs, cos);
            EXPECT_TRUE(all_finite(op, ref.size()) && max_abs <= 5e-3f && cos >= 0.9995, (std::string(fn) + " parity").c_str());
            rt.free_buffer(b_q); rt.free_buffer(b_kc); rt.free_buffer(b_vc);
            rt.free_buffer(b_kv); rt.free_buffer(b_vv); rt.free_buffer(b_o);
            rt.destroy_pipeline(p_fa);
        };
        run_tensor_fa_case("gemma4_flash_attn_tensor_d256", 32u, 256u, 96u, 110u, 45u);
        run_tensor_fa_case("gemma4_flash_attn_tensor_d512", 16u, 512u,  0u, 130u, 37u);
    }

    // 13. Live GPU parity: LeanAttention Stream-K split-sequence decode (FP16 KV, hd=512, seq=1536, num_ctas=64)
    {
        auto p_lean  = rt.create_pipeline("gemma4_lean_attn_streamk", "turboquant_lean_attn", {}, &err);
        auto p_merge = rt.create_pipeline("gemma4_lean_attn_merge",   "turboquant_lean_attn", {}, &err);
        EXPECT_TRUE(p_lean.valid() && p_merge.valid(), "create LeanAttention Stream-K pipelines");
        if (p_lean.valid() && p_merge.valid()) {
            constexpr uint32_t nh = 8u, nkvh = 4u, hd = 512u, seqLen = 1536u, batch = 1u;
            constexpr uint32_t nTasks = batch * nh, maxSplits = 16u, numCtas = 48u;
            auto f32_to_f16 = [](float f) -> uint16_t {
                uint32_t x = 0; std::memcpy(&x, &f, 4);
                uint32_t sign = (x >> 16) & 0x8000u;
                int32_t exp = static_cast<int32_t>((x >> 23) & 0xFFu) - 112;
                uint32_t mant = x & 0x7FFFFFu;
                if (exp <= 0) return static_cast<uint16_t>(sign);
                if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
                return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | (mant >> 13));
            };
            auto f16_to_f32 = [](uint16_t h) -> float {
                uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
                uint32_t exp = (h >> 10) & 0x1Fu;
                uint32_t mant = h & 0x03FFu;
                uint32_t f = (exp == 0) ? sign : (sign | ((exp + 112u) << 23) | (mant << 13));
                float out = 0.0f; std::memcpy(&out, &f, 4); return out;
            };
            auto b_q  = rt.alloc_buffer(size_t(batch) * nh * hd * sizeof(float));
            auto b_kc = rt.alloc_buffer(size_t(seqLen) * nkvh * hd * sizeof(uint16_t));
            auto b_vc = rt.alloc_buffer(size_t(seqLen) * nkvh * hd * sizeof(uint16_t));
            auto b_o  = rt.alloc_buffer(size_t(batch) * nh * hd * sizeof(float));
            auto b_pm = rt.alloc_buffer(size_t(nTasks) * maxSplits * sizeof(float));
            auto b_pl = rt.alloc_buffer(size_t(nTasks) * maxSplits * sizeof(float));
            auto b_po = rt.alloc_buffer(size_t(nTasks) * maxSplits * hd * sizeof(float));
            auto b_tc = rt.alloc_buffer(size_t(nTasks) * sizeof(uint32_t));
            float* qp = static_cast<float*>(b_q.host_ptr);
            uint16_t* kcp = static_cast<uint16_t*>(b_kc.host_ptr);
            uint16_t* vcp = static_cast<uint16_t*>(b_vc.host_ptr);
            float* op = static_cast<float*>(b_o.host_ptr);
            for (size_t i = 0; i < size_t(batch) * nh * hd; ++i) qp[i] = std::sin(float(i) * 0.023f) * 0.15f;
            for (size_t i = 0; i < size_t(seqLen) * nkvh * hd; ++i) {
                kcp[i] = f32_to_f16(std::cos(float(i) * 0.011f) * 0.15f);
                vcp[i] = f32_to_f16(std::sin(float(i) * 0.017f) * 0.35f);
            }
            std::memset(op, 0, b_o.size);
            std::memset(b_tc.host_ptr, 0, b_tc.size);

            struct LeanPc { uint32_t nh, nkvh, hd, base_pos, batch, swa, flags, num_ctas, kv_tile, max_splits; float scale, softcap; uint32_t pad, pad1; }
            pc{nh, nkvh, hd, seqLen - 1u, batch, 0u, 32u, numCtas, 256u, maxSplits, 1.0f, 0.0f, 0u, 0u};

            void* cb = rt.begin_step_command_buffer();
            void* enc = rt.begin_compute_encoder(cb);
            rt.encoder_set_pipeline(enc, p_lean);
            rt.encoder_set_bytes(enc, &pc, sizeof(pc), 0, cb);
            rt.encoder_set_buffer(enc, &b_q, 0, 1);
            rt.encoder_set_buffer(enc, &b_kc, 0, 2);
            rt.encoder_set_buffer(enc, &b_vc, 0, 3);
            rt.encoder_set_buffer(enc, nullptr, 0, 4);
            rt.encoder_set_buffer(enc, nullptr, 0, 5);
            rt.encoder_set_buffer(enc, nullptr, 0, 6);
            rt.encoder_set_buffer(enc, nullptr, 0, 7);
            rt.encoder_set_buffer(enc, &b_o, 0, 8);
            rt.encoder_set_buffer(enc, &b_pm, 0, 9);
            rt.encoder_set_buffer(enc, &b_pl, 0, 10);
            rt.encoder_set_buffer(enc, &b_po, 0, 11);
            rt.encoder_set_buffer(enc, &b_tc, 0, 12);
            rt.encoder_dispatch_threadgroups(enc, numCtas, 1u, 1u, 128u, 1u, 1u);
            rt.encoder_memory_barrier(enc);
            rt.encoder_set_pipeline(enc, p_merge);
            rt.encoder_set_bytes(enc, &pc, sizeof(pc), 0, cb);
            rt.encoder_set_buffer(enc, &b_o, 0, 1);
            rt.encoder_set_buffer(enc, &b_pm, 0, 2);
            rt.encoder_set_buffer(enc, &b_pl, 0, 3);
            rt.encoder_set_buffer(enc, &b_po, 0, 4);
            rt.encoder_set_buffer(enc, &b_tc, 0, 5);
            rt.encoder_dispatch_threadgroups(enc, nTasks, 1u, 1u, 128u, 1u, 1u);
            rt.end_encoder(enc);
            const double ms = rt.commit_and_wait(cb);

            std::vector<float> ref(size_t(nh) * hd, 0.0f);
            float max_abs = 0.0f;
            for (uint32_t qh = 0; qh < nh; ++qh) {
                uint32_t kvh = qh / (nh / nkvh);
                std::vector<double> scores(seqLen, 0.0);
                double m = -1e30;
                for (uint32_t p = 0; p < seqLen; ++p) {
                    const uint16_t* krow = kcp + (size_t(p) * nkvh + kvh) * hd;
                    double dp = 0.0;
                    for (uint32_t d = 0; d < hd; ++d) dp += double(qp[qh * hd + d]) * double(f16_to_f32(krow[d]));
                    scores[p] = dp;
                    m = std::max(m, dp);
                }
                double sum = 0.0;
                for (double& s : scores) { s = std::exp(s - m); sum += s; }
                for (uint32_t d = 0; d < hd; ++d) {
                    double acc = 0.0;
                    for (uint32_t p = 0; p < seqLen; ++p) {
                        const uint16_t* vrow = vcp + (size_t(p) * nkvh + kvh) * hd;
                        acc += (scores[p] / sum) * double(f16_to_f32(vrow[d]));
                    }
                    ref[qh * hd + d] = static_cast<float>(acc);
                    max_abs = std::max(max_abs, std::fabs(op[qh * hd + d] - ref[qh * hd + d]));
                }
            }
            const double cos = cosine_sim(op, ref.data(), ref.size());
            bool counts_reset = true;
            const uint32_t* tcp = static_cast<const uint32_t*>(b_tc.host_ptr);
            for (uint32_t i = 0; i < nTasks; ++i) if (tcp[i] != 0u) counts_reset = false;
            std::printf("[PARITY] gemma4_lean_attn_streamk(FP16,hd=%u,seq=%u,ctas=%u): %.3f ms | finite=%d | maxAbsErr=%.3e | cosSim=%.6f | clean=%d\n",
                        hd, seqLen, numCtas, ms, all_finite(op, ref.size()) ? 1 : 0, max_abs, cos, counts_reset ? 1 : 0);
            EXPECT_TRUE(all_finite(op, ref.size()) && max_abs <= 1e-4f && cos >= 0.99999 && counts_reset, "LeanAttention Stream-K parity");
            rt.free_buffer(b_q); rt.free_buffer(b_kc); rt.free_buffer(b_vc); rt.free_buffer(b_o);
            rt.free_buffer(b_pm); rt.free_buffer(b_pl); rt.free_buffer(b_po); rt.free_buffer(b_tc);
            rt.destroy_pipeline(p_lean); rt.destroy_pipeline(p_merge);
        }
    }

    // 14. Live GPU parity: True 3-bit TurboQuant (2-bit Beta Lloyd-Max + 1-bit QJL) KV Encode + Stream-K Decode
    {
        auto p_enc   = rt.create_pipeline("turboquant_kv_encode",    "turboquant_lean_attn", {}, &err);
        auto p_attn  = rt.create_pipeline("turboquant_attn_streamk", "turboquant_lean_attn", {}, &err);
        auto p_merge = rt.create_pipeline("gemma4_lean_attn_merge",  "turboquant_lean_attn", {}, &err);
        EXPECT_TRUE(p_enc.valid() && p_attn.valid() && p_merge.valid(), "create TurboQuant 3-bit pipelines");
        if (p_enc.valid() && p_attn.valid() && p_merge.valid()) {
            constexpr uint32_t nh = 8u, nkvh = 4u, hd = 512u, seqLen = 1024u, batch = 1u;
            constexpr uint32_t nTasks = batch * nh, maxSplits = 16u, numCtas = 32u;
            constexpr uint32_t slotWords = 1u + 3u * (hd / 32u); // 49 u32 = 196 B vs 1024 B FP16 (5.22x!)
            auto b_q    = rt.alloc_buffer(size_t(batch) * nh * hd * sizeof(float));
            auto b_kin  = rt.alloc_buffer(size_t(seqLen) * nkvh * hd * sizeof(float));
            auto b_vin  = rt.alloc_buffer(size_t(seqLen) * nkvh * hd * sizeof(float));
            auto b_kc   = rt.alloc_buffer(size_t(seqLen) * nkvh * slotWords * sizeof(uint32_t));
            auto b_vc   = rt.alloc_buffer(size_t(seqLen) * nkvh * slotWords * sizeof(uint32_t));
            auto b_o    = rt.alloc_buffer(size_t(batch) * nh * hd * sizeof(float));
            auto b_pm   = rt.alloc_buffer(size_t(nTasks) * maxSplits * sizeof(float));
            auto b_pl   = rt.alloc_buffer(size_t(nTasks) * maxSplits * sizeof(float));
            auto b_po   = rt.alloc_buffer(size_t(nTasks) * maxSplits * hd * sizeof(float));
            auto b_tc   = rt.alloc_buffer(size_t(nTasks) * sizeof(uint32_t));
            float* qp   = static_cast<float*>(b_q.host_ptr);
            float* kinp = static_cast<float*>(b_kin.host_ptr);
            float* vinp = static_cast<float*>(b_vin.host_ptr);
            float* op   = static_cast<float*>(b_o.host_ptr);
            // Plant a strong needle at p=713 so softmax focuses sharply + verify QJL preserves exact recall!
            for (size_t i = 0; i < size_t(nh) * hd; ++i) qp[i] = std::sin(float(i) * 0.031f + 0.4f) * 0.30f;
            for (uint32_t p = 0; p < seqLen; ++p) {
                for (uint32_t kvh = 0; kvh < nkvh; ++kvh) {
                    float* kr = kinp + (size_t(p) * nkvh + kvh) * hd;
                    float* vr = vinp + (size_t(p) * nkvh + kvh) * hd;
                    for (uint32_t d = 0; d < hd; ++d) {
                        uint32_t h = (p * 2654435761u) ^ (kvh * 40503u) ^ (d * 2246822519u);
                        h ^= h >> 15u; h *= 0x2C1B3C6Du; h ^= h >> 12u;
                        float r1 = (float(h & 0xFFFFu) / 32768.0f - 1.0f) * 0.25f;
                        float r2 = (float((h >> 16u) & 0xFFFFu) / 32768.0f - 1.0f) * 0.40f;
                        kr[d] = (p == 713u) ? (qp[(kvh * 2u) * hd + d] * 1.6f) : r1;
                        vr[d] = (p == 713u) ? (std::cos(float(d) * 0.05f + float(kvh)) * 1.2f) : r2;
                    }
                }
            }
            std::memset(op, 0, b_o.size);
            std::memset(b_tc.host_ptr, 0, b_tc.size);

            struct TqEncPc { uint32_t nkvh, hd, batch, base_pos, swa, flags, p0, p1; }
            epc{nkvh, hd, seqLen, 0u, 0u, 0u, 0u, 0u};
            struct LeanPc { uint32_t nh, nkvh, hd, base_pos, batch, swa, flags, num_ctas, kv_tile, max_splits; float scale, softcap; uint32_t pad, pad1; }
            apc{nh, nkvh, hd, seqLen - 1u, batch, 0u, 64u, numCtas, 256u, maxSplits, 1.0f, 0.0f, 0u, 0u};

            void* cb = rt.begin_step_command_buffer();
            void* enc = rt.begin_compute_encoder(cb);
            rt.encoder_set_pipeline(enc, p_enc);
            rt.encoder_set_bytes(enc, &epc, sizeof(epc), 0, cb);
            rt.encoder_set_buffer(enc, &b_kin, 0, 1);
            rt.encoder_set_buffer(enc, &b_vin, 0, 2);
            rt.encoder_set_buffer(enc, &b_kc, 0, 3);
            rt.encoder_set_buffer(enc, &b_vc, 0, 4);
            rt.encoder_dispatch_threadgroups(enc, seqLen, nkvh, 1u, 128u, 1u, 1u);
            rt.encoder_memory_barrier(enc);
            rt.encoder_set_pipeline(enc, p_attn);
            rt.encoder_set_bytes(enc, &apc, sizeof(apc), 0, cb);
            rt.encoder_set_buffer(enc, &b_q, 0, 1);
            rt.encoder_set_buffer(enc, &b_kc, 0, 2);
            rt.encoder_set_buffer(enc, &b_vc, 0, 3);
            rt.encoder_set_buffer(enc, nullptr, 0, 4);
            rt.encoder_set_buffer(enc, nullptr, 0, 5);
            rt.encoder_set_buffer(enc, nullptr, 0, 6);
            rt.encoder_set_buffer(enc, nullptr, 0, 7);
            rt.encoder_set_buffer(enc, &b_o, 0, 8);
            rt.encoder_set_buffer(enc, &b_pm, 0, 9);
            rt.encoder_set_buffer(enc, &b_pl, 0, 10);
            rt.encoder_set_buffer(enc, &b_po, 0, 11);
            rt.encoder_set_buffer(enc, &b_tc, 0, 12);
            rt.encoder_dispatch_threadgroups(enc, numCtas, 1u, 1u, 128u, 1u, 1u);
            rt.encoder_memory_barrier(enc);
            rt.encoder_set_pipeline(enc, p_merge);
            rt.encoder_set_bytes(enc, &apc, sizeof(apc), 0, cb);
            rt.encoder_set_buffer(enc, &b_o, 0, 1);
            rt.encoder_set_buffer(enc, &b_pm, 0, 2);
            rt.encoder_set_buffer(enc, &b_pl, 0, 3);
            rt.encoder_set_buffer(enc, &b_po, 0, 4);
            rt.encoder_set_buffer(enc, &b_tc, 0, 5);
            rt.encoder_dispatch_threadgroups(enc, nTasks, 1u, 1u, 128u, 1u, 1u);
            rt.end_encoder(enc);
            const double ms = rt.commit_and_wait(cb);

            std::vector<float> ref(size_t(nh) * hd, 0.0f);
            for (uint32_t qh = 0; qh < nh; ++qh) {
                uint32_t kvh = qh / (nh / nkvh);
                std::vector<double> scores(seqLen, 0.0);
                double m = -1e30;
                for (uint32_t p = 0; p < seqLen; ++p) {
                    const float* krow = kinp + (size_t(p) * nkvh + kvh) * hd;
                    double dp = 0.0;
                    for (uint32_t d = 0; d < hd; ++d) dp += double(qp[qh * hd + d]) * double(krow[d]);
                    scores[p] = dp;
                    m = std::max(m, dp);
                }
                double sum = 0.0;
                for (double& s : scores) { s = std::exp(s - m); sum += s; }
                for (uint32_t d = 0; d < hd; ++d) {
                    double acc = 0.0;
                    for (uint32_t p = 0; p < seqLen; ++p) {
                        const float* vrow = vinp + (size_t(p) * nkvh + kvh) * hd;
                        acc += (scores[p] / sum) * double(vrow[d]);
                    }
                    ref[qh * hd + d] = static_cast<float>(acc);
                }
            }
            const double cos = cosine_sim(op, ref.data(), ref.size());
            bool counts_reset = true;
            const uint32_t* tcp = static_cast<const uint32_t*>(b_tc.host_ptr);
            for (uint32_t i = 0; i < nTasks; ++i) if (tcp[i] != 0u) counts_reset = false;
            std::printf("[PARITY] turboquant_3bit_streamk(hd=%u,seq=%u,ratio=%.2fx): %.3f ms | finite=%d | cosSim=%.6f | clean=%d\n",
                        hd, seqLen, double(hd * 2u) / double(slotWords * 4u), ms,
                        all_finite(op, ref.size()) ? 1 : 0, cos, counts_reset ? 1 : 0);
            EXPECT_TRUE(all_finite(op, ref.size()) && cos >= 0.96 && counts_reset, "TurboQuant 3-bit Stream-K parity");
            rt.free_buffer(b_q); rt.free_buffer(b_kin); rt.free_buffer(b_vin);
            rt.free_buffer(b_kc); rt.free_buffer(b_vc); rt.free_buffer(b_o);
            rt.free_buffer(b_pm); rt.free_buffer(b_pl); rt.free_buffer(b_po); rt.free_buffer(b_tc);
            rt.destroy_pipeline(p_enc); rt.destroy_pipeline(p_attn); rt.destroy_pipeline(p_merge);
        }
    }

    // 15. Live GPU parity (Metal 4 Neural Accelerator): gemm_f16_64x64 (overwrite & accumulate)
    if (caps.supports_tensor_ops) {
        auto p_f16m = rt.create_pipeline("gemm_f16_64x64", "gemv_f16", {}, &err);
        EXPECT_TRUE(p_f16m.valid(), "create gemm_f16_64x64 pipeline");
        if (p_f16m.valid()) {
            auto f32_to_fp16 = [](float f) -> uint16_t {
                uint32_t x = 0; std::memcpy(&x, &f, 4);
                uint32_t sign = (x >> 16) & 0x8000u;
                int32_t  exp  = static_cast<int32_t>((x >> 23) & 0xFFu) - 127 + 15;
                uint32_t mant = (x >> 13) & 0x03FFu;
                if (exp <= 0) return static_cast<uint16_t>(sign);
                if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
                return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | mant);
            };
            auto fp16_to_f32 = [](uint16_t h) -> float {
                uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
                uint32_t exp  = (h >> 10) & 0x1Fu;
                uint32_t mant = h & 0x03FFu;
                uint32_t bits = (exp == 0u) ? sign : (sign | ((exp + 112u) << 23) | (mant << 13));
                float f = 0.0f; std::memcpy(&f, &bits, 4); return f;
            };

            constexpr uint32_t kM = 96, kN = 160, kK = 256; // non-64-aligned M, N tests tile boundary guards
            auto b_w = rt.alloc_buffer(static_cast<size_t>(kN) * kK * sizeof(uint16_t));
            auto b_x = rt.alloc_buffer(static_cast<size_t>(kM) * kK * sizeof(float));
            auto b_y = rt.alloc_buffer(static_cast<size_t>(kM) * kN * sizeof(float));
            uint16_t* wp = static_cast<uint16_t*>(b_w.host_ptr);
            float*    xp = static_cast<float*>(b_x.host_ptr);
            float*    yp = static_cast<float*>(b_y.host_ptr);
            for (uint32_t i = 0; i < kN * kK; ++i) wp[i] = f32_to_fp16(std::sin(static_cast<float>(i) * 0.019f) * 0.35f);
            for (uint32_t i = 0; i < kM * kK; ++i) xp[i] = std::cos(static_cast<float>(i) * 0.031f) * 0.45f;

            for (uint32_t flags : {0u, 1u}) {
                for (uint32_t i = 0; i < kM * kN; ++i) yp[i] = (flags & 1u) ? (0.25f * std::sin(static_cast<float>(i) * 0.07f)) : 0.0f;
                std::vector<float> y_init(yp, yp + kM * kN);

                GemvF32Params pc{kK, kN, kM, flags};
                void* cb = rt.begin_step_command_buffer();
                void* enc = rt.begin_compute_encoder(cb);
                rt.encoder_set_pipeline(enc, p_f16m);
                rt.encoder_set_bytes(enc, &pc, sizeof(pc), 0, cb);
                rt.encoder_set_buffer(enc, &b_w, 0, 1);
                rt.encoder_set_buffer(enc, &b_x, 0, 2);
                rt.encoder_set_buffer(enc, &b_y, 0, 3);
                rt.encoder_dispatch_threadgroups(enc, (kN + 63u) / 64u, (kM + 63u) / 64u, 1u, 128u, 1u, 1u);
                rt.end_encoder(enc);
                const double ms = rt.commit_and_wait(cb);

                std::vector<float> ref(static_cast<size_t>(kM) * kN, 0.0f);
                float max_abs = 0.0f;
                for (uint32_t m = 0; m < kM; ++m) {
                    for (uint32_t n = 0; n < kN; ++n) {
                        double acc = (flags & 1u) ? static_cast<double>(y_init[m * kN + n]) : 0.0;
                        for (uint32_t k = 0; k < kK; ++k) {
                            acc += static_cast<double>(fp16_to_f32(wp[n * kK + k])) * static_cast<double>(xp[m * kK + k]);
                        }
                        ref[m * kN + n] = static_cast<float>(acc);
                        max_abs = std::max(max_abs, std::fabs(yp[m * kN + n] - ref[m * kN + n]));
                    }
                }
                const double cos = cosine_sim(yp, ref.data(), ref.size());
                std::printf("[PARITY] gemm_f16_64x64(M=%u,N=%u,K=%u,flags=%u): %.3f ms | finite=%d | maxAbsErr=%.3e | cosSim=%.6f\n",
                            kM, kN, kK, flags, ms, all_finite(yp, ref.size()) ? 1 : 0, max_abs, cos);
                EXPECT_TRUE(all_finite(yp, ref.size()) && max_abs <= 5e-3f && cos >= 0.9999, "gemm_f16_64x64 parity");
            }
            rt.free_buffer(b_w); rt.free_buffer(b_x); rt.free_buffer(b_y);
            rt.destroy_pipeline(p_f16m);
        }
    }

    // 16. Live GPU parity: ple_direct_inject Mode 3 (in-place batched Direct PLE prep)
    {
        auto p_ple = rt.create_pipeline("ple_direct_inject", "ple_direct_inject", {}, &err);
        EXPECT_TRUE(p_ple.valid(), "create ple_direct_inject pipeline");
        if (p_ple.valid()) {
            constexpr uint32_t kBatch = 4u, kLayers = 3u, kPleDim = 256u;
            constexpr uint32_t kRows = kBatch * kLayers;
            constexpr float kEps = 1e-6f;
            const float kInvSqrtD = 1.0f / std::sqrt(2560.0f);

            auto b_proj = rt.alloc_buffer(static_cast<size_t>(kRows) * kPleDim * sizeof(float));
            auto b_tok  = rt.alloc_buffer(static_cast<size_t>(kRows) * kPleDim * sizeof(float));
            auto b_norm = rt.alloc_buffer(static_cast<size_t>(kPleDim) * sizeof(float));
            float* pp = static_cast<float*>(b_proj.host_ptr);
            float* tp = static_cast<float*>(b_tok.host_ptr);
            float* np = static_cast<float*>(b_norm.host_ptr);
            std::vector<float> orig_proj(static_cast<size_t>(kRows) * kPleDim);
            for (uint32_t i = 0; i < kRows * kPleDim; ++i) {
                orig_proj[i] = std::sin(static_cast<float>(i) * 0.037f) * 1.7f;
                pp[i] = orig_proj[i];
                tp[i] = std::cos(static_cast<float>(i) * 0.023f) * 0.8f;
            }
            for (uint32_t d = 0; d < kPleDim; ++d) np[d] = 0.75f + 0.5f * std::sin(static_cast<float>(d) * 0.09f);

            struct PlePc {
                uint32_t mode, dim, batch, flags;
                float eps, inv_sqrt_dmodel, layer_output_scale;
                uint32_t pad;
            } pc{3u, kPleDim, kRows, 3u /* has_tok | has_norm */, kEps, kInvSqrtD, 1.0f, 0u};

            void* cb = rt.begin_step_command_buffer();
            void* enc = rt.begin_compute_encoder(cb);
            rt.encoder_set_pipeline(enc, p_ple);
            rt.encoder_set_bytes(enc, &pc, sizeof(pc), 0, cb);
            rt.encoder_set_buffer(enc, &b_proj, 0, 1);
            rt.encoder_set_buffer(enc, &b_tok,  0, 2);
            rt.encoder_set_buffer(enc, &b_norm, 0, 3);
            rt.encoder_set_buffer(enc, nullptr, 0, 4);
            rt.encoder_set_buffer(enc, &b_proj, 0, 5); // in-place!
            rt.encoder_dispatch_threadgroups(enc, kRows, 1u, 1u, 256u, 1u, 1u);
            rt.end_encoder(enc);
            const double ms = rt.commit_and_wait(cb);

            std::vector<float> ref(static_cast<size_t>(kRows) * kPleDim, 0.0f);
            float max_abs = 0.0f;
            const double inv_sqrt2 = 0.7071067811865475;
            for (uint32_t r = 0; r < kRows; ++r) {
                double ss = 0.0;
                for (uint32_t d = 0; d < kPleDim; ++d) {
                    const double v = static_cast<double>(orig_proj[r * kPleDim + d]) * kInvSqrtD;
                    ss += v * v;
                }
                const double inv = 1.0 / std::sqrt(ss / static_cast<double>(kPleDim) + static_cast<double>(kEps));
                for (uint32_t d = 0; d < kPleDim; ++d) {
                    const double pn = static_cast<double>(orig_proj[r * kPleDim + d]) * kInvSqrtD * inv * static_cast<double>(np[d]);
                    const float out = static_cast<float>((static_cast<double>(tp[r * kPleDim + d]) + pn) * inv_sqrt2);
                    ref[r * kPleDim + d] = out;
                    max_abs = std::max(max_abs, std::fabs(pp[r * kPleDim + d] - out));
                }
            }
            const double cos = cosine_sim(pp, ref.data(), ref.size());
            std::printf("[PARITY] ple_direct_inject(Mode3,rows=%u,dim=%u): %.3f ms | finite=%d | maxAbsErr=%.3e | cosSim=%.6f\n",
                        kRows, kPleDim, ms, all_finite(pp, ref.size()) ? 1 : 0, max_abs, cos);
            EXPECT_TRUE(all_finite(pp, ref.size()) && max_abs <= 1e-5f && cos >= 0.999999, "ple_direct_inject Mode 3 parity");
            rt.free_buffer(b_proj); rt.free_buffer(b_tok); rt.free_buffer(b_norm);
            rt.destroy_pipeline(p_ple);
        }
    }

    // 17. Live GPU parity: FlatQuant Kronecker Online Activation Rotation (forward + in-place inverse round-trip)
    {
        auto p_fq = rt.create_pipeline("flatquant_kronecker", "flatquant_kronecker", {}, &err);
        EXPECT_TRUE(p_fq.valid(), "create flatquant_kronecker pipeline");
        if (p_fq.valid()) {
            constexpr uint32_t kB = 4u, kM = 32u, kN = 64u, kDim = kM * kN; // 2048 <= 8192
            auto make_householder = [](uint32_t sz, uint32_t seed) {
                std::vector<float> v(sz);
                double n2 = 0.0;
                for (uint32_t i = 0; i < sz; ++i) {
                    v[i] = std::sin(static_cast<float>((i + 1u) * seed) * 0.37f);
                    n2 += static_cast<double>(v[i]) * v[i];
                }
                std::vector<float> P(sz * sz, 0.0f);
                for (uint32_t r = 0; r < sz; ++r) {
                    for (uint32_t c = 0; c < sz; ++c) {
                        P[r * sz + c] = static_cast<float>((r == c ? 1.0 : 0.0) - 2.0 * v[r] * v[c] / n2);
                    }
                }
                return P;
            };
            const auto pl_h = make_householder(kM, 7u);
            const auto pr_h = make_householder(kN, 13u);

            auto b_x  = rt.alloc_buffer(size_t(kB) * kDim * sizeof(float));
            auto b_pl = rt.alloc_buffer(pl_h.size() * sizeof(float));
            auto b_pr = rt.alloc_buffer(pr_h.size() * sizeof(float));
            auto b_y  = rt.alloc_buffer(size_t(kB) * kDim * sizeof(float));
            std::memcpy(b_pl.host_ptr, pl_h.data(), pl_h.size() * sizeof(float));
            std::memcpy(b_pr.host_ptr, pr_h.data(), pr_h.size() * sizeof(float));
            float* xp = static_cast<float*>(b_x.host_ptr);
            float* yp = static_cast<float*>(b_y.host_ptr);
            std::vector<float> x_orig(size_t(kB) * kDim);
            for (size_t i = 0; i < x_orig.size(); ++i) {
                x_orig[i] = std::cos(static_cast<float>(i) * 0.021f) * 1.5f;
                xp[i] = x_orig[i];
            }

            struct FqPc { uint32_t batch, kron_m, kron_n, mode; };
            FqPc pc_fwd{kB, kM, kN, 0u};
            FqPc pc_inv{kB, kM, kN, 1u};

            // Forward: Y = P_L X P_R^T
            void* cb = rt.begin_step_command_buffer();
            void* enc = rt.begin_compute_encoder(cb);
            rt.encoder_set_pipeline(enc, p_fq);
            rt.encoder_set_bytes(enc, &pc_fwd, sizeof(pc_fwd), 0, cb);
            rt.encoder_set_buffer(enc, &b_x, 0, 1);
            rt.encoder_set_buffer(enc, &b_pl, 0, 2);
            rt.encoder_set_buffer(enc, &b_pr, 0, 3);
            rt.encoder_set_buffer(enc, &b_y, 0, 4);
            rt.encoder_dispatch_threadgroups(enc, kB, 1u, 1u, 128u, 1u, 1u);
            rt.end_encoder(enc);
            const double ms_fwd = rt.commit_and_wait(cb);

            // CPU reference forward
            std::vector<float> ref_fwd(size_t(kB) * kDim, 0.0f);
            float max_fwd = 0.0f;
            for (uint32_t b = 0; b < kB; ++b) {
                std::vector<double> tmp(kDim, 0.0);
                for (uint32_t i = 0; i < kM; ++i) {
                    for (uint32_t k = 0; k < kN; ++k) {
                        double a = 0.0;
                        for (uint32_t j = 0; j < kN; ++j) a += double(x_orig[b * kDim + i * kN + j]) * double(pr_h[k * kN + j]);
                        tmp[i * kN + k] = a;
                    }
                }
                for (uint32_t r = 0; r < kM; ++r) {
                    for (uint32_t k = 0; k < kN; ++k) {
                        double a = 0.0;
                        for (uint32_t i = 0; i < kM; ++i) a += double(pl_h[r * kM + i]) * tmp[i * kN + k];
                        const size_t idx = size_t(b) * kDim + r * kN + k;
                        ref_fwd[idx] = static_cast<float>(a);
                        max_fwd = std::max(max_fwd, std::fabs(yp[idx] - ref_fwd[idx]));
                    }
                }
            }
            const double cos_fwd = cosine_sim(yp, ref_fwd.data(), ref_fwd.size());

            // In-place inverse round-trip: Y = P_L^T Y P_R (must recover X!)
            cb = rt.begin_step_command_buffer();
            enc = rt.begin_compute_encoder(cb);
            rt.encoder_set_pipeline(enc, p_fq);
            rt.encoder_set_bytes(enc, &pc_inv, sizeof(pc_inv), 0, cb);
            rt.encoder_set_buffer(enc, &b_y, 0, 1);
            rt.encoder_set_buffer(enc, &b_pl, 0, 2);
            rt.encoder_set_buffer(enc, &b_pr, 0, 3);
            rt.encoder_set_buffer(enc, &b_y, 0, 4); // in-place!
            rt.encoder_dispatch_threadgroups(enc, kB, 1u, 1u, 128u, 1u, 1u);
            rt.end_encoder(enc);
            const double ms_inv = rt.commit_and_wait(cb);

            float max_rt = 0.0f;
            for (size_t i = 0; i < x_orig.size(); ++i) max_rt = std::max(max_rt, std::fabs(yp[i] - x_orig[i]));
            const double cos_rt = cosine_sim(yp, x_orig.data(), x_orig.size());
            std::printf("[PARITY] flatquant_kronecker(B=%u,%ux%u): fwd=%.3fms maxErr=%.3e cos=%.6f | inv_inplace=%.3fms rtErr=%.3e cos=%.6f\n",
                        kB, kM, kN, ms_fwd, max_fwd, cos_fwd, ms_inv, max_rt, cos_rt);
            EXPECT_TRUE(all_finite(yp, x_orig.size()) && max_fwd <= 1e-5f && cos_fwd >= 0.999999 &&
                        max_rt <= 1e-5f && cos_rt >= 0.999999, "flatquant_kronecker forward & in-place inverse parity");
            rt.free_buffer(b_x); rt.free_buffer(b_pl); rt.free_buffer(b_pr); rt.free_buffer(b_y);
            rt.destroy_pipeline(p_fq);
        }
    }

    // 16. Live GPU parity: WHT-64 + STRIXE2 SoA HTQ2 (2.25 bpw) GEMV + Fused MoE SwiGLU & Down
    {
        auto p_wht  = rt.create_pipeline("wht64_transform_f32",     "strixe2_htq2_gemv", {}, &err);
        auto p_gemv = rt.create_pipeline("strixe2_htq2_gemv",       "strixe2_htq2_gemv", {}, &err);
        auto p_swg  = rt.create_pipeline("strixe2_htq2_moe_swiglu", "strixe2_htq2_gemv", {}, &err);
        auto p_dn   = rt.create_pipeline("strixe2_htq2_moe_down",   "strixe2_htq2_gemv", {}, &err);
        EXPECT_TRUE(p_wht.valid() && p_gemv.valid() && p_swg.valid() && p_dn.valid(),
                    "create STRIXE2 HTQ2 & WHT-64 pipelines");
        if (p_wht.valid() && p_gemv.valid() && p_swg.valid() && p_dn.valid()) {
            constexpr uint32_t kB = 3u, kK = 256u, kN = 128u, kExp = 4u, kTopK = 2u;
            // (a) WHT-64 parity (in-place) + STRIXE2 HTQ2 GEMV parity
            auto b_x    = rt.alloc_buffer(size_t(kB) * kK * sizeof(float));
            auto b_xrot = rt.alloc_buffer(size_t(kB) * kK * sizeof(float));
            auto b_q2   = rt.alloc_buffer(strix::htq2_soa_q2_bytes(kN, kK));
            auto b_sc   = rt.alloc_buffer(strix::htq2_soa_scale_bytes(kN, kK));
            auto b_y    = rt.alloc_buffer(size_t(kB) * kN * sizeof(float));

            float* xp = static_cast<float*>(b_x.host_ptr);
            std::vector<float> x_rot_ref(size_t(kB) * kK);
            for (size_t i = 0; i < size_t(kB) * kK; ++i) xp[i] = std::sin(static_cast<float>(i) * 0.043f) * 1.1f;
            for (uint32_t b = 0; b < kB; ++b) strix::wht64_vector(xp + b * kK, x_rot_ref.data() + b * kK, kK);

            std::vector<float> w_row(kK);
            uint8_t*  q2p = static_cast<uint8_t*>(b_q2.host_ptr);
            uint16_t* scp = static_cast<uint16_t*>(b_sc.host_ptr);
            for (uint32_t n = 0; n < kN; ++n) {
                for (uint32_t k = 0; k < kK; ++k) w_row[k] = std::cos(static_cast<float>(n * 7u + k) * 0.031f) * 0.5f;
                strix::encode_htq2_soa_row(w_row.data(), kK, q2p + n * (kK / 4u), scp + n * (kK / 64u));
            }

            struct WhtPc { uint32_t dim, batch, p0, p1; } wpc{kK, kB, 0u, 0u};
            struct S2GemvPc { uint32_t K, N, B, flags; } gpc{kK, kN, kB, 0u};

            void* cb = rt.begin_step_command_buffer();
            void* enc = rt.begin_compute_encoder(cb);
            rt.encoder_set_pipeline(enc, p_wht);
            rt.encoder_set_bytes(enc, &wpc, sizeof(wpc), 0, cb);
            rt.encoder_set_buffer(enc, &b_x, 0, 1);
            rt.encoder_set_buffer(enc, &b_xrot, 0, 2);
            rt.encoder_dispatch_threadgroups(enc, kK / 64u, kB, 1u, 32u, 1u, 1u);
            rt.encoder_memory_barrier(enc);
            rt.encoder_set_pipeline(enc, p_gemv);
            rt.encoder_set_bytes(enc, &gpc, sizeof(gpc), 0, cb);
            rt.encoder_set_buffer(enc, &b_q2, 0, 1);
            rt.encoder_set_buffer(enc, &b_sc, 0, 2);
            rt.encoder_set_buffer(enc, &b_xrot, 0, 3);
            rt.encoder_set_buffer(enc, &b_y, 0, 4);
            rt.encoder_dispatch_threadgroups(enc, (kN + 3u) / 4u, 1u, kB, 128u, 1u, 1u);
            rt.end_encoder(enc);
            const double ms_g = rt.commit_and_wait(cb);

            const float* xrp = static_cast<const float*>(b_xrot.host_ptr);
            const float* yp  = static_cast<const float*>(b_y.host_ptr);
            float max_wht = 0.0f;
            for (size_t i = 0; i < x_rot_ref.size(); ++i) max_wht = std::max(max_wht, std::fabs(xrp[i] - x_rot_ref[i]));

            std::vector<float> y_ref(size_t(kB) * kN, 0.0f);
            float max_gemv = 0.0f;
            for (uint32_t b = 0; b < kB; ++b) {
                for (uint32_t n = 0; n < kN; ++n) {
                    std::vector<strix::BlockHtq2_64> blks(kK / 64u);
                    for (uint32_t bi = 0; bi < kK / 64u; ++bi) {
                        blks[bi].fp16_scale = scp[n * (kK / 64u) + bi];
                        std::memcpy(blks[bi].q2, q2p + n * (kK / 4u) + bi * 16u, 16u);
                    }
                    y_ref[b * kN + n] = strix::decode_htq2_dot_f32(blks.data(), x_rot_ref.data() + b * kK, kK);
                    max_gemv = std::max(max_gemv, std::fabs(yp[b * kN + n] - y_ref[b * kN + n]));
                }
            }
            const double cos_gemv = cosine_sim(yp, y_ref.data(), y_ref.size());
            std::printf("[PARITY] wht64+strixe2_htq2_gemv(B=%u,K=%u,N=%u): %.3fms | whtErr=%.3e | gemvErr=%.3e cos=%.6f\n",
                        kB, kK, kN, ms_g, max_wht, max_gemv, cos_gemv);
            EXPECT_TRUE(all_finite(xrp, x_rot_ref.size()) && max_wht <= 1e-5f, "wht64_transform_f32 parity");
            EXPECT_TRUE(all_finite(yp, y_ref.size()) && max_gemv <= 1e-4f && cos_gemv >= 0.999999, "strixe2_htq2_gemv parity");

            // (b) Fused MoE SwiGLU + WHT-64 + Weighted Down-Projection on STRIXE2 expert slabs
            const size_t exp_stride = strix::htq2_soa_expert_stride_bytes(kK, kN);
            const size_t gate_bytes = strix::htq2_soa_mat_bytes(kN, kK);
            auto b_exps = rt.alloc_buffer(size_t(kExp) * exp_stride);
            auto b_grps = rt.alloc_buffer(size_t(kExp) * sizeof(strix::StrixExpertGroup));
            auto b_mid  = rt.alloc_buffer(size_t(kB) * kTopK * kN * sizeof(float));
            auto b_mrot = rt.alloc_buffer(size_t(kB) * kTopK * kN * sizeof(float));
            auto b_outp = rt.alloc_buffer(size_t(kB) * kTopK * kK * sizeof(float));

            uint8_t* ep = static_cast<uint8_t*>(b_exps.host_ptr);
            std::vector<float> tmp_dn(kN);
            for (uint32_t e = 0; e < kExp; ++e) {
                uint8_t* ebase = ep + size_t(e) * exp_stride;
                uint8_t* g_q2 = ebase;
                auto*    g_sc = reinterpret_cast<uint16_t*>(ebase + strix::htq2_soa_q2_bytes(kN, kK));
                uint8_t* u_q2 = ebase + gate_bytes;
                auto*    u_sc = reinterpret_cast<uint16_t*>(u_q2 + strix::htq2_soa_q2_bytes(kN, kK));
                uint8_t* d_q2 = ebase + 2u * gate_bytes;
                auto*    d_sc = reinterpret_cast<uint16_t*>(d_q2 + strix::htq2_soa_q2_bytes(kK, kN));
                for (uint32_t n = 0; n < kN; ++n) {
                    for (uint32_t k = 0; k < kK; ++k) w_row[k] = std::sin(float(e * 19u + n * 5u + k) * 0.023f) * 0.4f;
                    strix::encode_htq2_soa_row(w_row.data(), kK, g_q2 + n * (kK / 4u), g_sc + n * (kK / 64u));
                    for (uint32_t k = 0; k < kK; ++k) w_row[k] = std::cos(float(e * 13u + n * 3u + k) * 0.029f) * 0.4f;
                    strix::encode_htq2_soa_row(w_row.data(), kK, u_q2 + n * (kK / 4u), u_sc + n * (kK / 64u));
                }
                for (uint32_t k = 0; k < kK; ++k) {
                    for (uint32_t n = 0; n < kN; ++n) tmp_dn[n] = std::sin(float(e * 11u + k * 7u + n) * 0.019f) * 0.35f;
                    strix::encode_htq2_soa_row(tmp_dn.data(), kN, d_q2 + k * (kN / 4u), d_sc + k * (kN / 64u));
                }
            }

            const uint32_t exp_ids[kB * kTopK] = { 1u, 3u, 1u, 0u, 3u, 1u };
            const float    exp_wts[kB * kTopK] = { 0.6f, 0.4f, 0.55f, 0.45f, 0.7f, 0.3f };
            auto* grps = static_cast<strix::StrixExpertGroup*>(b_grps.host_ptr);
            const uint32_t n_grps = strix::build_expert_groups(exp_ids, exp_wts, kB, kTopK, 1.0f, grps, 5u);

            struct S2SwigluPc { uint64_t expert_stride; uint32_t K, N, num_groups; float swiglu_limit; };
            struct S2DownPc   { uint64_t expert_stride; uint32_t K, N, num_groups, pad; };
            S2SwigluPc spc{exp_stride, kK, kN, n_grps, 10.0f};
            WhtPc      wpc2{kN, kB * kTopK, 0u, 0u};
            S2DownPc   dpc{exp_stride, kK, kN, n_grps, 0u};

            cb = rt.begin_step_command_buffer();
            enc = rt.begin_compute_encoder(cb);
            rt.encoder_set_pipeline(enc, p_swg);
            rt.encoder_set_bytes(enc, &spc, sizeof(spc), 0, cb);
            rt.encoder_set_buffer(enc, &b_exps, 0, 1);
            rt.encoder_set_buffer(enc, &b_xrot, 0, 2);
            rt.encoder_set_buffer(enc, &b_grps, 0, 3);
            rt.encoder_set_buffer(enc, &b_mid, 0, 4);
            rt.encoder_dispatch_threadgroups(enc, (kN + 3u) / 4u, n_grps, 1u, 128u, 1u, 1u);
            rt.encoder_memory_barrier(enc);
            rt.encoder_set_pipeline(enc, p_wht);
            rt.encoder_set_bytes(enc, &wpc2, sizeof(wpc2), 0, cb);
            rt.encoder_set_buffer(enc, &b_mid, 0, 1);
            rt.encoder_set_buffer(enc, &b_mrot, 0, 2);
            rt.encoder_dispatch_threadgroups(enc, kN / 64u, kB * kTopK, 1u, 32u, 1u, 1u);
            rt.encoder_memory_barrier(enc);
            rt.encoder_set_pipeline(enc, p_dn);
            rt.encoder_set_bytes(enc, &dpc, sizeof(dpc), 0, cb);
            rt.encoder_set_buffer(enc, &b_exps, 0, 1);
            rt.encoder_set_buffer(enc, &b_mrot, 0, 2);
            rt.encoder_set_buffer(enc, &b_grps, 0, 3);
            rt.encoder_set_buffer(enc, &b_outp, 0, 4);
            rt.encoder_dispatch_threadgroups(enc, (kK + 3u) / 4u, n_grps, 1u, 128u, 1u, 1u);
            rt.end_encoder(enc);
            const double ms_moe = rt.commit_and_wait(cb);

            // CPU reference for fused MoE SwiGLU -> WHT-64 -> Down
            std::vector<float> outp_ref(size_t(kB) * kTopK * kK, 0.0f);
            float max_moe = 0.0f;
            const float* op_gpu = static_cast<const float*>(b_outp.host_ptr);
            auto dot_soa_ref = [&](const uint8_t* mat_base, uint32_t rows, uint32_t dim_k, uint32_t r, const float* xr) -> float {
                const uint8_t* rq2 = mat_base + size_t(r) * (dim_k / 4u);
                const auto*    rsc = reinterpret_cast<const uint16_t*>(mat_base + strix::htq2_soa_q2_bytes(rows, dim_k)) + size_t(r) * (dim_k / 64u);
                std::vector<strix::BlockHtq2_64> blks(dim_k / 64u);
                for (uint32_t bi = 0; bi < dim_k / 64u; ++bi) {
                    blks[bi].fp16_scale = rsc[bi];
                    std::memcpy(blks[bi].q2, rq2 + bi * 16u, 16u);
                }
                return strix::decode_htq2_dot_f32(blks.data(), xr, dim_k);
            };
            for (uint32_t p = 0; p < kB * kTopK; ++p) {
                const uint32_t tok = p / kTopK;
                const uint32_t eid = exp_ids[p];
                const uint8_t* ebase = ep + size_t(eid) * exp_stride;
                std::vector<float> mid(kN), mid_rot(kN);
                for (uint32_t n = 0; n < kN; ++n) {
                    const float g = std::min(dot_soa_ref(ebase, kN, kK, n, x_rot_ref.data() + tok * kK), 10.0f);
                    const float u = std::clamp(dot_soa_ref(ebase + gate_bytes, kN, kK, n, x_rot_ref.data() + tok * kK), -10.0f, 10.0f);
                    mid[n] = (g / (1.0f + std::exp(-g))) * u;
                }
                strix::wht64_vector(mid.data(), mid_rot.data(), kN);
                for (uint32_t k = 0; k < kK; ++k) {
                    const float d = dot_soa_ref(ebase + 2u * gate_bytes, kK, kN, k, mid_rot.data()) * exp_wts[p];
                    outp_ref[p * kK + k] = d;
                    max_moe = std::max(max_moe, std::fabs(op_gpu[p * kK + k] - d));
                }
            }
            const double cos_moe = cosine_sim(op_gpu, outp_ref.data(), outp_ref.size());
            std::printf("[PARITY] strixe2_htq2_moe(SwiGLU+Down,grps=%u): %.3fms | finite=%d | maxErr=%.3e cos=%.6f\n",
                        n_grps, ms_moe, all_finite(op_gpu, outp_ref.size()) ? 1 : 0, max_moe, cos_moe);
            EXPECT_TRUE(all_finite(op_gpu, outp_ref.size()) && max_moe <= 1e-4f && cos_moe >= 0.999999,
                        "strixe2_htq2_moe SwiGLU+Down parity");

            rt.free_buffer(b_x); rt.free_buffer(b_xrot); rt.free_buffer(b_q2); rt.free_buffer(b_sc); rt.free_buffer(b_y);
            rt.free_buffer(b_exps); rt.free_buffer(b_grps); rt.free_buffer(b_mid); rt.free_buffer(b_mrot); rt.free_buffer(b_outp);
            rt.destroy_pipeline(p_wht); rt.destroy_pipeline(p_gemv); rt.destroy_pipeline(p_swg); rt.destroy_pipeline(p_dn);
        }
    }

    // 18. Live GPU parity: Gemma 4 Wave32 Router Top-K (exact + MoDES Top-P) + Mode 5 Argmax + MoE-Spec Budget + HTQ2 Gemma 4 GeGLU/Down
    {
        auto p_ops   = rt.create_pipeline("gemma4_ops", "gemma4_ops", {}, &err);
        auto p_mbud  = rt.create_pipeline("gemma4_moe_group_experts_budgeted", "gemma4_moe", {}, &err);
        auto p_wht   = rt.create_pipeline("wht64_transform_f32", "strixe2_htq2_gemv", {}, &err);
        auto p_ggegl = rt.create_pipeline("strixe2_htq2_gemma4_geglu_grouped", "strixe2_htq2_gemv", {}, &err);
        auto p_gdown = rt.create_pipeline("strixe2_htq2_gemma4_down_grouped",  "strixe2_htq2_gemv", {}, &err);
        EXPECT_TRUE(p_ops.valid() && p_mbud.valid() && p_wht.valid() && p_ggegl.valid() && p_gdown.valid(),
                    "create Gemma 4 Wave32 router/argmax/MoE-Spec/HTQ2-GeGLU pipelines");
        if (p_ops.valid() && p_mbud.valid() && p_wht.valid() && p_ggegl.valid() && p_gdown.valid()) {
            // (a) Mode 4 Wave32 Router Top-K (exact parity + tie-break) & MoDES Top-P
            constexpr uint32_t kB = 4u, kExp = 128u, kTopK = 8u;
            auto b_logits = rt.alloc_buffer(kB * kExp * sizeof(float));
            auto b_ids    = rt.alloc_buffer(kB * kTopK * sizeof(uint32_t));
            auto b_wts    = rt.alloc_buffer(kB * kTopK * sizeof(float));
            auto b_probs  = rt.alloc_buffer(kB * kExp * sizeof(float));
            float* lp = static_cast<float*>(b_logits.host_ptr);
            for (uint32_t b = 0; b < kB; ++b) {
                for (uint32_t e = 0; e < kExp; ++e) {
                    lp[b * kExp + e] = std::sin(float(b * 37u + e * 11u) * 0.17f) * 2.5f;
                }
                // Create deliberate tie on two high logits to verify lower-index deterministic tie-break
                lp[b * kExp + 5u]  = 4.25f;
                lp[b * kExp + 17u] = 4.25f;
            }
            struct OpsPc { uint32_t mode, sub_op, p0, p1, p2, p3, flags, pad; float f0, f1; };
            OpsPc pcr{4u, 0u, kExp, kTopK, kB, 0u, 0u, 0u, 0.0f, 0.0f};
            void* cb  = rt.begin_step_command_buffer();
            void* enc = rt.begin_compute_encoder(cb);
            rt.encoder_set_pipeline(enc, p_ops);
            rt.encoder_set_bytes(enc, &pcr, sizeof(pcr), 0, cb);
            rt.encoder_set_buffer(enc, &b_logits, 0, 1);
            rt.encoder_set_buffer(enc, nullptr, 0, 2);
            rt.encoder_set_buffer(enc, &b_ids, 0, 3);
            rt.encoder_set_buffer(enc, &b_wts, 0, 4);
            rt.encoder_set_buffer(enc, &b_probs, 0, 5);
            rt.encoder_dispatch_threadgroups(enc, kB, 1u, 1u, 256u, 1u, 1u);
            rt.end_encoder(enc);
            rt.commit_and_wait(cb);

            const uint32_t* id_gpu = static_cast<const uint32_t*>(b_ids.host_ptr);
            const float*    wt_gpu = static_cast<const float*>(b_wts.host_ptr);
            bool topk_exact = true;
            float max_wt_err = 0.0f;
            for (uint32_t b = 0; b < kB; ++b) {
                std::vector<float> pr(kExp);
                float mx = lp[b * kExp];
                for (uint32_t e = 1; e < kExp; ++e) mx = std::max(mx, lp[b * kExp + e]);
                double s = 0.0;
                for (uint32_t e = 0; e < kExp; ++e) { pr[e] = std::exp(lp[b * kExp + e] - mx); s += pr[e]; }
                for (uint32_t e = 0; e < kExp; ++e) pr[e] /= static_cast<float>(s);
                std::vector<uint32_t> order(kExp);
                for (uint32_t e = 0; e < kExp; ++e) order[e] = e;
                std::partial_sort(order.begin(), order.begin() + kTopK, order.end(),
                                  [&](uint32_t a, uint32_t c) { return (pr[a] != pr[c]) ? (pr[a] > pr[c]) : (a < c); });
                float ws = 0.0f;
                for (uint32_t k = 0; k < kTopK; ++k) ws += pr[order[k]];
                for (uint32_t k = 0; k < kTopK; ++k) {
                    if (id_gpu[b * kTopK + k] != order[k]) topk_exact = false;
                    max_wt_err = std::max(max_wt_err, std::fabs(wt_gpu[b * kTopK + k] - pr[order[k]] / ws));
                }
            }
            std::printf("[PARITY] gemma4_ops Wave32 Mode4 TopK: exact_ids=%d maxWtErr=%.3e\n", topk_exact ? 1 : 0, max_wt_err);
            EXPECT_TRUE(topk_exact && max_wt_err <= 1e-5f, "gemma4_ops Wave32 Mode 4 exact parity");

            // (a2) Mode 4 MoDES Top-P skipping (flags |= 16u, f0 = 0.75f on peaked logits -> skips tail experts)
            {
                auto b_mlog = rt.alloc_buffer(kB * kExp * sizeof(float));
                auto b_mids = rt.alloc_buffer(kB * kTopK * sizeof(uint32_t));
                auto b_mwts = rt.alloc_buffer(kB * kTopK * sizeof(float));
                float* mlp = static_cast<float*>(b_mlog.host_ptr);
                for (uint32_t b = 0; b < kB; ++b) {
                    for (uint32_t e = 0; e < kExp; ++e) mlp[b * kExp + e] = -4.0f;
                    mlp[b * kExp + (b * 10u + 1u)] = 5.0f; // dominant ~0.64
                    mlp[b * kExp + (b * 10u + 2u)] = 4.2f; // second ~0.29 -> cumsum ~0.93 >= 0.75 -> stops at 2!
                    mlp[b * kExp + (b * 10u + 3u)] = 2.0f;
                }
                OpsPc pcm{4u, 0u, kExp, kTopK, kB, 0u, 16u, 0u, 0.75f, 0.0f};
                cb = rt.begin_step_command_buffer();
                enc = rt.begin_compute_encoder(cb);
                rt.encoder_set_pipeline(enc, p_ops);
                rt.encoder_set_bytes(enc, &pcm, sizeof(pcm), 0, cb);
                rt.encoder_set_buffer(enc, &b_mlog, 0, 1);
                rt.encoder_set_buffer(enc, nullptr, 0, 2);
                rt.encoder_set_buffer(enc, &b_mids, 0, 3);
                rt.encoder_set_buffer(enc, &b_mwts, 0, 4);
                rt.encoder_set_buffer(enc, &b_probs, 0, 5);
                rt.encoder_dispatch_threadgroups(enc, kB, 1u, 1u, 256u, 1u, 1u);
                rt.end_encoder(enc);
                rt.commit_and_wait(cb);
                const uint32_t* mid_gpu = static_cast<const uint32_t*>(b_mids.host_ptr);
                const float*    mwt_gpu = static_cast<const float*>(b_mwts.host_ptr);
                bool modes_ok = true;
                for (uint32_t b = 0; b < kB; ++b) {
                    uint32_t kept = 0u;
                    float ws = 0.0f;
                    for (uint32_t k = 0; k < kTopK; ++k) {
                        if (mid_gpu[b * kTopK + k] != 0xFFFFFFFFu && mwt_gpu[b * kTopK + k] > 0.0f) ++kept;
                        ws += mwt_gpu[b * kTopK + k];
                    }
                    if (kept != 2u || std::fabs(ws - 1.0f) > 1e-4f) modes_ok = false;
                }
                std::printf("[PARITY] gemma4_ops Wave32 Mode4 MoDES(top_p=0.75): ok=%d\n", modes_ok ? 1 : 0);
                EXPECT_TRUE(modes_ok, "gemma4_ops Wave32 Mode 4 MoDES Top-P skipping & renorm");
                rt.free_buffer(b_mlog); rt.free_buffer(b_mids); rt.free_buffer(b_mwts);
            }

            // (b) Mode 5 Argmax over 32,768 logits
            constexpr uint32_t kArgN = 32768u;
            auto b_arg_in  = rt.alloc_buffer(kArgN * sizeof(float));
            auto b_arg_out = rt.alloc_buffer(sizeof(uint32_t));
            float* aip = static_cast<float*>(b_arg_in.host_ptr);
            for (uint32_t i = 0; i < kArgN; ++i) aip[i] = std::sin(float(i) * 0.013f) * 5.0f;
            aip[21947u] = 9.75f;
            aip[30111u] = 9.75f; // tie: lower index 21947 must win
            OpsPc pca{5u, 0u, kArgN, 0u, 0u, 0u, 0u, 0u, 0.0f, 0.0f};
            cb = rt.begin_step_command_buffer();
            enc = rt.begin_compute_encoder(cb);
            rt.encoder_set_pipeline(enc, p_ops);
            rt.encoder_set_bytes(enc, &pca, sizeof(pca), 0, cb);
            rt.encoder_set_buffer(enc, &b_arg_in, 0, 1);
            rt.encoder_set_buffer(enc, nullptr, 0, 2);
            rt.encoder_set_buffer(enc, &b_arg_out, 0, 3);
            rt.encoder_set_buffer(enc, nullptr, 0, 4);
            rt.encoder_set_buffer(enc, nullptr, 0, 5);
            rt.encoder_dispatch_threadgroups(enc, 1u, 1u, 1u, 256u, 1u, 1u);
            rt.end_encoder(enc);
            rt.commit_and_wait(cb);
            const uint32_t arg_res = static_cast<const uint32_t*>(b_arg_out.host_ptr)[0];
            std::printf("[PARITY] gemma4_ops Mode5 Argmax(N=%u): got=%u expected=21947\n", kArgN, arg_res);
            EXPECT_TRUE(arg_res == 21947u, "gemma4_ops Mode 5 Argmax exact + tie-break");

            // (c) MoE-Spec Budgeted Grouping (B=4, top_k=8 -> 24 distinct experts pruned cleanly to budget=10)
            constexpr uint32_t kBudget = 10u;
            uint32_t* id_mut = static_cast<uint32_t*>(b_ids.host_ptr);
            float*    wt_mut = static_cast<float*>(b_wts.host_ptr);
            for (uint32_t b = 0; b < kB; ++b) {
                float s = 0.0f;
                for (uint32_t k = 0; k < kTopK; ++k) {
                    // Experts 0,1 shared by all tokens; remaining 6 per token are distinct -> 2 + 24 = 26 unique experts!
                    id_mut[b * kTopK + k] = (k < 2u) ? k : (2u + b * 6u + (k - 2u));
                    wt_mut[b * kTopK + k] = 1.0f / float(k + 1u);
                    s += wt_mut[b * kTopK + k];
                }
                for (uint32_t k = 0; k < kTopK; ++k) wt_mut[b * kTopK + k] /= s;
            }
            auto b_ecnt = rt.alloc_buffer(kExp * sizeof(uint32_t));
            auto b_eslt = rt.alloc_buffer(kExp * kB * sizeof(uint32_t));
            struct MoeGrpPc { uint32_t K, N, batch, top_k, exp_stride_elems, x_per_slot, n_experts, max_per_exp; };
            MoeGrpPc mgpc{0u, 0u, kB, kTopK, 0u, kBudget, kExp, kB};
            cb = rt.begin_step_command_buffer();
            enc = rt.begin_compute_encoder(cb);
            rt.encoder_set_pipeline(enc, p_mbud);
            rt.encoder_set_bytes(enc, &mgpc, sizeof(mgpc), 0, cb);
            rt.encoder_set_buffer(enc, &b_ids, 0, 1);
            rt.encoder_set_buffer(enc, &b_wts, 0, 2);
            rt.encoder_set_buffer(enc, &b_ecnt, 0, 3);
            rt.encoder_set_buffer(enc, &b_eslt, 0, 4);
            rt.encoder_dispatch_threadgroups(enc, 1u, 1u, 1u, 256u, 1u, 1u);
            rt.end_encoder(enc);
            rt.commit_and_wait(cb);

            const uint32_t* ec = static_cast<const uint32_t*>(b_ecnt.host_ptr);
            uint32_t n_active = 0u;
            for (uint32_t e = 0; e < kExp; ++e) if (ec[e] > 0u) ++n_active;
            bool w_renorm_ok = true;
            for (uint32_t b = 0; b < kB; ++b) {
                float s = 0.0f;
                for (uint32_t k = 0; k < kTopK; ++k) s += wt_gpu[b * kTopK + k];
                if (std::fabs(s - 1.0f) > 1e-4f) w_renorm_ok = false;
                if (wt_gpu[b * kTopK + 0u] <= 0.0f) w_renorm_ok = false; // top-1 protected!
            }
            std::printf("[PARITY] gemma4_moe_group_experts_budgeted(26->budget=%u): active=%u renorm_ok=%d\n",
                        kBudget, n_active, w_renorm_ok ? 1 : 0);
            EXPECT_TRUE(n_active == kBudget && w_renorm_ok, "MoE-Spec budgeted grouping exact budget & renorm");

            // (d) Gemma 4 HTQ2 Grouped GeGLU + WHT-64 + Down at realistic K_in=704 (non-power-of-two, multiple of 64!)
            constexpr uint32_t kGD = 256u, kGM = 704u, kGExp = 4u, kGB = 2u, kGTK = 2u;
            const size_t g_stride = strix::htq2_soa_expert_stride_bytes(kGD, kGM);
            const size_t g_mat    = strix::htq2_soa_mat_bytes(kGM, kGD);
            auto b_gx   = rt.alloc_buffer(size_t(kGB) * kGD * sizeof(float));
            auto b_gxr  = rt.alloc_buffer(size_t(kGB) * kGD * sizeof(float));
            auto b_gexp = rt.alloc_buffer(size_t(kGExp) * g_stride);
            auto b_gmid = rt.alloc_buffer(size_t(kGB) * kGTK * kGM * sizeof(float));
            auto b_gmr  = rt.alloc_buffer(size_t(kGB) * kGTK * kGM * sizeof(float));
            auto b_gout = rt.alloc_buffer(size_t(kGB) * kGTK * kGD * sizeof(float));
            auto b_gec  = rt.alloc_buffer(kGExp * sizeof(uint32_t));
            auto b_ges  = rt.alloc_buffer(kGExp * kGB * sizeof(uint32_t));

            float* gxp = static_cast<float*>(b_gx.host_ptr);
            std::vector<float> gxr_ref(size_t(kGB) * kGD);
            for (size_t i = 0; i < size_t(kGB) * kGD; ++i) gxp[i] = std::cos(float(i) * 0.031f) * 0.9f;
            for (uint32_t b = 0; b < kGB; ++b) strix::wht64_vector(gxp + b * kGD, gxr_ref.data() + b * kGD, kGD);

            uint8_t* gep = static_cast<uint8_t*>(b_gexp.host_ptr);
            std::vector<float> rw_d(kGD), rw_m(kGM);
            for (uint32_t e = 0; e < kGExp; ++e) {
                uint8_t* eb = gep + size_t(e) * g_stride;
                uint8_t* gq = eb;
                auto*    gs = reinterpret_cast<uint16_t*>(eb + strix::htq2_soa_q2_bytes(kGM, kGD));
                uint8_t* uq = eb + g_mat;
                auto*    us = reinterpret_cast<uint16_t*>(uq + strix::htq2_soa_q2_bytes(kGM, kGD));
                uint8_t* dq = eb + 2u * g_mat;
                auto*    ds = reinterpret_cast<uint16_t*>(dq + strix::htq2_soa_q2_bytes(kGD, kGM));
                for (uint32_t n = 0; n < kGM; ++n) {
                    for (uint32_t k = 0; k < kGD; ++k) rw_d[k] = std::sin(float(e * 17u + n * 3u + k) * 0.021f) * 0.35f;
                    strix::encode_htq2_soa_row(rw_d.data(), kGD, gq + n * (kGD / 4u), gs + n * (kGD / 64u));
                    for (uint32_t k = 0; k < kGD; ++k) rw_d[k] = std::cos(float(e * 13u + n * 5u + k) * 0.019f) * 0.35f;
                    strix::encode_htq2_soa_row(rw_d.data(), kGD, uq + n * (kGD / 4u), us + n * (kGD / 64u));
                }
                for (uint32_t k = 0; k < kGD; ++k) {
                    for (uint32_t n = 0; n < kGM; ++n) rw_m[n] = std::sin(float(e * 11u + k * 7u + n) * 0.017f) * 0.25f;
                    strix::encode_htq2_soa_row(rw_m.data(), kGM, dq + k * (kGM / 4u), ds + k * (kGM / 64u));
                }
            }
            const uint32_t g_ids[kGB * kGTK] = { 1u, 3u, 1u, 2u };
            uint32_t* gecp = static_cast<uint32_t*>(b_gec.host_ptr);
            uint32_t* gesp = static_cast<uint32_t*>(b_ges.host_ptr);
            std::memset(gecp, 0, kGExp * sizeof(uint32_t));
            for (uint32_t s = 0; s < kGB * kGTK; ++s) {
                uint32_t e = g_ids[s];
                gesp[e * kGB + gecp[e]++] = s;
            }

            struct WhtPc2 { uint32_t dim, batch, p0, p1; };
            struct G4HtqPc { uint64_t expert_stride; uint32_t K, N, batch, top_k, n_experts, max_per_exp, flags, pad; };
            WhtPc2  gw1{kGD, kGB, 0u, 0u};
            G4HtqPc ggp{g_stride, kGD, kGM, kGB, kGTK, kGExp, kGB, 0u, 0u};
            WhtPc2  gw2{kGM, kGB * kGTK, 0u, 0u};
            G4HtqPc gdp{g_stride, kGM, kGD, kGB, kGTK, kGExp, kGB, 0u, 0u};

            cb = rt.begin_step_command_buffer();
            enc = rt.begin_compute_encoder(cb);
            rt.encoder_set_pipeline(enc, p_wht);
            rt.encoder_set_bytes(enc, &gw1, sizeof(gw1), 0, cb);
            rt.encoder_set_buffer(enc, &b_gx, 0, 1);
            rt.encoder_set_buffer(enc, &b_gxr, 0, 2);
            rt.encoder_dispatch_threadgroups(enc, kGD / 64u, kGB, 1u, 32u, 1u, 1u);
            rt.encoder_memory_barrier(enc);
            rt.encoder_set_pipeline(enc, p_ggegl);
            rt.encoder_set_bytes(enc, &ggp, sizeof(ggp), 0, cb);
            rt.encoder_set_buffer(enc, &b_gexp, 0, 1);
            rt.encoder_set_buffer(enc, &b_gxr, 0, 2);
            rt.encoder_set_buffer(enc, &b_gec, 0, 3);
            rt.encoder_set_buffer(enc, &b_ges, 0, 4);
            rt.encoder_set_buffer(enc, &b_gmid, 0, 5);
            rt.encoder_dispatch_threadgroups(enc, (kGM + 7u) / 8u, kGExp, 1u, 128u, 1u, 1u);
            rt.encoder_memory_barrier(enc);
            rt.encoder_set_pipeline(enc, p_wht);
            rt.encoder_set_bytes(enc, &gw2, sizeof(gw2), 0, cb);
            rt.encoder_set_buffer(enc, &b_gmid, 0, 1);
            rt.encoder_set_buffer(enc, &b_gmr, 0, 2);
            rt.encoder_dispatch_threadgroups(enc, kGM / 64u, kGB * kGTK, 1u, 32u, 1u, 1u);
            rt.encoder_memory_barrier(enc);
            rt.encoder_set_pipeline(enc, p_gdown);
            rt.encoder_set_bytes(enc, &gdp, sizeof(gdp), 0, cb);
            rt.encoder_set_buffer(enc, &b_gexp, 0, 1);
            rt.encoder_set_buffer(enc, &b_gmr, 0, 2);
            rt.encoder_set_buffer(enc, &b_gec, 0, 3);
            rt.encoder_set_buffer(enc, &b_ges, 0, 4);
            rt.encoder_set_buffer(enc, &b_gout, 0, 5);
            rt.encoder_dispatch_threadgroups(enc, (kGD + 7u) / 8u, kGExp, 1u, 128u, 1u, 1u);
            rt.end_encoder(enc);
            const double ms_g4 = rt.commit_and_wait(cb);

            auto dot_soa_ref2 = [&](const uint8_t* mb, uint32_t rows, uint32_t dk, uint32_t r, const float* xr) -> float {
                const uint8_t* rq2 = mb + size_t(r) * (dk / 4u);
                const auto*    rsc = reinterpret_cast<const uint16_t*>(mb + strix::htq2_soa_q2_bytes(rows, dk)) + size_t(r) * (dk / 64u);
                std::vector<strix::BlockHtq2_64> blks(dk / 64u);
                for (uint32_t bi = 0; bi < dk / 64u; ++bi) {
                    blks[bi].fp16_scale = rsc[bi];
                    std::memcpy(blks[bi].q2, rq2 + bi * 16u, 16u);
                }
                return strix::decode_htq2_dot_f32(blks.data(), xr, dk);
            };
            std::vector<float> gout_ref(size_t(kGB) * kGTK * kGD, 0.0f);
            const float* gout_gpu = static_cast<const float*>(b_gout.host_ptr);
            float max_g4 = 0.0f;
            for (uint32_t s = 0; s < kGB * kGTK; ++s) {
                uint32_t tok = s / kGTK;
                uint32_t eid = g_ids[s];
                const uint8_t* eb = gep + size_t(eid) * g_stride;
                std::vector<float> mid(kGM), mrot(kGM);
                for (uint32_t n = 0; n < kGM; ++n) {
                    float g = dot_soa_ref2(eb, kGM, kGD, n, gxr_ref.data() + tok * kGD);
                    float u = dot_soa_ref2(eb + g_mat, kGM, kGD, n, gxr_ref.data() + tok * kGD);
                    mid[n] = gelu_tanh_ref(g) * u;
                }
                strix::wht64_vector(mid.data(), mrot.data(), kGM);
                for (uint32_t k = 0; k < kGD; ++k) {
                    float d = dot_soa_ref2(eb + 2u * g_mat, kGD, kGM, k, mrot.data());
                    gout_ref[s * kGD + k] = d;
                    max_g4 = std::max(max_g4, std::fabs(gout_gpu[s * kGD + k] - d));
                }
            }
            const double cos_g4 = cosine_sim(gout_gpu, gout_ref.data(), gout_ref.size());
            std::printf("[PARITY] strixe2_htq2_gemma4(GeGLU+Down,K_in=%u): %.3fms | finite=%d | maxErr=%.3e cos=%.6f\n",
                        kGM, ms_g4, all_finite(gout_gpu, gout_ref.size()) ? 1 : 0, max_g4, cos_g4);
            EXPECT_TRUE(all_finite(gout_gpu, gout_ref.size()) && max_g4 <= 1e-4f && cos_g4 >= 0.999999,
                        "strixe2_htq2_gemma4 GeGLU+Down parity");

            rt.free_buffer(b_logits); rt.free_buffer(b_ids); rt.free_buffer(b_wts); rt.free_buffer(b_probs);
            rt.free_buffer(b_arg_in); rt.free_buffer(b_arg_out); rt.free_buffer(b_ecnt); rt.free_buffer(b_eslt);
            rt.free_buffer(b_gx); rt.free_buffer(b_gxr); rt.free_buffer(b_gexp); rt.free_buffer(b_gmid);
            rt.free_buffer(b_gmr); rt.free_buffer(b_gout); rt.free_buffer(b_gec); rt.free_buffer(b_ges);
            rt.destroy_pipeline(p_ops); rt.destroy_pipeline(p_mbud); rt.destroy_pipeline(p_wht);
            rt.destroy_pipeline(p_ggegl); rt.destroy_pipeline(p_gdown);
        }
    }


    // --- Metal 4.1 Q4_0 16x64 / 32x64, Native int4b / int2b, and TQ3 Key Centering Parity ---
    {
        auto f16_to_f32_t = [](uint16_t h) -> float {
            uint32_t s = (h & 0x8000u) << 16;
            uint32_t e = (h >> 10) & 0x1Fu;
            uint32_t m = h & 0x3FFu;
            uint32_t f;
            if (e == 0) f = s;
            else if (e == 31) f = s | 0x7F800000u | (m << 13);
            else f = s | ((e + 112u) << 23) | (m << 13);
            float out; std::memcpy(&out, &f, 4); return out;
        };
        auto f32_to_f16_t = [](float x) -> uint16_t {
            uint32_t f; std::memcpy(&f, &x, 4);
            uint32_t s = (f >> 16) & 0x8000u;
            int32_t  e = static_cast<int32_t>((f >> 23) & 0xFFu) - 112;
            uint32_t m = f & 0x7FFFFFu;
            if (e <= 0) return static_cast<uint16_t>(s);
            if (e >= 31) return static_cast<uint16_t>(s | 0x7C00u);
            return static_cast<uint16_t>(s | (static_cast<uint32_t>(e) << 10) | ((m + 0x1000u) >> 13));
        };

        if (caps.supports_tensor_ops) {
            auto p16 = rt.create_pipeline("gemm_q4_0_16x64", "gemm_q4_0", {}, &err);
            auto p32 = rt.create_pipeline("gemm_q4_0_32x64", "gemm_q4_0", {}, &err);
            EXPECT_TRUE(p16.valid() && p32.valid(), "gemm_q4_0_16x64/32x64 pipelines created");
            if (p16.valid() && p32.valid()) {
                constexpr uint32_t K = 256, N = 128, M = 24, nb32 = K / 32;
                std::vector<uint8_t> wq(size_t(N) * nb32 * 18, 0);
                std::vector<float> wf(size_t(N) * K, 0.0f), xf(size_t(M) * K, 0.0f), yref(size_t(M) * N, 0.0f);
                for (uint32_t n = 0; n < N; ++n) {
                    for (uint32_t b = 0; b < nb32; ++b) {
                        uint16_t dh = f32_to_f16_t(0.05f + 0.01f * float((n + b) % 5));
                        float d = f16_to_f32_t(dh);
                        uint8_t* blk = wq.data() + (size_t(n) * nb32 + b) * 18;
                        std::memcpy(blk, &dh, 2);
                        for (uint32_t j = 0; j < 16; ++j) {
                            uint8_t q0 = uint8_t((n * 3 + b * 5 + j * 7) & 15);
                            uint8_t q1 = uint8_t((n * 5 + b * 2 + j * 3 + 1) & 15);
                            blk[2 + j] = uint8_t(q0 | (q1 << 4));
                            wf[size_t(n) * K + b * 32 + j]      = float(int(q0) - 8) * d;
                            wf[size_t(n) * K + b * 32 + j + 16] = float(int(q1) - 8) * d;
                        }
                    }
                }
                for (size_t i = 0; i < xf.size(); ++i) xf[i] = f16_to_f32_t(f32_to_f16_t(std::sin(float(i) * 0.13f)));
                for (uint32_t m = 0; m < M; ++m)
                    for (uint32_t n = 0; n < N; ++n) {
                        double a = 0.0;
                        for (uint32_t k = 0; k < K; ++k) a += double(wf[size_t(n) * K + k]) * double(xf[size_t(m) * K + k]);
                        yref[size_t(m) * N + n] = float(a);
                    }
                auto bw = rt.alloc_buffer(wq.size()); std::memcpy(bw.host_ptr, wq.data(), wq.size());
                auto bx = rt.alloc_buffer(xf.size() * 4); std::memcpy(bx.host_ptr, xf.data(), xf.size() * 4);
                auto by = rt.alloc_buffer(yref.size() * 4);
                auto run_chk = [&](const strix::MetalComputePipeline& p, uint32_t bm, uint32_t bsz, const char* lbl) {
                    struct { uint32_t K, N, M, flags; } pc{K, N, bsz, 0};
                    std::memset(by.host_ptr, 0, size_t(bsz) * N * 4);
                    void* cb = rt.begin_step_command_buffer();
                    void* en = rt.begin_compute_encoder(cb);
                    rt.encoder_set_pipeline(en, p);
                    rt.encoder_set_bytes(en, &pc, sizeof(pc), 0, cb);
                    rt.encoder_set_buffer(en, &bw, 0, 1);
                    rt.encoder_set_buffer(en, &bx, 0, 2);
                    rt.encoder_set_buffer(en, &by, 0, 3);
                    rt.encoder_dispatch_threadgroups(en, (N + 63u) / 64u, (bsz + bm - 1u) / bm, 1u, 128u, 1u, 1u);
                    rt.end_encoder(en);
                    rt.commit_and_wait(cb);
                    const float* yp = static_cast<const float*>(by.host_ptr);
                    const double cs = cosine_sim(yp, yref.data(), size_t(bsz) * N);
                    std::printf("[PARITY] %s(B=%u): finite=%d cos=%.6f\n", lbl, bsz, all_finite(yp, size_t(bsz) * N) ? 1 : 0, cs);
                    EXPECT_TRUE(all_finite(yp, size_t(bsz) * N) && cs >= 0.99999, lbl);
                };
                run_chk(p16, 16u, 8u,  "gemm_q4_0_16x64");
                run_chk(p16, 16u, 16u, "gemm_q4_0_16x64");
                run_chk(p32, 32u, 24u, "gemm_q4_0_32x64");

                // Verify BK=64 gemm_q4_0_128x64 + cast_f32_to_f16 + half-X Neural Accelerator tiles
                // (Note: on Apple Silicon M1-M6, always run >=500 ms GPU DVFS burn before timing microbenchmarks;
                //  strixe2_htq2 already hits 132.7-141.4 GB/s hot across Gemma 4 shapes with zero padding.)
                auto p128   = rt.create_pipeline("gemm_q4_0_128x64",   "gemm_q4_0", {}, &err);
                auto pcast  = rt.create_pipeline("cast_f32_to_f16",    "gemm_q4_0", {}, &err);
                auto p16h   = rt.create_pipeline("gemm_q4_0_16x64_h",  "gemm_q4_0", {}, &err);
                auto p32h   = rt.create_pipeline("gemm_q4_0_32x64_h",  "gemm_q4_0", {}, &err);
                auto p64h   = rt.create_pipeline("gemm_q4_0_64x64_h",  "gemm_q4_0", {}, &err);
                auto p128h  = rt.create_pipeline("gemm_q4_0_128x64_h", "gemm_q4_0", {}, &err);
                EXPECT_TRUE(p128.valid() && pcast.valid() && p16h.valid() && p32h.valid() && p64h.valid() && p128h.valid(),
                            "gemm_q4_0_128x64 BK=64 and half-X pipelines created");
                if (p128.valid() && pcast.valid() && p16h.valid() && p32h.valid() && p64h.valid() && p128h.valid()) {
                    run_chk(p128, 128u, 24u, "gemm_q4_0_128x64_bk64");
                    auto bxh = rt.alloc_buffer(xf.size() * 2);
                    auto run_chk_h = [&](const strix::MetalComputePipeline& p, uint32_t bm, uint32_t bsz, const char* lbl) {
                        struct { uint32_t K, N, M, flags; } pc{K, N, bsz, 0};
                        std::memset(by.host_ptr, 0, size_t(bsz) * N * 4);
                        void* cb = rt.begin_step_command_buffer();
                        void* en = rt.begin_compute_encoder(cb);
                        rt.encoder_set_pipeline(en, pcast);
                        rt.encoder_set_bytes(en, &pc, sizeof(pc), 0, cb);
                        rt.encoder_set_buffer(en, &bx, 0, 1);
                        rt.encoder_set_buffer(en, &bxh, 0, 2);
                        const uint32_t t4 = (bsz * K + 3u) / 4u;
                        rt.encoder_dispatch_threadgroups(en, (t4 + 255u) / 256u, 1u, 1u, 256u, 1u, 1u);
                        rt.encoder_memory_barrier(en);
                        rt.encoder_set_pipeline(en, p);
                        rt.encoder_set_bytes(en, &pc, sizeof(pc), 0, cb);
                        rt.encoder_set_buffer(en, &bw, 0, 1);
                        rt.encoder_set_buffer(en, &bxh, 0, 2);
                        rt.encoder_set_buffer(en, &by, 0, 3);
                        rt.encoder_dispatch_threadgroups(en, (N + 63u) / 64u, (bsz + bm - 1u) / bm, 1u, 128u, 1u, 1u);
                        rt.end_encoder(en);
                        rt.commit_and_wait(cb);
                        const float* yp = static_cast<const float*>(by.host_ptr);
                        const double cs = cosine_sim(yp, yref.data(), size_t(bsz) * N);
                        std::printf("[PARITY] %s(B=%u): finite=%d cos=%.6f\n", lbl, bsz, all_finite(yp, size_t(bsz) * N) ? 1 : 0, cs);
                        EXPECT_TRUE(all_finite(yp, size_t(bsz) * N) && cs >= 0.99999, lbl);
                    };
                    run_chk_h(p16h,  16u,  16u, "gemm_q4_0_16x64_h");
                    run_chk_h(p32h,  32u,  24u, "gemm_q4_0_32x64_h");
                    run_chk_h(p64h,  64u,  24u, "gemm_q4_0_64x64_h");
                    run_chk_h(p128h, 128u, 24u, "gemm_q4_0_128x64_h");
                    rt.free_buffer(bxh);
                }
                rt.destroy_pipeline(p128); rt.destroy_pipeline(pcast);
                rt.destroy_pipeline(p16h); rt.destroy_pipeline(p32h);
                rt.destroy_pipeline(p64h); rt.destroy_pipeline(p128h);
                rt.free_buffer(bw); rt.free_buffer(bx); rt.free_buffer(by);
            }
            rt.destroy_pipeline(p16); rt.destroy_pipeline(p32);
        }

        if (caps.supports_metal41_packed_ops) {
            auto pi4 = rt.create_pipeline("gemm_int4b_rowscale_m16n64", "gemm_q4_0", {}, &err);
            auto pi2 = rt.create_pipeline("gemm_int2b_rowscale_m16n64", "gemm_q4_0", {}, &err);
            EXPECT_TRUE(pi4.valid() && pi2.valid(), "Metal 4.1 int4b/int2b packed pipelines created");
            if (pi4.valid() && pi2.valid()) {
                constexpr uint32_t K = 256, N = 128, M = 16;
                std::vector<uint8_t> w4(size_t(N) * K / 2, 0), w2(size_t(N) * K / 4, 0);
                std::vector<uint16_t> sc(N, 0), xh(size_t(M) * K, 0);
                std::vector<float> wf4(size_t(N) * K), wf2(size_t(N) * K), xf(size_t(M) * K);
                for (uint32_t n = 0; n < N; ++n) {
                    sc[n] = f32_to_f16_t(0.05f + 0.002f * float(n % 11));
                    float s = f16_to_f32_t(sc[n]);
                    for (uint32_t k = 0; k < K; k += 2) {
                        int q0 = int((n * 3 + k) % 16) - 8;
                        int q1 = int((n * 5 + k + 1) % 16) - 8;
                        w4[size_t(n) * (K / 2) + k / 2] = uint8_t((q0 & 0xF) | ((q1 & 0xF) << 4));
                        wf4[size_t(n) * K + k] = float(q0) * s; wf4[size_t(n) * K + k + 1] = float(q1) * s;
                    }
                    for (uint32_t k = 0; k < K; k += 4) {
                        uint8_t b = 0;
                        for (uint32_t j = 0; j < 4; ++j) {
                            int q = int((n + k + j) % 4) - 2;
                            b |= uint8_t((q & 3) << (j * 2));
                            wf2[size_t(n) * K + k + j] = float(q) * s;
                        }
                        w2[size_t(n) * (K / 4) + k / 4] = b;
                    }
                }
                for (size_t i = 0; i < xf.size(); ++i) { xh[i] = f32_to_f16_t(std::cos(float(i) * 0.07f)); xf[i] = f16_to_f32_t(xh[i]); }
                auto b4 = rt.alloc_buffer(w4.size()); std::memcpy(b4.host_ptr, w4.data(), w4.size());
                auto b2 = rt.alloc_buffer(w2.size()); std::memcpy(b2.host_ptr, w2.data(), w2.size());
                auto bs = rt.alloc_buffer(sc.size() * 2); std::memcpy(bs.host_ptr, sc.data(), sc.size() * 2);
                auto bx = rt.alloc_buffer(xh.size() * 2); std::memcpy(bx.host_ptr, xh.data(), xh.size() * 2);
                auto by = rt.alloc_buffer(size_t(M) * N * 4);
                auto chk_pk = [&](const strix::MetalComputePipeline& p, const strix::MetalBufferRef& bw, const std::vector<float>& wf, const char* lbl) {
                    struct { uint32_t K, N, M, flags; } pc{K, N, M, 0};
                    void* cb = rt.begin_step_command_buffer();
                    void* en = rt.begin_compute_encoder(cb);
                    rt.encoder_set_pipeline(en, p);
                    rt.encoder_set_bytes(en, &pc, sizeof(pc), 0, cb);
                    rt.encoder_set_buffer(en, &bw, 0, 1);
                    rt.encoder_set_buffer(en, &bx, 0, 2);
                    rt.encoder_set_buffer(en, &bs, 0, 3);
                    rt.encoder_set_buffer(en, &by, 0, 4);
                    rt.encoder_dispatch_threadgroups(en, N / 64u, M / 16u, 1u, 128u, 1u, 1u);
                    rt.end_encoder(en);
                    rt.commit_and_wait(cb);
                    std::vector<float> yref(size_t(M) * N, 0.0f);
                    for (uint32_t m = 0; m < M; ++m)
                        for (uint32_t n = 0; n < N; ++n) {
                            double a = 0.0;
                            for (uint32_t k = 0; k < K; ++k) a += double(wf[size_t(n) * K + k]) * double(xf[size_t(m) * K + k]);
                            yref[size_t(m) * N + n] = float(a);
                        }
                    const float* yp = static_cast<const float*>(by.host_ptr);
                    const double cs = cosine_sim(yp, yref.data(), yref.size());
                    std::printf("[PARITY] %s(Metal4.1): finite=%d cos=%.6f\n", lbl, all_finite(yp, yref.size()) ? 1 : 0, cs);
                    EXPECT_TRUE(all_finite(yp, yref.size()) && cs >= 0.99999, lbl);
                };
                chk_pk(pi4, b4, wf4, "gemm_int4b_rowscale_m16n64");
                chk_pk(pi2, b2, wf2, "gemm_int2b_rowscale_m16n64");
                rt.free_buffer(b4); rt.free_buffer(b2); rt.free_buffer(bs); rt.free_buffer(bx); rt.free_buffer(by);
            }
            rt.destroy_pipeline(pi4); rt.destroy_pipeline(pi2);
        }

        // TQ3 per-head Key centering verification (huge DC-offset non-QK-Norm keys!)
        auto ptq_enc_c = rt.create_pipeline("turboquant_kv_encode_centered", "turboquant_lean_attn", {}, &err);
        auto ptq_enc_u = rt.create_pipeline("turboquant_kv_encode",          "turboquant_lean_attn", {}, &err);
        auto ptq_sc    = rt.create_pipeline("turboquant_attn_score_bias_probe", "turboquant_lean_attn", {}, &err);
        EXPECT_TRUE(ptq_enc_c.valid() && ptq_enc_u.valid() && ptq_sc.valid(), "TQ3 centered pipelines created");
        if (ptq_enc_c.valid() && ptq_enc_u.valid() && ptq_sc.valid()) {
            constexpr uint32_t H = 4, HKV = 2, HD = 128, NK = 16;
            const uint32_t slotW = 1u + 3u * (HD >> 5u);
            std::vector<float> q(H * HD), k_in(NK * HKV * HD), v_in(NK * HKV * HD), k_mean(HKV * HD, 0.0f), k_zero(HKV * HD, 0.0f);
            for (uint32_t i = 0; i < q.size(); ++i) q[i] = std::sin(float(i) * 0.19f);
            for (uint32_t p = 0; p < NK; ++p)
                for (uint32_t h = 0; h < HKV; ++h)
                    for (uint32_t d = 0; d < HD; ++d) {
                        // Huge DC offset (+12.0) mimicking non-QK-Norm keys!
                        float dc = (d % 3 == 0) ? 12.0f : ((d % 3 == 1) ? -8.0f : 4.0f);
                        float kv = dc + 0.5f * std::cos(float(p * 17 + h * 7 + d * 3) * 0.31f);
                        k_in[(p * HKV + h) * HD + d] = kv;
                        v_in[(p * HKV + h) * HD + d] = std::sin(float(p + d) * 0.11f);
                        k_mean[h * HD + d] += kv / float(NK);
                    }
            auto bq = rt.alloc_buffer(q.size() * 4); std::memcpy(bq.host_ptr, q.data(), q.size() * 4);
            auto bk = rt.alloc_buffer(k_in.size() * 4); std::memcpy(bk.host_ptr, k_in.data(), k_in.size() * 4);
            auto bv = rt.alloc_buffer(v_in.size() * 4); std::memcpy(bv.host_ptr, v_in.data(), v_in.size() * 4);
            auto bm = rt.alloc_buffer(k_mean.size() * 4); std::memcpy(bm.host_ptr, k_mean.data(), k_mean.size() * 4);
            auto bz = rt.alloc_buffer(k_zero.size() * 4); std::memset(bz.host_ptr, 0, k_zero.size() * 4);
            auto bkc = rt.alloc_buffer(NK * HKV * slotW * 4), bku = rt.alloc_buffer(NK * HKV * slotW * 4);
            auto bvc = rt.alloc_buffer(NK * HKV * slotW * 4), bvu = rt.alloc_buffer(NK * HKV * slotW * 4);
            auto bsc = rt.alloc_buffer(H * NK * 4), bsu = rt.alloc_buffer(H * NK * 4);
            struct { uint32_t n_kv_heads, head_dim, batch, base_pos, swa, flags, p0, p1; } ep{HKV, HD, NK, 0, 0, 0, 0, 0};
            struct { uint32_t n_heads, n_kv_heads, head_dim, base_pos, batch, swa, flags, ncta, tile, msp; float scale, softcap; uint32_t p0, p1; }
                ap{H, HKV, HD, NK, 1, 0, 0, 1, 64, 1, 1.0f / std::sqrt(float(HD)), 0.0f, 0, 0};
            void* cb = rt.begin_step_command_buffer();
            void* en = rt.begin_compute_encoder(cb);
            rt.encoder_set_pipeline(en, ptq_enc_c);
            rt.encoder_set_bytes(en, &ep, sizeof(ep), 0, cb);
            rt.encoder_set_buffer(en, &bk, 0, 1); rt.encoder_set_buffer(en, &bv, 0, 2);
            rt.encoder_set_buffer(en, &bkc, 0, 3); rt.encoder_set_buffer(en, &bvc, 0, 4);
            rt.encoder_set_buffer(en, nullptr, 0, 5); rt.encoder_set_buffer(en, &bm, 0, 6);
            rt.encoder_dispatch_threadgroups(en, HKV, NK, 1u, 128u, 1u, 1u);
            rt.encoder_set_pipeline(en, ptq_enc_u);
            rt.encoder_set_bytes(en, &ep, sizeof(ep), 0, cb);
            rt.encoder_set_buffer(en, &bk, 0, 1); rt.encoder_set_buffer(en, &bv, 0, 2);
            rt.encoder_set_buffer(en, &bku, 0, 3); rt.encoder_set_buffer(en, &bvu, 0, 4);
            rt.encoder_set_buffer(en, nullptr, 0, 5);
            rt.encoder_dispatch_threadgroups(en, HKV, NK, 1u, 128u, 1u, 1u);
            rt.encoder_memory_barrier(en);
            rt.encoder_set_pipeline(en, ptq_sc);
            rt.encoder_set_bytes(en, &ap, sizeof(ap), 0, cb);
            rt.encoder_set_buffer(en, &bq, 0, 1); rt.encoder_set_buffer(en, &bkc, 0, 2);
            rt.encoder_set_buffer(en, &bm, 0, 3); rt.encoder_set_buffer(en, &bsc, 0, 4);
            rt.encoder_dispatch_threadgroups(en, H, 1u, 1u, 128u, 1u, 1u);
            rt.encoder_set_buffer(en, &bku, 0, 2); rt.encoder_set_buffer(en, &bz, 0, 3); rt.encoder_set_buffer(en, &bsu, 0, 4);
            rt.encoder_dispatch_threadgroups(en, H, 1u, 1u, 128u, 1u, 1u);
            rt.end_encoder(en);
            rt.commit_and_wait(cb);

            double mse_c = 0.0, mse_u = 0.0;
            const float* sc_c = static_cast<const float*>(bsc.host_ptr);
            const float* sc_u = static_cast<const float*>(bsu.host_ptr);
            for (uint32_t h = 0; h < H; ++h) {
                uint32_t kvh = h / (H / HKV);
                for (uint32_t p = 0; p < NK; ++p) {
                    double ref = 0.0;
                    for (uint32_t d = 0; d < HD; ++d) ref += double(q[h * HD + d]) * double(k_in[(p * HKV + kvh) * HD + d]);
                    ref /= std::sqrt(double(HD));
                    mse_c += (sc_c[h * NK + p] - ref) * (sc_c[h * NK + p] - ref);
                    mse_u += (sc_u[h * NK + p] - ref) * (sc_u[h * NK + p] - ref);
                }
            }
            mse_c /= double(H * NK); mse_u /= double(H * NK);
            std::printf("[PARITY] tq3_key_centering(non-QKNorm DC): MSE_uncentered=%.4f -> MSE_centered=%.6f (%.1fx lower!)\n",
                        mse_u, mse_c, mse_u / std::max(mse_c, 1e-12));
            EXPECT_TRUE(all_finite(sc_c, H * NK) && mse_c * 50.0 < mse_u, "TQ3 key centering cuts non-QKNorm ScoreMSE >50x");
            rt.free_buffer(bq); rt.free_buffer(bk); rt.free_buffer(bv); rt.free_buffer(bm); rt.free_buffer(bz);
            rt.free_buffer(bkc); rt.free_buffer(bku); rt.free_buffer(bvc); rt.free_buffer(bvu); rt.free_buffer(bsc); rt.free_buffer(bsu);
        }
        rt.destroy_pipeline(ptq_enc_c); rt.destroy_pipeline(ptq_enc_u); rt.destroy_pipeline(ptq_sc);
    }

    // ========================================================================
    // Channel 3 Parity Gates:
    //   1. turboquant_flash_attn_tensor_d{256,512} vs turboquant_attn_streamk
    //      (exact same packed TQ3 KV, incl. staged SWA batch=230 and multi-chunk!)
    //   2. gemma4_moe_gemm_q4_0_grouped_m32n64 vs gemma4_moe_gemv_q4_0_grouped
    // ========================================================================
    if (rt.caps().supports_tensor_ops) {
        auto ptq_enc   = rt.create_pipeline("turboquant_kv_encode",             "turboquant_lean_attn", {}, &err);
        auto ptq_sk    = rt.create_pipeline("turboquant_attn_streamk",          "turboquant_lean_attn", {}, &err);
        auto ptq_qrot  = rt.create_pipeline("turboquant_q_rotate",              "turboquant_lean_attn", {}, &err);
        auto ptq_dec   = rt.create_pipeline("turboquant_kv_decode_half",        "turboquant_lean_attn", {}, &err);
        auto ptq_ounr  = rt.create_pipeline("turboquant_o_unrotate",            "turboquant_lean_attn", {}, &err);
        auto ptq_f256  = rt.create_pipeline("turboquant_flash_attn_tensor_d256","turboquant_lean_attn", {}, &err);
        auto ptq_f512  = rt.create_pipeline("turboquant_flash_attn_tensor_d512","turboquant_lean_attn", {}, &err);
        EXPECT_TRUE(ptq_enc.valid() && ptq_sk.valid() && ptq_qrot.valid() && ptq_dec.valid() &&
                    ptq_ounr.valid() && ptq_f256.valid() && ptq_f512.valid(),
                    "TQ3 flash tensor pipelines compiled");

        auto run_tq_case = [&](const char* name, uint32_t H, uint32_t HKV, uint32_t HD,
                               uint32_t base_pos, uint32_t B, uint32_t swa, bool staged_swa, uint32_t chunk_cap) {
            const uint32_t slotW = 1u + 3u * (HD >> 5u);
            const uint32_t cap   = (swa > 0u) ? swa : (base_pos + B);
            const uint32_t total_kv = base_pos + B;
            std::vector<float> q(B * H * HD), k_all(total_kv * HKV * HD), v_all(total_kv * HKV * HD);
            for (uint32_t i = 0; i < q.size(); ++i) q[i] = 0.5f * std::sin(float(i * 13 + 7) * 0.037f);
            for (uint32_t i = 0; i < k_all.size(); ++i) {
                k_all[i] = 0.6f * std::cos(float(i * 17 + 3) * 0.029f);
                v_all[i] = 0.5f * std::sin(float(i * 11 + 5) * 0.041f);
            }
            auto bq = rt.alloc_buffer(q.size() * 4); std::memcpy(bq.host_ptr, q.data(), q.size() * 4);
            auto bkc = rt.alloc_buffer(size_t(cap) * HKV * slotW * 4); std::memset(bkc.host_ptr, 0, bkc.size);
            auto bvc = rt.alloc_buffer(size_t(cap) * HKV * slotW * 4); std::memset(bvc.host_ptr, 0, bvc.size);
            auto bkv = rt.alloc_buffer(size_t(B) * HKV * slotW * 4); std::memset(bkv.host_ptr, 0, bkv.size);
            auto bvv = rt.alloc_buffer(size_t(B) * HKV * slotW * 4); std::memset(bvv.host_ptr, 0, bvv.size);
            auto bk_in = rt.alloc_buffer(k_all.size() * 4); std::memcpy(bk_in.host_ptr, k_all.data(), k_all.size() * 4);
            auto bv_in = rt.alloc_buffer(v_all.size() * 4); std::memcpy(bv_in.host_ptr, v_all.data(), v_all.size() * 4);
            auto bout_ref = rt.alloc_buffer(q.size() * 4); std::memset(bout_ref.host_ptr, 0, bout_ref.size);
            auto bout_new = rt.alloc_buffer(q.size() * 4); std::memset(bout_new.host_ptr, 0, bout_new.size);
            auto bqr = rt.alloc_buffer(q.size() * 2), bqj = rt.alloc_buffer(q.size() * 2);
            auto bkm = rt.alloc_buffer(size_t(chunk_cap) * HKV * HD * 2);
            auto bkj = rt.alloc_buffer(size_t(chunk_cap) * HKV * HD * 2);
            auto bvr = rt.alloc_buffer(size_t(chunk_cap) * HKV * HD * 2);
            auto bm  = rt.alloc_buffer(size_t(B) * H * 4);
            auto bl  = rt.alloc_buffer(size_t(B) * H * 4);
            auto bo  = rt.alloc_buffer(q.size() * 4);

            struct { uint32_t n_kv_heads, head_dim, batch, base_pos, swa, flags, p0, p1; } ep{};
            struct { uint32_t n_heads, n_kv_heads, head_dim, base_pos, batch, swa, flags, ncta, tile, msp; float scale, softcap; uint32_t p0, p1; } sp{};
            struct { uint32_t n_heads, n_kv_heads, head_dim, base_pos, batch, swa, chunk_start, chunk_len, flags; float scale, softcap; uint32_t p0; } pp{};

            void* cb = rt.begin_step_command_buffer();
            void* en = rt.begin_compute_encoder(cb);
            if (base_pos > 0) {
                ep = {HKV, HD, base_pos, 0, swa, 0u, 0, 0};
                rt.encoder_set_pipeline(en, ptq_enc);
                rt.encoder_set_bytes(en, &ep, sizeof(ep), 0, cb);
                rt.encoder_set_buffer(en, &bk_in, 0, 1); rt.encoder_set_buffer(en, &bv_in, 0, 2);
                rt.encoder_set_buffer(en, &bkc, 0, 3);   rt.encoder_set_buffer(en, &bvc, 0, 4);
                rt.encoder_dispatch_threadgroups(en, base_pos, HKV, 1u, 128u, 1u, 1u);
                rt.encoder_memory_barrier(en);
            }
            ep = {HKV, HD, B, base_pos, staged_swa ? 0u : swa, staged_swa ? 1u : 0u, 0, 0};
            rt.encoder_set_pipeline(en, ptq_enc);
            rt.encoder_set_bytes(en, &ep, sizeof(ep), 0, cb);
            rt.encoder_set_buffer(en, &bk_in, size_t(base_pos) * HKV * HD * 4, 1);
            rt.encoder_set_buffer(en, &bv_in, size_t(base_pos) * HKV * HD * 4, 2);
            rt.encoder_set_buffer(en, staged_swa ? &bkv : &bkc, 0, 3);
            rt.encoder_set_buffer(en, staged_swa ? &bvv : &bvc, 0, 4);
            rt.encoder_dispatch_threadgroups(en, B, HKV, 1u, 128u, 1u, 1u);
            rt.encoder_memory_barrier(en);

            // Reference: turboquant_attn_streamk
            sp = {H, HKV, HD, base_pos, B, swa, (staged_swa ? 1u : 0u) | 64u, B * H, 256u, 1u, 1.0f, 50.0f, 0, 0};
            rt.encoder_set_pipeline(en, ptq_sk);
            rt.encoder_set_bytes(en, &sp, sizeof(sp), 0, cb);
            rt.encoder_set_buffer(en, &bq, 0, 1);
            rt.encoder_set_buffer(en, &bkc, 0, 2); rt.encoder_set_buffer(en, &bvc, 0, 3);
            rt.encoder_set_buffer(en, &bkv, 0, 4); rt.encoder_set_buffer(en, &bvv, 0, 5);
            rt.encoder_set_buffer(en, nullptr, 0, 6); rt.encoder_set_buffer(en, nullptr, 0, 7);
            rt.encoder_set_buffer(en, &bout_ref, 0, 8);
            rt.encoder_set_buffer(en, nullptr, 0, 9); rt.encoder_set_buffer(en, nullptr, 0, 10);
            rt.encoder_set_buffer(en, nullptr, 0, 11); rt.encoder_set_buffer(en, nullptr, 0, 12);
            rt.encoder_dispatch_threadgroups(en, B * H, 1u, 1u, 128u, 1u, 1u);
            rt.encoder_memory_barrier(en);

            // Candidate: q_rotate -> chunked (kv_decode_half + flash_attn_tensor) -> o_unrotate
            pp = {H, HKV, HD, base_pos, B, swa, 0u, 0u, 0u, 1.0f, 50.0f, 0u};
            rt.encoder_set_pipeline(en, ptq_qrot);
            rt.encoder_set_bytes(en, &pp, sizeof(pp), 0, cb);
            rt.encoder_set_buffer(en, &bq, 0, 1);
            rt.encoder_set_buffer(en, &bqr, 0, 2); rt.encoder_set_buffer(en, &bqj, 0, 3);
            rt.encoder_dispatch_threadgroups(en, B, H, 1u, 128u, 1u, 1u);
            rt.encoder_memory_barrier(en);

            const uint32_t kv_min = (swa > 0u && (base_pos + 1u) > swa) ? ((base_pos + 1u) - swa) : 0u;
            const uint32_t kv_max = base_pos + B - 1u;
            auto& fpipe = (HD == 512u) ? ptq_f512 : ptq_f256;
            for (uint32_t cs = kv_min; cs <= kv_max; cs += chunk_cap) {
                const uint32_t clen = std::min(chunk_cap, kv_max + 1u - cs);
                const uint32_t cfl  = (staged_swa ? 1u : 0u) | (cs == kv_min ? 2u : 0u) | ((cs + clen > kv_max) ? 4u : 0u);
                pp = {H, HKV, HD, base_pos, B, swa, cs, clen, cfl, 1.0f, 50.0f, 0u};
                rt.encoder_set_pipeline(en, ptq_dec);
                rt.encoder_set_bytes(en, &pp, sizeof(pp), 0, cb);
                rt.encoder_set_buffer(en, &bkc, 0, 1); rt.encoder_set_buffer(en, &bvc, 0, 2);
                rt.encoder_set_buffer(en, &bkv, 0, 3); rt.encoder_set_buffer(en, &bvv, 0, 4);
                rt.encoder_set_buffer(en, &bkm, 0, 5); rt.encoder_set_buffer(en, &bkj, 0, 6); rt.encoder_set_buffer(en, &bvr, 0, 7);
                rt.encoder_dispatch_threadgroups(en, clen, HKV, 1u, 128u, 1u, 1u);
                rt.encoder_memory_barrier(en);

                rt.encoder_set_pipeline(en, fpipe);
                rt.encoder_set_bytes(en, &pp, sizeof(pp), 0, cb);
                rt.encoder_set_buffer(en, &bqr, 0, 1); rt.encoder_set_buffer(en, &bqj, 0, 2);
                rt.encoder_set_buffer(en, &bkm, 0, 3); rt.encoder_set_buffer(en, &bkj, 0, 4); rt.encoder_set_buffer(en, &bvr, 0, 5);
                rt.encoder_set_buffer(en, &bm, 0, 6);  rt.encoder_set_buffer(en, &bl, 0, 7);  rt.encoder_set_buffer(en, &bo, 0, 8);
                rt.encoder_dispatch_threadgroups(en, (B + 31u) / 32u, H, 1u, 256u, 1u, 1u);
                rt.encoder_memory_barrier(en);
            }
            pp = {H, HKV, HD, base_pos, B, swa, 0u, 0u, 0u, 1.0f, 50.0f, 0u};
            rt.encoder_set_pipeline(en, ptq_ounr);
            rt.encoder_set_bytes(en, &pp, sizeof(pp), 0, cb);
            rt.encoder_set_buffer(en, &bo, 0, 1); rt.encoder_set_buffer(en, &bout_new, 0, 2);
            rt.encoder_dispatch_threadgroups(en, B, H, 1u, 128u, 1u, 1u);
            rt.end_encoder(en);
            rt.commit_and_wait(cb);

            const float* pr = static_cast<const float*>(bout_ref.host_ptr);
            const float* pn = static_cast<const float*>(bout_new.host_ptr);
            double max_abs = 0.0; size_t worst = 0;
            for (size_t i = 0; i < q.size(); ++i) {
                double d = std::fabs(double(pr[i]) - double(pn[i]));
                if (d > max_abs) { max_abs = d; worst = i; }
            }
            double cs_val = cosine_sim(pr, pn, q.size());
            std::printf("[PARITY] %s: cos=%.8f maxAbs=%.6f (idx=%zu ref=%.5f new=%.5f) finite=%d\n",
                        name, cs_val, max_abs, worst, pr[worst], pn[worst], all_finite(pn, q.size()) ? 1 : 0);
            EXPECT_TRUE(all_finite(pn, q.size()) && cs_val >= 0.9999 && max_abs <= 0.02, name);

            rt.free_buffer(bq); rt.free_buffer(bkc); rt.free_buffer(bvc); rt.free_buffer(bkv); rt.free_buffer(bvv);
            rt.free_buffer(bk_in); rt.free_buffer(bv_in); rt.free_buffer(bout_ref); rt.free_buffer(bout_new);
            rt.free_buffer(bqr); rt.free_buffer(bqj); rt.free_buffer(bkm); rt.free_buffer(bkj); rt.free_buffer(bvr);
            rt.free_buffer(bm); rt.free_buffer(bl); rt.free_buffer(bo);
        };

        run_tq_case("tq3_flash_swa_d256_b230",    16, 8, 256,   0, 230, 1024, true,  512);
        run_tq_case("tq3_flash_global_d512_mc",   16, 2, 512, 160,  70,    0, false,  64);
        run_tq_case("tq3_flash_swa_wrap_d256",    16, 8, 256, 980, 100, 1024, true,  512);

        rt.destroy_pipeline(ptq_enc); rt.destroy_pipeline(ptq_sk); rt.destroy_pipeline(ptq_qrot);
        rt.destroy_pipeline(ptq_dec); rt.destroy_pipeline(ptq_ounr); rt.destroy_pipeline(ptq_f256); rt.destroy_pipeline(ptq_f512);

        // 2. gemma4_moe_gemm_q4_0_grouped_m32n64 vs gemma4_moe_gemv_q4_0_grouped
        auto pmg_grp  = rt.create_pipeline("gemma4_moe_group_experts",          "gemma4_moe", {}, &err);
        auto pmg_gemv = rt.create_pipeline("gemma4_moe_gemv_q4_0_grouped",      "gemma4_moe", {}, &err);
        auto pmg_gemm = rt.create_pipeline("gemma4_moe_gemm_q4_0_grouped_m32n64","gemma4_moe", {}, &err);
        EXPECT_TRUE(pmg_grp.valid() && pmg_gemv.valid() && pmg_gemm.valid(), "MoE Q4_0 grouped GEMM compiled");
        {
            const uint32_t K = 128, N = 192, B = 160, TK = 2, NE = 8, max_pe = B;
            const uint32_t nb32 = K / 32;
            const size_t exp_u16 = size_t(N) * nb32 * 9;
            std::vector<uint16_t> W(size_t(NE) * exp_u16);
            for (size_t e = 0; e < NE; ++e) {
                for (size_t r = 0; r < N; ++r) {
                    for (size_t b = 0; b < nb32; ++b) {
                        uint16_t* blk = &W[e * exp_u16 + (r * nb32 + b) * 9];
                        // scale = 0.0625f in half = 0x2C00
                        blk[0] = 0x2C00u;
                        for (int j = 1; j < 9; ++j) blk[j] = uint16_t(((e * 131 + r * 37 + b * 17 + j * 53) & 0xFFFF));
                    }
                }
            }
            std::vector<float> X(B * K);
            for (size_t i = 0; i < X.size(); ++i) X[i] = 0.4f * std::sin(float(i * 7 + 3) * 0.05f);
            std::vector<uint32_t> T(B * TK);
            for (uint32_t b = 0; b < B; ++b) {
                // Force expert 0 to have cnt > 32, expert 7 to have cnt == 0!
                T[b * 2 + 0] = (b < 45) ? 0u : ((b % 6u) + 1u);
                T[b * 2 + 1] = ((b + 2u) % 6u) + 1u;
            }
            auto bw = rt.alloc_buffer(W.size() * 2); std::memcpy(bw.host_ptr, W.data(), W.size() * 2);
            auto bx = rt.alloc_buffer(X.size() * 4); std::memcpy(bx.host_ptr, X.data(), X.size() * 4);
            auto bt = rt.alloc_buffer(T.size() * 4); std::memcpy(bt.host_ptr, T.data(), T.size() * 4);
            auto bc = rt.alloc_buffer(NE * 4);
            auto bs = rt.alloc_buffer(NE * max_pe * 4);
            auto by_ref = rt.alloc_buffer(B * TK * N * 4); std::memset(by_ref.host_ptr, 0, by_ref.size);
            auto by_new = rt.alloc_buffer(B * TK * N * 4); std::memset(by_new.host_ptr, 0, by_new.size);

            struct { uint32_t K, N, batch, top_k, exp_stride_elems, x_per_slot, n_experts, max_per_exp; }
                pc{K, N, B, TK, uint32_t(exp_u16), 0u, NE, max_pe};
            void* cb = rt.begin_step_command_buffer();
            void* en = rt.begin_compute_encoder(cb);
            rt.encoder_set_pipeline(en, pmg_grp);
            rt.encoder_set_bytes(en, &pc, sizeof(pc), 0, cb);
            rt.encoder_set_buffer(en, &bt, 0, 1); rt.encoder_set_buffer(en, &bc, 0, 2); rt.encoder_set_buffer(en, &bs, 0, 3);
            rt.encoder_dispatch_threads(en, NE, 1u, 1u, 128u, 1u, 1u);
            rt.encoder_memory_barrier(en);
            rt.encoder_set_pipeline(en, pmg_gemv);
            rt.encoder_set_bytes(en, &pc, sizeof(pc), 0, cb);
            rt.encoder_set_buffer(en, &bw, 0, 1); rt.encoder_set_buffer(en, &bx, 0, 2);
            rt.encoder_set_buffer(en, &bc, 0, 3); rt.encoder_set_buffer(en, &bs, 0, 4); rt.encoder_set_buffer(en, &by_ref, 0, 5);
            rt.encoder_dispatch_threadgroups(en, (N + 15u) / 16u, NE, 1u, 128u, 1u, 1u);
            rt.encoder_set_pipeline(en, pmg_gemm);
            rt.encoder_set_bytes(en, &pc, sizeof(pc), 0, cb);
            rt.encoder_set_buffer(en, &bw, 0, 1); rt.encoder_set_buffer(en, &bx, 0, 2);
            rt.encoder_set_buffer(en, &bc, 0, 3); rt.encoder_set_buffer(en, &bs, 0, 4); rt.encoder_set_buffer(en, &by_new, 0, 5);
            rt.encoder_dispatch_threadgroups(en, (N + 63u) / 64u, NE, 1u, 128u, 1u, 1u);
            rt.end_encoder(en);
            rt.commit_and_wait(cb);

            const float* pr = static_cast<const float*>(by_ref.host_ptr);
            const float* pn = static_cast<const float*>(by_new.host_ptr);
            const size_t elems = size_t(B) * TK * N;
            double max_abs = 0.0; size_t worst = 0;
            for (size_t i = 0; i < elems; ++i) {
                double d = std::fabs(double(pr[i]) - double(pn[i]));
                if (d > max_abs) { max_abs = d; worst = i; }
            }
            double cs_val = cosine_sim(pr, pn, elems);
            std::printf("[PARITY] moe_q4_0_gemm_grouped_m32n64: cos=%.8f maxAbs=%.6f (idx=%zu ref=%.5f new=%.5f) finite=%d\n",
                        cs_val, max_abs, worst, pr[worst], pn[worst], all_finite(pn, elems) ? 1 : 0);
            EXPECT_TRUE(all_finite(pn, elems) && cs_val >= 0.99999 && max_abs <= 0.01, "MoE Q4_0 GEMM parity");
            rt.free_buffer(bw); rt.free_buffer(bx); rt.free_buffer(bt); rt.free_buffer(bc); rt.free_buffer(bs);
            rt.free_buffer(by_ref); rt.free_buffer(by_new);
        }
        rt.destroy_pipeline(pmg_grp); rt.destroy_pipeline(pmg_gemv); rt.destroy_pipeline(pmg_gemm);
    }

    // ========================================================================
    // Phase 5 Channel C Parity Gates:
    //   1. k8v3_flash_attn_tensor_d{256,512} vs k8v3_attn_streamk
    //      (incl. staged SWA batch=230, multi-chunk global d=512, SWA wrap)
    //   2. k8v3_attn_streamk vs FP32 exact reference (verifies Q8 K + TQ3 V + Sparse-V!)
    //   3. gemv_f16_persist (96 TGs = 8x12 M6 cores) vs gemv_f16 (exact cos=1.0)
    //   4. mtp_pack_next_xh (Q4_0 target tok_embd + shortlist indirection + h_next)
    // ========================================================================
    if (rt.caps().supports_tensor_ops) {
        auto pk_enc  = rt.create_pipeline("k8v3_kv_encode",               "turboquant_lean_attn", {}, &err);
        auto pk_sk   = rt.create_pipeline("k8v3_attn_streamk",            "turboquant_lean_attn", {}, &err);
        auto pk_dec  = rt.create_pipeline("k8v3_kv_decode_half",          "turboquant_lean_attn", {}, &err);
        auto pk_ounr = rt.create_pipeline("turboquant_o_unrotate",        "turboquant_lean_attn", {}, &err);
        auto pk_cast = rt.create_pipeline("cast_f32_to_f16",              "gemm_q4_0",            {}, &err);
        auto pk_f256 = rt.create_pipeline("k8v3_flash_attn_tensor_d256",  "turboquant_lean_attn", {}, &err);
        auto pk_f512 = rt.create_pipeline("k8v3_flash_attn_tensor_d512",  "turboquant_lean_attn", {}, &err);
        auto pk_mrg  = rt.create_pipeline("gemma4_lean_attn_merge",       "turboquant_lean_attn", {}, &err);
        EXPECT_TRUE(pk_enc.valid() && pk_sk.valid() && pk_dec.valid() && pk_ounr.valid() &&
                    pk_cast.valid() && pk_f256.valid() && pk_f512.valid() && pk_mrg.valid(),
                    "K8V3 pipelines compiled");

        auto run_k8v3_case = [&](const char* name, uint32_t H, uint32_t HKV, uint32_t HD,
                                 uint32_t base_pos, uint32_t B, uint32_t swa, bool staged_swa, uint32_t chunk_cap) {
            const uint32_t blk32  = HD >> 5u;
            const uint32_t kSlotW = 9u * blk32;
            const uint32_t vSlotW = 1u + 3u * blk32;
            const uint32_t cap    = (swa > 0u) ? swa : (base_pos + B);
            const uint32_t total_kv = base_pos + B;
            std::vector<float> q(B * H * HD), k_all(total_kv * HKV * HD), v_all(total_kv * HKV * HD);
            for (uint32_t i = 0; i < q.size(); ++i) q[i] = 0.5f * std::sin(float(i * 13 + 7) * 0.037f);
            for (uint32_t i = 0; i < k_all.size(); ++i) {
                k_all[i] = 0.6f * std::cos(float(i * 17 + 3) * 0.029f);
                v_all[i] = 0.5f * std::sin(float(i * 11 + 5) * 0.041f);
            }
            auto bq = rt.alloc_buffer(q.size() * 4); std::memcpy(bq.host_ptr, q.data(), q.size() * 4);
            auto bkc = rt.alloc_buffer(size_t(cap) * HKV * kSlotW * 4); std::memset(bkc.host_ptr, 0, bkc.size);
            auto bvc = rt.alloc_buffer(size_t(cap) * HKV * vSlotW * 4); std::memset(bvc.host_ptr, 0, bvc.size);
            auto bkv = rt.alloc_buffer(size_t(B) * HKV * kSlotW * 4); std::memset(bkv.host_ptr, 0, bkv.size);
            auto bvv = rt.alloc_buffer(size_t(B) * HKV * vSlotW * 4); std::memset(bvv.host_ptr, 0, bvv.size);
            auto bk_in = rt.alloc_buffer(k_all.size() * 4); std::memcpy(bk_in.host_ptr, k_all.data(), k_all.size() * 4);
            auto bv_in = rt.alloc_buffer(v_all.size() * 4); std::memcpy(bv_in.host_ptr, v_all.data(), v_all.size() * 4);
            auto bout_ref = rt.alloc_buffer(q.size() * 4); std::memset(bout_ref.host_ptr, 0, bout_ref.size);
            auto bout_new = rt.alloc_buffer(q.size() * 4); std::memset(bout_new.host_ptr, 0, bout_new.size);
            auto bqh = rt.alloc_buffer(q.size() * 2);
            auto bkh = rt.alloc_buffer(size_t(chunk_cap) * HKV * HD * 2);
            auto bvr = rt.alloc_buffer(size_t(chunk_cap) * HKV * HD * 2);
            auto bm  = rt.alloc_buffer(size_t(B) * H * 4);
            auto bl  = rt.alloc_buffer(size_t(B) * H * 4);
            auto bo  = rt.alloc_buffer(q.size() * 4);

            struct { uint32_t n_kv_heads, head_dim, batch, base_pos, swa, flags, p0, p1; } ep{};
            struct { uint32_t n_heads, n_kv_heads, head_dim, base_pos, batch, swa, flags, ncta, tile, msp; float scale, softcap; uint32_t p0, p1; } sp{};
            struct { uint32_t n_heads, n_kv_heads, head_dim, base_pos, batch, swa, chunk_start, chunk_len, flags; float scale, softcap; uint32_t p0; } pp{};
            struct { uint32_t K, N, B, flags; } cp{uint32_t(q.size()), 1u, 1u, 0u};

            void* cb = rt.begin_step_command_buffer();
            void* en = rt.begin_compute_encoder(cb);
            if (base_pos > 0) {
                ep = {HKV, HD, base_pos, 0, swa, 0u, 0, 0};
                rt.encoder_set_pipeline(en, pk_enc);
                rt.encoder_set_bytes(en, &ep, sizeof(ep), 0, cb);
                rt.encoder_set_buffer(en, &bk_in, 0, 1); rt.encoder_set_buffer(en, &bv_in, 0, 2);
                rt.encoder_set_buffer(en, &bkc, 0, 3);   rt.encoder_set_buffer(en, &bvc, 0, 4);
                rt.encoder_dispatch_threadgroups(en, base_pos, HKV, 1u, 128u, 1u, 1u);
                rt.encoder_memory_barrier(en);
            }
            ep = {HKV, HD, B, base_pos, staged_swa ? 0u : swa, staged_swa ? 1u : 0u, 0, 0};
            rt.encoder_set_pipeline(en, pk_enc);
            rt.encoder_set_bytes(en, &ep, sizeof(ep), 0, cb);
            rt.encoder_set_buffer(en, &bk_in, size_t(base_pos) * HKV * HD * 4, 1);
            rt.encoder_set_buffer(en, &bv_in, size_t(base_pos) * HKV * HD * 4, 2);
            rt.encoder_set_buffer(en, staged_swa ? &bkv : &bkc, 0, 3);
            rt.encoder_set_buffer(en, staged_swa ? &bvv : &bvc, 0, 4);
            rt.encoder_dispatch_threadgroups(en, B, HKV, 1u, 128u, 1u, 1u);
            rt.encoder_memory_barrier(en);

            sp = {H, HKV, HD, base_pos, B, swa, (staged_swa ? 1u : 0u) | 64u, B * H, 256u, 1u, 1.0f, 50.0f, 0, 0};
            rt.encoder_set_pipeline(en, pk_sk);
            rt.encoder_set_bytes(en, &sp, sizeof(sp), 0, cb);
            rt.encoder_set_buffer(en, &bq, 0, 1);
            rt.encoder_set_buffer(en, &bkc, 0, 2); rt.encoder_set_buffer(en, &bvc, 0, 3);
            rt.encoder_set_buffer(en, &bkv, 0, 4); rt.encoder_set_buffer(en, &bvv, 0, 5);
            rt.encoder_set_buffer(en, nullptr, 0, 6); rt.encoder_set_buffer(en, nullptr, 0, 7);
            rt.encoder_set_buffer(en, &bout_ref, 0, 8);
            rt.encoder_set_buffer(en, nullptr, 0, 9); rt.encoder_set_buffer(en, nullptr, 0, 10);
            rt.encoder_set_buffer(en, nullptr, 0, 11); rt.encoder_set_buffer(en, nullptr, 0, 12);
            rt.encoder_dispatch_threadgroups(en, B * H, 1u, 1u, 128u, 1u, 1u);
            rt.encoder_memory_barrier(en);

            rt.encoder_set_pipeline(en, pk_cast);
            rt.encoder_set_bytes(en, &cp, sizeof(cp), 0, cb);
            rt.encoder_set_buffer(en, &bq, 0, 1); rt.encoder_set_buffer(en, &bqh, 0, 2);
            rt.encoder_dispatch_threadgroups(en, ((uint32_t(q.size()) + 3u) / 4u + 255u) / 256u, 1u, 1u, 256u, 1u, 1u);
            rt.encoder_memory_barrier(en);

            const uint32_t kv_min = (swa > 0u && (base_pos + 1u) > swa) ? ((base_pos + 1u) - swa) : 0u;
            const uint32_t kv_max = base_pos + B - 1u;
            auto& fpipe = (HD == 512u) ? pk_f512 : pk_f256;
            for (uint32_t cs = kv_min; cs <= kv_max; cs += chunk_cap) {
                const uint32_t clen = std::min(chunk_cap, kv_max + 1u - cs);
                const uint32_t cfl  = (staged_swa ? 1u : 0u) | (cs == kv_min ? 2u : 0u) | ((cs + clen > kv_max) ? 4u : 0u);
                pp = {H, HKV, HD, base_pos, B, swa, cs, clen, cfl, 1.0f, 50.0f, 0u};
                rt.encoder_set_pipeline(en, pk_dec);
                rt.encoder_set_bytes(en, &pp, sizeof(pp), 0, cb);
                rt.encoder_set_buffer(en, &bkc, 0, 1); rt.encoder_set_buffer(en, &bvc, 0, 2);
                rt.encoder_set_buffer(en, &bkv, 0, 3); rt.encoder_set_buffer(en, &bvv, 0, 4);
                rt.encoder_set_buffer(en, &bkh, 0, 5); rt.encoder_set_buffer(en, &bvr, 0, 6);
                rt.encoder_dispatch_threadgroups(en, clen, HKV, 1u, 128u, 1u, 1u);
                rt.encoder_memory_barrier(en);

                rt.encoder_set_pipeline(en, fpipe);
                rt.encoder_set_bytes(en, &pp, sizeof(pp), 0, cb);
                rt.encoder_set_buffer(en, &bqh, 0, 1); rt.encoder_set_buffer(en, &bkh, 0, 2);
                rt.encoder_set_buffer(en, &bvr, 0, 3);
                rt.encoder_set_buffer(en, &bm, 0, 4); rt.encoder_set_buffer(en, &bl, 0, 5); rt.encoder_set_buffer(en, &bo, 0, 6);
                rt.encoder_dispatch_threadgroups(en, (B + 31u) / 32u, H, 1u, 256u, 1u, 1u);
                rt.encoder_memory_barrier(en);
            }
            pp = {H, HKV, HD, base_pos, B, swa, 0u, 0u, 0u, 1.0f, 50.0f, 0u};
            rt.encoder_set_pipeline(en, pk_ounr);
            rt.encoder_set_bytes(en, &pp, sizeof(pp), 0, cb);
            rt.encoder_set_buffer(en, &bo, 0, 1); rt.encoder_set_buffer(en, &bout_new, 0, 2);
            rt.encoder_dispatch_threadgroups(en, B, H, 1u, 128u, 1u, 1u);
            rt.end_encoder(en);
            rt.commit_and_wait(cb);

            const float* pr = static_cast<const float*>(bout_ref.host_ptr);
            const float* pn = static_cast<const float*>(bout_new.host_ptr);
            double max_abs = 0.0; size_t worst = 0;
            for (size_t i = 0; i < q.size(); ++i) {
                double d = std::fabs(double(pr[i]) - double(pn[i]));
                if (d > max_abs) { max_abs = d; worst = i; }
            }
            double cs_val = cosine_sim(pr, pn, q.size());
            std::printf("[PARITY] %s: cos=%.8f maxAbs=%.6f (idx=%zu ref=%.5f new=%.5f) finite=%d\n",
                        name, cs_val, max_abs, worst, pr[worst], pn[worst], all_finite(pn, q.size()) ? 1 : 0);
            EXPECT_TRUE(all_finite(pn, q.size()) && cs_val >= 0.9999 && max_abs <= 0.02, name);

            rt.free_buffer(bq); rt.free_buffer(bkc); rt.free_buffer(bvc); rt.free_buffer(bkv); rt.free_buffer(bvv);
            rt.free_buffer(bk_in); rt.free_buffer(bv_in); rt.free_buffer(bout_ref); rt.free_buffer(bout_new);
            rt.free_buffer(bqh); rt.free_buffer(bkh); rt.free_buffer(bvr);
            rt.free_buffer(bm); rt.free_buffer(bl); rt.free_buffer(bo);
        };

        run_k8v3_case("k8v3_flash_swa_d256_b230",   16, 8, 256,   0, 230, 1024, true,  512);
        run_k8v3_case("k8v3_flash_global_d512_mc",  16, 2, 512, 160,  70,    0, false,  64);
        run_k8v3_case("k8v3_flash_swa_wrap_d256",   16, 8, 256, 980, 100, 1024, true,  512);

        // Sparse-V needle recall vs exact FP32 reference (strong needle forces >99% keys skipped by score < mVal - 11.5!)
        {
            constexpr uint32_t H = 8u, HKV = 4u, HD = 512u, seqLen = 1024u, nCtas = 32u, maxSp = 16u;
            constexpr uint32_t blk32 = HD >> 5u, kSlotW = 9u * blk32, vSlotW = 1u + 3u * blk32;
            std::vector<float> q(H * HD), k_all(seqLen * HKV * HD), v_all(seqLen * HKV * HD);
            for (size_t i = 0; i < q.size(); ++i) q[i] = std::sin(float(i) * 0.031f + 0.4f) * 0.45f;
            for (uint32_t p = 0; p < seqLen; ++p) {
                for (uint32_t kvh = 0; kvh < HKV; ++kvh) {
                    float* kr = &k_all[(size_t(p) * HKV + kvh) * HD];
                    float* vr = &v_all[(size_t(p) * HKV + kvh) * HD];
                    for (uint32_t d = 0; d < HD; ++d) {
                        uint32_t h = (p * 2654435761u) ^ (kvh * 40503u) ^ (d * 2246822519u);
                        h ^= h >> 15u; h *= 0x2C1B3C6Du; h ^= h >> 12u;
                        kr[d] = (p == 517u) ? (q[(kvh * 2u) * HD + d] * 2.5f) : ((float(h & 0xFFFFu) / 32768.0f - 1.0f) * 0.15f);
                        vr[d] = (p == 517u) ? (std::cos(float(d) * 0.05f + float(kvh)) * 1.2f) : ((float((h >> 16u) & 0xFFFFu) / 32768.0f - 1.0f) * 0.35f);
                    }
                }
            }
            auto bq = rt.alloc_buffer(q.size() * 4); std::memcpy(bq.host_ptr, q.data(), q.size() * 4);
            auto bkin = rt.alloc_buffer(k_all.size() * 4); std::memcpy(bkin.host_ptr, k_all.data(), k_all.size() * 4);
            auto bvin = rt.alloc_buffer(v_all.size() * 4); std::memcpy(bvin.host_ptr, v_all.data(), v_all.size() * 4);
            auto bkc = rt.alloc_buffer(size_t(seqLen) * HKV * kSlotW * 4);
            auto bvc = rt.alloc_buffer(size_t(seqLen) * HKV * vSlotW * 4);
            auto bo = rt.alloc_buffer(q.size() * 4); std::memset(bo.host_ptr, 0, bo.size);
            auto bpm = rt.alloc_buffer(H * maxSp * 4);
            auto bpl = rt.alloc_buffer(H * maxSp * 4);
            auto bpo = rt.alloc_buffer(H * maxSp * HD * 4);
            auto btc = rt.alloc_buffer(H * 4); std::memset(btc.host_ptr, 0, btc.size);

            struct { uint32_t nkvh, hd, batch, base_pos, swa, flags, p0, p1; } ep{HKV, HD, seqLen, 0u, 0u, 0u, 0u, 0u};
            struct { uint32_t nh, nkvh, hd, base_pos, batch, swa, flags, ncta, tile, msp; float scale, softcap; uint32_t p0, p1; }
                ap{H, HKV, HD, seqLen - 1u, 1u, 0u, 64u, nCtas, 256u, maxSp, 1.0f, 0.0f, 0u, 0u};
            void* cb = rt.begin_step_command_buffer();
            void* en = rt.begin_compute_encoder(cb);
            rt.encoder_set_pipeline(en, pk_enc);
            rt.encoder_set_bytes(en, &ep, sizeof(ep), 0, cb);
            rt.encoder_set_buffer(en, &bkin, 0, 1); rt.encoder_set_buffer(en, &bvin, 0, 2);
            rt.encoder_set_buffer(en, &bkc, 0, 3);  rt.encoder_set_buffer(en, &bvc, 0, 4);
            rt.encoder_dispatch_threadgroups(en, seqLen, HKV, 1u, 128u, 1u, 1u);
            rt.encoder_memory_barrier(en);
            rt.encoder_set_pipeline(en, pk_sk);
            rt.encoder_set_bytes(en, &ap, sizeof(ap), 0, cb);
            rt.encoder_set_buffer(en, &bq, 0, 1);
            rt.encoder_set_buffer(en, &bkc, 0, 2); rt.encoder_set_buffer(en, &bvc, 0, 3);
            rt.encoder_set_buffer(en, nullptr, 0, 4); rt.encoder_set_buffer(en, nullptr, 0, 5);
            rt.encoder_set_buffer(en, nullptr, 0, 6); rt.encoder_set_buffer(en, nullptr, 0, 7);
            rt.encoder_set_buffer(en, &bo, 0, 8);
            rt.encoder_set_buffer(en, &bpm, 0, 9); rt.encoder_set_buffer(en, &bpl, 0, 10);
            rt.encoder_set_buffer(en, &bpo, 0, 11); rt.encoder_set_buffer(en, &btc, 0, 12);
            rt.encoder_dispatch_threadgroups(en, nCtas, 1u, 1u, 128u, 1u, 1u);
            rt.encoder_memory_barrier(en);
            rt.encoder_set_pipeline(en, pk_mrg);
            rt.encoder_set_bytes(en, &ap, sizeof(ap), 0, cb);
            rt.encoder_set_buffer(en, &bo, 0, 1);
            rt.encoder_set_buffer(en, &bpm, 0, 2); rt.encoder_set_buffer(en, &bpl, 0, 3);
            rt.encoder_set_buffer(en, &bpo, 0, 4); rt.encoder_set_buffer(en, &btc, 0, 5);
            rt.encoder_dispatch_threadgroups(en, H, 1u, 1u, 128u, 1u, 1u);
            rt.end_encoder(en);
            rt.commit_and_wait(cb);

            std::vector<float> ref(H * HD, 0.0f);
            for (uint32_t qh = 0; qh < H; ++qh) {
                uint32_t kvh = qh / (H / HKV);
                std::vector<double> sc(seqLen, 0.0);
                double mx = -1e30;
                for (uint32_t p = 0; p < seqLen; ++p) {
                    double dp = 0.0;
                    for (uint32_t d = 0; d < HD; ++d) dp += double(q[qh * HD + d]) * double(k_all[(size_t(p) * HKV + kvh) * HD + d]);
                    sc[p] = dp; mx = std::max(mx, dp);
                }
                double sm = 0.0;
                for (double& v : sc) { v = std::exp(v - mx); sm += v; }
                for (uint32_t d = 0; d < HD; ++d) {
                    double acc = 0.0;
                    for (uint32_t p = 0; p < seqLen; ++p) acc += (sc[p] / sm) * double(v_all[(size_t(p) * HKV + kvh) * HD + d]);
                    ref[qh * HD + d] = float(acc);
                }
            }
            const float* op = static_cast<const float*>(bo.host_ptr);
            double cs_val = cosine_sim(op, ref.data(), ref.size());
            std::printf("[PARITY] k8v3_sparse_v_needle_vs_f32(d=512,seq=1024): cos=%.6f finite=%d\n",
                        cs_val, all_finite(op, ref.size()) ? 1 : 0);
            EXPECT_TRUE(all_finite(op, ref.size()) && cs_val >= 0.98, "k8v3 Sparse-V needle vs FP32");

            rt.free_buffer(bq); rt.free_buffer(bkin); rt.free_buffer(bvin); rt.free_buffer(bkc); rt.free_buffer(bvc);
            rt.free_buffer(bo); rt.free_buffer(bpm); rt.free_buffer(bpl); rt.free_buffer(bpo); rt.free_buffer(btc);
        }

        rt.destroy_pipeline(pk_enc); rt.destroy_pipeline(pk_sk); rt.destroy_pipeline(pk_dec);
        rt.destroy_pipeline(pk_ounr); rt.destroy_pipeline(pk_cast); rt.destroy_pipeline(pk_f256);
        rt.destroy_pipeline(pk_f512); rt.destroy_pipeline(pk_mrg);
    }

    // 3. gemv_f16_persist (96 TGs, sX TG reuse) vs gemv_f16 (2x unrolled B=1)
    {
        auto pf_base = rt.create_pipeline("gemv_f16",         "gemv_f16", {}, &err);
        auto pf_per  = rt.create_pipeline("gemv_f16_persist", "gemv_f16", {}, &err);
        auto pp_pack = rt.create_pipeline("mtp_pack_next_xh", "gemv_f16", {}, &err);
        EXPECT_TRUE(pf_base.valid() && pf_per.valid() && pp_pack.valid(), "gemv_f16_persist + mtp_pack_next_xh compiled");
        if (pf_base.valid() && pf_per.valid()) {
            const uint32_t K = 1024u, N = 8192u;
            auto f32_to_f16 = [](float f) -> uint16_t {
                uint32_t x = 0; std::memcpy(&x, &f, 4);
                uint32_t s = (x >> 16) & 0x8000u;
                int32_t  e = int32_t((x >> 23) & 0xFFu) - 112;
                uint32_t m = x & 0x7FFFFFu;
                if (e <= 0) return uint16_t(s);
                if (e >= 31) return uint16_t(s | 0x7C00u);
                return uint16_t(s | (uint32_t(e) << 10) | (m >> 13));
            };
            auto bw = rt.alloc_buffer(size_t(K) * N * 2);
            auto bx = rt.alloc_buffer(size_t(K) * 4);
            auto by0 = rt.alloc_buffer(size_t(N) * 4);
            auto by1 = rt.alloc_buffer(size_t(N) * 4);
            uint16_t* wp = static_cast<uint16_t*>(bw.host_ptr);
            float* xp = static_cast<float*>(bx.host_ptr);
            for (size_t i = 0; i < size_t(K) * N; ++i) wp[i] = f32_to_f16(0.05f * std::sin(float(i % 997u) * 0.03f));
            for (uint32_t i = 0; i < K; ++i) xp[i] = 0.2f * std::cos(float(i) * 0.07f);
            struct { uint32_t K, N, B, flags; } pc{K, N, 1u, 0u};
            void* cb = rt.begin_step_command_buffer();
            void* en = rt.begin_compute_encoder(cb);
            rt.encoder_set_pipeline(en, pf_base);
            rt.encoder_set_bytes(en, &pc, sizeof(pc), 0, cb);
            rt.encoder_set_buffer(en, &bw, 0, 1); rt.encoder_set_buffer(en, &bx, 0, 2); rt.encoder_set_buffer(en, &by0, 0, 3);
            rt.encoder_dispatch_threadgroups(en, (N + 15u) / 16u, 1u, 1u, 128u, 1u, 1u);
            rt.encoder_set_pipeline(en, pf_per);
            rt.encoder_set_bytes(en, &pc, sizeof(pc), 0, cb);
            rt.encoder_set_buffer(en, &bw, 0, 1); rt.encoder_set_buffer(en, &bx, 0, 2); rt.encoder_set_buffer(en, &by1, 0, 3);
            rt.encoder_dispatch_threadgroups(en, 96u, 1u, 1u, 128u, 1u, 1u);
            rt.end_encoder(en);
            rt.commit_and_wait(cb);
            const float* y0 = static_cast<const float*>(by0.host_ptr);
            const float* y1 = static_cast<const float*>(by1.host_ptr);
            double ma = 0.0;
            for (uint32_t i = 0; i < N; ++i) ma = std::max(ma, std::fabs(double(y0[i]) - double(y1[i])));
            double cs_val = cosine_sim(y0, y1, N);
            std::printf("[PARITY] gemv_f16_persist_vs_base(1024->8192,gx=96): cos=%.8f maxAbs=%.3e\n", cs_val, ma);
            EXPECT_TRUE(all_finite(y1, N) && cs_val >= 0.999999 && ma <= 1e-5, "gemv_f16_persist parity");
            rt.free_buffer(bw); rt.free_buffer(bx); rt.free_buffer(by0); rt.free_buffer(by1);
        }
        if (pp_pack.valid()) {
            // Verify Q4_0 row unpack + shortlist indirection + h_next copy
            const uint32_t E = 64u, n_rows = 4u, target_row = 2u;
            const size_t rb = (E / 32u) * 18u;
            auto bam = rt.alloc_buffer(16); static_cast<uint32_t*>(bam.host_ptr)[0] = 1u;
            auto bsl = rt.alloc_buffer(16); static_cast<int32_t*>(bsl.host_ptr)[0] = 0; static_cast<int32_t*>(bsl.host_ptr)[1] = int32_t(target_row);
            auto bpr = rt.alloc_buffer(16); std::memset(bpr.host_ptr, 0, 16);
            auto bte = rt.alloc_buffer(n_rows * rb); std::memset(bte.host_ptr, 0, bte.size);
            uint8_t* rp = static_cast<uint8_t*>(bte.host_ptr) + target_row * rb;
            // Two Q4_0 blocks with d = 0.5f (half = 0x3800)
            for (uint32_t b = 0; b < 2u; ++b) {
                uint8_t* bp = rp + b * 18u;
                bp[0] = 0x00; bp[1] = 0x38;
                for (uint32_t j = 0; j < 16u; ++j) bp[2 + j] = uint8_t(((j & 0xFu) | (((15u - j) & 0xFu) << 4u)));
            }
            auto bhn = rt.alloc_buffer(E * 4);
            auto bxh = rt.alloc_buffer(2 * E * 4);
            for (uint32_t i = 0; i < E; ++i) static_cast<float*>(bhn.host_ptr)[i] = float(i) * 0.25f - 3.0f;
            struct { uint32_t E, use_sl, emb_type, step_idx, n_sl, pack_next; float emb_scale; uint32_t pad; }
                pc{E, 1u, 2u, 2u, 2u, 1u, 8.0f, 0u};
            void* cb = rt.begin_step_command_buffer();
            void* en = rt.begin_compute_encoder(cb);
            rt.encoder_set_pipeline(en, pp_pack);
            rt.encoder_set_bytes(en, &pc, sizeof(pc), 0, cb);
            rt.encoder_set_buffer(en, &bam, 0, 1); rt.encoder_set_buffer(en, &bsl, 0, 2);
            rt.encoder_set_buffer(en, &bpr, 0, 3); rt.encoder_set_buffer(en, &bte, 0, 4);
            rt.encoder_set_buffer(en, &bhn, 0, 5); rt.encoder_set_buffer(en, &bxh, 0, 6);
            rt.encoder_dispatch_threadgroups(en, 1u, 1u, 1u, 256u, 1u, 1u);
            rt.end_encoder(en);
            rt.commit_and_wait(cb);
            bool ok = (static_cast<int32_t*>(bpr.host_ptr)[2] == int32_t(target_row));
            const float* xh = static_cast<const float*>(bxh.host_ptr);
            const float* hn = static_cast<const float*>(bhn.host_ptr);
            double ma = 0.0;
            for (uint32_t i = 0; i < E; ++i) {
                uint32_t r = i & 31u;
                int nib = (r < 16u) ? int(r) : int(15u - (r - 16u));
                float exp_e = (0.5f * float(nib - 8)) * 8.0f;
                ma = std::max(ma, std::fabs(double(xh[i]) - double(exp_e)));
                ma = std::max(ma, std::fabs(double(xh[E + i]) - double(hn[i])));
            }
            std::printf("[PARITY] mtp_pack_next_xh(Q4_0,sl=1): pred_ok=%d maxAbs=%.3e\n", ok ? 1 : 0, ma);
            EXPECT_TRUE(ok && ma == 0.0, "mtp_pack_next_xh Q4_0 exactness");
            rt.free_buffer(bam); rt.free_buffer(bsl); rt.free_buffer(bpr); rt.free_buffer(bte); rt.free_buffer(bhn); rt.free_buffer(bxh);
        }
        rt.destroy_pipeline(pf_base); rt.destroy_pipeline(pf_per); rt.destroy_pipeline(pp_pack);
    }

    // External/USB storage guard (avoids wiring USB-backed mmap into Metal IOGPU)
    {
        EXPECT_TRUE(!strix::is_external_storage_fd(-1), "invalid fd is not external");
        EXPECT_TRUE(!strix::is_external_storage_fs_flags(true, false, "/", false), "internal root is not external");
        EXPECT_TRUE(!strix::is_external_storage_fs_flags(true, false, "/Volumes/InternalData", false),
                    "non-external /Volumes/ mount is not flagged");
        EXPECT_TRUE(strix::is_external_storage_fs_flags(false, false, "/Volumes/NFS", false),
                    "non-local mount is external");
        EXPECT_TRUE(strix::is_external_storage_fs_flags(true, true, "/Volumes/SD", false),
                    "removable mount is external");
        EXPECT_TRUE(strix::is_external_storage_fs_flags(true, false, "/Volumes/T7", true),
                    "IOKit external /Volumes/ mount is external");
        if (FILE* tf = std::tmpfile()) {
            EXPECT_TRUE(!strix::is_external_storage_fd(fileno(tf)), "internal NVMe tmpfile is not external");
            std::fclose(tf);
        }
    }

    rt.destroy();
    if (g_failures == 0) {
        std::printf("[PASS] test_metal_runtime all checks passed!\n");
        return 0;
    }
    std::fprintf(stderr, "[FAIL] test_metal_runtime had %d failure(s).\n", g_failures);
    return 1;
}
