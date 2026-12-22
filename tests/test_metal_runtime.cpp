#include "metal_runtime.h"
#include "strix/expert_memory_manager.h"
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
            lib_kernels.emplace_back(stem, stem);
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

    rt.destroy();
    if (g_failures == 0) {
        std::printf("[PASS] test_metal_runtime all checks passed!\n");
        return 0;
    }
    std::fprintf(stderr, "[FAIL] test_metal_runtime had %d failure(s).\n", g_failures);
    return 1;
}
