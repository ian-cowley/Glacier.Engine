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

    rt.destroy();
    if (g_failures == 0) {
        std::printf("[PASS] test_metal_runtime all checks passed!\n");
        return 0;
    }
    std::fprintf(stderr, "[FAIL] test_metal_runtime had %d failure(s).\n", g_failures);
    return 1;
}
