#include "strix/ds41_runner.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace {

bool check_finite(const std::vector<float>& v, float& out_l2, float& out_max_abs) {
    double ss = 0.0;
    float mx = 0.0f;
    for (float x : v) {
        if (!std::isfinite(x)) return false;
        const float ax = std::fabs(x);
        if (ax > mx) mx = ax;
        ss += static_cast<double>(x) * static_cast<double>(x);
    }
    out_l2 = static_cast<float>(std::sqrt(ss));
    out_max_abs = mx;
    return true;
}

void print_stats(const char* tag, const strix::ds41::Ds41StepStats& st, const std::vector<float>& x_stream) {
    float l2 = 0.0f, mx = 0.0f;
    const bool ok = check_finite(x_stream, l2, mx);
    std::printf("[%s] finite=%s l2=%.4f max_abs=%.4f total=%.2fms "
                "(hc_attn=%.2fms attn=%.2fms hc_ffn=%.2fms router=%.2fms moe=%.2fms shared=%.2fms) "
                "hot=%u cold=%u experts=[",
                tag, ok ? "YES" : "NO", l2, mx, st.total_ms,
                st.hc_attn_ms, st.attn_ms, st.hc_ffn_ms, st.router_ms, st.moe_ms, st.shared_ms,
                st.hot_hits, st.cold_hits);
    for (size_t i = 0; i < st.selected_experts.size() && i < 12u; ++i) {
        std::printf("%s%u", (i ? "," : ""), st.selected_experts[i]);
    }
    if (st.selected_experts.size() > 12u) std::printf(",...");
    std::printf("]\n");
}

bool write_f32_bin(const std::string& path, const std::vector<float>& v) {
    std::ofstream ofs(path, std::ios::binary);
    if (!ofs) return false;
    ofs.write(reinterpret_cast<const char*>(v.data()), static_cast<std::streamsize>(v.size() * sizeof(float)));
    return static_cast<bool>(ofs);
}

} // namespace

int main(int argc, char** argv) {
    std::string model_dir;
    std::string dump_b1;
    std::string dump_out;
    uint32_t layer_start = 0u;
    uint32_t layer_end = 0u;
    bool has_layer_range = false;
    bool prefault = false;
    bool no_q8_dense = false;
    bool use_q4_dense = false;
    int threads = 0;
    std::vector<uint32_t> tokens = {1u, 100u, 200u, 300u, 400u};

    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--model-dir") == 0 && i + 1 < argc) {
            model_dir = argv[++i];
        } else if (std::strcmp(argv[i], "--layer") == 0 && i + 1 < argc) {
            layer_start = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10));
            layer_end = layer_start;
        } else if (std::strcmp(argv[i], "--layers") == 0 && i + 2 < argc) {
            layer_start = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10));
            layer_end = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10));
            has_layer_range = true;
        } else if (std::strcmp(argv[i], "--dump-b1") == 0 && i + 1 < argc) {
            dump_b1 = argv[++i];
        } else if (std::strcmp(argv[i], "--dump-out") == 0 && i + 1 < argc) {
            dump_out = argv[++i];
        } else if (std::strcmp(argv[i], "--threads") == 0 && i + 1 < argc) {
            threads = std::atoi(argv[++i]);
        } else if (std::strcmp(argv[i], "--prefault") == 0) {
            prefault = true;
        } else if (std::strcmp(argv[i], "--no-q8-dense") == 0) {
            no_q8_dense = true;
        } else if (std::strcmp(argv[i], "--q4-dense") == 0) {
            use_q4_dense = true;
        } else if (std::strcmp(argv[i], "--no-q4-dense") == 0) {
            use_q4_dense = false;
        }
    }
    if (model_dir.empty() || layer_end < layer_start) {
        std::fprintf(stderr, "Usage: strix-ds41-verify --model-dir <path> [--layer N | --layers S E] [--threads N] [--prefault] [--no-q8-dense] [--q4-dense|--no-q4-dense] [--dump-b1 f1.bin] [--dump-out f5.bin]\n");
        return 2;
    }
#ifdef _OPENMP
    if (threads > 0) omp_set_num_threads(threads);
#endif
    (void)threads;

    strix::ds41::Ds41Config cfg;
    std::vector<std::unique_ptr<strix::ds41::Ds41LayerRunner>> runners;
    for (uint32_t l = layer_start; l <= layer_end; ++l) {
        auto r = std::make_unique<strix::ds41::Ds41LayerRunner>(cfg);
        std::string err;
        if (!r->init(l, model_dir, &err)) {
            std::fprintf(stderr, "init layer %u failed: %s\n", l, err.c_str());
            return 1;
        }
        if (!no_q8_dense) r->prepare_cpu_q8_64(use_q4_dense);
        if (prefault) r->advise_prefault();
        runners.push_back(std::move(r));
    }

    auto run_pass = [&](const char* tag, const std::vector<uint32_t>& toks, const std::string& out_path) -> int {
        std::vector<float> x;
        std::string err;
        if (!strix::ds41::load_ds41_embed_tokens(model_dir, toks, cfg.dim, cfg.hc_mult, x, &err)) {
            std::fprintf(stderr, "embed %s failed: %s\n", tag, err.c_str());
            return 1;
        }
        const uint32_t B = static_cast<uint32_t>(toks.size());
        std::vector<float> pre_mix(static_cast<size_t>(B) * cfg.hc_mult, 0.0f);
        for (uint32_t b = 0; b < B; ++b) pre_mix[static_cast<size_t>(b) * cfg.hc_mult] = 1.0f;
        strix::ds41::Ds41SharedAttnState shared_attn;

        for (size_t idx = 0; idx < runners.size(); ++idx) {
            strix::ds41::Ds41StepStats st;
            if (!runners[idx]->forward(x.data(), B, 0u, &st, &err, pre_mix.data(), &shared_attn)) {
                std::fprintf(stderr, "forward layer %u (%s) failed: %s\n", layer_start + static_cast<unsigned>(idx), tag, err.c_str());
                return 1;
            }
            char subtag[64];
            if (has_layer_range || runners.size() > 1u) {
                std::snprintf(subtag, sizeof(subtag), "%s L%02u", tag, layer_start + static_cast<unsigned>(idx));
            } else {
                std::snprintf(subtag, sizeof(subtag), "%s", tag);
            }
            print_stats(subtag, st, x);
            float l2 = 0.0f, mx = 0.0f;
            if (!check_finite(x, l2, mx)) return 3;
        }
        if (!out_path.empty()) {
            if (!write_f32_bin(out_path, x)) {
                std::fprintf(stderr, "failed writing %s\n", out_path.c_str());
                return 5;
            }
            std::printf("[dump] wrote %zu floats to %s\n", x.size(), out_path.c_str());
        }
        return 0;
    };

    const int rc1 = run_pass("B=1", {tokens[0]}, dump_b1);
    if (rc1 != 0) return rc1;
    for (auto& r : runners) r->reset_cache();
    const int rc5 = run_pass("B=5", tokens, dump_out);
    return rc5;
}
