#include "strix/ds41_gpu_moe.h"
#include "strix/ds41_runner.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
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
    bool hot_only_prefault = false;
    bool horizon_cold_moe = false;
    bool horizon_auto_gate = true;
    uint64_t horizon_cold_ram_mb = 256u;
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
        } else if (std::strcmp(argv[i], "--hot-only-prefault") == 0) {
            prefault = true;
            hot_only_prefault = true;
        } else if (std::strcmp(argv[i], "--horizon-cold-moe") == 0) {
            horizon_cold_moe = true;
        } else if (std::strcmp(argv[i], "--horizon-cold-ram-mb") == 0 && i + 1 < argc) {
            horizon_cold_ram_mb = static_cast<uint64_t>(std::strtoull(argv[++i], nullptr, 10));
        } else if (std::strcmp(argv[i], "--no-horizon-auto-gate") == 0) {
            horizon_auto_gate = false;
        } else if (std::strcmp(argv[i], "--no-q8-dense") == 0) {
            no_q8_dense = true;
        } else if (std::strcmp(argv[i], "--q4-dense") == 0) {
            use_q4_dense = true;
        } else if (std::strcmp(argv[i], "--no-q4-dense") == 0) {
            use_q4_dense = false;
        }
    }
    if (model_dir.empty() || layer_end < layer_start) {
        std::fprintf(stderr, "Usage: strix-ds41-verify --model-dir <path> [--layer N | --layers S E] [--threads N] [--prefault] [--hot-only-prefault] [--horizon-cold-moe] [--horizon-cold-ram-mb N] [--no-horizon-auto-gate] [--no-q8-dense] [--q4-dense|--no-q4-dense] [--dump-b1 f1.bin] [--dump-out f5.bin]\n");
        return 2;
    }
#ifdef _OPENMP
    if (threads > 0) omp_set_num_threads(threads);
#endif
    (void)threads;

    strix::ds41::Ds41Config cfg;
    std::unique_ptr<strix::ds41::Ds41HorizonColdMoeStreamer> horizon_streamer;
    if (horizon_cold_moe) {
        strix::ds41::Ds41ColdMoeConfig hcfg;
        hcfg.probe_dir = model_dir;
        hcfg.ram_cache_bytes = horizon_cold_ram_mb * 1024ull * 1024ull;
        hcfg.use_direct_io = true;
        hcfg.auto_gate = horizon_auto_gate;
        std::string herr;
        horizon_streamer = strix::ds41::create_ds41_horizon_cold_streamer(hcfg, &herr);
        if (!horizon_streamer) {
            std::fprintf(stderr, "create_ds41_horizon_cold_streamer failed: %s\n", herr.c_str());
            return 1;
        }
    }

    size_t horizon_attached = 0u;
    std::vector<std::unique_ptr<strix::ds41::Ds41LayerRunner>> runners;
    for (uint32_t l = layer_start; l <= layer_end; ++l) {
        auto r = std::make_unique<strix::ds41::Ds41LayerRunner>(cfg);
        std::string err;
        if (!r->init(l, model_dir, &err)) {
            std::fprintf(stderr, "init layer %u failed: %s\n", l, err.c_str());
            return 1;
        }
        if (horizon_streamer && r->weights_mut().expert_layer) {
            char cold_fname[48];
            std::snprintf(cold_fname, sizeof(cold_fname), "layer_%02u_cold.strixe", l);
            const std::string cold_path = (std::filesystem::path(model_dir) / cold_fname).string();
            std::ifstream chk(cold_path, std::ios::binary);
            if (chk.good()) {
                chk.close();
                if (!horizon_streamer->attach_layer(*r->weights_mut().expert_layer, cold_path, /*unmap_cold_mmap=*/true, &err)) {
                    std::fprintf(stderr, "horizon attach layer %u failed: %s\n", l, err.c_str());
                    return 1;
                }
                ++horizon_attached;
            }
        }
        if (!no_q8_dense) r->prepare_cpu_q8_64(use_q4_dense);
        if (prefault) {
            if (hot_only_prefault || horizon_streamer) {
                r->advise_prefault_hot();
            } else {
                r->advise_prefault();
            }
        }
        runners.push_back(std::move(r));
    }
    if (horizon_streamer) {
        std::printf("[horizon-cold-moe] init gate=%s ram_mb=%llu layers_attached=%zu\n",
                    horizon_streamer->auto_gate_enabled() ? "ON" : "OFF",
                    static_cast<unsigned long long>(horizon_cold_ram_mb),
                    horizon_attached);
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

        std::vector<std::vector<uint32_t>> prev_cold_experts(runners.size());
        for (size_t idx = 0; idx < runners.size(); ++idx) {
            if (horizon_streamer && idx + 1u < runners.size() && !prev_cold_experts[idx + 1u].empty()) {
                (void)horizon_streamer->prefetch_layer_lookahead(
                    runners[idx + 1u]->weights().layer_id,
                    prev_cold_experts[idx + 1u].data(),
                    static_cast<uint32_t>(prev_cold_experts[idx + 1u].size()));
            }
            strix::ds41::Ds41StepStats st;
            if (!runners[idx]->forward(x.data(), B, 0u, &st, &err, pre_mix.data(), &shared_attn)) {
                std::fprintf(stderr, "forward layer %u (%s) failed: %s\n", layer_start + static_cast<unsigned>(idx), tag, err.c_str());
                return 1;
            }
            if (horizon_streamer && runners[idx]->weights().expert_layer) {
                auto& pc = prev_cold_experts[idx];
                pc.clear();
                for (uint32_t eid : st.selected_experts) {
                    if (runners[idx]->weights().expert_layer->cold_slot(eid) >= 0 &&
                        runners[idx]->weights().expert_layer->hot_slot(eid) < 0 &&
                        std::find(pc.begin(), pc.end(), eid) == pc.end()) {
                        pc.push_back(eid);
                    }
                }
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
    if (horizon_streamer) {
        const auto hs = horizon_streamer->stats();
        std::printf("[horizon-cold-moe] gate=%s hits=%llu misses=%llu bytes=%llu evictions=%llu nvme_mb_s=%.1f\n",
                    hs.auto_gate_enabled ? "ON" : "OFF",
                    static_cast<unsigned long long>(hs.cold_moe_hits),
                    static_cast<unsigned long long>(hs.cold_moe_misses),
                    static_cast<unsigned long long>(hs.cold_moe_bytes_read),
                    static_cast<unsigned long long>(hs.cold_moe_evictions),
                    hs.cold_moe_nvme_mb_s);
    }
    return rc5;
}
