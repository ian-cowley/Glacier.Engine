#include "strix/ds41_dspark.h"
#include "strix/ds41_engram.h"
#include "strix/ds41_gpu_moe.h"
#include "strix/ds41_pipeline.h"
#include "strix/ds41_runner.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace {

std::atomic<bool> g_stop{false};

void handle_sig(int) {
    g_stop.store(true);
}

void print_usage(const char* prog) {
    std::fprintf(stderr,
        "Usage: %s --model-dir <dir> --layers <S> <E> --listen-port <port> --psk-file <path>\n"
        "          [--next-host <ip> --next-port <port>] [--terminal-head]\n"
        "          [--dspark-dir <dir>] [--engram-shard <path> --engram-meta <path>]\n"
        "          [--backend cpu|vulkan|cuda] [--gpu-device N] [--gpu-vram-mb MB] [--gpu-dense-mb MB]\n"
        "          [--shader-dir <dir>] [--cuda-lib <path>] [--codec q8|bf16] [--temperature F] [--threads N] [--prefault] [--hot-only-prefault] [--q8-dense|--no-q8-dense] [--q4-dense|--no-q4-dense] [--dspark-q4|--no-dspark-q4] [--max-verify-batch 5|9]\n",
        prog);
}

} // namespace

int main(int argc, char** argv) {
    std::string model_dir;
    uint32_t layer_start = 0u;
    uint32_t layer_end = 0u;
    bool has_layers = false;
    int listen_port = 0;
    std::string psk_file;
    std::string next_host;
    int next_port = 0;
    bool terminal_head = false;
    std::string dspark_dir;
    std::string engram_shard;
    std::string engram_meta;
    std::string backend_name = "cpu";
    int gpu_device = 0;
    uint32_t gpu_vram_mb = 4096u;
    uint32_t gpu_dense_mb = 0u;
    std::string shader_dir;
    std::string cuda_lib;
    bool use_q8 = true;
    bool prefault = false;
    bool hot_only_prefault = false;
    int q8_dense_mode = 0; // 0 = auto (exact FP8 on AVX-512 BF16 CPUs, Q8_64 otherwise), 1 = force on, -1 = force off
    bool use_q4_dense = false;
    bool dspark_q4 = false;
    uint32_t max_verify_batch = 5u;
    float temperature = 0.0f;
    int threads = 0;

    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto need = [&](const char* flag) -> std::string {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "Missing value for %s\n", flag);
                std::exit(2);
            }
            return argv[++i];
        };
        if (a == "--model-dir") model_dir = need("--model-dir");
        else if (a == "--layers") {
            if (i + 2 >= argc) { print_usage(argv[0]); return 2; }
            layer_start = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10));
            layer_end = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10));
            has_layers = true;
        } else if (a == "--listen-port") listen_port = std::atoi(need("--listen-port").c_str());
        else if (a == "--psk-file") psk_file = need("--psk-file");
        else if (a == "--next-host") next_host = need("--next-host");
        else if (a == "--next-port") next_port = std::atoi(need("--next-port").c_str());
        else if (a == "--terminal-head") terminal_head = true;
        else if (a == "--dspark-dir") dspark_dir = need("--dspark-dir");
        else if (a == "--engram-shard") engram_shard = need("--engram-shard");
        else if (a == "--engram-meta") engram_meta = need("--engram-meta");
        else if (a == "--backend") backend_name = need("--backend");
        else if (a == "--gpu-device") gpu_device = std::atoi(need("--gpu-device").c_str());
        else if (a == "--gpu-vram-mb") gpu_vram_mb = static_cast<uint32_t>(std::strtoul(need("--gpu-vram-mb").c_str(), nullptr, 10));
        else if (a == "--gpu-dense-mb") gpu_dense_mb = static_cast<uint32_t>(std::strtoul(need("--gpu-dense-mb").c_str(), nullptr, 10));
        else if (a == "--shader-dir") shader_dir = need("--shader-dir");
        else if (a == "--cuda-lib") cuda_lib = need("--cuda-lib");
        else if (a == "--codec") use_q8 = (need("--codec") != "bf16");
        else if (a == "--temperature") temperature = std::strtof(need("--temperature").c_str(), nullptr);
        else if (a == "--threads") threads = std::atoi(need("--threads").c_str());
        else if (a == "--prefault") prefault = true;
        else if (a == "--hot-only-prefault") { prefault = true; hot_only_prefault = true; }
        else if (a == "--q8-dense") q8_dense_mode = 1;
        else if (a == "--no-q8-dense") q8_dense_mode = -1;
        else if (a == "--q4-dense") use_q4_dense = true;
        else if (a == "--no-q4-dense") use_q4_dense = false;
        else if (a == "--dspark-q4") dspark_q4 = true;
        else if (a == "--no-dspark-q4") dspark_q4 = false;
        else if (a == "--max-verify-batch") {
            const uint32_t mv = static_cast<uint32_t>(std::strtoul(need("--max-verify-batch").c_str(), nullptr, 10));
            max_verify_batch = (mv >= 9u) ? 9u : 5u;
        }
        else if (a == "--help" || a == "-h") { print_usage(argv[0]); return 0; }
        else { std::fprintf(stderr, "Unknown arg: %s\n", a.c_str()); return 2; }
    }

    if (model_dir.empty() || !has_layers || layer_end < layer_start || listen_port <= 0 || psk_file.empty()) {
        print_usage(argv[0]);
        return 2;
    }
    if (!terminal_head && (next_host.empty() || next_port <= 0)) {
        std::fprintf(stderr, "[ds41-worker] Either --terminal-head or (--next-host & --next-port) is required.\n");
        return 2;
    }
#ifdef _OPENMP
    if (threads > 0) omp_set_num_threads(threads);
#endif
    (void)threads;

    strix::link::ensure_sockets_initialized();
    strix::link::Psk psk;
    std::string err;
    if (!strix::link::load_psk_from_file(psk_file, psk, &err)) {
        std::fprintf(stderr, "[ds41-worker] Failed loading PSK: %s\n", err.c_str());
        return 1;
    }

    std::unique_ptr<strix::ds41::Ds41MoeBackend> gpu_backend;
    if (backend_name == "vulkan") {
        gpu_backend = strix::ds41::create_ds41_vk_moe_backend(shader_dir, gpu_device, gpu_vram_mb, &err);
        if (!gpu_backend) {
            std::fprintf(stderr, "[ds41-worker] Vulkan MoE init failed (%s); falling back to CPU.\n", err.c_str());
        }
    } else if (backend_name == "cuda") {
        const uint32_t effective_dense_mb =
            (gpu_dense_mb > 0u) ? gpu_dense_mb
                                 : ((terminal_head && gpu_vram_mb >= 10000u) ? 3840u : 0u);
        gpu_backend = strix::ds41::create_ds41_cuda_moe_backend(cuda_lib, gpu_device, gpu_vram_mb, &err, effective_dense_mb);
        if (!gpu_backend) {
            std::fprintf(stderr, "[ds41-worker] CUDA MoE init failed (%s); falling back to CPU.\n", err.c_str());
        }
    }

    auto* db = strix::ds41::get_ds41_cuda_dense_backend(gpu_backend.get());
    const bool use_cpu_q8_dense = (!db) && (q8_dense_mode > 0 || use_q4_dense || (q8_dense_mode == 0 && !strix::ds41::ds41_cpu_has_avx512_bf16()));
    strix::ds41::Ds41Config cfg;
    std::vector<std::unique_ptr<strix::ds41::Ds41LayerRunner>> runners;
    for (uint32_t l = layer_start; l <= layer_end; ++l) {
        auto r = std::make_unique<strix::ds41::Ds41LayerRunner>(cfg);
        if (!r->init(l, model_dir, &err)) {
            std::fprintf(stderr, "[ds41-worker] Layer %u init failed: %s\n", l, err.c_str());
            return 1;
        }
        if (gpu_backend) r->set_moe_backend(gpu_backend.get());
        if (db) {
            r->set_dense_backend(db);
            if (use_q4_dense) r->prepare_gpu_q4_big_dense();
        } else if (use_cpu_q8_dense) {
            r->prepare_cpu_q8_64(use_q4_dense);
        }
        runners.push_back(std::move(r));
    }
    if (prefault) {
        if (!hot_only_prefault) {
            for (size_t ri = runners.size(); ri > 0u; --ri) {
                runners[ri - 1u]->advise_prefault_cold();
            }
        }
        for (auto& r : runners) r->advise_prefault_hot();
    }

    // Optional NVMe Engram conditional memory (L1 on Stage 1, L14 on Stage 2)
    bool has_engram = false;
    uint32_t engram_layer_id = UINT32_MAX;
    strix::ds41::Ds41NgramHasher ng_hasher;
    strix::ds41::Ds41EngramTable engram_table;
    strix::ds41::Ds41EngramProj engram_proj;
    if (!engram_shard.empty() && !engram_meta.empty()) {
        for (uint32_t el : cfg.engram_layers) {
            if (el >= layer_start && el <= layer_end) {
                engram_layer_id = el;
                break;
            }
        }
        if (engram_layer_id != UINT32_MAX) {
            if (!ng_hasher.load_meta(engram_meta, &err) ||
                !engram_table.open(engram_shard, engram_layer_id, &err) ||
                !engram_proj.load(engram_layer_id, model_dir, &err)) {
                std::fprintf(stderr, "[ds41-worker] Engram L%02u init failed: %s\n", engram_layer_id, err.c_str());
                return 1;
            }
            has_engram = true;
        }
    }

    std::unique_ptr<strix::ds41::Ds41LmHead> lm_head;
    std::unique_ptr<strix::ds41::Ds41EmbedTable> dspark_embed;
    std::unique_ptr<strix::ds41::Ds41DSpark> dspark;
    if (terminal_head) {
        lm_head = std::make_unique<strix::ds41::Ds41LmHead>();
        if (!lm_head->load(model_dir, &err)) {
            std::fprintf(stderr, "[ds41-worker] LmHead init failed: %s\n", err.c_str());
            return 1;
        }
        if (db) {
            lm_head->set_dense_backend(db);
        }
        if (!dspark_dir.empty()) {
            dspark_embed = std::make_unique<strix::ds41::Ds41EmbedTable>();
            if (!dspark_embed->load(model_dir, &err)) {
                std::fprintf(stderr, "[ds41-worker] DSpark embed load failed: %s\n", err.c_str());
                return 1;
            }
            dspark = std::make_unique<strix::ds41::Ds41DSpark>();
            if (!dspark->init(dspark_dir, dspark_embed.get(), cfg, {}, &err, (db == nullptr), dspark_q4)) {
                std::fprintf(stderr, "[ds41-worker] DSpark init failed: %s\n", err.c_str());
                return 1;
            }
            if (gpu_backend || db) {
                dspark->set_backends(gpu_backend.get(), db);
            }
        }
        if (db) {
            std::vector<float> warm_x(static_cast<size_t>(cfg.hc_mult) * cfg.dim, 0.0f);
            std::vector<float> warm_logits;
            std::string warm_err;
            (void)lm_head->forward_batch(warm_x.data(), nullptr, 1u, warm_logits, &warm_err);
            if (dspark) {
                std::vector<float> warm_mh(static_cast<size_t>(3u) * cfg.dim, 0.0f);
                strix::Ds41SampleParams warm_sp{};
                uint32_t warm_batch[9]{};
                uint32_t warm_len = 0u;
                (void)dspark->draft_block_adaptive(0u, warm_mh.data(), 1u, warm_sp, 1ull,
                                                   nullptr, 9u, warm_batch, warm_len,
                                                   nullptr, nullptr, &warm_err);
                dspark->reset_cache();
            }
            std::printf("[ds41-worker] Pre-cached LmHead + DSpark dense weights in GPU arena\n");
        }
    }

    if (gpu_backend && gpu_backend->pool_slots() > 0u) {
        const uint32_t total_slots = gpu_backend->pool_slots();
        const uint32_t prewarm_cap = (total_slots > 16u) ? (total_slots - 16u) : total_slots;
        const uint32_t dspark_budget = dspark ? std::min<uint32_t>(96u, prewarm_cap / 7u) : 0u;
        uint32_t warmed_dspark = 0u;
        if (dspark && dspark_budget >= 3u) {
            warmed_dspark = dspark->prewarm_experts(gpu_backend.get(), dspark_budget / 3u);
        }
        const uint32_t rem_slots = (prewarm_cap > warmed_dspark) ? (prewarm_cap - warmed_dspark) : 0u;
        const uint32_t bb_prewarm_cap = rem_slots;
        uint32_t warmed_bb = 0u;
        if (!runners.empty() && bb_prewarm_cap > 0u) {
            std::vector<std::vector<uint32_t>> sorted_eids(runners.size());
            size_t max_hot = 0u;
            for (size_t ri = 0u; ri < runners.size(); ++ri) {
                const auto& el = *runners[ri]->weights().expert_layer;
                const uint32_t nh = el.n_hot_experts();
                auto& vec = sorted_eids[ri];
                vec.reserve(nh);
                for (uint32_t s = 0u; s < nh; ++s) {
                    const int32_t eid = el.hot_expert_id(s);
                    if (eid >= 0) vec.push_back(static_cast<uint32_t>(eid));
                }
                max_hot = std::max(max_hot, vec.size());
            }
            for (size_t s = 0u; s < max_hot && warmed_bb < bb_prewarm_cap; ++s) {
                for (size_t ri = 0u; ri < runners.size(); ++ri) {
                    if (warmed_bb >= bb_prewarm_cap) break;
                    if (s >= sorted_eids[ri].size()) continue;
                    const auto& el = *runners[ri]->weights().expert_layer;
                    const uint32_t eid = sorted_eids[ri][s];
                    const uint8_t* ep = el.get_expert_ptr(eid);
                    if (!ep) continue;
                    const uint32_t key = (el.cache_key_id() << 16) | (eid & 0xFFFFu);
                    if (gpu_backend->prewarm_expert(key, ep)) ++warmed_bb;
                }
            }
        }
        const uint32_t total_q1 = gpu_backend->q1_pool_slots();
        const uint32_t q1_cap = (total_q1 > 8u) ? (total_q1 - 8u) : total_q1;
        uint32_t warmed_q1 = 0u;
        if (!runners.empty() && q1_cap > 0u) {
            uint32_t max_cold = 0u;
            for (size_t ri = 0u; ri < runners.size(); ++ri) {
                max_cold = std::max(max_cold, runners[ri]->weights().expert_layer->n_loaded_cold_experts());
            }
            for (uint32_t s = 0u; s < max_cold && warmed_q1 < q1_cap; ++s) {
                for (size_t ri = 0u; ri < runners.size(); ++ri) {
                    if (warmed_q1 >= q1_cap) break;
                    const auto& el = *runners[ri]->weights().expert_layer;
                    const int32_t eid_s = el.cold_expert_id(s);
                    if (eid_s < 0) continue;
                    const uint32_t eid = static_cast<uint32_t>(eid_s);
                    if (!el.is_htq1_expert(eid)) continue;
                    const uint8_t* ep = el.get_expert_ptr(eid);
                    if (!ep) continue;
                    const uint32_t key = ((el.cache_key_id() << 16) | (eid & 0xFFFFu)) | 0x80000000u;
                    if (gpu_backend->prewarm_expert(key, ep)) ++warmed_q1;
                }
            }
        }
        std::printf("[ds41-worker] CUDA pool prewarmed: HTQ2=%u/%u (backbone=%u dspark=%u) | HTQ1=%u/%u\n",
                    warmed_bb + warmed_dspark, total_slots, warmed_bb, warmed_dspark,
                    warmed_q1, total_q1);
    }

    std::signal(SIGINT, handle_sig);
    std::signal(SIGTERM, handle_sig);

    std::mutex exec_mu;
    strix::ds41::Ds41SharedAttnState shared_attn;
    uint32_t last_end_pos = 0u;
    struct PrefetchedEngram {
        bool valid = false;
        uint32_t seq_id = 0u;
        uint32_t start_pos = 0u;
        std::vector<uint32_t> token_ids;
        std::vector<float> kv;
    } prefetched_engram;
    uint32_t engram_last_end_pos = 0u;
    std::vector<uint32_t> recent_gen_tokens;
    std::vector<float> reusable_target_logits;
    std::vector<uint32_t> saved_draft_batch(9u, 0u);
    std::vector<float> saved_q_probs;
    uint32_t saved_draft_pos = 0u;
    struct SplitVerifyState {
        bool active = false;
        bool aborted = false;
        uint32_t seq_id = 0u;
        uint32_t prefix_len = 0u;
        uint32_t start_pos = 0u;
        uint32_t next_chunk_pos = 0u;
        uint64_t step_seed = 0ull;
        uint32_t emitted_prefix[9]{};
        std::vector<uint8_t> abort_reply;
        double acc_layers_ms = 0.0;
        double acc_lmhead_ms = 0.0;
        double acc_dspark_ms = 0.0;
        uint32_t abort_n_em = 0u;
        std::string chunks_desc;
    } split_state;
    uint64_t step_counter = 0ull;
    uint64_t prof_steps = 0ull;
    uint64_t prev_prof_hits = 0ull;
    uint64_t prev_prof_tot = 0ull;

    const uint32_t incoming_kv_src = (!cfg.is_kv_source(layer_start)) ? cfg.kv_source_for(layer_start) : UINT32_MAX;
    const bool needs_remote_kv = (incoming_kv_src != UINT32_MAX);
    const uint32_t incoming_ratio = needs_remote_kv ? std::max<uint32_t>(1u, cfg.compress_ratio_for(incoming_kv_src)) : 1u;
    const uint32_t next_layer = layer_end + 1u;
    const uint32_t outbound_kv_src = (!terminal_head && next_layer < cfg.n_layers && !cfg.is_kv_source(next_layer))
        ? cfg.kv_source_for(layer_end) : UINT32_MAX;
    const bool owns_outbound_kv = (outbound_kv_src != UINT32_MAX &&
                                   outbound_kv_src >= layer_start && outbound_kv_src <= layer_end);
    const bool dspark_ready = (terminal_head && lm_head && dspark);

    strix::ds41::Ds41PipelineStageServer srv;
    srv.set_prefetch_handler([&](uint32_t pf_seq_id,
                                 uint32_t pf_start_pos,
                                 const std::vector<uint32_t>& pf_token_ids) {
        if (!has_engram || pf_token_ids.empty()) return;
#ifdef _OPENMP
        thread_local int tl_omp_threads = 0;
        if (tl_omp_threads != threads) {
            omp_set_num_threads(threads);
            tl_omp_threads = threads;
        }
#endif
        std::lock_guard<std::mutex> lk(exec_mu);
        const uint32_t pf_B = static_cast<uint32_t>(pf_token_ids.size());
        if (pf_start_pos == 0u) {
            ng_hasher.reset();
            engram_last_end_pos = 0u;
        } else if (pf_start_pos < engram_last_end_pos) {
            ng_hasher.rollback(pf_start_pos);
            engram_last_end_pos = pf_start_pos;
        }
        std::vector<int64_t> hashes;
        std::vector<float> embeds;
        std::string pf_err;
        if (!ng_hasher.compute_hashes(engram_layer_id, pf_token_ids.data(), pf_B,
                                      pf_start_pos, hashes, true, &pf_err) ||
            !engram_table.lookup(hashes.data(), pf_B, ng_hasher.n_hash_cols(), embeds, &pf_err) ||
            !engram_proj.project_kv(embeds.data(), pf_B, prefetched_engram.kv, &pf_err)) {
            prefetched_engram.valid = false;
            return;
        }
        prefetched_engram.valid = true;
        prefetched_engram.seq_id = pf_seq_id;
        prefetched_engram.start_pos = pf_start_pos;
        prefetched_engram.token_ids = pf_token_ids;
        engram_last_end_pos = pf_start_pos + pf_B;
    });

    if (!srv.start(
            listen_port,
            psk,
            [&](strix::ds41::Ds41PipePacket& pkt, std::vector<uint8_t>& verify_out) -> bool {
#ifdef _OPENMP
                thread_local int tl_omp_threads = 0;
                if (tl_omp_threads != threads) {
                    omp_set_num_threads(threads);
                    tl_omp_threads = threads;
                }
#endif
                std::lock_guard<std::mutex> lk(exec_mu);
                const auto t_cb0 = std::chrono::steady_clock::now();
                double layers_ms = 0.0;
                double lmhead_ms = 0.0;
                double dspark_ms = 0.0;
                const uint32_t B = pkt.hdr.batch_tokens;
                if (B == 0u || pkt.residual.size() != static_cast<size_t>(B) * cfg.hc_mult * cfg.dim) {
                    return false;
                }
                const bool is_split_a_pkt = (pkt.hdr.opcode == strix::kPipeOpFwdSplitA);
                const bool is_cont_split_a =
                    dspark_ready && split_state.active && is_split_a_pkt && pkt.is_verify_spec &&
                    pkt.hdr.seq_id == split_state.seq_id &&
                    pkt.hdr.start_pos == split_state.next_chunk_pos;
                const bool is_matching_split_tail =
                    dspark_ready && split_state.active && !is_split_a_pkt && pkt.is_verify_spec &&
                    pkt.hdr.seq_id == split_state.seq_id &&
                    pkt.hdr.start_pos == split_state.next_chunk_pos;
                if (split_state.active && !is_cont_split_a && !is_matching_split_tail) {
                    split_state.active = false;
                }
                if (is_cont_split_a && split_state.aborted) {
                    split_state.next_chunk_pos += B;
                    if (!split_state.chunks_desc.empty()) split_state.chunks_desc += "+";
                    split_state.chunks_desc += std::to_string(B);
                    return true;
                }
                if (is_matching_split_tail && split_state.aborted) {
                    split_state.active = false;
                    verify_out = std::move(split_state.abort_reply);
                    const uint64_t pstep = ++prof_steps;
                    if (pstep <= 5ull || (pstep % 10ull) == 0ull) {
                        const double tot_ms = split_state.acc_layers_ms + split_state.acc_lmhead_ms + split_state.acc_dspark_ms;
                        std::printf("[ds41-prof] L%u..%u step=%llu B=%s+%u(skip->%u) total=%.1fms (layers=%.1f lm=%.1f dspark=%.1f)\n",
                                    layer_start, layer_end, static_cast<unsigned long long>(pstep),
                                    split_state.chunks_desc.c_str(), B, split_state.abort_n_em,
                                    tot_ms, split_state.acc_layers_ms, split_state.acc_lmhead_ms, split_state.acc_dspark_ms);
                        std::fflush(stdout);
                    }
                    return true;
                }
                const bool engram_prefetched_hit =
                    has_engram && prefetched_engram.valid &&
                    prefetched_engram.seq_id == pkt.hdr.seq_id &&
                    prefetched_engram.start_pos == pkt.hdr.start_pos &&
                    prefetched_engram.token_ids == pkt.token_ids;
                if (!engram_prefetched_hit) {
                    prefetched_engram.valid = false;
                }
                if (pkt.hdr.start_pos == 0u) {
                    for (auto& r : runners) r->reset_cache();
                    shared_attn.reset();
                    if (has_engram && !engram_prefetched_hit) {
                        ng_hasher.reset();
                        engram_last_end_pos = 0u;
                    }
                    if (dspark_ready) dspark->reset_cache();
                    recent_gen_tokens.clear();
                    saved_q_probs.clear();
                    saved_draft_pos = 0u;
                    split_state.active = false;
                } else if (pkt.hdr.start_pos < last_end_pos) {
                    for (auto& r : runners) r->rollback_cache(pkt.hdr.start_pos);
                    if (needs_remote_kv) {
                        shared_attn.rollback_remote_l20(pkt.hdr.start_pos / incoming_ratio, cfg.kv_head_dim, cfg.index_head_dim);
                    } else {
                        shared_attn.active_compress_len = pkt.hdr.start_pos;
                        shared_attn.active_topk_idxs.clear();
                        shared_attn.active_topk_stride = 0u;
                        shared_attn.active_candidates.clear();
                        shared_attn.active_candidates_stride = 0u;
                    }
                    if (dspark_ready) dspark->rollback(pkt.hdr.start_pos);
                    if (!pkt.is_verify_spec) {
                        recent_gen_tokens.clear();
                        saved_q_probs.clear();
                    }
                }
                if (has_engram && !engram_prefetched_hit && pkt.hdr.start_pos > 0u &&
                    pkt.hdr.start_pos < engram_last_end_pos) {
                    ng_hasher.rollback(pkt.hdr.start_pos);
                    engram_last_end_pos = pkt.hdr.start_pos;
                }

                if (needs_remote_kv && !pkt.l20_state.empty()) {
                    if (!shared_attn.apply_l20_state(pkt.l20_state.data(), pkt.l20_state.size(),
                                                     cfg.kv_head_dim, cfg.index_head_dim)) {
                        std::fprintf(stderr, "[ds41-worker] Invalid mirrored SKV state payload\n");
                        return false;
                    }
                }

                if (pkt.pre_mix.size() != static_cast<size_t>(B) * cfg.hc_mult) {
                    pkt.pre_mix.assign(static_cast<size_t>(B) * cfg.hc_mult, 0.0f);
                    for (uint32_t b = 0; b < B; ++b) pkt.pre_mix[static_cast<size_t>(b) * cfg.hc_mult] = 1.0f;
                }

                std::vector<float> main_hidden;
                const uint32_t tap0 = dspark_ready ? dspark->config().target_layers[0] : UINT32_MAX;
                const uint32_t tap1 = dspark_ready ? dspark->config().target_layers[1] : UINT32_MAX;
                const uint32_t tap2 = dspark_ready ? dspark->config().target_layers[2] : UINT32_MAX;
                if (dspark_ready) {
                    main_hidden.assign(static_cast<size_t>(B) * 3u * cfg.dim, 0.0f);
                }

                std::string step_err;
                for (auto& r : runners) {
                    if (has_engram && r->weights().layer_id == engram_layer_id && pkt.token_ids.size() == B) {
                        if (engram_prefetched_hit) {
                            if (!engram_proj.apply_projected(pkt.residual.data(), prefetched_engram.kv.data(),
                                                             B, cfg.dim, cfg.hc_mult, &step_err)) {
                                std::fprintf(stderr, "[ds41-worker] Engram L%02u error: %s\n", engram_layer_id, step_err.c_str());
                                return false;
                            }
                            prefetched_engram.valid = false;
                        } else {
                            std::vector<int64_t> hashes;
                            std::vector<float> embeds;
                            if (!ng_hasher.compute_hashes(engram_layer_id, pkt.token_ids.data(), B,
                                                          pkt.hdr.start_pos, hashes, true, &step_err) ||
                                !engram_table.lookup(hashes.data(), B, ng_hasher.n_hash_cols(), embeds, &step_err) ||
                                !engram_proj.apply(pkt.residual.data(), embeds.data(), B, cfg.dim, cfg.hc_mult, &step_err)) {
                                std::fprintf(stderr, "[ds41-worker] Engram L%02u error: %s\n", engram_layer_id, step_err.c_str());
                                return false;
                            }
                            engram_last_end_pos = pkt.hdr.start_pos + B;
                        }
                    }

                    if (dspark_ready) {
                        const uint32_t lid = r->weights().layer_id;
                        const int tslot = (lid == tap0) ? 0 : ((lid == tap1) ? 1 : ((lid == tap2) ? 2 : -1));
                        if (tslot >= 0) {
                            for (uint32_t b = 0u; b < B; ++b) {
                                const float* xs = pkt.residual.data() + static_cast<size_t>(b) * cfg.hc_mult * cfg.dim;
                                float* dst = main_hidden.data() + (static_cast<size_t>(b) * 3u + static_cast<size_t>(tslot)) * cfg.dim;
                                for (uint32_t d = 0u; d < cfg.dim; ++d) {
                                    dst[d] = 0.25f * (xs[d] + xs[cfg.dim + d] + xs[2u * cfg.dim + d] + xs[3u * cfg.dim + d]);
                                }
                            }
                        }
                    }

                    if (!r->forward(pkt.residual.data(), B, pkt.hdr.start_pos, nullptr, &step_err,
                                    pkt.pre_mix.data(), &shared_attn)) {
                        std::fprintf(stderr, "[ds41-worker] Layer %u forward error: %s\n",
                                     r->weights().layer_id, step_err.c_str());
                        return false;
                    }
                }
                last_end_pos = pkt.hdr.start_pos + B;

                if (!terminal_head) {
                    if (owns_outbound_kv) {
                        auto& r_src = runners[outbound_kv_src - layer_start];
                        const bool send_ik_cand = (outbound_kv_src == cfg.candidate_source_layer);
                        const bool send_topk = !cfg.is_index_source(next_layer);
                        if (!r_src->pack_shared_kv_state(pkt.hdr.start_pos, B, shared_attn,
                                                         send_ik_cand, send_topk, pkt.l20_state)) {
                            std::fprintf(stderr, "[ds41-worker] Failed packing shared KV state\n");
                            return false;
                        }
                    } else if (outbound_kv_src == UINT32_MAX) {
                        pkt.l20_state.clear();
                    }
                }
                layers_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_cb0).count();

                if (terminal_head && lm_head) {
                    auto push_recent = [&](uint32_t tok) {
                        recent_gen_tokens.push_back(tok);
                        if (recent_gen_tokens.size() > 256u) {
                            recent_gen_tokens.erase(recent_gen_tokens.begin(),
                                                    recent_gen_tokens.begin() + static_cast<ptrdiff_t>(recent_gen_tokens.size() - 256u));
                        }
                    };
                    auto splitmix64_u01 = [](uint64_t x) -> double {
                        x += 0x9E3779B97F4A7C15ull;
                        x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
                        x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
                        x = x ^ (x >> 31);
                        return static_cast<double>(x >> 11) * (1.0 / 9007199254740992.0);
                    };

                    auto verify_draft_rows = [&](std::vector<float>& target_logits,
                                                 const strix::Ds41SampleParams& sp,
                                                 uint64_t seed,
                                                 uint32_t m_offset,
                                                 uint32_t n_rows,
                                                 uint32_t vocab,
                                                 uint32_t* out_toks,
                                                 uint32_t& out_count,
                                                 bool& out_rejected) -> bool {
                        const bool greedy = (sp.temperature <= 1e-5f || sp.top_k == 1u);
                        std::vector<float> p_probs;
                        out_count = 0u;
                        out_rejected = false;
                        for (uint32_t m_local = 0u; m_local < n_rows; ++m_local) {
                            const uint32_t m_glob = m_offset + m_local;
                            const uint32_t cand = saved_draft_batch[m_glob + 1u];
                            float* row = target_logits.data() + static_cast<size_t>(m_local) * vocab;
                            if (greedy) {
                                uint32_t tgt_tok = 0u;
                                float tgt_logit = 0.0f;
                                if (!strix::ds41::Ds41LmHead::sample_from_logits(
                                        row, vocab, sp, seed + m_glob, &recent_gen_tokens, tgt_tok, tgt_logit, nullptr)) {
                                    return false;
                                }
                                if (tgt_tok == cand) {
                                    out_toks[out_count++] = cand;
                                    push_recent(cand);
                                } else {
                                    out_toks[out_count++] = tgt_tok;
                                    push_recent(tgt_tok);
                                    out_rejected = true;
                                    break;
                                }
                            } else {
                                uint32_t dummy_tok = 0u;
                                float dummy_logit = 0.0f;
                                if (!strix::ds41::Ds41LmHead::sample_from_logits(
                                        row, vocab, sp, seed + m_glob, &recent_gen_tokens, dummy_tok, dummy_logit, &p_probs)) {
                                    return false;
                                }
                                const float p_c = p_probs[cand];
                                const bool has_q = (saved_q_probs.size() >= static_cast<size_t>(m_glob + 1u) * vocab);
                                const float q_c = has_q ? saved_q_probs[static_cast<size_t>(m_glob) * vocab + cand] : 0.0f;
                                const double u = splitmix64_u01(seed + 0x100u + m_glob);
                                if (q_c > 0.0f && (p_c >= q_c || u <= static_cast<double>(p_c) / static_cast<double>(q_c))) {
                                    out_toks[out_count++] = cand;
                                    push_recent(cand);
                                } else {
                                    double res_sum = 0.0;
                                    const float* q_row = saved_q_probs.data() + static_cast<size_t>(m_glob) * vocab;
                                    for (uint32_t v = 0u; v < vocab; ++v) {
                                        const float diff = p_probs[v] - (has_q ? q_row[v] : 0.0f);
                                        if (diff > 0.0f) res_sum += diff;
                                    }
                                    uint32_t t_fix = dummy_tok;
                                    if (res_sum > 1e-12) {
                                        const double pick = splitmix64_u01(seed + 0x200u + m_glob) * res_sum;
                                        double acc = 0.0;
                                        t_fix = vocab - 1u;
                                        for (uint32_t v = 0u; v < vocab; ++v) {
                                            const float diff = p_probs[v] - (has_q ? q_row[v] : 0.0f);
                                            if (diff > 0.0f) {
                                                acc += diff;
                                                if (acc >= pick) { t_fix = v; break; }
                                            }
                                        }
                                    }
                                    out_toks[out_count++] = t_fix;
                                    push_recent(t_fix);
                                    out_rejected = true;
                                    break;
                                }
                            }
                        }
                        return true;
                    };
                    auto rollback_tail_caches = [&](uint32_t keep_pos) {
                        for (auto& r : runners) r->rollback_cache(keep_pos);
                        if (needs_remote_kv) {
                            shared_attn.rollback_remote_l20(keep_pos / incoming_ratio, cfg.kv_head_dim, cfg.index_head_dim);
                        }
                        dspark->rollback(keep_pos);
                        last_end_pos = keep_pos;
                    };
                    auto pack_verify_reply = [](uint32_t n_em, uint32_t nd_len,
                                                const uint32_t emitted[9], const uint32_t next_draft[9],
                                                std::vector<uint8_t>& dst) {
                        dst.assign(88u, 0u);
                        std::memcpy(dst.data() + 0u, &n_em, 4u);
                        std::memcpy(dst.data() + 4u, &nd_len, 4u);
                        std::memcpy(dst.data() + 8u, emitted, 36u);
                        std::memcpy(dst.data() + 44u, next_draft, 36u);
                    };

                    if (pkt.skip_lm_head) {
                        const auto t_ds0 = std::chrono::steady_clock::now();
                        if (dspark_ready && !dspark->seed_kv(main_hidden.data(), B, pkt.hdr.start_pos, &step_err)) {
                            std::fprintf(stderr, "[ds41-worker] DSpark seed_kv error: %s\n", step_err.c_str());
                            return false;
                        }
                        dspark_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_ds0).count();
                        verify_out.assign(8u, 0u);
                    } else if (dspark_ready && pkt.is_verify_spec && is_split_a_pkt && B >= 1u && B <= 5u) {
                        if (!is_cont_split_a) {
                            if (pkt.hdr.start_pos != saved_draft_pos) {
                                std::fprintf(stderr, "[ds41-worker] DSpark split Part A pos mismatch (%u vs %u)\n",
                                             pkt.hdr.start_pos, saved_draft_pos);
                                return false;
                            }
                            split_state.seq_id = pkt.hdr.seq_id;
                            split_state.prefix_len = 0u;
                            split_state.start_pos = pkt.hdr.start_pos;
                            split_state.step_seed = 0x9E3779B97F4A7C15ull ^ (++step_counter);
                            split_state.acc_layers_ms = 0.0;
                            split_state.acc_lmhead_ms = 0.0;
                            split_state.acc_dspark_ms = 0.0;
                            split_state.chunks_desc = std::to_string(B);
                        } else {
                            if (split_state.prefix_len + B > 9u) {
                                std::fprintf(stderr, "[ds41-worker] DSpark split prefix overflow (%u + %u)\n",
                                             split_state.prefix_len, B);
                                return false;
                            }
                            split_state.chunks_desc += "+" + std::to_string(B);
                        }
                        const uint32_t m_offset = split_state.prefix_len;
                        const uint64_t seed = split_state.step_seed;
                        strix::Ds41SampleParams sp{};
                        sp.temperature = temperature;
                        if (pkt.has_sample_params) sp = pkt.sample_params;

                        uint32_t emitted_c[5]{};
                        uint32_t n_em_c = 0u;
                        bool rejected_c = false;
                        const bool fast_greedy = (sp.temperature <= 1e-5f || sp.top_k == 1u) && sp.repeat_penalty <= 1.0f;
                        if (fast_greedy) {
                            uint32_t greedy_toks[9]{};
                            const auto t_lm0 = std::chrono::steady_clock::now();
                            if (!lm_head->forward_greedy_batch(pkt.residual.data(), pkt.pre_mix.data(), B, greedy_toks, &step_err)) {
                                std::fprintf(stderr, "[ds41-worker] LmHead greedy split chunk error: %s\n", step_err.c_str());
                                return false;
                            }
                            lmhead_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_lm0).count();
                            for (uint32_t m_local = 0u; m_local < B; ++m_local) {
                                const uint32_t m_glob = m_offset + m_local;
                                const uint32_t cand = saved_draft_batch[m_glob + 1u];
                                const uint32_t tgt_tok = greedy_toks[m_local];
                                if (tgt_tok == cand) {
                                    emitted_c[n_em_c++] = cand;
                                    push_recent(cand);
                                } else {
                                    emitted_c[n_em_c++] = tgt_tok;
                                    push_recent(tgt_tok);
                                    rejected_c = true;
                                    break;
                                }
                            }
                        } else {
                            std::vector<float>& target_logits = reusable_target_logits;
                            const auto t_lm0 = std::chrono::steady_clock::now();
                            if (!lm_head->forward_batch(pkt.residual.data(), pkt.pre_mix.data(), B, target_logits, &step_err)) {
                                std::fprintf(stderr, "[ds41-worker] LmHead split chunk batch error: %s\n", step_err.c_str());
                                return false;
                            }
                            lmhead_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_lm0).count();
                            const uint32_t vocab = lm_head->vocab_size();
                            if (!verify_draft_rows(target_logits, sp, seed, m_offset, B, vocab, emitted_c, n_em_c, rejected_c)) {
                                return false;
                            }
                        }

                        const auto t_ds0 = std::chrono::steady_clock::now();
                        split_state.active = true;
                        split_state.next_chunk_pos = pkt.hdr.start_pos + B;
                        if (rejected_c) {
                            srv.send_early_abort(pkt.hdr.seq_id, split_state.start_pos, pkt.hdr.start_pos + B);
                            const uint32_t total_em = m_offset + n_em_c;
                            uint32_t emitted9[9]{};
                            for (uint32_t k = 0u; k < m_offset; ++k) emitted9[k] = split_state.emitted_prefix[k];
                            for (uint32_t k = 0u; k < n_em_c; ++k) emitted9[m_offset + k] = emitted_c[k];
                            if (n_em_c < B) {
                                rollback_tail_caches(pkt.hdr.start_pos + n_em_c);
                            }
                            if (n_em_c > 0u &&
                                !dspark->seed_kv(main_hidden.data(), n_em_c, pkt.hdr.start_pos, &step_err)) {
                                std::fprintf(stderr, "[ds41-worker] DSpark split accept seed_kv error: %s\n", step_err.c_str());
                                return false;
                            }
                            uint32_t next_draft[9]{};
                            uint32_t next_draft_len = 0u;
                            const uint32_t last_pos = pkt.hdr.start_pos + n_em_c - 1u;
                            const float* mh_last = main_hidden.data() + static_cast<size_t>(n_em_c - 1u) * 3u * cfg.dim;
                            if (!dspark->draft_block_adaptive(last_pos, mh_last, emitted_c[n_em_c - 1u], sp,
                                                              seed ^ 0xD5A4ull, &recent_gen_tokens, max_verify_batch,
                                                              next_draft, next_draft_len,
                                                              (sp.temperature > 1e-5f) ? &saved_q_probs : nullptr,
                                                              nullptr, &step_err, (n_em_c > 0u))) {
                                std::fprintf(stderr, "[ds41-worker] DSpark split abort draft error: %s\n", step_err.c_str());
                                return false;
                            }
                            dspark_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_ds0).count();
                            for (uint32_t k = 0u; k < 9u; ++k) saved_draft_batch[k] = next_draft[k];
                            saved_draft_pos = split_state.start_pos + total_em;
                            pack_verify_reply(total_em, next_draft_len, emitted9, next_draft, split_state.abort_reply);
                            split_state.aborted = true;
                            split_state.abort_n_em = total_em;
                        } else {
                            if (!dspark->seed_kv(main_hidden.data(), B, pkt.hdr.start_pos, &step_err)) {
                                std::fprintf(stderr, "[ds41-worker] DSpark split chunk seed_kv error: %s\n", step_err.c_str());
                                return false;
                            }
                            dspark_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_ds0).count();
                            std::memcpy(split_state.emitted_prefix + m_offset, emitted_c, B * sizeof(uint32_t));
                            split_state.prefix_len = m_offset + B;
                            split_state.aborted = false;
                            split_state.abort_n_em = 0u;
                        }
                        split_state.acc_layers_ms += layers_ms;
                        split_state.acc_lmhead_ms += lmhead_ms;
                        split_state.acc_dspark_ms += dspark_ms;
                    } else if (is_matching_split_tail) {
                        split_state.active = false;
                        const uint32_t n_a = split_state.prefix_len;
                        if (n_a < 1u || n_a > 8u || n_a + B > 9u) {
                            std::fprintf(stderr, "[ds41-worker] Invalid split prefix len %u for tail B=%u\n", n_a, B);
                            return false;
                        }
                        split_state.chunks_desc += "+" + std::to_string(B);
                        const uint64_t seed = split_state.step_seed;
                        const uint32_t part_a_pos = split_state.start_pos;
                        strix::Ds41SampleParams sp{};
                        sp.temperature = temperature;
                        if (pkt.has_sample_params) sp = pkt.sample_params;

                        const uint32_t n_draft_b = (B > 1u && n_a < 8u) ? std::min<uint32_t>(B - 1u, 8u - n_a) : 0u;
                        uint32_t emitted_b[9]{};
                        uint32_t n_em_b = 0u;
                        bool rejected_b = false;
                        const bool fast_greedy = (sp.temperature <= 1e-5f || sp.top_k == 1u) && sp.repeat_penalty <= 1.0f;
                        if (fast_greedy) {
                            uint32_t greedy_toks[9]{};
                            const auto t_lm0 = std::chrono::steady_clock::now();
                            if (!lm_head->forward_greedy_batch(pkt.residual.data(), pkt.pre_mix.data(), B, greedy_toks, &step_err)) {
                                std::fprintf(stderr, "[ds41-worker] LmHead greedy split tail error: %s\n", step_err.c_str());
                                return false;
                            }
                            lmhead_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_lm0).count();
                            for (uint32_t m_local = 0u; m_local < n_draft_b; ++m_local) {
                                const uint32_t cand = saved_draft_batch[n_a + m_local + 1u];
                                const uint32_t tgt_tok = greedy_toks[m_local];
                                if (tgt_tok == cand) {
                                    emitted_b[n_em_b++] = cand;
                                    push_recent(cand);
                                } else {
                                    emitted_b[n_em_b++] = tgt_tok;
                                    push_recent(tgt_tok);
                                    rejected_b = true;
                                    break;
                                }
                            }
                            if (!rejected_b && B > n_draft_b) {
                                emitted_b[n_em_b++] = greedy_toks[n_draft_b];
                                push_recent(greedy_toks[n_draft_b]);
                            }
                        } else {
                            std::vector<float>& target_logits = reusable_target_logits;
                            const auto t_lm0 = std::chrono::steady_clock::now();
                            if (!lm_head->forward_batch(pkt.residual.data(), pkt.pre_mix.data(), B, target_logits, &step_err)) {
                                std::fprintf(stderr, "[ds41-worker] LmHead split tail batch error: %s\n", step_err.c_str());
                                return false;
                            }
                            lmhead_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_lm0).count();
                            const uint32_t vocab = lm_head->vocab_size();
                            if (n_draft_b > 0u &&
                                !verify_draft_rows(target_logits, sp, seed, n_a, n_draft_b, vocab, emitted_b, n_em_b, rejected_b)) {
                                return false;
                            }
                            if (!rejected_b && B > n_draft_b) {
                                uint32_t bonus_tok = 0u;
                                float bonus_logit = 0.0f;
                                float* row_last = target_logits.data() + static_cast<size_t>(n_draft_b) * vocab;
                                if (!strix::ds41::Ds41LmHead::sample_from_logits(
                                        row_last, vocab, sp, seed + n_a + n_draft_b, &recent_gen_tokens, bonus_tok, bonus_logit, nullptr)) {
                                    return false;
                                }
                                emitted_b[n_em_b++] = bonus_tok;
                                push_recent(bonus_tok);
                            }
                        }

                        uint32_t emitted[9]{};
                        for (uint32_t k = 0u; k < n_a; ++k) emitted[k] = split_state.emitted_prefix[k];
                        for (uint32_t k = 0u; k < n_em_b; ++k) emitted[n_a + k] = emitted_b[k];
                        const uint32_t n_emitted = n_a + n_em_b;
                        srv.send_anchor_ready(pkt.hdr.seq_id, part_a_pos, n_emitted, emitted);

                        const auto t_ds0 = std::chrono::steady_clock::now();
                        if (n_em_b < B) {
                            rollback_tail_caches(pkt.hdr.start_pos + n_em_b);
                        }
                        if (n_em_b > 0u &&
                            !dspark->seed_kv(main_hidden.data(), n_em_b, pkt.hdr.start_pos, &step_err)) {
                            std::fprintf(stderr, "[ds41-worker] DSpark split tail seed_kv error: %s\n", step_err.c_str());
                            return false;
                        }

                        uint32_t next_draft[9]{};
                        uint32_t next_draft_len = 0u;
                        const uint32_t last_pos = pkt.hdr.start_pos + n_em_b - 1u;
                        const float* mh_last = main_hidden.data() + static_cast<size_t>(n_em_b - 1u) * 3u * cfg.dim;
                        if (!dspark->draft_block_adaptive(last_pos, mh_last, emitted[n_emitted - 1u], sp,
                                                          seed ^ 0xD5A4ull, &recent_gen_tokens, max_verify_batch,
                                                          next_draft, next_draft_len,
                                                          (sp.temperature > 1e-5f) ? &saved_q_probs : nullptr,
                                                          nullptr, &step_err, (n_em_b > 0u))) {
                            std::fprintf(stderr, "[ds41-worker] DSpark split tail draft error: %s\n", step_err.c_str());
                            return false;
                        }
                        dspark_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_ds0).count();
                        for (uint32_t k = 0u; k < 9u; ++k) saved_draft_batch[k] = next_draft[k];
                        saved_draft_pos = part_a_pos + n_emitted;
                        pack_verify_reply(n_emitted, next_draft_len, emitted, next_draft, verify_out);
                        layers_ms += split_state.acc_layers_ms;
                        lmhead_ms += split_state.acc_lmhead_ms;
                        dspark_ms += split_state.acc_dspark_ms;
                    } else if (dspark_ready && pkt.is_verify_spec && B >= 2u) {
                        if (pkt.hdr.start_pos != saved_draft_pos) {
                            std::fprintf(stderr, "[ds41-worker] DSpark verify pos mismatch (%u vs %u)\n",
                                         pkt.hdr.start_pos, saved_draft_pos);
                            return false;
                        }
                        const uint64_t seed = 0x9E3779B97F4A7C15ull ^ (++step_counter);
                        strix::Ds41SampleParams sp{};
                        sp.temperature = temperature;
                        if (pkt.has_sample_params) sp = pkt.sample_params;

                        uint32_t emitted[9]{};
                        uint32_t n_emitted = 0u;
                        const uint32_t n_draft = std::min<uint32_t>(B - 1u, 8u);
                        bool rejected = false;
                        const bool fast_greedy = (sp.temperature <= 1e-5f || sp.top_k == 1u) && sp.repeat_penalty <= 1.0f;
                        if (fast_greedy) {
                            uint32_t greedy_toks[9]{};
                            const auto t_lm0 = std::chrono::steady_clock::now();
                            if (!lm_head->forward_greedy_batch(pkt.residual.data(), pkt.pre_mix.data(), B, greedy_toks, &step_err)) {
                                std::fprintf(stderr, "[ds41-worker] LmHead greedy batch error: %s\n", step_err.c_str());
                                return false;
                            }
                            lmhead_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_lm0).count();
                            for (uint32_t m_local = 0u; m_local < n_draft; ++m_local) {
                                const uint32_t cand = saved_draft_batch[m_local + 1u];
                                const uint32_t tgt_tok = greedy_toks[m_local];
                                if (tgt_tok == cand) {
                                    emitted[n_emitted++] = cand;
                                    push_recent(cand);
                                } else {
                                    emitted[n_emitted++] = tgt_tok;
                                    push_recent(tgt_tok);
                                    rejected = true;
                                    break;
                                }
                            }
                            if (!rejected && B > n_draft) {
                                emitted[n_emitted++] = greedy_toks[n_draft];
                                push_recent(greedy_toks[n_draft]);
                            }
                        } else {
                            std::vector<float>& target_logits = reusable_target_logits;
                            const auto t_lm0 = std::chrono::steady_clock::now();
                            if (!lm_head->forward_batch(pkt.residual.data(), pkt.pre_mix.data(), B, target_logits, &step_err)) {
                                std::fprintf(stderr, "[ds41-worker] LmHead batch error: %s\n", step_err.c_str());
                                return false;
                            }
                            lmhead_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_lm0).count();

                            const uint32_t vocab = lm_head->vocab_size();
                            if (!verify_draft_rows(target_logits, sp, seed, 0u, n_draft, vocab, emitted, n_emitted, rejected)) {
                                return false;
                            }

                            if (!rejected && B > n_draft) {
                                uint32_t bonus_tok = 0u;
                                float bonus_logit = 0.0f;
                                float* row_last = target_logits.data() + static_cast<size_t>(n_draft) * vocab;
                                if (!strix::ds41::Ds41LmHead::sample_from_logits(
                                        row_last, vocab, sp, seed + n_draft, &recent_gen_tokens, bonus_tok, bonus_logit, nullptr)) {
                                    return false;
                                }
                                emitted[n_emitted++] = bonus_tok;
                                push_recent(bonus_tok);
                            }
                        }

                        srv.send_anchor_ready(pkt.hdr.seq_id, pkt.hdr.start_pos, n_emitted, emitted);
                        const auto t_ds0 = std::chrono::steady_clock::now();
                        if (n_emitted < B) {
                            rollback_tail_caches(pkt.hdr.start_pos + n_emitted);
                        }
                        if (n_emitted > 0u &&
                            !dspark->seed_kv(main_hidden.data(), n_emitted, pkt.hdr.start_pos, &step_err)) {
                            std::fprintf(stderr, "[ds41-worker] DSpark accept seed_kv error: %s\n", step_err.c_str());
                            return false;
                        }

                        uint32_t next_draft[9]{};
                        uint32_t next_draft_len = 0u;
                        const uint32_t last_pos = pkt.hdr.start_pos + n_emitted - 1u;
                        const float* mh_last = main_hidden.data() + static_cast<size_t>(n_emitted - 1u) * 3u * cfg.dim;
                        if (!dspark->draft_block_adaptive(last_pos, mh_last, emitted[n_emitted - 1u], sp,
                                                          seed ^ 0xD5A4ull, &recent_gen_tokens, max_verify_batch,
                                                          next_draft, next_draft_len,
                                                          (sp.temperature > 1e-5f) ? &saved_q_probs : nullptr,
                                                          nullptr, &step_err, (n_emitted > 0u))) {
                            std::fprintf(stderr, "[ds41-worker] DSpark draft error: %s\n", step_err.c_str());
                            return false;
                        }
                        dspark_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_ds0).count();
                        for (uint32_t k = 0u; k < 9u; ++k) saved_draft_batch[k] = next_draft[k];
                        saved_draft_pos = pkt.hdr.start_pos + n_emitted;
                        pack_verify_reply(n_emitted, next_draft_len, emitted, next_draft, verify_out);
                    } else {
                        uint32_t best_tok = 0u;
                        float best_logit = 0.0f;
                        const uint64_t seed = 0x9E3779B97F4A7C15ull ^ (++step_counter);
                        strix::Ds41SampleParams sp{};
                        sp.temperature = temperature;
                        if (pkt.has_sample_params) sp = pkt.sample_params;
                        const auto t_lm0 = std::chrono::steady_clock::now();
                        if (!lm_head->forward_last(pkt.residual.data(), pkt.pre_mix.data(), B,
                                                   best_tok, best_logit, sp, seed, &recent_gen_tokens,
                                                   nullptr, &step_err)) {
                            std::fprintf(stderr, "[ds41-worker] LmHead error: %s\n", step_err.c_str());
                            return false;
                        }
                        lmhead_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_lm0).count();
                        push_recent(best_tok);

                        if (dspark_ready) {
                            if (B == 1u) {
                                uint32_t em1[9]{};
                                em1[0] = best_tok;
                                srv.send_anchor_ready(pkt.hdr.seq_id, pkt.hdr.start_pos, 1u, em1);
                            }
                            const auto t_ds0 = std::chrono::steady_clock::now();
                            if (B > 0u &&
                                !dspark->seed_kv(main_hidden.data(), B, pkt.hdr.start_pos, &step_err)) {
                                std::fprintf(stderr, "[ds41-worker] DSpark prefill seed_kv error: %s\n", step_err.c_str());
                                return false;
                            }
                            uint32_t next_draft[9]{};
                            uint32_t next_draft_len = 0u;
                            const uint32_t last_pos = pkt.hdr.start_pos + B - 1u;
                            const float* mh_last = main_hidden.data() + static_cast<size_t>(B - 1u) * 3u * cfg.dim;
                            if (!dspark->draft_block_adaptive(last_pos, mh_last, best_tok, sp,
                                                              seed ^ 0xD5A4ull, &recent_gen_tokens, max_verify_batch,
                                                              next_draft, next_draft_len,
                                                              (sp.temperature > 1e-5f) ? &saved_q_probs : nullptr,
                                                              nullptr, &step_err, (B > 0u))) {
                                std::fprintf(stderr, "[ds41-worker] DSpark draft error: %s\n", step_err.c_str());
                                return false;
                            }
                            dspark_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_ds0).count();
                            for (uint32_t k = 0u; k < 9u; ++k) saved_draft_batch[k] = next_draft[k];
                            saved_draft_pos = pkt.hdr.start_pos + B;

                            verify_out.assign(88u, 0u);
                            const uint32_t n_em = 1u;
                            uint32_t emitted[9]{};
                            emitted[0] = best_tok;
                            std::memcpy(verify_out.data() + 0u, &n_em, 4u);
                            std::memcpy(verify_out.data() + 4u, &next_draft_len, 4u);
                            std::memcpy(verify_out.data() + 8u, emitted, 36u);
                            std::memcpy(verify_out.data() + 44u, next_draft, 36u);
                        } else {
                            verify_out.resize(8u);
                            std::memcpy(verify_out.data() + 0u, &best_tok, 4u);
                            std::memcpy(verify_out.data() + 4u, &best_logit, 4u);
                        }
                    }
                }
                if (!pkt.skip_lm_head && !is_split_a_pkt) {
                    const double total_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_cb0).count();
                    const double log_total_ms = is_matching_split_tail ? (layers_ms + lmhead_ms + dspark_ms) : total_ms;
                    const uint64_t pstep = ++prof_steps;
                    if (pstep <= 5ull || (pstep % 10ull) == 0ull) {
                        char b_buf[48]{};
                        if (is_matching_split_tail) {
                            std::snprintf(b_buf, sizeof(b_buf), "%s", split_state.chunks_desc.c_str());
                        } else {
                            std::snprintf(b_buf, sizeof(b_buf), "%u", B);
                        }
                        uint64_t g_hits = 0ull, g_tot = 0ull;
                        size_t d_used = 0u, d_cap = 0u;
                        if (gpu_backend && gpu_backend->get_cache_stats(g_hits, g_tot, d_used, d_cap)) {
                            const double pct = (g_tot > 0ull) ? (100.0 * static_cast<double>(g_hits) / static_cast<double>(g_tot)) : 0.0;
                            const uint64_t d_hits = (g_hits >= prev_prof_hits) ? (g_hits - prev_prof_hits) : g_hits;
                            const uint64_t d_tot = (g_tot >= prev_prof_tot) ? (g_tot - prev_prof_tot) : g_tot;
                            const double win_pct = (d_tot > 0ull) ? (100.0 * static_cast<double>(d_hits) / static_cast<double>(d_tot)) : pct;
                            prev_prof_hits = g_hits;
                            prev_prof_tot = g_tot;
                            std::printf("[ds41-prof] L%u..%u step=%llu B=%s total=%.1fms (layers=%.1f lm=%.1f dspark=%.1f) hit=%.1f%% win=%.1f%% dense=%.0f/%.0fMiB\n",
                                        layer_start, layer_end, static_cast<unsigned long long>(pstep),
                                        b_buf,
                                        log_total_ms, layers_ms, lmhead_ms, dspark_ms, pct, win_pct,
                                        static_cast<double>(d_used) / (1024.0 * 1024.0),
                                        static_cast<double>(d_cap) / (1024.0 * 1024.0));
                        } else {
                            std::printf("[ds41-prof] L%u..%u step=%llu B=%s total=%.1fms (layers=%.1f lm=%.1f dspark=%.1f)\n",
                                        layer_start, layer_end, static_cast<unsigned long long>(pstep),
                                        b_buf,
                                        log_total_ms, layers_ms, lmhead_ms, dspark_ms);
                        }
                        std::fflush(stdout);
                    }
                }
                return true;
            },
            terminal_head ? std::string() : next_host,
            terminal_head ? 0 : next_port,
            use_q8,
            &err)) {
        std::fprintf(stderr, "[ds41-worker] Failed to start StrixLink-PQ server: %s\n", err.c_str());
        return 1;
    }

    std::printf("[ds41-worker] Ready: layers %u..%u | port=%d | backend=%s | dense=%s | codec=%s | engram=%s | dspark=%s | %s\n",
                layer_start, layer_end, srv.listen_port(),
                gpu_backend ? gpu_backend->name() : "cpu",
                use_q4_dense ? "q4_64" : ((db || !use_cpu_q8_dense) ? "fp8" : "q8_64"),
                use_q8 ? "q8_64" : "bf16",
                has_engram ? ("L" + std::to_string(engram_layer_id)).c_str() : "off",
                dspark_ready ? (dspark_q4 ? "on(q4)" : "on(fp8)") : "off",
                terminal_head ? "TERMINAL_HEAD" : ("RELAY->" + next_host + ":" + std::to_string(next_port)).c_str());
    std::fflush(stdout);

    while (!g_stop.load()) {
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }
    srv.stop();
    psk.clear();
    return 0;
}
