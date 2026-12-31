#include "dory2_runner.h"
#include "engine_internal.h"
#include "strix/dense_gqa_model.h"
#include "strix/gemma4_model.h"
#include "strix/gemma4_multimodal.h"
#include "strix/muse_glimmer_vision.h"
#include "strix/server_grammar_horizon.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace {

// Minimal self-contained JSON helpers for reading /tmp/strix_golden/*.json
std::string read_file_str(const std::string& path) {
    std::ifstream f(path);
    if (!f) return "";
    std::ostringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

std::vector<int32_t> extract_int_array(const std::string& json, const std::string& key) {
    std::vector<int32_t> out;
    const std::string needle = "\"" + key + "\"";
    size_t p = json.find(needle);
    if (p == std::string::npos) return out;
    p = json.find('[', p + needle.size());
    if (p == std::string::npos) return out;
    ++p;
    while (p < json.size()) {
        while (p < json.size() && (json[p] == ' ' || json[p] == '\n' || json[p] == '\r' || json[p] == '\t' || json[p] == ',')) ++p;
        if (p >= json.size() || json[p] == ']') break;
        char* endp = nullptr;
        long v = std::strtol(json.c_str() + p, &endp, 10);
        if (endp == json.c_str() + p) break;
        out.push_back(static_cast<int32_t>(v));
        p = static_cast<size_t>(endp - json.c_str());
    }
    return out;
}

struct GoldenLogprob {
    int32_t id = 0;
    float   logprob = 0.0f;
};

std::vector<GoldenLogprob> extract_first_top64(const std::string& json) {
    std::vector<GoldenLogprob> out;
    size_t p = json.find("\"first_token_top64\"");
    if (p == std::string::npos) return out;
    size_t arr_start = json.find('[', p);
    if (arr_start == std::string::npos) return out;
    size_t arr_end = json.find(']', arr_start);
    if (arr_end == std::string::npos) return out;
    std::string sub = json.substr(arr_start, arr_end - arr_start + 1);

    size_t cur = 0;
    while (true) {
        size_t id_pos = sub.find("\"id\"", cur);
        if (id_pos == std::string::npos) break;
        size_t colon1 = sub.find(':', id_pos);
        int32_t id = std::atoi(sub.c_str() + colon1 + 1);
        size_t lp_pos = sub.find("\"logprob\"", colon1);
        if (lp_pos == std::string::npos) break;
        size_t colon2 = sub.find(':', lp_pos);
        float lp = std::strtof(sub.c_str() + colon2 + 1, nullptr);
        out.push_back({id, lp});
        cur = colon2 + 1;
    }
    return out;
}

double compute_logsoftmax_cosine(const float* logits, int32_t vocab,
                                 const std::vector<GoldenLogprob>& ref,
                                 float* out_max_abs_rel_err) {
    if (ref.empty()) return 0.0;
    float mx = logits[0];
    for (int32_t i = 1; i < vocab; ++i) {
        if (logits[i] > mx) mx = logits[i];
    }
    double lse = 0.0;
    for (int32_t i = 0; i < vocab; ++i) {
        lse += std::exp(static_cast<double>(logits[i] - mx));
    }
    const double log_z = static_cast<double>(mx) + std::log(lse);

    // Compare relative logits (logprob[i] - logprob[0]) and absolute logprobs
    double dot = 0.0, na = 0.0, nb = 0.0;
    float max_err = 0.0f;
    const double our0 = static_cast<double>(logits[ref[0].id]) - log_z;
    const double ref0 = static_cast<double>(ref[0].logprob);

    for (const auto& g : ref) {
        if (g.id < 0 || g.id >= vocab) continue;
        const double our_lp  = static_cast<double>(logits[g.id]) - log_z;
        const double our_rel = our_lp - our0;
        const double ref_rel = static_cast<double>(g.logprob) - ref0;
        dot += our_lp * g.logprob;
        na  += our_lp * our_lp;
        nb  += static_cast<double>(g.logprob) * g.logprob;
        const float err = static_cast<float>(std::fabs(our_rel - ref_rel));
        if (err > max_err) max_err = err;
    }
    if (out_max_abs_rel_err) *out_max_abs_rel_err = max_err;
    return (na > 0.0 && nb > 0.0) ? (dot / (std::sqrt(na) * std::sqrt(nb))) : 0.0;
}

void print_usage(const char* prog) {
    std::printf(
        "Usage: %s -m <trunk.gguf> [options]\n"
        "  --engram <path>        PLE Engram GGUF file\n"
        "  --engram-direct        Stream PLE Engram rows directly from SSD (bounded OS page cache)\n"
        "  --no-engram-direct     Force mmap mode for PLE Engram shard\n"
        "  --mtp-gguf <path>      Optional standalone MTP GGUF (default: embedded blk.40)\n"
        "  --mtp-override <path>  Override embedded blk.40.* MTP weights with external GGUF patch\n"
        "  --steer <path>         Rank-1 steering binary file\n"
        "  --dflash2 <path>       Enable DFlash2 block-diffusion drafter GGUF (B=8 parallel draft)\n"
        "  --dflash2-bf16         Keep DFlash2 weights in BF16 (disable on-the-fly Q8_0 quant)\n"
        "  --dflash2-full-lmhead  Use full 248K Q6_K lm_head for DFlash2 instead of 16K shortlist\n"
        "  --hybrid-router        Enable Safe-Fallback Hybrid Drafter Router (ON by default when DFlash2+MTP loaded)\n"
        "  --no-hybrid-router     Disable Hybrid Drafter Router (stay on DFlash2)\n"
        "  --drafter-long-ctx <N> Route pos >= N directly to blk.40 MTP (default: 8192)\n"
        "  --shortlist <path>     16K Q4_K shortlist sidecar (.bin)\n"
        "  --csv-svd <path>       CSV-SVD exact verify sidecar (.bin)\n"
        "  --shader-dir <dir>     SPIR-V shader directory\n"
        "  --ctx <N>              Max sequence length (default: 8192)\n"
        "  --batch <N>            Max prefill chunk size (default: 512)\n"
        "  --kv <fp16|int8>       QSA + MTP KV cache precision (default: fp16)\n"
        "  --mtp <0|1>            Enable native MTP drafting (default: 1)\n"
        "  --mtp-depth <1..4>     MTP chain draft depth (default: 2)\n"
        "  --mtp-adaptive         Dynamically adapt MTP depth (1..4) from rolling acceptance rate\n"
        "  --prompt-lookup        Enable O(1) Prompt-Lookup suffix matcher (0 ms draft, K=4..8 verify; ON w/ MTP)\n"
        "  --no-prompt-lookup     Disable Prompt-Lookup suffix matcher\n"
        "  --lookup-max <3..7>    Max verbatim draft tokens per Prompt-Lookup round (default: 6)\n"
        "  --tree                 Enable 5-node Width-2 Depth-3 branching tree + TreeWY\n"
        "  --cpu-shortlist        Run 16K Q4_K shortlist on Zen 5 L3 AVX-512 instead of GPU\n"
        "  --use-csv-svd          Enable CSV-SVD branch-and-bound verify lm_head\n"
        "  --no-prerecord         Disable pre-recorded single-token BDA CB\n"
        "  --bf16-gdn             Tier 2: BF16 DeltaNet recurrent state\n"
        "  --hadamard             Tier 2: Enable online FWHT for Hadamard-repacked weights\n"
        "  --adaptive-k <thresh>  Tier 2: Adaptive Top-k prob threshold (e.g. 0.88)\n"
        "  --adaptive-k-min <k>   Tier 2: Min experts kept for Adaptive-k (default: 5)\n"
        "  --moe-spec <B>         Tier 2: MoE-Spec verify expert budget per layer (e.g. 16)\n"
        "  --moe-cpu-layers <N>   Tiered MoE: Keep tail N trunk routed MoE layers on CPU (default: 0)\n"
        "  --vram-budget-gb <GB>  Tiered MoE: Auto-pick tail CPU MoE layers to fit VRAM budget in GiB\n"
        "  --arena-mb <N>         Tier 1/2 pinned host expert arena budget in MiB (0 = auto / env STRIX_ARENA_BUDGET_MB)\n"
        "  --vram-expert-mb <N>   Tier 0 resident expert pool budget in MiB (0 = auto)\n"
        "  --gmoe-profile <path>  Optional .gmoe.profile hot-expert warmup profile path\n"
        "  --strixe2-dir <dir>    Directory with layer_XX_cold.strixe 2.25 bpw HTQ2 cold experts\n"
        "  --flatquant-factors <p> Optional FlatQuant Kronecker P_L/P_R .safetensors override\n"
        "  --mmproj <path>        Optional Gemma 4 / Muse-Glimmer-1.5 multimodal projector GGUF\n"
        "  --dory-loops <1..4>    Dory 2.0 Elastic Latent Recurrence loop count (alias: --num-loops)\n"
        "  --override-kv <spec>   GGUF KV override (e.g. dory2.num_loops=int:2)\n"
        "  --dory2-kv-mode <m>    Dory 2.0 KV cache mode (per_loop|last_loop)\n"
        "  --no-async-prefetch    Disable async Tier 1 -> Tier 0 DMA expert prefetch\n"
        "  --thinking <0|1>       Enable reasoning/thinking output (default: 0)\n"
        "  --max-think-tokens <N> Max reasoning tokens inside think block (0 = unlimited, <0 = auto)\n"
        "  --verify-golden <dir>  Verify Stage 0 parity against golden JSON dir (e.g. /tmp/strix_golden)\n"
        "  --bench                Run controlled pp715/pp2608 + tg128 benchmark\n"
        "  --needle-bench         Run 3-needle long-context verification benchmark (default: 32K,128K)\n"
        "  --needle-ctx <list>    Comma-separated context lengths for --needle-bench (e.g. 32768,131072)\n"
        "  --prefix-bench         Benchmark prefix save/restore & near-tail turn-edit cache hit\n"
        "  --prompt <text>        Run interactive generation on prompt\n"
        "  --prompt-file <path>   Read interactive prompt text from file\n"
        "  --max-tokens <N>       Max tokens to generate (default: 128)\n"
        "  --latent-steps <K>     Run K silent continuous latent-thought steps before decoding (default: 0)\n"
        "  --no-latent-rms-match  Do not rescale fed-back hidden states to prompt embedding RMS\n"
        "  --dump-logits <path>   Dump top-1024 softmax reference calibration distributions (binary)\n"
        "  --eval-kl <path>       Evaluate 262K KL divergence against reference distributions from --dump-logits\n",
        prog);
}

} // namespace

int main(int argc, char** argv) {
    std::string model_path;
    std::string mtp_override_path;
    std::string steer_path;
    std::string golden_dir;
    std::string prompt_text;
    std::string prompt_file;
    std::string dump_nemochonk_lab_path;
    std::string dump_eora_cov_path;
    std::string dump_logits_path;
    std::string eval_kl_path;
    std::string mmproj_path;
    int32_t dory2_num_loops = 0;
    int32_t dory2_kv_mode   = -1;
    bool run_bench = false;
    bool run_needle_bench = false;
    bool run_prefix_bench = false;
    std::vector<int32_t> needle_ctxs;
    bool mtp_adaptive = false;
    int  prompt_lookup_flag = -1; // -1 = auto (ON when use_mtp=true), 0 = force OFF, 1 = force ON
    int  hybrid_router_flag = -1; // -1 = auto (ON when both DFlash2 and MTP loaded), 0 = OFF, 1 = ON
    int32_t lookup_max = 6;
    bool    lookup_max_set = false;
    int32_t max_tokens = 128;
    int32_t latent_steps = 0;
    bool    latent_rms_match = true;
    bool    enable_thinking  = false;
    int32_t max_think_tokens = 0;
    bool    raw_prompt       = false;
    float   temperature      = 0.0f;

    strix::RuntimeOptions opts{};
    opts.max_seq_len = 8192;
    opts.max_batch   = 512;
    opts.use_mtp     = true;
    opts.mtp_depth   = 2; // unified default depth 2 across Qwen4 and Nemochonk
    if (const char* e = std::getenv("STRIX_ENGRAM_DIRECT")) {
        opts.engram_direct = (std::atoi(e) != 0) ? 1 : 0;
    }
    if (const char* e = std::getenv("STRIX_HYBRID_ROUTER")) {
        hybrid_router_flag = (std::atoi(e) != 0) ? 1 : 0;
        if (hybrid_router_flag == 1) opts.use_mtp = true;
    }
    if (const char* e = std::getenv("STRIX_DRAFTER_LONG_CTX")) {
        const int32_t v = std::atoi(e);
        if (v > 0) opts.drafter_long_ctx = v;
    }
    if (const char* e = std::getenv("STRIX_MOE_CPU_LAYERS")) {
        const int32_t v = std::atoi(e);
        if (v >= 0) opts.moe_cpu_layers = v;
    }
    if (const char* e = std::getenv("STRIX_VRAM_BUDGET_GB")) {
        const float v = std::strtof(e, nullptr);
        if (v > 0.0f) opts.vram_budget_gb = v;
    }
    if (const char* e = std::getenv("STRIX_ARENA_BUDGET_MB")) {
        const long long v = std::strtoll(e, nullptr, 10);
        if (v > 0) opts.arena_budget_mb = static_cast<uint32_t>(std::min<long long>(v, UINT32_MAX));
    }

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next_val = [&]() -> std::string {
            if (i + 1 >= argc) { std::fprintf(stderr, "Missing value for %s\n", a.c_str()); std::exit(2); }
            return argv[++i];
        };
        if (a == "-m" || a == "--model")           model_path = next_val();
        else if (a == "--engram" || a == "--ple")  opts.engram_gguf_path = next_val();
        else if (a == "--engram-direct")           opts.engram_direct = 1;
        else if (a == "--no-engram-direct")        opts.engram_direct = 0;
        else if (a == "--mtp-gguf")                opts.mtp_gguf_path = next_val();
        else if (a == "--mtp-override")            mtp_override_path = next_val();
        else if (a == "--steer")                   steer_path = next_val();
        else if (a == "--dflash2")                 opts.dflash2_gguf_path = next_val();
        else if (a == "--dflash2-bf16")            opts.dflash2_quant_mode = 0;
        else if (a == "--dflash2-q8")              opts.dflash2_quant_mode = 1;
        else if (a == "--dflash2-q4k")             opts.dflash2_quant_mode = 2;
        else if (a == "--dflash2-full-lmhead")     opts.dflash2_full_lmhead = true;
        else if (a == "--dflash2-depth")           opts.dflash2_depth = std::clamp(std::atoi(next_val().c_str()), 1, 7);
        else if (a == "--hybrid-router")           { hybrid_router_flag = 1; opts.use_mtp = true; }
        else if (a == "--no-hybrid-router")        hybrid_router_flag = 0;
        else if (a == "--drafter-long-ctx")        opts.drafter_long_ctx = std::max(0, std::atoi(next_val().c_str()));
        else if (a == "--shortlist")               opts.shortlist_path = next_val();
        else if (a == "--csv-svd")                 opts.csv_svd_path = next_val();
        else if (a == "--shader-dir")              opts.shader_dir = next_val();
        else if (a == "--ctx" || a == "-c")        opts.max_seq_len = std::atoi(next_val().c_str());
        else if (a == "--batch" || a == "-b")      opts.max_batch = std::atoi(next_val().c_str());
        else if (a == "--kv") {
            std::string kv = next_val();
            if (kv == "int8" || kv == "q8" || kv == "q8_0") opts.use_int8_kv = true;
            else if (kv == "fp16" || kv == "f16") opts.use_int8_kv = false;
            else { std::fprintf(stderr, "Invalid --kv value '%s' (expected fp16|int8)\n", kv.c_str()); return 2; }
        }
        else if (a == "--mtp")                     opts.use_mtp = (std::atoi(next_val().c_str()) != 0);
        else if (a == "--mtp-depth")               opts.mtp_depth = std::atoi(next_val().c_str());
        else if (a == "--mtp-adaptive")            { opts.use_mtp = true; mtp_adaptive = true; }
        else if (a == "--prompt-lookup")           prompt_lookup_flag = 1;
        else if (a == "--no-prompt-lookup")        prompt_lookup_flag = 0;
        else if (a == "--lookup-max")              { lookup_max = std::atoi(next_val().c_str()); lookup_max_set = true; }
        else if (a == "--tree")                    { opts.use_mtp = true; opts.use_tree_mtp = true; }
        else if (a == "--cpu-shortlist")           opts.use_cpu_shortlist = true;
        else if (a == "--no-shortlist")            opts.use_shortlist_lmhead = false;
        else if (a == "--use-csv-svd")             opts.use_csv_svd = true;
        else if (a == "--no-prerecord")            opts.use_prerecorded_cb = false;
        else if (a == "--bf16-gdn")                opts.use_bf16_deltanet_state = true;
        else if (a == "--hadamard")                opts.use_hadamard_tier2 = true;
        else if (a == "--adaptive-k")              opts.adaptive_k_threshold = std::strtof(next_val().c_str(), nullptr);
        else if (a == "--adaptive-k-min")          opts.adaptive_k_min = std::atoi(next_val().c_str());
        else if (a == "--moe-spec")                opts.moe_spec_budget = std::atoi(next_val().c_str());
        else if (a == "--moe-cpu-layers")          opts.moe_cpu_layers = std::max(0, std::atoi(next_val().c_str()));
        else if (a == "--vram-budget-gb")          opts.vram_budget_gb = std::max(0.0f, std::strtof(next_val().c_str(), nullptr));
        else if (a == "--arena-mb")                opts.arena_budget_mb = static_cast<uint32_t>(std::max(0, std::atoi(next_val().c_str())));
        else if (a == "--vram-expert-mb")          opts.vram_expert_budget_mb = static_cast<uint32_t>(std::max(0, std::atoi(next_val().c_str())));
        else if (a == "--gmoe-profile")            opts.gmoe_profile_path = next_val();
        else if (a == "--strixe2-dir")             opts.strixe2_cold_dir = next_val();
        else if (a == "--flatquant-factors")       opts.flatquant_factors_path = next_val();
        else if (a == "--eora")                    opts.eora_path = next_val();
        else if (a == "--mmproj")                  mmproj_path = next_val();
        else if (a == "--dory-loops" || a == "--num-loops") {
            dory2_num_loops = strix::server::clamp_dory2_loop_count(std::atoi(next_val().c_str()), 4);
        }
        else if (a == "--override-kv") {
            std::string kv_spec = next_val();
            std::string kv_err;
            if (!strix::server::parse_dory2_kv_override(kv_spec, dory2_num_loops, dory2_kv_mode, kv_err)) {
                std::fprintf(stderr, "[strix-bench] %s\n", kv_err.c_str());
                return 2;
            }
        }
        else if (a == "--dory2-kv-mode") {
            std::string dm = next_val();
            if (dm == "per_loop") dory2_kv_mode = 0;
            else if (dm == "last_loop") dory2_kv_mode = 1;
            else { std::fprintf(stderr, "Invalid --dory2-kv-mode '%s'\n", dm.c_str()); return 2; }
        }
        else if (a == "--no-async-prefetch")       opts.enable_async_prefetch = false;
        else if (a == "--verify-golden")           golden_dir = next_val();
        else if (a == "--dump-nemochonk-lab")      dump_nemochonk_lab_path = next_val();
        else if (a == "--dump-eora-cov")           dump_eora_cov_path = next_val();
        else if (a == "--dump-logits")             dump_logits_path = next_val();
        else if (a == "--eval-kl")                 eval_kl_path = next_val();
        else if (a == "--bench")                   run_bench = true;
        else if (a == "--needle-bench")            run_needle_bench = true;
        else if (a == "--prefix-bench")            run_prefix_bench = true;
        else if (a == "--needle-ctx") {
            run_needle_bench = true;
            std::stringstream ss(next_val());
            std::string item;
            while (std::getline(ss, item, ',')) {
                int32_t v = std::atoi(item.c_str());
                if (v > 0) needle_ctxs.push_back(v);
            }
        }
        else if (a == "--prompt" || a == "-p")     prompt_text = next_val();
        else if (a == "--prompt-file")             prompt_file = next_val();
        else if (a == "--max-tokens" || a == "-n") max_tokens = std::atoi(next_val().c_str());
        else if (a == "--thinking")                enable_thinking = (std::atoi(next_val().c_str()) != 0);
        else if (a == "--max-think-tokens")        max_think_tokens = std::atoi(next_val().c_str());
        else if (a == "--temp")                    temperature = static_cast<float>(std::atof(next_val().c_str()));
        else if (a == "--raw")                     raw_prompt = true;
        else if (a == "--latent-steps")            latent_steps = std::max(0, std::atoi(next_val().c_str()));
        else if (a == "--no-latent-rms-match")     latent_rms_match = false;
        else if (a == "-h" || a == "--help")       { print_usage(argv[0]); return 0; }
        else { std::fprintf(stderr, "Unknown arg: %s\n", a.c_str()); print_usage(argv[0]); return 2; }
    }

    if (model_path.empty()) {
        print_usage(argv[0]);
        return 2;
    }

    if (run_needle_bench) {
        if (needle_ctxs.empty()) {
            needle_ctxs = {32768, 131072};
        }
        int32_t max_need = 0;
        for (int32_t c : needle_ctxs) max_need = std::max(max_need, c);
        if (opts.max_seq_len < max_need + 512) {
            opts.max_seq_len = max_need + 512;
        }
    }

    const bool enable_prompt_lookup = (prompt_lookup_flag >= 0) ? (prompt_lookup_flag != 0) : opts.use_mtp;

    // Probe GGUF architecture first so Gemma 4 routes cleanly to Gemma4Runner (CPU/Vulkan)
    std::string probed_arch;
    {
        strix::GgufArchive probe;
        std::string probe_err;
        if (!probe.open(model_path, &probe_err)) {
            std::fprintf(stderr, "[strix-bench] INIT FAILED: %s\n", probe_err.c_str());
            return 1;
        }
        probed_arch = probe.get_str("general.architecture");
        probe.close();
    }

    if (probed_arch == "gemma4") {
        strix::Gemma4Runner gemma4;
        strix::Gemma4LoadOptions gopts{};
        gopts.device_ordinal        = opts.device_ordinal;
        gopts.max_seq_len           = opts.max_seq_len;
        gopts.max_batch             = opts.max_batch;
        gopts.shader_dir            = opts.shader_dir;
        if (opts.use_mtp && !opts.mtp_gguf_path.empty()) {
            gopts.mtp_gguf_path = opts.mtp_gguf_path;
            gopts.mtp_depth     = opts.mtp_depth > 0 ? opts.mtp_depth : 3;
        }
        gopts.use_mtp_shortlist     = opts.use_shortlist_lmhead;
        gopts.arena_budget_mb       = opts.arena_budget_mb;
        gopts.vram_expert_budget_mb = opts.vram_expert_budget_mb;
        gopts.enable_async_prefetch = opts.enable_async_prefetch ? 1u : 0u;
        gopts.moe_cpu_layers        = opts.moe_cpu_layers;
        gopts.gmoe_profile_path     = opts.gmoe_profile_path;

        std::string err;
        const auto t_load0 = std::chrono::steady_clock::now();
        if (!gemma4.init(gopts, model_path, &err)) {
            std::fprintf(stderr, "[strix-bench] Gemma4 INIT FAILED: %s\n", err.c_str());
            return 1;
        }
        strix::PromptLookupDrafter lookup_drafter;
        if (enable_prompt_lookup) {
            lookup_drafter.set_config(2, lookup_max, false, 3);
            lookup_drafter.set_boundary_predicate([&gemma4](int32_t tok) {
                return gemma4.tokenizer().is_stop_token(tok) || gemma4.tokenizer().is_special_token(tok);
            });
            gemma4.set_drafter(&lookup_drafter);
        }
        const double load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_load0).count();
        if (!mmproj_path.empty()) {
            strix::GgufArchive mm_ar;
            std::string mm_err;
            if (!mm_ar.open(mmproj_path, &mm_err)) {
                std::fprintf(stderr, "[strix-bench] WARNING: failed to open --mmproj %s: %s\n",
                             mmproj_path.c_str(), mm_err.c_str());
            } else {
                if (strix::Gemma4VisionTower::is_vision_mmproj(mm_ar)) {
                    strix::Gemma4VisionTower vt;
                    if (vt.init_from_archive(mm_ar, &mm_err)) {
                        std::printf("[strix-bench] Loaded Vision mmproj %s | layers=%d hidden=%d out=%d\n",
                                    mmproj_path.c_str(), vt.num_layers(), vt.hidden_dim(), vt.out_dim());
                    } else {
                        std::fprintf(stderr, "[strix-bench] WARNING: vision mmproj init failed: %s\n", mm_err.c_str());
                    }
                }
                if (strix::Gemma4AudioTower::is_audio_mmproj(mm_ar)) {
                    strix::Gemma4AudioTower at;
                    if (at.init_from_archive(mm_ar, &mm_err)) {
                        std::printf("[strix-bench] Loaded Audio mmproj %s | layers=%d hidden=%d out=%d\n",
                                    mmproj_path.c_str(), at.num_layers(), at.hidden_dim(), at.out_dim());
                    } else {
                        std::fprintf(stderr, "[strix-bench] WARNING: audio mmproj init failed: %s\n", mm_err.c_str());
                    }
                }
                mm_ar.close();
            }
        }
        std::printf("[strix-bench] Loaded %s in %.2fs | Arch=Gemma4 | Backend=%s | Batch=%d | Ctx=%d | Experts=%d(top_k=%d) | ArenaMB=%u | VramExpMB=%u | AsyncPrefetch=%s | PLE=%s | Lookup=%s(max=%d) | MTP=%s(depth=%d,sl=%d)\n",
                    model_path.c_str(), load_s,
                    gemma4.execution_backend(),
                    gemma4.config().max_batch,
                    gemma4.config().max_seq_len,
                    gemma4.config().n_experts,
                    gemma4.config().top_k,
                    gopts.arena_budget_mb,
                    gopts.vram_expert_budget_mb,
                    gopts.enable_async_prefetch ? "ON" : "OFF",
                    gemma4.ple().is_direct_token_mode() ? "DIRECT" : "OFF",
                    enable_prompt_lookup ? "ON" : "OFF",
                    lookup_max,
                    gemma4.has_mtp() ? "ON" : "OFF",
                    gemma4.has_mtp() ? gemma4.mtp_depth() : 0,
                    gemma4.has_mtp() ? gemma4.mtp_shortlist_size() : 0);

        if (run_bench) {
            auto run_g4_case = [&](int32_t n_prompt, int32_t n_gen) {
                std::vector<int32_t> toks(static_cast<size_t>(n_prompt));
                const std::string seed_txt =
                    "def fibonacci(n: int) -> int:\n"
                    "    if n <= 1:\n        return n\n"
                    "    a, b = 0, 1\n"
                    "    for _ in range(2, n + 1):\n"
                    "        a, b = b, a + b\n"
                    "    return b\n\n";
                auto base = gemma4.tokenizer().encode(seed_txt, false);
                if (base.empty()) base = {1, 2, 3};
                for (int32_t i = 0; i < n_prompt; ++i) toks[static_cast<size_t>(i)] = base[static_cast<size_t>(i) % base.size()];

                strix_gen_params_t gp{};
                gp.max_tokens  = n_gen;
                gp.temperature = 0.0f;
                gp.top_k       = 20;
                gp.top_p       = 0.95f;
                strix_metrics_t m{};
                gemma4.generate(toks.data(), n_prompt, gp, nullptr, nullptr, &m);
                std::printf("[bench] pp%d = %6.1f tok/s (%.1f ms) | tg%d = %6.2f tok/s (%.1f ms)\n",
                            n_prompt, m.prefill_tok_per_sec, m.prefill_ms,
                            m.generated_tokens, m.decode_tok_per_sec, m.decode_ms);
            };
            run_g4_case(715, max_tokens);
            run_g4_case(2608, max_tokens);
            return 0;
        }

        if (!prompt_file.empty()) {
            prompt_text = read_file_str(prompt_file);
            if (prompt_text.empty()) {
                std::fprintf(stderr, "[strix-bench] Failed to read --prompt-file: %s\n", prompt_file.c_str());
                return 2;
            }
        }
        if (prompt_text.empty()) {
            prompt_text = "Write a concise Python function to check if a number is prime.";
        }
        std::vector<strix::ChatMessage> msgs = {{"user", prompt_text}};
        const std::string formatted = raw_prompt
            ? prompt_text
            : gemma4.tokenizer().apply_chat_template(msgs, true, enable_thinking, "");
        const auto ids = gemma4.tokenizer().encode(formatted, true);

        strix_gen_params_t gp{};
        gp.max_tokens       = max_tokens;
        gp.temperature      = temperature;
        gp.top_k            = 20;
        gp.top_p            = 0.95f;
        gp.enable_thinking  = enable_thinking ? 1 : 0;
        gp.max_think_tokens = max_think_tokens;
        strix_metrics_t m{};
        auto cb = [](int32_t /*id*/, const char* piece, void* /*ud*/) -> int {
            std::fputs(piece, stdout);
            std::fflush(stdout);
            return 0;
        };
        gemma4.generate(ids.data(), static_cast<int32_t>(ids.size()), gp, cb, nullptr, &m);
        std::printf("\n\n[stats] prompt=%d (%.1f tok/s) | gen=%d (%.2f tok/s)\n",
                    m.prompt_tokens, m.prefill_tok_per_sec,
                    m.generated_tokens, m.decode_tok_per_sec);
        if (m.mtp_rounds > 0) {
            std::printf("[mtp] rounds=%lld | accepted=%lld | accept_rate=%.1f%% | mean_accept=%.2f\n",
                        static_cast<long long>(m.mtp_rounds),
                        static_cast<long long>(m.mtp_accepted_tokens),
                        m.mtp_accept_rate * 100.0,
                        m.mtp_mean_accept_len);
        }
        if (!opts.gmoe_profile_path.empty() && gemma4.config().n_experts > 0) {
            std::string perr;
            if (gemma4.save_gmoe_profile(opts.gmoe_profile_path, &perr)) {
                std::printf("[strix-bench] Saved .gmoe.profile to %s\n", opts.gmoe_profile_path.c_str());
            } else {
                std::fprintf(stderr, "[strix-bench] WARNING: failed saving .gmoe.profile '%s': %s\n",
                             opts.gmoe_profile_path.c_str(), perr.c_str());
            }
        }
        return 0;
    }

    if (probed_arch == "dory2") {
        strix::Dory2Runner dory2;
        strix::Dory2LoadOptions dopts{};
        dopts.device_ordinal = opts.device_ordinal;
        dopts.max_seq_len    = opts.max_seq_len;
        dopts.max_batch      = opts.max_batch;
        dopts.num_loops      = dory2_num_loops;
        dopts.kv_cache_mode  = dory2_kv_mode;
        dopts.shader_dir     = opts.shader_dir;
        std::string err;
        const auto t_load0 = std::chrono::steady_clock::now();
        if (!dory2.init(dopts, model_path, &err)) {
            std::fprintf(stderr, "[strix-bench] Dory2 INIT FAILED: %s\n", err.c_str());
            return 1;
        }
        const double load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_load0).count();
        std::printf("[strix-bench] Loaded %s in %.2fs | Arch=Dory2 | Backend=%s | K=%d/%d | Virtual=%d | KvMode=%s\n",
                    model_path.c_str(), load_s, dory2.execution_backend(),
                    dory2.config().num_loops, dory2.config().max_loops,
                    dory2.config().n_virtual,
                    strix::dory2_kv_cache_mode_name(dory2.config().kv_cache_mode));

        const std::string ptxt = prompt_text.empty()
            ? "What is 17 * 23? Answer concisely."
            : prompt_text;
        const std::string fmt = raw_prompt
            ? ptxt
            : ("<|im_start|>user\n" + ptxt + "<|im_end|>\n<|im_start|>assistant\n<think></think>");
        auto ids = dory2.tokenizer().encode(fmt, true);
        if (ids.empty()) ids = {1, 2, 3};

        strix_gen_params_t gp{};
        gp.max_tokens  = max_tokens;
        gp.temperature = temperature;
        strix_metrics_t met{};
        std::string out_txt;
        auto cb = [](int32_t, const char* piece, void* ud) -> int {
            static_cast<std::string*>(ud)->append(piece);
            return 0;
        };
        dory2.generate(ids.data(), static_cast<int32_t>(ids.size()), gp, cb, &out_txt, &met);
        std::printf("[strix-bench] Dory2 K=%d | pp=%.1f t/s (%d tok) | tg=%.1f t/s (%d tok)\n%s\n",
                    dory2.config().num_loops, met.prefill_tok_per_sec, met.prompt_tokens,
                    met.decode_tok_per_sec, met.generated_tokens, out_txt.c_str());
        return 0;
    }

    if (strix::is_dense_gqa_architecture(probed_arch)) {
        strix::DenseGqaRunner dg;
        strix::DenseGqaLoadOptions dgopts{};
        dgopts.device_ordinal = opts.device_ordinal;
        dgopts.max_seq_len    = opts.max_seq_len;
        dgopts.max_batch      = opts.max_batch;
        dgopts.shader_dir     = opts.shader_dir;
        dgopts.use_int8_kv    = opts.use_int8_kv;
        dgopts.use_fp16_kv    = !opts.use_int8_kv;
        std::string err;
        const auto t_load0 = std::chrono::steady_clock::now();
        if (!dg.init(dgopts, model_path, &err)) {
            std::fprintf(stderr, "[strix-bench] DenseGqa (%s) INIT FAILED: %s\n", probed_arch.c_str(), err.c_str());
            return 1;
        }
        const double load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_load0).count();
        std::printf("[strix-bench] Loaded %s in %.2fs | Arch=%s | Backend=%s | Ctx=%d\n",
                    model_path.c_str(), load_s, probed_arch.c_str(), dg.execution_backend(), dg.config().max_seq_len);

        std::vector<float> img_embeds;
        int32_t img_tokens = 0;
        if (!mmproj_path.empty()) {
            strix::MuseGlimmerVisionTower vt;
            std::string mm_err;
            const auto t_mm0 = std::chrono::steady_clock::now();
            if (!vt.init(mmproj_path, &mm_err)) {
                std::fprintf(stderr, "[strix-bench] Muse-Glimmer mmproj INIT FAILED: %s\n", mm_err.c_str());
                return 1;
            }
            const double mm_load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_mm0).count();
            std::printf("[strix-bench] Loaded Muse-Glimmer Vision mmproj %s (%s) in %.2fs | layers=%d hidden=%d merge=%d out=%d temporal=%s\n",
                        mmproj_path.c_str(), vt.projector_type().c_str(), mm_load_s,
                        vt.num_layers(), vt.hidden_dim(), vt.spatial_merge_size(), vt.out_dim(),
                        vt.has_temporal_patch1() ? "pt2" : "pt1");
            // Encode compact 28x28 RGB smoke pattern (2x2 patches -> 1 visual soft token)
            const int32_t sw = vt.patch_size() * vt.spatial_merge_size();
            const int32_t sh = sw;
            std::vector<float> rgb(static_cast<size_t>(sw * sh * 3), 0.25f);
            for (int32_t y = 0; y < sh; ++y) {
                for (int32_t x = 0; x < sw; ++x) {
                    const size_t idx = static_cast<size_t>(y * sw + x) * 3u;
                    rgb[idx + 0] = static_cast<float>(x) / static_cast<float>(std::max(1, sw - 1));
                    rgb[idx + 1] = static_cast<float>(y) / static_cast<float>(std::max(1, sh - 1));
                    rgb[idx + 2] = 0.5f;
                }
            }
            int32_t gh = 0, gw = 0;
            const auto t_enc0 = std::chrono::steady_clock::now();
            if (!vt.encode_rgb(rgb.data(), sw, sh, img_embeds, &gh, &gw, 2, &mm_err)) {
                std::fprintf(stderr, "[strix-bench] Muse-Glimmer vision encode FAILED: %s\n", mm_err.c_str());
                return 1;
            }
            const double enc_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_enc0).count();
            img_tokens = static_cast<int32_t>(img_embeds.size() / static_cast<size_t>(vt.out_dim()));
            std::printf("[strix-bench] Muse-Glimmer Vision encode %dx%d (grid=%dx%d) -> %d soft token(s) x %d in %.1f ms\n",
                        sw, sh, gh, gw, img_tokens, vt.out_dim(), enc_ms);
        }

        const std::string ptxt = prompt_text.empty() ? "Describe the image briefly." : prompt_text;
        auto ids = dg.tokenizer().encode(ptxt, true);
        if (ids.empty()) ids = {1, 2, 3};
        strix_gen_params_t gp{};
        gp.max_tokens  = max_tokens;
        gp.temperature = temperature;
        strix_metrics_t met{};
        std::string out_txt;
        auto cb = [](int32_t, const char* piece, void* ud) -> int {
            static_cast<std::string*>(ud)->append(piece);
            return 0;
        };
        if (img_tokens > 0) {
            dg.reset();
            if (!dg.encode_image_tokens(img_embeds.data(), img_tokens, 0, &err)) {
                std::fprintf(stderr, "[strix-bench] encode_image_tokens FAILED: %s\n", err.c_str());
                return 1;
            }
            dg.generate_continuation(ids.data(), static_cast<int32_t>(ids.size()), gp, cb, &out_txt, &met);
        } else {
            dg.generate(ids.data(), static_cast<int32_t>(ids.size()), gp, cb, &out_txt, &met);
        }
        std::printf("[strix-bench] DenseGqa (%s) | pp=%.1f t/s (%d tok) | tg=%.1f t/s (%d tok)\n%s\n",
                    probed_arch.c_str(), met.prefill_tok_per_sec, met.prompt_tokens,
                    met.decode_tok_per_sec, met.generated_tokens, out_txt.c_str());
        return 0;
    }

#if !STRIX_HAS_VULKAN
    (void)mtp_override_path; (void)steer_path; (void)golden_dir; (void)prompt_text; (void)prompt_file;
    (void)dump_nemochonk_lab_path; (void)dump_eora_cov_path; (void)dump_logits_path; (void)eval_kl_path;
    (void)run_bench; (void)run_needle_bench; (void)run_prefix_bench; (void)mtp_adaptive;
    (void)hybrid_router_flag; (void)lookup_max; (void)lookup_max_set; (void)max_tokens;
    (void)latent_steps; (void)latent_rms_match; (void)enable_thinking; (void)max_think_tokens;
    (void)raw_prompt; (void)temperature; (void)enable_prompt_lookup;
    std::fprintf(stderr, "[strix-bench] INIT FAILED: Vulkan backend disabled (STRIX_HAS_VULKAN=0) and architecture '%s' requires Vulkan.\n",
                 probed_arch.c_str());
    return 1;
#else
    strix::StrixEngineImpl engine;
    if (!mtp_override_path.empty()) {
        engine.runner.set_mtp_override_path(mtp_override_path);
    }
    engine.speculator.set_adaptive_depth(mtp_adaptive, 4);
    engine.speculator.set_prompt_lookup(enable_prompt_lookup, lookup_max, 3);
    std::string err;
    const auto t_load0 = std::chrono::steady_clock::now();
    if (!engine.runner.init(opts, model_path, &err)) {
        std::fprintf(stderr, "[strix-bench] INIT FAILED: %s\n", err.c_str());
        return 1;
    }
    if (!lookup_max_set && engine.runner.is_nemochonk()) {
        lookup_max = 4;
        engine.speculator.set_prompt_lookup(enable_prompt_lookup, lookup_max, 3);
    }
    if (!steer_path.empty()) {
        int n_steer = engine.runner.load_steering_file(steer_path);
        if (n_steer <= 0) {
            std::fprintf(stderr, "[strix] WARNING: failed to load --steer %s\n", steer_path.c_str());
        }
    }
    const bool both_drafters = engine.runner.dflash2().valid() && opts.use_mtp && engine.runner.weights().has_mtp_layer;
    opts.hybrid_router = (hybrid_router_flag >= 0) ? (hybrid_router_flag != 0) : both_drafters;
    engine.speculator.set_hybrid_router(opts.hybrid_router, opts.drafter_long_ctx);
    const double load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_load0).count();
    const double weight_gib = static_cast<double>(
        engine.runner.is_nemochonk()
            ? engine.runner.nemochonk()->weight_bytes()
            : engine.runner.weights().weight_arena.total_slab_bytes()) / (1024.0 * 1024.0 * 1024.0);
    const double state_gib  = static_cast<double>(
        engine.runner.is_nemochonk()
            ? engine.runner.nemochonk()->state_bytes()
            : engine.runner.scratch().state_arena.total_slab_bytes()) / (1024.0 * 1024.0 * 1024.0);
    const bool shortlist_on = engine.runner.is_nemochonk()
        ? engine.runner.nemochonk()->shortlist_valid()
        : engine.runner.shortlist().valid();
    std::printf("[strix-bench] Loaded %s in %.2fs | GPU=%s | KV=%s | Batch=%d | Ctx=%d | UMA=%.2f GiB (W=%.2f + S=%.2f) | MoE-CPU=%d | PLE=%s | Shortlist=%s | Hadamard=%s | MTP=%s(depth=%d,tree=%d,adaptive=%d) | Lookup=%s(max=%d) | HybridRouter=%s(long_ctx=%d)\n",
                model_path.c_str(), load_s,
                engine.runner.vk_rt().caps().device_name.c_str(),
                opts.use_int8_kv ? "INT8" : "FP16",
                engine.runner.config().max_batch,
                engine.runner.config().max_seq_len,
                weight_gib + state_gib, weight_gib, state_gib,
                engine.runner.config().moe_cpu_layers,
                engine.runner.ple().is_enabled() ? (engine.runner.ple().is_direct() ? "DIRECT" : "ON") : "OFF",
                shortlist_on ? "ON" : "OFF",
                engine.runner.options().use_hadamard_tier2 ? "ON" : "OFF",
                engine.runner.options().use_mtp ? "ON" : "OFF",
                engine.runner.options().mtp_depth,
                engine.runner.options().use_tree_mtp ? 1 : 0, mtp_adaptive ? 1 : 0,
                engine.speculator.prompt_lookup_enabled() ? "ON" : "OFF", engine.speculator.lookup_max(),
                engine.speculator.hybrid_router_enabled() ? "ON" : "OFF", engine.speculator.drafter_long_ctx());

    // ── Mode 0A: 262K Sparse-Head Calibration KL Reference Dumper & Evaluator ──
    if (!dump_logits_path.empty() || !eval_kl_path.empty()) {
        struct KlFileHeader {
            char     magic[8]; // "STXKL01\0"
            uint32_t vocab_size;
            uint32_t n_seqs;
            uint32_t top_k;
            uint32_t reserved;
        };
        constexpr uint32_t kKlTopK = 1024u;
        const int32_t vocab = engine.runner.config().vocab_size;

        if (!dump_logits_path.empty()) {
            std::vector<std::string> texts = {
                "<s>[SYSTEM_PROMPT]You are a precise technical assistant.[/SYSTEM_PROMPT][MODEL_SETTINGS]{\"reasoning_effort\":\"high\"}[/MODEL_SETTINGS][INST]Explain how Mixture-of-Experts routers balance expert load using auxiliary-loss-free bias terms, and derive the gradient with respect to the gating logits.[/INST][THINK]Let's break down auxiliary-loss-free load balancing carefully. Instead of adding a differentiable penalty term to the cross-entropy loss, DeepSeek-V3 and Mistral-5 introduce a per-expert bias b_i added only during Top-K selection.[/THINK]In auxiliary-loss-free routing, the selection score uses s_i + b_i while the combination weights depend only on s_i.",
                "<s>[SYSTEM_PROMPT]Solve math problems step by step.[/SYSTEM_PROMPT][MODEL_SETTINGS]{\"reasoning_effort\":\"high\"}[/MODEL_SETTINGS][INST]Prove that for any prime p > 3, p^2 - 1 is divisible by 24, and find all integers n such that n^3 - n + 6 is a multiple of 12.[/INST][THINK]Write p^2 - 1 = (p - 1)(p + 1). Since p > 3 is prime, p is odd, so p-1 and p+1 are two consecutive even integers; one is divisible by 4 and the other by 2, giving divisibility by 8.[/THINK]Because p is prime and p > 3, p is coprime to 6, so 8 divides (p-1)(p+1) and 3 divides (p-1)(p+1).",
                "<s>[SYSTEM_PROMPT]Write idiomatic high-performance C# 13.[/SYSTEM_PROMPT][MODEL_SETTINGS]{\"reasoning_effort\":\"low\"}[/MODEL_SETTINGS][INST]Implement a zero-allocation dot product over ReadOnlySpan<float> using Vector<float> with scalar tail cleanup.[/INST][THINK]Use System.Numerics.Vector<float>.Count to process aligned SIMD chunks in a loop, then finish remaining elements with a scalar sum.[/THINK]```csharp\npublic static float Dot(ReadOnlySpan<float> a, ReadOnlySpan<float> b) {\n    int i = 0;\n    var acc = Vector<float>.Zero;\n    int step = Vector<float>.Count;\n    for (; i + step <= a.Length; i += step) acc += new Vector<float>(a.Slice(i, step)) * new Vector<float>(b.Slice(i, step));\n    float sum = Vector.Sum(acc);\n    for (; i < a.Length; i++) sum += a[i] * b[i];\n    return sum;\n}\n```",
                "<s>[AVAILABLE_TOOLS][{\"type\":\"function\",\"function\":{\"name\":\"run_query\",\"parameters\":{\"type\":\"object\",\"properties\":{\"sql\":{\"type\":\"string\"}},\"required\":[\"sql\"]}}}][/AVAILABLE_TOOLS][MODEL_SETTINGS]{\"reasoning_effort\":\"low\"}[/MODEL_SETTINGS][INST]Query total sales grouped by region from the orders table.[/INST][THINK]Call run_query with SELECT region, SUM(amount) FROM orders GROUP BY region.[/THINK][TOOL_CALLS]run_query[ARGS]{\"sql\": \"SELECT region, SUM(amount) AS total_sales FROM orders GROUP BY region ORDER BY total_sales DESC\"}</s>"
            };

            std::vector<std::vector<int32_t>> seqs;
            std::vector<uint32_t> eval_counts;
            for (const auto& t : texts) {
                auto ids = engine.runner.tokenizer().encode(t, true);
                if (ids.size() < 28) continue;
                const uint32_t ev = static_cast<uint32_t>(std::min<size_t>(28, ids.size() - 8));
                seqs.push_back(std::move(ids));
                eval_counts.push_back(ev);
            }

            FILE* f = std::fopen(dump_logits_path.c_str(), "wb");
            if (!f) {
                std::fprintf(stderr, "[dump-logits] Failed to open %s\n", dump_logits_path.c_str());
                return 1;
            }
            KlFileHeader hdr{};
            std::memcpy(hdr.magic, "STXKL01\0", 8);
            hdr.vocab_size = static_cast<uint32_t>(vocab);
            hdr.n_seqs     = static_cast<uint32_t>(seqs.size());
            hdr.top_k      = kKlTopK;
            std::fwrite(&hdr, sizeof(hdr), 1, f);

            for (size_t si = 0; si < seqs.size(); ++si) {
                const uint32_t n = static_cast<uint32_t>(seqs[si].size());
                const uint32_t ev = eval_counts[si];
                std::fwrite(&n, sizeof(uint32_t), 1, f);
                std::fwrite(&ev, sizeof(uint32_t), 1, f);
                std::fwrite(seqs[si].data(), sizeof(int32_t), n, f);
            }

            std::vector<float> logits(static_cast<size_t>(vocab));
            std::vector<std::pair<float, uint32_t>> sorted_logits(static_cast<size_t>(vocab));
            uint32_t pos_done = 0;

            for (size_t si = 0; si < seqs.size(); ++si) {
                const auto& ids = seqs[si];
                const int32_t n = static_cast<int32_t>(ids.size());
                const int32_t ev = static_cast<int32_t>(eval_counts[si]);
                const int32_t pfx = n - ev;
                engine.runner.reset();
                if (!engine.runner.prefill(ids.data(), pfx, 0, nullptr, /*compute_logits=*/false)) {
                    std::fclose(f);
                    return 1;
                }
                for (int32_t p = pfx; p < n; ++p) {
                    const int32_t top1 = engine.runner.forward_single(ids[p], p, logits.data(), /*compute_full_lmhead=*/true);
                    if (top1 < 0) {
                        std::fclose(f);
                        return 1;
                    }
                    double mx = logits[0];
                    for (int32_t v = 1; v < vocab; ++v) {
                        if (logits[v] > mx) mx = logits[v];
                    }
                    double sum_e = 0.0;
                    for (int32_t v = 0; v < vocab; ++v) {
                        sum_e += std::exp(static_cast<double>(logits[v]) - mx);
                        sorted_logits[static_cast<size_t>(v)] = {logits[v], static_cast<uint32_t>(v)};
                    }
                    std::partial_sort(sorted_logits.begin(), sorted_logits.begin() + kKlTopK, sorted_logits.end(),
                                      [](const auto& a, const auto& b) { return a.first > b.first; });
                    uint32_t top1_id = static_cast<uint32_t>(top1);
                    double head_sum = 0.0;
                    std::vector<uint32_t> top_ids(kKlTopK);
                    std::vector<float> top_probs(kKlTopK);
                    for (uint32_t k = 0; k < kKlTopK; ++k) {
                        top_ids[k] = sorted_logits[k].second;
                        const double pr = std::exp(static_cast<double>(sorted_logits[k].first) - mx) / sum_e;
                        top_probs[k] = static_cast<float>(pr);
                        head_sum += pr;
                    }
                    const float tail_p = static_cast<float>(std::max(1e-12, 1.0 - head_sum));
                    std::fwrite(&top1_id, sizeof(uint32_t), 1, f);
                    std::fwrite(&tail_p, sizeof(float), 1, f);
                    std::fwrite(top_ids.data(), sizeof(uint32_t), kKlTopK, f);
                    std::fwrite(top_probs.data(), sizeof(float), kKlTopK, f);
                    ++pos_done;
                }
            }
            std::fclose(f);
            std::printf("[dump-logits] Saved %u calibration positions (%u seqs, top-%u) -> %s\n",
                        pos_done, static_cast<uint32_t>(seqs.size()), kKlTopK, dump_logits_path.c_str());
            if (eval_kl_path.empty()) return 0;
        }

        if (!eval_kl_path.empty()) {
            FILE* f = std::fopen(eval_kl_path.c_str(), "rb");
            if (!f) {
                std::fprintf(stderr, "[eval-kl] Cannot open reference %s\n", eval_kl_path.c_str());
                return 1;
            }
            KlFileHeader hdr{};
            if (std::fread(&hdr, sizeof(hdr), 1, f) != 1 || std::memcmp(hdr.magic, "STXKL01\0", 8) != 0 ||
                hdr.vocab_size != static_cast<uint32_t>(vocab)) {
                std::fclose(f);
                std::fprintf(stderr, "[eval-kl] Header/vocab mismatch in %s\n", eval_kl_path.c_str());
                return 1;
            }
            std::vector<std::vector<int32_t>> seqs(hdr.n_seqs);
            std::vector<uint32_t> eval_counts(hdr.n_seqs);
            for (uint32_t si = 0; si < hdr.n_seqs; ++si) {
                uint32_t n = 0, ev = 0;
                if (std::fread(&n, 4, 1, f) != 1 || std::fread(&ev, 4, 1, f) != 1) { std::fclose(f); return 1; }
                seqs[si].resize(n);
                eval_counts[si] = ev;
                if (std::fread(seqs[si].data(), sizeof(int32_t), n, f) != n) { std::fclose(f); return 1; }
            }

            std::vector<float> logits(static_cast<size_t>(vocab));
            std::vector<uint32_t> top_ids(hdr.top_k);
            std::vector<float> top_probs(hdr.top_k);
            std::vector<double> kls;
            uint32_t top1_hits = 0;

            for (uint32_t si = 0; si < hdr.n_seqs; ++si) {
                const auto& ids = seqs[si];
                const int32_t n = static_cast<int32_t>(ids.size());
                const int32_t ev = static_cast<int32_t>(eval_counts[si]);
                const int32_t pfx = n - ev;
                engine.runner.reset();
                if (!engine.runner.prefill(ids.data(), pfx, 0, nullptr, /*compute_logits=*/false)) {
                    std::fclose(f);
                    return 1;
                }
                for (int32_t p = pfx; p < n; ++p) {
                    uint32_t ref_top1 = 0;
                    float tail_p = 0.0f;
                    if (std::fread(&ref_top1, 4, 1, f) != 1 || std::fread(&tail_p, 4, 1, f) != 1 ||
                        std::fread(top_ids.data(), 4, hdr.top_k, f) != hdr.top_k ||
                        std::fread(top_probs.data(), 4, hdr.top_k, f) != hdr.top_k) {
                        std::fclose(f);
                        return 1;
                    }
                    const int32_t cand_top1 = engine.runner.forward_single(ids[p], p, logits.data(), /*compute_full_lmhead=*/true);
                    if (cand_top1 < 0) { std::fclose(f); return 1; }
                    if (static_cast<uint32_t>(cand_top1) == ref_top1) ++top1_hits;

                    double mx = logits[0];
                    for (int32_t v = 1; v < vocab; ++v) {
                        if (logits[v] > mx) mx = logits[v];
                    }
                    double sum_e = 0.0;
                    for (int32_t v = 0; v < vocab; ++v) {
                        sum_e += std::exp(static_cast<double>(logits[v]) - mx);
                    }
                    const double log_z = mx + std::log(sum_e);
                    double kl = 0.0;
                    double q_head_sum = 0.0;
                    for (uint32_t k = 0; k < hdr.top_k; ++k) {
                        const double p_ref = std::max(1e-12, static_cast<double>(top_probs[k]));
                        const double log_q = static_cast<double>(logits[top_ids[k]]) - log_z;
                        const double q_k   = std::exp(log_q);
                        q_head_sum += q_k;
                        kl += p_ref * (std::log(p_ref) - log_q);
                    }
                    const double q_tail = std::max(1e-12, 1.0 - q_head_sum);
                    const double p_tail = std::max(1e-12, static_cast<double>(tail_p));
                    kl += p_tail * std::log(p_tail / q_tail);
                    kls.push_back(std::max(0.0, kl));
                }
            }
            std::fclose(f);
            std::sort(kls.begin(), kls.end());
            double mean_kl = 0.0;
            for (double v : kls) mean_kl += v;
            mean_kl /= std::max<size_t>(1, kls.size());
            const double p50 = kls.empty() ? 0.0 : kls[kls.size() / 2];
            const double p99 = kls.empty() ? 0.0 : kls[std::min(kls.size() - 1, (kls.size() * 99) / 100)];
            const double mx  = kls.empty() ? 0.0 : kls.back();
            const double acc = kls.empty() ? 0.0 : (100.0 * top1_hits / kls.size());
            std::printf("[eval-kl] positions=%zu top1_match=%.2f%% (%u/%zu) mean_kl=%.6f p50=%.6f p99=%.6f max_kl=%.6f\n",
                        kls.size(), acc, top1_hits, kls.size(), mean_kl, p50, p99, mx);
            return 0;
        }
    }

    // ── Mode 0b: Nemochonk EoRA-Eig Activation Covariance Dumper ───────────────
    if (!dump_eora_cov_path.empty()) {
        auto* nc = engine.runner.nemochonk();
        if (!nc) {
            std::fprintf(stderr, "[eora-cov] Model is not Nemochonk.\n");
            return 2;
        }
        std::string cov_prompt = prompt_text;
        if (!prompt_file.empty()) {
            std::ifstream pf(prompt_file);
            if (!pf) {
                std::fprintf(stderr, "[eora-cov] Failed to open prompt file: %s\n", prompt_file.c_str());
                return 2;
            }
            std::stringstream ss;
            ss << pf.rdbuf();
            cov_prompt = ss.str();
        }
        if (cov_prompt.empty()) {
            cov_prompt = "Write a concise explanation of Vulkan subgroup reductions, matrix eigendecomposition, and binary file validation in C++20.";
        }
        std::vector<int32_t> cov_toks = engine.runner.tokenizer().encode(cov_prompt, true);
        std::string cov_err;
        if (!nc->dump_eora_covariances(cov_toks.data(), static_cast<int32_t>(cov_toks.size()), dump_eora_cov_path, &cov_err)) {
            std::fprintf(stderr, "[eora-cov] FAILED: %s\n", cov_err.c_str());
            return 1;
        }
        std::printf("[eora-cov] Saved EoRA covariance file to %s (%zu tokens)\n",
                    dump_eora_cov_path.c_str(), cov_toks.size());
        return 0;
    }

    // ── Mode 0: Nemochonk 7-Node Lab Calibration Trace Dumper ───────────────
    if (!dump_nemochonk_lab_path.empty()) {
        auto* nc = engine.runner.nemochonk();
        if (!nc) {
            std::fprintf(stderr, "[lab-dump] Model is not Nemochonk.\n");
            return 2;
        }
        struct LabWorkload {
            const char* name;
            std::string prompt;
            bool thinking;
        };
        std::string long_log;
        long_log.reserve(24576);
        for (int li = 0; li < 128; ++li) {
            char lbuf[160];
            uint32_t h = static_cast<uint32_t>(li) * 2654435761u;
            std::snprintf(lbuf, sizeof(lbuf),
                          "Log #%04d [node=%u]: status=OK lat=%.1fms csum=%06x qd=%u.\n",
                          li, (h >> 8) & 15u, 1.2 + static_cast<double>((h >> 4) & 63u) * 0.1,
                          h & 0xFFFFFFu, (h >> 16) & 7u);
            long_log += lbuf;
        }
        long_log += "Summarize what the log lines report in two concise sentences.";

        std::vector<LabWorkload> workloads = {
            {"prose", "Explain in three concise bullet points why hybrid Mamba-attention Mixture-of-Experts models are efficient on unified-memory APUs.", false},
            {"math_thinking", "Find all positive integers n such that n^2 + 3n + 2 is divisible by 6. Explain concisely.", true},
            {"csharp_code", "Write a concise zero-allocation C# Span<float> cosine similarity function.", false},
            {"long_ctx", long_log, false}
        };

        std::string sample_mix = workloads[0].prompt + "\n" + workloads[1].prompt + "\n" + workloads[2].prompt + "\n" + long_log;
        auto sample_ids = engine.runner.tokenizer().encode(sample_mix, false);
        if (static_cast<int32_t>(sample_ids.size()) > 256) sample_ids.resize(256);

        std::vector<strix::NemochonkLabBatchProfile> batch_profiles;
        std::vector<double> router_top10_norm;
        double single_cb_ms = 0.0, mtp_draft_ms = 0.0, mqa_256_ms = 0.0, mqa_1536_ms = 0.0, mqa_3072_ms = 0.0;
        std::printf("[lab-dump] Profiling Radeon 890M batch stages B=1..%d...\n", engine.runner.config().max_batch);
        std::fflush(stdout);
        nc->profile_lab_stages(sample_ids.data(), static_cast<int32_t>(sample_ids.size()),
                               batch_profiles, router_top10_norm,
                               single_cb_ms, mtp_draft_ms, mqa_256_ms, mqa_1536_ms, mqa_3072_ms);

        FILE* jf = std::fopen(dump_nemochonk_lab_path.c_str(), "wb");
        if (!jf) {
            std::fprintf(stderr, "[lab-dump] Cannot open output JSON: %s\n", dump_nemochonk_lab_path.c_str());
            return 1;
        }
        std::fprintf(jf, "{\n");
        std::fprintf(jf, "  \"device_name\": \"%s\",\n", engine.runner.vk_rt().caps().device_name.c_str());
        std::fprintf(jf, "  \"n_layers\": %d,\n", nc->config().n_layers);
        std::fprintf(jf, "  \"n_moe_layers\": 28,\n");
        std::fprintf(jf, "  \"n_experts\": %d,\n", nc->config().n_experts);
        std::fprintf(jf, "  \"top_k\": %d,\n", nc->config().n_experts_used);
        std::fprintf(jf, "  \"single_cb_ms\": %.4f,\n", single_cb_ms);
        std::fprintf(jf, "  \"mtp_draft_k10_ms\": %.4f,\n", mtp_draft_ms);
        std::fprintf(jf, "  \"mqa_ctx256_ms\": %.4f,\n", mqa_256_ms);
        std::fprintf(jf, "  \"mqa_ctx1536_ms\": %.4f,\n", mqa_1536_ms);
        std::fprintf(jf, "  \"mqa_ctx3072_ms\": %.4f,\n", mqa_3072_ms);
        std::fprintf(jf, "  \"router_top10_norm\": [");
        for (size_t k = 0; k < router_top10_norm.size(); ++k) {
            std::fprintf(jf, "%s%.6f", (k > 0 ? ", " : ""), router_top10_norm[k]);
        }
        std::fprintf(jf, "],\n");
        std::fprintf(jf, "  \"batch_profiles\": [\n");
        for (size_t bi = 0; bi < batch_profiles.size(); ++bi) {
            const auto& bp = batch_profiles[bi];
            std::fprintf(jf,
                         "    {\"batch\": %d, \"trunk_total_ms\": %.4f, \"moe_only_ms\": %.4f, \"non_moe_ms\": %.4f, "
                         "\"lm_head_ms\": %.4f, \"max_submit_ms_10l\": %.4f, \"avg_unique_experts\": %.3f, \"avg_max_group_dup\": %.3f}%s\n",
                         bp.batch, bp.trunk_total_ms, bp.moe_only_ms, bp.non_moe_ms,
                         bp.lm_head_ms, bp.max_submit_ms_10l, bp.avg_unique_experts, bp.avg_max_group_dup,
                         (bi + 1 < batch_profiles.size()) ? "," : "");
        }
        std::fprintf(jf, "  ],\n");

        std::fprintf(jf, "  \"workloads\": [\n");
        for (size_t wi = 0; wi < workloads.size(); ++wi) {
            const auto& wl = workloads[wi];
            std::vector<strix::ChatMessage> msgs = {{"user", wl.prompt}};
            std::string formatted = engine.runner.tokenizer().apply_chat_template(msgs, true, wl.thinking, "");
            auto prompt_ids = engine.runner.tokenizer().encode(formatted, true);
            const int32_t max_usable = engine.runner.config().max_seq_len - 160;
            if (static_cast<int32_t>(prompt_ids.size()) > max_usable) {
                prompt_ids.resize(static_cast<size_t>(max_usable));
            }

            engine.runner.reset();
            engine.speculator.reset_stats();
            const double tp0 = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
            std::vector<float> logits(static_cast<size_t>(engine.runner.config().vocab_size));
            engine.runner.prefill(prompt_ids.data(), static_cast<int32_t>(prompt_ids.size()), 0, logits.data(), true);
            const double tp1 = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();

            engine.speculator.set_prompt_lookup(true, 6, 3);
            engine.speculator.reset_context(prompt_ids.data(), static_cast<int32_t>(prompt_ids.size()));

            int32_t cur_tok = static_cast<int32_t>(*static_cast<const uint32_t*>(nc->scratch().argmax_out.host_ptr));
            engine.speculator.push_context_token(cur_tok);
            int32_t pos = static_cast<int32_t>(prompt_ids.size());
            const int32_t n_steps = std::min<int32_t>(96, engine.runner.config().max_seq_len - pos - 4);

            std::printf("[lab-dump] Capturing workload '%s' (n_prompt=%zu, steps=%d)...\n", wl.name, prompt_ids.size(), n_steps);
            std::fflush(stdout);

            std::fprintf(jf, "    {\n      \"name\": \"%s\",\n      \"prompt_tokens\": %zu,\n      \"baseline_prefill_ms\": %.3f,\n      \"steps\": [\n",
                         wl.name, prompt_ids.size(), tp1 - tp0);

            int32_t emitted_steps = 0;
            for (int32_t si = 0; si < n_steps; ++si) {
                int32_t d1_t1 = 0, d1_t2 = 0, d2_t1 = 0;
                float d1_p1 = 0.0f, d1_p2 = 0.0f, d2_p1 = 0.0f;
                nc->mtp_draft_step(cur_tok, pos, 0, 1, &d1_t1, &d1_t2, &d1_p1, &d1_p2);
                nc->mtp_draft_step(d1_t1, pos + 1, 1, 2, &d2_t1, nullptr, &d2_p1, nullptr);

                int32_t lk_buf[8] = {};
                int32_t lk_ngram = 0;
                int32_t n_lk = engine.speculator.lookup_index().lookup(engine.runner.tokenizer(), 3, 6, false, lk_buf, &lk_ngram);

                int32_t trunk_tok = nc->forward_single(cur_tok, pos, nullptr, true);
                if (trunk_tok < 0 || engine.runner.tokenizer().is_stop_token(trunk_tok)) {
                    break;
                }

                if (emitted_steps > 0) std::fprintf(jf, ",\n");
                std::fprintf(jf,
                             "        {\"pos\": %d, \"cur\": %d, \"trunk\": %d, \"d1_t1\": %d, \"d1_t2\": %d, "
                             "\"d1_p1\": %.5f, \"d1_p2\": %.5f, \"d2_t1\": %d, \"d2_p1\": %.5f, \"lk_ngram\": %d, \"lk_toks\": [",
                             pos, cur_tok, trunk_tok, d1_t1, d1_t2, d1_p1, d1_p2, d2_t1, d2_p1, lk_ngram);
                for (int32_t li = 0; li < n_lk && li < 6; ++li) {
                    std::fprintf(jf, "%s%d", (li > 0 ? "," : ""), lk_buf[li]);
                }
                std::fprintf(jf, "]}");
                ++emitted_steps;

                cur_tok = trunk_tok;
                engine.speculator.push_context_token(cur_tok);
                ++pos;
            }
            std::fprintf(jf, "\n      ]\n    }%s\n", (wi + 1 < workloads.size()) ? "," : "");
        }
        std::fprintf(jf, "  ]\n}\n");
        std::fclose(jf);
        std::printf("[lab-dump] Wrote Nemochonk lab telemetry to %s\n", dump_nemochonk_lab_path.c_str());
        return 0;
    }

    // ── Mode 1: Stage 0 Golden Parity Verification ──────────────────────────
    if (!golden_dir.empty()) {
        const char* files[3] = {"p1_smoke.json", "p2_code.json", "p3_long2300.json"};
        bool all_pass = true;
        std::vector<float> first_logits(engine.runner.config().vocab_size);

        for (const char* fname : files) {
            const std::string fpath = golden_dir + "/" + fname;
            const std::string raw = read_file_str(fpath);
            if (raw.empty()) {
                std::fprintf(stderr, "[golden] SKIP missing %s\n", fpath.c_str());
                all_pass = false;
                continue;
            }
            const auto prompt_ids = extract_int_array(raw, "prompt_tokens");
            const auto ref_gen    = extract_int_array(raw, "generated_tokens");
            const auto top64      = extract_first_top64(raw);

            engine.runner.reset();
            engine.speculator.reset_stats();

            const auto tp0 = std::chrono::steady_clock::now();
            engine.runner.prefill(prompt_ids.data(), static_cast<int32_t>(prompt_ids.size()), 0, first_logits.data());
            const double pp_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tp0).count();
            engine.speculator.reset_context(prompt_ids.data(), static_cast<int32_t>(prompt_ids.size()));

            float max_rel_err = 0.0f;
            const double cos_sim = compute_logsoftmax_cosine(first_logits.data(), engine.runner.config().vocab_size, top64, &max_rel_err);
            int32_t cur_tok = strix::avx512::sample_greedy(first_logits.data(), engine.runner.config().vocab_size);
            engine.speculator.push_context_token(cur_tok);

            std::vector<int32_t> our_gen;
            our_gen.reserve(ref_gen.size());
            our_gen.push_back(cur_tok);

            strix_gen_params_t gp{};
            gp.max_tokens  = static_cast<int32_t>(ref_gen.size());
            gp.temperature = 0.0f;

            const auto td0 = std::chrono::steady_clock::now();
            int32_t pos = static_cast<int32_t>(prompt_ids.size());
            int32_t buf[8] = {};
            while (our_gen.size() < ref_gen.size() && pos < engine.runner.config().max_seq_len - 8) {
                const int32_t rem = static_cast<int32_t>(ref_gen.size() - our_gen.size());
                const int32_t n = engine.speculator.step(cur_tok, pos, gp, &engine.rng_state,
                                                         buf, std::min<int32_t>(8, rem + 1), nullptr);
                if (n <= 0) break;
                for (int32_t k = 0; k < n && our_gen.size() < ref_gen.size(); ++k) {
                    cur_tok = buf[k];
                    our_gen.push_back(cur_tok);
                    engine.speculator.push_context_token(cur_tok);
                }
                pos = engine.runner.current_pos();
            }
            const double tg_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td0).count();

            int32_t exact_prefix = 0;
            int32_t exact_total  = 0;
            int32_t first_diff   = -1;
            const size_t cmp_n = std::min(our_gen.size(), ref_gen.size());
            for (size_t k = 0; k < cmp_n; ++k) {
                if (our_gen[k] == ref_gen[k]) {
                    ++exact_total;
                    if (first_diff < 0) ++exact_prefix;
                } else if (first_diff < 0) {
                    first_diff = static_cast<int32_t>(k);
                }
            }

            const double pp_tps = 1000.0 * prompt_ids.size() / std::max(pp_ms, 1e-3);
            const double tg_tps = 1000.0 * std::max<size_t>(1, our_gen.size() - 1) / std::max(tg_ms, 1e-3);
            const bool pass = (cos_sim >= 0.99995 && exact_prefix == static_cast<int32_t>(cmp_n));
            if (!pass) all_pass = false;

            const auto& st = engine.speculator.stats();
            std::printf("[golden] %-16s | %s | n_prompt=%4zu | cos=%.6f max_rel_err=%.4f | exact=%d/%zu (prefix=%d) | pp=%6.1f t/s | tg=%5.2f t/s | acc=%.1f%% len=%.2f (d=%.1f v=%.1f c=%.1f ms/r) | lookup=%lld(%lld/%lld) mtp=%lld(%lld/%lld)\n",
                        fname, pass ? "PASS" : "FAIL", prompt_ids.size(), cos_sim, max_rel_err,
                        exact_total, cmp_n, exact_prefix, pp_tps, tg_tps,
                        100.0 * st.accept_rate(),
                        st.mean_accept_len(),
                        st.rounds > 0 ? st.draft_ms / st.rounds : 0.0,
                        st.rounds > 0 ? st.verify_ms / st.rounds : 0.0,
                        st.rounds > 0 ? st.commit_ms / st.rounds : 0.0,
                        static_cast<long long>(st.lookup_rounds), static_cast<long long>(st.lookup_accepted), static_cast<long long>(st.lookup_drafted),
                        static_cast<long long>(st.mtp_rounds), static_cast<long long>(st.mtp_accepted), static_cast<long long>(st.mtp_drafted));
            if (!pass) {
                // Print top-5 logprob comparison for fast parity debugging
                float mx = first_logits[0];
                for (int32_t vi = 1; vi < engine.runner.config().vocab_size; ++vi)
                    if (first_logits[vi] > mx) mx = first_logits[vi];
                double lse = 0.0;
                for (int32_t vi = 0; vi < engine.runner.config().vocab_size; ++vi)
                    lse += std::exp(static_cast<double>(first_logits[vi] - mx));
                double log_z = static_cast<double>(mx) + std::log(lse);
                std::printf("         top5 logprobs (id: ours vs ref): ");
                for (size_t k = 0; k < std::min<size_t>(5, top64.size()); ++k) {
                    double olp = static_cast<double>(first_logits[top64[k].id]) - log_z;
                    std::printf("[%d: %.3f vs %.3f] ", top64[k].id, olp, top64[k].logprob);
                }
                std::printf("\n");
            }
            if (first_diff >= 0) {
                std::printf("         first mismatch at step %d: ours=%d ref=%d\n",
                            first_diff, our_gen[first_diff], ref_gen[first_diff]);
            }
        }
        return all_pass ? 0 : 1;
    }

    // ── Mode 2: Controlled Benchmark (pp715 / pp2608 + tg128) ───────────────
    if (run_bench) {
        auto run_case = [&](int32_t n_prompt, int32_t n_gen) {
            std::vector<int32_t> toks(n_prompt);
            // Realistic deterministic English/code prompt pattern
            const std::string seed_txt =
                "def fibonacci(n: int) -> int:\n"
                "    if n <= 1:\n        return n\n"
                "    a, b = 0, 1\n"
                "    for _ in range(2, n + 1):\n"
                "        a, b = b, a + b\n"
                "    return b\n\n";
            auto base = engine.runner.tokenizer().encode(seed_txt, false);
            if (base.empty()) base = {785, 220, 16};
            for (int32_t i = 0; i < n_prompt; ++i) toks[i] = base[i % base.size()];

            strix_gen_params_t gp{};
            gp.max_tokens  = n_gen;
            gp.temperature = 0.0f;
            strix_metrics_t m{};
            engine.generate(toks.data(), n_prompt, gp, nullptr, nullptr, &m);
            const auto& st = engine.speculator.stats();
            std::printf("[bench] pp%d = %6.1f tok/s (%.1f ms) | tg%d = %6.2f tok/s (%.1f ms) | acc=%.1f%% mean_len=%.2f | lookup=%lld(%lld/%lld) mtp=%lld(%lld/%lld) df=%lld(%lld/%lld) blk40=%lld(%lld/%lld) router=%s\n",
                        n_prompt, m.prefill_tok_per_sec, m.prefill_ms,
                        m.generated_tokens, m.decode_tok_per_sec, m.decode_ms,
                        100.0 * m.mtp_accept_rate, m.mtp_mean_accept_len,
                        static_cast<long long>(st.lookup_rounds), static_cast<long long>(st.lookup_accepted), static_cast<long long>(st.lookup_drafted),
                        static_cast<long long>(st.mtp_rounds), static_cast<long long>(st.mtp_accepted), static_cast<long long>(st.mtp_drafted),
                        static_cast<long long>(st.dflash_rounds), static_cast<long long>(st.dflash_accepted), static_cast<long long>(st.dflash_drafted),
                        static_cast<long long>(st.blk40_rounds), static_cast<long long>(st.blk40_accepted), static_cast<long long>(st.blk40_drafted),
                        engine.speculator.hybrid_router().state_name());
        };
        run_case(715, max_tokens);
        run_case(2608, max_tokens);
        if (!run_needle_bench && !run_prefix_bench) return 0;
    }

    // ── Mode 2B: 3-Needle Long-Context Verification Benchmark ───────────────
    if (run_needle_bench) {
        const std::string needle1 = "cobalt-falcon-7492";
        const std::string needle2 = "amber-glacier-3851";
        const std::string needle3 = "crimson-prism-9164";
        const char* nodes[4] = {"alpha-1", "beta-2", "gamma-3", "delta-4"};
        bool all_needles_ok = true;

        for (int32_t target_ctx : needle_ctxs) {
            const int32_t usable_budget = std::min<int32_t>(target_ctx, engine.runner.config().max_seq_len - 256);
            const std::string q_tail =
                "\nRead the archive log above carefully and output ONLY the exact values of "
                "ARCHIVE_ALPHA_KEY, ARCHIVE_BETA_KEY, and ARCHIVE_GAMMA_KEY in the format:\n"
                "ALPHA=<value>\nBETA=<value>\nGAMMA=<value>";

            // Build varied non-repetitive log lines up to ~usable_budget tokens
            std::vector<std::string> lines;
            lines.reserve(8192);
            const int32_t approx_lines = std::max<int32_t>(64, (usable_budget - 128) / 28);
            const int32_t pos1 = std::max<int32_t>(1, approx_lines * 15 / 100);
            const int32_t pos2 = std::max<int32_t>(pos1 + 1, approx_lines * 50 / 100);
            const int32_t pos3 = std::max<int32_t>(pos2 + 1, approx_lines * 85 / 100);

            std::string body;
            body.reserve(static_cast<size_t>(usable_budget) * 5);
            for (int32_t li = 0; li < approx_lines; ++li) {
                char buf[256];
                if (li == pos1) {
                    std::snprintf(buf, sizeof(buf), "RECORD #%05d [CRITICAL_SECRET]: ARCHIVE_ALPHA_KEY=\"%s\"\n", li, needle1.c_str());
                } else if (li == pos2) {
                    std::snprintf(buf, sizeof(buf), "RECORD #%05d [CRITICAL_SECRET]: ARCHIVE_BETA_KEY=\"%s\"\n", li, needle2.c_str());
                } else if (li == pos3) {
                    std::snprintf(buf, sizeof(buf), "RECORD #%05d [CRITICAL_SECRET]: ARCHIVE_GAMMA_KEY=\"%s\"\n", li, needle3.c_str());
                } else {
                    uint32_t h = static_cast<uint32_t>(li) * 2654435761u;
                    std::snprintf(buf, sizeof(buf),
                                  "Log #%05d [shard=%02u, node=%s]: status=OK csum=%06x lat=%.1fms qd=%u\n",
                                  li, (h >> 8) & 63u, nodes[(h >> 16) & 3u], h & 0xFFFFFFu,
                                  1.5 + static_cast<double>((h >> 4) & 255u) * 0.1, (h >> 20) & 15u);
                }
                body += buf;
            }
            body += q_tail;

            std::vector<strix::ChatMessage> msgs = {{"user", body}};
            std::string formatted = engine.runner.tokenizer().apply_chat_template(msgs, true, false, "");
            auto ids = engine.runner.tokenizer().encode(formatted, true);
            while (static_cast<int32_t>(ids.size()) > engine.runner.config().max_seq_len - 192) {
                // Trim middle excess? Faster: trim body proportionally if slightly over
                break;
            }
            if (static_cast<int32_t>(ids.size()) > engine.runner.config().max_seq_len - 160) {
                // Re-encode with tighter line count
                const double ratio = static_cast<double>(engine.runner.config().max_seq_len - 256) / static_cast<double>(ids.size());
                const int32_t adj_lines = std::max<int32_t>(32, static_cast<int32_t>(approx_lines * ratio));
                const int32_t ap1 = adj_lines * 15 / 100;
                const int32_t ap2 = adj_lines * 50 / 100;
                const int32_t ap3 = adj_lines * 85 / 100;
                body.clear();
                for (int32_t li = 0; li < adj_lines; ++li) {
                    char buf[256];
                    if (li == ap1) std::snprintf(buf, sizeof(buf), "RECORD #%05d [CRITICAL_SECRET]: ARCHIVE_ALPHA_KEY=\"%s\"\n", li, needle1.c_str());
                    else if (li == ap2) std::snprintf(buf, sizeof(buf), "RECORD #%05d [CRITICAL_SECRET]: ARCHIVE_BETA_KEY=\"%s\"\n", li, needle2.c_str());
                    else if (li == ap3) std::snprintf(buf, sizeof(buf), "RECORD #%05d [CRITICAL_SECRET]: ARCHIVE_GAMMA_KEY=\"%s\"\n", li, needle3.c_str());
                    else {
                        uint32_t h = static_cast<uint32_t>(li) * 2654435761u;
                        std::snprintf(buf, sizeof(buf),
                                      "Log #%05d [shard=%02u, node=%s]: status=OK csum=%06x lat=%.1fms qd=%u\n",
                                      li, (h >> 8) & 63u, nodes[(h >> 16) & 3u], h & 0xFFFFFFu,
                                      1.5 + static_cast<double>((h >> 4) & 255u) * 0.1, (h >> 20) & 15u);
                    }
                    body += buf;
                }
                body += q_tail;
                msgs = {{"user", body}};
                formatted = engine.runner.tokenizer().apply_chat_template(msgs, true, false, "");
                ids = engine.runner.tokenizer().encode(formatted, true);
            }

            engine.runner.reset();
            strix_gen_params_t gp{};
            gp.max_tokens  = std::min<int32_t>(max_tokens, 128);
            gp.temperature = 0.0f;
            strix_metrics_t m{};
            std::string reply;
            auto cb = [](int32_t /*id*/, const char* piece, void* ud) -> int {
                static_cast<std::string*>(ud)->append(piece);
                return 0;
            };
            engine.generate(ids.data(), static_cast<int32_t>(ids.size()), gp, cb, &reply, &m);

            const bool hit1 = (reply.find(needle1) != std::string::npos);
            const bool hit2 = (reply.find(needle2) != std::string::npos);
            const bool hit3 = (reply.find(needle3) != std::string::npos);
            const int hits = (hit1 ? 1 : 0) + (hit2 ? 1 : 0) + (hit3 ? 1 : 0);
            if (hits < 3) all_needles_ok = false;

            const double uma_gib = static_cast<double>(
                engine.runner.weights().weight_arena.total_slab_bytes() +
                engine.runner.scratch().state_arena.total_slab_bytes() +
                engine.runner.prefix_cache_allocated_bytes()) / (1024.0 * 1024.0 * 1024.0);
            std::printf("[needle] target=%6d prompt=%6d | KV=%s | UMA=%.2f GiB | pp=%6.1f t/s (%.0f ms) | tg=%5.2f t/s (%d tok, %.0f ms) | needles=%d/3 [A=%d B=%d G=%d]\n",
                        target_ctx, m.prompt_tokens, opts.use_int8_kv ? "INT8" : "FP16", uma_gib,
                        m.prefill_tok_per_sec, m.prefill_ms,
                        m.decode_tok_per_sec, m.generated_tokens, m.decode_ms,
                        hits, hit1 ? 1 : 0, hit2 ? 1 : 0, hit3 ? 1 : 0);
            if (hits < 3) {
                std::printf("         reply: %s\n", reply.c_str());
            }
        }
        if (!run_prefix_bench) return all_needles_ok ? 0 : 1;
    }

    // ── Mode 2C: Multi-Turn Prefix Save / Restore & Turn-Edit Benchmark ─────
    if (run_prefix_bench) {
        engine.enable_prefix_cache = true;
        engine.runner.clear_prefix_cache();
        engine.runner.reset();

        std::string sys_doc;
        for (int i = 0; i < 400; ++i) {
            char buf[160];
            std::snprintf(buf, sizeof(buf), "Section %03d: System policy token stream checksum=%06x.\n", i, i * 7919);
            sys_doc += buf;
        }
        std::vector<strix::ChatMessage> t1 = {
            {"system", sys_doc},
            {"user", "Summarize Section 010 in one sentence."}
        };
        auto ids1 = engine.runner.tokenizer().encode(
            engine.runner.tokenizer().apply_chat_template(t1, true, false, ""), true);

        strix_gen_params_t gp{};
        gp.max_tokens  = 32;
        gp.temperature = 0.0f;
        strix_metrics_t m1{}, m2{}, m3{};
        std::string out1, out2, out3;
        auto app = [](int32_t, const char* p, void* ud) -> int { static_cast<std::string*>(ud)->append(p); return 0; };

        engine.generate(ids1.data(), static_cast<int32_t>(ids1.size()), gp, app, &out1, &m1);
        const int32_t c1 = engine.last_cache_n;

        // Turn 2: edit the last user message (should hit L_prev_msg boundary!)
        std::vector<strix::ChatMessage> t2_edit = {
            {"system", sys_doc},
            {"user", "Instead of Section 010, summarize Section 025 in one sentence."}
        };
        auto ids2 = engine.runner.tokenizer().encode(
            engine.runner.tokenizer().apply_chat_template(t2_edit, true, false, ""), true);
        engine.generate(ids2.data(), static_cast<int32_t>(ids2.size()), gp, app, &out2, &m2);
        const int32_t c2 = engine.last_cache_n;

        // Cross-session eviction + GPU qsa_buf restore test
        std::vector<strix::ChatMessage> side = {{"user", "Say hello in 3 words."}};
        auto ids_side = engine.runner.tokenizer().encode(
            engine.runner.tokenizer().apply_chat_template(side, true, false, ""), true);
        engine.generate(ids_side.data(), static_cast<int32_t>(ids_side.size()), gp, app, &out3, &m3);

        strix_metrics_t m4{};
        std::string out4;
        std::vector<strix::ChatMessage> t2_cont = t2_edit;
        t2_cont.push_back({"assistant", out2});
        t2_cont.push_back({"user", "Now summarize Section 030."});
        auto ids4 = engine.runner.tokenizer().encode(
            engine.runner.tokenizer().apply_chat_template(t2_cont, true, false, ""), true);
        engine.generate(ids4.data(), static_cast<int32_t>(ids4.size()), gp, app, &out4, &m4);
        const int32_t c4 = engine.last_cache_n;

        const double pfx_mib = static_cast<double>(engine.runner.prefix_cache_allocated_bytes()) / (1024.0 * 1024.0);
        std::printf("[prefix-bench] cold=%d (cache=%d, %.1f ms) | turn_edit=%d (cache=%d %.1f%%, %.1f ms) | cross_restore=%d (cache=%d %.1f%%, %.1f ms) | prefix_uma=%.1f MiB\n",
                    m1.prompt_tokens, c1, m1.prefill_ms,
                    m2.prompt_tokens, c2, 100.0 * c2 / std::max(1, m2.prompt_tokens), m2.prefill_ms,
                    m4.prompt_tokens, c4, 100.0 * c4 / std::max(1, m4.prompt_tokens), m4.prefill_ms,
                    pfx_mib);
        return (c2 > 0 && c4 > 0) ? 0 : 1;
    }

    // ── Mode 3: Interactive single prompt ───────────────────────────────────
    if (!prompt_file.empty()) {
        prompt_text = read_file_str(prompt_file);
        if (prompt_text.empty()) {
            std::fprintf(stderr, "[strix-bench] Failed to read --prompt-file: %s\n", prompt_file.c_str());
            return 2;
        }
    }
    if (prompt_text.empty()) {
        prompt_text = "Write a concise Python function to check if a number is prime.";
    }
    std::vector<strix::ChatMessage> msgs = {{"user", prompt_text}};
    const std::string formatted = raw_prompt
        ? prompt_text
        : engine.runner.tokenizer().apply_chat_template(msgs, true, enable_thinking, "");
    const auto ids = engine.runner.tokenizer().encode(formatted, true);

    strix_gen_params_t gp{};
    gp.max_tokens       = max_tokens;
    gp.temperature      = temperature;
    gp.enable_thinking  = enable_thinking ? 1 : 0;
    gp.max_think_tokens = max_think_tokens;
    strix_metrics_t m{};

    auto cb = [](int32_t /*id*/, const char* piece, void* /*ud*/) -> int {
        std::fputs(piece, stdout);
        std::fflush(stdout);
        return 0;
    };
    if (latent_steps > 0) {
        const auto& cfg = engine.runner.config();
        const int32_t d = cfg.d_model;
        auto vec_rms = [](const float* v, int32_t n) -> float {
            double s = 0.0;
            for (int32_t i = 0; i < n; ++i) s += static_cast<double>(v[i]) * static_cast<double>(v[i]);
            return static_cast<float>(std::sqrt(s / std::max(1, n)));
        };
        auto vec_cos = [](const float* a, const float* b, int32_t n) -> double {
            double dot = 0.0, na = 0.0, nb = 0.0;
            for (int32_t i = 0; i < n; ++i) {
                const double x = a[i], y = b[i];
                dot += x * y; na += x * x; nb += y * y;
            }
            return (na > 0.0 && nb > 0.0) ? (dot / (std::sqrt(na) * std::sqrt(nb))) : 0.0;
        };
        auto vec_l2 = [](const float* v, int32_t n) -> double {
            double s = 0.0;
            for (int32_t i = 0; i < n; ++i) s += static_cast<double>(v[i]) * static_cast<double>(v[i]);
            return std::sqrt(s);
        };

        engine.runner.reset();
        engine.speculator.reset_stats();
        const auto tp0 = std::chrono::steady_clock::now();
        std::vector<float> logits(static_cast<size_t>(cfg.vocab_size), 0.0f);
        if (!engine.runner.prefill(ids.data(), static_cast<int32_t>(ids.size()), 0, nullptr, /*compute_logits=*/false)) {
            std::fprintf(stderr, "[strix-bench] prefill failed before latent steps\n");
            return 1;
        }
        const double pp_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tp0).count();
        const float target_rms = vec_rms(static_cast<const float*>(engine.runner.scratch().emb_in.host_ptr), d);

        std::vector<float> h_cur(static_cast<size_t>(d), 0.0f);
        std::vector<float> h_in(static_cast<size_t>(d), 0.0f);
        std::vector<float> h_next(static_cast<size_t>(d), 0.0f);
        if (engine.runner.scratch().final_hidden.host_ptr) {
            std::memcpy(h_cur.data(), engine.runner.scratch().final_hidden.host_ptr, static_cast<size_t>(d) * sizeof(float));
        }

        int32_t pos = static_cast<int32_t>(ids.size());
        double latent_ms_total = 0.0;
        int32_t first_tok = -1;
        for (int32_t s = 0; s < latent_steps; ++s) {
            const float h_rms = vec_rms(h_cur.data(), d);
            const float scale = (latent_rms_match && h_rms > 1e-8f && target_rms > 1e-8f) ? (target_rms / h_rms) : 1.0f;
            for (int32_t j = 0; j < d; ++j) h_in[j] = h_cur[j] * scale;

            const bool want_lm = (s == latent_steps - 1);
            const auto ts0 = std::chrono::steady_clock::now();
            first_tok = engine.runner.forward_single_latent(
                h_in.data(), pos++, want_lm ? logits.data() : nullptr, want_lm, h_next.data());
            const double dt_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ts0).count();
            latent_ms_total += dt_ms;

            const double csim = vec_cos(h_cur.data(), h_next.data(), d);
            const double l2n  = vec_l2(h_next.data(), d);
            std::printf("[latent] step=%d/%d | %.2f ms (%.1f thoughts/s) | cos=%.5f | l2=%.3f | rms_scale=%.4f | lm_head=%s\n",
                        s + 1, latent_steps, dt_ms, 1000.0 / std::max(dt_ms, 1e-3),
                        csim, l2n, scale, want_lm ? "ON" : "OFF");
            h_cur.swap(h_next);
        }

        if (first_tok < 0) {
            first_tok = strix::avx512::sample_greedy(logits.data(), cfg.vocab_size);
        }
        const auto td0 = std::chrono::steady_clock::now();
        int32_t generated = 0;
        int32_t cur_tok = first_tok;
        const int32_t eos = cfg.eos_token_id;
        while (generated < max_tokens && pos < cfg.max_seq_len - 4) {
            if (cur_tok == eos || engine.runner.tokenizer().is_stop_token(cur_tok)) break;
            std::string piece = engine.runner.tokenizer().decode_token(cur_tok, true);
            std::fputs(piece.c_str(), stdout);
            std::fflush(stdout);
            ++generated;
            if (generated >= max_tokens) break;
            cur_tok = engine.runner.forward_single(cur_tok, pos++, nullptr, true);
            if (cur_tok < 0) break;
        }
        const double tg_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td0).count();
        std::printf("\n\n[latent-stats] prompt=%zu (%.1f tok/s) | latent=%d (%.2f ms, %.1f thoughts/s) | gen=%d (%.2f tok/s)\n",
                    ids.size(), 1000.0 * ids.size() / std::max(pp_ms, 1e-3),
                    latent_steps, latent_ms_total, 1000.0 * latent_steps / std::max(latent_ms_total, 1e-3),
                    generated, 1000.0 * std::max(1, generated) / std::max(tg_ms, 1e-3));
        return 0;
    }

    engine.generate(ids.data(), static_cast<int32_t>(ids.size()), gp, cb, nullptr, &m);
    const auto& st = engine.speculator.stats();
    std::printf("\n\n[stats] prompt=%d (%.1f tok/s) | gen=%d (%.2f tok/s) | acc=%.1f%% mean_len=%.2f | lookup=%lld(%lld/%lld) mtp=%lld(%lld/%lld) df=%lld(%lld/%lld) blk40=%lld(%lld/%lld) router=%s | draft=%.2fms verify=%.2fms commit=%.2fms\n",
                m.prompt_tokens, m.prefill_tok_per_sec,
                m.generated_tokens, m.decode_tok_per_sec,
                100.0 * m.mtp_accept_rate, m.mtp_mean_accept_len,
                static_cast<long long>(st.lookup_rounds), static_cast<long long>(st.lookup_accepted), static_cast<long long>(st.lookup_drafted),
                static_cast<long long>(st.mtp_rounds), static_cast<long long>(st.mtp_accepted), static_cast<long long>(st.mtp_drafted),
                static_cast<long long>(st.dflash_rounds), static_cast<long long>(st.dflash_accepted), static_cast<long long>(st.dflash_drafted),
                static_cast<long long>(st.blk40_rounds), static_cast<long long>(st.blk40_accepted), static_cast<long long>(st.blk40_drafted),
                engine.speculator.hybrid_router().state_name(),
                st.rounds > 0 ? st.draft_ms / st.rounds : 0.0,
                st.rounds > 0 ? st.verify_ms / st.rounds : 0.0,
                st.rounds > 0 ? st.commit_ms / st.rounds : 0.0);
    return 0;
#endif
}
