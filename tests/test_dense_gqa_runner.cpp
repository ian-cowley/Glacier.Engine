#include "strix/dense_gqa_model.h"
#include "strix/suffix_decoder.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {

// Minimal GGUF v3 in-memory writer for deterministic synthetic model tests
struct SynthGgufWriter {
    struct KvEntry {
        std::string key;
        uint32_t    vtype = 0;
        std::vector<uint8_t> payload;
    };
    struct TensorEntry {
        std::string          name;
        std::vector<uint64_t> ne;
        uint32_t             ggml_type = 0; // F32
        std::vector<uint8_t> data;
    };

    std::vector<KvEntry>     kvs;
    std::vector<TensorEntry> tensors;

    static void put_u32(std::vector<uint8_t>& b, uint32_t v) {
        const size_t o = b.size(); b.resize(o + 4); std::memcpy(b.data() + o, &v, 4);
    }
    static void put_u64(std::vector<uint8_t>& b, uint64_t v) {
        const size_t o = b.size(); b.resize(o + 8); std::memcpy(b.data() + o, &v, 8);
    }
    static void put_f32(std::vector<uint8_t>& b, float v) {
        const size_t o = b.size(); b.resize(o + 4); std::memcpy(b.data() + o, &v, 4);
    }
    static void put_str(std::vector<uint8_t>& b, const std::string& s) {
        put_u64(b, s.size());
        b.insert(b.end(), s.begin(), s.end());
    }

    void add_str(const std::string& k, const std::string& v) {
        KvEntry e{k, 8u, {}};
        put_str(e.payload, v);
        kvs.push_back(std::move(e));
    }
    void add_u32(const std::string& k, uint32_t v) {
        KvEntry e{k, 4u, {}};
        put_u32(e.payload, v);
        kvs.push_back(std::move(e));
    }
    void add_f32(const std::string& k, float v) {
        KvEntry e{k, 6u, {}};
        put_f32(e.payload, v);
        kvs.push_back(std::move(e));
    }
    void add_bool_arr(const std::string& k, const std::vector<bool>& arr) {
        KvEntry e{k, 9u, {}};
        put_u32(e.payload, 7u); // GGUF_TYPE_BOOL
        put_u64(e.payload, arr.size());
        for (bool v : arr) e.payload.push_back(v ? 1u : 0u);
        kvs.push_back(std::move(e));
    }
    void add_str_arr(const std::string& k, const std::vector<std::string>& arr) {
        KvEntry e{k, 9u, {}};
        put_u32(e.payload, 8u); // GGUF_TYPE_STRING
        put_u64(e.payload, arr.size());
        for (const auto& s : arr) put_str(e.payload, s);
        kvs.push_back(std::move(e));
    }

    void add_f32_tensor(const std::string& name, const std::vector<uint64_t>& ne, const std::vector<float>& vals) {
        TensorEntry t{};
        t.name = name;
        t.ne = ne;
        t.ggml_type = 0u; // F32
        t.data.resize(vals.size() * sizeof(float));
        std::memcpy(t.data.data(), vals.data(), t.data.size());
        tensors.push_back(std::move(t));
    }

    std::vector<uint8_t> build() const {
        std::vector<uint8_t> out;
        // Header: magic "GGUF", version 3, tensor_count, kv_count
        out.insert(out.end(), {'G', 'G', 'U', 'F'});
        put_u32(out, 3u);
        put_u64(out, tensors.size());
        put_u64(out, kvs.size());
        for (const auto& kv : kvs) {
            put_str(out, kv.key);
            put_u32(out, kv.vtype);
            out.insert(out.end(), kv.payload.begin(), kv.payload.end());
        }
        uint64_t cur_off = 0;
        for (const auto& t : tensors) {
            put_str(out, t.name);
            put_u32(out, static_cast<uint32_t>(t.ne.size()));
            for (uint64_t d : t.ne) put_u64(out, d);
            put_u32(out, t.ggml_type);
            put_u64(out, cur_off);
            cur_off += (t.data.size() + 31ULL) & ~31ULL;
        }
        while ((out.size() & 31ULL) != 0ULL) out.push_back(0u);
        for (const auto& t : tensors) {
            out.insert(out.end(), t.data.begin(), t.data.end());
            while ((out.size() & 31ULL) != 0ULL) out.push_back(0u);
        }
        return out;
    }
};

std::vector<float> det_vec(size_t n, uint32_t seed, float scale = 0.08f, float offset = 0.0f) {
    std::vector<float> v(n);
    uint64_t st = 0x9E3779B97F4A7C15ULL ^ (static_cast<uint64_t>(seed) * 0xBF58476D1CE4E5B9ULL);
    for (size_t i = 0; i < n; ++i) {
        st ^= st >> 12;
        st ^= st << 25;
        st ^= st >> 27;
        const uint32_t r = static_cast<uint32_t>((st * 0x2545F4914F6CDD1DULL) >> 40);
        const float u = (static_cast<float>(r) / 16777215.0f) * 2.0f - 1.0f;
        v[i] = offset + scale * u;
    }
    return v;
}

std::vector<uint8_t> make_synthetic_dense_gqa_gguf(const std::string& arch) {
    SynthGgufWriter w;
    const uint32_t n_layers = 4;
    const uint32_t d_model  = 64;
    const uint32_t ffn_dim  = 128;
    const uint32_t n_heads  = 4;
    const uint32_t n_kv     = 2;
    const uint32_t hd       = 32; // note: q_dim = 128 != d_model=64 to test decoupled head_dim!
    const uint32_t q_dim    = n_heads * hd;
    const uint32_t kv_dim   = n_kv * hd;
    const uint32_t vocab    = 48;

    auto k = [&](const char* s) { return arch + "." + s; };
    w.add_str("general.architecture", arch);
    w.add_str("general.name", "synth-" + arch);
    w.add_u32(k("block_count"), n_layers);
    w.add_u32(k("embedding_length"), d_model);
    w.add_u32(k("feed_forward_length"), ffn_dim);
    w.add_u32(k("context_length"), 256);
    w.add_u32(k("attention.head_count"), n_heads);
    w.add_u32(k("attention.head_count_kv"), n_kv);
    w.add_u32(k("attention.key_length"), hd);
    w.add_u32(k("attention.value_length"), hd);
    w.add_u32(k("rope.dimension_count"), hd);
    w.add_f32(k("attention.layer_norm_rms_epsilon"), 1e-5f);
    w.add_f32(k("rope.freq_base"), arch == "mistral3" ? 1e6f : 10000.0f);

    if (arch == "olmo2") {
        w.add_u32(k("attention.sliding_window"), 4);
        w.add_bool_arr(k("attention.sliding_window_pattern"), {true, true, true, false});
        w.add_str(k("rope.scaling.type"), "yarn");
        w.add_f32(k("rope.scaling.factor"), 8.0f);
        w.add_u32(k("rope.scaling.original_context_length"), 32);
        w.add_f32(k("rope.scaling.attn_factor"), 1.207944f);
    } else if (arch == "mistral3") {
        w.add_str(k("rope.scaling.type"), "yarn");
        w.add_f32(k("rope.scaling.factor"), 48.0f);
        w.add_u32(k("rope.scaling.original_context_length"), 4); // small floor_scale so pos >= 4 exercises temp scaling!
        w.add_f32(k("rope.scaling.yarn_log_multiplier"), 1.0f);
        w.add_f32(k("attention.temperature_scale"), 0.15f);
    } else if (arch == "muse-glimmer") {
        w.add_u32(k("attention.sliding_window"), 4);
        w.add_bool_arr(k("attention.sliding_window_pattern"), {true, true, true, false});
        w.add_f32(k("rope.freq_base_swa"), 500000.0f);
        w.add_f32(k("logit_scale"), 0.25f);
        w.add_f32(k("final_logit_softcapping"), 12.0f);
    }

    std::vector<std::string> toks(vocab);
    for (uint32_t i = 0; i < vocab; ++i) toks[i] = "t" + std::to_string(i);
    w.add_str_arr("tokenizer.ggml.tokens", toks);
    w.add_u32("tokenizer.ggml.bos_token_id", 0u);
    w.add_u32("tokenizer.ggml.eos_token_id", vocab - 1u);

    uint32_t seed = 100u + static_cast<uint32_t>(arch[0]) * 17u;
    w.add_f32_tensor("token_embd.weight", {d_model, vocab}, det_vec(size_t(d_model) * vocab, ++seed, 0.25f));
    w.add_f32_tensor("output_norm.weight", {d_model}, det_vec(d_model, ++seed, 0.05f, 1.0f));
    w.add_f32_tensor("output.weight", {d_model, vocab}, det_vec(size_t(d_model) * vocab, ++seed, 0.18f));

    for (uint32_t il = 0; il < n_layers; ++il) {
        const std::string p = "blk." + std::to_string(il) + ".";
        if (arch != "olmo2") {
            w.add_f32_tensor(p + "attn_norm.weight", {d_model}, det_vec(d_model, ++seed, 0.05f, 1.0f));
            w.add_f32_tensor(p + "ffn_norm.weight", {d_model}, det_vec(d_model, ++seed, 0.05f, 1.0f));
        }
        if (arch == "olmo2" || arch == "muse-glimmer") {
            w.add_f32_tensor(p + "post_attention_norm.weight", {d_model}, det_vec(d_model, ++seed, 0.05f, 1.0f));
            w.add_f32_tensor(p + "post_ffw_norm.weight", {d_model}, det_vec(d_model, ++seed, 0.05f, 1.0f));
        }
        if (arch == "qwen3" || arch == "muse-glimmer") {
            w.add_f32_tensor(p + "attn_q_norm.weight", {hd}, det_vec(hd, ++seed, 0.05f, 1.0f));
            w.add_f32_tensor(p + "attn_k_norm.weight", {hd}, det_vec(hd, ++seed, 0.05f, 1.0f));
        } else if (arch == "olmo2") {
            w.add_f32_tensor(p + "attn_q_norm.weight", {q_dim}, det_vec(q_dim, ++seed, 0.05f, 1.0f));
            w.add_f32_tensor(p + "attn_k_norm.weight", {kv_dim}, det_vec(kv_dim, ++seed, 0.05f, 1.0f));
        }
        if (arch == "qwen2") {
            w.add_f32_tensor(p + "attn_q.bias", {q_dim}, det_vec(q_dim, ++seed, 0.12f));
            w.add_f32_tensor(p + "attn_k.bias", {kv_dim}, det_vec(kv_dim, ++seed, 0.12f));
            w.add_f32_tensor(p + "attn_v.bias", {kv_dim}, det_vec(kv_dim, ++seed, 0.12f));
        }
        if (arch == "muse-glimmer") {
            w.add_f32_tensor(p + "attn_gate.weight", {d_model, q_dim}, det_vec(size_t(d_model) * q_dim, ++seed, 0.10f));
        }
        w.add_f32_tensor(p + "attn_q.weight", {d_model, q_dim}, det_vec(size_t(d_model) * q_dim, ++seed, 0.10f));
        w.add_f32_tensor(p + "attn_k.weight", {d_model, kv_dim}, det_vec(size_t(d_model) * kv_dim, ++seed, 0.10f));
        w.add_f32_tensor(p + "attn_v.weight", {d_model, kv_dim}, det_vec(size_t(d_model) * kv_dim, ++seed, 0.10f));
        w.add_f32_tensor(p + "attn_output.weight", {q_dim, d_model}, det_vec(size_t(q_dim) * d_model, ++seed, 0.10f));
        w.add_f32_tensor(p + "ffn_gate.weight", {d_model, ffn_dim}, det_vec(size_t(d_model) * ffn_dim, ++seed, 0.10f));
        w.add_f32_tensor(p + "ffn_up.weight", {d_model, ffn_dim}, det_vec(size_t(d_model) * ffn_dim, ++seed, 0.10f));
        w.add_f32_tensor(p + "ffn_down.weight", {ffn_dim, d_model}, det_vec(size_t(ffn_dim) * d_model, ++seed, 0.10f));
    }
    return w.build();
}

struct VecCmp {
    double cos_sim = 0.0;
    double max_abs = 0.0;
    bool   finite  = true;
};

VecCmp compare_vecs(const std::vector<float>& a, const std::vector<float>& b) {
    VecCmp r{};
    if (a.size() != b.size() || a.empty()) { r.finite = false; return r; }
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        if (!std::isfinite(a[i]) || !std::isfinite(b[i])) { r.finite = false; return r; }
        dot += static_cast<double>(a[i]) * static_cast<double>(b[i]);
        na  += static_cast<double>(a[i]) * static_cast<double>(a[i]);
        nb  += static_cast<double>(b[i]) * static_cast<double>(b[i]);
        r.max_abs = std::max(r.max_abs, std::fabs(static_cast<double>(a[i]) - static_cast<double>(b[i])));
    }
    r.cos_sim = (na > 0.0 && nb > 0.0) ? (dot / std::sqrt(na * nb)) : 0.0;
    return r;
}

int argmax_vec(const std::vector<float>& v) {
    return static_cast<int>(std::distance(v.begin(), std::max_element(v.begin(), v.end())));
}

bool test_yarn_and_temp_math() {
    // 1. OLMo2 legacy attn_factor=1.207944 must be returned directly as final mscale
    const float olmo_ms = strix::dense_gqa_compute_yarn_mscale(
        strix::DenseGqaArch::Olmo2, strix::DenseGqaRopeScaling::Yarn, 1.0f / 8.0f, 1.0f, 1.207944f, 0.0f);
    if (std::fabs(olmo_ms - 1.207944f) > 1e-6f) {
        std::fprintf(stderr, "[FAIL] OLMo2 mscale=%.6f expected 1.207944\n", olmo_ms);
        return false;
    }
    // 2. Mistral3 yarn_log_mul=1.0 cancels default mscale -> 1.0
    const float mis_ms = strix::dense_gqa_compute_yarn_mscale(
        strix::DenseGqaArch::Mistral3, strix::DenseGqaRopeScaling::Yarn, 1.0f / 48.0f, 1.0f, 1.0f, 1.0f);
    if (std::fabs(mis_ms - 1.0f) > 1e-6f) {
        std::fprintf(stderr, "[FAIL] Mistral3 mscale=%.6f expected 1.0\n", mis_ms);
        return false;
    }
    // 3. Mistral3 Q temp scale at pos=0, 8191, 8192, 16384
    const float t0 = strix::dense_gqa_attn_temp_scale(0, 0.1f, 8192);
    const float t1 = strix::dense_gqa_attn_temp_scale(8191, 0.1f, 8192);
    const float t2 = strix::dense_gqa_attn_temp_scale(8192, 0.1f, 8192);
    const float expected_t2 = std::log(2.0f) * 0.1f + 1.0f;
    if (std::fabs(t0 - 1.0f) > 1e-6f || std::fabs(t1 - 1.0f) > 1e-6f || std::fabs(t2 - expected_t2) > 1e-6f) {
        std::fprintf(stderr, "[FAIL] Mistral3 temp scale mismatch: %.6f %.6f %.6f\n", t0, t1, t2);
        return false;
    }
    // 4. Standard YaRN inv_freq monotonic & bounded between ext/interp
    std::vector<float> inv_f(64);
    strix::dense_gqa_compute_yarn_inv_freq(128, 10000.0f, 1.0f / 8.0f, 8192, 1.0f, 32.0f, 1.0f, true, nullptr, inv_f.data());
    if (std::fabs(inv_f[0] - 1.0f) > 1e-5f || !(inv_f[63] > 0.0f && inv_f[63] < inv_f[0])) {
        std::fprintf(stderr, "[FAIL] YaRN inv_freq sanity failed: inv_f[0]=%.6f inv_f[63]=%.9f\n", inv_f[0], inv_f[63]);
        return false;
    }
    std::printf("[PASS] YaRN inv_freq / mscale / Mistral3 temp_scale exact math\n");
    return true;
}

bool test_architecture(const std::string& arch) {
    const auto gguf = make_synthetic_dense_gqa_gguf(arch);

    strix::DenseGqaLoadOptions cpu_opts{};
    cpu_opts.max_seq_len = 64;
    cpu_opts.max_batch   = 16;
    cpu_opts.force_cpu   = true;

    strix::DenseGqaRunner cpu_runner;
    std::string err;
    if (!cpu_runner.init_from_buffer(cpu_opts, gguf.data(), gguf.size(), &err)) {
        std::fprintf(stderr, "[FAIL] CPU init(%s): %s\n", arch.c_str(), err.c_str());
        return false;
    }
    const int32_t vocab = cpu_runner.config().vocab_size;

    // Verify Muse-Glimmer Global NoPE invariant
    if (arch == "muse-glimmer") {
        const auto& cfg = cpu_runner.config();
        if (!cfg.has_rope_layer[0] || !cfg.has_rope_layer[1] || !cfg.has_rope_layer[2] || cfg.has_rope_layer[3]) {
            std::fprintf(stderr, "[FAIL] muse-glimmer has_rope_layer mismatch\n");
            return false;
        }
        if (std::fabs(cfg.post_norm_eps - 1e-8f) > 1e-12f || !cfg.embd_rms_norm || !cfg.has_attn_gate) {
            std::fprintf(stderr, "[FAIL] muse-glimmer config flags mismatch\n");
            return false;
        }
    }

    // 1. CPU prefill (9 tokens -> wraps sliding_window=4 twice!) vs token-by-token decode equivalence
    const std::vector<int32_t> seq = {1, 5, 11, 2, 17, 23, 9, 31, 4};
    std::vector<float> cpu_prefill_lg(static_cast<size_t>(vocab));
    std::vector<float> cpu_step_lg(static_cast<size_t>(vocab));
    if (!cpu_runner.prefill(seq.data(), static_cast<int32_t>(seq.size()), 0, cpu_prefill_lg.data(), true)) {
        std::fprintf(stderr, "[FAIL] CPU prefill(%s)\n", arch.c_str());
        return false;
    }
    // Decode 2 extra tokens after prefill (positions 9 and 10)
    const int32_t t9  = 13;
    const int32_t t10 = 7;
    std::vector<float> cpu_dec_lg(static_cast<size_t>(vocab));
    if (cpu_runner.forward_single(t9, 9, nullptr, false) < 0 ||
        cpu_runner.forward_single(t10, 10, cpu_dec_lg.data(), true) < 0) {
        std::fprintf(stderr, "[FAIL] CPU decode(%s)\n", arch.c_str());
        return false;
    }

    // Sequential token-by-token from scratch must match prefill+decode!
    cpu_runner.reset();
    for (int32_t i = 0; i < static_cast<int32_t>(seq.size()); ++i) {
        if (cpu_runner.forward_single(seq[static_cast<size_t>(i)], i, (i + 1 == static_cast<int32_t>(seq.size())) ? cpu_step_lg.data() : nullptr, i + 1 == static_cast<int32_t>(seq.size())) < 0) {
            return false;
        }
    }
    const auto cmp_pre_seq = compare_vecs(cpu_prefill_lg, cpu_step_lg);
    if (!cmp_pre_seq.finite || cmp_pre_seq.cos_sim < 0.999999 || cmp_pre_seq.max_abs > 1e-4) {
        std::fprintf(stderr, "[FAIL] CPU prefill vs step(%s): cos=%.8f max_abs=%.6f\n",
                     arch.c_str(), cmp_pre_seq.cos_sim, cmp_pre_seq.max_abs);
        return false;
    }

    // 2. Branching DraftTree verify + commit parity on CPU
    // Tree rooted at pos=9: node 0 = t9, node 1 = t10 (child of 0), node 2 = 29 (alt child of 0)
    strix::DraftTree tree{};
    tree.num_nodes = 3;
    tree.token_ids[0] = t9;  tree.parent_idx[0] = -1;
    tree.token_ids[1] = t10; tree.parent_idx[1] = 0;
    tree.token_ids[2] = 29;  tree.parent_idx[2] = 0;
    if (!tree.rebuild_masks() || !cpu_runner.forward_verify_tree(tree, 9, true)) {
        std::fprintf(stderr, "[FAIL] CPU forward_verify_tree(%s)\n", arch.c_str());
        return false;
    }
    std::vector<float> cpu_tree_node1(
        cpu_runner.last_verify_logits().begin() + vocab,
        cpu_runner.last_verify_logits().begin() + 2 * vocab);
    const auto cmp_tree = compare_vecs(cpu_dec_lg, cpu_tree_node1);
    if (!cmp_tree.finite || cmp_tree.cos_sim < 0.999999 || cmp_tree.max_abs > 1e-4) {
        std::fprintf(stderr, "[FAIL] CPU tree verify(%s): cos=%.8f max_abs=%.6f\n",
                     arch.c_str(), cmp_tree.cos_sim, cmp_tree.max_abs);
        return false;
    }
    const int32_t accept[2] = {0, 1};
    if (!cpu_runner.commit_verify_path(accept, 2, 9)) return false;
    std::vector<float> cpu_after_commit(static_cast<size_t>(vocab));
    if (cpu_runner.forward_single(19, 11, cpu_after_commit.data(), true) < 0) return false;

    // 3. GPU (Vulkan / Metal) parity against CPU FP32 reference
    strix::DenseGqaLoadOptions gpu_opts{};
    gpu_opts.max_seq_len = 64;
    gpu_opts.max_batch   = 16;
    gpu_opts.force_cpu   = false;
    gpu_opts.use_fp16_kv = true;

    strix::DenseGqaRunner gpu_runner;
    if (!gpu_runner.init_from_buffer(gpu_opts, gguf.data(), gguf.size(), &err)) {
        std::fprintf(stderr, "[FAIL] GPU init(%s): %s\n", arch.c_str(), err.c_str());
        return false;
    }
    if (gpu_runner.has_vulkan() || gpu_runner.has_metal()) {
        std::vector<float> gpu_prefill_lg(static_cast<size_t>(vocab));
        if (!gpu_runner.prefill(seq.data(), static_cast<int32_t>(seq.size()), 0, gpu_prefill_lg.data(), true)) {
            std::fprintf(stderr, "[FAIL] GPU prefill(%s)\n", arch.c_str());
            return false;
        }
        const auto cmp_pre = compare_vecs(cpu_prefill_lg, gpu_prefill_lg);
        if (!cmp_pre.finite || cmp_pre.cos_sim < 0.99995 || cmp_pre.max_abs > 5e-3 ||
            argmax_vec(cpu_prefill_lg) != argmax_vec(gpu_prefill_lg)) {
            std::fprintf(stderr, "[FAIL] %s prefill GPU(%s) vs CPU: cos=%.8f max_abs=%.6f argmax=%d vs %d\n",
                         arch.c_str(), gpu_runner.execution_backend(), cmp_pre.cos_sim, cmp_pre.max_abs,
                         argmax_vec(gpu_prefill_lg), argmax_vec(cpu_prefill_lg));
            return false;
        }

        // Verify branching DraftTree + commit + subsequent step on GPU!
        if (!gpu_runner.forward_verify_tree(tree, 9, true)) {
            std::fprintf(stderr, "[FAIL] GPU forward_verify_tree(%s)\n", arch.c_str());
            return false;
        }
        std::vector<float> gpu_tree_node1(
            gpu_runner.last_verify_logits().begin() + vocab,
            gpu_runner.last_verify_logits().begin() + 2 * vocab);
        const auto cmp_gt = compare_vecs(cpu_dec_lg, gpu_tree_node1);
        if (!cmp_gt.finite || cmp_gt.cos_sim < 0.99995 || cmp_gt.max_abs > 5e-3 ||
            argmax_vec(cpu_dec_lg) != argmax_vec(gpu_tree_node1)) {
            std::fprintf(stderr, "[FAIL] %s tree verify GPU(%s) vs CPU: cos=%.8f max_abs=%.6f\n",
                         arch.c_str(), gpu_runner.execution_backend(), cmp_gt.cos_sim, cmp_gt.max_abs);
            return false;
        }
        if (!gpu_runner.commit_verify_path(accept, 2, 9)) return false;
        std::vector<float> gpu_after_commit(static_cast<size_t>(vocab));
        if (gpu_runner.forward_single(19, 11, gpu_after_commit.data(), true) < 0) return false;
        const auto cmp_ac = compare_vecs(cpu_after_commit, gpu_after_commit);
        if (!cmp_ac.finite || cmp_ac.cos_sim < 0.99995 || cmp_ac.max_abs > 5e-3 ||
            argmax_vec(cpu_after_commit) != argmax_vec(gpu_after_commit)) {
            std::fprintf(stderr, "[FAIL] %s post-commit GPU(%s) vs CPU: cos=%.8f max_abs=%.6f\n",
                         arch.c_str(), gpu_runner.execution_backend(), cmp_ac.cos_sim, cmp_ac.max_abs);
            return false;
        }

        // Prefix cache hit parity test
        strix_gen_params_t gp{};
        gp.max_tokens  = 4;
        gp.temperature = 0.0f;
        gp.seed        = 42;
        std::vector<int32_t> out_a, out_b;
        auto rec_cb = [](int32_t tid, const char*, void* ud) -> int {
            static_cast<std::vector<int32_t>*>(ud)->push_back(tid);
            return 0;
        };
        gpu_runner.clear_prefix_cache();
        gpu_runner.generate(seq.data(), static_cast<int32_t>(seq.size()), gp, rec_cb, &out_a);
        // Second call with extended prompt sharing exact prefix must hit cache and match fresh run!
        std::vector<int32_t> seq2 = seq;
        seq2.push_back(12);
        std::vector<int32_t> out_cached, out_fresh;
        gpu_runner.generate(seq2.data(), static_cast<int32_t>(seq2.size()), gp, rec_cb, &out_cached);
        gpu_runner.clear_prefix_cache();
        gpu_runner.reset();
        gpu_runner.generate(seq2.data(), static_cast<int32_t>(seq2.size()), gp, rec_cb, &out_fresh);
        if (out_cached != out_fresh) {
            std::fprintf(stderr, "[FAIL] %s prefix cache mismatch\n", arch.c_str());
            return false;
        }

        std::printf("[PASS] arch=%-12s backend=%-6s prefill_cos=%.7f tree_cos=%.7f commit_cos=%.7f max_abs=%.5f\n",
                    arch.c_str(), gpu_runner.execution_backend(),
                    cmp_pre.cos_sim, cmp_gt.cos_sim, cmp_ac.cos_sim, cmp_ac.max_abs);
    } else {
        std::printf("[PASS] arch=%-12s backend=CPU-only (no GPU ICD available)\n", arch.c_str());
    }

    // 4. Test INT8 KV on Vulkan for SWA+Global architecture (muse-glimmer)
    if (arch == "muse-glimmer" && gpu_runner.has_vulkan()) {
        strix::DenseGqaLoadOptions i8_opts = gpu_opts;
        i8_opts.use_fp16_kv = false;
        i8_opts.use_int8_kv = true;
        strix::DenseGqaRunner i8_runner;
        if (!i8_runner.init_from_buffer(i8_opts, gguf.data(), gguf.size(), &err)) {
            std::fprintf(stderr, "[FAIL] INT8 KV init: %s\n", err.c_str());
            return false;
        }
        std::vector<float> i8_lg(static_cast<size_t>(vocab));
        if (!i8_runner.prefill(seq.data(), static_cast<int32_t>(seq.size()), 0, i8_lg.data(), true)) return false;
        if (!i8_runner.forward_verify_tree(tree, 9, true)) return false;
        if (!i8_runner.commit_verify_path(accept, 2, 9)) return false;
        std::vector<float> i8_ac(static_cast<size_t>(vocab));
        if (i8_runner.forward_single(19, 11, i8_ac.data(), true) < 0) return false;
        const auto cmp_i8 = compare_vecs(cpu_after_commit, i8_ac);
        if (!cmp_i8.finite || cmp_i8.cos_sim < 0.998) {
            std::fprintf(stderr, "[FAIL] INT8 KV parity: cos=%.7f max_abs=%.5f\n", cmp_i8.cos_sim, cmp_i8.max_abs);
            return false;
        }
        std::printf("[PASS] arch=muse-glimmer KV=INT8   commit_cos=%.7f max_abs=%.5f\n", cmp_i8.cos_sim, cmp_i8.max_abs);
    }

    return true;
}

} // namespace

int main() {
    if (!test_yarn_and_temp_math()) return 1;

    const std::vector<std::string> archs = {
        "llama", "qwen2", "qwen3", "olmo2", "mistral3", "muse-glimmer"
    };
    for (const auto& a : archs) {
        if (!test_architecture(a)) return 1;
    }

    std::printf("[ALL PASS] test_dense_gqa_runner (6/6 architectures + YaRN/TempScale + SWA wrap + DraftTree + INT8 KV + PrefixCache)\n");
    return 0;
}
