#include "dory2_runner.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

namespace {

// ============================================================================
// Minimal In-Memory GGUF v3 Writer for Synthetic Dory 2.0 Parity Tests
// ============================================================================
class MiniGgufBuilder {
public:
    enum KvType : uint32_t {
        KV_UINT32 = 4,
        KV_INT32  = 5,
        KV_FLOAT32 = 6,
        KV_BOOL   = 7,
        KV_STRING = 8,
        KV_ARRAY  = 9,
    };

    void add_u32(const std::string& k, uint32_t v) {
        KvEntry e; e.key = k; e.type = KV_UINT32;
        append_pod(e.val, v);
        kvs_.push_back(std::move(e));
    }
    void add_i32(const std::string& k, int32_t v) {
        KvEntry e; e.key = k; e.type = KV_INT32;
        append_pod(e.val, v);
        kvs_.push_back(std::move(e));
    }
    void add_f32(const std::string& k, float v) {
        KvEntry e; e.key = k; e.type = KV_FLOAT32;
        append_pod(e.val, v);
        kvs_.push_back(std::move(e));
    }
    void add_bool(const std::string& k, bool v) {
        KvEntry e; e.key = k; e.type = KV_BOOL;
        uint8_t b = v ? 1u : 0u;
        e.val.push_back(b);
        kvs_.push_back(std::move(e));
    }
    void add_str(const std::string& k, const std::string& v) {
        KvEntry e; e.key = k; e.type = KV_STRING;
        append_str(e.val, v);
        kvs_.push_back(std::move(e));
    }
    void add_str_arr(const std::string& k, const std::vector<std::string>& arr) {
        KvEntry e; e.key = k; e.type = KV_ARRAY;
        append_pod(e.val, static_cast<uint32_t>(KV_STRING));
        append_pod(e.val, static_cast<uint64_t>(arr.size()));
        for (const auto& s : arr) append_str(e.val, s);
        kvs_.push_back(std::move(e));
    }
    void add_i32_arr(const std::string& k, const std::vector<int32_t>& arr) {
        KvEntry e; e.key = k; e.type = KV_ARRAY;
        append_pod(e.val, static_cast<uint32_t>(KV_INT32));
        append_pod(e.val, static_cast<uint64_t>(arr.size()));
        for (int32_t v : arr) append_pod(e.val, v);
        kvs_.push_back(std::move(e));
    }

    void add_tensor_f32(const std::string& name, const std::vector<uint64_t>& dims, const std::vector<float>& data) {
        TensorEntry t;
        t.name = name;
        t.dims = dims;
        t.type = static_cast<uint32_t>(strix::GgmlType::F32);
        t.bytes.resize(data.size() * sizeof(float));
        std::memcpy(t.bytes.data(), data.data(), t.bytes.size());
        tensors_.push_back(std::move(t));
    }

    std::vector<uint8_t> finalize() const {
        std::vector<uint8_t> out;
        // Magic "GGUF", version 3
        out.insert(out.end(), {'G', 'G', 'U', 'F'});
        append_pod(out, static_cast<uint32_t>(3));
        append_pod(out, static_cast<uint64_t>(tensors_.size()));
        append_pod(out, static_cast<uint64_t>(kvs_.size()));

        for (const auto& kv : kvs_) {
            append_str(out, kv.key);
            append_pod(out, kv.type);
            out.insert(out.end(), kv.val.begin(), kv.val.end());
        }

        // Compute aligned tensor offsets
        std::vector<uint64_t> offsets(tensors_.size(), 0);
        uint64_t cur_off = 0;
        for (size_t i = 0; i < tensors_.size(); ++i) {
            cur_off = (cur_off + 31u) & ~uint64_t(31u);
            offsets[i] = cur_off;
            cur_off += tensors_[i].bytes.size();
        }

        for (size_t i = 0; i < tensors_.size(); ++i) {
            const auto& t = tensors_[i];
            append_str(out, t.name);
            append_pod(out, static_cast<uint32_t>(t.dims.size()));
            for (uint64_t d : t.dims) append_pod(out, d);
            append_pod(out, t.type);
            append_pod(out, offsets[i]);
        }

        // Pad header to 32-byte alignment
        while ((out.size() & 31u) != 0u) out.push_back(0);
        const size_t data_base = out.size();
        out.resize(data_base + static_cast<size_t>(cur_off), 0);
        for (size_t i = 0; i < tensors_.size(); ++i) {
            std::memcpy(out.data() + data_base + static_cast<size_t>(offsets[i]),
                        tensors_[i].bytes.data(),
                        tensors_[i].bytes.size());
        }
        return out;
    }

private:
    struct KvEntry {
        std::string          key;
        uint32_t             type = 0;
        std::vector<uint8_t> val;
    };
    struct TensorEntry {
        std::string           name;
        std::vector<uint64_t> dims;
        uint32_t              type = 0;
        std::vector<uint8_t>  bytes;
    };

    template <typename T>
    static void append_pod(std::vector<uint8_t>& buf, const T& v) {
        const auto* p = reinterpret_cast<const uint8_t*>(&v);
        buf.insert(buf.end(), p, p + sizeof(T));
    }
    static void append_str(std::vector<uint8_t>& buf, const std::string& s) {
        append_pod(buf, static_cast<uint64_t>(s.size()));
        buf.insert(buf.end(), s.begin(), s.end());
    }

    std::vector<KvEntry>     kvs_;
    std::vector<TensorEntry> tensors_;
};

// Deterministic pseudo-random float generator for synthetic weights
std::vector<float> make_weights(size_t n, uint32_t seed, float scale = 0.08f, float bias = 0.0f) {
    std::vector<float> out(n);
    uint64_t st = static_cast<uint64_t>(seed) * 6364136223846793005ULL + 1442695040888963407ULL;
    for (size_t i = 0; i < n; ++i) {
        st = st * 6364136223846793005ULL + 1442695040888963407ULL;
        const float u = static_cast<float>((st >> 33) & 0x7FFFFFFFu) / static_cast<float>(0x40000000u) - 1.0f;
        out[i] = u * scale + bias;
    }
    return out;
}

struct SynthSpec {
    int32_t n_input      = 3;
    int32_t n_recurrent  = 3;
    int32_t n_output     = 2;
    int32_t num_loops    = 4;
    int32_t max_loops    = 4;
    std::string pattern  = "M*-M*-M-"; // 3 input + 3 recurrent + 2 output = 8 physical
    std::string kv_mode  = "per_loop";
    int32_t d_model      = 16;
    int32_t ffn_dim      = 32;
    int32_t vocab_size   = 32;
    int32_t n_heads      = 4;
    int32_t n_kv_heads   = 2;
    int32_t head_dim     = 4;
    float   rms_eps      = 1e-5f;
    int32_t n_cond       = 8;
    int32_t adapter_rank = 4;
    bool    input_mixing = true;
    int32_t ssm_d_conv   = 4;
    int32_t ssm_d_state  = 4; // sk
    int32_t ssm_dt_rank  = 4; // hv
    int32_t ssm_n_group  = 2; // hk
    int32_t ssm_d_inner  = 16; // hv * sv => sv = 4
    int32_t ssm_m        = 3; // householder
};

std::vector<uint8_t> build_synthetic_dory2_gguf(const SynthSpec& s) {
    MiniGgufBuilder b;
    const int32_t n_phys = s.n_input + s.n_recurrent + s.n_output;
    b.add_str("general.architecture", "dory2");
    b.add_str("general.name", "Dory2-Synthetic-Test");
    b.add_u32("dory2.block_count", static_cast<uint32_t>(n_phys));
    b.add_u32("dory2.context_length", 1024);
    b.add_u32("dory2.embedding_length", static_cast<uint32_t>(s.d_model));
    b.add_u32("dory2.feed_forward_length", static_cast<uint32_t>(s.ffn_dim));
    b.add_u32("dory2.attention.head_count", static_cast<uint32_t>(s.n_heads));
    b.add_u32("dory2.attention.head_count_kv", static_cast<uint32_t>(s.n_kv_heads));
    b.add_u32("dory2.attention.key_length", static_cast<uint32_t>(s.head_dim));
    b.add_u32("dory2.attention.value_length", static_cast<uint32_t>(s.head_dim));
    b.add_f32("dory2.attention.layer_norm_rms_epsilon", s.rms_eps);
    b.add_u32("dory2.input_layer_count", static_cast<uint32_t>(s.n_input));
    b.add_u32("dory2.recurrent_layer_count", static_cast<uint32_t>(s.n_recurrent));
    b.add_u32("dory2.output_layer_count", static_cast<uint32_t>(s.n_output));
    b.add_u32("dory2.num_loops", static_cast<uint32_t>(s.num_loops));
    b.add_str("dory2.layer_pattern", s.pattern);
    b.add_str("dory2.recurrent_kv_cache_mode", s.kv_mode);
    b.add_u32("dory2.loop_conditioning.hidden_size", static_cast<uint32_t>(s.n_cond));
    b.add_u32("dory2.loop_conditioning.max_loops", static_cast<uint32_t>(s.max_loops));
    b.add_u32("dory2.loop_adapter_rank", static_cast<uint32_t>(s.adapter_rank));
    b.add_bool("dory2.loop_input_mixing", s.input_mixing);
    b.add_u32("dory2.ssm.conv_kernel", static_cast<uint32_t>(s.ssm_d_conv));
    b.add_u32("dory2.ssm.inner_size", static_cast<uint32_t>(s.ssm_d_inner));
    b.add_u32("dory2.ssm.state_size", static_cast<uint32_t>(s.ssm_d_state));
    b.add_u32("dory2.ssm.time_step_rank", static_cast<uint32_t>(s.ssm_dt_rank));
    b.add_u32("dory2.ssm.group_count", static_cast<uint32_t>(s.ssm_n_group));
    b.add_u32("dory2.ssm.householder_count", static_cast<uint32_t>(s.ssm_m));

    // Minimal GPT-2 tokenizer metadata
    std::vector<std::string> toks;
    std::vector<int32_t> ttypes;
    for (int32_t i = 0; i < s.vocab_size; ++i) {
        if (i == 0) { toks.push_back("<unk>"); ttypes.push_back(2); }
        else if (i == 1) { toks.push_back("<s>"); ttypes.push_back(3); }
        else if (i == 11) { toks.push_back("<|im_end|>"); ttypes.push_back(3); }
        else { toks.push_back("tok_" + std::to_string(i)); ttypes.push_back(1); }
    }
    b.add_str("tokenizer.ggml.model", "gpt2");
    b.add_str("tokenizer.ggml.pre", "pixtral");
    b.add_str_arr("tokenizer.ggml.tokens", toks);
    b.add_i32_arr("tokenizer.ggml.token_type", ttypes);
    b.add_i32("tokenizer.ggml.bos_token_id", 1);
    b.add_i32("tokenizer.ggml.eos_token_id", 11);
    b.add_bool("tokenizer.ggml.add_bos_token", false);

    uint32_t seed = 1001;
    auto add_lin = [&](const std::string& pfx, int32_t in_d, int32_t out_d) {
        b.add_tensor_f32(pfx + ".weight", {static_cast<uint64_t>(in_d), static_cast<uint64_t>(out_d)},
                         make_weights(static_cast<size_t>(in_d * out_d), seed++, 0.08f));
        b.add_tensor_f32(pfx + ".bias", {static_cast<uint64_t>(out_d)},
                         make_weights(static_cast<size_t>(out_d), seed++, 0.03f));
    };

    b.add_tensor_f32("token_embd.weight", {static_cast<uint64_t>(s.d_model), static_cast<uint64_t>(s.vocab_size)},
                     make_weights(static_cast<size_t>(s.d_model * s.vocab_size), seed++, 0.25f));
    b.add_tensor_f32("output_norm.weight", {static_cast<uint64_t>(s.d_model)},
                     make_weights(static_cast<size_t>(s.d_model), seed++, 0.05f, 1.0f));
    b.add_tensor_f32("output.weight", {static_cast<uint64_t>(s.d_model), static_cast<uint64_t>(s.vocab_size)},
                     make_weights(static_cast<size_t>(s.d_model * s.vocab_size), seed++, 0.12f));

    add_lin("loop_cond_up", 2 * s.n_cond, s.n_cond);
    add_lin("loop_cond_down", s.n_cond, s.n_cond);
    add_lin("loop_entry_gamma", s.n_cond, s.d_model);
    add_lin("loop_entry_beta", s.n_cond, s.d_model);
    add_lin("loop_exit_gate", s.n_cond, s.d_model);
    if (s.input_mixing) add_lin("loop_input_mix", s.n_cond, s.d_model);
    add_lin("state_update", s.d_model, s.d_model);
    b.add_tensor_f32("loop_entry_norm.weight", {static_cast<uint64_t>(s.d_model)},
                     make_weights(static_cast<size_t>(s.d_model), seed++, 0.05f, 1.0f));
    b.add_tensor_f32("state_alpha.weight", {static_cast<uint64_t>(s.d_model)},
                     make_weights(static_cast<size_t>(s.d_model), seed++, 0.10f, 0.0f));

    const int32_t kd = s.ssm_n_group * s.ssm_d_state;
    const int32_t vd = s.ssm_d_inner;
    const int32_t cd = s.ssm_m * vd + (s.ssm_m + 1) * kd;

    for (int32_t p = 0; p < n_phys; ++p) {
        const std::string pfx = "blk." + std::to_string(p) + ".";
        b.add_tensor_f32(pfx + "attn_norm.weight", {static_cast<uint64_t>(s.d_model)},
                         make_weights(static_cast<size_t>(s.d_model), seed++, 0.05f, 1.0f));
        if (p >= s.n_input) {
            add_lin(pfx + "loop_gamma", s.n_cond, s.d_model);
            add_lin(pfx + "loop_beta",  s.n_cond, s.d_model);
            add_lin(pfx + "loop_gate",  s.n_cond, s.d_model);
            if (s.adapter_rank > 0) {
                add_lin(pfx + "loop_adapter_gate", s.n_cond, s.adapter_rank);
                b.add_tensor_f32(pfx + "loop_adapter_down.weight",
                                 {static_cast<uint64_t>(s.d_model), static_cast<uint64_t>(s.adapter_rank)},
                                 make_weights(static_cast<size_t>(s.d_model * s.adapter_rank), seed++, 0.08f));
                b.add_tensor_f32(pfx + "loop_adapter_up.weight",
                                 {static_cast<uint64_t>(s.adapter_rank), static_cast<uint64_t>(s.d_model)},
                                 make_weights(static_cast<size_t>(s.adapter_rank * s.d_model), seed++, 0.08f));
            }
        }
        const char kind = s.pattern[static_cast<size_t>(p)];
        if (kind == '-') {
            b.add_tensor_f32(pfx + "ffn_up.weight", {static_cast<uint64_t>(s.d_model), static_cast<uint64_t>(s.ffn_dim)},
                             make_weights(static_cast<size_t>(s.d_model * s.ffn_dim), seed++, 0.10f));
            b.add_tensor_f32(pfx + "ffn_down.weight", {static_cast<uint64_t>(s.ffn_dim), static_cast<uint64_t>(s.d_model)},
                             make_weights(static_cast<size_t>(s.ffn_dim * s.d_model), seed++, 0.10f));
        } else if (kind == '*') {
            const int32_t qd  = s.n_heads * s.head_dim;
            const int32_t kvd = s.n_kv_heads * s.head_dim;
            b.add_tensor_f32(pfx + "attn_q.weight", {static_cast<uint64_t>(s.d_model), static_cast<uint64_t>(qd)},
                             make_weights(static_cast<size_t>(s.d_model * qd), seed++, 0.10f));
            b.add_tensor_f32(pfx + "attn_k.weight", {static_cast<uint64_t>(s.d_model), static_cast<uint64_t>(kvd)},
                             make_weights(static_cast<size_t>(s.d_model * kvd), seed++, 0.10f));
            b.add_tensor_f32(pfx + "attn_v.weight", {static_cast<uint64_t>(s.d_model), static_cast<uint64_t>(kvd)},
                             make_weights(static_cast<size_t>(s.d_model * kvd), seed++, 0.10f));
            b.add_tensor_f32(pfx + "attn_output.weight", {static_cast<uint64_t>(qd), static_cast<uint64_t>(s.d_model)},
                             make_weights(static_cast<size_t>(qd * s.d_model), seed++, 0.10f));
        } else {
            b.add_tensor_f32(pfx + "attn_q.weight", {static_cast<uint64_t>(s.d_model), static_cast<uint64_t>(kd)},
                             make_weights(static_cast<size_t>(s.d_model * kd), seed++, 0.10f));
            b.add_tensor_f32(pfx + "attn_k.weight", {static_cast<uint64_t>(s.d_model), static_cast<uint64_t>(s.ssm_m * kd)},
                             make_weights(static_cast<size_t>(s.d_model * s.ssm_m * kd), seed++, 0.10f));
            b.add_tensor_f32(pfx + "attn_v.weight", {static_cast<uint64_t>(s.d_model), static_cast<uint64_t>(s.ssm_m * vd)},
                             make_weights(static_cast<size_t>(s.d_model * s.ssm_m * vd), seed++, 0.10f));
            b.add_tensor_f32(pfx + "attn_gate.weight", {static_cast<uint64_t>(s.d_model), static_cast<uint64_t>(vd)},
                             make_weights(static_cast<size_t>(s.d_model * vd), seed++, 0.10f));
            b.add_tensor_f32(pfx + "ssm_alpha.weight", {static_cast<uint64_t>(s.d_model), static_cast<uint64_t>(s.ssm_dt_rank)},
                             make_weights(static_cast<size_t>(s.d_model * s.ssm_dt_rank), seed++, 0.10f));
            b.add_tensor_f32(pfx + "ssm_beta.weight", {static_cast<uint64_t>(s.d_model), static_cast<uint64_t>(s.ssm_m * s.ssm_dt_rank)},
                             make_weights(static_cast<size_t>(s.d_model * s.ssm_m * s.ssm_dt_rank), seed++, 0.10f));
            b.add_tensor_f32(pfx + "ssm_a", {static_cast<uint64_t>(s.ssm_dt_rank)},
                             make_weights(static_cast<size_t>(s.ssm_dt_rank), seed++, 0.05f, -0.5f));
            b.add_tensor_f32(pfx + "ssm_dt.bias", {static_cast<uint64_t>(s.ssm_dt_rank)},
                             make_weights(static_cast<size_t>(s.ssm_dt_rank), seed++, 0.05f, -0.2f));
            b.add_tensor_f32(pfx + "ssm_conv1d.weight", {static_cast<uint64_t>(s.ssm_d_conv), static_cast<uint64_t>(cd)},
                             make_weights(static_cast<size_t>(s.ssm_d_conv * cd), seed++, 0.15f));
            b.add_tensor_f32(pfx + "ssm_norm.weight", {static_cast<uint64_t>(vd)},
                             make_weights(static_cast<size_t>(vd), seed++, 0.05f, 1.0f));
            b.add_tensor_f32(pfx + "ssm_out.weight", {static_cast<uint64_t>(vd), static_cast<uint64_t>(s.d_model)},
                             make_weights(static_cast<size_t>(vd * s.d_model), seed++, 0.10f));
        }
    }
    return b.finalize();
}

double cosine_similarity(const std::vector<float>& a, const std::vector<float>& b) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        dot += static_cast<double>(a[i]) * static_cast<double>(b[i]);
        na  += static_cast<double>(a[i]) * static_cast<double>(a[i]);
        nb  += static_cast<double>(b[i]) * static_cast<double>(b[i]);
    }
    return (na > 0.0 && nb > 0.0) ? (dot / (std::sqrt(na) * std::sqrt(nb))) : 0.0;
}

float max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
    float m = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        m = std::max(m, std::fabs(a[i] - b[i]));
    }
    return m;
}

bool all_finite(const std::vector<float>& v) {
    for (float x : v) {
        if (!std::isfinite(x)) return false;
    }
    return true;
}

#define CHECK(cond, msg) do { \
    if (!(cond)) { \
        std::fprintf(stderr, "[FAIL] %s (line %d)\n", msg, __LINE__); \
        return 1; \
    } \
} while (0)

int run_unit_tests() {
    SynthSpec spec{};
    const auto gguf = build_synthetic_dory2_gguf(spec);

    // 1. Metadata validation negative tests
    {
        SynthSpec bad = spec;
        bad.kv_mode = "invalid_mode";
        auto bad_buf = build_synthetic_dory2_gguf(bad);
        strix::Dory2Runner r;
        strix::Dory2LoadOptions opts{};
        opts.force_cpu = true;
        std::string err;
        CHECK(!r.init_from_buffer(opts, bad_buf.data(), bad_buf.size(), &err),
              "invalid recurrent_kv_cache_mode must be rejected");
    }
    {
        SynthSpec bad = spec;
        bad.pattern = "M*XM*-M-";
        auto bad_buf = build_synthetic_dory2_gguf(bad);
        strix::Dory2Runner r;
        strix::Dory2LoadOptions opts{};
        opts.force_cpu = true;
        std::string err;
        CHECK(!r.init_from_buffer(opts, bad_buf.data(), bad_buf.size(), &err),
              "invalid layer_pattern char must be rejected");
    }
    std::printf("[PASS] Metadata validation tests\n");

    // 2. Virtual schedule & KV slot counts across K=1..4, per_loop vs last_loop
    strix::Dory2Runner cpu_runner;
    strix::Dory2LoadOptions cpu_opts{};
    cpu_opts.force_cpu   = true;
    cpu_opts.max_seq_len = 128;
    cpu_opts.num_threads = 2;
    std::string err;
    CHECK(cpu_runner.init_from_buffer(cpu_opts, gguf.data(), gguf.size(), &err),
          ("CPU init failed: " + err).c_str());

    // Pattern "M*-M*-M-": input has 1 '*', 1 'M'; recurrent has 1 '*', 1 'M'; output has 0 '*', 1 'M'
    CHECK(cpu_runner.config().num_loops == 4, "default num_loops == 4");
    CHECK(cpu_runner.config().n_virtual == 3 + 4 * 3 + 2, "n_virtual == 17 at K=4");
    CHECK(cpu_runner.config().n_attn_kv_slots == 1 + 4 * 1 + 0, "per_loop K=4 has 5 attn KV slots");
    CHECK(cpu_runner.config().n_gdp_slots == 1 + 4 * 1 + 1, "K=4 has 6 GDP slots");

    // Verify K=1..4 produce distinct, finite logits and reset() is deterministic
    const std::vector<int32_t> prompt = {2, 5, 9, 13, 4, 7};
    std::vector<std::vector<float>> logits_by_k(5);
    for (int32_t k = 1; k <= 4; ++k) {
        CHECK(cpu_runner.set_num_loops(k, 0, &err), "set_num_loops per_loop failed");
        CHECK(cpu_runner.config().n_virtual == 3 + k * 3 + 2, "n_virtual matches K");
        CHECK(cpu_runner.config().n_attn_kv_slots == 1 + k, "per_loop attn KV slots == 1 + K");
        CHECK(cpu_runner.config().n_gdp_slots == 2 + k, "GDP slots == 2 + K");

        logits_by_k[k].resize(static_cast<size_t>(spec.vocab_size));
        CHECK(cpu_runner.prefill(prompt.data(), static_cast<int32_t>(prompt.size()), 0, logits_by_k[k].data(), true),
              "prefill failed");
        CHECK(all_finite(logits_by_k[k]), "logits must be finite");

        // Reset + token-by-token forward_single must match batched prefill identically!
        cpu_runner.reset();
        std::vector<float> single_logits(static_cast<size_t>(spec.vocab_size));
        for (size_t i = 0; i < prompt.size(); ++i) {
            const bool last = (i + 1 == prompt.size());
            const int32_t tok = cpu_runner.forward_single(prompt[i], static_cast<int32_t>(i),
                                                          last ? single_logits.data() : nullptr, last);
            CHECK(tok >= 0, "forward_single returned error");
        }
        const float diff = max_abs_diff(logits_by_k[k], single_logits);
        const double cos = cosine_similarity(logits_by_k[k], single_logits);
        std::printf("  [K=%d per_loop] prefill vs single-token: max_abs=%.2e cos=%.8f\n", k, diff, cos);
        CHECK(diff < 1e-5f && cos > 0.999999, "prefill vs single-token mismatch");
    }

    // Distinct K values must produce distinct representations (loop conditioning & recurrence active)
    CHECK(max_abs_diff(logits_by_k[1], logits_by_k[4]) > 1e-3f, "K=1 and K=4 must differ");

    // Bounds clamping: out-of-range K (> max_loops) must clamp cleanly to max_loops (4)
    {
        CHECK(strix::Dory2Config::clamp_num_loops(0, 4) == 1, "clamp(0, 4) == 1");
        CHECK(strix::Dory2Config::clamp_num_loops(-7, 4) == 1, "clamp(-7, 4) == 1");
        CHECK(strix::Dory2Config::clamp_num_loops(9, 4) == 4, "clamp(9, 4) == 4");
        CHECK(cpu_runner.set_num_loops(99, 0, &err), "set_num_loops(99) should clamp to max_loops=4");
        CHECK(cpu_runner.config().num_loops == 4, "set_num_loops(99) clamped num_loops == 4");
        std::vector<float> clamped_logits(static_cast<size_t>(spec.vocab_size));
        CHECK(cpu_runner.prefill(prompt.data(), static_cast<int32_t>(prompt.size()), 0, clamped_logits.data(), true),
              "clamped K=4 prefill failed");
        CHECK(max_abs_diff(logits_by_k[4], clamped_logits) < 1e-6f, "clamped K=99 must match K=4");
    }
    std::printf("[PASS] K=1..4 recurrence, bounds clamping, & prefill/single-step equivalence\n");

    // 3. per_loop vs last_loop KV cache semantics
    {
        // At K=1: per_loop and last_loop must be 100% identical!
        CHECK(cpu_runner.set_num_loops(1, 1, &err), "set_num_loops(1, last_loop) failed");
        CHECK(cpu_runner.config().n_attn_kv_slots == 2, "K=1 last_loop has 2 attn KV slots");
        std::vector<float> k1_last(static_cast<size_t>(spec.vocab_size));
        CHECK(cpu_runner.prefill(prompt.data(), static_cast<int32_t>(prompt.size()), 0, k1_last.data(), true),
              "K=1 last_loop prefill failed");
        CHECK(max_abs_diff(logits_by_k[1], k1_last) < 1e-6f, "K=1 per_loop and last_loop must match");

        // At K=4: last_loop shares 1 KV slot for the recurrent '*' layer (total 2 instead of 5!)
        CHECK(cpu_runner.set_num_loops(4, 1, &err), "set_num_loops(4, last_loop) failed");
        CHECK(cpu_runner.config().n_attn_kv_slots == 2, "K=4 last_loop shares recurrent attn KV slot");
        CHECK(cpu_runner.config().n_gdp_slots == 6, "K=4 last_loop still keeps 6 per-loop GDP slots");
        std::vector<float> k4_last(static_cast<size_t>(spec.vocab_size));
        // Run token-by-token so earlier tokens' k=3 KV is seen by next tokens' k=0..2
        for (size_t i = 0; i < prompt.size(); ++i) {
            const bool last = (i + 1 == prompt.size());
            cpu_runner.forward_single(prompt[i], static_cast<int32_t>(i), last ? k4_last.data() : nullptr, last);
        }
        CHECK(all_finite(k4_last), "K=4 last_loop logits must be finite");
        CHECK(max_abs_diff(logits_by_k[4], k4_last) > 1e-5f,
              "K=4 last_loop must reflect shared-KV history vs per_loop");
        std::printf("[PASS] per_loop vs last_loop KV-cache semantics (K=1 identical, K=4 slots 5->2)\n");
    }

    // 4. Metal 4 vs CPU FP32 parity (when compiled on Apple Silicon with Metal)
#if STRIX_HAS_METAL
    if (strix::MetalRuntime::is_available()) {
        strix::Dory2Runner mtl_runner;
        strix::Dory2LoadOptions mtl_opts{};
        mtl_opts.force_cpu   = false;
        mtl_opts.max_seq_len = 128;
        CHECK(mtl_runner.init_from_buffer(mtl_opts, gguf.data(), gguf.size(), &err),
              ("Metal init failed: " + err).c_str());
        CHECK(mtl_runner.has_metal(), "Metal backend must be active on Apple Silicon");

        for (int32_t k = 1; k <= 4; ++k) {
            CHECK(cpu_runner.set_num_loops(k, 0, &err), "cpu set_num_loops failed");
            CHECK(mtl_runner.set_num_loops(k, 0, &err), "mtl set_num_loops failed");

            std::vector<float> c_out(static_cast<size_t>(spec.vocab_size));
            std::vector<float> m_out(static_cast<size_t>(spec.vocab_size));
            CHECK(cpu_runner.prefill(prompt.data(), static_cast<int32_t>(prompt.size()), 0, c_out.data(), true), "cpu prefill");
            CHECK(mtl_runner.prefill(prompt.data(), static_cast<int32_t>(prompt.size()), 0, m_out.data(), true), "mtl prefill");
            CHECK(all_finite(m_out), "Metal logits non-finite");

            const float diff = max_abs_diff(c_out, m_out);
            const double cos = cosine_similarity(c_out, m_out);
            std::printf("  [PARITY Metal vs CPU K=%d prefill] max_abs=%.2e cos=%.8f\n", k, diff, cos);
            CHECK(diff < 1e-4f && cos > 0.99999, "Metal vs CPU prefill parity failed");

            // Decode 2 more tokens
            for (int32_t step = 0; step < 2; ++step) {
                const int32_t pos = static_cast<int32_t>(prompt.size()) + step;
                const int32_t tc  = cpu_runner.forward_single(3 + step, pos, c_out.data(), true);
                const int32_t tm  = mtl_runner.forward_single(3 + step, pos, m_out.data(), true);
                const float d2    = max_abs_diff(c_out, m_out);
                const double cos2 = cosine_similarity(c_out, m_out);
                std::printf("  [PARITY Metal vs CPU K=%d decode+%d] tok=%d/%d max_abs=%.2e cos=%.8f\n",
                            k, step, tc, tm, d2, cos2);
                CHECK(tc == tm && d2 < 1e-4f && cos2 > 0.99999, "Metal vs CPU decode parity failed");
            }
        }
        std::printf("[PASS] Metal 4 vs CPU parity across K=1..4\n");
    }
#endif

    // 5. High-level generate() sanity check
    {
        CHECK(cpu_runner.set_num_loops(2, 0, &err), "set_num_loops(2) failed");
        strix_gen_params_t gp{};
        gp.max_tokens  = 4;
        gp.temperature = 0.0f;
        strix_metrics_t m{};
        std::vector<int32_t> emitted;
        auto cb = [](int32_t tok, const char*, void* ud) -> int {
            static_cast<std::vector<int32_t>*>(ud)->push_back(tok);
            return 0;
        };
        const int32_t gen = cpu_runner.generate(prompt.data(), static_cast<int32_t>(prompt.size()), gp, cb, &emitted, &m);
        CHECK(gen > 0 && static_cast<int32_t>(emitted.size()) == gen, "generate() emitted unexpected count");
        CHECK(m.prompt_tokens == static_cast<int32_t>(prompt.size()), "metrics prompt_tokens mismatch");
        std::printf("[PASS] generate() sanity test (generated=%d)\n", gen);
    }

    // 6. Ouro adaptive early-exit depth (||h_k - h_{k-1}|| / ||h_k|| < tau) + KV/GDP state propagation
    {
        for (int kv_mode = 0; kv_mode <= 1; ++kv_mode) {
            CHECK(cpu_runner.set_num_loops(4, kv_mode, &err), "set_num_loops(4) for Ouro test");

            // (a) tau == 0 (disabled): exact reference baseline
            cpu_runner.set_early_exit(0.0f, 2);
            cpu_runner.reset();
            std::vector<float> ref_logits(static_cast<size_t>(spec.vocab_size));
            CHECK(cpu_runner.prefill(prompt.data(), static_cast<int32_t>(prompt.size()), 0, ref_logits.data(), true), "Ouro ref prefill");
            const int32_t ref_tok = cpu_runner.forward_single(5, static_cast<int32_t>(prompt.size()), ref_logits.data(), true);
            CHECK(cpu_runner.adaptive_stats().early_exits == 0u &&
                  std::fabs(cpu_runner.adaptive_stats().avg_loops() - 4.0) < 1e-6,
                  "tau=0 runs full K=4 with 0 early exits");

            // (b) ultra-tight tau=1e-9: never exits early -> bit-exact match with tau=0!
            cpu_runner.set_early_exit(1e-9f, 2);
            cpu_runner.reset();
            std::vector<float> tight_logits(static_cast<size_t>(spec.vocab_size));
            CHECK(cpu_runner.prefill(prompt.data(), static_cast<int32_t>(prompt.size()), 0, tight_logits.data(), true), "Ouro tight prefill");
            const int32_t tight_tok = cpu_runner.forward_single(5, static_cast<int32_t>(prompt.size()), tight_logits.data(), true);
            CHECK(tight_tok == ref_tok && max_abs_diff(ref_logits, tight_logits) == 0.0f,
                  "ultra-tight tau matches tau=0 bit-for-bit");
            CHECK(cpu_runner.adaptive_stats().early_exits == 0u, "ultra-tight tau triggers 0 early exits");

            // (c) permissive tau=10.0 with min_loops=2: exits at depth 2, propagates KV & GDP states,
            //     and subsequent deeper-depth step (tau=0) remains finite and valid!
            cpu_runner.set_early_exit(10.0f, 2);
            cpu_runner.reset();
            std::vector<float> early_logits(static_cast<size_t>(spec.vocab_size));
            CHECK(cpu_runner.prefill(prompt.data(), static_cast<int32_t>(prompt.size()), 0, early_logits.data(), true), "Ouro early prefill");
            const int32_t early_tok = cpu_runner.forward_single(5, static_cast<int32_t>(prompt.size()), early_logits.data(), true);
            CHECK(early_tok >= 0 && early_tok < spec.vocab_size && all_finite(early_logits),
                  "Ouro early-exit produces valid finite logits");
            const auto st_early = cpu_runner.adaptive_stats();
            CHECK(st_early.early_exits == st_early.tokens_processed &&
                  std::fabs(st_early.avg_loops() - 2.0) < 1e-6 &&
                  st_early.last_token_loops == 2,
                  "Ouro permissive tau exits cleanly at min_loops=2");

            // Now switch back to full K=4 (tau=0) on the NEXT token to verify propagated KV & GDP states
            // in skipped loops [2, 3] produce completely finite, valid outputs!
            cpu_runner.set_early_exit(0.0f, 2);
            std::vector<float> next_logits(static_cast<size_t>(spec.vocab_size));
            const int32_t next_tok = cpu_runner.forward_single(early_tok, static_cast<int32_t>(prompt.size()) + 1, next_logits.data(), true);
            CHECK(next_tok >= 0 && next_tok < spec.vocab_size && all_finite(next_logits),
                  "full-depth token following Ouro early-exit reads valid propagated KV/GDP states");
            CHECK(cpu_runner.adaptive_stats().last_token_loops == 4, "follow-up token ran full K=4");
        }
        std::printf("[PASS] Ouro adaptive early-exit depth & KV/GDP state propagation (per_loop & last_loop)\n");
    }

#if STRIX_HAS_METAL
    // 7. Ouro adaptive early-exit Metal 4 vs CPU parity (per_loop & last_loop)
    if (strix::MetalRuntime::is_available()) {
        strix::Dory2Runner mtl_ouro;
        strix::Dory2LoadOptions mtl_opts{};
        mtl_opts.force_cpu   = false;
        mtl_opts.max_seq_len = 128;
        CHECK(mtl_ouro.init_from_buffer(mtl_opts, gguf.data(), gguf.size(), &err),
              ("Metal Ouro init failed: " + err).c_str());
        CHECK(mtl_ouro.has_metal(), "Metal Ouro backend must be active");

        for (int kv_mode = 0; kv_mode <= 1; ++kv_mode) {
            CHECK(cpu_runner.set_num_loops(4, kv_mode, &err), "cpu set_num_loops(4) for Metal Ouro");
            CHECK(mtl_ouro.set_num_loops(4, kv_mode, &err), "mtl set_num_loops(4) for Metal Ouro");

            // (a) Permissive tau=10.0, min_loops=2 -> exits at loop 2, propagates KV & GDP states identically to CPU!
            cpu_runner.set_early_exit(10.0f, 2);
            mtl_ouro.set_early_exit(10.0f, 2);
            cpu_runner.reset();
            mtl_ouro.reset();
            std::vector<float> c_early(static_cast<size_t>(spec.vocab_size));
            std::vector<float> m_early(static_cast<size_t>(spec.vocab_size));
            CHECK(cpu_runner.prefill(prompt.data(), static_cast<int32_t>(prompt.size()), 0, c_early.data(), true), "cpu Ouro prefill");
            CHECK(mtl_ouro.prefill(prompt.data(), static_cast<int32_t>(prompt.size()), 0, m_early.data(), true), "mtl Ouro prefill");
            const int32_t tc = cpu_runner.forward_single(5, static_cast<int32_t>(prompt.size()), c_early.data(), true);
            const int32_t tm = mtl_ouro.forward_single(5, static_cast<int32_t>(prompt.size()), m_early.data(), true);
            const float diff_e = max_abs_diff(c_early, m_early);
            const double cos_e = cosine_similarity(c_early, m_early);
            const auto ms = mtl_ouro.adaptive_stats();
            std::printf("  [PARITY Metal Ouro kv_mode=%d early(min=2)] tok=%d/%d avg_loops=%.2f early=%.0f%% max_abs=%.2e cos=%.8f\n",
                        kv_mode, tc, tm, ms.avg_loops(), 100.0 * ms.early_exit_rate(), diff_e, cos_e);
            CHECK(tc == tm && diff_e < 1e-4f && cos_e > 0.99999, "Metal Ouro early-exit parity vs CPU failed");
            CHECK(ms.early_exits == ms.tokens_processed && std::fabs(ms.avg_loops() - 2.0) < 1e-6,
                  "Metal Ouro adaptive stats must record early exits at min_loops=2");

            // (b) Follow-up full-depth K=4 token (tau=0) validates propagated KV/GDP states match CPU!
            cpu_runner.set_early_exit(0.0f, 2);
            mtl_ouro.set_early_exit(0.0f, 2);
            const int32_t tc2 = cpu_runner.forward_single(tc, static_cast<int32_t>(prompt.size()) + 1, c_early.data(), true);
            const int32_t tm2 = mtl_ouro.forward_single(tm, static_cast<int32_t>(prompt.size()) + 1, m_early.data(), true);
            const float diff_f = max_abs_diff(c_early, m_early);
            const double cos_f = cosine_similarity(c_early, m_early);
            std::printf("  [PARITY Metal Ouro kv_mode=%d followup(K=4)] tok=%d/%d max_abs=%.2e cos=%.8f\n",
                        kv_mode, tc2, tm2, diff_f, cos_f);
            CHECK(tc2 == tm2 && diff_f < 1e-4f && cos_f > 0.99999 && mtl_ouro.adaptive_stats().last_token_loops == 4,
                  "Metal Ouro follow-up full-depth token parity vs CPU failed");
        }
        std::printf("[PASS] Metal 4 Ouro adaptive early-exit depth & KV/GDP state propagation parity\n");
    }
#endif

    return 0;
}

int run_gguf_cli(int argc, char** argv) {
    std::string gguf_path;
    std::string prompt = "What is 17 * 23? Answer with just the number.";
    std::string dump_logits_path;
    int32_t num_loops  = 0;
    int32_t kv_mode    = -1;
    int32_t max_tokens = 32;
    int32_t max_seq    = 4096;
    float   early_tau  = 0.0f;
    int32_t min_loops  = 2;
    bool    force_cpu  = false;
    bool    sweep_k    = false;
    bool    raw_prompt = false;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) { std::fprintf(stderr, "Missing value for %s\n", a.c_str()); std::exit(2); }
            return argv[++i];
        };
        if (a == "--gguf" || a == "-m")        gguf_path        = next();
        else if (a == "--num-loops")           num_loops        = std::atoi(next().c_str());
        else if (a == "--kv-mode") {
            std::string m = next();
            kv_mode = (m == "last_loop") ? 1 : 0;
        }
        else if (a == "--prompt" || a == "-p") prompt           = next();
        else if (a == "--raw-prompt")          raw_prompt       = true;
        else if (a == "--max-tokens" || a == "-n") max_tokens   = std::atoi(next().c_str());
        else if (a == "--ctx")                 max_seq          = std::atoi(next().c_str());
        else if (a == "--early-exit-tau")      early_tau        = static_cast<float>(std::atof(next().c_str()));
        else if (a == "--min-loops")           min_loops        = std::atoi(next().c_str());
        else if (a == "--cpu")                 force_cpu        = true;
        else if (a == "--sweep-k")             sweep_k          = true;
        else if (a == "--dump-logits")         dump_logits_path = next();
    }

    strix::Dory2Runner runner;
    strix::Dory2LoadOptions opts{};
    opts.max_seq_len          = max_seq;
    opts.num_loops            = num_loops;
    opts.kv_cache_mode        = kv_mode;
    opts.early_exit_tau       = early_tau;
    opts.early_exit_min_loops = min_loops;
    opts.force_cpu            = force_cpu;

    std::string err;
    const auto t0 = std::chrono::steady_clock::now();
    if (!runner.init(opts, gguf_path, &err)) {
        std::fprintf(stderr, "[dory2-cli] INIT FAILED: %s\n", err.c_str());
        return 1;
    }
    const double load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("[dory2-cli] Loaded %s in %.2fs | Backend=%s | Physical=%d | K=%d | Virtual=%d | KvMode=%s | AttnSlots=%d | GdpSlots=%d\n",
                gguf_path.c_str(), load_s, runner.execution_backend(),
                runner.config().n_physical, runner.config().num_loops, runner.config().n_virtual,
                strix::dory2_kv_cache_mode_name(runner.config().kv_cache_mode),
                runner.config().n_attn_kv_slots, runner.config().n_gdp_slots);

    const std::string formatted = raw_prompt
        ? prompt
        : ("<|im_start|>user\n" + prompt + "<|im_end|>\n<|im_start|>assistant\n<think></think>");
    const auto ids = runner.tokenizer().encode(formatted, /*parse_special=*/true);
    std::printf("[dory2-cli] Prompt tokens (%zu):", ids.size());
    for (int32_t id : ids) std::printf(" %d", id);
    std::printf("\n");

    auto run_one = [&](int32_t k_val) {
        if (k_val > 0 && k_val != runner.config().num_loops) {
            if (!runner.set_num_loops(k_val, kv_mode, &err)) {
                std::fprintf(stderr, "[dory2-cli] set_num_loops(%d) failed: %s\n", k_val, err.c_str());
                std::exit(1);
            }
        }
        strix_gen_params_t gp{};
        gp.max_tokens  = max_tokens;
        gp.temperature = 0.0f;
        strix_metrics_t m{};
        std::string text;
        std::vector<int32_t> out_ids;

        struct CbState {
            std::string*          text;
            std::vector<int32_t>* ids;
        } st{&text, &out_ids};
        auto cb = [](int32_t tok, const char* piece, void* ud) -> int {
            auto* s = static_cast<CbState*>(ud);
            s->ids->push_back(tok);
            s->text->append(piece);
            return 0;
        };

        // Optional first-step logit dump before generation
        if (!dump_logits_path.empty()) {
            runner.reset();
            std::vector<float> l0(static_cast<size_t>(runner.config().vocab_size));
            runner.prefill(ids.data(), static_cast<int32_t>(ids.size()), 0, l0.data(), true);
            std::ofstream ofs(dump_logits_path, std::ios::binary);
            ofs.write(reinterpret_cast<const char*>(l0.data()), static_cast<std::streamsize>(l0.size() * sizeof(float)));
        }

        runner.reset_adaptive_stats();
        runner.generate(ids.data(), static_cast<int32_t>(ids.size()), gp, cb, &st, &m);
        const auto astats = runner.adaptive_stats();
        std::printf("[dory2-cli] K=%d (%s, tau=%.3f, min=%d) | avg_loops=%.2f (early=%.1f%%) | pp=%.1f t/s (%.1fms, %d tok) | tg=%.1f t/s (%.1fms, %d tok)\n",
                    runner.config().num_loops,
                    strix::dory2_kv_cache_mode_name(runner.config().kv_cache_mode),
                    runner.config().early_exit_tau,
                    runner.config().early_exit_min_loops,
                    astats.avg_loops(),
                    100.0 * astats.early_exit_rate(),
                    m.prefill_tok_per_sec, m.prefill_ms, m.prompt_tokens,
                    m.decode_tok_per_sec, m.decode_ms, m.generated_tokens);
        std::printf("  OUT_IDS:");
        for (int32_t tid : out_ids) std::printf(" %d", tid);
        std::printf("\n  OUT_TXT: %s\n", text.c_str());
        std::fflush(stdout);
    };

    if (sweep_k) {
        for (int32_t k = 1; k <= 4; ++k) run_one(k);
    } else {
        run_one(runner.config().num_loops);
    }
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--gguf" || std::string(argv[i]) == "-m") {
            return run_gguf_cli(argc, argv);
        }
    }
    return run_unit_tests();
}
