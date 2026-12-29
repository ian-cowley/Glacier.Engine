#include "strix/gemma4_model.h"
#include "strix/gemma4_frspec_top32k.h"
#include "strix/speculative_drafter.h"
#include "strix/strix_api.h"

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <dlfcn.h>
#endif

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <numeric>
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

#define EXPECT_NEAR(a, b, tol, label)                                                       \
    do {                                                                                    \
        const float _va = (a);                                                              \
        const float _vb = (b);                                                              \
        const float _diff = std::fabs(_va - _vb);                                           \
        if (!(_diff <= (tol)) || std::isnan(_va) != std::isnan(_vb)) {                      \
            std::fprintf(stderr, "[FAIL] %s:%d: %s got=%.7g ref=%.7g diff=%.7g tol=%.7g\n", \
                         __FILE__, __LINE__, (label), _va, _vb, _diff, (tol));              \
            ++g_failures;                                                                   \
        }                                                                                   \
    } while (0)

struct TempFileGuard {
    fs::path path;
    explicit TempFileGuard(fs::path p) : path(std::move(p)) {}
    ~TempFileGuard() {
        if (!path.empty()) {
            std::error_code ec;
            fs::remove(path, ec);
        }
    }
};

fs::path make_temp_path(const char* stem, const char* ext = ".gguf") {
    static std::atomic<uint64_t> seq{1};
    const uint64_t id = seq.fetch_add(1, std::memory_order_relaxed);
    return fs::temp_directory_path() / (std::string(stem) + "_" + std::to_string(id) + ext);
}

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

// ============================================================================
// Synthetic Gemma 4 GGUF v3 Builder
// ============================================================================
struct GgufTensorDef {
    std::string           name;
    std::vector<uint64_t> ne;
    std::vector<float>    f32;
    uint32_t              ggml_type = 0u; // 0 = F32, 2 = Q4_0
    std::vector<uint8_t>  raw;

    GgufTensorDef(std::string n, std::vector<uint64_t> dims, std::vector<float> vals)
        : name(std::move(n)), ne(std::move(dims)), f32(std::move(vals)) {}
    GgufTensorDef(std::string n, std::vector<uint64_t> dims, std::vector<float> vals, uint32_t t, std::vector<uint8_t> r)
        : name(std::move(n)), ne(std::move(dims)), f32(std::move(vals)), ggml_type(t), raw(std::move(r)) {}
};

struct GgufKvDef {
    enum Kind { Str, U32, F32, BoolArr, StrArr, I32Arr };
    std::string              key;
    Kind                     kind;
    std::string              s;
    uint32_t                 u32 = 0;
    float                    f32 = 0.0f;
    std::vector<bool>        barr;
    std::vector<std::string> sarr;
    std::vector<int32_t>     iarr;
};

std::vector<uint8_t> serialize_gguf_v3(const std::vector<GgufKvDef>& kvs,
                                       const std::vector<GgufTensorDef>& tensors) {
    std::vector<uint8_t> buf;
    auto put_u8 = [&](uint8_t v) { buf.push_back(v); };
    auto put_u32 = [&](uint32_t v) {
        const auto* p = reinterpret_cast<const uint8_t*>(&v);
        buf.insert(buf.end(), p, p + 4);
    };
    auto put_i32 = [&](int32_t v) {
        const auto* p = reinterpret_cast<const uint8_t*>(&v);
        buf.insert(buf.end(), p, p + 4);
    };
    auto put_u64 = [&](uint64_t v) {
        const auto* p = reinterpret_cast<const uint8_t*>(&v);
        buf.insert(buf.end(), p, p + 8);
    };
    auto put_f32 = [&](float v) {
        const auto* p = reinterpret_cast<const uint8_t*>(&v);
        buf.insert(buf.end(), p, p + 4);
    };
    auto put_str = [&](const std::string& s) {
        put_u64(s.size());
        buf.insert(buf.end(), s.begin(), s.end());
    };

    buf.insert(buf.end(), {'G', 'G', 'U', 'F'});
    put_u32(3u);
    put_u64(tensors.size());
    put_u64(kvs.size());

    for (const auto& kv : kvs) {
        put_str(kv.key);
        switch (kv.kind) {
            case GgufKvDef::Str:
                put_u32(8u); put_str(kv.s); break;
            case GgufKvDef::U32:
                put_u32(4u); put_u32(kv.u32); break;
            case GgufKvDef::F32:
                put_u32(6u); put_f32(kv.f32); break;
            case GgufKvDef::BoolArr:
                put_u32(9u); put_u32(7u); put_u64(kv.barr.size());
                for (bool b : kv.barr) put_u8(b ? 1u : 0u);
                break;
            case GgufKvDef::StrArr:
                put_u32(9u); put_u32(8u); put_u64(kv.sarr.size());
                for (const auto& str : kv.sarr) put_str(str);
                break;
            case GgufKvDef::I32Arr:
                put_u32(9u); put_u32(5u); put_u64(kv.iarr.size());
                for (int32_t v : kv.iarr) put_i32(v);
                break;
        }
    }

    uint64_t data_off = 0;
    for (const auto& t : tensors) {
        put_str(t.name);
        put_u32(static_cast<uint32_t>(t.ne.size()));
        for (uint64_t d : t.ne) put_u64(d);
        put_u32(t.ggml_type);
        put_u64(data_off);
        const size_t bytes = !t.raw.empty() ? t.raw.size() : (t.f32.size() * sizeof(float));
        data_off += ((bytes + 31u) / 32u) * 32u;
    }
    while ((buf.size() % 32u) != 0u) buf.push_back(0u);
    for (const auto& t : tensors) {
        if (!t.raw.empty()) {
            buf.insert(buf.end(), t.raw.begin(), t.raw.end());
        } else {
            const auto* p = reinterpret_cast<const uint8_t*>(t.f32.data());
            buf.insert(buf.end(), p, p + t.f32.size() * sizeof(float));
        }
        while ((buf.size() % 32u) != 0u) buf.push_back(0u);
    }
    return buf;
}

struct Gemma4VocabFixture {
    std::vector<std::string> tokens;
    std::vector<int32_t>     types;
    int32_t bos_id = 0, eos_id = 0, pad_id = 0, unk_id = 0;
    int32_t turn_id = 0, turn_end_id = 0, ch_id = 0, ch_end_id = 0, think_id = 0, call_id = 0, call_end_id = 0;
    int32_t tok_user = 0, tok_model = 0, tok_thought = 0, tok_hello = 0, tok_world = 0, tok_nl = 0;
};

Gemma4VocabFixture make_gemma4_vocab() {
    Gemma4VocabFixture vf;
    auto add = [&](const std::string& s, int32_t ttype) -> int32_t {
        const int32_t id = static_cast<int32_t>(vf.tokens.size());
        vf.tokens.push_back(s);
        vf.types.push_back(ttype);
        return id;
    };
    vf.pad_id      = add("<pad>", 3);
    vf.eos_id      = add("<eos>", 3);
    vf.bos_id      = add("<bos>", 3);
    vf.unk_id      = add("<unk>", 2);
    vf.turn_id     = add("<|turn>", 3);
    vf.turn_end_id = add("<turn|>", 3);
    vf.ch_id       = add("<|channel>", 3);
    vf.ch_end_id   = add("<channel|>", 3);
    vf.think_id    = add("<|think|>", 3);
    vf.call_id     = add("<|call:get_weather>", 3);
    vf.call_end_id = add("<call|>", 3);
    vf.tok_user    = add("user", 1);
    vf.tok_model   = add("model", 1);
    vf.tok_thought = add("thought", 1);
    vf.tok_hello   = add("\xE2\x96\x81hello", 1);
    vf.tok_world   = add("\xE2\x96\x81world", 1);
    vf.tok_nl      = add("<0x0A>", 6);
    add("hello", 1);
    add("world", 1);
    add("step", 1);
    add("alpha", 1);
    add("beta", 1);
    add("gamma", 1);
    for (int c = 32; c <= 126 && vf.tokens.size() < 64; ++c) {
        if (c == ' ') continue;
        std::string s(1, static_cast<char>(c));
        if (std::find(vf.tokens.begin(), vf.tokens.end(), s) == vf.tokens.end()) {
            add(s, 1);
        }
    }
    while (vf.tokens.size() < 64) add("t" + std::to_string(vf.tokens.size()), 1);
    return vf;
}

std::vector<uint8_t> build_dense_ple_gemma4_gguf(const Gemma4VocabFixture& vf) {
    // 4 layers: [SWA(hd=8), Global K=V(hd=16), SWA(hd=8), Global cross-KV-shared(hd=16)]
    constexpr int32_t kLayers      = 4;
    constexpr int32_t kDModel      = 16;
    constexpr int32_t kFfnDim      = 32;
    constexpr int32_t kHeads       = 2;
    constexpr int32_t kKvHeads     = 1;
    constexpr int32_t kHdSwa       = 8;
    constexpr int32_t kHdGlob      = 16;
    constexpr int32_t kPleDim      = 8;
    constexpr int32_t kVocab       = 64;

    uint32_t rng = 0x12345678u;
    auto rvec = [&](size_t n, float scale) {
        std::vector<float> v(n);
        for (size_t i = 0; i < n; ++i) {
            rng = rng * 1664525u + 1013904223u;
            v[i] = (static_cast<float>(rng >> 8) * (1.0f / 16777216.0f) - 0.5f) * scale;
        }
        return v;
    };
    auto ones = [&](size_t n, float val = 1.0f) { return std::vector<float>(n, val); };

    std::vector<GgufKvDef> kvs;
    auto add_str  = [&](const std::string& k, const std::string& v) { kvs.push_back({k, GgufKvDef::Str, v}); };
    auto add_u32  = [&](const std::string& k, uint32_t v) { kvs.push_back({k, GgufKvDef::U32, "", v}); };
    auto add_f32  = [&](const std::string& k, float v) { kvs.push_back({k, GgufKvDef::F32, "", 0u, v}); };
    auto add_barr = [&](const std::string& k, std::vector<bool> v) { kvs.push_back({k, GgufKvDef::BoolArr, "", 0u, 0.0f, std::move(v)}); };
    auto add_sarr = [&](const std::string& k, std::vector<std::string> v) { kvs.push_back({k, GgufKvDef::StrArr, "", 0u, 0.0f, {}, std::move(v)}); };
    auto add_iarr = [&](const std::string& k, std::vector<int32_t> v) { kvs.push_back({k, GgufKvDef::I32Arr, "", 0u, 0.0f, {}, {}, std::move(v)}); };

    add_str("general.architecture", "gemma4");
    add_u32("gemma4.block_count", kLayers);
    add_u32("gemma4.embedding_length", kDModel);
    add_iarr("gemma4.feed_forward_length", {16, kFfnDim, 16, kFfnDim});
    add_u32("gemma4.attention.head_count", kHeads);
    add_u32("gemma4.attention.head_count_kv", kKvHeads);
    add_u32("gemma4.attention.key_length", kHdGlob);
    add_u32("gemma4.attention.key_length_swa", kHdSwa);
    add_u32("gemma4.attention.sliding_window", 4u);
    add_u32("gemma4.attention.shared_kv_layers", 1u);
    add_barr("gemma4.attention.sliding_window_pattern", {true, false, true, false});
    add_f32("gemma4.attention.layer_norm_rms_epsilon", 1e-6f);
    add_f32("gemma4.attention.logit_softcapping", 50.0f);
    add_f32("gemma4.final_logit_softcapping", 30.0f);
    add_f32("gemma4.rope.freq_base", 1000000.0f);
    add_f32("gemma4.rope.freq_base_swa", 10000.0f);
    add_u32("gemma4.rope.dimension_count", kHdGlob);
    add_u32("gemma4.embedding_length_per_layer_input", kPleDim);

    add_str("tokenizer.ggml.model", "llama");
    add_u32("tokenizer.ggml.bos_token_id", static_cast<uint32_t>(vf.bos_id));
    add_u32("tokenizer.ggml.eos_token_id", static_cast<uint32_t>(vf.eos_id));
    add_u32("tokenizer.ggml.padding_token_id", static_cast<uint32_t>(vf.pad_id));
    add_u32("tokenizer.ggml.unknown_token_id", static_cast<uint32_t>(vf.unk_id));
    add_sarr("tokenizer.ggml.tokens", vf.tokens);
    add_iarr("tokenizer.ggml.token_type", vf.types);

    std::vector<GgufTensorDef> ts;
    ts.push_back({"token_embd.weight", {kDModel, kVocab}, rvec(kVocab * kDModel, 0.35f)});
    ts.push_back({"output_norm.weight", {kDModel}, ones(kDModel)});

    // Zero stop-token rows and set opposite non-zero rows for "alpha" (20) / "beta" (21)
    // so greedy decode never terminates early on a stop token during max_think_tokens tests.
    auto out_w = rvec(kVocab * kDModel, 0.25f);
    for (int32_t stop_id : {vf.pad_id, vf.eos_id, vf.turn_end_id, vf.ch_end_id}) {
        for (int32_t d = 0; d < kDModel; ++d) out_w[static_cast<size_t>(stop_id) * kDModel + d] = 0.0f;
    }
    for (int32_t d = 0; d < kDModel; ++d) {
        out_w[21u * kDModel + d] = -out_w[20u * kDModel + d];
    }
    ts.push_back({"output.weight", {kDModel, kVocab}, std::move(out_w)});

    // p-RoPE frequencies for global layers
    std::vector<float> rf(kHdGlob / 2);
    for (int32_t i = 0; i < kHdGlob / 2; ++i) rf[i] = 1.0f + 0.1f * static_cast<float>(i);
    ts.push_back({"rope_freqs.weight", {kHdGlob / 2}, std::move(rf)});

    // DirectToken PLE global tensors
    ts.push_back({"per_layer_model_proj.weight", {kDModel, kLayers * kPleDim}, rvec(kLayers * kPleDim * kDModel, 0.2f)});
    ts.push_back({"per_layer_proj_norm.weight", {kPleDim}, ones(kPleDim)});
    ts.push_back({"per_layer_token_embd.weight", {kLayers * kPleDim, kVocab}, rvec(kVocab * kLayers * kPleDim, 0.2f)});

    for (int32_t l = 0; l < kLayers; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        const bool is_swa = (l == 0 || l == 2);
        const int32_t hd  = is_swa ? kHdSwa : kHdGlob;
        const bool intra_kv = (l == 1); // Global layer 1: K=V (attn_k present, attn_v omitted)
        const bool cross_kv = (l == 3); // Global layer 3: cross-layer shared from layer 1 (no attn_k, no attn_v)

        ts.push_back({p + "attn_norm.weight", {kDModel}, ones(kDModel)});
        ts.push_back({p + "attn_q.weight", {kDModel, static_cast<uint64_t>(kHeads * hd)}, rvec(kHeads * hd * kDModel, 0.2f)});
        if (!cross_kv) {
            ts.push_back({p + "attn_k.weight", {kDModel, static_cast<uint64_t>(kKvHeads * hd)}, rvec(kKvHeads * hd * kDModel, 0.2f)});
            if (!intra_kv) {
                ts.push_back({p + "attn_v.weight", {kDModel, static_cast<uint64_t>(kKvHeads * hd)}, rvec(kKvHeads * hd * kDModel, 0.2f)});
            }
        }
        ts.push_back({p + "attn_output.weight", {static_cast<uint64_t>(kHeads * hd), kDModel}, rvec(kDModel * kHeads * hd, 0.2f)});
        ts.push_back({p + "attn_q_norm.weight", {static_cast<uint64_t>(hd)}, ones(hd)});
        if (!cross_kv) ts.push_back({p + "attn_k_norm.weight", {static_cast<uint64_t>(hd)}, ones(hd)});
        ts.push_back({p + "post_attention_norm.weight", {kDModel}, ones(kDModel, 0.9f)});

        const int32_t layer_ffn = (l == 0 || l == 2) ? 16 : kFfnDim;
        ts.push_back({p + "ffn_norm.weight", {kDModel}, ones(kDModel)});
        ts.push_back({p + "ffn_gate.weight", {kDModel, static_cast<uint64_t>(layer_ffn)}, rvec(static_cast<size_t>(layer_ffn) * kDModel, 0.2f)});
        ts.push_back({p + "ffn_up.weight", {kDModel, static_cast<uint64_t>(layer_ffn)}, rvec(static_cast<size_t>(layer_ffn) * kDModel, 0.2f)});
        ts.push_back({p + "ffn_down.weight", {static_cast<uint64_t>(layer_ffn), kDModel}, rvec(static_cast<size_t>(kDModel) * layer_ffn, 0.2f)});
        ts.push_back({p + "post_ffw_norm_1.weight", {kDModel}, ones(kDModel, 0.95f)});

        // Per-layer Direct PLE gate/proj/post_norm/output_scale
        ts.push_back({p + "inp_gate.weight", {kDModel, kPleDim}, rvec(kPleDim * kDModel, 0.2f)});
        ts.push_back({p + "proj.weight", {kPleDim, kDModel}, rvec(kDModel * kPleDim, 0.2f)});
        ts.push_back({p + "post_norm.weight", {kDModel}, ones(kDModel)});
        ts.push_back({p + "layer_output_scale.weight", {1}, {0.9f}});
    }

    return serialize_gguf_v3(kvs, ts);
}

std::vector<uint8_t> build_moe_26b_style_gemma4_gguf(const Gemma4VocabFixture& vf) {
    // 2 layers Dual Dense + MoE (8 experts, top_k=4, GeLU-GLU, ffn_gate_inp.scale, ffn_down_exps.scale)
    constexpr int32_t kLayers   = 2;
    constexpr int32_t kDModel   = 16;
    constexpr int32_t kFfnDim   = 24;
    constexpr int32_t kMoeFfn   = 16;
    constexpr int32_t kExperts  = 8;
    constexpr int32_t kTopK     = 4;
    constexpr int32_t kHeads    = 2;
    constexpr int32_t kKvHeads  = 1;
    constexpr int32_t kHd       = 8;
    constexpr int32_t kVocab    = 64;

    uint32_t rng = 0x87654321u;
    auto rvec = [&](size_t n, float scale) {
        std::vector<float> v(n);
        for (size_t i = 0; i < n; ++i) {
            rng = rng * 1664525u + 1013904223u;
            v[i] = (static_cast<float>(rng >> 8) * (1.0f / 16777216.0f) - 0.5f) * scale;
        }
        return v;
    };
    auto ones = [&](size_t n, float val = 1.0f) { return std::vector<float>(n, val); };

    std::vector<GgufKvDef> kvs;
    auto add_str  = [&](const std::string& k, const std::string& v) { kvs.push_back({k, GgufKvDef::Str, v}); };
    auto add_u32  = [&](const std::string& k, uint32_t v) { kvs.push_back({k, GgufKvDef::U32, "", v}); };
    auto add_f32  = [&](const std::string& k, float v) { kvs.push_back({k, GgufKvDef::F32, "", 0u, v}); };
    auto add_barr = [&](const std::string& k, std::vector<bool> v) { kvs.push_back({k, GgufKvDef::BoolArr, "", 0u, 0.0f, std::move(v)}); };
    auto add_sarr = [&](const std::string& k, std::vector<std::string> v) { kvs.push_back({k, GgufKvDef::StrArr, "", 0u, 0.0f, {}, std::move(v)}); };
    auto add_iarr = [&](const std::string& k, std::vector<int32_t> v) { kvs.push_back({k, GgufKvDef::I32Arr, "", 0u, 0.0f, {}, {}, std::move(v)}); };

    add_str("general.architecture", "gemma4");
    add_u32("gemma4.block_count", kLayers);
    add_u32("gemma4.embedding_length", kDModel);
    add_iarr("gemma4.feed_forward_length", {16, kFfnDim, 16, kFfnDim});
    add_u32("gemma4.expert_count", kExperts);
    add_u32("gemma4.expert_used_count", kTopK);
    add_u32("gemma4.expert_feed_forward_length", kMoeFfn);
    add_u32("gemma4.attention.head_count", kHeads);
    add_u32("gemma4.attention.head_count_kv", kKvHeads);
    add_u32("gemma4.attention.key_length", kHd);
    add_u32("gemma4.attention.key_length_swa", kHd);
    add_u32("gemma4.attention.sliding_window", 8u);
    add_barr("gemma4.attention.sliding_window_pattern", {true, false});
    add_f32("gemma4.attention.layer_norm_rms_epsilon", 1e-6f);
    add_f32("gemma4.attention.logit_softcapping", 50.0f);
    add_f32("gemma4.final_logit_softcapping", 30.0f);
    add_f32("gemma4.rope.freq_base", 1000000.0f);
    add_f32("gemma4.rope.freq_base_swa", 10000.0f);

    add_str("tokenizer.ggml.model", "llama");
    add_u32("tokenizer.ggml.bos_token_id", static_cast<uint32_t>(vf.bos_id));
    add_u32("tokenizer.ggml.eos_token_id", static_cast<uint32_t>(vf.eos_id));
    add_u32("tokenizer.ggml.padding_token_id", static_cast<uint32_t>(vf.pad_id));
    add_sarr("tokenizer.ggml.tokens", vf.tokens);
    add_iarr("tokenizer.ggml.token_type", vf.types);

    std::vector<GgufTensorDef> ts;
    ts.push_back({"token_embd.weight", {kDModel, kVocab}, rvec(kVocab * kDModel, 0.35f)});
    ts.push_back({"output_norm.weight", {kDModel}, ones(kDModel)});
    auto moe_out_w = rvec(kVocab * kDModel, 0.25f);
    for (int32_t stop_id : {vf.pad_id, vf.eos_id, vf.turn_end_id, vf.ch_end_id}) {
        for (int32_t d = 0; d < kDModel; ++d) moe_out_w[static_cast<size_t>(stop_id) * kDModel + d] = 0.0f;
    }
    for (int32_t d = 0; d < kDModel; ++d) moe_out_w[21u * kDModel + d] = -moe_out_w[20u * kDModel + d];
    ts.push_back({"output.weight", {kDModel, kVocab}, std::move(moe_out_w)});

    for (int32_t l = 0; l < kLayers; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        ts.push_back({p + "attn_norm.weight", {kDModel}, ones(kDModel)});
        ts.push_back({p + "attn_q.weight", {kDModel, kHeads * kHd}, rvec(kHeads * kHd * kDModel, 0.2f)});
        ts.push_back({p + "attn_k.weight", {kDModel, kKvHeads * kHd}, rvec(kKvHeads * kHd * kDModel, 0.2f)});
        ts.push_back({p + "attn_v.weight", {kDModel, kKvHeads * kHd}, rvec(kKvHeads * kHd * kDModel, 0.2f)});
        ts.push_back({p + "attn_output.weight", {kHeads * kHd, kDModel}, rvec(kDModel * kHeads * kHd, 0.2f)});
        ts.push_back({p + "attn_q_norm.weight", {kHd}, ones(kHd)});
        ts.push_back({p + "attn_k_norm.weight", {kHd}, ones(kHd)});

        // Dense FFN
        const int32_t layer_ffn = (l == 0 || l == 2) ? 16 : kFfnDim;
        ts.push_back({p + "ffn_norm.weight", {kDModel}, ones(kDModel)});
        ts.push_back({p + "ffn_gate.weight", {kDModel, static_cast<uint64_t>(layer_ffn)}, rvec(static_cast<size_t>(layer_ffn) * kDModel, 0.2f)});
        ts.push_back({p + "ffn_up.weight", {kDModel, static_cast<uint64_t>(layer_ffn)}, rvec(static_cast<size_t>(layer_ffn) * kDModel, 0.2f)});
        ts.push_back({p + "ffn_down.weight", {static_cast<uint64_t>(layer_ffn), kDModel}, rvec(static_cast<size_t>(kDModel) * layer_ffn, 0.2f)});
        ts.push_back({p + "post_ffw_norm_1.weight", {kDModel}, ones(kDModel, 0.9f)});

        // MoE FFN (Dual Dense + MoE)
        ts.push_back({p + "pre_ffw_norm_2.weight", {kDModel}, ones(kDModel)});
        ts.push_back({p + "ffn_gate_inp.weight", {kDModel, kExperts}, rvec(kExperts * kDModel, 0.3f)});
        ts.push_back({p + "ffn_gate_inp.scale", {kDModel}, ones(kDModel, 1.25f)});
        ts.push_back({p + "ffn_gate_inp.bias", {kExperts}, rvec(kExperts, 0.05f)});
        ts.push_back({p + "ffn_gate_up_exps.weight", {kDModel, 2 * kMoeFfn, kExperts},
                      rvec(kExperts * 2 * kMoeFfn * kDModel, 0.2f)});
        ts.push_back({p + "ffn_down_exps.weight", {kMoeFfn, kDModel, kExperts},
                      rvec(kExperts * kDModel * kMoeFfn, 0.2f)});
        std::vector<float> dsc(kExperts);
        for (int e = 0; e < kExperts; ++e) dsc[e] = 0.8f + 0.05f * static_cast<float>(e);
        ts.push_back({p + "ffn_down_exps.scale", {kExperts}, std::move(dsc)});
        ts.push_back({p + "post_ffw_norm_2.weight", {kDModel}, ones(kDModel, 0.95f)});
        ts.push_back({p + "post_ffw_norm.weight", {kDModel}, ones(kDModel)});
    }
    return serialize_gguf_v3(kvs, ts);
}

std::vector<uint8_t> build_q4_0_moe_gemma4_gguf(const Gemma4VocabFixture& vf) {
    // Q4_0 quantized Dual Dense + MoE Gemma 4 model (d_model=64, ffn=64, moe_ffn=32, heads=2, hd=32)
    // Exercises Q4_0 dense + Q4_0 MoE + intra-layer K=V on Metal 4 without CPU fallback.
    constexpr int32_t kLayers  = 2;
    constexpr int32_t kDModel  = 64;
    constexpr int32_t kFfnDim  = 64;
    constexpr int32_t kMoeFfn  = 32;
    constexpr int32_t kExperts = 8;
    constexpr int32_t kTopK    = 4;
    constexpr int32_t kHeads   = 2;
    constexpr int32_t kKvHeads = 1;
    constexpr int32_t kHd      = 32;
    constexpr int32_t kVocab   = 64;

    uint32_t rng = 0x40404040u;
    auto rvec = [&](size_t n, float scale) {
        std::vector<float> v(n);
        for (size_t i = 0; i < n; ++i) {
            rng = rng * 1664525u + 1013904223u;
            v[i] = (static_cast<float>(rng >> 8) * (1.0f / 16777216.0f) - 0.5f) * scale;
        }
        return v;
    };
    auto ones = [&](size_t n, float val = 1.0f) { return std::vector<float>(n, val); };
    auto make_q4_0 = [&](size_t rows, size_t cols) {
        const size_t nb32 = cols / 32u;
        std::vector<uint8_t> out(rows * nb32 * 18u, 0u);
        for (size_t r = 0; r < rows; ++r) {
            for (size_t b = 0; b < nb32; ++b) {
                uint8_t* blk = out.data() + (r * nb32 + b) * 18u;
                const uint16_t dh = 0x299Au; // ~0.0437f in fp16
                std::memcpy(blk, &dh, 2);
                for (size_t l = 0; l < 16u; ++l) {
                    rng = rng * 1664525u + 1013904223u;
                    blk[2 + l] = static_cast<uint8_t>((rng >> 16) & 0xFFu);
                }
            }
        }
        return out;
    };

    std::vector<GgufKvDef> kvs;
    auto add_str  = [&](const std::string& k, const std::string& v) { kvs.push_back({k, GgufKvDef::Str, v}); };
    auto add_u32  = [&](const std::string& k, uint32_t v) { kvs.push_back({k, GgufKvDef::U32, "", v}); };
    auto add_f32  = [&](const std::string& k, float v) { kvs.push_back({k, GgufKvDef::F32, "", 0u, v}); };
    auto add_barr = [&](const std::string& k, std::vector<bool> v) { kvs.push_back({k, GgufKvDef::BoolArr, "", 0u, 0.0f, std::move(v)}); };
    auto add_sarr = [&](const std::string& k, std::vector<std::string> v) { kvs.push_back({k, GgufKvDef::StrArr, "", 0u, 0.0f, {}, std::move(v)}); };
    auto add_iarr = [&](const std::string& k, std::vector<int32_t> v) { kvs.push_back({k, GgufKvDef::I32Arr, "", 0u, 0.0f, {}, {}, std::move(v)}); };

    add_str("general.architecture", "gemma4");
    add_u32("gemma4.block_count", kLayers);
    add_u32("gemma4.embedding_length", kDModel);
    add_u32("gemma4.feed_forward_length", kFfnDim);
    add_u32("gemma4.expert_count", kExperts);
    add_u32("gemma4.expert_used_count", kTopK);
    add_u32("gemma4.expert_feed_forward_length", kMoeFfn);
    add_u32("gemma4.attention.head_count", kHeads);
    add_u32("gemma4.attention.head_count_kv", kKvHeads);
    add_u32("gemma4.attention.key_length", kHd);
    add_u32("gemma4.attention.key_length_swa", kHd);
    add_u32("gemma4.attention.sliding_window", 8u);
    add_barr("gemma4.attention.sliding_window_pattern", {true, false});
    add_f32("gemma4.attention.layer_norm_rms_epsilon", 1e-6f);
    add_f32("gemma4.final_logit_softcapping", 30.0f);
    add_f32("gemma4.rope.freq_base", 1000000.0f);
    add_f32("gemma4.rope.freq_base_swa", 10000.0f);

    add_str("tokenizer.ggml.model", "llama");
    add_u32("tokenizer.ggml.bos_token_id", static_cast<uint32_t>(vf.bos_id));
    add_u32("tokenizer.ggml.eos_token_id", static_cast<uint32_t>(vf.eos_id));
    add_u32("tokenizer.ggml.padding_token_id", static_cast<uint32_t>(vf.pad_id));
    add_sarr("tokenizer.ggml.tokens", vf.tokens);
    add_iarr("tokenizer.ggml.token_type", vf.types);

    std::vector<GgufTensorDef> ts;
    ts.push_back({"token_embd.weight", {kDModel, kVocab}, {}, 2u, make_q4_0(kVocab, kDModel)});
    ts.push_back({"output_norm.weight", {kDModel}, ones(kDModel)});
    auto out_q40 = make_q4_0(kVocab, kDModel);
    for (int32_t stop_id : {vf.pad_id, vf.eos_id, vf.turn_end_id, vf.ch_end_id}) {
        std::memset(out_q40.data() + static_cast<size_t>(stop_id) * (kDModel / 32u) * 18u, 0, (kDModel / 32u) * 18u);
    }
    ts.push_back({"output.weight", {kDModel, kVocab}, {}, 2u, std::move(out_q40)});

    for (int32_t l = 0; l < kLayers; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        ts.push_back({p + "attn_norm.weight", {kDModel}, ones(kDModel)});
        ts.push_back({p + "attn_q.weight", {kDModel, kHeads * kHd}, {}, 2u, make_q4_0(kHeads * kHd, kDModel)});
        ts.push_back({p + "attn_k.weight", {kDModel, kKvHeads * kHd}, {}, 2u, make_q4_0(kKvHeads * kHd, kDModel)});
        if (l == 0) {
            ts.push_back({p + "attn_v.weight", {kDModel, kKvHeads * kHd}, {}, 2u, make_q4_0(kKvHeads * kHd, kDModel)});
        }
        ts.push_back({p + "attn_output.weight", {kHeads * kHd, kDModel}, {}, 2u, make_q4_0(kDModel, kHeads * kHd)});
        ts.push_back({p + "attn_q_norm.weight", {kHd}, ones(kHd)});
        ts.push_back({p + "attn_k_norm.weight", {kHd}, ones(kHd)});

        ts.push_back({p + "ffn_norm.weight", {kDModel}, ones(kDModel)});
        ts.push_back({p + "ffn_gate.weight", {kDModel, kFfnDim}, {}, 2u, make_q4_0(kFfnDim, kDModel)});
        ts.push_back({p + "ffn_up.weight", {kDModel, kFfnDim}, {}, 2u, make_q4_0(kFfnDim, kDModel)});
        ts.push_back({p + "ffn_down.weight", {kFfnDim, kDModel}, {}, 2u, make_q4_0(kDModel, kFfnDim)});
        ts.push_back({p + "post_ffw_norm_1.weight", {kDModel}, ones(kDModel, 0.9f)});

        ts.push_back({p + "pre_ffw_norm_2.weight", {kDModel}, ones(kDModel)});
        ts.push_back({p + "ffn_gate_inp.weight", {kDModel, kExperts}, rvec(kExperts * kDModel, 0.3f)});
        ts.push_back({p + "ffn_gate_inp.scale", {kDModel}, ones(kDModel, 1.25f)});
        ts.push_back({p + "ffn_gate_up_exps.weight", {kDModel, 2 * kMoeFfn, kExperts}, {}, 2u, make_q4_0(kExperts * 2 * kMoeFfn, kDModel)});
        ts.push_back({p + "ffn_down_exps.weight", {kMoeFfn, kDModel, kExperts}, {}, 2u, make_q4_0(kExperts * kDModel, kMoeFfn)});
        std::vector<float> dsc(kExperts);
        for (int e = 0; e < kExperts; ++e) dsc[e] = 0.8f + 0.05f * static_cast<float>(e);
        ts.push_back({p + "ffn_down_exps.scale", {kExperts}, std::move(dsc)});
        ts.push_back({p + "post_ffw_norm_2.weight", {kDModel}, ones(kDModel, 0.95f)});
        ts.push_back({p + "post_ffw_norm.weight", {kDModel}, ones(kDModel)});
    }
    return serialize_gguf_v3(kvs, ts);
}

// ============================================================================
// 1. Dense E2B/E4B (Direct PLE + Alternating SWA + K=V + Cross-KV + p-RoPE + DraftTree + C ABI)
// ============================================================================
void test_dense_ple_iswa_and_c_api() {
    std::printf("[test] 1. Gemma4Runner Dense E2B/E4B (Direct PLE, SWA/Global, K=V, shared_kv, p-RoPE, DraftTree, C ABI)...\n");

    const Gemma4VocabFixture vf = make_gemma4_vocab();
    const auto gguf_bytes = build_dense_ple_gemma4_gguf(vf);

    strix::Gemma4LoadOptions opts{};
    opts.force_cpu   = true;
    opts.max_seq_len = 64;
    opts.max_batch   = 16;

    strix::Gemma4Runner runner;
    std::string err;
    EXPECT_TRUE(runner.init_from_buffer(opts, gguf_bytes.data(), gguf_bytes.size(), &err),
                "init Dense PLE Gemma4Runner from buffer");

    const auto& cfg = runner.config();
    EXPECT_TRUE(cfg.n_layers == 4 && cfg.ple_dim == 8 && cfg.shared_kv_layers == 1,
                "Gemma4Config parsed n_layers, ple_dim, shared_kv_layers");
    EXPECT_TRUE(cfg.is_swa_layer[0] && !cfg.is_swa_layer[1] && cfg.is_swa_layer[2] && !cfg.is_swa_layer[3],
                "sliding_window_pattern parsed");
    EXPECT_TRUE(runner.weights().layers[1].is_intra_kv_shared, "layer 1 is intra-layer K=V");
    EXPECT_TRUE(runner.weights().layers[3].is_cross_kv_shared && runner.weights().layers[3].shared_kv_source_layer == 1,
                "layer 3 is cross-layer KV shared from layer 1");
    EXPECT_TRUE(cfg.ffn_dim == 32 &&
                runner.weights().layers[0].ffn_dim == 16 &&
                runner.weights().layers[1].ffn_dim == 32 &&
                runner.weights().layers[2].ffn_dim == 16 &&
                runner.weights().layers[3].ffn_dim == 32,
                "per-layer feed_forward_length I32Arr parsed (max into cfg.ffn_dim)");
    EXPECT_TRUE(runner.ple().is_direct_token_mode(), "DirectToken PLE active");

    // 1a. Phase 4 multimodal soft-token embedding prefill validates inputs & advances KV position
    std::string img_err;
    std::vector<float> dummy_img(static_cast<size_t>(cfg.d_model), 0.1f);
    EXPECT_TRUE(!runner.encode_image_tokens(nullptr, 1, 0, &img_err) && !img_err.empty(),
                "encode_image_tokens rejects null embeds");
    img_err.clear();
    EXPECT_TRUE(!runner.encode_image_tokens(dummy_img.data(), 0, 0, &img_err) && !img_err.empty(),
                "encode_image_tokens rejects zero n_tokens");
    img_err.clear();
    EXPECT_TRUE(runner.encode_image_tokens(dummy_img.data(), 1, 0, &img_err) && runner.current_pos() == 1,
                "encode_image_tokens prefills soft token and advances position");
    runner.reset();

    // 1b. Tokenizer turn/channel/tool round-trip
    const auto& tok = runner.tokenizer();
    EXPECT_TRUE(tok.is_gemma() && tok.has_gemma4_turns(), "tokenizer detects Gemma 4 turns");
    const std::string tmpl_nothink = tok.apply_chat_template({{"user", "hello"}}, true, false);
    EXPECT_TRUE(tmpl_nothink.find("<|turn>user\n") != std::string::npos &&
                tmpl_nothink.size() >= 13 &&
                tmpl_nothink.compare(tmpl_nothink.size() - 13, 13, "<|turn>model\n") == 0 &&
                tmpl_nothink.find("<|think|>") == std::string::npos &&
                tmpl_nothink.find("<|channel>thought") == std::string::npos,
                "apply_chat_template suppress thinking matches official Gemma 4 (<|turn>model\\n without <|think|> or synthetic channel)");
    const std::string tmpl_think = tok.apply_chat_template({{"user", "hello"}}, true, true);
    EXPECT_TRUE(tmpl_think.find("<|think|>\n") != std::string::npos &&
                tmpl_think.rfind("<|channel>thought\n") != std::string::npos &&
                tmpl_think.find("<channel|>") == std::string::npos,
                "apply_chat_template enable_thinking emits <|think|> and opens thought channel");
    const std::vector<int32_t> sp_ids = tok.encode("<|turn>model\n<|channel>thought<channel|><|think|><|call:get_weather><call|>", true);
    EXPECT_TRUE(!sp_ids.empty(), "Gemma 4 turn/channel/tool tokens encode non-empty");
    const std::string sp_dec = tok.decode(sp_ids, false);
    EXPECT_TRUE(sp_dec.find("<|turn>") != std::string::npos &&
                sp_dec.find("<|channel>") != std::string::npos &&
                sp_dec.find("<channel|>") != std::string::npos &&
                sp_dec.find("<|think|>") != std::string::npos &&
                sp_dec.find("<|call:get_weather>") != std::string::npos,
                "Gemma 4 special/tool tokens decode cleanly");

    // 1c. Prefill vs sequential forward_single parity (including SWA wrap beyond sliding_window=4)
    const int32_t prompt[6] = {vf.bos_id, vf.turn_id, vf.tok_user, vf.tok_hello, vf.tok_world, vf.turn_end_id};
    std::vector<float> prefill_logits(cfg.vocab_size, 0.0f);
    EXPECT_TRUE(runner.prefill(prompt, 6, 0, prefill_logits.data(), true), "prefill 6 tokens");

    strix::Gemma4Runner runner_seq;
    EXPECT_TRUE(runner_seq.init_from_buffer(opts, gguf_bytes.data(), gguf_bytes.size(), &err), "init seq runner");
    std::vector<float> seq_logits(cfg.vocab_size, 0.0f);
    for (int32_t p = 0; p < 6; ++p) {
        EXPECT_TRUE(runner_seq.forward_single(prompt[p], p, seq_logits.data(), p == 5) >= 0, "forward_single");
    }
    float max_prefill_diff = 0.0f;
    for (int32_t v = 0; v < cfg.vocab_size; ++v) {
        max_prefill_diff = std::max(max_prefill_diff, std::fabs(prefill_logits[v] - seq_logits[v]));
    }
    EXPECT_TRUE(max_prefill_diff <= 1e-3f, "Gemma4Runner prefill matches sequential forward_single <= 1e-3");
    EXPECT_TRUE(cosine_sim(prefill_logits.data(), seq_logits.data(), cfg.vocab_size) >= 0.9999,
                "prefill vs sequential cosine >= 0.9999");

    // 1d. DraftTree forward_verify_tree + commit_verify_path parity vs sequential decode
    strix::DraftTree tree{};
    tree.num_nodes = 5;
    // Branching: 0 -> {1, 2}, 1 -> {3}, 2 -> {4}
    tree.token_ids[0] = vf.tok_model; tree.parent_idx[0] = -1;
    tree.token_ids[1] = vf.tok_hello; tree.parent_idx[1] = 0;
    tree.token_ids[2] = vf.tok_world; tree.parent_idx[2] = 0;
    tree.token_ids[3] = vf.tok_nl;    tree.parent_idx[3] = 1;
    tree.token_ids[4] = vf.tok_thought; tree.parent_idx[4] = 2;
    EXPECT_TRUE(tree.rebuild_masks(), "build 5-node Gemma4 verify tree");
    EXPECT_TRUE(runner.forward_verify_tree(tree, 6, true), "forward_verify_tree");

    // Compare branch 0 -> 2 -> 4 against runner_seq advancing tokens [0, 2, 4] at pos [6, 7, 8]
    const int32_t branch[3] = {0, 2, 4};
    std::vector<float> branch_ref(cfg.vocab_size, 0.0f);
    for (int i = 0; i < 3; ++i) {
        EXPECT_TRUE(runner_seq.forward_single(tree.token_ids[branch[i]], 6 + i, branch_ref.data(), i == 2) >= 0,
                    "seq branch decode");
    }
    const float* verify_node4 = runner.logits_buffer().data() + 4 * cfg.vocab_size;
    float max_tree_diff = 0.0f;
    for (int32_t v = 0; v < cfg.vocab_size; ++v) {
        max_tree_diff = std::max(max_tree_diff, std::fabs(verify_node4[v] - branch_ref[v]));
    }
    EXPECT_TRUE(max_tree_diff <= 1e-3f, "DraftTree verify branch logits match sequential decode <= 1e-3");

    // Commit branch [0, 2, 4] and verify next token at pos 9 matches!
    EXPECT_TRUE(runner.commit_verify_path(branch, 3, 6), "commit_verify_path");
    std::vector<float> after_commit(cfg.vocab_size), after_seq(cfg.vocab_size);
    const int32_t g1 = runner.forward_single(vf.tok_hello, 9, after_commit.data(), true);
    const int32_t g2 = runner_seq.forward_single(vf.tok_hello, 9, after_seq.data(), true);
    EXPECT_TRUE(g1 >= 0 && g1 == g2, "post-commit next token matches sequential decode");

    // 1e. Thinking suppression (enable_thinking == 0) and max_think_tokens budget cutoff
    {
        const std::vector<int32_t> open_prompt = tok.encode(
            "<bos><|turn>user\nhi<turn|>\n<|turn>model\n<|channel>thought\n", true);
        strix_gen_params_t gp{};
        gp.max_tokens       = 10;
        gp.temperature      = 0.0f;
        gp.top_k            = 1;
        gp.enable_thinking  = 1;
        gp.max_think_tokens = 3;

        std::string gen_text;
        auto cb = [](int32_t, const char* piece, void* ud) -> int {
            if (piece) *static_cast<std::string*>(ud) += piece;
            return 0;
        };
        const int32_t ng = runner.generate(open_prompt.data(), static_cast<int32_t>(open_prompt.size()), gp, cb, &gen_text, nullptr);
        EXPECT_TRUE(ng >= 4, "max_think_tokens test generated tokens");
        EXPECT_TRUE(gen_text.find("<channel|>") != std::string::npos,
                    "max_think_tokens budget cutoff emits <channel|>");

        // enable_thinking == 0 closes an open thought channel cleanly
        gp.enable_thinking  = 0;
        gp.max_think_tokens = 0;
        gen_text.clear();
        strix_metrics_t met_open{};
        const auto close_ch_toks = tok.encode("<channel|>", true);
        const int32_t ng_off = runner.generate(open_prompt.data(), static_cast<int32_t>(open_prompt.size()), gp, cb, &gen_text, &met_open);
        EXPECT_TRUE(ng_off > 0, "enable_thinking == 0 generates cleanly on open thought prompt");
        EXPECT_TRUE(met_open.prompt_tokens == static_cast<int32_t>(open_prompt.size() + close_ch_toks.size()),
                    "enable_thinking == 0 appends <channel|> to close open thought prompt");
        EXPECT_TRUE(gen_text.find("<|channel>thought") == std::string::npos &&
                    gen_text.find("<|think|>") == std::string::npos,
                    "enable_thinking == 0 open-thought continuation does not open reasoning");

        // Regression check for official Gemma 4 effort=off (`<|turn>model\n` suffix):
        // enable_thinking == 0 must preserve `<|turn>model\n` without injecting a synthetic
        // `<|channel>thought\n<channel|>` suffix (which triggers thought-chain leakage on E4B).
        const std::vector<int32_t> model_prompt = tok.encode(
            "<bos><|turn>user\nhi<turn|>\n<|turn>model\n", true);
        gen_text.clear();
        strix_metrics_t met_model{};
        const int32_t ng_model = runner.generate(model_prompt.data(), static_cast<int32_t>(model_prompt.size()), gp, cb, &gen_text, &met_model);
        EXPECT_TRUE(ng_model > 0, "enable_thinking == 0 generates cleanly on <|turn>model\\n prompt");
        EXPECT_TRUE(met_model.prompt_tokens == static_cast<int32_t>(model_prompt.size()),
                    "enable_thinking == 0 preserves <|turn>model\\n without synthetic <|channel>thought\\n<channel|> injection");
        EXPECT_TRUE(gen_text.find("<|channel>thought") == std::string::npos &&
                    gen_text.find("<|think|>") == std::string::npos,
                    "enable_thinking == 0 <|turn>model\\n output does not open reasoning");
    }

    // 1f. C ABI v3 dynamic load check (when glacier_strix shared lib is present alongside test binary)
    {
        const fs::path gguf_file = make_temp_path("strix_gemma4_cabi");
        TempFileGuard file_guard(gguf_file);
        {
            std::ofstream ofs(gguf_file, std::ios::binary | std::ios::trunc);
            ofs.write(reinterpret_cast<const char*>(gguf_bytes.data()), static_cast<std::streamsize>(gguf_bytes.size()));
        }

#ifdef _WIN32
        HMODULE mod = ::LoadLibraryA("glacier_strix.dll");
        auto load_sym = [&](const char* name) { return ::GetProcAddress(mod, name); };
#else
        void* mod = ::dlopen("libglacier_strix.so", RTLD_LAZY);
        if (!mod) mod = ::dlopen("libglacier_strix.dylib", RTLD_LAZY);
        auto load_sym = [&](const char* name) { return ::dlsym(mod, name); };
#endif
        if (mod) {
            using fn_abi_t     = int32_t (*)();
            using fn_def_lp_t  = void (*)(strix_load_params_t*);
            using fn_def_gp_t  = void (*)(strix_gen_params_t*);
            using fn_load_t    = strix_engine_t* (*)(const strix_load_params_t*, char*, size_t);
            using fn_free_t    = void (*)(strix_engine_t*);
            using fn_prefill_t = int32_t (*)(strix_engine_t*, const int32_t*, int32_t, int32_t, float*);
            using fn_step_t    = int32_t (*)(strix_engine_t*, int32_t, int32_t, const strix_gen_params_t*, int32_t*, int32_t, float*);
            using fn_gen_t     = int32_t (*)(strix_engine_t*, const int32_t*, int32_t, const strix_gen_params_t*, strix_token_cb_t, void*, strix_metrics_t*);

            auto p_abi  = reinterpret_cast<fn_abi_t>(load_sym("strix_abi_version"));
            auto p_dlp  = reinterpret_cast<fn_def_lp_t>(load_sym("strix_default_load_params"));
            auto p_dgp  = reinterpret_cast<fn_def_gp_t>(load_sym("strix_default_gen_params"));
            auto p_load = reinterpret_cast<fn_load_t>(load_sym("strix_load"));
            auto p_free = reinterpret_cast<fn_free_t>(load_sym("strix_free"));
            auto p_pre  = reinterpret_cast<fn_prefill_t>(load_sym("strix_prefill"));
            auto p_step = reinterpret_cast<fn_step_t>(load_sym("strix_step"));
            auto p_gen  = reinterpret_cast<fn_gen_t>(load_sym("strix_generate"));

            EXPECT_TRUE(p_abi && p_abi() == STRIX_ABI_VERSION, "C ABI reports STRIX_ABI_VERSION == 3");
            strix_load_params_t lp{};
            p_dlp(&lp);
            const std::string gpath = gguf_file.string();
            lp.model_gguf_path = gpath.c_str();
            lp.max_seq_len     = 64;
            lp.max_batch       = 16;
            char cerr[512]{};
            strix_engine_t* eng = p_load(&lp, cerr, sizeof(cerr));
            EXPECT_TRUE(eng != nullptr, "strix_load loads Gemma 4 GGUF via C ABI v3");
            if (eng) {
                std::vector<float> cl(cfg.vocab_size, 0.0f);
                EXPECT_TRUE(p_pre(eng, prompt, 6, 0, cl.data()) == 0, "strix_prefill Gemma 4 succeeds");
                float max_cabi_diff = 0.0f;
                for (int32_t v = 0; v < cfg.vocab_size; ++v) {
                    max_cabi_diff = std::max(max_cabi_diff, std::fabs(cl[v] - prefill_logits[v]));
                }
                EXPECT_TRUE(max_cabi_diff <= 1e-3f, "C ABI strix_prefill matches C++ Gemma4Runner <= 1e-3");

                strix_gen_params_t gp{};
                p_dgp(&gp);
                gp.max_tokens = 4;
                int32_t out_toks[4]{};
                EXPECT_TRUE(p_step(eng, vf.tok_model, 6, &gp, out_toks, 4, nullptr) >= 1, "strix_step Gemma 4 succeeds");

                strix_metrics_t met{};
                EXPECT_TRUE(p_gen(eng, prompt, 6, &gp, nullptr, nullptr, &met) >= 0, "strix_generate Gemma 4 succeeds");

                // Verify additive multimodal C ABI exports on live Gemma 4 engine
                using fn_pe_t  = int32_t (*)(strix_engine_t*, const float*, int32_t, int32_t, float*);
                using fn_img_t = int32_t (*)(strix_engine_t*, const float*, int32_t, int32_t);
                using fn_aud_t = int32_t (*)(strix_engine_t*, const float*, int32_t, int32_t);
                using fn_rst_t = void (*)(strix_engine_t*);
                auto p_pe  = reinterpret_cast<fn_pe_t>(load_sym("strix_prefill_embeddings"));
                auto p_img = reinterpret_cast<fn_img_t>(load_sym("strix_encode_image_tokens"));
                auto p_aud = reinterpret_cast<fn_aud_t>(load_sym("strix_encode_audio_tokens"));
                auto p_rst = reinterpret_cast<fn_rst_t>(load_sym("strix_reset"));
                EXPECT_TRUE(p_pe && p_img && p_aud && p_rst, "multimodal C ABI symbols exported");
                if (p_pe && p_img && p_aud && p_rst) {
                    p_rst(eng);
                    std::vector<float> emb(static_cast<size_t>(cfg.d_model), 0.05f);
                    std::vector<float> mlog(static_cast<size_t>(cfg.vocab_size), 0.0f);
                    EXPECT_TRUE(p_pe(eng, nullptr, 1, 0, nullptr) == -1, "strix_prefill_embeddings rejects null embeds");
                    EXPECT_TRUE(p_img(eng, nullptr, 1, 0) == -1, "strix_encode_image_tokens rejects null");
                    EXPECT_TRUE(p_aud(eng, nullptr, 1, 0) == -1, "strix_encode_audio_tokens rejects null");
                    EXPECT_TRUE(p_pe(eng, emb.data(), 1, 0, mlog.data()) == 0, "strix_prefill_embeddings succeeds");
                    EXPECT_TRUE(p_img(eng, emb.data(), 1, 1) == 0, "strix_encode_image_tokens succeeds");
                    EXPECT_TRUE(p_aud(eng, emb.data(), 1, 2) == 0, "strix_encode_audio_tokens succeeds");
                }
                p_free(eng);
            }
#ifdef _WIN32
            ::FreeLibrary(mod);
#else
            ::dlclose(mod);
#endif
        }
    }
}

// ============================================================================
// 2. MoE 26B-A4B (Dual Dense+MoE FFN + Tier 0/1/2 Eviction Parity)
// ============================================================================
void test_moe_dual_ffn_and_eviction_parity() {
    std::printf("[test] 2. Gemma4Runner MoE 26B-A4B (Dual Dense+MoE GeLU-GLU & ExpertMemoryManager eviction parity)...\n");

    const Gemma4VocabFixture vf = make_gemma4_vocab();
    const auto gguf_bytes = build_moe_26b_style_gemma4_gguf(vf);

    strix::Gemma4LoadOptions opts_res{};
    opts_res.force_cpu             = true;
    opts_res.max_seq_len           = 64;
    opts_res.max_batch             = 16;
    opts_res.vram_expert_budget_mb = 64u;
    opts_res.arena_budget_mb       = 64u;

    strix::Gemma4Runner runner_res;
    std::string err;
    EXPECT_TRUE(runner_res.init_from_buffer(opts_res, gguf_bytes.data(), gguf_bytes.size(), &err),
                "init resident MoE Gemma4Runner");
    EXPECT_TRUE(runner_res.config().n_experts == 8 && runner_res.config().top_k == 4,
                "MoE Gemma4Config parsed n_experts=8, top_k=4");

    // Constrained eviction configuration (forces CPU/Tier 1 + fallback routing across tail layers)
    strix::Gemma4LoadOptions opts_evict{};
    opts_evict.force_cpu             = true;
    opts_evict.max_seq_len           = 64;
    opts_evict.max_batch             = 16;
    opts_evict.vram_expert_budget_mb = 0u;
    opts_evict.arena_budget_mb       = 1u;
    opts_evict.moe_cpu_layers        = 1;

    strix::Gemma4Runner runner_evict;
    EXPECT_TRUE(runner_evict.init_from_buffer(opts_evict, gguf_bytes.data(), gguf_bytes.size(), &err),
                "init constrained-eviction MoE Gemma4Runner");

    const int32_t prompt[4] = {vf.bos_id, vf.turn_id, vf.tok_user, vf.tok_hello};
    const int32_t vocab = runner_res.config().vocab_size;
    std::vector<float> l_res(vocab), l_ev(vocab);
    EXPECT_TRUE(runner_res.prefill(prompt, 4, 0, l_res.data(), true), "MoE resident prefill");
    EXPECT_TRUE(runner_evict.prefill(prompt, 4, 0, l_ev.data(), true), "MoE evicted prefill");

    float max_diff = 0.0f;
    for (int32_t v = 0; v < vocab; ++v) max_diff = std::max(max_diff, std::fabs(l_res[v] - l_ev[v]));
    EXPECT_TRUE(max_diff <= 1e-4f, "MoE prefill logits match between resident and constrained-eviction <= 1e-4");

    strix_gen_params_t gp{};
    gp.max_tokens  = 12;
    gp.temperature = 0.0f;
    gp.top_k       = 1;
    std::vector<int32_t> toks_res, toks_ev;
    auto cb = [](int32_t tok, const char*, void* ud) -> int {
        static_cast<std::vector<int32_t>*>(ud)->push_back(tok);
        return 0;
    };
    runner_res.generate(prompt, 4, gp, cb, &toks_res, nullptr);
    runner_evict.generate(prompt, 4, gp, cb, &toks_ev, nullptr);
    EXPECT_TRUE(toks_res.size() == 12u && toks_res == toks_ev,
                "exact 12-token greedy parity under constrained Tier 0/1 MoE eviction");
}

#if STRIX_HAS_VULKAN
// ============================================================================
// 3. Vulkan GPU vs CPU Forward Parity (Dense+PLE+SWA/Global+K=V & Dual MoE)
// ============================================================================
void test_vulkan_vs_cpu_parity() {
    std::printf("[test] 3. Gemma4Runner Vulkan GPU vs CPU Parity (Dense+PLE & Dual Dense+MoE)...\n");

    {
        strix::VkRuntime probe;
        std::string vk_err;
        if (!probe.init(0, &vk_err)) {
            std::printf("[skip] 3. Vulkan device unavailable (%s).\n", vk_err.c_str());
            return;
        }
    }

    const Gemma4VocabFixture vf = make_gemma4_vocab();
    auto check_case = [&](const char* label, const std::vector<uint8_t>& gguf_bytes, bool test_tree) {
        strix::Gemma4LoadOptions opts_cpu{};
        opts_cpu.force_cpu             = true;
        opts_cpu.max_seq_len           = 64;
        opts_cpu.max_batch             = 16;
        opts_cpu.vram_expert_budget_mb = 64u;
        opts_cpu.arena_budget_mb       = 64u;

        strix::Gemma4LoadOptions opts_vk = opts_cpu;
        opts_vk.force_cpu  = false;
        opts_vk.shader_dir = STRIX_DEFAULT_SHADER_DIR;

        strix::Gemma4Runner cpu, vk;
        std::string err;
        EXPECT_TRUE(cpu.init_from_buffer(opts_cpu, gguf_bytes.data(), gguf_bytes.size(), &err),
                    (std::string(label) + " CPU init").c_str());
        EXPECT_TRUE(vk.init_from_buffer(opts_vk, gguf_bytes.data(), gguf_bytes.size(), &err),
                    (std::string(label) + " Vulkan init").c_str());
        EXPECT_TRUE(vk.has_vulkan(), (std::string(label) + " vk.has_vulkan() == true").c_str());
        EXPECT_TRUE(std::strcmp(vk.execution_backend(), "Vulkan") == 0,
                    (std::string(label) + " execution_backend() == \"Vulkan\"").c_str());
        if (!vk.has_vulkan()) return;

        const int32_t prompt[6] = {vf.bos_id, vf.turn_id, vf.tok_user, vf.tok_hello, vf.turn_end_id, vf.turn_id};
        const int32_t vocab = cpu.config().vocab_size;
        std::vector<float> lc(vocab), lv(vocab);
        EXPECT_TRUE(cpu.prefill(prompt, 6, 0, lc.data(), true), (std::string(label) + " CPU prefill").c_str());
        EXPECT_TRUE(vk.prefill(prompt, 6, 0, lv.data(), true), (std::string(label) + " VK prefill").c_str());

        float max_diff = 0.0f;
        for (int32_t v = 0; v < vocab; ++v) max_diff = std::max(max_diff, std::fabs(lc[v] - lv[v]));
        const double cos = cosine_sim(lc.data(), lv.data(), static_cast<size_t>(vocab));
        std::printf("  [%s] prefill max_diff=%.3e cos=%.6f\n", label, max_diff, cos);
        EXPECT_TRUE(max_diff <= 1e-3f && cos >= 0.9999,
                    (std::string(label) + " prefill GPU vs CPU parity <= 1e-3 / cos >= 0.9999").c_str());

        if (test_tree) {
            strix::DraftTree tree{};
            tree.num_nodes = 5;
            tree.token_ids[0] = vf.tok_model; tree.parent_idx[0] = -1; tree.depth[0] = 0;
            tree.token_ids[1] = 20;           tree.parent_idx[1] = 0;  tree.depth[1] = 1;
            tree.token_ids[2] = 21;           tree.parent_idx[2] = 0;  tree.depth[2] = 1;
            tree.token_ids[3] = 22;           tree.parent_idx[3] = 1;  tree.depth[3] = 2;
            tree.token_ids[4] = 23;           tree.parent_idx[4] = 2;  tree.depth[4] = 2;
            tree.rebuild_masks();

            EXPECT_TRUE(cpu.forward_verify_tree(tree, 6, true), (std::string(label) + " CPU verify_tree").c_str());
            EXPECT_TRUE(vk.forward_verify_tree(tree, 6, true), (std::string(label) + " VK verify_tree").c_str());
            float tree_max_diff = 0.0f;
            for (int32_t n = 0; n < tree.num_nodes; ++n) {
                for (int32_t v = 0; v < vocab; ++v) {
                    const size_t idx = static_cast<size_t>(n) * vocab + v;
                    tree_max_diff = std::max(tree_max_diff, std::fabs(cpu.logits_buffer()[idx] - vk.logits_buffer()[idx]));
                }
            }
            std::printf("  [%s] DraftTree verify max_diff=%.3e\n", label, tree_max_diff);
            EXPECT_TRUE(tree_max_diff <= 1e-3f,
                        (std::string(label) + " DraftTree verify GPU vs CPU parity <= 1e-3").c_str());

            const int32_t accept[3] = {0, 2, 4};
            EXPECT_TRUE(cpu.commit_verify_path(accept, 3, 6), (std::string(label) + " CPU commit_verify_path").c_str());
            EXPECT_TRUE(vk.commit_verify_path(accept, 3, 6), (std::string(label) + " VK commit_verify_path").c_str());

            const int32_t g_cpu = cpu.forward_single(24, 9, lc.data(), true);
            const int32_t g_vk  = vk.forward_single(24, 9, lv.data(), true);
            float post_diff = 0.0f;
            for (int32_t v = 0; v < vocab; ++v) post_diff = std::max(post_diff, std::fabs(lc[v] - lv[v]));
            std::printf("  [%s] post-commit decode max_diff=%.3e greedy cpu=%d vk=%d\n", label, post_diff, g_cpu, g_vk);
            EXPECT_TRUE(post_diff <= 1e-3f && g_cpu == g_vk,
                        (std::string(label) + " post-commit decode GPU vs CPU parity <= 1e-3").c_str());
        }

        // 8-token greedy decode parity
        strix_gen_params_t gp{};
        gp.max_tokens  = 8;
        gp.temperature = 0.0f;
        gp.top_k       = 1;
        std::vector<int32_t> tc, tv;
        auto cb = [](int32_t tok, const char*, void* ud) -> int {
            static_cast<std::vector<int32_t>*>(ud)->push_back(tok);
            return 0;
        };
        cpu.generate(prompt, 6, gp, cb, &tc, nullptr);
        vk.generate(prompt, 6, gp, cb, &tv, nullptr);
        EXPECT_TRUE(tc == tv && !tc.empty(),
                    (std::string(label) + " 8-token greedy decode GPU == CPU").c_str());
    };

    check_case("Dense+PLE+SWA/Global+K=V+shared_kv", build_dense_ple_gemma4_gguf(vf), true);
    check_case("MoE-26B-A4B-DualFFN", build_moe_26b_style_gemma4_gguf(vf), true);

    // 3b. Direct-GPU Q4_0 MoE parity (gemv_q4_0.comp + gemma4_moe_q4_0.comp, zero CPU-GPU syncs)
    {
        const auto q40_bytes = build_q4_0_moe_gemma4_gguf(vf);
        strix::Gemma4LoadOptions opts_cpu{};
        opts_cpu.force_cpu   = true;
        opts_cpu.max_seq_len = 64;
        opts_cpu.max_batch   = 16;

        strix::Gemma4LoadOptions opts_vk = opts_cpu;
        opts_vk.force_cpu             = false;
        opts_vk.shader_dir            = STRIX_DEFAULT_SHADER_DIR;
        opts_vk.vram_expert_budget_mb = 0u;
        opts_vk.use_fp16_kv           = true;

        strix::Gemma4Runner cpu, vk;
        std::string err;
        EXPECT_TRUE(cpu.init_from_buffer(opts_cpu, q40_bytes.data(), q40_bytes.size(), &err), "Q4_0 MoE CPU init");
        EXPECT_TRUE(vk.init_from_buffer(opts_vk, q40_bytes.data(), q40_bytes.size(), &err), "Q4_0 MoE Vulkan init");
        EXPECT_TRUE(vk.has_vulkan(), "Q4_0 MoE vk.has_vulkan() == true");
        EXPECT_TRUE(vk.has_vulkan_direct_moe(), "Q4_0 MoE vk.has_vulkan_direct_moe() == true");
        const auto kvs = vk.kv_memory_stats();
        EXPECT_TRUE(kvs.kv_fp16 && kvs.host_kv_released && kvs.savings_pct() >= 50.0,
                    "Q4_0 MoE Vulkan FP16 SWA KV active, host KV freed, >=50% savings");
        if (vk.has_vulkan()) {
            const int32_t prompt[6] = {vf.bos_id, vf.turn_id, vf.tok_user, vf.tok_hello, vf.turn_end_id, vf.turn_id};
            const int32_t vocab = cpu.config().vocab_size;
            std::vector<float> lc(vocab), lv(vocab);
            EXPECT_TRUE(cpu.prefill(prompt, 6, 0, lc.data(), true), "Q4_0 MoE CPU prefill");
            EXPECT_TRUE(vk.prefill(prompt, 6, 0, lv.data(), true), "Q4_0 MoE VK prefill");
            const double cos = cosine_sim(lc.data(), lv.data(), static_cast<size_t>(vocab));
            std::printf("  [Q4_0-MoE-DirectGPU+FP16KV] prefill cos=%.6f kv_savings=%.1f%%\n", cos, kvs.savings_pct());
            EXPECT_TRUE(cos >= 0.9995, "Q4_0 MoE Direct-GPU + FP16 KV prefill cos >= 0.9995");

            strix_gen_params_t gp{};
            gp.max_tokens  = 10;
            gp.temperature = 0.0f;
            gp.top_k       = 1;
            std::vector<int32_t> tc, tv;
            auto cb = [](int32_t tok, const char*, void* ud) -> int {
                static_cast<std::vector<int32_t>*>(ud)->push_back(tok);
                return 0;
            };
            cpu.generate(prompt, 6, gp, cb, &tc, nullptr);
            vk.generate(prompt, 6, gp, cb, &tv, nullptr);
            EXPECT_TRUE(tc == tv && tc.size() == 10u,
                        "Q4_0 MoE Direct-GPU + FP16 SWA KV 10-token greedy parity past SWA wraparound");
        }
    }
}
#endif

#if STRIX_HAS_METAL && defined(__APPLE__)
// ============================================================================
// 4. Apple Metal 4 GPU vs CPU Forward Parity (Dense+PLE & Dual Dense+MoE)
// ============================================================================
void test_metal_vs_cpu_parity() {
    std::printf("[test] 4. Gemma4Runner Metal 4 GPU vs CPU Parity (Dense+PLE & Dual Dense+MoE)...\n");
    if (!strix::MetalRuntime::is_available()) {
        std::printf("[skip] 4. Metal runtime unavailable.\n");
        return;
    }

    const Gemma4VocabFixture vf = make_gemma4_vocab();
    auto check_case = [&](const char* label, const std::vector<uint8_t>& gguf_bytes) {
        strix::Gemma4LoadOptions opts_cpu{};
        opts_cpu.force_cpu             = true;
        opts_cpu.max_seq_len           = 64;
        opts_cpu.max_batch             = 16;
        opts_cpu.vram_expert_budget_mb = 64u;
        opts_cpu.arena_budget_mb       = 64u;

        strix::Gemma4LoadOptions opts_mtl = opts_cpu;
        opts_mtl.force_cpu = false;

        strix::Gemma4Runner cpu, mtl;
        std::string err;
        EXPECT_TRUE(cpu.init_from_buffer(opts_cpu, gguf_bytes.data(), gguf_bytes.size(), &err),
                    (std::string(label) + " CPU init").c_str());
        EXPECT_TRUE(mtl.init_from_buffer(opts_mtl, gguf_bytes.data(), gguf_bytes.size(), &err),
                    (std::string(label) + " Metal init").c_str());
        EXPECT_TRUE(mtl.has_metal(), (std::string(label) + " mtl.has_metal() == true").c_str());
        EXPECT_TRUE(std::strcmp(mtl.execution_backend(), "Metal") == 0,
                    (std::string(label) + " execution_backend() == \"Metal\"").c_str());
        if (!mtl.has_metal()) return;

        const int32_t prompt[6] = {vf.bos_id, vf.turn_id, vf.tok_user, vf.tok_hello, vf.turn_end_id, vf.turn_id};
        const int32_t vocab = cpu.config().vocab_size;
        std::vector<float> lc(vocab), lm(vocab);
        EXPECT_TRUE(cpu.prefill(prompt, 6, 0, lc.data(), true), (std::string(label) + " CPU prefill").c_str());
        EXPECT_TRUE(mtl.prefill(prompt, 6, 0, lm.data(), true), (std::string(label) + " Metal prefill").c_str());

        float max_diff = 0.0f;
        for (int32_t v = 0; v < vocab; ++v) max_diff = std::max(max_diff, std::fabs(lc[v] - lm[v]));
        const double cos = cosine_sim(lc.data(), lm.data(), static_cast<size_t>(vocab));
        std::printf("  [%s] prefill max_diff=%.3e cos=%.6f\n", label, max_diff, cos);
        EXPECT_TRUE(max_diff <= 1e-3f && cos >= 0.9999,
                    (std::string(label) + " prefill Metal vs CPU parity").c_str());

        strix::DraftTree tree{};
        tree.num_nodes = 5;
        tree.token_ids[0] = vf.tok_model; tree.parent_idx[0] = -1; tree.depth[0] = 0;
        tree.token_ids[1] = 20;           tree.parent_idx[1] = 0;  tree.depth[1] = 1;
        tree.token_ids[2] = 21;           tree.parent_idx[2] = 0;  tree.depth[2] = 1;
        tree.token_ids[3] = 22;           tree.parent_idx[3] = 1;  tree.depth[3] = 2;
        tree.token_ids[4] = 23;           tree.parent_idx[4] = 2;  tree.depth[4] = 2;
        tree.rebuild_masks();

        EXPECT_TRUE(cpu.forward_verify_tree(tree, 6, true), (std::string(label) + " CPU verify_tree").c_str());
        EXPECT_TRUE(mtl.forward_verify_tree(tree, 6, true), (std::string(label) + " Metal verify_tree").c_str());
        float tree_max_diff = 0.0f;
        for (int32_t n = 0; n < tree.num_nodes; ++n) {
            for (int32_t v = 0; v < vocab; ++v) {
                const size_t idx = static_cast<size_t>(n) * vocab + v;
                tree_max_diff = std::max(tree_max_diff, std::fabs(cpu.logits_buffer()[idx] - mtl.logits_buffer()[idx]));
            }
        }
        std::printf("  [%s] DraftTree verify max_diff=%.3e\n", label, tree_max_diff);
        EXPECT_TRUE(tree_max_diff <= 1e-3f, (std::string(label) + " DraftTree verify Metal vs CPU parity").c_str());

        const int32_t accept[3] = {0, 2, 4};
        EXPECT_TRUE(cpu.commit_verify_path(accept, 3, 6), (std::string(label) + " CPU commit").c_str());
        EXPECT_TRUE(mtl.commit_verify_path(accept, 3, 6), (std::string(label) + " Metal commit").c_str());

        const int32_t gc = cpu.forward_single(24, 9, lc.data(), true);
        const int32_t gm = mtl.forward_single(24, 9, lm.data(), true);
        float post_diff = 0.0f;
        for (int32_t v = 0; v < vocab; ++v) post_diff = std::max(post_diff, std::fabs(lc[v] - lm[v]));
        std::printf("  [%s] post-commit decode max_diff=%.3e greedy cpu=%d mtl=%d\n", label, post_diff, gc, gm);
        EXPECT_TRUE(post_diff <= 1e-3f && gc == gm,
                    (std::string(label) + " post-commit decode Metal vs CPU parity").c_str());

        strix_gen_params_t gp{};
        gp.max_tokens = 8;
        gp.temperature = 0.0f;
        gp.top_k = 1;
        std::vector<int32_t> tc, tm;
        auto cb = [](int32_t tok, const char*, void* ud) -> int {
            static_cast<std::vector<int32_t>*>(ud)->push_back(tok);
            return 0;
        };
        cpu.generate(prompt, 6, gp, cb, &tc, nullptr);
        mtl.generate(prompt, 6, gp, cb, &tm, nullptr);
        EXPECT_TRUE(tc == tm && !tc.empty(),
                    (std::string(label) + " 8-token greedy decode Metal == CPU").c_str());

        // Multi-chunk prefill (compute_logits=false followed by compute_logits=true)
        // exercises KV-shared tail pruning (!compute_logits skip + last-row collapse).
        cpu.reset();
        mtl.reset();
        EXPECT_TRUE(cpu.prefill(prompt, 3, 0, nullptr, false) && cpu.prefill(prompt + 3, 3, 3, lc.data(), true),
                    (std::string(label) + " CPU chunked prefill").c_str());
        EXPECT_TRUE(mtl.prefill(prompt, 3, 0, nullptr, false) && mtl.prefill(prompt + 3, 3, 3, lm.data(), true),
                    (std::string(label) + " Metal chunked prefill").c_str());
        float chunk_diff = 0.0f;
        for (int32_t v = 0; v < vocab; ++v) chunk_diff = std::max(chunk_diff, std::fabs(lc[v] - lm[v]));
        const double chunk_cos = cosine_sim(lc.data(), lm.data(), static_cast<size_t>(vocab));
        std::printf("  [%s] chunked prefill max_diff=%.3e cos=%.6f\n", label, chunk_diff, chunk_cos);
        EXPECT_TRUE(chunk_diff <= 1e-3f && chunk_cos >= 0.9999,
                    (std::string(label) + " chunked prefill Metal vs CPU parity").c_str());
    };

    check_case("Dense+PLE+SWA/Global+K=V+shared_kv", build_dense_ple_gemma4_gguf(vf));
    check_case("MoE-26B-A4B-DualFFN", build_moe_26b_style_gemma4_gguf(vf));
    check_case("MoE-26B-A4B-Q4_0-K=V", build_q4_0_moe_gemma4_gguf(vf));

    // Verify Metal 4 FlatQuant + STRIXE2 pipelines and Strata/Fate expert slab cache telemetry under tight budget
    {
        const auto moe_bytes = build_moe_26b_style_gemma4_gguf(vf);
        strix::Gemma4LoadOptions opts_cpu{};
        opts_cpu.force_cpu = true;
        opts_cpu.max_seq_len = 64;
        opts_cpu.max_batch = 16;
        strix::Gemma4LoadOptions opts_tight = opts_cpu;
        opts_tight.force_cpu = false;
        opts_tight.vram_expert_budget_mb = 1u;
        opts_tight.moe_cpu_layers = 2;
        strix::Gemma4Runner cpu_r, mtl_r;
        std::string err;
        EXPECT_TRUE(cpu_r.init_from_buffer(opts_cpu, moe_bytes.data(), moe_bytes.size(), &err), "Strata/Fate CPU init");
        EXPECT_TRUE(mtl_r.init_from_buffer(opts_tight, moe_bytes.data(), moe_bytes.size(), &err), "Strata/Fate Metal init");
        if (mtl_r.has_metal()) {
            EXPECT_TRUE(mtl_r.has_metal_flatquant_strixe2(), "Metal 4 FlatQuant + STRIXE2 pipelines ready");
            const int32_t prompt[4] = {vf.bos_id, vf.turn_id, vf.tok_user, vf.tok_hello};
            std::vector<float> lc(cpu_r.config().vocab_size), lm(cpu_r.config().vocab_size);
            EXPECT_TRUE(cpu_r.prefill(prompt, 4, 0, lc.data(), true), "Strata/Fate CPU prefill");
            EXPECT_TRUE(mtl_r.prefill(prompt, 4, 0, lm.data(), true), "Strata/Fate Metal prefill");
            const int32_t gc = cpu_r.forward_single(vf.tok_world, 4, lc.data(), true);
            const int32_t gm = mtl_r.forward_single(vf.tok_world, 4, lm.data(), true);
            float diff = 0.0f;
            for (size_t i = 0; i < lc.size(); ++i) diff = std::max(diff, std::fabs(lc[i] - lm[i]));
            const auto tel = mtl_r.metal_expert_pool_telemetry();
            std::printf("  [Metal Strata/Fate MoE] greedy=%d/%d max_diff=%.3e cap=%u res=%u hits=%llu misses=%llu fate_pf=%llu fate_hits=%llu\n",
                        gc, gm, diff, tel.capacity, tel.resident,
                        static_cast<unsigned long long>(tel.hits),
                        static_cast<unsigned long long>(tel.misses),
                        static_cast<unsigned long long>(tel.fate_prefetches),
                        static_cast<unsigned long long>(tel.fate_hits));
            EXPECT_TRUE(gc == gm && diff <= 1e-3f && tel.capacity > 0u && tel.hits > 0ULL && tel.fate_prefetches > 0ULL,
                        "Strata/Fate tight-budget Metal MoE parity, hits & Fate prefetch active");
        }
    }

    // Verify Metal 4 MoDES Top-P parity (Metal == CPU) and MoE-Spec verify-only gating (prefill unpruned!)
    {
        const auto q40_bytes = build_q4_0_moe_gemma4_gguf(vf);
        strix::Gemma4LoadOptions opts_cpu{};
        opts_cpu.force_cpu   = true;
        opts_cpu.max_seq_len = 64;
        opts_cpu.max_batch   = 16;
        opts_cpu.modes_top_p = 0.70f;

        strix::Gemma4LoadOptions opts_mtl = opts_cpu;
        opts_mtl.force_cpu = false;

        strix::Gemma4Runner cpu_m, mtl_m;
        std::string err;
        EXPECT_TRUE(cpu_m.init_from_buffer(opts_cpu, q40_bytes.data(), q40_bytes.size(), &err), "MoDES CPU init");
        EXPECT_TRUE(mtl_m.init_from_buffer(opts_mtl, q40_bytes.data(), q40_bytes.size(), &err), "MoDES Metal init");
        if (mtl_m.has_metal()) {
            const int32_t prompt[6] = {vf.bos_id, vf.turn_id, vf.tok_user, vf.tok_hello, vf.turn_end_id, vf.turn_id};
            std::vector<float> lc(cpu_m.config().vocab_size), lm(mtl_m.config().vocab_size);
            EXPECT_TRUE(cpu_m.prefill(prompt, 6, 0, lc.data(), true), "MoDES CPU prefill");
            EXPECT_TRUE(mtl_m.prefill(prompt, 6, 0, lm.data(), true), "MoDES Metal prefill");
            const double cos_modes = cosine_sim(lc.data(), lm.data(), lc.size());
            const int32_t gc = cpu_m.forward_single(vf.tok_world, 6, lc.data(), true);
            const int32_t gm = mtl_m.forward_single(vf.tok_world, 6, lm.data(), true);
            std::printf("  [Metal MoDES tau=0.70] prefill cos=%.6f greedy cpu=%d mtl=%d\n", cos_modes, gc, gm);
            EXPECT_TRUE(cos_modes >= 0.9999 && gc == gm, "Metal MoDES Top-P matches CPU parity");
        }

        // MoE-Spec: prefill MUST remain 100% unpruned (identical to baseline), tree verify runs cleanly
        strix::Gemma4LoadOptions opts_base{};
        opts_base.force_cpu   = false;
        opts_base.max_seq_len = 64;
        opts_base.max_batch   = 16;
        strix::Gemma4LoadOptions opts_spec = opts_base;
        opts_spec.moe_spec_budget = 2;

        strix::Gemma4Runner mtl_base, mtl_spec;
        EXPECT_TRUE(mtl_base.init_from_buffer(opts_base, q40_bytes.data(), q40_bytes.size(), &err), "MoE-Spec base Metal init");
        EXPECT_TRUE(mtl_spec.init_from_buffer(opts_spec, q40_bytes.data(), q40_bytes.size(), &err), "MoE-Spec budgeted Metal init");
        if (mtl_base.has_metal() && mtl_spec.has_metal()) {
            EXPECT_TRUE(mtl_base.has_metal_direct_moe() && mtl_spec.has_metal_direct_moe(), "Metal direct MoE active");
            const int32_t prompt[6] = {vf.bos_id, vf.turn_id, vf.tok_user, vf.tok_hello, vf.turn_end_id, vf.turn_id};
            std::vector<float> lb(mtl_base.config().vocab_size), ls(mtl_spec.config().vocab_size);
            EXPECT_TRUE(mtl_base.prefill(prompt, 6, 0, lb.data(), true), "MoE-Spec base prefill");
            EXPECT_TRUE(mtl_spec.prefill(prompt, 6, 0, ls.data(), true), "MoE-Spec budgeted prefill");
            float prefill_diff = 0.0f;
            for (size_t i = 0; i < lb.size(); ++i) prefill_diff = std::max(prefill_diff, std::fabs(lb[i] - ls[i]));
            std::printf("  [Metal MoE-Spec budget=2] prefill max_diff=%.3e (must be 0)\n", prefill_diff);
            EXPECT_TRUE(prefill_diff <= 1e-6f, "Metal MoE-Spec never prunes prompt prefill");

            strix::DraftTree tree{};
            tree.num_nodes = 4;
            tree.token_ids[0] = vf.tok_model; tree.parent_idx[0] = -1; tree.depth[0] = 0;
            tree.token_ids[1] = 20;           tree.parent_idx[1] = 0;  tree.depth[1] = 1;
            tree.token_ids[2] = 21;           tree.parent_idx[2] = 1;  tree.depth[2] = 2;
            tree.token_ids[3] = 22;           tree.parent_idx[3] = 2;  tree.depth[3] = 3;
            tree.rebuild_masks();
            EXPECT_TRUE(mtl_spec.forward_verify_tree(tree, 6, true), "Metal MoE-Spec tree verify succeeds");
            bool all_fin = true;
            for (float v : mtl_spec.logits_buffer()) { if (!std::isfinite(v)) { all_fin = false; break; } }
            EXPECT_TRUE(all_fin, "Metal MoE-Spec tree verify logits finite");
        }
    }
}
#endif

void test_gemma4_sidecar_mtp_parity() {
    std::printf("[test] 4. Gemma4Runner sidecar MTP (draft parity & greedy MTP ON == OFF)...\n");
    const Gemma4VocabFixture vf = make_gemma4_vocab();
    const std::vector<uint8_t> base_bytes = build_dense_ple_gemma4_gguf(vf);

    // Build synthetic single-layer Gemma 4 NextN MTP sidecar matching base dims (d=16, h=2, kvh=1, hd=8, ffn=32)
    constexpr int32_t d = 16, n_heads = 2, n_kv = 1, hd = 8, ffn = 32;
    uint32_t rng = 0x51A7BEEFu;
    auto rand_vec = [&](size_t n, float scale = 0.25f) {
        std::vector<float> v(n);
        for (size_t i = 0; i < n; ++i) {
            rng = rng * 1664525u + 1013904223u;
            v[i] = (static_cast<float>((rng >> 8) & 0xFFFFu) / 32768.0f - 1.0f) * scale;
        }
        return v;
    };
    auto ones_vec = [&](size_t n) { return std::vector<float>(n, 1.0f); };

    std::vector<GgufKvDef> kvs;
    auto add_str = [&](const std::string& k, const std::string& v) {
        GgufKvDef kv{}; kv.key = k; kv.kind = GgufKvDef::Str; kv.s = v; kvs.push_back(std::move(kv));
    };
    auto add_u32 = [&](const std::string& k, uint32_t v) {
        GgufKvDef kv{}; kv.key = k; kv.kind = GgufKvDef::U32; kv.u32 = v; kvs.push_back(std::move(kv));
    };
    auto add_f32 = [&](const std::string& k, float v) {
        GgufKvDef kv{}; kv.key = k; kv.kind = GgufKvDef::F32; kv.f32 = v; kvs.push_back(std::move(kv));
    };
    add_str("general.architecture", "gemma4");
    add_u32("gemma4.mtp.block_index", 6u);
    add_u32("gemma4.mtp.v_norm", 1u);
    add_u32("gemma4.mtp.use_post_norm_hidden", 1u);
    add_str("gemma4.mtp.ffn_activation", "geglu");
    add_f32("gemma4.mtp.attn_scale", 1.0f / std::sqrt(static_cast<float>(hd)));
    add_u32("gemma4.attention.head_count", static_cast<uint32_t>(n_heads));
    add_u32("gemma4.attention.head_count_kv", static_cast<uint32_t>(n_kv));
    add_u32("gemma4.attention.key_length", static_cast<uint32_t>(hd));
    add_u32("gemma4.feed_forward_length", static_cast<uint32_t>(ffn));
    add_f32("gemma4.rope.freq_base", 10000.0f);
    add_f32("gemma4.attention.layer_norm_rms_epsilon", 1e-6f);

    const std::string p = "blk.6.";
    std::vector<GgufTensorDef> ts = {
        {p + "nextn.enorm.weight",            {d},            ones_vec(d)},
        {p + "nextn.hnorm.weight",            {d},            ones_vec(d)},
        {p + "nextn.eh_proj.weight",          {2 * d, d},     rand_vec(2 * d * d)},
        {p + "nextn.shared_head_norm.weight", {d},            ones_vec(d)},
        {p + "attn_norm.weight",              {d},            ones_vec(d)},
        {p + "attn_q.weight",                 {d, n_heads * hd}, rand_vec(d * n_heads * hd)},
        {p + "attn_k.weight",                 {d, n_kv * hd}, rand_vec(d * n_kv * hd)},
        {p + "attn_v.weight",                 {d, n_kv * hd}, rand_vec(d * n_kv * hd)},
        {p + "attn_output.weight",            {n_heads * hd, d}, rand_vec(n_heads * hd * d)},
        {p + "attn_q_norm.weight",            {hd},           ones_vec(hd)},
        {p + "attn_k_norm.weight",            {hd},           ones_vec(hd)},
        {p + "ffn_norm.weight",               {d},            ones_vec(d)},
        {p + "ffn_gate.weight",               {d, ffn},       rand_vec(d * ffn)},
        {p + "ffn_up.weight",                 {d, ffn},       rand_vec(d * ffn)},
        {p + "ffn_down.weight",               {ffn, d},       rand_vec(ffn * d)},
    };
    const std::vector<uint8_t> mtp_bytes = serialize_gguf_v3(kvs, ts);

    strix::Gemma4LoadOptions opts{};
    opts.max_seq_len       = 64;
    opts.max_batch         = 16;
    opts.force_cpu         = true;
    opts.use_mtp_shortlist = false;

    strix::Gemma4Runner base_cpu, mtp_cpu;
    std::string err;
    EXPECT_TRUE(base_cpu.init_from_buffer(opts, base_bytes.data(), base_bytes.size(), &err), "MTP base CPU init");
    EXPECT_TRUE(mtp_cpu.init_from_buffer(opts, base_bytes.data(), base_bytes.size(), &err), "MTP runner CPU init");
    EXPECT_TRUE(mtp_cpu.load_mtp_sidecar_buffer(mtp_bytes.data(), mtp_bytes.size(), &err), "load synthetic MTP sidecar");
    EXPECT_TRUE(mtp_cpu.has_mtp(), "mtp_cpu.has_mtp() == true");
    EXPECT_TRUE(mtp_cpu.mtp_shortlist_size() == 0, "full-vocab MTP has shortlist_size == 0");
    mtp_cpu.set_mtp_depth(3);

    const int32_t prompt[6] = {vf.bos_id, vf.turn_id, vf.tok_user, vf.tok_hello, vf.turn_end_id, vf.turn_id};
    strix_gen_params_t gp{};
    gp.max_tokens  = 12;
    gp.temperature = 0.0f;
    gp.top_k       = 1;

    std::vector<int32_t> toks_base, toks_mtp;
    auto cb = [](int32_t tok, const char*, void* ud) -> int {
        static_cast<std::vector<int32_t>*>(ud)->push_back(tok);
        return 0;
    };
    strix_metrics_t met_mtp{};
    base_cpu.generate(prompt, 6, gp, cb, &toks_base, nullptr);
    mtp_cpu.generate(prompt, 6, gp, cb, &toks_mtp, &met_mtp);
    EXPECT_TRUE(!toks_base.empty() && toks_base == toks_mtp, "CPU greedy decode MTP ON (full) == MTP OFF");
    EXPECT_TRUE(met_mtp.mtp_rounds > 0, "MTP executed >= 1 speculative draft round");

    // Shortlisted MTP (32 rows on vocab_size=64) must also keep 100% verbatim greedy parity.
    {
        strix::Gemma4LoadOptions opts_sl = opts;
        opts_sl.use_mtp_shortlist  = true;
        opts_sl.mtp_shortlist_rows = 32;
        strix::Gemma4Runner mtp_sl;
        EXPECT_TRUE(mtp_sl.init_from_buffer(opts_sl, base_bytes.data(), base_bytes.size(), &err), "MTP shortlist CPU init");
        EXPECT_TRUE(mtp_sl.load_mtp_sidecar_buffer(mtp_bytes.data(), mtp_bytes.size(), &err), "load MTP sidecar (shortlist)");
        EXPECT_TRUE(mtp_sl.mtp_shortlist_size() == 32, "shortlist MTP has shortlist_size == 32");
        mtp_sl.set_mtp_depth(3);
        std::vector<int32_t> toks_sl;
        strix_metrics_t met_sl{};
        mtp_sl.generate(prompt, 6, gp, cb, &toks_sl, &met_sl);
        EXPECT_TRUE(toks_sl == toks_base, "CPU greedy decode MTP ON (shortlist=32) == MTP OFF");
        EXPECT_TRUE(met_sl.mtp_rounds > 0, "shortlist MTP executed >= 1 draft round");
    }

#if STRIX_HAS_VULKAN
    {
        strix::Gemma4LoadOptions opts_vk = opts;
        opts_vk.force_cpu = false;
        opts_vk.use_mtp_shortlist = false;
        strix::Gemma4Runner mtp_vk;
        if (mtp_vk.init_from_buffer(opts_vk, base_bytes.data(), base_bytes.size(), &err) && mtp_vk.has_vulkan()) {
            EXPECT_TRUE(mtp_vk.load_mtp_sidecar_buffer(mtp_bytes.data(), mtp_bytes.size(), &err), "load MTP sidecar (Vulkan)");
            mtp_vk.set_mtp_depth(3);
            std::vector<int32_t> toks_vk;
            strix_metrics_t met_vk{};
            mtp_vk.generate(prompt, 6, gp, cb, &toks_vk, &met_vk);
            EXPECT_TRUE(toks_vk == toks_base, "Vulkan greedy decode MTP ON (full) == CPU base");
            EXPECT_TRUE(met_vk.mtp_rounds > 0, "Vulkan MTP executed >= 1 draft round");
        }
        strix::Gemma4LoadOptions opts_vk_sl = opts_vk;
        opts_vk_sl.use_mtp_shortlist  = true;
        opts_vk_sl.mtp_shortlist_rows = 32;
        strix::Gemma4Runner mtp_vk_sl;
        if (mtp_vk_sl.init_from_buffer(opts_vk_sl, base_bytes.data(), base_bytes.size(), &err) && mtp_vk_sl.has_vulkan()) {
            EXPECT_TRUE(mtp_vk_sl.load_mtp_sidecar_buffer(mtp_bytes.data(), mtp_bytes.size(), &err), "load MTP sidecar (Vulkan shortlist)");
            EXPECT_TRUE(mtp_vk_sl.mtp_shortlist_size() == 32, "Vulkan shortlist MTP has shortlist_size == 32");
            mtp_vk_sl.set_mtp_depth(3);
            std::vector<int32_t> toks_vk_sl;
            strix_metrics_t met_vk_sl{};
            mtp_vk_sl.generate(prompt, 6, gp, cb, &toks_vk_sl, &met_vk_sl);
            EXPECT_TRUE(toks_vk_sl == toks_base, "Vulkan greedy decode MTP ON (shortlist=32) == CPU base");
            EXPECT_TRUE(met_vk_sl.mtp_rounds > 0, "Vulkan shortlist MTP executed >= 1 draft round");
        }
    }
#endif
#if STRIX_HAS_METAL && defined(__APPLE__)
    {
        strix::Gemma4LoadOptions opts_mtl = opts;
        opts_mtl.force_cpu = false;
        opts_mtl.use_mtp_shortlist = false;
        strix::Gemma4Runner mtp_mtl;
        if (mtp_mtl.init_from_buffer(opts_mtl, base_bytes.data(), base_bytes.size(), &err) && mtp_mtl.has_metal()) {
            EXPECT_TRUE(mtp_mtl.load_mtp_sidecar_buffer(mtp_bytes.data(), mtp_bytes.size(), &err), "load MTP sidecar (Metal)");
            mtp_mtl.set_mtp_depth(3);
            std::vector<int32_t> toks_mtl;
            strix_metrics_t met_mtl{};
            mtp_mtl.generate(prompt, 6, gp, cb, &toks_mtl, &met_mtl);
            EXPECT_TRUE(toks_mtl == toks_base, "Metal greedy decode MTP ON (full) == CPU base");
            EXPECT_TRUE(met_mtl.mtp_rounds > 0, "Metal MTP executed >= 1 draft round");
        }
        strix::Gemma4LoadOptions opts_mtl_sl = opts_mtl;
        opts_mtl_sl.use_mtp_shortlist  = true;
        opts_mtl_sl.mtp_shortlist_rows = 32;
        strix::Gemma4Runner mtp_mtl_sl;
        if (mtp_mtl_sl.init_from_buffer(opts_mtl_sl, base_bytes.data(), base_bytes.size(), &err) && mtp_mtl_sl.has_metal()) {
            EXPECT_TRUE(mtp_mtl_sl.load_mtp_sidecar_buffer(mtp_bytes.data(), mtp_bytes.size(), &err), "load MTP sidecar (Metal shortlist)");
            EXPECT_TRUE(mtp_mtl_sl.mtp_shortlist_size() == 32, "Metal shortlist MTP has shortlist_size == 32");
            mtp_mtl_sl.set_mtp_depth(3);
            std::vector<int32_t> toks_mtl_sl;
            strix_metrics_t met_mtl_sl{};
            mtp_mtl_sl.generate(prompt, 6, gp, cb, &toks_mtl_sl, &met_mtl_sl);
            EXPECT_TRUE(toks_mtl_sl == toks_base, "Metal greedy decode MTP ON (shortlist=32) == CPU base");
            EXPECT_TRUE(met_mtl_sl.mtp_rounds > 0, "Metal shortlist MTP executed >= 1 draft round");
        }
    }
#endif
}

void test_gemma4_assistant_mtp_parity() {
    std::printf("[test] 5. Gemma4Runner gemma4-assistant shared-KV MTP (CPU & Metal draft/greedy parity)...\n");
    const Gemma4VocabFixture vf = make_gemma4_vocab();
    const std::vector<uint8_t> base_bytes = build_dense_ple_gemma4_gguf(vf);

    // Base model: d_target=16, vocab=64, SWA(hd=8, kvh=1, swa=4), Global(hd=16, kvh=1)
    constexpr int32_t d_t = 16, d_a = 8, n_heads = 2, n_kv = 1, hd_swa = 8, hd_glob = 16, ffn = 16, vocab = 64;
    uint32_t rng = 0x77C0FFEEu;
    auto rand_vec = [&](size_t n, float scale = 0.2f) {
        std::vector<float> v(n);
        for (size_t i = 0; i < n; ++i) {
            rng = rng * 1664525u + 1013904223u;
            v[i] = (static_cast<float>((rng >> 8) & 0xFFFFu) / 32768.0f - 1.0f) * scale;
        }
        return v;
    };
    auto ones_vec = [&](size_t n, float val = 1.0f) { return std::vector<float>(n, val); };

    std::vector<GgufKvDef> kvs;
    auto add_str  = [&](const std::string& k, const std::string& v) { kvs.push_back({k, GgufKvDef::Str, v}); };
    auto add_u32  = [&](const std::string& k, uint32_t v) { kvs.push_back({k, GgufKvDef::U32, "", v}); };
    auto add_f32  = [&](const std::string& k, float v) { kvs.push_back({k, GgufKvDef::F32, "", 0u, v}); };
    auto add_barr = [&](const std::string& k, std::vector<bool> v) { kvs.push_back({k, GgufKvDef::BoolArr, "", 0u, 0.0f, std::move(v)}); };
    auto add_iarr = [&](const std::string& k, std::vector<int32_t> v) { kvs.push_back({k, GgufKvDef::I32Arr, "", 0u, 0.0f, {}, {}, std::move(v)}); };

    add_str("general.architecture", "gemma4-assistant");
    add_u32("gemma4-assistant.block_count", 2u);
    add_u32("gemma4-assistant.embedding_length", static_cast<uint32_t>(d_a));
    add_u32("gemma4-assistant.embedding_length_out", static_cast<uint32_t>(d_t));
    add_u32("gemma4-assistant.feed_forward_length", static_cast<uint32_t>(ffn));
    add_u32("gemma4-assistant.attention.head_count", static_cast<uint32_t>(n_heads));
    add_iarr("gemma4-assistant.attention.head_count_kv", {n_kv, n_kv});
    add_barr("gemma4-assistant.attention.sliding_window_pattern", {true, false});
    add_u32("gemma4-assistant.attention.sliding_window", 4u);
    add_u32("gemma4-assistant.attention.shared_kv_layers", 2u);
    add_u32("gemma4-assistant.attention.key_length_swa", static_cast<uint32_t>(hd_swa));
    add_u32("gemma4-assistant.attention.key_length", static_cast<uint32_t>(hd_glob));
    add_u32("gemma4-assistant.rope.dimension_count_swa", static_cast<uint32_t>(hd_swa));
    add_u32("gemma4-assistant.rope.dimension_count", static_cast<uint32_t>(hd_glob));
    add_f32("gemma4-assistant.rope.freq_base_swa", 10000.0f);
    add_f32("gemma4-assistant.rope.freq_base", 1000000.0f);
    add_f32("gemma4-assistant.attention.layer_norm_rms_epsilon", 1e-6f);
    add_f32("gemma4-assistant.attention_scale", 1.0f);

    std::vector<float> rf(hd_glob / 2);
    for (int32_t i = 0; i < hd_glob / 2; ++i) rf[static_cast<size_t>(i)] = 1.0f + 0.1f * static_cast<float>(i);

    std::vector<GgufTensorDef> ts = {
        {"nextn.pre_projection.weight",  {2 * d_t, d_a},  rand_vec(2 * d_t * d_a)},
        {"nextn.post_projection.weight", {d_a, d_t},      rand_vec(d_a * d_t)},
        {"output_norm.weight",           {d_a},           ones_vec(d_a)},
        {"token_embd.weight",            {d_a, vocab},    rand_vec(d_a * vocab)},
        {"rope_freqs.weight",            {hd_glob / 2},   rf},
    };
    for (int32_t l = 0; l < 2; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        const int32_t hd = (l == 0) ? hd_swa : hd_glob;
        ts.push_back({p + "attn_norm.weight",           {d_a},                   ones_vec(d_a)});
        ts.push_back({p + "attn_q.weight",              {d_a, static_cast<uint64_t>(n_heads * hd)}, rand_vec(d_a * n_heads * hd)});
        ts.push_back({p + "attn_q_norm.weight",         {static_cast<uint64_t>(hd)}, ones_vec(hd)});
        ts.push_back({p + "attn_output.weight",         {static_cast<uint64_t>(n_heads * hd), d_a}, rand_vec(n_heads * hd * d_a)});
        ts.push_back({p + "post_attention_norm.weight", {d_a},                   ones_vec(d_a, 0.9f)});
        ts.push_back({p + "ffn_norm.weight",            {d_a},                   ones_vec(d_a)});
        ts.push_back({p + "ffn_gate.weight",            {d_a, ffn},              rand_vec(d_a * ffn)});
        ts.push_back({p + "ffn_up.weight",              {d_a, ffn},              rand_vec(d_a * ffn)});
        ts.push_back({p + "ffn_down.weight",            {ffn, d_a},              rand_vec(ffn * d_a)});
        ts.push_back({p + "post_ffw_norm.weight",       {d_a},                   ones_vec(d_a, 0.95f)});
        ts.push_back({p + "layer_output_scale.weight",  {1},                     {0.85f}});
    }
    const std::vector<uint8_t> assist_bytes = serialize_gguf_v3(kvs, ts);

    strix::Gemma4LoadOptions opts{};
    opts.max_seq_len       = 64;
    opts.max_batch         = 16;
    opts.force_cpu         = true;
    opts.use_mtp_shortlist = false;

    strix::Gemma4Runner base_cpu, assist_cpu;
    std::string err;
    EXPECT_TRUE(base_cpu.init_from_buffer(opts, base_bytes.data(), base_bytes.size(), &err), "assist base CPU init");
    EXPECT_TRUE(assist_cpu.init_from_buffer(opts, base_bytes.data(), base_bytes.size(), &err), "assist runner CPU init");
    EXPECT_TRUE(assist_cpu.load_mtp_sidecar_buffer(assist_bytes.data(), assist_bytes.size(), &err), "load gemma4-assistant sidecar");
    EXPECT_TRUE(assist_cpu.has_mtp(), "assist_cpu.has_mtp() == true");
    assist_cpu.set_mtp_depth(4);

    const int32_t prompt[6] = {vf.bos_id, vf.turn_id, vf.tok_user, vf.tok_hello, vf.turn_end_id, vf.turn_id};
    strix_gen_params_t gp{};
    gp.max_tokens  = 12;
    gp.temperature = 0.0f;
    gp.top_k       = 1;

    std::vector<int32_t> toks_base, toks_assist;
    auto cb = [](int32_t tok, const char*, void* ud) -> int {
        static_cast<std::vector<int32_t>*>(ud)->push_back(tok);
        return 0;
    };
    strix_metrics_t met_a{};
    base_cpu.generate(prompt, 6, gp, cb, &toks_base, nullptr);
    assist_cpu.generate(prompt, 6, gp, cb, &toks_assist, &met_a);
    EXPECT_TRUE(!toks_base.empty() && toks_base == toks_assist, "CPU greedy decode gemma4-assistant == base");
    EXPECT_TRUE(met_a.mtp_rounds > 0, "gemma4-assistant executed >= 1 draft round");

    // Verify exact draft chain determinism on CPU and Metal
    EXPECT_TRUE(assist_cpu.prefill(prompt, 6, 0, nullptr, true), "assist CPU prefill for draft check");
    strix::DraftTree cpu_tree{};
    EXPECT_TRUE(assist_cpu.mtp_draft_chain(vf.tok_model, 6, 5, &cpu_tree) && cpu_tree.num_nodes == 5,
                "assist CPU drafts 4 tokens (5 nodes)");

    // Build an F16-quantized gemma4-assistant GGUF to verify Vulkan gemv_f16.comp + shared-KV F16 assistant path
    auto f32_to_f16_bytes = [](const std::vector<float>& src) -> std::vector<uint8_t> {
        std::vector<uint8_t> out(src.size() * 2u);
        for (size_t i = 0; i < src.size(); ++i) {
            uint32_t bits = 0;
            std::memcpy(&bits, &src[i], 4);
            const uint32_t sign = (bits >> 16) & 0x8000u;
            const int32_t  exp  = static_cast<int32_t>((bits >> 23) & 0xFFu) - 127 + 15;
            uint32_t mant = bits & 0x007FFFFFu;
            uint16_t h = 0;
            if (exp <= 0) {
                h = static_cast<uint16_t>(sign);
            } else if (exp >= 31) {
                h = static_cast<uint16_t>(sign | 0x7C00u);
            } else {
                h = static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | ((mant + 0x0FFFu) >> 13));
            }
            out[2 * i + 0] = static_cast<uint8_t>(h & 0xFFu);
            out[2 * i + 1] = static_cast<uint8_t>(h >> 8);
        }
        return out;
    };
    std::vector<GgufTensorDef> ts_f16;
    ts_f16.reserve(ts.size());
    for (const auto& td : ts) {
        const bool is_mat = (td.ne.size() == 2);
        if (is_mat) {
            ts_f16.emplace_back(td.name, td.ne, std::vector<float>{}, 1u /* GGML_TYPE_F16 */, f32_to_f16_bytes(td.f32));
        } else {
            ts_f16.push_back(td);
        }
    }
    const std::vector<uint8_t> assist_f16_bytes = serialize_gguf_v3(kvs, ts_f16);

    // CPU F16 assistant reference
    strix::Gemma4Runner assist_f16_cpu;
    EXPECT_TRUE(assist_f16_cpu.init_from_buffer(opts, base_bytes.data(), base_bytes.size(), &err), "assist F16 CPU init");
    EXPECT_TRUE(assist_f16_cpu.load_mtp_sidecar_buffer(assist_f16_bytes.data(), assist_f16_bytes.size(), &err),
                "load F16 gemma4-assistant sidecar (CPU)");
    assist_f16_cpu.set_mtp_depth(4);
    EXPECT_TRUE(assist_f16_cpu.prefill(prompt, 6, 0, nullptr, true), "assist F16 CPU prefill");
    strix::DraftTree cpu_f16_tree{};
    EXPECT_TRUE(assist_f16_cpu.mtp_draft_chain(vf.tok_model, 6, 5, &cpu_f16_tree) && cpu_f16_tree.num_nodes == 5,
                "assist F16 CPU drafts 4 tokens");

    // Also test scalar U32 `gemma4-assistant.attention.head_count_kv` (used by real E4B F16 MTP GGUF)
    std::vector<GgufKvDef> kvs_scalar = kvs;
    for (auto& kv : kvs_scalar) {
        if (kv.key == "gemma4-assistant.attention.head_count_kv") {
            kv.kind = GgufKvDef::U32;
            kv.u32  = static_cast<uint32_t>(n_kv);
            kv.iarr.clear();
        }
    }
    const std::vector<uint8_t> assist_f16_scalar_bytes = serialize_gguf_v3(kvs_scalar, ts_f16);
    {
        strix::Gemma4Runner assist_sc_cpu;
        EXPECT_TRUE(assist_sc_cpu.init_from_buffer(opts, base_bytes.data(), base_bytes.size(), &err),
                    "assist F16 scalar-kvh CPU init");
        EXPECT_TRUE(assist_sc_cpu.load_mtp_sidecar_buffer(assist_f16_scalar_bytes.data(), assist_f16_scalar_bytes.size(), &err),
                    "load F16 scalar-kvh gemma4-assistant sidecar (CPU)");
        assist_sc_cpu.set_mtp_depth(4);
        std::vector<int32_t> toks_sc;
        strix_metrics_t met_sc{};
        assist_sc_cpu.generate(prompt, 6, gp, cb, &toks_sc, &met_sc);
        EXPECT_TRUE(toks_sc == toks_base && met_sc.mtp_rounds > 0,
                    "CPU greedy decode F16 scalar-kvh gemma4-assistant == base");
    }

#if STRIX_HAS_VULKAN
    {
        strix::VkRuntime probe;
        std::string vk_err;
        if (probe.init(0, &vk_err)) {
            strix::Gemma4LoadOptions opts_vk = opts;
            opts_vk.force_cpu         = false;
            opts_vk.shader_dir        = STRIX_DEFAULT_SHADER_DIR;
            opts_vk.use_mtp_shortlist = false;
            opts_vk.use_fp16_kv       = true;

            strix::Gemma4Runner assist_vk;
            if (assist_vk.init_from_buffer(opts_vk, base_bytes.data(), base_bytes.size(), &err) && assist_vk.has_vulkan()) {
                EXPECT_TRUE(assist_vk.load_mtp_sidecar_buffer(assist_f16_bytes.data(), assist_f16_bytes.size(), &err),
                            "load F16 gemma4-assistant sidecar (Vulkan)");
                EXPECT_TRUE(assist_vk.has_mtp_gpu(), "Vulkan F16 gemma4-assistant has_mtp_gpu() == true");
                assist_vk.set_mtp_depth(4);
                EXPECT_TRUE(assist_vk.prefill(prompt, 6, 0, nullptr, true), "assist Vulkan prefill for draft check");
                strix::DraftTree vk_tree{};
                EXPECT_TRUE(assist_vk.mtp_draft_chain(vf.tok_model, 6, 5, &vk_tree) && vk_tree.num_nodes == cpu_f16_tree.num_nodes,
                            "assist Vulkan F16 drafts matching node count");
                bool draft_eq = (vk_tree.num_nodes == cpu_f16_tree.num_nodes);
                for (int32_t i = 0; i < cpu_f16_tree.num_nodes && draft_eq; ++i) {
                    if (vk_tree.token_ids[i] != cpu_f16_tree.token_ids[i]) draft_eq = false;
                }
                EXPECT_TRUE(draft_eq, "gemma4-assistant Vulkan F16 draft tokens == CPU F16 draft tokens");

                std::vector<int32_t> toks_vk;
                strix_metrics_t met_vk{};
                assist_vk.generate(prompt, 6, gp, cb, &toks_vk, &met_vk);
                EXPECT_TRUE(toks_vk == toks_base, "Vulkan greedy decode F16 gemma4-assistant + FP16 SWA KV == CPU base");
                EXPECT_TRUE(met_vk.mtp_rounds > 0, "Vulkan F16 gemma4-assistant executed >= 1 draft round");
            }

            strix::Gemma4LoadOptions opts_vk_sl = opts_vk;
            opts_vk_sl.use_mtp_shortlist  = true;
            opts_vk_sl.mtp_shortlist_rows = 32;
            strix::Gemma4Runner assist_vk_sl;
            if (assist_vk_sl.init_from_buffer(opts_vk_sl, base_bytes.data(), base_bytes.size(), &err) && assist_vk_sl.has_vulkan()) {
                EXPECT_TRUE(assist_vk_sl.load_mtp_sidecar_buffer(assist_f16_bytes.data(), assist_f16_bytes.size(), &err),
                            "load F16 gemma4-assistant sidecar (Vulkan shortlist=32)");
                EXPECT_TRUE(assist_vk_sl.has_mtp_gpu() && assist_vk_sl.mtp_shortlist_size() == 32,
                            "Vulkan F16 gemma4-assistant shortlist_size == 32");
                assist_vk_sl.set_mtp_depth(4);
                std::vector<int32_t> toks_vk_sl;
                strix_metrics_t met_vk_sl{};
                assist_vk_sl.generate(prompt, 6, gp, cb, &toks_vk_sl, &met_vk_sl);
                EXPECT_TRUE(toks_vk_sl == toks_base, "Vulkan greedy decode F16 gemma4-assistant (shortlist=32) == CPU base");
                EXPECT_TRUE(met_vk_sl.mtp_rounds > 0, "Vulkan F16 gemma4-assistant shortlist executed >= 1 draft round");
            }
        }
    }
#endif

#if STRIX_HAS_METAL && defined(__APPLE__)
    {
        strix::Gemma4LoadOptions opts_mtl = opts;
        opts_mtl.force_cpu = false;
        opts_mtl.use_mtp_shortlist = false;
        strix::Gemma4Runner assist_mtl;
        if (assist_mtl.init_from_buffer(opts_mtl, base_bytes.data(), base_bytes.size(), &err) && assist_mtl.has_metal()) {
            EXPECT_TRUE(assist_mtl.load_mtp_sidecar_buffer(assist_bytes.data(), assist_bytes.size(), &err),
                        "load gemma4-assistant sidecar (Metal)");
            assist_mtl.set_mtp_depth(4);
            EXPECT_TRUE(assist_mtl.prefill(prompt, 6, 0, nullptr, true), "assist Metal prefill for draft check");
            strix::DraftTree mtl_tree{};
            EXPECT_TRUE(assist_mtl.mtp_draft_chain(vf.tok_model, 6, 5, &mtl_tree) && mtl_tree.num_nodes == cpu_tree.num_nodes,
                        "assist Metal drafts matching node count");
            bool draft_eq = (mtl_tree.num_nodes == cpu_tree.num_nodes);
            for (int32_t i = 0; i < cpu_tree.num_nodes && draft_eq; ++i) {
                if (mtl_tree.token_ids[i] != cpu_tree.token_ids[i]) draft_eq = false;
            }
            EXPECT_TRUE(draft_eq, "gemma4-assistant Metal draft tokens == CPU draft tokens");

            std::vector<int32_t> toks_mtl;
            strix_metrics_t met_mtl{};
            assist_mtl.generate(prompt, 6, gp, cb, &toks_mtl, &met_mtl);
            EXPECT_TRUE(toks_mtl == toks_base, "Metal greedy decode gemma4-assistant (full) == CPU base");
            EXPECT_TRUE(met_mtl.mtp_rounds > 0, "Metal gemma4-assistant executed >= 1 draft round");
        }
        strix::Gemma4LoadOptions opts_mtl_sl = opts_mtl;
        opts_mtl_sl.use_mtp_shortlist  = true;
        opts_mtl_sl.mtp_shortlist_rows = 32;
        strix::Gemma4Runner assist_mtl_sl;
        if (assist_mtl_sl.init_from_buffer(opts_mtl_sl, base_bytes.data(), base_bytes.size(), &err) && assist_mtl_sl.has_metal()) {
            EXPECT_TRUE(assist_mtl_sl.load_mtp_sidecar_buffer(assist_bytes.data(), assist_bytes.size(), &err),
                        "load gemma4-assistant sidecar (Metal shortlist=32)");
            EXPECT_TRUE(assist_mtl_sl.mtp_shortlist_size() == 32, "Metal gemma4-assistant shortlist_size == 32");
            assist_mtl_sl.set_mtp_depth(4);
            std::vector<int32_t> toks_mtl_sl;
            strix_metrics_t met_mtl_sl{};
            assist_mtl_sl.generate(prompt, 6, gp, cb, &toks_mtl_sl, &met_mtl_sl);
            EXPECT_TRUE(toks_mtl_sl == toks_base, "Metal greedy decode gemma4-assistant (shortlist=32) == CPU base");
            EXPECT_TRUE(met_mtl_sl.mtp_rounds > 0, "Metal gemma4-assistant shortlist executed >= 1 draft round");
        }
        // F16 scalar-kvh gemma4-assistant on Metal (matches real mtp-gemma-4-E4B-it-F16.gguf)
        strix::Gemma4Runner assist_mtl_f16;
        if (assist_mtl_f16.init_from_buffer(opts_mtl, base_bytes.data(), base_bytes.size(), &err) && assist_mtl_f16.has_metal()) {
            EXPECT_TRUE(assist_mtl_f16.load_mtp_sidecar_buffer(assist_f16_scalar_bytes.data(), assist_f16_scalar_bytes.size(), &err),
                        "load F16 scalar-kvh gemma4-assistant sidecar (Metal)");
            EXPECT_TRUE(assist_mtl_f16.has_mtp_gpu(), "Metal F16 scalar-kvh gemma4-assistant has_mtp_gpu() == true");
            assist_mtl_f16.set_mtp_depth(4);
            EXPECT_TRUE(assist_mtl_f16.prefill(prompt, 6, 0, nullptr, true), "assist Metal F16 prefill for draft check");
            strix::DraftTree mtl_f16_tree{};
            EXPECT_TRUE(assist_mtl_f16.mtp_draft_chain(vf.tok_model, 6, 5, &mtl_f16_tree) && mtl_f16_tree.num_nodes == cpu_f16_tree.num_nodes,
                        "assist Metal F16 scalar-kvh drafts matching node count");
            bool f16_draft_eq = (mtl_f16_tree.num_nodes == cpu_f16_tree.num_nodes);
            for (int32_t i = 0; i < cpu_f16_tree.num_nodes && f16_draft_eq; ++i) {
                if (mtl_f16_tree.token_ids[i] != cpu_f16_tree.token_ids[i]) f16_draft_eq = false;
            }
            EXPECT_TRUE(f16_draft_eq, "gemma4-assistant Metal F16 scalar-kvh draft tokens == CPU F16 draft tokens");
            std::vector<int32_t> toks_mtl_f16;
            strix_metrics_t met_mtl_f16{};
            assist_mtl_f16.generate(prompt, 6, gp, cb, &toks_mtl_f16, &met_mtl_f16);
            EXPECT_TRUE(toks_mtl_f16 == toks_base && met_mtl_f16.mtp_rounds > 0,
                        "Metal greedy decode F16 scalar-kvh gemma4-assistant == CPU base");
        }
    }
#endif
}

#if STRIX_HAS_VULKAN
void test_vulkan_lean_attn_and_turboquant_parity() {
    std::printf("[test] D3. Vulkan LeanAttention Stream-K & 3-bit TurboQuant KV Parity...\n");

    strix::VkRuntime rt;
    std::string vk_err;
    if (!rt.init(0, &vk_err)) {
        std::printf("[skip] D3. Vulkan device unavailable (%s).\n", vk_err.c_str());
        return;
    }

    const std::string sdir = STRIX_DEFAULT_SHADER_DIR;
    struct PcAttnRef {
        uint64_t q_addr, k_cache_addr, v_cache_addr, k_verify_addr, v_verify_addr, out_addr, tree_mask_addr, node_pos_addr;
        uint32_t n_heads, n_kv_heads, head_dim, base_pos, batch, sliding_window, flags;
        float attn_scale, softcap;
        uint32_t _pad;
    };
    struct PcTq3Pack {
        uint64_t k_src_addr, v_src_addr, k_dst_addr, v_dst_addr, aux_idx_addr;
        uint32_t n_kv_heads, head_dim, count, swa_cap, base_pos, sub_op, _pad0, _pad1;
    };
    struct PcAttnLean {
        uint64_t q_addr, k_cache_addr, v_cache_addr, k_verify_addr, v_verify_addr, out_addr, partial_ml_addr, tree_mask_addr, node_pos_addr;
        uint32_t n_heads, n_kv_heads, head_dim, base_pos, batch, sliding_window, flags, n_splits;
        float attn_scale, softcap;
        uint32_t verify_node_idx, _pad;
    };
    struct PcAttnReduce {
        uint64_t partial_o_addr, partial_ml_addr, out_addr;
        uint32_t total_heads, head_dim, n_splits, _pad;
    };

    std::string perr;
    auto p_ref_f32  = rt.create_pipeline_from_file(sdir + "/gemma4_attn.spv",        sizeof(PcAttnRef),    0, {{0, 0u}}, &perr);
    auto p_ref_f16  = rt.create_pipeline_from_file(sdir + "/gemma4_attn.spv",        sizeof(PcAttnRef),    0, {{0, 1u}}, &perr);
    auto p_lean_f16 = rt.create_pipeline_from_file(sdir + "/gemma4_attn_lean.spv",   sizeof(PcAttnLean),   0, {{0, 1u}}, &perr);
    auto p_lean_tq3 = rt.create_pipeline_from_file(sdir + "/gemma4_attn_lean.spv",   sizeof(PcAttnLean),   0, {{0, 2u}}, &perr);
    auto p_reduce   = rt.create_pipeline_from_file(sdir + "/gemma4_attn_reduce.spv", sizeof(PcAttnReduce), 0, {},        &perr);
    auto p_tq3_pack = rt.create_pipeline_from_file(sdir + "/gemma4_tq3_pack.spv",    sizeof(PcTq3Pack),    0, {},        &perr);

    EXPECT_TRUE(p_ref_f32.valid() && p_ref_f16.valid() && p_lean_f16.valid() &&
                p_lean_tq3.valid() && p_reduce.valid() && p_tq3_pack.valid(),
                "all D3 Vulkan shaders (gemma4_attn_lean, gemma4_attn_reduce, gemma4_tq3_pack) loaded");
    if (p_ref_f32.valid() && p_ref_f16.valid() && p_lean_f16.valid() &&
        p_lean_tq3.valid() && p_reduce.valid() && p_tq3_pack.valid()) {
        constexpr uint32_t kSeq     = 2048u;
        constexpr uint32_t kH       = 8u;
        constexpr uint32_t kKvH     = 2u;
        constexpr uint32_t kHd      = 512u;
        constexpr uint32_t kSplits  = 8u;
        constexpr float    kSoftcap = 50.0f;

        auto f32_to_f16 = [](float f) -> uint16_t {
            uint32_t x = 0;
            std::memcpy(&x, &f, 4);
            const uint32_t s = (x >> 16) & 0x8000u;
            int32_t e = static_cast<int32_t>((x >> 23) & 0xFFu) - 127 + 15;
            uint32_t m = x & 0x007FFFFFu;
            if (e <= 0) return static_cast<uint16_t>(s);
            if (e >= 31) return static_cast<uint16_t>(s | 0x7C00u);
            return static_cast<uint16_t>(s | (static_cast<uint32_t>(e) << 10) | (m >> 13));
        };

        std::vector<float> q_host(kH * kHd);
        std::vector<float> k_f32_host(kSeq * kKvH * kHd);
        std::vector<float> v_f32_host(kSeq * kKvH * kHd);
        std::vector<uint16_t> k_f16_host(kSeq * kKvH * kHd);
        std::vector<uint16_t> v_f16_host(kSeq * kKvH * kHd);

        uint64_t rng = 0x20261226A5A55A5AULL;
        auto next_f = [&]() -> float {
            rng ^= rng >> 12; rng ^= rng << 25; rng ^= rng >> 27;
            const uint64_t r = rng * 2685821657736338717ULL;
            return (static_cast<float>(r & 0xFFFFu) / 32768.0f - 1.0f) * 0.25f;
        };
        for (float& x : q_host) x = next_f();
        for (size_t i = 0; i < k_f32_host.size(); ++i) {
            const float kv = next_f();
            const float vv = next_f();
            k_f32_host[i] = kv;
            v_f32_host[i] = vv;
            k_f16_host[i] = f32_to_f16(kv);
            v_f16_host[i] = f32_to_f16(vv);
        }
        // Inject a sharp needle key at position 1337 to test non-uniform softmax attention under TQ3!
        for (uint32_t kvh = 0; kvh < kKvH; ++kvh) {
            for (uint32_t d = 0; d < kHd; ++d) {
                const float nkv = q_host[(kvh * (kH / kKvH)) * kHd + d] * 2.5f;
                const size_t off = (1337ULL * kKvH + kvh) * kHd + d;
                k_f32_host[off] = nkv;
                k_f16_host[off] = f32_to_f16(nkv);
            }
        }

        const size_t q_bytes   = q_host.size() * sizeof(float);
        const size_t f32_bytes = k_f32_host.size() * sizeof(float);
        const size_t f16_bytes = k_f16_host.size() * sizeof(uint16_t);
        const size_t tq3_bytes = static_cast<size_t>(kSeq) * kKvH * strix::Gemma4Config::tq3_slot_bytes(kHd);
        EXPECT_TRUE(tq3_bytes * 5ULL < f16_bytes, "TQ3 KV is >5.0x smaller than FP16 KV at head_dim=512");

        auto b_q     = rt.alloc_buffer(q_bytes,   true, false);
        auto b_kf32  = rt.alloc_buffer(f32_bytes, true, false);
        auto b_vf32  = rt.alloc_buffer(f32_bytes, true, false);
        auto b_kf16  = rt.alloc_buffer(f16_bytes, true, false);
        auto b_vf16  = rt.alloc_buffer(f16_bytes, true, false);
        auto b_ktq3  = rt.alloc_buffer(tq3_bytes, true, false);
        auto b_vtq3  = rt.alloc_buffer(tq3_bytes, true, false);
        auto b_oref32= rt.alloc_buffer(q_bytes,   true, false);
        auto b_oref16= rt.alloc_buffer(q_bytes,   true, false);
        auto b_ol16  = rt.alloc_buffer(q_bytes,   true, false);
        auto b_oltq3 = rt.alloc_buffer(q_bytes,   true, false);
        auto b_po    = rt.alloc_buffer(kH * kSplits * kHd * sizeof(float), true, false);
        auto b_pml   = rt.alloc_buffer(kH * kSplits * 2u * sizeof(float),  true, false);

        rt.upload_to_buffer(b_q,    q_host.data(),     q_bytes);
        rt.upload_to_buffer(b_kf32, k_f32_host.data(), f32_bytes);
        rt.upload_to_buffer(b_vf32, v_f32_host.data(), f32_bytes);
        rt.upload_to_buffer(b_kf16, k_f16_host.data(), f16_bytes);
        rt.upload_to_buffer(b_vf16, v_f16_host.data(), f16_bytes);

        VkCommandBuffer cb = rt.alloc_command_buffer();
        rt.begin_cmd(cb, true);

        // 1. Pack TQ3 KV from F32
        PcTq3Pack pcp{b_kf32.bda, b_vf32.bda, b_ktq3.bda, b_vtq3.bda, 0ULL, kKvH, kHd, kSeq, 0u, 0u, 0u, 0u, 0u};
        rt.cmd_dispatch(cb, p_tq3_pack, &pcp, sizeof(pcp), kSeq * kKvH, 1u, 1u);
        rt.cmd_barrier_compute(cb);

        // 2. Reference F32 & FP16 attention
        PcAttnRef pcr32{b_q.bda, b_kf32.bda, b_vf32.bda, 0ULL, 0ULL, b_oref32.bda, 0ULL, 0ULL,
                        kH, kKvH, kHd, kSeq - 1u, 1u, 0u, 0u, 1.0f, kSoftcap, 0u};
        rt.cmd_dispatch(cb, p_ref_f32, &pcr32, sizeof(pcr32), kH, 1u, 1u);

        PcAttnRef pcr16 = pcr32;
        pcr16.k_cache_addr = b_kf16.bda;
        pcr16.v_cache_addr = b_vf16.bda;
        pcr16.out_addr     = b_oref16.bda;
        rt.cmd_dispatch(cb, p_ref_f16, &pcr16, sizeof(pcr16), kH, 1u, 1u);
        rt.cmd_barrier_compute(cb);

        // 3. LeanAttention Stream-K FP16 (n_splits = 8) + Reduce
        PcAttnLean pcl16{b_q.bda, b_kf16.bda, b_vf16.bda, 0ULL, 0ULL, b_po.bda, b_pml.bda, 0ULL, 0ULL,
                         kH, kKvH, kHd, kSeq - 1u, 1u, 0u, 0u, kSplits, 1.0f, kSoftcap, 0u, 0u};
        rt.cmd_dispatch(cb, p_lean_f16, &pcl16, sizeof(pcl16), kH * kSplits, 1u, 1u);
        rt.cmd_barrier_compute(cb);
        PcAttnReduce pcred16{b_po.bda, b_pml.bda, b_ol16.bda, kH, kHd, kSplits, 0u};
        rt.cmd_dispatch(cb, p_reduce, &pcred16, sizeof(pcred16), kH, 1u, 1u);
        rt.cmd_barrier_compute(cb);

        // 4. TurboQuant 3-bit + LeanAttention Stream-K (n_splits = 8) + Reduce
        PcAttnLean pcltq = pcl16;
        pcltq.k_cache_addr = b_ktq3.bda;
        pcltq.v_cache_addr = b_vtq3.bda;
        rt.cmd_dispatch(cb, p_lean_tq3, &pcltq, sizeof(pcltq), kH * kSplits, 1u, 1u);
        rt.cmd_barrier_compute(cb);
        PcAttnReduce pcredtq{b_po.bda, b_pml.bda, b_oltq3.bda, kH, kHd, kSplits, 0u};
        rt.cmd_dispatch(cb, p_reduce, &pcredtq, sizeof(pcredtq), kH, 1u, 1u);
        rt.cmd_barrier_host_read(cb);
        rt.end_cmd(cb);
        rt.submit_and_wait(cb);

        const auto* o_ref32 = static_cast<const float*>(b_oref32.host_ptr);
        const auto* o_ref16 = static_cast<const float*>(b_oref16.host_ptr);
        const auto* o_l16   = static_cast<const float*>(b_ol16.host_ptr);
        const auto* o_ltq3  = static_cast<const float*>(b_oltq3.host_ptr);

        float max_lean_diff = 0.0f;
        for (size_t i = 0; i < q_host.size(); ++i) {
            max_lean_diff = std::max(max_lean_diff, std::fabs(o_ref16[i] - o_l16[i]));
        }
        const double cos_lean = cosine_sim(o_ref16, o_l16, q_host.size());
        const double cos_tq3  = cosine_sim(o_ref32, o_ltq3, q_host.size());
        const double ratio    = static_cast<double>(f16_bytes) / static_cast<double>(tq3_bytes);
        std::printf("  [LeanStreamK_FP16 seq=%u splits=%u] max_abs=%.3e cos=%.8f\n",
                    kSeq, kSplits, max_lean_diff, cos_lean);
        std::printf("  [TurboQuant3_StreamK seq=%u splits=%u] ratio=%.2fx vs FP16 cos=%.6f\n",
                    kSeq, kSplits, ratio, cos_tq3);
        EXPECT_TRUE(max_lean_diff <= 1e-4f && cos_lean >= 0.999999,
                    "LeanAttention Stream-K FP16 exact parity vs serial gemma4_attn (<=1e-4, cos>=0.999999)");
        EXPECT_TRUE(cos_tq3 >= 0.97,
                    "TurboQuant 3-bit KV + Stream-K cosine similarity vs FP32 >= 0.97");

        rt.free_command_buffer(cb);
        rt.free_buffer(b_q); rt.free_buffer(b_kf32); rt.free_buffer(b_vf32);
        rt.free_buffer(b_kf16); rt.free_buffer(b_vf16); rt.free_buffer(b_ktq3); rt.free_buffer(b_vtq3);
        rt.free_buffer(b_oref32); rt.free_buffer(b_oref16); rt.free_buffer(b_ol16); rt.free_buffer(b_oltq3);
        rt.free_buffer(b_po); rt.free_buffer(b_pml);
    }

    rt.destroy_pipeline(p_ref_f32);
    rt.destroy_pipeline(p_ref_f16);
    rt.destroy_pipeline(p_lean_f16);
    rt.destroy_pipeline(p_lean_tq3);
    rt.destroy_pipeline(p_reduce);
    rt.destroy_pipeline(p_tq3_pack);
    rt.destroy();

    // End-to-end Gemma4Runner Vulkan TQ3 KV test on a Gemma-4-scale head_dim=256 synthetic Dense model
    const Gemma4VocabFixture vf = make_gemma4_vocab();
    std::vector<uint8_t> tq3_gguf_bytes;
    {
        constexpr int32_t kL = 2, kD = 64, kF = 128, kH = 2, kKv = 1, kHd = 256, kV = 64;
        uint32_t r = 0xCAFEBABEu;
        auto rv = [&](size_t n, float sc) {
            std::vector<float> v(n);
            for (size_t i = 0; i < n; ++i) {
                r = r * 1664525u + 1013904223u;
                v[i] = (static_cast<float>(r >> 8) * (1.0f / 16777216.0f) - 0.5f) * sc;
            }
            return v;
        };
        std::vector<GgufKvDef> kvs;
        kvs.push_back({"general.architecture", GgufKvDef::Str, "gemma4"});
        kvs.push_back({"gemma4.block_count", GgufKvDef::U32, "", static_cast<uint32_t>(kL)});
        kvs.push_back({"gemma4.embedding_length", GgufKvDef::U32, "", static_cast<uint32_t>(kD)});
        kvs.push_back({"gemma4.feed_forward_length", GgufKvDef::I32Arr, "", 0u, 0.0f, {}, {}, {kF, kF}});
        kvs.push_back({"gemma4.attention.head_count", GgufKvDef::U32, "", static_cast<uint32_t>(kH)});
        kvs.push_back({"gemma4.attention.head_count_kv", GgufKvDef::U32, "", static_cast<uint32_t>(kKv)});
        kvs.push_back({"gemma4.attention.key_length", GgufKvDef::U32, "", static_cast<uint32_t>(kHd)});
        kvs.push_back({"gemma4.attention.key_length_swa", GgufKvDef::U32, "", static_cast<uint32_t>(kHd)});
        kvs.push_back({"gemma4.attention.sliding_window", GgufKvDef::U32, "", 16u});
        kvs.push_back({"gemma4.attention.sliding_window_pattern", GgufKvDef::BoolArr, "", 0u, 0.0f, {true, false}});
        kvs.push_back({"gemma4.attention.layer_norm_rms_epsilon", GgufKvDef::F32, "", 0u, 1e-6f});
        kvs.push_back({"gemma4.attention.logit_softcapping", GgufKvDef::F32, "", 0u, 50.0f});
        kvs.push_back({"gemma4.final_logit_softcapping", GgufKvDef::F32, "", 0u, 30.0f});
        kvs.push_back({"gemma4.rope.freq_base", GgufKvDef::F32, "", 0u, 1000000.0f});
        kvs.push_back({"gemma4.rope.freq_base_swa", GgufKvDef::F32, "", 0u, 10000.0f});
        kvs.push_back({"gemma4.rope.dimension_count", GgufKvDef::U32, "", static_cast<uint32_t>(kHd)});
        kvs.push_back({"tokenizer.ggml.model", GgufKvDef::Str, "llama"});
        kvs.push_back({"tokenizer.ggml.bos_token_id", GgufKvDef::U32, "", static_cast<uint32_t>(vf.bos_id)});
        kvs.push_back({"tokenizer.ggml.eos_token_id", GgufKvDef::U32, "", static_cast<uint32_t>(vf.eos_id)});
        kvs.push_back({"tokenizer.ggml.padding_token_id", GgufKvDef::U32, "", static_cast<uint32_t>(vf.pad_id)});
        kvs.push_back({"tokenizer.ggml.unknown_token_id", GgufKvDef::U32, "", static_cast<uint32_t>(vf.unk_id)});
        kvs.push_back({"tokenizer.ggml.tokens", GgufKvDef::StrArr, "", 0u, 0.0f, {}, vf.tokens});
        kvs.push_back({"tokenizer.ggml.token_type", GgufKvDef::I32Arr, "", 0u, 0.0f, {}, {}, vf.types});

        std::vector<GgufTensorDef> ts;
        ts.push_back({"token_embd.weight", {kD, kV}, rv(kV * kD, 0.35f)});
        ts.push_back({"output_norm.weight", {kD}, std::vector<float>(kD, 1.0f)});
        ts.push_back({"output.weight", {kD, kV}, rv(kV * kD, 0.25f)});
        for (int32_t l = 0; l < kL; ++l) {
            const std::string p = "blk." + std::to_string(l) + ".";
            ts.push_back({p + "attn_norm.weight",      {kD},         std::vector<float>(kD, 1.0f)});
            ts.push_back({p + "attn_q.weight",         {kD, kH * kHd},  rv(kD * kH * kHd, 0.25f)});
            ts.push_back({p + "attn_k.weight",         {kD, kKv * kHd}, rv(kD * kKv * kHd, 0.25f)});
            ts.push_back({p + "attn_v.weight",         {kD, kKv * kHd}, rv(kD * kKv * kHd, 0.25f)});
            ts.push_back({p + "attn_output.weight",    {kH * kHd, kD},  rv(kH * kHd * kD, 0.25f)});
            ts.push_back({p + "attn_q_norm.weight",    {kHd},        std::vector<float>(kHd, 0.25f)});
            ts.push_back({p + "attn_k_norm.weight",    {kHd},        std::vector<float>(kHd, 0.25f)});
            ts.push_back({p + "ffn_norm.weight",       {kD},         std::vector<float>(kD, 1.0f)});
            ts.push_back({p + "ffn_gate.weight",       {kD, kF},     rv(kD * kF, 0.25f)});
            ts.push_back({p + "ffn_up.weight",         {kD, kF},     rv(kD * kF, 0.25f)});
            ts.push_back({p + "ffn_down.weight",       {kF, kD},     rv(kF * kD, 0.25f)});
        }
        tq3_gguf_bytes = serialize_gguf_v3(kvs, ts);
    }
    strix::Gemma4LoadOptions opts_cpu{};
    opts_cpu.force_cpu   = true;
    opts_cpu.max_seq_len = 64;
    opts_cpu.max_batch   = 16;

    strix::Gemma4LoadOptions opts_tq3 = opts_cpu;
    opts_tq3.force_cpu         = false;
    opts_tq3.use_fp16_kv       = true;
    opts_tq3.use_turboquant_kv = true;
    opts_tq3.shader_dir        = STRIX_DEFAULT_SHADER_DIR;

    strix::Gemma4Runner cpu, vk_tq3;
    std::string err;
    EXPECT_TRUE(cpu.init_from_buffer(opts_cpu, tq3_gguf_bytes.data(), tq3_gguf_bytes.size(), &err), "D3 E2E CPU init");
    EXPECT_TRUE(vk_tq3.init_from_buffer(opts_tq3, tq3_gguf_bytes.data(), tq3_gguf_bytes.size(), &err), "D3 E2E VK TQ3 init");
    if (vk_tq3.has_vulkan()) {
        const auto kvs = vk_tq3.kv_memory_stats();
        EXPECT_TRUE(kvs.kv_turboquant && kvs.lean_attn_streamk && kvs.host_kv_released,
                    "D3 E2E kv_memory_stats reports kv_turboquant=true, lean_attn_streamk=true, host_freed=true");
        const int32_t prompt[6] = {vf.bos_id, vf.turn_id, vf.tok_user, vf.tok_hello, vf.turn_end_id, vf.turn_id};
        const int32_t vocab = cpu.config().vocab_size;
        std::vector<float> lc(vocab), lt(vocab);
        EXPECT_TRUE(cpu.prefill(prompt, 6, 0, lc.data(), true), "D3 E2E CPU prefill");
        EXPECT_TRUE(vk_tq3.prefill(prompt, 6, 0, lt.data(), true), "D3 E2E VK TQ3 prefill");
        const double cos_p = cosine_sim(lc.data(), lt.data(), static_cast<size_t>(vocab));
        std::printf("  [D3 E2E Gemma4Runner TQ3] prefill cos=%.6f kv_savings=%.2f%%\n", cos_p, kvs.savings_pct());
        EXPECT_TRUE(cos_p >= 0.97, "D3 E2E Gemma4Runner TQ3 prefill cos >= 0.97 vs CPU F32");

        // Verify DraftTree verify + commit under TQ3
        strix::DraftTree tree{};
        tree.num_nodes = 3;
        tree.token_ids[0] = vf.tok_model; tree.parent_idx[0] = -1; tree.depth[0] = 0;
        tree.token_ids[1] = 20;           tree.parent_idx[1] = 0;  tree.depth[1] = 1;
        tree.token_ids[2] = 21;           tree.parent_idx[2] = 1;  tree.depth[2] = 2;
        tree.rebuild_masks();
        EXPECT_TRUE(cpu.forward_verify_tree(tree, 6, true), "D3 E2E CPU verify_tree");
        EXPECT_TRUE(vk_tq3.forward_verify_tree(tree, 6, true), "D3 E2E VK TQ3 verify_tree");
        const int32_t acc[2] = {0, 1};
        EXPECT_TRUE(cpu.commit_verify_path(acc, 2, 6), "D3 E2E CPU commit_verify_path");
        EXPECT_TRUE(vk_tq3.commit_verify_path(acc, 2, 6), "D3 E2E VK TQ3 commit_verify_path");
        cpu.forward_single(22, 8, lc.data(), true);
        vk_tq3.forward_single(22, 8, lt.data(), true);
        const double cos_d = cosine_sim(lc.data(), lt.data(), static_cast<size_t>(vocab));
        std::printf("  [D3 E2E Gemma4Runner TQ3] post-commit decode cos=%.6f\n", cos_d);
        EXPECT_TRUE(cos_d >= 0.97, "D3 E2E Gemma4Runner TQ3 post-commit decode cos >= 0.97 vs CPU F32");
    }
}

void test_phase_a_vulkan_prefill_kernels() {
    std::printf("[test] PhaseA-1. Vulkan WMMA (Q4_0/F16), Flash-Prefill (F32/FP16/TQ3 + staged SWA), & Grouped MoE Parity...\n");
    strix::VkRuntime rt;
    std::string vk_err;
    if (!rt.init(0, &vk_err)) {
        std::printf("[skip] PhaseA-1. Vulkan device unavailable (%s).\n", vk_err.c_str());
        return;
    }

    const std::string sdir = STRIX_DEFAULT_SHADER_DIR;
    auto f32_to_f16 = [](float f) -> uint16_t {
        uint32_t x = 0;
        std::memcpy(&x, &f, 4);
        const uint32_t s = (x >> 16) & 0x8000u;
        int32_t e = static_cast<int32_t>((x >> 23) & 0xFFu) - 127 + 15;
        uint32_t m = x & 0x007FFFFFu;
        if (e <= 0) return static_cast<uint16_t>(s);
        if (e >= 31) return static_cast<uint16_t>(s | 0x7C00u);
        return static_cast<uint16_t>(s | (static_cast<uint32_t>(e) << 10) | ((m + 0x0FFFu) >> 13));
    };
    auto f16_to_f32 = [](uint16_t h) -> float {
        const uint32_t s = static_cast<uint32_t>(h & 0x8000u) << 16;
        uint32_t e = (h >> 10) & 0x1Fu;
        uint32_t m = h & 0x03FFu;
        uint32_t bits = 0;
        if (e == 0u) {
            if (m == 0u) bits = s;
            else {
                e = 127u - 14u;
                while ((m & 0x0400u) == 0u) { m <<= 1; --e; }
                m &= 0x03FFu;
                bits = s | (e << 23) | (m << 13);
            }
        } else if (e == 31u) {
            bits = s | 0x7F800000u | (m << 13);
        } else {
            bits = s | ((e + 112u) << 23) | (m << 13);
        }
        float out = 0.0f;
        std::memcpy(&out, &bits, 4);
        return out;
    };

    // 1. Direct WMMA Q4_0 & F16 unit parity on non-tile-multiple dims (B=73, N=135, K=128)
    if (rt.caps().has_coop_matrix_f16) {
        struct PcXds { uint64_t w, x, u, y; uint32_t K, N, B, flags; };
        struct PcNoXds { uint64_t w, x, y; uint32_t K, N, B, flags; };
        std::string perr;
        auto p_q40 = rt.create_pipeline_from_file(sdir + "/gemm_wmma_q4_0.spv", sizeof(PcXds),   32, {}, &perr);
        auto p_f16 = rt.create_pipeline_from_file(sdir + "/gemm_wmma_f16.spv",  sizeof(PcNoXds), 32, {}, &perr);
        EXPECT_TRUE(p_q40.valid() && p_f16.valid(), "PhaseA WMMA Q4_0 and F16 pipelines loaded");
        if (p_q40.valid() && p_f16.valid()) {
            constexpr uint32_t B = 73u, N = 135u, K = 128u;
            uint32_t rng = 0xA1B2C3D4u;
            auto rf = [&](float sc) {
                rng = rng * 1664525u + 1013904223u;
                return (static_cast<float>(rng >> 8) * (1.0f / 16777216.0f) - 0.5f) * sc;
            };
            std::vector<float> X(B * K);
            for (float& v : X) v = rf(1.2f);

            // Build Q4_0 weights & exact dequantized reference
            const uint32_t nb = K / 32u;
            std::vector<uint8_t> Wq4(N * nb * 18u, 0u);
            std::vector<float>   Wq4_ref(N * K, 0.0f);
            std::vector<uint16_t> Wf16(N * K, 0u);
            std::vector<float>    Wf16_ref(N * K, 0.0f);
            for (uint32_t r = 0; r < N; ++r) {
                for (uint32_t b = 0; b < nb; ++b) {
                    uint8_t* blk = Wq4.data() + (r * nb + b) * 18u;
                    const uint16_t dh = f32_to_f16(0.05f + 0.02f * static_cast<float>((r + b) % 5u));
                    const float d = f16_to_f32(dh);
                    blk[0] = static_cast<uint8_t>(dh & 0xFFu);
                    blk[1] = static_cast<uint8_t>(dh >> 8);
                    for (uint32_t j = 0; j < 16u; ++j) {
                        rng = rng * 1664525u + 1013904223u;
                        const uint8_t lo = static_cast<uint8_t>((rng >> 16) & 0xFu);
                        const uint8_t hi = static_cast<uint8_t>((rng >> 20) & 0xFu);
                        blk[2u + j] = static_cast<uint8_t>(lo | (hi << 4));
                        Wq4_ref[r * K + b * 32u + j]       = (static_cast<float>(lo) - 8.0f) * d;
                        Wq4_ref[r * K + b * 32u + 16u + j] = (static_cast<float>(hi) - 8.0f) * d;
                    }
                }
                for (uint32_t k = 0; k < K; ++k) {
                    const uint16_t h = f32_to_f16(rf(0.6f));
                    Wf16[r * K + k]     = h;
                    Wf16_ref[r * K + k] = f16_to_f32(h);
                }
            }

            std::vector<float> Yq4_ref(B * N, 0.0f), Yf16_ref(B * N, 0.0f);
            for (uint32_t bi = 0; bi < B; ++bi) {
                for (uint32_t ni = 0; ni < N; ++ni) {
                    double sq = 0.0, sf = 0.0;
                    for (uint32_t ki = 0; ki < K; ++ki) {
                        sq += static_cast<double>(X[bi * K + ki]) * Wq4_ref[ni * K + ki];
                        sf += static_cast<double>(X[bi * K + ki]) * Wf16_ref[ni * K + ki];
                    }
                    Yq4_ref[bi * N + ni]  = static_cast<float>(sq);
                    Yf16_ref[bi * N + ni] = static_cast<float>(sf);
                }
            }

            auto bx   = rt.alloc_buffer(X.size() * sizeof(float), true, false);
            auto bwq4 = rt.alloc_buffer(Wq4.size(), true, false);
            auto bwf  = rt.alloc_buffer(Wf16.size() * sizeof(uint16_t), true, false);
            auto byq4 = rt.alloc_buffer(B * N * sizeof(float), true, false);
            auto byf  = rt.alloc_buffer(B * N * sizeof(float), true, false);
            rt.upload_to_buffer(bx,   X.data(),    X.size() * sizeof(float));
            rt.upload_to_buffer(bwq4, Wq4.data(),  Wq4.size());
            rt.upload_to_buffer(bwf,  Wf16.data(), Wf16.size() * sizeof(uint16_t));

            VkCommandBuffer cb = rt.alloc_command_buffer();
            rt.begin_cmd(cb, true);
            PcXds pcq{bwq4.bda, bx.bda, 0ULL, byq4.bda, K, N, B, 0u};
            rt.cmd_dispatch(cb, p_q40, &pcq, sizeof(pcq), (B + 63u) / 64u, (N + 127u) / 128u, 1u);
            PcNoXds pcf{bwf.bda, bx.bda, byf.bda, K, N, B, 0u};
            rt.cmd_dispatch(cb, p_f16, &pcf, sizeof(pcf), (B + 63u) / 64u, (N + 127u) / 128u, 1u);
            rt.cmd_barrier_host_read(cb);
            rt.end_cmd(cb);
            rt.submit_and_wait(cb);

            const auto* yq4 = static_cast<const float*>(byq4.host_ptr);
            const auto* yf  = static_cast<const float*>(byf.host_ptr);
            float max_q4 = 0.0f, max_f16 = 0.0f;
            for (size_t i = 0; i < B * N; ++i) {
                max_q4  = std::max(max_q4,  std::fabs(yq4[i] - Yq4_ref[i]));
                max_f16 = std::max(max_f16, std::fabs(yf[i]  - Yf16_ref[i]));
            }
            const double cos_q4  = cosine_sim(yq4, Yq4_ref.data(), B * N);
            const double cos_f16 = cosine_sim(yf,  Yf16_ref.data(), B * N);
            std::printf("  [WMMA_Q4_0 B=%u N=%u K=%u] max_abs=%.3e cos=%.8f\n", B, N, K, max_q4, cos_q4);
            std::printf("  [WMMA_F16  B=%u N=%u K=%u] max_abs=%.3e cos=%.8f\n", B, N, K, max_f16, cos_f16);
            EXPECT_TRUE(max_q4 <= 2e-2f && cos_q4 >= 0.99999, "gemm_wmma_q4_0 matches exact CPU reference");
            EXPECT_TRUE(max_f16 <= 2e-2f && cos_f16 >= 0.99999, "gemm_wmma_f16 matches exact CPU reference");

            rt.free_command_buffer(cb);
            rt.free_buffer(bx); rt.free_buffer(bwq4); rt.free_buffer(bwf);
            rt.free_buffer(byq4); rt.free_buffer(byf);
        }
        rt.destroy_pipeline(p_q40);
        rt.destroy_pipeline(p_f16);
    }

    // 2. Direct gemma4_attn_flash vs gemma4_attn_lean parity across F32/FP16/TQ3 + staged causal SWA (flags=8u)
    {
        struct PcTq3Pack {
            uint64_t k_src_addr, v_src_addr, k_dst_addr, v_dst_addr, aux_idx_addr;
            uint32_t n_kv_heads, head_dim, count, swa_cap, base_pos, sub_op;
            uint64_t k_mean_addr;
        };
        struct PcAttnLean {
            uint64_t q_addr, k_cache_addr, v_cache_addr, k_verify_addr, v_verify_addr, out_addr, partial_ml_addr, tree_mask_addr, node_pos_addr;
            uint32_t n_heads, n_kv_heads, head_dim, base_pos, batch, sliding_window, flags, n_splits;
            float attn_scale, softcap;
            uint32_t verify_node_idx, _pad;
            uint64_t k_mean_addr;
        };
        std::string perr;
        auto p_tq3_pack = rt.create_pipeline_from_file(sdir + "/gemma4_tq3_pack.spv", sizeof(PcTq3Pack), 0, {}, &perr);
        for (uint32_t kv_mode = 0u; kv_mode <= 2u; ++kv_mode) {
            for (int is_swa = 0; is_swa <= 1; ++is_swa) {
                const uint32_t kH       = 4u;
                const uint32_t kKvH     = 2u;
                const uint32_t kHd      = is_swa ? 256u : 512u;
                const uint32_t kBatch   = 40u;
                const uint32_t kBasePos = 19u;
                const uint32_t kSwa     = is_swa ? 48u : 0u;
                const uint32_t kCap     = is_swa ? kSwa : (kBasePos + kBatch);
                const uint32_t kFlags   = is_swa ? 8u : 0u;

                auto p_lean  = rt.create_pipeline_from_file(sdir + "/gemma4_attn_lean.spv", sizeof(PcAttnLean), 0, {{0, kv_mode}}, &perr);
                auto p_flash = rt.create_pipeline_from_file(sdir + "/gemma4_attn_flash.spv", sizeof(PcAttnLean), 32, {{0, kv_mode}, {1, is_swa ? 1u : 0u}}, &perr);
                strix::VkComputePipeline p_flash_wmma{};
                if (rt.caps().has_coop_matrix_f16) {
                    p_flash_wmma = rt.create_pipeline_from_file(sdir + "/gemma4_attn_flash_wmma.spv", sizeof(PcAttnLean), 32, {{0, kv_mode}, {1, is_swa ? 1u : 0u}}, &perr);
                    EXPECT_TRUE(p_flash_wmma.valid(), "PhaseA WMMA FlashAttention-2 pipeline loaded");
                }
                EXPECT_TRUE(p_lean.valid() && p_flash.valid(), "PhaseA lean and flash attention pipelines loaded");
                if (!p_lean.valid() || !p_flash.valid()) continue;

                uint32_t rng = 0x55AA1234u + kv_mode * 97u + static_cast<uint32_t>(is_swa) * 13u;
                auto rf = [&]() {
                    rng = rng * 1664525u + 1013904223u;
                    return (static_cast<float>(rng >> 8) * (1.0f / 16777216.0f) - 0.5f) * 0.4f;
                };
                std::vector<float> qh(kBatch * kH * kHd);
                std::vector<float> kf32(kCap * kKvH * kHd), vf32(kCap * kKvH * kHd);
                std::vector<uint16_t> kf16(kCap * kKvH * kHd), vf16(kCap * kKvH * kHd);
                std::vector<float> kver(kBatch * kKvH * kHd), vver(kBatch * kKvH * kHd);
                for (float& x : qh) x = rf();
                for (size_t i = 0; i < kf32.size(); ++i) {
                    kf32[i] = rf(); vf32[i] = rf();
                    kf16[i] = f32_to_f16(kf32[i]); vf16[i] = f32_to_f16(vf32[i]);
                }
                for (size_t i = 0; i < kver.size(); ++i) { kver[i] = rf(); vver[i] = rf(); }

                const size_t q_bytes = qh.size() * sizeof(float);
                const size_t kv_bytes = (kv_mode == 2u)
                    ? (static_cast<size_t>(kCap) * kKvH * strix::Gemma4Config::tq3_slot_bytes(kHd))
                    : (static_cast<size_t>(kCap) * kKvH * kHd * (kv_mode == 1u ? sizeof(uint16_t) : sizeof(float)));
                auto b_q    = rt.alloc_buffer(q_bytes, true, false);
                auto b_ks   = rt.alloc_buffer(kf32.size() * sizeof(float), true, false);
                auto b_vs   = rt.alloc_buffer(vf32.size() * sizeof(float), true, false);
                auto b_kc   = rt.alloc_buffer(kv_bytes, true, false);
                auto b_vc   = rt.alloc_buffer(kv_bytes, true, false);
                auto b_kv   = rt.alloc_buffer(kver.size() * sizeof(float), true, false);
                auto b_vv   = rt.alloc_buffer(vver.size() * sizeof(float), true, false);
                auto b_ol   = rt.alloc_buffer(q_bytes, true, false);
                auto b_of   = rt.alloc_buffer(q_bytes, true, false);
                auto b_ow   = rt.alloc_buffer(q_bytes, true, false);
                rt.upload_to_buffer(b_q, qh.data(), q_bytes);
                rt.upload_to_buffer(b_kv, kver.data(), kver.size() * sizeof(float));
                rt.upload_to_buffer(b_vv, vver.data(), vver.size() * sizeof(float));
                if (kv_mode == 0u) {
                    rt.upload_to_buffer(b_kc, kf32.data(), kv_bytes);
                    rt.upload_to_buffer(b_vc, vf32.data(), kv_bytes);
                } else if (kv_mode == 1u) {
                    rt.upload_to_buffer(b_kc, kf16.data(), kv_bytes);
                    rt.upload_to_buffer(b_vc, vf16.data(), kv_bytes);
                } else {
                    rt.upload_to_buffer(b_ks, kf32.data(), kf32.size() * sizeof(float));
                    rt.upload_to_buffer(b_vs, vf32.data(), vf32.size() * sizeof(float));
                }

                VkCommandBuffer cb = rt.alloc_command_buffer();
                rt.begin_cmd(cb, true);
                if (kv_mode == 2u) {
                    PcTq3Pack pcp{b_ks.bda, b_vs.bda, b_kc.bda, b_vc.bda, 0ULL, kKvH, kHd, kCap, 0u, 0u, 0u, 0ULL};
                    rt.cmd_dispatch(cb, p_tq3_pack, &pcp, sizeof(pcp), kCap * kKvH, 1u, 1u);
                    rt.cmd_barrier_compute(cb);
                }
                PcAttnLean pcl{b_q.bda, b_kc.bda, b_vc.bda, is_swa ? b_kv.bda : 0ULL, is_swa ? b_vv.bda : 0ULL,
                               b_ol.bda, 0ULL, 0ULL, 0ULL, kH, kKvH, kHd, kBasePos, kBatch, kSwa, kFlags, 1u, 1.0f, 50.0f, 0u, 0u, 0ULL};
                rt.cmd_dispatch(cb, p_lean, &pcl, sizeof(pcl), kBatch * kH, 1u, 1u);
                PcAttnLean pcf = pcl;
                pcf.out_addr = b_of.bda;
                rt.cmd_dispatch(cb, p_flash, &pcf, sizeof(pcf), (kBatch + 7u) / 8u, kH, 1u);
                if (p_flash_wmma.valid()) {
                    PcAttnLean pcw = pcl;
                    pcw.out_addr = b_ow.bda;
                    rt.cmd_dispatch(cb, p_flash_wmma, &pcw, sizeof(pcw), (kBatch + 31u) / 32u, kH, 1u);
                }
                rt.cmd_barrier_host_read(cb);
                rt.end_cmd(cb);
                rt.submit_and_wait(cb);

                const auto* ol = static_cast<const float*>(b_ol.host_ptr);
                const auto* of = static_cast<const float*>(b_of.host_ptr);
                float max_d = 0.0f;
                for (size_t i = 0; i < qh.size(); ++i) max_d = std::max(max_d, std::fabs(ol[i] - of[i]));
                const double cos_f = cosine_sim(ol, of, qh.size());
                std::printf("  [FlashAttn kv_mode=%u swa=%d hd=%u B=%u] max_abs=%.3e cos=%.8f\n",
                            kv_mode, is_swa, kHd, kBatch, max_d, cos_f);
                EXPECT_TRUE(max_d <= 5e-4f && cos_f >= 0.99999, "gemma4_attn_flash matches gemma4_attn_lean exactly");
                if (p_flash_wmma.valid()) {
                    const auto* ow = static_cast<const float*>(b_ow.host_ptr);
                    float max_w = 0.0f;
                    for (size_t i = 0; i < qh.size(); ++i) max_w = std::max(max_w, std::fabs(ol[i] - ow[i]));
                    const double cos_w = cosine_sim(ol, ow, qh.size());
                    std::printf("  [FlashAttnWMMA kv_mode=%u swa=%d hd=%u B=%u] max_abs=%.3e cos=%.8f\n",
                                kv_mode, is_swa, kHd, kBatch, max_w, cos_w);
                    EXPECT_TRUE(max_w <= 2e-3f && cos_w >= 0.9999, "gemma4_attn_flash_wmma matches gemma4_attn_lean");
                }

                rt.free_command_buffer(cb);
                rt.free_buffer(b_q); rt.free_buffer(b_ks); rt.free_buffer(b_vs);
                rt.free_buffer(b_kc); rt.free_buffer(b_vc); rt.free_buffer(b_kv); rt.free_buffer(b_vv);
                rt.free_buffer(b_ol); rt.free_buffer(b_of); rt.free_buffer(b_ow);
                rt.destroy_pipeline(p_lean);
                rt.destroy_pipeline(p_flash);
                rt.destroy_pipeline(p_flash_wmma);
            }
        }
        // 2b. Phase 5 Vulkan TQ3 + Key Centering parity & accuracy gate:
        //     - Tests online GPU per-head mean capture (sub_op==2) + centered pack (sub_op==0)
        //     - Verifies gemma4_attn_lean == gemma4_attn_flash == gemma4_attn_flash_wmma on BOTH
        //       softcap==0.0f AND softcap==50.0f (Gemma 4!) + staged SWA (flags=8u)
        //     - Proves centered TQ3 dramatically lowers output MSE vs uncentered TQ3 against F32 ground truth!
        for (float softcap_val : {0.0f, 50.0f}) {
            const uint32_t kH = 4u, kKvH = 2u, kHd = 256u, kBatch = 32u, kBasePos = 16u, kCap = kBasePos + kBatch;
            auto p_lean_f32 = rt.create_pipeline_from_file(sdir + "/gemma4_attn_lean.spv", sizeof(PcAttnLean), 0, {{0, 0u}}, &perr);
            auto p_lean_tq3 = rt.create_pipeline_from_file(sdir + "/gemma4_attn_lean.spv", sizeof(PcAttnLean), 0, {{0, 2u}}, &perr);
            auto p_fl_tq3   = rt.create_pipeline_from_file(sdir + "/gemma4_attn_flash.spv", sizeof(PcAttnLean), 32, {{0, 2u}, {1, 1u}}, &perr);
            strix::VkComputePipeline p_wm_tq3{};
            if (rt.caps().has_coop_matrix_f16) {
                p_wm_tq3 = rt.create_pipeline_from_file(sdir + "/gemma4_attn_flash_wmma.spv", sizeof(PcAttnLean), 32, {{0, 2u}, {1, 1u}}, &perr);
            }
            EXPECT_TRUE(p_lean_f32.valid() && p_lean_tq3.valid() && p_fl_tq3.valid(), "TQ3 Key Centering pipelines loaded");
            if (!p_lean_f32.valid() || !p_lean_tq3.valid() || !p_fl_tq3.valid()) continue;

            uint32_t rng = 0xC3A7E911u + static_cast<uint32_t>(softcap_val);
            auto rf = [&]() {
                rng = rng * 1664525u + 1013904223u;
                return (static_cast<float>(rng >> 8) * (1.0f / 16777216.0f) - 0.5f) * 0.5f;
            };
            std::vector<float> qh(kBatch * kH * kHd), kf32(kCap * kKvH * kHd), vf32(kCap * kKvH * kHd);
            for (float& x : qh) x = rf() * 6.0f;
            // Inject strong per-head per-channel DC bias (mimicking real RoPE/sink keys!)
            std::vector<float> dc_bias(kKvH * kHd);
            for (uint32_t h = 0; h < kKvH; ++h) {
                for (uint32_t d = 0; d < kHd; ++d) {
                    dc_bias[h * kHd + d] = ((d % 5u) == 0u ? 10.0f : ((d % 5u) == 1u ? -8.0f : 2.5f)) * (h == 0u ? 1.0f : -0.8f);
                }
            }
            for (uint32_t p = 0; p < kCap; ++p) {
                for (uint32_t h = 0; h < kKvH; ++h) {
                    for (uint32_t d = 0; d < kHd; ++d) {
                        kf32[(p * kKvH + h) * kHd + d] = dc_bias[h * kHd + d] + rf() * 2.0f;
                        vf32[(p * kKvH + h) * kHd + d] = rf();
                    }
                }
            }

            const size_t q_bytes  = qh.size() * sizeof(float);
            const size_t kv_f32_b = kf32.size() * sizeof(float);
            const size_t kv_tq3_b = static_cast<size_t>(kCap) * kKvH * strix::Gemma4Config::tq3_slot_bytes(kHd);
            const size_t km_bytes = static_cast<size_t>(kKvH) * kHd * sizeof(float);
            auto b_q    = rt.alloc_buffer(q_bytes, true, false);
            auto b_ks   = rt.alloc_buffer(kv_f32_b, true, false);
            auto b_vs   = rt.alloc_buffer(kv_f32_b, true, false);
            auto b_km   = rt.alloc_buffer(km_bytes, true, false);
            auto b_kc_c = rt.alloc_buffer(kv_tq3_b, true, false);
            auto b_vc_c = rt.alloc_buffer(kv_tq3_b, true, false);
            auto b_kc_u = rt.alloc_buffer(kv_tq3_b, true, false);
            auto b_vc_u = rt.alloc_buffer(kv_tq3_b, true, false);
            auto b_oref = rt.alloc_buffer(q_bytes, true, false);
            auto b_ou   = rt.alloc_buffer(q_bytes, true, false);
            auto b_oc_l = rt.alloc_buffer(q_bytes, true, false);
            auto b_oc_f = rt.alloc_buffer(q_bytes, true, false);
            auto b_oc_w = rt.alloc_buffer(q_bytes, true, false);
            rt.upload_to_buffer(b_q, qh.data(), q_bytes);
            rt.upload_to_buffer(b_ks, kf32.data(), kv_f32_b);
            rt.upload_to_buffer(b_vs, vf32.data(), kv_f32_b);

            VkCommandBuffer cb = rt.alloc_command_buffer();
            rt.begin_cmd(cb, true);
            // 1. Compute k_mean on GPU (sub_op==2)
            PcTq3Pack pcm{b_ks.bda, 0ULL, 0ULL, 0ULL, 0ULL, kKvH, kHd, kCap, 0u, 0u, 2u, b_km.bda};
            rt.cmd_dispatch(cb, p_tq3_pack, &pcm, sizeof(pcm), kKvH, 1u, 1u);
            rt.cmd_barrier_compute(cb);
            // 2. Pack centered & uncentered TQ3
            PcTq3Pack pcc{b_ks.bda, b_vs.bda, b_kc_c.bda, b_vc_c.bda, 0ULL, kKvH, kHd, kCap, 0u, 0u, 0u, b_km.bda};
            rt.cmd_dispatch(cb, p_tq3_pack, &pcc, sizeof(pcc), kCap * kKvH, 1u, 1u);
            PcTq3Pack pcu{b_ks.bda, b_vs.bda, b_kc_u.bda, b_vc_u.bda, 0ULL, kKvH, kHd, kCap, 0u, 0u, 0u, 0ULL};
            rt.cmd_dispatch(cb, p_tq3_pack, &pcu, sizeof(pcu), kCap * kKvH, 1u, 1u);
            rt.cmd_barrier_compute(cb);
            // 3. F32 reference + uncentered TQ3 + centered TQ3 (lean, flash, flash_wmma)
            const float ascale = 1.0f / std::sqrt(static_cast<float>(kHd));
            PcAttnLean pref{b_q.bda, b_ks.bda, b_vs.bda, 0ULL, 0ULL, b_oref.bda, 0ULL, 0ULL, 0ULL,
                            kH, kKvH, kHd, kBasePos, kBatch, 0u, 0u, 1u, ascale, softcap_val, 0u, 0u, 0ULL};
            rt.cmd_dispatch(cb, p_lean_f32, &pref, sizeof(pref), kBatch * kH, 1u, 1u);
            PcAttnLean pu = pref; pu.k_cache_addr = b_kc_u.bda; pu.v_cache_addr = b_vc_u.bda; pu.out_addr = b_ou.bda;
            rt.cmd_dispatch(cb, p_lean_tq3, &pu, sizeof(pu), kBatch * kH, 1u, 1u);
            PcAttnLean pcl = pref; pcl.k_cache_addr = b_kc_c.bda; pcl.v_cache_addr = b_vc_c.bda; pcl.out_addr = b_oc_l.bda; pcl.k_mean_addr = b_km.bda;
            rt.cmd_dispatch(cb, p_lean_tq3, &pcl, sizeof(pcl), kBatch * kH, 1u, 1u);
            PcAttnLean pcf = pcl; pcf.out_addr = b_oc_f.bda;
            rt.cmd_dispatch(cb, p_fl_tq3, &pcf, sizeof(pcf), (kBatch + 7u) / 8u, kH, 1u);
            if (p_wm_tq3.valid()) {
                PcAttnLean pcw = pcl; pcw.out_addr = b_oc_w.bda;
                rt.cmd_dispatch(cb, p_wm_tq3, &pcw, sizeof(pcw), (kBatch + 31u) / 32u, kH, 1u);
            }
            rt.cmd_barrier_host_read(cb);
            rt.end_cmd(cb);
            rt.submit_and_wait(cb);

            const auto* oref = static_cast<const float*>(b_oref.host_ptr);
            const auto* ou   = static_cast<const float*>(b_ou.host_ptr);
            const auto* ocl  = static_cast<const float*>(b_oc_l.host_ptr);
            const auto* ocf  = static_cast<const float*>(b_oc_f.host_ptr);
            double mse_u = 0.0, mse_c = 0.0;
            float max_lf = 0.0f;
            for (size_t i = 0; i < qh.size(); ++i) {
                const double eu = static_cast<double>(ou[i])  - static_cast<double>(oref[i]);
                const double ec = static_cast<double>(ocl[i]) - static_cast<double>(oref[i]);
                mse_u += eu * eu; mse_c += ec * ec;
                max_lf = std::max(max_lf, std::fabs(ocl[i] - ocf[i]));
            }
            mse_u /= static_cast<double>(qh.size());
            mse_c /= static_cast<double>(qh.size());
            const double cos_lf = cosine_sim(ocl, ocf, qh.size());
            const double cos_cr = cosine_sim(ocl, oref, qh.size());
            std::printf("  [TQ3+KeyCentering softcap=%.1f] OutMSE: uncentered=%.3e -> centered=%.3e (%.1fx lower!) | lean==flash cos=%.8f max=%.3e | vs_F32 cos=%.6f\n",
                        softcap_val, mse_u, mse_c, mse_u / std::max(mse_c, 1e-18), cos_lf, max_lf, cos_cr);
            EXPECT_TRUE(mse_c < mse_u * 0.10 && cos_cr >= 0.975, "TQ3+KeyCentering beats uncentered TQ3 >10x on DC-biased keys");
            EXPECT_TRUE(max_lf <= 5e-4f && cos_lf >= 0.99999, "TQ3+KeyCentering flash matches lean exactly");
            if (p_wm_tq3.valid()) {
                const auto* ocw = static_cast<const float*>(b_oc_w.host_ptr);
                float max_lw = 0.0f;
                for (size_t i = 0; i < qh.size(); ++i) max_lw = std::max(max_lw, std::fabs(ocl[i] - ocw[i]));
                const double cos_lw = cosine_sim(ocl, ocw, qh.size());
                std::printf("  [TQ3+KeyCentering WMMA softcap=%.1f] lean==wmma cos=%.8f max=%.3e\n", softcap_val, cos_lw, max_lw);
                EXPECT_TRUE(max_lw <= 2e-3f && cos_lw >= 0.9999, "TQ3+KeyCentering WMMA matches lean");
            }

            rt.free_command_buffer(cb);
            rt.free_buffer(b_q); rt.free_buffer(b_ks); rt.free_buffer(b_vs); rt.free_buffer(b_km);
            rt.free_buffer(b_kc_c); rt.free_buffer(b_vc_c); rt.free_buffer(b_kc_u); rt.free_buffer(b_vc_u);
            rt.free_buffer(b_oref); rt.free_buffer(b_ou); rt.free_buffer(b_oc_l); rt.free_buffer(b_oc_f); rt.free_buffer(b_oc_w);
            rt.destroy_pipeline(p_lean_f32); rt.destroy_pipeline(p_lean_tq3);
            rt.destroy_pipeline(p_fl_tq3); rt.destroy_pipeline(p_wm_tq3);
        }
        rt.destroy_pipeline(p_tq3_pack);
    }
    rt.destroy();

    // 3. End-to-end B=36 (>16) Q4_0 MoE prefill parity (WMMA Q4_0 + Grouped MoE Q4_0 + Flash-Prefill SWA/Global)
    const Gemma4VocabFixture vf = make_gemma4_vocab();
    const auto q40_bytes = build_q4_0_moe_gemma4_gguf(vf);
    strix::Gemma4LoadOptions opts_cpu{};
    opts_cpu.force_cpu   = true;
    opts_cpu.max_seq_len = 128;
    opts_cpu.max_batch   = 64;

    strix::Gemma4LoadOptions opts_vk = opts_cpu;
    opts_vk.force_cpu   = false;
    opts_vk.use_fp16_kv = true;
    opts_vk.shader_dir  = STRIX_DEFAULT_SHADER_DIR;

    strix::Gemma4Runner cpu, vk;
    std::string err;
    EXPECT_TRUE(cpu.init_from_buffer(opts_cpu, q40_bytes.data(), q40_bytes.size(), &err), "PhaseA MoE B=36 CPU init");
    EXPECT_TRUE(vk.init_from_buffer(opts_vk, q40_bytes.data(), q40_bytes.size(), &err), "PhaseA MoE B=36 VK init");
    if (vk.has_vulkan()) {
        std::vector<int32_t> prompt36(36);
        for (int32_t i = 0; i < 36; ++i) prompt36[static_cast<size_t>(i)] = (i * 7 + 3) % 60;
        const int32_t vocab = cpu.config().vocab_size;
        std::vector<float> lc(vocab), lv(vocab);
        EXPECT_TRUE(cpu.prefill(prompt36.data(), 36, 0, lc.data(), true), "PhaseA MoE B=36 CPU prefill");
        EXPECT_TRUE(vk.prefill(prompt36.data(), 36, 0, lv.data(), true), "PhaseA MoE B=36 VK prefill");
        float max_d = 0.0f;
        for (int32_t v = 0; v < vocab; ++v) max_d = std::max(max_d, std::fabs(lc[v] - lv[v]));
        const double cos_m = cosine_sim(lc.data(), lv.data(), static_cast<size_t>(vocab));
        std::printf("  [PhaseA MoE Q4_0 B=36 FP16-KV] max_abs=%.3e cos=%.6f\n", max_d, cos_m);
        EXPECT_TRUE(cos_m >= 0.999 && max_d <= 5e-2f, "PhaseA MoE Q4_0 B=36 (WMMA+GrpMoE+FlashSWA) matches CPU");
    }
}
#endif

void test_phase_a_e4b_scalar_kv_and_ple_gpu_parity() {
    std::printf("[test] PhaseA-2. Gemma 4 E4B (PLE=DIRECT F16+Q4_0, shared_kv=2, scalar assistant head_count_kv=2) Parity...\n");
    const Gemma4VocabFixture vf = make_gemma4_vocab();

    // E4B-style model: 4 layers ([SWA, Global, SWA-shared, Global-shared]), d=64, ffn=128, H=4, KVH=2,
    // hd_swa=32, hd_glob=64, sliding_window=16, shared_kv_layers=2, ple_dim=32, F16 per_layer_model_proj!
    constexpr int32_t kL = 4, kD = 64, kF = 128, kH = 4, kKv = 2, kHdS = 32, kHdG = 64, kPle = 32, kV = 64;
    uint32_t rng = 0xE4B02026u;
    auto rv = [&](size_t n, float sc) {
        std::vector<float> v(n);
        for (size_t i = 0; i < n; ++i) {
            rng = rng * 1664525u + 1013904223u;
            v[i] = (static_cast<float>(rng >> 8) * (1.0f / 16777216.0f) - 0.5f) * sc;
        }
        return v;
    };
    auto f32_to_f16 = [](float f) -> uint16_t {
        uint32_t x = 0;
        std::memcpy(&x, &f, 4);
        const uint32_t s = (x >> 16) & 0x8000u;
        int32_t e = static_cast<int32_t>((x >> 23) & 0xFFu) - 127 + 15;
        uint32_t m = x & 0x007FFFFFu;
        if (e <= 0) return static_cast<uint16_t>(s);
        if (e >= 31) return static_cast<uint16_t>(s | 0x7C00u);
        return static_cast<uint16_t>(s | (static_cast<uint32_t>(e) << 10) | ((m + 0x0FFFu) >> 13));
    };
    auto make_f16 = [&](size_t n, float sc) -> std::vector<uint8_t> {
        std::vector<uint8_t> out(n * 2u);
        for (size_t i = 0; i < n; ++i) {
            rng = rng * 1664525u + 1013904223u;
            const float f = (static_cast<float>(rng >> 8) * (1.0f / 16777216.0f) - 0.5f) * sc;
            const uint16_t h = f32_to_f16(f);
            out[2u * i + 0u] = static_cast<uint8_t>(h & 0xFFu);
            out[2u * i + 1u] = static_cast<uint8_t>(h >> 8);
        }
        return out;
    };
    auto make_q4_0 = [&](int32_t rows, int32_t cols) -> std::vector<uint8_t> {
        const size_t nb = static_cast<size_t>(cols / 32);
        std::vector<uint8_t> out(static_cast<size_t>(rows) * nb * 18u, 0u);
        for (int32_t r = 0; r < rows; ++r) {
            for (size_t b = 0; b < nb; ++b) {
                uint8_t* blk = out.data() + (static_cast<size_t>(r) * nb + b) * 18u;
                const uint16_t dh = f32_to_f16(0.03f);
                blk[0] = static_cast<uint8_t>(dh & 0xFFu);
                blk[1] = static_cast<uint8_t>(dh >> 8);
                for (size_t j = 0; j < 16u; ++j) {
                    rng = rng * 1664525u + 1013904223u;
                    blk[2u + j] = static_cast<uint8_t>((rng >> 16) & 0xFFu);
                }
            }
        }
        return out;
    };
    auto ones = [](size_t n, float val = 1.0f) { return std::vector<float>(n, val); };

    std::vector<GgufKvDef> kvs;
    kvs.push_back({"general.architecture", GgufKvDef::Str, "gemma4"});
    kvs.push_back({"gemma4.block_count", GgufKvDef::U32, "", static_cast<uint32_t>(kL)});
    kvs.push_back({"gemma4.embedding_length", GgufKvDef::U32, "", static_cast<uint32_t>(kD)});
    kvs.push_back({"gemma4.embedding_length_per_layer_input", GgufKvDef::U32, "", static_cast<uint32_t>(kPle)});
    kvs.push_back({"gemma4.feed_forward_length", GgufKvDef::U32, "", static_cast<uint32_t>(kF)});
    kvs.push_back({"gemma4.attention.head_count", GgufKvDef::U32, "", static_cast<uint32_t>(kH)});
    kvs.push_back({"gemma4.attention.head_count_kv", GgufKvDef::U32, "", static_cast<uint32_t>(kKv)});
    kvs.push_back({"gemma4.attention.key_length_swa", GgufKvDef::U32, "", static_cast<uint32_t>(kHdS)});
    kvs.push_back({"gemma4.attention.key_length", GgufKvDef::U32, "", static_cast<uint32_t>(kHdG)});
    kvs.push_back({"gemma4.attention.sliding_window", GgufKvDef::U32, "", 16u});
    kvs.push_back({"gemma4.attention.sliding_window_pattern", GgufKvDef::BoolArr, "", 0u, 0.0f, {true, false, true, false}});
    kvs.push_back({"gemma4.attention.shared_kv_layers", GgufKvDef::U32, "", 2u});
    kvs.push_back({"gemma4.attention.layer_norm_rms_epsilon", GgufKvDef::F32, "", 0u, 1e-6f});
    kvs.push_back({"gemma4.final_logit_softcapping", GgufKvDef::F32, "", 0u, 30.0f});
    kvs.push_back({"gemma4.rope.freq_base_swa", GgufKvDef::F32, "", 0u, 10000.0f});
    kvs.push_back({"gemma4.rope.freq_base", GgufKvDef::F32, "", 0u, 1000000.0f});
    kvs.push_back({"tokenizer.ggml.model", GgufKvDef::Str, "llama"});
    kvs.push_back({"tokenizer.ggml.bos_token_id", GgufKvDef::U32, "", static_cast<uint32_t>(vf.bos_id)});
    kvs.push_back({"tokenizer.ggml.eos_token_id", GgufKvDef::U32, "", static_cast<uint32_t>(vf.eos_id)});
    kvs.push_back({"tokenizer.ggml.padding_token_id", GgufKvDef::U32, "", static_cast<uint32_t>(vf.pad_id)});
    kvs.push_back({"tokenizer.ggml.tokens", GgufKvDef::StrArr, "", 0u, 0.0f, {}, vf.tokens});
    kvs.push_back({"tokenizer.ggml.token_type", GgufKvDef::I32Arr, "", 0u, 0.0f, {}, {}, vf.types});

    std::vector<GgufTensorDef> ts;
    ts.push_back({"token_embd.weight", {kD, kV}, {}, 2u, make_q4_0(kV, kD)});
    ts.push_back({"output_norm.weight", {kD}, ones(kD)});
    ts.push_back({"per_layer_model_proj.weight", {kD, kL * kPle}, {}, 1u /* F16 */, make_f16(static_cast<size_t>(kD) * kL * kPle, 0.25f)});
    ts.push_back({"per_layer_proj_norm.weight", {kPle}, ones(kPle, 0.95f)});
    ts.push_back({"per_layer_token_embd.weight", {kL * kPle, kV}, {}, 1u /* F16 */, make_f16(static_cast<size_t>(kL * kPle) * kV, 0.25f)});
    for (int32_t l = 0; l < kL; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        const int32_t hd = (l % 2 == 0) ? kHdS : kHdG;
        ts.push_back({p + "attn_norm.weight", {kD}, ones(kD)});
        ts.push_back({p + "attn_q.weight", {kD, static_cast<uint64_t>(kH * hd)}, {}, 2u, make_q4_0(kH * hd, kD)});
        if (l < 2) {
            ts.push_back({p + "attn_k.weight", {kD, static_cast<uint64_t>(kKv * hd)}, {}, 2u, make_q4_0(kKv * hd, kD)});
            if (l == 0) {
                ts.push_back({p + "attn_v.weight", {kD, static_cast<uint64_t>(kKv * hd)}, {}, 2u, make_q4_0(kKv * hd, kD)});
            }
            ts.push_back({p + "attn_k_norm.weight", {static_cast<uint64_t>(hd)}, ones(hd)});
        }
        ts.push_back({p + "attn_output.weight", {static_cast<uint64_t>(kH * hd), kD}, {}, 2u, make_q4_0(kD, kH * hd)});
        ts.push_back({p + "attn_q_norm.weight", {static_cast<uint64_t>(hd)}, ones(hd)});
        ts.push_back({p + "post_attention_norm.weight", {kD}, ones(kD, 0.95f)});
        ts.push_back({p + "ffn_norm.weight", {kD}, ones(kD)});
        ts.push_back({p + "ffn_gate.weight", {kD, kF}, {}, 2u, make_q4_0(kF, kD)});
        ts.push_back({p + "ffn_up.weight",   {kD, kF}, {}, 2u, make_q4_0(kF, kD)});
        ts.push_back({p + "ffn_down.weight", {kF, kD}, {}, 2u, make_q4_0(kD, kF)});
        ts.push_back({p + "post_ffw_norm.weight", {kD}, ones(kD, 0.95f)});
        ts.push_back({p + "inp_gate.weight", {kD, kPle}, {}, 2u, make_q4_0(kPle, kD)});
        ts.push_back({p + "proj.weight",     {kPle, kD}, {}, 2u, make_q4_0(kD, kPle)});
        ts.push_back({p + "post_norm.weight", {kD}, ones(kD, 0.9f)});
        ts.push_back({p + "layer_output_scale.weight", {1}, {0.9f}});
    }
    const std::vector<uint8_t> e4b_bytes = serialize_gguf_v3(kvs, ts);

    // Build gemma4-assistant sidecar with SCALAR attention.head_count_kv=2 (exact mtp-gemma-4-E4B-it-F16.gguf schema!)
    constexpr int32_t kDa = 32, kFfnA = 64;
    std::vector<GgufKvDef> akvs;
    akvs.push_back({"general.architecture", GgufKvDef::Str, "gemma4-assistant"});
    akvs.push_back({"gemma4-assistant.block_count", GgufKvDef::U32, "", 2u});
    akvs.push_back({"gemma4-assistant.embedding_length", GgufKvDef::U32, "", static_cast<uint32_t>(kDa)});
    akvs.push_back({"gemma4-assistant.embedding_length_out", GgufKvDef::U32, "", static_cast<uint32_t>(kD)});
    akvs.push_back({"gemma4-assistant.feed_forward_length", GgufKvDef::U32, "", static_cast<uint32_t>(kFfnA)});
    akvs.push_back({"gemma4-assistant.attention.head_count", GgufKvDef::U32, "", static_cast<uint32_t>(kH)});
    akvs.push_back({"gemma4-assistant.attention.head_count_kv", GgufKvDef::U32, "", static_cast<uint32_t>(kKv)}); // SCALAR!
    akvs.push_back({"gemma4-assistant.attention.sliding_window_pattern", GgufKvDef::BoolArr, "", 0u, 0.0f, {true, false}});
    akvs.push_back({"gemma4-assistant.attention.sliding_window", GgufKvDef::U32, "", 16u});
    akvs.push_back({"gemma4-assistant.attention.key_length_swa", GgufKvDef::U32, "", static_cast<uint32_t>(kHdS)});
    akvs.push_back({"gemma4-assistant.attention.key_length", GgufKvDef::U32, "", static_cast<uint32_t>(kHdG)});
    akvs.push_back({"gemma4-assistant.rope.dimension_count_swa", GgufKvDef::U32, "", static_cast<uint32_t>(kHdS)});
    akvs.push_back({"gemma4-assistant.rope.dimension_count", GgufKvDef::U32, "", static_cast<uint32_t>(kHdG)});
    akvs.push_back({"gemma4-assistant.rope.freq_base_swa", GgufKvDef::F32, "", 0u, 10000.0f});
    akvs.push_back({"gemma4-assistant.rope.freq_base", GgufKvDef::F32, "", 0u, 1000000.0f});
    akvs.push_back({"gemma4-assistant.attention.layer_norm_rms_epsilon", GgufKvDef::F32, "", 0u, 1e-6f});
    akvs.push_back({"gemma4-assistant.attention_scale", GgufKvDef::F32, "", 0u, 1.0f});

    std::vector<GgufTensorDef> ats = {
        {"nextn.pre_projection.weight",  {2 * kD, kDa}, {}, 1u, make_f16(static_cast<size_t>(2 * kD) * kDa, 0.25f)},
        {"nextn.post_projection.weight", {kDa, kD},     {}, 1u, make_f16(static_cast<size_t>(kDa) * kD, 0.25f)},
        {"output_norm.weight",           {kDa},         ones(kDa)},
        {"token_embd.weight",            {kDa, kV},     {}, 1u, make_f16(static_cast<size_t>(kDa) * kV, 0.25f)},
    };
    for (int32_t l = 0; l < 2; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        const int32_t hd = (l == 0) ? kHdS : kHdG;
        ats.push_back({p + "attn_norm.weight",           {kDa}, ones(kDa)});
        ats.push_back({p + "attn_q.weight",              {kDa, static_cast<uint64_t>(kH * hd)}, {}, 1u, make_f16(static_cast<size_t>(kDa) * kH * hd, 0.25f)});
        ats.push_back({p + "attn_q_norm.weight",         {static_cast<uint64_t>(hd)}, ones(hd)});
        ats.push_back({p + "attn_output.weight",         {static_cast<uint64_t>(kH * hd), kDa}, {}, 1u, make_f16(static_cast<size_t>(kH * hd) * kDa, 0.25f)});
        ats.push_back({p + "post_attention_norm.weight", {kDa}, ones(kDa, 0.95f)});
        ats.push_back({p + "ffn_norm.weight",            {kDa}, ones(kDa)});
        ats.push_back({p + "ffn_gate.weight",            {kDa, kFfnA}, {}, 1u, make_f16(static_cast<size_t>(kDa) * kFfnA, 0.25f)});
        ats.push_back({p + "ffn_up.weight",              {kDa, kFfnA}, {}, 1u, make_f16(static_cast<size_t>(kDa) * kFfnA, 0.25f)});
        ats.push_back({p + "ffn_down.weight",            {kFfnA, kDa}, {}, 1u, make_f16(static_cast<size_t>(kFfnA) * kDa, 0.25f)});
        ats.push_back({p + "post_ffw_norm.weight",       {kDa}, ones(kDa, 0.95f)});
    }
    const std::vector<uint8_t> e4b_assist_bytes = serialize_gguf_v3(akvs, ats);

    strix::Gemma4LoadOptions opts_cpu{};
    opts_cpu.force_cpu         = true;
    opts_cpu.max_seq_len       = 128;
    opts_cpu.max_batch         = 64;
    opts_cpu.use_mtp_shortlist = false;

    strix::Gemma4Runner cpu_e4b;
    std::string err;
    EXPECT_TRUE(cpu_e4b.init_from_buffer(opts_cpu, e4b_bytes.data(), e4b_bytes.size(), &err), "E4B CPU init");
    EXPECT_TRUE(cpu_e4b.load_mtp_sidecar_buffer(e4b_assist_bytes.data(), e4b_assist_bytes.size(), &err),
                "E4B scalar head_count_kv=2 gemma4-assistant load (CPU)");
    EXPECT_TRUE(cpu_e4b.has_mtp(), "E4B CPU has_mtp() == true");

    std::vector<int32_t> prompt40(40);
    for (int32_t i = 0; i < 40; ++i) prompt40[static_cast<size_t>(i)] = (i * 5 + 11) % 60;
    std::vector<float> lc(kV);
    EXPECT_TRUE(cpu_e4b.prefill(prompt40.data(), 40, 0, lc.data(), true), "E4B CPU 40-tok prefill");

#if STRIX_HAS_VULKAN
    strix::Gemma4LoadOptions opts_vk = opts_cpu;
    opts_vk.force_cpu   = false;
    opts_vk.use_fp16_kv = true;
    opts_vk.shader_dir  = STRIX_DEFAULT_SHADER_DIR;
    strix::Gemma4Runner vk_e4b;
    if (vk_e4b.init_from_buffer(opts_vk, e4b_bytes.data(), e4b_bytes.size(), &err) && vk_e4b.has_vulkan()) {
        EXPECT_TRUE(vk_e4b.load_mtp_sidecar_buffer(e4b_assist_bytes.data(), e4b_assist_bytes.size(), &err),
                    "E4B scalar head_count_kv=2 gemma4-assistant load (Vulkan)");
        EXPECT_TRUE(vk_e4b.has_mtp_gpu(), "E4B Vulkan scalar head_count_kv=2 gemma4-assistant has_mtp_gpu() == true");
        std::vector<float> lv(kV);
        EXPECT_TRUE(vk_e4b.prefill(prompt40.data(), 40, 0, lv.data(), true),
                    "E4B Vulkan 40-tok prefill (GPU PLE=DIRECT F16 + WMMA + FlashSWA + shared_kv=2)");
        float max_d = 0.0f;
        for (int32_t v = 0; v < kV; ++v) max_d = std::max(max_d, std::fabs(lc[v] - lv[v]));
        const double cos_e4b = cosine_sim(lc.data(), lv.data(), static_cast<size_t>(kV));
        std::printf("  [PhaseA E4B PLE=DIRECT GPU B=40] max_abs=%.3e cos=%.6f\n", max_d, cos_e4b);
        EXPECT_TRUE(cos_e4b >= 0.999 && max_d <= 5e-2f,
                    "E4B Vulkan GPU PLE=DIRECT + FlashSWA + shared_kv=2 matches CPU (cos >= 0.999)");

        // Verify greedy decode with scalar-KV F16 assistant MTP active on Vulkan GPU
        cpu_e4b.reset();
        vk_e4b.reset();
        cpu_e4b.set_mtp_depth(3);
        vk_e4b.set_mtp_depth(3);
        strix_gen_params_t gp{};
        gp.max_tokens  = 8;
        gp.temperature = 0.0f;
        gp.top_k       = 1;
        std::vector<int32_t> tc, tv;
        auto cb = [](int32_t tok, const char*, void* ud) -> int {
            static_cast<std::vector<int32_t>*>(ud)->push_back(tok);
            return 0;
        };
        strix_metrics_t mv{};
        cpu_e4b.generate(prompt40.data(), 20, gp, cb, &tc, nullptr);
        vk_e4b.generate(prompt40.data(), 20, gp, cb, &tv, &mv);
        EXPECT_TRUE(!tc.empty() && tc == tv && mv.mtp_rounds > 0,
                    "E4B Vulkan GPU PLE=DIRECT + scalar-KV F16 assistant MTP greedy decode == CPU");
    }
#endif
}

#if STRIX_HAS_VULKAN
void test_pr_a_wave32_ops_and_lean_attn_ctx1024() {
    std::printf("[test] PR-A. Wave32 gemma4_ops (RMSNorm + Router TopK Tie-Break) & Zero-Barrier LeanAttn Parity...\n");
    strix::VkRuntime rt;
    std::string vk_err;
    if (!rt.init(0, &vk_err)) {
        std::printf("  [skip] no Vulkan device: %s\n", vk_err.c_str());
        return;
    }
    const std::string sdir = STRIX_DEFAULT_SHADER_DIR;
    struct PcOps {
        uint64_t a, b, c, d, e;
        uint32_t mode, sub_op, p0, p1, p2, p3;
        float f0, f1;
    };
    struct PcLean {
        uint64_t q, kc, vc, kv, vv, out, pml, tm, np;
        uint32_t nh, nkvh, hd, bpos, batch, swa, flags, nsplits;
        float scale, softcap;
        uint32_t vnode, pad;
    };
    struct PcRed {
        uint64_t po, pml, out;
        uint32_t total_heads, hd, nsplits, pad;
    };

    auto p_ops   = rt.create_pipeline_from_file(sdir + "/gemma4_ops.spv", sizeof(PcOps), 32, {}, &vk_err);
    auto p_l256  = rt.create_pipeline_from_file(sdir + "/gemma4_attn_lean.spv", sizeof(PcLean), 32, {{0, 0u}, {1, 1u}}, &vk_err);
    auto p_l512  = rt.create_pipeline_from_file(sdir + "/gemma4_attn_lean.spv", sizeof(PcLean), 32, {{0, 1u}, {1, 0u}}, &vk_err);
    auto p_red   = rt.create_pipeline_from_file(sdir + "/gemma4_attn_reduce.spv", sizeof(PcRed), 0, {}, &vk_err);
    EXPECT_TRUE(p_ops.valid() && p_l256.valid() && p_l512.valid() && p_red.valid(),
                "PR-A pipelines load cleanly");
    if (!p_ops.valid() || !p_l256.valid() || !p_l512.valid() || !p_red.valid()) return;

    VkCommandBuffer cb = rt.alloc_command_buffer();

    // 1. Router Mode 4 Wave32 fast path (nExp=128) + exact lowest-index tie-break + general fallback (nExp=300)
    for (uint32_t nExp : {128u, 300u}) {
        const uint32_t topK = 8u;
        auto b_in   = rt.alloc_buffer(nExp * sizeof(float), true, false);
        auto b_bias = rt.alloc_buffer(nExp * sizeof(float), true, false);
        auto b_ids  = rt.alloc_buffer(topK * sizeof(uint32_t), true, false);
        auto b_wts  = rt.alloc_buffer(topK * sizeof(float), true, false);
        auto b_prob = rt.alloc_buffer(nExp * sizeof(float), true, false);
        float* in_p   = static_cast<float*>(b_in.host_ptr);
        float* bias_p = static_cast<float*>(b_bias.host_ptr);
        for (uint32_t e = 0; e < nExp; ++e) {
            in_p[e]   = std::sin(static_cast<float>(e) * 0.37f) * 1.5f;
            bias_p[e] = std::cos(static_cast<float>(e) * 0.19f) * 0.25f;
        }
        // Inject deliberate exact ties at indices 5, 37, 69, 101 (same lane across 4 strides!)
        in_p[5] = in_p[37] = in_p[69] = in_p[101] = 4.25f;
        bias_p[5] = bias_p[37] = bias_p[69] = bias_p[101] = 0.0f;

        // Exact CPU reference
        std::vector<float> probs(nExp);
        float mx = -1e30f;
        for (uint32_t e = 0; e < nExp; ++e) mx = std::max(mx, in_p[e] + bias_p[e]);
        float s = 0.0f;
        for (uint32_t e = 0; e < nExp; ++e) { probs[e] = std::exp(in_p[e] + bias_p[e] - mx); s += probs[e]; }
        for (uint32_t e = 0; e < nExp; ++e) probs[e] /= s;
        std::vector<uint32_t> ref_ids(topK);
        std::vector<float> ref_wts(topK);
        float ws = 0.0f;
        for (uint32_t k = 0; k < topK; ++k) {
            float bp = -1.0f; uint32_t be = 0u;
            for (uint32_t e = 0; e < nExp; ++e) {
                if (probs[e] > bp) { bp = probs[e]; be = e; }
            }
            ref_ids[k] = be; ref_wts[k] = bp; ws += bp; probs[be] = -2.0f;
        }
        for (uint32_t k = 0; k < topK; ++k) ref_wts[k] /= ws;

        rt.begin_cmd(cb, true);
        PcOps pc{b_in.bda, b_bias.bda, b_ids.bda, b_wts.bda, b_prob.bda, 4u, 0u, nExp, topK, 1u, 0u, 0.0f, 0.0f};
        rt.cmd_dispatch(cb, p_ops, &pc, sizeof(pc), 1u, 1u, 1u);
        rt.end_cmd(cb);
        rt.submit_and_wait(cb);

        const uint32_t* gpu_ids = static_cast<const uint32_t*>(b_ids.host_ptr);
        const float*    gpu_wts = static_cast<const float*>(b_wts.host_ptr);
        bool ids_ok = true;
        float max_wdiff = 0.0f;
        for (uint32_t k = 0; k < topK; ++k) {
            if (gpu_ids[k] != ref_ids[k]) ids_ok = false;
            max_wdiff = std::max(max_wdiff, std::fabs(gpu_wts[k] - ref_wts[k]));
        }
        EXPECT_TRUE(ids_ok && max_wdiff < 1e-5f,
                    (nExp == 128u) ? "PR-A Wave32 router Mode 4 (nExp=128) exact tie-break == CPU"
                                   : "PR-A router Mode 4 fallback (nExp=300) exact tie-break == CPU");
        rt.free_buffer(b_prob); rt.free_buffer(b_wts); rt.free_buffer(b_ids);
        rt.free_buffer(b_bias); rt.free_buffer(b_in);
    }

    // 2. Zero-barrier LeanAttn Stream-K split parity at ctx=600 (hd=256 F32 & hd=512 FP16)
    auto test_lean = [&](uint32_t hd, bool fp16) {
        const uint32_t nh = 4u, nkvh = 2u, ctx = 600u, nsplits = 5u;
        auto b_q   = rt.alloc_buffer(nh * hd * sizeof(float), true, false);
        auto b_kc  = rt.alloc_buffer(ctx * nkvh * hd * (fp16 ? 2u : 4u), true, false);
        auto b_vc  = rt.alloc_buffer(ctx * nkvh * hd * (fp16 ? 2u : 4u), true, false);
        auto b_po  = rt.alloc_buffer(nh * nsplits * hd * sizeof(float), true, false);
        auto b_pml = rt.alloc_buffer(nh * nsplits * 2u * sizeof(float), true, false);
        auto b_out = rt.alloc_buffer(nh * hd * sizeof(float), true, false);

        float* qp = static_cast<float*>(b_q.host_ptr);
        for (uint32_t i = 0; i < nh * hd; ++i) qp[i] = std::sin(static_cast<float>(i) * 0.13f) * 0.25f;

        auto f32_to_f16 = [](float f) -> uint16_t {
            uint32_t bits = 0; std::memcpy(&bits, &f, 4);
            uint32_t sign = (bits >> 16) & 0x8000u;
            int32_t exp = static_cast<int32_t>((bits >> 23) & 0xFFu) - 112;
            uint32_t man = bits & 0x7FFFFFu;
            if (exp <= 0) return static_cast<uint16_t>(sign);
            if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
            return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | (man >> 13));
        };
        auto f16_to_f32 = [](uint16_t h) -> float {
            uint32_t s = static_cast<uint32_t>(h & 0x8000u) << 16;
            uint32_t e = (h >> 10) & 0x1Fu, m = h & 0x3FFu;
            uint32_t bits = (e == 0u) ? s : (s | ((e + 112u) << 23) | (m << 13));
            float out = 0.0f; std::memcpy(&out, &bits, 4); return out;
        };

        std::vector<float> k_ref(ctx * nkvh * hd), v_ref(ctx * nkvh * hd);
        for (size_t i = 0; i < k_ref.size(); ++i) {
            float kv = std::cos(static_cast<float>(i) * 0.071f) * 0.3f;
            float vv = std::sin(static_cast<float>(i) * 0.053f) * 0.4f;
            if (fp16) {
                uint16_t kh = f32_to_f16(kv), vh = f32_to_f16(vv);
                static_cast<uint16_t*>(b_kc.host_ptr)[i] = kh;
                static_cast<uint16_t*>(b_vc.host_ptr)[i] = vh;
                k_ref[i] = f16_to_f32(kh);
                v_ref[i] = f16_to_f32(vh);
            } else {
                static_cast<float*>(b_kc.host_ptr)[i] = kv;
                static_cast<float*>(b_vc.host_ptr)[i] = vv;
                k_ref[i] = kv;
                v_ref[i] = vv;
            }
        }

        rt.begin_cmd(cb, true);
        PcLean pcl{b_q.bda, b_kc.bda, b_vc.bda, 0, 0, b_po.bda, b_pml.bda, 0, 0,
                   nh, nkvh, hd, ctx - 1u, 1u, 0u, 0u, nsplits, 1.0f, 50.0f, 0u, 0u};
        rt.cmd_dispatch(cb, fp16 ? p_l512 : p_l256, &pcl, sizeof(pcl), nh * nsplits, 1u, 1u);
        rt.cmd_barrier_compute(cb);
        PcRed pcr{b_po.bda, b_pml.bda, b_out.bda, nh, hd, nsplits, 0u};
        rt.cmd_dispatch(cb, p_red, &pcr, sizeof(pcr), nh, 1u, 1u);
        rt.end_cmd(cb);
        rt.submit_and_wait(cb);

        // Exact CPU attention reference
        float max_err = 0.0f;
        const float* gout = static_cast<const float*>(b_out.host_ptr);
        for (uint32_t h = 0; h < nh; ++h) {
            uint32_t kvh = h / (nh / nkvh);
            std::vector<float> sc(ctx);
            float mx = -1e30f;
            for (uint32_t p = 0; p < ctx; ++p) {
                float dp = 0.0f;
                for (uint32_t d = 0; d < hd; ++d) dp += qp[h * hd + d] * k_ref[(p * nkvh + kvh) * hd + d];
                float s = 50.0f * std::tanh(dp / 50.0f);
                sc[p] = s; mx = std::max(mx, s);
            }
            float ls = 0.0f;
            for (uint32_t p = 0; p < ctx; ++p) { sc[p] = std::exp(sc[p] - mx); ls += sc[p]; }
            for (uint32_t d = 0; d < hd; ++d) {
                float ref = 0.0f;
                for (uint32_t p = 0; p < ctx; ++p) ref += (sc[p] / ls) * v_ref[(p * nkvh + kvh) * hd + d];
                max_err = std::max(max_err, std::fabs(gout[h * hd + d] - ref));
            }
        }
        std::printf("  [PR-A LeanAttn hd=%u %s ctx=%u splits=%u] max_abs=%.3e\n",
                    hd, fp16 ? "FP16" : "F32", ctx, nsplits, max_err);
        EXPECT_TRUE(max_err < (fp16 ? 2e-3f : 1e-4f),
                    fp16 ? "PR-A Zero-Barrier LeanAttn FP16 hd=512 ctx=600 splits=5 == CPU"
                         : "PR-A Zero-Barrier LeanAttn F32 hd=256 ctx=600 splits=5 == CPU");

        rt.free_buffer(b_out); rt.free_buffer(b_pml); rt.free_buffer(b_po);
        rt.free_buffer(b_vc);  rt.free_buffer(b_kc);  rt.free_buffer(b_q);
    };
    test_lean(256u, false);
    test_lean(512u, true);

    rt.free_command_buffer(cb);
    rt.destroy_pipeline(p_red);
    rt.destroy_pipeline(p_l512);
    rt.destroy_pipeline(p_l256);
    rt.destroy_pipeline(p_ops);
    rt.destroy();
}

void test_pr_b_dp4a_indirect_moe_frspec_argmax() {
    std::printf("[TEST] test_pr_b_dp4a_indirect_moe_frspec_argmax...\n");

    // 1. Validate embedded FR-Spec top-32K table (zero duplicates, bounds, key Gemma 4 punctuation/digit IDs)
    {
        EXPECT_TRUE(strix::kGemma4FrSpecTop32KCount == 32768u, "FR-Spec table has 32768 entries");
        std::vector<uint8_t> seen(262144u, 0u);
        bool bounds_ok = true, unique_ok = true;
        bool has_236743 = false, has_236761 = false, has_236764 = false;
        for (uint32_t i = 0; i < 16384u; ++i) {
            const uint32_t id = strix::kGemma4FrSpecTop32K[i];
            if (id >= 262144u) { bounds_ok = false; break; }
            if (seen[id]) { unique_ok = false; break; }
            seen[id] = 1u;
            if (id == 236743u) has_236743 = true;
            if (id == 236761u) has_236761 = true;
            if (id == 236764u) has_236764 = true;
        }
        EXPECT_TRUE(bounds_ok && unique_ok, "FR-Spec top-16K IDs unique and < 262144");
        EXPECT_TRUE(has_236743 && has_236761 && has_236764,
                    "FR-Spec top-16K covers Gemma 4 punctuation/digit block (236743/236761/236764)");
    }

    strix::VkRuntime rt;
    std::string vk_err;
    if (!rt.init(0, &vk_err, false) || !rt.caps().has_bda) {
        std::printf("  [SKIP] No BDA Vulkan device for PR-B shader test.\n");
        return;
    }

#pragma pack(push, 1)
    struct PcQ8 { uint64_t x, xq, xds; uint32_t K, B; };
    struct PcGemv { uint64_t w, x, xds, y; uint32_t K, N, B, flags; };
    struct PcArgmax { uint64_t logits, ids, vals; uint32_t n_cols, batch; };
    struct PcMoeGrp {
        uint64_t w_gate, w_up, x, y, ids, wts, down_scale, exp_counts, exp_slots, exp_stride, up_off, active_meta;
        uint32_t K, N, batch, top_k, n_experts, max_per_exp, mode, pad;
    };
#pragma pack(pop)
    static_assert(sizeof(PcQ8) == 32 && sizeof(PcGemv) == 48 && sizeof(PcArgmax) == 32 && sizeof(PcMoeGrp) == 128,
                  "PR-B test PC struct sizes");

    const std::string sdir = STRIX_DEFAULT_SHADER_DIR;
    std::string perr;
    auto p_q8   = rt.create_pipeline_from_file(sdir + "/quantize_q8_1.spv", sizeof(PcQ8), 32, {}, &perr);
    auto p_argm = rt.create_pipeline_from_file(sdir + "/argmax.spv", sizeof(PcArgmax), 32, {}, &perr);
    auto p_g_f1 = rt.create_pipeline_from_file(sdir + "/gemv_q4_0.spv", sizeof(PcGemv), 32, {{0, 1u}, {1, 0u}}, &perr);
    auto p_g_f4 = rt.create_pipeline_from_file(sdir + "/gemv_q4_0.spv", sizeof(PcGemv), 32, {{0, 4u}, {1, 0u}}, &perr);
    auto p_m_fp = rt.create_pipeline_from_file(sdir + "/gemma4_moe_q4_0_grp.spv", sizeof(PcMoeGrp), 32, {{0, 0u}}, &perr);
    strix::VkComputePipeline p_g_d1{}, p_g_d4{}, p_m_dp{};
    if (rt.caps().has_dp4a) {
        p_g_d1 = rt.create_pipeline_from_file(sdir + "/gemv_q4_0.spv", sizeof(PcGemv), 32, {{0, 1u}, {1, 1u}}, &perr);
        p_g_d4 = rt.create_pipeline_from_file(sdir + "/gemv_q4_0.spv", sizeof(PcGemv), 32, {{0, 4u}, {1, 1u}}, &perr);
        p_m_dp = rt.create_pipeline_from_file(sdir + "/gemma4_moe_q4_0_grp.spv", sizeof(PcMoeGrp), 32, {{0, 1u}}, &perr);
    }
    EXPECT_TRUE(p_q8.valid() && p_argm.valid() && p_g_f1.valid() && p_g_f4.valid() && p_m_fp.valid(),
                "PR-B base shaders load cleanly");

    VkCommandBuffer cb = rt.alloc_command_buffer();
    uint32_t rng = 0x51A7B00Bu;
    auto randf = [&]() -> float {
        rng = rng * 1664525u + 1013904223u;
        return (static_cast<float>((rng >> 8) & 0xFFFFu) / 32768.0f - 1.0f) * 0.5f;
    };
    auto f32_to_f16 = [](float f) -> uint16_t {
        uint32_t bits = 0; std::memcpy(&bits, &f, 4);
        uint32_t sign = (bits >> 16) & 0x8000u;
        int32_t exp = static_cast<int32_t>((bits >> 23) & 0xFFu) - 112;
        uint32_t man = bits & 0x7FFFFFu;
        if (exp <= 0) return static_cast<uint16_t>(sign);
        if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
        return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | (man >> 13));
    };
    auto make_q4_0 = [&](uint32_t rows, uint32_t cols) {
        const uint32_t nb32 = cols / 32u;
        std::vector<uint8_t> out(static_cast<size_t>(rows) * nb32 * 18u);
        for (uint32_t r = 0; r < rows; ++r) {
            for (uint32_t b = 0; b < nb32; ++b) {
                uint8_t* dst = out.data() + (static_cast<size_t>(r) * nb32 + b) * 18u;
                float d = 0.02f + std::fabs(randf()) * 0.08f;
                uint16_t dh = f32_to_f16(d);
                dst[0] = static_cast<uint8_t>(dh & 0xFFu);
                dst[1] = static_cast<uint8_t>(dh >> 8);
                for (int j = 0; j < 16; ++j) {
                    rng = rng * 1664525u + 1013904223u;
                    dst[2 + j] = static_cast<uint8_t>((rng >> 16) & 0xFFu);
                }
            }
        }
        return out;
    };
    auto cosine_sim = [](const float* a, const float* b, size_t n) -> double {
        double dot = 0.0, na = 0.0, nb = 0.0;
        for (size_t i = 0; i < n; ++i) {
            dot += static_cast<double>(a[i]) * b[i];
            na  += static_cast<double>(a[i]) * a[i];
            nb  += static_cast<double>(b[i]) * b[i];
        }
        return (na > 0.0 && nb > 0.0) ? (dot / std::sqrt(na * nb)) : 0.0;
    };

    // 2. GPU argmax.spv deterministic tie-breaking test (n_cols=16384, batch=4)
    {
        constexpr uint32_t V = 16384u, B = 4u;
        auto b_log = rt.alloc_buffer(static_cast<size_t>(B) * V * sizeof(float), true);
        auto b_id  = rt.alloc_buffer(B * sizeof(uint32_t), true);
        auto b_val = rt.alloc_buffer(B * sizeof(float), true);
        float* lp = static_cast<float*>(b_log.host_ptr);
        for (uint32_t b = 0; b < B; ++b) {
            for (uint32_t i = 0; i < V; ++i) lp[b * V + i] = randf();
        }
        // Inject exact ties on batch 1 and extreme tail max on batch 3
        lp[0 * V + 7777u]  = 9.5f;
        lp[1 * V + 512u]   = 12.25f;
        lp[1 * V + 12345u] = 12.25f; // tie: must pick smaller index 512
        lp[2 * V + 0u]     = 4.0f;
        lp[3 * V + 16383u] = 15.0f;

        rt.begin_cmd(cb, true);
        PcArgmax pca{b_log.bda, b_id.bda, b_val.bda, V, B};
        rt.cmd_dispatch(cb, p_argm, &pca, sizeof(pca), B, 1u, 1u);
        rt.cmd_barrier_host_read(cb);
        rt.end_cmd(cb);
        rt.submit_and_wait(cb);

        const uint32_t* ids = static_cast<const uint32_t*>(b_id.host_ptr);
        EXPECT_TRUE(ids[0] == 7777u && ids[1] == 512u && ids[2] == 0u && ids[3] == 16383u,
                    "PR-B GPU argmax.spv exact indices + deterministic smallest-index tie-break");
        rt.free_buffer(b_val); rt.free_buffer(b_id); rt.free_buffer(b_log);
    }

    // 3. Wave32 Q4_0 DP4A GEMV parity vs FP32 (both nb32>=32 K=2816 and nb32=22<32 K=704; B=1 == B=4 exact!)
    if (rt.caps().has_dp4a && p_g_d1.valid() && p_g_d4.valid()) {
        for (uint32_t K : {2816u, 704u}) {
            constexpr uint32_t N = 128u, B = 4u;
            const auto w_bytes = make_q4_0(N, K);
            auto b_w   = rt.alloc_buffer(w_bytes.size(), true);
            auto b_x   = rt.alloc_buffer(static_cast<size_t>(B) * K * sizeof(float), true);
            auto b_xq  = rt.alloc_buffer(static_cast<size_t>(B) * K, true);
            auto b_xds = rt.alloc_buffer(static_cast<size_t>(B) * (K / 32u) * 2u * sizeof(float), true);
            auto b_yfp = rt.alloc_buffer(static_cast<size_t>(B) * N * sizeof(float), true);
            auto b_yd4 = rt.alloc_buffer(static_cast<size_t>(B) * N * sizeof(float), true);
            auto b_yd1 = rt.alloc_buffer(static_cast<size_t>(N) * sizeof(float), true);
            std::memcpy(b_w.host_ptr, w_bytes.data(), w_bytes.size());
            float* xp = static_cast<float*>(b_x.host_ptr);
            for (size_t i = 0; i < static_cast<size_t>(B) * K; ++i) xp[i] = randf();

            rt.begin_cmd(cb, true);
            PcQ8 pcq{b_x.bda, b_xq.bda, b_xds.bda, K, B};
            rt.cmd_dispatch(cb, p_q8, &pcq, sizeof(pcq), (B * (K >> 5) + 31u) / 32u, 1u, 1u);
            rt.cmd_barrier_compute(cb);
            PcGemv pcf{b_w.bda, b_x.bda, 0ULL, b_yfp.bda, K, N, B, 0u};
            rt.cmd_dispatch(cb, p_g_f4, &pcf, sizeof(pcf), (N + 3u) / 4u, 1u, 1u);
            PcGemv pcd4{b_w.bda, b_xq.bda, b_xds.bda, b_yd4.bda, K, N, B, 0u};
            rt.cmd_dispatch(cb, p_g_d4, &pcd4, sizeof(pcd4), (N + 3u) / 4u, 1u, 1u);
            PcGemv pcd1{b_w.bda, b_xq.bda, b_xds.bda, b_yd1.bda, K, N, 1u, 0u};
            rt.cmd_dispatch(cb, p_g_d1, &pcd1, sizeof(pcd1), (N + 3u) / 4u, 1u, 1u);
            rt.cmd_barrier_host_read(cb);
            rt.end_cmd(cb);
            rt.submit_and_wait(cb);

            const float* yfp = static_cast<const float*>(b_yfp.host_ptr);
            const float* yd4 = static_cast<const float*>(b_yd4.host_ptr);
            const float* yd1 = static_cast<const float*>(b_yd1.host_ptr);
            const double cos_fp_dp = cosine_sim(yfp, yd4, static_cast<size_t>(B) * N);
            float max_b1_b4 = 0.0f;
            for (uint32_t i = 0; i < N; ++i) max_b1_b4 = std::max(max_b1_b4, std::fabs(yd1[i] - yd4[i]));
            std::printf("  [PR-B Q4_0 DP4A K=%u nb32=%u] cos(DP4A,FP32)=%.6f max|B1-B4|=%.3e\n",
                        K, K >> 5, cos_fp_dp, max_b1_b4);
            EXPECT_TRUE(cos_fp_dp >= 0.9995 && max_b1_b4 < 1e-4f,
                        K == 2816u ? "PR-B Q4_0 DP4A K=2816 parity + B1==B4"
                                   : "PR-B Q4_0 DP4A K=704 (2-lanes/blk) parity + B1==B4");
            rt.free_buffer(b_yd1); rt.free_buffer(b_yd4); rt.free_buffer(b_yfp);
            rt.free_buffer(b_xds); rt.free_buffer(b_xq);  rt.free_buffer(b_x); rt.free_buffer(b_w);
        }
    }

    // 4. Zero-Spill Indirect Grouped MoE (Mode 0 compact + Mode 1 Gate+Up + Mode 2 Down nb32=22, FP32 & DP4A)
    {
        constexpr uint32_t D = 256u, MFFN = 704u, B = 4u, TOPK = 4u, NEXP = 32u, MAXPE = 8u;
        const size_t gu_stride = static_cast<size_t>(2u * MFFN) * (D / 32u) * 18u;
        const size_t dn_stride = static_cast<size_t>(D) * (MFFN / 32u) * 18u;
        const auto w_gu = make_q4_0(NEXP * 2u * MFFN, D);
        const auto w_dn = make_q4_0(NEXP * D, MFFN);

        auto b_gu   = rt.alloc_buffer(w_gu.size(), true);
        auto b_dn   = rt.alloc_buffer(w_dn.size(), true);
        auto b_x    = rt.alloc_buffer(static_cast<size_t>(B) * D * sizeof(float), true);
        auto b_act  = rt.alloc_buffer(static_cast<size_t>(B) * TOPK * MFFN * sizeof(float), true);
        auto b_yfp  = rt.alloc_buffer(static_cast<size_t>(B) * TOPK * D * sizeof(float), true);
        auto b_ydp  = rt.alloc_buffer(static_cast<size_t>(B) * TOPK * D * sizeof(float), true);
        auto b_ids  = rt.alloc_buffer(static_cast<size_t>(B) * TOPK * sizeof(uint32_t), true);
        auto b_wts  = rt.alloc_buffer(static_cast<size_t>(B) * TOPK * sizeof(float), true);
        auto b_dsc  = rt.alloc_buffer(NEXP * sizeof(float), true);
        auto b_cnt  = rt.alloc_buffer(NEXP * sizeof(uint32_t), true);
        auto b_slt  = rt.alloc_buffer(static_cast<size_t>(NEXP) * MAXPE * sizeof(uint32_t), true);
        auto b_meta = rt.alloc_buffer((8u + NEXP) * sizeof(uint32_t), true);
        const size_t q8_n = std::max<size_t>(static_cast<size_t>(B) * D, static_cast<size_t>(B) * TOPK * MFFN);
        auto b_xq   = rt.alloc_buffer(q8_n, true);
        auto b_xds  = rt.alloc_buffer((q8_n / 32u) * 2u * sizeof(float), true);

        std::memcpy(b_gu.host_ptr, w_gu.data(), w_gu.size());
        std::memcpy(b_dn.host_ptr, w_dn.data(), w_dn.size());
        for (size_t i = 0; i < static_cast<size_t>(B) * D; ++i) static_cast<float*>(b_x.host_ptr)[i] = randf();
        for (uint32_t e = 0; e < NEXP; ++e) static_cast<float*>(b_dsc.host_ptr)[e] = 0.85f + 0.01f * float(e);
        // Mix of cnt==1, cnt==2, cnt==3, cnt==4 experts (10 unique experts out of 32!)
        const uint32_t host_ids[B * TOPK] = {
            1, 5, 10, 20,
            1, 5, 11, 21,
            1, 5, 10, 22,
            1, 6, 12, 23
        };
        std::memcpy(b_ids.host_ptr, host_ids, sizeof(host_ids));
        for (uint32_t i = 0; i < B * TOPK; ++i) static_cast<float*>(b_wts.host_ptr)[i] = 0.15f + 0.05f * float(i % 4u);

        const uint64_t up_off = static_cast<uint64_t>(MFFN) * (D / 32u) * 18u;
        // FP32 indirect run
        rt.begin_cmd(cb, true);
        PcMoeGrp pc0{b_gu.bda, 0ULL, b_x.bda, b_act.bda, b_ids.bda, b_wts.bda, 0ULL,
                     b_cnt.bda, b_slt.bda, gu_stride, up_off, b_meta.bda,
                     D, MFFN, B, TOPK, NEXP, MAXPE, 0u, 0u};
        rt.cmd_dispatch(cb, p_m_fp, &pc0, sizeof(pc0), 1u, 1u, 1u);
        rt.cmd_barrier_compute(cb);
        pc0.mode = 1u;
        rt.cmd_dispatch_indirect(cb, p_m_fp, &pc0, sizeof(pc0), b_meta.buffer, b_meta.offset);
        rt.cmd_barrier_compute(cb);
        PcMoeGrp pc2{b_dn.bda, 0ULL, b_act.bda, b_yfp.bda, b_ids.bda, b_wts.bda, b_dsc.bda,
                     b_cnt.bda, b_slt.bda, dn_stride, 0ULL, b_meta.bda,
                     MFFN, D, B, TOPK, NEXP, MAXPE, 2u, 0u};
        rt.cmd_dispatch_indirect(cb, p_m_fp, &pc2, sizeof(pc2), b_meta.buffer, b_meta.offset + 16u);
        rt.cmd_barrier_host_read(cb);
        rt.end_cmd(cb);
        rt.submit_and_wait(cb);

        const uint32_t* meta = static_cast<const uint32_t*>(b_meta.host_ptr);
        EXPECT_TRUE(meta[0] == (MFFN + 3u) / 4u && meta[1] == 10u && meta[2] == 1u &&
                    meta[4] == (D + 3u) / 4u    && meta[5] == 10u && meta[6] == 1u && meta[7] == 10u,
                    "PR-B MoE Mode 0 compacts 10/32 active experts + exact VkDispatchIndirectCommands");

        // DP4A indirect run vs FP32 indirect run
        if (rt.caps().has_dp4a && p_m_dp.valid()) {
            rt.begin_cmd(cb, true);
            PcQ8 pq1{b_x.bda, b_xq.bda, b_xds.bda, D, B};
            rt.cmd_dispatch(cb, p_q8, &pq1, sizeof(pq1), (B * (D >> 5) + 31u) / 32u, 1u, 1u);
            rt.cmd_barrier_compute(cb);
            PcMoeGrp pd1 = pc0;
            pd1.mode = 1u; pd1.x = b_xq.bda; pd1.ids = b_xds.bda;
            rt.cmd_dispatch_indirect(cb, p_m_dp, &pd1, sizeof(pd1), b_meta.buffer, b_meta.offset);
            rt.cmd_barrier_compute(cb);
            PcQ8 pq2{b_act.bda, b_xq.bda, b_xds.bda, MFFN, B * TOPK};
            rt.cmd_dispatch(cb, p_q8, &pq2, sizeof(pq2), (B * TOPK * (MFFN >> 5) + 31u) / 32u, 1u, 1u);
            rt.cmd_barrier_compute(cb);
            PcMoeGrp pd2 = pc2;
            pd2.x = b_xq.bda; pd2.ids = b_xds.bda; pd2.y = b_ydp.bda;
            rt.cmd_dispatch_indirect(cb, p_m_dp, &pd2, sizeof(pd2), b_meta.buffer, b_meta.offset + 16u);
            rt.cmd_barrier_host_read(cb);
            rt.end_cmd(cb);
            rt.submit_and_wait(cb);

            const double cos_moe = cosine_sim(static_cast<const float*>(b_yfp.host_ptr),
                                              static_cast<const float*>(b_ydp.host_ptr),
                                              static_cast<size_t>(B) * TOPK * D);
            std::printf("  [PR-B Indirect Grouped MoE DP4A (nb32=22, 10/32 active)] cos(DP4A,FP32)=%.6f\n", cos_moe);
            EXPECT_TRUE(cos_moe >= 0.999, "PR-B Indirect Grouped MoE DP4A matches FP32 reference (cos >= 0.999)");
        }

        rt.free_buffer(b_xds); rt.free_buffer(b_xq);  rt.free_buffer(b_meta); rt.free_buffer(b_slt);
        rt.free_buffer(b_cnt); rt.free_buffer(b_dsc); rt.free_buffer(b_wts);  rt.free_buffer(b_ids);
        rt.free_buffer(b_ydp); rt.free_buffer(b_yfp); rt.free_buffer(b_act);  rt.free_buffer(b_x);
        rt.free_buffer(b_dn);  rt.free_buffer(b_gu);
    }

    rt.free_command_buffer(cb);
    rt.destroy_pipeline(p_m_dp);
    rt.destroy_pipeline(p_g_d4);
    rt.destroy_pipeline(p_g_d1);
    rt.destroy_pipeline(p_m_fp);
    rt.destroy_pipeline(p_g_f4);
    rt.destroy_pipeline(p_g_f1);
    rt.destroy_pipeline(p_argm);
    rt.destroy_pipeline(p_q8);
    rt.destroy();
}

void test_pr_c_htq2_flatquant_moespec_modes() {
    std::printf("[TEST] test_pr_c_htq2_flatquant_moespec_modes...\n");
    strix::VkRuntime rt;
    std::string vk_err;
    if (!rt.init(0, &vk_err, false) || !rt.caps().has_bda) {
        std::printf("  [SKIP] No BDA Vulkan device for PR-C shader test.\n");
        return;
    }

#pragma pack(push, 1)
    struct PcOps {
        uint64_t a, b, c, d, e;
        uint32_t mode, sub_op, p0, p1, p2, p3;
        float    f0, f1;
    };
    struct PcFq { uint64_t x, pl, pr, y; uint32_t batch, km, kn, mode; };
    struct PcHtq2 {
        uint64_t w_exp, x, y, ids, wts, down_scale, exp_counts, exp_slots, exp_stride, active_meta;
        uint32_t K, N, batch, top_k, n_experts, max_per_exp, mode, spec_budget;
    };
#pragma pack(pop)
    static_assert(sizeof(PcOps) == 72 && sizeof(PcFq) == 48 && sizeof(PcHtq2) == 112, "PR-C PC sizes");

    const std::string sdir = STRIX_DEFAULT_SHADER_DIR;
    std::string perr;
    auto p_ops  = rt.create_pipeline_from_file(sdir + "/gemma4_ops.spv", sizeof(PcOps), 32, {}, &perr);
    auto p_fq   = rt.create_pipeline_from_file(sdir + "/flatquant_kronecker.spv", sizeof(PcFq), 32, {}, &perr);
    auto p_htq2 = rt.create_pipeline_from_file(sdir + "/gemma4_moe_htq2_grp.spv", sizeof(PcHtq2), 32, {{0, 0u}}, &perr);
    strix::VkComputePipeline p_htq2_dp4a{};
    if (rt.caps().has_dp4a) {
        p_htq2_dp4a = rt.create_pipeline_from_file(sdir + "/gemma4_moe_htq2_grp.spv", sizeof(PcHtq2), 32, {{0, 1u}}, &perr);
    }
    EXPECT_TRUE(p_ops.valid() && p_fq.valid() && p_htq2.valid(), "PR-C shaders load cleanly");

    VkCommandBuffer cb = rt.alloc_command_buffer();
    uint32_t rng = 0xC0FFEE42u;
    auto randf = [&]() -> float {
        rng = rng * 1664525u + 1013904223u;
        return (static_cast<float>((rng >> 8) & 0xFFFFu) / 32768.0f - 1.0f) * 0.5f;
    };
    auto gelu_t = [](float x) -> float {
        if (x > 10.0f) return x;
        if (x < -10.0f) return 0.0f;
        return 0.5f * x * (1.0f + std::tanh(0.7978845608028654f * (x + 0.044715f * x * x * x)));
    };

    // 1. Zero-barrier Wave32 WHT-64 parity vs CPU wht64_vector (2816 = 44 blocks of 64)
    {
        constexpr uint32_t N = 2816u;
        auto b_x = rt.alloc_buffer(N * sizeof(float), true);
        auto b_y = rt.alloc_buffer(N * sizeof(float), true);
        std::vector<float> ref(N);
        float* xp = static_cast<float*>(b_x.host_ptr);
        for (uint32_t i = 0; i < N; ++i) xp[i] = randf();
        strix::wht64_vector(xp, ref.data(), N);

        rt.begin_cmd(cb, true);
        PcHtq2 pcw{};
        pcw.x = b_x.bda; pcw.y = b_y.bda; pcw.K = N / 64u; pcw.mode = 3u;
        rt.cmd_dispatch(cb, p_htq2, &pcw, sizeof(pcw), (pcw.K + 3u) / 4u, 1u, 1u);
        rt.cmd_barrier_host_read(cb);
        rt.end_cmd(cb);
        rt.submit_and_wait(cb);

        float max_e = 0.0f;
        const float* yp = static_cast<const float*>(b_y.host_ptr);
        for (uint32_t i = 0; i < N; ++i) max_e = std::max(max_e, std::fabs(yp[i] - ref[i]));
        std::printf("  [PR-C Wave32 WHT-64 N=%u] max_abs=%.3e\n", N, max_e);
        EXPECT_TRUE(max_e < 1e-5f, "PR-C Wave32 register-only WHT-64 matches CPU");
        rt.free_buffer(b_y); rt.free_buffer(b_x);
    }

    // 2. Opt-in MoDES (gemma4_ops Mode 4 f1 = 0.70f) pruning + renormalization
    {
        constexpr uint32_t NEXP = 128u, TOPK = 8u;
        auto b_l = rt.alloc_buffer(NEXP * sizeof(float), true);
        auto b_i = rt.alloc_buffer(TOPK * sizeof(uint32_t), true);
        auto b_w = rt.alloc_buffer(TOPK * sizeof(float), true);
        auto b_p = rt.alloc_buffer(NEXP * sizeof(float), true);
        float* lp = static_cast<float*>(b_l.host_ptr);
        for (uint32_t e = 0; e < NEXP; ++e) lp[e] = -5.0f;
        // Expert 7 carries ~75% of top-8 mass, expert 19 ~15%, remaining 6 carry tiny tail
        lp[7] = 3.0f; lp[19] = 1.4f; lp[3] = 0.0f; lp[42] = -0.2f;
        lp[5] = -0.5f; lp[9] = -0.7f; lp[11] = -0.9f; lp[15] = -1.0f;

        rt.begin_cmd(cb, true);
        PcOps pco{b_l.bda, 0ULL, b_i.bda, b_w.bda, b_p.bda, 4u, 0u, NEXP, TOPK, 1u, 0u, 0.0f, 0.70f};
        rt.cmd_dispatch(cb, p_ops, &pco, sizeof(pco), 1u, 1u, 1u);
        rt.cmd_barrier_host_read(cb);
        rt.end_cmd(cb);
        rt.submit_and_wait(cb);

        const uint32_t* ids = static_cast<const uint32_t*>(b_i.host_ptr);
        const float*    wts = static_cast<const float*>(b_w.host_ptr);
        uint32_t kept = 0u;
        float wsum = 0.0f;
        for (uint32_t k = 0; k < TOPK; ++k) {
            if (ids[k] < NEXP && wts[k] > 0.0f) { ++kept; wsum += wts[k]; }
        }
        std::printf("  [PR-C MoDES tau=0.70] kept=%u/8 top0=%u wsum=%.6f\n", kept, ids[0], wsum);
        EXPECT_TRUE(ids[0] == 7u && kept >= 1u && kept < TOPK && std::fabs(wsum - 1.0f) < 1e-5f,
                    "PR-C MoDES top-p prunes low-mass tail experts and renormalizes to 1.0");
        rt.free_buffer(b_p); rt.free_buffer(b_w); rt.free_buffer(b_i); rt.free_buffer(b_l);
    }

    // 3. Direct-GPU FlatQuant + STRIXE2 HTQ2 Grouped MoE (GeLU-tanh, down_scale, nb=704 1-lane/u32) + MoE-Spec budget!
    {
        constexpr uint32_t D = 256u, KM = 4u, KN = 64u, MFFN = 704u, B = 4u, TOPK = 4u, NEXP = 16u, MAXPE = 8u;
        const size_t stride = strix::htq2_soa_expert_stride_bytes(D, MFFN);
        std::vector<uint8_t> exps(static_cast<size_t>(NEXP) * stride, 0u);
        const size_t gq2 = strix::htq2_soa_q2_bytes(MFFN, D);
        const size_t gsc = strix::htq2_soa_scale_bytes(MFFN, D);
        const size_t gmat = gq2 + gsc;
        const size_t doff = 2u * gmat;
        const size_t dq2 = strix::htq2_soa_q2_bytes(D, MFFN);

        std::vector<float> row_d(D), row_f(MFFN);
        for (uint32_t e = 0; e < NEXP; ++e) {
            uint8_t* ep = exps.data() + static_cast<size_t>(e) * stride;
            auto fill_m = [&](uint8_t* q2, uint16_t* sc, uint32_t rows, uint32_t cols) {
                std::vector<float>& buf = (cols == D) ? row_d : row_f;
                for (uint32_t r = 0; r < rows; ++r) {
                    for (uint32_t c = 0; c < cols; ++c) buf[c] = randf() * 0.4f;
                    strix::encode_htq2_soa_row(buf.data(), cols,
                                               q2 + static_cast<size_t>(r) * (cols / 4u),
                                               sc + static_cast<size_t>(r) * (cols / 64u));
                }
            };
            fill_m(ep, reinterpret_cast<uint16_t*>(ep + gq2), MFFN, D);
            fill_m(ep + gmat, reinterpret_cast<uint16_t*>(ep + gmat + gq2), MFFN, D);
            fill_m(ep + doff, reinterpret_cast<uint16_t*>(ep + doff + dq2), D, MFFN);
        }

        // Orthogonal Kronecker P_L [4,4] and P_R [64,64] (Givens rotations)
        auto make_orth = [](uint32_t n, float ang) {
            std::vector<float> p(static_cast<size_t>(n) * n, 0.0f);
            for (uint32_t i = 0; i < n; ++i) p[i * n + i] = 1.0f;
            for (uint32_t i = 0; i + 1u < n; ++i) {
                float c = std::cos(ang + 0.13f * float(i)), s = std::sin(ang + 0.13f * float(i));
                for (uint32_t col = 0; col < n; ++col) {
                    float a = p[i * n + col], b = p[(i + 1u) * n + col];
                    p[i * n + col] = c * a - s * b;
                    p[(i + 1u) * n + col] = s * a + c * b;
                }
            }
            return p;
        };
        const auto pl = make_orth(KM, 0.41f);
        const auto pr = make_orth(KN, 0.77f);

        auto b_exp  = rt.alloc_buffer(exps.size(), true);
        auto b_pl   = rt.alloc_buffer(pl.size() * sizeof(float), true);
        auto b_pr   = rt.alloc_buffer(pr.size() * sizeof(float), true);
        auto b_x    = rt.alloc_buffer(static_cast<size_t>(B) * D * sizeof(float), true);
        auto b_xr   = rt.alloc_buffer(static_cast<size_t>(B) * D * sizeof(float), true);
        auto b_act  = rt.alloc_buffer(static_cast<size_t>(B) * TOPK * MFFN * sizeof(float), true);
        auto b_eo   = rt.alloc_buffer(static_cast<size_t>(B) * TOPK * D * sizeof(float), true);
        auto b_out  = rt.alloc_buffer(static_cast<size_t>(B) * D * sizeof(float), true);
        auto b_ids  = rt.alloc_buffer(static_cast<size_t>(B) * TOPK * sizeof(uint32_t), true);
        auto b_wts  = rt.alloc_buffer(static_cast<size_t>(B) * TOPK * sizeof(float), true);
        auto b_dsc  = rt.alloc_buffer(NEXP * sizeof(float), true);
        auto b_cnt  = rt.alloc_buffer(NEXP * sizeof(uint32_t), true);
        auto b_slt  = rt.alloc_buffer(static_cast<size_t>(NEXP) * MAXPE * sizeof(uint32_t), true);
        auto b_meta = rt.alloc_buffer((8u + NEXP) * sizeof(uint32_t), true);

        std::memcpy(b_exp.host_ptr, exps.data(), exps.size());
        std::memcpy(b_pl.host_ptr, pl.data(), pl.size() * sizeof(float));
        std::memcpy(b_pr.host_ptr, pr.data(), pr.size() * sizeof(float));
        std::vector<float> x_host(static_cast<size_t>(B) * D);
        for (size_t i = 0; i < x_host.size(); ++i) x_host[i] = randf();
        std::memcpy(b_x.host_ptr, x_host.data(), x_host.size() * sizeof(float));
        std::vector<float> dsc_host(NEXP);
        for (uint32_t e = 0; e < NEXP; ++e) dsc_host[e] = 0.8f + 0.02f * float(e);
        std::memcpy(b_dsc.host_ptr, dsc_host.data(), dsc_host.size() * sizeof(float));

        // 10 unique experts out of 16 across 4 tokens (cnt=1..4)
        const uint32_t host_ids[B * TOPK] = {
            0, 2, 5, 10,
            0, 2, 6, 11,
            0, 2, 5, 12,
            0, 3, 7, 13
        };
        const float host_wts[B * TOPK] = {
            0.45f, 0.30f, 0.15f, 0.10f,
            0.40f, 0.35f, 0.15f, 0.10f,
            0.50f, 0.25f, 0.15f, 0.10f,
            0.40f, 0.30f, 0.20f, 0.10f
        };

        auto run_htq2 = [&](uint32_t spec_bud, std::vector<float>& gpu_out, uint32_t& n_act_out) {
            std::memcpy(b_ids.host_ptr, host_ids, sizeof(host_ids));
            std::memcpy(b_wts.host_ptr, host_wts, sizeof(host_wts));
            // Fill b_eo with sentinel garbage so Mode 5 skipping pruned slots is strictly tested!
            std::fill_n(static_cast<float*>(b_eo.host_ptr), static_cast<size_t>(B) * TOPK * D, 7777.0f);

            rt.begin_cmd(cb, true);
            PcHtq2 pc0{b_exp.bda, b_xr.bda, b_act.bda, b_ids.bda, b_wts.bda, 0ULL,
                       b_cnt.bda, b_slt.bda, stride, b_meta.bda,
                       D, MFFN, B, TOPK, NEXP, MAXPE, 0u, spec_bud};
            rt.cmd_dispatch(cb, p_htq2, &pc0, sizeof(pc0), 1u, 1u, 1u);
            PcFq pcfq{b_x.bda, b_pl.bda, b_pr.bda, b_xr.bda, B, KM, KN, 0u};
            rt.cmd_dispatch(cb, p_fq, &pcfq, sizeof(pcfq), B, 1u, 1u);
            rt.cmd_barrier_compute(cb);
            PcHtq2 pcw1 = pc0; pcw1.x = b_xr.bda; pcw1.y = b_xr.bda; pcw1.K = B * (D / 64u); pcw1.mode = 3u;
            rt.cmd_dispatch(cb, p_htq2, &pcw1, sizeof(pcw1), (pcw1.K + 3u) / 4u, 1u, 1u);
            rt.cmd_barrier_compute(cb);
            pc0.mode = 1u;
            rt.cmd_dispatch_indirect(cb, p_htq2, &pc0, sizeof(pc0), b_meta.buffer, b_meta.offset);
            rt.cmd_barrier_compute(cb);
            PcHtq2 pcw2 = pc0; pcw2.x = b_act.bda; pcw2.y = b_act.bda; pcw2.K = B * TOPK * (MFFN / 64u); pcw2.mode = 3u;
            rt.cmd_dispatch(cb, p_htq2, &pcw2, sizeof(pcw2), (pcw2.K + 3u) / 4u, 1u, 1u);
            rt.cmd_barrier_compute(cb);
            PcHtq2 pc2{b_exp.bda, b_act.bda, b_eo.bda, b_ids.bda, b_wts.bda, b_dsc.bda,
                       b_cnt.bda, b_slt.bda, stride, b_meta.bda,
                       MFFN, D, B, TOPK, NEXP, MAXPE, 2u, 0u};
            rt.cmd_dispatch_indirect(cb, p_htq2, &pc2, sizeof(pc2), b_meta.buffer, b_meta.offset + 16u);
            rt.cmd_barrier_compute(cb);
            PcOps pcomb{b_eo.bda, b_wts.bda, b_out.bda, 0ULL, 0ULL, 5u, 0u, D, B, TOPK, 0u, 0.0f, 0.0f};
            rt.cmd_dispatch(cb, p_ops, &pcomb, sizeof(pcomb), (B * D + 255u) / 256u, 1u, 1u);
            rt.cmd_barrier_host_read(cb);
            rt.end_cmd(cb);
            rt.submit_and_wait(cb);

            n_act_out = static_cast<const uint32_t*>(b_meta.host_ptr)[7];
            gpu_out.assign(static_cast<const float*>(b_out.host_ptr),
                           static_cast<const float*>(b_out.host_ptr) + static_cast<size_t>(B) * D);
        };

        // Full (spec_budget=0 -> 10/16 active) vs exact CPU reference
        std::vector<float> gpu_full, gpu_bud;
        uint32_t na_full = 0u, na_bud = 0u;
        run_htq2(0u, gpu_full, na_full);

        std::vector<float> cpu_ref(static_cast<size_t>(B) * D, 0.0f);
        std::vector<float> fq_tmp(D), x_wht(D), mid(MFFN), mid_wht(MFFN);
        for (uint32_t b = 0; b < B; ++b) {
            strix::flatquant_kronecker_apply_cpu(x_host.data() + b * D, pl.data(), pr.data(), KM, KN, fq_tmp.data(), false);
            strix::wht64_vector(fq_tmp.data(), x_wht.data(), D);
            for (uint32_t k = 0; k < TOPK; ++k) {
                const uint32_t eid = host_ids[b * TOPK + k];
                const float wt = host_wts[b * TOPK + k] * dsc_host[eid];
                const uint8_t* ep = exps.data() + static_cast<size_t>(eid) * stride;
                const uint16_t* wg_sc = reinterpret_cast<const uint16_t*>(ep + gq2);
                const uint8_t*  wu_q2 = ep + gmat;
                const uint16_t* wu_sc = reinterpret_cast<const uint16_t*>(ep + gmat + gq2);
                const uint8_t*  wd_q2 = ep + doff;
                const uint16_t* wd_sc = reinterpret_cast<const uint16_t*>(ep + doff + dq2);
                for (uint32_t r = 0; r < MFFN; ++r) {
                    const float g = strix::decode_htq2_soa_dot_f32(ep + r * (D / 4u), wg_sc + r * (D / 64u), x_wht.data(), D);
                    const float u = strix::decode_htq2_soa_dot_f32(wu_q2 + r * (D / 4u), wu_sc + r * (D / 64u), x_wht.data(), D);
                    mid[r] = gelu_t(g) * u;
                }
                strix::wht64_vector(mid.data(), mid_wht.data(), MFFN);
                for (uint32_t r = 0; r < D; ++r) {
                    const float d = strix::decode_htq2_soa_dot_f32(wd_q2 + r * (MFFN / 4u), wd_sc + r * (MFFN / 64u), mid_wht.data(), MFFN);
                    cpu_ref[b * D + r] += wt * d;
                }
            }
        }
        float max_e = 0.0f;
        for (size_t i = 0; i < cpu_ref.size(); ++i) max_e = std::max(max_e, std::fabs(gpu_full[i] - cpu_ref[i]));
        const double cos_htq2 = cosine_sim(gpu_full.data(), cpu_ref.data(), cpu_ref.size());
        std::printf("  [PR-C FlatQuant+HTQ2 Grouped MoE (nb=704, na=%u/16)] max_abs=%.3e cos=%.8f\n", na_full, max_e, cos_htq2);
        EXPECT_TRUE(na_full == 10u && max_e < 1e-4f && cos_htq2 >= 0.999999,
                    "PR-C FlatQuant+STRIXE2 HTQ2 Grouped MoE (GeLU-tanh + down_scale) matches CPU");

        // MoE-Spec budget=6 out of 10 active experts: verify na==6, finite, zero sentinel leak!
        run_htq2(6u, gpu_bud, na_bud);
        bool bud_fin = true;
        for (float v : gpu_bud) { if (!std::isfinite(v) || std::fabs(v) > 1000.0f) { bud_fin = false; break; } }
        std::printf("  [PR-C MoE-Spec budget=6/10] na=%u finite_no_sentinel=%d\n", na_bud, bud_fin ? 1 : 0);
        EXPECT_TRUE(na_bud == 6u && bud_fin,
                    "PR-C MoE-Spec caps active experts to budget=6 and skips pruned slots without sentinel leak");

        // Wave32 INT8 DP4A (1 KiB LDS LUT + fused WHT-64+Q8_1) parity vs exact CPU reference
        if (rt.caps().has_dp4a && p_htq2_dp4a.valid()) {
            const size_t q8_n = std::max<size_t>(static_cast<size_t>(B) * D, static_cast<size_t>(B) * TOPK * MFFN);
            auto b_xq  = rt.alloc_buffer(q8_n, true);
            auto b_xds = rt.alloc_buffer((q8_n / 32u) * 2u * sizeof(float), true);
            std::memcpy(b_ids.host_ptr, host_ids, sizeof(host_ids));
            std::memcpy(b_wts.host_ptr, host_wts, sizeof(host_wts));

            rt.begin_cmd(cb, true);
            PcHtq2 pc0{b_exp.bda, b_xq.bda, b_act.bda, b_ids.bda, b_wts.bda, 0ULL,
                       b_cnt.bda, b_slt.bda, stride, b_meta.bda,
                       D, MFFN, B, TOPK, NEXP, MAXPE, 0u, 0u};
            rt.cmd_dispatch(cb, p_htq2, &pc0, sizeof(pc0), 1u, 1u, 1u);
            PcFq pcfq{b_x.bda, b_pl.bda, b_pr.bda, b_xr.bda, B, KM, KN, 0u};
            rt.cmd_dispatch(cb, p_fq, &pcfq, sizeof(pcfq), B, 1u, 1u);
            rt.cmd_barrier_compute(cb);
            PcHtq2 pcw1 = pc0; pcw1.x = b_xr.bda; pcw1.y = b_xq.bda; pcw1.ids = b_xds.bda; pcw1.K = B * (D / 64u); pcw1.mode = 3u;
            rt.cmd_dispatch(cb, p_htq2_dp4a, &pcw1, sizeof(pcw1), (pcw1.K + 3u) / 4u, 1u, 1u);
            rt.cmd_barrier_compute(cb);
            pc0.mode = 1u; pc0.x = b_xq.bda; pc0.ids = b_xds.bda;
            rt.cmd_dispatch_indirect(cb, p_htq2_dp4a, &pc0, sizeof(pc0), b_meta.buffer, b_meta.offset);
            rt.cmd_barrier_compute(cb);
            PcHtq2 pcw2 = pc0; pcw2.x = b_act.bda; pcw2.y = b_xq.bda; pcw2.ids = b_xds.bda; pcw2.K = B * TOPK * (MFFN / 64u); pcw2.mode = 3u;
            rt.cmd_dispatch(cb, p_htq2_dp4a, &pcw2, sizeof(pcw2), (pcw2.K + 3u) / 4u, 1u, 1u);
            rt.cmd_barrier_compute(cb);
            PcHtq2 pc2{b_exp.bda, b_xq.bda, b_eo.bda, b_xds.bda, b_wts.bda, b_dsc.bda,
                       b_cnt.bda, b_slt.bda, stride, b_meta.bda,
                       MFFN, D, B, TOPK, NEXP, MAXPE, 2u, 0u};
            rt.cmd_dispatch_indirect(cb, p_htq2_dp4a, &pc2, sizeof(pc2), b_meta.buffer, b_meta.offset + 16u);
            rt.cmd_barrier_compute(cb);
            PcOps pcomb{b_eo.bda, b_wts.bda, b_out.bda, 0ULL, 0ULL, 5u, 0u, D, B, TOPK, 0u, 0.0f, 0.0f};
            rt.cmd_dispatch(cb, p_ops, &pcomb, sizeof(pcomb), (B * D + 255u) / 256u, 1u, 1u);
            rt.cmd_barrier_host_read(cb);
            rt.end_cmd(cb);
            rt.submit_and_wait(cb);

            const double cos_dp = cosine_sim(static_cast<const float*>(b_out.host_ptr), cpu_ref.data(), cpu_ref.size());
            std::printf("  [PR-C FlatQuant+HTQ2 DP4A (1 KiB LDS LUT + fused WHT64+Q8_1)] cos=%.6f\n", cos_dp);
            EXPECT_TRUE(cos_dp >= 0.999, "PR-C FlatQuant+HTQ2 DP4A matches exact CPU reference (cos >= 0.999)");
            rt.free_buffer(b_xds); rt.free_buffer(b_xq);
        }

        rt.free_buffer(b_meta); rt.free_buffer(b_slt); rt.free_buffer(b_cnt); rt.free_buffer(b_dsc);
        rt.free_buffer(b_wts);  rt.free_buffer(b_ids); rt.free_buffer(b_out); rt.free_buffer(b_eo);
        rt.free_buffer(b_act);  rt.free_buffer(b_xr);  rt.free_buffer(b_x);   rt.free_buffer(b_pr);
        rt.free_buffer(b_pl);   rt.free_buffer(b_exp);
    }

    rt.free_command_buffer(cb);
    rt.destroy_pipeline(p_htq2_dp4a);
    rt.destroy_pipeline(p_htq2);
    rt.destroy_pipeline(p_fq);
    rt.destroy_pipeline(p_ops);
    rt.destroy();
}
#endif

} // namespace

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    test_dense_ple_iswa_and_c_api();
    test_moe_dual_ffn_and_eviction_parity();
    {
        const Gemma4VocabFixture vf = make_gemma4_vocab();
        const auto q40_bytes = build_q4_0_moe_gemma4_gguf(vf);
        strix::Gemma4LoadOptions opts{};
        opts.force_cpu   = true;
        opts.max_seq_len = 64;
        opts.max_batch   = 16;
        strix::Gemma4Runner r;
        std::string err;
        EXPECT_TRUE(r.init_from_buffer(opts, q40_bytes.data(), q40_bytes.size(), &err),
                    "Q4_0 MoE CPU init");
        const int32_t prompt[4] = {vf.bos_id, vf.turn_id, vf.tok_user, vf.tok_hello};
        std::vector<float> logits(static_cast<size_t>(r.config().vocab_size), 0.0f);
        EXPECT_TRUE(r.prefill(prompt, 4, 0, logits.data(), true), "Q4_0 MoE CPU prefill");
        bool all_fin = true;
        for (float v : logits) { if (!std::isfinite(v)) { all_fin = false; break; } }
        EXPECT_TRUE(all_fin, "Q4_0 MoE CPU logits finite");
    }
    // Verify compact SWA ring-buffer KV memory telemetry (CPU & GPU)
    {
        const Gemma4VocabFixture vf = make_gemma4_vocab();
        const auto dense_bytes = build_dense_ple_gemma4_gguf(vf);
        strix::Gemma4LoadOptions opts{};
        opts.force_cpu   = true;
        opts.max_seq_len = 1024;
        opts.max_batch   = 16;
        strix::Gemma4Runner r;
        std::string err;
        EXPECT_TRUE(r.init_from_buffer(opts, dense_bytes.data(), dense_bytes.size(), &err),
                    "compact SWA KV telemetry CPU init");
        const auto kvs = r.kv_memory_stats();
        EXPECT_TRUE(kvs.swa_layers == 2 && kvs.global_layers == 1 && kvs.shared_kv_layers == 1,
                    "compact SWA KV counts (2 SWA, 1 global, 1 shared)");
        EXPECT_TRUE(kvs.savings_pct() >= 60.0,
                    "compact SWA ring-buffer saves >= 60% KV bytes vs naive full-ctx F32");
        EXPECT_TRUE(strix::Gemma4Config::tq3_slot_bytes(64) == 32ULL &&
                    strix::Gemma4Config::tq3_slot_bytes(128) == 56ULL &&
                    strix::Gemma4Config::tq3_slot_bytes(256) == 104ULL &&
                    strix::Gemma4Config::tq3_slot_bytes(512) == 200ULL,
                    "TQ3 slot byte sizes match 3*D/8 + 8 (5.12x smaller than FP16 at D=512)");
    }
#if STRIX_HAS_VULKAN
    test_vulkan_vs_cpu_parity();
    test_vulkan_lean_attn_and_turboquant_parity();
    test_phase_a_vulkan_prefill_kernels();
    test_pr_a_wave32_ops_and_lean_attn_ctx1024();
    test_pr_b_dp4a_indirect_moe_frspec_argmax();
    test_pr_c_htq2_flatquant_moespec_modes();
#endif
#if STRIX_HAS_METAL && defined(__APPLE__)
    test_metal_vs_cpu_parity();
#endif
    test_gemma4_sidecar_mtp_parity();
    test_gemma4_assistant_mtp_parity();
    test_phase_a_e4b_scalar_kv_and_ple_gpu_parity();

    if (g_failures == 0) {
        std::printf("[PASS] test_gemma4_runner all checks passed!\n");
        return 0;
    }
    std::fprintf(stderr, "[FAIL] test_gemma4_runner had %d failure(s).\n", g_failures);
    return 1;
}
