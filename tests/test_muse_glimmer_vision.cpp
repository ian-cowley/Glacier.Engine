#include "strix/dense_gqa_model.h"
#include "strix/muse_glimmer_vision.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {

int g_failures = 0;

#define EXPECT_TRUE(cond, msg)                                                              \
    do {                                                                                    \
        if (!(cond)) {                                                                      \
            std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, (msg));          \
            ++g_failures;                                                                   \
        }                                                                                   \
    } while (0)

uint16_t f32_to_bf16_bits(float v) {
    uint32_t u = 0;
    std::memcpy(&u, &v, sizeof(u));
    return static_cast<uint16_t>(u >> 16);
}

uint16_t f32_to_f16_bits(float v) {
    uint32_t u = 0;
    std::memcpy(&u, &v, sizeof(u));
    const uint32_t sign = (u >> 16) & 0x8000u;
    int32_t exp = static_cast<int32_t>((u >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = (u >> 13) & 0x03FFu;
    if (exp <= 0) return static_cast<uint16_t>(sign);
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | mant);
}

struct MgGgufBuilder {
    struct Tensor {
        std::string           name;
        std::vector<uint64_t> ne;
        uint32_t              type = 0;
        std::vector<uint8_t>  bytes;
    };
    std::vector<std::pair<std::string, uint32_t>> kv_u32;
    std::vector<std::pair<std::string, float>> kv_f32;
    std::vector<std::pair<std::string, bool>> kv_bool;
    std::vector<std::pair<std::string, std::string>> kv_str;
    std::vector<std::pair<std::string, std::vector<float>>> kv_f32_arr;
    std::vector<std::pair<std::string, std::vector<std::string>>> kv_str_arr;
    std::vector<std::pair<std::string, std::vector<bool>>> kv_bool_arr;
    std::vector<Tensor> tensors;

    void add_f32(const std::string& name, std::vector<uint64_t> ne, float seed) {
        size_t n = 1;
        for (uint64_t d : ne) n *= static_cast<size_t>(d);
        std::vector<float> vals(n);
        for (size_t i = 0; i < n; ++i) vals[i] = 0.06f * std::sin(seed + static_cast<float>(i) * 0.13f);
        std::vector<uint8_t> raw(n * sizeof(float));
        std::memcpy(raw.data(), vals.data(), raw.size());
        tensors.push_back({name, std::move(ne), static_cast<uint32_t>(strix::GgmlType::F32), std::move(raw)});
    }
    void add_bf16(const std::string& name, std::vector<uint64_t> ne, float seed) {
        size_t n = 1;
        for (uint64_t d : ne) n *= static_cast<size_t>(d);
        std::vector<uint16_t> vals(n);
        for (size_t i = 0; i < n; ++i) vals[i] = f32_to_bf16_bits(0.06f * std::cos(seed + static_cast<float>(i) * 0.11f));
        std::vector<uint8_t> raw(n * sizeof(uint16_t));
        std::memcpy(raw.data(), vals.data(), raw.size());
        tensors.push_back({name, std::move(ne), static_cast<uint32_t>(strix::GgmlType::BF16), std::move(raw)});
    }
    void add_q8_0(const std::string& name, uint64_t in_dim, uint64_t out_dim, float seed) {
        // Requires in_dim % 32 == 0
        const uint64_t nb = in_dim / 32u;
        std::vector<uint8_t> raw(static_cast<size_t>(out_dim * nb * 34u), 0u);
        for (uint64_t r = 0; r < out_dim; ++r) {
            for (uint64_t b = 0; b < nb; ++b) {
                uint8_t* p = raw.data() + static_cast<size_t>((r * nb + b) * 34u);
                const uint16_t d = f32_to_f16_bits(0.005f);
                p[0] = static_cast<uint8_t>(d & 0xFFu);
                p[1] = static_cast<uint8_t>(d >> 8);
                auto* qs = reinterpret_cast<int8_t*>(p + 2);
                for (int j = 0; j < 32; ++j) {
                    qs[j] = static_cast<int8_t>(std::lround(12.0f * std::sin(seed + static_cast<float>(r * in_dim + b * 32 + j) * 0.19f)));
                }
            }
        }
        tensors.push_back({name, {in_dim, out_dim}, static_cast<uint32_t>(strix::GgmlType::Q8_0), std::move(raw)});
    }
    void add_q4_1(const std::string& name, uint64_t in_dim, uint64_t out_dim, float seed) {
        // Requires in_dim % 32 == 0
        const uint64_t nb = in_dim / 32u;
        std::vector<uint8_t> raw(static_cast<size_t>(out_dim * nb * 20u), 0u);
        for (uint64_t r = 0; r < out_dim; ++r) {
            for (uint64_t b = 0; b < nb; ++b) {
                uint8_t* p = raw.data() + static_cast<size_t>((r * nb + b) * 20u);
                const uint16_t d = f32_to_f16_bits(0.01f);
                const uint16_t m = f32_to_f16_bits(-0.07f);
                p[0] = static_cast<uint8_t>(d & 0xFFu); p[1] = static_cast<uint8_t>(d >> 8);
                p[2] = static_cast<uint8_t>(m & 0xFFu); p[3] = static_cast<uint8_t>(m >> 8);
                for (int j = 0; j < 16; ++j) {
                    const uint8_t lo = static_cast<uint8_t>((static_cast<int>(r + b + j) + static_cast<int>(seed)) & 0x0F);
                    const uint8_t hi = static_cast<uint8_t>((static_cast<int>(r * 3 + b + j + 5) + static_cast<int>(seed)) & 0x0F);
                    p[4 + j] = static_cast<uint8_t>(lo | (hi << 4));
                }
            }
        }
        tensors.push_back({name, {in_dim, out_dim}, static_cast<uint32_t>(strix::GgmlType::Q4_1), std::move(raw)});
    }
    void add_const(const std::string& name, size_t n, float val) {
        std::vector<float> vals(n, val);
        std::vector<uint8_t> raw(n * sizeof(float));
        std::memcpy(raw.data(), vals.data(), raw.size());
        tensors.push_back({name, {static_cast<uint64_t>(n)}, static_cast<uint32_t>(strix::GgmlType::F32), std::move(raw)});
    }

    std::vector<uint8_t> build() const {
        std::vector<uint8_t> buf;
        auto put_u32 = [&](uint32_t v) { const auto* p = reinterpret_cast<const uint8_t*>(&v); buf.insert(buf.end(), p, p + 4); };
        auto put_u64 = [&](uint64_t v) { const auto* p = reinterpret_cast<const uint8_t*>(&v); buf.insert(buf.end(), p, p + 8); };
        auto put_f32 = [&](float v) { const auto* p = reinterpret_cast<const uint8_t*>(&v); buf.insert(buf.end(), p, p + 4); };
        auto put_str = [&](const std::string& s) { put_u64(s.size()); buf.insert(buf.end(), s.begin(), s.end()); };

        buf.insert(buf.end(), {'G', 'G', 'U', 'F'});
        put_u32(3u);
        put_u64(tensors.size());
        put_u64(kv_u32.size() + kv_f32.size() + kv_bool.size() + kv_str.size() + kv_f32_arr.size() + kv_str_arr.size() + kv_bool_arr.size());

        for (const auto& [k, v] : kv_str)  { put_str(k); put_u32(8u); put_str(v); }
        for (const auto& [k, v] : kv_u32)  { put_str(k); put_u32(4u); put_u32(v); }
        for (const auto& [k, v] : kv_f32)  { put_str(k); put_u32(6u); put_f32(v); }
        for (const auto& [k, v] : kv_bool) { put_str(k); put_u32(7u); buf.push_back(v ? 1u : 0u); }
        for (const auto& [k, arr] : kv_f32_arr) {
            put_str(k); put_u32(9u); put_u32(6u); put_u64(arr.size());
            for (float v : arr) put_f32(v);
        }
        for (const auto& [k, arr] : kv_str_arr) {
            put_str(k); put_u32(9u); put_u32(8u); put_u64(arr.size());
            for (const auto& s : arr) put_str(s);
        }
        for (const auto& [k, arr] : kv_bool_arr) {
            put_str(k); put_u32(9u); put_u32(7u); put_u64(arr.size());
            for (bool b : arr) buf.push_back(b ? 1u : 0u);
        }

        uint64_t off = 0;
        for (const auto& t : tensors) {
            put_str(t.name);
            put_u32(static_cast<uint32_t>(t.ne.size()));
            for (uint64_t d : t.ne) put_u64(d);
            put_u32(t.type);
            put_u64(off);
            off += ((t.bytes.size() + 31u) / 32u) * 32u;
        }
        while ((buf.size() % 32u) != 0u) buf.push_back(0u);
        for (const auto& t : tensors) {
            buf.insert(buf.end(), t.bytes.begin(), t.bytes.end());
            while ((buf.size() % 32u) != 0u) buf.push_back(0u);
        }
        return buf;
    }
};

std::vector<uint8_t> build_synthetic_muse_glimmer_mmproj(const std::string& proj_type,
                                                         bool include_temporal_p1,
                                                         uint32_t hidden,
                                                         uint32_t heads,
                                                         uint32_t ffn,
                                                         uint32_t out_dim,
                                                         uint32_t n_layers) {
    MgGgufBuilder gb;
    gb.kv_str.push_back({"general.architecture", "clip"});
    gb.kv_str.push_back({"general.type", "mmproj"});
    gb.kv_bool.push_back({"clip.has_vision_encoder", true});
    gb.kv_str.push_back({"clip.vision.projector_type", proj_type});
    gb.kv_u32.push_back({"clip.vision.projection_dim", out_dim});
    gb.kv_u32.push_back({"clip.vision.image_size", 16u});
    gb.kv_u32.push_back({"clip.vision.patch_size", 2u});
    gb.kv_u32.push_back({"clip.vision.embedding_length", hidden});
    gb.kv_u32.push_back({"clip.vision.feed_forward_length", ffn});
    gb.kv_u32.push_back({"clip.vision.block_count", n_layers});
    gb.kv_u32.push_back({"clip.vision.attention.head_count", heads});
    gb.kv_f32.push_back({"clip.vision.attention.layer_norm_epsilon", 1e-5f});
    gb.kv_u32.push_back({"clip.vision.spatial_merge_size", 2u});
    gb.kv_f32_arr.push_back({"clip.vision.image_mean", {0.5f, 0.5f, 0.5f}});
    gb.kv_f32_arr.push_back({"clip.vision.image_std", {0.5f, 0.5f, 0.5f}});

    // Match real mmproj-Muse-Glimmer-1.5-30B-Q4_K_M.gguf exact tensor types:
    //   mm.0/1/2: BF16, attn_q/k/out & ffn_up: Q4_1, attn_v & ffn_down: Q8_0, norms/biases/patch/pos: F32
    const uint32_t mm_in = hidden * 4u;
    const uint32_t mm_mid = 32u;
    gb.add_bf16("mm.0.weight", {mm_in, mm_mid}, 1.0f);
    gb.add_bf16("mm.1.weight", {mm_mid, mm_mid}, 2.0f);
    gb.add_bf16("mm.2.weight", {mm_mid, out_dim}, 3.0f);

    gb.add_f32("v.patch_embd.weight", {2u, 2u, 3u, hidden}, 4.0f);
    if (include_temporal_p1) {
        gb.add_f32("v.patch_embd.weight.1", {2u, 2u, 3u, hidden}, 5.0f);
    }
    gb.add_f32("v.position_embd.weight", {hidden, 4u}, 6.0f); // 2x2 base grid
    gb.add_const("v.pre_ln.weight", hidden, 1.0f);
    gb.add_const("v.pre_ln.bias", hidden, 0.0f);
    gb.add_const("v.post_ln.weight", hidden, 1.0f);
    gb.add_const("v.post_ln.bias", hidden, 0.0f);

    for (uint32_t i = 0; i < n_layers; ++i) {
        const std::string p = "v.blk." + std::to_string(i) + ".";
        gb.add_q4_1(p + "attn_q.weight", hidden, hidden, 10.0f + i);
        gb.add_const(p + "attn_q.bias", hidden, 0.01f);
        gb.add_q4_1(p + "attn_k.weight", hidden, hidden, 20.0f + i);
        gb.add_const(p + "attn_k.bias", hidden, -0.01f);
        gb.add_q8_0(p + "attn_v.weight", hidden, hidden, 30.0f + i);
        gb.add_const(p + "attn_v.bias", hidden, 0.0f);
        gb.add_q4_1(p + "attn_out.weight", hidden, hidden, 40.0f + i);
        gb.add_const(p + "attn_out.bias", hidden, 0.0f);
        gb.add_q4_1(p + "ffn_up.weight", hidden, ffn, 50.0f + i);
        gb.add_const(p + "ffn_up.bias", ffn, 0.0f);
        gb.add_q8_0(p + "ffn_down.weight", ffn, hidden, 60.0f + i);
        gb.add_const(p + "ffn_down.bias", hidden, 0.0f);
        gb.add_const(p + "ln1.weight", hidden, 1.0f);
        gb.add_const(p + "ln1.bias", hidden, 0.0f);
        gb.add_const(p + "ln2.weight", hidden, 1.0f);
        gb.add_const(p + "ln2.bias", hidden, 0.0f);
    }
    return gb.build();
}

std::vector<uint8_t> build_tiny_muse_glimmer_text_gguf(uint32_t d_model) {
    constexpr uint32_t vocab = 32, n_heads = 2, n_kv = 1, hd = 16, ffn = 64, n_layers = 2;
    MgGgufBuilder gb;
    gb.kv_str.push_back({"general.architecture", "muse-glimmer"});
    gb.kv_str.push_back({"general.name", "Muse-Glimmer-1.5-TinyTest"});
    gb.kv_str.push_back({"tokenizer.ggml.model", "gpt2"});
    std::vector<std::string> toks(vocab);
    for (uint32_t i = 0; i < vocab; ++i) toks[i] = "tok_" + std::to_string(i);
    gb.kv_str_arr.push_back({"tokenizer.ggml.tokens", toks});
    gb.kv_u32.push_back({"muse-glimmer.block_count", n_layers});
    gb.kv_u32.push_back({"muse-glimmer.embedding_length", d_model});
    gb.kv_u32.push_back({"muse-glimmer.feed_forward_length", ffn});
    gb.kv_u32.push_back({"muse-glimmer.attention.head_count", n_heads});
    gb.kv_u32.push_back({"muse-glimmer.attention.head_count_kv", n_kv});
    gb.kv_u32.push_back({"muse-glimmer.attention.key_length", hd});
    gb.kv_u32.push_back({"muse-glimmer.attention.value_length", hd});
    gb.kv_u32.push_back({"muse-glimmer.attention.sliding_window", 16u});
    gb.kv_bool_arr.push_back({"muse-glimmer.attention.sliding_window_pattern", {true, false}});
    gb.kv_u32.push_back({"muse-glimmer.rope.dimension_count", hd});
    gb.kv_f32.push_back({"muse-glimmer.rope.freq_base", 500000.0f});
    gb.kv_f32.push_back({"muse-glimmer.attention.layer_norm_rms_epsilon", 1e-5f});
    gb.kv_f32.push_back({"muse-glimmer.logit_scale", 0.2f});
    gb.kv_f32.push_back({"muse-glimmer.final_logit_softcapping", 20.0f});

    gb.add_f32("token_embd.weight", {d_model, vocab}, 1.0f);
    gb.add_const("output_norm.weight", d_model, 1.0f);
    gb.add_f32("output.weight", {d_model, vocab}, 2.0f);

    for (uint32_t l = 0; l < n_layers; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        gb.add_const(p + "attn_norm.weight", d_model, 1.0f);
        gb.add_const(p + "post_attention_norm.weight", d_model, 1.0f);
        gb.add_const(p + "attn_q_norm.weight", hd, 1.0f);
        gb.add_const(p + "attn_k_norm.weight", hd, 1.0f);
        gb.add_f32(p + "attn_q.weight", {d_model, n_heads * hd}, 3.0f + l);
        gb.add_f32(p + "attn_k.weight", {d_model, n_kv * hd}, 5.0f + l);
        gb.add_f32(p + "attn_v.weight", {d_model, n_kv * hd}, 7.0f + l);
        gb.add_f32(p + "attn_gate.weight", {d_model, n_heads * hd}, 9.0f + l);
        gb.add_f32(p + "attn_output.weight", {n_heads * hd, d_model}, 11.0f + l);
        gb.add_const(p + "ffn_norm.weight", d_model, 1.0f);
        gb.add_const(p + "post_ffw_norm.weight", d_model, 1.0f);
        gb.add_f32(p + "ffn_gate.weight", {d_model, ffn}, 13.0f + l);
        gb.add_f32(p + "ffn_up.weight", {d_model, ffn}, 15.0f + l);
        gb.add_f32(p + "ffn_down.weight", {ffn, d_model}, 17.0f + l);
    }
    return gb.build();
}

} // namespace

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    constexpr uint32_t kHidden = 32; // multiple of 32 for Q4_1 / Q8_0
    constexpr uint32_t kHeads  = 4;  // head_dim = 8 (multiple of 4 for 2D RoPE)
    constexpr uint32_t kFfn    = 64;
    constexpr uint32_t kOutDim = 32;

    // 1. Muse-Glimmer-1.5 projector detection + mixed Q4_1/Q8_0/BF16/F32 load + multi-window encode
    const auto mm15_bytes = build_synthetic_muse_glimmer_mmproj("muse-glimmer-1.5", true, kHidden, kHeads, kFfn, kOutDim, 5);
    strix::MuseGlimmerVisionTower vis15;
    std::string err;
    EXPECT_TRUE(vis15.init_from_buffer(mm15_bytes.data(), mm15_bytes.size(), &err),
                ("MuseGlimmerVisionTower 1.5 init failed: " + err).c_str());
    EXPECT_TRUE(vis15.is_v1_5() && vis15.projector_type() == "muse-glimmer-1.5", "projector_type must be muse-glimmer-1.5");
    EXPECT_TRUE(vis15.has_temporal_patch1(), "pt=2 temporal v.patch_embd.weight.1 must be loaded");
    EXPECT_TRUE(vis15.num_layers() == 5 && vis15.out_dim() == static_cast<int32_t>(kOutDim), "tower dims check");

    // 8x12 RGB image with patch_size=2, spatial_merge=2 -> grid 4x6 -> 2x3 = 6 projected soft tokens!
    // Also exercises multi-window sparse attention since pos_grid_side_=2 < grid_h=4, grid_w=6!
    const int32_t img_w = 12, img_h = 8;
    std::vector<float> rgb(static_cast<size_t>(img_w * img_h * 3));
    for (int32_t y = 0; y < img_h; ++y) {
        for (int32_t x = 0; x < img_w; ++x) {
            const size_t idx = static_cast<size_t>(y * img_w + x) * 3u;
            rgb[idx + 0] = static_cast<float>(x) / static_cast<float>(img_w - 1);
            rgb[idx + 1] = static_cast<float>(y) / static_cast<float>(img_h - 1);
            rgb[idx + 2] = 0.5f + 0.3f * std::sin(static_cast<float>(x + y));
        }
    }
    int32_t gh = 0, gw = 0;
    std::vector<float> soft15;
    EXPECT_TRUE(vis15.encode_rgb(rgb.data(), img_w, img_h, soft15, &gh, &gw, 0, &err),
                ("MuseGlimmerVisionTower encode_rgb failed: " + err).c_str());
    EXPECT_TRUE(gh == 4 && gw == 6, "expected 4x6 patch grid");
    EXPECT_TRUE(soft15.size() == static_cast<size_t>(6 * kOutDim), "expected 6 projected soft tokens");
    float l1 = 0.0f;
    bool all_fin = true;
    for (float v : soft15) { if (!std::isfinite(v)) all_fin = false; l1 += std::fabs(v); }
    EXPECT_TRUE(all_fin && l1 > 1e-4f, "Muse-Glimmer-1.5 soft tokens must be finite & non-zero");

    // 2. Legacy muse-glimmer (1.0) without patch_embd.weight.1 also loads and produces distinct output
    const auto mm10_bytes = build_synthetic_muse_glimmer_mmproj("muse-glimmer", false, kHidden, kHeads, kFfn, kOutDim, 2);
    strix::MuseGlimmerVisionTower vis10;
    EXPECT_TRUE(vis10.init_from_buffer(mm10_bytes.data(), mm10_bytes.size(), &err), "Muse-Glimmer 1.0 init");
    EXPECT_TRUE(!vis10.is_v1_5() && !vis10.has_temporal_patch1(), "v1.0 flags");
    std::vector<float> soft10;
    EXPECT_TRUE(vis10.encode_rgb(rgb.data(), img_w, img_h, soft10, nullptr, nullptr, 0, &err), "Muse-Glimmer 1.0 encode");
    EXPECT_TRUE(soft10.size() == soft15.size(), "v1.0 soft token count matches");

    // 3. End-to-end DenseGqaRunner (muse-glimmer) multimodal soft-token prefill -> continuation (CPU + GPU parity)
    const auto txt_bytes = build_tiny_muse_glimmer_text_gguf(kOutDim);
    strix::DenseGqaLoadOptions opts_cpu{};
    opts_cpu.force_cpu = true;
    opts_cpu.max_seq_len = 64;
    opts_cpu.max_batch = 16;
    strix::DenseGqaRunner cpu;
    EXPECT_TRUE(cpu.init_from_buffer(opts_cpu, txt_bytes.data(), txt_bytes.size(), &err),
                ("DenseGqa CPU init failed: " + err).c_str());
    EXPECT_TRUE(cpu.encode_image_tokens(soft15.data(), 6, 0, &err), "CPU encode_image_tokens");
    EXPECT_TRUE(cpu.current_pos() == 6, "current_pos == 6 after 6 vision tokens");
    std::vector<float> lc(cpu.config().vocab_size);
    const int32_t g_cpu = cpu.forward_single(3, 6, lc.data(), true);
    EXPECT_TRUE(g_cpu >= 0 && g_cpu < cpu.config().vocab_size, "CPU multimodal continuation token valid");

    cpu.reset();
    EXPECT_TRUE(cpu.encode_image_tokens(soft15.data(), 6, 0, &err), "CPU re-encode image tokens");
    const int32_t cont_ids[2] = {3, 4};
    strix_gen_params_t gp{};
    gp.max_tokens = 4;
    gp.temperature = 0.0f;
    strix_metrics_t met{};
    const int32_t n_gen = cpu.generate_continuation(cont_ids, 2, gp, nullptr, nullptr, &met);
    EXPECT_TRUE(n_gen >= 1 && met.prompt_tokens == 8, "generate_continuation preserves 6 image + 2 text tokens");

    strix::DenseGqaLoadOptions opts_gpu = opts_cpu;
    opts_gpu.force_cpu = false;
#if STRIX_HAS_VULKAN
    opts_gpu.shader_dir = STRIX_DEFAULT_SHADER_DIR;
#endif
    strix::DenseGqaRunner gpu;
    EXPECT_TRUE(gpu.init_from_buffer(opts_gpu, txt_bytes.data(), txt_bytes.size(), &err), "DenseGqa GPU init");
    if (gpu.has_vulkan() || gpu.has_metal()) {
        EXPECT_TRUE(gpu.encode_image_tokens(soft15.data(), 6, 0, &err), "GPU encode_image_tokens");
        std::vector<float> lg(gpu.config().vocab_size);
        const int32_t g_gpu = gpu.forward_single(3, 6, lg.data(), true);
        float max_diff = 0.0f;
        for (size_t i = 0; i < lc.size(); ++i) max_diff = std::max(max_diff, std::fabs(lc[i] - lg[i]));
        std::printf("[MUSE-MM] backend=%s soft_l1=%.4f max_diff=%.3e greedy cpu=%d gpu=%d\n",
                    gpu.execution_backend(), l1, max_diff, g_cpu, g_gpu);
        EXPECT_TRUE(max_diff <= 1e-3f && g_cpu == g_gpu, "GPU vs CPU Muse-Glimmer multimodal parity <= 1e-3");
    } else {
        std::printf("[MUSE-MM] backend=CPU soft_l1=%.4f (GPU backend skipped)\n", l1);
    }

    if (g_failures == 0) {
        std::printf("[PASS] test_muse_glimmer_vision all checks passed!\n");
        return 0;
    }
    std::fprintf(stderr, "[FAIL] test_muse_glimmer_vision had %d failure(s).\n", g_failures);
    return 1;
}
