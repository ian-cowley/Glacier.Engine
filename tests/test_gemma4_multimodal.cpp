#include "strix/gemma4_model.h"
#include "strix/gemma4_multimodal.h"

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

struct GgufBuilder {
    struct Tensor {
        std::string name;
        std::vector<uint64_t> ne;
        std::vector<float> data;
    };
    std::vector<std::pair<std::string, uint32_t>> kv_u32;
    std::vector<std::pair<std::string, float>> kv_f32;
    std::vector<std::pair<std::string, std::string>> kv_str;
    std::vector<std::pair<std::string, std::vector<std::string>>> kv_str_arr;
    std::vector<std::pair<std::string, std::vector<bool>>> kv_bool_arr;
    std::vector<Tensor> tensors;

    void add_f32(const std::string& name, std::vector<uint64_t> ne, float seed) {
        size_t n = 1;
        for (uint64_t d : ne) n *= static_cast<size_t>(d);
        std::vector<float> vals(n);
        for (size_t i = 0; i < n; ++i) {
            vals[i] = 0.05f * std::sin(seed + static_cast<float>(i) * 0.17f);
        }
        tensors.push_back({name, std::move(ne), std::move(vals)});
    }
    void add_ones(const std::string& name, size_t n) {
        tensors.push_back({name, {static_cast<uint64_t>(n)}, std::vector<float>(n, 1.0f)});
    }
    void add_scalar(const std::string& name, float v) {
        tensors.push_back({name, {1u}, {v}});
    }

    std::vector<uint8_t> build() const {
        std::vector<uint8_t> buf;
        auto put_u32 = [&](uint32_t v) {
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
        put_u64(kv_u32.size() + kv_f32.size() + kv_str.size() + kv_str_arr.size() + kv_bool_arr.size());

        for (const auto& [k, v] : kv_str) { put_str(k); put_u32(8u); put_str(v); }
        for (const auto& [k, v] : kv_u32) { put_str(k); put_u32(4u); put_u32(v); }
        for (const auto& [k, v] : kv_f32) { put_str(k); put_u32(6u); put_f32(v); }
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
            put_u32(0u);
            put_u64(off);
            const size_t bytes = t.data.size() * sizeof(float);
            off += ((bytes + 31u) / 32u) * 32u;
        }
        while ((buf.size() % 32u) != 0u) buf.push_back(0u);
        for (const auto& t : tensors) {
            const auto* p = reinterpret_cast<const uint8_t*>(t.data.data());
            buf.insert(buf.end(), p, p + t.data.size() * sizeof(float));
            while ((buf.size() % 32u) != 0u) buf.push_back(0u);
        }
        return buf;
    }
};

std::vector<uint8_t> build_synthetic_vision_mmproj(uint32_t hidden, uint32_t head_dim, uint32_t ffn, uint32_t out_dim) {
    GgufBuilder gb;
    gb.kv_str.push_back({"general.architecture", "clip"});
    gb.kv_u32.push_back({"clip.vision.block_count", 1u});
    gb.kv_f32.push_back({"clip.vision.attention.layer_norm_epsilon", 1e-6f});
    // Patch 2x2x3 = 12 in_dim
    gb.add_f32("v.patch_embd.weight", {2u, 2u, 3u, hidden}, 1.0f);
    gb.add_f32("v.position_embd.weight", {hidden, 16u, 2u}, 2.0f);
    const std::string p = "v.blk.0.";
    gb.add_f32(p + "attn_q.weight", {hidden, hidden}, 3.0f);
    gb.add_f32(p + "attn_k.weight", {hidden, hidden}, 4.0f);
    gb.add_f32(p + "attn_v.weight", {hidden, hidden}, 5.0f);
    gb.add_f32(p + "attn_out.weight", {hidden, hidden}, 6.0f);
    gb.add_f32(p + "ffn_gate.weight", {hidden, ffn}, 7.0f);
    gb.add_f32(p + "ffn_up.weight", {hidden, ffn}, 8.0f);
    gb.add_f32(p + "ffn_down.weight", {ffn, hidden}, 9.0f);
    gb.add_ones(p + "ln1.weight", hidden);
    gb.add_ones(p + "attn_q_norm.weight", head_dim);
    gb.add_ones(p + "attn_k_norm.weight", head_dim);
    gb.add_ones(p + "attn_post_norm.weight", hidden);
    gb.add_ones(p + "ln2.weight", hidden);
    gb.add_ones(p + "ffn_post_norm.weight", hidden);
    gb.add_f32("mm.input_projection.weight", {hidden, out_dim}, 10.0f);
    return gb.build();
}

std::vector<uint8_t> build_synthetic_audio_mmproj(uint32_t hidden, uint32_t head_dim, uint32_t ffn, uint32_t out_proj, uint32_t soft_dim) {
    GgufBuilder gb;
    gb.kv_str.push_back({"general.architecture", "clip"});
    gb.kv_u32.push_back({"clip.audio.block_count", 1u});
    gb.kv_u32.push_back({"clip.audio.num_mel_bins", 16u});
    gb.kv_f32.push_back({"clip.audio.attention.layer_norm_epsilon", 1e-6f});
    // mel_bins=16 -> f1=8 -> f2=4, c1_ch=4 -> flatten=16
    gb.add_f32("a.conv1d.0.weight", {3u, 3u, 1u, 4u}, 1.0f);
    gb.add_ones("a.conv1d.0.norm.weight", 4u);
    gb.add_f32("a.conv1d.1.weight", {3u, 3u, 4u, 4u}, 2.0f);
    gb.add_ones("a.conv1d.1.norm.weight", 4u);
    gb.add_f32("a.input_projection.weight", {16u, hidden}, 3.0f);
    const std::string p = "a.blk.0.";
    gb.add_ones(p + "ffn_norm.weight", hidden);
    gb.add_f32(p + "ffn_up.weight", {hidden, ffn}, 4.0f);
    gb.add_scalar(p + "ffn_up.input_min", -2.0f);
    gb.add_scalar(p + "ffn_up.input_max", 2.0f);
    gb.add_scalar(p + "ffn_up.output_min", -2.0f);
    gb.add_scalar(p + "ffn_up.output_max", 2.0f);
    gb.add_f32(p + "ffn_down.weight", {ffn, hidden}, 5.0f);
    gb.add_ones(p + "ffn_post_norm.weight", hidden);
    gb.add_ones(p + "attn_pre_norm.weight", hidden);
    gb.add_f32(p + "attn_q.weight", {hidden, hidden}, 6.0f);
    gb.add_f32(p + "attn_k.weight", {hidden, hidden}, 7.0f);
    gb.add_f32(p + "attn_v.weight", {hidden, hidden}, 8.0f);
    gb.add_f32(p + "attn_k_rel.weight", {hidden, hidden}, 9.0f);
    gb.add_ones(p + "per_dim_scale.weight", head_dim);
    gb.add_f32(p + "attn_out.weight", {hidden, hidden}, 10.0f);
    gb.add_ones(p + "attn_post_norm.weight", hidden);
    gb.add_ones(p + "conv_norm.weight", hidden);
    gb.add_f32(p + "conv_pw1.weight", {hidden, 2u * hidden}, 11.0f);
    gb.add_f32(p + "conv_dw.weight", {5u, hidden}, 12.0f);
    gb.add_ones(p + "norm_conv.weight", hidden);
    gb.add_f32(p + "conv_pw2.weight", {hidden, hidden}, 13.0f);
    gb.add_ones(p + "ffn_norm_1.weight", hidden);
    gb.add_f32(p + "ffn_up_1.weight", {hidden, ffn}, 14.0f);
    gb.add_f32(p + "ffn_down_1.weight", {ffn, hidden}, 15.0f);
    gb.add_ones(p + "ffn_post_norm_1.weight", hidden);
    gb.add_ones(p + "ln2.weight", hidden);
    gb.add_f32("a.pre_encode.out.weight", {hidden, out_proj}, 16.0f);
    gb.add_f32("a.pre_encode.out.bias", {out_proj}, 17.0f);
    gb.add_f32("mm.a.input_projection.weight", {out_proj, soft_dim}, 18.0f);
    return gb.build();
}

std::vector<uint8_t> build_tiny_gemma4_text_gguf(uint32_t d_model) {
    constexpr uint32_t vocab = 32, n_heads = 2, n_kv = 2, hd = 8, ffn = 16, ple_dim = 8;
    GgufBuilder gb;
    gb.kv_str.push_back({"general.architecture", "gemma4"});
    gb.kv_str.push_back({"tokenizer.ggml.model", "sentencepiece"});
    std::vector<std::string> toks(vocab);
    for (uint32_t i = 0; i < vocab; ++i) toks[i] = "t" + std::to_string(i);
    gb.kv_str_arr.push_back({"tokenizer.ggml.tokens", toks});
    gb.kv_u32.push_back({"gemma4.block_count", 2u});
    gb.kv_u32.push_back({"gemma4.embedding_length", d_model});
    gb.kv_u32.push_back({"gemma4.feed_forward_length", ffn});
    gb.kv_u32.push_back({"gemma4.attention.head_count", n_heads});
    gb.kv_u32.push_back({"gemma4.attention.head_count_kv", n_kv});
    gb.kv_u32.push_back({"gemma4.attention.key_length", hd});
    gb.kv_u32.push_back({"gemma4.attention.key_length_swa", hd});
    gb.kv_u32.push_back({"gemma4.attention.sliding_window", 16u});
    gb.kv_u32.push_back({"gemma4.embedding_length_per_layer_input", ple_dim});
    gb.kv_u32.push_back({"gemma4.attention.shared_kv_layers", 0u});
    gb.kv_bool_arr.push_back({"gemma4.attention.sliding_window_pattern", {true, false}});
    gb.kv_f32.push_back({"gemma4.attention.layer_norm_rms_epsilon", 1e-6f});
    gb.kv_f32.push_back({"gemma4.attention.logit_softcapping", 50.0f});
    gb.kv_f32.push_back({"gemma4.final_logit_softcapping", 30.0f});
    gb.kv_f32.push_back({"gemma4.rope.freq_base", 1000000.0f});
    gb.kv_f32.push_back({"gemma4.rope.freq_base_swa", 10000.0f});

    gb.add_f32("token_embd.weight", {d_model, vocab}, 1.0f);
    gb.add_ones("output_norm.weight", d_model);
    gb.add_f32("per_layer_token_embd.weight", {ple_dim * 2u, vocab}, 2.0f);
    gb.add_f32("per_layer_model_proj.weight", {d_model, ple_dim * 2u}, 3.0f);
    gb.add_ones("per_layer_proj_norm.weight", ple_dim);
    for (uint32_t l = 0; l < 2; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        gb.add_ones(p + "attn_norm.weight", d_model);
        gb.add_f32(p + "attn_q.weight", {d_model, n_heads * hd}, 4.0f + l);
        gb.add_f32(p + "attn_k.weight", {d_model, n_kv * hd}, 6.0f + l);
        if (l == 0) gb.add_f32(p + "attn_v.weight", {d_model, n_kv * hd}, 8.0f + l);
        gb.add_f32(p + "attn_output.weight", {n_heads * hd, d_model}, 10.0f + l);
        gb.add_ones(p + "attn_q_norm.weight", hd);
        gb.add_ones(p + "attn_k_norm.weight", hd);
        gb.add_ones(p + "ffn_norm.weight", d_model);
        gb.add_f32(p + "ffn_gate.weight", {d_model, ffn}, 12.0f + l);
        gb.add_f32(p + "ffn_up.weight", {d_model, ffn}, 14.0f + l);
        gb.add_f32(p + "ffn_down.weight", {ffn, d_model}, 16.0f + l);
        gb.add_f32(p + "inp_gate.weight", {d_model, ple_dim}, 18.0f + l);
        gb.add_f32(p + "proj.weight", {ple_dim, d_model}, 20.0f + l);
        gb.add_ones(p + "post_norm.weight", d_model);
    }
    return gb.build();
}

} // namespace

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    constexpr uint32_t kDModel = 16;

    // 1. Vision tower unit + shape + finite checks
    const auto vis_bytes = build_synthetic_vision_mmproj(16u, 8u, 32u, kDModel);
    strix::Gemma4VisionTower vis;
    std::string err;
    EXPECT_TRUE(vis.init_from_buffer(vis_bytes.data(), vis_bytes.size(), &err), "Gemma4VisionTower init");
    const int32_t grid_h = 3, grid_w = 6; // P = 18 -> pooled = 1 * 2 = 2 tokens
    std::vector<float> patches(static_cast<size_t>(grid_h * grid_w * 12), 0.5f);
    for (size_t i = 0; i < patches.size(); ++i) patches[i] = 0.5f + 0.4f * std::sin(static_cast<float>(i) * 0.23f);
    std::vector<float> img_soft;
    EXPECT_TRUE(vis.encode(patches.data(), grid_h, grid_w, img_soft, &err), "Gemma4VisionTower encode");
    EXPECT_TRUE(img_soft.size() == static_cast<size_t>(2 * kDModel), "Vision soft token shape [2, 16]");
    float vis_l1 = 0.0f;
    bool vis_finite = true;
    for (float v : img_soft) { if (!std::isfinite(v)) vis_finite = false; vis_l1 += std::fabs(v); }
    EXPECT_TRUE(vis_finite && vis_l1 > 1e-4f, "Vision soft tokens finite & non-zero");

    // 2. Audio tower unit + ClippedLinear + causal conv + finite checks
    const auto aud_bytes = build_synthetic_audio_mmproj(16u, 8u, 32u, 24u, kDModel);
    strix::Gemma4AudioTower aud;
    EXPECT_TRUE(aud.init_from_buffer(aud_bytes.data(), aud_bytes.size(), &err), "Gemma4AudioTower init");
    const int32_t num_frames = 16; // t1=8, t_sub=4 tokens
    std::vector<float> mel(static_cast<size_t>(num_frames * 16), 0.0f);
    for (size_t i = 0; i < mel.size(); ++i) mel[i] = std::cos(static_cast<float>(i) * 0.19f);
    std::vector<float> aud_soft;
    EXPECT_TRUE(aud.encode(mel.data(), num_frames, aud_soft, &err), "Gemma4AudioTower encode");
    EXPECT_TRUE(aud_soft.size() == static_cast<size_t>(4 * kDModel), "Audio soft token shape [4, 16]");
    float aud_l1 = 0.0f;
    bool aud_finite = true;
    for (float v : aud_soft) { if (!std::isfinite(v)) aud_finite = false; aud_l1 += std::fabs(v); }
    EXPECT_TRUE(aud_finite && aud_l1 > 1e-4f, "Audio soft tokens finite & non-zero");

    // 3. End-to-end multimodal soft-token prefill -> text continuation parity (CPU vs Vulkan / Metal)
    const auto txt_bytes = build_tiny_gemma4_text_gguf(kDModel);
    strix::Gemma4LoadOptions opts_cpu{};
    opts_cpu.force_cpu   = true;
    opts_cpu.max_seq_len = 64;
    opts_cpu.max_batch   = 16;
    strix::Gemma4Runner cpu;
    EXPECT_TRUE(cpu.init_from_buffer(opts_cpu, txt_bytes.data(), txt_bytes.size(), &err), "Text CPU init");
    EXPECT_TRUE(cpu.encode_image_tokens(img_soft.data(), 2, 0, &err), "CPU encode_image_tokens");
    EXPECT_TRUE(cpu.encode_audio_tokens(aud_soft.data(), 4, 2, &err), "CPU encode_audio_tokens");
    EXPECT_TRUE(cpu.current_pos() == 6, "current_pos == 6 after img(2)+aud(4)");
    std::vector<float> lc(cpu.config().vocab_size);
    const int32_t g_cpu = cpu.forward_single(5, 6, lc.data(), true);
    EXPECT_TRUE(g_cpu >= 0 && g_cpu < cpu.config().vocab_size, "CPU multimodal continuation greedy token valid");

    // Verify generate_continuation preserves prior img(2)+aud(4) KV positions and reports prompt_tokens == 6 + n_prompt
    cpu.reset();
    EXPECT_TRUE(cpu.encode_image_tokens(img_soft.data(), 2, 0, &err), "CPU re-encode image for generate_continuation");
    EXPECT_TRUE(cpu.encode_audio_tokens(aud_soft.data(), 4, 2, &err), "CPU re-encode audio for generate_continuation");
    const int32_t cont_prompt[2] = {5, 6};
    strix_gen_params_t cgp{};
    cgp.max_tokens = 4;
    cgp.temperature = 0.0f;
    cgp.top_k = 1;
    strix_metrics_t cmet{};
    const int32_t n_cont = cpu.generate_continuation(cont_prompt, 2, cgp, nullptr, nullptr, &cmet);
    EXPECT_TRUE(n_cont >= 1 && cmet.prompt_tokens == 8, "generate_continuation preserves KV pos (6+2=8)");

    strix::Gemma4LoadOptions opts_gpu = opts_cpu;
    opts_gpu.force_cpu = false;
#if STRIX_HAS_VULKAN
    opts_gpu.shader_dir = STRIX_DEFAULT_SHADER_DIR;
#endif
    strix::Gemma4Runner gpu;
    EXPECT_TRUE(gpu.init_from_buffer(opts_gpu, txt_bytes.data(), txt_bytes.size(), &err), "Text GPU init");
    if (gpu.has_vulkan() || gpu.has_metal()) {
        EXPECT_TRUE(gpu.encode_image_tokens(img_soft.data(), 2, 0, &err), "GPU encode_image_tokens");
        EXPECT_TRUE(gpu.encode_audio_tokens(aud_soft.data(), 4, 2, &err), "GPU encode_audio_tokens");
        std::vector<float> lg(gpu.config().vocab_size);
        const int32_t g_gpu = gpu.forward_single(5, 6, lg.data(), true);
        float max_diff = 0.0f;
        for (size_t i = 0; i < lc.size(); ++i) max_diff = std::max(max_diff, std::fabs(lc[i] - lg[i]));
        std::printf("[MM] backend=%s img_l1=%.4f aud_l1=%.4f max_diff=%.3e greedy cpu=%d gpu=%d\n",
                    gpu.execution_backend(), vis_l1, aud_l1, max_diff, g_cpu, g_gpu);
        EXPECT_TRUE(max_diff <= 1e-3f && g_cpu == g_gpu, "GPU vs CPU multimodal continuation parity <= 1e-3");
    } else {
        std::printf("[MM] backend=CPU img_l1=%.4f aud_l1=%.4f (GPU backend skipped)\n", vis_l1, aud_l1);
    }

    if (g_failures == 0) {
        std::printf("[PASS] test_gemma4_multimodal all checks passed!\n");
        return 0;
    }
    std::fprintf(stderr, "[FAIL] test_gemma4_multimodal had %d failure(s).\n", g_failures);
    return 1;
}
