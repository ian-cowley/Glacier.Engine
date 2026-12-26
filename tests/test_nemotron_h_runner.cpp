#include "nemotron_h_runner.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

namespace {

int g_failures = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "[FAIL] %s\n", msg);
        ++g_failures;
    }
}

uint16_t f32_to_fp16(float f) {
    uint32_t x = 0;
    std::memcpy(&x, &f, 4);
    uint32_t sign = (x >> 16) & 0x8000u;
    int32_t exp = static_cast<int32_t>((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t man = (x >> 13) & 0x03FFu;
    if (exp <= 0) return static_cast<uint16_t>(sign);
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | man);
}

void test_q5_0_dequant_exact() {
    uint8_t blk[22]{};
    const uint16_t d16 = f32_to_fp16(0.5f);
    std::memcpy(blk, &d16, 2);

    // Construct known signed 5-bit values q[0..31] in [-16, +15]
    int expected_q[32];
    uint32_t qh = 0;
    for (int i = 0; i < 32; ++i) {
        expected_q[i] = (i - 16); // -16 .. +15
        uint32_t u = static_cast<uint32_t>(expected_q[i] + 16); // 0 .. 31
        if ((u >> 4u) & 1u) qh |= (1u << i);
        if (i < 16) {
            blk[6 + i] |= static_cast<uint8_t>(u & 0x0Fu);
        } else {
            blk[6 + (i - 16)] |= static_cast<uint8_t>((u & 0x0Fu) << 4u);
        }
    }
    std::memcpy(blk + 2, &qh, 4);

    float out[32]{};
    strix::dequant_q5_0_row(blk, 32, out);
    for (int i = 0; i < 32; ++i) {
        const float want = 0.5f * static_cast<float>(expected_q[i]);
        check(std::fabs(out[i] - want) < 1e-6f, "Q5_0 dequant element matches exact d*(q5-16)");
    }
}

void test_nemotron_h_router_topk_sigmoid_bias() {
    // 8 experts, top_k=2, sigmoid + bias selection, unbiased norm * scale=2.5
    float logits[8] = {-2.0f, 0.0f, 1.0f, 0.5f, -1.0f, 2.0f, -0.5f, 0.2f};
    // Huge positive bias on expert 0 forces selection of expert 0 (even though logit=-2 -> prob=0.1192)
    // and expert 5 (logit=2 -> prob=0.8808), while weights MUST use unbiased sigmoid probs!
    float bias[8] = {5.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    uint32_t ids[2]{};
    float wts[2]{};
    strix::nemotron_h_router_topk_cpu(logits, bias, 8, 2, true, 2.5f, ids, wts);

    check(ids[0] == 0u, "router top-1 selects bias-boosted expert 0");
    check(ids[1] == 5u, "router top-2 selects highest-prob expert 5");
    const float p0 = 1.0f / (1.0f + std::exp(2.0f));
    const float p5 = 1.0f / (1.0f + std::exp(-2.0f));
    const float w0 = (p0 / (p0 + p5)) * 2.5f;
    const float w5 = (p5 / (p0 + p5)) * 2.5f;
    check(std::fabs(wts[0] - w0) < 1e-5f, "router weight[0] uses unbiased normalized sigmoid * 2.5");
    check(std::fabs(wts[1] - w5) < 1e-5f, "router weight[1] uses unbiased normalized sigmoid * 2.5");
    check(std::fabs((wts[0] + wts[1]) - 2.5f) < 1e-5f, "router normalized weights sum to expert_weights_scale");
}

// Build a minimal synthetic GGUF v3 buffer for nemotron_h_moe config parsing
void append_u32(std::vector<uint8_t>& b, uint32_t v) {
    uint8_t tmp[4]; std::memcpy(tmp, &v, 4); b.insert(b.end(), tmp, tmp + 4);
}
void append_u64(std::vector<uint8_t>& b, uint64_t v) {
    uint8_t tmp[8]; std::memcpy(tmp, &v, 8); b.insert(b.end(), tmp, tmp + 8);
}
void append_f32(std::vector<uint8_t>& b, float v) {
    uint8_t tmp[4]; std::memcpy(tmp, &v, 4); b.insert(b.end(), tmp, tmp + 4);
}
void append_str(std::vector<uint8_t>& b, const std::string& s) {
    append_u64(b, s.size());
    b.insert(b.end(), s.begin(), s.end());
}

void test_nemotron_h_config_from_archive() {
    std::vector<uint8_t> buf;
    // Header: magic "GGUF", version 3, tensor_count = 2 (token_embd + blk.1.ffn_gate_inp), kv_count = 15
    buf.insert(buf.end(), {'G', 'G', 'U', 'F'});
    append_u32(buf, 3u);
    append_u64(buf, 2u);  // n_tensors
    append_u64(buf, 15u); // n_kv

    auto kv_str = [&](const std::string& k, const std::string& v) {
        append_str(buf, k); append_u32(buf, 8u); append_str(buf, v);
    };
    auto kv_u32 = [&](const std::string& k, uint32_t v) {
        append_str(buf, k); append_u32(buf, 4u); append_u32(buf, v);
    };
    auto kv_f32 = [&](const std::string& k, float v) {
        append_str(buf, k); append_u32(buf, 6u); append_f32(buf, v);
    };
    auto kv_u32_arr = [&](const std::string& k, const std::vector<uint32_t>& arr) {
        append_str(buf, k); append_u32(buf, 9u); append_u32(buf, 4u); append_u64(buf, arr.size());
        for (uint32_t v : arr) append_u32(buf, v);
    };

    kv_str("general.architecture", "nemotron_h_moe");
    kv_str("general.name", "Synthetic-Cascade3-Test");
    kv_u32("nemotron_h_moe.block_count", 3u);
    kv_u32("nemotron_h_moe.embedding_length", 2688u);
    kv_u32("nemotron_h_moe.attention.head_count", 32u);
    kv_u32("nemotron_h_moe.attention.key_length", 128u);
    kv_u32_arr("nemotron_h_moe.attention.head_count_kv", {0u, 0u, 2u});
    kv_u32_arr("nemotron_h_moe.feed_forward_length", {0u, 1856u, 0u});
    kv_u32("nemotron_h_moe.ssm.conv_kernel", 4u);
    kv_u32("nemotron_h_moe.ssm.state_size", 128u);
    kv_u32("nemotron_h_moe.ssm.group_count", 8u);
    kv_u32("nemotron_h_moe.ssm.inner_size", 4096u);
    kv_u32("nemotron_h_moe.ssm.time_step_rank", 64u);
    kv_u32("nemotron_h_moe.expert_count", 128u);
    kv_f32("nemotron_h_moe.expert_weights_scale", 2.5f);

    // Tensor 0: token_embd.weight [2688, 16] F32
    append_str(buf, "token_embd.weight");
    append_u32(buf, 2u);
    append_u64(buf, 2688u);
    append_u64(buf, 16u);
    append_u32(buf, 0u); // F32
    append_u64(buf, 0u);

    // Tensor 1: blk.1.ffn_gate_inp.weight [2688, 128] F32
    append_str(buf, "blk.1.ffn_gate_inp.weight");
    append_u32(buf, 2u);
    append_u64(buf, 2688u);
    append_u64(buf, 128u);
    append_u32(buf, 0u); // F32
    append_u64(buf, 2688u * 16u * 4u);

    // Pad to 32-byte alignment + dummy tensor payload
    while ((buf.size() % 32u) != 0u) buf.push_back(0u);
    buf.resize(buf.size() + 2688u * (16u + 128u) * 4u, 0u);

    strix::GgufArchive ar;
    std::string err;
    check(ar.open_buffer(buf.data(), buf.size(), &err), "open synthetic nemotron_h_moe GGUF");

    strix::NemotronHConfig cfg;
    check(strix::NemotronHConfig::from_archive(ar, 36864, 64, true, cfg, &err),
          "NemotronHConfig::from_archive succeeds");
    check(cfg.n_layers == 3, "n_layers == 3");
    check(cfg.d_model == 2688, "d_model == 2688");
    check(cfg.vocab_size == 16, "vocab_size derived from token_embd");
    check(cfg.n_mamba_layers == 1 && cfg.layer_kind[0] == strix::NemotronHLayerKind::Mamba2 && cfg.mamba_slot[0] == 0,
          "layer 0 classified as Mamba2 slot 0");
    check(cfg.n_moe_layers == 1 && cfg.layer_kind[1] == strix::NemotronHLayerKind::MoeFfn,
          "layer 1 classified as MoeFfn");
    check(cfg.n_attn_layers == 1 && cfg.layer_kind[2] == strix::NemotronHLayerKind::Attention && cfg.attn_slot[2] == 0,
          "layer 2 classified as Attention slot 0");
    check(cfg.ssm_conv_dim() == 6144 && cfg.ssm_in_proj_dim() == 10304,
          "Mamba-2 derived dims match Cascade-3 (6144 / 10304)");
    check(std::fabs(cfg.expert_weights_scale - 2.5f) < 1e-6f, "expert_weights_scale == 2.5");
    check(cfg.kv_int8, "kv_int8 propagated");
}

#if STRIX_HAS_METAL && defined(__APPLE__)
void test_nemotron_h_metal_end_to_end_parity() {
    // Full 3-layer hybrid synthetic nemotron_h_moe GGUF:
    //   Layer 0: Mamba-2 (d_model=64, d_inner=64, n_head=4, n_group=2, d_state=16, d_conv=4)
    //   Layer 1: MoE FFN (n_experts=4, top_k=2, moe_ffn=32, shared_ffn=32, Q5_0 up_exps, Q8_0 down_exps)
    //   Layer 2: NoPE GQA Attention (n_heads=4, n_kv_heads=2, head_dim=32)
    constexpr int32_t D = 64, V = 16, d_inner = 64, n_head_ssm = 4, n_group = 2, d_state = 16;
    constexpr int32_t conv_dim = d_inner + 2 * n_group * d_state;        // 128
    constexpr int32_t in_proj_dim = 2 * d_inner + 2 * n_group * d_state + n_head_ssm; // 196
    constexpr int32_t n_exp = 4, top_k = 2, moe_ffn = 32, sh_ffn = 32;
    constexpr int32_t n_heads = 4, n_kv_heads = 2, head_dim = 32;
    constexpr float eps = 1e-5f, w_scale = 2.5f;

    auto pack_q5_0 = [](const std::vector<float>& src, int32_t rows, int32_t cols) {
        const int32_t nb = cols / 32;
        std::vector<uint8_t> out(static_cast<size_t>(rows) * nb * 22u, 0u);
        for (int32_t r = 0; r < rows; ++r) {
            for (int32_t b = 0; b < nb; ++b) {
                const float* x = src.data() + static_cast<size_t>(r) * cols + b * 32;
                float amax = 0.0f;
                for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(x[i]));
                const float d = amax / 15.0f;
                const uint16_t dh = f32_to_fp16(d);
                uint8_t* dst = out.data() + (static_cast<size_t>(r) * nb + b) * 22u;
                std::memcpy(dst, &dh, 2);
                uint32_t qh = 0;
                const float inv_d = (d > 1e-8f) ? (1.0f / d) : 0.0f;
                for (int i = 0; i < 32; ++i) {
                    int q = static_cast<int>(std::lround(x[i] * inv_d)) + 16;
                    q = std::clamp(q, 0, 31);
                    if ((q >> 4) & 1) qh |= (1u << i);
                    if (i < 16) dst[6 + i] |= static_cast<uint8_t>(q & 0x0F);
                    else        dst[6 + (i - 16)] |= static_cast<uint8_t>((q & 0x0F) << 4);
                }
                std::memcpy(dst + 2, &qh, 4);
            }
        }
        return out;
    };

    auto pack_q8_0 = [](const std::vector<float>& src, int32_t rows, int32_t cols) {
        const int32_t nb = cols / 32;
        std::vector<uint8_t> out(static_cast<size_t>(rows) * nb * 34u, 0u);
        for (int32_t r = 0; r < rows; ++r) {
            for (int32_t b = 0; b < nb; ++b) {
                const float* x = src.data() + static_cast<size_t>(r) * cols + b * 32;
                float amax = 0.0f;
                for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(x[i]));
                const float d = amax / 127.0f;
                const uint16_t dh = f32_to_fp16(d);
                uint8_t* dst = out.data() + (static_cast<size_t>(r) * nb + b) * 34u;
                std::memcpy(dst, &dh, 2);
                const float inv_d = (d > 1e-8f) ? (1.0f / d) : 0.0f;
                for (int i = 0; i < 32; ++i) {
                    int q = std::clamp(static_cast<int>(std::lround(x[i] * inv_d)), -127, 127);
                    dst[2 + i] = static_cast<uint8_t>(static_cast<int8_t>(q));
                }
            }
        }
        return out;
    };

    auto gen_f32 = [](size_t n, float freq, float amp, float off = 0.0f) {
        std::vector<float> v(n);
        for (size_t i = 0; i < n; ++i) v[i] = std::sin(static_cast<float>(i) * freq + off) * amp;
        return v;
    };

    auto tok_embd = gen_f32(V * D, 0.13f, 0.35f, 0.2f);
    auto out_norm = std::vector<float>(D, 1.0f);
    auto out_w    = gen_f32(V * D, 0.09f, 0.20f, 1.1f);

    // Layer 0 (Mamba-2)
    auto l0_norm = std::vector<float>(D, 1.0f);
    auto l0_in   = gen_f32(in_proj_dim * D, 0.07f, 0.18f, 0.3f);
    auto l0_out  = gen_f32(D * d_inner, 0.11f, 0.18f, 0.4f);
    auto l0_cw   = gen_f32(conv_dim * 4, 0.19f, 0.25f, 0.5f);
    auto l0_cb   = gen_f32(conv_dim, 0.23f, 0.10f, 0.6f);
    std::vector<float> l0_a(n_head_ssm, -0.5f);
    std::vector<float> l0_d(n_head_ssm, 0.25f);
    std::vector<float> l0_dtb(n_head_ssm, -0.2f);
    auto l0_snorm = std::vector<float>(d_inner, 1.0f);

    // Layer 1 (MoE)
    auto l1_norm   = std::vector<float>(D, 1.0f);
    auto l1_gate   = gen_f32(n_exp * D, 0.17f, 0.25f, 0.7f);
    auto l1_bias   = std::vector<float>{0.05f, -0.02f, 0.08f, -0.04f};
    auto l1_up_f   = gen_f32(n_exp * moe_ffn * D, 0.05f, 0.22f, 0.8f);
    auto l1_dn_f   = gen_f32(n_exp * D * moe_ffn, 0.06f, 0.22f, 0.9f);
    auto l1_up_q5  = pack_q5_0(l1_up_f, n_exp * moe_ffn, D);
    auto l1_dn_q8  = pack_q8_0(l1_dn_f, n_exp * D, moe_ffn);
    auto l1_shu    = gen_f32(sh_ffn * D, 0.08f, 0.18f, 1.2f);
    auto l1_shd    = gen_f32(D * sh_ffn, 0.09f, 0.18f, 1.3f);

    // Layer 2 (Attention)
    auto l2_norm = std::vector<float>(D, 1.0f);
    auto l2_q    = gen_f32(n_heads * head_dim * D, 0.07f, 0.15f, 1.4f);
    auto l2_k    = gen_f32(n_kv_heads * head_dim * D, 0.08f, 0.15f, 1.5f);
    auto l2_v    = gen_f32(n_kv_heads * head_dim * D, 0.09f, 0.15f, 1.6f);
    auto l2_o    = gen_f32(D * n_heads * head_dim, 0.10f, 0.15f, 1.7f);

    // Dequantize Q5_0 / Q8_0 weights for exact CPU reference matching GPU quantized tensors
    std::vector<float> l1_up_dq(n_exp * moe_ffn * D);
    for (int r = 0; r < n_exp * moe_ffn; ++r) {
        strix::dequant_q5_0_row(l1_up_q5.data() + static_cast<size_t>(r) * (D / 32) * 22u, D,
                                l1_up_dq.data() + static_cast<size_t>(r) * D);
    }
    std::vector<float> l1_dn_dq(n_exp * D * moe_ffn);
    for (int r = 0; r < n_exp * D; ++r) {
        const uint8_t* src = l1_dn_q8.data() + static_cast<size_t>(r) * (moe_ffn / 32) * 34u;
        uint16_t dh = 0; std::memcpy(&dh, src, 2);
        uint32_t bits = (static_cast<uint32_t>(dh & 0x8000u) << 16) |
                        ((((dh >> 10) & 0x1Fu) + 112u) << 23) | ((dh & 0x03FFu) << 13);
        float d = 0.0f; if (((dh >> 10) & 0x1Fu) != 0) std::memcpy(&d, &bits, 4);
        for (int i = 0; i < moe_ffn; ++i) {
            l1_dn_dq[static_cast<size_t>(r) * moe_ffn + i] = d * static_cast<float>(static_cast<int8_t>(src[2 + i]));
        }
    }

    // Build GGUF v3 file
    struct TDef { std::string name; std::vector<uint64_t> ne; uint32_t type; std::vector<uint8_t> data; };
    auto to_bytes = [](const std::vector<float>& v) {
        std::vector<uint8_t> b(v.size() * 4u);
        std::memcpy(b.data(), v.data(), b.size());
        return b;
    };
    std::vector<TDef> tensors = {
        {"token_embd.weight",          {D, V}, 0u, to_bytes(tok_embd)},
        {"output_norm.weight",         {D}, 0u, to_bytes(out_norm)},
        {"output.weight",              {D, V}, 0u, to_bytes(out_w)},
        {"blk.0.attn_norm.weight",     {D}, 0u, to_bytes(l0_norm)},
        {"blk.0.ssm_in.weight",        {D, in_proj_dim}, 0u, to_bytes(l0_in)},
        {"blk.0.ssm_out.weight",       {d_inner, D}, 0u, to_bytes(l0_out)},
        {"blk.0.ssm_conv1d.weight",    {4, conv_dim}, 0u, to_bytes(l0_cw)},
        {"blk.0.ssm_conv1d.bias",      {conv_dim}, 0u, to_bytes(l0_cb)},
        {"blk.0.ssm_a",                {n_head_ssm}, 0u, to_bytes(l0_a)},
        {"blk.0.ssm_d",                {n_head_ssm}, 0u, to_bytes(l0_d)},
        {"blk.0.ssm_dt.bias",          {n_head_ssm}, 0u, to_bytes(l0_dtb)},
        {"blk.0.ssm_norm.weight",      {d_inner}, 0u, to_bytes(l0_snorm)},
        {"blk.1.attn_norm.weight",     {D}, 0u, to_bytes(l1_norm)},
        {"blk.1.ffn_gate_inp.weight",  {D, n_exp}, 0u, to_bytes(l1_gate)},
        {"blk.1.exp_probs_b.bias",     {n_exp}, 0u, to_bytes(l1_bias)},
        {"blk.1.ffn_up_exps.weight",   {D, moe_ffn, n_exp}, 6u /*Q5_0*/, l1_up_q5},
        {"blk.1.ffn_down_exps.weight", {moe_ffn, D, n_exp}, 8u /*Q8_0*/, l1_dn_q8},
        {"blk.1.ffn_up_shexp.weight",  {D, sh_ffn}, 0u, to_bytes(l1_shu)},
        {"blk.1.ffn_down_shexp.weight",{sh_ffn, D}, 0u, to_bytes(l1_shd)},
        {"blk.2.attn_norm.weight",     {D}, 0u, to_bytes(l2_norm)},
        {"blk.2.attn_q.weight",        {D, n_heads * head_dim}, 0u, to_bytes(l2_q)},
        {"blk.2.attn_k.weight",        {D, n_kv_heads * head_dim}, 0u, to_bytes(l2_k)},
        {"blk.2.attn_v.weight",        {D, n_kv_heads * head_dim}, 0u, to_bytes(l2_v)},
        {"blk.2.attn_output.weight",   {n_heads * head_dim, D}, 0u, to_bytes(l2_o)},
    };

    std::vector<uint8_t> buf;
    buf.insert(buf.end(), {'G', 'G', 'U', 'F'});
    append_u32(buf, 3u);
    append_u64(buf, tensors.size());
    append_u64(buf, 21u);

    auto kv_str = [&](const std::string& k, const std::string& v) {
        append_str(buf, k); append_u32(buf, 8u); append_str(buf, v);
    };
    auto kv_u32 = [&](const std::string& k, uint32_t v) {
        append_str(buf, k); append_u32(buf, 4u); append_u32(buf, v);
    };
    auto kv_f32 = [&](const std::string& k, float v) {
        append_str(buf, k); append_u32(buf, 6u); append_f32(buf, v);
    };
    auto kv_u32_arr = [&](const std::string& k, const std::vector<uint32_t>& arr) {
        append_str(buf, k); append_u32(buf, 9u); append_u32(buf, 4u); append_u64(buf, arr.size());
        for (uint32_t v : arr) append_u32(buf, v);
    };
    auto kv_str_arr = [&](const std::string& k, const std::vector<std::string>& arr) {
        append_str(buf, k); append_u32(buf, 9u); append_u32(buf, 8u); append_u64(buf, arr.size());
        for (const auto& s : arr) append_str(buf, s);
    };

    kv_str("general.architecture", "nemotron_h_moe");
    kv_str("general.name", "Synthetic-NemotronH-Metal");
    kv_u32("nemotron_h_moe.block_count", 3u);
    kv_u32("nemotron_h_moe.embedding_length", D);
    kv_u32("nemotron_h_moe.attention.head_count", n_heads);
    kv_u32("nemotron_h_moe.attention.key_length", head_dim);
    kv_u32_arr("nemotron_h_moe.attention.head_count_kv", {0u, 0u, n_kv_heads});
    kv_u32_arr("nemotron_h_moe.feed_forward_length", {0u, moe_ffn, 0u});
    kv_f32("nemotron_h_moe.attention.layer_norm_rms_epsilon", eps);
    kv_u32("nemotron_h_moe.ssm.conv_kernel", 4u);
    kv_u32("nemotron_h_moe.ssm.state_size", d_state);
    kv_u32("nemotron_h_moe.ssm.group_count", n_group);
    kv_u32("nemotron_h_moe.ssm.inner_size", d_inner);
    kv_u32("nemotron_h_moe.ssm.time_step_rank", n_head_ssm);
    kv_u32("nemotron_h_moe.expert_count", n_exp);
    kv_u32("nemotron_h_moe.expert_used_count", top_k);
    kv_u32("nemotron_h_moe.expert_feed_forward_length", moe_ffn);
    kv_u32("nemotron_h_moe.expert_shared_feed_forward_length", sh_ffn);
    kv_f32("nemotron_h_moe.expert_weights_scale", w_scale);
    std::vector<std::string> vocab;
    for (int i = 0; i < V; ++i) vocab.push_back("tok" + std::to_string(i));
    kv_str_arr("tokenizer.ggml.tokens", vocab);
    kv_str("tokenizer.ggml.model", "gpt2");

    uint64_t offset = 0;
    for (const auto& t : tensors) {
        append_str(buf, t.name);
        append_u32(buf, static_cast<uint32_t>(t.ne.size()));
        for (uint64_t d : t.ne) append_u64(buf, d);
        append_u32(buf, t.type);
        append_u64(buf, offset);
        offset += (t.data.size() + 31u) & ~uint64_t(31u);
    }
    while ((buf.size() % 32u) != 0u) buf.push_back(0u);
    for (const auto& t : tensors) {
        buf.insert(buf.end(), t.data.begin(), t.data.end());
        while ((buf.size() % 32u) != 0u) buf.push_back(0u);
    }

    const std::string tmp_path = "/tmp/test_nemotron_h_metal_synth.gguf";
    {
        FILE* f = std::fopen(tmp_path.c_str(), "wb");
        check(f != nullptr, "write synthetic nemotron_h GGUF");
        if (f) {
            std::fwrite(buf.data(), 1, buf.size(), f);
            std::fclose(f);
        }
    }

    // Pure CPU FP32 reference forward for 6 tokens (5 prefill + 1 single decode)
    const int32_t seq[6] = {1, 4, 2, 7, 3, 5};
    auto rmsnorm_cpu = [](const float* x, const float* w, float* y, int dim, float e) {
        float ss = 0.0f;
        for (int i = 0; i < dim; ++i) ss += x[i] * x[i];
        float inv = 1.0f / std::sqrt(ss / dim + e);
        for (int i = 0; i < dim; ++i) y[i] = x[i] * inv * w[i];
    };
    auto matvec = [](const float* w, const float* x, float* y, int K, int N) {
        for (int n = 0; n < N; ++n) {
            double s = 0.0;
            for (int k = 0; k < K; ++k) s += static_cast<double>(w[n * K + k]) * x[k];
            y[n] = static_cast<float>(s);
        }
    };
    std::vector<float> conv_st(3 * conv_dim, 0.0f);
    std::vector<float> ssm_st(d_inner * d_state, 0.0f);
    std::vector<float> k_hist(6 * n_kv_heads * head_dim, 0.0f);
    std::vector<float> v_hist(6 * n_kv_heads * head_dim, 0.0f);
    std::vector<float> ref_logits_p5(V, 0.0f), ref_logits_d6(V, 0.0f);

    for (int step = 0; step < 6; ++step) {
        std::vector<float> x(tok_embd.begin() + seq[step] * D, tok_embd.begin() + (seq[step] + 1) * D);
        std::vector<float> nrm(D);

        // Layer 0: Mamba-2
        rmsnorm_cpu(x.data(), l0_norm.data(), nrm.data(), D, eps);
        std::vector<float> zx(in_proj_dim), cout(conv_dim), my(d_inner), proj(D);
        matvec(l0_in.data(), nrm.data(), zx.data(), D, in_proj_dim);
        for (int c = 0; c < conv_dim; ++c) {
            float cur = zx[d_inner + c];
            float acc = conv_st[0 * conv_dim + c] * l0_cw[c * 4 + 0]
                      + conv_st[1 * conv_dim + c] * l0_cw[c * 4 + 1]
                      + conv_st[2 * conv_dim + c] * l0_cw[c * 4 + 2]
                      + cur * l0_cw[c * 4 + 3] + l0_cb[c];
            cout[c] = acc / (1.0f + std::exp(-acc));
            conv_st[0 * conv_dim + c] = conv_st[1 * conv_dim + c];
            conv_st[1 * conv_dim + c] = conv_st[2 * conv_dim + c];
            conv_st[2 * conv_dim + c] = cur;
        }
        const int dt_off = 2 * d_inner + 2 * n_group * d_state;
        const int hd_ssm = d_inner / n_head_ssm;
        for (int ii = 0; ii < d_inner; ++ii) {
            int h = ii / hd_ssm;
            int g = h / (n_head_ssm / n_group);
            float dt_in = zx[dt_off + h] + l0_dtb[h];
            float dt = (dt_in > 20.0f) ? dt_in : std::log(1.0f + std::exp(dt_in));
            float dA = std::exp(dt * l0_a[h]);
            float xv = cout[ii];
            float yv = xv * l0_d[h];
            for (int ds = 0; ds < d_state; ++ds) {
                float Bv = cout[d_inner + g * d_state + ds];
                float Cv = cout[d_inner + n_group * d_state + g * d_state + ds];
                float& st = ssm_st[ii * d_state + ds];
                st = dA * st + xv * dt * Bv;
                yv += st * Cv;
            }
            float zv = zx[ii];
            my[ii] = yv * (zv / (1.0f + std::exp(-zv)));
        }
        const int gsz = d_inner / n_group;
        for (int g = 0; g < n_group; ++g) {
            rmsnorm_cpu(my.data() + g * gsz, l0_snorm.data() + g * gsz, my.data() + g * gsz, gsz, eps);
        }
        matvec(l0_out.data(), my.data(), proj.data(), d_inner, D);
        for (int i = 0; i < D; ++i) x[i] += proj[i];

        // Layer 1: MoE + shared
        rmsnorm_cpu(x.data(), l1_norm.data(), nrm.data(), D, eps);
        std::vector<float> rlog(n_exp), rwts(top_k), moe_o(D, 0.0f), sh_a(sh_ffn), sh_o(D);
        std::vector<uint32_t> rids(top_k);
        matvec(l1_gate.data(), nrm.data(), rlog.data(), D, n_exp);
        strix::nemotron_h_router_topk_cpu(rlog.data(), l1_bias.data(), n_exp, top_k, true, w_scale, rids.data(), rwts.data());
        for (int k = 0; k < top_k; ++k) {
            int e = static_cast<int>(rids[k]);
            std::vector<float> act(moe_ffn), dn(D);
            matvec(l1_up_dq.data() + e * moe_ffn * D, nrm.data(), act.data(), D, moe_ffn);
            for (float& a : act) { float v = std::max(a, 0.0f); a = v * v; }
            matvec(l1_dn_dq.data() + e * D * moe_ffn, act.data(), dn.data(), moe_ffn, D);
            for (int i = 0; i < D; ++i) moe_o[i] += rwts[k] * dn[i];
        }
        matvec(l1_shu.data(), nrm.data(), sh_a.data(), D, sh_ffn);
        for (float& a : sh_a) { float v = std::max(a, 0.0f); a = v * v; }
        matvec(l1_shd.data(), sh_a.data(), sh_o.data(), sh_ffn, D);
        for (int i = 0; i < D; ++i) x[i] += moe_o[i] + sh_o[i];

        // Layer 2: NoPE GQA Attention
        rmsnorm_cpu(x.data(), l2_norm.data(), nrm.data(), D, eps);
        std::vector<float> q(n_heads * head_dim), k(n_kv_heads * head_dim), v(n_kv_heads * head_dim), ao(n_heads * head_dim, 0.0f);
        matvec(l2_q.data(), nrm.data(), q.data(), D, n_heads * head_dim);
        matvec(l2_k.data(), nrm.data(), k.data(), D, n_kv_heads * head_dim);
        matvec(l2_v.data(), nrm.data(), v.data(), D, n_kv_heads * head_dim);
        std::memcpy(k_hist.data() + step * n_kv_heads * head_dim, k.data(), k.size() * 4u);
        std::memcpy(v_hist.data() + step * n_kv_heads * head_dim, v.data(), v.size() * 4u);
        const float sc = 1.0f / std::sqrt(static_cast<float>(head_dim));
        for (int h = 0; h < n_heads; ++h) {
            int kvh = h / (n_heads / n_kv_heads);
            std::vector<float> scores(step + 1);
            float mx = -1e30f;
            for (int t = 0; t <= step; ++t) {
                float dp = 0.0f;
                for (int d = 0; d < head_dim; ++d) {
                    dp += q[h * head_dim + d] * k_hist[(t * n_kv_heads + kvh) * head_dim + d];
                }
                scores[t] = dp * sc;
                mx = std::max(mx, scores[t]);
            }
            float sum = 0.0f;
            for (int t = 0; t <= step; ++t) { scores[t] = std::exp(scores[t] - mx); sum += scores[t]; }
            for (int t = 0; t <= step; ++t) {
                float w = scores[t] / sum;
                for (int d = 0; d < head_dim; ++d) {
                    ao[h * head_dim + d] += w * v_hist[(t * n_kv_heads + kvh) * head_dim + d];
                }
            }
        }
        matvec(l2_o.data(), ao.data(), proj.data(), n_heads * head_dim, D);
        for (int i = 0; i < D; ++i) x[i] += proj[i];

        rmsnorm_cpu(x.data(), out_norm.data(), nrm.data(), D, eps);
        if (step == 4) matvec(out_w.data(), nrm.data(), ref_logits_p5.data(), D, V);
        if (step == 5) matvec(out_w.data(), nrm.data(), ref_logits_d6.data(), D, V);
    }

    for (bool kv_i8 : {false, true}) {
        strix::NemotronHRunner runner;
        strix::NemotronHLoadOptions opts{};
        opts.max_seq_len = 64;
        opts.max_batch   = 8;
        opts.use_int8_kv = kv_i8;
        std::string err;
        check(runner.init(opts, tmp_path, &err), ("NemotronHRunner Metal init (" + std::string(kv_i8 ? "INT8" : "FP16") + ")").c_str());
        if (!runner.has_metal()) continue;

        std::vector<float> got_p5(V, 0.0f), got_d6(V, 0.0f);
        check(runner.prefill(seq, 5, 0, got_p5.data(), true), "NemotronHRunner Metal prefill(5)");
        const int32_t tok = runner.forward_single(seq[5], 5, got_d6.data());
        check(tok >= 0 && tok < V, "NemotronHRunner Metal forward_single valid token");

        auto check_vec = [&](const char* tag, const std::vector<float>& got, const std::vector<float>& ref) {
            float max_abs = 0.0f;
            double dot = 0.0, na = 0.0, nb = 0.0;
            for (int i = 0; i < V; ++i) {
                max_abs = std::max(max_abs, std::fabs(got[i] - ref[i]));
                dot += static_cast<double>(got[i]) * ref[i];
                na  += static_cast<double>(got[i]) * got[i];
                nb  += static_cast<double>(ref[i]) * ref[i];
            }
            const double cos = (na > 0 && nb > 0) ? (dot / (std::sqrt(na) * std::sqrt(nb))) : 0.0;
            std::printf("[PARITY] NemotronH Metal (%s, %s): maxAbsErr=%.3e | cosSim=%.6f\n",
                        kv_i8 ? "INT8-KV" : "FP16-KV", tag, max_abs, cos);
            check(max_abs <= (kv_i8 ? 5e-3f : 2e-3f) && cos >= 0.9999, "NemotronH Metal vs CPU reference parity");
        };
        check_vec("prefill5", got_p5, ref_logits_p5);
        check_vec("decode6",  got_d6, ref_logits_d6);

        int32_t ref_best = 0;
        for (int i = 1; i < V; ++i) if (ref_logits_d6[i] > ref_logits_d6[ref_best]) ref_best = i;
        check(tok == ref_best, "NemotronH Metal argmax matches CPU reference");
        runner.destroy();
    }

    // ------------------------------------------------------------------------
    // Mamba-2 Chunk-Parallel State-Rollback Verification & Lossless Speculative Decode
    // ------------------------------------------------------------------------
    {
        strix::NemotronHRunner ref_runner, test_runner;
        strix::NemotronHLoadOptions opts{};
        opts.max_seq_len = 160;
        opts.max_batch   = 16;
        opts.use_int8_kv = false;
        std::string err;
        check(ref_runner.init(opts, tmp_path, &err), "Mamba2 rollback ref_runner init");
        check(test_runner.init(opts, tmp_path, &err), "Mamba2 rollback test_runner init");
        check(test_runner.supports_mamba_rollback(), "NemotronHRunner Metal supports_mamba_rollback()");

        auto compare_logits = [&](const char* tag, const float* got, const float* ref, int32_t n, float tol) {
            float max_abs = 0.0f;
            double dot = 0.0, na = 0.0, nb = 0.0;
            for (int32_t i = 0; i < n; ++i) {
                max_abs = std::max(max_abs, std::fabs(got[i] - ref[i]));
                dot += static_cast<double>(got[i]) * ref[i];
                na  += static_cast<double>(got[i]) * got[i];
                nb  += static_cast<double>(ref[i]) * ref[i];
            }
            const double cos = (na > 0 && nb > 0) ? (dot / (std::sqrt(na) * std::sqrt(nb))) : 0.0;
            std::printf("[PARITY] NemotronH Mamba2-Rollback (%s): maxAbsErr=%.3e | cosSim=%.6f\n",
                        tag, max_abs, cos);
            check(max_abs <= tol && cos >= 0.99999, tag);
        };

        const int32_t prefix[4] = {1, 4, 2, 7};
        const int32_t truth[9]  = {3, 5, 8, 2, 6, 9, 1, 11, 4};
        const int32_t bogus[5]  = {15, 14, 13, 12, 11};
        const int32_t partial[5]= {3, 5, 15, 14, 13}; // first 2 match truth[0..1], last 3 diverge!

        // Build exact sequential reference logits after prefix + truth[0..8]
        check(ref_runner.prefill(prefix, 4, 0, nullptr, false), "ref prefill(4)");
        std::vector<std::vector<float>> seq_logits(9, std::vector<float>(V, 0.0f));
        std::vector<int32_t> seq_argmax(9, -1);
        for (int i = 0; i < 9; ++i) {
            seq_argmax[i] = ref_runner.forward_single(truth[i], 4 + i, seq_logits[i].data());
            check(seq_argmax[i] >= 0 && seq_argmax[i] < V, "ref forward_single valid");
        }

        // Case 1: Pure Rollback (n_accept == 0) — verify bogus[0..4], rollback, then verify truth[0..4]
        check(test_runner.prefill(prefix, 4, 0, nullptr, false), "test prefill(4)");
        std::vector<int32_t> v_arg(5, -1);
        std::vector<float>   v_log(5 * V, 0.0f);
        check(test_runner.forward_verify_chain(bogus, 5, 4, v_arg.data(), v_log.data()),
              "forward_verify_chain(bogus, 5)");
        test_runner.rollback_verify();
        check(test_runner.current_pos() == 4, "rollback_verify restores cur_pos == 4");

        // Verify truth[0..4] in one batched pass and compare ALL 5 logit rows + argmaxes vs sequential!
        check(test_runner.forward_verify_chain(truth, 5, 4, v_arg.data(), v_log.data()),
              "forward_verify_chain(truth, 5) after pure rollback");
        for (int i = 0; i < 5; ++i) {
            check(v_arg[i] == seq_argmax[i], "verify_chain argmax matches sequential after rollback");
            compare_logits(("verify_step_" + std::to_string(i)).c_str(),
                           v_log.data() + static_cast<size_t>(i) * V, seq_logits[i].data(), V, 5e-5f);
        }
        test_runner.rollback_verify();

        // Case 2: Partial Commit (n_accept == 2 out of K == 5), then 7 subsequent single steps
        check(test_runner.forward_verify_chain(partial, 5, 4, v_arg.data(), v_log.data()),
              "forward_verify_chain(partial, 5)");
        check(v_arg[0] == seq_argmax[0] && v_arg[1] == seq_argmax[1], "partial prefix argmax[0..1] exact");
        check(test_runner.commit_verify_prefix(2), "commit_verify_prefix(2)");
        check(test_runner.current_pos() == 6, "commit_verify_prefix(2) advances cur_pos to 6");
        for (int i = 2; i < 9; ++i) {
            std::vector<float> got(V, 0.0f);
            const int32_t a = test_runner.forward_single(truth[i], 4 + i, got.data());
            check(a == seq_argmax[i], "post-partial-commit decode argmax matches sequential");
            compare_logits(("post_partial_step_" + std::to_string(i)).c_str(),
                           got.data(), seq_logits[i].data(), V, 5e-5f);
        }

        // Case 3: Full Commit (n_accept == K == 5), then 4 subsequent single steps
        test_runner.reset();
        check(test_runner.prefill(prefix, 4, 0, nullptr, false), "test reset + prefill(4)");
        check(test_runner.forward_verify_chain(truth, 5, 4, v_arg.data(), nullptr),
              "forward_verify_chain(truth, 5) for full commit");
        check(test_runner.commit_verify_prefix(5), "commit_verify_prefix(5)");
        check(test_runner.current_pos() == 9, "commit_verify_prefix(5) advances cur_pos to 9");
        for (int i = 5; i < 9; ++i) {
            std::vector<float> got(V, 0.0f);
            const int32_t a = test_runner.forward_single(truth[i], 4 + i, got.data());
            check(a == seq_argmax[i], "post-full-commit decode argmax matches sequential");
            compare_logits(("post_full_step_" + std::to_string(i)).c_str(),
                           got.data(), seq_logits[i].data(), V, 5e-5f);
        }

        // Case 4: End-to-End Lossless Speculative generate() vs Non-Speculative greedy generate()
        // Prompt embeds all 16 3-grams (2, 7, x, (x+1)%16, (x+2)%16) and ends with (2, 7),
        // guaranteeing PromptLookupDrafter triggers on step 1 for any greedy next token g0 in [0..15]!
        std::vector<int32_t> spec_prompt;
        for (int32_t x = 0; x < V; ++x) {
            spec_prompt.push_back(2);
            spec_prompt.push_back(7);
            spec_prompt.push_back(x);
            spec_prompt.push_back((x + 1) % V);
            spec_prompt.push_back((x + 2) % V);
        }
        spec_prompt.push_back(2);
        spec_prompt.push_back(7);

        strix_gen_params_t gp{};
        gp.max_tokens  = 16;
        gp.temperature = 0.0f;
        gp.seed        = 42;

        std::vector<int32_t> toks_base, toks_spec;
        auto cb_collect = [](int32_t tok, const char* /*piece*/, void* ud) -> int32_t {
            static_cast<std::vector<int32_t>*>(ud)->push_back(tok);
            return 0;
        };

        ref_runner.set_speculative_enabled(false);
        const int32_t n_base = ref_runner.generate(spec_prompt.data(), static_cast<int32_t>(spec_prompt.size()),
                                                   gp, cb_collect, &toks_base, nullptr);
        test_runner.set_speculative_enabled(true);
        const int32_t n_spec = test_runner.generate(spec_prompt.data(), static_cast<int32_t>(spec_prompt.size()),
                                                    gp, cb_collect, &toks_spec, nullptr);

        const auto st = test_runner.last_speculative_stats();
        std::printf("[SPEC] NemotronH Metal lossless generate(): base=%d spec=%d | verify_batches=%d drafted=%d accepted=%d rollbacks=%d\n",
                    n_base, n_spec, st.verify_batches, st.drafted_tokens, st.accepted_tokens, st.rollbacks);
        check(n_base == 16 && n_spec == 16, "both baseline and speculative generate 16 tokens");
        check(st.verify_batches >= 1 && st.drafted_tokens >= 2, "PromptLookupDrafter exercised Mamba-2 rollback verify");
        check(toks_base == toks_spec, "lossless speculative generate() matches non-speculative greedy token-for-token");

        ref_runner.destroy();
        test_runner.destroy();
    }
    std::remove(tmp_path.c_str());
}
#endif

#if STRIX_HAS_VULKAN
void test_nemotron_h_vulkan_end_to_end_and_mamba2_rollback() {
    {
        strix::VkRuntime probe;
        std::string perr;
        if (!probe.init(0, &perr)) {
            std::printf("[SKIP] No Vulkan GPU ICD available for NemotronH Vulkan rollback parity (%s)\n", perr.c_str());
            return;
        }
        probe.destroy();
    }

    // Full 3-layer hybrid synthetic nemotron_h_moe GGUF matching Cascade-3 head_dim=128:
    //   Layer 0: Mamba-2 (d_model=128, d_inner=128, n_head=4, n_group=2, d_state=16, d_conv=4)
    //   Layer 1: MoE FFN (n_experts=4, top_k=2, moe_ffn=64, shared_ffn=64, Q5_0 up_exps, Q8_0 down_exps)
    //   Layer 2: NoPE GQA Attention (n_heads=4, n_kv_heads=2, head_dim=128)
    constexpr int32_t D = 128, V = 16, d_inner = 128, n_head_ssm = 4, n_group = 2, d_state = 16;
    constexpr int32_t conv_dim = d_inner + 2 * n_group * d_state;                     // 192
    constexpr int32_t in_proj_dim = 2 * d_inner + 2 * n_group * d_state + n_head_ssm; // 324
    constexpr int32_t n_exp = 4, top_k = 2, moe_ffn = 64, sh_ffn = 64;
    constexpr int32_t n_heads = 4, n_kv_heads = 2, head_dim = 128;
    constexpr float eps = 1e-5f, w_scale = 2.5f;

    auto pack_q5_0 = [](const std::vector<float>& src, int32_t rows, int32_t cols) {
        const int32_t nb = cols / 32;
        std::vector<uint8_t> out(static_cast<size_t>(rows) * nb * 22u, 0u);
        for (int32_t r = 0; r < rows; ++r) {
            for (int32_t b = 0; b < nb; ++b) {
                const float* x = src.data() + static_cast<size_t>(r) * cols + b * 32;
                float amax = 0.0f;
                for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(x[i]));
                const float d = amax / 15.0f;
                const uint16_t dh = f32_to_fp16(d);
                uint8_t* dst = out.data() + (static_cast<size_t>(r) * nb + b) * 22u;
                std::memcpy(dst, &dh, 2);
                uint32_t qh = 0;
                const float inv_d = (d > 1e-8f) ? (1.0f / d) : 0.0f;
                for (int i = 0; i < 32; ++i) {
                    int q = static_cast<int>(std::lround(x[i] * inv_d)) + 16;
                    q = std::clamp(q, 0, 31);
                    if ((q >> 4) & 1) qh |= (1u << i);
                    if (i < 16) dst[6 + i] |= static_cast<uint8_t>(q & 0x0F);
                    else        dst[6 + (i - 16)] |= static_cast<uint8_t>((q & 0x0F) << 4);
                }
                std::memcpy(dst + 2, &qh, 4);
            }
        }
        return out;
    };

    auto pack_q8_0 = [](const std::vector<float>& src, int32_t rows, int32_t cols) {
        const int32_t nb = cols / 32;
        std::vector<uint8_t> out(static_cast<size_t>(rows) * nb * 34u, 0u);
        for (int32_t r = 0; r < rows; ++r) {
            for (int32_t b = 0; b < nb; ++b) {
                const float* x = src.data() + static_cast<size_t>(r) * cols + b * 32;
                float amax = 0.0f;
                for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(x[i]));
                const float d = amax / 127.0f;
                const uint16_t dh = f32_to_fp16(d);
                uint8_t* dst = out.data() + (static_cast<size_t>(r) * nb + b) * 34u;
                std::memcpy(dst, &dh, 2);
                const float inv_d = (d > 1e-8f) ? (1.0f / d) : 0.0f;
                for (int i = 0; i < 32; ++i) {
                    int q = std::clamp(static_cast<int>(std::lround(x[i] * inv_d)), -127, 127);
                    dst[2 + i] = static_cast<uint8_t>(static_cast<int8_t>(q));
                }
            }
        }
        return out;
    };

    auto gen_f32 = [](size_t n, float freq, float amp, float off = 0.0f) {
        std::vector<float> v(n);
        for (size_t i = 0; i < n; ++i) v[i] = std::sin(static_cast<float>(i) * freq + off) * amp;
        return v;
    };

    auto tok_embd = gen_f32(V * D, 0.13f, 0.35f, 0.2f);
    auto out_norm = std::vector<float>(D, 1.0f);
    auto out_w    = gen_f32(V * D, 0.09f, 0.20f, 1.1f);

    auto l0_norm  = std::vector<float>(D, 1.0f);
    auto l0_in    = gen_f32(in_proj_dim * D, 0.07f, 0.16f, 0.3f);
    auto l0_out   = gen_f32(D * d_inner, 0.11f, 0.16f, 0.4f);
    auto l0_cw    = gen_f32(conv_dim * 4, 0.19f, 0.22f, 0.5f);
    auto l0_cb    = gen_f32(conv_dim, 0.23f, 0.10f, 0.6f);
    std::vector<float> l0_a(n_head_ssm, -0.5f);
    std::vector<float> l0_d(n_head_ssm, 0.25f);
    std::vector<float> l0_dtb(n_head_ssm, -0.2f);
    auto l0_snorm = std::vector<float>(d_inner, 1.0f);

    auto l1_norm  = std::vector<float>(D, 1.0f);
    auto l1_gate  = gen_f32(n_exp * D, 0.17f, 0.25f, 0.7f);
    auto l1_bias  = std::vector<float>{0.05f, -0.02f, 0.08f, -0.04f};
    auto l1_up_f  = gen_f32(n_exp * moe_ffn * D, 0.05f, 0.18f, 0.8f);
    auto l1_dn_f  = gen_f32(n_exp * D * moe_ffn, 0.06f, 0.18f, 0.9f);
    auto l1_up_q5 = pack_q5_0(l1_up_f, n_exp * moe_ffn, D);
    auto l1_dn_q8 = pack_q8_0(l1_dn_f, n_exp * D, moe_ffn);
    auto l1_shu   = gen_f32(sh_ffn * D, 0.08f, 0.16f, 1.2f);
    auto l1_shd   = gen_f32(D * sh_ffn, 0.09f, 0.16f, 1.3f);

    auto l2_norm = std::vector<float>(D, 1.0f);
    auto l2_q    = gen_f32(n_heads * head_dim * D, 0.07f, 0.12f, 1.4f);
    auto l2_k    = gen_f32(n_kv_heads * head_dim * D, 0.08f, 0.12f, 1.5f);
    auto l2_v    = gen_f32(n_kv_heads * head_dim * D, 0.09f, 0.12f, 1.6f);
    auto l2_o    = gen_f32(D * n_heads * head_dim, 0.10f, 0.12f, 1.7f);

    std::vector<float> l1_up_dq(n_exp * moe_ffn * D);
    for (int r = 0; r < n_exp * moe_ffn; ++r) {
        strix::dequant_q5_0_row(l1_up_q5.data() + static_cast<size_t>(r) * (D / 32) * 22u, D,
                                l1_up_dq.data() + static_cast<size_t>(r) * D);
    }
    std::vector<float> l1_dn_dq(n_exp * D * moe_ffn);
    for (int r = 0; r < n_exp * D; ++r) {
        for (int b = 0; b < moe_ffn / 32; ++b) {
            const uint8_t* src = l1_dn_q8.data() + (static_cast<size_t>(r) * (moe_ffn / 32) + b) * 34u;
            uint16_t dh = 0; std::memcpy(&dh, src, 2);
            uint32_t bits = (static_cast<uint32_t>(dh & 0x8000u) << 16) |
                            ((((dh >> 10) & 0x1Fu) + 112u) << 23) | ((dh & 0x03FFu) << 13);
            float d = 0.0f; if (((dh >> 10) & 0x1Fu) != 0) std::memcpy(&d, &bits, 4);
            for (int i = 0; i < 32; ++i) {
                l1_dn_dq[static_cast<size_t>(r) * moe_ffn + b * 32 + i] =
                    d * static_cast<float>(static_cast<int8_t>(src[2 + i]));
            }
        }
    }

    struct TDef { std::string name; std::vector<uint64_t> ne; uint32_t type; std::vector<uint8_t> data; };
    auto to_bytes = [](const std::vector<float>& v) {
        std::vector<uint8_t> b(v.size() * 4u);
        std::memcpy(b.data(), v.data(), b.size());
        return b;
    };
    std::vector<TDef> tensors = {
        {"token_embd.weight",          {D, V}, 0u, to_bytes(tok_embd)},
        {"output_norm.weight",         {D}, 0u, to_bytes(out_norm)},
        {"output.weight",              {D, V}, 0u, to_bytes(out_w)},
        {"blk.0.attn_norm.weight",     {D}, 0u, to_bytes(l0_norm)},
        {"blk.0.ssm_in.weight",        {D, in_proj_dim}, 0u, to_bytes(l0_in)},
        {"blk.0.ssm_out.weight",       {d_inner, D}, 0u, to_bytes(l0_out)},
        {"blk.0.ssm_conv1d.weight",    {4, conv_dim}, 0u, to_bytes(l0_cw)},
        {"blk.0.ssm_conv1d.bias",      {conv_dim}, 0u, to_bytes(l0_cb)},
        {"blk.0.ssm_a",                {n_head_ssm}, 0u, to_bytes(l0_a)},
        {"blk.0.ssm_d",                {n_head_ssm}, 0u, to_bytes(l0_d)},
        {"blk.0.ssm_dt.bias",          {n_head_ssm}, 0u, to_bytes(l0_dtb)},
        {"blk.0.ssm_norm.weight",      {d_inner}, 0u, to_bytes(l0_snorm)},
        {"blk.1.attn_norm.weight",     {D}, 0u, to_bytes(l1_norm)},
        {"blk.1.ffn_gate_inp.weight",  {D, n_exp}, 0u, to_bytes(l1_gate)},
        {"blk.1.exp_probs_b.bias",     {n_exp}, 0u, to_bytes(l1_bias)},
        {"blk.1.ffn_up_exps.weight",   {D, moe_ffn, n_exp}, 6u /*Q5_0*/, l1_up_q5},
        {"blk.1.ffn_down_exps.weight", {moe_ffn, D, n_exp}, 8u /*Q8_0*/, l1_dn_q8},
        {"blk.1.ffn_up_shexp.weight",  {D, sh_ffn}, 0u, to_bytes(l1_shu)},
        {"blk.1.ffn_down_shexp.weight",{sh_ffn, D}, 0u, to_bytes(l1_shd)},
        {"blk.2.attn_norm.weight",     {D}, 0u, to_bytes(l2_norm)},
        {"blk.2.attn_q.weight",        {D, n_heads * head_dim}, 0u, to_bytes(l2_q)},
        {"blk.2.attn_k.weight",        {D, n_kv_heads * head_dim}, 0u, to_bytes(l2_k)},
        {"blk.2.attn_v.weight",        {D, n_kv_heads * head_dim}, 0u, to_bytes(l2_v)},
        {"blk.2.attn_output.weight",   {n_heads * head_dim, D}, 0u, to_bytes(l2_o)},
    };

    std::vector<uint8_t> buf;
    buf.insert(buf.end(), {'G', 'G', 'U', 'F'});
    append_u32(buf, 3u);
    append_u64(buf, tensors.size());
    append_u64(buf, 21u);

    auto kv_str = [&](const std::string& k, const std::string& v) {
        append_str(buf, k); append_u32(buf, 8u); append_str(buf, v);
    };
    auto kv_u32 = [&](const std::string& k, uint32_t v) {
        append_str(buf, k); append_u32(buf, 4u); append_u32(buf, v);
    };
    auto kv_f32 = [&](const std::string& k, float v) {
        append_str(buf, k); append_u32(buf, 6u); append_f32(buf, v);
    };
    auto kv_u32_arr = [&](const std::string& k, const std::vector<uint32_t>& arr) {
        append_str(buf, k); append_u32(buf, 9u); append_u32(buf, 4u); append_u64(buf, arr.size());
        for (uint32_t v : arr) append_u32(buf, v);
    };
    auto kv_str_arr = [&](const std::string& k, const std::vector<std::string>& arr) {
        append_str(buf, k); append_u32(buf, 9u); append_u32(buf, 8u); append_u64(buf, arr.size());
        for (const auto& s : arr) append_str(buf, s);
    };

    kv_str("general.architecture", "nemotron_h_moe");
    kv_str("general.name", "Synthetic-NemotronH-Vulkan");
    kv_u32("nemotron_h_moe.block_count", 3u);
    kv_u32("nemotron_h_moe.embedding_length", D);
    kv_u32("nemotron_h_moe.attention.head_count", n_heads);
    kv_u32("nemotron_h_moe.attention.key_length", head_dim);
    kv_u32_arr("nemotron_h_moe.attention.head_count_kv", {0u, 0u, n_kv_heads});
    kv_u32_arr("nemotron_h_moe.feed_forward_length", {0u, moe_ffn, 0u});
    kv_f32("nemotron_h_moe.attention.layer_norm_rms_epsilon", eps);
    kv_u32("nemotron_h_moe.ssm.conv_kernel", 4u);
    kv_u32("nemotron_h_moe.ssm.state_size", d_state);
    kv_u32("nemotron_h_moe.ssm.group_count", n_group);
    kv_u32("nemotron_h_moe.ssm.inner_size", d_inner);
    kv_u32("nemotron_h_moe.ssm.time_step_rank", n_head_ssm);
    kv_u32("nemotron_h_moe.expert_count", n_exp);
    kv_u32("nemotron_h_moe.expert_used_count", top_k);
    kv_u32("nemotron_h_moe.expert_feed_forward_length", moe_ffn);
    kv_u32("nemotron_h_moe.expert_shared_feed_forward_length", sh_ffn);
    kv_f32("nemotron_h_moe.expert_weights_scale", w_scale);
    std::vector<std::string> vocab;
    for (int i = 0; i < V; ++i) vocab.push_back("tok" + std::to_string(i));
    kv_str_arr("tokenizer.ggml.tokens", vocab);
    kv_str("tokenizer.ggml.model", "gpt2");

    uint64_t offset = 0;
    for (const auto& t : tensors) {
        append_str(buf, t.name);
        append_u32(buf, static_cast<uint32_t>(t.ne.size()));
        for (uint64_t d : t.ne) append_u64(buf, d);
        append_u32(buf, t.type);
        append_u64(buf, offset);
        offset += (t.data.size() + 31u) & ~uint64_t(31u);
    }
    while ((buf.size() % 32u) != 0u) buf.push_back(0u);
    for (const auto& t : tensors) {
        buf.insert(buf.end(), t.data.begin(), t.data.end());
        while ((buf.size() % 32u) != 0u) buf.push_back(0u);
    }

    const std::string tmp_path = (std::filesystem::temp_directory_path() / "test_nemotron_h_vulkan_synth.gguf").string();
    {
        FILE* f = std::fopen(tmp_path.c_str(), "wb");
        check(f != nullptr, "write synthetic nemotron_h Vulkan GGUF");
        if (f) {
            std::fwrite(buf.data(), 1, buf.size(), f);
            std::fclose(f);
        }
    }

    // Pure CPU FP32 reference forward for 6 tokens (5 prefill + 1 single decode)
    const int32_t seq[6] = {1, 4, 2, 7, 3, 5};
    auto rmsnorm_cpu = [](const float* x, const float* w, float* y, int dim, float e) {
        float ss = 0.0f;
        for (int i = 0; i < dim; ++i) ss += x[i] * x[i];
        float inv = 1.0f / std::sqrt(ss / dim + e);
        for (int i = 0; i < dim; ++i) y[i] = x[i] * inv * w[i];
    };
    auto matvec = [](const float* w, const float* x, float* y, int K, int N) {
        for (int n = 0; n < N; ++n) {
            double s = 0.0;
            for (int k = 0; k < K; ++k) s += static_cast<double>(w[n * K + k]) * x[k];
            y[n] = static_cast<float>(s);
        }
    };
    std::vector<float> conv_st(3 * conv_dim, 0.0f);
    std::vector<float> ssm_st(d_inner * d_state, 0.0f);
    std::vector<float> k_hist(6 * n_kv_heads * head_dim, 0.0f);
    std::vector<float> v_hist(6 * n_kv_heads * head_dim, 0.0f);
    std::vector<float> ref_logits_p5(V, 0.0f), ref_logits_d6(V, 0.0f);

    for (int step = 0; step < 6; ++step) {
        std::vector<float> x(tok_embd.begin() + seq[step] * D, tok_embd.begin() + (seq[step] + 1) * D);
        std::vector<float> nrm(D);

        rmsnorm_cpu(x.data(), l0_norm.data(), nrm.data(), D, eps);
        std::vector<float> zx(in_proj_dim), cout(conv_dim), my(d_inner), proj(D);
        matvec(l0_in.data(), nrm.data(), zx.data(), D, in_proj_dim);
        for (int c = 0; c < conv_dim; ++c) {
            float cur = zx[d_inner + c];
            float acc = conv_st[0 * conv_dim + c] * l0_cw[c * 4 + 0]
                      + conv_st[1 * conv_dim + c] * l0_cw[c * 4 + 1]
                      + conv_st[2 * conv_dim + c] * l0_cw[c * 4 + 2]
                      + cur * l0_cw[c * 4 + 3] + l0_cb[c];
            cout[c] = acc / (1.0f + std::exp(-acc));
            conv_st[0 * conv_dim + c] = conv_st[1 * conv_dim + c];
            conv_st[1 * conv_dim + c] = conv_st[2 * conv_dim + c];
            conv_st[2 * conv_dim + c] = cur;
        }
        const int dt_off = 2 * d_inner + 2 * n_group * d_state;
        const int hd_ssm = d_inner / n_head_ssm;
        for (int ii = 0; ii < d_inner; ++ii) {
            int h = ii / hd_ssm;
            int g = h / (n_head_ssm / n_group);
            float dt_in = zx[dt_off + h] + l0_dtb[h];
            float dt = (dt_in > 20.0f) ? dt_in : std::log(1.0f + std::exp(dt_in));
            float dA = std::exp(dt * l0_a[h]);
            float xv = cout[ii];
            float yv = xv * l0_d[h];
            for (int ds = 0; ds < d_state; ++ds) {
                float Bv = cout[d_inner + g * d_state + ds];
                float Cv = cout[d_inner + n_group * d_state + g * d_state + ds];
                float& st = ssm_st[ii * d_state + ds];
                st = dA * st + xv * dt * Bv;
                yv += st * Cv;
            }
            float zv = zx[ii];
            my[ii] = yv * (zv / (1.0f + std::exp(-zv)));
        }
        const int gsz = d_inner / n_group;
        for (int g = 0; g < n_group; ++g) {
            rmsnorm_cpu(my.data() + g * gsz, l0_snorm.data() + g * gsz, my.data() + g * gsz, gsz, eps);
        }
        matvec(l0_out.data(), my.data(), proj.data(), d_inner, D);
        for (int i = 0; i < D; ++i) x[i] += proj[i];

        rmsnorm_cpu(x.data(), l1_norm.data(), nrm.data(), D, eps);
        std::vector<float> rlog(n_exp), rwts(top_k), moe_o(D, 0.0f), sh_a(sh_ffn), sh_o(D);
        std::vector<uint32_t> rids(top_k);
        matvec(l1_gate.data(), nrm.data(), rlog.data(), D, n_exp);
        strix::nemotron_h_router_topk_cpu(rlog.data(), l1_bias.data(), n_exp, top_k, true, w_scale, rids.data(), rwts.data());
        for (int k = 0; k < top_k; ++k) {
            int e = static_cast<int>(rids[k]);
            std::vector<float> act(moe_ffn), dn(D);
            matvec(l1_up_dq.data() + e * moe_ffn * D, nrm.data(), act.data(), D, moe_ffn);
            for (float& a : act) { float v = std::max(a, 0.0f); a = v * v; }
            matvec(l1_dn_dq.data() + e * D * moe_ffn, act.data(), dn.data(), moe_ffn, D);
            for (int i = 0; i < D; ++i) moe_o[i] += rwts[k] * dn[i];
        }
        matvec(l1_shu.data(), nrm.data(), sh_a.data(), D, sh_ffn);
        for (float& a : sh_a) { float v = std::max(a, 0.0f); a = v * v; }
        matvec(l1_shd.data(), sh_a.data(), sh_o.data(), sh_ffn, D);
        for (int i = 0; i < D; ++i) x[i] += moe_o[i] + sh_o[i];

        rmsnorm_cpu(x.data(), l2_norm.data(), nrm.data(), D, eps);
        std::vector<float> q(n_heads * head_dim), k(n_kv_heads * head_dim), v(n_kv_heads * head_dim), ao(n_heads * head_dim, 0.0f);
        matvec(l2_q.data(), nrm.data(), q.data(), D, n_heads * head_dim);
        matvec(l2_k.data(), nrm.data(), k.data(), D, n_kv_heads * head_dim);
        matvec(l2_v.data(), nrm.data(), v.data(), D, n_kv_heads * head_dim);
        std::memcpy(k_hist.data() + step * n_kv_heads * head_dim, k.data(), k.size() * 4u);
        std::memcpy(v_hist.data() + step * n_kv_heads * head_dim, v.data(), v.size() * 4u);
        const float sc = 1.0f / std::sqrt(static_cast<float>(head_dim));
        for (int h = 0; h < n_heads; ++h) {
            int kvh = h / (n_heads / n_kv_heads);
            std::vector<float> scores(step + 1);
            float mx = -1e30f;
            for (int t = 0; t <= step; ++t) {
                float dp = 0.0f;
                for (int d = 0; d < head_dim; ++d) {
                    dp += q[h * head_dim + d] * k_hist[(t * n_kv_heads + kvh) * head_dim + d];
                }
                scores[t] = dp * sc;
                mx = std::max(mx, scores[t]);
            }
            float sum = 0.0f;
            for (int t = 0; t <= step; ++t) { scores[t] = std::exp(scores[t] - mx); sum += scores[t]; }
            for (int t = 0; t <= step; ++t) {
                float w = scores[t] / sum;
                for (int d = 0; d < head_dim; ++d) {
                    ao[h * head_dim + d] += w * v_hist[(t * n_kv_heads + kvh) * head_dim + d];
                }
            }
        }
        matvec(l2_o.data(), ao.data(), proj.data(), n_heads * head_dim, D);
        for (int i = 0; i < D; ++i) x[i] += proj[i];

        rmsnorm_cpu(x.data(), out_norm.data(), nrm.data(), D, eps);
        if (step == 4) matvec(out_w.data(), nrm.data(), ref_logits_p5.data(), D, V);
        if (step == 5) matvec(out_w.data(), nrm.data(), ref_logits_d6.data(), D, V);
    }

    for (bool kv_i8 : {false, true}) {
        strix::NemotronHRunner runner;
        strix::NemotronHLoadOptions opts{};
        opts.max_seq_len = 64;
        opts.max_batch   = 8;
        opts.use_int8_kv = kv_i8;
        std::string err;
        check(runner.init(opts, tmp_path, &err), ("NemotronHRunner Vulkan init (" + std::string(kv_i8 ? "INT8" : "FP16") + ")").c_str());
        if (!err.empty()) std::fprintf(stderr, "  err: %s\n", err.c_str());

        std::vector<float> got_p5(V, 0.0f), got_d6(V, 0.0f);
        check(runner.prefill(seq, 5, 0, got_p5.data(), true), "NemotronHRunner Vulkan prefill(5)");
        const int32_t tok = runner.forward_single(seq[5], 5, got_d6.data());
        check(tok >= 0 && tok < V, "NemotronHRunner Vulkan forward_single valid token");

        auto check_vec = [&](const char* tag, const std::vector<float>& got, const std::vector<float>& ref) {
            float max_abs = 0.0f;
            double dot = 0.0, na = 0.0, nb = 0.0;
            for (int i = 0; i < V; ++i) {
                max_abs = std::max(max_abs, std::fabs(got[i] - ref[i]));
                dot += static_cast<double>(got[i]) * ref[i];
                na  += static_cast<double>(got[i]) * got[i];
                nb  += static_cast<double>(ref[i]) * ref[i];
            }
            const double cos = (na > 0 && nb > 0) ? (dot / (std::sqrt(na) * std::sqrt(nb))) : 0.0;
            std::printf("[PARITY] NemotronH Vulkan (%s, %s): maxAbsErr=%.3e | cosSim=%.6f\n",
                        kv_i8 ? "INT8-KV" : "FP16-KV", tag, max_abs, cos);
            check(max_abs <= 2e-2f && cos >= 0.9999, "NemotronH Vulkan vs CPU reference parity");
        };
        check_vec("prefill5", got_p5, ref_logits_p5);
        check_vec("decode6",  got_d6, ref_logits_d6);

        int32_t ref_best = 0;
        for (int i = 1; i < V; ++i) if (ref_logits_d6[i] > ref_logits_d6[ref_best]) ref_best = i;
        check(tok == ref_best, "NemotronH Vulkan argmax matches CPU reference");
        runner.destroy();
    }

    // ------------------------------------------------------------------------
    // Vulkan Mamba-2 Chunk-Parallel State-Rollback Verification & Lossless Speculative Decode
    // ------------------------------------------------------------------------
    {
        strix::NemotronHRunner ref_runner, test_runner;
        strix::NemotronHLoadOptions opts{};
        opts.max_seq_len = 160;
        opts.max_batch   = 16;
        opts.use_int8_kv = false;
        std::string err;
        check(ref_runner.init(opts, tmp_path, &err), "Vulkan Mamba2 rollback ref_runner init");
        check(test_runner.init(opts, tmp_path, &err), "Vulkan Mamba2 rollback test_runner init");
        check(test_runner.supports_mamba_rollback(), "NemotronHRunner Vulkan supports_mamba_rollback()");

        auto compare_logits = [&](const char* tag, const float* got, const float* ref, int32_t n, float tol) {
            float max_abs = 0.0f;
            double dot = 0.0, na = 0.0, nb = 0.0;
            for (int32_t i = 0; i < n; ++i) {
                max_abs = std::max(max_abs, std::fabs(got[i] - ref[i]));
                dot += static_cast<double>(got[i]) * ref[i];
                na  += static_cast<double>(got[i]) * got[i];
                nb  += static_cast<double>(ref[i]) * ref[i];
            }
            const double cos = (na > 0 && nb > 0) ? (dot / (std::sqrt(na) * std::sqrt(nb))) : 0.0;
            std::printf("[PARITY] NemotronH Vulkan Mamba2-Rollback (%s): maxAbsErr=%.3e | cosSim=%.6f\n",
                        tag, max_abs, cos);
            check(max_abs <= tol && cos >= 0.99999, tag);
        };

        const int32_t prefix[4]  = {1, 4, 2, 7};
        const int32_t truth[9]   = {3, 5, 8, 2, 6, 9, 1, 11, 4};
        const int32_t bogus[5]   = {15, 14, 13, 12, 11};
        const int32_t partial[5] = {3, 5, 15, 14, 13};

        check(ref_runner.prefill(prefix, 4, 0, nullptr, false), "Vulkan ref prefill(4)");
        std::vector<std::vector<float>> seq_logits(9, std::vector<float>(V, 0.0f));
        std::vector<int32_t> seq_argmax(9, -1);
        for (int i = 0; i < 9; ++i) {
            seq_argmax[i] = ref_runner.forward_single(truth[i], 4 + i, seq_logits[i].data());
            check(seq_argmax[i] >= 0 && seq_argmax[i] < V, "Vulkan ref forward_single valid");
        }

        // Case 1: Pure Rollback (n_accept == 0)
        check(test_runner.prefill(prefix, 4, 0, nullptr, false), "Vulkan test prefill(4)");
        std::vector<int32_t> v_arg(5, -1);
        std::vector<float>   v_log(5 * V, 0.0f);
        check(test_runner.forward_verify_chain(bogus, 5, 4, v_arg.data(), v_log.data()),
              "Vulkan forward_verify_chain(bogus, 5)");
        test_runner.rollback_verify();
        check(test_runner.current_pos() == 4, "Vulkan rollback_verify restores cur_pos == 4");

        check(test_runner.forward_verify_chain(truth, 5, 4, v_arg.data(), v_log.data()),
              "Vulkan forward_verify_chain(truth, 5) after pure rollback");
        for (int i = 0; i < 5; ++i) {
            check(v_arg[i] == seq_argmax[i], "Vulkan verify_chain argmax matches sequential after rollback");
            compare_logits(("verify_step_" + std::to_string(i)).c_str(),
                           v_log.data() + static_cast<size_t>(i) * V, seq_logits[i].data(), V, 1e-4f);
        }
        test_runner.rollback_verify();

        // Case 2: Partial Commit (n_accept == 2 out of K == 5), then 7 subsequent single steps
        check(test_runner.forward_verify_chain(partial, 5, 4, v_arg.data(), v_log.data()),
              "Vulkan forward_verify_chain(partial, 5)");
        check(v_arg[0] == seq_argmax[0] && v_arg[1] == seq_argmax[1], "Vulkan partial prefix argmax[0..1] exact");
        check(test_runner.commit_verify_prefix(2), "Vulkan commit_verify_prefix(2)");
        check(test_runner.current_pos() == 6, "Vulkan commit_verify_prefix(2) advances cur_pos to 6");
        for (int i = 2; i < 9; ++i) {
            std::vector<float> got(V, 0.0f);
            const int32_t a = test_runner.forward_single(truth[i], 4 + i, got.data());
            check(a == seq_argmax[i], "Vulkan post-partial-commit decode argmax matches sequential");
            compare_logits(("post_partial_step_" + std::to_string(i)).c_str(),
                           got.data(), seq_logits[i].data(), V, 1e-4f);
        }

        // Case 3: Full Commit (n_accept == K == 5), then 4 subsequent single steps
        test_runner.reset();
        check(test_runner.prefill(prefix, 4, 0, nullptr, false), "Vulkan test reset + prefill(4)");
        check(test_runner.forward_verify_chain(truth, 5, 4, v_arg.data(), nullptr),
              "Vulkan forward_verify_chain(truth, 5) for full commit");
        check(test_runner.commit_verify_prefix(5), "Vulkan commit_verify_prefix(5)");
        check(test_runner.current_pos() == 9, "Vulkan commit_verify_prefix(5) advances cur_pos to 9");
        for (int i = 5; i < 9; ++i) {
            std::vector<float> got(V, 0.0f);
            const int32_t a = test_runner.forward_single(truth[i], 4 + i, got.data());
            check(a == seq_argmax[i], "Vulkan post-full-commit decode argmax matches sequential");
            compare_logits(("post_full_step_" + std::to_string(i)).c_str(),
                           got.data(), seq_logits[i].data(), V, 1e-4f);
        }

        // Case 4: End-to-End Lossless Speculative generate() vs Non-Speculative greedy generate()
        std::vector<int32_t> spec_prompt;
        for (int32_t x = 0; x < V; ++x) {
            spec_prompt.push_back(2);
            spec_prompt.push_back(7);
            spec_prompt.push_back(x);
            spec_prompt.push_back((x + 1) % V);
            spec_prompt.push_back((x + 2) % V);
        }
        spec_prompt.push_back(2);
        spec_prompt.push_back(7);

        strix_gen_params_t gp{};
        gp.max_tokens  = 16;
        gp.temperature = 0.0f;
        gp.seed        = 42;

        std::vector<int32_t> toks_base, toks_spec;
        auto cb_collect = [](int32_t tok, const char* /*piece*/, void* ud) -> int32_t {
            static_cast<std::vector<int32_t>*>(ud)->push_back(tok);
            return 0;
        };

        ref_runner.set_speculative_enabled(false);
        const int32_t n_base = ref_runner.generate(spec_prompt.data(), static_cast<int32_t>(spec_prompt.size()),
                                                   gp, cb_collect, &toks_base, nullptr);
        test_runner.set_speculative_enabled(true);
        const int32_t n_spec = test_runner.generate(spec_prompt.data(), static_cast<int32_t>(spec_prompt.size()),
                                                    gp, cb_collect, &toks_spec, nullptr);

        const auto st = test_runner.last_speculative_stats();
        std::printf("[SPEC] NemotronH Vulkan lossless generate(): base=%d spec=%d | verify_batches=%d drafted=%d accepted=%d rollbacks=%d\n",
                    n_base, n_spec, st.verify_batches, st.drafted_tokens, st.accepted_tokens, st.rollbacks);
        check(n_base == 16 && n_spec == 16, "Vulkan both baseline and speculative generate 16 tokens");
        check(st.verify_batches >= 1 && st.drafted_tokens >= 2, "Vulkan PromptLookupDrafter exercised Mamba-2 rollback verify");
        check(toks_base == toks_spec, "Vulkan lossless speculative generate() matches non-speculative greedy token-for-token");

        ref_runner.destroy();
        test_runner.destroy();
    }
    std::remove(tmp_path.c_str());
}
#endif

} // namespace

int main() {
    test_q5_0_dequant_exact();
    test_nemotron_h_router_topk_sigmoid_bias();
    test_nemotron_h_config_from_archive();
#if STRIX_HAS_METAL && defined(__APPLE__)
    test_nemotron_h_metal_end_to_end_parity();
#endif
#if STRIX_HAS_VULKAN
    test_nemotron_h_vulkan_end_to_end_and_mamba2_rollback();
#endif

    if (g_failures > 0) {
        std::fprintf(stderr, "test_nemotron_h_runner FAILED (%d failures)\n", g_failures);
        return 1;
    }
    std::printf("test_nemotron_h_runner PASSED\n");
    return 0;
}
