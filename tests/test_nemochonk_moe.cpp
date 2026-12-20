#include "strix/nemochonk_moe.h"
#include "strix/htq2_format.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <vector>

namespace fs = std::filesystem;

static float ref_clamped_relu_sqr(float u, float limit = 16.0f) {
    if (u <= 0.0f) return 0.0f;
    const float c = limit * std::tanh(u / limit);
    return c * c;
}

int main() {
    using namespace strix::nemochonk;

    const fs::path tmp_dir = fs::temp_directory_path() / "strix_nemochonk_moe_test";
    std::error_code ec;
    fs::remove_all(tmp_dir, ec);
    fs::create_directories(tmp_dir, ec);

    const uint32_t D = kMistral5LatentDim;
    const uint32_t H = kMistral5ExpertInterDim;
    const uint32_t E = kMistral5NumExperts;

    std::mt19937 rng(12345u);
    std::normal_distribution<float> nd(0.0f, 0.04f);
    std::normal_distribution<float> xnd(0.0f, 1.0f);

    std::vector<float> inv_s(D);
    for (uint32_t c = 0; c < D; ++c) {
        inv_s[c] = 0.85f + 0.30f * static_cast<float>(c % 7u) / 6.0f;
    }

    // Build synthetic expert weights for expert 42 (others zero), encode into STRIXM5 HTQ3(up)+HTQ2(down).
    const uint32_t target_exp = 42u;
    std::vector<float> w_up(static_cast<size_t>(H) * D);
    std::vector<float> w_dn(static_cast<size_t>(D) * H);
    for (float& v : w_up) v = nd(rng);
    for (float& v : w_dn) v = nd(rng);

    const size_t up_q3_bytes = strix::htq3_soa_q3_bytes(H, D);
    const size_t up_sc_bytes = strix::htq3_soa_scale_bytes(H, D);
    const size_t dn_q2_bytes = strix::htq2_soa_q2_bytes(D, H);
    const size_t dn_sc_bytes = strix::htq2_soa_scale_bytes(D, H);
    if (up_q3_bytes + up_sc_bytes + dn_q2_bytes + dn_sc_bytes != kMistral5ExpertStrideBytes) {
        std::fprintf(stderr, "Expert stride mismatch!\n");
        return 1;
    }

    std::vector<uint8_t> exp_buf(kMistral5ExpertStrideBytes, 0u);
    uint8_t* up_q3 = exp_buf.data();
    auto* up_sc = reinterpret_cast<uint16_t*>(exp_buf.data() + up_q3_bytes);
    uint8_t* dn_q2 = exp_buf.data() + up_q3_bytes + up_sc_bytes;
    auto* dn_sc = reinterpret_cast<uint16_t*>(exp_buf.data() + up_q3_bytes + up_sc_bytes + dn_q2_bytes);

    std::vector<float> row_tmp(H);
    for (uint32_t r = 0; r < H; ++r) {
        for (uint32_t c = 0; c < D; ++c) {
            row_tmp[c] = w_up[static_cast<size_t>(r) * D + c] / inv_s[c];
        }
        const size_t nb = D / 64u;
        for (size_t b = 0; b < nb; ++b) {
            strix::encode_htq3_block64(row_tmp.data() + b * 64u, up_sc[r * nb + b],
                                       up_q3 + (r * nb + b) * 24u);
        }
    }
    for (uint32_t r = 0; r < D; ++r) {
        strix::encode_htq2_soa_row(w_dn.data() + static_cast<size_t>(r) * H, H,
                                   dn_q2 + static_cast<size_t>(r) * (H / 4u),
                                   dn_sc + static_cast<size_t>(r) * (H / 64u));
    }

    const fs::path fpath = tmp_dir / "layer_05_fh275.strixm5";
    {
        std::ofstream ofs(fpath, std::ios::binary | std::ios::trunc);
        std::vector<uint8_t> hdr_blk(kMistral5HeaderBytes, 0u);
        StrixMistral5LayerHeader hdr{};
        std::memcpy(hdr.magic, "STRIXM5\0", 8);
        hdr.version = 1u;
        hdr.layer_id = 5u;
        hdr.latent_dim = D;
        hdr.expert_inter_dim = H;
        hdr.n_experts = E;
        hdr.top_k = kMistral5TopK;
        hdr.up_bits = 3u;
        hdr.down_bits = 2u;
        hdr.expert_stride_bytes = kMistral5ExpertStrideBytes;
        hdr.routed_scale = kMistral5RoutedScale;
        hdr.relu_clamp = kMistral5ReluClamp;
        hdr.data_offset = kMistral5HeaderBytes;
        hdr.flags = kMistral5FlagHasUpInvS;
        std::memcpy(hdr_blk.data(), &hdr, sizeof(hdr));
        std::memcpy(hdr_blk.data() + sizeof(hdr), inv_s.data(), D * sizeof(float));
        ofs.write(reinterpret_cast<const char*>(hdr_blk.data()), hdr_blk.size());

        std::vector<uint8_t> zeros(kMistral5ExpertStrideBytes, 0u);
        for (uint32_t e = 0; e < E; ++e) {
            const auto& src = (e == target_exp) ? exp_buf : zeros;
            ofs.write(reinterpret_cast<const char*>(src.data()), src.size());
        }
    }

    char err[256] = {};
    const int n_loaded = strix_m5_open_dir(tmp_dir.string().c_str(), err, sizeof(err));
    if (n_loaded != 1 || strix_m5_has_layer(5) != 1) {
        std::fprintf(stderr, "strix_m5_open_dir failed (%d): %s\n", n_loaded, err);
        return 2;
    }

    // Check 1 token where expert 42 gets highest score and other top-9 experts have zero weights
    std::vector<float> x_in(D);
    for (float& v : x_in) v = xnd(rng);
    std::vector<float> logits(E, -20.0f);
    std::vector<float> exp_bias(E, 0.0f);
    logits[target_exp] = 4.0f;
    exp_bias[target_exp] = 2.0f;
    for (uint32_t j = 0; j < 9u; ++j) {
        logits[j] = 1.0f;
    }

    const float p42 = 1.0f / (1.0f + std::exp(-4.0f));
    const float p_other = 1.0f / (1.0f + std::exp(-1.0f));
    const float alpha42 = (p42 / (p42 + 9.0f * p_other)) * kMistral5RoutedScale;

    std::vector<float> ref_act(H);
    for (uint32_t r = 0; r < H; ++r) {
        double acc = 0.0;
        for (uint32_t c = 0; c < D; ++c) {
            acc += static_cast<double>(w_up[static_cast<size_t>(r) * D + c]) * x_in[c];
        }
        ref_act[r] = ref_clamped_relu_sqr(static_cast<float>(acc));
    }
    std::vector<float> ref_out(D);
    for (uint32_t r = 0; r < D; ++r) {
        double acc = 0.0;
        for (uint32_t c = 0; c < H; ++c) {
            acc += static_cast<double>(w_dn[static_cast<size_t>(r) * H + c]) * ref_act[c];
        }
        ref_out[r] = alpha42 * static_cast<float>(acc);
    }

    std::vector<float> strix_out(D, 0.0f);
    strix_m5_forward_moe_task(5, x_in.data(), logits.data(), exp_bias.data(), 1, strix_out.data(), 0, 1);

    double dot = 0.0, n_ref = 0.0, n_strix = 0.0;
    for (uint32_t r = 0; r < D; ++r) {
        dot += static_cast<double>(ref_out[r]) * strix_out[r];
        n_ref += static_cast<double>(ref_out[r]) * ref_out[r];
        n_strix += static_cast<double>(strix_out[r]) * strix_out[r];
    }
    const double cos_sim = dot / (std::sqrt(n_ref) * std::sqrt(n_strix));
    std::printf("[test_nemochonk_moe] Open-loop FH275 synthetic expert cosine = %.6f\n", cos_sim);
    if (cos_sim < 0.920) {
        std::fprintf(stderr, "Open-loop synthetic cosine unexpectedly low: %.6f\n", cos_sim);
        return 3;
    }

    // Verify exact dequantize + dot parity of AVX2 HTQ3 + HTQ2 kernels against scalar WHT64 reference
    std::vector<float> dq_up(static_cast<size_t>(H) * D);
    const size_t up_nb = D / 64u;
    for (uint32_t r = 0; r < H; ++r) {
        for (size_t b = 0; b < up_nb; ++b) {
            const float sc = strix::fp16_to_f32(up_sc[r * up_nb + b]);
            const uint8_t* q3 = up_q3 + (r * up_nb + b) * 24u;
            float blk[64];
            for (int g = 0; g < 8; ++g) {
                const uint32_t pk = static_cast<uint32_t>(q3[g * 3 + 0])
                                  | (static_cast<uint32_t>(q3[g * 3 + 1]) << 8)
                                  | (static_cast<uint32_t>(q3[g * 3 + 2]) << 16);
                for (int i = 0; i < 8; ++i) {
                    blk[g * 8 + i] = sc * strix::kHtq3Codebook[(pk >> (i * 3)) & 0x7u];
                }
            }
            strix::wht64_inplace(blk);
            for (int i = 0; i < 64; ++i) {
                dq_up[static_cast<size_t>(r) * D + b * 64u + i] = blk[i] * inv_s[b * 64u + i];
            }
        }
    }
    std::vector<float> dq_dn(static_cast<size_t>(D) * H);
    const size_t dn_nb = H / 64u;
    for (uint32_t r = 0; r < D; ++r) {
        for (size_t b = 0; b < dn_nb; ++b) {
            const float sc = strix::fp16_to_f32(dn_sc[r * dn_nb + b]);
            const uint8_t* q2 = dn_q2 + (r * dn_nb + b) * 16u;
            float blk[64];
            for (int i = 0; i < 64; ++i) {
                const uint8_t c = (q2[i >> 2] >> ((i & 3) * 2)) & 0x3u;
                blk[i] = sc * strix::kHtq2Codebook[c];
            }
            strix::wht64_inplace(blk);
            std::memcpy(dq_dn.data() + static_cast<size_t>(r) * H + b * 64u, blk, 64 * sizeof(float));
        }
    }
    std::vector<float> dq_act(H), dq_out(D);
    for (uint32_t r = 0; r < H; ++r) {
        double acc = 0.0;
        for (uint32_t c = 0; c < D; ++c) acc += static_cast<double>(dq_up[static_cast<size_t>(r) * D + c]) * x_in[c];
        dq_act[r] = ref_clamped_relu_sqr(static_cast<float>(acc));
    }
    for (uint32_t r = 0; r < D; ++r) {
        double acc = 0.0;
        for (uint32_t c = 0; c < H; ++c) acc += static_cast<double>(dq_dn[static_cast<size_t>(r) * H + c]) * dq_act[c];
        dq_out[r] = alpha42 * static_cast<float>(acc);
    }
    double kernel_max_diff = 0.0;
    for (uint32_t r = 0; r < D; ++r) {
        kernel_max_diff = std::max(kernel_max_diff, std::fabs(static_cast<double>(dq_out[r] - strix_out[r])));
    }
    std::printf("[test_nemochonk_moe] AVX2 HTQ3+HTQ2 vs scalar dequantize max_diff = %.6e\n", kernel_max_diff);
    if (kernel_max_diff > 1e-4) {
        std::fprintf(stderr, "AVX2 kernel parity failed: %.6e\n", kernel_max_diff);
        return 5;
    }

    // Verify multi-token prefill parity (nth=4 vs nth=1)
    std::vector<float> x4(4 * D), l4(4 * E), o_seq(4 * D), o_par(4 * D);
    for (int t = 0; t < 4; ++t) {
        std::memcpy(x4.data() + t * D, x_in.data(), D * sizeof(float));
        std::memcpy(l4.data() + t * E, logits.data(), E * sizeof(float));
    }
    strix_m5_forward_moe_task(5, x4.data(), l4.data(), exp_bias.data(), 4, o_seq.data(), 0, 1);
    for (int ith = 0; ith < 4; ++ith) {
        strix_m5_forward_moe_task(5, x4.data(), l4.data(), exp_bias.data(), 4, o_par.data(), ith, 4);
    }
    double max_diff = 0.0;
    for (size_t i = 0; i < o_seq.size(); ++i) {
        max_diff = std::max(max_diff, std::fabs(static_cast<double>(o_seq[i] - o_par[i])));
    }
    std::printf("[test_nemochonk_moe] Prefill ith/nth max_diff = %.6e\n", max_diff);
    if (max_diff > 1e-5) {
        std::fprintf(stderr, "Prefill thread mismatch!\n");
        return 4;
    }

    strix_m5_close_all();
    fs::remove_all(tmp_dir, ec);
    std::printf("PASS test_nemochonk_moe\n");
    return 0;
}
