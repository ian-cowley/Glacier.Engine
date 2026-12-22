#include "strix/avx512_kernels.h"
#include "strix/gguf.h"
#include "strix/htq2_format.h"
#include "strix/nemochonk_moe.h"
#include "strix/nemochonk_runner.h"
#include "strix/qwen4_model.h"
#include "strix/tokenizer.h"
#include "strix/vk_runtime.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <string>
#include <vector>

#ifndef STRIX_DEFAULT_SHADER_DIR
#define STRIX_DEFAULT_SHADER_DIR "shaders"
#endif

namespace fs = std::filesystem;

namespace {

#pragma pack(push, 1)
struct PcMoe {
    uint64_t a, b, c, d, e, f, g, h;
    uint32_t mode, batch, flags;
    float    routed_scale, relu_clamp;
    uint32_t pad;
};
struct PcGdp {
    uint64_t qkvgba, conv_w, conv_st, conv_out, ba, state, y, aux_a, aux_b;
    uint32_t mode, batch, flags;
    float    eps;
};
struct PcMqa {
    uint64_t qkv_idxk_addr, k_cache_addr, v_cache_addr, idx_k_cache_addr, out_addr, aux_addr, ctrl_addr;
    uint32_t mode, start_pos, batch, stride_or_topk, flags;
    float    eps;
};
struct PcOps {
    uint64_t a_addr, b_addr, c_addr, d_addr, e_addr, f_addr, g_addr;
    uint32_t mode, p0, p1;
    float    eps;
    uint32_t _pad;
};
#pragma pack(pop)

// Minimal GGUF v3 writer for testing Qwen4Tokenizer with tekken-num3 & Nemochonk template
void write_u32(std::vector<uint8_t>& buf, uint32_t v) {
    const uint8_t* p = reinterpret_cast<const uint8_t*>(&v);
    buf.insert(buf.end(), p, p + 4);
}
void write_i32(std::vector<uint8_t>& buf, int32_t v) {
    const uint8_t* p = reinterpret_cast<const uint8_t*>(&v);
    buf.insert(buf.end(), p, p + 4);
}
void write_u64(std::vector<uint8_t>& buf, uint64_t v) {
    const uint8_t* p = reinterpret_cast<const uint8_t*>(&v);
    buf.insert(buf.end(), p, p + 8);
}
void write_gguf_str(std::vector<uint8_t>& buf, const std::string& s) {
    write_u64(buf, static_cast<uint64_t>(s.size()));
    buf.insert(buf.end(), s.begin(), s.end());
}
void write_kv_str(std::vector<uint8_t>& buf, const std::string& k, const std::string& v) {
    write_gguf_str(buf, k);
    write_u32(buf, 8u); // GGUF_TYPE_STRING
    write_gguf_str(buf, v);
}
void write_kv_u32(std::vector<uint8_t>& buf, const std::string& k, uint32_t v) {
    write_gguf_str(buf, k);
    write_u32(buf, 4u); // GGUF_TYPE_UINT32
    write_u32(buf, v);
}
void write_kv_str_arr(std::vector<uint8_t>& buf, const std::string& k, const std::vector<std::string>& arr) {
    write_gguf_str(buf, k);
    write_u32(buf, 9u); // GGUF_TYPE_ARRAY
    write_u32(buf, 8u);
    write_u64(buf, static_cast<uint64_t>(arr.size()));
    for (const auto& s : arr) write_gguf_str(buf, s);
}
void write_kv_i32_arr(std::vector<uint8_t>& buf, const std::string& k, const std::vector<int32_t>& arr) {
    write_gguf_str(buf, k);
    write_u32(buf, 9u);
    write_u32(buf, 5u);
    write_u64(buf, static_cast<uint64_t>(arr.size()));
    for (int32_t v : arr) write_i32(buf, v);
}

bool test_tokenizer_tekken_num3() {
    std::vector<std::string> vocab;
    std::vector<int32_t> ttypes;
    // Byte fallback / single ASCII tokens first + special control tokens
    auto add_tok = [&](const std::string& s, int32_t tt) -> int32_t {
        int32_t id = static_cast<int32_t>(vocab.size());
        vocab.push_back(s);
        ttypes.push_back(tt);
        return id;
    };

    const int32_t unk_id = add_tok("<unk>", 2);
    const int32_t bos_id = add_tok("<s>", 3);
    const int32_t eos_id = add_tok("</s>", 3);
    const int32_t inst_id = add_tok("[INST]", 3);
    const int32_t inst_end = add_tok("[/INST]", 3);
    const int32_t sys_id = add_tok("[SYSTEM_PROMPT]", 3);
    const int32_t sys_end = add_tok("[/SYSTEM_PROMPT]", 3);
    const int32_t ms_id = add_tok("[MODEL_SETTINGS]", 3);
    const int32_t ms_end = add_tok("[/MODEL_SETTINGS]", 3);
    add_tok("<pad>", 3);
    add_tok("[AVAILABLE_TOOLS]", 3);
    const int32_t pad_id = add_tok("<pad11>", 3);
    (void)unk_id; (void)sys_id; (void)sys_end; (void)ms_id; (void)ms_end;

    // Put [THINK] / [/THINK] around 34/35
    while (vocab.size() < 34) add_tok("<sp_" + std::to_string(vocab.size()) + ">", 3);
    const int32_t think_id = add_tok("[THINK]", 3);
    const int32_t end_think_id = add_tok("[/THINK]", 3);

    // Add single-byte GPT-2 tokens for ASCII printable chars + space ('Ġ' = \xC4\xA0)
    for (int c = 33; c <= 126; ++c) {
        add_tok(std::string(1, static_cast<char>(c)), 1);
    }
    add_tok("\xC4\xA0", 1); // space in GPT-2 byte encoder
    // Merged digits & words so right-aligned 3-digit grouping is directly observable!
    const int32_t tok_123 = add_tok("123", 1);
    const int32_t tok_456 = add_tok("456", 1);
    const int32_t tok_234 = add_tok("234", 1);
    const int32_t tok_567 = add_tok("567", 1);
    const int32_t tok_026 = add_tok("026", 1);
    const int32_t tok_hi  = add_tok("hi", 1);
    (void)tok_123; (void)tok_456; (void)tok_hi;

    const fs::path gguf_path = fs::temp_directory_path() / "strix_test_tekken_num3.gguf";
    {
        std::vector<uint8_t> buf;
        buf.insert(buf.end(), {'G', 'G', 'U', 'F'});
        write_u32(buf, 3u); // version 3
        write_u64(buf, 0ULL); // 0 tensors
        write_u64(buf, 9ULL); // 9 kv entries
        write_kv_str(buf, "general.architecture", "nemochonk");
        write_kv_str(buf, "tokenizer.ggml.model", "gpt2");
        write_kv_str(buf, "tokenizer.ggml.pre", "tekken-num3");
        write_kv_u32(buf, "tokenizer.ggml.bos_token_id", static_cast<uint32_t>(bos_id));
        write_kv_u32(buf, "tokenizer.ggml.eos_token_id", static_cast<uint32_t>(eos_id));
        write_kv_u32(buf, "tokenizer.ggml.padding_token_id", static_cast<uint32_t>(pad_id));
        write_kv_str_arr(buf, "tokenizer.ggml.tokens", vocab);
        write_kv_i32_arr(buf, "tokenizer.ggml.token_type", ttypes);
        write_kv_str_arr(buf, "tokenizer.ggml.merges", {});

        std::ofstream ofs(gguf_path, std::ios::binary | std::ios::trunc);
        ofs.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
    }

    strix::GgufArchive arch;
    std::string err;
    if (!arch.open(gguf_path.string(), &err)) {
        std::fprintf(stderr, "GgufArchive::open failed: %s\n", err.c_str());
        return false;
    }
    strix::Qwen4Tokenizer tok;
    if (!tok.init(arch, &err)) {
        std::fprintf(stderr, "Qwen4Tokenizer::init failed: %s\n", err.c_str());
        return false;
    }
    arch.close();
    std::error_code ec;
    fs::remove(gguf_path, ec);

    if (!tok.is_nemochonk() || tok.bos_id() != bos_id || tok.eos_id() != eos_id ||
        tok.think_start_id() != think_id || tok.think_end_id() != end_think_id) {
        std::fprintf(stderr, "Nemochonk tokenizer IDs mismatch\n");
        return false;
    }

    // 1234567 -> right-aligned 3-digit groups: "1", "234", "567"
    const auto ids_num7 = tok.encode("1234567", true);
    if (ids_num7.size() != 3 || ids_num7[1] != tok_234 || ids_num7[2] != tok_567) {
        std::fprintf(stderr, "tekken-num3 split mismatch for 1234567 (got len=%zu)\n", ids_num7.size());
        return false;
    }

    // 2026 -> "2", "026"
    const auto ids_2026 = tok.encode("2026", true);
    if (ids_2026.size() != 2 || ids_2026[1] != tok_026) {
        std::fprintf(stderr, "tekken-num3 split mismatch for 2026\n");
        return false;
    }

    // Mistral 5 chat template
    const std::string prompt_nothink = tok.apply_chat_template({{"user", "hi"}}, true, false, "");
    const std::string prompt_think   = tok.apply_chat_template({{"user", "hi"}}, true, true, "");
    if (prompt_nothink.find("<s>[MODEL_SETTINGS]") != 0 ||
        prompt_nothink.find("[INST]hi[/INST][THINK][/THINK]") == std::string::npos ||
        prompt_think.find("[THINK][/THINK]") != std::string::npos) {
        std::fprintf(stderr, "Nemochonk chat template mismatch: %s\n", prompt_nothink.c_str());
        return false;
    }
    const auto chat_ids = tok.encode(prompt_nothink, true);
    if (chat_ids.empty() || chat_ids[0] != bos_id ||
        chat_ids.back() != end_think_id ||
        std::find(chat_ids.begin(), chat_ids.end(), inst_id) == chat_ids.end() ||
        std::find(chat_ids.begin(), chat_ids.end(), inst_end) == chat_ids.end()) {
        std::fprintf(stderr, "Special control tokens failed in encode()\n");
        return false;
    }

    std::printf("PASS: test_tokenizer_tekken_num3\n");
    return true;
}

bool test_nemochonk_moe_gpu_vs_cpu(strix::VkRuntime& rt, const std::string& shader_dir) {
    using namespace strix::nemochonk;
    const fs::path tmp_dir = fs::temp_directory_path() / "strix_nemochonk_runner_moe_test";
    std::error_code ec;
    fs::remove_all(tmp_dir, ec);
    fs::create_directories(tmp_dir, ec);

    const uint32_t D = kMistral5LatentDim;
    const uint32_t H = kMistral5ExpertInterDim;
    const uint32_t E = kMistral5NumExperts;
    const uint32_t K = kMistral5TopK;

    std::mt19937 rng(777u);
    std::normal_distribution<float> w_dist(0.0f, 0.04f);
    std::normal_distribution<float> x_dist(0.0f, 1.0f);

    std::vector<float> inv_s(D);
    for (uint32_t c = 0; c < D; ++c) {
        inv_s[c] = 0.8f + 0.4f * static_cast<float>(c % 5u) / 4.0f;
    }

    const size_t up_q3_bytes = strix::htq3_soa_q3_bytes(H, D);
    const size_t up_sc_bytes = strix::htq3_soa_scale_bytes(H, D);
    const size_t dn_q2_bytes = strix::htq2_soa_q2_bytes(D, H);

    std::vector<uint8_t> exp_buf(static_cast<size_t>(E) * kMistral5ExpertStrideBytes, 0u);
    std::vector<float> w_up(static_cast<size_t>(H) * D);
    std::vector<float> w_dn(static_cast<size_t>(D) * H);
    std::vector<float> row_tmp(D);

    // Populate first 12 experts so router picks among them with realistic weights
    for (uint32_t e = 0; e < 12u; ++e) {
        for (float& v : w_up) v = w_dist(rng);
        for (float& v : w_dn) v = w_dist(rng);

        uint8_t* base = exp_buf.data() + static_cast<size_t>(e) * kMistral5ExpertStrideBytes;
        uint8_t* up_q3 = base;
        auto*    up_sc = reinterpret_cast<uint16_t*>(base + up_q3_bytes);
        uint8_t* dn_q2 = base + up_q3_bytes + up_sc_bytes;
        auto*    dn_sc = reinterpret_cast<uint16_t*>(base + up_q3_bytes + up_sc_bytes + dn_q2_bytes);

        for (uint32_t r = 0; r < H; ++r) {
            for (uint32_t c = 0; c < D; ++c) {
                row_tmp[c] = w_up[static_cast<size_t>(r) * D + c] / inv_s[c];
            }
            const size_t nb = D / 64u;
            for (size_t b = 0; b < nb; ++b) {
                strix::encode_htq3_block64(row_tmp.data() + b * 64u, up_sc[r * nb + b], up_q3 + (r * nb + b) * 24u);
            }
        }
        for (uint32_t r = 0; r < D; ++r) {
            strix::encode_htq2_soa_row(w_dn.data() + static_cast<size_t>(r) * H, H,
                                       dn_q2 + static_cast<size_t>(r) * (H / 4u),
                                       dn_sc + static_cast<size_t>(r) * (H / 64u));
        }
    }

    const fs::path fpath = tmp_dir / "layer_05_htq3_htq2_2.75bpw.strixm5";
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
        hdr.top_k = K;
        hdr.up_bits = 3u;
        hdr.down_bits = 2u;
        hdr.expert_stride_bytes = kMistral5ExpertStrideBytes;
        hdr.routed_scale = kMistral5RoutedScale;
        hdr.relu_clamp = kMistral5ReluClamp;
        hdr.data_offset = kMistral5HeaderBytes;
        hdr.flags = kMistral5FlagHasUpInvS;
        std::memcpy(hdr_blk.data(), &hdr, sizeof(hdr));
        std::memcpy(hdr_blk.data() + 64, inv_s.data(), D * sizeof(float));
        ofs.write(reinterpret_cast<const char*>(hdr_blk.data()), static_cast<std::streamsize>(hdr_blk.size()));
        ofs.write(reinterpret_cast<const char*>(exp_buf.data()), static_cast<std::streamsize>(exp_buf.size()));
    }

    char err_buf[256]{};
    if (strix_m5_open_dir(tmp_dir.string().c_str(), err_buf, sizeof(err_buf)) <= 0) {
        std::fprintf(stderr, "strix_m5_open_dir failed: %s\n", err_buf);
        return false;
    }

    std::string err;
    strix::VkComputePipeline pipe = rt.create_pipeline_from_file(shader_dir + "/nemochonk_moe.spv", sizeof(PcMoe), 32u, {}, &err);
    if (!pipe.valid()) {
        std::fprintf(stderr, "nemochonk_moe.spv load failed: %s\n", err.c_str());
        strix_m5_close_all();
        return false;
    }

    const uint32_t B_max = 10;
    std::vector<float> lat_in(B_max * D), router_log(B_max * E), bias(E, -20.0f);
    for (float& v : lat_in) v = x_dist(rng);
    for (uint32_t e = 0; e < 12u; ++e) bias[e] = 0.05f * static_cast<float>(e);
    for (uint32_t b = 0; b < B_max; ++b) {
        for (uint32_t e = 0; e < E; ++e) {
            router_log[b * E + e] = (e < 12u) ? (0.3f * std::sin(static_cast<float>(b * 13u + e))) : -15.0f;
        }
    }

    std::vector<float> cpu_b1(D), cpu_b3(3u * D), cpu_b10(B_max * D);
    strix_m5_forward_moe_task(5, lat_in.data(), router_log.data(), bias.data(), 1, cpu_b1.data(), 0, 1);
    strix_m5_forward_moe_task(5, lat_in.data(), router_log.data(), bias.data(), 3, cpu_b3.data(), 0, 1);
    strix_m5_forward_moe_task(5, lat_in.data(), router_log.data(), bias.data(), 10, cpu_b10.data(), 0, 1);

    strix::VkMegaArena arena;
    arena.init(&rt, 1280ULL << 20, false, false);
    auto buf_exp   = arena.alloc_copy(exp_buf.data(), exp_buf.size(), 256);
    auto buf_invs  = arena.alloc_copy(inv_s.data(), D * sizeof(float), 256);
    auto buf_lat   = arena.alloc_copy(lat_in.data(), B_max * D * sizeof(float), 256);
    auto buf_log   = arena.alloc_copy(router_log.data(), B_max * E * sizeof(float), 256);
    auto buf_bias  = arena.alloc_copy(bias.data(), E * sizeof(float), 256);
    auto buf_xrot  = arena.alloc(B_max * D * sizeof(float), 256);
    auto buf_ids   = arena.alloc(B_max * K * sizeof(uint32_t), 256);
    auto buf_wts   = arena.alloc(B_max * K * sizeof(float), 256);
    auto buf_grp   = arena.alloc(4096ULL * 20ULL * sizeof(uint32_t), 256);
    auto buf_meta  = arena.alloc(4ULL * sizeof(uint32_t), 256);
    auto buf_ind   = arena.alloc(8ULL * sizeof(uint32_t), 256);
    auto buf_act   = arena.alloc(B_max * K * H * sizeof(float), 256);
    auto buf_par   = arena.alloc(B_max * K * D * sizeof(float), 256);
    auto buf_out   = arena.alloc_host(B_max * D * sizeof(float), 256);

    VkCommandBuffer cb = rt.alloc_command_buffer();

    // B=1 direct (2-row blocking, Mode 3 gx = 96)
    rt.begin_cmd(cb, true);
    PcMoe p0{buf_lat.bda, buf_invs.bda, buf_xrot.bda, buf_log.bda, buf_bias.bda, buf_ids.bda, buf_wts.bda, 0,
             0u, 1u, 0u, kMistral5RoutedScale, kMistral5ReluClamp, 0u};
    rt.cmd_dispatch(cb, pipe, &p0, sizeof(p0), 1u, 1u, 1u);
    rt.cmd_barrier_compute(cb);
    PcMoe p2{buf_exp.bda, buf_xrot.bda, buf_ids.bda, buf_act.bda, 0, 0, 0, 0,
             2u, 1u, 1u, kMistral5RoutedScale, kMistral5ReluClamp, 0u};
    rt.cmd_dispatch(cb, pipe, &p2, sizeof(p2), 64u, K, 1u);
    rt.cmd_barrier_compute(cb);
    PcMoe p3{buf_exp.bda, buf_act.bda, buf_ids.bda, buf_par.bda, 0, 0, 0, 0,
             3u, 1u, 1u, kMistral5RoutedScale, kMistral5ReluClamp, 0u};
    rt.cmd_dispatch(cb, pipe, &p3, sizeof(p3), 96u, K, 1u);
    rt.cmd_barrier_compute(cb);
    PcMoe p4{buf_par.bda, buf_wts.bda, buf_out.bda, 0, 0, 0, 0, 0,
             4u, 1u, 0u, kMistral5RoutedScale, kMistral5ReluClamp, 0u};
    rt.cmd_dispatch(cb, pipe, &p4, sizeof(p4), (D / 4u + 127u) / 128u, 1u, 1u);
    rt.cmd_barrier_host_read(cb);
    rt.end_cmd(cb);
    rt.submit_and_wait(cb);

    float max_err_b1 = 0.0f;
    const float* gp1 = static_cast<const float*>(buf_out.host_ptr);
    for (uint32_t i = 0; i < D; ++i) max_err_b1 = std::max(max_err_b1, std::fabs(gp1[i] - cpu_b1[i]));

    // B=3 specialized SPEC_B1=2 verify (cap=2 via flags=2!)
    strix::VkComputePipeline pipe_m2_v2 = rt.create_pipeline_from_file(shader_dir + "/nemochonk_moe.spv", sizeof(PcMoe), 32u, {{0, 2u}, {1, 2u}}, &err);
    strix::VkComputePipeline pipe_m3_v2 = rt.create_pipeline_from_file(shader_dir + "/nemochonk_moe.spv", sizeof(PcMoe), 32u, {{0, 3u}, {1, 2u}}, &err);
    rt.begin_cmd(cb, true);
    p0.batch = 3u;
    rt.cmd_dispatch(cb, pipe, &p0, sizeof(p0), 3u, 1u, 1u);
    rt.cmd_barrier_compute(cb);
    PcMoe p1v2{buf_ids.bda, buf_grp.bda, buf_meta.bda, buf_ind.bda, 0, 0, 0, 0,
               1u, 3u, 2u, kMistral5RoutedScale, kMistral5ReluClamp, 0u};
    rt.cmd_dispatch(cb, pipe, &p1v2, sizeof(p1v2), 1u, 1u, 1u);
    rt.cmd_barrier_compute(cb);
    PcMoe p2v2{buf_exp.bda, buf_xrot.bda, buf_grp.bda, buf_act.bda, 0, 0, 0, 0,
               2u, 3u, 0u, kMistral5RoutedScale, kMistral5ReluClamp, 0u};
    rt.cmd_dispatch_indirect(cb, pipe_m2_v2, &p2v2, sizeof(p2v2), buf_ind.buffer, buf_ind.offset);
    rt.cmd_barrier_compute(cb);
    PcMoe p3v2{buf_exp.bda, buf_act.bda, buf_grp.bda, buf_par.bda, 0, 0, 0, 0,
               3u, 3u, 0u, kMistral5RoutedScale, kMistral5ReluClamp, 0u};
    rt.cmd_dispatch_indirect(cb, pipe_m3_v2, &p3v2, sizeof(p3v2), buf_ind.buffer, buf_ind.offset + 16u);
    rt.cmd_barrier_compute(cb);
    p4.batch = 3u;
    rt.cmd_dispatch(cb, pipe, &p4, sizeof(p4), (3u * (D / 4u) + 127u) / 128u, 1u, 1u);
    rt.cmd_barrier_host_read(cb);
    rt.end_cmd(cb);
    rt.submit_and_wait(cb);

    float max_err_b3 = 0.0f;
    const float* gp3 = static_cast<const float*>(buf_out.host_ptr);
    for (uint32_t i = 0; i < 3u * D; ++i) {
        max_err_b3 = std::max(max_err_b3, std::fabs(gp3[i] - cpu_b3[i]));
    }

    // B=10 specialized SPEC_B1=8 prefill (cap=8 -> triggers cnt in 3..8 general scalar path!)
    strix::VkComputePipeline pipe_m2_g8 = rt.create_pipeline_from_file(shader_dir + "/nemochonk_moe.spv", sizeof(PcMoe), 32u, {{0, 2u}, {1, 8u}}, &err);
    strix::VkComputePipeline pipe_m3_g8 = rt.create_pipeline_from_file(shader_dir + "/nemochonk_moe.spv", sizeof(PcMoe), 32u, {{0, 3u}, {1, 8u}}, &err);
    rt.begin_cmd(cb, true);
    p0.batch = 10u;
    rt.cmd_dispatch(cb, pipe, &p0, sizeof(p0), 10u, 1u, 1u);
    rt.cmd_barrier_compute(cb);
    PcMoe p1{buf_ids.bda, buf_grp.bda, buf_meta.bda, buf_ind.bda, 0, 0, 0, 0,
             1u, 10u, 0u, kMistral5RoutedScale, kMistral5ReluClamp, 0u};
    rt.cmd_dispatch(cb, pipe, &p1, sizeof(p1), 1u, 1u, 1u);
    rt.cmd_barrier_compute(cb);
    PcMoe p2g{buf_exp.bda, buf_xrot.bda, buf_grp.bda, buf_act.bda, 0, 0, 0, 0,
              2u, 10u, 0u, kMistral5RoutedScale, kMistral5ReluClamp, 0u};
    rt.cmd_dispatch_indirect(cb, pipe_m2_g8, &p2g, sizeof(p2g), buf_ind.buffer, buf_ind.offset);
    rt.cmd_barrier_compute(cb);
    PcMoe p3g{buf_exp.bda, buf_act.bda, buf_grp.bda, buf_par.bda, 0, 0, 0, 0,
              3u, 10u, 0u, kMistral5RoutedScale, kMistral5ReluClamp, 0u};
    rt.cmd_dispatch_indirect(cb, pipe_m3_g8, &p3g, sizeof(p3g), buf_ind.buffer, buf_ind.offset + 16u);
    rt.cmd_barrier_compute(cb);
    p4.batch = 10u;
    rt.cmd_dispatch(cb, pipe, &p4, sizeof(p4), (10u * (D / 4u) + 127u) / 128u, 1u, 1u);
    rt.cmd_barrier_host_read(cb);
    rt.end_cmd(cb);
    rt.submit_and_wait(cb);

    float max_err_b10 = 0.0f;
    const float* gp10 = static_cast<const float*>(buf_out.host_ptr);
    for (uint32_t i = 0; i < 10u * D; ++i) max_err_b10 = std::max(max_err_b10, std::fabs(gp10[i] - cpu_b10[i]));

    rt.free_command_buffer(cb);
    arena.destroy();
    rt.destroy_pipeline(pipe);
    rt.destroy_pipeline(pipe_m2_v2);
    rt.destroy_pipeline(pipe_m3_v2);
    rt.destroy_pipeline(pipe_m2_g8);
    rt.destroy_pipeline(pipe_m3_g8);
    strix_m5_close_all();
    fs::remove_all(tmp_dir, ec);

    std::printf("INFO: MoE GPU vs CPU max_err B1=%.2e B3(v2)=%.2e B10(grp8)=%.2e\n", max_err_b1, max_err_b3, max_err_b10);
    if (max_err_b1 > 1e-3f || max_err_b3 > 1e-3f || max_err_b10 > 1e-3f) return false;
    std::printf("PASS: test_nemochonk_moe_gpu_vs_cpu\n");
    return true;
}

bool test_nemochonk_gdp_snapshot_and_batch_parity(strix::VkRuntime& rt, const std::string& shader_dir) {
    std::string err;
    strix::VkComputePipeline pipe = rt.create_pipeline_from_file(shader_dir + "/nemochonk_gdp.spv", sizeof(PcGdp), 32u, {}, &err);
    if (!pipe.valid()) {
        std::fprintf(stderr, "nemochonk_gdp.spv load failed: %s\n", err.c_str());
        return false;
    }

    const uint32_t B = 3;
    const uint32_t C_CONV = 16896u;
    const uint32_t STRIDE_ALL = 18528u;
    const uint32_t STATE_FLOATS = 24u * 64u * 128u;

    std::mt19937 rng(999u);
    std::normal_distribution<float> nd(0.0f, 0.25f);
    std::vector<float> qkvgba(B * STRIDE_ALL), conv_w(C_CONV * 4u), ssm_a(24u, -0.5f), ssm_dt(24u, -1.0f), ssm_norm(1536u, 1.0f);
    for (float& v : qkvgba) v = nd(rng);
    for (float& v : conv_w) v = nd(rng);

    strix::VkMegaArena arena;
    arena.init(&rt, 128ULL << 20, false, false);
    auto b_qkv   = arena.alloc_copy(qkvgba.data(), qkvgba.size() * sizeof(float), 256);
    auto b_cw    = arena.alloc_copy(conv_w.data(), conv_w.size() * sizeof(float), 256);
    auto b_cst_a = arena.alloc_zeroed(3u * C_CONV * sizeof(float), 256);
    auto b_cst_b = arena.alloc_zeroed(3u * C_CONV * sizeof(float), 256);
    auto b_cout  = arena.alloc(B * C_CONV * sizeof(float), 256);
    auto b_ba    = arena.alloc(B * 96u * sizeof(float), 256);
    auto b_st_a  = arena.alloc_zeroed(STATE_FLOATS * sizeof(float), 256);
    auto b_st_b  = arena.alloc_zeroed(STATE_FLOATS * sizeof(float), 256);
    auto b_st_sn = arena.alloc_zeroed(B * STATE_FLOATS * sizeof(float), 256);
    auto b_csn   = arena.alloc_zeroed(B * 3u * C_CONV * sizeof(float), 256);
    auto b_ya    = arena.alloc_host(B * 1536u * sizeof(float), 256);
    auto b_yb    = arena.alloc_host(B * 1536u * sizeof(float), 256);
    auto b_sa    = arena.alloc_copy(ssm_a.data(), 24u * sizeof(float), 256);
    auto b_dt    = arena.alloc_copy(ssm_dt.data(), 24u * sizeof(float), 256);
    auto b_snm   = arena.alloc_copy(ssm_norm.data(), 1536u * sizeof(float), 256);

    VkCommandBuffer cb = rt.alloc_command_buffer();
    rt.begin_cmd(cb, true);

    // Path A: 3 consecutive single-token B=1 steps (Mode 4 -> Mode 2 -> Mode 3)
    for (uint32_t b = 0; b < B; ++b) {
        const uint64_t q_off = b * STRIDE_ALL * sizeof(float);
        const uint64_t y_off = b * 1536u * sizeof(float);
        PcGdp p4{b_qkv.bda + q_off, b_cw.bda, b_cst_a.bda, b_cout.bda, b_ba.bda, b_st_a.bda, b_ya.bda + y_off, b_sa.bda, b_dt.bda, 4u, 1u, 1u, 1e-6f};
        rt.cmd_dispatch(cb, pipe, &p4, sizeof(p4), 34u, 1u, 1u);
        rt.cmd_barrier_compute(cb);
        PcGdp p2{b_qkv.bda + q_off, b_cw.bda, b_cst_a.bda, b_cout.bda, b_ba.bda, b_st_a.bda, b_ya.bda + y_off, 0ul, 0ul, 2u, 1u, 0u, 0.0f};
        rt.cmd_dispatch(cb, pipe, &p2, sizeof(p2), 384u, 1u, 1u);
        rt.cmd_barrier_compute(cb);
        PcGdp p3{b_qkv.bda + q_off, 0, 0, 0, 0, 0, b_ya.bda + y_off, b_snm.bda, 0, 3u, 1u, 0u, 1e-5f};
        rt.cmd_dispatch(cb, pipe, &p3, sizeof(p3), 6u, 1u, 1u);
        rt.cmd_barrier_compute(cb);
    }

    // Path B: Verify snapshot (non-mutating on b_st_b & b_cst_b) then Mode 5 restore of slot 2!
    PcGdp b0{b_qkv.bda, b_cw.bda, b_cst_b.bda, b_cout.bda, b_ba.bda, b_st_b.bda, b_yb.bda, b_csn.bda, 0, 0u, B, 0u, 1e-6f};
    rt.cmd_dispatch(cb, pipe, &b0, sizeof(b0), 132u, 1u, 1u);
    rt.cmd_barrier_compute(cb);
    PcGdp b1{b_qkv.bda, b_cw.bda, b_cst_b.bda, b_cout.bda, b_ba.bda, b_st_b.bda, b_yb.bda, b_sa.bda, b_dt.bda, 1u, B, 0u, 1e-6f};
    rt.cmd_dispatch(cb, pipe, &b1, sizeof(b1), (B * 97u + 3u) / 4u, 1u, 1u);
    rt.cmd_barrier_compute(cb);
    PcGdp b2{b_qkv.bda, b_cw.bda, b_cst_b.bda, b_cout.bda, b_ba.bda, b_st_b.bda, b_yb.bda, b_st_sn.bda, 0, 2u, B, 1u, 0.0f};
    rt.cmd_dispatch(cb, pipe, &b2, sizeof(b2), 384u, 1u, 1u);
    rt.cmd_barrier_compute(cb);
    PcGdp b3{b_qkv.bda, 0, 0, 0, 0, 0, b_yb.bda, b_snm.bda, 0, 3u, B, 0u, 1e-5f};
    rt.cmd_dispatch(cb, pipe, &b3, sizeof(b3), (B * 24u + 3u) / 4u, 1u, 1u);
    rt.cmd_barrier_host_read(cb);
    rt.end_cmd(cb);
    rt.submit_and_wait(cb);

    const float* ya = static_cast<const float*>(b_ya.host_ptr);
    const float* yb = static_cast<const float*>(b_yb.host_ptr);
    float max_diff = 0.0f;
    for (uint32_t i = 0; i < B * 1536u; ++i) {
        max_diff = std::max(max_diff, std::fabs(ya[i] - yb[i]));
    }

    // Confirm Path B state remained zero before Mode 5, then restore slot 2 and run token 2 again via B=1
    std::vector<uint8_t> st_pre_restore(STATE_FLOATS * sizeof(float));
    std::memcpy(st_pre_restore.data(), b_st_b.host_ptr, STATE_FLOATS * sizeof(float));
    float st_norm = 0.0f;
    for (size_t k = 0; k < STATE_FLOATS; ++k) {
        st_norm += std::fabs(reinterpret_cast<const float*>(st_pre_restore.data())[k]);
    }
    if (st_norm != 0.0f) {
        std::fprintf(stderr, "GDP verify mutated committed state! sum=%.6f\n", st_norm);
        rt.free_command_buffer(cb);
        arena.destroy();
        rt.destroy_pipeline(pipe);
        return false;
    }

    rt.begin_cmd(cb, true);
    PcGdp b5{0, 0, 0, 0, 0, b_st_b.bda, 0, b_st_sn.bda, 0, 5u, 1u, 2u, 0.0f};
    rt.cmd_dispatch(cb, pipe, &b5, sizeof(b5), 384u, 1u, 1u);
    rt.cmd_barrier_host_read(cb);
    rt.end_cmd(cb);
    rt.submit_and_wait(cb);

    float post_restore_diff = 0.0f;
    const float* sa_p = static_cast<const float*>(b_st_a.host_ptr);
    const float* sb_p = static_cast<const float*>(b_st_b.host_ptr);
    for (uint32_t i = 0; i < STATE_FLOATS; ++i) {
        post_restore_diff = std::max(post_restore_diff, std::fabs(sa_p[i] - sb_p[i]));
    }
    max_diff = std::max(max_diff, post_restore_diff);

    // Tree-3 verify [0, 1, 2] parents=[-1, 0, 0] from zero state: node 2's y MUST match node 1's y when given identical qkv (or check node 2 starting from node 0!)
    auto b_tree = arena.alloc_host_zeroed(32u * sizeof(uint32_t), 256);
    auto* tm = static_cast<uint32_t*>(b_tree.host_ptr);
    tm[0] = 0xFFFFFFFFu; tm[1] = 0u; tm[2] = 0u;
    rt.zero_buffers(&b_cst_a, 1);
    rt.zero_buffers(&b_st_a, 1);
    rt.zero_buffers(&b_cst_b, 1);
    rt.zero_buffers(&b_st_b, 1);

    rt.begin_cmd(cb, true);
    // Run Path A sequentially: tok 0 then tok 2
    for (uint32_t b : {0u, 2u}) {
        const uint64_t q_off = b * STRIDE_ALL * sizeof(float);
        const uint64_t y_off = b * 1536u * sizeof(float);
        PcGdp p4{b_qkv.bda + q_off, b_cw.bda, b_cst_a.bda, b_cout.bda, b_ba.bda, b_st_a.bda, b_ya.bda + y_off, b_sa.bda, b_dt.bda, 4u, 1u, 1u, 1e-6f};
        rt.cmd_dispatch(cb, pipe, &p4, sizeof(p4), 34u, 1u, 1u);
        rt.cmd_barrier_compute(cb);
        PcGdp p2{b_qkv.bda + q_off, b_cw.bda, b_cst_a.bda, b_cout.bda, b_ba.bda, b_st_a.bda, b_ya.bda + y_off, 0ul, 0ul, 2u, 1u, 0u, 0.0f};
        rt.cmd_dispatch(cb, pipe, &p2, sizeof(p2), 384u, 1u, 1u);
        rt.cmd_barrier_compute(cb);
        PcGdp p3{b_qkv.bda + q_off, 0, 0, 0, 0, 0, b_ya.bda + y_off, b_snm.bda, 0, 3u, 1u, 0u, 1e-5f};
        rt.cmd_dispatch(cb, pipe, &p3, sizeof(p3), 6u, 1u, 1u);
        rt.cmd_barrier_compute(cb);
    }
    // Run Path B as Tree-3 (flags = 2 for mode 0, flags = 3 for mode 2)
    PcGdp t0{b_qkv.bda, b_cw.bda, b_cst_b.bda, b_cout.bda, b_ba.bda, b_st_b.bda, b_yb.bda, b_csn.bda, b_tree.bda, 0u, 3u, 2u, 1e-6f};
    rt.cmd_dispatch(cb, pipe, &t0, sizeof(t0), 132u, 1u, 1u);
    rt.cmd_barrier_compute(cb);
    PcGdp t1{b_qkv.bda, b_cw.bda, b_cst_b.bda, b_cout.bda, b_ba.bda, b_st_b.bda, b_yb.bda, b_sa.bda, b_dt.bda, 1u, 3u, 0u, 1e-6f};
    rt.cmd_dispatch(cb, pipe, &t1, sizeof(t1), (3u * 97u + 3u) / 4u, 1u, 1u);
    rt.cmd_barrier_compute(cb);
    PcGdp t2{b_qkv.bda, b_cw.bda, b_cst_b.bda, b_cout.bda, b_ba.bda, b_st_b.bda, b_yb.bda, b_st_sn.bda, b_tree.bda, 2u, 3u, 3u, 0.0f};
    rt.cmd_dispatch(cb, pipe, &t2, sizeof(t2), 384u, 1u, 1u);
    rt.cmd_barrier_compute(cb);
    PcGdp t3{b_qkv.bda, 0, 0, 0, 0, 0, b_yb.bda, b_snm.bda, 0, 3u, 3u, 0u, 1e-5f};
    rt.cmd_dispatch(cb, pipe, &t3, sizeof(t3), (3u * 24u + 3u) / 4u, 1u, 1u);
    rt.cmd_barrier_host_read(cb);
    rt.end_cmd(cb);
    rt.submit_and_wait(cb);

    float tree3_diff = 0.0f;
    for (uint32_t i = 2u * 1536u; i < 3u * 1536u; ++i) {
        tree3_diff = std::max(tree3_diff, std::fabs(ya[i] - yb[i]));
    }
    max_diff = std::max(max_diff, tree3_diff);

    rt.free_command_buffer(cb);
    arena.destroy();
    rt.destroy_pipeline(pipe);

    std::printf("INFO: GDP B=1 vs B=3 verify & Tree3 max_diff=%.2e\n", max_diff);
    if (max_diff > 1e-5f) return false;
    std::printf("PASS: test_nemochonk_gdp_snapshot_and_batch_parity\n");
    return true;
}

bool test_nemochonk_ops_mode8_and_mixed_proj(strix::VkRuntime& rt, const std::string& shader_dir) {
    std::string err;
    strix::VkComputePipeline pipe = rt.create_pipeline_from_file(
        shader_dir + "/nemochonk_ops.spv", sizeof(PcOps), 32u, {}, &err);
    if (!pipe.valid()) {
        std::fprintf(stderr, "nemochonk_ops.spv load failed: %s\n", err.c_str());
        return false;
    }
    strix::VkKernelDispatch vk;
    if (!vk.init(&rt, shader_dir, &err)) {
        std::fprintf(stderr, "VkKernelDispatch init failed: %s\n", err.c_str());
        rt.destroy_pipeline(pipe);
        return false;
    }

    const uint32_t B = 3u;
    const uint32_t K = 256u;
    const uint32_t N0 = 128u;
    const uint32_t N1 = 72u; // unaligned scalar tail!
    const uint32_t N_TOT = N0 + N1;

    std::mt19937 rng(777u);
    std::normal_distribution<float> nd(0.0f, 0.5f);
    std::vector<float> x_host(B * K);
    for (float& v : x_host) v = nd(rng);

    const uint32_t q8_row_b = (K / 32u) * 34u;
    std::vector<uint8_t> w_all(N_TOT * q8_row_b, 0u);
    for (uint32_t r = 0; r < N_TOT; ++r) {
        for (uint32_t blk = 0; blk < K / 32u; ++blk) {
            float amax = 0.0f;
            float tmp[32];
            for (uint32_t i = 0; i < 32u; ++i) {
                tmp[i] = nd(rng);
                amax = std::max(amax, std::fabs(tmp[i]));
            }
            const float d = std::max(amax / 127.0f, 1e-6f);
            const uint16_t d16 = strix::f32_to_fp16(d);
            uint8_t* dst = w_all.data() + static_cast<size_t>(r) * q8_row_b + blk * 34u;
            std::memcpy(dst, &d16, 2u);
            const float d_rt = strix::fp16_to_f32(d16);
            for (uint32_t i = 0; i < 32u; ++i) {
                int q = std::clamp(static_cast<int>(std::llround(tmp[i] / d_rt)), -127, 127);
                dst[2u + i] = static_cast<uint8_t>(static_cast<int8_t>(q));
            }
        }
    }

    strix::VkMegaArena arena;
    arena.init(&rt, 32ULL << 20, false, false);
    auto b_x    = arena.alloc_copy(x_host.data(), x_host.size() * sizeof(float), 256);
    auto b_wall = arena.alloc_copy(w_all.data(), w_all.size(), 256);
    auto b_w0   = arena.alloc_copy(w_all.data(), static_cast<size_t>(N0) * q8_row_b, 256);
    auto b_w1   = arena.alloc_copy(w_all.data() + static_cast<size_t>(N0) * q8_row_b, static_cast<size_t>(N1) * q8_row_b, 256);
    auto b_q8q  = arena.alloc(B * K, 256);
    auto b_q8ds = arena.alloc(B * (K / 32u) * 2u * sizeof(float), 256);
    auto b_mid  = arena.alloc(B * N_TOT * sizeof(float), 256);
    auto b_ref  = arena.alloc_host_zeroed(B * N_TOT * sizeof(float), 256);
    auto b_dst  = arena.alloc_host_zeroed(B * N_TOT * sizeof(float), 256);

    strix::TensorRef t_all{b_wall.bda, b_wall.host_ptr, strix::GgmlType::Q8_0, {K, N_TOT, 1, 1}, w_all.size()};
    strix::TensorRef t_0  {b_w0.bda,   b_w0.host_ptr,   strix::GgmlType::Q8_0, {K, N0,    1, 1}, static_cast<size_t>(N0) * q8_row_b};
    strix::TensorRef t_1  {b_w1.bda,   b_w1.host_ptr,   strix::GgmlType::Q8_0, {K, N1,    1, 1}, static_cast<size_t>(N1) * q8_row_b};

    VkCommandBuffer cb = rt.alloc_command_buffer();
    rt.begin_cmd(cb, true);
    vk.invalidate_q8();
    vk.cmd_linear(cb, t_all, b_x.bda, b_q8q.bda, b_q8ds.bda, b_ref.bda, B, false);
    rt.cmd_barrier_compute(cb);
    vk.invalidate_q8();
    vk.cmd_linear(cb, t_0, b_x.bda, b_q8q.bda, b_q8ds.bda, b_mid.bda, B, false);
    rt.cmd_barrier_compute(cb);
    PcOps c0{b_mid.bda, b_dst.bda, 0ul, static_cast<uint64_t>(N_TOT), 0, 0, 0, 8u, N0, B, 0.0f, 0u};
    rt.cmd_dispatch(cb, pipe, &c0, sizeof(c0), B, 1u, 1u);
    rt.cmd_barrier_compute(cb);
    vk.invalidate_q8();
    vk.cmd_linear(cb, t_1, b_x.bda, b_q8q.bda, b_q8ds.bda, b_mid.bda, B, false);
    rt.cmd_barrier_compute(cb);
    PcOps c1{b_mid.bda, b_dst.bda, static_cast<uint64_t>(N0), static_cast<uint64_t>(N_TOT), 0, 0, 0, 8u, N1, B, 0.0f, 0u};
    rt.cmd_dispatch(cb, pipe, &c1, sizeof(c1), B, 1u, 1u);
    rt.cmd_barrier_host_read(cb);
    rt.end_cmd(cb);
    rt.submit_and_wait(cb);

    float max_diff = 0.0f;
    const float* ref_p = static_cast<const float*>(b_ref.host_ptr);
    const float* dst_p = static_cast<const float*>(b_dst.host_ptr);
    for (uint32_t i = 0; i < B * N_TOT; ++i) {
        max_diff = std::max(max_diff, std::fabs(ref_p[i] - dst_p[i]));
    }

    rt.free_command_buffer(cb);
    arena.destroy();
    vk.destroy();
    rt.destroy_pipeline(pipe);

    std::printf("INFO: Ops Mode 8 Vec4+Scalar scatter max_diff=%.2e\n", max_diff);
    if (max_diff > 1e-4f) return false;
    std::printf("PASS: test_nemochonk_ops_mode8_and_mixed_proj\n");
    return true;
}

bool test_nemochonk_moe_adaptive_k_and_up2(strix::VkRuntime& rt, const std::string& shader_dir) {
    using namespace strix::nemochonk;
    std::string err;
    strix::VkComputePipeline pipe = rt.create_pipeline_from_file(
        shader_dir + "/nemochonk_moe.spv", sizeof(PcMoe), 32u, {{0, 99u}, {1, 1u}}, &err);
    strix::VkComputePipeline pipe_m2_v2 = rt.create_pipeline_from_file(
        shader_dir + "/nemochonk_moe.spv", sizeof(PcMoe), 32u, {{0, 2u}, {1, 2u}}, &err);
    strix::VkComputePipeline pipe_m3_v2 = rt.create_pipeline_from_file(
        shader_dir + "/nemochonk_moe.spv", sizeof(PcMoe), 32u, {{0, 3u}, {1, 2u}}, &err);
    if (!pipe.valid() || !pipe_m2_v2.valid() || !pipe_m3_v2.valid()) {
        std::fprintf(stderr, "nemochonk_moe.spv pipeline create failed: %s\n", err.c_str());
        return false;
    }

    const uint32_t D = 768u;
    const uint32_t H = 4096u;
    const uint32_t E = 512u;
    const uint32_t K = 10u;
    const uint32_t STRIDE2 = 1769472u;
    const uint32_t UP_SC2  = 786432u;
    const uint32_t DN_Q2_2 = 884736u;
    const uint32_t DN_SC2  = 1671168u;
    static constexpr float kH2Lut[4] = {-1.5104176f, -0.4527800f, 0.4527800f, 1.5104176f};

    std::mt19937 rng(9876u);
    std::uniform_int_distribution<uint32_t> u2dist(0u, 255u);
    std::normal_distribution<float> nd(0.0f, 0.35f);

    std::vector<uint8_t> exp_buf(static_cast<size_t>(E) * STRIDE2, 0u);
    for (uint32_t e = 0; e < 24u; ++e) {
        uint8_t* eb = exp_buf.data() + static_cast<size_t>(e) * STRIDE2;
        for (uint32_t i = 0; i < H * 192u; ++i) eb[i] = static_cast<uint8_t>(u2dist(rng));
        uint16_t* usc = reinterpret_cast<uint16_t*>(eb + UP_SC2);
        for (uint32_t i = 0; i < H * 12u; ++i) usc[i] = strix::f32_to_fp16(0.04f);
        for (uint32_t i = 0; i < D * 1024u; ++i) eb[DN_Q2_2 + i] = static_cast<uint8_t>(u2dist(rng));
        uint16_t* dsc = reinterpret_cast<uint16_t*>(eb + DN_SC2);
        for (uint32_t i = 0; i < D * 64u; ++i) dsc[i] = strix::f32_to_fp16(0.03f);
    }

    const uint32_t B = 2u;
    std::vector<float> lat_in(B * D), router_log(B * E, -20.0f), bias(E, 0.0f);
    for (float& v : lat_in) v = nd(rng);
    for (uint32_t b = 0; b < B; ++b) {
        router_log[b * E + 0u + b * 2u] = 4.0f;
        router_log[b * E + 1u + b * 2u] = 3.0f;
        router_log[b * E + 5u + b * 2u] = -4.0f;
        router_log[b * E + 6u + b * 2u] = -4.5f;
        router_log[b * E + 7u + b * 2u] = -5.0f;
        router_log[b * E + 8u + b * 2u] = -5.5f;
        router_log[b * E + 9u + b * 2u] = -6.0f;
        router_log[b * E + 10u + b * 2u] = -6.5f;
        router_log[b * E + 11u + b * 2u] = -7.0f;
        router_log[b * E + 12u + b * 2u] = -7.5f;
    }

    strix::VkMegaArena arena;
    arena.init(&rt, 1100ULL << 20, false, false);
    auto buf_exp  = arena.alloc_copy(exp_buf.data(), exp_buf.size(), 256);
    auto buf_lat  = arena.alloc_copy(lat_in.data(), lat_in.size() * sizeof(float), 256);
    auto buf_log  = arena.alloc_copy(router_log.data(), router_log.size() * sizeof(float), 256);
    auto buf_bias = arena.alloc_copy(bias.data(), E * sizeof(float), 256);
    auto buf_xrot = arena.alloc(B * D * sizeof(float), 256);
    auto buf_ids  = arena.alloc_host(B * K * sizeof(uint32_t), 256);
    auto buf_wts  = arena.alloc_host(B * K * sizeof(float), 256);
    auto buf_grp  = arena.alloc(4096ULL * 20ULL * sizeof(uint32_t), 256);
    auto buf_meta = arena.alloc(4ULL * sizeof(uint32_t), 256);
    auto buf_ind  = arena.alloc(8ULL * sizeof(uint32_t), 256);
    auto buf_act  = arena.alloc(B * K * H * sizeof(float), 256);
    auto buf_par  = arena.alloc(B * K * D * sizeof(float), 256);
    auto buf_out  = arena.alloc_host(B * D * sizeof(float), 256);

    VkCommandBuffer cb = rt.alloc_command_buffer();
    const uint32_t min_k_flags = (4u << 16u);
    const float adk_thresh = 0.88f;

    rt.begin_cmd(cb, true);
    PcMoe p0{buf_lat.bda, 0ul, buf_xrot.bda, buf_log.bda, buf_bias.bda, buf_ids.bda, buf_wts.bda, 0,
             0u, 1u, min_k_flags, kMistral5RoutedScale, adk_thresh, 0u};
    rt.cmd_dispatch(cb, pipe, &p0, sizeof(p0), 1u, 1u, 1u);
    rt.cmd_barrier_compute(cb);
    PcMoe p2{buf_exp.bda, buf_xrot.bda, buf_ids.bda, buf_act.bda, 0, 0, 0, 0,
             2u, 1u, 1u | 4u, kMistral5RoutedScale, kMistral5ReluClamp, 0u};
    rt.cmd_dispatch(cb, pipe, &p2, sizeof(p2), 64u, K, 1u);
    rt.cmd_barrier_compute(cb);
    PcMoe p3{buf_exp.bda, buf_act.bda, buf_ids.bda, buf_par.bda, 0, 0, 0, 0,
             3u, 1u, 1u | 4u, kMistral5RoutedScale, kMistral5ReluClamp, 0u};
    rt.cmd_dispatch(cb, pipe, &p3, sizeof(p3), 96u, K, 1u);
    rt.cmd_barrier_compute(cb);
    PcMoe p4{buf_par.bda, buf_wts.bda, buf_out.bda, 0, 0, 0, 0, 0,
             4u, 1u, 0u, kMistral5RoutedScale, kMistral5ReluClamp, 0u};
    rt.cmd_dispatch(cb, pipe, &p4, sizeof(p4), (D / 4u + 127u) / 128u, 1u, 1u);
    rt.cmd_barrier_host_read(cb);
    rt.end_cmd(cb);
    rt.submit_and_wait(cb);

    const uint32_t* ids_p = static_cast<const uint32_t*>(buf_ids.host_ptr);
    const float*    wts_p = static_cast<const float*>(buf_wts.host_ptr);
    const float*    out_b1 = static_cast<const float*>(buf_out.host_ptr);

    bool adk_ok = true;
    float wt_sum = 0.0f;
    for (uint32_t k = 0; k < 4u; ++k) {
        if (ids_p[k] >= E || wts_p[k] <= 0.0f) adk_ok = false;
        wt_sum += wts_p[k];
    }
    for (uint32_t k = 4u; k < K; ++k) {
        if (ids_p[k] != 0xFFFFFFFFu || wts_p[k] != 0.0f) adk_ok = false;
    }
    if (std::fabs(wt_sum - kMistral5RoutedScale) > 1e-3f) adk_ok = false;

    auto fwht64 = [](float* x) {
        for (int len = 1; len < 64; len <<= 1) {
            for (int i = 0; i < 64; i += 2 * len) {
                for (int j = 0; j < len; ++j) {
                    float u = x[i + j];
                    float v = x[i + j + len];
                    x[i + j] = u + v;
                    x[i + j + len] = u - v;
                }
            }
        }
        for (int i = 0; i < 64; ++i) x[i] *= 0.125f;
    };
    std::vector<float> xrot_cpu(lat_in.begin(), lat_in.begin() + D);
    for (uint32_t blk = 0; blk < 12u; ++blk) fwht64(xrot_cpu.data() + blk * 64u);

    std::vector<float> cpu_b1(D, 0.0f);
    for (uint32_t k = 0; k < 4u; ++k) {
        const uint8_t* eb = exp_buf.data() + static_cast<size_t>(ids_p[k]) * STRIDE2;
        const uint16_t* usc = reinterpret_cast<const uint16_t*>(eb + UP_SC2);
        const uint8_t* dq2 = eb + DN_Q2_2;
        const uint16_t* dsc = reinterpret_cast<const uint16_t*>(eb + DN_SC2);
        std::vector<float> mid(H, 0.0f);
        for (uint32_t r = 0; r < H; ++r) {
            float acc = 0.0f;
            const uint8_t* rp = eb + static_cast<size_t>(r) * 192u;
            for (uint32_t blk = 0; blk < 12u; ++blk) {
                const float sc = strix::fp16_to_f32(usc[r * 12u + blk]);
                float sub = 0.0f;
                for (uint32_t i = 0; i < 64u; ++i) {
                    uint8_t b = rp[blk * 16u + (i >> 2u)];
                    uint8_t code = (b >> ((i & 3u) * 2u)) & 3u;
                    sub += kH2Lut[code] * xrot_cpu[blk * 64u + i];
                }
                acc += sc * sub;
            }
            if (acc > 0.0f) {
                float cl = kMistral5ReluClamp * std::tanh(acc / kMistral5ReluClamp);
                mid[r] = cl * cl;
            }
        }
        for (uint32_t blk = 0; blk < H / 64u; ++blk) fwht64(mid.data() + blk * 64u);
        for (uint32_t r = 0; r < D; ++r) {
            float acc = 0.0f;
            const uint8_t* rp = dq2 + static_cast<size_t>(r) * 1024u;
            for (uint32_t blk = 0; blk < 64u; ++blk) {
                const float sc = strix::fp16_to_f32(dsc[r * 64u + blk]);
                float sub = 0.0f;
                for (uint32_t i = 0; i < 64u; ++i) {
                    uint8_t b = rp[blk * 16u + (i >> 2u)];
                    uint8_t code = (b >> ((i & 3u) * 2u)) & 3u;
                    sub += kH2Lut[code] * mid[blk * 64u + i];
                }
                acc += sc * sub;
            }
            cpu_b1[r] += wts_p[k] * acc;
        }
    }

    float max_err_b1 = 0.0f;
    for (uint32_t i = 0; i < D; ++i) max_err_b1 = std::max(max_err_b1, std::fabs(out_b1[i] - cpu_b1[i]));

    rt.begin_cmd(cb, true);
    p0.batch = 2u;
    rt.cmd_dispatch(cb, pipe, &p0, sizeof(p0), 2u, 1u, 1u);
    rt.cmd_barrier_compute(cb);
    PcMoe p1{buf_ids.bda, buf_grp.bda, buf_meta.bda, buf_ind.bda, 0, 0, 0, 0,
             1u, 2u, 2u, kMistral5RoutedScale, kMistral5ReluClamp, 0u};
    rt.cmd_dispatch(cb, pipe, &p1, sizeof(p1), 1u, 1u, 1u);
    rt.cmd_barrier_compute(cb);
    PcMoe p2v2{buf_exp.bda, buf_xrot.bda, buf_grp.bda, buf_act.bda, 0, 0, 0, 0,
               2u, 2u, 4u, kMistral5RoutedScale, kMistral5ReluClamp, 0u};
    rt.cmd_dispatch_indirect(cb, pipe_m2_v2, &p2v2, sizeof(p2v2), buf_ind.buffer, buf_ind.offset);
    rt.cmd_barrier_compute(cb);
    PcMoe p3v2{buf_exp.bda, buf_act.bda, buf_grp.bda, buf_par.bda, 0, 0, 0, 0,
               3u, 2u, 4u, kMistral5RoutedScale, kMistral5ReluClamp, 0u};
    rt.cmd_dispatch_indirect(cb, pipe_m3_v2, &p3v2, sizeof(p3v2), buf_ind.buffer, buf_ind.offset + 16u);
    rt.cmd_barrier_compute(cb);
    p4.batch = 2u;
    rt.cmd_dispatch(cb, pipe, &p4, sizeof(p4), (2u * (D / 4u) + 127u) / 128u, 1u, 1u);
    rt.cmd_barrier_host_read(cb);
    rt.end_cmd(cb);
    rt.submit_and_wait(cb);

    float max_err_b2_t0 = 0.0f;
    bool b2_finite = true;
    const float* out_b2 = static_cast<const float*>(buf_out.host_ptr);
    for (uint32_t i = 0; i < D; ++i) max_err_b2_t0 = std::max(max_err_b2_t0, std::fabs(out_b2[i] - cpu_b1[i]));
    for (uint32_t i = 0; i < 2u * D; ++i) {
        if (!std::isfinite(out_b2[i])) b2_finite = false;
    }

    rt.free_command_buffer(cb);
    arena.destroy();
    rt.destroy_pipeline(pipe);
    rt.destroy_pipeline(pipe_m2_v2);
    rt.destroy_pipeline(pipe_m3_v2);

    std::printf("INFO: MoE Adaptive-K ok=%d, HTQ2+HTQ2 max_err B1=%.2e B2_tok0=%.2e finite=%d\n",
                adk_ok ? 1 : 0, max_err_b1, max_err_b2_t0, b2_finite ? 1 : 0);
    if (!adk_ok || !b2_finite || max_err_b1 > 1e-3f || max_err_b2_t0 > 1e-3f) return false;
    std::printf("PASS: test_nemochonk_moe_adaptive_k_and_up2\n");
    return true;
}

bool test_nemochonk_prefix_cache_live_optional() {
    const char* env_gguf = std::getenv("STRIX_NEMOCHONK_TEST_GGUF");
    if (!env_gguf || !*env_gguf || !fs::exists(env_gguf)) {
        std::printf("SKIP: test_nemochonk_prefix_cache_live_optional (STRIX_NEMOCHONK_TEST_GGUF unset)\n");
        return true;
    }
    strix::RuntimeOptions opts;
    opts.max_seq_len = 512;
    opts.max_batch   = 64;
    opts.use_mtp     = true;
    strix::VkRuntime rt;
    std::string err;
    if (!rt.init(0, &err)) {
        std::fprintf(stderr, "VkRuntime init failed: %s\n", err.c_str());
        return false;
    }
    strix::VkKernelDispatch vk;
    if (!vk.init(&rt, STRIX_DEFAULT_SHADER_DIR, &err)) {
        std::fprintf(stderr, "VkKernelDispatch init failed: %s\n", err.c_str());
        return false;
    }
    strix::Qwen4Tokenizer tok;
    strix::GgufArchive ar;
    if (!ar.open(env_gguf, &err) || !tok.init(ar, &err)) {
        std::fprintf(stderr, "Tokenizer load failed: %s\n", err.c_str());
        ar.close();
        return false;
    }
    ar.close();

    strix::Qwen4Scratch mirror_sc{};
    strix::Qwen4Config mirror_cfg{};
    strix::NemochonkRunner runner;
    if (!runner.init(opts, env_gguf, tok, rt, vk, mirror_sc, mirror_cfg, &err)) {
        std::fprintf(stderr, "NemochonkRunner init failed: %s\n", err.c_str());
        return false;
    }

    auto ids = tok.encode("<s>[SYSTEM_PROMPT]You are concise.[/SYSTEM_PROMPT][MODEL_SETTINGS]{\"reasoning_effort\":\"low\"}[/MODEL_SETTINGS][INST]Compute 17 * 23 step by step and verify.[/INST]", true);
    const int32_t split = static_cast<int32_t>(ids.size()) - 6;
    const int32_t vocab = runner.config().vocab_size;
    std::vector<float> full_logits(vocab), step_ref_logits(vocab), rest_logits(vocab), exact_logits(vocab);

    // 1. Exact L == n_prompt save/restore parity against uncached full prefill
    runner.reset();
    if (!runner.prefill(ids.data(), static_cast<int32_t>(ids.size()), 0, full_logits.data(), true)) return false;
    runner.save_prefix_checkpoint(true, true, 0);

    // 2. Same-schedule chunked reference (0..split then split..N without cache) vs cached restore at split
    runner.reset();
    if (!runner.prefill(ids.data(), split, 0, nullptr, false)) return false;
    runner.save_prefix_checkpoint(true, false, 0);
    if (!runner.prefill(ids.data() + split, static_cast<int32_t>(ids.size()) - split, split, step_ref_logits.data(), true)) return false;

    runner.reset();
    const int32_t r1 = runner.try_restore_prefix(ids.data(), static_cast<int32_t>(ids.size()), 0);
    if (r1 != static_cast<int32_t>(ids.size())) {
        std::fprintf(stderr, "Expected exact restore %zu, got %d\n", ids.size(), r1);
        return false;
    }
    if (!runner.eval_lm_head_from_final_hidden(exact_logits.data())) return false;

    std::vector<int32_t> ids2 = ids;
    ids2.back() = ids.back() ^ 1;
    runner.reset();
    const int32_t r2 = runner.try_restore_prefix(ids2.data(), static_cast<int32_t>(ids2.size()), 0);
    if (r2 != split) {
        std::fprintf(stderr, "Expected prefix restore %d, got %d\n", split, r2);
        return false;
    }
    if (!runner.prefill(ids.data() + split, static_cast<int32_t>(ids.size()) - split, split, rest_logits.data(), true)) return false;

    float max_exact_diff = 0.0f, max_cont_diff = 0.0f, argmax_full = 0.0f;
    int32_t top1_full = 0, top1_rest = 0;
    for (int32_t i = 0; i < vocab; ++i) {
        max_exact_diff = std::max(max_exact_diff, std::fabs(full_logits[i] - exact_logits[i]));
        max_cont_diff  = std::max(max_cont_diff, std::fabs(step_ref_logits[i] - rest_logits[i]));
        if (full_logits[i] > full_logits[top1_full]) top1_full = i;
        if (rest_logits[i] > rest_logits[top1_rest]) top1_rest = i;
    }
    argmax_full = std::fabs(full_logits[top1_full] - rest_logits[top1_full]);
    runner.destroy();
    std::printf("INFO: Live PrefixCache parity max_exact=%.2e max_cont=%.2e top1_full=%d top1_rest=%d top1_delta=%.2e\n",
                max_exact_diff, max_cont_diff, top1_full, top1_rest, argmax_full);
    if (max_exact_diff > 1e-4f || max_cont_diff > 1e-4f || top1_full != top1_rest) return false;
    std::printf("PASS: test_nemochonk_prefix_cache_live_optional\n");
    return true;
}

bool test_nemochonk_mqa_shared_kv_and_tree_parity(strix::VkRuntime& rt, const std::string& shader_dir) {
    std::string err;
    strix::VkComputePipeline pipe = rt.create_pipeline_from_file(
        shader_dir + "/nemochonk_mqa.spv", sizeof(PcMqa), 32u, {{0, 0u}, {1, 128u}}, &err);
    if (!pipe.valid()) {
        std::fprintf(stderr, "nemochonk_mqa.spv load failed: %s\n", err.c_str());
        return false;
    }

    const uint32_t MAX_SEQ = 256u;
    const uint32_t QKV_STRIDE = 4736u;
    std::mt19937 rng(4242u);
    std::normal_distribution<float> nd(0.0f, 0.3f);

    std::vector<float> qkv(180u * QKV_STRIDE), kw(128u, 1.0f), kb(128u, 0.0f);
    for (float& v : qkv) v = nd(rng);

    strix::VkMegaArena arena;
    arena.init(&rt, 64ULL << 20, false, false);
    auto b_qkv   = arena.alloc_copy(qkv.data(), qkv.size() * sizeof(float), 256);
    auto b_kc_a  = arena.alloc_zeroed(MAX_SEQ * 256u * sizeof(uint16_t), 256);
    auto b_vc_a  = arena.alloc_zeroed(MAX_SEQ * 256u * sizeof(uint16_t), 256);
    auto b_ik_a  = arena.alloc_zeroed(MAX_SEQ * 128u * sizeof(uint16_t), 256);
    auto b_kc_b  = arena.alloc_zeroed(MAX_SEQ * 256u * sizeof(uint16_t), 256);
    auto b_vc_b  = arena.alloc_zeroed(MAX_SEQ * 256u * sizeof(uint16_t), 256);
    auto b_ik_b  = arena.alloc_zeroed(MAX_SEQ * 128u * sizeof(uint16_t), 256);
    auto b_kw    = arena.alloc_copy(kw.data(), 128u * sizeof(float), 256);
    auto b_kb    = arena.alloc_copy(kb.data(), 128u * sizeof(float), 256);
    auto b_spl   = arena.alloc(16u * 16u * 260u * sizeof(float), 256);
    auto b_ya    = arena.alloc_host(4096u * sizeof(float), 256);
    auto b_yb    = arena.alloc_host(4096u * sizeof(float), 256);
    auto b_tree  = arena.alloc_host_zeroed(48u * sizeof(uint32_t), 256);

    VkCommandBuffer cb = rt.alloc_command_buffer();
    rt.begin_cmd(cb, true);
    // Write 170 KV entries identically to caches A & B
    PcMqa w_a{b_qkv.bda, b_kc_a.bda, b_vc_a.bda, b_ik_a.bda, b_kw.bda, b_kb.bda, 0, 0u, 0u, 170u, QKV_STRIDE, 0u, 1e-6f};
    PcMqa w_b{b_qkv.bda, b_kc_b.bda, b_vc_b.bda, b_ik_b.bda, b_kw.bda, b_kb.bda, 0, 0u, 0u, 170u, QKV_STRIDE, 0u, 1e-6f};
    rt.cmd_dispatch(cb, pipe, &w_a, sizeof(w_a), 170u, 1u, 1u);
    rt.cmd_dispatch(cb, pipe, &w_b, sizeof(w_b), 170u, 1u, 1u);
    rt.cmd_barrier_compute(cb);

    // Reference Mode 3 at tok=169 vs Shared-KV Mode 5+6 at tok=169
    const uint64_t q169 = b_qkv.bda + 169ULL * QKV_STRIDE * sizeof(float);
    PcMqa r3{q169, b_kc_a.bda, b_vc_a.bda, 0, b_ya.bda, 0, 0, 3u, 169u, 1u, QKV_STRIDE, 0u, 0.0625f};
    rt.cmd_dispatch(cb, pipe, &r3, sizeof(r3), 16u, 1u, 1u);
    PcMqa m5{q169, b_kc_b.bda, b_vc_b.bda, 0, b_spl.bda, 0, 0, 5u, 169u, 1u, QKV_STRIDE, 0u, 0.0625f};
    rt.cmd_dispatch(cb, pipe, &m5, sizeof(m5), 16u, 1u, 1u);
    rt.cmd_barrier_compute(cb);
    PcMqa m6{0, 0, 0, 0, b_yb.bda, b_spl.bda, 0, 6u, 169u, 1u, QKV_STRIDE, 0u, 0.0f};
    rt.cmd_dispatch(cb, pipe, &m6, sizeof(m6), 16u, 1u, 1u);
    rt.cmd_barrier_host_read(cb);
    rt.end_cmd(cb);
    rt.submit_and_wait(cb);

    float split_diff = 0.0f;
    const float* ya = static_cast<const float*>(b_ya.host_ptr);
    const float* yb = static_cast<const float*>(b_yb.host_ptr);
    for (uint32_t i = 0; i < 4096u; ++i) split_diff = std::max(split_diff, std::fabs(ya[i] - yb[i]));

    // Tree-3 verify [root=170, branchA=171, branchB=172] where parents=[-1, 0, 0] + Mode 4 compact [0, 2]!
    auto* tm = static_cast<uint32_t*>(b_tree.host_ptr);
    tm[0] = 0xFFFFFFFFu; tm[1] = 0u; tm[2] = 0u;
    tm[16] = 1u; tm[17] = 3u; tm[18] = 5u; // anc_mask: 0b001, 0b011, 0b101
    tm[32] = 170u; tm[33] = 171u; tm[34] = 171u;
    auto b_ytree = arena.alloc_host(3u * 4096u * sizeof(float), 256);

    rt.begin_cmd(cb, true);
    // Reference sequential root=170 followed by branchB(tok 172 at slot 171) on cache A
    const uint64_t q170 = b_qkv.bda + 170ULL * QKV_STRIDE * sizeof(float);
    const uint64_t q172 = b_qkv.bda + 172ULL * QKV_STRIDE * sizeof(float);
    PcMqa sa0{q170, b_kc_a.bda, b_vc_a.bda, b_ik_a.bda, b_kw.bda, b_kb.bda, 0, 0u, 170u, 1u, QKV_STRIDE, 0u, 1e-6f};
    rt.cmd_dispatch(cb, pipe, &sa0, sizeof(sa0), 1u, 1u, 1u);
    PcMqa sa1{q172, b_kc_a.bda, b_vc_a.bda, b_ik_a.bda, b_kw.bda, b_kb.bda, 0, 0u, 171u, 1u, QKV_STRIDE, 0u, 1e-6f};
    rt.cmd_dispatch(cb, pipe, &sa1, sizeof(sa1), 1u, 1u, 1u);
    rt.cmd_barrier_compute(cb);
    PcMqa ra{q172, b_kc_a.bda, b_vc_a.bda, 0, b_ya.bda, 0, 0, 3u, 171u, 1u, QKV_STRIDE, 0u, 0.0625f};
    rt.cmd_dispatch(cb, pipe, &ra, sizeof(ra), 16u, 1u, 1u);

    // Tree-3 write 3 nodes on cache B at start_pos=170
    PcMqa tb0{q170, b_kc_b.bda, b_vc_b.bda, b_ik_b.bda, b_kw.bda, b_kb.bda, b_tree.bda, 0u, 170u, 3u, QKV_STRIDE, 4u, 1e-6f};
    rt.cmd_dispatch(cb, pipe, &tb0, sizeof(tb0), 3u, 1u, 1u);
    rt.cmd_barrier_compute(cb);
    PcMqa tb3{q170, b_kc_b.bda, b_vc_b.bda, 0, b_ytree.bda, 0, b_tree.bda, 3u, 170u, 3u, QKV_STRIDE, 4u, 0.0625f};
    rt.cmd_dispatch(cb, pipe, &tb3, sizeof(tb3), 3u * 16u, 1u, 1u);
    rt.cmd_barrier_host_read(cb);
    rt.end_cmd(cb);
    rt.submit_and_wait(cb);

    float tree_diff = 0.0f;
    const float* ytree2 = static_cast<const float*>(b_ytree.host_ptr) + 2u * 4096u;
    for (uint32_t i = 0; i < 4096u; ++i) tree_diff = std::max(tree_diff, std::fabs(ya[i] - ytree2[i]));

    // Now compact [0, 2] on cache B via Mode 4 and evaluate split-KV at slot 171 -> must match reference ya!
    tm[0] = 0u; tm[1] = 2u;
    rt.begin_cmd(cb, true);
    PcMqa comp{0, b_kc_b.bda, b_vc_b.bda, b_ik_b.bda, 0, 0, b_tree.bda, 4u, 170u, 2u, QKV_STRIDE, 0u, 0.0f};
    rt.cmd_dispatch(cb, pipe, &comp, sizeof(comp), 1u, 1u, 1u);
    rt.cmd_barrier_compute(cb);
    PcMqa cm5{q172, b_kc_b.bda, b_vc_b.bda, 0, b_spl.bda, 0, 0, 5u, 171u, 1u, QKV_STRIDE, 0u, 0.0625f};
    rt.cmd_dispatch(cb, pipe, &cm5, sizeof(cm5), 16u, 1u, 1u);
    rt.cmd_barrier_compute(cb);
    PcMqa cm6{0, 0, 0, 0, b_yb.bda, b_spl.bda, 0, 6u, 171u, 1u, QKV_STRIDE, 0u, 0.0f};
    rt.cmd_dispatch(cb, pipe, &cm6, sizeof(cm6), 16u, 1u, 1u);
    rt.cmd_barrier_host_read(cb);
    rt.end_cmd(cb);
    rt.submit_and_wait(cb);

    float compact_diff = 0.0f;
    for (uint32_t i = 0; i < 4096u; ++i) compact_diff = std::max(compact_diff, std::fabs(ya[i] - yb[i]));

    rt.free_command_buffer(cb);
    arena.destroy();
    rt.destroy_pipeline(pipe);
    std::printf("INFO: MQA split_diff=%.2e tree3_diff=%.2e compact_diff=%.2e\n", split_diff, tree_diff, compact_diff);
    if (split_diff > 1e-4f || tree_diff > 1e-4f || compact_diff > 1e-4f) return false;
    std::printf("PASS: test_nemochonk_mqa_shared_kv_and_tree_parity\n");
    return true;
}

} // namespace

int main() {
    if (!test_tokenizer_tekken_num3()) return 1;

    strix::VkRuntime rt;
    std::string vk_err;
    if (!rt.init(0, &vk_err)) {
        std::printf("SKIP: Vulkan device unavailable (%s)\n", vk_err.c_str());
        return 0;
    }
    const std::string shader_dir = STRIX_DEFAULT_SHADER_DIR;
    const bool moe_ok = test_nemochonk_moe_gpu_vs_cpu(rt, shader_dir);
    const bool gdp_ok = test_nemochonk_gdp_snapshot_and_batch_parity(rt, shader_dir);
    const bool ops_ok = test_nemochonk_ops_mode8_and_mixed_proj(rt, shader_dir);
    const bool adk_ok = test_nemochonk_moe_adaptive_k_and_up2(rt, shader_dir);
    const bool mqa_ok = test_nemochonk_mqa_shared_kv_and_tree_parity(rt, shader_dir);
    rt.destroy();
    const bool pfx_ok = test_nemochonk_prefix_cache_live_optional();
    return (moe_ok && gdp_ok && ops_ok && adk_ok && mqa_ok && pfx_ok) ? 0 : 1;
}
