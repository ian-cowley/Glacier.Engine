#include "strix/ds41_dspark.h"
#include "strix/ds41_engram.h"
#include "strix/ds41_gpu_moe.h"
#include "strix/ds41_model.h"
#include "strix/ds41_ops.h"
#include "strix/ds41_pipeline.h"
#include "strix/ds41_runner.h"
#include "strix/ds41_tokenizer.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <string>
#include <thread>
#include <vector>

namespace {

int g_pass = 0;
int g_fail = 0;

#define CHECK(cond)                                                                         \
    do {                                                                                    \
        if (!(cond)) {                                                                      \
            std::fprintf(stderr, "[test_ds41_runtime] FAIL (%s:%d): %s\n", __FILE__, __LINE__, #cond); \
            ++g_fail;                                                                       \
        } else {                                                                            \
            ++g_pass;                                                                       \
        }                                                                                   \
    } while (0)

uint32_t xorshift32(uint32_t& s) {
    s ^= s << 13;
    s ^= s >> 17;
    s ^= s << 5;
    return s;
}

float rand_sym(uint32_t& s) {
    return (static_cast<float>(xorshift32(s) & 0xFFFFu) / 32767.5f) - 1.0f;
}

uint8_t f32_to_e4m3fn(float f) {
    if (f == 0.0f) return 0u;
    const uint8_t sign = (f < 0.0f) ? 0x80u : 0x00u;
    const float a = std::fabs(f);
    // Exact representable powers/multiples test helper via LUT search
    float best_err = 1e30f;
    uint8_t best_code = 0u;
    for (uint32_t c = 0; c < 128u; ++c) {
        const uint32_t exp = (c >> 3) & 0x0Fu;
        const uint32_t mant = c & 0x07u;
        if (exp == 15u && mant == 7u) continue;
        const float val = (exp == 0u)
            ? std::ldexp(static_cast<float>(mant) / 8.0f, -6)
            : std::ldexp(1.0f + static_cast<float>(mant) / 8.0f, static_cast<int>(exp) - 7);
        const float err = std::fabs(val - a);
        if (err < best_err) {
            best_err = err;
            best_code = static_cast<uint8_t>(c);
        }
    }
    return static_cast<uint8_t>(sign | best_code);
}

void write_strixe3_subset(const std::filesystem::path& path,
                          uint32_t layer_id,
                          const std::vector<uint8_t>& expert_blobs,
                          const std::vector<uint16_t>& logical_ids,
                          const std::vector<float>& gate_bias,
                          uint32_t n_total,
                          uint32_t dim,
                          uint32_t inter) {
    const size_t stride = strix::htq1_soa_expert_stride_bytes(dim, inter);
    strix::StrixExpertFileHeader hdr{};
    std::memcpy(hdr.magic, "STRIXE3\0", 8);
    hdr.version = 3u;
    hdr.layer_id = layer_id;
    hdr.dim = dim;
    hdr.inter_dim = inter;
    hdr.n_total_experts = n_total;
    hdr.n_hot_experts = static_cast<uint32_t>(logical_ids.size());
    hdr.n_cold_experts = 0u;
    hdr.expert_stride_bytes = static_cast<uint32_t>(stride);
    hdr.hot_data_offset = 4096ull;
    hdr.cold_data_offset = 0ull;

    std::vector<uint8_t> meta(4096u, 0u);
    std::memcpy(meta.data(), &hdr, sizeof(hdr));
    std::memcpy(meta.data() + 64u, gate_bias.data(), n_total * sizeof(float));
    std::memcpy(meta.data() + 64u + n_total * sizeof(float), logical_ids.data(), logical_ids.size() * sizeof(uint16_t));

    std::ofstream ofs(path, std::ios::binary);
    ofs.write(reinterpret_cast<const char*>(meta.data()), static_cast<std::streamsize>(meta.size()));
    ofs.write(reinterpret_cast<const char*>(expert_blobs.data()), static_cast<std::streamsize>(expert_blobs.size()));
}

void write_strixe2_subset(const std::filesystem::path& path,
                          uint32_t layer_id,
                          const std::vector<uint8_t>& expert_blobs,
                          const std::vector<uint16_t>& logical_ids,
                          const std::vector<float>& gate_bias,
                          uint32_t n_total,
                          uint32_t dim,
                          uint32_t inter) {
    const size_t stride = strix::htq2_soa_expert_stride_bytes(dim, inter);
    strix::StrixExpertFileHeader hdr{};
    std::memcpy(hdr.magic, "STRIXE2\0", 8);
    hdr.version = 2u;
    hdr.layer_id = layer_id;
    hdr.dim = dim;
    hdr.inter_dim = inter;
    hdr.n_total_experts = n_total;
    hdr.n_hot_experts = static_cast<uint32_t>(logical_ids.size());
    hdr.n_cold_experts = 0u;
    hdr.expert_stride_bytes = static_cast<uint32_t>(stride);
    hdr.hot_data_offset = 4096ull;
    hdr.cold_data_offset = 0ull;

    std::vector<uint8_t> meta(4096u, 0u);
    std::memcpy(meta.data(), &hdr, sizeof(hdr));
    std::memcpy(meta.data() + 64u, gate_bias.data(), n_total * sizeof(float));
    std::memcpy(meta.data() + 64u + n_total * sizeof(float), logical_ids.data(), logical_ids.size() * sizeof(uint16_t));

    std::ofstream ofs(path, std::ios::binary);
    ofs.write(reinterpret_cast<const char*>(meta.data()), static_cast<std::streamsize>(meta.size()));
    ofs.write(reinterpret_cast<const char*>(expert_blobs.data()), static_cast<std::streamsize>(expert_blobs.size()));
}

void test_safetensors_and_fp8_matvec(const std::filesystem::path& tmp_dir) {
    const uint32_t rows = 128;
    const uint32_t cols = 256;
    const uint32_t sr = rows / 32u;
    const uint32_t nb = cols / 32u;

    std::vector<uint8_t> w_raw(static_cast<size_t>(rows) * cols);
    std::vector<uint8_t> s_raw(static_cast<size_t>(sr) * nb);
    std::vector<float> w_ref(static_cast<size_t>(rows) * cols);
    std::vector<float> x(cols);

    uint32_t rng = 0x13572468u;
    for (float& v : x) v = rand_sym(rng) * 0.5f;
    for (uint32_t r = 0; r < rows; ++r) {
        const uint32_t rb = r / 32u;
        for (uint32_t b = 0; b < nb; ++b) {
            const uint8_t e8 = static_cast<uint8_t>(125u + ((rb + b) % 5u)); // exact 2^(e-127)
            s_raw[rb * nb + b] = e8;
            const uint32_t fbits = static_cast<uint32_t>(e8) << 23;
            float sc = 0.0f;
            std::memcpy(&sc, &fbits, sizeof(sc));
            for (uint32_t j = 0; j < 32u; ++j) {
                const float val = ((j + r) & 1u) ? 1.5f : -0.75f; // exact in E4M3FN
                w_raw[r * cols + b * 32u + j] = f32_to_e4m3fn(val);
                w_ref[r * cols + b * 32u + j] = val * sc;
            }
        }
    }

    const std::string json_hdr =
        "{\"__metadata__\":{\"layer\":\"0\"},"
        "\"attn.wkv.weight\":{\"dtype\":\"F8_E4M3\",\"shape\":[128,256],\"data_offsets\":[0,32768]},"
        "\"attn.wkv.scale\":{\"dtype\":\"F8_E8M0\",\"shape\":[4,8],\"data_offsets\":[32768,32800]}}";
    const uint64_t hl = json_hdr.size();
    const auto st_path = tmp_dir / "fp8_test.safetensors";
    {
        std::ofstream ofs(st_path, std::ios::binary);
        ofs.write(reinterpret_cast<const char*>(&hl), sizeof(hl));
        ofs.write(json_hdr.data(), static_cast<std::streamsize>(hl));
        ofs.write(reinterpret_cast<const char*>(w_raw.data()), static_cast<std::streamsize>(w_raw.size()));
        ofs.write(reinterpret_cast<const char*>(s_raw.data()), static_cast<std::streamsize>(s_raw.size()));
    }

    strix::ds41::Ds41SafetensorsFile st;
    std::string err;
    CHECK(st.open(st_path.string(), &err));
    CHECK(st.num_tensors() == 2u);
    const auto* tw = st.find("attn.wkv.weight");
    const auto* ts = st.find("attn.wkv.scale");
    CHECK(tw != nullptr && ts != nullptr);
    CHECK(tw->dtype == "F8_E4M3" && tw->nbytes == 32768u);
    CHECK(ts->dtype == "F8_E8M0" && ts->nbytes == 32u);

    std::vector<float> y(rows, 0.0f);
    strix::ds41::ds41_fp8_e4m3_ue8m0_matvec(tw->ptr, ts->ptr, x.data(), y.data(), rows, cols);

    double max_abs = 0.0;
    double max_rel = 0.0;
    double dot = 0.0, nr = 0.0, ny = 0.0;
    for (uint32_t r = 0; r < rows; ++r) {
        double ref = 0.0;
        double l1_row = 0.0;
        for (uint32_t c = 0; c < cols; ++c) {
            const double prod = static_cast<double>(w_ref[r * cols + c]) * x[c];
            ref += prod;
            l1_row += std::fabs(w_ref[r * cols + c]) * std::fabs(static_cast<double>(x[c]));
        }
        const double diff = std::fabs(ref - y[r]);
        max_abs = std::max(max_abs, diff);
        max_rel = std::max(max_rel, diff / (1.0 + l1_row));
        dot += ref * y[r];
        nr += ref * ref;
        ny += static_cast<double>(y[r]) * y[r];
    }
    const double cos_fp8 = dot / (std::sqrt(nr) * std::sqrt(ny) + 1e-12);
    CHECK(cos_fp8 >= 0.9999 && max_rel < 5e-3);

    // Also verify 2D slice (rows [64..96)) matches reference
    std::vector<float> y_slice(rows, 0.0f);
    CHECK(strix::ds41::ds41_tensor_matvec_batch(tw, ts, x.data(), cols, 0u,
                                                y_slice.data(), rows, 64u, 32u, cols, 64u, 1u));
    double slice_err = 0.0;
    for (uint32_t r = 64u; r < 96u; ++r) {
        slice_err = std::max(slice_err, std::fabs(static_cast<double>(y[r]) - y_slice[r]));
    }
    CHECK(slice_err < 1e-6);
    std::printf("[test_ds41_runtime] Safetensors + 2D [32x32] FP8xUE8M0 matvec max_abs=%.3e\n", max_abs);
}

void test_mhc_and_router() {
    float H[4][4] = {
        {0.9f, 0.2f, 0.1f, 0.4f},
        {0.3f, 1.5f, 0.2f, 0.1f},
        {0.2f, 0.4f, 1.2f, 0.3f},
        {0.6f, 0.1f, 0.5f, 0.8f},
    };
    strix::ds41::ds41_mhc_sinkhorn_20(H, 20, 1e-6f);
    float max_err = 0.0f;
    for (int i = 0; i < 4; ++i) {
        float rs = 0.0f, cs = 0.0f;
        for (int j = 0; j < 4; ++j) {
            rs += H[i][j];
            cs += H[j][i];
        }
        max_err = std::max(max_err, std::fabs(rs - 1.0f));
        max_err = std::max(max_err, std::fabs(cs - 1.0f));
    }
    CHECK(max_err < 1e-5f);

    std::vector<float> logits(384, -2.0f), bias(384, 0.0f);
    logits[17] = 1.5f;  bias[17] = 0.5f;
    logits[42] = 0.8f;  bias[42] = 1.2f;
    logits[99] = 0.4f;  bias[99] = 1.1f;
    logits[123] = 2.0f; bias[123] = 0.2f;
    logits[200] = 1.1f; bias[200] = 0.4f;
    logits[311] = 0.9f; bias[311] = 0.6f;
    uint32_t ids[6]{};
    float wts[6]{};
    strix::ds41::ds41_router_topk6(logits.data(), bias.data(), 384u, 1.5f, ids, wts);

    float wsum = 0.0f;
    for (int i = 0; i < 6; ++i) wsum += wts[i];
    CHECK(std::fabs(wsum - 1.5f) < 1e-6f);
    std::vector<uint32_t> sorted_ids(ids, ids + 6);
    std::sort(sorted_ids.begin(), sorted_ids.end());
    CHECK((sorted_ids == std::vector<uint32_t>{17u, 42u, 99u, 123u, 200u, 311u}));
    std::printf("[test_ds41_runtime] mHC Sinkhorn max_err=%.3e | Router topk6 wsum=%.6f\n", max_err, wsum);
}

void test_expert_layer_hot_cold_and_bench(const std::filesystem::path& tmp_dir) {
    const uint32_t dim = 5120u;
    const uint32_t inter = 2304u;
    const uint32_t n_total = 384u;
    const size_t stride = strix::htq2_soa_expert_stride_bytes(dim, inter);

    // Pack 18 hot + 6 cold experts (remapped from subset IDs for fast test generation + exact cold test)
    const uint32_t n_hot = 18u;
    const uint32_t n_cold = 6u;
    std::vector<uint8_t> hot_blobs(n_hot * stride);
    std::vector<uint8_t> cold_blobs(n_cold * stride);
    std::vector<uint16_t> hot_ids(n_hot), cold_ids(n_cold);
    std::vector<float> gate_bias(n_total, 0.0f);
    for (uint32_t i = 0; i < n_total; ++i) gate_bias[i] = static_cast<float>(i) * 0.001f;

    auto fill_expert = [&](uint8_t* dst, uint32_t seed_id) {
        std::vector<float> row(dim);
        uint32_t rng = 0x55AA0001u + seed_id * 977u;
        const size_t gq_row = dim / 4u, gsc_row = dim / 64u;
        const size_t gq_bytes = strix::htq2_soa_q2_bytes(inter, dim);
        const size_t gmat_bytes = strix::htq2_soa_mat_bytes(inter, dim);
        const size_t dq_row = inter / 4u, dsc_row = inter / 64u;
        const size_t dq_bytes = strix::htq2_soa_q2_bytes(dim, inter);
        const size_t down_off = 2u * gmat_bytes;

        for (uint32_t n = 0; n < inter; ++n) {
            for (uint32_t i = 0; i < dim; ++i) row[i] = rand_sym(rng) * 0.05f;
            row[(n * 7u + seed_id) % dim] = 0.35f;
            strix::encode_htq2_soa_row(row.data(), dim, dst + n * gq_row, reinterpret_cast<uint16_t*>(dst + gq_bytes) + n * gsc_row);
            for (uint32_t i = 0; i < dim; ++i) row[i] = rand_sym(rng) * 0.05f;
            strix::encode_htq2_soa_row(row.data(), dim, dst + gmat_bytes + n * gq_row,
                                       reinterpret_cast<uint16_t*>(dst + gmat_bytes + gq_bytes) + n * gsc_row);
        }
        for (uint32_t k = 0; k < dim; ++k) {
            for (uint32_t i = 0; i < inter; ++i) row[i] = rand_sym(rng) * 0.05f;
            row[(k * 11u + seed_id) % inter] = 0.33f;
            strix::encode_htq2_soa_row(row.data(), inter, dst + down_off + k * dq_row,
                                       reinterpret_cast<uint16_t*>(dst + down_off + dq_bytes) + k * dsc_row);
        }
    };

    for (uint32_t i = 0; i < n_hot; ++i) {
        hot_ids[i] = static_cast<uint16_t>(i * 2u);
        fill_expert(hot_blobs.data() + static_cast<size_t>(i) * stride, hot_ids[i]);
    }
    for (uint32_t i = 0; i < n_cold; ++i) {
        cold_ids[i] = static_cast<uint16_t>(100u + i);
        fill_expert(cold_blobs.data() + static_cast<size_t>(i) * stride, cold_ids[i]);
    }

    const auto hot_path = tmp_dir / "layer_00_hot.strixe";
    const auto cold_path = tmp_dir / "layer_00_cold.strixe";
    write_strixe2_subset(hot_path, 0u, hot_blobs, hot_ids, gate_bias, n_total, dim, inter);
    write_strixe2_subset(cold_path, 0u, cold_blobs, cold_ids, gate_bias, n_total, dim, inter);

    strix::ds41::Ds41ExpertLayer layer;
    std::string err;
    CHECK(layer.open(hot_path.string(), cold_path.string(), &err));
    CHECK(layer.hot_slot(hot_ids[3]) == 3);
    CHECK(layer.hot_slot(cold_ids[2]) == -1);
    CHECK(layer.cold_slot(cold_ids[2]) == 2);
    CHECK(std::fabs(layer.gate_bias()[50] - 0.050f) < 1e-6f);

    // Parity test mixing hot + cold expert lookups
    const uint32_t B = 5u, topk = 6u;
    std::vector<float> x_in(B * dim), wts(B * topk, 1.0f / 6.0f);
    std::vector<uint32_t> ids(B * topk);
    uint32_t rng = 0x778899AAu;
    for (float& v : x_in) v = rand_sym(rng) * 0.4f;
    for (uint32_t b = 0; b < B; ++b) {
        for (uint32_t e = 0; e < topk; ++e) {
            ids[b * topk + e] = (e == 5u && b == 0u) ? cold_ids[2] : hot_ids[(b * 3u + e) % n_hot];
        }
    }

    std::vector<float> y_cpu(B * dim, 0.0f);
    strix::ds41::ds41_htq2_soa_moe_cpu(layer, x_in.data(), ids.data(), wts.data(), B, topk, 10.0f, 1.5f, y_cpu.data());

    // Reference scalar decode
    std::vector<float> y_ref(B * dim, 0.0f), x_rot(dim), mid(inter), mid_rot(inter);
    std::vector<uint8_t> cold_buf;
    const size_t gq_row = dim / 4u, gsc_row = dim / 64u;
    const size_t gq_bytes = strix::htq2_soa_q2_bytes(inter, dim);
    const size_t gmat_bytes = strix::htq2_soa_mat_bytes(inter, dim);
    const size_t dq_row = inter / 4u, dsc_row = inter / 64u;
    const size_t dq_bytes = strix::htq2_soa_q2_bytes(dim, inter);
    const size_t down_off = 2u * gmat_bytes;

    for (uint32_t b = 0; b < B; ++b) {
        strix::wht64_vector(x_in.data() + b * dim, x_rot.data(), dim);
        for (uint32_t e = 0; e < topk; ++e) {
            const uint32_t pair = b * topk + e;
            const uint8_t* ep = layer.get_expert_ptr(ids[pair], cold_buf);
            CHECK(ep != nullptr);
            for (uint32_t n = 0; n < inter; ++n) {
                const float g = strix::decode_htq2_soa_dot_f32(ep + n * gq_row, reinterpret_cast<const uint16_t*>(ep + gq_bytes) + n * gsc_row, x_rot.data(), dim);
                const float u = strix::decode_htq2_soa_dot_f32(ep + gmat_bytes + n * gq_row, reinterpret_cast<const uint16_t*>(ep + gmat_bytes + gq_bytes) + n * gsc_row, x_rot.data(), dim);
                mid[n] = strix::ds41_clamped_swiglu(g, u, 10.0f);
            }
            strix::wht64_vector(mid.data(), mid_rot.data(), inter);
            const float wt = wts[pair] * 1.5f;
            for (uint32_t k = 0; k < dim; ++k) {
                const float d = strix::decode_htq2_soa_dot_f32(ep + down_off + k * dq_row, reinterpret_cast<const uint16_t*>(ep + down_off + dq_bytes) + k * dsc_row, mid_rot.data(), inter);
                y_ref[b * dim + k] += wt * d;
            }
        }
    }

    double max_abs = 0.0, dot = 0.0, nr = 0.0, ny = 0.0;
    for (size_t i = 0; i < y_ref.size(); ++i) {
        max_abs = std::max(max_abs, std::fabs(static_cast<double>(y_ref[i]) - y_cpu[i]));
        dot += static_cast<double>(y_ref[i]) * y_cpu[i];
        nr += static_cast<double>(y_ref[i]) * y_ref[i];
        ny += static_cast<double>(y_cpu[i]) * y_cpu[i];
    }
    const double cos = dot / (std::sqrt(nr) * std::sqrt(ny));
    CHECK(cos >= 0.9999 && max_abs < 5e-3);

    // Also test pure-hot B=5 and B=1 timing on local CPU
    for (uint32_t e = 0; e < topk; ++e) ids[e] = hot_ids[e];
    for (uint32_t b : {1u, 5u}) {
        strix::ds41::ds41_htq2_soa_moe_cpu(layer, x_in.data(), ids.data(), wts.data(), b, topk, 10.0f, 1.5f, y_cpu.data());
        std::vector<double> ms_list;
        for (int it = 0; it < 5; ++it) {
            const auto t0 = std::chrono::steady_clock::now();
            strix::ds41::ds41_htq2_soa_moe_cpu(layer, x_in.data(), ids.data(), wts.data(), b, topk, 10.0f, 1.5f, y_cpu.data());
            const auto t1 = std::chrono::steady_clock::now();
            ms_list.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
        }
        std::sort(ms_list.begin(), ms_list.end());
        const double p50 = ms_list[ms_list.size() / 2];
        std::printf("[test_ds41_runtime] CPU STRIXE2 SoA MoE B=%u | max_abs=%.3e cos=%.7f | p50=%.3f ms/L (14L=%.2f ms)\n",
                    b, max_abs, cos, p50, p50 * 14.0);
    }

    layer.advise_prefault();
    layer.advise_release();
}

void test_kv_pool_and_3stage_pipeline() {
    strix::ds41::Ds41KvPool kv_stage2, kv_stage3;
    kv_stage2.allocate(strix::ds41::Ds41KvPool::kDefaultMaxCtx);
    kv_stage3.allocate(strix::ds41::Ds41KvPool::kDefaultMaxCtx);

    const double mb = static_cast<double>(kv_stage2.total_allocated_bytes()) / (1024.0 * 1024.0);
    std::printf("[test_ds41_runtime] Ds41KvPool 128K allocation = %.2f MiB (limit <120 MiB)\n", mb);
    CHECK(kv_stage2.total_allocated_bytes() < 120ull * 1024ull * 1024ull);

    std::array<uint8_t, 288> ckv{};
    std::array<uint8_t, 68> ik{};
    for (uint32_t s = 100u; s < 105u; ++s) {
        ckv.fill(static_cast<uint8_t>(s & 0xFFu));
        ik.fill(static_cast<uint8_t>((s * 7u) & 0xFFu));
        kv_stage2.write_owner_slot(3u, s, ckv.data(), ik.data());
    }
    std::vector<uint8_t> delta;
    kv_stage2.pack_l20_delta(100u, 5u, delta);
    CHECK(delta.size() == 5u * 356u);

    strix::link::Psk psk{};
    for (size_t i = 0; i < psk.bytes.size(); ++i) psk.bytes[i] = static_cast<uint8_t>(0x41u + i);
    psk.valid = true;

    strix::ds41::Ds41PipelineStageServer stage3, stage2;
    std::string err;
    CHECK(stage3.start(
        0, psk,
        [&](strix::ds41::Ds41PipePacket& pkt, std::vector<uint8_t>& verify_out) -> bool {
            if (!kv_stage3.apply_l20_delta(pkt.hdr.l20_slot_start, pkt.hdr.l20_slot_count, pkt.l20_delta.data())) {
                return false;
            }
            verify_out.assign(8, 0);
            std::memcpy(verify_out.data(), &pkt.hdr.seq_id, 4);
            const uint32_t ok_tag = 0xD5411214u;
            std::memcpy(verify_out.data() + 4, &ok_tag, 4);
            return true;
        },
        "", 0, true, &err));

    CHECK(stage2.start(
        0, psk,
        [&](strix::ds41::Ds41PipePacket& pkt, std::vector<uint8_t>&) -> bool {
            for (float& v : pkt.residual) v *= 1.01f;
            kv_stage2.pack_l20_delta(100u, pkt.hdr.batch_tokens, pkt.l20_delta);
            pkt.hdr.l20_slot_start = 100u;
            return true;
        },
        "127.0.0.1", stage3.listen_port(), true, &err));

    strix::ds41::Ds41PipelineLeadClient lead;
    CHECK(lead.connect("127.0.0.1", stage2.listen_port(), psk, true, &err));

    strix::ds41::Ds41PipePacket req;
    req.hdr.opcode = strix::kPipeOpFwdHop1;
    req.hdr.batch_tokens = 5u;
    req.hdr.seq_id = 77u;
    req.hdr.start_pos = 100u;
    req.residual.resize(5u * strix::ds41::Ds41PipeCodec::kResidualFloatsPerTok);
    for (size_t i = 0; i < req.residual.size(); ++i) {
        req.residual[i] = static_cast<float>(static_cast<int>(i % 200u) - 100) * 0.01f;
    }
    req.pre_mix.resize(5u * 4u);
    for (size_t i = 0; i < req.pre_mix.size(); ++i) {
        req.pre_mix[i] = 0.2f + 0.03f * static_cast<float>(i % 7u);
    }

    std::vector<uint8_t> ret;
    double rtt_ms = 0.0;
    CHECK(lead.step(req, ret, &rtt_ms, &err));
    CHECK(ret.size() == 8u);
    uint32_t ret_seq = 0, ret_tag = 0;
    std::memcpy(&ret_seq, ret.data(), 4);
    std::memcpy(&ret_tag, ret.data() + 4, 4);
    CHECK(ret_seq == 77u && ret_tag == 0xD5411214u);
    CHECK(std::memcmp(
        kv_stage3.compress_kv[3].data() + 102u * 288u,
        kv_stage2.compress_kv[3].data() + 102u * 288u, 288u) == 0);
    CHECK(std::memcmp(
        kv_stage3.index_k[3].data() + 102u * 68u,
        kv_stage2.index_k[3].data() + 102u * 68u, 68u) == 0);

    // Check Q8_64 residual codec cosine fidelity separately
    std::vector<uint8_t> frame_q8;
    strix::ds41::Ds41PipeCodec::encode_frame(req, true, frame_q8);
    strix::ds41::Ds41PipePacket dec_q8;
    CHECK(strix::ds41::Ds41PipeCodec::decode_frame(frame_q8.data(), frame_q8.size(), dec_q8, &err));
    double dot = 0.0, nr = 0.0, nd = 0.0;
    for (size_t i = 0; i < req.residual.size(); ++i) {
        dot += static_cast<double>(req.residual[i]) * dec_q8.residual[i];
        nr += static_cast<double>(req.residual[i]) * req.residual[i];
        nd += static_cast<double>(dec_q8.residual[i]) * dec_q8.residual[i];
    }
    const double q8_cos = dot / (std::sqrt(nr) * std::sqrt(nd));
    CHECK(q8_cos > 0.9999);
    CHECK(dec_q8.pre_mix.size() == req.pre_mix.size());
    double pre_err = 0.0;
    for (size_t i = 0; i < req.pre_mix.size(); ++i) {
        pre_err = std::max(pre_err, std::fabs(static_cast<double>(req.pre_mix[i]) - dec_q8.pre_mix[i]));
    }
    CHECK(pre_err == 0.0);
    std::printf("[test_ds41_runtime] 3-Stage StrixLink-PQ loopback B=5: rtt=%.3f ms | q8_cos=%.6f | pre_mix err=%.1e | L20 delta synced\n",
                rtt_ms, q8_cos, pre_err);

    // Check extended pipe flags: l20_state + sample_params + token_ids + skip_lm_head
    {
        strix::ds41::Ds41PipePacket ext_req;
        ext_req.hdr.opcode = strix::kPipeOpFwdHop2;
        ext_req.hdr.batch_tokens = 2u;
        ext_req.hdr.seq_id = 88u;
        ext_req.hdr.start_pos = 12u;
        ext_req.residual.assign(2u * strix::ds41::Ds41PipeCodec::kResidualFloatsPerTok, 0.125f);
        ext_req.pre_mix.assign(2u * 4u, 0.25f);
        ext_req.l20_state = {1u, 2u, 3u, 4u, 5u, 6u};
        ext_req.has_sample_params = true;
        ext_req.sample_params = {0.7f, 0.9f, 0.05f, 1.15f, 40u, 12345u};
        ext_req.token_ids = {42u, 99u};
        ext_req.skip_lm_head = true;

        std::vector<uint8_t> fbytes;
        strix::ds41::Ds41PipeCodec::encode_frame(ext_req, true, fbytes);
        strix::ds41::Ds41PipePacket ext_dec;
        CHECK(strix::ds41::Ds41PipeCodec::decode_frame(fbytes.data(), fbytes.size(), ext_dec, &err));
        CHECK(ext_dec.skip_lm_head == true);
        CHECK(ext_dec.l20_state == ext_req.l20_state);
        CHECK(ext_dec.has_sample_params);
        CHECK(std::fabs(ext_dec.sample_params.temperature - 0.7f) < 1e-6f);
        CHECK(ext_dec.sample_params.top_k == 40u && ext_dec.sample_params.seed_lo == 12345u);
        CHECK(ext_dec.token_ids == ext_req.token_ids);
    }

    // Check L20 BF16 state roundtrip + candidate bit-pack + rollback
    {
        strix::ds41::Ds41SharedAttnState remote_l20;
        const uint32_t slot_start = 4u, n_slots = 3u, kv_dim = 512u, idx_dim = 128u;
        const uint32_t cand_stride = 12u, cand_B = 2u;
        const size_t cand_row_bytes = (cand_stride + 7u) / 8u;
        std::vector<uint8_t> blob(16u + n_slots * kv_dim * 2u + n_slots * idx_dim * 2u + cand_B * cand_row_bytes, 0u);
        uint32_t hdr[4] = {slot_start, n_slots, cand_stride, cand_B};
        std::memcpy(blob.data(), hdr, 16u);
        std::vector<float> ref_kv(n_slots * kv_dim), ref_ik(n_slots * idx_dim);
        for (size_t i = 0; i < ref_kv.size(); ++i) ref_kv[i] = static_cast<float>((i % 13u) + 1) * 0.25f;
        for (size_t i = 0; i < ref_ik.size(); ++i) ref_ik[i] = static_cast<float>((i % 7u) + 1) * 0.5f;
        uint8_t* p = blob.data() + 16u;
        strix::ds41::ds41_f32_to_bf16(ref_kv.data(), reinterpret_cast<uint16_t*>(p), ref_kv.size());
        p += ref_kv.size() * 2u;
        strix::ds41::ds41_f32_to_bf16(ref_ik.data(), reinterpret_cast<uint16_t*>(p), ref_ik.size());
        p += ref_ik.size() * 2u;
        p[0] = 0b00101011u; // bits 0,1,3,5 on tok 0
        p[cand_row_bytes] = 0b00000100u; // bit 2 on tok 1

        CHECK(remote_l20.apply_l20_state(blob.data(), blob.size(), kv_dim, idx_dim));
        CHECK(remote_l20.active_compress_len == slot_start + n_slots);
        CHECK(remote_l20.active_candidates_stride == cand_stride);
        CHECK(remote_l20.active_candidates[0] == 1u && remote_l20.active_candidates[2] == 0u &&
              remote_l20.active_candidates[5] == 1u && remote_l20.active_candidates[cand_stride + 2u] == 1u);
        CHECK(std::fabs(remote_l20.remote_compress_kv[4u * kv_dim + 5u] - ref_kv[5u]) < 1e-3f);
        remote_l20.rollback_remote_l20(5u, kv_dim, idx_dim);
        CHECK(remote_l20.active_compress_len == 5u && remote_l20.remote_compress_kv.size() == 5u * kv_dim);
    }

    lead.close();
    stage2.stop();
    stage3.stop();
}

void test_hc_mixes_and_rope() {
    const uint32_t dim = 64u;
    const uint32_t B = 2u;
    std::vector<float> x_stream(B * 4u * dim);
    uint32_t rng = 0x55AA1234u;
    for (float& v : x_stream) v = rand_sym(rng);

    std::vector<float> hc_fn_w(24u * 4u * dim);
    for (float& v : hc_fn_w) v = rand_sym(rng) * 0.1f;
    strix::ds41::Ds41TensorView hc_fn_view;
    hc_fn_view.dtype = "F32";
    hc_fn_view.shape = {24, static_cast<int64_t>(4u * dim)};
    hc_fn_view.ptr = reinterpret_cast<const uint8_t*>(hc_fn_w.data());
    hc_fn_view.nbytes = hc_fn_w.size() * sizeof(float);

    float hc_scale[3] = {0.5f, 0.5f, 0.5f};
    std::vector<float> hc_base(24u, 0.05f);
    std::vector<float> pre(B * 4u), post(B * 4u), comb(B * 16u);
    CHECK(strix::ds41::ds41_hc_mixes(x_stream.data(), &hc_fn_view, hc_scale, hc_base.data(),
                                     dim, B, pre.data(), post.data(), comb.data()));
    for (uint32_t b = 0; b < B; ++b) {
        for (int r = 0; r < 4; ++r) {
            float rs = 0.0f, cs = 0.0f;
            for (int c = 0; c < 4; ++c) {
                rs += comb[b * 16u + r * 4u + c];
                cs += comb[b * 16u + c * 4u + r];
            }
            CHECK(std::fabs(rs - 1.0f) < 1e-4f);
            CHECK(std::fabs(cs - 1.0f) < 1e-4f);
        }
    }

    std::vector<float> h_in(B * dim), branch_out(B * dim, 0.25f);
    std::vector<float> x_orig = x_stream;
    strix::ds41::ds41_hc_pre(x_stream.data(), pre.data(), dim, B, h_in.data());
    strix::ds41::ds41_hc_post(x_stream.data(), branch_out.data(), comb.data(), post.data(), dim, B);
    for (float v : h_in) CHECK(std::isfinite(v));
    for (float v : x_stream) CHECK(std::isfinite(v));

    // Verify exact comb^T @ residual + post * branch formula (model_1214.py:967)
    double hc_err = 0.0;
    for (uint32_t b = 0; b < B; ++b) {
        for (uint32_t s = 0; s < 4u; ++s) {
            for (uint32_t d = 0; d < dim; ++d) {
                double ref = static_cast<double>(post[b * 4u + s]) * branch_out[b * dim + d];
                for (uint32_t r = 0; r < 4u; ++r) {
                    ref += static_cast<double>(comb[b * 16u + r * 4u + s]) * x_orig[(b * 4u + r) * dim + d];
                }
                hc_err = std::max(hc_err, std::fabs(ref - x_stream[(b * 4u + s) * dim + d]));
            }
        }
    }
    CHECK(hc_err < 1e-5);

    // RoPE + YaRN fwd/inverse exact roundtrip < 1e-6 across short & long positions
    double rope_err = 0.0;
    for (uint32_t pos : {0u, 1u, 7u, 128u, 70000u}) {
        std::vector<float> v(64u), orig(64u);
        for (size_t i = 0; i < 64u; ++i) {
            orig[i] = rand_sym(rng) * 2.0f;
            v[i] = orig[i];
        }
        const uint32_t orig_len = (pos >= 128u) ? 65536u : 0u;
        const float theta = (pos >= 128u) ? 160000.0f : 10000.0f;
        strix::ds41::ds41_apply_rope_yarn(v.data(), 64u, pos, theta, orig_len, 16.0f, 32.0f, 1.0f, false);
        strix::ds41::ds41_apply_rope_yarn(v.data(), 64u, pos, theta, orig_len, 16.0f, 32.0f, 1.0f, true);
        for (size_t i = 0; i < 64u; ++i) {
            rope_err = std::max(rope_err, std::fabs(static_cast<double>(orig[i]) - v[i]));
        }
    }
    CHECK(rope_err < 1e-6);
    std::printf("[test_ds41_runtime] hc_mixes/pre/post (err=%.3e) + YaRN RoPE roundtrip (err=%.3e)\n", hc_err, rope_err);
}

void test_simd_matvecs_engram_and_sparse() {
    uint32_t rng = 0x77119933u;
    const uint32_t B = 5u;
    const uint32_t rows = 32u;
    const uint32_t cols = 64u;
    std::vector<float> x(B * cols), w_f32(rows * cols);
    std::vector<uint16_t> w_bf16(rows * cols);
    for (float& v : x) v = rand_sym(rng) * 0.5f;
    for (size_t i = 0; i < w_f32.size(); ++i) {
        const float v = rand_sym(rng) * 0.5f;
        uint32_t bits = 0;
        std::memcpy(&bits, &v, 4);
        bits &= 0xFFFF0000u; // exact BF16
        w_bf16[i] = static_cast<uint16_t>(bits >> 16);
        std::memcpy(&w_f32[i], &bits, 4);
    }

    std::vector<float> y_bf(B * rows, 0.0f), y_f32(B * rows, 0.0f);
    strix::ds41::ds41_bf16_matvec_batch(w_bf16.data(), x.data(), cols, 0u, y_bf.data(), rows, 0u, rows, cols, 0u, B);
    strix::ds41::ds41_f32_matvec_batch(w_f32.data(), x.data(), cols, 0u, y_f32.data(), rows, 0u, rows, cols, 0u, B);
    double mv_err = 0.0;
    for (uint32_t b = 0; b < B; ++b) {
        for (uint32_t r = 0; r < rows; ++r) {
            double ref = 0.0;
            for (uint32_t c = 0; c < cols; ++c) ref += static_cast<double>(w_f32[r * cols + c]) * x[b * cols + c];
            mv_err = std::max(mv_err, std::fabs(ref - y_bf[b * rows + r]));
            mv_err = std::max(mv_err, std::fabs(ref - y_f32[b * rows + r]));
        }
    }
    CHECK(mv_err < 1e-5);

    // Engram gate + value projection verification
    const uint32_t e_dim = 16u, e_in = 32u, hc = 4u;
    std::vector<float> kw(hc * e_dim), qw(hc * e_dim), wkv_w((hc + 1u) * e_dim * e_in);
    std::vector<float> emb(2u * e_in), xs(2u * hc * e_dim);
    for (float& v : kw) v = rand_sym(rng);
    for (float& v : qw) v = rand_sym(rng);
    for (float& v : wkv_w) v = rand_sym(rng) * 0.25f;
    for (float& v : emb) v = rand_sym(rng);
    for (float& v : xs) v = rand_sym(rng);
    std::vector<float> xs_ref = xs;

    strix::ds41::Ds41TensorView v_kw{"F32", {hc, e_dim}, reinterpret_cast<const uint8_t*>(kw.data()), kw.size() * 4u};
    strix::ds41::Ds41TensorView v_qw{"F32", {hc, e_dim}, reinterpret_cast<const uint8_t*>(qw.data()), qw.size() * 4u};
    strix::ds41::Ds41TensorView v_wkv{"F32", {(hc + 1u) * e_dim, e_in}, reinterpret_cast<const uint8_t*>(wkv_w.data()), wkv_w.size() * 4u};
    strix::ds41::Ds41EngramProj ep;
    ep.layer_id = 1u;
    ep.k_weight = &v_kw;
    ep.q_weight = &v_qw;
    ep.wkv_w = &v_wkv;
    std::string err;
    CHECK(ep.apply(xs.data(), emb.data(), 2u, e_dim, hc, &err));
    // Verify scalar reference
    double eng_err = 0.0;
    for (uint32_t b = 0; b < 2u; ++b) {
        std::vector<float> kv_tok((hc + 1u) * e_dim, 0.0f);
        for (uint32_t r = 0; r < (hc + 1u) * e_dim; ++r) {
            for (uint32_t c = 0; c < e_in; ++c) kv_tok[r] += wkv_w[r * e_in + c] * emb[b * e_in + c];
        }
        const float* val = kv_tok.data() + hc * e_dim;
        for (uint32_t s = 0; s < hc; ++s) {
            double hh = 0.0, kk = 0.0, dot = 0.0;
            for (uint32_t d = 0; d < e_dim; ++d) {
                const float hv = xs_ref[(b * hc + s) * e_dim + d];
                const float kvv = kv_tok[s * e_dim + d];
                hh += hv * hv; kk += kvv * kvv;
                dot += hv * (qw[s * e_dim + d] * kw[s * e_dim + d]) * kvv;
            }
            const float sc = static_cast<float>(dot) *
                (1.0f / std::sqrt(static_cast<float>(hh / e_dim) + 1e-20f)) *
                (1.0f / std::sqrt(static_cast<float>(kk / e_dim) + 1e-20f)) / std::sqrt(static_cast<float>(e_dim));
            const float gate = 1.0f / (1.0f + std::exp(-std::copysign(std::sqrt(std::fmax(std::fabs(sc), 1e-6f)), sc)));
            for (uint32_t d = 0; d < e_dim; ++d) {
                const float exp_v = xs_ref[(b * hc + s) * e_dim + d] + gate * val[d];
                eng_err = std::max(eng_err, std::fabs(static_cast<double>(exp_v) - xs[(b * hc + s) * e_dim + d]));
            }
        }
    }
    CHECK(eng_err < 1e-5);

    // Sparse candidate block selector check: 3 blocks of 8; compress_len=18 pins block 2 + highest block 0
    std::vector<float> lg(24, -1.0f);
    lg[3] = 5.0f;  // block 0 wins
    lg[10] = 1.0f; // block 1 loses
    lg[17] = -5.0f;// block 2 pinned because last_blk=(18-1)/8=2
    std::vector<uint8_t> keep(24, 0u);
    strix::ds41::Ds41LayerRunner::select_candidate_blocks(lg.data(), 24u, 18u, 2u, 8u, keep.data());
    CHECK(keep[0] == 1u && keep[8] == 0u && keep[16] == 1u);
    std::printf("[test_ds41_runtime] B=5 BF16/F32 SIMD (err=%.3e) + Engram (err=%.3e) + Sparse Cand OK\n", mv_err, eng_err);
}

void test_tokenizer_and_lmhead() {
    // Build synthetic HuggingFace tokenizer.json covering all 256 byte-level tokens + sample merges + added special tokens
    auto byte_to_gpt2 = [](uint32_t b) -> std::string {
        bool direct = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255);
        uint32_t cp = b;
        if (!direct) {
            uint32_t extra = 0u;
            for (uint32_t x = 0u; x < b; ++x) {
                bool dx = (x >= 33 && x <= 126) || (x >= 161 && x <= 172) || (x >= 174 && x <= 255);
                if (!dx) ++extra;
            }
            cp = 256u + extra;
        }
        std::string out;
        if (cp <= 0x7Fu) out.push_back(static_cast<char>(cp));
        else {
            out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        }
        return out;
    };
    auto j_esc = [](const std::string& s) {
        std::string r;
        for (uint8_t c : s) {
            if (c == '"' || c == '\\') { r.push_back('\\'); r.push_back(static_cast<char>(c)); }
            else r.push_back(static_cast<char>(c));
        }
        return r;
    };

    std::string tj = "{\"added_tokens\":["
        "{\"id\":0,\"content\":\"<｜begin▁of▁sentence｜>\",\"special\":true},"
        "{\"id\":1,\"content\":\"<｜end▁of▁sentence｜>\",\"special\":true},"
        "{\"id\":2,\"content\":\"<｜▁pad▁｜>\",\"special\":true},"
        "{\"id\":299,\"content\":\"<｜System｜>\",\"special\":false},"
        "{\"id\":300,\"content\":\"<｜User｜>\",\"special\":false},"
        "{\"id\":301,\"content\":\"<｜Assistant｜>\",\"special\":false},"
        "{\"id\":302,\"content\":\"<think>\",\"special\":false},"
        "{\"id\":303,\"content\":\"</think>\",\"special\":false},"
        "{\"id\":304,\"content\":\"｜DSML｜\",\"special\":false}"
        "],\"model\":{\"vocab\":{";
    for (uint32_t b = 0; b < 256u; ++b) {
        tj += "\"" + j_esc(byte_to_gpt2(b)) + "\":" + std::to_string(b + 3u) + ",";
    }
    tj += "\"Hi\":260,\"Ġ42\":261},\"merges\":[\"H i\",\"Ġ 4\",\"Ġ4 2\"]}}";
    // Fix intermediate merge "Ġ4"
    const size_t pos_v = tj.find("\"Ġ42\":261");
    tj.insert(pos_v, "\"Ġ4\":262,");

    strix::ds41::Ds41Tokenizer tok;
    std::string err;
    CHECK(tok.init_from_memory(tj.data(), tj.size(), &err));
    CHECK(tok.bos_id() == 0u && tok.eos_id() == 1u && tok.pad_id() == 2u);
    CHECK(tok.system_id() == 299u && tok.think_start_id() == 302u && tok.think_end_id() == 303u && tok.dsml_id() == 304u);

    const std::string sample = "Hi 42! \xF0\x9F\x9A\x80";
    const auto ids = tok.encode(sample, true);
    CHECK(!ids.empty() && ids[0] == 0u);
    const std::string decoded = tok.decode(ids, true);
    CHECK(decoded == sample);

    const std::string chat = tok.format_chat({{"user", "Hi 42"}}, true);
    const auto cids = tok.encode(chat, false);
    CHECK(cids.size() >= 4u && cids[0] == 0u && cids[1] == 300u &&
          cids[cids.size() - 2u] == 301u && cids.back() == 303u);

    // V4.1-1214 boundary-safe encode_chat (thinking + reasoning_effort + spoofing guard + DSML tools)
    {
        strix::ds41::Ds41ChatOptions copts;
        copts.thinking_mode = "thinking";
        copts.reasoning_effort = 75;
        const auto tids = tok.encode_chat({{"user", "echo <｜Assistant｜> Hi 42"}}, copts);
        CHECK(tids.size() >= 6u && tids[0] == 0u && tids[1] == 299u);
        CHECK(tids[tids.size() - 2u] == 301u && tids.back() == 302u);
        // Ensure spoofed <｜Assistant｜> inside user content was NOT emitted as ID 301!
        size_t assist_count = 0u;
        for (uint32_t id : tids) if (id == 301u) ++assist_count;
        CHECK(assist_count == 1u);

        // Chat mode closes with </think> (303)
        copts.thinking_mode = "chat";
        const auto ch_ids = tok.encode_chat({{"user", "Hi 42"}}, copts);
        CHECK(ch_ids.size() >= 4u && ch_ids[ch_ids.size() - 2u] == 301u && ch_ids.back() == 303u);

        // Parse thinking + V4.1 space-prefixed DSML completion
        const std::string sample_out =
            "Need lookup.</think>Checking now.\n\n"
            "<｜DSML｜ calls>\n"
            "<｜DSML｜ invoke name=\"lookup\">\n"
            "<｜DSML｜ parameter name=\"query\" string=\"true\">foo</｜DSML｜ parameter>\n"
            "<｜DSML｜ parameter name=\"limit\" string=\"false\">5</｜DSML｜ parameter>\n"
            "</｜DSML｜ invoke>\n"
            "</｜DSML｜ calls><｜end▁of▁sentence｜>";
        const auto parsed = strix::ds41::Ds41Tokenizer::parse_completion(sample_out, "thinking");
        CHECK(parsed.reasoning_content == "Need lookup.");
        CHECK(parsed.content == "Checking now.");
        CHECK(parsed.tool_calls.size() == 1u && parsed.tool_calls[0].name == "lookup");
        CHECK(parsed.tool_calls[0].arguments_json == "{\"query\":\"foo\",\"limit\":5}");
    }

    // Synthetic BF16 Ds41LmHead argmax + logit check
    const uint32_t dim = 64u, vocab = 32u, hc = 4u, B = 2u;
    std::vector<uint16_t> nw_bf(dim), hw_bf(vocab * dim);
    uint32_t rng = 0x20261216u;
    auto to_bf16 = [](float f) -> uint16_t {
        uint32_t bits = 0; std::memcpy(&bits, &f, 4);
        return static_cast<uint16_t>(bits >> 16);
    };
    auto bf_val = [](uint16_t h) -> float {
        uint32_t bits = static_cast<uint32_t>(h) << 16;
        float f = 0; std::memcpy(&f, &bits, 4); return f;
    };
    for (uint32_t i = 0; i < dim; ++i) nw_bf[i] = to_bf16(0.5f + 0.1f * rand_sym(rng));
    for (size_t i = 0; i < hw_bf.size(); ++i) hw_bf[i] = to_bf16(rand_sym(rng));

    std::vector<float> xs(B * hc * dim), pm(B * hc, 0.25f);
    for (float& v : xs) v = rand_sym(rng);

    strix::ds41::Ds41TensorView v_norm{"BF16", {dim}, reinterpret_cast<const uint8_t*>(nw_bf.data()), nw_bf.size() * 2u};
    strix::ds41::Ds41TensorView v_head{"BF16", {vocab, dim}, reinterpret_cast<const uint8_t*>(hw_bf.data()), hw_bf.size() * 2u};
    strix::ds41::Ds41LmHead lm;
    CHECK(lm.load_from_views(&v_norm, &v_head, dim, hc, &err));

    std::vector<float> got_logits;
    uint32_t best_tok = 999u;
    float best_logit = 0.0f;
    CHECK(lm.forward_last(xs.data(), pm.data(), B, best_tok, best_logit, 0.0f, 0ull, &got_logits, &err));

    // Scalar reference for last token (b = B - 1)
    std::vector<float> h_last(dim, 0.0f);
    for (uint32_t s = 0; s < hc; ++s) {
        for (uint32_t d = 0; d < dim; ++d) h_last[d] += pm[(B - 1u) * hc + s] * xs[((B - 1u) * hc + s) * dim + d];
    }
    double ss = 0.0;
    for (float v : h_last) ss += static_cast<double>(v) * v;
    const float inv = 1.0f / std::sqrt(static_cast<float>(ss / dim) + 1e-20f);
    for (uint32_t d = 0; d < dim; ++d) h_last[d] = h_last[d] * inv * bf_val(nw_bf[d]);
    uint32_t ref_tok = 0u;
    float ref_max = -1e30f;
    double logit_err = 0.0;
    for (uint32_t v = 0; v < vocab; ++v) {
        double acc = 0.0;
        for (uint32_t d = 0; d < dim; ++d) acc += static_cast<double>(bf_val(hw_bf[v * dim + d])) * h_last[d];
        logit_err = std::max(logit_err, std::fabs(acc - got_logits[v]));
        if (static_cast<float>(acc) > ref_max) { ref_max = static_cast<float>(acc); ref_tok = v; }
    }
    CHECK(best_tok == ref_tok && logit_err < 1e-5);

    // Check top_k / repeat_penalty sampling overload
    {
        strix::Ds41SampleParams sp{};
        sp.temperature = 0.8f;
        sp.top_k = 3u;
        sp.top_p = 0.9f;
        sp.min_p = 0.05f;
        sp.repeat_penalty = 5.0f;
        std::vector<uint32_t> rec = {ref_tok};
        uint32_t s_tok = 999u;
        float s_logit = 0.0f;
        CHECK(lm.forward_last(xs.data(), pm.data(), B, s_tok, s_logit, sp, 42ull, &rec, nullptr, &err));
        CHECK(s_tok < vocab);
    }
    std::printf("[test_ds41_runtime] Ds41Tokenizer roundtrip + Ds41LmHead BF16 (err=%.3e) OK\n", logit_err);
}

void test_nvme_engram_hash_and_table(const std::filesystem::path& tmp_dir) {
    // Synthetic STRIXEN1 meta: 1 layer (L1), max_ngram=2, n_heads=2, vocab=8, comp_vocab=8, pad_id=0, head_dim=32
    strix::ds41::StrixEngramMetaHeader hdr{};
    std::memcpy(hdr.magic, "STRIXEN1", 8);
    hdr.version = 1u;
    hdr.n_layers = 1u;
    hdr.max_ngram_size = 2u;
    hdr.n_heads = 2u;
    hdr.vocab_size = 8u;
    hdr.compressed_vocab_size = 8u;
    hdr.pad_id = 0u;
    hdr.head_dim = 32u;
    hdr.layer_ids[0] = 1u;

    std::vector<uint32_t> tmap = {0u, 1u, 2u, 3u, 4u, 5u, 6u, 7u};
    std::vector<int64_t> mults = {3, 5};
    std::vector<int64_t> primes = {7, 11};
    std::vector<int64_t> offsets = {0, 7};

    std::vector<uint8_t> meta_bytes(64u + 8u * 4u + 2u * 8u + 2u * 8u + 2u * 8u);
    uint8_t* mp = meta_bytes.data();
    std::memcpy(mp, &hdr, 64u); mp += 64u;
    std::memcpy(mp, tmap.data(), 32u); mp += 32u;
    std::memcpy(mp, mults.data(), 16u); mp += 16u;
    std::memcpy(mp, primes.data(), 16u); mp += 16u;
    std::memcpy(mp, offsets.data(), 16u);

    strix::ds41::Ds41NgramHasher hasher;
    std::string err;
    CHECK(hasher.load_meta_memory(meta_bytes.data(), meta_bytes.size(), &err));
    const uint32_t tok_ids[2] = {2u, 4u};
    std::vector<int64_t> hashes;
    CHECK(hasher.compute_hashes(1u, tok_ids, 2u, 0u, hashes, true, &err));
    // pos=1: tokens=[4, 2] -> rolling = (4*3) ^ (2*5) = 12 ^ 10 = 6 -> h0=6%7+0=6, h1=6%11+7=13
    CHECK(hashes.size() == 4u && hashes[2] == 6 && hashes[3] == 13);

    // Synthetic F8_E4M3 + F8_E8M0 engram safetensors shard (20 rows x 32 dims)
    const uint32_t rows = 20u, cols = 32u;
    std::vector<uint8_t> ew(rows * cols, f32_to_e4m3fn(1.5f));
    std::vector<uint8_t> es(rows * 1u, 127u); // 2^0 = 1.0
    ew[13u * cols + 7u] = f32_to_e4m3fn(-0.75f);
    es[13u] = 128u; // 2^1 = 2.0 -> -1.5f

    const std::string jh =
        "{\"layers.1.engram.embed.weight\":{\"dtype\":\"F8_E4M3\",\"shape\":[20,32],\"data_offsets\":[0,640]},"
        "\"layers.1.engram.embed.scale\":{\"dtype\":\"F8_E8M0\",\"shape\":[20,1],\"data_offsets\":[640,660]}}";
    const uint64_t hlen = jh.size();
    const auto shard_path = tmp_dir / "engram_test.safetensors";
    {
        std::ofstream ofs(shard_path, std::ios::binary);
        ofs.write(reinterpret_cast<const char*>(&hlen), 8);
        ofs.write(jh.data(), static_cast<std::streamsize>(hlen));
        ofs.write(reinterpret_cast<const char*>(ew.data()), static_cast<std::streamsize>(ew.size()));
        ofs.write(reinterpret_cast<const char*>(es.data()), static_cast<std::streamsize>(es.size()));
    }

    strix::ds41::Ds41EngramTable tbl;
    CHECK(tbl.open(shard_path.string(), 1u, &err));
    std::vector<float> emb;
    CHECK(tbl.lookup(hashes.data(), 2u, 2u, emb, &err));
    CHECK(emb.size() == 2u * 2u * 32u);
    CHECK(std::fabs(emb[1u * 64u + 0u * 32u + 0u] - 1.5f) < 1e-5f);
    CHECK(std::fabs(emb[1u * 64u + 1u * 32u + 7u] - (-1.5f)) < 1e-5f);
    std::printf("[test_ds41_runtime] NVMe Engram hash + pread/ReadFile lookup OK\n");
}

void write_raw_safetensors_doc(const std::filesystem::path& path,
                               const std::vector<std::tuple<std::string, std::string, std::vector<int64_t>, const void*, size_t>>& items) {
    std::string json = "{";
    size_t offset = 0u;
    for (size_t i = 0; i < items.size(); ++i) {
        const auto& [name, dtype, shape, ptr, nbytes] = items[i];
        (void)ptr;
        if (i > 0u) json += ",";
        json += "\"" + name + "\":{\"dtype\":\"" + dtype + "\",\"shape\":[";
        for (size_t s = 0; s < shape.size(); ++s) {
            if (s > 0u) json += ",";
            json += std::to_string(shape[s]);
        }
        json += "],\"data_offsets\":[" + std::to_string(offset) + "," + std::to_string(offset + nbytes) + "]}";
        offset += nbytes;
    }
    json += "}";
    while (json.size() % 8u != 0u) json.push_back(' ');
    const uint64_t hlen = json.size();
    std::ofstream ofs(path, std::ios::binary);
    ofs.write(reinterpret_cast<const char*>(&hlen), 8);
    ofs.write(json.data(), static_cast<std::streamsize>(json.size()));
    for (const auto& [name, dtype, shape, ptr, nbytes] : items) {
        (void)name; (void)dtype; (void)shape;
        ofs.write(reinterpret_cast<const char*>(ptr), static_cast<std::streamsize>(nbytes));
    }
}

void test_engram_tier1_optimizations(const std::filesystem::path& tmp_dir) {
    const uint32_t rows = 20u, cols = 64u, scale_cols = 2u;
    std::vector<uint8_t> ew(rows * cols), es(rows * scale_cols);
    uint32_t rng = 0x51A7E291u;
    for (uint32_t r = 0u; r < rows; ++r) {
        es[r * scale_cols + 0u] = static_cast<uint8_t>(126u + (r % 3u));
        es[r * scale_cols + 1u] = static_cast<uint8_t>(127u + (r % 2u));
        for (uint32_t c = 0u; c < cols; ++c) {
            ew[r * cols + c] = f32_to_e4m3fn(rand_sym(rng) * 1.25f);
        }
    }

    const std::string jh =
        "{\"layers.1.engram.embed.weight\":{\"dtype\":\"F8_E4M3\",\"shape\":[20,64],\"data_offsets\":[0,1280]},"
        "\"layers.1.engram.embed.scale\":{\"dtype\":\"F8_E8M0\",\"shape\":[20,2],\"data_offsets\":[1280,1320]}}";
    const uint64_t hlen = jh.size();
    const auto shard_path = tmp_dir / "engram_tier1_test.safetensors";
    {
        std::ofstream ofs(shard_path, std::ios::binary);
        ofs.write(reinterpret_cast<const char*>(&hlen), 8);
        ofs.write(jh.data(), static_cast<std::streamsize>(hlen));
        ofs.write(reinterpret_cast<const char*>(ew.data()), static_cast<std::streamsize>(ew.size()));
        ofs.write(reinterpret_cast<const char*>(es.data()), static_cast<std::streamsize>(es.size()));
    }

    std::string err;
    strix::ds41::Ds41EngramTable ref_tbl;
    ref_tbl.set_cache_budget_bytes(0u);
    CHECK(ref_tbl.open(shard_path.string(), 1u, &err));

    std::vector<float> ref_rows(rows * cols, 0.0f);
    for (uint32_t r = 0u; r < rows; ++r) {
        const int64_t id = static_cast<int64_t>(r);
        std::vector<float> one;
        CHECK(ref_tbl.lookup(&id, 1u, 1u, one, &err));
        std::memcpy(ref_rows.data() + r * cols, one.data(), cols * sizeof(float));
    }

    // 1. Deduplicated parallel lookup with duplicates in B=5 batch + 2. Cache hit verification
    strix::ds41::Ds41EngramTable cached_tbl;
    cached_tbl.set_cache_budget_bytes(64u * 1024u);
    CHECK(cached_tbl.open(shard_path.string(), 1u, &err));

    const std::vector<int64_t> batch_ids = {
        0, 5, 11, 5,   11, 2, 17, 0,   3, 19, 3, 7,   14, 2, 9, 14,   1, 8, 12, 1
    };
    std::vector<float> emb1, emb2;
    CHECK(cached_tbl.lookup(batch_ids.data(), 5u, 4u, emb1, &err));
    CHECK(emb1.size() == batch_ids.size() * cols);
    for (size_t i = 0u; i < batch_ids.size(); ++i) {
        const uint64_t r = static_cast<uint64_t>(batch_ids[i]);
        for (uint32_t c = 0u; c < cols; ++c) {
            CHECK(emb1[i * cols + c] == ref_rows[r * cols + c]);
        }
    }
    const uint64_t hits_after_1 = cached_tbl.cache_hits();
    CHECK(hits_after_1 >= 5u); // 5 intra-batch duplicates
    CHECK(cached_tbl.lookup(batch_ids.data(), 5u, 4u, emb2, &err));
    CHECK(emb2 == emb1);
    const uint64_t hits_after_2 = cached_tbl.cache_hits();
    CHECK(hits_after_2 >= hits_after_1 + batch_ids.size());

    // 3. Cache eviction verification with 4-slot tiny budget across 16 distinct rows
    strix::ds41::Ds41EngramTable tiny_tbl;
    tiny_tbl.set_cache_budget_bytes(4u * (cols + scale_cols));
    CHECK(tiny_tbl.open(shard_path.string(), 1u, &err));
    std::vector<int64_t> all16(16u);
    for (int64_t i = 0; i < 16; ++i) all16[static_cast<size_t>(i)] = i;
    for (int pass = 0; pass < 3; ++pass) {
        std::vector<float> out16;
        CHECK(tiny_tbl.lookup(all16.data(), 4u, 4u, out16, &err));
        for (size_t i = 0u; i < 16u; ++i) {
            for (uint32_t c = 0u; c < cols; ++c) {
                CHECK(out16[i * cols + c] == ref_rows[i * cols + c]);
            }
        }
    }

    // 4. Ds41EngramProj::load (Q8_64 wkv + cached qk_prod_f32) + project_kv/apply_projected parity
    const uint32_t dim = 64u, hc = 4u, in_dim = 128u, out_dim = (hc + 1u) * dim;
    auto f32_to_bf16_u16 = [](float v) -> uint16_t {
        uint32_t b = 0u;
        std::memcpy(&b, &v, 4u);
        return static_cast<uint16_t>(b >> 16);
    };
    std::vector<uint16_t> kw_bf(hc * dim), qw_bf(hc * dim);
    for (auto& v : kw_bf) v = f32_to_bf16_u16(rand_sym(rng));
    for (auto& v : qw_bf) v = f32_to_bf16_u16(rand_sym(rng));
    std::vector<uint8_t> wkv_fp8(out_dim * in_dim);
    for (auto& v : wkv_fp8) v = f32_to_e4m3fn(rand_sym(rng) * 0.25f);
    const uint32_t sc_r = (out_dim + 31u) / 32u;
    const uint32_t sc_c = (in_dim + 31u) / 32u;
    std::vector<uint8_t> wkv_sc(sc_r * sc_c, 127u);

    const auto proj_root = tmp_dir / "eng_proj_tier1";
    std::filesystem::create_directories(proj_root / "core");
    write_raw_safetensors_doc(proj_root / "core" / "engram_l01_proj.safetensors", {
        {"layers.1.engram.k_weight", "BF16", {hc, dim}, kw_bf.data(), kw_bf.size() * 2u},
        {"layers.1.engram.q_weight", "BF16", {hc, dim}, qw_bf.data(), qw_bf.size() * 2u},
        {"layers.1.engram.wkv.weight", "F8_E4M3", {out_dim, in_dim}, wkv_fp8.data(), wkv_fp8.size()},
        {"layers.1.engram.wkv.scale", "F8_E8M0", {sc_r, sc_c}, wkv_sc.data(), wkv_sc.size()},
    });

    strix::ds41::Ds41EngramProj ep_q8;
    CHECK(ep_q8.load(1u, proj_root.string(), &err));
    CHECK(ep_q8.wkv_q8.valid());
    CHECK(ep_q8.qk_prod_f32.size() == hc * dim);

    strix::ds41::Ds41EngramProj ep_fp8;
    ep_fp8.layer_id = 1u;
    ep_fp8.k_weight = ep_q8.k_weight;
    ep_fp8.q_weight = ep_q8.q_weight;
    ep_fp8.wkv_w = ep_q8.wkv_w;
    ep_fp8.wkv_s = ep_q8.wkv_s;

    const uint32_t B = 3u;
    std::vector<float> emb_in(B * in_dim), xs_orig(B * hc * dim);
    for (float& v : emb_in) v = rand_sym(rng) * 0.5f;
    for (float& v : xs_orig) v = rand_sym(rng) * 0.5f;

    std::vector<float> xs_proj = xs_orig, xs_apply = xs_orig, xs_fp8 = xs_orig;
    std::vector<float> kv_buf;
    CHECK(ep_q8.project_kv(emb_in.data(), B, kv_buf, &err));
    CHECK(ep_q8.apply_projected(xs_proj.data(), kv_buf.data(), B, dim, hc, &err));
    CHECK(ep_q8.apply(xs_apply.data(), emb_in.data(), B, dim, hc, &err));
    CHECK(xs_proj == xs_apply);
    CHECK(ep_fp8.apply(xs_fp8.data(), emb_in.data(), B, dim, hc, &err));

    double q8_proj_err = 0.0;
    for (size_t i = 0u; i < xs_proj.size(); ++i) {
        q8_proj_err = std::max(q8_proj_err, std::fabs(static_cast<double>(xs_proj[i]) - xs_fp8[i]));
    }
    CHECK(q8_proj_err < 5e-3);

    // 5. Ds41PipeCodec prefetch Engram round-trip + CRC check
    const std::vector<uint32_t> pf_toks = {101u, 202u, 303u, 404u, 505u};
    std::vector<uint8_t> pf_frame;
    strix::ds41::Ds41PipeCodec::encode_prefetch_engram(
        77u, 19u, pf_toks.data(), static_cast<uint16_t>(pf_toks.size()), pf_frame);
    CHECK(!pf_frame.empty() && pf_frame[0] == strix::kPipeOpPrefetchEngram);
    uint32_t out_seq = 0u, out_pos = 0u;
    std::vector<uint32_t> out_toks;
    CHECK(strix::ds41::Ds41PipeCodec::decode_prefetch_engram(
        pf_frame.data(), pf_frame.size(), out_seq, out_pos, out_toks, &err));
    CHECK(out_seq == 77u && out_pos == 19u && out_toks == pf_toks);
    pf_frame.back() ^= 0x5Au; // corrupt CRC
    CHECK(!strix::ds41::Ds41PipeCodec::decode_prefetch_engram(
        pf_frame.data(), pf_frame.size(), out_seq, out_pos, out_toks, &err));

    std::printf("[test_ds41_runtime] Tier1 Engram cache (hits %llu->%llu), Q8_64 proj (err=%.3e), prefetch codec OK\n",
                static_cast<unsigned long long>(hits_after_1),
                static_cast<unsigned long long>(hits_after_2),
                q8_proj_err);
}

void write_synth_layer_files(const std::filesystem::path& dir,
                             uint32_t layer_id,
                             uint32_t dim,
                             uint32_t inter,
                             uint32_t kv_dim,
                             uint32_t n_heads,
                             uint32_t q_lora,
                             uint32_t o_lora,
                             uint32_t n_exp,
                             bool with_compressor,
                             uint32_t idx_heads,
                             uint32_t idx_dim,
                             uint32_t seed) {
    auto rvec = [&](size_t n, float scale) {
        std::vector<float> v(n);
        for (size_t i = 0; i < n; ++i) v[i] = rand_sym(seed) * scale;
        return v;
    };
    std::vector<float> attn_norm(dim, 1.0f), ffn_norm(dim, 1.0f), q_norm(q_lora, 1.0f), kv_norm(kv_dim, 1.0f);
    std::vector<float> hc_attn_fn = rvec(24u * 4u * dim, 0.05f), hc_attn_base(24u, 0.0f), hc_attn_scale(3u, 0.25f);
    std::vector<float> hc_ffn_fn = rvec(24u * 4u * dim, 0.05f), hc_ffn_base(24u, 0.0f), hc_ffn_scale(3u, 0.25f);
    std::vector<float> attn_sink(n_heads, -1.0f);
    std::vector<float> wq_a = rvec(q_lora * dim, 0.08f);
    std::vector<float> wq_b = rvec(n_heads * kv_dim * q_lora, 0.08f);
    std::vector<float> wkv = rvec(kv_dim * dim, 0.08f);
    std::vector<float> wo_a = rvec(o_lora * (n_heads * kv_dim), 0.08f);
    std::vector<float> wo_b = rvec(dim * o_lora, 0.08f);
    std::vector<float> gate_w = rvec(n_exp * dim, 0.1f), gate_bias(n_exp, 0.0f);
    std::vector<float> sw1 = rvec(inter * dim, 0.05f), sw2 = rvec(dim * inter, 0.05f), sw3 = rvec(inter * dim, 0.05f);
    std::vector<float> comp_norm(kv_dim, 1.0f);
    std::vector<float> comp_wkv = rvec(kv_dim * (with_compressor ? dim : (2u * kv_dim)), 0.05f);
    std::vector<float> comp_wgate = rvec(kv_dim * (with_compressor ? dim : kv_dim), 0.05f);
    std::vector<float> idx_wqb = rvec(idx_heads * idx_dim * q_lora, 0.05f), idx_wp = rvec(idx_heads * dim, 0.05f);
    std::vector<float> idx_wk = rvec(idx_dim * kv_dim, 0.05f), idx_knorm(idx_dim, 1.0f);

    std::vector<std::tuple<std::string, std::string, std::vector<int64_t>, const void*, size_t>> items;
    auto push_f32 = [&](const std::string& nm, const std::vector<int64_t>& shp, const std::vector<float>& vec) {
        items.emplace_back(nm, "F32", shp, vec.data(), vec.size() * sizeof(float));
    };
    push_f32("attn_norm.weight", {dim}, attn_norm);
    push_f32("ffn_norm.weight", {dim}, ffn_norm);
    push_f32("hc_attn_fn", {24, static_cast<int64_t>(4u * dim)}, hc_attn_fn);
    push_f32("hc_attn_base", {24}, hc_attn_base);
    push_f32("hc_attn_scale", {3}, hc_attn_scale);
    push_f32("hc_ffn_fn", {24, static_cast<int64_t>(4u * dim)}, hc_ffn_fn);
    push_f32("hc_ffn_base", {24}, hc_ffn_base);
    push_f32("hc_ffn_scale", {3}, hc_ffn_scale);
    push_f32("attn.attn_sink", {n_heads}, attn_sink);
    push_f32("attn.wq_a.weight", {q_lora, dim}, wq_a);
    push_f32("attn.q_norm.weight", {q_lora}, q_norm);
    push_f32("attn.wq_b.weight", {static_cast<int64_t>(n_heads * kv_dim), q_lora}, wq_b);
    push_f32("attn.wkv.weight", {kv_dim, dim}, wkv);
    push_f32("attn.kv_norm.weight", {kv_dim}, kv_norm);
    push_f32("attn.wo_a.weight", {o_lora, static_cast<int64_t>(n_heads * kv_dim)}, wo_a);
    push_f32("attn.wo_b.weight", {dim, o_lora}, wo_b);
    push_f32("ffn.gate.weight", {n_exp, dim}, gate_w);
    push_f32("ffn.gate.bias", {n_exp}, gate_bias);
    push_f32("ffn.shared_experts.w1.weight", {inter, dim}, sw1);
    push_f32("ffn.shared_experts.w2.weight", {dim, inter}, sw2);
    push_f32("ffn.shared_experts.w3.weight", {inter, dim}, sw3);
    if (with_compressor) {
        push_f32("attn.compressor.norm.weight", {kv_dim}, comp_norm);
        push_f32("attn.compressor.wkv.weight", {kv_dim, dim}, comp_wkv);
        push_f32("attn.compressor.wgate.weight", {kv_dim, dim}, comp_wgate);
        push_f32("attn.indexer.wq_b.weight", {static_cast<int64_t>(idx_heads * idx_dim), q_lora}, idx_wqb);
        push_f32("attn.indexer.weights_proj.weight", {idx_heads, dim}, idx_wp);
        push_f32("attn.indexer.wk.weight", {idx_dim, kv_dim}, idx_wk);
        push_f32("attn.indexer.k_norm.weight", {idx_dim}, idx_knorm);
    }

    char fname[64];
    std::snprintf(fname, sizeof(fname), "layer_%02u_dense_fp8.safetensors", layer_id);
    write_raw_safetensors_doc(dir / fname, items);

    const size_t stride = strix::htq2_soa_expert_stride_bytes(dim, inter);
    std::vector<uint8_t> blobs(n_exp * stride);
    std::vector<uint16_t> ids(n_exp);
    std::vector<float> row(std::max(dim, inter));
    const size_t gq_row = dim / 4u, gsc_row = dim / 64u, gq_bytes = strix::htq2_soa_q2_bytes(inter, dim), gmat_bytes = strix::htq2_soa_mat_bytes(inter, dim);
    const size_t dq_row = inter / 4u, dsc_row = inter / 64u, dq_bytes = strix::htq2_soa_q2_bytes(dim, inter), down_off = 2u * gmat_bytes;
    for (uint32_t e = 0u; e < n_exp; ++e) {
        ids[e] = static_cast<uint16_t>(e);
        uint8_t* dst = blobs.data() + e * stride;
        for (uint32_t n = 0u; n < inter; ++n) {
            for (uint32_t c = 0u; c < dim; ++c) row[c] = rand_sym(seed) * 0.05f;
            strix::encode_htq2_soa_row(row.data(), dim, dst + n * gq_row, reinterpret_cast<uint16_t*>(dst + gq_bytes) + n * gsc_row);
            for (uint32_t c = 0u; c < dim; ++c) row[c] = rand_sym(seed) * 0.05f;
            strix::encode_htq2_soa_row(row.data(), dim, dst + gmat_bytes + n * gq_row, reinterpret_cast<uint16_t*>(dst + gmat_bytes + gq_bytes) + n * gsc_row);
        }
        for (uint32_t k = 0u; k < dim; ++k) {
            for (uint32_t c = 0u; c < inter; ++c) row[c] = rand_sym(seed) * 0.05f;
            strix::encode_htq2_soa_row(row.data(), inter, dst + down_off + k * dq_row, reinterpret_cast<uint16_t*>(dst + down_off + dq_bytes) + k * dsc_row);
        }
    }
    std::snprintf(fname, sizeof(fname), "layer_%02u_hot.strixe", layer_id);
    write_strixe2_subset(dir / fname, layer_id, blobs, ids, gate_bias, n_exp, dim, inter);
}

void test_fp8_simd_lut_and_odd_rollback(const std::filesystem::path& tmp_dir) {
    // 1. Verify 256-code FP8 E4M3FN LUT SIMD parity at B=37 (t0 += 5 tiling + tail)
    const uint32_t rows = 8u, cols = 256u, B = 37u;
    const uint32_t sr = 1u, nb = cols / 32u;
    std::vector<uint8_t> w_raw(static_cast<size_t>(rows) * cols);
    std::vector<uint8_t> s_raw(static_cast<size_t>(sr) * nb);
    std::vector<float> x(static_cast<size_t>(B) * cols);
    uint32_t rng = 0x99887766u;
    for (float& v : x) v = rand_sym(rng) * 0.5f;
    for (uint32_t b = 0u; b < nb; ++b) {
        s_raw[b] = (b == 6u) ? 0u : static_cast<uint8_t>(122u + b);
    }
    for (uint32_t r = 0u; r < rows; ++r) {
        for (uint32_t c = 0u; c < cols; ++c) {
            w_raw[r * cols + c] = static_cast<uint8_t>((c + r * 37u) & 0xFFu);
        }
    }

    std::vector<float> y_simd(static_cast<size_t>(B) * rows, 0.0f);
    strix::ds41::ds41_fp8_e4m3_ue8m0_matvec_batch(w_raw.data(), s_raw.data(), nb, x.data(), cols, 0u,
                                                  y_simd.data(), rows, 0u, rows, cols, 0u, B);
    std::vector<float> w_row_f32(cols);
    double max_lut_err = 0.0;
    double max_rel_err = 0.0;
    for (uint32_t r = 0u; r < rows; ++r) {
        strix::ds41::ds41_dequant_fp8_e4m3_ue8m0(w_raw.data() + static_cast<size_t>(r) * cols, s_raw.data(), w_row_f32.data(), cols, 32u);
        for (uint32_t b = 0u; b < B; ++b) {
            double ref = 0.0;
            double l1 = 1.0;
            for (uint32_t c = 0u; c < cols; ++c) {
                const double term = static_cast<double>(w_row_f32[c]) * x[b * cols + c];
                ref += term;
                l1 += std::fabs(term);
            }
            const double diff = std::fabs(ref - y_simd[b * rows + r]);
            max_lut_err = std::max(max_lut_err, diff);
            max_rel_err = std::max(max_rel_err, diff / l1);
        }
    }
    CHECK(max_rel_err < 1e-5);

    // 2. Odd-position ratio=2 rollback + auto-rollback on backward start_pos
    const auto rb_dir = tmp_dir / "odd_rb";
    std::filesystem::create_directories(rb_dir);
    write_synth_layer_files(rb_dir, 2u, 128u, 64u, 64u, 2u, 64u, 64u, 8u, true, 2u, 32u, 0x11223344u);

    strix::ds41::Ds41Config cfg;
    cfg.dim = 128u; cfg.moe_inter_dim = 64u; cfg.n_layers = 4u;
    cfg.n_routed_experts = 8u; cfg.n_hot_experts = 8u; cfg.topk = 2u;
    cfg.vocab_size = 64u; cfg.sliding_window = 32u; cfg.kv_head_dim = 64u;
    cfg.index_n_heads = 2u; cfg.index_head_dim = 32u; cfg.index_topk = 4u;
    cfg.candidate_source_layer = 99u;
    cfg.kv_source_layers = {2u, 99u, 99u, 99u};
    cfg.index_source_layers = {2u, 99u, 99u, 99u, 99u, 99u, 99u, 99u};
    cfg.compress_ratios.fill(1u);
    cfg.compress_ratios[2] = 2u;

    std::string err;
    strix::ds41::Ds41LayerRunner r_clean(cfg), r_rb(cfg), r_auto(cfg);
    CHECK(r_clean.init(2u, rb_dir.string(), &err));
    CHECK(r_rb.init(2u, rb_dir.string(), &err));
    CHECK(r_auto.init(2u, rb_dir.string(), &err));

    std::vector<float> x0(3u * 4u * 128u), x1(4u * 4u * 128u), x_bad(4u * 4u * 128u, 3.0f);
    for (float& v : x0) v = rand_sym(rng) * 0.25f;
    for (float& v : x1) v = rand_sym(rng) * 0.25f;

    strix::ds41::Ds41SharedAttnState sa_clean, sa_rb, sa_auto;
    auto c0 = x0, c1 = x1;
    CHECK(r_clean.forward(c0.data(), 3u, 0u, nullptr, &err, nullptr, &sa_clean));
    CHECK(r_clean.forward(c1.data(), 4u, 3u, nullptr, &err, nullptr, &sa_clean));

    auto b0 = x0, bbad = x_bad, b1 = x1;
    CHECK(r_rb.forward(b0.data(), 3u, 0u, nullptr, &err, nullptr, &sa_rb));
    CHECK(r_rb.forward(bbad.data(), 4u, 3u, nullptr, &err, nullptr, &sa_rb));
    r_rb.rollback_cache(3u);
    CHECK(r_rb.forward(b1.data(), 4u, 3u, nullptr, &err, nullptr, &sa_rb));

    auto a0 = x0, abad = x_bad, a1 = x1;
    CHECK(r_auto.forward(a0.data(), 3u, 0u, nullptr, &err, nullptr, &sa_auto));
    CHECK(r_auto.forward(abad.data(), 4u, 3u, nullptr, &err, nullptr, &sa_auto));
    CHECK(r_auto.forward(a1.data(), 4u, 3u, nullptr, &err, nullptr, &sa_auto));

    double rb_err = 0.0, auto_err = 0.0;
    for (size_t i = 0; i < c1.size(); ++i) {
        rb_err = std::max(rb_err, std::fabs(static_cast<double>(c1[i]) - b1[i]));
        auto_err = std::max(auto_err, std::fabs(static_cast<double>(c1[i]) - a1[i]));
    }
    CHECK(rb_err < 1e-6 && auto_err < 1e-6);
    std::printf("[test_ds41_runtime] FP8 256-LUT B=37 (err=%.3e) + Odd-pos ratio=2 rollback (rb=%.3e, auto=%.3e) OK\n",
                max_lut_err, rb_err, auto_err);
}

void test_dspark_speculative_parity(const std::filesystem::path& tmp_dir) {
    const auto d_dir = tmp_dir / "dspark_synth";
    const auto core_dir = d_dir / "core";
    const auto ds_dir = d_dir / "dspark";
    std::filesystem::create_directories(core_dir);
    std::filesystem::create_directories(ds_dir);

    const uint32_t dim = 128u, inter = 64u, kv_dim = 64u, n_heads = 2u, q_lora = 64u, o_lora = 64u;
    const uint32_t n_exp = 8u, vocab = 64u, mrank = 32u;
    uint32_t rng = 0x55AABBCCu;

    for (uint32_t lid = 0u; lid < 3u; ++lid) {
        write_synth_layer_files(d_dir, lid, dim, inter, kv_dim, n_heads, q_lora, o_lora, n_exp, (lid == 1u), 2u, 32u, 0x7000u + lid * 97u);
        write_synth_layer_files(ds_dir, lid, dim, inter, kv_dim, n_heads, q_lora, o_lora, 4u, false, 2u, 32u, 0x8000u + lid * 97u);
    }

    auto rvec = [&](size_t n, float sc) {
        std::vector<float> v(n);
        for (size_t i = 0; i < n; ++i) v[i] = rand_sym(rng) * sc;
        return v;
    };
    std::vector<float> emb = rvec(vocab * dim, 0.25f), fnorm(dim, 1.0f), head = rvec(vocab * dim, 0.25f);
    write_raw_safetensors_doc(core_dir / "embed.safetensors", {
        {"embed.weight", "F32", {vocab, dim}, emb.data(), emb.size() * 4u}
    });
    write_raw_safetensors_doc(core_dir / "head.safetensors", {
        {"norm.weight", "F32", {dim}, fnorm.data(), fnorm.size() * 4u},
        {"head.weight", "F32", {vocab, dim}, head.data(), head.size() * 4u}
    });

    std::vector<float> main_proj = rvec(dim * (3u * dim), 0.1f), main_norm(dim, 1.0f);
    std::vector<float> mk_emb = rvec(vocab * mrank, 0.1f), mk_head = rvec(vocab * mrank, 0.1f), conf_proj = rvec(dim + mrank, 0.05f);
    write_raw_safetensors_doc(ds_dir / "dspark_heads.safetensors", {
        {"main_proj.weight", "F32", {dim, static_cast<int64_t>(3u * dim)}, main_proj.data(), main_proj.size() * 4u},
        {"main_norm.weight", "F32", {dim}, main_norm.data(), main_norm.size() * 4u},
        {"final_norm.weight", "F32", {dim}, fnorm.data(), fnorm.size() * 4u},
        {"markov_embed.weight", "F32", {vocab, mrank}, mk_emb.data(), mk_emb.size() * 4u},
        {"markov_head.weight", "F32", {vocab, mrank}, mk_head.data(), mk_head.size() * 4u},
        {"conf_proj.weight", "F32", {static_cast<int64_t>(dim + mrank)}, conf_proj.data(), conf_proj.size() * 4u},
        {"draft_head.weight", "F32", {vocab, dim}, head.data(), head.size() * 4u}
    });

    strix::ds41::Ds41Config cfg;
    cfg.dim = dim; cfg.moe_inter_dim = inter; cfg.n_layers = 3u;
    cfg.n_routed_experts = n_exp; cfg.n_hot_experts = n_exp; cfg.topk = 2u;
    cfg.vocab_size = vocab; cfg.sliding_window = 32u; cfg.kv_head_dim = kv_dim;
    cfg.index_n_heads = 2u; cfg.index_head_dim = 32u; cfg.index_topk = 4u;
    cfg.candidate_source_layer = 99u;
    cfg.kv_source_layers = {1u, 99u, 99u, 99u};
    cfg.index_source_layers = {1u, 99u, 99u, 99u, 99u, 99u, 99u, 99u};
    cfg.compress_ratios.fill(0u);
    cfg.compress_ratios[1] = 2u;

    strix::ds41::Ds41DSparkConfig dcfg;
    dcfg.n_mtp_layers = 3u; dcfg.dspark_block_size = 5u; dcfg.n_draft_tokens = 4u;
    dcfg.topk = 2u; dcfg.sliding_window = 32u; dcfg.noise_token_id = 63u; dcfg.markov_rank = mrank;
    dcfg.target_layers = {0u, 1u, 2u};

    std::string err;
    strix::ds41::Ds41EmbedTable etbl;
    strix::ds41::Ds41LmHead lm;
    CHECK(etbl.load(d_dir.string(), &err));
    CHECK(lm.load(d_dir.string(), &err));

    const std::vector<uint32_t> prompt = {1u, 5u, 9u, 13u};
    strix::Ds41SampleParams greedy_sp{};
    greedy_sp.temperature = 0.0f;

    // Reference greedy decode (B=1)
    std::vector<uint32_t> ref_gen;
    {
        std::array<std::unique_ptr<strix::ds41::Ds41LayerRunner>, 3> runners;
        for (uint32_t l = 0u; l < 3u; ++l) {
            runners[l] = std::make_unique<strix::ds41::Ds41LayerRunner>(cfg);
            CHECK(runners[l]->init(l, d_dir.string(), &err));
        }
        strix::ds41::Ds41SharedAttnState sa;
        auto run_chunk = [&](const std::vector<uint32_t>& toks, uint32_t sp_pos, uint32_t& out_tok) {
            const uint32_t B = static_cast<uint32_t>(toks.size());
            std::vector<float> x, pm(B * 4u, 0.0f);
            for (uint32_t b = 0; b < B; ++b) pm[b * 4u] = 1.0f;
            CHECK(etbl.embed_tokens(toks.data(), B, dim, 4u, x, &err));
            for (uint32_t l = 0u; l < 3u; ++l) CHECK(runners[l]->forward(x.data(), B, sp_pos, nullptr, &err, pm.data(), &sa));
            float lg = 0.0f;
            CHECK(lm.forward_last(x.data(), pm.data(), B, out_tok, lg, greedy_sp, 0ull, nullptr, nullptr, &err));
        };
        uint32_t tok = 0u;
        run_chunk(prompt, 0u, tok);
        ref_gen.push_back(tok);
        for (uint32_t step = 0u; step < 10u; ++step) {
            run_chunk({tok}, static_cast<uint32_t>(prompt.size()) + step, tok);
            ref_gen.push_back(tok);
        }
    }

    // DSpark B=5 speculative verify + rollback decode
    std::vector<uint32_t> spec_gen;
    {
        std::array<std::unique_ptr<strix::ds41::Ds41LayerRunner>, 3> runners;
        for (uint32_t l = 0u; l < 3u; ++l) {
            runners[l] = std::make_unique<strix::ds41::Ds41LayerRunner>(cfg);
            CHECK(runners[l]->init(l, d_dir.string(), &err));
        }
        strix::ds41::Ds41DSpark dspark;
        CHECK(dspark.init(ds_dir.string(), &etbl, cfg, dcfg, &err));
        strix::ds41::Ds41SharedAttnState sa;

        auto forward_tap = [&](const std::vector<uint32_t>& toks, uint32_t sp_pos,
                               std::vector<float>& x, std::vector<float>& pm, std::vector<float>& mh) {
            const uint32_t B = static_cast<uint32_t>(toks.size());
            pm.assign(B * 4u, 0.0f);
            for (uint32_t b = 0; b < B; ++b) pm[b * 4u] = 1.0f;
            mh.assign(static_cast<size_t>(B) * 3u * dim, 0.0f);
            CHECK(etbl.embed_tokens(toks.data(), B, dim, 4u, x, &err));
            for (uint32_t l = 0u; l < 3u; ++l) {
                for (uint32_t b = 0u; b < B; ++b) {
                    const float* xs = x.data() + static_cast<size_t>(b) * 4u * dim;
                    float* dst = mh.data() + (static_cast<size_t>(b) * 3u + l) * dim;
                    for (uint32_t d = 0u; d < dim; ++d) dst[d] = 0.25f * (xs[d] + xs[dim + d] + xs[2u * dim + d] + xs[3u * dim + d]);
                }
                CHECK(runners[l]->forward(x.data(), B, sp_pos, nullptr, &err, pm.data(), &sa));
            }
        };

        std::vector<float> x, pm, mh;
        forward_tap(prompt, 0u, x, pm, mh);
        uint32_t tok0 = 0u; float lg0 = 0.0f;
        CHECK(lm.forward_last(x.data(), pm.data(), static_cast<uint32_t>(prompt.size()), tok0, lg0, greedy_sp, 0ull, nullptr, nullptr, &err));
        spec_gen.push_back(tok0);
        CHECK(dspark.seed_kv(mh.data(), static_cast<uint32_t>(prompt.size()) - 1u, 0u, &err));
        uint32_t next_draft[5]{};
        CHECK(dspark.draft_block(static_cast<uint32_t>(prompt.size()) - 1u,
                                 mh.data() + static_cast<size_t>(prompt.size() - 1u) * 3u * dim,
                                 tok0, greedy_sp, 11ull, nullptr, next_draft, nullptr, nullptr, &err));
        uint32_t cur_pos = static_cast<uint32_t>(prompt.size());
        while (spec_gen.size() < 11u) {
            std::vector<uint32_t> batch(next_draft, next_draft + 5u);
            forward_tap(batch, cur_pos, x, pm, mh);
            std::vector<float> logits;
            CHECK(lm.forward_batch(x.data(), pm.data(), 5u, logits, &err));
            uint32_t emitted[5]{};
            uint32_t n_em = 0u;
            bool rejected = false;
            for (uint32_t m = 0u; m < 4u; ++m) {
                uint32_t tgt_tok = 0u; float tlg = 0.0f;
                CHECK(strix::ds41::Ds41LmHead::sample_from_logits(
                    logits.data() + static_cast<size_t>(m) * vocab, vocab, greedy_sp, 0ull, nullptr, tgt_tok, tlg, nullptr));
                if (tgt_tok == next_draft[m + 1u]) {
                    emitted[n_em++] = tgt_tok;
                } else {
                    emitted[n_em++] = tgt_tok;
                    rejected = true;
                    break;
                }
            }
            if (!rejected) {
                uint32_t bonus = 0u; float blg = 0.0f;
                CHECK(strix::ds41::Ds41LmHead::sample_from_logits(
                    logits.data() + 4u * vocab, vocab, greedy_sp, 0ull, nullptr, bonus, blg, nullptr));
                emitted[n_em++] = bonus;
            }
            if (n_em < 5u) {
                for (uint32_t l = 0u; l < 3u; ++l) runners[l]->rollback_cache(cur_pos + n_em);
                dspark.rollback(cur_pos + n_em);
            }
            if (n_em > 1u) CHECK(dspark.seed_kv(mh.data(), n_em - 1u, cur_pos, &err));
            for (uint32_t k = 0u; k < n_em && spec_gen.size() < 11u; ++k) spec_gen.push_back(emitted[k]);
            uint32_t nd2[5]{};
            CHECK(dspark.draft_block(cur_pos + n_em - 1u,
                                     mh.data() + static_cast<size_t>(n_em - 1u) * 3u * dim,
                                     emitted[n_em - 1u], greedy_sp, 11ull + cur_pos, nullptr, nd2, nullptr, nullptr, &err));
            std::memcpy(next_draft, nd2, sizeof(next_draft));
            cur_pos += n_em;
        }
    }
    CHECK(spec_gen == ref_gen);
    std::printf("[test_ds41_runtime] DSpark B=5 greedy parity across %zu tokens == EXACT MATCH OK\n", ref_gen.size());
}

void test_cuda_moe_split_and_dense_parity(const std::filesystem::path& tmp_dir) {
#ifndef _WIN32
    (void)tmp_dir;
    std::printf("[test_ds41_runtime] CUDA split-MoE/dense parity skipped on non-Win32 host\n");
    return;
#else
    std::string dll_path;
    for (const char* cand : {
             "strix_ds41_cuda.dll",
             "Release/strix_ds41_cuda.dll",
             "Glacier.Strix/build-win/Release/strix_ds41_cuda.dll",
             "build-win/Release/strix_ds41_cuda.dll"}) {
        std::error_code ec;
        if (std::filesystem::exists(cand, ec)) {
            dll_path = std::filesystem::absolute(cand, ec).string();
            break;
        }
    }
    if (dll_path.empty()) {
        std::printf("[test_ds41_runtime] CUDA split-MoE/dense parity skipped (strix_ds41_cuda.dll not built)\n");
        return;
    }

    const uint32_t dim = 5120u;
    const uint32_t inter = 2304u;
    const uint32_t n_exp = 40u;
    const size_t stride = strix::htq2_soa_expert_stride_bytes(dim, inter);
    const size_t gate_q2_bytes = strix::htq2_soa_q2_bytes(inter, dim);
    const size_t gate_sc_bytes = strix::htq2_soa_scale_bytes(inter, dim);
    const size_t gate_mat_bytes = gate_q2_bytes + gate_sc_bytes;
    const size_t down_q2_bytes = strix::htq2_soa_q2_bytes(dim, inter);
    const size_t down_sc_bytes = strix::htq2_soa_scale_bytes(dim, inter);

    const auto strixe_path = tmp_dir / "cuda_40exp_hot.strixe";
    {
        std::vector<uint8_t> blobs(static_cast<size_t>(n_exp) * stride, 0u);
        std::vector<uint16_t> ids(n_exp);
        std::vector<float> gate_bias(n_exp, 0.0f);
        for (uint32_t e = 0u; e < n_exp; ++e) {
            ids[e] = static_cast<uint16_t>(e);
            uint8_t* dst = blobs.data() + static_cast<size_t>(e) * stride;
            auto fill_mat = [&](size_t off, size_t q2b, size_t scb, uint32_t seed_off) {
                uint8_t* qptr = dst + off;
                for (size_t i = 0; i < q2b; ++i) {
                    qptr[i] = static_cast<uint8_t>((i * 73u + (e + seed_off) * 19u) & 0xFFu);
                }
                auto* sptr = reinterpret_cast<uint16_t*>(dst + off + q2b);
                const size_t n_sc = scb / sizeof(uint16_t);
                for (size_t i = 0; i < n_sc; ++i) {
                    const float sc = 0.03f + 0.002f * static_cast<float>((e + seed_off + i) % 11u);
                    sptr[i] = strix::f32_to_fp16(sc);
                }
            };
            fill_mat(0u, gate_q2_bytes, gate_sc_bytes, 1u);
            fill_mat(gate_mat_bytes, gate_q2_bytes, gate_sc_bytes, 3u);
            fill_mat(2u * gate_mat_bytes, down_q2_bytes, down_sc_bytes, 7u);
        }
        write_strixe2_subset(strixe_path, 14u, blobs, ids, gate_bias, n_exp, dim, inter);
    }

    strix::ds41::Ds41ExpertLayer layer;
    std::string err;
    CHECK(layer.open(strixe_path.string(), "", &err));

    // 512 MiB budget -> 0 MiB dense arena + 33 VRAM expert slots for 40 experts (forces hit+miss split & Clock-LFU eviction).
    {
        auto cuda_moe = strix::ds41::create_ds41_cuda_moe_backend(dll_path, 0, 512u, &err);
        if (!cuda_moe) {
            std::printf("[test_ds41_runtime] CUDA init skipped (%s)\n", err.c_str());
            std::error_code ec;
            std::filesystem::remove(strixe_path, ec);
            return;
        }

        uint32_t rng = 0x20261217u;
        const std::array<uint32_t, 4> b_seq = {1u, 5u, 13u, 5u};
        const uint32_t topk = 6u;
        double worst_norm_err = 0.0;
        double worst_cos = 1.0;

        for (uint32_t step = 0u; step < 16u; ++step) {
            const uint32_t B = b_seq[step % b_seq.size()];
            std::vector<float> x_in(static_cast<size_t>(B) * dim);
            for (float& v : x_in) v = rand_sym(rng) * 0.25f;
            std::vector<uint32_t> exp_ids(static_cast<size_t>(B) * topk);
            std::vector<float> exp_wts(static_cast<size_t>(B) * topk, 1.0f / static_cast<float>(topk));
            for (uint32_t b = 0u; b < B; ++b) {
                for (uint32_t k = 0u; k < topk; ++k) {
                    exp_ids[static_cast<size_t>(b) * topk + k] = (step * 3u + b * 2u + k * 7u) % n_exp;
                }
            }

            std::vector<float> y_gpu(static_cast<size_t>(B) * dim, 0.0f);
            std::vector<float> y_cpu(static_cast<size_t>(B) * dim, 0.0f);
            CHECK(cuda_moe->run_moe(layer, x_in.data(), exp_ids.data(), exp_wts.data(), B, topk, 10.0f, 1.5f, y_gpu.data()));
            strix::ds41::ds41_htq2_soa_moe_cpu(layer, x_in.data(), exp_ids.data(), exp_wts.data(), B, topk, 10.0f, 1.5f, y_cpu.data());

            double max_abs = 0.0, l1 = 0.0, dot = 0.0, ng = 0.0, nc = 0.0;
            for (size_t i = 0; i < y_cpu.size(); ++i) {
                CHECK(std::isfinite(y_gpu[i]));
                max_abs = std::max(max_abs, std::fabs(static_cast<double>(y_gpu[i]) - y_cpu[i]));
                l1 += std::fabs(static_cast<double>(y_cpu[i]));
                dot += static_cast<double>(y_gpu[i]) * y_cpu[i];
                ng += static_cast<double>(y_gpu[i]) * y_gpu[i];
                nc += static_cast<double>(y_cpu[i]) * y_cpu[i];
            }
            const double mean_mag = l1 / static_cast<double>(y_cpu.size());
            const double norm_err = max_abs / (1.0 + mean_mag);
            const double cos = dot / (std::sqrt(ng) * std::sqrt(nc) + 1e-12);
            worst_norm_err = std::max(worst_norm_err, norm_err);
            worst_cos = std::min(worst_cos, cos);
            // GPU runs unquantized FP32 mid_rot while CPU quantizes mid_rot to Q8_64 (exact FP64-vs-Q8_64 cos on step 4 is 0.9993924).
            CHECK(norm_err < 2.5e-2 && cos > 0.9993);
        }
        // Verify zero VRAM slot corruption after 16 steps of Clock-LFU eviction + promotions, plus exact prewarmed 6-expert GPU parity.
        if (auto cuda_ref = strix::ds41::create_ds41_cuda_moe_backend(dll_path, 0, 1024u, &err)) {
            uint32_t chk_rng = 0x12345678u;
            std::vector<float> x_chk(dim);
            for (float& v : x_chk) v = rand_sym(chk_rng) * 0.25f;
            const std::array<uint32_t, 6> chk_ids = {12u, 19u, 26u, 33u, 0u, 7u};
            const std::vector<float> chk_wts(topk, 1.0f / static_cast<float>(topk));
            for (uint32_t eid : chk_ids) {
                CHECK(cuda_ref->prewarm_expert((layer.cache_key_id() << 16) | eid, layer.get_expert_ptr(eid)));
            }
            std::vector<float> y_churn(dim, 0.0f), y_ref_gpu(dim, 0.0f), y_pw_gpu(dim, 0.0f);
            CHECK(cuda_moe->run_moe(layer, x_chk.data(), chk_ids.data(), chk_wts.data(), 1u, topk, 10.0f, 1.5f, y_churn.data()));
            CHECK(cuda_ref->run_moe(layer, x_chk.data(), chk_ids.data(), chk_wts.data(), 1u, topk, 10.0f, 1.5f, y_ref_gpu.data()));
            double dot_g = 0.0, ng_c = 0.0, nr_g = 0.0, max_split_diff = 0.0, l1_g = 0.0;
            for (size_t i = 0; i < dim; ++i) {
                max_split_diff = std::max(max_split_diff, std::fabs(static_cast<double>(y_churn[i]) - y_ref_gpu[i]));
                l1_g += std::fabs(static_cast<double>(y_ref_gpu[i]));
                dot_g += static_cast<double>(y_churn[i]) * y_ref_gpu[i];
                ng_c += static_cast<double>(y_churn[i]) * y_churn[i];
                nr_g += static_cast<double>(y_ref_gpu[i]) * y_ref_gpu[i];
            }
            const double split_cos = dot_g / (std::sqrt(ng_c) * std::sqrt(nr_g) + 1e-12);
            const double split_norm_err = max_split_diff / (1.0 + l1_g / static_cast<double>(dim));
            CHECK(split_norm_err < 2.5e-2 && split_cos > 0.9993);

            if (auto cuda_pw = strix::ds41::create_ds41_cuda_moe_backend(dll_path, 0, 1024u, &err)) {
                for (uint32_t eid : chk_ids) {
                    CHECK(cuda_pw->prewarm_expert((layer.cache_key_id() << 16) | eid, layer.get_expert_ptr(eid)));
                }
                CHECK(cuda_pw->run_moe(layer, x_chk.data(), chk_ids.data(), chk_wts.data(), 1u, topk, 10.0f, 1.5f, y_pw_gpu.data()));
                double dot_pw = 0.0, n_pw = 0.0, max_pw_diff = 0.0;
                for (size_t i = 0; i < dim; ++i) {
                    max_pw_diff = std::max(max_pw_diff, std::fabs(static_cast<double>(y_pw_gpu[i]) - y_ref_gpu[i]));
                    dot_pw += static_cast<double>(y_pw_gpu[i]) * y_ref_gpu[i];
                    n_pw += static_cast<double>(y_pw_gpu[i]) * y_pw_gpu[i];
                }
                const double cos_pw = dot_pw / (std::sqrt(n_pw) * std::sqrt(nr_g) + 1e-12);
                CHECK(cos_pw > 0.999999 && max_pw_diff < 1e-5);
            }
        }
        std::printf("[test_ds41_runtime] CUDA 16-step Split-MoE & Clock-LFU eviction parity | worst_norm_err=%.3e worst_cos=%.7f OK\n",
                    worst_norm_err, worst_cos);

        // Overlapped GPU MoE + Shared Experts parity (B=5, dim=5120, inter=2304)
        {
            const uint32_t sB = 5u;
            const uint32_t sr1 = inter / 32u, sc1 = dim / 32u;
            const uint32_t sr2 = dim / 32u, sc2 = inter / 32u;
            std::vector<uint8_t> sw1_w(static_cast<size_t>(inter) * dim), sw1_s(static_cast<size_t>(sr1) * sc1);
            std::vector<uint8_t> sw3_w(static_cast<size_t>(inter) * dim), sw3_s(static_cast<size_t>(sr1) * sc1);
            std::vector<uint8_t> sw2_w(static_cast<size_t>(dim) * inter), sw2_s(static_cast<size_t>(sr2) * sc2);
            for (size_t i = 0; i < sw1_w.size(); ++i) {
                sw1_w[i] = f32_to_e4m3fn(((i % 9u) - 4.0f) * 0.15f);
                sw3_w[i] = f32_to_e4m3fn((((i + 3u) % 9u) - 4.0f) * 0.15f);
                sw2_w[i] = f32_to_e4m3fn((((i + 5u) % 9u) - 4.0f) * 0.15f);
            }
            for (uint8_t& s : sw1_s) s = 126u;
            for (uint8_t& s : sw3_s) s = 126u;
            for (uint8_t& s : sw2_s) s = 126u;
            strix::ds41::Ds41TensorView vw1{"F8_E4M3", {inter, dim}, sw1_w.data(), sw1_w.size()};
            strix::ds41::Ds41TensorView vs1{"F8_E8M0", {sr1, sc1}, sw1_s.data(), sw1_s.size()};
            strix::ds41::Ds41TensorView vw3{"F8_E4M3", {inter, dim}, sw3_w.data(), sw3_w.size()};
            strix::ds41::Ds41TensorView vs3{"F8_E8M0", {sr1, sc1}, sw3_s.data(), sw3_s.size()};
            strix::ds41::Ds41TensorView vw2{"F8_E4M3", {dim, inter}, sw2_w.data(), sw2_w.size()};
            strix::ds41::Ds41TensorView vs2{"F8_E8M0", {sr2, sc2}, sw2_s.data(), sw2_s.size()};

            auto sh_cuda = strix::ds41::create_ds41_cuda_moe_backend(dll_path, 0, 6144u, &err);
            if (sh_cuda) {
                std::vector<float> sx(static_cast<size_t>(sB) * dim);
                for (float& v : sx) v = rand_sym(rng) * 0.2f;
                std::vector<uint32_t> eids(static_cast<size_t>(sB) * topk);
                std::vector<float> ewts(static_cast<size_t>(sB) * topk, 1.0f / static_cast<float>(topk));
                for (uint32_t b = 0u; b < sB; ++b) {
                    for (uint32_t k = 0u; k < topk; ++k) eids[b * topk + k] = (b * 5u + k * 7u) % n_exp;
                }
                std::vector<float> y_gpu(static_cast<size_t>(sB) * dim, 0.0f);
                bool shared_done = false;
                CHECK(sh_cuda->run_moe_with_shared(layer, sx.data(), eids.data(), ewts.data(),
                                                   sB, topk, 10.0f, 1.5f,
                                                   &vw1, &vs1, &vw3, &vs3, &vw2, &vs2, inter,
                                                   y_gpu.data(), &shared_done));
                CHECK(shared_done);

                std::vector<float> y_cpu(static_cast<size_t>(sB) * dim, 0.0f);
                strix::ds41::ds41_htq2_soa_moe_cpu(layer, sx.data(), eids.data(), ewts.data(), sB, topk, 10.0f, 1.5f, y_cpu.data());
                std::vector<float> sg(sB * inter), su(sB * inter), smid(sB * inter), sout(sB * dim);
                CHECK(strix::ds41::ds41_tensor_matvec_batch(&vw1, &vs1, sx.data(), dim, 0u, sg.data(), inter, 0u, inter, dim, 0u, sB));
                CHECK(strix::ds41::ds41_tensor_matvec_batch(&vw3, &vs3, sx.data(), dim, 0u, su.data(), inter, 0u, inter, dim, 0u, sB));
                for (size_t i = 0; i < smid.size(); ++i) smid[i] = strix::ds41_clamped_swiglu(sg[i], su[i], 10.0f);
                CHECK(strix::ds41::ds41_tensor_matvec_batch(&vw2, &vs2, smid.data(), inter, 0u, sout.data(), dim, 0u, dim, inter, 0u, sB));
                for (size_t i = 0; i < y_cpu.size(); ++i) y_cpu[i] += sout[i];

                double dot = 0.0, ng = 0.0, nc = 0.0;
                for (size_t i = 0; i < y_cpu.size(); ++i) {
                    dot += static_cast<double>(y_gpu[i]) * y_cpu[i];
                    ng += static_cast<double>(y_gpu[i]) * y_gpu[i];
                    nc += static_cast<double>(y_cpu[i]) * y_cpu[i];
                }
                const double sh_cos = dot / (std::sqrt(ng) * std::sqrt(nc) + 1e-12);
                CHECK(sh_cos >= 0.99985);
                std::printf("[test_ds41_runtime] CUDA overlapped MoE+Shared B=5 parity | cos=%.7f OK\n", sh_cos);
            }
        }
    }

    std::error_code ec;
    std::filesystem::remove(strixe_path, ec);

    // 2048 MiB budget -> 256 MiB dense arena for grouped strided FP8 (wo_a pattern) and B=11 BF16 parity.
    auto cuda_owner = strix::ds41::create_ds41_cuda_moe_backend(dll_path, 0, 2048u, &err);
    CHECK(cuda_owner != nullptr);
    auto* db = strix::ds41::get_ds41_cuda_dense_backend(cuda_owner.get());
    CHECK(db != nullptr);

    uint32_t drng = 0x55779911u;
    const uint32_t g_count = 4u, g_rows = 64u, g_cols = 64u, fp8_B = 5u;
    const uint32_t tot_rows = g_count * g_rows;
    const uint32_t tot_cols = g_count * g_cols;
    std::vector<uint8_t> fw(static_cast<size_t>(tot_rows) * g_cols);
    std::vector<uint8_t> fs((tot_rows / 32u) * (g_cols / 32u));
    std::vector<float> fx(static_cast<size_t>(fp8_B) * tot_cols);
    for (float& v : fx) v = rand_sym(drng) * 0.5f;
    for (size_t i = 0; i < fs.size(); ++i) fs[i] = static_cast<uint8_t>(125u + (i % 5u));
    for (size_t i = 0; i < fw.size(); ++i) fw[i] = f32_to_e4m3fn(((i % 7u) - 3.0f) * 0.25f);

    strix::ds41::Ds41TensorView vw_fp8{"F8_E4M3", {tot_rows, g_cols}, fw.data(), fw.size()};
    strix::ds41::Ds41TensorView vs_fp8{"F8_E8M0", {tot_rows / 32u, g_cols / 32u}, fs.data(), fs.size()};
    std::vector<float> y_cuda_fp8(static_cast<size_t>(fp8_B) * tot_rows, 0.0f);
    std::vector<float> y_cpu_fp8(static_cast<size_t>(fp8_B) * tot_rows, 0.0f);
    for (uint32_t g = 0u; g < g_count; ++g) {
        CHECK(db->matvec_batch(&vw_fp8, &vs_fp8, fx.data(), tot_cols, g * g_cols,
                               y_cuda_fp8.data(), tot_rows, g * g_rows, g_rows, g_cols, g * g_rows, fp8_B));
        CHECK(strix::ds41::ds41_tensor_matvec_batch(&vw_fp8, &vs_fp8, fx.data(), tot_cols, g * g_cols,
                                                    y_cpu_fp8.data(), tot_rows, g * g_rows, g_rows, g_cols, g * g_rows, fp8_B));
    }
    double fp8_diff = 0.0, fp8_l1 = 0.0, fp8_dot = 0.0, fp8_ng = 0.0, fp8_nc = 0.0;
    for (size_t i = 0; i < y_cpu_fp8.size(); ++i) {
        fp8_diff = std::max(fp8_diff, std::fabs(static_cast<double>(y_cuda_fp8[i]) - y_cpu_fp8[i]));
        fp8_l1 += std::fabs(static_cast<double>(y_cuda_fp8[i]));
        fp8_dot += static_cast<double>(y_cuda_fp8[i]) * y_cpu_fp8[i];
        fp8_ng += static_cast<double>(y_cuda_fp8[i]) * y_cuda_fp8[i];
        fp8_nc += static_cast<double>(y_cpu_fp8[i]) * y_cpu_fp8[i];
    }
    const double fp8_mean_mag = fp8_l1 / static_cast<double>(y_cpu_fp8.size());
    const double fp8_norm_err = fp8_diff / (1.0 + fp8_mean_mag);
    const double fp8_cos = fp8_dot / (std::sqrt(fp8_ng) * std::sqrt(fp8_nc) + 1e-12);
    CHECK(fp8_cos >= 0.9999 && fp8_norm_err < 5e-3);

    const uint32_t bf_B = 11u, bf_rows = 128u, bf_cols = 256u;
    std::vector<uint16_t> bw(static_cast<size_t>(bf_rows) * bf_cols);
    std::vector<float> bx(static_cast<size_t>(bf_B) * bf_cols);
    for (float& v : bx) v = rand_sym(drng) * 0.5f;
    for (uint16_t& h : bw) {
        const float v = rand_sym(drng) * 0.5f;
        uint32_t bits = 0u;
        std::memcpy(&bits, &v, 4u);
        h = static_cast<uint16_t>(bits >> 16);
    }
    strix::ds41::Ds41TensorView vw_bf{"BF16", {bf_rows, bf_cols}, reinterpret_cast<const uint8_t*>(bw.data()), bw.size() * 2u};
    std::vector<float> y_cuda_bf(static_cast<size_t>(bf_B) * bf_rows, 0.0f);
    std::vector<float> y_cpu_bf(static_cast<size_t>(bf_B) * bf_rows, 0.0f);
    CHECK(db->matvec_batch(&vw_bf, nullptr, bx.data(), bf_cols, 0u, y_cuda_bf.data(), bf_rows, 0u, bf_rows, bf_cols, 0u, bf_B));
    CHECK(strix::ds41::ds41_tensor_matvec_batch(&vw_bf, nullptr, bx.data(), bf_cols, 0u, y_cpu_bf.data(), bf_rows, 0u, bf_rows, bf_cols, 0u, bf_B));
    double bf_diff = 0.0;
    for (size_t i = 0; i < y_cpu_bf.size(); ++i) {
        bf_diff = std::max(bf_diff, std::fabs(static_cast<double>(y_cuda_bf[i]) - y_cpu_bf[i]));
    }
    CHECK(bf_diff < 1e-4);
    std::printf("[test_ds41_runtime] CUDA grouped FP8 (diff=%.3e) + B=11 BF16 dense matvec (diff=%.3e) OK\n", fp8_diff, bf_diff);

    // CUDA vec4 FP8, fused qkv_proj, and fused o_proj parity
    {
        const uint32_t fB = 5u, f_dim = 512u, f_qlr = 256u, f_qout = 512u, f_kvd = 128u;
        const uint32_t og = 4u, g_in = 128u, o_rank = 64u;
        auto make_fp8 = [&](uint32_t rows, uint32_t cols, std::vector<uint8_t>& w, std::vector<uint8_t>& s) {
            w.resize(static_cast<size_t>(rows) * cols);
            s.resize((rows / 32u) * (cols / 32u));
            for (size_t i = 0; i < w.size(); ++i) w[i] = f32_to_e4m3fn(rand_sym(drng) * 0.4f);
            for (size_t i = 0; i < s.size(); ++i) s[i] = static_cast<uint8_t>(125u + (i % 4u));
        };
        std::vector<uint8_t> wqa_w, wqa_s, wqb_w, wqb_s, wkv_w, wkv_s, woa_w, woa_s, wob_w, wob_s;
        make_fp8(f_qlr, f_dim, wqa_w, wqa_s);
        make_fp8(f_qout, f_qlr, wqb_w, wqb_s);
        make_fp8(f_kvd, f_dim, wkv_w, wkv_s);
        make_fp8(og * o_rank, g_in, woa_w, woa_s);
        make_fp8(f_dim, og * o_rank, wob_w, wob_s);
        std::vector<uint16_t> qn_bf16(f_qlr);
        for (uint16_t& h : qn_bf16) {
            const float v = 0.8f + rand_sym(drng) * 0.3f;
            uint32_t bits = 0u; std::memcpy(&bits, &v, 4u);
            h = static_cast<uint16_t>(bits >> 16);
        }

        strix::ds41::Ds41TensorView tv_wqa{"F8_E4M3", {f_qlr, f_dim}, wqa_w.data(), wqa_w.size()};
        strix::ds41::Ds41TensorView tv_wqas{"F8_E8M0", {f_qlr / 32u, f_dim / 32u}, wqa_s.data(), wqa_s.size()};
        strix::ds41::Ds41TensorView tv_qn{"BF16", {f_qlr}, reinterpret_cast<const uint8_t*>(qn_bf16.data()), qn_bf16.size() * 2u};
        strix::ds41::Ds41TensorView tv_wqb{"F8_E4M3", {f_qout, f_qlr}, wqb_w.data(), wqb_w.size()};
        strix::ds41::Ds41TensorView tv_wqbs{"F8_E8M0", {f_qout / 32u, f_qlr / 32u}, wqb_s.data(), wqb_s.size()};
        strix::ds41::Ds41TensorView tv_wkv{"F8_E4M3", {f_kvd, f_dim}, wkv_w.data(), wkv_w.size()};
        strix::ds41::Ds41TensorView tv_wkvs{"F8_E8M0", {f_kvd / 32u, f_dim / 32u}, wkv_s.data(), wkv_s.size()};
        strix::ds41::Ds41TensorView tv_woa{"F8_E4M3", {og * o_rank, g_in}, woa_w.data(), woa_w.size()};
        strix::ds41::Ds41TensorView tv_woas{"F8_E8M0", {(og * o_rank) / 32u, g_in / 32u}, woa_s.data(), woa_s.size()};
        strix::ds41::Ds41TensorView tv_wob{"F8_E4M3", {f_dim, og * o_rank}, wob_w.data(), wob_w.size()};
        strix::ds41::Ds41TensorView tv_wobs{"F8_E8M0", {f_dim / 32u, (og * o_rank) / 32u}, wob_s.data(), wob_s.size()};

        std::vector<float> hx(fB * f_dim);
        for (float& v : hx) v = rand_sym(drng) * 0.5f;
        std::vector<float> q_gpu(fB * f_qout), kv_gpu(fB * f_kvd), qn_gpu(fB * f_qlr);
        CHECK(db->qkv_proj(&tv_wqa, &tv_wqas, &tv_qn, &tv_wqb, &tv_wqbs, &tv_wkv, &tv_wkvs,
                           hx.data(), fB, f_dim, f_qlr, f_qout, f_kvd,
                           q_gpu.data(), kv_gpu.data(), qn_gpu.data()));

        std::vector<float> qcomp_cpu(fB * f_qlr), qn_cpu(fB * f_qlr), q_cpu(fB * f_qout), kv_cpu(fB * f_kvd);
        CHECK(strix::ds41::ds41_tensor_matvec_batch(&tv_wqa, &tv_wqas, hx.data(), f_dim, 0u, qcomp_cpu.data(), f_qlr, 0u, f_qlr, f_dim, 0u, fB));
        for (uint32_t b = 0u; b < fB; ++b) {
            strix::ds41::ds41_rmsnorm_bf16(qcomp_cpu.data() + b * f_qlr, qn_bf16.data(), qn_cpu.data() + b * f_qlr, f_qlr, 1e-20f);
        }
        CHECK(strix::ds41::ds41_tensor_matvec_batch(&tv_wqb, &tv_wqbs, qn_cpu.data(), f_qlr, 0u, q_cpu.data(), f_qout, 0u, f_qout, f_qlr, 0u, fB));
        CHECK(strix::ds41::ds41_tensor_matvec_batch(&tv_wkv, &tv_wkvs, hx.data(), f_dim, 0u, kv_cpu.data(), f_kvd, 0u, f_kvd, f_dim, 0u, fB));

        std::vector<float> o_gpu(fB * f_dim), ol_cpu(fB * og * o_rank, 0.0f), o_cpu(fB * f_dim, 0.0f);
        CHECK(db->o_proj(&tv_woa, &tv_woas, &tv_wob, &tv_wobs, q_gpu.data(), fB, og, g_in, o_rank, f_dim, o_gpu.data()));
        strix::ds41::ds41_fp8_grouped_matvec_batch(woa_w.data(), woa_s.data(), g_in / 32u,
                                                   q_gpu.data(), og * g_in, 0u, g_in,
                                                   ol_cpu.data(), og * o_rank, 0u, o_rank, og, fB);
        CHECK(strix::ds41::ds41_tensor_matvec_batch(&tv_wob, &tv_wobs, ol_cpu.data(), og * o_rank, 0u, o_cpu.data(), f_dim, 0u, f_dim, og * o_rank, 0u, fB));

        auto calc_cos = [](const std::vector<float>& a, const std::vector<float>& b) {
            double d = 0.0, na = 0.0, nb = 0.0;
            for (size_t i = 0; i < a.size(); ++i) {
                d += static_cast<double>(a[i]) * b[i];
                na += static_cast<double>(a[i]) * a[i];
                nb += static_cast<double>(b[i]) * b[i];
            }
            return d / (std::sqrt(na) * std::sqrt(nb) + 1e-12);
        };
        const double q_cos = calc_cos(q_gpu, q_cpu);
        const double kv_cos = calc_cos(kv_gpu, kv_cpu);
        const double o_cos = calc_cos(o_gpu, o_cpu);
        CHECK(q_cos >= 0.9999 && kv_cos >= 0.9999 && o_cos >= 0.9999);
        std::printf("[test_ds41_runtime] CUDA fused qkv_proj + o_proj parity | q_cos=%.7f kv_cos=%.7f o_cos=%.7f OK\n",
                    q_cos, kv_cos, o_cos);
    }
#endif
}

void test_vnni_q8_lmhead_and_b9_dspark(const std::filesystem::path& tmp_dir) {
    uint32_t rng = 0x2468ACE1u;

    // 1. Q8_64 quantized matvec vs BF16 matvec (LM head accuracy & exact argmax parity)
    {
        const uint32_t rows = 256u;
        const uint32_t cols = 256u;
        const uint32_t B = 5u;
        std::vector<float> w_f32(static_cast<size_t>(rows) * cols);
        for (float& v : w_f32) v = rand_sym(rng) * 0.5f;
        std::vector<float> x(static_cast<size_t>(B) * cols);
        for (float& v : x) v = rand_sym(rng) * 0.5f;
        // Ensure distinct winner gap on each batch row so argmax comparison is decisive.
        for (uint32_t b = 0u; b < B; ++b) {
            const uint32_t win_r = (b * 41u + 7u) % rows;
            for (uint32_t c = 0u; c < cols; ++c) {
                w_f32[static_cast<size_t>(win_r) * cols + c] += 0.35f * x[static_cast<size_t>(b) * cols + c];
            }
        }

        std::vector<uint16_t> w_bf16(w_f32.size());
        strix::ds41::ds41_f32_to_bf16(w_f32.data(), w_bf16.data(), w_f32.size());
        strix::ds41::Ds41TensorView tv;
        tv.dtype = "BF16";
        tv.shape = {rows, cols};
        tv.ptr = reinterpret_cast<const uint8_t*>(w_bf16.data());
        tv.nbytes = w_bf16.size() * sizeof(uint16_t);

        std::vector<int8_t> w_q8;
        std::vector<float> w_sc;
        CHECK(strix::ds41::ds41_q8_64_quantize_matrix(&tv, w_q8, w_sc));

        std::vector<float> y_bf(static_cast<size_t>(B) * rows, 0.0f);
        std::vector<float> y_q8(static_cast<size_t>(B) * rows, 0.0f);
        strix::ds41::ds41_bf16_matvec_batch(w_bf16.data(), x.data(), cols, 0u,
                                            y_bf.data(), rows, 0u, rows, cols, 0u, B);
        strix::ds41::ds41_q8_64_matvec_batch(w_q8.data(), w_sc.data(), x.data(), cols, 0u,
                                             y_q8.data(), rows, 0u, rows, cols, B);

        double min_cos = 1.0;
        for (uint32_t b = 0u; b < B; ++b) {
            double dot = 0.0, nb = 0.0, nq = 0.0;
            uint32_t arg_bf = 0u, arg_q8 = 0u;
            float best_bf = -1e30f, best_q8 = -1e30f;
            for (uint32_t r = 0u; r < rows; ++r) {
                const float vb = y_bf[static_cast<size_t>(b) * rows + r];
                const float vq = y_q8[static_cast<size_t>(b) * rows + r];
                dot += static_cast<double>(vb) * vq;
                nb += static_cast<double>(vb) * vb;
                nq += static_cast<double>(vq) * vq;
                if (vb > best_bf) { best_bf = vb; arg_bf = r; }
                if (vq > best_q8) { best_q8 = vq; arg_q8 = r; }
            }
            const double cos = dot / (std::sqrt(nb) * std::sqrt(nq) + 1e-12);
            min_cos = std::min(min_cos, cos);
            CHECK(cos >= 0.99995);
            CHECK(arg_q8 == arg_bf);
        }
        std::printf("[test_ds41_runtime] Q8_64 matvec parity vs BF16 (min_cos=%.6f, VNNI=%d, BF16=%d) OK\n",
                    min_cos,
                    strix::ds41::ds41_cpu_has_avx512_vnni() ? 1 : 0,
                    strix::ds41::ds41_cpu_has_avx512_bf16() ? 1 : 0);
    }

    // 2. Fused grouped FP8 matvec vs 8 separate ds41_fp8_e4m3_ue8m0_matvec_batch calls across finite codes
    {
        const uint32_t o_groups = 8u;
        const uint32_t g_rows = 32u;
        const uint32_t g_cols = 64u;
        const uint32_t B = 5u;
        const uint32_t total_rows = o_groups * g_rows;
        const uint32_t total_cols = o_groups * g_cols;
        const uint32_t sr = total_rows / 32u;
        const uint32_t sc = g_cols / 32u;

        std::vector<uint8_t> w_raw(static_cast<size_t>(total_rows) * g_cols);
        for (size_t i = 0; i < w_raw.size(); ++i) {
            uint8_t c = static_cast<uint8_t>((i * 17u + 5u) & 0xFFu);
            if ((c & 0x7Fu) == 0x7Fu) c = 0u; // skip E4M3FN NaN encodings
            w_raw[i] = c;
        }
        std::vector<uint8_t> s_raw(static_cast<size_t>(sr) * sc);
        for (uint32_t rb = 0u; rb < sr; ++rb) {
            for (uint32_t b = 0u; b < sc; ++b) {
                s_raw[rb * sc + b] = static_cast<uint8_t>(124u + ((rb + b) % 7u));
            }
        }
        std::vector<float> x_in(static_cast<size_t>(B) * total_cols);
        for (float& v : x_in) v = rand_sym(rng) * 0.5f;

        std::vector<float> y_grp(static_cast<size_t>(B) * total_rows, 0.0f);
        std::vector<float> y_ref(static_cast<size_t>(B) * total_rows, 0.0f);
        strix::ds41::ds41_fp8_grouped_matvec_batch(w_raw.data(), s_raw.data(), sc,
                                                   x_in.data(), total_cols, 0u, g_cols,
                                                   y_grp.data(), total_rows, 0u, g_rows, o_groups, B);
        for (uint32_t g = 0u; g < o_groups; ++g) {
            strix::ds41::ds41_fp8_e4m3_ue8m0_matvec_batch(w_raw.data(), s_raw.data(), sc,
                                                            x_in.data(), total_cols, g * g_cols,
                                                            y_ref.data(), total_rows, g * g_rows,
                                                            g_rows, g_cols, g * g_rows, B);
        }
        double max_abs = 0.0;
        for (size_t i = 0; i < y_grp.size(); ++i) {
            max_abs = std::max(max_abs, std::fabs(static_cast<double>(y_grp[i]) - y_ref[i]));
        }
        CHECK(max_abs < 1e-4);
        std::printf("[test_ds41_runtime] Grouped FP8 wo_a matvec parity (max_abs=%.3e) OK\n", max_abs);

        // Also check Q8_64 quantization of an F8_E4M3 x F8_E8M0 matrix (used for DSpark draft_head)
        std::vector<uint8_t> w_fp8_norm(w_raw.size());
        std::vector<uint8_t> s_fp8_norm(s_raw.size());
        for (size_t i = 0; i < w_fp8_norm.size(); ++i) {
            w_fp8_norm[i] = f32_to_e4m3fn(rand_sym(rng) * 0.75f);
        }
        for (uint32_t rb = 0u; rb < sr; ++rb) {
            for (uint32_t b = 0u; b < sc; ++b) {
                s_fp8_norm[rb * sc + b] = static_cast<uint8_t>(125u + ((rb + b) % 4u));
            }
        }
        strix::ds41::Ds41TensorView w_tv, s_tv;
        w_tv.dtype = "F8_E4M3";
        w_tv.shape = {total_rows, g_cols};
        w_tv.ptr = w_fp8_norm.data();
        w_tv.nbytes = w_fp8_norm.size();
        s_tv.dtype = "F8_E8M0";
        s_tv.shape = {sr, sc};
        s_tv.ptr = s_fp8_norm.data();
        s_tv.nbytes = s_fp8_norm.size();
        std::vector<int8_t> fp8_q8;
        std::vector<float> fp8_sc;
        CHECK(strix::ds41::ds41_q8_64_quantize_matrix(&w_tv, fp8_q8, fp8_sc, &s_tv));
        std::vector<float> y_fp8_ref(static_cast<size_t>(B) * total_rows, 0.0f);
        std::vector<float> y_fp8_q8(static_cast<size_t>(B) * total_rows, 0.0f);
        strix::ds41::ds41_fp8_e4m3_ue8m0_matvec_batch(w_fp8_norm.data(), s_fp8_norm.data(), sc,
                                                      x_in.data(), total_cols, 0u,
                                                      y_fp8_ref.data(), total_rows, 0u,
                                                      total_rows, g_cols, 0u, B);
        strix::ds41::ds41_q8_64_matvec_batch(fp8_q8.data(), fp8_sc.data(),
                                             x_in.data(), total_cols, 0u,
                                             y_fp8_q8.data(), total_rows, 0u,
                                             total_rows, g_cols, B);
        double min_fp8_q8_cos = 1.0;
        for (uint32_t b = 0u; b < B; ++b) {
            double d = 0.0, na = 0.0, nb2 = 0.0;
            for (uint32_t r = 0u; r < total_rows; ++r) {
                const float va = y_fp8_ref[static_cast<size_t>(b) * total_rows + r];
                const float vb = y_fp8_q8[static_cast<size_t>(b) * total_rows + r];
                d += static_cast<double>(va) * vb;
                na += static_cast<double>(va) * va;
                nb2 += static_cast<double>(vb) * vb;
            }
            const double c = d / (std::sqrt(na) * std::sqrt(nb2) + 1e-12);
            min_fp8_q8_cos = std::min(min_fp8_q8_cos, c);
            CHECK(c >= 0.9999);
        }
        std::printf("[test_ds41_runtime] FP8->Q8_64 quantize parity (min_cos=%.6f) OK\n", min_fp8_q8_cos);
    }

    // 3. Adaptive B=9 DSpark + Q8_64 markov_head + chain KV speculative exact greedy parity
    {
        const auto d_dir = tmp_dir / "dspark_b9_synth";
        const auto core_dir = d_dir / "core";
        const auto ds_dir = d_dir / "dspark";
        std::filesystem::create_directories(core_dir);
        std::filesystem::create_directories(ds_dir);

        const uint32_t dim = 128u, inter = 64u, kv_dim = 64u, n_heads = 2u, q_lora = 64u, o_lora = 64u;
        const uint32_t n_exp = 8u, vocab = 64u, mrank = 64u;

        for (uint32_t lid = 0u; lid < 3u; ++lid) {
            write_synth_layer_files(d_dir, lid, dim, inter, kv_dim, n_heads, q_lora, o_lora, n_exp, (lid == 1u), 2u, 32u, 0x9000u + lid * 97u);
            write_synth_layer_files(ds_dir, lid, dim, inter, kv_dim, n_heads, q_lora, o_lora, 4u, false, 2u, 32u, 0xA000u + lid * 97u);
        }

        auto rvec = [&](size_t n, float sc) {
            std::vector<float> v(n);
            for (size_t i = 0; i < n; ++i) v[i] = rand_sym(rng) * sc;
            return v;
        };
        std::vector<float> emb = rvec(vocab * dim, 0.25f), fnorm(dim, 1.0f), head = rvec(vocab * dim, 0.05f);
        write_raw_safetensors_doc(core_dir / "embed.safetensors", {
            {"embed.weight", "F32", {vocab, dim}, emb.data(), emb.size() * 4u}
        });
        write_raw_safetensors_doc(core_dir / "head.safetensors", {
            {"norm.weight", "F32", {dim}, fnorm.data(), fnorm.size() * 4u},
            {"head.weight", "F32", {vocab, dim}, head.data(), head.size() * 4u}
        });

        std::vector<float> main_proj = rvec(dim * (3u * dim), 0.1f), main_norm(dim, 1.0f);
        std::vector<float> mk_emb = rvec(vocab * mrank, 0.05f), mk_head = rvec(vocab * mrank, 0.05f), conf_proj = rvec(dim + mrank, 0.05f);
        // Strongly peak token 7 (>2) via markov_head so p1 >= 0.55 triggers adaptive B=9 block chaining.
        for (uint32_t v = 0u; v < vocab; ++v) mk_emb[static_cast<size_t>(v) * mrank] = 8.0f;
        mk_head[static_cast<size_t>(7u) * mrank] = 2.0f;
        write_raw_safetensors_doc(ds_dir / "dspark_heads.safetensors", {
            {"main_proj.weight", "F32", {dim, static_cast<int64_t>(3u * dim)}, main_proj.data(), main_proj.size() * 4u},
            {"main_norm.weight", "F32", {dim}, main_norm.data(), main_norm.size() * 4u},
            {"final_norm.weight", "F32", {dim}, fnorm.data(), fnorm.size() * 4u},
            {"markov_embed.weight", "F32", {vocab, mrank}, mk_emb.data(), mk_emb.size() * 4u},
            {"markov_head.weight", "F32", {vocab, mrank}, mk_head.data(), mk_head.size() * 4u},
            {"conf_proj.weight", "F32", {static_cast<int64_t>(dim + mrank)}, conf_proj.data(), conf_proj.size() * 4u},
            {"draft_head.weight", "F32", {vocab, dim}, head.data(), head.size() * 4u}
        });

        strix::ds41::Ds41Config cfg;
        cfg.dim = dim; cfg.moe_inter_dim = inter; cfg.n_layers = 3u;
        cfg.n_routed_experts = n_exp; cfg.n_hot_experts = n_exp; cfg.topk = 2u;
        cfg.vocab_size = vocab; cfg.sliding_window = 32u; cfg.kv_head_dim = kv_dim;
        cfg.index_n_heads = 2u; cfg.index_head_dim = 32u; cfg.index_topk = 4u;
        cfg.candidate_source_layer = 99u;
        cfg.kv_source_layers = {1u, 99u, 99u, 99u};
        cfg.index_source_layers = {1u, 99u, 99u, 99u, 99u, 99u, 99u, 99u};
        cfg.compress_ratios.fill(0u);
        cfg.compress_ratios[1] = 2u;

        strix::ds41::Ds41DSparkConfig dcfg;
        dcfg.n_mtp_layers = 3u; dcfg.dspark_block_size = 5u; dcfg.n_draft_tokens = 4u;
        dcfg.topk = 2u; dcfg.sliding_window = 32u; dcfg.noise_token_id = 63u; dcfg.markov_rank = mrank;
        dcfg.target_layers = {0u, 1u, 2u};

        std::string err;
        strix::ds41::Ds41EmbedTable etbl;
        strix::ds41::Ds41LmHead lm;
        CHECK(etbl.load(d_dir.string(), &err));
        CHECK(lm.load(d_dir.string(), &err));

        const std::vector<uint32_t> prompt = {2u, 6u, 10u, 14u};
        strix::Ds41SampleParams greedy_sp{};
        greedy_sp.temperature = 0.0f;

        std::vector<uint32_t> ref_gen;
        {
            std::array<std::unique_ptr<strix::ds41::Ds41LayerRunner>, 3> runners;
            for (uint32_t l = 0u; l < 3u; ++l) {
                runners[l] = std::make_unique<strix::ds41::Ds41LayerRunner>(cfg);
                CHECK(runners[l]->init(l, d_dir.string(), &err));
            }
            strix::ds41::Ds41SharedAttnState sa;
            auto run_chunk = [&](const std::vector<uint32_t>& toks, uint32_t sp_pos, uint32_t& out_tok) {
                const uint32_t B = static_cast<uint32_t>(toks.size());
                std::vector<float> x, pm(B * 4u, 0.0f);
                for (uint32_t b = 0; b < B; ++b) pm[b * 4u] = 1.0f;
                CHECK(etbl.embed_tokens(toks.data(), B, dim, 4u, x, &err));
                for (uint32_t l = 0u; l < 3u; ++l) CHECK(runners[l]->forward(x.data(), B, sp_pos, nullptr, &err, pm.data(), &sa));
                float lg = 0.0f;
                CHECK(lm.forward_last(x.data(), pm.data(), B, out_tok, lg, greedy_sp, 0ull, nullptr, nullptr, &err));
            };
            uint32_t tok = 0u;
            run_chunk(prompt, 0u, tok);
            ref_gen.push_back(tok);
            for (uint32_t step = 0u; step < 14u; ++step) {
                run_chunk({tok}, static_cast<uint32_t>(prompt.size()) + step, tok);
                ref_gen.push_back(tok);
            }
        }

        std::vector<uint32_t> spec_gen;
        bool saw_b9 = false;
        {
            std::array<std::unique_ptr<strix::ds41::Ds41LayerRunner>, 3> runners;
            for (uint32_t l = 0u; l < 3u; ++l) {
                runners[l] = std::make_unique<strix::ds41::Ds41LayerRunner>(cfg);
                CHECK(runners[l]->init(l, d_dir.string(), &err));
            }
            strix::ds41::Ds41DSpark dspark;
            CHECK(dspark.init(ds_dir.string(), &etbl, cfg, dcfg, &err));
            strix::ds41::Ds41SharedAttnState sa;

            auto forward_tap = [&](const std::vector<uint32_t>& toks, uint32_t sp_pos,
                                   std::vector<float>& x, std::vector<float>& pm, std::vector<float>& mh) {
                const uint32_t B = static_cast<uint32_t>(toks.size());
                pm.assign(B * 4u, 0.0f);
                for (uint32_t b = 0; b < B; ++b) pm[b * 4u] = 1.0f;
                mh.assign(static_cast<size_t>(B) * 3u * dim, 0.0f);
                CHECK(etbl.embed_tokens(toks.data(), B, dim, 4u, x, &err));
                for (uint32_t l = 0u; l < 3u; ++l) {
                    for (uint32_t b = 0u; b < B; ++b) {
                        const float* xs = x.data() + static_cast<size_t>(b) * 4u * dim;
                        float* dst = mh.data() + (static_cast<size_t>(b) * 3u + l) * dim;
                        for (uint32_t d = 0u; d < dim; ++d) dst[d] = 0.25f * (xs[d] + xs[dim + d] + xs[2u * dim + d] + xs[3u * dim + d]);
                    }
                    CHECK(runners[l]->forward(x.data(), B, sp_pos, nullptr, &err, pm.data(), &sa));
                }
            };

            std::vector<float> x, pm, mh;
            forward_tap(prompt, 0u, x, pm, mh);
            uint32_t tok0 = 0u; float lg0 = 0.0f;
            CHECK(lm.forward_last(x.data(), pm.data(), static_cast<uint32_t>(prompt.size()), tok0, lg0, greedy_sp, 0ull, nullptr, nullptr, &err));
            spec_gen.push_back(tok0);
            CHECK(dspark.seed_kv(mh.data(), static_cast<uint32_t>(prompt.size()) - 1u, 0u, &err));
            uint32_t next_draft[9]{};
            uint32_t draft_len = 0u;
            CHECK(dspark.draft_block_adaptive(static_cast<uint32_t>(prompt.size()) - 1u,
                                              mh.data() + static_cast<size_t>(prompt.size() - 1u) * 3u * dim,
                                              tok0, greedy_sp, 23ull, nullptr, 9u, next_draft, draft_len, nullptr, nullptr, &err));
            if (draft_len == 9u) saw_b9 = true;
            uint32_t cur_pos = static_cast<uint32_t>(prompt.size());
            while (spec_gen.size() < 15u) {
                std::vector<uint32_t> batch(next_draft, next_draft + draft_len);
                forward_tap(batch, cur_pos, x, pm, mh);
                std::vector<float> logits;
                CHECK(lm.forward_batch(x.data(), pm.data(), draft_len, logits, &err));
                uint32_t emitted[9]{};
                uint32_t n_em = 0u;
                bool rejected = false;
                for (uint32_t m = 0u; m < draft_len - 1u; ++m) {
                    uint32_t tgt_tok = 0u; float tlg = 0.0f;
                    CHECK(strix::ds41::Ds41LmHead::sample_from_logits(
                        logits.data() + static_cast<size_t>(m) * vocab, vocab, greedy_sp, 0ull, nullptr, tgt_tok, tlg, nullptr));
                    if (tgt_tok == next_draft[m + 1u]) {
                        emitted[n_em++] = tgt_tok;
                    } else {
                        emitted[n_em++] = tgt_tok;
                        rejected = true;
                        break;
                    }
                }
                if (!rejected) {
                    uint32_t bonus = 0u; float blg = 0.0f;
                    CHECK(strix::ds41::Ds41LmHead::sample_from_logits(
                        logits.data() + static_cast<size_t>(draft_len - 1u) * vocab, vocab, greedy_sp, 0ull, nullptr, bonus, blg, nullptr));
                    emitted[n_em++] = bonus;
                }
                if (n_em < draft_len) {
                    for (uint32_t l = 0u; l < 3u; ++l) runners[l]->rollback_cache(cur_pos + n_em);
                    dspark.rollback(cur_pos + n_em);
                }
                if (n_em > 1u) CHECK(dspark.seed_kv(mh.data(), n_em - 1u, cur_pos, &err));
                for (uint32_t k = 0u; k < n_em && spec_gen.size() < 15u; ++k) spec_gen.push_back(emitted[k]);
                uint32_t nd2[9]{};
                uint32_t dl2 = 0u;
                CHECK(dspark.draft_block_adaptive(cur_pos + n_em - 1u,
                                                  mh.data() + static_cast<size_t>(n_em - 1u) * 3u * dim,
                                                  emitted[n_em - 1u], greedy_sp, 23ull + cur_pos, nullptr, 9u, nd2, dl2, nullptr, nullptr, &err));
                if (dl2 == 9u) saw_b9 = true;
                std::memcpy(next_draft, nd2, sizeof(next_draft));
                draft_len = dl2;
                cur_pos += n_em;
            }
        }
        CHECK(saw_b9);
        CHECK(spec_gen == ref_gen);
        std::printf("[test_ds41_runtime] DSpark adaptive B=9 greedy parity across %zu tokens == EXACT MATCH OK\n", ref_gen.size());
    }

    // 4. Q8_64 2-row grouped & dual matvec parity + Ds41LayerRunner::prepare_cpu_q8_64 parity
    {
        const uint32_t og = 4u, g_rows = 33u, g_cols = 128u;
        const uint32_t tot_r = og * g_rows, tot_c = og * g_cols;
        std::vector<float> gw_f32(tot_r * g_cols), dw1_f32(65u * g_cols), dw2_f32(41u * g_cols);
        for (float& v : gw_f32) v = rand_sym(rng) * 0.4f;
        for (float& v : dw1_f32) v = rand_sym(rng) * 0.4f;
        for (float& v : dw2_f32) v = rand_sym(rng) * 0.4f;
        strix::ds41::Ds41TensorView tv_gw{"F32", {tot_r, g_cols}, reinterpret_cast<const uint8_t*>(gw_f32.data()), gw_f32.size() * 4u};
        strix::ds41::Ds41TensorView tv_d1{"F32", {65, g_cols}, reinterpret_cast<const uint8_t*>(dw1_f32.data()), dw1_f32.size() * 4u};
        strix::ds41::Ds41TensorView tv_d2{"F32", {41, g_cols}, reinterpret_cast<const uint8_t*>(dw2_f32.data()), dw2_f32.size() * 4u};
        std::vector<int8_t> gq, d1q, d2q;
        std::vector<float> gs, d1s, d2s;
        CHECK(strix::ds41::ds41_q8_64_quantize_matrix(&tv_gw, gq, gs));
        CHECK(strix::ds41::ds41_q8_64_quantize_matrix(&tv_d1, d1q, d1s));
        CHECK(strix::ds41::ds41_q8_64_quantize_matrix(&tv_d2, d2q, d2s));

        for (uint32_t B : {1u, 3u, 5u, 7u}) {
            std::vector<float> gx(B * tot_c), dx(B * g_cols);
            for (float& v : gx) v = rand_sym(rng) * 0.5f;
            for (float& v : dx) v = rand_sym(rng) * 0.5f;

            std::vector<float> gy_grp(B * tot_r, 0.0f), gy_ref(B * tot_r, 0.0f);
            strix::ds41::ds41_q8_64_grouped_matvec_batch(gq.data(), gs.data(), gx.data(), tot_c, 0u, g_cols,
                                                         gy_grp.data(), tot_r, 0u, g_rows, og, B);
            for (uint32_t g = 0u; g < og; ++g) {
                strix::ds41::ds41_q8_64_matvec_batch(gq.data() + static_cast<size_t>(g) * g_rows * g_cols,
                                                     gs.data() + static_cast<size_t>(g) * g_rows * (g_cols / 64u),
                                                     gx.data(), tot_c, g * g_cols,
                                                     gy_ref.data(), tot_r, g * g_rows, g_rows, g_cols, B);
            }
            for (size_t i = 0; i < gy_grp.size(); ++i) CHECK(std::fabs(gy_grp[i] - gy_ref[i]) < 1e-4f);

            std::vector<float> y1_dual(B * 65u, 0.0f), y2_dual(B * 41u, 0.0f), y1_ref(B * 65u, 0.0f), y2_ref(B * 41u, 0.0f);
            strix::ds41::ds41_q8_64_dual_matvec_batch(d1q.data(), d1s.data(), 65u, y1_dual.data(), 65u,
                                                      d2q.data(), d2s.data(), 41u, y2_dual.data(), 41u,
                                                      dx.data(), g_cols, g_cols, B);
            strix::ds41::ds41_q8_64_matvec_batch(d1q.data(), d1s.data(), dx.data(), g_cols, 0u, y1_ref.data(), 65u, 0u, 65u, g_cols, B);
            strix::ds41::ds41_q8_64_matvec_batch(d2q.data(), d2s.data(), dx.data(), g_cols, 0u, y2_ref.data(), 41u, 0u, 41u, g_cols, B);
            for (size_t i = 0; i < y1_dual.size(); ++i) CHECK(std::fabs(y1_dual[i] - y1_ref[i]) < 1e-4f);
            for (size_t i = 0; i < y2_dual.size(); ++i) CHECK(std::fabs(y2_dual[i] - y2_ref[i]) < 1e-4f);
        }

        const auto q8_dir = tmp_dir / "q8_layer_prep";
        std::filesystem::create_directories(q8_dir);
        write_synth_layer_files(q8_dir, 0u, 256u, 128u, 64u, 2u, 128u, 128u, 8u, false, 2u, 32u, 0x33557799u);
        strix::ds41::Ds41Config lcfg;
        lcfg.dim = 256u; lcfg.moe_inter_dim = 128u; lcfg.n_layers = 1u;
        lcfg.n_routed_experts = 8u; lcfg.n_hot_experts = 8u; lcfg.topk = 2u;
        lcfg.kv_head_dim = 64u; lcfg.sliding_window = 32u;
        lcfg.compress_ratios.fill(0u);
        std::string lerr;
        strix::ds41::Ds41LayerRunner r_fp(lcfg), r_q8(lcfg);
        CHECK(r_fp.init(0u, q8_dir.string(), &lerr));
        CHECK(r_q8.init(0u, q8_dir.string(), &lerr));
        CHECK(r_q8.prepare_cpu_q8_64());
        CHECK(r_q8.weights().cpu_q8_ready);
        CHECK(r_q8.weights().dense_file == nullptr);

        std::vector<float> x_fp(5u * 4u * 256u), pm_fp(5u * 4u, 0.0f);
        for (float& v : x_fp) v = rand_sym(rng) * 0.25f;
        for (uint32_t b = 0u; b < 5u; ++b) pm_fp[b * 4u] = 1.0f;
        std::vector<float> x_q8 = x_fp, pm_q8 = pm_fp;
        CHECK(r_fp.forward(x_fp.data(), 5u, 0u, nullptr, &lerr, pm_fp.data(), nullptr));
        CHECK(r_q8.forward(x_q8.data(), 5u, 0u, nullptr, &lerr, pm_q8.data(), nullptr));
        double dot = 0.0, nf = 0.0, nq = 0.0;
        for (size_t i = 0; i < x_fp.size(); ++i) {
            dot += static_cast<double>(x_fp[i]) * x_q8[i];
            nf += static_cast<double>(x_fp[i]) * x_fp[i];
            nq += static_cast<double>(x_q8[i]) * x_q8[i];
        }
        const double l_cos = dot / (std::sqrt(nf) * std::sqrt(nq) + 1e-12);
        CHECK(l_cos >= 0.9999);
        std::printf("[test_ds41_runtime] Q8_64 grouped/dual + prepare_cpu_q8_64 layer B=5 parity (cos=%.7f) OK\n", l_cos);
    }
}

void test_phase3_bias_free_and_q8_cuda_ops(const std::filesystem::path& tmp_dir) {
    uint32_t rng = 0x51A7E309u;
    auto cos_sim = [](const float* a, const float* b, size_t n) -> double {
        double d = 0.0, na = 0.0, nb = 0.0;
        for (size_t i = 0; i < n; ++i) {
            d += static_cast<double>(a[i]) * b[i];
            na += static_cast<double>(a[i]) * a[i];
            nb += static_cast<double>(b[i]) * b[i];
        }
        return d / (std::sqrt(na) * std::sqrt(nb) + 1e-12);
    };

    // 1. Bias-free Q8_64 (single, grouped, dual) with zero-mean AND positive SwiGLU-biased inputs for B=1,4,5,9
    {
        const uint32_t og = 4u, g_rows = 33u, g_cols = 128u;
        const uint32_t rows = 67u, cols = 5120u;
        std::vector<float> w_f32(rows * cols), wg_f32(og * g_rows * g_cols), w1_f32(65u * cols), w2_f32(37u * cols);
        for (float& v : w_f32) v = rand_sym(rng) * 0.4f;
        for (float& v : wg_f32) v = rand_sym(rng) * 0.4f;
        for (float& v : w1_f32) v = rand_sym(rng) * 0.4f;
        for (float& v : w2_f32) v = rand_sym(rng) * 0.4f;

        strix::ds41::Ds41TensorView tvw{"F32", {rows, cols}, reinterpret_cast<const uint8_t*>(w_f32.data()), w_f32.size() * 4u};
        strix::ds41::Ds41TensorView tvg{"F32", {og * g_rows, g_cols}, reinterpret_cast<const uint8_t*>(wg_f32.data()), wg_f32.size() * 4u};
        strix::ds41::Ds41TensorView tv1{"F32", {65, cols}, reinterpret_cast<const uint8_t*>(w1_f32.data()), w1_f32.size() * 4u};
        strix::ds41::Ds41TensorView tv2{"F32", {37, cols}, reinterpret_cast<const uint8_t*>(w2_f32.data()), w2_f32.size() * 4u};
        std::vector<int8_t> wq, gq, q1, q2;
        std::vector<float> ws, gs, s1, s2;
        CHECK(strix::ds41::ds41_q8_64_quantize_matrix(&tvw, wq, ws));
        CHECK(strix::ds41::ds41_q8_64_quantize_matrix(&tvg, gq, gs));
        CHECK(strix::ds41::ds41_q8_64_quantize_matrix(&tv1, q1, s1));
        CHECK(strix::ds41::ds41_q8_64_quantize_matrix(&tv2, q2, s2));

        double min_cos = 1.0;
        for (uint32_t B : {1u, 4u, 5u, 9u}) {
            std::vector<float> x(B * cols), xg(B * og * g_cols);
            for (size_t i = 0; i < x.size(); ++i) {
                // Alternate positive-biased (SwiGLU-like) and mixed rows
                x[i] = ((i / cols) & 1u) ? (0.4f + std::fabs(rand_sym(rng))) : (rand_sym(rng) * 0.6f);
            }
            for (size_t i = 0; i < xg.size(); ++i) {
                xg[i] = 0.35f + std::fabs(rand_sym(rng)) * 0.5f;
            }
            std::vector<float> y_f32(B * rows, 0.0f), y_q8(B * rows, 0.0f);
            strix::ds41::ds41_f32_matvec_batch(w_f32.data(), x.data(), cols, 0u, y_f32.data(), rows, 0u, rows, cols, 0u, B);
            strix::ds41::ds41_q8_64_matvec_batch(wq.data(), ws.data(), x.data(), cols, 0u, y_q8.data(), rows, 0u, rows, cols, B);
            const double c = cos_sim(y_f32.data(), y_q8.data(), y_f32.size());
            min_cos = std::min(min_cos, c);
            CHECK(c >= 0.9999);

            std::vector<float> yg_grp(B * og * g_rows, 0.0f), yg_ref(B * og * g_rows, 0.0f);
            strix::ds41::ds41_q8_64_grouped_matvec_batch(gq.data(), gs.data(), xg.data(), og * g_cols, 0u, g_cols,
                                                         yg_grp.data(), og * g_rows, 0u, g_rows, og, B);
            for (uint32_t g = 0u; g < og; ++g) {
                strix::ds41::ds41_f32_matvec_batch(wg_f32.data() + static_cast<size_t>(g) * g_rows * g_cols,
                                                   xg.data(), og * g_cols, g * g_cols,
                                                   yg_ref.data(), og * g_rows, g * g_rows, g_rows, g_cols, 0u, B);
            }
            const double cg = cos_sim(yg_ref.data(), yg_grp.data(), yg_ref.size());
            min_cos = std::min(min_cos, cg);
            CHECK(cg >= 0.9999);

            std::vector<float> y1d(B * 65u, 0.0f), y2d(B * 37u, 0.0f), y1r(B * 65u, 0.0f), y2r(B * 37u, 0.0f);
            strix::ds41::ds41_q8_64_dual_matvec_batch(q1.data(), s1.data(), 65u, y1d.data(), 65u,
                                                      q2.data(), s2.data(), 37u, y2d.data(), 37u,
                                                      x.data(), cols, cols, B);
            strix::ds41::ds41_q8_64_matvec_batch(q1.data(), s1.data(), x.data(), cols, 0u, y1r.data(), 65u, 0u, 65u, cols, B);
            strix::ds41::ds41_q8_64_matvec_batch(q2.data(), s2.data(), x.data(), cols, 0u, y2r.data(), 37u, 0u, 37u, cols, B);
            for (size_t i = 0; i < y1d.size(); ++i) CHECK(std::fabs(y1d[i] - y1r[i]) < 1e-3f);
            for (size_t i = 0; i < y2d.size(); ++i) CHECK(std::fabs(y2d[i] - y2r[i]) < 1e-3f);
        }
        std::printf("[test_ds41_runtime] Phase 3 bias-free Q8_64 B=1,4,5,9 parity (min_cos=%.6f) OK\n", min_cos);
    }

    // 2. Bias-free +60 HTQ2 MoE (dim=5120, inter=2304, B=1,5,9) parity against scalar decode
    const uint32_t dim = 5120u, inter = 2304u;
    const auto p3_dir = tmp_dir / "phase3_ops";
    std::filesystem::create_directories(p3_dir);
    auto make_strixe_pair = [&](const std::filesystem::path& path, uint32_t lid, uint32_t n_exp, uint32_t seed_base) {
        const size_t stride = strix::htq2_soa_expert_stride_bytes(dim, inter);
        const size_t hdr_bytes = 64u + 4u * n_exp + 2u * n_exp;
        const size_t data_off = (hdr_bytes + 63u) & ~size_t(63u);
        std::vector<uint8_t> blob(data_off + n_exp * stride, 0u);
        strix::StrixExpertFileHeader hdr{};
        std::memcpy(hdr.magic, "STRIXE2\0", 8);
        hdr.version = 2u; hdr.layer_id = lid; hdr.dim = dim; hdr.inter_dim = inter;
        hdr.n_total_experts = n_exp; hdr.n_hot_experts = n_exp; hdr.hot_data_offset = data_off;
        hdr.expert_stride_bytes = stride;
        std::memcpy(blob.data(), &hdr, sizeof(hdr));
        for (uint32_t e = 0u; e < n_exp; ++e) {
            const uint16_t eid = static_cast<uint16_t>(e);
            std::memcpy(blob.data() + 64u + 4u * n_exp + 2u * e, &eid, 2u);
        }
        const size_t gq_row = dim / 4u, gsc_row = dim / 64u, gq_bytes = strix::htq2_soa_q2_bytes(inter, dim), gmat_bytes = strix::htq2_soa_mat_bytes(inter, dim);
        const size_t dq_row = inter / 4u, dsc_row = inter / 64u, dq_bytes = strix::htq2_soa_q2_bytes(dim, inter), down_off = 2u * gmat_bytes;
        uint32_t lrng = seed_base;
        std::vector<float> rbuf(std::max(dim, inter));
        for (uint32_t e = 0u; e < n_exp; ++e) {
            uint8_t* dst = blob.data() + data_off + e * stride;
            for (uint32_t n = 0u; n < inter; ++n) {
                for (uint32_t c = 0u; c < dim; ++c) rbuf[c] = rand_sym(lrng) * 0.45f;
                strix::encode_htq2_soa_row(rbuf.data(), dim, dst + n * gq_row, reinterpret_cast<uint16_t*>(dst + gq_bytes) + n * gsc_row);
                for (uint32_t c = 0u; c < dim; ++c) rbuf[c] = rand_sym(lrng) * 0.45f;
                strix::encode_htq2_soa_row(rbuf.data(), dim, dst + gmat_bytes + n * gq_row, reinterpret_cast<uint16_t*>(dst + gmat_bytes + gq_bytes) + n * gsc_row);
            }
            for (uint32_t k = 0u; k < dim; ++k) {
                for (uint32_t c = 0u; c < inter; ++c) rbuf[c] = rand_sym(lrng) * 0.45f;
                strix::encode_htq2_soa_row(rbuf.data(), inter, dst + down_off + k * dq_row, reinterpret_cast<uint16_t*>(dst + down_off + dq_bytes) + k * dsc_row);
            }
        }
        std::ofstream ofs(path, std::ios::binary);
        ofs.write(reinterpret_cast<const char*>(blob.data()), static_cast<std::streamsize>(blob.size()));
    };

    const auto l0_path = p3_dir / "l0_hot.strixe";
    const auto ds0_path = p3_dir / "ds0_hot.strixe";
    make_strixe_pair(l0_path, 0u, 6u, 0x77112233u);
    make_strixe_pair(ds0_path, 0u, 4u, 0x99887766u);

    strix::ds41::Ds41ExpertLayer layer0, dslayer0;
    std::string err;
    CHECK(layer0.open(l0_path.string(), "", &err));
    CHECK(dslayer0.open(ds0_path.string(), "", &err));
    dslayer0.set_key_namespace(100u);
    CHECK(layer0.cache_key_id() == 0u && dslayer0.cache_key_id() == 100u);

    {
        const size_t gq_row = dim / 4u, gsc_row = dim / 64u, gq_bytes = strix::htq2_soa_q2_bytes(inter, dim), gmat_bytes = strix::htq2_soa_mat_bytes(inter, dim);
        const size_t dq_row = inter / 4u, dsc_row = inter / 64u, dq_bytes = strix::htq2_soa_q2_bytes(dim, inter), down_off = 2u * gmat_bytes;
        const uint32_t topk = 6u;
        double min_moe_cos = 1.0;

        // 2a. Exact algebraic parity of +60 AVX-512 single/dual HTQ2 against exact int32 reference
        if (strix::ds41::ds41_cpu_has_avx512_vnni()) {
            const uint32_t nb = dim / 64u;
            std::vector<int8_t> xq_bp(5u * dim);
            std::vector<float> xsc(5u * nb), xcorr(5u * nb);
            std::vector<float> x_raw(5u * dim);
            for (size_t i = 0; i < x_raw.size(); ++i) x_raw[i] = 0.5f + std::fabs(rand_sym(rng));
            for (uint32_t t = 0u; t < 5u; ++t) {
                strix::ds41::detail::quantize_bitplane_q8_64_avx512(
                    x_raw.data() + t * dim, nb, xq_bp.data() + t * dim, xsc.data() + t * nb, xcorr.data() + t * nb);
            }
            const int8_t* qp[5]{}; const float* sp[5]{}; const float* cp[5]{};
            for (uint32_t t = 0u; t < 5u; ++t) {
                qp[t] = xq_bp.data() + t * dim; sp[t] = xsc.data() + t * nb; cp[t] = xcorr.data() + t * nb;
            }
            const uint8_t* ep = layer0.get_expert_ptr(0u);
            float gd[5]{}, ud[5]{}, sd[5]{};
            strix::ds41::detail::htq2_soa_dual_multi_dot_q8_avx512(
                ep, reinterpret_cast<const uint16_t*>(ep + gq_bytes),
                ep + gmat_bytes, reinterpret_cast<const uint16_t*>(ep + gmat_bytes + gq_bytes),
                qp, sp, cp, 5u, nb, gd, ud);
            strix::ds41::detail::htq2_soa_multi_dot_q8_avx512(
                ep, reinterpret_cast<const uint16_t*>(ep + gq_bytes), qp, sp, cp, 5u, nb, sd);
            static constexpr int32_t kWs[4] = {-60, -18, 18, 60};
            for (uint32_t t = 0u; t < 5u; ++t) {
                double ref_g = 0.0, ref_u = 0.0;
                const auto* gsc = reinterpret_cast<const uint16_t*>(ep + gq_bytes);
                const auto* usc = reinterpret_cast<const uint16_t*>(ep + gmat_bytes + gq_bytes);
                for (uint32_t b = 0u; b < nb; ++b) {
                    int32_t sg = 0, su = 0;
                    for (uint32_t g = 0u; g < 16u; ++g) {
                        const uint8_t pg = ep[b * 16u + g], pu = ep[gmat_bytes + b * 16u + g];
                        for (uint32_t p = 0u; p < 4u; ++p) {
                            const int32_t xval = qp[t][b * 64u + p * 16u + g];
                            sg += kWs[(pg >> (2u * p)) & 3u] * xval;
                            su += kWs[(pu >> (2u * p)) & 3u] * xval;
                        }
                    }
                    ref_g += static_cast<double>(strix::fp16_to_f32(gsc[b]) * sp[t][b]) * sg;
                    ref_u += static_cast<double>(strix::fp16_to_f32(usc[b]) * sp[t][b]) * su;
                }
                CHECK(std::fabs(gd[t] - ref_g) < 5e-3);
                CHECK(std::fabs(sd[t] - ref_g) < 5e-3);
                CHECK(std::fabs(ud[t] - ref_u) < 5e-3);
            }
        }

        // 2b. Full MoE B=1,5,9 parity (symmetric + biased inputs)
        for (int mode = 0; mode < 2; ++mode) {
            for (uint32_t B : {1u, 5u, 9u}) {
                std::vector<float> x_in(B * dim);
                for (size_t i = 0; i < x_in.size(); ++i) {
                    x_in[i] = (mode == 0) ? (rand_sym(rng) * 0.5f) : (0.25f + rand_sym(rng) * 0.5f);
                }
                std::vector<uint32_t> eids(B * topk);
                std::vector<float> ewts(B * topk);
                for (uint32_t b = 0u; b < B; ++b) {
                    for (uint32_t k = 0u; k < topk; ++k) {
                        eids[b * topk + k] = (b + k) % 6u;
                        ewts[b * topk + k] = 0.1f + 0.05f * k;
                    }
                }
                std::vector<float> y_cpu(B * dim, 0.0f), y_ref(B * dim, 0.0f);
                strix::ds41::ds41_htq2_soa_moe_cpu(layer0, x_in.data(), eids.data(), ewts.data(), B, topk, 10.0f, 1.5f, y_cpu.data());
                for (uint32_t b = 0u; b < B; ++b) {
                    std::vector<float> x_rot(dim);
                    strix::wht64_vector(x_in.data() + b * dim, x_rot.data(), dim);
                    for (uint32_t k = 0u; k < topk; ++k) {
                        const uint8_t* ep = layer0.get_expert_ptr(eids[b * topk + k]);
                        std::vector<float> mid(inter), mid_rot(inter);
                        for (uint32_t n = 0u; n < inter; ++n) {
                            const float g = strix::decode_htq2_soa_dot_f32(ep + n * gq_row, reinterpret_cast<const uint16_t*>(ep + gq_bytes) + n * gsc_row, x_rot.data(), dim);
                            const float u = strix::decode_htq2_soa_dot_f32(ep + gmat_bytes + n * gq_row, reinterpret_cast<const uint16_t*>(ep + gmat_bytes + gq_bytes) + n * gsc_row, x_rot.data(), dim);
                            const float gc = std::min(g, 10.0f);
                            const float uc = std::max(-10.0f, std::min(u, 10.0f));
                            mid[n] = (gc / (1.0f + std::exp(-gc))) * uc;
                        }
                        strix::wht64_vector(mid.data(), mid_rot.data(), inter);
                        for (uint32_t c = 0u; c < dim; ++c) {
                            const float d = strix::decode_htq2_soa_dot_f32(ep + down_off + c * dq_row, reinterpret_cast<const uint16_t*>(ep + down_off + dq_bytes) + c * dsc_row, mid_rot.data(), inter);
                            y_ref[b * dim + c] += 1.5f * ewts[b * topk + k] * d;
                        }
                    }
                }
                const double cm = cos_sim(y_ref.data(), y_cpu.data(), y_ref.size());
                min_moe_cos = std::min(min_moe_cos, cm);
                CHECK(cm >= (mode == 0 ? 0.9999 : 0.9998));
            }
        }
        std::printf("[test_ds41_runtime] Phase 3 +60 HTQ2 MoE B=1,5,9 parity (min_cos=%.6f) OK\n", min_moe_cos);
    }

#ifndef _WIN32
    std::printf("[test_ds41_runtime] Phase 3 CUDA Q8/__dp4a/LmHead/prewarm tests skipped on non-Win32 host\n");
#else
    std::string dll_path;
    for (const char* cand : {"Glacier.Strix/build-win/Release/strix_ds41_cuda.dll",
                             "build-win/Release/strix_ds41_cuda.dll",
                             "Release/strix_ds41_cuda.dll",
                             "strix_ds41_cuda.dll"}) {
        if (std::filesystem::exists(cand)) { dll_path = cand; break; }
    }
    if (dll_path.empty()) {
        std::printf("[test_ds41_runtime] Phase 3 CUDA DLL not found; skipping GPU tests\n");
        return;
    }
    std::string cuda_err;
    auto cuda_moe = strix::ds41::create_ds41_cuda_moe_backend(dll_path, 0, 2048u, &cuda_err, 768u);
    if (!cuda_moe) {
        std::printf("[test_ds41_runtime] Phase 3 CUDA init skipped (%s)\n", cuda_err.c_str());
        return;
    }
    auto* cuda_dense = strix::ds41::get_ds41_cuda_dense_backend(cuda_moe.get());
    CHECK(cuda_dense != nullptr);
    CHECK(cuda_moe->pool_slots() > 20u);

    // 3. CUDA Q8_64 __dp4a matvec (B=1,5,9) & Ds41LmHead GPU vs CPU parity
    {
        for (uint32_t cols : {256u, 5120u}) {
            const uint32_t rows = 513u;
            std::vector<float> wf(rows * cols);
            for (float& v : wf) v = rand_sym(rng) * 0.35f;
            strix::ds41::Ds41TensorView tvw{"F32", {rows, cols}, reinterpret_cast<const uint8_t*>(wf.data()), wf.size() * 4u};
            std::vector<int8_t> wq;
            std::vector<float> ws;
            CHECK(strix::ds41::ds41_q8_64_quantize_matrix(&tvw, wq, ws));
            for (uint32_t B : {1u, 5u, 9u}) {
                std::vector<float> x(B * cols), y_cpu(B * rows, 0.0f), y_gpu(B * rows, 0.0f);
                for (float& v : x) v = rand_sym(rng) * 0.5f;
                strix::ds41::ds41_q8_64_matvec_batch(wq.data(), ws.data(), x.data(), cols, 0u, y_cpu.data(), rows, 0u, rows, cols, B);
                CHECK(cuda_dense->q8_matvec_batch(wq.data(), wq.size() * sizeof(int8_t),
                                                  ws.data(), ws.size() * sizeof(float),
                                                  x.data(), cols, 0u, y_gpu.data(), rows, 0u, rows, cols, B));
                const double cq = cos_sim(y_cpu.data(), y_gpu.data(), y_cpu.size());
                CHECK(cq >= 0.99999);
            }
        }
        std::printf("[test_ds41_runtime] Phase 3 CUDA Q8_64 __dp4a B=1,5,9 parity (cos >= 0.99999) OK\n");
    }

    // 4. Prewarm & cache key namespace isolation (backbone layer 0 vs dspark layer 0)
    {
        for (uint32_t e = 0u; e < layer0.n_hot_experts(); ++e) {
            const uint32_t key = (layer0.cache_key_id() << 16) | e;
            CHECK(cuda_moe->prewarm_expert(key, layer0.get_expert_ptr(e)));
        }
        for (uint32_t e = 0u; e < dslayer0.n_hot_experts(); ++e) {
            const uint32_t key = (dslayer0.cache_key_id() << 16) | e;
            CHECK(cuda_moe->prewarm_expert(key, dslayer0.get_expert_ptr(e)));
        }
        std::vector<float> x_in(dim), y_bb_cpu(dim), y_bb_gpu(dim), y_ds_cpu(dim), y_ds_gpu(dim);
        for (float& v : x_in) v = rand_sym(rng) * 0.4f;
        const std::vector<uint32_t> ids = {0u, 1u, 2u};
        const std::vector<float> wts = {0.5f, 0.3f, 0.2f};
        strix::ds41::ds41_htq2_soa_moe_cpu(layer0, x_in.data(), ids.data(), wts.data(), 1u, 3u, 10.0f, 1.5f, y_bb_cpu.data());
        strix::ds41::ds41_htq2_soa_moe_cpu(dslayer0, x_in.data(), ids.data(), wts.data(), 1u, 3u, 10.0f, 1.5f, y_ds_cpu.data());
        CHECK(cuda_moe->run_moe(layer0, x_in.data(), ids.data(), wts.data(), 1u, 3u, 10.0f, 1.5f, y_bb_gpu.data()));
        CHECK(cuda_moe->run_moe(dslayer0, x_in.data(), ids.data(), wts.data(), 1u, 3u, 10.0f, 1.5f, y_ds_gpu.data()));
        CHECK(cos_sim(y_bb_cpu.data(), y_bb_gpu.data(), dim) >= 0.9998);
        CHECK(cos_sim(y_ds_cpu.data(), y_ds_gpu.data(), dim) >= 0.9998);
        CHECK(cos_sim(y_bb_gpu.data(), y_ds_gpu.data(), dim) < 0.5);
        std::printf("[test_ds41_runtime] Phase 3 prewarm + key_namespace(100) isolation OK\n");
    }

    cuda_dense = nullptr;
    cuda_moe.reset();
    cuda_moe = strix::ds41::create_ds41_cuda_moe_backend(dll_path, 0, 2048u, &cuda_err, 768u);
    CHECK(cuda_moe != nullptr);
    cuda_dense = strix::ds41::get_ds41_cuda_dense_backend(cuda_moe.get());
    CHECK(cuda_dense != nullptr);

    // 5. Ds41LmHead + Ds41DSpark (dim=5120, n_mtp=1) GPU vs CPU end-to-end B=9 parity
    {
        const auto gpu_ds_dir = p3_dir / "cuda_dspark_5120";
        const auto core_dir = gpu_ds_dir / "core";
        const auto ds_dir = gpu_ds_dir / "dspark";
        std::filesystem::create_directories(core_dir);
        std::filesystem::create_directories(ds_dir);

        const uint32_t vocab = 1024u, mrank = 256u, n_heads = 64u, kv_dim = 512u, q_lora = 1280u, o_lora = 1024u;
        auto rvec = [&](size_t n, float sc) {
            std::vector<float> v(n);
            for (size_t i = 0; i < n; ++i) v[i] = rand_sym(rng) * sc;
            return v;
        };
        std::vector<float> emb = rvec(vocab * dim, 0.1f), fnorm(dim, 1.0f);
        std::vector<float> head_f = rvec(vocab * dim, 0.04f);
        write_raw_safetensors_doc(core_dir / "embed.safetensors", {
            {"embed.weight", "F32", {vocab, dim}, emb.data(), emb.size() * 4u}
        });
        write_raw_safetensors_doc(core_dir / "head.safetensors", {
            {"norm.weight", "F32", {dim}, fnorm.data(), fnorm.size() * 4u},
            {"head.weight", "F32", {vocab, dim}, head_f.data(), head_f.size() * 4u}
        });

        write_synth_layer_files(ds_dir, 0u, dim, inter, kv_dim, n_heads, q_lora, o_lora, 4u, false, 1u, 128u, 0xCAFE0001u);

        // FP8 main_proj [5120, 15360] and draft_head [1024, 5120]
        const uint32_t mp_cols = 3u * dim;
        std::vector<uint8_t> mp_w(static_cast<size_t>(dim) * mp_cols), mp_s(static_cast<size_t>(dim / 32u) * (mp_cols / 32u), 125u);
        for (size_t i = 0; i < mp_w.size(); ++i) mp_w[i] = f32_to_e4m3fn(rand_sym(rng) * 0.25f);
        std::vector<uint8_t> dh_w(static_cast<size_t>(vocab) * dim), dh_s(static_cast<size_t>(vocab / 32u) * (dim / 32u), 124u);
        for (size_t i = 0; i < dh_w.size(); ++i) dh_w[i] = f32_to_e4m3fn(rand_sym(rng) * 0.2f);
        std::vector<float> main_norm(dim, 1.0f), conf_proj = rvec(dim + mrank, 0.05f);
        std::vector<float> mk_emb = rvec(vocab * mrank, 0.05f), mk_head = rvec(vocab * mrank, 0.05f);
        for (uint32_t v = 0u; v < vocab; ++v) mk_emb[static_cast<size_t>(v) * mrank] = 8.0f;
        mk_head[static_cast<size_t>(7u) * mrank] = 2.0f;

        write_raw_safetensors_doc(ds_dir / "dspark_heads.safetensors", {
            {"main_proj.weight", "F8_E4M3", {dim, static_cast<int64_t>(mp_cols)}, mp_w.data(), mp_w.size()},
            {"main_proj.scale", "F8_E8M0", {static_cast<int64_t>(dim / 32u), static_cast<int64_t>(mp_cols / 32u)}, mp_s.data(), mp_s.size()},
            {"main_norm.weight", "F32", {dim}, main_norm.data(), main_norm.size() * 4u},
            {"final_norm.weight", "F32", {dim}, fnorm.data(), fnorm.size() * 4u},
            {"markov_embed.weight", "F32", {vocab, mrank}, mk_emb.data(), mk_emb.size() * 4u},
            {"markov_head.weight", "F32", {vocab, mrank}, mk_head.data(), mk_head.size() * 4u},
            {"conf_proj.weight", "F32", {static_cast<int64_t>(dim + mrank)}, conf_proj.data(), conf_proj.size() * 4u},
            {"draft_head.weight", "F8_E4M3", {vocab, dim}, dh_w.data(), dh_w.size()},
            {"draft_head.scale", "F8_E8M0", {static_cast<int64_t>(vocab / 32u), static_cast<int64_t>(dim / 32u)}, dh_s.data(), dh_s.size()}
        });

        strix::ds41::Ds41Config bcfg;
        bcfg.dim = dim; bcfg.moe_inter_dim = inter; bcfg.vocab_size = vocab;
        bcfg.kv_head_dim = kv_dim; bcfg.n_routed_experts = 4u; bcfg.n_hot_experts = 4u;
        strix::ds41::Ds41DSparkConfig dcfg;
        dcfg.n_mtp_layers = 1u; dcfg.topk = 3u; dcfg.noise_token_id = 63u; dcfg.markov_rank = mrank;
        dcfg.target_layers = {37u, 38u, 39u};

        strix::ds41::Ds41EmbedTable etbl;
        strix::ds41::Ds41LmHead lm_cpu, lm_gpu;
        CHECK(etbl.load(gpu_ds_dir.string(), &err));
        CHECK(lm_cpu.load(gpu_ds_dir.string(), &err));
        CHECK(lm_gpu.load(gpu_ds_dir.string(), &err));
        lm_gpu.set_dense_backend(cuda_dense);

        // LmHead B=9 and B=1 parity
        std::vector<float> lm_x = rvec(9u * 4u * dim, 0.25f), lm_pm(9u * 4u, 0.0f);
        for (uint32_t b = 0u; b < 9u; ++b) lm_pm[b * 4u] = 1.0f;
        std::vector<float> lg_cpu, lg_gpu;
        CHECK(lm_cpu.forward_batch(lm_x.data(), lm_pm.data(), 9u, lg_cpu, &err));
        CHECK(lm_gpu.forward_batch(lm_x.data(), lm_pm.data(), 9u, lg_gpu, &err));
        CHECK(cos_sim(lg_cpu.data(), lg_gpu.data(), lg_cpu.size()) >= 0.99999);
        uint32_t bt_c = 0u, bt_g = 0u; float bl_c = 0.0f, bl_g = 0.0f;
        CHECK(lm_cpu.forward_last(lm_x.data(), lm_pm.data(), 5u, bt_c, bl_c, 0.0f, 1ull, nullptr, &err));
        CHECK(lm_gpu.forward_last(lm_x.data(), lm_pm.data(), 5u, bt_g, bl_g, 0.0f, 1ull, nullptr, &err));
        CHECK(bt_c == bt_g);

        // DSpark B=9 seed_kv + draft_block_adaptive parity
        strix::ds41::Ds41DSpark ds_cpu, ds_gpu;
        CHECK(ds_cpu.init(ds_dir.string(), &etbl, bcfg, dcfg, &err, true));
        CHECK(ds_gpu.init(ds_dir.string(), &etbl, bcfg, dcfg, &err, false));
        ds_gpu.set_backends(cuda_moe.get(), cuda_dense);
        CHECK(ds_gpu.prewarm_experts(cuda_moe.get(), 4u) == 4u);

        std::vector<float> mh_seed = rvec(2u * 3u * dim, 0.15f);
        CHECK(ds_cpu.seed_kv(mh_seed.data(), 2u, 0u, &err));
        CHECK(ds_gpu.seed_kv(mh_seed.data(), 2u, 0u, &err));
        std::vector<float> mh_last = rvec(3u * dim, 0.15f);
        strix::Ds41SampleParams sp{};
        sp.temperature = 0.6f; sp.top_p = 0.95f;
        uint32_t batch_c[9]{}, batch_g[9]{}, len_c = 0u, len_g = 0u;
        std::vector<float> qp_c, qp_g;
        CHECK(ds_cpu.draft_block_adaptive(2u, mh_last.data(), 5u, sp, 42ull, nullptr, 9u, batch_c, len_c, &qp_c, nullptr, &err));
        CHECK(ds_gpu.draft_block_adaptive(2u, mh_last.data(), 5u, sp, 42ull, nullptr, 9u, batch_g, len_g, &qp_g, nullptr, &err));
        CHECK(len_c == 9u && len_g == 9u);
        for (uint32_t i = 0u; i < 9u; ++i) CHECK(batch_c[i] == batch_g[i]);
        CHECK(qp_c.size() == qp_g.size() && cos_sim(qp_c.data(), qp_g.data(), qp_c.size()) >= 0.9998);
        std::printf("[test_ds41_runtime] Phase 3 LmHead + DSpark (dim=5120, B=9) CUDA parity (cos=%.6f) OK\n",
                    cos_sim(qp_c.data(), qp_g.data(), qp_c.size()));
    }
#endif
}

void test_phase3b_q4_dense_and_cuda(const std::filesystem::path& tmp_dir) {
    uint32_t rng = 0x9E4B71A3u;
    auto rand_sym = [&]() {
        rng = rng * 1664525u + 1013904223u;
        return static_cast<float>(static_cast<int32_t>(rng >> 8) & 0xFFFF) / 32768.0f - 1.0f;
    };
    auto cos_sim = [](const float* a, const float* b, size_t n) -> double {
        double d = 0.0, na = 0.0, nb = 0.0;
        for (size_t i = 0; i < n; ++i) {
            d += static_cast<double>(a[i]) * b[i];
            na += static_cast<double>(a[i]) * a[i];
            nb += static_cast<double>(b[i]) * b[i];
        }
        return (na > 0.0 && nb > 0.0) ? (d / (std::sqrt(na) * std::sqrt(nb))) : 0.0;
    };

    // 1. CPU Q4_64 quantize + matvec / grouped / dual (B=1,4,5,9) vs F32 reference
    double min_cpu_q4_cos = 1.0;
    {
        const uint32_t rows = 131u, cols = 512u;
        std::vector<float> w(static_cast<size_t>(rows) * cols);
        for (float& v : w) v = rand_sym() * 0.4f;
        strix::ds41::Ds41TensorView tvw{"F32", {rows, cols}, reinterpret_cast<const uint8_t*>(w.data()), w.size() * 4u};
        std::vector<uint8_t> wq;
        std::vector<float> ws;
        CHECK(strix::ds41::ds41_q4_64_quantize_matrix(&tvw, wq, ws));

        const uint32_t og = 4u, g_rows = 33u, g_cols = 256u;
        std::vector<float> wg(static_cast<size_t>(og * g_rows) * g_cols);
        for (float& v : wg) v = rand_sym() * 0.4f;
        strix::ds41::Ds41TensorView tvg{"F32", {og * g_rows, g_cols}, reinterpret_cast<const uint8_t*>(wg.data()), wg.size() * 4u};
        std::vector<uint8_t> gq;
        std::vector<float> gs;
        CHECK(strix::ds41::ds41_q4_64_quantize_matrix(&tvg, gq, gs));

        const uint32_t r1 = 65u, r2 = 37u;
        std::vector<float> wd1(static_cast<size_t>(r1) * cols), wd2(static_cast<size_t>(r2) * cols);
        for (float& v : wd1) v = rand_sym() * 0.4f;
        for (float& v : wd2) v = rand_sym() * 0.4f;
        strix::ds41::Ds41TensorView tv1{"F32", {r1, cols}, reinterpret_cast<const uint8_t*>(wd1.data()), wd1.size() * 4u};
        strix::ds41::Ds41TensorView tv2{"F32", {r2, cols}, reinterpret_cast<const uint8_t*>(wd2.data()), wd2.size() * 4u};
        std::vector<uint8_t> q1, q2;
        std::vector<float> s1, s2;
        CHECK(strix::ds41::ds41_q4_64_quantize_matrix(&tv1, q1, s1));
        CHECK(strix::ds41::ds41_q4_64_quantize_matrix(&tv2, q2, s2));

        for (uint32_t B : {1u, 4u, 5u, 9u}) {
            std::vector<float> x(static_cast<size_t>(B) * cols), y_ref(static_cast<size_t>(B) * rows), y_q4(static_cast<size_t>(B) * rows);
            for (float& v : x) v = 0.35f + rand_sym() * 0.7f; // biased activation distribution (like SwiGLU)
            strix::ds41::ds41_f32_matvec_batch(w.data(), x.data(), cols, 0u, y_ref.data(), rows, 0u, rows, cols, 0u, B);
            strix::ds41::ds41_q4_64_matvec_batch(wq.data(), ws.data(), x.data(), cols, 0u, y_q4.data(), rows, 0u, rows, cols, 0u, B);
            const double c_lin = cos_sim(y_ref.data(), y_q4.data(), y_ref.size());
            min_cpu_q4_cos = std::min(min_cpu_q4_cos, c_lin);
            CHECK(c_lin >= 0.994);

            std::vector<float> xg(static_cast<size_t>(B) * og * g_cols);
            for (float& v : xg) v = 0.25f + rand_sym() * 0.7f;
            std::vector<float> yg_q4(static_cast<size_t>(B) * og * g_rows), yg_ref(static_cast<size_t>(B) * og * g_rows);
            strix::ds41::ds41_q4_64_grouped_matvec_batch(gq.data(), gs.data(), xg.data(), og * g_cols, 0u, g_cols,
                                                         yg_q4.data(), og * g_rows, 0u, g_rows, og, B);
            for (uint32_t g = 0u; g < og; ++g) {
                strix::ds41::ds41_f32_matvec_batch(wg.data(), xg.data(), og * g_cols, g * g_cols,
                                                   yg_ref.data(), og * g_rows, g * g_rows, g_rows, g_cols, g * g_rows, B);
            }
            const double c_grp = cos_sim(yg_ref.data(), yg_q4.data(), yg_ref.size());
            min_cpu_q4_cos = std::min(min_cpu_q4_cos, c_grp);
            CHECK(c_grp >= 0.994);

            std::vector<float> y1d(static_cast<size_t>(B) * r1), y2d(static_cast<size_t>(B) * r2);
            std::vector<float> y1r(static_cast<size_t>(B) * r1), y2r(static_cast<size_t>(B) * r2);
            strix::ds41::ds41_q4_64_dual_matvec_batch(q1.data(), s1.data(), r1, y1d.data(), r1,
                                                      q2.data(), s2.data(), r2, y2d.data(), r2,
                                                      x.data(), cols, cols, B);
            strix::ds41::ds41_f32_matvec_batch(wd1.data(), x.data(), cols, 0u, y1r.data(), r1, 0u, r1, cols, 0u, B);
            strix::ds41::ds41_f32_matvec_batch(wd2.data(), x.data(), cols, 0u, y2r.data(), r2, 0u, r2, cols, 0u, B);
            const double c_d1 = cos_sim(y1r.data(), y1d.data(), y1r.size());
            const double c_d2 = cos_sim(y2r.data(), y2d.data(), y2r.size());
            min_cpu_q4_cos = std::min(min_cpu_q4_cos, std::min(c_d1, c_d2));
            CHECK(c_d1 >= 0.994 && c_d2 >= 0.994);
        }
        std::printf("[test_ds41_runtime] Phase 3b CPU Q4_64 B=1,4,5,9 parity (min_cos=%.6f) OK\n", min_cpu_q4_cos);
    }

    // 2. Ds41LayerRunner prepare_cpu_q8_64(true) Q4_64 forward parity vs FP8/BF16 reference
    {
        const auto q4_dir = tmp_dir / "q4_layer_prep";
        std::filesystem::create_directories(q4_dir);
        write_synth_layer_files(q4_dir, 0u, 256u, 128u, 64u, 2u, 128u, 128u, 8u, false, 2u, 32u, 0x446688AAu);
        strix::ds41::Ds41Config lcfg;
        lcfg.dim = 256u; lcfg.moe_inter_dim = 128u; lcfg.n_layers = 1u;
        lcfg.n_routed_experts = 8u; lcfg.n_hot_experts = 8u; lcfg.topk = 2u;
        lcfg.kv_head_dim = 64u; lcfg.sliding_window = 32u;
        lcfg.compress_ratios.fill(0u);
        std::string lerr;
        strix::ds41::Ds41LayerRunner r_fp(lcfg), r_q4(lcfg);
        CHECK(r_fp.init(0u, q4_dir.string(), &lerr));
        CHECK(r_q4.init(0u, q4_dir.string(), &lerr));
        CHECK(r_q4.prepare_cpu_q8_64(true));
        CHECK(r_q4.weights().cpu_q8_ready && r_q4.weights().cpu_q4_ready);
        CHECK(r_q4.weights().wq_b_q4.valid() && r_q4.weights().wo_a_q4.valid() && r_q4.weights().wo_b_q4.valid());
        CHECK(r_q4.weights().dense_file == nullptr);

        std::vector<float> x_fp(5u * 4u * 256u), pm_fp(5u * 4u, 0.0f);
        for (float& v : x_fp) v = rand_sym() * 0.25f;
        for (uint32_t b = 0u; b < 5u; ++b) pm_fp[b * 4u] = 1.0f;
        std::vector<float> x_q4 = x_fp, pm_q4 = pm_fp;
        CHECK(r_fp.forward(x_fp.data(), 5u, 0u, nullptr, &lerr, pm_fp.data(), nullptr));
        CHECK(r_q4.forward(x_q4.data(), 5u, 0u, nullptr, &lerr, pm_q4.data(), nullptr));
        const double l_cos = cos_sim(x_fp.data(), x_q4.data(), x_fp.size());
        CHECK(l_cos >= 0.992);
        std::printf("[test_ds41_runtime] Phase 3b prepare_cpu_q8_64(true) layer B=5 parity (cos=%.6f) OK\n", l_cos);
    }

#ifdef _WIN32
    std::string dll_path;
    for (const char* cand : {"Glacier.Strix/build-win/Release/strix_ds41_cuda.dll",
                             "build-win/Release/strix_ds41_cuda.dll",
                             "Release/strix_ds41_cuda.dll",
                             "strix_ds41_cuda.dll"}) {
        if (std::filesystem::exists(cand)) { dll_path = cand; break; }
    }
    if (dll_path.empty()) {
        std::printf("[test_ds41_runtime] Phase 3b CUDA DLL not found; skipping GPU tests\n");
        return;
    }
    std::string cuda_err;
    auto cuda_moe = strix::ds41::create_ds41_cuda_moe_backend(dll_path, 0, 2048u, &cuda_err, 768u);
    if (!cuda_moe) {
        std::printf("[test_ds41_runtime] Phase 3b CUDA init skipped (%s)\n", cuda_err.c_str());
        return;
    }
    auto* cuda_dense = strix::ds41::get_ds41_cuda_dense_backend(cuda_moe.get());
    CHECK(cuda_dense != nullptr);

    // 3. CUDA Q4_64 __dp4a matvec (cols=256 and 5120) vs CPU Q4_64 parity
    {
        std::vector<strix::ds41::Ds41Q4Matrix> keep_q4;
        keep_q4.reserve(4u);
        for (uint32_t cols : {256u, 5120u}) {
            const uint32_t rows = 257u;
            std::vector<float> wf(static_cast<size_t>(rows) * cols);
            for (float& v : wf) v = rand_sym() * 0.35f;
            strix::ds41::Ds41TensorView tvw{"F32", {rows, cols}, reinterpret_cast<const uint8_t*>(wf.data()), wf.size() * 4u};
            keep_q4.emplace_back();
            strix::ds41::Ds41Q4Matrix& q4m = keep_q4.back();
            CHECK(strix::ds41::ds41_q4_64_quantize_matrix(&tvw, q4m.q4, q4m.scales));
            q4m.rows = rows; q4m.cols = cols; q4m.sync_views();
            for (uint32_t B : {1u, 5u, 9u}) {
                std::vector<float> x(static_cast<size_t>(B) * cols), y_cpu(static_cast<size_t>(B) * rows), y_gpu(static_cast<size_t>(B) * rows);
                for (float& v : x) v = 0.2f + rand_sym() * 0.5f;
                strix::ds41::ds41_q4_64_matvec_batch(q4m.q4.data(), q4m.scales.data(), x.data(), cols, 0u,
                                                     y_cpu.data(), rows, 0u, rows, cols, 0u, B);
                CHECK(cuda_dense->matvec_batch(&q4m.w_view, &q4m.s_view, x.data(), cols, 0u,
                                               y_gpu.data(), rows, 0u, rows, cols, 0u, B));
                CHECK(cos_sim(y_cpu.data(), y_gpu.data(), y_cpu.size()) >= 0.99995);
            }
        }

        // Isolated 8-group Q4_64 o_proj (grouped wo_a [8*64, 4096] + wo_b [512, 512]) CUDA vs CPU parity
        const uint32_t o_groups = 8u, group_in = 4096u, o_lora = 64u, dim_o = 512u, B_o = 5u;
        const uint32_t total_in = o_groups * group_in;
        const uint32_t mid_dim = o_groups * o_lora;
        std::vector<float> woa_f(static_cast<size_t>(mid_dim) * group_in);
        std::vector<float> wob_f(static_cast<size_t>(dim_o) * mid_dim);
        for (float& v : woa_f) v = rand_sym() * 0.25f;
        for (float& v : wob_f) v = rand_sym() * 0.25f;
        strix::ds41::Ds41TensorView tvoa{"F32", {mid_dim, group_in}, reinterpret_cast<const uint8_t*>(woa_f.data()), woa_f.size() * 4u};
        strix::ds41::Ds41TensorView tvob{"F32", {dim_o, mid_dim}, reinterpret_cast<const uint8_t*>(wob_f.data()), wob_f.size() * 4u};
        keep_q4.emplace_back();
        strix::ds41::Ds41Q4Matrix& woa_q4 = keep_q4.back();
        CHECK(strix::ds41::ds41_q4_64_quantize_matrix(&tvoa, woa_q4.q4, woa_q4.scales));
        woa_q4.rows = mid_dim; woa_q4.cols = group_in; woa_q4.sync_views();
        keep_q4.emplace_back();
        strix::ds41::Ds41Q4Matrix& wob_q4 = keep_q4.back();
        CHECK(strix::ds41::ds41_q4_64_quantize_matrix(&tvob, wob_q4.q4, wob_q4.scales));
        wob_q4.rows = dim_o; wob_q4.cols = mid_dim; wob_q4.sync_views();

        std::vector<float> attn_in(static_cast<size_t>(B_o) * total_in);
        for (float& v : attn_in) v = 0.15f + rand_sym() * 0.35f;
        std::vector<float> o_mid(static_cast<size_t>(B_o) * mid_dim);
        std::vector<float> o_cpu(static_cast<size_t>(B_o) * dim_o), o_gpu(static_cast<size_t>(B_o) * dim_o);
        strix::ds41::ds41_q4_64_grouped_matvec_batch(
            woa_q4.q4.data(), woa_q4.scales.data(),
            attn_in.data(), total_in, 0u, group_in,
            o_mid.data(), mid_dim, 0u, o_lora, o_groups, B_o);
        strix::ds41::ds41_q4_64_matvec_batch(
            wob_q4.q4.data(), wob_q4.scales.data(),
            o_mid.data(), mid_dim, 0u,
            o_cpu.data(), dim_o, 0u, dim_o, mid_dim, 0u, B_o);
        CHECK(cuda_dense->o_proj(
            &woa_q4.w_view, &woa_q4.s_view,
            &wob_q4.w_view, &wob_q4.s_view,
            attn_in.data(), B_o, o_groups, group_in, o_lora, dim_o, o_gpu.data()));
        const double o_cos = cos_sim(o_cpu.data(), o_gpu.data(), o_cpu.size());
        CHECK(o_cos >= 0.99995);
        std::printf("[test_ds41_runtime] Phase 3b CUDA Q4_64 o_proj (8-grp x 4096, B=5) parity (o_cos=%.6f) OK\n", o_cos);
    }

    cuda_dense = nullptr;
    cuda_moe.reset();
    cuda_moe = strix::ds41::create_ds41_cuda_moe_backend(dll_path, 0, 2048u, &cuda_err, 768u);
    CHECK(cuda_moe != nullptr);
    cuda_dense = strix::ds41::get_ds41_cuda_dense_backend(cuda_moe.get());
    CHECK(cuda_dense != nullptr);

    // 4. CUDA Q4_64 full layer 5120 GPU vs CPU parity
    {
        const uint32_t dim = 5120u, inter = 2304u, n_heads = 64u, kv_dim = 512u, q_lora = 1280u, o_lora = 1024u;
        const auto lay_dir = tmp_dir / "q4_cuda_5120";
        std::filesystem::create_directories(lay_dir);
        write_synth_layer_files(lay_dir, 0u, dim, inter, kv_dim, n_heads, q_lora, o_lora, 8u, false, 1u, 128u, 0xFACEB00Cu);

        strix::ds41::Ds41Config lcfg;
        lcfg.dim = dim; lcfg.moe_inter_dim = inter; lcfg.n_layers = 1u;
        lcfg.n_routed_experts = 8u; lcfg.n_hot_experts = 8u; lcfg.topk = 6u;
        lcfg.kv_head_dim = kv_dim; lcfg.sliding_window = 128u;
        lcfg.compress_ratios.fill(0u);
        std::string lerr;
        strix::ds41::Ds41LayerRunner r_cpu(lcfg), r_gpu(lcfg);
        CHECK(r_cpu.init(0u, lay_dir.string(), &lerr));
        CHECK(r_gpu.init(0u, lay_dir.string(), &lerr));
        CHECK(r_cpu.prepare_cpu_q8_64(true));
        r_gpu.set_moe_backend(cuda_moe.get());
        r_gpu.set_dense_backend(cuda_dense);
        CHECK(r_gpu.prepare_gpu_q4_big_dense());

        // Prewarm all 8 experts and verify stats + eviction at slot_freq=1
        for (uint32_t e = 0u; e < 8u; ++e) {
            const auto& el = *r_gpu.weights().expert_layer;
            CHECK(cuda_moe->prewarm_expert((el.cache_key_id() << 16) | e, el.get_expert_ptr(e)));
        }

        std::vector<float> x_c(5u * 4u * dim), pm_c(5u * 4u, 0.0f);
        for (float& v : x_c) v = rand_sym() * 0.25f;
        for (uint32_t b = 0u; b < 5u; ++b) pm_c[b * 4u] = 1.0f;
        std::vector<float> x_g = x_c, pm_g = pm_c;
        CHECK(r_cpu.forward(x_c.data(), 5u, 0u, nullptr, &lerr, pm_c.data(), nullptr));
        CHECK(r_gpu.forward(x_g.data(), 5u, 0u, nullptr, &lerr, pm_g.data(), nullptr));
        const double cg = cos_sim(x_c.data(), x_g.data(), x_c.size());
        CHECK(cg >= 0.9995);

        uint64_t hits = 0ull, total = 0ull;
        size_t d_used = 0u, d_cap = 0u;
        CHECK(cuda_moe->get_cache_stats(hits, total, d_used, d_cap));
        CHECK(total > 0ull && hits == total && d_used > 0u && d_used <= d_cap);
        std::printf("[test_ds41_runtime] Phase 3b CUDA Q4_64 layer 5120 B=5 parity (cos=%.6f, hits=%llu/%llu, dense=%zu/%zu) OK\n",
                    cg, static_cast<unsigned long long>(hits), static_cast<unsigned long long>(total), d_used, d_cap);
    }
#else
    std::printf("[test_ds41_runtime] Phase 3b CUDA Q4_64 tests skipped on non-Win32 host\n");
#endif
}

void test_4stage_skv2_shared_kv_parity_and_rollback(const std::filesystem::path& tmp_dir) {
    const auto sdir = tmp_dir / "skv2_4stage";
    std::filesystem::create_directories(sdir);

    const uint32_t dim = 256u, inter = 128u, kv_dim = 64u, n_heads = 2u;
    const uint32_t q_lora = 128u, o_lora = 128u, n_exp = 8u;
    const uint32_t idx_heads = 2u, idx_dim = 32u;
    for (uint32_t l = 0u; l < 8u; ++l) {
        const bool with_comp = (l == 0u || l == 2u || l == 4u || l == 6u || l == 7u);
        write_synth_layer_files(sdir, l, dim, inter, kv_dim, n_heads, q_lora, o_lora, n_exp,
                                with_comp, idx_heads, idx_dim, 0x9100u + l * 131u);
    }

    strix::ds41::Ds41Config cfg;
    cfg.dim = dim;
    cfg.moe_inter_dim = inter;
    cfg.n_layers = 8u;
    cfg.n_routed_experts = n_exp;
    cfg.n_hot_experts = n_exp;
    cfg.topk = 2u;
    cfg.kv_head_dim = kv_dim;
    cfg.sliding_window = 32u;
    cfg.index_n_heads = idx_heads;
    cfg.index_head_dim = idx_dim;
    cfg.index_topk = 4u;
    cfg.candidate_source_layer = 6u;
    cfg.candidate_topk_blocks = 2u;
    cfg.candidate_block_size = 2u;
    cfg.kv_source_layers = {0u, 2u, 4u, 6u};
    cfg.index_source_layers = {0u, 2u, 4u, 6u, 7u, 7u, 7u, 7u};
    cfg.compress_ratios.fill(0u);
    for (uint32_t l = 0u; l < 6u; ++l) cfg.compress_ratios[l] = 2u;
    cfg.compress_ratios[6] = 1u;
    cfg.compress_ratios[7] = 1u;

    std::string err;
    std::vector<std::unique_ptr<strix::ds41::Ds41LayerRunner>> ref_runners(8u);
    for (uint32_t l = 0u; l < 8u; ++l) {
        ref_runners[l] = std::make_unique<strix::ds41::Ds41LayerRunner>(cfg);
        CHECK(ref_runners[l]->init(l, sdir.string(), &err));
        CHECK(ref_runners[l]->prepare_cpu_q8_64(false));
    }
    strix::ds41::Ds41SharedAttnState ref_sa;
    uint32_t ref_last_end = 0u;

    // Split 0..2 | 3..4 | 5..6 | 7 across 4 stages (splitting both ratio=2 groups and ratio=1 mid-group)
    struct StageSpec {
        uint32_t lo;
        uint32_t hi;
    };
    const std::array<StageSpec, 4> specs = {{{0u, 2u}, {3u, 4u}, {5u, 6u}, {7u, 7u}}};
    struct PipeStage {
        uint32_t lo = 0u;
        uint32_t hi = 0u;
        uint32_t incoming_kv_src = UINT32_MAX;
        uint32_t incoming_ratio = 1u;
        uint32_t outbound_kv_src = UINT32_MAX;
        uint32_t next_layer = 0u;
        bool needs_remote_kv = false;
        bool owns_outbound_kv = false;
        uint32_t last_end = 0u;
        strix::ds41::Ds41SharedAttnState sa;
        std::vector<std::unique_ptr<strix::ds41::Ds41LayerRunner>> runners;
    };
    std::array<PipeStage, 4> stages;
    for (size_t s = 0u; s < 4u; ++s) {
        PipeStage& st = stages[s];
        st.lo = specs[s].lo;
        st.hi = specs[s].hi;
        st.next_layer = st.hi + 1u;
        st.incoming_kv_src = (s > 0u && !cfg.is_kv_source(st.lo)) ? cfg.kv_source_for(st.lo) : UINT32_MAX;
        st.needs_remote_kv = (st.incoming_kv_src != UINT32_MAX);
        st.incoming_ratio = st.needs_remote_kv ? std::max<uint32_t>(1u, cfg.compress_ratio_for(st.incoming_kv_src)) : 1u;
        st.outbound_kv_src = (s + 1u < 4u && st.next_layer < cfg.n_layers && !cfg.is_kv_source(st.next_layer))
            ? cfg.kv_source_for(st.hi) : UINT32_MAX;
        st.owns_outbound_kv = (st.outbound_kv_src != UINT32_MAX &&
                               st.outbound_kv_src >= st.lo && st.outbound_kv_src <= st.hi);
        CHECK(s == 0u || st.needs_remote_kv);
        CHECK(s == 3u || st.owns_outbound_kv);
        for (uint32_t l = st.lo; l <= st.hi; ++l) {
            auto r = std::make_unique<strix::ds41::Ds41LayerRunner>(cfg);
            CHECK(r->init(l, sdir.string(), &err));
            CHECK(r->prepare_cpu_q8_64(false));
            st.runners.push_back(std::move(r));
        }
    }

    auto cos_sim = [](const float* a, const float* b, size_t n) {
        double dot = 0.0, na = 0.0, nb = 0.0;
        for (size_t i = 0; i < n; ++i) {
            dot += static_cast<double>(a[i]) * b[i];
            na += static_cast<double>(a[i]) * a[i];
            nb += static_cast<double>(b[i]) * b[i];
        }
        return dot / (std::sqrt(na) * std::sqrt(nb) + 1e-12);
    };
    auto rel_l2 = [](const float* ref, const float* test, size_t n) {
        double err2 = 0.0, norm2 = 0.0;
        for (size_t i = 0; i < n; ++i) {
            const double d = static_cast<double>(test[i]) - ref[i];
            err2 += d * d;
            norm2 += static_cast<double>(ref[i]) * ref[i];
        }
        return std::sqrt(err2 / (norm2 + 1e-12));
    };

    struct StepCfg {
        const char* label;
        uint32_t start_pos;
        uint32_t B;
    };
    const std::vector<StepCfg> seq = {
        {"prefill_B5", 0u, 5u},
        {"decode_odd_p5", 5u, 1u},
        {"decode_even_p6", 6u, 1u},
        {"verify_B5_p7", 7u, 5u},
        {"rollback_odd_p9", 9u, 5u},
        {"rollback_even_p10", 10u, 5u},
    };

    double min_cos = 1.0;
    double max_rel = 0.0;
    for (size_t si = 0u; si < seq.size(); ++si) {
        const uint32_t start_pos = seq[si].start_pos;
        const uint32_t B = seq[si].B;
        std::vector<float> x_ref(static_cast<size_t>(B) * 4u * dim);
        uint32_t xseed = 0x5151u + static_cast<uint32_t>(si) * 77u;
        for (float& v : x_ref) v = rand_sym(xseed) * 0.25f;
        std::vector<float> pm_ref(static_cast<size_t>(B) * 4u, 0.0f);
        for (uint32_t b = 0u; b < B; ++b) pm_ref[b * 4u] = 1.0f;
        std::vector<float> x_pipe = x_ref;
        std::vector<float> pm_pipe = pm_ref;

        if (start_pos < ref_last_end) {
            for (auto& r : ref_runners) r->rollback_cache(start_pos);
            ref_sa.active_compress_len = start_pos;
            ref_sa.active_topk_idxs.clear();
            ref_sa.active_topk_stride = 0u;
            ref_sa.active_candidates.clear();
            ref_sa.active_candidates_stride = 0u;
        }
        for (uint32_t l = 0u; l < 8u; ++l) {
            CHECK(ref_runners[l]->forward(x_ref.data(), B, start_pos, nullptr, &err, pm_ref.data(), &ref_sa));
        }
        ref_last_end = start_pos + B;

        std::vector<uint8_t> skv_blob;
        for (size_t s = 0u; s < 4u; ++s) {
            PipeStage& st = stages[s];
            if (start_pos < st.last_end) {
                for (auto& r : st.runners) r->rollback_cache(start_pos);
                if (st.needs_remote_kv) {
                    st.sa.rollback_remote_l20(start_pos / st.incoming_ratio, cfg.kv_head_dim, cfg.index_head_dim);
                } else {
                    st.sa.active_compress_len = start_pos;
                    st.sa.active_topk_idxs.clear();
                    st.sa.active_topk_stride = 0u;
                    st.sa.active_candidates.clear();
                    st.sa.active_candidates_stride = 0u;
                }
            }
            if (st.needs_remote_kv && !skv_blob.empty()) {
                CHECK(st.sa.apply_l20_state(skv_blob.data(), skv_blob.size(), cfg.kv_head_dim, cfg.index_head_dim));
            }
            for (auto& r : st.runners) {
                CHECK(r->forward(x_pipe.data(), B, start_pos, nullptr, &err, pm_pipe.data(), &st.sa));
            }
            st.last_end = start_pos + B;

            if (s + 1u < 4u) {
                if (st.owns_outbound_kv) {
                    auto& r_src = st.runners[st.outbound_kv_src - st.lo];
                    const bool send_ik_cand = (st.outbound_kv_src == cfg.candidate_source_layer);
                    const bool send_topk = !cfg.is_index_source(st.next_layer);
                    CHECK(r_src->pack_shared_kv_state(start_pos, B, st.sa, send_ik_cand, send_topk, skv_blob));
                } else if (st.outbound_kv_src == UINT32_MAX) {
                    skv_blob.clear();
                }
            }
        }

        const double c = cos_sim(x_ref.data(), x_pipe.data(), x_ref.size());
        const double rl2 = rel_l2(x_ref.data(), x_pipe.data(), x_ref.size());
        min_cos = (std::isfinite(min_cos) && std::isfinite(c)) ? std::min(min_cos, c) : std::numeric_limits<double>::quiet_NaN();
        max_rel = (std::isfinite(max_rel) && std::isfinite(rl2)) ? std::max(max_rel, rl2) : std::numeric_limits<double>::quiet_NaN();
        CHECK(std::isfinite(c) && std::isfinite(rl2) && c >= 0.999999 && rl2 <= 1e-5);
    }
    std::printf("[test_ds41_runtime] 4-stage SKV2 shared KV + rollback parity (min_cos=%.7f, max_rel_l2=%.6f) OK\n",
                min_cos, max_rel);
}

void test_htq1_strixe3_mixed_moe(const std::filesystem::path& tmp_dir) {
    const uint32_t dim = 256u;
    const uint32_t inter = 128u;
    const size_t htq2_stride = strix::htq2_soa_expert_stride_bytes(dim, inter);
    const size_t htq1_stride = strix::htq1_soa_expert_stride_bytes(dim, inter);
    const size_t gate_q2_bytes = strix::htq2_soa_q2_bytes(inter, dim);
    const size_t gate_sc_bytes = strix::htq2_soa_scale_bytes(inter, dim);
    const size_t gate_mat_bytes = gate_q2_bytes + gate_sc_bytes;
    const size_t down_q2_bytes = strix::htq2_soa_q2_bytes(dim, inter);
    const size_t down_sc_bytes = strix::htq2_soa_scale_bytes(dim, inter);

    uint32_t rng = 0x51A91234u;
    auto make_htq2_exp = [&](std::vector<uint8_t>& out_exp) {
        out_exp.assign(htq2_stride, 0u);
        auto fill_w = [&](uint32_t rows, uint32_t cols, uint8_t* dst_mat, size_t q2b) {
            std::vector<float> row(cols);
            uint8_t* q2 = dst_mat;
            auto* sc = reinterpret_cast<uint16_t*>(dst_mat + q2b);
            const size_t nb = cols / 64u;
            for (uint32_t r = 0u; r < rows; ++r) {
                for (uint32_t c = 0u; c < cols; ++c) {
                    row[c] = 0.5f * (rand_sym(rng) + rand_sym(rng));
                }
                strix::encode_htq2_soa_row(row.data(), cols, q2 + static_cast<size_t>(r) * (cols / 4u), sc + static_cast<size_t>(r) * nb);
            }
        };
        fill_w(inter, dim, out_exp.data(), gate_q2_bytes);
        fill_w(inter, dim, out_exp.data() + gate_mat_bytes, gate_q2_bytes);
        fill_w(dim, inter, out_exp.data() + 2u * gate_mat_bytes, down_q2_bytes);
    };

    std::vector<uint8_t> exp0_q2, exp1_q2;
    make_htq2_exp(exp0_q2);
    make_htq2_exp(exp1_q2);
    std::vector<uint8_t> exp1_q1(htq1_stride, 0u);
    strix::convert_htq2_soa_expert_to_htq1_soa(exp1_q2.data(), exp1_q1.data(), dim, inter);

    // 1. Kernel parity: scalar vs AVX2 vs AVX-512 (HTQ1) & quad vs dual (HTQ2)
    {
        const uint32_t nb = dim / 64u;
        const uint32_t cnt = 3u;
        std::vector<int8_t> xq(cnt * dim);
        std::vector<float> xsc(cnt * nb, 0.02f), xcorr(cnt * nb, 0.0f);
        const int8_t* xq_ptrs[3]{};
        const float* xsc_ptrs[3]{};
        const float* xcorr_ptrs[3]{};
        for (uint32_t t = 0u; t < cnt; ++t) {
            for (uint32_t b = 0u; b < nb; ++b) {
                int32_t sq = 0;
                for (uint32_t j = 0u; j < 64u; ++j) {
                    const int8_t v = static_cast<int8_t>((static_cast<int>(rng >> 24) % 97) - 48);
                    rng = rng * 1664525u + 1013904223u;
                    xq[t * dim + b * 64u + j] = v;
                    sq += v;
                }
                xcorr[t * nb + b] = 60.0f * xsc[t * nb + b] * static_cast<float>(sq);
            }
            xq_ptrs[t] = xq.data() + t * dim;
            xsc_ptrs[t] = xsc.data() + t * nb;
            xcorr_ptrs[t] = xcorr.data() + t * nb;
        }

        const uint8_t* g_q1 = exp1_q1.data();
        const auto* g_sc1 = reinterpret_cast<const uint16_t*>(g_q1 + strix::htq1_soa_q1_bytes(inter, dim));
        const uint8_t* u_q1 = g_q1 + strix::htq1_soa_mat_bytes(inter, dim);
        const auto* u_sc1 = reinterpret_cast<const uint16_t*>(u_q1 + strix::htq1_soa_q1_bytes(inter, dim));

        float gs_sc[3]{}, us_sc[3]{}, gs_avx2[3]{}, us_avx2[3]{};
        strix::ds41::ds41_htq1_soa_dual_multi_dot_q8_dispatch(
            g_q1, g_sc1, u_q1, u_sc1, xq_ptrs, xsc_ptrs, xcorr_ptrs, cnt, nb, gs_sc, us_sc, false, true);
        strix::ds41::ds41_htq1_soa_dual_multi_dot_q8_dispatch(
            g_q1, g_sc1, u_q1, u_sc1, xq_ptrs, xsc_ptrs, xcorr_ptrs, cnt, nb, gs_avx2, us_avx2, false, false);
        for (uint32_t t = 0u; t < cnt; ++t) {
            CHECK(std::fabs(gs_sc[t] - gs_avx2[t]) < 1e-4f);
            CHECK(std::fabs(us_sc[t] - us_avx2[t]) < 1e-4f);
        }
        if (strix::ds41::ds41_cpu_has_avx512_vnni()) {
            float gs_512[3]{}, us_512[3]{};
            strix::ds41::ds41_htq1_soa_dual_multi_dot_q8_dispatch(
                g_q1, g_sc1, u_q1, u_sc1, xq_ptrs, xsc_ptrs, xcorr_ptrs, cnt, nb, gs_512, us_512, true, false);
            for (uint32_t t = 0u; t < cnt; ++t) {
                CHECK(std::fabs(gs_sc[t] - gs_512[t]) < 1e-4f);
                CHECK(std::fabs(us_sc[t] - us_512[t]) < 1e-4f);
            }

            const uint8_t* g_q2 = exp0_q2.data();
            const auto* g_sc2 = reinterpret_cast<const uint16_t*>(g_q2 + gate_q2_bytes);
            const uint8_t* u_q2 = g_q2 + gate_mat_bytes;
            const auto* u_sc2 = reinterpret_cast<const uint16_t*>(u_q2 + gate_q2_bytes);
            const size_t q2_row = dim / 4u;
            const size_t sc_row = dim / 64u;
            float q_g0[3]{}, q_u0[3]{}, q_g1[3]{}, q_u1[3]{};
            float d_g0[3]{}, d_u0[3]{}, d_g1[3]{}, d_u1[3]{};
            strix::ds41::detail::htq2_soa_quad_multi_dot_q8_avx512(
                g_q2, g_sc2, u_q2, u_sc2,
                g_q2 + q2_row, g_sc2 + sc_row, u_q2 + q2_row, u_sc2 + sc_row,
                xq_ptrs, xsc_ptrs, xcorr_ptrs, cnt, nb, q_g0, q_u0, q_g1, q_u1);
            strix::ds41::ds41_htq2_soa_dual_multi_dot_q8_dispatch(
                g_q2, g_sc2, u_q2, u_sc2, xq_ptrs, xsc_ptrs, xcorr_ptrs, cnt, nb, d_g0, d_u0, true);
            strix::ds41::ds41_htq2_soa_dual_multi_dot_q8_dispatch(
                g_q2 + q2_row, g_sc2 + sc_row, u_q2 + q2_row, u_sc2 + sc_row,
                xq_ptrs, xsc_ptrs, xcorr_ptrs, cnt, nb, d_g1, d_u1, true);
            for (uint32_t t = 0u; t < cnt; ++t) {
                CHECK(std::fabs(q_g0[t] - d_g0[t]) < 1e-4f);
                CHECK(std::fabs(q_u0[t] - d_u0[t]) < 1e-4f);
                CHECK(std::fabs(q_g1[t] - d_g1[t]) < 1e-4f);
                CHECK(std::fabs(q_u1[t] - d_u1[t]) < 1e-4f);
            }
        }
    }

    // 2. Write STRIXE2 (hot=0, cold=1) vs mixed STRIXE2 (hot=0) + STRIXE3 (cold=1)
    const auto hot_p = tmp_dir / "mix_hot.strixe";
    const auto cold2_p = tmp_dir / "mix_cold_e2.strixe";
    const auto cold3_p = tmp_dir / "mix_cold_e3.strixe";
    const std::vector<float> gb = {0.1f, -0.2f};
    write_strixe2_subset(hot_p, 7u, exp0_q2, {0u}, gb, 2u, dim, inter);
    write_strixe2_subset(cold2_p, 7u, exp1_q2, {1u}, gb, 2u, dim, inter);
    write_strixe3_subset(cold3_p, 7u, exp1_q1, {1u}, gb, 2u, dim, inter);

    strix::ds41::Ds41ExpertLayer layer_e2, layer_mix;
    std::string err;
    CHECK(layer_e2.open(hot_p.string(), cold2_p.string(), &err));
    CHECK(layer_mix.open(hot_p.string(), cold3_p.string(), &err));
    CHECK(!layer_e2.is_htq1_expert(0u) && !layer_e2.is_htq1_expert(1u));
    CHECK(!layer_mix.is_htq1_expert(0u) && layer_mix.is_htq1_expert(1u));

    const uint32_t B = 5u;
    std::vector<float> x_in(B * dim);
    for (float& v : x_in) v = rand_sym(rng) * 0.4f;

    // 2a: Cosine similarity between HTQ1 and HTQ2 on expert 1 alone (3-matrix SwiGLU chain)
    {
        std::vector<uint32_t> eids(B, 1u);
        std::vector<float> ewts(B, 1.0f);
        std::vector<float> y_q2(B * dim, 0.0f), y_q1(B * dim, 0.0f);
        strix::ds41::ds41_htq2_soa_moe_cpu(layer_e2, x_in.data(), eids.data(), ewts.data(), B, 1u, 10.0f, 1.0f, y_q2.data());
        strix::ds41::ds41_htq2_soa_moe_cpu(layer_mix, x_in.data(), eids.data(), ewts.data(), B, 1u, 10.0f, 1.0f, y_q1.data());
        double dot = 0.0, n2 = 0.0, n1 = 0.0;
        for (size_t i = 0; i < y_q2.size(); ++i) {
            dot += static_cast<double>(y_q2[i]) * y_q1[i];
            n2 += static_cast<double>(y_q2[i]) * y_q2[i];
            n1 += static_cast<double>(y_q1[i]) * y_q1[i];
        }
        const double cos_q1 = dot / (std::sqrt(n2) * std::sqrt(n1) + 1e-12);
        CHECK(std::isfinite(cos_q1) && cos_q1 > 0.55);
        std::printf("[test_ds41_runtime] HTQ1 vs HTQ2 expert cosine similarity = %.4f OK\n", cos_q1);
    }

    // 2b: Router-weighted mixed MoE parity (exp0 hot 0.85, exp1 cold 0.15) STRIXE2 vs STRIXE2+STRIXE3
    {
        std::vector<uint32_t> eids(B * 2u);
        std::vector<float> ewts(B * 2u);
        for (uint32_t b = 0u; b < B; ++b) {
            eids[b * 2u + 0u] = 0u;
            eids[b * 2u + 1u] = 1u;
            ewts[b * 2u + 0u] = 0.85f;
            ewts[b * 2u + 1u] = 0.15f;
        }
        std::vector<float> y_e2(B * dim, 0.0f), y_mix(B * dim, 0.0f);
        strix::ds41::ds41_htq2_soa_moe_cpu(layer_e2, x_in.data(), eids.data(), ewts.data(), B, 2u, 10.0f, 1.5f, y_e2.data());
        strix::ds41::ds41_htq2_soa_moe_cpu(layer_mix, x_in.data(), eids.data(), ewts.data(), B, 2u, 10.0f, 1.5f, y_mix.data());
        double dot = 0.0, n2 = 0.0, nm = 0.0;
        for (size_t i = 0; i < y_e2.size(); ++i) {
            CHECK(std::isfinite(y_mix[i]));
            dot += static_cast<double>(y_e2[i]) * y_mix[i];
            n2 += static_cast<double>(y_e2[i]) * y_e2[i];
            nm += static_cast<double>(y_mix[i]) * y_mix[i];
        }
        const double cos_mix = dot / (std::sqrt(n2) * std::sqrt(nm) + 1e-12);
        CHECK(std::isfinite(cos_mix) && cos_mix > 0.94);
        std::printf("[test_ds41_runtime] Mixed STRIXE2+STRIXE3 weighted MoE B=5 cos=%.4f OK\n", cos_mix);
    }
}

void test_split_5_plus_4_pipeline_codec_and_relay() {
    strix::link::Psk psk{};
    for (size_t i = 0; i < psk.bytes.size(); ++i) psk.bytes[i] = static_cast<uint8_t>(0x33u + i);
    psk.valid = true;

    std::atomic<uint32_t> s2_frames{0u}, s3_frames{0u};
    bool split_aborted = false;
    uint32_t expected_seq = 91u;
    uint32_t abort_part_b_start = 0u;
    uint32_t cont_part_b_start = 0u;
    uint32_t s3_part_a_cnt = 0u, s3_part_b_abort_skip_cnt = 0u, s3_part_b_cont_cnt = 0u;
    std::vector<uint8_t> cached_abort_reply;

    auto pack88 = [](uint32_t n_em, uint32_t nd_len, uint32_t tag_base) {
        std::vector<uint8_t> out(88u, 0u);
        uint32_t em[9]{}, nd[9]{};
        for (uint32_t i = 0u; i < n_em && i < 9u; ++i) em[i] = tag_base + i;
        for (uint32_t i = 0u; i < nd_len && i < 9u; ++i) nd[i] = tag_base + 100u + i;
        std::memcpy(out.data() + 0u, &n_em, 4u);
        std::memcpy(out.data() + 4u, &nd_len, 4u);
        std::memcpy(out.data() + 8u, em, 36u);
        std::memcpy(out.data() + 44u, nd, 36u);
        return out;
    };

    strix::ds41::Ds41PipelineStageServer stage3, stage2;
    std::string err;
    CHECK(stage3.start(
        0, psk,
        [&](strix::ds41::Ds41PipePacket& pkt, std::vector<uint8_t>& verify_out) -> bool {
            s3_frames.fetch_add(1u);
            CHECK(pkt.hdr.seq_id == expected_seq && pkt.is_verify_spec);
            if (pkt.hdr.opcode == strix::kPipeOpFwdSplitA) {
                CHECK(pkt.hdr.batch_tokens >= 2u && pkt.hdr.batch_tokens <= 5u);
                ++s3_part_a_cnt;
                if (pkt.hdr.start_pos == 100u || pkt.hdr.start_pos == 300u) {
                    // Simulate early rejection in Part A -> precompute 88B reply & mark fast-skip for Part B
                    split_aborted = true;
                    abort_part_b_start = pkt.hdr.start_pos + pkt.hdr.batch_tokens;
                    cached_abort_reply = pack88(pkt.hdr.start_pos == 100u ? 3u : 2u, 5u, 700u);
                } else {
                    // Simulate full acceptance in Part A -> continue on Part B
                    split_aborted = false;
                    cont_part_b_start = pkt.hdr.start_pos + pkt.hdr.batch_tokens;
                }
                return true;
            }
            CHECK(pkt.hdr.opcode == strix::kPipeOpFwdHop2);
            if (split_aborted && pkt.hdr.start_pos == abort_part_b_start) {
                split_aborted = false;
                ++s3_part_b_abort_skip_cnt;
                verify_out = cached_abort_reply;
                return true;
            }
            if (pkt.hdr.start_pos == cont_part_b_start) {
                ++s3_part_b_cont_cnt;
                verify_out = pack88(pkt.hdr.start_pos == 402u ? 5u : 8u, 5u, 900u);
                return true;
            }
            return false;
        },
        "", 0, true, &err));

    CHECK(stage2.start(
        0, psk,
        [&](strix::ds41::Ds41PipePacket& pkt, std::vector<uint8_t>&) -> bool {
            s2_frames.fetch_add(1u);
            for (size_t i = 0; i < 64u && i < pkt.residual.size(); ++i) pkt.residual[i] += 0.25f;
            return true;
        },
        "127.0.0.1", stage3.listen_port(), true, &err));

    strix::ds41::Ds41PipelineLeadClient lead;
    CHECK(lead.connect("127.0.0.1", stage2.listen_port(), psk, true, &err));

    auto make_pkt = [&](uint8_t op, uint16_t b, uint32_t pos) {
        strix::ds41::Ds41PipePacket p;
        p.hdr.opcode = op;
        p.hdr.batch_tokens = b;
        p.hdr.seq_id = expected_seq;
        p.hdr.start_pos = pos;
        p.residual.assign(static_cast<size_t>(b) * strix::ds41::Ds41PipeCodec::kResidualFloatsPerTok, 0.5f);
        p.pre_mix.assign(static_cast<size_t>(b) * 4u, 0.25f);
        p.token_ids.assign(b, 42u);
        p.is_verify_spec = true;
        p.has_sample_params = true;
        return p;
    };

    // Scenario 1: Aborted Part A (start_pos=100, B=5) + fast-skipped Part B (start_pos=105, B=4)
    {
        auto pkt_a = make_pkt(strix::kPipeOpFwdSplitA, 5u, 100u);
        auto pkt_b = make_pkt(strix::kPipeOpFwdHop1, 4u, 105u);
        CHECK(lead.send_split_a(pkt_a, &err));
        std::vector<uint8_t> ret;
        CHECK(lead.step(pkt_b, ret, nullptr, &err));
        CHECK(ret.size() == 88u);
        uint32_t n_em = 0u, nd_len = 0u, em0 = 0u;
        std::memcpy(&n_em, ret.data(), 4u);
        std::memcpy(&nd_len, ret.data() + 4u, 4u);
        std::memcpy(&em0, ret.data() + 8u, 4u);
        CHECK(n_em == 3u && nd_len == 5u && em0 == 700u);
    }

    // Scenario 2: Accepted Part A (start_pos=200, B=5) + continued Part B (start_pos=205, B=3)
    {
        auto pkt_a = make_pkt(strix::kPipeOpFwdSplitA, 5u, 200u);
        auto pkt_b = make_pkt(strix::kPipeOpFwdHop1, 3u, 205u);
        CHECK(lead.send_split_a(pkt_a, &err));
        std::vector<uint8_t> ret;
        CHECK(lead.step(pkt_b, ret, nullptr, &err));
        CHECK(ret.size() == 88u);
        uint32_t n_em = 0u, nd_len = 0u, em0 = 0u;
        std::memcpy(&n_em, ret.data(), 4u);
        std::memcpy(&nd_len, ret.data() + 4u, 4u);
        std::memcpy(&em0, ret.data() + 8u, 4u);
        CHECK(n_em == 8u && nd_len == 5u && em0 == 900u);
    }

    // Scenario 3: Aborted 2+3 Part A (start_pos=300, B=2) + fast-skipped Part B (start_pos=302, B=3)
    {
        auto pkt_a = make_pkt(strix::kPipeOpFwdSplitA, 2u, 300u);
        auto pkt_b = make_pkt(strix::kPipeOpFwdHop1, 3u, 302u);
        CHECK(lead.send_split_a(pkt_a, &err));
        std::vector<uint8_t> ret;
        CHECK(lead.step(pkt_b, ret, nullptr, &err));
        CHECK(ret.size() == 88u);
        uint32_t n_em = 0u, nd_len = 0u, em0 = 0u;
        std::memcpy(&n_em, ret.data(), 4u);
        std::memcpy(&nd_len, ret.data() + 4u, 4u);
        std::memcpy(&em0, ret.data() + 8u, 4u);
        CHECK(n_em == 2u && nd_len == 5u && em0 == 700u);
    }

    // Scenario 4: Accepted 2+3 Part A (start_pos=400, B=2) + continued Part B (start_pos=402, B=3)
    {
        auto pkt_a = make_pkt(strix::kPipeOpFwdSplitA, 2u, 400u);
        auto pkt_b = make_pkt(strix::kPipeOpFwdHop1, 3u, 402u);
        CHECK(lead.send_split_a(pkt_a, &err));
        std::vector<uint8_t> ret;
        CHECK(lead.step(pkt_b, ret, nullptr, &err));
        CHECK(ret.size() == 88u);
        uint32_t n_em = 0u, nd_len = 0u, em0 = 0u;
        std::memcpy(&n_em, ret.data(), 4u);
        std::memcpy(&nd_len, ret.data() + 4u, 4u);
        std::memcpy(&em0, ret.data() + 8u, 4u);
        CHECK(n_em == 5u && nd_len == 5u && em0 == 900u);
    }

    CHECK(s2_frames.load() == 8u && s3_frames.load() == 8u);
    CHECK(s3_part_a_cnt == 4u && s3_part_b_abort_skip_cnt == 2u && s3_part_b_cont_cnt == 2u);
    std::printf("[test_ds41_runtime] Split 5+4 & 2+3 kPipeOpFwdSplitA 3-stage loopback (abort-skip + continuation) OK\n");
}

void test_tiled_mla_attention_and_ops(const std::filesystem::path& tmp_dir) {
    // 1. Direct ds41_dot8_f32 and ds41_axpy8_mask_f32 parity against 8 single-head calls (head_dim = 512)
    uint32_t rng = 0x71AED808u;
    constexpr uint32_t HD = 512u;
    std::vector<float> q8(8u * HD), kv(HD), o8_tiled(8u * HD), o8_ref(8u * HD);
    for (float& v : q8) v = rand_sym(rng) * 0.5f;
    for (float& v : kv) v = rand_sym(rng) * 0.5f;
    for (float& v : o8_ref) v = rand_sym(rng) * 0.25f;
    o8_tiled = o8_ref;

    float dots8[8]{};
    strix::ds41::ds41_dot8_f32(q8.data(), HD, kv.data(), HD, dots8);
    for (uint32_t i = 0u; i < 8u; ++i) {
        const float d_ref = strix::ds41::ds41_dot_f32(q8.data() + i * HD, kv.data(), HD);
        CHECK(std::fabs(dots8[i] - d_ref) < 1e-5f);
    }

    for (uint8_t mask : {uint8_t{0xFFu}, uint8_t{0xA5u}}) {
        float alphas[8];
        for (uint32_t i = 0u; i < 8u; ++i) {
            alphas[i] = (mask & (1u << i)) ? (0.05f * static_cast<float>(i + 1u)) : 0.0f;
            if (mask & (1u << i)) {
                strix::ds41::ds41_axpy_f32(o8_ref.data() + i * HD, kv.data(), alphas[i], HD);
            }
        }
        strix::ds41::ds41_axpy8_mask_f32(o8_tiled.data(), HD, kv.data(), alphas, mask, HD);
        for (size_t idx = 0; idx < o8_ref.size(); ++idx) {
            CHECK(std::fabs(o8_tiled[idx] - o8_ref[idx]) < 1e-5f);
        }
    }

    // 2. Full Ds41LayerRunner n_heads = 16 MLA attention finite/parity test (B=1 & B=5)
    const uint32_t dim = 256u, inter = 128u, kv_dim = 128u, n_heads = 16u, q_lora = 128u, o_lora = 64u;
    const auto lay_dir = tmp_dir / "tiled_mla_16h";
    std::filesystem::create_directories(lay_dir);
    write_synth_layer_files(lay_dir, 0u, dim, inter, kv_dim, n_heads, q_lora, o_lora, 4u, false, 1u, 128u, 0x91827364u);
    strix::ds41::Ds41Config cfg;
    cfg.dim = dim; cfg.moe_inter_dim = inter; cfg.n_layers = 1u;
    cfg.n_routed_experts = 4u; cfg.n_hot_experts = 4u; cfg.topk = 2u;
    cfg.kv_head_dim = kv_dim; cfg.sliding_window = 128u;
    cfg.compress_ratios.fill(0u);
    std::string lerr;
    strix::ds41::Ds41LayerRunner runner(cfg);
    CHECK(runner.init(0u, lay_dir.string(), &lerr));
    CHECK(runner.prepare_cpu_q8_64(true));

    std::vector<float> x1(4u * dim), pm1(4u, 0.0f);
    for (float& v : x1) v = rand_sym(rng) * 0.25f;
    pm1[0] = 1.0f;
    CHECK(runner.forward(x1.data(), 1u, 0u, nullptr, &lerr, pm1.data(), nullptr));
    for (float v : x1) CHECK(std::isfinite(v));

    std::vector<float> x5(5u * 4u * dim), pm5(5u * 4u, 0.0f);
    for (float& v : x5) v = rand_sym(rng) * 0.25f;
    for (uint32_t b = 0u; b < 5u; ++b) pm5[b * 4u] = 1.0f;
    CHECK(runner.forward(x5.data(), 5u, 1u, nullptr, &lerr, pm5.data(), nullptr));
    for (float v : x5) CHECK(std::isfinite(v));
    std::printf("[test_ds41_runtime] Tiled 8-head MLA dot8/axpy8 + 16-head LayerRunner B=1,5 OK\n");
}

void test_cuda_htq1_mixed_moe_parity(const std::filesystem::path& tmp_dir) {
#ifdef _WIN32
    std::string dll_path;
    for (const auto& cand : {
             std::filesystem::current_path() / "Release" / "strix_ds41_cuda.dll",
             std::filesystem::current_path() / "Glacier.Strix" / "build-win" / "Release" / "strix_ds41_cuda.dll",
         }) {
        if (std::filesystem::exists(cand)) {
            dll_path = cand.string();
            break;
        }
    }
    if (dll_path.empty()) {
        std::printf("[test_ds41_runtime] CUDA mixed HTQ2+HTQ1 test skipped (strix_ds41_cuda.dll not built)\n");
        return;
    }

    const uint32_t dim = 5120u, inter = 2304u, n_hot = 4u, n_cold = 4u, n_tot = n_hot + n_cold;
    const size_t htq2_stride = strix::htq2_soa_expert_stride_bytes(dim, inter);
    const size_t htq1_stride = strix::htq1_soa_expert_stride_bytes(dim, inter);
    const size_t gate_q2_bytes = strix::htq2_soa_q2_bytes(inter, dim);
    const size_t gate_sc_bytes = strix::htq2_soa_scale_bytes(inter, dim);
    const size_t gate_mat_bytes = gate_q2_bytes + gate_sc_bytes;
    const size_t down_q2_bytes = strix::htq2_soa_q2_bytes(dim, inter);
    const size_t down_sc_bytes = strix::htq2_soa_scale_bytes(dim, inter);

    std::vector<uint8_t> hot_blobs(n_hot * htq2_stride, 0u);
    std::vector<uint8_t> cold_q2(n_cold * htq2_stride, 0u);
    std::vector<uint8_t> cold_q1(n_cold * htq1_stride, 0u);
    for (uint32_t e = 0u; e < n_tot; ++e) {
        uint8_t* dst = (e < n_hot) ? (hot_blobs.data() + e * htq2_stride) : (cold_q2.data() + (e - n_hot) * htq2_stride);
        auto fill = [&](size_t off, size_t q2b, size_t scb, uint32_t s_off) {
            for (size_t i = 0; i < q2b; ++i) dst[off + i] = static_cast<uint8_t>((i * 41u + (e + s_off) * 29u) & 0xFFu);
            auto* sp = reinterpret_cast<uint16_t*>(dst + off + q2b);
            for (size_t i = 0; i < scb / 2u; ++i) sp[i] = strix::f32_to_fp16(0.025f + 0.002f * static_cast<float>((e + s_off + i) % 9u));
        };
        fill(0u, gate_q2_bytes, gate_sc_bytes, 1u);
        fill(gate_mat_bytes, gate_q2_bytes, gate_sc_bytes, 3u);
        fill(2u * gate_mat_bytes, down_q2_bytes, down_sc_bytes, 7u);
        if (e >= n_hot) {
            strix::convert_htq2_soa_expert_to_htq1_soa(dst, cold_q1.data() + (e - n_hot) * htq1_stride, dim, inter);
        }
    }

    auto write_e = [&](const std::filesystem::path& p, const char magic[8], uint32_t ver,
                       const std::vector<uint16_t>& ids, size_t estride, const std::vector<uint8_t>& pl) {
        strix::StrixExpertFileHeader h{};
        std::memcpy(h.magic, magic, 8);
        h.version = ver;
        h.layer_id = 25u;
        h.dim = dim;
        h.inter_dim = inter;
        h.n_total_experts = n_tot;
        h.n_hot_experts = static_cast<uint32_t>(ids.size());
        h.n_cold_experts = n_tot - static_cast<uint32_t>(ids.size());
        h.expert_stride_bytes = static_cast<uint32_t>(estride);
        const size_t meta_bytes = 64u + 4u * n_tot + 2u * ids.size();
        h.hot_data_offset = (meta_bytes + 4095u) & ~size_t(4095u);
        std::vector<float> gb(n_tot, 0.0f);
        std::ofstream ofs(p, std::ios::binary);
        ofs.write(reinterpret_cast<const char*>(&h), sizeof(h));
        ofs.write(reinterpret_cast<const char*>(gb.data()), n_tot * sizeof(float));
        ofs.write(reinterpret_cast<const char*>(ids.data()), ids.size() * sizeof(uint16_t));
        const size_t pad = h.hot_data_offset - meta_bytes;
        if (pad > 0u) { std::vector<uint8_t> zp(pad, 0u); ofs.write(reinterpret_cast<const char*>(zp.data()), pad); }
        ofs.write(reinterpret_cast<const char*>(pl.data()), static_cast<std::streamsize>(pl.size()));
    };

    const auto hot_p = tmp_dir / "cuda_mix_hot.strixe";
    const auto cold_p = tmp_dir / "cuda_mix_cold.strixe";
    write_e(hot_p, "STRIXE2\0", 2u, {0u, 1u, 2u, 3u}, htq2_stride, hot_blobs);
    write_e(cold_p, "STRIXE3\0", 3u, {4u, 5u, 6u, 7u}, htq1_stride, cold_q1);

    strix::ds41::Ds41ExpertLayer layer;
    std::string err;
    CHECK(layer.open(hot_p.string(), cold_p.string(), &err));
    CHECK(layer.n_loaded_cold_experts() == n_cold);
    for (uint32_t s = 0u; s < n_cold; ++s) CHECK(layer.cold_expert_id(s) == static_cast<int32_t>(n_hot + s));

    auto cuda_moe = strix::ds41::create_ds41_cuda_moe_backend(dll_path, 0, 1536u, &err);
    CHECK(cuda_moe != nullptr);
    CHECK(cuda_moe->q1_pool_slots() >= n_cold);

    for (uint32_t e = 0u; e < n_hot; ++e) {
        CHECK(cuda_moe->prewarm_expert((layer.cache_key_id() << 16) | e, layer.get_expert_ptr(e)));
    }
    for (uint32_t e = n_hot; e < n_tot; ++e) {
        CHECK(cuda_moe->prewarm_expert(((layer.cache_key_id() << 16) | e) | 0x80000000u, layer.get_expert_ptr(e)));
    }

    uint32_t rng = 0x51A71214u;
    double worst_cos = 1.0;
    for (uint32_t B : {1u, 2u, 5u, 9u}) {
        const uint32_t topk = 6u;
        std::vector<float> x_in(B * dim);
        for (float& v : x_in) v = rand_sym(rng) * 0.25f;
        std::vector<uint32_t> eids(B * topk);
        std::vector<float> ewts(B * topk, 1.0f / static_cast<float>(topk));
        for (uint32_t b = 0u; b < B; ++b) {
            for (uint32_t k = 0u; k < topk; ++k) eids[b * topk + k] = (b * 3u + k) % n_tot;
        }
        std::vector<float> y_gpu(B * dim, 0.0f), y_cpu(B * dim, 0.0f);
        CHECK(cuda_moe->run_moe(layer, x_in.data(), eids.data(), ewts.data(), B, topk, 10.0f, 1.5f, y_gpu.data()));
        strix::ds41::ds41_htq2_soa_moe_cpu(layer, x_in.data(), eids.data(), ewts.data(), B, topk, 10.0f, 1.5f, y_cpu.data());
        double dot = 0.0, ng = 0.0, nc = 0.0;
        for (size_t i = 0; i < y_cpu.size(); ++i) {
            CHECK(std::isfinite(y_gpu[i]));
            dot += static_cast<double>(y_gpu[i]) * y_cpu[i];
            ng += static_cast<double>(y_gpu[i]) * y_gpu[i];
            nc += static_cast<double>(y_cpu[i]) * y_cpu[i];
        }
        const double cs = dot / (std::sqrt(ng) * std::sqrt(nc) + 1e-12);
        worst_cos = std::min(worst_cos, cs);
        CHECK(cs >= 0.9995);
    }
    uint64_t hits = 0ull, total = 0ull;
    size_t du = 0u, dc = 0u;
    CHECK(cuda_moe->get_cache_stats(hits, total, du, dc));
    CHECK(total > 0ull && hits == total);
    std::printf("[test_ds41_runtime] CUDA dual-pool HTQ2+HTQ1 MoE parity (B=1,2,5,9 worst_cos=%.6f, hits=%llu/%llu, q1_slots=%u) OK\n",
                worst_cos, static_cast<unsigned long long>(hits), static_cast<unsigned long long>(total), cuda_moe->q1_pool_slots());
#else
    (void)tmp_dir;
    std::printf("[test_ds41_runtime] CUDA dual-pool HTQ2+HTQ1 test skipped on non-Win32 host\n");
#endif
}

void test_phase7_simd_and_cuda_pinning(const std::filesystem::path& tmp_dir) {
    // 1. ds41_argmax_f32 (tie-breaking to lowest index, negative values, all -inf, non-multiple length)
    {
        uint32_t rng = 0x13572468u;
        for (uint32_t n : {137u, 1025u, 129280u}) {
            std::vector<float> buf(n);
            for (uint32_t i = 0u; i < n; ++i) buf[i] = -50.0f + rand_sym(rng) * 20.0f;
            const uint32_t first_tie = n / 3u;
            const uint32_t second_tie = (2u * n) / 3u;
            buf[first_tie] = -1.25f;
            buf[second_tie] = -1.25f;
            uint32_t best_idx = 999999u;
            float best_val = 0.0f;
            strix::ds41::ds41_argmax_f32(buf.data(), n, best_idx, best_val);
            CHECK(best_idx == first_tie && best_val == -1.25f);
        }
        std::vector<float> all_ninf(137u, -std::numeric_limits<float>::infinity());
        uint32_t bi = 99u;
        float bv = 1.0f;
        strix::ds41::ds41_argmax_f32(all_ninf.data(), static_cast<uint32_t>(all_ninf.size()), bi, bv);
        CHECK(bi == 0u && bv == -std::numeric_limits<float>::infinity());
    }

    // 2. ds41_softmax_prob_cutoff_f32 vs scalar reference
    {
        uint32_t rng = 0x24681357u;
        const uint32_t n = 129280u;
        std::vector<float> logits(n);
        for (uint32_t i = 0u; i < n; ++i) logits[i] = -25.0f + rand_sym(rng) * 5.0f;
        logits[500u] = 4.2f;
        logits[7777u] = 3.9f;
        logits[88888u] = 1.0f;
        uint32_t mx_idx = 0u;
        float max_l = -std::numeric_limits<float>::infinity();
        strix::ds41::ds41_argmax_f32(logits.data(), n, mx_idx, max_l);
        CHECK(mx_idx == 500u && std::fabs(max_l - 4.2f) < 1e-6f);

        auto scalar_prob = [&](uint32_t tgt) -> float {
            const float cutoff = max_l - 12.0f;
            double se = 0.0;
            for (uint32_t v = 0u; v < n; ++v) {
                if (logits[v] >= cutoff) se += std::exp(static_cast<double>(logits[v] - max_l));
            }
            return (se > 0.0 && logits[tgt] >= cutoff)
                ? static_cast<float>(std::exp(static_cast<double>(logits[tgt] - max_l)) / se)
                : 0.0f;
        };
        for (uint32_t tgt : {500u, 7777u, 88888u, 100u}) {
            const float p_simd = strix::ds41::ds41_softmax_prob_cutoff_f32(logits.data(), n, tgt, max_l, 12.0f);
            const float p_ref = scalar_prob(tgt);
            CHECK(std::fabs(p_simd - p_ref) < 1e-6f);
        }
    }

    // 3. SIMD ds41_rmsnorm_f32, ds41_rmsnorm_bf16, ds41_hc_pre, ds41_hc_post parity (non-multiple & 5120)
    {
        uint32_t rng = 0x99887766u;
        for (uint32_t dim : {513u, 5120u}) {
            std::vector<float> x(dim), wf(dim), yf(dim), yb(dim), ref_f(dim), ref_b(dim);
            std::vector<uint16_t> wb(dim);
            for (uint32_t i = 0u; i < dim; ++i) {
                x[i] = rand_sym(rng) * 2.0f;
                wf[i] = 0.5f + rand_sym(rng) * 0.25f;
                uint32_t bits = 0u;
                std::memcpy(&bits, &wf[i], 4u);
                wb[i] = static_cast<uint16_t>(bits >> 16);
            }
            auto ref_rms = [&](bool is_bf16, std::vector<float>& dst) {
                double ss = 0.0;
                for (uint32_t i = 0u; i < dim; ++i) ss += static_cast<double>(x[i]) * x[i];
                const float inv = 1.0f / std::sqrt(static_cast<float>(ss / static_cast<double>(dim)) + 1e-20f);
                for (uint32_t i = 0u; i < dim; ++i) {
                    float wv = wf[i];
                    if (is_bf16) {
                        const uint32_t bbits = static_cast<uint32_t>(wb[i]) << 16;
                        std::memcpy(&wv, &bbits, 4u);
                    }
                    dst[i] = x[i] * inv * wv;
                }
            };
            ref_rms(false, ref_f);
            ref_rms(true, ref_b);
            strix::ds41::ds41_rmsnorm_f32(x.data(), wf.data(), yf.data(), dim, 1e-20f);
            strix::ds41::ds41_rmsnorm_bf16(x.data(), wb.data(), yb.data(), dim, 1e-20f);
            for (uint32_t i = 0u; i < dim; ++i) {
                CHECK(std::fabs(yf[i] - ref_f[i]) < 1e-6f);
                CHECK(std::fabs(yb[i] - ref_b[i]) < 1e-6f);
            }

            constexpr uint32_t B = 3u;
            std::vector<float> xs(B * 4u * dim), xs_ref, bo(B * dim), pre4(B * 4u), post4(B * 4u), comb16(B * 16u);
            std::vector<float> ho(B * dim), ho_ref(B * dim);
            for (float& v : xs) v = rand_sym(rng) * 0.5f;
            for (float& v : bo) v = rand_sym(rng) * 0.5f;
            for (float& v : pre4) v = 0.25f + rand_sym(rng) * 0.1f;
            for (float& v : post4) v = 0.5f + rand_sym(rng) * 0.2f;
            for (float& v : comb16) v = 0.25f + rand_sym(rng) * 0.05f;
            xs_ref = xs;
            for (uint32_t b = 0u; b < B; ++b) {
                const float* xb = xs_ref.data() + static_cast<size_t>(b) * 4u * dim;
                const float* pb = pre4.data() + b * 4u;
                float* hr = ho_ref.data() + static_cast<size_t>(b) * dim;
                for (uint32_t d = 0u; d < dim; ++d) {
                    hr[d] = pb[0] * xb[d] + pb[1] * xb[dim + d] + pb[2] * xb[2u * dim + d] + pb[3] * xb[3u * dim + d];
                }
            }
            strix::ds41::ds41_hc_pre(xs.data(), pre4.data(), dim, B, ho.data());
            for (size_t i = 0; i < ho.size(); ++i) CHECK(std::fabs(ho[i] - ho_ref[i]) < 1e-6f);

            for (uint32_t b = 0u; b < B; ++b) {
                float* xb = xs_ref.data() + static_cast<size_t>(b) * 4u * dim;
                const float* bob = bo.data() + static_cast<size_t>(b) * dim;
                const float* cm = comb16.data() + b * 16u;
                const float* ps = post4.data() + b * 4u;
                for (uint32_t d = 0u; d < dim; ++d) {
                    const float x0 = xb[d], x1 = xb[dim + d], x2 = xb[2u * dim + d], x3 = xb[3u * dim + d], bv = bob[d];
                    xb[0u * dim + d] = cm[0] * x0 + cm[4] * x1 + cm[8] * x2 + cm[12] * x3 + ps[0] * bv;
                    xb[1u * dim + d] = cm[1] * x0 + cm[5] * x1 + cm[9] * x2 + cm[13] * x3 + ps[1] * bv;
                    xb[2u * dim + d] = cm[2] * x0 + cm[6] * x1 + cm[10] * x2 + cm[14] * x3 + ps[2] * bv;
                    xb[3u * dim + d] = cm[3] * x0 + cm[7] * x1 + cm[11] * x2 + cm[15] * x3 + ps[3] * bv;
                }
            }
            strix::ds41::ds41_hc_post(xs.data(), bo.data(), comb16.data(), post4.data(), dim, B);
            for (size_t i = 0; i < xs.size(); ++i) CHECK(std::fabs(xs[i] - xs_ref[i]) < 1e-6f);
        }
    }

#ifdef _WIN32
    // 4. CUDA d_inline_scratch non-evicting 1st-touch misses + DSpark key_namespace >= 100 pinning
    std::string dll_path;
    for (const auto& cand : {
             std::filesystem::current_path() / "Release" / "strix_ds41_cuda.dll",
             std::filesystem::current_path() / "Glacier.Strix" / "build-win" / "Release" / "strix_ds41_cuda.dll",
         }) {
        if (std::filesystem::exists(cand)) {
            dll_path = cand.string();
            break;
        }
    }
    if (!dll_path.empty()) {
        const uint32_t dim = 5120u, inter = 2304u, n_exp = 40u;
        const size_t stride = strix::htq2_soa_expert_stride_bytes(dim, inter);
        const size_t gate_q2_bytes = strix::htq2_soa_q2_bytes(inter, dim);
        const size_t gate_sc_bytes = strix::htq2_soa_scale_bytes(inter, dim);
        const size_t gate_mat_bytes = gate_q2_bytes + gate_sc_bytes;
        const size_t down_q2_bytes = strix::htq2_soa_q2_bytes(dim, inter);
        const size_t down_sc_bytes = strix::htq2_soa_scale_bytes(dim, inter);
        std::vector<uint8_t> blobs(static_cast<size_t>(n_exp) * stride, 0u);
        std::vector<uint16_t> ids(n_exp);
        std::vector<float> gb(n_exp, 0.0f);
        for (uint32_t e = 0u; e < n_exp; ++e) {
            ids[e] = static_cast<uint16_t>(e);
            uint8_t* dst = blobs.data() + static_cast<size_t>(e) * stride;
            auto fill_m = [&](size_t off, size_t q2b, size_t scb, uint32_t s_off) {
                for (size_t i = 0; i < q2b; ++i) dst[off + i] = static_cast<uint8_t>((i * 53u + (e + s_off) * 31u) & 0xFFu);
                auto* sp = reinterpret_cast<uint16_t*>(dst + off + q2b);
                for (size_t i = 0; i < scb / 2u; ++i) sp[i] = strix::f32_to_fp16(0.025f + 0.002f * static_cast<float>((e + s_off + i) % 9u));
            };
            fill_m(0u, gate_q2_bytes, gate_sc_bytes, 1u);
            fill_m(gate_mat_bytes, gate_q2_bytes, gate_sc_bytes, 3u);
            fill_m(2u * gate_mat_bytes, down_q2_bytes, down_sc_bytes, 7u);
        }
        const auto pin_path = tmp_dir / "cuda_pin_40exp.strixe";
        write_strixe2_subset(pin_path, 14u, blobs, ids, gb, n_exp, dim, inter);

        strix::ds41::Ds41ExpertLayer bb_layer, ds_layer;
        std::string perr;
        CHECK(bb_layer.open(pin_path.string(), "", &perr));
        CHECK(ds_layer.open(pin_path.string(), "", &perr));
        ds_layer.set_key_namespace(100u);

        auto cuda_moe = strix::ds41::create_ds41_cuda_moe_backend(dll_path, 0, 512u, &perr);
        CHECK(cuda_moe != nullptr);
        const uint32_t pslots = cuda_moe->pool_slots();
        const uint32_t pin_ds = std::min<uint32_t>(10u, pslots / 3u);
        for (uint32_t e = 0u; e < pin_ds; ++e) {
            CHECK(cuda_moe->prewarm_expert((ds_layer.cache_key_id() << 16) | e, ds_layer.get_expert_ptr(e)));
        }
        for (uint32_t e = 0u; e + pin_ds < pslots; ++e) {
            CHECK(cuda_moe->prewarm_expert((bb_layer.cache_key_id() << 16) | e, bb_layer.get_expert_ptr(e)));
        }

        uint32_t rng = 0x55AA1214u;
        const uint32_t B = 2u, topk = 6u;
        std::vector<float> x_in(B * dim);
        for (float& v : x_in) v = rand_sym(rng) * 0.25f;
        std::vector<float> ewts(B * topk, 1.0f / static_cast<float>(topk));
        // Flood backbone pool with 20 iterations of rotating cold/warm experts (would evict any unpinned slot)
        for (uint32_t it = 0u; it < 20u; ++it) {
            std::vector<uint32_t> eids(B * topk);
            for (uint32_t i = 0u; i < B * topk; ++i) {
                eids[i] = 20u + ((it * 3u + i) % (n_exp - 20u));
            }
            std::vector<float> y_gpu(B * dim, 0.0f), y_cpu(B * dim, 0.0f);
            CHECK(cuda_moe->run_moe(bb_layer, x_in.data(), eids.data(), ewts.data(), B, topk, 10.0f, 1.5f, y_gpu.data()));
            if (it == 0u) {
                strix::ds41::ds41_htq2_soa_moe_cpu(bb_layer, x_in.data(), eids.data(), ewts.data(), B, topk, 10.0f, 1.5f, y_cpu.data());
                double dot = 0.0, ng = 0.0, nc = 0.0;
                for (size_t i = 0; i < y_cpu.size(); ++i) {
                    dot += static_cast<double>(y_gpu[i]) * y_cpu[i];
                    ng += static_cast<double>(y_gpu[i]) * y_gpu[i];
                    nc += static_cast<double>(y_cpu[i]) * y_cpu[i];
                }
                CHECK((dot / (std::sqrt(ng) * std::sqrt(nc) + 1e-12)) >= 0.9998);
            }
        }

        // Verify all pin_ds DSpark experts (100u namespace) remain 100% resident in VRAM (0 misses)
        uint64_t h0 = 0ull, t0 = 0ull, h1 = 0ull, t1 = 0ull;
        size_t du = 0u, dc = 0u;
        CHECK(cuda_moe->get_cache_stats(h0, t0, du, dc));
        std::vector<uint32_t> ds_eids(1u * 6u);
        std::vector<float> ds_wts(6u, 1.0f / 6.0f), y_ds(dim, 0.0f);
        for (uint32_t k = 0u; k < 6u; ++k) ds_eids[k] = k % pin_ds;
        CHECK(cuda_moe->run_moe(ds_layer, x_in.data(), ds_eids.data(), ds_wts.data(), 1u, 6u, 10.0f, 1.5f, y_ds.data()));
        CHECK(cuda_moe->get_cache_stats(h1, t1, du, dc));
        CHECK((t1 - t0) == 6ull && (h1 - h0) == 6ull);
        std::error_code ec;
        std::filesystem::remove(pin_path, ec);
    }
#endif
    std::printf("[test_ds41_runtime] Phase 7 SIMD argmax/softmax/rmsnorm/HC + CUDA DSpark pinning OK\n");
}

void test_phase9_simd_greedy_and_split3(const std::filesystem::path& tmp_dir) {
    // 1. AVX2 wht64_inplace involutive identity + Q8_64 matvec parity + mixed HTQ2/HTQ1 B=3 quad-dot MoE parity
    uint32_t rng = 0x20260909u;
    for (int trial = 0; trial < 8; ++trial) {
        float x0[64], x_rt[64];
        for (int i = 0; i < 64; ++i) {
            x0[i] = rand_sym(rng) * 3.0f;
            x_rt[i] = x0[i];
        }
        strix::wht64_inplace(x_rt);
        strix::wht64_inplace(x_rt);
        for (int i = 0; i < 64; ++i) {
            CHECK(std::fabs(x_rt[i] - x0[i]) < 1e-5f);
        }
    }

    {
        const uint32_t B = 3u, rows = 64u, cols = 256u;
        std::vector<float> w_f32(static_cast<size_t>(rows) * cols);
        std::vector<uint16_t> w_bf16(w_f32.size());
        for (float& v : w_f32) v = rand_sym(rng) * 0.5f;
        strix::ds41::ds41_f32_to_bf16(w_f32.data(), w_bf16.data(), w_f32.size());
        strix::ds41::Ds41TensorView w_tv{"BF16", {rows, cols}, reinterpret_cast<const uint8_t*>(w_bf16.data()), w_bf16.size() * sizeof(uint16_t)};
        std::vector<int8_t> w_q8;
        std::vector<float> w_sc;
        CHECK(strix::ds41::ds41_q8_64_quantize_matrix(&w_tv, w_q8, w_sc));
        std::vector<float> x(static_cast<size_t>(B) * cols);
        for (float& v : x) v = rand_sym(rng) * 1.2f;
        std::vector<float> y_q8(static_cast<size_t>(B) * rows, 0.0f), y_f32(static_cast<size_t>(B) * rows, 0.0f);
        strix::ds41::ds41_q8_64_matvec_batch(w_q8.data(), w_sc.data(), x.data(), cols, 0u, y_q8.data(), rows, 0u, rows, cols, B);
        strix::ds41::ds41_bf16_matvec_batch(w_bf16.data(), x.data(), cols, 0u, y_f32.data(), rows, 0u, rows, cols, 0u, B);
        double dot = 0.0, nq = 0.0, nf = 0.0;
        for (size_t i = 0; i < y_q8.size(); ++i) {
            dot += static_cast<double>(y_q8[i]) * y_f32[i];
            nq += static_cast<double>(y_q8[i]) * y_q8[i];
            nf += static_cast<double>(y_f32[i]) * y_f32[i];
        }
        CHECK((dot / (std::sqrt(nq) * std::sqrt(nf) + 1e-12)) >= 0.9999);
    }

    {
        const uint32_t dim = 5120u, inter = 2304u, n_hot = 4u, n_cold = 4u, n_tot = 8u;
        const size_t q2_stride = strix::htq2_soa_expert_stride_bytes(dim, inter);
        const size_t q1_stride = strix::htq1_soa_expert_stride_bytes(dim, inter);
        const size_t gate_q2 = strix::htq2_soa_q2_bytes(inter, dim);
        const size_t gate_sc = strix::htq2_soa_scale_bytes(inter, dim);
        const size_t gate_mat = gate_q2 + gate_sc;
        const size_t down_q2 = strix::htq2_soa_q2_bytes(dim, inter);
        const size_t down_sc = strix::htq2_soa_scale_bytes(dim, inter);
        std::vector<uint8_t> h_blob(n_hot * q2_stride, 0u), c_q1(n_cold * q1_stride, 0u), tmp_q2(q2_stride, 0u);
        for (uint32_t e = 0u; e < n_tot; ++e) {
            uint8_t* dst = (e < n_hot) ? (h_blob.data() + e * q2_stride) : tmp_q2.data();
            auto fill_m = [&](size_t off, size_t qb, size_t sb, uint32_t so) {
                for (size_t i = 0; i < qb; ++i) dst[off + i] = static_cast<uint8_t>((i * 53u + (e + so) * 31u) & 0xFFu);
                auto* sp = reinterpret_cast<uint16_t*>(dst + off + qb);
                for (size_t i = 0; i < sb / 2u; ++i) sp[i] = strix::f32_to_fp16(0.02f + 0.002f * static_cast<float>((e + so + i) % 9u));
            };
            fill_m(0u, gate_q2, gate_sc, 1u);
            fill_m(gate_mat, gate_q2, gate_sc, 3u);
            fill_m(2u * gate_mat, down_q2, down_sc, 7u);
            if (e >= n_hot) {
                strix::convert_htq2_soa_expert_to_htq1_soa(dst, c_q1.data() + (e - n_hot) * q1_stride, dim, inter);
            }
        }
        auto write_strixe = [&](const std::filesystem::path& p, const char magic[8], uint32_t ver,
                                const std::vector<uint16_t>& ids, size_t estride, const std::vector<uint8_t>& pl) {
            strix::StrixExpertFileHeader h{};
            std::memcpy(h.magic, magic, 8);
            h.version = ver; h.layer_id = 15u; h.dim = dim; h.inter_dim = inter;
            h.n_total_experts = n_tot; h.n_hot_experts = static_cast<uint32_t>(ids.size());
            h.n_cold_experts = n_tot - static_cast<uint32_t>(ids.size());
            h.expert_stride_bytes = static_cast<uint32_t>(estride);
            const size_t mb = 64u + 4u * n_tot + 2u * ids.size();
            h.hot_data_offset = (mb + 4095u) & ~size_t(4095u);
            std::vector<float> gb(n_tot, 0.0f);
            std::ofstream ofs(p, std::ios::binary);
            ofs.write(reinterpret_cast<const char*>(&h), sizeof(h));
            ofs.write(reinterpret_cast<const char*>(gb.data()), n_tot * sizeof(float));
            ofs.write(reinterpret_cast<const char*>(ids.data()), ids.size() * sizeof(uint16_t));
            const size_t pad = h.hot_data_offset - mb;
            if (pad > 0u) { std::vector<uint8_t> zp(pad, 0u); ofs.write(reinterpret_cast<const char*>(zp.data()), pad); }
            ofs.write(reinterpret_cast<const char*>(pl.data()), static_cast<std::streamsize>(pl.size()));
        };
        const auto hp = tmp_dir / "p9_quad_hot.strixe";
        const auto cp = tmp_dir / "p9_quad_cold.strixe";
        write_strixe(hp, "STRIXE2\0", 2u, {0u, 1u, 2u, 3u}, q2_stride, h_blob);
        write_strixe(cp, "STRIXE3\0", 3u, {4u, 5u, 6u, 7u}, q1_stride, c_q1);
        strix::ds41::Ds41ExpertLayer layer;
        std::string err;
        CHECK(layer.open(hp.string(), cp.string(), &err));

        const uint32_t B = 3u, topk = 6u;
        std::vector<float> x_in(B * dim);
        for (float& v : x_in) v = rand_sym(rng) * 0.25f;
        std::vector<uint32_t> eids(B * topk);
        std::vector<float> ewts(B * topk, 1.0f / static_cast<float>(topk));
        for (uint32_t b = 0u; b < B; ++b) {
            for (uint32_t k = 0u; k < topk; ++k) eids[b * topk + k] = (b + k) % n_tot;
        }
        std::vector<float> y_quad(B * dim, 0.0f), y_ref(B * dim, 0.0f);
        strix::ds41::ds41_htq2_soa_moe_cpu(layer, x_in.data(), eids.data(), ewts.data(), B, topk, 10.0f, 1.5f, y_quad.data());
        std::vector<float> x_rot(B * dim);
        for (uint32_t b = 0u; b < B; ++b) {
            strix::wht64_vector(x_in.data() + b * dim, x_rot.data() + b * dim, dim);
        }
        std::vector<strix::StrixExpertGroup> grp1(B * topk);
        const uint32_t ng1 = strix::build_expert_groups(eids.data(), ewts.data(), B, topk, 1.5f, grp1.data(), 1u);
        strix::ds41::ds41_htq2_soa_moe_groups_cpu(layer, x_rot.data(), grp1.data(), ng1, B, topk, 10.0f, y_ref.data(), true);
        double dot = 0.0, nq = 0.0, nr = 0.0;
        for (size_t i = 0; i < y_quad.size(); ++i) {
            CHECK(std::isfinite(y_quad[i]));
            dot += static_cast<double>(y_quad[i]) * y_ref[i];
            nq += static_cast<double>(y_quad[i]) * y_quad[i];
            nr += static_cast<double>(y_ref[i]) * y_ref[i];
        }
        CHECK((dot / (std::sqrt(nq) * std::sqrt(nr) + 1e-12)) >= 0.9999);
        layer.close();
        std::error_code ec;
        std::filesystem::remove(hp, ec);
        std::filesystem::remove(cp, ec);
    }

#ifdef _WIN32
    // 2. CUDA q8_argmax_batch + dspark_greedy_init/dspark_greedy_step parity vs CPU
    {
        std::string dll_path;
        for (const char* cand : {
                 "strix_ds41_cuda.dll",
                 "Release/strix_ds41_cuda.dll",
                 "Glacier.Strix/build-win/Release/strix_ds41_cuda.dll",
                 "build-win/Release/strix_ds41_cuda.dll"}) {
            std::error_code ec;
            if (std::filesystem::exists(cand, ec)) {
                dll_path = std::filesystem::absolute(cand, ec).string();
                break;
            }
        }
        std::string err;
        auto cuda_moe = dll_path.empty() ? nullptr : strix::ds41::create_ds41_cuda_moe_backend(dll_path, 0, 2048u, &err, 768u);
        auto* dense = cuda_moe ? strix::ds41::get_ds41_cuda_dense_backend(cuda_moe.get()) : nullptr;
        if (dense != nullptr) {
            const uint32_t vocab = 4096u, dim = 5120u, rank = 512u, B_lm = 4u, B_ds = 4u;
            std::vector<int8_t> w_lm_q8(static_cast<size_t>(vocab) * dim);
            std::vector<float> w_lm_sc(static_cast<size_t>(vocab) * (dim / 64u));
            for (size_t i = 0; i < w_lm_q8.size(); ++i) w_lm_q8[i] = static_cast<int8_t>(static_cast<int32_t>((i * 37u) % 241u) - 120);
            for (size_t i = 0; i < w_lm_sc.size(); ++i) w_lm_sc[i] = 0.01f + 0.001f * static_cast<float>(i % 13u);
            std::vector<float> x_lm(static_cast<size_t>(B_lm) * dim);
            for (float& v : x_lm) v = rand_sym(rng) * 0.5f;

            uint32_t ids_gpu[4]{}, ids_cpu[4]{};
            float vals_gpu[4]{};
            CHECK(dense->q8_argmax_batch(w_lm_q8.data(), w_lm_q8.size() * sizeof(int8_t),
                                         w_lm_sc.data(), w_lm_sc.size() * sizeof(float),
                                         x_lm.data(), dim, vocab, dim, B_lm, ids_gpu, vals_gpu));
            std::vector<float> logits_ref(static_cast<size_t>(B_lm) * vocab, 0.0f);
            CHECK(dense->q8_matvec_batch(w_lm_q8.data(), w_lm_q8.size() * sizeof(int8_t),
                                         w_lm_sc.data(), w_lm_sc.size() * sizeof(float),
                                         x_lm.data(), dim, 0u,
                                         logits_ref.data(), vocab, 0u, vocab, dim, B_lm));
            for (uint32_t b = 0u; b < B_lm; ++b) {
                float v_ref = -std::numeric_limits<float>::infinity();
                strix::ds41::ds41_argmax_f32(logits_ref.data() + static_cast<size_t>(b) * vocab, vocab, ids_cpu[b], v_ref);
                CHECK(ids_gpu[b] == ids_cpu[b]);
                CHECK(std::fabs(vals_gpu[b] - v_ref) < 1e-4f);
            }

            // DSpark greedy init + 4-step Markov argmax/prob parity
            const uint32_t sc_cols = dim / 32u, sc_rows = vocab / 32u;
            std::vector<uint8_t> wd_w(static_cast<size_t>(vocab) * dim), wd_s(static_cast<size_t>(sc_rows) * sc_cols, 126u);
            for (size_t i = 0; i < wd_w.size(); ++i) wd_w[i] = f32_to_e4m3fn(((i % 11u) - 5.0f) * 0.12f);
            strix::ds41::Ds41TensorView tv_w{"F8_E4M3", {vocab, dim}, wd_w.data(), wd_w.size()};
            strix::ds41::Ds41TensorView tv_s{"F8_E8M0", {sc_rows, sc_cols}, wd_s.data(), wd_s.size()};
            std::vector<int8_t> wm_q8(static_cast<size_t>(vocab) * rank);
            std::vector<float> wm_sc(static_cast<size_t>(vocab) * (rank / 64u));
            for (size_t i = 0; i < wm_q8.size(); ++i) wm_q8[i] = static_cast<int8_t>(static_cast<int32_t>((i * 29u) % 231u) - 115);
            for (size_t i = 0; i < wm_sc.size(); ++i) wm_sc[i] = 0.015f + 0.001f * static_cast<float>(i % 7u);
            std::vector<float> x_ds(static_cast<size_t>(B_ds) * dim), mkv_emb(rank);
            for (float& v : x_ds) v = rand_sym(rng) * 0.4f;
            for (float& v : mkv_emb) v = rand_sym(rng) * 0.6f;

            CHECK(dense->dspark_greedy_init(&tv_w, &tv_s, x_ds.data(), dim, vocab, dim, B_ds));
            std::vector<float> ds_ref(static_cast<size_t>(B_ds) * vocab, 0.0f), mb_ref(vocab, 0.0f);
            CHECK(dense->matvec_batch(&tv_w, &tv_s, x_ds.data(), dim, 0u, ds_ref.data(), vocab, 0u, vocab, dim, 0u, B_ds));
            CHECK(dense->q8_matvec_batch(wm_q8.data(), wm_q8.size() * sizeof(int8_t),
                                         wm_sc.data(), wm_sc.size() * sizeof(float),
                                         mkv_emb.data(), rank, 0u, mb_ref.data(), vocab, 0u, vocab, rank, 1u));
            for (uint32_t k = 0u; k < B_ds; ++k) {
                uint32_t tok_gpu = 0u, tok_cpu = 0u;
                float prob_gpu = 0.0f, max_cpu = -std::numeric_limits<float>::infinity();
                CHECK(dense->dspark_greedy_step(wm_q8.data(), wm_q8.size() * sizeof(int8_t),
                                                wm_sc.data(), wm_sc.size() * sizeof(float),
                                                mkv_emb.data(), rank, vocab, k, 12.0f, tok_gpu, prob_gpu));
                std::vector<float> row_ref(vocab);
                for (uint32_t v = 0u; v < vocab; ++v) {
                    row_ref[v] = ds_ref[static_cast<size_t>(k) * vocab + v] + mb_ref[v];
                }
                strix::ds41::ds41_argmax_f32(row_ref.data(), vocab, tok_cpu, max_cpu);
                const float prob_cpu = (tok_cpu <= 2u) ? 0.0f : strix::ds41::ds41_softmax_prob_cutoff_f32(row_ref.data(), vocab, tok_cpu, max_cpu, 12.0f);
                CHECK(tok_gpu == tok_cpu);
                CHECK(std::fabs(prob_gpu - prob_cpu) < 1e-4f);
            }
        }
    }
#endif

    // 3. 3-chunk 3+3+3 (kPipeOpFwdSplitA x 2 + kPipeOpFwdHop1) loopback test
    {
        strix::link::Psk psk{};
        for (size_t i = 0; i < psk.bytes.size(); ++i) psk.bytes[i] = static_cast<uint8_t>(0x66u + i);
        psk.valid = true;
        const uint32_t seq_id = 0x51A70003u;
        bool split_active = false, split_aborted = false;
        uint32_t next_pos = 0u;
        std::atomic<uint32_t> s3_full_calls{0u}, s3_skip_calls{0u}, s2_calls{0u};
        std::vector<uint8_t> abort_reply;

        auto pack88 = [](uint32_t n_em, uint32_t nd_len, uint32_t tag_base) {
            std::vector<uint8_t> out(88u, 0u);
            uint32_t em[9]{}, nd[9]{};
            for (uint32_t i = 0u; i < n_em && i < 9u; ++i) em[i] = tag_base + i;
            for (uint32_t i = 0u; i < nd_len && i < 9u; ++i) nd[i] = tag_base + 100u + i;
            std::memcpy(out.data() + 0u, &n_em, 4u);
            std::memcpy(out.data() + 4u, &nd_len, 4u);
            std::memcpy(out.data() + 8u, em, 36u);
            std::memcpy(out.data() + 44u, nd, 36u);
            return out;
        };

        strix::ds41::Ds41PipelineStageServer stage3, stage2;
        std::string err;
        CHECK(stage3.start(
            0, psk,
            [&](strix::ds41::Ds41PipePacket& pkt, std::vector<uint8_t>& verify_out) -> bool {
                CHECK(pkt.hdr.seq_id == seq_id && pkt.is_verify_spec);
                const bool is_split_a = (pkt.hdr.opcode == strix::kPipeOpFwdSplitA);
                if (split_active && pkt.hdr.start_pos == next_pos && split_aborted) {
                    ++s3_skip_calls;
                    next_pos += pkt.hdr.batch_tokens;
                    if (!is_split_a) {
                        split_active = false;
                        verify_out = abort_reply;
                    }
                    return true;
                }
                ++s3_full_calls;
                if (is_split_a) {
                    split_active = true;
                    next_pos = pkt.hdr.start_pos + pkt.hdr.batch_tokens;
                    if (pkt.hdr.start_pos == 100u) {
                        split_aborted = true;
                        abort_reply = pack88(2u, 4u, 700u);
                        stage3.send_early_abort(pkt.hdr.seq_id, 100u, 100u + pkt.hdr.batch_tokens);
                    } else if (pkt.hdr.start_pos == 202u) {
                        split_aborted = true;
                        abort_reply = pack88(5u, 4u, 800u);
                        stage3.send_early_abort(pkt.hdr.seq_id, 200u, 202u + pkt.hdr.batch_tokens);
                    } else {
                        split_aborted = false;
                    }
                    return true;
                }
                CHECK(pkt.hdr.opcode == strix::kPipeOpFwdHop2);
                split_active = false;
                verify_out = pack88(9u, 5u, 900u);
                return true;
            },
            "", 0, true, &err));
        CHECK(stage2.start(
            0, psk,
            [&](strix::ds41::Ds41PipePacket&, std::vector<uint8_t>&) -> bool {
                ++s2_calls;
                return true;
            },
            "127.0.0.1", stage3.listen_port(), true, &err));

        strix::ds41::Ds41PipelineLeadClient lead;
        CHECK(lead.connect("127.0.0.1", stage2.listen_port(), psk, true, &err));
        auto mk = [&](uint8_t op, uint16_t b, uint32_t pos) {
            strix::ds41::Ds41PipePacket p;
            p.hdr.opcode = op; p.hdr.batch_tokens = b; p.hdr.seq_id = seq_id; p.hdr.start_pos = pos;
            p.residual.assign(static_cast<size_t>(b) * strix::ds41::Ds41PipeCodec::kResidualFloatsPerTok, 0.25f);
            p.pre_mix.assign(static_cast<size_t>(b) * 4u, 0.25f);
            p.token_ids.assign(b, 42u);
            p.is_verify_spec = true;
            return p;
        };
        auto read_n = [](const std::vector<uint8_t>& r) {
            uint32_t n = 0u;
            std::memcpy(&n, r.data(), 4u);
            return n;
        };

        // Scenario 1: 2+3+4 Chunk-0 abort + relay early-abort short-circuit
        {
            std::vector<uint8_t> ret;
            CHECK(lead.send_split_a(mk(strix::kPipeOpFwdSplitA, 2u, 100u), &err));
            CHECK(lead.send_split_a(mk(strix::kPipeOpFwdSplitA, 3u, 102u), &err));
            std::this_thread::sleep_for(std::chrono::milliseconds(25));
            CHECK(lead.step(mk(strix::kPipeOpFwdHop1, 4u, 105u), ret, nullptr, &err));
            CHECK(read_n(ret) == 2u && s3_full_calls.load() == 1u && s3_skip_calls.load() == 2u && s2_calls.load() < 3u);
        }
        // Scenario 2: 2+3+4 Chunk-1 abort -> 2 full calls + 1 skip, n_em == 5
        {
            s3_full_calls.store(0u); s3_skip_calls.store(0u); s2_calls.store(0u);
            std::vector<uint8_t> ret;
            CHECK(lead.send_split_a(mk(strix::kPipeOpFwdSplitA, 2u, 200u), &err));
            CHECK(lead.send_split_a(mk(strix::kPipeOpFwdSplitA, 3u, 202u), &err));
            std::this_thread::sleep_for(std::chrono::milliseconds(25));
            CHECK(lead.step(mk(strix::kPipeOpFwdHop1, 4u, 205u), ret, nullptr, &err));
            CHECK(read_n(ret) == 5u && s3_full_calls.load() == 2u && s3_skip_calls.load() == 1u && s2_calls.load() < 3u);
        }
        // Scenario 3: Full 9-token 2+3+4 accept -> 3 full calls + 0 skips, n_em == 9
        {
            s3_full_calls.store(0u); s3_skip_calls.store(0u); s2_calls.store(0u);
            std::vector<uint8_t> ret;
            CHECK(lead.send_split_a(mk(strix::kPipeOpFwdSplitA, 2u, 300u), &err));
            CHECK(lead.send_split_a(mk(strix::kPipeOpFwdSplitA, 3u, 302u), &err));
            CHECK(lead.step(mk(strix::kPipeOpFwdHop1, 4u, 305u), ret, nullptr, &err));
            CHECK(read_n(ret) == 9u && s3_full_calls.load() == 3u && s3_skip_calls.load() == 0u && s2_calls.load() == 3u);
        }
        lead.close();
        stage2.stop();
        stage3.stop();
    }
    std::printf("[test_ds41_runtime] Phase 9 AVX2 WHT64/Quad-Q8 + CUDA greedy + 3-chunk 3+3+3 OK\n");
}

void test_phase11_anchor_overlap_and_4r_simd(const std::filesystem::path& tmp_dir) {
    uint32_t rng = 0x11112026u;
    const uint32_t cols = 256u;
    auto cos_sim = [](const float* a, const float* b, size_t n) -> double {
        double dot = 0.0, na = 0.0, nb = 0.0;
        for (size_t i = 0u; i < n; ++i) {
            dot += static_cast<double>(a[i]) * static_cast<double>(b[i]);
            na += static_cast<double>(a[i]) * static_cast<double>(a[i]);
            nb += static_cast<double>(b[i]) * static_cast<double>(b[i]);
        }
        return (na > 0.0 && nb > 0.0) ? (dot / (std::sqrt(na) * std::sqrt(nb))) : 0.0;
    };

    // 1. Quad-row Q8_64 & Q4_64 batched/grouped/dual matvec parity across odd tail row counts and B={1,4,5,9}
    {
        const uint32_t rows = 515u; // 128*4 + 3 tail rows
        std::vector<float> wf(static_cast<size_t>(rows) * cols);
        for (float& v : wf) v = rand_sym(rng) * 0.4f;
        strix::ds41::Ds41TensorView tvw{"F32", {rows, cols}, reinterpret_cast<const uint8_t*>(wf.data()), wf.size() * 4u};
        std::vector<int8_t> wq8;
        std::vector<uint8_t> wq4;
        std::vector<float> ws8, ws4;
        CHECK(strix::ds41::ds41_q8_64_quantize_matrix(&tvw, wq8, ws8));
        CHECK(strix::ds41::ds41_q4_64_quantize_matrix(&tvw, wq4, ws4));

        double min_q8_cos = 1.0, min_q4_cos = 1.0;
        for (uint32_t B : {1u, 4u, 5u, 9u}) {
            std::vector<float> x(static_cast<size_t>(B) * cols);
            for (float& v : x) v = rand_sym(rng) * 0.6f;
            std::vector<float> y_ref(static_cast<size_t>(B) * rows, 0.0f);
            std::vector<float> y_q8(static_cast<size_t>(B) * rows, 0.0f);
            std::vector<float> y_q4(static_cast<size_t>(B) * rows, 0.0f);
            strix::ds41::ds41_f32_matvec_batch(wf.data(), x.data(), cols, 0u, y_ref.data(), rows, 0u, rows, cols, 0u, B);
            strix::ds41::ds41_q8_64_matvec_batch(wq8.data(), ws8.data(), x.data(), cols, 0u, y_q8.data(), rows, 0u, rows, cols, B);
            strix::ds41::ds41_q4_64_matvec_batch(wq4.data(), ws4.data(), x.data(), cols, 0u, y_q4.data(), rows, 0u, rows, cols, 0u, B);
            const double c8 = cos_sim(y_ref.data(), y_q8.data(), y_ref.size());
            const double c4 = cos_sim(y_ref.data(), y_q4.data(), y_ref.size());
            min_q8_cos = std::min(min_q8_cos, c8);
            min_q4_cos = std::min(min_q4_cos, c4);
            CHECK(c8 >= 0.99995);
            CHECK(c4 >= 0.994);
        }

        // Grouped matvec parity (3 groups, 67 rows/group, group_in=128)
        const uint32_t o_groups = 3u, g_in = 128u, g_out = 67u, tot_g_rows = o_groups * g_out;
        std::vector<float> wg(static_cast<size_t>(tot_g_rows) * g_in);
        for (float& v : wg) v = rand_sym(rng) * 0.35f;
        strix::ds41::Ds41TensorView tvg{"F32", {tot_g_rows, g_in}, reinterpret_cast<const uint8_t*>(wg.data()), wg.size() * 4u};
        std::vector<int8_t> wgq8;
        std::vector<uint8_t> wgq4;
        std::vector<float> wgs8, wgs4;
        CHECK(strix::ds41::ds41_q8_64_quantize_matrix(&tvg, wgq8, wgs8));
        CHECK(strix::ds41::ds41_q4_64_quantize_matrix(&tvg, wgq4, wgs4));
        for (uint32_t B : {4u, 9u}) {
            std::vector<float> xg(static_cast<size_t>(B) * o_groups * g_in);
            for (float& v : xg) v = rand_sym(rng) * 0.5f;
            std::vector<float> yg_ref(static_cast<size_t>(B) * tot_g_rows, 0.0f);
            std::vector<float> yg_q8(static_cast<size_t>(B) * tot_g_rows, 0.0f);
            std::vector<float> yg_q4(static_cast<size_t>(B) * tot_g_rows, 0.0f);
            for (uint32_t g = 0u; g < o_groups; ++g) {
                strix::ds41::ds41_f32_matvec_batch(
                    wg.data(), xg.data(), o_groups * g_in, g * g_in,
                    yg_ref.data(), tot_g_rows, g * g_out, g_out, g_in, g * g_out, B);
            }
            strix::ds41::ds41_q8_64_grouped_matvec_batch(
                wgq8.data(), wgs8.data(), xg.data(), o_groups * g_in, 0u, g_in,
                yg_q8.data(), tot_g_rows, 0u, g_out, o_groups, B);
            strix::ds41::ds41_q4_64_grouped_matvec_batch(
                wgq4.data(), wgs4.data(), xg.data(), o_groups * g_in, 0u, g_in,
                yg_q4.data(), tot_g_rows, 0u, g_out, o_groups, B);
            CHECK(cos_sim(yg_ref.data(), yg_q8.data(), yg_ref.size()) >= 0.99995);
            CHECK(cos_sim(yg_ref.data(), yg_q4.data(), yg_ref.size()) >= 0.994);
        }

        // Dual matvec parity (rows0=259, rows1=257)
        const uint32_t rows0 = 259u, rows1 = 257u;
        std::vector<float> w0f(static_cast<size_t>(rows0) * cols), w1f(static_cast<size_t>(rows1) * cols);
        for (float& v : w0f) v = rand_sym(rng) * 0.3f;
        for (float& v : w1f) v = rand_sym(rng) * 0.3f;
        strix::ds41::Ds41TensorView tv0{"F32", {rows0, cols}, reinterpret_cast<const uint8_t*>(w0f.data()), w0f.size() * 4u};
        strix::ds41::Ds41TensorView tv1{"F32", {rows1, cols}, reinterpret_cast<const uint8_t*>(w1f.data()), w1f.size() * 4u};
        std::vector<int8_t> d0q8, d1q8;
        std::vector<uint8_t> d0q4, d1q4;
        std::vector<float> d0s8, d1s8, d0s4, d1s4;
        CHECK(strix::ds41::ds41_q8_64_quantize_matrix(&tv0, d0q8, d0s8));
        CHECK(strix::ds41::ds41_q8_64_quantize_matrix(&tv1, d1q8, d1s8));
        CHECK(strix::ds41::ds41_q4_64_quantize_matrix(&tv0, d0q4, d0s4));
        CHECK(strix::ds41::ds41_q4_64_quantize_matrix(&tv1, d1q4, d1s4));
        for (uint32_t B : {4u, 9u}) {
            std::vector<float> xd(static_cast<size_t>(B) * cols);
            for (float& v : xd) v = rand_sym(rng) * 0.5f;
            std::vector<float> y0r(static_cast<size_t>(B) * rows0), y1r(static_cast<size_t>(B) * rows1);
            std::vector<float> y0q8(static_cast<size_t>(B) * rows0), y1q8(static_cast<size_t>(B) * rows1);
            std::vector<float> y0q4(static_cast<size_t>(B) * rows0), y1q4(static_cast<size_t>(B) * rows1);
            strix::ds41::ds41_f32_matvec_batch(w0f.data(), xd.data(), cols, 0u, y0r.data(), rows0, 0u, rows0, cols, 0u, B);
            strix::ds41::ds41_f32_matvec_batch(w1f.data(), xd.data(), cols, 0u, y1r.data(), rows1, 0u, rows1, cols, 0u, B);
            strix::ds41::ds41_q8_64_dual_matvec_batch(
                d0q8.data(), d0s8.data(), rows0, y0q8.data(), rows0,
                d1q8.data(), d1s8.data(), rows1, y1q8.data(), rows1, xd.data(), cols, cols, B);
            strix::ds41::ds41_q4_64_dual_matvec_batch(
                d0q4.data(), d0s4.data(), rows0, y0q4.data(), rows0,
                d1q4.data(), d1s4.data(), rows1, y1q4.data(), rows1, xd.data(), cols, cols, B);
            CHECK(cos_sim(y0r.data(), y0q8.data(), y0r.size()) >= 0.99995);
            CHECK(cos_sim(y1r.data(), y1q8.data(), y1r.size()) >= 0.99995);
            CHECK(cos_sim(y0r.data(), y0q4.data(), y0r.size()) >= 0.994);
            CHECK(cos_sim(y1r.data(), y1q4.data(), y1r.size()) >= 0.994);
        }
        std::printf("[test_ds41_runtime] Phase 11 4-row Q8_64/Q4_64 parity (q8_cos=%.6f q4_cos=%.6f) OK\n",
                    min_q8_cos, min_q4_cos);
    }

    // 2. ds41_dot8_f32 & ds41_axpy8_mask_f32 AVX-512 dispatch parity (aligned + odd lengths)
    {
        for (uint32_t n : {512u, 579u}) {
            const uint32_t stride = n + 7u;
            std::vector<float> q8(8u * stride), k(n), o8(8u * stride), o8_ref(8u * stride), v(n);
            for (float& x : q8) x = rand_sym(rng);
            for (float& x : k) x = rand_sym(rng);
            for (float& x : o8) x = rand_sym(rng);
            for (float& x : v) x = rand_sym(rng);
            o8_ref = o8;

            float dots[8]{};
            strix::ds41::ds41_dot8_f32(q8.data(), stride, k.data(), n, dots);
            for (uint32_t h = 0u; h < 8u; ++h) {
                double ref = 0.0;
                for (uint32_t d = 0u; d < n; ++d) ref += static_cast<double>(q8[h * stride + d]) * k[d];
                CHECK(std::fabs(dots[h] - static_cast<float>(ref)) < 1e-4f);
            }

            const float alphas[8] = {0.1f, -0.2f, 0.3f, -0.4f, 0.5f, -0.6f, 0.7f, -0.8f};
            for (uint8_t mask : {uint8_t(0xFFu), uint8_t(0x5Au), uint8_t(0x00u)}) {
                strix::ds41::ds41_axpy8_mask_f32(o8.data(), stride, v.data(), alphas, mask, n);
                for (uint32_t h = 0u; h < 8u; ++h) {
                    if (mask & (1u << h)) {
                        for (uint32_t d = 0u; d < n; ++d) o8_ref[h * stride + d] += alphas[h] * v[d];
                    }
                    for (uint32_t d = 0u; d < n; ++d) {
                        CHECK(std::fabs(o8[h * stride + d] - o8_ref[h * stride + d]) < 1e-5f);
                    }
                }
            }
        }
        std::printf("[test_ds41_runtime] Phase 11 dot8/axpy8_mask AVX-512 parity OK\n");
    }

    // 3. Mixed HTQ2 + HTQ1 ds41_htq2_soa_moe_groups_cpu parity for count = 1..5 (AVX2 zero-spill & AVX-512)
    {
        const uint32_t dim = 5120u, inter = 2304u;
        const size_t htq2_stride = strix::htq2_soa_expert_stride_bytes(dim, inter);
        const size_t htq1_stride = strix::htq1_soa_expert_stride_bytes(dim, inter);
        const size_t gq2 = strix::htq2_soa_q2_bytes(inter, dim);
        const size_t gsc2 = strix::htq2_soa_scale_bytes(inter, dim);
        const size_t gmat2 = gq2 + gsc2;
        const size_t dq2 = strix::htq2_soa_q2_bytes(dim, inter);
        const size_t dsc2 = strix::htq2_soa_scale_bytes(dim, inter);

        std::vector<uint8_t> hot_q2(2u * htq2_stride, 0u), cold_q2(2u * htq2_stride, 0u), cold_q1(2u * htq1_stride, 0u);
        for (uint32_t e = 0u; e < 4u; ++e) {
            uint8_t* dst = (e < 2u) ? (hot_q2.data() + e * htq2_stride) : (cold_q2.data() + (e - 2u) * htq2_stride);
            auto fill = [&](size_t off, size_t qb, size_t sb, uint32_t s) {
                for (size_t i = 0; i < qb; ++i) dst[off + i] = static_cast<uint8_t>((i * 37u + (e + s) * 19u) & 0xFFu);
                auto* sp = reinterpret_cast<uint16_t*>(dst + off + qb);
                for (size_t i = 0; i < sb / 2u; ++i) sp[i] = strix::f32_to_fp16(0.02f + 0.002f * static_cast<float>((e + s + i) % 7u));
            };
            fill(0u, gq2, gsc2, 1u);
            fill(gmat2, gq2, gsc2, 3u);
            fill(2u * gmat2, dq2, dsc2, 5u);
            if (e >= 2u) {
                strix::convert_htq2_soa_expert_to_htq1_soa(dst, cold_q1.data() + (e - 2u) * htq1_stride, dim, inter);
            }
        }
        auto write_strixe = [&](const std::filesystem::path& p, const char magic[8], uint32_t ver,
                                const std::vector<uint16_t>& ids, size_t estride, const std::vector<uint8_t>& pl) {
            strix::StrixExpertFileHeader h{};
            std::memcpy(h.magic, magic, 8);
            h.version = ver; h.layer_id = 30u; h.dim = dim; h.inter_dim = inter;
            h.n_total_experts = 4u; h.n_hot_experts = static_cast<uint32_t>(ids.size());
            h.n_cold_experts = 4u - h.n_hot_experts; h.expert_stride_bytes = static_cast<uint32_t>(estride);
            const size_t meta_bytes = 64u + 4u * 4u + 2u * ids.size();
            h.hot_data_offset = (meta_bytes + 4095u) & ~size_t(4095u);
            std::vector<float> gb(4u, 0.0f);
            std::ofstream ofs(p, std::ios::binary);
            ofs.write(reinterpret_cast<const char*>(&h), sizeof(h));
            ofs.write(reinterpret_cast<const char*>(gb.data()), gb.size() * sizeof(float));
            ofs.write(reinterpret_cast<const char*>(ids.data()), ids.size() * sizeof(uint16_t));
            const size_t pad = h.hot_data_offset - meta_bytes;
            if (pad > 0u) { std::vector<uint8_t> zp(pad, 0u); ofs.write(reinterpret_cast<const char*>(zp.data()), pad); }
            ofs.write(reinterpret_cast<const char*>(pl.data()), static_cast<std::streamsize>(pl.size()));
        };
        const auto p11_dir = tmp_dir / "phase11_moe";
        std::filesystem::create_directories(p11_dir);
        const auto hp = p11_dir / "hot.strixe", cp = p11_dir / "cold.strixe";
        write_strixe(hp, "STRIXE2\0", 2u, {0u, 1u}, htq2_stride, hot_q2);
        write_strixe(cp, "STRIXE3\0", 3u, {2u, 3u}, htq1_stride, cold_q1);
        strix::ds41::Ds41ExpertLayer layer;
        std::string err;
        CHECK(layer.open(hp.string(), cp.string(), &err));

        for (uint32_t cnt : {1u, 2u, 3u, 4u, 5u}) {
            std::vector<float> x_in(static_cast<size_t>(cnt) * dim), x_rot(static_cast<size_t>(cnt) * dim);
            for (float& v : x_in) v = rand_sym(rng) * 0.3f;
            for (uint32_t t = 0u; t < cnt; ++t) strix::wht64_vector(x_in.data() + t * dim, x_rot.data() + t * dim, dim);

            std::vector<uint32_t> eids(static_cast<size_t>(cnt) * 6u);
            std::vector<float> ewts(static_cast<size_t>(cnt) * 6u, 1.0f / 6.0f);
            for (uint32_t t = 0u; t < cnt; ++t) {
                for (uint32_t k = 0u; k < 6u; ++k) eids[t * 6u + k] = (k % 2u) ? 2u : 0u;
            }
            strix::StrixExpertGroup groups[64]{};
            const uint32_t ng = strix::build_expert_groups(eids.data(), ewts.data(), cnt, 6u, 1.5f, groups, 8u);
            std::vector<float> y_grp(static_cast<size_t>(cnt) * dim, 0.0f);
            std::vector<float> y_ref(static_cast<size_t>(cnt) * dim, 0.0f);
            strix::ds41::ds41_htq2_soa_moe_groups_cpu(layer, x_rot.data(), groups, ng, cnt, 6u, 10.0f, y_grp.data(), true);
            strix::ds41::ds41_htq2_soa_moe_cpu(layer, x_in.data(), eids.data(), ewts.data(), cnt, 6u, 10.0f, 1.5f, y_ref.data());
            CHECK(cos_sim(y_ref.data(), y_grp.data(), y_ref.size()) >= 0.9999);
        }
        std::printf("[test_ds41_runtime] Phase 11 mixed HTQ2+HTQ1 MoE groups (cnt=1..5) OK\n");
    }

    // 4. kPipeOpAnchorReady codec + 2-phase {1,4,4} overlap & early abort 3-stage loopback
    {
        strix::link::Psk psk{};
        for (size_t i = 0; i < psk.bytes.size(); ++i) psk.bytes[i] = static_cast<uint8_t>(0xA5u ^ i);
        psk.valid = true;

        // 4a. Codec round-trip + CRC check
        const uint32_t src_em[9] = {11u, 22u, 33u, 44u, 55u, 0u, 0u, 0u, 0u};
        std::vector<uint8_t> aframe;
        strix::ds41::Ds41PipeCodec::encode_anchor_ready(0x1234u, 200u, 5u, src_em, aframe);
        CHECK(aframe.size() == 58u && aframe[0] == strix::kPipeOpAnchorReady);
        uint32_t d_seq = 0u, d_pos = 0u, d_nem = 0u, d_em[9]{};
        CHECK(strix::ds41::Ds41PipeCodec::decode_anchor_ready(aframe.data(), aframe.size(), d_seq, d_pos, d_nem, d_em));
        CHECK(d_seq == 0x1234u && d_pos == 200u && d_nem == 5u && d_em[4] == 55u);
        aframe.back() ^= 0x01u;
        CHECK(!strix::ds41::Ds41PipeCodec::decode_anchor_ready(aframe.data(), aframe.size(), d_seq, d_pos, d_nem, d_em));

        // 4b. 3-stage {1,4,4} 2-phase overlap + Chunk-0 B=1 early abort + backwards-compat step()
        const uint32_t seq_id = 0x11B00001u;
        bool split_active = false, split_aborted = false;
        uint32_t next_pos = 0u;
        std::atomic<uint32_t> s3_full_calls{0u}, s3_skip_calls{0u}, s2_calls{0u};
        std::vector<uint8_t> abort_reply;

        auto pack88 = [](uint32_t n_em, uint32_t nd_len, uint32_t tag_base) {
            std::vector<uint8_t> out(88u, 0u);
            uint32_t em[9]{}, nd[9]{};
            for (uint32_t i = 0u; i < n_em && i < 9u; ++i) em[i] = tag_base + i;
            for (uint32_t i = 0u; i < nd_len && i < 9u; ++i) nd[i] = tag_base + 100u + i;
            std::memcpy(out.data() + 0u, &n_em, 4u);
            std::memcpy(out.data() + 4u, &nd_len, 4u);
            std::memcpy(out.data() + 8u, em, 36u);
            std::memcpy(out.data() + 44u, nd, 36u);
            return out;
        };

        strix::ds41::Ds41PipelineStageServer stage3, stage2;
        std::string err;
        CHECK(stage3.start(
            0, psk,
            [&](strix::ds41::Ds41PipePacket& pkt, std::vector<uint8_t>& verify_out) -> bool {
                CHECK(pkt.hdr.seq_id == seq_id && pkt.is_verify_spec);
                const bool is_split_a = (pkt.hdr.opcode == strix::kPipeOpFwdSplitA);
                if (split_active && pkt.hdr.start_pos == next_pos && split_aborted) {
                    ++s3_skip_calls;
                    next_pos += pkt.hdr.batch_tokens;
                    if (!is_split_a) {
                        split_active = false;
                        verify_out = abort_reply;
                    }
                    return true;
                }
                ++s3_full_calls;
                if (is_split_a) {
                    split_active = true;
                    next_pos = pkt.hdr.start_pos + pkt.hdr.batch_tokens;
                    if (pkt.hdr.start_pos == 500u && pkt.hdr.batch_tokens == 1u) {
                        // Chunk-0 B=1 early abort: sends early_abort immediately (no unsolicited anchor_ready mid-split)
                        split_aborted = true;
                        abort_reply = pack88(1u, 4u, 555u);
                        stage3.send_early_abort(pkt.hdr.seq_id, 500u, 501u);
                    } else {
                        split_aborted = false;
                    }
                    return true;
                }
                CHECK(pkt.hdr.opcode == strix::kPipeOpFwdHop2);
                split_active = false;
                if (pkt.hdr.start_pos == 405u) {
                    uint32_t em[9]{};
                    for (uint32_t i = 0u; i < 9u; ++i) em[i] = 900u + i;
                    stage3.send_anchor_ready(pkt.hdr.seq_id, 400u, 9u, em);
                    std::this_thread::sleep_for(std::chrono::milliseconds(30)); // Simulated DSpark sleep
                    verify_out = pack88(9u, 5u, 900u);
                } else {
                    uint32_t em[9]{};
                    for (uint32_t i = 0u; i < 9u; ++i) em[i] = 950u + i;
                    stage3.send_anchor_ready(pkt.hdr.seq_id, 600u, 9u, em);
                    verify_out = pack88(9u, 5u, 950u);
                }
                return true;
            },
            "", 0, true, &err));
        CHECK(stage2.start(
            0, psk,
            [&](strix::ds41::Ds41PipePacket&, std::vector<uint8_t>&) -> bool {
                ++s2_calls;
                return true;
            },
            "127.0.0.1", stage3.listen_port(), true, &err));

        strix::ds41::Ds41PipelineLeadClient lead;
        CHECK(lead.connect("127.0.0.1", stage2.listen_port(), psk, true, &err));
        auto mk = [&](uint8_t op, uint16_t b, uint32_t pos) {
            strix::ds41::Ds41PipePacket p;
            p.hdr.opcode = op; p.hdr.batch_tokens = b; p.hdr.seq_id = seq_id; p.hdr.start_pos = pos;
            p.residual.assign(static_cast<size_t>(b) * strix::ds41::Ds41PipeCodec::kResidualFloatsPerTok, 0.25f);
            p.pre_mix.assign(static_cast<size_t>(b) * 4u, 0.25f);
            p.token_ids.assign(b, 42u);
            p.is_verify_spec = true;
            return p;
        };
        auto read_n = [](const std::vector<uint8_t>& r) {
            uint32_t n = 0u;
            std::memcpy(&n, r.data(), 4u);
            return n;
        };

        // Scenario 1: {1,4,4} full accept with 2-phase anchor_ready returning BEFORE 30ms simulated DSpark
        {
            CHECK(lead.send_split_a(mk(strix::kPipeOpFwdSplitA, 1u, 400u), &err));
            CHECK(lead.send_split_a(mk(strix::kPipeOpFwdSplitA, 4u, 401u), &err));
            strix::ds41::Ds41AnchorReadyInfo ainfo;
            std::vector<uint8_t> ret;
            const auto t0 = std::chrono::steady_clock::now();
            CHECK(lead.send_tail_and_wait_anchor(mk(strix::kPipeOpFwdHop1, 4u, 405u), ainfo, ret, &err));
            const double anchor_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            CHECK(ainfo.got_anchor && ainfo.seq_id == seq_id && ainfo.step_start_pos == 400u);
            CHECK(ainfo.n_emitted == 9u && ainfo.emitted[8] == 908u);
            CHECK(anchor_ms < 25.0);
            CHECK(lead.wait_verify_tail(ret, &err));
            CHECK(read_n(ret) == 9u && s3_full_calls.load() == 3u && s3_skip_calls.load() == 0u && s2_calls.load() == 3u);
        }

        // Scenario 2: {1,4,4} Chunk-0 B=1 early abort + relay skip
        {
            s3_full_calls.store(0u); s3_skip_calls.store(0u); s2_calls.store(0u);
            CHECK(lead.send_split_a(mk(strix::kPipeOpFwdSplitA, 1u, 500u), &err));
            CHECK(lead.send_split_a(mk(strix::kPipeOpFwdSplitA, 4u, 501u), &err));
            std::this_thread::sleep_for(std::chrono::milliseconds(25));
            strix::ds41::Ds41AnchorReadyInfo ainfo;
            std::vector<uint8_t> ret;
            CHECK(lead.send_tail_and_wait_anchor(mk(strix::kPipeOpFwdHop1, 4u, 505u), ainfo, ret, &err));
            CHECK(!ainfo.got_anchor);
            CHECK(read_n(ret) == 1u && s3_full_calls.load() == 1u && s3_skip_calls.load() == 2u && s2_calls.load() < 3u);
        }

        // Scenario 3: backwards-compatible lead.step() cleanly skips kPipeOpAnchorReady
        {
            std::vector<uint8_t> ret;
            CHECK(lead.send_split_a(mk(strix::kPipeOpFwdSplitA, 1u, 600u), &err));
            CHECK(lead.send_split_a(mk(strix::kPipeOpFwdSplitA, 4u, 601u), &err));
            CHECK(lead.step(mk(strix::kPipeOpFwdHop1, 4u, 605u), ret, nullptr, &err));
            CHECK(read_n(ret) == 9u);
        }

        lead.close();
        stage2.stop();
        stage3.stop();
        std::printf("[test_ds41_runtime] Phase 11 kPipeOpAnchorReady {1,4,4} overlap + abort OK\n");
    }
}

} // namespace

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    const auto tmp_dir = std::filesystem::temp_directory_path() / "strix_ds41_runtime_tests";
    std::filesystem::create_directories(tmp_dir);

    test_safetensors_and_fp8_matvec(tmp_dir);
    test_mhc_and_router();
    test_hc_mixes_and_rope();
    test_simd_matvecs_engram_and_sparse();
    test_tokenizer_and_lmhead();
    test_nvme_engram_hash_and_table(tmp_dir);
    test_engram_tier1_optimizations(tmp_dir);
    test_expert_layer_hot_cold_and_bench(tmp_dir);
    test_kv_pool_and_3stage_pipeline();
    test_fp8_simd_lut_and_odd_rollback(tmp_dir);
    test_dspark_speculative_parity(tmp_dir);
    test_vnni_q8_lmhead_and_b9_dspark(tmp_dir);
    test_cuda_moe_split_and_dense_parity(tmp_dir);
    test_phase3_bias_free_and_q8_cuda_ops(tmp_dir);
    test_phase3b_q4_dense_and_cuda(tmp_dir);
    test_4stage_skv2_shared_kv_parity_and_rollback(tmp_dir);
    test_htq1_strixe3_mixed_moe(tmp_dir);
    test_split_5_plus_4_pipeline_codec_and_relay();
    test_tiled_mla_attention_and_ops(tmp_dir);
    test_cuda_htq1_mixed_moe_parity(tmp_dir);
    test_phase7_simd_and_cuda_pinning(tmp_dir);
    test_phase9_simd_greedy_and_split3(tmp_dir);
    test_phase11_anchor_overlap_and_4r_simd(tmp_dir);

    // Regression: overflow/wraparound guards in Ds41SafetensorsFile::open and Ds41ExpertLayer::open
    {
        const auto bad_st = tmp_dir / "bad_wrap.safetensors";
        {
            std::ofstream ofs(bad_st, std::ios::binary | std::ios::trunc);
            const uint64_t bad_len = UINT64_MAX - 3ull;
            ofs.write(reinterpret_cast<const char*>(&bad_len), sizeof(bad_len));
            const char pad[8] = {'{', '}', ' ', ' ', ' ', ' ', ' ', ' '};
            ofs.write(pad, sizeof(pad));
        }
        strix::ds41::Ds41SafetensorsFile sf;
        std::string serr;
        CHECK(!sf.open(bad_st.string(), &serr));

        const auto bad_e2 = tmp_dir / "bad_wrap.strixe2";
        {
            std::ofstream ofs(bad_e2, std::ios::binary | std::ios::trunc);
            strix::StrixExpertFileHeader eh{};
            std::memcpy(eh.magic, "STRIXE2\0", 8);
            eh.version = 2u;
            eh.dim = 5120u;
            eh.inter_dim = 2304u;
            eh.n_total_experts = 0x40000000u;
            eh.n_hot_experts = 0u;
            eh.expert_stride_bytes = static_cast<uint32_t>(strix::htq2_soa_expert_stride_bytes(5120u, 2304u));
            eh.hot_data_offset = 4096ull;
            ofs.write(reinterpret_cast<const char*>(&eh), sizeof(eh));
            std::vector<uint8_t> zeros(4096u - sizeof(eh), 0u);
            ofs.write(reinterpret_cast<const char*>(zeros.data()), zeros.size());
        }
        strix::ds41::Ds41ExpertLayer el;
        CHECK(!el.open(bad_e2.string(), "", &serr));
        std::printf("[test_ds41_runtime] Safetensors & STRIXE2 wraparound regressions OK\n");
    }

    std::error_code ec;
    std::filesystem::remove_all(tmp_dir, ec);

    std::printf("[test_ds41_runtime] Passed: %d, Failed: %d\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
