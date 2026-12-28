#include "strix/eora_sidecar.h"
#include "strix/htq2_format.h"
#include "strix/nemochonk_moe.h"

#if STRIX_HAS_VULKAN
#include "strix/vk_runtime.h"
#endif

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <random>
#include <string>
#include <vector>

#ifndef STRIX_DEFAULT_SHADER_DIR
#define STRIX_DEFAULT_SHADER_DIR "shaders"
#endif

namespace {

using namespace strix::eora;

uint64_t align64(uint64_t v) {
    return (v + 63ull) & ~63ull;
}

struct EntryBuildSpec {
    uint32_t layer_id = 8u;
    ProjKind proj_kind = ProjKind::MoeUp;
    LayoutMode layout = LayoutMode::SharedADenseB;
    uint32_t rank = 16u;
    uint32_t n_stored = 512u;
    bool shared_a = true;
    std::vector<int32_t> expert_map; // size n_experts if SparseExperts
    std::vector<float> a_f32;        // [rank * in_dim] if shared_a
    std::vector<uint16_t> a_f16;     // [n_stored * rank * in_dim] if !shared_a
    std::vector<uint16_t> b_f16;     // [n_stored * out_dim * rank]
};

std::vector<uint8_t> build_eora_blob(uint32_t d_latent,
                                     uint32_t h_expert,
                                     uint32_t n_experts,
                                     const std::vector<EntryBuildSpec>& specs) {
    const uint64_t data_off = align64(sizeof(StrixEoraHeader) + specs.size() * sizeof(StrixEoraEntry));
    std::vector<StrixEoraEntry> entries(specs.size());
    uint64_t cur = data_off;

    for (size_t i = 0; i < specs.size(); ++i) {
        const auto& s = specs[i];
        StrixEoraEntry e{};
        e.layer_id = s.layer_id;
        e.proj_kind = static_cast<uint32_t>(s.proj_kind);
        e.layout_mode = static_cast<uint32_t>(s.layout);
        e.rank = s.rank;
        e.in_dim = (s.proj_kind == ProjKind::MoeUp) ? d_latent : h_expert;
        e.out_dim = (s.proj_kind == ProjKind::MoeUp) ? h_expert : d_latent;
        e.n_stored_experts = s.n_stored;
        e.entry_flags = s.shared_a ? kEntryFlagSharedAF32 : 0u;

        uint64_t map_b = 0ull, a_b = 0ull, b_b = 0ull;
        compute_entry_byte_sizes(e, n_experts, &map_b, &a_b, &b_b);
        if (s.layout == LayoutMode::SparseExperts) {
            e.map_offset = cur;
            cur = align64(cur + map_b);
        }
        e.a_offset = cur;
        cur = align64(cur + a_b);
        e.b_offset = cur;
        cur = align64(cur + b_b);
        entries[i] = e;
    }

    StrixEoraHeader hdr{};
    std::memcpy(hdr.magic, kEoraMagic, sizeof(kEoraMagic));
    hdr.version = kEoraVersion;
    hdr.n_entries = static_cast<uint32_t>(specs.size());
    hdr.d_latent = d_latent;
    hdr.h_expert = h_expert;
    hdr.n_experts = n_experts;
    hdr.flags = 0u;
    hdr.data_offset = data_off;
    hdr.total_file_bytes = cur;

    std::vector<uint8_t> out(static_cast<size_t>(cur), 0u);
    std::memcpy(out.data(), &hdr, sizeof(hdr));
    std::memcpy(out.data() + sizeof(hdr), entries.data(), entries.size() * sizeof(StrixEoraEntry));

    for (size_t i = 0; i < specs.size(); ++i) {
        const auto& s = specs[i];
        const auto& e = entries[i];
        if (s.layout == LayoutMode::SparseExperts) {
            std::memcpy(out.data() + e.map_offset, s.expert_map.data(), s.expert_map.size() * sizeof(int32_t));
        }
        if (s.shared_a) {
            std::memcpy(out.data() + e.a_offset, s.a_f32.data(), s.a_f32.size() * sizeof(float));
        } else {
            std::memcpy(out.data() + e.a_offset, s.a_f16.data(), s.a_f16.size() * sizeof(uint16_t));
        }
        std::memcpy(out.data() + e.b_offset, s.b_f16.data(), s.b_f16.size() * sizeof(uint16_t));
    }
    return out;
}

bool test_validation_and_negative_cases() {
    constexpr uint32_t D = 64u, H = 128u, E = 4u, R = 8u;
    std::mt19937 rng(42u);
    std::normal_distribution<float> nd(0.0f, 0.2f);

    EntryBuildSpec up{};
    up.layer_id = 8u;
    up.proj_kind = ProjKind::MoeUp;
    up.layout = LayoutMode::SharedADenseB;
    up.rank = R;
    up.n_stored = E;
    up.shared_a = true;
    up.a_f32.resize(static_cast<size_t>(R) * D);
    for (float& v : up.a_f32) v = nd(rng);
    up.b_f16.resize(static_cast<size_t>(E) * H * R);
    for (uint16_t& h : up.b_f16) h = f32_to_fp16(nd(rng));

    EntryBuildSpec dn{};
    dn.layer_id = 8u;
    dn.proj_kind = ProjKind::MoeDown;
    dn.layout = LayoutMode::SparseExperts;
    dn.rank = 4u;
    dn.n_stored = 2u;
    dn.shared_a = false;
    dn.expert_map = {-1, 0, -1, 1};
    dn.a_f16.resize(static_cast<size_t>(2u) * 4u * H);
    for (uint16_t& h : dn.a_f16) h = f32_to_fp16(nd(rng));
    dn.b_f16.resize(static_cast<size_t>(2u) * D * 4u);
    for (uint16_t& h : dn.b_f16) h = f32_to_fp16(nd(rng));

    std::vector<uint8_t> good = build_eora_blob(D, H, E, {up, dn});
    std::string err;
    EoraSidecarFile file;
    if (!file.load_from_buffer(good, &err)) {
        std::fprintf(stderr, "FAIL valid load: %s\n", err.c_str());
        return false;
    }
    if (!file.find_entry(8u, ProjKind::MoeUp) || !file.find_entry(8u, ProjKind::MoeDown)) {
        std::fprintf(stderr, "FAIL find_entry\n");
        return false;
    }

    // Verify unmapped expert produces exact zero residual
    std::vector<float> x_dn(H, 1.0f);
    std::vector<double> y_dn(D, 3.5);
    if (!apply_entry_reference_f64(file, *file.find_entry(8u, ProjKind::MoeDown), 0u, x_dn.data(), y_dn.data(), &err)) {
        std::fprintf(stderr, "FAIL apply unmapped: %s\n", err.c_str());
        return false;
    }
    for (double v : y_dn) {
        if (v != 3.5) {
            std::fprintf(stderr, "FAIL unmapped expert modified output\n");
            return false;
        }
    }

    auto expect_reject = [&](const char* name, std::vector<uint8_t> bad) -> bool {
        std::string e;
        if (validate_eora_buffer(bad.data(), bad.size(), nullptr, nullptr, &e)) {
            std::fprintf(stderr, "FAIL negative case '%s' was erroneously accepted!\n", name);
            return false;
        }
        return true;
    };

    // 1. Bad magic
    { auto b = good; b[0] = 'X'; if (!expect_reject("bad_magic", std::move(b))) return false; }
    // 2. Wrong version
    { auto b = good; uint32_t v = 99u; std::memcpy(b.data() + 8, &v, 4); if (!expect_reject("bad_ver", std::move(b))) return false; }
    // 3. Truncated file
    { auto b = good; b.pop_back(); if (!expect_reject("truncated", std::move(b))) return false; }
    // 4. Non-zero header flags
    { auto b = good; uint32_t f = 1u; std::memcpy(b.data() + 28, &f, 4); if (!expect_reject("bad_flags", std::move(b))) return false; }
    // 5. Rank not multiple of 4
    { auto b = good; uint32_t r = 7u; std::memcpy(b.data() + 64 + 12, &r, 4); if (!expect_reject("bad_rank", std::move(b))) return false; }
    // 6. Duplicate (layer_id, proj_kind)
    { auto b = build_eora_blob(D, H, E, {up, up}); if (!expect_reject("duplicate_entry", std::move(b))) return false; }
    // 7. NaN in F32 A
    {
        auto b = good;
        const auto* e0 = file.find_entry(8u, ProjKind::MoeUp);
        float nanv = std::numeric_limits<float>::quiet_NaN();
        std::memcpy(b.data() + e0->a_offset + 16, &nanv, sizeof(float));
        if (!expect_reject("nan_in_a_f32", std::move(b))) return false;
    }
    // 8. Inf in FP16 B
    {
        auto b = good;
        const auto* e0 = file.find_entry(8u, ProjKind::MoeUp);
        uint16_t inf16 = 0x7C00u;
        std::memcpy(b.data() + e0->b_offset + 8, &inf16, sizeof(uint16_t));
        if (!expect_reject("inf_in_b_f16", std::move(b))) return false;
    }
    // 9. Out-of-range expert_map slot
    {
        auto b = good;
        const auto* e1 = file.find_entry(8u, ProjKind::MoeDown);
        int32_t bad_slot = 5;
        std::memcpy(b.data() + e1->map_offset, &bad_slot, sizeof(int32_t));
        if (!expect_reject("oob_expert_map", std::move(b))) return false;
    }

    // Round-trip file I/O
    const auto tmp = std::filesystem::temp_directory_path() / "strix_test_eora_v1.eora";
    {
        std::ofstream ofs(tmp, std::ios::binary | std::ios::trunc);
        ofs.write(reinterpret_cast<const char*>(good.data()), static_cast<std::streamsize>(good.size()));
    }
    EoraSidecarFile from_disk;
    if (!from_disk.load_from_file(tmp.string(), &err)) {
        std::fprintf(stderr, "FAIL load_from_file: %s\n", err.c_str());
        return false;
    }
    std::error_code ec;
    std::filesystem::remove(tmp, ec);

    std::printf("[PASS] test_validation_and_negative_cases (9 adversarial rejects + disk round-trip)\n");
    return true;
}

#if STRIX_HAS_VULKAN
#pragma pack(push, 1)
struct PcMoe {
    uint64_t a, b, c, d, e, f, g, h;
    uint32_t mode, batch, flags;
    float    routed_scale, relu_clamp;
    uint32_t pad;
};
struct PcEora {
    uint64_t a_addr, x_addr, y_addr, ids_addr, map_addr;
    uint32_t mode, rank, in_dim, out_dim, n_items, top_k, flags, n_experts;
};
#pragma pack(pop)

static float ref_act(float u, float clamp_val = 16.0f) {
    if (u <= 0.0f) return 0.0f;
    float c = clamp_val * std::tanh(u / clamp_val);
    return c * c;
}

static void wht64_inplace_f64(double* v) {
    for (int stride = 1; stride < 64; stride <<= 1) {
        for (int i = 0; i < 64; i += stride * 2) {
            for (int j = 0; j < stride; ++j) {
                double a = v[i + j];
                double b = v[i + j + stride];
                v[i + j] = a + b;
                v[i + j + stride] = a - b;
            }
        }
    }
    for (int i = 0; i < 64; ++i) v[i] *= 0.125;
}

static void compare_vec(const char* label, const float* got, const double* ref, size_t n,
                        double* out_cos, double* out_max_abs) {
    double dot = 0.0, ng = 0.0, nr = 0.0, max_abs = 0.0;
    for (size_t i = 0; i < n; ++i) {
        double g = static_cast<double>(got[i]);
        double r = ref[i];
        dot += g * r;
        ng  += g * g;
        nr  += r * r;
        max_abs = std::max(max_abs, std::abs(g - r));
    }
    *out_cos = (ng > 0.0 && nr > 0.0) ? (dot / std::sqrt(ng * nr)) : 1.0;
    *out_max_abs = max_abs;
    std::printf("  [%s] cos=%.8f max_abs=%.6e\n", label, *out_cos, *out_max_abs);
}

bool test_vulkan_eora_parity() {
    strix::VkRuntime rt;
    std::string err;
    if (!rt.init(0, &err)) {
        std::printf("[SKIP] test_vulkan_eora_parity (no Vulkan device available: %s)\n", err.c_str());
        return true;
    }

    const std::string sdir = STRIX_DEFAULT_SHADER_DIR;
    const uint32_t sg = rt.caps().has_subgroup_size_ctrl ? 32u : 0u;

    auto p_m1      = rt.create_pipeline_from_file(sdir + "/nemochonk_moe.spv", sizeof(PcMoe), sg, {{0, 1u}, {1, 0u}}, &err);
    auto p_m2_b1_0 = rt.create_pipeline_from_file(sdir + "/nemochonk_moe.spv", sizeof(PcMoe), sg, {{0, 2u}, {1, 1u}, {2, 0u}}, &err);
    auto p_m2_b1_1 = rt.create_pipeline_from_file(sdir + "/nemochonk_moe.spv", sizeof(PcMoe), sg, {{0, 2u}, {1, 1u}, {2, 1u}}, &err);
    auto p_m2_v2_1 = rt.create_pipeline_from_file(sdir + "/nemochonk_moe.spv", sizeof(PcMoe), sg, {{0, 2u}, {1, 2u}, {2, 1u}}, &err);
    auto p_m2_g8_1 = rt.create_pipeline_from_file(sdir + "/nemochonk_moe.spv", sizeof(PcMoe), sg, {{0, 2u}, {1, 8u}, {2, 1u}}, &err);
    auto p_eora_sh = rt.create_pipeline_from_file(sdir + "/nemochonk_eora.spv", sizeof(PcEora), sg, {{0, 0u}}, &err);
    auto p_eora_sp = rt.create_pipeline_from_file(sdir + "/nemochonk_eora.spv", sizeof(PcEora), sg, {{0, 1u}}, &err);
    auto p_eora_dn = rt.create_pipeline_from_file(sdir + "/nemochonk_eora.spv", sizeof(PcEora), sg, {{0, 2u}}, &err);

    if (!p_m1.valid() || !p_m2_b1_0.valid() || !p_m2_b1_1.valid() || !p_m2_v2_1.valid() ||
        !p_m2_g8_1.valid() || !p_eora_sh.valid() || !p_eora_sp.valid() || !p_eora_dn.valid()) {
        std::fprintf(stderr, "FAIL pipeline init: %s\n", err.c_str());
        rt.destroy();
        return false;
    }

    constexpr uint32_t D = 768u, H = 4096u, E = 512u, K = 10u;
    constexpr uint32_t kStride2 = strix::nemochonk::kMistral5ExpertStride2Bytes; // 1,769,472 B
    constexpr uint32_t kUpQ2Bytes = H * (D / 4u);

    // Allocate compact 8-expert HTQ2 buffer (indices 0..7)
    constexpr uint32_t kActiveE = 8u;
    std::mt19937 rng(202612u);
    std::normal_distribution<float> wnd(0.0f, 0.04f);
    std::normal_distribution<float> xnd(0.0f, 0.7f);

    std::vector<uint8_t> exp_bytes(static_cast<size_t>(kActiveE) * kStride2, 0u);
    std::vector<std::vector<float>> w_up_deq(kActiveE, std::vector<float>(static_cast<size_t>(H) * D, 0.0f));
    static constexpr float kHtq2Lut[4] = {-1.5104176f, -0.4527800f, 0.4527800f, 1.5104176f};

    for (uint32_t e = 0; e < kActiveE; ++e) {
        uint8_t* ep = exp_bytes.data() + static_cast<size_t>(e) * kStride2;
        uint8_t* uq = ep;
        auto* usc = reinterpret_cast<uint16_t*>(ep + kUpQ2Bytes);
        std::vector<float> row(D);
        for (uint32_t r = 0; r < H; ++r) {
            for (uint32_t c = 0; c < D; ++c) row[c] = wnd(rng);
            strix::encode_htq2_soa_row(row.data(), D, uq + static_cast<size_t>(r) * (D / 4u), usc + static_cast<size_t>(r) * (D / 64u));
            // Exact dequant of what shader computes
            for (uint32_t b = 0; b < D / 64u; ++b) {
                const float sc = fp16_to_f32(usc[r * (D / 64u) + b]);
                const uint8_t* bp = uq + static_cast<size_t>(r) * (D / 4u) + b * 16u;
                for (uint32_t i = 0; i < 64u; ++i) {
                    const uint8_t code = (bp[i >> 2u] >> ((i & 3u) * 2u)) & 3u;
                    w_up_deq[e][static_cast<size_t>(r) * D + b * 64u + i] = sc * kHtq2Lut[code];
                }
            }
        }
    }

    auto buf_exp = rt.alloc_buffer(exp_bytes.size(), false, false);
    rt.upload_to_buffer(buf_exp, exp_bytes.data(), exp_bytes.size(), 0);

    // Build Shared-A (rank 16) + Sparse-A (rank 32, maps expert 0->0, 2->1, 5->2, others -1) + Down (rank 16)
    constexpr uint32_t R16 = 16u, R32 = 32u;
    std::vector<float> a_up_sh(static_cast<size_t>(R16) * D);
    for (float& v : a_up_sh) v = xnd(rng) * 0.1f;
    std::vector<uint16_t> b_up_sh(static_cast<size_t>(kActiveE) * H * R16);
    for (uint16_t& h : b_up_sh) h = f32_to_fp16(xnd(rng) * 0.08f);
    std::vector<uint16_t> b_up_zero(static_cast<size_t>(kActiveE) * H * R16, 0u);

    std::vector<int32_t> sp_map(E, -1);
    sp_map[0] = 0; sp_map[2] = 1; sp_map[5] = 2;
    std::vector<uint16_t> a_up_sp(static_cast<size_t>(3u) * R32 * D);
    for (uint16_t& h : a_up_sp) h = f32_to_fp16(xnd(rng) * 0.08f);
    std::vector<uint16_t> b_up_sp(static_cast<size_t>(3u) * H * R32);
    for (uint16_t& h : b_up_sp) h = f32_to_fp16(xnd(rng) * 0.08f);

    std::vector<float> a_dn_sh(static_cast<size_t>(R16) * H);
    for (float& v : a_dn_sh) v = xnd(rng) * 0.05f;
    std::vector<uint16_t> b_dn_sh(static_cast<size_t>(kActiveE) * D * R16);
    for (uint16_t& h : b_dn_sh) h = f32_to_fp16(xnd(rng) * 0.08f);

    auto buf_a_up_sh = rt.alloc_buffer(a_up_sh.size() * 4, false, false);
    auto buf_b_up_sh = rt.alloc_buffer(b_up_sh.size() * 2, false, false);
    auto buf_b_zero  = rt.alloc_buffer(b_up_zero.size() * 2, false, false);
    auto buf_sp_map  = rt.alloc_buffer(sp_map.size() * 4, false, false);
    auto buf_a_up_sp = rt.alloc_buffer(a_up_sp.size() * 2, false, false);
    auto buf_b_up_sp = rt.alloc_buffer(b_up_sp.size() * 2, false, false);
    auto buf_a_dn_sh = rt.alloc_buffer(a_dn_sh.size() * 4, false, false);
    auto buf_b_dn_sh = rt.alloc_buffer(b_dn_sh.size() * 2, false, false);
    rt.upload_to_buffer(buf_a_up_sh, a_up_sh.data(), a_up_sh.size() * 4, 0);
    rt.upload_to_buffer(buf_b_up_sh, b_up_sh.data(), b_up_sh.size() * 2, 0);
    rt.upload_to_buffer(buf_b_zero,  b_up_zero.data(), b_up_zero.size() * 2, 0);
    rt.upload_to_buffer(buf_sp_map,  sp_map.data(), sp_map.size() * 4, 0);
    rt.upload_to_buffer(buf_a_up_sp, a_up_sp.data(), a_up_sp.size() * 2, 0);
    rt.upload_to_buffer(buf_b_up_sp, b_up_sp.data(), b_up_sp.size() * 2, 0);
    rt.upload_to_buffer(buf_a_dn_sh, a_dn_sh.data(), a_dn_sh.size() * 4, 0);
    rt.upload_to_buffer(buf_b_dn_sh, b_dn_sh.data(), b_dn_sh.size() * 2, 0);

    constexpr uint32_t MAX_B = 6u;
    auto buf_x    = rt.alloc_buffer(MAX_B * D * 4, true, false);
    auto buf_ids  = rt.alloc_buffer(MAX_B * K * 4, true, false);
    auto buf_grp  = rt.alloc_buffer(4096ull * 20ull * 4, false, false);
    auto buf_meta = rt.alloc_buffer(16, false, false);
    auto buf_ind  = rt.alloc_buffer(32, false, false);
    auto buf_z    = rt.alloc_buffer(MAX_B * K * 128ull * 4, false, false);
    auto buf_out0 = rt.alloc_buffer(MAX_B * K * H * 4, true, false);
    auto buf_out1 = rt.alloc_buffer(MAX_B * K * H * 4, true, false);
    auto buf_par  = rt.alloc_buffer(MAX_B * K * D * 4, true, false);

    auto* x_host   = static_cast<float*>(buf_x.host_ptr);
    auto* ids_host = static_cast<uint32_t*>(buf_ids.host_ptr);
    for (uint32_t i = 0; i < MAX_B * D; ++i) x_host[i] = xnd(rng);
    // Construct routing with cnt=1, cnt=2, and cnt>=3 collisions across tokens!
    for (uint32_t b = 0; b < MAX_B; ++b) {
        for (uint32_t k = 0; k < K; ++k) {
            if (k == 0) ids_host[b * K + k] = 0u;              // all 6 tokens hit expert 0 (cnt=6)
            else if (k == 1) ids_host[b * K + k] = (b < 2) ? 2u : 5u; // cnt=2 and cnt=4
            else ids_host[b * K + k] = (b + k) % kActiveE;
        }
    }

    auto cb = rt.alloc_command_buffer();
    bool ok = true;

    // Test 1: SPEC_EORA=0 vs SPEC_EORA=1 with zero B must be bit-exact!
    rt.begin_cmd(cb, true);
    {
        PcEora pe{buf_a_up_sh.bda, buf_x.bda, buf_z.bda, buf_ids.bda, 0ul, 0u, R16, D, H, 1u, K, 0u, E};
        rt.cmd_dispatch(cb, p_eora_sh, &pe, sizeof(pe), R16, 1u, 1u);
        rt.cmd_barrier_compute(cb);
        PcMoe pm0{buf_exp.bda, buf_x.bda, buf_ids.bda, buf_out0.bda, 0ul, 0ul, 0ul, 0ul, 2u, 1u, 1u | 4u, 3.16f, 16.0f, 0u};
        rt.cmd_dispatch(cb, p_m2_b1_0, &pm0, sizeof(pm0), 64u, K, 1u);
        PcMoe pm1{buf_exp.bda, buf_x.bda, buf_ids.bda, buf_out1.bda, buf_b_zero.bda, buf_z.bda, 0ul, 0ul, 2u, 1u, 1u | 4u, 3.16f, 16.0f, R16};
        rt.cmd_dispatch(cb, p_m2_b1_1, &pm1, sizeof(pm1), 64u, K, 1u);
        rt.cmd_barrier_host_read(cb);
    }
    rt.end_cmd(cb);
    rt.submit_and_wait(cb);
    {
        const auto* o0 = static_cast<const float*>(buf_out0.host_ptr);
        const auto* o1 = static_cast<const float*>(buf_out1.host_ptr);
        double max_diff = 0.0;
        for (size_t i = 0; i < K * H; ++i) max_diff = std::max(max_diff, std::abs(double(o0[i]) - double(o1[i])));
        std::printf("  [SPEC_EORA=0 vs SPEC_EORA=1 zero-B] max_diff=%.6e\n", max_diff);
        if (max_diff != 0.0) ok = false;
    }

    // Helper to compute exact FP64 reference for Mode 2 + EoRA Up
    auto run_up_ref = [&](uint32_t B, bool sparse_a, uint32_t rank) -> std::vector<double> {
        std::vector<double> ref(static_cast<size_t>(B) * K * H, 0.0);
        for (uint32_t b = 0; b < B; ++b) {
            const float* xb = x_host + static_cast<size_t>(b) * D;
            for (uint32_t k = 0; k < K; ++k) {
                const uint32_t p = b * K + k;
                const uint32_t eid = ids_host[p];
                int32_t slot = sparse_a ? sp_map[eid] : static_cast<int32_t>(eid);
                std::vector<double> z(rank, 0.0);
                if (slot >= 0) {
                    for (uint32_t r = 0; r < rank; ++r) {
                        double acc = 0.0;
                        if (!sparse_a) {
                            for (uint32_t c = 0; c < D; ++c) acc += double(a_up_sh[r * D + c]) * double(xb[c]);
                        } else {
                            for (uint32_t c = 0; c < D; ++c)
                                acc += double(fp16_to_f32(a_up_sp[(size_t(slot) * rank + r) * D + c])) * double(xb[c]);
                        }
                        z[r] = acc;
                    }
                }
                std::vector<double> act(H, 0.0);
                for (uint32_t row = 0; row < H; ++row) {
                    double u = 0.0;
                    const float* wrow = w_up_deq[eid].data() + static_cast<size_t>(row) * D;
                    for (uint32_t c = 0; c < D; ++c) u += double(wrow[c]) * double(xb[c]);
                    if (slot >= 0) {
                        const uint16_t* brow = (sparse_a ? b_up_sp.data() : b_up_sh.data()) +
                                               (static_cast<size_t>(slot) * H + row) * rank;
                        for (uint32_t r = 0; r < rank; ++r) u += double(fp16_to_f32(brow[r])) * z[r];
                    }
                    act[row] = static_cast<double>(ref_act(static_cast<float>(u), 16.0f));
                }
                for (uint32_t blk = 0; blk < H; blk += 64u) {
                    wht64_inplace_f64(act.data() + blk);
                }
                std::memcpy(ref.data() + static_cast<size_t>(p) * H, act.data(), H * sizeof(double));
            }
        }
        return ref;
    };

    // Test 2: B=1 (b1_direct), B=2 (v2), B=6 (grp8) with Shared-A r=16 AND B=6 with Sparse-A r=32
    struct Case { const char* name; uint32_t B; bool sparse; uint32_t rank; };
    Case cases[] = {
        {"MOE_UP B=1 Shared-A r=16", 1u, false, R16},
        {"MOE_UP B=2 Shared-A r=16", 2u, false, R16},
        {"MOE_UP B=6 Shared-A r=16", 6u, false, R16},
        {"MOE_UP B=6 Sparse-A r=32", 6u, true,  R32},
    };
    for (const auto& tc : cases) {
        rt.begin_cmd(cb, true);
        const uint32_t n_items = tc.sparse ? (tc.B * K) : tc.B;
        PcEora pe{
            tc.sparse ? buf_a_up_sp.bda : buf_a_up_sh.bda,
            buf_x.bda, buf_z.bda, buf_ids.bda,
            tc.sparse ? buf_sp_map.bda : 0ul,
            tc.sparse ? 1u : 0u, tc.rank, D, H, n_items, K, 0u, E
        };
        rt.cmd_dispatch(cb, tc.sparse ? p_eora_sp : p_eora_sh, &pe, sizeof(pe), tc.rank, n_items, 1u);
        rt.cmd_barrier_compute(cb);

        const uint32_t pad = tc.rank | (tc.sparse ? 0x10000u : 0u);
        if (tc.B == 1u) {
            PcMoe pm2{buf_exp.bda, buf_x.bda, buf_ids.bda, buf_out1.bda,
                      tc.sparse ? buf_b_up_sp.bda : buf_b_up_sh.bda, buf_z.bda,
                      tc.sparse ? buf_sp_map.bda : 0ul, 0ul,
                      2u, 1u, 1u | 4u, 3.16f, 16.0f, pad};
            rt.cmd_dispatch(cb, p_m2_b1_1, &pm2, sizeof(pm2), 64u, K, 1u);
        } else {
            const bool cap2 = (tc.B <= 2u);
            PcMoe pm1{buf_ids.bda, buf_grp.bda, buf_meta.bda, buf_ind.bda, 0ul, 0ul, 0ul, 0ul,
                      1u, tc.B, cap2 ? 2u : 0u, 3.16f, 16.0f, 0u};
            rt.cmd_dispatch(cb, p_m1, &pm1, sizeof(pm1), 1u, 1u, 1u);
            rt.cmd_barrier_compute(cb);
            PcMoe pm2{buf_exp.bda, buf_x.bda, buf_grp.bda, buf_out1.bda,
                      tc.sparse ? buf_b_up_sp.bda : buf_b_up_sh.bda, buf_z.bda,
                      tc.sparse ? buf_sp_map.bda : 0ul, 0ul,
                      2u, tc.B, 4u, 3.16f, 16.0f, pad};
            rt.cmd_dispatch_indirect(cb, cap2 ? p_m2_v2_1 : p_m2_g8_1, &pm2, sizeof(pm2), buf_ind.buffer, buf_ind.offset);
        }
        rt.cmd_barrier_host_read(cb);
        rt.end_cmd(cb);
        rt.submit_and_wait(cb);

        auto ref = run_up_ref(tc.B, tc.sparse, tc.rank);
        double cosv = 0.0, max_abs = 0.0;
        compare_vec(tc.name, static_cast<const float*>(buf_out1.host_ptr), ref.data(), ref.size(), &cosv, &max_abs);
        if (cosv < 0.99999 || max_abs > 1e-2) ok = false;
    }

    // Test 3: MOE_DOWN linear residual (Mode 0 + Mode 2 on buf_par)
    {
        constexpr uint32_t B = 2u;
        const uint32_t n_pairs = B * K;
        auto* par_host = static_cast<float*>(buf_par.host_ptr);
        std::vector<double> par_ref(static_cast<size_t>(n_pairs) * D, 0.0);
        for (size_t i = 0; i < par_ref.size(); ++i) {
            par_host[i] = xnd(rng) * 0.5f;
            par_ref[i] = static_cast<double>(par_host[i]);
        }
        const auto* mid_host = static_cast<const float*>(buf_out1.host_ptr);
        for (uint32_t p = 0; p < n_pairs; ++p) {
            const uint32_t eid = ids_host[p];
            std::vector<double> z(R16, 0.0);
            for (uint32_t r = 0; r < R16; ++r) {
                double acc = 0.0;
                for (uint32_t c = 0; c < H; ++c) acc += double(a_dn_sh[r * H + c]) * double(mid_host[p * H + c]);
                z[r] = acc;
            }
            for (uint32_t row = 0; row < D; ++row) {
                double acc = 0.0;
                for (uint32_t r = 0; r < R16; ++r)
                    acc += double(fp16_to_f32(b_dn_sh[(size_t(eid) * D + row) * R16 + r])) * z[r];
                par_ref[p * D + row] += acc;
            }
        }
        rt.begin_cmd(cb, true);
        PcEora pea{buf_a_dn_sh.bda, buf_out1.bda, buf_z.bda, buf_ids.bda, 0ul, 0u, R16, H, D, n_pairs, K, 1u, E};
        rt.cmd_dispatch(cb, p_eora_sh, &pea, sizeof(pea), R16, n_pairs, 1u);
        rt.cmd_barrier_compute(cb);
        PcEora peb{buf_b_dn_sh.bda, buf_z.bda, buf_par.bda, buf_ids.bda, 0ul, 2u, R16, H, D, n_pairs, K, 0u, E};
        rt.cmd_dispatch(cb, p_eora_dn, &peb, sizeof(peb), (D + 3u) >> 2u, n_pairs, 1u);
        rt.cmd_barrier_host_read(cb);
        rt.end_cmd(cb);
        rt.submit_and_wait(cb);

        double cosv = 0.0, max_abs = 0.0;
        compare_vec("MOE_DOWN B=2 Shared-A r=16", par_host, par_ref.data(), par_ref.size(), &cosv, &max_abs);
        if (cosv < 0.99999 || max_abs > 1e-2) ok = false;
    }

    rt.free_command_buffer(cb);
    rt.free_buffer(buf_exp);
    rt.free_buffer(buf_a_up_sh); rt.free_buffer(buf_b_up_sh); rt.free_buffer(buf_b_zero);
    rt.free_buffer(buf_sp_map);  rt.free_buffer(buf_a_up_sp); rt.free_buffer(buf_b_up_sp);
    rt.free_buffer(buf_a_dn_sh); rt.free_buffer(buf_b_dn_sh);
    rt.free_buffer(buf_x); rt.free_buffer(buf_ids); rt.free_buffer(buf_grp);
    rt.free_buffer(buf_meta); rt.free_buffer(buf_ind); rt.free_buffer(buf_z);
    rt.free_buffer(buf_out0); rt.free_buffer(buf_out1); rt.free_buffer(buf_par);
    rt.destroy_pipeline(p_m1); rt.destroy_pipeline(p_m2_b1_0); rt.destroy_pipeline(p_m2_b1_1);
    rt.destroy_pipeline(p_m2_v2_1); rt.destroy_pipeline(p_m2_g8_1);
    rt.destroy_pipeline(p_eora_sh); rt.destroy_pipeline(p_eora_sp); rt.destroy_pipeline(p_eora_dn);
    rt.destroy();

    if (ok) std::printf("[PASS] test_vulkan_eora_parity\n");
    return ok;
}
#endif

} // namespace

int main() {
    if (!test_validation_and_negative_cases()) return 1;
#if STRIX_HAS_VULKAN
    if (!test_vulkan_eora_parity()) return 2;
#endif
    std::printf("ALL test_eora_sidecar CHECKS PASSED!\n");
    return 0;
}
