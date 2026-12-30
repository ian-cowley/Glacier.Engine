#include "strix/ds41_gpu_moe.h"
#include "strix/ds41_model.h"
#include "strix/ds41_ops.h"
#include "strix/expert_memory_manager.h"
#include "strix/horizon_kv.h"
#include "strix/htq2_format.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {

int g_pass = 0;
int g_fail = 0;

#define CHECK(cond)                                                                                \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            std::fprintf(stderr, "[test_horizon_moe_streaming] FAIL (%s:%d): %s\n",                \
                         __FILE__, __LINE__, #cond);                                               \
            ++g_fail;                                                                              \
        } else {                                                                                   \
            ++g_pass;                                                                              \
        }                                                                                          \
    } while (0)

std::vector<uint8_t> make_pattern(size_t n, uint32_t layer, uint32_t expert) {
    std::vector<uint8_t> out(n);
    uint64_t s = (static_cast<uint64_t>(layer + 1u) << 32) ^ (static_cast<uint64_t>(expert + 1u) * 0x9E3779B97F4A7C15ull);
    for (size_t i = 0; i < n; ++i) {
        s ^= s >> 12;
        s ^= s << 25;
        s ^= s >> 27;
        out[i] = static_cast<uint8_t>((s * 0x2545F4914F6CDD1Dull) >> 56);
    }
    return out;
}

void write_strixe_subset(const fs::path& path,
                         bool is_htq1,
                         uint32_t layer_id,
                         const std::vector<uint8_t>& expert_blobs,
                         const std::vector<uint16_t>& logical_ids,
                         const std::vector<float>& gate_bias,
                         uint32_t n_total,
                         uint32_t dim,
                         uint32_t inter) {
    const size_t stride = is_htq1
        ? strix::htq1_soa_expert_stride_bytes(dim, inter)
        : strix::htq2_soa_expert_stride_bytes(dim, inter);
    strix::StrixExpertFileHeader hdr{};
    std::memcpy(hdr.magic, is_htq1 ? "STRIXE3\0" : "STRIXE2\0", 8);
    hdr.version             = is_htq1 ? 3u : 2u;
    hdr.layer_id            = layer_id;
    hdr.dim                 = dim;
    hdr.inter_dim           = inter;
    hdr.n_total_experts     = n_total;
    hdr.n_hot_experts       = static_cast<uint32_t>(logical_ids.size());
    hdr.n_cold_experts      = 0u;
    hdr.expert_stride_bytes = static_cast<uint32_t>(stride);
    hdr.hot_data_offset     = 4096ull;
    hdr.cold_data_offset    = 0ull;

    std::vector<uint8_t> meta(4096u, 0u);
    std::memcpy(meta.data(), &hdr, sizeof(hdr));
    std::memcpy(meta.data() + 64u, gate_bias.data(), n_total * sizeof(float));
    std::memcpy(meta.data() + 64u + n_total * sizeof(float),
                logical_ids.data(),
                logical_ids.size() * sizeof(uint16_t));

    // Pad payload to 4 KiB boundary so Direct I/O (NO_BUFFERING / O_DIRECT / F_NOCACHE) works at full speed.
    const size_t padded_bytes = ((expert_blobs.size() + 4095u) / 4096u) * 4096u;
    std::vector<uint8_t> pad(padded_bytes - expert_blobs.size(), 0u);

    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    ofs.write(reinterpret_cast<const char*>(meta.data()), static_cast<std::streamsize>(meta.size()));
    ofs.write(reinterpret_cast<const char*>(expert_blobs.data()), static_cast<std::streamsize>(expert_blobs.size()));
    if (!pad.empty()) {
        ofs.write(reinterpret_cast<const char*>(pad.data()), static_cast<std::streamsize>(pad.size()));
    }
}

void fill_valid_htq_expert(uint8_t* dst, size_t stride, uint32_t layer, uint32_t expert, bool is_htq1, uint32_t dim, uint32_t inter) {
    auto pat = make_pattern(stride, layer, expert);
    std::memcpy(dst, pat.data(), stride);

    // Replace FP16 scale lanes with well-conditioned small finite scales (0x3400 = 0.25, 0xB400 = -0.25)
    // so DS41 SwiGLU outputs are finite, non-zero, and sensitive to every single weight bit.
    auto patch_scales = [&](size_t offset, size_t count) {
        auto* sc = reinterpret_cast<uint16_t*>(dst + offset);
        for (size_t i = 0; i < count; ++i) {
            sc[i] = (((i + layer + expert) & 1u) == 0u) ? 0x3400u : 0xB400u;
        }
    };

    if (!is_htq1) {
        const size_t g_q2 = strix::htq2_soa_q2_bytes(inter, dim);
        const size_t g_sc_cnt = strix::htq2_soa_scale_bytes(inter, dim) / sizeof(uint16_t);
        const size_t g_mat = strix::htq2_soa_mat_bytes(inter, dim);
        const size_t d_q2 = strix::htq2_soa_q2_bytes(dim, inter);
        const size_t d_sc_cnt = strix::htq2_soa_scale_bytes(dim, inter) / sizeof(uint16_t);
        patch_scales(g_q2, g_sc_cnt);
        patch_scales(g_mat + g_q2, g_sc_cnt);
        patch_scales(2u * g_mat + d_q2, d_sc_cnt);
    } else {
        const size_t g_q1 = strix::htq1_soa_q1_bytes(inter, dim);
        const size_t g_sc_cnt = strix::htq1_soa_scale_bytes(inter, dim) / sizeof(uint16_t);
        const size_t g_mat = strix::htq1_soa_mat_bytes(inter, dim);
        const size_t d_q1 = strix::htq1_soa_q1_bytes(dim, inter);
        const size_t d_sc_cnt = strix::htq1_soa_scale_bytes(dim, inter) / sizeof(uint16_t);
        patch_scales(g_q1, g_sc_cnt);
        patch_scales(g_mat + g_q1, g_sc_cnt);
        patch_scales(2u * g_mat + d_q1, d_sc_cnt);
    }
}

void test_expert_memory_manager_cold_spill_evict_and_lru(const fs::path& tmp_root) {
    std::printf("[test] 1. ExpertMemoryManager bit-for-bit cold slab spill/evict/prefetch/reload + LRU...\n");
    const fs::path dir = tmp_root / "emm_cold";
    fs::create_directories(dir);

    constexpr size_t kSlabBytes = 32u * 1024u; // 32 KiB per expert (4K-aligned)
    strix::ExpertMemoryConfig cfg{};
    cfg.total_layers              = 4;
    cfg.experts_per_layer         = 8;
    cfg.slot_size_bytes           = kSlabBytes;
    cfg.vram_expert_budget_mb     = 1; // small Tier 0 host-backed pool
    cfg.arena_budget_mb           = 0;
    cfg.avail_ram_override_bytes  = 4ULL * 1024ULL * 1024ULL * 1024ULL; // 4 GiB -> Tier 1 = 0 so reads exercise Horizon RAM LRU!
    cfg.allow_host_tier0_fallback = true;
    cfg.enable_horizon_cold_moe   = true;
    cfg.horizon_cold_dir          = dir.string();
    cfg.horizon_ram_cache_bytes   = 6u * kSlabBytes; // fits 6 slabs -> forces LRU evictions across 16 slabs!
    cfg.horizon_use_direct_io     = true;
    cfg.horizon_auto_gate         = true;
    cfg.horizon_probe_cfg.simulated_seq_mb_s  = 3500.0;
    cfg.horizon_probe_cfg.simulated_rand_mb_s = 700.0;

    strix::ExpertMemoryManager emm;
    std::string err;
    CHECK(emm.init(cfg, nullptr, &err));
    CHECK(emm.horizon_cold_moe_active());

    // Spill 16 cold expert slabs (4 layers x 4 experts)
    std::vector<std::vector<uint8_t>> expected(16);
    for (uint32_t l = 0; l < 4; ++l) {
        for (uint32_t e = 0; e < 4; ++e) {
            const size_t idx = l * 4u + e;
            expected[idx] = make_pattern(kSlabBytes, l, e);
            CHECK(emm.spill_cold_expert_slab(
                strix::ExpertKey::make(l, e),
                expected[idx].data(),
                kSlabBytes,
                static_cast<uint64_t>(strix::ExpertSlabQuantTag::Strixe2Htq2),
                &err));
        }
    }

    // Clear RAM cache so every read starts truly cold from NVMe
    emm.clear_horizon_ram_cache();

    // Read all 16 back and assert bit-for-bit parity + LRU evictions (16 slabs > 6-slab LRU capacity)
    std::vector<uint8_t> got(kSlabBytes);
    for (uint32_t l = 0; l < 4; ++l) {
        for (uint32_t e = 0; e < 4; ++e) {
            size_t out_n = 0;
            CHECK(emm.read_expert_bytes(strix::ExpertKey::make(l, e), got.data(), got.size(), &out_n));
            CHECK(out_n == kSlabBytes);
            CHECK(std::memcmp(got.data(), expected[l * 4u + e].data(), kSlabBytes) == 0);
        }
    }

    const auto s1 = emm.cold_moe_stats();
    CHECK(s1.auto_gate_enabled);
    CHECK(s1.cold_moe_misses == 16u);
    CHECK(s1.cold_moe_evictions >= 10u);
    CHECK(s1.cold_moe_nvme_mb_s > 0.0);

    // Re-read the 4 most recent slabs (layer 3, experts 0..3) -> must be 100% Horizon RAM LRU hits!
    for (uint32_t e = 0; e < 4; ++e) {
        size_t out_n = 0;
        CHECK(emm.read_expert_bytes(strix::ExpertKey::make(3u, e), got.data(), got.size(), &out_n));
        CHECK(std::memcmp(got.data(), expected[12u + e].data(), kSlabBytes) == 0);
    }
    const auto s2 = emm.cold_moe_stats();
    CHECK(s2.cold_moe_hits == 4u);
    CHECK(s2.cold_moe_misses == 16u);

    // Promote a cold slab into Tier 0 and verify Tier 0 slot host bytes match bit-for-bit
    const uint32_t t0_slot = emm.promote_to_tier0(strix::ExpertKey::make(0u, 2u));
    CHECK(t0_slot != UINT32_MAX);
    const void* t0_ptr = emm.slot_host_ptr(t0_slot);
    CHECK(t0_ptr != nullptr);
    if (t0_ptr) {
        CHECK(std::memcmp(t0_ptr, expected[2u].data(), kSlabBytes) == 0);
    }
    CHECK(emm.slot_aux_tag(t0_slot) == static_cast<uint64_t>(strix::ExpertSlabQuantTag::Strixe2Htq2));

    // Telemetry mirror check
    const auto tel = emm.telemetry();
    CHECK(tel.cold_moe_hits == s2.cold_moe_hits);
    CHECK(tel.cold_moe_misses >= s2.cold_moe_misses);
    CHECK(tel.cold_moe_nvme_mb_s > 0.0);
    CHECK(tel.auto_gate_enabled);

    // Double-buffered layer L+1 lookahead prefetch test
    emm.clear_horizon_ram_cache();
    const auto lookahead_start = emm.cold_moe_stats();
    const uint32_t eids[4] = {0u, 1u, 2u, 3u};
    CHECK(emm.prefetch_cold_experts_lookahead(0u, eids, 4u));
    for (uint32_t l = 0; l < 4; ++l) {
        const size_t ready = emm.wait_cold_experts_lookahead(l);
        CHECK(ready == 4u);
        if (l + 1u < 4u) {
            // Overlap layer L+1 prefetch on opposite ping-pong slot while reading layer L
            CHECK(emm.prefetch_cold_experts_lookahead(l + 1u, eids, 4u));
        }
        const auto before_read = emm.cold_moe_stats();
        for (uint32_t e = 0; e < 4; ++e) {
            // Layer 0 expert 2 is already in Tier 0; verify all non-Tier0 reads hit Horizon RAM LRU!
            if (l == 0u && e == 2u) continue;
            size_t out_n = 0;
            CHECK(emm.read_expert_bytes(strix::ExpertKey::make(l, e), got.data(), got.size(), &out_n));
            CHECK(std::memcmp(got.data(), expected[l * 4u + e].data(), kSlabBytes) == 0);
        }
        const auto after_read = emm.cold_moe_stats();
        const uint64_t expected_hits = (l == 0u) ? 3u : 4u;
        CHECK(after_read.cold_moe_hits - before_read.cold_moe_hits == expected_hits);
    }
    const auto lookahead_end = emm.cold_moe_stats();
    // Exactly 16 cold prefetch misses (4 layers x 4 experts) + 15 foreground RAM LRU hits (0 redundant disk misses!)
    CHECK(lookahead_end.cold_moe_misses - lookahead_start.cold_moe_misses == 16u);
    CHECK(lookahead_end.cold_moe_hits - lookahead_start.cold_moe_hits == 15u);
    CHECK(lookahead_end.cold_moe_prefetch_batches >= 4u);
}

void test_storage_auto_gate_fail_closed(const fs::path& tmp_root) {
    std::printf("[test] 2. Storage throughput auto-gate (disables SATA/HDD, enables NVMe)...\n");
    const fs::path dir = tmp_root / "auto_gate";
    fs::create_directories(dir);

    constexpr size_t kSlabBytes = 16u * 1024u;
    strix::ExpertMemoryConfig cfg{};
    cfg.total_layers              = 2;
    cfg.experts_per_layer         = 4;
    cfg.slot_size_bytes           = kSlabBytes;
    cfg.vram_expert_budget_mb     = 1;
    cfg.avail_ram_override_bytes  = 4ULL * 1024ULL * 1024ULL * 1024ULL;
    cfg.enable_horizon_cold_moe   = true;
    cfg.horizon_cold_dir          = dir.string();
    cfg.horizon_ram_cache_bytes   = 4u * 1024u * 1024u;
    cfg.horizon_auto_gate         = true;
    // Simulate slow SATA/HDD (below 500 MB/s seq, 150 MB/s rand floor)
    cfg.horizon_probe_cfg.simulated_seq_mb_s  = 140.0;
    cfg.horizon_probe_cfg.simulated_rand_mb_s = 18.0;

    strix::ExpertMemoryManager emm;
    std::string err;
    CHECK(emm.init(cfg, nullptr, &err));
    CHECK(!emm.horizon_cold_moe_active());
    CHECK(!emm.cold_moe_stats().auto_gate_enabled);
    CHECK(!emm.telemetry().auto_gate_enabled);

    // Spill & lookahead must fail closed when auto-gate disabled NVMe streaming
    auto pat = make_pattern(kSlabBytes, 0u, 1u);
    CHECK(!emm.spill_cold_expert_slab(strix::ExpertKey::make(0u, 1u), pat.data(), pat.size(), 0ULL, &err));
    const uint32_t ids[1] = {1u};
    CHECK(!emm.prefetch_cold_experts_lookahead(0u, ids, 1u));

    // Re-probe with fast Gen4 NVMe throughput -> auto-gate flips ON and streaming succeeds
    strix::horizon::StorageProbeConfig nvme_cfg{};
    nvme_cfg.simulated_seq_mb_s  = 5200.0;
    nvme_cfg.simulated_rand_mb_s = 980.0;
    const auto pres = emm.probe_horizon_storage(dir.string(), nvme_cfg);
    CHECK(pres.ok && pres.passed_auto_gate);
    CHECK(emm.horizon_cold_moe_active());
    CHECK(emm.cold_moe_stats().auto_gate_enabled);
    CHECK(emm.spill_cold_expert_slab(strix::ExpertKey::make(0u, 1u), pat.data(), pat.size(), 0ULL, &err));

    // Flip auto-gate OFF again -> pure cold-NVMe slab read must fail closed cleanly
    strix::horizon::StorageProbeConfig hdd_cfg{};
    hdd_cfg.simulated_seq_mb_s  = 95.0;
    hdd_cfg.simulated_rand_mb_s = 8.0;
    const auto hres = emm.probe_horizon_storage(dir.string(), hdd_cfg);
    CHECK(hres.ok && !hres.passed_auto_gate);
    CHECK(!emm.horizon_cold_moe_active());
    std::vector<uint8_t> out(kSlabBytes);
    CHECK(!emm.read_expert_bytes(strix::ExpertKey::make(0u, 1u), out.data(), out.size()));
}

void test_ds41_cold_moe_streaming_parity_and_lookahead(const fs::path& tmp_root) {
    std::printf("[test] 3. DS41 cold MoE streaming (STRIXE2 + STRIXE3) bit-exact numerical parity & lookahead...\n");
    const fs::path dir = tmp_root / "ds41_stream";
    fs::create_directories(dir);

    constexpr uint32_t kDim    = 256u;
    constexpr uint32_t kInter  = 128u;
    constexpr uint32_t kTotal  = 16u;
    constexpr uint32_t kHot    = 4u;
    constexpr uint32_t kCold   = 12u;
    const std::vector<uint16_t> hot_ids  = {0u, 1u, 2u, 3u};
    const std::vector<uint16_t> cold_ids = {4u, 5u, 6u, 7u, 8u, 9u, 10u, 11u, 12u, 13u, 14u, 15u};
    std::vector<float> gate_bias(kTotal, 0.0f);

    // Layer 0: STRIXE2 hot + STRIXE2 cold (HTQ2); Layer 1: STRIXE2 hot + STRIXE3 cold (HTQ1)
    const size_t stride_q2 = strix::htq2_soa_expert_stride_bytes(kDim, kInter);
    const size_t stride_q1 = strix::htq1_soa_expert_stride_bytes(kDim, kInter);

    fs::path hot_p[2]  = {dir / "l0_hot.strixe2", dir / "l1_hot.strixe2"};
    fs::path cold_p[2] = {dir / "l0_cold.strixe2", dir / "l1_cold.strixe3"};

    for (uint32_t l = 0; l < 2; ++l) {
        std::vector<uint8_t> hot_blobs(kHot * stride_q2);
        for (uint32_t s = 0; s < kHot; ++s) {
            fill_valid_htq_expert(hot_blobs.data() + s * stride_q2, stride_q2, l, hot_ids[s], false, kDim, kInter);
        }
        write_strixe_subset(hot_p[l], false, l, hot_blobs, hot_ids, gate_bias, kTotal, kDim, kInter);

        const bool cold_q1 = (l == 1u);
        const size_t cstride = cold_q1 ? stride_q1 : stride_q2;
        std::vector<uint8_t> cold_blobs(kCold * cstride);
        for (uint32_t s = 0; s < kCold; ++s) {
            fill_valid_htq_expert(cold_blobs.data() + s * cstride, cstride, l, cold_ids[s], cold_q1, kDim, kInter);
        }
        write_strixe_subset(cold_p[l], cold_q1, l, cold_blobs, cold_ids, gate_bias, kTotal, kDim, kInter);
    }

    // Build baseline mmap-backed layers vs HorizonNvmePagePool-streamed layers (0-byte cold mmap!)
    strix::ds41::Ds41ExpertLayer base_layers[2];
    strix::ds41::Ds41ExpertLayer stream_layers[2];
    std::string err;

    strix::ds41::Ds41ColdMoeConfig scfg{};
    scfg.probe_dir       = dir.string();
    scfg.ram_cache_bytes = 16ULL * 1024ULL * 1024ULL;
    scfg.use_direct_io   = true;
    scfg.auto_gate       = true;
    scfg.probe_cfg.simulated_seq_mb_s  = 4500.0;
    scfg.probe_cfg.simulated_rand_mb_s = 800.0;

    auto streamer = strix::ds41::create_ds41_horizon_cold_streamer(scfg, &err);
    CHECK(streamer != nullptr);
    CHECK(streamer && streamer->auto_gate_enabled());

    for (uint32_t l = 0; l < 2; ++l) {
        CHECK(base_layers[l].open(hot_p[l].string(), cold_p[l].string(), &err));
        CHECK(base_layers[l].has_cold_mmap());
        CHECK(!base_layers[l].has_horizon_cold_pool());

        CHECK(stream_layers[l].open(hot_p[l].string(), "", &err));
        CHECK(streamer->attach_layer(stream_layers[l], cold_p[l].string(), /*unmap_cold_mmap=*/true, &err));
        CHECK(!stream_layers[l].has_cold_mmap());
        CHECK(stream_layers[l].has_horizon_cold_pool());
    }

    // Verify bit-for-bit raw slab equality on every hot + cold expert across both layers
    std::vector<uint8_t> scratch;
    for (uint32_t l = 0; l < 2; ++l) {
        const size_t cstride = (l == 1u) ? stride_q1 : stride_q2;
        for (uint32_t eid = 0; eid < kTotal; ++eid) {
            const uint8_t* bp = base_layers[l].get_expert_ptr(eid);
            const uint8_t* sp = stream_layers[l].get_expert_ptr(eid, scratch);
            CHECK(bp != nullptr && sp != nullptr);
            if (bp && sp) {
                const size_t nbytes = (base_layers[l].hot_slot(eid) >= 0) ? stride_q2 : cstride;
                CHECK(std::memcmp(bp, sp, nbytes) == 0);
            }
        }
    }

    // Prepare rotated input x_rot [B=2, dim] and mixed hot+cold groups (top-k = 4)
    constexpr uint32_t kB = 2u;
    constexpr uint32_t kTopK = 4u;
    std::vector<float> x_rot(kB * kDim);
    for (size_t i = 0; i < x_rot.size(); ++i) {
        x_rot[i] = 0.05f * std::sin(static_cast<float>(i) * 0.17f + 0.3f);
    }
    const uint32_t sel_ids[2][4] = {
        {1u, 5u, 9u, 14u},  // layer 0: 1 hot + 3 cold STRIXE2 (HTQ2)
        {2u, 6u, 11u, 15u}, // layer 1: 1 hot + 3 cold STRIXE3 (HTQ1)
    };

    // Clear RAM cache and run layer 0 -> layer 1 with double-buffered lookahead prefetch
    streamer->clear_ram_cache();
    const auto stream_start = streamer->stats();
    CHECK(streamer->prefetch_layer_lookahead(0u, sel_ids[0], 4u));

    for (uint32_t l = 0; l < 2; ++l) {
        const size_t ready = streamer->wait_layer_lookahead(l);
        CHECK(ready == 3u); // 3 cold experts prefetched (1 hot expert skipped)
        if (l + 1u < 2u) {
            CHECK(streamer->prefetch_layer_lookahead(l + 1u, sel_ids[l + 1u], 4u));
        }

        std::vector<strix::StrixExpertGroup> groups(4);
        for (uint32_t g = 0; g < 4; ++g) {
            groups[g].expert_id = sel_ids[l][g];
            groups[g].count     = kB;
            for (uint32_t b = 0; b < kB; ++b) {
                groups[g].pair_idx[b] = b * kTopK + g;
                groups[g].tok_idx[b]  = b;
                groups[g].weight[b]   = 0.25f;
            }
        }

        std::vector<float> y_base(kB * kDim, 0.0f);
        std::vector<float> y_stream(kB * kDim, 0.0f);
        const auto s_before = streamer->stats();
        strix::ds41::ds41_htq2_soa_moe_groups_cpu(base_layers[l], x_rot.data(), groups.data(), 4u, kB, kTopK, 10.0f, y_base.data(), true);
        strix::ds41::ds41_htq2_soa_moe_groups_cpu(stream_layers[l], x_rot.data(), groups.data(), 4u, kB, kTopK, 10.0f, y_stream.data(), true);
        const auto s_after = streamer->stats();

        // All 3 cold experts on layer l must hit Horizon RAM LRU cleanly!
        CHECK(s_after.cold_moe_hits - s_before.cold_moe_hits == 3u);

        float max_abs_diff = 0.0f;
        float energy = 0.0f;
        for (size_t i = 0; i < y_base.size(); ++i) {
            CHECK(std::isfinite(y_base[i]) && std::isfinite(y_stream[i]));
            max_abs_diff = std::max(max_abs_diff, std::fabs(y_base[i] - y_stream[i]));
            energy += std::fabs(y_base[i]);
        }
        CHECK(energy > 1e-4f);
        CHECK(max_abs_diff == 0.0f);
    }

    const auto final_stats = streamer->stats();
    CHECK(final_stats.auto_gate_enabled);
    // Exactly 6 cold prefetch misses (2 layers x 3 cold experts) + 6 compute RAM LRU hits (0 redundant misses!)
    CHECK(final_stats.cold_moe_misses - stream_start.cold_moe_misses == 6u);
    CHECK(final_stats.cold_moe_hits - stream_start.cold_moe_hits == 6u);
    CHECK(final_stats.cold_moe_nvme_mb_s > 0.0);
    CHECK(final_stats.cold_moe_prefetch_batches >= 2u);

    // Verify backwards-compatible mmap fallback when unmap_cold_mmap=false and auto-gate flips OFF (SATA/HDD)
    strix::ds41::Ds41ExpertLayer fallback_layer;
    CHECK(fallback_layer.open(hot_p[0].string(), cold_p[0].string(), &err));
    CHECK(streamer->attach_layer(fallback_layer, cold_p[0].string(), /*unmap_cold_mmap=*/false, &err));
    CHECK(fallback_layer.has_cold_mmap());
    strix::horizon::StorageProbeConfig slow_cfg{};
    slow_cfg.simulated_seq_mb_s  = 110.0;
    slow_cfg.simulated_rand_mb_s = 12.0;
    const auto slow_res = streamer->probe_and_gate(dir.string(), slow_cfg);
    CHECK(slow_res.ok && !slow_res.passed_auto_gate);
    CHECK(!streamer->auto_gate_enabled());
    const uint8_t* fb_ptr = fallback_layer.get_expert_ptr(5u, scratch);
    const uint8_t* ref_ptr = base_layers[0].get_expert_ptr(5u);
    CHECK(fb_ptr != nullptr && ref_ptr != nullptr && std::memcmp(fb_ptr, ref_ptr, stride_q2) == 0);
}

void test_real_nvme_cold_moe_benchmark(const fs::path& tmp_root) {
    std::printf("[test] 4. Real local storage cold MoE streaming benchmark (64 x 256 KiB slabs)...\n");
    const fs::path dir = tmp_root / "nvme_bench";
    fs::create_directories(dir);

    constexpr size_t kSlabBytes = 256u * 1024u; // 256 KiB realistic cold HTQ2/HTQ1 slab slice
    constexpr uint32_t kLayers  = 8u;
    constexpr uint32_t kExpPerL = 8u;           // 64 slabs = 16 MiB total

    strix::horizon::HorizonPoolConfig pcfg{};
    pcfg.ram_cache_bytes = 32ULL * 1024ULL * 1024ULL;
    pcfg.use_direct_io   = true;
    pcfg.validate_glckv2 = false;
    strix::horizon::HorizonNvmePagePool pool(pcfg);

    strix::horizon::StorageProbeConfig probe_cfg{};
    probe_cfg.probe_file_bytes  = 4u * 1024u * 1024u;
    probe_cfg.random_page_bytes = 32u * 1024u;
    probe_cfg.random_reads      = 32u;
    const auto probe = pool.probe_and_gate(dir.string(), probe_cfg);
    CHECK(probe.ok);
    // Keep paging enabled for the benchmark even on slower virtualized/CI disks so we still measure & verify parity.
    pool.set_paging_enabled(true);

    strix::ExpertMemoryConfig cfg{};
    cfg.total_layers              = static_cast<int32_t>(kLayers);
    cfg.experts_per_layer         = static_cast<int32_t>(kExpPerL);
    cfg.slot_size_bytes           = kSlabBytes;
    cfg.vram_expert_budget_mb     = 2;
    cfg.avail_ram_override_bytes  = 4ULL * 1024ULL * 1024ULL * 1024ULL;
    cfg.enable_horizon_cold_moe   = false; // attach external pool
    cfg.horizon_cold_dir          = dir.string();

    strix::ExpertMemoryManager emm;
    std::string err;
    CHECK(emm.init(cfg, nullptr, &err));
    emm.attach_horizon_pool(&pool, &probe);
    CHECK(emm.horizon_cold_moe_active());

    for (uint32_t l = 0; l < kLayers; ++l) {
        for (uint32_t e = 0; e < kExpPerL; ++e) {
            auto pat = make_pattern(kSlabBytes, l, e);
            CHECK(emm.spill_cold_expert_slab(strix::ExpertKey::make(l, e), pat.data(), kSlabBytes, 0ULL, &err));
        }
    }

    emm.clear_horizon_ram_cache();
    const uint32_t eids[8] = {0u, 1u, 2u, 3u, 4u, 5u, 6u, 7u};
    std::vector<uint8_t> buf(kSlabBytes);

    const auto t0 = std::chrono::steady_clock::now();
    CHECK(emm.prefetch_cold_experts_lookahead(0u, eids, kExpPerL));
    for (uint32_t l = 0; l < kLayers; ++l) {
        CHECK(emm.wait_cold_experts_lookahead(l) == kExpPerL);
        if (l + 1u < kLayers) {
            CHECK(emm.prefetch_cold_experts_lookahead(l + 1u, eids, kExpPerL));
        }
        for (uint32_t e = 0; e < kExpPerL; ++e) {
            size_t got = 0;
            CHECK(emm.read_expert_bytes(strix::ExpertKey::make(l, e), buf.data(), buf.size(), &got));
            CHECK(got == kSlabBytes);
        }
    }
    const auto t1 = std::chrono::steady_clock::now();
    const double sec = std::max(1e-6, std::chrono::duration<double>(t1 - t0).count());
    const double mb_s = (static_cast<double>(kLayers) * kExpPerL * kSlabBytes / (1024.0 * 1024.0)) / sec;
    const auto st = emm.cold_moe_stats();
    CHECK(st.cold_moe_hits == kLayers * kExpPerL);
    CHECK(st.cold_moe_misses == kLayers * kExpPerL);
    std::printf("[bench] probe: seq=%.1f MB/s rand=%.1f MB/s auto_gate=%s | 16 MiB double-buffered MoE stream: %.1f MB/s (hits=%llu misses=%llu)\n",
                probe.seq_read_mb_s,
                probe.rand_read_mb_s,
                probe.passed_auto_gate ? "PASS" : "FAIL",
                mb_s,
                static_cast<unsigned long long>(st.cold_moe_hits),
                static_cast<unsigned long long>(st.cold_moe_misses));
}

void test_ds41_horizon_attach_unmaps_cold_mmap(const fs::path& tmp_root) {
    const fs::path dir = tmp_root / "ds41_attach_unmap";
    std::error_code ec;
    fs::create_directories(dir, ec);

    constexpr uint32_t kDim = 64u;
    constexpr uint32_t kInter = 64u;
    constexpr uint32_t kTotal = 4u;
    constexpr uint32_t kHot = 2u;
    constexpr uint32_t kCold = 2u;
    const size_t stride = strix::htq2_soa_expert_stride_bytes(kDim, kInter);

    std::vector<float> bias(kTotal, 0.0f);
    std::vector<uint8_t> hot_blobs(static_cast<size_t>(kHot) * stride);
    std::vector<uint8_t> cold_blobs(static_cast<size_t>(kCold) * stride);
    for (uint32_t i = 0; i < kHot; ++i) {
        fill_valid_htq_expert(hot_blobs.data() + static_cast<size_t>(i) * stride, stride, 0u, i, false, kDim, kInter);
    }
    for (uint32_t i = 0; i < kCold; ++i) {
        fill_valid_htq_expert(cold_blobs.data() + static_cast<size_t>(i) * stride, stride, 0u, kHot + i, false, kDim, kInter);
    }

    const fs::path hot_path = dir / "layer_00_hot.strixe";
    const fs::path cold_path = dir / "layer_00_cold.strixe";
    write_strixe_subset(hot_path, false, 0u, hot_blobs, {0u, 1u}, bias, kTotal, kDim, kInter);
    write_strixe_subset(cold_path, false, 0u, cold_blobs, {2u, 3u}, bias, kTotal, kDim, kInter);

    strix::ds41::Ds41ExpertLayer layer;
    std::string err;
    CHECK(layer.open(hot_path.string(), cold_path.string(), &err));
    CHECK(layer.has_cold_mmap());
    CHECK(!layer.has_horizon_cold_pool());

    std::vector<uint8_t> ref_scratch;
    const uint8_t* ref_ptr = layer.get_expert_ptr(2u, ref_scratch);
    CHECK(ref_ptr != nullptr);
    std::vector<uint8_t> ref_bytes(ref_ptr, ref_ptr + stride);

    strix::ds41::Ds41ColdMoeConfig hcfg;
    hcfg.probe_dir = dir.string();
    hcfg.ram_cache_bytes = 64ull * 1024ull * 1024ull;
    hcfg.use_direct_io = true;
    hcfg.auto_gate = false;
    auto streamer = strix::ds41::create_ds41_horizon_cold_streamer(hcfg, &err);
    CHECK(streamer != nullptr);
    CHECK(streamer->attach_layer(layer, cold_path.string(), /*unmap_cold_mmap=*/true, &err));
    CHECK(layer.has_horizon_cold_pool());
    CHECK(!layer.has_cold_mmap());

    std::vector<uint8_t> hkv_scratch;
    const uint8_t* hkv_ptr = layer.get_expert_ptr(2u, hkv_scratch);
    CHECK(hkv_ptr != nullptr);
    CHECK(std::memcmp(ref_bytes.data(), hkv_ptr, stride) == 0);

    // Verify async lookahead prefetch populates Host RAM LRU so subsequent read is a RAM hit.
    streamer->clear_ram_cache();
    const uint32_t prefetch_ids[1] = {3u};
    const auto before = layer.cold_stream_stats();
    CHECK(streamer->prefetch_layer_lookahead(0u, prefetch_ids, 1u));
    CHECK(streamer->wait_layer_lookahead(0u) == 1u);
    std::vector<uint8_t> ref3_scratch, hkv3_scratch;
    const uint8_t* hkv3_ptr = layer.get_expert_ptr(3u, hkv3_scratch);
    CHECK(hkv3_ptr != nullptr);
    const auto after = layer.cold_stream_stats();
    CHECK(after.cold_moe_hits > before.cold_moe_hits);
    CHECK(std::memcmp(cold_blobs.data() + stride, hkv3_ptr, stride) == 0);
}

} // namespace

int main() {
    const fs::path tmp_root = fs::temp_directory_path() / "strix_test_horizon_moe_streaming";
    std::error_code ec;
    fs::remove_all(tmp_root, ec);
    fs::create_directories(tmp_root, ec);

    test_expert_memory_manager_cold_spill_evict_and_lru(tmp_root);
    test_storage_auto_gate_fail_closed(tmp_root);
    test_ds41_cold_moe_streaming_parity_and_lookahead(tmp_root);
    test_ds41_horizon_attach_unmaps_cold_mmap(tmp_root);
    test_real_nvme_cold_moe_benchmark(tmp_root);

    fs::remove_all(tmp_root, ec);

    if (g_fail != 0) {
        std::fprintf(stderr, "[FAIL] test_horizon_moe_streaming: %d passed, %d failed\n", g_pass, g_fail);
        return 1;
    }
    std::printf("[PASS] test_horizon_moe_streaming: all %d checks passed!\n", g_pass);
    return 0;
}
