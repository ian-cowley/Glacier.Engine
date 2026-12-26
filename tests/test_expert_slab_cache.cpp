#include "strix/expert_memory_manager.h"
#include "strix/gguf.h"
#include "strix/htq2_format.h"
#if STRIX_HAS_VULKAN
#include "strix/vk_runtime.h"
#endif

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#if defined(__linux__)
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
#endif

namespace {

int g_failures = 0;

#define CHECK(cond, msg)                                                        \
    do {                                                                        \
        if (!(cond)) {                                                          \
            std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, msg); \
            ++g_failures;                                                       \
        }                                                                       \
    } while (0)

// 1. Packed 3-part [gate | up | down] slab upload integrity & hit-rate telemetry accounting
void test_packed_3part_slab_and_hit_rate() {
    strix::ExpertMemoryConfig cfg{};
    cfg.vram_expert_budget_mb        = 1; // 1 MiB -> plenty of 4 KiB slabs
    cfg.total_layers                 = 2;
    cfg.experts_per_layer            = 8;
    cfg.slot_size_bytes              = 4096;
    cfg.avail_ram_override_bytes     = 16ULL * 1024ULL * 1024ULL * 1024ULL;
    cfg.allow_host_tier0_fallback    = true;
    cfg.enable_async_prefetch        = 0;
    cfg.admission_min_hits           = 2;
    cfg.release_host_pages_on_upload = false;

    strix::ExpertMemoryManager mgr;
    std::string err;
    CHECK(mgr.init(cfg, nullptr, &err), "init packed slab manager");
    CHECK(mgr.tier0_capacity() == 16u, "capacity capped to total_layers * experts_per_layer = 16");

    std::vector<uint8_t> gate(1024, 0xA1u);
    std::vector<uint8_t> up(1024,   0xB2u);
    std::vector<uint8_t> down(1536, 0xC3u);

    strix::ExpertSliceSource packed{};
    packed.byte_size    = 1024 + 1024 + 1536;
    packed.is_file_mmap = false;
    packed.part_count   = 3u;
    packed.parts[0]     = {gate.data(), gate.size(), 0};
    packed.parts[1]     = {up.data(),   up.size(),   1024};
    packed.parts[2]     = {down.data(), down.size(), 2048};

    const auto key = strix::ExpertKey::make(0, 3);
    CHECK(mgr.register_expert_slice(key, packed, &err), "register packed 3-part expert slice");

    // First lookup: miss (cold cache)
    uint32_t ids[1] = {3};
    uint32_t slots[1] = {UINT32_MAX};
    uint32_t misses[1] = {0};
    uint32_t miss_cnt = 0;
    mgr.wait_and_resolve(0, ids, 1, slots, misses, &miss_cnt);
    CHECK(miss_cnt == 1u, "first lookup must miss");

    // Cold fill admits immediately even with admission_min_hits == 2
    const uint32_t sidx = mgr.admit_and_promote_to_tier0(key, nullptr, /*pin_on_success=*/true);
    CHECK(sidx != UINT32_MAX, "cold-fill admit_and_promote_to_tier0 succeeds");
    const auto* slab_ptr = static_cast<const uint8_t*>(mgr.slot_host_ptr(sidx));
    CHECK(slab_ptr != nullptr, "host-fallback slab ptr valid");
    if (slab_ptr) {
        CHECK(std::memcmp(slab_ptr + 0,    gate.data(), gate.size()) == 0, "packed gate bytes intact");
        CHECK(std::memcmp(slab_ptr + 1024, up.data(),   up.size()) == 0,   "packed up bytes intact");
        CHECK(std::memcmp(slab_ptr + 2048, down.data(), down.size()) == 0, "packed down bytes intact");
    }
    mgr.release_pins(0, ids, 1);

    // Next 9 lookups: hits -> 9/10 = 90.0% hit rate
    for (int i = 0; i < 9; ++i) {
        mgr.wait_and_resolve(0, ids, 1, slots, misses, &miss_cnt);
        CHECK(miss_cnt == 0u && slots[0] == sidx, "subsequent lookups hit exact Tier 0 slab");
        mgr.release_pins(0, ids, 1);
    }

    const auto t = mgr.telemetry();
    CHECK(t.tier0_hits == 9u, "9 Tier 0 hits recorded");
    CHECK(t.tier0_misses == 1u, "1 Tier 0 miss recorded");
    CHECK(std::fabs(t.hit_rate() - 0.9) < 1e-9, "hit_rate() == 0.90 exact");
}

// 2. Strata 2-Hit Admission Filter: one-off rare miss must NOT evict hot coding experts once pool is full;
//    second miss on a sustained expert MUST admit and evict the coldest unpinned slab!
void test_two_hit_admission_and_lfu_lru_eviction() {
    strix::ExpertMemoryConfig cfg{};
    cfg.vram_expert_budget_mb        = 1;     // 1 MiB
    cfg.total_layers                 = 1;
    cfg.experts_per_layer            = 16;
    cfg.slot_size_bytes              = 262144; // 256 KiB -> exactly 4 Tier 0 slabs!
    cfg.avail_ram_override_bytes     = 16ULL * 1024ULL * 1024ULL * 1024ULL;
    cfg.allow_host_tier0_fallback    = true;
    cfg.enable_async_prefetch        = 0;
    cfg.admission_min_hits           = 2;
    cfg.lfu_decay_tau                = 128.0;
    cfg.release_host_pages_on_upload = false;

    strix::ExpertMemoryManager mgr;
    std::string err;
    CHECK(mgr.init(cfg, nullptr, &err), "init 4-slab manager");
    CHECK(mgr.tier0_capacity() == 4u, "exact capacity == 4 slabs");

    std::vector<std::vector<uint8_t>> payloads(16, std::vector<uint8_t>(4096));
    for (uint32_t e = 0; e < 16; ++e) {
        std::fill(payloads[e].begin(), payloads[e].end(), static_cast<uint8_t>(0x10u + e));
        strix::ExpertSliceSource src{};
        src.host_ptr  = payloads[e].data();
        src.byte_size = payloads[e].size();
        CHECK(mgr.register_expert_slice(strix::ExpertKey::make(0, e), src, &err), "register slice");
    }

    // Fill all 4 slabs with experts 0, 1, 2, 3 (cold fill -> immediate admission)
    for (uint32_t e = 0; e < 4; ++e) {
        CHECK(mgr.admit_and_promote_to_tier0(strix::ExpertKey::make(0, e)) != UINT32_MAX, "cold fill 0..3");
    }
    CHECK(mgr.tier0_resident_count() == 4u, "all 4 slabs occupied");

    // Make experts 0, 1, 2 very hot (5 hits each); leave expert 3 cold (0 extra hits)
    uint32_t hot[3] = {0, 1, 2};
    uint32_t rslots[3]{}, rmiss[3]{};
    uint32_t mcnt = 0;
    for (int step = 0; step < 5; ++step) {
        mgr.wait_and_resolve(0, hot, 3, rslots, rmiss, &mcnt);
        CHECK(mcnt == 0u, "hot experts 0,1,2 hit");
        mgr.release_pins(0, hot, 3);
    }

    // One-off rare expert 9: MUST NOT evict anything on first miss!
    const uint32_t one_off = mgr.admit_and_promote_to_tier0(strix::ExpertKey::make(0, 9));
    CHECK(one_off == UINT32_MAX, "one-off rare expert blocked by 2-hit admission filter");
    CHECK(mgr.query_tier(strix::ExpertKey::make(0, 3)) == strix::ExpertResidencyTier::Tier0Device,
          "cold resident expert 3 protected from 1-off thrash");
    CHECK(mgr.telemetry().evictions == 0u, "zero evictions on 1-off miss");

    // Second miss on sustained expert 9: MUST promote and evict coldest expert 3 (not hot 0,1,2)!
    const uint32_t promoted = mgr.admit_and_promote_to_tier0(strix::ExpertKey::make(0, 9));
    CHECK(promoted != UINT32_MAX, "2nd miss on sustained expert 9 admitted");
    CHECK(mgr.query_tier(strix::ExpertKey::make(0, 9)) == strix::ExpertResidencyTier::Tier0Device,
          "expert 9 now in Tier 0");
    CHECK(mgr.query_tier(strix::ExpertKey::make(0, 3)) != strix::ExpertResidencyTier::Tier0Device,
          "coldest expert 3 was evicted");
    CHECK(mgr.query_tier(strix::ExpertKey::make(0, 0)) == strix::ExpertResidencyTier::Tier0Device &&
          mgr.query_tier(strix::ExpertKey::make(0, 1)) == strix::ExpertResidencyTier::Tier0Device &&
          mgr.query_tier(strix::ExpertKey::make(0, 2)) == strix::ExpertResidencyTier::Tier0Device,
          "hot experts 0,1,2 retained in Tier 0");
    CHECK(mgr.telemetry().evictions == 1u, "exactly 1 eviction recorded");

    // W-TinyLFU anti-thrash check: boost expert 9 too so all 4 slabs are hot (freq >= 5),
    // then a lukewarm 2-hit candidate (expert 10) must NOT evict any of the 4 hot slabs!
    uint32_t all4[4] = {0, 1, 2, 9};
    uint32_t rs4[4]{}, rm4[4]{};
    for (int step = 0; step < 5; ++step) {
        mgr.wait_and_resolve(0, all4, 4, rs4, rm4, &mcnt);
        mgr.release_pins(0, all4, 4);
    }
    CHECK(mgr.admit_and_promote_to_tier0(strix::ExpertKey::make(0, 10)) == UINT32_MAX, "1st miss on 10 blocked");
    CHECK(mgr.admit_and_promote_to_tier0(strix::ExpertKey::make(0, 10)) == UINT32_MAX, "2nd miss on 10 blocked by hotter resident slabs (W-TinyLFU)");
    CHECK(mgr.telemetry().evictions == 1u, "zero thrash evictions against hotter slabs");
}

// 3. Recency-Decay Workload Shift (Coding -> Prose):
//    Previously super-hot coding experts must decay over time so new prose experts smoothly
//    replace them without requiring a server restart!
void test_recency_decay_workload_shift() {
    strix::ExpertMemoryConfig cfg{};
    cfg.vram_expert_budget_mb        = 1;
    cfg.total_layers                 = 1;
    cfg.experts_per_layer            = 16;
    cfg.slot_size_bytes              = 262144; // 4 slabs
    cfg.avail_ram_override_bytes     = 16ULL * 1024ULL * 1024ULL * 1024ULL;
    cfg.allow_host_tier0_fallback    = true;
    cfg.enable_async_prefetch        = 0;
    cfg.admission_min_hits           = 2;
    cfg.lfu_decay_tau                = 8.0; // fast decay for deterministic test
    cfg.release_host_pages_on_upload = false;

    strix::ExpertMemoryManager mgr;
    std::string err;
    CHECK(mgr.init(cfg, nullptr, &err), "init workload shift manager");

    std::vector<uint8_t> dummy(1024, 0x5Au);
    for (uint32_t e = 0; e < 12; ++e) {
        strix::ExpertSliceSource src{};
        src.host_ptr  = dummy.data();
        src.byte_size = dummy.size();
        CHECK(mgr.register_expert_slice(strix::ExpertKey::make(0, e), src, &err), "register e");
    }

    // Phase A (Coding): fill slabs with 0,1,2,3 and hammer them 20 times
    for (uint32_t e = 0; e < 4; ++e) {
        CHECK(mgr.admit_and_promote_to_tier0(strix::ExpertKey::make(0, e)) != UINT32_MAX, "fill coding");
    }
    uint32_t coding[4] = {0, 1, 2, 3};
    uint32_t rs[4]{}, rm[4]{};
    uint32_t mc = 0;
    for (int s = 0; s < 20; ++s) {
        mgr.wait_and_resolve(0, coding, 4, rs, rm, &mc);
        mgr.release_pins(0, coding, 4);
    }

    // Phase B (Prose shift): stop touching 0,1,2,3 and repeatedly request prose experts 4,5,6,7
    uint32_t prose[4] = {4, 5, 6, 7};
    for (int s = 0; s < 40; ++s) {
        mgr.wait_and_resolve(0, prose, 4, rs, rm, &mc);
        for (uint32_t m = 0; m < mc; ++m) {
            mgr.admit_and_promote_to_tier0(strix::ExpertKey::make(0, prose[rm[m]]));
        }
        mgr.release_pins(0, prose, 4);
    }

    // After sustained prose shift, ALL 4 prose experts 4,5,6,7 must be Tier 0 hits!
    mgr.wait_and_resolve(0, prose, 4, rs, rm, &mc);
    CHECK(mc == 0u, "all 4 prose experts resident in Tier 0 after workload shift");
    mgr.release_pins(0, prose, 4);
}

// 4. MADV_DONTNEED interior-page helper safety:
//    - Must refuse non-mmap pointers (never zero heap buffers!)
//    - On Linux with real file-backed mmap, must release strictly interior pages while preserving data!
void test_madv_dontneed_safety() {
    // Non-mmap heap buffer must NEVER be zeroed or advised
    std::vector<uint8_t> heap_buf(32768, 0x7Eu);
    const size_t non_mmap_rel = strix::release_mmap_interior_pages(heap_buf.data(), heap_buf.size(), /*is_file_mmap=*/false);
    CHECK(non_mmap_rel == 0u, "non-mmap buffer returns 0 released bytes");
    CHECK(heap_buf[8192] == 0x7Eu && heap_buf[16384] == 0x7Eu, "non-mmap heap buffer untouched");

    // Tiny sub-page slice (no strictly interior whole page) returns 0
    const size_t tiny_rel = strix::release_mmap_interior_pages(heap_buf.data() + 123, 1024, /*is_file_mmap=*/true);
    CHECK(tiny_rel == 0u, "sub-page range has 0 interior pages");

#if defined(__linux__)
    const std::string tmp_path = "/tmp/strix_test_madv_slab.bin";
    {
        std::ofstream ofs(tmp_path, std::ios::binary | std::ios::trunc);
        std::vector<uint8_t> file_bytes(65536);
        for (size_t i = 0; i < file_bytes.size(); ++i) {
            file_bytes[i] = static_cast<uint8_t>((i * 131u + 17u) & 0xFFu);
        }
        ofs.write(reinterpret_cast<const char*>(file_bytes.data()), static_cast<std::streamsize>(file_bytes.size()));
    }
    const int fd = ::open(tmp_path.c_str(), O_RDONLY);
    CHECK(fd >= 0, "open temp mmap file");
    if (fd >= 0) {
        void* mapped = ::mmap(nullptr, 65536, PROT_READ, MAP_PRIVATE, fd, 0);
        CHECK(mapped != MAP_FAILED, "mmap temp file");
        if (mapped != MAP_FAILED) {
            const auto* base = static_cast<const uint8_t*>(mapped);
            // Pass unaligned slice [base + 512, base + 512 + 32768) -> should advise interior pages [4096..32768)
            const size_t advised = strix::release_mmap_interior_pages(base + 512, 32768, /*is_file_mmap=*/true);
            CHECK(advised > 0u && (advised % 4096u) == 0u, "Linux file-mmap advises whole interior pages");
            // Reading back after MADV_DONTNEED transparently reloads exact file bytes from page cache / disk!
            bool intact = true;
            for (size_t i = 0; i < 65536; ++i) {
                if (base[i] != static_cast<uint8_t>((i * 131u + 17u) & 0xFFu)) {
                    intact = false;
                    break;
                }
            }
            CHECK(intact, "file-backed mmap bytes remain 100% intact after MADV_DONTNEED");
            ::munmap(mapped, 65536);
        }
        ::close(fd);
    }
    std::error_code ec;
    std::filesystem::remove(tmp_path, ec);
#endif
}

// 5. Fate Shallow-Favoring Slab Retention & Thrash-Proof Speculative Prefetch:
//    - Equal-frequency shallow layer (L=0) MUST survive eviction while deep layer (L=31) is evicted
//      when shallow_retention_bias > 0 (since Fate cross-layer prefetch hides deep misses better!).
//    - prefetch_experts_speculative MUST fill free slabs immediately, block 1-off thrash when full,
//      and track Fate recall / prefetch telemetry cleanly.
void test_fate_shallow_retention_and_speculative_prefetch() {
    strix::ExpertMemoryConfig cfg{};
    cfg.vram_expert_budget_mb        = 1;
    cfg.total_layers                 = 32;
    cfg.experts_per_layer            = 8;
    cfg.slot_size_bytes              = 262144; // 4 slabs total
    cfg.avail_ram_override_bytes     = 16ULL * 1024ULL * 1024ULL * 1024ULL;
    cfg.allow_host_tier0_fallback    = true;
    cfg.enable_async_prefetch        = 0;
    cfg.admission_min_hits           = 2;
    cfg.lfu_decay_tau                = 128.0;
    cfg.shallow_retention_bias       = 0.35;
    cfg.release_host_pages_on_upload = false;

    strix::ExpertMemoryManager mgr;
    std::string err;
    CHECK(mgr.init(cfg, nullptr, &err), "init Fate shallow-retention manager");
    CHECK(mgr.tier0_capacity() == 4u, "exact capacity == 4 slabs");

    std::vector<uint8_t> dummy(1024, 0x33u);
    for (uint32_t l : {0u, 1u, 15u, 31u}) {
        for (uint32_t e = 0; e < 4; ++e) {
            strix::ExpertSliceSource src{};
            src.host_ptr  = dummy.data();
            src.byte_size = dummy.size();
            CHECK(mgr.register_expert_slice(strix::ExpertKey::make(l, e), src, &err), "register Fate slice");
        }
    }

    // Speculatively prefetch 2 shallow (L=0) and 2 deep (L=31) experts into the 4 free slabs
    const uint32_t e01[2] = {0, 1};
    CHECK(mgr.prefetch_experts_speculative(0u, e01, 2, true) == 2u, "speculative prefetch fills 2 shallow free slabs");
    CHECK(mgr.prefetch_experts_speculative(31u, e01, 2, true) == 2u, "speculative prefetch fills 2 deep free slabs");
    CHECK(mgr.tier0_resident_count() == 4u, "all 4 slabs populated by Fate prefetch");

    // Touch both shallow L=0 and deep L=31 equally (same step, same frequency!)
    uint32_t rs[2]{}, rm[2]{};
    uint32_t mc = 0;
    mgr.wait_and_resolve(0u, e01, 2, rs, rm, &mc);
    CHECK(mc == 0u, "shallow prefetched experts hit Tier 0");
    mgr.release_pins(0u, e01, 2);
    mgr.wait_and_resolve(31u, e01, 2, rs, rm, &mc);
    CHECK(mc == 0u, "deep prefetched experts hit Tier 0");
    mgr.release_pins(31u, e01, 2);

    // Thrash-proof check: a 1-off speculative guess for (L=15, e=2) MUST NOT evict when pool is full
    const uint32_t guess[1] = {2};
    CHECK(mgr.prefetch_experts_speculative(15u, guess, 1, true) == 0u, "1-off speculative guess blocked when pool full");
    CHECK(mgr.telemetry().evictions == 0u, "zero thrash evictions from 1-off speculative guess");

    // Promote a hotter expert (L=1, e=3) via 3 misses -> must evict a DEEP (L=31) slab, NOT shallow (L=0)!
    CHECK(mgr.admit_and_promote_to_tier0(strix::ExpertKey::make(1u, 3u)) == UINT32_MAX, "1st miss blocked");
    CHECK(mgr.admit_and_promote_to_tier0(strix::ExpertKey::make(1u, 3u)) == UINT32_MAX, "2nd miss blocked by hotter slabs");
    const uint32_t slot_new = mgr.admit_and_promote_to_tier0(strix::ExpertKey::make(1u, 3u));
    CHECK(slot_new != UINT32_MAX, "3rd miss on shallow L=1 expert promotes");
    CHECK(mgr.query_tier(strix::ExpertKey::make(0u, 0u)) == strix::ExpertResidencyTier::Tier0Device &&
          mgr.query_tier(strix::ExpertKey::make(0u, 1u)) == strix::ExpertResidencyTier::Tier0Device,
          "shallow L=0 experts protected by shallow_retention_bias");
    const bool deep_evicted =
        (mgr.query_tier(strix::ExpertKey::make(31u, 0u)) != strix::ExpertResidencyTier::Tier0Device) ||
        (mgr.query_tier(strix::ExpertKey::make(31u, 1u)) != strix::ExpertResidencyTier::Tier0Device);
    CHECK(deep_evicted, "deep L=31 expert selected as victim over equal-frequency shallow L=0 experts");

    // Verify Fate recall & prefetch telemetry accounting
    mgr.record_fate_prediction_accuracy(6u, 8u);
    mgr.record_fate_prefetch_hit(4u);
    const auto t = mgr.telemetry();
    CHECK(t.fate_prefetches_issued == 4u, "4 Fate prefetches issued recorded");
    CHECK(t.fate_prefetch_hits == 4u, "4 Fate prefetch hits recorded");
    CHECK(std::fabs(t.fate_recall() - 0.75) < 1e-9, "fate_recall() == 0.75 exact");
}

// Helper: deterministic orthogonal matrix of size N x N via Givens rotations (P^T P == I)
std::vector<float> make_orthogonal_matrix(uint32_t n, float seed_angle) {
    std::vector<float> p(static_cast<size_t>(n) * n, 0.0f);
    for (uint32_t i = 0; i < n; ++i) p[static_cast<size_t>(i) * n + i] = 1.0f;
    for (uint32_t sweep = 0; sweep < 3u; ++sweep) {
        for (uint32_t i = 0; i + 1u < n; ++i) {
            const uint32_t j = (i + 1u + sweep) % n;
            if (i == j) continue;
            const float theta = seed_angle + 0.173f * static_cast<float>(i + 1u) + 0.311f * static_cast<float>(sweep + 1u);
            const float c = std::cos(theta);
            const float s = std::sin(theta);
            for (uint32_t col = 0; col < n; ++col) {
                const float ai = p[static_cast<size_t>(i) * n + col];
                const float aj = p[static_cast<size_t>(j) * n + col];
                p[static_cast<size_t>(i) * n + col] = c * ai - s * aj;
                p[static_cast<size_t>(j) * n + col] = s * ai + c * aj;
            }
        }
    }
    return p;
}

// 6. FlatQuant Kronecker (P_L (x) P_R) Rotation, GGUF Metadata Contract, & Mixed-Bit STRIXE2 Cold Slabs
void test_flatquant_kronecker_and_strixe2_cold_slabs() {
    // 6a. Exact orthogonal Kronecker round-trip + weight-absorption invariance
    constexpr uint32_t M = 16u, N = 32u, D = M * N, OUT_R = 8u;
    const auto pl = make_orthogonal_matrix(M, 0.42f);
    const auto pr = make_orthogonal_matrix(N, 0.91f);

    std::vector<float> x(D);
    for (uint32_t i = 0; i < D; ++i) {
        x[i] = std::sin(static_cast<float>(i) * 0.11f + 0.3f) * 0.5f;
    }
    // Inject heavy activation outlier channels (the exact regime FlatQuant flattens!)
    x[17] = 18.5f;
    x[211] = -22.0f;

    std::vector<float> x_rot(D, 0.0f), x_rec(D, 0.0f);
    strix::flatquant_kronecker_apply_cpu(x.data(), pl.data(), pr.data(), M, N, x_rot.data(), /*inverse=*/false);
    strix::flatquant_kronecker_apply_cpu(x_rot.data(), pl.data(), pr.data(), M, N, x_rec.data(), /*inverse=*/true);

    float max_rt = 0.0f;
    for (uint32_t i = 0; i < D; ++i) max_rt = std::max(max_rt, std::fabs(x_rec[i] - x[i]));
    CHECK(max_rt < 1e-5f, "FlatQuant Kronecker inv(fwd(x)) round-trip exact (<1e-5)");

    // In-place safety (y == x)
    std::vector<float> x_inplace = x;
    strix::flatquant_kronecker_apply_cpu(x_inplace.data(), pl.data(), pr.data(), M, N, x_inplace.data(), /*inverse=*/false);
    float max_ip = 0.0f;
    for (uint32_t i = 0; i < D; ++i) max_ip = std::max(max_ip, std::fabs(x_inplace[i] - x_rot[i]));
    CHECK(max_ip < 1e-6f, "FlatQuant Kronecker in-place rotation matches out-of-place");

    // Weight absorption invariance: W_rot * (P x) == W * x
    std::vector<float> w(OUT_R * D), w_rot(OUT_R * D);
    for (size_t i = 0; i < w.size(); ++i) w[i] = std::cos(static_cast<float>(i) * 0.07f - 0.2f) * 0.25f;
    strix::flatquant_kronecker_absorb_weight_cpu(w.data(), pl.data(), pr.data(), OUT_R, M, N, w_rot.data());

    float max_inv = 0.0f;
    for (uint32_t r = 0; r < OUT_R; ++r) {
        double ref_dot = 0.0, rot_dot = 0.0;
        for (uint32_t c = 0; c < D; ++c) {
            ref_dot += static_cast<double>(w[r * D + c]) * x[c];
            rot_dot += static_cast<double>(w_rot[r * D + c]) * x_rot[c];
        }
        max_inv = std::max(max_inv, static_cast<float>(std::fabs(ref_dot - rot_dot)));
    }
    CHECK(max_inv < 1e-4f, "FlatQuant Kronecker W_rot*(P x) == W*x orthogonal invariance exact");

    // 6b. Frozen v1 flatquant.kronecker.* GGUF metadata parser test
    {
        auto append_u32 = [](std::vector<uint8_t>& b, uint32_t v) {
            uint8_t tmp[4]; std::memcpy(tmp, &v, 4); b.insert(b.end(), tmp, tmp + 4);
        };
        auto append_u64 = [](std::vector<uint8_t>& b, uint64_t v) {
            uint8_t tmp[8]; std::memcpy(tmp, &v, 8); b.insert(b.end(), tmp, tmp + 8);
        };
        auto append_str = [&](std::vector<uint8_t>& b, const std::string& s) {
            append_u64(b, s.size()); b.insert(b.end(), s.begin(), s.end());
        };
        std::vector<uint8_t> gbuf;
        gbuf.insert(gbuf.end(), {'G', 'G', 'U', 'F'});
        append_u32(gbuf, 3u);
        append_u64(gbuf, 0u); // 0 tensors
        append_u64(gbuf, 4u); // 4 KVs
        auto kv_u32 = [&](const std::string& k, uint32_t v) { append_str(gbuf, k); append_u32(gbuf, 4u); append_u32(gbuf, v); };
        auto kv_str = [&](const std::string& k, const std::string& v) { append_str(gbuf, k); append_u32(gbuf, 8u); append_str(gbuf, v); };
        kv_u32("flatquant.kronecker.version", 1u);
        kv_str("flatquant.kronecker.transform", "orthogonal-kronecker-pl-pr");
        kv_u32("flatquant.kronecker.kron_m", 32u);
        kv_u32("flatquant.kronecker.kron_n", 64u);
        while ((gbuf.size() % 32u) != 0u) gbuf.push_back(0u);

        strix::GgufArchive ar;
        std::string err;
        CHECK(ar.open_buffer(gbuf.data(), gbuf.size(), &err), "open synthetic flatquant GGUF");
        strix::FlatQuantKroneckerConfig fcfg{};
        CHECK(strix::parse_flatquant_kronecker_metadata(ar, 2048u, fcfg, &err), "parse_flatquant_kronecker_metadata succeeds for 32x64=2048");
        CHECK(fcfg.valid() && fcfg.kron_m == 32u && fcfg.kron_n == 64u && fcfg.dim() == 2048u, "parsed FlatQuant dims match");
        strix::FlatQuantKroneckerConfig bad{};
        CHECK(!strix::parse_flatquant_kronecker_metadata(ar, 4096u, bad, &err), "mismatched hidden_size rejected");
    }

    // 6c. STRIXE2 v2 Cold-Expert Header + Inline expert_id_map + Mixed-Bit ExpertMemoryManager Slabs
    {
        constexpr uint32_t kDim = 128u, kInter = 64u, kLayer = 2u;
        const size_t raw_stride = strix::htq2_soa_expert_stride_bytes(kDim, kInter);
        const size_t aligned_stride = (raw_stride + 4095u) & ~size_t(4095u); // 4096-aligned
        const uint32_t cold_ids[4] = {3u, 7u, 11u, 15u};

        strix::StrixExpertFileHeader hdr{};
        std::memcpy(hdr.magic, strix::kStrixeMagicV2, 8);
        hdr.version             = 2u;
        hdr.layer_id            = kLayer;
        hdr.dim                 = kDim;
        hdr.inter_dim           = kInter;
        hdr.n_total_experts     = 16u;
        hdr.n_hot_experts       = 12u;
        hdr.n_cold_experts      = 4u;
        hdr.expert_stride_bytes = static_cast<uint32_t>(aligned_stride);
        hdr.hot_data_offset     = 0u;
        hdr.cold_data_offset    = strix::kStrixeHeaderPageBytes;
        hdr.reserved            = strix::kStrixeFlagFlatQuantAbsorbed;

        uint8_t hdr_page[strix::kStrixeHeaderPageBytes]{};
        std::string err;
        CHECK(strix::write_strixe2_header_page(hdr, cold_ids, 4u, hdr_page, &err), "write_strixe2_header_page succeeds");

        strix::Strixe2HeaderInfo parsed{};
        CHECK(strix::parse_strixe2_header(hdr_page, sizeof(hdr_page), parsed, &err), "parse_strixe2_header succeeds");
        CHECK(parsed.is_v2_soa && parsed.has_expert_id_map && parsed.flatquant_absorbed, "STRIXE2 v2 flags parsed");
        CHECK(parsed.cold_expert_ids.size() == 4u &&
              parsed.cold_expert_ids[0] == 3u && parsed.cold_expert_ids[1] == 7u &&
              parsed.cold_expert_ids[2] == 11u && parsed.cold_expert_ids[3] == 15u,
              "STRIXE2 inline expert_id_map round-trips exact IDs");

        // Encode 4 deterministic HTQ2 SoA cold experts and write to temp .strixe2 file
        const std::string strixe2_path =
            (std::filesystem::temp_directory_path() / "strix_test_cold_l2.strixe2").string();
        std::vector<std::vector<uint8_t>> expected_blobs(4, std::vector<uint8_t>(aligned_stride, 0u));
        std::vector<float> test_x(kDim), test_x_wht(kDim);
        for (uint32_t i = 0; i < kDim; ++i) test_x[i] = std::sin(static_cast<float>(i) * 0.21f + 0.1f);
        strix::wht64_vector(test_x.data(), test_x_wht.data(), kDim);

        float expected_gate_row0_dot = 0.0f;
        {
            std::ofstream ofs(strixe2_path, std::ios::binary | std::ios::trunc);
            CHECK(static_cast<bool>(ofs), "open temp .strixe2 file for writing");
            ofs.write(reinterpret_cast<const char*>(hdr_page), sizeof(hdr_page));
            for (uint32_t c = 0; c < 4u; ++c) {
                uint8_t* blob = expected_blobs[c].data();
                const size_t gate_q2_sz = strix::htq2_soa_q2_bytes(kInter, kDim);
                uint8_t* q2_base = blob;
                auto* sc_base = reinterpret_cast<uint16_t*>(blob + gate_q2_sz);
                std::vector<float> row_f(kDim);
                for (uint32_t r = 0; r < kInter; ++r) {
                    for (uint32_t j = 0; j < kDim; ++j) {
                        row_f[j] = std::cos(static_cast<float>(c * 1000u + r * kDim + j) * 0.09f) * 0.3f;
                    }
                    strix::encode_htq2_soa_row(row_f.data(), kDim,
                                               q2_base + static_cast<size_t>(r) * (kDim / 4u),
                                               sc_base + static_cast<size_t>(r) * (kDim / 64u));
                }
                if (c == 1u) { // cold_ids[1] == 7
                    expected_gate_row0_dot = strix::decode_htq2_soa_dot_f32(q2_base, sc_base, test_x_wht.data(), kDim);
                }
                ofs.write(reinterpret_cast<const char*>(blob), static_cast<std::streamsize>(aligned_stride));
            }
        }

        // Initialize ExpertMemoryManager with 3 Tier 0 slabs (sized >= hot native & cold HTQ2)
        strix::ExpertMemoryConfig cfg{};
        cfg.vram_expert_budget_mb        = 1;
        cfg.total_layers                 = 4;
        cfg.experts_per_layer            = 16;
        cfg.slot_size_bytes              = 349440; // 256B-aligned: 3 * 349440 = 1,048,320 <= 1 MiB -> exact 3 slabs
        cfg.avail_ram_override_bytes     = 16ULL * 1024ULL * 1024ULL * 1024ULL;
        cfg.allow_host_tier0_fallback    = true;
        cfg.enable_async_prefetch        = 0;
        cfg.admission_min_hits           = 1;
        cfg.release_host_pages_on_upload = false;

        strix::ExpertMemoryManager mgr;
        CHECK(mgr.init(cfg, nullptr, &err), "init mixed-bit ExpertMemoryManager");
        CHECK(mgr.tier0_capacity() == 3u, "exact capacity == 3 mixed-bit slabs");

        // Register 3 hot native GGUF experts (aux_tag == NativeGguf == 0)
        std::vector<uint8_t> hot_buf(aligned_stride * 2u, 0xCCu);
        for (uint32_t e : {0u, 1u, 2u}) {
            strix::ExpertSliceSource hsrc{};
            hsrc.host_ptr  = hot_buf.data();
            hsrc.byte_size = hot_buf.size();
            hsrc.aux_tag   = static_cast<uint64_t>(strix::ExpertSlabQuantTag::NativeGguf);
            CHECK(mgr.register_expert_slice(strix::ExpertKey::make(kLayer, e), hsrc, &err), "register hot native expert");
        }

        // Register STRIXE2 cold layer sidecar (aux_tag == Strixe2Htq2 == 1)
        uint32_t reg_cnt = 0u;
        bool fq_absorbed = false;
        CHECK(mgr.register_strixe2_cold_layer(strixe2_path, UINT32_MAX, &reg_cnt, &fq_absorbed, &err),
              "register_strixe2_cold_layer succeeds");
        CHECK(reg_cnt == 4u && fq_absorbed, "4 STRIXE2 cold experts registered with flatquant_absorbed=true");
        CHECK(mgr.telemetry().strixe2_cold_registered == 4u, "telemetry records 4 STRIXE2 cold registrations");
        CHECK(mgr.get_expert_aux_tag(strix::ExpertKey::make(kLayer, 0u)) == static_cast<uint64_t>(strix::ExpertSlabQuantTag::NativeGguf),
              "hot expert 0 tagged NativeGguf");
        CHECK(mgr.get_expert_aux_tag(strix::ExpertKey::make(kLayer, 7u)) == static_cast<uint64_t>(strix::ExpertSlabQuantTag::Strixe2Htq2),
              "cold expert 7 tagged Strixe2Htq2");

        // Promote 1 hot native (e=0) + 2 cold HTQ2 (e=3, e=7) into the 3 Tier 0 slabs
        const uint32_t s_hot   = mgr.promote_to_tier0(strix::ExpertKey::make(kLayer, 0u));
        const uint32_t s_cold3 = mgr.promote_to_tier0(strix::ExpertKey::make(kLayer, 3u));
        const uint32_t s_cold7 = mgr.promote_to_tier0(strix::ExpertKey::make(kLayer, 7u));
        CHECK(s_hot != UINT32_MAX && s_cold3 != UINT32_MAX && s_cold7 != UINT32_MAX, "mixed-bit promotion of hot + 2 cold HTQ2 slabs");
        CHECK(mgr.slot_aux_tag(s_hot) == static_cast<uint64_t>(strix::ExpertSlabQuantTag::NativeGguf), "hot slab aux_tag == NativeGguf");
        CHECK(mgr.slot_aux_tag(s_cold3) == static_cast<uint64_t>(strix::ExpertSlabQuantTag::Strixe2Htq2), "cold3 slab aux_tag == Strixe2Htq2");
        CHECK(mgr.slot_aux_tag(s_cold7) == static_cast<uint64_t>(strix::ExpertSlabQuantTag::Strixe2Htq2), "cold7 slab aux_tag == Strixe2Htq2");
        CHECK(mgr.telemetry().mixed_bit_htq2_slabs == 2u, "live mixed_bit_htq2_slabs gauge == 2");

        // Verify byte-exact HTQ2 payload in Tier 0 slab for cold expert 7 and exact dot decode!
        const auto* slab7 = static_cast<const uint8_t*>(mgr.slot_host_ptr(s_cold7));
        CHECK(slab7 != nullptr && std::memcmp(slab7, expected_blobs[1].data(), aligned_stride) == 0,
              "Tier 0 STRIXE2 cold slab bytes match file payload bit-for-bit");
        if (slab7) {
            const size_t gate_q2_sz = strix::htq2_soa_q2_bytes(kInter, kDim);
            const float got_dot = strix::decode_htq2_soa_dot_f32(
                slab7, reinterpret_cast<const uint16_t*>(slab7 + gate_q2_sz), test_x_wht.data(), kDim);
            CHECK(std::fabs(got_dot - expected_gate_row0_dot) < 1e-6f, "HTQ2 dot from Tier 0 mixed-bit slab matches bit-exact");
        }

        // Touch hot e=0 and cold e=3 so cold e=7 is coldest, then promote hot e=1 -> evicts cold e=7 -> gauge drops to 1!
        uint32_t touch[2] = {0u, 3u};
        uint32_t rs[2]{}, rm[2]{};
        uint32_t mc = 0;
        mgr.wait_and_resolve(kLayer, touch, 2, rs, rm, &mc);
        mgr.release_pins(kLayer, touch, 2);
        const uint32_t s_hot1 = mgr.promote_to_tier0(strix::ExpertKey::make(kLayer, 1u));
        CHECK(s_hot1 != UINT32_MAX, "hot e=1 promotion evicts coldest HTQ2 slab");
        CHECK(mgr.telemetry().mixed_bit_htq2_slabs == 1u, "live mixed_bit_htq2_slabs gauge decrements to 1 on HTQ2 eviction");

        mgr.shutdown();
        CHECK(mgr.telemetry().mixed_bit_htq2_slabs == 0u, "shutdown resets mixed_bit_htq2_slabs gauge to 0");
        std::error_code ec;
        std::filesystem::remove(strixe2_path, ec);
    }

    // 6d. Optional real-artifact verification against staged Colab OLMoE-1B-7B STRIXE2 files (when present)
    {
        const std::filesystem::path staged_dir = "/home/ian/models/colab_staging/olmoe_1b_7b_fq_htq2";
        const std::filesystem::path l0_file = staged_dir / "layer_00_cold.strixe";
        std::error_code ec;
        if (std::filesystem::exists(l0_file, ec) && !ec) {
            strix::ExpertMemoryConfig rcfg{};
            rcfg.vram_expert_budget_mb        = 32; // 32 MiB -> ~18 slabs of 1.77 MiB
            rcfg.total_layers                 = 16;
            rcfg.experts_per_layer            = 64;
            rcfg.slot_size_bytes              = 2097152; // 2 MiB >= 1,769,472 B
            rcfg.avail_ram_override_bytes     = 32ULL * 1024ULL * 1024ULL * 1024ULL;
            rcfg.allow_host_tier0_fallback    = true;
            rcfg.enable_async_prefetch        = 0;
            rcfg.admission_min_hits           = 1;
            rcfg.release_host_pages_on_upload = false;

            strix::ExpertMemoryManager rmgr;
            std::string rerr;
            CHECK(rmgr.init(rcfg, nullptr, &rerr), "init real-artifact OLMoE STRIXE2 manager");
            uint32_t total_cold = 0u;
            uint32_t first_cold_eid = UINT32_MAX;
            for (uint32_t l = 0u; l < 16u; ++l) {
                char fname[64];
                std::snprintf(fname, sizeof(fname), "layer_%02u_cold.strixe", l);
                const std::string p = (staged_dir / fname).string();
                uint32_t cnt = 0u;
                bool fq_abs = false;
                CHECK(rmgr.register_strixe2_cold_layer(p, UINT32_MAX, &cnt, &fq_abs, &rerr),
                      ("register real OLMoE " + std::string(fname)).c_str());
                CHECK(cnt == 38u && fq_abs, "real OLMoE layer has 38 cold HTQ2 experts with flatquant_absorbed=true");
                total_cold += cnt;
                if (l == 0u) {
                    for (uint32_t e = 0u; e < 64u; ++e) {
                        if (rmgr.get_expert_aux_tag(strix::ExpertKey::make(0u, e)) ==
                            static_cast<uint64_t>(strix::ExpertSlabQuantTag::Strixe2Htq2)) {
                            first_cold_eid = e;
                            break;
                        }
                    }
                }
            }
            CHECK(total_cold == 608u && rmgr.telemetry().strixe2_cold_registered == 608u,
                  "all 16 real OLMoE layers (608 cold experts) registered via STRIXE2 contract");
            CHECK(first_cold_eid < 64u, "found real L00 cold expert ID");
            if (first_cold_eid < 64u) {
                const uint32_t sidx = rmgr.promote_to_tier0(strix::ExpertKey::make(0u, first_cold_eid));
                CHECK(sidx != UINT32_MAX, "promote real OLMoE L00 cold expert to Tier 0 slab");
                CHECK(rmgr.slot_aux_tag(sidx) == static_cast<uint64_t>(strix::ExpertSlabQuantTag::Strixe2Htq2),
                      "real OLMoE Tier 0 slab tagged Strixe2Htq2");
                CHECK(rmgr.telemetry().mixed_bit_htq2_slabs == 1u, "real OLMoE mixed_bit_htq2_slabs == 1");
                const auto* slab_ptr = static_cast<const uint8_t*>(rmgr.slot_host_ptr(sidx));
                if (slab_ptr) {
                    // OLMoE-1B-7B: dim=2048, inter_dim=1024 -> decode gate row 0 against WHT-rotated unit vector
                    std::vector<float> xv(2048, 0.0f), xw(2048, 0.0f);
                    for (size_t i = 0; i < 2048; ++i) xv[i] = std::sin(static_cast<float>(i) * 0.03f) * 0.1f;
                    strix::wht64_vector(xv.data(), xw.data(), 2048);
                    const size_t gate_q2 = strix::htq2_soa_q2_bytes(1024u, 2048u);
                    const float d0 = strix::decode_htq2_soa_dot_f32(
                        slab_ptr, reinterpret_cast<const uint16_t*>(slab_ptr + gate_q2), xw.data(), 2048u);
                    CHECK(std::isfinite(d0), "real OLMoE L00 cold HTQ2 dot product is finite");
                    std::printf("[REAL-STRIXE2] OLMoE-1B-7B 16 layers / %u cold experts loaded | L00 e=%u gate[0] dot=%.6f\n",
                                total_cold, first_cold_eid, d0);
                }
            }
            rmgr.shutdown();
        }
    }
}

// 6e. FlatQuant Kronecker safetensors loader (valid F32/F16/BF16, corrupt/truncated fail-safe, & real Colab artifacts)
void test_flatquant_safetensors_loader() {
    auto write_safetensors = [](const std::string& path,
                                const std::string& json_hdr,
                                const std::vector<uint8_t>& payload) {
        std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
        const uint64_t hlen = static_cast<uint64_t>(json_hdr.size());
        ofs.write(reinterpret_cast<const char*>(&hlen), sizeof(hlen));
        ofs.write(json_hdr.data(), static_cast<std::streamsize>(json_hdr.size()));
        if (!payload.empty()) {
            ofs.write(reinterpret_cast<const char*>(payload.data()), static_cast<std::streamsize>(payload.size()));
        }
    };

    const auto tmp_dir = std::filesystem::temp_directory_path();
    const std::string valid_sf = (tmp_dir / "strix_test_fq_valid.safetensors").string();
    const std::string bad_sf   = (tmp_dir / "strix_test_fq_bad.safetensors").string();

    // Build synthetic safetensors with blk.0 (F32, 4x8=32) and blk.1 (F16 pl, BF16 pr, 4x8=32) + global (F32, 4x8=32)
    const auto pl0 = make_orthogonal_matrix(4u, 0.25f);
    const auto pr0 = make_orthogonal_matrix(8u, 0.71f);
    const auto pl1 = make_orthogonal_matrix(4u, 0.55f);
    const auto pr1 = make_orthogonal_matrix(8u, 1.13f);

    std::vector<uint8_t> payload;
    auto append_bytes = [&](const void* src, size_t n) -> std::pair<size_t, size_t> {
        const size_t s = payload.size();
        payload.resize(s + n);
        std::memcpy(payload.data() + s, src, n);
        return {s, payload.size()};
    };
    const auto o_pl0 = append_bytes(pl0.data(), pl0.size() * sizeof(float));
    const auto o_pr0 = append_bytes(pr0.data(), pr0.size() * sizeof(float));
    std::vector<uint16_t> pl1_f16(pl1.size());
    for (size_t i = 0; i < pl1.size(); ++i) pl1_f16[i] = strix::f32_to_fp16(pl1[i]);
    const auto o_pl1 = append_bytes(pl1_f16.data(), pl1_f16.size() * sizeof(uint16_t));
    std::vector<uint16_t> pr1_bf16(pr1.size());
    for (size_t i = 0; i < pr1.size(); ++i) {
        uint32_t bits = 0u;
        std::memcpy(&bits, &pr1[i], 4u);
        pr1_bf16[i] = static_cast<uint16_t>(bits >> 16);
    }
    const auto o_pr1 = append_bytes(pr1_bf16.data(), pr1_bf16.size() * sizeof(uint16_t));
    const auto o_gpl = append_bytes(pl0.data(), pl0.size() * sizeof(float));
    const auto o_gpr = append_bytes(pr0.data(), pr0.size() * sizeof(float));

    auto off_str = [](std::pair<size_t, size_t> o) {
        return "[" + std::to_string(o.first) + "," + std::to_string(o.second) + "]";
    };
    const std::string hdr =
        std::string("{\"__metadata__\":{\"contract\":\"v1_304\"},") +
        "\"blk.0.flatquant_ffn_pl.weight\":{\"dtype\":\"F32\",\"shape\":[4,4],\"data_offsets\":" + off_str(o_pl0) + "}," +
        "\"blk.0.flatquant_ffn_pr.weight\":{\"dtype\":\"F32\",\"shape\":[8,8],\"data_offsets\":" + off_str(o_pr0) + "}," +
        "\"blk.1.flatquant_ffn_pl.weight\":{\"dtype\":\"F16\",\"shape\":[4,4],\"data_offsets\":" + off_str(o_pl1) + "}," +
        "\"blk.1.flatquant_ffn_pr.weight\":{\"dtype\":\"BF16\",\"shape\":[8,8],\"data_offsets\":" + off_str(o_pr1) + "}," +
        "\"flatquant.pl.weight\":{\"dtype\":\"F32\",\"shape\":[4,4],\"data_offsets\":" + off_str(o_gpl) + "}," +
        "\"flatquant.pr.weight\":{\"dtype\":\"F32\",\"shape\":[8,8],\"data_offsets\":" + off_str(o_gpr) + "}}";
    write_safetensors(valid_sf, hdr, payload);

    strix::FlatQuantFactorSet fset{};
    std::string err;
    CHECK(strix::load_flatquant_factors_safetensors(valid_sf, 32u, fset, &err),
          ("load valid FlatQuant safetensors: " + err).c_str());
    CHECK(fset.for_layer(0u) != nullptr && fset.for_layer(0u)->kron_m == 4u && fset.for_layer(0u)->kron_n == 8u,
          "blk.0 F32 FlatQuant factors loaded");
    CHECK(fset.for_layer(1u) != nullptr && fset.for_layer(1u)->kron_m == 4u && fset.for_layer(1u)->kron_n == 8u,
          "blk.1 F16/BF16 FlatQuant factors loaded");
    CHECK(fset.for_layer(99u) == &fset.global, "missing layer falls back to global FlatQuant factors");
    if (fset.for_layer(0u)) {
        float max_d = 0.0f;
        for (size_t i = 0; i < pl0.size(); ++i) max_d = std::max(max_d, std::fabs(fset.for_layer(0u)->p_l[i] - pl0[i]));
        CHECK(max_d == 0.0f, "F32 P_L round-trip bit-exact");
    }
    if (fset.for_layer(1u)) {
        float max_f16 = 0.0f, max_bf16 = 0.0f;
        for (size_t i = 0; i < pl1.size(); ++i) max_f16 = std::max(max_f16, std::fabs(fset.for_layer(1u)->p_l[i] - pl1[i]));
        for (size_t i = 0; i < pr1.size(); ++i) max_bf16 = std::max(max_bf16, std::fabs(fset.for_layer(1u)->p_r[i] - pr1[i]));
        CHECK(max_f16 < 2e-3f && max_bf16 < 2e-2f, "F16/BF16 FlatQuant factors decoded accurately");
    }

    // Mismatched hidden_size rejected
    strix::FlatQuantFactorSet bad_set{};
    CHECK(!strix::load_flatquant_factors_safetensors(valid_sf, 64u, bad_set, &err),
          "mismatched expected_hidden_size rejected");

    // Truncated payload rejected safely
    std::vector<uint8_t> trunc_payload(payload.begin(), payload.begin() + 16);
    write_safetensors(bad_sf, hdr, trunc_payload);
    CHECK(!strix::load_flatquant_factors_safetensors(bad_sf, 32u, bad_set, &err),
          "truncated safetensors payload rejected");

    std::error_code ec;
    std::filesystem::remove(valid_sf, ec);
    std::filesystem::remove(bad_sf, ec);

    // Optional real-artifact check against staged Colab Qwen3-Coder-30B-A3B FlatQuant factors (when present)
    const std::filesystem::path qwen_sf = "/home/ian/models/colab_staging/qwen3_coder_30b_fq_htq2/flatquant_factors.safetensors";
    if (std::filesystem::exists(qwen_sf, ec) && !ec) {
        strix::FlatQuantFactorSet real_fq{};
        std::string rerr;
        CHECK(strix::load_flatquant_factors_safetensors(qwen_sf.string(), 2048u, real_fq, &rerr),
              ("load real Colab Qwen3-Coder-30B flatquant_factors.safetensors: " + rerr).c_str());
        CHECK(real_fq.layers.size() >= 48u && real_fq.for_layer(0u) != nullptr && real_fq.for_layer(47u) != nullptr,
              "real Colab Qwen3-Coder-30B has 48 layers of FlatQuant 32x64 factors");
        if (real_fq.for_layer(0u)) {
            CHECK(real_fq.for_layer(0u)->kron_m == 32u && real_fq.for_layer(0u)->kron_n == 64u,
                  "real Colab Qwen3-Coder-30B blk.0 factors are 32x64");
            // Verify P_L orthogonality (P_L^T P_L == I)
            const auto& pl = real_fq.for_layer(0u)->p_l;
            float max_orth = 0.0f;
            for (uint32_t i = 0; i < 32u; ++i) {
                for (uint32_t j = 0; j < 32u; ++j) {
                    float dot = 0.0f;
                    for (uint32_t k = 0; k < 32u; ++k) dot += pl[k * 32u + i] * pl[k * 32u + j];
                    max_orth = std::max(max_orth, std::fabs(dot - (i == j ? 1.0f : 0.0f)));
                }
            }
            CHECK(max_orth < 1e-4f, "real Colab Qwen3-Coder-30B blk.0 P_L is orthogonal (<1e-4)");
            std::printf("[REAL-FLATQUANT] Qwen3-Coder-30B-A3B %zu layers loaded (32x64, L0 P_L orth err=%.3e)\n",
                        real_fq.layers.size(), max_orth);
        }
    }
}

#if STRIX_HAS_VULKAN
// 7. FlatQuant Kronecker Vulkan GPU Parity (shaders/flatquant_kronecker.spv vs CPU reference)
void test_flatquant_kronecker_vulkan_gpu_parity() {
    strix::VkRuntime rt;
    std::string err;
    if (!rt.init(0, &err)) {
        std::printf("[SKIP] No Vulkan GPU ICD available for FlatQuant Kronecker GPU parity (%s)\n", err.c_str());
        return;
    }

    const std::string spv_path = std::string(STRIX_DEFAULT_SHADER_DIR) + "/flatquant_kronecker.spv";
    const uint32_t sg = rt.caps().has_subgroup_size_ctrl ? 32u : 0u;
    auto pipe = rt.create_pipeline_from_file(spv_path, sizeof(strix::PcFlatQuantKronecker), sg, {}, &err);
    CHECK(pipe.valid(), ("load flatquant_kronecker.spv: " + err).c_str());
    if (!pipe.valid()) {
        rt.destroy();
        return;
    }

    // Real LLM hidden size: D = 32 * 64 = 2048, batch B = 4
    constexpr uint32_t B = 4u, M = 32u, N = 64u, D = M * N;
    const auto pl = make_orthogonal_matrix(M, 0.37f);
    const auto pr = make_orthogonal_matrix(N, 0.83f);

    std::vector<float> x_in(B * D), y_ref_fwd(B * D), y_ref_inv(B * D);
    for (uint32_t i = 0; i < B * D; ++i) {
        x_in[i] = std::sin(static_cast<float>(i) * 0.053f + 0.17f) * 0.8f;
    }
    x_in[42] = 24.0f;
    x_in[D + 1001] = -19.5f;

    for (uint32_t b = 0; b < B; ++b) {
        strix::flatquant_kronecker_apply_cpu(x_in.data() + b * D, pl.data(), pr.data(), M, N,
                                             y_ref_fwd.data() + b * D, /*inverse=*/false);
        strix::flatquant_kronecker_apply_cpu(y_ref_fwd.data() + b * D, pl.data(), pr.data(), M, N,
                                             y_ref_inv.data() + b * D, /*inverse=*/true);
    }

    strix::VkMegaArena arena;
    arena.init(&rt, 16ULL * 1024ULL * 1024ULL, /*host_cached=*/false, /*device_only=*/false);
    auto b_x  = arena.alloc_host_zeroed(B * D * sizeof(float));
    auto b_y  = arena.alloc_host_zeroed(B * D * sizeof(float));
    auto b_z  = arena.alloc_host_zeroed(B * D * sizeof(float));
    auto b_pl = arena.alloc_host_zeroed(M * M * sizeof(float));
    auto b_pr = arena.alloc_host_zeroed(N * N * sizeof(float));
    CHECK(b_x.valid() && b_y.valid() && b_z.valid() && b_pl.valid() && b_pr.valid(), "allocate FlatQuant GPU buffers");

    std::memcpy(b_x.host_ptr,  x_in.data(), B * D * sizeof(float));
    std::memcpy(b_pl.host_ptr, pl.data(),   M * M * sizeof(float));
    std::memcpy(b_pr.host_ptr, pr.data(),   N * N * sizeof(float));

    VkCommandBuffer cb = rt.alloc_command_buffer();
    rt.begin_cmd(cb, true);
    rt.cmd_barrier_transfer_to_compute(cb);
    // 1. Out-of-place forward: b_x -> b_y
    {
        strix::PcFlatQuantKronecker pc{b_x.bda, b_pl.bda, b_pr.bda, b_y.bda, B, M, N, 0u};
        rt.cmd_dispatch(cb, pipe, &pc, sizeof(pc), B);
        rt.cmd_barrier_compute(cb);
    }
    // 2. Inverse round-trip: b_y -> b_z
    {
        strix::PcFlatQuantKronecker pc{b_y.bda, b_pl.bda, b_pr.bda, b_z.bda, B, M, N, 1u};
        rt.cmd_dispatch(cb, pipe, &pc, sizeof(pc), B);
        rt.cmd_barrier_compute(cb);
    }
    // 3. In-place forward: b_x -> b_x
    {
        strix::PcFlatQuantKronecker pc{b_x.bda, b_pl.bda, b_pr.bda, b_x.bda, B, M, N, 0u};
        rt.cmd_dispatch(cb, pipe, &pc, sizeof(pc), B);
    }
    rt.cmd_barrier_host_read(cb);
    rt.end_cmd(cb);
    rt.submit_and_wait(cb);

    auto compare_vec = [&](const char* tag, const float* got, const float* ref, size_t n) {
        float max_abs = 0.0f;
        double dot = 0.0, na = 0.0, nb = 0.0;
        for (size_t i = 0; i < n; ++i) {
            max_abs = std::max(max_abs, std::fabs(got[i] - ref[i]));
            dot += static_cast<double>(got[i]) * ref[i];
            na  += static_cast<double>(got[i]) * got[i];
            nb  += static_cast<double>(ref[i]) * ref[i];
        }
        const double cos = (na > 0 && nb > 0) ? (dot / (std::sqrt(na) * std::sqrt(nb))) : 0.0;
        std::printf("[PARITY] FlatQuant Kronecker Vulkan (%s, B=%u, %ux%u): maxAbsErr=%.3e | cosSim=%.8f\n",
                    tag, B, M, N, max_abs, cos);
        CHECK(max_abs < 1e-4f && cos >= 0.999999, tag);
    };

    compare_vec("fwd_oop",     static_cast<const float*>(b_y.host_ptr), y_ref_fwd.data(), B * D);
    compare_vec("inv_roundtrip", static_cast<const float*>(b_z.host_ptr), x_in.data(),    B * D);
    compare_vec("fwd_inplace", static_cast<const float*>(b_x.host_ptr), y_ref_fwd.data(), B * D);

    rt.free_command_buffer(cb);
    arena.destroy();
    rt.destroy_pipeline(pipe);
    rt.destroy();
}
#endif

} // namespace

int main() {
    test_packed_3part_slab_and_hit_rate();
    test_two_hit_admission_and_lfu_lru_eviction();
    test_recency_decay_workload_shift();
    test_madv_dontneed_safety();
    test_fate_shallow_retention_and_speculative_prefetch();
    test_flatquant_kronecker_and_strixe2_cold_slabs();
    test_flatquant_safetensors_loader();
#if STRIX_HAS_VULKAN
    test_flatquant_kronecker_vulkan_gpu_parity();
#endif

    if (g_failures == 0) {
        std::printf("[PASS] test_expert_slab_cache: all Strata slab cache tests passed!\n");
        return 0;
    }
    std::fprintf(stderr, "[FAIL] test_expert_slab_cache: %d failure(s)\n", g_failures);
    return 1;
}
