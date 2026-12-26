#include "strix/expert_memory_manager.h"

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

} // namespace

int main() {
    test_packed_3part_slab_and_hit_rate();
    test_two_hit_admission_and_lfu_lru_eviction();
    test_recency_decay_workload_shift();
    test_madv_dontneed_safety();
    test_fate_shallow_retention_and_speculative_prefetch();

    if (g_failures == 0) {
        std::printf("[PASS] test_expert_slab_cache: all Strata slab cache tests passed!\n");
        return 0;
    }
    std::fprintf(stderr, "[FAIL] test_expert_slab_cache: %d failure(s)\n", g_failures);
    return 1;
}
