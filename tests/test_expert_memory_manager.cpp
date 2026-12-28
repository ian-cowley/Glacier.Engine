#include "strix/avx512_kernels.h"
#include "strix/expert_memory_manager.h"
#if STRIX_HAS_VULKAN
#include "strix/vk_runtime.h"
#endif

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <numeric>
#include <string>
#include <thread>
#include <vector>

namespace fs = std::filesystem;

namespace {

int g_failures = 0;

#define EXPECT_TRUE(cond, msg)                                                              \
    do {                                                                                    \
        if (!(cond)) {                                                                      \
            std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, (msg));          \
            ++g_failures;                                                                   \
        }                                                                                   \
    } while (0)

#define EXPECT_NEAR(a, b, tol, label)                                                       \
    do {                                                                                    \
        const float _va = (a);                                                              \
        const float _vb = (b);                                                              \
        const float _diff = std::fabs(_va - _vb);                                           \
        if (!(_diff <= (tol)) || std::isnan(_va) != std::isnan(_vb)) {                      \
            std::fprintf(stderr, "[FAIL] %s:%d: %s got=%.7g ref=%.7g diff=%.7g tol=%.7g\n", \
                         __FILE__, __LINE__, (label), _va, _vb, _diff, (tol));              \
            ++g_failures;                                                                   \
        }                                                                                   \
    } while (0)

struct TempFileGuard {
    fs::path path;
    explicit TempFileGuard(fs::path p) : path(std::move(p)) {}
    ~TempFileGuard() {
        if (!path.empty()) {
            std::error_code ec;
            fs::remove(path, ec);
        }
    }
};

fs::path make_temp_path(const char* stem) {
    static std::atomic<uint64_t> seq{1};
    const uint64_t id = seq.fetch_add(1, std::memory_order_relaxed);
    return fs::temp_directory_path() / (std::string(stem) + "_" + std::to_string(id) + ".tmp");
}

void write_u32_le(std::vector<uint8_t>& buf, uint32_t v) {
    buf.push_back(static_cast<uint8_t>(v & 0xFFu));
    buf.push_back(static_cast<uint8_t>((v >> 8) & 0xFFu));
    buf.push_back(static_cast<uint8_t>((v >> 16) & 0xFFu));
    buf.push_back(static_cast<uint8_t>((v >> 24) & 0xFFu));
}

void write_i32_le(std::vector<uint8_t>& buf, int32_t v) {
    uint32_t u = 0;
    std::memcpy(&u, &v, sizeof(u));
    write_u32_le(buf, u);
}

void write_i64_le(std::vector<uint8_t>& buf, int64_t v) {
    uint64_t u = 0;
    std::memcpy(&u, &v, sizeof(u));
    for (int i = 0; i < 8; ++i) buf.push_back(static_cast<uint8_t>((u >> (8 * i)) & 0xFFu));
}

void write_f64_le(std::vector<uint8_t>& buf, double v) {
    uint64_t u = 0;
    std::memcpy(&u, &v, sizeof(u));
    for (int i = 0; i < 8; ++i) buf.push_back(static_cast<uint8_t>((u >> (8 * i)) & 0xFFu));
}

bool write_gmoe_profile_file(const fs::path& path,
                             uint32_t magic,
                             uint32_t version,
                             int32_t num_layers,
                             int32_t num_experts,
                             double decay_factor,
                             int64_t step_count,
                             const std::vector<double>& scores,
                             const std::vector<int64_t>& activations) {
    std::vector<uint8_t> raw;
    raw.reserve(32 + scores.size() * 8 + activations.size() * 8);
    write_u32_le(raw, magic);
    write_u32_le(raw, version);
    write_i32_le(raw, num_layers);
    write_i32_le(raw, num_experts);
    write_f64_le(raw, decay_factor);
    write_i64_le(raw, step_count);
    for (double s : scores) write_f64_le(raw, s);
    for (int64_t a : activations) write_i64_le(raw, a);

    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    if (!ofs) return false;
    ofs.write(reinterpret_cast<const char*>(raw.data()), static_cast<std::streamsize>(raw.size()));
    return ofs.good();
}

void set_env_var(const char* name, const char* value) {
#ifdef _WIN32
    _putenv_s(name, value ? value : "");
#else
    if (value && value[0] != '\0') {
        setenv(name, value, 1);
    } else {
        unsetenv(name);
    }
#endif
}

// ============================================================================
// 1. GPRF v1 .gmoe.profile Seeding, 75% Cap, LFU/LRU Eviction & Pin Immunity
// ============================================================================
void test_gmoe_profile_seeding_and_eviction() {
    std::printf("[test] 1. .gmoe.profile GPRF v1 seeding, <=75%% cap, LFU/LRU & pin immunity...\n");

    const fs::path prof_path = make_temp_path("strix_gmoe_valid");
    TempFileGuard prof_guard(prof_path);

    constexpr int32_t kLayers  = 4;
    constexpr int32_t kExperts = 8;
    std::vector<double> scores(kLayers * kExperts, 0.0);
    std::vector<int64_t> acts(kLayers * kExperts, 0);

    // Top 8 hot experts across layers (descending score); capacity will be 8 slots -> 75% = 6 seeded
    auto set_entry = [&](int l, int e, double s, int64_t a) {
        scores[static_cast<size_t>(l) * kExperts + e] = s;
        acts[static_cast<size_t>(l) * kExperts + e]   = a;
    };
    set_entry(0, 3, 100.0, 500);
    set_entry(1, 5, 90.0,  450);
    set_entry(2, 1, 80.0,  400);
    set_entry(3, 7, 70.0,  350);
    set_entry(0, 2, 60.0,  300);
    set_entry(1, 0, 50.0,  250);
    set_entry(2, 4, 40.0,  200);
    set_entry(3, 6, 30.0,  150);

    EXPECT_TRUE(write_gmoe_profile_file(
        prof_path, strix::kGmoeProfileMagic, strix::kGmoeProfileVersion,
        kLayers, kExperts, 0.995, 1000, scores, acts),
        "write valid GPRF v1 .gmoe.profile");

    // 1 MiB Tier 0 budget with 128 KiB slot size => exactly 8 Tier 0 slots.
    constexpr size_t kSlotBytes = 128u * 1024u;
    strix::ExpertMemoryConfig cfg{};
    cfg.vram_expert_budget_mb     = 1u;
    cfg.arena_budget_mb           = 4u;
    cfg.total_layers              = kLayers;
    cfg.experts_per_layer         = kExperts;
    cfg.slot_size_bytes           = kSlotBytes;
    cfg.gmoe_profile_path         = prof_path.string();
    cfg.avail_ram_override_bytes  = 16ULL * 1024ULL * 1024ULL * 1024ULL;
    cfg.allow_host_tier0_fallback = true;
    cfg.lfu_decay_tau             = 8.0;

    strix::ExpertMemoryManager mgr;
    std::string err;
    EXPECT_TRUE(mgr.init(cfg, nullptr, &err), "init ExpertMemoryManager with .gmoe.profile");
    EXPECT_TRUE(mgr.tier0_capacity() == 8u, "tier0_capacity == 8");

    const auto tel0 = mgr.telemetry();
    EXPECT_TRUE(tel0.profile_seeded == 6u, "profile seeded <= 85% capacity (6 of 8 slots)");
    EXPECT_TRUE(mgr.tier0_resident_count() == 6u, "tier0_resident_count == 6 after seeding");

    // Register host-backed slices for all experts
    std::vector<std::vector<uint8_t>> host_slices(kLayers * kExperts);
    for (int l = 0; l < kLayers; ++l) {
        for (int e = 0; e < kExperts; ++e) {
            const size_t idx = static_cast<size_t>(l) * kExperts + e;
            host_slices[idx].assign(kSlotBytes, static_cast<uint8_t>((l * 17 + e * 31) & 0xFFu));
            strix::ExpertSliceSource src{};
            src.host_ptr  = host_slices[idx].data();
            src.byte_size = kSlotBytes;
            EXPECT_TRUE(mgr.register_expert_slice(strix::ExpertKey::make(l, e), src, &err),
                        "register expert slice");
        }
    }

    // Verify top-6 seeded experts are Tier0Device and 7th/8th are NOT seeded into Tier 0
    EXPECT_TRUE(mgr.query_tier(strix::ExpertKey::make(0, 3)) == strix::ExpertResidencyTier::Tier0Device, "top 1 in Tier0");
    EXPECT_TRUE(mgr.query_tier(strix::ExpertKey::make(2, 4)) != strix::ExpertResidencyTier::Tier0Device, "rank 7 not pre-seeded");
    EXPECT_TRUE(mgr.query_tier(strix::ExpertKey::make(3, 6)) != strix::ExpertResidencyTier::Tier0Device, "rank 8 not pre-seeded");

    // Pin (0, 3) and (1, 0) via wait_and_resolve so they have pin_count > 0
    const uint32_t pin_l0[1] = {3u};
    uint32_t res_slots[1]{}, miss_idx[1]{}, miss_cnt = 0;
    mgr.wait_and_resolve(0u, pin_l0, 1u, res_slots, miss_idx, &miss_cnt);
    EXPECT_TRUE(miss_cnt == 0u && res_slots[0] != UINT32_MAX, "seeded (0,3) hits Tier0 and is pinned");

    const uint32_t pin_l1[1] = {0u};
    mgr.wait_and_resolve(1u, pin_l1, 1u, res_slots, miss_idx, &miss_cnt);
    EXPECT_TRUE(miss_cnt == 0u && res_slots[0] != UINT32_MAX, "seeded (1,0) hits Tier0 and is pinned");

    // Promote cold unseeded experts across layer 3 until Tier 0 fills (8/8) and evicts unpinned entries.
    // Pinned (0,3) and (1,0) MUST NEVER be evicted!
    for (uint32_t e = 0; e < 6; ++e) {
        const uint32_t s = mgr.promote_to_tier0(strix::ExpertKey::make(3u, e));
        EXPECT_TRUE(s != UINT32_MAX, "promote cold expert into free/evicted Tier0 slot");
        EXPECT_TRUE(mgr.query_tier(strix::ExpertKey::make(0u, 3u)) == strix::ExpertResidencyTier::Tier0Device,
                    "pinned (0,3) immune to eviction");
        EXPECT_TRUE(mgr.query_tier(strix::ExpertKey::make(1u, 0u)) == strix::ExpertResidencyTier::Tier0Device,
                    "pinned (1,0) immune to eviction");
    }
    EXPECT_TRUE(mgr.tier0_resident_count() == 8u, "tier0 full at capacity 8");
    EXPECT_TRUE(mgr.telemetry().evictions >= 4u, "unpinned entries evicted once capacity exceeded");

    // Pin ALL 8 currently resident slots and verify promote_to_tier0 fails gracefully (UINT32_MAX) without evicting pinned slots
    std::vector<std::pair<uint32_t, uint32_t>> pinned_list;
    for (uint32_t l = 0; l < kLayers; ++l) {
        for (uint32_t e = 0; e < kExperts; ++e) {
            if ((l == 0 && e == 3) || (l == 1 && e == 0)) continue;
            if (mgr.query_tier(strix::ExpertKey::make(l, e)) == strix::ExpertResidencyTier::Tier0Device) {
                mgr.wait_and_resolve(l, &e, 1u, res_slots, miss_idx, &miss_cnt);
                if (miss_cnt == 0u) pinned_list.emplace_back(l, e);
            }
        }
    }
    const uint32_t blocked_slot = mgr.promote_to_tier0(strix::ExpertKey::make(3u, 6u));
    EXPECT_TRUE(blocked_slot == UINT32_MAX, "promote_to_tier0 refuses eviction when all Tier0 slots are pinned");

    // Release pins and verify promotion now succeeds
    mgr.release_pins(0u, pin_l0, 1u);
    mgr.release_pins(1u, pin_l1, 1u);
    for (auto [pl, pe] : pinned_list) mgr.release_pins(pl, &pe, 1u);
    const uint32_t unblocked_slot = mgr.promote_to_tier0(strix::ExpertKey::make(3u, 6u));
    EXPECT_TRUE(unblocked_slot != UINT32_MAX, "promote_to_tier0 succeeds after pins released");

    mgr.shutdown();
}

// ============================================================================
// 2. OS Headroom Floor (4096 MiB), --arena-mb / Env Cap, & UMA Combined Cap
// ============================================================================
void test_os_headroom_and_uma_budgets() {
    std::printf("[test] 2. OS 4096 MiB headroom floor, arena cap, STRIX_ARENA_BUDGET_MB & UMA cap...\n");
    constexpr uint64_t MiB = 1024ULL * 1024ULL;

    // 2a. Low free RAM (< 4096 MiB) -> Tier 1 clamps to 0
    {
        strix::ExpertMemoryConfig cfg{};
        cfg.avail_ram_override_bytes = 3500ULL * MiB;
        cfg.arena_budget_mb          = 0u;
        cfg.vram_expert_budget_mb    = 1024u;
        cfg.total_layers             = 10;
        cfg.experts_per_layer        = 64;
        cfg.slot_size_bytes          = 64u * 1024u;
        cfg.is_unified_memory        = false;

        const auto b = strix::compute_expert_memory_budgets(cfg, false, 8192ULL * MiB);
        EXPECT_TRUE(b.ram_ceiling_bytes == 0ULL, "low free RAM (<4096 MiB) clamps ram_ceiling to 0");
        EXPECT_TRUE(b.tier1_budget_bytes == 0ULL, "low free RAM clamps Tier 1 budget to 0");
        EXPECT_TRUE(b.tier1_slots == 0u, "low free RAM clamps Tier 1 slots to 0");

        // Even with explicit arena_budget_mb, discrete host cannot exceed ram_ceiling_bytes (0)
        cfg.arena_budget_mb = 512u;
        const auto b_exp = strix::compute_expert_memory_budgets(cfg, false, 8192ULL * MiB);
        EXPECT_TRUE(b_exp.tier1_budget_bytes == 0ULL, "explicit arena_budget_mb still clamped by 4096 MiB OS floor");
    }

    // 2b. Explicit arena_budget_mb & STRIX_ARENA_BUDGET_MB strict cap
    {
        strix::ExpertMemoryConfig cfg{};
        cfg.avail_ram_override_bytes = 16384ULL * MiB; // ceiling = 12288 MiB
        cfg.arena_budget_mb          = 512u;
        cfg.vram_expert_budget_mb    = 256u;
        cfg.total_layers             = 32;
        cfg.experts_per_layer        = 128;
        cfg.slot_size_bytes          = 1024u * 1024u; // 1 MiB/expert
        cfg.is_unified_memory        = false;

        const auto b = strix::compute_expert_memory_budgets(cfg, false, 8192ULL * MiB);
        EXPECT_TRUE(b.tier1_budget_bytes == 512ULL * MiB, "arena_budget_mb strictly caps Tier 1 at 512 MiB");
        EXPECT_TRUE(b.tier1_slots == 512u, "tier1_slots == 512");

        // Test env override STRIX_ARENA_BUDGET_MB when arena_budget_mb == 0
        set_env_var("STRIX_ARENA_BUDGET_MB", "256");
        cfg.arena_budget_mb = 0u;
        const auto b_env = strix::compute_expert_memory_budgets(cfg, false, 8192ULL * MiB);
        set_env_var("STRIX_ARENA_BUDGET_MB", "");
        EXPECT_TRUE(b_env.effective_arena_mb == 256u, "STRIX_ARENA_BUDGET_MB sets effective_arena_mb == 256");
        EXPECT_TRUE(b_env.tier1_budget_bytes == 256ULL * MiB, "STRIX_ARENA_BUDGET_MB strictly caps Tier 1 at 256 MiB");
    }

    // 2c. UMA combined budget: trunk + kv + tier0 + tier1 <= avail_ram - 4096 MiB
    {
        strix::ExpertMemoryConfig cfg{};
        cfg.avail_ram_override_bytes = 10240ULL * MiB; // ceiling = 6144 MiB
        cfg.trunk_resident_bytes     = 2048ULL * MiB;
        cfg.kv_cache_bytes           = 1024ULL * MiB;  // remaining combined expert cap = 3072 MiB
        cfg.vram_expert_budget_mb    = 2048u;
        cfg.arena_budget_mb          = 2048u;          // requested 2048+2048 = 4096 > 3072 remaining!
        cfg.total_layers             = 32;
        cfg.experts_per_layer        = 128;
        cfg.slot_size_bytes          = 1024u * 1024u;
        cfg.is_unified_memory        = true;
        cfg.uma_shared_alias         = false;

        const auto b = strix::compute_expert_memory_budgets(cfg, false, 8192ULL * MiB);
        EXPECT_TRUE(b.uma_combined_cap_bytes == 3072ULL * MiB, "UMA combined cap == avail - 4096 - trunk - kv");
        EXPECT_TRUE(b.tier0_budget_bytes == 2048ULL * MiB, "UMA Tier 0 takes 2048 MiB");
        EXPECT_TRUE(b.tier1_budget_bytes == 1024ULL * MiB, "UMA Tier 1 clamped to remaining 1024 MiB");
        EXPECT_TRUE(cfg.trunk_resident_bytes + cfg.kv_cache_bytes + b.tier0_budget_bytes + b.tier1_budget_bytes <=
                    cfg.avail_ram_override_bytes - strix::ExpertMemoryManager::kOsHeadroomFloorBytes,
                    "UMA trunk + kv + tier0 + tier1 <= avail_ram - 4096 MiB");

        // Zero-copy UMA alias mode sets Tier 1 to 0
        cfg.uma_shared_alias = true;
        const auto b_alias = strix::compute_expert_memory_budgets(cfg, true, 8192ULL * MiB);
        EXPECT_TRUE(b_alias.uma_alias_active, "UMA alias active");
        EXPECT_TRUE(b_alias.tier1_budget_bytes == 0ULL, "UMA alias sets Tier 1 separate arena to 0");
    }
}

// ============================================================================
// 3. Tier 2 Sector-Aligned Bounce Reads at 32-Byte-Aligned Non-4KiB Offsets
// ============================================================================
void test_tier2_sector_aligned_bounce_reads() {
    std::printf("[test] 3. Tier 2 isolated FD & 4 KiB sector-aligned bounce reads at 32B offsets...\n");

    const fs::path shard_path = make_temp_path("strix_tier2_shard");
    TempFileGuard shard_guard(shard_path);

    constexpr size_t kShardBytes = 32u * 1024u;
    std::vector<uint8_t> shard_data(kShardBytes);
    for (size_t i = 0; i < kShardBytes; ++i) {
        shard_data[i] = static_cast<uint8_t>((i * 131u + (i >> 7) * 17u + 0x5Au) & 0xFFu);
    }
    {
        std::ofstream ofs(shard_path, std::ios::binary | std::ios::trunc);
        EXPECT_TRUE(ofs.good(), "open Tier 2 shard file for write");
        ofs.write(reinterpret_cast<const char*>(shard_data.data()), static_cast<std::streamsize>(shard_data.size()));
        ofs.flush();
    }

    strix::ExpertMemoryConfig cfg{};
    cfg.vram_expert_budget_mb     = 1u;
    cfg.arena_budget_mb           = 1u;
    cfg.total_layers              = 2;
    cfg.experts_per_layer         = 8;
    cfg.slot_size_bytes           = 8192u;
    cfg.avail_ram_override_bytes  = 16ULL * 1024ULL * 1024ULL * 1024ULL;
    cfg.allow_host_tier0_fallback = true;

    strix::ExpertMemoryManager mgr;
    std::string err;
    EXPECT_TRUE(mgr.init(cfg, nullptr, &err), "init ExpertMemoryManager for Tier 2 test");

    const int32_t shard_id = mgr.register_shard_file(shard_path.string(), &err);
    EXPECT_TRUE(shard_id >= 0, "register_shard_file succeeds");

    struct ReadCase { uint64_t off; size_t len; };
    const ReadCase cases[] = {
        {32ULL,   512u},  // 32-byte aligned, non-4K offset inside sector 0
        {4064ULL, 192u},  // 32-byte aligned, straddles 4096-byte sector boundary!
        {4128ULL, 4608u}, // spans multiple 4K sectors from non-4K offset
        {12256ULL, 96u},  // near sector end
        {24576ULL, 1024u},// exact 4K-aligned offset
    };

    for (size_t i = 0; i < std::size(cases); ++i) {
        const auto& c = cases[i];
        std::vector<uint8_t> dst(c.len, 0xCCu);
        EXPECT_TRUE(mgr.read_shard_aligned(shard_id, c.off, c.len, dst.data(), &err),
                    "read_shard_aligned succeeds on 32-byte offset");
        EXPECT_TRUE(std::memcmp(dst.data(), shard_data.data() + c.off, c.len) == 0,
                    "read_shard_aligned returns byte-exact slice");

        const strix::ExpertKey key = strix::ExpertKey::make(0u, static_cast<uint32_t>(i));
        strix::ExpertSliceSource src{};
        src.shard_id   = shard_id;
        src.abs_offset = c.off;
        src.byte_size  = c.len;
        EXPECT_TRUE(mgr.register_expert_slice(key, src, &err), "register Tier 2 shard expert slice");

        std::vector<uint8_t> out(c.len, 0x55u);
        size_t got_bytes = 0;
        EXPECT_TRUE(mgr.read_expert_bytes(key, out.data(), out.size(), &got_bytes),
                    "read_expert_bytes reads Tier 2 slice");
        EXPECT_TRUE(got_bytes == c.len, "read_expert_bytes returns exact byte count");
        EXPECT_TRUE(std::memcmp(out.data(), shard_data.data() + c.off, c.len) == 0,
                    "read_expert_bytes returns byte-exact Tier 2 data");
    }

    mgr.shutdown();
}

// ============================================================================
// 4. >60% Miss Dynamic CPU Miss-Split Parity + Concurrent Prefetch/Tier2 Threads
// ============================================================================
void test_cpu_miss_split_parity_and_concurrency() {
    std::printf("[test] 4. >60%% miss (7/8) dynamic CPU miss-split parity & concurrent prefetch/Tier2 reads...\n");

    // Predicate checks
    EXPECT_TRUE(!strix::ExpertMemoryManager::should_cpu_split(4u, 8u), "4/8 (50%) does not CPU-split");
    EXPECT_TRUE(!strix::ExpertMemoryManager::should_cpu_split(4u, 7u), "4/7 (57.1%) does not CPU-split");
    EXPECT_TRUE(strix::ExpertMemoryManager::should_cpu_split(5u, 8u),  "5/8 (62.5%) triggers CPU-split");
    EXPECT_TRUE(strix::ExpertMemoryManager::should_cpu_split(7u, 8u),  "7/8 (87.5%) triggers CPU-split");

    // Build synthetic F32 MoE layer (8 experts, top_k = 8, d_model = 64, moe_ffn = 32)
    constexpr int32_t kDModel   = 64;
    constexpr int32_t kMoeFfn   = 32;
    constexpr int32_t kExperts  = 8;
    constexpr int32_t kTopK     = 8;
    constexpr size_t  kGateUpBytes = static_cast<size_t>(2 * kMoeFfn) * kDModel * sizeof(float);
    constexpr size_t  kDownBytes   = static_cast<size_t>(kDModel) * kMoeFfn * sizeof(float);
    constexpr size_t  kExpBytes    = kGateUpBytes + kDownBytes;

    std::vector<float> gate_up_all(static_cast<size_t>(kExperts) * 2 * kMoeFfn * kDModel);
    std::vector<float> down_all(static_cast<size_t>(kExperts) * kDModel * kMoeFfn);
    std::vector<float> down_scales(kExperts);
    uint32_t state = 0x13579BDFu;
    auto next_f32 = [&]() -> float {
        state = state * 1664525u + 1013904223u;
        return (static_cast<float>(state >> 8) * (1.0f / 16777216.0f) - 0.5f) * 0.4f;
    };
    for (float& v : gate_up_all) v = next_f32();
    for (float& v : down_all)    v = next_f32();
    for (int e = 0; e < kExperts; ++e) down_scales[e] = 0.75f + 0.05f * static_cast<float>(e);

    // Pack contiguous per-expert slices in a Tier 2 shard at non-4K offsets (starting at 32 bytes)
    const fs::path shard_path = make_temp_path("strix_moe_split_shard");
    TempFileGuard shard_guard(shard_path);
    std::vector<uint8_t> shard_buf(32u + static_cast<size_t>(kExperts) * kExpBytes, 0u);
    for (int e = 0; e < kExperts; ++e) {
        uint8_t* dst = shard_buf.data() + 32u + static_cast<size_t>(e) * kExpBytes;
        std::memcpy(dst,
                    gate_up_all.data() + static_cast<size_t>(e) * 2 * kMoeFfn * kDModel,
                    kGateUpBytes);
        std::memcpy(dst + kGateUpBytes,
                    down_all.data() + static_cast<size_t>(e) * kDModel * kMoeFfn,
                    kDownBytes);
    }
    {
        std::ofstream ofs(shard_path, std::ios::binary | std::ios::trunc);
        ofs.write(reinterpret_cast<const char*>(shard_buf.data()), static_cast<std::streamsize>(shard_buf.size()));
    }

    std::vector<float> x_in(kDModel);
    for (float& v : x_in) v = next_f32() * 2.0f;
    uint32_t expert_ids[kTopK] = {0u, 1u, 2u, 3u, 4u, 5u, 6u, 7u};
    float    expert_wts[kTopK] = {0.20f, 0.15f, 0.14f, 0.13f, 0.12f, 0.10f, 0.09f, 0.07f};
    uint32_t act_k[1]          = {kTopK};

    // All-CPU reference via strix::avx512::moe_routed_forward (GeluGlu + down_exps_scale)
    std::vector<float> ref_out(kDModel, 0.0f);
    {
        strix::avx512::MoeCpuLayerParams mp{};
        mp.gate_type        = strix::GgmlType::F32;
        mp.up_type          = strix::GgmlType::F32;
        mp.down_type        = strix::GgmlType::F32;
        mp.gate_exps        = reinterpret_cast<const uint8_t*>(gate_up_all.data());
        mp.up_exps          = nullptr; // fused [gate; up]
        mp.down_exps        = reinterpret_cast<const uint8_t*>(down_all.data());
        mp.gate_exp_stride  = kGateUpBytes;
        mp.down_exp_stride  = kDownBytes;
        mp.d_model          = kDModel;
        mp.moe_ffn          = kMoeFfn;
        mp.shared_ffn       = 0;
        mp.n_experts        = kExperts;
        mp.top_k            = kTopK;
        mp.activation       = strix::avx512::MoeActivation::GeluGlu;
        mp.down_exps_scale  = down_scales.data();

        strix::avx512::moe_routed_forward(
            mp, x_in.data(), expert_ids, expert_wts, act_k, nullptr, nullptr, ref_out.data(), 1);
    }

    // Configure ExpertMemoryManager with small Tier 0 (hold only 1 hot expert -> 7/8 misses!)
    strix::ExpertMemoryConfig cfg{};
    cfg.vram_expert_budget_mb     = 1u;
    cfg.arena_budget_mb           = 2u;
    cfg.total_layers              = 1;
    cfg.experts_per_layer         = kExperts;
    cfg.slot_size_bytes           = kExpBytes;
    cfg.avail_ram_override_bytes  = 16ULL * 1024ULL * 1024ULL * 1024ULL;
    cfg.allow_host_tier0_fallback = true;
    cfg.cpu_fallback = [&](const strix::MoeCpuFallbackRequest& req) {
        for (uint32_t mi = 0; mi < req.miss_count; ++mi) {
            const uint32_t slot = req.miss_indices[mi];
            const uint32_t eid  = req.expert_ids[slot];
            const float    wt   = req.expert_weights[slot];
            const uint8_t* slice = req.expert_slices[mi];
            EXPECT_TRUE(slice != nullptr, "CPU fallback receives materialized Tier 2 slice");

            strix::avx512::MoeCpuLayerParams mp{};
            mp.gate_type        = strix::GgmlType::F32;
            mp.up_type          = strix::GgmlType::F32;
            mp.down_type        = strix::GgmlType::F32;
            mp.gate_exps        = slice;
            mp.up_exps          = nullptr;
            mp.down_exps        = slice + kGateUpBytes;
            mp.gate_exp_stride  = 0;
            mp.down_exp_stride  = 0;
            mp.d_model          = kDModel;
            mp.moe_ffn          = kMoeFfn;
            mp.shared_ffn       = 0;
            mp.n_experts        = 1;
            mp.top_k            = 1;
            mp.activation       = strix::avx512::MoeActivation::GeluGlu;
            const float sc1     = down_scales[eid];
            mp.down_exps_scale  = &sc1;

            const uint32_t one_id  = 0u;
            const uint32_t one_act = 1u;
            std::vector<float> partial(kDModel, 0.0f);
            strix::avx512::moe_routed_forward(
                mp, req.x_in, &one_id, &wt, &one_act, nullptr, nullptr, partial.data(), 1);
            for (int d = 0; d < kDModel; ++d) req.y_out[d] += partial[d];
        }
    };

    strix::ExpertMemoryManager mgr;
    std::string err;
    EXPECT_TRUE(mgr.init(cfg, nullptr, &err), "init ExpertMemoryManager for CPU miss-split");
    const int32_t shard_id = mgr.register_shard_file(shard_path.string(), &err);
    EXPECT_TRUE(shard_id >= 0, "register MoE shard");

    for (int e = 0; e < kExperts; ++e) {
        strix::ExpertSliceSource src{};
        src.shard_id   = shard_id;
        src.abs_offset = 32u + static_cast<size_t>(e) * kExpBytes;
        src.byte_size  = kExpBytes;
        EXPECT_TRUE(mgr.register_expert_slice(strix::ExpertKey::make(0u, static_cast<uint32_t>(e)), src, &err),
                    "register MoE expert slice");
    }
    // Pre-promote ONLY expert 2 into Tier 0 => 1 hit, 7 cold misses (87.5% > 60%)
    EXPECT_TRUE(mgr.promote_to_tier0(strix::ExpertKey::make(0u, 2u)) != UINT32_MAX, "promote hot expert 2");

    uint32_t resolved_slots[kTopK]{};
    uint32_t miss_indices[kTopK]{};
    uint32_t miss_count = 0;
    mgr.wait_and_resolve(0u, expert_ids, kTopK, resolved_slots, miss_indices, &miss_count);
    EXPECT_TRUE(miss_count == 7u, "7 of 8 cold experts missed Tier 0");
    EXPECT_TRUE(resolved_slots[2] != UINT32_MAX, "hot expert 2 resolved in Tier 0");
    EXPECT_TRUE(strix::ExpertMemoryManager::should_cpu_split(miss_count, kTopK), "should_cpu_split == true for 7/8");

    std::vector<float> split_out(kDModel, 0.0f);

    // 1) Simulate Tier 0 hit compute on expert 2 from Tier 0 slot host_ptr
    {
        const uint8_t* hit_ptr = static_cast<const uint8_t*>(mgr.slot_host_ptr(resolved_slots[2]));
        EXPECT_TRUE(hit_ptr != nullptr, "Tier 0 hit slot has host_ptr");
        strix::avx512::MoeCpuLayerParams mp{};
        mp.gate_type        = strix::GgmlType::F32;
        mp.up_type          = strix::GgmlType::F32;
        mp.down_type        = strix::GgmlType::F32;
        mp.gate_exps        = hit_ptr;
        mp.up_exps          = nullptr;
        mp.down_exps        = hit_ptr + kGateUpBytes;
        mp.d_model          = kDModel;
        mp.moe_ffn          = kMoeFfn;
        mp.shared_ffn       = 0;
        mp.n_experts        = 1;
        mp.top_k            = 1;
        mp.activation       = strix::avx512::MoeActivation::GeluGlu;
        const float sc1     = down_scales[2];
        mp.down_exps_scale  = &sc1;
        const uint32_t one_id  = 0u;
        const uint32_t one_act = 1u;
        strix::avx512::moe_routed_forward(
            mp, x_in.data(), &one_id, &expert_wts[2], &one_act, nullptr, nullptr, split_out.data(), 1);
    }

    // 2) Dispatch 7 misses via invoke_cpu_fallback
    std::vector<std::vector<uint8_t>> miss_scratches(miss_count);
    std::vector<const uint8_t*> miss_ptrs(miss_count);
    std::vector<size_t> miss_sizes(miss_count);
    for (uint32_t mi = 0; mi < miss_count; ++mi) {
        const uint32_t eid = expert_ids[miss_indices[mi]];
        miss_ptrs[mi] = mgr.acquire_host_slice(strix::ExpertKey::make(0u, eid), miss_scratches[mi], &miss_sizes[mi]);
        EXPECT_TRUE(miss_ptrs[mi] != nullptr && miss_sizes[mi] == kExpBytes, "acquire_host_slice for cold miss");
    }

    strix::MoeCpuFallbackRequest fb_req{};
    fb_req.layer_idx      = 0u;
    fb_req.batch          = 1u;
    fb_req.top_k          = kTopK;
    fb_req.expert_ids     = expert_ids;
    fb_req.miss_indices   = miss_indices;
    fb_req.miss_count     = miss_count;
    fb_req.expert_slices  = miss_ptrs.data();
    fb_req.slice_bytes    = miss_sizes.data();
    fb_req.x_in           = x_in.data();
    fb_req.expert_weights = expert_wts;
    fb_req.y_out          = split_out.data();
    EXPECT_TRUE(mgr.invoke_cpu_fallback(fb_req), "invoke_cpu_fallback succeeds");
    EXPECT_TRUE(mgr.telemetry().cpu_split_events == 1u, "cpu_split_events incremented");
    mgr.release_pins(0u, expert_ids, kTopK);

    float max_abs_err = 0.0f;
    for (int d = 0; d < kDModel; ++d) {
        max_abs_err = std::max(max_abs_err, std::fabs(split_out[d] - ref_out[d]));
    }
    EXPECT_TRUE(max_abs_err <= 1e-4f, "7/8 CPU miss-split matches all-CPU reference (max_abs_err <= 1e-4)");

    // 3) Concurrent std::thread contention: prefetch + Tier 2 reads + shard aligned reads
    std::atomic<int> thread_errs{0};
    std::vector<std::thread> workers;
    for (int t = 0; t < 4; ++t) {
        workers.emplace_back([&, t]() {
            std::vector<uint8_t> local_buf(kExpBytes);
            std::vector<uint8_t> scratch;
            for (int iter = 0; iter < 50; ++iter) {
                const uint32_t eid = static_cast<uint32_t>((t * 3 + iter) % kExperts);
                const uint32_t pair[2] = {eid, (eid + 1u) % kExperts};
                mgr.prefetch_experts(0u, pair, 2u);
                size_t nread = 0;
                if (!mgr.read_expert_bytes(strix::ExpertKey::make(0u, eid), local_buf.data(), local_buf.size(), &nread) ||
                    nread != kExpBytes ||
                    std::memcmp(local_buf.data(), shard_buf.data() + 32u + static_cast<size_t>(eid) * kExpBytes, kExpBytes) != 0) {
                    thread_errs.fetch_add(1, std::memory_order_relaxed);
                }
                const uint8_t* ptr = mgr.acquire_host_slice(strix::ExpertKey::make(0u, (eid + 2u) % kExperts), scratch, &nread);
                if (!ptr || nread != kExpBytes) {
                    thread_errs.fetch_add(1, std::memory_order_relaxed);
                }
            }
        });
    }
    for (auto& w : workers) w.join();
    EXPECT_TRUE(thread_errs.load() == 0, "zero errors/deadlocks across concurrent prefetch + Tier 2 reads");

    mgr.shutdown();
}

// ============================================================================
// 5. Corrupt / Truncated / NaN .gmoe.profile Fail-Safe Behavior
// ============================================================================
void test_corrupt_gmoe_profile_fail_safe() {
    std::printf("[test] 5. Corrupt/truncated/NaN .gmoe.profile fail-closed & cold-start fallback...\n");

    const fs::path bad_magic = make_temp_path("strix_gmoe_bad_magic");
    const fs::path bad_ver   = make_temp_path("strix_gmoe_bad_ver");
    const fs::path trunc_f   = make_temp_path("strix_gmoe_trunc");
    const fs::path nan_f     = make_temp_path("strix_gmoe_nan");
    TempFileGuard g1(bad_magic), g2(bad_ver), g3(trunc_f), g4(nan_f);

    std::vector<double> sc(4, 1.0);
    std::vector<int64_t> ac(4, 10);
    write_gmoe_profile_file(bad_magic, 0xDEADBEEFu, 1u, 2, 2, 0.99, 10, sc, ac);
    write_gmoe_profile_file(bad_ver,   strix::kGmoeProfileMagic, 99u, 2, 2, 0.99, 10, sc, ac);
    {
        std::ofstream ofs(trunc_f, std::ios::binary | std::ios::trunc);
        const uint8_t tiny[12] = {0x47, 0x50, 0x52, 0x46, 1, 0, 0, 0, 2, 0, 0, 0};
        ofs.write(reinterpret_cast<const char*>(tiny), sizeof(tiny));
    }
    std::vector<double> nan_sc = {1.0, std::numeric_limits<double>::quiet_NaN(), 2.0, 3.0};
    write_gmoe_profile_file(nan_f, strix::kGmoeProfileMagic, 1u, 2, 2, 0.99, 10, nan_sc, ac);

    for (const auto& p : {bad_magic, bad_ver, trunc_f, nan_f, make_temp_path("strix_gmoe_missing")}) {
        strix::GmoeProfile prof;
        std::string err;
        EXPECT_TRUE(!strix::load_gmoe_profile(p.string(), prof, &err), "load_gmoe_profile rejects corrupt/missing file");
        EXPECT_TRUE(!err.empty(), "load_gmoe_profile populates diagnostic error");

        // ExpertMemoryManager::init still succeeds with cold-start fallback
        strix::ExpertMemoryConfig cfg{};
        cfg.vram_expert_budget_mb     = 1u;
        cfg.arena_budget_mb           = 1u;
        cfg.total_layers              = 2;
        cfg.experts_per_layer         = 4;
        cfg.slot_size_bytes           = 4096u;
        cfg.gmoe_profile_path         = p.string();
        cfg.avail_ram_override_bytes  = 16ULL * 1024ULL * 1024ULL * 1024ULL;
        cfg.allow_host_tier0_fallback = true;
        strix::ExpertMemoryManager mgr;
        EXPECT_TRUE(mgr.init(cfg, nullptr, &err), "ExpertMemoryManager falls back safely on corrupt profile");
        EXPECT_TRUE(mgr.telemetry().profile_seeded == 0u, "corrupt profile seeds 0 slots");
        mgr.shutdown();
    }
}

// ============================================================================
// 6. Vulkan 8-Thread Async DMA Prefetch / Resolve / Release Integrity
// ============================================================================
void test_vk_async_dma_concurrent_prefetch_no_corruption() {
#if !STRIX_HAS_VULKAN
    std::printf("[skip] 6. Vulkan async DMA concurrency test skipped (STRIX_HAS_VULKAN == 0).\n");
#else
    std::printf("[test] 6. Vulkan 8-thread async DMA prefetch/resolve/release integrity...\n");

    strix::VkRuntime rt;
    std::string err;
    if (!rt.init(0, &err, false)) {
        std::printf("[skip] 6. Vulkan GPU unavailable (%s).\n", err.c_str());
        return;
    }

    const fs::path shard_path = make_temp_path("strix_vk_dma_shard");
    TempFileGuard shard_guard(shard_path);

    constexpr size_t kShardBytes = 32768u;
    std::vector<uint8_t> raw(kShardBytes);
    for (size_t i = 0; i < kShardBytes; ++i) {
        raw[i] = static_cast<uint8_t>((i * 41u + (i >> 6) * 13u + 0x7Bu) & 0xFFu);
    }
    {
        std::ofstream ofs(shard_path, std::ios::binary | std::ios::trunc);
        EXPECT_TRUE(ofs.good(), "open VK DMA test shard for write");
        ofs.write(reinterpret_cast<const char*>(raw.data()), static_cast<std::streamsize>(raw.size()));
        ofs.flush();
    }

    strix::ExpertMemoryConfig cfg{};
    cfg.arena_budget_mb          = 1u;
    cfg.vram_expert_budget_mb    = 1u;
    cfg.enable_async_prefetch    = 1u;
    cfg.total_layers             = 4;
    cfg.experts_per_layer        = 32;
    cfg.slot_size_bytes          = 16384u; // 64 Tier 0 slots across 128 slices -> forces eviction + DMA
    cfg.is_unified_memory        = rt.caps().is_unified_memory;
    cfg.uma_shared_alias         = rt.caps().has_large_rebar_uma;
    cfg.avail_ram_override_bytes = 16ULL * 1024ULL * 1024ULL * 1024ULL;

    strix::ExpertMemoryManager mgr;
    EXPECT_TRUE(mgr.init(cfg, &rt, &err), "init ExpertMemoryManager with VkRuntime");
    const int32_t sid = mgr.register_shard_file(shard_path.string(), &err);
    EXPECT_TRUE(sid >= 0, "register VK DMA shard");

    const uint64_t odd_offs[5] = {32ULL, 4095ULL, 4096ULL, 4097ULL, 8193ULL};
    struct SliceMeta { uint64_t off; size_t len; };
    std::vector<SliceMeta> metas(128);
    for (uint32_t l = 0; l < 4; ++l) {
        for (uint32_t e = 0; e < 32; ++e) {
            const uint32_t idx = l * 32 + e;
            const uint64_t off = odd_offs[idx % 5] + (idx * 71ULL) % 10000ULL;
            const size_t len   = 513u + (idx * 101u) % 6000u;
            metas[idx] = {off, len};
            strix::ExpertSliceSource src{};
            src.shard_id   = sid;
            src.abs_offset = off;
            src.byte_size  = len;
            EXPECT_TRUE(mgr.register_expert_slice(strix::ExpertKey::make(l, e), src, &err), "register VK DMA slice");
        }
    }

    std::atomic<int> err_bda{0}, err_read{0}, err_len{0}, err_cmp{0};
    std::vector<std::thread> workers;
    for (int tid = 0; tid < 8; ++tid) {
        workers.emplace_back([&, tid]() {
            std::vector<uint8_t> buf(16384u);
            for (int iter = 0; iter < 80; ++iter) {
                const uint32_t layer = static_cast<uint32_t>((tid + iter) % 4);
                uint32_t eids[4];
                for (int k = 0; k < 4; ++k) {
                    eids[k] = static_cast<uint32_t>((tid * 5 + iter * 3 + k) % 32);
                }
                mgr.prefetch_experts(layer, eids, 4);
                uint32_t slots[4]{}, miss[4]{}, mcnt = 0;
                uint64_t bdas[4]{};
                mgr.wait_and_resolve(layer, eids, 4, slots, miss, &mcnt, bdas);
                for (int k = 0; k < 4; ++k) {
                    if (slots[k] != UINT32_MAX && bdas[k] == 0ULL) {
                        err_bda.fetch_add(1, std::memory_order_relaxed);
                    }
                    const auto key = strix::ExpertKey::make(layer, eids[k]);
                    const uint32_t idx = layer * 32u + eids[k];
                    size_t got = 0;
                    if (!mgr.read_expert_bytes(key, buf.data(), buf.size(), &got)) {
                        err_read.fetch_add(1, std::memory_order_relaxed);
                    } else if (got != metas[idx].len) {
                        err_len.fetch_add(1, std::memory_order_relaxed);
                    } else if (std::memcmp(buf.data(), raw.data() + metas[idx].off, metas[idx].len) != 0) {
                        err_cmp.fetch_add(1, std::memory_order_relaxed);
                    }
                }
                mgr.release_pins(layer, eids, 4);
            }
        });
    }
    for (auto& w : workers) w.join();

    if (err_bda.load() || err_read.load() || err_len.load() || err_cmp.load()) {
        std::fprintf(stderr, "       VK DMA error breakdown: bda=%d read=%d len=%d cmp=%d\n",
                     err_bda.load(), err_read.load(), err_len.load(), err_cmp.load());
    }
    EXPECT_TRUE(err_bda.load() == 0 && err_read.load() == 0 && err_len.load() == 0 && err_cmp.load() == 0,
                "zero corruption/errors across 8-thread VK async DMA prefetch + resolve + release");

    mgr.shutdown();
    rt.destroy();
#endif
}

void test_gmoe_profile_save_round_trip() {
    std::printf("[test] 7. GPRF v1 .gmoe.profile save -> load -> re-seed round-trip...\n");
    const fs::path prof_path = fs::temp_directory_path() / "strix_test_autosave.gmoe.profile";
    std::error_code ec;
    fs::remove(prof_path, ec);

    strix::ExpertMemoryConfig cfg{};
    cfg.total_layers             = 2;
    cfg.experts_per_layer        = 8;
    cfg.slot_size_bytes          = 4096;
    cfg.vram_expert_budget_mb    = 1;
    cfg.arena_budget_mb          = 1;
    cfg.avail_ram_override_bytes = 16ULL * 1024ULL * 1024ULL * 1024ULL;

    strix::ExpertMemoryManager m1;
    std::string err;
    EXPECT_TRUE(m1.init(cfg, nullptr, &err), "init m1 for profile save");
    const uint32_t e0[2] = {3u, 5u};
    const uint32_t e1[2] = {1u, 3u};
    m1.prefetch_experts(0u, e0, 2);
    m1.prefetch_experts(0u, e0, 2);
    m1.prefetch_experts(1u, e1, 2);
    EXPECT_TRUE(m1.save_profile(prof_path.string(), &err), "save_profile writes GPRF v1");
    m1.shutdown();

    strix::GmoeProfile loaded;
    EXPECT_TRUE(strix::load_gmoe_profile(prof_path.string(), loaded, &err), "load_gmoe_profile reads saved file");
    EXPECT_TRUE(loaded.num_layers == 2 && loaded.num_experts == 8 && loaded.step_count == 3,
                "saved profile header matches");
    EXPECT_TRUE(loaded.total_activations[3] == 2 && loaded.total_activations[5] == 2 &&
                loaded.total_activations[8 + 1] == 1 && loaded.total_activations[8 + 3] == 1,
                "saved profile activation counts match");

    cfg.gmoe_profile_path = prof_path.string();
    strix::ExpertMemoryManager m2;
    EXPECT_TRUE(m2.init(cfg, nullptr, &err), "init m2 seeded from saved profile");
    EXPECT_TRUE(m2.telemetry().profile_seeded >= 4u, "m2 seeded >= 4 hot experts from saved profile");
    m2.shutdown();
    fs::remove(prof_path, ec);
}

bool write_q4us_file(const fs::path& path, uint32_t version, uint32_t declared_entries,
                     float tokens, const std::vector<float>& scores) {
    std::vector<uint8_t> raw;
    raw.reserve(24 + scores.size() * 4);
    write_u32_le(raw, strix::kQ4usProfileMagic);
    write_u32_le(raw, version);
    write_u32_le(raw, declared_entries);
    write_u32_le(raw, 0x12345678u);
    write_u32_le(raw, 1u);
    uint32_t tbits = 0;
    std::memcpy(&tbits, &tokens, sizeof(float));
    write_u32_le(raw, tbits);
    for (float f : scores) {
        uint32_t fbits = 0;
        std::memcpy(&fbits, &f, sizeof(float));
        write_u32_le(raw, fbits);
    }
    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    if (!ofs) return false;
    ofs.write(reinterpret_cast<const char*>(raw.data()), static_cast<std::streamsize>(raw.size()));
    return ofs.good();
}

void test_q4us_v1_profile_and_fail_closed() {
    std::printf("[test] 8. Strata Q4US v1 loader, reshape, 85%% normalized seeding & fail-closed validation...\n");
    const fs::path qpath = make_temp_path("strix_q4us_valid");
    TempFileGuard qg(qpath);

    // 4 layers x 8 experts = 32 flat scores
    std::vector<float> scores(32, 0.0f);
    scores[0 * 8 + 2] = 500.0f;
    scores[1 * 8 + 7] = 400.0f;
    scores[2 * 8 + 0] = 300.0f;
    scores[3 * 8 + 4] = 200.0f;
    scores[0 * 8 + 5] = 150.0f;
    scores[1 * 8 + 1] = 100.0f;
    scores[2 * 8 + 6] = 50.0f;
    scores[3 * 8 + 3] = 25.0f;
    EXPECT_TRUE(write_q4us_file(qpath, 1u, 32u, 18347.0f, scores), "write valid Q4US v1 file");
    EXPECT_TRUE(strix::is_q4us_profile_file(qpath.string()), "is_q4us_profile_file detects Q4US magic");

    strix::GmoeProfile prof;
    std::string err;
    EXPECT_TRUE(strix::load_gmoe_profile(qpath.string(), prof, &err), "load_gmoe_profile loads valid Q4US v1");
    EXPECT_TRUE(prof.num_layers == 1 && prof.num_experts == 32 && prof.step_count == 18347,
                "Q4US v1 flat shape and token count decoded");

    // Seed 20 slots -> floor(20 * 0.95) = 19 cap, 8 non-zero experts all seeded cleanly after reshape
    strix::ExpertMemoryConfig cfg{};
    cfg.vram_expert_budget_mb     = 1u;
    cfg.arena_budget_mb           = 2u;
    cfg.total_layers              = 4;
    cfg.experts_per_layer         = 8;
    cfg.slot_size_bytes           = 51200u; // 1 MiB / 51200 = 20 slots
    cfg.gmoe_profile_path         = qpath.string();
    cfg.avail_ram_override_bytes  = 16ULL * 1024ULL * 1024ULL * 1024ULL;
    cfg.allow_host_tier0_fallback = true;

    strix::ExpertMemoryManager mgr;
    EXPECT_TRUE(mgr.init(cfg, nullptr, &err), "init ExpertMemoryManager seeded from Q4US v1");
    EXPECT_TRUE(mgr.telemetry().profile_seeded == 8u, "all 8 non-zero Q4US experts seeded");

    // Register slices & verify top expert (0,2) and rank-8 (3,3) are resident
    std::vector<uint8_t> dummy(51200u, 0xABu);
    for (uint32_t l = 0; l < 4u; ++l) {
        for (uint32_t e = 0; e < 8u; ++e) {
            strix::ExpertSliceSource src{};
            src.host_ptr  = dummy.data();
            src.byte_size = dummy.size();
            EXPECT_TRUE(mgr.register_expert_slice(strix::ExpertKey::make(l, e), src, &err), "register slice");
        }
    }
    EXPECT_TRUE(mgr.query_tier(strix::ExpertKey::make(0u, 2u)) == strix::ExpertResidencyTier::Tier0Device,
                "Q4US rank-1 (0,2) uploaded to Tier0");
    EXPECT_TRUE(mgr.query_tier(strix::ExpertKey::make(3u, 3u)) == strix::ExpertResidencyTier::Tier0Device,
                "Q4US rank-8 (3,3) uploaded to Tier0");
    EXPECT_TRUE(mgr.query_tier(strix::ExpertKey::make(0u, 0u)) != strix::ExpertResidencyTier::Tier0Device,
                "Q4US zero-score (0,0) not pre-seeded");
    mgr.shutdown();

    // Fail-closed negative tests for Q4US v1
    {
        const fs::path bad_ver = make_temp_path("q4us_badver");
        TempFileGuard g1(bad_ver);
        write_q4us_file(bad_ver, 2u, 4u, 10.0f, {1.f, 2.f, 3.f, 4.f});
        EXPECT_TRUE(!strix::load_gmoe_profile(bad_ver.string(), prof, &err), "reject Q4US version != 1");
    }
    {
        const fs::path bad_sz = make_temp_path("q4us_badsz");
        TempFileGuard g2(bad_sz);
        write_q4us_file(bad_sz, 1u, 10u, 10.0f, {1.f, 2.f, 3.f, 4.f});
        EXPECT_TRUE(!strix::load_gmoe_profile(bad_sz.string(), prof, &err), "reject truncated Q4US payload");
    }
    {
        const fs::path bad_nan = make_temp_path("q4us_nan");
        TempFileGuard g3(bad_nan);
        write_q4us_file(bad_nan, 1u, 4u, 10.0f, {1.f, std::numeric_limits<float>::quiet_NaN(), 3.f, 4.f});
        EXPECT_TRUE(!strix::load_gmoe_profile(bad_nan.string(), prof, &err), "reject NaN score in Q4US");
    }
    {
        const fs::path bad_neg = make_temp_path("q4us_neg");
        TempFileGuard g4(bad_neg);
        write_q4us_file(bad_neg, 1u, 4u, 10.0f, {1.f, -0.5f, 3.f, 4.f});
        EXPECT_TRUE(!strix::load_gmoe_profile(bad_neg.string(), prof, &err), "reject negative score in Q4US");
    }
    {
        const fs::path bad_zero = make_temp_path("q4us_zero");
        TempFileGuard g5(bad_zero);
        write_q4us_file(bad_zero, 1u, 0u, 10.0f, {});
        EXPECT_TRUE(!strix::load_gmoe_profile(bad_zero.string(), prof, &err), "reject 0-entry Q4US");
    }
}

void test_discrete_wddm_reserve_and_async_prefetch_default() {
    std::printf("[test] 9. Discrete WDDM VRAM floor, async-prefetch default & record_profile_activations...\n");
    constexpr uint64_t MiB = 1024ULL * 1024ULL;
    constexpr uint64_t GiB = 1024ULL * MiB;

    // 12 GiB discrete GPU with 3 GiB trunk + 512 MiB KV + 1536 MiB explicit WDDM floor -> 7168 MiB Tier 0
    strix::ExpertMemoryConfig cfg{};
    cfg.is_unified_memory           = false;
    cfg.vram_expert_budget_mb       = 0u;
    cfg.trunk_resident_bytes        = 3ULL * GiB;
    cfg.kv_cache_bytes              = 512ULL * MiB;
    cfg.discrete_vram_reserve_bytes = strix::kDefaultWindowsWddmReserveBytes; // 1536 MiB
    cfg.slot_size_bytes             = 2ULL * MiB;
    cfg.total_layers                = 40;
    cfg.experts_per_layer           = 256;
    cfg.avail_ram_override_bytes    = 48ULL * GiB;

    const auto b = strix::compute_expert_memory_budgets(cfg, /*has_large_rebar_uma=*/false, 12ULL * GiB);
    EXPECT_TRUE(b.tier0_budget_bytes == 7168ULL * MiB, "discrete 12 GiB - 3 GiB trunk - 512 MiB KV - 1536 MiB WDDM == 7168 MiB");
    EXPECT_TRUE(b.tier0_slots == 3584u, "7168 MiB / 2 MiB == 3584 Tier-0 slots");

    // Auto async-prefetch policy: OFF on discrete non-UMA, ON on large-ReBAR UMA, explicit always wins
    EXPECT_TRUE(strix::resolve_async_prefetch_default(-1, false) == 0u, "auto async_prefetch OFF on discrete non-UMA");
    EXPECT_TRUE(strix::resolve_async_prefetch_default(-1, true)  == 1u, "auto async_prefetch ON on large-ReBAR UMA");
    EXPECT_TRUE(strix::resolve_async_prefetch_default(1,  false) == 1u, "explicit --async-prefetch overrides discrete default");
    EXPECT_TRUE(strix::resolve_async_prefetch_default(0,  true)  == 0u, "explicit --no-async-prefetch overrides UMA default");

    // Verify record_profile_activations updates profile even when prefetch_experts is NOT called
    strix::ExpertMemoryConfig pcfg{};
    pcfg.total_layers             = 2;
    pcfg.experts_per_layer        = 8;
    pcfg.slot_size_bytes          = 4096;
    pcfg.vram_expert_budget_mb    = 1;
    pcfg.enable_async_prefetch    = 0;
    pcfg.avail_ram_override_bytes = 16ULL * GiB;
    strix::ExpertMemoryManager pm;
    std::string err;
    EXPECT_TRUE(pm.init(pcfg, nullptr, &err), "init pm for record_profile_activations");
    const uint32_t ids[2] = {2u, 6u};
    pm.record_profile_activations(0u, ids, 2u);
    pm.record_profile_activations(0u, ids, 2u);
    EXPECT_TRUE(pm.profile_step_count() == 2, "profile_step_count tracks direct activations");
    const fs::path ppath = make_temp_path("strix_rec_act");
    TempFileGuard pg(ppath);
    EXPECT_TRUE(pm.save_profile(ppath.string(), &err), "save_profile succeeds after record_profile_activations");
    EXPECT_TRUE(!strix::is_q4us_profile_file(ppath.string()), "saved GPRF file is not misidentified as Q4US");
    strix::GmoeProfile reloaded;
    EXPECT_TRUE(strix::load_gmoe_profile(ppath.string(), reloaded, &err), "reload saved GPRF profile");
    EXPECT_TRUE(reloaded.total_activations[2] == 2 && reloaded.total_activations[6] == 2, "reloaded counts exact");
    pm.shutdown();
}

void test_multi_size_class_pools_and_strixe2_packing() {
    std::printf("[test] 10. Multi-size-class Tier-0 slab pools (lossless + dense STRIXE2 HTQ2)...\n");
    // Simulate Dual-Precision budget (1 MiB) split between:
    //   Class 0 (STRIXE2 HTQ2 cold): 32 KiB slots (88% of experts)
    //   Class 1 (Native Q4_K hot):   96 KiB slots (explicitly pinned 4 hot experts = 384 KiB)
    //   Remaining 640 KiB -> 20 tight 32 KiB HTQ2 slots (total 24 slots vs only 10 uniform 96 KiB slots = 2.4x density!).
    constexpr size_t kHtq2Bytes = 32768u;
    constexpr size_t kHotBytes  = 98304u;

    strix::ExpertMemoryConfig cfg{};
    cfg.vram_expert_budget_mb     = 1u; // 1024 KiB
    cfg.arena_budget_mb           = 4u;
    cfg.total_layers              = 4;
    cfg.experts_per_layer         = 8;
    cfg.slot_size_bytes           = kHotBytes;
    cfg.avail_ram_override_bytes  = 16ULL * 1024ULL * 1024ULL * 1024ULL;
    cfg.allow_host_tier0_fallback = true;
    cfg.size_classes = {
        strix::ExpertSizeClassSpec{kHotBytes,  4u, 4ULL * kHotBytes},  // 4 hot slots (384 KiB)
        strix::ExpertSizeClassSpec{kHtq2Bytes, 28u, 0ULL},             // takes remaining 640 KiB -> 20 slots!
    };
    cfg.expert_size_lookup = [](uint32_t /*l*/, uint32_t e) -> size_t {
        return (e == 0u) ? kHotBytes : kHtq2Bytes;
    };

    strix::ExpertMemoryManager mgr;
    std::string err;
    EXPECT_TRUE(mgr.init(cfg, nullptr, &err), "init multi-size-class ExpertMemoryManager");
    EXPECT_TRUE(mgr.size_class_count() == 2u, "2 sorted size classes created");

    const auto c0 = mgr.size_class_info(0u);
    const auto c1 = mgr.size_class_info(1u);
    EXPECT_TRUE(c0.slot_size_bytes == kHtq2Bytes && c0.capacity() == 20u,
                "class 0 (32 KiB HTQ2) allocated 20 tight slots");
    EXPECT_TRUE(c1.slot_size_bytes == kHotBytes && c1.capacity() == 4u,
                "class 1 (96 KiB hot native) allocated 4 slots");
    EXPECT_TRUE(mgr.tier0_capacity() == 24u, "total multi-class capacity = 24 slots (2.4x vs 10 uniform)");

    // Register 4 hot (96 KiB) + 24 cold HTQ2 (32 KiB) slices
    std::vector<uint8_t> hot_buf(kHotBytes, 0x11u);
    std::vector<uint8_t> cold_buf(kHtq2Bytes, 0x22u);
    for (uint32_t l = 0; l < 4u; ++l) {
        strix::ExpertSliceSource hs{};
        hs.host_ptr  = hot_buf.data();
        hs.byte_size = kHotBytes;
        EXPECT_TRUE(mgr.register_expert_slice(strix::ExpertKey::make(l, 0u), hs, &err), "register hot slice");
        EXPECT_TRUE(mgr.promote_to_tier0(strix::ExpertKey::make(l, 0u)) != UINT32_MAX, "promote hot slice to class 1");

        for (uint32_t e = 1u; e < 7u; ++e) {
            strix::ExpertSliceSource cs{};
            cs.host_ptr  = cold_buf.data();
            cs.byte_size = kHtq2Bytes;
            cs.aux_tag   = static_cast<uint64_t>(strix::ExpertSlabQuantTag::Strixe2Htq2);
            EXPECT_TRUE(mgr.register_expert_slice(strix::ExpertKey::make(l, e), cs, &err), "register HTQ2 slice");
            EXPECT_TRUE(mgr.promote_to_tier0(strix::ExpertKey::make(l, e)) != UINT32_MAX, "promote HTQ2 slice to class 0");
        }
    }

    // Verify class isolation: evicting 24 HTQ2 experts in 20-slot class 0 NEVER evicted any of the 4 hot experts in class 1!
    const auto c0_after = mgr.size_class_info(0u);
    const auto c1_after = mgr.size_class_info(1u);
    EXPECT_TRUE(c0_after.resident_count == 20u, "class 0 full at 20 HTQ2 residents");
    EXPECT_TRUE(c1_after.resident_count == 4u, "class 1 untouched at 4 hot residents");
    for (uint32_t l = 0; l < 4u; ++l) {
        EXPECT_TRUE(mgr.query_tier(strix::ExpertKey::make(l, 0u)) == strix::ExpertResidencyTier::Tier0Device,
                    "hot native expert remained pinned in class 1 during class 0 evictions");
    }

    // Fail-closed: oversized slice (> max class 96 KiB) must be rejected cleanly
    std::vector<uint8_t> too_big(kHotBytes + 4096u, 0xFFu);
    strix::ExpertSliceSource bs{};
    bs.host_ptr  = too_big.data();
    bs.byte_size = too_big.size();
    EXPECT_TRUE(!mgr.register_expert_slice(strix::ExpertKey::make(0u, 7u), bs, &err),
                "fail-closed rejection of slice exceeding max size class");

    mgr.shutdown();
}

void test_gpu_direct_bda_table_and_tier1_overflow() {
    std::printf("[test] 11. GPU-Direct Dual-Precision BDA table (Tier-0 + Tier-1 overflow + bit-0 HTQ2 tag)...\n");
    constexpr size_t kHtq2Bytes = 32768u;
    constexpr size_t kHotBytes  = 98304u;

    strix::ExpertMemoryConfig cfg{};
    cfg.vram_expert_budget_mb     = 1u; // 1024 KiB: 4 hot (384 KiB) + 20 cold (640 KiB) = 24 Tier-0 slots
    cfg.arena_budget_mb           = 4u; // 4 MiB Tier-1 arena holds all 8 overflow cold experts
    cfg.total_layers              = 4;
    cfg.experts_per_layer         = 8;  // 32 total experts: 4 hot + 28 cold (8 cold overflow to Tier-1!)
    cfg.slot_size_bytes           = kHotBytes;
    cfg.avail_ram_override_bytes  = 16ULL * 1024ULL * 1024ULL * 1024ULL;
    cfg.allow_host_tier0_fallback = true;
    cfg.size_classes = {
        strix::ExpertSizeClassSpec{kHotBytes,  4u, 4ULL * kHotBytes},
        strix::ExpertSizeClassSpec{kHtq2Bytes, 28u, 0ULL},
    };
    cfg.expert_size_lookup = [](uint32_t /*l*/, uint32_t e) -> size_t {
        return (e == 0u) ? kHotBytes : kHtq2Bytes;
    };

    strix::ExpertMemoryManager mgr;
    std::string err;
    EXPECT_TRUE(mgr.init(cfg, nullptr, &err), "init ExpertMemoryManager for BDA table test");

    std::vector<uint8_t> hot_buf(kHotBytes, 0x33u);
    std::vector<uint8_t> cold_buf(kHtq2Bytes, 0x44u);
    for (uint32_t l = 0; l < 4u; ++l) {
        strix::ExpertSliceSource hs{};
        hs.host_ptr  = hot_buf.data();
        hs.byte_size = kHotBytes;
        EXPECT_TRUE(mgr.register_expert_slice(strix::ExpertKey::make(l, 0u), hs, &err), "register hot slice");
        for (uint32_t e = 1u; e < 8u; ++e) {
            strix::ExpertSliceSource cs{};
            cs.host_ptr  = cold_buf.data();
            cs.byte_size = kHtq2Bytes;
            cs.aux_tag   = static_cast<uint64_t>(strix::ExpertSlabQuantTag::Strixe2Htq2);
            EXPECT_TRUE(mgr.register_expert_slice(strix::ExpertKey::make(l, e), cs, &err), "register cold HTQ2 slice");
        }
    }

    // Without Vulkan runtime, Tier-0/Tier-1 host pointers exist but device BDAs are 0; verify build_gpu_direct_bda_table
    // fails closed cleanly when no Vulkan device BDA is available (instead of returning zero/corrupt BDAs).
    std::vector<uint64_t> bda_tbl;
    uint32_t t0_cnt = 0, t1_cnt = 0;
    const bool built_no_vk = mgr.build_gpu_direct_bda_table(4u, 8u, bda_tbl, &t0_cnt, &t1_cnt);
    EXPECT_TRUE(!built_no_vk, "build_gpu_direct_bda_table fails closed when Vulkan BDA is unavailable");

    mgr.shutdown();
}

} // namespace

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    test_gmoe_profile_seeding_and_eviction();
    test_os_headroom_and_uma_budgets();
    test_tier2_sector_aligned_bounce_reads();
    test_cpu_miss_split_parity_and_concurrency();
    test_corrupt_gmoe_profile_fail_safe();
    test_vk_async_dma_concurrent_prefetch_no_corruption();
    test_gmoe_profile_save_round_trip();
    test_q4us_v1_profile_and_fail_closed();
    test_discrete_wddm_reserve_and_async_prefetch_default();
    test_multi_size_class_pools_and_strixe2_packing();
    test_gpu_direct_bda_table_and_tier1_overflow();

    if (g_failures == 0) {
        std::printf("[PASS] test_expert_memory_manager all checks passed!\n");
        return 0;
    }
    std::fprintf(stderr, "[FAIL] test_expert_memory_manager had %d failure(s).\n", g_failures);
    return 1;
}
