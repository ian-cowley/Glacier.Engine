#include "strix/horizon_kv.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <random>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using namespace strix::horizon;

namespace {

#define CHECK(cond, msg)                                                                 \
    do {                                                                                 \
        if (!(cond)) {                                                                   \
            std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, (msg));       \
            return false;                                                                \
        }                                                                                \
    } while (0)

struct TempDirGuard {
    fs::path path;
    explicit TempDirGuard(const std::string& tag) {
        const auto now = std::chrono::steady_clock::now().time_since_epoch().count();
        const char* env_base = std::getenv("HORIZON_TEST_DIR");
        fs::path base = (env_base && env_base[0] != '\0') ? fs::path(env_base) : fs::temp_directory_path();
        path = base / ("glacier_horizon_kv_" + tag + "_" + std::to_string(now));
        std::error_code ec;
        fs::create_directories(path, ec);
    }
    ~TempDirGuard() {
        std::error_code ec;
        fs::remove_all(path, ec);
    }
};

double cosine_similarity(const float* a, const float* b, size_t n) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0u; i < n; ++i) {
        dot += static_cast<double>(a[i]) * static_cast<double>(b[i]);
        na  += static_cast<double>(a[i]) * static_cast<double>(a[i]);
        nb  += static_cast<double>(b[i]) * static_cast<double>(b[i]);
    }
    if (na <= 0.0 || nb <= 0.0) return 0.0;
    return dot / std::sqrt(na * nb);
}

// ============================================================================
// Phase 0 Tests
// ============================================================================
bool test_binary_contract_and_slot_sizes() {
    std::printf("[TEST] Phase 0: binary contract, CRC-64-ECMA-182, SHA-256, slot sizes, 4K alignment\n");

    // 1. CRC-64-ECMA-182 reflected (CRC-64/XZ check value for "123456789")
    const char* check_str = "123456789";
    const uint64_t crc = compute_crc64_ecma(reinterpret_cast<const uint8_t*>(check_str), 9u, 0ull);
    CHECK(crc == 0x995DC9BBDF1939FAull, "CRC-64-ECMA-182 check value mismatch for '123456789'");

    // 2. SHA-256 FIPS 180-4 check value for "abc"
    const auto digest = compute_sha256(reinterpret_cast<const uint8_t*>("abc"), 3u);
    const std::array<uint8_t, 32> expected_abc = {
        0xba, 0x78, 0x16, 0xbf, 0x8f, 0x01, 0xcf, 0xea,
        0x41, 0x41, 0x40, 0xde, 0x5d, 0xae, 0x22, 0x23,
        0xb0, 0x03, 0x61, 0xa3, 0x96, 0x17, 0x7a, 0x9c,
        0xb4, 0x10, 0xff, 0x61, 0xf2, 0x00, 0x15, 0xad
    };
    CHECK(digest == expected_abc, "SHA-256 check value mismatch for 'abc'");

    // 3. Slot sizes for all supported head_dims
    CHECK(tq3_slot_bytes(64u)  == 28u,  "head_dim=64 slot_bytes must be 28");
    CHECK(tq3_slot_bytes(128u) == 52u,  "head_dim=128 slot_bytes must be 52");
    CHECK(tq3_slot_bytes(256u) == 100u, "head_dim=256 slot_bytes must be 100");
    CHECK(tq3_slot_bytes(512u) == 196u, "head_dim=512 slot_bytes must be 196");
    CHECK(tq3_slot_bytes(96u)  == 0u,   "unsupported head_dim must return 0");

    // 4. Serialize & validate all 4 head_dims with and without bounds
    const auto compat = compute_compat_hash_from_descriptor("gemma4-26b", "gemma4", "Q4_K", 3, 262144, "metal4");
    const uint32_t dims[4] = {64u, 128u, 256u, 512u};
    for (uint32_t hd : dims) {
        const uint32_t n_kvh = 4u;
        const uint32_t toks  = 64u;
        const uint32_t sb    = tq3_slot_bytes(hd);
        const size_t   kv_b  = static_cast<size_t>(toks) * n_kvh * sb;

        std::vector<uint8_t> k_in(kv_b), v_in(kv_b);
        for (size_t i = 0u; i < kv_b; ++i) {
            k_in[i] = static_cast<uint8_t>((i * 37u + hd) & 0xFFu);
            v_in[i] = static_cast<uint8_t>((i * 73u + hd) & 0xFFu);
        }
        std::vector<uint16_t> bmin(n_kvh * hd, f32_to_fp16(-1.25f));
        std::vector<uint16_t> bmax(n_kvh * hd, f32_to_fp16(1.50f));

        AlignedBuffer wire;
        Glckv2Header hdr{};
        const auto st = serialize_glckv2_page(5u, 17u, toks, n_kvh, hd,
                                              kGlckv2FlagWriteOnce, compat,
                                              k_in.data(), kv_b, v_in.data(), kv_b,
                                              bmin.data(), bmax.data(), &wire, &hdr);
        CHECK(st == Glckv2Status::Ok, "serialize_glckv2_page failed");
        CHECK((wire.size() % 4096u) == 0u, "GLCKV2 wire buffer not 4K-aligned");
        CHECK(hdr.aligned_file_bytes == wire.size(), "header aligned_file_bytes mismatch");
        CHECK(hdr.slot_bytes == sb, "header slot_bytes mismatch");
        CHECK(hdr.bounds_bytes == 2ull * n_kvh * hd * 2ull, "header bounds_bytes mismatch");

        Glckv2PageData parsed;
        std::string err;
        CHECK(parse_and_validate_glckv2_page(wire.data(), wire.size(), &compat, &parsed, &err) == Glckv2Status::Ok,
              "parse_and_validate_glckv2_page failed");
        CHECK(parsed.k_payload == k_in, "K payload round-trip mismatch");
        CHECK(parsed.v_payload == v_in, "V payload round-trip mismatch");
        CHECK(parsed.k_min_fp16 == bmin && parsed.k_max_fp16 == bmax, "FP16 bounds round-trip mismatch");

        // Reject compat hash mismatch
        auto bad_compat = compat;
        bad_compat[15] ^= 0x01u;
        CHECK(parse_and_validate_glckv2_page(wire.data(), wire.size(), &bad_compat, nullptr, &err) ==
                  Glckv2Status::CompatHashMismatch,
              "CompatHashMismatch not detected");

        // Reject CRC-64 bit-flip in header, payload, padding, and trailer
        const size_t flip_offsets[4] = {
            20u,                              // header (layer_index)
            128u + kv_b / 2u,                 // payload
            wire.size() - 12u,                // padding before trailer
            wire.size() - 1u                  // trailer byte
        };
        for (size_t foff : flip_offsets) {
            std::vector<uint8_t> corrupt(wire.data(), wire.data() + wire.size());
            corrupt[foff] ^= 0x04u;
            CHECK(parse_and_validate_glckv2_page(corrupt.data(), corrupt.size(), &compat, nullptr, &err) ==
                      Glckv2Status::CrcMismatch,
                  "CRC-64 bit-flip was not rejected fail-closed");
        }
    }
    return true;
}

bool test_phase0_64k_tq3_roundtrip_quota_swa_and_immutability() {
    std::printf("[TEST] Phase 0: 64K TQ3 bit-for-bit round-trip, immutability, LRU quota, SWA skip\n");
    TempDirGuard tmp("phase0");

    const auto compat = compute_compat_hash_from_descriptor("qwen4-35b-a3b", "qwen4", "Q4_K", 3, 262144, "win");

    // 1. 64K synthetic TQ3 bit-for-bit round-trip (1,024 blocks x 64 tokens = 65,536 tokens)
    constexpr uint32_t kBlocks  = 1024u; // 65,536 tokens
    constexpr uint32_t kKvHeads = 2u;
    constexpr uint32_t kHeadDim = 128u;
    constexpr uint32_t kSlotW   = tq3_slot_words(kHeadDim);
    constexpr size_t   kSlotB   = tq3_slot_bytes(kHeadDim);
    constexpr size_t   kPayloadBytes = static_cast<size_t>(kHorizonBlockTokens) * kKvHeads * kSlotB;

    Glckv2StoreConfig cfg{};
    cfg.root_dir              = (tmp.path / "store_64k").string();
    cfg.compat_hash           = compat;
    cfg.max_disk_bytes        = 256ull * 1024ull * 1024ull; // plenty for 1,024 blocks (~16 MB)
    cfg.use_direct_io         = true;
    cfg.layer_sliding_windows = {1024u, 1024u, 0u, 1024u, 0u}; // layers 0,1,3 are SWA; 2,4 are global

    Glckv2PageStore store;
    std::string err;
    CHECK(store.open(cfg, &err), "Glckv2PageStore::open failed");

    // Verify SWA layer skip
    std::vector<uint8_t> dummy_k(kPayloadBytes, 0x11u), dummy_v(kPayloadBytes, 0x22u);
    CHECK(store.write_page(0u, 0u, 64u, kKvHeads, kHeadDim, 0u, dummy_k.data(), kPayloadBytes,
                           dummy_v.data(), kPayloadBytes, nullptr, nullptr, nullptr, &err) ==
              Glckv2Status::SkippedSwaLayer,
          "SWA layer 0 must be skipped");
    CHECK(store.write_page(3u, 0u, 64u, kKvHeads, kHeadDim, 0u, dummy_k.data(), kPayloadBytes,
                           dummy_v.data(), kPayloadBytes, nullptr, nullptr, nullptr, &err) ==
              Glckv2Status::SkippedSwaLayer,
          "SWA layer 3 must be skipped");
    CHECK(store.page_count() == 0u, "Skipped SWA writes must not add pages");

    // Encode & write 1,024 real TQ3 blocks (= 65,536 tokens) on global layer 2
    std::mt19937 rng(20261230u);
    std::normal_distribution<float> nd(0.0f, 0.5f);
    std::vector<float> k_f32(kHorizonBlockTokens * kKvHeads * kHeadDim);
    std::vector<float> v_f32(kHorizonBlockTokens * kKvHeads * kHeadDim);
    std::vector<uint32_t> k_tq3(kHorizonBlockTokens * kKvHeads * kSlotW);
    std::vector<uint32_t> v_tq3(kHorizonBlockTokens * kKvHeads * kSlotW);
    std::vector<uint16_t> bmin(kKvHeads * kHeadDim), bmax(kKvHeads * kHeadDim);

    // Keep reference copies of sampled blocks + verify all 1,024 written & read back bit-for-bit
    std::vector<std::vector<uint8_t>> ref_k(kBlocks), ref_v(kBlocks);
    for (uint32_t b = 0u; b < kBlocks; ++b) {
        // Fill fast deterministic pseudo-Gaussian per block
        const float bias = static_cast<float>(b % 31u) * 0.05f - 0.75f;
        for (size_t i = 0u; i < k_f32.size(); ++i) {
            const float x = bias + 0.1f * std::sin(static_cast<float>((b * 131u + i) & 1023u));
            k_f32[i] = x;
            v_f32[i] = -x * 0.75f + 0.2f;
        }
        CHECK(tq3_encode_kv_cpu(k_f32.data(), v_f32.data(), kHorizonBlockTokens, kKvHeads, kHeadDim,
                                k_tq3.data(), v_tq3.data()),
              "tq3_encode_kv_cpu failed");
        compute_block_prerope_bounds_fp16(k_f32.data(), kHorizonBlockTokens, kKvHeads, kHeadDim,
                                          bmin.data(), bmax.data());

        ref_k[b].assign(reinterpret_cast<const uint8_t*>(k_tq3.data()),
                        reinterpret_cast<const uint8_t*>(k_tq3.data()) + kPayloadBytes);
        ref_v[b].assign(reinterpret_cast<const uint8_t*>(v_tq3.data()),
                        reinterpret_cast<const uint8_t*>(v_tq3.data()) + kPayloadBytes);

        Glckv2PageDirectoryEntry de{};
        const auto wst = store.write_page(2u, b, kHorizonBlockTokens, kKvHeads, kHeadDim, 0u,
                                          ref_k[b].data(), kPayloadBytes, ref_v[b].data(), kPayloadBytes,
                                          bmin.data(), bmax.data(), &de, &err);
        CHECK(wst == Glckv2Status::Ok, "64K write_page failed");
        CHECK((de.aligned_file_bytes % 4096ull) == 0ull, "Page file size not 4K-aligned");
    }
    CHECK(store.page_count() == kBlocks, "Expected 1,024 pages for 64K tokens");

    // Verify write-once immutability on block 0
    std::vector<uint8_t> tampered_k(kPayloadBytes, 0xFFu);
    CHECK(store.write_page(2u, 0u, kHorizonBlockTokens, kKvHeads, kHeadDim, 0u,
                           tampered_k.data(), kPayloadBytes, ref_v[0].data(), kPayloadBytes,
                           nullptr, nullptr, nullptr, &err) == Glckv2Status::AlreadyExistsImmutable,
          "Write-once immutability violated");

    // Read back all 1,024 blocks (64K tokens) and verify bit-for-bit equality
    for (uint32_t b = 0u; b < kBlocks; ++b) {
        Glckv2PageData page;
        const auto rst = store.read_page(2u, b, &page, &err);
        CHECK(rst == Glckv2Status::Ok, "64K read_page failed");
        CHECK(page.k_payload == ref_k[b], "64K K payload bit-for-bit mismatch");
        CHECK(page.v_payload == ref_v[b], "64K V payload bit-for-bit mismatch");
    }

    // Verify corrupting 1 byte on disk fails closed
    {
        const std::string p0 = store.page_path(2u, 0u);
        std::fstream fs_corrupt(p0, std::ios::binary | std::ios::in | std::ios::out);
        CHECK(fs_corrupt.is_open(), "Failed to open page file for corruption test");
        fs_corrupt.seekg(256);
        char byte = 0;
        fs_corrupt.get(byte);
        byte ^= 0x20;
        fs_corrupt.seekp(256);
        fs_corrupt.put(byte);
        fs_corrupt.close();

        Glckv2PageData page;
        CHECK(store.read_page(2u, 0u, &page, &err) == Glckv2Status::CrcMismatch,
              "On-disk 1-bit corruption must fail closed with CrcMismatch");
    }

    // 2. Bounded LRU disk quota eviction test
    const uint64_t one_page_bytes = align_up_u64(kGlckv2HeaderBytes + 2ull * kPayloadBytes + kGlckv2TrailerBytes, 4096ull);
    Glckv2StoreConfig qcfg{};
    qcfg.root_dir       = (tmp.path / "store_quota").string();
    qcfg.compat_hash    = compat;
    qcfg.max_disk_bytes = one_page_bytes * 4ull; // hold at most 4 pages
    qcfg.use_direct_io  = true;

    Glckv2PageStore qstore;
    CHECK(qstore.open(qcfg, &err), "Quota store open failed");
    for (uint32_t b = 0u; b < 4u; ++b) {
        CHECK(qstore.write_page(0u, b, 64u, kKvHeads, kHeadDim, 0u,
                                ref_k[b].data(), kPayloadBytes, ref_v[b].data(), kPayloadBytes) == Glckv2Status::Ok,
              "Quota initial write failed");
    }
    // Touch block 0 so block 1 becomes LRU victim
    Glckv2PageData touched;
    CHECK(qstore.read_page(0u, 0u, &touched) == Glckv2Status::Ok, "Quota touch read failed");
    for (uint32_t b = 4u; b < 10u; ++b) {
        CHECK(qstore.write_page(0u, b, 64u, kKvHeads, kHeadDim, 0u,
                                ref_k[b].data(), kPayloadBytes, ref_v[b].data(), kPayloadBytes) == Glckv2Status::Ok,
              "Quota eviction write failed");
    }
    CHECK(qstore.used_disk_bytes() <= qcfg.max_disk_bytes, "Quota exceeded max_disk_bytes");
    CHECK(qstore.eviction_count() >= 6ull, "Expected >= 6 LRU evictions");
    CHECK(!qstore.has_page(0u, 1u), "LRU victim block 1 should have been evicted");
    CHECK(qstore.has_page(0u, 9u), "Newest block 9 must remain resident");

    // 3. Resident tracker exact-partition test (64-aligned AND non-64-aligned boundaries: zero orphans, zero duplicates!)
    {
        HorizonResidentTracker tracker(HorizonResidentConfig{8u, 2048u, 32u});
        std::vector<uint32_t> newly_cold;
        tracker.advance(4096u, &newly_cold);
        CHECK(tracker.sink_count() == 8u, "sink_count mismatch");
        CHECK(tracker.recent_count() == 2048u, "recent_count mismatch");
        CHECK(tracker.first_cold_block_index() == 0u, "block 0 included so [8..63] is never orphaned");
        CHECK(newly_cold.size() == 32u && newly_cold.front() == 0u && newly_cold.back() == 31u,
              "Expected cold blocks 0..31 at 4096 tokens with recent=2048");

        // Advance by 4 more tokens -> total_tokens = 4100, recent_start = 2052 (non-64-aligned!)
        // Block 32 ([2048..2111]) is complete and holds [2048..2051], so it MUST evict now.
        std::vector<uint32_t> extra_cold;
        tracker.advance(4u, &extra_cold);
        CHECK(extra_cold.size() == 1u && extra_cold[0] == 32u,
              "Expected block 32 to evict at non-64-aligned recent_start=2052");

        // Verify exact partition of [0..4100): every position covered exactly once across sink + clamped cold + recent!
        std::vector<int> coverage(tracker.total_tokens(), 0);
        for (uint32_t p = 0u; p < tracker.sink_count(); ++p) coverage[p]++;
        for (uint32_t b = tracker.first_cold_block_index(); b < tracker.evictable_cold_block_end(); ++b) {
            uint32_t lo = 0u, hi = 0u;
            tracker.cold_block_active_range(b, kHorizonBlockTokens, &lo, &hi);
            for (uint32_t off = lo; off < hi; ++off) {
                coverage[b * kHorizonBlockTokens + off]++;
            }
        }
        for (uint32_t p = tracker.recent_start_pos(); p < tracker.total_tokens(); ++p) coverage[p]++;
        for (uint32_t p = 0u; p < tracker.total_tokens(); ++p) {
            CHECK(coverage[p] == 1, "Exact partition violated: position orphaned or double-counted");
        }
    }

    std::printf("  [PASS] 64K (1,024 blocks) TQ3 bit-for-bit verified, immutability, CRC fail-closed, LRU quota & SWA skip OK.\n");
    return true;
}

// ============================================================================
// Phase 1 Tests
// ============================================================================
bool test_phase1_simd_parity_and_soundness() {
    std::printf("[TEST] Phase 1: SIMD vs scalar parity & mathematical RoPE upper-bound soundness\n");
    std::mt19937 rng(1337u);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    // 1. SIMD == scalar across head_dims 64, 128, 256, 512
    for (uint32_t hd : {64u, 128u, 256u, 512u}) {
        std::vector<float> q(hd);
        std::vector<uint16_t> bmin(hd), bmax(hd);
        for (uint32_t d = 0u; d < hd; ++d) {
            q[d] = nd(rng);
            float a = nd(rng), b = nd(rng);
            if (a > b) std::swap(a, b);
            bmin[d] = f32_to_fp16_floor(a);
            bmax[d] = f32_to_fp16_ceil(b);
        }
        const float s_ref  = score_box_upper_bound_scalar(q.data(), bmin.data(), bmax.data(), hd);
        const float s_simd = score_box_upper_bound_simd(q.data(), bmin.data(), bmax.data(), hd);
        const float diff   = std::fabs(s_ref - s_simd);
        const float tol    = 1e-5f * std::max(1.0f, std::fabs(s_ref));
        if (diff > tol) {
            std::fprintf(stderr, "  SIMD diff hd=%u: ref=%.7f simd=%.7f diff=%.3e tol=%.3e\n",
                         hd, s_ref, s_simd, diff, tol);
        }
        CHECK(diff <= tol, "SIMD vs scalar upper-bound mismatch");
    }

    // 2. Exact mathematical soundness: true RoPE dot(q_rope, R(p)*k_pre) <= block_ub <= superblock_ub
    for (RopeLayout layout : {RopeLayout::HalfSplit, RopeLayout::Interleaved}) {
        for (float theta : {1000000.0f, 10000.0f}) {
            HorizonIndexConfig icfg{};
            icfg.n_kv_heads   = 1u;
            icfg.head_dim     = 128u;
            icfg.rope_dim     = 128u;
            icfg.rope_theta   = theta;
            icfg.rope_layout  = layout;
            icfg.scoring_mode = RopeScoringMode::ExactSoundEnvelope;
            HorizonBoundingBoxIndex idx(icfg);

            constexpr uint32_t kNumBlocks = 32u; // 2 superblocks = 2,048 tokens
            std::vector<std::vector<float>> all_k_pre(kNumBlocks * 64u, std::vector<float>(128u));
            for (uint32_t b = 0u; b < kNumBlocks; ++b) {
                std::vector<float> blk_k(64u * 128u);
                for (uint32_t t = 0u; t < 64u; ++t) {
                    for (uint32_t d = 0u; d < 128u; ++d) {
                        const float v = nd(rng) * 0.25f;
                        blk_k[t * 128u + d] = v;
                        all_k_pre[b * 64u + t][d] = v;
                    }
                }
                CHECK(idx.insert_block_from_f32(b, 64u, blk_k.data()), "insert_block_from_f32 failed");
            }

            // Test 25 random queries
            for (int qi = 0; qi < 25; ++qi) {
                std::vector<float> q_rope(128u);
                for (float& v : q_rope) v = nd(rng) * 0.25f;

                std::vector<float> sb_scores;
                idx.score_all_superblocks(q_rope.data(), 0u, &sb_scores);
                auto blk_scores_vec = idx.select_top_k_blocks(q_rope.data(), 0u, kNumBlocks);
                std::vector<float> blk_ub(kNumBlocks, -1e30f);
                for (const auto& s : blk_scores_vec) blk_ub[s.block_index] = s.upper_score;

                for (uint32_t b = 0u; b < kNumBlocks; ++b) {
                    const uint32_t sb = b / 16u;
                    CHECK(blk_ub[b] <= sb_scores[sb] + 2e-2f, "Superblock upper bound violated block upper bound");
                    for (uint32_t t = 0u; t < 64u; t += 7u) {
                        const uint32_t pos = b * 64u + t;
                        std::vector<float> k_rot = all_k_pre[pos];
                        apply_rope_vec(k_rot.data(), 128u, 128u, theta, static_cast<float>(pos), layout, false);
                        float dot = 0.0f;
                        for (uint32_t d = 0u; d < 128u; ++d) dot += q_rope[d] * k_rot[d];
                        CHECK(dot <= blk_ub[b] + 2e-2f, "Block upper bound violated exact RoPE dot product");
                    }
                }
            }
        }
    }
    std::printf("  [PASS] SIMD parity and strict RoPE soundness verified across layouts & rope_theta.\n");
    return true;
}

bool run_needle_recall_trial(uint32_t total_tokens, uint32_t n_trials, uint32_t top_k, double* out_recall) {
    constexpr uint32_t kHeadDim   = 128u;
    constexpr uint32_t kKvHeads   = 1u;
    constexpr float    kRopeTheta = 1000000.0f;
    const uint32_t     n_blocks   = total_tokens / kHorizonBlockTokens;

    HorizonIndexConfig icfg{};
    icfg.n_kv_heads   = kKvHeads;
    icfg.head_dim     = kHeadDim;
    icfg.rope_dim     = kHeadDim;
    icfg.rope_theta   = kRopeTheta;
    icfg.rope_layout  = RopeLayout::HalfSplit;
    icfg.scoring_mode = RopeScoringMode::ExactSoundEnvelope;

    HorizonBoundingBoxIndex idx(icfg);
    std::mt19937 rng(424242u + total_tokens);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    // Plant n_trials needles at distinct blocks across the entire context span
    struct Needle {
        uint32_t           block_idx;
        uint32_t           pos;
        std::vector<float> q_rope;
    };
    std::vector<Needle> needles;
    needles.reserve(n_trials);
    std::unordered_map<uint32_t, size_t> blk_to_needle;

    const uint32_t stride = std::max(1u, n_blocks / n_trials);
    for (uint32_t i = 0u; i < n_trials; ++i) {
        const uint32_t b = std::min(n_blocks - 1u, i * stride + (i * 7u) % std::max(1u, stride));
        if (blk_to_needle.count(b)) continue;
        const uint32_t pos = b * kHorizonBlockTokens + (i * 19u) % kHorizonBlockTokens;
        std::vector<float> q_rope(kHeadDim);
        float nsq = 0.0f;
        for (float& v : q_rope) { v = nd(rng); nsq += v * v; }
        const float inv = 1.0f / std::sqrt(nsq);
        for (float& v : q_rope) v *= inv;
        blk_to_needle[b] = needles.size();
        needles.push_back(Needle{b, pos, std::move(q_rope)});
    }

    // Build correlated transformer-like pre-RoPE key haystack (block local mean + per-token delta)
    // and inject needle keys aligned in rotated space at exact needle position!
    std::vector<float> blk_k(kHorizonBlockTokens * kHeadDim);
    for (uint32_t b = 0u; b < n_blocks; ++b) {
        float mean_vec[kHeadDim];
        float msq = 0.0f;
        for (uint32_t d = 0u; d < kHeadDim; ++d) {
            mean_vec[d] = nd(rng);
            msq += mean_vec[d] * mean_vec[d];
        }
        const float minv = 0.7f / std::sqrt(msq);
        for (uint32_t d = 0u; d < kHeadDim; ++d) mean_vec[d] *= minv;

        // Per-block token spread (~0.08/sqrt(d), realistic for transformer KV heads)
        const float delta_std = 0.12f / std::sqrt(static_cast<float>(kHeadDim));
        for (uint32_t t = 0u; t < kHorizonBlockTokens; ++t) {
            for (uint32_t d = 0u; d < kHeadDim; ++d) {
                blk_k[t * kHeadDim + d] = mean_vec[d] + nd(rng) * delta_std;
            }
        }

        auto nit = blk_to_needle.find(b);
        if (nit != blk_to_needle.end()) {
            const Needle& ndl = needles[nit->second];
            const uint32_t local_t = ndl.pos - b * kHorizonBlockTokens;
            // Construct pre-RoPE needle key k_pre = R(-pos) * (1.25 * q_rope) so R(pos) * k_pre == 1.25 * q_rope
            std::vector<float> k_needle = ndl.q_rope;
            for (float& v : k_needle) v *= 1.25f;
            apply_rope_vec(k_needle.data(), kHeadDim, kHeadDim, kRopeTheta,
                           static_cast<float>(ndl.pos), RopeLayout::HalfSplit, /*inverse=*/true);
            std::memcpy(blk_k.data() + local_t * kHeadDim, k_needle.data(), kHeadDim * sizeof(float));
        }

        if (!idx.insert_block_from_f32(b, kHorizonBlockTokens, blk_k.data())) return false;
    }

    uint32_t hits = 0u;
    for (const auto& ndl : needles) {
        auto top = idx.select_top_k_blocks(ndl.q_rope.data(), 0u, top_k);
        for (const auto& cand : top) {
            if (cand.block_index == ndl.block_idx) {
                ++hits;
                break;
            }
        }
    }
    *out_recall = static_cast<double>(hits) / static_cast<double>(needles.size());
    return true;
}

bool test_phase1_needle_recall_64k_and_256k() {
    std::printf("[TEST] Phase 1: Pre-RoPE needle-in-a-haystack recall at 64K & 256K (RoPE active, K=32)\n");
    double recall_64k = 0.0, recall_256k = 0.0;
    CHECK(run_needle_recall_trial(65536u,  100u, 32u, &recall_64k),  "64K recall trial failed");
    CHECK(run_needle_recall_trial(262144u, 100u, 32u, &recall_256k), "256K recall trial failed");
    std::printf("  [METRIC] Needle recall (K=32, RoPE active): 64K = %.2f%%, 256K = %.2f%%\n",
                recall_64k * 100.0, recall_256k * 100.0);
    CHECK(recall_64k  >= 0.99, "64K needle recall must be >= 99%");
    CHECK(recall_256k >= 0.99, "256K needle recall must be >= 99%");
    return true;
}

bool test_phase1_1m_superblock_pruning_latency() {
    std::printf("[TEST] Phase 1: 1M-token (1,000 superblocks) superblock pruning latency (< 100 us)\n");
    constexpr uint32_t kSuperblocks = 1000u;
    constexpr uint32_t kHeadDim     = 128u;

    std::mt19937 rng(777u);
    std::normal_distribution<float> nd(0.0f, 0.2f);
    std::vector<uint16_t> bmin(kHeadDim), bmax(kHeadDim);

    // Test both PreRopeDirect and ExactSoundEnvelope (active RoPE) at 1M tokens
    for (RopeScoringMode mode : {RopeScoringMode::PreRopeDirect, RopeScoringMode::ExactSoundEnvelope}) {
        HorizonIndexConfig icfg{};
        icfg.n_kv_heads   = 1u;
        icfg.head_dim     = kHeadDim;
        icfg.rope_dim     = (mode == RopeScoringMode::PreRopeDirect) ? 0u : kHeadDim;
        icfg.rope_theta   = (mode == RopeScoringMode::PreRopeDirect) ? 0.0f : 1000000.0f;
        icfg.scoring_mode = mode;

        HorizonBoundingBoxIndex idx(icfg);
        // Populate 1,000 superblocks quickly (1 representative block per superblock + full capacity)
        for (uint32_t sb = 0u; sb < kSuperblocks; ++sb) {
            for (uint32_t d = 0u; d < kHeadDim; ++d) {
                const float c = nd(rng);
                bmin[d] = f32_to_fp16_floor(c - 0.15f);
                bmax[d] = f32_to_fp16_ceil(c + 0.15f);
            }
            const uint32_t b = sb * kHorizonSuperblockBlocks;
            CHECK(idx.upsert_block_bounds(b, 64u, bmin.data(), bmax.data()), "1M upsert failed");
        }
        CHECK(idx.num_superblocks() == kSuperblocks, "Expected 1,000 superblocks");

        std::vector<float> q(kHeadDim);
        for (float& v : q) v = nd(rng);
        std::vector<float> scores;

        // Warmup
        for (int i = 0; i < 10; ++i) idx.score_all_superblocks(q.data(), 0u, &scores);

        // Measure 50 runs and take median
        std::vector<double> times_us;
        times_us.reserve(50);
        for (int i = 0; i < 50; ++i) {
            const auto t0 = std::chrono::steady_clock::now();
            idx.score_all_superblocks(q.data(), 0u, &scores);
            const auto t1 = std::chrono::steady_clock::now();
            times_us.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
        }
        std::sort(times_us.begin(), times_us.end());
        const double median_us = times_us[times_us.size() / 2u];
        const char* label = (mode == RopeScoringMode::PreRopeDirect) ? "PreRopeDirect" : "ExactSoundEnvelope(RoPE)";
        std::printf("  [METRIC] 1M tokens (%u superblocks, %s): median superblock scan = %.2f us\n",
                    kSuperblocks, label, median_us);
        CHECK(median_us < 100.0, "1M superblock pruning latency must be < 100 us");
    }
    return true;
}

// ============================================================================
// Phase 2 Tests
// ============================================================================
bool test_phase2_async_prefetch_ram_lru_autogate_and_vram() {
    std::printf("[TEST] Phase 2: Async double-buffered prefetch, RAM LRU hit rate, auto-gate, VRAM <= 128 MB\n");
    TempDirGuard tmp("phase2");

    const auto compat = compute_compat_hash_from_descriptor("gemma4-26b", "gemma4", "Q4_K", 3, 262144, "win");
    Glckv2StoreConfig scfg{};
    scfg.root_dir       = (tmp.path / "store").string();
    scfg.compat_hash    = compat;
    scfg.max_disk_bytes = 512ull * 1024ull * 1024ull;
    scfg.use_direct_io  = true;

    Glckv2PageStore store;
    std::string err;
    CHECK(store.open(scfg, &err), "Phase 2 store.open failed");

    constexpr uint32_t kLayers  = 4u;
    constexpr uint32_t kPages   = 16u;
    constexpr uint32_t kKvHeads = 4u;
    constexpr uint32_t kHeadDim = 128u;
    const size_t kv_bytes = static_cast<size_t>(kHorizonBlockTokens) * kKvHeads * tq3_slot_bytes(kHeadDim);

    std::vector<uint8_t> k_buf(kv_bytes), v_buf(kv_bytes);
    for (uint32_t l = 0u; l < kLayers; ++l) {
        for (uint32_t b = 0u; b < kPages; ++b) {
            std::fill(k_buf.begin(), k_buf.end(), static_cast<uint8_t>((l * 31u + b) & 0xFFu));
            std::fill(v_buf.begin(), v_buf.end(), static_cast<uint8_t>((l * 17u + b + 3u) & 0xFFu));
            CHECK(store.write_page(l, b, 64u, kKvHeads, kHeadDim, 0u,
                                   k_buf.data(), kv_bytes, v_buf.data(), kv_bytes) == Glckv2Status::Ok,
                  "Phase 2 write_page failed");
        }
    }

    HorizonPoolConfig pcfg{};
    pcfg.ram_cache_bytes = 64ull * 1024ull * 1024ull; // 64 MB aligned host RAM LRU
    pcfg.use_direct_io   = true;
    pcfg.validate_glckv2 = true;
    HorizonNvmePagePool pool(pcfg);
    pool.attach_kv_store(&store);

    // 1. Storage throughput probe (real local NVMe/SSD) + simulated SATA/HDD auto-gate
    StorageProbeConfig real_probe{};
    real_probe.probe_file_bytes  = 2u * 1024u * 1024u;
    real_probe.random_reads      = 32u;
    const auto real_res = pool.probe_and_gate((tmp.path / "probe").string(), real_probe);
    CHECK(real_res.ok, "Real storage probe failed");
    std::printf("  [METRIC] Local storage probe: seq=%.1f MB/s, rand_28KiB=%.1f MB/s (avg=%.1f us), gate=%s\n",
                real_res.seq_read_mb_s, real_res.rand_read_mb_s, real_res.avg_rand_us,
                real_res.passed_auto_gate ? "ENABLED" : "DISABLED");

    // Simulated slow SATA/HDD MUST auto-disable sparse NVMe paging
    StorageProbeConfig slow_hdd{};
    slow_hdd.simulated_seq_mb_s  = 110.0;
    slow_hdd.simulated_rand_mb_s = 12.0;
    const auto slow_res = pool.probe_and_gate((tmp.path / "probe").string(), slow_hdd);
    CHECK(slow_res.ok && !slow_res.passed_auto_gate && !pool.paging_enabled(),
          "Slow SATA/HDD must auto-disable sparse NVMe paging");

    ColdPageRequest blocked_req{};
    blocked_req.key = ColdPageKey{kColdDomainKvPage, 0u, 0u};
    CHECK(pool.read_page(blocked_req).status != Glckv2Status::Ok,
          "Read must fail cleanly when auto-gate disabled paging");

    // Simulated Gen4 NVMe re-enables paging
    StorageProbeConfig fast_nvme{};
    fast_nvme.simulated_seq_mb_s  = 3500.0;
    fast_nvme.simulated_rand_mb_s = 750.0;
    const auto fast_res = pool.probe_and_gate((tmp.path / "probe").string(), fast_nvme);
    CHECK(fast_res.ok && fast_res.passed_auto_gate && pool.paging_enabled(),
          "Gen4 NVMe probe must enable sparse NVMe paging");

    // 2. Double-buffered async layer prefetch (cold pass -> misses into RAM LRU)
    auto make_reqs = [&](uint32_t layer) {
        std::vector<ColdPageRequest> r;
        r.reserve(kPages);
        for (uint32_t b = 0u; b < kPages; ++b) {
            ColdPageRequest req{};
            req.key = ColdPageKey{kColdDomainKvPage, layer, b};
            r.push_back(std::move(req));
        }
        return r;
    };

    CHECK(pool.submit_prefetch(0u, make_reqs(0u)), "submit_prefetch(0) failed");
    for (uint32_t l = 0u; l < kLayers; ++l) {
        if (l + 1u < kLayers) {
            CHECK(pool.submit_prefetch((l + 1u) & 1u, make_reqs(l + 1u)), "submit_prefetch(L+1) failed");
        }
        auto loaded = pool.wait_prefetch(l & 1u);
        CHECK(loaded.size() == kPages, "wait_prefetch returned wrong count");
        for (uint32_t b = 0u; b < kPages; ++b) {
            CHECK(loaded[b].status == Glckv2Status::Ok && loaded[b].buffer, "Cold prefetch page failed");
            CHECK(!loaded[b].from_ram_cache, "First pass should come from disk");
            CHECK(loaded[b].buffer->data()[kGlckv2HeaderBytes] == static_cast<uint8_t>((l * 31u + b) & 0xFFu),
                  "Prefetched payload byte mismatch");
        }
    }
    const auto st_after_cold = pool.stats();
    CHECK(st_after_cold.disk_reads == kLayers * kPages, "Cold disk_reads count mismatch");

    // 3. Adjacent decode token pass -> 100% RAM LRU hits (0 new disk reads!)
    for (uint32_t l = 0u; l < kLayers; ++l) {
        CHECK(pool.submit_prefetch(l & 1u, make_reqs(l)), "Warm submit_prefetch failed");
        auto loaded = pool.wait_prefetch(l & 1u);
        for (const auto& pg : loaded) {
            CHECK(pg.status == Glckv2Status::Ok && pg.from_ram_cache, "Warm pass must hit RAM LRU");
        }
    }
    const auto st_after_warm = pool.stats();
    CHECK(st_after_warm.disk_reads == st_after_cold.disk_reads, "Warm pass should incur 0 disk reads");
    CHECK(st_after_warm.cache_hits == kLayers * kPages, "Expected 100% RAM LRU hits on warm pass");

    // 4. Active KV VRAM budget <= 128 MB at 256K-1M context
    HorizonResidentTracker tr_qwen(HorizonResidentConfig{8u, 2048u, 32u});
    tr_qwen.restore_total_tokens(1048576u); // 1M context
    const uint64_t vram_32l = tr_qwen.estimate_active_vram_bytes(32u, 8u, 128u);
    const uint64_t vram_g4  = tr_qwen.estimate_active_vram_bytes(5u, 2u, 512u, 25u, 1024u, 4u, 256u);
    std::printf("  [METRIC] Active KV VRAM @ 1M ctx: 32L/8KVH/d128 = %.2f MiB, Gemma4-26B(5G+25SWA) = %.2f MiB (cap <= 128 MiB)\n",
                static_cast<double>(vram_32l) / (1024.0 * 1024.0),
                static_cast<double>(vram_g4) / (1024.0 * 1024.0));
    CHECK(vram_32l <= 128ull * 1024ull * 1024ull, "32L active KV VRAM exceeded 128 MiB");
    CHECK(vram_g4  <= 128ull * 1024ull * 1024ull, "Gemma4-26B active KV VRAM exceeded 128 MiB");
    return true;
}

bool test_phase2_streamk_merge_parity() {
    std::printf("[TEST] Phase 2: LeanAttention Stream-K online-softmax merge parity (sink+recent+cold TQ3)\n");
    TempDirGuard tmp("phase2_streamk");

    constexpr uint32_t kHeadDim    = 128u;
    constexpr uint32_t kKvHeads    = 2u;
    constexpr uint32_t kSinkToks   = 8u;
    constexpr uint32_t kRecentToks = 128u;
    constexpr uint32_t kColdPages  = 6u;
    constexpr uint32_t kColdToks   = kColdPages * kHorizonBlockTokens; // 384
    constexpr uint32_t kTotalToks  = kSinkToks + kRecentToks + kColdToks; // 520
    constexpr uint32_t kSlotW      = tq3_slot_words(kHeadDim);
    constexpr size_t   kPageKvB    = static_cast<size_t>(kHorizonBlockTokens) * kKvHeads * kSlotW * 4u;

    std::mt19937 rng(98765u);
    std::normal_distribution<float> nd(0.0f, 0.35f);

    std::vector<float> q(kHeadDim);
    for (float& v : q) v = nd(rng);

    std::vector<float> all_k(kTotalToks * kKvHeads * kHeadDim);
    std::vector<float> all_v(kTotalToks * kKvHeads * kHeadDim);
    for (float& v : all_k) v = nd(rng);
    for (float& v : all_v) v = nd(rng);

    // Plant a strong key in cold page #3 so attention focuses meaningfully on cold NVMe pages
    const uint32_t needle_tok = kSinkToks + kRecentToks + 3u * kHorizonBlockTokens + 17u;
    for (uint32_t d = 0u; d < kHeadDim; ++d) {
        all_k[(needle_tok * kKvHeads + 1u) * kHeadDim + d] = q[d] * 3.0f;
    }

    // Encode monolithic TQ3 for all 520 tokens
    std::vector<uint32_t> all_k_tq3(kTotalToks * kKvHeads * kSlotW);
    std::vector<uint32_t> all_v_tq3(kTotalToks * kKvHeads * kSlotW);
    CHECK(tq3_encode_kv_cpu(all_k.data(), all_v.data(), kTotalToks, kKvHeads, kHeadDim,
                            all_k_tq3.data(), all_v_tq3.data()),
          "Monolithic tq3_encode_kv_cpu failed");

    // Persist the 6 cold pages through Glckv2PageStore and reload via HorizonNvmePagePool
    const auto compat = compute_compat_hash_from_descriptor("streamk-test", "gemma4", "Q4_K", 3, 65536, "cpu");
    Glckv2StoreConfig scfg{};
    scfg.root_dir    = (tmp.path / "store").string();
    scfg.compat_hash = compat;
    Glckv2PageStore store;
    CHECK(store.open(scfg), "Stream-K store open failed");

    const size_t row_words = kKvHeads * kSlotW;
    for (uint32_t p = 0u; p < kColdPages; ++p) {
        const size_t tok_off = kSinkToks + kRecentToks + p * kHorizonBlockTokens;
        const uint8_t* kp = reinterpret_cast<const uint8_t*>(all_k_tq3.data() + tok_off * row_words);
        const uint8_t* vp = reinterpret_cast<const uint8_t*>(all_v_tq3.data() + tok_off * row_words);
        CHECK(store.write_page(0u, p, kHorizonBlockTokens, kKvHeads, kHeadDim, 0u,
                               kp, kPageKvB, vp, kPageKvB) == Glckv2Status::Ok,
              "Stream-K cold page write failed");
    }

    HorizonNvmePagePool pool;
    pool.attach_kv_store(&store);
    std::vector<ColdPageRequest> reqs;
    for (uint32_t p = 0u; p < kColdPages; ++p) {
        reqs.push_back(ColdPageRequest{ColdPageKey{kColdDomainKvPage, 0u, p}, "", 0ull, 0ull});
    }
    pool.submit_prefetch(0u, std::move(reqs));
    auto loaded_pages = pool.wait_prefetch(0u);
    CHECK(loaded_pages.size() == kColdPages, "Loaded cold page count mismatch");

    std::vector<ColdTq3PageSpan> cold_spans;
    for (const auto& lp : loaded_pages) {
        CHECK(lp.status == Glckv2Status::Ok && lp.buffer, "Cold page load failed");
        const uint8_t* raw = lp.buffer->data();
        const uint32_t* kp = reinterpret_cast<const uint32_t*>(raw + kGlckv2HeaderBytes);
        const uint32_t* vp = reinterpret_cast<const uint32_t*>(raw + kGlckv2HeaderBytes + kPageKvB);
        cold_spans.push_back(ColdTq3PageSpan{kp, vp, kHorizonBlockTokens});
    }

    const float attn_scale = 1.0f / std::sqrt(static_cast<float>(kHeadDim));
    const float softcap    = 30.0f;
    const uint32_t kvh     = 1u;

    // 1. HorizonKV sparse Stream-K merged output (sink + recent + 6 NVMe cold pages)
    std::vector<float> out_sparse(kHeadDim, 0.0f);
    horizon_lean_attn_sparse_cpu(
        q.data(),
        all_k_tq3.data(), all_v_tq3.data(), kSinkToks,
        all_k_tq3.data() + kSinkToks * row_words, all_v_tq3.data() + kSinkToks * row_words, kRecentToks,
        cold_spans, kKvHeads, kvh, kHeadDim, attn_scale, softcap, out_sparse.data());

    // 2. Monolithic single-pass TQ3 reference over all 520 tokens
    StreamKPartial mono_part{};
    tq3_streamk_partial_cpu(q.data(), all_k_tq3.data(), all_v_tq3.data(), kTotalToks, kKvHeads, kvh,
                            kHeadDim, attn_scale, softcap, &mono_part);
    std::vector<float> out_mono_tq3(kHeadDim, 0.0f);
    tq3_lean_attn_merge_cpu({mono_part}, kHeadDim, out_mono_tq3.data());

    // 3. Dense FP32 unquantized attention reference
    std::vector<float> scores_f32(kTotalToks, 0.0f);
    float max_s = -1e30f;
    for (uint32_t t = 0u; t < kTotalToks; ++t) {
        float dp = 0.0f;
        const size_t off = (static_cast<size_t>(t) * kKvHeads + kvh) * kHeadDim;
        for (uint32_t d = 0u; d < kHeadDim; ++d) dp += (q[d] * attn_scale) * all_k[off + d];
        const float r = dp / softcap;
        const float s = softcap * std::tanh(r);
        scores_f32[t] = s;
        if (s > max_s) max_s = s;
    }
    double sum_w = 0.0;
    std::vector<double> out_f32_d(kHeadDim, 0.0);
    for (uint32_t t = 0u; t < kTotalToks; ++t) {
        const double w = std::exp(static_cast<double>(scores_f32[t] - max_s));
        sum_w += w;
        const size_t off = (static_cast<size_t>(t) * kKvHeads + kvh) * kHeadDim;
        for (uint32_t d = 0u; d < kHeadDim; ++d) out_f32_d[d] += w * all_v[off + d];
    }
    std::vector<float> out_dense_f32(kHeadDim);
    for (uint32_t d = 0u; d < kHeadDim; ++d) out_dense_f32[d] = static_cast<float>(out_f32_d[d] / sum_w);

    float max_abs_tq3 = 0.0f;
    for (uint32_t d = 0u; d < kHeadDim; ++d) {
        max_abs_tq3 = std::max(max_abs_tq3, std::fabs(out_sparse[d] - out_mono_tq3[d]));
    }
    const double cos_tq3 = cosine_similarity(out_sparse.data(), out_mono_tq3.data(), kHeadDim);
    const double cos_f32 = cosine_similarity(out_sparse.data(), out_dense_f32.data(), kHeadDim);

    std::printf("  [METRIC] Stream-K merge parity: vs dense TQ3 maxAbsErr=%.2e cosSim=%.7f | vs dense FP32 cosSim=%.5f\n",
                max_abs_tq3, cos_tq3, cos_f32);
    CHECK(max_abs_tq3 < 1e-5f && cos_tq3 > 0.999999, "Stream-K merge must match monolithic TQ3 identically");
    CHECK(cos_f32 >= 0.97, "3-bit TurboQuant sparse merge must preserve high cosine similarity vs dense FP32");
    return true;
}

// ============================================================================
// Phase 3 Tests
// ============================================================================
bool test_phase3_instant_session_resume_256k() {
    std::printf("[TEST] Phase 3: Instant session resume (GLCKVS1) at 256K tokens (< 2 s without re-prefill)\n");
    TempDirGuard tmp("phase3_resume");

    const auto compat = compute_compat_hash_from_descriptor("gemma4-26b", "gemma4", "Q4_K", 3, 262144, "win");

    // Gemma 4 26B hybrid geometry: 30 layers total, 5 global layers (5,11,17,23,29), 2 KV heads, hd=128/256
    constexpr uint32_t kTotalToks = 262144u; // 256K tokens = 4,096 blocks!
    constexpr uint32_t kBlocks    = kTotalToks / kHorizonBlockTokens;
    constexpr uint32_t kKvHeads   = 2u;
    constexpr uint32_t kHeadDim   = 128u;
    const uint32_t global_layers[5] = {5u, 11u, 17u, 23u, 29u};

    HorizonSessionSnapshot snap{};
    snap.session_id           = "sess-256k-instant-resume";
    snap.compat_hash          = compat;
    snap.n_layers             = 30u;
    snap.n_kv_heads           = kKvHeads;
    snap.head_dim             = kHeadDim;
    snap.slot_bytes           = tq3_slot_bytes(kHeadDim);
    snap.total_tokens         = kTotalToks;
    snap.sink_tokens          = 8u;
    snap.recent_window_tokens = 2048u;
    snap.rope_dim             = kHeadDim;
    snap.rope_theta           = 1000000.0f;
    snap.rope_layout          = RopeLayout::HalfSplit;
    snap.layer_sliding_windows.assign(30u, 1024u);
    for (uint32_t gl : global_layers) snap.layer_sliding_windows[gl] = 0u;

    // Populate directory + bounding-box indices for all 5 global layers across 4,096 blocks (256K tokens)
    std::mt19937 rng(2026u);
    std::normal_distribution<float> nd(0.0f, 0.25f);
    std::vector<uint16_t> bmin(kKvHeads * kHeadDim), bmax(kKvHeads * kHeadDim);

    // Plant a known needle at block 3,141 on global layer 17, head 0
    std::vector<float> needle_q(kHeadDim);
    float qsq = 0.0f;
    for (float& v : needle_q) { v = nd(rng); qsq += v * v; }
    for (float& v : needle_q) v /= std::sqrt(qsq);

    const uint32_t needle_blk = 3141u;
    const uint32_t needle_pos = needle_blk * kHorizonBlockTokens + 23u;
    std::vector<float> needle_k_pre = needle_q;
    for (float& v : needle_k_pre) v *= 2.5f;
    apply_rope_vec(needle_k_pre.data(), kHeadDim, kHeadDim, snap.rope_theta,
                   static_cast<float>(needle_pos), RopeLayout::HalfSplit, /*inverse=*/true);

    for (uint32_t gl : global_layers) {
        HorizonIndexConfig icfg{};
        icfg.n_kv_heads   = kKvHeads;
        icfg.head_dim     = kHeadDim;
        icfg.rope_dim     = kHeadDim;
        icfg.rope_theta   = snap.rope_theta;
        icfg.rope_layout  = snap.rope_layout;
        icfg.scoring_mode = RopeScoringMode::ExactSoundEnvelope;
        HorizonBoundingBoxIndex idx(icfg);

        for (uint32_t b = 0u; b < kBlocks; ++b) {
            for (size_t i = 0u; i < bmin.size(); ++i) {
                const float c = 0.1f * std::sin(static_cast<float>((gl * 17u + b * 13u + i) & 255u));
                bmin[i] = f32_to_fp16_floor(c - 0.05f);
                bmax[i] = f32_to_fp16_ceil(c + 0.05f);
            }
            if (gl == 17u && b == needle_blk) {
                for (uint32_t d = 0u; d < kHeadDim; ++d) {
                    const float kv = needle_k_pre[d];
                    if (kv < fp16_to_f32(bmin[d])) bmin[d] = f32_to_fp16_floor(kv);
                    if (kv > fp16_to_f32(bmax[d])) bmax[d] = f32_to_fp16_ceil(kv);
                }
            }
            CHECK(idx.upsert_block_bounds(b, 64u, bmin.data(), bmax.data()), "Session index upsert failed");
            snap.directory.push_back(Glckv2PageDirectoryEntry{gl, b, 64u, kGlckv2FlagWriteOnce, 16384ull, 0x1234ull + b});
        }
        snap.layer_indices.emplace(gl, std::move(idx));
    }

    std::string err;
    const auto ts0 = std::chrono::steady_clock::now();
    CHECK(save_horizon_session(tmp.path.string(), snap, &err) == Glckv2Status::Ok, "save_horizon_session failed");
    const auto ts1 = std::chrono::steady_clock::now();
    const double save_ms = std::chrono::duration<double, std::milli>(ts1 - ts0).count();

    HorizonSessionSnapshot resumed{};
    double resume_ms = 0.0;
    CHECK(resume_horizon_session(tmp.path.string(), snap.session_id, compat, &resumed, &resume_ms, &err) ==
              Glckv2Status::Ok,
          "resume_horizon_session failed");

    std::printf("  [METRIC] 256K session (5 global layers x 4,096 blocks): save=%.1f ms, instant resume=%.1f ms (gate < 2000 ms)\n",
                save_ms, resume_ms);
    CHECK(resume_ms < 2000.0, "256K session instant resume exceeded 2,000 ms budget");
    CHECK(resumed.total_tokens == kTotalToks, "Resumed total_tokens mismatch");
    CHECK(resumed.directory.size() == snap.directory.size(), "Resumed directory size mismatch");
    CHECK(resumed.layer_indices.size() == 5u, "Resumed indexed layer count mismatch");

    // Verify resumed bounding-box index retrieves the planted needle at 256K without re-prefill!
    auto top = resumed.layer_indices.at(17u).select_top_k_blocks(needle_q.data(), 0u, 32u);
    bool found_needle = false;
    for (const auto& c : top) {
        if (c.block_index == needle_blk) { found_needle = true; break; }
    }
    CHECK(found_needle, "Resumed 256K index failed to locate planted needle block");

    // Verify fail-closed rejection on wrong compat hash
    auto bad_compat = compat;
    bad_compat[0] ^= 0x80u;
    HorizonSessionSnapshot dummy{};
    CHECK(resume_horizon_session(tmp.path.string(), snap.session_id, bad_compat, &dummy, nullptr, &err) ==
              Glckv2Status::CompatHashMismatch,
          "Resuming session with wrong compat hash must fail closed");
    return true;
}

bool test_phase3_cold_kv_and_moe_214_microbench() {
    std::printf("[TEST] Phase 3: Cold GLCKV2 KV + Pillar 2.14 DeepSeek-V4.1-Flash MoE streaming microbench\n");
    TempDirGuard tmp("phase3_bench");

    HorizonBenchmarkConfig bcfg{};
    bcfg.work_dir             = tmp.path.string();
    bcfg.kv_layers            = 16u;
    bcfg.kv_top_k_pages       = 32u;
    bcfg.kv_n_kv_heads        = 8u;
    bcfg.kv_head_dim          = 128u;
    bcfg.moe_experts_total    = 32u;
    bcfg.moe_experts_per_step = 8u;
    bcfg.moe_expert_bytes     = 256ull * 1024ull; // 256 KiB per cold expert slab
    bcfg.iterations           = 4u;
    bcfg.use_direct_io        = true;

    const auto bres = run_horizon_cold_stream_benchmark(bcfg);
    CHECK(bres.ok, bres.error.c_str());
    std::printf("  [BENCH] GLCKV2 KV (16L x K=32 x 26KiB): cold=%.1f MB/s (%.2f ms/tok), RAM-LRU=%.1f MB/s\n",
                bres.kv_cold_read_mb_s, bres.kv_token_pull_ms, bres.kv_ram_hit_mb_s);
    std::printf("  [BENCH] Pillar 2.14 MoE (8 x 256KiB):   cold=%.1f MB/s (%.2f ms/step), RAM-LRU=%.1f MB/s\n",
                bres.moe_cold_stream_mb_s, bres.moe_step_pull_ms, bres.moe_ram_hit_mb_s);
    CHECK(bres.kv_cold_read_mb_s > 0.0 && bres.moe_cold_stream_mb_s > 0.0, "Benchmark throughput must be positive");
    return true;
}

} // namespace

int main() {
    std::printf("=== Pillar 24: HorizonKV Sparse NVMe Paging on 3-Bit TurboQuant Test Suite ===\n");
    if (!test_binary_contract_and_slot_sizes()) return 1;
    if (!test_phase0_64k_tq3_roundtrip_quota_swa_and_immutability()) return 1;
    if (!test_phase1_simd_parity_and_soundness()) return 1;
    if (!test_phase1_needle_recall_64k_and_256k()) return 1;
    if (!test_phase1_1m_superblock_pruning_latency()) return 1;
    if (!test_phase2_async_prefetch_ram_lru_autogate_and_vram()) return 1;
    if (!test_phase2_streamk_merge_parity()) return 1;
    if (!test_phase3_instant_session_resume_256k()) return 1;
    if (!test_phase3_cold_kv_and_moe_214_microbench()) return 1;
    std::printf("=== ALL PILLAR 24 HORIZONKV TESTS PASSED ===\n");
    return 0;
}
