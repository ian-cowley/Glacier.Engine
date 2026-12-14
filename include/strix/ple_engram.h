#pragma once

#include "strix/gguf.h"

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace strix {

struct PleConfig {
    int32_t  ple_layer        = 1;      // blk.1
    int32_t  ngram_size       = 3;      // 3-gram (bigram + trigram)
    int32_t  heads_per_ngram  = 8;      // 8 heads per n-gram order -> 16 total heads
    int32_t  head_dim         = 128;    // 16 * 128 = 2048 embedding dim
    int32_t  conv_kernel      = 4;      // causal depthwise conv kernel=4, dilation=ngram_size=3 -> 9 history slots
    int32_t  eos_token_id     = 248044; // qwen4exp.ple.eos_token_id (pad/im_end boundary cut!)
    int32_t  image_token_id   = 248056; // qwen4exp.ple.image_token_id
    uint64_t multipliers[3]   = {23703573157769ULL, 20109073645365ULL, 8052911324071ULL};
    uint64_t head_offsets[16] = {
        0ULL, 10000019ULL, 20000098ULL, 30000201ULL,
        40000322ULL, 50000461ULL, 60000602ULL, 70000771ULL,
        80000960ULL, 90001183ULL, 100001412ULL, 110001659ULL,
        120001912ULL, 130002173ULL, 140002444ULL, 150002747ULL
    };
    uint64_t head_vocab_sizes[16] = {
        10000019ULL, 10000079ULL, 10000103ULL, 10000121ULL,
        10000139ULL, 10000141ULL, 10000169ULL, 10000189ULL,
        10000223ULL, 10000229ULL, 10000247ULL, 10000253ULL,
        10000261ULL, 10000271ULL, 10000303ULL, 10000339ULL
    };

    int32_t total_heads() const { return (ngram_size - 1) * heads_per_ngram; }
    int32_t emb_dim() const { return total_heads() * head_dim; }
    int32_t conv_history_slots() const { return (conv_kernel - 1) * ngram_size; } // (4-1)*3 = 9
};

// Exact Qwen4-35B-A3B 64-bit multiply/XOR rolling n-gram hash with EOS boundary cut propagation.
// prev_oldest_first holds [t_{p-2}, t_{p-1}] (use -1 for missing predecessors before pos 0).
// Note: token == eos_token_id does NOT cut its own predecessors (matches qwen4exp.cpp:1345-1369).
void ple_compute_ngram_rows(const PleConfig& cfg,
                            int32_t token,
                            const int32_t* prev_oldest_first,
                            int32_t n_prev,
                            int64_t* out_rows_16);

// Zero-copy mmap PLE Engram table manager with rolling predecessor state, speculative snapshot/restore,
// MADV_WILLNEED async prefetching, and AVX-512 Q8_0 / FP8 E4M3FN dequant directly into Vulkan UMA staging memory.
class PleEngramEngine {
public:
    // Qwen4-35B-A3B official fixed BF16 scalar for FP8 E4M3FN PLE Engram tables (0x3C0F = 143 / 16384).
    static constexpr float kQwen4PleFp8Scale = 8.72802734375e-3f;

    PleEngramEngine() = default;
    ~PleEngramEngine();

    PleEngramEngine(const PleEngramEngine&) = delete;
    PleEngramEngine& operator=(const PleEngramEngine&) = delete;

    // Bind to the loaded GgufArchive containing `per_layer_token_embd.weight`.
    // Supports Q8_0 (136 B/row), FP8 E4M3FN stored as GgmlType::I8 (128 B/row), IQ4_NL (72 B/row), BF16, F16, and F32.
    bool init(const GgufArchive& archive, const PleConfig& cfg, std::string* err = nullptr);
    void destroy();

    bool is_enabled() const { return table_ptr_ != nullptr || direct_enabled_; }
    bool is_direct() const { return direct_enabled_; }
    bool is_fp8_e4m3() const { return table_type_ == GgmlType::I8; }
    const PleConfig& config() const { return cfg_; }
    const uint8_t* table_base() const { return table_ptr_; }
    GgmlType table_type() const { return table_type_; }
    float table_scale() const { return table_scale_; }

    // Reset rolling predecessor window to [-1, -1] (start of conversation).
    void reset();

    // Snapshot / restore predecessor window for speculative tree/chain rollback.
    std::array<int32_t, 2> save_prev_window() const { return prev_; }
    void restore_prev_window(const std::array<int32_t, 2>& snap) { prev_ = snap; }

    // Compute 16 row indices for `token` given current predecessor window (without mutating prev_).
    void hash_token(int32_t token, int64_t out_rows[16]) const;

    // Compute 16 row indices for `token` using explicit predecessors [t_{-2}, t_{-1}] (for tree verify!).
    void hash_token_with_prev(int32_t token, const int32_t prev[2], int64_t out_rows[16]) const;

    // Commit an accepted token into the rolling predecessor window.
    void push_token(int32_t token);

    // Issue MADV_WILLNEED prefetch for a single token's 16 rows (call before GPU blk.0!).
    void prefetch_rows(const int64_t rows[16]) const;

    // Gather & dequantize 16 rows into dst_2048 (persistently mapped Vulkan UMA buffer).
    // Uses AVX-512 Q8_0 or FP8 E4M3FN kernel (with pre-scaled LUT/scalar fallback).
    void gather_to_host(const int64_t rows[16], float* dst_2048, bool parallel_cold = false) const;

    // Convenience: hash + gather for a contiguous batch of tokens (prefill or chain verify),
    // writing [n_tokens, 2048] floats into dst_batch. Updates prev_ only if advance_state == true.
    void gather_batch(const int32_t* tokens, int32_t n_tokens, float* dst_batch, bool advance_state = true);

    // Stateless batch hash + gather using explicit predecessor window `prev_in`,
    // optionally writing the resulting rolling predecessor window to `out_prev`.
    // Safe for concurrent background prefetch during GPU prefill of an earlier chunk.
    void gather_batch_with_prev(const int32_t* tokens,
                                int32_t n_tokens,
                                const std::array<int32_t, 2>& prev_in,
                                float* dst_batch,
                                std::array<int32_t, 2>* out_prev = nullptr) const;

    // Launch asynchronous gather_batch_with_prev into internal staging buffer for a future prefill chunk.
    void begin_prefetch_batch(const int32_t* tokens,
                              int32_t n_tokens,
                              const std::array<int32_t, 2>& prev_in);

    // Wait for any in-flight begin_prefetch_batch() to finish (no-op if none active).
    void wait_prefetch_batch();

    // If a completed/in-flight prefetch matches (tokens, chunk <= n_prefetched, prev_),
    // copies `chunk` rows into `dst_batch`, updates `prev_` if advance_state == true, and returns true.
    bool try_consume_prefetch_batch(const int32_t* tokens,
                                    int32_t chunk,
                                    float* dst_batch,
                                    bool advance_state = true);

    // Convenience for speculative tree verify: each node i has explicit parent_idx[i] (-1 = root after prev_).
    void gather_tree(const int32_t* tokens, const int32_t* parent_idx, int32_t n_nodes, float* dst_batch) const;

private:
    struct Impl;

    PleConfig                cfg_{};
    const uint8_t*           table_ptr_      = nullptr;
    bool                     direct_enabled_ = false;
    GgmlType                 table_type_     = GgmlType::Q8_0;
    int64_t                  total_rows_  = 0;
    float                    table_scale_ = 1.0f;
    std::array<int32_t, 2>   prev_        = {-1, -1};
    alignas(64) std::array<float, 256> fp8_lut_{};
    Impl*                    impl_        = nullptr;
};

} // namespace strix
