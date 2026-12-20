#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace strix::ds41 {

// Binary header for precomputed N-gram hash tables (engram_hash_meta.bin).
// Generated offline once from tokenizer.json + config.json via scripts/build_engram_meta.py.
#pragma pack(push, 1)
struct StrixEngramMetaHeader {
    char     magic[8];             // "STRIXEN1"
    uint32_t version;              // 1
    uint32_t n_layers;             // 2 (L1, L14)
    uint32_t max_ngram_size;       // 4 (2-gram, 3-gram, 4-gram)
    uint32_t n_heads;              // 8
    uint32_t vocab_size;           // 129280
    uint32_t compressed_vocab_size;// 99092
    uint32_t pad_id;               // compressed ID of engram_pad_token_id (2)
    uint32_t head_dim;             // 256
    uint32_t layer_ids[2];         // [1, 14]
    uint32_t reserved[4];
};
static_assert(sizeof(StrixEngramMetaHeader) == 64, "StrixEngramMetaHeader must be 64 bytes");
#pragma pack(pop)

// Deterministic N-gram rolling hash state mirroring inference/engram.py NgramHashState.
class Ds41NgramHasher {
public:
    static constexpr int64_t kDeadToken = -1;

    bool load_meta(const std::string& meta_path, std::string* err = nullptr);
    bool load_meta_memory(const uint8_t* data, size_t size, std::string* err = nullptr);

    bool loaded() const noexcept { return !token_map_.empty(); }
    uint32_t n_hash_cols() const noexcept {
        return (hdr_.max_ngram_size > 1u) ? ((hdr_.max_ngram_size - 1u) * hdr_.n_heads) : 0u;
    }
    uint32_t head_dim() const noexcept { return hdr_.head_dim; }
    bool has_layer(uint32_t layer_id) const noexcept { return layer_index(layer_id) >= 0; }

    void reset();
    void rollback(uint32_t keep_pos);

    // Records compressed tokens for [start_pos .. start_pos + B) once per step, then computes
    // [B * n_hash_cols] bucket indices for the specified target layer (L1 or L14).
    // If record_tokens is false (e.g. querying multiple layers on the same node after recording once),
    // skips mutating comp_cache_.
    bool compute_hashes(uint32_t layer_id,
                        const uint32_t* token_ids,
                        uint32_t B,
                        uint32_t start_pos,
                        std::vector<int64_t>& out_hashes,
                        bool record_tokens = true,
                        std::string* err = nullptr);

private:
    int layer_index(uint32_t layer_id) const noexcept;

    StrixEngramMetaHeader hdr_{};
    std::vector<uint32_t> token_map_;    // [vocab_size]
    std::vector<int64_t>  multipliers_;  // [n_layers * max_ngram_size]
    std::vector<int64_t>  primes_;       // [n_layers * (max_ngram_size - 1) * n_heads]
    std::vector<int64_t>  offsets_;      // [n_layers * (max_ngram_size - 1) * n_heads]
    std::vector<int64_t>  comp_cache_;   // [pos] compressed token IDs
};

// Direct NVMe random-read reader for 101.5 GB Engram safetensors tables (zero full-file mmap).
class Ds41EngramTable {
public:
    Ds41EngramTable();
    ~Ds41EngramTable();

    Ds41EngramTable(const Ds41EngramTable&) = delete;
    Ds41EngramTable& operator=(const Ds41EngramTable&) = delete;

    bool open(const std::string& safetensors_path, uint32_t layer_idx, std::string* err = nullptr);
    void close();
    bool is_open() const noexcept;

    uint64_t num_embeddings() const noexcept { return num_embeddings_; }
    uint32_t head_dim() const noexcept { return head_dim_; }

    // Configure raw-row RAM cache budget in bytes before open() (default: STRIX_ENGRAM_CACHE_MB or 1024 MiB).
    void set_cache_budget_bytes(size_t bytes) noexcept {
        cache_budget_override_ = bytes;
        has_cache_budget_override_ = true;
    }
    uint64_t cache_hits() const noexcept;
    uint64_t cache_lookups() const noexcept;

    // Looks up n_cols bucket rows per token (hash_ids: [B * n_cols]) via deduplicated cache + parallel
    // overlapped/pread I/O, dequantizing FP8 E4M3FN x UE8M0 into out_embeds [B * n_cols * head_dim].
    bool lookup(const int64_t* hash_ids,
                uint32_t B,
                uint32_t n_cols,
                std::vector<float>& out_embeds,
                std::string* err = nullptr) const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    uint32_t layer_idx_ = 0u;
    uint64_t num_embeddings_ = 0u;
    uint32_t head_dim_ = 256u;
    uint32_t scale_cols_ = 8u;
    uint64_t weight_data_off_ = 0u;
    uint64_t scale_data_off_ = 0u;
    std::string scale_dtype_;
    size_t cache_budget_override_ = 0u;
    bool has_cache_budget_override_ = false;
};

} // namespace strix::ds41
