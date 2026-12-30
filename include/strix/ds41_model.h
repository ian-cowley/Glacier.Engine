#pragma once

#include "strix/horizon_kv.h"
#include "strix/htq2_format.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace strix::ds41 {

struct Ds41Config {
    uint32_t dim = 5120u;
    uint32_t moe_inter_dim = 2304u;
    uint32_t n_layers = 40u;
    uint32_t n_routed_experts = 384u;
    uint32_t n_hot_experts = 224u;
    uint32_t topk = 6u;
    uint32_t hc_mult = 4u;
    uint32_t vocab_size = 129280u;
    uint32_t sliding_window = 128u;
    uint32_t kv_head_dim = 512u;
    uint32_t index_n_heads = 32u;
    uint32_t index_head_dim = 128u;
    uint32_t index_topk = 512u;
    uint32_t candidate_source_layer = 20u;
    uint32_t candidate_topk_blocks = 2048u;
    uint32_t candidate_block_size = 8u;
    float    routed_scaling_factor = 1.5f;
    float    swiglu_limit = 10.0f;

    float    rope_theta = 10000.0f;
    float    compress_rope_theta = 160000.0f;
    uint32_t original_seq_len = 65536u;
    float    rope_factor = 16.0f;
    float    beta_fast = 32.0f;
    float    beta_slow = 1.0f;

    std::array<uint32_t, 4> kv_source_layers = {2u, 8u, 14u, 20u};
    std::array<uint32_t, 8> index_source_layers = {2u, 8u, 14u, 20u, 24u, 28u, 32u, 36u};
    std::array<uint32_t, 2> engram_layers = {1u, 14u};
    std::array<uint32_t, 3> dspark_target_layers = {37u, 38u, 39u};
    std::array<uint32_t, 40> compress_ratios = {
        0u, 0u,
        2u, 2u, 2u, 2u, 2u, 2u, 2u, 2u, 2u, 2u, 2u, 2u, 2u, 2u, 2u, 2u, 2u, 2u,
        1u, 1u, 1u, 1u, 1u, 1u, 1u, 1u, 1u, 1u, 1u, 1u, 1u, 1u, 1u, 1u, 1u, 1u, 1u, 1u
    };

    // Balanced 14 / 16 / 10 PP=3 boundaries:
    //   Stage 1 (.200):  L0..13  (14 layers; L2, L8 KV/Idx local, 54.6 GB in 62.6 GiB RAM+VRAM)
    //   Stage 2 (.108):  L14..29 (16 layers; L14, L20 local -> pushed on Hop 2)
    //   Stage 3 (.101):  L30..39 + DSpark (10 layers + mirrored L20 delta + [37,38,39] DSpark)
    std::array<uint32_t, 3> stage_layer_counts = {14u, 16u, 10u};

    uint32_t compress_ratio_for(uint32_t layer_id) const noexcept {
        return (layer_id < compress_ratios.size()) ? compress_ratios[layer_id] : 0u;
    }
    bool is_kv_source(uint32_t layer_id) const noexcept {
        for (uint32_t l : kv_source_layers) if (l == layer_id) return true;
        return false;
    }
    uint32_t kv_source_for(uint32_t layer_id) const noexcept {
        if (compress_ratio_for(layer_id) == 0u) return UINT32_MAX;
        uint32_t best = UINT32_MAX;
        for (uint32_t l : kv_source_layers) {
            if (l <= layer_id) best = l;
        }
        return best;
    }
    bool is_index_source(uint32_t layer_id) const noexcept {
        for (uint32_t l : index_source_layers) if (l == layer_id) return true;
        return false;
    }
};

struct Ds41TensorView {
    std::string dtype; // "F8_E4M3", "F8_E8M0", "BF16", "F32", "I8", "F16"
    std::vector<int64_t> shape;
    const uint8_t* ptr = nullptr;
    size_t nbytes = 0;
};

// Cross-platform read-only mmap container + JSON header index for raw safetensors files.
class Ds41SafetensorsFile {
public:
    Ds41SafetensorsFile();
    ~Ds41SafetensorsFile();

    Ds41SafetensorsFile(const Ds41SafetensorsFile&) = delete;
    Ds41SafetensorsFile& operator=(const Ds41SafetensorsFile&) = delete;
    Ds41SafetensorsFile(Ds41SafetensorsFile&& other) noexcept;
    Ds41SafetensorsFile& operator=(Ds41SafetensorsFile&& other) noexcept;

    bool open(const std::string& path, std::string* err = nullptr);
    void close();

    const Ds41TensorView* find(const std::string& name) const;
    size_t num_tensors() const noexcept { return tensors_.size(); }
    size_t file_bytes() const noexcept { return mapped_size_; }

    void advise_prefault() const;
    void advise_release() const;

private:
    struct MappedRegion;
    std::unique_ptr<MappedRegion> mapping_;
    size_t mapped_size_ = 0;
    size_t data_start_ = 0;
    std::unordered_map<std::string, Ds41TensorView> tensors_;
};

// Resident hot STRIXE2 mmap + optional on-demand cold STRIXE2 fallback file for one layer.
class Ds41ExpertLayer {
public:
    Ds41ExpertLayer();
    ~Ds41ExpertLayer();

    Ds41ExpertLayer(const Ds41ExpertLayer&) = delete;
    Ds41ExpertLayer& operator=(const Ds41ExpertLayer&) = delete;

    bool open(const std::string& hot_path,
              const std::string& cold_path = "",
              std::string* err = nullptr);
    void close();

    uint32_t layer_id() const noexcept { return hdr_.layer_id; }
    void set_key_namespace(uint32_t ns) noexcept { key_namespace_ = ns; }
    uint32_t cache_key_id() const noexcept { return hdr_.layer_id + key_namespace_; }
    uint32_t dim() const noexcept { return hdr_.dim; }
    uint32_t inter_dim() const noexcept { return hdr_.inter_dim; }
    uint32_t n_total_experts() const noexcept { return hdr_.n_total_experts; }
    uint32_t n_hot_experts() const noexcept { return hdr_.n_hot_experts; }
    uint32_t n_cold_experts() const noexcept { return hdr_.n_cold_experts; }
    uint32_t n_loaded_cold_experts() const noexcept { return static_cast<uint32_t>(cold_to_logical_.size()); }
    int32_t cold_expert_id(uint32_t slot) const noexcept {
        return (slot < cold_to_logical_.size()) ? static_cast<int32_t>(cold_to_logical_[slot]) : -1;
    }
    size_t   expert_stride_bytes() const noexcept { return hdr_.expert_stride_bytes; }

    const float* gate_bias() const noexcept { return gate_bias_.data(); }
    int32_t hot_slot(uint32_t eid) const noexcept {
        return (eid < logical_to_hot_.size()) ? logical_to_hot_[eid] : -1;
    }
    int32_t hot_expert_id(uint32_t slot) const noexcept {
        return (slot < hot_to_logical_.size()) ? static_cast<int32_t>(hot_to_logical_[slot]) : -1;
    }
    int32_t cold_slot(uint32_t eid) const noexcept {
        return (eid < logical_to_cold_.size()) ? logical_to_cold_[eid] : -1;
    }
    bool is_htq1_expert(uint32_t eid) const noexcept;

    // Returns direct pointer inside hot or cold mmap (zero syscalls, zero allocations).
    const uint8_t* get_expert_ptr(uint32_t eid) const noexcept;
    const uint8_t* get_expert_ptr(uint32_t eid, std::vector<uint8_t>& cold_scratch) const;

    // Pillar 2.20: Attach a shared HorizonNvmePagePool(kColdDomainMoeExpert) for cold STRIXE2/STRIXE3
    // slab streaming (4K-aligned direct/async NVMe I/O + pinned Host RAM LRU + double-buffered lookahead).
    // When `unmap_cold_mmap` is true, releases any cold mmap so cold experts use 0 bytes of mmap RSS.
    bool attach_horizon_cold_pool(horizon::HorizonNvmePagePool* pool,
                                  const std::string& cold_path,
                                  bool unmap_cold_mmap = true,
                                  std::string* err = nullptr);
    void detach_horizon_cold_pool() noexcept;
    bool has_horizon_cold_pool() const noexcept;
    bool has_cold_mmap() const noexcept;

    // Double-buffered async lookahead prefetch for cold experts on this layer (slot_id = 0 or 1).
    bool prefetch_cold_experts_async(uint32_t slot_id, const uint32_t* expert_ids, uint32_t count) const;
    size_t wait_cold_experts_async(uint32_t slot_id) const;

    struct ColdStreamStats {
        uint64_t cold_moe_hits       = 0;
        uint64_t cold_moe_misses     = 0;
        double   cold_moe_nvme_mb_s  = 0.0;
        bool     auto_gate_enabled   = false;
        uint64_t cold_moe_bytes_read = 0;
    };
    ColdStreamStats cold_stream_stats() const noexcept;

    void advise_prefault_hot() const;
    void advise_prefault_cold() const;
    void advise_prefault() const;
    void advise_release() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    StrixExpertFileHeader hdr_{};
    uint32_t key_namespace_ = 0u;
    std::vector<float> gate_bias_;
    std::vector<int32_t> logical_to_hot_;
    std::vector<uint32_t> hot_to_logical_;
    std::vector<int32_t> logical_to_cold_;
    std::vector<uint32_t> cold_to_logical_;
};

} // namespace strix::ds41
