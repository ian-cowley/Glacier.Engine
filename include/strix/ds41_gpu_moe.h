#pragma once

#include "strix/ds41_runner.h"
#include "strix/horizon_kv.h"

#include <atomic>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>

namespace strix::ds41 {

struct Ds41ColdMoeConfig {
    std::string                 probe_dir;                                             // Directory for NVMe throughput auto-gate probe
    uint64_t                    ram_cache_bytes = horizon::kDefaultRamCacheBytes;      // Pinned/aligned Host RAM LRU cache budget
    bool                        use_direct_io   = true;                                // 4K-aligned Direct/Async I/O
    bool                        pin_ram_cache   = false;                               // Best-effort VirtualLock / mlock
    bool                        auto_gate       = true;                                // Auto-disable cold NVMe streaming on slow SATA/HDD
    horizon::StorageProbeConfig probe_cfg{};                                           // Optional probe thresholds / test overrides
};

struct Ds41ColdMoeStats {
    uint64_t cold_moe_hits             = 0;
    uint64_t cold_moe_misses           = 0;
    double   cold_moe_nvme_mb_s        = 0.0;
    bool     auto_gate_enabled         = false;
    uint64_t cold_moe_bytes_read       = 0;
    uint64_t cold_moe_evictions        = 0;
    uint64_t cold_moe_prefetch_batches = 0;
};

// Pillar 2.20: Unified multi-layer DS41 cold MoE slab streamer backed by HorizonNvmePagePool(kColdDomainMoeExpert).
// Provides 4K-aligned direct/async I/O, bounded Host RAM LRU, double-buffered layer L+1 lookahead prefetch,
// and storage throughput auto-gate while keeping existing in-RAM / mmap paths 100% backwards-compatible.
class Ds41HorizonColdMoeStreamer {
public:
    Ds41HorizonColdMoeStreamer() = default;
    ~Ds41HorizonColdMoeStreamer() = default;

    Ds41HorizonColdMoeStreamer(const Ds41HorizonColdMoeStreamer&) = delete;
    Ds41HorizonColdMoeStreamer& operator=(const Ds41HorizonColdMoeStreamer&) = delete;

    bool init(const Ds41ColdMoeConfig& cfg, std::string* err = nullptr);
    horizon::StorageProbeResult probe_and_gate(const std::string& dir,
                                               const horizon::StorageProbeConfig& probe_cfg = {});

    bool attach_layer(Ds41ExpertLayer& layer,
                      const std::string& cold_path,
                      bool unmap_cold_mmap = true,
                      std::string* err = nullptr);

    // Double-buffered layer L+1 lookahead prefetch (ping-pongs slot 0/1 via next_layer_id & 1u).
    bool prefetch_layer_lookahead(uint32_t next_layer_id, const uint32_t* expert_ids, uint32_t count);
    size_t wait_layer_lookahead(uint32_t layer_id);

    void clear_ram_cache();
    bool auto_gate_enabled() const noexcept;
    horizon::HorizonNvmePagePool* pool() const noexcept { return pool_.get(); }
    const horizon::StorageProbeResult& last_probe_result() const noexcept { return probe_result_; }
    Ds41ColdMoeStats stats() const noexcept;

private:
    Ds41ColdMoeConfig cfg_{};
    std::unique_ptr<horizon::HorizonNvmePagePool> pool_;
    horizon::StorageProbeResult probe_result_{};
    mutable std::mutex mu_;
    std::unordered_map<uint32_t, const Ds41ExpertLayer*> layers_;
    std::atomic<uint64_t> lookahead_disk_bytes_{0ULL};
    std::atomic<uint64_t> lookahead_disk_ns_{0ULL};
};

std::unique_ptr<Ds41HorizonColdMoeStreamer> create_ds41_horizon_cold_streamer(
    const Ds41ColdMoeConfig& cfg,
    std::string* err = nullptr);

std::unique_ptr<Ds41MoeBackend> create_ds41_vk_moe_backend(
    const std::string& shader_dir = "",
    int device_ord = 0,
    uint32_t max_vram_mb = 4096u,
    std::string* err = nullptr);

std::unique_ptr<Ds41MoeBackend> create_ds41_cuda_moe_backend(
    const std::string& lib_path = "",
    int device_ord = 0,
    uint32_t max_vram_mb = 9216u,
    std::string* err = nullptr,
    uint32_t dense_budget_mb = 0u);

Ds41DenseBackend* get_ds41_cuda_dense_backend(Ds41MoeBackend* moe_backend) noexcept;

} // namespace strix::ds41
