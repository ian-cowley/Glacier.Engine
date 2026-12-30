#pragma once

#include "strix/strix_link.h"

#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace strix::proxy {

struct ModelManifestEntry {
    std::string              id;
    std::vector<std::string> aliases;
    std::vector<std::string> cmd;            // argv array; never passed to shell
    std::string              health_url;
    std::string              upstream_host;  // normalized IPv4 ("localhost" -> "127.0.0.1")
    int                      upstream_port = 0;
    std::string              health_path   = "/health";
    double                   vram_gb       = 0.0;
    int                      idle_unload_sec      = -1; // -1 = inherit default; 0 = disable eviction
    int                      upstream_timeout_sec = -1; // -1 = inherit default; positive clamped to [5, 3600]
    bool                     pinned               = false;
};

struct ModelManifest {
    std::vector<ModelManifestEntry> models;
};

bool parse_model_manifest_json(const std::string& json_text,
                               ModelManifest&     out_manifest,
                               std::string*       out_err = nullptr);
bool load_model_manifest_file(const std::string& path,
                              ModelManifest&     out_manifest,
                              std::string*       out_err = nullptr);

struct SupervisorConfig {
    int         idle_unload_sec          = 300;
    int         startup_timeout_sec      = 60;
    int         max_loaded_models        = 1;
    int         drain_timeout_sec        = 120;
    int         upstream_timeout_sec     = 300;
    int         max_wait_queue           = 16;
    int         graceful_stop_timeout_ms = 10000;
    int         health_poll_interval_ms  = 100;
    std::string admin_api_key;
};

enum class SlotState {
    Sleeping,
    Loading,
    Ready,
    Draining,
    Stopping
};

const char* slot_state_to_string(SlotState s) noexcept;

struct SlotStatusSnapshot {
    std::string model_id;
    SlotState   state      = SlotState::Sleeping;
    int         in_flight  = 0;
    int64_t     pid        = 0;
    bool        pinned     = false;
};

struct SupervisorStatsSnapshot {
    uint64_t                        total_spawns    = 0;
    uint64_t                        total_evictions = 0;
    std::string                     overall_status  = "sleeping"; // "sleeping", "loading", "ready"
    std::vector<SlotStatusSnapshot> slots;
};

class LazyModelSupervisor {
public:
    struct ChildProcess;
    struct ModelSlot;
    struct SpawnOutcome;

    class ModelLease {
    public:
        ModelLease() = default;
        ~ModelLease();
        ModelLease(const ModelLease&) = delete;
        ModelLease& operator=(const ModelLease&) = delete;
        ModelLease(ModelLease&& other) noexcept;
        ModelLease& operator=(ModelLease&& other) noexcept;

        bool               valid() const noexcept { return sup_ != nullptr && slot_ != nullptr; }
        const std::string& model_id() const noexcept { return model_id_; }
        const std::string& upstream_host() const noexcept { return upstream_host_; }
        int                upstream_port() const noexcept { return upstream_port_; }
        int                upstream_timeout_sec() const noexcept { return upstream_timeout_sec_; }
        void               release() noexcept;

    private:
        friend class LazyModelSupervisor;
        ModelLease(LazyModelSupervisor*      sup,
                   std::shared_ptr<ModelSlot> slot,
                   std::string                model_id,
                   std::string                upstream_host,
                   int                        upstream_port,
                   int                        upstream_timeout_sec);

        LazyModelSupervisor*       sup_                  = nullptr;
        std::shared_ptr<ModelSlot> slot_;
        std::string                model_id_;
        std::string                upstream_host_;
        int                        upstream_port_        = 0;
        int                        upstream_timeout_sec_ = 300;
    };

    LazyModelSupervisor(ModelManifest manifest, SupervisorConfig cfg);
    ~LazyModelSupervisor();

    LazyModelSupervisor(const LazyModelSupervisor&) = delete;
    LazyModelSupervisor& operator=(const LazyModelSupervisor&) = delete;

    // Stops the background reaper thread and gracefully terminates all running children.
    void shutdown();

    // Handles HTTP requests forwarded over StrixLink-PQ (never spawns on /health or /v1/models).
    bool handle_http_request(const strix::link::LinkServerRequest& req,
                             strix::link::LinkResponseWriter&      writer,
                             const std::string&                    peer_str = "");

    SupervisorStatsSnapshot stats_snapshot() const;

    // Helper for tests and diagnostics.
    static bool is_pid_alive(int64_t pid);

private:
    const ModelManifestEntry* resolve_model_locked(const std::string& requested_model,
                                                   bool               allow_default) const;
    int effective_idle_unload_sec(const ModelManifestEntry& entry) const noexcept;
    int effective_upstream_timeout_sec(const ModelManifestEntry& entry) const noexcept;

    bool ensure_model_ready(const ModelManifestEntry& entry,
                            ModelLease&               out_lease,
                            int&                      out_http_status,
                            int&                      out_retry_after,
                            std::string&              out_err);

    void release_lease(const std::shared_ptr<ModelSlot>& slot) noexcept;
    void reaper_loop();
    void stop_slot_locked(std::unique_lock<std::mutex>&     lk,
                          const std::shared_ptr<ModelSlot>& slot,
                          bool                              count_eviction);

    bool handle_health(strix::link::LinkResponseWriter& writer);
    bool handle_models(strix::link::LinkResponseWriter& writer);
    bool handle_admin_unload(const strix::link::LinkServerRequest& req,
                             strix::link::LinkResponseWriter&      writer);
    bool handle_admin_load(const strix::link::LinkServerRequest& req,
                           strix::link::LinkResponseWriter&      writer);
    bool check_admin_auth(const strix::link::LinkServerRequest& req,
                          strix::link::LinkResponseWriter&      writer) const;

    std::string available_models_json_locked() const;

    mutable std::mutex                                          mu_;
    std::condition_variable                                     cv_;
    ModelManifest                                               manifest_;
    SupervisorConfig                                            cfg_;
    std::unordered_map<std::string, std::shared_ptr<ModelSlot>> slots_;
    int                                                         pending_waiters_ = 0;
    uint64_t                                                    total_spawns_    = 0;
    uint64_t                                                    total_evictions_ = 0;
    bool                                                        stopping_        = false;
    bool                                                        shutdown_done_   = false;
    std::thread                                                 reaper_thread_;
};

} // namespace strix::proxy
