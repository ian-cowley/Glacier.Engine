#pragma once

#include "strix/neuralese.h"
#include "strix/strix_link.h"

#include <atomic>
#include <chrono>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace strix::team {

// ---------------------------------------------------------------------------
// Zero-dependency JSON helpers (UTF-8 safe, top-level aware)
// ---------------------------------------------------------------------------
std::string json_escape(const std::string& s);
std::string parse_json_string(const std::string& s, size_t& pos);
size_t      find_matching_delim(const std::string& s, size_t open_pos, char open_ch, char close_ch);
size_t      skip_json_value(const std::string& s, size_t pos);
bool        find_top_level_value(const std::string& obj, const std::string& target_key, std::string& out_raw);
std::string get_json_str(const std::string& obj, const std::string& key, const std::string& def = "");
double      get_json_num(const std::string& obj, const std::string& key, double def);
bool        get_json_bool(const std::string& obj, const std::string& key, bool def, bool* found = nullptr);
std::vector<std::string> get_json_str_array(const std::string& obj, const std::string& key);

// Rewrite or insert top-level `"model"` field in an OpenAI JSON request body.
std::string rewrite_json_model_field(const std::string& body, const std::string& new_model);

// Extract content, reasoning_content, usage raw JSON, and error message from an OpenAI chat completion JSON.
void extract_chat_completion_fields(const std::string& resp_json,
                                    std::string&       out_content,
                                    std::string&       out_reasoning,
                                    std::string&       out_usage_raw,
                                    std::string&       out_error);

// Compute sticky affinity key from X-Agent-Id header, top-level JSON "user", or hash of first system prompt.
std::string extract_affinity_key(const std::string& x_agent_id_header, const std::string& body);

// ---------------------------------------------------------------------------
// Cross-platform HTTP/1.1 + StrixLink-PQ v1 client (keep-alive pooled, SSE)
// ---------------------------------------------------------------------------
struct ParsedUrl {
    std::string scheme;    // "http" or "strixs"
    std::string host;
    int         port = 80;
    std::string base_path; // "" or "/prefix" (no trailing slash)
    bool        valid = false;

    bool is_strixs() const { return scheme == "strixs"; }
};

ParsedUrl parse_http_url(const std::string& url);

struct HttpRequest {
    std::string method = "POST";
    std::string base_url;         // e.g. "http://192.0.2.108:8085" or "strixs://192.0.2.108:8091"
    std::string path = "/";       // appended to base_url's base_path
    std::string body;
    std::string content_type = "application/json";
    std::string bearer_token;
    std::vector<std::pair<std::string, std::string>> extra_headers;
    int         connect_timeout_ms = 2000;
    int         read_timeout_ms    = 300000;
    bool        keep_alive         = true;
    // Optional StrixLink-PQ v1 credentials (required when base_url uses strixs://)
    const strix::link::Psk* link_psk      = nullptr;
    bool                    link_compress = true;
    // Optional cooperative cancellation flag (used by straggler hedging)
    std::shared_ptr<std::atomic<bool>> cancel_flag;
};

struct HttpResponse {
    bool        transport_ok      = false;
    bool        cancelled         = false;
    bool        reused_connection = false;
    int         status_code       = 0;
    std::string content_type;
    std::string body;
    std::string error;
    double      latency_ms        = 0.0;
    double      handshake_ms      = 0.0;
    uint64_t    raw_bytes_sent    = 0;
    uint64_t    wire_bytes_sent   = 0;
    uint64_t    raw_bytes_recv    = 0;
    uint64_t    wire_bytes_recv   = 0;
};

struct HttpStreamResult {
    bool        transport_ok      = false;
    bool        headers_received  = false;
    bool        aborted_by_cb     = false;
    bool        reused_connection = false;
    int         status_code       = 0;
    std::string content_type;
    std::string error;
    double      latency_ms        = 0.0;
    double      handshake_ms      = 0.0;
    uint64_t    raw_bytes_sent    = 0;
    uint64_t    wire_bytes_sent   = 0;
    uint64_t    raw_bytes_recv    = 0;
    uint64_t    wire_bytes_recv   = 0;
};

// Return false from HeaderCallback to abort before body streaming (e.g., to trigger 5xx failover).
using HttpHeaderCallback = std::function<bool(int status_code, const std::string& content_type, bool is_sse)>;
// Return false from ChunkCallback to stop streaming (e.g., client disconnected).
using HttpChunkCallback  = std::function<bool(const char* data, size_t len)>;

// Ensure platform socket subsystem is initialized (no-op on POSIX, WSAStartup once on Windows).
bool ensure_sockets_initialized();

// Clear idle sockets in the global HTTP/1.1 keep-alive connection pool.
void clear_http_keepalive_pool();

HttpResponse     http_request(const HttpRequest& req);
HttpStreamResult http_proxy_stream(const HttpRequest&        req,
                                   const HttpHeaderCallback& on_headers,
                                   const HttpChunkCallback&  on_chunk);

// ---------------------------------------------------------------------------
// Team configuration & concurrent router
// ---------------------------------------------------------------------------
enum class RoutingStrategy {
    LeastBusy,
    Priority,
    RoundRobin,
    Fastest
};

const char*     strategy_to_string(RoutingStrategy s);
RoutingStrategy strategy_from_string(const std::string& s);

struct TeamSecurityConfig {
    std::string      psk_file;
    std::string      psk_env;
    bool             compress = true;
    strix::link::Psk psk;
};

struct TeamMemberConfig {
    std::string              id;
    std::string              role = "worker";
    std::vector<std::string> aliases;
    std::string              backend = "http"; // "local", "http", or "strixs"
    std::string              base_url;
    std::string              model;
    std::string              api_key;
    std::string              description;
    int                      max_concurrency     = 1;
    int                      timeout_sec         = 300;
    int                      startup_timeout_sec = 60;
    int                      priority            = 10;
    bool                     enabled             = true;

    // Optional per-member StrixLink-PQ v1 security override
    std::string              psk_file;
    std::string              psk_env;
    bool                     compress = true;
    strix::link::Psk         psk;

    bool is_strixs() const {
        if (backend == "strixs") return true;
        return parse_http_url(base_url).is_strixs();
    }
};

struct TeamConfig {
    std::string                       team_name              = "strix-team";
    RoutingStrategy                   default_strategy       = RoutingStrategy::LeastBusy;
    strix::neuralese::NeuraleseMode   default_neuralese      = strix::neuralese::NeuraleseMode::Off;
    int                               unhealthy_cooldown_sec = 15;
    TeamSecurityConfig                security;
    std::vector<TeamMemberConfig>     members;
};

bool parse_team_config_json(const std::string& json_text, TeamConfig& out_cfg, std::string* out_err = nullptr);
bool load_team_config_file(const std::string& path, TeamConfig& out_cfg, std::string* out_err = nullptr);

struct MemberStatusSnapshot {
    TeamMemberConfig config;
    std::string      transport; // "local", "http", or "strixs (X25519+ML-KEM-768+ChaCha20-Poly1305)"
    bool             healthy         = true;
    bool             warm            = true;
    std::string      health_status;
    std::string      loaded_model;
    int              in_flight       = 0;
    uint64_t         total_requests  = 0;
    uint64_t         errors          = 0;
    double           last_latency_ms = 0.0;
    double           avg_latency_ms  = 0.0;
    double           ewma_latency_ms = 0.0;
    double           ewma_tok_s      = 0.0;
    uint64_t         raw_bytes_tx    = 0;
    uint64_t         wire_bytes_tx   = 0;
    uint64_t         raw_bytes_rx    = 0;
    uint64_t         wire_bytes_rx   = 0;
    double           wire_bytes_saved_pct = 0.0;
    int64_t          cooldown_rem_ms = 0;
    std::string      last_error;
};

struct RouteDecision {
    bool             found          = false;
    bool             allow_failover = false;
    bool             member_warm    = true;
    TeamMemberConfig member;
    std::string      matched_by; // "direct", "alias", "role", "sticky", "pool", "fastest", "local_fallback"
};

struct LocalChatResult {
    bool        ok          = false;
    int         status_code = 200;
    std::string response_json;
    std::string error;
};

using LocalChatFn         = std::function<LocalChatResult(const std::string& req_body, const TeamMemberConfig& member)>;
using DispatchEventCallback = std::function<void(const std::string& event_name, const std::string& data_json)>;

class TeamRouter {
public:
    struct MemberState;

    class Lease {
    public:
        Lease() = default;
        ~Lease();
        Lease(const Lease&) = delete;
        Lease& operator=(const Lease&) = delete;
        Lease(Lease&& other) noexcept;
        Lease& operator=(Lease&& other) noexcept;

        bool                    valid() const { return decision_.found && state_ != nullptr; }
        const RouteDecision&    decision() const { return decision_; }
        const TeamMemberConfig& member() const { return decision_.member; }

        void record_wire_stats(uint64_t raw_tx, uint64_t wire_tx,
                               uint64_t raw_rx, uint64_t wire_rx);

        void finish(bool               ok,
                    double             latency_ms,
                    const std::string& error_msg            = "",
                    bool               mark_unhealthy_on_fail = true,
                    int                completion_tokens    = 0);

    private:
        friend class TeamRouter;
        Lease(TeamRouter*                   router,
              std::shared_ptr<MemberState>  state,
              RouteDecision                 decision,
              std::string                   affinity_key);

        TeamRouter*                  router_ = nullptr;
        std::shared_ptr<MemberState> state_;
        RouteDecision                decision_;
        std::string                  affinity_key_;
        bool                         finished_ = false;
    };

    TeamRouter() = default;

    bool load_from_file(const std::string& path, std::string* out_err = nullptr);
    bool load_from_json(const std::string& json_text, std::string* out_err = nullptr);
    bool reload(const std::string& override_path = "", std::string* out_err = nullptr);

    // Optional CLI/external fallback PSK for strixs:// members if team.json omits security.psk_file/psk_env.
    void             set_default_link_psk(const strix::link::Psk& psk, bool compress = true);
    strix::link::Psk effective_link_psk(const TeamMemberConfig& member) const;
    strix::link::Psk cluster_link_psk() const;

    bool                            enabled() const;
    std::string                     config_path() const;
    std::string                     team_name() const;
    RoutingStrategy                 default_strategy() const;
    strix::neuralese::NeuraleseMode default_neuralese() const;

    // Acquire a routing lease (atomically increments member in_flight; released automatically by Lease).
    // Supports "team", "swarm", "auto", "fastest", direct id, "team/<id>", role, alias, and optional local fallback.
    Lease acquire_route(const std::string&                     requested_model,
                        const std::string&                     affinity_key      = "",
                        const std::unordered_set<std::string>& excluded_ids      = {},
                        bool                                   fallback_to_local = false);

    // Acquire a lease ONLY if an idle healthy member (in_flight < max_concurrency) exists outside excluded_ids,
    // preferring the fastest idle member (used by straggler hedging).
    Lease acquire_idle_fastest_route(const std::unordered_set<std::string>& excluded_ids);

    // Acquire a soft-preferred healthy & idle member lease (returns invalid Lease if unhealthy/busy/disabled).
    Lease acquire_preferred_idle_route(const std::string& preferred_id,
                                       const std::string& affinity_key = "");

    // Explicitly mark a member healthy or unhealthy (useful for tests & probes).
    void mark_member_health(const std::string& member_id,
                            bool               healthy,
                            const std::string& error_msg = "",
                            int                cooldown_sec_override = -1);

    // Explicitly mark a member warm (weights loaded) or sleeping (lazy proxy idle).
    void mark_member_warm(const std::string& member_id,
                          bool               warm,
                          const std::string& loaded_model = "");

    // Computes effective first-byte / read timeout in ms, elevating to startup_timeout_sec when waking a sleeping peer.
    static int effective_read_timeout_ms(const RouteDecision& decision);

    // Actively probe all enabled remote HTTP / StrixLink-PQ members in parallel (/health -> /v1/models fallback).
    void probe_all_members(int connect_timeout_ms = 1500, int read_timeout_ms = 3000);

    // Snapshots & JSON formatters for HTTP endpoints.
    std::vector<MemberStatusSnapshot> status_snapshot() const;
    std::string                       build_team_status_json() const;
    std::string                       build_models_json(const std::string& local_model_id = "qwen4-35b-a3b") const;

    // Execute POST /v1/team/dispatch (parallel fan-out, optional NSL v1 Neuralese, hedging & synthesis).
    // Returns HTTP status code (200 or 400) and response JSON body.
    // When on_event is non-null, emits live SSE milestones: dispatch_start, worker_done, synthesis_start, complete.
    std::pair<int, std::string> dispatch(const std::string&           req_body,
                                         const LocalChatFn&           local_fn,
                                         const DispatchEventCallback& on_event = nullptr);

private:
    void record_wire_stats_internal(const std::shared_ptr<MemberState>& state,
                                    uint64_t raw_tx, uint64_t wire_tx,
                                    uint64_t raw_rx, uint64_t wire_rx);

    void release_lease(const std::shared_ptr<MemberState>& state,
                       const std::string&                  affinity_key,
                       bool                                ok,
                       double                              latency_ms,
                       const std::string&                  error_msg,
                       bool                                mark_unhealthy_on_fail,
                       int                                 completion_tokens);

    std::shared_ptr<MemberState> select_best_candidate_locked(
        const std::vector<std::shared_ptr<MemberState>>& candidates,
        const std::string&                               affinity_key,
        const std::unordered_set<std::string>&           excluded_ids,
        std::chrono::steady_clock::time_point            now,
        std::string&                                     out_matched_by,
        bool                                             force_fastest = false);

    mutable std::mutex                            mu_;
    bool                                          enabled_ = false;
    std::string                                   config_path_;
    TeamConfig                                    config_;
    strix::link::Psk                              fallback_psk_;
    bool                                          fallback_compress_ = true;
    std::vector<std::shared_ptr<MemberState>>     states_;
    std::unordered_map<std::string, std::string>  sticky_map_;
    uint64_t                                      rr_cursor_ = 0;
};

} // namespace strix::team
