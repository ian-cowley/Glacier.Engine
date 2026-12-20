#pragma once

#include "strix/htq2_format.h"
#include "strix/strix_link.h"

#include <atomic>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace strix::ds41 {

struct Ds41PipePacket {
    StrixPipeFrameHeader  hdr{};
    std::vector<float>    residual;         // [B * 4 * 5120] floats
    std::vector<float>    pre_mix;          // optional [B * 4] floats carrying incoming hc_pre weights across stages
    std::vector<uint8_t>  l20_delta;        // [l20_slot_count * 356] bytes
    std::vector<uint8_t>  l20_state;        // optional packed L20 KV/Index/Candidates blob (Stage 2 -> Stage 3)
    bool                  has_sample_params = false;
    Ds41SampleParams      sample_params{};
    std::vector<uint32_t> token_ids;        // optional [B] token IDs for downstream Engram / MTP
    bool                  skip_lm_head = false;
    bool                  is_verify_spec = false;
};

// Encodes/decodes StrixPipeFrameHeader (18 B) + Q8_64 or BF16 residual + optional L20 delta + FNV1a-32 trailer.
class Ds41PipeCodec {
public:
    static constexpr size_t kResidualFloatsPerTok = 4u * 5120u; // 20,480
    static constexpr size_t kL20BytesPerSlot      = 356u;       // 288 + 68

    static void encode_frame(const Ds41PipePacket& pkt,
                             bool use_q8_64,
                             std::vector<uint8_t>& out_frame);

    static bool decode_frame(const uint8_t* frame_bytes,
                             size_t frame_len,
                             Ds41PipePacket& out_pkt,
                             std::string* err = nullptr);

    static void encode_verify_return(uint32_t seq_id,
                                     uint32_t start_pos,
                                     uint16_t batch_tokens,
                                     const uint8_t* payload,
                                     size_t payload_len,
                                     std::vector<uint8_t>& out_frame);

    static bool decode_verify_return(const uint8_t* frame_bytes,
                                     size_t frame_len,
                                     StrixPipeFrameHeader& out_hdr,
                                     std::vector<uint8_t>& out_payload,
                                     std::string* err = nullptr);

    static void encode_prefetch_engram(uint32_t seq_id,
                                       uint32_t start_pos,
                                       const uint32_t* token_ids,
                                       uint16_t batch_tokens,
                                       std::vector<uint8_t>& out_frame);

    static bool decode_prefetch_engram(const uint8_t* frame_bytes,
                                       size_t frame_len,
                                       uint32_t& out_seq_id,
                                       uint32_t& out_start_pos,
                                       std::vector<uint32_t>& out_token_ids,
                                       std::string* err = nullptr);

    static void encode_early_abort(uint32_t seq_id,
                                   uint32_t split_start_pos,
                                   uint32_t abort_end_pos,
                                   std::vector<uint8_t>& out_frame);

    static bool decode_early_abort(const uint8_t* frame_bytes,
                                   size_t frame_len,
                                   uint32_t& out_seq_id,
                                   uint32_t& out_split_start_pos,
                                   uint32_t& out_abort_end_pos);

    static void encode_anchor_ready(uint32_t seq_id,
                                    uint32_t step_start_pos,
                                    uint32_t n_emitted,
                                    const uint32_t emitted[9],
                                    std::vector<uint8_t>& out_frame);

    static bool decode_anchor_ready(const uint8_t* frame_bytes,
                                    size_t frame_len,
                                    uint32_t& out_seq_id,
                                    uint32_t& out_step_start_pos,
                                    uint32_t& out_n_emitted,
                                    uint32_t out_emitted[9]);
};

struct Ds41AnchorReadyInfo {
    bool     got_anchor = false;
    uint32_t seq_id = 0u;
    uint32_t step_start_pos = 0u;
    uint32_t n_emitted = 0u;
    uint32_t emitted[9]{};
};

// Stage 2 (relay -> Stage 3) or Stage 3 (tail -> return to Stage 1) listener over StrixLink-PQ.
class Ds41PipelineStageServer {
public:
    // Mutates incoming pkt (and optionally fills out_verify_payload if terminal stage).
    // Returns true on success; if upstream is configured, forwards pkt and relays VERIFY_RET back.
    using StageFn = std::function<bool(Ds41PipePacket& pkt, std::vector<uint8_t>& out_verify_payload)>;
    using PrefetchFn = std::function<void(uint32_t seq_id, uint32_t start_pos, const std::vector<uint32_t>& token_ids)>;

    Ds41PipelineStageServer() = default;
    ~Ds41PipelineStageServer();

    Ds41PipelineStageServer(const Ds41PipelineStageServer&) = delete;
    Ds41PipelineStageServer& operator=(const Ds41PipelineStageServer&) = delete;

    void set_prefetch_handler(PrefetchFn fn) { prefetch_fn_ = std::move(fn); }
    void send_early_abort(uint32_t seq_id, uint32_t split_start_pos, uint32_t abort_end_pos);
    void send_anchor_ready(uint32_t seq_id, uint32_t step_start_pos, uint32_t n_emitted, const uint32_t emitted[9]);

    // Bind TCP listener synchronously so port is ready as soon as start() returns.
    bool start(int listen_port,
               const strix::link::Psk& psk,
               StageFn fn,
               const std::string& next_host = "",
               int next_port = 0,
               bool use_q8_64 = true,
               std::string* err = nullptr);

    void stop();
    int listen_port() const noexcept { return bound_port_; }
    uint64_t frames_processed() const noexcept { return frames_processed_.load(); }

private:
    strix::link::NativeSocket listen_fd_ = strix::link::kInvalidSocket;
    int bound_port_ = 0;
    strix::link::Psk psk_{};
    StageFn fn_;
    PrefetchFn prefetch_fn_;
    std::string next_host_;
    int next_port_ = 0;
    bool use_q8_64_ = true;
    std::atomic<bool> running_{false};
    std::atomic<uint64_t> frames_processed_{0};
    void* thread_handle_ = nullptr;
    strix::link::StrixLinkSession* active_down_sess_ = nullptr;
};

class Ds41PipelineLeadClient {
public:
    Ds41PipelineLeadClient() = default;
    ~Ds41PipelineLeadClient() { close(); }

    Ds41PipelineLeadClient(const Ds41PipelineLeadClient&) = delete;
    Ds41PipelineLeadClient& operator=(const Ds41PipelineLeadClient&) = delete;

    bool connect(const std::string& next_host,
                 int next_port,
                 const strix::link::Psk& psk,
                 bool use_q8_64 = true,
                 std::string* err = nullptr);

    void close();

    void send_prefetch_engram(uint32_t seq_id,
                              uint32_t start_pos,
                              const std::vector<uint32_t>& token_ids);

    bool send_split_a(const Ds41PipePacket& req_pkt, std::string* err = nullptr);

    bool send_tail_and_wait_anchor(const Ds41PipePacket& req_pkt,
                                   Ds41AnchorReadyInfo& out_anchor,
                                   std::vector<uint8_t>& out_verify_if_no_anchor,
                                   std::string* err = nullptr);

    bool wait_verify_tail(std::vector<uint8_t>& out_verify_payload,
                          std::string* err = nullptr);

    bool step(const Ds41PipePacket& req_pkt,
              std::vector<uint8_t>& out_verify_payload,
              double* out_rtt_ms = nullptr,
              std::string* err = nullptr);

    double handshake_ms() const noexcept { return sess_.handshake_ms(); }

private:
    strix::link::StrixLinkSession sess_;
    std::string next_host_;
    int next_port_ = 0;
    strix::link::Psk psk_{};
    bool connected_ = false;
    bool use_q8_64_ = true;
};

} // namespace strix::ds41
