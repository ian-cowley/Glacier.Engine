#include "strix/ds41_pipeline.h"

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <winsock2.h>
#include <ws2tcpip.h>
#else
#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>
#endif

#include <cstring>
#include <thread>

namespace strix::ds41 {

namespace {

uint32_t fnv1a_32(const uint8_t* data, size_t n) noexcept {
    uint32_t h = 2166136261u;
    for (size_t i = 0; i < n; ++i) {
        h ^= data[i];
        h *= 16777619u;
    }
    return h;
}

inline uint16_t f32_to_bf16(float f) noexcept {
    uint32_t bits = 0;
    std::memcpy(&bits, &f, sizeof(bits));
    const uint32_t lsb = (bits >> 16) & 1u;
    bits += 0x7FFFu + lsb;
    return static_cast<uint16_t>(bits >> 16);
}

inline float bf16_to_f32(uint16_t h) noexcept {
    const uint32_t bits = static_cast<uint32_t>(h) << 16;
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

strix::link::NativeSocket bind_listen_tcp(int port, int& out_bound_port) {
#ifdef _WIN32
    SOCKET raw = ::socket(AF_INET, SOCK_STREAM, 0);
    if (raw == INVALID_SOCKET) return strix::link::kInvalidSocket;
    int reuse = 1;
    ::setsockopt(raw, SOL_SOCKET, SO_REUSEADDR, reinterpret_cast<const char*>(&reuse), sizeof(reuse));
#else
    int fd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) return strix::link::kInvalidSocket;
    int reuse = 1;
    ::setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &reuse, sizeof(reuse));
#endif
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(static_cast<uint16_t>(port));
    addr.sin_addr.s_addr = htonl(INADDR_ANY);
#ifdef _WIN32
    if (::bind(raw, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0 ||
        ::listen(raw, 16) != 0) {
        strix::link::close_native_socket(static_cast<strix::link::NativeSocket>(raw));
        return strix::link::kInvalidSocket;
    }
    socklen_t alen = sizeof(addr);
    if (::getsockname(raw, reinterpret_cast<sockaddr*>(&addr), &alen) == 0) {
        out_bound_port = static_cast<int>(ntohs(addr.sin_port));
    }
    return static_cast<strix::link::NativeSocket>(raw);
#else
    if (::bind(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0 ||
        ::listen(fd, 16) != 0) {
        strix::link::close_native_socket(fd);
        return strix::link::kInvalidSocket;
    }
    socklen_t alen = sizeof(addr);
    if (::getsockname(fd, reinterpret_cast<sockaddr*>(&addr), &alen) == 0) {
        out_bound_port = static_cast<int>(ntohs(addr.sin_port));
    }
    return fd;
#endif
}

strix::link::NativeSocket accept_poll_tcp(strix::link::NativeSocket srv, int timeout_ms) {
#ifdef _WIN32
    WSAPOLLFD pfd{};
    pfd.fd = static_cast<SOCKET>(srv);
    pfd.events = POLLRDNORM;
    if (::WSAPoll(&pfd, 1, timeout_ms) <= 0) return strix::link::kInvalidSocket;
    SOCKET c = ::accept(static_cast<SOCKET>(srv), nullptr, nullptr);
    if (c == INVALID_SOCKET) return strix::link::kInvalidSocket;
    int nodelay = 1;
    ::setsockopt(c, IPPROTO_TCP, TCP_NODELAY, reinterpret_cast<const char*>(&nodelay), sizeof(nodelay));
    return static_cast<strix::link::NativeSocket>(c);
#else
    struct pollfd pfd{};
    pfd.fd = srv;
    pfd.events = POLLIN;
    if (::poll(&pfd, 1, timeout_ms) <= 0) return strix::link::kInvalidSocket;
    int c = ::accept(srv, nullptr, nullptr);
    if (c < 0) return strix::link::kInvalidSocket;
    int nodelay = 1;
    ::setsockopt(c, IPPROTO_TCP, TCP_NODELAY, &nodelay, sizeof(nodelay));
    return c;
#endif
}

} // namespace

void Ds41PipeCodec::encode_frame(const Ds41PipePacket& pkt,
                                 bool use_q8_64,
                                 std::vector<uint8_t>& out_frame) {
    StrixPipeFrameHeader hdr = pkt.hdr;
    if (use_q8_64) hdr.has_l20_delta |= kPipeFlagResidualQ8_64;
    else hdr.has_l20_delta &= static_cast<uint8_t>(~kPipeFlagResidualQ8_64);

    if (!pkt.pre_mix.empty()) {
        hdr.has_l20_delta |= kPipeFlagHasPreMix;
    } else {
        hdr.has_l20_delta &= static_cast<uint8_t>(~kPipeFlagHasPreMix);
    }

    if (!pkt.l20_delta.empty()) {
        hdr.has_l20_delta |= kPipeFlagHasL20Delta;
        hdr.l20_slot_count = static_cast<uint16_t>(pkt.l20_delta.size() / kL20BytesPerSlot);
    } else {
        hdr.has_l20_delta &= static_cast<uint8_t>(~kPipeFlagHasL20Delta);
        hdr.l20_slot_count = 0u;
    }

    if (!pkt.l20_state.empty()) {
        hdr.has_l20_delta |= kPipeFlagHasL20State;
    } else {
        hdr.has_l20_delta &= static_cast<uint8_t>(~kPipeFlagHasL20State);
    }

    if (pkt.has_sample_params) {
        hdr.has_l20_delta |= kPipeFlagHasSampleParam;
    } else {
        hdr.has_l20_delta &= static_cast<uint8_t>(~kPipeFlagHasSampleParam);
    }

    const bool write_toks = !pkt.token_ids.empty() && pkt.token_ids.size() == pkt.hdr.batch_tokens;
    if (write_toks) {
        hdr.has_l20_delta |= kPipeFlagHasTokenIds;
    } else {
        hdr.has_l20_delta &= static_cast<uint8_t>(~kPipeFlagHasTokenIds);
    }

    if (pkt.skip_lm_head) {
        hdr.has_l20_delta |= kPipeFlagSkipLmHead;
    } else {
        hdr.has_l20_delta &= static_cast<uint8_t>(~kPipeFlagSkipLmHead);
    }

    if (pkt.is_verify_spec) {
        hdr.has_l20_delta |= kPipeFlagVerifySpec;
    } else {
        hdr.has_l20_delta &= static_cast<uint8_t>(~kPipeFlagVerifySpec);
    }

    const size_t nf = pkt.residual.size();
    const size_t res_bytes = use_q8_64
        ? ((nf / kPipeQ8BlockElems) * kPipeQ8BlockBytes)
        : (nf * sizeof(uint16_t));
    const size_t pre_bytes = pkt.pre_mix.size() * sizeof(float);
    const size_t l20_state_bytes = !pkt.l20_state.empty() ? (sizeof(uint32_t) + pkt.l20_state.size()) : 0u;
    const size_t sp_bytes = pkt.has_sample_params ? sizeof(Ds41SampleParams) : 0u;
    const size_t tok_bytes = write_toks ? (pkt.token_ids.size() * sizeof(uint32_t)) : 0u;
    const size_t body_len = sizeof(hdr) + res_bytes + pre_bytes + pkt.l20_delta.size() +
                            l20_state_bytes + sp_bytes + tok_bytes;
    out_frame.resize(body_len + 4u);

    std::memcpy(out_frame.data(), &hdr, sizeof(hdr));
    uint8_t* res_dst = out_frame.data() + sizeof(hdr);
    if (use_q8_64) {
        encode_q8_64(pkt.residual.data(), nf, res_dst);
    } else {
        for (size_t i = 0; i < nf; ++i) {
            const uint16_t h = f32_to_bf16(pkt.residual[i]);
            std::memcpy(res_dst + i * 2u, &h, 2u);
        }
    }
    size_t cursor = res_bytes;
    if (pre_bytes > 0u) {
        std::memcpy(res_dst + cursor, pkt.pre_mix.data(), pre_bytes);
        cursor += pre_bytes;
    }
    if (!pkt.l20_delta.empty()) {
        std::memcpy(res_dst + cursor, pkt.l20_delta.data(), pkt.l20_delta.size());
        cursor += pkt.l20_delta.size();
    }
    if (!pkt.l20_state.empty()) {
        const uint32_t slen = static_cast<uint32_t>(pkt.l20_state.size());
        std::memcpy(res_dst + cursor, &slen, sizeof(uint32_t));
        cursor += sizeof(uint32_t);
        std::memcpy(res_dst + cursor, pkt.l20_state.data(), pkt.l20_state.size());
        cursor += pkt.l20_state.size();
    }
    if (pkt.has_sample_params) {
        std::memcpy(res_dst + cursor, &pkt.sample_params, sizeof(Ds41SampleParams));
        cursor += sizeof(Ds41SampleParams);
    }
    if (write_toks) {
        std::memcpy(res_dst + cursor, pkt.token_ids.data(), tok_bytes);
        cursor += tok_bytes;
    }
    const uint32_t crc = fnv1a_32(out_frame.data(), body_len);
    std::memcpy(out_frame.data() + body_len, &crc, 4u);
}

bool Ds41PipeCodec::decode_frame(const uint8_t* frame_bytes,
                                 size_t frame_len,
                                 Ds41PipePacket& out_pkt,
                                 std::string* err) {
    if (frame_len < sizeof(StrixPipeFrameHeader) + 4u) {
        if (err) *err = "Pipe frame shorter than header + CRC";
        return false;
    }
    uint32_t expected_crc = 0;
    std::memcpy(&expected_crc, frame_bytes + frame_len - 4u, 4u);
    if (expected_crc != fnv1a_32(frame_bytes, frame_len - 4u)) {
        if (err) *err = "Pipe frame FNV1a-32 CRC mismatch";
        return false;
    }

    std::memcpy(&out_pkt.hdr, frame_bytes, sizeof(StrixPipeFrameHeader));
    const uint8_t flags = out_pkt.hdr.has_l20_delta;
    const bool is_q8 = (flags & kPipeFlagResidualQ8_64) != 0;
    const bool has_l20 = (flags & kPipeFlagHasL20Delta) != 0;
    const bool has_pre = (flags & kPipeFlagHasPreMix) != 0;
    const bool has_l20_state = (flags & kPipeFlagHasL20State) != 0;
    const bool has_sp = (flags & kPipeFlagHasSampleParam) != 0;
    const bool has_toks = (flags & kPipeFlagHasTokenIds) != 0;
    out_pkt.skip_lm_head = (flags & kPipeFlagSkipLmHead) != 0;
    out_pkt.is_verify_spec = (flags & kPipeFlagVerifySpec) != 0;

    const size_t nf = static_cast<size_t>(out_pkt.hdr.batch_tokens) * kResidualFloatsPerTok;
    const size_t res_bytes = is_q8
        ? ((nf / kPipeQ8BlockElems) * kPipeQ8BlockBytes)
        : (nf * sizeof(uint16_t));
    const size_t pre_floats = has_pre ? (static_cast<size_t>(out_pkt.hdr.batch_tokens) * 4u) : 0u;
    const size_t pre_bytes = pre_floats * sizeof(float);
    const size_t delta_bytes = has_l20 ? (static_cast<size_t>(out_pkt.hdr.l20_slot_count) * kL20BytesPerSlot) : 0u;
    const size_t body_end = frame_len - 4u;
    size_t cursor = sizeof(StrixPipeFrameHeader);
    if (cursor + res_bytes + pre_bytes + delta_bytes > body_end) {
        if (err) *err = "Pipe frame truncated in fixed sections";
        return false;
    }

    const uint8_t* res_src = frame_bytes + cursor;
    out_pkt.residual.resize(nf);
    if (is_q8) {
        decode_q8_64(res_src, nf, out_pkt.residual.data());
    } else {
        for (size_t i = 0; i < nf; ++i) {
            uint16_t h = 0;
            std::memcpy(&h, res_src + i * 2u, 2u);
            out_pkt.residual[i] = bf16_to_f32(h);
        }
    }
    cursor += res_bytes;

    if (pre_floats > 0u) {
        out_pkt.pre_mix.resize(pre_floats);
        std::memcpy(out_pkt.pre_mix.data(), frame_bytes + cursor, pre_bytes);
        cursor += pre_bytes;
    } else {
        out_pkt.pre_mix.clear();
    }

    if (delta_bytes > 0u) {
        out_pkt.l20_delta.resize(delta_bytes);
        std::memcpy(out_pkt.l20_delta.data(), frame_bytes + cursor, delta_bytes);
        cursor += delta_bytes;
    } else {
        out_pkt.l20_delta.clear();
    }

    if (has_l20_state) {
        if (cursor + sizeof(uint32_t) > body_end) {
            if (err) *err = "Pipe frame truncated before l20_state length";
            return false;
        }
        uint32_t slen = 0u;
        std::memcpy(&slen, frame_bytes + cursor, sizeof(uint32_t));
        cursor += sizeof(uint32_t);
        if (static_cast<size_t>(slen) > body_end - cursor) {
            if (err) *err = "Pipe frame truncated in l20_state payload";
            return false;
        }
        out_pkt.l20_state.resize(slen);
        if (slen > 0u) {
            std::memcpy(out_pkt.l20_state.data(), frame_bytes + cursor, slen);
        }
        cursor += slen;
    } else {
        out_pkt.l20_state.clear();
    }

    if (has_sp) {
        if (cursor + sizeof(Ds41SampleParams) > body_end) {
            if (err) *err = "Pipe frame truncated in sample_params";
            return false;
        }
        std::memcpy(&out_pkt.sample_params, frame_bytes + cursor, sizeof(Ds41SampleParams));
        out_pkt.has_sample_params = true;
        cursor += sizeof(Ds41SampleParams);
    } else {
        out_pkt.has_sample_params = false;
        out_pkt.sample_params = Ds41SampleParams{};
    }

    if (has_toks) {
        const size_t tok_bytes = static_cast<size_t>(out_pkt.hdr.batch_tokens) * sizeof(uint32_t);
        if (cursor + tok_bytes > body_end) {
            if (err) *err = "Pipe frame truncated in token_ids";
            return false;
        }
        out_pkt.token_ids.resize(out_pkt.hdr.batch_tokens);
        if (tok_bytes > 0u) {
            std::memcpy(out_pkt.token_ids.data(), frame_bytes + cursor, tok_bytes);
        }
        cursor += tok_bytes;
    } else {
        out_pkt.token_ids.clear();
    }

    if (cursor != body_end) {
        if (err) *err = "Pipe frame length mismatch";
        return false;
    }
    return true;
}

void Ds41PipeCodec::encode_verify_return(uint32_t seq_id,
                                         uint32_t start_pos,
                                         uint16_t batch_tokens,
                                         const uint8_t* payload,
                                         size_t payload_len,
                                         std::vector<uint8_t>& out_frame) {
    StrixPipeFrameHeader rhdr{};
    rhdr.opcode = kPipeOpVerifyRet;
    rhdr.batch_tokens = batch_tokens;
    rhdr.seq_id = seq_id;
    rhdr.start_pos = start_pos;
    const size_t body_len = sizeof(rhdr) + payload_len;
    out_frame.resize(body_len + 4u);
    std::memcpy(out_frame.data(), &rhdr, sizeof(rhdr));
    if (payload && payload_len > 0u) {
        std::memcpy(out_frame.data() + sizeof(rhdr), payload, payload_len);
    }
    const uint32_t crc = fnv1a_32(out_frame.data(), body_len);
    std::memcpy(out_frame.data() + body_len, &crc, 4u);
}

bool Ds41PipeCodec::decode_verify_return(const uint8_t* frame_bytes,
                                         size_t frame_len,
                                         StrixPipeFrameHeader& out_hdr,
                                         std::vector<uint8_t>& out_payload,
                                         std::string* err) {
    if (frame_len < sizeof(StrixPipeFrameHeader) + 4u) {
        if (err) *err = "Verify return frame truncated";
        return false;
    }
    uint32_t expected_crc = 0;
    std::memcpy(&expected_crc, frame_bytes + frame_len - 4u, 4u);
    if (expected_crc != fnv1a_32(frame_bytes, frame_len - 4u)) {
        if (err) *err = "Verify return FNV1a-32 mismatch";
        return false;
    }
    std::memcpy(&out_hdr, frame_bytes, sizeof(out_hdr));
    if (out_hdr.opcode != kPipeOpVerifyRet) {
        if (err) *err = "Unexpected return opcode";
        return false;
    }
    const size_t plen = frame_len - sizeof(out_hdr) - 4u;
    out_payload.resize(plen);
    if (plen > 0u) {
        std::memcpy(out_payload.data(), frame_bytes + sizeof(out_hdr), plen);
    }
    return true;
}

void Ds41PipeCodec::encode_prefetch_engram(uint32_t seq_id,
                                           uint32_t start_pos,
                                           const uint32_t* token_ids,
                                           uint16_t batch_tokens,
                                           std::vector<uint8_t>& out_frame) {
    StrixPipeFrameHeader hdr{};
    hdr.opcode = kPipeOpPrefetchEngram;
    hdr.has_l20_delta = (batch_tokens > 0u && token_ids != nullptr) ? kPipeFlagHasTokenIds : 0u;
    hdr.batch_tokens = (hdr.has_l20_delta != 0u) ? batch_tokens : 0u;
    hdr.seq_id = seq_id;
    hdr.start_pos = start_pos;
    const size_t tok_bytes = static_cast<size_t>(hdr.batch_tokens) * sizeof(uint32_t);
    const size_t body_len = sizeof(hdr) + tok_bytes;
    out_frame.resize(body_len + 4u);
    std::memcpy(out_frame.data(), &hdr, sizeof(hdr));
    if (tok_bytes > 0u) {
        std::memcpy(out_frame.data() + sizeof(hdr), token_ids, tok_bytes);
    }
    const uint32_t crc = fnv1a_32(out_frame.data(), body_len);
    std::memcpy(out_frame.data() + body_len, &crc, 4u);
}

bool Ds41PipeCodec::decode_prefetch_engram(const uint8_t* frame_bytes,
                                           size_t frame_len,
                                           uint32_t& out_seq_id,
                                           uint32_t& out_start_pos,
                                           std::vector<uint32_t>& out_token_ids,
                                           std::string* err) {
    if (frame_len < sizeof(StrixPipeFrameHeader) + 4u) {
        if (err) *err = "Prefetch frame truncated";
        return false;
    }
    uint32_t expected_crc = 0;
    std::memcpy(&expected_crc, frame_bytes + frame_len - 4u, 4u);
    if (expected_crc != fnv1a_32(frame_bytes, frame_len - 4u)) {
        if (err) *err = "Prefetch frame FNV1a-32 mismatch";
        return false;
    }
    StrixPipeFrameHeader hdr{};
    std::memcpy(&hdr, frame_bytes, sizeof(hdr));
    if (hdr.opcode != kPipeOpPrefetchEngram) {
        if (err) *err = "Unexpected prefetch opcode";
        return false;
    }
    const size_t tok_bytes = static_cast<size_t>(hdr.batch_tokens) * sizeof(uint32_t);
    if (sizeof(hdr) + tok_bytes + 4u != frame_len) {
        if (err) *err = "Prefetch frame length mismatch";
        return false;
    }
    out_seq_id = hdr.seq_id;
    out_start_pos = hdr.start_pos;
    out_token_ids.resize(hdr.batch_tokens);
    if (tok_bytes > 0u) {
        std::memcpy(out_token_ids.data(), frame_bytes + sizeof(hdr), tok_bytes);
    }
    return true;
}

void Ds41PipeCodec::encode_early_abort(uint32_t seq_id,
                                         uint32_t split_start_pos,
                                         uint32_t abort_end_pos,
                                         std::vector<uint8_t>& out_frame) {
    StrixPipeFrameHeader hdr{};
    hdr.opcode = kPipeOpEarlyAbort;
    hdr.seq_id = seq_id;
    hdr.start_pos = split_start_pos;
    hdr.l20_slot_start = abort_end_pos;
    const size_t body_len = sizeof(hdr);
    out_frame.resize(body_len + 4u);
    std::memcpy(out_frame.data(), &hdr, body_len);
    const uint32_t crc = fnv1a_32(out_frame.data(), body_len);
    std::memcpy(out_frame.data() + body_len, &crc, 4u);
}

bool Ds41PipeCodec::decode_early_abort(const uint8_t* frame_bytes,
                                         size_t frame_len,
                                         uint32_t& out_seq_id,
                                         uint32_t& out_split_start_pos,
                                         uint32_t& out_abort_end_pos) {
    if (frame_len != sizeof(StrixPipeFrameHeader) + 4u) return false;
    uint32_t expected_crc = 0;
    std::memcpy(&expected_crc, frame_bytes + frame_len - 4u, 4u);
    if (expected_crc != fnv1a_32(frame_bytes, frame_len - 4u)) return false;
    StrixPipeFrameHeader hdr{};
    std::memcpy(&hdr, frame_bytes, sizeof(hdr));
    if (hdr.opcode != kPipeOpEarlyAbort) return false;
    out_seq_id = hdr.seq_id;
    out_split_start_pos = hdr.start_pos;
    out_abort_end_pos = hdr.l20_slot_start;
    return true;
}

void Ds41PipeCodec::encode_anchor_ready(uint32_t seq_id,
                                        uint32_t step_start_pos,
                                        uint32_t n_emitted,
                                        const uint32_t emitted[9],
                                        std::vector<uint8_t>& out_frame) {
    StrixPipeFrameHeader hdr{};
    hdr.opcode = kPipeOpAnchorReady;
    hdr.batch_tokens = static_cast<uint16_t>(n_emitted);
    hdr.seq_id = seq_id;
    hdr.start_pos = step_start_pos;
    constexpr size_t kEmBytes = 9u * sizeof(uint32_t);
    const size_t body_len = sizeof(hdr) + kEmBytes;
    out_frame.resize(body_len + 4u);
    std::memcpy(out_frame.data(), &hdr, sizeof(hdr));
    if (emitted) {
        std::memcpy(out_frame.data() + sizeof(hdr), emitted, kEmBytes);
    } else {
        std::memset(out_frame.data() + sizeof(hdr), 0, kEmBytes);
    }
    const uint32_t crc = fnv1a_32(out_frame.data(), body_len);
    std::memcpy(out_frame.data() + body_len, &crc, 4u);
}

bool Ds41PipeCodec::decode_anchor_ready(const uint8_t* frame_bytes,
                                        size_t frame_len,
                                        uint32_t& out_seq_id,
                                        uint32_t& out_step_start_pos,
                                        uint32_t& out_n_emitted,
                                        uint32_t out_emitted[9]) {
    constexpr size_t kEmBytes = 9u * sizeof(uint32_t);
    if (!frame_bytes || frame_len != sizeof(StrixPipeFrameHeader) + kEmBytes + 4u) return false;
    uint32_t expected_crc = 0;
    std::memcpy(&expected_crc, frame_bytes + frame_len - 4u, 4u);
    if (expected_crc != fnv1a_32(frame_bytes, frame_len - 4u)) return false;
    StrixPipeFrameHeader hdr{};
    std::memcpy(&hdr, frame_bytes, sizeof(hdr));
    if (hdr.opcode != kPipeOpAnchorReady || hdr.batch_tokens < 1u || hdr.batch_tokens > 9u) {
        return false;
    }
    out_seq_id = hdr.seq_id;
    out_step_start_pos = hdr.start_pos;
    out_n_emitted = hdr.batch_tokens;
    std::memcpy(out_emitted, frame_bytes + sizeof(hdr), kEmBytes);
    return true;
}

// ============================================================================
// Ds41PipelineStageServer
// ============================================================================
Ds41PipelineStageServer::~Ds41PipelineStageServer() {
    stop();
}

void Ds41PipelineStageServer::send_early_abort(uint32_t seq_id,
                                             uint32_t split_start_pos,
                                             uint32_t abort_end_pos) {
    if (!active_down_sess_) return;
    std::vector<uint8_t> frame;
    Ds41PipeCodec::encode_early_abort(seq_id, split_start_pos, abort_end_pos, frame);
    std::string serr;
    (void)active_down_sess_->send_frame(0, frame.data(), frame.size(), 5000, nullptr, &serr);
}

void Ds41PipelineStageServer::send_anchor_ready(uint32_t seq_id,
                                                uint32_t step_start_pos,
                                                uint32_t n_emitted,
                                                const uint32_t emitted[9]) {
    if (!active_down_sess_ || n_emitted == 0u || n_emitted > 9u) return;
    std::vector<uint8_t> frame;
    Ds41PipeCodec::encode_anchor_ready(seq_id, step_start_pos, n_emitted, emitted, frame);
    std::string serr;
    (void)active_down_sess_->send_frame(0, frame.data(), frame.size(), 5000, nullptr, &serr);
}

bool Ds41PipelineStageServer::start(int listen_port,
                                    const strix::link::Psk& psk,
                                    StageFn fn,
                                    const std::string& next_host,
                                    int next_port,
                                    bool use_q8_64,
                                    std::string* err) {
    stop();
    if (!strix::link::ensure_sockets_initialized()) {
        if (err) *err = "Socket subsystem initialization failed";
        return false;
    }
    listen_fd_ = bind_listen_tcp(listen_port, bound_port_);
    if (listen_fd_ == strix::link::kInvalidSocket) {
        if (err) *err = "Failed to bind TCP listener";
        return false;
    }

    psk_ = psk;
    fn_ = std::move(fn);
    next_host_ = next_host;
    next_port_ = next_port;
    use_q8_64_ = use_q8_64;
    frames_processed_.store(0u);
    running_.store(true);

    auto* thr = new std::thread([this]() {
        while (running_.load()) {
            auto cfd = accept_poll_tcp(listen_fd_, 100);
            if (cfd == strix::link::kInvalidSocket) continue;

            strix::link::StrixLinkSession down;
            std::string serr;
            if (!down.handshake_server(cfd, psk_, 5000, /*compress=*/false, &serr)) {
                strix::link::close_native_socket(cfd);
                continue;
            }

            strix::link::StrixLinkSession up;
            const bool is_relay = !next_host_.empty() && next_port_ > 0;
            if (is_relay && !up.connect_and_handshake(next_host_, next_port_, psk_, 3000, 5000, /*compress=*/false, &serr)) {
                continue;
            }

            uint8_t flags = 0;
            std::vector<uint8_t> raw_in, raw_out;
            Ds41PipePacket pkt;
            bool relay_abort_active = false;
            uint32_t relay_abort_seq = 0u;
            uint32_t relay_abort_split_start = 0u;
            uint32_t relay_abort_end_pos = 0u;
            auto drain_early_aborts = [&]() -> bool {
                if (!is_relay) return true;
                while (up.wait_readable(0) > 0) {
                    std::vector<uint8_t> up_msg;
                    if (!up.recv_frame(flags, up_msg, 120000, nullptr, &serr)) {
                        return false;
                    }
                    uint32_t a_seq = 0u, a_start = 0u, a_end = 0u;
                    if (Ds41PipeCodec::decode_early_abort(up_msg.data(), up_msg.size(), a_seq, a_start, a_end)) {
                        relay_abort_active = true;
                        relay_abort_seq = a_seq;
                        relay_abort_split_start = a_start;
                        relay_abort_end_pos = a_end;
                    }
                }
                return true;
            };
            while (running_.load()) {
                const int wr = down.wait_readable(250);
                if (wr < 0) break;
                if (wr == 0) continue;
                if (!down.recv_frame(flags, raw_in, 120000, nullptr, &serr)) {
                    break;
                }
                if (!drain_early_aborts()) {
                    break;
                }
                if (raw_in.size() >= sizeof(StrixPipeFrameHeader) + 4u &&
                    raw_in[0] == kPipeOpPrefetchEngram) {
                    uint32_t pf_seq = 0u, pf_pos = 0u;
                    std::vector<uint32_t> pf_toks;
                    if (Ds41PipeCodec::decode_prefetch_engram(
                            raw_in.data(), raw_in.size(), pf_seq, pf_pos, pf_toks, &serr)) {
                        if (relay_abort_active && pf_seq == relay_abort_seq &&
                            pf_pos >= relay_abort_end_pos && pf_pos < relay_abort_split_start + 16u) {
                            continue;
                        }
                        if (prefetch_fn_) {
                            prefetch_fn_(pf_seq, pf_pos, pf_toks);
                        }
                    }
                    continue;
                }
                if (!Ds41PipeCodec::decode_frame(raw_in.data(), raw_in.size(), pkt, &serr)) {
                    break;
                }
                if (!drain_early_aborts()) {
                    break;
                }
                if (!pkt.is_verify_spec) {
                    relay_abort_active = false;
                }
                const bool is_split_a = (pkt.hdr.opcode == kPipeOpFwdSplitA);
                const bool skip_aborted_chunk =
                    is_relay && relay_abort_active && pkt.is_verify_spec &&
                    pkt.hdr.seq_id == relay_abort_seq &&
                    pkt.hdr.start_pos >= relay_abort_end_pos &&
                    pkt.hdr.start_pos < relay_abort_split_start + 16u;
                std::vector<uint8_t> vpayload;
                if (skip_aborted_chunk) {
                    pkt.l20_state.clear();
                    pkt.l20_delta.clear();
                } else if (fn_) {
                    struct DownSessGuard {
                        strix::link::StrixLinkSession*& slot;
                        ~DownSessGuard() { slot = nullptr; }
                    };
                    active_down_sess_ = is_relay ? nullptr : &down;
                    DownSessGuard down_guard{active_down_sess_};
                    if (!fn_(pkt, vpayload)) {
                        break;
                    }
                }
                if (is_relay) {
                    pkt.hdr.opcode = is_split_a ? kPipeOpFwdSplitA : kPipeOpFwdHop2;
                    Ds41PipeCodec::encode_frame(pkt, use_q8_64_, raw_out);
                    if (!up.send_frame(0, raw_out.data(), raw_out.size(), 120000, nullptr, &serr)) {
                        break;
                    }
                    if (!is_split_a) {
                        bool rx_ok = up.recv_frame(flags, raw_in, 120000, nullptr, &serr);
                        while (rx_ok && raw_in.size() >= sizeof(StrixPipeFrameHeader) + 4u &&
                               (raw_in[0] == kPipeOpEarlyAbort || raw_in[0] == kPipeOpAnchorReady)) {
                            if (raw_in[0] == kPipeOpAnchorReady) {
                                if (!down.send_frame(0, raw_in.data(), raw_in.size(), 120000, nullptr, &serr)) {
                                    rx_ok = false;
                                    break;
                                }
                            }
                            rx_ok = up.recv_frame(flags, raw_in, 120000, nullptr, &serr);
                        }
                        relay_abort_active = false;
                        if (!rx_ok ||
                            !down.send_frame(0, raw_in.data(), raw_in.size(), 120000, nullptr, &serr)) {
                            break;
                        }
                    }
                } else if (!is_split_a) {
                    Ds41PipeCodec::encode_verify_return(
                        pkt.hdr.seq_id, pkt.hdr.start_pos, pkt.hdr.batch_tokens,
                        vpayload.data(), vpayload.size(), raw_out);
                    if (!down.send_frame(0, raw_out.data(), raw_out.size(), 120000, nullptr, &serr)) {
                        break;
                    }
                }
                frames_processed_.fetch_add(1u);
            }
        }
    });
    thread_handle_ = thr;
    return true;
}

void Ds41PipelineStageServer::stop() {
    running_.store(false);
    if (listen_fd_ != strix::link::kInvalidSocket) {
        strix::link::close_native_socket(listen_fd_);
        listen_fd_ = strix::link::kInvalidSocket;
    }
    if (thread_handle_) {
        auto* thr = static_cast<std::thread*>(thread_handle_);
        if (thr->joinable()) thr->join();
        delete thr;
        thread_handle_ = nullptr;
    }
    bound_port_ = 0;
}

// ============================================================================
// Ds41PipelineLeadClient
// ============================================================================
bool Ds41PipelineLeadClient::connect(const std::string& next_host,
                                     int next_port,
                                     const strix::link::Psk& psk,
                                     bool use_q8_64,
                                     std::string* err) {
    sess_.close();
    connected_ = false;
    if (!strix::link::ensure_sockets_initialized()) {
        if (err) *err = "Socket subsystem initialization failed";
        return false;
    }
    next_host_ = next_host;
    next_port_ = next_port;
    psk_ = psk;
    use_q8_64_ = use_q8_64;
    if (!sess_.connect_and_handshake(next_host_, next_port_, psk_, 3000, 5000, /*compress=*/false, err)) {
        return false;
    }
    connected_ = true;
    return true;
}

void Ds41PipelineLeadClient::close() {
    if (connected_) {
        sess_.close();
        connected_ = false;
    }
    psk_.clear();
}

void Ds41PipelineLeadClient::send_prefetch_engram(uint32_t seq_id,
                                                  uint32_t start_pos,
                                                  const std::vector<uint32_t>& token_ids) {
    if (!connected_ || token_ids.empty() || token_ids.size() > 65535u) {
        return;
    }
    std::vector<uint8_t> tx_frame;
    Ds41PipeCodec::encode_prefetch_engram(
        seq_id, start_pos, token_ids.data(), static_cast<uint16_t>(token_ids.size()), tx_frame);
    std::string io_err;
    if (!sess_.send_frame(0, tx_frame.data(), tx_frame.size(), 5000, nullptr, &io_err)) {
        sess_.close();
        connected_ = false;
    }
}

bool Ds41PipelineLeadClient::send_split_a(const Ds41PipePacket& req_pkt, std::string* err) {
    if (!connected_ && (next_host_.empty() || next_port_ <= 0 || !psk_.valid)) {
        if (err) *err = "Lead client not connected";
        return false;
    }
    Ds41PipePacket pkt_copy = req_pkt;
    pkt_copy.hdr.opcode = kPipeOpFwdSplitA;
    std::vector<uint8_t> tx_frame;
    Ds41PipeCodec::encode_frame(pkt_copy, use_q8_64_, tx_frame);

    std::string io_err;
    if (!connected_ ||
        !sess_.send_frame(0, tx_frame.data(), tx_frame.size(), 120000, nullptr, &io_err)) {
        sess_.close();
        connected_ = false;
        std::string rec_err;
        if (next_host_.empty() || next_port_ <= 0 || !psk_.valid ||
            !sess_.connect_and_handshake(next_host_, next_port_, psk_, 3000, 5000, /*compress=*/false, &rec_err)) {
            if (err) *err = !io_err.empty() ? io_err : rec_err;
            return false;
        }
        connected_ = true;
        if (!sess_.send_frame(0, tx_frame.data(), tx_frame.size(), 120000, nullptr, err)) {
            sess_.close();
            connected_ = false;
            return false;
        }
    }
    return true;
}

bool Ds41PipelineLeadClient::send_tail_and_wait_anchor(const Ds41PipePacket& req_pkt,
                                                       Ds41AnchorReadyInfo& out_anchor,
                                                       std::vector<uint8_t>& out_verify_if_no_anchor,
                                                       std::string* err) {
    out_anchor = Ds41AnchorReadyInfo{};
    out_verify_if_no_anchor.clear();
    if (!connected_ && (next_host_.empty() || next_port_ <= 0 || !psk_.valid)) {
        if (err) *err = "Lead client not connected";
        return false;
    }
    std::vector<uint8_t> tx_frame, rx_frame;
    Ds41PipeCodec::encode_frame(req_pkt, use_q8_64_, tx_frame);

    const bool can_reconnect = (req_pkt.hdr.opcode == kPipeOpFwdHop1 && !req_pkt.is_verify_spec);
    if (!connected_) {
        if (!can_reconnect) {
            if (err) *err = "Lead client not connected";
            return false;
        }
        std::string rec_err;
        if (!sess_.connect_and_handshake(next_host_, next_port_, psk_, 3000, 5000, /*compress=*/false, &rec_err)) {
            if (err) *err = rec_err;
            return false;
        }
        connected_ = true;
    }

    std::string io_err;
    if (!sess_.send_frame(0, tx_frame.data(), tx_frame.size(), 120000, nullptr, &io_err)) {
        sess_.close();
        connected_ = false;
        if (!can_reconnect || next_host_.empty() || next_port_ <= 0 || !psk_.valid ||
            !sess_.connect_and_handshake(next_host_, next_port_, psk_, 3000, 5000, /*compress=*/false, err)) {
            if (err && err->empty()) *err = io_err;
            return false;
        }
        connected_ = true;
        if (!sess_.send_frame(0, tx_frame.data(), tx_frame.size(), 120000, nullptr, err)) {
            sess_.close();
            connected_ = false;
            return false;
        }
    }

    uint8_t rflags = 0;
    while (true) {
        if (!sess_.recv_frame(rflags, rx_frame, 120000, nullptr, err)) {
            sess_.close();
            connected_ = false;
            return false;
        }
        if (rx_frame.size() >= sizeof(StrixPipeFrameHeader) + 4u &&
            rx_frame[0] == kPipeOpEarlyAbort) {
            continue;
        }
        if (rx_frame.size() >= sizeof(StrixPipeFrameHeader) + 4u &&
            rx_frame[0] == kPipeOpAnchorReady) {
            if (!Ds41PipeCodec::decode_anchor_ready(
                    rx_frame.data(), rx_frame.size(),
                    out_anchor.seq_id, out_anchor.step_start_pos,
                    out_anchor.n_emitted, out_anchor.emitted)) {
                if (err) *err = "Anchor ready frame decode mismatch";
                sess_.close();
                connected_ = false;
                return false;
            }
            out_anchor.got_anchor = true;
            return true;
        }
        StrixPipeFrameHeader rhdr{};
        return Ds41PipeCodec::decode_verify_return(
            rx_frame.data(), rx_frame.size(), rhdr, out_verify_if_no_anchor, err);
    }
}

bool Ds41PipelineLeadClient::wait_verify_tail(std::vector<uint8_t>& out_verify_payload,
                                              std::string* err) {
    if (!connected_) {
        if (err) *err = "Lead client not connected";
        return false;
    }
    std::vector<uint8_t> rx_frame;
    uint8_t rflags = 0;
    while (true) {
        if (!sess_.recv_frame(rflags, rx_frame, 120000, nullptr, err)) {
            sess_.close();
            connected_ = false;
            return false;
        }
        if (rx_frame.size() >= sizeof(StrixPipeFrameHeader) + 4u &&
            (rx_frame[0] == kPipeOpEarlyAbort || rx_frame[0] == kPipeOpAnchorReady)) {
            continue;
        }
        break;
    }
    StrixPipeFrameHeader rhdr{};
    return Ds41PipeCodec::decode_verify_return(
        rx_frame.data(), rx_frame.size(), rhdr, out_verify_payload, err);
}

bool Ds41PipelineLeadClient::step(const Ds41PipePacket& req_pkt,
                                  std::vector<uint8_t>& out_verify_payload,
                                  double* out_rtt_ms,
                                  std::string* err) {
    if (!connected_ && (next_host_.empty() || next_port_ <= 0 || !psk_.valid)) {
        if (err) *err = "Lead client not connected";
        return false;
    }
    std::vector<uint8_t> tx_frame, rx_frame;
    Ds41PipeCodec::encode_frame(req_pkt, use_q8_64_, tx_frame);

    const auto t0 = std::chrono::steady_clock::now();
    uint8_t rflags = 0;
    std::string io_err;
    auto recv_verify_skip_abort = [&](std::string* e) -> bool {
        if (!sess_.recv_frame(rflags, rx_frame, 120000, nullptr, e)) return false;
        while (rx_frame.size() >= sizeof(StrixPipeFrameHeader) + 4u &&
               (rx_frame[0] == kPipeOpEarlyAbort || rx_frame[0] == kPipeOpAnchorReady)) {
            if (!sess_.recv_frame(rflags, rx_frame, 120000, nullptr, e)) return false;
        }
        return true;
    };
    if (!connected_ ||
        !sess_.send_frame(0, tx_frame.data(), tx_frame.size(), 120000, nullptr, &io_err) ||
        !recv_verify_skip_abort(&io_err)) {
        // Attempt one transparent reconnect + retry
        sess_.close();
        connected_ = false;
        std::string rec_err;
        if (next_host_.empty() || next_port_ <= 0 || !psk_.valid ||
            !sess_.connect_and_handshake(next_host_, next_port_, psk_, 3000, 5000, /*compress=*/false, &rec_err)) {
            if (err) *err = !io_err.empty() ? io_err : rec_err;
            return false;
        }
        connected_ = true;
        if (!sess_.send_frame(0, tx_frame.data(), tx_frame.size(), 120000, nullptr, err) ||
            !recv_verify_skip_abort(err)) {
            sess_.close();
            connected_ = false;
            return false;
        }
    }
    const auto t1 = std::chrono::steady_clock::now();
    if (out_rtt_ms) {
        *out_rtt_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    }

    StrixPipeFrameHeader rhdr{};
    return Ds41PipeCodec::decode_verify_return(
        rx_frame.data(), rx_frame.size(), rhdr, out_verify_payload, err);
}

} // namespace strix::ds41
