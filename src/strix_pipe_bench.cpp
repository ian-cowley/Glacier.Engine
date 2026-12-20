#include "strix/htq2_format.h"
#include "strix/strix_link.h"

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

#include <algorithm>
#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <string>
#include <vector>

namespace {

std::atomic<bool> g_running{true};

void on_sig(int) {
    g_running.store(false);
}

uint32_t fnv1a_32(const uint8_t* data, size_t n) {
    uint32_t h = 2166136261u;
    for (size_t i = 0; i < n; ++i) {
        h ^= data[i];
        h *= 16777619u;
    }
    return h;
}

strix::link::NativeSocket bind_listen_ipv4(int port) {
#ifdef _WIN32
    SOCKET raw = ::socket(AF_INET, SOCK_STREAM, 0);
    if (raw == INVALID_SOCKET) return strix::link::kInvalidSocket;
    const auto fd = static_cast<strix::link::NativeSocket>(raw);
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
    if (::bind(static_cast<SOCKET>(fd), reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0 ||
        ::listen(static_cast<SOCKET>(fd), 16) != 0) {
        strix::link::close_native_socket(fd);
        return strix::link::kInvalidSocket;
    }
#else
    if (::bind(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0 ||
        ::listen(fd, 16) != 0) {
        strix::link::close_native_socket(fd);
        return strix::link::kInvalidSocket;
    }
#endif
    return fd;
}

strix::link::NativeSocket accept_one_poll(strix::link::NativeSocket srv, int timeout_ms = 250) {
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

// Payload format after StrixPipeFrameHeader (18B):
//   bf16: [B * 4 * 5120 * 2 B BF16 residual] + [optional l20_slot_count * 356 B] + [4 B fnv1a_32]
//   q8:   [B * (20480 / 64) * 66 B Q8_64 residual] + [optional l20_slot_count * 356 B] + [4 B fnv1a_32]
constexpr size_t kResidualFloatsPerTok   = 4u * 5120u;     // 20,480
constexpr size_t kResidualBytesPerTok    = kResidualFloatsPerTok * 2u; // 40,960 B
constexpr size_t kResidualBytesPerTokQ8  = (kResidualFloatsPerTok / strix::kPipeQ8BlockElems) * strix::kPipeQ8BlockBytes; // 21,120 B
constexpr size_t kL20BytesPerSlot        = 288u + 68u;      // 356 B (288 compress_kv + 68 index_k)

void print_usage(const char* prog) {
    std::fprintf(stderr,
        "Usage:\n"
        "  %s --mode relay --listen-port P --next-host H --next-port NP --psk-file PATH [--hop-opcode 0x52] [--oneshot]\n"
        "  %s --mode tail  --listen-port P --psk-file PATH [--oneshot]\n"
        "  %s --mode lead  --next-host H --next-port NP --psk-file PATH [--iters 100] [--batch 5] [--codec q8|bf16]\n",
        prog, prog, prog);
}

} // namespace

int main(int argc, char** argv) {
#ifdef _WIN32
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    std::signal(SIGINT, on_sig);
    std::signal(SIGTERM, on_sig);
#else
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    std::signal(SIGPIPE, SIG_IGN);
    std::signal(SIGINT, on_sig);
    std::signal(SIGTERM, on_sig);
#endif

    std::string mode;
    int listen_port = 19051;
    std::string next_host = "127.0.0.1";
    int next_port = 19052;
    std::string psk_file;
    std::string codec = "q8";
    uint32_t iters = 100;
    uint16_t batch = 5;
    uint8_t relay_out_opcode = strix::kPipeOpFwdHop2;
    bool oneshot = false;

    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto nv = [&]() -> std::string {
            if (i + 1 >= argc) std::exit(2);
            return argv[++i];
        };
        if (a == "--mode") mode = nv();
        else if (a == "--listen-port") listen_port = std::atoi(nv().c_str());
        else if (a == "--next-host") next_host = nv();
        else if (a == "--next-port") next_port = std::atoi(nv().c_str());
        else if (a == "--psk-file") psk_file = nv();
        else if (a == "--codec") codec = nv();
        else if (a == "--iters") iters = static_cast<uint32_t>(std::max(1, std::atoi(nv().c_str())));
        else if (a == "--batch") batch = static_cast<uint16_t>(std::clamp(std::atoi(nv().c_str()), 1, 16));
        else if (a == "--hop-opcode") relay_out_opcode = static_cast<uint8_t>(std::strtoul(nv().c_str(), nullptr, 0));
        else if (a == "--oneshot") oneshot = true;
        else if (a == "--help" || a == "-h") { print_usage(argv[0]); return 0; }
        else { std::fprintf(stderr, "Unknown arg: %s\n", a.c_str()); return 2; }
    }

    if (mode.empty() || psk_file.empty()) {
        print_usage(argv[0]);
        return 2;
    }

    strix::link::Psk psk;
    std::string err;
    if (!strix::link::load_psk_from_file(psk_file, psk, &err)) {
        std::fprintf(stderr, "[pipe-bench] Failed loading PSK file: %s\n", err.c_str());
        return 1;
    }
    if (!strix::link::ensure_sockets_initialized()) {
        std::fprintf(stderr, "[pipe-bench] Socket init failed\n");
        return 1;
    }

    if (mode == "tail") {
        auto srv = bind_listen_ipv4(listen_port);
        if (srv == strix::link::kInvalidSocket) {
            std::fprintf(stderr, "[pipe-bench/tail] Cannot bind port %d\n", listen_port);
            return 1;
        }
        std::printf("[pipe-bench/tail] Listening on 0.0.0.0:%d\n", listen_port);
        while (g_running.load()) {
            auto cfd = accept_one_poll(srv, 250);
            if (cfd == strix::link::kInvalidSocket) continue;

            strix::link::StrixLinkSession sess;
            if (!sess.handshake_server(cfd, psk, 5000, /*compress=*/false, &err)) {
                strix::link::close_native_socket(cfd);
                std::fprintf(stderr, "[pipe-bench/tail] Handshake failed: %s\n", err.c_str());
                continue;
            }
            std::printf("[pipe-bench/tail] Session established (handshake=%.2f ms)\n", sess.handshake_ms());

            uint64_t frames = 0;
            uint8_t flags = 0;
            std::vector<uint8_t> frame;
            std::vector<float> scratch_dec;
            while (g_running.load() && sess.recv_frame(flags, frame, 60000, nullptr, &err)) {
                if (frame.size() < sizeof(strix::StrixPipeFrameHeader) + 4) {
                    std::fprintf(stderr, "[pipe-bench/tail] Truncated frame (%zu bytes)\n", frame.size());
                    break;
                }
                strix::StrixPipeFrameHeader hdr{};
                std::memcpy(&hdr, frame.data(), sizeof(hdr));
                uint32_t expected_crc = 0;
                std::memcpy(&expected_crc, frame.data() + frame.size() - 4, 4);
                const uint32_t actual_crc = fnv1a_32(frame.data(), frame.size() - 4);
                if (expected_crc != actual_crc) {
                    std::fprintf(stderr, "[pipe-bench/tail] Checksum mismatch seq=%u\n", hdr.seq_id);
                    break;
                }
                if ((hdr.has_l20_delta & strix::kPipeFlagResidualQ8_64) != 0) {
                    const size_t nf = static_cast<size_t>(hdr.batch_tokens) * kResidualFloatsPerTok;
                    scratch_dec.resize(nf);
                    strix::decode_q8_64(frame.data() + sizeof(hdr), nf, scratch_dec.data());
                }

                std::vector<uint8_t> ret(sizeof(strix::StrixPipeFrameHeader) + 234 + 4, 0);
                strix::StrixPipeFrameHeader rhdr{};
                rhdr.opcode = strix::kPipeOpVerifyRet;
                rhdr.batch_tokens = hdr.batch_tokens;
                rhdr.seq_id = hdr.seq_id;
                rhdr.start_pos = hdr.start_pos;
                std::memcpy(ret.data(), &rhdr, sizeof(rhdr));
                const uint32_t rcrc = fnv1a_32(ret.data(), ret.size() - 4);
                std::memcpy(ret.data() + ret.size() - 4, &rcrc, 4);

                if (!sess.send_frame(0, ret.data(), ret.size(), 30000, nullptr, &err)) {
                    std::fprintf(stderr, "[pipe-bench/tail] send_frame failed: %s\n", err.c_str());
                    break;
                }
                frames++;
            }
            std::printf("[pipe-bench/tail] Session closed after %llu frames\n", static_cast<unsigned long long>(frames));
            if (oneshot) break;
        }
        strix::link::close_native_socket(srv);
        return 0;
    }

    if (mode == "relay") {
        auto srv = bind_listen_ipv4(listen_port);
        if (srv == strix::link::kInvalidSocket) {
            std::fprintf(stderr, "[pipe-bench/relay] Cannot bind port %d\n", listen_port);
            return 1;
        }
        std::printf("[pipe-bench/relay] Listening on 0.0.0.0:%d -> %s:%d\n", listen_port, next_host.c_str(), next_port);
        while (g_running.load()) {
            auto cfd = accept_one_poll(srv, 250);
            if (cfd == strix::link::kInvalidSocket) continue;

            strix::link::StrixLinkSession down;
            if (!down.handshake_server(cfd, psk, 5000, /*compress=*/false, &err)) {
                strix::link::close_native_socket(cfd);
                std::fprintf(stderr, "[pipe-bench/relay] Downstream handshake failed: %s\n", err.c_str());
                continue;
            }
            strix::link::StrixLinkSession up;
            if (!up.connect_and_handshake(next_host, next_port, psk, 3000, 5000, /*compress=*/false, &err)) {
                std::fprintf(stderr, "[pipe-bench/relay] Upstream connect %s:%d failed: %s\n", next_host.c_str(), next_port, err.c_str());
                continue;
            }
            std::printf("[pipe-bench/relay] Connected ring (down_hs=%.2f ms, up_hs=%.2f ms)\n",
                        down.handshake_ms(), up.handshake_ms());

            uint64_t frames = 0;
            uint8_t flags = 0;
            std::vector<uint8_t> in_frame, out_frame;
            while (g_running.load() && down.recv_frame(flags, in_frame, 60000, nullptr, &err)) {
                if (in_frame.size() < sizeof(strix::StrixPipeFrameHeader) + 4) break;
                strix::StrixPipeFrameHeader hdr{};
                std::memcpy(&hdr, in_frame.data(), sizeof(hdr));
                uint32_t ecrc = 0;
                std::memcpy(&ecrc, in_frame.data() + in_frame.size() - 4, 4);
                if (ecrc != fnv1a_32(in_frame.data(), in_frame.size() - 4)) {
                    std::fprintf(stderr, "[pipe-bench/relay] Checksum mismatch seq=%u\n", hdr.seq_id);
                    break;
                }

                // Append L20 delta (batch_tokens * 356 B) matching Hop 1 -> Hop 2 transition.
                const size_t base_payload = in_frame.size() - 4;
                const size_t l20_add = static_cast<size_t>(hdr.batch_tokens) * kL20BytesPerSlot;
                out_frame.resize(base_payload + l20_add + 4);
                std::memcpy(out_frame.data(), in_frame.data(), base_payload);
                hdr.opcode = relay_out_opcode;
                hdr.has_l20_delta |= strix::kPipeFlagHasL20Delta;
                hdr.l20_slot_start = hdr.start_pos;
                hdr.l20_slot_count = hdr.batch_tokens;
                std::memcpy(out_frame.data(), &hdr, sizeof(hdr));
                for (size_t i = 0; i < l20_add; ++i) {
                    out_frame[base_payload + i] = static_cast<uint8_t>((hdr.seq_id + i) & 0xFFu);
                }
                const uint32_t ocrc = fnv1a_32(out_frame.data(), base_payload + l20_add);
                std::memcpy(out_frame.data() + base_payload + l20_add, &ocrc, 4);

                if (!up.send_frame(0, out_frame.data(), out_frame.size(), 30000, nullptr, &err) ||
                    !up.recv_frame(flags, in_frame, 30000, nullptr, &err) ||
                    !down.send_frame(0, in_frame.data(), in_frame.size(), 30000, nullptr, &err)) {
                    std::fprintf(stderr, "[pipe-bench/relay] Relay error: %s\n", err.c_str());
                    break;
                }
                frames++;
            }
            std::printf("[pipe-bench/relay] Ring closed after %llu frames\n", static_cast<unsigned long long>(frames));
            if (oneshot) break;
        }
        strix::link::close_native_socket(srv);
        return 0;
    }

    if (mode == "lead") {
        const bool use_q8 = (codec == "q8");
        if (codec != "q8" && codec != "bf16") {
            std::fprintf(stderr, "[pipe-bench/lead] Invalid --codec '%s' (expected q8 or bf16)\n", codec.c_str());
            return 2;
        }
        strix::link::StrixLinkSession sess;
        if (!sess.connect_and_handshake(next_host, next_port, psk, 3000, 5000, /*compress=*/false, &err)) {
            std::fprintf(stderr, "[pipe-bench/lead] Connect %s:%d failed: %s\n", next_host.c_str(), next_port, err.c_str());
            return 1;
        }
        const size_t res_bytes = static_cast<size_t>(batch) * (use_q8 ? kResidualBytesPerTokQ8 : kResidualBytesPerTok);
        const size_t hop1_bytes = sizeof(strix::StrixPipeFrameHeader) + res_bytes + 4;
        const size_t hop2_bytes = hop1_bytes + static_cast<size_t>(batch) * kL20BytesPerSlot;
        std::vector<uint8_t> pkt(hop1_bytes, 0);
        std::vector<float> f_res(static_cast<size_t>(batch) * kResidualFloatsPerTok, 0.0f);
        for (size_t i = 0; i < f_res.size(); ++i) {
            f_res[i] = static_cast<float>(static_cast<int>(i % 251u) - 125) * 0.01f;
        }
        if (!use_q8) {
            for (size_t i = sizeof(strix::StrixPipeFrameHeader); i < hop1_bytes - 4; ++i) {
                pkt[i] = static_cast<uint8_t>((i * 131u + 7u) & 0xFFu);
            }
        }

        const uint32_t kWarmup = 10;
        std::vector<double> rtt_ms;
        rtt_ms.reserve(iters);
        uint64_t total_wire_tx = 0, total_wire_rx = 0;

        for (uint32_t step = 0; step < kWarmup + iters; ++step) {
            strix::StrixPipeFrameHeader hdr{};
            hdr.opcode = strix::kPipeOpFwdHop1;
            hdr.has_l20_delta = use_q8 ? strix::kPipeFlagResidualQ8_64 : 0u;
            hdr.batch_tokens = batch;
            hdr.l20_slot_count = 0;
            hdr.seq_id = step + 1;
            hdr.start_pos = step * batch;
            std::memcpy(pkt.data(), &hdr, sizeof(hdr));

            uint64_t wtx = 0, wrx = 0;
            uint8_t rflags = 0;
            std::vector<uint8_t> ret;
            const auto t0 = std::chrono::steady_clock::now();
            if (use_q8) {
                strix::encode_q8_64(f_res.data(), f_res.size(), pkt.data() + sizeof(hdr));
            }
            const uint32_t crc = fnv1a_32(pkt.data(), hop1_bytes - 4);
            std::memcpy(pkt.data() + hop1_bytes - 4, &crc, 4);

            if (!sess.send_frame(0, pkt.data(), pkt.size(), 30000, &wtx, &err) ||
                !sess.recv_frame(rflags, ret, 30000, &wrx, &err)) {
                std::fprintf(stderr, "[pipe-bench/lead] Step %u failed: %s\n", step, err.c_str());
                return 1;
            }
            const auto t1 = std::chrono::steady_clock::now();

            if (ret.size() < sizeof(strix::StrixPipeFrameHeader) + 4) {
                std::fprintf(stderr, "[pipe-bench/lead] Invalid VERIFY_RET size %zu\n", ret.size());
                return 1;
            }
            strix::StrixPipeFrameHeader rhdr{};
            std::memcpy(&rhdr, ret.data(), sizeof(rhdr));
            uint32_t ecrc = 0;
            std::memcpy(&ecrc, ret.data() + ret.size() - 4, 4);
            if (rhdr.opcode != strix::kPipeOpVerifyRet || rhdr.seq_id != hdr.seq_id ||
                ecrc != fnv1a_32(ret.data(), ret.size() - 4)) {
                std::fprintf(stderr, "[pipe-bench/lead] VERIFY_RET integrity failure on seq=%u\n", hdr.seq_id);
                return 1;
            }

            if (step >= kWarmup) {
                rtt_ms.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
                total_wire_tx += wtx;
                total_wire_rx += wrx;
            }
        }

        std::sort(rtt_ms.begin(), rtt_ms.end());
        const double mean_ms = std::accumulate(rtt_ms.begin(), rtt_ms.end(), 0.0) / rtt_ms.size();
        const double p50_ms = rtt_ms[rtt_ms.size() / 2];
        const double p95_ms = rtt_ms[(rtt_ms.size() * 95) / 100];
        const double ring_bytes_per_step = static_cast<double>(hop1_bytes + hop2_bytes + 256u);
        const double mbps = (ring_bytes_per_step / (1024.0 * 1024.0)) / (p50_ms / 1000.0);

        std::printf("[pipe-bench/lead] codec=%s PQ Handshake=%.2f ms | batch=%u | hop1=%zu B hop2=%zu B | iters=%u | checksum_ok=100%% (%u/%u)\n",
                    codec.c_str(), sess.handshake_ms(), batch, hop1_bytes, hop2_bytes, iters, iters, iters);
        std::printf("[pipe-bench/lead] Ring RTT: mean=%.3f ms | p50=%.3f ms | p95=%.3f ms | eff_ring=%.2f MB/s | amortized@3.5acc=%.2f ms/tok\n",
                    mean_ms, p50_ms, p95_ms, mbps, p50_ms / 3.5);
        return 0;
    }

    std::fprintf(stderr, "Unknown --mode '%s'\n", mode.c_str());
    return 2;
}
