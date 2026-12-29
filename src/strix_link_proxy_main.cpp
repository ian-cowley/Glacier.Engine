#include "strix/lazy_model_supervisor.h"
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
#include <fcntl.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>
#endif

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace {

std::atomic<bool> g_running{true};
std::atomic<bool> g_stop_flag{false};

void on_signal(int) {
    g_running.store(false);
    g_stop_flag.store(true);
}

bool parse_host_port(const std::string& hp, std::string& out_host, int& out_port) {
    const size_t colon = hp.rfind(':');
    if (colon == std::string::npos || colon == 0 || colon + 1 >= hp.size()) {
        return false;
    }
    out_host = hp.substr(0, colon);
    out_port = std::atoi(hp.c_str() + colon + 1);
    return !out_host.empty() && out_port > 0 && out_port <= 65535;
}

void print_usage(const char* prog) {
    std::fprintf(stderr,
        "Usage: %s --listen <host:port> (--upstream <host:port> | --model-manifest <path>)\n"
        "          (--psk-file <path> | --psk-env <VAR>)\n"
        "          [--no-compress] [--idle-timeout <sec>] [--upstream-timeout <sec>] [--max-conns <N>]\n"
        "          [--idle-unload-sec <N>] [--startup-timeout-sec <N>] [--max-loaded-models <N>]\n"
        "          [--drain-timeout-sec <N>] [--max-wait-queue <N>]\n"
        "          [--admin-api-key <key> | --admin-api-key-env <VAR>]\n",
        prog);
}

} // namespace

int main(int argc, char** argv) {
#ifdef _WIN32
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    std::signal(SIGINT, on_signal);
    std::signal(SIGTERM, on_signal);
#ifdef SIGBREAK
    std::signal(SIGBREAK, on_signal);
#endif
#else
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    struct sigaction sa{};
    sa.sa_handler = on_signal;
    sigemptyset(&sa.sa_mask);
    sa.sa_flags = 0;
    ::sigaction(SIGINT, &sa, nullptr);
    ::sigaction(SIGTERM, &sa, nullptr);
    std::signal(SIGPIPE, SIG_IGN);
#endif

    std::string listen_arg   = "0.0.0.0:8091";
    std::string upstream_arg = "127.0.0.1:18091";
    std::string manifest_path;
    std::string psk_file;
    std::string psk_env;
    std::string admin_api_key;
    std::string admin_api_key_env;
    bool        compress             = true;
    int         idle_timeout_sec     = 180;
    int         upstream_timeout_sec = 300;
    int         max_conns            = 128;
    int         idle_unload_sec      = 300;
    int         startup_timeout_sec  = 60;
    int         max_loaded_models    = 1;
    int         drain_timeout_sec    = 120;
    int         max_wait_queue       = 16;

    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next_val = [&]() -> std::string {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "[strix-link-proxy] Missing value for %s\n", a.c_str());
                std::exit(2);
            }
            return argv[++i];
        };
        if (a == "--listen" || a == "-l")                listen_arg = next_val();
        else if (a == "--upstream" || a == "-u")         upstream_arg = next_val();
        else if (a == "--model-manifest")                manifest_path = next_val();
        else if (a == "--psk-file")                      psk_file = next_val();
        else if (a == "--psk-env")                       psk_env = next_val();
        else if (a == "--admin-api-key")                 admin_api_key = next_val();
        else if (a == "--admin-api-key-env")             admin_api_key_env = next_val();
        else if (a == "--no-compress")                   compress = false;
        else if (a == "--idle-timeout")                  idle_timeout_sec = std::max(5, std::atoi(next_val().c_str()));
        else if (a == "--upstream-timeout")              upstream_timeout_sec = std::max(5, std::atoi(next_val().c_str()));
        else if (a == "--max-conns")                     max_conns = std::max(1, std::atoi(next_val().c_str()));
        else if (a == "--idle-unload-sec")               idle_unload_sec = std::max(0, std::atoi(next_val().c_str()));
        else if (a == "--startup-timeout-sec")           startup_timeout_sec = std::max(1, std::atoi(next_val().c_str()));
        else if (a == "--max-loaded-models")             max_loaded_models = std::max(1, std::atoi(next_val().c_str()));
        else if (a == "--drain-timeout-sec")             drain_timeout_sec = std::max(1, std::atoi(next_val().c_str()));
        else if (a == "--max-wait-queue")                max_wait_queue = std::max(1, std::atoi(next_val().c_str()));
        else if (a == "--help" || a == "-h") {
            print_usage(argv[0]);
            return 0;
        } else {
            std::fprintf(stderr, "[strix-link-proxy] Unknown option: %s\n", a.c_str());
            print_usage(argv[0]);
            return 2;
        }
    }

    if (admin_api_key.empty() && !admin_api_key_env.empty()) {
        if (const char* env_val = std::getenv(admin_api_key_env.c_str())) {
            admin_api_key = env_val;
        }
        if (admin_api_key.empty()) {
            std::fprintf(stderr,
                "[strix-link-proxy] Failed loading --admin-api-key-env: environment variable '%s' is unset or empty\n",
                admin_api_key_env.c_str());
            return 1;
        }
    }

    std::string listen_host, upstream_host;
    int         listen_port = 0, upstream_port = 0;
    if (!parse_host_port(listen_arg, listen_host, listen_port)) {
        std::fprintf(stderr, "[strix-link-proxy] Invalid --listen '%s' (expected host:port)\n", listen_arg.c_str());
        return 2;
    }

    strix::proxy::ModelManifest manifest;
    const bool lazy_mode = !manifest_path.empty();
    if (lazy_mode) {
        std::string man_err;
        if (!strix::proxy::load_model_manifest_file(manifest_path, manifest, &man_err)) {
            std::fprintf(stderr, "[strix-link-proxy] Failed loading --model-manifest: %s\n", man_err.c_str());
            return 1;
        }
    } else {
        if (!parse_host_port(upstream_arg, upstream_host, upstream_port)) {
            std::fprintf(stderr, "[strix-link-proxy] Invalid --upstream '%s' (expected host:port)\n", upstream_arg.c_str());
            return 2;
        }
    }

    strix::link::Psk psk;
    std::string psk_err;
    if (!psk_file.empty()) {
        if (!strix::link::load_psk_from_file(psk_file, psk, &psk_err)) {
            std::fprintf(stderr, "[strix-link-proxy] Failed loading --psk-file: %s\n", psk_err.c_str());
            return 1;
        }
    } else if (!psk_env.empty()) {
        if (!strix::link::load_psk_from_env(psk_env, psk, &psk_err)) {
            std::fprintf(stderr, "[strix-link-proxy] Failed loading --psk-env: %s\n", psk_err.c_str());
            return 1;
        }
    } else {
        // Fallback default env var if neither flag was given
        if (!strix::link::load_psk_from_env("STRIX_CLUSTER_KEY", psk, &psk_err)) {
            std::fprintf(stderr, "[strix-link-proxy] PSK required via --psk-file <path> or --psk-env <VAR>\n");
            print_usage(argv[0]);
            return 2;
        }
        psk_env = "STRIX_CLUSTER_KEY";
    }

    if (listen_host == "localhost") listen_host = "127.0.0.1";
    if (!lazy_mode) {
        if (upstream_host == "localhost") upstream_host = "127.0.0.1";
        in_addr upstream_check{};
        if (::inet_pton(AF_INET, upstream_host.c_str(), &upstream_check) != 1) {
            std::fprintf(stderr, "[strix-link-proxy] Invalid IPv4 upstream address '%s'\n", upstream_host.c_str());
            return 2;
        }
    }

    if (!strix::link::ensure_sockets_initialized()) {
        std::fprintf(stderr, "[strix-link-proxy] Socket subsystem initialization failed\n");
        return 1;
    }

#ifdef _WIN32
    SOCKET srv_raw = ::socket(AF_INET, SOCK_STREAM, 0);
    if (srv_raw == INVALID_SOCKET) {
        std::fprintf(stderr, "[strix-link-proxy] Failed to create listen socket\n");
        return 1;
    }
    const strix::link::NativeSocket srv = static_cast<strix::link::NativeSocket>(srv_raw);
#else
    int srv = ::socket(AF_INET, SOCK_STREAM, 0);
    if (srv < 0) {
        std::fprintf(stderr, "[strix-link-proxy] Failed to create listen socket\n");
        return 1;
    }
    ::fcntl(srv, F_SETFD, FD_CLOEXEC);
#endif

    int reuse = 1;
#ifdef _WIN32
    ::setsockopt(static_cast<SOCKET>(srv), SOL_SOCKET, SO_REUSEADDR,
                 reinterpret_cast<const char*>(&reuse), sizeof(reuse));
#else
    ::setsockopt(srv, SOL_SOCKET, SO_REUSEADDR, &reuse, sizeof(reuse));
#endif

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port   = htons(static_cast<uint16_t>(listen_port));
    if (::inet_pton(AF_INET, listen_host.c_str(), &addr.sin_addr) != 1) {
        std::fprintf(stderr, "[strix-link-proxy] Invalid IPv4 listen address '%s'\n", listen_host.c_str());
        strix::link::close_native_socket(srv);
        return 1;
    }

#ifdef _WIN32
    const int bind_rc   = ::bind(static_cast<SOCKET>(srv), reinterpret_cast<sockaddr*>(&addr), sizeof(addr));
    const int listen_rc = (bind_rc == 0) ? ::listen(static_cast<SOCKET>(srv), 128) : -1;
#else
    const int bind_rc   = ::bind(srv, reinterpret_cast<sockaddr*>(&addr), sizeof(addr));
    const int listen_rc = (bind_rc == 0) ? ::listen(srv, 128) : -1;
#endif
    if (bind_rc != 0 || listen_rc != 0) {
        std::fprintf(stderr, "[strix-link-proxy] Failed to bind/listen on %s:%d\n", listen_host.c_str(), listen_port);
        strix::link::close_native_socket(srv);
        return 1;
    }

    if (lazy_mode) {
        std::printf("[strix-link-proxy] StrixLink-PQ v1 (X25519+ML-KEM-768+ChaCha20-Poly1305) listening on %s:%d -> lazy manifest (%zu models, idle_unload=%ds, max_loaded=%d, compress=%s, psk=%s)\n",
                    listen_host.c_str(), listen_port,
                    manifest.models.size(),
                    idle_unload_sec,
                    max_loaded_models,
                    compress ? "ON" : "OFF",
                    !psk_file.empty() ? "file" : ("env:" + psk_env).c_str());
    } else {
        std::printf("[strix-link-proxy] StrixLink-PQ v1 (X25519+ML-KEM-768+ChaCha20-Poly1305) listening on %s:%d -> http://%s:%d (compress=%s, psk=%s)\n",
                    listen_host.c_str(), listen_port,
                    upstream_host.c_str(), upstream_port,
                    compress ? "ON" : "OFF",
                    !psk_file.empty() ? "file" : ("env:" + psk_env).c_str());
    }
    std::fflush(stdout);

    struct ProxyState {
        strix::link::Psk                                 psk;
        std::string                                      upstream_host;
        int                                              upstream_port = 0;
        int                                              upstream_timeout_sec = 0;
        int                                              idle_timeout_sec = 0;
        bool                                             compress = true;
        std::shared_ptr<strix::proxy::LazyModelSupervisor> supervisor;
        std::atomic<int>                                 active_conns{0};
        std::mutex                                       conn_mu;
        std::condition_variable                          conn_cv;
    };

    auto state = std::make_shared<ProxyState>();
    state->psk = psk;
    state->upstream_host = upstream_host;
    state->upstream_port = upstream_port;
    state->upstream_timeout_sec = upstream_timeout_sec;
    state->idle_timeout_sec = idle_timeout_sec;
    state->compress = compress;
    if (lazy_mode) {
        strix::proxy::SupervisorConfig scfg;
        scfg.idle_unload_sec      = idle_unload_sec;
        scfg.startup_timeout_sec  = startup_timeout_sec;
        scfg.max_loaded_models    = max_loaded_models;
        scfg.drain_timeout_sec    = drain_timeout_sec;
        scfg.upstream_timeout_sec = upstream_timeout_sec;
        scfg.max_wait_queue       = max_wait_queue;
        scfg.admin_api_key        = admin_api_key;
        state->supervisor = std::make_shared<strix::proxy::LazyModelSupervisor>(
            std::move(manifest), std::move(scfg));
    }

    struct TrackedWorker {
        std::shared_ptr<std::atomic<bool>> done;
        std::thread thread;
    };
    std::vector<TrackedWorker> worker_threads;
    auto reap_finished_workers = [&]() {
        worker_threads.erase(
            std::remove_if(worker_threads.begin(), worker_threads.end(), [](TrackedWorker& w) {
                if (w.done->load(std::memory_order_acquire)) {
                    if (w.thread.joinable()) w.thread.join();
                    return true;
                }
                return false;
            }),
            worker_threads.end());
    };
    while (g_running.load()) {
#ifdef _WIN32
        WSAPOLLFD pfd{};
        pfd.fd     = static_cast<SOCKET>(srv);
        pfd.events = POLLRDNORM;
        const int pr = ::WSAPoll(&pfd, 1, 250);
#else
        struct pollfd pfd{};
        pfd.fd     = srv;
        pfd.events = POLLIN;
        const int pr = ::poll(&pfd, 1, 250);
#endif
        if (pr <= 0) continue;

        sockaddr_in peer{};
        socklen_t peer_len = sizeof(peer);
#ifdef _WIN32
        SOCKET c_raw = ::accept(static_cast<SOCKET>(srv), reinterpret_cast<sockaddr*>(&peer), &peer_len);
        if (c_raw == INVALID_SOCKET) continue;
        const strix::link::NativeSocket cfd = static_cast<strix::link::NativeSocket>(c_raw);
#else
        int cfd = ::accept(srv, reinterpret_cast<sockaddr*>(&peer), &peer_len);
        if (cfd < 0) continue;
        ::fcntl(cfd, F_SETFD, FD_CLOEXEC);
#endif

        if (state->active_conns.load() >= max_conns) {
            strix::link::close_native_socket(cfd);
            continue;
        }

        char peer_ip[INET_ADDRSTRLEN]{};
        ::inet_ntop(AF_INET, &peer.sin_addr, peer_ip, sizeof(peer_ip));
        const std::string peer_str(peer_ip);

        reap_finished_workers();
        state->active_conns.fetch_add(1);
        auto done_flag = std::make_shared<std::atomic<bool>>(false);
        worker_threads.push_back(TrackedWorker{
            done_flag,
            std::thread([state, cfd, peer_str, done_flag]() {
                struct Guard {
                    std::shared_ptr<ProxyState> st;
                    std::shared_ptr<std::atomic<bool>> done;
                    ~Guard() {
                        done->store(true, std::memory_order_release);
                        if (st->active_conns.fetch_sub(1) == 1) {
                            std::lock_guard<std::mutex> lk(st->conn_mu);
                            st->conn_cv.notify_all();
                        }
                    }
                } guard{state, done_flag};

                // Fast-reject non-StrixLink plaintext probes immediately
                if (!strix::link::peek_is_strix_link(cfd, 3000)) {
                    std::printf("[strix-link-proxy] Rejected non-StrixLink/plaintext connection from %s\n", peer_str.c_str());
                    std::fflush(stdout);
                    strix::link::close_native_socket(cfd);
                    return;
                }

                std::string sess_err;
                const bool ok = strix::link::strix_link_accept_and_serve_http(
                    cfd, state->psk,
                    [state, peer_str](const strix::link::LinkServerRequest& req, strix::link::LinkResponseWriter& writer) -> bool {
                        if (state->supervisor) {
                            return state->supervisor->handle_http_request(req, writer, peer_str);
                        }
                        std::string fwd_err;
                        const bool fwd_ok = strix::link::forward_http_to_local_upstream(
                            state->upstream_host, state->upstream_port, req, writer,
                            /*connect_timeout_ms=*/2000,
                            /*read_timeout_ms=*/state->upstream_timeout_sec * 1000,
                            &fwd_err);
                        if (!fwd_ok) {
                            std::printf("[strix-link-proxy] upstream error (%s %s from %s): %s\n",
                                        req.method.c_str(), req.path.c_str(), peer_str.c_str(), fwd_err.c_str());
                            std::fflush(stdout);
                        }
                        // Keep persistent StrixLink-PQ session alive as long as transport isn't broken
                        return !writer.broken();
                    },
                    state->compress,
                    /*handshake_timeout_ms=*/5000,
                    /*idle_timeout_ms=*/state->idle_timeout_sec * 1000,
                    &sess_err,
                    &g_stop_flag);

                if (!ok && !sess_err.empty()) {
                    std::printf("[strix-link-proxy] Rejected/closed session from %s: %s\n",
                                peer_str.c_str(), sess_err.c_str());
                    std::fflush(stdout);
                }
            })
        });
    }

    strix::link::close_native_socket(srv);
    if (state->supervisor) {
        state->supervisor->shutdown();
    }
    for (auto& w : worker_threads) {
        if (w.thread.joinable()) w.thread.join();
    }
    return 0;
}
