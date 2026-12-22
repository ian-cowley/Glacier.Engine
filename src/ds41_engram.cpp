#include "strix/ds41_engram.h"
#include "strix/ds41_ops.h"

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <fcntl.h>
#ifdef __linux__
#include <pthread.h>
#include <sched.h>
#endif
#include <sys/stat.h>
#include <unistd.h>
#endif

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <mutex>
#include <thread>

namespace strix::ds41 {

namespace {

class HeaderJsonCursor {
public:
    HeaderJsonCursor(const char* p, const char* end) noexcept : p_(p), end_(end) {}

    void skip_ws() noexcept {
        while (p_ < end_ && std::isspace(static_cast<unsigned char>(*p_))) ++p_;
    }

    bool consume(char ch) noexcept {
        skip_ws();
        if (p_ < end_ && *p_ == ch) {
            ++p_;
            return true;
        }
        return false;
    }

    char peek() noexcept {
        skip_ws();
        return (p_ < end_) ? *p_ : '\0';
    }

    bool parse_string(std::string& out) {
        skip_ws();
        if (p_ >= end_ || *p_ != '"') return false;
        ++p_;
        out.clear();
        while (p_ < end_) {
            const char c = *p_++;
            if (c == '"') return true;
            if (c == '\\') {
                if (p_ >= end_) return false;
                const char esc = *p_++;
                switch (esc) {
                    case '"': out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/': out.push_back('/'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    default: out.push_back(esc); break;
                }
            } else {
                out.push_back(c);
            }
        }
        return false;
    }

    bool parse_uint64(uint64_t& out) {
        skip_ws();
        if (p_ >= end_ || (*p_ < '0' || *p_ > '9')) return false;
        uint64_t v = 0u;
        while (p_ < end_ && (*p_ >= '0' && *p_ <= '9')) {
            v = v * 10u + static_cast<uint64_t>(*p_++ - '0');
        }
        out = v;
        return true;
    }

    bool skip_value() {
        const char ch = peek();
        if (ch == '\0') return false;
        if (ch == '"') {
            std::string dummy;
            return parse_string(dummy);
        }
        if (ch == '{' || ch == '[') {
            const char open = *p_++;
            const char close = (open == '{') ? '}' : ']';
            int depth = 1;
            while (p_ < end_ && depth > 0) {
                const char c = *p_++;
                if (c == '"') {
                    while (p_ < end_) {
                        const char sc = *p_++;
                        if (sc == '\\') {
                            if (p_ < end_) ++p_;
                        } else if (sc == '"') {
                            break;
                        }
                    }
                } else if (c == open) {
                    ++depth;
                } else if (c == close) {
                    --depth;
                }
            }
            return depth == 0;
        }
        while (p_ < end_ && *p_ != ',' && *p_ != '}' && *p_ != ']' &&
               !std::isspace(static_cast<unsigned char>(*p_))) {
            ++p_;
        }
        return true;
    }

private:
    const char* p_;
    const char* end_;
};

struct RawTensorMeta {
    std::string dtype;
    std::vector<uint64_t> shape;
    uint64_t off_begin = 0u;
    uint64_t off_end = 0u;
};

#ifdef __linux__
void pin_aux_thread_off_omp() noexcept {
    const long ncpus = ::sysconf(_SC_NPROCESSORS_ONLN);
    if (ncpus <= 1) return;
    cpu_set_t cpuset;
    CPU_ZERO(&cpuset);
    const long first = (ncpus >= 24) ? 16 : 0;
    for (long c = first; c < ncpus; ++c) {
        CPU_SET(static_cast<size_t>(c), &cpuset);
    }
    (void)::pthread_setaffinity_np(::pthread_self(), sizeof(cpu_set_t), &cpuset);
}
#endif

} // namespace

// ============================================================================
// Ds41NgramHasher
// ============================================================================
bool Ds41NgramHasher::load_meta(const std::string& meta_path, std::string* err) {
    std::ifstream ifs(meta_path, std::ios::binary | std::ios::ate);
    if (!ifs) {
        if (err) *err = "Failed to open engram meta file: " + meta_path;
        return false;
    }
    const auto sz = static_cast<size_t>(ifs.tellg());
    ifs.seekg(0);
    std::vector<uint8_t> buf(sz);
    if (sz > 0u && !ifs.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(sz))) {
        if (err) *err = "Failed to read engram meta file: " + meta_path;
        return false;
    }
    return load_meta_memory(buf.data(), buf.size(), err);
}

bool Ds41NgramHasher::load_meta_memory(const uint8_t* data, size_t size, std::string* err) {
    if (!data || size < sizeof(StrixEngramMetaHeader)) {
        if (err) *err = "Engram meta buffer truncated";
        return false;
    }
    StrixEngramMetaHeader hdr{};
    std::memcpy(&hdr, data, sizeof(hdr));
    if (std::memcmp(hdr.magic, "STRIXEN1", 8) != 0 || hdr.version != 1u) {
        if (err) *err = "Invalid engram meta magic/version";
        return false;
    }
    if (hdr.n_layers == 0u || hdr.n_layers > 2u || hdr.max_ngram_size < 2u || hdr.max_ngram_size > 8u || hdr.n_heads == 0u || hdr.vocab_size == 0u) {
        if (err) *err = "Invalid engram meta dimensions";
        return false;
    }

    const size_t n_hash_cols = static_cast<size_t>(hdr.max_ngram_size - 1u) * hdr.n_heads;
    const size_t tmap_bytes = static_cast<size_t>(hdr.vocab_size) * sizeof(uint32_t);
    const size_t mult_elems = static_cast<size_t>(hdr.n_layers) * hdr.max_ngram_size;
    const size_t tbl_elems = static_cast<size_t>(hdr.n_layers) * n_hash_cols;
    const size_t expected = sizeof(StrixEngramMetaHeader) + tmap_bytes +
                            mult_elems * sizeof(int64_t) + 2u * tbl_elems * sizeof(int64_t);
    if (size != expected) {
        if (err) *err = "Engram meta payload size mismatch";
        return false;
    }

    hdr_ = hdr;
    const uint8_t* p = data + sizeof(StrixEngramMetaHeader);
    token_map_.resize(hdr_.vocab_size);
    std::memcpy(token_map_.data(), p, tmap_bytes);
    p += tmap_bytes;

    multipliers_.resize(mult_elems);
    std::memcpy(multipliers_.data(), p, mult_elems * sizeof(int64_t));
    p += mult_elems * sizeof(int64_t);

    primes_.resize(tbl_elems);
    std::memcpy(primes_.data(), p, tbl_elems * sizeof(int64_t));
    p += tbl_elems * sizeof(int64_t);

    offsets_.resize(tbl_elems);
    std::memcpy(offsets_.data(), p, tbl_elems * sizeof(int64_t));

    comp_cache_.clear();
    return true;
}

int Ds41NgramHasher::layer_index(uint32_t layer_id) const noexcept {
    for (uint32_t i = 0u; i < hdr_.n_layers && i < 2u; ++i) {
        if (hdr_.layer_ids[i] == layer_id) return static_cast<int>(i);
    }
    return -1;
}

void Ds41NgramHasher::reset() {
    comp_cache_.clear();
}

void Ds41NgramHasher::rollback(uint32_t keep_pos) {
    if (comp_cache_.size() > keep_pos) {
        comp_cache_.resize(keep_pos);
    }
}

bool Ds41NgramHasher::compute_hashes(uint32_t layer_id,
                                     const uint32_t* token_ids,
                                     uint32_t B,
                                     uint32_t start_pos,
                                     std::vector<int64_t>& out_hashes,
                                     bool record_tokens,
                                     std::string* err) {
    if (!loaded()) {
        if (err) *err = "Engram meta not loaded";
        return false;
    }
    const int li = layer_index(layer_id);
    if (li < 0) {
        if (err) *err = "Requested layer_id not present in engram meta";
        return false;
    }
    if (B == 0u || !token_ids) {
        out_hashes.clear();
        return true;
    }

    const size_t end_pos = static_cast<size_t>(start_pos) + B;
    if (comp_cache_.size() < end_pos) {
        comp_cache_.resize(end_pos, static_cast<int64_t>(hdr_.pad_id));
    }
    if (record_tokens) {
        for (uint32_t b = 0u; b < B; ++b) {
            const uint32_t tid = token_ids[b];
            comp_cache_[static_cast<size_t>(start_pos) + b] =
                (tid < token_map_.size()) ? static_cast<int64_t>(token_map_[tid])
                                          : static_cast<int64_t>(hdr_.pad_id);
        }
    }

    const uint32_t max_ng = hdr_.max_ngram_size;
    const uint32_t nh = hdr_.n_heads;
    const uint32_t ncols = (max_ng - 1u) * nh;
    const int64_t* m_row = multipliers_.data() + static_cast<size_t>(li) * max_ng;
    const int64_t* p_row = primes_.data() + static_cast<size_t>(li) * ncols;
    const int64_t* o_row = offsets_.data() + static_cast<size_t>(li) * ncols;

    out_hashes.resize(static_cast<size_t>(B) * ncols);
    for (uint32_t b = 0u; b < B; ++b) {
        const uint32_t pos = start_pos + b;
        bool blocked = false;
        int64_t toks[8]{};
        for (uint32_t shift = 0u; shift < max_ng; ++shift) {
            int64_t src = static_cast<int64_t>(hdr_.pad_id);
            if (pos >= shift) {
                src = comp_cache_[static_cast<size_t>(pos - shift)];
            } else {
                blocked = true;
            }
            if (src == kDeadToken) blocked = true;
            toks[shift] = blocked ? static_cast<int64_t>(hdr_.pad_id) : src;
        }

        int64_t rolling = toks[0] * m_row[0];
        int64_t* dst = out_hashes.data() + static_cast<size_t>(b) * ncols;
        for (uint32_t ng = 1u; ng < max_ng; ++ng) {
            rolling ^= (toks[ng] * m_row[ng]);
            const uint64_t uroll = static_cast<uint64_t>(rolling);
            for (uint32_t h = 0u; h < nh; ++h) {
                const uint32_t c = (ng - 1u) * nh + h;
                if (p_row[c] <= 0) return false;
                const uint64_t pr = static_cast<uint64_t>(p_row[c]);
                dst[c] = static_cast<int64_t>(uroll % pr) + o_row[c];
            }
        }
    }
    return true;
}

// ============================================================================
// Ds41EngramTable (Deduplicated RAM LRU/LFU Cache + Overlapped / pread-pool NVMe I/O)
// ============================================================================
struct Ds41EngramTable::Impl {
    static constexpr size_t kWinMaxInflight = 32u;
    static constexpr size_t kLinuxIoThreads = 16u;
    static constexpr size_t kCacheWays = 4u;

    struct ReadReq {
        uint64_t offset = 0u;
        void* dst = nullptr;
        size_t bytes = 0u;
    };

    struct CacheMeta {
        uint64_t row = UINT64_MAX;
        uint32_t freq = 0u;
        uint32_t tick = 0u;
    };

#ifdef _WIN32
    HANDLE h_file = INVALID_HANDLE_VALUE;
    std::array<HANDLE, kWinMaxInflight> evs{};
#else
    int fd = -1;
    std::vector<std::thread> io_workers;
    std::mutex io_mu;
    std::condition_variable io_cv;
    std::condition_variable io_done_cv;
    const ReadReq* active_reqs = nullptr;
    size_t active_count = 0u;
    std::atomic<size_t> active_next{0u};
    size_t workers_remaining = 0u;
    uint64_t job_gen = 0u;
    bool io_stop = false;
    bool active_ok = true;
#endif
    uint64_t file_size = 0u;

    // 4-way set-associative raw-row cache (head_dim + scale_bytes contiguous per row)
    std::mutex cache_mu;
    std::mutex batch_mu;
    size_t row_raw_bytes = 0u;
    size_t n_sets = 0u;
    std::vector<CacheMeta> cache_meta;
    std::vector<uint8_t> cache_data;
    uint64_t clock_tick = 0u;
    std::atomic<uint64_t> cache_hits{0u};
    std::atomic<uint64_t> cache_lookups{0u};

    ~Impl() { reset(); }

#ifndef _WIN32
    void start_pool() {
        if (!io_workers.empty()) return;
        io_stop = false;
        io_workers.reserve(kLinuxIoThreads);
        for (size_t t = 0u; t < kLinuxIoThreads; ++t) {
            io_workers.emplace_back([this]() {
#ifdef __linux__
                pin_aux_thread_off_omp();
#endif
                uint64_t seen_gen = 0u;
                while (true) {
                    const ReadReq* reqs = nullptr;
                    size_t count = 0u;
                    {
                        std::unique_lock<std::mutex> lk(io_mu);
                        io_cv.wait(lk, [&]() { return io_stop || job_gen != seen_gen; });
                        if (io_stop) return;
                        seen_gen = job_gen;
                        reqs = active_reqs;
                        count = active_count;
                    }
                    bool local_ok = true;
                    while (true) {
                        const size_t i = active_next.fetch_add(1u, std::memory_order_relaxed);
                        if (i >= count) break;
                        const ReadReq& r = reqs[i];
                        if (!read_at(r.offset, r.dst, r.bytes)) {
                            local_ok = false;
                        }
                    }
                    {
                        std::lock_guard<std::mutex> lk(io_mu);
                        if (!local_ok) active_ok = false;
                        if (--workers_remaining == 0u) {
                            io_done_cv.notify_one();
                        }
                    }
                }
            });
        }
    }

    void stop_pool() {
        if (io_workers.empty()) return;
        {
            std::lock_guard<std::mutex> lk(io_mu);
            io_stop = true;
        }
        io_cv.notify_all();
        for (auto& w : io_workers) {
            if (w.joinable()) w.join();
        }
        io_workers.clear();
        io_stop = false;
    }
#endif

    void init_cache(uint64_t num_embeddings, size_t raw_bytes, size_t budget_bytes) {
        std::lock_guard<std::mutex> lk(cache_mu);
        row_raw_bytes = raw_bytes;
        clock_tick = 0u;
        cache_hits.store(0u, std::memory_order_relaxed);
        cache_lookups.store(0u, std::memory_order_relaxed);
        if (budget_bytes == 0u || raw_bytes == 0u || num_embeddings == 0u) {
            n_sets = 0u;
            cache_meta.clear();
            cache_data.clear();
            return;
        }
        size_t max_slots = budget_bytes / raw_bytes;
        if (num_embeddings < static_cast<uint64_t>(max_slots)) {
            max_slots = static_cast<size_t>(num_embeddings);
        }
        if (max_slots == 0u) {
            n_sets = 0u;
            cache_meta.clear();
            cache_data.clear();
            return;
        }
        n_sets = std::max<size_t>(1u, (max_slots + kCacheWays - 1u) / kCacheWays);
        const size_t total_slots = n_sets * kCacheWays;
        cache_meta.assign(total_slots, CacheMeta{});
        cache_data.assign(total_slots * row_raw_bytes, 0u);
    }

    void reset() noexcept {
#ifdef _WIN32
        for (HANDLE& ev : evs) {
            if (ev != nullptr) {
                ::CloseHandle(ev);
                ev = nullptr;
            }
        }
        if (h_file != INVALID_HANDLE_VALUE) {
            ::CloseHandle(h_file);
            h_file = INVALID_HANDLE_VALUE;
        }
#else
        stop_pool();
        if (fd >= 0) {
            ::close(fd);
            fd = -1;
        }
#endif
        file_size = 0u;
        std::lock_guard<std::mutex> lk(cache_mu);
        row_raw_bytes = 0u;
        n_sets = 0u;
        cache_meta.clear();
        cache_data.clear();
        clock_tick = 0u;
    }

    bool read_at(uint64_t offset, void* dst, size_t bytes) const noexcept {
        if (offset > file_size || bytes > file_size - offset) return false;
        if (bytes == 0u) return true;
#ifdef _WIN32
        HANDLE h_ev = ::CreateEventA(nullptr, TRUE, FALSE, nullptr);
        if (h_ev == nullptr) return false;
        uint8_t* out = static_cast<uint8_t*>(dst);
        size_t done = 0u;
        bool ok = true;
        while (done < bytes) {
            OVERLAPPED ov{};
            const uint64_t cur = offset + done;
            ov.Offset = static_cast<DWORD>(cur & 0xFFFFFFFFull);
            ov.OffsetHigh = static_cast<DWORD>(cur >> 32);
            ov.hEvent = h_ev;
            ::ResetEvent(h_ev);
            const DWORD want = static_cast<DWORD>(std::min<size_t>(bytes - done, 1u << 24));
            DWORD got = 0u;
            if (!::ReadFile(h_file, out + done, want, &got, &ov)) {
                if (::GetLastError() != ERROR_IO_PENDING ||
                    !::GetOverlappedResult(h_file, &ov, &got, TRUE) || got == 0u) {
                    ok = false;
                    break;
                }
            } else if (got == 0u) {
                ok = false;
                break;
            }
            done += got;
        }
        ::CloseHandle(h_ev);
        return ok;
#else
        uint8_t* out = static_cast<uint8_t*>(dst);
        size_t done = 0u;
        while (done < bytes) {
            const ssize_t r = ::pread(fd, out + done, bytes - done, static_cast<off_t>(offset + done));
            if (r <= 0) return false;
            done += static_cast<size_t>(r);
        }
        return true;
#endif
    }

    bool read_batch(const ReadReq* reqs, size_t n) {
        if (n == 0u) return true;
        for (size_t i = 0u; i < n; ++i) {
            if (reqs[i].offset > file_size || reqs[i].bytes > file_size - reqs[i].offset) return false;
        }
        std::lock_guard<std::mutex> batch_lk(batch_mu);
#ifdef _WIN32
        if (n == 1u || evs[0] == nullptr) {
            for (size_t i = 0u; i < n; ++i) {
                if (!read_at(reqs[i].offset, reqs[i].dst, reqs[i].bytes)) return false;
            }
            return true;
        }
        struct PendingSlot {
            OVERLAPPED ov{};
            size_t done = 0u;
            bool active = false;
            bool pending = false;
            const ReadReq* req = nullptr;
        };
        std::array<PendingSlot, kWinMaxInflight> slots{};
        size_t next_idx = 0u;
        while (next_idx < n) {
            const size_t batch = std::min<size_t>(kWinMaxInflight, n - next_idx);
            for (size_t s = 0u; s < batch; ++s) {
                slots[s].req = &reqs[next_idx + s];
                slots[s].done = 0u;
                slots[s].active = (slots[s].req->bytes > 0u);
                slots[s].pending = false;
            }
            next_idx += batch;

            bool any_active = true;
            while (any_active) {
                any_active = false;
                for (size_t s = 0u; s < batch; ++s) {
                    PendingSlot& ps = slots[s];
                    if (!ps.active) continue;
                    std::memset(&ps.ov, 0, sizeof(OVERLAPPED));
                    const uint64_t cur = ps.req->offset + ps.done;
                    ps.ov.Offset = static_cast<DWORD>(cur & 0xFFFFFFFFull);
                    ps.ov.OffsetHigh = static_cast<DWORD>(cur >> 32);
                    ps.ov.hEvent = evs[s];
                    ::ResetEvent(evs[s]);
                    const DWORD want = static_cast<DWORD>(std::min<size_t>(ps.req->bytes - ps.done, 1u << 24));
                    DWORD got = 0u;
                    if (::ReadFile(h_file, static_cast<uint8_t*>(ps.req->dst) + ps.done, want, &got, &ps.ov)) {
                        if (got == 0u) {
                            for (size_t k = 0u; k < s; ++k) {
                                if (slots[k].pending) {
                                    DWORD dgot = 0u;
                                    ::GetOverlappedResult(h_file, &slots[k].ov, &dgot, TRUE);
                                }
                            }
                            return false;
                        }
                        ps.done += got;
                        ps.pending = false;
                        if (ps.done >= ps.req->bytes) ps.active = false;
                        else any_active = true;
                    } else if (::GetLastError() == ERROR_IO_PENDING) {
                        ps.pending = true;
                        any_active = true;
                    } else {
                        for (size_t k = 0u; k < s; ++k) {
                            if (slots[k].pending) {
                                DWORD dgot = 0u;
                                ::GetOverlappedResult(h_file, &slots[k].ov, &dgot, TRUE);
                            }
                        }
                        return false;
                    }
                }
                for (size_t s = 0u; s < batch; ++s) {
                    PendingSlot& ps = slots[s];
                    if (!ps.pending) continue;
                    DWORD got = 0u;
                    if (!::GetOverlappedResult(h_file, &ps.ov, &got, TRUE) || got == 0u) {
                        for (size_t k = s + 1u; k < batch; ++k) {
                            if (slots[k].pending) {
                                DWORD dgot = 0u;
                                ::GetOverlappedResult(h_file, &slots[k].ov, &dgot, TRUE);
                            }
                        }
                        return false;
                    }
                    ps.pending = false;
                    ps.done += got;
                    if (ps.done >= ps.req->bytes) ps.active = false;
                    else any_active = true;
                }
            }
        }
        return true;
#else
        if (n <= 2u || io_workers.empty()) {
            for (size_t i = 0u; i < n; ++i) {
                if (!read_at(reqs[i].offset, reqs[i].dst, reqs[i].bytes)) return false;
            }
            return true;
        }
        std::unique_lock<std::mutex> lk(io_mu);
        active_reqs = reqs;
        active_count = n;
        active_next.store(0u, std::memory_order_relaxed);
        active_ok = true;
        workers_remaining = io_workers.size();
        ++job_gen;
        io_cv.notify_all();
        io_done_cv.wait(lk, [&]() { return workers_remaining == 0u; });
        const bool ok = active_ok;
        active_reqs = nullptr;
        active_count = 0u;
        return ok;
#endif
    }
};

Ds41EngramTable::Ds41EngramTable() : impl_(std::make_unique<Impl>()) {}
Ds41EngramTable::~Ds41EngramTable() = default;

uint64_t Ds41EngramTable::cache_hits() const noexcept {
    return impl_ ? impl_->cache_hits.load(std::memory_order_relaxed) : 0u;
}

uint64_t Ds41EngramTable::cache_lookups() const noexcept {
    return impl_ ? impl_->cache_lookups.load(std::memory_order_relaxed) : 0u;
}

bool Ds41EngramTable::is_open() const noexcept {
#ifdef _WIN32
    return impl_ && impl_->h_file != INVALID_HANDLE_VALUE;
#else
    return impl_ && impl_->fd >= 0;
#endif
}

void Ds41EngramTable::close() {
    if (impl_) impl_->reset();
    num_embeddings_ = 0u;
    weight_data_off_ = 0u;
    scale_data_off_ = 0u;
    scale_dtype_.clear();
}

bool Ds41EngramTable::open(const std::string& safetensors_path, uint32_t layer_idx, std::string* err) {
    close();
    layer_idx_ = layer_idx;
#ifdef _WIN32
    impl_->h_file = ::CreateFileA(safetensors_path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr,
                                  OPEN_EXISTING, FILE_FLAG_RANDOM_ACCESS | FILE_FLAG_OVERLAPPED, nullptr);
    if (impl_->h_file == INVALID_HANDLE_VALUE) {
        if (err) *err = "CreateFileA failed for " + safetensors_path;
        return false;
    }
    for (HANDLE& ev : impl_->evs) {
        ev = ::CreateEventA(nullptr, TRUE, FALSE, nullptr);
        if (ev == nullptr) {
            if (err) *err = "CreateEventA failed for " + safetensors_path;
            close();
            return false;
        }
    }
    LARGE_INTEGER li{};
    if (!::GetFileSizeEx(impl_->h_file, &li) || li.QuadPart < 16) {
        if (err) *err = "GetFileSizeEx failed or tiny file: " + safetensors_path;
        close();
        return false;
    }
    impl_->file_size = static_cast<uint64_t>(li.QuadPart);
#else
    impl_->fd = ::open(safetensors_path.c_str(), O_RDONLY);
    if (impl_->fd < 0) {
        if (err) *err = "open() failed for " + safetensors_path;
        return false;
    }
#if defined(POSIX_FADV_RANDOM)
    ::posix_fadvise(impl_->fd, 0, 0, POSIX_FADV_RANDOM);
#endif
    struct stat st{};
    if (::fstat(impl_->fd, &st) != 0 || st.st_size < 16) {
        if (err) *err = "fstat() failed or tiny file: " + safetensors_path;
        close();
        return false;
    }
    impl_->file_size = static_cast<uint64_t>(st.st_size);
    impl_->start_pool();
#endif

    uint64_t hdr_len = 0u;
    if (!impl_->read_at(0u, &hdr_len, sizeof(hdr_len)) ||
        hdr_len == 0u || hdr_len > (64ull * 1024ull * 1024ull) ||
        8u + hdr_len > impl_->file_size) {
        if (err) *err = "Invalid safetensors header length in " + safetensors_path;
        close();
        return false;
    }

    std::string json_hdr(static_cast<size_t>(hdr_len), '\0');
    if (!impl_->read_at(8u, json_hdr.data(), static_cast<size_t>(hdr_len))) {
        if (err) *err = "Failed reading safetensors header JSON in " + safetensors_path;
        close();
        return false;
    }
    const uint64_t data_base = 8u + hdr_len;

    HeaderJsonCursor cur(json_hdr.data(), json_hdr.data() + json_hdr.size());
    if (!cur.consume('{')) {
        if (err) *err = "Invalid JSON header in " + safetensors_path;
        close();
        return false;
    }

    char w_name_pref[64], s_name_pref[64];
    std::snprintf(w_name_pref, sizeof(w_name_pref), "layers.%u.engram.embed.weight", layer_idx);
    std::snprintf(s_name_pref, sizeof(s_name_pref), "layers.%u.engram.embed.scale", layer_idx);

    RawTensorMeta w_meta{}, s_meta{};
    bool has_w = false, has_s = false;
    std::string tname;
    while (cur.peek() != '}' && cur.peek() != '\0') {
        if (!cur.parse_string(tname) || !cur.consume(':')) {
            close();
            if (err) *err = "Malformed safetensors key in " + safetensors_path;
            return false;
        }
        if (tname == "__metadata__") {
            if (!cur.skip_value()) { close(); return false; }
        } else {
            if (!cur.consume('{')) { close(); return false; }
            RawTensorMeta meta;
            std::string fk;
            while (cur.peek() != '}' && cur.peek() != '\0') {
                if (!cur.parse_string(fk) || !cur.consume(':')) { close(); return false; }
                if (fk == "dtype") {
                    if (!cur.parse_string(meta.dtype)) { close(); return false; }
                } else if (fk == "shape") {
                    if (!cur.consume('[')) { close(); return false; }
                    while (cur.peek() != ']' && cur.peek() != '\0') {
                        uint64_t d = 0u;
                        if (!cur.parse_uint64(d)) { close(); return false; }
                        meta.shape.push_back(d);
                        cur.consume(',');
                    }
                    if (!cur.consume(']')) { close(); return false; }
                } else if (fk == "data_offsets") {
                    if (!cur.consume('[') || !cur.parse_uint64(meta.off_begin) || !cur.consume(',') ||
                        !cur.parse_uint64(meta.off_end) || !cur.consume(']')) {
                        close();
                        return false;
                    }
                } else {
                    if (!cur.skip_value()) { close(); return false; }
                }
                cur.consume(',');
            }
            if (!cur.consume('}')) { close(); return false; }

            if (tname == w_name_pref || tname == "engram.embed.weight") {
                w_meta = std::move(meta);
                has_w = true;
            } else if (tname == s_name_pref || tname == "engram.embed.scale") {
                s_meta = std::move(meta);
                has_s = true;
            }
        }
        cur.consume(',');
    }

    if (!has_w || !has_s || w_meta.shape.size() != 2u || s_meta.shape.size() != 2u) {
        if (err) *err = "Missing embed.weight or embed.scale for engram layer in " + safetensors_path;
        close();
        return false;
    }
    if (w_meta.dtype != "F8_E4M3") {
        if (err) *err = "Unsupported engram embed.weight dtype: " + w_meta.dtype;
        close();
        return false;
    }
    num_embeddings_ = w_meta.shape[0];
    head_dim_ = static_cast<uint32_t>(w_meta.shape[1]);
    scale_cols_ = static_cast<uint32_t>(s_meta.shape[1]);
    scale_dtype_ = s_meta.dtype;
    weight_data_off_ = data_base + w_meta.off_begin;
    scale_data_off_ = data_base + s_meta.off_begin;

    size_t scale_elem_bytes = 1u;
    if (scale_dtype_ == "F32") scale_elem_bytes = 4u;
    else if (scale_dtype_ == "BF16") scale_elem_bytes = 2u;
    const size_t row_raw_bytes = static_cast<size_t>(head_dim_) + static_cast<size_t>(scale_cols_) * scale_elem_bytes;

    size_t budget_bytes = 1024ull * 1024ull * 1024ull;
    if (has_cache_budget_override_) {
        budget_bytes = cache_budget_override_;
    } else if (const char* env_mb = std::getenv("STRIX_ENGRAM_CACHE_MB")) {
        char* endp = nullptr;
        const long long mb = std::strtoll(env_mb, &endp, 10);
        if (endp != env_mb && mb >= 0) {
            const uint64_t clamped_mb = std::min<uint64_t>(static_cast<uint64_t>(mb), 8192ull);
            budget_bytes = static_cast<size_t>(clamped_mb) * 1024ull * 1024ull;
        }
    }
    impl_->init_cache(num_embeddings_, row_raw_bytes, budget_bytes);
    return true;
}

bool Ds41EngramTable::lookup(const int64_t* hash_ids,
                             uint32_t B,
                             uint32_t n_cols,
                             std::vector<float>& out_embeds,
                             std::string* err) const {
    if (!is_open()) {
        if (err) *err = "Ds41EngramTable not open";
        return false;
    }
    if (B == 0u || n_cols == 0u) {
        out_embeds.clear();
        return true;
    }

    const size_t out_stride = static_cast<size_t>(n_cols) * head_dim_;
    out_embeds.assign(static_cast<size_t>(B) * out_stride, 0.0f);

    const uint32_t block_size = (scale_cols_ > 0u) ? (head_dim_ / scale_cols_) : 32u;
    size_t scale_elem_bytes = 1u;
    if (scale_dtype_ == "F32") scale_elem_bytes = 4u;
    else if (scale_dtype_ == "BF16") scale_elem_bytes = 2u;
    const size_t scale_bytes = static_cast<size_t>(scale_cols_) * scale_elem_bytes;
    const size_t row_raw_bytes = static_cast<size_t>(head_dim_) + scale_bytes;

    const size_t total_lookups = static_cast<size_t>(B) * n_cols;
    std::vector<uint64_t> uniq_rows;
    uniq_rows.reserve(total_lookups);
    std::vector<uint32_t> map_idx(total_lookups, 0u);

    for (size_t idx = 0u; idx < total_lookups; ++idx) {
        const int64_t raw_row = hash_ids[idx];
        if (raw_row < 0 || static_cast<uint64_t>(raw_row) >= num_embeddings_) {
            if (err) *err = "Engram hash_id out of range";
            return false;
        }
        const uint64_t row = static_cast<uint64_t>(raw_row);
        uint32_t found = UINT32_MAX;
        for (uint32_t u = 0u; u < uniq_rows.size(); ++u) {
            if (uniq_rows[u] == row) {
                found = u;
                break;
            }
        }
        if (found == UINT32_MAX) {
            found = static_cast<uint32_t>(uniq_rows.size());
            uniq_rows.push_back(row);
        }
        map_idx[idx] = found;
    }

    const size_t n_uniq = uniq_rows.size();
    std::vector<uint8_t> raw_rows(n_uniq * row_raw_bytes);
    std::vector<uint32_t> miss_uniq_idxs;
    std::vector<Impl::ReadReq> reqs;
    miss_uniq_idxs.reserve(n_uniq);
    reqs.reserve(n_uniq * 2u);

    impl_->cache_lookups.fetch_add(static_cast<uint64_t>(total_lookups), std::memory_order_relaxed);
    size_t hits_this_call = total_lookups - n_uniq; // intra-batch deduplicated hits

    {
        std::lock_guard<std::mutex> lk(impl_->cache_mu);
        const size_t n_sets = impl_->n_sets;
        for (size_t u = 0u; u < n_uniq; ++u) {
            const uint64_t row = uniq_rows[u];
            bool hit = false;
            if (n_sets > 0u) {
                const size_t set_idx = static_cast<size_t>((row * 11400714819323198485ull) % n_sets);
                const size_t base = set_idx * Impl::kCacheWays;
                const uint32_t tick = static_cast<uint32_t>(++impl_->clock_tick);
                for (size_t w = 0u; w < Impl::kCacheWays; ++w) {
                    Impl::CacheMeta& m = impl_->cache_meta[base + w];
                    if (m.row == row) {
                        if (m.freq < UINT32_MAX) ++m.freq;
                        m.tick = tick;
                        std::memcpy(raw_rows.data() + u * row_raw_bytes,
                                    impl_->cache_data.data() + (base + w) * row_raw_bytes,
                                    row_raw_bytes);
                        hit = true;
                        ++hits_this_call;
                        break;
                    }
                }
            }
            if (!hit) {
                miss_uniq_idxs.push_back(static_cast<uint32_t>(u));
                uint8_t* dst_row = raw_rows.data() + u * row_raw_bytes;
                reqs.push_back({weight_data_off_ + row * head_dim_, dst_row, head_dim_});
                reqs.push_back({scale_data_off_ + row * scale_bytes, dst_row + head_dim_, scale_bytes});
            }
        }
    }
    impl_->cache_hits.fetch_add(static_cast<uint64_t>(hits_this_call), std::memory_order_relaxed);

    if (!reqs.empty()) {
        if (!impl_->read_batch(reqs.data(), reqs.size())) {
            if (err) *err = "Failed NVMe read for engram row";
            return false;
        }
        std::lock_guard<std::mutex> lk(impl_->cache_mu);
        const size_t n_sets = impl_->n_sets;
        if (n_sets > 0u) {
            for (uint32_t u : miss_uniq_idxs) {
                const uint64_t row = uniq_rows[u];
                const size_t set_idx = static_cast<size_t>((row * 11400714819323198485ull) % n_sets);
                const size_t base = set_idx * Impl::kCacheWays;
                const uint32_t tick = static_cast<uint32_t>(++impl_->clock_tick);

                size_t victim = Impl::kCacheWays;
                bool already_in = false;
                for (size_t w = 0u; w < Impl::kCacheWays; ++w) {
                    Impl::CacheMeta& m = impl_->cache_meta[base + w];
                    if (m.row == row) {
                        if (m.freq < UINT32_MAX) ++m.freq;
                        m.tick = tick;
                        already_in = true;
                        break;
                    }
                    if (m.row == UINT64_MAX && victim == Impl::kCacheWays) {
                        victim = w;
                    }
                }
                if (already_in) continue;
                if (victim == Impl::kCacheWays) {
                    victim = 0u;
                    for (size_t w = 1u; w < Impl::kCacheWays; ++w) {
                        const Impl::CacheMeta& mv = impl_->cache_meta[base + victim];
                        const Impl::CacheMeta& mw = impl_->cache_meta[base + w];
                        if (mw.freq < mv.freq || (mw.freq == mv.freq && mw.tick < mv.tick)) {
                            victim = w;
                        }
                    }
                    for (size_t w = 0u; w < Impl::kCacheWays; ++w) {
                        if (w != victim) impl_->cache_meta[base + w].freq >>= 1;
                    }
                }
                impl_->cache_meta[base + victim] = Impl::CacheMeta{row, 1u, tick};
                std::memcpy(impl_->cache_data.data() + (base + victim) * row_raw_bytes,
                            raw_rows.data() + static_cast<size_t>(u) * row_raw_bytes,
                            row_raw_bytes);
            }
        }
    }

    const bool is_ue8m0 = (scale_dtype_ == "F8_E8M0");
    if (!is_ue8m0 && scale_dtype_ != "F32" && scale_dtype_ != "BF16") {
        if (err) *err = "Unsupported engram embed.scale dtype: " + scale_dtype_;
        return false;
    }

    std::vector<float> uniq_f32(n_uniq * head_dim_);
    std::vector<uint8_t> unit_sc;
    std::vector<float> sc_f32;
    if (!is_ue8m0) {
        unit_sc.assign(scale_cols_, 127u);
        sc_f32.assign(scale_cols_, 1.0f);
    }

    for (size_t u = 0u; u < n_uniq; ++u) {
        const uint8_t* w_buf = raw_rows.data() + u * row_raw_bytes;
        const uint8_t* s_buf = w_buf + head_dim_;
        float* dst = uniq_f32.data() + u * head_dim_;
        if (is_ue8m0) {
            ds41_dequant_fp8_e4m3_ue8m0(w_buf, s_buf, dst, head_dim_, block_size);
        } else {
            ds41_dequant_fp8_e4m3_ue8m0(w_buf, unit_sc.data(), dst, head_dim_, block_size);
            if (scale_dtype_ == "F32") {
                std::memcpy(sc_f32.data(), s_buf, scale_cols_ * sizeof(float));
            } else {
                ds41_bf16_to_f32(reinterpret_cast<const uint16_t*>(s_buf), sc_f32.data(), scale_cols_);
            }
            for (uint32_t sb = 0u; sb < scale_cols_; ++sb) {
                const uint32_t beg = sb * block_size;
                const uint32_t end = std::min<uint32_t>(head_dim_, beg + block_size);
                for (uint32_t c = beg; c < end; ++c) dst[c] *= sc_f32[sb];
            }
        }
    }

    const size_t row_f32_bytes = static_cast<size_t>(head_dim_) * sizeof(float);
    for (size_t idx = 0u; idx < total_lookups; ++idx) {
        std::memcpy(out_embeds.data() + idx * head_dim_,
                    uniq_f32.data() + static_cast<size_t>(map_idx[idx]) * head_dim_,
                    row_f32_bytes);
    }
    return true;
}

} // namespace strix::ds41
