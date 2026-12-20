#include "strix/nemochonk_moe.h"
#include "strix/htq2_format.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <limits>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#if defined(_WIN32)
  #ifndef NOMINMAX
    #define NOMINMAX
  #endif
  #include <windows.h>
#else
  #include <fcntl.h>
  #include <sys/mman.h>
  #include <sys/stat.h>
  #include <unistd.h>
#endif

namespace strix::nemochonk {
namespace {

namespace fs = std::filesystem;

void write_err(char* buf, size_t cap, const std::string& msg) {
    if (!buf || cap == 0u) return;
    const size_t n = std::min(cap - 1u, msg.size());
    if (n > 0u) std::memcpy(buf, msg.data(), n);
    buf[n] = '\0';
}

struct MappedFile {
    const uint8_t* ptr = nullptr;
    size_t size = 0u;
#if defined(_WIN32)
    HANDLE file = INVALID_HANDLE_VALUE;
    HANDLE mapping = nullptr;
#else
    int fd = -1;
#endif

    MappedFile() = default;
    ~MappedFile() { close(); }
    MappedFile(const MappedFile&) = delete;
    MappedFile& operator=(const MappedFile&) = delete;

    void close() {
#if defined(_WIN32)
        if (ptr) {
            UnmapViewOfFile(ptr);
            ptr = nullptr;
        }
        if (mapping) {
            CloseHandle(mapping);
            mapping = nullptr;
        }
        if (file != INVALID_HANDLE_VALUE) {
            CloseHandle(file);
            file = INVALID_HANDLE_VALUE;
        }
#else
        if (ptr && size > 0u) {
            munmap(const_cast<uint8_t*>(ptr), size);
            ptr = nullptr;
        }
        if (fd >= 0) {
            ::close(fd);
            fd = -1;
        }
#endif
        size = 0u;
    }

    bool open(const fs::path& path, std::string* err) {
        close();
#if defined(_WIN32)
        file = CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr,
                           OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL | FILE_FLAG_RANDOM_ACCESS, nullptr);
        if (file == INVALID_HANDLE_VALUE) {
            if (err) *err = "Failed to open file: " + path.string();
            return false;
        }
        LARGE_INTEGER li{};
        if (!GetFileSizeEx(file, &li) || li.QuadPart <= 0) {
            if (err) *err = "Invalid file size: " + path.string();
            close();
            return false;
        }
        size = static_cast<size_t>(li.QuadPart);
        mapping = CreateFileMappingW(file, nullptr, PAGE_READONLY, 0u, 0u, nullptr);
        if (!mapping) {
            if (err) *err = "CreateFileMappingW failed: " + path.string();
            close();
            return false;
        }
        void* view = MapViewOfFile(mapping, FILE_MAP_READ, 0u, 0u, 0u);
        if (!view) {
            if (err) *err = "MapViewOfFile failed: " + path.string();
            close();
            return false;
        }
        ptr = static_cast<const uint8_t*>(view);
        return true;
#else
        fd = ::open(path.c_str(), O_RDONLY);
        if (fd < 0) {
            if (err) *err = "Failed to open file: " + path.string();
            return false;
        }
        struct stat st {};
        if (::fstat(fd, &st) != 0 || st.st_size <= 0) {
            if (err) *err = "Invalid file size: " + path.string();
            close();
            return false;
        }
        size = static_cast<size_t>(st.st_size);
        void* view = ::mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);
        if (view == MAP_FAILED) {
            if (err) *err = "mmap failed: " + path.string();
            close();
            return false;
        }
        (void)::madvise(view, size, MADV_WILLNEED);
        ptr = static_cast<const uint8_t*>(view);
        return true;
#endif
    }
};

struct LayerRuntime {
    StrixMistral5LayerHeader hdr{};
    std::array<float, kMistral5LatentDim> up_inv_s{};
    bool has_inv_s = false;
    size_t up_q3_bytes = 0u;
    size_t up_sc_bytes = 0u;
    size_t dn_q2_bytes = 0u;
    size_t dn_sc_bytes = 0u;
    size_t up_total_bytes = 0u;
    const uint8_t* data_base = nullptr;
    MappedFile mapped;

    const uint8_t* expert_ptr(uint32_t eid) const noexcept {
        return data_base + static_cast<size_t>(eid) * hdr.expert_stride_bytes;
    }
};

struct ExpertEvalJob {
    int token_idx = 0;
    uint32_t expert_id = 0u;
    float weight = 0.0f;
};

struct DecodeWorkerPool {
    static constexpr int kMaxThreads = 20;
    std::mutex mu;
    std::condition_variable cv_work;
    std::condition_variable cv_done;
    bool stopping = false;
    uint64_t generation = 0ull;
    int active_done = 0;
    int num_workers = 0;
    std::vector<std::thread> workers;

    const LayerRuntime* layer = nullptr;
    const float* x_up_rot_all = nullptr; // [n_tokens * 768]
    const ExpertEvalJob* jobs = nullptr;
    int n_jobs = 0;
    float* partials = nullptr; // [n_jobs * 768]
    std::atomic<int> next_job{0};

    void ensure_started() {
        if (!workers.empty()) return;
        const int hw = static_cast<int>(std::thread::hardware_concurrency());
        const int total = std::max(1, std::min(kMaxThreads, hw > 0 ? hw : kMaxThreads));
        num_workers = total - 1; // caller thread participates too
        workers.reserve(static_cast<size_t>(num_workers));
        for (int w = 0; w < num_workers; ++w) {
            workers.emplace_back([this]() { worker_loop(); });
        }
    }

    ~DecodeWorkerPool() { shutdown(); }

    void shutdown() {
        std::lock_guard<std::mutex> run_lk(run_mu);
        std::vector<std::thread> to_join;
        {
            std::lock_guard<std::mutex> lk(mu);
            if (workers.empty()) return;
            stopping = true;
            ++generation;
            cv_work.notify_all();
            to_join.swap(workers);
            num_workers = 0;
        }
        for (auto& t : to_join) {
            if (t.joinable()) t.join();
        }
        std::lock_guard<std::mutex> lk(mu);
        stopping = false;
    }

    static void run_job(const LayerRuntime& lr,
                        const float* x_up_rot_tok,
                        uint32_t eid,
                        float* out768,
                        float* act4096) noexcept {
        const uint32_t D = lr.hdr.latent_dim;
        const uint32_t H = lr.hdr.expert_inter_dim;
        const uint32_t up_nb = D / 64u;
        const uint32_t dn_nb = H / 64u;
        const float clamp_val = lr.hdr.relu_clamp;
        const float inv_clamp = 1.0f / clamp_val;

        const uint8_t* ep = lr.expert_ptr(eid);
        const uint8_t* up_q3 = ep;
        const auto* up_sc = reinterpret_cast<const uint16_t*>(ep + lr.up_q3_bytes);
        const uint8_t* dn_q2 = ep + lr.up_total_bytes;
        const auto* dn_sc = reinterpret_cast<const uint16_t*>(ep + lr.up_total_bytes + lr.dn_q2_bytes);

        const size_t up_q3_row_bytes = static_cast<size_t>(up_nb) * 24u;
        uint32_t r = 0u;
        for (; r + 4u <= H; r += 4u) {
            float u4[4];
            strix::decode_htq3_soa_4rows_f32(
                up_q3 + static_cast<size_t>(r) * up_q3_row_bytes,
                up_q3_row_bytes,
                up_sc + static_cast<size_t>(r) * up_nb,
                up_nb,
                x_up_rot_tok,
                D,
                u4);
            for (int j = 0; j < 4; ++j) {
                const float u = u4[j];
                if (u <= 0.0f) {
                    act4096[r + j] = 0.0f;
                } else {
                    const float c = clamp_val * std::tanh(u * inv_clamp);
                    act4096[r + j] = c * c;
                }
            }
        }
        for (; r < H; ++r) {
            const float u = strix::decode_htq3_soa_dot_f32(
                up_q3 + static_cast<size_t>(r) * up_q3_row_bytes,
                up_sc + static_cast<size_t>(r) * up_nb,
                x_up_rot_tok,
                D);
            if (u <= 0.0f) {
                act4096[r] = 0.0f;
            } else {
                const float c = clamp_val * std::tanh(u * inv_clamp);
                act4096[r] = c * c;
            }
        }
        strix::wht64_vector(act4096, act4096, H);

        const size_t dn_q2_row_bytes = static_cast<size_t>(dn_nb) * 16u;
        uint32_t dr = 0u;
        for (; dr + 4u <= D; dr += 4u) {
            strix::decode_htq2_soa_4rows_f32(
                dn_q2 + static_cast<size_t>(dr) * dn_q2_row_bytes,
                dn_q2_row_bytes,
                dn_sc + static_cast<size_t>(dr) * dn_nb,
                dn_nb,
                act4096,
                H,
                out768 + dr);
        }
        for (; dr < D; ++dr) {
            out768[dr] = strix::decode_htq2_soa_dot_f32(
                dn_q2 + static_cast<size_t>(dr) * dn_q2_row_bytes,
                dn_sc + static_cast<size_t>(dr) * dn_nb,
                act4096,
                H);
        }
    }

    void drain_jobs() {
        float act4096[kMistral5ExpertInterDim];
        while (true) {
            const int idx = next_job.fetch_add(1, std::memory_order_relaxed);
            if (idx >= n_jobs) break;
            const ExpertEvalJob job = jobs[idx];
            run_job(*layer,
                    x_up_rot_all + static_cast<size_t>(job.token_idx) * kMistral5LatentDim,
                    job.expert_id,
                    partials + static_cast<size_t>(idx) * kMistral5LatentDim,
                    act4096);
        }
    }

    void worker_loop() {
        uint64_t seen_gen = 0ull;
        while (true) {
            {
                std::unique_lock<std::mutex> lk(mu);
                cv_work.wait(lk, [&]() { return stopping || generation != seen_gen; });
                if (stopping) return;
                seen_gen = generation;
            }
            drain_jobs();
            {
                std::lock_guard<std::mutex> lk(mu);
                if (++active_done == num_workers) {
                    cv_done.notify_one();
                }
            }
        }
    }

    std::mutex run_mu;

    void parallel_run(const LayerRuntime& lr,
                      const float* x_up_rot,
                      const ExpertEvalJob* job_list,
                      int count,
                      float* out_partials) {
        if (count <= 1) {
            float act4096[kMistral5ExpertInterDim];
            for (int i = 0; i < count; ++i) {
                run_job(lr,
                        x_up_rot + static_cast<size_t>(job_list[i].token_idx) * kMistral5LatentDim,
                        job_list[i].expert_id,
                        out_partials + static_cast<size_t>(i) * kMistral5LatentDim,
                        act4096);
            }
            return;
        }
        std::lock_guard<std::mutex> run_lk(run_mu);
        std::unique_lock<std::mutex> lk(mu);
        ensure_started();
        layer = &lr;
        x_up_rot_all = x_up_rot;
        jobs = job_list;
        n_jobs = count;
        partials = out_partials;
        next_job.store(0, std::memory_order_relaxed);
        active_done = 0;
        ++generation;
        cv_work.notify_all();
        lk.unlock();

        drain_jobs();

        lk.lock();
        cv_done.wait(lk, [&]() { return active_done == num_workers; });
    }
};

struct GlobalState {
    std::mutex mu;
    std::unordered_map<int, std::shared_ptr<const LayerRuntime>> layers;
    DecodeWorkerPool pool;
};

GlobalState& state() {
    static GlobalState* g = new GlobalState();
    return *g;
}

void prepare_token_input(const LayerRuntime& lr, const float* latent_in_tok, float* x_up_rot_tok) noexcept {
    if (lr.has_inv_s) {
        for (uint32_t c = 0u; c < kMistral5LatentDim; ++c) {
            x_up_rot_tok[c] = latent_in_tok[c] * lr.up_inv_s[c];
        }
    } else {
        std::memcpy(x_up_rot_tok, latent_in_tok, kMistral5LatentDim * sizeof(float));
    }
    strix::wht64_vector(x_up_rot_tok, x_up_rot_tok, kMistral5LatentDim);
}

void route_token(const LayerRuntime& lr,
                 const float* logits_tok,
                 const float* exp_bias,
                 ExpertEvalJob* out_jobs,
                 int tok_idx) noexcept {
    struct Cand {
        uint32_t eid;
        float prob;
        float score;
    };
    Cand cands[kMistral5NumExperts];
    const uint32_t n_exp = lr.hdr.n_experts;
    for (uint32_t e = 0u; e < n_exp; ++e) {
        const float prob = 1.0f / (1.0f + std::exp(-logits_tok[e]));
        const float sc = prob + (exp_bias ? exp_bias[e] : 0.0f);
        cands[e] = Cand{e, prob, sc};
    }
    const uint32_t topk = lr.hdr.top_k;
    std::partial_sort(cands, cands + topk, cands + n_exp, [](const Cand& a, const Cand& b) {
        if (a.score != b.score) return a.score > b.score;
        return a.eid < b.eid;
    });
    float w_sum = 0.0f;
    for (uint32_t k = 0u; k < topk; ++k) {
        w_sum += cands[k].prob;
    }
    if (w_sum < 6.103515625e-5f) w_sum = 6.103515625e-5f;
    const float mult = lr.hdr.routed_scale / w_sum;
    for (uint32_t k = 0u; k < topk; ++k) {
        out_jobs[k] = ExpertEvalJob{tok_idx, cands[k].eid, cands[k].prob * mult};
    }
}

void forward_single_token(const LayerRuntime& lr,
                          const float* latent_in_tok,
                          const float* logits_tok,
                          const float* exp_bias,
                          float* latent_out_tok) noexcept {
    float x_up_rot[kMistral5LatentDim];
    prepare_token_input(lr, latent_in_tok, x_up_rot);

    ExpertEvalJob jobs[kMistral5TopK];
    route_token(lr, logits_tok, exp_bias, jobs, 0);

    std::memset(latent_out_tok, 0, kMistral5LatentDim * sizeof(float));
    float act4096[kMistral5ExpertInterDim];
    float exp_out[kMistral5LatentDim];
    for (uint32_t k = 0u; k < lr.hdr.top_k; ++k) {
        DecodeWorkerPool::run_job(lr, x_up_rot, jobs[k].expert_id, exp_out, act4096);
        const float wt = jobs[k].weight;
        for (uint32_t r = 0u; r < kMistral5LatentDim; ++r) {
            latent_out_tok[r] += wt * exp_out[r];
        }
    }
}

} // namespace

int validate_layer_buffer(const uint8_t* buf,
                          size_t buf_size,
                          StrixMistral5LayerHeader* out_hdr,
                          char* err_buf,
                          size_t err_cap) {
    if (!buf || buf_size < kMistral5HeaderBytes) {
        write_err(err_buf, err_cap, "File shorter than 4096-byte header");
        return -4;
    }
    StrixMistral5LayerHeader hdr{};
    std::memcpy(&hdr, buf, sizeof(hdr));
    if (std::memcmp(hdr.magic, "STRIXM5\0", 8) != 0 || hdr.version != 1u) {
        write_err(err_buf, err_cap, "Bad STRIXM5 magic/version");
        return -5;
    }
    if (hdr.layer_id > static_cast<uint32_t>(std::numeric_limits<int>::max()) ||
        hdr.latent_dim != kMistral5LatentDim ||
        hdr.expert_inter_dim != kMistral5ExpertInterDim ||
        hdr.n_experts != kMistral5NumExperts ||
        hdr.top_k != kMistral5TopK ||
        hdr.up_bits != 3u ||
        hdr.down_bits != 2u ||
        hdr.expert_stride_bytes != kMistral5ExpertStrideBytes ||
        !std::isfinite(hdr.routed_scale) ||
        !std::isfinite(hdr.relu_clamp) ||
        hdr.relu_clamp <= 0.0f) {
        write_err(err_buf, err_cap, "Unexpected geometry or invalid parameters in STRIXM5 header");
        return -6;
    }
    constexpr uint64_t kMinDataOffset = sizeof(StrixMistral5LayerHeader) + kMistral5LatentDim * sizeof(float);
    if (hdr.data_offset < kMinDataOffset ||
        (hdr.data_offset & 15u) != 0u ||
        hdr.data_offset > static_cast<uint64_t>(buf_size) ||
        hdr.expert_stride_bytes == 0u ||
        static_cast<uint64_t>(hdr.n_experts) >
            (static_cast<uint64_t>(buf_size) - hdr.data_offset) / hdr.expert_stride_bytes) {
        write_err(err_buf, err_cap, "Truncated, misaligned, or overflowing STRIXM5 file");
        return -7;
    }
    if ((hdr.flags & kMistral5FlagHasUpInvS) != 0u) {
        float inv_s[kMistral5LatentDim];
        std::memcpy(inv_s, buf + sizeof(StrixMistral5LayerHeader), sizeof(inv_s));
        for (float v : inv_s) {
            if (!std::isfinite(v)) {
                write_err(err_buf, err_cap, "Non-finite up_inv_s in STRIXM5 header");
                return -6;
            }
        }
    }
    if (out_hdr) *out_hdr = hdr;
    return 0;
}

} // namespace strix::nemochonk

using namespace strix::nemochonk;

extern "C" {

int strix_m5_open_dir(const char* dir_path, char* err_buf, size_t err_cap) {
    if (!dir_path || !*dir_path) {
        write_err(err_buf, err_cap, "dir_path is empty");
        return -1;
    }
    std::error_code ec;
#ifdef _WIN32
    const fs::path root(reinterpret_cast<const char8_t*>(dir_path));
#else
    const fs::path root(dir_path);
#endif
    if (!fs::exists(root, ec) || !fs::is_directory(root, ec)) {
        write_err(err_buf, err_cap, "STRIXM5 directory does not exist");
        return -2;
    }

    std::unordered_map<int, std::shared_ptr<const LayerRuntime>> loaded;
    for (const auto& entry : fs::directory_iterator(root, ec)) {
        if (!entry.is_regular_file(ec)) continue;
        const std::string fname = entry.path().filename().string();
        if (fname.rfind("layer_", 0) != 0 || entry.path().extension() != ".strixm5") continue;

        auto lr = std::make_shared<LayerRuntime>();
        std::string err;
        if (!lr->mapped.open(entry.path(), &err)) {
            write_err(err_buf, err_cap, err);
            return -3;
        }
        char v_err[192] = {};
        const int v_rc = strix::nemochonk::validate_layer_buffer(
            lr->mapped.ptr, lr->mapped.size, &lr->hdr, v_err, sizeof(v_err));
        if (v_rc != 0) {
            write_err(err_buf, err_cap, std::string(v_err) + ": " + fname);
            return v_rc;
        }
        lr->has_inv_s = (lr->hdr.flags & kMistral5FlagHasUpInvS) != 0u;
        if (lr->has_inv_s) {
            std::memcpy(lr->up_inv_s.data(), lr->mapped.ptr + sizeof(StrixMistral5LayerHeader),
                        kMistral5LatentDim * sizeof(float));
        } else {
            lr->up_inv_s.fill(1.0f);
        }
        lr->up_q3_bytes = strix::htq3_soa_q3_bytes(lr->hdr.expert_inter_dim, lr->hdr.latent_dim);
        lr->up_sc_bytes = strix::htq3_soa_scale_bytes(lr->hdr.expert_inter_dim, lr->hdr.latent_dim);
        lr->dn_q2_bytes = strix::htq2_soa_q2_bytes(lr->hdr.latent_dim, lr->hdr.expert_inter_dim);
        lr->dn_sc_bytes = strix::htq2_soa_scale_bytes(lr->hdr.latent_dim, lr->hdr.expert_inter_dim);
        lr->up_total_bytes = lr->up_q3_bytes + lr->up_sc_bytes;
        lr->data_base = lr->mapped.ptr + lr->hdr.data_offset;
        const int lid = static_cast<int>(lr->hdr.layer_id);
        loaded[lid] = std::move(lr);
    }

    if (loaded.empty()) {
        write_err(err_buf, err_cap, "No layer_*.strixm5 files found in directory");
        return -8;
    }

    auto& g = state();
    std::lock_guard<std::mutex> lk(g.mu);
    g.layers = std::move(loaded);
    return static_cast<int>(g.layers.size());
}

int strix_m5_has_layer(int layer_id) {
    auto& g = state();
    std::lock_guard<std::mutex> lk(g.mu);
    return g.layers.find(layer_id) != g.layers.end() ? 1 : 0;
}

void strix_m5_close_all() {
    auto& g = state();
    g.pool.shutdown();
    std::lock_guard<std::mutex> lk(g.mu);
    g.layers.clear();
}

void strix_m5_forward_moe_task(
    int layer_id,
    const float* latent_in,
    const float* router_logits,
    const float* exp_probs_bias,
    int n_tokens,
    float* latent_out,
    int ith,
    int nth) {
    if (n_tokens <= 0 || !latent_in || !router_logits || !latent_out) return;
    if (nth <= 0 || ith < 0 || ith >= nth) return;

    std::shared_ptr<const LayerRuntime> lr_hold;
    {
        auto& g = state();
        std::lock_guard<std::mutex> lk(g.mu);
        auto it = g.layers.find(layer_id);
        if (it == g.layers.end()) return;
        lr_hold = it->second;
    }
    const LayerRuntime* lr = lr_hold.get();

    if (nth > 1 && n_tokens > 2) {
        // Prefill: lock-free token-parallel across ggml worker threads.
        for (int t = ith; t < n_tokens; t += nth) {
            forward_single_token(
                *lr,
                latent_in + static_cast<size_t>(t) * kMistral5LatentDim,
                router_logits + static_cast<size_t>(t) * kMistral5NumExperts,
                exp_probs_bias,
                latent_out + static_cast<size_t>(t) * kMistral5LatentDim);
        }
        return;
    }

    if (ith != 0) return;

    if (n_tokens <= 2) {
        // Decode (1 tok -> 10 experts) or MTP verify (2 toks -> 20 experts):
        // fan out expert jobs across persistent 10-thread worker pool, deterministic reduction.
        float x_up_rot[2 * kMistral5LatentDim];
        ExpertEvalJob jobs[2 * kMistral5TopK];
        float partials[2 * kMistral5TopK * kMistral5LatentDim];
        for (int t = 0; t < n_tokens; ++t) {
            prepare_token_input(*lr,
                                latent_in + static_cast<size_t>(t) * kMistral5LatentDim,
                                x_up_rot + static_cast<size_t>(t) * kMistral5LatentDim);
            route_token(*lr,
                        router_logits + static_cast<size_t>(t) * kMistral5NumExperts,
                        exp_probs_bias,
                        jobs + static_cast<size_t>(t) * kMistral5TopK,
                        t);
        }
        const int total_jobs = n_tokens * static_cast<int>(kMistral5TopK);
        state().pool.parallel_run(*lr, x_up_rot, jobs, total_jobs, partials);

        std::memset(latent_out, 0, static_cast<size_t>(n_tokens) * kMistral5LatentDim * sizeof(float));
        for (int j = 0; j < total_jobs; ++j) {
            const float wt = jobs[j].weight;
            const float* src = partials + static_cast<size_t>(j) * kMistral5LatentDim;
            float* dst = latent_out + static_cast<size_t>(jobs[j].token_idx) * kMistral5LatentDim;
            for (uint32_t r = 0u; r < kMistral5LatentDim; ++r) {
                dst[r] += wt * src[r];
            }
        }
        return;
    }

    for (int t = 0; t < n_tokens; ++t) {
        forward_single_token(
            *lr,
            latent_in + static_cast<size_t>(t) * kMistral5LatentDim,
            router_logits + static_cast<size_t>(t) * kMistral5NumExperts,
            exp_probs_bias,
            latent_out + static_cast<size_t>(t) * kMistral5LatentDim);
    }
}

} // extern "C"
