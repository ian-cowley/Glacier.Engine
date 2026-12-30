#include "strix/ds41_gpu_moe.h"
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
#include <dlfcn.h>
#endif

#include <algorithm>
#include <chrono>
#include <cstring>
#include <mutex>
#include <vector>

namespace strix::ds41 {

namespace {

struct CudaQkvDescAbi {
    const void* wq_a_w; size_t wq_a_w_bytes; int wq_a_dtype; const void* wq_a_s; size_t wq_a_s_bytes; uint32_t wq_a_sc_cols;
    const void* q_norm; size_t q_norm_bytes; int q_norm_dtype;
    const void* wq_b_w; size_t wq_b_w_bytes; int wq_b_dtype; const void* wq_b_s; size_t wq_b_s_bytes; uint32_t wq_b_sc_cols;
    const void* wkv_w;  size_t wkv_w_bytes;  int wkv_dtype;  const void* wkv_s;  size_t wkv_s_bytes;  uint32_t wkv_sc_cols;
    uint32_t dim;
    uint32_t q_lora_rank;
    uint32_t q_out_dim;
    uint32_t kv_dim;
};

struct CudaOProjDescAbi {
    const void* wo_a_w; size_t wo_a_w_bytes; int wo_a_dtype; const void* wo_a_s; size_t wo_a_s_bytes; uint32_t wo_a_sc_cols;
    const void* wo_b_w; size_t wo_b_w_bytes; int wo_b_dtype; const void* wo_b_s; size_t wo_b_s_bytes; uint32_t wo_b_sc_cols;
    uint32_t o_groups;
    uint32_t group_in_dim;
    uint32_t o_lora_rank;
    uint32_t dim;
};

struct CudaSharedDescAbi {
    const void* w1_w; size_t w1_w_bytes; int w1_dtype; const void* w1_s; size_t w1_s_bytes; uint32_t w1_sc_cols;
    const void* w3_w; size_t w3_w_bytes; int w3_dtype; const void* w3_s; size_t w3_s_bytes; uint32_t w3_sc_cols;
    const void* w2_w; size_t w2_w_bytes; int w2_dtype; const void* w2_s; size_t w2_s_bytes; uint32_t w2_sc_cols;
    uint32_t inter_dim;
};

using CudaCreateFn = void* (*)(int, uint32_t);
using CudaCreateExFn = void* (*)(int, uint32_t, uint32_t);
using CudaDestroyFn = void (*)(void*);
using CudaPoolSlotsFn = uint32_t (*)(void*);
using CudaPrewarmExpertFn = int (*)(void*, uint32_t, const void*);
using CudaGetStatsFn = void (*)(void*, uint64_t*, uint64_t*, size_t*, size_t*);
using CudaRunMoeFn = int (*)(void*,
                             uint32_t,
                             uint32_t,
                             uint32_t,
                             uint32_t,
                             uint32_t,
                             float,
                             const void*,
                             uint32_t,
                             const void* const*,
                             const uint32_t*,
                             const float*,
                             float*);
using CudaBeginMoeSplitFn = int (*)(void*,
                                    uint32_t,
                                    uint32_t,
                                    uint32_t,
                                    uint32_t,
                                    float,
                                    const void*,
                                    uint32_t,
                                    const void* const*,
                                    const uint32_t*,
                                    const float*,
                                    uint32_t*,
                                    uint32_t*);
using CudaBeginMoeSplitSharedFn = int (*)(void*,
                                          uint32_t,
                                          uint32_t,
                                          uint32_t,
                                          uint32_t,
                                          float,
                                          const void*,
                                          uint32_t,
                                          const void* const*,
                                          const uint32_t*,
                                          const float*,
                                          const CudaSharedDescAbi*,
                                          uint32_t*,
                                          uint32_t*,
                                          int*);
using CudaFinishMoeFn = int (*)(void*, uint32_t, uint32_t, int, float*);
using CudaDenseMatvecFn = int (*)(void*,
                                  const void*,
                                  size_t,
                                  int,
                                  const void*,
                                  size_t,
                                  uint32_t,
                                  const float*,
                                  uint32_t,
                                  uint32_t,
                                  float*,
                                  uint32_t,
                                  uint32_t,
                                  uint32_t,
                                  uint32_t,
                                  uint32_t,
                                  uint32_t);
using CudaQkvProjFn = int (*)(void*, const CudaQkvDescAbi*, const float*, uint32_t, float*, float*, float*);
using CudaOProjFn = int (*)(void*, const CudaOProjDescAbi*, const float*, uint32_t, float*);
using CudaQ8MatvecFn = int (*)(void*,
                                const int8_t*,
                                size_t,
                                const float*,
                                size_t,
                                const float*,
                                uint32_t,
                                uint32_t,
                                float*,
                                uint32_t,
                                uint32_t,
                                uint32_t,
                                uint32_t,
                                uint32_t);
using CudaQ8ArgmaxFn = int (*)(void*,
                                const int8_t*,
                                size_t,
                                const float*,
                                size_t,
                                const float*,
                                uint32_t,
                                uint32_t,
                                uint32_t,
                                uint32_t,
                                uint32_t*,
                                float*);
using CudaDSparkGreedyInitFn = int (*)(void*,
                                        const void*,
                                        size_t,
                                        int,
                                        const void*,
                                        size_t,
                                        uint32_t,
                                        const float*,
                                        uint32_t,
                                        uint32_t,
                                        uint32_t,
                                        uint32_t);
using CudaDSparkGreedyStepFn = int (*)(void*,
                                        const int8_t*,
                                        size_t,
                                        const float*,
                                        size_t,
                                        const float*,
                                        uint32_t,
                                        uint32_t,
                                        uint32_t,
                                        float,
                                        uint32_t*,
                                        float*);

bool parse_linear_tv(const Ds41TensorView* w, const Ds41TensorView* s,
                     int& out_dtype, const void*& out_s, size_t& out_sb, uint32_t& out_sc_cols) {
    if (!w || !w->ptr || w->shape.size() < 2u) return false;
    out_s = nullptr;
    out_sb = 0u;
    out_sc_cols = 0u;
    if (w->dtype == "F8_E4M3") {
        if (!s || !s->ptr || s->shape.size() < 2u) return false;
        out_dtype = 0;
        out_s = s->ptr;
        out_sb = s->nbytes;
        out_sc_cols = static_cast<uint32_t>(s->shape[1]);
        return true;
    }
    if (w->dtype == "BF16") {
        out_dtype = 1;
        return true;
    }
    if (w->dtype == "Q4_64") {
        if (!s || !s->ptr || s->shape.size() < 2u) return false;
        out_dtype = 2;
        out_s = s->ptr;
        out_sb = s->nbytes;
        out_sc_cols = static_cast<uint32_t>(s->shape[1]);
        return true;
    }
    return false;
}

class Ds41CudaMoeBackend final : public Ds41MoeBackend {
public:
    class DenseAdapter final : public Ds41DenseBackend {
    public:
        explicit DenseAdapter(Ds41CudaMoeBackend* owner) : owner_(owner) {}
        const char* name() const noexcept override { return "cuda_dense"; }
        bool matvec_batch(const Ds41TensorView* weight,
                          const Ds41TensorView* scale,
                          const float* x,
                          uint32_t x_stride,
                          uint32_t x_col_offset,
                          float* y,
                          uint32_t y_stride,
                          uint32_t y_col_offset,
                          uint32_t rows,
                          uint32_t cols,
                          uint32_t w_row_offset,
                          uint32_t B) override {
            return owner_->run_dense(weight, scale, x, x_stride, x_col_offset,
                                     y, y_stride, y_col_offset, rows, cols, w_row_offset, B);
        }

        bool qkv_proj(const Ds41TensorView* wq_a_w, const Ds41TensorView* wq_a_s,
                      const Ds41TensorView* q_norm,
                      const Ds41TensorView* wq_b_w, const Ds41TensorView* wq_b_s,
                      const Ds41TensorView* wkv_w, const Ds41TensorView* wkv_s,
                      const float* h_norm,
                      uint32_t B,
                      uint32_t dim,
                      uint32_t q_lora_rank,
                      uint32_t q_out_dim,
                      uint32_t kv_dim,
                      float* out_q_all,
                      float* out_kv_raw,
                      float* out_q_comp_norm) override {
            return owner_->run_qkv_proj(wq_a_w, wq_a_s, q_norm, wq_b_w, wq_b_s, wkv_w, wkv_s,
                                        h_norm, B, dim, q_lora_rank, q_out_dim, kv_dim,
                                        out_q_all, out_kv_raw, out_q_comp_norm);
        }

        bool o_proj(const Ds41TensorView* wo_a_w, const Ds41TensorView* wo_a_s,
                    const Ds41TensorView* wo_b_w, const Ds41TensorView* wo_b_s,
                    const float* attn_ctx,
                    uint32_t B,
                    uint32_t o_groups,
                    uint32_t group_in_dim,
                    uint32_t o_lora_rank,
                    uint32_t dim,
                    float* out_attn) override {
            return owner_->run_o_proj(wo_a_w, wo_a_s, wo_b_w, wo_b_s, attn_ctx, B,
                                      o_groups, group_in_dim, o_lora_rank, dim, out_attn);
        }

        bool q8_matvec_batch(const int8_t* w_q8,
                             size_t w_q8_bytes,
                             const float* w_sc,
                             size_t w_sc_bytes,
                             const float* x,
                             uint32_t x_stride,
                             uint32_t x_col_offset,
                             float* y,
                             uint32_t y_stride,
                             uint32_t y_col_offset,
                             uint32_t rows,
                             uint32_t cols,
                             uint32_t B) override {
            return owner_->run_q8_matvec(w_q8, w_q8_bytes, w_sc, w_sc_bytes,
                                          x, x_stride, x_col_offset,
                                          y, y_stride, y_col_offset, rows, cols, B);
        }

        bool q8_argmax_batch(const int8_t* w_q8,
                             size_t w_q8_bytes,
                             const float* w_sc,
                             size_t w_sc_bytes,
                             const float* x,
                             uint32_t x_stride,
                             uint32_t rows,
                             uint32_t cols,
                             uint32_t B,
                             uint32_t* out_ids,
                             float* out_vals = nullptr) override {
            return owner_->run_q8_argmax(w_q8, w_q8_bytes, w_sc, w_sc_bytes,
                                         x, x_stride, rows, cols, B, out_ids, out_vals);
        }

        bool dspark_greedy_init(const Ds41TensorView* weight,
                                const Ds41TensorView* scale,
                                const float* x,
                                uint32_t x_stride,
                                uint32_t rows,
                                uint32_t cols,
                                uint32_t B) override {
            return owner_->run_dspark_greedy_init(weight, scale, x, x_stride, rows, cols, B);
        }

        bool dspark_greedy_step(const int8_t* w_q8,
                                size_t w_q8_bytes,
                                const float* w_sc,
                                size_t w_sc_bytes,
                                const float* markov_emb,
                                uint32_t rank,
                                uint32_t vocab_size,
                                uint32_t row_idx,
                                float cutoff_delta,
                                uint32_t& out_tok,
                                float& out_prob) override {
            return owner_->run_dspark_greedy_step(w_q8, w_q8_bytes, w_sc, w_sc_bytes,
                                                  markov_emb, rank, vocab_size, row_idx, cutoff_delta,
                                                  out_tok, out_prob);
        }

    private:
        Ds41CudaMoeBackend* owner_;
    };

    Ds41CudaMoeBackend() : dense_adapter_(this) {}
    ~Ds41CudaMoeBackend() override { shutdown(); }

    bool init(const std::string& lib_path, int device_ord, uint32_t max_vram_mb, uint32_t dense_budget_mb, std::string* err) {
#ifdef _WIN32
        const char* default_name = "strix_ds41_cuda.dll";
        handle_ = ::LoadLibraryA(lib_path.empty() ? default_name : lib_path.c_str());
        if (!handle_) {
            if (err) *err = std::string("LoadLibraryA failed for ") + (lib_path.empty() ? default_name : lib_path.c_str());
            return false;
        }
        auto sym = [&](const char* name) -> FARPROC {
            return ::GetProcAddress(static_cast<HMODULE>(handle_), name);
        };
        create_fn_ = reinterpret_cast<CudaCreateFn>(sym("strix_ds41_cuda_create"));
        create_ex_fn_ = reinterpret_cast<CudaCreateExFn>(sym("strix_ds41_cuda_create_ex"));
        destroy_fn_ = reinterpret_cast<CudaDestroyFn>(sym("strix_ds41_cuda_destroy"));
        pool_slots_fn_ = reinterpret_cast<CudaPoolSlotsFn>(sym("strix_ds41_cuda_pool_slots"));
        q1_pool_slots_fn_ = reinterpret_cast<CudaPoolSlotsFn>(sym("strix_ds41_cuda_q1_pool_slots"));
        prewarm_fn_ = reinterpret_cast<CudaPrewarmExpertFn>(sym("strix_ds41_cuda_prewarm_expert"));
        get_stats_fn_ = reinterpret_cast<CudaGetStatsFn>(sym("strix_ds41_cuda_get_stats"));
        run_fn_ = reinterpret_cast<CudaRunMoeFn>(sym("strix_ds41_cuda_run_moe"));
        begin_split_fn_ = reinterpret_cast<CudaBeginMoeSplitFn>(sym("strix_ds41_cuda_begin_moe_split"));
        begin_split_shared_fn_ = reinterpret_cast<CudaBeginMoeSplitSharedFn>(sym("strix_ds41_cuda_begin_moe_split_shared"));
        finish_fn_ = reinterpret_cast<CudaFinishMoeFn>(sym("strix_ds41_cuda_finish_moe"));
        dense_fn_ = reinterpret_cast<CudaDenseMatvecFn>(sym("strix_ds41_cuda_dense_matvec"));
        qkv_proj_fn_ = reinterpret_cast<CudaQkvProjFn>(sym("strix_ds41_cuda_qkv_proj"));
        o_proj_fn_ = reinterpret_cast<CudaOProjFn>(sym("strix_ds41_cuda_o_proj"));
        q8_fn_ = reinterpret_cast<CudaQ8MatvecFn>(sym("strix_ds41_cuda_q8_matvec"));
        q8_argmax_fn_ = reinterpret_cast<CudaQ8ArgmaxFn>(sym("strix_ds41_cuda_q8_argmax_batch"));
        dspark_init_fn_ = reinterpret_cast<CudaDSparkGreedyInitFn>(sym("strix_ds41_cuda_dspark_greedy_init"));
        dspark_step_fn_ = reinterpret_cast<CudaDSparkGreedyStepFn>(sym("strix_ds41_cuda_dspark_greedy_step"));
#else
        const char* default_name = "libstrix_ds41_cuda.so";
        handle_ = ::dlopen(lib_path.empty() ? default_name : lib_path.c_str(), RTLD_NOW | RTLD_LOCAL);
        if (!handle_) {
            if (err) *err = std::string("dlopen failed: ") + (::dlerror() ? ::dlerror() : "unknown");
            return false;
        }
        create_fn_ = reinterpret_cast<CudaCreateFn>(::dlsym(handle_, "strix_ds41_cuda_create"));
        create_ex_fn_ = reinterpret_cast<CudaCreateExFn>(::dlsym(handle_, "strix_ds41_cuda_create_ex"));
        destroy_fn_ = reinterpret_cast<CudaDestroyFn>(::dlsym(handle_, "strix_ds41_cuda_destroy"));
        pool_slots_fn_ = reinterpret_cast<CudaPoolSlotsFn>(::dlsym(handle_, "strix_ds41_cuda_pool_slots"));
        q1_pool_slots_fn_ = reinterpret_cast<CudaPoolSlotsFn>(::dlsym(handle_, "strix_ds41_cuda_q1_pool_slots"));
        prewarm_fn_ = reinterpret_cast<CudaPrewarmExpertFn>(::dlsym(handle_, "strix_ds41_cuda_prewarm_expert"));
        get_stats_fn_ = reinterpret_cast<CudaGetStatsFn>(::dlsym(handle_, "strix_ds41_cuda_get_stats"));
        run_fn_ = reinterpret_cast<CudaRunMoeFn>(::dlsym(handle_, "strix_ds41_cuda_run_moe"));
        begin_split_fn_ = reinterpret_cast<CudaBeginMoeSplitFn>(::dlsym(handle_, "strix_ds41_cuda_begin_moe_split"));
        begin_split_shared_fn_ = reinterpret_cast<CudaBeginMoeSplitSharedFn>(::dlsym(handle_, "strix_ds41_cuda_begin_moe_split_shared"));
        finish_fn_ = reinterpret_cast<CudaFinishMoeFn>(::dlsym(handle_, "strix_ds41_cuda_finish_moe"));
        dense_fn_ = reinterpret_cast<CudaDenseMatvecFn>(::dlsym(handle_, "strix_ds41_cuda_dense_matvec"));
        qkv_proj_fn_ = reinterpret_cast<CudaQkvProjFn>(::dlsym(handle_, "strix_ds41_cuda_qkv_proj"));
        o_proj_fn_ = reinterpret_cast<CudaOProjFn>(::dlsym(handle_, "strix_ds41_cuda_o_proj"));
        q8_fn_ = reinterpret_cast<CudaQ8MatvecFn>(::dlsym(handle_, "strix_ds41_cuda_q8_matvec"));
        q8_argmax_fn_ = reinterpret_cast<CudaQ8ArgmaxFn>(::dlsym(handle_, "strix_ds41_cuda_q8_argmax_batch"));
        dspark_init_fn_ = reinterpret_cast<CudaDSparkGreedyInitFn>(::dlsym(handle_, "strix_ds41_cuda_dspark_greedy_init"));
        dspark_step_fn_ = reinterpret_cast<CudaDSparkGreedyStepFn>(::dlsym(handle_, "strix_ds41_cuda_dspark_greedy_step"));
#endif
        if ((!create_fn_ && !create_ex_fn_) || !destroy_fn_ || !run_fn_) {
            if (err) *err = "Missing strix_ds41_cuda_* C ABI exports";
            shutdown();
            return false;
        }
        ctx_ = create_ex_fn_ ? create_ex_fn_(device_ord, max_vram_mb, dense_budget_mb)
                             : create_fn_(device_ord, max_vram_mb);
        if (!ctx_) {
            if (err) *err = "strix_ds41_cuda_create returned null";
            shutdown();
            return false;
        }
        return true;
    }

    const char* name() const noexcept override { return "cuda"; }

    uint32_t pool_slots() const noexcept override {
        return (ctx_ && pool_slots_fn_) ? pool_slots_fn_(ctx_) : 0u;
    }

    uint32_t q1_pool_slots() const noexcept override {
        return (ctx_ && q1_pool_slots_fn_) ? q1_pool_slots_fn_(ctx_) : 0u;
    }

    bool prewarm_expert(uint32_t key, const void* host_ptr) override {
        if (!ctx_ || !prewarm_fn_ || !host_ptr) return false;
        std::lock_guard<std::mutex> lk(mu_);
        return prewarm_fn_(ctx_, key, host_ptr) == 0;
    }

    bool get_cache_stats(uint64_t& out_hits, uint64_t& out_total,
                         size_t& out_dense_used, size_t& out_dense_cap) const noexcept override {
        if (!ctx_ || !get_stats_fn_) return false;
        get_stats_fn_(ctx_, &out_hits, &out_total, &out_dense_used, &out_dense_cap);
        return true;
    }

    Ds41DenseBackend* dense_backend() noexcept {
        return dense_fn_ ? &dense_adapter_ : nullptr;
    }

    bool run_moe(const Ds41ExpertLayer& layer,
                 const float* x_in,
                 const uint32_t* exp_ids,
                 const float* exp_wts,
                 uint32_t B,
                 uint32_t topk,
                 float swiglu_limit,
                 float routed_scale,
                 float* y_out) override {
        if (!ctx_ || B == 0u) return false;
        std::lock_guard<std::mutex> lk(mu_);

        const uint32_t pairs = B * topk;
        std::vector<StrixExpertGroup> groups(pairs);
        const uint32_t ng = build_expert_groups(exp_ids, exp_wts, B, topk, routed_scale, groups.data(), 5u);

        std::vector<std::vector<uint8_t>> cold_bufs(ng);
        std::vector<const void*> host_ptrs(ng, nullptr);
        std::vector<uint32_t> host_keys(ng, 0u);
        for (uint32_t g = 0; g < ng; ++g) {
            const uint32_t eid = groups[g].expert_id;
            const bool is_q1 = layer.is_htq1_expert(eid);
            if (is_q1 && !begin_split_fn_) {
                host_ptrs[g] = nullptr;
                host_keys[g] = 0xFFFFFFFFu;
                continue;
            }
            groups[g]._pad0 = is_q1 ? 1u : 0u;
            const uint8_t* ep = layer.get_expert_ptr(eid, cold_bufs[g]);
            if (!ep) return false;
            host_ptrs[g] = ep;
            host_keys[g] = ((layer.cache_key_id() << 16) | (eid & 0xFFFFu)) | (is_q1 ? 0x80000000u : 0u);
        }

        if (begin_split_fn_ && finish_fn_) {
            std::vector<uint32_t> miss_indices(ng, 0u);
            uint32_t n_misses = 0u;
            const int brc = begin_split_fn_(ctx_,
                                            layer.dim(),
                                            layer.inter_dim(),
                                            B,
                                            topk,
                                            swiglu_limit,
                                            groups.data(),
                                            ng,
                                            host_ptrs.data(),
                                            host_keys.data(),
                                            x_in,
                                            miss_indices.data(),
                                            &n_misses);
            if (brc != 0) return false;

            if (n_misses > 0u) {
                std::vector<StrixExpertGroup> miss_groups;
                miss_groups.reserve(n_misses);
                for (uint32_t i = 0; i < n_misses; ++i) {
                    const StrixExpertGroup& src = groups[miss_indices[i]];
                    uint32_t pos = 0u;
                    while (pos < src.count) {
                        uint32_t dst_idx = static_cast<uint32_t>(miss_groups.size());
                        for (uint32_t j = 0u; j < miss_groups.size(); ++j) {
                            if (miss_groups[j].expert_id == src.expert_id && miss_groups[j].count < kMaxGroupTokens) {
                                dst_idx = j;
                                break;
                            }
                        }
                        if (dst_idx == miss_groups.size()) {
                            miss_groups.push_back({});
                            miss_groups.back().expert_id = src.expert_id;
                        }
                        StrixExpertGroup& dst = miss_groups[dst_idx];
                        while (pos < src.count && dst.count < kMaxGroupTokens) {
                            const uint32_t s = dst.count++;
                            dst.pair_idx[s] = src.pair_idx[pos];
                            dst.tok_idx[s] = src.tok_idx[pos];
                            dst.weight[s] = src.weight[pos];
                            ++pos;
                        }
                    }
                }
                const uint32_t dim = layer.dim();
                x_rot_scratch_.resize(static_cast<size_t>(B) * dim);
                for (uint32_t b = 0; b < B; ++b) {
                    wht64_vector(x_in + static_cast<size_t>(b) * dim,
                                 x_rot_scratch_.data() + static_cast<size_t>(b) * dim,
                                 dim);
                }
                ds41_htq2_soa_moe_groups_cpu(layer,
                                             x_rot_scratch_.data(),
                                             miss_groups.data(),
                                             static_cast<uint32_t>(miss_groups.size()),
                                             B,
                                             topk,
                                             swiglu_limit,
                                             y_out,
                                             /*zero_y_first=*/true);
            }

            const int frc = finish_fn_(ctx_, B, layer.dim(), (n_misses > 0u) ? 1 : 0, y_out);
            return frc == 0;
        }

        if (!run_fn_) return false;
        const int rc = run_fn_(ctx_,
                               layer.layer_id(),
                               layer.dim(),
                               layer.inter_dim(),
                               B,
                               topk,
                               swiglu_limit,
                               groups.data(),
                               ng,
                               host_ptrs.data(),
                               host_keys.data(),
                               x_in,
                               y_out);
        return rc == 0;
    }

    bool run_moe_with_shared(const Ds41ExpertLayer& layer,
                             const float* x_in,
                             const uint32_t* exp_ids,
                             const float* exp_wts,
                             uint32_t B,
                             uint32_t topk,
                             float swiglu_limit,
                             float routed_scale,
                             const Ds41TensorView* w1_w, const Ds41TensorView* w1_s,
                             const Ds41TensorView* w3_w, const Ds41TensorView* w3_s,
                             const Ds41TensorView* w2_w, const Ds41TensorView* w2_s,
                             uint32_t inter_dim,
                             float* y_out,
                             bool* out_shared_done) override {
        if (out_shared_done) *out_shared_done = false;
        if (!ctx_ || B == 0u) return false;
        if (!begin_split_shared_fn_ || !finish_fn_) {
            return run_moe(layer, x_in, exp_ids, exp_wts, B, topk, swiglu_limit, routed_scale, y_out);
        }

        CudaSharedDescAbi sdesc{};
        const CudaSharedDescAbi* sptr = nullptr;
        if (w1_w && w3_w && w2_w && inter_dim == layer.inter_dim() &&
            parse_linear_tv(w1_w, w1_s, sdesc.w1_dtype, sdesc.w1_s, sdesc.w1_s_bytes, sdesc.w1_sc_cols) &&
            parse_linear_tv(w3_w, w3_s, sdesc.w3_dtype, sdesc.w3_s, sdesc.w3_s_bytes, sdesc.w3_sc_cols) &&
            parse_linear_tv(w2_w, w2_s, sdesc.w2_dtype, sdesc.w2_s, sdesc.w2_s_bytes, sdesc.w2_sc_cols)) {
            sdesc.w1_w = w1_w->ptr; sdesc.w1_w_bytes = w1_w->nbytes;
            sdesc.w3_w = w3_w->ptr; sdesc.w3_w_bytes = w3_w->nbytes;
            sdesc.w2_w = w2_w->ptr; sdesc.w2_w_bytes = w2_w->nbytes;
            sdesc.inter_dim = inter_dim;
            sptr = &sdesc;
        }

        std::lock_guard<std::mutex> lk(mu_);
        const uint32_t pairs = B * topk;
        std::vector<StrixExpertGroup> groups(pairs);
        const uint32_t ng = build_expert_groups(exp_ids, exp_wts, B, topk, routed_scale, groups.data(), 5u);

        std::vector<std::vector<uint8_t>> cold_bufs(ng);
        std::vector<const void*> host_ptrs(ng, nullptr);
        std::vector<uint32_t> host_keys(ng, 0u);
        for (uint32_t g = 0; g < ng; ++g) {
            const uint32_t eid = groups[g].expert_id;
            const bool is_q1 = layer.is_htq1_expert(eid);
            groups[g]._pad0 = is_q1 ? 1u : 0u;
            const uint8_t* ep = layer.get_expert_ptr(eid, cold_bufs[g]);
            if (!ep) return false;
            host_ptrs[g] = ep;
            host_keys[g] = ((layer.cache_key_id() << 16) | (eid & 0xFFFFu)) | (is_q1 ? 0x80000000u : 0u);
        }

        std::vector<uint32_t> miss_indices(ng, 0u);
        uint32_t n_misses = 0u;
        int shared_done_int = 0;
        const int brc = begin_split_shared_fn_(ctx_,
                                               layer.dim(),
                                               layer.inter_dim(),
                                               B,
                                               topk,
                                               swiglu_limit,
                                               groups.data(),
                                               ng,
                                               host_ptrs.data(),
                                               host_keys.data(),
                                               x_in,
                                               sptr,
                                               miss_indices.data(),
                                               &n_misses,
                                               &shared_done_int);
        if (brc != 0) return false;

        if (n_misses > 0u) {
            std::vector<StrixExpertGroup> miss_groups;
            miss_groups.reserve(n_misses);
            for (uint32_t i = 0; i < n_misses; ++i) {
                const StrixExpertGroup& src = groups[miss_indices[i]];
                uint32_t pos = 0u;
                while (pos < src.count) {
                    uint32_t dst_idx = static_cast<uint32_t>(miss_groups.size());
                    for (uint32_t j = 0u; j < miss_groups.size(); ++j) {
                        if (miss_groups[j].expert_id == src.expert_id && miss_groups[j].count < kMaxGroupTokens) {
                            dst_idx = j;
                            break;
                        }
                    }
                    if (dst_idx == miss_groups.size()) {
                        miss_groups.push_back({});
                        miss_groups.back().expert_id = src.expert_id;
                    }
                    StrixExpertGroup& dst = miss_groups[dst_idx];
                    while (pos < src.count && dst.count < kMaxGroupTokens) {
                        const uint32_t s = dst.count++;
                        dst.pair_idx[s] = src.pair_idx[pos];
                        dst.tok_idx[s] = src.tok_idx[pos];
                        dst.weight[s] = src.weight[pos];
                        ++pos;
                    }
                }
            }
            const uint32_t dim = layer.dim();
            x_rot_scratch_.resize(static_cast<size_t>(B) * dim);
            for (uint32_t b = 0; b < B; ++b) {
                wht64_vector(x_in + static_cast<size_t>(b) * dim,
                             x_rot_scratch_.data() + static_cast<size_t>(b) * dim,
                             dim);
            }
            ds41_htq2_soa_moe_groups_cpu(layer,
                                         x_rot_scratch_.data(),
                                         miss_groups.data(),
                                         static_cast<uint32_t>(miss_groups.size()),
                                         B,
                                         topk,
                                         swiglu_limit,
                                         y_out,
                                         /*zero_y_first=*/true);
        }

        const int frc = finish_fn_(ctx_, B, layer.dim(), (n_misses > 0u) ? 1 : 0, y_out);
        if (frc != 0) return false;
        if (out_shared_done) *out_shared_done = (shared_done_int != 0);
        return true;
    }

    bool run_qkv_proj(const Ds41TensorView* wq_a_w, const Ds41TensorView* wq_a_s,
                      const Ds41TensorView* q_norm,
                      const Ds41TensorView* wq_b_w, const Ds41TensorView* wq_b_s,
                      const Ds41TensorView* wkv_w, const Ds41TensorView* wkv_s,
                      const float* h_norm,
                      uint32_t B,
                      uint32_t dim,
                      uint32_t q_lora_rank,
                      uint32_t q_out_dim,
                      uint32_t kv_dim,
                      float* out_q_all,
                      float* out_kv_raw,
                      float* out_q_comp_norm) {
        if (!ctx_ || !qkv_proj_fn_ || !q_norm || !q_norm->ptr || B == 0u) return false;
        int qn_dtype = 0;
        if (q_norm->dtype == "BF16") qn_dtype = 1;
        else if (q_norm->dtype == "F32") qn_dtype = 2;
        else return false;

        CudaQkvDescAbi desc{};
        if (!parse_linear_tv(wq_a_w, wq_a_s, desc.wq_a_dtype, desc.wq_a_s, desc.wq_a_s_bytes, desc.wq_a_sc_cols) ||
            !parse_linear_tv(wq_b_w, wq_b_s, desc.wq_b_dtype, desc.wq_b_s, desc.wq_b_s_bytes, desc.wq_b_sc_cols) ||
            !parse_linear_tv(wkv_w, wkv_s, desc.wkv_dtype, desc.wkv_s, desc.wkv_s_bytes, desc.wkv_sc_cols)) {
            return false;
        }
        desc.wq_a_w = wq_a_w->ptr; desc.wq_a_w_bytes = wq_a_w->nbytes;
        desc.q_norm = q_norm->ptr; desc.q_norm_bytes = q_norm->nbytes; desc.q_norm_dtype = qn_dtype;
        desc.wq_b_w = wq_b_w->ptr; desc.wq_b_w_bytes = wq_b_w->nbytes;
        desc.wkv_w = wkv_w->ptr;   desc.wkv_w_bytes = wkv_w->nbytes;
        desc.dim = dim;
        desc.q_lora_rank = q_lora_rank;
        desc.q_out_dim = q_out_dim;
        desc.kv_dim = kv_dim;

        std::lock_guard<std::mutex> lk(mu_);
        return qkv_proj_fn_(ctx_, &desc, h_norm, B, out_q_all, out_kv_raw, out_q_comp_norm) == 0;
    }

    bool run_o_proj(const Ds41TensorView* wo_a_w, const Ds41TensorView* wo_a_s,
                    const Ds41TensorView* wo_b_w, const Ds41TensorView* wo_b_s,
                    const float* attn_ctx,
                    uint32_t B,
                    uint32_t o_groups,
                    uint32_t group_in_dim,
                    uint32_t o_lora_rank,
                    uint32_t dim,
                    float* out_attn) {
        if (!ctx_ || !o_proj_fn_ || B == 0u) return false;
        CudaOProjDescAbi desc{};
        if (!parse_linear_tv(wo_a_w, wo_a_s, desc.wo_a_dtype, desc.wo_a_s, desc.wo_a_s_bytes, desc.wo_a_sc_cols) ||
            !parse_linear_tv(wo_b_w, wo_b_s, desc.wo_b_dtype, desc.wo_b_s, desc.wo_b_s_bytes, desc.wo_b_sc_cols) ||
            (desc.wo_a_dtype != 0 && desc.wo_a_dtype != 2)) {
            return false;
        }
        desc.wo_a_w = wo_a_w->ptr; desc.wo_a_w_bytes = wo_a_w->nbytes;
        desc.wo_b_w = wo_b_w->ptr; desc.wo_b_w_bytes = wo_b_w->nbytes;
        desc.o_groups = o_groups;
        desc.group_in_dim = group_in_dim;
        desc.o_lora_rank = o_lora_rank;
        desc.dim = dim;

        std::lock_guard<std::mutex> lk(mu_);
        return o_proj_fn_(ctx_, &desc, attn_ctx, B, out_attn) == 0;
    }

    bool run_dense(const Ds41TensorView* weight,
                   const Ds41TensorView* scale,
                   const float* x,
                   uint32_t x_stride,
                   uint32_t x_col_offset,
                   float* y,
                   uint32_t y_stride,
                   uint32_t y_col_offset,
                   uint32_t rows,
                   uint32_t cols,
                   uint32_t w_row_offset,
                   uint32_t B) {
        if (!ctx_ || !dense_fn_ || !weight || !weight->ptr || weight->shape.size() < 2u || B == 0u) {
            return false;
        }
        if (static_cast<uint32_t>(weight->shape[1]) != cols || (cols % 32u) != 0u) {
            return false;
        }

        int dtype_code = -1;
        const void* s_ptr = nullptr;
        size_t s_bytes = 0u;
        uint32_t sc_cols = 0u;
        if (!parse_linear_tv(weight, scale, dtype_code, s_ptr, s_bytes, sc_cols)) {
            return false;
        }

        std::lock_guard<std::mutex> lk(mu_);
        return dense_fn_(ctx_,
                         weight->ptr,
                         weight->nbytes,
                         dtype_code,
                         s_ptr,
                         s_bytes,
                         sc_cols,
                         x,
                         x_stride,
                         x_col_offset,
                         y,
                         y_stride,
                         y_col_offset,
                         rows,
                         cols,
                         w_row_offset,
                         B) == 0;
    }

    bool run_q8_matvec(const int8_t* w_q8,
                       size_t w_q8_bytes,
                       const float* w_sc,
                       size_t w_sc_bytes,
                       const float* x,
                       uint32_t x_stride,
                       uint32_t x_col_offset,
                       float* y,
                       uint32_t y_stride,
                       uint32_t y_col_offset,
                       uint32_t rows,
                       uint32_t cols,
                       uint32_t B) {
        if (!ctx_ || !q8_fn_ || !w_q8 || !w_sc || !x || !y || B == 0u || (cols % 64u) != 0u) {
            return false;
        }
        std::lock_guard<std::mutex> lk(mu_);
        return q8_fn_(ctx_,
                      w_q8,
                      w_q8_bytes,
                      w_sc,
                      w_sc_bytes,
                      x,
                      x_stride,
                      x_col_offset,
                      y,
                      y_stride,
                      y_col_offset,
                      rows,
                      cols,
                      B) == 0;
    }

    bool run_q8_argmax(const int8_t* w_q8,
                       size_t w_q8_bytes,
                       const float* w_sc,
                       size_t w_sc_bytes,
                       const float* x,
                       uint32_t x_stride,
                       uint32_t rows,
                       uint32_t cols,
                       uint32_t B,
                       uint32_t* out_ids,
                       float* out_vals) {
        if (!ctx_ || !q8_argmax_fn_ || !w_q8 || !w_sc || !x || !out_ids || B == 0u || (cols % 64u) != 0u) {
            return false;
        }
        std::lock_guard<std::mutex> lk(mu_);
        return q8_argmax_fn_(ctx_, w_q8, w_q8_bytes, w_sc, w_sc_bytes, x, x_stride, rows, cols, B, out_ids, out_vals) == 0;
    }

    bool run_dspark_greedy_init(const Ds41TensorView* weight,
                                const Ds41TensorView* scale,
                                const float* x,
                                uint32_t x_stride,
                                uint32_t rows,
                                uint32_t cols,
                                uint32_t B) {
        if (!ctx_ || !dspark_init_fn_ || !weight || !weight->ptr || !x || B == 0u || (cols % 32u) != 0u) {
            return false;
        }
        int dtype_code = -1;
        const void* s_ptr = nullptr;
        size_t s_bytes = 0u;
        uint32_t sc_cols = 0u;
        if (!parse_linear_tv(weight, scale, dtype_code, s_ptr, s_bytes, sc_cols)) {
            return false;
        }
        std::lock_guard<std::mutex> lk(mu_);
        return dspark_init_fn_(ctx_, weight->ptr, weight->nbytes, dtype_code, s_ptr, s_bytes, sc_cols,
                               x, x_stride, rows, cols, B) == 0;
    }

    bool run_dspark_greedy_step(const int8_t* w_q8,
                                size_t w_q8_bytes,
                                const float* w_sc,
                                size_t w_sc_bytes,
                                const float* markov_emb,
                                uint32_t rank,
                                uint32_t vocab_size,
                                uint32_t row_idx,
                                float cutoff_delta,
                                uint32_t& out_tok,
                                float& out_prob) {
        if (!ctx_ || !dspark_step_fn_ || !w_q8 || !w_sc || !markov_emb || (rank % 64u) != 0u) {
            return false;
        }
        std::lock_guard<std::mutex> lk(mu_);
        return dspark_step_fn_(ctx_, w_q8, w_q8_bytes, w_sc, w_sc_bytes, markov_emb,
                               rank, vocab_size, row_idx, cutoff_delta, &out_tok, &out_prob) == 0;
    }

private:
    void shutdown() {
        if (ctx_ && destroy_fn_) {
            destroy_fn_(ctx_);
            ctx_ = nullptr;
        }
        if (handle_) {
#ifdef _WIN32
            ::FreeLibrary(static_cast<HMODULE>(handle_));
#else
            ::dlclose(handle_);
#endif
            handle_ = nullptr;
        }
        create_fn_ = nullptr;
        create_ex_fn_ = nullptr;
        destroy_fn_ = nullptr;
        pool_slots_fn_ = nullptr;
        q1_pool_slots_fn_ = nullptr;
        prewarm_fn_ = nullptr;
        get_stats_fn_ = nullptr;
        run_fn_ = nullptr;
        begin_split_fn_ = nullptr;
        begin_split_shared_fn_ = nullptr;
        finish_fn_ = nullptr;
        dense_fn_ = nullptr;
        qkv_proj_fn_ = nullptr;
        o_proj_fn_ = nullptr;
        q8_fn_ = nullptr;
        q8_argmax_fn_ = nullptr;
        dspark_init_fn_ = nullptr;
        dspark_step_fn_ = nullptr;
    }

    void* handle_ = nullptr;
    void* ctx_ = nullptr;
    CudaCreateFn create_fn_ = nullptr;
    CudaCreateExFn create_ex_fn_ = nullptr;
    CudaDestroyFn destroy_fn_ = nullptr;
    CudaPoolSlotsFn pool_slots_fn_ = nullptr;
    CudaPoolSlotsFn q1_pool_slots_fn_ = nullptr;
    CudaPrewarmExpertFn prewarm_fn_ = nullptr;
    CudaGetStatsFn get_stats_fn_ = nullptr;
    CudaRunMoeFn run_fn_ = nullptr;
    CudaBeginMoeSplitFn begin_split_fn_ = nullptr;
    CudaBeginMoeSplitSharedFn begin_split_shared_fn_ = nullptr;
    CudaFinishMoeFn finish_fn_ = nullptr;
    CudaDenseMatvecFn dense_fn_ = nullptr;
    CudaQkvProjFn qkv_proj_fn_ = nullptr;
    CudaOProjFn o_proj_fn_ = nullptr;
    CudaQ8MatvecFn q8_fn_ = nullptr;
    CudaQ8ArgmaxFn q8_argmax_fn_ = nullptr;
    CudaDSparkGreedyInitFn dspark_init_fn_ = nullptr;
    CudaDSparkGreedyStepFn dspark_step_fn_ = nullptr;
    DenseAdapter dense_adapter_;
    std::vector<float> x_rot_scratch_;
    std::mutex mu_;
};

} // namespace

bool Ds41HorizonColdMoeStreamer::init(const Ds41ColdMoeConfig& cfg, std::string* err) {
    cfg_ = cfg;
    horizon::HorizonPoolConfig hcfg{};
    hcfg.ram_cache_bytes = cfg.ram_cache_bytes;
    hcfg.use_direct_io   = cfg.use_direct_io;
    hcfg.pin_ram_cache   = cfg.pin_ram_cache;
    hcfg.io_threads      = 2u;
    hcfg.validate_glckv2 = false;
    pool_ = std::make_unique<horizon::HorizonNvmePagePool>(hcfg);
    if (!pool_) {
        if (err) *err = "Failed to allocate HorizonNvmePagePool";
        return false;
    }
    {
        std::lock_guard<std::mutex> lk(mu_);
        layers_.clear();
    }
    lookahead_disk_bytes_.store(0ULL, std::memory_order_relaxed);
    lookahead_disk_ns_.store(0ULL, std::memory_order_relaxed);
    probe_result_ = {};

    if (cfg.auto_gate &&
        (!cfg.probe_dir.empty() ||
         cfg.probe_cfg.simulated_seq_mb_s > 0.0 ||
         cfg.probe_cfg.simulated_rand_mb_s > 0.0)) {
        probe_result_ = pool_->probe_and_gate(cfg.probe_dir, cfg.probe_cfg);
    }
    return true;
}

horizon::StorageProbeResult Ds41HorizonColdMoeStreamer::probe_and_gate(const std::string& dir,
                                                                       const horizon::StorageProbeConfig& probe_cfg) {
    if (!pool_) {
        horizon::StorageProbeResult empty{};
        empty.reason = "Ds41HorizonColdMoeStreamer is not initialized";
        return empty;
    }
    const std::string target_dir = !dir.empty() ? dir : cfg_.probe_dir;
    probe_result_ = pool_->probe_and_gate(target_dir, probe_cfg);
    return probe_result_;
}

bool Ds41HorizonColdMoeStreamer::attach_layer(Ds41ExpertLayer& layer,
                                              const std::string& cold_path,
                                              bool unmap_cold_mmap,
                                              std::string* err) {
    if (!pool_) {
        if (err) *err = "Ds41HorizonColdMoeStreamer is not initialized";
        return false;
    }
    if (!layer.attach_horizon_cold_pool(pool_.get(), cold_path, unmap_cold_mmap, err)) {
        return false;
    }
    std::lock_guard<std::mutex> lk(mu_);
    layers_[layer.cache_key_id()] = &layer;
    return true;
}

bool Ds41HorizonColdMoeStreamer::prefetch_layer_lookahead(uint32_t next_layer_id,
                                                          const uint32_t* expert_ids,
                                                          uint32_t count) {
    if (!pool_ || !pool_->paging_enabled() || !expert_ids || count == 0u) return false;
    const Ds41ExpertLayer* layer = nullptr;
    {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = layers_.find(next_layer_id);
        if (it == layers_.end()) return false;
        layer = it->second;
    }
    return layer->prefetch_cold_experts_async(next_layer_id & 1u, expert_ids, count);
}

size_t Ds41HorizonColdMoeStreamer::wait_layer_lookahead(uint32_t layer_id) {
    if (!pool_) return 0u;
    const Ds41ExpertLayer* layer = nullptr;
    {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = layers_.find(layer_id);
        if (it == layers_.end()) return 0u;
        layer = it->second;
    }
    const auto t0 = std::chrono::steady_clock::now();
    const uint64_t bytes_before = pool_->stats().disk_bytes_read;
    const size_t n = layer->wait_cold_experts_async(layer_id & 1u);
    const uint64_t bytes_after = pool_->stats().disk_bytes_read;
    const auto t1 = std::chrono::steady_clock::now();
    if (bytes_after > bytes_before) {
        lookahead_disk_bytes_.fetch_add(bytes_after - bytes_before, std::memory_order_relaxed);
        const uint64_t dt_ns = static_cast<uint64_t>(
            std::max<int64_t>(1, std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count()));
        lookahead_disk_ns_.fetch_add(dt_ns, std::memory_order_relaxed);
    }
    return n;
}

void Ds41HorizonColdMoeStreamer::clear_ram_cache() {
    if (pool_) pool_->clear_ram_cache();
}

bool Ds41HorizonColdMoeStreamer::auto_gate_enabled() const noexcept {
    return pool_ && pool_->paging_enabled();
}

Ds41ColdMoeStats Ds41HorizonColdMoeStreamer::stats() const noexcept {
    Ds41ColdMoeStats out{};
    if (!pool_) return out;
    const horizon::HorizonPoolStats ps = pool_->stats();
    out.cold_moe_hits             = ps.cache_hits;
    out.cold_moe_misses           = ps.cache_misses;
    out.auto_gate_enabled         = ps.paging_enabled;
    out.cold_moe_bytes_read       = ps.disk_bytes_read;
    out.cold_moe_evictions        = ps.cache_evictions;
    out.cold_moe_prefetch_batches = ps.prefetch_batches;

    // Combine measured NVMe read bandwidth across all attached layers & lookahead batches.
    uint64_t total_bytes = lookahead_disk_bytes_.load(std::memory_order_relaxed);
    uint64_t total_ns    = lookahead_disk_ns_.load(std::memory_order_relaxed);
    double max_layer_mb_s = 0.0;
    {
        std::lock_guard<std::mutex> lk(mu_);
        for (const auto& kv : layers_) {
            const auto ls = kv.second->cold_stream_stats();
            if (ls.cold_moe_nvme_mb_s > max_layer_mb_s) {
                max_layer_mb_s = ls.cold_moe_nvme_mb_s;
            }
        }
    }
    if (total_bytes > 0ULL && total_ns > 0ULL) {
        out.cold_moe_nvme_mb_s = (static_cast<double>(total_bytes) / (1024.0 * 1024.0)) /
                                 (static_cast<double>(total_ns) * 1e-9);
    } else if (max_layer_mb_s > 0.0) {
        out.cold_moe_nvme_mb_s = max_layer_mb_s;
    } else {
        out.cold_moe_nvme_mb_s = probe_result_.seq_read_mb_s;
    }
    return out;
}

std::unique_ptr<Ds41HorizonColdMoeStreamer> create_ds41_horizon_cold_streamer(
    const Ds41ColdMoeConfig& cfg,
    std::string* err) {
    auto s = std::make_unique<Ds41HorizonColdMoeStreamer>();
    if (!s->init(cfg, err)) {
        return nullptr;
    }
    return s;
}

std::unique_ptr<Ds41MoeBackend> create_ds41_cuda_moe_backend(
    const std::string& lib_path,
    int device_ord,
    uint32_t max_vram_mb,
    std::string* err,
    uint32_t dense_budget_mb) {
    auto b = std::make_unique<Ds41CudaMoeBackend>();
    if (!b->init(lib_path, device_ord, max_vram_mb, dense_budget_mb, err)) {
        return nullptr;
    }
    return b;
}

Ds41DenseBackend* get_ds41_cuda_dense_backend(Ds41MoeBackend* moe_backend) noexcept {
    auto* cuda_moe = dynamic_cast<Ds41CudaMoeBackend*>(moe_backend);
    return cuda_moe ? cuda_moe->dense_backend() : nullptr;
}

} // namespace strix::ds41
