// Apple Silicon Metal 4 Backend for Unified Generic Dense GQA Runner (DenseGqaRunner)
// Supports all 6 dense families: llama, qwen2, qwen3, olmo2, mistral3, muse-glimmer.
//
// Features:
//   - Zero-copy UMA mmap aliasing via MetalRuntime::wrap_no_copy + MTLResidencySet (PR #125)
//   - Single-MTLCommandBuffer + single-MTLComputeCommandEncoder step execution (1 sync/step)
//   - Metal 4 Neural Accelerator batched prefill GEMMs for Q4_K (14.26 TF/s), Q5_K (13.05 TF/s),
//     Q6_K (13.08 TF/s), Q4_0, and F16, with automatic simdgroup_matrix fallback for M1-M3
//   - SWA ring-buffer KV cache supporting FP16 (default), F32, and asymmetric K8V3 (2.65x smaller!)
//   - LeanAttention Stream-K split-sequence decode for long contexts (>= 512 tokens)
//   - Full speculative DraftTree verify/commit (PromptLookupDrafter / SuffixDecoderDrafter)
//   - Zero-copy UMA prefix cache save/restore snapshots
//
// Strictly compiled on Apple Silicon with -ObjC++ -fobjc-arc -std=c++20.

#include "strix/dense_gqa_model.h"

#if defined(__APPLE__) && STRIX_HAS_METAL

#include "metal_runtime.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <string>
#include <sys/mman.h>
#include <vector>

namespace strix {

namespace {

constexpr int32_t kMtlDenseMaxBatch = 512;

uint32_t embed_type_code(GgmlType t) noexcept {
    switch (t) {
        case GgmlType::F32:  return 0u;
        case GgmlType::F16:  return 1u;
        case GgmlType::BF16: return 2u;
        case GgmlType::Q4_0: return 3u;
        case GgmlType::Q8_0: return 4u;
        case GgmlType::Q4_K: return 5u;
        case GgmlType::Q6_K: return 6u;
        default:             return 255u;
    }
}

bool gemv_type_supported(GgmlType t, int32_t k) noexcept {
    if (k <= 0) return false;
    switch (t) {
        case GgmlType::F32:
        case GgmlType::F16:
        case GgmlType::BF16:
            return (k % 4) == 0;
        case GgmlType::Q4_0:
        case GgmlType::Q5_0:
        case GgmlType::Q5_1:
        case GgmlType::Q8_0:
            return (k % 32) == 0;
        case GgmlType::Q2_K:
        case GgmlType::Q4_K:
        case GgmlType::Q5_K:
        case GgmlType::Q6_K:
            return (k % 256) == 0;
        default:
            return false;
    }
}

struct DenseOpsPc {
    uint32_t p0, p1, p2, p3, flags, sub_op;
    float    f0, f1;
};

struct GemvPc {
    uint32_t K, N, B, flags;
};

struct AttnPc {
    uint32_t n_heads, n_kv_heads, head_dim, base_pos, batch, sliding_window, flags;
    float    attn_scale, softcap;
    uint32_t _pad;
};

struct LeanAttnPc {
    uint32_t n_heads, n_kv_heads, head_dim, base_pos, batch, sliding_window, flags;
    uint32_t num_ctas, kv_tile, max_splits;
    float    attn_scale, softcap;
    uint32_t _pad, _pad1;
};

struct TqEncodePc {
    uint32_t n_kv_heads, head_dim, batch, base_pos, sliding_window, flags, _pad0, _pad1;
};

struct TqCommitPc {
    uint32_t n_kv_heads, head_dim, count, base_pos, sliding_window, flags, _pad0, _pad1;
};

struct TqPrefillPc {
    uint32_t n_heads, n_kv_heads, head_dim, base_pos, batch, sliding_window;
    uint32_t chunk_start, chunk_len, flags;
    float    attn_scale, softcap;
    uint32_t _pad;
};

class DenseGqaMetalBackend final : public IDenseGqaMetalBackend {
public:
    DenseGqaMetalBackend() = default;
    ~DenseGqaMetalBackend() override { destroy(); }

    bool init(DenseGqaWeights& weights,
              const DenseGqaLoadOptions& opts,
              std::string* err) override {
        destroy();
        weights_ = &weights;
        opts_    = opts;
        const DenseGqaConfig& cfg = weights.cfg;

        if (!MetalRuntime::is_available()) {
            if (err) *err = "Metal device not available";
            return false;
        }
        const int ord = (opts.device_ordinal >= 0) ? opts.device_ordinal : 0;
        if (!mtl_.init(ord, err)) {
            return false;
        }

        const std::string sh_dir = opts.shader_dir.empty()
            ? std::string(STRIX_DEFAULT_METAL_SHADER_DIR)
            : opts.shader_dir;
        const std::string mlib = std::string(STRIX_DEFAULT_METALLIB_PATH);
        if (!mtl_.load_shader_directory(sh_dir, err, mlib)) {
            destroy();
            return false;
        }

        std::string merr;
        // Core dense GQA ops
        mp_rmsnorm_      = mtl_.create_pipeline("dense_gqa_rmsnorm",      "dense_gqa_ops", {}, &merr);
        mp_qk_norm_rope_ = mtl_.create_pipeline("dense_gqa_qk_norm_rope", "dense_gqa_ops", {}, &merr);
        mp_rope_table_   = mtl_.create_pipeline("dense_gqa_rope_table",   "dense_gqa_ops", {}, &merr);
        mp_act_glu_      = mtl_.create_pipeline("dense_gqa_act_glu",      "dense_gqa_ops", {}, &merr);
        mp_elem_         = mtl_.create_pipeline("dense_gqa_elem",         "dense_gqa_ops", {}, &merr);
        mp_kv_scatter_   = mtl_.create_pipeline("dense_gqa_kv_scatter",   "dense_gqa_ops", {}, &merr);
        mp_argmax_       = mtl_.create_pipeline("dense_gqa_argmax",       "dense_gqa_ops", {}, &merr);
        mp_embed_lookup_ = mtl_.create_pipeline("dense_gqa_embed_lookup", "dense_gqa_ops", {}, &merr);
        mp_sigmoid_mul_  = mtl_.create_pipeline("dense_gqa_sigmoid_mul",  "dense_gqa_ops", {}, &merr);
        mp_bias_add_     = mtl_.create_pipeline("dense_gqa_bias_add",     "dense_gqa_ops", {}, &merr);

        // Attention (reuse verified Gemma 4 / LeanAttention / K8V3 kernels)
        mp_attn_              = mtl_.create_pipeline("gemma4_attn",               "gemma4_attn", {}, &merr);
        mp_flash_attn_        = mtl_.create_pipeline("gemma4_flash_attn_prefill", "gemma4_attn", {}, &merr);
        mp_lean_attn_streamk_ = mtl_.create_pipeline("gemma4_lean_attn_streamk",  "turboquant_lean_attn", {}, &merr);
        mp_lean_attn_merge_   = mtl_.create_pipeline("gemma4_lean_attn_merge",    "turboquant_lean_attn", {}, &merr);
        mp_k8v3_encode_       = mtl_.create_pipeline("k8v3_kv_encode",            "turboquant_lean_attn", {}, &merr);
        mp_k8v3_commit_       = mtl_.create_pipeline("k8v3_kv_commit",            "turboquant_lean_attn", {}, &merr);
        mp_k8v3_streamk_      = mtl_.create_pipeline("k8v3_attn_streamk",         "turboquant_lean_attn", {}, &merr);
        mp_k8v3_decode_half_  = mtl_.create_pipeline("k8v3_kv_decode_half",       "turboquant_lean_attn", {}, &merr);
        mp_tq_o_unrotate_     = mtl_.create_pipeline("turboquant_o_unrotate",     "turboquant_lean_attn", {}, &merr);
        if (mtl_.caps().supports_tensor_ops) {
            mp_flash_d64_       = mtl_.create_pipeline("gemma4_flash_attn_tensor_d64",  "gemma4_attn", {}, &merr);
            mp_flash_d128_      = mtl_.create_pipeline("gemma4_flash_attn_tensor_d128", "gemma4_attn", {}, &merr);
            mp_flash_d256_      = mtl_.create_pipeline("gemma4_flash_attn_tensor_d256", "gemma4_attn", {}, &merr);
            mp_flash_d512_      = mtl_.create_pipeline("gemma4_flash_attn_tensor_d512", "gemma4_attn", {}, &merr);
            mp_k8v3_flash_d64_  = mtl_.create_pipeline("k8v3_flash_attn_tensor_d64",    "turboquant_lean_attn", {}, &merr);
            mp_k8v3_flash_d128_ = mtl_.create_pipeline("k8v3_flash_attn_tensor_d128",   "turboquant_lean_attn", {}, &merr);
            mp_k8v3_flash_d256_ = mtl_.create_pipeline("k8v3_flash_attn_tensor_d256",   "turboquant_lean_attn", {}, &merr);
            mp_k8v3_flash_d512_ = mtl_.create_pipeline("k8v3_flash_attn_tensor_d512",   "turboquant_lean_attn", {}, &merr);
        }

        // GEMV kernels
        mp_gemv_f32_  = mtl_.create_pipeline("gemv_f32",  "gemv_f32",  {}, &merr);
        mp_gemv_f16_  = mtl_.create_pipeline("gemv_f16",  "gemv_f16",  {}, &merr);
        mp_gemv_bf16_ = mtl_.create_pipeline("gemv_bf16", "gemv_bf16", {}, &merr);
        mp_gemv_q4_0_ = mtl_.create_pipeline("gemv_q4_0", "gemv_q4_0", {}, &merr);
        mp_gemv_q5_0_ = mtl_.create_pipeline("gemv_q5_0", "gemv_q5_0", {}, &merr);
        mp_gemv_q5_1_ = mtl_.create_pipeline("gemv_q5_1", "gemv_q5_1", {}, &merr);
        mp_gemv_q8_0_ = mtl_.create_pipeline("gemv_q8_0", "gemv_q8_0", {}, &merr);
        mp_gemv_q2_k_ = mtl_.create_pipeline("gemv_q2_k", "gemv_q2_k", {}, &merr);
        mp_gemv_q4_k_ = mtl_.create_pipeline("gemv_q4_k", "gemv_q4_k", {}, &merr);
        mp_gemv_q4_k_4r_b1_ = mtl_.create_pipeline("gemv_q4_k_4r_b1", "gemv_q4_k", {}, &merr);
        mp_gemv_q5_k_ = mtl_.create_pipeline("gemv_q5_k", "gemv_q5_k", {}, &merr);
        mp_gemv_q6_k_ = mtl_.create_pipeline("gemv_q6_k", "gemv_q6_k", {}, &merr);

        // Batched GEMMs (Metal 4 Neural Accelerators + simdgroup_matrix fallback)
        mp_cast_f32_to_f16_ = mtl_.create_pipeline("cast_f32_to_f16", "gemm_q4_0", {}, &merr);
        mp_gemm_q4_0_sg_    = mtl_.create_pipeline("gemm_q4_0",       "gemm_q4_0", {}, &merr);
        mp_gemm_q4_k_sg_    = mtl_.create_pipeline("gemm_q4_k_sg",    "gemm_kquant", {}, &merr);
        mp_gemm_q6_k_sg_    = mtl_.create_pipeline("gemm_q6_k_sg",    "gemm_kquant", {}, &merr);
        if (mtl_.caps().supports_tensor_ops) {
            mp_gemm_f16_64x64_     = mtl_.create_pipeline("gemm_f16_64x64",      "gemv_f16",    {}, &merr);
            mp_gemm_q4_0_16x64_h_  = mtl_.create_pipeline("gemm_q4_0_16x64_h",   "gemm_q4_0",   {}, &merr);
            mp_gemm_q4_0_32x64_h_  = mtl_.create_pipeline("gemm_q4_0_32x64_h",   "gemm_q4_0",   {}, &merr);
            mp_gemm_q4_0_64x64_h_  = mtl_.create_pipeline("gemm_q4_0_64x64_h",   "gemm_q4_0",   {}, &merr);
            mp_gemm_q4_0_128x64_h_ = mtl_.create_pipeline("gemm_q4_0_128x64_h",  "gemm_q4_0",   {}, &merr);
            mp_gemm_q4_k_16x64_h_  = mtl_.create_pipeline("gemm_q4_k_16x64_h",   "gemm_kquant", {}, &merr);
            mp_gemm_q4_k_32x64_h_  = mtl_.create_pipeline("gemm_q4_k_32x64_h",   "gemm_kquant", {}, &merr);
            mp_gemm_q4_k_64x64_h_  = mtl_.create_pipeline("gemm_q4_k_64x64_h",   "gemm_kquant", {}, &merr);
            mp_gemm_q4_k_128x64_h_ = mtl_.create_pipeline("gemm_q4_k_128x64_h",  "gemm_kquant", {}, &merr);
            mp_gemm_q5_k_64x64_h_  = mtl_.create_pipeline("gemm_q5_k_64x64_h",   "gemm_kquant", {}, &merr);
            mp_gemm_q6_k_16x64_h_  = mtl_.create_pipeline("gemm_q6_k_16x64_h",   "gemm_kquant", {}, &merr);
            mp_gemm_q6_k_32x64_h_  = mtl_.create_pipeline("gemm_q6_k_32x64_h",   "gemm_kquant", {}, &merr);
            mp_gemm_q6_k_64x64_h_  = mtl_.create_pipeline("gemm_q6_k_64x64_h",   "gemm_kquant", {}, &merr);
            mp_gemm_q6_k_128x64_h_ = mtl_.create_pipeline("gemm_q6_k_128x64_h",  "gemm_kquant", {}, &merr);
        }

        if (!mp_rmsnorm_.valid() || !mp_qk_norm_rope_.valid() || !mp_rope_table_.valid() ||
            !mp_act_glu_.valid() || !mp_elem_.valid() || !mp_kv_scatter_.valid() ||
            !mp_argmax_.valid() || !mp_embed_lookup_.valid() || !mp_attn_.valid()) {
            if (err) *err = "DenseGqaMetalBackend: missing required Metal compute pipeline(s): " + merr;
            destroy();
            return false;
        }

        // Verify embedding and all matrix weight types are supported on Metal
        if (embed_type_code(weights.tok_embd.type) == 255u) {
            if (err) *err = "DenseGqaMetalBackend: unsupported tok_embd type";
            destroy();
            return false;
        }
        auto check_tv = [&](const DenseGqaTensorView& tv) -> bool {
            if (!tv.valid()) return true;
            return gemv_type_supported(tv.type, static_cast<int32_t>(tv.ne[0]));
        };
        if (!check_tv(weights.output)) {
            if (err) *err = "DenseGqaMetalBackend: unsupported output LM head type";
            destroy();
            return false;
        }
        for (const auto& lw : weights.layers) {
            if (!check_tv(lw.attn_q) || !check_tv(lw.attn_k) || !check_tv(lw.attn_v) ||
                !check_tv(lw.attn_output) || !check_tv(lw.attn_gate) ||
                !check_tv(lw.ffn_gate) || !check_tv(lw.ffn_up) || !check_tv(lw.ffn_down)) {
                if (err) *err = "DenseGqaMetalBackend: unsupported matrix weight type in layer " + std::to_string(lw.layer_idx);
                destroy();
                return false;
            }
        }

        // Check KV mode selection (k8v3 > fp16 > f32)
        const bool hd_tq_ok = (cfg.head_dim == 64 || cfg.head_dim == 128 || cfg.head_dim == 256 || cfg.head_dim == 512);
        kv_k8v3_ = opts.use_k8v3_kv && hd_tq_ok &&
                   mp_k8v3_encode_.valid() && mp_k8v3_commit_.valid() &&
                   mp_k8v3_streamk_.valid() && mp_lean_attn_merge_.valid();
        kv_fp16_ = !kv_k8v3_ && opts.use_fp16_kv;

        // Zero-copy UMA aliasing over mmap'd GGUF files (skip external/USB mounts to avoid
        // IOGPU wedges; apply F_NOCACHE + periodic MADV_DONTNEED to prevent double-resident RAM).
        struct ExternalMmapRange {
            void*  base = nullptr;
            size_t size = 0;
            int    fd   = -1;
        };
        std::vector<ExternalMmapRange> external_mmaps;
        const uint64_t max_buf_len = mtl_.caps().max_buffer_length;
        for (const auto& mf : weights.archive.files()) {
            if (mf.borrowed || mf.no_mmap || !mf.mmap_base || mf.file_size == 0) continue;
            if (is_external_storage_fd(mf.fd)) {
                std::fprintf(stderr,
                             "[DenseGqaMetalBackend] External/USB volume detected for '%s'; "
                             "staging weights via anonymous UMA (F_NOCACHE + MADV_DONTNEED) instead of mmap wrap_no_copy.\n",
                             mf.path.c_str());
                if (mf.fd >= 0) {
                    (void)::fcntl(mf.fd, F_NOCACHE, 1);
                }
                (void)::madvise(mf.mmap_base, mf.file_size, MADV_SEQUENTIAL);
                external_mmaps.push_back(ExternalMmapRange{mf.mmap_base, mf.file_size, mf.fd});
                continue;
            }
            const size_t aligned_sz = (mf.file_size + kDarwinPageSize - 1ULL) & ~(kDarwinPageSize - 1ULL);
            if (max_buf_len > 0 && aligned_sz > max_buf_len) continue;
            MetalBufferRef wrapped = mtl_.wrap_no_copy(mf.mmap_base, aligned_sz, nullptr);
            if (wrapped.valid()) {
                mmap_files_.push_back(wrapped);
            }
        }
        auto evict_external_page_cache = [&]() {
            for (const auto& ext : external_mmaps) {
                (void)::madvise(ext.base, ext.size, MADV_DONTNEED);
            }
        };

        weight_arena_.init(&mtl_, mmap_files_.empty() ? (64ULL << 20) : (16ULL << 20));
        scratch_arena_.init(&mtl_, 32ULL << 20);

        auto try_alias_mmap = [&](const uint8_t* ptr, size_t byte_size) -> MetalBufferRef {
            if (!ptr || byte_size == 0) return {};
            const uintptr_t p = reinterpret_cast<uintptr_t>(ptr);
            for (const auto& fb : mmap_files_) {
                const uintptr_t base = reinterpret_cast<uintptr_t>(fb.host_ptr);
                if (p >= base && (p - base) + byte_size <= fb.size) {
                    const size_t off = static_cast<size_t>(p - base);
                    MetalBufferRef sub{};
                    sub.mtl_buffer  = fb.mtl_buffer;
                    sub.gpu_address = fb.gpu_address ? (fb.gpu_address + off) : 0;
                    sub.host_ptr    = const_cast<uint8_t*>(ptr);
                    sub.size        = byte_size;
                    sub.offset      = fb.offset + off;
                    sub.is_suballoc = true;
                    sub.is_no_copy  = true;
                    return sub;
                }
            }
            return {};
        };
        auto up_tv = [&](DenseGqaTensorView& tv) -> bool {
            if (!tv.valid()) return true;
            MetalBufferRef aliased = try_alias_mmap(tv.host_ptr, tv.byte_size);
            if (aliased.valid()) {
                tv.mtl_buf = aliased;
            } else {
                tv.mtl_buf = weight_arena_.alloc_copy(tv.host_ptr, tv.byte_size, 256);
            }
            tv.mtl_type = tv.type;
            tv.has_mtl_type = false;
            return tv.mtl_buf.valid();
        };
        auto up_vec = [&](const std::vector<float>& v) -> MetalBufferRef {
            if (v.empty()) return {};
            return weight_arena_.alloc_copy(v.data(), v.size() * sizeof(float), 256);
        };

        weights.mtl_output_norm = up_vec(weights.output_norm);
        bool ok = up_tv(weights.tok_embd) &&
                  (weights.tied_output ? (weights.output.mtl_buf = weights.tok_embd.mtl_buf, true) : up_tv(weights.output)) &&
                  (weights.output_norm.empty() || weights.mtl_output_norm.valid());
        evict_external_page_cache();

        for (int32_t il = 0; il < cfg.n_layers && ok; ++il) {
            auto& lw = weights.layers[static_cast<size_t>(il)];
            lw.mtl_attn_norm        = up_vec(lw.attn_norm);
            lw.mtl_attn_post_norm   = up_vec(lw.attn_post_norm);
            lw.mtl_attn_q_norm      = up_vec(lw.attn_q_norm);
            lw.mtl_attn_k_norm      = up_vec(lw.attn_k_norm);
            lw.mtl_ffn_norm         = up_vec(lw.ffn_norm);
            lw.mtl_ffn_post_norm    = up_vec(lw.ffn_post_norm);
            lw.mtl_attn_q_bias      = up_vec(lw.attn_q_bias);
            lw.mtl_attn_k_bias      = up_vec(lw.attn_k_bias);
            lw.mtl_attn_v_bias      = up_vec(lw.attn_v_bias);
            lw.mtl_attn_output_bias = up_vec(lw.attn_output_bias);
            lw.mtl_ffn_gate_bias    = up_vec(lw.ffn_gate_bias);
            lw.mtl_ffn_up_bias      = up_vec(lw.ffn_up_bias);
            lw.mtl_ffn_down_bias    = up_vec(lw.ffn_down_bias);
            if (il < static_cast<int32_t>(cfg.layer_rope_inv_freq.size()) &&
                !cfg.layer_rope_inv_freq[static_cast<size_t>(il)].empty()) {
                lw.mtl_rope_inv_freq = up_vec(cfg.layer_rope_inv_freq[static_cast<size_t>(il)]);
            }
            ok = ok && up_tv(lw.attn_q) && up_tv(lw.attn_k) && up_tv(lw.attn_v) &&
                 up_tv(lw.attn_output) && up_tv(lw.attn_gate) &&
                 up_tv(lw.ffn_gate) && up_tv(lw.ffn_up) && up_tv(lw.ffn_down);
            if ((il & 3) == 3) {
                evict_external_page_cache();
            }
        }
        evict_external_page_cache();
        if (!ok) {
            if (err) *err = "DenseGqaMetalBackend: failed to upload/alias model weights to Metal UMA";
            destroy();
            return false;
        }

        // Allocate scratch buffers (clamp >= DraftTree::kMaxNodes so forward_verify_tree never overflows)
        max_batch_ = std::clamp<int32_t>(cfg.max_batch, DraftTree::kMaxNodes, kMtlDenseMaxBatch);
        const size_t mb = static_cast<size_t>(max_batch_);
        const size_t dm = static_cast<size_t>(cfg.d_model);
        const size_t qd = static_cast<size_t>(cfg.q_dim());
        const size_t kd = static_cast<size_t>(cfg.kv_dim());
        const size_t fd = static_cast<size_t>(cfg.ffn_dim);
        const size_t vs = static_cast<size_t>(cfg.vocab_size);

        buf_tok_ids_      = scratch_arena_.alloc_zeroed(mb * sizeof(int32_t), 64);
        buf_node_pos_     = scratch_arena_.alloc_zeroed(DraftTree::kMaxNodes * sizeof(uint32_t), 64);
        buf_tree_mask_    = scratch_arena_.alloc_zeroed(DraftTree::kMaxNodes * sizeof(uint32_t), 64);
        buf_accept_nodes_ = scratch_arena_.alloc_zeroed(DraftTree::kMaxNodes * sizeof(uint32_t), 64);
        buf_argmax_out_   = scratch_arena_.alloc_zeroed(DraftTree::kMaxNodes * sizeof(uint32_t), 64);

        buf_x_        = scratch_arena_.alloc_zeroed(mb * dm * sizeof(float), 256);
        buf_norm_     = scratch_arena_.alloc_zeroed(mb * dm * sizeof(float), 256);
        buf_q_        = scratch_arena_.alloc_zeroed(mb * qd * sizeof(float), 256);
        buf_k_        = scratch_arena_.alloc_zeroed(mb * kd * sizeof(float), 256);
        buf_v_        = scratch_arena_.alloc_zeroed(mb * kd * sizeof(float), 256);
        buf_gate_     = cfg.has_attn_gate ? scratch_arena_.alloc_zeroed(mb * qd * sizeof(float), 256) : MetalBufferRef{};
        buf_attn_out_ = scratch_arena_.alloc_zeroed(mb * qd * sizeof(float), 256);
        buf_proj_     = scratch_arena_.alloc_zeroed(mb * dm * sizeof(float), 256);
        buf_ffn_gate_ = scratch_arena_.alloc_zeroed(mb * fd * sizeof(float), 256);
        buf_ffn_up_   = scratch_arena_.alloc_zeroed(mb * fd * sizeof(float), 256);
        buf_ffn_act_  = scratch_arena_.alloc_zeroed(mb * fd * sizeof(float), 256);
        buf_ffn_out_  = scratch_arena_.alloc_zeroed(mb * dm * sizeof(float), 256);
        buf_logits_   = scratch_arena_.alloc_zeroed(static_cast<size_t>(DraftTree::kMaxNodes) * vs * sizeof(float), 256);

        // Shared half-activation staging buffer for Neural Accelerator GEMMs
        const size_t max_k = std::max({dm, qd, fd});
        buf_gemm_xh_ = mtl_.alloc_buffer(std::max<size_t>(4ULL << 20, mb * max_k * sizeof(uint16_t)), 256);

        // LeanAttention Stream-K split-sequence partial buffers
        constexpr uint32_t kMaxLeanSplits = 16u;
        const size_t max_tasks = static_cast<size_t>(DraftTree::kMaxNodes) * static_cast<size_t>(cfg.n_heads);
        buf_lean_m_ = scratch_arena_.alloc_zeroed(max_tasks * kMaxLeanSplits * sizeof(float), 256);
        buf_lean_l_ = scratch_arena_.alloc_zeroed(max_tasks * kMaxLeanSplits * sizeof(float), 256);
        buf_lean_o_ = scratch_arena_.alloc_zeroed(max_tasks * kMaxLeanSplits * static_cast<size_t>(cfg.head_dim) * sizeof(float), 256);
        buf_lean_tc_ = scratch_arena_.alloc_zeroed(max_tasks * sizeof(uint32_t), 256);

        // K8V3 prefill staging buffers (allocated only when kv_k8v3_ active)
        if (kv_k8v3_) {
            const size_t chunk_cap = 512ULL;
            buf_q_half_ = scratch_arena_.alloc_zeroed(mb * qd * sizeof(uint16_t), 256);
            buf_k_half_ = scratch_arena_.alloc_zeroed(chunk_cap * kd * sizeof(uint16_t), 256);
            buf_v_rot_  = scratch_arena_.alloc_zeroed(chunk_cap * kd * sizeof(uint16_t), 256);
            buf_k8_m_   = scratch_arena_.alloc_zeroed(mb * static_cast<size_t>(cfg.n_heads) * sizeof(float), 256);
            buf_k8_l_   = scratch_arena_.alloc_zeroed(mb * static_cast<size_t>(cfg.n_heads) * sizeof(float), 256);
            buf_k8_o_   = scratch_arena_.alloc_zeroed(mb * qd * sizeof(float), 256);
        }

        // Allocate per-layer KV cache (FP16, F32, or K8V3)
        kv_layers_.resize(static_cast<size_t>(cfg.n_layers));
        const uint64_t blks32 = static_cast<uint64_t>(cfg.head_dim) / 32ULL;
        const size_t k_slot_bytes = kv_k8v3_
            ? static_cast<size_t>(9ULL * blks32 * sizeof(uint32_t))
            : static_cast<size_t>(cfg.head_dim) * (kv_fp16_ ? sizeof(uint16_t) : sizeof(float));
        const size_t v_slot_bytes = kv_k8v3_
            ? static_cast<size_t>((1ULL + 3ULL * blks32) * sizeof(uint32_t))
            : static_cast<size_t>(cfg.head_dim) * (kv_fp16_ ? sizeof(uint16_t) : sizeof(float));
        const size_t k_row_bytes = static_cast<size_t>(cfg.n_kv_heads) * k_slot_bytes;
        const size_t v_row_bytes = static_cast<size_t>(cfg.n_kv_heads) * v_slot_bytes;
        const size_t ver_cap     = static_cast<size_t>(std::max<int32_t>(max_batch_, DraftTree::kMaxNodes));

        for (int32_t il = 0; il < cfg.n_layers; ++il) {
            auto& kv = kv_layers_[static_cast<size_t>(il)];
            kv.kv_cap      = cfg.kv_capacity(il);
            kv.k_row_bytes = k_row_bytes;
            kv.v_row_bytes = v_row_bytes;
            kv.k_cache     = mtl_.alloc_buffer(static_cast<size_t>(kv.kv_cap) * k_row_bytes, kDarwinPageSize);
            kv.v_cache     = mtl_.alloc_buffer(static_cast<size_t>(kv.kv_cap) * v_row_bytes, kDarwinPageSize);
            kv.k_verify    = mtl_.alloc_buffer(ver_cap * k_row_bytes, kDarwinPageSize);
            kv.v_verify    = mtl_.alloc_buffer(ver_cap * v_row_bytes, kDarwinPageSize);
            if (!kv.k_cache.valid() || !kv.v_cache.valid() || !kv.k_verify.valid() || !kv.v_verify.valid()) {
                if (err) *err = "DenseGqaMetalBackend: KV cache allocation failed at layer " + std::to_string(il);
                destroy();
                return false;
            }
            std::memset(kv.k_cache.host_ptr, 0, kv.k_cache.size);
            std::memset(kv.v_cache.host_ptr, 0, kv.v_cache.size);
        }

        // Prefix cache snapshot slots
        if (opts.prefix_cache_slots > 0) {
            prefix_slots_.resize(static_cast<size_t>(opts.prefix_cache_slots));
        }

        initialized_ = true;
        return true;
    }

    void destroy() override {
        if (mtl_.is_initialized()) {
            mtl_.wait_idle();
            for (auto& kv : kv_layers_) {
                mtl_.free_buffer(kv.k_cache);
                mtl_.free_buffer(kv.v_cache);
                mtl_.free_buffer(kv.k_verify);
                mtl_.free_buffer(kv.v_verify);
            }
            if (buf_gemm_xh_.valid()) mtl_.free_buffer(buf_gemm_xh_);
            for (auto& mf : mmap_files_) mtl_.free_buffer(mf);
            mmap_files_.clear();
            scratch_arena_.destroy();
            weight_arena_.destroy();

            auto dp = [&](MetalComputePipeline& p) { mtl_.destroy_pipeline(p); };
            dp(mp_rmsnorm_); dp(mp_qk_norm_rope_); dp(mp_rope_table_); dp(mp_act_glu_);
            dp(mp_elem_); dp(mp_kv_scatter_); dp(mp_argmax_); dp(mp_embed_lookup_);
            dp(mp_sigmoid_mul_); dp(mp_bias_add_);
            dp(mp_attn_); dp(mp_flash_attn_); dp(mp_lean_attn_streamk_); dp(mp_lean_attn_merge_);
            dp(mp_flash_d64_); dp(mp_flash_d128_); dp(mp_flash_d256_); dp(mp_flash_d512_);
            dp(mp_k8v3_encode_); dp(mp_k8v3_commit_); dp(mp_k8v3_streamk_); dp(mp_k8v3_decode_half_);
            dp(mp_tq_o_unrotate_);
            dp(mp_k8v3_flash_d64_); dp(mp_k8v3_flash_d128_); dp(mp_k8v3_flash_d256_); dp(mp_k8v3_flash_d512_);
            dp(mp_gemv_f32_); dp(mp_gemv_f16_); dp(mp_gemv_bf16_);
            dp(mp_gemv_q4_0_); dp(mp_gemv_q5_0_); dp(mp_gemv_q5_1_); dp(mp_gemv_q8_0_);
            dp(mp_gemv_q2_k_); dp(mp_gemv_q4_k_); dp(mp_gemv_q4_k_4r_b1_); dp(mp_gemv_q5_k_); dp(mp_gemv_q6_k_);
            dp(mp_cast_f32_to_f16_); dp(mp_gemm_f16_64x64_);
            dp(mp_gemm_q4_0_sg_); dp(mp_gemm_q4_0_16x64_h_); dp(mp_gemm_q4_0_32x64_h_);
            dp(mp_gemm_q4_0_64x64_h_); dp(mp_gemm_q4_0_128x64_h_);
            dp(mp_gemm_q4_k_sg_); dp(mp_gemm_q4_k_16x64_h_); dp(mp_gemm_q4_k_32x64_h_);
            dp(mp_gemm_q4_k_64x64_h_); dp(mp_gemm_q4_k_128x64_h_);
            dp(mp_gemm_q5_k_64x64_h_);
            dp(mp_gemm_q6_k_sg_); dp(mp_gemm_q6_k_16x64_h_); dp(mp_gemm_q6_k_32x64_h_);
            dp(mp_gemm_q6_k_64x64_h_); dp(mp_gemm_q6_k_128x64_h_);
            mtl_.destroy();
        }
        kv_layers_.clear();
        prefix_slots_.clear();
        buf_gemm_xh_ = {};
        if (weights_) {
            weights_->mtl_output_norm = {};
            weights_->tok_embd.mtl_buf = {};
            weights_->output.mtl_buf = {};
            for (auto& lw : weights_->layers) {
                lw.mtl_attn_norm = lw.mtl_attn_post_norm = lw.mtl_attn_q_norm = lw.mtl_attn_k_norm = {};
                lw.mtl_ffn_norm = lw.mtl_ffn_post_norm = {};
                lw.mtl_attn_q_bias = lw.mtl_attn_k_bias = lw.mtl_attn_v_bias = lw.mtl_attn_output_bias = {};
                lw.mtl_ffn_gate_bias = lw.mtl_ffn_up_bias = lw.mtl_ffn_down_bias = lw.mtl_rope_inv_freq = {};
                lw.attn_q.mtl_buf = lw.attn_k.mtl_buf = lw.attn_v.mtl_buf = lw.attn_output.mtl_buf = {};
                lw.attn_gate.mtl_buf = lw.ffn_gate.mtl_buf = lw.ffn_up.mtl_buf = lw.ffn_down.mtl_buf = {};
            }
        }
        weights_     = nullptr;
        initialized_ = false;
        kv_fp16_     = false;
        kv_k8v3_     = false;
    }

    void reset_kv() override {
        if (!initialized_) return;
        for (auto& kv : kv_layers_) {
            if (kv.k_cache.valid()) std::memset(kv.k_cache.host_ptr, 0, kv.k_cache.size);
            if (kv.v_cache.valid()) std::memset(kv.v_cache.host_ptr, 0, kv.v_cache.size);
        }
        if (buf_lean_tc_.valid()) std::memset(buf_lean_tc_.host_ptr, 0, buf_lean_tc_.size);
    }

    bool prefill(const int32_t* tokens,
                 int32_t n_tokens,
                 int32_t start_pos,
                 float* out_logits,
                 bool compute_logits) override {
        if (!initialized_ || !tokens || n_tokens <= 0) return false;
        int32_t done = 0;
        while (done < n_tokens) {
            const int32_t chunk = std::min<int32_t>(max_batch_, n_tokens - done);
            const bool is_last  = (done + chunk == n_tokens);
            const bool want_log = compute_logits && is_last;
            if (!run_forward(tokens + done, chunk, start_pos + done, nullptr, want_log, false, out_logits, nullptr)) {
                return false;
            }
            done += chunk;
        }
        return true;
    }

    bool prefill_embeds(const float* embeds,
                        int32_t n_tokens,
                        int32_t start_pos,
                        float* out_logits,
                        bool compute_logits) override {
        if (!initialized_ || !embeds || n_tokens <= 0) return false;
        const size_t D = static_cast<size_t>(weights_->cfg.d_model);
        int32_t done = 0;
        while (done < n_tokens) {
            const int32_t chunk = std::min<int32_t>(max_batch_, n_tokens - done);
            const bool is_last  = (done + chunk == n_tokens);
            const bool want_log = compute_logits && is_last;
            if (!run_forward(nullptr, chunk, start_pos + done, nullptr, want_log, false,
                             out_logits, nullptr, embeds + static_cast<size_t>(done) * D)) {
                return false;
            }
            done += chunk;
        }
        return true;
    }

    int32_t forward_single(int32_t token_id,
                           int32_t pos,
                           float* out_logits,
                           bool compute_logits) override {
        if (!initialized_) return -1;
        int32_t argmax_tok = -1;
        if (!run_forward(&token_id, 1, pos, nullptr, compute_logits, false, out_logits, &argmax_tok)) {
            return -1;
        }
        return argmax_tok;
    }

    bool forward_verify_tree(const DraftTree& tree,
                             int32_t start_pos,
                             bool compute_logits,
                             std::vector<float>& out_verify_logits,
                             int32_t* out_verify_argmax) override {
        if (!initialized_ || tree.num_nodes <= 0 || tree.num_nodes > DraftTree::kMaxNodes) return false;
        const size_t vs = static_cast<size_t>(weights_->cfg.vocab_size);
        if (compute_logits) {
            out_verify_logits.resize(static_cast<size_t>(tree.num_nodes) * vs);
        }
        if (!run_forward(tree.token_ids, tree.num_nodes, start_pos, &tree, compute_logits, true,
                         compute_logits ? out_verify_logits.data() : nullptr, out_verify_argmax)) {
            return false;
        }
        return true;
    }

    bool commit_verify_path(const int32_t* accept_nodes,
                            int32_t n_accept,
                            int32_t start_pos) override {
        if (!initialized_ || !accept_nodes || n_accept <= 0 || n_accept > DraftTree::kMaxNodes) return false;
        const DenseGqaConfig& cfg = weights_->cfg;
        if (kv_k8v3_) {
            uint32_t* np = static_cast<uint32_t*>(buf_accept_nodes_.host_ptr);
            for (int32_t i = 0; i < n_accept; ++i) np[i] = static_cast<uint32_t>(accept_nodes[i]);

            void* cb  = mtl_.begin_step_command_buffer();
            void* enc = mtl_.begin_compute_encoder(cb);
            const uint32_t blks    = static_cast<uint32_t>(cfg.head_dim) >> 5u;
            const uint32_t kRowW   = static_cast<uint32_t>(cfg.n_kv_heads) * (9u * blks);
            const uint32_t vRowW   = static_cast<uint32_t>(cfg.n_kv_heads) * (1u + 3u * blks);
            const uint32_t max_tot = static_cast<uint32_t>(n_accept) * std::max(kRowW, vRowW);
            for (int32_t il = 0; il < cfg.n_layers; ++il) {
                auto& kv = kv_layers_[static_cast<size_t>(il)];
                const uint32_t swa = (cfg.is_swa_layer[static_cast<size_t>(il)] && cfg.sliding_window > 0)
                    ? static_cast<uint32_t>(cfg.sliding_window) : 0u;
                TqCommitPc pc{static_cast<uint32_t>(cfg.n_kv_heads), static_cast<uint32_t>(cfg.head_dim),
                              static_cast<uint32_t>(n_accept), static_cast<uint32_t>(start_pos), swa, 1u, 0u, 0u};
                mtl_.encoder_set_pipeline(enc, mp_k8v3_commit_);
                mtl_.encoder_set_bytes(enc, &pc, sizeof(pc), 0, cb);
                mtl_.encoder_set_buffer(enc, &kv.k_verify, 0, 1);
                mtl_.encoder_set_buffer(enc, &kv.v_verify, 0, 2);
                mtl_.encoder_set_buffer(enc, &kv.k_cache,  0, 3);
                mtl_.encoder_set_buffer(enc, &kv.v_cache,  0, 4);
                mtl_.encoder_set_buffer(enc, &buf_accept_nodes_, 0, 5);
                mtl_.encoder_dispatch_threads(enc, max_tot, 1u, 1u, 256u, 1u, 1u);
            }
            mtl_.end_encoder(enc);
            mtl_.commit_and_wait(cb);
            return true;
        }

        // FP16 / F32 UMA KV caches: direct host memcpy with zero empty command buffer overhead
        for (int32_t il = 0; il < cfg.n_layers; ++il) {
            auto& kv = kv_layers_[static_cast<size_t>(il)];
            const uint32_t swa = (cfg.is_swa_layer[static_cast<size_t>(il)] && cfg.sliding_window > 0)
                ? static_cast<uint32_t>(cfg.sliding_window) : 0u;
            for (int32_t i = 0; i < n_accept; ++i) {
                const uint32_t src_tok = static_cast<uint32_t>(accept_nodes[i]);
                const uint32_t dst_pos = static_cast<uint32_t>(start_pos + i);
                const uint32_t dst_row = (swa > 0u) ? (dst_pos % swa) : dst_pos;
                std::memcpy(static_cast<uint8_t*>(kv.k_cache.host_ptr) + static_cast<size_t>(dst_row) * kv.k_row_bytes,
                            static_cast<const uint8_t*>(kv.k_verify.host_ptr) + static_cast<size_t>(src_tok) * kv.k_row_bytes,
                            kv.k_row_bytes);
                std::memcpy(static_cast<uint8_t*>(kv.v_cache.host_ptr) + static_cast<size_t>(dst_row) * kv.v_row_bytes,
                            static_cast<const uint8_t*>(kv.v_verify.host_ptr) + static_cast<size_t>(src_tok) * kv.v_row_bytes,
                            kv.v_row_bytes);
            }
        }
        return true;
    }

    bool save_prefix_slot(int32_t slot_idx, int32_t seq_len) override {
        if (!initialized_ || slot_idx < 0 || slot_idx >= static_cast<int32_t>(prefix_slots_.size()) || seq_len <= 0) {
            return false;
        }
        auto& slot = prefix_slots_[static_cast<size_t>(slot_idx)];
        slot.k_snap.resize(kv_layers_.size());
        slot.v_snap.resize(kv_layers_.size());
        for (size_t il = 0; il < kv_layers_.size(); ++il) {
            const auto& kv = kv_layers_[il];
            const size_t rows = static_cast<size_t>(std::min<int32_t>(seq_len, kv.kv_cap));
            const size_t kb   = rows * kv.k_row_bytes;
            const size_t vb   = rows * kv.v_row_bytes;
            slot.k_snap[il].resize(kb);
            slot.v_snap[il].resize(vb);
            std::memcpy(slot.k_snap[il].data(), kv.k_cache.host_ptr, kb);
            std::memcpy(slot.v_snap[il].data(), kv.v_cache.host_ptr, vb);
        }
        slot.seq_len = seq_len;
        return true;
    }

    bool restore_prefix_slot(int32_t slot_idx, int32_t seq_len) override {
        if (!initialized_ || slot_idx < 0 || slot_idx >= static_cast<int32_t>(prefix_slots_.size()) || seq_len <= 0) {
            return false;
        }
        const auto& slot = prefix_slots_[static_cast<size_t>(slot_idx)];
        if (slot.seq_len < seq_len || slot.k_snap.size() != kv_layers_.size()) return false;
        // Refuse partial prefix restore when any SWA ring buffer has already wrapped (would expose future tokens).
        for (size_t il = 0; il < kv_layers_.size(); ++il) {
            const auto& kv = kv_layers_[il];
            if (kv.kv_cap < weights_->cfg.max_seq_len && slot.seq_len > kv.kv_cap && seq_len != slot.seq_len) {
                return false;
            }
        }
        for (size_t il = 0; il < kv_layers_.size(); ++il) {
            auto& kv = kv_layers_[il];
            const size_t rows = static_cast<size_t>(std::min<int32_t>(seq_len, kv.kv_cap));
            const size_t kb   = rows * kv.k_row_bytes;
            const size_t vb   = rows * kv.v_row_bytes;
            if (kb > slot.k_snap[il].size() || vb > slot.v_snap[il].size()) return false;
            std::memcpy(kv.k_cache.host_ptr, slot.k_snap[il].data(), kb);
            std::memcpy(kv.v_cache.host_ptr, slot.v_snap[il].data(), vb);
        }
        return true;
    }

    DenseGqaKvMemoryStats kv_memory_stats() const noexcept override {
        DenseGqaKvMemoryStats st{};
        if (!weights_) return st;
        const DenseGqaConfig& cfg = weights_->cfg;
        st.sliding_window = cfg.sliding_window;
        st.max_seq_len    = cfg.max_seq_len;
        st.kv_fp16        = kv_fp16_;
        st.kv_int8        = false;
        st.kv_k8v3        = kv_k8v3_;
        for (int32_t il = 0; il < cfg.n_layers && il < static_cast<int32_t>(kv_layers_.size()); ++il) {
            const uint64_t naive = 2ULL * static_cast<uint64_t>(cfg.max_seq_len) *
                                   static_cast<uint64_t>(cfg.kv_dim()) * sizeof(float);
            st.naive_full_ctx_fp32_bytes += naive;
            if (cfg.is_swa_layer[static_cast<size_t>(il)] && cfg.sliding_window > 0) ++st.swa_layers;
            else ++st.global_layers;
            const auto& kv = kv_layers_[static_cast<size_t>(il)];
            st.actual_kv_bytes += static_cast<uint64_t>(kv.kv_cap) * (kv.k_row_bytes + kv.v_row_bytes);
        }
        return st;
    }

    const char* backend_name() const noexcept override {
        return kv_k8v3_ ? "Metal4(K8V3)" : (kv_fp16_ ? "Metal4(FP16)" : "Metal4(F32)");
    }

private:
    struct LayerKvMtl {
        int32_t        kv_cap      = 0;
        size_t         k_row_bytes = 0;
        size_t         v_row_bytes = 0;
        MetalBufferRef k_cache{};
        MetalBufferRef v_cache{};
        MetalBufferRef k_verify{};
        MetalBufferRef v_verify{};
    };

    struct PrefixSlotMtl {
        int32_t                          seq_len = 0;
        std::vector<std::vector<uint8_t>> k_snap;
        std::vector<std::vector<uint8_t>> v_snap;
    };

    void dispatch_gemv_or_gemm(void* enc, void* cb,
                               const DenseGqaTensorView& w,
                               const MetalBufferRef& x,
                               const MetalBufferRef& y,
                               int32_t batch,
                               uint32_t flags = 0u) {
        const uint32_t uk = w.in_dim();
        const uint32_t un = w.out_dim();
        const GgmlType t  = w.mtl_dispatch_type();
        GemvPc pc{uk, un, static_cast<uint32_t>(batch), flags};

        const bool can_halfx = mp_cast_f32_to_f16_.valid() && buf_gemm_xh_.valid() &&
                               static_cast<size_t>(batch) * uk * sizeof(uint16_t) <= buf_gemm_xh_.size;
        auto cast_xh = [&]() {
            mtl_.encoder_set_pipeline(enc, mp_cast_f32_to_f16_);
            mtl_.encoder_set_bytes(enc, &pc, sizeof(pc), 0, cb);
            mtl_.encoder_set_buffer(enc, &x, 0, 1);
            mtl_.encoder_set_buffer(enc, &buf_gemm_xh_, 0, 2);
            const uint32_t total4 = (static_cast<uint32_t>(batch) * uk + 3u) / 4u;
            mtl_.encoder_dispatch_threadgroups(enc, (total4 + 255u) / 256u, 1u, 1u, 256u, 1u, 1u);
            mtl_.encoder_memory_barrier(enc);
        };
        auto run_gemm = [&](const MetalComputePipeline& p, uint32_t bm, bool use_halfx) {
            if (use_halfx) cast_xh();
            mtl_.encoder_set_pipeline(enc, p);
            mtl_.encoder_set_bytes(enc, &pc, sizeof(pc), 0, cb);
            mtl_.encoder_set_buffer(enc, &w.mtl_buf, 0, 1);
            mtl_.encoder_set_buffer(enc, use_halfx ? &buf_gemm_xh_ : &x, 0, 2);
            mtl_.encoder_set_buffer(enc, &y, 0, 3);
            mtl_.encoder_dispatch_threadgroups(enc, (un + 63u) / 64u, (static_cast<uint32_t>(batch) + bm - 1u) / bm, 1u, 128u, 1u, 1u);
        };

        // Metal 4 Neural Accelerator batched prefill GEMMs (14.2-16.9 TF/s on M6!)
        // 128x64_h wins HUGE on large-K/N FFN matrices (32768->5120: 14.17 vs 7.27 TF/s = 1.95x; 5120->32768: 16.86 TF/s!)
        // while 64x64_h wins on square projections (5120->5120: 14.26 vs 12.64 TF/s).
        if (t == GgmlType::Q4_K && (uk % 256u) == 0u && batch >= 8) {
            if (can_halfx && batch >= 128 && (uk >= 8192u || un >= 8192u) && mp_gemm_q4_k_128x64_h_.valid()) { run_gemm(mp_gemm_q4_k_128x64_h_, 128u, true); return; }
            if (can_halfx && batch >= 48 && mp_gemm_q4_k_64x64_h_.valid())  { run_gemm(mp_gemm_q4_k_64x64_h_,  64u, true); return; }
            if (can_halfx && batch >= 20 && mp_gemm_q4_k_32x64_h_.valid())  { run_gemm(mp_gemm_q4_k_32x64_h_,  32u, true); return; }
            if (can_halfx && mp_gemm_q4_k_16x64_h_.valid())                 { run_gemm(mp_gemm_q4_k_16x64_h_,  16u, true); return; }
            if (batch >= 16 && mp_gemm_q4_k_sg_.valid()) {
                mtl_.encoder_set_pipeline(enc, mp_gemm_q4_k_sg_);
                mtl_.encoder_set_bytes(enc, &pc, sizeof(pc), 0, cb);
                mtl_.encoder_set_buffer(enc, &w.mtl_buf, 0, 1);
                mtl_.encoder_set_buffer(enc, &x, 0, 2);
                mtl_.encoder_set_buffer(enc, &y, 0, 3);
                mtl_.encoder_dispatch_threadgroups(enc, (un + 31u) / 32u, (static_cast<uint32_t>(batch) + 31u) / 32u, 1u, 128u, 1u, 1u);
                return;
            }
        }
        if (t == GgmlType::Q6_K && (uk % 256u) == 0u && batch >= 8) {
            if (can_halfx && batch >= 128 && mp_gemm_q6_k_128x64_h_.valid()) { run_gemm(mp_gemm_q6_k_128x64_h_, 128u, true); return; }
            if (can_halfx && batch >= 48  && mp_gemm_q6_k_64x64_h_.valid())  { run_gemm(mp_gemm_q6_k_64x64_h_,  64u, true); return; }
            if (can_halfx && batch >= 20  && mp_gemm_q6_k_32x64_h_.valid())  { run_gemm(mp_gemm_q6_k_32x64_h_,  32u, true); return; }
            if (can_halfx && mp_gemm_q6_k_16x64_h_.valid())                  { run_gemm(mp_gemm_q6_k_16x64_h_,  16u, true); return; }
            if (batch >= 16 && mp_gemm_q6_k_sg_.valid()) {
                mtl_.encoder_set_pipeline(enc, mp_gemm_q6_k_sg_);
                mtl_.encoder_set_bytes(enc, &pc, sizeof(pc), 0, cb);
                mtl_.encoder_set_buffer(enc, &w.mtl_buf, 0, 1);
                mtl_.encoder_set_buffer(enc, &x, 0, 2);
                mtl_.encoder_set_buffer(enc, &y, 0, 3);
                mtl_.encoder_dispatch_threadgroups(enc, (un + 31u) / 32u, (static_cast<uint32_t>(batch) + 31u) / 32u, 1u, 128u, 1u, 1u);
                return;
            }
        }
        if (t == GgmlType::Q5_K && (uk % 256u) == 0u && batch >= 32 && can_halfx && mp_gemm_q5_k_64x64_h_.valid()) {
            run_gemm(mp_gemm_q5_k_64x64_h_, 64u, true);
            return;
        }
        if (t == GgmlType::Q4_0 && (uk % 32u) == 0u && batch >= 8) {
            if (can_halfx && batch >= 128 && mp_gemm_q4_0_128x64_h_.valid()) { run_gemm(mp_gemm_q4_0_128x64_h_, 128u, true); return; }
            if (can_halfx && batch >= 48  && mp_gemm_q4_0_64x64_h_.valid())  { run_gemm(mp_gemm_q4_0_64x64_h_,  64u, true); return; }
            if (can_halfx && batch >= 20  && mp_gemm_q4_0_32x64_h_.valid())  { run_gemm(mp_gemm_q4_0_32x64_h_,  32u, true); return; }
            if (can_halfx && mp_gemm_q4_0_16x64_h_.valid())                  { run_gemm(mp_gemm_q4_0_16x64_h_,  16u, true); return; }
            if (batch >= 16 && mp_gemm_q4_0_sg_.valid()) {
                mtl_.encoder_set_pipeline(enc, mp_gemm_q4_0_sg_);
                mtl_.encoder_set_bytes(enc, &pc, sizeof(pc), 0, cb);
                mtl_.encoder_set_buffer(enc, &w.mtl_buf, 0, 1);
                mtl_.encoder_set_buffer(enc, &x, 0, 2);
                mtl_.encoder_set_buffer(enc, &y, 0, 3);
                mtl_.encoder_dispatch_threadgroups(enc, (un + 31u) / 32u, (static_cast<uint32_t>(batch) + 31u) / 32u, 1u, 128u, 1u, 1u);
                return;
            }
        }
        if (t == GgmlType::F16 && batch >= 16 && mp_gemm_f16_64x64_.valid()) {
            run_gemm(mp_gemm_f16_64x64_, 64u, false);
            return;
        }

        // Fast 4-row/simdgroup Q4_K GEMV for B=1 mid-size projections (e.g. 5120->5120: 132.6 GB/s = 1.66x!)
        if (t == GgmlType::Q4_K && batch == 1 && (uk % 256u) == 0u && uk >= 2048u && uk <= 8192u &&
            un <= 8192u && mp_gemv_q4_k_4r_b1_.valid()) {
            mtl_.encoder_set_pipeline(enc, mp_gemv_q4_k_4r_b1_);
            mtl_.encoder_set_bytes(enc, &pc, sizeof(pc), 0, cb);
            mtl_.encoder_set_buffer(enc, &w.mtl_buf, 0, 1);
            mtl_.encoder_set_buffer(enc, &x, 0, 2);
            mtl_.encoder_set_buffer(enc, &y, 0, 3);
            const uint32_t n_wg = (un + 15u) / 16u;
            mtl_.encoder_dispatch_threadgroups(enc, std::min<uint32_t>(n_wg, 32768u), (n_wg + 32767u) / 32768u, 1u, 128u, 1u, 1u);
            return;
        }

        // Standard GEMV fallback (B=1..8 chunked)
        const MetalComputePipeline* pipe = nullptr;
        bool has_xds = false;
        uint32_t rows_per_tg = 4u;
        bool use_2d = false;
        switch (t) {
            case GgmlType::F32:  pipe = &mp_gemv_f32_;  rows_per_tg = 2u;  break;
            case GgmlType::F16:  pipe = &mp_gemv_f16_;  rows_per_tg = 16u; use_2d = true; break;
            case GgmlType::BF16: pipe = &mp_gemv_bf16_; rows_per_tg = 4u;  break;
            case GgmlType::Q4_0: pipe = &mp_gemv_q4_0_; rows_per_tg = 16u; use_2d = true; break;
            case GgmlType::Q5_0: pipe = &mp_gemv_q5_0_; rows_per_tg = 16u; use_2d = true; break;
            case GgmlType::Q5_1: pipe = &mp_gemv_q5_1_; rows_per_tg = 4u;  use_2d = true; break;
            case GgmlType::Q8_0: pipe = &mp_gemv_q8_0_; rows_per_tg = 4u;  has_xds = true; break;
            case GgmlType::Q2_K: pipe = &mp_gemv_q2_k_; rows_per_tg = 4u;  has_xds = true; break;
            case GgmlType::Q4_K: pipe = &mp_gemv_q4_k_; rows_per_tg = 4u;  has_xds = true; use_2d = true; break;
            case GgmlType::Q5_K: pipe = &mp_gemv_q5_k_; rows_per_tg = 4u;  has_xds = true; use_2d = true; break;
            case GgmlType::Q6_K: pipe = &mp_gemv_q6_k_; rows_per_tg = 4u;  has_xds = true; use_2d = true; break;
            default: return;
        }
        if (!pipe || !pipe->valid()) return;

        int32_t done = 0;
        while (done < batch) {
            const int32_t cur = std::min<int32_t>(8, batch - done);
            GemvPc sub{uk, un, static_cast<uint32_t>(cur), flags};
            const size_t x_off = static_cast<size_t>(done) * uk * sizeof(float);
            const size_t y_off = static_cast<size_t>(done) * un * sizeof(float);
            mtl_.encoder_set_pipeline(enc, *pipe);
            mtl_.encoder_set_bytes(enc, &sub, sizeof(sub), 0, cb);
            mtl_.encoder_set_buffer(enc, &w.mtl_buf, 0, 1);
            mtl_.encoder_set_buffer(enc, &x, x_off, 2);
            if (has_xds) {
                mtl_.encoder_set_buffer(enc, nullptr, 0, 3);
                mtl_.encoder_set_buffer(enc, &y, y_off, 4);
            } else {
                mtl_.encoder_set_buffer(enc, &y, y_off, 3);
            }
            const uint32_t n_wg = (un + rows_per_tg - 1u) / rows_per_tg;
            const uint32_t gx   = use_2d ? std::min<uint32_t>(n_wg, 32768u) : n_wg;
            const uint32_t gy   = use_2d ? ((n_wg + 32767u) / 32768u) : 1u;
            const uint32_t gz   = (t == GgmlType::Q4_0 || t == GgmlType::Q5_0) ? static_cast<uint32_t>(cur) : 1u;
            const uint32_t tx   = (t == GgmlType::F32) ? 64u : 128u;
            mtl_.encoder_dispatch_threadgroups(enc, gx, gy, gz, tx, 1u, 1u);
            done += cur;
        }
    }

    void rmsnorm(void* enc, void* cb, const MetalBufferRef& x, const MetalBufferRef* w,
                 const MetalBufferRef& y, uint32_t dim, uint32_t batch, float eps) {
        DenseOpsPc pc{dim, batch, 0u, 0u, (w && w->valid()) ? 1u : 0u, 0u, eps, 1.0f};
        mtl_.encoder_set_pipeline(enc, mp_rmsnorm_);
        mtl_.encoder_set_bytes(enc, &pc, sizeof(pc), 0, cb);
        mtl_.encoder_set_buffer(enc, &x, 0, 1);
        mtl_.encoder_set_buffer(enc, w, 0, 2);
        mtl_.encoder_set_buffer(enc, &y, 0, 3);
        mtl_.encoder_dispatch_threadgroups(enc, batch, 1u, 1u, 256u, 1u, 1u);
    }

    void bias_add(void* enc, void* cb, const MetalBufferRef& x, const MetalBufferRef& b, uint32_t dim, uint32_t batch) {
        if (!b.valid() || !mp_bias_add_.valid()) return;
        DenseOpsPc pc{dim, batch, 0u, 0u, 0u, 0u, 0.0f, 0.0f};
        mtl_.encoder_set_pipeline(enc, mp_bias_add_);
        mtl_.encoder_set_bytes(enc, &pc, sizeof(pc), 0, cb);
        mtl_.encoder_set_buffer(enc, &x, 0, 1);
        mtl_.encoder_set_buffer(enc, &b, 0, 2);
        mtl_.encoder_dispatch_threads(enc, dim * batch, 1u, 1u, 256u, 1u, 1u);
    }

    void elem_add(void* enc, void* cb, const MetalBufferRef& a, const MetalBufferRef& b, const MetalBufferRef& c, uint32_t n) {
        DenseOpsPc pc{n, 0u, 0u, 0u, 0u, 0u, 0.0f, 0.0f};
        mtl_.encoder_set_pipeline(enc, mp_elem_);
        mtl_.encoder_set_bytes(enc, &pc, sizeof(pc), 0, cb);
        mtl_.encoder_set_buffer(enc, &a, 0, 1);
        mtl_.encoder_set_buffer(enc, &b, 0, 2);
        mtl_.encoder_set_buffer(enc, &c, 0, 3);
        mtl_.encoder_dispatch_threads(enc, n, 1u, 1u, 256u, 1u, 1u);
    }

    void elem_scale_softcap(void* enc, void* cb, const MetalBufferRef& a, uint32_t n, float scale, float softcap) {
        if (scale != 1.0f) {
            DenseOpsPc pc{n, 0u, 0u, 0u, 0u, 1u, scale, 0.0f};
            mtl_.encoder_set_pipeline(enc, mp_elem_);
            mtl_.encoder_set_bytes(enc, &pc, sizeof(pc), 0, cb);
            mtl_.encoder_set_buffer(enc, &a, 0, 1);
            mtl_.encoder_set_buffer(enc, nullptr, 0, 2);
            mtl_.encoder_set_buffer(enc, &a, 0, 3);
            mtl_.encoder_dispatch_threads(enc, n, 1u, 1u, 256u, 1u, 1u);
            mtl_.encoder_memory_barrier(enc);
        }
        if (softcap > 0.0f) {
            DenseOpsPc pc{n, 0u, 0u, 0u, 0u, 2u, softcap, 0.0f};
            mtl_.encoder_set_pipeline(enc, mp_elem_);
            mtl_.encoder_set_bytes(enc, &pc, sizeof(pc), 0, cb);
            mtl_.encoder_set_buffer(enc, &a, 0, 1);
            mtl_.encoder_set_buffer(enc, nullptr, 0, 2);
            mtl_.encoder_set_buffer(enc, &a, 0, 3);
            mtl_.encoder_dispatch_threads(enc, n, 1u, 1u, 256u, 1u, 1u);
        }
    }

    bool run_forward(const int32_t* tokens,
                     int32_t batch,
                     int32_t start_pos,
                     const DraftTree* tree,
                     bool compute_logits,
                     bool is_verify,
                     float* out_logits,
                     int32_t* out_argmax,
                     const float* custom_embeds = nullptr) {
        const DenseGqaConfig& cfg = weights_->cfg;
        const uint32_t uB  = static_cast<uint32_t>(batch);
        const uint32_t uD  = static_cast<uint32_t>(cfg.d_model);
        const uint32_t uH  = static_cast<uint32_t>(cfg.n_heads);
        const uint32_t uKv = static_cast<uint32_t>(cfg.n_kv_heads);
        const uint32_t uHd = static_cast<uint32_t>(cfg.head_dim);
        const uint32_t uQ  = static_cast<uint32_t>(cfg.q_dim());
        const uint32_t uK  = static_cast<uint32_t>(cfg.kv_dim());
        const uint32_t uF  = static_cast<uint32_t>(cfg.ffn_dim);
        const float attn_scale = 1.0f / std::sqrt(static_cast<float>(cfg.head_dim));
        const bool is_neox = (cfg.rope_type == DenseGqaRopeType::Neox);

        if (custom_embeds) {
            std::memcpy(buf_x_.host_ptr, custom_embeds, static_cast<size_t>(batch) * static_cast<size_t>(uD) * sizeof(float));
        } else {
            std::memcpy(buf_tok_ids_.host_ptr, tokens, static_cast<size_t>(batch) * sizeof(int32_t));
        }
        if (is_verify && tree) {
            uint32_t* np = static_cast<uint32_t*>(buf_node_pos_.host_ptr);
            uint32_t* tm = static_cast<uint32_t*>(buf_tree_mask_.host_ptr);
            for (int32_t i = 0; i < batch; ++i) {
                np[i] = static_cast<uint32_t>(start_pos + tree->depth[i]);
                tm[i] = tree->ancestor_mask[i];
            }
        }

        void* cb  = mtl_.begin_step_command_buffer();
        void* enc = mtl_.begin_compute_encoder(cb);

        // 1. Embedding lookup on GPU UMA (skipped when pre-encoded multimodal embeddings provided)
        if (!custom_embeds) {
            DenseOpsPc ep{uD, uB, embed_type_code(weights_->tok_embd.type), 0u, 0u, 0u, 1.0f, 0.0f};
            mtl_.encoder_set_pipeline(enc, mp_embed_lookup_);
            mtl_.encoder_set_bytes(enc, &ep, sizeof(ep), 0, cb);
            mtl_.encoder_set_buffer(enc, &weights_->tok_embd.mtl_buf, 0, 1);
            mtl_.encoder_set_buffer(enc, &buf_tok_ids_, 0, 2);
            mtl_.encoder_set_buffer(enc, &buf_x_, 0, 3);
            mtl_.encoder_dispatch_threadgroups(enc, uB, 1u, 1u, 256u, 1u, 1u);
            mtl_.encoder_memory_barrier(enc);
        }

        // Optional parameter-free embedding RMSNorm (muse-glimmer)
        if (cfg.embd_rms_norm) {
            rmsnorm(enc, cb, buf_x_, nullptr, buf_x_, uD, uB, cfg.rms_eps);
            mtl_.encoder_memory_barrier(enc);
        }

        // 2. Transformer layers
        for (int32_t il = 0; il < cfg.n_layers; ++il) {
            const auto& lw = weights_->layers[static_cast<size_t>(il)];
            auto& kv = kv_layers_[static_cast<size_t>(il)];
            const uint32_t swa = (lw.is_swa && cfg.sliding_window > 0) ? static_cast<uint32_t>(cfg.sliding_window) : 0u;
            const bool pre_norm = (cfg.norm_placement == DenseGqaNormPlacement::PreNorm ||
                                   cfg.norm_placement == DenseGqaNormPlacement::PreAndPostNorm);
            const bool post_norm = (cfg.norm_placement == DenseGqaNormPlacement::PostNorm ||
                                    cfg.norm_placement == DenseGqaNormPlacement::PreAndPostNorm);

            const MetalBufferRef& attn_in = (pre_norm && lw.mtl_attn_norm.valid()) ? buf_norm_ : buf_x_;
            if (pre_norm && lw.mtl_attn_norm.valid()) {
                rmsnorm(enc, cb, buf_x_, &lw.mtl_attn_norm, buf_norm_, uD, uB, cfg.rms_eps);
                mtl_.encoder_memory_barrier(enc);
            }

            // Q, K, V (+ optional muse-glimmer attn_gate) projections
            dispatch_gemv_or_gemm(enc, cb, lw.attn_q, attn_in, buf_q_, batch);
            dispatch_gemv_or_gemm(enc, cb, lw.attn_k, attn_in, buf_k_, batch);
            dispatch_gemv_or_gemm(enc, cb, lw.attn_v, attn_in, buf_v_, batch);
            if (cfg.has_attn_gate && lw.attn_gate.valid()) {
                dispatch_gemv_or_gemm(enc, cb, lw.attn_gate, attn_in, buf_gate_, batch);
            }
            mtl_.encoder_memory_barrier(enc);

            // Optional biases (qwen2)
            if (lw.mtl_attn_q_bias.valid() || lw.mtl_attn_k_bias.valid() || lw.mtl_attn_v_bias.valid()) {
                bias_add(enc, cb, buf_q_, lw.mtl_attn_q_bias, uQ, uB);
                bias_add(enc, cb, buf_k_, lw.mtl_attn_k_bias, uK, uB);
                bias_add(enc, cb, buf_v_, lw.mtl_attn_v_bias, uK, uB);
                mtl_.encoder_memory_barrier(enc);
            }

            // Optional QK-norm (PerHead: qwen3/muse-glimmer; FullDim: olmo2)
            if (cfg.qk_norm_mode == DenseGqaQkNormMode::PerHead) {
                if (lw.mtl_attn_q_norm.valid()) {
                    DenseOpsPc qp{uHd, uH, 0u, 0u, 1u, 1u, cfg.rms_eps, 1.0f};
                    mtl_.encoder_set_pipeline(enc, mp_qk_norm_rope_);
                    mtl_.encoder_set_bytes(enc, &qp, sizeof(qp), 0, cb);
                    mtl_.encoder_set_buffer(enc, &buf_q_, 0, 1);
                    mtl_.encoder_set_buffer(enc, &lw.mtl_attn_q_norm, 0, 2);
                    mtl_.encoder_set_buffer(enc, nullptr, 0, 3);
                    mtl_.encoder_set_buffer(enc, nullptr, 0, 4);
                    mtl_.encoder_dispatch_threadgroups(enc, uB * uH, 1u, 1u, 256u, 1u, 1u);
                }
                if (lw.mtl_attn_k_norm.valid()) {
                    DenseOpsPc kp{uHd, uKv, 0u, 0u, 1u, 1u, cfg.rms_eps, 1.0f};
                    mtl_.encoder_set_pipeline(enc, mp_qk_norm_rope_);
                    mtl_.encoder_set_bytes(enc, &kp, sizeof(kp), 0, cb);
                    mtl_.encoder_set_buffer(enc, &buf_k_, 0, 1);
                    mtl_.encoder_set_buffer(enc, &lw.mtl_attn_k_norm, 0, 2);
                    mtl_.encoder_set_buffer(enc, nullptr, 0, 3);
                    mtl_.encoder_set_buffer(enc, nullptr, 0, 4);
                    mtl_.encoder_dispatch_threadgroups(enc, uB * uKv, 1u, 1u, 256u, 1u, 1u);
                }
                mtl_.encoder_memory_barrier(enc);
            } else if (cfg.qk_norm_mode == DenseGqaQkNormMode::FullDim) {
                if (lw.mtl_attn_q_norm.valid()) rmsnorm(enc, cb, buf_q_, &lw.mtl_attn_q_norm, buf_q_, uQ, uB, cfg.rms_eps);
                if (lw.mtl_attn_k_norm.valid()) rmsnorm(enc, cb, buf_k_, &lw.mtl_attn_k_norm, buf_k_, uK, uB, cfg.rms_eps);
                mtl_.encoder_memory_barrier(enc);
            }

            // Table RoPE (+ optional Mistral3 Q attn temp scaling)
            const bool do_rope = lw.has_rope && lw.mtl_rope_inv_freq.valid();
            const bool do_temp = (cfg.attn_temp_scale > 0.0f && cfg.attn_temp_floor_scale > 0);
            if (do_rope || do_temp) {
                const float mscale = (il < static_cast<int32_t>(cfg.layer_rope_mscale.size()))
                    ? cfg.layer_rope_mscale[static_cast<size_t>(il)] : 1.0f;
                const uint32_t rflags = (is_neox ? 1u : 0u) | (is_verify ? 2u : 0u) | (do_rope ? 8u : 0u);
                DenseOpsPc rq{uHd, uH, static_cast<uint32_t>(cfg.rope_dim), static_cast<uint32_t>(start_pos),
                              rflags | (do_temp ? 4u : 0u), static_cast<uint32_t>(cfg.attn_temp_floor_scale),
                              mscale, cfg.attn_temp_scale};
                mtl_.encoder_set_pipeline(enc, mp_rope_table_);
                mtl_.encoder_set_bytes(enc, &rq, sizeof(rq), 0, cb);
                mtl_.encoder_set_buffer(enc, &buf_q_, 0, 1);
                mtl_.encoder_set_buffer(enc, &lw.mtl_rope_inv_freq, 0, 2);
                mtl_.encoder_set_buffer(enc, is_verify ? &buf_node_pos_ : nullptr, 0, 3);
                mtl_.encoder_dispatch_threadgroups(enc, uB * uH, 1u, 1u, 256u, 1u, 1u);

                if (do_rope) {
                    DenseOpsPc rk{uHd, uKv, static_cast<uint32_t>(cfg.rope_dim), static_cast<uint32_t>(start_pos),
                                  rflags, 0u, mscale, 0.0f};
                    mtl_.encoder_set_pipeline(enc, mp_rope_table_);
                    mtl_.encoder_set_bytes(enc, &rk, sizeof(rk), 0, cb);
                    mtl_.encoder_set_buffer(enc, &buf_k_, 0, 1);
                    mtl_.encoder_set_buffer(enc, &lw.mtl_rope_inv_freq, 0, 2);
                    mtl_.encoder_set_buffer(enc, is_verify ? &buf_node_pos_ : nullptr, 0, 3);
                    mtl_.encoder_dispatch_threadgroups(enc, uB * uKv, 1u, 1u, 256u, 1u, 1u);
                }
                mtl_.encoder_memory_barrier(enc);
            }

            // Write K/V to cache (or verify staging buffer; stage whenever batch > 1 on SWA to prevent wrap races!)
            const bool staged_swa = (!is_verify && swa > 0u && batch > 1);
            const bool write_to_ver = (is_verify || staged_swa);
            if (kv_k8v3_) {
                TqEncodePc ep{uKv, uHd, uB, static_cast<uint32_t>(start_pos), write_to_ver ? 0u : swa, write_to_ver ? 1u : 0u, 0u, 0u};
                mtl_.encoder_set_pipeline(enc, mp_k8v3_encode_);
                mtl_.encoder_set_bytes(enc, &ep, sizeof(ep), 0, cb);
                mtl_.encoder_set_buffer(enc, &buf_k_, 0, 1);
                mtl_.encoder_set_buffer(enc, &buf_v_, 0, 2);
                mtl_.encoder_set_buffer(enc, write_to_ver ? &kv.k_verify : &kv.k_cache, 0, 3);
                mtl_.encoder_set_buffer(enc, write_to_ver ? &kv.v_verify : &kv.v_cache, 0, 4);
                mtl_.encoder_dispatch_threadgroups(enc, uB, uKv, 1u, 128u, 1u, 1u);
            } else {
                // Always write sequentially [0..batch-1] into verify staging (never by absolute node_pos!).
                const uint32_t sflags = (kv_fp16_ ? 1u : 0u);
                DenseOpsPc sp{uK, uB, write_to_ver ? 0u : swa, write_to_ver ? 0u : static_cast<uint32_t>(start_pos), sflags, 0u, 0.0f, 0.0f};
                mtl_.encoder_set_pipeline(enc, mp_kv_scatter_);
                mtl_.encoder_set_bytes(enc, &sp, sizeof(sp), 0, cb);
                mtl_.encoder_set_buffer(enc, &buf_k_, 0, 1);
                mtl_.encoder_set_buffer(enc, &buf_v_, 0, 2);
                mtl_.encoder_set_buffer(enc, write_to_ver ? &kv.k_verify : &kv.k_cache, 0, 3);
                mtl_.encoder_set_buffer(enc, write_to_ver ? &kv.v_verify : &kv.v_cache, 0, 4);
                mtl_.encoder_set_buffer(enc, nullptr, 0, 5);
                mtl_.encoder_dispatch_threads(enc, uB * uK, 1u, 1u, 256u, 1u, 1u);
            }
            mtl_.encoder_memory_barrier(enc);

            // Attention dispatch (K8V3 or FP16/F32; Neural Accelerator Flash for prefill, LeanAttention Stream-K for long decode!)
            const uint32_t afl = (write_to_ver ? 1u : 0u) |
                                 ((is_verify && tree) ? (4u | 8u) : 0u) |
                                 (kv_fp16_ ? 32u : 0u) |
                                 (kv_k8v3_ ? 64u : 0u);
            const MetalComputePipeline* flash_p = (cfg.head_dim == 64) ? &mp_flash_d64_
                : (cfg.head_dim == 128) ? &mp_flash_d128_
                : (cfg.head_dim == 256) ? &mp_flash_d256_
                : (cfg.head_dim == 512) ? &mp_flash_d512_ : nullptr;
            const MetalComputePipeline* k8_flash_p = (cfg.head_dim == 64) ? &mp_k8v3_flash_d64_
                : (cfg.head_dim == 128) ? &mp_k8v3_flash_d128_
                : (cfg.head_dim == 256) ? &mp_k8v3_flash_d256_
                : (cfg.head_dim == 512) ? &mp_k8v3_flash_d512_ : nullptr;

            if (kv_k8v3_ && !is_verify && batch >= 8 && k8_flash_p && k8_flash_p->valid() &&
                mp_cast_f32_to_f16_.valid() && mp_k8v3_decode_half_.valid() && mp_tq_o_unrotate_.valid()) {
                GemvPc cp{uB * uQ, 1u, 1u, 0u};
                mtl_.encoder_set_pipeline(enc, mp_cast_f32_to_f16_);
                mtl_.encoder_set_bytes(enc, &cp, sizeof(cp), 0, cb);
                mtl_.encoder_set_buffer(enc, &buf_q_, 0, 1);
                mtl_.encoder_set_buffer(enc, &buf_q_half_, 0, 2);
                mtl_.encoder_dispatch_threadgroups(enc, ((uB * uQ + 3u) / 4u + 255u) / 256u, 1u, 1u, 256u, 1u, 1u);
                mtl_.encoder_memory_barrier(enc);

                const uint32_t kv_min = (swa > 0u && (static_cast<uint32_t>(start_pos) + 1u) > swa)
                    ? ((static_cast<uint32_t>(start_pos) + 1u) - swa) : 0u;
                const uint32_t kv_max = static_cast<uint32_t>(start_pos) + uB - 1u;
                constexpr uint32_t kChunk = 512u;
                for (uint32_t cs = kv_min; cs <= kv_max; cs += kChunk) {
                    const uint32_t clen = std::min(kChunk, kv_max + 1u - cs);
                    const uint32_t cfl  = (staged_swa ? 1u : 0u) | (cs == kv_min ? 2u : 0u) | ((cs + clen > kv_max) ? 4u : 0u);
                    TqPrefillPc pp{uH, uKv, uHd, static_cast<uint32_t>(start_pos), uB, swa, cs, clen, cfl, attn_scale, 0.0f, 0u};
                    mtl_.encoder_set_pipeline(enc, mp_k8v3_decode_half_);
                    mtl_.encoder_set_bytes(enc, &pp, sizeof(pp), 0, cb);
                    mtl_.encoder_set_buffer(enc, &kv.k_cache, 0, 1);
                    mtl_.encoder_set_buffer(enc, &kv.v_cache, 0, 2);
                    mtl_.encoder_set_buffer(enc, &kv.k_verify, 0, 3);
                    mtl_.encoder_set_buffer(enc, &kv.v_verify, 0, 4);
                    mtl_.encoder_set_buffer(enc, &buf_k_half_, 0, 5);
                    mtl_.encoder_set_buffer(enc, &buf_v_rot_, 0, 6);
                    mtl_.encoder_dispatch_threadgroups(enc, clen, uKv, 1u, 128u, 1u, 1u);
                    mtl_.encoder_memory_barrier(enc);

                    mtl_.encoder_set_pipeline(enc, *k8_flash_p);
                    mtl_.encoder_set_bytes(enc, &pp, sizeof(pp), 0, cb);
                    mtl_.encoder_set_buffer(enc, &buf_q_half_, 0, 1);
                    mtl_.encoder_set_buffer(enc, &buf_k_half_, 0, 2);
                    mtl_.encoder_set_buffer(enc, &buf_v_rot_, 0, 3);
                    mtl_.encoder_set_buffer(enc, &buf_k8_m_, 0, 4);
                    mtl_.encoder_set_buffer(enc, &buf_k8_l_, 0, 5);
                    mtl_.encoder_set_buffer(enc, &buf_k8_o_, 0, 6);
                    const uint32_t qTile = (cfg.head_dim == 512) ? 16u : 32u;
                    mtl_.encoder_dispatch_threadgroups(enc, (uB + qTile - 1u) / qTile, uH, 1u, 256u, 1u, 1u);
                    mtl_.encoder_memory_barrier(enc);
                }
                TqPrefillPc up{uH, uKv, uHd, static_cast<uint32_t>(start_pos), uB, swa, 0u, 0u, 0u, attn_scale, 0.0f, 0u};
                mtl_.encoder_set_pipeline(enc, mp_tq_o_unrotate_);
                mtl_.encoder_set_bytes(enc, &up, sizeof(up), 0, cb);
                mtl_.encoder_set_buffer(enc, &buf_k8_o_, 0, 1);
                mtl_.encoder_set_buffer(enc, &buf_attn_out_, 0, 2);
                mtl_.encoder_dispatch_threadgroups(enc, uB, uH, 1u, 128u, 1u, 1u);
            } else if (kv_k8v3_) {
                const uint32_t max_span = (swa > 0u) ? std::min<uint32_t>(static_cast<uint32_t>(start_pos) + uB, swa)
                                                     : (static_cast<uint32_t>(start_pos) + uB);
                constexpr uint32_t kKvTile = 256u;
                const uint32_t nTasks = uB * uH;
                const uint32_t tpt = std::max<uint32_t>(1u, (max_span + kKvTile - 1u) / kKvTile);
                const bool split = (!is_verify && nTasks <= static_cast<uint32_t>(DraftTree::kMaxNodes) * uH && max_span >= 512u && tpt >= 2u);
                const uint32_t nCtas = split ? std::min<uint32_t>(nTasks * tpt, std::min<uint32_t>(96u, nTasks * 14u)) : nTasks;
                LeanAttnPc lp{uH, uKv, uHd, static_cast<uint32_t>(start_pos), uB, swa, afl, nCtas, kKvTile, 16u, attn_scale, 0.0f, 0u, 0u};
                mtl_.encoder_set_pipeline(enc, mp_k8v3_streamk_);
                mtl_.encoder_set_bytes(enc, &lp, sizeof(lp), 0, cb);
                mtl_.encoder_set_buffer(enc, &buf_q_, 0, 1);
                mtl_.encoder_set_buffer(enc, &kv.k_cache, 0, 2);
                mtl_.encoder_set_buffer(enc, &kv.v_cache, 0, 3);
                mtl_.encoder_set_buffer(enc, &kv.k_verify, 0, 4);
                mtl_.encoder_set_buffer(enc, &kv.v_verify, 0, 5);
                mtl_.encoder_set_buffer(enc, is_verify ? &buf_tree_mask_ : nullptr, 0, 6);
                mtl_.encoder_set_buffer(enc, is_verify ? &buf_node_pos_  : nullptr, 0, 7);
                mtl_.encoder_set_buffer(enc, &buf_attn_out_, 0, 8);
                mtl_.encoder_set_buffer(enc, &buf_lean_m_, 0, 9);
                mtl_.encoder_set_buffer(enc, &buf_lean_l_, 0, 10);
                mtl_.encoder_set_buffer(enc, &buf_lean_o_, 0, 11);
                mtl_.encoder_set_buffer(enc, &buf_lean_tc_, 0, 12);
                mtl_.encoder_dispatch_threadgroups(enc, nCtas, 1u, 1u, 128u, 1u, 1u);
                if (split && nCtas > nTasks) {
                    mtl_.encoder_memory_barrier(enc);
                    mtl_.encoder_set_pipeline(enc, mp_lean_attn_merge_);
                    mtl_.encoder_set_bytes(enc, &lp, sizeof(lp), 0, cb);
                    mtl_.encoder_set_buffer(enc, &buf_attn_out_, 0, 1);
                    mtl_.encoder_set_buffer(enc, &buf_lean_m_, 0, 2);
                    mtl_.encoder_set_buffer(enc, &buf_lean_l_, 0, 3);
                    mtl_.encoder_set_buffer(enc, &buf_lean_o_, 0, 4);
                    mtl_.encoder_set_buffer(enc, &buf_lean_tc_, 0, 5);
                    mtl_.encoder_dispatch_threadgroups(enc, nTasks, 1u, 1u, 128u, 1u, 1u);
                }
            } else if (!is_verify && batch >= 8 && kv_fp16_ && flash_p && flash_p->valid()) {
                AttnPc ap{uH, uKv, uHd, static_cast<uint32_t>(start_pos), uB, swa, afl, attn_scale, 0.0f, 0u};
                mtl_.encoder_set_pipeline(enc, *flash_p);
                mtl_.encoder_set_bytes(enc, &ap, sizeof(ap), 0, cb);
                mtl_.encoder_set_buffer(enc, &buf_q_, 0, 1);
                mtl_.encoder_set_buffer(enc, &kv.k_cache, 0, 2);
                mtl_.encoder_set_buffer(enc, &kv.v_cache, 0, 3);
                mtl_.encoder_set_buffer(enc, &kv.k_verify, 0, 4);
                mtl_.encoder_set_buffer(enc, &kv.v_verify, 0, 5);
                mtl_.encoder_set_buffer(enc, nullptr, 0, 6);
                mtl_.encoder_set_buffer(enc, nullptr, 0, 7);
                mtl_.encoder_set_buffer(enc, &buf_attn_out_, 0, 8);
                const uint32_t qTile = (cfg.head_dim == 512) ? 16u : 32u;
                mtl_.encoder_dispatch_threadgroups(enc, (uB + qTile - 1u) / qTile, uH, 1u, 256u, 1u, 1u);
            } else if (!is_verify && batch == 1 && static_cast<uint32_t>(start_pos) + 1u >= 512u &&
                       mp_lean_attn_streamk_.valid() && mp_lean_attn_merge_.valid()) {
                const uint32_t max_span = (swa > 0u) ? std::min<uint32_t>(static_cast<uint32_t>(start_pos) + 1u, swa)
                                                     : (static_cast<uint32_t>(start_pos) + 1u);
                constexpr uint32_t kKvTile = 256u;
                const uint32_t tpt = std::max<uint32_t>(1u, (max_span + kKvTile - 1u) / kKvTile);
                const uint32_t nCtas = std::min<uint32_t>(uH * tpt, std::min<uint32_t>(96u, uH * 14u));
                LeanAttnPc lp{uH, uKv, uHd, static_cast<uint32_t>(start_pos), 1u, swa, afl, nCtas, kKvTile, 16u, attn_scale, 0.0f, 0u, 0u};
                mtl_.encoder_set_pipeline(enc, mp_lean_attn_streamk_);
                mtl_.encoder_set_bytes(enc, &lp, sizeof(lp), 0, cb);
                mtl_.encoder_set_buffer(enc, &buf_q_, 0, 1);
                mtl_.encoder_set_buffer(enc, &kv.k_cache, 0, 2);
                mtl_.encoder_set_buffer(enc, &kv.v_cache, 0, 3);
                mtl_.encoder_set_buffer(enc, nullptr, 0, 4);
                mtl_.encoder_set_buffer(enc, nullptr, 0, 5);
                mtl_.encoder_set_buffer(enc, nullptr, 0, 6);
                mtl_.encoder_set_buffer(enc, nullptr, 0, 7);
                mtl_.encoder_set_buffer(enc, &buf_attn_out_, 0, 8);
                mtl_.encoder_set_buffer(enc, &buf_lean_m_, 0, 9);
                mtl_.encoder_set_buffer(enc, &buf_lean_l_, 0, 10);
                mtl_.encoder_set_buffer(enc, &buf_lean_o_, 0, 11);
                mtl_.encoder_set_buffer(enc, &buf_lean_tc_, 0, 12);
                mtl_.encoder_dispatch_threadgroups(enc, nCtas, 1u, 1u, 128u, 1u, 1u);
                if (nCtas > uH) {
                    mtl_.encoder_memory_barrier(enc);
                    mtl_.encoder_set_pipeline(enc, mp_lean_attn_merge_);
                    mtl_.encoder_set_bytes(enc, &lp, sizeof(lp), 0, cb);
                    mtl_.encoder_set_buffer(enc, &buf_attn_out_, 0, 1);
                    mtl_.encoder_set_buffer(enc, &buf_lean_m_, 0, 2);
                    mtl_.encoder_set_buffer(enc, &buf_lean_l_, 0, 3);
                    mtl_.encoder_set_buffer(enc, &buf_lean_o_, 0, 4);
                    mtl_.encoder_set_buffer(enc, &buf_lean_tc_, 0, 5);
                    mtl_.encoder_dispatch_threadgroups(enc, uH, 1u, 1u, 128u, 1u, 1u);
                }
            } else {
                AttnPc ap{uH, uKv, uHd, static_cast<uint32_t>(start_pos), uB, swa, afl, attn_scale, 0.0f, 0u};
                mtl_.encoder_set_pipeline(enc, mp_attn_);
                mtl_.encoder_set_bytes(enc, &ap, sizeof(ap), 0, cb);
                mtl_.encoder_set_buffer(enc, &buf_q_, 0, 1);
                mtl_.encoder_set_buffer(enc, &kv.k_cache, 0, 2);
                mtl_.encoder_set_buffer(enc, &kv.v_cache, 0, 3);
                mtl_.encoder_set_buffer(enc, &kv.k_verify, 0, 4);
                mtl_.encoder_set_buffer(enc, &kv.v_verify, 0, 5);
                mtl_.encoder_set_buffer(enc, is_verify ? &buf_tree_mask_ : nullptr, 0, 6);
                mtl_.encoder_set_buffer(enc, is_verify ? &buf_node_pos_  : nullptr, 0, 7);
                mtl_.encoder_set_buffer(enc, &buf_attn_out_, 0, 8);
                mtl_.encoder_dispatch_threadgroups(enc, uB * uH, 1u, 1u, 128u, 1u, 1u);
            }
            mtl_.encoder_memory_barrier(enc);

            // Commit staged SWA prefill KV into ring buffer (if batch > swa, only write the last `swa` tokens to avoid slot races!)
            if (staged_swa) {
                const uint32_t keep_n     = (swa > 0u && uB > swa) ? swa : uB;
                const uint32_t keep_start = uB - keep_n;
                const uint32_t dst_pos0   = static_cast<uint32_t>(start_pos) + keep_start;
                if (kv_k8v3_) {
                    const uint32_t blks  = uHd >> 5u;
                    const uint32_t kRowW = uKv * (9u * blks);
                    const uint32_t vRowW = uKv * (1u + 3u * blks);
                    TqCommitPc cp{uKv, uHd, keep_n, dst_pos0, swa, 0u, 0u, 0u};
                    mtl_.encoder_set_pipeline(enc, mp_k8v3_commit_);
                    mtl_.encoder_set_bytes(enc, &cp, sizeof(cp), 0, cb);
                    mtl_.encoder_set_buffer(enc, &kv.k_verify, static_cast<size_t>(keep_start) * kv.k_row_bytes, 1);
                    mtl_.encoder_set_buffer(enc, &kv.v_verify, static_cast<size_t>(keep_start) * kv.v_row_bytes, 2);
                    mtl_.encoder_set_buffer(enc, &kv.k_cache,  0, 3);
                    mtl_.encoder_set_buffer(enc, &kv.v_cache,  0, 4);
                    mtl_.encoder_set_buffer(enc, nullptr, 0, 5);
                    mtl_.encoder_dispatch_threads(enc, keep_n * std::max(kRowW, vRowW), 1u, 1u, 256u, 1u, 1u);
                } else {
                    const uint32_t sflags = (kv_fp16_ ? 1u : 0u);
                    const size_t src_off  = static_cast<size_t>(keep_start) * static_cast<size_t>(uK) * sizeof(float);
                    DenseOpsPc sp{uK, keep_n, swa, dst_pos0, sflags, 0u, 0.0f, 0.0f};
                    mtl_.encoder_set_pipeline(enc, mp_kv_scatter_);
                    mtl_.encoder_set_bytes(enc, &sp, sizeof(sp), 0, cb);
                    mtl_.encoder_set_buffer(enc, &buf_k_, src_off, 1);
                    mtl_.encoder_set_buffer(enc, &buf_v_, src_off, 2);
                    mtl_.encoder_set_buffer(enc, &kv.k_cache, 0, 3);
                    mtl_.encoder_set_buffer(enc, &kv.v_cache, 0, 4);
                    mtl_.encoder_set_buffer(enc, nullptr, 0, 5);
                    mtl_.encoder_dispatch_threads(enc, keep_n * uK, 1u, 1u, 256u, 1u, 1u);
                }
                mtl_.encoder_memory_barrier(enc);
            }

            // Optional Muse Glimmer attention output gate: attn_out *= sigmoid(gate)
            if (cfg.has_attn_gate && lw.attn_gate.valid() && mp_sigmoid_mul_.valid()) {
                DenseOpsPc gp{uB * uQ, 0u, 0u, 0u, 0u, 0u, 0.0f, 0.0f};
                mtl_.encoder_set_pipeline(enc, mp_sigmoid_mul_);
                mtl_.encoder_set_bytes(enc, &gp, sizeof(gp), 0, cb);
                mtl_.encoder_set_buffer(enc, &buf_attn_out_, 0, 1);
                mtl_.encoder_set_buffer(enc, &buf_gate_, 0, 2);
                mtl_.encoder_dispatch_threads(enc, uB * uQ, 1u, 1u, 256u, 1u, 1u);
                mtl_.encoder_memory_barrier(enc);
            }

            // O projection (+ optional bias, post-norm, residual add)
            dispatch_gemv_or_gemm(enc, cb, lw.attn_output, buf_attn_out_, buf_proj_, batch);
            mtl_.encoder_memory_barrier(enc);
            if (lw.mtl_attn_output_bias.valid()) {
                bias_add(enc, cb, buf_proj_, lw.mtl_attn_output_bias, uD, uB);
                mtl_.encoder_memory_barrier(enc);
            }
            if (post_norm && lw.mtl_attn_post_norm.valid()) {
                rmsnorm(enc, cb, buf_proj_, &lw.mtl_attn_post_norm, buf_proj_, uD, uB, cfg.post_norm_eps);
                mtl_.encoder_memory_barrier(enc);
            }
            elem_add(enc, cb, buf_x_, buf_proj_, buf_x_, uB * uD);
            mtl_.encoder_memory_barrier(enc);

            // FFN block (SwiGLU)
            const MetalBufferRef& ffn_in = (pre_norm && lw.mtl_ffn_norm.valid()) ? buf_norm_ : buf_x_;
            if (pre_norm && lw.mtl_ffn_norm.valid()) {
                rmsnorm(enc, cb, buf_x_, &lw.mtl_ffn_norm, buf_norm_, uD, uB, cfg.rms_eps);
                mtl_.encoder_memory_barrier(enc);
            }
            dispatch_gemv_or_gemm(enc, cb, lw.ffn_gate, ffn_in, buf_ffn_gate_, batch);
            dispatch_gemv_or_gemm(enc, cb, lw.ffn_up,   ffn_in, buf_ffn_up_,   batch);
            mtl_.encoder_memory_barrier(enc);
            if (lw.mtl_ffn_gate_bias.valid() || lw.mtl_ffn_up_bias.valid()) {
                bias_add(enc, cb, buf_ffn_gate_, lw.mtl_ffn_gate_bias, uF, uB);
                bias_add(enc, cb, buf_ffn_up_,   lw.mtl_ffn_up_bias,   uF, uB);
                mtl_.encoder_memory_barrier(enc);
            }
            {
                DenseOpsPc gp{uB * uF, 0u, 0u, 0u, 0u, 0u /* SwiGLU */, 0.0f, 0.0f};
                mtl_.encoder_set_pipeline(enc, mp_act_glu_);
                mtl_.encoder_set_bytes(enc, &gp, sizeof(gp), 0, cb);
                mtl_.encoder_set_buffer(enc, &buf_ffn_gate_, 0, 1);
                mtl_.encoder_set_buffer(enc, &buf_ffn_up_,   0, 2);
                mtl_.encoder_set_buffer(enc, &buf_ffn_act_,  0, 3);
                mtl_.encoder_dispatch_threads(enc, uB * uF, 1u, 1u, 256u, 1u, 1u);
                mtl_.encoder_memory_barrier(enc);
            }
            dispatch_gemv_or_gemm(enc, cb, lw.ffn_down, buf_ffn_act_, buf_ffn_out_, batch);
            mtl_.encoder_memory_barrier(enc);
            if (lw.mtl_ffn_down_bias.valid()) {
                bias_add(enc, cb, buf_ffn_out_, lw.mtl_ffn_down_bias, uD, uB);
                mtl_.encoder_memory_barrier(enc);
            }
            if (post_norm && lw.mtl_ffn_post_norm.valid()) {
                rmsnorm(enc, cb, buf_ffn_out_, &lw.mtl_ffn_post_norm, buf_ffn_out_, uD, uB, cfg.post_norm_eps);
                mtl_.encoder_memory_barrier(enc);
            }
            elem_add(enc, cb, buf_x_, buf_ffn_out_, buf_x_, uB * uD);
            mtl_.encoder_memory_barrier(enc);
        }

        // 3. Final norm + LM head + optional logit_scale/softcap + argmax
        const int32_t lm_batch = is_verify ? batch : 1;
        if (compute_logits || out_argmax) {
            const size_t x_last_off = is_verify ? 0 : static_cast<size_t>(batch - 1) * static_cast<size_t>(cfg.d_model) * sizeof(float);
            const MetalBufferRef norm_in = is_verify ? buf_x_ : slice_buf(buf_x_, x_last_off, static_cast<size_t>(cfg.d_model) * sizeof(float));
            rmsnorm(enc, cb, norm_in, weights_->mtl_output_norm.valid() ? &weights_->mtl_output_norm : nullptr,
                    buf_norm_, uD, static_cast<uint32_t>(lm_batch), cfg.rms_eps);
            mtl_.encoder_memory_barrier(enc);

            dispatch_gemv_or_gemm(enc, cb, weights_->output, buf_norm_, buf_logits_, lm_batch);
            mtl_.encoder_memory_barrier(enc);

            const uint32_t n_logits = static_cast<uint32_t>(lm_batch) * static_cast<uint32_t>(cfg.vocab_size);
            if (cfg.logit_scale != 1.0f || cfg.final_logit_softcap > 0.0f) {
                elem_scale_softcap(enc, cb, buf_logits_, n_logits, cfg.logit_scale, cfg.final_logit_softcap);
                mtl_.encoder_memory_barrier(enc);
            }

            if (out_argmax) {
                DenseOpsPc ap{static_cast<uint32_t>(cfg.vocab_size), static_cast<uint32_t>(lm_batch), 0u, 0u, 0u, 0u, 0.0f, 0.0f};
                mtl_.encoder_set_pipeline(enc, mp_argmax_);
                mtl_.encoder_set_bytes(enc, &ap, sizeof(ap), 0, cb);
                mtl_.encoder_set_buffer(enc, &buf_logits_, 0, 1);
                mtl_.encoder_set_buffer(enc, &buf_argmax_out_, 0, 2);
                mtl_.encoder_dispatch_threadgroups(enc, static_cast<uint32_t>(lm_batch), 1u, 1u, 256u, 1u, 1u);
            }
        }

        mtl_.end_encoder(enc);
        mtl_.commit_and_wait(cb);

        if (compute_logits && out_logits) {
            const size_t n_logits = static_cast<size_t>(lm_batch) * static_cast<size_t>(cfg.vocab_size);
            std::memcpy(out_logits, buf_logits_.host_ptr, n_logits * sizeof(float));
        }
        if (out_argmax) {
            const uint32_t* ids = static_cast<const uint32_t*>(buf_argmax_out_.host_ptr);
            for (int32_t i = 0; i < lm_batch; ++i) out_argmax[i] = static_cast<int32_t>(ids[i]);
        }
        return true;
    }

    static MetalBufferRef slice_buf(const MetalBufferRef& base, size_t byte_off, size_t bytes) noexcept {
        MetalBufferRef s = base;
        s.offset += byte_off;
        s.host_ptr = static_cast<uint8_t*>(base.host_ptr) + byte_off;
        s.gpu_address = base.gpu_address ? (base.gpu_address + byte_off) : 0;
        s.size = bytes;
        s.is_suballoc = true;
        return s;
    }

    MetalRuntime            mtl_{};
    MetalMegaArena          weight_arena_{};
    MetalMegaArena          scratch_arena_{};
    std::vector<MetalBufferRef> mmap_files_;
    DenseGqaWeights*        weights_     = nullptr;
    DenseGqaLoadOptions     opts_{};
    bool                    initialized_ = false;
    bool                    kv_fp16_     = false;
    bool                    kv_k8v3_     = false;
    int32_t                 max_batch_   = 512;

    std::vector<LayerKvMtl>    kv_layers_;
    std::vector<PrefixSlotMtl> prefix_slots_;

    // Pipelines
    MetalComputePipeline mp_rmsnorm_{}, mp_qk_norm_rope_{}, mp_rope_table_{}, mp_act_glu_{};
    MetalComputePipeline mp_elem_{}, mp_kv_scatter_{}, mp_argmax_{}, mp_embed_lookup_{};
    MetalComputePipeline mp_sigmoid_mul_{}, mp_bias_add_{};
    MetalComputePipeline mp_attn_{}, mp_flash_attn_{}, mp_lean_attn_streamk_{}, mp_lean_attn_merge_{};
    MetalComputePipeline mp_flash_d64_{}, mp_flash_d128_{}, mp_flash_d256_{}, mp_flash_d512_{};
    MetalComputePipeline mp_k8v3_encode_{}, mp_k8v3_commit_{}, mp_k8v3_streamk_{}, mp_k8v3_decode_half_{};
    MetalComputePipeline mp_tq_o_unrotate_{};
    MetalComputePipeline mp_k8v3_flash_d64_{}, mp_k8v3_flash_d128_{}, mp_k8v3_flash_d256_{}, mp_k8v3_flash_d512_{};
    MetalComputePipeline mp_gemv_f32_{}, mp_gemv_f16_{}, mp_gemv_bf16_{};
    MetalComputePipeline mp_gemv_q4_0_{}, mp_gemv_q5_0_{}, mp_gemv_q5_1_{}, mp_gemv_q8_0_{};
    MetalComputePipeline mp_gemv_q2_k_{}, mp_gemv_q4_k_{}, mp_gemv_q4_k_4r_b1_{}, mp_gemv_q5_k_{}, mp_gemv_q6_k_{};
    MetalComputePipeline mp_cast_f32_to_f16_{}, mp_gemm_f16_64x64_{};
    MetalComputePipeline mp_gemm_q4_0_sg_{}, mp_gemm_q4_0_16x64_h_{}, mp_gemm_q4_0_32x64_h_{};
    MetalComputePipeline mp_gemm_q4_0_64x64_h_{}, mp_gemm_q4_0_128x64_h_{};
    MetalComputePipeline mp_gemm_q4_k_sg_{}, mp_gemm_q4_k_16x64_h_{}, mp_gemm_q4_k_32x64_h_{};
    MetalComputePipeline mp_gemm_q4_k_64x64_h_{}, mp_gemm_q4_k_128x64_h_{};
    MetalComputePipeline mp_gemm_q5_k_64x64_h_{};
    MetalComputePipeline mp_gemm_q6_k_sg_{}, mp_gemm_q6_k_16x64_h_{}, mp_gemm_q6_k_32x64_h_{};
    MetalComputePipeline mp_gemm_q6_k_64x64_h_{}, mp_gemm_q6_k_128x64_h_{};

    // Scratch buffers
    MetalBufferRef buf_tok_ids_{}, buf_node_pos_{}, buf_tree_mask_{}, buf_accept_nodes_{}, buf_argmax_out_{};
    MetalBufferRef buf_x_{}, buf_norm_{}, buf_q_{}, buf_k_{}, buf_v_{}, buf_gate_{}, buf_attn_out_{}, buf_proj_{};
    MetalBufferRef buf_ffn_gate_{}, buf_ffn_up_{}, buf_ffn_act_{}, buf_ffn_out_{}, buf_logits_{};
    MetalBufferRef buf_gemm_xh_{};
    MetalBufferRef buf_lean_m_{}, buf_lean_l_{}, buf_lean_o_{}, buf_lean_tc_{};
    MetalBufferRef buf_q_half_{}, buf_k_half_{}, buf_v_rot_{}, buf_k8_m_{}, buf_k8_l_{}, buf_k8_o_{};
};

} // namespace

std::unique_ptr<IDenseGqaMetalBackend> create_dense_gqa_metal_backend() {
    return std::make_unique<DenseGqaMetalBackend>();
}

} // namespace strix

#endif // defined(__APPLE__) && STRIX_HAS_METAL
