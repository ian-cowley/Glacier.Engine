#pragma once

#include "strix/gguf.h"

#include <cstddef>
#include <cstdint>

namespace strix::avx512 {

// ============================================================================
// CPU SIMD Low-BW Control Plane & L3-Resident Kernels
// Implemented in src/avx512_kernels.cpp:
//   - Zen 5 AVX-512 / VNNI / VBMI hot path (-O3 -march=znver5, persistent StrixSpinPool)
//   - Zen 3+ / x86-64 AVX2 + FMA + F16C fast path (Windows MSVC /arch:AVX2 & Linux)
//   - Portable scalar fallback for non-AVX2 builds
// ============================================================================

// Issue non-blocking madvise(MADV_WILLNEED) on the 16 4KiB pages covering row_ids[0..15]
// of the mmap'd Q8_0 PLE Engram table (`per_layer_token_embd.weight`, 136 B/row).
// Call at token start before GPU runs blk.0 to hide NVMe cold-fault latency completely.
void ple_prefetch_q8_0(const uint8_t* table_base,
                       const int64_t* row_ids,
                       int32_t n_heads,
                       int32_t head_dim);

// Gather n_heads (=16) Q8_0 rows of length head_dim (=128) from table_base and dequantize
// into dst_out [n_heads * head_dim] (=2048 FP32) directly in persistently mapped Vulkan staging memory.
// When parallel_cold is true, uses 4T pinned to Zen 5 cores (CPUs 0-3) for 54.6 us cold NVMe QD4.
// Optional scale != 1.0f multiplies all outputs (for FP8/scaled PLE tables).
void ple_gather_dequant_q8_0(const uint8_t* table_base,
                             const int64_t* row_ids,
                             int32_t n_heads,
                             int32_t head_dim,
                             float* dst_out,
                             float scale = 1.0f,
                             bool parallel_cold = false);

// Issue non-blocking madvise(MADV_WILLNEED) on the 16 4KiB pages covering row_ids[0..15]
// of an mmap'd FP8 E4M3FN PLE Engram table (`per_layer_token_embd.weight`, GgmlType::I8, 128 B/row).
// 128 B/row divides 4096 B pages evenly (32 rows/page) for minimal cross-page NVMe faults.
void ple_prefetch_fp8_e4m3(const uint8_t* table_base,
                           const int64_t* row_ids,
                           int32_t n_heads,
                           int32_t head_dim);

// Gather n_heads (=16) FP8 E4M3FN rows of length head_dim (=128) from table_base and dequantize
// into dst_out [n_heads * head_dim] (=2048 FP32) using pure-register Zen 5 AVX-512 bit-decode
// (zero L1D gather conflicts). Default scale is Qwen4's official fixed BF16 scalar 8.72802734375e-3f.
void ple_gather_dequant_fp8_e4m3(const uint8_t* table_base,
                                 const int64_t* row_ids,
                                 int32_t n_heads,
                                 int32_t head_dim,
                                 float* dst_out,
                                 float scale = 8.72802734375e-3f,
                                 bool parallel_cold = false);

// O(1) CPU row extraction & dequantization for token_embd.weight (IQ4_NL, Q8_0, Q4_K, Q5_K, Q6_K, BF16, F16, F32).
// Writes dim (=2048) floats directly into dst_out (e.g. persistently mapped Vulkan staging buffer).
void extract_embedding_row(GgmlType type,
                           const uint8_t* embd_base,
                           int32_t token_id,
                           int32_t dim,
                           float* dst_out);

// L3-resident 16K x 2048 Q4_K AVX-512 VNNI (_mm512_dpbusd_epi32) shortlisted MTP lm_head.
// Fits inside Ryzen AI 9 HX 370's 24 MiB L3 (18.9 MB -> 140.3 us @ 12T CPUs 0-11, ZERO DRAM BW!).
// Computes logits_out[0..n_rows) and optionally writes top-1 argmax_idx & argmax_val.
void shortlist_lmhead_q4_k(const uint8_t* q4k_weights,
                           int32_t n_rows,
                           int32_t dim,
                           const float* h_in,
                           float* logits_out,
                           int32_t* out_argmax_idx = nullptr,
                           float* out_argmax_val = nullptr);

// Repack standard GGUF Q4_K matrix [n_rows, dim] into Zen 5 AVX-512 VNNI-friendly layout if desired
// (or identity copy when shortlist_lmhead_q4_k reads standard Q4_K blocks directly).
size_t shortlist_q4_k_packed_bytes(int32_t n_rows, int32_t dim);
void   shortlist_q4_k_pack(const uint8_t* src_q4k, uint8_t* dst_packed, int32_t n_rows, int32_t dim);

// ============================================================================
// Exact CSV-SVD Branch-and-Bound Verify lm_head Scoring (Zen 5 CPUs 0-3)
// ============================================================================
struct CsvSvdSidecarView {
    int32_t        vocab_size  = 0;    // 248320
    int32_t        dim         = 0;    // 2048
    int32_t        rank        = 64;   // r = 64
    int32_t        n_clusters  = 2048; // C = 2048
    const float*   v_r         = nullptr; // [dim, rank] F32 (or [rank, dim] row-major: row j is v_j)
    const int8_t*  w_tilde_q8  = nullptr; // [vocab_size, rank] int8 quantized W @ V_r
    const float*   w_tilde_sc  = nullptr; // [vocab_size] F32 per-row scale for w_tilde_q8
    const uint16_t* centroids_f16 = nullptr; // [n_clusters, dim] F16 orthogonal cluster centroids mu_{perp, c}
    const uint16_t* cluster_id = nullptr; // [vocab_size] uint16 cluster index c(i)
    const uint16_t* rho_f16    = nullptr; // [vocab_size] F16 exact residual norm ||W_{perp,i} - mu_{perp,c(i)}||_2
};

struct CsvSvdSelection {
    int32_t  n_selected       = 0;
    float    max_unselected_ub = -1e30f; // max_{j not in selected} upper_bound[j]
    double   z_rem_max        = 0.0;     // sum_{j not in selected} exp((ub[j] - shift) / temp) (for T > 0)
};

// Compute exact Cauchy-Schwarz upper bounds for all vocab_size tokens on Zen 5 AVX-512,
// select top_m highest-upper-bound candidate token IDs (+ force-include pinned_ids such as drafted tokens),
// and return max_unselected_ub for mathematical exactness certification.
CsvSvdSelection csv_svd_select_candidates(const CsvSvdSidecarView& sidecar,
                                          const float* h_in,
                                          int32_t top_m,
                                          const int32_t* pinned_ids,
                                          int32_t n_pinned,
                                          int32_t* out_cand_ids,
                                          float* out_cand_ubs,
                                          float* scratch_all_ubs,
                                          float temperature = 0.0f,
                                          float log_shift = 0.0f);

// ============================================================================
// Fast AVX-512 Samplers (Zero Heap Allocation)
// ============================================================================
int32_t sample_greedy(const float* logits, int32_t vocab_size, float* out_max_val = nullptr);

int32_t sample_top_k_top_p(const float* logits,
                           int32_t vocab_size,
                           float temperature,
                           int32_t top_k,
                           float top_p,
                           uint64_t* rng_state);

// ============================================================================
// Tier 2 Ready: AVX-512 VBMI (_mm512_permutexvar_epi8) 2-bit T-MAC LUT GEMV
// ============================================================================
void tmac_vbmi_gemv_2bit(const uint8_t* packed_weights,
                         const float* group_scales,
                         const float* x_in,
                         float* y_out,
                         int32_t n_rows,
                         int32_t n_cols);

// ============================================================================
// Tiered CPU-MoE Routed Forward (AVX-512 VNNI / AVX2+FMA+F16C / Scalar)
// Supports Q4_K, Q5_K, Q6_K, Q3_K, Q8_0, F32, BF16 across B=1 decode, B=2..16 verify,
// B=1..512 prefill, SiLU-GLU (Qwen4/Nemochonk) and GeLU-GLU (Gemma 4),
// optional H_512 FWHT before down (has_had_down), optional per-expert down_exps_scale,
// fused gate_up_exps (when up_exps == nullptr), and GPU/CPU shared-expert combine.
// ============================================================================
enum class MoeActivation : uint8_t {
    SiluGlu = 0, // Qwen4 / Nemochonk: silu(gate) * up
    GeluGlu = 1, // Gemma 4: gelu_tanh(gate) * up
};

struct MoeCpuLayerParams {
    GgmlType       gate_type        = GgmlType::Q4_K;
    GgmlType       up_type          = GgmlType::Q4_K;
    GgmlType       down_type        = GgmlType::Q5_K;
    const uint8_t* gate_exps        = nullptr;
    const uint8_t* up_exps          = nullptr; // Optional: nullptr = fused [gate; up] inside gate_exps
    const uint8_t* down_exps        = nullptr;
    uint64_t       gate_exp_stride  = 0;
    uint64_t       up_exp_stride    = 0;
    uint64_t       down_exp_stride  = 0;

    // Optional CPU fallback for shared expert when GPU shared_overlap is disabled (STRIX_SHARED_OVERLAP=0)
    GgmlType       sh_gate_type     = GgmlType::Q8_0;
    GgmlType       sh_up_type       = GgmlType::Q8_0;
    GgmlType       sh_down_type     = GgmlType::Q8_0;
    const uint8_t* gate_shexp       = nullptr;
    const uint8_t* up_shexp         = nullptr;
    const uint8_t* down_shexp       = nullptr;

    int32_t        d_model          = 2048;
    int32_t        moe_ffn          = 512;
    int32_t        shared_ffn       = 512;
    int32_t        n_experts        = 256;
    int32_t        top_k            = 8;
    bool           has_had_down     = false;

    // Workstream A / Gemma 4 extensions
    MoeActivation  activation       = MoeActivation::SiluGlu;
    const float*   down_exps_scale  = nullptr; // optional [n_experts] per-expert scalar multiplier
};

void moe_routed_forward(const MoeCpuLayerParams& params,
                        const float* mixed_in,
                        const uint32_t* topk_ids,
                        const float* topk_weights,
                        const uint32_t* topk_act_k,
                        const float* shared_gate,
                        const float* sh_down_in,
                        float* proj_out,
                        int32_t batch);

} // namespace strix::avx512
