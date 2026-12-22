#pragma once

#include "strix/avx512_kernels.h"
#include "strix/gguf.h"

#include <cstddef>
#include <cstdint>

namespace strix::neon {

// ============================================================================
// ARM64 NEON / AdvSimd CPU Kernels + Portable Scalar Fallback
// Implemented in backends/apple/arm64_neon_kernels.cpp:
//   - Apple Silicon / AArch64 NEON path (<arm_neon.h>, vdotq_s32, F16/BF16)
//   - Portable C++20 scalar fallback for x86_64 / Windows MSVC parity testing
//
// All symbols live in `namespace strix::neon` so `test_simd_parity` can link
// `strix_neon` alongside `strix_avx512` without ODR collisions.
// ============================================================================

using CsvSvdSidecarView = strix::avx512::CsvSvdSidecarView;
using CsvSvdSelection   = strix::avx512::CsvSvdSelection;
using MoeCpuLayerParams = strix::avx512::MoeCpuLayerParams;

enum class MoeActivation : uint8_t {
    SiluGlu = 0,
    GeluGlu = 1,
};

// --- PLE Engram Prefetch & Gather-Dequant (exact mirrors of strix::avx512) ---
void ple_prefetch_q8_0(const uint8_t* table_base,
                       const int64_t* row_ids,
                       int32_t n_heads,
                       int32_t head_dim);

void ple_gather_dequant_q8_0(const uint8_t* table_base,
                             const int64_t* row_ids,
                             int32_t n_heads,
                             int32_t head_dim,
                             float* dst_out,
                             float scale = 1.0f,
                             bool parallel_cold = false);

void ple_prefetch_fp8_e4m3(const uint8_t* table_base,
                           const int64_t* row_ids,
                           int32_t n_heads,
                           int32_t head_dim);

void ple_gather_dequant_fp8_e4m3(const uint8_t* table_base,
                                 const int64_t* row_ids,
                                 int32_t n_heads,
                                 int32_t head_dim,
                                 float* dst_out,
                                 float scale = 8.72802734375e-3f,
                                 bool parallel_cold = false);

// Direct PLE token-indexed gather & dequantization for Gemma 4 (E2B/E4B):
// Extracts [n_layers * ple_dim] for `token_id` from `per_layer_token_embd.weight`
// (supports F32, F16, BF16, Q8_0, Q4_K, Q5_K, Q6_K, IQ4_NL, I8/FP8) and scales by `scale`.
void ple_direct_gather(GgmlType type,
                       const uint8_t* table_base,
                       int32_t token_id,
                       int32_t n_layers,
                       int32_t ple_dim,
                       float* dst_out,
                       float scale = 1.0f);

// --- Embedding Row Extraction ---
void extract_embedding_row(GgmlType type,
                           const uint8_t* embd_base,
                           int32_t token_id,
                           int32_t dim,
                           float* dst_out);

// --- Shortlist LM Head ---
void shortlist_lmhead_q4_k(const uint8_t* q4k_weights,
                           int32_t n_rows,
                           int32_t dim,
                           const float* h_in,
                           float* logits_out,
                           int32_t* out_argmax_idx = nullptr,
                           float* out_argmax_val = nullptr);

size_t shortlist_q4_k_packed_bytes(int32_t n_rows, int32_t dim);
void   shortlist_q4_k_pack(const uint8_t* src_q4k, uint8_t* dst_packed, int32_t n_rows, int32_t dim);

// --- Exact CSV-SVD Candidate Selection ---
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

// --- Samplers ---
int32_t sample_greedy(const float* logits, int32_t vocab_size, float* out_max_val = nullptr);

int32_t sample_top_k_top_p(const float* logits,
                           int32_t vocab_size,
                           float temperature,
                           int32_t top_k,
                           float top_p,
                           uint64_t* rng_state);

// --- 2-bit T-MAC LUT GEMV ---
void tmac_vbmi_gemv_2bit(const uint8_t* packed_weights,
                         const float* group_scales,
                         const float* x_in,
                         float* y_out,
                         int32_t n_rows,
                         int32_t n_cols);

// --- Tiered CPU-MoE Routed Forward ---
void moe_routed_forward(const MoeCpuLayerParams& params,
                        const float* mixed_in,
                        const uint32_t* topk_ids,
                        const float* topk_weights,
                        const uint32_t* topk_act_k,
                        const float* shared_gate,
                        const float* sh_down_in,
                        float* proj_out,
                        int32_t batch);

// Extended MoE forward accepting explicit Gemma 4 GeLU-GLU & down_exps_scale overrides.
void moe_routed_forward_ex(const MoeCpuLayerParams& params,
                           const float* mixed_in,
                           const uint32_t* topk_ids,
                           const float* topk_weights,
                           const uint32_t* topk_act_k,
                           const float* shared_gate,
                           const float* sh_down_in,
                           float* proj_out,
                           int32_t batch,
                           MoeActivation activation_override,
                           const float* down_exps_scale_override);

// --- Core NEON Vector / Norm / Quantized Dot-Product Primitives ---
void rmsnorm(const float* x, const float* weight, float* dst, int32_t dim, float eps = 1e-6f);
void gelu_glu_f32(const float* gate, const float* up, float* dst, int32_t n);

float vec_dot_f32(const float* a, const float* b, int32_t n);
float vec_dot_bf16_f32(const uint16_t* w_bf16, const float* x, int32_t n);
float vec_dot_q8_0_f32(const uint8_t* w_q8_0, const float* x, int32_t n);
float vec_dot_q4_k_f32(const uint8_t* w_q4_k, const float* x, int32_t n);
float vec_dot_q5_k_f32(const uint8_t* w_q5_k, const float* x, int32_t n);
float vec_dot_q6_k_f32(const uint8_t* w_q6_k, const float* x, int32_t n);
float vec_dot_q2_k_f32(const uint8_t* w_q2_k, const float* x, int32_t n);

} // namespace strix::neon
