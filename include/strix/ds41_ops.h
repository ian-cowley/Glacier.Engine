#pragma once

#include "strix/ds41_model.h"

#include <cstdint>
#include <vector>

namespace strix::ds41 {

// Manifold-Constrained Hyper-Connections (mHC) Sinkhorn-Knopp doubly stochastic projection (20 iters).
void ds41_mhc_sinkhorn_20(float H[4][4], int iters = 20, float eps = 1e-6f) noexcept;

// DeepSeek-V4.1-Flash-1214 MoE router:
//   scores[e] = sqrt(softplus(logits[e]))
//   select top-k indices using scores[e] + bias[e] (noaux_tc)
//   out_wts[j] = (scores[id_j] / sum_m scores[id_m]) * routed_scale
void ds41_router_topk(const float* logits,
                      const float* bias,
                      uint32_t n_experts,
                      uint32_t topk,
                      float routed_scale,
                      uint32_t* out_ids,
                      float* out_wts) noexcept;

void ds41_router_topk6(const float* logits,
                       const float* bias,
                       uint32_t n_experts,
                       float routed_scale,
                       uint32_t out_ids[6],
                       float out_wts[6]) noexcept;

// Runtime CPU SIMD capability probes (implemented cleanly in baseline AVX2 translation unit).
bool ds41_cpu_has_avx512_vnni() noexcept;
bool ds41_cpu_has_avx512_bf16() noexcept;

// Exact FP8 E4M3FN x UE8M0 (2D 32x32 block scale) matrix-vector multiply: y[rows] = W * x[cols].
void ds41_fp8_e4m3_ue8m0_matvec(const uint8_t* w_e4m3,
                                 const uint8_t* sc_e8m0,
                                 const float* x,
                                 float* y,
                                 uint32_t rows,
                                 uint32_t cols);

// Batched FP8 E4M3FN x UE8M0 matvec supporting row-aligned slices (e.g. 8-group wo_a):
// Reads W rows [w_row_offset .. w_row_offset + rows) once across B tokens.
void ds41_fp8_e4m3_ue8m0_matvec_batch(const uint8_t* w_e4m3,
                                       const uint8_t* sc_e8m0,
                                       uint32_t scale_cols,
                                       const float* x,
                                       uint32_t x_stride,
                                       uint32_t x_col_offset,
                                       float* y,
                                       uint32_t y_stride,
                                       uint32_t y_col_offset,
                                       uint32_t rows,
                                       uint32_t cols,
                                       uint32_t w_row_offset,
                                       uint32_t B);

// Fused multi-group FP8 matvec across o_groups contiguous row/col slices in one OpenMP dispatch.
void ds41_fp8_grouped_matvec_batch(const uint8_t* w_e4m3,
                                   const uint8_t* sc_e8m0,
                                   uint32_t scale_cols,
                                   const float* x,
                                   uint32_t x_stride,
                                   uint32_t x_col_offset,
                                   uint32_t group_in_dim,
                                   float* y,
                                   uint32_t y_stride,
                                   uint32_t y_col_offset,
                                   uint32_t group_out_rows,
                                   uint32_t o_groups,
                                   uint32_t B);

// Pre-quantize BF16/F32/F8_E4M3 matrix [rows, cols] into symmetric Q8_64 (cols % 64 == 0) + fast matvec.
bool ds41_q8_64_quantize_matrix(const Ds41TensorView* src,
                                std::vector<int8_t>& out_q8,
                                std::vector<float>& out_scales,
                                const Ds41TensorView* scale = nullptr);

void ds41_q8_64_matvec_batch(const int8_t* w_q8,
                             const float* w_sc,
                             const float* x,
                             uint32_t x_stride,
                             uint32_t x_col_offset,
                             float* y,
                             uint32_t y_stride,
                             uint32_t y_col_offset,
                             uint32_t rows,
                             uint32_t cols,
                             uint32_t B);

void ds41_q8_64_grouped_matvec_batch(const int8_t* w_q8,
                                     const float* w_sc,
                                     const float* x,
                                     uint32_t x_stride,
                                     uint32_t x_col_offset,
                                     uint32_t group_in_dim,
                                     float* y,
                                     uint32_t y_stride,
                                     uint32_t y_col_offset,
                                     uint32_t group_out_rows,
                                     uint32_t o_groups,
                                     uint32_t B);

void ds41_q8_64_dual_matvec_batch(const int8_t* w0_q8,
                                  const float* w0_sc,
                                  uint32_t rows0,
                                  float* y0,
                                  uint32_t y0_stride,
                                  const int8_t* w1_q8,
                                  const float* w1_sc,
                                  uint32_t rows1,
                                  float* y1,
                                  uint32_t y1_stride,
                                  const float* x,
                                  uint32_t x_stride,
                                  uint32_t cols,
                                  uint32_t B);

// Pre-quantize BF16/F32/F8_E4M3 matrix [rows, cols] into symmetric bias-free Q4_64 (+8 offset, cols % 64 == 0).
bool ds41_q4_64_quantize_matrix(const Ds41TensorView* src,
                                std::vector<uint8_t>& out_q4,
                                std::vector<float>& out_scales,
                                const Ds41TensorView* scale = nullptr);

void ds41_q4_64_matvec_batch(const uint8_t* w_q4,
                             const float* w_sc,
                             const float* x,
                             uint32_t x_stride,
                             uint32_t x_col_offset,
                             float* y,
                             uint32_t y_stride,
                             uint32_t y_col_offset,
                             uint32_t rows,
                             uint32_t cols,
                             uint32_t w_row_offset,
                             uint32_t B);

void ds41_q4_64_grouped_matvec_batch(const uint8_t* w_q4,
                                     const float* w_sc,
                                     const float* x,
                                     uint32_t x_stride,
                                     uint32_t x_col_offset,
                                     uint32_t group_in_dim,
                                     float* y,
                                     uint32_t y_stride,
                                     uint32_t y_col_offset,
                                     uint32_t group_out_rows,
                                     uint32_t o_groups,
                                     uint32_t B);

void ds41_q4_64_dual_matvec_batch(const uint8_t* w0_q4,
                                  const float* w0_sc,
                                  uint32_t rows0,
                                  float* y0,
                                  uint32_t y0_stride,
                                  const uint8_t* w1_q4,
                                  const float* w1_sc,
                                  uint32_t rows1,
                                  float* y1,
                                  uint32_t y1_stride,
                                  const float* x,
                                  uint32_t x_stride,
                                  uint32_t cols,
                                  uint32_t B);

namespace detail {

void htq2_soa_multi_dot_q8_avx512(const uint8_t* q2_row,
                                  const uint16_t* sc_row,
                                  const int8_t* const* q_ptrs,
                                  const float* const* sc_ptrs,
                                  const float* const* corr_ptrs,
                                  uint32_t cnt,
                                  size_t nb,
                                  float* out_dots) noexcept;

void htq2_soa_dual_multi_dot_q8_avx512(const uint8_t* g_q2,
                                       const uint16_t* g_sc,
                                       const uint8_t* u_q2,
                                       const uint16_t* u_sc,
                                       const int8_t* const* q_ptrs,
                                       const float* const* sc_ptrs,
                                       const float* const* corr_ptrs,
                                       uint32_t cnt,
                                       size_t nb,
                                       float* out_g,
                                       float* out_u) noexcept;

void htq2_soa_quad_multi_dot_q8_avx512(const uint8_t* g_q2_0,
                                       const uint16_t* g_sc_0,
                                       const uint8_t* u_q2_0,
                                       const uint16_t* u_sc_0,
                                       const uint8_t* g_q2_1,
                                       const uint16_t* g_sc_1,
                                       const uint8_t* u_q2_1,
                                       const uint16_t* u_sc_1,
                                       const int8_t* const* q_ptrs,
                                       const float* const* sc_ptrs,
                                       const float* const* corr_ptrs,
                                       uint32_t cnt,
                                       size_t nb,
                                       float* out_g0,
                                       float* out_u0,
                                       float* out_g1,
                                       float* out_u1) noexcept;

void htq1_soa_multi_dot_q8_avx512(const uint8_t* q1_row,
                                  const uint16_t* sc_row,
                                  const int8_t* const* q_ptrs,
                                  const float* const* sc_ptrs,
                                  const float* const* corr_ptrs,
                                  uint32_t cnt,
                                  size_t nb,
                                  float* out_dots) noexcept;

void htq1_soa_dual_multi_dot_q8_avx512(const uint8_t* g_q1,
                                       const uint16_t* g_sc,
                                       const uint8_t* u_q1,
                                       const uint16_t* u_sc,
                                       const int8_t* const* q_ptrs,
                                       const float* const* sc_ptrs,
                                       const float* const* corr_ptrs,
                                       uint32_t cnt,
                                       size_t nb,
                                       float* out_g,
                                       float* out_u) noexcept;

void htq1_soa_quad_multi_dot_q8_avx512(const uint8_t* q1_0,
                                       const uint16_t* sc_0,
                                       const uint8_t* q1_1,
                                       const uint16_t* sc_1,
                                       const uint8_t* q1_2,
                                       const uint16_t* sc_2,
                                       const uint8_t* q1_3,
                                       const uint16_t* sc_3,
                                       const int8_t* const* q_ptrs,
                                       const float* const* sc_ptrs,
                                       const float* const* corr_ptrs,
                                       uint32_t cnt,
                                       size_t nb,
                                       float* out0,
                                       float* out1,
                                       float* out2,
                                       float* out3) noexcept;

void q8_64_multi_dot_avx512(const int8_t* w_q8,
                            const float* w_sc,
                            const int8_t* const* x_q8,
                            const float* const* x_sc,
                            const float* const* x_corr,
                            uint32_t cnt,
                            size_t nb,
                            float* out_dots) noexcept;

void q8_64_multi_dot_2r_avx512(const int8_t* w0,
                               const float* ws0,
                               const int8_t* w1,
                               const float* ws1,
                               const int8_t* const* x_q8,
                               const float* const* x_sc,
                               const float* const* x_corr,
                               uint32_t cnt,
                               size_t nb,
                               float* out0,
                               float* out1) noexcept;

void q8_64_multi_dot_4r_avx512(const int8_t* w0,
                               const float* ws0,
                               const int8_t* w1,
                               const float* ws1,
                               const int8_t* w2,
                               const float* ws2,
                               const int8_t* w3,
                               const float* ws3,
                               const int8_t* const* x_q8,
                               const float* const* x_sc,
                               const float* const* x_corr,
                               uint32_t cnt,
                               size_t nb,
                               float* out0,
                               float* out1,
                               float* out2,
                               float* out3) noexcept;

void q4_64_multi_dot_avx512(const uint8_t* w_q4,
                            const float* w_sc,
                            const int8_t* const* x_q8,
                            const float* const* x_sc,
                            const float* const* x_corr,
                            uint32_t cnt,
                            size_t nb,
                            float* out_dots) noexcept;

void q4_64_multi_dot_2r_avx512(const uint8_t* w0,
                               const float* ws0,
                               const uint8_t* w1,
                               const float* ws1,
                               const int8_t* const* x_q8,
                               const float* const* x_sc,
                               const float* const* x_corr,
                               uint32_t cnt,
                               size_t nb,
                               float* out0,
                               float* out1) noexcept;

void q4_64_multi_dot_4r_avx512(const uint8_t* w0,
                               const float* ws0,
                               const uint8_t* w1,
                               const float* ws1,
                               const uint8_t* w2,
                               const float* ws2,
                               const uint8_t* w3,
                               const float* ws3,
                               const int8_t* const* x_q8,
                               const float* const* x_sc,
                               const float* const* x_corr,
                               uint32_t cnt,
                               size_t nb,
                               float* out0,
                               float* out1,
                               float* out2,
                               float* out3) noexcept;

void dot8_f32_avx512(const float* q8,
                     uint32_t q_stride,
                     const float* k,
                     uint32_t n,
                     float out_dots[8]) noexcept;

void axpy8_mask_f32_avx512(float* o8,
                           uint32_t o_stride,
                           const float* v,
                           const float alphas[8],
                           uint8_t mask,
                           uint32_t n) noexcept;

void quantize_bitplane_q8_64_avx512(const float* src,
                                    size_t nb,
                                    int8_t* out_q_bp,
                                    float* out_scale_eff,
                                    float* out_corr = nullptr) noexcept;

void quantize_q8_64_avx512(const float* src,
                           size_t nb,
                           int8_t* out_q8,
                           float* out_scales,
                           float* out_corr = nullptr) noexcept;

void fp8_matvec_row_avx512_bf16(const uint8_t* wr,
                                const uint8_t* sr,
                                uint32_t nb,
                                const uint16_t* const* x_hi_ptrs,
                                const uint16_t* const* x_lo_ptrs,
                                uint32_t cnt,
                                float* out_y) noexcept;

void bf16_matvec_row_avx512_bf16(const uint16_t* wr,
                                 uint32_t cols,
                                 const uint16_t* const* x_hi_ptrs,
                                 const uint16_t* const* x_lo_ptrs,
                                 uint32_t cnt,
                                 float* out_y) noexcept;

} // namespace detail

// Convert BF16 <-> FP32 and dequantize FP8 E4M3FN x UE8M0 vector blocks.
void ds41_bf16_to_f32(const uint16_t* src, float* dst, size_t n) noexcept;
void ds41_f32_to_bf16(const float* src, uint16_t* dst, size_t n) noexcept;
void ds41_dequant_fp8_e4m3_ue8m0(const uint8_t* w_e4m3,
                                   const uint8_t* sc_e8m0,
                                   float* out,
                                   uint32_t n_cols,
                                   uint32_t block_size = 32u) noexcept;

// Batched BF16 / F32 matvecs and dtype-dispatching Ds41TensorView matvec.
void ds41_bf16_matvec_batch(const uint16_t* w_bf16,
                            const float* x,
                            uint32_t x_stride,
                            uint32_t x_col_offset,
                            float* y,
                            uint32_t y_stride,
                            uint32_t y_col_offset,
                            uint32_t rows,
                            uint32_t cols,
                            uint32_t w_row_offset,
                            uint32_t B);

void ds41_f32_matvec_batch(const float* w_f32,
                           const float* x,
                           uint32_t x_stride,
                           uint32_t x_col_offset,
                           float* y,
                           uint32_t y_stride,
                           uint32_t y_col_offset,
                           uint32_t rows,
                           uint32_t cols,
                           uint32_t w_row_offset,
                           uint32_t B);

bool ds41_tensor_matvec_batch(const Ds41TensorView* weight,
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
                              uint32_t B);

// Exact DeepSeek-V4.1-Flash RMSNorm (eps = 1e-20f).
void ds41_rmsnorm_bf16(const float* x, const uint16_t* weight_bf16, float* y, uint32_t dim, float eps = 1e-20f) noexcept;
void ds41_rmsnorm_f32(const float* x, const float* weight_f32, float* y, uint32_t dim, float eps = 1e-20f) noexcept;

// Complex paired RoPE (interleaved 2i, 2i+1) on rope_dim elements (last 64 dims of each head),
// with optional YaRN scaling when original_seq_len > 0 (compressed global layers L2..L39).
void ds41_apply_rope_yarn(float* vec,
                          uint32_t rope_dim,
                          uint32_t pos,
                          float rope_theta,
                          uint32_t original_seq_len,
                          float rope_factor = 16.0f,
                          float beta_fast = 32.0f,
                          float beta_slow = 1.0f,
                          bool inverse = false) noexcept;

void ds41_apply_rope(float* vec, uint32_t rope_dim, uint32_t pos, float rope_theta = 10000.0f, bool inverse = false) noexcept;

void ds41_precompute_rope_freqs(uint32_t rope_dim,
                                float rope_theta,
                                uint32_t original_seq_len,
                                float rope_factor,
                                float beta_fast,
                                float beta_slow,
                                float* out_freqs) noexcept;

void ds41_compute_rope_cs(const float* freqs, uint32_t rope_dim, uint32_t pos, float* cos_out, float* sin_out) noexcept;
void ds41_apply_rope_cs(float* vec, const float* cos_tbl, const float* sin_tbl, uint32_t rope_dim, bool inverse = false) noexcept;

float ds41_dot_f32(const float* a, const float* b, uint32_t n) noexcept;
void ds41_axpy_f32(float* y, const float* x, float alpha, uint32_t n) noexcept;
void ds41_dot8_f32(const float* q8, uint32_t q_stride, const float* k, uint32_t n, float out_dots[8]) noexcept;
void ds41_axpy8_mask_f32(float* o8, uint32_t o_stride, const float* v, const float alphas[8], uint8_t mask, uint32_t n) noexcept;
void ds41_argmax_f32(const float* x, uint32_t n, uint32_t& out_best_idx, float& out_best_val) noexcept;
float ds41_softmax_prob_cutoff_f32(const float* logits, uint32_t n, uint32_t target_idx, float max_l, float cutoff_delta) noexcept;

// Manifold-Constrained Hyper-Connections (mHC): mixes, pre-collapse [B,4,D] -> [B,D], post-expand -> [B,4,D].
bool ds41_hc_mixes(const float* x_stream,
                   const Ds41TensorView* hc_fn,
                   const float* hc_scale_3,
                   const float* hc_base_24,
                   uint32_t dim,
                   uint32_t B,
                   float* out_pre_4,
                   float* out_post_4,
                   float* out_comb_16);

void ds41_hc_pre(const float* x_stream, const float* pre_4, uint32_t dim, uint32_t B, float* h_out) noexcept;
void ds41_hc_post(float* x_stream, const float* branch_out, const float* comb_16, const float* post_4, uint32_t dim, uint32_t B) noexcept;

// Multi-threaded STRIXE2 SoA MoE forward pass on CPU (AVX-512 / AVX2 + OpenMP).
// Supports both hot mmap-resident experts and cold mmap-resident experts via Ds41ExpertLayer::get_expert_ptr.
void ds41_htq2_soa_moe_cpu(const Ds41ExpertLayer& layer,
                           const float* x_in,
                           const uint32_t* exp_ids,
                           const float* exp_wts,
                           uint32_t B,
                           uint32_t topk,
                           float swiglu_limit,
                           float routed_scale,
                           float* y_out);

// Runs a caller-selected slice of pre-grouped experts against pre-WHT64 rotated inputs x_rot [B, dim].
// Accumulates into y_out [B, dim] (set zero_y_first=false to combine with GPU hit results).
void ds41_htq2_soa_moe_groups_cpu(const Ds41ExpertLayer& layer,
                                  const float* x_rot,
                                  const StrixExpertGroup* groups,
                                  uint32_t ng,
                                  uint32_t B,
                                  uint32_t topk,
                                  float swiglu_limit,
                                  float* y_out,
                                  bool zero_y_first = false);

void ds41_htq1_soa_dual_multi_dot_q8_dispatch(const uint8_t* g_q1,
                                              const uint16_t* g_sc,
                                              const uint8_t* u_q1,
                                              const uint16_t* u_sc,
                                              const int8_t* const* q_ptrs,
                                              const float* const* sc_ptrs,
                                              const float* const* corr_ptrs,
                                              uint32_t cnt,
                                              size_t nb,
                                              float* out_g,
                                              float* out_u,
                                              bool use_vnni,
                                              bool force_scalar = false) noexcept;

void ds41_htq2_soa_dual_multi_dot_q8_dispatch(const uint8_t* g_q2,
                                              const uint16_t* g_sc,
                                              const uint8_t* u_q2,
                                              const uint16_t* u_sc,
                                              const int8_t* const* q_ptrs,
                                              const float* const* sc_ptrs,
                                              const float* const* corr_ptrs,
                                              uint32_t cnt,
                                              size_t nb,
                                              float* out_g,
                                              float* out_u,
                                              bool use_vnni) noexcept;

// Exact 128K (131,072-token) compressed KV + Indexer K + Sliding Window cache (<120 MB total).
struct Ds41KvPool {
    static constexpr uint32_t kDefaultMaxCtx = 131072u;
    static constexpr uint32_t kCompressKvBytesPerSlot = 288u; // fp4 group-16 + E4M3 scale
    static constexpr uint32_t kIndexKBytesPerSlot     = 68u;  // 128 x fp4 + UE8M0
    static constexpr uint32_t kDeltaBytesPerSlot      = kCompressKvBytesPerSlot + kIndexKBytesPerSlot; // 356 B
    static constexpr uint32_t kWindowBytesPerSlot     = 528u; // 512 FP8 + 16 UE8M0

    uint32_t max_ctx = kDefaultMaxCtx;
    std::array<uint32_t, 4> source_layers = {2u, 8u, 14u, 20u};

    // Slots per owner: L2, L8, L14 have max_ctx/2 (2:1 compression); L20 has max_ctx (1:1).
    std::array<std::vector<uint8_t>, 4> compress_kv;
    std::array<std::vector<uint8_t>, 4> index_k;
    std::vector<uint8_t> window_kv; // [43 * 128 * 528] = 2.91 MB

    void allocate(uint32_t ctx_len = kDefaultMaxCtx);
    size_t total_allocated_bytes() const noexcept;

    uint32_t slots_for_owner(size_t owner_idx) const noexcept;
    void write_owner_slot(size_t owner_idx,
                          uint32_t slot,
                          const uint8_t* ckv_288,
                          const uint8_t* ik_68);

    // Pack L20 (owner_idx=3) slots [slot_start .. slot_start + slot_count) into contiguous 356B/slot wire delta.
    void pack_l20_delta(uint32_t slot_start, uint16_t slot_count, std::vector<uint8_t>& out_delta) const;
    // Apply received 356B/slot wire delta into mirrored L20 storage on Stage 3 (.101).
    bool apply_l20_delta(uint32_t slot_start, uint16_t slot_count, const uint8_t* delta_bytes);
};

} // namespace strix::ds41
