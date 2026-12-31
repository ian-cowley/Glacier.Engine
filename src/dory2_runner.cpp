#include "dory2_runner.h"

#include "strix/avx512_kernels.h"
#include "arm64_neon_kernels.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <functional>
#include <limits>
#include <mutex>
#include <thread>

namespace strix {

namespace {

constexpr int32_t kDory2MaxVirtualLayers = 1024;
constexpr float   kDory2GdpL2Eps         = 1e-6f;

inline float fp16_to_f32(uint16_t h) noexcept {
    const uint32_t sign = (static_cast<uint32_t>(h & 0x8000u)) << 16;
    const uint32_t exp  = (h >> 10) & 0x1Fu;
    const uint32_t frac = h & 0x03FFu;
    uint32_t bits = 0;
    if (exp == 0u) {
        if (frac == 0u) {
            bits = sign;
        } else {
            uint32_t f = frac;
            uint32_t e = 127u - 14u;
            while ((f & 0x0400u) == 0u) {
                f <<= 1;
                --e;
            }
            f &= 0x03FFu;
            bits = sign | (e << 23) | (f << 13);
        }
    } else if (exp == 31u) {
        bits = sign | 0x7F800000u | (frac << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (frac << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

inline float bf16_to_f32(uint16_t b) noexcept {
    const uint32_t bits = static_cast<uint32_t>(b) << 16;
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

inline float silu_f32(float x) noexcept {
    return x / (1.0f + std::exp(-x));
}

inline float sigmoid_f32(float x) noexcept {
    return 1.0f / (1.0f + std::exp(-x));
}

inline float softplus_f32(float x) noexcept {
    return (x > 20.0f) ? x : std::log1p(std::exp(x));
}

void rmsnorm_f32(const float* x, const float* w, float* dst, int32_t dim, float eps) noexcept {
    double ss = 0.0;
    for (int32_t i = 0; i < dim; ++i) {
        const double v = static_cast<double>(x[i]);
        ss += v * v;
    }
    const float inv = 1.0f / std::sqrt(static_cast<float>(ss / static_cast<double>(dim)) + eps);
    if (w) {
        for (int32_t i = 0; i < dim; ++i) {
            dst[i] = x[i] * inv * w[i];
        }
    } else {
        for (int32_t i = 0; i < dim; ++i) {
            dst[i] = x[i] * inv;
        }
    }
}

void l2_norm_inplace(float* x, int32_t dim, float eps) noexcept {
    double ss = 0.0;
    for (int32_t i = 0; i < dim; ++i) {
        const double v = static_cast<double>(x[i]);
        ss += v * v;
    }
    const float inv = 1.0f / std::sqrt(static_cast<float>(ss) + eps);
    for (int32_t i = 0; i < dim; ++i) {
        x[i] *= inv;
    }
}

float vec_dot_f16_f32(const uint16_t* w_f16, const float* x, int32_t n) noexcept {
    float acc = 0.0f;
    for (int32_t i = 0; i < n; ++i) {
        acc += fp16_to_f32(w_f16[i]) * x[i];
    }
    return acc;
}

float vec_dot_q4_0_f32(const uint8_t* w_q4_0, const float* x, int32_t n) noexcept {
    if (!w_q4_0 || !x || n <= 0 || (n % 32) != 0) return 0.0f;
    const int32_t nb = n / 32;
    float acc = 0.0f;
    for (int32_t b = 0; b < nb; ++b) {
        const uint8_t* blk = w_q4_0 + static_cast<size_t>(b) * 18u;
        uint16_t d_raw = 0;
        std::memcpy(&d_raw, blk, 2);
        const float d = fp16_to_f32(d_raw);
        const uint8_t* qs = blk + 2;
        const float* xb = x + static_cast<size_t>(b) * 32u;
        float sum = 0.0f;
        for (int i = 0; i < 16; ++i) {
            const int q0 = static_cast<int>(qs[i] & 0x0Fu) - 8;
            const int q1 = static_cast<int>(qs[i] >> 4) - 8;
            sum += static_cast<float>(q0) * xb[i] + static_cast<float>(q1) * xb[i + 16];
        }
        acc += d * sum;
    }
    return acc;
}

float vec_dot_row(GgmlType type, const uint8_t* row_ptr, const float* x, int32_t k) noexcept {
    switch (type) {
        case GgmlType::F32:
            return strix::neon::vec_dot_f32(reinterpret_cast<const float*>(row_ptr), x, k);
        case GgmlType::BF16:
            return strix::neon::vec_dot_bf16_f32(reinterpret_cast<const uint16_t*>(row_ptr), x, k);
        case GgmlType::F16:
            return vec_dot_f16_f32(reinterpret_cast<const uint16_t*>(row_ptr), x, k);
        case GgmlType::Q4_0:
            return vec_dot_q4_0_f32(row_ptr, x, k);
        case GgmlType::Q8_0:
            return strix::neon::vec_dot_q8_0_f32(row_ptr, x, k);
        case GgmlType::Q4_K:
            return strix::neon::vec_dot_q4_k_f32(row_ptr, x, k);
        case GgmlType::Q5_K:
            return strix::neon::vec_dot_q5_k_f32(row_ptr, x, k);
        case GgmlType::Q6_K:
            return strix::neon::vec_dot_q6_k_f32(row_ptr, x, k);
        case GgmlType::Q2_K:
            return strix::neon::vec_dot_q2_k_f32(row_ptr, x, k);
        default:
            return 0.0f;
    }
}

void extract_embd_row_safe(const Dory2TensorView& embd, int32_t token_id, int32_t dim, float* dst) noexcept {
    const int32_t vocab = static_cast<int32_t>(embd.ne[1]);
    const int32_t tid   = (token_id >= 0 && token_id < vocab) ? token_id : 0;
    const size_t row_bytes = ggml_row_bytes(embd.type, static_cast<uint64_t>(dim));
    const uint8_t* row = embd.host_ptr + static_cast<size_t>(tid) * row_bytes;
    if (embd.type == GgmlType::F32) {
        std::memcpy(dst, row, static_cast<size_t>(dim) * sizeof(float));
        return;
    }
    if (embd.type == GgmlType::BF16) {
        const auto* src = reinterpret_cast<const uint16_t*>(row);
        for (int32_t i = 0; i < dim; ++i) dst[i] = bf16_to_f32(src[i]);
        return;
    }
    if (embd.type == GgmlType::F16) {
        const auto* src = reinterpret_cast<const uint16_t*>(row);
        for (int32_t i = 0; i < dim; ++i) dst[i] = fp16_to_f32(src[i]);
        return;
    }
    strix::avx512::extract_embedding_row(embd.type, embd.host_ptr, tid, dim, dst);
}

bool load_tensor_view(const GgufArchive& ar,
                      const std::string& name,
                      uint64_t expected_ne0,
                      uint64_t expected_ne1,
                      Dory2TensorView& out,
                      std::string* err,
                      bool required = true) {
    const GgufTensorInfo* ti = ar.find_tensor(name);
    if (!ti || !ti->host_ptr || ti->byte_size == 0) {
        if (!required) {
            out = {};
            return true;
        }
        if (err) *err = "Missing required Dory 2.0 tensor: " + name;
        return false;
    }
    if (ti->ne[0] != expected_ne0 || ti->ne[1] != expected_ne1) {
        if (err) {
            *err = "Shape mismatch for tensor '" + name + "': got ["
                 + std::to_string(ti->ne[0]) + ", " + std::to_string(ti->ne[1])
                 + "], expected [" + std::to_string(expected_ne0) + ", " + std::to_string(expected_ne1) + "]";
        }
        return false;
    }
    out.host_ptr  = ti->host_ptr;
    out.type      = ti->type;
    out.ne[0]     = ti->ne[0];
    out.ne[1]     = ti->ne[1];
    out.ne[2]     = ti->ne[2];
    out.ne[3]     = ti->ne[3];
    out.byte_size = ti->byte_size;
    return true;
}

bool load_f32_tensor(const GgufArchive& ar,
                     const std::string& name,
                     uint64_t expected_ne0,
                     uint64_t expected_ne1,
                     std::vector<float>& out,
                     std::string* err) {
    const GgufTensorInfo* ti = ar.find_tensor(name);
    if (!ti || !ti->host_ptr || ti->byte_size == 0) {
        if (err) *err = "Missing required Dory 2.0 vector tensor: " + name;
        return false;
    }
    if (ti->ne[0] != expected_ne0 || ti->ne[1] != expected_ne1) {
        if (err) {
            *err = "Shape mismatch for tensor '" + name + "': got ["
                 + std::to_string(ti->ne[0]) + ", " + std::to_string(ti->ne[1])
                 + "], expected [" + std::to_string(expected_ne0) + ", " + std::to_string(expected_ne1) + "]";
        }
        return false;
    }
    const size_t n = static_cast<size_t>(expected_ne0 * expected_ne1);
    out.resize(n);
    if (ti->type == GgmlType::F32) {
        std::memcpy(out.data(), ti->host_ptr, n * sizeof(float));
        return true;
    }
    if (ti->type == GgmlType::F16) {
        const auto* src = reinterpret_cast<const uint16_t*>(ti->host_ptr);
        for (size_t i = 0; i < n; ++i) out[i] = fp16_to_f32(src[i]);
        return true;
    }
    if (ti->type == GgmlType::BF16) {
        const auto* src = reinterpret_cast<const uint16_t*>(ti->host_ptr);
        for (size_t i = 0; i < n; ++i) out[i] = bf16_to_f32(src[i]);
        return true;
    }
    if (err) {
        *err = "Unsupported element type " + std::string(ggml_type_name(ti->type))
             + " for F32 vector tensor '" + name + "'";
    }
    return false;
}

bool load_linear(const GgufArchive& ar,
                 const std::string& prefix,
                 int64_t in_dim,
                 int64_t out_dim,
                 Dory2Linear& out,
                 std::string* err) {
    if (!load_tensor_view(ar, prefix + ".weight", static_cast<uint64_t>(in_dim), static_cast<uint64_t>(out_dim), out.weight, err)) {
        return false;
    }
    if (!load_f32_tensor(ar, prefix + ".bias", static_cast<uint64_t>(out_dim), 1, out.bias, err)) {
        return false;
    }
    return true;
}

void eval_linear_cpu(const Dory2Linear& lin, const float* x, float* y) {
    const int32_t k = static_cast<int32_t>(lin.weight.ne[0]);
    const int32_t n = static_cast<int32_t>(lin.weight.ne[1]);
    const size_t row_bytes = ggml_row_bytes(lin.weight.type, static_cast<uint64_t>(k));
    for (int32_t r = 0; r < n; ++r) {
        const uint8_t* row = lin.weight.host_ptr + static_cast<size_t>(r) * row_bytes;
        y[r] = vec_dot_row(lin.weight.type, row, x, k) + lin.bias[r];
    }
}

void parallel_for_rows(int32_t n_rows, int32_t n_threads, const std::function<void(int32_t, int32_t)>& fn) {
    if (n_rows <= 0) return;
    if (n_threads <= 1 || n_rows < 64) {
        fn(0, n_rows);
        return;
    }
    const int32_t workers = std::min(n_threads, n_rows);
    const int32_t chunk   = (n_rows + workers - 1) / workers;
    std::vector<std::thread> threads;
    threads.reserve(static_cast<size_t>(workers - 1));
    for (int32_t t = 1; t < workers; ++t) {
        const int32_t r0 = t * chunk;
        const int32_t r1 = std::min(r0 + chunk, n_rows);
        if (r0 >= r1) break;
        threads.emplace_back([&, r0, r1]() { fn(r0, r1); });
    }
    fn(0, std::min(chunk, n_rows));
    for (auto& th : threads) {
        if (th.joinable()) th.join();
    }
}

#if STRIX_HAS_METAL

bool metal_gemv_supported(GgmlType t, uint64_t k) noexcept {
    if (k == 0) return false;
    switch (t) {
        case GgmlType::F32:
        case GgmlType::BF16:
            return true;
        case GgmlType::Q8_0:
            return (k % 32u) == 0u;
        case GgmlType::Q4_K:
        case GgmlType::Q5_K:
        case GgmlType::Q6_K:
            return (k % 256u) == 0u;
        default:
            return false;
    }
}

std::string resolve_metal_shader_dir(const std::string& override_dir) {
    namespace fs = std::filesystem;
    std::vector<std::string> cands;
    if (!override_dir.empty()) cands.push_back(override_dir);
#ifdef STRIX_DEFAULT_METAL_SHADER_DIR
    if (std::strlen(STRIX_DEFAULT_METAL_SHADER_DIR) > 0) {
        cands.emplace_back(STRIX_DEFAULT_METAL_SHADER_DIR);
    }
#endif
    cands.emplace_back("metal_shaders");
    cands.emplace_back("build/metal_shaders");
    cands.emplace_back("backends/apple/shaders");
    cands.emplace_back("../backends/apple/shaders");
    for (const auto& d : cands) {
        std::error_code ec;
        if (fs::exists(fs::path(d) / "gemv_q4_k.metal", ec)) {
            return d;
        }
    }
    return {};
}

// Inline MSL 3.1/4 kernels for Dory 2.0 (all <= 8 KiB threadgroup memory, <= 32 KiB Apple cap).
static const char* const kDory2MslSource = R"MSL(
#include <metal_stdlib>
#include <metal_simdgroup>
using namespace metal;

struct Dory2RmsNormParams {
    uint D;
    uint B;
    float eps;
    uint has_cond;
};

// RMSNorm(x, w, eps), optionally followed by y = y * scale + beta.
// Dispatch: threadgroups = (1, B, 1), threads = (128, 1, 1).
kernel void dory2_rmsnorm_affine(
    constant Dory2RmsNormParams& pc [[buffer(0)]],
    const device float* x           [[buffer(1)]],
    const device float* w           [[buffer(2)]],
    const device float* scale       [[buffer(3)]],
    const device float* beta        [[buffer(4)]],
    device float*       dst         [[buffer(5)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]])
{
    uint bi = tgid.y;
    if (bi >= pc.B) return;
    const device float* xb = x + ulong(bi) * ulong(pc.D);
    device float*       yb = dst + ulong(bi) * ulong(pc.D);

    float ss = 0.0f;
    for (uint i = tid; i < pc.D; i += 128u) {
        float v = xb[i];
        ss += v * v;
    }
    ss = simd_sum(ss);
    threadgroup float sg_sums[4];
    if (lane == 0u) sg_sums[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = sg_sums[0] + sg_sums[1] + sg_sums[2] + sg_sums[3];
    float inv = rsqrt(total / float(pc.D) + pc.eps);

    if (pc.has_cond != 0u) {
        for (uint i = tid; i < pc.D; i += 128u) {
            float y = xb[i] * inv * w[i];
            yb[i] = y * scale[i] + beta[i];
        }
    } else {
        for (uint i = tid; i < pc.D; i += 128u) {
            yb[i] = xb[i] * inv * w[i];
        }
    }
}

struct Dory2EntryMixParams {
    uint D;
    uint B;
    float eps;
    uint flags; // bit 0: is_k0, bit 1: has_input_mix
};

// Computes loop_input = state + input_h.
// If is_k0: cur = loop_input.
// Else:     cur = rmsnorm(loop_input, norm_w, eps) * entry_scale + entry_beta + (has_input_mix ? input_h * input_mix : 0).
// Dispatch: threadgroups = (1, B, 1), threads = (128, 1, 1).
kernel void dory2_entry_mix(
    constant Dory2EntryMixParams& pc [[buffer(0)]],
    const device float* state        [[buffer(1)]],
    const device float* input_h      [[buffer(2)]],
    const device float* norm_w       [[buffer(3)]],
    const device float* entry_scale  [[buffer(4)]],
    const device float* entry_beta   [[buffer(5)]],
    const device float* input_mix    [[buffer(6)]],
    device float*       loop_input   [[buffer(7)]],
    device float*       cur_out      [[buffer(8)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]])
{
    uint bi = tgid.y;
    if (bi >= pc.B) return;
    ulong base = ulong(bi) * ulong(pc.D);
    const device float* sb = state + base;
    const device float* hb = input_h + base;
    device float*       lb = loop_input + base;
    device float*       cb = cur_out + base;

    if ((pc.flags & 1u) != 0u) {
        for (uint i = tid; i < pc.D; i += 128u) {
            float v = sb[i] + hb[i];
            lb[i] = v;
            cb[i] = v;
        }
        return;
    }

    float ss = 0.0f;
    for (uint i = tid; i < pc.D; i += 128u) {
        float v = sb[i] + hb[i];
        lb[i] = v;
        ss += v * v;
    }
    ss = simd_sum(ss);
    threadgroup float sg_sums[4];
    if (lane == 0u) sg_sums[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = sg_sums[0] + sg_sums[1] + sg_sums[2] + sg_sums[3];
    float inv = rsqrt(total / float(pc.D) + pc.eps);

    bool do_mix = ((pc.flags & 2u) != 0u);
    for (uint i = tid; i < pc.D; i += 128u) {
        float y = lb[i] * inv * norm_w[i];
        y = y * entry_scale[i] + entry_beta[i];
        if (do_mix) y += hb[i] * input_mix[i];
        cb[i] = y;
    }
}

struct Dory2VecParams {
    uint D;
    uint B;
    uint flags;
    uint _pad;
};

kernel void dory2_copy_vec(
    constant Dory2VecParams& pc [[buffer(0)]],
    const device float* src     [[buffer(1)]],
    device float*       dst     [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    uint total = pc.D * pc.B;
    if (gid < total) dst[gid] = src[gid];
}

// dst[bi, i] = a[bi, i] * b[i] (broadcast b across B)
kernel void dory2_mul_vec(
    constant Dory2VecParams& pc [[buffer(0)]],
    device float*       a       [[buffer(1)]],
    const device float* b       [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    uint total = pc.D * pc.B;
    if (gid >= total) return;
    uint col = gid % pc.D;
    a[gid] = a[gid] * b[col];
}

// In-place relu(x)^2
kernel void dory2_relu2(
    constant Dory2VecParams& pc [[buffer(0)]],
    device float* x             [[buffer(1)]],
    uint gid [[thread_position_in_grid]])
{
    uint total = pc.D * pc.B;
    if (gid >= total) return;
    float v = max(x[gid], 0.0f);
    x[gid] = v * v;
}

// dst[bi, i] = residual[bi, i] + (has_gate ? x[bi, i] * gate[i] : x[bi, i])
kernel void dory2_residual_gate_add(
    constant Dory2VecParams& pc [[buffer(0)]],
    const device float* residual [[buffer(1)]],
    const device float* x        [[buffer(2)]],
    const device float* gate     [[buffer(3)]],
    device float*       dst      [[buffer(4)]],
    uint gid [[thread_position_in_grid]])
{
    uint total = pc.D * pc.B;
    if (gid >= total) return;
    float v = x[gid];
    if (pc.flags != 0u) {
        v *= gate[gid % pc.D];
    }
    dst[gid] = residual[gid] + v;
}

// Recurrent loop state update:
//   beta = sigmoid(upd_raw + upd_bias) * alpha_sp
//   new_s = state + beta * (cur - state)
//   state = state + (new_s - state) * exit_gate
kernel void dory2_state_update(
    constant Dory2VecParams& pc [[buffer(0)]],
    device float*       state     [[buffer(1)]],
    const device float* cur       [[buffer(2)]],
    const device float* upd_raw   [[buffer(3)]],
    const device float* upd_bias  [[buffer(4)]],
    const device float* alpha_sp  [[buffer(5)]],
    const device float* exit_gate [[buffer(6)]],
    uint gid [[thread_position_in_grid]])
{
    uint total = pc.D * pc.B;
    if (gid >= total) return;
    uint col = gid % pc.D;
    float s = state[gid];
    float c = cur[gid];
    float u = upd_raw[gid] + upd_bias[col];
    float beta = (1.0f / (1.0f + exp(-u))) * alpha_sp[col];
    float new_s = s + beta * (c - s);
    state[gid] = s + (new_s - s) * exit_gate[col];
}

struct Dory2KvStoreParams {
    uint kv_dim;
    uint B;
    uint start_pos;
    uint _pad;
};

kernel void dory2_kv_store(
    constant Dory2KvStoreParams& pc [[buffer(0)]],
    const device float* k_in        [[buffer(1)]],
    const device float* v_in        [[buffer(2)]],
    device float*       k_cache     [[buffer(3)]],
    device float*       v_cache     [[buffer(4)]],
    uint gid [[thread_position_in_grid]])
{
    uint total = pc.kv_dim * pc.B;
    if (gid >= total) return;
    uint bi  = gid / pc.kv_dim;
    uint col = gid % pc.kv_dim;
    ulong dst_idx = ulong(pc.start_pos + bi) * ulong(pc.kv_dim) + ulong(col);
    k_cache[dst_idx] = k_in[gid];
    v_cache[dst_idx] = v_in[gid];
}

struct Dory2AttnParams {
    uint n_heads;
    uint n_kv_heads;
    uint head_dim;
    uint start_pos;
    uint B;
    float scale;
    uint _pad0;
    uint _pad1;
};

// Causal NoPE GQA Attention (supports head_dim <= 256 in registers).
// Dispatch: threadgroups = (n_heads, B, 1), threads = (32, 1, 1).
kernel void dory2_nope_gqa_attn(
    constant Dory2AttnParams& pc [[buffer(0)]],
    const device float* q        [[buffer(1)]],
    const device float* k_cache  [[buffer(2)]],
    const device float* v_cache  [[buffer(3)]],
    device float*       out      [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]])
{
    uint h  = tgid.x;
    uint bi = tgid.y;
    if (h >= pc.n_heads || bi >= pc.B) return;

    uint gqa_ratio = pc.n_heads / pc.n_kv_heads;
    uint kvh       = h / gqa_ratio;
    uint kv_dim    = pc.n_kv_heads * pc.head_dim;
    uint kv_len    = pc.start_pos + bi + 1u;

    const device float* q_ptr = q + (ulong(bi) * ulong(pc.n_heads) + ulong(h)) * ulong(pc.head_dim);
    float q_reg[8];
    float acc[8];
    uint n_iters = (pc.head_dim + 31u) / 32u;
    for (uint r = 0u; r < n_iters; ++r) {
        uint d = lane + r * 32u;
        q_reg[r] = (d < pc.head_dim) ? q_ptr[d] : 0.0f;
        acc[r]   = 0.0f;
    }

    float m_cur = -1e30f;
    float l_cur = 0.0f;
    for (uint t = 0u; t < kv_len; ++t) {
        ulong kv_off = ulong(t) * ulong(kv_dim) + ulong(kvh) * ulong(pc.head_dim);
        const device float* kt = k_cache + kv_off;
        const device float* vt = v_cache + kv_off;
        float dot_qk = 0.0f;
        for (uint r = 0u; r < n_iters; ++r) {
            uint d = lane + r * 32u;
            if (d < pc.head_dim) dot_qk += q_reg[r] * kt[d];
        }
        float score = simd_sum(dot_qk) * pc.scale;
        float m_new = max(m_cur, score);
        float alpha = exp(m_cur - m_new);
        float p     = exp(score - m_new);
        l_cur = l_cur * alpha + p;
        for (uint r = 0u; r < n_iters; ++r) {
            uint d = lane + r * 32u;
            float vv = (d < pc.head_dim) ? vt[d] : 0.0f;
            acc[r] = acc[r] * alpha + p * vv;
        }
        m_cur = m_new;
    }

    float inv_l = (l_cur > 0.0f) ? (1.0f / l_cur) : 0.0f;
    device float* o_ptr = out + (ulong(bi) * ulong(pc.n_heads) + ulong(h)) * ulong(pc.head_dim);
    for (uint r = 0u; r < n_iters; ++r) {
        uint d = lane + r * 32u;
        if (d < pc.head_dim) o_ptr[d] = acc[r] * inv_l;
    }
}

struct Dory2GdpConvParams {
    uint m_vd;
    uint m_kd;
    uint kd;
    uint d_conv;
    uint B;
    uint _pad0;
    uint _pad1;
    uint _pad2;
};

// Causal depthwise conv1d + SiLU on concat(v_proj, k_proj, q_proj) sequentially across bi=0..B-1.
// Dispatch: threadgroups = ((cd + 127) / 128, 1, 1), threads = (128, 1, 1).
kernel void dory2_gdp_conv_silu(
    constant Dory2GdpConvParams& pc [[buffer(0)]],
    const device float* v_proj      [[buffer(1)]],
    const device float* k_proj      [[buffer(2)]],
    const device float* q_proj      [[buffer(3)]],
    device float*       conv_state  [[buffer(4)]], // [cd, d_conv - 1]
    const device float* conv_w      [[buffer(5)]], // [cd, d_conv]
    device float*       conv_out    [[buffer(6)]], // [B, cd]
    uint c [[thread_position_in_grid]])
{
    uint cd = pc.m_vd + pc.m_kd + pc.kd;
    if (c >= cd) return;

    uint hist = pc.d_conv - 1u;
    device float* st = conv_state + ulong(c) * ulong(hist);
    const device float* cw = conv_w + ulong(c) * ulong(pc.d_conv);

    for (uint bi = 0u; bi < pc.B; ++bi) {
        float x_cur = 0.0f;
        if (c < pc.m_vd) {
            x_cur = v_proj[ulong(bi) * ulong(pc.m_vd) + ulong(c)];
        } else if (c < pc.m_vd + pc.m_kd) {
            x_cur = k_proj[ulong(bi) * ulong(pc.m_kd) + ulong(c - pc.m_vd)];
        } else {
            x_cur = q_proj[ulong(bi) * ulong(pc.kd) + ulong(c - pc.m_vd - pc.m_kd)];
        }
        float sum = 0.0f;
        for (uint t = 0u; t < hist; ++t) {
            sum += st[t] * cw[t];
        }
        sum += x_cur * cw[hist];
        for (uint t = 0u; t + 1u < hist; ++t) {
            st[t] = st[t + 1u];
        }
        if (hist > 0u) st[hist - 1u] = x_cur;
        conv_out[ulong(bi) * ulong(cd) + ulong(c)] = sum / (1.0f + exp(-sum));
    }
}

struct Dory2GdpL2Params {
    uint cd;
    uint offset;
    uint n_vecs;
    uint sk;
    uint B;
    float eps;
    uint _pad0;
    uint _pad1;
};

// In-place L2 normalization on K and Q slices of conv_out.
// Dispatch: threadgroups = (n_vecs, B, 1), threads = (32, 1, 1).
kernel void dory2_gdp_l2_norm(
    constant Dory2GdpL2Params& pc [[buffer(0)]],
    device float* conv_out        [[buffer(1)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]])
{
    uint v  = tgid.x;
    uint bi = tgid.y;
    if (v >= pc.n_vecs || bi >= pc.B) return;

    device float* ptr = conv_out + ulong(bi) * ulong(pc.cd) + ulong(pc.offset) + ulong(v) * ulong(pc.sk);
    float ss = 0.0f;
    for (uint i = lane; i < pc.sk; i += 32u) {
        float val = ptr[i];
        ss += val * val;
    }
    float inv = rsqrt(simd_sum(ss) + pc.eps);
    for (uint i = lane; i < pc.sk; i += 32u) {
        ptr[i] *= inv;
    }
}

struct Dory2GdpRecParams {
    uint sk;
    uint sv;
    uint hv;
    uint hk;
    uint m;
    uint B;
    uint cd;
    uint _pad;
};

// Gated DeltaProduct m-step Householder recurrence per value head h = 0..hv-1.
// Keeps state S_h[sv, sk] in 8 KiB threadgroup SRAM when sk * sv <= 2048 (Dory 2.0 4B: 64*32 = 2048).
// Dispatch: threadgroups = (hv, 1, 1), threads = (32, 1, 1).
kernel void dory2_gdp_recurrence(
    constant Dory2GdpRecParams& pc [[buffer(0)]],
    const device float* conv_out   [[buffer(1)]],
    const device float* alpha_raw  [[buffer(2)]],
    const device float* ssm_dt     [[buffer(3)]],
    const device float* ssm_a      [[buffer(4)]],
    const device float* beta_raw   [[buffer(5)]],
    device float*       state      [[buffer(6)]], // [hv, sv, sk]
    device float*       gdp_out    [[buffer(7)]], // [B, vd]
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]])
{
    uint h = tgid.x;
    if (h >= pc.hv) return;

    uint sk = pc.sk;
    uint sv = pc.sv;
    uint vd = pc.hv * sv;
    uint kd = pc.hk * sk;
    uint ihk = h / (pc.hv / pc.hk);
    float q_scale = rsqrt(float(sk));

    uint s_elems = sv * sk;
    device float* s_global = state + ulong(h) * ulong(s_elems);

    threadgroup float tg_s[2048];
    bool use_tg = (s_elems <= 2048u);
    if (use_tg) {
        for (uint idx = lane; idx < s_elems; idx += 32u) {
            tg_s[idx] = s_global[idx];
        }
    }

    for (uint bi = 0u; bi < pc.B; ++bi) {
        float a_val = alpha_raw[ulong(bi) * ulong(pc.hv) + ulong(h)] + ssm_dt[h];
        float sp_a  = (a_val > 20.0f) ? a_val : log(1.0f + exp(a_val));
        float decay = exp(sp_a * ssm_a[h]);

        const device float* c_bi = conv_out + ulong(bi) * ulong(pc.cd);
        const device float* b_bi = beta_raw + ulong(bi) * ulong(pc.m * pc.hv);

        for (uint s = 0u; s < pc.m; ++s) {
            float b_raw    = b_bi[ulong(s) * ulong(pc.hv) + ulong(h)];
            float beta_val = 1.0f / (1.0f + exp(-b_raw));
            const device float* v_ptr = c_bi + ulong(s) * ulong(vd) + ulong(h) * ulong(sv);
            const device float* k_ptr = c_bi + ulong(pc.m) * ulong(vd) + ulong(s) * ulong(kd) + ulong(ihk) * ulong(sk);

            if (use_tg) {
                for (uint j = 0u; j < sv; ++j) {
                    uint row_off = j * sk;
                    float dot_sk = 0.0f;
                    for (uint i = lane; i < sk; i += 32u) {
                        float sv_val = tg_s[row_off + i];
                        if (s == 0u) {
                            sv_val *= decay;
                            tg_s[row_off + i] = sv_val;
                        }
                        dot_sk += sv_val * k_ptr[i];
                    }
                    float pred = simd_sum(dot_sk);
                    float delta = (v_ptr[j] - pred) * beta_val;
                    for (uint i = lane; i < sk; i += 32u) {
                        tg_s[row_off + i] += delta * k_ptr[i];
                    }
                }
            } else {
                for (uint j = 0u; j < sv; ++j) {
                    uint row_off = j * sk;
                    float dot_sk = 0.0f;
                    for (uint i = lane; i < sk; i += 32u) {
                        float sv_val = s_global[row_off + i];
                        if (s == 0u) {
                            sv_val *= decay;
                            s_global[row_off + i] = sv_val;
                        }
                        dot_sk += sv_val * k_ptr[i];
                    }
                    float pred = simd_sum(dot_sk);
                    float delta = (v_ptr[j] - pred) * beta_val;
                    for (uint i = lane; i < sk; i += 32u) {
                        s_global[row_off + i] += delta * k_ptr[i];
                    }
                }
            }
        }

        const device float* q_ptr = c_bi + ulong(pc.m) * ulong(vd + kd) + ulong(ihk) * ulong(sk);
        device float* o_ptr = gdp_out + ulong(bi) * ulong(vd) + ulong(h) * ulong(sv);
        for (uint j = 0u; j < sv; ++j) {
            uint row_off = j * sk;
            float dot_sq = 0.0f;
            for (uint i = lane; i < sk; i += 32u) {
                float sv_val = use_tg ? tg_s[row_off + i] : s_global[row_off + i];
                dot_sq += sv_val * q_ptr[i];
            }
            float out_j = simd_sum(dot_sq) * q_scale;
            if (lane == 0u) o_ptr[j] = out_j;
        }
    }

    if (use_tg) {
        for (uint idx = lane; idx < s_elems; idx += 32u) {
            s_global[idx] = tg_s[idx];
        }
    }
}

struct Dory2GdpNormParams {
    uint vd;
    uint hk;
    uint B;
    float eps;
};

// Gate-then-Group-RMSNorm:
//   val = gdp_out * silu(z)
//   reshape [vd] -> [hk, vd/hk], rmsnorm each group, multiply by ssm_norm[vd].
// Dispatch: threadgroups = (hk, B, 1), threads = (128, 1, 1).
kernel void dory2_gdp_gate_group_rmsnorm(
    constant Dory2GdpNormParams& pc [[buffer(0)]],
    const device float* gdp_out     [[buffer(1)]],
    const device float* z           [[buffer(2)]],
    const device float* ssm_norm    [[buffer(3)]],
    device float*       dst         [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]])
{
    uint g  = tgid.x;
    uint bi = tgid.y;
    if (g >= pc.hk || bi >= pc.B) return;

    uint gsz  = pc.vd / pc.hk;
    ulong base = ulong(bi) * ulong(pc.vd) + ulong(g) * ulong(gsz);
    uint wbase = g * gsz;

    float ss = 0.0f;
    for (uint i = tid; i < gsz; i += 128u) {
        float zv = z[base + i];
        float v  = gdp_out[base + i] * (zv / (1.0f + exp(-zv)));
        dst[base + i] = v;
        ss += v * v;
    }
    ss = simd_sum(ss);
    threadgroup float sg_sums[4];
    if (lane == 0u) sg_sums[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = sg_sums[0] + sg_sums[1] + sg_sums[2] + sg_sums[3];
    float inv = rsqrt(total / float(gsz) + pc.eps);

    for (uint i = tid; i < gsz; i += 128u) {
        dst[base + i] = dst[base + i] * inv * ssm_norm[wbase + i];
    }
}
)MSL";

struct MtlGemvParams {
    uint32_t K;
    uint32_t N;
    uint32_t B;
    uint32_t flags;
};

struct MtlRmsNormParams {
    uint32_t D;
    uint32_t B;
    float    eps;
    uint32_t has_cond;
};

struct MtlEntryMixParams {
    uint32_t D;
    uint32_t B;
    float    eps;
    uint32_t flags;
};

struct MtlVecParams {
    uint32_t D;
    uint32_t B;
    uint32_t flags;
    uint32_t pad;
};

struct MtlKvStoreParams {
    uint32_t kv_dim;
    uint32_t B;
    uint32_t start_pos;
    uint32_t pad;
};

struct MtlAttnParams {
    uint32_t n_heads;
    uint32_t n_kv_heads;
    uint32_t head_dim;
    uint32_t start_pos;
    uint32_t B;
    float    scale;
    uint32_t pad0;
    uint32_t pad1;
};

struct MtlGdpConvParams {
    uint32_t m_vd;
    uint32_t m_kd;
    uint32_t kd;
    uint32_t d_conv;
    uint32_t B;
    uint32_t pad0;
    uint32_t pad1;
    uint32_t pad2;
};

struct MtlGdpL2Params {
    uint32_t cd;
    uint32_t offset;
    uint32_t n_vecs;
    uint32_t sk;
    uint32_t B;
    float    eps;
    uint32_t pad0;
    uint32_t pad1;
};

struct MtlGdpRecParams {
    uint32_t sk;
    uint32_t sv;
    uint32_t hv;
    uint32_t hk;
    uint32_t m;
    uint32_t B;
    uint32_t cd;
    uint32_t pad;
};

struct MtlGdpNormParams {
    uint32_t vd;
    uint32_t hk;
    uint32_t B;
    float    eps;
};

#endif // STRIX_HAS_METAL

} // namespace

// ============================================================================
// Dory2Config
// ============================================================================

bool Dory2Config::rebuild_virtual_schedule(std::string* err) {
    if (n_recurrent <= 0 || num_loops <= 0 || max_loops <= 0) {
        if (err) *err = "Invalid Dory 2.0 recurrence counts (n_recurrent, num_loops, max_loops must be > 0)";
        return false;
    }
    const uint64_t nv = static_cast<uint64_t>(n_input)
                      + static_cast<uint64_t>(n_recurrent) * static_cast<uint64_t>(num_loops)
                      + static_cast<uint64_t>(n_output);
    if (nv == 0 || nv > static_cast<uint64_t>(kDory2MaxVirtualLayers)) {
        if (err) *err = "Dory 2.0 virtual layer count out of bounds: " + std::to_string(nv);
        return false;
    }
    n_virtual = static_cast<int32_t>(nv);
    physical_layer.clear();
    loop_index.clear();
    physical_layer.reserve(n_virtual);
    loop_index.reserve(n_virtual);

    for (int32_t i = 0; i < n_input; ++i) {
        physical_layer.push_back(i);
        loop_index.push_back(-1);
    }
    for (int32_t k = 0; k < num_loops; ++k) {
        for (int32_t i = 0; i < n_recurrent; ++i) {
            physical_layer.push_back(n_input + i);
            loop_index.push_back(k);
        }
    }
    for (int32_t i = 0; i < n_output; ++i) {
        physical_layer.push_back(n_input + n_recurrent + i);
        loop_index.push_back(num_loops - 1);
    }

    // Build compact KV and GDP slot indices.
    // Attention KV: shared per physical layer p when `last_loop` on recurrent '*' layers, else per virtual layer.
    // GDP conv & recurrent state: ALWAYS per virtual layer.
    attn_cache_slot.assign(n_virtual, -1);
    gdp_state_slot.assign(n_virtual, -1);
    std::vector<int32_t> phys_attn_slot(static_cast<size_t>(n_physical), -1);
    n_attn_kv_slots = 0;
    n_gdp_slots     = 0;

    for (int32_t il = 0; il < n_virtual; ++il) {
        const int32_t p = physical_layer[il];
        const char kind = layer_pattern[static_cast<size_t>(p)];
        if (kind == '*') {
            const bool is_recurrent_attn = (p >= n_input && p < n_input + n_recurrent);
            if (is_recurrent_attn && kv_cache_mode == Dory2KvCacheMode::LastLoop) {
                if (phys_attn_slot[p] < 0) {
                    phys_attn_slot[p] = n_attn_kv_slots++;
                }
                attn_cache_slot[il] = phys_attn_slot[p];
            } else {
                attn_cache_slot[il] = n_attn_kv_slots++;
            }
        } else if (kind == 'M') {
            gdp_state_slot[il] = n_gdp_slots++;
        }
    }
    return true;
}

bool Dory2Config::from_archive(const GgufArchive& archive,
                               int32_t max_seq_len,
                               int32_t max_batch,
                               int32_t num_loops_override,
                               int32_t kv_mode_override,
                               Dory2Config& out_cfg,
                               std::string* err) {
    const std::string arch = archive.get_str("general.architecture", "");
    if (arch != "dory2") {
        if (err) *err = "Expected general.architecture == 'dory2', got '" + arch + "'";
        return false;
    }

    Dory2Config c{};
    c.n_physical        = static_cast<int32_t>(archive.get_u32("dory2.block_count", 0));
    c.n_input           = static_cast<int32_t>(archive.get_u32("dory2.input_layer_count", 0));
    c.n_recurrent       = static_cast<int32_t>(archive.get_u32("dory2.recurrent_layer_count", 0));
    c.n_output          = static_cast<int32_t>(archive.get_u32("dory2.output_layer_count", 0));
    c.default_num_loops = static_cast<int32_t>(archive.get_u32("dory2.num_loops", 0));
    c.max_loops         = static_cast<int32_t>(archive.get_u32("dory2.loop_conditioning.max_loops", 0));
    const int32_t raw_loops = (num_loops_override > 0) ? num_loops_override : c.default_num_loops;
    c.num_loops         = (c.max_loops > 0 && raw_loops > 0)
        ? Dory2Config::clamp_num_loops(raw_loops, c.max_loops)
        : raw_loops;
    c.layer_pattern     = archive.get_str("dory2.layer_pattern", "");

    const std::string kv_mode_str = archive.get_str("dory2.recurrent_kv_cache_mode", "");
    if (kv_mode_str != "per_loop" && kv_mode_str != "last_loop") {
        if (err) *err = "Dory 2.0 dory2.recurrent_kv_cache_mode must be 'per_loop' or 'last_loop', got '" + kv_mode_str + "'";
        return false;
    }
    c.kv_cache_mode = (kv_mode_str == "last_loop") ? Dory2KvCacheMode::LastLoop : Dory2KvCacheMode::PerLoop;
    if (kv_mode_override == 0) {
        c.kv_cache_mode = Dory2KvCacheMode::PerLoop;
    } else if (kv_mode_override == 1) {
        c.kv_cache_mode = Dory2KvCacheMode::LastLoop;
    }

    c.d_model        = static_cast<int32_t>(archive.get_u32("dory2.embedding_length", 0));
    c.ffn_dim        = static_cast<int32_t>(archive.get_u32("dory2.feed_forward_length", 0));
    c.context_length = static_cast<int32_t>(archive.get_u32("dory2.context_length", 262144));
    c.n_heads        = static_cast<int32_t>(archive.get_u32("dory2.attention.head_count", 0));
    c.n_kv_heads     = static_cast<int32_t>(archive.get_u32("dory2.attention.head_count_kv", 0));
    const int32_t hk_dim = static_cast<int32_t>(archive.get_u32("dory2.attention.key_length", 0));
    const int32_t hv_dim = static_cast<int32_t>(archive.get_u32("dory2.attention.value_length", 0));
    c.head_dim       = hk_dim;
    c.rms_eps        = archive.get_f32("dory2.attention.layer_norm_rms_epsilon", 1e-5f);

    c.n_cond         = static_cast<int32_t>(archive.get_u32("dory2.loop_conditioning.hidden_size", 0));
    c.adapter_rank   = static_cast<int32_t>(archive.get_u32("dory2.loop_adapter_rank", 0));
    c.input_mixing   = archive.get_bool("dory2.loop_input_mixing", false);

    c.ssm_d_conv        = static_cast<int32_t>(archive.get_u32("dory2.ssm.conv_kernel", 0));
    c.ssm_d_inner       = static_cast<int32_t>(archive.get_u32("dory2.ssm.inner_size", 0));
    c.ssm_d_state       = static_cast<int32_t>(archive.get_u32("dory2.ssm.state_size", 0));
    c.ssm_dt_rank       = static_cast<int32_t>(archive.get_u32("dory2.ssm.time_step_rank", 0));
    c.ssm_n_group       = static_cast<int32_t>(archive.get_u32("dory2.ssm.group_count", 0));
    c.ssm_n_householder = static_cast<int32_t>(archive.get_u32("dory2.ssm.householder_count", 0));

    // Validate recurrence metadata (mirrors llama_model_dory2::load_arch_hparams)
    const uint64_t sum_phys = static_cast<uint64_t>(c.n_input)
                            + static_cast<uint64_t>(c.n_recurrent)
                            + static_cast<uint64_t>(c.n_output);
    if (c.n_physical <= 0 || sum_phys != static_cast<uint64_t>(c.n_physical) ||
        c.layer_pattern.size() != static_cast<size_t>(c.n_physical) ||
        c.layer_pattern.find_first_not_of("M*-") != std::string::npos ||
        c.n_recurrent <= 0 || c.default_num_loops <= 0 || c.num_loops <= 0 || c.max_loops <= 0 ||
        c.d_model <= 0 || c.n_cond <= 0 || (c.n_cond % 2) != 0 ||
        c.n_cond > c.d_model || c.adapter_rank < 0 || c.adapter_rank > c.d_model) {
        if (err) *err = "Invalid Dory 2.0 recurrence metadata";
        return false;
    }

    // Validate attention & GDP dimensions
    if (c.n_heads <= 0 || c.n_kv_heads <= 0 || (c.n_heads % c.n_kv_heads) != 0 ||
        c.ffn_dim <= 0 || hk_dim <= 0 || hk_dim != hv_dim ||
        c.ssm_dt_rank <= 0 || c.ssm_n_group <= 0 || (c.ssm_dt_rank % c.ssm_n_group) != 0 ||
        c.ssm_d_inner <= 0 || (c.ssm_d_inner % c.ssm_dt_rank) != 0 ||
        c.ssm_d_state <= 0 || c.ssm_n_householder <= 0 || c.ssm_n_householder > 16 ||
        c.ssm_d_conv < 2 || !(c.rms_eps > 0.0f && std::isfinite(c.rms_eps))) {
        if (err) *err = "Invalid Dory 2.0 attention/GDP dimensions";
        return false;
    }

    const uint64_t conv_dim = static_cast<uint64_t>(c.ssm_n_householder) * static_cast<uint64_t>(c.ssm_d_inner)
                            + static_cast<uint64_t>(c.ssm_n_householder + 1)
                              * static_cast<uint64_t>(c.ssm_n_group) * static_cast<uint64_t>(c.ssm_d_state);
    if (conv_dim > std::numeric_limits<uint32_t>::max() / static_cast<uint32_t>(c.ssm_d_conv - 1) ||
        static_cast<uint64_t>(c.ssm_d_state) * static_cast<uint64_t>(c.ssm_d_inner) > std::numeric_limits<uint32_t>::max()) {
        if (err) *err = "Dory 2.0 recurrent state dimensions overflow";
        return false;
    }

    // Vocab size from token_embd.weight
    if (const GgufTensorInfo* emb = archive.find_tensor("token_embd.weight")) {
        c.vocab_size = static_cast<int32_t>(emb->ne[1]);
    }
    if (c.vocab_size <= 0) {
        c.vocab_size = static_cast<int32_t>(archive.get_str_arr("tokenizer.ggml.tokens").size());
    }
    if (c.vocab_size <= 0) {
        if (err) *err = "Unable to determine Dory 2.0 vocab_size";
        return false;
    }

    c.max_seq_len = std::clamp(max_seq_len > 0 ? max_seq_len : 8192, 64, std::max(64, c.context_length));
    c.max_batch   = std::clamp(max_batch > 0 ? max_batch : 512, 1, 2048);

    if (!c.rebuild_virtual_schedule(err)) {
        return false;
    }
    out_cfg = std::move(c);
    return true;
}

// ============================================================================
// Dory2Runner Lifecycle
// ============================================================================

Dory2Runner::~Dory2Runner() {
    destroy();
}

const char* Dory2Runner::execution_backend() const noexcept {
    if (metal_ready_) return "Metal 4";
    return "CPU";
}

bool Dory2Runner::init(const Dory2LoadOptions& opts,
                       const std::string& model_gguf_path,
                       std::string* err) {
    destroy();
    if (!weights_.archive.open(model_gguf_path, err)) {
        return false;
    }
    return init_loaded_archive(opts, err);
}

bool Dory2Runner::init_from_buffer(const Dory2LoadOptions& opts,
                                   const uint8_t* gguf_data,
                                   size_t gguf_size,
                                   std::string* err) {
    destroy();
    if (!weights_.archive.open_buffer(gguf_data, gguf_size, err)) {
        return false;
    }
    return init_loaded_archive(opts, err);
}

bool Dory2Runner::init_loaded_archive(const Dory2LoadOptions& opts, std::string* err) {
    opts_ = opts;
    if (!Dory2Config::from_archive(weights_.archive,
                                   opts.max_seq_len,
                                   opts.max_batch,
                                   opts.num_loops,
                                   opts.kv_cache_mode,
                                   weights_.cfg,
                                   err)) {
        destroy();
        return false;
    }
    set_early_exit(opts.early_exit_tau, opts.early_exit_min_loops);

    if (weights_.archive.has_kv("tokenizer.ggml.tokens")) {
        std::string terr;
        if (!tokenizer_.init(weights_.archive, &terr)) {
            if (err) *err = "Dory 2.0 tokenizer init failed: " + terr;
            destroy();
            return false;
        }
    }

    if (!load_weights(err)) {
        destroy();
        return false;
    }

    const int32_t hw = static_cast<int32_t>(std::thread::hardware_concurrency());
    num_threads_ = (opts.num_threads > 0) ? opts.num_threads : std::max<int32_t>(1, std::min<int32_t>(hw > 0 ? hw : 4, 16));

#if STRIX_HAS_METAL
    if (!opts.force_cpu && MetalRuntime::is_available()) {
        std::string merr;
        if (init_metal_backend(&merr)) {
            metal_ready_ = true;
        } else {
            std::fprintf(stderr, "[dory2] Metal backend unavailable (%s); falling back to CPU\n", merr.c_str());
            destroy_metal_backend();
            metal_ready_ = false;
        }
    }
#endif

    if (!rebuild_runtime_state(err)) {
        destroy();
        return false;
    }

    initialized_ = true;
    return true;
}

void Dory2Runner::destroy() {
#if STRIX_HAS_METAL
    destroy_metal_backend();
#endif
    metal_ready_ = false;
    initialized_ = false;
    cur_pos_     = 0;
    attn_kv_.clear();
    gdp_states_.clear();
    cond_ = {};
    weights_.blocks.clear();
    weights_.archive.close();
    weights_ = {};
}

bool Dory2Runner::load_weights(std::string* err) {
    const auto& ar = weights_.archive;
    const auto& c  = weights_.cfg;

    if (!load_tensor_view(ar, "token_embd.weight", static_cast<uint64_t>(c.d_model), static_cast<uint64_t>(c.vocab_size), weights_.tok_embd, err)) {
        return false;
    }
    if (!load_f32_tensor(ar, "output_norm.weight", static_cast<uint64_t>(c.d_model), 1, weights_.output_norm, err)) {
        return false;
    }
    if (!load_tensor_view(ar, "output.weight", static_cast<uint64_t>(c.d_model), static_cast<uint64_t>(c.vocab_size), weights_.output, err, /*required=*/false)) {
        return false;
    }
    if (!weights_.output.valid()) {
        weights_.output      = weights_.tok_embd;
        weights_.tied_output = true;
    } else {
        weights_.tied_output = false;
    }

    if (!load_linear(ar, "loop_cond_up",    2 * c.n_cond, c.n_cond,  weights_.cond_up,      err) ||
        !load_linear(ar, "loop_cond_down",  c.n_cond,     c.n_cond,  weights_.cond_down,    err) ||
        !load_linear(ar, "loop_entry_gamma",c.n_cond,     c.d_model, weights_.entry_gamma,  err) ||
        !load_linear(ar, "loop_entry_beta", c.n_cond,     c.d_model, weights_.entry_beta,   err) ||
        !load_linear(ar, "loop_exit_gate",  c.n_cond,     c.d_model, weights_.exit_gate,    err) ||
        !load_linear(ar, "state_update",    c.d_model,    c.d_model, weights_.state_update, err) ||
        !load_f32_tensor(ar, "loop_entry_norm.weight", static_cast<uint64_t>(c.d_model), 1, weights_.entry_norm, err) ||
        !load_f32_tensor(ar, "state_alpha.weight",     static_cast<uint64_t>(c.d_model), 1, weights_.state_alpha, err)) {
        return false;
    }
    if (c.input_mixing) {
        if (!load_linear(ar, "loop_input_mix", c.n_cond, c.d_model, weights_.input_mix, err)) {
            return false;
        }
    }

    const int64_t hv       = c.ssm_dt_rank;
    const int64_t kd       = c.gdp_kd();
    const int64_t vd       = c.gdp_vd();
    const int64_t m        = c.ssm_n_householder;
    const int64_t conv_dim = c.gdp_conv_dim();

    weights_.blocks.clear();
    weights_.blocks.resize(static_cast<size_t>(c.n_physical));

    for (int32_t p = 0; p < c.n_physical; ++p) {
        auto& blk        = weights_.blocks[static_cast<size_t>(p)];
        blk.physical_idx = p;
        blk.kind         = c.layer_pattern[static_cast<size_t>(p)];
        blk.has_cond     = (p >= c.n_input);

        const std::string pfx = "blk." + std::to_string(p) + ".";
        if (!load_f32_tensor(ar, pfx + "attn_norm.weight", static_cast<uint64_t>(c.d_model), 1, blk.attn_norm, err)) {
            return false;
        }
        if (blk.has_cond) {
            if (!load_linear(ar, pfx + "loop_gamma", c.n_cond, c.d_model, blk.loop_gamma, err) ||
                !load_linear(ar, pfx + "loop_beta",  c.n_cond, c.d_model, blk.loop_beta,  err) ||
                !load_linear(ar, pfx + "loop_gate",  c.n_cond, c.d_model, blk.loop_gate,  err)) {
                return false;
            }
            if (c.adapter_rank > 0) {
                if (!load_linear(ar, pfx + "loop_adapter_gate", c.n_cond, c.adapter_rank, blk.loop_adapter_gate, err) ||
                    !load_tensor_view(ar, pfx + "loop_adapter_down.weight", static_cast<uint64_t>(c.d_model), static_cast<uint64_t>(c.adapter_rank), blk.loop_adapter_down, err) ||
                    !load_tensor_view(ar, pfx + "loop_adapter_up.weight",   static_cast<uint64_t>(c.adapter_rank), static_cast<uint64_t>(c.d_model), blk.loop_adapter_up, err)) {
                    return false;
                }
            }
        }

        if (blk.kind == '-') {
            if (!load_tensor_view(ar, pfx + "ffn_up.weight",   static_cast<uint64_t>(c.d_model), static_cast<uint64_t>(c.ffn_dim), blk.ffn_up, err) ||
                !load_tensor_view(ar, pfx + "ffn_down.weight", static_cast<uint64_t>(c.ffn_dim), static_cast<uint64_t>(c.d_model), blk.ffn_down, err)) {
                return false;
            }
        } else if (blk.kind == '*') {
            const uint64_t q_dim  = static_cast<uint64_t>(c.n_heads) * static_cast<uint64_t>(c.head_dim);
            const uint64_t kv_dim = static_cast<uint64_t>(c.n_kv_heads) * static_cast<uint64_t>(c.head_dim);
            if (!load_tensor_view(ar, pfx + "attn_q.weight",      static_cast<uint64_t>(c.d_model), q_dim,  blk.attn_q, err) ||
                !load_tensor_view(ar, pfx + "attn_k.weight",      static_cast<uint64_t>(c.d_model), kv_dim, blk.attn_k, err) ||
                !load_tensor_view(ar, pfx + "attn_v.weight",      static_cast<uint64_t>(c.d_model), kv_dim, blk.attn_v, err) ||
                !load_tensor_view(ar, pfx + "attn_output.weight", q_dim, static_cast<uint64_t>(c.d_model), blk.attn_output, err)) {
                return false;
            }
        } else if (blk.kind == 'M') {
            if (!load_tensor_view(ar, pfx + "attn_q.weight",    static_cast<uint64_t>(c.d_model), static_cast<uint64_t>(kd),     blk.gdp_q,     err) ||
                !load_tensor_view(ar, pfx + "attn_k.weight",    static_cast<uint64_t>(c.d_model), static_cast<uint64_t>(m * kd), blk.gdp_k,     err) ||
                !load_tensor_view(ar, pfx + "attn_v.weight",    static_cast<uint64_t>(c.d_model), static_cast<uint64_t>(m * vd), blk.gdp_v,     err) ||
                !load_tensor_view(ar, pfx + "attn_gate.weight", static_cast<uint64_t>(c.d_model), static_cast<uint64_t>(vd),     blk.gdp_gate,  err) ||
                !load_tensor_view(ar, pfx + "ssm_alpha.weight", static_cast<uint64_t>(c.d_model), static_cast<uint64_t>(hv),     blk.ssm_alpha, err) ||
                !load_tensor_view(ar, pfx + "ssm_beta.weight",  static_cast<uint64_t>(c.d_model), static_cast<uint64_t>(m * hv), blk.ssm_beta,  err) ||
                !load_f32_tensor(ar,  pfx + "ssm_a",            static_cast<uint64_t>(hv), 1, blk.ssm_a, err) ||
                !load_f32_tensor(ar,  pfx + "ssm_dt.bias",      static_cast<uint64_t>(hv), 1, blk.ssm_dt_bias, err) ||
                !load_f32_tensor(ar,  pfx + "ssm_conv1d.weight",static_cast<uint64_t>(c.ssm_d_conv), static_cast<uint64_t>(conv_dim), blk.ssm_conv1d, err) ||
                !load_f32_tensor(ar,  pfx + "ssm_norm.weight",  static_cast<uint64_t>(vd), 1, blk.ssm_norm, err) ||
                !load_tensor_view(ar, pfx + "ssm_out.weight",   static_cast<uint64_t>(vd), static_cast<uint64_t>(c.d_model), blk.ssm_out, err)) {
                return false;
            }
        }
    }
    return true;
}

void Dory2Runner::precompute_loop_conditioning() {
    const auto& c = weights_.cfg;
    const int32_t K    = c.num_loops;
    const int32_t half = c.n_cond / 2;

    std::vector<float> freq(static_cast<size_t>(half));
    const float inv_half = -std::log(100.0f) / static_cast<float>(half);
    for (int32_t j = 0; j < half; ++j) {
        freq[static_cast<size_t>(j)] = std::exp(static_cast<float>(j) * inv_half);
    }

    auto build_cond_vec = [&](float progress, float budget) -> std::vector<float> {
        std::vector<float> raw(static_cast<size_t>(2 * c.n_cond));
        for (int32_t j = 0; j < half; ++j) {
            const float ap = 100.0f * progress * freq[static_cast<size_t>(j)];
            raw[static_cast<size_t>(j)]        = std::cos(ap);
            raw[static_cast<size_t>(half + j)] = std::sin(ap);

            const float ab = 100.0f * budget * freq[static_cast<size_t>(j)];
            raw[static_cast<size_t>(c.n_cond + j)]        = std::cos(ab);
            raw[static_cast<size_t>(c.n_cond + half + j)] = std::sin(ab);
        }
        std::vector<float> h(static_cast<size_t>(c.n_cond));
        eval_linear_cpu(weights_.cond_up, raw.data(), h.data());
        for (int32_t i = 0; i < c.n_cond; ++i) {
            h[static_cast<size_t>(i)] = silu_f32(h[static_cast<size_t>(i)]);
        }
        std::vector<float> out(static_cast<size_t>(c.n_cond));
        eval_linear_cpu(weights_.cond_down, h.data(), out.data());
        return out;
    };

    const float budget = static_cast<float>(std::min(K, c.max_loops)) / static_cast<float>(c.max_loops);
    std::vector<std::vector<float>> cond_vecs(static_cast<size_t>(K));
    for (int32_t k = 0; k < K; ++k) {
        cond_vecs[static_cast<size_t>(k)] = build_cond_vec(static_cast<float>(k + 1) / static_cast<float>(K), budget);
    }

    cond_.state_alpha_sp.resize(static_cast<size_t>(c.d_model));
    for (int32_t i = 0; i < c.d_model; ++i) {
        cond_.state_alpha_sp[static_cast<size_t>(i)] = softplus_f32(weights_.state_alpha[static_cast<size_t>(i)]);
    }

    cond_.entry_scale.assign(static_cast<size_t>(K), std::vector<float>(static_cast<size_t>(c.d_model)));
    cond_.entry_beta.assign(static_cast<size_t>(K),  std::vector<float>(static_cast<size_t>(c.d_model)));
    cond_.exit_gate.assign(static_cast<size_t>(K),   std::vector<float>(static_cast<size_t>(c.d_model)));
    if (c.input_mixing) {
        cond_.input_mix.assign(static_cast<size_t>(K), std::vector<float>(static_cast<size_t>(c.d_model)));
    } else {
        cond_.input_mix.clear();
    }

    for (int32_t k = 0; k < K; ++k) {
        const float* ck = cond_vecs[static_cast<size_t>(k)].data();
        eval_linear_cpu(weights_.entry_gamma, ck, cond_.entry_scale[static_cast<size_t>(k)].data());
        for (float& v : cond_.entry_scale[static_cast<size_t>(k)]) v += 1.0f;

        eval_linear_cpu(weights_.entry_beta, ck, cond_.entry_beta[static_cast<size_t>(k)].data());

        eval_linear_cpu(weights_.exit_gate, ck, cond_.exit_gate[static_cast<size_t>(k)].data());
        if (k == 0) {
            for (float& v : cond_.exit_gate[static_cast<size_t>(k)]) v += 1.0f;
        }
        if (c.input_mixing) {
            eval_linear_cpu(weights_.input_mix, ck, cond_.input_mix[static_cast<size_t>(k)].data());
        }
    }

    cond_.layer_scale.assign(static_cast<size_t>(c.n_virtual), {});
    cond_.layer_beta.assign(static_cast<size_t>(c.n_virtual),  {});
    cond_.layer_gate.assign(static_cast<size_t>(c.n_virtual),  {});
    cond_.layer_adapter_gate.assign(static_cast<size_t>(c.n_virtual), {});

    for (int32_t il = 0; il < c.n_virtual; ++il) {
        const int32_t p = c.physical_layer[static_cast<size_t>(il)];
        const auto& blk = weights_.blocks[static_cast<size_t>(p)];
        if (!blk.has_cond) continue;

        const int32_t lk = c.loop_index[static_cast<size_t>(il)];
        const float* ck  = cond_vecs[static_cast<size_t>(lk)].data();

        auto& sc = cond_.layer_scale[static_cast<size_t>(il)];
        auto& bt = cond_.layer_beta[static_cast<size_t>(il)];
        auto& gt = cond_.layer_gate[static_cast<size_t>(il)];
        sc.resize(static_cast<size_t>(c.d_model));
        bt.resize(static_cast<size_t>(c.d_model));
        gt.resize(static_cast<size_t>(c.d_model));

        eval_linear_cpu(blk.loop_gamma, ck, sc.data());
        for (float& v : sc) v += 1.0f;
        eval_linear_cpu(blk.loop_beta, ck, bt.data());
        eval_linear_cpu(blk.loop_gate, ck, gt.data());
        for (float& v : gt) v += 1.0f;

        if (c.adapter_rank > 0) {
            auto& ag = cond_.layer_adapter_gate[static_cast<size_t>(il)];
            ag.resize(static_cast<size_t>(c.adapter_rank));
            eval_linear_cpu(blk.loop_adapter_gate, ck, ag.data());
        }
    }
}

bool Dory2Runner::rebuild_runtime_state(std::string* err) {
    const auto& c = weights_.cfg;
    precompute_loop_conditioning();

    // Allocate CPU scratch buffers sized for kMaxMetalChunk (8) tokens
    const size_t B = static_cast<size_t>(kMaxMetalChunk);
    cur_.resize(B * static_cast<size_t>(c.d_model));
    input_h_.resize(B * static_cast<size_t>(c.d_model));
    state_.resize(B * static_cast<size_t>(c.d_model));
    prev_state_.resize(B * static_cast<size_t>(c.d_model));
    loop_input_.resize(B * static_cast<size_t>(c.d_model));
    residual_.resize(B * static_cast<size_t>(c.d_model));
    normed_.resize(B * static_cast<size_t>(c.d_model));
    adapter_tmp_.resize(B * static_cast<size_t>(std::max(1, c.adapter_rank)));
    ffn_buf_.resize(B * static_cast<size_t>(c.ffn_dim));
    sub_out_.resize(B * static_cast<size_t>(c.d_model));

    const size_t q_dim  = static_cast<size_t>(c.n_heads) * static_cast<size_t>(c.head_dim);
    const size_t kv_dim = static_cast<size_t>(c.n_kv_heads) * static_cast<size_t>(c.head_dim);
    attn_q_buf_.resize(B * q_dim);
    attn_k_buf_.resize(B * kv_dim);
    attn_v_buf_.resize(B * kv_dim);
    attn_out_buf_.resize(B * q_dim);

    const size_t m  = static_cast<size_t>(c.ssm_n_householder);
    const size_t kd = static_cast<size_t>(c.gdp_kd());
    const size_t vd = static_cast<size_t>(c.gdp_vd());
    const size_t hv = static_cast<size_t>(c.ssm_dt_rank);
    const size_t cd = static_cast<size_t>(c.gdp_conv_dim());
    gdp_v_buf_.resize(B * m * vd);
    gdp_k_buf_.resize(B * m * kd);
    gdp_q_buf_.resize(B * kd);
    gdp_z_buf_.resize(B * vd);
    gdp_conv_buf_.resize(B * cd);
    gdp_alpha_buf_.resize(B * hv);
    gdp_beta_buf_.resize(B * m * hv);
    gdp_out_buf_.resize(B * vd);
    state_upd_buf_.resize(B * static_cast<size_t>(c.d_model));
    logits_.resize(static_cast<size_t>(c.vocab_size));

    if (!metal_ready_) {
        attn_kv_.clear();
        attn_kv_.resize(static_cast<size_t>(c.n_attn_kv_slots));
        for (auto& slot : attn_kv_) {
            slot.k_cache.assign(static_cast<size_t>(c.max_seq_len) * kv_dim, 0.0f);
            slot.v_cache.assign(static_cast<size_t>(c.max_seq_len) * kv_dim, 0.0f);
        }

        gdp_states_.clear();
        gdp_states_.resize(static_cast<size_t>(c.n_gdp_slots));
        const size_t conv_elems = cd * static_cast<size_t>(c.ssm_d_conv - 1);
        const size_t rec_elems  = hv * static_cast<size_t>(c.gdp_sv()) * static_cast<size_t>(c.ssm_d_state);
        for (auto& slot : gdp_states_) {
            slot.conv_state.assign(conv_elems, 0.0f);
            slot.rec_state.assign(rec_elems, 0.0f);
        }
    } else {
        attn_kv_.clear();
        gdp_states_.clear();
#if STRIX_HAS_METAL
        if (!allocate_metal_runtime_state(err)) {
            return false;
        }
        upload_metal_conditioning();
#endif
    }

    cur_pos_ = 0;
    return true;
}

bool Dory2Runner::set_num_loops(int32_t num_loops, int32_t kv_cache_mode, std::string* err) {
    if (!initialized_) {
        if (err) *err = "Dory2Runner is not initialized";
        return false;
    }
    if (num_loops <= 0) {
        if (err) *err = "num_loops must be >= 1";
        return false;
    }
    const int32_t clamped_loops = Dory2Config::clamp_num_loops(num_loops, weights_.cfg.max_loops);
    const Dory2KvCacheMode next_kv_mode =
        (kv_cache_mode == 0) ? Dory2KvCacheMode::PerLoop
        : ((kv_cache_mode == 1) ? Dory2KvCacheMode::LastLoop : weights_.cfg.kv_cache_mode);
    if (clamped_loops == weights_.cfg.num_loops && next_kv_mode == weights_.cfg.kv_cache_mode) {
        reset();
        return true;
    }
    weights_.cfg.num_loops     = clamped_loops;
    weights_.cfg.kv_cache_mode = next_kv_mode;
    if (!weights_.cfg.rebuild_virtual_schedule(err)) {
        return false;
    }
    return rebuild_runtime_state(err);
}

void Dory2Runner::reset() {
    cur_pos_ = 0;
    adaptive_stats_ = {};
    for (auto& slot : attn_kv_) {
        std::fill(slot.k_cache.begin(), slot.k_cache.end(), 0.0f);
        std::fill(slot.v_cache.begin(), slot.v_cache.end(), 0.0f);
    }
    for (auto& slot : gdp_states_) {
        std::fill(slot.conv_state.begin(), slot.conv_state.end(), 0.0f);
        std::fill(slot.rec_state.begin(), slot.rec_state.end(), 0.0f);
    }
#if STRIX_HAS_METAL
    if (metal_ready_) {
        if (mtl_rt_) mtl_rt_->wait_idle();
        for (auto& b : mtl_k_cache_) {
            if (b.valid()) std::memset(b.host_ptr, 0, b.size);
        }
        for (auto& b : mtl_v_cache_) {
            if (b.valid()) std::memset(b.host_ptr, 0, b.size);
        }
        for (auto& b : mtl_gdp_conv_state_) {
            if (b.valid()) std::memset(b.host_ptr, 0, b.size);
        }
        for (auto& b : mtl_gdp_rec_state_) {
            if (b.valid()) std::memset(b.host_ptr, 0, b.size);
        }
    }
#endif
}

// ============================================================================
// CPU Forward Pass (Multi-Threaded Reference & Cross-Platform Fallback)
// ============================================================================

void Dory2Runner::cpu_matvec(const Dory2TensorView& w,
                             const float* x,
                             float* y,
                             int32_t batch,
                             bool accumulate) const {
    const int32_t k = static_cast<int32_t>(w.ne[0]);
    const int32_t n = static_cast<int32_t>(w.ne[1]);
    const size_t row_bytes = ggml_row_bytes(w.type, static_cast<uint64_t>(k));
    const bool use_mt = (static_cast<int64_t>(n) * static_cast<int64_t>(k) * static_cast<int64_t>(batch) >= 65536LL)
                     && (num_threads_ > 1);

    auto work = [&](int32_t r0, int32_t r1) {
        for (int32_t r = r0; r < r1; ++r) {
            const uint8_t* row = w.host_ptr + static_cast<size_t>(r) * row_bytes;
            for (int32_t bi = 0; bi < batch; ++bi) {
                const float val = vec_dot_row(w.type, row, x + static_cast<size_t>(bi) * static_cast<size_t>(k), k);
                float& dst = y[static_cast<size_t>(bi) * static_cast<size_t>(n) + static_cast<size_t>(r)];
                if (accumulate) dst += val;
                else            dst  = val;
            }
        }
    };

    if (use_mt) {
        parallel_for_rows(n, num_threads_, work);
    } else {
        work(0, n);
    }
}

void Dory2Runner::cpu_run_attn(int32_t il, int32_t n_tokens, int32_t start_pos, const float* in_buf, float* out_buf) {
    const auto& c   = weights_.cfg;
    const auto& blk = weights_.blocks[static_cast<size_t>(c.physical_layer[static_cast<size_t>(il)])];
    const int32_t slot_idx = c.attn_cache_slot[static_cast<size_t>(il)];
    auto& kv = attn_kv_[static_cast<size_t>(slot_idx)];

    const int32_t nh     = c.n_heads;
    const int32_t nkv    = c.n_kv_heads;
    const int32_t hd     = c.head_dim;
    const int32_t q_dim  = nh * hd;
    const int32_t kv_dim = nkv * hd;
    const int32_t gqa    = nh / nkv;
    const float   scale  = 1.0f / std::sqrt(static_cast<float>(hd));

    cpu_matvec(blk.attn_q, in_buf, attn_q_buf_.data(), n_tokens);
    cpu_matvec(blk.attn_k, in_buf, attn_k_buf_.data(), n_tokens);
    cpu_matvec(blk.attn_v, in_buf, attn_v_buf_.data(), n_tokens);

    for (int32_t bi = 0; bi < n_tokens; ++bi) {
        const size_t dst_off = static_cast<size_t>(start_pos + bi) * static_cast<size_t>(kv_dim);
        const size_t src_off = static_cast<size_t>(bi) * static_cast<size_t>(kv_dim);
        std::memcpy(kv.k_cache.data() + dst_off, attn_k_buf_.data() + src_off, static_cast<size_t>(kv_dim) * sizeof(float));
        std::memcpy(kv.v_cache.data() + dst_off, attn_v_buf_.data() + src_off, static_cast<size_t>(kv_dim) * sizeof(float));
    }

    for (int32_t bi = 0; bi < n_tokens; ++bi) {
        const int32_t kv_len = start_pos + bi + 1;
        const float* q_tok   = attn_q_buf_.data() + static_cast<size_t>(bi) * static_cast<size_t>(q_dim);
        float* o_tok         = attn_out_buf_.data() + static_cast<size_t>(bi) * static_cast<size_t>(q_dim);

        for (int32_t h = 0; h < nh; ++h) {
            const int32_t kvh = h / gqa;
            const float* qh   = q_tok + static_cast<size_t>(h) * static_cast<size_t>(hd);
            float* oh         = o_tok + static_cast<size_t>(h) * static_cast<size_t>(hd);
            std::fill(oh, oh + hd, 0.0f);

            float m_cur = -1e30f;
            float l_cur = 0.0f;
            for (int32_t t = 0; t < kv_len; ++t) {
                const size_t kv_off = static_cast<size_t>(t) * static_cast<size_t>(kv_dim)
                                    + static_cast<size_t>(kvh) * static_cast<size_t>(hd);
                const float* kt = kv.k_cache.data() + kv_off;
                const float* vt = kv.v_cache.data() + kv_off;
                const float score = strix::neon::vec_dot_f32(qh, kt, hd) * scale;
                const float m_new = std::max(m_cur, score);
                const float alpha = std::exp(m_cur - m_new);
                const float p     = std::exp(score - m_new);
                l_cur = l_cur * alpha + p;
                for (int32_t d = 0; d < hd; ++d) {
                    oh[d] = oh[d] * alpha + p * vt[d];
                }
                m_cur = m_new;
            }
            const float inv_l = (l_cur > 0.0f) ? (1.0f / l_cur) : 0.0f;
            for (int32_t d = 0; d < hd; ++d) {
                oh[d] *= inv_l;
            }
        }
    }

    cpu_matvec(blk.attn_output, attn_out_buf_.data(), out_buf, n_tokens);
}

void Dory2Runner::cpu_run_gdp(int32_t il, int32_t n_tokens, const float* in_buf, float* out_buf) {
    const auto& c   = weights_.cfg;
    const auto& blk = weights_.blocks[static_cast<size_t>(c.physical_layer[static_cast<size_t>(il)])];
    const int32_t slot_idx = c.gdp_state_slot[static_cast<size_t>(il)];
    auto& st = gdp_states_[static_cast<size_t>(slot_idx)];

    const int32_t sk     = c.ssm_d_state;
    const int32_t hk     = c.ssm_n_group;
    const int32_t hv     = c.ssm_dt_rank;
    const int32_t sv     = c.gdp_sv();
    const int32_t m      = c.ssm_n_householder;
    const int32_t d_conv = c.ssm_d_conv;
    const int32_t hist   = d_conv - 1;
    const int32_t kd     = c.gdp_kd();
    const int32_t vd     = c.gdp_vd();
    const int32_t m_vd   = m * vd;
    const int32_t m_kd   = m * kd;
    const int32_t cd     = c.gdp_conv_dim();
    const int32_t h_rep  = hv / hk;
    const float   q_sc   = 1.0f / std::sqrt(static_cast<float>(sk));

    cpu_matvec(blk.gdp_v,     in_buf, gdp_v_buf_.data(),     n_tokens);
    cpu_matvec(blk.gdp_k,     in_buf, gdp_k_buf_.data(),     n_tokens);
    cpu_matvec(blk.gdp_q,     in_buf, gdp_q_buf_.data(),     n_tokens);
    cpu_matvec(blk.gdp_gate,  in_buf, gdp_z_buf_.data(),     n_tokens);
    cpu_matvec(blk.ssm_alpha, in_buf, gdp_alpha_buf_.data(), n_tokens);
    cpu_matvec(blk.ssm_beta,  in_buf, gdp_beta_buf_.data(),  n_tokens);

    for (int32_t bi = 0; bi < n_tokens; ++bi) {
        const float* v_bi = gdp_v_buf_.data() + static_cast<size_t>(bi) * static_cast<size_t>(m_vd);
        const float* k_bi = gdp_k_buf_.data() + static_cast<size_t>(bi) * static_cast<size_t>(m_kd);
        const float* q_bi = gdp_q_buf_.data() + static_cast<size_t>(bi) * static_cast<size_t>(kd);
        float* c_bi       = gdp_conv_buf_.data() + static_cast<size_t>(bi) * static_cast<size_t>(cd);

        // 1. Causal depthwise conv1d + SiLU on concat(v, k, q)
        for (int32_t ch = 0; ch < cd; ++ch) {
            float x_cur = 0.0f;
            if (ch < m_vd)            x_cur = v_bi[ch];
            else if (ch < m_vd + m_kd) x_cur = k_bi[ch - m_vd];
            else                      x_cur = q_bi[ch - m_vd - m_kd];

            float* cs = st.conv_state.data() + static_cast<size_t>(ch) * static_cast<size_t>(hist);
            const float* cw = blk.ssm_conv1d.data() + static_cast<size_t>(ch) * static_cast<size_t>(d_conv);
            float sum = 0.0f;
            for (int32_t t = 0; t < hist; ++t) sum += cs[t] * cw[t];
            sum += x_cur * cw[hist];
            for (int32_t t = 0; t + 1 < hist; ++t) cs[t] = cs[t + 1];
            if (hist > 0) cs[hist - 1] = x_cur;
            c_bi[ch] = silu_f32(sum);
        }

        // 2. L2-normalize K (m * hk vectors of length sk) and Q (hk vectors of length sk)
        for (int32_t s = 0; s < m; ++s) {
            for (int32_t ihk = 0; ihk < hk; ++ihk) {
                l2_norm_inplace(c_bi + m_vd + s * kd + ihk * sk, sk, kDory2GdpL2Eps);
            }
        }
        for (int32_t ihk = 0; ihk < hk; ++ihk) {
            l2_norm_inplace(c_bi + m_vd + m_kd + ihk * sk, sk, kDory2GdpL2Eps);
        }

        // 3. m-step Householder Gated DeltaProduct recurrence across value heads h = 0..hv-1
        const float* a_bi = gdp_alpha_buf_.data() + static_cast<size_t>(bi) * static_cast<size_t>(hv);
        const float* b_bi = gdp_beta_buf_.data()  + static_cast<size_t>(bi) * static_cast<size_t>(m * hv);
        float* o_bi       = gdp_out_buf_.data()   + static_cast<size_t>(bi) * static_cast<size_t>(vd);

        for (int32_t h = 0; h < hv; ++h) {
            const int32_t ihk = h / h_rep;
            const float a_val = a_bi[h] + blk.ssm_dt_bias[static_cast<size_t>(h)];
            const float decay = std::exp(softplus_f32(a_val) * blk.ssm_a[static_cast<size_t>(h)]);
            float* s_h        = st.rec_state.data() + static_cast<size_t>(h) * static_cast<size_t>(sv * sk);

            for (int32_t s = 0; s < m; ++s) {
                const float beta_val = sigmoid_f32(b_bi[s * hv + h]);
                const float* v_ptr   = c_bi + s * vd + h * sv;
                const float* k_ptr   = c_bi + m_vd + s * kd + ihk * sk;

                if (s == 0) {
                    const int32_t n_el = sv * sk;
                    for (int32_t idx = 0; idx < n_el; ++idx) s_h[idx] *= decay;
                }
                for (int32_t j = 0; j < sv; ++j) {
                    float* s_row = s_h + static_cast<size_t>(j) * static_cast<size_t>(sk);
                    const float pred  = strix::neon::vec_dot_f32(s_row, k_ptr, sk);
                    const float delta = (v_ptr[j] - pred) * beta_val;
                    for (int32_t i = 0; i < sk; ++i) {
                        s_row[i] += delta * k_ptr[i];
                    }
                }
            }

            const float* q_ptr = c_bi + m_vd + m_kd + ihk * sk;
            float* o_h         = o_bi + h * sv;
            for (int32_t j = 0; j < sv; ++j) {
                const float* s_row = s_h + static_cast<size_t>(j) * static_cast<size_t>(sk);
                o_h[j] = strix::neon::vec_dot_f32(s_row, q_ptr, sk) * q_sc;
            }
        }

        // 4. Gate-then-Group-RMSNorm: silu(z) gate -> hk groups of (vd / hk) RMSNorm -> ssm_norm weight
        const float* z_bi = gdp_z_buf_.data() + static_cast<size_t>(bi) * static_cast<size_t>(vd);
        for (int32_t i = 0; i < vd; ++i) {
            o_bi[i] *= silu_f32(z_bi[i]);
        }
        const int32_t gsz = vd / hk;
        for (int32_t g = 0; g < hk; ++g) {
            rmsnorm_f32(o_bi + g * gsz, blk.ssm_norm.data() + g * gsz, o_bi + g * gsz, gsz, c.rms_eps);
        }
    }

    cpu_matvec(blk.ssm_out, gdp_out_buf_.data(), out_buf, n_tokens);
}

void Dory2Runner::cpu_run_layer(int32_t il, int32_t n_tokens, int32_t start_pos, float* cur_buf) {
    const auto& c   = weights_.cfg;
    const int32_t p = c.physical_layer[static_cast<size_t>(il)];
    const auto& blk = weights_.blocks[static_cast<size_t>(p)];
    const int32_t D = c.d_model;

    std::memcpy(residual_.data(), cur_buf, static_cast<size_t>(n_tokens) * static_cast<size_t>(D) * sizeof(float));

    for (int32_t bi = 0; bi < n_tokens; ++bi) {
        const float* x_bi = cur_buf + static_cast<size_t>(bi) * static_cast<size_t>(D);
        float* n_bi       = normed_.data() + static_cast<size_t>(bi) * static_cast<size_t>(D);
        rmsnorm_f32(x_bi, blk.attn_norm.data(), n_bi, D, c.rms_eps);
        if (blk.has_cond) {
            const float* sc = cond_.layer_scale[static_cast<size_t>(il)].data();
            const float* bt = cond_.layer_beta[static_cast<size_t>(il)].data();
            for (int32_t i = 0; i < D; ++i) {
                n_bi[i] = n_bi[i] * sc[i] + bt[i];
            }
        }
    }

    if (blk.has_cond && c.adapter_rank > 0) {
        cpu_matvec(blk.loop_adapter_down, normed_.data(), adapter_tmp_.data(), n_tokens);
        const float* ag = cond_.layer_adapter_gate[static_cast<size_t>(il)].data();
        for (int32_t bi = 0; bi < n_tokens; ++bi) {
            float* a_bi = adapter_tmp_.data() + static_cast<size_t>(bi) * static_cast<size_t>(c.adapter_rank);
            for (int32_t i = 0; i < c.adapter_rank; ++i) a_bi[i] *= ag[i];
        }
        cpu_matvec(blk.loop_adapter_up, adapter_tmp_.data(), normed_.data(), n_tokens, /*accumulate=*/true);
    }

    if (blk.kind == '-') {
        cpu_matvec(blk.ffn_up, normed_.data(), ffn_buf_.data(), n_tokens);
        const size_t total_ffn = static_cast<size_t>(n_tokens) * static_cast<size_t>(c.ffn_dim);
        for (size_t i = 0; i < total_ffn; ++i) {
            const float v = std::max(ffn_buf_[i], 0.0f);
            ffn_buf_[i]   = v * v;
        }
        cpu_matvec(blk.ffn_down, ffn_buf_.data(), sub_out_.data(), n_tokens);
    } else if (blk.kind == '*') {
        cpu_run_attn(il, n_tokens, start_pos, normed_.data(), sub_out_.data());
    } else {
        cpu_run_gdp(il, n_tokens, normed_.data(), sub_out_.data());
    }

    for (int32_t bi = 0; bi < n_tokens; ++bi) {
        const float* r_bi = residual_.data() + static_cast<size_t>(bi) * static_cast<size_t>(D);
        const float* s_bi = sub_out_.data()  + static_cast<size_t>(bi) * static_cast<size_t>(D);
        float* c_bi       = cur_buf + static_cast<size_t>(bi) * static_cast<size_t>(D);
        if (blk.has_cond) {
            const float* gt = cond_.layer_gate[static_cast<size_t>(il)].data();
            for (int32_t i = 0; i < D; ++i) {
                c_bi[i] = r_bi[i] + s_bi[i] * gt[i];
            }
        } else {
            for (int32_t i = 0; i < D; ++i) {
                c_bi[i] = r_bi[i] + s_bi[i];
            }
        }
    }
}

void Dory2Runner::cpu_forward_batch(const int32_t* tokens, int32_t n_tokens, int32_t start_pos, bool compute_logits) {
    const auto& c   = weights_.cfg;
    const int32_t D = c.d_model;
    const size_t vec_bytes = static_cast<size_t>(n_tokens) * static_cast<size_t>(D) * sizeof(float);

    for (int32_t bi = 0; bi < n_tokens; ++bi) {
        extract_embd_row_safe(weights_.tok_embd, tokens[bi], D, cur_.data() + static_cast<size_t>(bi) * static_cast<size_t>(D));
    }

    int32_t il = 0;
    for (int32_t i = 0; i < c.n_input; ++i) {
        cpu_run_layer(il++, n_tokens, start_pos, cur_.data());
    }

    std::memcpy(input_h_.data(), cur_.data(), vec_bytes);
    std::memcpy(state_.data(),   cur_.data(), vec_bytes);

    const bool    use_early_exit = (c.early_exit_tau > 0.0f) && (c.num_loops > 1);
    const int32_t min_loops      = std::clamp(c.early_exit_min_loops, 1, c.num_loops);
    int32_t       loops_ran      = 0;
    float         last_max_rel   = 0.0f;
    bool          exited_early   = false;

    for (int32_t k = 0; k < c.num_loops; ++k) {
        if (use_early_exit) {
            std::memcpy(prev_state_.data(), state_.data(), vec_bytes);
        }
        for (int32_t bi = 0; bi < n_tokens; ++bi) {
            const size_t off = static_cast<size_t>(bi) * static_cast<size_t>(D);
            for (int32_t i = 0; i < D; ++i) {
                loop_input_[off + i] = state_[off + i] + input_h_[off + i];
            }
            if (k == 0) {
                std::memcpy(cur_.data() + off, loop_input_.data() + off, static_cast<size_t>(D) * sizeof(float));
            } else {
                rmsnorm_f32(loop_input_.data() + off, weights_.entry_norm.data(), cur_.data() + off, D, c.rms_eps);
                const float* sc = cond_.entry_scale[static_cast<size_t>(k)].data();
                const float* bt = cond_.entry_beta[static_cast<size_t>(k)].data();
                if (c.input_mixing) {
                    const float* mx = cond_.input_mix[static_cast<size_t>(k)].data();
                    for (int32_t i = 0; i < D; ++i) {
                        cur_[off + i] = cur_[off + i] * sc[i] + bt[i] + input_h_[off + i] * mx[i];
                    }
                } else {
                    for (int32_t i = 0; i < D; ++i) {
                        cur_[off + i] = cur_[off + i] * sc[i] + bt[i];
                    }
                }
            }
        }

        for (int32_t i = 0; i < c.n_recurrent; ++i) {
            cpu_run_layer(il++, n_tokens, start_pos, cur_.data());
        }

        cpu_matvec(weights_.state_update.weight, loop_input_.data(), state_upd_buf_.data(), n_tokens);
        const float* alpha_sp  = cond_.state_alpha_sp.data();
        const float* upd_bias  = weights_.state_update.bias.data();
        const float* exit_gate = cond_.exit_gate[static_cast<size_t>(k)].data();
        for (int32_t bi = 0; bi < n_tokens; ++bi) {
            const size_t off = static_cast<size_t>(bi) * static_cast<size_t>(D);
            for (int32_t i = 0; i < D; ++i) {
                const float beta = sigmoid_f32(state_upd_buf_[off + i] + upd_bias[i]) * alpha_sp[i];
                const float s    = state_[off + i];
                const float ns   = s + beta * (cur_[off + i] - s);
                state_[off + i]  = s + (ns - s) * exit_gate[i];
            }
        }
        loops_ran = k + 1;

        // Ouro adaptive early-exit check: ||h_k - h_{k-1}||_2 / (||h_k||_2 + 1e-8) < tau
        if (use_early_exit) {
            float max_rel = 0.0f;
            for (int32_t bi = 0; bi < n_tokens; ++bi) {
                const size_t off = static_cast<size_t>(bi) * static_cast<size_t>(D);
                double diff_sq = 0.0;
                double norm_sq = 0.0;
                for (int32_t i = 0; i < D; ++i) {
                    const double h_cur  = static_cast<double>(state_[off + i]);
                    const double h_prev = static_cast<double>(prev_state_[off + i]);
                    const double d      = h_cur - h_prev;
                    diff_sq += d * d;
                    norm_sq += h_cur * h_cur;
                }
                const float rel = static_cast<float>(std::sqrt(diff_sq) / (std::sqrt(norm_sq) + 1e-8));
                if (rel > max_rel) max_rel = rel;
            }
            last_max_rel = max_rel;

            if (loops_ran >= min_loops && loops_ran < c.num_loops && max_rel < c.early_exit_tau) {
                // Propagate converged loop-k KV (PerLoop mode) & GDP recurrent states forward to skipped loops
                // [k+1 .. K-1] so future tokens running deeper loops never read stale/zero state!
                const size_t kv_dim = static_cast<size_t>(c.n_kv_heads) * static_cast<size_t>(c.head_dim);
                const size_t kv_off = static_cast<size_t>(start_pos) * kv_dim;
                const size_t kv_cpy = static_cast<size_t>(n_tokens) * kv_dim * sizeof(float);
                for (int32_t r = 0; r < c.n_recurrent; ++r) {
                    const int32_t src_il = c.n_input + k * c.n_recurrent + r;
                    const char kind = c.layer_pattern[static_cast<size_t>(c.physical_layer[static_cast<size_t>(src_il)])];
                    if (kind == '*' && c.kv_cache_mode == Dory2KvCacheMode::PerLoop) {
                        const int32_t src_slot = c.attn_cache_slot[static_cast<size_t>(src_il)];
                        const auto& src_kv = attn_kv_[static_cast<size_t>(src_slot)];
                        for (int32_t dk = k + 1; dk < c.num_loops; ++dk) {
                            const int32_t dst_il   = c.n_input + dk * c.n_recurrent + r;
                            const int32_t dst_slot = c.attn_cache_slot[static_cast<size_t>(dst_il)];
                            if (dst_slot == src_slot) continue;
                            auto& dst_kv = attn_kv_[static_cast<size_t>(dst_slot)];
                            std::memcpy(dst_kv.k_cache.data() + kv_off, src_kv.k_cache.data() + kv_off, kv_cpy);
                            std::memcpy(dst_kv.v_cache.data() + kv_off, src_kv.v_cache.data() + kv_off, kv_cpy);
                        }
                    } else if (kind == 'M') {
                        const int32_t src_slot = c.gdp_state_slot[static_cast<size_t>(src_il)];
                        const auto& src_gdp = gdp_states_[static_cast<size_t>(src_slot)];
                        for (int32_t dk = k + 1; dk < c.num_loops; ++dk) {
                            const int32_t dst_il   = c.n_input + dk * c.n_recurrent + r;
                            const int32_t dst_slot = c.gdp_state_slot[static_cast<size_t>(dst_il)];
                            auto& dst_gdp = gdp_states_[static_cast<size_t>(dst_slot)];
                            std::memcpy(dst_gdp.conv_state.data(), src_gdp.conv_state.data(), src_gdp.conv_state.size() * sizeof(float));
                            std::memcpy(dst_gdp.rec_state.data(),  src_gdp.rec_state.data(),  src_gdp.rec_state.size()  * sizeof(float));
                        }
                    }
                }
                il = c.n_input + c.num_loops * c.n_recurrent;
                exited_early = true;
                break;
            }
        }
    }

    adaptive_stats_.tokens_processed     += static_cast<uint64_t>(n_tokens);
    adaptive_stats_.total_loops_executed += static_cast<uint64_t>(n_tokens) * static_cast<uint64_t>(loops_ran);
    if (exited_early) {
        adaptive_stats_.early_exits += static_cast<uint64_t>(n_tokens);
    }
    adaptive_stats_.last_token_loops = loops_ran;
    adaptive_stats_.last_rel_delta   = last_max_rel;
    const size_t hbin = static_cast<size_t>(std::clamp(loops_ran - 1, 0, 15));
    adaptive_stats_.depth_histogram[hbin] += static_cast<uint64_t>(n_tokens);

    std::memcpy(cur_.data(), state_.data(), vec_bytes);
    for (int32_t i = 0; i < c.n_output; ++i) {
        cpu_run_layer(il++, n_tokens, start_pos, cur_.data());
    }

    if (compute_logits) {
        const float* last_h = cur_.data() + static_cast<size_t>(n_tokens - 1) * static_cast<size_t>(D);
        rmsnorm_f32(last_h, weights_.output_norm.data(), normed_.data(), D, c.rms_eps);
        cpu_matvec(weights_.output, normed_.data(), logits_.data(), 1);
    }
}

// ============================================================================
// Apple Silicon Metal 4 GPU Backend
// ============================================================================
#if STRIX_HAS_METAL

bool Dory2Runner::init_metal_backend(std::string* err) {
    const auto& c = weights_.cfg;
    if (c.head_dim > 256) {
        if (err) *err = "head_dim > 256 not supported in Metal attention kernel";
        return false;
    }

    // Verify all matmul weights are supported by existing Metal GEMV kernels
    auto check_w = [&](const Dory2TensorView& w, const char* label) -> bool {
        if (!w.valid()) return true;
        if (!metal_gemv_supported(w.type, w.ne[0])) {
            if (err) {
                *err = std::string("Unsupported Metal GEMV weight type/K for ") + label + " ("
                     + ggml_type_name(w.type) + ", K=" + std::to_string(w.ne[0]) + ")";
            }
            return false;
        }
        return true;
    };
    if (!check_w(weights_.output, "output") || !check_w(weights_.state_update.weight, "state_update")) {
        return false;
    }
    for (const auto& blk : weights_.blocks) {
        if (!check_w(blk.loop_adapter_down, "loop_adapter_down") ||
            !check_w(blk.loop_adapter_up, "loop_adapter_up") ||
            !check_w(blk.ffn_up, "ffn_up") ||
            !check_w(blk.ffn_down, "ffn_down") ||
            !check_w(blk.attn_q, "attn_q") ||
            !check_w(blk.attn_k, "attn_k") ||
            !check_w(blk.attn_v, "attn_v") ||
            !check_w(blk.attn_output, "attn_output") ||
            !check_w(blk.gdp_q, "gdp_q") ||
            !check_w(blk.gdp_k, "gdp_k") ||
            !check_w(blk.gdp_v, "gdp_v") ||
            !check_w(blk.gdp_gate, "gdp_gate") ||
            !check_w(blk.ssm_alpha, "ssm_alpha") ||
            !check_w(blk.ssm_beta, "ssm_beta") ||
            !check_w(blk.ssm_out, "ssm_out")) {
            return false;
        }
    }

    const std::string shader_dir = resolve_metal_shader_dir(opts_.shader_dir);
    if (shader_dir.empty()) {
        if (err) *err = "Could not locate Metal shader directory (gemv_q4_k.metal)";
        return false;
    }

    mtl_rt_ = std::make_unique<MetalRuntime>();
    if (!mtl_rt_->init(opts_.device_ordinal, err)) {
        return false;
    }
    if (!mtl_rt_->load_shader_directory(shader_dir, err)) {
        return false;
    }
    if (!mtl_rt_->load_library_from_source(kDory2MslSource, "dory2", err)) {
        return false;
    }

    auto make_pipe = [&](MetalComputePipeline& out, const char* fn, const char* lib) -> bool {
        out = mtl_rt_->create_pipeline(fn, lib, {}, err);
        return out.valid();
    };
    if (!make_pipe(mtl_gemv_q4_k_, "gemv_q4_k", "gemv_q4_k") ||
        !make_pipe(mtl_gemv_q5_k_, "gemv_q5_k", "gemv_q5_k") ||
        !make_pipe(mtl_gemv_q6_k_, "gemv_q6_k", "gemv_q6_k") ||
        !make_pipe(mtl_gemv_q8_0_, "gemv_q8_0", "gemv_q8_0") ||
        !make_pipe(mtl_gemv_bf16_, "gemv_bf16", "gemv_bf16") ||
        !make_pipe(mtl_gemv_f32_,  "gemv_f32",  "gemv_f32")) {
        return false;
    }
    if (!make_pipe(mtl_rmsnorm_affine_,         "dory2_rmsnorm_affine",         "dory2") ||
        !make_pipe(mtl_entry_mix_,              "dory2_entry_mix",              "dory2") ||
        !make_pipe(mtl_mul_vec_,                "dory2_mul_vec",                "dory2") ||
        !make_pipe(mtl_relu2_,                  "dory2_relu2",                  "dory2") ||
        !make_pipe(mtl_residual_gate_add_,      "dory2_residual_gate_add",      "dory2") ||
        !make_pipe(mtl_state_update_,           "dory2_state_update",           "dory2") ||
        !make_pipe(mtl_kv_store_,               "dory2_kv_store",               "dory2") ||
        !make_pipe(mtl_nope_gqa_attn_,          "dory2_nope_gqa_attn",          "dory2") ||
        !make_pipe(mtl_gdp_conv_silu_,          "dory2_gdp_conv_silu",          "dory2") ||
        !make_pipe(mtl_gdp_l2_norm_,            "dory2_gdp_l2_norm",            "dory2") ||
        !make_pipe(mtl_gdp_recurrence_,         "dory2_gdp_recurrence",         "dory2") ||
        !make_pipe(mtl_gdp_gate_group_rmsnorm_, "dory2_gdp_gate_group_rmsnorm", "dory2") ||
        !make_pipe(mtl_copy_vec_,               "dory2_copy_vec",               "dory2")) {
        return false;
    }

    mtl_weight_arena_.init(mtl_rt_.get(), 256ULL * 1024ULL * 1024ULL);
    if (!upload_metal_weights(err)) {
        return false;
    }
    return true;
}

bool Dory2Runner::upload_metal_weights(std::string* err) {
    auto upload_view = [&](Dory2TensorView& tv) -> bool {
        if (!tv.valid()) return true;
        tv.mtl_buf = mtl_weight_arena_.alloc_copy(tv.host_ptr, tv.byte_size, 256);
        if (!tv.mtl_buf.valid()) {
            if (err) *err = "Failed to allocate Metal buffer for weight tensor";
            return false;
        }
        return true;
    };
    auto upload_vec = [&](const std::vector<float>& v, MetalBufferRef& out) -> bool {
        if (v.empty()) return true;
        out = mtl_weight_arena_.alloc_copy(v.data(), v.size() * sizeof(float), 256);
        if (!out.valid()) {
            if (err) *err = "Failed to allocate Metal buffer for vector tensor";
            return false;
        }
        return true;
    };

    if (!upload_view(weights_.output) ||
        !upload_view(weights_.state_update.weight) ||
        !upload_vec(weights_.state_update.bias, weights_.state_update.mtl_bias) ||
        !upload_vec(weights_.output_norm, weights_.mtl_output_norm) ||
        !upload_vec(weights_.entry_norm, weights_.mtl_entry_norm)) {
        return false;
    }

    std::vector<float> alpha_sp(weights_.state_alpha.size());
    for (size_t i = 0; i < alpha_sp.size(); ++i) {
        alpha_sp[i] = softplus_f32(weights_.state_alpha[i]);
    }
    if (!upload_vec(alpha_sp, weights_.mtl_state_alpha_softplus)) {
        return false;
    }

    for (auto& blk : weights_.blocks) {
        if (!upload_vec(blk.attn_norm, blk.mtl_attn_norm)) return false;
        if (blk.has_cond && weights_.cfg.adapter_rank > 0) {
            if (!upload_view(blk.loop_adapter_down) || !upload_view(blk.loop_adapter_up)) return false;
        }
        if (blk.kind == '-') {
            if (!upload_view(blk.ffn_up) || !upload_view(blk.ffn_down)) return false;
        } else if (blk.kind == '*') {
            if (!upload_view(blk.attn_q) || !upload_view(blk.attn_k) ||
                !upload_view(blk.attn_v) || !upload_view(blk.attn_output)) {
                return false;
            }
        } else if (blk.kind == 'M') {
            if (!upload_view(blk.gdp_q) || !upload_view(blk.gdp_k) || !upload_view(blk.gdp_v) ||
                !upload_view(blk.gdp_gate) || !upload_view(blk.ssm_alpha) || !upload_view(blk.ssm_beta) ||
                !upload_view(blk.ssm_out) ||
                !upload_vec(blk.ssm_a, blk.mtl_ssm_a) ||
                !upload_vec(blk.ssm_dt_bias, blk.mtl_ssm_dt_bias) ||
                !upload_vec(blk.ssm_conv1d, blk.mtl_ssm_conv1d) ||
                !upload_vec(blk.ssm_norm, blk.mtl_ssm_norm)) {
                return false;
            }
        }
    }
    return true;
}

bool Dory2Runner::allocate_metal_runtime_state(std::string* err) {
    destroy_metal_runtime_state();
    mtl_state_arena_.init(mtl_rt_.get(), 64ULL * 1024ULL * 1024ULL);
    mtl_cond_arena_.init(mtl_rt_.get(),  16ULL * 1024ULL * 1024ULL);

    const auto& c = weights_.cfg;
    const size_t B = static_cast<size_t>(kMaxMetalChunk);
    const size_t D = static_cast<size_t>(c.d_model);

    auto alloc_z = [&](MetalBufferRef& ref, size_t elems) -> bool {
        ref = mtl_state_arena_.alloc_zeroed(std::max<size_t>(1, elems) * sizeof(float), 256);
        if (!ref.valid()) {
            if (err) *err = "Failed to allocate Metal runtime state/scratch buffer";
            return false;
        }
        return true;
    };

    const size_t q_dim  = static_cast<size_t>(c.n_heads) * static_cast<size_t>(c.head_dim);
    const size_t kv_dim = static_cast<size_t>(c.n_kv_heads) * static_cast<size_t>(c.head_dim);
    const size_t m      = static_cast<size_t>(c.ssm_n_householder);
    const size_t kd     = static_cast<size_t>(c.gdp_kd());
    const size_t vd     = static_cast<size_t>(c.gdp_vd());
    const size_t hv     = static_cast<size_t>(c.ssm_dt_rank);
    const size_t cd     = static_cast<size_t>(c.gdp_conv_dim());

    if (!alloc_z(mtl_cur_,         B * D) ||
        !alloc_z(mtl_input_h_,     B * D) ||
        !alloc_z(mtl_state_,       B * D) ||
        !alloc_z(mtl_prev_state_,  B * D) ||
        !alloc_z(mtl_loop_input_,  B * D) ||
        !alloc_z(mtl_residual_,    B * D) ||
        !alloc_z(mtl_normed_,      B * D) ||
        !alloc_z(mtl_adapter_tmp_, B * static_cast<size_t>(std::max(1, c.adapter_rank))) ||
        !alloc_z(mtl_ffn_buf_,     B * static_cast<size_t>(c.ffn_dim)) ||
        !alloc_z(mtl_sub_out_,     B * D) ||
        !alloc_z(mtl_attn_q_,      B * q_dim) ||
        !alloc_z(mtl_attn_k_,      B * kv_dim) ||
        !alloc_z(mtl_attn_v_,      B * kv_dim) ||
        !alloc_z(mtl_attn_out_,    B * q_dim) ||
        !alloc_z(mtl_gdp_v_,       B * m * vd) ||
        !alloc_z(mtl_gdp_k_,       B * m * kd) ||
        !alloc_z(mtl_gdp_q_,       B * kd) ||
        !alloc_z(mtl_gdp_z_,       B * vd) ||
        !alloc_z(mtl_gdp_conv_,    B * cd) ||
        !alloc_z(mtl_gdp_alpha_,   B * hv) ||
        !alloc_z(mtl_gdp_beta_,    B * m * hv) ||
        !alloc_z(mtl_gdp_out_,     B * vd) ||
        !alloc_z(mtl_state_upd_,   B * D) ||
        !alloc_z(mtl_logits_,      static_cast<size_t>(c.vocab_size))) {
        return false;
    }

    mtl_k_cache_.resize(static_cast<size_t>(c.n_attn_kv_slots));
    mtl_v_cache_.resize(static_cast<size_t>(c.n_attn_kv_slots));
    const size_t kv_elems = static_cast<size_t>(c.max_seq_len) * kv_dim;
    for (int32_t s = 0; s < c.n_attn_kv_slots; ++s) {
        if (!alloc_z(mtl_k_cache_[static_cast<size_t>(s)], kv_elems) ||
            !alloc_z(mtl_v_cache_[static_cast<size_t>(s)], kv_elems)) {
            return false;
        }
    }

    mtl_gdp_conv_state_.resize(static_cast<size_t>(c.n_gdp_slots));
    mtl_gdp_rec_state_.resize(static_cast<size_t>(c.n_gdp_slots));
    const size_t conv_elems = cd * static_cast<size_t>(c.ssm_d_conv - 1);
    const size_t rec_elems  = hv * static_cast<size_t>(c.gdp_sv()) * static_cast<size_t>(c.ssm_d_state);
    for (int32_t s = 0; s < c.n_gdp_slots; ++s) {
        if (!alloc_z(mtl_gdp_conv_state_[static_cast<size_t>(s)], conv_elems) ||
            !alloc_z(mtl_gdp_rec_state_[static_cast<size_t>(s)], rec_elems)) {
            return false;
        }
    }
    return true;
}

void Dory2Runner::upload_metal_conditioning() {
    const auto& c = weights_.cfg;
    const int32_t K = c.num_loops;

    mtl_entry_scale_.resize(static_cast<size_t>(K));
    mtl_entry_beta_.resize(static_cast<size_t>(K));
    mtl_exit_gate_.resize(static_cast<size_t>(K));
    mtl_input_mix_.resize(c.input_mixing ? static_cast<size_t>(K) : 0);

    for (int32_t k = 0; k < K; ++k) {
        mtl_entry_scale_[static_cast<size_t>(k)] = mtl_cond_arena_.alloc_copy(
            cond_.entry_scale[static_cast<size_t>(k)].data(),
            cond_.entry_scale[static_cast<size_t>(k)].size() * sizeof(float), 256);
        mtl_entry_beta_[static_cast<size_t>(k)] = mtl_cond_arena_.alloc_copy(
            cond_.entry_beta[static_cast<size_t>(k)].data(),
            cond_.entry_beta[static_cast<size_t>(k)].size() * sizeof(float), 256);
        mtl_exit_gate_[static_cast<size_t>(k)] = mtl_cond_arena_.alloc_copy(
            cond_.exit_gate[static_cast<size_t>(k)].data(),
            cond_.exit_gate[static_cast<size_t>(k)].size() * sizeof(float), 256);
        if (c.input_mixing) {
            mtl_input_mix_[static_cast<size_t>(k)] = mtl_cond_arena_.alloc_copy(
                cond_.input_mix[static_cast<size_t>(k)].data(),
                cond_.input_mix[static_cast<size_t>(k)].size() * sizeof(float), 256);
        }
    }

    mtl_layer_scale_.assign(static_cast<size_t>(c.n_virtual), {});
    mtl_layer_beta_.assign(static_cast<size_t>(c.n_virtual), {});
    mtl_layer_gate_.assign(static_cast<size_t>(c.n_virtual), {});
    mtl_layer_adapter_gate_.assign(static_cast<size_t>(c.n_virtual), {});
    for (int32_t il = 0; il < c.n_virtual; ++il) {
        if (cond_.layer_scale[static_cast<size_t>(il)].empty()) continue;
        mtl_layer_scale_[static_cast<size_t>(il)] = mtl_cond_arena_.alloc_copy(
            cond_.layer_scale[static_cast<size_t>(il)].data(),
            cond_.layer_scale[static_cast<size_t>(il)].size() * sizeof(float), 256);
        mtl_layer_beta_[static_cast<size_t>(il)] = mtl_cond_arena_.alloc_copy(
            cond_.layer_beta[static_cast<size_t>(il)].data(),
            cond_.layer_beta[static_cast<size_t>(il)].size() * sizeof(float), 256);
        mtl_layer_gate_[static_cast<size_t>(il)] = mtl_cond_arena_.alloc_copy(
            cond_.layer_gate[static_cast<size_t>(il)].data(),
            cond_.layer_gate[static_cast<size_t>(il)].size() * sizeof(float), 256);
        if (!cond_.layer_adapter_gate[static_cast<size_t>(il)].empty()) {
            mtl_layer_adapter_gate_[static_cast<size_t>(il)] = mtl_cond_arena_.alloc_copy(
                cond_.layer_adapter_gate[static_cast<size_t>(il)].data(),
                cond_.layer_adapter_gate[static_cast<size_t>(il)].size() * sizeof(float), 256);
        }
    }
}

void Dory2Runner::destroy_metal_runtime_state() {
    if (mtl_rt_) mtl_rt_->wait_idle();
    mtl_k_cache_.clear();
    mtl_v_cache_.clear();
    mtl_gdp_conv_state_.clear();
    mtl_gdp_rec_state_.clear();
    mtl_entry_scale_.clear();
    mtl_entry_beta_.clear();
    mtl_input_mix_.clear();
    mtl_exit_gate_.clear();
    mtl_layer_scale_.clear();
    mtl_layer_beta_.clear();
    mtl_layer_gate_.clear();
    mtl_layer_adapter_gate_.clear();
    mtl_state_arena_.destroy();
    mtl_cond_arena_.destroy();
}

void Dory2Runner::destroy_metal_backend() {
    destroy_metal_runtime_state();
    mtl_weight_arena_.destroy();
    if (mtl_rt_) {
        mtl_rt_->destroy_pipeline(mtl_gemv_q4_k_);
        mtl_rt_->destroy_pipeline(mtl_gemv_q5_k_);
        mtl_rt_->destroy_pipeline(mtl_gemv_q6_k_);
        mtl_rt_->destroy_pipeline(mtl_gemv_q8_0_);
        mtl_rt_->destroy_pipeline(mtl_gemv_bf16_);
        mtl_rt_->destroy_pipeline(mtl_gemv_f32_);
        mtl_rt_->destroy_pipeline(mtl_rmsnorm_affine_);
        mtl_rt_->destroy_pipeline(mtl_entry_mix_);
        mtl_rt_->destroy_pipeline(mtl_mul_vec_);
        mtl_rt_->destroy_pipeline(mtl_relu2_);
        mtl_rt_->destroy_pipeline(mtl_residual_gate_add_);
        mtl_rt_->destroy_pipeline(mtl_state_update_);
        mtl_rt_->destroy_pipeline(mtl_kv_store_);
        mtl_rt_->destroy_pipeline(mtl_nope_gqa_attn_);
        mtl_rt_->destroy_pipeline(mtl_gdp_conv_silu_);
        mtl_rt_->destroy_pipeline(mtl_gdp_l2_norm_);
        mtl_rt_->destroy_pipeline(mtl_gdp_recurrence_);
        mtl_rt_->destroy_pipeline(mtl_gdp_gate_group_rmsnorm_);
        mtl_rt_->destroy_pipeline(mtl_copy_vec_);
        mtl_rt_->destroy();
        mtl_rt_.reset();
    }
}

void Dory2Runner::metal_encode_gemv(void* enc,
                                    const Dory2TensorView& w,
                                    const MetalBufferRef& x_buf,
                                    size_t x_off,
                                    const MetalBufferRef& y_buf,
                                    size_t y_off,
                                    uint32_t batch,
                                    bool accumulate) const {
    const uint32_t K = static_cast<uint32_t>(w.ne[0]);
    const uint32_t N = static_cast<uint32_t>(w.ne[1]);
    MtlGemvParams pc{K, N, batch, accumulate ? 1u : 0u};

    const MetalComputePipeline* pipe = nullptr;
    bool has_xds   = true;
    bool is_q6k    = false;
    bool is_f32    = false;
    switch (w.type) {
        case GgmlType::Q4_K: pipe = &mtl_gemv_q4_k_; break;
        case GgmlType::Q5_K: pipe = &mtl_gemv_q5_k_; break;
        case GgmlType::Q6_K: pipe = &mtl_gemv_q6_k_; is_q6k = true; break;
        case GgmlType::Q8_0: pipe = &mtl_gemv_q8_0_; break;
        case GgmlType::BF16: pipe = &mtl_gemv_bf16_; has_xds = false; break;
        case GgmlType::F32:  pipe = &mtl_gemv_f32_;  has_xds = false; is_f32 = true; break;
        default: return;
    }

    mtl_rt_->encoder_set_pipeline(enc, *pipe);
    mtl_rt_->encoder_set_bytes(enc, &pc, sizeof(pc), 0);
    mtl_rt_->encoder_set_buffer(enc, &w.mtl_buf, 0, 1);
    mtl_rt_->encoder_set_buffer(enc, &x_buf, x_off, 2);
    if (has_xds) {
        mtl_rt_->encoder_set_buffer(enc, &mtl_rt_->dummy_buffer(), 0, 3);
        mtl_rt_->encoder_set_buffer(enc, &y_buf, y_off, 4);
    } else {
        mtl_rt_->encoder_set_buffer(enc, &y_buf, y_off, 3);
    }

    if (is_f32) {
        mtl_rt_->encoder_dispatch_threadgroups(enc, (N + 1u) / 2u, 1u, 1u, 64u, 1u, 1u);
    } else if (is_q6k) {
        const uint32_t n_wg = (N + 3u) / 4u;
        const uint32_t gx   = std::min<uint32_t>(n_wg, 32768u);
        const uint32_t gy   = (n_wg + 32767u) / 32768u;
        mtl_rt_->encoder_dispatch_threadgroups(enc, gx, gy, 1u, 128u, 1u, 1u);
    } else {
        mtl_rt_->encoder_dispatch_threadgroups(enc, (N + 3u) / 4u, 1u, 1u, 128u, 1u, 1u);
    }
}

void Dory2Runner::metal_encode_layer(void* enc, int32_t il, uint32_t batch, uint32_t start_pos) {
    const auto& c   = weights_.cfg;
    const int32_t p = c.physical_layer[static_cast<size_t>(il)];
    const auto& blk = weights_.blocks[static_cast<size_t>(p)];
    const uint32_t D = static_cast<uint32_t>(c.d_model);

    // 1. residual = cur
    {
        MtlVecParams vp{D, batch, 0u, 0u};
        mtl_rt_->encoder_set_pipeline(enc, mtl_copy_vec_);
        mtl_rt_->encoder_set_bytes(enc, &vp, sizeof(vp), 0);
        mtl_rt_->encoder_set_buffer(enc, &mtl_cur_, 0, 1);
        mtl_rt_->encoder_set_buffer(enc, &mtl_residual_, 0, 2);
        mtl_rt_->encoder_dispatch_threadgroups(enc, (D * batch + 127u) / 128u, 1u, 1u, 128u, 1u, 1u);
    }

    // 2. normed = rmsnorm(cur, attn_norm) [+ loop conditioning affine]
    {
        MtlRmsNormParams np{D, batch, c.rms_eps, blk.has_cond ? 1u : 0u};
        mtl_rt_->encoder_set_pipeline(enc, mtl_rmsnorm_affine_);
        mtl_rt_->encoder_set_bytes(enc, &np, sizeof(np), 0);
        mtl_rt_->encoder_set_buffer(enc, &mtl_cur_, 0, 1);
        mtl_rt_->encoder_set_buffer(enc, &blk.mtl_attn_norm, 0, 2);
        mtl_rt_->encoder_set_buffer(enc, blk.has_cond ? &mtl_layer_scale_[static_cast<size_t>(il)] : &mtl_rt_->dummy_buffer(), 0, 3);
        mtl_rt_->encoder_set_buffer(enc, blk.has_cond ? &mtl_layer_beta_[static_cast<size_t>(il)]  : &mtl_rt_->dummy_buffer(), 0, 4);
        mtl_rt_->encoder_set_buffer(enc, &mtl_normed_, 0, 5);
        mtl_rt_->encoder_dispatch_threadgroups(enc, 1u, batch, 1u, 128u, 1u, 1u);
        mtl_rt_->encoder_memory_barrier(enc);
    }

    // 3. Optional low-rank loop adapter: normed += adapter_up(adapter_down(normed) * adapter_gate)
    if (blk.has_cond && c.adapter_rank > 0) {
        const uint32_t ar = static_cast<uint32_t>(c.adapter_rank);
        metal_encode_gemv(enc, blk.loop_adapter_down, mtl_normed_, 0, mtl_adapter_tmp_, 0, batch, false);
        mtl_rt_->encoder_memory_barrier(enc);

        MtlVecParams vp{ar, batch, 0u, 0u};
        mtl_rt_->encoder_set_pipeline(enc, mtl_mul_vec_);
        mtl_rt_->encoder_set_bytes(enc, &vp, sizeof(vp), 0);
        mtl_rt_->encoder_set_buffer(enc, &mtl_adapter_tmp_, 0, 1);
        mtl_rt_->encoder_set_buffer(enc, &mtl_layer_adapter_gate_[static_cast<size_t>(il)], 0, 2);
        mtl_rt_->encoder_dispatch_threadgroups(enc, (ar * batch + 127u) / 128u, 1u, 1u, 128u, 1u, 1u);
        mtl_rt_->encoder_memory_barrier(enc);

        metal_encode_gemv(enc, blk.loop_adapter_up, mtl_adapter_tmp_, 0, mtl_normed_, 0, batch, /*accumulate=*/true);
        mtl_rt_->encoder_memory_barrier(enc);
    }

    // 4. Sublayer dispatch ('-', '*', or 'M')
    if (blk.kind == '-') {
        const uint32_t nf = static_cast<uint32_t>(c.ffn_dim);
        metal_encode_gemv(enc, blk.ffn_up, mtl_normed_, 0, mtl_ffn_buf_, 0, batch, false);
        mtl_rt_->encoder_memory_barrier(enc);

        MtlVecParams vp{nf, batch, 0u, 0u};
        mtl_rt_->encoder_set_pipeline(enc, mtl_relu2_);
        mtl_rt_->encoder_set_bytes(enc, &vp, sizeof(vp), 0);
        mtl_rt_->encoder_set_buffer(enc, &mtl_ffn_buf_, 0, 1);
        mtl_rt_->encoder_dispatch_threadgroups(enc, (nf * batch + 127u) / 128u, 1u, 1u, 128u, 1u, 1u);
        mtl_rt_->encoder_memory_barrier(enc);

        metal_encode_gemv(enc, blk.ffn_down, mtl_ffn_buf_, 0, mtl_sub_out_, 0, batch, false);
        mtl_rt_->encoder_memory_barrier(enc);
    } else if (blk.kind == '*') {
        const int32_t slot = c.attn_cache_slot[static_cast<size_t>(il)];
        const uint32_t kv_dim = static_cast<uint32_t>(c.n_kv_heads * c.head_dim);

        // Q, K, V projections can execute concurrently before a single barrier
        metal_encode_gemv(enc, blk.attn_q, mtl_normed_, 0, mtl_attn_q_, 0, batch, false);
        metal_encode_gemv(enc, blk.attn_k, mtl_normed_, 0, mtl_attn_k_, 0, batch, false);
        metal_encode_gemv(enc, blk.attn_v, mtl_normed_, 0, mtl_attn_v_, 0, batch, false);
        mtl_rt_->encoder_memory_barrier(enc);

        // Store K, V into cache slot
        {
            MtlKvStoreParams kp{kv_dim, batch, start_pos, 0u};
            mtl_rt_->encoder_set_pipeline(enc, mtl_kv_store_);
            mtl_rt_->encoder_set_bytes(enc, &kp, sizeof(kp), 0);
            mtl_rt_->encoder_set_buffer(enc, &mtl_attn_k_, 0, 1);
            mtl_rt_->encoder_set_buffer(enc, &mtl_attn_v_, 0, 2);
            mtl_rt_->encoder_set_buffer(enc, &mtl_k_cache_[static_cast<size_t>(slot)], 0, 3);
            mtl_rt_->encoder_set_buffer(enc, &mtl_v_cache_[static_cast<size_t>(slot)], 0, 4);
            mtl_rt_->encoder_dispatch_threadgroups(enc, (kv_dim * batch + 127u) / 128u, 1u, 1u, 128u, 1u, 1u);
            mtl_rt_->encoder_memory_barrier(enc);
        }

        // Causal NoPE GQA Attention
        {
            MtlAttnParams ap{
                static_cast<uint32_t>(c.n_heads),
                static_cast<uint32_t>(c.n_kv_heads),
                static_cast<uint32_t>(c.head_dim),
                start_pos,
                batch,
                1.0f / std::sqrt(static_cast<float>(c.head_dim)),
                0u, 0u
            };
            mtl_rt_->encoder_set_pipeline(enc, mtl_nope_gqa_attn_);
            mtl_rt_->encoder_set_bytes(enc, &ap, sizeof(ap), 0);
            mtl_rt_->encoder_set_buffer(enc, &mtl_attn_q_, 0, 1);
            mtl_rt_->encoder_set_buffer(enc, &mtl_k_cache_[static_cast<size_t>(slot)], 0, 2);
            mtl_rt_->encoder_set_buffer(enc, &mtl_v_cache_[static_cast<size_t>(slot)], 0, 3);
            mtl_rt_->encoder_set_buffer(enc, &mtl_attn_out_, 0, 4);
            mtl_rt_->encoder_dispatch_threadgroups(enc, static_cast<uint32_t>(c.n_heads), batch, 1u, 32u, 1u, 1u);
            mtl_rt_->encoder_memory_barrier(enc);
        }

        metal_encode_gemv(enc, blk.attn_output, mtl_attn_out_, 0, mtl_sub_out_, 0, batch, false);
        mtl_rt_->encoder_memory_barrier(enc);
    } else {
        // 'M': Gated DeltaProduct (GDP)
        const int32_t slot   = c.gdp_state_slot[static_cast<size_t>(il)];
        const uint32_t sk    = static_cast<uint32_t>(c.ssm_d_state);
        const uint32_t sv    = static_cast<uint32_t>(c.gdp_sv());
        const uint32_t hv    = static_cast<uint32_t>(c.ssm_dt_rank);
        const uint32_t hk    = static_cast<uint32_t>(c.ssm_n_group);
        const uint32_t m     = static_cast<uint32_t>(c.ssm_n_householder);
        const uint32_t vd    = static_cast<uint32_t>(c.gdp_vd());
        const uint32_t kd    = static_cast<uint32_t>(c.gdp_kd());
        const uint32_t m_vd  = m * vd;
        const uint32_t m_kd  = m * kd;
        const uint32_t cd    = static_cast<uint32_t>(c.gdp_conv_dim());

        // All 6 input projections read mtl_normed_ and write disjoint scratch buffers
        metal_encode_gemv(enc, blk.gdp_v,     mtl_normed_, 0, mtl_gdp_v_,     0, batch, false);
        metal_encode_gemv(enc, blk.gdp_k,     mtl_normed_, 0, mtl_gdp_k_,     0, batch, false);
        metal_encode_gemv(enc, blk.gdp_q,     mtl_normed_, 0, mtl_gdp_q_,     0, batch, false);
        metal_encode_gemv(enc, blk.gdp_gate,  mtl_normed_, 0, mtl_gdp_z_,     0, batch, false);
        metal_encode_gemv(enc, blk.ssm_alpha, mtl_normed_, 0, mtl_gdp_alpha_, 0, batch, false);
        metal_encode_gemv(enc, blk.ssm_beta,  mtl_normed_, 0, mtl_gdp_beta_,  0, batch, false);
        mtl_rt_->encoder_memory_barrier(enc);

        // Conv1D + SiLU
        {
            MtlGdpConvParams cp{m_vd, m_kd, kd, static_cast<uint32_t>(c.ssm_d_conv), batch, 0u, 0u, 0u};
            mtl_rt_->encoder_set_pipeline(enc, mtl_gdp_conv_silu_);
            mtl_rt_->encoder_set_bytes(enc, &cp, sizeof(cp), 0);
            mtl_rt_->encoder_set_buffer(enc, &mtl_gdp_v_, 0, 1);
            mtl_rt_->encoder_set_buffer(enc, &mtl_gdp_k_, 0, 2);
            mtl_rt_->encoder_set_buffer(enc, &mtl_gdp_q_, 0, 3);
            mtl_rt_->encoder_set_buffer(enc, &mtl_gdp_conv_state_[static_cast<size_t>(slot)], 0, 4);
            mtl_rt_->encoder_set_buffer(enc, &blk.mtl_ssm_conv1d, 0, 5);
            mtl_rt_->encoder_set_buffer(enc, &mtl_gdp_conv_, 0, 6);
            mtl_rt_->encoder_dispatch_threadgroups(enc, (cd + 127u) / 128u, 1u, 1u, 128u, 1u, 1u);
            mtl_rt_->encoder_memory_barrier(enc);
        }

        // L2-norm K and Q slices (disjoint offsets inside mtl_gdp_conv_, single kernel over (m + 1) * hk vectors!)
        {
            MtlGdpL2Params lp{cd, m_vd, (m + 1u) * hk, sk, batch, kDory2GdpL2Eps, 0u, 0u};
            mtl_rt_->encoder_set_pipeline(enc, mtl_gdp_l2_norm_);
            mtl_rt_->encoder_set_bytes(enc, &lp, sizeof(lp), 0);
            mtl_rt_->encoder_set_buffer(enc, &mtl_gdp_conv_, 0, 1);
            mtl_rt_->encoder_dispatch_threadgroups(enc, (m + 1u) * hk, batch, 1u, 32u, 1u, 1u);
            mtl_rt_->encoder_memory_barrier(enc);
        }

        // m-step Householder Gated DeltaProduct recurrence
        {
            MtlGdpRecParams rp{sk, sv, hv, hk, m, batch, cd, 0u};
            mtl_rt_->encoder_set_pipeline(enc, mtl_gdp_recurrence_);
            mtl_rt_->encoder_set_bytes(enc, &rp, sizeof(rp), 0);
            mtl_rt_->encoder_set_buffer(enc, &mtl_gdp_conv_, 0, 1);
            mtl_rt_->encoder_set_buffer(enc, &mtl_gdp_alpha_, 0, 2);
            mtl_rt_->encoder_set_buffer(enc, &blk.mtl_ssm_dt_bias, 0, 3);
            mtl_rt_->encoder_set_buffer(enc, &blk.mtl_ssm_a, 0, 4);
            mtl_rt_->encoder_set_buffer(enc, &mtl_gdp_beta_, 0, 5);
            mtl_rt_->encoder_set_buffer(enc, &mtl_gdp_rec_state_[static_cast<size_t>(slot)], 0, 6);
            mtl_rt_->encoder_set_buffer(enc, &mtl_gdp_out_, 0, 7);
            mtl_rt_->encoder_dispatch_threadgroups(enc, hv, 1u, 1u, 32u, 1u, 1u);
            mtl_rt_->encoder_memory_barrier(enc);
        }

        // Gate-then-Group-RMSNorm (writes into mtl_gdp_conv_ as clean scratch to avoid aliasing)
        {
            MtlGdpNormParams gnp{vd, hk, batch, c.rms_eps};
            mtl_rt_->encoder_set_pipeline(enc, mtl_gdp_gate_group_rmsnorm_);
            mtl_rt_->encoder_set_bytes(enc, &gnp, sizeof(gnp), 0);
            mtl_rt_->encoder_set_buffer(enc, &mtl_gdp_out_, 0, 1);
            mtl_rt_->encoder_set_buffer(enc, &mtl_gdp_z_, 0, 2);
            mtl_rt_->encoder_set_buffer(enc, &blk.mtl_ssm_norm, 0, 3);
            mtl_rt_->encoder_set_buffer(enc, &mtl_gdp_conv_, 0, 4);
            mtl_rt_->encoder_dispatch_threadgroups(enc, hk, batch, 1u, 128u, 1u, 1u);
            mtl_rt_->encoder_memory_barrier(enc);
        }

        metal_encode_gemv(enc, blk.ssm_out, mtl_gdp_conv_, 0, mtl_sub_out_, 0, batch, false);
        mtl_rt_->encoder_memory_barrier(enc);
    }

    // 5. cur = residual + sub_out * (has_cond ? layer_gate : 1)
    {
        MtlVecParams vp{D, batch, blk.has_cond ? 1u : 0u, 0u};
        mtl_rt_->encoder_set_pipeline(enc, mtl_residual_gate_add_);
        mtl_rt_->encoder_set_bytes(enc, &vp, sizeof(vp), 0);
        mtl_rt_->encoder_set_buffer(enc, &mtl_residual_, 0, 1);
        mtl_rt_->encoder_set_buffer(enc, &mtl_sub_out_, 0, 2);
        mtl_rt_->encoder_set_buffer(enc, blk.has_cond ? &mtl_layer_gate_[static_cast<size_t>(il)] : &mtl_rt_->dummy_buffer(), 0, 3);
        mtl_rt_->encoder_set_buffer(enc, &mtl_cur_, 0, 4);
        mtl_rt_->encoder_dispatch_threadgroups(enc, (D * batch + 127u) / 128u, 1u, 1u, 128u, 1u, 1u);
        mtl_rt_->encoder_memory_barrier(enc);
    }
}

void Dory2Runner::metal_forward_chunk(const int32_t* tokens, int32_t batch, int32_t start_pos, bool compute_logits) {
    const auto& c   = weights_.cfg;
    const uint32_t D = static_cast<uint32_t>(c.d_model);
    const uint32_t B = static_cast<uint32_t>(batch);

    // Zero-copy UMA write of token embeddings into mtl_cur_
    float* cur_host = static_cast<float*>(mtl_cur_.host_ptr);
    for (int32_t bi = 0; bi < batch; ++bi) {
        extract_embd_row_safe(weights_.tok_embd, tokens[bi], c.d_model, cur_host + static_cast<size_t>(bi) * static_cast<size_t>(D));
    }

    auto encode_copy = [&](void* enc, const MetalBufferRef& src, const MetalBufferRef& dst) {
        MtlVecParams vp{D, B, 0u, 0u};
        mtl_rt_->encoder_set_pipeline(enc, mtl_copy_vec_);
        mtl_rt_->encoder_set_bytes(enc, &vp, sizeof(vp), 0);
        mtl_rt_->encoder_set_buffer(enc, &src, 0, 1);
        mtl_rt_->encoder_set_buffer(enc, &dst, 0, 2);
        mtl_rt_->encoder_dispatch_threadgroups(enc, (D * B + 127u) / 128u, 1u, 1u, 128u, 1u, 1u);
    };

    auto encode_loop_step = [&](void* enc, int32_t k, int32_t& il, bool save_prev) {
        if (save_prev) {
            encode_copy(enc, mtl_state_, mtl_prev_state_);
            mtl_rt_->encoder_memory_barrier(enc);
        }
        // loop_input = state + input_h; cur = entry_mix(...)
        {
            const uint32_t flags = (k == 0 ? 1u : 0u) | (c.input_mixing ? 2u : 0u);
            MtlEntryMixParams ep{D, B, c.rms_eps, flags};
            mtl_rt_->encoder_set_pipeline(enc, mtl_entry_mix_);
            mtl_rt_->encoder_set_bytes(enc, &ep, sizeof(ep), 0);
            mtl_rt_->encoder_set_buffer(enc, &mtl_state_, 0, 1);
            mtl_rt_->encoder_set_buffer(enc, &mtl_input_h_, 0, 2);
            mtl_rt_->encoder_set_buffer(enc, &weights_.mtl_entry_norm, 0, 3);
            mtl_rt_->encoder_set_buffer(enc, &mtl_entry_scale_[static_cast<size_t>(k)], 0, 4);
            mtl_rt_->encoder_set_buffer(enc, &mtl_entry_beta_[static_cast<size_t>(k)], 0, 5);
            mtl_rt_->encoder_set_buffer(enc, c.input_mixing ? &mtl_input_mix_[static_cast<size_t>(k)] : &mtl_rt_->dummy_buffer(), 0, 6);
            mtl_rt_->encoder_set_buffer(enc, &mtl_loop_input_, 0, 7);
            mtl_rt_->encoder_set_buffer(enc, &mtl_cur_, 0, 8);
            mtl_rt_->encoder_dispatch_threadgroups(enc, 1u, B, 1u, 128u, 1u, 1u);
            mtl_rt_->encoder_memory_barrier(enc);
        }

        for (int32_t i = 0; i < c.n_recurrent; ++i) {
            metal_encode_layer(enc, il++, B, static_cast<uint32_t>(start_pos));
        }

        // state_update projection & gated interpolation
        metal_encode_gemv(enc, weights_.state_update.weight, mtl_loop_input_, 0, mtl_state_upd_, 0, B, false);
        mtl_rt_->encoder_memory_barrier(enc);

        {
            MtlVecParams vp{D, B, 0u, 0u};
            mtl_rt_->encoder_set_pipeline(enc, mtl_state_update_);
            mtl_rt_->encoder_set_bytes(enc, &vp, sizeof(vp), 0);
            mtl_rt_->encoder_set_buffer(enc, &mtl_state_, 0, 1);
            mtl_rt_->encoder_set_buffer(enc, &mtl_cur_, 0, 2);
            mtl_rt_->encoder_set_buffer(enc, &mtl_state_upd_, 0, 3);
            mtl_rt_->encoder_set_buffer(enc, &weights_.state_update.mtl_bias, 0, 4);
            mtl_rt_->encoder_set_buffer(enc, &weights_.mtl_state_alpha_softplus, 0, 5);
            mtl_rt_->encoder_set_buffer(enc, &mtl_exit_gate_[static_cast<size_t>(k)], 0, 6);
            mtl_rt_->encoder_dispatch_threadgroups(enc, (D * B + 127u) / 128u, 1u, 1u, 128u, 1u, 1u);
            mtl_rt_->encoder_memory_barrier(enc);
        }
    };

    auto encode_output_tail = [&](void* enc, int32_t& il) {
        // cur = state
        encode_copy(enc, mtl_state_, mtl_cur_);
        mtl_rt_->encoder_memory_barrier(enc);

        for (int32_t i = 0; i < c.n_output; ++i) {
            metal_encode_layer(enc, il++, B, static_cast<uint32_t>(start_pos));
        }

        if (compute_logits) {
            // Output RMSNorm on last token (bi = B - 1) + LM Head GEMV
            const size_t last_off = static_cast<size_t>(B - 1u) * static_cast<size_t>(D) * sizeof(float);
            MtlRmsNormParams np{D, 1u, c.rms_eps, 0u};
            mtl_rt_->encoder_set_pipeline(enc, mtl_rmsnorm_affine_);
            mtl_rt_->encoder_set_bytes(enc, &np, sizeof(np), 0);
            mtl_rt_->encoder_set_buffer(enc, &mtl_cur_, last_off, 1);
            mtl_rt_->encoder_set_buffer(enc, &weights_.mtl_output_norm, 0, 2);
            mtl_rt_->encoder_set_buffer(enc, &mtl_rt_->dummy_buffer(), 0, 3);
            mtl_rt_->encoder_set_buffer(enc, &mtl_rt_->dummy_buffer(), 0, 4);
            mtl_rt_->encoder_set_buffer(enc, &mtl_normed_, 0, 5);
            mtl_rt_->encoder_dispatch_threadgroups(enc, 1u, 1u, 1u, 128u, 1u, 1u);
            mtl_rt_->encoder_memory_barrier(enc);

            metal_encode_gemv(enc, weights_.output, mtl_normed_, 0, mtl_logits_, 0, 1u, false);
        }
    };

    const int32_t min_loops = std::clamp(c.early_exit_min_loops, 1, std::max(1, c.num_loops));
    const bool use_early_exit = (c.early_exit_tau > 0.0f && c.num_loops > 1 && min_loops < c.num_loops);

    int32_t il = 0;
    int32_t loops_ran = c.num_loops;
    float   last_max_rel = 0.0f;
    bool    exited_early = false;

    if (!use_early_exit) {
        // Fast path: encode ENTIRE forward pass into ONE MTLCommandBuffer + ONE MTLComputeCommandEncoder
        void* cmd = mtl_rt_->begin_step_command_buffer();
        void* enc = mtl_rt_->begin_compute_encoder(cmd);

        for (int32_t i = 0; i < c.n_input; ++i) {
            metal_encode_layer(enc, il++, B, static_cast<uint32_t>(start_pos));
        }

        // input_h = cur; state = cur
        encode_copy(enc, mtl_cur_, mtl_input_h_);
        encode_copy(enc, mtl_cur_, mtl_state_);
        mtl_rt_->encoder_memory_barrier(enc);

        for (int32_t k = 0; k < c.num_loops; ++k) {
            encode_loop_step(enc, k, il, /*save_prev=*/false);
        }

        encode_output_tail(enc, il);

        mtl_rt_->end_encoder(enc);
        (void)mtl_rt_->commit_and_wait(cmd);
    } else {
        // Ouro adaptive early-exit path on Apple Silicon UMA:
        // Batch input layers + loops [0 .. min_loops - 1] into one command buffer, check exact
        // zero-copy UMA ||h_k - h_{k-1}||_2 / (||h_k||_2 + 1e-8) < tau, then either propagate
        // converged KV/GDP states forward and skip remaining loops or step loop-by-loop.
        auto compute_uma_max_rel = [&]() -> float {
            const auto* h_cur_all  = static_cast<const float*>(mtl_state_.host_ptr);
            const auto* h_prev_all = static_cast<const float*>(mtl_prev_state_.host_ptr);
            float max_rel = 0.0f;
            for (int32_t bi = 0; bi < batch; ++bi) {
                const size_t off = static_cast<size_t>(bi) * static_cast<size_t>(D);
                double diff_sq = 0.0;
                double norm_sq = 0.0;
                for (uint32_t i = 0; i < D; ++i) {
                    const double h_cur  = static_cast<double>(h_cur_all[off + i]);
                    const double h_prev = static_cast<double>(h_prev_all[off + i]);
                    const double d      = h_cur - h_prev;
                    diff_sq += d * d;
                    norm_sq += h_cur * h_cur;
                }
                const float rel = static_cast<float>(std::sqrt(diff_sq) / (std::sqrt(norm_sq) + 1e-8));
                if (rel > max_rel) max_rel = rel;
            }
            return max_rel;
        };

        {
            void* cmd = mtl_rt_->begin_step_command_buffer();
            void* enc = mtl_rt_->begin_compute_encoder(cmd);

            for (int32_t i = 0; i < c.n_input; ++i) {
                metal_encode_layer(enc, il++, B, static_cast<uint32_t>(start_pos));
            }
            encode_copy(enc, mtl_cur_, mtl_input_h_);
            encode_copy(enc, mtl_cur_, mtl_state_);
            mtl_rt_->encoder_memory_barrier(enc);

            for (int32_t k = 0; k < min_loops; ++k) {
                encode_loop_step(enc, k, il, /*save_prev=*/(k == min_loops - 1));
            }
            mtl_rt_->end_encoder(enc);
            (void)mtl_rt_->commit_and_wait(cmd);
        }

        loops_ran    = min_loops;
        last_max_rel = compute_uma_max_rel();

        for (int32_t k = min_loops; k < c.num_loops; ++k) {
            if (last_max_rel < c.early_exit_tau) {
                // Propagate converged loop (k-1) KV (PerLoop mode) & GDP recurrent states forward
                // into skipped loops [k .. num_loops-1] via zero-copy UMA shared memory (GPU idle).
                const int32_t src_k = k - 1;
                const size_t kv_dim = static_cast<size_t>(c.n_kv_heads) * static_cast<size_t>(c.head_dim);
                const size_t kv_off = static_cast<size_t>(start_pos) * kv_dim;
                const size_t kv_cpy = static_cast<size_t>(batch) * kv_dim * sizeof(float);
                for (int32_t r = 0; r < c.n_recurrent; ++r) {
                    const int32_t src_il = c.n_input + src_k * c.n_recurrent + r;
                    const char kind = c.layer_pattern[static_cast<size_t>(c.physical_layer[static_cast<size_t>(src_il)])];
                    if (kind == '*' && c.kv_cache_mode == Dory2KvCacheMode::PerLoop) {
                        const int32_t src_slot = c.attn_cache_slot[static_cast<size_t>(src_il)];
                        const auto* src_k_ptr = static_cast<const float*>(mtl_k_cache_[static_cast<size_t>(src_slot)].host_ptr) + kv_off;
                        const auto* src_v_ptr = static_cast<const float*>(mtl_v_cache_[static_cast<size_t>(src_slot)].host_ptr) + kv_off;
                        for (int32_t dk = k; dk < c.num_loops; ++dk) {
                            const int32_t dst_il   = c.n_input + dk * c.n_recurrent + r;
                            const int32_t dst_slot = c.attn_cache_slot[static_cast<size_t>(dst_il)];
                            if (dst_slot == src_slot) continue;
                            auto* dst_k_ptr = static_cast<float*>(mtl_k_cache_[static_cast<size_t>(dst_slot)].host_ptr) + kv_off;
                            auto* dst_v_ptr = static_cast<float*>(mtl_v_cache_[static_cast<size_t>(dst_slot)].host_ptr) + kv_off;
                            std::memcpy(dst_k_ptr, src_k_ptr, kv_cpy);
                            std::memcpy(dst_v_ptr, src_v_ptr, kv_cpy);
                        }
                    } else if (kind == 'M') {
                        const int32_t src_slot = c.gdp_state_slot[static_cast<size_t>(src_il)];
                        const auto& src_conv = mtl_gdp_conv_state_[static_cast<size_t>(src_slot)];
                        const auto& src_rec  = mtl_gdp_rec_state_[static_cast<size_t>(src_slot)];
                        for (int32_t dk = k; dk < c.num_loops; ++dk) {
                            const int32_t dst_il   = c.n_input + dk * c.n_recurrent + r;
                            const int32_t dst_slot = c.gdp_state_slot[static_cast<size_t>(dst_il)];
                            if (dst_slot == src_slot) continue;
                            std::memcpy(mtl_gdp_conv_state_[static_cast<size_t>(dst_slot)].host_ptr, src_conv.host_ptr, src_conv.size);
                            std::memcpy(mtl_gdp_rec_state_[static_cast<size_t>(dst_slot)].host_ptr,  src_rec.host_ptr,  src_rec.size);
                        }
                    }
                }
                il = c.n_input + c.num_loops * c.n_recurrent;
                exited_early = true;
                break;
            }

            void* cmd = mtl_rt_->begin_step_command_buffer();
            void* enc = mtl_rt_->begin_compute_encoder(cmd);
            encode_loop_step(enc, k, il, /*save_prev=*/true);
            mtl_rt_->end_encoder(enc);
            (void)mtl_rt_->commit_and_wait(cmd);

            loops_ran    = k + 1;
            last_max_rel = compute_uma_max_rel();
        }

        // Encode output tail + optional LM head in final command buffer
        {
            void* cmd = mtl_rt_->begin_step_command_buffer();
            void* enc = mtl_rt_->begin_compute_encoder(cmd);
            encode_output_tail(enc, il);
            mtl_rt_->end_encoder(enc);
            (void)mtl_rt_->commit_and_wait(cmd);
        }
    }

    adaptive_stats_.tokens_processed     += static_cast<uint64_t>(batch);
    adaptive_stats_.total_loops_executed += static_cast<uint64_t>(batch) * static_cast<uint64_t>(loops_ran);
    if (exited_early) {
        adaptive_stats_.early_exits += static_cast<uint64_t>(batch);
    }
    adaptive_stats_.last_token_loops = loops_ran;
    adaptive_stats_.last_rel_delta   = last_max_rel;
    const size_t hbin = static_cast<size_t>(std::clamp(loops_ran - 1, 0, 15));
    adaptive_stats_.depth_histogram[hbin] += static_cast<uint64_t>(batch);

    if (compute_logits) {
        std::memcpy(logits_.data(), mtl_logits_.host_ptr, static_cast<size_t>(c.vocab_size) * sizeof(float));
    }
}

#endif // STRIX_HAS_METAL

// ============================================================================
// Public Inference Entry Points (Prefill, Decode, Generate)
// ============================================================================

bool Dory2Runner::prefill(const int32_t* tokens,
                          int32_t n_tokens,
                          int32_t start_pos,
                          float* out_logits,
                          bool compute_logits) {
    if (!initialized_ || !tokens || n_tokens <= 0 || start_pos < 0) return false;
    if (start_pos + n_tokens > weights_.cfg.max_seq_len) return false;

    int32_t done = 0;
    while (done < n_tokens) {
        const int32_t rem   = n_tokens - done;
        const int32_t chunk = std::min<int32_t>(rem, kMaxMetalChunk);
        const bool is_last  = (done + chunk == n_tokens);
        const bool want_lm  = compute_logits && is_last;

#if STRIX_HAS_METAL
        if (metal_ready_) {
            metal_forward_chunk(tokens + done, chunk, start_pos + done, want_lm);
        } else
#endif
        {
            cpu_forward_batch(tokens + done, chunk, start_pos + done, want_lm);
        }
        done += chunk;
    }

    cur_pos_ = start_pos + n_tokens;
    if (compute_logits && out_logits) {
        std::memcpy(out_logits, logits_.data(), static_cast<size_t>(weights_.cfg.vocab_size) * sizeof(float));
    }
    return true;
}

int32_t Dory2Runner::forward_single(int32_t token_id,
                                    int32_t pos,
                                    float* out_logits,
                                    bool compute_logits) {
    if (!initialized_ || pos < 0 || pos >= weights_.cfg.max_seq_len) return -1;

#if STRIX_HAS_METAL
    if (metal_ready_) {
        metal_forward_chunk(&token_id, 1, pos, compute_logits);
    } else
#endif
    {
        cpu_forward_batch(&token_id, 1, pos, compute_logits);
    }
    cur_pos_ = pos + 1;

    if (!compute_logits) return 0;
    if (out_logits) {
        std::memcpy(out_logits, logits_.data(), static_cast<size_t>(weights_.cfg.vocab_size) * sizeof(float));
    }
    return strix::avx512::sample_greedy(logits_.data(), weights_.cfg.vocab_size, nullptr);
}

int32_t Dory2Runner::generate(const int32_t* prompt_tokens,
                              int32_t n_prompt,
                              const strix_gen_params_t& gen_params,
                              strix_token_cb_t callback,
                              void* user_data,
                              strix_metrics_t* out_metrics) {
    if (!initialized_ || !prompt_tokens || n_prompt <= 0) return -1;

    reset();
    const int32_t max_tokens = std::max<int32_t>(1, gen_params.max_tokens);
    uint64_t rng_state       = (gen_params.seed != 0) ? gen_params.seed : 0x9E3779B97F4A7C15ULL;

    auto sample_next = [&]() -> int32_t {
        if (gen_params.temperature <= 0.0f) {
            return strix::avx512::sample_greedy(logits_.data(), weights_.cfg.vocab_size, nullptr);
        }
        return strix::avx512::sample_top_k_top_p(
            logits_.data(),
            weights_.cfg.vocab_size,
            gen_params.temperature,
            gen_params.top_k > 0 ? gen_params.top_k : 20,
            gen_params.top_p > 0.0f ? gen_params.top_p : 0.95f,
            &rng_state);
    };

    const auto t_pp0 = std::chrono::steady_clock::now();
    if (!prefill(prompt_tokens, n_prompt, 0, nullptr, /*compute_logits=*/true)) {
        return -1;
    }
    const auto t_pp1 = std::chrono::steady_clock::now();
    const double prefill_ms = std::chrono::duration<double, std::milli>(t_pp1 - t_pp0).count();

    int32_t generated = 0;
    int32_t next_tok  = sample_next();
    int32_t pos       = n_prompt;

    const auto t_tg0 = std::chrono::steady_clock::now();
    while (generated < max_tokens && pos < weights_.cfg.max_seq_len) {
        if (tokenizer_.vocab_size() > 0 && tokenizer_.is_stop_token(next_tok)) {
            break;
        }
        ++generated;
        if (callback) {
            const std::string piece = (tokenizer_.vocab_size() > 0)
                ? tokenizer_.decode_token(next_tok, /*skip_special=*/false)
                : "";
            if (callback(next_tok, piece.c_str(), user_data) != 0) {
                break;
            }
        }
        if (generated >= max_tokens || pos >= weights_.cfg.max_seq_len) {
            break;
        }
        if (forward_single(next_tok, pos, nullptr, /*compute_logits=*/true) < 0) {
            break;
        }
        ++pos;
        next_tok = sample_next();
    }
    const auto t_tg1 = std::chrono::steady_clock::now();
    const double decode_ms = std::chrono::duration<double, std::milli>(t_tg1 - t_tg0).count();

    if (out_metrics) {
        out_metrics->prompt_tokens       = n_prompt;
        out_metrics->generated_tokens    = generated;
        out_metrics->prefill_ms          = prefill_ms;
        out_metrics->decode_ms           = decode_ms;
        out_metrics->prefill_tok_per_sec = (prefill_ms > 0.0) ? (1000.0 * n_prompt / prefill_ms) : 0.0;
        out_metrics->decode_tok_per_sec  = (decode_ms > 0.0 && generated > 1)
            ? (1000.0 * static_cast<double>(generated - 1) / decode_ms)
            : (decode_ms > 0.0 ? (1000.0 * static_cast<double>(generated) / decode_ms) : 0.0);
        out_metrics->mtp_accept_rate     = 0.0;
        out_metrics->mtp_mean_accept_len = 0.0;
        out_metrics->mtp_rounds          = 0;
        out_metrics->mtp_accepted_tokens = 0;
    }
    return generated;
}

} // namespace strix
