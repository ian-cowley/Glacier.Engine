#include "strix/gemma4_multimodal.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>

namespace strix {

namespace {

inline float f16_to_f32_mm(uint16_t h) noexcept {
    const uint32_t sign = (static_cast<uint32_t>(h) & 0x8000u) << 16;
    const uint32_t exp  = (static_cast<uint32_t>(h) >> 10) & 0x1Fu;
    const uint32_t mant = static_cast<uint32_t>(h) & 0x03FFu;
    uint32_t f;
    if (exp == 0u) {
        if (mant == 0u) {
            f = sign;
        } else {
            uint32_t m = mant;
            uint32_t e = 127u - 14u;
            while ((m & 0x0400u) == 0u) { m <<= 1; --e; }
            m &= 0x03FFu;
            f = sign | (e << 23) | (m << 13);
        }
    } else if (exp == 31u) {
        f = sign | 0x7F800000u | (mant << 13);
    } else {
        f = sign | ((exp + (127u - 15u)) << 23) | (mant << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &f, sizeof(out));
    return out;
}

inline float bf16_to_f32_mm(uint16_t b) noexcept {
    const uint32_t u = static_cast<uint32_t>(b) << 16;
    float out = 0.0f;
    std::memcpy(&out, &u, sizeof(out));
    return out;
}

inline bool load_tensor_f32(const GgufArchive& archive,
                            const std::string& name,
                            size_t expected_elems,
                            std::vector<float>& out,
                            std::string* err) {
    const GgufTensorInfo* ti = archive.find_tensor(name);
    if (!ti || !ti->host_ptr) {
        if (err) *err = "Missing multimodal tensor: " + name;
        return false;
    }
    const uint64_t total = ti->ne[0] * ti->ne[1] * ti->ne[2] * ti->ne[3];
    if (expected_elems > 0 && total < expected_elems) {
        if (err) *err = "Tensor too small: " + name;
        return false;
    }
    const size_t n = (expected_elems > 0) ? expected_elems : static_cast<size_t>(total);
    out.resize(n);
    if (ti->type == GgmlType::F32) {
        std::memcpy(out.data(), ti->host_ptr, n * sizeof(float));
        return true;
    }
    if (ti->type == GgmlType::F16) {
        const auto* src = reinterpret_cast<const uint16_t*>(ti->host_ptr);
        for (size_t i = 0; i < n; ++i) out[i] = f16_to_f32_mm(src[i]);
        return true;
    }
    if (ti->type == GgmlType::BF16) {
        const auto* src = reinterpret_cast<const uint16_t*>(ti->host_ptr);
        for (size_t i = 0; i < n; ++i) out[i] = bf16_to_f32_mm(src[i]);
        return true;
    }
    if (err) *err = "Unsupported multimodal tensor dtype for " + name + " (" + ggml_type_name(ti->type) + ")";
    return false;
}

inline float gelu_tanh_mm(float g) noexcept {
    const float z = -1.5957691216f * g * (1.0f + 0.044715f * g * g);
    if (z > 15.0f) return 0.0f;
    if (z < -15.0f) return g;
    return g / (1.0f + std::exp(z));
}

inline float silu_mm(float x) noexcept {
    return x / (1.0f + std::exp(-x));
}

inline float sigmoid_mm(float x) noexcept {
    return 1.0f / (1.0f + std::exp(-x));
}

inline void rms_norm_rows(const float* src,
                          const float* w,
                          float* dst,
                          int32_t rows,
                          int32_t dim,
                          float eps) {
    for (int32_t r = 0; r < rows; ++r) {
        const float* s = src + static_cast<size_t>(r) * static_cast<size_t>(dim);
        float* d       = dst + static_cast<size_t>(r) * static_cast<size_t>(dim);
        double ss = 0.0;
        for (int32_t i = 0; i < dim; ++i) ss += static_cast<double>(s[i]) * static_cast<double>(s[i]);
        const float inv = static_cast<float>(1.0 / std::sqrt(ss / static_cast<double>(dim) + eps));
        if (w) {
            for (int32_t i = 0; i < dim; ++i) d[i] = s[i] * inv * w[i];
        } else {
            for (int32_t i = 0; i < dim; ++i) d[i] = s[i] * inv;
        }
    }
}

inline void layer_norm_relu_rows(float* data,
                                 const float* w,
                                 int32_t rows,
                                 int32_t dim,
                                 float eps) {
    for (int32_t r = 0; r < rows; ++r) {
        float* row = data + static_cast<size_t>(r) * static_cast<size_t>(dim);
        double sum = 0.0;
        for (int32_t i = 0; i < dim; ++i) sum += row[i];
        const double mean = sum / static_cast<double>(dim);
        double var = 0.0;
        for (int32_t i = 0; i < dim; ++i) {
            const double df = row[i] - mean;
            var += df * df;
        }
        const float mean_f = static_cast<float>(mean);
        const float inv = static_cast<float>(1.0 / std::sqrt(var / static_cast<double>(dim) + eps));
        for (int32_t i = 0; i < dim; ++i) {
            const float v = (row[i] - mean_f) * inv * w[i];
            row[i] = (v > 0.0f) ? v : 0.0f;
        }
    }
}

inline void matmul_nt(const float* x,
                      const float* w,
                      float* y,
                      int32_t rows,
                      int32_t in_dim,
                      int32_t out_dim) {
    for (int32_t r = 0; r < rows; ++r) {
        const float* xr = x + static_cast<size_t>(r) * static_cast<size_t>(in_dim);
        float* yr       = y + static_cast<size_t>(r) * static_cast<size_t>(out_dim);
        for (int32_t o = 0; o < out_dim; ++o) {
            const float* wr = w + static_cast<size_t>(o) * static_cast<size_t>(in_dim);
            double acc = 0.0;
            for (int32_t i = 0; i < in_dim; ++i) {
                acc += static_cast<double>(xr[i]) * static_cast<double>(wr[i]);
            }
            yr[o] = static_cast<float>(acc);
        }
    }
}

} // namespace

// ============================================================================
// Gemma4VisionTower
// ============================================================================

bool Gemma4VisionTower::is_vision_mmproj(const GgufArchive& archive) {
    return archive.find_tensor("v.patch_embd.weight") != nullptr &&
           archive.find_tensor("mm.input_projection.weight") != nullptr;
}

void Gemma4VisionTower::destroy() {
    patch_proj_ = {};
    pos_x_.clear();
    pos_y_.clear();
    blocks_.clear();
    out_proj_ = {};
    initialized_ = false;
}

bool Gemma4VisionTower::init(const std::string& mmproj_path, std::string* err) {
    GgufArchive ar;
    if (!ar.open(mmproj_path, err)) return false;
    return init_from_archive(ar, err);
}

bool Gemma4VisionTower::init_from_buffer(const uint8_t* data, size_t size, std::string* err) {
    GgufArchive ar;
    if (!ar.open_buffer(data, size, err)) return false;
    return init_from_archive(ar, err);
}

bool Gemma4VisionTower::init_from_archive(const GgufArchive& archive, std::string* err) {
    destroy();
    if (!is_vision_mmproj(archive)) {
        if (err) *err = "Archive is not a Gemma 4 vision mmproj GGUF";
        return false;
    }

    const GgufTensorInfo* pe = archive.find_tensor("v.patch_embd.weight");
    const GgufTensorInfo* pt = archive.find_tensor("v.position_embd.weight");
    const GgufTensorInfo* mp = archive.find_tensor("mm.input_projection.weight");
    const GgufTensorInfo* qn0 = archive.find_tensor("v.blk.0.attn_q_norm.weight");
    const GgufTensorInfo* g0  = archive.find_tensor("v.blk.0.ffn_gate.weight");
    if (!pe || !pt || !mp || !qn0 || !g0) {
        if (err) *err = "Missing required vision encoder tensor(s)";
        return false;
    }

    layers_ = static_cast<int32_t>(archive.get_u32("clip.vision.block_count", 16u));
    if (layers_ <= 0 || layers_ > 256) {
        if (err) *err = "Invalid clip.vision.block_count";
        return false;
    }

    hidden_       = static_cast<int32_t>(mp->ne[0]);
    out_dim_      = static_cast<int32_t>(mp->ne[1]);
    head_dim_     = static_cast<int32_t>(qn0->ne[0]);
    ffn_          = static_cast<int32_t>(g0->ne[1]);
    heads_        = (head_dim_ > 0) ? (hidden_ / head_dim_) : 0;
    eps_          = archive.get_f32("clip.vision.attention.layer_norm_epsilon", 1e-6f);
    if (hidden_ <= 0 || out_dim_ <= 0 || head_dim_ <= 0 || ffn_ <= 0 || heads_ <= 0 ||
        (head_dim_ % 4) != 0 || heads_ * head_dim_ != hidden_) {
        if (err) *err = "Invalid Gemma 4 vision dimensions";
        return false;
    }

    const uint64_t pe_elems = pe->ne[0] * pe->ne[1] * pe->ne[2] * pe->ne[3];
    if (pe_elems % static_cast<uint64_t>(hidden_) != 0) {
        if (err) *err = "Vision patch embedding shape mismatch";
        return false;
    }
    patch_in_dim_ = static_cast<int32_t>(pe_elems / static_cast<uint64_t>(hidden_));

    std::vector<float> pe_raw;
    if (!load_tensor_f32(archive, "v.patch_embd.weight", static_cast<size_t>(pe_elems), pe_raw, err)) {
        return false;
    }
    patch_proj_.in_dim  = patch_in_dim_;
    patch_proj_.out_dim = hidden_;
    patch_proj_.weight.assign(static_cast<size_t>(hidden_) * static_cast<size_t>(patch_in_dim_), 0.0f);
    // Reorder [px, py, c, out] (ggml) -> (out, py, px, c) when 4D patch conv weight
    if (pe->n_dims >= 4 && pe->ne[2] == 3 && pe->ne[0] == pe->ne[1]) {
        const int32_t ps = static_cast<int32_t>(pe->ne[0]);
        for (int32_t o = 0; o < hidden_; ++o) {
            for (int32_t c = 0; c < 3; ++c) {
                for (int32_t py = 0; py < ps; ++py) {
                    for (int32_t px = 0; px < ps; ++px) {
                        const size_t dst = static_cast<size_t>(o) * patch_in_dim_ + static_cast<size_t>(py * ps + px) * 3 + c;
                        const size_t src = ((((static_cast<size_t>(o) * 3 + c) * ps) + py) * ps) + px;
                        patch_proj_.weight[dst] = pe_raw[src];
                    }
                }
            }
        }
    } else {
        patch_proj_.weight = std::move(pe_raw);
    }

    const uint64_t pt_elems = pt->ne[0] * pt->ne[1] * pt->ne[2] * pt->ne[3];
    if (pt_elems < static_cast<uint64_t>(2) * hidden_ || (pt_elems % (2ULL * hidden_)) != 0) {
        if (err) *err = "Invalid v.position_embd.weight shape";
        return false;
    }
    pos_table_ = static_cast<int32_t>(pt_elems / (2ULL * hidden_));
    std::vector<float> pos_raw;
    if (!load_tensor_f32(archive, "v.position_embd.weight", static_cast<size_t>(pt_elems), pos_raw, err)) {
        return false;
    }
    const size_t half = static_cast<size_t>(pos_table_) * static_cast<size_t>(hidden_);
    pos_x_.assign(pos_raw.begin(), pos_raw.begin() + static_cast<ptrdiff_t>(half));
    pos_y_.assign(pos_raw.begin() + static_cast<ptrdiff_t>(half), pos_raw.end());

    auto load_lin = [&](const std::string& name, int32_t in_d, int32_t out_d, Linear& dst) -> bool {
        dst.in_dim = in_d;
        dst.out_dim = out_d;
        return load_tensor_f32(archive, name, static_cast<size_t>(in_d) * static_cast<size_t>(out_d), dst.weight, err);
    };

    blocks_.resize(static_cast<size_t>(layers_));
    for (int32_t i = 0; i < layers_; ++i) {
        const std::string p = "v.blk." + std::to_string(i) + ".";
        Block& b = blocks_[static_cast<size_t>(i)];
        if (!load_lin(p + "attn_q.weight", hidden_, hidden_, b.q) ||
            !load_lin(p + "attn_k.weight", hidden_, hidden_, b.k) ||
            !load_lin(p + "attn_v.weight", hidden_, hidden_, b.v) ||
            !load_lin(p + "attn_out.weight", hidden_, hidden_, b.o) ||
            !load_lin(p + "ffn_gate.weight", hidden_, ffn_, b.gate) ||
            !load_lin(p + "ffn_up.weight", hidden_, ffn_, b.up) ||
            !load_lin(p + "ffn_down.weight", ffn_, hidden_, b.down) ||
            !load_tensor_f32(archive, p + "ln1.weight", static_cast<size_t>(hidden_), b.ln1, err) ||
            !load_tensor_f32(archive, p + "attn_q_norm.weight", static_cast<size_t>(head_dim_), b.q_norm, err) ||
            !load_tensor_f32(archive, p + "attn_k_norm.weight", static_cast<size_t>(head_dim_), b.k_norm, err) ||
            !load_tensor_f32(archive, p + "attn_post_norm.weight", static_cast<size_t>(hidden_), b.post_attn, err) ||
            !load_tensor_f32(archive, p + "ln2.weight", static_cast<size_t>(hidden_), b.ln2, err) ||
            !load_tensor_f32(archive, p + "ffn_post_norm.weight", static_cast<size_t>(hidden_), b.post_ffn, err)) {
            destroy();
            return false;
        }
    }

    if (!load_lin("mm.input_projection.weight", hidden_, out_dim_, out_proj_)) {
        destroy();
        return false;
    }

    initialized_ = true;
    return true;
}

bool Gemma4VisionTower::encode(const float* patches,
                               int32_t grid_h,
                               int32_t grid_w,
                               std::vector<float>& out_soft_tokens,
                               std::string* err) const {
    if (!initialized_) {
        if (err) *err = "Gemma4VisionTower is not initialized";
        return false;
    }
    if (!patches || grid_h <= 0 || grid_w <= 0 || (grid_h % 3) != 0 || (grid_w % 3) != 0) {
        if (err) *err = "Vision patch grid must be positive multiples of 3";
        return false;
    }
    if (grid_h > pos_table_ || grid_w > pos_table_) {
        if (err) *err = "Image patch grid exceeds position table";
        return false;
    }

    const int32_t P = grid_h * grid_w;
    const size_t h_elems = static_cast<size_t>(P) * static_cast<size_t>(hidden_);
    const size_t p_elems = static_cast<size_t>(P) * static_cast<size_t>(patch_in_dim_);
    const size_t f_elems = static_cast<size_t>(P) * static_cast<size_t>(ffn_);

    // 1. Rescale [0, 1] -> [-1, 1] + patch projection + 2D position embeddings
    std::vector<float> x(p_elems), h(h_elems);
    for (size_t i = 0; i < p_elems; ++i) x[i] = patches[i] * 2.0f - 1.0f;
    matmul_nt(x.data(), patch_proj_.weight.data(), h.data(), P, patch_in_dim_, hidden_);

    for (int32_t t = 0; t < P; ++t) {
        const int32_t col = t % grid_w;
        const int32_t row = t / grid_w;
        float* ht = h.data() + static_cast<size_t>(t) * hidden_;
        const float* ax = pos_x_.data() + static_cast<size_t>(col) * hidden_;
        const float* ay = pos_y_.data() + static_cast<size_t>(row) * hidden_;
        for (int32_t d = 0; d < hidden_; ++d) ht[d] += ax[d] + ay[d];
    }

    // 2D axial RoPE tables (dims 0..hd/2-1 rotate with x, hd/2..hd-1 rotate with y)
    const int32_t half_hd = head_dim_ / 2;
    const int32_t qtr_hd  = head_dim_ / 4;
    std::vector<float> inv_freq(static_cast<size_t>(qtr_hd));
    for (int32_t i = 0; i < qtr_hd; ++i) {
        inv_freq[static_cast<size_t>(i)] = static_cast<float>(std::pow(100.0, -static_cast<double>(i) / static_cast<double>(qtr_hd)));
    }
    auto apply_2d_rope = [&](float* head, int32_t col, int32_t row) {
        for (int32_t j = 0; j < qtr_hd; ++j) {
            const float ax = static_cast<float>(col) * inv_freq[static_cast<size_t>(j)];
            const float cx = std::cos(ax), sx = std::sin(ax);
            const float ux = head[j], wx = head[j + qtr_hd];
            head[j]          = ux * cx - wx * sx;
            head[j + qtr_hd] = wx * cx + ux * sx;

            const float ay = static_cast<float>(row) * inv_freq[static_cast<size_t>(j)];
            const float cy = std::cos(ay), sy = std::sin(ay);
            const float uy = head[half_hd + j], wy = head[half_hd + j + qtr_hd];
            head[half_hd + j]          = uy * cy - wy * sy;
            head[half_hd + j + qtr_hd] = wy * cy + uy * sy;
        }
    };

    std::vector<float> normed(h_elems), q(h_elems), k(h_elems), v(h_elems), att(h_elems), tmp(h_elems);
    std::vector<float> gate(f_elems), up(f_elems);
    std::vector<float> scores(static_cast<size_t>(P));

    for (int32_t l = 0; l < layers_; ++l) {
        const Block& b = blocks_[static_cast<size_t>(l)];
        rms_norm_rows(h.data(), b.ln1.data(), normed.data(), P, hidden_, eps_);
        matmul_nt(normed.data(), b.q.weight.data(), q.data(), P, hidden_, hidden_);
        matmul_nt(normed.data(), b.k.weight.data(), k.data(), P, hidden_, hidden_);
        matmul_nt(normed.data(), b.v.weight.data(), v.data(), P, hidden_, hidden_);

        for (int32_t t = 0; t < P; ++t) {
            const int32_t col = t % grid_w;
            const int32_t row = t / grid_w;
            for (int32_t hd = 0; hd < heads_; ++hd) {
                float* qh = q.data() + static_cast<size_t>(t) * hidden_ + hd * head_dim_;
                float* kh = k.data() + static_cast<size_t>(t) * hidden_ + hd * head_dim_;
                float* vh = v.data() + static_cast<size_t>(t) * hidden_ + hd * head_dim_;
                rms_norm_rows(qh, b.q_norm.data(), qh, 1, head_dim_, eps_);
                apply_2d_rope(qh, col, row);
                rms_norm_rows(kh, b.k_norm.data(), kh, 1, head_dim_, eps_);
                apply_2d_rope(kh, col, row);
                rms_norm_rows(vh, nullptr, vh, 1, head_dim_, eps_);
            }
        }

        // Bidirectional MHSA (attn_scale = 1.0f)
        for (int32_t hd = 0; hd < heads_; ++hd) {
            const int32_t hoff = hd * head_dim_;
            for (int32_t qt = 0; qt < P; ++qt) {
                const float* qh = q.data() + static_cast<size_t>(qt) * hidden_ + hoff;
                float mx = -std::numeric_limits<float>::infinity();
                for (int32_t kt = 0; kt < P; ++kt) {
                    const float* kh = k.data() + static_cast<size_t>(kt) * hidden_ + hoff;
                    double dot = 0.0;
                    for (int32_t d = 0; d < head_dim_; ++d) dot += static_cast<double>(qh[d]) * kh[d];
                    const float sc = static_cast<float>(dot);
                    scores[static_cast<size_t>(kt)] = sc;
                    if (sc > mx) mx = sc;
                }
                double sum = 0.0;
                for (int32_t kt = 0; kt < P; ++kt) {
                    const float e = std::exp(scores[static_cast<size_t>(kt)] - mx);
                    scores[static_cast<size_t>(kt)] = e;
                    sum += e;
                }
                const float inv_sum = (sum > 0.0) ? static_cast<float>(1.0 / sum) : 0.0f;
                float* oh = att.data() + static_cast<size_t>(qt) * hidden_ + hoff;
                std::memset(oh, 0, static_cast<size_t>(head_dim_) * sizeof(float));
                for (int32_t kt = 0; kt < P; ++kt) {
                    const float wt = scores[static_cast<size_t>(kt)] * inv_sum;
                    const float* vh = v.data() + static_cast<size_t>(kt) * hidden_ + hoff;
                    for (int32_t d = 0; d < head_dim_; ++d) oh[d] += wt * vh[d];
                }
            }
        }

        matmul_nt(att.data(), b.o.weight.data(), tmp.data(), P, hidden_, hidden_);
        rms_norm_rows(tmp.data(), b.post_attn.data(), tmp.data(), P, hidden_, eps_);
        for (size_t i = 0; i < h_elems; ++i) h[i] += tmp[i];

        rms_norm_rows(h.data(), b.ln2.data(), normed.data(), P, hidden_, eps_);
        matmul_nt(normed.data(), b.gate.weight.data(), gate.data(), P, hidden_, ffn_);
        matmul_nt(normed.data(), b.up.weight.data(), up.data(), P, hidden_, ffn_);
        for (size_t i = 0; i < f_elems; ++i) gate[i] = gelu_tanh_mm(gate[i]) * up[i];
        matmul_nt(gate.data(), b.down.weight.data(), tmp.data(), P, ffn_, hidden_);
        rms_norm_rows(tmp.data(), b.post_ffn.data(), tmp.data(), P, hidden_, eps_);
        for (size_t i = 0; i < h_elems; ++i) h[i] += tmp[i];
    }

    // 3x3 average pooling * sqrt(hidden)
    const int32_t ph = grid_h / 3;
    const int32_t pw = grid_w / 3;
    const int32_t N  = ph * pw;
    const float sc   = std::sqrt(static_cast<float>(hidden_)) / 9.0f;
    std::vector<float> pooled(static_cast<size_t>(N) * static_cast<size_t>(hidden_), 0.0f);
    for (int32_t oy = 0; oy < ph; ++oy) {
        for (int32_t ox = 0; ox < pw; ++ox) {
            float* dst = pooled.data() + static_cast<size_t>(oy * pw + ox) * hidden_;
            for (int32_t dy = 0; dy < 3; ++dy) {
                for (int32_t dx = 0; dx < 3; ++dx) {
                    const float* src = h.data() + static_cast<size_t>((oy * 3 + dy) * grid_w + ox * 3 + dx) * hidden_;
                    for (int32_t d = 0; d < hidden_; ++d) dst[d] += src[d];
                }
            }
            for (int32_t d = 0; d < hidden_; ++d) dst[d] *= sc;
        }
    }

    // Unweighted RMSNorm -> Linear(hidden -> out_dim)
    rms_norm_rows(pooled.data(), nullptr, pooled.data(), N, hidden_, eps_);
    out_soft_tokens.resize(static_cast<size_t>(N) * static_cast<size_t>(out_dim_));
    matmul_nt(pooled.data(), out_proj_.weight.data(), out_soft_tokens.data(), N, hidden_, out_dim_);
    return true;
}

// ============================================================================
// Gemma4AudioTower
// ============================================================================

bool Gemma4AudioTower::is_audio_mmproj(const GgufArchive& archive) {
    return archive.find_tensor("a.conv1d.0.weight") != nullptr &&
           archive.find_tensor("mm.a.input_projection.weight") != nullptr;
}

void Gemma4AudioTower::destroy() {
    w0_.clear();
    ln0_.clear();
    w1_t_.clear();
    ln1_.clear();
    sub_proj_ = {};
    rel_pos_table_.clear();
    blocks_.clear();
    out_proj_ = {};
    out_proj_bias_.clear();
    soft_proj_ = {};
    initialized_ = false;
}

bool Gemma4AudioTower::init(const std::string& mmproj_path, std::string* err) {
    GgufArchive ar;
    if (!ar.open(mmproj_path, err)) return false;
    return init_from_archive(ar, err);
}

bool Gemma4AudioTower::init_from_buffer(const uint8_t* data, size_t size, std::string* err) {
    GgufArchive ar;
    if (!ar.open_buffer(data, size, err)) return false;
    return init_from_archive(ar, err);
}

bool Gemma4AudioTower::init_from_archive(const GgufArchive& archive, std::string* err) {
    destroy();
    if (!is_audio_mmproj(archive)) {
        if (err) *err = "Archive is not a Gemma 4 audio mmproj GGUF";
        return false;
    }

    const GgufTensorInfo* c0w = archive.find_tensor("a.conv1d.0.weight");
    const GgufTensorInfo* c1w = archive.find_tensor("a.conv1d.1.weight");
    const GgufTensorInfo* sp  = archive.find_tensor("a.input_projection.weight");
    const GgufTensorInfo* op  = archive.find_tensor("a.pre_encode.out.weight");
    const GgufTensorInfo* sfp = archive.find_tensor("mm.a.input_projection.weight");
    const GgufTensorInfo* ff0 = archive.find_tensor("a.blk.0.ffn_up.weight");
    const GgufTensorInfo* pds = archive.find_tensor("a.blk.0.per_dim_scale.weight");
    if (!c0w || !c1w || !sp || !op || !sfp || !ff0 || !pds) {
        if (err) *err = "Missing required audio conformer tensor(s)";
        return false;
    }

    layers_       = static_cast<int32_t>(archive.get_u32("clip.audio.block_count", 12u));
    mel_bins_     = static_cast<int32_t>(archive.get_u32("clip.audio.num_mel_bins", 128u));
    c0_ch_        = static_cast<int32_t>(archive.find_tensor("a.conv1d.0.norm.weight")->ne[0]);
    c1_ch_        = static_cast<int32_t>(archive.find_tensor("a.conv1d.1.norm.weight")->ne[0]);
    hidden_       = static_cast<int32_t>(sp->ne[1]);
    ffn_          = static_cast<int32_t>(ff0->ne[1]);
    head_dim_     = static_cast<int32_t>(pds->ne[0]);
    heads_        = (head_dim_ > 0) ? (hidden_ / head_dim_) : 0;
    out_proj_dim_ = static_cast<int32_t>(op->ne[1]);
    soft_dim_     = static_cast<int32_t>(sfp->ne[1]);
    eps_          = archive.get_f32("clip.audio.attention.layer_norm_epsilon", 1e-6f);

    if (layers_ <= 0 || mel_bins_ <= 0 || c0_ch_ <= 0 || c1_ch_ <= 0 || hidden_ <= 0 ||
        ffn_ <= 0 || head_dim_ <= 0 || heads_ <= 0 || (hidden_ % 2) != 0 ||
        heads_ * head_dim_ != hidden_ || out_proj_dim_ <= 0 || soft_dim_ <= 0) {
        if (err) *err = "Invalid Gemma 4 audio conformer dimensions";
        return false;
    }

    auto load_lin = [&](const std::string& name, int32_t in_d, int32_t out_d, Linear& dst) -> bool {
        dst.in_dim = in_d;
        dst.out_dim = out_d;
        return load_tensor_f32(archive, name, static_cast<size_t>(in_d) * static_cast<size_t>(out_d), dst.weight, err);
    };
    auto load_clipped = [&](const std::string& base, int32_t in_d, int32_t out_d, ClippedLinear& dst) -> bool {
        if (!load_lin(base + ".weight", in_d, out_d, dst.lin)) return false;
        if (archive.find_tensor(base + ".input_min") != nullptr) {
            std::vector<float> tmp;
            dst.has_clip = true;
            if (!load_tensor_f32(archive, base + ".input_min", 1, tmp, err)) return false;
            dst.in_min = tmp[0];
            if (!load_tensor_f32(archive, base + ".input_max", 1, tmp, err)) return false;
            dst.in_max = tmp[0];
            if (!load_tensor_f32(archive, base + ".output_min", 1, tmp, err)) return false;
            dst.out_min = tmp[0];
            if (!load_tensor_f32(archive, base + ".output_max", 1, tmp, err)) return false;
            dst.out_max = tmp[0];
        }
        return true;
    };

    if (!load_tensor_f32(archive, "a.conv1d.0.weight", static_cast<size_t>(c0_ch_) * 9u, w0_, err) ||
        !load_tensor_f32(archive, "a.conv1d.0.norm.weight", static_cast<size_t>(c0_ch_), ln0_, err) ||
        !load_tensor_f32(archive, "a.conv1d.1.norm.weight", static_cast<size_t>(c1_ch_), ln1_, err)) {
        destroy();
        return false;
    }

    std::vector<float> w1_raw;
    if (!load_tensor_f32(archive, "a.conv1d.1.weight", static_cast<size_t>(c1_ch_) * static_cast<size_t>(c0_ch_) * 9u, w1_raw, err)) {
        destroy();
        return false;
    }
    w1_t_.assign(static_cast<size_t>(c1_ch_) * 9u * static_cast<size_t>(c0_ch_), 0.0f);
    for (int32_t oc = 0; oc < c1_ch_; ++oc) {
        for (int32_t ic = 0; ic < c0_ch_; ++ic) {
            for (int32_t ky = 0; ky < 3; ++ky) {
                for (int32_t kx = 0; kx < 3; ++kx) {
                    const size_t dst = ((static_cast<size_t>(oc) * 9u + ky * 3 + kx) * c0_ch_) + ic;
                    const size_t src = (((static_cast<size_t>(oc) * c0_ch_ + ic) * 3) + ky) * 3 + kx;
                    w1_t_[dst] = w1_raw[src];
                }
            }
        }
    }

    if (!load_lin("a.input_projection.weight", static_cast<int32_t>(sp->ne[0]), hidden_, sub_proj_)) {
        destroy();
        return false;
    }

    // Rel pos table: 13 rows of [sin(p * inv), cos(p * inv)], p = 12..0
    const int32_t half_h = hidden_ / 2;
    rel_pos_table_.assign(static_cast<size_t>(kRelPositions) * static_cast<size_t>(hidden_), 0.0f);
    const double denom = (half_h > 1) ? static_cast<double>(half_h - 1) : 1.0;
    for (int32_t p = 0; p < kRelPositions; ++p) {
        const int32_t pos = 12 - p;
        for (int32_t i = 0; i < half_h; ++i) {
            const double inv = std::exp(-static_cast<double>(i) * std::log(10000.0) / denom);
            const double ang = static_cast<double>(pos) * inv;
            rel_pos_table_[static_cast<size_t>(p) * hidden_ + i]          = static_cast<float>(std::sin(ang));
            rel_pos_table_[static_cast<size_t>(p) * hidden_ + half_h + i] = static_cast<float>(std::cos(ang));
        }
    }

    blocks_.resize(static_cast<size_t>(layers_));
    for (int32_t i = 0; i < layers_; ++i) {
        const std::string p = "a.blk." + std::to_string(i) + ".";
        ConformerBlock& b = blocks_[static_cast<size_t>(i)];
        std::vector<float> raw_dw;
        if (!load_tensor_f32(archive, p + "ffn_norm.weight", static_cast<size_t>(hidden_), b.ff1_pre_norm, err) ||
            !load_clipped(p + "ffn_up", hidden_, ffn_, b.ff1_up) ||
            !load_clipped(p + "ffn_down", ffn_, hidden_, b.ff1_down) ||
            !load_tensor_f32(archive, p + "ffn_post_norm.weight", static_cast<size_t>(hidden_), b.ff1_post_norm, err) ||
            !load_tensor_f32(archive, p + "attn_pre_norm.weight", static_cast<size_t>(hidden_), b.attn_pre_norm, err) ||
            !load_clipped(p + "attn_q", hidden_, hidden_, b.q) ||
            !load_clipped(p + "attn_k", hidden_, hidden_, b.k) ||
            !load_clipped(p + "attn_v", hidden_, hidden_, b.v) ||
            !load_lin(p + "attn_k_rel.weight", hidden_, hidden_, b.k_rel) ||
            !load_tensor_f32(archive, p + "per_dim_scale.weight", static_cast<size_t>(head_dim_), b.per_dim_scale, err) ||
            !load_clipped(p + "attn_out", hidden_, hidden_, b.post) ||
            !load_tensor_f32(archive, p + "attn_post_norm.weight", static_cast<size_t>(hidden_), b.attn_post_norm, err) ||
            !load_tensor_f32(archive, p + "conv_norm.weight", static_cast<size_t>(hidden_), b.conv_pre_norm, err) ||
            !load_clipped(p + "conv_pw1", hidden_, 2 * hidden_, b.conv_pw1) ||
            !load_tensor_f32(archive, p + "conv_dw.weight", static_cast<size_t>(hidden_) * kConvKernel, raw_dw, err) ||
            !load_tensor_f32(archive, p + "norm_conv.weight", static_cast<size_t>(hidden_), b.conv_norm, err) ||
            !load_clipped(p + "conv_pw2", hidden_, hidden_, b.conv_pw2) ||
            !load_tensor_f32(archive, p + "ffn_norm_1.weight", static_cast<size_t>(hidden_), b.ff2_pre_norm, err) ||
            !load_clipped(p + "ffn_up_1", hidden_, ffn_, b.ff2_up) ||
            !load_clipped(p + "ffn_down_1", ffn_, hidden_, b.ff2_down) ||
            !load_tensor_f32(archive, p + "ffn_post_norm_1.weight", static_cast<size_t>(hidden_), b.ff2_post_norm, err) ||
            !load_tensor_f32(archive, p + "ln2.weight", static_cast<size_t>(hidden_), b.norm_out, err)) {
            destroy();
            return false;
        }
        b.conv_dw_tap_major.assign(static_cast<size_t>(kConvKernel) * static_cast<size_t>(hidden_), 0.0f);
        for (int32_t ch = 0; ch < hidden_; ++ch) {
            for (int32_t tap = 0; tap < kConvKernel; ++tap) {
                b.conv_dw_tap_major[static_cast<size_t>(tap) * hidden_ + ch] = raw_dw[static_cast<size_t>(ch) * kConvKernel + tap];
            }
        }
    }

    if (!load_lin("a.pre_encode.out.weight", hidden_, out_proj_dim_, out_proj_) ||
        !load_tensor_f32(archive, "a.pre_encode.out.bias", static_cast<size_t>(out_proj_dim_), out_proj_bias_, err) ||
        !load_lin("mm.a.input_projection.weight", out_proj_dim_, soft_dim_, soft_proj_)) {
        destroy();
        return false;
    }

    initialized_ = true;
    return true;
}

bool Gemma4AudioTower::encode(const float* log_mel,
                              int32_t num_frames,
                              std::vector<float>& out_soft_tokens,
                              std::string* err) const {
    if (!initialized_) {
        if (err) *err = "Gemma4AudioTower is not initialized";
        return false;
    }
    if (num_frames == 0) {
        out_soft_tokens.clear();
        return true;
    }
    if (!log_mel || num_frames < 0) {
        if (err) *err = "Invalid log_mel input";
        return false;
    }

    auto run_clipped = [](const ClippedLinear& cl, float* in_buf, int32_t rows, float* out_buf) {
        if (cl.has_clip) {
            const size_t ni = static_cast<size_t>(rows) * static_cast<size_t>(cl.lin.in_dim);
            for (size_t i = 0; i < ni; ++i) in_buf[i] = std::clamp(in_buf[i], cl.in_min, cl.in_max);
        }
        matmul_nt(in_buf, cl.lin.weight.data(), out_buf, rows, cl.lin.in_dim, cl.lin.out_dim);
        if (cl.has_clip) {
            const size_t no = static_cast<size_t>(rows) * static_cast<size_t>(cl.lin.out_dim);
            for (size_t i = 0; i < no; ++i) out_buf[i] = std::clamp(out_buf[i], cl.out_min, cl.out_max);
        }
    };

    // 1. Two-stage stride-2 Conv2d subsampling + LayerNorm + ReLU
    const int32_t t1 = (num_frames - 1) / 2 + 1;
    const int32_t f1 = (mel_bins_ - 1) / 2 + 1;
    const int32_t m0 = t1 * f1;
    std::vector<float> col0(static_cast<size_t>(m0) * 9u, 0.0f);
    for (int32_t yt = 0; yt < t1; ++yt) {
        const int32_t in_t = yt * 2;
        for (int32_t xf = 0; xf < f1; ++xf) {
            const int32_t in_f = xf * 2;
            float* c9 = col0.data() + static_cast<size_t>(yt * f1 + xf) * 9u;
            for (int32_t ky = 0; ky < 3; ++ky) {
                const int32_t pt = in_t - 1 + ky;
                if (pt < 0 || pt >= num_frames) continue;
                for (int32_t kx = 0; kx < 3; ++kx) {
                    const int32_t pf = in_f - 1 + kx;
                    if (pf >= 0 && pf < mel_bins_) {
                        c9[ky * 3 + kx] = log_mel[static_cast<size_t>(pt) * mel_bins_ + pf];
                    }
                }
            }
        }
    }
    std::vector<float> c0(static_cast<size_t>(m0) * static_cast<size_t>(c0_ch_), 0.0f);
    matmul_nt(col0.data(), w0_.data(), c0.data(), m0, 9, c0_ch_);
    layer_norm_relu_rows(c0.data(), ln0_.data(), m0, c0_ch_, eps_);

    const int32_t t_sub = (t1 - 1) / 2 + 1;
    const int32_t f2    = (f1 - 1) / 2 + 1;
    const int32_t m1    = t_sub * f2;
    const int32_t k1    = 9 * c0_ch_;
    std::vector<float> col1(static_cast<size_t>(m1) * static_cast<size_t>(k1), 0.0f);
    for (int32_t yt = 0; yt < t_sub; ++yt) {
        const int32_t in_t = yt * 2;
        for (int32_t xf = 0; xf < f2; ++xf) {
            const int32_t in_f = xf * 2;
            float* dst = col1.data() + static_cast<size_t>(yt * f2 + xf) * static_cast<size_t>(k1);
            for (int32_t ky = 0; ky < 3; ++ky) {
                const int32_t pt = in_t - 1 + ky;
                if (pt < 0 || pt >= t1) continue;
                for (int32_t kx = 0; kx < 3; ++kx) {
                    const int32_t pf = in_f - 1 + kx;
                    if (pf >= 0 && pf < f1) {
                        std::memcpy(dst + static_cast<size_t>(ky * 3 + kx) * c0_ch_,
                                    c0.data() + static_cast<size_t>(pt * f1 + pf) * c0_ch_,
                                    static_cast<size_t>(c0_ch_) * sizeof(float));
                    }
                }
            }
        }
    }
    std::vector<float> c1(static_cast<size_t>(m1) * static_cast<size_t>(c1_ch_), 0.0f);
    matmul_nt(col1.data(), w1_t_.data(), c1.data(), m1, k1, c1_ch_);
    layer_norm_relu_rows(c1.data(), ln1_.data(), m1, c1_ch_, eps_);

    // Linear flatten -> hidden
    const size_t h_elems = static_cast<size_t>(t_sub) * static_cast<size_t>(hidden_);
    const size_t f_elems = static_cast<size_t>(t_sub) * static_cast<size_t>(ffn_);
    std::vector<float> h(h_elems, 0.0f);
    matmul_nt(c1.data(), sub_proj_.weight.data(), h.data(), t_sub, sub_proj_.in_dim, hidden_);

    // 2. Conformer blocks
    std::vector<float> tmp_h(h_elems), res(h_elems), ffn_buf(f_elems);
    std::vector<float> q(h_elems), k(h_elems), v(h_elems), attn_out(h_elems);
    std::vector<float> pw1(h_elems * 2u), glu(h_elems), dw(h_elems);
    std::vector<float> rel_keys(static_cast<size_t>(kRelPositions) * static_cast<size_t>(hidden_));
    std::vector<float> q_scale_vec(static_cast<size_t>(head_dim_));
    const float q_scale = static_cast<float>(std::pow(static_cast<double>(head_dim_), -0.5) / std::log(2.0));
    const float k_scale = static_cast<float>(std::log(1.0 + std::exp(1.0)) / std::log(2.0));

    for (int32_t l = 0; l < layers_; ++l) {
        const ConformerBlock& b = blocks_[static_cast<size_t>(l)];

        // FF1 (0.5x)
        rms_norm_rows(h.data(), b.ff1_pre_norm.data(), tmp_h.data(), t_sub, hidden_, eps_);
        run_clipped(b.ff1_up, tmp_h.data(), t_sub, ffn_buf.data());
        for (size_t i = 0; i < f_elems; ++i) ffn_buf[i] = silu_mm(ffn_buf[i]);
        run_clipped(b.ff1_down, ffn_buf.data(), t_sub, tmp_h.data());
        rms_norm_rows(tmp_h.data(), b.ff1_post_norm.data(), tmp_h.data(), t_sub, hidden_, eps_);
        for (size_t i = 0; i < h_elems; ++i) h[i] += 0.5f * tmp_h[i];

        // Chunked Relative MHSA
        res = h;
        rms_norm_rows(h.data(), b.attn_pre_norm.data(), tmp_h.data(), t_sub, hidden_, eps_);
        run_clipped(b.q, tmp_h.data(), t_sub, q.data());
        run_clipped(b.k, tmp_h.data(), t_sub, k.data());
        run_clipped(b.v, tmp_h.data(), t_sub, v.data());
        for (int32_t d = 0; d < head_dim_; ++d) q_scale_vec[static_cast<size_t>(d)] = q_scale * b.per_dim_scale[static_cast<size_t>(d)];
        for (int32_t t = 0; t < t_sub; ++t) {
            for (int32_t hd = 0; hd < heads_; ++hd) {
                float* qh = q.data() + static_cast<size_t>(t) * hidden_ + hd * head_dim_;
                float* kh = k.data() + static_cast<size_t>(t) * hidden_ + hd * head_dim_;
                for (int32_t d = 0; d < head_dim_; ++d) {
                    qh[d] *= q_scale_vec[static_cast<size_t>(d)];
                    kh[d] *= k_scale;
                }
            }
        }
        matmul_nt(rel_pos_table_.data(), b.k_rel.weight.data(), rel_keys.data(), kRelPositions, hidden_, hidden_);
        const int32_t n_blocks = (t_sub + kChunkSize - 1) / kChunkSize;
        for (int32_t cb = 0; cb < n_blocks; ++cb) {
            const int32_t q_start = cb * kChunkSize;
            const int32_t q_cnt   = std::min<int32_t>(kChunkSize, t_sub - q_start);
            const int32_t ctx_start = cb * kChunkSize - 12;
            for (int32_t hd = 0; hd < heads_; ++hd) {
                const int32_t hoff = hd * head_dim_;
                float bd_raw[kChunkSize * kRelPositions]{};
                float bd_shifted[kChunkSize * kContextSize]{};
                for (int32_t qi = 0; qi < q_cnt; ++qi) {
                    const float* qh = q.data() + static_cast<size_t>(q_start + qi) * hidden_ + hoff;
                    for (int32_t p = 0; p < kRelPositions; ++p) {
                        const float* rkh = rel_keys.data() + static_cast<size_t>(p) * hidden_ + hoff;
                        double dot = 0.0;
                        for (int32_t d = 0; d < head_dim_; ++d) dot += static_cast<double>(qh[d]) * rkh[d];
                        bd_raw[qi * kRelPositions + p] = static_cast<float>(dot);
                    }
                }
                for (int32_t qi = 0; qi < kChunkSize; ++qi) {
                    for (int32_t ki = 0; ki < kContextSize; ++ki) {
                        const int32_t flat = qi * kContextSize + ki;
                        const int32_t r = flat / (kContextSize + 1);
                        const int32_t c = flat % (kContextSize + 1);
                        if (c < kRelPositions && r < kChunkSize) {
                            bd_shifted[qi * kContextSize + ki] = bd_raw[r * kRelPositions + c];
                        }
                    }
                }
                for (int32_t qi = 0; qi < q_cnt; ++qi) {
                    const int32_t gq = q_start + qi;
                    const float* qh = q.data() + static_cast<size_t>(gq) * hidden_ + hoff;
                    float scores[kContextSize]{};
                    float mx = -std::numeric_limits<float>::infinity();
                    for (int32_t ki = 0; ki < kContextSize; ++ki) {
                        const int32_t gk = ctx_start + ki;
                        const bool valid = (gk >= 0 && gk < t_sub && gk <= gq && (gq - gk) < 12);
                        if (!valid) {
                            scores[ki] = -1e9f;
                            if (-1e9f > mx) mx = -1e9f;
                            continue;
                        }
                        const float* kh = k.data() + static_cast<size_t>(gk) * hidden_ + hoff;
                        double dot = 0.0;
                        for (int32_t d = 0; d < head_dim_; ++d) dot += static_cast<double>(qh[d]) * kh[d];
                        const float s = static_cast<float>(dot) + bd_shifted[qi * kContextSize + ki];
                        const float capped = 50.0f * std::tanh(s / 50.0f);
                        scores[ki] = capped;
                        if (capped > mx) mx = capped;
                    }
                    double sum = 0.0;
                    for (int32_t ki = 0; ki < kContextSize; ++ki) {
                        const float e = std::exp(scores[ki] - mx);
                        scores[ki] = e;
                        sum += e;
                    }
                    const float inv_s = static_cast<float>(1.0 / sum);
                    float* oh = attn_out.data() + static_cast<size_t>(gq) * hidden_ + hoff;
                    std::memset(oh, 0, static_cast<size_t>(head_dim_) * sizeof(float));
                    for (int32_t ki = 0; ki < kContextSize; ++ki) {
                        const int32_t gk = ctx_start + ki;
                        if (gk < 0 || gk >= t_sub) continue;
                        const float wt = scores[ki] * inv_s;
                        const float* vh = v.data() + static_cast<size_t>(gk) * hidden_ + hoff;
                        for (int32_t d = 0; d < head_dim_; ++d) oh[d] += wt * vh[d];
                    }
                }
            }
        }
        run_clipped(b.post, attn_out.data(), t_sub, tmp_h.data());
        rms_norm_rows(tmp_h.data(), b.attn_post_norm.data(), tmp_h.data(), t_sub, hidden_, eps_);
        for (size_t i = 0; i < h_elems; ++i) h[i] = res[i] + tmp_h[i];

        // LConv1d (GLU + causal depthwise conv kernel 5 + norm + SiLU + pw2)
        res = h;
        rms_norm_rows(h.data(), b.conv_pre_norm.data(), tmp_h.data(), t_sub, hidden_, eps_);
        run_clipped(b.conv_pw1, tmp_h.data(), t_sub, pw1.data());
        for (int32_t t = 0; t < t_sub; ++t) {
            const float* a = pw1.data() + static_cast<size_t>(t) * (2 * hidden_);
            const float* g = a + hidden_;
            float* dst     = glu.data() + static_cast<size_t>(t) * hidden_;
            for (int32_t d = 0; d < hidden_; ++d) dst[d] = a[d] * sigmoid_mm(g[d]);
        }
        std::fill(dw.begin(), dw.end(), 0.0f);
        for (int32_t t = 0; t < t_sub; ++t) {
            float* dst = dw.data() + static_cast<size_t>(t) * hidden_;
            for (int32_t tap = 0; tap < kConvKernel; ++tap) {
                const int32_t src_t = t - (kConvKernel - 1) + tap;
                if (src_t < 0) continue;
                const float* src = glu.data() + static_cast<size_t>(src_t) * hidden_;
                const float* w   = b.conv_dw_tap_major.data() + static_cast<size_t>(tap) * hidden_;
                for (int32_t d = 0; d < hidden_; ++d) dst[d] += src[d] * w[d];
            }
        }
        rms_norm_rows(dw.data(), b.conv_norm.data(), dw.data(), t_sub, hidden_, eps_);
        for (size_t i = 0; i < h_elems; ++i) dw[i] = silu_mm(dw[i]);
        run_clipped(b.conv_pw2, dw.data(), t_sub, tmp_h.data());
        for (size_t i = 0; i < h_elems; ++i) h[i] = res[i] + tmp_h[i];

        // FF2 (0.5x)
        rms_norm_rows(h.data(), b.ff2_pre_norm.data(), tmp_h.data(), t_sub, hidden_, eps_);
        run_clipped(b.ff2_up, tmp_h.data(), t_sub, ffn_buf.data());
        for (size_t i = 0; i < f_elems; ++i) ffn_buf[i] = silu_mm(ffn_buf[i]);
        run_clipped(b.ff2_down, ffn_buf.data(), t_sub, tmp_h.data());
        rms_norm_rows(tmp_h.data(), b.ff2_post_norm.data(), tmp_h.data(), t_sub, hidden_, eps_);
        for (size_t i = 0; i < h_elems; ++i) h[i] += 0.5f * tmp_h[i];

        rms_norm_rows(h.data(), b.norm_out.data(), h.data(), t_sub, hidden_, eps_);
    }

    // 3. Output projection + bias -> unweighted RMSNorm -> soft token projection
    std::vector<float> tower_out(static_cast<size_t>(t_sub) * static_cast<size_t>(out_proj_dim_), 0.0f);
    matmul_nt(h.data(), out_proj_.weight.data(), tower_out.data(), t_sub, hidden_, out_proj_dim_);
    for (int32_t t = 0; t < t_sub; ++t) {
        float* row = tower_out.data() + static_cast<size_t>(t) * out_proj_dim_;
        for (int32_t d = 0; d < out_proj_dim_; ++d) row[d] += out_proj_bias_[static_cast<size_t>(d)];
    }
    rms_norm_rows(tower_out.data(), nullptr, tower_out.data(), t_sub, out_proj_dim_, eps_);
    out_soft_tokens.resize(static_cast<size_t>(t_sub) * static_cast<size_t>(soft_dim_));
    matmul_nt(tower_out.data(), soft_proj_.weight.data(), out_soft_tokens.data(), t_sub, out_proj_dim_, soft_dim_);
    return true;
}

} // namespace strix
