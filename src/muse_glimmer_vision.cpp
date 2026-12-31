#include "strix/muse_glimmer_vision.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <thread>

namespace strix {

namespace {

inline float mg_f16_to_f32(uint16_t h) noexcept {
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

inline float mg_bf16_to_f32(uint16_t b) noexcept {
    const uint32_t u = static_cast<uint32_t>(b) << 16;
    float out = 0.0f;
    std::memcpy(&out, &u, sizeof(out));
    return out;
}

inline uint16_t read_u16_le(const uint8_t* p) noexcept {
    return static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8);
}

inline void get_scale_min_k4(int j, const uint8_t* q, uint8_t& d, uint8_t& m) noexcept {
    if (j < 4) {
        d = q[j] & 63u;
        m = q[j + 4] & 63u;
    } else {
        d = (q[j + 4] & 0x0Fu) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4)    | ((q[j]     >> 6) << 4);
    }
}

bool dequant_row_portable(GgmlType type, const uint8_t* src, size_t n, float* dst) {
    switch (type) {
        case GgmlType::F32:
            std::memcpy(dst, src, n * sizeof(float));
            return true;
        case GgmlType::F16: {
            const auto* s = reinterpret_cast<const uint16_t*>(src);
            for (size_t i = 0; i < n; ++i) dst[i] = mg_f16_to_f32(s[i]);
            return true;
        }
        case GgmlType::BF16: {
            const auto* s = reinterpret_cast<const uint16_t*>(src);
            for (size_t i = 0; i < n; ++i) dst[i] = mg_bf16_to_f32(s[i]);
            return true;
        }
        case GgmlType::Q4_0: {
            if ((n % 32u) != 0u) return false;
            const size_t nb = n / 32u;
            for (size_t b = 0; b < nb; ++b) {
                const uint8_t* bp = src + b * 18u;
                const float d = mg_f16_to_f32(read_u16_le(bp));
                const uint8_t* qs = bp + 2;
                float* o = dst + b * 32u;
                for (int j = 0; j < 16; ++j) {
                    const int v0 = static_cast<int>(qs[j] & 0x0Fu) - 8;
                    const int v1 = static_cast<int>(qs[j] >> 4) - 8;
                    o[j]      = static_cast<float>(v0) * d;
                    o[j + 16] = static_cast<float>(v1) * d;
                }
            }
            return true;
        }
        case GgmlType::Q4_1: {
            if ((n % 32u) != 0u) return false;
            const size_t nb = n / 32u;
            for (size_t b = 0; b < nb; ++b) {
                const uint8_t* bp = src + b * 20u;
                const float d = mg_f16_to_f32(read_u16_le(bp));
                const float m = mg_f16_to_f32(read_u16_le(bp + 2));
                const uint8_t* qs = bp + 4;
                float* o = dst + b * 32u;
                for (int j = 0; j < 16; ++j) {
                    const int v0 = static_cast<int>(qs[j] & 0x0Fu);
                    const int v1 = static_cast<int>(qs[j] >> 4);
                    o[j]      = static_cast<float>(v0) * d + m;
                    o[j + 16] = static_cast<float>(v1) * d + m;
                }
            }
            return true;
        }
        case GgmlType::Q8_0: {
            if ((n % 32u) != 0u) return false;
            const size_t nb = n / 32u;
            for (size_t b = 0; b < nb; ++b) {
                const uint8_t* bp = src + b * 34u;
                const float d = mg_f16_to_f32(read_u16_le(bp));
                const auto* qs = reinterpret_cast<const int8_t*>(bp + 2);
                float* o = dst + b * 32u;
                for (int j = 0; j < 32; ++j) {
                    o[j] = static_cast<float>(qs[j]) * d;
                }
            }
            return true;
        }
        case GgmlType::Q4_K: {
            if ((n % 256u) != 0u) return false;
            const size_t nb = n / 256u;
            for (size_t b = 0; b < nb; ++b) {
                const uint8_t* bp = src + b * 144u;
                const float d    = mg_f16_to_f32(read_u16_le(bp));
                const float dmin = mg_f16_to_f32(read_u16_le(bp + 2));
                const uint8_t* scales = bp + 4;
                const uint8_t* qs = bp + 16;
                float* o = dst + b * 256u;
                int is = 0;
                for (int j = 0; j < 256; j += 64) {
                    uint8_t sc1, m1, sc2, m2;
                    get_scale_min_k4(is + 0, scales, sc1, m1);
                    get_scale_min_k4(is + 1, scales, sc2, m2);
                    const float d1 = d * sc1, mn1 = dmin * m1;
                    const float d2 = d * sc2, mn2 = dmin * m2;
                    for (int l = 0; l < 32; ++l) o[j + l]      = d1 * static_cast<float>(qs[l] & 0x0Fu) - mn1;
                    for (int l = 0; l < 32; ++l) o[j + 32 + l] = d2 * static_cast<float>(qs[l] >> 4)    - mn2;
                    qs += 32;
                    is += 2;
                }
            }
            return true;
        }
        case GgmlType::Q5_K: {
            if ((n % 256u) != 0u) return false;
            const size_t nb = n / 256u;
            for (size_t b = 0; b < nb; ++b) {
                const uint8_t* bp = src + b * 176u;
                const float d    = mg_f16_to_f32(read_u16_le(bp));
                const float dmin = mg_f16_to_f32(read_u16_le(bp + 2));
                const uint8_t* scales = bp + 4;
                const uint8_t* qh = bp + 16;
                const uint8_t* ql = bp + 48;
                float* o = dst + b * 256u;
                int is = 0;
                uint8_t u1 = 1, u2 = 2;
                for (int j = 0; j < 256; j += 64) {
                    uint8_t sc1, m1, sc2, m2;
                    get_scale_min_k4(is + 0, scales, sc1, m1);
                    get_scale_min_k4(is + 1, scales, sc2, m2);
                    const float d1 = d * sc1, mn1 = dmin * m1;
                    const float d2 = d * sc2, mn2 = dmin * m2;
                    for (int l = 0; l < 32; ++l) {
                        const int v = static_cast<int>(ql[l] & 0x0Fu) + ((qh[l] & u1) ? 16 : 0);
                        o[j + l] = d1 * static_cast<float>(v) - mn1;
                    }
                    for (int l = 0; l < 32; ++l) {
                        const int v = static_cast<int>(ql[l] >> 4) + ((qh[l] & u2) ? 16 : 0);
                        o[j + 32 + l] = d2 * static_cast<float>(v) - mn2;
                    }
                    ql += 32;
                    is += 2;
                    u1 = static_cast<uint8_t>(u1 << 2);
                    u2 = static_cast<uint8_t>(u2 << 2);
                }
            }
            return true;
        }
        case GgmlType::Q6_K: {
            if ((n % 256u) != 0u) return false;
            const size_t nb = n / 256u;
            for (size_t b = 0; b < nb; ++b) {
                const uint8_t* bp = src + b * 210u;
                const uint8_t* ql = bp;
                const uint8_t* qh = bp + 128;
                const auto*    sc = reinterpret_cast<const int8_t*>(bp + 192);
                const float    d  = mg_f16_to_f32(read_u16_le(bp + 208));
                float* o = dst + b * 256u;
                for (int n128 = 0; n128 < 256; n128 += 128) {
                    for (int l = 0; l < 32; ++l) {
                        const int is = l / 16;
                        const int q1 = static_cast<int>((ql[l +  0] & 0x0Fu) | (((qh[l] >> 0) & 3u) << 4)) - 32;
                        const int q2 = static_cast<int>((ql[l + 32] & 0x0Fu) | (((qh[l] >> 2) & 3u) << 4)) - 32;
                        const int q3 = static_cast<int>((ql[l +  0] >> 4)    | (((qh[l] >> 4) & 3u) << 4)) - 32;
                        const int q4 = static_cast<int>((ql[l + 32] >> 4)    | (((qh[l] >> 6) & 3u) << 4)) - 32;
                        o[l +  0] = d * static_cast<float>(sc[is + 0]) * static_cast<float>(q1);
                        o[l + 32] = d * static_cast<float>(sc[is + 2]) * static_cast<float>(q2);
                        o[l + 64] = d * static_cast<float>(sc[is + 4]) * static_cast<float>(q3);
                        o[l + 96] = d * static_cast<float>(sc[is + 6]) * static_cast<float>(q4);
                    }
                    o  += 128;
                    ql += 64;
                    qh += 32;
                    sc += 8;
                }
            }
            return true;
        }
        default:
            return false;
    }
}

bool load_mg_tensor_f32(const GgufArchive& archive,
                        const std::string& name,
                        size_t expected_elems,
                        std::vector<float>& out,
                        std::string* err) {
    const GgufTensorInfo* ti = archive.find_tensor(name);
    if (!ti || !ti->host_ptr) {
        if (err) *err = "Missing Muse-Glimmer vision tensor: " + name;
        return false;
    }
    const uint64_t ne0 = ti->ne[0];
    const uint64_t n_rows = ti->ne[1] * ti->ne[2] * ti->ne[3];
    const uint64_t total = ne0 * n_rows;
    if (expected_elems > 0 && total != expected_elems) {
        if (err) *err = "Muse-Glimmer tensor shape mismatch for " + name;
        return false;
    }
    out.resize(static_cast<size_t>(total));
    const size_t row_bytes = ggml_row_bytes(ti->type, ne0);
    if (row_bytes == 0) {
        if (err) *err = "Unsupported Muse-Glimmer tensor dtype for " + name + " (" + ggml_type_name(ti->type) + ")";
        return false;
    }
    for (uint64_t r = 0; r < n_rows; ++r) {
        if (!dequant_row_portable(ti->type,
                                  ti->host_ptr + static_cast<size_t>(r) * row_bytes,
                                  static_cast<size_t>(ne0),
                                  out.data() + static_cast<size_t>(r) * static_cast<size_t>(ne0))) {
            if (err) *err = "Failed to dequantize Muse-Glimmer tensor " + name + " (" + ggml_type_name(ti->type) + ")";
            return false;
        }
    }
    return true;
}

inline float gelu_erf_mg(float x) noexcept {
    constexpr float kInvSqrt2 = 0.70710678118654752440f;
    return 0.5f * x * (1.0f + std::erff(x * kInvSqrt2));
}

void layer_norm_rows(const float* src,
                     const float* w,
                     const float* b,
                     float* dst,
                     int32_t rows,
                     int32_t dim,
                     float eps) {
    for (int32_t r = 0; r < rows; ++r) {
        const float* s = src + static_cast<size_t>(r) * static_cast<size_t>(dim);
        float* d       = dst + static_cast<size_t>(r) * static_cast<size_t>(dim);
        double mean = 0.0;
        for (int32_t i = 0; i < dim; ++i) mean += static_cast<double>(s[i]);
        mean /= static_cast<double>(dim);
        double var = 0.0;
        for (int32_t i = 0; i < dim; ++i) {
            const double df = static_cast<double>(s[i]) - mean;
            var += df * df;
        }
        const float inv = static_cast<float>(1.0 / std::sqrt(var / static_cast<double>(dim) + static_cast<double>(eps)));
        const float mf  = static_cast<float>(mean);
        for (int32_t i = 0; i < dim; ++i) {
            float v = (s[i] - mf) * inv;
            if (w) v *= w[i];
            if (b) v += b[i];
            d[i] = v;
        }
    }
}

void matmul_nt_bias_mt(const float* x,
                       const float* w,
                       const float* bias,
                       float* y,
                       int32_t rows,
                       int32_t in_dim,
                       int32_t out_dim) {
    const uint64_t work = static_cast<uint64_t>(rows) * static_cast<uint64_t>(out_dim) * static_cast<uint64_t>(in_dim);
    const unsigned hw = std::thread::hardware_concurrency();
    const int32_t n_threads = (work >= 2000000ULL && hw > 1u && rows > 1)
        ? std::min<int32_t>(rows, static_cast<int32_t>(std::min<unsigned>(hw, 16u)))
        : 1;

    auto worker = [&](int32_t r0, int32_t r1) {
        for (int32_t r = r0; r < r1; ++r) {
            const float* xr = x + static_cast<size_t>(r) * static_cast<size_t>(in_dim);
            float* yr       = y + static_cast<size_t>(r) * static_cast<size_t>(out_dim);
            for (int32_t o = 0; o < out_dim; ++o) {
                const float* wr = w + static_cast<size_t>(o) * static_cast<size_t>(in_dim);
                float acc = bias ? bias[o] : 0.0f;
                int32_t i = 0;
                for (; i + 3 < in_dim; i += 4) {
                    acc += xr[i] * wr[i] + xr[i + 1] * wr[i + 1]
                         + xr[i + 2] * wr[i + 2] + xr[i + 3] * wr[i + 3];
                }
                for (; i < in_dim; ++i) {
                    acc += xr[i] * wr[i];
                }
                yr[o] = acc;
            }
        }
    };

    if (n_threads <= 1) {
        worker(0, rows);
        return;
    }

    std::vector<std::thread> threads;
    threads.reserve(static_cast<size_t>(n_threads));
    const int32_t chunk = (rows + n_threads - 1) / n_threads;
    for (int32_t t = 0; t < n_threads; ++t) {
        const int32_t r0 = t * chunk;
        const int32_t r1 = std::min<int32_t>(rows, r0 + chunk);
        if (r0 < r1) threads.emplace_back(worker, r0, r1);
    }
    for (auto& th : threads) th.join();
}

void reorder_conv2d_patch_weight(const GgufTensorInfo& ti,
                                 const std::vector<float>& raw,
                                 int32_t hidden,
                                 int32_t patch_in_dim,
                                 std::vector<float>& out_w) {
    out_w.assign(static_cast<size_t>(hidden) * static_cast<size_t>(patch_in_dim), 0.0f);
    if (ti.n_dims >= 4 && ti.ne[2] == 3 && ti.ne[0] == ti.ne[1]) {
        const int32_t ps = static_cast<int32_t>(ti.ne[0]);
        for (int32_t o = 0; o < hidden; ++o) {
            for (int32_t c = 0; c < 3; ++c) {
                for (int32_t py = 0; py < ps; ++py) {
                    for (int32_t px = 0; px < ps; ++px) {
                        const size_t dst = static_cast<size_t>(o) * static_cast<size_t>(patch_in_dim)
                                         + static_cast<size_t>(py * ps + px) * 3u + static_cast<size_t>(c);
                        const size_t src = ((((static_cast<size_t>(o) * 3u + static_cast<size_t>(c)) * static_cast<size_t>(ps))
                                         + static_cast<size_t>(py)) * static_cast<size_t>(ps)) + static_cast<size_t>(px);
                        out_w[dst] = raw[src];
                    }
                }
            }
        }
    } else {
        out_w = raw;
    }
}

// Bilinear resize of 2D grid [src_h, src_w, C] -> [dst_h, dst_w, C] (align_corners = false,
// matching ggml_interpolate GGML_SCALE_MODE_BILINEAR / PyTorch interpolate).
void bilinear_resize_pos_embd(const float* src,
                              int32_t src_h,
                              int32_t src_w,
                              float* dst,
                              int32_t dst_h,
                              int32_t dst_w,
                              int32_t dim) {
    const float scale_y = static_cast<float>(src_h) / static_cast<float>(dst_h);
    const float scale_x = static_cast<float>(src_w) / static_cast<float>(dst_w);
    for (int32_t y = 0; y < dst_h; ++y) {
        const float fy = std::clamp((static_cast<float>(y) + 0.5f) * scale_y - 0.5f, 0.0f, static_cast<float>(src_h - 1));
        const int32_t y0 = static_cast<int32_t>(std::floor(fy));
        const int32_t y1 = std::min<int32_t>(y0 + 1, src_h - 1);
        const float wy1 = fy - static_cast<float>(y0);
        const float wy0 = 1.0f - wy1;
        for (int32_t x = 0; x < dst_w; ++x) {
            const float fx = std::clamp((static_cast<float>(x) + 0.5f) * scale_x - 0.5f, 0.0f, static_cast<float>(src_w - 1));
            const int32_t x0 = static_cast<int32_t>(std::floor(fx));
            const int32_t x1 = std::min<int32_t>(x0 + 1, src_w - 1);
            const float wx1 = fx - static_cast<float>(x0);
            const float wx0 = 1.0f - wx1;

            const float w00 = wy0 * wx0;
            const float w01 = wy0 * wx1;
            const float w10 = wy1 * wx0;
            const float w11 = wy1 * wx1;

            const float* p00 = src + static_cast<size_t>(y0 * src_w + x0) * static_cast<size_t>(dim);
            const float* p01 = src + static_cast<size_t>(y0 * src_w + x1) * static_cast<size_t>(dim);
            const float* p10 = src + static_cast<size_t>(y1 * src_w + x0) * static_cast<size_t>(dim);
            const float* p11 = src + static_cast<size_t>(y1 * src_w + x1) * static_cast<size_t>(dim);
            float* out       = dst + static_cast<size_t>(y * dst_w + x) * static_cast<size_t>(dim);
            for (int32_t c = 0; c < dim; ++c) {
                out[c] = w00 * p00[c] + w01 * p01[c] + w10 * p10[c] + w11 * p11[c];
            }
        }
    }
}

} // namespace

bool MuseGlimmerVisionTower::is_muse_glimmer_mmproj(const GgufArchive& archive) {
    const std::string ptype = archive.get_str("clip.vision.projector_type", "");
    if (ptype == "muse-glimmer-1.5" || ptype == "muse-glimmer") {
        return true;
    }
    // Structural fallback when projector_type matches tensor layout
    return archive.find_tensor("v.patch_embd.weight") != nullptr &&
           archive.find_tensor("v.pre_ln.weight") != nullptr &&
           archive.find_tensor("v.post_ln.weight") != nullptr &&
           archive.find_tensor("mm.0.weight") != nullptr &&
           archive.find_tensor("mm.1.weight") != nullptr &&
           archive.find_tensor("mm.2.weight") != nullptr;
}

void MuseGlimmerVisionTower::destroy() {
    projector_type_.clear();
    is_v1_5_ = true;
    patch_proj0_ = {};
    patch_proj1_ = {};
    pos_embd_.clear();
    pre_ln_w_.clear();
    pre_ln_b_.clear();
    post_ln_w_.clear();
    post_ln_b_.clear();
    blocks_.clear();
    mm0_ = {};
    mm1_ = {};
    mm2_ = {};
    initialized_ = false;
}

bool MuseGlimmerVisionTower::init(const std::string& mmproj_path, std::string* err) {
    GgufArchive ar;
    if (!ar.open(mmproj_path, err)) return false;
    return init_from_archive(ar, err);
}

bool MuseGlimmerVisionTower::init_from_buffer(const uint8_t* data, size_t size, std::string* err) {
    GgufArchive ar;
    if (!ar.open_buffer(data, size, err)) return false;
    return init_from_archive(ar, err);
}

bool MuseGlimmerVisionTower::init_from_archive(const GgufArchive& archive, std::string* err) {
    destroy();
    if (!is_muse_glimmer_mmproj(archive)) {
        if (err) *err = "Archive is not a Muse-Glimmer (1.0/1.5) vision mmproj GGUF";
        return false;
    }

    projector_type_ = archive.get_str("clip.vision.projector_type", "muse-glimmer-1.5");
    is_v1_5_        = (projector_type_ != "muse-glimmer");

    const GgufTensorInfo* pe0 = archive.find_tensor("v.patch_embd.weight");
    const GgufTensorInfo* pt  = archive.find_tensor("v.position_embd.weight");
    const GgufTensorInfo* m0  = archive.find_tensor("mm.0.weight");
    const GgufTensorInfo* m1  = archive.find_tensor("mm.1.weight");
    const GgufTensorInfo* m2  = archive.find_tensor("mm.2.weight");
    const GgufTensorInfo* u0  = archive.find_tensor("v.blk.0.ffn_up.weight");
    if (!pe0 || !pt || !m0 || !m1 || !m2 || !u0) {
        if (err) *err = "Missing required Muse-Glimmer vision tensor(s)";
        return false;
    }

    layers_        = static_cast<int32_t>(archive.get_u32("clip.vision.block_count", 50u));
    hidden_        = static_cast<int32_t>(archive.get_u32("clip.vision.embedding_length", static_cast<uint32_t>(pt->ne[0])));
    heads_         = static_cast<int32_t>(archive.get_u32("clip.vision.attention.head_count", 16u));
    ffn_           = static_cast<int32_t>(archive.get_u32("clip.vision.feed_forward_length", static_cast<uint32_t>(u0->ne[1])));
    out_dim_       = static_cast<int32_t>(archive.get_u32("clip.vision.projection_dim", static_cast<uint32_t>(m2->ne[1])));
    patch_size_    = static_cast<int32_t>(archive.get_u32("clip.vision.patch_size", static_cast<uint32_t>(pe0->ne[0])));
    spatial_merge_ = static_cast<int32_t>(archive.get_u32("clip.vision.spatial_merge_size", 2u));
    image_size_    = static_cast<int32_t>(archive.get_u32("clip.vision.image_size", 896u));
    eps_           = archive.get_f32("clip.vision.attention.layer_norm_epsilon", 1e-5f);
    rope_base_     = archive.get_f32("clip.vision.rope.freq_base", 10000.0f);
    sparse_factor_ = 4;

    if (layers_ <= 0 || layers_ > 256 || hidden_ <= 0 || heads_ <= 0 || ffn_ <= 0 || out_dim_ <= 0 ||
        patch_size_ <= 0 || spatial_merge_ <= 0 || (hidden_ % heads_) != 0) {
        if (err) *err = "Invalid Muse-Glimmer vision hyperparameters";
        return false;
    }
    head_dim_ = hidden_ / heads_;
    if ((head_dim_ % 4) != 0) {
        if (err) *err = "Muse-Glimmer vision head_dim must be a multiple of 4 for 2D RoPE";
        return false;
    }

    const auto mean_arr = archive.get_f32_arr("clip.vision.image_mean");
    const auto std_arr  = archive.get_f32_arr("clip.vision.image_std");
    for (int i = 0; i < 3; ++i) {
        image_mean_[i] = (i < static_cast<int>(mean_arr.size())) ? mean_arr[static_cast<size_t>(i)] : 0.5f;
        image_std_[i]  = (i < static_cast<int>(std_arr.size()) && std_arr[static_cast<size_t>(i)] > 0.0f)
            ? std_arr[static_cast<size_t>(i)] : 0.5f;
    }

    const uint64_t pe_elems = pe0->ne[0] * pe0->ne[1] * pe0->ne[2] * pe0->ne[3];
    if (pe_elems % static_cast<uint64_t>(hidden_) != 0) {
        if (err) *err = "Muse-Glimmer v.patch_embd.weight shape mismatch";
        return false;
    }
    patch_in_dim_ = static_cast<int32_t>(pe_elems / static_cast<uint64_t>(hidden_));

    {
        std::vector<float> raw0;
        if (!load_mg_tensor_f32(archive, "v.patch_embd.weight", static_cast<size_t>(pe_elems), raw0, err)) {
            destroy();
            return false;
        }
        patch_proj0_.in_dim  = patch_in_dim_;
        patch_proj0_.out_dim = hidden_;
        reorder_conv2d_patch_weight(*pe0, raw0, hidden_, patch_in_dim_, patch_proj0_.weight);
    }

    if (const GgufTensorInfo* pe1 = archive.find_tensor("v.patch_embd.weight.1")) {
        std::vector<float> raw1;
        if (!load_mg_tensor_f32(archive, "v.patch_embd.weight.1", static_cast<size_t>(pe_elems), raw1, err)) {
            destroy();
            return false;
        }
        patch_proj1_.in_dim  = patch_in_dim_;
        patch_proj1_.out_dim = hidden_;
        reorder_conv2d_patch_weight(*pe1, raw1, hidden_, patch_in_dim_, patch_proj1_.weight);
    }

    // Learned 2D position embeddings [hidden_, pgrid * pgrid]
    const uint64_t n_pos = pt->ne[1];
    pos_grid_side_ = static_cast<int32_t>(std::lround(std::sqrt(static_cast<double>(n_pos))));
    if (pos_grid_side_ <= 0 || static_cast<uint64_t>(pos_grid_side_) * static_cast<uint64_t>(pos_grid_side_) != n_pos ||
        static_cast<int32_t>(pt->ne[0]) != hidden_) {
        if (err) *err = "Muse-Glimmer v.position_embd.weight must have shape [hidden, pgrid*pgrid]";
        return false;
    }
    if (!load_mg_tensor_f32(archive, "v.position_embd.weight", static_cast<size_t>(n_pos) * static_cast<size_t>(hidden_), pos_embd_, err)) {
        destroy();
        return false;
    }

    if (!load_mg_tensor_f32(archive, "v.pre_ln.weight", static_cast<size_t>(hidden_), pre_ln_w_, err) ||
        !load_mg_tensor_f32(archive, "v.pre_ln.bias",   static_cast<size_t>(hidden_), pre_ln_b_, err) ||
        !load_mg_tensor_f32(archive, "v.post_ln.weight", static_cast<size_t>(hidden_), post_ln_w_, err) ||
        !load_mg_tensor_f32(archive, "v.post_ln.bias",   static_cast<size_t>(hidden_), post_ln_b_, err)) {
        destroy();
        return false;
    }

    auto load_lin = [&](const std::string& pfx, int32_t in_d, int32_t out_d, bool with_bias, Linear& dst) -> bool {
        dst.in_dim  = in_d;
        dst.out_dim = out_d;
        if (!load_mg_tensor_f32(archive, pfx + ".weight", static_cast<size_t>(in_d) * static_cast<size_t>(out_d), dst.weight, err)) {
            return false;
        }
        if (with_bias) {
            if (!load_mg_tensor_f32(archive, pfx + ".bias", static_cast<size_t>(out_d), dst.bias, err)) {
                return false;
            }
        } else {
            dst.bias.clear();
        }
        return true;
    };

    blocks_.resize(static_cast<size_t>(layers_));
    for (int32_t i = 0; i < layers_; ++i) {
        const std::string p = "v.blk." + std::to_string(i) + ".";
        Block& b = blocks_[static_cast<size_t>(i)];
        if (!load_lin(p + "attn_q",   hidden_, hidden_, true, b.q) ||
            !load_lin(p + "attn_k",   hidden_, hidden_, true, b.k) ||
            !load_lin(p + "attn_v",   hidden_, hidden_, true, b.v) ||
            !load_lin(p + "attn_out", hidden_, hidden_, true, b.o) ||
            !load_lin(p + "ffn_up",   hidden_, ffn_,    true, b.ffn_up) ||
            !load_lin(p + "ffn_down", ffn_,    hidden_, true, b.ffn_down) ||
            !load_mg_tensor_f32(archive, p + "ln1.weight", static_cast<size_t>(hidden_), b.ln1_w, err) ||
            !load_mg_tensor_f32(archive, p + "ln1.bias",   static_cast<size_t>(hidden_), b.ln1_b, err) ||
            !load_mg_tensor_f32(archive, p + "ln2.weight", static_cast<size_t>(hidden_), b.ln2_w, err) ||
            !load_mg_tensor_f32(archive, p + "ln2.bias",   static_cast<size_t>(hidden_), b.ln2_b, err)) {
            destroy();
            return false;
        }
    }

    const int32_t mm_in  = hidden_ * spatial_merge_ * spatial_merge_;
    const int32_t mm0_out = static_cast<int32_t>(m0->ne[1]);
    const int32_t mm1_out = static_cast<int32_t>(m1->ne[1]);
    if (static_cast<int32_t>(m0->ne[0]) != mm_in ||
        static_cast<int32_t>(m1->ne[0]) != mm0_out ||
        static_cast<int32_t>(m2->ne[0]) != mm1_out ||
        static_cast<int32_t>(m2->ne[1]) != out_dim_) {
        if (err) *err = "Muse-Glimmer mm.0/mm.1/mm.2 projector dimensions mismatch";
        return false;
    }
    if (!load_lin("mm.0", mm_in,   mm0_out, false, mm0_) ||
        !load_lin("mm.1", mm0_out, mm1_out, false, mm1_) ||
        !load_lin("mm.2", mm1_out, out_dim_, false, mm2_)) {
        destroy();
        return false;
    }

    initialized_ = true;
    return true;
}

bool MuseGlimmerVisionTower::encode_patches(const float* patches_norm,
                                            int32_t grid_h,
                                            int32_t grid_w,
                                            std::vector<float>& out_soft_tokens,
                                            std::string* err) const {
    if (!initialized_) {
        if (err) *err = "MuseGlimmerVisionTower is not initialized";
        return false;
    }
    if (!patches_norm || grid_h <= 0 || grid_w <= 0 ||
        (grid_h % spatial_merge_) != 0 || (grid_w % spatial_merge_) != 0) {
        if (err) *err = "Muse-Glimmer patch grid must be positive multiples of spatial_merge_size";
        return false;
    }

    const int32_t n_tok = grid_h * grid_w;
    const size_t  h_elems = static_cast<size_t>(n_tok) * static_cast<size_t>(hidden_);
    const size_t  f_elems = static_cast<size_t>(n_tok) * static_cast<size_t>(ffn_);

    // 1. Patch projection (sum of patch_proj0 + patch_proj1 for pt=2 Conv3D static image)
    std::vector<float> x_raster(h_elems, 0.0f);
    matmul_nt_bias_mt(patches_norm, patch_proj0_.weight.data(), nullptr, x_raster.data(), n_tok, patch_in_dim_, hidden_);
    if (!patch_proj1_.weight.empty()) {
        std::vector<float> x1(h_elems, 0.0f);
        matmul_nt_bias_mt(patches_norm, patch_proj1_.weight.data(), nullptr, x1.data(), n_tok, patch_in_dim_, hidden_);
        for (size_t i = 0; i < h_elems; ++i) x_raster[i] += x1[i];
    }

    // 2. Bilinear-resized learned 2D position embeddings
    // Legacy muse-glimmer (1.0) swaps W/H during resize; muse-glimmer-1.5 uses (grid_h, grid_w) directly.
    const int32_t pos_w_out = is_v1_5_ ? grid_w : grid_h;
    const int32_t pos_h_out = is_v1_5_ ? grid_h : grid_w;
    std::vector<float> pos_resized(h_elems, 0.0f);
    bilinear_resize_pos_embd(pos_embd_.data(), pos_grid_side_, pos_grid_side_,
                             pos_resized.data(), pos_h_out, pos_w_out, hidden_);
    for (size_t i = 0; i < h_elems; ++i) x_raster[i] += pos_resized[i];

    // 3. Sparse window grouping permutation (pgrid x pgrid windows) + 1-indexed 2D RoPE coords
    const int32_t win = pos_grid_side_;
    const int32_t nwin_h = (grid_h + win - 1) / win;
    const int32_t nwin_w = (grid_w + win - 1) / win;
    std::vector<int32_t> sp_perm;
    sp_perm.reserve(static_cast<size_t>(n_tok));
    std::vector<int32_t> sp_slens;
    for (int32_t wy = 0; wy < nwin_h; ++wy) {
        for (int32_t wx = 0; wx < nwin_w; ++wx) {
            int32_t cnt = 0;
            for (int32_t hh = 0; hh < win; ++hh) {
                for (int32_t ww = 0; ww < win; ++ww) {
                    const int32_t gy = wy * win + hh;
                    const int32_t gx = wx * win + ww;
                    if (gy < grid_h && gx < grid_w) {
                        sp_perm.push_back(gy * grid_w + gx);
                        ++cnt;
                    }
                }
            }
            if (cnt > 0) sp_slens.push_back(cnt);
        }
    }

    std::vector<int32_t> rpos_w(static_cast<size_t>(n_tok));
    std::vector<int32_t> rpos_h(static_cast<size_t>(n_tok));
    std::vector<int32_t> inv_perm(static_cast<size_t>(n_tok));
    for (int32_t i = 0; i < n_tok; ++i) {
        const int32_t orig = sp_perm[static_cast<size_t>(i)];
        rpos_w[static_cast<size_t>(i)]   = (orig % grid_w) + 1; // 1-indexed
        rpos_h[static_cast<size_t>(i)]   = (orig / grid_w) + 1; // 1-indexed
        inv_perm[static_cast<size_t>(orig)] = i;
    }

    // Permute x into sparse window order
    std::vector<float> h(h_elems);
    for (int32_t i = 0; i < n_tok; ++i) {
        std::memcpy(h.data() + static_cast<size_t>(i) * static_cast<size_t>(hidden_),
                    x_raster.data() + static_cast<size_t>(sp_perm[static_cast<size_t>(i)]) * static_cast<size_t>(hidden_),
                    static_cast<size_t>(hidden_) * sizeof(float));
    }

    // Pre-LN
    layer_norm_rows(h.data(), pre_ln_w_.data(), pre_ln_b_.data(), h.data(), n_tok, hidden_, eps_);

    // Precompute 2D RoPE inverse frequencies (NORM consecutive pairs: first half W, second half H)
    const int32_t half_hd = head_dim_ / 2;
    const int32_t qtr_hd  = head_dim_ / 4;
    std::vector<float> inv_freq(static_cast<size_t>(qtr_hd));
    for (int32_t j = 0; j < qtr_hd; ++j) {
        inv_freq[static_cast<size_t>(j)] = static_cast<float>(
            std::pow(static_cast<double>(rope_base_), -2.0 * static_cast<double>(j) / static_cast<double>(half_hd)));
    }
    auto apply_2d_rope = [&](float* vec, int32_t pw, int32_t ph) {
        for (int32_t j = 0; j < qtr_hd; ++j) {
            const float aw = static_cast<float>(pw) * inv_freq[static_cast<size_t>(j)];
            const float cw = std::cos(aw), sw = std::sin(aw);
            const float x0 = vec[2 * j], x1 = vec[2 * j + 1];
            vec[2 * j]     = x0 * cw - x1 * sw;
            vec[2 * j + 1] = x0 * sw + x1 * cw;

            const float ah = static_cast<float>(ph) * inv_freq[static_cast<size_t>(j)];
            const float ch = std::cos(ah), sh = std::sin(ah);
            const float y0 = vec[half_hd + 2 * j], y1 = vec[half_hd + 2 * j + 1];
            vec[half_hd + 2 * j]     = y0 * ch - y1 * sh;
            vec[half_hd + 2 * j + 1] = y0 * sh + y1 * ch;
        }
    };

    const float attn_scale = 1.0f / std::sqrt(static_cast<float>(head_dim_));
    std::vector<float> normed(h_elems), q(h_elems), k(h_elems), v(h_elems), att(h_elems), tmp(h_elems);
    std::vector<float> ffn_buf(f_elems);

    // 4. ViT Transformer Blocks (every sparse_factor-th and last layer is global; others window-local)
    for (int32_t il = 0; il < layers_; ++il) {
        const Block& blk = blocks_[static_cast<size_t>(il)];
        const bool is_global = (il == layers_ - 1) || (((il + 1) % sparse_factor_) == 0);

        layer_norm_rows(h.data(), blk.ln1_w.data(), blk.ln1_b.data(), normed.data(), n_tok, hidden_, eps_);
        matmul_nt_bias_mt(normed.data(), blk.q.weight.data(), blk.q.bias.data(), q.data(), n_tok, hidden_, hidden_);
        matmul_nt_bias_mt(normed.data(), blk.k.weight.data(), blk.k.bias.data(), k.data(), n_tok, hidden_, hidden_);
        matmul_nt_bias_mt(normed.data(), blk.v.weight.data(), blk.v.bias.data(), v.data(), n_tok, hidden_, hidden_);

        for (int32_t t = 0; t < n_tok; ++t) {
            const int32_t pw = rpos_w[static_cast<size_t>(t)];
            const int32_t ph = rpos_h[static_cast<size_t>(t)];
            for (int32_t hd = 0; hd < heads_; ++hd) {
                apply_2d_rope(q.data() + static_cast<size_t>(t) * static_cast<size_t>(hidden_) + hd * head_dim_, pw, ph);
                apply_2d_rope(k.data() + static_cast<size_t>(t) * static_cast<size_t>(hidden_) + hd * head_dim_, pw, ph);
            }
        }

        // Bidirectional MHSA (either full [0..n_tok) or per-window contiguous slices [off..off+s))
        auto run_attn_span = [&](int32_t t0, int32_t span_len) {
            std::vector<float> scores(static_cast<size_t>(span_len));
            for (int32_t hd = 0; hd < heads_; ++hd) {
                const int32_t hoff = hd * head_dim_;
                for (int32_t qi = 0; qi < span_len; ++qi) {
                    const float* qh = q.data() + static_cast<size_t>(t0 + qi) * static_cast<size_t>(hidden_) + hoff;
                    float mx = -std::numeric_limits<float>::infinity();
                    for (int32_t ki = 0; ki < span_len; ++ki) {
                        const float* kh = k.data() + static_cast<size_t>(t0 + ki) * static_cast<size_t>(hidden_) + hoff;
                        float dot = 0.0f;
                        for (int32_t d = 0; d < head_dim_; ++d) dot += qh[d] * kh[d];
                        const float sc = dot * attn_scale;
                        scores[static_cast<size_t>(ki)] = sc;
                        if (sc > mx) mx = sc;
                    }
                    double sum = 0.0;
                    for (int32_t ki = 0; ki < span_len; ++ki) {
                        const float e = std::exp(scores[static_cast<size_t>(ki)] - mx);
                        scores[static_cast<size_t>(ki)] = e;
                        sum += static_cast<double>(e);
                    }
                    const float inv_sum = (sum > 0.0) ? static_cast<float>(1.0 / sum) : 0.0f;
                    float* oh = att.data() + static_cast<size_t>(t0 + qi) * static_cast<size_t>(hidden_) + hoff;
                    std::memset(oh, 0, static_cast<size_t>(head_dim_) * sizeof(float));
                    for (int32_t ki = 0; ki < span_len; ++ki) {
                        const float wt = scores[static_cast<size_t>(ki)] * inv_sum;
                        const float* vh = v.data() + static_cast<size_t>(t0 + ki) * static_cast<size_t>(hidden_) + hoff;
                        for (int32_t d = 0; d < head_dim_; ++d) oh[d] += wt * vh[d];
                    }
                }
            }
        };

        if (is_global || sp_slens.size() <= 1u) {
            run_attn_span(0, n_tok);
        } else {
            int32_t off = 0;
            for (int32_t s : sp_slens) {
                run_attn_span(off, s);
                off += s;
            }
        }

        matmul_nt_bias_mt(att.data(), blk.o.weight.data(), blk.o.bias.data(), tmp.data(), n_tok, hidden_, hidden_);
        for (size_t i = 0; i < h_elems; ++i) h[i] += tmp[i];

        layer_norm_rows(h.data(), blk.ln2_w.data(), blk.ln2_b.data(), normed.data(), n_tok, hidden_, eps_);
        matmul_nt_bias_mt(normed.data(), blk.ffn_up.weight.data(), blk.ffn_up.bias.data(), ffn_buf.data(), n_tok, hidden_, ffn_);
        for (size_t i = 0; i < f_elems; ++i) ffn_buf[i] = gelu_erf_mg(ffn_buf[i]);
        matmul_nt_bias_mt(ffn_buf.data(), blk.ffn_down.weight.data(), blk.ffn_down.bias.data(), tmp.data(), n_tok, ffn_, hidden_);
        for (size_t i = 0; i < h_elems; ++i) h[i] += tmp[i];
    }

    // 5. Post-LN + inverse permutation back to raster order
    layer_norm_rows(h.data(), post_ln_w_.data(), post_ln_b_.data(), h.data(), n_tok, hidden_, eps_);
    for (int32_t orig = 0; orig < n_tok; ++orig) {
        std::memcpy(x_raster.data() + static_cast<size_t>(orig) * static_cast<size_t>(hidden_),
                    h.data() + static_cast<size_t>(inv_perm[static_cast<size_t>(orig)]) * static_cast<size_t>(hidden_),
                    static_cast<size_t>(hidden_) * sizeof(float));
    }

    // 6. Pixel-shuffle downsample (channel-outer concat: out[o, c*(ds*ds) + s] = x[ds_perm[o*(ds*ds)+s], c])
    const int32_t ds   = spatial_merge_;
    const int32_t ds2  = ds * ds;
    const int32_t out_h = grid_h / ds;
    const int32_t out_w = grid_w / ds;
    const int32_t n_out = out_h * out_w;
    const int32_t mm_in = hidden_ * ds2;

    std::vector<float> merged(static_cast<size_t>(n_out) * static_cast<size_t>(mm_in), 0.0f);
    for (int32_t oy = 0; oy < out_h; ++oy) {
        for (int32_t ox = 0; ox < out_w; ++ox) {
            const int32_t o = oy * out_w + ox;
            float* dst_row = merged.data() + static_cast<size_t>(o) * static_cast<size_t>(mm_in);
            int32_t s = 0;
            for (int32_t ry = 0; ry < ds; ++ry) {
                for (int32_t rx = 0; rx < ds; ++rx, ++s) {
                    const int32_t src_idx = (oy * ds + ry) * grid_w + (ox * ds + rx);
                    const float* src_row = x_raster.data() + static_cast<size_t>(src_idx) * static_cast<size_t>(hidden_);
                    for (int32_t c = 0; c < hidden_; ++c) {
                        dst_row[c * ds2 + s] = src_row[c];
                    }
                }
            }
        }
    }

    // 7. 3-layer MLP Projector: mm.0 -> gelu_erf -> mm.1 -> gelu_erf -> mm.2
    std::vector<float> p0(static_cast<size_t>(n_out) * static_cast<size_t>(mm0_.out_dim));
    matmul_nt_bias_mt(merged.data(), mm0_.weight.data(), nullptr, p0.data(), n_out, mm0_.in_dim, mm0_.out_dim);
    for (float& v0 : p0) v0 = gelu_erf_mg(v0);

    std::vector<float> p1(static_cast<size_t>(n_out) * static_cast<size_t>(mm1_.out_dim));
    matmul_nt_bias_mt(p0.data(), mm1_.weight.data(), nullptr, p1.data(), n_out, mm1_.in_dim, mm1_.out_dim);
    for (float& v1 : p1) v1 = gelu_erf_mg(v1);

    out_soft_tokens.resize(static_cast<size_t>(n_out) * static_cast<size_t>(mm2_.out_dim));
    matmul_nt_bias_mt(p1.data(), mm2_.weight.data(), nullptr, out_soft_tokens.data(), n_out, mm2_.in_dim, mm2_.out_dim);
    return true;
}

bool MuseGlimmerVisionTower::encode_rgb(const float* rgb_hwc_01,
                                        int32_t img_w,
                                        int32_t img_h,
                                        std::vector<float>& out_soft_tokens,
                                        int32_t* out_grid_h,
                                        int32_t* out_grid_w,
                                        int32_t max_side_patches,
                                        std::string* err) const {
    if (!initialized_) {
        if (err) *err = "MuseGlimmerVisionTower is not initialized";
        return false;
    }
    if (!rgb_hwc_01 || img_w <= 0 || img_h <= 0) {
        if (err) *err = "Invalid RGB image input";
        return false;
    }

    const int32_t ds = spatial_merge_;
    const int32_t ps = patch_size_;
    const int32_t max_p = (max_side_patches > 0)
        ? std::max<int32_t>(ds, (max_side_patches / ds) * ds)
        : std::max<int32_t>(ds, (image_size_ / (ps * ds)) * ds);

    int32_t gh = std::max<int32_t>(ds, ((img_h + ps - 1) / ps + ds - 1) / ds * ds);
    int32_t gw = std::max<int32_t>(ds, ((img_w + ps - 1) / ps + ds - 1) / ds * ds);
    if (gh > max_p || gw > max_p) {
        const double sc = static_cast<double>(max_p) / static_cast<double>(std::max(gh, gw));
        gh = std::max<int32_t>(ds, static_cast<int32_t>(std::floor(gh * sc / ds)) * ds);
        gw = std::max<int32_t>(ds, static_cast<int32_t>(std::floor(gw * sc / ds)) * ds);
    }

    const int32_t rw = gw * ps;
    const int32_t rh = gh * ps;
    std::vector<float> patches(static_cast<size_t>(gh * gw) * static_cast<size_t>(patch_in_dim_), 0.0f);
    for (int32_t y = 0; y < rh; ++y) {
        const float sy = (rh > 1 && img_h > 1) ? (static_cast<float>(y) * (img_h - 1) / static_cast<float>(rh - 1)) : 0.0f;
        const int32_t y0 = static_cast<int32_t>(sy);
        const int32_t y1 = std::min<int32_t>(y0 + 1, img_h - 1);
        const float fy = sy - static_cast<float>(y0);
        for (int32_t x = 0; x < rw; ++x) {
            const float sx = (rw > 1 && img_w > 1) ? (static_cast<float>(x) * (img_w - 1) / static_cast<float>(rw - 1)) : 0.0f;
            const int32_t x0 = static_cast<int32_t>(sx);
            const int32_t x1 = std::min<int32_t>(x0 + 1, img_w - 1);
            const float fx = sx - static_cast<float>(x0);
            const int32_t py = y / ps, px = x / ps;
            const int32_t iy = y % ps, ix = x % ps;
            const size_t p_idx = static_cast<size_t>(py * gw + px) * static_cast<size_t>(patch_in_dim_)
                               + static_cast<size_t>(iy * ps + ix) * 3u;
            for (int32_t c = 0; c < 3; ++c) {
                const float v00 = rgb_hwc_01[static_cast<size_t>(y0 * img_w + x0) * 3u + static_cast<size_t>(c)];
                const float v01 = rgb_hwc_01[static_cast<size_t>(y0 * img_w + x1) * 3u + static_cast<size_t>(c)];
                const float v10 = rgb_hwc_01[static_cast<size_t>(y1 * img_w + x0) * 3u + static_cast<size_t>(c)];
                const float v11 = rgb_hwc_01[static_cast<size_t>(y1 * img_w + x1) * 3u + static_cast<size_t>(c)];
                const float top = v00 + (v01 - v00) * fx;
                const float bot = v10 + (v11 - v10) * fx;
                const float val = top + (bot - top) * fy;
                patches[p_idx + static_cast<size_t>(c)] = (val - image_mean_[c]) / image_std_[c];
            }
        }
    }

    if (out_grid_h) *out_grid_h = gh;
    if (out_grid_w) *out_grid_w = gw;
    return encode_patches(patches.data(), gh, gw, out_soft_tokens, err);
}

} // namespace strix
