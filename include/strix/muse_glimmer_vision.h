#pragma once

#include "strix/gguf.h"

#include <cstdint>
#include <string>
#include <vector>

namespace strix {

// ============================================================================
// Muse Glimmer 1.5 / 1.0 Vision Projector (mmproj)
// Supports `clip.vision.projector_type = "muse-glimmer-1.5"` and `"muse-glimmer"`:
//   - Patch Conv2D (v.patch_embd.weight) + optional pt=2 temporal Conv3D
//     (v.patch_embd.weight.1, summed for static images)
//   - Bilinear-resized learned 2D position embeddings (v.position_embd.weight)
//   - Sparse pgrid x pgrid block-diagonal window attention + global attention
//     every sparse_factor (4th) layer and final layer
//   - 1-indexed 2D RoPE (NORM pairs, width on [0..hd/2), height on [hd/2..hd))
//   - pre_ln -> N ViT blocks (LayerNorm + GELU_ERF MLP) -> post_ln
//   - Spatial pixel-shuffle downsample (ds = spatial_merge_size = 2, channel-outer)
//   - 3-layer BF16/F32 projector MLP (mm.0 -> gelu_erf -> mm.1 -> gelu_erf -> mm.2)
//   - Supports F32/F16/BF16/Q4_0/Q4_1/Q8_0/Q4_K/Q5_K/Q6_K GGUF mmproj weights
// ============================================================================
class MuseGlimmerVisionTower {
public:
    MuseGlimmerVisionTower() = default;

    // Detects `muse-glimmer-1.5` and `muse-glimmer` vision mmproj GGUF archives.
    static bool is_muse_glimmer_mmproj(const GgufArchive& archive);

    bool init(const std::string& mmproj_path, std::string* err = nullptr);
    bool init_from_buffer(const uint8_t* data, size_t size, std::string* err = nullptr);
    bool init_from_archive(const GgufArchive& archive, std::string* err = nullptr);
    void destroy();

    bool is_initialized() const noexcept { return initialized_; }
    const std::string& projector_type() const noexcept { return projector_type_; }
    bool is_v1_5() const noexcept { return is_v1_5_; }
    bool has_temporal_patch1() const noexcept { return !patch_proj1_.weight.empty(); }

    int32_t num_layers() const noexcept { return layers_; }
    int32_t hidden_dim() const noexcept { return hidden_; }
    int32_t num_heads() const noexcept { return heads_; }
    int32_t head_dim() const noexcept { return head_dim_; }
    int32_t ffn_dim() const noexcept { return ffn_; }
    int32_t out_dim() const noexcept { return out_dim_; }
    int32_t patch_size() const noexcept { return patch_size_; }
    int32_t patch_in_dim() const noexcept { return patch_in_dim_; }
    int32_t spatial_merge_size() const noexcept { return spatial_merge_; }
    int32_t image_size() const noexcept { return image_size_; }
    int32_t pos_grid_side() const noexcept { return pos_grid_side_; }
    int32_t sparse_factor() const noexcept { return sparse_factor_; }

    // Encodes normalized patches [grid_h * grid_w, patch_in_dim] (row-major (py, px, c),
    // already normalized via (x - mean) / std) into projected soft tokens
    // [(grid_h / spatial_merge) * (grid_w / spatial_merge), out_dim].
    bool encode_patches(const float* patches_norm,
                        int32_t grid_h,
                        int32_t grid_w,
                        std::vector<float>& out_soft_tokens,
                        std::string* err = nullptr) const;

    // Resizes RGB [img_h, img_w, 3] in [0, 1] to aspect-preserving multiples of
    // (patch_size * spatial_merge), normalizes with clip.vision.image_mean/std,
    // and encodes into soft tokens [n_out, out_dim].
    bool encode_rgb(const float* rgb_hwc_01,
                    int32_t img_w,
                    int32_t img_h,
                    std::vector<float>& out_soft_tokens,
                    int32_t* out_grid_h = nullptr,
                    int32_t* out_grid_w = nullptr,
                    int32_t max_side_patches = 0,
                    std::string* err = nullptr) const;

private:
    struct Linear {
        std::vector<float> weight; // [out_dim, in_dim] row-major
        std::vector<float> bias;   // [out_dim] (empty if unbiased)
        int32_t in_dim  = 0;
        int32_t out_dim = 0;
    };

    struct Block {
        Linear q, k, v, o;
        Linear ffn_up, ffn_down;
        std::vector<float> ln1_w, ln1_b;
        std::vector<float> ln2_w, ln2_b;
    };

    std::string projector_type_;
    bool        is_v1_5_       = true;
    int32_t     layers_        = 0;
    int32_t     hidden_        = 0;
    int32_t     heads_         = 0;
    int32_t     head_dim_      = 0;
    int32_t     ffn_           = 0;
    int32_t     out_dim_       = 0;
    int32_t     patch_size_    = 14;
    int32_t     patch_in_dim_  = 0;
    int32_t     spatial_merge_ = 2;
    int32_t     image_size_    = 896;
    int32_t     pos_grid_side_ = 32;
    int32_t     sparse_factor_ = 4;
    float       eps_           = 1e-5f;
    float       rope_base_     = 10000.0f;
    float       image_mean_[3] = {0.5f, 0.5f, 0.5f};
    float       image_std_[3]  = {0.5f, 0.5f, 0.5f};

    Linear             patch_proj0_;
    Linear             patch_proj1_; // optional v.patch_embd.weight.1 (pt=2 Conv3D)
    std::vector<float> pos_embd_;    // [pos_grid_side_ * pos_grid_side_, hidden_]
    std::vector<float> pre_ln_w_, pre_ln_b_;
    std::vector<float> post_ln_w_, post_ln_b_;
    std::vector<Block> blocks_;
    Linear             mm0_, mm1_, mm2_;
    bool               initialized_ = false;
};

} // namespace strix
