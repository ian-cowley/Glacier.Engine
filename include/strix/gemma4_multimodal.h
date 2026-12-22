#pragma once

#include "strix/gguf.h"

#include <cstdint>
#include <string>
#include <vector>

namespace strix {

// ============================================================================
// Gemma 4 Vision Tower (SigLIP-style patch encoder + 2D axial RoPE + 3x3 pool)
// Port of Glacier.Inference/src/Glacier.Inference/Embedding/Gemma4VisionTower.cs
// Tensor dimensions are inferred from GGUF metadata/shapes so both synthetic
// unit tests and full E2B/E4B mmproj GGUFs load cleanly.
// ============================================================================
class Gemma4VisionTower {
public:
    Gemma4VisionTower() = default;

    static bool is_vision_mmproj(const GgufArchive& archive);

    bool init(const std::string& mmproj_path, std::string* err = nullptr);
    bool init_from_buffer(const uint8_t* data, size_t size, std::string* err = nullptr);
    bool init_from_archive(const GgufArchive& archive, std::string* err = nullptr);
    void destroy();

    bool is_initialized() const noexcept { return initialized_; }
    int32_t hidden_dim() const noexcept { return hidden_; }
    int32_t num_heads() const noexcept { return heads_; }
    int32_t head_dim() const noexcept { return head_dim_; }
    int32_t ffn_dim() const noexcept { return ffn_; }
    int32_t out_dim() const noexcept { return out_dim_; }
    int32_t num_layers() const noexcept { return layers_; }
    int32_t patch_in_dim() const noexcept { return patch_in_dim_; }

    // Encodes patches [grid_h * grid_w, patch_in_dim] in [0, 1] (grid_h, grid_w multiples of 3)
    // into soft tokens [(grid_h / 3) * (grid_w / 3), out_dim].
    bool encode(const float* patches,
                int32_t grid_h,
                int32_t grid_w,
                std::vector<float>& out_soft_tokens,
                std::string* err = nullptr) const;

private:
    struct Linear {
        std::vector<float> weight; // [out_dim, in_dim] row-major
        int32_t in_dim  = 0;
        int32_t out_dim = 0;
    };

    struct Block {
        Linear q, k, v, o;
        Linear gate, up, down;
        std::vector<float> ln1, q_norm, k_norm, post_attn, ln2, post_ffn;
    };

    int32_t layers_       = 0;
    int32_t hidden_       = 0;
    int32_t heads_        = 0;
    int32_t head_dim_     = 0;
    int32_t ffn_          = 0;
    int32_t out_dim_      = 0;
    int32_t patch_in_dim_ = 0;
    int32_t pos_table_    = 0;
    float   eps_          = 1e-6f;

    Linear patch_proj_;
    std::vector<float> pos_x_; // [pos_table_, hidden_]
    std::vector<float> pos_y_; // [pos_table_, hidden_]
    std::vector<Block> blocks_;
    Linear out_proj_;
    bool initialized_ = false;
};

// ============================================================================
// Gemma 4 Audio Tower (2-stage Conv subsample + Conformer + relative MHSA)
// Port of Glacier.Inference/src/Glacier.Inference/Embedding/Gemma4AudioTower.cs
// ============================================================================
class Gemma4AudioTower {
public:
    Gemma4AudioTower() = default;

    static bool is_audio_mmproj(const GgufArchive& archive);

    bool init(const std::string& mmproj_path, std::string* err = nullptr);
    bool init_from_buffer(const uint8_t* data, size_t size, std::string* err = nullptr);
    bool init_from_archive(const GgufArchive& archive, std::string* err = nullptr);
    void destroy();

    bool is_initialized() const noexcept { return initialized_; }
    int32_t hidden_dim() const noexcept { return hidden_; }
    int32_t num_heads() const noexcept { return heads_; }
    int32_t head_dim() const noexcept { return head_dim_; }
    int32_t out_dim() const noexcept { return soft_dim_; }
    int32_t mel_bins() const noexcept { return mel_bins_; }
    int32_t num_layers() const noexcept { return layers_; }

    // Encodes log-mel frames [num_frames, mel_bins] into soft tokens [t_sub, soft_dim].
    bool encode(const float* log_mel,
                int32_t num_frames,
                std::vector<float>& out_soft_tokens,
                std::string* err = nullptr) const;

private:
    struct Linear {
        std::vector<float> weight; // [out_dim, in_dim]
        int32_t in_dim  = 0;
        int32_t out_dim = 0;
    };

    struct ClippedLinear {
        Linear lin;
        bool   has_clip = false;
        float  in_min   = 0.0f;
        float  in_max   = 0.0f;
        float  out_min  = 0.0f;
        float  out_max  = 0.0f;
    };

    struct ConformerBlock {
        ClippedLinear ff1_up, ff1_down, ff2_up, ff2_down;
        ClippedLinear q, k, v, post, conv_pw1, conv_pw2;
        Linear k_rel;
        std::vector<float> ff1_pre_norm, ff1_post_norm;
        std::vector<float> ff2_pre_norm, ff2_post_norm;
        std::vector<float> attn_pre_norm, attn_post_norm;
        std::vector<float> conv_pre_norm, conv_norm;
        std::vector<float> conv_dw_tap_major; // [5, hidden_]
        std::vector<float> per_dim_scale;     // [head_dim_]
        std::vector<float> norm_out;
    };

    static constexpr int32_t kConvKernel   = 5;
    static constexpr int32_t kChunkSize    = 12;
    static constexpr int32_t kContextSize  = 24;
    static constexpr int32_t kRelPositions = 13;

    int32_t layers_       = 0;
    int32_t hidden_       = 0;
    int32_t heads_        = 0;
    int32_t head_dim_     = 0;
    int32_t ffn_          = 0;
    int32_t mel_bins_     = 128;
    int32_t c0_ch_        = 0;
    int32_t c1_ch_        = 0;
    int32_t out_proj_dim_ = 0;
    int32_t soft_dim_     = 0;
    float   eps_          = 1e-6f;

    std::vector<float> w0_;   // [c0_ch_, 9]
    std::vector<float> ln0_;  // [c0_ch_]
    std::vector<float> w1_t_; // [c1_ch_, 9 * c0_ch_]
    std::vector<float> ln1_;  // [c1_ch_]
    Linear sub_proj_;
    std::vector<float> rel_pos_table_; // [13, hidden_]

    std::vector<ConformerBlock> blocks_;
    Linear out_proj_;
    std::vector<float> out_proj_bias_;
    Linear soft_proj_;
    bool initialized_ = false;
};

} // namespace strix
