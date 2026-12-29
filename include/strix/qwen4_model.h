#pragma once

#include "strix/gguf.h"
#include "strix/ple_engram.h"
#include "strix/vk_runtime.h"

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace strix {

// GPU-resident tensor descriptor addressed via 64-bit BDA (zero descriptor sets).
struct TensorRef {
    uint64_t bda      = 0;
    void*    host_ptr = nullptr;
    GgmlType type     = GgmlType::F32;
    uint32_t ne[4]    = {1, 1, 1, 1};
    size_t   bytes    = 0;

    bool valid() const { return bda != 0; }
    uint32_t in_dim() const { return ne[0]; }
    uint32_t out_dim() const { return ne[1]; }
    uint32_t count() const { return ne[2]; }
};

struct Qwen4Config {
    int32_t n_layers        = 40;
    int32_t n_layer_all     = 41; // 40 trunk + 1 embedded MTP blk.40
    int32_t d_model         = 2048;
    int32_t vocab_size      = 248320;
    int32_t context_length  = 1048576;
    float   rms_eps         = 1e-6f;

    // Full / QSA Attention (every 4th layer: 3,7,11,...,39 + MTP blk.40)
    int32_t n_heads         = 16;
    int32_t n_kv_heads      = 2;
    int32_t head_dim        = 256;
    int32_t rope_dim        = 64;
    float   rope_freq_base  = 10000000.0f;
    int32_t rope_sections[4] = {11, 11, 10, 0};

    // Lightning Indexer (QSA)
    int32_t idx_n_heads     = 4;
    int32_t idx_head_dim    = 128;
    int32_t idx_kpool       = 4;
    int32_t idx_top_k       = 2048; // 512 blocks of 4 + up to 3 tail cells = max 2051

    // Gated DeltaNet SSM (30 layers: il % 4 != 3)
    int32_t ssm_conv_kernel = 4;
    int32_t ssm_state_size  = 128;
    int32_t ssm_n_group     = 16;   // nK
    int32_t ssm_dt_rank     = 32;   // nV
    int32_t ssm_inner_size  = 4096; // nV * state_size

    // Hyper-Connections
    int32_t hc_count        = 4;
    int32_t hc_low_rank     = 256;

    // MoE FFN (all 40 trunk + blk.40)
    int32_t n_experts       = 256;
    int32_t top_k           = 8;
    int32_t moe_ffn         = 512;
    int32_t shared_ffn      = 512;

    // Tokenizer / Special IDs
    int32_t eos_token_id    = 248046;
    int32_t pad_token_id    = 248044;

    // PLE 3-gram Engram config
    PleConfig ple{};

    // Layer schedule flags (size n_layer_all)
    std::vector<bool>     is_recurrent;    // true = Gated DeltaNet, false = QSA
    std::vector<uint32_t> compress_ratios; // 0 for GDN, 4 for QSA
    bool                  has_mtp = true;

    // Tier 2 GGUF metadata auto-detection (from strix.* GGUF KV entries)
    bool                  strix_hadamard          = false; // true if online FWHT is required
    bool                  strix_hadamard_attn     = false; // H_2048 on sc.mixed before Attn/GDN (blk.0..39)
    bool                  strix_hadamard_moe_in   = false; // H_2048 on sc.mixed before MoE router/gate/up (blk.0..39)
    bool                  strix_hadamard_moe_down = false; // H_512 on moe_act/sh_act before ffn_down (blk.0..39)
    std::string           strix_tier2_mode;                // e.g. "t2safe-local", "t2a-local", ""

    // Runtime allocation sizing
    int32_t max_seq_len     = 8192;
    int32_t max_batch       = 512; // max prefill chunk size (MoE compute-bound & multi-CB TDR-safe)
    int32_t max_verify_k    = 16;  // max speculative chain/tree verify nodes
    bool    kv_int8         = false; // per-64 symmetric INT8 QSA+MTP K/V cache (528 B/tok vs 1024 B/tok FP16)
    int32_t moe_cpu_layers  = 0;   // tail trunk layers keeping routed ffn_*_exps on host CPU

    int32_t hc_dim() const { return hc_count * d_model; } // 8192
    int32_t gdn_conv_channels() const { return (2 * ssm_n_group + ssm_dt_rank) * ssm_state_size; } // 8192
    int32_t qsa_max_sel() const { return idx_top_k + idx_kpool - 1; } // 2051
    int32_t qsa_max_blocks() const { return (max_seq_len + idx_kpool - 1) / idx_kpool + 2; }
    size_t  qsa_kv_stride_bytes() const {
        return kv_int8 ? 528ULL : static_cast<size_t>(n_kv_heads) * static_cast<size_t>(head_dim) * sizeof(uint16_t);
    }
};

// Pure helper for TidalDecode QSA indexer skipping:
// Keeps slot 0 and every `stride`-th trunk QSA slot exact; never skips MTP (blk.40) or invalid slots.
inline bool should_skip_qsa_indexer_tidal(int32_t stride, bool is_mtp, int32_t qsa_slot) noexcept {
    return (!is_mtp && stride >= 2 && qsa_slot >= 0 && (qsa_slot % stride) != 0);
}

struct RuntimeOptions {
    int32_t     device_ordinal       = 0;
    int32_t     max_seq_len          = 8192;
    int32_t     max_batch            = 512;
    bool        max_batch_explicit   = false; // true when --batch / -b explicitly passed
    std::string shader_dir;          // defaults to STRIX_DEFAULT_SHADER_DIR
    bool        use_int8_kv          = false; // --kv int8: per-64 INT8 QSA+MTP KV cache (-48.4% KV RAM/BW)

    // Tier 1 Strictly-Lossless Controls
    bool        use_mtp              = true;
    bool        mtp_explicit         = false; // true when --mtp explicitly passed
    int32_t     mtp_depth            = 2;     // 2..4 for chain; 3 for 5-node tree (1->2->2)
    bool        use_tree_mtp         = false; // Width-2 Depth-3 branching tree + TreeWY
    bool        use_shortlist_lmhead = true;  // 16K Q4_K shadow lm_head for MTP draft steps
    bool        use_cpu_shortlist    = false; // A/B toggle: Zen 5 L3 140us vs 890M Vulkan 197us
    bool        use_csv_svd          = false; // Exact CSV-SVD branch-and-bound verify lm_head
    bool        use_exact_bithead    = false; // ExactBitHead v2 (M=32 outlier-split + b_hi=4 + FP16-ceil CS_1)
    int32_t     tidal_qsa_stride     = 0;     // --tidal-qsa: 0/1=off (exact), 2=Skip1 reuse prior QSA sel_cells on odd trunk QSA slots
    bool        use_prerecorded_cb   = true;  // Pre-recorded single-token BDA command buffer
    std::string shortlist_path;               // strix_shortlist_16k.bin
    std::string csv_svd_path;                 // strix_csv_svd.bin
    std::string mtp_gguf_path;                // optional override standalone MTP GGUF (empty = use embedded blk.40!)
    std::string engram_gguf_path;             // engram/Qwen4-35B-A3B-engram-Q8_0.gguf_file
    int32_t     engram_direct        = -1;    // -1 = env STRIX_ENGRAM_DIRECT (default off), 0 = mmap, 1 = direct SSD streaming
    std::string dflash2_gguf_path;            // optional DFlash2 block-diffusion drafter GGUF (B=8 parallel draft)
    int32_t     dflash2_quant_mode   = 2;     // 0=BF16, 1=Q8_0, 2=Q4_K(big)+Q8_0(small) (fastest!)
    bool        dflash2_full_lmhead  = false; // A/B toggle: full 248K Q6_K lm_head vs 16K Q4_K shortlist for DFlash2
    int32_t     dflash2_depth        = 5;     // Max DFlash2 linear draft tokens verified per round (1..7, K = depth+1)
    bool        dflash2_caddtree     = true;  // Cost-Aware Diffusion Draft Tree (arXiv:2606.01813) dynamic N* in {1..max_nodes}
    int32_t     dflash2_caddtree_max_nodes = 8; // Max CaDDTree verify budget (2..16; 8 optimal for 256E MoE)
    float       dflash2_caddtree_alpha     = 1.40f; // Probability calibration exponent P(v)^alpha (empirical ~1.03x pred/real)
    bool        hybrid_router        = false; // Safe-Fallback Hybrid Drafter Router (DFlash2 <-> blk.40 MTP)
    int32_t     drafter_long_ctx     = 8192;  // pos >= drafter_long_ctx routes directly to blk.40 MTP
    int32_t     prefix_cache_ram_mb  = -1;    // -1 = auto generous host-RAM spillover budget; 0 = VRAM only
    std::string cache_disk_dir;               // --cache-disk <dir>: NVMe prefix cache dir (empty = disabled)
    int32_t     cache_disk_max_gb    = 64;    // --cache-disk-gb <N>: disk budget in GiB (0 = auto min(free/2, 64 GiB))

    // Tier 2 Optional Controls (disabled by default for strictly lossless Tier 1!)
    bool        use_bf16_deltanet_state = false;
    bool        use_hadamard_tier2      = false;
    float       adaptive_k_threshold    = 1.0f; // 1.0 = off; e.g. 0.88 enables Adaptive-k
    int32_t     adaptive_k_min          = 8;    // 8 = off; e.g. 5 enables dynamic Top-5..8
    int32_t     moe_spec_budget         = 0;    // 0 = off; e.g. 16 or 20 caps unique experts during verify

    // Tiered CPU-MoE Controls (default 0 = 100% GPU MoE, zero overhead)
    int32_t     moe_cpu_layers          = 0;    // --moe-cpu-layers <N>: tail trunk layers with routed MoE on CPU
    float       vram_budget_gb          = 0.0f; // --vram-budget-gb <GB>: auto-compute moe_cpu_layers when moe_cpu_layers == 0

    // Workstream A: Dynamic Tiered Expert Memory & Async Prefetch (default 0 = auto-size when model exceeds VRAM)
    uint32_t    arena_budget_mb         = 0;    // host pinned/mapped expert arena budget (MB; 0 = auto/unlimited)
    uint32_t    vram_expert_budget_mb   = 0;    // device VRAM expert cache budget (MB; 0 = auto-size on discrete GPU)
    bool        enable_async_prefetch   = true; // overlap async H2D/storage expert prefetch
    int32_t     async_prefetch_override = -1;   // -1 = auto (ON on large-ReBAR UMA, OFF on discrete non-UMA); 0=off, 1=on
    std::string gmoe_profile_path;              // optional .gmoe.profile / Q4US hot-expert warmup profile path
    // Phase B: Mixed-Bit STRIXE2 (2.25 bpw HTQ2) Cold-Expert Sidecars + FlatQuant Kronecker Online Rotation
    std::string strixe2_cold_dir;               // --strixe2-dir <dir>: directory containing layer_XX_cold.strixe (+ optional flatquant_factors.safetensors)
    std::string flatquant_factors_path;         // --flatquant-factors <path>: optional explicit flatquant_factors.safetensors override
    // Opt-in EoRA-Eig (arXiv:2410.21271) STRXEORA low-rank MoE residual sidecar (empty = zero-overhead disabled)
    std::string eora_path;                      // --eora <path>: binary STRXEORA sidecar file
};

struct Qwen4LayerWeights {
    int32_t layer_idx    = 0;
    bool    is_recurrent = true;
    bool    has_ple      = false;
    bool    routed_moe_on_cpu       = false; // true for tail moe_cpu_layers (ffn_*_exps host-only, bda == 0)
    bool    routed_moe_dynamic_slab = false; // true for Strata per-expert dynamic VRAM slab cache (ffn_*_exps host-mmap, GPU-hits in Tier 0 slabs)
    bool     strixe2_flatquant_absorbed = false; // true iff this layer's STRIXE2 cold experts were encoded with kStrixeFlagFlatQuantAbsorbed
    bool     strixe2_inline_eora16      = false; // true iff this layer's STRIXE2 cold experts carry inline FP16 EoRA-Eig r=16 B matrices
    bool     strixe2_htq3_down          = false; // true iff this layer's STRIXE2 down_exps is SoA HTQ3 (3.25 bpw; skips B_down)
    bool     strixe2_milo_q4_eora16_gu  = false; // true iff this layer's STRIXE2 carries SoA MiLo Q4_0 B_gate/B_up (r=16, 10 B/row, NO B_down)
    uint32_t strixe2_cold_count        = 0;     // number of STRIXE2 cold experts registered for this layer
    size_t   strixe2_expert_stride     = 0;     // byte stride per STRIXE2 cold expert
    uint32_t flatquant_kron_m          = 0;     // FlatQuant P_L dimension (kron_m * kron_n == d_model)
    uint32_t flatquant_kron_n          = 0;     // FlatQuant P_R dimension
    uint64_t flatquant_pl_bda          = 0;     // GPU BDA of [kron_m, kron_m] F32 row-major P_L
    uint64_t flatquant_pr_bda          = 0;     // GPU BDA of [kron_n, kron_n] F32 row-major P_R
    uint64_t eora_a_in_bda             = 0;     // GPU BDA of [16, d_model] F32 Shared-A for gate/up
    uint64_t eora_a_down_bda           = 0;     // GPU BDA of [16, moe_ffn] F32 Shared-A for down
    uint64_t dual_prec_bda_table       = 0;     // GPU BDA of uint64_t[n_experts] (base_bda | is_htq2) for 0-CPU-sync dispatch
    uint64_t dual_prec_hits_bda        = 0;     // GPU BDA of uint32_t[n_experts] hit counter for between-request hot-swap
    uint32_t slab_up_off               = 0;     // byte offset of native up_exps inside Tier 0 slab (gate_off == 0)
    uint32_t slab_down_off             = 0;     // byte offset of native down_exps inside Tier 0 slab
    int32_t gdn_slot     = -1; // 0..29 for DeltaNet layers
    int32_t qsa_slot     = -1; // 0..9 for trunk QSA, 10 for MTP blk.40

    // Hyper-Connections (pre-attn and pre-ffn)
    TensorRef hc_attn_norm;        // [8192] F32
    TensorRef hc_attn_down_inject; // [8192, 260] Q8_0 (merged [down(256) | inject(4)])
    TensorRef hc_attn_down;        // fallback if unmerged [8192, 256]
    TensorRef hc_attn_inject;      // fallback if unmerged [8192, 4]
    TensorRef hc_attn_up;          // [256, 8192] Q8_0

    TensorRef hc_ffn_norm;         // [8192] F32
    TensorRef hc_ffn_down_inject;  // [8192, 260] Q8_0
    TensorRef hc_ffn_down;         // fallback
    TensorRef hc_ffn_inject;       // fallback
    TensorRef hc_ffn_up;           // [256, 8192] Q8_0

    // PLE 3-gram Engram projections (blk.1 only)
    TensorRef ple_key;             // [2048, 8192] BF16
    TensorRef ple_value;           // [2048, 2048] BF16
    TensorRef ple_norm_key;        // [8192] F32
    TensorRef ple_norm_query;      // [8192] F32
    TensorRef ple_norm_conv;       // [8192] F32
    TensorRef ple_conv1d;          // [4, 8192] F16 (or F32)

    // Gated DeltaNet weights (when is_recurrent == true)
    TensorRef attn_qkv_gate;       // [2048, 12288] Q8_0 (merged [qkv(8192) | z(4096)])
    TensorRef attn_qkv;            // fallback [2048, 8192]
    TensorRef attn_gate;           // fallback [2048, 4096]
    TensorRef ssm_beta_alpha;      // [2048, 64] Q8_0 (merged [beta(32) | alpha(32)])
    TensorRef ssm_beta;            // fallback [2048, 32]
    TensorRef ssm_alpha;           // fallback [2048, 32]
    TensorRef ssm_conv1d;          // [4, 8192] F32
    TensorRef ssm_dt_bias;         // [32] F32
    TensorRef ssm_a;               // [32] F32 (already -exp(A_log))
    TensorRef ssm_norm;            // [128] F32
    TensorRef ssm_out;             // [4096, 2048] Q8_0

    // QSA Attention + Lightning Indexer weights (when is_recurrent == false)
    TensorRef attn_q;              // [2048, 8192] Q8_0 (interleaved per head [Q(256) | Gate(256)])
    TensorRef attn_k;              // [2048, 512] Q8_0
    TensorRef attn_v;              // [2048, 512] Q8_0
    TensorRef attn_output;         // [4096, 2048] Q8_0
    TensorRef attn_q_norm;         // [256] F32
    TensorRef attn_k_norm;         // [256] F32
    TensorRef idx_q_proj;          // [2048, 512] BF16
    TensorRef idx_k_proj;          // [2048, 128] BF16
    TensorRef idx_q_norm;          // [128] F32
    TensorRef idx_k_norm;          // [128] F32

    // MoE FFN weights (all layers 0..40)
    TensorRef ffn_gate_inp;        // [2048, 256] F32 router
    TensorRef ffn_gate_exps;       // [2048, 512, 256] Q4_K / Q5_K / Q6_K
    TensorRef ffn_up_exps;         // [2048, 512, 256]
    TensorRef ffn_down_exps;       // [512, 2048, 256]
    uint64_t  gate_exp_stride = 0; // byte stride between consecutive experts
    uint64_t  up_exp_stride   = 0;
    uint64_t  down_exp_stride = 0;

    TensorRef ffn_gate_inp_shexp;  // [2048] F32 scalar shared gate
    TensorRef ffn_gate_shexp;      // [2048, 512] Q8_0
    TensorRef ffn_up_shexp;        // [2048, 512] Q8_0
    TensorRef ffn_down_shexp;      // [512, 2048] Q8_0

    // Native MTP projections (present on blk.40 only)
    TensorRef nextn_eh_proj;       // [4096, 2048] Q5_K / Q8_0
    TensorRef nextn_enorm;         // [2048] F32
    TensorRef nextn_hnorm;         // [8192] F32 ([2048, 4])
    TensorRef nextn_hc_head_norm;  // [8192] F32
    TensorRef nextn_hc_head_down;  // [8192, 256] Q5_K / Q8_0
    TensorRef nextn_hc_head_up;    // [256, 8192] Q5_K / Q8_0
};

// Host-visible per-step control block at fixed BDA so pre-recorded single-token Vulkan CBs
// read dynamic pos/kv_len/qsa counts directly from GPU memory with ZERO command-buffer re-recording!
struct alignas(64) StepControlBlock {
    uint32_t pos              = 0; // current token position
    uint32_t kv_len           = 1; // pos + 1
    uint32_t n_complete_blks  = 0; // (pos + 1) / 4
    uint32_t tail_start       = 0; // n_complete_blks * 4
    uint32_t tail_len         = 1; // (pos + 1) - tail_start
    uint32_t qsa_active       = 0; // 1 when kv_len > 2051 else 0
    uint32_t mtp_pos          = 0; // current MTP position
    uint32_t mtp_kv_len       = 1;
    uint32_t batch_size       = 1;
    uint32_t flags            = 0;
    uint32_t _pad[6]          = {};
};

struct Qwen4Weights {
    Qwen4Config                   cfg;
    GgufArchive                   archive;
    VkMegaArena                   weight_arena;

    // Host mmap pointer for O(1) CPU token_embd lookup (saves 286 MB GPU upload, zero DRAM contention)
    const uint8_t*                tok_embd_host_ptr = nullptr;
    GgmlType                      tok_embd_type     = GgmlType::IQ4_NL;
    TensorRef                     tok_embd_gpu;     // optional GPU upload for fast batched prefill

    TensorRef                     output_hc_norm;   // [8192] F32
    TensorRef                     output_hc_down;   // [8192, 256] Q8_0
    TensorRef                     output_hc_up;     // [256, 8192] Q8_0
    TensorRef                     output;           // [2048, 248320] Q6_K lm_head

    std::vector<Qwen4LayerWeights> layers;          // size = cfg.n_layers (40)
    Qwen4LayerWeights              mtp_layer;       // blk.40
    bool                           has_mtp_layer = false;
    bool                           auto_dynamic_slab = false;

    int32_t n_gdn_layers = 0; // 30
    int32_t n_qsa_layers = 0; // 10 (trunk; +1 if has_mtp_layer)
};

// All GPU-resident scratch, KV caches, DeltaNet states, TreeWY verify states, and control blocks.
struct Qwen4Scratch {
    VkMegaArena state_arena;

    // Control block for pre-recorded single-token CBs (host_ptr -> StepControlBlock*)
    VkBufferRef step_ctrl;

    // Token embedding & Hyper-Connection residual buffers ([max_batch, ...])
    VkBufferRef tok_ids;        // [max_batch] int32
    VkBufferRef emb_in;         // [max_batch, d_model] F32 (host-visible staging for single/batch CPU embed)
    VkBufferRef res_hc;         // [max_batch, 4, d_model] F32
    VkBufferRef hc_xn;          // [max_batch, 8192] F32
    VkBufferRef hc_lo_inj;      // [max_batch, 260] F32
    VkBufferRef hc_up;          // [max_batch, 8192] F32
    VkBufferRef mixed;          // [max_batch, d_model] F32
    VkBufferRef proj_out;       // [max_batch, d_model] F32

    // Pre-quantized Q8_1 activation buffer (reused across projections; sized for max_batch * 12288)
    // Layout per 32 elements: 32 x int8 (32B) + 2 x fp16/fp32 (d, s) = 40B (aligned to 16B) or separate q/ds!
    VkBufferRef q8_act_q;       // [max_batch, 12288] int8
    VkBufferRef q8_act_ds;      // [max_batch, 12288 / 32] vec2 (d, sum) F32

    // PLE Engram scratch & dilated-3 causal conv history (blk.1)
    VkBufferRef ple_emb;        // [max_batch, 2048] F32 (zero-copy CPU->GPU staging!)
    VkBufferRef ple_key;        // [max_batch, 8192] F32
    VkBufferRef ple_val;        // [max_batch, 2048] F32
    VkBufferRef ple_gated;      // [max_batch, 8192] F32
    VkBufferRef ple_normed;     // [max_batch, 8192] F32
    VkBufferRef ple_conv_hist;  // [9, 8192] F32
    VkBufferRef ple_conv_snap;  // [max_verify_k, 9, 8192] F32 backup for speculative rollback

    // Gated DeltaNet scratch + 30-layer persistent state + TreeWY zero-copy verify state
    VkBufferRef gdn_qkvz;       // [max_batch, 12288] F32
    VkBufferRef gdn_ba;         // [max_batch, 64] F32
    VkBufferRef gdn_conv_out;   // [max_batch, 8192] F32
    VkBufferRef gdn_y;          // [max_batch, 4096] F32
    VkBufferRef gdn_out_q8_q;   // [max_batch, 4096] int8 (after RMSNorm*sigmoid(z) fused quantize)
    VkBufferRef gdn_out_q8_ds;  // [max_batch, 4096/32] vec2
    std::vector<VkBufferRef> gdn_conv_state; // [30] each [3, 8192] F32
    std::vector<VkBufferRef> gdn_rec_state;  // [30] each [32, 128, 128] F32 (or BF16 when Tier 2 enabled)

    // TreeWY verify buffers (zero-copy speculative verify + deferred commit!)
    VkBufferRef tree_u;         // [30, max_verify_k, 32, 128] F32 (~3.9 MB)
    VkBufferRef tree_k;         // [30, max_verify_k, 16, 128] F32 (~2.0 MB)
    VkBufferRef tree_gamma;     // [30, max_verify_k, 32] F32 (~30 KB)
    VkBufferRef tree_parents;   // [max_verify_k] int32 (-1 = root, else parent node index in 0..K-1)
    VkBufferRef tree_accept_path; // [max_verify_k] int32 (accepted node indices for deferred commit)
    VkBufferRef gdn_conv_snap;  // [30, max_verify_k, 3, 8192] F32 (~22 MB, tiny vs 63 MB rec_state snapshots!)

    // QSA Attention + Lightning Indexer scratch & caches (10 trunk + 1 MTP = 11 slots)
    VkBufferRef q_full;         // [max_batch, 8192] F32
    VkBufferRef q;              // [max_batch, 4096] F32
    VkBufferRef q_gate;         // [max_batch, 4096] F32
    VkBufferRef k_cur;          // [max_batch, 512] F32
    VkBufferRef v_cur;          // [max_batch, 512] F32
    VkBufferRef attn_out;       // [max_batch, 4096] F32
    VkBufferRef idx_q;          // [max_batch, 512] F32
    VkBufferRef idx_k_raw;      // [max_batch, 128] F32
    VkBufferRef idx_scores;     // [max_batch, qsa_max_blocks] F32
    VkBufferRef idx_sel_cells;  // [max_batch, 2051] uint32
    VkBufferRef idx_sel_count;  // [max_batch] uint32
    std::vector<VkBufferRef> k_cache;         // [11] each [max_seq_len, 2, 256] F16
    std::vector<VkBufferRef> v_cache;         // [11] each [max_seq_len, 2, 256] F16
    std::vector<VkBufferRef> idx_k_raw_cache; // [11] each [max_seq_len, 128] F16
    std::vector<VkBufferRef> idx_k_pool_cache;// [11] each [qsa_max_blocks, 128] F16

    // MoE FFN scratch & batched token-grouped indirect dispatch buffers
    VkBufferRef router_logits;  // [max_batch, 256] F32
    VkBufferRef topk_ids;       // [max_batch, 8] uint32
    VkBufferRef topk_weights;   // [max_batch, 8] F32
    VkBufferRef topk_active_k;  // [max_batch] uint32 (8 for lossless; 5..8 for Adaptive-k)
    VkBufferRef shared_gate;    // [max_batch] F32
    VkBufferRef moe_act_f32;    // [max_batch, 8, 512] F32
    VkBufferRef moe_act_q8_q;   // [max_batch, 8, 512] int8
    VkBufferRef moe_act_q8_ds;  // [max_batch, 8, 512/32] vec2
    VkBufferRef moe_down;       // [max_batch, 8, 2048] F32
    VkBufferRef sh_act_f32;     // [max_batch, 512] F32
    VkBufferRef sh_act_q8_q;    // [max_batch, 512] int8
    VkBufferRef sh_act_q8_ds;   // [max_batch, 512/32] vec2
    VkBufferRef sh_down;        // [max_batch, 2048] F32

    // Token-grouped MoE (verify K=2..8 & prefill) + vkCmdDispatchIndirect
    VkBufferRef moe_sorted_pairs;  // [max_batch * 8] uint32
    VkBufferRef moe_sorted_toks;   // [max_batch * 8] uint32
    VkBufferRef moe_group_expert;  // [256] uint32
    VkBufferRef moe_group_start;   // [256] uint32
    VkBufferRef moe_group_count;   // [256] uint32
    VkBufferRef moe_group_meta;    // [4] uint32 ([0]=numGroups)
    VkBufferRef moe_indirect_cmd;  // [8] uint32 (VkDispatchIndirectCommand for gate/up & down!)

    // MTP blk.40 & LM Head / Shortlist / CSV-SVD buffers
    VkBufferRef mtp_h_in;          // [max_verify_k, 8192] F32 (tapped trunk res_hc BEFORE output_hc)
    VkBufferRef mtp_res_hc;        // [max_verify_k, 8192] F32
    VkBufferRef mtp_e_norm;        // [max_verify_k, 2048] F32
    VkBufferRef mtp_h_norm;        // [max_verify_k, 8192] F32
    VkBufferRef mtp_eh_concat;     // [max_verify_k, 4, 4096] F32
    VkBufferRef final_hidden;      // [max_verify_k, 2048] F32 (persistently mapped for CPU CSV-SVD / L3 shortlist)
    VkBufferRef logits;            // [max_verify_k, vocab_size] F32 (host-visible!)
    VkBufferRef shortlist_logits;  // [16384] F32
    VkBufferRef csv_cand_ids;      // [max_verify_k, 4096] uint32
    VkBufferRef csv_cand_logits;   // [max_verify_k, 4096] F32
    VkBufferRef argmax_out;        // [max_verify_k] uint32 (host-visible!)
    VkBufferRef argmax_val;        // [max_verify_k] F32
    VkBufferRef lm_extrema_ids;    // [max_verify_k, 4096] uint32 (Two-Stage Chunk-Extrema LM head)
    VkBufferRef lm_extrema_vals;   // [max_verify_k, 4096] F32

    // Host-cached staging buffer for Tiered CPU-MoE (allocated only when cfg.moe_cpu_layers > 0 or dynamic slab active)
    struct MoeCpuXferLayout {
        size_t mixed_off        = 0;
        size_t topk_ids_off     = 0;
        size_t topk_weights_off = 0;
        size_t topk_act_k_off   = 0;
        size_t shared_gate_off  = 0;
        size_t sh_down_off      = 0;
        size_t proj_out_off     = 0;
        size_t total_bytes      = 0;
    };
    VkBufferRef      moe_cpu_xfer{};
    MoeCpuXferLayout moe_cpu_layout{};

    // Dynamic per-expert VRAM slab dispatch descriptors (allocated only when --expert-vram-mb > 0)
    VkBufferRef      moe_slab_descs{};      // host-visible MoeSlabHitDesc[max_batch * top_k]
    VkBufferRef      moe_slab_groups{};     // host-visible StrixExpertGroup[max_batch * top_k] for grouped B>=2 native hits
    VkBufferRef      moe_slab_tok_ranges{}; // host-visible uint32_t[max_batch * 2] (start, count)
    VkBufferRef      moe_slab_cpu_out{};    // host-visible float[max_batch * d_model] (CPU-miss partial sum)

    // Phase B: Mixed-Bit STRIXE2 HTQ2 + FlatQuant Kronecker scratch (allocated only when --strixe2-dir active)
    VkBufferRef      htq2_x_rot{};          // [max_batch, d_model] F32 (post-FlatQuant + WHT-64 activations)
    VkBufferRef      htq2_mid{};            // [max_batch * top_k, moe_ffn] F32 (SwiGLU + WHT-64 activations)
    VkBufferRef      htq2_x_q8{};           // packed Q8_64 buffer for HTQ2-LUT256-DP4A (q8 + aligned sc)
    VkBufferRef      htq2_partial{};        // [max_batch * top_k, d_model] F32 (weighted Down partials)
    VkBufferRef      htq2_groups{};         // host-visible StrixExpertGroup[max_batch * top_k]
    VkBufferRef      htq2_eora_z{};         // [max_batch * top_k, 16] F32 (Shared-A projection Z_in / Z_mid)
};

// Per-active GPU-hit expert descriptor matching shaders/moe_slab_dispatch.comp std430 layout.
struct alignas(8) MoeSlabHitDesc {
    uint64_t gate_bda = 0;
    uint64_t up_bda   = 0;
    uint64_t down_bda = 0;
    uint32_t tok_idx  = 0;
    float    weight   = 0.0f;
};
static_assert(sizeof(MoeSlabHitDesc) == 32, "MoeSlabHitDesc must be 32 bytes (matches GLSL std430)");

// Loader entry points implemented in src/gguf_loader.cpp
bool load_qwen4_weights(VkRuntime& rt,
                        const std::string& trunk_gguf_path,
                        const RuntimeOptions& opts,
                        Qwen4Weights& out_weights,
                        std::string* err = nullptr);

bool alloc_qwen4_scratch(VkRuntime& rt,
                         const Qwen4Config& cfg,
                         const RuntimeOptions& opts,
                         Qwen4Scratch& out_scratch,
                         std::string* err = nullptr);

void reset_qwen4_state(VkRuntime& rt, Qwen4Scratch& scratch);

// ============================================================================
// Pure Vulkan Dispatch Policy Helpers (unit-testable without a Vulkan ICD)
// ============================================================================
inline bool should_use_dp4a_linear(bool has_dp4a,
                                   uint32_t qt,
                                   uint32_t k,
                                   uint32_t batch,
                                   uint64_t x_f32_bda,
                                   uint64_t x_q8_q_bda,
                                   uint64_t x_q8_ds_bda) noexcept {
    if (!has_dp4a || qt >= 5u || x_q8_q_bda == 0ul || x_q8_ds_bda == 0ul || ((k & 31u) != 0u)) {
        return false;
    }
    // Phase 5A Hybrid Precision prefers direct FP32 for B<=5 Q8_0 (qt==3) when FP32 activations
    // are supplied. When x_f32_bda == 0ul (caller supplied pre-quantized Q8_1 activations, e.g.
    // fused-Q8 shared_gate_up -> ffn_down_shexp), we MUST use DP4A so we never read BDA 0x0.
    return (x_f32_bda == 0ul) || (qt != 3u) || (batch > 5u && k >= 256u) || (k == 256u);
}

inline bool can_use_fused_q8_gate_up(bool has_dp4a,
                                     bool use_wmma_moe,
                                     bool has_had_down,
                                     bool use_moe_b1_fused,
                                     uint32_t d,
                                     uint32_t f,
                                     uint32_t sf,
                                     uint32_t batch,
                                     uint32_t qg,
                                     uint32_t qu,
                                     uint32_t qd,
                                     uint32_t qsg,
                                     uint32_t qsu,
                                     uint32_t qsd) noexcept {
    if (use_wmma_moe || has_had_down || !has_dp4a) {
        return false;
    }
    if (((f & 31u) != 0u) || ((sf & 31u) != 0u)) {
        return false;
    }
    // Both routed and shared down projections must accept pre-quantized Q8_1 DP4A inputs so
    // cmd_linear(ffn_down_shexp, x_f32_bda=0ul, ...) can never fall through to FP32/BF16 with 0x0.
    const bool routed_down_ok = (qd < 5u) && ((qd == 3u) || ((f & 255u) == 0u));
    const bool shared_down_ok =
        ((qsd < 5u) && ((qsd == 3u) || ((sf & 255u) == 0u))) ||
        ((qsd == 5u) && ((sf & 255u) == 0u));
    if (!routed_down_ok || !shared_down_ok) {
        return false;
    }
    if (batch > 1u) {
        return true;
    }
    return use_moe_b1_fused && (qg < 5u && qu < 5u && qsg < 5u && qsu < 5u) && ((d & 255u) == 0u);
}

// ============================================================================
// Vulkan Kernel Dispatch Interface
// Implemented by vk-kernels (@host-probe) in src/vk_kernels.cpp + shaders/*.comp
// ============================================================================
class VkKernelDispatch {
public:
    VkKernelDispatch() = default;
    ~VkKernelDispatch();

    VkKernelDispatch(const VkKernelDispatch&) = delete;
    VkKernelDispatch& operator=(const VkKernelDispatch&) = delete;

    // Load & compile all SPIR-V pipelines from shader_dir (defaults to STRIX_DEFAULT_SHADER_DIR).
    bool init(VkRuntime* rt, const std::string& shader_dir, std::string* err = nullptr);
    void destroy();
    void invalidate_q8();

    // --- Quantization & Dense Linear Projections ---
    // Quantize FP32 [batch, K] -> Q8_1 (q: [batch, K] int8, ds: [batch, K/32] vec2).
    void cmd_quantize_q8_1(VkCommandBuffer cb, uint64_t x_f32_bda, uint64_t q_bda, uint64_t ds_bda,
                           uint32_t k, uint32_t batch);

    // Unified quantized linear Y[batch, N] = X[batch, K] @ W^T[N, K].
    // Automatically selects Wave32 DP4A GEMV (batch=1..8, reading weights ONCE!) or
    // VK_KHR_cooperative_matrix WMMA GEMM (batch >= 16) depending on batch and W.type.
    void cmd_linear(VkCommandBuffer cb, const TensorRef& w,
                    uint64_t x_f32_bda, uint64_t x_q8_q_bda, uint64_t x_q8_ds_bda,
                    uint64_t y_f32_bda, uint32_t batch, bool x_already_q8 = false);

    // --- Hyper-Connections ---
    // Broadcast emb[batch, d_model] -> res_hc[batch, hc, d_model].
    void cmd_hc_broadcast(VkCommandBuffer cb, uint64_t emb_bda, uint64_t res_hc_bda,
                          uint32_t d_model, uint32_t hc, uint32_t batch);

    // Per-stream RMSNorm + merged down_inject (/4 scaling!) + SiLU + up + sigmoid-gated stream mean.
    // Produces mixed [batch, d_model] and inject [batch, hc] (at hc_lo_inj + 256 per token; null if final head).
    void cmd_hc_mix(VkCommandBuffer cb,
                    const TensorRef& w_norm, const TensorRef& w_down_inj,
                    const TensorRef& w_down_fallback, const TensorRef& w_inj_fallback,
                    const TensorRef& w_up,
                    uint64_t res_hc_bda, uint64_t xn_bda, uint64_t lo_inj_bda, uint64_t up_bda,
                    uint64_t q8_q_bda, uint64_t q8_ds_bda, uint64_t mixed_out_bda,
                    uint32_t d_model, uint32_t hc, uint32_t low_rank, float eps,
                    uint32_t batch, bool has_inject, bool xn_already_ready = false);

    // res_hc[b, c, d] += (2 * sigmoid(inject[b, c])) * block_out[b, d] (inject already scaled by 1/hc!).
    // Optional fused next-stage RMSNorm into xn_bda using next_w_norm_bda when both != 0.
    void cmd_hc_combine(VkCommandBuffer cb, uint64_t res_hc_bda, uint64_t block_out_bda,
                        uint64_t lo_inj_bda, uint32_t inj_offset_floats, uint32_t lo_inj_stride_floats,
                        uint32_t d_model, uint32_t hc, uint32_t batch,
                        uint64_t next_w_norm_bda = 0ul, uint64_t xn_bda = 0ul, float rms_eps = 1e-6f);
    void cmd_rank1_steer(VkCommandBuffer cb, uint64_t y_bda, uint64_t v_bda, uint32_t d_model, uint32_t batch);

    // --- PLE 3-Gram Engram Injection (blk.1) ---
    // Executes ple_key, ple_value, grouped RMSNorms, signed-sqrt sigmoid gate,
    // causal dilated-3 conv1d (k=4, rolling history of 9 slots), SiLU, and R += gated + SiLU(conv).
    void cmd_ple_inject(VkCommandBuffer cb, const Qwen4LayerWeights& lw, Qwen4Scratch& sc,
                        const Qwen4Config& cfg, uint32_t batch, bool update_history = true);

    // --- Gated DeltaNet (30 layers) ---
    // Conv1d (k=4) + SiLU + per-head L2 norm (1e-6) + beta/decay gates.
    void cmd_gdn_conv_silu_l2(VkCommandBuffer cb, const Qwen4LayerWeights& lw, Qwen4Scratch& sc,
                              const Qwen4Config& cfg, uint32_t batch, bool update_conv_state = true);

    // Single-token or prefill chunk Gated DeltaNet recurrence + fused RMSNorm * sigmoid(z).
    // Uses exact ih = h % 16 head mapping and scale = 1/sqrt(128).
    void cmd_gdn_recurrence(VkCommandBuffer cb, const Qwen4LayerWeights& lw, Qwen4Scratch& sc,
                            const Qwen4Config& cfg, uint32_t batch, bool bf16_state = false);

    // Zero-copy TreeWY speculative verify (reads S_0 ONCE, zero writes to S_0; saves u, k, gamma).
    void cmd_gdn_tree_wy_verify(VkCommandBuffer cb, const Qwen4LayerWeights& lw, Qwen4Scratch& sc,
                                const Qwen4Config& cfg, uint32_t n_nodes, bool bf16_state = false);

    // Deferred commit of accepted TreeWY path [0..n_accept-1] into S_0 (called once after verify!).
    void cmd_gdn_tree_wy_commit(VkCommandBuffer cb, const Qwen4LayerWeights& lw, Qwen4Scratch& sc,
                                const Qwen4Config& cfg, uint32_t n_accept, bool bf16_state = false);

    // --- QSA + Lightning Indexer (10 trunk + MTP blk.40) ---
    // De-interleave [Q|Gate], Q/K RMSNorm, NeoX partial RoPE (dim=64), write KV cache,
    // write raw indexer key & pool completed 4-token blocks rotated at 4*b.
    // When use_ctrl_block == true, reads pos/kv_len from sc.step_ctrl (for pre-recorded CB!).
    void cmd_qsa_qkv_rope_and_index(VkCommandBuffer cb, const Qwen4LayerWeights& lw, Qwen4Scratch& sc,
                                    const Qwen4Config& cfg, uint32_t start_pos, uint32_t batch,
                                    bool use_ctrl_block = false, bool is_mtp_ctrl = false);

    // Score pooled blocks (1/sqrt(128) * sum_h ReLU(q_h . k_pool)) + select top-512 blocks + tail (<=2051 cells).
    void cmd_qsa_indexer_topk(VkCommandBuffer cb, const Qwen4LayerWeights& lw, Qwen4Scratch& sc,
                              const Qwen4Config& cfg, uint32_t start_pos, uint32_t batch,
                              bool use_ctrl_block = false, bool is_mtp_ctrl = false);

    // Sparse/Dense GQA attention (16Q/2KV, head_dim=256, kq_scale=0.0625) + fused * sigmoid(Gate).
    void cmd_qsa_attention(VkCommandBuffer cb, const Qwen4LayerWeights& lw, Qwen4Scratch& sc,
                           const Qwen4Config& cfg, uint32_t start_pos, uint32_t batch,
                           bool use_ctrl_block = false, bool is_mtp_ctrl = false,
                           bool is_tree_verify = false);

    // --- MoE FFN (all 40 trunk + MTP blk.40) ---
    // Router softmax-before-topK + Top-8 renorm + shared gate sigmoid + optional Adaptive-k / MoE-Spec budget.
    void cmd_moe_router(VkCommandBuffer cb, const Qwen4LayerWeights& lw, Qwen4Scratch& sc,
                        const Qwen4Config& cfg, uint32_t batch,
                        float adaptive_k_thresh = 1.0f, int32_t adaptive_k_min = 8,
                        int32_t moe_spec_budget = 0);

    // Routed experts (gate+up+SwiGLU fused + down) + shared expert + combine into proj_out.
    // batch == 1 uses direct BDA Wave32 MoE GEMV; batch > 1 uses token-grouped MoE + vkCmdDispatchIndirect.
    void cmd_moe_ffn(VkCommandBuffer cb, const Qwen4LayerWeights& lw, Qwen4Scratch& sc,
                     const Qwen4Config& cfg, uint32_t batch);

    // Strata dynamic per-expert VRAM slab MoE dispatch: executes GPU-hit experts directly from
    // their dynamic Tier 0 slab BDAs + shared expert + optional CPU-miss partial sum -> proj_out.
    void cmd_moe_slab_dispatch(VkCommandBuffer cb, const Qwen4LayerWeights& lw, Qwen4Scratch& sc,
                               const Qwen4Config& cfg, uint32_t batch, uint32_t n_hits,
                               bool has_cpu_miss, bool router_already_q8,
                               uint32_t n_native_groups = 0u,
                               uint32_t slab_gate_off = 0u,
                               uint32_t slab_up_off = 0u,
                               uint32_t slab_down_off = 0u);
    void cmd_moe_slab_add_cpu_miss(VkCommandBuffer cb, uint64_t proj_out_bda,
                                   uint64_t cpu_miss_bda, uint32_t batch, uint32_t d_model);
    // Zero-CPU-Sync GPU-Direct Dual-Precision MoE dispatch using 80 KiB BDA table (Tier 0 VRAM + Tier 1 PCIe BDA).
    bool supports_dual_prec_direct(const Qwen4Config& cfg, const std::vector<Qwen4LayerWeights>& layers,
                                   bool require_eora16) const;
    void cmd_moe_dual_prec_direct(VkCommandBuffer cb, const Qwen4LayerWeights& lw, Qwen4Scratch& sc,
                                  const Qwen4Config& cfg, uint32_t batch, bool router_already_q8);

    // Phase B: FlatQuant Kronecker online activation rotation (mode 0 = forward P_L X P_R^T, 1 = inverse).
    void cmd_flatquant_kronecker(VkCommandBuffer cb, uint64_t x_bda, uint64_t pl_bda, uint64_t pr_bda,
                                 uint64_t y_bda, uint32_t batch, uint32_t kron_m, uint32_t kron_n,
                                 uint32_t mode = 0u);

    // Phase B: Mixed-bit STRIXE2 (2.25 bpw HTQ2) cold-expert Tier-0 slab dispatch:
    //   Optional FlatQuant Kronecker (strictly gated on lw.strixe2_flatquant_absorbed) -> WHT-64 ->
    //   htq2_moe_swiglu -> WHT-64 -> htq2_moe_down -> htq2_moe_combine (overwrite or += into proj_out).
    void cmd_htq2_slab_dispatch(VkCommandBuffer cb, const Qwen4LayerWeights& lw, Qwen4Scratch& sc,
                                const Qwen4Config& cfg, uint32_t batch, uint32_t num_groups,
                                uint32_t n_htq2_hits, bool accumulate_into_proj_out,
                                float swiglu_limit = 1e30f);

    // --- Native MTP Input Prep (blk.40) ---
    // e_norm = RMSNorm(emb, enorm); h_norm[c] = RMSNorm(h[c], hnorm[c]); res_hc[c] = [e_norm; h_norm[c]] @ eh_proj.
    void cmd_mtp_eh_prep(VkCommandBuffer cb, const Qwen4LayerWeights& mtp_lw, Qwen4Scratch& sc,
                         const Qwen4Config& cfg, uint32_t batch);

    // --- LM Head & Device ArgMax ---
    // Full lm_head (output.weight Q6_K/Q8_0) for [batch, d_model] -> logits [batch, vocab].
    void cmd_lm_head_full(VkCommandBuffer cb, const TensorRef& output_w, Qwen4Scratch& sc,
                          const Qwen4Config& cfg, uint32_t batch);

    // Contiguous 16K Q4_K shadow shortlist lm_head on GPU (for zero-sync MTP drafting).
    void cmd_lm_head_shortlist(VkCommandBuffer cb, uint64_t shortlist_w_bda, uint32_t n_shortlist,
                               uint64_t h_bda, uint64_t q8_q_bda, uint64_t q8_ds_bda,
                               uint64_t out_logits_bda, uint32_t d_model);

    // Indexed full-2048 Q6_K rows for CSV-SVD exact verification (evaluates only cand_ids[0..n_cands-1]!).
    void cmd_lm_head_indexed(VkCommandBuffer cb, const TensorRef& output_w,
                             uint64_t h_bda, uint64_t q8_q_bda, uint64_t q8_ds_bda,
                             uint64_t cand_ids_bda, uint32_t n_cands,
                             uint64_t out_logits_bda, uint32_t d_model, uint32_t batch);

    // GPU-side greedy argmax over [batch, n_cols] -> argmax_out[batch], argmax_val[batch].
    void cmd_argmax(VkCommandBuffer cb, uint64_t logits_bda, uint32_t n_cols, uint32_t batch,
                    uint64_t out_ids_bda, uint64_t out_vals_bda);

    // Combined full LM head + greedy argmax (routes to Two-Stage Chunk-Extrema unless STRIX_LMHEAD_EXTREMA=0).
    void cmd_lm_head_and_argmax(VkCommandBuffer cb, const TensorRef& output_w, Qwen4Scratch& sc,
                                const Qwen4Config& cfg, uint32_t batch);

    // Concurrent shared-expert overlap beside MoE router/histogram (enabled by default; STRIX_SHARED_OVERLAP=0 disables).
    bool shared_overlap_enabled() const;

    // --- Tier 2 Optional Online FWHT (Fast Walsh-Hadamard Transform) ---
    void cmd_fwht(VkCommandBuffer cb, uint64_t data_bda, uint32_t block_size, uint32_t total_elems);

    // Generic GPU memcpy inside CB (for MTP h_in tap / snapshot restore).
    void cmd_copy_f32(VkCommandBuffer cb, uint64_t src_bda, uint64_t dst_bda, uint32_t n_floats);

private:
    struct Impl;
    Impl* impl_ = nullptr;
};

} // namespace strix
