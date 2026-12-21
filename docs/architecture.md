# Glacier.Engine Architecture

`Glacier.Engine` *(formerly `Glacier.Strix`)* is a dedicated C++20, Vulkan 1.4 RADV, and Zen 5 AVX-512 runtime for `Qwen4-35B-A3B` on AMD Strix Point unified memory.

`Qwen4-35B-A3B` is a 40-layer hybrid Mixture-of-Experts architecture (`35B` total parameters, `~3B` active per token): 30 Gated DeltaNet recurrent layers interleaved with 10 QSA sparse-attention layers (Lightning Indexer block pooling), 4-stream Hyper-Connections, a `blk.1` PLE 3-gram Engram table, and a native `blk.40` Multi-Token Prediction (MTP) draft layer.

```mermaid
%%{init: {'theme': 'base', 'themeVariables': {
  'background': '#0f1014',
  'primaryColor': '#181a20',
  'primaryTextColor': '#e5e7eb',
  'primaryBorderColor': '#06b6d4',
  'lineColor': '#8b93a3',
  'secondaryColor': '#131419',
  'tertiaryColor': '#1e2028',
  'fontFamily': 'Inter, Segoe UI, sans-serif'
}}}%%
flowchart LR
    Host["Zen 5 Host (StrixSpinPool, 12T)\nTokenize · PLE Hash · Prompt-Lookup · Sampling"] -->|"Pre-recorded BDA CBs"| GPU["Radeon 890M Vulkan 1.4 RADV\n2 MiB VkMegaArena (40L Trunk + LM Head)"]
    GPU -->|"Lazy 4-Slot Backup"| Cache["GPU Prefix Cache + --cache-disk\n(QSA KV + 30 GDN States + DFlash2 KV)"]
    Host -->|"pos < 8192 / >= 8192"| Router["HybridDrafterRouter\nO(1) Lookup -> DFlash2 -> blk.40 MTP"]
    Router --> GPU

    style Host fill:#181a20,stroke:#06b6d4,color:#e5e7eb
    style GPU fill:#1e2028,stroke:#8b5cf6,color:#e5e7eb
    style Cache fill:#131419,stroke:#0891b2,color:#e5e7eb
    style Router fill:#181a20,stroke:#06b6d4,color:#e5e7eb
```

---

## 1. Shared-Bus Silicon Strategy

On the GMKtec NucBox EVO-X1 (`64 GiB LPDDR5X-7500` UMA), CPU, Radeon 890M iGPU, and XDNA 2 NPU share one `~112 GB/s` memory controller. Running CPU or NPU dense GEMMs concurrently with the 890M splits that bandwidth rather than adding to it. `Glacier.Engine` keeps all dense trunk matrix traffic on the Radeon 890M via Vulkan 1.4 RADV (`111.4 GB/s` UMA read bandwidth, `344 us` 400-dispatch latency vs `690 us` on ROCm HIP) while pinning Zen 5 strictly to non-contending work (tokenization, embedding extraction, PLE 3-gram hashing/prefetch, shortlist evaluation, and sampling).

---

## 2. Vulkan 1.4 RADV & Fused RDNA 3.5 Compute Shaders

- **Direct BDA Mega-Arenas (`VkMegaArena`):** Weight and state buffers bind via Vulkan Buffer Device Addresses inside 2 MiB huge-page-aligned mega-arenas, eliminating descriptor-set churn. Single-token decode and `K=2..8` speculative verify passes replay pre-recorded command buffers with zero per-step CPU recording cost.
- **Custom GLSL 460 Shaders (SPIR-V 1.6):**
  - `gdn_chunk_prefill.comp`: `CN=16` chunked WY DeltaNet prefill (`26,624 B` LDS, 128 VGPRs, 0 spills, `Subgroups/SIMD=8`, `+2.0%..+3.7%` prefill).
  - `lm_head_extrema.comp`: Two-stage chunk-extrema greedy LM head (64-row/WG `Q6_K`/`Q8_0` GEMV + smallest-index tie-breaking argmax).
  - Concurrent shared-expert overlap beside the MoE router/histogram (`moe_router` Mode 0/1), fused in-register `Q8_1` MoE `gate+up+SwiGLU`, LDS-shared Gated DeltaNet TreeWY verification (`1.48x` faster at `B=8`), Small-B guarded FP16 WMMA (`gemm_wmma_{q4_k,q5_k,q8_0}` for `B >= 6`), direct-FP32 activation GEMV, QSA FlashAttention + Lightning Indexer top-k, and online Fast Walsh-Hadamard Transforms (`H_2048`).
- **`B=512` Multi-CB Prefill:** Splits large prefill chunks (`>= 512`) into 10-layer Vulkan command buffer submissions, avoiding Mesa RADV `amdgpu` ~2 s compute TDR timeouts while lifting prompt throughput `+5–14%` over `B=256`.
- **Multi-Query `QSA_ROWS` Indexer:** Evaluates `NQ` verify queries in registers against one pass of `k_pool` (`BLKS_PER_SG=16`, `uvec2` loads) with deterministic `subgroupExclusiveAdd` emission on prompts `> 2,051` tokens.

---

## 3. Speculative Decoding & `HybridDrafterRouter`

`Glacier.Engine` layers three lossless speculative stages:

1. **O(1) Prompt-Lookup Suffix Matcher:** An `8,192`-token cross-turn LZ77 hash-chain suffix matcher (`< 1 us` on Zen 5, `0.0 ms` GPU draft cost, `-1` turn-boundary sentinels, strict 4-gram cold-probe guard, `K=4..8` pre-recorded verify CBs).
2. **`DFlash2` Block-Diffusion Drafter:** 5-layer GQA drafter (`B=8` parallel block drafting, `2048` sliding-window attention, taps unrotated pre-attention `sc.mixed` at layers `[20, 24, 28, 32, 36]`, supports on-the-fly `Q8_0` / `Q4_K+Q8_0` / BF16 weights).
3. **`HybridDrafterRouter` + Native `blk.40` MTP:** Default ON when both `DFlash2` and `blk.40` MTP are loaded. Positions `>= 8192` route directly to embedded `blk.40` MTP; `pos < 8192` runs an 8-pass `DFlash2` probation (depth floored at `min(3, max_d)`) and locks code/FFI turns (`>= 2.25` tok/pass or `>= 42%` accept) on `DFlash2` while routing lower-yield prose turns to `blk.40` MTP.

---

## 4. Prefix Caching, `INT8` QSA KV & `StrixSpinPool`

- **4-Slot Independent GPU Prefix Cache:** Each slot lazily backs up all 11 QSA + MTP KV and Lightning Indexer caches (`k`, `v`, `idx_k_raw`, `idx_k_pool`), all 30 Gated DeltaNet recurrent states, PLE convolution history, and the `20 MB` `DFlash2` sliding-window KV ring on GPU (`vkCmdCopyBuffer` + `cmd_copy_f32` in one command buffer, zero CPU write-combined reads). Near-tail / previous-message-boundary checkpointing protects active sessions from side-request cache wipes (`99.6%` hit rate on turn edits), and `--cache-disk` persists checkpoints to NVMe across restarts.
- **Per-64 Symmetric `INT8` QSA + MTP KV (`--kv int8`):** Quantizes `K` and `V` into `int8_t` with per-64 FP16 scales (`528 B/tok` vs `1,024 B/tok` FP16, isolating RoPE `[0..63]` inside block 0 while keeping Lightning Indexer keys in FP16). Cuts 11-layer QSA+MTP cache size by `41.9%` (`3.18 -> 1.85 GiB/slot` at `128K`) and saves `3.25 GiB` in the `128K` state arena.
- **`StrixSpinPool` (Zero `libgomp`):** `src/avx512_kernels.cpp` pins up to 12 worker threads on CPUs `0..N-1` using an atomic packed dispatch word, per-worker cache-line flags, lock-free argmax reduction, and a `16,384`-pause adaptive spin window before `SYS_futex` sleep (`0%` idle CPU). This eliminates OpenMP team-resize stalls across `4T` (`ple_gather_dequant_q8_0`, `csv_svd_select_candidates`), `8T` (`tmac_vbmi_gemv_2bit`), and `12T` (`shortlist_lmhead_q4_k`).
- **Native Qwen4 XML Parser:** `strix-serve` parses `<tool_call><function=...><parameter=...>...</parameter></function></tool_call>` with newline/tag-boundary recovery for omitted closing `>`, streaming tool-XML filtering, UTF-8 incomplete-tail trimming on `max_tokens` cutoffs, and RFC 8259 surrogate-pair decoding.

---

## 5. Repository Layout

- `include/strix/` — Public C ABI (`strix_api.h`) and internal model, GGUF, tokenizer, Engram, AVX-512, team router, and Vulkan headers.
- `src/` — Engine core (`qwen4_runner.cpp`, `vk_kernels.cpp`, `vk_runtime.cpp`, `gguf_loader.cpp`, `mtp_speculator.cpp`, `dflash2_drafter.cpp`, `ple_engram.cpp`, `avx512_kernels.cpp`, `tokenizer.cpp`, `csv_svd_lmhead.cpp`, `team_router.cpp`, `strix_c_api.cpp`, `strix_main.cpp`, `strix_server.cpp`).
- `shaders/` — GLSL 460 compute shaders (`gdn_chunk_prefill.comp`, `lm_head_extrema.comp`, `dflash_ops.comp`, `dflash_gqa_attn.comp`, and trunk/QSA kernels) compiled to SPIR-V 1.6 at build time.
- `tests/` — CTest unit suite (`test_hybrid_router.cpp`, `test_team_router.cpp`).
- `tools/` — `build_lmhead_sidecar.py`, `kl_quality_gate.py`, `eval_kv_tool_drift.py`, and `strix_repack_local.cpp`.

---

## 6. Known Limits & Trade-Offs

- **Hardware target:** Tuned for Linux Mesa RADV on AMD RDNA 3.5 (`gfx1150`) with 64 GiB unified memory and Zen 5 AVX-512. Other Vulkan 1.3+ GPUs that support `VK_KHR_buffer_device_address`, `VK_KHR_shader_float16_int8`, and `VK_KHR_cooperative_matrix` can compile with `-DSTRIX_NATIVE_ZNVER5=OFF`, though they have not been benchmarked.
- **Hadamard checkpoint compatibility:** `Strix-Q4K-Hadamard` and `Strix-Q3K-Hadamard` rotate Attn/GDN input weights with `H_2048` and require `Glacier.Engine` rather than vanilla `llama.cpp`. Standard unrotated `Qwen4-35B-A3B` GGUFs (`UD-Q4_K_XL`) run out of the box without rotation.
- **Server concurrency & memory:** `strix-serve` processes requests serially against a single model instance; multi-slot prefix backup lazily allocates `1.59 GiB` per active slot at `--ctx 65536` (`3.18 GiB/slot` at `--ctx 131072` in FP16, capping at 3 slots on systems under 48 GiB UMA).
