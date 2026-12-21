# NemoChonk-Nano-95B-A7B Native Vulkan Inference Benchmarks

`Glacier.Engine` *(formerly `Glacier.Strix`)* runs `NemoChonk-Nano-95B-A7B-Preview` (`nemochonk` architecture: Mistral 5 Nano 95B-A7B) directly on AMD Radeon 890M (`gfx1150`, RADV STRIX1) over Vulkan BDA Wave32 compute shaders, keeping all 40 trunk layers, 29 `STRIXM5` (`HTQ3`+`WHT64`+`HTQ2`) expert shards, and the `blk.40` MTP layer resident in unified memory without `llama.cpp`.

## Hardware & Checkpoint Setup

- **Target host**: `.200` (`evo-200`, AMD Ryzen AI 9 HX 370 Zen 5, 48 GB system DDR5 + 16 GB VRAM carveout, ~62.6 GiB total UMA).
- **Build**: GCC (`-DSTRIX_NATIVE_ZNVER5=ON`), Mesa RADV STRIX1, `glslc` SPIR-V BDA Wave32 shaders.
- **Checkpoint**: `NemoChonk-Nano-95B-A7B-Preview-Strix-2.75bpw-Q8_0` (`Core-Q8_0.gguf`, `5.55 GB` + 29 `layer_{03..40}_htq3_htq2_2.75bpw.strixm5` shards, `32.11 GB`).
- **Memory footprint**: `36.66 GiB` weights + `0.53 GiB` state (`ctx=4096`, `batch=256`, FP16 KV) = **`37.19 GiB` total GPU UMA** (`MoE-CPU=0`), loading in **`8.11–8.45 s`**. Prior `batch=64` allocation was `36.23 GiB`.

## 7-Node Eigenswarm Calibration & Engine Upgrades

To tune prefill slicing and speculative control policies empirically rather than guessing thresholds, we dumped `346` generation steps plus `B=1..256` stage timings from the 890M (`Glacier.Eigenswarm/artifacts/nemochonk_lab_traces.json`) and evaluated `3,072` policy configurations across `24` local-search rounds on all 7 cluster nodes (`local-asushx`, `evo-200`, `beast-108`, `mf-101`, `a7-177`, `ryzen-103`, `ryzen-167`, `128` C# agents total in `2.27 s`, recorded in `Glacier.Eigenswarm/artifacts/nemochonk_arena_results.json`):

- **Layer-sliced `batch=256` prefill (`nemochonk_runner.cpp`)**: Submitting all 40 layers at `batch=256` tripped AMDGPU's ~2s compute-ring watchdog (`ring comp_1.2.0 timeout`), previously forcing `--batch <= 64` (`82.6 tok/s` max). Slicing `chunk > 64` into 8-layer command-buffer submits keeps each GPU submission under ~500 ms while preserving `batch=256` expert deduplication (`avg_unique_experts = 302.8 / 512`, `avg_max_group_dup = 94.5`).
- **Wave32 2-row `HTQ3`/`HTQ2` `STRIXM5` kernels (`nemochonk_moe.comp`)**: Added 2-row-per-subgroup activation blocking (`8` iterations in `HTQ3 Up`), 64-bit `Uvec2Buf` loads + factored block scales in `HTQ2 Down` (`gx=96`, 8 rows/WG), and 3-tier `SPEC_B1` pipeline specialization (`1` for single-token decode, `2` for `B<=3` verify, `8` for `cnt<=8` prefill). Mode 1 scatters deterministically on lane 0, and Mode 2 unifies scale multiplication order across `cnt=1`, `cnt=2`, and `cnt=3..8` so batched runs stay bit-reproducible.
- **16-head shared-KV Split-KV MQA decode (`nemochonk_mqa.comp` Modes 5 & 6)**: All 16 query heads share 1 KV head in LDS across 16 workgroup splits (`16x` less MQA KV DRAM traffic than scanning KV per query head), with Mode 4 sequential slot compaction when committing branching tree nodes.
- **Lossless confidence-gated MTP (`mtp_speculator.cpp`, `nemochonk_runner.cpp`)**: `blk.40` keeps `DraftK=4` experts (`64.1%` router weight mass, `-60%` draft MoE bandwidth; the verified trunk stays at all `K=10` experts), skips Step 2 when `p1 < 0.20`, requires `p1 >= 0.90` and `p1 * d2p1 >= 0.55` before running a `B=3` Chain-2 verify, uses Width-2 `Tree-3` `[cur, d1a, d1b]` on genuine ties (`p2 >= 0.32`), overlaps `ffn_down_shexp` beside `STRIXM5` via a second Q8 scratch pair, and caps default Nemochonk `lookup_max` at `4`.
- **`HOST_CACHED` UMA readback fix (`vk_runtime.cpp`)**: `VkMegaArena::alloc_host` and `alloc_host_zeroed` previously checked `if (!device_only_)` even when `caps().has_large_rebar_uma` forced `device_only_ = false`, placing `sc_.logits`, `sc_.final_hidden`, and `sc_.argmax_out` into uncached USWC ReBAR slabs instead of `HOST_CACHED` DDR5 (`host_slabs_`). Switching both checks to `if (host_cached_)` cut `blk.40` draft softmax+top-2 time from `11.56–13.63 ms` down to `4.58–6.79 ms` and eliminated the `--temp 0.7` host-sampling collapse.

## Verification & Greedy Parity

- **`ctest` (`Glacier.Engine/build` on `.200`)**: `9/9` passing (`test_c_api`, `test_strix_link`, `test_neuralese`, `test_team_router`, `strix_hybrid_router_tests`, `test_nemochonk_moe`, `test_nemochonk_runner`, `test_simd_parity`, `test_ds41_runtime`). `test_nemochonk_runner` covers `SPEC_B1=1/2/8` (`B=1, 3, 10`) vs `strix_m5_forward_moe_task`, `GDP Tree-3`, and `MQA Mode 5/6 + Tree-3 + Mode 4` compaction.
- **`.NET 10` tests (Windows dev host)**: `Glacier.Eigenswarm.Tests` `15/15` passing; `StrixNativeBridgeTests` `6/6` passing (verifies `STRIX_ABI_VERSION == 2`, `168`-byte `NativeLoadParams`, `32`-byte `NativeGenParams`, `Mistral5StrixNativeModel.DefaultMtpDepth == 2`, `MaxBatch == 256`, `LookupMax == 4`).
- **Determinism & lossless MTP parity (`temp=0`, 128 tokens on `.200`)**:
  - Back-to-back `--mtp 0` runs on binary search (`prompt=34`) produced 100% character-identical output (`DET_P1_A == DET_P1_B`).
  - `--mtp 0`, `--mtp 1 --no-prompt-lookup`, and `--mtp 1` (`lookup_max=4`) produced 100% character-identical greedy output across both 128-token test prompts (binary search `P1` and hybrid DeltaNet/MQA summary `P2`), and across 64 tokens via `.NET 10` `Mistral5StrixNativeModel` P/Invoke (`useMtp=False` vs `useMtp=True`).
  - Unifying `Q8_0` (`qt == 3`) onto Direct FP32 across `B <= 5` (rather than switching to DP4A at `B=1` vs `B=2..5`, which dropped `B=1` from `14.32` to `13.72 tok/s`) keeps `--mtp 0` and `--mtp 1` arithmetic aligned.
  - Note: reference `llama-cli` cannot load the split `Core-Q8_0.gguf` + `.strixm5` shard layout (`check_tensor_dims: tensor 'blk.3.ffn_up_exps.weight' not found`); reference `llama.cpp` parity (`64` tokens, `--thinking 1`) was verified earlier against the unsplit checkpoint.

## Before-vs-After Benchmarks (`.200`, `ctx=4096`, FP16 KV)

### Prefill Scaling (`--mtp 0`, `-n 1`)

| Before (`batch=64`) Tokens / Rate | After (`batch=256`, 8L/submit) Tokens / Rate | Sparse Indexer (`>2048`) | Gain |
| :--- | :--- | :---: | ---: |
| `49` (`60.5 tok/s`) | `36` (`67.7 tok/s`; `45` prose warm: `121.6 tok/s`) | Inactive | `+11.9%` (`+101%` prose) |
| `548` (`79.8 tok/s`) | `500` (**`133.2 tok/s`**) | Inactive | **`+66.9%`** |
| `1088` (`82.6 tok/s`) | `1052` (**`131.7 tok/s`**) | Inactive | **`+59.4%`** |
| `2749` (`81.3 tok/s`) | `2654` (**`127.6 tok/s`**) | Active (Top-2048) | **`+56.9%`** |
| `3271` (`81.0 tok/s`) | `3206` (**`130.9 tok/s`**) | Active (Top-2048) | **`+61.6%`** |

### Workload Decode Matrix (`tg=128` unless noted)

`--batch 256`, default `--mtp-depth 2`, `--lookup-max 4` when lookup is active.

| Workload | Configuration | Baseline (`tok/s`) | After (`tok/s`) | Gain | Accept Rate / Mean Len | Draft / Verify / Commit (`ms`) |
| :--- | :--- | ---: | ---: | ---: | :--- | :--- |
| Technical Prose (`--thinking 0`) | `--mtp 0 --temp 0` | `12.51` | **`13.53`** | `+8.2%` | — | `—` |
| Technical Prose (`--thinking 0`) | `--mtp 1 --no-prompt-lookup --temp 0` | `10.95–11.80` | **`14.68`** | `+24.4–34.1%` | `59.2%` / `1.54` (`45/76`) | `5.04 / 97.22 / 1.98` |
| Technical Prose (`--thinking 0`) | `--mtp 1 --temp 0` (`lookup-max 4`) | `10.95` | **`15.22`** (`16.10` binary search) | `+39.0%` | `61.4%` / `1.73` | `4.58 / 105.90 / 2.26` |
| Technical Prose (`--temp 0.7`) | `--mtp 0 --temp 0.7` | `6.48` | **`13.12`** | **`+102.5%` (`2.02x`)** | — | `—` |
| Technical Prose (`--temp 0.7`) | `--mtp 1 --temp 0.7` | `—` | **`15.59`** | **`+140.6%` vs `6.48`** | `66.3%` / `1.86` | `4.82 / 108.07 / 5.15` |
| Math Proof (`--thinking 1`) | `--mtp 0 --temp 0` | `12.73` | **`13.53`** | `+6.3%` | — | `—` |
| Math Proof (`--thinking 1`) | `--mtp 1 --temp 0` | `12.02` | **`18.73`** | **`+55.8%`** (`+47.1%` vs `12.73`) | `77.9%` / `2.37` (`lookup=24/28, mtp=50/67`) | `5.78 / 116.86 / 2.90` |
| C# `.NET 10` Code (`--thinking 0`) | `--mtp 0 --temp 0` | `12.31` | **`13.41`** | `+8.9%` | — | `—` |
| C# `.NET 10` Code (`--thinking 0`) | `--mtp 1 --no-prompt-lookup --temp 0` | `9.60` | **`15.69`** | **`+63.4%`** | `63.3%` / `1.81` (`57/90`) | `6.56 / 106.53 / 2.52` |
| C# `.NET 10` Code (`--thinking 0`) | `--mtp 1 --temp 0` | `10.34` | **`15.64`** | **`+51.3%`** | `65.5%` / `1.81` (`57/87`) | `6.39 / 107.01 / 2.57` |
| Long Context `~3.2k` (`tg=64`) | `--mtp 0 --temp 0` (`3206` tok, Indexer ON) | `10.89` (`3271`, `tg=14`) | **`13.21`** | **`+21.3%`** | — | `—` |
| Long Context `~3.2k` (`tg=64`) | `--mtp 1 --temp 0` (`3206` tok, Indexer ON) | `—` | **`15.68`** | **`+44.0%` vs `10.89`** | `68.2%` / `1.88` (`30/44`) | `6.79 / 108.80 / 2.53` |
| `.NET 10` C# P/Invoke (`tg=64`) | `Mistral5StrixNativeModel` (`useMtp=False`) | `12.24` (`tg35`, `pp45.8`) | **`13.63`** (`pp89.7`) | `+11.4%` decode / `+95.9%` prefill | — | `—` |
| `.NET 10` C# P/Invoke (`tg=64`) | `Mistral5StrixNativeModel` (`useMtp=True`) | `—` | **`14.27`** (`pp60.5`) | `+16.6%` vs `12.24` | `56.5%` / `1.68` (`38` rounds) | — |

## Remaining Operational Trade-Offs

- Sustaining 95B compute across consecutive benchmarks introduces ~5–6% laptop APU boost variance on single-token decode (`13.47–14.32 tok/s` across `--mtp 0` runs on `P1`), whereas speculative `--mtp 1` (`14.68–18.73 tok/s`) now consistently outpaces `--mtp 0` on every tested workload because confidence gating avoids wasted `B=3` MoE passes when `blk.40` is uncertain.
- For sparse long context (`> 2048` tokens), `nemochonk_mqa.comp` Mode 2 still uses atomic tie-break slot fills across equal histogram tie scores, though dense `pos <= 2048` execution is deterministic end-to-end.
