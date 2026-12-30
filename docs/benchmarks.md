# Glacier.Engine Benchmarks

All hardware measurements below were recorded on a single 64 GiB **[GMKtec NucBox EVO-X1](https://www.gmktec.com)** (AMD Ryzen AI 9 HX 370 12C/24T Zen 5, Radeon 890M 16 CU RDNA 3.5 `gfx1150`, XDNA 2 NPU, 64 GiB LPDDR5X-7500 UMA, Fedora 45), paired against `llama.cpp` (Vulkan RADV) on the same hardware and model family.

---

## 1. Strix Point Hardware Bus Shootout

| Backend / Bus Path | Measured UMA Read BW | 400-Dispatch Submit Latency | Key Finding |
| :--- | ---: | ---: | :--- |
| **Vulkan 1.4 RADV (`gfx1150`)** | **111.4 GB/s** | **344 us** | Zero GTT cliff across full unified memory; fastest dispatch and clean 2 MiB huge-page arenas. |
| ROCm 7.2 HIP (`gfx1150`) | 108.0 GB/s | 690 us | 2x higher dispatch latency on small MoE/GDN kernels; higher kernel launch overhead. |
| Zen 5 CPU AVX-512 (24T) | ~92 GB/s | — | Useful for L3-resident scalar/embedding/shortlist work, but shares the same LPDDR5X memory controller. |
| Concurrent CPU + iGPU + XDNA 2 NPU | ~112 GB/s aggregate | — | **Shared-bus wall:** running CPU or NPU GEMMs concurrently with the 890M splits the same ~112 GB/s LPDDR5X bus instead of adding bandwidth. |

---

## 2. Quantized Profiles vs. `llama.cpp`

| Engine & Quant Profile | Model Size | Cold Load | Plain Decode (`tg128`) | Hybrid MTP + Lookup | Prefill (`pp`) | V2 Coding Suite | V3 Gauntlet | Turn-2 Cached TTFT |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `llama.cpp` (`UD-Q4_K_XL`, stock) | 22.9 GiB | ~12.0 s | 18.6 tok/s | 25.9 tok/s *(MTP)* | 363–429 tok/s | 150 / 200 | 105 / 180 | 0.56 s |
| `Glacier.Engine` (`UD-Q4_K_XL`, Tier 1) | 22.9 GiB | 3.00 s | 25.8–26.5 tok/s | 35.2–40.0 *(MTP)* / **71.9** *(lookup)* | 429–514 tok/s | **163 / 200 (+13)** | **135 / 180 (+30)** | **0.27 s** |
| **`Glacier.Engine` (`Strix-Q4K-Hadamard`)** *(daily driver)* | **19.27 GiB** | **2.75 s** | **32.66 tok/s (+76%)** | **34.4–51.3** *(V2)* / **48.5–60.6** *(C# edit)* / **77.7–82.9** *(lookup)* | **458–474 tok/s** | **164 / 200 (+14)** | **105 / 180** *(255.9s, -18.2% wall)* | **0.19–0.25 s** |
| `Glacier.Engine` (`Strix-Q3K-Hadamard`) | 15.29 GiB | 1.76 s | **33.10 tok/s (+78%)** | **38.0–43.8 tok/s** *(MTP)* | 432 tok/s | 149 / 200 | 120 / 180 | 0.22 s |

Profile composition:
- **`Strix-Q4K-Hadamard` (`19.27 GiB`, recommended):** 256-slice `imatrix` `Q4_K` routed MoE experts, `Q5_K` on edge layers (`blk.0`, `blk.39`), QSA projections, Hyper-Connections, shared experts, and `blk.40` MTP, `Q6_K` `lm_head`, `F16` `ple_conv1d`, zero `Q3_K` tensors, and `H_2048` Walsh-Hadamard rotation on Attn/GDN inputs (`strix.hadamard_attn=true`). Companion GGUF pack: [`spuriousbugfix/Qwen4-35B-A3B-Glacier-Strix-GGUF`](https://huggingface.co/spuriousbugfix/Qwen4-35B-A3B-Glacier-Strix-GGUF).
- **`Strix-Q3K-Hadamard` (`15.29 GiB`, max speed):** 256-slice `imatrix` `Q3_K` routed MoE experts + `H_2048` Attn/GDN inputs. Fastest raw token rate (`33.1` plain / `43.8` peak MTP) with modest coding-accuracy trade-off relative to `Strix-Q4K-Hadamard` and `UD-Q4_K_XL`.

---

## 3. Per-Batch 40-Layer GPU Kernel Speedup & End-to-End Suites

Measured via `vkCmdWriteTimestamp` across all 40 trunk layers on the Radeon 890M (Fused-Q8 MoE `MODE 6/7` + LDS TreeWY + Small-B Guarded FP16 WMMA for `B >= 6`) on `Strix-Q4K-Hadamard`:

| Batch `B` | Prior 40L GPU Time | Optimized 40L GPU Time | Speedup | Speculative Role |
| :--- | ---: | ---: | ---: | :--- |
| `B=1` | 27.78 ms | **23.71 ms** | **1.17x** (`-4.07 ms`) | Plain single-token decode |
| `B=3` | 42.14 ms | **35.69 ms** | **1.18x** (`-6.45 ms`) | Embedded `blk.40` MTP depth-2 |
| `B=5` | 59.12 ms | **49.18 ms** | **1.20x** (`-9.94 ms`) | Embedded `blk.40` MTP depth-4 / Lookup-4 probe |
| `B=6` | 69.21 ms | **55.60 ms** | **1.24x** (`-13.61 ms`) | Prompt-Lookup-5 (Small-B WMMA active) |
| `B=8` | 82.22 ms | **64.46 ms** | **1.28x** (`-17.76 ms`) | Prompt-Lookup-7 (`82.86 tok/s` synthetic, `0.0 ms` draft) |

Real-world verification on `Strix-Q4K-Hadamard` (`strix-serve --mtp 1 --mtp-adaptive --prompt-lookup --lookup-max 6`):
- **`eval_grand_suite_v2.py` (`200-pt` native tool suite):** **`164/200`** (`25/30`, `+14` pts over `llama.cpp`), **`34.4 tok/s`** avg (peak **`51.3 tok/s`**), **`337.6 tok/s`** prefill (`+33.2%` over `llama.cpp`).
- **`eval_v3_weakness_gauntlet.py` (`180-pt`):** **`105/180`**, **`33.7 tok/s`** avg (peak **`42.8 tok/s`** on cached Turn-2 tool repair with `91.7%` lookup acceptance), **`359.5 tok/s`** prefill, **`255.9 s`** wall (`-18.2%` vs `llama.cpp`'s `312.8 s`).
- **`qwen4_agentic_sweep.py` (6-tier up to `10.2K` tok):** **`6/6 PASS`**, **`45.1 tok/s`** Test 1, **`0.25 s` TTFT / `37.6 tok/s`** Test 5 cached.
- **Realistic C# file refactoring (`384` gen tok):** `31.4 tok/s` plain -> `35.3 tok/s` MTP-only -> **`48.5–60.6 tok/s`** Hybrid-6 (`78–91%` lookup accept rate, zero prose false positives).

Verified `UD-Q4_K_XL` live EVO-X1 suite (`--ctx 131072 --batch 512 --kv int8 --mtp 1 --mtp-adaptive --prompt-lookup --lookup-max 6`, `effort=off`):
- **CRT-fixed V3 Weakness Gauntlet (`180-pt`):** **`135/180`** (`9/12`, `+30` pts over `Strix-Q4K-Hadamard`), **`33.0 tok/s`** avg `tg`, **`378.4 tok/s`** `pp`, **`231.5 s`** wall (`100%` on Long-Context, C# Systems, SQL, and Agent).
- **44-Item 6-Axis Extended Limits Suite:** **`39/44` (`88.64%`)** standalone in fast `effort=off` mode (**`8/8`** `long_horizon` up to `21.9K` actual prompt tokens, **`10/10`** `sycophancy`, **`6/6`** `agentic_root_cause`, **`7/7`** balanced controls, `425.0 pp / 30.7 tg tok/s`).
- **Paired with `Glacier.MemEx.Gateway --enable-symbolic-verifier` (Pattern B+ fail-open post-hoc Python verifier, `tools=[]` across all turns):** **`43/44` (`97.73%`)** strict (`+4 W->R` fixing all 4 symbolic failures, **`0` `R->W`**, **`7/7`** controls, Brier **`0.0202`** [`-78.1%`], ECE-5 **`0.0039`** [`-95.4%`], **`100%`** live Turn-1 KV prefix reuse, `+15.64%` amortized wall), plus **`150/180`** on V3 (`v3_quant_exact_mod_math` fixed).

---

## 4. `2026-12-09` R&D Integrated Suite (`Strix-T2A-Outlier24`)

Integrated BEFORE (`63c10b5`) vs AFTER (`6e9ea21`, default ON with zero env overrides: `HybridDrafterRouter`, `CN=16` GDN prefill, concurrent shared-expert overlap, two-stage chunk-extrema greedy LM head; `--ctx 32768 --kv int8 --hadamard` + Engram FP8 + Shortlist 16K + Dec7-Q4_K + DFlash2-Q8 `d=5` + `--mtp-adaptive`):

| Benchmark | BEFORE | AFTER | Delta |
| :--- | ---: | ---: | :---: |
| `strix-bench` `pp512` / `pp2048` / `pp8192` / `pp16384` (median-of-3) | `435.0` / `384.2` / `348.1` / `339.4` | **`446.7` / `431.9` / `411.0` / `396.7` tok/s** | **`+2.7%` / `+12.4%` / `+18.1%` / `+16.9%`** |
| `strix-bench` plain decode (`tg128`, no spec) | `31.01 tok/s` | **`33.21 tok/s`** | **`+7.1%`** |
| `strix-bench --bench` (`pp715` / `tg128`, `pp2608` / `tg128`) | `399.1 / 62.81`, `387.9 / 60.77` | **`463.5 / 73.17`**, **`461.9 / 70.42`** | **`+16.5%` / `+15.9%` tg** |
| `strix-serve` `prose_T0` / `prose_T07` | `26.1` / `24.3 tok/s` | **`28.65` / `29.02 tok/s`** | **`+9.8%` / `+19.4%`** |
| `strix-serve` `code_T0` / `code_T07` | `28.2` / `26.2 tok/s` | **`30.30` / `28.67 tok/s`** | **`+7.4%` / `+9.4%`** |
| `strix-serve` `ctx16k_T0` / `ctx16k_T07` | `24.9` / `21.6 tok/s` | **`29.06` / `28.85 tok/s`** | **`+16.7%` / `+33.6%`** |
| `qwen4_agentic_sweep.py` (6-tier) | `6/6 PASS` (`34.2` Turn-2) | **`6/6 PASS`** (`40.5` Turn-2, `51.4` BugFix) | **`+18.4%` Turn-2** |
| `kl_quality_gate.py` & `16K/32K` 3-Needle | Baseline | **`100.00%` tm PASS**, **`3/3` needles** (`25K`/`32K`) | Exact parity |

### `StrixSpinPool` CPU Pool Microbenchmarks (WSL Ubuntu Zen 5, Ryzen AI 9 HX 370)

Replacing `libgomp` with `StrixSpinPool` cut interleaved `ple(4T) -> shortlist(12T) -> csv_svd(4T)` from `35.99 ms` (both default and `OMP_WAIT_POLICY=ACTIVE`) to **`0.70–0.93 ms`** (**`39x–51x`** faster), while `ple_gather` p99 dropped `8.0 -> 0.7 us`, `shortlist_lmhead` p95 `342.7 -> 297.5 us`, and `csv_svd_select` p95 `576.7 -> 491.3 us` at `0.0e+00` bit parity and `0%` idle CPU.

---

## 5. Long-Context Scaling (`128K`–`256K`) & Multi-Slot Prefix Cache

Because 30 of Qwen4's 40 layers are fixed-state Gated DeltaNet recurrences and the remaining 10 QSA layers attend to at most 2,051 Lightning-Indexer-selected KV cells regardless of prompt length, decode throughput stays flat from `32K` past `100K` context.

Live production telemetry (`--ctx 131072`, `Strix-Q4K-Hadamard`, concurrent with `Glacier.MemEx.Gateway` and XDNA 2 NPU `flm serve`):
- **Sustained `99K–111K` Context Throughput:** **`41.0–55.2 tok/s`** decode and **`187–251 ms` TTFT** (`99.9%–100.0%` prefix cache hits, **`4.01M` total cached tokens** across a live multi-turn agentic session) — zero context-length decode cliff from `32K -> 111K`, with **`18 GiB` host RAM still free**.
- **Live Production Cross-Session GPU KV Restores:** **`10.41 ms`** for `385 MiB` (`13K` tokens) after idle sleep consolidation dreaming, and **`18.40–20.55 ms`** for `832–963 MiB` (`31K–36K` tokens) after background side-requests.

### Controlled 5-Request Interleaved Parity Proof (`--ctx 65536`, `qsa_active=1`, `temperature=0.0`)

| Request | Prompt Tokens | Cache Hit | GPU Restore Time | Server TTFT | Client E2E TTFT | Parity vs Clean Baseline |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| `req#1` Session A Turn 1 (cold) | 6,136 | 0 (0.0%) | — | 16,429 ms | 16,484 ms | Exact match |
| `req#2` Unrelated Side-Request B (wipes live KV) | 3,007 | 0 (0.0%) | — | 7,746 ms | 7,807 ms | — |
| `req#3` Session A Turn 2 (post-3K wipe) | 6,198 | **6,159 (99.4%)** | **4.72 ms** (216.1 MiB) | **277 ms** | 283 ms (base 258 ms) | **100% token-exact** |
| `req#4` Longer Side-Request C (7.5K > Session A) | 7,499 | 0 (0.0%) | — | 20,101 ms | 20,109 ms | — |
| `req#5` Session A Turn 3 (post-7.5K wipe) | 6,266 | **6,236 (99.5%)** | **4.97 ms** (218.0 MiB) | **237 ms** | 244 ms (base 232 ms) | **100% token-exact** |

UMA memory headroom after populating all 4 slots at 64K context: **31 GiB available**. Near-tail / previous-message-boundary prefix checkpointing lifts turn-edit prefix hits to **`99.6%`** (`7,764 / 7,794` tokens; **`12.8x`** live `strix-serve` TTFT speedup, `2,257 -> 176.5 ms`).

### Verified 3-Needle (`[A=1 B=1 G=1]`) Long-Context Runs (`46 GiB` allocatable UMA, `T2Safe-Colab`, `--batch 512`)

| Context & KV Mode | Prompt Tokens | Total UMA | State Arena | Prefill (`pp`) | Decode (`tg`) | 3-Needle Pass |
| :--- | ---: | ---: | ---: | ---: | ---: | :---: |
| `32K` (`fp16`) | 33,013 | 20.50 GiB | — | **436.3 tok/s** (`75.7 s`) | 33.34 tok/s | **3 / 3** |
| `32K` (`int8`) | 33,013 | **20.25 GiB** | — | 419.7 tok/s (`78.7 s`) | **35.63 tok/s** | **3 / 3** |
| `128K` (`fp16`) | 131,344 | 25.00 GiB | 5.75 GiB | **341.8 tok/s** (`384.3 s`) | **30.99 tok/s** | **3 / 3** |
| `128K` (`int8`) | 131,344 | **21.75 GiB** | **2.50 GiB (-3.25 GiB)** | 334.1 tok/s (`393.2 s`) | 28.47 tok/s | **3 / 3** |
| `256K` (`int8`) | 262,376 | **25.25 GiB** | **6.00 GiB** | 259.2 tok/s (`1,012.3 s`) | **25.35 tok/s** | **3 / 3** |

---

## 6. Agentic Coding & Multi-Node Fleet Verification

### OpenCode + `Glacier.MemEx.Gateway` Multi-File C# / .NET 10 Builds

| Run | Stack State | Total Wall Time | Decode Speed | Prefix Cache Hit | Warm TTFT | Outcome |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| `ConsoleApp02` | Early `UD-Q4_K_XL` + baseline prompts | 386.7 s (`6m 26s`) | ~26 tok/s | ~85% | ~450 ms | Build & pass |
| `ConsoleApp05` | `Strix-Q4K-Hadamard` + MemEx v1 (hit 179s side-request cache wipe) | 377.4 s (`6m 17s`) | 31–33 tok/s | 91% (wiped on side-req) | 220 ms (179s on wipe) | Build & pass |
| **`ConsoleApp06`** | **`Strix-Q4K-Hadamard` + 4-Slot GPU KV Backup + MemEx v2 (utility/domain gated)** | **197.7 s (`3m 17s`)** | **32.3–34.8 tok/s** | **98.88%** | **186–224 ms** | **Build & pass, 28/28 recall follow-through, tool errors 3 -> 1** |

### 4-Node Fleet & Disk Prefix Cache (`bench_fleet.py`, Dec 10)

- **Fleet Health & Wire Compression:** `4/4` healthy peers over `strixs` (`X25519+ML-KEM-768+ChaCha20-Poly1305`), `24.42%` aggregate wire savings, SSE dispatch `4/4 OK` (`1.36x` speedup, `1.26x` Neuralese shorthand compression).
- **Throughput Across Fleet Profiles:** `code_spsc 46.1 tok/s`, `rare_python_ctypes 47.1 tok/s`, `prose 36.9 tok/s`, `cross_turn_a 60.1 tok/s`, and `cross_turn_b_lookup 40.3 tok/s`.
- **Persistent `--cache-disk` Checkpoints:** `1,648` tokens restored in `71.9 ms` warm hit (vs `3,321.6 ms` cold miss).

---

## 7. Gemma 4 Cross-Platform Fleet Benchmarks (`v0.2.0`, `2026-12-22`)

Real-weight parity and throughput across **EVO-X1** (Radeon 890M Vulkan 1.4 RADV) and **Apple M6 Mac Mini** (`32 GiB` UMA, Metal 4, 15/15 `.metal` shaders). Greedy outputs match **100% verbatim** across Vulkan, Metal 4, and the `llama-completion` oracle (`48/48` on E2B & 31B).

| Model & Configuration | Host / Backend | Load | Prefill (`pp`) | Decode (`tg`) | Notes |
| :--- | :--- | ---: | ---: | ---: | :--- |
| **`gemma-4-E2B-it-Q4_K_M` + `mmproj-F16`** (`PLE=DIRECT`) | **Apple M6 / Metal 4** | `1.11 s` | **`75.9 tok/s`** | **`47.57 tok/s`** | 48/48 verbatim `llama.cpp`; Vision `16L` + Audio `12L` loaded |
| **`gemma-4-E2B-it-Q4_K_M` + `mmproj-F16`** (`PLE=DIRECT`) | EVO-X1 / Vulkan | `0.35 s` | `7.7 tok/s` | `6.13 tok/s` | 48/48 verbatim `llama.cpp`; Vision `l1=1920.54`, Audio `l1=13100.35` |
| **`gemma-4-26B-A4B-it-UD-Q4_K_M`** (`MTP=OFF`, prime) | EVO-X1 / Vulkan | `1.63 s` | `5.2–20.2 tok/s` | `9.67–15.22 tok/s` | Baseline (`--no-prompt-lookup`, cold→warm) |
| **`gemma-4-26B-A4B` + `mtp_v3` `depth=1, sl=16384`** | EVO-X1 / Vulkan | `0.82 s` | `19.9 tok/s` | **`14.29–17.40 tok/s`** | **`70.3%` accept** (`mean=0.70`), `+14.3%` vs warm baseline (`+35.4%` vs `sl=0`) |
| **`gemma-4-26B-A4B` + `mtp_v3` `depth=2, sl=16384`** | EVO-X1 / Vulkan | `0.74 s` | `19.8 tok/s` | `13.31–15.83 tok/s` | `50.0%` accept (`mean=1.00`), 100% verbatim greedy match |
| **`gemma-4-26B-A4B` (`--prompt-lookup`, `merge_sort` echo)** | EVO-X1 / Vulkan | `0.61 s` | `37.3 tok/s` | **`27.88–32.94 tok/s`** | `pp183/pp131`, `2.59x` speedup on code echo |
| **`gemma-4-26B-A4B-it-UD-Q4_K_M`** (auto pool, prime) | **Apple M6 / Metal 4** | `0.40 s` | `10.1 tok/s` | **`11.44 tok/s`** | Verbatim match to EVO-X1 |
| **`gemma-4-26B-A4B` + `mtp_v3` `depth=2, sl=16384`** | **Apple M6 / Metal 4** | `1.82–2.37 s` | `4.4–4.8 tok/s` | `8.48–14.21 tok/s` | `50.0%` accept (`mean=1.00`), verbatim match |
| **`gemma-4-26B-A4B` (`--prompt-lookup`, `merge_sort` echo)** | **Apple M6 / Metal 4** | `0.88 s` | `14.5 tok/s` | **`29.73 tok/s`** | `pp183, gen=80` verbatim echo |
| **`gemma-4-26B-A4B` (Tier 0/1/2 + `.gmoe.profile` warm)** | **Apple M6 / Metal 4** | `0.60 s` | **`17.5 tok/s`** | **`15.23 tok/s`** | `--vram-expert-mb 2048 --arena-mb 4096` (`+78%` vs cold `8.57`) |
| **`gemma-4-31B-it-UD-Q4_K_XL`** (quantum) | EVO-X1 / Vulkan | `8.84 s` | `6.5 tok/s` | `2.91 tok/s` | 48/48 verbatim `llama.cpp`; 4-layer CB flush avoids TDR |

### Live `strix-serve` Multimodal HTTP Verification (`v0.2.0`, `abi_version=3`)
- `GET /health` -> `200 {"status":"ok","version":"0.2.0","abi_version":3}` on both EVO-X1 (`Vulkan`) and Apple M6 (`Metal`), banner reporting `PLE=DIRECT, Vision=ON, Audio=ON`.
- `POST /v1/chat/completions` with `image_url` (`data:image/ppm;base64,...`): **200** (`prompt_tok=20`, identical response prefix on EVO-X1 & M6).
- `POST /v1/chat/completions` with `input_audio` (`wav` 16-bit PCM mono 16 kHz): **200** (`prompt_tok=24` on EVO-X1 & M6).
- `POST /v1/chat/completions` with `input_audio` (`f32_mel` `16x128`): **200** (`prompt_tok=22`, EVO-X1).
- `POST /v1/chat/completions` (`stream: true` SSE with `image_url` PPM): **200** (`19` SSE chunks on both EVO-X1 & M6).

---

## 8. Phase 5 Stacked Gauntlet-70 v2.0 Records (`2026-12-29`, `PR #125–#129`)

All runs used `seed=202612`, `ctx=32768`, and live Roslyn C#, DXC `cs_6_6`, Node.js, and Python subprocess verifiers.

| Host / Hardware | Model & Stack | Score | Rubric | `tok_wt_pp` | `tok_wt_tg` (`probe_tg`) | Wall Time | Key Gain |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **EVO-X1** (Radeon 890M, 64 GiB UMA) | `Qwen4-35B-A3B` `STRIXE2 M1B + MiLo Q4_0 EoRA` + `DFlash-2` + `INT8 KV` | **`61 / 70` (`87.14%`)** | **`0.8926`** | `444.33 t/s` | `51.69 t/s` (`53.95`) | `872.0 s` | `MedianKL 0.1131 -> 0.0562` (`2.01×`); `-9.5%` wall |
| **Apple M6** (Metal 4, 32 GiB UMA) | `Gemma 4 26B-A4B Q4_0` + `F16 MTP` + `--kv k8v3` (`Sparse-V`) | **`59 / 70` (`84.29%`)** | **`0.8905`** | `703.93 t/s` | `76.55 t/s` (`107.86`) | `674.7 s` | `317.0 MiB` KV (`-97.7%` vs F32, `-551 MiB` wired UMA) |
| **RTX 3060 12 GB** (Vulkan) | `Qwen4-35B-A3B` `CaDDTree` + `M1B` + `MiLo Q4_0 EoRA` + `INT8 KV` | **`56 / 70` (`80.00%`)** | **`0.8533`** | `481.79 t/s` | `60.67 t/s` (`124.8`) | `795.7 s` | `df_acc 67.85%` (`+9.9 pp`, `1,001` `N*=1` bailouts); `11,078 MiB` peak |

---

## 9. Unified `DenseGqaRunner` Real-Weight Oracles & Phase 6 Roofline (`PR #135`, `#137`, `#141`)

All models passed the upstream `llama-server` parity gate (`temp=0`, `seed=42`, `64` tokens across `coding`, `math_reasoning`, `structured_json`; gate: exact `64/64` or `MeanKL < 0.005` & `Top-1 >= 98%`).

### Vulkan (RADV Strix Halo `111 GB/s` & RTX 3060 `360 GB/s`)

| Model (Arch) | Host / KV | Oracle (`coding` / `math` / `json`) | `tg128` BEFORE (`87d71e7`) | **`tg128` AFTER (`5a3d855`)** | Peak BW % | `pp512` / Suffix `tg_edit` |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| `Glacier-Architect-Coder-14B` (`qwen2`) | RTX 3060 / `INT8` (`396 MiB`) | `top1=100%` `KL=0.00033` / `64/64` / `64/64` | `21.43 t/s` (`182.6 GB/s`) | **`32.90 t/s` (`280.3 GB/s`, `+53.5%`)** | **`77.9%`** | `279.2 t/s` / `31.16 t/s` (`30.18` FP16) |
| `Devstral-Small-2-24B` (`mistral3`) | EVO-X1 / `FP16` (`640 MiB`) | `64/64` / `64/64` / `41/42` (`top1=100%`) | `6.71 t/s` (`96.2 GB/s`) | **`6.86 t/s` (`98.4 GB/s`, `+2.2%`)** | **`88.6%`** | `139.2 t/s` / `15.26 t/s` (`2.28×`) |
| `Devstral-Small-2-24B` (`mistral3`) | EVO-X1 / `INT8` (`330 MiB`, `-48.4%`) | `64/64` / `64/64` / `top1=100%` | `6.74 t/s` (`96.7 GB/s`) | **`6.89 t/s` (`98.8 GB/s`, `+2.2%`)** | **`89.0%`** | `132.7 t/s` |
| `Muse-Glimmer-1.5-30B` (`muse-glimmer`) | EVO-X1 / `FP16` (`130 MiB`) | `64/64` / `64/64` / `34/64` (`top1=100%`) | `5.15 t/s` (`llama-server`) | **`6.10 t/s` (`+18.4%`)** | — | `93.1–121.5 t/s` |
| `Olmo-3.1-32B-Think` (`olmo2`) | EVO-X1 / `FP16` (`1024 MiB`) | **`64/64` / `64/64` / `64/64` (`192/192`)** | — | Direct-FP32 `B=1` exact | — | Dual-Plane DP4A dropped (`1.06× < 1.25×`) |

### Apple M6 Metal 4 (`133.75 GB/s` peak UMA, `PR #137` `87d71e7`)

| Model (Arch) | KV Mode (`MiB`) | Oracle (`coding` / `math` / `json`) | `tg128` (eff GB/s, % UMA) | `pp512` / `pp2048` |
| :--- | :--- | :--- | :---: | :---: |
| `Muse-Glimmer-1.5-30B` (`muse-glimmer`) | `FP16` (`130.0`) | **`64/64` / `64/64` / `64/64` (`192/192`)** | **`7.95 t/s`** (`124.8 GB/s`, **`93.3%`**) | `262.3` / `259.0 t/s` |
| `Muse-Glimmer-1.5-30B` (`muse-glimmer`) | `K8V3` (`49.8`, `-61.7%`) | `46/64` (`100%`) / `33/64` (`100%`) / `34/64` (`98%`) | **`8.09 t/s`** (`126.9 GB/s`, **`94.9%`**) | `257.8` / `257.5 t/s` |
| `Olmo-3.1-32B-Think` (`olmo2`) | `FP16` (`1024.0`) | **`64/64` / `64/64` / `64/64` (`192/192`)** | **`6.70 t/s`** (`130.5 GB/s`, **`97.6%`**) | `210.9` / `209.1 t/s` |
| `Devstral-Small-2-24B` (`mistral3`) | `FP16` (`640.0`) | `64/64` / `64/64` / `42/42` text-exact | **`9.13 t/s`** (`130.9 GB/s`, **`97.8%`**) | `301.8` / `295.7 t/s` |

On Apple M6 (`32 GiB` UMA), `PR #143` (`c59223a`) adds `F_NOCACHE` + `MADV_SEQUENTIAL` + periodic `MADV_DONTNEED` eviction when staging external/USB GGUFs (`Devstral-Small-2-24B` `14.3 GB` off USB T7: `90% -> 42% -> 90%` free RAM, **`+0.00 MB` swap**).

---

## 10. Pillar 23 Lazy-Load Fleet & Verifier-Gated Collective v2 (`2026-12-30`)

- **Fleet Supervision (`strix-link-proxy`, `StrixLink-PQ v1`, `max_loaded=1`, `idle_unload=300s`):** `0 MB` idle VRAM across all 4 hosts (`evo-200`, `beast-108`, `apple-m6`, `a7-177`); POSIX `SIGTERM` shutdown cut `184s -> 4.5s` (`PR #133`).
- **Hard-10 Collective Mind v2 (`seed=202612`, live `Glacier.EvaluationHarness.exe`):**

| Configuration | Pass / 10 | Continuous Rubric | Notes |
| :--- | :---: | :---: | :--- |
| **`Session 4 Verified-4Fam`** (verifier-gated) | **`8 / 10` (`80.0%`)** | **`0.8150`** | `8/9` (`88.9%`) verifiable tasks; `7` Wave-1A short-circuits; `0/4 -> 1.00` emergent Roslyn win on `CS_02_SPSC_RING` |
| `Session 3 Collective-3Fam` (text arbiter) | `5 / 10` (`50.0%`) | `0.6567` | `+38.3%` rubric vs strongest constituent; `0/3 -> 1.00` on `RSN2_H4` & `CS_03` |
| `Solo Muse-Glimmer-30B` | `5 / 10` (`50.0%`) | `0.5550` | Solved universal `0/3` failure `PY_02_PREFIX_TRIE` |
| `Solo Gemma4-26B` / `Solo Qwen4-35B` | `4 / 10` / `1 / 10` | `0.4900` / `0.3133` | — |
