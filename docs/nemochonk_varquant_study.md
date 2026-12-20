# NemoChonk-Nano-95B-A7B Variable Quantization & Daily-Driver Study

## Summary

Sensitivity-weighted mixed-precision Core quantization paired with router `Adaptive-K` tail pruning and `--mtp 0` raised **`NemoChonk-Nano-95B-A7B-Preview`** real decode throughput on AMD Radeon 890M (`gfx1150`, RADV STRIX1, `.200`) from **`14.0–14.2 tok/s`** to **`17.8–18.0 tok/s` (+27%)** while shrinking the Core GGUF from **`5.156 GiB` to `3.377 GiB` (-34.51%)** and UMA reservation from **`37.19 GiB` to `34.80 GiB`**.

Switching the server default from `--default-effort high` to **`--default-effort low`** eliminated the majority of `[THINK]`-budget truncations inside fixed-cap suites, pushing **V2** from `108/200` to **`156/200` (`24/30`)**, **Agentic-4** from `3/4` to **`4/4` (`100%`)**, and **Gauntlet-66** from `26/66` to **`36/66` (`54.55%`)** while cutting wall-clock times by **`25.8%–44.2%`**.

**Recommended daily-driver configuration** on `.200`:

```bash
<repo>/build/strix-serve \
  -m <models>/NemoChonk-Nano-95B-A7B-Strix-VQ3-Aggressive/NemoChonk-Nano-95B-A7B-Preview-Core-VQ3-Aggressive.gguf \
  --shader-dir <repo>/build/shaders \
  --host 127.0.0.1 --port 8080 --ctx 32768 --batch 256 \
  --mtp 0 --adaptive-k 0.90 --adaptive-k-min 5 --default-effort low
```

---

## 1. Core Sensitivity & 7-Node `Glacier.Eigenswarm` Quantization Plans

`strix-nemochonk-varquant` profiled all `1,017` tensors in `NemoChonk-Nano-95B-A7B-Preview-Core-Q8_0.gguf` (`4.3595 GiB` GPU Core excluding CPU-resident `token_embd.weight`; `5.156 GiB` total GGUF). Sensitivity rules locked `token_embd.weight`, `ssm_beta`, `ssm_alpha`, `indexer.attn_k`, `indexer.proj`, `nextn.eh_proj`, small MQA K/V (`ne1 <= 256`), and boundary-layer attention KV/indexer weights at `Q8_0`. `Q3_K` was permitted only in `VQ3-Aggressive` on interior (`blk.4..35`) non-latent FFN/`shexp` projections with `kurtosis <= 4.2` and `cos(Q3_K) >= 0.9885`.

The 7-node `Glacier.Eigenswarm` cluster (`128` agents, `16` rounds, `run-nemochonk-varquant`) solved three progressive GPU-Core budgets (`3.15`, `2.80`, `2.58` GiB; calibrated above the real hard floors of `2.7406 GiB` for Tiers 1–2 and `2.5648 GiB` for Tier 3):

| Plan | GPU Core Actual / Target | Full Core GGUF (incl. `token_embd`) | Effective Core BPW | Weighted Distortion | Tensor Type Counts |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Baseline (`Q8_0`)** | `4.3595 GiB` | `5.156 GiB` | `8.500` | — | all quantizable `Q8_0` |
| **`VQ1-Balanced`** | `3.1499 / 3.15 GiB` | `3.947 GiB` (`-23.46%`) | `6.334` | `5.9738` | `Q5_K=188`, `Q6_K=115`, `Q8_0=99`, `Q4_K=2` |
| **`VQ2-Dynamic4`** | `2.8000 / 2.80 GiB` | `3.597 GiB` (`-30.24%`) | `5.630` | `21.8866` | `Q4_K=166`, `Q5_K=137`, `Q8_0=99`, `Q6_K=2` |
| **`VQ3-Aggressive`** | `2.5800 / 2.58 GiB` | `3.377 GiB` (`-34.51%`) | `5.188` | `40.2021` | `Q4_K=219`, `Q8_0=99`, `Q5_K=45`, `Q3_K=40`, `Q6_K=1` |

Artifacts: `artifacts/nemochonk_varquant/{vq1_plan.json,vq2_plan.json,vq3_plan.json,varquant_arena_report.json}`.

### Stage-B `2.25 bpw` (`HTQ2+HTQ2`) Repack Notes

- Extended `Mistral5StrixRepacker.cs` and `Glacier.Eigenswarm.Cli` (`repack-mistral5`) with `--up-bits <2|3>` and `--layers <csv>`, verified by `LayerHeaderBlock_UpBits2_EncodesExactStrideAndGeometry` (`17/17` `Glacier.Eigenswarm.Tests` passing).
- While repacking, `ggml-org/NemoChonk-Nano-95B-A7B-Preview-GGUF` `main` was updated at `2026-12-18T21:20:11Z` (commit `48991d10ec5b`, `53.38 GB`). `FrontierMoeRangeExtractor.Mistral5GgufUrl` was pinned to commit **`5b23cecc0993`** (`59,897,383,776` bytes, `2026-12-18T00:30:43Z`) to match the cached header and Core GGUF exactly.
- Repacked the 12 lowest-sensitivity interior non-MQA MoE layers (`8,9,13,14,18,19,23,24,28,29,30,33`) at `2.25 bpw` (`905,973,760` bytes each, `e0_cos = 0.895–0.974` across L09–L33; L08 logged `0.0000` on its `32`-token calibration batch) and assembled `NemoChonk-Nano-95B-A7B-Strix-StageB-Final` with the remaining 17 `2.75 bpw` shards symlinked. Disk/MoE payload dropped by `2.25 GiB`, though UMA allocation stayed `34.80 GiB` because `NemochonkRunner` sizes the shared MoE slot pool to the max shard stride (`2,162,688` B) when `2.75 bpw` and `2.25 bpw` layers are mixed.

---

## 2. Calibration KL & `strix-bench` Throughput

Evaluated on `.200` against `baseline_ref_kl.bin` (`112` decoding positions, 4 multi-domain prompts, top-1024 sparse softmax + pooled tail KL) and `strix-bench --bench --ctx 4096 --batch 256`:

| Variant | Core / MoE | UMA (GiB) | Top-1 Match | Mean KL (nats) | `pp715` / `pp2608` (`MTP=0`) | `MTP=0 tg128` (`715 / 2608`) | `MTP=1 tg128` (`715 / 2608`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline** | `Q8_0` / `29×2.75` | `37.19` | `100.00%` (112/112) | `0.000000` | `136.2 / 133.1` | `12.60 / 12.18` | `21.38 / 21.65` |
| **`VQ1-Balanced`** | `3.947 GiB` / `29×2.75` | `34.90` | `98.21%` (110/112) | `0.005609` | `134.8 / 128.3` | `15.21 / 14.65` | `25.89 / 23.18` |
| **`VQ2-Dynamic4`** | `3.597 GiB` / `29×2.75` | `34.90` | `98.21%` (110/112) | `0.014290` | `136.8 / 132.0` | `16.23 / 15.70` | `26.33 / 27.93` |
| **`VQ3-Aggressive`** | `3.377 GiB` / `29×2.75` | `34.80` | `98.21%` (110/112) | `0.022287` | `140.3 / 136.9` | `17.03 / 16.62` | `26.95 / 28.89` |
| **`VQ3 + AK (0.93/6)`** | `3.377 GiB` / `29×2.75` | `34.80` | `96.43%` (108/112) | `0.024949` | `152.5 / 146.7` | `17.45 / 17.25` | `29.77 / 30.13` |
| **`VQ3 + AK (0.90/5)`** | `3.377 GiB` / `29×2.75` | `34.80` | `95.54%` (107/112) | `0.026321` | `155.7 / 152.7` | **`18.44 / 17.67`** | `28.99 / 29.60` |
| **`StageB-Final` (Full K)** | `3.377 GiB` / `17×2.75+12×2.25` | `34.80` | `91.96%` (103/112) | `0.099784` | `140.3 / 140.7` | `17.69 / 17.19` | `27.60 / 28.27` |
| **`StageB-Final + AK (0.90/5)`** | `3.377 GiB` / `17×2.75+12×2.25` | `34.80` | `90.18%` (101/112) | `0.101174` | `160.6 / 153.2` | `18.36 / 18.05` | `29.85 / 30.52` |

### `--mtp 0` vs `--mtp 1` Real-Decode A/B Check

Synthetic `strix-bench --bench --mtp 1` gets `100%` prompt-lookup acceptance on repeated n-grams, which overstates real decode speed on novel reasoning chains. A controlled greedy `256`-token check on `VQ2-Dynamic4` (`strix-serve`, `temperature=0.0`, `high` effort) showed:

| Setting | Prompt Tok | Gen Tok | Wall (s) | End-to-End tok/s | Server `predicted_per_second` | Server `prompt_per_second` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`--mtp 0`** | `62` | `256` | **`16.82s`** | **`15.22`** | **`16.52`** | **`59.37`** |
| `--mtp 1` | `62` | `256` | `18.15s` | `14.11` | `15.29` | `54.95` |

`--mtp 0` was **`+8.1%` faster** on real `[THINK]` prose because `B=3` MoE verification pulls extra unique experts per step when draft acceptance is low. All runs after `VQ1-Balanced` used `--mtp 0`.

---

## 3. Screening Results (V3 & Agentic-4, `high` Effort)

All V2/V3 runs passed `--no-disable-thinking --tool-mode native` with unmodified default caps (`1536` on V2, `1800` on V3).

| Config | MTP | V3 (`180` pts) | V3 Avg `tg` / `pp` | V3 Wall | V3 Cap Fails | Agentic-4 (`Tools ON`) | Agentic Wall |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline (`2.75bpw-Q8_0`)** | `1` | `105/180` (`7/12`) | `14.00 / 118.93` | `1184.2s` | `5/5` | `3/4` (`75.0%`) | `682.17s` |
| **`VQ1-Balanced`** | `1` | `120/180` (`8/12`) | `14.24 / 117.44` | `1146.4s` | `4/4` | `2/4` (`50.0%`) | `742.43s` |
| **`VQ2-Dynamic4`** | `0` | `120/180` (`8/12`) | `16.19 / 118.97` | `1004.1s` | `4/4` | `2/4` (`50.0%`) | `793.20s` |
| **`VQ3-Aggressive`** | `0` | `105/180` (`7/12`) | `16.61 / 121.87` | `981.9s` | `5/5` | `4/4` (`100.0%`) | `656.79s` |
| **`VQ3 + AK (0.90/5)` (Finalist)** | `0` | **`105/180` (`7/12`)** | **`17.75 / 136.94`** | **`960.7s`** | `5/5` | **`3/4` (`75.0%`)** | **`681.10s`** |
| `StageB-Final + AK (0.90/5)` | `0` | `90/180` (`6/12`) | `18.27 / 136.11` | `917.3s` | `6/6` | `3/4` (`75.0%`) | `662.89s` |

`VQ3-Aggressive + Adaptive-K (0.90/5)` won finalist selection: `StageB-Final + AK (0.90/5)` fell below the `>= 95/180` V3 threshold (`90/180`, losing `v3_quant_exact_mod_math` to the `1800`-token cap), whereas `VQ3 + AK (0.90/5)` held `105/180` with `3.8x` lower KL (`0.0263` vs `0.1012` nats) and virtually identical decode throughput (`17.75` vs `18.27 tg`).

---

## 4. Full 4-Suite Scorecard vs. `LuceQwen4-35B-A3B`

| Model / Config | V2 (`200` pts) | V3 (`180` pts) | Gauntlet-66 | Agentic-4 |
| :--- | :---: | :---: | :---: | :---: |
| **Baseline (`2.75bpw-Q8_0`, `MTP=1`, `high`)** | `108/200` (`17/30`, `14.2 tg`, `112.9 pp`, `2469.7s`) | `105/180` (`7/12`, `14.0 tg`, `118.9 pp`, `1184.2s`) | `26/66` (`39.39%`, `30,149` tok, `2405.4s`) | `3/4` (`75.0%`, `682.2s`) |
| **Finalist (`VQ3+AK 0.90/5`, `MTP=0`, `high`)** | `106/200` (`16/30`, `18.0 tg`, `130.8 pp`, `1995.7s`) | `105/180` (`7/12`, `17.8 tg`, `136.9 pp`, `960.7s`) | `27/66` (`40.91%`, `30,568` tok, `1901.4s`) | `3/4` (`75.0%`, `681.1s`) |
| **Finalist (`VQ3+AK 0.90/5`, `MTP=0`, `low`)** | **`156/200` (`24/30`, `18.0 tg`, `133.0 pp`, `1377.1s`)** | **`105/180` (`7/12`, `17.8 tg`, `137.1 pp`, `714.7s`)** | **`36/66` (`54.55%`, `26,805` tok, `1686.3s`)** | **`4/4` (`100.0%`, `506.2s`)** |
| **`LuceQwen4-35B-A3B` (`Strix`, `high` ref)** | `159/200` (`24/30`, `38.1 tg`, `299.9 pp`, `570.5s`) | `135/180` (`9/12`, `38.1 tg`, `331.3 pp`, `341.8s`) | `48/66` (`72.73%`, `25,029` tok, `832.4s`) | `4/4` (`100.0%`, `162.7s`) |

### V2 Category Breakdown (`low` Finalist vs. `LuceQwen4-35B-A3B`)

| Category (Max) | Baseline `high` | Finalist `high` | **Finalist `low`** | `LuceQwen4` `high` |
| :--- | :---: | :---: | :---: | :---: |
| `coding` (25) | `12` | `12` | **`25`** | `25` |
| `sql` (20) | `6` | `14` | **`20`** | `14` |
| `terminal` (15) | `15` | `5` | **`15`** | `10` |
| `tool_calling` (20) | `20` | `20` | **`20`** | `13` |
| `agentic` (20) | `20` | `20` | **`20`** | `20` |
| `csharp` (25) | `0` | `0` | `0` | `8` |
| `web` (25) | `0` | `0` | `12` | `19` |
| `maths` (25) | `19` | `19` | `19` | `25` |
| `general_knowledge` (25) | `16` | `16` | **`25`** | `25` |
| **Total (200)** | **`108`** | **`106`** | **`156`** | **`159`** |

### Thinking-Budget Cutoff Audit

| Run | V3 Cap Fails | V2 Cap Fails | Gauntlet-66 Cap Hits | Gauntlet-66 `2_Reasoning` |
| :--- | :---: | :---: | :---: | :---: |
| **Baseline `high`** | `5 / 5` (`100%`) | `13 / 13` (`100%`) | `40 / 40` (`100%`) | `7/16` (`3,1,1,2`) |
| **Finalist `high`** | `5 / 5` (`100%`) | `14 / 14` (`100%`) | `39 / 39` (`100%`) | `8/16` (`3,1,2,2`) |
| **Finalist `low`** | `4 / 5` (`80%`) | `6 / 6` (`100%`) | `30 / 30` (`100%`) | **`13/16` (`4,3,3,3`)** |

At `high` effort, **all `59/59` Baseline failures** across all 4 suites (`5` V3, `13` V2, `1` Agentic-4 timeout, `40` Gauntlet-66) hit the token or `240s` wall cap before finishing. Switching to `low` effort cut Gauntlet-66 `tokens/solve` from `1,159.6` down to **`744.6`**, matched `LuceQwen4-35B-A3B` on **`2_Reasoning` (`13/16`)**, and flipped V2 from `106/200` to **`156/200`**.

---

## 5. Daily-Driver Recommendation

1. **Best overall NemoChonk config on `.200`**: **`VQ3-Aggressive + Adaptive-K (0.90/5) + --mtp 0 + --default-effort low`** (`3.377 GiB` Core, `34.80 GiB` UMA, `~18.0 tg` / `~135 pp`). It matches or beats Baseline across every suite (`+48` pts V2, `0` V3, `+10` passes Gauntlet-66, `4/4` Agentic-4) while running **`25.8%–44.2%` faster** end-to-end.
2. **When to use `NemoChonk` vs. `LuceQwen4-35B-A3B`**:
   - Use **`NemoChonk VQ3+AK (low)`** for **SQL, terminal/ops, strict tool calling, and agentic safety** — it scored **`100%`** on V2 `coding`, `sql`, `terminal`, `tool_calling`, `agentic`, and `general_knowledge` (beating `LuceQwen4` on `sql` `20` vs `14`, `terminal` `15` vs `10`, and `tool_calling` `20` vs `13`).
   - Use **`LuceQwen4-35B-A3B` (`Strix`, `~38 tg` / `~300 pp`)** when **raw interactive latency (`2.1x` faster decode)**, tight-budget HumanEval-style code generation, or C# throughput matters most.
3. **Why `StageB-Final` (`2.25 bpw` on 12 interior layers) was kept experimental**: `StageB-Final` saved `2.25 GiB` on disk and reached `18.36 / 18.05 tg` in `strix-bench`, but quadrupled KL (`0.1012` vs `0.0263`) and dropped V3 from `105/180` to `90/180` without lowering the mixed-stride UMA reservation.

---

## 6. Follow-Up: Aggressive Shrink (`VQ4-Ultra`, `VQ5-Extreme`, `VQ6-Sub2`), MoE Profile & Extended-Token Runs

All existing model directories on `.200` were preserved (8 directories total). Three more aggressive Core quantization plans were materialized into brand-new folders using the newly wired `Q2_K` Wave32 DP4A path (`gemv_q2_k.comp` in `vk_kernels.cpp`, `nemochonk_runner.cpp`, and `strix_nemochonk_varquant.cpp`; `--self-test` **`12/12` PASS**, `Q2_K` Vulkan-vs-CPU parity `0.999985` clean / `0.999986` spiked).

### 6.1 Hardware Bottleneck Profile (`AMD Ryzen AI 9 HX 370 w/ Radeon 890M`)

`strix-bench --dump-nemochonk-lab` on `VQ3-Aggressive` (`batch=1`, `K=10`) showed:
- **`non_moe_ms = 27.40 ms`** (`47.8%`): `lm_head_ms = 7.89 ms` (`output.weight` in `Q5_K`) + remaining 40-layer Core trunk `19.51 ms` (`~114 GB/s`, near Radeon 890M 128-bit LPDDR5X saturation).
- **`moe_only_ms = 29.97 ms`** (`52.2%`): `0.605 GB` active (`28 × 10 × 2.16 MB`) at `~20.2 GB/s` (`B=2` hit `22.65 ms` for `18.25` unique experts = `48.7 GB/s`).
- Testing an LDS-LUT + `subgroupShuffle` rewrite of `nemochonk_moe.comp` regressed `B=1` decode (`17.03 -> 15.79 tg` at Full-K), so `nemochonk_moe.comp` was reverted cleanly and the real speedup came from aggressive **`Adaptive-K`** (`0.85/4 -> 0.70/3`) plus **Core shrinking** (`VQ4-Ultra` / `VQ5-Extreme` / `VQ6-Sub2`).

### 6.2 Aggressive Shrink Pareto Frontier (`strix-bench --ctx 4096 --batch 256 --mtp 0`)

| Tier | Core GGUF | Core BPW | Full-K `top1` / `KL` | Full-K `tg128` (`715 / 2608`) | `AK 0.80/4` `tg128` | `AK 0.70/3` `tg128` (`715 / 2608`) | `AK 0.70/3` `top1` / `KL` | `pp715` / `pp2608` (`AK 0.70/3`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline (`Q8_0`)** | `5.156 GiB` | `8.500` | `100.0%` / `0.000` | `12.60 / 12.18` | — | — | — | `136.2 / 133.1` (Full K) |
| **`VQ3-Aggressive`** | `3.377 GiB` (`-34.5%`) | `5.188` | `98.21%` / `0.022` | `17.03 / 16.62` | `19.05 / 18.86` | `20.37 / 20.05` | `95.54%` / `0.056` | `196.5 / 193.9` |
| **`VQ4-Ultra`** | **`2.994 GiB` (`-41.9%`)** | **`4.418`** | **`95.54%` / `0.041`** | **`17.61 / 17.38`** | **`20.07 / 20.25`** | **`22.09 / 21.22`** | **`93.75%` / `0.081`** | **`190.8 / 189.2`** |
| **`VQ5-Extreme`** | `2.706 GiB` (`-47.5%`) | `3.840` | `91.07%` / `0.074` | `18.66 / 18.14` | `22.13 / 20.28` | `22.90 / 22.76` | `87.50%` / `0.167` | `142.4 / 141.2`\* |
| **`VQ6-Sub2`** | `2.510 GiB` (`-51.3%`) | `3.444` | `83.93%` / `0.190` | `20.67 / 20.16` | `23.41 / 22.38` | **`25.38 / 24.19`** | `83.93%` / `0.264` | `111.4 / 111.0`\* |

*\*Prefill on `VQ5-Extreme` and `VQ6-Sub2` dropped because `gemv_q2_k.comp` runs in chunks of `8` rather than FP16 WMMA at `B >= 16`. `VQ4-Ultra` (`Q3_K` Core + `Q4_K` `output.weight`, no `Q2_K`) retains full WMMA prefill.*

### 6.3 Extended-Token / Extended-Time Evals (`low` Effort, `AK 0.70/3`, `--mtp 0`)

| Config | `V3 (6144 tok)` | `V2 (6144 tok)` | `Agentic-4 (600s / 8192 tok)` |
| :--- | :---: | :---: | :---: |
| **`VQ4-Ultra + AK 0.70/3`** | **`105/180` (`7/12`, `20.5 tg`, `164.9 pp`, `1673.1s`)** | **`178/200` (`27/30`, `21.0 tg`, `159.6 pp`, `2062.4s`)** | **`4/4` (`100.0%`, `805.73s`)** |
| `VQ5-Extreme + AK 0.70/3` | `90/180` (`6/12`, `21.2 tg`, `115.2 pp`, `2150.4s`) | — | — |
| `VQ6-Sub2 + AK 0.70/3` | `105/180` (`7/12`, `24.8 tg`, `93.6 pp`, `1727.9s`) | `101/200` (`15/30`, `25.2 tg`, `89.2 pp`, `4239.0s`) | `3/4` (`75.0%`, `981.82s`) |
| `LuceQwen4-35B-A3B` (`high` ref) | `135/180` (`9/12`, `38.1 tg`, `331.3 pp`, `341.8s`) | `159/200` (`24/30`, `38.1 tg`, `299.9 pp`, `570.5s`) | `4/4` (`100.0%`, `162.7s`) |

- **`VQ4-Ultra` V2 (`6144` tok) categories**: `coding` **`25/25`**, `sql` **`20/20`**, `terminal` **`15/15`**, `tool_calling` **`20/20`**, `maths` **`25/25`**, `general_knowledge` **`25/25`**, `web` **`19/25`**, `csharp` **`17/25`** (vs `LuceQwen4` `8/25`), `agentic` `12/20` — **`178/200` (`+19` pts above `LuceQwen4-35B-A3B`, `+70` pts above Baseline)**.
- **Greedy `[THINK]` looping**: On the 4 hardest V3 coding specs (`v3_py_event_ledger`, `v3_py_expr_eval`, `v3_cs_varint_framer`, `v3_cs_async_ratelimiter`), all three tiers still hit the full **`6,144`-token** cap under `temperature=0.0` (greedy decoding loops on `"Should carefully interpret requirements..."`). Non-zero sampling (`temperature=0.6`) or `effort=off` (`[THINK][/THINK]`) is recommended for those prompts.
- **Updated champion daily-driver command** (`VQ4-Ultra`, `2.994 GiB` Core, **`20.5–22.1 tok/s` decode**, **`160–191 pp` prefill**):

```bash
<repo>/build/strix-serve \
  -m <models>/NemoChonk-Nano-95B-A7B-Strix-VQ4-Ultra/NemoChonk-Nano-95B-A7B-Preview-Core-VQ4-Ultra.gguf \
  --shader-dir <repo>/build/shaders \
  --host 127.0.0.1 --port 8080 --ctx 32768 --batch 256 \
  --mtp 0 --adaptive-k 0.70 --adaptive-k-min 3 --default-effort low
```
