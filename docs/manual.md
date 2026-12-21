# Glacier.Engine User Manual

`Glacier.Engine` *(formerly `Glacier.Strix`)* ships two CLI binaries (`strix-serve` and `strix-bench`) and a C ABI shared library (`libglacier_strix.so`) built for `Qwen4-35B-A3B` on Linux Mesa RADV and Zen 5 AVX-512.

---

## 1. Building from Source

### Prerequisites (Linux / AMD RDNA 3.5 + Zen 5)

- CMake `>= 3.22`, GCC `>= 13` or Clang `>= 17` (C++20, pthreads; OpenMP optional for standalone `tools/strix_repack_local.cpp`).
- Vulkan SDK / `vulkan-headers`, `vulkan-loader`, Mesa RADV (`>= 24.3`), and `glslc` (from `shaderc`).
- For non-Zen-5 x86_64 CPUs, pass `-DSTRIX_NATIVE_ZNVER5=OFF` to fall back to `-march=native`.

### Compile

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```

Build outputs in `build/`:
- `build/strix-serve` — OpenAI-compatible HTTP/SSE server (`/v1/chat/completions`, `/v1/models`, `/health`, `/v1/team`).
- `build/strix-bench` — Standalone benchmark, interactive CLI, 3-needle suite, and golden-logit parity verifier.
- `build/libglacier_strix.so` — C ABI shared library (`include/strix/strix_api.h`) used by [`Glacier.Inference`](https://github.com/ian-cowley/Glacier.Inference).
- `build/shaders/*.spv` — Compiled SPIR-V 1.6 compute kernels.

---

## 2. Obtaining Weights & Sidecars

- **Trunk GGUF:** Download `Qwen4-35B-A3B-Strix-Q4K-Hadamard.gguf` and `strix_shortlist_16k.bin` from [`spuriousbugfix/Qwen4-35B-A3B-Glacier-Strix-GGUF`](https://huggingface.co/spuriousbugfix/Qwen4-35B-A3B-Glacier-Strix-GGUF), or use standard `unsloth/Qwen4-35B-A3B-GGUF` (`UD-Q4_K_XL`).
- **PLE Engram Table:** Download `Qwen4-35B-A3B-engram-Q8_0.gguf_file` from `unsloth/Qwen4-35B-A3B-GGUF`.
- **Optional Sidecar Rebuild:** Rebuild the 16K `Q4_K` MTP shortlist sidecar from any `Qwen4-35B-A3B` GGUF with:
  ```bash
  python3 tools/build_lmhead_sidecar.py
  ```

`strix-serve` reads `strix.hadamard_attn` and `strix.hadamard_moe_in` directly from GGUF metadata, enabling online FWHT automatically on Hadamard-rotated checkpoints while leaving standard `UD-Q4_K_XL` checkpoints unrotated.

---

## 3. Running `strix-serve`

```bash
./build/strix-serve \
  --model /path/to/Qwen4-35B-A3B-Strix-Q4K-Hadamard.gguf \
  --engram /path/to/Qwen4-35B-A3B-engram-Q8_0.gguf_file \
  --shortlist /path/to/strix_shortlist_16k.bin \
  --host 127.0.0.1 \
  --port 8086 \
  --ctx 131072 \
  --batch 512 \
  --kv int8 \
  --mtp 1 \
  --mtp-adaptive \
  --prompt-lookup \
  --lookup-max 6
```

### Core CLI Flags (`strix-serve` & `strix-bench`)

| Flag | Default | Purpose |
| :--- | :--- | :--- |
| `-m`, `--model <path>` | Required | Main trunk GGUF (`Strix-Q4K-Hadamard`, `Strix-Q3K-Hadamard`, or `UD-Q4_K_XL`). |
| `--engram`, `--ple <path>` | Off | PLE Engram GGUF file (`Q8_0` or OCP `FP8` E4M3FN). |
| `--engram-direct` / `--no-engram-direct` | Auto | Stream PLE Engram rows directly from SSD vs `mmap`. |
| `--shortlist <path>` | Off | `16K Q4_K` MTP shortlist sidecar (`.bin`). |
| `--csv-svd <path>` / `--use-csv-svd` | Off | `STXCSV64` branch-and-bound exact verify LM head sidecar. |
| `--host <addr>` / `--port <port>` | `127.0.0.1:8080` | HTTP bind address and port (`strix-serve`). |
| `-c`, `--ctx <N>` | `8192` | Max sequence length (tested up to `131072` and `262144` with `--kv int8`). |
| `-b`, `--batch <N>` | `512` | Prefill chunk size (`512` default; `1024` also supported). |
| `--kv <fp16\|int8>` | `fp16` | QSA + MTP KV cache precision (`int8` recommended for `128K–256K` contexts and multi-slot prefix caching). |
| `--mtp <0\|1>` / `--mtp-depth <1..4>` / `--mtp-adaptive` | `1` / `2` | Embedded `blk.40` MTP drafting and acceptance-driven adaptive depth. |
| `--prompt-lookup` / `--no-prompt-lookup` / `--lookup-max <3..7>` | On / `6` | O(1) LZ77 suffix matcher (`0.0 ms` draft cost, `K=4..8` verify). |
| `--dflash2 <path>` / `--dflash2-q8` / `--dflash2-q4k` / `--dflash2-bf16` | Off | Load `DFlash2` block-diffusion drafter (`--dflash2-depth 1..7`, default `5`; `--dflash2-full-lmhead`). |
| `--hybrid-router` / `--no-hybrid-router` / `--drafter-long-ctx <N>` | Auto / `8192` | `HybridDrafterRouter` (auto-enabled when both `DFlash2` and `blk.40` MTP are loaded). |
| `--tree` | Off | Enable 5-node Width-2 Depth-3 branching tree + `TreeWY`. |
| `--cpu-shortlist` | Off | Run `16K Q4_K` shortlist on Zen 5 L3 AVX-512 instead of GPU. |
| `--no-prefix-cache` / `--prefix-ram-mb <N>` | On | Configure GPU/RAM 4-slot prefix cache. |
| `--cache-disk <dir>` / `--cache-disk-gb <N>` | Off / `64` | Persistent NVMe prefix-cache checkpoints across server restarts. |
| `--moe-cpu-layers <N>` / `--vram-budget-gb <GB>` | `0` | Tiered MoE: keep tail `N` routed MoE layers on CPU or auto-fit a VRAM budget. |
| `--hadamard` / `--bf16-gdn` / `--adaptive-k <f>` / `--moe-spec <N>` | Auto / Off | Tier 2 overrides (`--adaptive-k-min <k>` defaults to `5`). |

### Environment Overrides

Default optimizations run automatically with zero environment variables required. Optional opt-out toggles:

- `STRIX_GDN_C16=0` — Disable `CN=16` chunked WY DeltaNet prefill (`shaders/gdn_chunk_prefill.comp`).
- `STRIX_SHARED_OVERLAP=0` — Disable concurrent shared-expert overlap beside MoE router/histogram.
- `STRIX_LMHEAD_EXTREMA=0` — Disable two-stage chunk-extrema greedy LM head (`shaders/lm_head_extrema.comp`).
- `STRIX_FENCE_SPIN_US=0` — Adjust or disable the `1,500 us` hybrid `vkGetFenceStatus` spin-wait before `vkWaitForFences`.
- `STRIX_ENGRAM_DIRECT=0|1` — Default SSD streaming vs `mmap` mode for PLE Engram shards.

---

## 4. Benchmarking & Verification (`strix-bench`)

```bash
# Controlled pp715/pp2608 + tg128 benchmark:
./build/strix-bench \
  -m /path/to/Qwen4-35B-A3B-Strix-Q4K-Hadamard.gguf \
  --engram /path/to/Qwen4-35B-A3B-engram-Q8_0.gguf_file \
  --shortlist /path/to/strix_shortlist_16k.bin \
  --ctx 8192 --batch 512 --mtp 1 --mtp-adaptive --bench

# 3-needle long-context verification (32K, 128K, 256K):
./build/strix-bench \
  -m /path/to/Qwen4-35B-A3B-Strix-Q4K-Hadamard.gguf \
  --engram /path/to/Qwen4-35B-A3B-engram-Q8_0.gguf_file \
  --kv int8 --batch 512 --needle-bench --needle-ctx 32768,131072,262144

# Prefix save/restore & near-tail turn-edit cache hit benchmark:
./build/strix-bench -m /path/to/model.gguf --kv int8 --batch 512 --ctx 32768 --prefix-bench
```

Golden-logit parity and quality gates live under `tools/`:
- `python3 tools/kl_quality_gate.py` — 3-probe (`short_256`, `tool_call_190`, `long_sparse_7500`) KL and `<tool_call>` quality gate.
- `python3 tools/eval_kv_tool_drift.py` — Deterministic multi-turn tool-calling and KV/quant drift harness across `8k`/`32k`/`64k`.

---

## 5. Multi-Node Team Dispatch & Disk Prefix Cache

`strix-serve` (`v0.1.0`, `abi_version: 2` in `include/strix/strix_api.h`) exposes:
- `GET /health` and `GET /v1/team` — Health, version metadata, and fleet status.
- `POST /v1/chat/completions` — OpenAI chat completions with real-time SSE `delta.reasoning_content` streaming when `enable_thinking: true`.
- `POST /v1/team/dispatch` (and `/v1/swarm/dispatch`) — Multi-node routing configured via `--team <path>` with encrypted `strixs://` links (`X25519 + ML-KEM-768 + ChaCha20-Poly1305` via `--link-psk-file`, `--link-psk-env`, `--require-secure-lan`). Setting `"stream": true` emits `dispatch_start`, `worker_done`, `synthesis_start`, and `complete` SSE events with optional `prefer_member` routing and idle-peer failover.

Run the end-to-end fleet check with:

```bash
python scripts/bench_fleet.py --lead http://<host>:8085
```

---

## 6. Pairing with OpenCode, `Glacier.MemEx.Gateway`, XDNA 2 NPU & MCP Docs

For persistent cross-session episodic memory without breaking prefix caching, place [`Glacier.MemEx.Gateway`](https://github.com/ian-cowley/Glacier.MemEx) on port `8085` in front of `strix-serve` on `127.0.0.1:8086`. On AMD Strix Point APUs, offload OpenCode's background title generation and 20K–32K conversation compaction side-requests to the XDNA 2 NPU via FastFlowLM (`flm serve qwen3.5:4b --port 8087 --ctx-len 32768 --cors 1 --pmode turbo` — `548 tok/s` prefill on a `26.6K`-token compaction with `0 bytes` of 890M GPU VRAM touched), and wire remote MCP documentation servers (`context7`, `microsoft-learn`) so the agent pulls current library APIs directly:

```json
{
  "$schema": "https://opencode.ai/config.json",
  "provider": {
    "glacier-strix": {
      "npm": "@ai-sdk/openai-compatible",
      "name": "Glacier Strix (Qwen4-35B-A3B)",
      "options": {
        "baseURL": "http://<host>:8085/v1",
        "apiKey": "local"
      },
      "models": {
        "qwen4-35b-a3b": {
          "name": "Qwen4-35B-A3B (Strix-Q4K-Hadamard, 128K)",
          "limit": {
            "context": 131072,
            "output": 8192
          }
        }
      }
    },
    "glacier-npu": {
      "npm": "@ai-sdk/openai-compatible",
      "name": "Glacier XDNA 2 NPU (FastFlowLM)",
      "options": {
        "baseURL": "http://<host>:8087/v1",
        "apiKey": "local"
      },
      "models": {
        "qwen3.5:4b": {
          "name": "Qwen3.5-4B (XDNA 2 NPU, 32K)",
          "limit": {
            "context": 32768,
            "output": 4096
          }
        }
      }
    }
  },
  "model": "glacier-strix/qwen4-35b-a3b",
  "small_model": "glacier-npu/qwen3.5:4b",
  "mcp": {
    "servers": {
      "context7": {
        "type": "remote",
        "url": "https://mcp.context7.com/mcp"
      },
      "microsoft-learn": {
        "type": "remote",
        "url": "https://learn.microsoft.com/api/mcp"
      }
    }
  }
}
```
