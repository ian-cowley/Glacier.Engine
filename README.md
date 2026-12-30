![Glacier.Engine Banner](assets/banner.jpg)

# Glacier.Engine

[![CI](https://github.com/ian-cowley/Glacier.Engine/actions/workflows/ci.yml/badge.svg)](https://github.com/ian-cowley/Glacier.Engine/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-0891b2.svg)](LICENSE)
[![Engine](https://img.shields.io/badge/Engine-C%2B%2B20%20%7C%20Vulkan%201.4-512bd4.svg)](docs/architecture.md)
[![Website](https://img.shields.io/badge/Website-glaciersoftware.dev-06b6d4.svg)](https://glaciersoftware.dev/)
[![Glacier Ecosystem](https://img.shields.io/badge/Glacier-Ecosystem-06b6d4.svg)](https://github.com/ian-cowley/Glacier.Ecosystem)

`Glacier.Engine` *(formerly `Glacier.Strix`)* is a bare-metal C++20 multi-vendor inference engine (`Glacier.Engine.Amd`, `Glacier.Engine.Nvidia`, `Glacier.Engine.Apple`) originally built for `Qwen4-35B-A3B` on AMD Strix Point unified memory (Ryzen AI 9 HX 370 / Radeon 890M `gfx1150`).

Because 64 GiB LPDDR5X-7500 APUs share a single `~112 GB/s` memory controller across CPU, iGPU, and NPU, `Glacier.Engine` routes all dense trunk matrix traffic through `VkMegaArena` Vulkan Buffer Device Address shaders on the Radeon 890M while pinning Zen 5 (`StrixSpinPool`) to tokenization, PLE 3-gram hashing, O(1) Prompt-Lookup, and sampling. It serves an OpenAI-compatible HTTP/SSE API (`strix-serve`), a benchmark harness (`strix-bench`), and a C ABI (`libglacier_strix.so`) consumed by `Glacier.Inference`.

## Vendor Backends

| Backend | Directory | Status |
| :--- | :--- | :--- |
| **`Glacier.Engine.Amd`** | [`backends/amd/`](backends/amd/README.md) | Active — Vulkan 1.3/1.4 RADV (`shaders/*.comp`) + Zen 5 AVX-512 (Strix Point / Radeon 890M `gfx1150`) |
| **`Glacier.Engine.Nvidia`** | [`backends/nvidia/`](backends/nvidia/README.md) | Partial — CUDA DS4.1 HTQ2 MoE bridge (`cuda/*.cu`) + Windows/Linux Vulkan |
| **`Glacier.Engine.Apple`** | [`backends/apple/`](backends/apple/README.md) | Active — C++/Obj-C++20 Metal 4 UMA (`28` `.metal` shaders, GPU MoE slot pool, `DenseGqaRunner`) + ARM64 NEON (`strix::neon`) |

![Glacier.Engine Overview](assets/overview.jpg)

## Quick Start

Compile with CMake (`>= 3.22`, GCC `>= 13` or Clang `>= 17`, Vulkan SDK + `glslc`):

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```

Launch `strix-serve` with `128K` context, `INT8` KV caching, adaptive MTP, and O(1) Prompt-Lookup:

```bash
./build/strix-serve \
  --model /path/to/Qwen4-35B-A3B-Strix-Q4K-Hadamard.gguf \
  --engram /path/to/Qwen4-35B-A3B-engram-Q8_0.gguf_file \
  --shortlist /path/to/strix_shortlist_16k.bin \
  --host 127.0.0.1 --port 8086 --ctx 131072 --batch 512 \
  --kv int8 --mtp 1 --mtp-adaptive --prompt-lookup --lookup-max 6
```

### Optional `FlatQuant + STRIXE2` Cold-Expert Companion Pack (`2.25 bpw` HTQ2)

For mixed-bit MoE Tier-0 slab caching on memory-constrained GPUs (keeping hot experts in native GGUF quantization and cold-tail experts in `2.25 bpw` `STRIXE2 v2` `HTQ2` with `FlatQuant` Kronecker `32×64` rotations), download the pre-packed **`Qwen3-Coder-30B-A3B` Cold-60% Companion Pack (`4.57 GiB`)** from Hugging Face:

- **Hugging Face:** [spuriousbugfix/Qwen3-Coder-30B-A3B-Glacier-STRIXE2-Cold](https://huggingface.co/spuriousbugfix/Qwen3-Coder-30B-A3B-Glacier-STRIXE2-Cold) (`48/48` `layer_{00..47}_cold.strixe` + `flatquant_factors.safetensors`, verified `cosSim=1.00000000` on AMD Strix Point RADV Vulkan)

```bash
./build/strix-serve \
  --model /path/to/Qwen3-Coder-30B-A3B-Instruct-Q4_K_M.gguf \
  --strixe2-dir /path/to/Qwen3-Coder-30B-A3B-Glacier-STRIXE2-Cold \
  --flatquant-factors /path/to/Qwen3-Coder-30B-A3B-Glacier-STRIXE2-Cold/flatquant_factors.safetensors \
  --vram-expert-mb 6144 --kv fp16 --ctx 32768
```

## Highlights

Measured on a 64 GiB **[GMKtec NucBox EVO-X1](https://www.gmktec.com)** (Ryzen AI 9 HX 370, Radeon 890M `gfx1150`, Fedora 45):

| Workload / Feature | Measured Result | Notes |
| :--- | :--- | :--- |
| **`Strix-Q4K-Hadamard` Decode** | **32.66 tok/s** plain · **34.4–51.3 tok/s** V2 · **77.7–82.9 tok/s** lookup | `19.27 GiB`, `2.75 s` cold load, `458–474 tok/s` prefill (`+76%` plain vs `llama.cpp` `18.6`) |
| **Coding Quality (`V2` / `V3`)** | **`164/200`** (`Strix-Q4K`) · **`135/180`** (`UD-Q4_K_XL`) · **`43/44`** w/ `MemEx` verifier | `MemEx.Gateway --enable-symbolic-verifier` lifts 44-item suite to `97.73%` (`0` regressions) |
| **Long-Context `INT8` KV** | **35.63 tok/s** (`32K`) · **28.47 tok/s** (`128K`) · **25.35 tok/s** (`256K`) | `3/3` needles across `32K`–`256K`; `INT8` KV cuts `128K` state arena by `3.25 GiB` |
| **4-Slot GPU Prefix Cache** | **4.72 ms** restore (`216.1 MiB`) · **99.6%** turn-edit hit · **71.9 ms** disk hit | Protects coding KV + 30 GDN states + `DFlash2` ring across side-requests and `--cache-disk` restarts |
| **Hybrid Drafter & Shaders** | **`1.17x–1.28x`** 40L GPU speedup · **`39x–51x`** `StrixSpinPool` vs `libgomp` | `CN=16` GDN prefill, chunk-extrema LM head, `HybridDrafterRouter` (`DFlash2` + `blk.40` MTP) |
| **Multi-Node Team Fleet** | **4/4** encrypted `strixs://` peers · **1.36x** SSE dispatch speedup | `X25519+ML-KEM-768+ChaCha20-Poly1305` links with `delta.reasoning_content` & `prefer_member` routing |
| **`IQ4_NL` PLE Split Shards** | Native `GGML_TYPE_IQ4_NL` PLE Engram + auto shard 2/2 attach | Loads split-shard GGUF PLE Engram tables (e.g., `LuceQwen4-35B-Fast-UD-Q4_K_XL` with embedded `blk.40` MTP) with SIMD parity |
| **Gemma 4 + `TQ3` + `FR-Spec` (`PR #81–#87`)** | **26B-A4B `52.2 tok/s`** lossless (`65/70` Gauntlet v2.0, `0.03 GiB` GTT, Strix Point) · **`95.2–96.6 tok/s`** lossless / **`105.2 tok/s`** `MoDES` (Apple M6 Metal 4) | `PLE=DIRECT`, `shared_kv_layers`, `mmproj` Vision+Audio, `3-bit TurboQuant` KV (`-98.86%`), Wave32 `Q4_0` DP4A, zero-spill indirect MoE, embedded `FR-Spec` 16K MTP, `--modes-top-p`, `--moe-spec-budget` |
| **Phase 5 Stacked Gauntlet-70 v2.0 (`PR #125–#129`)** | **`61/70`** (`0.8926`, EVO-X1) · **`59/70`** (`0.8905`, M6 `K8V3`) · **`56/70`** (`0.8533`, RTX 3060) | `STRIXE2 M1B + MiLo Q4_0 EoRA` (`2.01×` lower KL), `CaDDTree` dynamic $N^*\in\{1..8\}$ (`128.8 tok/s` probe), `K8V3` (`317 MiB` @ 32K, `-97.7%` vs F32) |
| **Generic `DenseGqaRunner` & `Q4_K` (`PR #135–#141`)** | **`32.90 tok/s`** RTX 3060 (`280.3 GB/s`, `+53.5%`) · **`9.13 tok/s`** M6 (`97.8%` peak UMA) · **`6.89 tok/s`** EVO-X1 (`89.0%`) | 6 dense families (`llama`, `qwen2`, `qwen3`, `olmo2`, `mistral3`, `muse-glimmer`), CPU + Vulkan + Metal 4, 8-lane coalesced `LDG.E.128` `Q4_K`, `192/192` exact oracles |
| **Lazy-Load Proxy & Collective v2 (`PR #131–#143`)** | **`0 MB` idle VRAM** · **`8/10`** (`0.8150`) Hard-10 verifier-gated (`+30 pp` vs `5/10` solo/blind) | `strix-link-proxy` single-flight wake, per-model timeout, macOS external-mount `F_NOCACHE + MADV_DONTNEED`, LZ77 bomb fuzzing; `8/9` verifiable tasks |

See [docs/benchmarks.md](docs/benchmarks.md) for the hardware bus shootout, `2026-12-09` R&D suite, 5-request parity proof, and OpenCode progression.

## Go Deeper

- [Getting Started Tutorial](docs/tutorials/01_getting_started.md) — prerequisites, CMake build, weight downloads, and first completion
- [User Manual](docs/manual.md) — `strix-serve` / `strix-bench` flags, environment overrides, `--team` fleet dispatch, and OpenCode + `MemEx` setup
- [Architecture](docs/architecture.md) — `VkMegaArena` BDA shaders, `HybridDrafterRouter`, `INT8` QSA KV, `StrixSpinPool`, and layout
- [C ABI Reference](docs/reference/c_abi.md) — `STRIX_ABI_VERSION 3`, `strix_load_params_t` (`192 B`), multimodal exports, and `Glacier.Inference` P/Invoke notes
- [Benchmarks](docs/benchmarks.md) — complete EVO-X1 & Apple M6 Metal 4 hardware shootout, Gemma 4 tables, `256K` 3-needle runs, and fleet metrics
- [Changelog](CHANGELOG.md) — release history through `v0.2.0`

## Part of the Glacier Ecosystem

`Glacier.Engine` keeps existing `strix-*` binaries and the `libglacier_strix.so` C ABI backward-compatible and connects directly into the rest of the [Glacier Ecosystem](https://github.com/ian-cowley/Glacier.Ecosystem):

| Repository | Role |
| :--- | :--- |
| **[Glacier.Ecosystem](https://github.com/ian-cowley/Glacier.Ecosystem)** | Catalog, Rosetta Stone, architecture blueprint, and multi-package tutorials across all Glacier repos |
| **[Glacier.Inference](https://github.com/ian-cowley/Glacier.Inference)** | Pure C# `.NET 10+` inference runtime and CLI (`glacier-ai`) binding `libglacier_strix.so` via `Qwen4StrixNativeModel` |
| **[Glacier.MemEx](https://github.com/ian-cowley/Glacier.MemEx)** | Episodic agent memory and `Glacier.MemEx.Gateway` transparent OpenAI proxy preserving Turn-1 KV prefix cache hits |
| **[Glacier.Quant](https://github.com/ian-cowley/Glacier.Quant)** | Pure C# quantization kernels, Hadamard rotations, and `STXCSV64` CSV-SVD `lm_head` sidecar builder |
| **[Glacier.Cluster](https://github.com/ian-cowley/Glacier.Cluster)** | Multi-node DAG scheduler, PQC transport, and distributed pipeline runtime |

## Credits & Support

Created by **Ian Cowley** — **[Glacier Software](https://glaciersoftware.dev/)** · MIT License ([LICENSE](LICENSE))

Developed by Ian Cowley, Antigravity (Google DeepMind), and Claude. `Qwen4-35B-A3B` model weights remain subject to their upstream Apache 2.0 license.

- **Website & Docs:** [glaciersoftware.dev](https://glaciersoftware.dev/)
- **All Repositories:** [github.com/ian-cowley](https://github.com/ian-cowley)
- **GitHub Sponsors:** [github.com/sponsors/ian-cowley](https://github.com/sponsors/ian-cowley)
- **Buy Me a Coffee:** [buymeacoffee.com/glaciersoftware](https://buymeacoffee.com/glaciersoftware)
