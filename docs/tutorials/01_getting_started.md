# Getting Started with Glacier.Engine

This guide walks through building `Glacier.Engine` *(formerly `Glacier.Strix`)* from source on Linux, launching `strix-serve` with `Qwen4-35B-A3B`, and verifying your setup with `strix-bench`.

## Prerequisites

- **Hardware:** AMD Strix Point APU (Ryzen AI 9 HX 370 / Radeon 890M `gfx1150` with 64 GiB LPDDR5X unified memory) or a Vulkan 1.3+ GPU (`VK_KHR_buffer_device_address`, `VK_KHR_shader_float16_int8`, `VK_KHR_cooperative_matrix`).
- **Build tools:** CMake `>= 3.22`, GCC `>= 13` or Clang `>= 17` (C++20, pthreads).
- **Graphics stack:** Vulkan SDK / `vulkan-headers`, `vulkan-loader`, Mesa RADV (`>= 24.3`), and `glslc` from `shaderc`.

## Step 1: Build the Engine

Clone the repository and compile `strix-serve`, `strix-bench`, `libglacier_strix.so`, and the SPIR-V 1.6 compute shaders:

```bash
git clone https://github.com/ian-cowley/Glacier.Engine.git
cd Glacier.Engine
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```

If you are compiling on a non-Zen-5 x86_64 CPU, pass `-DSTRIX_NATIVE_ZNVER5=OFF` during the CMake configure step to fall back to `-march=native`.

Verify the unit test suite:

```bash
ctest --test-dir build --output-on-failure
```

## Step 2: Download Model Weights

Download the trunk GGUF (`Qwen4-35B-A3B-Strix-Q4K-Hadamard.gguf`) and the `16K` `Q4_K` MTP shortlist sidecar (`strix_shortlist_16k.bin`) from [`spuriousbugfix/Qwen4-35B-A3B-Glacier-Strix-GGUF`](https://huggingface.co/spuriousbugfix/Qwen4-35B-A3B-Glacier-Strix-GGUF), plus the PLE Engram table (`Qwen4-35B-A3B-engram-Q8_0.gguf_file`) from `unsloth/Qwen4-35B-A3B-GGUF`.

Standard unrotated `Qwen4-35B-A3B` GGUFs such as `UD-Q4_K_XL` also run directly without extra conversion.

## Step 3: Run a Sanity Benchmark

Before starting the HTTP server, run `strix-bench` with a short 8K context to confirm Vulkan RADV initialization and token generation:

```bash
./build/strix-bench \
  -m /path/to/Qwen4-35B-A3B-Strix-Q4K-Hadamard.gguf \
  --engram /path/to/Qwen4-35B-A3B-engram-Q8_0.gguf_file \
  --shortlist /path/to/strix_shortlist_16k.bin \
  --ctx 8192 --batch 512 --mtp 1 --mtp-adaptive --bench
```

## Step 4: Launch the OpenAI-Compatible Server

Start `strix-serve` with `128K` context, `INT8` KV caching (`--kv int8`), adaptive MTP, and Prompt-Lookup active:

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

Check server health and run a test completion:

```bash
curl -s http://127.0.0.1:8086/health

curl -s http://127.0.0.1:8086/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen4-35b-a3b",
    "messages": [{"role": "user", "content": "Write a C# Span<byte> trim helper."}],
    "max_tokens": 128,
    "temperature": 0
  }'
```

## Next Steps

- Read the [User Manual](../manual.md) for all `strix-serve` flags, environment overrides, `--team` fleet dispatch, and OpenCode + `Glacier.MemEx.Gateway` wiring.
- Explore [Architecture](../architecture.md) to see how `VkMegaArena`, `CN=16` DeltaNet prefill, `HybridDrafterRouter`, and `StrixSpinPool` work under the hood.
- Inspect [Benchmarks](../benchmarks.md) for full EVO-X1 hardware shootout, `256K` 3-needle, and coding-suite numbers.
