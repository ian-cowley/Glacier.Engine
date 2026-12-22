# Glacier.Engine.Apple

Native Apple Silicon (M1–M6) Metal 3/4 backend and ARM64 NEON kernels for **`Glacier.Engine`**.

## Components

- **Runtime & UMA Arena:** [`metal_runtime.h`](metal_runtime.h) / [`metal_runtime.mm`](metal_runtime.mm) (`-fobjc-arc` Objective-C++20) wrapping `MTLResourceStorageModeShared` zero-copy buffers (`16 KiB` Darwin page alignment, `4096 B` `setBytes` limit auto-staging, 16-byte dummy shared buffer, single-`MTLCommandBuffer` batching).
- **ARM64 NEON Kernels:** [`arm64_neon_kernels.cpp`](arm64_neon_kernels.cpp) under `namespace strix::neon` (compiles cleanly alongside `strix_avx512` in `test_simd_parity`).
- **Metal Compute Shaders (`15` `.metal` kernels, all runtime-compiled & `static_tg <= 18560 B`):**
  - Quantized & dense GEMV: `gemv_f32.metal`, `gemv_bf16.metal`, `gemv_q2_k.metal`, `gemv_q4_k.metal`, `gemv_q5_1.metal`, `gemv_q5_k.metal`, `gemv_q6_k.metal`, `gemv_q8_0.metal`
  - Attention, activations & routing: `gemma4_attn.metal`, `gemma4_ops.metal`, `gqa_tree_attn.metal`, `gdn_tree_wy_verify.metal`, `geglu.metal`, `moe_router.metal`, `ple_direct_inject.metal`
- **`Gemma4Runner` Metal 4 Backend:** Full forward pass for Dense+PLE (`E2B`/`E4B`), Dense (`12B`/`31B`), Dual Dense+MoE (`26B-A4B`, bounded `MTLResourceStorageModeShared` GPU expert slot pool with `.gmoe.profile` auto-save), sidecar MTP (`gemma4_26b_mtp_v3_f16.gguf`), parallel 16-node `DraftTree` verify, and multimodal soft-token prefill.

## Build & Verify on macOS (Xcode CLT)

```bash
cmake -S . -B build_metal -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DSTRIX_ENABLE_VULKAN=OFF -DSTRIX_ENABLE_METAL=ON
cmake --build build_metal -j$(sysctl -n hw.ncpu)
ctest --test-dir build_metal --output-on-failure
```

Verified on **Apple M6 Mac Mini** (`32 GiB` UMA, `Apple11`, `Metal 4`, Apple clang 21.0.0): **14/14 CTest passed** (`15/15` `.metal` shaders compiled, `test_gemma4_runner` Metal vs CPU parity `cos=1.000000`, `test_gemma4_multimodal` `max_diff=1.241e-06`, `test_ds41_runtime` passed).
