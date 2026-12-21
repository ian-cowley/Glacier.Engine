# Glacier.Engine.Amd

AMD backend for **`Glacier.Engine`**, originally built as `Glacier.Strix` for AMD Strix Point unified-memory APUs (Ryzen AI 9 HX 370 / Radeon 890M `gfx1150`).

## Current Implementation

- **GPU compute:** Vulkan 1.3/1.4 RADV Buffer Device Address shaders in [`../../shaders/`](../../shaders) (`41` `.comp` GLSL 460 shaders) driven by [`../../src/vk_runtime.cpp`](../../src/vk_runtime.cpp) and [`../../src/vk_kernels.cpp`](../../src/vk_kernels.cpp).
- **CPU kernels:** Zen 5 AVX-512 / AVX2 kernels in [`../../src/avx512_kernels.cpp`](../../src/avx512_kernels.cpp) and [`../../src/ds41_ops_avx512.cpp`](../../src/ds41_ops_avx512.cpp).
- **Build flags:** `STRIX_NATIVE_ZNVER5=ON` by default on Linux (`-march=znver5 -mtune=znver5`). Pass `-DSTRIX_NATIVE_ZNVER5=OFF` for portable builds.
