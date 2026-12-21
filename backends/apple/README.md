# Glacier.Engine.Apple

Planned Apple Silicon (M-series) backend for **`Glacier.Engine`**, targeting bare-metal C++ / Objective-C++ Metal 4 unified memory and ARM64 NEON execution.

## Current Status

- **C++ backend:** Not yet implemented (0 Metal / Objective-C++ / NEON files in this repository).
- **CMake prerequisites:** Requires removing the unconditional Vulkan/`glslc` requirement in [`../../CMakeLists.txt`](../../CMakeLists.txt) and guarding `STRIX_NATIVE_ZNVER5` off on `arm64`.
- **Available today in .NET:** Working bare-metal Apple Silicon M6 Metal 4 drivers and kernels already ship in `Glacier.Gpu`, `Glacier.Tensor`, and `Glacier.Inference`.
