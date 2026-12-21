# Glacier.Engine.Nvidia

NVIDIA backend for **`Glacier.Engine`** covering CUDA offload for distributed DeepSeek-V4.1 (`ds41`) MoE workloads and Vulkan compute on Windows and Linux.

## Current Implementation

- **Dedicated CUDA kernels:** [`../../cuda/ds41_cuda_moe_bridge.cu`](../../cuda/ds41_cuda_moe_bridge.cu) (dynamically loaded from [`../../src/ds41_gpu_moe.cpp`](../../src/ds41_gpu_moe.cpp)) and [`../../cuda/htq2_moe_cuda.cu`](../../cuda/htq2_moe_cuda.cu) (HTQ2 MoE benchmark).
- **Vulkan trunk support:** Existing `shaders/*.comp` pipelines and `strix_engine` also build and run on NVIDIA GPUs via Vulkan on Windows and Linux.
- **Note:** Full native CUDA ports of the Qwen4 / Nemochonk / DFlash2 runners are not implemented here; cross-platform .NET CUDA inference lives in `Glacier.Inference`.
