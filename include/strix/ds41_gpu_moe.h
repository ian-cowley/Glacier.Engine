#pragma once

#include "strix/ds41_runner.h"

#include <cstdint>
#include <memory>
#include <string>

namespace strix::ds41 {

std::unique_ptr<Ds41MoeBackend> create_ds41_vk_moe_backend(
    const std::string& shader_dir = "",
    int device_ord = 0,
    uint32_t max_vram_mb = 4096u,
    std::string* err = nullptr);

std::unique_ptr<Ds41MoeBackend> create_ds41_cuda_moe_backend(
    const std::string& lib_path = "",
    int device_ord = 0,
    uint32_t max_vram_mb = 9216u,
    std::string* err = nullptr,
    uint32_t dense_budget_mb = 0u);

Ds41DenseBackend* get_ds41_cuda_dense_backend(Ds41MoeBackend* moe_backend) noexcept;

} // namespace strix::ds41
