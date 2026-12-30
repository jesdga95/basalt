#pragma once

#include "basalt/core/vulkan_dispatch.hpp"

#include <span>

namespace basalt::models::qwen4exp {

// One sequence, with persistent convolution and delta-rule state per layer.
class VulkanGdn {
public:
    using Slice = core::VulkanArena::Slice;
    static constexpr size_t state_size = 128 * 4096;
    static constexpr size_t history_size = 3 * 8192;
    VulkanGdn(const core::ComputeDevice& gpu, core::VulkanArena& arena, std::string directory,
              uint32_t capacity, std::span<const float, 32> a, std::span<const float, 32> dt,
              std::span<const float, 128> gamma);
    void reset();
    double step(Slice qkvz, Slice beta_alpha, Slice filter, uint32_t rows);
    Slice output() const;
    Slice state() const { return arena_.slice(recurrent_, 0, state_size * sizeof(float)); }

private:
    const core::ComputeDevice& gpu_;
    core::VulkanArena& arena_;
    std::string directory_;
    uint32_t capacity_, rows_ = 0;
    Slice conv_, recurrent_;
};

}  // namespace basalt::models::qwen4exp
