#pragma once

#include "basalt/core/vulkan_dispatch.hpp"

namespace basalt::models::qwen4exp {

// Four-stream Qwen4-A3B attention and FFN hyperconnections, with fused down/inject weights.
class VulkanHc {
public:
    using Slice = core::VulkanArena::Slice;
    struct Weights {
        Slice norm, down_inject, up;
    };

    VulkanHc(const core::ComputeDevice& gpu, core::VulkanArena& arena, std::string directory, uint32_t capacity);
    // The injection logits are retained until combine consumes this mix.
    double mix(Weights weights, Slice residual, Slice mixed, uint32_t rows);
    double combine(Slice block);
    void head(Weights weights, Slice residual, Slice mixed);

private:
    double apply(Weights weights, Slice residual, Slice mixed, uint32_t rows, bool head);
    const core::ComputeDevice& gpu_;
    core::VulkanArena& arena_;
    std::string directory_;
    uint32_t capacity_, pending_ = 0;
    Slice normalized_, down_, low_, gate_, residual_;
};

}  // namespace basalt::models::qwen4exp
