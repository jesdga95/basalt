#pragma once

#include "gguf_ple.hpp"
#include "basalt/models/qwen4exp/vulkan_block.hpp"

namespace basalt::models::qwen4exp {

class VulkanPle {
public:
    using Wide = std::array<float, 8192>;
    using Narrow = std::array<float, 2048>;
    VulkanPle(const VulkanWeights& weights, const GgufModel& model);
    void reset();
    void forward(core::VulkanArena& arena, const VulkanWeights& weights, VulkanWorkspace& work,
                 VulkanWorkspace::Slice residual, std::span<const int32_t> tokens, uint32_t start);

    // Consumes projected keys and the incoming residual. Returns gated values and the
    // dilated convolution in those same buffers, preserving the original residual for addition.
    void update(Wide& k, Wide& q, const Narrow& v, size_t position);

private:
    GgufPle table;
    VulkanWeights::Matrix key, value;
    std::vector<float> kn, qn, cn, filter, history;
    std::array<int32_t, 2> prev{-1, -1};
};

}  // namespace basalt::models::qwen4exp
