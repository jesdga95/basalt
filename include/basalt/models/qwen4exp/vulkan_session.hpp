#pragma once

#include "basalt/models/qwen4exp/vulkan_block.hpp"

namespace basalt::models::qwen4exp {

// Single-sequence text execution for the split A3B GGUF. The model and arena outlive the session.
class VulkanSession {
public:
    static constexpr uint32_t context = 2048, chunk = 8, vocab = 248320;
    VulkanSession(const core::ComputeDevice& gpu, core::VulkanArena& arena, const GgufModel& model,
                  const std::string& directory);
    ~VulkanSession();
    std::vector<float> forward(std::span<const int32_t> tokens);
    void reset();

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace basalt::models::qwen4exp
