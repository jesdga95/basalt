#pragma once

#include "basalt/models/qwen4exp/gguf_moe.hpp"
#include "basalt/models/qwen4exp/vulkan_gdn.hpp"
#include "basalt/models/qwen4exp/vulkan_hc.hpp"
#include "basalt/models/qwen4exp/vulkan_weights.hpp"

namespace basalt::models::qwen4exp {

// Weights and recurrent state live for the session. All layers share the chunk workspace.
struct VulkanWorkspace {
    using Slice = core::VulkanArena::Slice;
    VulkanWorkspace(const core::ComputeDevice& gpu, core::VulkanArena& arena, const std::string& directory,
                    uint32_t capacity);
    VulkanHc hc;
    Slice mixed, result, qkvz, beta_alpha;
};

class VulkanFfn {
public:
    VulkanFfn(const VulkanWeights& weights, const GgufModel& model, unsigned layer);
    void mix(VulkanWorkspace& work, VulkanWorkspace::Slice residual, uint32_t rows) const {
        work.hc.mix(hc_, residual, work.mixed, rows);
    }
    void forward(core::VulkanArena& arena, VulkanWorkspace& work, VulkanWorkspace::Slice residual, uint32_t rows) const;

private:
    VulkanHc::Weights hc_;
    GgufMoe moe_;
};

// Input is the wide residual after any per-layer embedding update.
class VulkanGdnBlock {
public:
    VulkanGdnBlock(const core::ComputeDevice& gpu, core::VulkanArena& arena, const GgufModel& model,
                   const std::string& directory, unsigned layer, uint32_t capacity);
    void attention(VulkanWorkspace& work, VulkanWorkspace::Slice residual, uint32_t rows);
    void forward(VulkanWorkspace& work, VulkanWorkspace::Slice residual, uint32_t rows);
    void reset() { gdn_.reset(); }

private:
    core::VulkanArena& arena_;
    VulkanWeights weights_;
    VulkanHc::Weights hc_;
    VulkanWeights::Matrix qkvz_, beta_alpha_, out_;
    VulkanWorkspace::Slice filter_;
    VulkanGdn gdn_;
    VulkanFfn ffn_;
};

}  // namespace basalt::models::qwen4exp
