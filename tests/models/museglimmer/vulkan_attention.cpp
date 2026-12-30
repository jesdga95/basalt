#include "vulkan_dispatch.hpp"
#include "attention_fixture.hpp"
#include "basalt/models/museglimmer/vulkan_attention.hpp"

namespace {
struct VulkanFixture {
    using Attention = basalt::models::museglimmer::VulkanAttention;
    const ComputeDevice& gpu;
    const std::string& dir;
    uint64_t alignment = gpu.alignment;

    VulkanArena arena(uint64_t bytes) const { return VulkanArena(bytes, gpu.physical, gpu.device, gpu.queue); }
    Attention layer(VulkanArena& arena, VulkanArena::Slice cache, uint32_t capacity, uint32_t window,
                    Attention::Format format) const {
        return Attention(gpu, arena, dir, cache, capacity, window, format);
    }
};
}  // namespace

void attention_parity(const ComputeDevice& gpu, const std::string& dir) {
    muse_fixture::run(VulkanFixture{gpu, dir});
}
