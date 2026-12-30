#pragma once

#include "vulkan_dispatch.hpp"
#include "basalt/models/qwen4exp/vulkan_session.hpp"
#include "greedy_fixture.hpp"

namespace {
std::pair<uint64_t, uint64_t> budget(VkPhysicalDevice device) {
    VkPhysicalDeviceMemoryBudgetPropertiesEXT b{};
    b.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT;
    VkPhysicalDeviceMemoryProperties2 p{};
    p.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2;
    p.pNext = &b;
    vkGetPhysicalDeviceMemoryProperties2(device, &p);
    uint64_t available = 0, used = 0;
    for (uint32_t i = 0; i < p.memoryProperties.memoryHeapCount; ++i) {
        if (!(p.memoryProperties.memoryHeaps[i].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT)) continue;
        used += b.heapUsage[i];
        if (b.heapBudget[i] > b.heapUsage[i]) available += b.heapBudget[i] - b.heapUsage[i];
    }
    return {available, used};
}
}  // namespace

template<class Session>
uint64_t run_session(const ComputeDevice& gpu, const std::string& directory, const char* path, const char* output) {
    return run_greedy(path, output,
                      [&](uint64_t bytes) { return VulkanArena(bytes, gpu.physical, gpu.device, gpu.queue); },
                      [&](VulkanArena& arena, const basalt::GgufModel& model) { return Session(gpu, arena, model, directory); },
                      [&] { return budget(gpu.physical); });
}
