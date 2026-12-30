#pragma once

#include "basalt/core/buffer_arena.hpp"
#include "basalt/core/vulkan_storage.hpp"

#include <memory>
#include <string>
#include <type_traits>

namespace basalt::core {

using VulkanArena = BufferArena<VulkanStorage>;

inline void check_vk(VkResult result, const char* operation) {
    if (result != VK_SUCCESS) throw basalt::core::VulkanStorage::Error(operation, result);
}

struct ComputeDevice {
    VkPhysicalDevice physical;
    VkDevice device;
    VkQueue queue;
    uint32_t family;
    VkDeviceSize alignment;
    float timestamp_ns;
    VkPhysicalDeviceLimits limits;
    bool integer_dot = false;
};

struct PushConstants {
    const void* data = nullptr;
    uint32_t size = 0;
    PushConstants() = default;
    template <typename T> PushConstants(const T* value) : data(value), size(sizeof(T)) {
        static_assert(std::is_trivially_copyable_v<T> && sizeof(T) <= 128 && sizeof(T) % 4 == 0);
    }
};

// Synchronous calls share a pipeline and descriptor set for the lifetime of the device.
class VulkanKernel {
public:
    VulkanKernel(const ComputeDevice& gpu, const char* shader, uint32_t push_bytes);
    ~VulkanKernel();
    // Optional independent host work runs inline before the queue wait.
    // It must leave the bound buffers and this kernel untouched.
    double run(VulkanArena& arena, VulkanArena::Slice a, VulkanArena::Slice b, VulkanArena::Slice out,
               uint32_t groups_x, uint32_t groups_y, PushConstants push = {}, VulkanArena* output_arena = nullptr,
               void (*after_submit)(void*) noexcept = nullptr, void* context = nullptr);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// Returns GPU microseconds when the queue supports timestamps.
double dispatch(const ComputeDevice& gpu, VulkanArena& arena, VulkanArena::Slice a, VulkanArena::Slice b,
                VulkanArena::Slice out, const char* shader, uint32_t groups_x, uint32_t groups_y,
                PushConstants push = {});

}  // namespace basalt::core
