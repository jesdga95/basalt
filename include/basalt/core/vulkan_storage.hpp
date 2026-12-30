#pragma once

#include <vulkan/vulkan.h>

#include <cstdint>
#include <stdexcept>

namespace basalt::core {

// A persistently mapped storage buffer. The caller owns the device and queue,
// and synchronizes submitted work before host access or destruction.
class VulkanStorage {
public:
    class Error : public std::runtime_error {
    public:
        Error(const char* what, int code);
    };

    VulkanStorage(uint64_t bytes, VkPhysicalDevice physical, VkDevice device, VkQueue queue,
                  VkMemoryPropertyFlagBits preferred = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    ~VulkanStorage();
    VulkanStorage(const VulkanStorage&) = delete;
    VulkanStorage& operator=(const VulkanStorage&) = delete;

    VkBuffer buffer() const { return buffer_; }
    bool device_local() const { return device_local_; }
    void upload(uint64_t offset, const void* src, uint64_t bytes);
    void download(uint64_t offset, void* dst, uint64_t bytes);
    void synchronize();

private:
    VkDevice device_;
    VkQueue queue_;
    VkBuffer buffer_ = VK_NULL_HANDLE;
    VkDeviceMemory memory_ = VK_NULL_HANDLE;
    bool device_local_ = false;
    void* mapped_ = nullptr;
};

}  // namespace basalt::core
