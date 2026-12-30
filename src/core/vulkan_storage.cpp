#include "basalt/core/vulkan_storage.hpp"

#include <cstring>
#include <string>

namespace basalt::core {

VulkanStorage::Error::Error(const char* what, int code)
    : std::runtime_error(std::string(what) + " (code " + std::to_string(code) + ")") {}

namespace {
void check(VkResult result, const char* what) {
    if (result != VK_SUCCESS) throw VulkanStorage::Error(what, result);
}

uint32_t memory_type(const VkPhysicalDeviceMemoryProperties& props, uint32_t allowed, VkMemoryPropertyFlagBits preferred) {
    constexpr VkMemoryPropertyFlags required = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    uint32_t fallback = props.memoryTypeCount;
    for (uint32_t i = 0; i < props.memoryTypeCount; ++i) {
        const auto flags = props.memoryTypes[i].propertyFlags;
        if (!(allowed & (1u << i)) || (flags & required) != required) continue;
        if (flags & preferred) return i;
        if (fallback == props.memoryTypeCount) fallback = i;
    }
    if (fallback == props.memoryTypeCount)
        throw VulkanStorage::Error("No coherent host-visible buffer memory", VK_ERROR_FEATURE_NOT_PRESENT);
    return fallback;
}
}  // namespace

VulkanStorage::VulkanStorage(uint64_t bytes, VkPhysicalDevice physical, VkDevice device, VkQueue queue,
                             VkMemoryPropertyFlagBits preferred)
    : device_(device), queue_(queue) {
    VkBufferCreateInfo info{};
    info.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    info.size = bytes;
    info.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
    info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    check(vkCreateBuffer(device_, &info, nullptr, &buffer_), "vkCreateBuffer");
    try {
        VkMemoryRequirements req{};
        vkGetBufferMemoryRequirements(device_, buffer_, &req);
        VkMemoryAllocateInfo alloc{};
        alloc.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        alloc.allocationSize = req.size;
        VkPhysicalDeviceMemoryProperties props{};
        vkGetPhysicalDeviceMemoryProperties(physical, &props);
        alloc.memoryTypeIndex = memory_type(props, req.memoryTypeBits, preferred);
        device_local_ = (props.memoryTypes[alloc.memoryTypeIndex].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) != 0;
        VkDeviceMemory memory;
        check(vkAllocateMemory(device_, &alloc, nullptr, &memory), "vkAllocateMemory");
        memory_ = memory;
        check(vkBindBufferMemory(device_, buffer_, memory_, 0), "vkBindBufferMemory");
        check(vkMapMemory(device_, memory_, 0, bytes, 0, &mapped_), "vkMapMemory");
    } catch (...) {
        vkDestroyBuffer(device_, buffer_, nullptr);
        vkFreeMemory(device_, memory_, nullptr);
        throw;
    }
}

VulkanStorage::~VulkanStorage() {
    vkUnmapMemory(device_, memory_);
    vkDestroyBuffer(device_, buffer_, nullptr);
    vkFreeMemory(device_, memory_, nullptr);
}

void VulkanStorage::upload(uint64_t offset, const void* src, uint64_t bytes) {
    std::memcpy(static_cast<char*>(mapped_) + offset, src, bytes);
}

void VulkanStorage::download(uint64_t offset, void* dst, uint64_t bytes) {
    std::memcpy(dst, static_cast<char*>(mapped_) + offset, bytes);
}

void VulkanStorage::synchronize() {
    check(vkQueueWaitIdle(queue_), "vkQueueWaitIdle");
}

}  // namespace basalt::core
