#include "basalt/core/vulkan_dispatch.hpp"

#include <cstdint>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace basalt::core {
namespace {
struct Dispatch {
    VkDevice device;
    VkDescriptorSetLayout bindings{};
    VkDescriptorPool descriptors{};
    VkPipelineLayout layout{};
    VkShaderModule shader{};
    VkPipeline pipeline{};
    VkCommandPool commands{};
    VkQueryPool queries{};

    explicit Dispatch(VkDevice d) : device(d) {}
    Dispatch(const Dispatch&) = delete;
    Dispatch& operator=(const Dispatch&) = delete;
    ~Dispatch() {
        vkDestroyCommandPool(device, commands, nullptr);
        vkDestroyQueryPool(device, queries, nullptr);
        vkDestroyPipeline(device, pipeline, nullptr);
        vkDestroyShaderModule(device, shader, nullptr);
        vkDestroyPipelineLayout(device, layout, nullptr);
        vkDestroyDescriptorPool(device, descriptors, nullptr);
        vkDestroyDescriptorSetLayout(device, bindings, nullptr);
    }
};

std::vector<uint32_t> read_shader(const char* path) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    const std::streamoff bytes = file.tellg();
    if (bytes <= 0 || bytes % 4) throw std::runtime_error(std::string("Invalid SPIR-V file: ") + path);
    std::vector<uint32_t> words(bytes / 4);
    file.seekg(0);
    if (!file.read(reinterpret_cast<char*>(words.data()), bytes))
        throw std::runtime_error(std::string("Cannot read SPIR-V file: ") + path);
    return words;
}
}  // namespace

struct VulkanKernel::Impl {
    ComputeDevice gpu;
    Dispatch d;
    VkDescriptorSet set{};
    VkCommandBuffer cmd{};
    uint32_t bytes;
    bool submitted = false;

    Impl(const ComputeDevice& device, uint32_t size) : gpu(device), d(device.device), bytes(size) {}
};

VulkanKernel::~VulkanKernel() = default;

VulkanKernel::VulkanKernel(const ComputeDevice& gpu, const char* spirv_path, uint32_t push_bytes)
    : impl_(std::make_unique<Impl>(gpu, push_bytes)) {
    auto& d = impl_->d;
    const auto device = gpu.device;
    if (push_bytes % 4 || push_bytes > gpu.limits.maxPushConstantsSize)
        throw std::invalid_argument("invalid Vulkan push constant size");
    constexpr auto type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    VkDescriptorSetLayoutBinding bindings[3]{};
    for (uint32_t i = 0; i < 3; ++i)
        bindings[i] = {i, type, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    VkDescriptorSetLayoutCreateInfo set_info{};
    set_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    set_info.bindingCount = 3;
    set_info.pBindings = bindings;
    check_vk(vkCreateDescriptorSetLayout(device, &set_info, nullptr, &d.bindings), "vkCreateDescriptorSetLayout");

    VkDescriptorPoolSize size{type, 3};
    VkDescriptorPoolCreateInfo pool{};
    pool.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    pool.maxSets = pool.poolSizeCount = 1;
    pool.pPoolSizes = &size;
    check_vk(vkCreateDescriptorPool(device, &pool, nullptr, &d.descriptors), "vkCreateDescriptorPool");
    VkDescriptorSetAllocateInfo alloc{};
    alloc.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    alloc.descriptorPool = d.descriptors;
    alloc.descriptorSetCount = 1;
    alloc.pSetLayouts = &d.bindings;
    check_vk(vkAllocateDescriptorSets(device, &alloc, &impl_->set), "vkAllocateDescriptorSets");

    VkPipelineLayoutCreateInfo layout{};
    layout.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    VkPushConstantRange range{VK_SHADER_STAGE_COMPUTE_BIT, 0, push_bytes};
    if (push_bytes) {
        layout.pushConstantRangeCount = 1;
        layout.pPushConstantRanges = &range;
    }
    layout.setLayoutCount = 1;
    layout.pSetLayouts = &d.bindings;
    check_vk(vkCreatePipelineLayout(device, &layout, nullptr, &d.layout), "vkCreatePipelineLayout");
    const auto words = read_shader(spirv_path);
    VkShaderModuleCreateInfo shader{};
    shader.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    shader.codeSize = words.size() * sizeof(uint32_t);
    shader.pCode = words.data();
    check_vk(vkCreateShaderModule(device, &shader, nullptr, &d.shader), "vkCreateShaderModule");
    VkComputePipelineCreateInfo pipeline{};
    pipeline.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    pipeline.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    pipeline.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    pipeline.stage.module = d.shader;
    pipeline.stage.pName = "main";
    pipeline.layout = d.layout;
    check_vk(vkCreateComputePipelines(device, VK_NULL_HANDLE, 1, &pipeline, nullptr, &d.pipeline), "vkCreateComputePipelines");

    VkCommandPoolCreateInfo cmd_pool{};
    cmd_pool.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    cmd_pool.queueFamilyIndex = gpu.family;
    check_vk(vkCreateCommandPool(device, &cmd_pool, nullptr, &d.commands), "vkCreateCommandPool");
    VkCommandBufferAllocateInfo cmd_alloc{};
    cmd_alloc.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    cmd_alloc.commandPool = d.commands;
    cmd_alloc.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cmd_alloc.commandBufferCount = 1;
    check_vk(vkAllocateCommandBuffers(device, &cmd_alloc, &impl_->cmd), "vkAllocateCommandBuffers");
    if (gpu.timestamp_ns) {
        VkQueryPoolCreateInfo q{};
        q.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
        q.queryType = VK_QUERY_TYPE_TIMESTAMP;
        q.queryCount = 2;
        check_vk(vkCreateQueryPool(device, &q, nullptr, &d.queries), "vkCreateQueryPool");
    }
}

double VulkanKernel::run(VulkanArena& arena, VulkanArena::Slice a, VulkanArena::Slice b, VulkanArena::Slice out,
                         uint32_t groups_x, uint32_t groups_y, PushConstants push, VulkanArena* output_arena,
                         void (*after_submit)(void*) noexcept, void* context) {
    const auto& gpu = impl_->gpu;
    auto& d = impl_->d;
    const auto set = impl_->set;
    const auto cmd = impl_->cmd;
    if (push.size != impl_->bytes || (push.size && !push.data))
        throw std::invalid_argument("incompatible Vulkan push constants");
    if (!groups_x || !groups_y || groups_x > gpu.limits.maxComputeWorkGroupCount[0] ||
        groups_y > gpu.limits.maxComputeWorkGroupCount[1])
        throw std::invalid_argument("invalid Vulkan dispatch grid");
    auto& destination = output_arena ? *output_arena : arena;
    auto validate = [&](VulkanArena& owner, VulkanArena::Slice s) {
        (void) owner.slice(s, 0, s.size());
        if (!s.size() || s.size() > gpu.limits.maxStorageBufferRange ||
            s.offset() % gpu.limits.minStorageBufferOffsetAlignment)
            throw std::invalid_argument("invalid Vulkan storage binding");
    };
    validate(arena, a);
    validate(arena, b);
    validate(destination, out);
    const auto device = gpu.device;
    const auto buffer = arena.storage().buffer();
    constexpr auto type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    if (impl_->submitted) check_vk(vkResetCommandPool(device, d.commands, 0), "vkResetCommandPool");
    // A single write spans consecutive bindings with identical type and visibility.
    VkDescriptorBufferInfo slices[] = {{buffer, a.offset(), a.size()}, {buffer, b.offset(), b.size()},
                                       {destination.storage().buffer(), out.offset(), out.size()}};
    VkWriteDescriptorSet write{};
    write.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    write.dstSet = set;
    write.descriptorCount = 3;
    write.descriptorType = type;
    write.pBufferInfo = slices;
    vkUpdateDescriptorSets(device, 1, &write, 0, nullptr);

    VkCommandBufferBeginInfo begin{};
    begin.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    check_vk(vkBeginCommandBuffer(cmd, &begin), "vkBeginCommandBuffer");

    // Queue submission makes prior coherent host writes visible to the shader.
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, d.pipeline);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, d.layout, 0, 1, &set, 0, nullptr);
    if (push.data) vkCmdPushConstants(cmd, d.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, push.size, push.data);
    if (d.queries) {
        vkCmdResetQueryPool(cmd, d.queries, 0, 2);
        vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, d.queries, 0);
    }
    vkCmdDispatch(cmd, groups_x, groups_y, 1);
    if (d.queries) vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, d.queries, 1);
    VkMemoryBarrier readback{};
    readback.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    readback.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    readback.dstAccessMask = VK_ACCESS_HOST_READ_BIT | VK_ACCESS_SHADER_READ_BIT;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         VK_PIPELINE_STAGE_HOST_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         0, 1, &readback, 0, nullptr, 0, nullptr);
    check_vk(vkEndCommandBuffer(cmd), "vkEndCommandBuffer");
    VkSubmitInfo submit{};
    submit.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    submit.commandBufferCount = 1;
    submit.pCommandBuffers = &cmd;
    check_vk(vkQueueSubmit(gpu.queue, 1, &submit, VK_NULL_HANDLE), "vkQueueSubmit");
    if (after_submit) after_submit(context);
    arena.synchronize();
    impl_->submitted = true;
    if (!d.queries) return 0;
    uint64_t ticks[2]{};
    check_vk(vkGetQueryPoolResults(device, d.queries, 0, 2, sizeof(ticks), ticks, sizeof(uint64_t),
                                   VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT), "vkGetQueryPoolResults");
    return double(ticks[1] - ticks[0]) * gpu.timestamp_ns / 1000;
}

double dispatch(const ComputeDevice& gpu, VulkanArena& arena, VulkanArena::Slice a, VulkanArena::Slice b,
                VulkanArena::Slice out, const char* spirv_path, uint32_t groups_x, uint32_t groups_y, PushConstants push) {
    VulkanKernel kernel(gpu, spirv_path, push.size);
    return kernel.run(arena, a, b, out, groups_x, groups_y, push);
}

}  // namespace basalt::core
