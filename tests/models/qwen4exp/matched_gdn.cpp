#include "vulkan_dispatch.hpp"
#include "matched_gdn_fixture.hpp"

void matched_gdn_parity(const ComputeDevice& gpu, const std::string& directory) {
    VulkanArena arena(16 << 20, gpu.physical, gpu.device, gpu.queue);
    basalt::core::VulkanKernel kernel(gpu, (directory + "/matched_gdn_split.spv").c_str(), 0);
    basalt::core::VulkanKernel batch(gpu, (directory + "/matched_gdn_chunk.spv").c_str(), sizeof(uint32_t));
    const auto input = arena.allocate(12 * (8192 + 64) * sizeof(float), gpu.alignment);
    const auto output = arena.allocate(12 * 4096 * sizeof(float), gpu.alignment);
    auto single = [&](auto x, auto state, auto y) {
        arena.upload(input, x.data(), x.size_bytes());
        const double us = kernel.run(arena, input, state, output, 32, 1);
        arena.download(output, y.data(), y.size_bytes());
        return us;
    };
    check_matched_gdn(arena, gpu.alignment, single);
    check_gdn_chunk(arena, gpu.alignment, single, [&](auto x, auto state, auto y, uint32_t rows) {
        arena.upload(input, x.data(), x.size_bytes());
        batch.run(arena, input, state, output, 32, 1, &rows);
        arena.download(output, y.data(), y.size_bytes());
    });
    basalt::core::VulkanKernel verify(gpu, (directory + "/matched_gdn_verify.spv").c_str(), sizeof(uint32_t));
    check_gdn_verification(arena, gpu.alignment, single, [&](auto x, auto states, auto y, uint32_t bank) {
        arena.upload(input, x.data(), x.size_bytes());
        verify.run(arena, input, states, output, 32, 1, &bank);
        arena.download(output, y.data(), y.size_bytes());
    });
}
