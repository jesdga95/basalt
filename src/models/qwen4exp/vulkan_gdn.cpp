#include "basalt/models/qwen4exp/vulkan_gdn.hpp"

#include <stdexcept>
#include <vector>

namespace basalt::models::qwen4exp {
namespace {
constexpr size_t output_offset = (VulkanGdn::state_size + 32 + 32 + 128) * sizeof(float);
}

VulkanGdn::VulkanGdn(const core::ComputeDevice& gpu, core::VulkanArena& arena, std::string directory,
                     uint32_t capacity, std::span<const float, 32> a, std::span<const float, 32> dt,
                     std::span<const float, 128> gamma)
    : gpu_(gpu), arena_(arena), directory_(std::move(directory)), capacity_(capacity),
      conv_(arena.allocate((history_size + 12288ull * capacity) * sizeof(float), gpu.alignment)),
      recurrent_(arena.allocate(output_offset + 4096ull * capacity * sizeof(float), gpu.alignment)) {
    arena.upload(recurrent_, a.data(), a.size_bytes(), state_size * sizeof(float));
    arena.upload(recurrent_, dt.data(), dt.size_bytes(), (state_size + 32) * sizeof(float));
    arena.upload(recurrent_, gamma.data(), gamma.size_bytes(), (state_size + 64) * sizeof(float));
    reset();
}

void VulkanGdn::reset() {
    const std::vector<float> zero(state_size);
    arena_.upload(state(), zero.data(), state_size * sizeof(float));
    arena_.upload(conv_, zero.data(), history_size * sizeof(float));
    rows_ = 0;
}

double VulkanGdn::step(Slice qkvz, Slice beta_alpha, Slice filter, uint32_t rows) {
    if (!rows || rows > capacity_) throw std::invalid_argument("invalid GDN chunk");
    qkvz = arena_.slice(qkvz, 0, rows * 12288ull * sizeof(float));
    beta_alpha = arena_.slice(beta_alpha, 0, rows * 64ull * sizeof(float));
    filter = arena_.slice(filter, 0, 8192 * 4 * sizeof(float));
    double us = dispatch(gpu_, arena_, qkvz, filter, conv_, (directory_ + "/gdn_conv.spv").c_str(), 64, 1, &rows);
    us += dispatch(gpu_, arena_, conv_, beta_alpha, recurrent_, (directory_ + "/gdn_step.spv").c_str(), 32, 1, &rows);
    rows_ = rows;
    return us;
}

VulkanGdn::Slice VulkanGdn::output() const {
    if (!rows_) throw std::logic_error("no GDN output");
    return arena_.slice(recurrent_, output_offset, rows_ * 4096ull * sizeof(float));
}

}  // namespace basalt::models::qwen4exp
