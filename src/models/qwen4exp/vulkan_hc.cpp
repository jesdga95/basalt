#include "basalt/models/qwen4exp/vulkan_hc.hpp"

#include <stdexcept>

namespace basalt::models::qwen4exp {
namespace {
struct Shape {
    uint32_t rows, cols, inner;
    float epsilon = 1e-6f;
};
constexpr uint64_t bytes(uint32_t rows, uint32_t cols) { return uint64_t(rows) * cols * sizeof(float); }
}  // namespace

VulkanHc::VulkanHc(const core::ComputeDevice& gpu, core::VulkanArena& arena, std::string directory, uint32_t capacity)
    : gpu_(gpu), arena_(arena), directory_(std::move(directory)), capacity_(capacity),
      normalized_(arena.allocate(bytes(capacity, 8192), gpu.alignment)),
      down_(arena.allocate(bytes(capacity, 260), gpu.alignment)),
      low_(arena.allocate(bytes(capacity, 256), gpu.alignment)),
      gate_(arena.allocate(bytes(capacity, 8192), gpu.alignment)), residual_(normalized_) {}

double VulkanHc::mix(Weights w, Slice residual, Slice mixed, uint32_t rows) {
    return apply(w, residual, mixed, rows, false);
}

void VulkanHc::head(Weights w, Slice residual, Slice mixed) {
    apply(w, residual, mixed, 1, true);
}

double VulkanHc::apply(Weights w, Slice residual, Slice mixed, uint32_t rows, bool head) {
    if (pending_ || !rows || rows > capacity_ || rows > gpu_.limits.maxComputeWorkGroupCount[0] / 4)
        throw std::invalid_argument("invalid hyperconnection mix");
    residual_ = arena_.slice(residual, 0, bytes(rows, 8192));
    mixed = arena_.slice(mixed, 0, bytes(rows, 2048));
    auto run = [&](const char* name, Slice a, Slice b, Slice out, uint32_t gx, uint32_t gy, Shape shape) {
        return dispatch(gpu_, arena_, a, b, out, (directory_ + "/" + name + ".spv").c_str(), gx, gy, &shape);
    };
    double us = run("rmsnorm", residual_, arena_.slice(w.norm, 0, bytes(4, 2048)), normalized_,
                    4 * rows, 1, {4 * rows, 2048, 4});
    const uint32_t down_rows = head ? 256 : 260;
    us += run("q8_project", normalized_, arena_.slice(w.down_inject, 0, down_rows * 8192 / 32 * 34), down_,
              down_rows, rows, {rows, down_rows, 8192});
    us += dispatch(gpu_, arena_, down_, down_, low_, (directory_ + "/hc_low.spv").c_str(), 1, rows);
    us += run("q8_project", low_, arena_.slice(w.up, 0, 8192 * 256 / 32 * 34), gate_,
              8192, rows, {rows, 8192, 256});
    us += dispatch(gpu_, arena_, normalized_, gate_, mixed, (directory_ + "/hc_mix.spv").c_str(), 8, rows);
    if (!head) pending_ = rows;
    return us;
}

double VulkanHc::combine(Slice block) {
    if (!pending_) throw std::logic_error("hyperconnection combine requires a mix");
    const double us = dispatch(gpu_, arena_, arena_.slice(block, 0, bytes(pending_, 2048)), down_, residual_,
                               (directory_ + "/hc_combine.spv").c_str(), 32, pending_);
    pending_ = 0;
    return us;
}

}  // namespace basalt::models::qwen4exp
