#pragma once

#include "gguf_weights.hpp"
#include "basalt/core/vulkan_dispatch.hpp"

#include <algorithm>

namespace basalt::models::qwen4exp {

class VulkanWeights : public GgufWeights<core::VulkanArena> {
public:
    VulkanWeights(const core::ComputeDevice& gpu, core::VulkanArena& arena, const GgufModel& model,
                  std::string directory)
        : GgufWeights(arena, model, gpu.alignment), gpu_(gpu), shader_(std::move(directory) + "/q8_project.spv") {}

    double project(Matrix w, Slice x, Slice y, uint32_t rows) const {
        const uint64_t bytes = uint64_t(w.inner / 32) * 34 * w.cols;
        if (!w.cols || !w.inner || w.inner % 32 || bytes % 4 || bytes > UINT32_MAX)
            throw std::invalid_argument("invalid packed Q8_0 projection");
        const uint32_t shape[] = {rows, w.cols, w.inner, 0};
        const auto gx = rows == 1 ? std::min(w.cols, gpu_.limits.maxComputeWorkGroupCount[0]) : w.cols;
        const auto gy = rows == 1 ? (w.cols + gx - 1) / gx : rows;
        return dispatch(gpu_, arena_, arena_.slice(x, 0, uint64_t(rows) * w.inner * sizeof(float)),
                        arena_.slice(w.data, 0, bytes), arena_.slice(y, 0, uint64_t(rows) * w.cols * sizeof(float)),
                        shader_.c_str(), gx, gy, &shape);
    }

private:
    const core::ComputeDevice& gpu_;
    std::string shader_;
};

}  // namespace basalt::models::qwen4exp
