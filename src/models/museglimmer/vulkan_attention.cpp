#include "basalt/models/museglimmer/vulkan_attention.hpp"

#include <cmath>
#include <stdexcept>

namespace basalt::models::museglimmer {
namespace {
struct Span {
    uint32_t start, rows, capacity, window;
};

struct PrepArgs {
    uint32_t rows, rot;
    float eps, scale;
};

constexpr uint64_t floats(uint32_t rows, uint32_t width) { return uint64_t(rows) * width * sizeof(float); }
}  // namespace

VulkanAttention::VulkanAttention(const core::ComputeDevice& gpu, core::VulkanArena& arena, const std::string& directory,
                                 Slice cache, uint32_t capacity, uint32_t window, Format format)
    : gpu_(gpu), arena_(arena), directory_(directory), format_(format),
      cache_(arena.slice(cache, 0, 2ull * capacity * cell_bytes(format))),
      capacity_(capacity), window_(window) {
    if (!capacity || window > capacity || cache_.size() > gpu.limits.maxStorageBufferRange)
        throw std::invalid_argument("invalid KV cache size");
    // Largest concurrent allocation is attention's query, weights and max reduction.
    constexpr uint32_t shared_bytes = 3 * kHeadDim * sizeof(float);
    if (gpu.limits.maxComputeSharedMemorySize < shared_bytes || gpu.limits.maxComputeWorkGroupInvocations < kHeadDim ||
        gpu.limits.maxComputeWorkGroupSize[0] < kHeadDim)
        throw std::invalid_argument("insufficient compute resources for attention");
}

void VulkanAttention::validate_append(uint32_t rows) const {
    // A whole chunk lands before the first query reads its oldest visible key.
    if (!rows || rows > gpu_.limits.maxComputeWorkGroupCount[1] || rows > UINT32_MAX - kHeadDim - position_ ||
        (window_ ? rows > capacity_ - window_ + 1 : rows > capacity_ - position_))
        throw std::out_of_range("attention chunk exceeds cache or context");
}

double VulkanAttention::append(Slice kv, uint32_t rows) {
    validate_append(rows);
    const Span args{position_, rows, capacity_, window_};
    kv = arena_.slice(kv, 0, floats(rows, 2 * kv_width));
    const auto shader = directory_ + (format_ == Format::Q4_0 ? "/muse_kv_write_q4.spv" : "/muse_kv_write.spv");
    const double us = dispatch(gpu_, arena_, kv, kv, cache_, shader.c_str(), 4, rows, &args);
    position_ += rows;
    return us;
}

double VulkanAttention::attend(Slice qgate, Slice out, uint32_t rows) const {
    if (!rows || rows > position_ || (window_ && rows > capacity_ - window_ + 1))
        throw std::out_of_range("attention prefix unavailable");
    const Span args{position_ - rows, rows, capacity_, window_};
    const auto shader = directory_ + (format_ == Format::Q4_0 ? "/muse_attention_q4.spv" : "/muse_attention.spv");
    return dispatch(gpu_, arena_, arena_.slice(qgate, 0, floats(rows, 2 * width)), cache_,
                    arena_.slice(out, 0, floats(rows, width)), shader.c_str(),
                    kMaxHeads, rows, &args);
}

void VulkanAttention::forward(Slice qgkv, Slice angles, Slice scratch, Slice out, uint32_t rows,
                              float eps, float q_scale) {
    validate_append(rows);
    if (!(eps > 0) || !std::isfinite(eps) || !(q_scale > 0) || !std::isfinite(q_scale))
        throw std::invalid_argument("invalid attention normalization");
    const PrepArgs args{rows, window_ ? kHeadDim / 2u : 0u, eps, q_scale / std::sqrt(float(kHeadDim))};
    const auto bytes = floats(rows, row_width);
    const auto qbytes = floats(rows, 2 * width);
    scratch = arena_.slice(scratch, 0, bytes);
    out = arena_.slice(out, 0, floats(rows, width));
    dispatch(gpu_, arena_, arena_.slice(qgkv, 0, bytes), arena_.slice(angles, 0, floats(rows, kHeadDim)),
             scratch, (directory_ + "/muse_prepare.spv").c_str(), kMaxHeads + 2, rows, &args);
    append(arena_.slice(scratch, qbytes, bytes - qbytes), rows);
    try {
        attend(arena_.slice(scratch, 0, qbytes), out, rows);
    } catch (...) {
        position_ -= rows;
        throw;
    }
}
}  // namespace basalt::models::museglimmer
