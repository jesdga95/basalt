#pragma once

#include "basalt/core/vulkan_dispatch.hpp"
#include "basalt/models/museglimmer/kernels.hpp"

namespace basalt::models::museglimmer {

// One layer of one conversation. Cached keys and values occupy separate contiguous
// planes in the same arena. Reset invalidates the prefix without clearing storage.
class VulkanAttention {
public:
    using Slice = core::VulkanArena::Slice;
    static constexpr uint32_t width = kMaxHeads * kHeadDim;
    static constexpr uint32_t kv_width = 2 * kHeadDim;
    static constexpr uint32_t row_width = 2 * (width + kv_width);
    enum class Format { Int8, Q4_0 };
    static constexpr uint32_t cell_bytes(Format format) {
        return format == Format::Q4_0 ? kv_width / 32 * 18 : kv_cell_bytes(KvType::I8, 2, kHeadDim);
    }

    VulkanAttention(const core::ComputeDevice& gpu, core::VulkanArena& arena, const std::string& directory,
                    Slice cache, uint32_t capacity, uint32_t window, Format format = Format::Int8);
    VulkanAttention(const VulkanAttention&) = delete;
    VulkanAttention& operator=(const VulkanAttention&) = delete;

    uint32_t position() const { return position_; }
    void reset() { position_ = 0; }
    // Angles are one row of precombined cosine/sine pairs per position.
    void forward(Slice qgkv, Slice angles, Slice scratch, Slice out, uint32_t rows, float eps, float q_scale);
    // A prepared prefix can be written in chunks before the first query.
    double append(Slice kv, uint32_t rows);
    double attend(Slice qgate, Slice out, uint32_t rows) const;

private:
    void validate_append(uint32_t rows) const;
    const core::ComputeDevice gpu_;
    core::VulkanArena& arena_;
    const std::string directory_;
    const Format format_;
    const Slice cache_;
    const uint32_t capacity_, window_;
    uint32_t position_ = 0;
};

}  // namespace basalt::models::museglimmer
