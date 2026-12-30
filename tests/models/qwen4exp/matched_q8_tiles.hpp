#pragma once

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <span>
#include <stdexcept>
#include <vector>

namespace basalt::models::qwen4exp::matched {

// One workgroup owns eight rows. For each block its 64 lanes read
// consecutive words of signed codes. The original FP16 scales follow
// the codes in the same block-major order. No padding or requantization.
template<class Arena>
void upload_q8_tiles(Arena& arena, typename Arena::Slice dst, uint64_t offset,
                     std::span<const std::byte> src, uint32_t inner, uint32_t rows) {
    const size_t blocks = inner / 32;
    const size_t stride = blocks * 34;
    if (!inner || inner % 2048 || !rows || rows % 8 || src.size() != rows * stride)
        throw std::invalid_argument("invalid tiled Q8_0 shape");
    // Bound scratch even for the vocabulary projection.
    constexpr size_t chunk = 512;
    std::vector<std::byte> scratch(std::min<size_t>(chunk, rows) * stride);
    for (size_t first = 0; first < rows; first += chunk) {
        const size_t count = std::min(chunk, rows - first);
        for (size_t tile = 0; tile < count; tile += 8) {
            auto* codes = scratch.data() + tile * stride;
            auto* scales = codes + blocks * 8 * 32;
            for (size_t k = 0; k < blocks; ++k) {
                for (size_t j = 0; j < 8; ++j) {
                    const auto* block = src.data() + (first + tile + j) * stride + k * 34;
                    std::memcpy(codes + (k * 8 + j) * 32, block + 2, 32);
                    std::memcpy(scales + (k * 8 + j) * 2, block, 2);
                }
            }
        }
        arena.upload(dst, scratch.data(), count * stride, offset + first * stride);
    }
}

}  // namespace basalt::models::qwen4exp::matched
