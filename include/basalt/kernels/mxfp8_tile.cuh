#pragma once

#include <cstdint>

namespace basalt::kernels {

// Tiles in [output row / 16][K / 512] order. Each row contributes four block_mxfp8 payloads
// and four scale words, in their original order. Both planes support aligned 16-byte loads.
struct alignas(16) Mxfp8Tile {
    static constexpr int rows = 16, cols = 512;
    uint32_t codes[rows][cols / 4];
    uint32_t scales[rows][cols / 128];
};
static_assert(sizeof(Mxfp8Tile) == 16 * 4 * 132);

}  // namespace basalt::kernels
