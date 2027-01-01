// Packed Engram row codecs implemented by the normalization kernels.
#pragma once
#include <cstdint>

namespace basalt::models::hy4flash {

constexpr uint32_t engram_row_bytes(int type, int width) {
    if (width <= 0 || width > 128) return 0;
    if (type == 43) return (uint32_t) width;
    if (width % 32) return 0;
    if (type == 6) return (uint32_t) (width / 32 * 22);
    if (type == 8) return (uint32_t) (width / 32 * 34);
    return 0;
}

}  // namespace basalt::models::hy4flash
