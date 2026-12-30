#pragma once

#include <cstddef>
#include <cstdint>

namespace basalt::kernels::cpu::stq_pair {

inline uint32_t rotl32(uint32_t v, uint32_t r) { return (v << r) | (v >> (32 - r)); }

// pair-major tile (kt, nt) of a matrix: [OT/2][IT][2][n] u16, so a tile is 2 n bytes
inline const uint8_t* tile_at(const uint8_t* w, int n, int n_in, int kt, int nt) {
    const int it = n_in / 16;
    return w + (size_t) ((nt / 2) * it + kt) * 4 * n + (size_t) (nt % 2) * 2 * n;
}

}  // namespace basalt::kernels::cpu::stq_pair
