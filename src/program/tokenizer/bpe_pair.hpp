#pragma once

#include <cstddef>
#include <cstdint>

namespace basalt::program {

inline uint64_t pair_key(int32_t left, int32_t right) { return ((uint64_t) (uint32_t) left << 32) | (uint32_t) right; }

inline size_t pair_slot(uint64_t key, uint64_t mask) { return (size_t) (((key * 0x9E3779B97F4A7C15ull) >> 24) & mask); }

}  // namespace basalt::program
