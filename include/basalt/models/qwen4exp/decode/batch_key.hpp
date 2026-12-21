// Pure host-side key encoding for Qwen4 batch verify CUDA graphs.
#pragma once

#include <cstdint>

namespace basalt::core {

constexpr uint64_t qwen4_bkey_encode(int rows, bool ar_off, bool cvec_on) {
    return ((uint64_t) ((uint32_t) rows & 0x3fffffffu) << 32) | (ar_off ? (1ull << 63) : 0ull) |
           (cvec_on ? (1ull << 62) : 0ull);
}

constexpr int qwen4_bkey_rows(uint64_t key) {
    return (int) ((key >> 32) & 0x3fffffffu);
}

}  // namespace basalt::core
