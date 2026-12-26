#pragma once

#include <cstdint>

namespace basalt::models::mistral5::tp_weights {

constexpr int kTypeF32 = 0;
constexpr int kTypeBF16 = 30;
constexpr int kTypeMxfp8 = 46;

inline uint64_t mx8_bytes(int64_t rows, int64_t K) { return (uint64_t) rows * (uint64_t) (K / 128) * 132; }

}  // namespace basalt::models::mistral5::tp_weights
