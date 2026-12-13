// src/models/inkling2/dspark_internal.hpp - constants and helpers the DSpark translation units share.
#pragma once

#include "models/inkling2/dspark.hpp"

#include <cstddef>
#include <cstdint>

namespace basalt::models::inkling2 {

constexpr int kE = kWidth;
constexpr int kQ = kHeads * kHeadDim;      // 3072
constexpr int kKV = kKvHeads * kHeadDim;   // 1024
constexpr uint64_t kKvScaleBytes = (uint64_t) kKvHeads * (kHeadDim / 64) * 2;   // a cell's int8 scales, K or V
constexpr int kFrRing = 32;                // positions whose Markov context the ring keeps
constexpr int kSlice = 8;                  // rows of one commit step (MMVQ's widest)
constexpr int kRingExtra = 64;             // a sliding-window layer's ring: its window, a block and a window's rows past it

inline int64_t ring_cells(const DsparkGeometry& d) { return (int64_t) d.window + kRingExtra; }
inline int64_t full_cells(int64_t context) { return context + kDsBlock; }

void ws_need(const DsparkGeometry& d, size_t& partial, size_t& tickets);

}  // namespace basalt::models::inkling2
