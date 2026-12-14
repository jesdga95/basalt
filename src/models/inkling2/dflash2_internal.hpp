// src/models/inkling2/dflash2_internal.hpp - constants and helpers the DFlash 2 translation units share.
#pragma once

#include "models/inkling2/dflash2.hpp"

#include <cstddef>
#include <cstdint>

namespace basalt::models::inkling2 {

constexpr int kE = kWidth;
constexpr int kSoloCommitMax = 16;
constexpr int kRingExtra = 64;

inline uint64_t q8_bytes(uint64_t rows, uint64_t n_in) { return rows * (n_in / 32) * 34; }

inline int64_t ring_cells(const Dflash2Geometry& d) { return (int64_t) d.window + kRingExtra; }

void ws_need(const Dflash2Geometry& d, size_t& partial, size_t& tickets);

}  // namespace basalt::models::inkling2
