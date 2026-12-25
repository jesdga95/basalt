// src/kernels/cuda/gdn_window_1024.hpp - the decode window's kernels at hidden size 1024, compiled in a .cu of their own
// (gdn_window.cu has the other widths and every launch).
#pragma once

#include "basalt/kernels/gdn_window.hpp"
#include "basalt/kernels/window_segs.hpp"

#include <cstddef>

namespace basalt::kernels::gdn1024 {

using RecFn = void (*)(DecRecArgs, int);
using SegFn = void (*)(DecRecArgs, const SegRow*, size_t, const SegDst*, size_t, size_t);
using GatesFn = void (*)(DecRecArgs, int, float*);

/// The kernels of windows of up to max_t rows (2, 4, 8 or 16): dec_gdn_rec, its split form and its segments.
RecFn rec(int max_t);
RecFn rec_split(int max_t);
SegFn rec_seg(int max_t);
/// Windows of 17 to 32 rows, on sizeof(RecSmem<4, 32>) bytes of dynamic shared memory.
RecFn rec_tree32();
/// dec_gdn_gates, without or with an adapter's sums added.
GatesFn gates(bool added);

}  // namespace basalt::kernels::gdn1024
