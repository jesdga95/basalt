// src/kernels/cuda/exl3_pair_w8.cu - the multi-rate PAIR1 products with 8 warps a block: every other input width
// (pair_v8_warps).
#include "exl3_pair_launch.cuh"

namespace basalt::kernels {
EXL3_PAIR_WARPS(8)
}  // namespace basalt::kernels
