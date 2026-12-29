// src/kernels/cuda/exl3_pair_w4.cu - the multi-rate PAIR1 products with 4 warps a block: inputs of a multiple of four 128-value blocks
// (pair_v8_warps).
#include "exl3_pair_launch.cuh"

namespace basalt::kernels {
EXL3_PAIR_WARPS(4)
EXL3_PAIR_DEV_WARPS(4)
}  // namespace basalt::kernels
