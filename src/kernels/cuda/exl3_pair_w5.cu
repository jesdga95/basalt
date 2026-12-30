// src/kernels/cuda/exl3_pair_w5.cu - the multi-rate PAIR1 products with 5 warps a block: inputs of a multiple of five 128-value blocks
// (pair_v8_warps).
#include "exl3_pair_launch.cuh"

namespace basalt::kernels {
EXL3_PAIR_WARPS(5)
EXL3_PAIR_DEV_WARPS(5)
}  // namespace basalt::kernels
