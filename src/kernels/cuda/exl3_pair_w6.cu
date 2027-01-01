// src/kernels/cuda/exl3_pair_w6.cu - the multi-rate PAIR1 products with 6 warps a block: inputs of a multiple of six 128-value blocks
// (pair_v8_warps).
#include "exl3_pair_launch.cuh"

namespace basalt::kernels {
EXL3_PAIR_WARPS(6)
}  // namespace basalt::kernels
