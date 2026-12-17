// include/basalt/models/qwen4exp/kernels/bf16_round.cuh - a prompt chunk's FP32 -> BF16 rounding, device code only (no
// kernel): round to nearest even on bit 16, the lowest kept bit.  The chunk's own narrowing and the control vector's
// steer of its BF16 rows both round with it, so steering the rows in place is bitwise widen, steer, narrow.
#pragma once

#include <cuda_runtime.h>

#include <cstdint>

namespace basalt::kernels {

__device__ __forceinline__ uint16_t chunk_bf16(float f) {
    uint32_t u = __float_as_uint(f);
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t) (u >> 16);
}

}  // namespace basalt::kernels
