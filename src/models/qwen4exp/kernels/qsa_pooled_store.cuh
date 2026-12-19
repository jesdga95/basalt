#pragma once

#include "basalt/models/qwen4exp/kernels/qsa.hpp"
#include <cuda_fp16.h>

namespace basalt::kernels {

// The row address uses 32-bit words for both layouts. Only the final pooled value is rounded.
template <int D>
__device__ __forceinline__ void qsa_store_pooled(float* row, int stride, int d, float value) {
    if (qsa_pooled_fp16(D, stride))
        reinterpret_cast<__half*>(row)[d] = __float2half_rn(value);
    else
        row[d] = value;
}

}  // namespace basalt::kernels
