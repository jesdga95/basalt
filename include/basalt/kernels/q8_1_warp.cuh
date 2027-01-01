// One warp writes one consecutive Q8_1 block. Every lane must participate.
#pragma once

#include "basalt/kernels/q8_1_finite.hpp"

namespace basalt::kernels {

__device__ __forceinline__ void q8_1_warp(float xi, half2* ds, int8_t* codes, int lane) {
    float amax = fabsf(xi), sum = xi;
#pragma unroll
    for (int o = 16; o; o >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        sum += __shfl_xor_sync(0xffffffffu, sum, o);
    }
    const float d = basalt::kernels::q8_1_finite(amax / 127.0f);
    codes[lane] = basalt::kernels::q8_1_quant(xi, d, amax);
    if (lane == 0) *ds = basalt::kernels::q8_1_ds(d, sum);
}

}  // namespace basalt::kernels
