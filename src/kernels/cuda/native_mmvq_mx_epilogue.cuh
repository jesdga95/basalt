// src/kernels/cuda/native_mmvq_mx_epilogue.cuh - the GEMV epilogue that folds the next step into the product: the
// clamped ReLU^2 + Q8_1 codes of an up projection (native_mxfp8_mmvq_relu2_q8_1).
#pragma once

#include "basalt/kernels/q8_1_finite.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace basalt::kernels::mx_epi {

#if defined(__CUDACC__)
/// The clamped ReLU^2 of x (cap * tanh(x / cap) above 0, squared; 0 at or below 0 and for NaN), quantized into the q8_1
/// block `blk` (36 bytes: half2 (d, sum) then 32 codes) from a warp, lane l holding value l: native_quantize_q8_1's
/// block arithmetic (amax and sum over the warp's xor tree, q8_1_finite scale) on the activation's exact IEEE bits.
__device__ __forceinline__ void relu2_q8_1_warp(float xi, float cap, uint8_t* blk, int lane) {
    float r = 0.0f;
    if (xi > 0.0f) {
        const float v = fmaxf(cap * tanhf(xi / cap), 0.0f);
        r = v * v;
    }
    float amax = fabsf(r), sum = r;
#pragma unroll
    for (int o = 16; o; o >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        sum += __shfl_xor_sync(0xffffffffu, sum, o);
    }
    const float d = q8_1_finite(amax / 127.0f);
    blk[4 + lane] = (uint8_t) q8_1_quant(r, d, amax);
    if (lane == 0) *reinterpret_cast<half2*>(blk) = q8_1_ds(d, sum);
}
#endif

}  // namespace basalt::kernels::mx_epi
