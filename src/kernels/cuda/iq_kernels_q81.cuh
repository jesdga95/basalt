// src/kernels/cuda/iq_kernels_q81.cuh - the q8_1 block store of the shared expert kernels, transcribed from llama.cpp
// (quantize.cu).  Device functions only: a file that includes it compiles no kernel.
#pragma once

#include "basalt/kernels/q8_1_finite.hpp"
#include "basalt/kernels/q8_1_fm.cuh"

#include <cuda_runtime.h>

#define GGML_COMMON_DECL_CUDA
#define GGML_COMMON_IMPL_CUDA
#include "basalt/ggml/ggml_common.h"

#include <cstdint>

namespace basalt::kernels {
namespace {

// value i of a q8_1 row set (the warp holds block i / 32, lane = i % 32)
__device__ __forceinline__ void q8_1_store(const float xi, block_q8_1* __restrict__ y, const long long i) {
    float amax = fabsf(xi), sum = xi;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        sum += __shfl_xor_sync(0xffffffffu, sum, o);
    }
    const float d = q8_1_finite(amax / 127.0f);   // q8_1_finite.hpp - the same bits for every finite block
    const int8_t q = q8_1_quant(xi, d, amax);
    const long long ib = i / 32, iqs = i % 32;
    y[ib].qs[iqs] = q;
    if (iqs == 0) y[ib].ds = q8_1_ds(d, sum);
}

// q8_1_store that also returns the value's code (the same arithmetic, so the same block bits)
__device__ __forceinline__ int8_t q8_1_store_code(const float xi, block_q8_1* __restrict__ y, const long long i) {
    float amax = fabsf(xi), sum = xi;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        sum += __shfl_xor_sync(0xffffffffu, sum, o);
    }
    const float d = q8_1_finite(amax / 127.0f);
    const int8_t q = q8_1_quant(xi, d, amax);
    const long long ib = i / 32, iqs = i % 32;
    y[ib].qs[iqs] = q;
    if (iqs == 0) y[ib].ds = q8_1_ds(d, sum);
    return q;
}

// Block `i / 32` of y from x[i], by this file's arithmetic, or with LEAD by the instructions native_quantize_q8_1 compiles to
// (q8_1_fm.cuh): the bits the main card's own quantizer writes. n is a multiple of 32, so only whole warps return early.
template<bool LEAD>
__device__ __forceinline__ void q8_1_store_by(const float xi, block_q8_1* __restrict__ y, const long long i) {
    if constexpr (LEAD) q8_1_store_fm(xi, reinterpret_cast<Q81Fm*>(y), (size_t) (i / 32), (int) (i % 32));
    else q8_1_store(xi, y, i);
}

}  // namespace
}  // namespace basalt::kernels
