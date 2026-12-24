// src/models/mistral5/kernels/bf16_split.cuh - the router needs both BF16 terms. The TP path already has the high term.
#pragma once

#include "basalt/kernels/bf16_bits.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace basalt::models::mistral5 {
namespace {

__global__ void bf16_split_kernel(const float* __restrict__ x, uint16_t* __restrict__ out, int64_t n) {
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x) {
        const float v = x[i];
        const uint16_t hi = basalt::kernels::bf16_from_f32(v);
        out[i] = hi;
        out[n + i] = __bfloat16_as_ushort(__float2bfloat16_rn(v - basalt::kernels::f32_from_bf16(hi)));
    }
}

__global__ void bf16_lo_kernel(const float* __restrict__ x, uint16_t* __restrict__ hl, int64_t n) {
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x) {
        const float hi = __uint_as_float((uint32_t) hl[i] << 16);
        hl[i] = __bfloat16_as_ushort(__float2bfloat16_rn(x[i] - hi));
    }
}

}  // namespace
}  // namespace basalt::models::mistral5
