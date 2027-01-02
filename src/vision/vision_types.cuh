// src/vision/vision_types.cuh - the 16-bit element type the vision kernels turn float activations into.
// Blackwell builds use BF16; the sm_75 (Turing) vision build uses F16, whose tensor cores the card has.
#pragma once

#include <cuda_fp16.h>
#include <cuda_bf16.h>

#if defined(BASALT_VISION_SM75)
using v16 = __half;
using v16_2 = __half2;
__host__ __device__ __forceinline__ v16 vision_f2v(float x) { return __float2half_rn(x); }
__host__ __device__ __forceinline__ float vision_v2f(v16 x) { return __half2float(x); }
__host__ __device__ __forceinline__ v16_2 vision_f2v2(float a, float b) { return __floats2half2_rn(a, b); }
#else
using v16 = __nv_bfloat16;
using v16_2 = __nv_bfloat162;
__host__ __device__ __forceinline__ v16 vision_f2v(float x) { return __float2bfloat16_rn(x); }
__host__ __device__ __forceinline__ float vision_v2f(v16 x) { return __bfloat162float(x); }
__host__ __device__ __forceinline__ v16_2 vision_f2v2(float a, float b) { return __floats2bfloat162_rn(a, b); }
#endif
