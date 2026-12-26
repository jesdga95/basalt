// src/models/mistral5/kernels/q8_1_put.cuh - a q8_1 code written from a warp of 32 consecutive values, the bits of
// basalt::kernels::native_quantize_q8_1: the glue kernels that feed a product leave its codes beside their output.
#pragma once

#include "basalt/kernels/q8_1_warp.cuh"

#include <cuda_fp16.h>

#include <cstdint>

namespace basalt::models::mistral5 {

struct Q81 {   // a q8_1 block, as native_quantize_q8_1 writes it
    half2 ds;
    int8_t qs[32];
};
static_assert(sizeof(Q81) == 36, "q8_1 block");

/// Value i of a q8_1 row set from the warp's lanes, lane l holding value i - i % 32 + l (every lane calls it).
__device__ __forceinline__ void q8_1_put(float xi, Q81* y, int64_t i) {
    Q81& block = y[i / 32];
    basalt::kernels::q8_1_warp(xi, &block.ds, block.qs, int(i % 32));
}

}  // namespace basalt::models::mistral5
