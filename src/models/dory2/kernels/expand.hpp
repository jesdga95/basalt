// src/models/dory2/kernels/expand.hpp - NVFP4 and MXFP8 weight blocks expanded to BF16 rows, for the window GEMM's BF16
// products. Block layouts: matrix.hpp's ggml types (NVFP4 36 bytes per 64 values, MXFP8 132 bytes per 128 values).
#pragma once

#include <cuda_runtime.h>

#include <cstdint>

namespace basalt::models::dory2 {

/// out[r][k] (bf16, rows x K) = the block value of row r, value k, without the matrix scale: an E2M1 code times its E4M3
/// group scale (NVFP4), or an E4M3 code times 2^(d - 127) (MXFP8). *inexact (device int32, set by the call) counts the
/// values bf16 does not hold exactly. False, with nothing launched, for a type or shape it does not take.
bool expand_bf16(int type, const void* blocks, int64_t rows, int64_t K, uint16_t* out, int32_t* inexact, cudaStream_t stream);

/// y[t * ldy + c] *= *scale for t < n_rows, c < n_cols (scale a device float); the padding is untouched. False, with
/// nothing launched, for a null pointer or a bad shape.
bool scale_rows(float* y, int64_t ldy, int64_t n_cols, int n_rows, const float* scale, cudaStream_t stream);

}  // namespace basalt::models::dory2
