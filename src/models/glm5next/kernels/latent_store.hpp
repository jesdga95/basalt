// src/models/glm5next/kernels/latent_store.hpp - write a window's latent rows into an int8 cache.
//
// The fp32 path appends with a plain device-to-device copy (the rows are already contiguous); `--kv int8` needs a
// rounding pass, which is this. One warp per row, each lane taking 32 consecutive values per step so the group scale
// is a warp reduction.
#pragma once

#include <cuda_runtime.h>

#include <cstdint>

namespace basalt::models::glm5next {

/// Rows `first_row .. first_row + n_rows - 1` of `rows` (row_bytes(d) bytes apart) get the rows of `src`
/// ([n_rows][d] floats), quantized to int8 with a power-of-two scale per 32 values. d must be a multiple of 32.
void latent_store_q8(const float* src, uint8_t* rows, int64_t first_row, int n_rows, int d, cudaStream_t stream);

}  // namespace basalt::models::glm5next
