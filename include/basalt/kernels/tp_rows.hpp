#pragma once
// include/basalt/kernels/tp_rows.hpp - a prompt chunk's partial sums as they cross between two tensor-parallel cards: a row of
// `width` FP32 values as 12-bit signed codes (eight in three little-endian words), then a BF16 scale per 32 values.
#include <cstddef>
#include <cstdint>

namespace basalt::kernels {

/// Bytes of one packed row; `width` is a multiple of 32.
#if defined(__CUDACC__)
__host__ __device__
#endif
constexpr size_t tp_row_bytes(int width) { return (size_t) width * 3 / 2 + (size_t) width / 16; }

/// y [rows][width] FP32 to packed rows. A row's bytes depend on that row alone.
void tp_pack_rows(const float* y, uint8_t* out, int rows, int width, void* stream);

/// out [rows][width] = y0 + y1 (packed rows, y0 card 0's), summed in FP32 and rounded to BF16 once.
void tp_sum_rows_bf16(const uint8_t* y0, const uint8_t* y1, uint16_t* out, int rows, int width, void* stream);

}  // namespace basalt::kernels
