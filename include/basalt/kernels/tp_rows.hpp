#pragma once
// include/basalt/kernels/tp_rows.hpp - partial sums as they cross between two tensor-parallel cards: a prompt chunk's row of
// `width` FP32 values as int8 codes, then a BF16 scale per 32 values; a decode window's as 10-bit codes.
#include <cstddef>
#include <cstdint>

namespace basalt::kernels {

/// Bytes of one packed row; `width` is a multiple of 32.
#if defined(__CUDACC__)
__host__ __device__
#endif
constexpr size_t tp_row_bytes(int width) { return (size_t) width + (size_t) width / 16; }

/// Bytes of one row of 10-bit codes: their high 8 bits a byte each, their low 2 bits four a byte, then the scales; `width` is a
/// multiple of 256.
#if defined(__CUDACC__)
__host__ __device__
#endif
constexpr size_t tp_fine_row_bytes(int width) { return (size_t) width + (size_t) width / 4 + (size_t) width / 16; }

/// y [rows][width] FP32 to packed rows. A row's bytes depend on that row alone.
void tp_pack_rows(const float* y, uint8_t* out, int rows, int width, void* stream);

/// out [rows][width] = y0 + y1 (packed rows, y0 card 0's), summed in FP32 and rounded to BF16 once.
void tp_sum_rows_bf16(const uint8_t* y0, const uint8_t* y1, uint16_t* out, int rows, int width, void* stream);

}  // namespace basalt::kernels
