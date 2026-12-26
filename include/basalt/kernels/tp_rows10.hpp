#pragma once
// include/basalt/kernels/tp_rows10.hpp - partial sums as they cross between two tensor-parallel cards: a row of `width` FP32
// values as 10-bit codes with a BF16 scale per 32 values.
#include <cstddef>
#include <cstdint>

namespace basalt::kernels {

/// Bytes of one packed row: the codes' high 8 bits a byte each, their low 2 bits four a byte, then the scales. `width` is a
/// multiple of 256.
#if defined(__CUDACC__)
__host__ __device__
#endif
constexpr size_t tp_row10_bytes(int width) { return (size_t) width + (size_t) width / 4 + (size_t) width / 16; }

/// y [rows][width] FP32 to packed rows. A row's bytes depend on that row alone.
void tp_pack_rows10(const float* y, uint8_t* out, int rows, int width, void* stream);

}  // namespace basalt::kernels
