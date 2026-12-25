// include/basalt/kernels/tp_rows.cuh - device reads of a packed row (tp_rows.hpp).
#pragma once

#include "basalt/kernels/bf16_bits.hpp"
#include "basalt/kernels/tp_rows.hpp"

namespace basalt::kernels {

/// Four values of a packed row from their code word and their group's scale.
__device__ __forceinline__ float4 tp_row_values(uint32_t codes, float scale) {
    return make_float4((float) (int8_t) codes * scale, (float) (int8_t) (codes >> 8) * scale, (float) (int8_t) (codes >> 16) * scale,
                       (float) (int8_t) (codes >> 24) * scale);
}

/// The scale of values [8 i, 8 i + 8) of the packed row at `row`.
__device__ __forceinline__ float tp_row_scale(const uint8_t* row, int width, int i) {
    return f32_from_bf16(reinterpret_cast<const uint16_t*>(row + width)[i >> 2]);
}

}  // namespace basalt::kernels
