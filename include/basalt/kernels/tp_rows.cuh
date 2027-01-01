// include/basalt/kernels/tp_rows.cuh - device reads of a packed row (tp_rows.hpp).
#pragma once

#include "basalt/kernels/bf16_bits.hpp"
#include "basalt/kernels/tp_rows.hpp"

namespace basalt::kernels {

/// Eight values of a 12-bit packed row from their three code words and their group's scale.
__device__ __forceinline__ void tp_row_values8(uint3 w, float scale, float v[8]) {
    const auto at = [](uint32_t x, int up) { return (float) ((int) (x << up) >> 20); };   // the code to the top, then sign-extended
    v[0] = at(w.x, 20) * scale;
    v[1] = at(w.x, 8) * scale;
    v[2] = at(__funnelshift_r(w.x, w.y, 24), 20) * scale;
    v[3] = at(w.y, 16) * scale;
    v[4] = at(w.y, 4) * scale;
    v[5] = at(__funnelshift_r(w.y, w.z, 28), 20) * scale;
    v[6] = at(w.z, 12) * scale;
    v[7] = at(w.z, 0) * scale;
}

/// The scale of values [8 i, 8 i + 8) of the packed row at `row`.
__device__ __forceinline__ float tp_row_scale(const uint8_t* row, int width, int i) {
    return f32_from_bf16(reinterpret_cast<const uint16_t*>(row + width * 3 / 2)[i >> 2]);
}

}  // namespace basalt::kernels
