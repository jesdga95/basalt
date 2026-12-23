// include/basalt/kernels/tp_rows.cuh - device reads of a packed row (tp_rows.hpp).
#pragma once

#include "basalt/kernels/bf16_bits.hpp"
#include "basalt/kernels/tp_rows.hpp"

#include <cuda_bf16.h>

namespace basalt::kernels {

/// Four values of a packed row from their code word and their group's scale.
__device__ __forceinline__ float4 tp_row_values(uint32_t codes, float scale) {
    return make_float4((float) (int8_t) codes * scale, (float) (int8_t) (codes >> 8) * scale, (float) (int8_t) (codes >> 16) * scale,
                       (float) (int8_t) (codes >> 24) * scale);
}

/// A group's scale from its largest magnitude: / 127 and rounded up to BF16, so no code passes 127.
__device__ __forceinline__ float tp_row_scale_of(float m) { return __bfloat162float(__float2bfloat16_ru(m * (1.0f / 127.0f))); }

/// Four values' codes; `inv` 1 / the group's scale, 0 for a group of zeros.
__device__ __forceinline__ uint32_t tp_row_word(float4 v, float inv) {
    const auto code = [inv](float f) { return (uint32_t) (__float2int_rn(f * inv) & 0xff); };
    return code(v.x) | code(v.y) << 8 | code(v.z) << 16 | code(v.w) << 24;
}

/// The codes of a thread's eight values and their group's scale; the group's 32 values are held by four neighbouring threads,
/// which call it together.
__device__ __forceinline__ uint2 tp_row_codes(float4 a, float4 b, float& scale) {
    float m = fmaxf(fmaxf(fmaxf(fabsf(a.x), fabsf(a.y)), fmaxf(fabsf(a.z), fabsf(a.w))),
                    fmaxf(fmaxf(fabsf(b.x), fabsf(b.y)), fmaxf(fabsf(b.z), fabsf(b.w))));
    const uint32_t group = 0xfu << (threadIdx.x & 28);
    m = fmaxf(m, __shfl_xor_sync(group, m, 1));
    m = fmaxf(m, __shfl_xor_sync(group, m, 2));
    scale = tp_row_scale_of(m);
    const float inv = scale > 0.f ? 1.0f / scale : 0.f;
    return make_uint2(tp_row_word(a, inv), tp_row_word(b, inv));
}

/// The same for a thread's 16 values, a group of 32 being an even thread's and the next one's.
__device__ __forceinline__ uint4 tp_row_codes16(const float4 (&v)[4], float& scale) {
    float m = 0.f;
#pragma unroll
    for (int j = 0; j < 4; ++j) m = fmaxf(m, fmaxf(fmaxf(fabsf(v[j].x), fabsf(v[j].y)), fmaxf(fabsf(v[j].z), fabsf(v[j].w))));
    m = fmaxf(m, __shfl_xor_sync(3u << (threadIdx.x & 30), m, 1));
    scale = tp_row_scale_of(m);
    const float inv = scale > 0.f ? 1.0f / scale : 0.f;
    return make_uint4(tp_row_word(v[0], inv), tp_row_word(v[1], inv), tp_row_word(v[2], inv), tp_row_word(v[3], inv));
}

/// The scale of values [8 i, 8 i + 8) of the packed row at `row`.
__device__ __forceinline__ float tp_row_scale(const uint8_t* row, int width, int i) {
    return f32_from_bf16(reinterpret_cast<const uint16_t*>(row + width)[i >> 2]);
}

}  // namespace basalt::kernels
