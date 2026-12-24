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

// ---- 10-bit codes, -511 .. 511 (tp_fine_row_bytes)

/// Four values from their codes' high bits, their low bits (the lowest 8 of `low`) and their group's scale.
__device__ __forceinline__ float4 tp_fine_values(uint32_t high, uint32_t low, float scale) {
    const auto value = [=](int i) { return (float) ((int) (int8_t) (high >> 8 * i) * 4 + (int) (low >> 2 * i & 3u)) * scale; };
    return make_float4(value(0), value(1), value(2), value(3));
}

/// The high bits of a thread's 16 values' codes, their low bits and their group's scale; a group of 32 is an even thread's and the
/// next one's, which call it together.
__device__ __forceinline__ uint4 tp_fine_codes16(const float4 (&v)[4], uint32_t& low, float& scale) {
    float m = 0.f;
#pragma unroll
    for (int j = 0; j < 4; ++j) m = fmaxf(m, fmaxf(fmaxf(fabsf(v[j].x), fabsf(v[j].y)), fmaxf(fabsf(v[j].z), fabsf(v[j].w))));
    m = fmaxf(m, __shfl_xor_sync(3u << (threadIdx.x & 30), m, 1));
    scale = __bfloat162float(__float2bfloat16_ru(m * (1.0f / 511.0f)));   // rounded up: no code passes 511
    const float inv = scale > 0.f ? 1.0f / scale : 0.f;
    uint32_t high[4];
    low = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const uint32_t c[4] = {(uint32_t) __float2int_rn(v[j].x * inv), (uint32_t) __float2int_rn(v[j].y * inv),
                               (uint32_t) __float2int_rn(v[j].z * inv), (uint32_t) __float2int_rn(v[j].w * inv)};
        high[j] = (c[0] >> 2 & 0xffu) | (c[1] >> 2 & 0xffu) << 8 | (c[2] >> 2 & 0xffu) << 16 | (c[3] >> 2 & 0xffu) << 24;
        low |= ((c[0] & 3u) | (c[1] & 3u) << 2 | (c[2] & 3u) << 4 | (c[3] & 3u) << 6) << 8 * j;
    }
    return make_uint4(high[0], high[1], high[2], high[3]);
}

/// Four neighbouring threads' words together (every thread gets all four), and the word of `all`, held by the first, for each.
__device__ __forceinline__ uint4 tp_gather4(uint32_t word) {
    const uint32_t group = 0xfu << (threadIdx.x & 28);
    const int first = (int) (threadIdx.x & 28);
    return make_uint4(__shfl_sync(group, word, first), __shfl_sync(group, word, first + 1), __shfl_sync(group, word, first + 2),
                      __shfl_sync(group, word, first + 3));
}
__device__ __forceinline__ uint32_t tp_spread4(uint4 all) {
    const uint32_t group = 0xfu << (threadIdx.x & 28);
    const int first = (int) (threadIdx.x & 28), k = (int) (threadIdx.x & 3);
    const uint32_t x = __shfl_sync(group, all.x, first), y = __shfl_sync(group, all.y, first), z = __shfl_sync(group, all.z, first),
                   w = __shfl_sync(group, all.w, first);
    return k == 0 ? x : k == 1 ? y : k == 2 ? z : w;
}

/// The scale of values [8 i, 8 i + 8) of the packed row at `row`.
__device__ __forceinline__ float tp_row_scale(const uint8_t* row, int width, int i) {
    return f32_from_bf16(reinterpret_cast<const uint16_t*>(row + width)[i >> 2]);
}

}  // namespace basalt::kernels
