// include/basalt/kernels/tp_rows10.cuh - a packed row on the device (tp_rows10.hpp): its codes, -511 .. 511, and their scales.
#pragma once

#include "basalt/kernels/bf16_bits.hpp"
#include "basalt/kernels/tp_rows10.hpp"

#include <cuda_bf16.h>

namespace basalt::kernels {

/// Four values from their codes' high bits, their low bits (the lowest 8 of `low`) and their group's scale.
__device__ __forceinline__ float4 tp_row_values(uint32_t high, uint32_t low, float scale) {
    const auto value = [=](int i) { return (float) ((int) (int8_t) (high >> 8 * i) * 4 + (int) (low >> 2 * i & 3u)) * scale; };
    return make_float4(value(0), value(1), value(2), value(3));
}

/// A group's scale from its largest magnitude: / 511 and rounded up to BF16, so no code passes 511.
__device__ __forceinline__ float tp_row_scale_of(float m) { return __bfloat162float(__float2bfloat16_ru(m * (1.0f / 511.0f))); }

/// Four values' codes: their high bits, and their low bits into `low` from bit `at` on; `inv` 1 / the group's scale, 0 for a
/// group of zeros.
__device__ __forceinline__ uint32_t tp_row_word(float4 v, float inv, uint32_t& low, int at) {
    const uint32_t c[4] = {(uint32_t) __float2int_rn(v.x * inv), (uint32_t) __float2int_rn(v.y * inv),
                           (uint32_t) __float2int_rn(v.z * inv), (uint32_t) __float2int_rn(v.w * inv)};
    low |= ((c[0] & 3u) | (c[1] & 3u) << 2 | (c[2] & 3u) << 4 | (c[3] & 3u) << 6) << at;
    return (c[0] >> 2 & 0xffu) | (c[1] >> 2 & 0xffu) << 8 | (c[2] >> 2 & 0xffu) << 16 | (c[3] >> 2 & 0xffu) << 24;
}

/// A thread's eight values: their codes' high bits, the low ones in the lowest 16 of `low`, and their group's scale; the group's
/// 32 values are held by four neighbouring threads, which call it together.
__device__ __forceinline__ uint2 tp_row_codes(float4 a, float4 b, uint32_t& low, float& scale) {
    float m = fmaxf(fmaxf(fmaxf(fabsf(a.x), fabsf(a.y)), fmaxf(fabsf(a.z), fabsf(a.w))),
                    fmaxf(fmaxf(fabsf(b.x), fabsf(b.y)), fmaxf(fabsf(b.z), fabsf(b.w))));
    const uint32_t group = 0xfu << (threadIdx.x & 28);
    m = fmaxf(m, __shfl_xor_sync(group, m, 1));
    m = fmaxf(m, __shfl_xor_sync(group, m, 2));
    scale = tp_row_scale_of(m);
    const float inv = scale > 0.f ? 1.0f / scale : 0.f;
    low = 0;
    const uint32_t x = tp_row_word(a, inv, low, 0), y = tp_row_word(b, inv, low, 8);
    return make_uint2(x, y);
}

/// The same for a thread's 16 values, a group of 32 being an even thread's and the next one's; `low` holds 32 bits.
__device__ __forceinline__ uint4 tp_row_codes16(const float4 (&v)[4], uint32_t& low, float& scale) {
    float m = 0.f;
#pragma unroll
    for (int j = 0; j < 4; ++j) m = fmaxf(m, fmaxf(fmaxf(fabsf(v[j].x), fabsf(v[j].y)), fmaxf(fabsf(v[j].z), fabsf(v[j].w))));
    m = fmaxf(m, __shfl_xor_sync(3u << (threadIdx.x & 30), m, 1));
    scale = tp_row_scale_of(m);
    const float inv = scale > 0.f ? 1.0f / scale : 0.f;
    uint32_t high[4];
    low = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) high[j] = tp_row_word(v[j], inv, low, 8 * j);
    return make_uint4(high[0], high[1], high[2], high[3]);
}

/// Four neighbouring threads' low bits together, for one 16-byte access: every thread gets all four words.
__device__ __forceinline__ uint4 tp_gather4(uint32_t low) {
    const uint32_t group = 0xfu << (threadIdx.x & 28);
    const int first = (int) (threadIdx.x & 28);
    return make_uint4(__shfl_sync(group, low, first), __shfl_sync(group, low, first + 1), __shfl_sync(group, low, first + 2),
                      __shfl_sync(group, low, first + 3));
}

/// Its reverse: each thread's word of the four the first one holds.
__device__ __forceinline__ uint32_t tp_spread4(uint4 all) {
    const uint32_t group = 0xfu << (threadIdx.x & 28);
    const int first = (int) (threadIdx.x & 28), k = (int) (threadIdx.x & 3);
    const uint32_t x = __shfl_sync(group, all.x, first), y = __shfl_sync(group, all.y, first), z = __shfl_sync(group, all.z, first),
                   w = __shfl_sync(group, all.w, first);
    return k == 0 ? x : k == 1 ? y : k == 2 ? z : w;
}

/// The low bits and the scale of values [8 i, 8 i + 8) of the packed row at `row`.
__device__ __forceinline__ uint32_t tp_row_low(const uint8_t* row, int width, int i) {
    return reinterpret_cast<const uint16_t*>(row + width)[i];
}
__device__ __forceinline__ float tp_row_scale(const uint8_t* row, int width, int i) {
    return f32_from_bf16(reinterpret_cast<const uint16_t*>(row + width + width / 4)[i >> 2]);
}

}  // namespace basalt::kernels
