// src/models/glm5next/kernels/cache_rows.cuh - the `--kv int8` latent row of GLM-5.3-Flash.
//
// A row is the row's `d` values as int8 codes followed by one UE8M0 (power-of-two) scale byte per 32 values:
//     codes at row[c], the scale of the group holding c at row[d + c / 32]
// For a 512-wide MLA latent that is 528 bytes against fp32's 2048. The grouping and the byte order follow the
// DeepSeek-V4.1 cache rows (models/deepseek41/kernels/cache_rows.cuh, whose own lineage is Project Maya), so the same
// row-trait contract in basalt/kernels/mqa_chunk.cuh reads both; only the code format differs.
//
// int8 rather than E4M3 because a GLM latent row is RMS-normalised before it is cached: its values sit in one narrow
// band, where a symmetric 8-bit code keeps ~7 more bits of a typical value than E4M3's three mantissa bits. The
// power-of-two scale keeps the dequantization exact (a multiply by 2^k), which is what makes the row bit-reproducible
// against the double-precision reference the parity test runs.
#pragma once

#include <cuda_runtime.h>

#include <cstdint>

namespace basalt::models::glm5next::rows {

constexpr int kGroup = 32;   // values per scale byte (== kQ8Group in models/glm5next/cache.hpp)
static_assert(kGroup == 32, "put_q8's shuffle butterfly and the (c & 31) scale write assume a 32-lane group");

/// A row's bytes for a d-wide latent: the codes, then one scale byte per group.
constexpr int row_bytes(int d) { return d + d / kGroup; }

// 2^ceil(log2(x)) for a positive normal x
__device__ __forceinline__ float pow2_ceil(float x) {
    const uint32_t b = __float_as_uint(x);
    const int e = (int) ((b >> 23) & 0xffu) - 127 + ((b & 0x7fffffu) != 0u ? 1 : 0);
    return __uint_as_float((uint32_t) (e + 127) << 23);
}

// The largest magnitude over the `group` consecutive lanes of the warp that hold v (group a power of two up to 32).
__device__ __forceinline__ float group_amax(float v, int group) {
    float a = fabsf(v);
    for (int o = group / 2; o > 0; o >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, o));
    return a;
}

// The group's scale: the smallest power of two whose 127 multiple covers the group's largest magnitude, so every code
// lands in [-127, 127]. A floor keeps an all-zero row from dividing by zero (its codes then stay 0 at scale 2^-127).
__device__ __forceinline__ float q8_scale(float v) {
    return pow2_ceil(fmaxf(group_amax(v, kGroup), 1e-8f) * (1.0f / 127.0f));
}

/// One lane's value c of a d-wide row, the 32 lanes of a warp holding 32 consecutive values: the code at row[c], and
/// on the group's first lane that group's scale byte.
__device__ __forceinline__ void put_q8(float v, int c, int d, uint8_t* row) {
    const float s = q8_scale(v);
    const float q = rintf(fminf(fmaxf(v / s, -127.0f), 127.0f));
    row[c] = (uint8_t) (int8_t) q;
    if ((c & (kGroup - 1)) == 0) row[d + c / kGroup] = (uint8_t) (__float_as_uint(s) >> 23);
}

/// n values from `codes` (little-endian int8 codes) times their group's scale.
template <int n>
__device__ __forceinline__ void q8_values(uint32_t codes, uint32_t scale, float* k) {
    const float s = __uint_as_float(scale << 23);
#pragma unroll
    for (int i = 0; i < n; ++i) k[i] = (float) (int32_t) (int8_t) ((codes >> (8 * i)) & 0xffu) * s;
}

}  // namespace basalt::models::glm5next::rows
