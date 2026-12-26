// src/models/dory2/kernels/expand.cu - see expand.hpp. One thread per value; the decodes are exact, so bf16 holds them
// unless the count says otherwise.
#include "models/dory2/kernels/expand.hpp"

#include "models/dory2/matrix.hpp"

namespace basalt::models::dory2 {
namespace {

// E4M3 to float, exact: exponent 0 is subnormal m * 2^-9.
__device__ __forceinline__ float e4m3_to_f32(uint32_t b) {
    const uint32_t e = (b >> 3) & 15u, m = b & 7u;
    const float mag = e ? __uint_as_float(((e + 120u) << 23) | (m << 20)) : (float) m * 0x1p-9f;
    return (b & 0x80u) ? -mag : mag;
}

// E2M1 to float, exact: values 0, 0.5, 1, 1.5, 2, 3, 4, 6 with the sign in bit 3.
__device__ __forceinline__ float e2m1_to_f32(uint32_t n) {
    const uint32_t e = (n >> 1) & 3u, m = n & 1u;
    const float mag = e ? __uint_as_float(((e + 126u) << 23) | (m << 22)) : (float) m * 0.5f;
    return (n & 8u) ? -mag : mag;
}

// Round to nearest even; the bf16 bits of f.
__device__ __forceinline__ uint16_t f32_to_bf16(float f) {
    const uint32_t u = __float_as_uint(f);
    return (uint16_t) ((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

__device__ __forceinline__ float bf16_to_f32(uint16_t b) { return __uint_as_float((uint32_t) b << 16); }

// Value k of row r: the block's byte at 36 per 64 values (NVFP4) or 132 per 128 (MXFP8).
template <int kType>
__device__ __forceinline__ float value_of(const uint8_t* row, int64_t k) {
    if constexpr (kType == kTypeNvfp4) {
        const uint8_t* blk = row + (k >> 6) * 36;
        const int64_t v = k & 63, s = v >> 4, j = v & 15;
        const uint32_t byte = blk[4 + 8 * s + (j & 7)];
        const uint32_t code = (j >> 3) ? (byte >> 4) : (byte & 15u);
        return e2m1_to_f32(code) * e4m3_to_f32(blk[s]);
    } else {
        const uint8_t* blk = row + (k >> 7) * 132;
        const int64_t v = k & 127, s = v >> 5;
        const uint32_t d = blk[s];
        return e4m3_to_f32(blk[4 + v]) * __uint_as_float(d << 23);  // 2^(d - 127), exact for d in 1..254
    }
}

template <int kType>
__global__ void expand_kernel(const uint8_t* blocks, int64_t rows, int64_t K, uint16_t* out, int32_t* inexact) {
    constexpr int64_t kRowBytes = kType == kTypeNvfp4 ? 36 : 132;
    constexpr int64_t kVals = kType == kTypeNvfp4 ? 64 : 128;
    const int64_t n = rows * K, stride = (int64_t) gridDim.x * blockDim.x;
    const int64_t row_bytes = K / kVals * kRowBytes;
    int32_t bad = 0;
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        const int64_t r = i / K, k = i - r * K;
        const float f = value_of<kType>(blocks + r * row_bytes, k);
        const uint16_t b = f32_to_bf16(f);
        out[i] = b;
        bad += bf16_to_f32(b) != f;
    }
    if (bad) atomicAdd(inexact, bad);
}

template <int kType>
void launch(const void* blocks, int64_t rows, int64_t K, uint16_t* out, int32_t* inexact, cudaStream_t stream) {
    const int64_t n = rows * K;
    const int64_t grid = (n + 255) / 256 < 4096 ? (n + 255) / 256 : 4096;
    expand_kernel<kType><<<(unsigned) grid, 256, 0, stream>>>(static_cast<const uint8_t*>(blocks), rows, K, out, inexact);
}

}  // namespace

bool expand_bf16(int type, const void* blocks, int64_t rows, int64_t K, uint16_t* out, int32_t* inexact, cudaStream_t stream) {
    if (!blocks || !out || !inexact || rows < 1 || K < 1) return false;
    if (type == kTypeNvfp4) {
        if (K % 64) return false;
        if (cudaMemsetAsync(inexact, 0, sizeof(int32_t), stream) != cudaSuccess) return false;
        launch<kTypeNvfp4>(blocks, rows, K, out, inexact, stream);
    } else if (type == kTypeMxfp8) {
        if (K % 128) return false;
        if (cudaMemsetAsync(inexact, 0, sizeof(int32_t), stream) != cudaSuccess) return false;
        launch<kTypeMxfp8>(blocks, rows, K, out, inexact, stream);
    } else {
        return false;
    }
    return true;
}

namespace {

__global__ void scale_rows_kernel(float* y, int64_t ldy, int64_t n_cols, int n_rows, const float* scale) {
    const float s = *scale;
    const int64_t total = n_cols * n_rows, stride = (int64_t) gridDim.x * blockDim.x;
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < total; i += stride) {
        const int64_t t = i / n_cols, c = i - t * n_cols;
        y[t * ldy + c] *= s;
    }
}

}  // namespace

bool scale_rows(float* y, int64_t ldy, int64_t n_cols, int n_rows, const float* scale, cudaStream_t stream) {
    if (!y || !scale || n_cols < 1 || n_rows < 1 || ldy < n_cols) return false;
    const int64_t total = n_cols * n_rows;
    const int64_t grid = (total + 255) / 256 < 4096 ? (total + 255) / 256 : 4096;
    scale_rows_kernel<<<(unsigned) grid, 256, 0, stream>>>(y, ldy, n_cols, n_rows, scale);
    return true;
}

}  // namespace basalt::models::dory2
