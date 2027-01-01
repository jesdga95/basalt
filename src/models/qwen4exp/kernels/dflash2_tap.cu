// src/models/qwen4exp/kernels/dflash2_tap.cu - see include/basalt/models/qwen4exp/kernels/dflash2_tap.hpp.
#include "basalt/models/qwen4exp/kernels/dflash2_tap.hpp"

#include "basalt/kernels/bf16_bits.hpp"
#include "basalt/log.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdlib>

namespace basalt::kernels {
namespace {

constexpr int kThreads = 128;

__device__ __forceinline__ float4 widen(float4 v) { return v; }
__device__ __forceinline__ float4 widen(ushort4 v) {
    return make_float4(f32_from_bf16(v.x), f32_from_bf16(v.y), f32_from_bf16(v.z), f32_from_bf16(v.w));
}

__device__ __forceinline__ unsigned short narrow(float v) { return __bfloat16_as_ushort(__float2bfloat16_rn(v)); }

// Columns 4c .. 4c + 3 of row r.
template <typename V4>
__device__ __forceinline__ void tap_stage(const V4* __restrict__ R, int hc, int n4, ushort4* __restrict__ out, int64_t ld4,
                                          int64_t r, int c) {
    if (c >= n4) return;
    const V4* row = R + r * hc * n4;
    float4 s = widen(row[c]);
    for (int k = 1; k < hc; ++k) {
        const float4 v = widen(row[(int64_t) k * n4 + c]);
        s.x += v.x;
        s.y += v.y;
        s.z += v.z;
        s.w += v.w;
    }
    const float inv = 1.0f / (float) hc;
    out[r * ld4 + c] = make_ushort4(narrow(s.x * inv), narrow(s.y * inv), narrow(s.z * inv), narrow(s.w * inv));
}

template <typename V4>
__global__ void tap_kernel(const V4* __restrict__ R, int hc, int n4, ushort4* __restrict__ out, int64_t ld4) {
    tap_stage(R, hc, n4, out, ld4, blockIdx.y, (int) (blockIdx.x * blockDim.x + threadIdx.x));
}

template <typename V4>
void launch(const void* R, int64_t rows, int hc, int n, uint16_t* out, int64_t ld_out, void* stream) {
    if (rows <= 0) return;
    const int n4 = n / 4;
    const dim3 grid((unsigned) ((n4 + kThreads - 1) / kThreads), (unsigned) rows);
    tap_kernel<V4><<<grid, kThreads, 0, (cudaStream_t) stream>>>((const V4*) R, hc, n4, (ushort4*) out, ld_out / 4);
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess) {
        basalt::log::error("basalt", "dflash2_tap launch: %s", cudaGetErrorString(e));
        std::exit(1);
    }
}

}  // namespace

void dflash2_tap(const float* R, int64_t rows, int hc, int n, uint16_t* out, int64_t ld_out, void* stream) {
    launch<float4>(R, rows, hc, n, out, ld_out, stream);
}

void dflash2_tap(const uint16_t* R, int64_t rows, int hc, int n, uint16_t* out, int64_t ld_out, void* stream) {
    launch<ushort4>(R, rows, hc, n, out, ld_out, stream);
}

}  // namespace basalt::kernels
