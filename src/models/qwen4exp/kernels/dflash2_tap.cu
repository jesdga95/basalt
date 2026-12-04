// src/models/qwen4exp/kernels/dflash2_tap.cu - see the header.
#include "basalt/models/qwen4exp/kernels/dflash2_tap.hpp"

#include <cuda_runtime.h>

namespace basalt::kernels {
namespace {

__global__ void tap_kernel(const float4* __restrict__ R, int hc, int n4, float4* __restrict__ out, int64_t ld4) {
    const int64_t r = blockIdx.y;
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= n4) return;
    const float4* row = R + r * hc * n4;
    float4 s = row[c];
    for (int k = 1; k < hc; ++k) {
        const float4 v = row[(int64_t) k * n4 + c];
        s.x += v.x;
        s.y += v.y;
        s.z += v.z;
        s.w += v.w;
    }
    const float inv = 1.0f / (float) hc;
    out[r * ld4 + c] = make_float4(s.x * inv, s.y * inv, s.z * inv, s.w * inv);
}

__global__ void tap_rows_kernel(const float4* __restrict__ x, int64_t ldx4, int n4, float4* __restrict__ out, int64_t ld4) {
    const int64_t r = blockIdx.y;
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c < n4) out[r * ld4 + c] = x[r * ldx4 + c];
}

}  // namespace

void dflash2_tap(const float* R, int64_t rows, int hc, int n, float* out, int64_t ld_out, void* stream) {
    if (rows <= 0) return;
    const int n4 = n / 4;
    const dim3 grid((unsigned) ((n4 + 127) / 128), (unsigned) rows);
    tap_kernel<<<grid, 128, 0, (cudaStream_t) stream>>>(reinterpret_cast<const float4*>(R), hc, n4,
                                                         reinterpret_cast<float4*>(out), ld_out / 4);
}

void dflash2_tap_rows(const float* x, int64_t rows, int n, int64_t ld_x, float* out, int64_t ld_out, void* stream) {
    if (rows <= 0) return;
    const int n4 = n / 4;
    const dim3 grid((unsigned) ((n4 + 127) / 128), (unsigned) rows);
    tap_rows_kernel<<<grid, 128, 0, (cudaStream_t) stream>>>(reinterpret_cast<const float4*>(x), ld_x / 4, n4,
                                                              reinterpret_cast<float4*>(out), ld_out / 4);
}

}  // namespace basalt::kernels
