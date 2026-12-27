// src/models/mistral5/kernels/vision.cu - the image encoder's glue between its cuBLAS products
// (basalt/models/mistral5/kernels.hpp). A block per row where a row reduces, its sums in a fixed order.
#include "basalt/models/mistral5/kernels.hpp"

#include "vision/attention.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

namespace basalt::models::mistral5 {
namespace {

constexpr int kThreads = 256;

void check(const char* what) {
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string("mistral5 ") + what + ": " + cudaGetErrorString(e));
}

__device__ __forceinline__ uint16_t to_f16(float v) {
    return __half_as_ushort(__float2half_rn(v));
}

// A block's sum, the warps' partial sums added in warp order.
__device__ float block_sum(float v, float* red) {
#pragma unroll
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    if (lane == 0) red[warp] = v;
    __syncthreads();
    float t = 0.f;
    for (int i = 0; i < (int) (blockDim.x >> 5); ++i) t += red[i];
    __syncthreads();
    return t;
}

__global__ void patches_kernel(const float* planar, int gx, int gy, int patch, float* out) {
    const int r = blockIdx.x, py = r / gx, px = r % gx;
    const int W = gx * patch, H = gy * patch, per = patch * patch;
    for (int i = threadIdx.x; i < 3 * per; i += blockDim.x) {
        const int c = i / per, ky = (i % per) / patch, kx = i % patch;
        out[(size_t) r * 3 * per + i] = planar[((size_t) c * H + py * patch + ky) * W + px * patch + kx];
    }
}

__device__ void rms_f16_stage(const float* x, const float* w, int n, float eps, uint16_t* out, int row) {
    __shared__ float red[32];
    const float* xr = x + (size_t) row * n;
    float ss = 0.f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) ss += xr[i] * xr[i];
    const float inv = rsqrtf(block_sum(ss, red) / (float) n + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) out[(size_t) row * n + i] = to_f16(xr[i] * inv * w[i]);
}

__global__ void rms_f16_kernel(const float* x, const float* w, int n, float eps, uint16_t* out) {
    rms_f16_stage(x, w, n, eps, out, blockIdx.x);
}

// A block transposes a patch to head-major order. Q and K share each pair's rotation across heads.
__device__ void qkv_row(const float2* qkv, int rows, int gx, int heads, float theta, __half2* q, __half2* k,
                        __half2* v, int r) {
    constexpr int D = kVisionHeadDim, pairs = D / 2;
    static_assert(kThreads % pairs == 0);
    const int width = heads * pairs;
    const float2* src = qkv + (size_t) r * 3 * width;
    const int i = threadIdx.x % pairs;
    const int m = i < pairs / 2 ? 2 * i : 2 * (i - pairs / 2) + 1;
    const float f = (float) pow((double) theta, -2.0 * m / D);
    float sn, cs;
    sincosf((float) (i < pairs / 2 ? r / gx : r % gx) * f, &sn, &cs);
    for (int j = threadIdx.x; j < width; j += kThreads) {
        const float2 a = src[j], b = src[width + j], c = src[2 * width + j];
        const size_t at = ((size_t) (j / pairs) * rows + r) * pairs + i;
        q[at] = __floats2half2_rn(a.x * cs - a.y * sn, a.x * sn + a.y * cs);
        k[at] = __floats2half2_rn(b.x * cs - b.y * sn, b.x * sn + b.y * cs);
        v[at] = __floats2half2_rn(c.x, c.y);
    }
}

__global__ void qkv_rope_kernel(const float2* qkv, int rows, int gx, int heads, float theta, __half2* q, __half2* k,
                                __half2* v) {
    qkv_row(qkv, rows, gx, heads, theta, q, k, v, blockIdx.x);
}

namespace attn = basalt::vision::attention;

__global__ void __launch_bounds__(128) attention_kernel(const __half* q, const __half* k, const __half* v, __half* out,
                                                        int n, int begin, int end, float scale_log2) {
    constexpr int D = kVisionHeadDim;
    attn::run<D, D>(q, k, v, out, n, gridDim.y, blockIdx.y, begin + blockIdx.x * attn::BQ, end,
                    0, n, begin, scale_log2);
}

__device__ void swiglu_stage(const float* gu, int f, uint16_t* out, int r) {
    const float* row = gu + (size_t) r * 2 * f;
    for (int i = threadIdx.x; i < f; i += blockDim.x) {
        const float g = row[i];
        out[(size_t) r * f + i] = to_f16(g / (1.f + __expf(-g)) * row[f + i]);
    }
}

__global__ void swiglu_kernel(const float* gu, int f, uint16_t* out) {
    swiglu_stage(gu, f, out, blockIdx.x);
}

__global__ void unfold2_kernel(const uint16_t* x, int gx, int w, uint16_t* out) {
    const int mr = blockIdx.x, mx = gx / 2, by = mr / mx, bx = mr % mx;
    for (int i = threadIdx.x; i < 4 * w; i += blockDim.x) {
        const int c = i / 4, ky = (i % 4) / 2, kx = i % 2;
        out[(size_t) mr * 4 * w + i] = x[((size_t) (2 * by + ky) * gx + 2 * bx + kx) * w + c];
    }
}

__device__ void gelu_stage(const float* x, int64_t count, uint16_t* out, int block) {
    for (int64_t i = (int64_t) block * blockDim.x + threadIdx.x; i < count; i += (int64_t) gridDim.x * blockDim.x) {
        const float v = x[i];
        const float t = tanhf(0.7978845608028654f * (v + 0.044715f * v * v * v));
        out[i] = to_f16(0.5f * v * (1.f + t));
    }
}

__global__ void gelu_kernel(const float* x, int64_t count, uint16_t* out) {
    gelu_stage(x, count, out, blockIdx.x);
}

}  // namespace

void v_patches(const float* planar, int gx, int gy, int patch, float* out, void* stream) {
    patches_kernel<<<gx * gy, kThreads, 0, (cudaStream_t) stream>>>(planar, gx, gy, patch, out);
    check("v_patches");
}

void v_rms_f16(const float* x, const float* w, int rows, int n, float eps, uint16_t* out, void* stream) {
    rms_f16_kernel<<<rows, kThreads, 0, (cudaStream_t) stream>>>(x, w, n, eps, out);
    check("v_rms_f16");
}

void v_qkv_rope(const float* qkv, int rows, int gx, int heads, float theta, uint16_t* q, uint16_t* k, uint16_t* v,
                void* stream) {
    qkv_rope_kernel<<<rows, kThreads, 0, (cudaStream_t) stream>>>((const float2*) qkv, rows, gx, heads, theta,
                                                                  (__half2*) q, (__half2*) k, (__half2*) v);
    check("v_qkv_rope");
}

void v_attention(const uint16_t* q, const uint16_t* k, const uint16_t* v, uint16_t* out, int n, int heads, int begin,
                 int end, void* stream) {
    const dim3 grid((end - begin + attn::BQ - 1) / attn::BQ, heads);
    const float scale = (1.f / std::sqrt((float) kVisionHeadDim)) * 1.4426950408889634f;
    attention_kernel<<<grid, 128, 0, (cudaStream_t) stream>>>((const __half*) q, (const __half*) k, (const __half*) v,
                                                            (__half*) out, n, begin, end, scale);
    check("v_attention");
}

void v_swiglu(const float* gu, int rows, int f, uint16_t* out, void* stream) {
    swiglu_kernel<<<rows, kThreads, 0, (cudaStream_t) stream>>>(gu, f, out);
    check("v_swiglu");
}

void v_unfold2(const uint16_t* x, int gx, int gy, int w, uint16_t* out, void* stream) {
    unfold2_kernel<<<(gx / 2) * (gy / 2), kThreads, 0, (cudaStream_t) stream>>>(x, gx, w, out);
    check("v_unfold2");
}

void v_gelu_f16(const float* x, int64_t count, uint16_t* out, void* stream) {
    gelu_kernel<<<(unsigned) std::min<int64_t>((count + kThreads - 1) / kThreads, 4096), kThreads, 0, (cudaStream_t) stream>>>(
        x, count, out);
    check("v_gelu_f16");
}

}  // namespace basalt::models::mistral5
