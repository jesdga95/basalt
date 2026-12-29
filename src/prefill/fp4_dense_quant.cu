// src/prefill/fp4_dense_quant.cu - single-pass and fused add-norm NVFP4 quantizers for prefill::fp4_dense.
#include "basalt/prefill/fp4_dense.hpp"
#include "fp4_dense_quant.hpp"

#include "basalt/log.hpp"
#include "basalt/throw.hpp"

#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>

namespace basalt::prefill::fp4_dense {
namespace {

constexpr int kBT = 256;
constexpr int kScaleTileBytes = kBT * 16;

int64_t padded(int64_t tokens) { return (tokens + kBT - 1) / kBT * kBT; }

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "fp4 dense: %s: %s", what, cudaGetErrorString(e));
        throw_runtime("fp4 dense: %s: %s", what, cudaGetErrorString(e));
    }
}

__device__ __forceinline__ unsigned f32_to_e2m1_nibble(float x) {
    const unsigned sign = (x < 0.0f) ? 8u : 0u;
    const float a = fabsf(x);
    unsigned code;
    if (a <= 0.25f) code = 0u;        // 0.0 (even, tie 0.25 -> 0.0)
    else if (a < 0.75f) code = 1u;    // 0.5 (odd, tie 0.75 -> 1.0)
    else if (a <= 1.25f) code = 2u;   // 1.0 (even, tie 1.25 -> 1.0)
    else if (a < 1.75f) code = 3u;    // 1.5 (odd, tie 1.75 -> 2.0)
    else if (a <= 2.5f) code = 4u;    // 2.0 (even, tie 2.5 -> 2.0)
    else if (a < 3.5f) code = 5u;     // 3.0 (odd, tie 3.5 -> 4.0)
    else if (a <= 5.0f) code = 6u;    // 4.0 (even, tie 5.0 -> 4.0)
    else code = 7u;                   // 6.0 (satfinite)
    return sign | code;
}

__device__ __forceinline__ unsigned short cvt_e2m1x2_rn_sat(float lo, float hi) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    unsigned short c;
    asm("{ .reg .b8 t; cvt.rn.satfinite.e2m1x2.f32 t, %2, %1; cvt.u16.u8 %0, t; }"
        : "=h"(c) : "f"(lo), "f"(hi));
    return c;
#else
    return (unsigned short) (f32_to_e2m1_nibble(lo) | (f32_to_e2m1_nibble(hi) << 4));
#endif
}

__device__ __forceinline__ void quant_group(int64_t r, int b, int cols, int64_t tile_base, uint8_t* codes, uint8_t* srow,
                                            const float (&v)[16], float m, float g, float inv_g) {
    const __nv_fp8_storage_t sb = __nv_cvt_float_to_fp8(m * inv_g * (1.0f / 6.0f), __NV_SATFINITE, __NV_E4M3);
    const float sd = __half2float(__half(__nv_cvt_fp8_to_halfraw(sb, __NV_E4M3)));
    const float sd_g = sd * g;
    const float raw_inv = sd_g > 0.0f ? 1.0f / sd_g : 0.0f;
    const float inv = isfinite(raw_inv) ? raw_inv : 0.0f;
    uint32_t w2[2] = {0, 0};
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const unsigned short c = cvt_e2m1x2_rn_sat(v[2 * j] * inv, v[2 * j + 1] * inv);
        w2[j >> 2] |= (uint32_t) (c & 0xff) << (8 * (j & 3));
    }
    *reinterpret_cast<uint2*>(codes + r * (cols / 2) + 8 * b) = make_uint2(w2[0], w2[1]);
    srow[(tile_base + b / 16) * kScaleTileBytes + (b & 15)] = (uint8_t) sb;
}

// Fused post-sublayer residual add-norm and optional next-sublayer RMSNorm + NVFP4 quantize stage.
// Holds the updated residual row in 16-byte-aligned shared memory so the next-sublayer norm and quantization
// avoid re-reading x from global memory while preserving exact reduction orders:
// T_POST=256 (STATIC_G=true) matches 256-thread FMA add_norm + static-scale rms_norm_quantize;
// T_POST=1024 (STATIC_G=false) matches 1024-thread add_norm + dynamic-scale rms_norm_quantize.
template <int T_POST, bool STATIC_G>
__device__ __forceinline__ void add_norm_rms_quantize_stage(
    int64_t r, int tid, float* sx, float* part, float* s_scalar,
    float* __restrict__ x, const float* __restrict__ y,
    const float* __restrict__ w_post, float eps_post,
    const float* __restrict__ w_next, float eps_next,
    uint8_t* __restrict__ codes, uint8_t* __restrict__ scales,
    float* __restrict__ gs, const float* __restrict__ fixed_g,
    int cols, int64_t rows) {
    const int lane = tid & 31, warp = tid >> 5;
    const int nb = cols / 16, ktiles = cols / 256;
    const int64_t tile_base = (r / kBT) * ktiles;
    uint8_t* srow = scales ? scales + (r % kBT) * 16 : nullptr;
    if (r >= rows) {
        if (w_next) {
            for (int kt = tid; kt < ktiles; kt += T_POST)
                *reinterpret_cast<uint4*>(srow + (tile_base + kt) * kScaleTileBytes) = make_uint4(0, 0, 0, 0);
        }
        return;
    }
    float* xr = x + r * cols;
    const float* yr = y + r * cols;

    // 1. Post-sublayer residual add-norm
    const int n_elem = (cols - tid + T_POST - 1) / T_POST;
    float ss_y = 0.0f;
    if constexpr (T_POST == 256) {
        constexpr int kH = 32;
        float wv[kH], yv[kH], xv[kH];
#pragma unroll
        for (int j = 0; j < kH; ++j) {
            const int idx = tid + j * T_POST;
            if (j < n_elem) {
                wv[j] = w_post[idx];
                yv[j] = yr[idx];
                xv[j] = xr[idx];
                ss_y = __fmaf_rn(yv[j], yv[j], ss_y);
            }
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) ss_y += __shfl_xor_sync(0xffffffffu, ss_y, o);
        if (lane == 0) part[warp] = ss_y;
        __syncthreads();
        if (tid == 0) {
            float s = 0.0f;
            for (int i = 0; i < T_POST / 32; ++i) s += part[i];
            s_scalar[0] = 1.0f / sqrtf(s / (float) cols + eps_post);
        }
        __syncthreads();
        const float inv_post = s_scalar[0];
#pragma unroll
        for (int j = 0; j < kH; ++j) {
            if (j < n_elem) {
                const int idx = tid + j * T_POST;
                const float v = __fmaf_rn(__fmul_rn(yv[j], inv_post), wv[j], xv[j]);
                xr[idx] = v;
                sx[idx] = v;
            }
        }
    } else {
        constexpr int kH = 8;
        float wv[kH], yv[kH], xv[kH];
#pragma unroll
        for (int j = 0; j < kH; ++j) {
            const int idx = tid + j * T_POST;
            if (j < n_elem) {
                wv[j] = w_post[idx];
                yv[j] = yr[idx];
                xv[j] = xr[idx];
                ss_y += yv[j] * yv[j];
            }
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) ss_y += __shfl_xor_sync(0xffffffffu, ss_y, o);
        if (lane == 0) part[warp] = ss_y;
        __syncthreads();
        if (tid == 0) {
            float s = 0.0f;
            for (int i = 0; i < T_POST / 32; ++i) s += part[i];
            s_scalar[0] = 1.0f / sqrtf(s / (float) cols + eps_post);
        }
        __syncthreads();
        const float inv_post = s_scalar[0];
#pragma unroll
        for (int j = 0; j < kH; ++j) {
            if (j < n_elem) {
                const int idx = tid + j * T_POST;
                const float v = xv[j] + yv[j] * inv_post * wv[j];
                xr[idx] = v;
                sx[idx] = v;
            }
        }
    }
    if (!w_next) return;
    __syncthreads();

    // 2. Next-sublayer RMSNorm reduction in warp 0 from shared memory (quantize_kernel's exact 32-lane order)
    if (tid < 32) {
        float ss = 0.0f;
        for (int b = lane; b < nb; b += 32) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float4 v = *reinterpret_cast<const float4*>(sx + 16 * b + 4 * i);
                ss = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, ss))));
            }
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
        if (lane == 0) s_scalar[0] = rsqrtf(ss / (float) cols + eps_next);
    }
    __syncthreads();
    const float inv_next = s_scalar[0];

    // 3. Quantize each 16-value group directly from shared memory
    if constexpr (STATIC_G) {
        const float g = *fixed_g;
        if (tid == 0) gs[r] = g;
        const float raw_inv_g = g > 0.0f ? 1.0f / g : 0.0f;
        const float inv_g = isfinite(raw_inv_g) ? raw_inv_g : 0.0f;
        for (int b = tid; b < nb; b += T_POST) {
            float v[16];
            float m = 0.0f;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float4 xv4 = *reinterpret_cast<const float4*>(sx + 16 * b + 4 * i);
                const float4 wn4 = *reinterpret_cast<const float4*>(w_next + 16 * b + 4 * i);
                const float v0 = xv4.x * inv_next * wn4.x;
                const float v1 = xv4.y * inv_next * wn4.y;
                const float v2 = xv4.z * inv_next * wn4.z;
                const float v3 = xv4.w * inv_next * wn4.w;
                v[4 * i] = v0; v[4 * i + 1] = v1; v[4 * i + 2] = v2; v[4 * i + 3] = v3;
                m = fmaxf(m, fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))));
            }
            quant_group(r, b, cols, tile_base, codes, srow, v, m, g, inv_g);
        }
    } else {
        // cols <= kAddNormMaxCols (8192) implies nb <= 512 <= T_POST (1024), so each active thread holds one group in registers.
        float v[16];
        float m = 0.0f;
        if (tid < nb) {
            const int b = tid;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float4 xv4 = *reinterpret_cast<const float4*>(sx + 16 * b + 4 * i);
                const float4 wn4 = *reinterpret_cast<const float4*>(w_next + 16 * b + 4 * i);
                const float v0 = xv4.x * inv_next * wn4.x;
                const float v1 = xv4.y * inv_next * wn4.y;
                const float v2 = xv4.z * inv_next * wn4.z;
                const float v3 = xv4.w * inv_next * wn4.w;
                v[4 * i] = v0; v[4 * i + 1] = v1; v[4 * i + 2] = v2; v[4 * i + 3] = v3;
                m = fmaxf(m, fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))));
            }
        }
        float wmx = m;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) wmx = fmaxf(wmx, __shfl_xor_sync(0xffffffffu, wmx, o));
        if (lane == 0) part[warp] = wmx;
        __syncthreads();
        if (tid == 0) {
            float amax = 0.0f;
            for (int w = 0; w < T_POST / 32; ++w) amax = fmaxf(amax, part[w]);
            s_scalar[1] = amax * (1.0f / (6.0f * 448.0f));
        }
        __syncthreads();
        const float g = s_scalar[1];
        if (tid == 0) gs[r] = g;
        if (tid < nb) {
            const float raw_inv_g = g > 0.0f ? 1.0f / g : 0.0f;
            const float inv_g = isfinite(raw_inv_g) ? raw_inv_g : 0.0f;
            quant_group(r, tid, cols, tile_base, codes, srow, v, m, g, inv_g);
        }
    }
}

template <int T_POST, bool STATIC_G>
__global__ void __launch_bounds__(T_POST) add_norm_rms_quantize_exact_kernel(
    float* __restrict__ x, const float* __restrict__ y,
    const float* __restrict__ w_post, float eps_post,
    const float* __restrict__ w_next, float eps_next,
    uint8_t* __restrict__ codes, uint8_t* __restrict__ scales,
    float* __restrict__ gs, const float* __restrict__ fixed_g,
    int cols, int64_t rows) {
    extern __shared__ __align__(16) float sx[];
    __shared__ float part[32];
    __shared__ float s_scalar[2];
    add_norm_rms_quantize_stage<T_POST, STATIC_G>(
        (int64_t) blockIdx.x, (int) threadIdx.x, sx, part, s_scalar,
        x, y, w_post, eps_post, w_next, eps_next, codes, scales, gs, fixed_g, cols, rows);
}

// Single-pass register-resident FP32 -> NVFP4 quantizer stage (one block per row, one thread per 16-value group).
__device__ __forceinline__ void quantize_1pass_stage(int64_t r, int b, int nthreads, float* part,
                                                     float& s_g, const float* __restrict__ x, uint8_t* __restrict__ codes,
                                                     uint8_t* __restrict__ scales, float* __restrict__ gs,
                                                     int cols, int64_t ld, int64_t rows) {
    const int lane = b & 31, warp = b >> 5, nwarps = nthreads >> 5;
    const int ktiles = cols / 256;
    const int64_t tile_base = (r / kBT) * ktiles;
    uint8_t* srow = scales + (r % kBT) * 16;
    if (r >= rows) {
        for (int kt = b; kt < ktiles; kt += nthreads)
            *reinterpret_cast<uint4*>(srow + (tile_base + kt) * kScaleTileBytes) = make_uint4(0, 0, 0, 0);
        return;
    }
    const float* xr = x + r * ld + 16 * b;
    float v[16];
    float m = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float4 f = *reinterpret_cast<const float4*>(xr + 4 * i);
        v[4 * i] = f.x; v[4 * i + 1] = f.y; v[4 * i + 2] = f.z; v[4 * i + 3] = f.w;
        m = fmaxf(m, fmaxf(fmaxf(fabsf(f.x), fabsf(f.y)), fmaxf(fabsf(f.z), fabsf(f.w))));
    }
    float wmx = m;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) wmx = fmaxf(wmx, __shfl_xor_sync(0xffffffffu, wmx, o));
    if (lane == 0) part[warp] = wmx;
    __syncthreads();
    if (b == 0) {
        float amax = 0.0f;
        for (int w = 0; w < nwarps; ++w) amax = fmaxf(amax, part[w]);
        const float g = amax * (1.0f / (6.0f * 448.0f));
        s_g = g;
        gs[r] = g;
    }
    __syncthreads();
    const float g = s_g;
    const float raw_inv_g = g > 0.0f ? 1.0f / g : 0.0f;
    const float inv_g = isfinite(raw_inv_g) ? raw_inv_g : 0.0f;
    quant_group(r, b, cols, tile_base, codes, srow, v, m, g, inv_g);
}

__global__ void quantize_1pass_kernel(const float* __restrict__ x, uint8_t* __restrict__ codes,
                                      uint8_t* __restrict__ scales, float* __restrict__ gs,
                                      int cols, int64_t ld, int64_t rows) {
    __shared__ float part[32];
    __shared__ float s_g;
    quantize_1pass_stage((int64_t) blockIdx.x, (int) threadIdx.x, (int) blockDim.x, part, s_g,
                         x, codes, scales, gs, cols, ld, rows);
}

void validate_add_norm_args(const float* x, const float* y, const float* w_next, const void* act, const float* gs,
                            int64_t cols, const char* what) {
    const auto al16 = [](const void* p) { return (reinterpret_cast<uintptr_t>(p) & 15) == 0; };
    if (cols <= 0 || cols % 256 || cols > kAddNormMaxCols || !al16(x) || !al16(y) ||
        (w_next && (!act || !gs || !al16(w_next) || !al16(act)))) {
        basalt::log::error("basalt", "fp4 dense: %s invalid shape or alignment (cols=%lld)", what, (long long) cols);
        throw_invalid("fp4 dense: %s invalid shape or alignment", what);
    }
}

}  // namespace

namespace detail {

void launch_quantize_1pass(const float* x, uint8_t* codes, uint8_t* scales, float* gs, int64_t rows, int64_t cols,
                           int64_t ld, void* stream) {
    const unsigned threads = (unsigned) (cols / 16);
    quantize_1pass_kernel<<<(unsigned) padded(rows), threads, 0, (cudaStream_t) stream>>>(
        x, codes, scales, gs, (int) cols, ld, rows);
    ck(cudaGetLastError(), "quantize");
}

}  // namespace detail

void add_norm_rms_quantize_static(float* x, const float* y, const float* w_post, float eps_post, const float* w_next,
                                  float eps_next, int64_t rows, int64_t cols, const float* input_scale, void* act,
                                  float* gs, void* stream) {
    if (rows <= 0) return;
    if (!w_next || !input_scale) {
        basalt::log::error("basalt", "fp4 dense: add_norm_rms_quantize_static requires w_next and input_scale");
        throw_invalid("fp4 dense: add_norm_rms_quantize_static requires w_next and input_scale");
    }
    validate_add_norm_args(x, y, w_next, act, gs, cols, "add_norm_rms_quantize_static");
    uint8_t* codes = (uint8_t*) act;
    uint8_t* scales = codes + (size_t) rows * (size_t) (cols / 2);
    const size_t smem = (size_t) cols * sizeof(float);
    add_norm_rms_quantize_exact_kernel<256, true><<<(unsigned) padded(rows), 256, smem, (cudaStream_t) stream>>>(
        x, y, w_post, eps_post, w_next, eps_next, codes, scales, gs, input_scale, (int) cols, rows);
    ck(cudaGetLastError(), "add_norm_rms_quantize_static");
}

void add_norm_rms_quantize(float* x, const float* y, const float* w_post, float eps_post, const float* w_next,
                           float eps_next, int64_t rows, int64_t cols, void* act, float* gs, void* stream) {
    if (rows <= 0) return;
    validate_add_norm_args(x, y, w_next, act, gs, cols, "add_norm_rms_quantize");
    uint8_t* codes = w_next ? (uint8_t*) act : nullptr;
    uint8_t* scales = codes ? codes + (size_t) rows * (size_t) (cols / 2) : nullptr;
    const unsigned grid = (unsigned) (w_next ? padded(rows) : rows);
    const size_t smem = (size_t) cols * sizeof(float);
    add_norm_rms_quantize_exact_kernel<1024, false><<<grid, 1024, smem, (cudaStream_t) stream>>>(
        x, y, w_post, eps_post, w_next, eps_next, codes, scales, gs, nullptr, (int) cols, rows);
    ck(cudaGetLastError(), "add_norm_rms_quantize");
}

}  // namespace basalt::prefill::fp4_dense
