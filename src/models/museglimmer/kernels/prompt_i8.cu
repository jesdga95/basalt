// src/models/museglimmer/kernels/prompt_i8.cu - the int8 forms of a prompt chunk's weights and gated rows (prompt_i8.hpp).
#include "basalt/models/museglimmer/prompt_i8.hpp"

#include "basalt/kernels/nvfp4_planes.hpp"
#include "basalt/kernels/silu.cuh"
#include "basalt/log.hpp"
#include "basalt/prefill/i8_gemm.hpp"
#include "basalt/prefill/i8_rows.cuh"

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cstdlib>

namespace basalt::models::museglimmer {

namespace i8 = basalt::prefill::i8;

namespace {
void ck(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e == cudaSuccess) return;
    basalt::log::error("basalt museglimmer", "%s: %s", what, cudaGetErrorString(e));
    std::exit(1);
}

// twice an E2M1 magnitude (0, .5, 1, 1.5, 2, 3, 4, 6), a nibble a code
__device__ __forceinline__ float e2m1x2(unsigned c) {
    const float v = (float) ((0xC8643210u >> (4 * (c & 7u))) & 15u);
    return (c & 8u) ? -v : v;
}

// one block a row, a thread a group of 16 values
__global__ void __launch_bounds__(256) planes_to_i8_kernel(const uint8_t* __restrict__ w, const float* __restrict__ ts, int64_t rows,
                                                           int64_t K, int8_t* __restrict__ codes, float* __restrict__ scales) {
    __shared__ float red[8];
    const int64_t r = blockIdx.x;
    const int ng = (int) (K / 16);
    const uint8_t* const row = w + r * (K / 2);
    const uint8_t* const gs = w + kernels::nvfp4p::scale_offset(rows, K);
    const auto scale_of = [&](int g) { return __half2float(__half(__nv_cvt_fp8_to_halfraw((__nv_fp8_storage_t) gs[kernels::nvfp4p::scale_index(r, g, K)], __NV_E4M3))); };
    float m = 0.f;
    for (int g = threadIdx.x; g < ng; g += blockDim.x) {
        const uint2 c = *reinterpret_cast<const uint2*>(row + g * 8);
        unsigned top = 0;   // the largest magnitude code: they order as the values
#pragma unroll
        for (int j = 0; j < 8; ++j) top = max(top, max((c.x >> (4 * j)) & 7u, (c.y >> (4 * j)) & 7u));
        m = fmaxf(m, e2m1x2(top) * scale_of(g));
    }
    m = i8::block_amax<256>(m, red);
    const float inv = i8::row_inv(m);
    for (int g = threadIdx.x; g < ng; g += blockDim.x) {
        const uint2 c = *reinterpret_cast<const uint2*>(row + g * 8);
        const float f = scale_of(g) * inv;
        uint32_t o[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const unsigned h = (j < 2 ? c.x : c.y) >> (16 * (j & 1));
            uint32_t v = 0;
#pragma unroll
            for (int b = 0; b < 4; ++b) v |= ((uint32_t) __float2int_rn(e2m1x2(h >> (4 * b)) * f) & 0xffu) << (8 * b);
            o[j] = v;
        }
        *reinterpret_cast<uint4*>(codes + r * K + g * 16) = make_uint4(o[0], o[1], o[2], o[3]);
    }
    if (threadIdx.x == 0) scales[r] = m * 0.5f / 127.f * *ts;   // (the codes were doubled)
}

__global__ void __launch_bounds__(256) swiglu_i8_kernel(const __nv_bfloat16* __restrict__ g, const __nv_bfloat16* __restrict__ u,
                                                        int8_t* __restrict__ codes, float* __restrict__ scales, int64_t width) {
    __shared__ float red[8];
    const int64_t r = blockIdx.x;
    const auto at = [&](int64_t i) -> float2 {
        const float2 gv = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(g + r * width + i));
        const float2 uv = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(u + r * width + i));
        return make_float2(kernels::silu_quotient(gv.x) * uv.x, kernels::silu_quotient(gv.y) * uv.y);
    };
    float m = 0.f;
    for (int64_t i = 2 * threadIdx.x; i < width; i += 2 * blockDim.x) {
        const float2 v = at(i);
        m = fmaxf(m, fmaxf(fabsf(v.x), fabsf(v.y)));
    }
    m = i8::block_amax<256>(m, red);
    const float inv = i8::row_inv(m);
    for (int64_t i = 4 * threadIdx.x; i < width; i += 4 * blockDim.x) {
        const float2 a = at(i), b = at(i + 2);
        i8::codes4(codes + r * width + i, a.x, a.y, b.x, b.y, inv);
    }
    if (threadIdx.x == 0) scales[r] = i8::row_scale(m);
}
}  // namespace

bool prompt_i8() {
    int dev = 0, major = 0;
    return cudaGetDevice(&dev) == cudaSuccess && cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess && major == 8;
}

void planes_to_i8(const void* w, const float* tensor_scale, int64_t rows, int64_t K, int8_t* codes, float* scales, void* stream) {
    planes_to_i8_kernel<<<(unsigned) rows, 256, 0, (cudaStream_t) stream>>>(static_cast<const uint8_t*>(w), tensor_scale, rows, K, codes, scales);
    ck("the weights' int8 rows");
}

void swiglu_i8(const uint16_t* g, const uint16_t* u, void* plane, int64_t n, int64_t width, void* stream) {
    swiglu_i8_kernel<<<(unsigned) n, 256, 0, (cudaStream_t) stream>>>(reinterpret_cast<const __nv_bfloat16*>(g), reinterpret_cast<const __nv_bfloat16*>(u),
                                                                      static_cast<int8_t*>(plane), i8::plane_scales(plane, n, width), width);
    ck("the gated rows");
}

}  // namespace basalt::models::museglimmer
