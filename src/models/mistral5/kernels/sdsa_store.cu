// src/models/mistral5/kernels/sdsa_store.cu - SDSA KV cache stores (FP8, INT8, BF16), optional
// dual-write BF16 shadow stores (sink + chunk/tail ring), and async prompt-chunk tail commit.
#include "basalt/kernels/pdl.hpp"
#include "basalt/models/mistral5/kernels.hpp"
#include "sdsa_shadow.cuh"

#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <stdexcept>
#include <string>

namespace basalt::models::mistral5 {
namespace {

namespace bk = ::basalt::kernels;

void check_store(const char* what) {
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string("mistral5 ") + what + ": " + cudaGetErrorString(e));
}

__device__ __forceinline__ float store_warp_max(float v) {
#pragma unroll
    for (int o = 16; o; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

__device__ __forceinline__ float store_pow2_scale(float amax) {
    const float s = amax / 448.0f;
    if (s == 0.0f) return 0.0f;
    const uint32_t b = __float_as_uint(s);
    return __uint_as_float((b + 0x7FFFFFu) & 0x7F800000u);
}

__device__ __forceinline__ uint8_t store_to_e4m3(float x) {
    return (uint8_t) __nv_cvt_float_to_fp8(x, __NV_SATFINITE, __NV_E4M3);
}

__device__ float store_fp8_group(const float (&x)[4], uint8_t* codes, int lane) {
    float a = 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i) a = fmaxf(a, fabsf(x[i]));
    const float s = store_pow2_scale(store_warp_max(a));
    const float inv = s == 0.0f ? 0.0f : 1.0f / s;
#pragma unroll
    for (int i = 0; i < 4; ++i) codes[lane + 32 * i] = store_to_e4m3(x[i] * inv);
    return s;
}

__device__ float store_int8_group(const float (&x)[4], uint8_t* codes, int lane) {
    float a = 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i) a = fmaxf(a, fabsf(x[i]));
    const float s = store_warp_max(a) / 127.0f;
    const float inv = s == 0.0f ? 0.0f : 1.0f / s;
#pragma unroll
    for (int i = 0; i < 4; ++i) codes[lane + 32 * i] = (uint8_t) (int8_t) fmaxf(-127.0f, fminf(127.0f, rintf(x[i] * inv)));
    return s;
}

// A warp per (row, group of 128): groups 0, 1 the key's, 2, 3 the value's.
template <bool SHADOW>
__device__ void kv_store_stage(const float* __restrict__ k, const float* __restrict__ v, int64_t ld,
                               const int32_t* __restrict__ pos, int rows, uint8_t* __restrict__ cache, int64_t cs,
                               int fmt, SdsaShadow sh) {
    const int r = (int) blockIdx.x, g = (int) threadIdx.x >> 5, lane = (int) threadIdx.x & 31;
    const float* src = (g < 2 ? k : v) + (size_t) r * ld + (g & 1) * 128;
    float x[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) x[i] = src[lane + 32 * i];
    const KvFmt f = (KvFmt) fmt;
    const int32_t p = pos[r];
    uint8_t* row = cache + (size_t) p * cs;
    if (f == KvFmt::Bf16) {
        uint16_t* b = reinterpret_cast<uint16_t*>(row) + g * 128;
#pragma unroll
        for (int i = 0; i < 4; ++i) b[lane + 32 * i] = float_to_bf16_bits(x[i]);
        return;
    }
    const float s = f == KvFmt::Fp8 ? store_fp8_group(x, row + g * 128, lane) : store_int8_group(x, row + g * 128, lane);
    if (lane == 0) reinterpret_cast<float*>(row + 2 * kSdsaHeadDim)[g] = s;
    if constexpr (SHADOW) {
        uint16_t bf[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) bf[i] = float_to_bf16_bits(x[i]);
        if (p < sh.sink_n) {
            uint16_t* dst = reinterpret_cast<uint16_t*>(sh.buf + (size_t) p * kShadowRowBytes) + g * 128;
#pragma unroll
            for (int i = 0; i < 4; ++i) dst[lane + 32 * i] = bf[i];
        }
        if (sh.chunk) {
            uint16_t* dst = reinterpret_cast<uint16_t*>(sh.chunk + (size_t) (p - sh.chunk_pos0) * kShadowRowBytes) + g * 128;
#pragma unroll
            for (int i = 0; i < 4; ++i) dst[lane + 32 * i] = bf[i];
        } else if (sh.tail_n > 0 && p >= sh.sink_n && r >= rows - (sh.tail_mask + 1)) {
            uint16_t* dst = reinterpret_cast<uint16_t*>(sh.buf + (size_t) (sh.sink_n + (p & sh.tail_mask)) * kShadowRowBytes) +
                            g * 128;
#pragma unroll
            for (int i = 0; i < 4; ++i) dst[lane + 32 * i] = bf[i];
        }
    }
}

template <bool SHADOW>
__global__ void kv_store_kernel(const float* __restrict__ k, const float* __restrict__ v, int64_t ld,
                                const int32_t* __restrict__ pos, int rows, uint8_t* __restrict__ cache, int64_t cs,
                                int fmt, SdsaShadow sh) {
    bk::pdl_wait();
    kv_store_stage<SHADOW>(k, v, ld, pos, rows, cache, cs, fmt, sh);
}

}  // namespace

void kv_store(const float* k, const float* v, int64_t ld, const int32_t* pos, int rows, const SdsaCache& c, void* stream) {
    if (rows <= 0) return;
    const cudaStream_t st = (cudaStream_t) stream;
    const int64_t cs = kv_stride(c);
    const bool sh = c.fmt != KvFmt::Bf16 && c.shadow.active();
    if (sh) bk::launch_pdl(kv_store_kernel<true>, dim3(rows), dim3(128), 0, st, k, v, ld, pos, rows, c.kv, cs, (int) c.fmt, c.shadow);
    else bk::launch_pdl(kv_store_kernel<false>, dim3(rows), dim3(128), 0, st, k, v, ld, pos, rows, c.kv, cs, (int) c.fmt, c.shadow);
    check_store("kv_store");
}

void kv_shadow_commit(const SdsaCache& c, int32_t pos0, int rows, void* stream) {
    if (c.fmt == KvFmt::Bf16 || !c.shadow.active() || c.shadow.tail_n <= 0 || !c.shadow.chunk || rows <= 0) return;
    const cudaStream_t st = (cudaStream_t) stream;
    const int32_t tail_cap = c.shadow.tail_mask + 1;
    const int32_t keep = std::min(rows, tail_cap);
    const int32_t src_off = rows - keep;
    const int32_t p_first = pos0 + src_off;
    const int32_t dst_slot = p_first & c.shadow.tail_mask;
    const int32_t n1 = std::min(keep, tail_cap - dst_slot);
    const int32_t n2 = keep - n1;
    uint8_t* tail_base = c.shadow.buf + (size_t) c.shadow.sink_n * kShadowRowBytes;
    const cudaError_t e1 = cudaMemcpyAsync(tail_base + (size_t) dst_slot * kShadowRowBytes,
                                           c.shadow.chunk + (size_t) src_off * kShadowRowBytes,
                                           (size_t) n1 * kShadowRowBytes, cudaMemcpyDeviceToDevice, st);
    if (e1 != cudaSuccess)
        throw std::runtime_error(std::string("mistral5 kv_shadow_commit: ") + cudaGetErrorString(e1));
    if (n2 > 0) {
        const cudaError_t e2 = cudaMemcpyAsync(tail_base,
                                               c.shadow.chunk + (size_t) (src_off + n1) * kShadowRowBytes,
                                               (size_t) n2 * kShadowRowBytes, cudaMemcpyDeviceToDevice, st);
        if (e2 != cudaSuccess)
            throw std::runtime_error(std::string("mistral5 kv_shadow_commit: ") + cudaGetErrorString(e2));
    }
}

}  // namespace basalt::models::mistral5
