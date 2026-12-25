// src/kernels/cuda/tp_rows.cu - packing a prompt chunk's partial sums for the other card, and their sum (tp_rows.hpp).
#include "basalt/kernels/tp_rows.hpp"

#include "basalt/kernels/bf16_bits.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/log.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdlib>

namespace basalt::kernels {
namespace {

constexpr int kThreads = 256;

// Eight codes in three words: code k at bits 12 k.
__device__ __forceinline__ uint3 join8(const int c[8]) {
    const auto u = [&](int k) { return (uint32_t) c[k] & 0xfffu; };
    return make_uint3(u(0) | u(1) << 12 | u(2) << 24, u(2) >> 8 | u(3) << 4 | u(4) << 16 | u(5) << 28, u(5) >> 4 | u(6) << 8 | u(7) << 20);
}

__device__ __forceinline__ void values8(uint3 w, float scale, float v[8]) {
    const auto at = [](uint32_t x, int up) { return (float) ((int) (x << up) >> 20); };   // the code to the top, then sign-extended
    v[0] = at(w.x, 20) * scale;
    v[1] = at(w.x, 8) * scale;
    v[2] = at(__funnelshift_r(w.x, w.y, 24), 20) * scale;
    v[3] = at(w.y, 16) * scale;
    v[4] = at(w.y, 4) * scale;
    v[5] = at(__funnelshift_r(w.y, w.z, 28), 20) * scale;
    v[6] = at(w.z, 12) * scale;
    v[7] = at(w.z, 0) * scale;
}

// A block a row. A thread holds eight values, four neighbouring threads a group of 32.
__global__ void __launch_bounds__(kThreads) tp_pack_rows_kernel(const float* __restrict__ y, uint8_t* __restrict__ out, int width) {
    pdl_launch_dependents();
    pdl_wait();
    const int n8 = width / 8;
    const float4* y4 = reinterpret_cast<const float4*>(y + (size_t) blockIdx.x * width);
    uint8_t* row = out + (size_t) blockIdx.x * tp_row_bytes(width);
    uint16_t* scales = reinterpret_cast<uint16_t*>(row + width * 3 / 2);
    for (int i = threadIdx.x; i < n8; i += kThreads) {   // n8 is a multiple of 4: a group's threads leave together
        const float4 a = y4[2 * i], b = y4[2 * i + 1];
        float m = fmaxf(fmaxf(fmaxf(fabsf(a.x), fabsf(a.y)), fmaxf(fabsf(a.z), fabsf(a.w))),
                        fmaxf(fmaxf(fabsf(b.x), fabsf(b.y)), fmaxf(fabsf(b.z), fabsf(b.w))));
        const uint32_t group = 0xfu << (threadIdx.x & 28);
        m = fmaxf(m, __shfl_xor_sync(group, m, 1));
        m = fmaxf(m, __shfl_xor_sync(group, m, 2));
        const __nv_bfloat16 sb = __float2bfloat16_ru(m * (1.0f / 2047.0f));   // rounded up: no code passes 2047
        const float s = __bfloat162float(sb), inv = s > 0.f ? 1.0f / s : 0.f;
        const float v[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
        int c[8];
#pragma unroll
        for (int k = 0; k < 8; ++k) c[k] = __float2int_rn(v[k] * inv);
        const uint3 w = join8(c);
        uint32_t* o = reinterpret_cast<uint32_t*>(row) + 3 * i;
        o[0] = w.x, o[1] = w.y, o[2] = w.z;
        if ((i & 3) == 0) scales[i >> 2] = *reinterpret_cast<const uint16_t*>(&sb);
    }
}

__global__ void __launch_bounds__(kThreads) tp_sum_rows_bf16_kernel(const uint8_t* __restrict__ y0, const uint8_t* __restrict__ y1,
                                                                    uint16_t* __restrict__ out, int width) {
    pdl_launch_dependents();
    pdl_wait();
    const int n8 = width / 8;
    const uint8_t* r0 = y0 + (size_t) blockIdx.x * tp_row_bytes(width);
    const uint8_t* r1 = y1 + (size_t) blockIdx.x * tp_row_bytes(width);
    uint4* o = reinterpret_cast<uint4*>(out + (size_t) blockIdx.x * width);
    for (int i = threadIdx.x; i < n8; i += kThreads) {
        const uint32_t* p0 = reinterpret_cast<const uint32_t*>(r0) + 3 * i;
        const uint32_t* p1 = reinterpret_cast<const uint32_t*>(r1) + 3 * i;
        float a[8], b[8];
        values8(make_uint3(p0[0], p0[1], p0[2]), f32_from_bf16(reinterpret_cast<const uint16_t*>(r0 + width * 3 / 2)[i >> 2]), a);
        values8(make_uint3(p1[0], p1[1], p1[2]), f32_from_bf16(reinterpret_cast<const uint16_t*>(r1 + width * 3 / 2)[i >> 2]), b);
        uint32_t w[4];
#pragma unroll
        for (int h = 0; h < 4; ++h) {
            const __nv_bfloat162 pair = __floats2bfloat162_rn(a[2 * h] + b[2 * h], a[2 * h + 1] + b[2 * h + 1]);
            w[h] = *reinterpret_cast<const uint32_t*>(&pair);
        }
        o[i] = make_uint4(w[0], w[1], w[2], w[3]);
    }
}

void check(const char* what, int rows, int width) {
    if (width > 0 && width % 32 == 0) return;
    basalt::log::error("basalt tp", "%s: %d rows of %d", what, rows, width);
    std::exit(1);
}

}  // namespace

void tp_pack_rows(const float* y, uint8_t* out, int rows, int width, void* stream) {
    if (rows <= 0) return;
    check("tp_pack_rows", rows, width);
    launch_pdl(tp_pack_rows_kernel, dim3((unsigned) rows), dim3(kThreads), 0, (cudaStream_t) stream, y, out, width);
}

void tp_sum_rows_bf16(const uint8_t* y0, const uint8_t* y1, uint16_t* out, int rows, int width, void* stream) {
    if (rows <= 0) return;
    check("tp_sum_rows_bf16", rows, width);
    launch_pdl(tp_sum_rows_bf16_kernel, dim3((unsigned) rows), dim3(kThreads), 0, (cudaStream_t) stream, y0, y1, out, width);
}

}  // namespace basalt::kernels
