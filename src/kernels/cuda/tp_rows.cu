// src/kernels/cuda/tp_rows.cu - packing a prompt chunk's partial sums for the other card, and their sum (tp_rows.hpp).
#include "basalt/kernels/tp_rows.hpp"

#include "basalt/kernels/pdl.hpp"
#include "basalt/kernels/tp_rows.cuh"
#include "basalt/log.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdlib>

namespace basalt::kernels {
namespace {

constexpr int kThreads = 256;

// A block a row. A thread holds eight values, four neighbouring threads a group of 32.
__global__ void __launch_bounds__(kThreads) tp_pack_rows_kernel(const float* __restrict__ y, uint8_t* __restrict__ out, int width) {
    pdl_launch_dependents();
    pdl_wait();
    const int n8 = width / 8;
    const float4* y4 = reinterpret_cast<const float4*>(y + (size_t) blockIdx.x * width);
    uint8_t* row = out + (size_t) blockIdx.x * tp_row_bytes(width);
    uint16_t* scales = reinterpret_cast<uint16_t*>(row + width);
    for (int i = threadIdx.x; i < n8; i += kThreads) {   // n8 is a multiple of 4: a group's threads leave together
        const float4 a = y4[2 * i], b = y4[2 * i + 1];
        float m = fmaxf(fmaxf(fmaxf(fabsf(a.x), fabsf(a.y)), fmaxf(fabsf(a.z), fabsf(a.w))),
                        fmaxf(fmaxf(fabsf(b.x), fabsf(b.y)), fmaxf(fabsf(b.z), fabsf(b.w))));
        const uint32_t group = 0xfu << (threadIdx.x & 28);
        m = fmaxf(m, __shfl_xor_sync(group, m, 1));
        m = fmaxf(m, __shfl_xor_sync(group, m, 2));
        const __nv_bfloat16 sb = __float2bfloat16_ru(m * (1.0f / 127.0f));   // rounded up: no code passes 127
        const float s = __bfloat162float(sb), inv = s > 0.f ? 1.0f / s : 0.f;
        const auto code = [inv](float v) { return (uint32_t) (__float2int_rn(v * inv) & 0xff); };
        reinterpret_cast<uint2*>(row)[i] = make_uint2(code(a.x) | code(a.y) << 8 | code(a.z) << 16 | code(a.w) << 24,
                                                      code(b.x) | code(b.y) << 8 | code(b.z) << 16 | code(b.w) << 24);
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
        const uint2 c0 = reinterpret_cast<const uint2*>(r0)[i], c1 = reinterpret_cast<const uint2*>(r1)[i];
        const float s0 = tp_row_scale(r0, width, i), s1 = tp_row_scale(r1, width, i);
        uint32_t w[4];
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const float4 a = tp_row_values(h ? c0.y : c0.x, s0), b = tp_row_values(h ? c1.y : c1.x, s1);
            const __nv_bfloat162 lo = __floats2bfloat162_rn(a.x + b.x, a.y + b.y), hi = __floats2bfloat162_rn(a.z + b.z, a.w + b.w);
            w[2 * h] = *reinterpret_cast<const uint32_t*>(&lo);
            w[2 * h + 1] = *reinterpret_cast<const uint32_t*>(&hi);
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
