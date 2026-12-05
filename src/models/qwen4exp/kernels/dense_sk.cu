// src/models/qwen4exp/kernels/dense_sk.cu - int8-row projections of a short decode window (1 to 8 tokens), one pass over the
// weights.  A warp owns a weight row and its lanes slice the K range; every lane holds its share of the row in registers
// before the activations arrive (the loads are in flight beside the previous kernel's tail), the window's q8_1 rows are
// staged in shared memory once per CTA, and the lanes' dot products meet in one warp reduction.  The shape follows
// NInfer's sliced-K projection kernels (Apache-2.0): all of the matrix's bytes requested at once, scales applied last.
#include "basalt/models/qwen4exp/kernels/dense_tc.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/log.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdlib>

namespace basalt::kernels {
namespace {

constexpr int kRowsPerCta = 8;   // a warp a row
constexpr int kQ81B = 36;        // q8_1 block: half2 (d, sum), 32 codes

template <int T, int CH>   // CH: 16-byte chunks a lane holds of its row (K = 512 CH)
__global__ void __launch_bounds__(kRowsPerCta * 32) dense_sk_kernel(const uint8_t* __restrict__ w0, float* __restrict__ y0, int n0,
                                                                    const uint8_t* __restrict__ w1, float* __restrict__ y1, int n1,
                                                                    const uint8_t* __restrict__ x) {
    constexpr int K = CH * 512, NB = K / 32;
    __shared__ __align__(16) int8_t codes[T][K];
    __shared__ float dsc[T][NB];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int g = blockIdx.x * kRowsPerCta + warp;
    const bool second = g >= n0;
    const int row = second ? g - n0 : g, n_out = second ? n1 : n0;
    const uint8_t* wm = second ? w1 : w0;
    float* y = second ? y1 : y0;
    uint4 wv[CH];
    if (g < n0 + n1) {
        const uint8_t* wr = wm + (size_t) row * K;
#pragma unroll
        for (int i = 0; i < CH; ++i) wv[i] = __ldg(reinterpret_cast<const uint4*>(wr + (size_t) (lane + 32 * i) * 16));
    }
    const float rscale = g < n0 + n1 ? __ldg(reinterpret_cast<const float*>(wm + (size_t) n_out * K) + row) : 0.0f;
    pdl_wait();
    pdl_launch_dependents();
    // stage the window: block b of token t -> its 32 codes and its scale
    for (int u = tid; u < T * NB; u += kRowsPerCta * 32) {
        const int t = u / NB, b = u - t * NB;
        const uint8_t* blk = x + ((size_t) t * NB + b) * kQ81B;
        dsc[t][b] = __half2float(*reinterpret_cast<const __half*>(blk));
        const uint32_t* q = reinterpret_cast<const uint32_t*>(blk + 4);
        uint4 a0, a1;
        a0.x = q[0]; a0.y = q[1]; a0.z = q[2]; a0.w = q[3];
        a1.x = q[4]; a1.y = q[5]; a1.z = q[6]; a1.w = q[7];
        *reinterpret_cast<uint4*>(&codes[t][b * 32]) = a0;
        *reinterpret_cast<uint4*>(&codes[t][b * 32 + 16]) = a1;
    }
    __syncthreads();
    if (g >= n0 + n1) return;
    float acc[T];
#pragma unroll
    for (int t = 0; t < T; ++t) acc[t] = 0.0f;
#pragma unroll
    for (int i = 0; i < CH; ++i) {
        const int c = lane + 32 * i;
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const uint4 a = *reinterpret_cast<const uint4*>(&codes[t][c * 16]);
            int s = __dp4a((int) wv[i].x, (int) a.x, 0);
            s = __dp4a((int) wv[i].y, (int) a.y, s);
            s = __dp4a((int) wv[i].z, (int) a.z, s);
            s = __dp4a((int) wv[i].w, (int) a.w, s);
            acc[t] = fmaf(dsc[t][c >> 1], (float) s, acc[t]);
        }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1)
#pragma unroll
        for (int t = 0; t < T; ++t) acc[t] += __shfl_xor_sync(0xffffffffu, acc[t], o);
#pragma unroll
    for (int t = 0; t < T; ++t)
        if (lane == t) y[(size_t) t * n_out + row] = acc[t] * rscale;
}

template <int T, int CH>
void launch_sk(const void* w0, float* y0, int n0, const void* w1, float* y1, int n1, const void* x, cudaStream_t s) {
    launch_pdl(dense_sk_kernel<T, CH>, dim3((unsigned) ((n0 + n1) / kRowsPerCta)), dim3(kRowsPerCta * 32), (size_t) 0, s,
               (const uint8_t*) w0, y0, n0, (const uint8_t*) w1, y1, n1, (const uint8_t*) x);
}

template <int CH>
void launch_ch(int ncols, const void* w0, float* y0, int n0, const void* w1, float* y1, int n1, const void* x, cudaStream_t s) {
    switch (ncols) {
        case 1: launch_sk<1, CH>(w0, y0, n0, w1, y1, n1, x, s); break;
        case 2: launch_sk<2, CH>(w0, y0, n0, w1, y1, n1, x, s); break;
        case 3: launch_sk<3, CH>(w0, y0, n0, w1, y1, n1, x, s); break;
        case 4: launch_sk<4, CH>(w0, y0, n0, w1, y1, n1, x, s); break;
        case 5: launch_sk<5, CH>(w0, y0, n0, w1, y1, n1, x, s); break;
        case 6: launch_sk<6, CH>(w0, y0, n0, w1, y1, n1, x, s); break;
        case 7: launch_sk<7, CH>(w0, y0, n0, w1, y1, n1, x, s); break;
        default: launch_sk<8, CH>(w0, y0, n0, w1, y1, n1, x, s); break;
    }
}

}  // namespace

bool dense_sk_supported(int n_in, int ncols, int n_out0, int n_out1, const void* w0, const void* w1, const void* x) noexcept {
    return (n_in == 2048 || n_in == 4096) && ncols >= 1 && ncols <= 8 && n_out0 % kRowsPerCta == 0 && (w1 == nullptr || n_out1 % kRowsPerCta == 0) &&
           ((uintptr_t) w0 & 15) == 0 && (w1 == nullptr || ((uintptr_t) w1 & 15) == 0) && ((uintptr_t) x & 3) == 0;
}

void dense_sk(const void* w0, float* y0, int n_out0, const void* w1, float* y1, int n_out1, const void* x_q8_1, int n_in, int ncols,
              void* stream) {
    const auto s = (cudaStream_t) stream;
    if (n_in == 2048) launch_ch<4>(ncols, w0, y0, n_out0, w1, y1, w1 ? n_out1 : 0, x_q8_1, s);
    else launch_ch<8>(ncols, w0, y0, n_out0, w1, y1, w1 ? n_out1 : 0, x_q8_1, s);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "dense_sk: %s", cudaGetErrorString(e));
        std::exit(1);
    }
}

}  // namespace basalt::kernels
