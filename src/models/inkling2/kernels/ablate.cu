// src/models/inkling2/kernels/ablate.cu - the visit/stream_moe direction bank's projection, after moe_finish.
#include "basalt/kernels/pdl.hpp"
#include "basalt/models/inkling2/kernels.hpp"

#include <cuda_runtime.h>

#include <stdexcept>
#include <string>

namespace basalt::models::inkling2 {
namespace {

namespace bk = basalt::kernels;

constexpr int kThreads = 256;
constexpr int kPerThread = kWidth / kThreads;   // 9
static_assert(kWidth % kThreads == 0, "the width splits evenly over a block");

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("inkling2 ") + what + ": " + cudaGetErrorString(e));
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int m = 16; m; m >>= 1) v += __shfl_xor_sync(0xffffffffu, v, m);
    return v;
}

// One block per row, 256 threads holding nine channels each. A fixed tree reduction gives the same dot for every
// batch width and position. The k loop is sequential: each projection sees the rows the previous one wrote.
__global__ void __launch_bounds__(kThreads) ablate_kernel(AblateApply a) {
    const int c = threadIdx.x;
    bk::pdl_wait();
    const int i0 = c;
    const size_t row = (size_t) blockIdx.x * kWidth;
    const float* dir = a.dir + (size_t) a.visit * a.k * kWidth;
    float* out = a.out + row;
    float y[kPerThread], r[kPerThread];
#pragma unroll
    for (int j = 0; j < kPerThread; ++j) {
        const int i = i0 + j * kThreads;
        y[j] = out[i];
        r[j] = dir[i];
    }
    __shared__ float part[kThreads / 32];
    for (int k = 0; k < a.k; ++k) {
        float dot = 0.f;
#pragma unroll
        for (int j = 0; j < kPerThread; ++j) dot = fmaf(y[j], r[j], dot);
        dot = warp_sum(dot);
        if ((c & 31) == 0) part[c >> 5] = dot;
        __syncthreads();
        if (c < 32) {
            const float p = warp_sum(c < kThreads / 32 ? part[c] : 0.f);
            if (c == 0) part[0] = p * a.scale;
        }
        __syncthreads();
        const float s = part[0];
#pragma unroll
        for (int j = 0; j < kPerThread; ++j) y[j] = fmaf(-s, r[j], y[j]);
        if (k + 1 < a.k) {
#pragma unroll
            for (int j = 0; j < kPerThread; ++j) r[j] = dir[(size_t) (k + 1) * kWidth + i0 + j * kThreads];
        }
        __syncthreads();
    }
#pragma unroll
    for (int j = 0; j < kPerThread; ++j) {
        const int i = i0 + j * kThreads;
        out[i] = y[j];
        if (a.tap) a.tap[row + i] = y[j];
    }
}

}  // namespace

void ablate_apply(const AblateApply& a, int rows, void* stream) {
    if (rows <= 0) return;
    if (rows > kBatchRows) throw std::runtime_error("inkling2 ablate_apply: more rows than a batch window");
    if (a.out == nullptr || a.dir == nullptr || a.k < 1 || a.k > 16 || a.visit < 0)
        throw std::runtime_error("inkling2 ablate_apply: bad arguments");
    bk::launch_pdl(ablate_kernel, dim3((unsigned) rows), dim3(kThreads), 0, (cudaStream_t) stream, a);
    check("ablate_apply");
}

}  // namespace basalt::models::inkling2
