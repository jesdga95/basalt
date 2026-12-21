#include "basalt/models/qwen4exp/kernels/qsa_lora.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <algorithm>

namespace basalt::core {
namespace {

constexpr int threads = 256;

__device__ float warp_sum(float x) {
    for (int offset = 16; offset > 0; offset >>= 1) x += __shfl_down_sync(0xffffffff, x, offset);
    return x;
}

// Keep the reduction order independent of the window width and the row's position in it.
template<class Input>
__device__ void project(int t, int r, const Input* x, const float* a, float* tmp, int cols, int rank, float scale) {
    float sum = 0.0f;
    for (int i = threadIdx.x; i < cols; i += threads)
        sum += float(x[t * cols + i]) * a[r * cols + i];
    sum = warp_sum(sum);
    __shared__ float partial[threads / 32];
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    if (lane == 0) partial[warp] = sum;
    __syncthreads();
    if (warp == 0) {
        const float dot = warp_sum(lane < threads / 32 ? partial[lane] : 0.0f);
        if (lane == 0) tmp[t * rank + r] = scale * dot;
    }
}

template<class Input>
__global__ void project_kernel(const Input* x, const float* a, float* tmp, int cols, int rank, float scale) {
    project(blockIdx.x, blockIdx.y, x, a, tmp, cols, rank, scale);
}

template<class Output>
__device__ void accumulate(int t, int o, const float* tmp, const float* b, Output* y, int width, int rank) {
    if (o >= width) return;
    float sum = 0.0f;
    for (int r = 0; r < rank; ++r) sum += b[o * rank + r] * tmp[t * rank + r];
    const int i = t * width + o;
    y[i] = Output(float(y[i]) + sum);
}

template<class Output>
__global__ void add_kernel(const float* tmp, const float* b, Output* y, int width, int rank) {
    accumulate(blockIdx.y, blockIdx.x * threads + threadIdx.x, tmp, b, y, width, rank);
}

template<class Input, class Output>
void run(const QsaLoraProjection& p, const Input* x, Output* y, int rows, void* stream) {
    if (!p.active()) return;
    const cudaStream_t cs = static_cast<cudaStream_t>(stream);
    float* b = p.data + p.in * p.rank;
    float* tmp = b + p.out * p.rank;
    for (int start = 0; start < rows; start += p.chunk) {
        const int n = std::min(p.chunk, rows - start);
        project_kernel<<<dim3(n, p.rank), threads, 0, cs>>>(x + (size_t) start * p.in, p.data, tmp, p.in, p.rank, p.scale);
        add_kernel<<<dim3((p.out + threads - 1) / threads, n), threads, 0, cs>>>(
            tmp, b, y + (size_t) start * p.out, p.out, p.rank);
    }
}

}  // namespace

void QsaLoraProjection::add(const float* x, float* y, int rows, void* stream) const {
    run(*this, x, y, rows, stream);
}

void QsaLoraProjection::add(const uint16_t* x, float* y, int rows, void* stream) const {
    run(*this, reinterpret_cast<const __half*>(x), y, rows, stream);
}

void QsaLoraProjection::add_bf16(const uint16_t* x, uint16_t* y, int rows, void* stream) const {
    run(*this, reinterpret_cast<const __half*>(x), reinterpret_cast<__nv_bfloat16*>(y), rows, stream);
}

}  // namespace basalt::core
