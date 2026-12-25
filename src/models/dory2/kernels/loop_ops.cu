// src/models/dory2/kernels/loop_ops.cu - see loop_ops.hpp: the elementwise steps around a conditioned sublayer and a loop.
//
// One thread per value, channel = index % n. A value reads only its own row, so the bits do not depend on how the rows
// are split across calls. Launches are on x only; sizes are size_t.
#include "models/dory2/kernels/loop_ops.hpp"

#include "basalt/kernels/pdl.hpp"

#include <cuda_bf16.h>

namespace basalt::models::dory2 {

using basalt::kernels::launch_pdl;
using basalt::kernels::pdl_launch_dependents;
using basalt::kernels::pdl_wait;

namespace {

constexpr unsigned kThreads = 256;

inline unsigned blocks_for(size_t total) { return (unsigned) ((total + kThreads - 1) / kThreads); }

// x[i] = v, and act[i] = bf16(v) when act is set.
__device__ __forceinline__ void store(float* x, uint16_t* act, size_t i, float v) {
    x[i] = v;
    if (act) act[i] = __bfloat16_as_ushort(__float2bfloat16_rn(v));
}

__global__ void cond_affine_kernel(float* x, const float* scale, const float* shift, size_t total, size_t n,
                                   uint16_t* act) {
    pdl_launch_dependents();
    pdl_wait();
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const size_t c = i % n;
    store(x, act, i, fmaf(scale[c], x[i], shift[c]));
}

__global__ void mul_rows_kernel(float* x, const float* v, size_t total, size_t n, uint16_t* act) {
    pdl_launch_dependents();
    pdl_wait();
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    store(x, act, i, v[i % n] * x[i]);
}

__global__ void relu_squared_kernel(float* x, size_t total, uint16_t* act) {
    pdl_launch_dependents();
    pdl_wait();
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const float r = fmaxf(x[i], 0.0f);
    store(x, act, i, r * r);
}

__global__ void gated_add_kernel(float* x, const float* y, const float* gate, size_t total, size_t n) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    x[i] = gate ? fmaf(gate[i % n], y[i], x[i]) : x[i] + y[i];
}

__global__ void add_rows_kernel(const float* a, const float* b, float* out, size_t total, uint16_t* act) {
    pdl_launch_dependents();
    pdl_wait();
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    store(out, act, i, a[i] + b[i]);
}

__global__ void loop_entry_kernel(const float* normed, const float* input, const float* scale, const float* shift,
                                  const float* mix, float* out, size_t total, size_t n) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const size_t c = i % n;
    float v = fmaf(scale[c], normed[i], shift[c]);
    if (mix) v = fmaf(mix[c], input[i], v);
    out[i] = v;
}

// One thread per (row, channel); the state is updated in place, so each value is read and written by its own thread.
__global__ void loop_exit_kernel(float* state, const float* x, const float* logits, const float* alpha, const float* exit,
                                 size_t total, size_t n) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const size_t c = i % n;
    const float sig = 1.0f / (1.0f + expf(-logits[i]));
    const float d = sig * alpha[c] * (x[i] - state[i]);
    state[i] = fmaf(exit[c], d, state[i]);
}

}  // namespace

void cond_affine(float* x, const float* scale, const float* shift, int rows, int n, cudaStream_t stream, uint16_t* act) {
    if (rows <= 0 || n <= 0) return;
    const size_t total = (size_t) rows * (size_t) n;
    launch_pdl(cond_affine_kernel, dim3(blocks_for(total)), dim3(kThreads), 0, stream, x, scale, shift, total,
               (size_t) n, act);
}

void mul_rows(float* x, const float* v, int rows, int n, cudaStream_t stream, uint16_t* act) {
    if (rows <= 0 || n <= 0) return;
    const size_t total = (size_t) rows * (size_t) n;
    launch_pdl(mul_rows_kernel, dim3(blocks_for(total)), dim3(kThreads), 0, stream, x, v, total, (size_t) n, act);
}

void relu_squared(float* x, int rows, int n, cudaStream_t stream, uint16_t* act) {
    if (rows <= 0 || n <= 0) return;
    const size_t total = (size_t) rows * (size_t) n;
    launch_pdl(relu_squared_kernel, dim3(blocks_for(total)), dim3(kThreads), 0, stream, x, total, act);
}

void gated_add(float* x, const float* y, const float* gate, int rows, int n, cudaStream_t stream) {
    if (rows <= 0 || n <= 0) return;
    const size_t total = (size_t) rows * (size_t) n;
    gated_add_kernel<<<blocks_for(total), kThreads, 0, stream>>>(x, y, gate, total, (size_t) n);
}

void add_rows(const float* a, const float* b, float* out, int rows, int n, cudaStream_t stream, uint16_t* act) {
    if (rows <= 0 || n <= 0) return;
    const size_t total = (size_t) rows * (size_t) n;
    launch_pdl(add_rows_kernel, dim3(blocks_for(total)), dim3(kThreads), 0, stream, a, b, out, total, act);
}

void loop_entry(const float* normed, const float* input, const float* scale, const float* shift, const float* mix,
                float* out, int rows, int n, cudaStream_t stream) {
    if (rows <= 0 || n <= 0) return;
    const size_t total = (size_t) rows * (size_t) n;
    loop_entry_kernel<<<blocks_for(total), kThreads, 0, stream>>>(normed, input, scale, shift, mix, out, total,
                                                                  (size_t) n);
}

void loop_exit(float* state, const float* x, const float* logits, const float* alpha, const float* exit, int rows, int n,
               cudaStream_t stream) {
    if (rows <= 0 || n <= 0) return;
    const size_t total = (size_t) rows * (size_t) n;
    loop_exit_kernel<<<blocks_for(total), kThreads, 0, stream>>>(state, x, logits, alpha, exit, total, (size_t) n);
}

}  // namespace basalt::models::dory2
