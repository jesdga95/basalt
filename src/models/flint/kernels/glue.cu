// src/models/flint/kernels/glue.cu - the glue between the products (basalt/models/flint/kernels.hpp): a block per row,
// its sums in a fixed order, so a row's bits do not depend on the rows beside it.
#include "basalt/models/flint/kernels.hpp"

#include "basalt/kernels/bf16_bits.hpp"
#include "basalt/kernels/doorbell.cuh"
#include "basalt/kernels/expert_rows.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/throw.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>

namespace basalt::models::flint {
namespace {

namespace bk = basalt::kernels;

constexpr int kThreads = 256;
constexpr int kEndThreads = 1024;   // moe_end: one block per row reads its k experts' rows, so the block is wide

void check(const char* what) {
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw_runtime("flint %s: %s", what, cudaGetErrorString(e));
}

// The block's sum of v (every thread gets it), in a fixed order.
template <int T = kThreads>
__device__ float block_sum(float v) {
    __shared__ float part[T / 32];
    __shared__ float total;
#pragma unroll
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = v;
    __syncthreads();
    if (threadIdx.x == 0) {
        float s = 0.f;
        for (int i = 0; i < T / 32; ++i) s += part[i];
        total = s;
    }
    __syncthreads();
    const float r = total;
    __syncthreads();
    return r;
}

__global__ void __launch_bounds__(kThreads) embed_kernel(const uint16_t* table, const int32_t* __restrict__ tokens, int width,
                                                          float* __restrict__ out) {
    bk::pdl_wait();
    bk::pdl_launch_dependents();
    const int r = blockIdx.x;
    const uint16_t* row = table + (size_t) tokens[r] * width;
    for (int i = threadIdx.x; i < width; i += kThreads)
        out[(size_t) r * width + i] = __uint_as_float((uint32_t) row[i] << 16);
}

// One row: the experts' weighted sum in slot order onto the residual, then the next step's normed input.
__global__ void __launch_bounds__(kEndThreads) moe_end_kernel(MoeEnd f, int width) {
    bk::pdl_wait();
    bk::pdl_launch_dependents();
    extern __shared__ float v[];   // [width]: the new residual
    const int r = blockIdx.x;
    float* x = f.x + (size_t) r * width;
    float ss = 0.f;
    for (int i = threadIdx.x; i < width; i += kEndThreads) {
        float s = 0.f;
        for (int k = 0; k < f.k; ++k) s += f.weights[(size_t) r * f.k + k] * f.experts[((size_t) r * f.k + k) * width + i];
        v[i] = x[i] + s;   // each thread rereads its own values
        x[i] = v[i];
        ss += v[i] * v[i];
    }
    if (!f.next_w) return;
    const float in = 1.0f / sqrtf(block_sum<kEndThreads>(ss) / (float) width + f.eps);
    for (int i = threadIdx.x; i < width; i += kEndThreads) {
        const float n = v[i] * in * f.next_w[i];
        if (f.act) static_cast<uint16_t*>(f.act)[(size_t) r * width + i] = bk::bf16_from_f32(n);
        if (f.xn) f.xn[(size_t) r * width + i] = n;
    }
}

// One row: rms(x) * w into the feed-forward's three input forms.
__global__ void __launch_bounds__(kEndThreads) ffn_input_kernel(FfnInput f, int width) {
    bk::pdl_wait();
    bk::pdl_launch_dependents();
    const size_t at = (size_t) blockIdx.x * width;
    const float* x = f.x + at;
    float ss = 0.f;
    for (int i = threadIdx.x; i < width; i += kEndThreads) ss += x[i] * x[i];
    const float in = 1.0f / sqrtf(block_sum<kEndThreads>(ss) / (float) width + f.eps);
    for (int i = threadIdx.x; i < width; i += kEndThreads) {
        const float n = x[i] * in * f.w[i];
        static_cast<uint16_t*>(f.act)[at + i] = bk::bf16_from_f32(n);
        f.xn[at + i] = n;
        static_cast<uint16_t*>(f.xh)[at + bk::xt::xh_pos(i)] = __half_as_ushort(__float2half_rn(n));
    }
}

constexpr int kRingThreads = 256;

// One block: the rows with a pair off the card, then (when any) the ticket, the choices, those rows' inputs and the ring.
template <typename Mask>
__global__ void __launch_bounds__(kRingThreads) moe_ring_kernel(const int32_t* __restrict__ ids, int rows, int k,
                                                                const unsigned long long* __restrict__ tab,
                                                                const float* __restrict__ x, int width, int layer,
                                                                float* x_m, int32_t* ids_m, MoeBell* bell,
                                                                uint32_t* seq) {
    bk::pdl_wait();
    bk::pdl_launch_dependents();
    __shared__ Mask off_rows;
    __shared__ uint32_t stopped;
    const int n = rows * k;
    if (threadIdx.x == 0) off_rows = 0;
    __syncthreads();
    for (int i = threadIdx.x; i < n; i += kRingThreads) {
        const int e = ids[i];
        if (e >= 0 && !tab[e]) atomicOr(&off_rows, Mask{1} << (i / k));
    }
    __syncthreads();
    const Mask m = off_rows;
    if (!m) return;
    uint32_t ticket = 0;
    if (threadIdx.x == 0) {
        ticket = *seq + 1;
        if (!ticket) ticket = 1;
        *seq = ticket;
        stopped = bk::doorbell_load_acquire(&bell->abort);
    }
    __syncthreads();
    if (stopped) return;
    for (int i = threadIdx.x; i < n; i += kRingThreads) ids_m[i] = ids[i];
    for (int r = 0; r < rows; ++r)
        if (m >> r & Mask{1})
            for (int c = threadIdx.x; c < width; c += kRingThreads) x_m[(size_t) r * width + c] = x[(size_t) r * width + c];
    if (threadIdx.x == 0) bk::doorbell_store_relaxed(&bell->ticket, ticket);
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) bk::doorbell_store_release(&bell->ring, 1u | (uint32_t) layer << 8 | (uint32_t) rows << 16);
}

constexpr int kMergeThreads = 256;

// Block p: a pair off the card takes row p of the host's rows once its ticket is done; the card's pairs stay.
__global__ void __launch_bounds__(kMergeThreads) moe_merge_kernel(const int32_t* __restrict__ ids,
                                                                  const unsigned long long* __restrict__ tab,
                                                                  const float* host_rows, float* __restrict__ out, int width,
                                                                  MoeBell* bell, const uint32_t* seq) {
    bk::pdl_wait();
    bk::pdl_launch_dependents();
    const int p = blockIdx.x, e = ids[p];
    if (e < 0 || tab[e]) return;
    __shared__ uint32_t taken;
    if (threadIdx.x == 0) taken = bk::doorbell_spin(&bell->done, *seq, &bell->abort, 8);
    __syncthreads();
    if (!taken) return;
    float* o = out + (size_t) p * width;
    for (int c = threadIdx.x; c < width; c += kMergeThreads) o[c] = __ldcv(host_rows + (size_t) p * width + c);
}

}  // namespace

void embed_rows(const uint16_t* table, const int32_t* tokens, int rows, int width, float* out, void* stream) {
    if (rows <= 0) return;
    bk::launch_pdl(embed_kernel, dim3((unsigned) rows), dim3(kThreads), 0, (cudaStream_t) stream, table, tokens, width, out);
    check("embed_rows");
}

void ffn_input(const FfnInput& f, int rows, int width, void* stream) {
    bk::launch_pdl(ffn_input_kernel, dim3((unsigned) rows), dim3(kEndThreads), 0, (cudaStream_t) stream, f, width);
    check("ffn_input");
}

void moe_end(const MoeEnd& m, int rows, int width, void* stream) {
    if (rows <= 0) return;
    const size_t smem = (size_t) width * sizeof(float);
    cudaFuncSetAttribute(moe_end_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) smem);
    bk::launch_pdl(moe_end_kernel, dim3((unsigned) rows), dim3(kEndThreads), smem, (cudaStream_t) stream, m, width);
    check("moe_end");
}

void moe_ring(const int32_t* ids, int rows, int k, const unsigned long long* tab, const float* x, int width, int layer,
              float* x_m, int32_t* ids_m, MoeBell* bell, uint32_t* seq, void* stream) {
    if (rows <= 0) return;
    if (rows > kBatchRows || rows * k > kMoePairs || layer < 0 || layer > 0xff)
        throw_invalid("flint moe_ring: rows, pairs or layer");
    if (rows <= 32)
        bk::launch_pdl(moe_ring_kernel<uint32_t>, dim3(1), dim3(kRingThreads), 0, (cudaStream_t) stream, ids, rows, k, tab, x, width, layer,
                       x_m, ids_m, bell, seq);
    else
        bk::launch_pdl(moe_ring_kernel<unsigned long long>, dim3(1), dim3(kRingThreads), 0, (cudaStream_t) stream, ids, rows, k, tab, x, width, layer,
                       x_m, ids_m, bell, seq);
    check("moe_ring");
}

void moe_merge(const int32_t* ids, int rows, int k, const unsigned long long* tab, const float* host_rows, float* out, int width,
               MoeBell* bell, const uint32_t* seq, void* stream) {
    if (rows <= 0) return;
    if (rows * k > kMoePairs) throw_invalid("flint moe_merge: pairs");
    bk::launch_pdl(moe_merge_kernel, dim3((unsigned) (rows * k)), dim3(kMergeThreads), 0, (cudaStream_t) stream, ids, tab, host_rows,
                   out, width, bell, seq);
    check("moe_merge");
}

}  // namespace basalt::models::flint
