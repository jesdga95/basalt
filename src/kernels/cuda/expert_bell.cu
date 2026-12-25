// src/kernels/cuda/expert_bell.cu - see basalt/kernels/expert_bell.hpp.
#include "basalt/kernels/expert_bell.hpp"

#include "basalt/kernels/doorbell.cuh"
#include "basalt/kernels/pdl.hpp"

#include <cuda_runtime.h>

#include <stdexcept>
#include <string>

namespace basalt::kernels {
namespace {

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

constexpr int kRingThreads = 256;

// Thread `t` of the ring's kRingThreads: the rows with a pair off the card, then (when any) the ticket, the choices, those
// rows' inputs and the ring.
__device__ __forceinline__ void moe_ring_stage(const int32_t* __restrict__ ids, int rows, int k,
                                               const unsigned long long* __restrict__ tab, const float* __restrict__ xr,
                                               const float* __restrict__ w, int width, int layer, float* x_m, int32_t* ids_m,
                                               MoeBell* bell, uint32_t* seq, int t) {
    __shared__ uint32_t off_rows, stopped;
    const int n = rows * k;
    if (t == 0) off_rows = 0;
    __syncthreads();
    for (int i = t; i < n; i += kRingThreads) {
        const int e = ids[i];
        if (e >= 0 && !tab[e]) atomicOr(&off_rows, 1u << (i / k));
    }
    __syncthreads();
    const uint32_t m = off_rows;
    if (!m) return;
    uint32_t ticket = 0;
    if (t == 0) {
        ticket = *seq + 1;
        if (!ticket) ticket = 1;
        *seq = ticket;
        stopped = doorbell_load_acquire(&bell->abort);
    }
    __syncthreads();
    if (stopped) return;
    for (int i = t; i < n; i += kRingThreads) ids_m[i] = ids[i];
    for (int r = 0; r < rows; ++r)
        if (m >> r & 1)
            for (int c = t; c < width; c += kRingThreads)
                x_m[(size_t) r * width + c] = w ? xr[(size_t) r * width + c] * w[c] : xr[(size_t) r * width + c];
    if (t == 0) doorbell_store_relaxed(&bell->ticket, ticket);
    __threadfence_system();
    __syncthreads();
    if (t == 0) doorbell_store_release(&bell->ring, 1u | (uint32_t) layer << 8 | (uint32_t) rows << 16);
}

__global__ void __launch_bounds__(kRingThreads) moe_ring_kernel(const int32_t* __restrict__ ids, int rows, int k,
                                                                const unsigned long long* __restrict__ tab,
                                                                const float* __restrict__ xr, const float* __restrict__ w,
                                                                int width, int layer, float* x_m, int32_t* ids_m, MoeBell* bell,
                                                                uint32_t* seq) {
    pdl_wait();
    pdl_launch_dependents();
    moe_ring_stage(ids, rows, k, tab, xr, w, width, layer, x_m, ids_m, bell, seq, (int) threadIdx.x);
}

constexpr int kMergeThreads = 256;

// Block p: a pair off the card takes row p of the host's rows once its ticket is done; the card's pairs stay.
__global__ void __launch_bounds__(kMergeThreads) moe_merge_kernel(const int32_t* __restrict__ ids,
                                                                  const unsigned long long* __restrict__ tab,
                                                                  const float* host_rows, float* __restrict__ out, int width,
                                                                  MoeBell* bell, const uint32_t* seq) {
    pdl_wait();
    pdl_launch_dependents();
    const int p = blockIdx.x, e = ids[p];
    if (e < 0 || tab[e]) return;
    __shared__ uint32_t taken;
    if (threadIdx.x == 0) taken = doorbell_spin(&bell->done, *seq, &bell->abort, 8);
    __syncthreads();
    if (!taken) return;
    float* o = out + (size_t) p * width;
    for (int c = threadIdx.x; c < width; c += kMergeThreads) o[c] = __ldcv(host_rows + (size_t) p * width + c);
}

}  // namespace

void moe_ring(const int32_t* ids, int rows, int k, const unsigned long long* tab, const float* xr, const float* w, int width,
              int layer, float* x_m, int32_t* ids_m, MoeBell* bell, uint32_t* seq, void* stream) {
    if (rows <= 0) return;
    if (rows > kBellRows || rows * k > kBellPairs || layer < 0 || layer > 0xff)
        throw std::invalid_argument("moe_ring: rows, pairs or layer");
    launch_pdl(moe_ring_kernel, dim3(1), dim3(kRingThreads), 0, (cudaStream_t) stream, ids, rows, k, tab, xr, w, width, layer, x_m,
               ids_m, bell, seq);
    check("moe_ring");
}

void moe_merge(const int32_t* ids, int rows, int k, const unsigned long long* tab, const float* host_rows, float* out, int width,
               MoeBell* bell, const uint32_t* seq, void* stream) {
    if (rows <= 0) return;
    if (rows * k > kBellPairs) throw std::invalid_argument("moe_merge: pairs");
    launch_pdl(moe_merge_kernel, dim3((unsigned) (rows * k)), dim3(kMergeThreads), 0, (cudaStream_t) stream, ids, tab, host_rows, out,
               width, bell, seq);
    check("moe_merge");
}

}  // namespace basalt::kernels
