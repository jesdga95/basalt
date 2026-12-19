// src/models/mistral5/kernels/peer_ops.cu - CUDA kernels for peer-side routed-expert MoE prefill:
// splits routing ids into local vs peer masks, reduces peer expert outputs per token on the peer GPU,
// and combines the peer partial sum with local experts + RMSNorm on the main GPU.
#include "basalt/models/mistral5/kernels.hpp"
#include "basalt/kernels/pdl.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <stdexcept>
#include <string>

namespace basalt::models::mistral5 {

namespace bk = basalt::kernels;

namespace {

constexpr int kThreads = 256;
constexpr int kMaxSlots = 16;

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("mistral5 ") + what + ": " + cudaGetErrorString(e));
}

__device__ float block_sum(float v) {
    __shared__ float ws[kThreads / 32];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    for (int d = 16; d > 0; d >>= 1) v += __shfl_down_sync(0xffffffffu, v, d);
    if (lane == 0) ws[warp] = v;
    __syncthreads();
    if (warp == 0) {
        v = lane < (kThreads / 32) ? ws[lane] : 0.f;
        for (int d = 16; d > 0; d >>= 1) v += __shfl_down_sync(0xffffffffu, v, d);
        if (lane == 0) ws[0] = v;
    }
    __syncthreads();
    return ws[0];
}

__global__ void split_expert_ids_kernel(const int32_t* __restrict__ ids, const uint8_t* __restrict__ is_peer, int n,
                                        int32_t* __restrict__ ids_local, int32_t* __restrict__ ids_peer) {
    const int i = (int) (blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= n) return;
    const int32_t id = ids[i];
    const bool p = id >= 0 && is_peer[id] != 0;
    ids_local[i] = p ? -1 : id;
    ids_peer[i] = p ? id : -1;
}

__global__ void __launch_bounds__(kThreads) latent_partial_sum_kernel(const float* __restrict__ e,
                                                                      const int32_t* __restrict__ ids,
                                                                      const float* __restrict__ w, int k, int width,
                                                                      float* __restrict__ partial) {
    const int r = blockIdx.x;
    float* o = partial + (size_t) r * width;
    float wj[kMaxSlots];
    bool active[kMaxSlots];
#pragma unroll
    for (int j = 0; j < kMaxSlots; ++j) {
        const bool ok = j < k && ids[(size_t) r * k + j] >= 0;
        active[j] = ok;
        wj[j] = ok ? w[(size_t) r * k + j] : 0.f;
    }
    for (int i = threadIdx.x; i < width; i += kThreads) {
        float v = 0.f;
#pragma unroll
        for (int j = 0; j < kMaxSlots; ++j)
            if (active[j]) v += wj[j] * e[((size_t) r * k + j) * width + i];
        o[i] = v;
    }
}

__global__ void __launch_bounds__(kThreads) latent_combine_add_kernel(const float* __restrict__ e,
                                                                      const int32_t* __restrict__ ids_local,
                                                                      const float* __restrict__ w,
                                                                      const float* __restrict__ partial, int k, int width,
                                                                      const float* __restrict__ norm, float eps,
                                                                      float* __restrict__ out) {
    bk::pdl_wait();
    const int r = blockIdx.x;
    float* o = out + (size_t) r * width;
    const float* p = partial + (size_t) r * width;
    float wj[kMaxSlots];
    bool active[kMaxSlots];
#pragma unroll
    for (int j = 0; j < kMaxSlots; ++j) {
        const bool ok = j < k && ids_local[(size_t) r * k + j] >= 0;
        active[j] = ok;
        wj[j] = ok ? w[(size_t) r * k + j] : 0.f;
    }
    float ss = 0.f;
    for (int i = threadIdx.x; i < width; i += kThreads) {
        float v = p[i];
#pragma unroll
        for (int j = 0; j < kMaxSlots; ++j)
            if (active[j]) v += wj[j] * e[((size_t) r * k + j) * width + i];
        o[i] = v;
        ss += v * v;
    }
    const float inv = 1.0f / sqrtf(block_sum(ss) / (float) width + eps);
    for (int i = threadIdx.x; i < width; i += kThreads) o[i] = o[i] * inv * norm[i];
}

}  // namespace

void split_expert_ids(const int32_t* ids, const uint8_t* is_peer, int n_pairs, int32_t* ids_local, int32_t* ids_peer,
                      void* stream) {
    if (n_pairs <= 0) return;
    split_expert_ids_kernel<<<(unsigned) ((n_pairs + 255) / 256), 256, 0, (cudaStream_t) stream>>>(
        ids, is_peer, n_pairs, ids_local, ids_peer);
    check("split_expert_ids");
}

void latent_partial_sum(const float* e, const int32_t* ids, const float* w, int rows, int k, int width, float* partial,
                        void* stream) {
    if (rows <= 0) return;
    if (k > kMaxSlots) throw std::runtime_error("mistral5 latent_partial_sum: more than 16 slots a row");
    latent_partial_sum_kernel<<<dim3(rows), dim3(kThreads), 0, (cudaStream_t) stream>>>(e, ids, w, k, width, partial);
    check("latent_partial_sum");
}

void latent_combine_add(const float* e, const int32_t* ids_local, const float* w, const float* partial, int rows, int k,
                        int width, const float* norm, float eps, float* out, void* stream) {
    if (rows <= 0) return;
    if (k > kMaxSlots) throw std::runtime_error("mistral5 latent_combine_add: more than 16 slots a row");
    bk::launch_pdl(latent_combine_add_kernel, dim3(rows), dim3(kThreads), 0, (cudaStream_t) stream, e, ids_local, w,
        partial, k, width, norm, eps, out);
    check("latent_combine_add");
}

}  // namespace basalt::models::mistral5
