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

// out[r] = rms(a[r] + b[r]) * norm; out may be a or b.
__global__ void __launch_bounds__(kThreads) latent_sum_norm_kernel(const float* a, const float* b, int width,
                                                                   const float* norm, float eps, float* out) {
    const size_t o = (size_t) blockIdx.x * width;
    float ss = 0.f;
    for (int i = threadIdx.x; i < width; i += kThreads) {
        const float v = a[o + i] + b[o + i];
        out[o + i] = v;
        ss += v * v;
    }
    const float inv = 1.0f / sqrtf(block_sum(ss) / (float) width + eps);
    for (int i = threadIdx.x; i < width; i += kThreads) out[o + i] = out[o + i] * inv * norm[i];
}

}  // namespace

void latent_sum_norm(const float* a, const float* b, int rows, int width, const float* norm, float eps, float* out,
                     void* stream) {
    if (rows <= 0) return;
    latent_sum_norm_kernel<<<rows, kThreads, 0, (cudaStream_t) stream>>>(a, b, width, norm, eps, out);
    check("latent_sum_norm");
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
