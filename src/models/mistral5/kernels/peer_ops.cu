// src/models/mistral5/kernels/peer_ops.cu - CUDA kernels for peer-side routed-expert MoE prefill:
// splits routing ids into local vs peer masks, reduces peer expert outputs per token on the peer GPU,
// and combines the peer partial sum with local experts + RMSNorm on the main GPU.
#include "basalt/models/mistral5/kernels.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/throw.hpp"

#include <cuda_runtime.h>

#include <cmath>

namespace basalt::models::mistral5 {

namespace bk = basalt::kernels;

namespace {

constexpr int kThreads = 256;
constexpr int kMaxSlots = 16;

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) basalt::throw_runtime("mistral5 %s: %s", what, cudaGetErrorString(e));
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

__global__ void __launch_bounds__(kThreads) peer_pack_active_kernel(const float* __restrict__ ex_rows,
                                                                    const int32_t* __restrict__ ids_peer, int row_off,
                                                                    int k, int width, float* __restrict__ packed_out,
                                                                    int32_t* __restrict__ packed_pos,
                                                                    int32_t* __restrict__ packed_count, int cap) {
    const int p = blockIdx.x;
    if (ids_peer[p] < 0) return;
    __shared__ int s_idx;
    if (threadIdx.x == 0) s_idx = atomicAdd(packed_count, 1);
    __syncthreads();
    const int idx = s_idx;
    if (idx >= cap) return;
    if (threadIdx.x == 0) packed_pos[idx] = row_off * k + p;
    const float* src = ex_rows + (size_t) p * width;
    float* dst = packed_out + (size_t) idx * width;
    for (int i = threadIdx.x; i < width; i += kThreads) dst[i] = src[i];
}

__global__ void __launch_bounds__(kThreads) peer_scatter_active_kernel(const float* __restrict__ packed_out,
                                                                       const int32_t* __restrict__ packed_pos,
                                                                       const int32_t* __restrict__ packed_count, int cap,
                                                                       int width, float* __restrict__ ex_rows) {
    const int total = *packed_count;
    const int idx = blockIdx.x;
    if (total > cap || idx >= total) return;
    const int p = packed_pos[idx];
    const float* src = packed_out + (size_t) idx * width;
    float* dst = ex_rows + (size_t) p * width;
    for (int i = threadIdx.x; i < width; i += kThreads) dst[i] = src[i];
}

// Preserves the exact 0..k-1 slot-order FP32 sum of ops.cu's latent_combine_kernel when *packed_count <= cap;
// falls back to partial + local active slots if a routing spike exceeded cap.
template <bool Full>
__global__ void __launch_bounds__(kThreads) latent_combine_exact_or_add_kernel(
    const float* __restrict__ e, const int32_t* __restrict__ ids_local, const float* __restrict__ w,
    const float* __restrict__ partial, const int32_t* __restrict__ packed_count, int cap, int k, int width,
    const float* __restrict__ norm, float eps, float* __restrict__ out) {
    bk::pdl_wait();
    const bool exact = (*packed_count <= cap);
    if constexpr (Full) k = 10, width = 3 * kThreads;
    const int count = Full ? 3 : (width + kThreads - 1 - (int) threadIdx.x) / kThreads;
    float saved[3];
    const int r = blockIdx.x;
    float* o = out + (size_t) r * width;
    const float* p = partial + (size_t) r * width;
    float wj[kMaxSlots];
    bool active[kMaxSlots];
#pragma unroll
    for (int j = 0; j < kMaxSlots; ++j) {
        const bool ok = j < k && (exact || ids_local[(size_t) r * k + j] >= 0);
        active[j] = ok;
        wj[j] = ok ? w[(size_t) r * k + j] : 0.f;
    }
    float ss = 0.f;
    for (int c = 0; c < count; ++c) {
        const int i = threadIdx.x + c * kThreads;
        float ev[kMaxSlots];
#pragma unroll
        for (int j = 0; j < kMaxSlots; ++j) ev[j] = active[j] ? e[((size_t) r * k + j) * width + i] : 0.f;
        float v = exact ? 0.f : p[i];
#pragma unroll
        for (int j = 0; j < kMaxSlots; ++j)
            if (active[j]) v += wj[j] * ev[j];
        if constexpr (Full) saved[c] = v;
        else o[i] = v;
        ss += v * v;
    }
    const float inv = 1.0f / sqrtf(block_sum(ss) / (float) width + eps);
    for (int c = 0; c < count; ++c) {
        const int i = threadIdx.x + c * kThreads;
        o[i] = (Full ? saved[c] : o[i]) * inv * norm[i];
    }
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
    if (k > kMaxSlots) basalt::throw_runtime("mistral5 latent_combine_add: more than 16 slots a row");
    bk::launch_pdl(latent_combine_add_kernel, dim3(rows), dim3(kThreads), 0, (cudaStream_t) stream, e, ids_local, w,
        partial, k, width, norm, eps, out);
    check("latent_combine_add");
}

void peer_pack_active(const float* ex_rows, const int32_t* ids_peer, int row_off, int rows, int k, int width,
                      float* packed_out, int32_t* packed_pos, int32_t* packed_count, int cap, void* stream) {
    if (rows <= 0 || k <= 0 || cap <= 0) return;
    peer_pack_active_kernel<<<rows * k, kThreads, 0, (cudaStream_t) stream>>>(ex_rows, ids_peer, row_off, k, width,
                                                                              packed_out, packed_pos, packed_count, cap);
    check("peer_pack_active");
}

void peer_scatter_active(const float* packed_out, const int32_t* packed_pos, const int32_t* packed_count, int cap,
                         int width, float* ex_rows, void* stream) {
    if (cap <= 0) return;
    peer_scatter_active_kernel<<<cap, kThreads, 0, (cudaStream_t) stream>>>(packed_out, packed_pos, packed_count, cap,
                                                                            width, ex_rows);
    check("peer_scatter_active");
}

void latent_combine_exact_or_add(const float* e, const int32_t* ids_local, const float* w, const float* partial,
                                 const int32_t* packed_count, int cap, int rows, int k, int width, const float* norm,
                                 float eps, float* out, void* stream) {
    if (rows <= 0) return;
    if (k > kMaxSlots) basalt::throw_runtime("mistral5 latent_combine_exact_or_add: more than 16 slots a row");
    auto kernel = k == 10 && width == 3 * kThreads ? latent_combine_exact_or_add_kernel<true>
                                                   : latent_combine_exact_or_add_kernel<false>;
    bk::launch_pdl(kernel, dim3(rows), dim3(kThreads), 0, (cudaStream_t) stream, e, ids_local, w, partial, packed_count,
                   cap, k, width, norm, eps, out);
    check("latent_combine_exact_or_add");
}

}  // namespace basalt::models::mistral5
