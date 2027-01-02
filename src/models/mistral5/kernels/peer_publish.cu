// src/models/mistral5/kernels/peer_publish.cu - Publish a residual read and its compact mirror in one pass.
#include "basalt/throw.hpp"
#include "basalt/models/mistral5/kernels.hpp"

#include "basalt/kernels/bf16_bits.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/prefill/mxfp8_scale.cuh"
#include "models/mistral5/kernels/q8_1_put.cuh"

#include <cooperative_groups.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
namespace basalt::models::mistral5::asym {
namespace {

namespace bk = basalt::kernels;
namespace cg = cooperative_groups;

constexpr int kSplit = 8; // blocks a row: a cluster, their norms' sums through each other's shared memory
constexpr int kThreads = 128;
constexpr int kPer = 4; // values a thread at most: rows of up to kSplit * kThreads * kPer = 4,096

__device__ __forceinline__ float sigmoidf(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ void publish(float xi, Q81* y, Q81* copy, int64_t i) {
    float amax = fabsf(xi), sum = xi;
#pragma unroll
    for (int o = 16; o; o >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        sum += __shfl_xor_sync(0xffffffffu, sum, o);
    }
    const float d = basalt::kernels::q8_1_finite(amax / 127.0f);
    copy[i / 32].qs[i % 32] = y[i / 32].qs[i % 32] = basalt::kernels::q8_1_quant(xi, d, amax);
    if (i % 32 == 0) copy[i / 32].ds = y[i / 32].ds = basalt::kernels::q8_1_ds(d, sum);
}

struct StepArgs {
    float* streams;
    const float *update, *update2, *write, *retain;
    float max_forget, eps;
    int width, reads;
    StreamRead read[2];
    Q81* copy;
};

// Row blockIdx.y, its slice blockIdx.x of width / kSplit values (thread t its values t + kThreads k).
template <int Width, int Reads> __device__ __forceinline__ void step(const StepArgs& a, int r, int slice) {
    // A full slice has the same number of values on every lane. Only a partial slice needs bounds tests.
    constexpr bool full = Width != 0;
    constexpr int per = full ? Width / (kSplit * kThreads) : kPer;
    static_assert(Width % (kSplit * kThreads) == 0);
    __shared__ float2 part[kThreads / 32];
    __shared__ float2 slice_sum[kSplit];
    const int W = full ? Width : a.width, n = W / kSplit, base = slice * n;
    // Make the destination CTAs resident while the immutable gates are read.
    // The local barrier below still covers every warp's freshly produced sum.
    cg::cluster_group cl = cg::this_cluster();
    auto started = cl.barrier_arrive();
    const int lane = threadIdx.x & 31;
    const int bank = (lane >> 2) & 3, member = lane & 3;
    const float* p = bank < 2 ? (bank == 0 ? a.write : a.retain)
                              : (bank == 2 ? a.read[0].logit : a.read[Reads - 1].logit);
    const float gate = p ? p[member == 3 ? 0 : member] : 0.f;
    float f[Reads][kStreams], nrm[Reads][per];
#pragma unroll
    for (int j = 0; j < Reads; ++j)
#pragma unroll
        for (int k = 0; k < per; ++k)
            nrm[j][k] = a.read[j].norm[base + threadIdx.x + k * kThreads];
    const float sig = sigmoidf(bank == 1 ? -gate : gate);
    float wr[kStreams], ret[kStreams];
#pragma unroll
    for (int s = 0; s < kStreams; ++s) {
        wr[s] = 2.0f * __shfl_sync(0xffffffffu, sig, s);
        ret[s] = 1.0f - a.max_forget * __shfl_sync(0xffffffffu, sig, 4 + s);
#pragma unroll
        for (int j = 0; j < Reads; ++j) f[j][s] = __shfl_sync(0xffffffffu, sig, 8 + 4 * j + s);
    }
    bk::pdl_wait();
    float* x = a.streams + (size_t)r * kStreams * W;
    float v[kStreams][per];
#pragma unroll
    for (int k = 0; k < per; ++k) {
        const int i = base + threadIdx.x + k * kThreads;
        if (!full && threadIdx.x + k * kThreads >= n) break;
        float u = 0.f;
        if (a.write) {
            u = a.update[(size_t)r * W + i];
            if (a.update2) u += a.update2[(size_t)r * W + i];
        }
#pragma unroll
        for (int s = 0; s < kStreams; ++s) {
            float xs = x[(size_t)s * W + i];
            if (a.write) {
                xs = xs * ret[s] + u * wr[s];
                x[(size_t)s * W + i] = xs;
            }
            v[s][k] = xs;
        }
    }
    bk::pdl_launch_dependents();
    float o[2][per], ss[2] = {0.f, 0.f};
#pragma unroll
    for (int k = 0; k < per; ++k) {
        const bool in = (full || threadIdx.x + k * kThreads < n);
#pragma unroll
        for (int j = 0; j < Reads; ++j) {
            float t = 0.f;
            if (in)
#pragma unroll
                for (int s = 0; s < kStreams; ++s)
                    t += f[j][s] * v[s][k];
            o[j][k] = t;
            ss[j] += t * t;
        }
    }
    // the row's sums: each block's in warp order, then the cluster's in block order
#pragma unroll
    for (int o2 = 16; o2; o2 >>= 1) {
        ss[0] += __shfl_xor_sync(0xffffffffu, ss[0], o2);
        ss[1] += __shfl_xor_sync(0xffffffffu, ss[1], o2);
    }
    if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = make_float2(ss[0], ss[1]);
    cl.barrier_wait(static_cast<decltype(started)&&>(started));
    __syncthreads();
    if (threadIdx.x < kSplit) {
        float2 t = make_float2(0.f, 0.f);
        for (int w = 0; w < kThreads / 32; ++w)
            t.x += part[w].x, t.y += part[w].y;
        *cl.map_shared_rank(slice_sum + slice, threadIdx.x) = t;
    }
    cl.sync();
    float2 tot = make_float2(0.f, 0.f);
    for (int b = 0; b < kSplit; ++b)
        tot.x += slice_sum[b].x, tot.y += slice_sum[b].y;
    // One CTA owns exactly 384 channels = 12 Q8_1 codes = 432 bytes.
    // The local output still uses the original quantizer and warp order.
    __shared__ __align__(16) Q81 stage[12];
    static_assert(Width == 3072 && sizeof(stage) == 27 * sizeof(uint4));
    const float inv[2] = {1.0f / sqrtf(tot.x / (float)W + a.eps), 1.0f / sqrtf(tot.y / (float)W + a.eps)};
#pragma unroll
    for (int j = 0; j < Reads; ++j) {
        const StreamRead& rd = a.read[j];
#pragma unroll
        for (int k = 0; k < per; ++k) {
            if (!full && threadIdx.x + k * kThreads >= n) break;
            const int i = base + threadIdx.x + k * kThreads;
            const float y = o[j][k] * inv[j] * nrm[j][k];
            rd.out[(size_t)r * W + i] = y;
            if (rd.out_q) {
                {
                    publish(y, static_cast<Q81*>(rd.out_q) + (size_t)r * (W / 32) + base / 32, stage, i - base);
                }
            }
        }
    }
    {
        __syncthreads();
        if (threadIdx.x < 27) {
            auto* dst = reinterpret_cast<uint4*>(a.copy + (size_t)r * (W / 32) + base / 32);
            dst[threadIdx.x] = reinterpret_cast<const uint4*>(stage)[threadIdx.x];
        }
    }
}

template <int Width, int Reads>
__global__ void __cluster_dims__(kSplit, 1, 1) __launch_bounds__(kThreads) step_kernel(const StepArgs a) {
    step<Width, Reads>(a, blockIdx.y, blockIdx.x);
}

} // namespace
void publish_step(float* streams, const float* u, const float* u2, const float* write, const float* retain, float max_forget,
                  const StreamRead* reads, int n, float eps, int rows, void* copy, cudaStream_t st) {
    if (rows <= 0 || rows > 4 || n < 1 || n > 2 || !copy || !reads[n - 1].out_q || (n == 2 && reads[0].out_q))
        basalt::throw_runtime("peer projection invalid mirror");
    StepArgs a{streams, u, u2, write, retain, max_forget, eps, 3072, n, {}, static_cast<Q81*>(copy)};
    for (int j = 0; j < n; ++j)
        a.read[j] = reads[j];
    const auto kernel = n == 1 ? step_kernel<3072, 1> : step_kernel<3072, 2>;
    kernels::launch_pdl(kernel, dim3(kSplit, (unsigned)rows), dim3(kThreads), 0, st, a);
    if (cudaPeekAtLastError() != cudaSuccess) basalt::throw_runtime("peer projection publish failed");
}
} // namespace basalt::models::mistral5::asym
