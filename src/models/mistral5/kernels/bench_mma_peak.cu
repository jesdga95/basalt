// src/models/mistral5/kernels/bench_mma_peak.cu - register-resident throughput probe of the block-scaled W4A8 MMA
// (mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32 ... e4m3.e2m1 ... ue8m0).
#include "basalt/throw.hpp"
#include "bench_mma_peak.hpp"

#include <cuda_runtime.h>

#include <cstdio>

namespace basalt::models::mistral5::mma_peak_detail {
namespace {

constexpr int kChains = 8;
constexpr int kThreads = 256;
constexpr int kWarps = kThreads / 32;
constexpr double kFlopPerMma = 2.0 * 16.0 * 8.0 * 32.0;

__device__ __forceinline__ void mma_w4a8(float* c, unsigned a0, unsigned a1, unsigned a2, unsigned a3, unsigned b0,
                                         unsigned b1, unsigned sfa, unsigned sfb) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 1200
    // This capability has no block-scaled warp MMA at all, and this probe times exactly that instruction, so
    // there is nothing to substitute: run_mma_peak_bench() says so on these targets and the kernel is never
    // launched, which is why the body here stays empty.
    (void)c; (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1; (void)sfa; (void)sfb;
#else
    constexpr unsigned short kBid = 0;
    constexpr unsigned short kTid = 0;
    asm volatile("mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e2m1.f32.ue8m0 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%11,%12}, {%13}, {%14,%15};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sfa), "h"(kBid), "h"(kTid), "r"(sfb),
                   "h"(kBid), "h"(kTid));
#endif
}

__global__ void __launch_bounds__(kThreads) mma_peak_kernel(float* __restrict__ out, unsigned long long iters) {
    float c[kChains][4] = {};
    const unsigned a0 = 0x38383838u, a1 = 0x38383838u, a2 = 0x38383838u, a3 = 0x38383838u;
    const unsigned b0 = 0x08080808u, b1 = 0x08080808u;
    const unsigned sfa = 0x7f7f7f7fu, sfb = 0x7f7f7f7fu;
    for (unsigned long long it = 0; it < iters; ++it) {
#pragma unroll
        for (int k = 0; k < kChains; ++k) mma_w4a8(c[k], a0, a1, a2, a3, b0, b1, sfa, sfb);
    }
    float sum = 0.f;
#pragma unroll
    for (int k = 0; k < kChains; ++k) sum += c[k][0] + c[k][1] + c[k][2] + c[k][3];
    out[(size_t) blockIdx.x * blockDim.x + threadIdx.x] = sum;
}

}  // namespace

void run_mma_peak_bench() {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) basalt::throw_runtime("cudaGetDevice failed");
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, dev) != cudaSuccess) basalt::throw_runtime("cudaGetDeviceProperties failed");
    const int max_blocks = prop.multiProcessorCount * 8;
    if (prop.major < 12) {
        // The probe times the block-scaled W4A8 MMA itself, which this compute capability does not have.
        std::printf("MMA PEAK mxf8f6f4 e4m3xe2m1 m16n8k32: not available on sm_%d%d (no block-scaled warp MMA)\n",
                    prop.major, prop.minor);
        return;
    }
    float* d_out = nullptr;
    if (cudaMalloc(&d_out, (size_t) max_blocks * kThreads * sizeof(float)) != cudaSuccess)
        basalt::throw_runtime("cudaMalloc failed");
    const unsigned long long iters = 1024;
    const int reps = 64;
    cudaEvent_t e0 = nullptr, e1 = nullptr;
    if (cudaEventCreate(&e0) != cudaSuccess || cudaEventCreate(&e1) != cudaSuccess)
        basalt::throw_runtime("cudaEventCreate failed");
    for (int per_sm : {1, 2, 4, 8}) {
        const int blocks = prop.multiProcessorCount * per_sm;
        for (int i = 0; i < 3; ++i) mma_peak_kernel<<<blocks, kThreads>>>(d_out, iters);
        if (cudaDeviceSynchronize() != cudaSuccess) basalt::throw_runtime("mma peak warmup failed");
        if (cudaEventRecord(e0) != cudaSuccess) basalt::throw_runtime("cudaEventRecord failed");
        for (int i = 0; i < reps; ++i) mma_peak_kernel<<<blocks, kThreads>>>(d_out, iters);
        if (cudaEventRecord(e1) != cudaSuccess) basalt::throw_runtime("cudaEventRecord failed");
        if (cudaEventSynchronize(e1) != cudaSuccess) basalt::throw_runtime("mma peak synchronize failed");
        float ms = 0.f;
        if (cudaEventElapsedTime(&ms, e0, e1) != cudaSuccess) basalt::throw_runtime("cudaEventElapsedTime failed");
        const double mma_ops = (double) blocks * kWarps * kChains * (double) iters * reps;
        const double tflops = mma_ops * kFlopPerMma / ((double) ms * 1e-3) / 1e12;
        std::printf("MMA PEAK mxf8f6f4 e4m3xe2m1 m16n8k32 blocks/SM=%d: %.1f TFLOPS  (%.2f ms, %d SMs, %d blocks x "
                    "%d warps, %d chains, %.2f G-mma)\n",
                    per_sm, tflops, (double) ms, prop.multiProcessorCount, blocks, kWarps, kChains, mma_ops / 1e9);
    }
    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
    cudaFree(d_out);
}

}  // namespace basalt::models::mistral5::mma_peak_detail
