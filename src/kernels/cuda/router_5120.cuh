// src/kernels/cuda/router_5120.cuh - 5120-wide cache-streaming FP32 router logits kernel, included inside router.cu's
// anonymous namespace.
#pragma once

__device__ __forceinline__ float4 ld_cs_f4(const void* p) {
    float4 v;
    asm volatile("ld.global.cs.v4.f32 {%0,%1,%2,%3}, [%4];"
                 : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(p));
    return v;
}

// G gate rows per block for 5120-wide FP32 rows (5 float4s per thread), c-outer streaming over gate with cache-streaming
// loads so each activation float4 is read once for G rows and each weight float4 once for NT tokens. Stages the first
// column group of immutable gate weights ahead of pdl_wait() so weight fetches overlap the producer's tail. Preserves
// router_logits_row's exact per-thread/warp summation order bit-for-bit.
template <int G, int NT>
__global__ void __launch_bounds__(kLogitThreads)
router_logits_5120_kernel(const float* x, const float* __restrict__ gate, int n_expert, float* __restrict__ logits) {
    constexpr int n_embd = 5120;
    constexpr int kWarps = kLogitThreads / 32;
    __shared__ float red[G][NT][kWarps];
    const int tid = (int) threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int r0 = (int) blockIdx.x * G;
    float4 w0[G];
#pragma unroll
    for (int g = 0; g < G; ++g)
        w0[g] = ld_cs_f4(reinterpret_cast<const float4*>(gate + (size_t) (r0 + g) * n_embd) + tid);
    pdl_wait();
    pdl_launch_dependents();
    float acc[G][NT] = {};
#pragma unroll
    for (int c = 0; c < 5; ++c) {
        const int i = tid + c * kLogitThreads;
        float4 vx[NT];
#pragma unroll
        for (int t = 0; t < NT; ++t) vx[t] = reinterpret_cast<const float4*>(x + (size_t) t * n_embd)[i];
#pragma unroll
        for (int g = 0; g < G; ++g) {
            const float4 wg =
                (c == 0) ? w0[g] : ld_cs_f4(reinterpret_cast<const float4*>(gate + (size_t) (r0 + g) * n_embd) + i);
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                acc[g][t] = fmaf(wg.x, vx[t].x, acc[g][t]);
                acc[g][t] = fmaf(wg.y, vx[t].y, acc[g][t]);
                acc[g][t] = fmaf(wg.z, vx[t].z, acc[g][t]);
                acc[g][t] = fmaf(wg.w, vx[t].w, acc[g][t]);
            }
        }
    }
#pragma unroll
    for (int g = 0; g < G; ++g) {
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            const float sum = warp_sum(acc[g][t]);
            if (lane == 0) red[g][t][warp] = sum;
        }
    }
    __syncthreads();
    if (tid < G * NT) {
        const int g = tid / NT, t = tid % NT;
        float s = 0.f;
#pragma unroll
        for (int i = 0; i < kWarps; ++i) s += red[g][t][i];
        logits[(size_t) t * n_expert + r0 + g] = s;
    }
}
