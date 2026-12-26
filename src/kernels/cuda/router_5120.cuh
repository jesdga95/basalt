// src/kernels/cuda/router_5120.cuh - multi-row FP32 and BF16 router logits stages for n_embd == 5120.
// Included inside router.cu's anonymous namespace so router kernels stay in one CUDA module.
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
            const float4 wg = (c == 0) ? w0[g]
                                       : ld_cs_f4(reinterpret_cast<const float4*>(gate + (size_t) (r0 + g) * n_embd) + i);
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

__device__ __forceinline__ uint2 ld_g_u2(const uint2* p) {
    uint2 v;
    asm volatile("ld.global.v2.u32 {%0, %1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p) : "memory");
    return v;
}

// G gate rows per block for BF16 gates of n_embd == 5120 (1280 packed uint2s = 5 * 256: no bounds checks), c-outer
// streaming for small fixed token counts NT (2..5). Stages c = 0 before pdl_wait(), unpacks each BF16 group once
// across all NT tokens, and preserves router_logits_row's exact FP32 accumulation order (0-ULP match).
template <int G, int NT>
__device__ __forceinline__ void router_logits_5120_bf16_stream_stage(const float* x,
                                                                     const uint16_t* __restrict__ gate, int n_expert,
                                                                     float* __restrict__ logits,
                                                                     float (&red)[G][NT][kLogitThreads / 32]) {
    constexpr int n_embd = 5120;
    constexpr int kWarps = kLogitThreads / 32;
    static_assert(n_embd / 4 == 5 * kLogitThreads, "five uint2 of a row a thread");
    static_assert(G * NT <= kLogitThreads, "a thread a row and token");
    const int r0 = blockIdx.x * G;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    uint2 w0[G];
#pragma unroll
    for (int g = 0; g < G; ++g)
        w0[g] = ld_g_u2(reinterpret_cast<const uint2*>(gate + (size_t) (r0 + g) * n_embd) + tid);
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
            const uint2 u =
                (c == 0) ? w0[g] : reinterpret_cast<const uint2*>(gate + (size_t) (r0 + g) * n_embd)[i];
            const float wg0 = __uint_as_float(u.x << 16);
            const float wg1 = __uint_as_float(u.x & 0xffff0000u);
            const float wg2 = __uint_as_float(u.y << 16);
            const float wg3 = __uint_as_float(u.y & 0xffff0000u);
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                acc[g][t] = fmaf(wg0, vx[t].x, acc[g][t]);
                acc[g][t] = fmaf(wg1, vx[t].y, acc[g][t]);
                acc[g][t] = fmaf(wg2, vx[t].z, acc[g][t]);
                acc[g][t] = fmaf(wg3, vx[t].w, acc[g][t]);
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

template <int G, int NT>
__global__ void __launch_bounds__(kLogitThreads)
router_logits_5120_bf16_stream_kernel(const float* x, const uint16_t* __restrict__ gate, int n_expert,
                                      float* __restrict__ logits) {
    __shared__ float red[G][NT][kLogitThreads / 32];
    router_logits_5120_bf16_stream_stage<G, NT>(x, gate, n_expert, logits, red);
}

// G gate rows per block for BF16 gates of n_embd == 5120, wider windows (T = 6..31 via blockIdx.y): holds all 5
// packed uint2 weight groups per row in registers ahead of pdl_wait() and loops over the block's tokens in
// router_logits_row's exact FP32 accumulation order (0-ULP match).
template <int G>
__device__ __forceinline__ void router_logits_5120_bf16_stage(const float* x,
                                                              const uint16_t* __restrict__ gate, int n_expert,
                                                              int n_tokens, float* __restrict__ logits,
                                                              float (&red)[G][kMaxTok * (kLogitThreads / 32)]) {
    constexpr int n_embd = 5120;
    constexpr int kWarps = kLogitThreads / 32;
    static_assert(n_embd / 4 == 5 * kLogitThreads, "five uint2 of a row a thread");
    static_assert(G * kMaxTok <= kLogitThreads, "a thread a row and token");
    const int r0 = blockIdx.x * G, t0 = blockIdx.y * kMaxTok, nt = min(kMaxTok, n_tokens - t0);
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    uint2 w[G][5];
#pragma unroll
    for (int g = 0; g < G; ++g) {
        const uint2* gr = reinterpret_cast<const uint2*>(gate + (size_t) (r0 + g) * n_embd);
#pragma unroll
        for (int c = 0; c < 5; ++c) w[g][c] = ld_g_u2(gr + tid + c * kLogitThreads);
    }
    pdl_wait();
    pdl_launch_dependents();
    for (int t = 0; t < nt; ++t) {
        const float4* xv = reinterpret_cast<const float4*>(x + (size_t) (t0 + t) * n_embd);
        float acc[G] = {};
#pragma unroll
        for (int c = 0; c < 5; ++c) {
            const float4 vc = xv[tid + c * kLogitThreads];
#pragma unroll
            for (int g = 0; g < G; ++g) {
                const uint2 u = w[g][c];
                acc[g] = fmaf(__uint_as_float(u.x << 16), vc.x, acc[g]);
                acc[g] = fmaf(__uint_as_float(u.x & 0xffff0000u), vc.y, acc[g]);
                acc[g] = fmaf(__uint_as_float(u.y << 16), vc.z, acc[g]);
                acc[g] = fmaf(__uint_as_float(u.y & 0xffff0000u), vc.w, acc[g]);
            }
        }
#pragma unroll
        for (int g = 0; g < G; ++g) {
            const float sum = warp_sum(acc[g]);
            if (lane == 0) red[g][t * kWarps + warp] = sum;
        }
    }
    __syncthreads();
    const int g = tid / kMaxTok, t = tid % kMaxTok;
    if (g < G && t < nt) {
        float s = 0.f;
#pragma unroll
        for (int i = 0; i < kWarps; ++i) s += red[g][t * kWarps + i];
        logits[(size_t) (t0 + t) * n_expert + r0 + g] = s;
    }
}

template <int G>
__global__ void __launch_bounds__(kLogitThreads)
router_logits_5120_bf16_kernel(const float* x, const uint16_t* __restrict__ gate, int n_expert,
                               int n_tokens, float* __restrict__ logits) {
    __shared__ float red[G][kMaxTok * (kLogitThreads / 32)];
    router_logits_5120_bf16_stage<G>(x, gate, n_expert, n_tokens, logits, red);
}
