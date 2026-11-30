// src/models/glm5next/kernels/idx_score.cu - see idx_score.hpp: the DSA indexer's pool scores.
//
// One block per token-tile; the token's iq and w go to shared memory once. One warp per pool loads the pooled key
// coalesced across the 32 lanes (one float4 per lane at head_dim == 128, held in registers across all heads) and
// warp-reduces each head's dot before the relu-weighted sum over heads. fp32 pooled keys, no rotary (the architecture
// is nope), and no candidate levels - every visible pool is scored.
#include "models/glm5next/kernels/idx_score.hpp"

#include "basalt/kernels/mqa_chunk.cuh"

#include <cuda_runtime.h>

namespace basalt::models::glm5next {
namespace {

constexpr int kWarps = 4;
constexpr int kThreads = kWarps * 32;

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int m = 16; m > 0; m >>= 1) v += __shfl_xor_sync(0xffffffffu, v, m);
    return v;
}

__global__ void __launch_bounds__(kThreads)
idx_score_kernel(const float* __restrict__ iq, const float* __restrict__ w, const float* __restrict__ pooled,
                 const int32_t* __restrict__ pos, float* __restrict__ scores, int n_pool, int n_head, int head_dim,
                 int pool, float w_scale) {
    extern __shared__ float smem[];
    float* q = smem;                          // [n_head][head_dim]
    float* ww = smem + n_head * head_dim;     // [n_head]
    float* heads = ww + n_head;               // [kWarps][32]: a pool's head dots, by warp
    const int t = blockIdx.x;
    for (int i = threadIdx.x; i < n_head * head_dim; i += kThreads) q[i] = iq[(size_t) t * n_head * head_dim + i];
    if (threadIdx.x < n_head) ww[threadIdx.x] = w[(size_t) t * n_head + threadIdx.x] * w_scale;
    __syncthreads();

    const int nv = (int) ((pos[t] + 1) / pool);  // pools a token at pos[t] can see
    float* out = scores + (size_t) t * n_pool;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    for (int p = blockIdx.y * kWarps + warp; p < n_pool; p += gridDim.y * kWarps) {
        if (p >= nv) {
            if (lane == 0) out[p] = -INFINITY;
            continue;
        }
        const float* prow = pooled + (size_t) p * head_dim;
        float s = 0.0f;
        if (head_dim == 128 && n_head == 32) {
            // every head's lane sums at once, then the transposed reduction of the shared MQA stage (one shuffle a head
            // instead of five): each head's 32 sums meet in warp_sum's pairs and order, so its dot is warp_sum's bits,
            // and lane h ends with head h's
            const float4 pv = reinterpret_cast<const float4*>(prow)[lane];
            float v[32];
#pragma unroll
            for (int h = 0; h < 32; ++h) {
                const float4 qv = reinterpret_cast<const float4*>(q + h * 128)[lane];
                v[h] = qv.x * pv.x + qv.y * pv.y + qv.z * pv.z + qv.w * pv.w;
            }
            namespace mqa = basalt::kernels::mqa;
            mqa::halve_heads<16>(v, lane, 16);
            mqa::halve_heads<8>(v, lane, 8);
            mqa::halve_heads<4>(v, lane, 4);
            mqa::halve_heads<2>(v, lane, 2);
            mqa::halve_heads<1>(v, lane, 1);
            float* hs = heads + warp * 32;
            __syncwarp();
            hs[lane] = v[0];
            __syncwarp();
            if (lane == 0)
                for (int h = 0; h < 32; ++h) {
                    const float acc = hs[h];
                    s += fmaxf(acc, 0.0f) * ww[h];
                }
        } else if (head_dim == 128) {
            const float4 pv = reinterpret_cast<const float4*>(prow)[lane];
            for (int h = 0; h < n_head; ++h) {
                const float4 qv = reinterpret_cast<const float4*>(q + h * 128)[lane];
                const float acc = warp_sum(qv.x * pv.x + qv.y * pv.y + qv.z * pv.z + qv.w * pv.w);
                if (lane == 0) s += fmaxf(acc, 0.0f) * ww[h];
            }
        } else {
            for (int h = 0; h < n_head; ++h) {
                const float* qrow = q + h * head_dim;
                float acc = 0.0f;
                for (int d = lane; d < head_dim; d += 32) acc += qrow[d] * prow[d];
                acc = warp_sum(acc);
                if (lane == 0) s += fmaxf(acc, 0.0f) * ww[h];
            }
        }
        if (lane == 0) out[p] = s;
    }
}

}  // namespace

void idx_score(const float* iq, const float* w, const float* pooled, const int32_t* pos, float* scores, int n_tokens,
               int n_pool, int n_head, int head_dim, int pool, float w_scale, cudaStream_t stream) {
    if (n_tokens <= 0 || n_pool <= 0 || n_head <= 0 || head_dim <= 0 || pool <= 0) return;
    // A block fills its token's query once and then scores pools a warp at a time, so a window's blocks each take a run
    // of pools: about kBlocks over the window keep the card full without refilling the query for every four pools.
    constexpr int kBlocks = 2048;
    const int row_groups = (n_pool + kWarps - 1) / kWarps;
    const int want = (kBlocks + n_tokens - 1) / n_tokens;
    const int gy = row_groups < want ? row_groups : want < 65535 ? want : 65535;
    const size_t smem = (size_t) (n_head * head_dim + n_head + kWarps * 32) * sizeof(float);
    const dim3 grid(n_tokens, gy);
    idx_score_kernel<<<grid, kThreads, smem, stream>>>(iq, w, pooled, pos, scores, n_pool, n_head, head_dim, pool,
                                                       w_scale);
}

}  // namespace basalt::models::glm5next
