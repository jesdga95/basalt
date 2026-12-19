// src/models/glm5next/kernels/idx_score.cu - see idx_score.hpp: the DSA indexer's pool scores.
//
// One block per token-tile; the token's iq and w go to shared memory once. One warp per pool loads the pooled key
// coalesced across the 32 lanes (one float4 per lane at head_dim == 128, held in registers across all heads) and
// warp-reduces each head's dot before the relu-weighted sum over heads. fp32 pooled keys, no rotary (the architecture
// is nope), and no candidate levels - every visible pool is scored.
#include "models/glm5next/kernels/idx_score.hpp"

#include "basalt/kernels/mma_f16.cuh"
#include "basalt/kernels/mqa_chunk.cuh"

#include <cuda_fp16.h>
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

namespace {

namespace mma_f16 = basalt::kernels::mma_f16;

constexpr int kMmaPools = 64;     // 4 warps * 16 pools per tile
constexpr int kMmaDim = 128;
constexpr int kMmaLd = 136;       // 128 + 8 halfs (16B aligned, bank-conflict free)

__device__ __forceinline__ uint32_t pack_h2_clamped(float a, float b) {
    const __half2 h = __float22half2_rn(make_float2(
        fminf(fmaxf(a, -mma_f16::kFp16Max), mma_f16::kFp16Max),
        fminf(fmaxf(b, -mma_f16::kFp16Max), mma_f16::kFp16Max)));
    return *reinterpret_cast<const uint32_t*>(&h);
}

__global__ void __launch_bounds__(128)
idx_score_mma128_kernel(const float* __restrict__ iq, const float* __restrict__ w, const float* __restrict__ pooled,
                        const int32_t* __restrict__ pos, float* __restrict__ scores, int n_pool, int pool,
                        float w_scale) {
#if __CUDA_ARCH__ >= 800
    __shared__ uint16_t qh[32 * kMmaLd];
    __shared__ uint16_t ph[kMmaPools * kMmaLd];
    __shared__ float ww[32];

    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int id = lane >> 3;
    const int r8 = lane & 7;

    // Load Q [32][128] -> FP16 shared memory (1024 float4s / 128 threads = 8 float4s per thread)
    const float* qbase = iq + (size_t) t * 32 * kMmaDim;
#pragma unroll
    for (int i = tid; i < 32 * (kMmaDim / 4); i += 128) {
        const int h = i >> 5;
        const int e4 = i & 31;
        const float4 qv = reinterpret_cast<const float4*>(qbase + h * kMmaDim)[e4];
        uint2 u;
        u.x = pack_h2_clamped(qv.x, qv.y);
        u.y = pack_h2_clamped(qv.z, qv.w);
        *reinterpret_cast<uint2*>(qh + h * kMmaLd + e4 * 4) = u;
    }
    if (tid < 32) ww[tid] = w[(size_t) t * 32 + tid] * w_scale;
    __syncthreads();

    const int nv = (int) ((pos[t] + 1) / pool);
    float* out = scores + (size_t) t * n_pool;

    const int grp = lane >> 2;         // 0..7
    const int col_pair = (lane & 3) * 2;
    const float w0 = ww[grp];
    const float w1 = ww[grp + 8];
    const float w2 = ww[16 + grp];
    const float w3 = ww[24 + grp];

    for (int p0 = blockIdx.y * kMmaPools; p0 < n_pool; p0 += gridDim.y * kMmaPools) {
        if (p0 >= nv) {
            if (tid < kMmaPools && p0 + tid < n_pool) out[p0 + tid] = -INFINITY;
            continue;
        }
        // Load 64 pools x 128 floats -> FP16 ph (2048 float4s / 128 threads = 16 float4s per thread)
#pragma unroll
        for (int i = tid; i < kMmaPools * (kMmaDim / 4); i += 128) {
            const int pl = i >> 5;
            const int e4 = i & 31;
            const int gp = p0 + pl;
            uint2 u = make_uint2(0, 0);
            if (gp < nv && gp < n_pool) {
                const float4 pv = reinterpret_cast<const float4*>(pooled + (size_t) gp * kMmaDim)[e4];
                u.x = pack_h2_clamped(pv.x, pv.y);
                u.y = pack_h2_clamped(pv.z, pv.w);
            }
            *reinterpret_cast<uint2*>(ph + pl * kMmaLd + e4 * 4) = u;
        }
        __syncthreads();

        // Each warp owns 16 pools: nt=0 (warp*16..warp*16+7), nt=1 (warp*16+8..warp*16+15)
        float c[2][2][4];
#pragma unroll
        for (int g = 0; g < 2; ++g)
#pragma unroll
            for (int nt = 0; nt < 2; ++nt)
                c[g][nt][0] = c[g][nt][1] = c[g][nt][2] = c[g][nt][3] = 0.0f;

#pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
            const int kb = kk * 32;
            uint32_t b[2][4];
#pragma unroll
            for (int nt = 0; nt < 2; ++nt)
                mma_f16::ldsm4(b[nt], ph + ((warp * 2 + nt) * 8 + r8) * kMmaLd + kb + id * 8);
#pragma unroll
            for (int s2 = 0; s2 < 2; ++s2) {
                const int kd = kb + s2 * 16;
#pragma unroll
                for (int g = 0; g < 2; ++g) {
                    uint32_t ah[4];
                    mma_f16::ldsm4(ah, qh + (g * 16 + (id & 1) * 8 + r8) * kMmaLd + kd + (id >> 1) * 8);
                    mma_f16::mma16816h(c[g][0], ah, b[0][2 * s2], b[0][2 * s2 + 1]);
                    mma_f16::mma16816h(c[g][1], ah, b[1][2 * s2], b[1][2 * s2 + 1]);
                }
            }
        }

        // Weighted ReLU sum over 32 heads (each lane holds 4 heads for 2 pools per nt), then reduce over grp=0..7
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            float se = fmaxf(c[0][nt][0], 0.0f) * w0 + fmaxf(c[0][nt][2], 0.0f) * w1
                     + fmaxf(c[1][nt][0], 0.0f) * w2 + fmaxf(c[1][nt][2], 0.0f) * w3;
            float so = fmaxf(c[0][nt][1], 0.0f) * w0 + fmaxf(c[0][nt][3], 0.0f) * w1
                     + fmaxf(c[1][nt][1], 0.0f) * w2 + fmaxf(c[1][nt][3], 0.0f) * w3;
            se += __shfl_xor_sync(0xffffffffu, se, 4);
            se += __shfl_xor_sync(0xffffffffu, se, 8);
            se += __shfl_xor_sync(0xffffffffu, se, 16);
            so += __shfl_xor_sync(0xffffffffu, so, 4);
            so += __shfl_xor_sync(0xffffffffu, so, 8);
            so += __shfl_xor_sync(0xffffffffu, so, 16);
            if (grp == 0) {
                const int pe = p0 + (warp * 2 + nt) * 8 + col_pair;
                if (pe < n_pool) out[pe] = (pe < nv) ? se : -INFINITY;
                if (pe + 1 < n_pool) out[pe + 1] = (pe + 1 < nv) ? so : -INFINITY;
            }
        }
        __syncthreads();
    }
#endif
}

}  // namespace

void idx_score(const float* iq, const float* w, const float* pooled, const int32_t* pos, float* scores, int n_tokens,
               int n_pool, int n_head, int head_dim, int pool, float w_scale, cudaStream_t stream) {
    if (n_tokens <= 0 || n_pool <= 0 || n_head <= 0 || head_dim <= 0 || pool <= 0) return;
    if (head_dim == 128 && n_head == 32 && n_pool >= 64) {
        int dev = 0, cc = 0;
        if (cudaGetDevice(&dev) == cudaSuccess &&
            cudaDeviceGetAttribute(&cc, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess && cc >= 8) {
            constexpr int kBlocks = 2048;
            const int tiles = (n_pool + kMmaPools - 1) / kMmaPools;
            const int want = (kBlocks + n_tokens - 1) / n_tokens;
            const int gy = tiles < want ? tiles : want < 65535 ? want : 65535;
            idx_score_mma128_kernel<<<dim3(n_tokens, gy), 128, 0, stream>>>(
                iq, w, pooled, pos, scores, n_pool, pool, w_scale);
            return;
        }
    }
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
