// src/models/hyv3/kernels/ops.cu - see ops.hpp.
//
// The attention is a block per (row, head): each warp walks its share of the cells with an online softmax over the 128
// values (four per lane), and the warps' partial sums are merged at the end.
#include "models/hyv3/kernels/ops.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstring>

namespace basalt::models::hyv3 {
namespace {

constexpr int kHd = 128, kAttnWarps = 8;

__global__ void __launch_bounds__(kAttnWarps * 32) k_attn128(const float* __restrict__ q, const __half* __restrict__ kc,
                                                             const __half* __restrict__ vc, float* __restrict__ out, int64_t pos0,
                                                             int n_head, int n_kv) {
    const int h = blockIdx.x, t = blockIdx.y;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int kvh = h / (n_head / n_kv);
    const int64_t n_cells = pos0 + t + 1;
    const float* qr = q + ((size_t) t * n_head + h) * kHd;
    const float scale = rsqrtf((float) kHd);
    float qv[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) qv[j] = qr[lane * 4 + j] * scale;
    float m = -INFINITY, l = 0.0f, acc[4] = {0.f, 0.f, 0.f, 0.f};
    for (int64_t c = warp; c < n_cells; c += kAttnWarps) {
        const __half* kr = kc + ((size_t) c * n_kv + kvh) * kHd + lane * 4;
        float dot = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) dot = fmaf(qv[j], __half2float(kr[j]), dot);
        for (int o = 16; o > 0; o >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, o);
        const float mn = fmaxf(m, dot);
        const float corr = __expf(m - mn), e = __expf(dot - mn);
        const __half* vr = vc + ((size_t) c * n_kv + kvh) * kHd + lane * 4;
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[j] = fmaf(acc[j], corr, e * __half2float(vr[j]));
        l = fmaf(l, corr, e);
        m = mn;
    }
    __shared__ float sm[kAttnWarps], sl[kAttnWarps], sacc[kAttnWarps][kHd];
    if (lane == 0) {
        sm[warp] = m;
        sl[warp] = l;
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) sacc[warp][lane * 4 + j] = acc[j];
    __syncthreads();
    if (threadIdx.x < kHd) {
        float M = -INFINITY;
        for (int w = 0; w < kAttnWarps; ++w) M = fmaxf(M, sm[w]);
        float L = 0.0f, o = 0.0f;
        for (int w = 0; w < kAttnWarps; ++w) {
            if (sm[w] == -INFINITY) continue;   // a warp that saw no cell
            const float f = __expf(sm[w] - M);
            L = fmaf(sl[w], f, L);
            o = fmaf(sacc[w][threadIdx.x], f, o);
        }
        out[((size_t) t * n_head + h) * kHd + threadIdx.x] = o / L;
    }
}

__global__ void k_weighted_sum_block(RowPtrs r, const float* __restrict__ w, int K, int n, float* __restrict__ out) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int t = blockIdx.y;
    float v[kMaxExpertsPerToken];
#pragma unroll
    for (int k = 0; k < kMaxExpertsPerToken; ++k) v[k] = k < K ? r.p[t * K + k][i] : 0.f;   // all loads in flight first
    float s = 0.f;
#pragma unroll
    for (int k = 0; k < kMaxExpertsPerToken; ++k)
        if (k < K) s = fmaf(w[(size_t) t * K + k], v[k], s);
    out[(size_t) t * n + i] = s;
}

struct PutWords {
    int w[kPlanWords];
};

__global__ void k_put_words(const PutWords s, int* __restrict__ dst, int n) {
    for (int i = threadIdx.x; i < n; i += blockDim.x) dst[i] = s.w[i];
}

}  // namespace

void attn128(const float* q, const uint16_t* kc, const uint16_t* vc, float* out, int64_t pos0, int T, int n_head, int n_kv,
             cudaStream_t stream) {
    if (T <= 0) return;
    k_attn128<<<dim3((unsigned) n_head, (unsigned) T), kAttnWarps * 32, 0, stream>>>(q, (const __half*) kc, (const __half*) vc, out,
                                                                                     pos0, n_head, n_kv);
}

void weighted_sum_block(const RowPtrs& rows, const float* w, int n_tokens, int K, int n, float* out, cudaStream_t stream) {
    k_weighted_sum_block<<<dim3((unsigned) ((n + 255) / 256), (unsigned) n_tokens), 256, 0, stream>>>(rows, w, K, n, out);
}

void put_words(const void* src, void* dst, int n_words, cudaStream_t stream) {
    PutWords s;
    std::memcpy(s.w, src, (size_t) n_words * 4);
    k_put_words<<<1, 256, 0, stream>>>(s, (int*) dst, n_words);
}

}  // namespace basalt::models::hyv3
