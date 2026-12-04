// src/models/glm5next/kernels/kpool.cu - see kpool.hpp: the DSA indexer's key pooling.
//
// One thread per (pool, channel). The softmax is over a pool's own <= kPoolMax slots, so each thread holds the slot
// scores and keys in registers and reduces them itself - no cross-thread reduction. The stable softmax subtracts the
// slot max (llama.cpp soft_max), then weights the keys by exp(score - max) / sum(exp). The pool's result depends only
// on its own slots, so a window of pools is fully parallel.
#include "models/glm5next/kernels/kpool.hpp"

#include <cuda_runtime.h>

namespace basalt::models::glm5next {
namespace {

__global__ void kpool_compress_kernel(const float* __restrict__ key, const float* __restrict__ gate,
                                      const float* __restrict__ ape, float* __restrict__ out, int n_pools, int kpool,
                                      int head_dim) {
    const int gid = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = n_pools * head_dim;
    if (gid >= total) return;
    const int pool = gid / head_dim;
    const int d = gid - pool * head_dim;

    const size_t base = (size_t) pool * kpool * head_dim + d;
    const float* krow = key + base;
    const float* grow = gate + base;

    float sc[kPoolMax];
    float m = -3.402823466e+38f;  // -FLT_MAX
    for (int s = 0; s < kpool; ++s) {
        sc[s] = grow[(size_t) s * head_dim] + ape[(size_t) s * head_dim + d];
        m = fmaxf(m, sc[s]);
    }
    float den = 0.0f;
    float acc = 0.0f;
    for (int s = 0; s < kpool; ++s) {
        const float e = expf(sc[s] - m);
        den += e;
        acc = fmaf(e, krow[(size_t) s * head_dim], acc);
    }
    out[(size_t) pool * head_dim + d] = acc / den;
}

// Pool j of the window: its kpool rows, the ones before the window from the pending slots, the rest from the window.
__global__ void kpool_stage_kernel(const float* __restrict__ key, const float* __restrict__ gate,
                                   const float* __restrict__ pend, size_t pend_rows, float* __restrict__ stage_k,
                                   float* __restrict__ stage_g, long long first, long long pos, int n_new, int kpool,
                                   int head_dim) {
    const long long gid = (long long) blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= (long long) n_new * kpool * head_dim) return;
    const int d = (int) (gid % head_dim);
    const int r = (int) ((gid / head_dim) % kpool);
    const int j = (int) (gid / ((long long) head_dim * kpool));
    const long long q = first + (long long) j * kpool - (kpool - 1) + r;
    const size_t at = (size_t) gid;
    if (q >= pos) {
        stage_k[at] = key[(size_t) (q - pos) * head_dim + d];
        stage_g[at] = gate[(size_t) (q - pos) * head_dim + d];
    } else {
        const int slot = (int) (q % kpool);
        stage_k[at] = pend[(size_t) slot * head_dim + d];
        stage_g[at] = pend[(pend_rows + slot) * head_dim + d];
    }
}

// Pending slot s: the window's last token in it, if the window has one.
__global__ void kpool_pend_kernel(const float* __restrict__ key, const float* __restrict__ gate, float* __restrict__ pend,
                                  size_t pend_rows, long long pos, int T, int kpool, int head_dim) {
    const int gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= (kpool - 1) * head_dim) return;
    const int s = gid / head_dim, d = gid % head_dim;
    const long long last = pos + T - 1;
    const long long g = last - (((last % kpool) - s + kpool) % kpool);   // the latest position <= last in slot s
    if (g < pos) return;
    pend[(size_t) s * head_dim + d] = key[(size_t) (g - pos) * head_dim + d];
    pend[(pend_rows + s) * head_dim + d] = gate[(size_t) (g - pos) * head_dim + d];
}

}  // namespace

void kpool_stage(const float* key, const float* gate, float* pend, size_t pend_rows, float* stage_k, float* stage_g,
                 long long pos, int T, int kpool, int head_dim, cudaStream_t stream) {
    if (T <= 0 || kpool <= 0 || head_dim <= 0) return;
    const long long r = (pos + 1) % kpool;
    const long long first = pos + (r == 0 ? 0 : kpool - r);   // the window's first pool-completing position
    const int n_new = (int) ((pos + T) / kpool - pos / kpool);
    const int block = 256;
    if (n_new > 0) {
        const long long total = (long long) n_new * kpool * head_dim;
        kpool_stage_kernel<<<(unsigned) ((total + block - 1) / block), block, 0, stream>>>(
            key, gate, pend, pend_rows, stage_k, stage_g, first, pos, n_new, kpool, head_dim);
    }
    if (kpool > 1) {
        const int total = (kpool - 1) * head_dim;
        kpool_pend_kernel<<<(total + block - 1) / block, block, 0, stream>>>(key, gate, pend, pend_rows, pos, T, kpool,
                                                                            head_dim);
    }
}

void kpool_compress(const float* key, const float* gate, const float* ape, float* out, int n_pools, int kpool,
                    int head_dim, cudaStream_t stream) {
    if (n_pools <= 0 || kpool <= 0 || kpool > kPoolMax || head_dim <= 0) return;
    const int total = n_pools * head_dim;
    const int block = 256;
    kpool_compress_kernel<<<(total + block - 1) / block, block, 0, stream>>>(key, gate, ape, out, n_pools, kpool,
                                                                              head_dim);
}

}  // namespace basalt::models::glm5next
