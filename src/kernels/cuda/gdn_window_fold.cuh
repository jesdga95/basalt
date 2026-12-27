// src/kernels/cuda/gdn_window_fold.cuh - the GDN fold's part of gdn_window.cu: the pending rows replayed on a state
// slice (fold_rows, which dec_gdn_rec_seg_split_fold's prologue runs too), and the settle, stash and check kernels with
// their entry points.
#pragma once

#include "gdn_window_common.cuh"

#include "basalt/kernels/gdn_window.hpp"
#include "basalt/log.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdlib>

namespace basalt::kernels {
namespace {

// A block's slice of one value head's state (s, rows rg * RPG.. of column col) after K pending rows of one layer (p:
// GdnFoldSeg's layout), replayed as the commit replays them (gdn_commit.cuh's commit_pre_run: the same tile, order and
// sums), lane and row group explicit.  fk and fred are the caller's shared buffers.
struct FoldSmem {
    float fk[kFoldMaxK][S];
    float fred[2][RG][32];
};
__device__ __forceinline__ void fold_rows(float (&s)[RPG], const float* p, int K, int h_k, int h_v, int qh, int gh, int col,
                                          int tid, int rg, int lane, FoldSmem& f) {
    const float* pk = p;
    const float* pv = pk + (size_t) kFoldMaxK * h_k * S;
    const float* pg = pv + (size_t) kFoldMaxK * h_v * S;
    const float* pb = pg + (size_t) kFoldMaxK * h_v;
    for (int t = 0; t < K; ++t) f.fk[t][tid] = pk[(size_t) t * h_k * S + qh * S + tid];
    __syncthreads();
    for (int t = 0; t < K; ++t) {
        const float gt = __expf(pg[(size_t) t * h_v + gh]);
        float kv = 0.0f;
#pragma unroll
        for (int i = 0; i < RPG; ++i) kv = fmaf(s[i], f.fk[t][rg * RPG + i], kv);
        f.fred[t & 1][rg][lane] = kv;
        __syncthreads();
        const float kv_col = f.fred[t & 1][0][lane] + f.fred[t & 1][1][lane] + f.fred[t & 1][2][lane] + f.fred[t & 1][3][lane];
        const float delta = (pv[(size_t) t * h_v * S + gh * S + col] - gt * kv_col) * pb[(size_t) t * h_v + gh];
#pragma unroll
        for (int i = 0; i < RPG; ++i) s[i] = fmaf(gt, s[i], f.fk[t][rg * RPG + i] * delta);
    }
}

// gdn_fold_settle: block (value head x / 4, column group x % 4) of item y's layer z.
__global__ void __launch_bounds__(S) fold_settle_kernel(const GdnFoldSettle* items, size_t state_stride, size_t p_stride,
                                                        int h_k, int h_v) {
    const GdnFoldSettle it = items[blockIdx.y];
    const int K = min(it.k, kFoldMaxK);
    if (K <= 0) return;
    __shared__ FoldSmem fs;
    const int head = blockIdx.x / 4, rank = blockIdx.x % 4, tid = threadIdx.x, rg = tid / 32, lane = tid % 32;
    const int col = rank * 32 + lane;
    float* base = it.gdn + (size_t) blockIdx.z * state_stride + ((size_t) (rg * RPG) * h_v + head) * S + col;
    const size_t row_stride = (size_t) h_v * S;
    float s[RPG];
#pragma unroll
    for (int i = 0; i < RPG; ++i) s[i] = base[i * row_stride];
    fold_rows(s, it.p + (size_t) blockIdx.z * p_stride, K, h_k, h_v, head % h_k, head, col, tid, rg, lane, fs);
#pragma unroll
    for (int i = 0; i < RPG; ++i) base[i * row_stride] = s[i];
}

// gdn_fold_stash: layer x, segment table entry y.
__global__ void __launch_bounds__(256) fold_stash_kernel(const GdnFoldStash a) {
    const SegRow r = a.rows[blockIdx.y];
    if (r.j != 0 || r.n < 2 || r.n_keep < 1) return;
    const int K = min(r.n_keep, kFoldMaxK), qk = S * a.h_k, vd = S * a.h_v, l = blockIdx.x;
    float* pk = a.p + (size_t) r.slot * a.p_slot + (size_t) l * a.p_layer;
    float* pv = pk + (size_t) kFoldMaxK * qk;
    float* pg = pv + (size_t) kFoldMaxK * vd;
    float* pb = pg + (size_t) kFoldMaxK * a.h_v;
    for (int t = 0; t < K; ++t) {
        const size_t row = (size_t) r.row0 + t;
        const float* h = a.h + (size_t) l * a.h_stride + row * a.C;
        for (int i = threadIdx.x; i < qk; i += blockDim.x) pk[(size_t) t * qk + i] = h[qk + i];
        for (int i = threadIdx.x; i < vd; i += blockDim.x) pv[(size_t) t * vd + i] = h[2 * qk + i];
        for (int i = threadIdx.x; i < a.h_v; i += blockDim.x) {
            pg[(size_t) t * a.h_v + i] = a.gate[(size_t) l * a.gb_stride + row * a.h_v + i];
            pb[(size_t) t * a.h_v + i] = a.beta[(size_t) l * a.gb_stride + row * a.h_v + i];
        }
    }
}

// gdn_fold_check: grid-stride over the two states' words, then the segment's rows of o and yq; one count a block.
__global__ void __launch_bounds__(256) fold_check_kernel(const GdnFoldCheck c) {
    const SegRow ra = c.a[c.idx], rb = c.b[c.idx];
    if (ra.j != 0 || rb.j != 0) return;
    unsigned int d = 0;
    const size_t stride = (size_t) gridDim.x * blockDim.x, i0 = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t *as = reinterpret_cast<const uint32_t*>(ra.gdn + c.state_off),
                   *bs = reinterpret_cast<const uint32_t*>(rb.gdn + c.state_off);
    for (size_t i = i0; i < c.state_words; i += stride) d += as[i] != bs[i];
    const size_t r0 = (size_t) ra.row0, n = (size_t) ra.n;
    if (c.a_o != nullptr) {
        const uint32_t *ao = reinterpret_cast<const uint32_t*>(c.a_o) + r0 * c.o_words,
                       *bo = reinterpret_cast<const uint32_t*>(c.b_o) + r0 * c.o_words;
        for (size_t i = i0; i < n * c.o_words; i += stride) d += ao[i] != bo[i];
    }
    if (c.a_yq != nullptr) {
        const uint8_t *aq = c.a_yq + r0 * c.yq_bytes, *bq = c.b_yq + r0 * c.yq_bytes;
        for (size_t i = i0; i < n * c.yq_bytes; i += stride) d += aq[i] != bq[i];
    }
    __shared__ unsigned int sum;
    if (threadIdx.x == 0) sum = 0;
    __syncthreads();
    if (d != 0) atomicAdd(&sum, d);
    __syncthreads();
    if (threadIdx.x == 0) {
        if (sum != 0) atomicAdd(&c.counters[1], sum);
        if (blockIdx.x == 0) atomicAdd(&c.counters[0], 1u);
    }
}

}  // namespace

#ifndef FZ_DEV_ONLY   // host side: another translation unit (the mid chain) takes only the device code
void gdn_fold_settle(const GdnFoldSettle* items, int n_items, int n_layers, size_t state_stride, size_t p_stride, int h_k,
                     int h_v, void* stream) {
    if (n_items < 1 || n_layers < 1 || !items || h_k <= 0 || h_v % h_k != 0) {
        basalt::log::error("basalt", "gdn_fold_settle: invalid arguments");
        std::exit(1);
    }
    fold_settle_kernel<<<dim3((unsigned) (h_v * 4), (unsigned) n_items, (unsigned) n_layers), S, 0, (cudaStream_t) stream>>>(
        items, state_stride, p_stride, h_k, h_v);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { basalt::log::error("basalt", "gdn_fold_settle: %s", cudaGetErrorString(e)); std::exit(1); }
}

void gdn_fold_stash(const GdnFoldStash& a, void* stream) {
    if (a.n_rows < 1 || a.n_layers < 1 || !a.rows || !a.p || a.h_k <= 0) {
        basalt::log::error("basalt", "gdn_fold_stash: invalid arguments");
        std::exit(1);
    }
    fold_stash_kernel<<<dim3((unsigned) a.n_layers, (unsigned) a.n_rows), 256, 0, (cudaStream_t) stream>>>(a);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { basalt::log::error("basalt", "gdn_fold_stash: %s", cudaGetErrorString(e)); std::exit(1); }
}

void gdn_fold_check(const GdnFoldCheck& c, void* stream) {
    if (!c.a || !c.b || !c.counters || (c.a_o && !c.b_o) || (c.a_yq && !c.b_yq)) {
        basalt::log::error("basalt", "gdn_fold_check: invalid arguments");
        std::exit(1);
    }
    fold_check_kernel<<<128, 256, 0, (cudaStream_t) stream>>>(c);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { basalt::log::error("basalt", "gdn_fold_check: %s", cudaGetErrorString(e)); std::exit(1); }
}
#endif
}  // namespace basalt::kernels
