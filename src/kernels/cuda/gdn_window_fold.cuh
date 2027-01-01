// src/kernels/cuda/gdn_window_fold.cuh - the pending rows of the GDN fold replayed on a state slice: fold_rows, which
// dec_gdn_rec_seg_split_fold's prologue and the settle kernel (gdn_window_seg.cu) run.
#pragma once

#include "gdn_window_common.cuh"

#include "basalt/kernels/gdn_window.hpp"

#include <cuda_runtime.h>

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

}  // namespace
}  // namespace basalt::kernels
