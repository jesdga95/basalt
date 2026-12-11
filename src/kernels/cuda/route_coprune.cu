// src/kernels/cuda/route_coprune.cu - see basalt/kernels/route_lossy.hpp.
// Core-anchored window-coherent MoE pruning (LuckySpec CoPrune, https://doi.org/10.5281/zenodo.25074813).
#include "basalt/kernels/route_lossy.hpp"

#include "basalt/log.hpp"

#include <cuda_runtime.h>

#include <cstdlib>

namespace basalt::kernels {
namespace {

// One block, one thread per window entry (up to kRouteCoPruneMax entries).
__global__ void __launch_bounds__(kRouteCoPruneMax) route_coprune_kernel(int32_t* __restrict__ ids,
                                                                         float* __restrict__ w, int n, int k,
                                                                         int k_min, float w_min,
                                                                         unsigned long long* counts) {
    __shared__ int32_t s_ids[kRouteCoPruneMax];
    __shared__ float s_w[kRouteCoPruneMax];
    __shared__ float s_wn[kRouteCoPruneMax];
    __shared__ uint8_t s_core[kRouteCoPruneMax];
    __shared__ uint8_t s_keep[kRouteCoPruneMax];

    const int tid = threadIdx.x;
    int32_t eid = -1;
    float wt = 0.0f;
    if (tid < n) {
        eid = ids[tid];
        wt = eid >= 0 ? w[tid] : 0.0f;
    }
    s_ids[tid] = eid;
    s_w[tid] = wt;
    s_core[tid] = 0;
    s_keep[tid] = 0;
    s_wn[tid] = 0.0f;
    __syncthreads();

    const int base = (tid / k) * k;
    float tok_sum = 0.0f;
    if (tid < n && eid >= 0) {
        int rank = 0;
        for (int j = 0; j < k; ++j) {
            const int q = base + j;
            if (s_ids[q] < 0) continue;
            const float wq = s_w[q];
            tok_sum += wq;
            if (wq > wt || (wq == wt && q < tid)) ++rank;
        }
        s_core[tid] = rank < k_min ? 1 : 0;
        s_wn[tid] = tok_sum > 0.0f ? (wt / tok_sum) : 0.0f;
    }
    __syncthreads();

    bool kept = false;
    bool dropped = false;
    bool first_raw = false;
    if (tid < n && eid >= 0) {
        if (s_core[tid] != 0) {
            kept = true;
        } else {
            int core_freq = 0;
            float util = 0.0f;
            for (int j = 0; j < n; ++j) {
                if (s_ids[j] == eid) {
                    core_freq += (int) s_core[j];
                    util += s_wn[j];
                }
            }
            kept = core_freq >= 1 || util >= w_min;
        }
        s_keep[tid] = kept ? 1 : 0;
        dropped = !kept;
        if (counts != nullptr) {
            first_raw = true;
            for (int j = 0; j < tid; ++j) {
                if (s_ids[j] == eid) { first_raw = false; break; }
            }
        }
    }
    __syncthreads();

    if (tid < n && eid >= 0) {
        if (!kept) {
            ids[tid] = -1;
            w[tid] = 0.0f;
        } else {
            bool dropped_any = false;
            float kept_sum = 0.0f;
            for (int j = 0; j < k; ++j) {
                const int q = base + j;
                if (s_ids[q] < 0) continue;
                if (s_keep[q]) kept_sum += s_w[q];
                else dropped_any = true;
            }
            if (dropped_any) w[tid] = kept_sum > 0.0f ? (wt * (tok_sum / kept_sum)) : 0.0f;
        }
    }

    if (counts != nullptr) {
        const int n_drop = __syncthreads_count(dropped);
        const int raw_distinct = __syncthreads_count(first_raw);
        const int kept_distinct = __syncthreads_count(first_raw && kept);
        if (tid == 0) {
            atomicAdd(&counts[0], (unsigned long long) n);
            atomicAdd(&counts[1], (unsigned long long) n_drop);
            atomicAdd(&counts[2], (unsigned long long) raw_distinct);
            atomicAdd(&counts[3], (unsigned long long) kept_distinct);
        }
    }
}

}  // namespace

void route_coprune(int32_t* ids, float* weights, int n_entries, int k, int k_min, float w_min,
                   unsigned long long* counts, void* stream) {
    if (k < 2 || k_min < 1 || k_min >= k || !(w_min > 0.0f && w_min <= 1.0f) || n_entries < 1 ||
        n_entries > kRouteCoPruneMax || (n_entries % k) != 0)
        return;
    route_coprune_kernel<<<1, kRouteCoPruneMax, 0, (cudaStream_t) stream>>>(ids, weights, n_entries, k, k_min, w_min,
                                                                            counts);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "route_coprune: %s", cudaGetErrorString(e));
        std::exit(1);
    }
}

}  // namespace basalt::kernels
