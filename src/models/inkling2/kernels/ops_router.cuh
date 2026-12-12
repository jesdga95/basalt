// src/models/inkling2/kernels/ops_router.cuh - the fused sigmoid router selection and expert plan of ops.cu: the
// single-row and the multi-row decode-window kernels.
#pragma once

#include "ops_common.cuh"

#include "basalt/kernels/doorbell.cuh"
#include "basalt/kernels/expert_plan.cuh"
#include "basalt/kernels/pdl.hpp"
#include "basalt/models/inkling2/kernels.hpp"

#include <cuda_runtime.h>

#include <cstdint>

namespace basalt::models::inkling2 {

// Fused sigmoid router_select + moe_plan for single-token decode (rows == 1, n_expert == 128) in one 128-thread block.
// Eliminates router_select launch, 128-way shared atomicAdd, count atomicAdd, and ids HBM round-trip (bitwise match).
__global__ void __launch_bounds__(128)
router_select_plan_kernel(const float* __restrict__ logits, const float* __restrict__ bias, int k,
                          float weight_scale, int32_t* __restrict__ ids, float* __restrict__ weights,
                          const unsigned long long* __restrict__ blobs, unsigned long long* __restrict__ ptr,
                          int32_t* __restrict__ start, int32_t* __restrict__ n_groups, int32_t* __restrict__ dst,
                          int32_t* __restrict__ tok, uint32_t* __restrict__ tally,
                          unsigned long long* __restrict__ rec_blobs, int32_t* __restrict__ rec_n) {
    constexpr int NE = 128;
    __shared__ unsigned long long blob[NE];
    __shared__ unsigned long long gblob[NE];
    __shared__ float sb[NE];
    __shared__ float sel[16];
    __shared__ int32_t first[NE];
    __shared__ int32_t sid[16];
    __shared__ int wsum[4][2];
    __shared__ int groups;
    const int e = threadIdx.x, w = e >> 5, lane = e & 31;
    const unsigned long long my_blob = blobs[e];
    blob[e] = my_blob;
    const float my_bias = bias[e];
    bk::pdl_wait();
    bk::pdl_launch_dependents();

    const float sc_raw = 1.f / (1.f + expf(-logits[e]));
    const float sc = isnan(sc_raw) ? 0.f : sc_raw;
    const float b_raw = sc_raw + my_bias;
    const float b = isnan(b_raw) ? -INFINITY : b_raw;
    sb[e] = b;
    __syncthreads();

    int rank = 0;
#pragma unroll 8
    for (int j = 0; j < NE; ++j) {
        const float bj = sb[j];
        rank += (bj > b) | ((bj == b) & (j < e));
    }
    int c = 0;
    if (rank < k) {
        sel[rank] = sc;
        ids[rank] = e;
        sid[rank] = e;
        if (my_blob) c = 1;
    }
    __syncthreads();

    if (e == 0) {
        float sum = 0.f;
        for (int r = 0; r < k; ++r) sum += sel[r];
        const float denom = sum + 1e-20f;
        for (int r = 0; r < k; ++r) weights[r] = sel[r] / denom * weight_scale;
    }

    int sv = c;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int tv = __shfl_up_sync(0xffffffffu, sv, o);
        if (lane >= o) sv += tv;
    }
    if (lane == 31) wsum[w][0] = sv;
    __syncthreads();

    int at = 0;
    for (int j = 0; j < w; ++j) at += wsum[j][0];
    first[e] = at + sv - c;
    if (c > 0) {
        gblob[at + sv - 1] = my_blob;
        ptr[at + sv - 1] = my_blob;
        start[at + sv - 1] = at + sv - 1;
    }
    if (e == NE - 1) {
        start[at + sv] = at + sv;
        start[at + sv + 1] = at + sv;
        *n_groups = at + sv;
        groups = at + sv;
    }
    __syncthreads();

    if (rec_blobs && e < kAheadExperts) {
        const int ng = groups;
        rec_blobs[e] = e < ng ? gblob[e] : 0ull;
        if (e == 0) *rec_n = ng < kAheadExperts ? ng : kAheadExperts;
    }
    if (tally && c) atomicAdd(&tally[e], 1u);
    if (e < k) {
        const int x = sid[e];
        if (blob[x]) {
            const int pos = first[x];
            dst[pos] = e;
            tok[pos] = 0;
        }
    }
}

// Fused sigmoid router_select + moe_plan for multi-row windows (rows = 2..kBatchRows, n_expert == 128, k <= 16).
// Eight warps select Top-k per row in registers (zero per-row barriers), then build the exact moe_plan group tables.
__global__ void __launch_bounds__(256)
router_select_plan_multi_kernel(const float* __restrict__ logits, const float* __restrict__ bias, int rows, int k,
                                float weight_scale, int32_t* __restrict__ ids, float* __restrict__ weights,
                                const unsigned long long* __restrict__ blobs, unsigned long long* __restrict__ ptr,
                                int32_t* __restrict__ start, int32_t* __restrict__ n_groups, int32_t* __restrict__ dst,
                                int32_t* __restrict__ tok, uint32_t* __restrict__ tally,
                                unsigned long long* __restrict__ rec_blobs, int32_t* __restrict__ rec_n) {
    constexpr int NE = 128;
    __shared__ unsigned long long blob[NE];
    __shared__ unsigned long long gblob[NE];
    __shared__ float sbias[NE];
    __shared__ int32_t count[NE];
    __shared__ int32_t first[NE];
    __shared__ int32_t sid[kMaxPairs];
    __shared__ int32_t wcnt[8 * NE];
    __shared__ int wsum[4][2];
    __shared__ int groups;

    const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31;
    if (tid < NE) {
        blob[tid] = blobs[tid];
        sbias[tid] = bias[tid];
        count[tid] = 0;
    }
    for (int j = tid; j < 8 * NE; j += 256) wcnt[j] = 0;
    bk::pdl_wait();
    bk::pdl_launch_dependents();
    __syncthreads();

    float bias_reg[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) bias_reg[j] = sbias[lane + 32 * j];

    for (int r = w; r < rows; r += 8) {
        const float* rl = logits + (size_t) r * NE;
        float sc[4], b[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float lg = rl[lane + 32 * j];
            const float sc_raw = 1.f / (1.f + expf(-lg));
            sc[j] = isnan(sc_raw) ? 0.f : sc_raw;
            const float bj = sc_raw + bias_reg[j];
            b[j] = isnan(bj) ? -INFINITY : bj;
        }
        int sel_id = 0;
        float sel_s = 0.f;
        unsigned taken = 0;
        for (int rank = 0; rank < k; ++rank) {
            float bv = -INFINITY, bs = 0.f;
            int bi = NE;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                if ((taken >> j) & 1u) continue;
                const int idx = lane + 32 * j;
                if (b[j] > bv || (b[j] == bv && idx < bi)) {
                    bv = b[j];
                    bi = idx;
                    bs = sc[j];
                }
            }
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
                const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
                const float os = __shfl_xor_sync(0xffffffffu, bs, o);
                if (ov > bv || (ov == bv && oi < bi)) {
                    bv = ov;
                    bi = oi;
                    bs = os;
                }
            }
            if (lane == rank) {
                sel_id = bi;
                sel_s = bs;
            }
#pragma unroll
            for (int j = 0; j < 4; ++j)
                if (bi == lane + 32 * j) taken |= 1u << j;
        }
        float sum = 0.f;
        for (int rank = 0; rank < k; ++rank) sum += __shfl_sync(0xffffffffu, sel_s, rank);
        if (lane < k) {
            const int i = r * k + lane;
            ids[i] = sel_id;
            sid[i] = sel_id;
            weights[i] = sel_s / (sum + 1e-20f) * weight_scale;
            if (blob[sel_id]) atomicAdd(&count[sel_id], 1);
        }
    }
    __syncthreads();

    if (tid < NE) {
        const int c = count[tid];
        int s = c, used = c > 0;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int t = __shfl_up_sync(0xffffffffu, s, o), u = __shfl_up_sync(0xffffffffu, used, o);
            if (lane >= o) {
                s += t;
                used += u;
            }
        }
        if (lane == 31) {
            wsum[w][0] = s;
            wsum[w][1] = used;
        }
    }
    __syncthreads();

    if (tid < NE) {
        const int c = count[tid];
        int s = c, used = c > 0;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int t = __shfl_up_sync(0xffffffffu, s, o), u = __shfl_up_sync(0xffffffffu, used, o);
            if (lane >= o) {
                s += t;
                used += u;
            }
        }
        int at = 0, g = 0;
        for (int j = 0; j < w; ++j) {
            at += wsum[j][0];
            g += wsum[j][1];
        }
        first[tid] = at + s - c;
        if (c > 0) {
            gblob[g + used - 1] = blob[tid];
            ptr[g + used - 1] = blob[tid];
            start[g + used - 1] = at + s - c;
        }
        if (tid == NE - 1) {
            start[g + used] = at + s;
            start[g + used + 1] = at + s;
            *n_groups = g + used;
            groups = g + used;
        }
        if (tally && c) atomicAdd(&tally[tid], (uint32_t) c);
    }
    __syncthreads();

    if (rec_blobs && tid < kAheadExperts) {
        const int ng = groups;
        rec_blobs[tid] = tid < ng ? gblob[tid] : 0ull;
        if (tid == 0) *rec_n = ng < kAheadExperts ? ng : kAheadExperts;
    }
    bk::plan_entries<256>(sid, rows * k, k, NE, blob, first, wcnt, dst, tok);
}

}  // namespace basalt::models::inkling2
