// src/models/qwen4exp/kernels/qsa_dec_q8_refine.cuh - Stage 3 (prep uncertain, multi-CTA FP32 rescore, exact top-k
// emit) for exact two-pass INT7-g32 decode QSA block selection. Included by qsa_dec_q8.cu.
#pragma once

#include "basalt/kernels/pdl.hpp"
#include "qsa_dec_q8_common.cuh"

namespace basalt::kernels {
namespace {

// ============================= Stage 3A: Prep Uncertain List (1 CTA/query, L2) =============================

__global__ void __launch_bounds__(kRefThreads, 2) q8_prep_uncertain_kernel(const int32_t* steps, int nq, void* scratch) {
    pdl_wait();
    pdl_launch_dependents();
    const int qi = (int) blockIdx.x;
    if (qi >= nq) return;

    __shared__ int hist[256];
    __shared__ int s_misc[2];
    __shared__ int s_unc_cnt;

    const int t = threadIdx.x;
    QueryMeta* meta = query_meta(scratch, qi);
    if (meta->mode != 1) {
        if (t == 0) { meta->unc_n = 0; meta->need_fallback = 0; }
        return;
    }
    const int32_t* st = steps + (size_t) qi * kStepCount;
    const int n_kv = st[kStepNKv], n_bid = st[kStepNBid], width = st[kStepWidth];
    const int w_tail = n_kv - n_bid * R;
    const int cand_cnt = meta->cand_cnt;
    if (meta->bad || meta->cnt_cells_ge_F < width || cand_cnt <= 0 || cand_cnt > kQsaDecQ8CandCap) {
        if (t == 0) { meta->unc_n = 0; meta->need_fallback = 1; }
        return;
    }

    int32_t* cblk = query_cand_blk(scratch, qi);
    float* cL = query_cand_L(scratch, qi);
    float* cU = query_cand_U(scratch, qi);
    uint16_t* unc = query_unc_idx(scratch, qi);

    const uint32_t lk_key = cta_radix_select(nullptr, cL, cblk, cand_cnt, width, false, n_bid, w_tail, hist, s_misc);
    const uint32_t uk_key = cta_radix_select(nullptr, cU, cblk, cand_cnt, width, false, n_bid, w_tail, hist, s_misc);

    if (t == 0) s_unc_cnt = 0;
    __syncthreads();
    for (int i = t; i < cand_cnt; i += kRefThreads) {
        const uint32_t uk = order_key(cU[i]);
        const uint32_t lk = order_key(cL[i]);
        if (uk < lk_key) {
            cblk[i] = -1;
        } else if (lk <= uk_key) {
            const int pos = atomicAdd(&s_unc_cnt, 1);
            unc[pos] = (uint16_t) i;
        }
    }
    __syncthreads();
    if (t == 0) {
        meta->unc_n = s_unc_cnt;
        meta->need_fallback = 0;
    }
}

// ============================= Stage 3B: Multi-CTA Exact FP32 Rescore (All SMs) =============================

__device__ void rescore_part(int qi, const float* pooled, int64_t ps, const float* dead, const float* q_idx,
                             const int32_t* steps, int64_t max_blocks, float* scores, void* scratch) {
    const QueryMeta* meta = query_meta(scratch, qi);
    if (meta->mode != 1) return;

    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int bx = (int) blockIdx.x, gx = (int) gridDim.x;
    const int wstride = gx * (kRefThreads >> 5);
    const int w0 = bx * (kRefThreads >> 5) + warp;

    const int32_t* st = steps + (size_t) qi * kStepCount;
    const int n_kv = st[kStepNKv], n_bid = st[kStepNBid];
    const int w_tail = n_kv - n_bid * R;

    const float* qb = q_idx + (size_t) qi * IDX_HEADS * IDX_DIM + lane * 4;
    const float4 q0 = *reinterpret_cast<const float4*>(qb);
    const float4 q1 = *reinterpret_cast<const float4*>(qb + IDX_DIM);
    const float4 q2 = *reinterpret_cast<const float4*>(qb + 2 * IDX_DIM);
    const float4 q3 = *reinterpret_cast<const float4*>(qb + 3 * IDX_DIM);

    if (meta->need_fallback) {
        float* sc_row = scores + (size_t) qi * max_blocks;
        const int lim = n_bid < (int) (max_blocks - 1) ? n_bid : (int) (max_blocks - 1);
        for (int b = w0; b <= lim; b += wstride) {
            const float* key = (b == n_bid) ? dead : pooled + (int64_t) b * ps;
            float sc = fp32_block_score_1q(key, q0, q1, q2, q3, lane);
            if (lane == 0) {
                if (b == n_bid && w_tail != 0) sc += 1e9f;
                sc_row[b] = sc;
            }
        }
        return;
    }

    const int unc_n = meta->unc_n;
    const int32_t* cblk = query_cand_blk(scratch, qi);
    const uint16_t* unc = query_unc_idx(scratch, qi);
    float* cL = query_cand_L(scratch, qi);
    for (int u = w0; u < unc_n; u += wstride) {
        const int idx = (int) unc[u];
        const int b = cblk[idx];
        const float* key = (b == n_bid) ? dead : pooled + (int64_t) b * ps;
        float sc = fp32_block_score_1q(key, q0, q1, q2, q3, lane);
        if (lane == 0) {
            if (b == n_bid && w_tail != 0) sc += 1e9f;
            cL[idx] = sc;
        }
    }
}

__global__ void __launch_bounds__(kRefThreads, 2) q8_rescore_solo_kernel(
    const float* pooled, int64_t ps, const float* dead, const float* q_idx, const int32_t* steps,
    int nq, int64_t max_blocks, float* scores, void* scratch) {
    pdl_wait();
    pdl_launch_dependents();
    const int qi = (int) blockIdx.y;
    if (qi < nq) rescore_part(qi, pooled, ps, dead, q_idx, steps, max_blocks, scores, scratch);
}

__global__ void __launch_bounds__(kRefThreads, 2) q8_rescore_seg_kernel(
    QsaSegTable tab, const float* q_idx, const int32_t* steps, int nq, int64_t max_blocks,
    float* scores, void* scratch) {
    pdl_wait();
    pdl_launch_dependents();
    const int qi = (int) blockIdx.y;
    if (qi < nq) {
        const int slot = tab.rows[qi].slot;
        if (slot >= 0) {
            const QsaSegSlot& sl = tab.slots[slot];
            rescore_part(qi, sl.pooled, (int64_t) sl.pooled_stride, sl.dead, q_idx, steps, max_blocks, scores, scratch);
        }
    }
}

// ============================= Stage 3C: Final Exact Top-K Emit (1 CTA/query, L2) =============================

__device__ void emit_topk_query_cta(int qi, const float* pooled, int64_t ps, const float* dead, const float* q_idx,
                                    const int32_t* steps, int64_t max_blocks, int64_t cap, float* scores,
                                    void* scratch, int32_t* ids) {
    __shared__ uint32_t s_chosen[kSortCap];
    __shared__ uint32_t s_eq[kSortCap];
    __shared__ int hist[256];
    __shared__ int s_a[kRefThreads];
    __shared__ int s_b[kRefThreads];
    __shared__ int s_wt[8];
    __shared__ int s_misc[2];
    __shared__ int s_gt_cnt, s_gt_cells, s_eq_cnt, s_fallback;

    const int t = threadIdx.x, warp = t >> 5, lane = t & 31;
    const int32_t* st = steps + (size_t) qi * kStepCount;
    const int n_kv = st[kStepNKv], n_bid = st[kStepNBid], width = st[kStepWidth];
    int32_t* out = ids + (size_t) qi * cap;

    if (n_kv <= width) {
        for (int j = t; j < n_kv; j += kRefThreads) out[j] = j;
        return;
    }

    const QueryMeta* meta = query_meta(scratch, qi);
    const int mode = meta->mode;
    const int w_tail = n_kv - n_bid * R;

    if (mode == 1 && !meta->need_fallback) {
        const int cand_cnt = meta->cand_cnt;
        const int32_t* cblk = query_cand_blk(scratch, qi);
        const float* cL = query_cand_L(scratch, qi);

        const uint32_t thr = cta_radix_select(nullptr, cL, cblk, cand_cnt, width, false, n_bid, w_tail, hist, s_misc);

        if (t == 0) { s_gt_cnt = 0; s_gt_cells = 0; s_eq_cnt = 0; s_fallback = 0; }
        for (int j = t; j < kSortCap; j += kRefThreads) { s_chosen[j] = 0xffffffffu; s_eq[j] = 0xffffffffu; }
        __syncthreads();

        for (int i = t; i < cand_cnt; i += kRefThreads) {
            const int b = cblk[i];
            if (b < 0) continue;
            const int w = b < n_bid ? R : w_tail;
            if (w == 0) continue;
            const uint32_t k = order_key(cL[i]);
            if (k > thr) {
                const int p = atomicAdd(&s_gt_cnt, 1);
                atomicAdd(&s_gt_cells, w);
                if (p < kSortCap) s_chosen[p] = ((uint32_t) b << 3) | (uint32_t) w;
                else atomicExch(&s_fallback, 1);
            } else if (k == thr) {
                const int p = atomicAdd(&s_eq_cnt, 1);
                if (p < kSortCap) s_eq[p] = (uint32_t) b;
                else atomicExch(&s_fallback, 1);
            }
        }
        __syncthreads();

        if (!s_fallback) {
            const int eq_n = s_eq_cnt;
            const int eq_budget = width - s_gt_cells;
            if (eq_budget > 0 && eq_n > 0) {
                if (eq_n > 1) cta_bitonic_sort(s_eq, next_pow2_cap(eq_n));
                if (t == 0) {
                    int rem = eq_budget;
                    int pos = s_gt_cnt;
                    for (int j = 0; j < eq_n && rem > 0; ++j) {
                        const uint32_t b = s_eq[j];
                        const int w = ((int) b < n_bid) ? R : w_tail;
                        const int take = w < rem ? w : rem;
                        if (pos < kSortCap) s_chosen[pos++] = (b << 3) | (uint32_t) take;
                        else s_fallback = 1;
                        rem -= take;
                    }
                    s_gt_cnt = pos;
                }
                __syncthreads();
            }
        }

        if (!s_fallback) {
            const int chosen_n = s_gt_cnt;
            cta_bitonic_sort(s_chosen, next_pow2_cap(chosen_n));
            const int per = (chosen_n + kRefThreads - 1) / kRefThreads;
            const int j0 = t * per;
            const int j1 = (j0 + per < chosen_n) ? (j0 + per) : chosen_n;
            int my_cells = 0;
            for (int j = j0; j < j1; ++j) my_cells += (int) (s_chosen[j] & 7u);
            s_a[t] = my_cells;
            __syncthreads();
            cta_excl_scan256(s_a, s_wt);
            int wpos = s_a[t];
            for (int j = j0; j < j1; ++j) {
                const uint32_t entry = s_chosen[j];
                const int b = (int) (entry >> 3);
                const int take = (int) (entry & 7u);
                for (int c = 0; c < take; ++c) out[wpos++] = b * R + c;
            }
            return;
        }

        // Rare > 1024 exact-tie overflow: populate full FP32 scores here before cta_block_topk_from_scores.
        float* sc_row = scores + (size_t) qi * max_blocks;
        const float* qb = q_idx + (size_t) qi * IDX_HEADS * IDX_DIM + lane * 4;
        const float4 q0 = *reinterpret_cast<const float4*>(qb);
        const float4 q1 = *reinterpret_cast<const float4*>(qb + IDX_DIM);
        const float4 q2 = *reinterpret_cast<const float4*>(qb + 2 * IDX_DIM);
        const float4 q3 = *reinterpret_cast<const float4*>(qb + 3 * IDX_DIM);
        const int lim = n_bid < (int) (max_blocks - 1) ? n_bid : (int) (max_blocks - 1);
        for (int b = warp; b <= lim; b += (kRefThreads >> 5)) {
            const float* key = (b == n_bid) ? dead : pooled + (int64_t) b * ps;
            float sc = fp32_block_score_1q(key, q0, q1, q2, q3, lane);
            if (lane == 0) {
                if (b == n_bid && w_tail != 0) sc += 1e9f;
                sc_row[b] = sc;
            }
        }
        __syncthreads();
    }

    // Both mode == 0 (populated by q8_scan) and need_fallback == 1 (populated in parallel by q8_rescore) land here.
    cta_block_topk_from_scores(scores + (size_t) qi * max_blocks, n_kv, n_bid, (int) max_blocks, width, out,
                               hist, s_a, s_b, s_misc, s_wt);
}

__global__ void __launch_bounds__(kRefThreads, 2) q8_emit_topk_solo_kernel(
    const float* pooled, int64_t ps, const float* dead, const float* q_idx, const int32_t* steps,
    int nq, int64_t max_blocks, int64_t cap, float* scores, void* scratch, int32_t* ids) {
    pdl_wait();
    pdl_launch_dependents();
    const int qi = (int) blockIdx.x;
    if (qi < nq) emit_topk_query_cta(qi, pooled, ps, dead, q_idx, steps, max_blocks, cap, scores, scratch, ids);
}

__global__ void __launch_bounds__(kRefThreads, 2) q8_emit_topk_seg_kernel(
    QsaSegTable tab, const float* q_idx, const int32_t* steps, int nq, int64_t max_blocks, int64_t cap,
    float* scores, void* scratch, int32_t* ids) {
    pdl_wait();
    pdl_launch_dependents();
    const int qi = (int) blockIdx.x;
    if (qi < nq) {
        const int slot = tab.rows[qi].slot;
        if (slot >= 0) {
            const QsaSegSlot& sl = tab.slots[slot];
            emit_topk_query_cta(qi, sl.pooled, (int64_t) sl.pooled_stride, sl.dead, q_idx, steps, max_blocks, cap,
                                scores, scratch, ids);
        }
    }
}

}  // namespace
}  // namespace basalt::kernels
