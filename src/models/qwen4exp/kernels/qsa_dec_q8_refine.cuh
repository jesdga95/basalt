// src/models/qwen4exp/kernels/qsa_dec_q8_refine.cuh - Stage 3 (1024-thread register-cached prep uncertain, multi-CTA
// FP32 rescore, 1024-thread register-cached top-k emit with warp-bitonic sort) for exact two-pass INT8-g16 decode QSA
// block selection. Included by qsa_dec_q8.cu.
#pragma once

#include "basalt/kernels/pdl.hpp"
#include "qsa_dec_q8_common.cuh"

namespace basalt::kernels {
namespace {

// ============================= Stage 3A: Prep Uncertain List (1 CTA/query, 1024 threads) =============================

__global__ void __launch_bounds__(kRefThreads, 1) q8_prep_uncertain_kernel(const int32_t* steps, int nq, void* scratch) {
    pdl_wait();
    pdl_launch_dependents();
    const int qi = (int) blockIdx.x;
    if (qi >= nq) return;

    __shared__ int hist[kRefWarps][256];
    __shared__ int s_digit, s_above;
    __shared__ int s_unc_cnt;

    const int t = threadIdx.x, lane = t & 31;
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
    const float* cL = query_cand_L(scratch, qi);
    const float* cU = query_cand_U(scratch, qi);
    uint16_t* unc = query_unc_idx(scratch, qi);

    const int active_iters = (cand_cnt + kRefThreads - 1) / kRefThreads;
    uint32_t keys[kCandPerThread];
    uint32_t vmask = 0u;
    int tail_j = -1;

    // Pass A: load cblk + cL once coalesced into registers; zero global re-reads across all 4 lk_key passes.
#pragma unroll
    for (int j = 0; j < kCandPerThread; ++j) {
        if (j >= active_iters) break;
        const int i = j * kRefThreads + t;
        if (i < cand_cnt) {
            const int b = cblk[i];
            const int w = (b < 0) ? 0 : (b < n_bid ? R : w_tail);
            if (w > 0) {
                keys[j] = order_key(cL[i]);
                vmask |= (1u << j);
                if (b == n_bid) tail_j = j;
            } else {
                keys[j] = 0u;
            }
        } else {
            keys[j] = 0u;
        }
    }

    const uint32_t lk_key = cta_radix_select_reg<kCandPerThread, false>(keys, vmask, active_iters, tail_j, w_tail, width,
                                                                        hist, s_digit, s_above);

    // Pass B: reuse the same 16 register slots for cU (1 coalesced L2 read; keeps <= 64 regs/thread, STACK:0).
#pragma unroll
    for (int j = 0; j < kCandPerThread; ++j) {
        if (j >= active_iters) break;
        const int i = j * kRefThreads + t;
        keys[j] = (((vmask >> j) & 1u) != 0u) ? order_key(cU[i]) : 0u;
    }

    const uint32_t uk_key = cta_radix_select_reg<kCandPerThread, false>(keys, vmask, active_iters, tail_j, w_tail, width,
                                                                        hist, s_digit, s_above);

    if (t == 0) s_unc_cnt = 0;
    __syncthreads();
#pragma unroll
    for (int j = 0; j < kCandPerThread; ++j) {
        if (j >= active_iters) break;
        const int i = j * kRefThreads + t;
        const bool valid = ((vmask >> j) & 1u) != 0u;
        const bool elim = valid && (keys[j] < lk_key);
        const bool is_unc = valid && !elim && (order_key(cL[i]) <= uk_key);
        if (elim) cblk[i] = -1;
        const unsigned umask = __ballot_sync(0xffffffffu, is_unc);
        if (umask != 0u) {
            int base = 0;
            if (lane == 0) base = atomicAdd(&s_unc_cnt, __popc(umask));
            base = __shfl_sync(0xffffffffu, base, 0);
            if (is_unc) {
                const int off = __popc(umask & ((1u << lane) - 1u));
                unc[base + off] = (uint16_t) i;
            }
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
    const int wstride = gx * (kRescoreThreads >> 5);
    const int w0 = bx * (kRescoreThreads >> 5) + warp;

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

__global__ void __launch_bounds__(kRescoreThreads, 2) q8_rescore_solo_kernel(
    const float* pooled, int64_t ps, const float* dead, const float* q_idx, const int32_t* steps,
    int nq, int64_t max_blocks, float* scores, void* scratch) {
    pdl_wait();
    pdl_launch_dependents();
    const int qi = (int) blockIdx.y;
    if (qi < nq) rescore_part(qi, pooled, ps, dead, q_idx, steps, max_blocks, scores, scratch);
}

__global__ void __launch_bounds__(kRescoreThreads, 2) q8_rescore_seg_kernel(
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

// ============================= Stage 3C: Final Exact Top-K Emit (1 CTA/query, 1024 threads) =============================

__device__ void emit_topk_query_cta(int qi, const float* pooled, int64_t ps, const float* dead, const float* q_idx,
                                    const int32_t* steps, int64_t max_blocks, int64_t cap, float* scores,
                                    void* scratch, int32_t* ids) {
    union EmitSmem {
        int hist[kRefWarps][256];
        struct {
            uint32_t chosen[kSortCap];
            uint32_t eq[kSortCap];
            uint32_t tmp[kSortCap];
        } s;
    };
    __shared__ EmitSmem sm;
    __shared__ int s_warp[kRefWarps + 1];
    __shared__ int s_digit, s_above;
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
    uint32_t kL[kCandPerThread];

    if (mode == 1 && !meta->need_fallback) {
        const int cand_cnt = meta->cand_cnt;
        const int32_t* cblk = query_cand_blk(scratch, qi);
        const float* cL = query_cand_L(scratch, qi);

        const int active_iters = (cand_cnt + kRefThreads - 1) / kRefThreads;
        uint32_t vmask = 0u;
        int tail_j = -1;
#pragma unroll
        for (int j = 0; j < kCandPerThread; ++j) {
            if (j >= active_iters) break;
            const int i = j * kRefThreads + t;
            if (i < cand_cnt) {
                const int b = cblk[i];
                const int w = (b < 0) ? 0 : (b < n_bid ? R : w_tail);
                if (w > 0) {
                    kL[j] = order_key(cL[i]);
                    vmask |= (1u << j);
                    if (b == n_bid) tail_j = j;
                } else {
                    kL[j] = 0u;
                }
            } else {
                kL[j] = 0u;
            }
        }

        const uint32_t thr = cta_radix_select_reg<kCandPerThread, false>(kL, vmask, active_iters, tail_j, w_tail, width,
                                                                         sm.hist, s_digit, s_above);
        // hist is finished after the final __syncthreads() inside cta_radix_select_reg; safe to alias sm.s.
        if (t == 0) { s_gt_cnt = 0; s_gt_cells = 0; s_eq_cnt = 0; s_fallback = 0; }
        sm.s.chosen[t] = 0xffffffffu;
        sm.s.eq[t] = 0xffffffffu;
        __syncthreads();

#pragma unroll
        for (int j = 0; j < kCandPerThread; ++j) {
            if (j >= active_iters) break;
            const bool valid = ((vmask >> j) & 1u) != 0u;
            const bool is_gt = valid && (kL[j] > thr);
            const bool is_eq = valid && (kL[j] == thr);
            const unsigned gmask = __ballot_sync(0xffffffffu, is_gt);
            if (gmask != 0u) {
                const int w = is_gt ? ((j == tail_j) ? w_tail : R) : 0;
                int wsum = w;
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) wsum += __shfl_xor_sync(0xffffffffu, wsum, o);
                int base = 0;
                if (lane == 0) {
                    base = atomicAdd(&s_gt_cnt, __popc(gmask));
                    atomicAdd(&s_gt_cells, wsum);
                }
                base = __shfl_sync(0xffffffffu, base, 0);
                if (is_gt) {
                    const int p = base + __popc(gmask & ((1u << lane) - 1u));
                    const int b = cblk[j * kRefThreads + t];
                    if (p < kSortCap) sm.s.chosen[p] = ((uint32_t) b << 3) | (uint32_t) w;
                    else atomicExch(&s_fallback, 1);
                }
            }
            const unsigned emask = __ballot_sync(0xffffffffu, is_eq);
            if (emask != 0u) {
                int base = 0;
                if (lane == 0) base = atomicAdd(&s_eq_cnt, __popc(emask));
                base = __shfl_sync(0xffffffffu, base, 0);
                if (is_eq) {
                    const int p = base + __popc(emask & ((1u << lane) - 1u));
                    const int b = cblk[j * kRefThreads + t];
                    if (p < kSortCap) sm.s.eq[p] = (uint32_t) b;
                    else atomicExch(&s_fallback, 1);
                }
            }
        }
        __syncthreads();

        if (!s_fallback) {
            const int eq_n = s_eq_cnt;
            const int eq_budget = width - s_gt_cells;
            if (eq_budget > 0 && eq_n > 0) {
                if (eq_n > 1) {
                    const int eq_p2 = next_pow2_cap(eq_n);
                    const uint32_t sorted_eq = cta_bitonic_sort_1024(sm.s.eq, sm.s.tmp, eq_p2);
                    __syncthreads();
                    if (t < eq_n) sm.s.eq[t] = sorted_eq;
                    __syncthreads();
                }
                if (t == 0) {
                    int rem = eq_budget;
                    int pos = s_gt_cnt;
                    for (int j = 0; j < eq_n && rem > 0; ++j) {
                        const uint32_t b = sm.s.eq[j];
                        const int w = ((int) b < n_bid) ? R : w_tail;
                        const int take = w < rem ? w : rem;
                        if (pos < kSortCap) sm.s.chosen[pos++] = (b << 3) | (uint32_t) take;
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
            const int chosen_p2 = next_pow2_cap(chosen_n);
            const uint32_t entry = cta_bitonic_sort_1024(sm.s.chosen, sm.s.tmp, chosen_p2);
            const int take = (t < chosen_n) ? (int) (entry & 7u) : 0;
            int wpos = block_excl_scan_1024(take, s_warp);
            if (t < chosen_n) {
                const int b = (int) (entry >> 3);
                for (int c = 0; c < take; ++c) out[wpos++] = b * R + c;
            }
            return;
        }

        // Rare > 1024 exact-tie overflow: populate full FP32 scores here before cta_block_topk_from_scores_1024.
        float* sc_row = scores + (size_t) qi * max_blocks;
        const float* qb = q_idx + (size_t) qi * IDX_HEADS * IDX_DIM + lane * 4;
        const float4 q0 = *reinterpret_cast<const float4*>(qb);
        const float4 q1 = *reinterpret_cast<const float4*>(qb + IDX_DIM);
        const float4 q2 = *reinterpret_cast<const float4*>(qb + 2 * IDX_DIM);
        const float4 q3 = *reinterpret_cast<const float4*>(qb + 3 * IDX_DIM);
        const int lim = n_bid < (int) (max_blocks - 1) ? n_bid : (int) (max_blocks - 1);
        for (int b = warp; b <= lim; b += kRefWarps) {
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
    cta_block_topk_from_scores_1024(scores + (size_t) qi * max_blocks, n_kv, n_bid, (int) max_blocks, width, out,
                                    kL, sm.hist, s_warp, s_digit, s_above);
}

__global__ void __launch_bounds__(kRefThreads, 1) q8_emit_topk_solo_kernel(
    const float* pooled, int64_t ps, const float* dead, const float* q_idx, const int32_t* steps,
    int nq, int64_t max_blocks, int64_t cap, float* scores, void* scratch, int32_t* ids) {
    pdl_wait();
    pdl_launch_dependents();
    const int qi = (int) blockIdx.x;
    if (qi < nq) emit_topk_query_cta(qi, pooled, ps, dead, q_idx, steps, max_blocks, cap, scores, scratch, ids);
}

__global__ void __launch_bounds__(kRefThreads, 1) q8_emit_topk_seg_kernel(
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
