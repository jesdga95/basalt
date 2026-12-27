// src/models/qwen4exp/kernels/qsa_dec_q8_refine.cuh - Stage 3 (256-thread fused 2-pass bf16 prep uncertain, multi-CTA
// FP32 rescore, 512-thread register-cached top-k emit with 10-sync warp-bitonic sort) for exact two-pass INT8-g16
// decode QSA block selection. Included by qsa_dec_q8.cu.
#pragma once

#include "basalt/kernels/pdl.hpp"
#include "qsa_dec_q8_common.cuh"

namespace basalt::kernels {
namespace {

// ============================= Stage 3A: Fused 2-Pass BF16 Prep Uncertain (256 threads) =============================

__global__ void __launch_bounds__(kPrepThreads, 2) q8_prep_uncertain_kernel(const int32_t* steps, int nq, void* scratch) {
    pdl_wait();
    pdl_launch_dependents();
    const int qi = (int) blockIdx.x;
    if (qi >= nq) return;

    __shared__ int histL[kPrepWarps][256];
    __shared__ int histU[kPrepWarps][256];
    __shared__ int s_dL, s_aL, s_dU, s_aU;
    __shared__ int s_unc_cnt;

    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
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

    uint32_t prefL = 0, prefU = 0;
    int aboveL = 0, aboveU = 0;

    if (cand_cnt <= kPrepRegCap) {
        // Fast path (99.9% of calls): load cblk/cL/cU once into registers, fused 2-pass bf16 [lk_key, uk_key].
        const int active_iters = (cand_cnt + kPrepThreads - 1) / kPrepThreads;
        uint32_t kL[kPrepPerThread];
        uint32_t kU[kPrepPerThread];
        uint32_t vmask = 0u;
        int tail_j = -1;
#pragma unroll
        for (int j = 0; j < kPrepPerThread; ++j) {
            if (j >= active_iters) break;
            const int i = j * kPrepThreads + t;
            if (i < cand_cnt) {
                const int b = cblk[i];
                const int w = (b < 0) ? 0 : (b < n_bid ? R : w_tail);
                if (w > 0) {
                    kL[j] = order_key(cL[i]);
                    kU[j] = order_key(cU[i]);
                    vmask |= (1u << j);
                    if (b == n_bid) tail_j = j;
                } else {
                    kL[j] = 0u; kU[j] = 0u;
                }
            } else {
                kL[j] = 0u; kU[j] = 0u;
            }
        }
        // Only 2 passes (top 16 bits = bf16 precision): rounding lk_key down & uk_key up preserves 100% soundness.
        for (int shift = 24; shift >= 16; shift -= 8) {
            for (int i = lane; i < 256; i += 32) { histL[warp][i] = 0; histU[warp][i] = 0; }
            __syncwarp();
            const uint32_t hi_mask = shift == 24 ? 0u : 0xff000000u;
#pragma unroll
            for (int j = 0; j < kPrepPerThread; ++j) {
                if (j >= active_iters) break;
                const bool v = ((vmask >> j) & 1u) != 0u;
                const bool is_tail = (j == tail_j);
                const bool hitL = v && ((kL[j] & hi_mask) == (prefL & hi_mask));
                const bool hitU = v && ((kU[j] & hi_mask) == (prefU & hi_mask));
                warp_hist_add<false>(histL[warp], kL[j], hitL, is_tail, w_tail, shift, lane);
                warp_hist_add<false>(histU[warp], kU[j], hitU, is_tail, w_tail, shift, lane);
            }
            __syncthreads();
            int sumL = 0, sumU = 0;
#pragma unroll
            for (int w2 = 0; w2 < kPrepWarps; ++w2) { sumL += histL[w2][t]; sumU += histU[w2][t]; }
            histL[0][t] = sumL;
            histU[0][t] = sumU;
            __syncthreads();
            if (warp == 0) choose_topk_digit_warp(histL[0], width, aboveL, s_dL, s_aL);
            else if (warp == 1) choose_topk_digit_warp(histU[0], width, aboveU, s_dU, s_aU);
            __syncthreads();
            prefL |= (uint32_t) s_dL << shift;
            aboveL = s_aL;
            prefU |= (uint32_t) s_dU << shift;
            aboveU = s_aU;
            __syncthreads();
        }
        const uint32_t lk_key = prefL;                 // rounded down (exact lk >= lk_key)
        const uint32_t uk_key = prefU | 0x0000ffffu;   // rounded up   (exact uk <= uk_key)
        if (t == 0) s_unc_cnt = 0;
        __syncthreads();
#pragma unroll
        for (int j = 0; j < kPrepPerThread; ++j) {
            if (j >= active_iters) break;
            const int i = j * kPrepThreads + t;
            const bool valid = ((vmask >> j) & 1u) != 0u;
            const bool elim = valid && (kU[j] < lk_key);
            const bool is_unc = valid && !elim && (kL[j] <= uk_key);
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
    } else {
        // Wide L2 path (4096 < cand_cnt <= 16384): fused 2-pass bf16 streaming from L2.
        for (int shift = 24; shift >= 16; shift -= 8) {
            for (int i = lane; i < 256; i += 32) { histL[warp][i] = 0; histU[warp][i] = 0; }
            __syncwarp();
            const uint32_t hi_mask = shift == 24 ? 0u : 0xff000000u;
            for (int i0 = 0; i0 < cand_cnt; i0 += kPrepThreads) {
                const int i = i0 + t;
                const int b = (i < cand_cnt) ? cblk[i] : -1;
                const int w = (b < 0) ? 0 : (b < n_bid ? R : w_tail);
                const bool v = (w > 0);
                const uint32_t kl = v ? order_key(cL[i]) : 0u;
                const uint32_t ku = v ? order_key(cU[i]) : 0u;
                const bool is_tail = (b == n_bid);
                warp_hist_add<false>(histL[warp], kl, v && ((kl & hi_mask) == (prefL & hi_mask)), is_tail, w_tail, shift, lane);
                warp_hist_add<false>(histU[warp], ku, v && ((ku & hi_mask) == (prefU & hi_mask)), is_tail, w_tail, shift, lane);
            }
            __syncthreads();
            int sumL = 0, sumU = 0;
#pragma unroll
            for (int w2 = 0; w2 < kPrepWarps; ++w2) { sumL += histL[w2][t]; sumU += histU[w2][t]; }
            histL[0][t] = sumL;
            histU[0][t] = sumU;
            __syncthreads();
            if (warp == 0) choose_topk_digit_warp(histL[0], width, aboveL, s_dL, s_aL);
            else if (warp == 1) choose_topk_digit_warp(histU[0], width, aboveU, s_dU, s_aU);
            __syncthreads();
            prefL |= (uint32_t) s_dL << shift;
            aboveL = s_aL;
            prefU |= (uint32_t) s_dU << shift;
            aboveU = s_aU;
            __syncthreads();
        }
        const uint32_t lk_key = prefL;
        const uint32_t uk_key = prefU | 0x0000ffffu;
        if (t == 0) s_unc_cnt = 0;
        __syncthreads();
        for (int i0 = 0; i0 < cand_cnt; i0 += kPrepThreads) {
            const int i = i0 + t;
            const int b = (i < cand_cnt) ? cblk[i] : -1;
            const bool valid = (b >= 0);
            const uint32_t ku = valid ? order_key(cU[i]) : 0u;
            const bool elim = valid && (ku < lk_key);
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

// ============================= Stage 3C: Final Exact Top-K Emit (1 CTA/query, 512 threads) =============================

__device__ void emit_topk_query_cta(int qi, const float* pooled, int64_t ps, const float* dead, const float* q_idx,
                                    const int32_t* steps, int64_t max_blocks, int64_t cap, float* scores,
                                    void* scratch, int32_t* ids) {
    union EmitSmem {
        int hist[kEmitWarps][256];      // 16 KiB
        struct {
            uint32_t chosen[kSortCap];  // 4 KiB
            uint32_t eq[kSortCap];      // 4 KiB
            uint32_t tmp[512];          // 2 KiB ping-pong scratch for 10-sync 512-item bitonic sort
        } s;
    };
    __shared__ EmitSmem sm;
    __shared__ int s_warp[kEmitWarps + 1];
    __shared__ int s_digit, s_above;
    __shared__ int s_gt_cnt, s_gt_cells, s_eq_cnt, s_tail_take, s_fallback;

    const int t = threadIdx.x, warp = t >> 5, lane = t & 31;
    const int32_t* st = steps + (size_t) qi * kStepCount;
    const int n_kv = st[kStepNKv], n_bid = st[kStepNBid], width = st[kStepWidth];
    int32_t* out = ids + (size_t) qi * cap;

    if (n_kv <= width) {
        for (int j = t; j < n_kv; j += kEmitThreads) out[j] = j;
        return;
    }

    const QueryMeta* meta = query_meta(scratch, qi);
    const int mode = meta->mode;
    const int w_tail = n_kv - n_bid * R;
    uint32_t kL[kEmitPerThread];

    if (mode == 1 && !meta->need_fallback) {
        const int cand_cnt = meta->cand_cnt;
        const int32_t* cblk = query_cand_blk(scratch, qi);
        const float* cL = query_cand_L(scratch, qi);
        uint32_t thr = 0u;
        uint32_t vmask = 0u;
        int tail_j = -1;
        const bool reg_mode = (cand_cnt <= kEmitRegCap);
        const int active_iters = (cand_cnt + kEmitThreads - 1) / kEmitThreads;

        if (reg_mode) {
#pragma unroll
            for (int j = 0; j < kEmitPerThread; ++j) {
                if (j >= active_iters) break;
                const int i = j * kEmitThreads + t;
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
            thr = cta_radix_select_reg<kEmitWarps, kEmitPerThread, false, 4>(kL, vmask, active_iters, tail_j, w_tail,
                                                                             width, sm.hist, s_digit, s_above);
        } else {
            uint32_t prefix = 0;
            int above = 0;
            for (int shift = 24; shift >= 0; shift -= 8) {
                for (int i = lane; i < 256; i += 32) sm.hist[warp][i] = 0;
                __syncwarp();
                const uint32_t hi_mask = shift == 24 ? 0u : (0xffffffffu << (shift + 8));
                for (int i0 = 0; i0 < cand_cnt; i0 += kEmitThreads) {
                    const int i = i0 + t;
                    const int b = (i < cand_cnt) ? cblk[i] : -1;
                    const int w = (b < 0) ? 0 : (b < n_bid ? R : w_tail);
                    const uint32_t k = (w > 0) ? order_key(cL[i]) : 0u;
                    const bool hit = (w > 0) && ((k & hi_mask) == (prefix & hi_mask));
                    warp_hist_add<false>(sm.hist[warp], k, hit, b == n_bid, w_tail, shift, lane);
                }
                __syncthreads();
                if (t < 256) {
                    int sum = 0;
#pragma unroll
                    for (int w2 = 0; w2 < kEmitWarps; ++w2) sum += sm.hist[w2][t];
                    sm.hist[0][t] = sum;
                }
                __syncthreads();
                if (warp == 0) choose_topk_digit_warp(sm.hist[0], width, above, s_digit, s_above);
                __syncthreads();
                prefix |= (uint32_t) s_digit << shift;
                above = s_above;
                __syncthreads();
            }
            thr = prefix;
        }

        if (t == 0) { s_gt_cnt = 0; s_gt_cells = 0; s_eq_cnt = 0; s_tail_take = 0; s_fallback = 0; }
        sm.s.chosen[t] = 0xffffffffu;
        sm.s.chosen[t + 512] = 0xffffffffu;
        sm.s.eq[t] = 0xffffffffu;
        sm.s.eq[t + 512] = 0xffffffffu;
        __syncthreads();

        // Collect gt and eq blocks; strip out tail block n_bid (always largest ID -> appended last) so chosen_n <= 512.
        auto collect_one = [&](bool valid, uint32_t k, int idx_i) {
            const bool is_gt = valid && (k > thr);
            const bool is_eq = valid && (k == thr);
            const int b = (is_gt || is_eq) ? cblk[idx_i] : -1;
            const bool gt_nontail = is_gt && (b != n_bid);
            if (is_gt && b == n_bid) {
                s_tail_take = w_tail;
                atomicAdd(&s_gt_cells, w_tail);
            }
            const unsigned gmask = __ballot_sync(0xffffffffu, gt_nontail);
            if (gmask != 0u) {
                int base = 0;
                const int cnt = __popc(gmask);
                if (lane == 0) {
                    base = atomicAdd(&s_gt_cnt, cnt);
                    atomicAdd(&s_gt_cells, cnt * R);
                }
                base = __shfl_sync(0xffffffffu, base, 0);
                if (gt_nontail) {
                    const int p = base + __popc(gmask & ((1u << lane) - 1u));
                    if (p < kSortCap) sm.s.chosen[p] = ((uint32_t) b << 3) | (uint32_t) R;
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
                    if (p < kSortCap) sm.s.eq[p] = (uint32_t) b;
                    else atomicExch(&s_fallback, 1);
                }
            }
        };

        if (reg_mode) {
#pragma unroll
            for (int j = 0; j < kEmitPerThread; ++j) {
                if (j >= active_iters) break;
                collect_one(((vmask >> j) & 1u) != 0u, kL[j], j * kEmitThreads + t);
            }
        } else {
            for (int i0 = 0; i0 < cand_cnt; i0 += kEmitThreads) {
                const int i = i0 + t;
                const int b = (i < cand_cnt) ? cblk[i] : -1;
                const bool valid = (b >= 0) && (b < n_bid || w_tail > 0);
                collect_one(valid, valid ? order_key(cL[i]) : 0u, i);
            }
        }
        __syncthreads();

        if (!s_fallback) {
            const int eq_n = s_eq_cnt;
            const int eq_budget = width - s_gt_cells;
            if (eq_budget > 0 && eq_n > 0) {
                if (eq_n > 1) {
                    const int eq_p2 = next_pow2_cap(eq_n);
                    if (eq_p2 <= 512) {
                        const uint32_t sorted_eq = cta_bitonic_sort_512(sm.s.eq, sm.s.tmp, eq_p2);
                        __syncthreads();
                        if (t < eq_n) sm.s.eq[t] = sorted_eq;
                        __syncthreads();
                    } else {
                        cta_bitonic_sort_1024_on_512(sm.s.eq);
                    }
                }
                if (t == 0) {
                    int rem = eq_budget;
                    int pos = s_gt_cnt;
                    for (int j = 0; j < eq_n && rem > 0; ++j) {
                        const uint32_t b = sm.s.eq[j];
                        if ((int) b == n_bid) {
                            const int take = w_tail < rem ? w_tail : rem;
                            s_tail_take = take;
                            rem -= take;
                        } else {
                            const int take = R < rem ? R : rem;
                            if (pos < kSortCap) sm.s.chosen[pos++] = (b << 3) | (uint32_t) take;
                            else s_fallback = 1;
                            rem -= take;
                        }
                    }
                    s_gt_cnt = pos;
                }
                __syncthreads();
            }
        }

        if (!s_fallback) {
            const int chosen_n = s_gt_cnt;
            const int chosen_p2 = next_pow2_cap(chosen_n);
            int total_non_tail = 0;
            if (chosen_p2 <= 512) {
                const uint32_t entry = cta_bitonic_sort_512(sm.s.chosen, sm.s.tmp, chosen_p2);
                const int take = (t < chosen_n) ? (int) (entry & 7u) : 0;
                int wpos = block_excl_scan_w<kEmitWarps>(take, s_warp, total_non_tail);
                if (t < chosen_n) {
                    const int b = (int) (entry >> 3);
                    for (int c = 0; c < take; ++c) out[wpos++] = b * R + c;
                }
            } else {
                cta_bitonic_sort_1024_on_512(sm.s.chosen);
                const int j0 = t * 2;
                const int t0 = (j0 < chosen_n) ? (int) (sm.s.chosen[j0] & 7u) : 0;
                const int t1 = (j0 + 1 < chosen_n) ? (int) (sm.s.chosen[j0 + 1] & 7u) : 0;
                int wpos = block_excl_scan_w<kEmitWarps>(t0 + t1, s_warp, total_non_tail);
                if (j0 < chosen_n) {
                    const int b0 = (int) (sm.s.chosen[j0] >> 3);
                    for (int c = 0; c < t0; ++c) out[wpos++] = b0 * R + c;
                }
                if (j0 + 1 < chosen_n) {
                    const int b1 = (int) (sm.s.chosen[j0 + 1] >> 3);
                    for (int c = 0; c < t1; ++c) out[wpos++] = b1 * R + c;
                }
            }
            if (t < s_tail_take) out[total_non_tail + t] = n_bid * R + t;
            return;
        }

        // Rare > 1024 exact-tie overflow: populate full FP32 scores here before cta_block_topk_from_scores_512.
        float* sc_row = scores + (size_t) qi * max_blocks;
        const float* qb = q_idx + (size_t) qi * IDX_HEADS * IDX_DIM + lane * 4;
        const float4 q0 = *reinterpret_cast<const float4*>(qb);
        const float4 q1 = *reinterpret_cast<const float4*>(qb + IDX_DIM);
        const float4 q2 = *reinterpret_cast<const float4*>(qb + 2 * IDX_DIM);
        const float4 q3 = *reinterpret_cast<const float4*>(qb + 3 * IDX_DIM);
        const int lim = n_bid < (int) (max_blocks - 1) ? n_bid : (int) (max_blocks - 1);
        for (int b = warp; b <= lim; b += kEmitWarps) {
            const float* key = (b == n_bid) ? dead : pooled + (int64_t) b * ps;
            float sc = fp32_block_score_1q(key, q0, q1, q2, q3, lane);
            if (lane == 0) {
                if (b == n_bid && w_tail != 0) sc += 1e9f;
                sc_row[b] = sc;
            }
        }
        __syncthreads();
    }

    cta_block_topk_from_scores_512(scores + (size_t) qi * max_blocks, n_kv, n_bid, (int) max_blocks, width, out,
                                   kL, sm.hist, s_warp, s_digit, s_above);
}

__global__ void __launch_bounds__(kEmitThreads, 1) q8_emit_topk_solo_kernel(
    const float* pooled, int64_t ps, const float* dead, const float* q_idx, const int32_t* steps,
    int nq, int64_t max_blocks, int64_t cap, float* scores, void* scratch, int32_t* ids) {
    pdl_wait();
    pdl_launch_dependents();
    const int qi = (int) blockIdx.x;
    if (qi < nq) emit_topk_query_cta(qi, pooled, ps, dead, q_idx, steps, max_blocks, cap, scores, scratch, ids);
}

__global__ void __launch_bounds__(kEmitThreads, 1) q8_emit_topk_seg_kernel(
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
